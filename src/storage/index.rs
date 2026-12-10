use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use super::checkpoint;
use super::format::{Entry, Operation, StoredEmbedding, decode_batch, decode_sq8, dequantize_sq8};
use super::log::Location;
use crate::retrieval::{self, RetrievalIndex, WalVectorSource, normalize};
use crate::{Error, Memory, Mutation, Result, Version};

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(crate) struct RecordLocation {
    pub(crate) location: Location,
    pub(crate) len: usize,
    pub(crate) checksum: u32,
    pub(crate) revision: u64,
}

#[derive(Default)]
pub(crate) struct Index {
    pub(super) delta: Option<checkpoint::Delta>,
    pub(super) history_hash: u32,
    pub(super) revision: u64,
    pub(super) versions: BTreeMap<String, Vec<Version>>,
    pub(super) heads: im::HashMap<String, String>,
    pub(super) by_id: im::HashMap<String, RecordLocation>,
    pub(crate) retrieval: Arc<RetrievalIndex>,
}

impl Index {
    pub(super) fn replay(
        &mut self,
        location: Location,
        payload: &[u8],
        map: Option<&Arc<memmap2::Mmap>>,
    ) -> Result<()> {
        let (revision, entries) = decode_batch(payload)?;
        if revision != self.next_revision()? {
            return Err(Error::Corrupt("nonconsecutive revision".into()));
        }
        self.validate(&entries)?;
        self.install(
            revision,
            location,
            payload,
            entries,
            &mut [].iter_mut(),
            map.and_then(|m| usize::try_from(location.offset).ok().map(|at| (m, at))),
        );
        Ok(())
    }

    pub(super) fn next_revision(&self) -> Result<u64> {
        self.revision.checked_add(1).ok_or(Error::SequenceExhausted)
    }

    pub(super) fn head_at(&self, key: &str, revision: u64) -> Option<&str> {
        if revision == self.revision {
            return self.heads.get(key).map(String::as_str);
        }
        visible_version(self.versions.get(key)?, revision)
    }

    pub(super) fn validate(&self, entries: &[Entry<'_>]) -> Result<()> {
        let mut heads = HashMap::new();
        let mut new_ids = HashSet::new();
        let mut dimension = self.retrieval.dimension;
        if entries.iter().any(|e| !e.embedding.is_empty()) {
            self.retrieval.verify_vector_tail()?;
        }
        for entry in entries {
            let key = entry.operation.key();
            if key.is_empty() {
                return Err(Error::Conflict("empty memory key".into()));
            }
            let head = *heads
                .entry(key)
                .or_insert_with(|| self.head_at(key, self.revision));
            let (expected, next) = match entry.operation {
                Operation::Write { id, supersedes, .. } => {
                    if id.is_empty() || self.by_id.contains_key(id) || !new_ids.insert(id) {
                        return Err(Error::Conflict(format!(
                            "empty or duplicate record ID {id:?}"
                        )));
                    }
                    (supersedes, Some(id))
                }
                Operation::Retract { expected_id, .. } => (Some(expected_id), None),
            };
            if head != expected {
                return Err(Error::Conflict(format!(
                    "key {key:?} expected {expected:?}, current version {head:?}"
                )));
            }
            match entry.embedding {
                StoredEmbedding::None => {}
                StoredEmbedding::Fp32(raw) => {
                    let size = raw.len() / 4;
                    let mut nonzero = false;
                    for value in embedding_values(raw) {
                        if !value.is_finite() {
                            return Err(Error::Conflict("embedding must be finite".into()));
                        }
                        nonzero |= value != 0.0;
                    }
                    if !nonzero || dimension.is_some_and(|previous| previous != size) {
                        return Err(Error::Conflict(
                            "embedding must be nonzero and match the store dimension".into(),
                        ));
                    }
                    dimension = Some(size);
                }
                StoredEmbedding::Sq8 { dim, bytes } => {
                    let ([step, norm, residual], codes) = decode_sq8(bytes);
                    let valid_scales = step.is_finite()
                        && step > 0.0
                        && norm.is_finite()
                        && norm > 0.0
                        && residual.is_finite()
                        && residual >= 0.0;
                    let nonzero = codes.iter().any(|&c| c != 0);
                    if !valid_scales
                        || !nonzero
                        || codes.len() != dim
                        || dimension.is_some_and(|previous| previous != dim)
                    {
                        return Err(Error::Conflict(
                            "embedding must be nonzero and match the store dimension".into(),
                        ));
                    }
                    dimension = Some(dim);
                }
            }
            heads.insert(key, next);
        }
        Ok(())
    }

    pub(super) fn install(
        &mut self,
        revision: u64,
        location: Location,
        payload: &[u8],
        entries: Vec<Entry<'_>>,
        prepared: &mut std::slice::IterMut<'_, Option<retrieval::PreparedText>>,
        map: Option<(&Arc<memmap2::Mmap>, usize)>,
    ) {
        for entry in entries {
            let text = prepared.next().and_then(Option::take);
            let key = entry.operation.key();
            let id = match entry.operation {
                Operation::Write {
                    id,
                    body,
                    supersedes,
                    ..
                } => {
                    if let Some(old) = supersedes {
                        Arc::make_mut(&mut self.retrieval).remove(old);
                    }
                    if entry.indexed {
                        let (embedding, original) = match entry.embedding {
                            StoredEmbedding::None => (None, None),
                            StoredEmbedding::Fp32(raw) => (
                                normalize(embedding_values(raw)),
                                map.filter(|_| raw.len() >= 128).map(|(m, base)| {
                                    WalVectorSource::Fp32(m.clone(), base + entry.span.end + 4)
                                }),
                            ),
                            StoredEmbedding::Sq8 { bytes, .. } => {
                                let original = map.map(|(m, base)| {
                                    WalVectorSource::Sq8(m.clone(), base + entry.span.end + 4)
                                });
                                let values = if original.is_some() {
                                    // Placeholder length-only slice is avoided; pass dim via Sq8 source.
                                    None
                                } else {
                                    Some(dequantize_sq8(bytes))
                                };
                                (values, original)
                            }
                        };
                        let compact_dim = match entry.embedding {
                            StoredEmbedding::Sq8 { dim, .. } => Some(dim),
                            _ => None,
                        };
                        Arc::make_mut(&mut self.retrieval).insert_prepared_compact(
                            id,
                            key,
                            body,
                            embedding,
                            compact_dim,
                            original,
                            text.unwrap_or_else(|| retrieval::PreparedText::new(key, body)),
                        );
                    }
                    let span = entry.span;
                    let record = RecordLocation {
                        location: Location {
                            segment: location.segment,
                            offset: location.offset + span.start as u64,
                        },
                        len: span.len(),
                        checksum: crc32fast::hash(&payload[span]),
                        revision,
                    };
                    self.by_id.insert(id.to_owned(), record);
                    Some(id.to_owned())
                }
                Operation::Retract { expected_id, .. } => {
                    Arc::make_mut(&mut self.retrieval).remove(expected_id);
                    None
                }
            };
            match &id {
                Some(id) => {
                    self.heads.insert(key.to_owned(), id.clone());
                }
                None => {
                    self.heads.remove(key);
                }
            }
            if let Some(delta) = &mut self.delta {
                delta.edits.push(checkpoint::Edit {
                    key: key.into(),
                    record: id.as_ref().map(|id| self.by_id[id]),
                    id: id.clone(),
                    revision,
                });
            }
            self.versions
                .entry(key.to_owned())
                .or_default()
                .push(Version { revision, id });
        }
        let mut history = crc32fast::Hasher::new_with_initial(self.history_hash);
        history.update(payload);
        self.history_hash = history.finalize();
        self.revision = revision;
    }
}

pub(crate) fn owned_mutations(payload: &[u8]) -> Result<(u64, Vec<Mutation>)> {
    let (revision, entries) = decode_batch(payload)?;
    let batch: Vec<_> = entries
        .into_iter()
        .map(|entry| match entry.operation {
            Operation::Write {
                id,
                key,
                body,
                source,
                supersedes,
            } => {
                let memory = Memory {
                    id: id.into(),
                    key: key.into(),
                    source: source.into(),
                    body: body.into(),
                };
                match supersedes {
                    Some(id) => Mutation::Replace {
                        expected_id: id.into(),
                        memory,
                    },
                    None => Mutation::Put(memory),
                }
            }
            Operation::Retract { key, expected_id } => Mutation::Retract {
                key: key.into(),
                expected_id: expected_id.into(),
            },
        })
        .collect();
    Ok((revision, batch))
}

pub(crate) fn embedding_values(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("four bytes")))
}

pub(crate) fn visible_version(versions: &[Version], revision: u64) -> Option<&str> {
    let end = versions.partition_point(|version| version.revision <= revision);
    versions.get(end.checked_sub(1)?)?.id.as_deref()
}
