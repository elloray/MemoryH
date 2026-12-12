use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use super::checkpoint;
use super::format::{Entry, Operation, StoredEmbedding, decode_batch, decode_sq8};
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
    pub(super) mutation_hash: u32,
    pub(super) prefixes: super::journal::Prefixes,
    pub(super) revision: u64,
    pub(super) versions: BTreeMap<String, Vec<Version>>,
    pub(super) heads: super::Heads,
    pub(super) query_heads: Option<super::Heads>,
    pub(super) by_id: super::history::Locations,
    pub(super) audits: elsa::sync::FrozenMap<String, Box<Vec<Version>>>,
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
        self.validate(&entries, false)?;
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
            return self.heads.get(key);
        }
        if let Some(versions) = self.versions.get(key)
            && versions.first().is_some_and(|v| v.revision <= revision)
        {
            return visible_version(versions, revision);
        }
        self.by_id.head_at(key, revision)
    }

    pub(super) fn validate(&self, entries: &[Entry<'_>], new_write: bool) -> Result<()> {
        let mut heads = HashMap::new();
        let mut new_ids = HashSet::new();
        let mut coordinate_counts = HashMap::new();
        let count = |session: &str, n: u64| {
            self.retrieval
                .context
                .sessions
                .docs_in_window(session, n, n)
                .count()
        };
        let mut written_coordinates = HashMap::<&str, String>::new();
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
                    if id.is_empty() || self.by_id.get(id).is_some() || !new_ids.insert(id) {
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
            // Older WALs could commit distinct host keys at the same coordinate.
            // Retain every committed document, and enforce uniqueness on new writes.
            if new_write {
                if let Some(old) = expected {
                    let before = written_coordinates.remove(old);
                    if let Some(key) = before
                        .as_deref()
                        .or_else(|| self.retrieval.document_key(old))
                        && let Some((session, n, _)) = retrieval::context::turn(key)
                    {
                        *coordinate_counts
                            .entry(key.to_owned())
                            .or_insert_with(|| count(session, n)) -= 1;
                    }
                }
                if entry.indexed
                    && let Operation::Write { id, ref meta, .. } = entry.operation
                {
                    let view = crate::metadata::index_key(key, meta.as_deref());
                    if let Some((session, n, _)) = retrieval::context::turn(&view) {
                        let live = coordinate_counts
                            .entry(view.to_string())
                            .or_insert_with(|| count(session, n));
                        if *live != 0 {
                            return Err(Error::Conflict(format!(
                                "duplicate session/turn coordinate for key {key:?}"
                            )));
                        }
                        *live += 1;
                        written_coordinates.insert(id, view.into_owned());
                    }
                }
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
        self.audits = Default::default();
        self.mutation_hash = super::format::mutation_hash(self.mutation_hash, payload, &entries);
        for entry in entries {
            let text = prepared.next().and_then(Option::take);
            let key = entry.operation.key();
            let previous = self
                .heads
                .get(key)
                .and_then(|id| self.retrieval.document_key(id))
                .map(str::to_owned);
            if let Some(delta) = &mut self.delta {
                match &entry.operation {
                    Operation::Write {
                        supersedes: Some(old),
                        ..
                    }
                    | Operation::Retract {
                        expected_id: old, ..
                    } => delta.retired.push((*old).into()),
                    _ => {}
                }
            }
            let id = match entry.operation {
                Operation::Write {
                    id,
                    body,
                    source,
                    ref meta,
                    supersedes,
                    ..
                } => {
                    if let Some(old) = supersedes {
                        Arc::make_mut(&mut self.retrieval).remove(old);
                    }
                    if entry.indexed {
                        let index_key = crate::metadata::index_key(key, meta.as_deref());
                        if index_key != key && self.query_heads.is_none() {
                            self.query_heads = Some(self.heads.clone());
                        }
                        let mut prepared =
                            text.unwrap_or_else(|| retrieval::PreparedText::new(&index_key, body));
                        if let Some(meta) = meta {
                            prepared.add_entities(&meta.entities);
                        }
                        let (embedding, compact_dim, original) = match entry.embedding {
                            StoredEmbedding::None => (None, None, None),
                            StoredEmbedding::Fp32(raw) => {
                                let original = map.filter(|_| raw.len() >= 128).map(|(m, base)| {
                                    WalVectorSource::Fp32(m.clone(), base + entry.span.end + 4)
                                });
                                let values = if original.is_some() {
                                    None
                                } else {
                                    normalize(embedding_values(raw))
                                };
                                (values, Some(raw.len() / 4), original)
                            }
                            StoredEmbedding::Sq8 { dim, bytes } => {
                                let original = match map {
                                    Some((m, base)) => {
                                        WalVectorSource::Sq8(m.clone(), base + entry.span.end + 4)
                                    }
                                    None => WalVectorSource::InlineSq8(Arc::from(bytes)),
                                };
                                (None, Some(dim), Some(original))
                            }
                        };
                        let index = Arc::make_mut(&mut self.retrieval);
                        index.insert_prepared_compact(
                            id,
                            &index_key,
                            body,
                            embedding,
                            compact_dim,
                            original,
                            prepared,
                        );
                        index.set_facets(id, key, source, meta.as_deref());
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
            if let Some(query_heads) = &mut self.query_heads {
                if let Some(old) = previous {
                    if let Some(remaining) = self.retrieval.coordinate_head(&old) {
                        query_heads.insert(old, remaining.into());
                    } else {
                        query_heads.remove(&old);
                    }
                }
                if let Some(id) = &id
                    && let Some(view) = self.retrieval.document_key(id)
                {
                    query_heads.insert(view.to_owned(), id.clone());
                }
            }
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
                    record: id.as_ref().and_then(|id| self.by_id.get(id)),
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
        self.prefixes.record(
            location,
            payload.len(),
            (revision, self.history_hash, self.mutation_hash),
        );
    }
}

pub(crate) fn owned_mutations(payload: &[u8]) -> Result<(u64, Vec<Mutation>)> {
    let (revision, entries) = decode_batch(payload)?;
    Ok((revision, owned_entries(entries)))
}

pub(super) fn owned_entries(entries: Vec<Entry<'_>>) -> Vec<Mutation> {
    entries
        .into_iter()
        .map(|entry| match entry.operation {
            Operation::Write {
                id,
                key,
                body,
                source,
                supersedes,
                meta,
            } => {
                let memory = Memory {
                    meta,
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
        .collect()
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
