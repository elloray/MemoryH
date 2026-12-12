//! Resumable read of a fixed, committed WAL prefix without holding the writer lock.
use super::{
    format::{Entry, FRAME_HEADER_SIZE, SEGMENT_HEADER, decode_batch, frame_info, mutation_hash},
    index::owned_entries,
    log::{self, Location},
};
use crate::{Error, Mutation, Result, retrieval::LayoutId};
use std::{
    io::{Read, Seek, SeekFrom},
    path::Path,
};

/// Durable mutation progress. Physical positions are hints and may change
/// when FP32 vectors are compacted into SQ8.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct RevisionCursor {
    pub(crate) position: Location,
    pub(crate) revision: u64,
    // Retain the physical checksum for ScaNN and pre-upgrade JSON cursors.
    hash: u32,
    #[serde(default)]
    mutation_hash: Option<u32>,
    #[serde(skip)]
    layout: Option<LayoutId>,
}

impl PartialEq for RevisionCursor {
    fn eq(&self, other: &Self) -> bool {
        self.position == other.position
            && self.revision == other.revision
            && self.hash == other.hash
            && self.mutation_hash == other.mutation_hash
    }
}
impl Eq for RevisionCursor {}

/// One verified cumulative (revision, physical CRC, logical CRC) per sealed
/// segment. The segment number is its one-based position in this vector.
pub(super) type Through = (u64, u32, u32);

#[derive(Clone, Default)]
pub(super) struct Prefixes {
    pub(super) sealed: im::Vector<Through>,
    // The active file is always replayed on open. Sample it as we go so a
    // large, still-unsealed first segment also supports bounded resume.
    tail: im::OrdMap<u64, (Location, u32, u32)>,
}

impl Prefixes {
    pub(super) fn record(&mut self, location: Location, len: usize, (rev, raw, logical): Through) {
        // Bound both tiny-transaction histories and multi-megabyte embedding
        // batches. Sample at frame ends, never inside a batch.
        const PAGE: u64 = 256 * 1024;
        let start = location.offset - FRAME_HEADER_SIZE as u64;
        let end = location.offset + len as u64;
        if rev.is_multiple_of(64) || start / PAGE != end / PAGE {
            let next = Location {
                offset: end,
                ..location
            };
            self.tail.insert(rev, (next, raw, logical));
        }
    }

    pub(super) fn seal(&mut self, segment: u64, through: Through) {
        debug_assert_eq!(self.sealed.len() as u64 + 1, segment);
        self.sealed.push_back(through);
        self.tail.clear();
    }

    fn at_or_before(&self, revision: u64) -> RevisionCursor {
        let (position, revision, hash, logical) =
            if let Some((&rev, &(pos, raw, logical))) = self.tail.range(..=revision).next_back() {
                (pos, rev, raw, logical)
            } else {
                let i = match self.sealed.binary_search_by_key(&revision, |t| t.0) {
                    Ok(i) => i,
                    Err(0) => return RevisionCursor::default(),
                    Err(i) => i - 1,
                };
                let (rev, raw, logical) = self.sealed[i];
                // Start after the seal, without reopening the previous file.
                let pos = Location {
                    segment: i as u64 + 2,
                    offset: SEGMENT_HEADER.len() as u64,
                };
                (pos, rev, raw, logical)
            };
        RevisionCursor {
            position,
            revision,
            hash,
            mutation_hash: Some(logical),
            layout: None,
        }
    }
}

/// Published with the same layout and revision as the corresponding heads.
#[derive(Clone)]
pub(crate) struct Journal {
    pub(crate) end: RevisionCursor,
    prefixes: Prefixes,
}

impl super::Store {
    pub(super) fn journal(&self) -> Journal {
        Journal {
            end: self.journal_end(),
            prefixes: self.index.prefixes.clone(),
        }
    }

    pub(super) fn journal_end(&self) -> RevisionCursor {
        RevisionCursor {
            position: self.log.end(),
            revision: self.index.revision,
            hash: self.index.history_hash,
            mutation_hash: Some(self.index.mutation_hash),
            layout: Some(self.index.retrieval.layout),
        }
    }
}

impl Default for RevisionCursor {
    fn default() -> Self {
        Self {
            position: Location {
                segment: 1,
                offset: SEGMENT_HEADER.len() as u64,
            },
            revision: 0,
            hash: 0,
            mutation_hash: Some(0),
            layout: None,
        }
    }
}

impl RevisionCursor {
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Reposition after a layout change or deserialization. Start at a
    /// trusted checkpoint in this layout, never at the supplied byte offset.
    /// Verify the consumed prefix before invoking a callback for anything new.
    /// Return false for a different history. I/O and decoding errors must
    /// propagate so a temporary read failure never invalidates a sidecar.
    pub(crate) fn rebase(&mut self, dir: &Path, journal: &Journal) -> Result<bool> {
        let end = journal.end;
        if self.revision > end.revision {
            return Ok(false);
        }
        if self.layout == end.layout && self.layout.is_some() {
            return Ok(true);
        }
        let mut current = if self.revision == end.revision {
            end
        } else {
            journal.prefixes.at_or_before(self.revision)
        };
        if current.revision < self.revision {
            current.frames(dir, end.position, self.revision, |_, _| Ok(()))?;
        }
        let matches = match self.mutation_hash {
            Some(hash) => Some(hash) == current.mutation_hash,
            None => self.hash == current.hash,
        };
        if !matches || current.revision != self.revision {
            return Ok(false);
        }
        current.layout = end.layout;
        *self = current;
        Ok(true)
    }

    pub(crate) fn visit(
        &mut self,
        dir: &Path,
        journal: &Journal,
        mut visit: impl FnMut(u64, &[Mutation]) -> Result<()>,
    ) -> Result<()> {
        if !self.rebase(dir, journal)? {
            return Err(Error::Corrupt(
                "revision cursor belongs to a different history".into(),
            ));
        }
        let end = journal.end;
        self.frames(dir, end.position, end.revision, |next, entries| {
            visit(next.revision, &owned_entries(entries))
        })?;
        // A rotation may leave an empty active segment after the last frame.
        if self.revision != end.revision
            || self.hash != end.hash
            || self.mutation_hash != end.mutation_hash
        {
            return Err(Error::Corrupt("journal prefix checksum mismatch".into()));
        }
        *self = end;
        Ok(())
    }

    pub(crate) fn frames(
        &mut self,
        dir: &Path,
        end: Location,
        through: u64,
        mut visit: impl FnMut(Self, Vec<Entry<'_>>) -> Result<()>,
    ) -> Result<()> {
        let corrupt = || Error::Corrupt("invalid revision cursor or WAL frame".into());
        if self.position > end {
            return Err(corrupt());
        }
        let mut payload = Vec::new();
        while self.position < end {
            let mut segment = self.position.segment;
            let mut offset = self.position.offset;
            let mut file = log::read_segment(dir, segment)?;
            let mut magic = [0; SEGMENT_HEADER.len()];
            file.read_exact(&mut magic)?;
            if &magic != SEGMENT_HEADER {
                return Err(corrupt());
            }
            let limit = if segment == end.segment {
                end.offset
            } else {
                file.metadata()?.len()
            };
            if offset < magic.len() as u64 || offset > limit {
                return Err(corrupt());
            }
            file.seek(SeekFrom::Start(offset))?;
            while offset < limit {
                let mut header = [0; FRAME_HEADER_SIZE];
                file.read_exact(&mut header)?;
                let (length, crc) = frame_info(header)?;
                offset = offset
                    .checked_add((length + FRAME_HEADER_SIZE) as u64)
                    .filter(|v| *v <= limit)
                    .ok_or_else(corrupt)?;
                payload.resize(length, 0);
                file.read_exact(&mut payload)?;
                if crc32fast::hash(&payload) != crc {
                    return Err(corrupt());
                }
                let (revision, entries) = decode_batch(&payload)?;
                if self.revision.checked_add(1) != Some(revision) {
                    return Err(corrupt());
                }
                let mut hash = crc32fast::Hasher::new_with_initial(self.hash);
                hash.update(&payload);
                let next = Self {
                    position: Location { segment, offset },
                    revision,
                    hash: hash.finalize(),
                    mutation_hash: self
                        .mutation_hash
                        .map(|h| mutation_hash(h, &payload, &entries)),
                    layout: self.layout,
                };
                visit(next, entries)?;
                *self = next;
                if revision == through {
                    return Ok(());
                }
            }
            if segment < end.segment {
                segment += 1;
                self.position = Location {
                    segment,
                    offset: magic.len() as u64,
                };
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::*;

    #[test]
    fn restored_cursor_skips_verified_segments_even_inside_a_merged_checkpoint() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let opts = Options {
            segment_bytes: 64,
            ..Default::default()
        };
        let mut store = Store::open(dir.path(), opts.clone())?;
        let mut saved = Vec::new();
        for n in 1..=36 {
            let id = format!("entry-{n}");
            let mut m = embedded(&id, "value");
            m.key = id;
            store.apply(&[Mutation::Put(m)])?;
            if n == 28 || n == 34 {
                saved.push(serde_json::to_string(&store.journal_end()).unwrap());
            }
        }
        drop(store);
        let store = Store::open(dir.path(), opts)?;
        // The store has validated these sealed files at open. Neither a
        // checkpointed prefix nor a legacy JSON cursor needs to reread them.
        let first = dir.path().join("0000000000000001.mhl");
        std::fs::rename(&first, first.with_extension("held"))?;
        for json in saved {
            let mut wire: serde_json::Value = serde_json::from_str(&json).unwrap();
            for legacy in [false, true] {
                if legacy {
                    wire.as_object_mut().unwrap().remove("mutation_hash");
                }
                let mut cursor: RevisionCursor = serde_json::from_value(wire.clone()).unwrap();
                let from = cursor.revision();
                let mut seen = Vec::new();
                store.visit_mutations_since(&mut cursor, |revision, _| {
                    seen.push(revision);
                    Ok(())
                })?;
                assert_eq!(seen, (from + 1..=36).collect::<Vec<_>>());
            }
        }
        std::fs::rename(first.with_extension("held"), first)?;
        Ok(())
    }

    #[test]
    fn cursor_inside_a_rewritten_segment_checks_only_the_remaining_prefix() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut store = Store::open(dir.path(), Options::default())?;
        let mut saved = Vec::new();
        for n in 1..=12 {
            let id = format!("v{n}");
            let mut m = embedded(&id, "value");
            m.key = id;
            store.apply_with_embeddings(&[Mutation::Put(m)], &[Some(&[1.; 128])])?;
            if n == 6 {
                saved = serde_json::to_vec(&store.journal_end()).unwrap();
            }
            if n % 4 == 0 {
                assert_eq!(store.compact_vectors()?.compacted_vectors, 4);
            }
        }
        drop(store);
        let store = Store::open(dir.path(), Options::default())?;
        let mut cursor: RevisionCursor = serde_json::from_slice(&saved).unwrap();
        let start = store.index.prefixes.at_or_before(cursor.revision());
        assert_eq!((start.revision(), start.position.segment), (4, 2));
        let mut wrong = cursor;
        wrong.mutation_hash = wrong.mutation_hash.map(|h| h ^ 1);
        assert!(matches!(
            store.visit_mutations_since(&mut wrong, |_, _| panic!("unverified prefix")),
            Err(Error::Corrupt(_))
        ));
        let mut seen = Vec::new();
        store.visit_mutations_since(&mut cursor, |n, _| {
            seen.push(n);
            Ok(())
        })?;
        assert_eq!(seen, [7, 8, 9, 10, 11, 12]);
        Ok(())
    }

    #[test]
    fn active_prefixes_bound_replay_and_never_trust_an_imported_position() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut store = Store::open(dir.path(), Options::default())?;
        let mut saved = None;
        for n in 1..=69 {
            let id = format!("v{n}");
            let mut m = embedded(&id, "payload");
            m.key = id;
            if n == 66 {
                m.body = " ".repeat(256 * 1024);
            }
            store.apply(&[Mutation::Put(m)])?;
            if n == 68 {
                saved = Some(serde_json::to_value(store.journal_end()).unwrap());
            }
        }
        drop(store);
        let store = Store::open(dir.path(), Options::default())?;
        let prefixes = &store.index.prefixes;
        assert_eq!(prefixes.at_or_before(65).revision(), 64);
        assert_eq!(prefixes.at_or_before(68).revision(), 66);
        let mut wire = saved.unwrap();
        wire["position"]["offset"] = serde_json::json!(u64::MAX);
        let mut cursor: RevisionCursor = serde_json::from_value(wire).unwrap();
        let mut forged = cursor;
        forged.mutation_hash = forged.mutation_hash.map(|h| h ^ 1);
        assert!(matches!(
            store.visit_mutations_since(&mut forged, |_, _| panic!("unverified prefix")),
            Err(Error::Corrupt(_))
        ));
        let mut seen = Vec::new();
        store.visit_mutations_since(&mut cursor, |n, _| {
            seen.push(n);
            Ok(())
        })?;
        assert_eq!(seen, [69]);
        Ok(())
    }

    #[test]
    fn failed_preparation_of_a_later_segment_leaves_the_layout_untouched() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut store = Store::open(
            dir.path(),
            Options {
                segment_bytes: 64,
                ..Default::default()
            },
        )?;
        for id in ["one", "two", "three"] {
            let mut m = embedded(id, "value");
            m.key = id.into();
            store.apply_with_embeddings(&[Mutation::Put(m)], &[Some(&[1.; 128])])?;
        }
        let first = dir.path().join("0000000000000001.mhl");
        let second = dir.path().join("0000000000000002.mhl");
        let before = std::fs::read(&first)?;
        std::fs::rename(&second, second.with_extension("held"))?;
        let mut publishing = false;
        let result = store.compact(
            super::super::CompactionScope::Sealed {
                keep_recent_fp32: 0,
            },
            || publishing = true,
        );
        std::fs::rename(second.with_extension("held"), second)?;
        assert!(result.is_err());
        assert!(
            !publishing,
            "layout lock acquired before all segments were prepared"
        );
        assert_eq!(std::fs::read(first)?, before);
        assert_eq!(store.get("one")?.unwrap().memory.id, "one");
        assert_eq!(store.compact_sealed_vectors(0)?.compacted_segments, 2);
        Ok(())
    }

    fn embedded(id: &str, body: &str) -> Memory {
        Memory {
            id: id.into(),
            key: "key".into(),
            body: body.into(),
            ..Default::default()
        }
        .with_metadata(MemoryMeta {
            tags: vec!["tag".into()],
            timestamp_ms: Some(123),
            ..Default::default()
        })
    }

    #[test]
    fn cursor_survives_rewrite_archive_reopen_and_retry() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut store = Store::open(dir.path(), Options::default())?;
        let vector = [1.; 256];
        store.apply_with_embeddings(&[Mutation::Put(embedded("a", "first"))], &[Some(&vector)])?;
        let mut saved = RevisionCursor::default();
        store.visit_mutations_since(&mut saved, |_, _| Ok(()))?;
        let serialized = serde_json::to_string(&saved).unwrap();
        let stats = store.compact_vectors()?;
        assert!(stats.bytes_after < stats.bytes_before);
        store.apply_with_embeddings(
            &[Mutation::Replace {
                expected_id: "a".into(),
                memory: embedded("b", "second"),
            }],
            &[Some(&vector)],
        )?;
        let mut seen = Vec::new();
        store.visit_mutations_since(&mut saved, |rev, _| {
            seen.push(rev);
            Ok(())
        })?;
        assert_eq!(seen, [2]);
        store.apply(&[Mutation::Retract {
            key: "key".into(),
            expected_id: "b".into(),
        }])?;
        assert_eq!(store.archive_retired_segments(0)?, 1);
        store.compact_vectors()?;
        drop(store);
        let store = Store::open(dir.path(), Options::default())?;
        let mut restored: RevisionCursor = serde_json::from_str(&serialized).unwrap();
        seen.clear();
        let result = store.visit_mutations_since(&mut restored, |rev, _| {
            if rev == 3 {
                return Err(Error::Conflict("retry".into()));
            }
            seen.push(rev);
            Ok(())
        });
        assert!(matches!(result, Err(Error::Conflict(_))));
        assert_eq!(restored.revision(), 2);
        store.visit_mutations_since(&mut restored, |rev, _| {
            seen.push(rev);
            Ok(())
        })?;
        assert_eq!(seen, [2, 3]);
        store.visit_mutations_since(&mut saved, |rev, _| {
            assert_eq!(rev, 3);
            Ok(())
        })?;
        assert_eq!(saved, restored);
        Ok(())
    }

    #[test]
    fn streaming_compaction_copies_unmodified_prefix_and_tail_once() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut store = Store::open(dir.path(), Options::default())?;
        let puts = ["before", "vector", "after"].map(|id| {
            let mut m = embedded(id, id);
            m.key = id.into();
            Mutation::Put(m)
        });
        store.apply(&puts[..1])?;
        store.apply_with_embeddings(&puts[1..2], &[Some(&[1.; 256])])?;
        store.apply(&puts[2..])?;
        let stats = store.compact_vectors()?;
        assert_eq!((stats.compacted_segments, stats.compacted_vectors), (1, 1));
        assert!(stats.bytes_after < stats.bytes_before);
        assert_eq!(store.compact_vectors()?.compacted_segments, 0);
        drop(store);

        let store = Store::open(dir.path(), Options::default())?;
        let mut cursor = RevisionCursor::default();
        store.visit_mutations_since(&mut cursor, |revision, ops| {
            assert_eq!(ops, &puts[revision as usize - 1..revision as usize]);
            Ok(())
        })?;
        assert_eq!(cursor.revision(), 3);
        Ok(())
    }

    #[test]
    fn cursor_rejects_a_different_consumed_prefix_before_delivery() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut cursor = RevisionCursor::default();
        for body in ["original", "modified"] {
            let mut store = Store::open(dir.path().join(body), Options::default())?;
            store.apply(&[Mutation::Put(embedded("same", body))])?;
            if body == "original" {
                store.visit_mutations_since(&mut cursor, |_, _| Ok(()))?;
            } else {
                store.apply(&[Mutation::Retract {
                    key: "key".into(),
                    expected_id: "same".into(),
                }])?;
                assert!(matches!(
                    store.visit_mutations_since(&mut cursor, |_, _| panic!("unverified prefix")),
                    Err(Error::Corrupt(_))
                ));
                assert_eq!(cursor.revision(), 1);
            }
        }
        Ok(())
    }

    #[test]
    fn cursor_resumes_at_frame_boundary_across_seals_and_callback_failure() {
        let dir = tempfile::tempdir().unwrap();
        let opt = Options {
            segment_bytes: 60,
            ..Options::default()
        };
        let mut db = Store::open(dir.path(), opt.clone()).unwrap();
        let mut cursor = RevisionCursor::default();
        for n in 1..=4 {
            let id = format!("v{n}");
            db.apply(&[Mutation::Put(Memory {
                meta: None,
                id: id.clone(),
                key: id,
                body: "payload".repeat(8),
                source: String::new(),
            })])
            .unwrap();
        }
        let mut seen = vec![];
        db.visit_mutations_since(&mut cursor, |rev, _| {
            if rev == 3 {
                return Err(Error::Conflict("retry".into()));
            }
            seen.push(rev);
            Ok(())
        })
        .unwrap_err();
        assert_eq!(cursor.revision(), 2);
        drop(db);
        let db = Store::open(dir.path(), opt).unwrap();
        db.visit_mutations_since(&mut cursor, |rev, ops| {
            assert_eq!(ops.len(), 1);
            seen.push(rev);
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [1, 2, 3, 4]);
        db.visit_mutations_since(&mut cursor, |_, _| panic!("already processed"))
            .unwrap();
    }
}
