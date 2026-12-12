//! A published immutable base plus the query snapshot's still-live, newer vectors.
use std::ops::Bound::{Excluded, Included, Unbounded};
use std::sync::{Arc, RwLock, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::{RecallOptions, ScannLibrary, ScannVectors};
use crate::retrieval::{LayoutId, RecallHit, RetrievalIndex, dot, top_scores};
use crate::{Result, SharedStore};

#[derive(Default)]
pub(crate) struct ScannBase {
    layout: LayoutId,
    generation: u64,
    main_through: u64,
    main: Option<Arc<ScannVectors>>,
    // Live additions after main_through through generation (exclusive, inclusive).
    tail: Option<ScannVectors>,
}

impl ScannBase {
    pub(crate) fn build(lib: &Arc<ScannLibrary>, snapshot: &RetrievalIndex) -> Result<Self> {
        let main = match snapshot.dimension {
            Some(dim)
                if snapshot.vector_ids.len() > lib.options.exact_threshold as usize
                    && lib.native().is_some() =>
            {
                snapshot.vectors.verify()?;
                let (ids, rows) = snapshot.vectors.pack(snapshot.vector_ids.len(), dim, |g| {
                    snapshot.vector_ids.get(&g)
                })?;
                ScannVectors::build_packed(lib, ids, bytemuck::cast_slice(&rows), dim)?
                    .map(Arc::new)
            }
            _ => None,
        };
        Ok(Self {
            layout: snapshot.layout,
            generation: snapshot.vector_generation,
            main_through: snapshot.vector_generation,
            main,
            tail: None,
        })
    }

    pub(crate) fn updated(
        &self,
        lib: &Arc<ScannLibrary>,
        snapshot: &RetrievalIndex,
    ) -> Result<Self> {
        if self.layout != snapshot.layout {
            return Self::build(lib, snapshot);
        }
        snapshot.vectors.verify()?;
        let main_count = self.main.as_ref().map_or(0, |s| s.ids.len());
        let partitioned = |n: usize| n > lib.options.exact_threshold as usize;
        let edits = snapshot.vector_generation - self.main_through;
        if main_count == 0
            || edits >= (main_count / 8).max(512) as u64
            || partitioned(main_count) != partitioned(snapshot.vector_ids.len())
        {
            return Self::build(lib, snapshot);
        }
        let additions = snapshot
            .vector_ids
            .range((Excluded(self.main_through), Unbounded))
            .map(|g| {
                (
                    snapshot.vector_ids.get(&g),
                    snapshot.vectors.get(g, snapshot.dimension.unwrap()),
                )
            });
        let tail = ScannVectors::build(
            lib,
            additions,
            snapshot.dimension.expect("main vector dimension"),
        )?;
        Ok(Self {
            layout: snapshot.layout,
            generation: snapshot.vector_generation,
            main_through: self.main_through,
            main: self.main.clone(),
            tail,
        })
    }

    pub(in crate::retrieval) fn partitioned_for(
        &self,
        snapshot: &RetrievalIndex,
        opts: RecallOptions,
    ) -> bool {
        self.main.is_some()
            && self.layout == snapshot.layout
            && self.generation <= snapshot.vector_generation
            && snapshot.vector_ids.len() > opts.exact_threshold as usize
    }
    pub(in crate::retrieval) fn search_batch(
        &self,
        snapshot: &RetrievalIndex,
        queries: &[&[f32]],
        opts: RecallOptions,
    ) -> Result<Vec<Vec<RecallHit>>> {
        Ok(self
            .search_batch_with_recompute(
                snapshot,
                queries,
                opts,
                crate::retrieval::RecomputeOptions {
                    max_recompute: 0,
                    ..Default::default()
                },
                |_| Ok(std::collections::HashMap::new()),
            )?
            .0)
    }

    pub(in crate::retrieval) fn search_batch_with_recompute(
        &self,
        snapshot: &RetrievalIndex,
        queries: &[&[f32]],
        opts: RecallOptions,
        recompute_opts: crate::retrieval::RecomputeOptions,
        recompute: impl FnMut(&[&str]) -> Result<std::collections::HashMap<String, Arc<Vec<f32>>>>,
    ) -> Result<(Vec<Vec<RecallHit>>, crate::retrieval::rows::RecomputeStats)> {
        snapshot.vectors.verify()?;
        if !self.partitioned_for(snapshot, opts) {
            return snapshot.vectors.scores_batch_with_recompute(
                queries,
                opts.vector_limit,
                true,
                recompute_opts,
                |g| snapshot.vector_name(g),
                recompute,
            );
        }
        use rayon::prelude::*;
        let hits = queries
            .par_iter()
            .map(|query| self.partitioned(snapshot, query, opts))
            .collect::<Result<Vec<_>>>()?;
        Ok((hits, crate::retrieval::rows::RecomputeStats::default()))
    }

    fn partitioned(
        &self,
        snapshot: &RetrievalIndex,
        query: &[f32],
        opts: RecallOptions,
    ) -> Result<Vec<RecallHit>> {
        let active = &snapshot.vector_ids;
        let since = self.generation;
        let delta = active.range((Excluded(since), Unbounded));
        let mut scores = Vec::new();
        {
            let live_tail = if snapshot.vector_generation == self.generation {
                self.tail.as_ref().map_or(0, |s| s.ids.len())
            } else {
                active
                    .range((Excluded(self.main_through), Included(self.generation)))
                    .count()
            };
            let live_main =
                active.len() - live_tail - active.range((Excluded(since), Unbounded)).count();
            for (segment, live) in [
                (self.main.as_deref(), live_main),
                (self.tail.as_ref(), live_tail),
            ] {
                let Some(segment) = segment else { continue };
                // A retired ID can consume a native top-K slot before filtering.
                let removed = segment.ids.len() - live;
                for (doc, score) in
                    segment.search(query, opts.vector_limit.saturating_add(removed))?
                {
                    if let Some(id) = snapshot.names.get(doc) {
                        scores.push((id, score));
                    }
                }
            }
        }
        for generation in delta {
            let id = snapshot.vector_name(generation);
            let v = snapshot.vectors.get(generation, query.len());
            scores.push((id, f64::from(dot(query, &v))));
        }
        Ok(top_scores(scores, opts.vector_limit)
            .into_iter()
            .map(|(id, score)| RecallHit {
                id: id.to_owned(),
                score,
            })
            .collect())
    }
}

// A cache is valid only for this exact WAL prefix and native recall configuration.
// The native manifest and this stamp are published in that order. On any mismatch
// search keeps using the pinned SQ8 rows during the background rebuild.
#[derive(serde::Serialize, serde::Deserialize, PartialEq)]
struct Stamp {
    cursor: crate::RevisionCursor,
    options: RecallOptions,
    generation: u64,
    count: usize,
    dim: u32,
}
impl Stamp {
    // RevisionCursor gained a logical checksum. Reject earlier bincode
    // layouts before decoding their variable-length document directories.
    const MAGIC: &[u8] = b"MHSCN002";

    fn read(path: &std::path::Path) -> Option<(Self, super::DocNumbers)> {
        let bytes = std::fs::read(path.join("memoryh.stamp")).ok()?;
        let bytes = bytes.strip_prefix(Self::MAGIC)?;
        let (payload, crc) = bytes.split_at_checked(bytes.len().checked_sub(4)?)?;
        if crc32fast::hash(payload) != u32::from_le_bytes(crc.try_into().ok()?) {
            return None;
        }
        bincode::deserialize(payload).ok()
    }

    fn accepts(&self, desired: &Self, directory: &std::path::Path) -> bool {
        if self.options != desired.options
            || self.dim != desired.dim
            || self.generation > desired.generation
        {
            return false;
        }
        if self.cursor == desired.cursor {
            return self.generation == desired.generation && self.count == desired.count;
        }
        if desired.generation - self.generation >= (self.count / 8).max(512) as u64 {
            return false;
        }
        let mut cursor = self.cursor;
        cursor
            .frames(directory, desired.cursor.position, u64::MAX, |_, _| Ok(()))
            .is_ok()
            && cursor == desired.cursor
    }
    fn save(&self, path: &std::path::Path, base: &ScannVectors) -> crate::Result<()> {
        use std::io::Write;
        if base.lib.save.is_none() {
            return Ok(());
        }
        std::fs::create_dir_all(path)?;
        let stamp = path.join("memoryh.stamp");
        if stamp.try_exists()? {
            std::fs::remove_file(&stamp)?;
            std::fs::File::open(path)?.sync_all()?;
        }
        if base.save(path)? {
            let mut tmp = tempfile::NamedTempFile::new_in(path)?;
            let bytes = bincode::serialize(&(self, &base.ids)).map_err(super::scann_error)?;
            tmp.write_all(Self::MAGIC)?;
            tmp.write_all(&bytes)?;
            tmp.write_all(&crc32fast::hash(&bytes).to_le_bytes())?;
            tmp.as_file().sync_all()?;
            tmp.persist(stamp).map_err(|e| e.error)?;
            std::fs::File::open(path)?.sync_all()?;
        }
        Ok(())
    }
}

pub(crate) struct VectorIndex {
    pub(crate) library: Arc<ScannLibrary>,
    base: Arc<RwLock<Arc<ScannBase>>>,
    signal: Option<mpsc::SyncSender<()>>,
    worker: Option<JoinHandle<()>>,
}

impl VectorIndex {
    pub(crate) fn open(store: SharedStore, library: Arc<ScannLibrary>) -> Result<Self> {
        let snapshot = store.retrieval_snapshot()?;
        // A reopened checkpoint already serves exact queries from mapped vectors.
        // Train the partitioned base outside the directory-open critical path.
        let needs_build = snapshot.vector_ids.len() > library.options.exact_threshold as usize;
        let base = Arc::new(RwLock::new(Arc::new(ScannBase::default())));
        if !library.path.is_file() {
            return Ok(Self {
                library,
                base,
                signal: None,
                worker: None,
            });
        }
        let cache_dir = store.directory()?.join(".memoryh-scann-v1");
        let published = Arc::clone(&base);
        let lib = Arc::clone(&library);
        let (tx, rx) = mpsc::sync_channel(1);
        let worker = thread::Builder::new().name("memoryh-scann".into()).spawn(move || {
            while rx.recv().is_ok() {
                // Coalesce notifications before taking the latest durable snapshot.
                thread::sleep(Duration::from_millis(50));
                if matches!(rx.try_recv(), Err(mpsc::TryRecvError::Disconnected)) {
                    break;
                }
                if let Err(error) = Self::publish(&store, &lib, &published, &cache_dir) {
                    eprintln!("MemoryH vector rebuild failed: {error}. Continuing with the previous base and exact delta.");
                }
            }
        })?;
        if needs_build {
            let _ = tx.try_send(());
        }
        Ok(Self {
            library,
            base,
            signal: Some(tx),
            worker: Some(worker),
        })
    }

    fn publish(
        store: &SharedStore,
        library: &Arc<ScannLibrary>,
        published: &RwLock<Arc<ScannBase>>,
        path: &std::path::Path,
    ) -> Result<()> {
        let (snapshot, _, cursor) = store.retrieval_with_heads()?;
        let current = Arc::clone(&published.read().unwrap());
        if snapshot.vector_ids.len() <= library.options.exact_threshold as usize
            && current.main.is_none()
        {
            return Ok(());
        }
        if snapshot.layout != current.layout || snapshot.vector_generation != current.generation {
            let stamp = Stamp {
                cursor,
                options: library.options,
                generation: snapshot.vector_generation,
                count: snapshot.vector_ids.len(),
                dim: snapshot.dimension.unwrap_or(0) as u32,
            };
            let mut current = current;
            if current.main.is_none()
                && stamp.count > library.options.exact_threshold as usize
                && let Some((saved, ids)) = Stamp::read(path)
                && ids.len() == saved.count
                && {
                    let directory = store.directory()?;
                    let _layout = store.pin_layout();
                    saved.accepts(&stamp, &directory)
                }
                && let Some(main) = ScannVectors::restore(library, path, ids, saved.dim)
            {
                current = Arc::new(ScannBase {
                    layout: snapshot.layout,
                    generation: saved.generation,
                    main_through: saved.generation,
                    main: Some(Arc::new(main)),
                    tail: None,
                });
                *published.write().unwrap() = current.clone();
                if saved.generation == stamp.generation {
                    return Ok(());
                }
            }
            let next = current.updated(library, &snapshot)?;
            if next.main_through == stamp.generation
                && let Some(base) = &next.main
                && let Err(e) = stamp.save(path, base)
            {
                eprintln!("MemoryH ScaNN cache write failed: {e}");
            }
            *published.write().unwrap() = Arc::new(next);
        }
        Ok(())
    }

    pub(crate) fn after_commit(&self) {
        // Full means an update is already queued. Search remains correct with an old base.
        if let Some(signal) = &self.signal {
            let _ = signal.try_send(());
        }
    }

    pub(crate) fn current(&self) -> Arc<ScannBase> {
        Arc::clone(&self.base.read().unwrap())
    }
}

impl Drop for VectorIndex {
    fn drop(&mut self) {
        drop(self.signal.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Memory, Mutation, Options, Query, Store};
    use std::time::Instant;

    fn memory(id: &str, key: &str) -> Memory {
        Memory {
            meta: None,
            id: id.into(),
            key: key.into(),
            source: String::new(),
            body: id.into(),
        }
    }

    #[test]
    fn native_stamp_requires_a_matching_version_and_checksum() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("memoryh.stamp");
        let stamp = Stamp {
            cursor: Default::default(),
            options: Default::default(),
            generation: 1,
            count: 1,
            dim: 2,
        };
        let ids = super::super::DocNumbers::Small(vec![1]);
        let mut bytes = bincode::serialize(&(&stamp, &ids)).unwrap();
        bytes.extend(crc32fast::hash(&bytes).to_le_bytes());
        std::fs::write(&path, &bytes)?;
        assert!(Stamp::read(dir.path()).is_none());
        let mut versioned = [Stamp::MAGIC, &bytes].concat();
        std::fs::write(&path, &versioned)?;
        let (found, ids) = Stamp::read(dir.path()).unwrap();
        assert!(found == stamp);
        assert_eq!(ids.len(), 1);
        *versioned.last_mut().unwrap() ^= 1;
        std::fs::write(path, versioned)?;
        assert!(Stamp::read(dir.path()).is_none());
        Ok(())
    }

    #[test]
    #[ignore = "requires the native ScaNN shared library"]
    fn crossing_upward_reads_the_entire_snapshot_while_main_builds() {
        let opts = RecallOptions {
            exact_threshold: 2,
            vector_limit: 2,
            ..Default::default()
        };
        let lib = ScannLibrary::load(&ScannLibrary::default_path(), opts).unwrap();
        let mut snapshot = RetrievalIndex::default();
        for (id, row) in [("a", [1., 0.]), ("b", [0.9, 0.1])] {
            snapshot.insert(id, id, "", Some(row.into()));
        }
        let base = ScannBase::build(&lib, &snapshot).unwrap();
        assert!(base.main.is_none());
        snapshot.insert("new", "new", "", Some(vec![0., 1.]));
        let hits = base
            .search_batch(&snapshot, &[&[1., 0.]], opts)
            .unwrap()
            .remove(0);
        assert_eq!(
            hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
            ["a", "b"]
        );
    }

    #[test]
    #[ignore = "requires the native ScaNN shared library"]
    fn shrinking_partitioned_main_is_exact_before_and_after_publication() {
        let opts = RecallOptions {
            vector_limit: 32,
            exact_threshold: 31,
            ..Default::default()
        };
        let lib = ScannLibrary::load(&ScannLibrary::default_path(), opts).unwrap();
        let mut snapshot = RetrievalIndex::default();
        for i in 0..32 {
            let angle = i as f32 * 0.1;
            let id = format!("v{i:02}");
            snapshot.insert(&id, &id, "", Some(vec![angle.cos(), angle.sin()]));
        }
        let main = ScannBase::build(&lib, &snapshot).unwrap();
        snapshot.remove("v00");
        let check = |base: &ScannBase| {
            let hits = base
                .search_batch(&snapshot, &[&[1., 0.]], opts)
                .unwrap()
                .remove(0);
            assert_eq!(hits.len(), 31);
            assert_eq!(hits[0].id, "v01");
        };
        check(&main);
        let merged = main.updated(&lib, &snapshot).unwrap();
        assert!(merged.tail.is_none());
        assert!(merged.main.is_none());
        check(&merged);
    }

    #[test]
    #[ignore = "requires the native ScaNN shared library"]
    fn native_publication_tracks_wal_layout_even_if_generation_is_unchanged() -> Result<()> {
        let opts = RecallOptions {
            vector_limit: 2,
            exact_threshold: 1,
            ..Default::default()
        };
        let lib = ScannLibrary::load(&ScannLibrary::default_path(), opts)?;
        let dir = tempfile::tempdir()?;
        let store = Store::open(dir.path(), Options::default())?.into_shared();
        store.apply_with_embeddings(
            &[
                Mutation::Put(memory("a", "a")),
                Mutation::Put(memory("b", "b")),
            ],
            &[Some(&[1., 0.]), Some(&[0., 1.])],
        )?;
        let path = dir.path().join(".memoryh-scann-v1");
        let published = RwLock::new(Arc::new(ScannBase::default()));
        VectorIndex::publish(&store, &lib, &published, &path)?;
        let base = published.read().unwrap().clone();
        let before = store.retrieval_snapshot()?;
        assert!(base.partitioned_for(&before, opts));
        assert_eq!(store.compact_vectors()?.compacted_vectors, 2);
        let after = store.retrieval_snapshot()?;
        assert_eq!(before.vector_generation, after.vector_generation);
        assert!(base.partitioned_for(&before, opts));
        assert!(!base.partitioned_for(&after, opts));
        VectorIndex::publish(&store, &lib, &published, &path)?;
        assert!(published.read().unwrap().partitioned_for(&after, opts));
        Ok(())
    }

    #[test]
    #[ignore = "requires the native ScaNN shared library"]
    fn published_main_tail_and_inflight_delta_respect_snapshot_and_survive_reopen() {
        let opts = RecallOptions {
            vector_limit: 3,
            exact_threshold: 1,
            partitions_to_search: Some(16),
            ..Default::default()
        };
        let lib = ScannLibrary::load(&ScannLibrary::default_path(), opts).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path(), Options::default())
            .unwrap()
            .into_shared();
        let axis = [1., 0.];
        let query = || Query {
            text: "",
            embedding: Some(&axis),
        };
        let put = |id: &str| Mutation::Put(memory(id, id));
        store
            .apply_with_embeddings(
                &[put("a"), put("b"), put("c"), put("d")],
                &[
                    Some(&[1., 0.]),
                    Some(&[0.9, 0.1]),
                    Some(&[0.8, 0.2]),
                    Some(&[0.7, 0.3]),
                ],
            )
            .unwrap();
        let manager = VectorIndex::open(store.clone(), lib.clone()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let initial = loop {
            let base = manager.current();
            if base.main.is_some() {
                break base;
            }
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(5));
        };
        let before = store.retrieval_snapshot().unwrap();
        let ids = |base: &ScannBase, data: &RetrievalIndex| {
            let pool = data.candidates(&[query()], &lib, base).unwrap();
            pool.lanes[0]
                .vector
                .iter()
                .map(|h| h.id.clone())
                .collect::<Vec<_>>()
        };
        let cache_dir = dir.path().join(".memoryh-scann-v1");
        let (stamp, doc_ids) = Stamp::read(&cache_dir).expect("native base saved");
        let restored = ScannVectors::restore(&lib, &cache_dir, doc_ids, stamp.dim)
            .expect("native base restored");
        assert_eq!(
            restored.search(&axis, 3).unwrap(),
            initial.main.as_ref().unwrap().search(&axis, 3).unwrap()
        );
        let replace = Mutation::Replace {
            expected_id: "a".into(),
            memory: memory("a2", "a"),
        };
        store
            .apply_with_embeddings(&[replace, put("e")], &[Some(&axis), Some(&[0., 1.])])
            .unwrap();
        let middle = store.retrieval_snapshot().unwrap();
        assert_eq!(ids(&initial, &middle), ["a2", "b", "c"]);
        let await_publish = |generation| {
            manager.after_commit();
            let start = Instant::now();
            loop {
                let publication = manager.current();
                if publication.generation == generation {
                    break publication;
                }
                assert!(start.elapsed() < Duration::from_secs(10));
                thread::sleep(Duration::from_millis(5));
            }
        };
        let second = await_publish(middle.vector_generation);
        assert!(Arc::ptr_eq(
            initial.main.as_ref().unwrap(),
            second.main.as_ref().unwrap()
        ));
        assert_eq!(second.tail.as_ref().unwrap().ids.len(), 2);
        assert_eq!(ids(&initial, &before), ["a", "b", "c"]);
        assert_eq!(ids(&second, &before), ["a", "b", "c"]);
        let retract = |key: &str, expected: &str| Mutation::Retract {
            key: key.into(),
            expected_id: expected.into(),
        };
        store
            .apply_with_embeddings(
                &[retract("a", "a2"), retract("b", "b"), put("f")],
                &[None, None, Some(&axis)],
            )
            .unwrap();
        let latest = store.retrieval_snapshot().unwrap();
        // First two main hits and the best tail hit have retired. The just-written
        // exact delta must still fill top K ahead of the surviving main neighbors.
        assert_eq!(ids(&second, &latest), ["f", "c", "d"]);
        assert_eq!(ids(&second, &middle), ["a2", "b", "c"]);
        let third = await_publish(latest.vector_generation);
        assert_eq!(ids(&third, &latest), ["f", "c", "d"]);
        drop(manager);
        drop(store);
        let store = Store::open(dir.path(), Options::default())
            .unwrap()
            .into_shared();
        let rebuilt = VectorIndex::open(store.clone(), lib.clone()).unwrap();
        let reopened = store.retrieval_snapshot().unwrap();
        assert_eq!(ids(&rebuilt.current(), &reopened), ["f", "c", "d"]);
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let publication = rebuilt.current();
            if publication.generation == reopened.vector_generation {
                assert!(publication.main.is_some());
                assert_eq!(
                    publication.main_through, initial.main_through,
                    "cached partition and exact WAL delta should survive reopen"
                );
                assert_eq!(ids(&publication, &reopened), ["f", "c", "d"]);
                break;
            }
            assert!(
                Instant::now() < deadline,
                "reopen did not schedule ScaNN training"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }
}
