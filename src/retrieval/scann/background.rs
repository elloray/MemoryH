//! A published immutable base plus the query snapshot's still-live, newer vectors.
use std::ops::Bound::{Excluded, Included, Unbounded};
use std::sync::{Arc, RwLock, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::{RecallOptions, ScannLibrary, ScannVectors};
use crate::retrieval::{RecallHit, RetrievalIndex, dot, top_scores};
use crate::{Result, SharedStore};

#[derive(Default)]
pub(crate) struct ScannBase {
    generation: u64,
    main_through: u64,
    main: Option<Arc<ScannVectors>>,
    // Live additions after main_through through generation (exclusive, inclusive).
    tail: Option<ScannVectors>,
}

impl ScannBase {
    pub(crate) fn build(lib: &Arc<ScannLibrary>, snapshot: &RetrievalIndex) -> Result<Self> {
        let main = match snapshot.dimension {
            Some(dim) if snapshot.vector_ids.len() > lib.options.exact_threshold as usize => {
                snapshot.vectors.verify()?;
                let (ids, rows) = snapshot.vectors.pack(snapshot.vector_ids.len(), dim, |g| {
                    snapshot.vector_ids.get(&g)
                });
                ScannVectors::build_packed(lib, ids, rows, dim)?.map(Arc::new)
            }
            _ => None,
        };
        Ok(Self {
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
            generation: snapshot.vector_generation,
            main_through: self.main_through,
            main: self.main.clone(),
            tail,
        })
    }

    #[cfg(test)]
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
        let exact = snapshot.vector_ids.len() <= opts.exact_threshold as usize;
        if exact || self.main.is_none() || self.generation > snapshot.vector_generation {
            return snapshot.vectors.scores_batch_with_recompute(
                queries,
                opts.vector_limit,
                exact,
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
                if let Err(error) = Self::publish(&store, &lib, &published) {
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
    ) -> Result<()> {
        let snapshot = store.retrieval_snapshot()?;
        let current = Arc::clone(&published.read().unwrap());
        if snapshot.vector_ids.len() <= library.options.exact_threshold as usize
            && current.main.is_none()
        {
            return Ok(());
        }
        if snapshot.vector_generation != current.generation {
            let next = current.updated(library, &snapshot)?;
            *published.write().unwrap() = Arc::new(next);
        }
        Ok(())
    }

    pub(crate) fn after_commit(&self) {
        // Full means an update is already queued. Search remains correct with an old base.
        let _ = self.signal.as_ref().unwrap().try_send(());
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
            id: id.into(),
            key: key.into(),
            source: String::new(),
            body: id.into(),
        }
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
            if publication.main.is_some() {
                assert_eq!(publication.generation, reopened.vector_generation);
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
