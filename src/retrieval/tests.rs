#[cfg(feature = "engine")]
use super::scann::ScannVectors;
use super::*;

thread_local! {
    pub(super) static KEY_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

mod context_tests {
    use super::*;
    use crate::{Memory, Mutation, Options, Store};

    #[test]
    fn sparse_context_filters_only_resolve_nearby_turns() {
        let mut index = RetrievalIndex::default();
        for n in 0..1024 {
            let id = format!("D:{n}");
            let picked = matches!(n, 1 | 500 | 1000);
            index.insert(&id, &id, if picked { "bread" } else { "Barbara" }, None);
            index.set_facets(
                &id,
                &id,
                "",
                Some(&crate::MemoryMeta {
                    tags: if picked {
                        vec!["rare".into(), "all".into()]
                    } else {
                        vec!["all".into()]
                    },
                    timestamp_ms: Some(if picked { 1 } else { 2 }),
                    ..Default::default()
                }),
            );
        }
        let mut filter = MemoryFilter {
            tags: vec!["all".into(), "absent".into()],
            ..Default::default()
        };
        KEY_LOOKUPS.set(0);
        let empty = RetrievalIndex::visible_context(std::borrow::Cow::Borrowed(&index), &filter);
        assert!(matches!(empty, std::borrow::Cow::Borrowed(_)));
        assert_eq!(KEY_LOOKUPS.get(), 0);
        filter.tags[1] = "rare".into();
        let check = |view: &RetrievalIndex| {
            let count = KEY_LOOKUPS.get();
            assert!(
                count <= 3 * (context::MAX_DISTANCE + 2) as usize,
                "resolved {count} keys"
            );
            for id in ["D:1", "D:500", "D:1000"] {
                assert!(view.context.sessions.context(id).is_empty());
                assert!(!index.context.sessions.context(id).is_empty());
            }
        };
        KEY_LOOKUPS.set(0);
        check(&RetrievalIndex::visible_context(
            std::borrow::Cow::Borrowed(&index),
            &filter,
        ));
        #[cfg(feature = "engine")]
        {
            KEY_LOOKUPS.set(0);
            check(&index.for_query(&crate::engine::QueryContext {
                as_of_ms: Some(1),
                ..Default::default()
            }));
        }
    }

    #[test]
    fn dense_postings_can_have_a_sparse_intersection_of_session_turns() {
        let mut index = RetrievalIndex::default();
        for n in 0..1024 {
            let id = format!("D:{n}");
            let picked = matches!(n, 1 | 501 | 1001);
            let mut tags = vec![if n % 2 == 0 { "even" } else { "odd" }.to_owned()];
            if picked {
                tags.push("even".into());
            } else {
                tags.push("ordinary".into());
            }
            let body = if n % 4 == 0 { "Barbara" } else { "bread" };
            index.insert(&id, &id, body, None);
            index.set_facets(
                &id,
                &id,
                "",
                Some(&crate::MemoryMeta {
                    tags,
                    timestamp_ms: Some(if picked { 1 } else { 2 }),
                    ..Default::default()
                }),
            );
            // Undated, non-session records keep the overall visible count high.
            let note = format!("note{n}");
            index.insert(&note, &note, "bread", None);
        }
        let check = |view: &RetrievalIndex| {
            let count = KEY_LOOKUPS.get();
            assert!(count <= 6, "resolved {count} keys for three visible turns");
            for id in ["D:1", "D:501", "D:1001"] {
                assert!(view.context.sessions.context(id).is_empty());
                assert!(!index.context.sessions.context(id).is_empty());
            }
        };
        let mut filter = MemoryFilter {
            tags: vec!["even".into(), "odd".into()],
            ..Default::default()
        };
        assert_eq!(
            index
                .facets
                .sparse_docs(&filter, index.count)
                .unwrap()
                .len(),
            3
        );
        assert_eq!(
            index.lexical_filtered("bread", 10, &filter).unwrap().len(),
            3
        );
        KEY_LOOKUPS.set(0);
        check(&RetrievalIndex::visible_context(
            std::borrow::Cow::Borrowed(&index),
            &filter,
        ));
        filter.tags.push("ordinary".into());
        assert_eq!(index.facets.sparse_docs(&filter, index.count), Some(vec![]));
        KEY_LOOKUPS.set(0);
        let empty = RetrievalIndex::visible_context(std::borrow::Cow::Borrowed(&index), &filter);
        assert!(matches!(empty, std::borrow::Cow::Borrowed(_)));
        assert_eq!(KEY_LOOKUPS.get(), 0);
        #[cfg(feature = "engine")]
        {
            KEY_LOOKUPS.set(0);
            check(&index.for_query(&crate::engine::QueryContext {
                as_of_ms: Some(1),
                ..Default::default()
            }));
        }
    }

    fn put(id: &str, key: &str, body: &str) -> Mutation {
        Mutation::Put(Memory {
            meta: None,
            id: id.into(),
            key: key.into(),
            body: body.into(),
            source: "2023-06-01".into(),
        })
    }

    #[test]
    #[cfg(feature = "engine")]
    fn scoped_sessions_and_vector_masks_match_a_visible_only_rebuild() {
        use crate::engine::{QueryContext, session_date};
        let day = session_date("2025-01-02").unwrap();
        let start = day.midnight().assume_utc().unix_timestamp() * 1000;
        let mut index = RetrievalIndex::default();
        let mut rows = Vec::new();
        for n in 0..320 {
            let id = format!("D:{n}");
            let mut tags = vec![];
            if n % 79 == 11 {
                tags.push("rare".into());
            }
            if n % 13 != 0 {
                tags.push("common".into());
            }
            let meta = crate::MemoryMeta {
                namespace: (n % 5 == 0).then(|| "blue".into()),
                tags,
                timestamp_ms: (n % 11 != 0).then_some(start + n),
                ..Default::default()
            };
            let key = crate::metadata::index_key(&id, Some(&meta)).into_owned();
            let body = if n % 3 == 0 {
                format!("Name{n}")
            } else {
                "bread".into()
            };
            index.insert(&id, &key, &body, (n % 7 != 0).then(|| vec![1., 0.]));
            index.set_facets(&id, &id, "", Some(&meta));
            rows.push((id, key, meta));
        }
        for n in [1, 21, 100, 301] {
            index.remove(&format!("D:{n}"));
        }
        for offset in [-1, 1, 153, 318, 321] {
            for tags in [vec![], vec!["common"], vec!["rare"], vec!["common", "rare"]] {
                for namespace in [None, Some("blue".to_owned())] {
                    let mut q = QueryContext {
                        as_of_ms: Some(start + offset),
                        filter: MemoryFilter {
                            namespace,
                            tags: tags.iter().map(|t| t.to_string()).collect(),
                        },
                        ..Default::default()
                    };
                    q.session_dates
                        .insert("D:11".into(), day.next_day().unwrap());
                    let view = index.for_query(&q);
                    let mut expected = context::SessionAnchors::default();
                    let mut visible_keys = Vec::new();
                    let mut count = 0;
                    let pages = view.facets.vector_pages(&view, &q.filter);
                    for (id, key, meta) in &rows {
                        let Some(doc) = index.document(id) else {
                            continue;
                        };
                        let visible = q.filter.matches(Some(meta))
                            && q.visible_time(id, index.record_time(id));
                        assert_eq!(view.matches_filter(id, &q.filter), visible);
                        if let Some(row) = doc.vector {
                            let row = row - 1;
                            assert_eq!(
                                pages
                                    .get(&(row / 128))
                                    .is_some_and(|p| p & (1 << (row % 128)) != 0),
                                visible
                            );
                            count += usize::from(visible);
                        }
                        if visible {
                            expected.set(
                                key,
                                doc.number,
                                Some(index.context.sessions.anchors(key, doc.number).to_vec()),
                            );
                            visible_keys.push(key);
                        }
                    }
                    assert_eq!(view.facets.matching_vectors(&view, &q.filter), count);
                    for key in visible_keys {
                        assert_eq!(
                            view.context.sessions.context(key),
                            expected.context(key),
                            "{key} at {offset} with {:?}",
                            q.filter
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn host_dictionaries_keep_order_and_only_session_anchors_are_retained() {
        let mut meta = crate::MemoryMeta {
            entities: (0..256).map(|i| format!("name{i}")).collect(),
            ..Default::default()
        };
        meta.entities.extend([" ".into(), "name0".into()]);
        let expected = (244..256)
            .rev()
            .map(|i| format!("name{i}"))
            .collect::<Vec<_>>();
        let turn = PreparedText::new("A:1", "I met Alice", Some(&meta));
        assert_eq!(turn.anchors, expected);
        let note = PreparedText::new("profile", "I met Alice", Some(&meta));
        assert!(note.anchors.is_empty());
    }

    #[test]
    fn named_phrases_keep_word_boundaries_and_sentence_boundaries() {
        assert!(context::entities("我姐叫王琳。").contains(&"王琳".into()));
        assert!(context::entities("王琳推荐张医生。").contains(&"张医生".into()));
        assert_eq!(
            context::entities("Alice. Bob moved to West  Lake with his ZX-42."),
            ["Alice", "Bob", "West Lake", "ZX-42"]
        );
        assert!(
            context::entities("他提到《山海经》。")
                .iter()
                .any(|s| s == "山海经")
        );
    }

    #[test]
    fn inherited_match_contributes_one_quarter_and_never_stacks_with_body_frequency() {
        let mut index = RetrievalIndex::default();
        index.insert("first", "D1:1", "Bob", None);
        index.insert("pronoun", "D1:2", "ok", None);
        index.insert("again", "D1:3", "Bob", None);
        let scores: std::collections::HashMap<_, _> = index
            .lexical_scores("Bob", 3)
            .unwrap()
            .into_iter()
            .collect();
        assert_eq!(scores.len(), 3);
        assert!(scores["first"] > 0.);
        assert_eq!(scores["again"], scores["first"]);
        assert!((scores["pronoun"] / scores["first"] - 0.25).abs() < 1e-9);
    }

    #[test]
    fn weighted_anchor_survives_ten_turns_but_not_another_session_or_retraction() {
        let dir = tempfile::tempdir().unwrap();
        let opts = Options {
            segment_bytes: 130,
            ..Default::default()
        };
        let mut store = Store::open(dir.path(), opts.clone()).unwrap();
        store.apply(&[put("a", "D1:1", "Bob visited.")]).unwrap();
        let filler: Vec<_> = (2..=10)
            .map(|n| put(&format!("f{n}"), &format!("D1:{n}"), "ok"))
            .collect();
        store.apply(&filler).unwrap();
        store
            .apply(&[
                put("home", "D1:11", "他说刚搬去杭州西湖区。"),
                put("other", "D2:11", "他也搬家了。"),
            ])
            .unwrap();
        store.apply(&[put("late", "D1:18", "far away")]).unwrap();
        let hits = store.search_keywords("Bob", 64).unwrap();
        assert_eq!(hits.first().unwrap(), "a");
        assert!(hits.contains(&"home".into()));
        assert!(!hits.contains(&"late".into()) && !hits.contains(&"other".into()));
        assert_eq!(
            store.get("D1:11").unwrap().unwrap().memory.body,
            "他说刚搬去杭州西湖区。"
        );
        drop(store);
        let mut store = Store::open(dir.path(), opts.clone()).unwrap();
        assert_eq!(store.search_keywords("Bob", 64).unwrap(), hits);
        let Mutation::Put(memory) = put("aa", "D1:1", "Carol visited.") else {
            unreachable!()
        };
        store
            .apply(&[Mutation::Replace {
                expected_id: "a".into(),
                memory,
            }])
            .unwrap();
        assert!(store.search_keywords("Bob", 64).unwrap().is_empty());
        assert!(
            store
                .search_keywords("Carol", 64)
                .unwrap()
                .contains(&"home".into())
        );
        store
            .apply(&[Mutation::Retract {
                key: "D1:1".into(),
                expected_id: "aa".into(),
            }])
            .unwrap();
        drop(store);
        let store = Store::open(dir.path(), opts).unwrap();
        assert!(store.search_keywords("Carol", 64).unwrap().is_empty());
    }

    #[test]
    #[cfg(feature = "engine")]
    fn envelopes_follow_input_order_and_deduplicate_after_contextualization() {
        let batch = [
            put("a", "D3:1", "Alice met Bob."),
            put("b", "D3:2", "he left."),
            put("c", "D4:2", "he left."),
        ];
        let mut sessions = context::SessionAnchors::default();
        crate::inference::encode_inputs(
            batch.iter().map(|m| {
                sessions
                    .envelope(
                        m,
                        &match m {
                            crate::Mutation::Put(m)
                            | crate::Mutation::Replace { memory: m, .. } => {
                                context::entities(&m.body)
                            }
                            _ => Vec::new(),
                        },
                        |s| Ok(s.into()),
                    )
                    .unwrap()
            }),
            |texts| {
                assert_eq!(texts.len(), 3);
                assert!(texts[1].contains("Bob"));
                assert!(texts[1].contains("2023-06-01"));
                assert!(!texts[2].contains("Bob"));
                assert!(texts[1].ends_with("he left."));
                Ok(vec![vec![1.]; 3])
            },
        )
        .unwrap();
    }
}

#[cfg(test)]
mod lexical_tests {
    use super::*;
    #[cfg(feature = "engine")]
    #[test]
    fn personal_keyword_hits_follow_live_speaker_turns_across_corrections() {
        let mut index = RetrievalIndex::default();
        index.insert("u", "turn:0", "user: I joined a studio.", None);
        index.insert("a", "turn:1", "assistant: The studio sounds good.", None);
        let old = index.clone();
        index.remove("u");
        index.insert(
            "updated",
            "turn:0",
            "assistant: The studio is closed.",
            None,
        );
        let personal = |index: &RetrievalIndex| {
            index
                .lexical_scores_matching("studio", 1, None, |n| index.user_turns.has(n))
                .unwrap()
                .into_iter()
                .map(|(id, _)| id.to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(personal(&old), ["u"]);
        assert!(personal(&index).is_empty());
        assert_eq!(index.lexical("studio", 2).unwrap().len(), 2);
    }

    #[test]
    fn equal_bm25_scores_at_cutoff_keep_lexical_id_order() {
        let mut index = RetrievalIndex::default();
        for id in ["z", "y", "x", "b", "a", "c"] {
            index.insert(id, id, "same", None);
        }
        assert_eq!(index.lexical("same", 3).unwrap(), ["a", "b", "c"]);
        index.remove("b");
        assert_eq!(index.lexical("same", 3).unwrap(), ["a", "c", "x"]);
    }
}

#[cfg(all(test, feature = "engine"))]
mod candidate_tests {
    use super::*;

    #[test]
    fn stale_context_competes_by_relevance_without_displacing_the_sq8_boundary() -> Result<()> {
        use crate::{Memory, Mutation, Options, Store, VectorStorage};
        let dir = tempfile::tempdir()?;
        let options = Options {
            vector_storage: VectorStorage::CompactSq8,
            segment_bytes: 64,
            ..Default::default()
        };
        let mut store = Store::open(dir.path(), options.clone())?;
        let put = |id: &str, body: &str| {
            Mutation::Put(Memory {
                id: id.into(),
                key: id.into(),
                body: body.into(),
                ..Default::default()
            })
        };
        let old = [0., 1.];
        let near = [0.8, 0.6];
        let mut edits = Vec::new();
        for session in ["A", "B"] {
            let first = format!("{session}:1");
            let mut turns = vec![put(&first, "Barbara")];
            for n in 2..=17 {
                let id = format!("{session}:{n}");
                turns.push(put(
                    &id,
                    if id == "A:2" {
                        "unique bakery"
                    } else {
                        "bakery"
                    },
                ));
            }
            store.apply_with_embeddings(&turns, &vec![Some(&old[..]); turns.len()])?;
            edits.push(Mutation::Retract {
                key: first.clone(),
                expected_id: first,
            });
        }
        let stable = (0..20)
            .map(|i| put(&format!("v{i:02}"), "music"))
            .collect::<Vec<_>>();
        store.apply_with_embeddings(&stable, &vec![Some(&near[..]); stable.len()])?;
        store.apply(&edits)?;
        drop(store);

        let store = Store::open(dir.path(), options)?;
        let index = &store.index.retrieval;
        assert_eq!(index.changed_context.len(), 32);
        let lib = ScannLibrary::load(
            &ScannLibrary::default_path(),
            scann::RecallOptions {
                vector_limit: 2,
                ..Default::default()
            },
        )?;
        let base = ScannBase::build(&lib, index)?;
        let run = |text, max_recompute| -> Result<_> {
            let mut requested = Vec::new();
            let pool = index.candidates_with_recompute(
                &[
                    Query {
                        text,
                        embedding: Some(&[1., 0.]),
                    },
                    Query {
                        text,
                        embedding: Some(&[1., 0.]),
                    },
                ],
                &lib,
                &base,
                &MemoryFilter::default(),
                RecomputeOptions {
                    max_recompute,
                    ..Default::default()
                },
                |ids| {
                    requested.extend(ids.iter().map(|s| s.to_string()));
                    Ok(ids
                        .iter()
                        .map(|&id| {
                            let v = if id == "A:2" {
                                [1., 0.]
                            } else if id.starts_with('v') {
                                near
                            } else {
                                old
                            };
                            (id.to_owned(), Arc::new(v.to_vec()))
                        })
                        .collect())
                },
            )?;
            assert_eq!(pool.recomputed_vectors, requested.len());
            assert_eq!(
                requested.iter().collect::<HashSet<_>>().len(),
                requested.len()
            );
            assert!(requested.len() <= max_recompute);
            Ok((pool, requested))
        };
        let (_, unrelated) = run("music", 16)?;
        assert_eq!(unrelated.len(), 16);
        assert!(
            unrelated.iter().all(|id| id.starts_with('v')),
            "{unrelated:?}"
        );
        let (mixed, requested) = run("unique bakery", 16)?;
        assert!(requested.iter().filter(|id| id.starts_with('v')).count() >= 12);
        assert!(mixed.lanes.iter().all(|lane| lane.vector[0].id == "A:2"));
        assert_eq!(run("unique", 1)?.1, ["A:2"]);
        assert!(run("unique", 0)?.1.is_empty());
        Ok(())
    }

    #[test]
    #[ignore = "requires the native ScaNN shared library"]
    fn partitioned_context_refinement_refills_a_demoted_top_hit() -> Result<()> {
        use crate::{Memory, Mutation, Options, Store, VectorStorage};
        let dir = tempfile::tempdir()?;
        let mut store = Store::open(
            dir.path(),
            Options::default().with_vector_storage(VectorStorage::CompactSq8),
        )?;
        let put = |id: &str, body: &str| {
            Mutation::Put(Memory {
                id: id.into(),
                key: id.into(),
                body: body.into(),
                ..Default::default()
            })
        };
        store.apply_with_embeddings(
            &[
                put("D:1", "Barbara"),
                put("D:2", "bread"),
                put("rival", "music"),
            ],
            &[None, Some(&[1., 0.]), Some(&[0.8, 0.6])],
        )?;
        let ops: Vec<_> = (0..19998).map(|i| put(&format!("v{i}"), "note")).collect();
        let rows: Vec<_> = (0..ops.len())
            .map(|i| {
                let angle = 1.0 + 4.0 * i as f32 / ops.len() as f32;
                [angle.cos(), angle.sin()]
            })
            .collect();
        store.apply_with_embeddings(
            &ops,
            &rows.iter().map(|v| Some(v.as_slice())).collect::<Vec<_>>(),
        )?;
        store.apply(&[Mutation::Retract {
            key: "D:1".into(),
            expected_id: "D:1".into(),
        }])?;
        let index = &store.index.retrieval;
        let lib = ScannLibrary::load(
            &ScannLibrary::default_path(),
            scann::RecallOptions {
                vector_limit: 1,
                partitions_to_search: Some(1000),
                ..Default::default()
            },
        )?;
        let base = ScannBase::build(&lib, index)?;
        assert!(base.partitioned_for(index, lib.options));
        let query = Query {
            text: "",
            embedding: Some(&[1., 0.]),
        };
        let hits = index.candidates_with_recompute(
            &[query],
            &lib,
            &base,
            &MemoryFilter::default(),
            RecomputeOptions {
                max_recompute: 1,
                ..Default::default()
            },
            |ids| {
                assert_eq!(ids, ["D:2"]);
                Ok(HashMap::from([("D:2".into(), Arc::new(vec![-1., 0.]))]))
            },
        )?;
        assert_eq!(hits.recomputed_vectors, 1);
        assert_eq!(hits.lanes[0].vector[0].id, "rival");
        Ok(())
    }

    #[test]
    #[ignore = "hot exact-search comparison with the native ScaNN library"]
    fn dense_blocks_match_native_exact_search_at_three_sizes() {
        let lib = ScannLibrary::load(&ScannLibrary::default_path(), Default::default()).unwrap();
        let mut seed = 42_u64;
        let mut vector = || {
            normalize((0..1024).map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 32) as i32) as f32 / i32::MAX as f32
            }))
            .unwrap()
        };
        let queries: Vec<_> = (0..16).map(|_| vector()).collect();
        let mut index = RetrievalIndex::default();
        for n in 1..=19_999 {
            let id = format!("v{n}");
            index.insert(&id, &id, "", Some(vector()));
            if ![419, 5000, 19_999].contains(&n) {
                continue;
            }
            let native = ScannVectors::build(
                &lib,
                index
                    .vector_entries(&Default::default())
                    .map(|(id, v)| (index.document(id).unwrap().number, v)),
                1024,
            )
            .unwrap()
            .unwrap();
            let mut block_times = Vec::new();
            let mut native_times = Vec::new();
            for i in 0..80 {
                let query = &queries[i % queries.len()];
                let time = std::time::Instant::now();
                let hits = index
                    .vectors
                    .scores_batch(&[query], 128, true, |g| index.vector_name(g))
                    .remove(0);
                let block = time.elapsed();
                let time = std::time::Instant::now();
                let ids = native.search(query, 128).unwrap();
                let native_elapsed = time.elapsed();
                for (id, score) in &ids {
                    let row = index
                        .vector(index.document(&index.names[id]).unwrap())
                        .unwrap();
                    assert!((score - f64::from(dot(&row, query))).abs() < 1e-5);
                }
                // FP32 implementations may exchange numerically tied neighbors.
                let cutoff = hits.last().unwrap().score;
                let names: HashSet<_> = ids.iter().map(|(id, _)| &index.names[id]).collect();
                assert_eq!(hits.len(), 128);
                assert_eq!(names.len(), 128);
                assert!(
                    hits.iter()
                        .all(|h| names.contains(h.id.as_str()) || h.score - cutoff < 1e-6)
                );
                if i >= queries.len() {
                    block_times.push(block);
                    native_times.push(native_elapsed);
                }
            }
            block_times.sort();
            native_times.sort();
            eprintln!(
                "{n} rows, 64 hot calls: block P50 {:?} P95 {:?}, native P50 {:?} P95 {:?}",
                block_times[31], block_times[60], native_times[31], native_times[60]
            );
        }
    }

    #[test]
    #[ignore = "requires the native ScaNN shared library"]
    fn default_recall_partitions_at_twenty_thousand_active_vectors() {
        let lib = ScannLibrary::load(&ScannLibrary::default_path(), Default::default()).unwrap();
        let mut index = RetrievalIndex::default();
        for i in 0..19_999 {
            let angle = std::f32::consts::TAU * i as f32 / 20_000.0;
            let id = i.to_string();
            index.insert(&id, &id, "", Some(vec![angle.cos(), angle.sin()]));
        }
        // Request every row to observe the scope of the default probe, independently of Top K.
        let probed_count = |index: &RetrievalIndex| {
            ScannVectors::build(
                &lib,
                index
                    .vector_entries(&Default::default())
                    .map(|(id, v)| (index.document(id).unwrap().number, v)),
                2,
            )
            .unwrap()
            .unwrap()
            .search(&[1., 0.], 20_000)
            .unwrap()
            .len()
        };
        assert_eq!(probed_count(&index), 19_999);
        index.insert("last", "last", "", Some(vec![1., 0.]));
        assert!((1..20_000).contains(&probed_count(&index)));
    }

    #[test]
    #[ignore = "requires the native ScaNN shared library"]
    fn configurable_recall_exceeds_nine_and_exact_and_all_probes_match() {
        for (count, exact_threshold, probes, limit) in [(64, 64, None, 32), (65, 64, Some(100), 37)]
        {
            let lib = ScannLibrary::load(
                &ScannLibrary::default_path(),
                scann::RecallOptions {
                    vector_limit: limit,
                    keyword_limit: 1,
                    exact_threshold,
                    partitions_to_search: probes,
                },
            )
            .unwrap();
            let mut index = RetrievalIndex::default();
            for n in 0..count {
                let angle = n as f32 * 0.02;
                let id = format!("v{n:02}");
                index.insert(&id, &id, "", Some(vec![angle.cos(), angle.sin()]));
            }
            let query = Query {
                text: "",
                embedding: Some(&[1., 0.]),
            };
            let base = ScannBase::build(&lib, &index).unwrap();
            let ids = index.candidates(&[query], &lib, &base).unwrap().ids;
            assert_eq!(
                ids,
                (0..limit).map(|n| format!("v{n:02}")).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    #[ignore = "requires the native ScaNN shared library"]
    fn scann_rebuilds_after_corrections_without_changing_old_snapshots() {
        let lib = ScannLibrary::load(
            &ScannLibrary::default_path(),
            scann::RecallOptions {
                vector_limit: 1,
                keyword_limit: 1,
                exact_threshold: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let mut index = RetrievalIndex::default();
        for n in 0..28 {
            let angle = n as f32 * 0.2;
            let id = format!("id{n:02}");
            index.insert(&id, &id, "memory", Some(vec![angle.cos(), angle.sin()]));
        }
        let base = ScannBase::build(&lib, &index).unwrap();
        let nearest = |index: &RetrievalIndex| {
            index
                .candidates(
                    &[Query {
                        text: "",
                        embedding: Some(&[1., 0.]),
                    }],
                    &lib,
                    &base,
                )
                .unwrap()
                .ids
        };
        assert_eq!(nearest(&index), ["id00"]);
        let old = index.clone();
        index.remove("id00");
        index.insert("revised", "id00", "corrected", Some(vec![1., 0.]));
        assert_eq!(nearest(&index), ["revised"]);
        assert_eq!(nearest(&old), ["id00"]);
    }

    #[test]
    #[ignore = "requires the native ScaNN shared library"]
    fn union_retains_single_channel_hits_and_deduplicates_across_clauses() {
        let lib = ScannLibrary::load(
            &ScannLibrary::default_path(),
            scann::RecallOptions {
                vector_limit: 1,
                keyword_limit: 1,
                exact_threshold: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let mut index = RetrievalIndex::default();
        index.insert("lex", "k1", "预订编号 NJ042", Some(vec![0., 1.]));
        index.insert("vec", "k2", "其他内容", Some(vec![1., 0.]));
        let base = ScannBase::build(&lib, &index).unwrap();
        let query = || Query {
            text: "ＮＪ０４２",
            embedding: Some(&[1., 0.]),
        };
        let pool = index.candidates(&[query(), query()], &lib, &base).unwrap();
        assert_eq!(pool.ids, ["lex", "vec"]);
        assert_eq!(pool.lanes.len(), 2);
        for lane in pool.lanes {
            assert_eq!(lane.vector[0].id, "vec");
            assert_eq!(lane.vector[0].score, 1.);
            assert_eq!(lane.keyword[0].id, "lex");
            assert!(lane.keyword[0].score > 0.);
        }
        let old = index.clone();
        index.remove("vec");
        assert_eq!(
            index.candidates(&[query()], &lib, &base).unwrap().ids,
            ["lex"]
        );
        assert_eq!(
            old.candidates(&[query()], &lib, &base).unwrap().ids,
            ["lex", "vec"]
        );
    }
}
