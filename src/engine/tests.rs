mod hop_tests {
    use super::*;
    use crate::Memory;
    fn r(n: usize) -> Record {
        Record {
            memory: Memory {
                meta: None,
                id: n.to_string(),
                key: format!("D{n}:1"),
                body: n.to_string(),
                source: String::new(),
            },
            revision: 1,
            supersedes: None,
        }
    }
    #[test]
    fn supported_aspect_beats_positive_distractors_and_pins_second_hop() {
        let direct = [4., -2., 3., 1.];
        let aspects = vec![vec![-1., 8., -2., -2.]];
        let mut order = evidence::evidence_order(&direct, &aspects, (0..4).collect(), &[0.; 4]);
        let records = (0..4).map(r).collect::<Vec<_>>();
        evidence::diversify(
            &mut order,
            &records,
            &effective_scores(&direct, &aspects),
            2,
        );
        assert_eq!(&order[..2], &[0, 1]);
        assert_eq!(hop::pin(&mut order, &[2], &aspects), Some(1));
        assert_eq!(&order[..2], &[2, 1]);
    }

    #[test]
    fn followup_uses_live_card_sources_even_when_the_first_ranker_separates_them() {
        let records: Vec<_> = (0..6).map(r).collect();
        let docs: Vec<_> = records.iter().map(|r| r.memory.body.clone()).collect();
        assert_eq!(
            hop::snippets(
                &[0, 1, 2, 3, 4, 5],
                &records,
                |i| docs[i].as_str().into(),
                &["gone".into(), "4".into(), "0".into(), "5".into()],
                &QueryContext::default()
            )
            .iter()
            .map(|e| serde_json::to_value(e).unwrap()["turns"][0]["text"]
                .as_str()
                .unwrap()
                .to_owned())
            .collect::<Vec<_>>(),
            ["0", "4", "5", "1"]
        );
    }

    #[test]
    fn an_acknowledgement_cannot_borrow_the_next_turns_bridge_answer() {
        let mut records: Vec<_> = (0..2).map(r).collect();
        records[0].memory.key = "D2:10".into();
        records[0].memory.body = "user: OK!".into();
        records[1].memory.key = "D2:11".into();
        records[1].memory.body = "He now lives in Hangzhou.".into();
        let docs = evidence::documents(&QueryContext::default(), &records, true);
        assert!(!docs[0].contains("Hangzhou") && docs[1].contains("Hangzhou"));
        assert!(!evidence::acknowledgement("No."));
    }

    #[test]
    fn gates_skip_inventory_and_covered_lookup_but_keep_lopsided_and_weak_evidence() {
        use QueryIntent::*;
        let kw = vec!["Bob".into()];
        assert!(!hop::needed(Inventory, true, 0, &[0.], &[], &kw, ""));
        assert!(!hop::needed(
            Lookup,
            true,
            0,
            &[4.],
            &[],
            &kw,
            "Bob lives here."
        ));
        assert!(hop::needed(Lookup, true, 0, &[4.], &[], &kw, "met Alice."));
        assert!(hop::needed(Lookup, false, 0, &[0.], &[], &kw, ""));
        assert!(hop::needed(
            Lookup,
            false,
            0,
            &[4.],
            &[vec![3.], vec![-1.]],
            &kw,
            ""
        ));
        assert!(!hop::needed(Lookup, false, 0, &[-4.], &[], &kw, ""));
        let direct = [-1., 1.];
        let aspects = [vec![2., -3.], vec![-2., 3.]];
        assert!(!hop::needed(Lookup, true, 1, &direct, &aspects, &kw, ""));
        let missing = [vec![2., -3.], vec![-2., 1.99]];
        assert!(hop::needed(Lookup, true, 1, &direct, &missing, &kw, ""));
    }
    #[test]
    fn followup_requires_an_observed_anchor_and_limits_queries() {
        let long = format!("开头{}Bob introduced Alice.", "中文".repeat(1024));
        let packed = hop::snippet(&long);
        assert!(
            packed.len() <= 1024
                && packed.starts_with("开头")
                && packed.ends_with("Bob introduced Alice.")
        );
        let snippet = [hop::Evidence::new(&packed, None)];
        let mut r = serde_json::json!({"status":"need_hop2","anchor":"Bob","queries":["Where is Bob?","Where is Bob?","Bob lives where?","extra"],"keywords":["Bob","Eve"]});
        let f = hop::FollowUp::grounded(&r, &snippet, "Who introduced me to Alice?", true).unwrap();
        assert_eq!(f.keywords, ["Bob"]);
        assert_eq!(f.queries.len(), 2);
        r["keywords"] = serde_json::json!(["Eve"]);
        assert!(
            hop::FollowUp::grounded(&r, &snippet, "Who introduced me to Alice?", true).is_none()
        );
        r["status"] = "sufficient".into();
        assert!(
            hop::FollowUp::grounded(&r, &snippet, "Who introduced me to Alice?", true).is_none()
        );
    }

    #[test]
    fn repeating_the_question_with_an_already_named_anchor_skips_incremental_scoring() {
        let reply = serde_json::json!({"status":"need_hop2", "anchor":"Alice","keywords":["Alice"],"queries":["Where did Alice move?"]});
        assert!(
            hop::FollowUp::grounded(
                &reply,
                &[hop::Evidence::new("Alice moved last year.", None)],
                "Where did Alice move?",
                true
            )
            .is_none()
        );
        // Repeating the exact original question must also be rejected when the anchor
        // is a newly discovered value not mentioned in the question.
        let numeric_repeat = serde_json::json!({
            "status": "need_hop2",
            "anchor": "25",
            "keywords": ["25"],
            "queries": ["How many years older am I than when I finished school?"]
        });
        assert!(
            hop::FollowUp::grounded(
                &numeric_repeat,
                &[hop::Evidence::new("I finished school at age 25.", None)],
                "How many years older am I than when I finished school?",
                true
            )
            .is_none()
        );
    }

    #[test]
    #[ignore = "requires the local Qwen3.5-2B llama-server at MEMORYH_SPLITTER_ADDR"]
    fn local_model_searches_when_only_the_intermediate_person_is_known() {
        let splitter = splitter::Splitter::from_env().unwrap();
        let question = "Which district did the colleague who introduced me to Alice move to?";
        let evidence = [
            "My colleague Bob introduced me to Alice at work. That introduction was how we first met.",
            "We were wondering which district to move to and when to pack our boxes.",
        ];
        let evidence = evidence.map(|s| hop::Evidence::new(s, session_date("2024-12-31")));
        let step = splitter
            .follow_up(question, &evidence, true)
            .unwrap()
            .expect("missing district requires a search");
        assert_eq!(step.anchor, "Bob");
        assert!(step.queries.iter().any(|q| q.contains("Bob")));
    }

    #[test]
    fn disjoint_sessions_proceed_while_an_overlapping_writer_waits() {
        use std::sync::mpsc;
        let writers = SessionWriters::default();
        let writes = |key: &str| Mutation::Retract {
            key: key.into(),
            expected_id: key.into(),
        };
        let first = [writes("D2:1"), writes("D1:1")];
        let held = writers.acquire(&first, &Default::default());
        std::thread::scope(|scope| {
            let (done, rx) = mpsc::channel();
            let done2 = done.clone();
            let writers = &writers;
            scope.spawn(move || {
                let overlapping = [writes("D1:7"), writes("D3:2")];
                let _guard = writers.acquire(&overlapping, &Default::default());
                done.send("overlap").unwrap();
            });
            scope.spawn(move || {
                let independent = [writes("D4:8")];
                let _guard = writers.acquire(&independent, &Default::default());
                done2.send("independent").unwrap();
            });
            assert_eq!(
                rx.recv_timeout(Duration::from_secs(2)).unwrap(),
                "independent"
            );
            drop(held);
            assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), "overlap");
        });
    }

    #[test]
    #[ignore = "requires both configured ggml-metal models and the native ScaNN library"]
    fn concurrent_session_writes_reopen_with_their_own_context_vectors() {
        use std::sync::Barrier;
        let dir = tempfile::tempdir().unwrap();
        let bundle = PathBuf::from(std::env::var_os("MEMORYH_TEST_GGML_DIR").unwrap());
        let models = EngineModels::load(
            bundle.join("qwen"),
            bundle.join("yuanbao"),
            Path::new(""),
            2,
        )
        .unwrap();
        let store = MemoryEngine::open(dir.path(), Options::default(), models.clone()).unwrap();
        let gate = Barrier::new(2);
        let branches = [("D2", "Bob"), ("D8", "Alice")];
        let mutation = |key: String, body: String| {
            Mutation::Put(Memory {
                meta: None,
                id: key.clone(),
                key,
                body,
                source: String::new(),
            })
        };
        std::thread::scope(|scope| {
            for (session, person) in branches {
                let gate = &gate;
                let store = store.clone();
                let mutation = &mutation;
                scope.spawn(move || {
                    gate.wait();
                    store
                        .apply(&[mutation(format!("{session}:1"), format!("I met {person}."))])
                        .unwrap();
                    store
                        .apply(&[mutation(
                            format!("{session}:2"),
                            "They moved to Hangzhou.".into(),
                        )])
                        .unwrap();
                });
            }
        });
        drop(store);
        let store = MemoryEngine::open(dir.path(), Options::default(), models.clone()).unwrap();
        let (snapshot, _, cursor) = store.store.retrieval_with_heads().unwrap();
        assert_eq!(cursor.revision(), 4);
        for (session, person) in branches {
            let id = format!("{session}:2");
            assert_eq!(snapshot.context.sessions.context(&id), [person]);
            let text = format!("[Session context: {person}]\nThey moved to Hangzhou.");
            let expected = models.encoder.embed(&[&text]).unwrap();
            let actual = snapshot.embedding_of(&id).unwrap();
            let cosine: f32 = actual.iter().zip(&expected[0]).map(|(a, b)| a * b).sum();
            assert!(cosine > 0.99999, "{session}: {cosine}");
        }
    }

    #[test]
    fn lookup_early_stop_requires_complete_whole_word_and_numeric_coverage() {
        let query = "What is my Q5 camera?";
        let keywords = vec!["camera".to_string()];
        assert!(super::lookup_covered(
            query,
            &keywords,
            "My Q5 camera is a Canon."
        ));
        assert!(!super::lookup_covered(
            query,
            &keywords,
            "My Q50 camera is a Canon."
        ));
        assert!(!super::lookup_covered(query, &keywords, "Q5 cameraman."));
        assert!(!super::lookup_covered(
            "What is my rangefinder camera?",
            &[],
            "My RANGEFINDER camera."
        ));
        assert!(super::lookup_covered(
            "What is my rangefinder camera?",
            &["rangefinder".into(), "camera".into()],
            "My RANGEFINDER camera."
        ));
    }

    #[test]
    fn final_aspect_quota_recovers_projected_evidence_even_with_a_competing_bridge() {
        let ids: Vec<String> = (0..7).map(|i| i.to_string()).collect();
        let groups = HashMap::from([(ids[6].clone(), vec![ids[4].clone()])]);
        let scores = vec![
            vec![7., 6., 5., -1., -1., -1., -1.],
            vec![-1., -1., -1., -1., -1., -1., 1.5],
            vec![0.; 7],
        ];
        let mut order = vec![0, 1, 2, 3, 4, 5];
        evidence::reserve_aspects(&mut order, &scores, 3, &[], &ids, &groups);
        assert_eq!(&order[..3], &[0, 1, 4]);
        evidence::reserve_aspects(&mut order, &scores, 2, &[0, 1], &ids, &groups);
        assert_eq!(&order[..2], &[0, 4]);
    }

    #[test]
    fn speaker_metadata_and_incidental_people_cannot_replace_the_question_subject() {
        let evidence = [hop::Evidence::new(
            "用户：I read a book by Kai.\nAdjacent turn: assistant: The assistant editor was Kai.",
            None,
        )];
        let wire = serde_json::to_value(&evidence).unwrap();
        assert_eq!(wire[0]["turns"][0]["role"], "user");
        assert_eq!(wire[0]["turns"][0]["text"], "I read a book by Kai.");
        let question = "When did I read the travel guide and the book by Kai?";
        for label in ["user", "assistant", "SYSTEM", "speaker", "用户", "助手"] {
            let reply = serde_json::json!({"status":"need_hop2","anchor":label,"keywords":[label],"queries":["When did I read it?"]});
            assert!(hop::FollowUp::grounded(&reply, &evidence, question, false).is_none());
        }
        let mut reply = serde_json::json!({"status":"need_hop2","anchor":"Kai","keywords":["assistant","Kai"],"queries":["When did Kai read the book?"]});
        assert!(hop::FollowUp::grounded(&reply, &evidence, question, false).is_none());
        reply["queries"] =
            serde_json::json!(["When did Kai read the book?", "When did I read Kai's book?"]);
        let f = hop::FollowUp::grounded(&reply, &evidence, question, false).unwrap();
        assert_eq!(f.keywords, ["Kai"]);
        assert_eq!(f.queries, ["When did I read Kai's book?"]);
    }

    #[test]
    fn weak_logits_and_unscored_originals_keep_first_stage_support() {
        let whole = [-2.0, -6.0, f32::NEG_INFINITY, -0.3, 1.2];
        let prior = [0., 1., 0.75, 0., 0.];
        let order = evidence::evidence_order(&whole, &[], (0..5).collect(), &prior);
        assert_eq!(order, [4, 3, 1, 2, 0]);
        assert!(aggregate_question("How many different actions did I take?"));
        assert!(aggregate_question("我一共花了多少时间？"));
        assert!(!aggregate_question("Where did I leave my camera?"));
    }
}

use super::*;
use crate::Memory;

#[test]
fn bounded_main_batch_scores_the_whole_admitted_source_group() {
    let ids = ["a", "b", "c", "d", "e", "f", "s", "t"].map(str::to_owned);
    let groups = HashMap::from([
        ("s".into(), vec!["a".into(), "b".into()]),
        ("t".into(), vec!["c".into(), "d".into()]),
    ]);
    let priority = ["s", "t", "a", "c", "b", "d"].map(str::to_owned);
    let mut order = vec![5, 4, 2, 3, 0, 1, 6, 7];
    prioritize_expansion(&mut order, &ids, &priority, &groups, 6);
    assert_eq!(&order[..3], &[6, 0, 1]);
    assert!(order[..6].contains(&5) && order[..6].contains(&4));
    assert!(!order[..6].contains(&7));
    order.sort_unstable();
    assert_eq!(order, (0..8).collect::<Vec<_>>());
}

#[test]
fn lookup_margin_requires_a_scored_top_k_and_a_grounded_winner() {
    let keywords = vec!["degree".to_owned()];
    let settled = |scores: &[f32]| {
        lookup_settled(
            scores
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, if i == 0 { "my degree" } else { "other" })),
            "my degree",
            &keywords,
            20,
            2.,
        )
    };
    let mut scores = [-1.; 24];
    scores[0] = 6.;
    assert!(settled(&scores));
    assert!(!settled(&scores[..19]));
    scores[1] = 5.;
    assert!(!settled(&scores));
    scores[1] = 9.;
    assert!(!settled(&scores));
    scores[0] = 2.;
    assert!(!settled(&scores));

    let keywords = ["degree".to_owned(), "graduation".to_owned()];
    let sparse = |question, second| {
        let originals = [
            (3., "I graduated with a degree in 2024."),
            (second, "unrelated"),
        ];
        lookup_settled(originals.into_iter(), question, &keywords, 2, 2.)
    };
    assert!(sparse("my degree in 2024?", -3.));
    assert!(!sparse("my degree in 2025?", -3.));
    assert!(!sparse("my degree in 2024?", -0.5));
}

#[test]
fn saturation_counts_distinct_originals_and_requires_each_aspect() {
    let ids = ["a", "b", "c", "d", "summary"].map(str::to_owned);
    let summary = Record {
        revision: 1,
        supersedes: None,
        memory: Memory {
            meta: None,
            id: ids[4].clone(),
            key: "__derived__/summary/1".into(),
            source: String::new(),
            body: String::new(),
        },
    };
    let summaries = HashMap::from([(ids[4].clone(), summary)]);
    let enough = |scores: &[f32], aspects: &[Vec<usize>], flat: &[f32], k| {
        enough_positive_originals(scores, aspects, flat, &ids, &summaries, k)
    };
    let scores = [3., 2., 1., -1., 9.];
    assert!(!enough(&scores, &[], &[], 20));
    assert!(enough(&scores, &[], &[], 3));
    let aspects = [vec![0, 4], vec![3]];
    assert!(!enough(&scores, &aspects, &[0., 9., 2.], 20));
    assert!(!enough(&scores, &aspects, &[1., 9., 0.], 20));
    assert!(enough(&scores, &aspects, &[1., 9., 2.], 20));
    assert!(enough(&scores, &aspects, &[1., 9., 2.], 4));
}

#[test]
fn inventory_extracts_supported_candidates_without_losing_slots_or_emptying_weak_pools() {
    let options = InventoryOptions {
        window: 3,
        budget: Duration::from_secs(30),
    };
    let order = [4, 1, 3, 2, 0];
    let records = order.map(|i| Record {
        memory: crate::Memory {
            meta: None,
            key: i.to_string(),
            id: i.to_string(),
            source: String::new(),
            body: String::new(),
        },
        revision: 1,
        supersedes: None,
    });
    let selected = options.select(&order, &records, 5, |i| i == 1);
    assert_eq!(selected.indices, [1]);
    assert_eq!(selected.slots, 3);
    assert_eq!(
        options.select(&order, &records, 2, |_| false).indices,
        [4, 1, 3]
    );
    assert_eq!(
        options.select(&order[..2], &records, 2, |_| false).indices,
        [4, 1]
    );
}
#[test]
fn aspect_shortlist_deduplicates_before_charging_the_budget() {
    let ids: Vec<_> = ["a", "b", "c", "d", "e"].map(str::to_owned).to_vec();
    let hit = |id: &str| RecallHit {
        id: id.into(),
        score: 1.,
    };
    let lane = VariantRecall {
        vector: vec![hit("d"), hit("a"), hit("e")],
        keyword: vec![hit("d"), hit("b")],
    };
    assert_eq!(
        aspect_candidates(&ids, &lane, &BTreeSet::new(), 3),
        [0, 1, 3]
    );
    assert_eq!(
        aspect_candidates(&ids, &lane, &BTreeSet::new(), 5),
        [0, 1, 2, 3, 4]
    );
}

#[test]
fn fusion_keeps_cross_channel_winners() {
    let ids = ["a", "b", "c"].map(str::to_owned);
    let hits = |a: &[&str]| {
        a.iter()
            .map(|id| RecallHit {
                id: id.to_string(),
                score: 1.,
            })
            .collect()
    };
    let lanes = [VariantRecall {
        vector: hits(&["a", "c"]),
        keyword: hits(&["b", "c"]),
    }];
    assert_eq!(fusion_order(&ids, &lanes), [2, 0, 1]);
}

#[test]
fn different_encoder_cannot_claim_even_an_empty_marked_store() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path(), Options::default()).unwrap();
    bind_model(dir.path(), &store, MPS_MARKER, 1024).unwrap();
    assert!(bind_model(dir.path(), &store, MODEL_MARKER, 1024).is_err());
    assert!(bind_model(dir.path(), &store, Q8_MARKER, 1024).is_err());
    assert!(!dir.path().join(MODEL_MARKER).exists());
}

#[test]
fn portable_fp16_reopens_mac_stores_and_sidecars_in_both_directions() {
    for (a, b) in [(FP16_MARKER, MPS_MARKER), (MPS_MARKER, FP16_MARKER)] {
        let dir = tempfile::tempdir().unwrap();
        let mut store = Store::open(dir.path(), Options::default()).unwrap();
        bind_model(dir.path(), &store, a, 1024).unwrap();
        store
            .apply_with_embeddings(
                &[Mutation::Put(Memory {
                    meta: None,
                    id: "a".into(),
                    key: "k".into(),
                    source: String::new(),
                    body: "a".into(),
                })],
                &[Some(&[1.; encoder::DIMENSION])],
            )
            .unwrap();
        bind_model(dir.path(), &store, b, 1024).unwrap();
        assert!(bind_model(dir.path(), &store, Q8_MARKER, 1024).is_err());
        assert!(bind_model(dir.path(), &store, MODEL_MARKER, 1024).is_err());
    }
}
#[test]
fn rejects_unmarked_vectors_even_with_a_matching_dimension() {
    let dir = tempfile::tempdir().unwrap();
    let mut store = Store::open(dir.path(), Options::default()).unwrap();
    let memory = Memory {
        meta: None,
        id: "1".into(),
        key: "k".into(),
        source: "s".into(),
        body: "b".into(),
    };
    store
        .apply_with_embeddings(
            &[Mutation::Put(memory)],
            &[Some(&[1.0; encoder::DIMENSION])],
        )
        .unwrap();
    assert!(bind_model(dir.path(), &store, MODEL_MARKER, 1024).is_err());
    assert!(!dir.path().join(MODEL_MARKER).exists());
}
