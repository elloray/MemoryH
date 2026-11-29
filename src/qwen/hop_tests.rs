use super::*;
use crate::Memory;
fn r(n: usize) -> Record {
    Record {
        memory: Memory {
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
    let mut order = evidence::evidence_order(&direct, &aspects, (0..4).collect());
    let records = (0..4).map(r).collect::<Vec<_>>();
    evidence::diversify(
        &mut order,
        &records,
        &effective_scores(&direct, &aspects),
        2,
    );
    assert_eq!(&order[..2], &[0, 1]);
    assert_eq!(hop::pin(&mut order, 2, &aspects), Some(1));
    assert_eq!(&order[..2], &[2, 1]);
}
#[test]
fn complete_provenance_keeps_its_dependency_order_and_respects_a_new_target() {
    let view = views::ViewHits {
        proof: ["0", "1", "2"].map(str::to_owned).into(),
        ..Default::default()
    };
    let records: Vec<_> = (0..4).map(r).collect();
    let mut order = [2, 1, 3, 0];
    view.promote(&mut order, &records, 3, Some((2, 1)));
    assert_eq!(order, [0, 1, 2, 3]);
    let mut order = [0, 3, 2, 1];
    view.promote(&mut order, &records, 3, Some((0, 3)));
    assert_eq!(&order[..3], &[0, 3, 1]);
}

#[test]
fn followup_uses_live_card_sources_even_when_the_first_ranker_separates_them() {
    let records: Vec<_> = (0..6).map(r).collect();
    let docs: Vec<_> = records.iter().map(|r| r.memory.body.clone()).collect();
    assert_eq!(
        hop::snippets(
            &[0, 1, 2, 3, 4, 5],
            &records,
            &docs,
            &["gone".into(), "4".into(), "0".into(), "5".into()],
            &QueryContext::default()
        ),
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
    let snippet = [packed];
    let mut r = serde_json::json!({"status":"need_hop2","anchor":"Bob","queries":["Where is Bob?","Where is Bob?","Bob lives where?","extra"],"keywords":["Bob","Eve"]});
    let f = hop::FollowUp::grounded(&r, &snippet, "Who introduced me to Alice?").unwrap();
    assert_eq!(f.keywords, ["Bob"]);
    assert_eq!(f.queries.len(), 2);
    r["keywords"] = serde_json::json!(["Eve"]);
    assert!(hop::FollowUp::grounded(&r, &snippet, "Who introduced me to Alice?").is_none());
    r["status"] = "sufficient".into();
    assert!(hop::FollowUp::grounded(&r, &snippet, "Who introduced me to Alice?").is_none());
}

#[test]
fn repeating_the_question_with_an_already_named_anchor_skips_incremental_scoring() {
    let reply = serde_json::json!({"status":"need_hop2", "anchor":"Alice","keywords":["Alice"],"queries":["Where did Alice move?"]});
    assert!(
        hop::FollowUp::grounded(
            &reply,
            &["Alice moved last year.".into()],
            "Where did Alice move?"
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
        "My colleague Bob introduced me to Alice at work. That introduction was how we first met.\n[Session date: 2024-12-31]".into(),
        "We were wondering which district to move to and when to pack our boxes.\n[Session date: 2024-12-31]".into(),
    ];
    let step = splitter
        .follow_up(question, &evidence)
        .unwrap()
        .expect("missing district requires a search");
    assert_eq!(step.anchor, "Bob");
    assert!(step.queries.iter().any(|q| q.contains("Bob")));
}

#[test]
fn entity_proof_needs_a_scored_terminal_source_to_skip_followup() {
    let view = views::ViewHits {
        proof: ["anchor", "target"].map(String::from).to_vec(),
        ..Default::default()
    };
    let ids = ["anchor", "noise", "target"].map(String::from);
    assert!(view.supported_chain(&ids, &[-2., 4., 1.]));
    assert!(!view.supported_chain(&ids, &[4., 4., f32::NEG_INFINITY]));
    assert!(!view.supported_chain(&ids, &[4., 4., -1.]));
    assert!(!view.supported_chain(&ids[..2], &[4., 4.]));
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
    let held = writers.acquire(&first);
    std::thread::scope(|scope| {
        let (done, rx) = mpsc::channel();
        let done2 = done.clone();
        let writers = &writers;
        scope.spawn(move || {
            let overlapping = [writes("D1:7"), writes("D3:2")];
            let _guard = writers.acquire(&overlapping);
            done.send("overlap").unwrap();
        });
        scope.spawn(move || {
            let independent = [writes("D4:8")];
            let _guard = writers.acquire(&independent);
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
    let models = QwenModels::load(
        bundle.join("qwen"),
        bundle.join("yuanbao"),
        Path::new(""),
        2,
    )
    .unwrap();
    let store = QwenStore::open(dir.path(), Options::default(), models.clone()).unwrap();
    let gate = Barrier::new(2);
    let branches = [("D2", "Bob"), ("D8", "Alice")];
    let mutation = |key: String, body: String| {
        Mutation::Put(Memory {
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
    let store = QwenStore::open(dir.path(), Options::default(), models.clone()).unwrap();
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
    assert!(super::lookup_covered(
        "What is my rangefinder camera?",
        &[],
        "My RANGEFINDER camera."
    ));
}
