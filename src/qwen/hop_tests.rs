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
