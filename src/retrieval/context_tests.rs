use super::*;
use crate::{Memory, Mutation, Options, Store};

fn put(id: &str, key: &str, body: &str) -> Mutation {
    Mutation::Put(Memory {
        id: id.into(),
        key: key.into(),
        body: body.into(),
        source: "2023-06-01".into(),
    })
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
        .map(|(id, score)| (id.as_str(), score))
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
#[cfg(feature = "qwen")]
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
                        crate::Mutation::Put(m) | crate::Mutation::Replace { memory: m, .. } => {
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
