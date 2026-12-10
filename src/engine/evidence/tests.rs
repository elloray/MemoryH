use super::*;
use crate::Memory;
use std::collections::BTreeSet;

fn originals(keys: &[&str]) -> Vec<Record> {
    keys.iter()
        .map(|key| Record {
            memory: Memory {
                meta: None,
                key: (*key).into(),
                id: format!("latest-{key}"),
                source: String::new(),
                body: format!("turn {key}"),
            },
            revision: 1,
            supersedes: None,
        })
        .collect()
}

#[test]
fn positive_turns_keep_their_slots_across_sessions_including_zero_score() {
    let records = originals(&["D1:0", "D1:1", "D1:2", "D1:3", "D2:0", "D3:0"]);
    let scores = [3., 2., 1., 0., -1., -2.];
    let mut order = vec![0, 4, 1, 2, 3, 5];
    diversify(&mut order, &records, &scores, 4);
    assert_eq!(order, [0, 1, 2, 3, 4, 5]);
}

#[test]
fn negative_tail_diversifies_without_displacing_positive_or_assistant_hits() {
    let mut records = originals(&[
        "A:1", "B:0", "B:1", "B:2", "B:3", "B:4", "C:0", "D:0", "E:0",
    ]);
    records[0].memory.body = "assistant: Here is the exact recipe I suggested.".into();
    // Only A:1 (an assistant hit) is positive; B floods the top of the negative tail.
    let scores = [4.0, -0.8, -0.9, -1.0, -1.1, -1.2, -1.5, -1.6, -1.7];
    let mut order: Vec<_> = (0..records.len()).collect();
    diversify(&mut order, &records, &scores, 6);
    // Assistant positive hit remains Rank #1 untouched.
    assert_eq!(order[0], 0);
    // B:1 is ±1 adjacent to B:0 and B:3/B:4 exceed the soft tail quota, so C:0/D:0/E:0 enter Top-6.
    let top6: BTreeSet<_> = order[..6].iter().copied().collect();
    assert!(top6.contains(&1)); // B:0
    assert!(top6.contains(&3)); // B:2 (non-adjacent second turn of B)
    assert!(top6.contains(&6)); // C:0
    assert!(top6.contains(&7)); // D:0
    assert!(top6.contains(&8)); // E:0
    assert!(!top6.contains(&2)); // B:1 deferred (±1 adjacent to B:0)
}

#[test]
fn aggregate_slots_keep_novel_facts_then_uncovered_windows_across_the_score_boundary() {
    let rows = originals(&[
        "S:0", "S:1", "S:2", "S:5", "S:8", "S:11", "S:12", "U:0", "legacy",
    ]);
    let facts = [
        (0, "first"),
        (1, "first"),
        (2, "second"),
        (5, "third"),
        (6, "fourth"),
    ]
    .into_iter()
    .map(|(i, f)| (rows[i].memory.id.clone(), BTreeSet::from([f.to_string()])))
    .collect();
    let mut order: Vec<_> = (0..rows.len()).collect();
    let scores = [2., 2., 2., 1., 1., 1., 1., -1., -8.];
    let core = pack_anchors(&mut order, &rows, &scores, &facts, &[], 8);
    assert_eq!(&order[..core], &[0, 2, 5, 6]);
    assert_eq!(&order[..8], &[0, 2, 5, 6, 7, 1, 3, 4]);
    let mut order: Vec<_> = (0..rows.len()).collect();
    let core = pack_anchors(&mut order, &rows, &scores, &Default::default(), &[], 5);
    assert_eq!(core, 3);
    assert_eq!(&order[..5], &[0, 3, 4, 1, 2]);
    let mut single = (0..7).collect();
    pack_anchors(&mut single, &rows, &scores, &Default::default(), &[], 20);
    assert_eq!(single, [0, 3, 4, 1, 2, 5, 6]);
}

#[test]
fn one_long_session_keeps_full_top_k_and_deep_negatives_cannot_buy_diversity() {
    let keys: Vec<_> = (0..30).map(|n| format!("A:{n}")).collect();
    let mut rows = originals(&keys.iter().map(String::as_str).collect::<Vec<_>>());
    let keys: Vec<_> = (0..30).map(|n| format!("tail{n}:0")).collect();
    rows.extend(originals(
        &keys.iter().map(String::as_str).collect::<Vec<_>>(),
    ));
    let mut order: Vec<_> = (0..rows.len()).collect();
    let mut scores = vec![1.; 30];
    scores.resize(rows.len(), -8.);
    let core = pack_anchors(&mut order, &rows, &scores, &Default::default(), &[], 20);
    assert_eq!(&order[..core], &[0, 3, 6]);
    assert_eq!(
        order[..20].iter().copied().collect::<BTreeSet<_>>(),
        (0..20).collect()
    );
    assert_eq!(&order[20..], &(20..rows.len()).collect::<Vec<_>>());
}

#[test]
fn all_weak_inventory_keeps_a_user_account_for_an_assistant_only_head_session() {
    let mut rows = originals(&[
        "A:5", "B:0", "B:1", "B:2", "B:3", "B:4", "B:5", "B:6", "C:0", "A:2",
    ]);
    for (i, row) in rows.iter_mut().enumerate() {
        row.memory.body = if matches!(i, 0 | 7) {
            "assistant: Try this."
        } else {
            "user: I have one."
        }
        .into();
    }
    let mut order: Vec<_> = (0..rows.len()).collect();
    let core = pack_anchors(&mut order, &rows, &[-7.; 10], &Default::default(), &[], 8);
    assert_eq!(core, 0);
    assert_eq!(&order[..8], &[0, 1, 2, 3, 4, 5, 6, 9]);
    assert_eq!(&order[8..], &[7, 8]);
}

#[test]
fn lookup_restores_live_bridge_ids_only_in_unrelated_tail_slots() {
    let records = originals(&["D43:4", "D2:0", "D7:8", "D9:0", "D9:1", "D43:5", "D43:3"]);
    let mut heads: crate::storage::Heads = records
        .iter()
        .map(|r| (r.memory.key.clone(), r.memory.id.clone()))
        .collect();
    heads.insert("D43:2".into(), "corrected-version".into()); // outside both recall lanes
    let scores = [8., 0., -1., -2., -3., -4., -5.];
    let aspects = [vec![-1., -1., 2., -1., -1., -1., -1.]];
    let mut order = vec![0, 1, 2, 5, 3, 4, 6];
    let extra = lookup_bridges(&mut order, &records, &heads, &scores, &aspects, 6);
    assert_eq!(extra, ["corrected-version"]);
    assert_eq!(&order[..6], &[0, 1, 2, 5, 7, 6]);
    order.sort_unstable();
    assert_eq!(order, (0..8).collect::<Vec<_>>());

    let mut smaller = vec![0, 1, 2, 5, 3, 4, 6];
    assert!(lookup_bridges(&mut smaller, &records, &heads, &scores, &aspects, 4).is_empty());
    assert_eq!(smaller, [0, 1, 2, 5, 3, 4, 6]); // all slots protected
    let mut no_anchor = scores;
    no_anchor[0] = 0.;
    assert!(lookup_bridges(&mut smaller, &records, &heads, &no_anchor, &aspects, 6).is_empty());
    heads.remove("D43:2"); // retracted turn must not be synthesized
    assert!(lookup_bridges(&mut smaller, &records, &heads, &scores, &aspects, 6).is_empty());
    assert_eq!(smaller, [0, 1, 2, 5, 3, 6, 4]);
}

#[test]
fn adjacent_excerpt_keeps_the_closing_question_and_preserves_originals() {
    let mut records = originals(&["D43:3", "D43:4"]);
    let opening = "开".repeat(64);
    let ending = "Do you have any favorite features or tips for using the Cartwheel app?";
    records[0].memory.body = format!("{opening}{}{ending}", "中".repeat(200));
    let before = records[1].memory.body.clone();
    let docs = documents(&QueryContext::default(), &records, false);
    assert!(docs[1].contains(&opening));
    assert!(docs[1].ends_with(ending));
    assert!(!docs[1].contains(&"中".repeat(96)));
    assert_eq!(records[1].memory.body, before);
    let mut short = String::new();
    append_adjacent(&mut short, "短回复？");
    assert_eq!(short, "\nAdjacent turn: 短回复？");
}

#[test]
fn dates_anchor_each_text_and_handle_missing_dates_and_leap_days() {
    let record = Record {
        memory: Memory {
            meta: None,
            id: "s".into(),
            key: "s".into(),
            source: "2024/02/28 (Wed) 09:10".into(),
            body: "今天买了书".into(),
        },
        revision: 9,
        supersedes: None,
    };
    let mut context = QueryContext {
        question_date: session_date("2024-03-10"),
        ..Default::default()
    };
    assert!(context.document(&record).contains("11 days before"));
    context
        .session_dates
        .insert("s".into(), session_date("2024-02-29").unwrap());
    assert!(context.document(&record).contains("10 days before"));
    assert!(context.query("十天前买了什么？").contains("2024-03-10"));
    context.question_date = session_date("2024-03-07");
    assert!(context.query("when?").contains("2024-03-07 (Thu)"));
    let header = context.header(&record);
    assert!(header.contains("Thu, 7 days / 1 week before question"));
    assert!(header.contains("1 calendar month before"));
    assert!(session_date("2023-02-29").is_none());
    assert!(session_date("undated session").is_none());
}

#[test]
fn session_neighbors_and_diversity_follow_keys_and_preserve_originals() {
    assert_eq!(
        neighbor_keys("chat:x:000").collect::<Vec<_>>(),
        ["chat:x:001"]
    );
    assert_eq!(neighbor_keys("D1:9").collect::<Vec<_>>(), ["D1:8", "D1:10"]);
    assert_eq!(
        neighbor_keys("session_7_c9").collect::<Vec<_>>(),
        ["session_7_c8", "session_7_c10"]
    );
    assert_eq!(neighbor_keys("legacy").count(), 0);
    let mut records: Vec<_> = ["D1:0", "D1:1", "D1:2", "D1:3", "D2:1", "unstructured"]
        .iter()
        .enumerate()
        .map(|(i, &key)| Record {
            memory: Memory {
                meta: None,
                id: format!("immutable-{i}"),
                key: key.into(),
                source: String::new(),
                body: if i == 1 {
                    "the dog is called Max"
                } else if i == 2 {
                    "a retriever"
                } else {
                    "hello"
                }
                .into(),
            },
            revision: 1,
            supersedes: None,
        })
        .collect();
    let docs = documents(&QueryContext::default(), &records, false);
    assert!(docs[1].contains("a retriever"));
    assert!(!docs[4].contains("Adjacent turn"));
    assert_eq!(records[1].memory.body, "the dog is called Max");
    records[1].memory.body = "hello".into();
    let mut order = vec![0, 1, 2, 3, 4, 5];
    diversify(&mut order, &records, &[1.; 6], 5);
    assert_eq!(order[0], 0);
    assert_eq!(order[1], 2);
    assert_eq!(order[2], 4);
    assert!(order.iter().position(|&i| i == 1).unwrap() > 2);
    order.sort_unstable();
    assert_eq!(order, [0, 1, 2, 3, 4, 5]);
}

#[test]
fn late_corroborated_winners_fill_two_slots_without_displacing_each_other() {
    use crate::engine::{RecallHit, VariantRecall};
    let ids: Vec<_> = (0..25).map(|i| format!("r{i:02}")).collect();
    let hit = |i: usize| RecallHit {
        id: ids[i].clone(),
        score: 1.,
    };
    let lane = VariantRecall {
        vector: vec![hit(23), hit(24)],
        keyword: vec![hit(24), hit(23)],
    };
    let mut order: Vec<_> = (0..ids.len()).collect();
    retain_channel_winners(&mut order, &ids, &lane, &[1.; 25], 20);
    assert_eq!(&order[..18], &(0..18).collect::<Vec<_>>());
    assert_eq!(&order[18..20], &[24, 23]);
    order.sort_unstable();
    assert_eq!(order, (0..ids.len()).collect::<Vec<_>>());
    let mut scores = [1.; 25];
    scores[23..].fill(-1.);
    retain_channel_winners(&mut order, &ids, &lane, &scores, 20);
    assert_eq!(order, (0..ids.len()).collect::<Vec<_>>());
}

#[test]
fn separate_evidence_and_novel_facts_survive_top_five() {
    let direct = [9., 8., 7., 6., 5., 4., 3.];
    let order = evidence_order(
        &direct,
        &[
            vec![1., 1., 1., 1., 1., 1., 10.],
            vec![0., 1., 1., 1., 1., 9., 1.],
        ],
        (0..direct.len()).collect(),
        &[0.; 7],
    );
    assert_eq!(&order[..3], &[0, 6, 5]);
    let facts =
        ["桌", "桌", "桌", "椅", "柜", "床垫", "架"].map(|f| BTreeSet::from([f.to_owned()]));
    assert_eq!(
        &cover_facts((0..7).collect(), &facts, 5)[..5],
        &[0, 3, 4, 5, 6]
    );
    let combined = [
        BTreeSet::from(["桌".into()]),
        BTreeSet::from(["床垫".into(), "桌".into()]),
        BTreeSet::from(["椅".into()]),
    ];
    assert_eq!(cover_facts(vec![0, 1, 2], &combined, 2), [1, 2, 0]);
}
