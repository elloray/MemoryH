use super::*;
use crate::Memory;
use std::time::{Duration, Instant};

fn put(id: &str, key: &str, source: &str, text: &str) -> Mutation {
    Mutation::Put(Memory {
        id: id.into(),
        key: key.into(),
        source: source.into(),
        body: text.into(),
    })
}
#[test]
fn derived_namespace_is_reserved_for_all_original_write_forms() {
    let key = "__derived__/entity/x";
    let Mutation::Put(m) = put("x", key, "", "raw") else {
        unreachable!()
    };
    for operation in [
        Mutation::Put(m.clone()),
        Mutation::Replace {
            expected_id: "x".into(),
            memory: m,
        },
        Mutation::Retract {
            key: key.into(),
            expected_id: "x".into(),
        },
    ] {
        assert!(matches!(
            validate_originals(&[operation]),
            Err(Error::Conflict(_))
        ));
    }
}
fn caught_up(views: &Views, revision: u64) {
    let until = Instant::now() + Duration::from_secs(10);
    while views.catalog.read().unwrap().cursor.revision < revision {
        assert!(Instant::now() < until, "worker did not publish {revision}");
        std::thread::sleep(Duration::from_millis(5));
    }
}
#[test]
fn revision_worker_resolves_three_sources_and_drops_a_stale_bridge_before_rebuild() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(
        dir.path(),
        Options {
            segment_bytes: 128,
            ..Default::default()
        },
    )
    .unwrap()
    .into_shared();
    let views = Views::open(dir.path(), store.clone()).unwrap();
    for m in [
        put("name", "D1:1", "2023-01-01", "我姐叫王琳。"),
        put("ref", "D25:7", "2023-02-01", "王琳推荐张医生。"),
        put("clinic", "D48:2", "2023-03-01", "张医生在西湖医院坐诊。"),
    ] {
        store.apply(&[m]).unwrap();
        views.notify();
    }
    caught_up(&views, 3);
    let lookup = |v: &Catalog, store: &SharedStore| {
        let (_, heads, revision) = store.retrieval_with_heads().unwrap();
        v.sources(
            "我姐推荐的人在哪儿坐诊？",
            &[],
            revision.revision(),
            &heads,
            &QueryContext::default(),
        )
    };
    let prior = views.catalog.read().unwrap().clone();
    let hits = lookup(&prior, &store);
    assert_eq!(
        hits.proof,
        ["name", "ref", "clinic"],
        "hits={:?}, keys={:?}",
        hits.candidates,
        prior.cards.keys().collect::<Vec<_>>()
    );
    assert!(store.get("__derived__/entity/王琳").unwrap().is_none());
    // No worker notification yet. An outdated card must not traverse a deleted edge.
    store
        .apply(&[Mutation::Retract {
            key: "D25:7".into(),
            expected_id: "ref".into(),
        }])
        .unwrap();
    let stale = lookup(&prior, &store);
    assert!(!stale.candidates.contains(&"ref".into()));
    assert!(!stale.candidates.contains(&"clinic".into()));
    views.notify();
    caught_up(&views, 4);
    drop(views);
    // Raw writes while the compactor is closed are caught up from its persisted cursor.
    let Mutation::Put(memory) = put("newname", "D1:1", "", "我姐叫陈玲。") else {
        unreachable!()
    };
    store
        .apply(&[Mutation::Replace {
            expected_id: "name".into(),
            memory,
        }])
        .unwrap();
    let views = Views::open(dir.path(), store.clone()).unwrap();
    caught_up(&views, 5);
    let v = views.catalog.read().unwrap();
    let hits = lookup(&v, &store);
    assert!(hits.candidates.contains(&"newname".into()));
    assert!(!hits.candidates.contains(&"name".into()));
    assert!(!v.cards.contains_key("__derived__/entity/王琳"));
    let mut cursor = RevisionCursor::default();
    cursor
        .visit(
            dir.path(),
            store.journal_end().unwrap().position,
            |_, batch| {
                assert!(batch.iter().all(|m| match m {
                    Mutation::Put(m) | Mutation::Replace { memory: m, .. } =>
                        !m.key.starts_with(PREFIX),
                    _ => true,
                }));
                Ok(())
            },
        )
        .unwrap();
}

#[test]
fn extending_a_timeline_appends_only_the_new_source_and_watermark() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path(), Options::default())
        .unwrap()
        .into_shared();
    for (id, date) in [("first", "2021-05-12"), ("second", "2023-08-10")] {
        store
            .apply(&[put(id, id, date, "I joined a gym.")])
            .unwrap();
    }
    let views = Views::open(dir.path(), store.clone()).unwrap();
    caught_up(&views, 2);
    drop(views);
    let sidecar = Store::open(dir.path().join(VIEW_DIR), Options::default()).unwrap();
    // Both source frames were available on open, so they share a durable cursor.
    assert_eq!(sidecar.revision(), 1);
    let mut seen = Vec::new();
    sidecar
        .visit_mutations_since(&mut RevisionCursor::default(), |_, ops| {
            assert_eq!(ops.len(), 3);
            for op in &ops[..2] {
                let Mutation::Put(original) = op else {
                    panic!("expected source fragment")
                };
                let p: Provenance = decode(&original.source)?;
                seen.push((p.source_ids[0].clone(), p.through_revision));
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(seen, [("first".to_owned(), 1), ("second".to_owned(), 2)]);
}

#[test]
fn copied_sidecar_from_another_wal_lineage_rebuilds_before_publishing() {
    let dir = tempfile::tempdir().unwrap();
    let fresh = tempfile::tempdir().unwrap();
    let open = |p: &Path| Store::open(p, Options::default()).unwrap().into_shared();
    let original = open(dir.path());
    let views = Views::open(dir.path(), original.clone()).unwrap();
    original
        .apply(&[put("old", "D1:1", "", "My sister is Alice.")])
        .unwrap();
    views.notify();
    caught_up(&views, 1);
    drop(views);
    std::fs::rename(dir.path().join(VIEW_DIR), fresh.path().join(VIEW_DIR)).unwrap();
    let other = open(fresh.path());
    other
        .apply(&[put("new", "D1:1", "", "My sister is Helen.")])
        .unwrap();
    let views = Views::open(fresh.path(), other).unwrap();
    caught_up(&views, 1);
    let catalog = views.catalog.read().unwrap();
    assert!(catalog.cards.contains_key("__derived__/entity/helen"));
    assert!(!catalog.cards.contains_key("__derived__/entity/alice"));
}

#[test]
fn timeline_uses_event_dates_and_as_of_snapshot_not_revision_order() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path(), Options::default())
        .unwrap()
        .into_shared();
    let views = Views::open(dir.path(), store.clone()).unwrap();
    store
        .apply(&[
            put(
                "later",
                "later",
                "2024-12-31",
                "On 2024-08-01 I joined Summit gym.",
            ),
            put(
                "older",
                "older",
                "2024-12-31",
                "On 2022-02-01 I joined Cedar gym.",
            ),
            put(
                "move",
                "move",
                "2024-12-31",
                "On 2024-06-01 I moved into my current apartment.",
            ),
            put(
                "prior",
                "prior",
                "2024-12-31",
                "On 2024-04-01 I trained at River gym.",
            ),
        ])
        .unwrap();
    views.notify();
    caught_up(&views, 1);
    let (_, heads, rev) = store.retrieval_with_heads().unwrap();
    let baseline = views.snapshot();
    let hits = views
        .sources(
            &baseline,
            "Which gym did I use before I moved into my current apartment?",
            &[],
            rev,
            &heads,
            &QueryContext::default(),
        )
        .unwrap();
    assert_eq!(hits.proof, ["move", "prior"]);
    assert!(hits.resolved_interval);
    let past = QueryContext {
        question_date: session_date("2023-01-01"),
        ..Default::default()
    };
    assert_eq!(
        views
            .sources(&baseline, "Which gym did I use?", &[], rev, &heads, &past)
            .unwrap()
            .candidates,
        ["older"]
    );
}

#[test]
fn immediate_lookup_overlays_committed_frames_and_respects_the_pinned_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path(), Options::default())
        .unwrap()
        .into_shared();
    // Keep the sidecar unavailable for the entire test, including both reads.
    let _busy = Store::open(dir.path().join(VIEW_DIR), Options::default()).unwrap();
    let views = Views::open(dir.path(), store.clone()).unwrap();
    let baseline = views.snapshot();
    for m in [
        put("name", "D1:2", "", "我姐叫王琳。"),
        put("ref", "D2:1", "", "王琳推荐张医生。"),
        put("clinic", "D3:1", "", "张医生在西湖医院坐诊。"),
    ] {
        store.apply(&[m]).unwrap();
    }
    let (_, heads, end) = store.retrieval_with_heads().unwrap();
    store
        .apply(&[Mutation::Retract {
            key: "D2:1".into(),
            expected_id: "ref".into(),
        }])
        .unwrap();
    let lookup = |heads: &_, cursor| {
        views
            .sources(
                &baseline,
                "我姐推荐的人在哪儿坐诊？",
                &[],
                cursor,
                heads,
                &QueryContext::default(),
            )
            .unwrap()
    };
    assert_eq!(lookup(&heads, end).proof, ["name", "ref", "clinic"]);
    let (_, heads, latest) = store.retrieval_with_heads().unwrap();
    assert!(
        !lookup(&heads, latest)
            .candidates
            .iter()
            .any(|id| id == "clinic")
    );
}

#[test]
fn interrupted_large_sidecar_commit_rebuilds_before_publishing() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path(), Options::default())
        .unwrap()
        .into_shared();
    store
        .apply(&[put("live", "D1:1", "", "My sister is Alice.")])
        .unwrap();
    {
        let mut db = Store::open(dir.path().join(VIEW_DIR), Options::default()).unwrap();
        // A crash left the first slice on disk, before its new source cursor.
        db.apply(&[
            put("mark", REBUILD, "", ""),
            put("partial", "__derived__/entity/bob/D2", "", "partial"),
        ])
        .unwrap();
    }
    let views = Views::open(dir.path(), store).unwrap();
    caught_up(&views, 1);
    assert!(
        views
            .snapshot()
            .cards
            .contains_key("__derived__/entity/alice")
    );
    drop(views);
    let mut db = Store::open(dir.path().join(VIEW_DIR), Options::default()).unwrap();
    assert!(db.get(REBUILD).unwrap().is_none());
    assert!(db.get("__derived__/entity/bob/D2").unwrap().is_none());
    assert_eq!(Catalog::open(&mut db).unwrap().cursor.revision, 1);
}
