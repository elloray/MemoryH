use super::*;
use crate::engine::{EvidenceMode, evidence::select_groups};
use crate::{Memory, Mutation, Options, Store};
use serde_json::json;

fn memory(key: &str, id: &str, date: &str, body: &str) -> Memory {
    Memory {
        meta: None,
        key: key.into(),
        id: id.into(),
        source: date.into(),
        body: body.into(),
    }
}

#[test]
fn derived_namespace_is_reserved_for_all_original_write_forms() {
    let key = "__derived__/summary/x";
    let m = memory(key, "x", "", "raw");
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
            Err(crate::Error::Conflict(_))
        ));
    }
}

#[test]
fn source_cutoff_precedes_summary_top_k_and_does_not_change_other_queries() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut store = Store::open(dir.path(), Options::default())?;
    let mut side = Snapshot::default();
    let mut originals = Vec::new();
    let today = session_date("2025-01-02").unwrap();
    let end = today.midnight().assume_utc().unix_timestamp() * 1000;
    for (name, day, timestamp_ms, vector) in [
        ("old", "2025-01-01", None, vec![0., 1.]),
        ("later", "2025-01-02", Some(end + 1), vec![0.8, 0.6]),
        ("future", "2025-01-03", None, vec![1., 0.]),
    ] {
        let id = format!("summary-{name}");
        let meta = crate::MemoryMeta {
            timestamp_ms,
            ..Default::default()
        };
        originals.push(Mutation::Put(
            memory(name, name, day, "coffee").with_metadata(meta.clone()),
        ));
        Arc::make_mut(&mut side.index).insert(&id, &id, "coffee", Some(vector));
        side.insert(Summary {
            row_bound: None,
            record: Record {
                revision: 1,
                supersedes: None,
                memory: memory(&id, &id, "", "coffee").with_metadata(meta),
            },
            meta: DistilledMeta {
                entities: vec![],
                kind: DistilledKind::Preference,
                domain: FacetDomain::Diet,
                event_date: None,
                valid_window: None,
                topics: vec![],
                source_ids: vec![(name.into(), name.into())],
                source_days: vec![Some(session_date(day).unwrap().to_julian_day())],
                through_revision: 1,
            },
        });
    }
    store.apply(&originals)?;
    let lib = ScannLibrary::load(
        &ScannLibrary::default_path(),
        crate::retrieval::scann::RecallOptions {
            vector_limit: 1,
            keyword_limit: 1,
            ..Default::default()
        },
    )?;
    let search = |context: QueryContext| -> Result<_> {
        let mut view = side.clone();
        let raw = store.index.retrieval.for_query(&context);
        view.restrict_time(&context, &raw);
        let q = Query {
            text: "",
            embedding: Some(&[1., 0.]),
        };
        Ok(view
            .recall(&[q], &lib, QueryIntent::Lookup, &context, Stage::First)?
            .top)
    };
    assert_eq!(
        search(QueryContext {
            as_of_ms: Some(end),
            ..Default::default()
        })?,
        ["summary-old"]
    );
    assert_eq!(
        search(QueryContext {
            as_of_ms: Some(end + 1),
            ..Default::default()
        })?,
        ["summary-later"]
    );
    let mut context = QueryContext {
        as_of_ms: Some(end),
        ..Default::default()
    };
    context.session_dates.insert("future".into(), today);
    assert_eq!(search(context)?, ["summary-future"]);
    assert_eq!(search(QueryContext::default())?, ["summary-future"]);
    Ok(())
}

#[test]
fn grounding_checks_every_quote_version_date_and_window() {
    let rows = vec![
        Record {
            revision: 1,
            supersedes: None,
            memory: memory("D1:0", "id0", "2024-02-28", "我在排练长笛。"),
        },
        Record {
            revision: 2,
            supersedes: None,
            memory: memory("D1:1", "id1", "2024-02-28", "明天换新的软木垫。"),
        },
    ];
    let lines = lines(&rows, rows.len());
    let good = json!({"kind":"foresight","body":"2 月 29 日给长笛换软木垫。","event_date":"2024-02",
        "valid_from":"2024-02-29","valid_until":"2024-02-29","limit_quote":"明天","topics":["长笛维修"],
        "sources":[1,2]});
    let ground = |v| {
        serde_json::from_value::<Draft>(v)
            .unwrap()
            .ground(&lines, 2)
    };
    let (_, m) = ground(good.clone()).unwrap();
    assert_eq!(
        m.source_ids,
        [("D1:0".into(), "id0".into()), ("D1:1".into(), "id1".into())]
    );
    let mut repeat = good.clone();
    repeat["sources"] = json!([1, 1, 2]);
    assert_eq!(ground(repeat).unwrap().1.source_ids, m.source_ids);
    for (field, value) in [
        ("event_date", json!("2025-02-29")),
        ("event_date", json!("2023-13")),
        ("valid_from", json!("2024-03-01")),
        ("valid_until", json!("")),
        ("limit_quote", json!("下个月")),
        ("body", json!("字".repeat(241))),
        ("sources", json!([])),
        ("sources", json!([0])),
        ("sources", json!([3])),
        ("sources", json!([1, 1, 1, 1, 1, 1, 2])),
        ("body", json!("user")),
    ] {
        let mut invalid = good.clone();
        invalid[field] = value;
        assert!(ground(invalid).is_none(), "{field}");
    }
}

#[test]
fn pinned_heads_fuse_dirty_summaries_and_retain_only_eligible_children() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path(), Options::default())
        .unwrap()
        .into_shared();
    let a = memory("D1:0", "reed", "2024-02-28", "I play the oboe.");
    let b = memory(
        "D1:1",
        "plan",
        "2024-03-01",
        "I will replace the reed this week.",
    );
    store
        .apply(&[Mutation::Put(a.clone()), Mutation::Put(b.clone())])
        .unwrap();
    let meta = DistilledMeta {
        entities: vec![],
        domain: crate::engine::FacetDomain::Other,
        kind: DistilledKind::Foresight,
        event_date: Some("2024-03-01".into()),
        valid_window: Some(("2024-03-01".into(), "2024-03-07".into())),
        topics: vec!["music".into()],
        source_days: [&a, &b]
            .map(|m| session_date(&m.source).map(|d| d.to_julian_day()))
            .into(),
        source_ids: vec![(a.key.clone(), a.id.clone()), (b.key.clone(), b.id.clone())],
        through_revision: 1,
    };
    let mut side = Snapshot::default();
    side.insert(Summary {
        row_bound: None,
        record: Record {
            memory: memory(
                "__derived__/summary/x",
                "summary",
                "",
                "Replace the oboe reed.",
            ),
            revision: 1,
            supersedes: None,
        },
        meta,
    });
    let pinned = store.retrieval_with_heads().unwrap();
    let check = |snap: &(Arc<RetrievalIndex>, _, crate::RevisionCursor), date, override_date| {
        let mut context = QueryContext {
            question_date: session_date(date),
            ..Default::default()
        };
        if let Some(d) = override_date {
            context
                .session_dates
                .insert("plan".into(), session_date(d).unwrap());
        }
        side.expand(
            &["summary".into()],
            &snap.0,
            &snap.1,
            snap.2.revision(),
            &context,
        )
    };
    assert!(
        check(&pinned, "2024-03-07", None)
            .summaries
            .contains_key("summary")
    );
    assert_eq!(
        check(&pinned, "2024-03-08", None).priority,
        ["reed", "plan"]
    );
    assert_eq!(check(&pinned, "2024-02-29", None).priority, ["reed"]);
    assert_eq!(
        check(&pinned, "2024-03-02", Some("2024-04-01")).priority,
        ["reed"]
    );
    store
        .apply(&[Mutation::Replace {
            expected_id: "reed".into(),
            memory: memory("D1:0", "flute", "2024-03-02", "I play flute."),
        }])
        .unwrap();
    assert_eq!(
        check(&store.retrieval_with_heads().unwrap(), "2024-03-03", None).priority,
        ["plan"]
    );
    assert!(
        check(&pinned, "2024-03-03", None)
            .summaries
            .contains_key("summary")
    );
    store
        .apply(&[Mutation::Retract {
            key: b.key,
            expected_id: b.id,
        }])
        .unwrap();
    assert!(
        check(&store.retrieval_with_heads().unwrap(), "2024-03-03", None)
            .priority
            .is_empty()
    );
    let old = side.expand(
        &["summary".into()],
        &pinned.0,
        &pinned.1,
        0,
        &QueryContext::default(),
    );
    assert!(old.priority.is_empty());
}

#[test]
fn raw_detail_and_competing_summaries_have_distinct_delivery_contracts() {
    let ids = ["s", "a", "b", "c", "other", "s2"].map(str::to_owned);
    let groups = HashMap::from([
        ("s".into(), vec!["a".into(), "b".into(), "c".into()]),
        ("s2".into(), vec!["b".into(), "c".into()]),
    ]);
    let select =
        |scores: &[f32], mode| select_groups(vec![0, 5, 4, 1, 2, 3], &ids, &groups, scores, mode);
    // The strongest verbatim detail is within the 1.5 margin.
    let raw = select(&[3.4, 2., -1., -2., 1., -1.], EvidenceMode::Hybrid);
    assert_eq!(raw[0], 1);
    assert!(!raw.contains(&0));
    // Two related summaries have distinct support sets, but share a raw anchor.
    let scores = [7., 0., 1., -1., 3., 6.];
    assert_eq!(select(&scores, EvidenceMode::Hybrid), [0, 5, 4, 2]);
    let strict = select(&scores, EvidenceMode::OriginalsOnly);
    assert_eq!(&strict[..2], &[2, 1]);
    assert_eq!(
        strict.iter().copied().collect::<HashSet<_>>(),
        HashSet::from([1, 2, 3, 4])
    );
}

#[test]
fn cross_session_preferences_can_fill_the_hybrid_window() {
    let mut ids = Vec::new();
    let mut groups = HashMap::new();
    for n in 0..20 {
        let (s, t) = (format!("s{n}"), format!("D{n}:1"));
        ids.extend([s.clone(), t.clone()]);
        groups.insert(s, vec![t]);
    }
    let scores = (0..40)
        .map(|i| if i % 2 == 0 { 5. } else { 1. })
        .collect::<Vec<_>>();
    let order = (0..40).step_by(2).chain((1..40).step_by(2)).collect();
    let ranked = select_groups(order, &ids, &groups, &scores, EvidenceMode::Hybrid);
    assert!(ranked[..20].iter().all(|&i| groups.contains_key(&ids[i])));
}

#[test]
fn calendar_lookup_includes_boundaries_limits_the_extra_lane_and_removes_replaced_plans() {
    let mut calendar = Calendar::default();
    let dates = ["2024-02-28", "2024-02-29", "2024-03-01", "2024-03-02"];
    for n in 0..9 {
        calendar.update(&format!("plan-{n}"), dates[1], dates[2], true);
    }
    for (index, d) in dates.iter().enumerate() {
        let mut ids = vec!["plan-0".into()];
        calendar.supplement(session_date(d).unwrap(), &mut ids, |_| true);
        assert_eq!(ids.len(), if index == 1 || index == 2 { 5 } else { 1 });
        assert_eq!(ids.iter().collect::<HashSet<_>>().len(), ids.len());
    }
    for n in 0..9 {
        calendar.update(&format!("plan-{n}"), dates[1], dates[2], false);
    }
    assert!(calendar.0.is_empty());
}

#[test]
fn calendar_fills_all_four_places_after_scope_and_time_filters() -> Result<()> {
    let mut snapshot = Snapshot::default();
    let day = "2025-01-02";
    let today = session_date(day).unwrap();
    for n in 0..10 {
        let id = format!("p{n}");
        let meta = crate::MemoryMeta {
            namespace: Some(if n < 2 { "red" } else { "blue" }.into()),
            tags: if n == 2 {
                Vec::new()
            } else {
                vec!["music".into()]
            },
            ..Default::default()
        };
        let index = Arc::make_mut(&mut snapshot.index);
        index.insert(&id, &id, "piano", None);
        index.set_facets(&id, &id, "", Some(&meta));
        snapshot.insert(Summary {
            row_bound: None,
            record: Record {
                revision: 1,
                supersedes: None,
                memory: memory(&id, &id, "", "piano").with_metadata(meta),
            },
            meta: DistilledMeta {
                kind: DistilledKind::Foresight,
                domain: FacetDomain::Other,
                valid_window: Some((day.into(), day.into())),
                source_ids: vec![(id.clone(), id)],
                source_days: vec![Some(today.to_julian_day() + i32::from(n == 3 || n == 4))],
                through_revision: 1,
                event_date: None,
                topics: vec![],
                entities: vec![],
            },
        });
    }
    let context = QueryContext {
        question_date: Some(today),
        filter: crate::MemoryFilter {
            namespace: Some("blue".into()),
            tags: vec!["music".into()],
        },
        ..Default::default()
    };
    snapshot.restrict_time(&context, &RetrievalIndex::default());
    let lib = ScannLibrary::load(&ScannLibrary::default_path(), Default::default())?;
    let query = Query {
        text: "today",
        embedding: None,
    };
    let plans = snapshot.recall(&[query], &lib, QueryIntent::Lookup, &context, Stage::First)?;
    assert_eq!(plans.top, ["p5", "p6", "p7", "p8"]);
    Ok(())
}

#[test]
fn hybrid_leads_its_anchor_even_when_aspects_pinned_a_child_first() {
    let ids = ["s", "a", "b", "t", "c"].map(str::to_owned);
    let groups = HashMap::from([
        ("s".into(), vec!["a".into(), "b".into()]),
        ("t".into(), vec!["b".into(), "c".into()]),
    ]);
    let scores = [8., 4., 3., 7., 2.];
    let order = select_groups(
        vec![1, 2, 0, 3, 4],
        &ids,
        &groups,
        &scores,
        EvidenceMode::Hybrid,
    );
    assert_eq!(order, [0, 1, 3]);
}

#[test]
#[ignore = "requires local Qwen models, native ScaNN and the loopback planner"]
fn native_followup_recalls_target_summary_and_scores_only_the_new_records() {
    use crate::engine::{EngineModels, MemoryEngine, RecallOptions, hop::HopSearch};
    let models = EngineModels::load(
        "target/memoryh-models/qwen",
        "target/memoryh-models/yuanbao",
        "target/ort-cpu/build/Release/libonnxruntime.1.32.0.dylib",
        2,
    )
    .unwrap()
    .with_recall_options(RecallOptions {
        vector_limit: 1,
        keyword_limit: 1,
        ..Default::default()
    });
    let _foreground = models.splitter.router.activity.enter();
    let dir = tempfile::tempdir().unwrap();
    let store = MemoryEngine::open(dir.path(), Options::default(), models.clone()).unwrap();
    let anchor = memory(
        "A:0",
        "anchor",
        "2024-03-01",
        "My colleague Bob introduced me to Alice at work. That introduction was how we first met.",
    );
    let name = memory(
        "B:0",
        "name",
        "2024-03-04",
        "I caught up with Bob at the weekend.",
    );
    let destination = memory(
        "B:7",
        "district",
        "2024-03-04",
        "He moved to Hangzhou's West Lake District.",
    );
    store
        .apply(&[anchor.clone(), name.clone(), destination.clone()].map(Mutation::Put))
        .unwrap();
    let (raw, heads, cursor) = store.store.retrieval_with_heads().unwrap();
    let meta = DistilledMeta {
        entities: vec![],
        domain: crate::engine::FacetDomain::Other,
        kind: DistilledKind::Relation,
        source_days: [&name, &destination]
            .map(|m| session_date(&m.source).map(|d| d.to_julian_day()))
            .into(),
        source_ids: vec![(name.key, name.id), (destination.key, destination.id)],
        through_revision: cursor.revision(),
        topics: vec!["relocation".into()],
        event_date: None,
        valid_window: None,
    };
    let summary = memory(
        "__derived__/summary/0/B/0",
        "summary",
        &serde_json::to_string(&meta).unwrap(),
        "Bob moved to Hangzhou's West Lake District.",
    );
    let mut side = Snapshot::default();
    Arc::make_mut(&mut side.index).insert(
        &summary.id,
        &summary.key,
        &summary.body,
        models.encoder.embed(&[&summary.body]).unwrap().pop(),
    );
    side.insert(Summary {
        row_bound: None,
        record: Record {
            memory: summary,
            revision: 1,
            supersedes: None,
        },
        meta,
    });
    let context = QueryContext {
        question_date: session_date("2024-04-01"),
        ..Default::default()
    };
    let base = store.scann.current();
    let read = ReadSnapshot {
        raw: &raw,
        source: &store.store,
        side: &side,
        library: &store.scann.library,
        base: &base,
        heads: &heads,
        revision: cursor.revision(),
        context: &context,
        source_heads: &heads,
        distiller: None,
        recomputer: None,
    };
    let question = "Which district did the colleague who introduced me to Alice move to?";
    let follow = models
        .splitter
        .follow_up(
            question,
            &[crate::engine::hop::Evidence::new(&anchor.body, None)],
            true,
        )
        .unwrap()
        .expect("the district is missing");
    let prior = store.store.get("A:0").unwrap().unwrap();
    let next = HopSearch {
        store: &store,
        read: &read,
        intent: QueryIntent::Lookup,
    }
    .run(
        &context.query(question),
        follow,
        &[prior],
        &mut Default::default(),
    )
    .unwrap();
    let ids: HashSet<_> = next.records.iter().map(|r| r.memory.id.as_str()).collect();
    assert_eq!(ids, HashSet::from(["summary", "name", "district"]));
    assert_eq!(next.groups["summary"], ["name", "district"]);
    assert_eq!(
        next.scoring.pairs,
        next.records.len() * (1 + next.queries.len())
    );
    assert!(
        next.aspects
            .iter()
            .all(|aspect| aspect[0] == f32::NEG_INFINITY)
    );
}

#[test]
fn long_utf8_turns_expose_only_exact_numbered_excerpts() {
    let body = format!("{}保留在中间{}", "前".repeat(1200), "后".repeat(1200));
    let row = Record {
        memory: memory("D5:01", "v1", "2024-02-28", &body),
        revision: 1,
        supersedes: None,
    };
    let rows = [row];
    let excerpts = lines(&rows, rows.len());
    assert_eq!(excerpts.len(), 1);
    let line = &excerpts[0];
    assert!(
        [line.text, line.tail.unwrap()]
            .iter()
            .all(|t| body.contains(t) && !t.contains("保留在中间"))
    );
    let fake = json!({"kind":"foresight","body":"有两段记录。","event_date":"","valid_from":"2024-02-28","valid_until":"2024-03-01","limit_quote":"前后","topics":[],"sources":[1]});
    assert!(
        serde_json::from_value::<Draft>(fake)
            .unwrap()
            .ground(&excerpts, 1)
            .is_none()
    );
    let draft = json!({"kind":"episodic","body":"有两段记录。","event_date":"","valid_from":"","valid_until":"","limit_quote":"","topics":[],"sources":[1]});
    let (_, meta) = serde_json::from_value::<Draft>(draft)
        .unwrap()
        .ground(&excerpts, 1)
        .unwrap();
    assert_eq!(meta.source_ids, [("D5:01".into(), "v1".into())]);
}

#[test]
fn fifty_session_rollup_slices_by_head_and_date_and_projects_distinct_habits() {
    use crate::engine::{Date, evidence::select_with_rollups};
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path(), Options::default())
        .unwrap()
        .into_shared();
    let mut side = Snapshot::default();
    let mut raw = Vec::new();
    let first = session_date("2025-01-01").unwrap();
    for n in 0..50 {
        let d = if n == 49 {
            session_date("2025-07-01").unwrap()
        } else {
            Date::from_julian_day(first.to_julian_day() + n).unwrap()
        };
        let key = format!("D{n}:0");
        let id = format!("t{n}");
        let atom = format!("s{n}");
        let text = match n % 5 {
            0 => "Morning coffee is iced.",
            1 => "Switched to hot oat milk coffee.",
            2 => "Avoid cilantro.",
            3 => "Keeps a fasting window.",
            _ => "Prefers steamed greens.",
        };
        raw.push(Mutation::Put(memory(&key, &id, &d.to_string(), text)));
        let mut vector = vec![0.; 1024];
        vector[n as usize % 5] = 1.;
        if n % 5 == 1 {
            vector[0] = 0.8;
            vector[1] = 0.6;
        }
        Arc::make_mut(&mut side.index).insert(&atom, &atom, text, Some(vector));
        side.insert(Summary {
            row_bound: None,
            record: Record {
                revision: 1,
                supersedes: None,
                memory: memory(&atom, &atom, "", text),
            },
            meta: DistilledMeta {
                entities: vec![],
                kind: DistilledKind::Preference,
                domain: FacetDomain::Diet,
                event_date: None,
                valid_window: None,
                topics: vec![" Food ".into()],
                source_ids: vec![(key, id)],
                source_days: vec![Some(d.to_julian_day())],
                through_revision: if n == 47 { 99 } else { 1 },
            },
        });
    }
    store.apply(&raw).unwrap();
    store
        .apply(&[
            Mutation::Retract {
                key: "D48:0".into(),
                expected_id: "t48".into(),
            },
            Mutation::Replace {
                expected_id: "t45".into(),
                memory: memory("D45:0", "new45", "2025-04-01", "Changed breakfast."),
            },
        ])
        .unwrap();
    let (raw, heads, cursor) = store.retrieval_with_heads().unwrap();
    let mut context = QueryContext {
        question_date: session_date("2025-06-01"),
        ..Default::default()
    };
    context
        .session_dates
        .insert("t46".into(), session_date("2025-08-01").unwrap());
    let view = AsOf {
        raw: &raw,
        heads: &heads,
        revision: cursor.revision(),
        context: &context,
    };
    let run = |q: &str, count, intent| {
        let seeds: Vec<_> = (0..count).map(|i| format!("s{i}")).collect();
        let mut exp = side.expand(&seeds, &raw, &heads, cursor.revision(), &context);
        let cards = side
            .rollups(&view, &mut exp, q, intent, |body, _| Ok(body.len() < 360))
            .unwrap();
        (exp, cards)
    };
    assert!(
        run("What was on my plate?", 1, QueryIntent::Lookup)
            .1
            .is_empty()
    );
    assert!(
        !run("What was on my plate?", 4, QueryIntent::Lookup)
            .1
            .is_empty()
    );
    assert!(
        !run("What should I eat?", 1, QueryIntent::Recommendation)
            .1
            .is_empty()
    );
    let (exp, cards) = run("Summarize my habits", 4, QueryIntent::Lookup);
    assert_eq!(cards.len(), 1);
    let (id, card) = cards.iter().next().unwrap();
    assert_eq!(card.sources.len(), 45);
    assert_eq!(card.clusters.len(), 4);
    let timeline = &exp.summaries[id].memory.body;
    assert_eq!(timeline.lines().count(), 6);
    assert!(timeline.contains("Switched") && timeline.contains("coffee is iced"));
    for n in 45..50 {
        assert!(!card.sources.contains(&format!("t{n}")));
    }
    let meta: serde_json::Value = serde_json::from_str(&exp.summaries[id].memory.source).unwrap();
    assert_eq!(meta["source_ids"].as_array().unwrap().len(), 45);
    let mut ids = vec![id.clone(), "unrelated".into()];
    ids.extend(card.members.iter().cloned());
    ids.extend(card.sources.iter().cloned());
    let mut scores = vec![0.; ids.len()];
    scores[0] = 6.;
    scores[1] = 5.;
    for n in 0..4 {
        let i = ids.iter().position(|id| id == &format!("s{n}")).unwrap();
        scores[i] = 2.;
    }
    let order = (0..ids.len()).collect::<Vec<_>>();
    let atom_groups: HashMap<_, _> = card
        .members
        .iter()
        .map(|id| (id.clone(), vec![format!("t{}", &id[1..])]))
        .collect();
    let hybrid = select_with_rollups(
        order.clone(),
        &ids,
        &atom_groups,
        &cards,
        &scores,
        EvidenceMode::Hybrid,
    );
    assert_eq!(&hybrid[..2], &[0, 1]);
    let strict = select_with_rollups(
        order.clone(),
        &ids,
        &atom_groups,
        &cards,
        &scores,
        EvidenceMode::OriginalsOnly,
    );
    assert!(strict.iter().all(|&i| i == 1 || ids[i].starts_with('t')));
    assert!(
        card.clusters
            .iter()
            .all(|c| strict[..4].iter().any(|&i| c.contains(&ids[i])))
    );
    scores[0] = 0.;
    assert!(
        !select_with_rollups(
            order,
            &ids,
            &atom_groups,
            &cards,
            &scores,
            EvidenceMode::Hybrid
        )
        .contains(&0)
    );
    side.remove("s0");
    assert!(!side.by_domain[&FacetDomain::Diet].contains("s0"));
    assert!(!side.by_topic["food"].contains("s0"));
}

#[test]
#[ignore = "requires local Qwen models, native ScaNN and the four-slot loopback planner"]
fn native_rollup_survives_retraction_and_excludes_future_sessions_before_redistilling() {
    use crate::engine::{EngineModels, MemoryEngine};
    use std::collections::BTreeSet;
    use std::time::{Duration, Instant};
    let models = EngineModels::load(
        "target/memoryh-models/qwen",
        "target/memoryh-models/yuanbao",
        "target/ort-cpu/build/Release/libonnxruntime.1.32.0.dylib",
        4,
    )
    .unwrap();
    let long = format!(
        "assistant: 开场 {} MiddleOnly {} 尾部真名",
        "early first ".repeat(1500),
        "later next ".repeat(1500)
    );
    let dense = models.encoder.index_body(&long).unwrap();
    assert!(
        dense.starts_with("assistant: 开场")
            && dense.ends_with("尾部真名")
            && !dense.contains("MiddleOnly")
    );
    let user = long.replacen("assistant:", "user:", 1);
    let indexed_user = models.encoder.index_body(&user).unwrap();
    assert!(
        indexed_user.starts_with("user: 开场")
            && indexed_user.ends_with("尾部真名")
            && !indexed_user.contains("MiddleOnly")
    );
    assert!(indexed_user.len() > dense.len());
    let dir = tempfile::tempdir().unwrap();
    let store = MemoryEngine::open(dir.path(), Options::default(), models).unwrap();
    let meals = [
        "I always leave cilantro out of my meals because the taste is soapy.",
        "I drink an iced Americano with breakfast on workdays.",
        "I use oat milk in my coffee because cream upsets my stomach.",
        "I prefer lunch after noon because I practice intermittent fasting.",
        "I avoid raw onion on sandwiches because of the aftertaste.",
    ];
    let entries: Vec<_> = (0..45)
        .map(|i| {
            let key = format!("D{i}:0");
            let date = if i == 44 {
                "2025-07-01".into()
            } else {
                format!("2025-{:02}-{:02}", 1 + i / 20, 1 + i % 20)
            };
            let body = if i == 44 {
                "I switched to a sesame-free diet in July.".to_owned()
            } else {
                meals[i % 5].into()
            };
            memory(&key, &key, &date, &format!("user: {body}"))
        })
        .collect();
    store
        .apply(
            &entries
                .iter()
                .cloned()
                .map(Mutation::Put)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let start = Instant::now();
    let side = store.distilled.as_ref().unwrap();
    while side.snapshot().through_revision < 1 {
        assert!(
            start.elapsed() < Duration::from_secs(300),
            "sidecar did not catch up"
        );
        std::thread::sleep(Duration::from_millis(200));
    }
    let _guard = store.models.splitter.router.activity.enter();
    let cutoff = QueryContext {
        question_date: session_date("2025-06-01"),
        ..Default::default()
    };
    let query = "Summarize my overall dietary preferences and eating habits across my meals, including foods I avoid and what I drink.";
    let before = store
        .retrieve_with_options(query, Some(20), &cutoff, EvidenceMode::Hybrid)
        .unwrap();
    let sources = |p: &crate::engine::SearchProfile| -> BTreeSet<String> {
        p.summary_sources
            .iter()
            .filter(|(id, _)| id.starts_with("__derived__/rollup/"))
            .flat_map(|(_, ids)| ids.iter().cloned())
            .collect()
    };
    let before_sources = sources(&before);
    let snapshot = side.snapshot();
    eprintln!(
        "extracted {} atoms by domain: {:?}",
        snapshot.entries.len(),
        snapshot
            .by_domain
            .iter()
            .map(|(d, ids)| (d, ids.len()))
            .collect::<Vec<_>>()
    );
    let expected: BTreeSet<_> = entries[..44].iter().map(|m| m.id.clone()).collect();
    assert_eq!(before_sources, expected);
    let delivered: Vec<_> = before
        .records
        .iter()
        .filter(|r| r.memory.id.starts_with("__derived__/rollup/"))
        .collect();
    assert_eq!(delivered.len(), 1);
    let tokenizer = store.models.card_tokenizer.as_ref().unwrap();
    assert!(
        tokenizer
            .fits(
                &delivered[0].memory.body,
                tokenizer.budget(&cutoff.query(query)).unwrap(),
                None
            )
            .unwrap()
    );
    let retracted = before_sources.iter().next().unwrap().clone();
    store
        .apply(&[Mutation::Retract {
            key: retracted.clone(),
            expected_id: retracted.clone(),
        }])
        .unwrap();
    let after = store
        .retrieve_with_options(query, Some(20), &cutoff, EvidenceMode::OriginalsOnly)
        .unwrap();
    let after_sources = sources(&after);
    assert!(!after_sources.contains(&retracted) && !after_sources.contains("D44:0"));
    assert_eq!(after_sources.len(), 43);
    assert!(after.records.iter().all(|r| {
        r.memory.id != retracted
            && r.memory.id != "D44:0"
            && entries
                .iter()
                .any(|m| m.id == r.memory.id && m.body == r.memory.body)
    }));
    assert_eq!(
        side.snapshot().through_revision,
        1,
        "verifies immediate read-time invalidation"
    );
    let original = memory("Long:1", "long-assistant", "2025-05-01", &long);
    store.apply(&[Mutation::Put(original.clone())]).unwrap();
    assert_eq!(
        store
            .store
            .recalled_records(std::slice::from_ref(&original.id))
            .unwrap()[0]
            .memory
            .body,
        long
    );
    assert_eq!(
        store
            .store
            .retrieval_snapshot()
            .unwrap()
            .lexical("MiddleOnly", 1)
            .unwrap(),
        [original.id]
    );
    eprintln!(
        "45-session real distillation: before={} after={} hybrid_cards={} rollup_ms={:.3} strict_rollup_ms={:.3}",
        before_sources.len(),
        after_sources.len(),
        before
            .records
            .iter()
            .filter(|r| r.memory.id.starts_with("__derived__/rollup/"))
            .count(),
        before.rollup_time.as_secs_f64() * 1000.,
        after.rollup_time.as_secs_f64() * 1000.
    );
}

#[test]
fn named_entity_and_event_cards_use_live_dated_originals_across_sessions() {
    let dir = tempfile::tempdir().unwrap();
    let db = Store::open(dir.path(), Options::default())
        .unwrap()
        .into_shared();
    let mut side = Snapshot::default();
    let mut rows = Vec::new();
    for (i, (date, text, kind)) in [
        ("2025-01-05", "Mia joined Atlas.", DistilledKind::Episodic),
        (
            "2025-02-08",
            "Mia moved to Suzhou.",
            DistilledKind::Relation,
        ),
        (
            "2025-02-12",
            "Mia is assigned to Atlas until March.",
            DistilledKind::Foresight,
        ),
        (
            "2025-03-12",
            "Mia transferred to Dublin.",
            DistilledKind::Episodic,
        ),
        ("2025-01-12", "Mia resigned.", DistilledKind::Episodic),
    ]
    .iter()
    .enumerate()
    {
        let key = format!("D{i}:0");
        let id = format!("v{i}");
        let raw = Record {
            memory: memory(&key, &id, date, text),
            revision: 1,
            supersedes: None,
        };
        let mut draft = json!({"kind":kind,"domain":"work","body":text,"topics":["work"],"sources":[1],"event_date":date});
        if *kind == DistilledKind::Foresight {
            draft["valid_from"] = json!("2025-02-01");
            draft["valid_until"] = json!("2025-03-01");
            draft["limit_quote"] = json!("until March");
        }
        let (body, meta) = serde_json::from_value::<Draft>(draft)
            .unwrap()
            .ground(&lines(std::slice::from_ref(&raw), 1), 1)
            .unwrap();
        assert!(meta.entities.iter().any(|n| n == "Mia"));
        let atom = format!("s{i}");
        side.insert(Summary {
            row_bound: None,
            record: Record {
                memory: memory(&atom, &atom, "", &body),
                revision: 1,
                supersedes: None,
            },
            meta,
        });
        rows.push(Mutation::Put(raw.memory));
    }
    db.apply(&rows).unwrap();
    db.apply(&[Mutation::Retract {
        key: "D4:0".into(),
        expected_id: "v4".into(),
    }])
    .unwrap();
    let (raw, heads, cursor) = db.retrieval_with_heads().unwrap();
    for (question, kind) in [
        ("Summarize Mia's history", "entity"),
        ("Summarize Mia's work history", "entity"),
        ("总结过去一年的工作变化", "event_timeline"),
    ] {
        for (date, n) in [("2025-02-20", 3), ("2025-03-10", 2)] {
            let context = QueryContext {
                question_date: session_date(date),
                ..Default::default()
            };
            let view = AsOf {
                raw: &raw,
                heads: &heads,
                revision: cursor.revision(),
                context: &context,
            };
            let mut exp = Expansion::default();
            let cards = side
                .rollups(&view, &mut exp, question, QueryIntent::Lookup, |_, _| {
                    Ok(true)
                })
                .unwrap();
            assert_eq!(cards.len(), 1);
            let (id, card) = cards
                .iter()
                .find(|(id, _)| {
                    serde_json::from_str::<serde_json::Value>(&exp.summaries[*id].memory.source)
                        .unwrap()["card_type"]
                        == kind
                })
                .unwrap();
            assert_eq!(card.sources.len(), n);
            assert!(!card.sources.iter().any(|s| s == "v3" || s == "v4"));
            assert!(card.members.iter().any(|m| exp.groups.contains_key(m)));
            let meta: serde_json::Value =
                serde_json::from_str(&exp.summaries[id].memory.source).unwrap();
            assert_eq!(meta["line_sources"][0], json!(["v0"]));
            assert_eq!(meta["line_sources"][n - 1], json!(["v1"]));
        }
    }
}
