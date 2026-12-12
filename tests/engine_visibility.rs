#![cfg(feature = "engine")]
//! End-to-end recall against in-process, context-sensitive model adapters.
use memoryh::engine::{
    EmbeddingAdapter, EngineModels, MemoryEngine, QueryContext, RerankAdapter,
    llm::{CallbackAdapter, ModelRouter, ResourceKind, StructuredRequest},
};
use memoryh::{Memory, MemoryMeta, Mutation, Options, Result, VectorStorage};
use serde_json::json;
use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::Duration,
};
use tempfile::tempdir;
fn mem(id: &str, body: &str) -> Memory {
    Memory {
        id: id.into(),
        key: id.into(),
        body: body.into(),
        ..Default::default()
    }
}

struct Fake(Arc<Mutex<Vec<Vec<String>>>>);
impl EmbeddingAdapter for Fake {
    fn resource_kind(&self) -> ResourceKind {
        ResourceKind::RemoteApi
    }
    fn marker(&self) -> &str {
        "context-test-v1"
    }
    fn dimension(&self) -> usize {
        32
    }
    fn embed(&self, texts: &[&str], _: Duration) -> Result<Vec<Vec<f32>>> {
        self.0
            .lock()
            .unwrap()
            .push(texts.iter().map(|t| t.to_string()).collect());
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0.0; 32];
                v[0] = 1.;
                v[1] = 0.1234;
                if t.starts_with("rival") {
                    v[1] = 0.6;
                } else if t.starts_with("past") || t.contains("Session context: Barbara") {
                    v[0] = 0.2;
                    v[1] = 1.;
                }
                v
            })
            .collect())
    }
}
impl RerankAdapter for Fake {
    fn resource_kind(&self) -> ResourceKind {
        ResourceKind::RemoteApi
    }
    fn is_yuanbao(&self) -> bool {
        false
    }
    fn score(&self, _: &str, pairs: &[(&str, &str)], _: Duration) -> Result<Vec<f32>> {
        Ok(vec![3.; pairs.len()])
    }
}

fn models(dir: &Path, seen: Arc<Mutex<Vec<Vec<String>>>>) -> Result<EngineModels> {
    let planner = CallbackAdapter::new(ResourceKind::RemoteApi, |_: StructuredRequest<'_>| {
        Ok(
            json!({"intent":"lookup","keywords":["needle","shop"],"subquestions":[],"bridge_needed":false}),
        )
    });
    let adapter = Arc::new(Fake(seen));
    EngineModels::load_with_adapters(dir, dir, dir, 1, None, Some(adapter.clone()), Some(adapter))?
        .with_derived_views(false)
        .with_llm_router(ModelRouter::new(planner))
        .with_max_hops(1)
}

#[test]
fn recompute_uses_the_same_session_date_role_and_entities_as_ingestion() -> Result<()> {
    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let models = models(dir.path(), calls.clone())?;
    let store = MemoryEngine::open(
        dir.path(),
        Options::default().with_vector_storage(VectorStorage::CompactSq8),
        models,
    )?;
    let m = |id: &str, n: u64, body: &str| {
        mem(id, body).with_metadata(MemoryMeta {
            session_id: Some("conv".into()),
            turn_index: Some(n),
            role: Some("user".into()),
            timestamp_ms: Some(1735689600000),
            ..Default::default()
        })
    };
    store.apply(&[
        Mutation::Put(m("host1", 1, "I met Alice")),
        Mutation::Put(m("host2", 2, "a needle")),
    ])?;
    let p = store.retrieve_profiled("needle shop", 2)?;
    let calls = calls.lock().unwrap();
    assert!(calls[0].iter().any(|text| text.contains("Date: 2025-01-01")
        && text.contains("Session context: Alice")
        && text.ends_with("user: a needle")));
    let mut first = calls[0].clone();
    let mut second = calls.last().unwrap().clone();
    first.sort();
    second.sort();
    assert!(
        p.recomputed_vectors > 0,
        "this case must exercise SQ8 recomputation"
    );
    assert_eq!(
        first, second,
        "same input for initial encoding and recomputation"
    );
    Ok(())
}

#[test]
fn future_hits_do_not_exhaust_either_recall_lane() -> Result<()> {
    let dir = tempdir()?;
    let models = models(dir.path(), Default::default())?;
    for n in [0, 128] {
        let path = dir.path().join(format!("case-{n}"));
        let store = MemoryEngine::open(&path, Options::default(), models.clone())?;
        let mut batch = vec![Mutation::Put(
            mem("past", "past needle shop").with_metadata(MemoryMeta {
                timestamp_ms: Some(1000),
                ..Default::default()
            }),
        )];
        for i in 0..n {
            batch.push(Mutation::Put(
                mem(&format!("future{i:03}"), "needle shop").with_metadata(MemoryMeta {
                    timestamp_ms: Some(3000),
                    ..Default::default()
                }),
            ));
        }
        store.apply(&batch)?;
        let ctx = QueryContext {
            as_of_ms: Some(2000),
            ..Default::default()
        };
        let p = store.retrieve_profiled_with_context("needle shop", Some(1), &ctx)?;
        assert_eq!(p.recall_lanes[0].vector[0].id, "past");
        assert_eq!(p.recall_lanes[0].keyword[0].id, "past");
        assert_eq!(
            p.ranked_ids,
            ["past"],
            "future events cannot consume both candidate lists"
        );
    }
    Ok(())
}

#[test]
fn recompute_never_inherits_entities_from_a_different_namespace() -> Result<()> {
    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let models = models(dir.path(), calls.clone())?;
    let store = MemoryEngine::open(
        dir.path(),
        Options::default().with_vector_storage(VectorStorage::CompactSq8),
        models,
    )?;
    let records = vec![
        Mutation::Put(mem("conv:1", "I like Redwoods").with_metadata(MemoryMeta {
            entities: vec!["Redwoods".into()],
            ..Default::default()
        })),
        Mutation::Put(mem("conv:2", "needle").with_metadata(MemoryMeta {
            namespace: Some("blue".into()),
            ..Default::default()
        })),
        Mutation::Put(mem("conv:3", "shop").with_metadata(MemoryMeta {
            namespace: Some("blue".into()),
            ..Default::default()
        })),
    ];
    store.apply(&records)?;
    let ctx = QueryContext {
        filter: memoryh::MemoryFilter {
            namespace: Some("blue".into()),
            ..Default::default()
        },
        ..Default::default()
    };
    let p = store.retrieve_profiled_with_context("needle shop", Some(2), &ctx)?;
    assert_eq!(p.ranked_ids.len(), 2);
    let calls = calls.lock().unwrap();
    assert!(
        p.recomputed_vectors > 0,
        "this case must exercise SQ8 recomputation"
    );
    assert!(
        calls
            .iter()
            .skip(1)
            .flatten()
            .all(|text| !text.contains("Redwoods")),
        "names must stay within the embedding request's namespace"
    );
    Ok(())
}

#[test]
fn scoped_queries_do_not_inherit_hidden_names_or_reuse_the_unfiltered_vector() -> Result<()> {
    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let engine = MemoryEngine::open(
        dir.path(),
        Options::default().with_vector_storage(VectorStorage::CompactSq8),
        models(dir.path(), calls.clone())?,
    )?;
    engine.apply(&[
        Mutation::Put(mem("D:1", "I met Barbara").with_metadata(MemoryMeta {
            timestamp_ms: Some(3000),
            entities: vec!["Barbara".into()],
            ..Default::default()
        })),
        Mutation::Put(mem("D:2", "she owns a bakery").with_metadata(MemoryMeta {
            timestamp_ms: Some(1000),
            tags: vec!["public".into()],
            ..Default::default()
        })),
    ])?;
    let query = |ctx: &QueryContext| -> Result<_> {
        let p = engine.retrieve_profiled_with_context("Barbara", Some(2), ctx)?;
        let lane = &p.recall_lanes[0];
        let score = lane.vector.iter().find(|h| h.id == "D:2").unwrap().score;
        Ok((lane.keyword.iter().any(|h| h.id == "D:2"), score))
    };
    let full = query(&QueryContext::default())?;
    assert!(full.0);
    calls.lock().unwrap().clear();
    for ctx in [
        QueryContext {
            as_of_ms: Some(2000),
            ..Default::default()
        },
        QueryContext {
            filter: memoryh::MemoryFilter {
                tags: vec!["public".into()],
                ..Default::default()
            },
            ..Default::default()
        },
    ] {
        let (inherited, score) = query(&ctx)?;
        assert!(
            !inherited,
            "filter {:?}, cutoff {:?}",
            ctx.filter, ctx.as_of_ms
        );
        assert!(score > full.1 + 0.5);
    }
    let requests = calls.lock().unwrap().clone();
    assert!(
        requests
            .iter()
            .flatten()
            .any(|t| t.contains("she owns a bakery"))
    );
    assert!(
        requests
            .iter()
            .flatten()
            .all(|t| !t.contains("Session context: Barbara"))
    );
    assert_eq!(query(&QueryContext::default())?, full);
    Ok(())
}

#[test]
fn hybrid_checks_every_source_day_for_both_cutoffs() -> Result<()> {
    use memoryh::engine::{EvidenceMode, llm::LlmRole, session_date};
    struct DistillRank;
    impl RerankAdapter for DistillRank {
        fn resource_kind(&self) -> ResourceKind {
            ResourceKind::RemoteApi
        }
        fn is_yuanbao(&self) -> bool {
            false
        }
        fn score(&self, _: &str, pairs: &[(&str, &str)], _: Duration) -> Result<Vec<f32>> {
            Ok(pairs
                .iter()
                .map(|(_, d)| if d.contains("switched") { 9.0 } else { 2.0 })
                .collect())
        }
    }
    let dir = tempdir()?;
    let adapter = Arc::new(Fake(Default::default()));
    let planner = CallbackAdapter::new(ResourceKind::RemoteApi, |r: StructuredRequest<'_>| {
        if r.role == LlmRole::Plan {
            return Ok(
                json!({"intent":"lookup","keywords":["tea","coffee"],"subquestions":[],"bridge_needed":false}),
            );
        }
        let fields = &r.schema.native()["properties"];
        if fields.get("memories").is_some() {
            return Ok(
                json!({"memories":[[[1,2],"preference","diet","I switched from tea to coffee.",["tea","coffee"],null]]}),
            );
        }
        let mut v = json!({});
        for k in fields.as_object().unwrap().keys() {
            v[k] = json!([]);
        }
        Ok(v)
    });
    let models = EngineModels::load_with_adapters(
        dir.path(),
        dir.path(),
        dir.path(),
        1,
        None,
        Some(adapter),
        Some(Arc::new(DistillRank)),
    )?
    .with_derived_views(true)
    .with_llm_router(ModelRouter::new(planner))
    .with_max_hops(1)?;
    let store = MemoryEngine::open(dir.path(), Options::default(), models)?;
    let mut a = mem("D:1", "User: I like tea. Should I try another drink?");
    a.source = "2025-01-01".into();
    let mut b = mem("D:2", "User: Now I choose coffee instead of tea.");
    b.source = "2025-01-03".into();
    store.apply(&[Mutation::Put(a), Mutation::Put(b)])?;
    let start = std::time::Instant::now();
    loop {
        let p = store.retrieve_profiled("Which drink?", 3)?;
        if p.distilled_through_revision == 1 {
            assert!(!p.summary_sources.is_empty());
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(8),
            "did not receive summary"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let day = session_date("2025-01-02").unwrap();
    let ms = day.midnight().assume_utc().unix_timestamp() * 1000;
    for ctx in [
        QueryContext {
            question_date: Some(day),
            ..Default::default()
        },
        QueryContext {
            as_of_ms: Some(ms),
            ..Default::default()
        },
    ] {
        let p = store.retrieve_with_options("Which drink?", Some(3), &ctx, EvidenceMode::Hybrid)?;
        assert!(
            p.delivery_blocks
                .iter()
                .flat_map(|b| &b.source_ids)
                .all(|id| id != "D:2"),
            "derived evidence must respect every source date"
        );
        assert_eq!(p.ranked_ids, ["D:1"]);
    }
    Ok(())
}

#[test]
fn earlier_correction_produces_the_same_score_hot_and_cold() -> Result<()> {
    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let models = models(dir.path(), calls.clone())?;
    let opts = Options::default().with_vector_storage(VectorStorage::CompactSq8);
    let engine = MemoryEngine::open(dir.path(), opts.clone(), models.clone())?;
    engine.apply(&[
        Mutation::Put(mem("D:1", "I met Alice")),
        Mutation::Put(mem("D:2", "she owns a shop")),
    ])?;
    engine.retrieve_profiled("needle shop", 2)?;
    calls.lock().unwrap().clear();
    let mut next = mem("second", "I met Barbara");
    next.key = "D:1".into();
    engine.apply(&[Mutation::Replace {
        memory: next,
        expected_id: "D:1".into(),
    }])?;
    let profile = engine.retrieve_profiled("needle shop", 2)?;
    assert!(
        calls
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .any(|text| text.contains("Session context: Barbara"))
    );
    let hot = profile.recall_lanes[0]
        .vector
        .iter()
        .find(|h| h.id == "D:2")
        .unwrap()
        .score;
    drop(engine);
    let engine = MemoryEngine::open(dir.path(), opts, models)?;
    let profile = engine.retrieve_profiled("needle shop", 2)?;
    let cold = profile.recall_lanes[0]
        .vector
        .iter()
        .find(|h| h.id == "D:2")
        .unwrap()
        .score;
    assert!(
        (hot - cold).abs() < 1e-5,
        "a cache hit must not change the score at a fixed revision"
    );
    Ok(())
}

#[test]
fn changed_context_can_cross_the_old_sq8_cutoff_after_checkpoint_or_retraction() -> Result<()> {
    use memoryh::engine::{RecallOptions, RecomputeOptions};
    let dir = tempdir()?;
    let models = models(dir.path(), Default::default())?
        .with_recall_options(RecallOptions {
            vector_limit: 1,
            ..Default::default()
        })
        .with_recompute_options(RecomputeOptions {
            max_recompute: 1,
            ..Default::default()
        });
    let options = Options {
        vector_storage: VectorStorage::CompactSq8,
        segment_bytes: 64,
        ..Default::default()
    };
    let engine = MemoryEngine::open(dir.path(), options.clone(), models.clone())?;
    let winner = |engine: &MemoryEngine| -> Result<String> {
        let p = engine.retrieve_profiled("needle shop", 1)?;
        assert!(p.recomputed_vectors <= 1);
        Ok(p.recall_lanes[0].vector[0].id.clone())
    };
    engine.apply(&[
        Mutation::Put(mem("D:1", "past Barbara")),
        Mutation::Put(mem("D:2", "she owns a shop")),
        Mutation::Put(mem("other", "rival shop")),
    ])?;
    assert_eq!(winner(&engine)?, "other");
    engine.apply(&[Mutation::Retract {
        key: "D:1".into(),
        expected_id: "D:1".into(),
    }])?;
    assert_eq!(winner(&engine)?, "D:2");
    engine.compact_vectors()?;
    drop(engine);
    let engine = MemoryEngine::open(dir.path(), options, models)?;
    assert_eq!(winner(&engine)?, "D:2");
    // Inserting an earlier turn out of order restores the original context.
    let mut again = mem("again", "past Barbara");
    again.key = "D:1".into();
    engine.apply(&[Mutation::Put(again)])?;
    assert_eq!(winner(&engine)?, "other");
    Ok(())
}

#[test]
fn scoped_refinement_finds_early_matches_among_many_hidden_predecessors() -> Result<()> {
    use memoryh::engine::{RecallOptions, RecomputeOptions};
    let dir = tempdir()?;
    let calls = Arc::new(Mutex::new(Vec::new()));
    let models = models(dir.path(), calls.clone())?
        .with_recall_options(RecallOptions {
            vector_limit: 1,
            ..Default::default()
        })
        .with_recompute_options(RecomputeOptions {
            max_recompute: 2,
            ..Default::default()
        });
    let engine = MemoryEngine::open(
        dir.path(),
        Options::default().with_vector_storage(VectorStorage::CompactSq8),
        models,
    )?;
    let mut batch = Vec::new();
    for i in 0..128 {
        batch.push(Mutation::Put(
            mem(&format!("D{i}:1"), "past Barbara").with_metadata(MemoryMeta {
                timestamp_ms: Some(3000),
                ..Default::default()
            }),
        ));
        let body = if i == 0 {
            "needle shop"
        } else {
            "she likes tea"
        };
        batch.push(Mutation::Put(mem(&format!("D{i}:2"), body).with_metadata(
            MemoryMeta {
                tags: vec!["public".into()],
                timestamp_ms: Some(1000),
                ..Default::default()
            },
        )));
    }
    for id in ["other1", "other2"] {
        batch.push(Mutation::Put(mem(id, "rival").with_metadata(MemoryMeta {
            tags: vec!["public".into()],
            ..Default::default()
        })));
    }
    engine.apply(&batch)?;
    calls.lock().unwrap().clear();
    for ctx in [
        QueryContext {
            as_of_ms: Some(2000),
            ..Default::default()
        },
        QueryContext {
            filter: memoryh::MemoryFilter {
                tags: vec!["public".into()],
                ..Default::default()
            },
            ..Default::default()
        },
    ] {
        let p = engine.retrieve_profiled_with_context("needle shop", Some(1), &ctx)?;
        assert_eq!(p.recall_lanes[0].vector[0].id, "D0:2");
        assert_eq!(p.recomputed_vectors, 2);
    }
    let calls = calls.lock().unwrap();
    assert!(calls.iter().flatten().any(|text| text == "rival"));
    assert!(
        calls
            .iter()
            .flatten()
            .all(|text| !text.contains("Barbara") && !text.contains("she likes tea"))
    );
    Ok(())
}

#[test]
fn timestamp_precision_overrides_and_scopes_survive_checkpoint_reopen() -> Result<()> {
    use memoryh::engine::session_date;
    let dir = tempdir()?;
    let models = models(dir.path(), Default::default())?;
    let options = Options {
        segment_bytes: 50,
        ..Default::default()
    };
    let engine = MemoryEngine::open(dir.path(), options.clone(), models.clone())?;
    let cutoff = session_date("2025-01-02").unwrap();
    let ms = cutoff.midnight().assume_utc().unix_timestamp() * 1000 + 500;
    for (id, source, stamp, namespace) in [
        ("visible", "2025-01-03", Some(ms), "blue"),
        ("one-ms-late", "2025-01-01", Some(ms + 1), "blue"),
        ("override", "2025-01-03", None, "blue"),
        ("hidden", "", None, "blue"),
        ("unrelated", "", None, "red"),
    ] {
        let mut m = mem(id, "needle shop").with_metadata(MemoryMeta {
            namespace: Some(namespace.into()),
            timestamp_ms: stamp,
            tags: vec!["some".into()],
            ..Default::default()
        });
        m.source = source.into();
        engine.apply(&[Mutation::Put(m)])?;
    }
    let mut context = QueryContext {
        as_of_ms: Some(ms),
        question_date: Some(cutoff),
        filter: memoryh::MemoryFilter {
            namespace: Some("blue".into()),
            tags: vec!["some".into()],
        },
        ..Default::default()
    };
    context.session_dates.insert("override".into(), cutoff);
    context
        .session_dates
        .insert("hidden".into(), cutoff.next_day().unwrap());
    context
        .session_dates
        .insert("one-ms-late".into(), cutoff.previous_day().unwrap());
    let check = |engine: &MemoryEngine| -> Result<()> {
        let p = engine.retrieve_profiled_with_context("needle shop", Some(5), &context)?;
        for hits in [&p.recall_lanes[0].vector, &p.recall_lanes[0].keyword] {
            let mut ids = hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>();
            ids.sort_unstable();
            assert_eq!(ids, ["override", "visible"]);
        }
        Ok(())
    };
    check(&engine)?;
    engine.compact_vectors()?;
    drop(engine);
    let engine = MemoryEngine::open(dir.path(), options, models)?;
    check(&engine)?;
    assert_eq!(
        engine
            .retrieve_profiled_with_context(
                "needle shop",
                Some(5),
                &QueryContext {
                    filter: context.filter,
                    ..Default::default()
                }
            )?
            .recall_lanes[0]
            .vector
            .len(),
        4
    );
    Ok(())
}
