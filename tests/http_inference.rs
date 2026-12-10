#![cfg(feature = "engine")]

use memoryh::engine::{
    EmbeddingAdapter, HttpEmbeddingAdapter, HttpRerankAdapter, MEMORY_INSTRUCTION, RerankAdapter,
    RerankDialect,
};
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    path::Path,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};
const TIMEOUT: Duration = Duration::from_secs(4);

/// Serve independent connections concurrently; an absent request fails the test within a deadline.
fn server(
    n: usize,
    reply: impl Fn(&str, &Value) -> Value + Sync + Send + 'static,
) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    listener.set_nonblocking(true).unwrap();
    let task = thread::spawn(move || {
        thread::scope(|scope| {
            let reply = &reply;
            let start = Instant::now();
            for _ in 0..n {
                let mut stream = loop {
                    match listener.accept() {
                        Ok((s, _)) => break s,
                        Err(e)
                            if e.kind() == std::io::ErrorKind::WouldBlock
                                && start.elapsed() < Duration::from_secs(12) =>
                        {
                            thread::sleep(Duration::from_millis(1))
                        }
                        Err(e) => panic!("missing HTTP inference request: {e}"),
                    }
                };
                scope.spawn(move || {
                    stream.set_nonblocking(false).unwrap();
                    stream.set_read_timeout(Some(TIMEOUT)).unwrap();
                    let mut reader = BufReader::new(&stream);
                    let headers: Vec<_> = reader.by_ref().lines().map(Result::unwrap)
                        .take_while(|s| !s.is_empty()).collect();
                    let path = headers[0].split_whitespace().nth(1).unwrap();
                    let length = headers.iter().filter_map(|s| s.split_once(':'))
                        .find(|(name,_)| name.eq_ignore_ascii_case("content-length"))
                        .unwrap().1.trim().parse().unwrap();
                    let mut bytes = vec![0; length];
                    reader.read_exact(&mut bytes).unwrap();
                    let body = reply(path, &serde_json::from_slice(&bytes).unwrap()).to_string();
                    let size = body.len();
                    write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {size}\r\nConnection: close\r\n\r\n{body}").unwrap();
                });
            }
        })
    });
    (base, task)
}
fn tokenizer(dir: &Path) {
    let data = json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
        "pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
        "model":{"type":"WordLevel","vocab":{"[UNK]":0,"no":1,"yes":2,"<|endoftext|>":3,"needle":4,"TailMarker":5},"unk_token":"[UNK]"}});
    std::fs::write(dir.join("tokenizer.json"), data.to_string()).unwrap();
}
fn vector(index: usize) -> Vec<f32> {
    let mut v = vec![0.; 1024];
    v[index % 1024] = 3.;
    v
}
#[test]
fn embedding_batches_restore_indices_and_normalize() {
    let (url, task) = server(2, |path, body| {
        assert_eq!(path, "/v1/embeddings");
        let input = body["input"].as_array().unwrap();
        assert!(input.len() <= 128);
        json!({"data":input.iter().enumerate().rev().map(|(index,text)|json!({"index":index,"embedding":vector(text.as_str().unwrap().parse().unwrap())})).collect::<Vec<_>>()})
    });
    let docs: Vec<_> = (0..131).map(|i| i.to_string()).collect();
    let v = HttpEmbeddingAdapter::new(&url, "Qwen", None)
        .unwrap()
        .embed_queries(&docs, TIMEOUT)
        .unwrap();
    assert_eq!(v.len(), 131);
    assert!(
        v.iter()
            .enumerate()
            .all(|(i, v)| v[i] == 1. && v.len() == 1024)
    );
    task.join().unwrap();
}
#[test]
fn completions_and_probability_endpoints_agree_on_decision_scale() {
    let dir = tempfile::tempdir().unwrap();
    tokenizer(dir.path());
    let long = "needle ".repeat(800) + "TailMarker";
    let pairs = [("question", long.as_str()), ("question", "two")];
    for dialect in [
        RerankDialect::VllmCompletions,
        RerankDialect::Sglang,
        RerankDialect::RerankScore,
    ] {
        let prob = dialect == RerankDialect::RerankScore;
        for score_endpoint in [false, true].into_iter().take(if prob { 2 } else { 1 }) {
            let (base, task) = server(1, move |path, v| {
                if prob {
                    let p = 1. / (1. + (-4.75_f64).exp());
                    let docs = if score_endpoint {
                        assert_eq!(path, "/v1/score");
                        &v["text_2"]
                    } else {
                        assert_eq!(path, "/v1/rerank");
                        &v["documents"]
                    };
                    assert_eq!(docs.as_array().unwrap().len(), 3);
                    assert!(!docs[0].as_str().unwrap().contains("TailMarker"));
                    assert_eq!(docs[1], "two");
                    assert!(docs[2].as_str().unwrap().ends_with("TailMarker"));
                    json!({"results":[{"index":2,"relevance_score":p},{"index":1,"relevance_score":1.-p},{"index":0,"relevance_score":0.5}]})
                } else {
                    assert_eq!(path, "/v1/completions");
                    assert_eq!(v["max_tokens"], 1);
                    assert_eq!(v["temperature"], 0);
                    assert_eq!(v["logprobs"], 2);
                    if dialect == RerankDialect::Sglang {
                        assert_eq!(v["regex"], "(no|yes)");
                        assert_eq!(v["logit_bias"], json!({"1":100,"2":100}));
                    } else {
                        assert_eq!(v["allowed_token_ids"], json!([1, 2]));
                    }
                    let rows = v["prompt"].as_array().unwrap();
                    assert_eq!(rows[0].as_array().unwrap().len(), 512);
                    assert_eq!(rows.len(), 3);
                    assert!(rows.iter().all(|r| r.as_array().unwrap().len() <= 512));
                    assert!(!rows[0].as_array().unwrap().contains(&json!(5)));
                    assert!(rows[2].as_array().unwrap().contains(&json!(5)));
                    assert_ne!(rows[0].as_array().unwrap().last(), Some(&json!(4)));
                    json!({"choices":[{"index":1,"logprobs":{"top_logprobs":[{"token_id:2":-5.0,"token_id:1":-0.25}]}},
                        {"index":0,"logprobs":{"top_logprobs":[{"yes":-1.0,"no":-1.0}]}},
                        {"index":2,"logprobs":{"top_logprobs":[{"yes":-0.25,"no":-5.0}]}}]})
                }
            });
            let url = if score_endpoint {
                format!("{base}/score")
            } else {
                base
            };
            let result = HttpRerankAdapter::new(&url, "Yuanbao", None, dialect, dir.path())
                .unwrap()
                .score(MEMORY_INSTRUCTION, &pairs, TIMEOUT)
                .unwrap();
            assert_eq!(result, [4.75, -4.75]);
            task.join().unwrap();
        }
    }
}
#[test]
fn bad_shapes_indices_or_missing_logits_fail_the_entire_batch() {
    for rows in [
        json!([]),
        json!([{"index":1,"embedding":vector(0)}]),
        json!([{"index":0,"embedding":[1.0]}]),
        json!([{"index":0,"embedding":vec![0.;1024]}]),
        json!([{"index":0,"embedding":vector(0)},{"index":0,"embedding":vector(1)}]),
    ] {
        let (base, task) = server(1, move |_, _| json!({"data":rows}));
        assert!(
            HttpEmbeddingAdapter::new(&base, "Qwen", None)
                .unwrap()
                .embed(&["doc"], TIMEOUT)
                .is_err()
        );
        task.join().unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    tokenizer(dir.path());
    let (base, task) = server(
        1,
        |_, _| json!({"choices":[{"index":0,"logprobs":{"top_logprobs":[{"yes":-0.23}]}}]}),
    );
    assert!(
        HttpRerankAdapter::new(
            &base,
            "Yuanbao",
            None,
            RerankDialect::VllmCompletions,
            dir.path()
        )
        .unwrap()
        .score(MEMORY_INSTRUCTION, &[("q", "d")], TIMEOUT)
        .is_err()
    );
    task.join().unwrap();
}

#[test]
#[ignore = "requires the ScaNN shared library and MEMORYH_DERIVED_VIEWS=0"]
fn two_stores_share_an_http_adapter_with_overlapping_queries() {
    use memoryh::engine::{
        EngineModels, MemoryEngine,
        llm::{CallbackAdapter, ModelRouter, ResourceKind, StructuredRequest},
    };
    use memoryh::{Memory, Mutation, Options};
    use std::sync::{Condvar, Mutex};
    assert_eq!(std::env::var("MEMORYH_DERIVED_VIEWS").as_deref(), Ok("0"));
    let dir = tempfile::tempdir().unwrap();
    tokenizer(dir.path());
    let overlap = (Mutex::new(0), Condvar::new());
    let (base, task) = server(6, move |path, v| {
        if path.ends_with("/embeddings") {
            assert_eq!(v["input"].as_array().unwrap().len(), 1);
            return json!({"data":[{"index":0,"embedding":vector(0)}]});
        }
        assert_eq!(path, "/v1/completions");
        let mut arrivals = overlap.0.lock().unwrap();
        *arrivals += 1;
        overlap.1.notify_all();
        let (arrivals, _) = overlap
            .1
            .wait_timeout_while(arrivals, Duration::from_secs(2), |n| *n < 2)
            .unwrap();
        assert_eq!(*arrivals, 2, "the second store was queued behind the first");
        json!({"choices":[{"index":0,"logprobs":{"top_logprobs":[{"yes":-0.25,"no":-5.0}]}}]})
    });
    let embedding = HttpEmbeddingAdapter::new(&base, "Qwen", None).unwrap();
    let rerank = HttpRerankAdapter::new(
        &base,
        "Yuanbao",
        None,
        RerankDialect::VllmCompletions,
        dir.path(),
    )
    .unwrap();
    let planner = CallbackAdapter::new(ResourceKind::RemoteApi, |_: StructuredRequest<'_>| {
        Ok(
            json!({"intent": "lookup", "keywords": ["needle", "item"], "bridge_needed": false, "subquestions": []}),
        )
    });
    let models = EngineModels::load_with_adapters(
        dir.path(),
        dir.path(),
        Path::new("absent-ort"),
        2,
        None,
        Some(Arc::new(embedding)),
        Some(Arc::new(rerank)),
    )
    .unwrap()
    .with_llm_router(ModelRouter::new(planner));
    let stores: Vec<_> = ["one", "two"]
        .iter()
        .map(|&id| {
            let store = MemoryEngine::open(dir.path().join(id), Options::default(), models.clone())
                .unwrap();
            store
                .apply(&[Mutation::Put(Memory {
                    meta: None,
                    id: id.into(),
                    key: id.into(),
                    body: "user: needle".into(),
                    source: "2025-01-01".into(),
                })])
                .unwrap();
            store
        })
        .collect();
    thread::scope(|s| {
        let tasks: Vec<_> = stores
            .iter()
            .map(|store| s.spawn(|| store.retrieve("which needle?").unwrap()))
            .collect();
        for t in tasks {
            assert_eq!(t.join().unwrap().len(), 1);
        }
    });
    task.join().unwrap();
}

#[test]
#[ignore = "requires the ScaNN shared library and MEMORYH_DERIVED_VIEWS=0"]
fn resource_budgets_and_three_hop_search_use_the_production_retrieval_path() {
    use memoryh::engine::{
        EngineModels, FP16_MARKER, MemoryEngine,
        llm::{CallbackAdapter, LlmRole, ModelRouter, ResourceKind, StructuredRequest},
    };
    use memoryh::{Memory, Mutation, Options, Result};
    use std::sync::Mutex;
    struct Adapter(ResourceKind);
    impl EmbeddingAdapter for Adapter {
        fn resource_kind(&self) -> ResourceKind {
            self.0
        }
        fn marker(&self) -> &'static str {
            FP16_MARKER
        }
        fn embed(&self, texts: &[&str], _: Duration) -> Result<Vec<Vec<f32>>> {
            if texts
                .iter()
                .any(|q| q.contains("offline") || q.contains("no vector"))
            {
                return Err(memoryh::Error::Embedding("encoder offline".into()));
            }
            Ok(texts.iter().map(|_| vector(0)).collect())
        }
    }
    impl RerankAdapter for Adapter {
        fn resource_kind(&self) -> ResourceKind {
            self.0
        }
        fn is_yuanbao(&self) -> bool {
            true
        }
        fn score(&self, _: &str, pairs: &[(&str, &str)], _: Duration) -> Result<Vec<f32>> {
            if pairs
                .iter()
                .any(|(q, _)| q.contains("offline") || q.contains("no rerank"))
            {
                return Err(memoryh::Error::Embedding("reranker offline".into()));
            }
            Ok(pairs
                .iter()
                .map(|&(q, d)| {
                    if q.contains("planner outage") && d.contains("indigo") {
                        return 12.;
                    }
                    if q == "needle shop" && d.contains("needle shop") {
                        return 8.;
                    }
                    let hit = if q.contains("Known clue: Zhou") {
                        d.contains("cousin")
                    } else if q.contains("Known clue: Ming") {
                        d.contains("Suzhou")
                    } else {
                        q == "all positive"
                            || q == "sparse" && d.contains("sparse")
                            || q.contains("gift") && d.contains("gift")
                    };
                    if hit { 2. } else { -2. }
                })
                .collect())
        }
    }
    assert_eq!(std::env::var("MEMORYH_DERIVED_VIEWS").as_deref(), Ok("0"));
    let dir = tempfile::tempdir().unwrap();
    tokenizer(dir.path());
    let shared = Arc::new(Mutex::new(Vec::new()));
    let visited = shared.clone();
    let planner = CallbackAdapter::new(
        ResourceKind::RemoteApi,
        move |req: StructuredRequest<'_>| {
            if req.input.contains("planner outage") {
                thread::sleep(Duration::from_millis(150));
                return Err(memoryh::engine::llm::CompletionError::Timeout);
            }
            if req.input.contains("offline") {
                return Err(memoryh::engine::llm::CompletionError::Timeout);
            }
            if req.role == LlmRole::Plan {
                if req.input == "needle shop" {
                    thread::sleep(Duration::from_millis(100));
                }
                let keywords = if req.input == "needle shop" {
                    ["needle", "shop"]
                } else {
                    ["gift", "shop"]
                };
                return Ok(
                    json!({"intent":"lookup","keywords":keywords,"subquestions":[],"bridge_needed":req.input.contains("gift")}),
                );
            }
            assert_eq!(req.role, LlmRole::FollowUp);
            let payload: Value = serde_json::from_str(req.input).unwrap();
            let lead = payload["evidence"][0]["turns"][0]["text"].as_str().unwrap();
            let anchor = if lead.contains("cousin") {
                "Ming"
            } else {
                "Zhou"
            };
            assert!(lead.contains(anchor));
            visited.lock().unwrap().push(anchor);
            Ok(
                json!({"status":"need_hop2","anchor":anchor,"keywords":[anchor],"queries":[format!("Where is {anchor}?")]}),
            )
        },
    );
    let models = EngineModels::load_with_adapters(
        dir.path(),
        dir.path(),
        Path::new("absent-ort"),
        2,
        None,
        Some(Arc::new(Adapter(ResourceKind::RemoteApi))),
        Some(Arc::new(Adapter(ResourceKind::RemoteApi))),
    )
    .unwrap()
    .with_llm_router(ModelRouter::new(planner));
    let make = |i: usize, body: &str| {
        Mutation::Put(Memory {
            meta: None,
            key: format!("r{i:03}"),
            id: format!("r{i:03}"),
            source: String::new(),
            body: body.to_owned(),
        })
    };
    let path = dir.path().join("budget");
    let remote = MemoryEngine::open(
        &path,
        Options::default(),
        models.clone().with_max_hops(1).unwrap(),
    )
    .unwrap();
    remote
        .apply(
            &(0..80)
                .map(|i| {
                    make(
                        i,
                        match i {
                            0 => "sparse needle shop",
                            1..=3 => "sparse",
                            6 => "indigo",
                            _ => "row",
                        },
                    )
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();
    assert_eq!(
        remote
            .retrieve_profiled("all positive", 20)
            .unwrap()
            .direct_pairs,
        64
    );
    drop(remote);
    let local = models
        .clone()
        .with_rerank_adapter(Adapter(ResourceKind::LocalGpu))
        .unwrap()
        .with_max_hops(1)
        .unwrap();
    let local = MemoryEngine::open(&path, Options::default(), local).unwrap();
    for (q, pairs, calls) in [
        ("all positive", 24, 1),
        ("sparse", 24, 1),
        ("needle shop", 24, 1),
        ("no positives", 64, 2),
    ] {
        let p = local.retrieve_profiled(q, 20).unwrap();
        assert_eq!(
            (p.direct_pairs, p.first_pass_rerank_calls),
            (pairs, calls),
            "{q}"
        );
        if q == "needle shop" {
            assert_eq!(p.lookup_pairs_skipped, 40);
        }
        assert_eq!(p.records.len(), 20);
    }
    let probe = local.retrieve_profiled("needle shop", 3).unwrap();
    assert!(probe.probe_accepted && probe.probe_pairs > 0);
    assert_eq!(probe.direct_pairs, 16);
    assert_eq!(probe.lookup_pairs_skipped, 48);
    assert_eq!(probe.ranked_ids.len(), 80);
    assert_eq!(probe.records[0].memory.id, "r000");
    let degraded = local.retrieve_profiled("planner outage", 3).unwrap();
    assert!(degraded.planner_fallback.is_some());
    assert!(!degraded.recall_lanes[0].vector.is_empty());
    assert!(degraded.probe_pairs > 0 && degraded.direct_pairs > 16);
    assert_eq!(degraded.records[0].memory.id, "r006");
    let no_vector = local
        .retrieve_profiled("planner outage no vector indigo", 3)
        .unwrap();
    assert!(no_vector.recall_lanes[0].vector.is_empty() && no_vector.direct_pairs > 0);
    assert_eq!(no_vector.records[0].memory.id, "r006");
    let no_ranker = local
        .retrieve_profiled("planner outage no rerank", 3)
        .unwrap();
    assert!(!no_ranker.recall_lanes[0].vector.is_empty());
    assert_eq!(no_ranker.direct_pairs, 0);
    let offline = local.retrieve_profiled("offline needle shop", 3).unwrap();
    assert!(offline.planner_fallback.is_some());
    assert_eq!(offline.scored_pairs, 0);
    assert_eq!(offline.records[0].memory.id, "r000");
    assert!(!offline.delivery_blocks.is_empty());
    // Exercise both public engine paths with a host body whose speaker is metadata.
    let scoped_op = |id: &str, host: &str, n: u64| {
        Mutation::Put(
            Memory {
                id: id.into(),
                key: host.into(),
                body: "indigo".into(),
                ..Default::default()
            }
            .with_metadata(memoryh::MemoryMeta {
                session_id: Some("abc".into()),
                turn_index: Some(n),
                role: Some("user".into()),
                namespace: Some("tenant".into()),
                ..Default::default()
            }),
        )
    };
    local
        .apply(&[
            scoped_op("s1", "host-one", 1),
            scoped_op("s2", "host-two", 2),
        ])
        .unwrap();
    let context = memoryh::engine::QueryContext {
        filter: memoryh::MemoryFilter {
            namespace: Some("tenant".into()),
            ..Default::default()
        },
        ..Default::default()
    };
    for q in ["needle shop", "planner outage"] {
        let p = local
            .retrieve_profiled_with_context(q, Some(1), &context)
            .unwrap();
        assert_eq!(p.records[0].memory.body, "indigo");
        assert!(p.records[0].memory.key.starts_with("host-"));
        assert_eq!(p.delivery_blocks.len(), 1);
        let text = &p.delivery_blocks[0].text;
        assert!(
            text.contains("host-one") && text.contains("host-two") && text.contains("user: indigo")
        );
        assert!(!text.contains('\0') && !text.contains("memoryh/"));
        assert!(
            !serde_json::to_string(&p.delivery_blocks)
                .unwrap()
                .contains(r"\u0000")
        );
    }
    let chain = dir.path().join("chain");
    let store = MemoryEngine::open(&chain, Options::default(), models.clone()).unwrap();
    store
        .apply(&[
            make(0, "Zhou gave me the gift."),
            make(1, "Zhou is Ming's cousin."),
            make(2, "Ming runs a shop in Suzhou."),
        ])
        .unwrap();
    let q = "Where is the shop connected to the gift?";
    let p = store.retrieve_profiled(q, 3).unwrap();
    assert_eq!(p.follow_up_hops, 1);
    assert_eq!(*shared.lock().unwrap(), ["Zhou"]);
    drop(store);
    shared.lock().unwrap().clear();
    let store =
        MemoryEngine::open(&chain, Options::default(), models.with_max_hops(3).unwrap()).unwrap();
    let p = store.retrieve_profiled(q, 3).unwrap();
    assert_eq!(*shared.lock().unwrap(), ["Zhou", "Ming"]);
    assert_eq!(p.follow_up_hops, 2);
    assert_eq!(p.ranked_ids, ["r000", "r002", "r001"]);
}
