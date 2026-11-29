#![cfg(feature = "qwen")]

use memoryh::qwen::{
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
        "model":{"type":"WordLevel","vocab":{"[UNK]":0,"no":1,"yes":2,"<|endoftext|>":3,"needle":4},"unk_token":"[UNK]"}});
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
    let long = "needle ".repeat(800);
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
                    if score_endpoint {
                        assert_eq!(path, "/v1/score");
                        assert_eq!(v["text_2"].as_array().unwrap().len(), 2);
                        json!({"data":[{"index":1,"score":1.-p},{"index":0,"score":p}]})
                    } else {
                        assert_eq!(path, "/v1/rerank");
                        assert_eq!(v["documents"].as_array().unwrap().len(), 2);
                        json!({"results":[{"index":1,"relevance_score":1.-p},{"index":0,"relevance_score":p}]})
                    }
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
                    assert_ne!(rows[0].as_array().unwrap().last(), Some(&json!(4)));
                    json!({"choices":[{"index":1,"logprobs":{"top_logprobs":[{"token_id:2":-5.0,"token_id:1":-0.25}]}},
                        {"index":0,"logprobs":{"top_logprobs":[{"yes":-0.25,"no":-5.0}]}}]})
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
    use memoryh::qwen::{
        QwenModels, QwenStore,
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
    let models = QwenModels::load_with_adapters(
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
            let store =
                QwenStore::open(dir.path().join(id), Options::default(), models.clone()).unwrap();
            store
                .apply(&[Mutation::Put(Memory {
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
