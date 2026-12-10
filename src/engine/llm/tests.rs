use super::*;
use crate::engine::splitter::Splitter;
use crate::{Memory, Record};
use serde_json::json;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::atomic::AtomicUsize;
use std::thread;
use std::time::Instant;

struct Call {
    headers: String,
    payload: Value,
}
type Reply = (u16, &'static str, String);

fn endpoint(replies: Vec<Reply>) -> (String, thread::JoinHandle<Vec<Call>>) {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    let url = format!("http://{}/v1", server.local_addr().unwrap());
    let worker = thread::spawn(move || {
        let mut calls = Vec::new();
        for (status, headers, body) in replies {
            let start = Instant::now();
            let mut socket = loop {
                match server.accept() {
                    Ok((socket, _)) => break socket,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            && start.elapsed() < Duration::from_secs(5) =>
                    {
                        thread::sleep(Duration::from_millis(2))
                    }
                    Err(e) => panic!("expected request: {e}"),
                }
            };
            socket.set_nonblocking(false).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let mut reader = BufReader::new(&socket);
            let headers_in: Vec<_> = reader
                .by_ref()
                .lines()
                .map(|line| line.unwrap())
                .take_while(|line| !line.is_empty())
                .collect();
            assert_eq!(headers_in[0], "POST /v1/chat/completions HTTP/1.1");
            let len = headers_in
                .iter()
                .filter_map(|l| l.split_once(':'))
                .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                .unwrap()
                .1
                .trim()
                .parse()
                .unwrap();
            let mut data = vec![0; len];
            reader.read_exact(&mut data).unwrap();
            calls.push(Call {
                headers: headers_in.join("\n").to_lowercase(),
                payload: serde_json::from_slice(&data).unwrap(),
            });
            write!(socket,"HTTP/1.1 {status} Reply\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
        }
        calls
    });
    (url, worker)
}

fn answer(body: &str) -> Reply {
    (
        200,
        "",
        json!({"choices":[{"finish_reason":"stop","message":{"content":body}}]}).to_string(),
    )
}

fn req(role: LlmRole) -> StructuredRequest<'static> {
    StructuredRequest {
        role,
        instruction: "Extract grounded values.",
        input: "private passage",
        schema: json!({"type":"object","properties":{"answer":{"type":"string"}}}).into(),
        max_tokens: 64,
        timeout: Duration::from_secs(3),
    }
}

#[test]
fn hybrid_routes_isolate_credentials_and_strip_only_leading_thoughts() {
    use LlmRole::*;
    let (local, local_calls) = endpoint(vec![answer(r#"{"answer":"ok"}"#)]);
    let (cloud, cloud_calls) = endpoint(vec![answer("{}"), answer("{}")]);
    let (inventory, inventory_calls) = endpoint(vec![answer(
        r#" <think>reason</think>{"answer":"<think>literal</think>"}"#,
    )]);
    let vars = HashMap::from([
        (
            "MEMORYH_SPLITTER_ADDR",
            local.trim_start_matches("http://").trim_end_matches("/v1"),
        ),
        ("MEMORYH_REASONER_BASE_URL", cloud.as_str()),
        ("MEMORYH_REASONER_MODEL", "openai/o3-mini"),
        ("MEMORYH_REASONER_DIALECT", "cloud_compat"),
        ("MEMORYH_REASONER_API_KEY", "fixture-only"),
        ("MEMORYH_REASONER_HEADERS", r#"{"x-test":"router"}"#),
        ("MEMORYH_REASONER_REASONING_EFFORT", "low"),
        ("MEMORYH_INVENTORY_BASE_URL", inventory.as_str()),
        ("MEMORYH_INVENTORY_MODEL", "qwen3:14b"),
    ]);
    let router = ModelRouter::from_settings(|k| Ok(vars.get(k).map(|v| v.to_string()))).unwrap();
    for role in [Plan, FollowUp, Distill, Inventory] {
        let reply = router.adapter(role).complete(req(role)).unwrap();
        if role == Inventory {
            assert_eq!(reply["answer"], "<think>literal</think>");
        }
    }
    for call in cloud_calls.join().unwrap() {
        assert!(
            call.headers.contains("authorization: bearer fixture-only")
                && call.headers.contains("x-test: router")
        );
        assert_eq!(call.payload["max_completion_tokens"], 64);
        assert_eq!(call.payload["reasoning_effort"], "low");
        for key in [
            "cache_prompt",
            "chat_template_kwargs",
            "temperature",
            "max_tokens",
            "seed",
        ] {
            assert!(call.payload.get(key).is_none());
        }
        assert_eq!(
            call.payload["response_format"]["json_schema"]["schema"]["required"],
            json!(["answer"])
        );
    }
    let local = local_calls.join().unwrap().pop().unwrap();
    assert!(!local.headers.contains("authorization:"));
    assert_eq!(local.payload["model"], "memoryh-qwen3.5-2b");
    assert_eq!(local.payload["cache_prompt"], true);
    let inventory = inventory_calls.join().unwrap().pop().unwrap();
    assert_eq!(inventory.payload["model"], "qwen3:14b");
    assert!(
        !inventory.headers.contains("authorization:")
            && inventory.payload.get("cache_prompt").is_none()
    );
}

#[test]
fn strict_distill_objects_and_json_object_followups_reach_the_grounding_core() {
    let fact = |line| {
        json!({
            "sources":[line], "kind":"preference", "domain":"diet",
            "body":"I like tea.", "topics":["tea"], "time":null
        })
    };
    let unsupported =
        json!({"error":{"message":"response_format json_schema is not supported with this model"}});
    let (url, calls) = endpoint(vec![
        answer(&json!({"memories":[fact(1),fact(9)]}).to_string()),
        (400, "", unsupported.to_string()),
        answer(
            r#"{"status":"need_hop2","anchor":"Invented","keywords":["Invented"],"queries":["Where does Invented live?"]}"#,
        ),
        answer(r#"{"status":"sufficient","keywords":[],"queries":[],"anchor":""}"#),
    ]);
    let cfg = ProviderConfig::new(url, "fixture", Dialect::CloudOpenAiCompat).unwrap();
    let splitter = Splitter::with_router(ModelRouter::new(HttpAdapter::new(cfg).unwrap()));
    let record = Record {
        memory: Memory {
            meta: None,
            id: "tea-v1".into(),
            key: "tea".into(),
            source: "2025-01-01".into(),
            body: "I like tea.".into(),
        },
        revision: 1,
        supersedes: None,
    };
    let rows = [record];
    let results = splitter
        .distill(&[&rows], 1, &AtomicBool::default())
        .unwrap();
    assert_eq!(results[0].len(), 1);
    assert_eq!(
        results[0][0].1.source_ids,
        [("tea".into(), "tea-v1".into())]
    );
    for _ in 0..2 {
        assert!(
            splitter
                .follow_up(
                    "Where does my teacher live?",
                    &[crate::engine::hop::Evidence::new("Mara teaches me.", None)],
                    true
                )
                .unwrap()
                .is_none()
        );
    }
    let calls = calls.join().unwrap();
    let item = &calls[0].payload["response_format"]["json_schema"]["schema"]["properties"]["memories"]
        ["items"];
    assert_eq!(item["type"], "object");
    assert_eq!(item["required"].as_array().unwrap().len(), 6);
    assert_eq!(item["properties"]["kind"]["type"], "string");
    let follow = &calls[1].payload["response_format"]["json_schema"]["schema"];
    assert_eq!(follow["type"], "object");
    assert!(follow.get("oneOf").is_none());
    for call in &calls[2..] {
        assert_eq!(
            call.payload["response_format"],
            json!({"type":"json_object"})
        );
        assert!(
            call.payload["messages"][0]["content"]
                .as_str()
                .unwrap()
                .contains("Example of the wire format")
        );
    }
}

#[test]
fn hosted_plans_omit_ordinary_filters_and_named_atom_rows_decode_as_tuples() {
    let (url, calls) = endpoint(vec![
        answer(
            r#"{"plan":{"intent":"lookup","subquestions":[],"keywords":["desk","wood"],"bridge_needed":false}}"#,
        ),
        answer(
            r#"{"atoms":[{"source":0,"subject":"user","state":"owned","name":"oak desk","topics":["furniture"],"day":""}]}"#,
        ),
    ]);
    let cfg = ProviderConfig::new(url, "fixture", Dialect::CloudOpenAiCompat).unwrap();
    let splitter = Splitter::with_router(ModelRouter::new(HttpAdapter::new(cfg).unwrap()));
    assert!(
        splitter
            .plan("What wood is my desk?", None)
            .unwrap()
            .inventory
            .is_empty()
    );
    let record = Record {
        revision: 1,
        supersedes: None,
        memory: Memory {
            meta: None,
            id: "r".into(),
            key: "D0:0".into(),
            source: String::new(),
            body: "user: I own an oak desk.".into(),
        },
    };
    let atoms = splitter
        .distill_atoms(&[&record], &AtomicBool::default())
        .unwrap();
    assert_eq!(atoms["r"].len(), 1);
    let calls = calls.join().unwrap();
    let branches = &calls[0].payload["response_format"]["json_schema"]["schema"]["properties"]["plan"]
        ["anyOf"];
    assert!(branches[0]["properties"].get("inventory_filters").is_none());
    assert!(
        branches[1]["required"]
            .as_array()
            .unwrap()
            .contains(&json!("inventory_filters"))
    );
    assert!(
        !calls[0].payload["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("For sufficient evidence")
    );
    let row = &calls[1].payload["response_format"]["json_schema"]["schema"]["properties"]["atoms"]
        ["items"];
    assert_eq!(
        row["required"],
        json!(["source", "subject", "state", "name", "topics", "day"])
    );
}

#[test]
fn retry_transient_errors_within_the_original_deadline() {
    let (url, calls) = endpoint(vec![
        (429, "Retry-After: 0\r\n", String::new()),
        answer("{}"),
        (503, "Retry-After: 120\r\n", String::new()),
        (401, "", String::new()),
    ]);
    let adapter =
        HttpAdapter::new(ProviderConfig::new(url, "test", Dialect::CloudOpenAiCompat).unwrap())
            .unwrap();
    adapter.complete(req(LlmRole::Plan)).unwrap();
    assert!(matches!(
        adapter.complete(req(LlmRole::Inventory)),
        Err(CompletionError::Timeout)
    ));
    let err = adapter
        .complete(req(LlmRole::Plan))
        .unwrap_err()
        .to_string();
    assert!(err.contains("401"));
    assert_eq!(calls.join().unwrap().len(), 4);
}

#[test]
fn routing_uses_safe_defaults_and_remote_slots_are_shared_across_clones() {
    assert!(HttpAdapter::local("192.0.2.1:8080".parse().unwrap()).is_err());
    for base in [
        "http://provider.example/v1",
        "https://alice:secret@example.com/v1",
        "https://example.com/v1?key=secret",
    ] {
        assert!(ProviderConfig::new(base, "test", Dialect::CloudOpenAiCompat).is_err());
    }
    let deepseek = ProviderConfig::new(
        "https://api.deepseek.com/v1",
        "fixture",
        Dialect::CloudOpenAiCompat,
    )
    .unwrap();
    assert_eq!(deepseek.output_mode, StructuredOutputMode::JsonObject);
    let router = ModelRouter::new(CallbackAdapter::new(ResourceKind::RemoteApi, |_| {
        Ok(Value::Null)
    }))
    .with_distill_concurrency(3)
    .unwrap();
    let _foreground = router.activity.enter();
    let active = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0);
    let barrier = std::sync::Barrier::new(3);
    let entered = AtomicUsize::new(0);
    let stop = AtomicBool::default();
    thread::scope(|scope| {
        for _ in 0..6 {
            let router = router.clone();
            let (active, peak, entered, barrier, stop) =
                (&active, &peak, &entered, &barrier, &stop);
            scope.spawn(move || {
                router
                    .background(stop, || -> crate::Result<()> {
                        peak.fetch_max(1 + active.fetch_add(1, Ordering::SeqCst), Ordering::SeqCst);
                        if entered.fetch_add(1, Ordering::SeqCst) < 3 {
                            barrier.wait();
                        }
                        active.fetch_sub(1, Ordering::SeqCst);
                        Ok(())
                    })
                    .unwrap()
            });
        }
    });
    assert_eq!(peak.load(Ordering::SeqCst), 3);
    stop.store(true, Ordering::Release);
    assert_eq!(
        router
            .background(&stop, || -> crate::Result<()> { panic!("stopped") })
            .unwrap(),
        None
    );
}

#[test]
fn portable_schema_preserves_field_order_and_decodes_each_window_independently() {
    let spec = SchemaSpec::from(json!({
        "type":"object","required":["status","answer"],"properties":{
            "answer":{"type":"string"},"status":{"type":"string"}
        },"additionalProperties":false
    }));
    assert_eq!(spec.portable(), *spec.native());
    let spec = SchemaSpec::Compact {
        grammar: String::new(),
        fields: &["sentence", "kind"],
        schema: json!({"type":"object","properties":{
            "w0":{"anyOf":[{"const":"full"},{"type":"array","items":{"type":"array","items":[{"type":"integer"},{"enum":["relation"]}]}}]},
            "w1":{"const":"full"}
        }}),
    };
    let portable = spec.portable();
    assert_eq!(
        portable["properties"]["w1"],
        json!({"type":"string","enum":["full"]})
    );
    assert_eq!(
        portable["properties"]["w0"]["anyOf"][1]["items"]["type"],
        "object"
    );
    let decoded = spec.canonicalize(json!({
        "w0":[{"sentence":2,"kind":"relation"},{"kind":"relation"}],"w1":"full"
    }));
    assert_eq!(
        decoded,
        json!({"w0":[[2,"relation"],{"kind":"relation"}],"w1":"full"})
    );
}

#[test]
fn malformed_callback_reply_to_personal_plan_is_a_recoverable_error() {
    let router = ModelRouter::new(CallbackAdapter::new(ResourceKind::RemoteApi, |req| {
        assert_eq!(req.role, LlmRole::Plan);
        Ok(json!("unstructured"))
    }));
    let err = Splitter::with_router(router)
        .plan("How many different libraries have I joined?", None)
        .err()
        .unwrap();
    assert!(err.to_string().contains("expected a JSON object"));
}

#[test]
fn context_rejection_retries_individual_originals_without_grammar_negotiation() {
    let overflow = || {
        (400, "", json!({"error":{"message":"request (2146 tokens) exceeds the available context size (2048 tokens)"}}).to_string())
    };
    let (url, calls) = endpoint(vec![
        overflow(),
        answer(r#"{"facts":[[0,["wool rug"],"confirmed",""]]}"#),
        overflow(),
        answer(r#"{"facts":[[0,["tin cup"],"confirmed",""]]}"#),
    ]);
    let adapter =
        HttpAdapter::new(ProviderConfig::new(url, "local", Dialect::LlamaCpp).unwrap()).unwrap();
    let splitter = Splitter::with_router(ModelRouter::new(adapter));
    use crate::engine::splitter::InventoryChunk;
    let chunks =
        ["I own a wool rug.", "I have a lamp.", "I have a tin cup."].map(|text| InventoryChunk {
            text,
            session: "A".into(),
            day: None,
        });
    let result = splitter
        .extract_group(
            crate::engine::splitter::InventoryQuery {
                question: "What do I own?",
                filters: &[],
            },
            &chunks,
            Instant::now() + Duration::from_secs(5),
            false,
        )
        .unwrap();
    assert_eq!(
        result
            .iter()
            .map(|r| (r.incomplete, r.facts.len()))
            .collect::<Vec<_>>(),
        [(false, 1), (true, 0), (false, 1)]
    );
    let requests = calls.join().unwrap();
    assert!(requests.iter().all(|r| r.payload.get("grammar").is_some()));
    let counts: Vec<_> = requests
        .iter()
        .map(|r| {
            serde_json::from_str::<Value>(r.payload["messages"][1]["content"].as_str().unwrap())
                .unwrap()["passages"]
                .as_array()
                .unwrap()
                .len()
        })
        .collect();
    assert_eq!(counts, [3, 1, 1, 1]);
}
