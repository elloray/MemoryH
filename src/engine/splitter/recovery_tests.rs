use super::*;
use crate::engine::{InventoryOptions, InventorySelection, QueryContext};
use crate::{Memory, Record};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::thread;

fn select_inventory(
    splitter: &Splitter,
    asked: &str,
    context: &QueryContext,
    records: &[Record],
    order: &mut Vec<usize>,
    k: usize,
    options: InventoryOptions,
) -> InventorySelection {
    let window = options.select(order, records, k, |_| true);
    crate::engine::select_inventory(
        splitter,
        InventoryQuery {
            question: asked,
            filters: &[],
        },
        context,
        records,
        order,
        window,
        None,
    )
}

// Exercise the production chat request and JSON decoding on a loopback socket.
fn with_model(reply: impl Fn(&Value) -> Value + Send + Sync, test: impl FnOnce(Splitter)) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let splitter = Splitter::new(listener.local_addr().unwrap()).unwrap();
    listener.set_nonblocking(true).unwrap();
    thread::scope(|scope| {
        let (done, stop) = mpsc::channel::<()>();
        let reply = &reply;
        scope.spawn(move || {
            while stop.try_recv() == Err(mpsc::TryRecvError::Empty) {
                let (mut stream, _) = match listener.accept() {
                    Ok(client) => client,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(1));
                        continue;
                    }
                    Err(e) => panic!("{e}"),
                };
                scope.spawn(move || {
                stream.set_nonblocking(false).unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                let mut input = BufReader::new(&stream);
                let mut len = None;
                for header in input.by_ref().lines() {
                    let header = header.unwrap();
                    if header.is_empty() { break; }
                    if let Some((key, value)) = header.split_once(':')
                        && key.eq_ignore_ascii_case("content-length") {
                        len = Some(value.trim().parse::<usize>().unwrap());
                    }
                }
                let mut body = vec![0; len.expect("JSON request length")];
                input.read_exact(&mut body).unwrap();
                let response = reply(&serde_json::from_slice(&body).unwrap()).to_string();
                if let Err(e) = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}", response.len()) {
                    assert!(matches!(e.kind(), std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset));
                }
                });
            }
        });
        test(splitter);
        drop(done);
    });
}

fn completion(reason: &str, content: &str) -> Value {
    json!({"choices":[{"finish_reason":reason,"message":{"content":content}}]})
}

fn answer(value: Value) -> Value {
    completion("stop", &value.to_string())
}

fn fact(word: &str) -> Value {
    json!({"source":0, "items":[word], "status":"confirmed", "event_day":""})
}

fn record(id: &str, body: String) -> Record {
    Record {
        memory: Memory {
            meta: None,
            id: id.into(),
            key: id.into(),
            body,
            source: String::new(),
        },
        revision: 1,
        supersedes: None,
    }
}

fn input(request: &Value) -> Value {
    serde_json::from_str(request["messages"][1]["content"].as_str().unwrap()).unwrap()
}

#[test]
fn truncation_drops_only_the_affected_chunk_and_scope_is_checked_during_extraction() {
    with_model(
        |request| {
            let instruction = request["messages"][0]["content"].as_str().unwrap();
            if instruction == INSTRUCTION {
                return answer(
                    json!({"intent":"inventory", "subquestions":[], "keywords":["lamp","furniture"]}),
                );
            }
            if instruction == MATCH_INSTRUCTION {
                return answer(json!({"groups":[1,2,3,4]}));
            }
            assert_eq!(instruction, FACT_INSTRUCTION);
            let payload = input(request);
            let text = payload["passages"][0]["text"]
                .as_str()
                .unwrap()
                .trim_end_matches('.')
                .trim_end();
            match text {
                "length" => completion("length", "{}"),
                "json" => completion("stop", r#"{"facts":["#),
                "stool and rack" => answer(json!({"facts":[fact("stool"),fact("rack")]})),
                word => answer(json!({"facts":[fact(word)]})),
            }
        },
        |splitter| {
            let plan = splitter.plan("How many?", None).unwrap();
            assert_eq!(plan.intent, QueryIntent::Inventory);
            assert_eq!(plan.keywords, ["lamp", "furniture"]);
            let body = ["lamp", "length", "json", "stool and rack", "shelf"]
                .into_iter()
                .map(|word| format!("{word:<width$}.", width = CHUNK_BYTES - 1))
                .collect();
            let selected = select_inventory(
                &splitter,
                "How many?",
                &QueryContext::default(),
                &[record("r", body)],
                &mut vec![0],
                20,
                InventoryOptions {
                    window: 20,
                    budget: Duration::from_secs(5),
                },
            );
            assert_eq!(selected.skipped_chunks, 2);
            assert_eq!(
                selected.facts["r"]
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                ["lamp", "rack", "shelf", "stool"]
            );
        },
    );
}

#[test]
fn one_sentence_keeps_distinct_named_items_with_a_shared_noun() {
    let body = "I own a red tent and a two-room tent.";
    with_model(
        |request| {
            assert_eq!(request["messages"][0]["content"], FACT_INSTRUCTION);
            answer(
                json!({"facts":[{"source":0,"items":["red tent","two-room tent","imaginary tent"],"status":"confirmed","event_day":""}]}),
            )
        },
        |splitter| {
            let selected = select_inventory(
                &splitter,
                "Which tents do I own?",
                &QueryContext::default(),
                &[record("r", body.into())],
                &mut vec![0],
                5,
                InventoryOptions {
                    window: 5,
                    budget: Duration::from_secs(5),
                },
            );
            assert_eq!(
                selected.facts["r"]
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                ["red tent", "two-room tent"]
            );
        },
    );
}

#[test]
fn chunk_timeout_keeps_grounded_evidence_and_total_budget_stops_later_requests() {
    for limited in [true, false] {
        with_model(
            |request| {
                if request["messages"][0]["content"] == MATCH_INSTRUCTION {
                    return answer(json!({"groups":[1,2]}));
                }
                let payload = input(request);
                let text = payload["passages"][0]["text"]
                    .as_str()
                    .unwrap()
                    .trim_end_matches('.')
                    .trim_end();
                if text == "slow" {
                    thread::sleep(Duration::from_millis(180));
                }
                answer(json!({"facts":[fact(text)]}))
            },
            |mut splitter| {
                splitter.chunk_timeout = Duration::from_millis(130);
                let body = ["lamp", "slow", "shelf"]
                    .into_iter()
                    .map(|word| format!("{word:<width$}.", width = CHUNK_BYTES - 1))
                    .collect();
                let start = Instant::now();
                let selected = select_inventory(
                    &splitter,
                    "How many?",
                    &QueryContext::default(),
                    &[record("r", body)],
                    &mut vec![0],
                    20,
                    InventoryOptions {
                        window: 20,
                        budget: if limited {
                            Duration::from_millis(110)
                        } else {
                            Duration::from_secs(3)
                        },
                    },
                );
                assert!(start.elapsed() < Duration::from_secs(1));
                assert_eq!(selected.skipped_chunks, 1);
                assert_eq!(selected.budget_exhausted, limited);
                assert!(selected.fallback.is_none());
                assert!(selected.facts["r"].contains("lamp"));
                assert_eq!(selected.facts["r"].contains("shelf"), !limited);
            },
        );
    }
}

#[test]
fn short_sentence_groups_ground_each_mention_against_its_own_source_and_recover_individually() {
    for truncated in [false, true] {
        with_model(
            |request| match request["messages"][0]["content"].as_str().unwrap() {
                SHORT_FACT_INSTRUCTION if truncated => completion("length", ""),
                SHORT_FACT_INSTRUCTION => answer(json!({"facts":[
                    {"source":0,"mention":"lamp","status":"confirmed","event_day":""},
                    {"source":1,"mention":"lamp","status":"confirmed","event_day":""},
                    {"source":1,"mention":"chair","status":"confirmed","event_day":""}
                ]})),
                FACT_INSTRUCTION if truncated => {
                    let payload = input(request);
                    let text = payload["passages"][0]["text"].as_str().unwrap();
                    if text.contains("lamp") {
                        completion("length", "")
                    } else {
                        answer(json!({"facts":[fact("chair")]}))
                    }
                }
                MATCH_INSTRUCTION => answer(json!({"groups":[1,2]})),
                other => panic!("unexpected request {other}"),
            },
            |mut splitter| {
                splitter.chunk_timeout = Duration::from_millis(300);
                let records = [
                    record("a", "I have a lamp.".into()),
                    record("b", "I have a chair.".into()),
                ];
                let selected = select_inventory(
                    &splitter,
                    "What do I own?",
                    &QueryContext::default(),
                    &records,
                    &mut vec![0, 1],
                    2,
                    InventoryOptions {
                        window: 2,
                        budget: Duration::from_secs(3),
                    },
                );
                assert_eq!(selected.skipped_chunks, usize::from(truncated));
                assert_eq!(selected.facts["a"].contains("lamp"), !truncated);
                assert_eq!(
                    selected.facts["b"]
                        .iter()
                        .map(String::as_str)
                        .collect::<Vec<_>>(),
                    ["chair"]
                );
            },
        );
    }
}

#[test]
fn slow_or_budget_limited_groups_skip_four_originals_without_fanning_out() {
    for timeout in [false, true] {
        let groups = std::sync::atomic::AtomicUsize::new(0);
        with_model(
            |request| {
                if request["messages"][0]["content"] == SHORT_FACT_INSTRUCTION {
                    groups.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if timeout {
                        thread::sleep(Duration::from_millis(350));
                    }
                    return completion("length", "");
                }
                let payload = input(request);
                assert_eq!(payload["passages"][0]["text"], "I own a radio.");
                answer(json!({"facts":[fact("radio")]}))
            },
            |mut splitter| {
                splitter.chunk_timeout = if timeout {
                    Duration::from_millis(150)
                } else {
                    Duration::from_secs(8)
                };
                let records = ["rug", "cup", "pen", "chair", "radio"]
                    .map(|name| record(name, format!("I own a {name}.")));
                let selected = select_inventory(
                    &splitter,
                    "What do I own?",
                    &QueryContext::default(),
                    &records,
                    &mut vec![0, 1, 2, 3, 4],
                    5,
                    InventoryOptions {
                        window: 5,
                        budget: Duration::from_secs(5),
                    },
                );
                assert_eq!(selected.skipped_chunks, 4);
                assert!(selected.facts["radio"].contains("radio"));
                assert!(!selected.budget_exhausted);
            },
        );
        assert_eq!(groups.into_inner(), 1);
    }
}

#[test]
fn failed_extraction_preserves_order_and_failed_clustering_keeps_grounded_items() {
    for (failing_stage, all_truncated) in [
        (FACT_INSTRUCTION, false),
        (MATCH_INSTRUCTION, false),
        (FACT_INSTRUCTION, true),
    ] {
        with_model(
            |request| {
                let instruction = request["messages"][0]["content"].as_str().unwrap();
                if instruction == failing_stage {
                    return if all_truncated || instruction == MATCH_INSTRUCTION {
                        completion("length", "")
                    } else {
                        answer(json!({"facts":"malformed output"}))
                    };
                }
                assert_eq!(instruction, FACT_INSTRUCTION);
                let payload = input(request);
                let text = payload["passages"][0]["text"].as_str().unwrap();
                answer(json!({"facts":[fact(text)]}))
            },
            |splitter| {
                let records = ["oak table", "pine table", "dining table"]
                    .map(|name| record(name, name.into()));
                let mut order = vec![2, 0, 1];
                let diagnostics = select_inventory(
                    &splitter,
                    "How many?",
                    &QueryContext::default(),
                    &records,
                    &mut order,
                    3,
                    InventoryOptions {
                        window: 3,
                        budget: Duration::from_secs(5),
                    },
                );
                assert_eq!(order, [2, 0, 1]);
                if failing_stage == MATCH_INSTRUCTION {
                    assert_eq!(diagnostics.facts.len(), 3);
                    assert!(diagnostics.fallback.is_none());
                } else {
                    assert!(diagnostics.facts.is_empty());
                    assert!(diagnostics.fallback.is_some());
                }
                assert_eq!(
                    diagnostics.skipped_chunks,
                    if failing_stage == FACT_INSTRUCTION {
                        3
                    } else {
                        0
                    }
                );
            },
        );
    }
}

#[test]
fn long_assistant_lists_yield_to_user_turns_and_only_consume_one_chunk() {
    let seen = std::sync::Mutex::new(Vec::new());
    with_model(
        |request| {
            assert_eq!(request["messages"][0]["content"], FACT_INSTRUCTION);
            seen.lock().unwrap().push(
                input(request)["passages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|s| s["text"].as_str().unwrap())
                    .collect::<Vec<_>>()
                    .join(" "),
            );
            answer(json!({"facts":[]}))
        },
        |splitter| {
            let list = "assistant: Suggestions\n".to_owned()
                + &(1..100)
                    .map(|i| format!("{i}. A long recommendation about item number {i}.\n"))
                    .collect::<String>();
            let mut records = vec![record("list", list)];
            records
                .extend((0..4).map(|i| record(&format!("u{i}"), format!("user: observation {i}"))));
            let mut order: Vec<_> = (0..records.len()).collect();
            let selected = select_inventory(
                &splitter,
                "What do I own?",
                &QueryContext::default(),
                &records,
                &mut order,
                5,
                InventoryOptions {
                    window: 5,
                    budget: Duration::from_secs(3),
                },
            );
            assert!(selected.fallback.is_none());
        },
    );
    let requests = seen.into_inner().unwrap();
    assert!(requests.len() >= 2);
    assert_eq!(requests[0].matches("user:").count(), 4);
    assert!(requests[1].starts_with("assistant:"));
    assert!(requests[1..].iter().map(String::len).sum::<usize>() <= CHUNK_BYTES);
}

#[test]
fn inventory_extraction_obeys_the_configured_pool_size() {
    use std::sync::{Condvar, Mutex};
    let slots = (Mutex::new((0usize, 0usize)), Condvar::new());
    with_model(
        |_| {
            let (state, wake) = &slots;
            let mut counts = state.lock().unwrap();
            counts.0 += 1;
            counts.1 = counts.1.max(counts.0);
            wake.notify_all();
            let (mut counts, _) = wake
                .wait_timeout_while(counts, Duration::from_secs(1), |n| n.1 < 2)
                .unwrap();
            counts.0 -= 1;
            answer(json!({"facts":[]}))
        },
        |mut splitter| {
            splitter.router = splitter.router.with_inventory_concurrency(2).unwrap();
            let records: Vec<_> = (0..16)
                .map(|i| record(&format!("D1:{i}"), format!("user: I observed otter {i}.")))
                .collect();
            let mut order: Vec<_> = (0..records.len()).collect();
            let found = select_inventory(
                &splitter,
                "Which otters?",
                &QueryContext::default(),
                &records,
                &mut order,
                16,
                InventoryOptions {
                    window: 16,
                    budget: Duration::from_secs(4),
                },
            );
            assert!(found.fallback.is_none());
        },
    );
    assert_eq!(slots.0.into_inner().unwrap(), (0, 2));
}

#[test]
fn explicit_inventory_k_covers_more_than_five_verified_originals() {
    with_model(
        |request| {
            if request["messages"][0]["content"] == MATCH_INSTRUCTION {
                return answer(json!({"groups":[1,2,3,4,5,6,7]}));
            }
            assert_eq!(request["messages"][0]["content"], FACT_INSTRUCTION);
            let payload = input(request);
            let facts = payload["passages"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let mut item = fact(p["text"].as_str().unwrap());
                    item["source"] = json!(i);
                    item
                })
                .collect::<Vec<_>>();
            answer(json!({"facts":facts}))
        },
        |splitter| {
            let records: Vec<_> = [
                "shelf", "rug", "lamp", "chair", "bench", "shelf", "stool", "desk",
            ]
            .iter()
            .enumerate()
            .map(|(i, word)| record(&i.to_string(), word.to_string()))
            .collect();
            let mut order: Vec<_> = (0..records.len()).collect();
            let diagnostics = select_inventory(
                &splitter,
                "What furniture?",
                &QueryContext::default(),
                &records,
                &mut order,
                20,
                InventoryOptions {
                    window: 20,
                    budget: Duration::from_secs(5),
                },
            );
            assert!(diagnostics.fallback.is_none());
            assert_eq!(order, [0, 1, 2, 3, 4, 6, 7, 5]);
        },
    );
}

#[test]
#[ignore = "requires the local Qwen3.5-2B llama-server at MEMORYH_SPLITTER_ADDR"]
fn local_model_extracts_grounded_inventory_evidence_with_new_limits() {
    let splitter = Splitter::from_env().unwrap();
    let query = "How many different pieces of furniture have I already bought?";
    let text = "I bought an oak dining table and a reading chair yesterday.";
    let result = splitter
        .extract_chunk(
            InventoryQuery {
                question: query,
                filters: &[],
            },
            text,
            "",
            None,
            Instant::now() + Duration::from_secs(30),
        )
        .facts;
    for item in ["table", "chair"] {
        assert!(
            result
                .iter()
                .any(|fact| text.contains(&fact.quote) && fact.label.contains(item))
        );
    }
    assert!(result.len() >= 2);

    let pending = splitter
        .extract_chunk(
            InventoryQuery {
                question: "Which clothes do I still need to collect?",
                filters: &[],
            },
            "I still need to collect my linen shirt. I already collected my jeans yesterday.",
            "",
            None,
            Instant::now() + Duration::from_secs(30),
        )
        .facts;
    assert!(pending.iter().any(|fact| fact.label.contains("shirt")));
    assert!(!pending.iter().any(|fact| fact.label.contains("jeans")));
}

#[test]
fn distillation_retains_valid_siblings_and_retries_truncated_windows_with_one_entry() {
    with_model(
        |request| {
            assert_eq!(request["max_tokens"], 640);
            let grammar = request["grammar"].as_str().unwrap();
            assert!(grammar.contains("id0 ::= \"1\""));
            if grammar.contains("(\",\" entry){0,3}") {
                return completion("length", "");
            }
            assert!(grammar.contains("entry?"));
            answer(json!({"memories":[[[1],"preference","diet","Drinks tea.",["tea"],null]]}))
        },
        |s| {
            assert_eq!(
                s.distill(
                    &[&[record("t1", "I drink tea.".into())]],
                    1,
                    &std::sync::atomic::AtomicBool::new(false)
                )
                .unwrap()[0]
                    .len(),
                1
            );
        },
    );
    with_model(
        |_| {
            let good = json!([[1], "preference", "diet", "Drinks tea.", ["tea"], null]);
            let mut invalid = good.clone();
            invalid[5] = json!("2025-02-30");
            let other = json!([[2], "preference", "diet", "Avoids soda.", ["soda"], null]);
            let cross = json!([
                [1, 2],
                "preference",
                "diet",
                "Invented cross-session link.",
                [],
                []
            ]);
            answer(json!({"memories":[invalid,good,cross,other]}))
        },
        |s| {
            let entries = s
                .distill(
                    &[
                        &[record("t1", "I drink tea.".into())],
                        &[record("t2", "I avoid soda.".into())],
                    ],
                    1,
                    &std::sync::atomic::AtomicBool::new(false),
                )
                .unwrap();
            assert_eq!(entries.iter().map(Vec::len).collect::<Vec<_>>(), [1, 1]);
            assert_eq!(entries[0][0].1.domain, crate::engine::FacetDomain::Diet);
            assert_eq!(entries[1][0].0, "Avoids soda.");
        },
    );
}

#[test]
fn packed_domain_conflict_is_resolved_from_its_own_conversation() {
    with_model(
        |request| {
            let blocks: Value =
                serde_json::from_str(request["messages"][1]["content"].as_str().unwrap()).unwrap();
            if blocks.as_array().unwrap().len() == 2 {
                answer(
                    json!({"memories":[[[1],"episodic","work","Drinks coffee.",["coffee"],null],
                [[2],"episodic","travel","Visited Rome.",["Rome"],null]]}),
                )
            } else {
                assert!(
                    blocks.to_string().contains("coffee") && !blocks.to_string().contains("Rome")
                );
                answer(
                    json!({"memories":[[[1],"preference","diet","Drinks coffee.",["coffee"],null]]}),
                )
            }
        },
        |splitter| {
            let groups = splitter
                .distill(
                    &[
                        &[record("d", "I drink coffee.".into())],
                        &[record("r", "I visited Rome.".into())],
                    ],
                    1,
                    &std::sync::atomic::AtomicBool::new(false),
                )
                .unwrap();
            assert_eq!(groups[0][0].1.domain, crate::engine::FacetDomain::Diet);
            assert_eq!(groups[1][0].1.domain, crate::engine::FacetDomain::Travel);
        },
    );
}

#[test]
fn packed_multi_turn_windows_keep_independent_empty_answers_and_citations() {
    let requests = std::sync::atomic::AtomicUsize::new(0);
    with_model(
        |request| {
            requests.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let input = request["messages"][1]["content"].as_str().unwrap();
            assert!(input.contains("1 Hello.\n2 Hi!\nw1") && input.contains("3 I avoid soda."));
            let grammar = request["grammar"].as_str().unwrap();
            assert!(grammar.contains("block0") && grammar.contains("block1"));
            answer(json!({"w0":[], "w1":[
                [1,"relation","social",[],null],
                [3,"preference","diet",["soda"],null]
            ]}))
        },
        |splitter| {
            let results = splitter
                .distill(
                    &[
                        &[record("a", "Hello.".into()), record("b", "Hi!".into())],
                        &[record("c", "I avoid soda.".into())],
                    ],
                    1,
                    &std::sync::atomic::AtomicBool::new(false),
                )
                .unwrap();
            assert!(results[0].is_empty());
            assert_eq!(results[1].len(), 1);
            assert_eq!(results[1][0].0, "I avoid soda.");
        },
    );
    assert_eq!(requests.into_inner(), 1);
}

#[test]
fn dated_or_context_dependent_selection_is_reconstructed_from_its_own_source_turns() {
    let requests = std::sync::atomic::AtomicUsize::new(0);
    with_model(
        |request| {
            requests.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let raw = request["messages"][1]["content"].as_str().unwrap();
            assert!(raw.contains("tea") && raw.contains("Eve") && raw.contains("March"));
            answer(json!({"w0":[[2,"episodic","work",["job"],"2024-03"]],
                "w1":[[3,"preference","diet",["tea"],null]]}))
        },
        |splitter| {
            let a = [
                record("a", "Eve is my sister.".into()),
                record("b", "She started the job in March 2024.".into()),
            ];
            let b = [record("c", "I prefer tea.".into())];
            let groups = splitter
                .distill(&[&a, &b], 9, &std::sync::atomic::AtomicBool::new(false))
                .unwrap();
            assert_eq!(groups[0][0].1.source_ids.len(), 2);
            assert_eq!(groups[0][0].1.event_date.as_deref(), Some("2024-03"));
            assert_eq!(groups[1][0].0, "I prefer tea.");
        },
    );
    assert_eq!(requests.into_inner(), 1);
}

#[test]
fn a_literal_date_does_not_mask_a_relative_date_in_the_same_statement() {
    for text in [
        "I left yesterday after booking on 2025-05-01.",
        "我在2025-05-01预约，今天出发。",
    ] {
        assert!(needs_full_window(&[record("a", text.into())]));
    }
    assert!(!needs_full_window(&[record(
        "a",
        "I am avoiding sugar until 2025-05-03.".into()
    )]));
}

#[test]
fn packed_quotations_keep_a_grounded_time_limit_without_a_second_call() {
    let calls = std::sync::atomic::AtomicUsize::new(0);
    with_model(
        |request| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let grammar = request["grammar"].as_str().unwrap();
            let plain = grammar
                .lines()
                .find(|s| s.starts_with("plain0 ::="))
                .unwrap();
            let timed = grammar
                .lines()
                .find(|s| s.starts_with("timed0 ::="))
                .unwrap();
            assert!(plain.contains("observed") && !plain.contains("foresight"));
            assert!(timed.contains("kind") && timed.contains("interval"));
            answer(
                json!({"w0":[[1,"foresight","diet",["sugar"],["","2025-05-01","2025-05-03","until 2025-05-03"]]]}),
            )
        },
        |splitter| {
            let group = [
                record("a", "user: I am avoiding sugar until 2025-05-03.".into()),
                record("b", "user: I like tea.".into()),
            ];
            let results = splitter
                .distill(&[&group], 1, &std::sync::atomic::AtomicBool::new(false))
                .unwrap();
            assert_eq!(results[0][0].0, "I am avoiding sugar until 2025-05-03.");
            assert_eq!(
                results[0][0].1.valid_window,
                Some(("2025-05-01".into(), "2025-05-03".into()))
            );
        },
    );
    assert_eq!(calls.into_inner(), 1);
}

#[test]
fn short_answer_and_question_take_one_grounded_request() {
    let calls = std::sync::atomic::AtomicUsize::new(0);
    with_model(
        |request| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let raw = request["messages"][1]["content"].as_str().unwrap();
            assert!(raw.contains("Oslo") && raw.contains("Yes"));
            answer(json!({"w0":[[1,"episodic","travel",["Oslo"],null]]}))
        },
        |splitter| {
            let rows = [
                record("q", "assistant: Did you visit Oslo?".into()),
                record("a", "user: Yes.".into()),
            ];
            let atoms = splitter
                .distill(&[&rows], 1, &std::sync::atomic::AtomicBool::new(false))
                .unwrap();
            assert_eq!(atoms[0][0].1.source_ids.len(), 2);
            assert_eq!(atoms[0][0].0, "Did you visit Oslo? Yes.");
        },
    );
    assert_eq!(calls.into_inner(), 1);
}

#[test]
fn compact_identity_batch_resolves_many_mentions_without_crossing_dates() {
    let calls = std::sync::atomic::AtomicUsize::new(0);
    with_model(
        |req| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let data = input(req);
            assert_eq!(data["buckets"][0].as_array().unwrap().len(), 2);
            answer(json!({"groups":[1,1]}))
        },
        |splitter| {
            let mut pending: Vec<_> = (0..8)
                .map(|i| {
                    (
                        i,
                        InventoryFact::new(
                            "My camera",
                            &format!("I mentioned my camera in note {i}"),
                            "D",
                            Date::from_calendar_date(2025, time::Month::May, 1).ok(),
                        ),
                    )
                })
                .collect();
            pending.push((
                8,
                InventoryFact::new(
                    "My camera",
                    "My camera again",
                    "D",
                    Date::from_calendar_date(2025, time::Month::May, 2).ok(),
                ),
            ));
            pending.push((
                9,
                InventoryFact::new(
                    "the rangefinder",
                    "I use a rangefinder.",
                    "F",
                    Date::from_calendar_date(2025, time::Month::May, 1).ok(),
                ),
            ));
            let ids = splitter.identify_cluster(
                "Which cameras?",
                &pending,
                Instant::now() + Duration::from_secs(3),
            );
            assert_eq!(ids[9], ids[0]);
            assert!(ids[..8].iter().all(|s| s == &ids[0]));
            assert_ne!(ids[0], ids[8]);
        },
    );
    assert_eq!(calls.into_inner(), 1);
}

#[test]
fn misattributed_inventory_mentions_are_rechecked_against_individual_originals() {
    let calls = std::sync::atomic::AtomicUsize::new(0);
    with_model(
        |request| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let payload = input(request);
            let passages = payload["passages"].as_array().unwrap();
            let name =
                if passages.len() == 1 && passages[0]["text"].as_str().unwrap().contains("bench") {
                    "bench"
                } else {
                    "desk"
                };
            answer(json!({"facts":[[0,[name],"confirmed",""]]}))
        },
        |splitter| {
            let chunks = ["I bought a bench.", "I bought a desk."].map(|text| InventoryChunk {
                text,
                session: "A".to_owned(),
                day: None,
            });
            let groups = splitter
                .extract_group(
                    InventoryQuery {
                        question: "What furniture did I buy?",
                        filters: &[],
                    },
                    &chunks,
                    Instant::now() + Duration::from_secs(30),
                    true,
                )
                .unwrap();
            let names: Vec<_> = groups
                .iter()
                .map(|group| {
                    assert!(!group.incomplete);
                    group.facts[0].label.as_str()
                })
                .collect();
            assert_eq!(names, ["bench", "desk"]);
        },
    );
    assert_eq!(calls.into_inner(), 3);
}

#[test]
fn assistant_prefilter_keeps_named_people_and_modal_tasks_in_the_packed_sources() {
    let rows = [
        record("one", "assistant: Use a tripod. Asha won the relay.".into()),
        record("two", "助手：您还需办理签证。".into()),
        record(
            "three",
            "assistant: You might still need to collect the pass.".into(),
        ),
    ];
    with_model(
        |r| {
            let system = r["messages"][0]["content"].as_str().unwrap();
            if system.starts_with("These are sentences") {
                let rows = input(r);
                assert_eq!(rows.as_array().unwrap().len(), 3);
                assert_eq!(rows[0][1], "Asha won the relay.");
                return answer(json!({"sources":[0,1,2]}));
            }
            answer(
                json!({"atoms":[[0,"Asha","completed","won the relay",["race"],""],
            [1,"user","pending","办理签证",["visa"],""],
            [2,"user","pending","collect the pass",["pass"],""]]}),
            )
        },
        |splitter| {
            let found = splitter
                .distill_atoms(&rows.iter().collect::<Vec<_>>(), &Default::default())
                .unwrap();
            for r in &rows {
                assert_eq!(found[&r.memory.id].len(), 1);
            }
        },
    );
}

#[test]
fn repeated_or_ungrounded_items_do_not_trigger_a_second_extraction() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let calls = AtomicUsize::new(0);
    with_model(
        |_| {
            calls.fetch_add(1, Ordering::Relaxed);
            let row = |i, name| json!([i, "user", "owned", name, ["object"], ""]);
            answer(json!({"atoms":[
                row(0, "bench"), row(0, "bench"), row(0, "bench"),
                row(1, "piano"), row(1, "bench"), row(1, "chair")
            ]}))
        },
        |splitter| {
            let a = record("A:0", "user: I own a bench.".into());
            let b = record("B:0", "user: I own a piano.".into());
            let found = splitter
                .distill_atoms(&[&a, &b], &Default::default())
                .unwrap();
            assert_eq!(found["A:0"].len(), 1);
            assert_eq!(found["B:0"].len(), 1);
        },
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

#[test]
fn a_full_source_run_revisits_only_that_sentence_and_keeps_the_other_window() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let calls = AtomicUsize::new(0);
    with_model(
        |r| {
            let input = r["messages"][1]["content"].as_str().unwrap();
            let row = |i, name| json!([i, "user", "owned", name, ["object"], ""]);
            let rows = match calls.fetch_add(1, Ordering::Relaxed) {
                0 => {
                    assert!(
                        r["grammar"]
                            .as_str()
                            .unwrap()
                            .contains(r#"rows0 ::= atom0 ("," atom0){0,2}"#)
                    );
                    vec![
                        row(0, "bench"),
                        row(0, "desk"),
                        row(0, "chair"),
                        row(1, "piano"),
                    ]
                }
                1 => {
                    assert!(
                        input.contains("Already recorded:")
                            && input.contains("chair")
                            && !input.contains("piano")
                    );
                    vec![row(0, "stool")]
                }
                _ => panic!("unexpected extra request"),
            };
            answer(json!({"atoms":rows}))
        },
        |splitter| {
            let a = record("A:0", "user: I own a bench, desk, chair and stool.".into());
            let b = record("B:0", "user: I own a piano.".into());
            let found = splitter
                .distill_atoms(&[&a, &b], &Default::default())
                .unwrap();
            assert_eq!(found["A:0"].len(), 4);
            assert_eq!(found["B:0"].len(), 1);
        },
    );
    assert_eq!(calls.into_inner(), 2);
}

#[test]
fn truncated_single_sentence_atom_generation_retries_with_one_row() {
    with_model(
        |r| {
            let root = r["grammar"].as_str().unwrap().lines().next().unwrap();
            if root.contains(r#"("," atom)*"#) {
                return completion("length", "");
            }
            assert!(root.contains("(atom)?"));
            answer(
                json!({"atoms":[{"source":0,"subject":"user","state":"owned","name":"desk","topics":["furniture"],"day":""}]}),
            )
        },
        |splitter| {
            let r = record("turn", "user: I own a desk.".into());
            let atoms = splitter.distill_atoms(&[&r], &Default::default()).unwrap();
            assert_eq!(atoms["turn"].len(), 1);
        },
    );
}

#[test]
fn caught_up_inventory_checks_quotes_and_extracts_only_the_new_revision() {
    use crate::engine::distilled::Snapshot;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let calls = AtomicUsize::new(0);
    let existing = record("camera", "I own a Canon camera M6 and a red chair.".into());
    let empty = record("empty", "No acquisitions.".into());
    let mut new = record("new", "I own a Leica camera.".into());
    new.revision = 2;
    let records = [existing, empty, new];
    let selector = serde_json::from_value::<Vec<atoms::Filter>>(json!([{
        "subject":"user","topics":["camera"],"states":["owned"],"from":"","until":""
    }]))
    .unwrap();
    with_model(
        |r| {
            if r["messages"][0]["content"]
                .as_str()
                .unwrap()
                .starts_with("Extract inventory facts.")
            {
                let atom =
                    |source, name, topic| json!([source, "user", "owned", name, [topic], ""]);
                return answer(json!({"atoms":[
                    atom(0,"Canon camera M6","photography"),atom(0,"red chair","furniture"),
                    atom(1,"Canon camera M6","camera"),atom(0,"Leica camera","camera")
                ]}));
            }
            calls.fetch_add(1, Ordering::Relaxed);
            assert_eq!(r["messages"][0]["content"], FILTERED_FACT_INSTRUCTION);
            let p = input(r);
            assert_eq!(p["passages"].as_array().unwrap().len(), 1);
            assert_eq!(p["passages"][0]["text"], "I own a Leica camera.");
            assert_eq!(p["filters"][0]["states"], json!(["owned"]));
            answer(json!({"facts":[[0,["Leica camera"],"owned","",0]]}))
        },
        |splitter| {
            let mut side = Snapshot::default();
            side.through_revision = 1;
            let atoms = splitter
                .distill_atoms(&[&records[0], &records[1]], &AtomicBool::default())
                .unwrap();
            assert_eq!(atoms.len(), 1);
            assert_eq!(atoms["camera"].len(), 2);
            let temp = tempfile::tempdir().unwrap();
            let mut store = crate::Store::open(temp.path(), Default::default()).unwrap();
            let mut page = records[0].memory.clone();
            page.source = serde_json::to_string(&atoms).unwrap();
            let page_id = page.id.clone();
            store.apply(&[crate::Mutation::Put(page)]).unwrap();
            side.atoms
                .register(store.pin_record(&page_id).unwrap(), atoms.into_keys());
            for len in [2, 3] {
                let mut order: Vec<_> = (0..len).rev().collect();
                let window = InventoryOptions {
                    window: 40,
                    budget: Duration::from_secs(2),
                }
                .select(&order, &records[..len], 5, |_| true);
                let result = crate::engine::select_inventory(
                    &splitter,
                    InventoryQuery {
                        question: "Which cameras do I own?",
                        filters: &selector,
                    },
                    &QueryContext::default(),
                    &records[..len],
                    &mut order,
                    window,
                    Some(crate::engine::CachedInventory {
                        side: &side,
                        yuanbao_scores: Some(&[2., -2., -2.]),
                    }),
                );
                assert_eq!(result.cached_records, 2);
                assert_eq!(result.online_records, len - 2);
                assert_eq!(
                    result.facts["camera"].iter().collect::<Vec<_>>(),
                    ["Canon camera M6"]
                );
                assert!(result.facts["empty"].is_empty());
                if len == 3 {
                    assert_eq!(
                        result.facts["new"].iter().collect::<Vec<_>>(),
                        ["Leica camera"]
                    );
                }
                assert_eq!(calls.load(Ordering::Relaxed), len - 2);
            }
        },
    );
}

#[test]
fn online_inventory_checks_state_and_grounded_day_against_the_same_filter() {
    let filters = atoms::filters(
        "March purchases or April repairs",
        &json!([
            {"subject":"user","topics":["furniture"],"states":["purchased"],"time_quote":"March",
             "from":"2024-03-01","until":"2024-03-31"},
            {"subject":"user","topics":["furniture"],"states":["completed"],"time_quote":"April",
             "from":"2024-04-01","until":"2024-04-30"}
        ]),
    );
    let rows = [
        "I own a couch.",
        "I bought a desk on 2024-03-01.",
        "I bought a bed on 2024-04-01.",
        "I fixed a lamp on 2024-04-30.",
        "I bought a chair.",
    ];
    with_model(
        |request| {
            let payload = input(request);
            assert_eq!(payload["filters"].as_array().unwrap().len(), 2);
            answer(
                json!({"facts":[[0,["couch"],"owned","",0],[1,["desk"],"purchased","2024-03-01",0],
            [2,["bed"],"purchased","2024-04-01",0],[2,["bed"],"purchased","2024-04-01",1],
            [3,["lamp"],"completed","2024-04-30",1],[4,["chair"],"purchased","",0]]}),
            )
        },
        |splitter| {
            let chunks = rows.map(|text| InventoryChunk {
                text,
                session: "s".into(),
                day: None,
            });
            let result = splitter
                .extract_group(
                    InventoryQuery {
                        question: "March purchases or April repairs",
                        filters: &filters,
                    },
                    &chunks,
                    Instant::now() + Duration::from_secs(3),
                    false,
                )
                .unwrap();
            let names: Vec<_> = result
                .iter()
                .flat_map(|chunk| &chunk.facts)
                .map(|f| f.label.as_str())
                .collect();
            assert_eq!(names, ["desk", "lamp", "chair"]);
            assert!(result[1].facts[0].event_day.is_none());
            assert_eq!(result[3].facts[0].event_day, session_date("2024-04-30"));
        },
    );
}

#[test]
fn dated_premise_grounds_each_items_date_in_its_own_sentence() {
    let filters = atoms::filters(
        "April",
        &json!([{"subject":"user","topics":["craft"],"states":["completed"],
        "time_quote":"April","from":"2024-04-01","until":"2024-04-30"}]),
    );
    let text = "user: I made a bowl on 2024-03-31. I displayed the vase beside the bowl. I made a vase on 2024-04-01.";
    with_model(
        |request| {
            let payload = input(request);
            assert_eq!(payload["passages"].as_array().unwrap().len(), 1);
            assert_eq!(payload["passages"][0]["text"], text);
            answer(json!({"facts":[[0,["bowl"],"completed","2024-03-31",0],
                               [0,["vase"],"completed","2024-04-01",0]]}))
        },
        |splitter| {
            let result = splitter.extract_chunk(
                InventoryQuery {
                    question: "April",
                    filters: &filters,
                },
                text,
                "A",
                None,
                Instant::now() + Duration::from_secs(3),
            );
            assert_eq!(result.facts.len(), 1);
            assert_eq!(result.facts[0].label, "vase");
            assert_eq!(result.facts[0].event_day, session_date("2024-04-01"));
            assert!(!result.facts[0].quote.contains("bowl"));
        },
    );
}

#[test]
fn weak_user_representatives_enter_before_repeat_turns_and_assistants() {
    let records: Vec<_> = (0..24)
        .map(|i| {
            let (key, role) = match i {
                0 => ("A:20".into(), "user"),
                1 => ("B:0".into(), "assistant"),
                2 => ("B:2".into(), "user"),
                3 => ("B:4".into(), "user"),
                6 => ("A:0".into(), "user"),
                4..=18 => (format!("A:{i}"), "user"),
                19 => ("C:1".into(), "assistant"),
                20 => ("C:2".into(), "user"),
                _ => (format!("other-{i}"), "user"),
            };
            record(&key, format!("{role}: row"))
        })
        .collect();
    let window = InventoryOptions {
        window: 22,
        budget: Duration::from_secs(2),
    }
    .select(&(0..records.len()).collect::<Vec<_>>(), &records, 20, |i| {
        i < 19 && i != 2 && i != 6
    });
    assert_eq!(&window.indices[..3], &[0, 2, 20]);
    assert_eq!(&window.indices[3..7], &[21, 6, 3, 4]);
    assert_eq!(window.indices.last(), Some(&1));
    assert!(!window.indices.contains(&22));
}

#[test]
#[ignore = "requires the local Qwen3.5-2B llama-server at MEMORYH_SPLITTER_ADDR"]
fn local_model_indexes_a_camera_ownership_premise_for_both_inventory_questions() {
    let splitter = Splitter::from_env().unwrap();
    let camera = record("D12:0","user: I'm trying to learn more about photography and I recently acquired a 1960s-era Canon rangefinder camera at a thrift store. Can you tell me more about the history of Canon cameras and how to properly maintain this vintage model?".into());
    let advice = record(
        "D12:1",
        "assistant: You could also try a Nikon Z6 on your next trip.".into(),
    );
    let atoms = splitter
        .distill_atoms(
            &[&camera, &advice],
            &std::sync::atomic::AtomicBool::new(false),
        )
        .unwrap();
    for q in ["What is my rangefinder camera?", "Which cameras do I own?"] {
        let plan = splitter
            .plan(q, Some(crate::engine::session_date("2022-09-01").unwrap()))
            .unwrap();
        let labels: Vec<_> = atoms["D12:0"]
            .iter()
            .filter_map(|a| {
                a.fact(
                    &camera,
                    &QueryContext::default(),
                    &plan.inventory,
                    atoms::TopicSupport::Tags,
                )
            })
            .map(|f| f.label)
            .collect();
        assert!(
            labels.iter().any(|n| n.contains("Canon")),
            "{q}: {labels:?}; atoms={atoms:?}; filters={:?}",
            plan.inventory
        );
        assert!(atoms.get("D12:1").into_iter().flatten().all(|a| {
            a.fact(
                &advice,
                &QueryContext::default(),
                &plan.inventory,
                atoms::TopicSupport::Tags,
            )
            .is_none()
        }));
    }
}

#[test]
fn dense_original_preserves_evidence_across_failed_sentence_batches() {
    let body = format!("{}I own a canoe.", "I have a bicycle. ".repeat(16));
    with_model(
        |request| {
            let input = input(request);
            let passages = input["passages"].as_array().unwrap();
            assert!(passages.len() <= PASSAGE_SENTENCES);
            assert!(serde_json::to_vec(passages).unwrap().len() <= PASSAGE_BYTES);
            if passages[0]["text"] == "I own a canoe." {
                return answer(json!({"facts":[fact("canoe")]}));
            }
            completion("length", "")
        },
        |splitter| {
            let r = select_inventory(
                &splitter,
                "Which items do I own?",
                &QueryContext::default(),
                &[record("a", body)],
                &mut vec![0],
                1,
                InventoryOptions {
                    window: 4,
                    budget: Duration::from_secs(3),
                },
            );
            assert!(r.facts["a"].contains("canoe"));
            assert_eq!(r.skipped_chunks, 1);
            assert!(r.fallback.is_none());
        },
    );
}

#[test]
fn escaped_passages_split_before_their_combined_wire_size_exceeds_the_limit() {
    let body = format!("{}.", "\\\"".repeat(210));
    let chunks = (0..4)
        .map(|_| InventoryChunk {
            text: &body,
            session: String::new(),
            day: session_date("2024-03-01"),
        })
        .collect::<Vec<_>>();
    assert_eq!(InventoryChunk::batches(&chunks, |_| false), [0..2, 2..4]);
    assert_eq!(
        InventoryChunk::batches(&chunks, |i| i == 1),
        [0..1, 1..2, 2..4]
    );
}

#[test]
fn bad_group_keeps_grounded_facts_from_previous_and_later_groups() {
    with_model(
        |request| {
            if request["messages"][0]["content"] == MATCH_INSTRUCTION {
                return answer(json!({"groups":[1,2,3,4,5]}));
            }
            let p = input(request);
            let passages = p["passages"].as_array().unwrap();
            if passages[0]["text"] == "I own item4." {
                return answer(json!({"facts":"malformed"}));
            }
            let rows: Vec<_> = passages
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let label = p["text"]
                        .as_str()
                        .unwrap()
                        .split_whitespace()
                        .last()
                        .unwrap()
                        .trim_end_matches('.');
                    json!([i, [label], "confirmed", ""])
                })
                .collect();
            answer(json!({"facts":rows}))
        },
        |splitter| {
            let records: Vec<_> = (0..9)
                .map(|i| record(&format!("r{i}"), format!("I own item{i}.")))
                .collect();
            let found = select_inventory(
                &splitter,
                "What items do I own?",
                &QueryContext::default(),
                &records,
                &mut (0..9).collect(),
                9,
                InventoryOptions {
                    window: 9,
                    budget: Duration::from_secs(5),
                },
            );
            assert!(found.fallback.is_none());
            assert_eq!(found.skipped_chunks, 4);
            for n in [0, 1, 2, 3, 8] {
                assert!(found.facts[&format!("r{n}")].contains(&format!("item{n}")));
            }
        },
    );
}
