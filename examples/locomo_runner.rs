//! Keep inference models resident while serving isolated conversation stores.
use memoryh::engine::{
    EngineModels, EvidenceMode, MemoryEngine, QueryContext, RecallOptions, session_date,
};
use memoryh::{Memory, Mutation, Options, VectorStorage};
use serde::Deserialize;
use serde_json::{Value, json};
use std::error::Error;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

#[derive(Deserialize)]
struct Turn {
    id: String,
    text: String,
    date: String,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Ready,
    Close,
    Reset {
        dir: PathBuf,
    },
    Insert {
        turns: Vec<Turn>,
        #[serde(default)]
        bulk: bool,
    },
    Search {
        question: String,
        date: String,
        top_k: Option<usize>,
        #[serde(default)]
        debug_recall: bool,
        #[serde(default)]
        evidence_mode: EvidenceMode,
    },
}

fn store_options() -> Result<Options, Box<dyn Error>> {
    let storage = match std::env::var("MEMORYH_VECTOR_STORAGE") {
        Ok(value) if value.eq_ignore_ascii_case("compact_sq8") => VectorStorage::CompactSq8,
        Ok(value) if value.eq_ignore_ascii_case("fp32") || value.is_empty() => VectorStorage::Fp32,
        Err(std::env::VarError::NotPresent) => VectorStorage::Fp32,
        Ok(other) => {
            return Err(format!(
                "invalid MEMORYH_VECTOR_STORAGE {other:?}; expected 'fp32' or 'compact_sq8'"
            )
            .into());
        }
        Err(e) => return Err(e.into()),
    };
    Ok(Options::default().with_vector_storage(storage))
}

fn handle(
    store: &mut Option<MemoryEngine>,
    models: &EngineModels,
    options: &Options,
    request: Request,
) -> Result<Value, Box<dyn Error>> {
    match request {
        Request::Ready => Ok(json!({"ready": true})),
        Request::Close => {
            drop(store.take());
            Ok(json!({"closed": true}))
        }
        Request::Reset { dir } => {
            // A failed reset must never serve data from the previous history.
            drop(store.take());
            *store = Some(MemoryEngine::open(dir, options.clone(), models.clone())?);
            Ok(json!({"reset": true}))
        }
        Request::Insert { turns, bulk } => {
            let store = store.as_ref().ok_or("no active store, reset required")?;
            let count = turns.len();
            let mutations: Vec<_> = turns
                .into_iter()
                .map(|turn| {
                    Mutation::Put(Memory {
                        meta: None,
                        key: turn.id.clone(),
                        id: turn.id,
                        source: turn.date,
                        body: turn.text,
                    })
                })
                .collect();
            if bulk {
                store.ingest(&mutations)?;
            } else {
                store.apply(&mutations)?;
            }
            Ok(json!({"inserted": count}))
        }
        Request::Search {
            question,
            date,
            top_k,
            debug_recall,
            evidence_mode,
        } => {
            let store = store.as_ref().ok_or("no active store, reset required")?;
            let context = QueryContext {
                question_date: Some(session_date(&date).ok_or("invalid question date")?),
                ..Default::default()
            };
            let profile = store.retrieve_with_options(
                &question,
                Some(top_k.unwrap_or(200)),
                &context,
                evidence_mode,
            )?;
            let mut timings = json!({
                "candidates":profile.candidate_count, "gate_ms": profile.gate_time.as_secs_f64()*1000.,
                "variants":profile.variants.len(),
                "intent":format!("{:?}",profile.intent),
                "extra_window_pairs":profile.extra_window_pairs,"scored_pairs":profile.scored_pairs, "first_pass_rerank_calls":profile.first_pass_rerank_calls,
                "direct_pairs":profile.direct_pairs, "lookup_pairs_skipped":profile.lookup_pairs_skipped,
                "follow_up_ms":profile.follow_up_time.as_secs_f64()*1000.,
                "follow_up_hops":profile.follow_up_hops,"hop2_queries":profile.hop2_queries,"hop2_new_candidates":profile.hop2_new_candidates,"hop2_pairs":profile.hop2_pairs,"hop2_error":profile.hop2_error,
                "summary_candidates":profile.summary_sources.len(),"distilled_through_revision":profile.distilled_through_revision,"evidence_mode":profile.evidence_mode,
                "inventory_cached_records":profile.inventory_cached_records,"inventory_online_records":profile.inventory_online_records,
                "inventory_skipped_chunks":profile.inventory_skipped_chunks,
                "inventory_fallback":profile.inventory_fallback,
                "inventory_skipped_matches":profile.inventory_skipped_matches,
                "inventory_budget_exhausted":profile.inventory_budget_exhausted,
                "inventory_ms":profile.inventory_time.as_secs_f64()*1000.0,
                "neighbor_candidates":profile.neighbor_candidates,
                "split_ms":profile.split.as_secs_f64()*1000.0,
                "encode_ms":profile.encode.as_secs_f64()*1000.0,
                "recall_ms":profile.recall.as_secs_f64()*1000.0,
                "delivery_ms":profile.delivery_time.as_secs_f64()*1000.0,
                "rollup_ms":profile.rollup_time.as_secs_f64()*1000.0,
                "vector_ms":profile.vector.as_secs_f64()*1000.0,
                "recomputed_vectors":profile.recomputed_vectors,
                "recompute_ms":profile.recompute_time.as_secs_f64()*1000.0,
                "rerank_ms":profile.rerank.as_secs_f64()*1000.0,
                "yuanbao_ms":profile.model_scoring.as_secs_f64()*1000.0
            });
            if debug_recall {
                timings["summary_sources"] = json!(profile.summary_sources);
                timings["bm25_keywords"] = json!(profile.bm25_keywords);
                let hits = |lane: &[memoryh::engine::RecallHit]| {
                    lane.iter()
                        .enumerate()
                        .map(|(i, hit)| json!({"id":hit.id, "rank":i+1, "score":hit.score}))
                        .collect::<Vec<_>>()
                };
                timings["ranked_ids"] = json!(profile.ranked_ids);
                timings["inventory_facts"] = json!(profile.inventory_facts);
                timings["recall_lanes"] = json!(profile.variants.iter().zip(&profile.recall_lanes)
                    .map(|(question, lane)| json!({"query":question, "vector":hits(&lane.vector), "keyword":hits(&lane.keyword)}))
                    .collect::<Vec<_>>());
            }
            let hits = profile.records;
            // The upstream formatter sorts by score. Preserve our final reranker order.
            let records: Vec<_> = hits.into_iter().enumerate().map(|(rank, hit)| json!({
                "id": hit.memory.id, "memory": hit.memory.body, "created_at": hit.memory.source,
                "score": 1.0 / (1 + rank) as f64
            })).collect();
            Ok(
                json!({"results": records,"delivery_blocks":profile.delivery_blocks,"profile":timings}),
            )
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [dir, model_dir, runtime, limits @ ..] = args.as_slice() else {
        return Err(
            "expected STORE MODEL_DIR ORT [RECALL_WIDTH | VECTOR_LIMIT KEYWORD_LIMIT]".into(),
        );
    };
    let mut recall = RecallOptions::default();
    let limit = |arg: &std::ffi::OsString| -> Result<usize, Box<dyn Error>> {
        let value = arg.to_str().ok_or("invalid recall limit")?.parse()?;
        if value == 0 {
            return Err("recall limit must be positive".into());
        }
        Ok(value)
    };
    match limits {
        [] => {}
        [both] => {
            recall.vector_limit = limit(both)?;
            recall.keyword_limit = recall.vector_limit;
        }
        [vector, keyword] => {
            recall.vector_limit = limit(vector)?;
            recall.keyword_limit = limit(keyword)?;
        }
        _ => return Err("expected at most two recall limits".into()),
    }
    if let Some(threshold) = std::env::var_os("MEMORYH_SCANN_EXACT_THRESHOLD") {
        recall.exact_threshold = threshold
            .to_str()
            .ok_or("invalid ScaNN threshold")?
            .parse()?;
    }
    let options = store_options()?;
    let models = PathBuf::from(model_dir);
    let models = EngineModels::load(models.join("qwen"), models.join("yuanbao"), runtime, 4)?
        .with_recall_options(recall);
    let mut store = Some(MemoryEngine::open(dir, options.clone(), models.clone())?);
    let mut stdout = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let request = serde_json::from_str(&line?)?;
        let response = handle(&mut store, &models, &options, request)
            .unwrap_or_else(|e| json!({"error":e.to_string()}));
        writeln!(stdout, "{response}")?;
        stdout.flush()?;
    }
    Ok(())
}
