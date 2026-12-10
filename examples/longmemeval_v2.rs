//! Persistent JSONL transport used by the LongMemEval-V2 Insert/Query adapter.
use memoryh::engine::{EngineModels, MemoryEngine};
use memoryh::{Memory, Mutation, Options};
use serde::Deserialize;
use serde_json::{Value, json};
use std::error::Error;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

#[derive(Deserialize)]
struct State {
    id: String,
    text: String,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Insert { states: Vec<State> },
    Query { question: String },
}

fn dispatch(store: &MemoryEngine, request: Request) -> Result<Value, Box<dyn Error>> {
    match request {
        Request::Insert { states } => {
            for batch in states.chunks(4) {
                let mutations: Vec<_> = batch
                    .iter()
                    .map(|state| {
                        Mutation::Put(Memory {
                            meta: None,
                            id: state.id.clone(),
                            key: state.id.clone(),
                            source: "LongMemEval-V2".to_owned(),
                            body: state.text.clone(),
                        })
                    })
                    .collect();
                store.apply(&mutations)?;
            }
            Ok(json!({"inserted": states.len()}))
        }
        Request::Query { question } => {
            let hits = store.retrieve_top_k(&question, 5)?;
            let records: Vec<_> = hits
                .into_iter()
                .map(|r| json!({"id": r.memory.id, "text": r.memory.body}))
                .collect();
            Ok(json!({"records": records}))
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [dir, model_dir, runtime, threads] = args.as_slice() else {
        return Err("expected STORE MODEL_DIR ORT THREADS".into());
    };
    let models = PathBuf::from(model_dir);
    let models = EngineModels::load(
        models.join("qwen"),
        models.join("yuanbao"),
        runtime,
        threads.to_str().ok_or("invalid thread count")?.parse()?,
    )?;
    let store = MemoryEngine::open(dir, Options::default(), models)?;
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let request = serde_json::from_str(&line?)?;
        let value = dispatch(&store, request).unwrap_or_else(|e| json!({"error": e.to_string()}));
        writeln!(out, "{value}")?;
        out.flush()?;
    }
    Ok(())
}
