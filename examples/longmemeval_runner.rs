//! Gold-blind JSONL worker. Only the question, dates and user-turn retrieval keys enter the store.
use memoryh::engine::{EngineModels, MemoryEngine, QueryContext, session_date};
use memoryh::{Memory, Mutation, Options, Store};
use serde::Deserialize;
use serde_json::{Value, json};
use std::error::Error;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Session {
    date: String,
    text: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    index: usize,
    question: String,
    question_date: String,
    sessions: Vec<Session>,
}

fn retrieve(job: Job, models: &EngineModels) -> Result<Value, Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let mut store = MemoryEngine::open(dir.path(), Options::default(), models.clone())?;
    let mut context = QueryContext {
        question_date: Some(session_date(&job.question_date).ok_or("invalid question date")?),
        ..Default::default()
    };
    let mut blanks = Vec::new();
    let mut records = Vec::new();
    for (position, session) in job.sessions.into_iter().enumerate() {
        let id = format!("S{position:04}");
        context.session_dates.insert(
            id.clone(),
            session_date(&session.date).ok_or("invalid session date")?,
        );
        let record = Memory {
            meta: None,
            key: id.clone(),
            id,
            source: session.date,
            body: session.text,
        };
        if record.body.is_empty() {
            blanks.push(Mutation::Put(record));
        } else {
            records.push(record);
        }
    }
    // Empty user-turn keys carry neither lexical terms nor a semantic vector.
    // Keep their original session positions available to the official reader.
    if !blanks.is_empty() {
        drop(store);
        Store::open(dir.path(), Options::default())?.apply(&blanks)?;
        store = MemoryEngine::open(dir.path(), Options::default(), models.clone())?;
    }
    let start = Instant::now();
    let total = records.len();
    records.sort_by_key(|r| r.body.len());
    let mutations: Vec<_> = records.into_iter().map(Mutation::Put).collect();
    for (block, batch) in mutations.chunks(4).enumerate() {
        store.apply(batch)?;
        eprintln!(
            "question {}: indexed {}/{} nonempty sessions",
            job.index + 1,
            ((block + 1) * 4).min(total),
            total
        );
    }
    let index_ms = start.elapsed().as_millis();
    eprintln!("question {}: MemoryEngine Top 5 retrieval", job.index + 1);
    let profile = store.retrieve_profiled_with_context(&job.question, Some(5), &context)?;
    let positions = profile
        .records
        .iter()
        .map(|r| {
            r.memory
                .id
                .strip_prefix('S')
                .ok_or("invalid record ID")?
                .parse::<usize>()
                .map_err(|_| "invalid position")
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(
        json!({"index":job.index,"positions":positions,"intent":format!("{:?}",profile.intent),
        "variants":profile.variants,"candidates":profile.candidate_count,
        "index_ms":index_ms,"search_ms":start.elapsed().as_millis()-index_ms}),
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [model_dir, runtime, threads] = args.as_slice() else {
        return Err("expected MODEL_DIR ORT THREADS".into());
    };
    let models = PathBuf::from(model_dir);
    let models = EngineModels::load(
        models.join("qwen"),
        models.join("yuanbao"),
        runtime,
        threads.to_str().ok_or("invalid threads")?.parse()?,
    )?;
    let mut stdout = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let job: Job = serde_json::from_str(&line?)?;
        let index = job.index;
        let result =
            retrieve(job, &models).unwrap_or_else(|e| json!({"index":index,"error":e.to_string()}));
        writeln!(stdout, "{result}")?;
        stdout.flush()?;
    }
    Ok(())
}
