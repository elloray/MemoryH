//! Compare independently acknowledged writes and exercise crash recovery on the storage kernel.
mod common;
use common::InputRecord;
use memoryh::{Memory, Mutation, Options, Query, SearchMethod, SearchOptions, SharedStore, Store};
use serde::Deserialize;
use serde_json::json;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Deserialize)]
struct Question {
    id: String,
    group: String,
    stage: String,
    text: String,
    expected: Vec<String>,
    #[serde(default)]
    forbidden: Vec<String>,
}

type Fixture = common::Fixture<Question>;
type BenchResult<T> = Result<T, Box<dyn std::error::Error>>;

enum Writer {
    Single(Box<Mutex<Store>>),
    Group(SharedStore),
}

impl Writer {
    fn apply(&self, mutation: &Mutation, vector: &[f32]) -> memoryh::Result<u64> {
        let one = std::slice::from_ref(mutation);
        match self {
            Self::Single(store) => store
                .lock()
                .unwrap()
                .apply_with_embeddings(one, &[Some(vector)]),
            Self::Group(store) => store.apply_with_embeddings(one, &[Some(vector)]),
        }
    }

    fn syncs(&self) -> memoryh::Result<u64> {
        Ok(match self {
            Self::Single(store) => store.lock().unwrap().data_syncs(),
            Self::Group(store) => store.data_syncs()?,
        })
    }
}

fn synthetic_vector(text: &str) -> Vec<f32> {
    let mut state = crc32fast::hash(text.as_bytes()).max(1);
    let mut values = Vec::with_capacity(128);
    let mut norm = 0.0_f32;
    for _ in 0..128 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let v = (state as f32 / u32::MAX as f32) * 2.0 - 1.0;
        norm += v * v;
        values.push(v);
    }
    let scale = norm.sqrt().max(1e-6).recip();
    for v in &mut values {
        *v *= scale;
    }
    values
}

fn record(mutation: &Mutation) -> &Memory {
    match mutation {
        Mutation::Put(memory) | Mutation::Replace { memory, .. } => memory,
        Mutation::Retract { .. } => unreachable!("fixture has no retractions"),
    }
}

fn copies(rows: &[InputRecord], count: usize) -> Vec<Vec<Mutation>> {
    (0..count)
        .map(|copy| {
            rows.iter()
                .cloned()
                .map(|mut row| {
                    row.id = format!("{copy}/{}", row.id);
                    row.key = format!("{copy}/{}", row.key);
                    row.supersedes = row.supersedes.map(|id| format!("{copy}/{id}"));
                    row.into()
                })
                .collect()
        })
        .collect()
}

fn measure(
    writer: &Writer,
    sets: &[Vec<Mutation>],
    vectors: &[Vec<f32>],
    workers: usize,
    burst: bool,
) -> (Duration, Vec<u64>) {
    let wave = Barrier::new(workers);
    let ready = Barrier::new(workers + 1);
    let start = Barrier::new(workers + 1);
    thread::scope(|scope| {
        let mut threads = Vec::new();
        for worker in 0..workers {
            let wave = &wave;
            let ready = &ready;
            let start = &start;
            threads.push(scope.spawn(move || {
                let mut samples = Vec::with_capacity(sets.len().div_ceil(workers) * vectors.len());
                ready.wait();
                start.wait();
                for set in sets.iter().skip(worker).step_by(workers) {
                    for (mutation, vector) in set.iter().zip(vectors) {
                        if burst {
                            wave.wait();
                        }
                        let before = Instant::now();
                        writer.apply(mutation, vector).unwrap();
                        samples.push(before.elapsed().as_nanos() as u64);
                    }
                }
                (Instant::now(), samples)
            }));
        }
        ready.wait();
        let before = Instant::now();
        start.wait();
        let mut end = before;
        let mut samples = Vec::new();
        for t in threads {
            let (finished, times) = t.join().unwrap();
            end = end.max(finished);
            samples.extend(times);
        }
        (end.duration_since(before), samples)
    })
}

fn bench(
    fixture: &Fixture,
    mode: &str,
    workers: usize,
    count: usize,
    root: &Path,
) -> BenchResult<()> {
    if workers == 0 || count < workers || !count.is_multiple_of(workers) {
        return Err("copies must be a positive multiple of workers".into());
    }
    let rows: Vec<_> = fixture
        .memories
        .iter()
        .chain(&fixture.corrections)
        .cloned()
        .collect();
    let sets = copies(&rows, count);
    let vectors: Vec<_> = rows.iter().map(|r| synthetic_vector(&r.text)).collect();
    let dir = tempfile::tempdir_in(root)?;
    let store = Store::open(dir.path(), Options::default())?;
    let workload = mode.strip_suffix("-burst").unwrap_or(mode);
    let writer = match workload {
        "single" => Writer::Single(Box::new(Mutex::new(store))),
        "group" => Writer::Group(store.into_shared()),
        _ => return Err("unknown mode (expected single or group, optional -burst suffix)".into()),
    };
    let (duration, times) = measure(&writer, &sets, &vectors, workers, workload != mode);
    let syncs = writer.syncs()?;
    drop(writer);
    let mut store = Store::open(dir.path(), Options::default())?;
    assert_eq!(store.revision() as usize, times.len());
    for mutation in sets.iter().flatten() {
        let mem = record(mutation);
        assert_eq!(store.get_by_id(&mem.id)?.unwrap().memory, *mem);
        if matches!(mutation, Mutation::Replace { .. }) {
            assert_eq!(store.get(&mem.key)?.unwrap().memory, *mem);
        }
    }
    println!(
        "{}",
        json!({
            "mode": mode,
            "workers": workers,
            "writes": times.len(),
            "seconds": duration.as_secs_f64(),
            "data_syncs": syncs,
            "latency_ns": times
        })
    );
    Ok(())
}

fn search_hits(store: &SharedStore, text: &str) -> memoryh::Result<Vec<memoryh::Record>> {
    let vector = synthetic_vector(text);
    let query = Query {
        text,
        embedding: Some(&vector),
    };
    store.retrieve(&[query], &SearchOptions::default(), SearchMethod::Flat)
}

fn check_hit(store: &SharedStore, row: &InputRecord) -> memoryh::Result<()> {
    let hits = search_hits(store, &row.text)?;
    assert!(
        hits.iter().any(|r| r.memory.id == row.id
            && r.memory.body == row.text
            && r.memory.source == row.source),
        "missing new original {}",
        row.id
    );
    assert!(
        !hits
            .iter()
            .any(|r| Some(&r.memory.id) == row.supersedes.as_ref()),
        "stale original for {}",
        row.id
    );
    Ok(())
}

fn correction_probes(store: &SharedStore, fixture: &Fixture) -> BenchResult<serde_json::Value> {
    let mut cases = serde_json::Map::new();
    for question in fixture
        .questions
        .iter()
        .filter(|q| q.group == "记忆更正" && q.stage == "after")
    {
        let ids: Vec<_> = search_hits(store, &question.text)?
            .into_iter()
            .map(|r| r.memory.id)
            .collect();
        assert!(question.forbidden.iter().all(|id| !ids.contains(id)));
        cases.insert(
            question.id.clone(),
            json!({
                "hits": ids,
                "complete": question.expected.iter().all(|id| ids.contains(id))
            }),
        );
    }
    Ok(cases.into())
}

fn verify_child(fixture: &Fixture, path: &Path) -> BenchResult<()> {
    let store = Store::open(path, Options::default())?.into_shared();
    for row in &fixture.memories {
        let v = synthetic_vector(&row.text);
        store.apply_with_embeddings(&[row.clone().into()], &[Some(&v)])?;
    }
    let start = Barrier::new(fixture.corrections.len());
    thread::scope(|scope| {
        for row in &fixture.corrections {
            let start = &start;
            let store = store.clone();
            scope.spawn(move || {
                let v = synthetic_vector(&row.text);
                start.wait();
                store
                    .apply_with_embeddings(&[row.clone().into()], &[Some(&v)])
                    .unwrap();
                check_hit(&store, row).unwrap();
            });
        }
    });
    let probes = correction_probes(&store, fixture)?;
    println!("ack {} {}", store.data_syncs()?, probes);
    std::io::stdout().flush()?;
    std::io::stdin().read_line(&mut String::new())?;
    Ok(())
}

fn verify(fixture: &Fixture, root: &Path) -> BenchResult<()> {
    let dir = tempfile::tempdir_in(root)?;
    let mut child = Command::new(std::env::current_exe()?)
        .arg("verify-child")
        .arg(dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut ack = String::new();
    BufReader::new(child.stdout.take().unwrap()).read_line(&mut ack)?;
    if !ack.starts_with("ack ") {
        drop(child.stdin.take());
        return Err(format!("child failed: {}", child.wait()?).into());
    }
    child.kill()?;
    let status = child.wait()?;
    assert!(!status.success());
    let mut raw = Store::open(dir.path(), Options::default())?;
    assert_eq!(
        raw.revision() as usize,
        fixture.memories.len() + fixture.corrections.len()
    );
    for row in fixture.memories.iter().chain(&fixture.corrections) {
        let stored = raw.get_by_id(&row.id)?.unwrap();
        assert_eq!(stored.memory, *record(&row.clone().into()));
        assert_eq!(stored.supersedes, row.supersedes);
    }
    for row in &fixture.corrections {
        assert_eq!(raw.get(&row.key)?.unwrap().memory.id, row.id);
    }
    let store = raw.into_shared();
    for row in &fixture.corrections {
        check_hit(&store, row)?;
    }
    let after = correction_probes(&store, fixture)?;
    let before: serde_json::Value =
        serde_json::from_str(ack.trim().splitn(3, ' ').nth(2).ok_or("missing probes")?)?;
    assert_eq!(after, before);
    println!(
        "{} originals recovered after {status}; {} corrections returned exact source/text before and after restart ({})",
        fixture.memories.len() + fixture.corrections.len(),
        fixture.corrections.len(),
        ack.trim()
    );
    Ok(())
}

fn main() -> BenchResult<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let fixture: Fixture = serde_json::from_str(include_str!("../benchmarks/fixtures/cases.json"))?;
    match args.as_slice() {
        [mode, dir] if mode == "verify-child" => verify_child(&fixture, dir.as_ref()),
        [mode, dir] if mode == "verify" => verify(&fixture, dir.as_ref()),
        [mode, workers, count, dir] => {
            bench(&fixture, mode, workers.parse()?, count.parse()?, dir.as_ref())
        }
        _ => Err("usage: MODE WORKERS COPIES DIR (MODE: single, group, single-burst, group-burst), or verify DIR".into()),
    }
}
