use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

use ort::{
    memory::Allocator,
    session::{HasSelectedOutputs, OutputSelector, RunOptions, Session},
    value::Tensor,
};
use tokenizers::{Encoding, Tokenizer, TruncationParams};

use crate::Result;
use crate::inference::{cpu_session, inference_error};
use crate::retrieval::normalize;

pub(super) const DIMENSION: usize = 1024;
const CONTEXT: usize = 2048;
const CACHE_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const METAL_TOKEN_BUDGET: usize = 4096;
const METAL_MAX_ROWS: usize = 32;
const METAL_GROUP_ROWS: usize = 512;

/// Resident Qwen3-Embedding-0.6B with a CPU INT8 or pooled Metal FP16 backend.
pub struct Qwen3Embedding {
    tokenizer: Tokenizer,
    backend: Backend,
}

enum Backend {
    Cpu(CpuPool),
    Metal(Mutex<super::mps::Mps>),
}

struct CpuPool {
    pad: i64,
    workers: Vec<Mutex<Option<EmbeddingSession>>>,
    model: PathBuf,
    runtime: PathBuf,
    threads_per_worker: usize,
}

struct EmbeddingSession {
    session: Session,
    cache_inputs: Vec<String>,
    empty_by_rows: std::collections::HashMap<usize, Tensor<f32>>,
    options: RunOptions<HasSelectedOutputs>,
}

impl Qwen3Embedding {
    pub fn load(dir: &Path, runtime: &Path, threads: usize) -> Result<Self> {
        let mut tokenizer =
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(inference_error)?;
        let pad = "<|endoftext|>";
        let pad_id = tokenizer
            .token_to_id(pad)
            .ok_or_else(|| inference_error("missing Qwen pad token"))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: CONTEXT,
                ..Default::default()
            }))
            .map_err(inference_error)?;
        tokenizer.with_padding(None);
        if threads == 0 {
            return Err(inference_error("thread count must be positive"));
        }
        if let Some(path) = std::env::var_os("MEMORYH_ENCODER_MPS_DIR") {
            return Ok(Self {
                tokenizer,
                backend: Backend::Metal(Mutex::new(super::mps::Mps::open_model(
                    Path::new(&path),
                    true,
                )?)),
            });
        }
        let available = std::thread::available_parallelism().map_or(threads, usize::from);
        let instances = super::positive_setting("MEMORYH_ENCODER_INSTANCES", 2)?
            .min(threads.max(1))
            .min(available.max(1));
        let threads_per_worker = (threads.min(available) / instances).max(1);
        let model = dir.join("model_int8.onnx").canonicalize()?;
        let runtime = runtime.canonicalize()?;
        let first = EmbeddingSession::open(&model, &runtime, threads_per_worker)?;
        let mut workers = vec![Mutex::new(Some(first))];
        workers.resize_with(instances, || Mutex::new(None));
        Ok(Self {
            tokenizer,
            backend: Backend::Cpu(CpuPool {
                pad: i64::from(pad_id),
                workers,
                model,
                runtime,
                threads_per_worker,
            }),
        })
    }

    pub(super) fn metal(&self) -> bool {
        matches!(self.backend, Backend::Metal(_))
    }

    pub(super) fn embed_queries(&self, queries: &[String]) -> Result<Vec<Vec<f32>>> {
        if self.metal() {
            return self.embed(&queries.iter().map(String::as_str).collect::<Vec<_>>());
        }
        // Each dynamic INT8 query keeps its singleton activation range on both hops.
        queries
            .par_iter()
            .map(|q| self.embed(&[q]).map(|mut rows| rows.remove(0)))
            .collect()
    }

    /// Tokenize and bucket the complete input before assigning batches to resident sessions.
    /// INT8 activation ranges depend on batch membership, which is independent of worker count.
    pub fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let grouped = matches!(&self.backend, Backend::Metal(mps) if mps.lock().unwrap().grouped());
        let enc = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(inference_error)?;
        let mut indices: Vec<_> = (0..texts.len()).collect();
        indices.sort_by_key(|&i| enc[i].len());
        let mut batches = if grouped {
            metal_batches(&indices, |i| enc[i].len())
        } else {
            let mut remaining = indices.as_slice();
            let mut batches = Vec::new();
            while !remaining.is_empty() {
                let rows = remaining
                    .iter()
                    .take(16)
                    .enumerate()
                    .take_while(|(row, i)| (row + 1) * enc[**i].len() <= 2048)
                    .count();
                let (batch, rest) = remaining.split_at(rows);
                batches.push(batch);
                remaining = rest;
            }
            batches
        };
        // Dispatch the expensive padded batches first. Keep each batch intact
        // so scheduling cannot change the dynamic INT8 ranges.
        batches.sort_by_key(|batch| {
            std::cmp::Reverse(batch.len() * enc[*batch.last().unwrap()].len())
        });
        match &self.backend {
            Backend::Metal(worker) => {
                let mut embeddings = vec![Vec::new(); enc.len()];
                worker.lock().unwrap().run(|worker| {
                    let mut pending = Vec::new();
                    for batch in batches {
                        if pending.len() + batch.len() > METAL_GROUP_ROWS {
                            read_embeddings(worker, &mut pending, &mut embeddings)?;
                        }
                        let tokens: Vec<_> =
                            batch.iter().map(|&i| enc[i].get_ids().to_vec()).collect();
                        if tokens.iter().any(Vec::is_empty) {
                            return Err(inference_error("empty Qwen sequence"));
                        }
                        worker.send(&tokens)?;
                        pending.extend_from_slice(batch);
                        if !worker.grouped {
                            read_embeddings(worker, &mut pending, &mut embeddings)?;
                        }
                    }
                    if !pending.is_empty() {
                        read_embeddings(worker, &mut pending, &mut embeddings)?;
                    }
                    Ok(())
                })?;
                Ok(embeddings)
            }
            Backend::Cpu(pool) => pool.embed(&enc, &batches),
        }
    }
}

// Minimize padded token work across the window. Adjacent width buckets can share
// a batch if doing so costs less than launching two partially occupied shapes.
fn metal_batches(order: &[usize], length: impl Fn(usize) -> usize) -> Vec<&[usize]> {
    let mut cost = vec![usize::MAX; order.len() + 1];
    let mut previous = vec![0; order.len() + 1];
    cost[0] = 0;
    for end in 1..=order.len() {
        let width = length(order[end - 1]);
        for rows in 1..=METAL_MAX_ROWS.min(end) {
            let (r, w) = metal_shape(rows, width);
            if r * w > METAL_TOKEN_BUDGET {
                break;
            }
            let start = end - rows;
            // Amortize dispatch across rows of a similar size.
            let score = cost[start] + r * w + 32;
            if score < cost[end] {
                cost[end] = score;
                previous[end] = start;
            }
        }
    }
    let mut batches = Vec::new();
    let mut end = order.len();
    while end > 0 {
        let start = previous[end];
        batches.push(&order[start..end]);
        end = start;
    }
    batches
}

fn metal_shape(rows: usize, width: usize) -> (usize, usize) {
    let r = [1, 2, 4, 8, 16, 32]
        .into_iter()
        .find(|&n| n >= rows)
        .unwrap();
    let w = [
        32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640, 704, 768, 896, 1024,
        1280, 1536, 2048,
    ]
    .into_iter()
    .find(|&n| n >= width)
    .unwrap();
    (r, w)
}
fn read_embeddings(
    worker: &mut super::mps::Worker,
    indices: &mut Vec<usize>,
    output: &mut [Vec<f32>],
) -> Result<()> {
    let values = worker.receive_group(indices.len() * DIMENSION)?;
    for (i, row) in indices.drain(..).zip(values.chunks_exact(DIMENSION)) {
        let norm: f32 = row.iter().map(|v| v * v).sum();
        if !(0.999..=1.001).contains(&norm) {
            return Err(inference_error(format!(
                "invalid pooled Qwen vector for row {i}: squared norm {norm}"
            )));
        }
        output[i] = row.to_vec();
    }
    Ok(())
}

impl CpuPool {
    fn embed(&self, enc: &[Encoding], batches: &[&[usize]]) -> Result<Vec<Vec<f32>>> {
        let workers = self.workers.len().min(batches.len());
        let next = AtomicUsize::new(workers);
        let results = (0..workers)
            .into_par_iter()
            .map(|i| -> Result<_> {
                let mut slot = self.workers[i].try_lock().unwrap_or_else(|_| {
                    self.workers
                        .iter()
                        .find_map(|worker| worker.try_lock().ok())
                        .unwrap_or_else(|| self.workers[i].lock().unwrap())
                });
                if slot.is_none() {
                    *slot = Some(EmbeddingSession::open(
                        &self.model,
                        &self.runtime,
                        self.threads_per_worker,
                    )?);
                }
                let session = slot.as_mut().unwrap();
                let mut results = Vec::new();
                let mut batch_index = i;
                while let Some(batch) = batches.get(batch_index) {
                    results.extend(session.batch(enc, batch, self.pad)?);
                    batch_index = next.fetch_add(1, Ordering::Relaxed);
                }
                Ok(results)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut embeddings = vec![Vec::new(); enc.len()];
        for (i, vector) in results.into_iter().flatten() {
            embeddings[i] = vector;
        }
        Ok(embeddings)
    }
}

impl EmbeddingSession {
    fn open(model: &Path, runtime: &Path, threads: usize) -> Result<Self> {
        let session = cpu_session(model, runtime, threads)?;
        let cache_inputs = session
            .inputs()
            .iter()
            .map(|input| input.name())
            .filter(|name| name.starts_with("past_key_values."))
            .map(str::to_owned)
            .collect();
        Ok(Self {
            session,
            cache_inputs,
            empty_by_rows: Default::default(),
            options: RunOptions::new()
                .map_err(inference_error)?
                .with_outputs(OutputSelector::no_default().with("last_hidden_state")),
        })
    }

    fn batch(
        &mut self,
        enc: &[Encoding],
        batch: &[usize],
        pad: i64,
    ) -> Result<Vec<(usize, Vec<f32>)>> {
        let rows = batch.len();
        let seq = enc[*batch.last().expect("one sequence fits the token budget")].len();
        let shape = [rows, seq];
        let mut ids = vec![pad; rows * seq];
        let mut masks = vec![0_i64; ids.len()];
        let mut positions = vec![0_i64; ids.len()];
        for (row, &i) in batch.iter().enumerate() {
            let body = enc[i].get_ids();
            if body.is_empty() {
                return Err(inference_error("expected a final valid Qwen token"));
            }
            let start = (row + 1) * seq - body.len();
            for (offset, &id) in body.iter().enumerate() {
                ids[start + offset] = i64::from(id);
                masks[start + offset] = 1;
                positions[start + offset] = offset as i64;
            }
        }
        let tensor = |v: Vec<i64>| Tensor::from_array((shape, v)).map_err(inference_error);
        let mut inputs = ort::inputs!["input_ids" => tensor(ids)?, "attention_mask" => tensor(masks)?, "position_ids" => tensor(positions)?];
        // Every text is an independent sequence. The decoder export requires empty KV inputs.
        let empty = match self.empty_by_rows.entry(rows) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(
                Tensor::<f32>::new(&Allocator::default(), [rows, CACHE_HEADS, 0, HEAD_DIM])
                    .map_err(inference_error)?,
            ),
        };
        for name in &self.cache_inputs {
            inputs.push((name.as_str().into(), (&*empty).into()));
        }
        let output = self
            .session
            .run_with_options(inputs, &self.options)
            .map_err(inference_error)?;
        let (dims, values) = output["last_hidden_state"]
            .try_extract_tensor::<f32>()
            .map_err(inference_error)?;
        if **dims != [batch.len() as i64, seq as i64, DIMENSION as i64] {
            return Err(inference_error(format!(
                "unexpected Qwen output shape {dims:?}"
            )));
        }
        let mut embeddings = Vec::with_capacity(rows);
        for (&i, row) in batch.iter().zip(values.chunks_exact(seq * DIMENSION)) {
            let last = &row[(seq - 1) * DIMENSION..];
            let vector = normalize(last.iter().copied())
                .ok_or_else(|| inference_error("invalid Qwen embedding"))?;
            embeddings.push((i, vector));
        }
        Ok(embeddings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn grouped_worker_reads_one_window_and_restores_input_order() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("qwen-embedding-mps");
        // Two 16-byte data frames followed by exactly one 8-byte end-of-group frame.
        std::fs::write(
            &exe,
            r#"#!/bin/sh
printf EMB2
dd bs=1 count=32 of=/dev/null 2>/dev/null
test "$(dd bs=1 count=8 2>/dev/null | od -An -tu1 | tr -d ' \n')" = 00000000 || exit 1
printf '\000\000\200\077'
dd if=/dev/zero bs=4096 count=1 2>/dev/null
printf '\000\000\200\077'
dd if=/dev/zero bs=1 count=4088 2>/dev/null
"#,
        )
        .unwrap();
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o700)).unwrap();
        let mut mps = super::super::mps::Mps::open_model(dir.path(), true).unwrap();
        let mut output = vec![vec![]; 2];
        mps.run(|worker| {
            worker.send(&[vec![1]])?;
            worker.send(&[vec![2]])?;
            read_embeddings(worker, &mut vec![1, 0], &mut output)
        })
        .unwrap();
        assert_eq!(output[0][1], 1.);
        assert_eq!(output[1][0], 1.);
    }
    #[test]
    #[ignore = "requires real EMB1 and EMB2 workers and FP16 model weights"]
    fn grouped_metal_matches_legacy_on_unsorted_mixed_lengths() {
        let tokenizer = Tokenizer::from_file("target/memoryh-models/qwen/tokenizer.json").unwrap();
        let mut samples: Vec<_> = (0..70)
            .map(|n| format!("document {n} {}", " red".repeat((n * 17) % 67)))
            .collect();
        samples.extend([128, 259, 401, 539, 801, 1101, 2020].map(|n| " blue".repeat(n)));
        let texts: Vec<_> = samples.iter().map(String::as_str).collect();
        let encoded = |env_name: &str, grouped| {
            let dir = PathBuf::from(std::env::var_os(env_name).expect(env_name));
            let mps = super::super::mps::Mps::open_model(&dir, true).unwrap();
            assert_eq!(mps.grouped(), grouped);
            let encoder = Qwen3Embedding {
                tokenizer: tokenizer.clone(),
                backend: Backend::Metal(Mutex::new(mps)),
            };
            encoder.embed(&texts).unwrap()
        };
        let old = encoded("MEMORYH_TEST_EMB1_DIR", false);
        let new = encoded("MEMORYH_TEST_EMB2_DIR", true);
        assert_eq!(old.len(), samples.len());
        assert_eq!(new.len(), old.len());
        let mut worst_dot = 1f32;
        let mut largest_change = 0f32;
        for (a, b) in old.iter().zip(&new) {
            let dot: f32 = a.iter().zip(b).map(|(a, b)| a * b).sum();
            worst_dot = worst_dot.min(dot);
            largest_change = a
                .iter()
                .zip(b)
                .fold(largest_change, |m, (a, b)| m.max((a - b).abs()));
        }
        eprintln!(
            "{} vectors: min cosine {worst_dot}, max coordinate change {largest_change}",
            old.len()
        );
        assert!(worst_dot > 0.9999 && largest_change < 0.003);
    }
    #[test]
    fn metal_windows_use_only_warmed_shapes_and_cover_each_real_row_once() {
        let lengths: Vec<_> = (0..495).map(|i| (i * 97) % 2048 + 1).collect();
        let mut order: Vec<_> = (0..lengths.len()).collect();
        order.sort_by_key(|&i| lengths[i]);
        let batches = metal_batches(&order, |i| lengths[i]);
        assert_eq!(
            batches
                .iter()
                .rev()
                .flat_map(|b| b.iter().copied())
                .collect::<Vec<_>>(),
            order
        );
        for batch in batches {
            let (r, w) = metal_shape(batch.len(), lengths[*batch.last().unwrap()]);
            assert!(r <= 32 && r * w <= 4096);
        }
        let order: Vec<_> = (0..495).collect();
        let batches = metal_batches(&order, |_| 100);
        assert!(batches.iter().any(|b| b.len() == 32));
        // 495 = 15*32 + 8 + 4 + 2 + 1. At this width one dummy row
        // costs more than the three extra dispatches.
        assert_eq!(batches.len(), 19);
    }

    #[test]
    fn metal_bucket_extremes_match_warmup_budget() {
        assert_eq!(super::metal_shape(1, 1), (1, 32));
        assert_eq!(super::metal_shape(17, 80), (32, 96));
        assert_eq!(super::metal_shape(5, 257), (8, 320));
        assert_eq!(super::metal_shape(1, 2048), (1, 2048));
        assert!(super::metal_shape(3, 1500).0 * 2048 > 4096);
    }
    #[test]
    #[ignore = "requires the Qwen3-Embedding INT8 CPU export and ONNX Runtime"]
    fn pooled_batches_preserve_single_session_vectors_and_input_order() {
        let dir = std::env::var_os("QWEN_ENCODER_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("target/memoryh-models/qwen"));
        let runtime =
            PathBuf::from(std::env::var_os("ONNX_RUNTIME_LIB").expect("ONNX_RUNTIME_LIB"));
        let mut encoder = Qwen3Embedding::load(&dir, &runtime, 2).unwrap();
        let Backend::Cpu(pool) = &mut encoder.backend else {
            panic!("CPU fixture required")
        };
        pool.workers.resize_with(2, || Mutex::new(None));
        let strings: Vec<_> = (0..37)
            .map(|n| format!("{n} {}", "test ".repeat(37 - n)))
            .collect();
        let texts: Vec<_> = strings.iter().map(String::as_str).collect();
        let pooled = encoder.embed(&texts).unwrap();
        let Backend::Cpu(pool) = &mut encoder.backend else {
            unreachable!()
        };
        assert!(pool.workers[1].lock().unwrap().is_some());
        pool.workers.truncate(1);
        let serial = encoder.embed(&texts).unwrap();
        assert_eq!(pooled, serial);
        let queries = encoder.embed_queries(&strings[..2]).unwrap();
        for (i, q) in texts[..2].iter().enumerate() {
            assert_eq!(queries[i], encoder.embed(&[q]).unwrap()[0]);
        }
    }
}
