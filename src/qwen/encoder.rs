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

/// Qwen3-Embedding-0.6B with the pinned CPU INT8 ONNX feature-extraction graph.
pub struct Qwen3Embedding {
    tokenizer: Tokenizer,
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
        let available = std::thread::available_parallelism().map_or(threads, usize::from);
        let instances = super::positive_setting("MEMORYH_ENCODER_INSTANCES", 2)?
            .min(threads.max(1))
            .min(available.max(1));
        let threads_per_worker = threads.min((available / instances).max(1));
        let model = dir.join("model_int8.onnx").canonicalize()?;
        let runtime = runtime.canonicalize()?;
        let first = EmbeddingSession::open(&model, &runtime, threads_per_worker)?;
        let mut workers = vec![Mutex::new(Some(first))];
        workers.resize_with(instances, || Mutex::new(None));
        Ok(Self {
            tokenizer,
            pad: i64::from(pad_id),
            workers,
            model,
            runtime,
            threads_per_worker,
        })
    }

    /// Tokenize and bucket the complete input before assigning batches to resident sessions.
    /// INT8 activation ranges depend on batch membership, which is independent of worker count.
    pub fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        const MAX_ROWS: usize = 16;
        const TOKEN_BUDGET: usize = 2048;
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let enc = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(inference_error)?;
        let mut indices: Vec<_> = (0..texts.len()).collect();
        indices.sort_by_key(|&i| enc[i].len());
        let mut remaining = indices.as_slice();
        let mut batches = Vec::new();
        while !remaining.is_empty() {
            let rows = remaining
                .iter()
                .take(MAX_ROWS)
                .enumerate()
                .take_while(|(row, i)| (row + 1) * enc[**i].len() <= TOKEN_BUDGET)
                .count();
            let (batch, rest) = remaining.split_at(rows);
            batches.push(batch);
            remaining = rest;
        }
        // Dispatch the expensive padded batches first. Keep each batch intact
        // so scheduling cannot change the dynamic INT8 ranges.
        batches.sort_by_key(|batch| {
            std::cmp::Reverse(batch.len() * enc[*batch.last().unwrap()].len())
        });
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
                    results.extend(session.batch(&enc, batch, self.pad)?);
                    batch_index = next.fetch_add(1, Ordering::Relaxed);
                }
                Ok(results)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut embeddings = vec![Vec::new(); texts.len()];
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

    #[test]
    #[ignore = "requires the Qwen3-Embedding INT8 CPU export and ONNX Runtime"]
    fn pooled_batches_preserve_single_session_vectors_and_input_order() {
        let dir = std::env::var_os("QWEN_ENCODER_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("target/memoryh-models/qwen"));
        let runtime =
            PathBuf::from(std::env::var_os("ONNX_RUNTIME_LIB").expect("ONNX_RUNTIME_LIB"));
        let mut encoder = Qwen3Embedding::load(&dir, &runtime, 2).unwrap();
        encoder.workers.resize_with(2, || Mutex::new(None));
        let strings: Vec<_> = (0..37)
            .map(|n| format!("{n} {}", "test ".repeat(37 - n)))
            .collect();
        let texts: Vec<_> = strings.iter().map(String::as_str).collect();
        let pooled = encoder.embed(&texts).unwrap();
        assert!(encoder.workers[1].lock().unwrap().is_some());
        encoder.workers.truncate(1);
        let serial = encoder.embed(&texts).unwrap();
        assert_eq!(pooled, serial);
    }
}
