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
pub struct DenseEncoder {
    tokenizer: Option<Tokenizer>,
    backend: Backend,
}

enum Backend {
    Adapter(std::sync::Arc<dyn super::EmbeddingAdapter>),
    Cpu(CpuPool),
    Metal(MetalPool),
}

struct MetalPool {
    dir: PathBuf,
    workers: Vec<Mutex<Option<super::ggml::Ggml>>>,
    ragged: bool,
    grouped: bool,
    q8: bool,
}

impl MetalPool {
    fn open(dir: &Path, instances: usize) -> Result<Self> {
        let dir = dir.canonicalize()?;
        let first = super::ggml::Ggml::open_model(&dir, true)?;
        let (ragged, grouped) = (first.ragged, first.grouped());
        let q8 = first.q8;
        let mut workers = vec![Mutex::new(Some(first))];
        // A second ggml context is allocated only when requests overlap.
        // Legacy Torch workers retain their single resident graph.
        if ragged {
            workers.resize_with(instances, || Mutex::new(None));
        }
        Ok(Self {
            dir,
            workers,
            ragged,
            grouped,
            q8,
        })
    }

    fn run(&self, f: impl FnOnce(&mut super::ggml::Worker) -> Result<()>) -> Result<()> {
        let mut slot = self
            .workers
            .iter()
            .find_map(|worker| worker.try_lock().ok())
            .unwrap_or_else(|| self.workers[0].lock().unwrap());
        if slot.is_none() {
            let worker = super::ggml::Ggml::open_model(&self.dir, true)?;
            if worker.q8 != self.q8 || worker.ragged != self.ragged {
                return Err(inference_error("Metal model changed while store was open"));
            }
            *slot = Some(worker);
        }
        slot.as_mut().unwrap().run(f)
    }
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

impl DenseEncoder {
    fn tokenizer(dir: &Path) -> Result<(Tokenizer, u32)> {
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
        Ok((tokenizer, pad_id))
    }
    pub(super) fn from_adapter(
        dir: &Path,
        adapter: std::sync::Arc<dyn super::EmbeddingAdapter>,
    ) -> Result<Self> {
        Ok(Self {
            tokenizer: if matches!(
                adapter.marker(),
                super::FP16_MARKER | super::MPS_MARKER | super::Q8_MARKER | super::MODEL_MARKER
            ) && dir.join("tokenizer.json").try_exists()?
            {
                Some(Self::tokenizer(dir)?.0)
            } else {
                None
            },
            backend: Backend::Adapter(adapter),
        })
    }
    pub(super) fn with_adapter(
        &self,
        adapter: std::sync::Arc<dyn super::EmbeddingAdapter>,
    ) -> Self {
        Self {
            tokenizer: (self.marker() == adapter.marker())
                .then(|| self.tokenizer.clone())
                .flatten(),
            backend: Backend::Adapter(adapter),
        }
    }
    pub(super) fn local_gpu(&self) -> bool {
        match &self.backend {
            Backend::Adapter(a) => a.resource_kind() == super::llm::ResourceKind::LocalGpu,
            Backend::Metal(_) => true,
            Backend::Cpu(_) => false,
        }
    }
    pub fn load(dir: &Path, runtime: &Path, threads: usize) -> Result<Self> {
        let (tokenizer, pad_id) = Self::tokenizer(dir)?;
        if threads == 0 {
            return Err(inference_error("thread count must be positive"));
        }
        let available = std::thread::available_parallelism().map_or(threads, usize::from);
        let instances = super::positive_setting("MEMORYH_ENCODER_INSTANCES", 2)?
            .min(threads.max(1))
            .min(available.max(1));
        if let Some(path) = super::ggml::encoder_dir() {
            return Ok(Self {
                tokenizer: Some(tokenizer),
                backend: Backend::Metal(MetalPool::open(Path::new(&path), instances)?),
            });
        }
        let threads_per_worker = (threads.min(available) / instances).max(1);
        let model = dir.join("model_int8.onnx").canonicalize()?;
        let runtime = runtime.canonicalize()?;
        let first = EmbeddingSession::open(&model, &runtime, threads_per_worker)?;
        let mut workers = vec![Mutex::new(Some(first))];
        workers.resize_with(instances, || Mutex::new(None));
        Ok(Self {
            tokenizer: Some(tokenizer),
            backend: Backend::Cpu(CpuPool {
                pad: i64::from(pad_id),
                workers,
                model,
                runtime,
                threads_per_worker,
            }),
        })
    }

    /// Clip only the dense representation of long user and assistant turns. Token offsets refer to
    /// the immutable original, including overflow beyond the encoder's 2048-token context.
    pub(super) fn index_body<'a>(&self, body: &'a str) -> Result<std::borrow::Cow<'a, str>> {
        let role = body.trim_start().split_once(':').map(|(r, _)| r.trim());
        let (head_tokens, tail_tokens) = match role {
            Some(r) if r.eq_ignore_ascii_case("assistant") || r == "助手" => (256, 128),
            Some(r) if r.eq_ignore_ascii_case("user") || r == "用户" => (512, 256),
            _ => return Ok(body.into()),
        };
        if body.len() <= head_tokens + tail_tokens {
            return Ok(body.into());
        }
        let Some(tokenizer) = &self.tokenizer else {
            return Ok(body.into());
        };
        let enc = tokenizer.encode(body, false).map_err(inference_error)?;
        if enc.len() <= head_tokens + tail_tokens {
            return Ok(body.into());
        }
        let head = enc.get_offsets()[head_tokens - 1].1;
        let tail = std::iter::once(&enc)
            .chain(enc.get_overflowing())
            .rev()
            .flat_map(|part| part.get_offsets().iter().rev())
            .nth(tail_tokens - 1)
            .unwrap()
            .0;
        if tail <= head {
            return Ok(body.into());
        }
        Ok(format!("{}\n…\n{}", &body[..head], &body[tail..]).into())
    }

    pub(super) fn marker(&self) -> &str {
        match &self.backend {
            Backend::Adapter(a) => a.marker(),
            Backend::Cpu(_) => super::MODEL_MARKER,
            Backend::Metal(pool) if pool.q8 => super::Q8_MARKER,
            Backend::Metal(_) => super::MPS_MARKER,
        }
    }

    pub(super) fn dimension(&self) -> usize {
        match &self.backend {
            Backend::Adapter(a) => a.dimension(),
            _ => DIMENSION,
        }
    }

    pub(super) fn metal(&self) -> bool {
        matches!(self.backend, Backend::Metal(_))
    }

    fn adapter_text<'a>(&self, text: &'a str) -> Result<&'a str> {
        let text = if let Backend::Adapter(a) = &self.backend {
            a.prepare_input(text)?
        } else {
            text
        };
        let Some(tokenizer) = &self.tokenizer else {
            return Ok(text);
        };
        if text.len() < CONTEXT - 1 {
            return Ok(text);
        }
        let encoding = tokenizer.encode(text, true).map_err(inference_error)?;
        if encoding.get_overflowing().is_empty() {
            return Ok(text);
        }
        let mut end = encoding
            .get_offsets()
            .iter()
            .map(|&(_, end)| end)
            .max()
            .unwrap_or(0);
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        Ok(&text[..end])
    }

    pub(super) fn embed_queries(&self, queries: &[String]) -> Result<Vec<Vec<f32>>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        if let Backend::Adapter(a) = &self.backend {
            let inputs = queries
                .iter()
                .map(|q| self.adapter_text(q).map(str::to_owned))
                .collect::<Result<Vec<_>>>()?;
            return super::adapters::vectors(
                a.embed_queries(&inputs, super::adapters::TIMEOUT)?,
                queries.len(),
                a.dimension(),
            );
        }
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
        if let Backend::Adapter(a) = &self.backend {
            return super::adapters::vectors(
                a.embed(
                    &texts
                        .iter()
                        .map(|s| self.adapter_text(s))
                        .collect::<Result<Vec<_>>>()?,
                    super::adapters::TIMEOUT,
                )?,
                texts.len(),
                a.dimension(),
            );
        }
        let enc = self
            .tokenizer
            .as_ref()
            .expect("local encoder tokenizer")
            .encode_batch(texts.to_vec(), true)
            .map_err(inference_error)?;
        let mut indices: Vec<_> = (0..texts.len()).collect();
        let (ragged, grouped) = match &self.backend {
            Backend::Metal(pool) => (pool.ragged, pool.grouped),
            Backend::Cpu(_) => (false, false),
            Backend::Adapter(_) => unreachable!(),
        };
        if !ragged {
            indices.sort_by_key(|&i| enc[i].len());
        }
        let mut batches = if ragged {
            ragged_batches(&mut indices, |i| enc[i].len(), super::ggml::budgets()?)
        } else if grouped {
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
        if !ragged {
            batches.sort_by_key(|batch| {
                std::cmp::Reverse(batch.len() * enc[*batch.last().unwrap()].len())
            });
        }
        match &self.backend {
            Backend::Adapter(_) => unreachable!(),
            Backend::Metal(worker) => {
                let mut embeddings = vec![Vec::new(); enc.len()];
                worker.run(|worker| {
                    let mut pending = Vec::new();
                    for batch in batches {
                        if pending.len() + batch.len() > METAL_GROUP_ROWS {
                            read_embeddings(worker, &mut pending, &mut embeddings)?;
                        }
                        let tokens: Vec<_> = batch.iter().map(|&i| enc[i].get_ids()).collect();
                        if tokens.iter().any(|row| row.is_empty()) {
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

// Pack actual tokens up to the configured native token and sequence limits.
fn ragged_batches(
    order: &mut [usize],
    length: impl Fn(usize) -> usize,
    (rows, budget): (usize, usize),
) -> Vec<&[usize]> {
    order.sort_by_key(|&i| length(i));
    let mut packed = Vec::with_capacity(order.len());
    let mut ends = Vec::new();
    let (mut lo, mut hi) = (0, order.len());
    while lo < hi {
        let start = packed.len();
        let mut room = budget;
        while lo < hi && packed.len() - start < rows {
            // Lead with long rows. Fill the remainder with short rows that fit
            // instead of wasting the end of a decode on a frame boundary.
            let id = if length(order[hi - 1]) <= room {
                hi -= 1;
                order[hi]
            } else if length(order[lo]) <= room {
                lo += 1;
                order[lo - 1]
            } else {
                break;
            };
            room -= length(id);
            packed.push(id);
        }
        assert!(
            packed.len() > start,
            "encoder tokenizer exceeded its context"
        );
        ends.push(packed.len());
    }
    order.copy_from_slice(&packed);
    let mut start = 0;
    ends.into_iter()
        .map(|end| {
            let batch = &order[start..end];
            start = end;
            batch
        })
        .collect()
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
    worker: &mut super::ggml::Worker,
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
    fn overlapping_ggml_requests_can_use_independent_resident_contexts() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("memoryh-ggml");
        std::fs::write(&exe, "#!/bin/sh\nprintf GGE1\nexec cat >/dev/null\n").unwrap();
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o700)).unwrap();
        let pool = MetalPool::open(dir.path(), 2).unwrap();
        assert!(pool.workers[1].lock().unwrap().is_none());
        let in_flight = pool.workers[0].lock().unwrap();
        pool.run(|w| {
            assert!(w.grouped);
            Ok(())
        })
        .unwrap();
        drop(in_flight);
        assert!(pool.workers[1].lock().unwrap().is_some());
    }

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
        let mut mps = super::super::ggml::Ggml::open_model(dir.path(), true).unwrap();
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
        let (cosine, error) = compare_embeddings("MEMORYH_TEST_EMB2_DIR");
        assert!(cosine > 0.9999 && error < 0.003);
    }

    #[test]
    #[ignore = "requires the native ggml-metal and EMB1 FP16 workers"]
    fn ragged_ggml_embeddings_match_the_fp16_reference() {
        let (cosine, error) = compare_embeddings("MEMORYH_TEST_GGML_DIR");
        assert!(cosine > 0.999 && error < 0.02, "{cosine}, {error}");
    }

    fn compare_embeddings(grouped_dir: &str) -> (f32, f32) {
        let tokenizer = Tokenizer::from_file("target/memoryh-models/qwen/tokenizer.json").unwrap();
        let mut samples: Vec<_> = (0..70)
            .map(|n| format!("document {n} {}", " red".repeat((n * 17) % 67)))
            .collect();
        samples.extend([128, 259, 401, 539, 801, 1101, 2020].map(|n| " blue".repeat(n)));
        let texts: Vec<_> = samples.iter().map(String::as_str).collect();
        let encoded = |env_name: &str, grouped| {
            let dir = PathBuf::from(std::env::var_os(env_name).expect(env_name));
            let pool = MetalPool::open(&dir, 1).unwrap();
            assert_eq!(pool.grouped, grouped);
            let encoder = DenseEncoder {
                tokenizer: Some(tokenizer.clone()),
                backend: Backend::Metal(pool),
            };
            encoder.embed(&texts).unwrap()
        };
        let old = encoded("MEMORYH_TEST_EMB1_DIR", false);
        let new = encoded(grouped_dir, true);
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
        (worst_dot, largest_change)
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
    fn ragged_batches_fill_token_or_row_limit_and_preserve_row_ids() {
        let lengths = [1000, 1048, 2048, 3, 1000, 1000, 46, 8];
        let mut ids: Vec<_> = (0..lengths.len()).collect();
        let frames = ragged_batches(&mut ids, |i| lengths[i], (32, 2048));
        assert_eq!(frames.len(), 4);
        assert_eq!(frames[0], [2]);
        let mut seen: Vec<_> = frames
            .iter()
            .flat_map(|frame| frame.iter().copied())
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..lengths.len()).collect::<Vec<_>>());
        assert!(
            frames
                .iter()
                .all(|f| f.iter().map(|&i| lengths[i]).sum::<usize>() <= CONTEXT)
        );
        let mut short: Vec<_> = (0..67).collect();
        assert_eq!(
            ragged_batches(&mut short, |_| 1, (32, 2048))
                .iter()
                .map(|b| b.len())
                .collect::<Vec<_>>(),
            [32, 32, 3]
        );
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
        let mut encoder = DenseEncoder::load(&dir, &runtime, 2).unwrap();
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
