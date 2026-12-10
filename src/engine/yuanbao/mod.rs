//! Pointwise Yuanbao decision scoring with its trained chat template.
mod windows;
use super::ggml;
pub(super) use windows::query_terms;
use windows::{Document, Excerpt, MARKER, OMISSION};

use lru::LruCache;
use std::{collections::HashMap, num::NonZeroUsize, path::Path, sync::Arc};

use ort::{session::Session, value::Tensor};
#[cfg(test)]
use tokenizers::TruncationParams;
use tokenizers::{Encoding, Tokenizer};

use crate::Result;
use crate::inference::{cpu_session, inference_error};

pub const MEMORY_INSTRUCTION: &str = "判断这条记忆原文能否为问题提供直接证据。若问题有多个独立子问题，能回答其中任意一个就算相关。核对所问对象、条件和具体事实；仅仅话题相近不足以判为相关。";
const PREFIX: &str = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
const SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const CONTEXT: usize = 512;

enum Backend {
    Cpu(Session),
    Ggml(ggml::Ggml),
}

pub(super) struct Yuanbao {
    pinned_bpe: bool,
    preparer: Preparer,
    backend: Backend,
    pad: u32,
    batch_size: usize,
}

#[derive(Clone)]
pub(super) struct CardTokenizer {
    pinned_bpe: bool,
    fixed_prefix_tokens: usize,
    tokenizer: Arc<Tokenizer>,
    instruction: String,
    suffix: usize,
    lengths: Arc<std::sync::Mutex<LruCache<String, usize>>>,
}

impl CardTokenizer {
    pub(super) fn reader_length(&self, text: &str) -> Result<usize> {
        self.tokenizer
            .encode_fast(text, false)
            .map(|enc| enc.len())
            .map_err(inference_error)
    }

    pub(super) fn reader_excerpt(
        &self,
        body: &str,
        terms: &HashMap<String, u32>,
        limit: usize,
    ) -> Result<String> {
        let encoding = self
            .tokenizer
            .encode(format!("{MARKER}{body}"), false)
            .map_err(inference_error)?;
        let doc = Document::new(encoding);
        let window = doc.align(doc.windows(limit, 1, terms, || body)[0]);
        let Some(excerpt) = doc.excerpt(window) else {
            return Ok(body.to_owned());
        };
        let mut text = excerpt.text(body);
        if !excerpt.reaches_end(body) {
            text.push_str(OMISSION);
        }
        Ok(text)
    }

    fn length(&self, input: String) -> Result<usize> {
        if let Some(&len) = self.lengths.lock().unwrap().get(&input) {
            return Ok(len);
        }
        let len = self
            .tokenizer
            .encode(input.as_str(), false)
            .map_err(inference_error)?
            .len();
        // A long query can have a tiny remaining document budget. Limit its cache footprint.
        if input.len() <= 32 * 1024 {
            self.lengths.lock().unwrap().put(input, len);
        }
        Ok(len)
    }

    /// Every timeline row starts its text after "] " and ends at EOF or a newline
    /// before "-". These are pre-tokenizer boundaries in the pinned vocabulary.
    /// Account for both endings since appending a newline can re-tokenize punctuation.
    pub(super) fn row_bound(&self, body: &str) -> Option<usize> {
        if !self.pinned_bpe {
            return None;
        }
        let mut input = format!(" {body}");
        let mut upper = 0;
        for _ in 0..2 {
            let enc = self.tokenizer.encode(input.as_str(), false).ok()?;
            if !enc.get_overflowing().is_empty() {
                return None;
            }
            upper = upper.max(enc.len());
            input.push('\n');
        }
        Some(upper)
    }

    /// ASCII bytes upper-bound the variable prefix's token count in the pinned BPE.
    /// A short card can fit even when the question is too long to guarantee 320 tokens.
    pub(super) fn guaranteed_budget(&self, question: &str) -> usize {
        if !self.pinned_bpe || !question.is_ascii() {
            return 0;
        }
        (CONTEXT - self.suffix)
            .saturating_sub(self.fixed_prefix_tokens)
            .saturating_sub(question.len() + "<Query>: \n\n<Document".len())
            .min(320)
    }

    pub(super) fn budget(&self, question: &str) -> Result<usize> {
        let available = CONTEXT - self.suffix;
        let remaining = if self.pinned_bpe {
            // The fixed instruction ends with two newlines, before the literal
            // "<Query>". This is a stable split even for a non-ASCII instruction.
            let available = available.saturating_sub(self.fixed_prefix_tokens);
            if self.guaranteed_budget(question) == 320 {
                return Ok(320);
            }
            available.saturating_sub(self.length(query_prefix(question))?)
        } else {
            available.saturating_sub(self.length(prefix_text(&self.instruction, question))?)
        };
        Ok(remaining.min(320))
    }

    pub(super) fn fits(&self, body: &str, budget: usize, bound: Option<usize>) -> Result<bool> {
        if self.pinned_bpe
            && bound
                .or_else(|| body.is_ascii().then_some(body.len()))
                .is_some_and(|n| n + 3 <= budget)
        {
            return Ok(true);
        }
        Ok(self.length(format!(">: {body}"))? <= budget)
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct DocKey {
    id: String,
    day: Option<super::Date>,
    asked: Option<super::Date>,
    // IDs of the visible neighbors actually attached to this passage.
    adjacent: Vec<String>,
    session_context: Option<Vec<String>>,
}

impl DocKey {
    pub(super) fn for_record(
        ctx: &super::QueryContext,
        r: &crate::Record,
        neighbors: &[&crate::Record],
    ) -> Option<Self> {
        if r.memory.id.starts_with("__derived__/") || r.memory.key.starts_with("__derived__/") {
            return None;
        }
        let day = ctx.date_of(r);
        Some(Self {
            id: r.memory.id.clone(),
            day,
            asked: day.and(ctx.question_date),
            session_context: None,
            adjacent: neighbors.iter().map(|n| n.memory.id.clone()).collect(),
        })
    }
    pub(super) fn for_hop(
        ctx: &super::QueryContext,
        r: &crate::Record,
        names: Vec<String>,
    ) -> Option<Self> {
        let mut key = Self::for_record(ctx, r, &[])?;
        if !names.is_empty() {
            key.session_context = Some(names);
        }
        Some(key)
    }
}

// Scoped to one open store: another database may use the same immutable record IDs.
type TokenShard = std::sync::Mutex<LruCache<DocKey, Arc<Document>>>;
pub(super) struct TokenCache {
    hash: std::hash::RandomState,
    shards: [TokenShard; 16],
}
impl Default for TokenCache {
    fn default() -> Self {
        Self {
            hash: Default::default(),
            shards: std::array::from_fn(|_| {
                TokenShard::new(LruCache::new(NonZeroUsize::new(128).unwrap()))
            }),
        }
    }
}
impl TokenCache {
    fn shard(&self, key: &DocKey) -> &TokenShard {
        use std::hash::BuildHasher;
        &self.shards[self.hash.hash_one(&key.id) as usize % self.shards.len()]
    }
}

pub(super) struct Prepared {
    groups: Vec<(Encoding, Vec<usize>)>,
    tails: Vec<Arc<[u32]>>,
    excerpts: Vec<Option<Excerpt>>,
    pub(super) extra_owners: Vec<usize>,
}

impl Prepared {
    pub(super) fn whole_documents(&self, pairs: usize) -> Vec<bool> {
        self.excerpts[..pairs].iter().map(Option::is_none).collect()
    }

    pub(super) fn prompts(&self) -> Vec<Vec<u32>> {
        let mut prompts = vec![Vec::new(); self.tails.len()];
        for (prefix, indices) in &self.groups {
            for &i in indices {
                prompts[i].extend_from_slice(prefix.get_ids());
                prompts[i].extend_from_slice(&self.tails[i]);
            }
        }
        prompts
    }

    pub(super) fn text_rows<'a, 'doc>(
        &self,
        batch: &super::RerankBatch<'a, 'doc>,
    ) -> Vec<(&'a str, std::borrow::Cow<'doc, str>)> {
        self.excerpts
            .iter()
            .enumerate()
            .map(|(row, excerpt)| {
                let owner = if row < batch.pairs.len() {
                    row
                } else {
                    self.extra_owners[row - batch.pairs.len()]
                };
                let (query, doc) = batch.pairs[owner];
                let body = (batch.document)(doc);
                (
                    query,
                    match excerpt {
                        Some(e) => e.text(body).into(),
                        None => body.into(),
                    },
                )
            })
            .collect()
    }
}

pub(super) fn pool(mut scores: Vec<f32>, owners: &[usize]) -> Vec<f32> {
    let pairs = scores.len() - owners.len();
    for (row, &pair) in owners.iter().enumerate() {
        scores[pair] = scores[pair].max(scores[pairs + row]);
    }
    scores.truncate(pairs);
    scores
}
#[derive(Clone)]
pub(super) struct Preparer {
    omission: Vec<u32>,
    tokenizer: Arc<Tokenizer>,
    pub(super) instruction: String,
    suffix: Vec<u32>,
}
impl Preparer {
    pub(super) fn load(dir: &Path, instruction: &str) -> Result<(Self, bool, u32)> {
        if instruction.trim().is_empty() {
            return Err(inference_error("empty Yuanbao task instruction"));
        }
        let data = std::fs::read(dir.join("tokenizer.json"))?;
        // Fingerprint the pinned Yuanbao tokenizer's vocabulary, normalizer and pre-tokenizer.
        let pinned_bpe = crc32fast::hash(&data) == 0x199a_b2d3;
        let mut tokenizer = Tokenizer::from_bytes(data).map_err(inference_error)?;
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(inference_error)?;
        let suffix = tokenizer
            .encode(SUFFIX, false)
            .map_err(inference_error)?
            .get_ids()
            .to_vec();
        let omission = tokenizer
            .encode(OMISSION, false)
            .map_err(inference_error)?
            .get_ids()
            .to_vec();
        let pad = tokenizer
            .token_to_id("<|endoftext|>")
            .ok_or_else(|| inference_error("missing Yuanbao pad token"))?;
        if suffix.len() >= CONTEXT {
            return Err(inference_error("Yuanbao decision suffix exceeds context"));
        }
        Ok((
            Self {
                tokenizer: Arc::new(tokenizer),
                omission,
                suffix,
                instruction: instruction.into(),
            },
            pinned_bpe,
            pad,
        ))
    }
    pub(super) fn decision_ids(&self) -> Result<[u32; 2]> {
        let id = |s| {
            self.tokenizer
                .token_to_id(s)
                .ok_or_else(|| inference_error("missing Yuanbao decision token"))
        };
        Ok([id("no")?, id("yes")?])
    }
    pub(super) fn card_tokenizer(&self, pinned_bpe: bool) -> Result<CardTokenizer> {
        let fixed_prefix_tokens = self
            .tokenizer
            .encode(fixed_prefix(&self.instruction), false)
            .map_err(inference_error)?
            .len();
        Ok(CardTokenizer {
            pinned_bpe,
            fixed_prefix_tokens,
            tokenizer: self.tokenizer.clone(),
            instruction: self.instruction.clone(),
            suffix: self.suffix.len(),
            lengths: Arc::new(std::sync::Mutex::new(LruCache::new(
                NonZeroUsize::new(256).unwrap(),
            ))),
        })
    }

    pub(super) fn prepare<'a>(
        &self,
        instruction: &str,
        keywords: &[String],
        pairs: &[(&str, usize)],
        document: impl Fn(usize) -> &'a str,
        cache: Option<(&TokenCache, &[Option<DocKey>])>,
    ) -> Result<Prepared> {
        let mut groups = Vec::<(&str, Vec<usize>)>::new();
        let mut queries = HashMap::new();
        let slots = pairs.iter().map(|pair| pair.1 + 1).max().unwrap_or(0);
        let mut enc = vec![None; slots];
        let mut seen = vec![false; slots];
        let mut missing = Vec::new();
        for (i, &(query, doc)) in pairs.iter().enumerate() {
            let group = *queries.entry(query).or_insert_with(|| {
                groups.push((query, Vec::new()));
                groups.len() - 1
            });
            groups[group].1.push(i);
            if std::mem::replace(&mut seen[doc], true) {
                continue;
            }
            if let Some((cache, keys)) = cache
                && let Some(key) = &keys[doc]
            {
                enc[doc] = cache.shard(key).lock().unwrap().get(key).cloned();
            }
            if enc[doc].is_none() {
                missing.push(doc);
            }
        }
        if !missing.is_empty() {
            let texts: Vec<_> = missing
                .iter()
                .map(|&i| format!("{MARKER}{}", document(i)))
                .collect();
            let encoded = self
                .tokenizer
                .encode_batch(texts, false)
                .map_err(inference_error)?;
            for (doc, encoding) in missing.into_iter().zip(encoded) {
                let ids = Arc::new(Document::new(encoding));
                if let Some((cache, keys)) = cache
                    && let Some(key) = &keys[doc]
                {
                    cache
                        .shard(key)
                        .lock()
                        .unwrap()
                        .put(key.clone(), ids.clone());
                }
                enc[doc] = Some(ids);
            }
        }
        let mut tails = vec![Arc::<[u32]>::default(); pairs.len()];
        let mut excerpts = (0..pairs.len()).map(|_| None).collect::<Vec<_>>();
        let mut extra_owners = Vec::new();
        let mut shared = HashMap::new();
        let mut prepared_groups = Vec::with_capacity(groups.len());
        for (q, indices) in groups {
            let mut prefix = encode_prefix(&self.tokenizer, instruction, q)?;
            prefix.truncate(
                CONTEXT - self.suffix.len(),
                0,
                tokenizers::TruncationDirection::Right,
            );
            let available = CONTEXT - prefix.len() - self.suffix.len();
            let has_long_doc = indices
                .iter()
                .any(|&i| enc[pairs[i].1].as_ref().unwrap().ids.len() > available);
            let terms = if has_long_doc {
                query_terms(q, keywords)
            } else {
                HashMap::new()
            };
            let mut rows = Vec::new();
            for i in indices {
                let doc = pairs[i].1;
                let encoded = enc[doc].as_ref().unwrap();
                let mut windows =
                    encoded.windows(available, self.omission.len(), &terms, || document(doc));
                for w in &mut windows {
                    *w = encoded.align(*w);
                }
                windows.dedup();
                for (j, w) in windows.into_iter().enumerate() {
                    let tail = shared.entry((doc, w)).or_insert_with(|| {
                        let mut tail = Vec::new();
                        if w.start != 0 {
                            tail.extend_from_slice(&encoded.ids[..w.head]);
                            tail.extend_from_slice(&self.omission);
                        }
                        tail.extend_from_slice(&encoded.ids[w.start..w.end]);
                        tail.extend_from_slice(&self.suffix);
                        Arc::<[u32]>::from(tail)
                    });
                    let excerpt = encoded.excerpt(w);
                    let row = if j == 0 {
                        tails[i] = tail.clone();
                        excerpts[i] = excerpt;
                        i
                    } else {
                        extra_owners.push(i);
                        tails.push(tail.clone());
                        excerpts.push(excerpt);
                        tails.len() - 1
                    };
                    rows.push(row);
                }
            }
            rows.sort_by_key(|&i| tails[i].len());
            prepared_groups.push((prefix, rows));
        }
        Ok(Prepared {
            groups: prepared_groups,
            tails,
            excerpts,
            extra_owners,
        })
    }
}

impl Yuanbao {
    pub(super) fn local_gpu(&self) -> bool {
        matches!(self.backend, Backend::Ggml(_))
    }
    pub(super) fn card_tokenizer(&self) -> Result<CardTokenizer> {
        self.preparer.card_tokenizer(self.pinned_bpe)
    }
    pub(super) fn load(
        dir: &Path,
        runtime: &Path,
        threads: usize,
        instruction: &str,
    ) -> Result<Self> {
        let native = super::ggml::reranker_dir();
        Self::load_backend(
            dir,
            runtime,
            threads,
            instruction,
            native.as_deref().map(Path::new),
        )
    }

    fn load_backend(
        dir: &Path,
        runtime: &Path,
        threads: usize,
        instruction: &str,
        native: Option<&Path>,
    ) -> Result<Self> {
        let (preparer, pinned_bpe, pad) = Preparer::load(dir, instruction)?;
        let backend = match native {
            Some(path) => Backend::Ggml(ggml::Ggml::open(path)?),
            None => Backend::Cpu(cpu_session(&dir.join("yuanbao.onnx"), runtime, threads)?),
        };
        let max_rows = match &backend {
            Backend::Ggml(m) if m.ragged => super::ggml::budgets()?.0,
            _ => 32,
        };
        let batch_size = match std::env::var_os("MEMORYH_YUANBAO_BATCH_SIZE") {
            Some(n) => n
                .to_str()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|n| (1..=max_rows).contains(n))
                .ok_or_else(|| {
                    inference_error("MEMORYH_YUANBAO_BATCH_SIZE exceeds the device row budget")
                })?,
            None => match &backend {
                Backend::Ggml(worker) => worker.default_batch_size().min(max_rows),
                Backend::Cpu(_) => 8,
            },
        };
        Ok(Self {
            pinned_bpe,
            preparer,
            backend,
            pad,
            batch_size,
        })
    }

    pub(super) fn preparer(&self) -> Preparer {
        self.preparer.clone()
    }

    #[cfg(test)]
    fn score(&mut self, pairs: &[(&str, &str)]) -> Result<Vec<f32>> {
        let documents: Vec<_> = pairs.iter().map(|(_, d)| d.to_string()).collect();
        let indices: Vec<_> = pairs
            .iter()
            .enumerate()
            .map(|(i, (q, _))| (*q, i))
            .collect();
        let prepared = self.preparer.prepare(
            &self.preparer.instruction,
            &[],
            &indices,
            |i| documents[i].as_str(),
            None,
        )?;
        self.forward(prepared)
    }

    pub(super) fn forward(&mut self, prepared: Prepared) -> Result<Vec<f32>> {
        let Prepared {
            groups,
            tails,
            extra_owners,
            ..
        } = prepared;
        let mut scores = vec![0.; tails.len()];
        let batch_tails = |indices: &[usize]| {
            indices
                .iter()
                .map(|&i| tails[i].as_ref())
                .collect::<Vec<_>>()
        };
        if let Backend::Ggml(mps) = &mut self.backend
            && mps.ragged
            && !groups.is_empty()
        {
            mps.run(|worker| {
                let frames: Vec<_> = groups
                    .iter()
                    .flat_map(|(prefix, indices)| {
                        indices
                            .chunks(self.batch_size)
                            .map(|b| (prefix.get_ids(), batch_tails(b)))
                    })
                    .collect();
                if let Some(logits) = worker.score_groups(&frames)? {
                    let order: Vec<_> = groups
                        .iter()
                        .flat_map(|(_, ids)| ids.iter().copied())
                        .collect();
                    return scatter(&mut scores, &order, &logits);
                }
                let mut order = Vec::with_capacity(tails.len());
                for (prefix, indices) in &groups {
                    worker.prefix(prefix.get_ids())?;
                    for batch in indices.chunks(self.batch_size) {
                        worker.send(&batch_tails(batch))?;
                    }
                    order.extend_from_slice(indices);
                }
                scatter(&mut scores, &order, &worker.receive(order.len())?)
            })?;
            return Ok(pool(scores, &extra_owners));
        }
        for (prefix, indices) in groups {
            let prefix = prefix.get_ids();
            let batches = indices
                .chunks(self.batch_size)
                .map(|batch| (batch, batch_tails(batch)));
            match &mut self.backend {
                Backend::Cpu(session) => {
                    for (batch, tails) in batches {
                        let width = prefix.len() + tails.last().unwrap().len();
                        let shape = [batch.len(), width];
                        let mut ids = vec![i64::from(self.pad); batch.len() * width];
                        let mut mask = vec![0_i64; ids.len()];
                        for (row, tail) in tails.iter().enumerate() {
                            for (col, &id) in prefix.iter().chain(*tail).enumerate() {
                                ids[row * width + col] = i64::from(id);
                                mask[row * width + col] = 1;
                            }
                        }
                        let tensor =
                            |v: Vec<i64>| Tensor::from_array((shape, v)).map_err(inference_error);
                        let out = session
                            .run(ort::inputs!["input_ids" => tensor(ids)?, "attention_mask" => tensor(mask)?])
                            .map_err(inference_error)?;
                        let (dims, logits) = out
                            .get("decision_logits")
                            .ok_or_else(|| inference_error("missing Yuanbao decision logits"))?
                            .try_extract_tensor::<f32>()
                            .map_err(inference_error)?;
                        if **dims != [batch.len() as i64, 2] {
                            return Err(inference_error("invalid Yuanbao output shape"));
                        }
                        scatter(&mut scores, batch, logits)?;
                    }
                }
                Backend::Ggml(mps) => mps.run(|worker| {
                    worker.prefix(prefix)?;
                    if worker.grouped {
                        for (_, tails) in batches {
                            worker.send(&tails)?;
                        }
                        return scatter(&mut scores, &indices, &worker.receive(indices.len())?);
                    }
                    let mut pending: Option<&[usize]> = None;
                    for (batch, tails) in batches {
                        worker.send(&tails)?;
                        if let Some(previous) = pending.replace(batch) {
                            scatter(&mut scores, previous, &worker.receive(previous.len())?)?;
                        }
                    }
                    if let Some(last) = pending {
                        scatter(&mut scores, last, &worker.receive(last.len())?)?;
                    }
                    Ok(())
                })?,
            }
        }
        Ok(pool(scores, &extra_owners))
    }
}

fn fixed_prefix(instruction: &str) -> String {
    format!("{PREFIX}<Instruct>: {instruction}\n\n")
}

fn query_prefix(query: &str) -> String {
    format!("<Query>: {query}\n\n<Document")
}

fn prefix_text(instruction: &str, query: &str) -> String {
    let mut text = fixed_prefix(instruction);
    text.push_str(&query_prefix(query));
    text
}

fn encode_prefix(tokenizer: &Tokenizer, instruction: &str, query: &str) -> Result<Encoding> {
    tokenizer
        .encode(prefix_text(instruction, query), false)
        .map_err(inference_error)
}

pub(super) fn scatter(scores: &mut [f32], indices: &[usize], logits: &[f32]) -> Result<()> {
    if logits.len() != indices.len() * 2 || logits.iter().any(|v| !v.is_finite()) {
        return Err(inference_error(
            "expected finite [no, yes] logits per candidate",
        ));
    }
    for (&i, pair) in indices.iter().zip(logits.chunks_exact(2)) {
        scores[i] = pair[1] - pair[0];
    }
    Ok(())
}

#[cfg(test)]
mod tests;
