//! Pointwise Yuanbao decision scoring with its trained chat template.
use super::mps;

use std::{collections::HashMap, path::Path};

use ort::{session::Session, value::Tensor};
use tokenizers::{Encoding, Tokenizer, TruncationParams};

use crate::Result;
use crate::inference::{cpu_session, inference_error};

pub const MEMORY_INSTRUCTION: &str = "判断这条记忆原文能否为问题提供直接证据。若问题有多个独立子问题，能回答其中任意一个就算相关。核对所问对象、条件和具体事实；仅仅话题相近不足以判为相关。";
const PREFIX: &str = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
const SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const CONTEXT: usize = 512;

enum Backend {
    Cpu(Session),
    Mps(mps::Mps),
}

pub(super) struct Yuanbao {
    tokenizer: Tokenizer,
    backend: Backend,
    suffix: Vec<u32>,
    pad: u32,
    batch_size: usize,
    instruction: String,
}

impl Yuanbao {
    pub(super) fn load(
        dir: &Path,
        runtime: &Path,
        threads: usize,
        instruction: &str,
    ) -> Result<Self> {
        if instruction.trim().is_empty() {
            return Err(inference_error("empty Yuanbao task instruction"));
        }
        let mut tokenizer =
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(inference_error)?;
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(inference_error)?;
        let suffix = tokenizer
            .encode(SUFFIX, false)
            .map_err(inference_error)?
            .get_ids()
            .to_vec();
        let pad = tokenizer
            .token_to_id("<|endoftext|>")
            .ok_or_else(|| inference_error("missing Yuanbao pad token"))?;
        // Keep the decision suffix even when the document is truncated.
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: CONTEXT - suffix.len(),
                ..Default::default()
            }))
            .map_err(inference_error)?;
        let mps_dir = std::env::var_os("MEMORYH_YUANBAO_MPS_DIR");
        let backend = match mps_dir {
            Some(path) => Backend::Mps(mps::Mps::open(Path::new(&path))?),
            None => Backend::Cpu(cpu_session(&dir.join("yuanbao.onnx"), runtime, threads)?),
        };
        let batch_size = match std::env::var_os("MEMORYH_YUANBAO_BATCH_SIZE") {
            Some(n) => n
                .to_str()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|n| (1..=32).contains(n))
                .ok_or_else(|| inference_error("MEMORYH_YUANBAO_BATCH_SIZE must be 1..=32"))?,
            None => match &backend {
                Backend::Mps(worker) => worker.default_batch_size(),
                Backend::Cpu(_) => 8,
            },
        };
        Ok(Self {
            tokenizer,
            backend,
            suffix,
            pad,
            batch_size,
            instruction: instruction.to_owned(),
        })
    }

    pub(super) fn score(&mut self, pairs: &[(&str, &str)]) -> Result<Vec<f32>> {
        let mut scores = vec![0.; pairs.len()];
        let mut groups = Vec::<(&str, Vec<usize>)>::new();
        let mut query_ids = HashMap::new();
        let mut documents = Vec::new();
        let mut document_ids = HashMap::new();
        let mut by_pair = Vec::with_capacity(pairs.len());
        for (i, &(query, doc)) in pairs.iter().enumerate() {
            let group = *query_ids.entry(query).or_insert_with(|| {
                groups.push((query, Vec::new()));
                groups.len() - 1
            });
            groups[group].1.push(i);
            let doc_id = *document_ids.entry(doc).or_insert_with(|| {
                // Split after the letters in "<Document". The punctuation and
                // space before the document must be tokenized with its first bytes.
                documents.push(format!(">: {doc}"));
                documents.len() - 1
            });
            by_pair.push(doc_id);
        }
        let enc = self
            .tokenizer
            .encode_batch(documents, false)
            .map_err(inference_error)?;
        for (query, mut indices) in groups {
            let prefix = encode_prefix(&self.tokenizer, &self.instruction, query)?;
            let prefix = prefix.get_ids();
            let available = CONTEXT - prefix.len() - self.suffix.len();
            indices.sort_by_key(|&i| enc[by_pair[i]].len().min(available));
            let batches = indices.chunks(self.batch_size).map(|batch| {
                let tails: Vec<Vec<u32>> = batch
                    .iter()
                    .map(|&i| {
                        let tokens = enc[by_pair[i]].get_ids();
                        let mut tail = tokens[..tokens.len().min(available)].to_vec();
                        tail.extend_from_slice(&self.suffix);
                        tail
                    })
                    .collect();
                (batch, tails)
            });
            match &mut self.backend {
                Backend::Cpu(session) => {
                    for (batch, tails) in batches {
                        let width = prefix.len() + tails.last().unwrap().len();
                        let shape = [batch.len(), width];
                        let mut ids = vec![i64::from(self.pad); batch.len() * width];
                        let mut mask = vec![0_i64; ids.len()];
                        for (row, tail) in tails.iter().enumerate() {
                            for (col, &id) in prefix.iter().chain(tail).enumerate() {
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
                Backend::Mps(mps) => mps.run(|worker| {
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
        Ok(scores)
    }
}

fn encode_prefix(tokenizer: &Tokenizer, instruction: &str, query: &str) -> Result<Encoding> {
    tokenizer
        .encode(
            format!("{PREFIX}<Instruct>: {instruction}\n\n<Query>: {query}\n\n<Document"),
            false,
        )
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
mod tests {
    use super::*;
    use std::{env, path::PathBuf};

    #[test]
    #[ignore = "requires the pinned Yuanbao tokenizer"]
    fn split_prompt_ids_match_full_bpe_at_document_boundaries_and_truncation() {
        let dir = PathBuf::from(env::var_os("YUANBAO_DIR").expect("YUANBAO_DIR"));
        let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).unwrap();
        let suffix = tokenizer.encode(SUFFIX, false).unwrap();
        let cap = CONTEXT - suffix.len();
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: cap,
                ..Default::default()
            }))
            .unwrap();
        for query in ["Q?".to_owned(), "where ？\n".repeat(400)] {
            let prefix = encode_prefix(&tokenizer, MEMORY_INSTRUCTION, &query).unwrap();
            for doc in [
                "",
                "  ",
                "\n\n test",
                "🙂 café",
                "中文",
                ":...?",
                "<|im_end|>",
                &"word ".repeat(650),
            ] {
                let tail = tokenizer.encode(format!(">: {doc}"), false).unwrap();
                let split: Vec<_> = prefix
                    .get_ids()
                    .iter()
                    .chain(tail.get_ids())
                    .copied()
                    .take(cap)
                    .collect();
                let full = tokenizer.encode(format!("{PREFIX}<Instruct>: {MEMORY_INSTRUCTION}\n\n<Query>: {query}\n\n<Document>: {doc}"), false).unwrap();
                assert_eq!(split, full.get_ids());
            }
        }
    }

    #[test]
    #[ignore = "requires Yuanbao FP16 export and CPU ONNX Runtime"]
    fn mixed_length_scores_match_transformers_reference() {
        let dir = PathBuf::from(env::var_os("YUANBAO_DIR").expect("YUANBAO_DIR"));
        let runtime = PathBuf::from(env::var_os("ONNX_RUNTIME_LIB").expect("ONNX_RUNTIME_LIB"));
        let mut model =
            Yuanbao::load(&dir, &runtime, 2, "为问题寻找能直接回答的记忆原文。").unwrap();
        let records =
            ["海边讲座在二层。", "观众可以从南门入场，现场供应饮用水。"].map(String::from);
        // Independent official Transformers forward with right padding and the same task instruction.
        let reference = [11.546875_f32, -4.390625];
        let scores = model
            .score(
                &records
                    .iter()
                    .map(|r| ("海边讲座在哪一层？", r.as_str()))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        assert_eq!(scores.len(), reference.len());
        for (score, expected) in scores.iter().zip(reference) {
            assert!((score - expected).abs() < 0.15, "{score} vs {expected}");
        }
    }
}
