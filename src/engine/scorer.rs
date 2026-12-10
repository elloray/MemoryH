use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::rerank::CrossEncoder;
use super::{RerankAdapter, RerankBatch, adapters, yuanbao};
use crate::Result;
use crate::inference::inference_error;
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Duration;

pub(super) enum Reranker {
    MiniLm(Box<CrossEncoder>),
    Yuanbao(Box<yuanbao::Yuanbao>),
}

pub(super) enum Scorer {
    Local(Rankers),
    Adapter(Arc<dyn RerankAdapter>, String),
}
#[derive(Default)]
pub(super) struct ScoreStats {
    pub(super) elapsed: Duration,
    pub(super) pairs: usize,
    pub(super) extra_windows: usize,
}
/// A query-local memo. Exact rendered input includes attached neighbours and as-of dates.
#[derive(Default)]
pub(super) struct ScoreMemo {
    // Intern exact model inputs once so additional subquestions and hops do not
    // retain extra copies of a long passage. Keywords affect windowed inputs.
    texts: HashMap<String, usize>,
    keywords: HashMap<Vec<String>, usize>,
    scores: HashMap<(usize, usize, Option<usize>), f32>,
}

impl ScoreMemo {
    fn text(&mut self, text: &str) -> usize {
        if let Some(&id) = self.texts.get(text) {
            return id;
        }
        let id = self.texts.len();
        self.texts.insert(text.to_owned(), id);
        id
    }
    fn keywords(&mut self, words: &[String]) -> usize {
        if let Some(&id) = self.keywords.get(words) {
            return id;
        }
        let id = self.keywords.len();
        self.keywords.insert(words.to_vec(), id);
        id
    }
}

impl Scorer {
    pub(super) fn score_timed<'a>(
        &self,
        pairs: &[(&str, usize)],
        document: impl Fn(usize) -> &'a str,
        cache: Option<(&yuanbao::TokenCache, &[Option<yuanbao::DocKey>])>,
        keywords: &[String],
        stats: &mut ScoreStats,
        memo: &mut ScoreMemo,
    ) -> Result<Vec<f32>> {
        let start = Instant::now();
        let mut missing = Vec::new();
        let mut slots = HashMap::new();
        let mut docs = vec![None; pairs.iter().map(|p| p.1 + 1).max().unwrap_or(0)];
        let mut output = Vec::with_capacity(pairs.len());
        let mut destinations = Vec::new();
        let window_terms = memo.keywords(keywords);
        for &(q, i) in pairs {
            let text = *docs[i].get_or_insert_with(|| document(i));
            let mut key = (memo.text(q), memo.text(text), None);
            if let Some(&score) = memo.scores.get(&key) {
                output.push(score);
                continue;
            }
            key.2 = Some(window_terms);
            if let Some(&score) = memo.scores.get(&key) {
                output.push(score);
            } else {
                let slot = *slots.entry(key).or_insert_with(|| {
                    missing.push((q, i));
                    missing.len() - 1
                });
                destinations.push((output.len(), slot));
                output.push(0.);
            }
        }
        let lanes = match self {
            Self::Local(local) => local.slots.len(),
            Self::Adapter(a, _) => a.concurrency().clamp(1, 64),
        };
        let usable = (missing.len() / 8).clamp(1, lanes);
        let chunk = missing.len().div_ceil(usable).max(1);
        let waves: Result<Vec<_>> = missing
            .par_chunks(chunk)
            .map(|pairs| {
                let document = |i: usize| docs[i].expect("submitted document");
                let mut work = ScoreStats::default();
                let whole_documents = std::cell::Cell::default();
                let scores = match self {
                    Self::Local(local) => local.score_timed(
                        pairs,
                        document,
                        cache,
                        keywords,
                        &mut work,
                        &whole_documents,
                    )?,
                    Self::Adapter(adapter, instruction) => {
                        let extra_windows = std::cell::Cell::new(0);
                        let mut scores = adapter.score_batch(
                            instruction,
                            RerankBatch {
                                pairs,
                                document: &document,
                                cache,
                                keywords,
                                extra_windows: &extra_windows,
                                whole_documents: &whole_documents,
                            },
                            adapters::TIMEOUT,
                        )?;
                        if let Some(calibration) = adapter.calibration() {
                            for score in &mut scores {
                                *score = calibration.apply(*score)?;
                            }
                        }
                        work.extra_windows = extra_windows.get();
                        scores
                    }
                };
                if scores.len() != pairs.len() || scores.iter().any(|s| !s.is_finite()) {
                    return Err(inference_error("invalid rerank scores"));
                }
                let mut whole = whole_documents.into_inner();
                if whole.is_empty() {
                    whole.resize(pairs.len(), false);
                }
                Ok((scores, work.extra_windows, whole))
            })
            .collect();
        let mut scored = Vec::with_capacity(missing.len());
        let mut whole = Vec::with_capacity(missing.len());
        for (scores, windows, inputs) in waves? {
            whole.extend(inputs);
            scored.extend(scores);
            stats.extra_windows += windows;
        }
        stats.elapsed += start.elapsed();
        stats.pairs += scored.len();
        for (i, slot) in destinations {
            output[i] = scored[slot];
        }
        for (mut key, slot) in slots {
            if whole[slot] {
                key.2 = None;
            }
            memo.scores.insert(key, scored[slot]);
        }
        Ok(output)
    }
}
pub(super) struct Rankers {
    pub(super) local_gpu: bool,
    preparer: Option<yuanbao::Preparer>,
    slots: Vec<Mutex<Option<Reranker>>>,
    load: Box<dyn Fn() -> Result<Reranker> + Send + Sync>,
}

impl Rankers {
    pub(super) fn new(
        first: Reranker,
        load: impl Fn() -> Result<Reranker> + Send + Sync + 'static,
        n: usize,
    ) -> Self {
        let preparer = match &first {
            Reranker::Yuanbao(y) => Some(y.preparer()),
            _ => None,
        };
        let local_gpu = matches!(&first, Reranker::Yuanbao(y) if y.local_gpu());
        let mut slots = vec![Mutex::new(Some(first))];
        // All local GPU requests share the same device and its prefix KV cache.
        if !local_gpu {
            slots.resize_with(n, || Mutex::new(None));
        }
        Self {
            local_gpu,
            slots,
            preparer,
            load: Box::new(load),
        }
    }
    pub(super) fn score_timed<'a>(
        &self,
        pairs: &[(&str, usize)],
        document: impl Fn(usize) -> &'a str,
        cache: Option<(&yuanbao::TokenCache, &[Option<yuanbao::DocKey>])>,
        keywords: &[String],
        stats: &mut ScoreStats,
        whole_documents: &std::cell::Cell<Vec<bool>>,
    ) -> Result<Vec<f32>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let now = Instant::now();
        let prepared = self
            .preparer
            .as_ref()
            .map(|p| p.prepare(&p.instruction, keywords, pairs, &document, cache))
            .transpose()?;
        let mut slot = self
            .slots
            .iter()
            .find_map(|s| s.try_lock().ok())
            .unwrap_or_else(|| self.slots[0].lock().unwrap());
        if slot.is_none() {
            *slot = Some((self.load)()?);
        }
        whole_documents.set(prepared.as_ref().map_or_else(
            || vec![true; pairs.len()],
            |p| p.whole_documents(pairs.len()),
        ));
        let extra_windows = prepared.as_ref().map_or(0, |p| p.extra_owners.len());
        let scores = match slot.as_mut().unwrap() {
            Reranker::Yuanbao(model) => model.forward(prepared.unwrap())?,
            Reranker::MiniLm(model) => model.score(
                &pairs
                    .iter()
                    .map(|&(q, i)| (q, document(i)))
                    .collect::<Vec<_>>(),
            )?,
        };
        stats.elapsed += now.elapsed();
        stats.pairs += pairs.len();
        stats.extra_windows += extra_windows;
        Ok(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{ScoreCalibration, llm::ResourceKind};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn splits_one_wave_and_reuses_identical_pairs_across_hops() {
        struct Adapter(Arc<AtomicUsize>);
        impl RerankAdapter for Adapter {
            fn is_yuanbao(&self) -> bool {
                false
            }
            fn resource_kind(&self) -> ResourceKind {
                ResourceKind::RemoteApi
            }
            fn calibration(&self) -> Option<ScoreCalibration> {
                Some(ScoreCalibration::Probability)
            }
            fn concurrency(&self) -> usize {
                2
            }
            fn score(&self, _: &str, pairs: &[(&str, &str)], _: Duration) -> Result<Vec<f32>> {
                self.0.fetch_add(1, Ordering::Relaxed);
                assert!(pairs.len() <= 8);
                Ok(pairs
                    .iter()
                    .map(|(_, d)| if *d == "15" { 0.99 } else { 0.25 })
                    .collect())
            }
        }
        let count = Arc::new(AtomicUsize::new(0));
        let scorer = Scorer::Adapter(Arc::new(Adapter(count.clone())), String::new());
        let docs: Vec<_> = (0..16).map(|i| i.to_string()).collect();
        let mut memo = ScoreMemo::default();
        let mut stats = ScoreStats::default();
        let pairs: Vec<_> = (0..16).chain([15, 2]).map(|i| ("query", i)).collect();
        let first = scorer
            .score_timed(&pairs, |i| &docs[i], None, &[], &mut stats, &mut memo)
            .unwrap();
        assert_eq!(count.load(Ordering::Relaxed), 2);
        assert!(first[15] > 4.5 && first[0] < 0. && first[16] == first[15]);
        let cached = scorer
            .score_timed(
                &[("query", 15)],
                |i| &docs[i],
                None,
                &["new planner keyword".into()],
                &mut stats,
                &mut memo,
            )
            .unwrap();
        assert_eq!(cached, [first[15]]);
        assert_eq!(stats.pairs, 16);
        assert_eq!(count.load(Ordering::Relaxed), 2);
    }
}
