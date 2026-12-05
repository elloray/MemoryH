use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::rerank::CrossEncoder;
use super::{RerankAdapter, RerankBatch, adapters, distilled, llm, yuanbao};
use crate::Result;
use crate::inference::inference_error;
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
impl Scorer {
    pub(super) fn score_timed<'a>(
        &self,
        pairs: &[(&str, usize)],
        document: impl Fn(usize) -> &'a str,
        cache: Option<(&yuanbao::TokenCache, &[Option<yuanbao::DocKey>])>,
        keywords: &[String],
        stats: &mut ScoreStats,
    ) -> Result<Vec<f32>> {
        match self {
            Self::Local(local) => local.score_timed(pairs, document, cache, keywords, stats),
            Self::Adapter(adapter, instruction) => {
                if pairs.is_empty() {
                    return Ok(vec![]);
                }
                let now = Instant::now();
                let _active = (adapter.resource_kind() == llm::ResourceKind::LocalGpu)
                    .then(|| distilled::ACTIVITY.enter());
                let extra_windows = std::cell::Cell::new(0);
                let scores = adapter.score_batch(
                    instruction,
                    RerankBatch {
                        pairs,
                        document: &document,
                        cache,
                        keywords,
                        extra_windows: &extra_windows,
                    },
                    adapters::TIMEOUT,
                )?;
                if scores.len() != pairs.len() || scores.iter().any(|s| !s.is_finite()) {
                    return Err(inference_error("invalid rerank scores"));
                }
                stats.elapsed += now.elapsed();
                stats.pairs += pairs.len();
                stats.extra_windows += extra_windows.get();
                Ok(scores)
            }
        }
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
        let _activity = matches!(slot.as_ref(),Some(Reranker::Yuanbao(y)) if y.local_gpu())
            .then(|| distilled::ACTIVITY.enter());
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
