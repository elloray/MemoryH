//! Coordinate neural refinement after lexical and vector recall have both run.
use super::{RecallHit, RecomputeOptions, dot};
use crate::Result;
use std::{collections::HashMap, sync::Arc, time::Instant};

#[derive(Default)]
pub(super) struct ScoredBatch<'a> {
    pub hits: Vec<Vec<RecallHit>>,
    /// SQ8 near-ties at the requested K, in priority order across query variants.
    pub uncertain: Vec<&'a str>,
}

#[derive(Clone, Copy)]
pub(super) struct Refinement<'a> {
    pub limit: usize,
    pub options: RecomputeOptions,
    pub changed: &'a im::HashSet<Arc<str>>,
}

impl Refinement<'_> {
    fn context_limit(self) -> usize {
        self.options
            .max_recompute
            .div_ceil(4)
            .min(4)
            .min(self.changed.len())
    }

    /// Keep a replacement for each potentially demoted stale hit. This is
    /// only scan slack: uncertainty must still be measured at the original K.
    pub fn scan_limit(self) -> usize {
        self.limit.saturating_add(self.context_limit())
    }

    fn requests<'a>(
        self,
        batch: &'a ScoredBatch<'_>,
        keywords: &'a [Vec<RecallHit>],
    ) -> Vec<&'a str> {
        let cap = self.context_limit();
        if cap == 0 || batch.hits.is_empty() {
            return batch.uncertain.clone();
        }
        let mut ids = Vec::new();
        // Inspect only this query's winners. Inherited keywords can recover a
        // row arbitrarily far outside its previous SQ8 band. Vector anchors
        // also cover semantic queries with no lexical overlap.
        let anchors = self.options.anchor_rank_limit.max(1).min(self.limit);
        let ranks = keywords.iter().map(Vec::len).max().unwrap_or(0).max(
            batch
                .hits
                .iter()
                .map(Vec::len)
                .max()
                .unwrap_or(0)
                .min(anchors),
        );
        'ranks: for rank in 0..ranks {
            let lexical = keywords.iter().filter_map(|lane| lane.get(rank));
            let semantic = batch
                .hits
                .iter()
                .filter_map(|lane| lane.get(rank).filter(|_| rank < anchors));
            for hit in lexical.chain(semantic) {
                let id = hit.id.as_str();
                if self.changed.contains(id) && !ids.contains(&id) {
                    ids.push(id);
                    if ids.len() == cap {
                        break 'ranks;
                    }
                }
            }
        }
        // Unused context slots belong to the normal SQ8 boundary. The list
        // from the scanner is already unique, so check only the short prefix.
        let reserved = ids.len();
        for &id in &batch.uncertain {
            if ids.len() == self.options.max_recompute {
                break;
            }
            if !ids[..reserved].contains(&id) {
                ids.push(id);
            }
        }
        ids
    }

    pub fn finish(
        self,
        mut batch: ScoredBatch<'_>,
        queries: &[&[f32]],
        keywords: &[Vec<RecallHit>],
        mut recompute: impl FnMut(&[&str]) -> Result<HashMap<String, Arc<Vec<f32>>>>,
    ) -> Result<(Vec<Vec<RecallHit>>, super::rows::RecomputeStats)> {
        let mut stats = super::rows::RecomputeStats::default();
        let ids = self.requests(&batch, keywords);
        if !ids.is_empty() {
            let now = Instant::now();
            let exact = recompute(&ids)?;
            stats.elapsed = now.elapsed();
            stats.recomputed = exact.len();
            for (lane, q) in batch.hits.iter_mut().zip(queries) {
                lane.retain(|hit| !exact.contains_key(&hit.id));
                lane.extend(exact.iter().map(|(id, vector)| RecallHit {
                    id: id.clone(),
                    score: f64::from(dot(q, vector)),
                }));
                lane.sort_unstable_by(|a, b| {
                    b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id))
                });
            }
        }
        for lane in &mut batch.hits {
            lane.truncate(self.limit);
        }
        Ok((batch.hits, stats))
    }
}
