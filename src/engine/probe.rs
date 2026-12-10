//! Whole-question work that can finish while the planner is generating a split.
use super::*;
use crate::retrieval::RecallPool;

pub(super) const SIZE: usize = 16;

pub(super) struct Probe {
    pub pool: RecallPool,
    records: Vec<Record>,
    scores: Vec<f32>,
    pub recall: Duration,
}

impl Probe {
    pub fn run(
        engine: &MemoryEngine,
        read: &distilled::ReadSnapshot,
        question: &str,
        vector: &[f32],
        scoring: &mut ScoreStats,
        memo: &mut scorer::ScoreMemo,
    ) -> Result<Self> {
        let start = Instant::now();
        let pool = read.recall_raw(&[Query {
            text: question,
            embedding: Some(vector),
        }])?;
        // When planning and ranking share the GPU, a candidate set that already
        // fits a single device wave gains no scheduling slot from a second forward.
        let min_candidates = if engine.models.gpu_ranker()
            && engine
                .models
                .splitter
                .router
                .adapter(llm::LlmRole::Plan)
                .resource_kind()
                == llm::ResourceKind::LocalGpu
        {
            SIZE.max(ggml::budgets()?.0)
        } else {
            SIZE
        };
        if pool.ids.len() <= min_candidates {
            return Ok(Self {
                records: Vec::new(),
                scores: Vec::new(),
                pool,
                recall: start.elapsed(),
            });
        }
        let order = gated_order(&pool.ids, &pool.lanes, true);
        let mut ids: Vec<_> = order
            .iter()
            .take(SIZE)
            .map(|&i| pool.ids[i].clone())
            .collect();
        ids.sort_unstable();
        let records = read.records(&ids, &Default::default())?;
        let recall = start.elapsed();
        let indices: Vec<_> = (0..records.len()).collect();
        let scores = score_originals(
            engine,
            read.context,
            question,
            &records,
            &indices,
            scoring,
            memo,
        )
        .unwrap_or_default();
        Ok(Self {
            records,
            scores,
            pool,
            recall,
        })
    }

    pub fn into_scores(self) -> (RecallPool, std::collections::HashMap<String, f32>) {
        (
            self.pool,
            self.records
                .into_iter()
                .zip(self.scores)
                .map(|(r, s)| (r.memory.id, s))
                .collect(),
        )
    }

    pub fn covers(&self, question: &str, plan: &splitter::Plan, k: usize, confidence: f32) -> bool {
        plan.intent == QueryIntent::Lookup
            && !plan.bridge_needed
            && plan.variants.len() == 1
            && self.records.len() >= k
            && self.records.iter().zip(&self.scores).any(|(r, &score)| {
                score >= confidence.max(4.5)
                    && lookup_covered(question, &plan.keywords, &r.memory.body)
            })
    }
}

fn score_originals(
    engine: &MemoryEngine,
    context: &QueryContext,
    question: &str,
    records: &[Record],
    indices: &[usize],
    scoring: &mut ScoreStats,
    memo: &mut scorer::ScoreMemo,
) -> Result<Vec<f32>> {
    let turns = evidence::turn_map(records);
    let mut keys = Vec::with_capacity(indices.len());
    let mut docs = Vec::with_capacity(indices.len());
    for &i in indices {
        let r = &records[i];
        let adjacent = evidence::neighbors(r, false, &turns);
        keys.push(yuanbao::DocKey::for_record(context, r, &adjacent));
        docs.push(evidence::passage(context, r, &adjacent));
    }
    let asked = context.query(question);
    let pairs: Vec<_> = (0..docs.len()).map(|i| (asked.as_str(), i)).collect();
    engine.models.reranker.score_timed(
        &pairs,
        |i| &docs[i],
        Some((&engine.token_cache, &keys)),
        &[],
        scoring,
        memo,
    )
}

pub(super) struct WholeQuestionWork<'a> {
    pub vector: Option<&'a [f32]>,
    pub probe: Option<Probe>,
    pub scoring: ScoreStats,
    pub memo: scorer::ScoreMemo,
}

/// Keep independent recall and scoring services available during a planner outage.
pub(super) fn planner_fallback(
    engine: &MemoryEngine,
    read: &distilled::ReadSnapshot,
    question: &str,
    k: usize,
    work: WholeQuestionWork<'_>,
    mut profile: SearchProfile,
) -> Result<SearchProfile> {
    let WholeQuestionWork {
        vector,
        probe,
        mut scoring,
        mut memo,
    } = work;
    let start = Instant::now();
    profile.probe_pairs = scoring.pairs;
    profile.probe_accepted = probe.as_ref().is_some_and(|p| !p.scores.is_empty());
    profile.variants = crate::query_variants(question)
        .into_iter()
        .map(str::to_owned)
        .collect();
    let queries: Vec<_> = profile
        .variants
        .iter()
        .enumerate()
        .map(|(i, text)| Query {
            text,
            embedding: if i == 0 { vector } else { None },
        })
        .collect();
    let recall = |queries: &[Query]| read.recall_raw(queries);
    let (mut pool, mut scores) = if let Some(probe) = probe {
        profile.recall = probe.recall;
        let (mut pool, scores) = probe.into_scores();
        if queries.len() > 1 {
            let other = recall(&queries[1..])?;
            pool.ids.extend(other.ids);
            pool.ids.sort_unstable();
            pool.ids.dedup();
            pool.lanes.extend(other.lanes);
            pool.vector_time += other.vector_time;
            pool.recomputed_vectors += other.recomputed_vectors;
            pool.recompute_time += other.recompute_time;
        }
        (pool, scores)
    } else {
        (recall(&queries)?, HashMap::new())
    };
    let ids = fusion_order(&pool.ids, &pool.lanes)
        .into_iter()
        .map(|i| pool.ids[i].clone())
        .collect::<Vec<_>>();
    let records = read.records(&ids, &Default::default())?;
    let visible: std::collections::HashSet<_> =
        records.iter().map(|r| r.memory.id.as_str()).collect();
    for lane in &mut pool.lanes {
        lane.vector.retain(|hit| visible.contains(hit.id.as_str()));
        lane.keyword.retain(|hit| visible.contains(hit.id.as_str()));
    }
    profile.candidate_count = records.len();
    profile.recall_lanes = pool.lanes;
    profile.vector = pool.vector_time;
    profile.recomputed_vectors = pool.recomputed_vectors;
    profile.recompute_time = pool.recompute_time;
    profile.recall += start.elapsed();

    let start = Instant::now();
    let limit = if engine.models.yuanbao {
        engine.models.main_budget.ceiling
    } else {
        records.len()
    };
    let remaining: Vec<_> = (0..records.len())
        .filter(|&i| !scores.contains_key(&records[i].memory.id))
        .take(limit.saturating_sub(scores.len()))
        .collect();
    profile.first_pass_rerank_calls =
        usize::from(profile.probe_pairs > 0) + usize::from(!remaining.is_empty());
    if !remaining.is_empty()
        && let Ok(additional) = score_originals(
            engine,
            read.context,
            question,
            &records,
            &remaining,
            &mut scoring,
            &mut memo,
        )
    {
        scores.extend(
            remaining
                .into_iter()
                .zip(additional)
                .map(|(i, s)| (records[i].memory.id.clone(), s)),
        );
    }
    // A stable sort preserves reciprocal-rank fusion for ties and unscored rows.
    let mut records = records;
    records.sort_by(|a, b| {
        let score = |r: &Record| {
            scores
                .get(&r.memory.id)
                .copied()
                .unwrap_or(f32::NEG_INFINITY)
        };
        score(b).total_cmp(&score(a))
    });
    profile.direct_pairs = scores.len();
    profile.scored_pairs = scoring.pairs;
    profile.extra_window_pairs = scoring.extra_windows;
    profile.model_scoring = scoring.elapsed;
    profile.rerank = start.elapsed();
    profile.ranked_ids = records.iter().map(|r| r.memory.id.clone()).collect();
    records.truncate(k);
    let start = Instant::now();
    profile.delivery_blocks = delivery::Delivery {
        core_anchors: 0,
        heads: read.heads,
        source_heads: read.source_heads,
        context: read.context,
        sources: &Default::default(),
        budget: engine.models.delivery_tokens,
        tokenizer: engine.models.card_tokenizer.as_ref(),
    }
    .build(
        &records,
        &(0..records.len()).collect::<Vec<_>>(),
        |ids| engine.store.recalled_records(ids),
        question,
        &[],
    )?;
    profile.delivery_time = start.elapsed();
    profile.records = records;
    Ok(profile)
}
