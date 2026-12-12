//! One pinned query, from speculative whole-question work through delivery.
//! All stages share the same visibility rules, score memo and profiling counters.
mod finish;
mod follow_up;
mod rerank;

use super::*;
use crate::retrieval::RecallPool;

struct Search<'a> {
    engine: &'a MemoryEngine,
    read: &'a distilled::ReadSnapshot<'a>,
    question: &'a str,
    asked: String,
    plan: splitter::Plan,
    k: usize,
    rerank_queries: usize,
    aggregate: bool,
    profile: SearchProfile,
    scoring: ScoreStats,
    memo: scorer::ScoreMemo,
}

/// IDs and records have identical indices. New hops append to this ordering.
struct Candidates {
    pool: RecallPool,
    records: Vec<Record>,
    expansion: distilled::Expansion,
    rollups: HashMap<String, distilled::Rollup>,
    probe_scores: Option<HashMap<String, f32>>,
}

struct Ranking {
    order: Vec<usize>,
    direct: Vec<f32>,
    aspects: Vec<Vec<f32>>,
    chain: Vec<usize>,
    snippets: Vec<hop::Evidence>,
}

impl Ranking {
    fn reorder(&mut self, candidates: &Candidates, k: usize) -> Vec<f32> {
        let pool = &candidates.pool;
        self.order = evidence::evidence_order(
            &self.direct,
            &self.aspects,
            std::mem::take(&mut self.order),
            &fusion_scores(&pool.ids, &pool.lanes),
        );
        let relevance = effective_scores(&self.direct, &self.aspects);
        evidence::diversify(&mut self.order, &candidates.records, &relevance, k);
        evidence::retain_channel_winners(&mut self.order, &pool.ids, &pool.lanes[0], &relevance, k);
        relevance
    }
}

pub(super) fn run(
    engine: &MemoryEngine,
    read: &distilled::ReadSnapshot<'_>,
    question: &str,
    k: Option<usize>,
    mode: EvidenceMode,
) -> Result<SearchProfile> {
    let context = read.context;
    let encode_whole = || {
        let now = Instant::now();
        engine
            .models
            .encoder
            .embed_queries(&[question.to_owned()])
            .map(|v| (v, now.elapsed()))
    };
    let mut scoring = ScoreStats::default();
    let mut memo = scorer::ScoreMemo::default();
    let asked_k = k.unwrap_or(TOP_K);
    let ((planned, split), encoded, probe) = std::thread::scope(|scope| {
        let task = scope.spawn(|| {
            let now = Instant::now();
            let plan = engine.models.splitter.plan(question, context.question_date);
            (plan, now.elapsed())
        });
        let encoded = encode_whole();
        let probe = if engine.models.yuanbao
            && mode == EvidenceMode::OriginalsOnly
            && asked_k <= probe::SIZE
            && engine.models.main_budget.initial >= probe::SIZE
            && !aggregate_question(question)
            && !task.is_finished()
            && let Ok((vectors, _)) = &encoded
        {
            probe::Probe::run(engine, read, question, &vectors[0], &mut scoring, &mut memo)
                .map(Some)
        } else {
            Ok(None)
        };
        (task.join().expect("splitter panicked"), encoded, probe)
    });
    let mut plan = match planned {
        Ok(plan) => plan,
        Err(error) => {
            return probe::planner_fallback(
                engine,
                read,
                question,
                asked_k,
                probe::WholeQuestionWork {
                    vector: encoded
                        .as_ref()
                        .ok()
                        .and_then(|(v, _)| v.first())
                        .map(Vec::as_slice),
                    probe: probe.ok().flatten(),
                    scoring,
                    memo,
                },
                SearchProfile {
                    evidence_mode: mode,
                    split,
                    encode: encoded.as_ref().map_or(Duration::ZERO, |(_, t)| *t),
                    planner_fallback: Some(error.to_string()),
                    distilled_through_revision: read.side.through_revision,
                    ..Default::default()
                },
            );
        }
    };
    let (mut vectors, mut encode) = encoded?;
    // A failed speculative attempt can still succeed on the authoritative plan.
    let probe = probe.ok().flatten();
    let probe_recall = probe.as_ref().map_or(Duration::ZERO, |p| p.recall);
    let probe_pairs = scoring.pairs;
    let probe = probe.filter(|p| p.covers(question, &plan, asked_k, engine.models.confidence));
    let probe_accepted = probe.is_some();
    let inventory_view = plan.inventory_recall_view();
    let variants = &mut plan.variants;
    if plan.intent == QueryIntent::Recommendation {
        let angle = if question
            .chars()
            .any(|c| ('\u{3400}'..='\u{9fff}').contains(&c))
        {
            "用户已经拥有的设备、习惯或偏好，哪些能让这个建议更有针对性？"
        } else {
            "Which devices, habits or preferences the user already has would make this advice more useful?"
        };
        variants.insert(1, format!("{question}\n{angle}"));
    }
    let rerank_queries = variants.len();
    variants.extend(inventory_view);
    let k = k.unwrap_or(if plan.intent == QueryIntent::Inventory {
        5
    } else {
        TOP_K
    });
    let now = Instant::now();
    vectors.extend(engine.models.encoder.embed_queries(&variants[1..])?);
    encode += now.elapsed();

    let mut search = Search {
        engine,
        read,
        question,
        asked: context.query(question),
        k,
        aggregate: plan.intent == QueryIntent::Inventory || aggregate_question(question),
        rerank_queries,
        profile: SearchProfile {
            evidence_mode: mode,
            distilled_through_revision: read.side.through_revision,
            intent: plan.intent,
            split,
            encode,
            probe_accepted,
            probe_pairs,
            recall: probe_recall,
            ..Default::default()
        },
        plan,
        scoring,
        memo,
    };
    let mut candidates = search.recall(&vectors, probe)?;
    drop(vectors);
    let start = Instant::now();
    let mut ranking = search.rerank(&candidates)?;
    let hop_retrieval = search.follow_up(&mut candidates, &mut ranking);
    search.finish(candidates, ranking, start, hop_retrieval)
}

impl Search<'_> {
    fn recall(&mut self, vectors: &[Vec<f32>], probe: Option<probe::Probe>) -> Result<Candidates> {
        let plan = &self.plan;
        let variants = &plan.variants;
        let question = self.question;
        let read = self.read;
        let start = Instant::now();
        let lexical = std::iter::once(question)
            .chain(plan.keywords.iter().map(String::as_str))
            .collect::<Vec<_>>()
            .join(" ");
        let queries: Vec<_> = variants
            .iter()
            .enumerate()
            .map(|(i, v)| Query {
                text: if i == 0 { &lexical } else { v },
                embedding: vectors.get(i).map(Vec::as_slice),
            })
            .collect();
        let mut probe_scores = None;
        let (mut pool, mut expansion) = if let Some(p) = probe {
            let (pool, scores) = p.into_scores();
            self.profile.direct_pairs = scores.len();
            self.profile.lookup_pairs_skipped = pool
                .ids
                .len()
                .min(self.engine.models.main_budget.ceiling)
                .saturating_sub(self.profile.direct_pairs);
            probe_scores = Some(scores);
            (pool, distilled::Expansion::default())
        } else {
            read.recall(&queries, plan.intent, distilled::Stage::First)?
        };
        let rollup_start = Instant::now();
        let rollups = self.rollups(&mut expansion)?;
        self.profile.rollup_time = rollup_start.elapsed();
        let original_count = pool.ids.len();
        if !self.profile.probe_accepted {
            let count = self.k.clamp(4, 12);
            for lane in &pool.lanes {
                for hit in lane
                    .vector
                    .iter()
                    .take(count)
                    .chain(lane.keyword.iter().take(count))
                {
                    pool.ids.extend(read.neighbors(&hit.id).map(str::to_owned));
                }
            }
            pool.ids.sort_unstable();
            pool.ids.dedup();
            self.profile.neighbor_candidates = pool.ids.len() - original_count;
        }
        pool.ids.extend(expansion.priority.iter().cloned());
        pool.ids.sort_unstable();
        pool.ids.dedup();
        let records = read.materialize(&mut pool, &expansion)?;
        self.profile.recall += start.elapsed();
        Ok(Candidates {
            pool,
            records,
            expansion,
            rollups,
            probe_scores,
        })
    }

    fn rollups(
        &self,
        expansion: &mut distilled::Expansion,
    ) -> Result<HashMap<String, distilled::Rollup>> {
        let Some(tokens) = &self.engine.models.card_tokenizer else {
            return Ok(HashMap::new());
        };
        let guaranteed = tokens.guaranteed_budget(&self.asked);
        let mut budget = None;
        self.read.side.rollups(
            &self.read.as_of(),
            expansion,
            self.question,
            self.plan.intent,
            |body, bound| {
                if bound.is_some_and(|n| n + 3 <= guaranteed) {
                    return Ok(true);
                }
                let limit = match budget {
                    Some(n) => n,
                    None => {
                        let n = tokens.budget(&self.asked)?;
                        budget = Some(n);
                        n
                    }
                };
                tokens.fits(body, limit, bound)
            },
        )
    }
}
