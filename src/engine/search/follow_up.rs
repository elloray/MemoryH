//! Preserve the original candidate indices as each follow-up extends the pool.
use super::*;

impl Search<'_> {
    pub(super) fn seed_follow_up<'a>(
        &self,
        candidates: &Candidates,
        ranking: &mut Ranking,
        relevance: &[f32],
        document: impl Fn(usize) -> &'a str,
    ) {
        let Candidates {
            records,
            pool,
            expansion,
            ..
        } = candidates;
        let groups = &expansion.groups;
        let Ranking {
            order,
            direct,
            aspects,
            ..
        } = ranking;
        let plan = &self.plan;
        if !self.profile.probe_accepted
            && self.engine.models.max_hops > 1
            && self.engine.models.yuanbao
            && let Some(&anchor) = order.first()
            && hop::needed(
                plan.intent,
                plan.bridge_needed,
                anchor,
                direct,
                aspects,
                &plan.keywords,
                &records[anchor].memory.body,
            )
        {
            let mut clues = Vec::new();
            if let Some((parent, children)) = order
                .iter()
                .take(4)
                .filter(|&&i| relevance[i] >= 0.)
                .find_map(|&i| groups.get_key_value(&records[i].memory.id))
            {
                clues.push(parent.clone());
                if let Some(source) = children.iter().max_by(|a, b| {
                    let score = |id: &String| {
                        pool.ids
                            .binary_search(id)
                            .map_or(f32::NEG_INFINITY, |i| relevance[i])
                    };
                    score(a).total_cmp(&score(b))
                }) {
                    clues.push(source.clone());
                }
            }
            ranking.snippets = hop::snippets(
                order,
                records,
                |i| document(i).into(),
                &clues,
                self.read.context,
            );
            ranking.chain.push(anchor);
        }
    }

    pub(super) fn follow_up(
        &mut self,
        candidates: &mut Candidates,
        ranking: &mut Ranking,
    ) -> Duration {
        if ranking.chain.is_empty() {
            return Duration::ZERO;
        }
        let mut retrieval = Duration::ZERO;
        let mut visited = BTreeSet::new();
        let mut snippets = std::mem::take(&mut ranking.snippets);
        for _ in 1..self.engine.models.max_hops {
            let since = Instant::now();
            let follow = self.engine.models.splitter.follow_up(
                self.question,
                &snippets,
                self.plan.bridge_needed,
            );
            self.profile.follow_up_time += since.elapsed();
            let follow = match follow {
                Ok(Some(f))
                    if visited.insert(
                        crate::retrieval::normalized_text(f.anchor.trim()).to_lowercase(),
                    ) =>
                {
                    f
                }
                Ok(_) => break,
                Err(e) => {
                    self.profile.hop2_error = Some(e.to_string());
                    break;
                }
            };
            let result = hop::HopSearch {
                store: self.engine,
                read: self.read,
                intent: self.plan.intent,
            }
            .run(&self.asked, follow, &candidates.records, &mut self.memo);
            let next = match result {
                Ok(next) => next,
                Err(e) => {
                    self.profile.hop2_error = Some(e.to_string());
                    break;
                }
            };
            retrieval += next.encode + next.recall;
            let start_aspect = ranking.aspects.len();
            self.append_hop(candidates, ranking, next);
            let Some(target) = hop::pin(
                &mut ranking.order,
                &ranking.chain,
                &ranking.aspects[start_aspect..],
            ) else {
                break;
            };
            ranking.chain.push(target);
            if self.profile.follow_up_hops + 1 < self.engine.models.max_hops {
                let mut frontier: Vec<_> = ranking.chain.iter().rev().copied().collect();
                frontier.extend(ranking.order.iter().copied());
                snippets = hop::snippets(
                    &frontier,
                    &candidates.records,
                    |i| {
                        let r = &candidates.records[i];
                        if candidates.expansion.groups.contains_key(&r.memory.id) {
                            evidence::summary_document(r).into()
                        } else {
                            self.read.context.document(r).into()
                        }
                    },
                    &[],
                    self.read.context,
                );
            }
        }
        retrieval
    }

    fn append_hop(
        &mut self,
        candidates: &mut Candidates,
        ranking: &mut Ranking,
        next: hop::Increment,
    ) {
        let Candidates {
            records,
            expansion,
            pool,
            ..
        } = candidates;
        let previous_count = records.len();
        self.profile.follow_up_hops += 1;
        self.profile.hop2_new_candidates += next.records.len();
        self.profile.hop2_pairs += next.scoring.pairs;
        self.profile.direct_pairs += next.direct.len();
        self.profile.encode += next.encode;
        self.profile.recall += next.recall;
        self.scoring.pairs += next.scoring.pairs;
        self.scoring.extra_windows += next.scoring.extra_windows;
        self.scoring.elapsed += next.scoring.elapsed;
        self.plan.variants.extend(next.queries.iter().cloned());
        self.profile.hop2_queries.extend(next.queries);
        expansion.groups.extend(next.groups);
        pool.vector_time += next.vector;
        pool.recomputed_vectors += next.recomputed_vectors;
        pool.recompute_time += next.recompute_time;
        pool.lanes.extend(next.lanes);
        pool.ids
            .extend(next.records.iter().map(|r| r.memory.id.clone()));
        records.extend(next.records);
        ranking.direct.extend(next.direct);
        for aspect in &mut ranking.aspects {
            aspect.resize(records.len(), f32::NEG_INFINITY);
        }
        ranking.aspects.extend(next.aspects);
        ranking.order.extend(previous_count..records.len());
        ranking.reorder(candidates, self.k);
    }
}
