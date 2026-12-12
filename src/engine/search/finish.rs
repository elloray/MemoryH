//! Turn ranked evidence into original records or source-backed hybrid blocks.
use super::*;

impl Search<'_> {
    pub(super) fn finish(
        mut self,
        candidates: Candidates,
        ranking: Ranking,
        start: Instant,
        hop_retrieval: Duration,
    ) -> Result<SearchProfile> {
        let Candidates {
            mut pool,
            mut records,
            expansion,
            mut rollups,
            ..
        } = candidates;
        let mut groups = expansion.groups;
        let Ranking {
            mut order,
            direct,
            aspects,
            mut chain,
            ..
        } = ranking;
        let plan = self.plan;
        let context = self.read.context;
        let mode = self.profile.evidence_mode;
        let k = self.k;
        let rerank_queries = self.rerank_queries;
        let mut bridge_read = Duration::ZERO;
        if plan.intent == QueryIntent::Lookup {
            let heads = self.read.heads;
            let extra = evidence::lookup_bridges(&mut order, &records, heads, &direct, &aspects, k);
            if !extra.is_empty() {
                let read = Instant::now();
                records.extend(self.engine.store.recalled_records(&extra)?);
                bridge_read = read.elapsed();
                self.profile.recall += bridge_read;
                self.profile.neighbor_candidates += extra.len();
                pool.ids.extend(extra);
            }
        }
        if chain.len() > 1 {
            // Preserve both endpoints on small Top-K requests, then the intervening sources.
            let last = chain.pop().unwrap();
            chain.insert(1, last);
            for (pos, &id) in chain.iter().enumerate() {
                let at = order.iter().position(|i| *i == id).unwrap();
                order[pos..=at].rotate_right(1);
            }
        } else {
            chain.clear();
        }
        let mut relevance = effective_scores(&direct, &aspects);
        relevance.resize(records.len(), f32::NEG_INFINITY);
        order.retain(|&i| groups.contains_key(&pool.ids[i]) || context.visible(&records[i]));
        if mode == EvidenceMode::OriginalsOnly && !rollups.is_empty() {
            let since = Instant::now();
            let missing = evidence::missing_rollup_originals(&rollups, &pool.ids, &relevance);
            if !missing.is_empty() {
                // Only winning cards need a materialized representative for clusters
                // with no original in the scoring pool. These incur zero new model pairs.
                for r in self.engine.store.recalled_records(&missing)? {
                    if context.visible(&r) {
                        pool.ids.push(r.memory.id.clone());
                        records.push(r);
                        relevance.push(f32::NEG_INFINITY);
                    }
                }
            }
            let elapsed = since.elapsed();
            self.profile.recall += elapsed;
            bridge_read += elapsed;
        }
        let total_candidates = order.len();
        order =
            evidence::select_with_rollups(order, &pool.ids, &groups, &rollups, &relevance, mode);
        if mode == EvidenceMode::Hybrid {
            distilled::merge_winning_pages(&mut order, &mut records, &mut rollups, &relevance)?;
        }
        for (id, card) in rollups {
            groups.insert(id, card.sources);
        }

        let first_aspect = usize::from(plan.intent == QueryIntent::Recommendation);
        let protected = evidence::reserve_aspects(
            &mut order,
            &aspects[first_aspect..rerank_queries - 1],
            k,
            &chain,
            &pool.ids,
            &groups,
        );
        // A "how many days between" lookup needs both dated operands. Only apply
        // the quantity fallback to a plain lookup with no bridge or subquestions.
        let pack = plan.intent == QueryIntent::Inventory
            || (plan.intent == QueryIntent::Lookup
                && self.aggregate
                && !plan.bridge_needed
                && rerank_queries == 1);
        let core_anchors = if pack {
            evidence::pack_anchors(
                &mut order,
                &records,
                &relevance,
                &self.profile.inventory_facts,
                &protected,
                k,
            )
        } else {
            0
        };

        let delivery_start = Instant::now();
        let delivery_blocks = delivery::Delivery {
            core_anchors,
            heads: self.read.heads,
            source_heads: self.read.source_heads,
            context,
            sources: &groups,
            budget: self.engine.models.delivery_tokens,
            tokenizer: self.engine.models.card_tokenizer.as_ref(),
        }
        .build(
            &records,
            &order[..order.len().min(k)],
            |ids| self.engine.store.recalled_records(ids),
            self.question,
            &plan.keywords,
        )?;
        let delivery_time = delivery_start.elapsed();
        let ranked_ids = order
            .iter()
            .map(|&i| std::mem::take(&mut pool.ids[i]))
            .collect();
        // Move the selected originals without cloning potentially long session bodies.
        let mut records: Vec<_> = records.into_iter().map(Some).collect();
        let records: Vec<Record> = order
            .into_iter()
            .take(k)
            .map(|i| records[i].take().unwrap())
            .collect();
        Ok(SearchProfile {
            summary_sources: groups.into_iter().collect(),
            records,
            delivery_blocks,
            delivery_time,
            ranked_ids,
            variants: plan.variants,
            bm25_keywords: plan.keywords,
            candidate_count: total_candidates,
            scored_pairs: self.scoring.pairs,
            extra_window_pairs: self.scoring.extra_windows,
            recall_lanes: pool.lanes,
            vector: pool.vector_time,
            recomputed_vectors: pool.recomputed_vectors,
            recompute_time: pool.recompute_time,
            rerank: start.elapsed().saturating_sub(
                bridge_read + self.profile.follow_up_time + hop_retrieval + delivery_time,
            ),
            model_scoring: self.scoring.elapsed,
            ..self.profile
        })
    }
}
