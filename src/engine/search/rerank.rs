//! First-pass admission, scoring waves and inventory selection.
use super::*;

struct Admission {
    coarse: Vec<usize>,
    probe: Option<Vec<usize>>,
    limit: usize,
    adaptive: bool,
}

impl Search<'_> {
    fn aspect_scopes(&self, candidates: &Candidates) -> Vec<Vec<usize>> {
        let Candidates {
            pool,
            rollups,
            expansion,
            ..
        } = candidates;
        let groups = &expansion.groups;
        let whole = &pool.lanes[0];
        let whole_head: BTreeSet<_> = whole
            .vector
            .iter()
            .take(8)
            .chain(whole.keyword.iter().take(8))
            .map(|h| h.id.as_str())
            .collect();
        let scopes: Vec<_> = pool.lanes[1..self.rerank_queries]
            .iter()
            .enumerate()
            .map(|(a, lane)| {
                let limit = self.engine.models.aspect_limit;
                let mut scope = aspect_candidates(&pool.ids, lane, &whole_head, limit);
                if pool.ids.len() > limit
                    && let Some(priority) = expansion.aspect_priority.get(a)
                {
                    prioritize_expansion(&mut scope, &pool.ids, priority, groups, limit);
                    scope.truncate(limit);
                }
                scope.retain(|&i| !rollups.contains_key(&pool.ids[i]));
                scope
            })
            .collect();
        scopes
    }

    fn admit(&self, candidates: &Candidates) -> Admission {
        let Candidates {
            pool,
            expansion,
            records,
            ..
        } = candidates;
        let groups = &expansion.groups;
        let candidate_count = records.len();
        let k = self.k;
        let plan = &self.plan;
        let limit = if self.engine.models.yuanbao {
            self.engine.models.main_budget.initial
        } else {
            candidate_count
        };
        const PROBE: usize = probe::SIZE;
        let single_lookup = self.engine.models.yuanbao
            && plan.intent == QueryIntent::Lookup
            && !plan.bridge_needed
            && self.rerank_queries == 1;
        let aggregate = self.aggregate;
        let adaptive = single_lookup && !aggregate && k <= limit;
        // A wider Top-K already needs the admitted wave. Test its scores before
        // expanding to the ceiling, without splitting 24 rows into 20 + 4.
        let short_probe = adaptive && k <= PROBE && candidate_count.min(limit) > PROBE;
        let mut coarse = if candidate_count > limit || short_probe {
            gated_order(&pool.ids, &pool.lanes, self.engine.models.yuanbao)
        } else {
            (0..candidate_count).collect()
        };
        let mut probe = short_probe.then(|| coarse.clone());
        if candidate_count > limit || short_probe {
            prioritize_expansion(&mut coarse, &pool.ids, &expansion.priority, groups, limit);
        }
        if let Some(probe) = &mut probe {
            let admitted: BTreeSet<_> = coarse.iter().take(limit).copied().collect();
            let mut first: Vec<_> = probe
                .iter()
                .copied()
                .filter(|i| {
                    admitted.contains(i) && !expansion.summaries.contains_key(&pool.ids[*i])
                })
                .take(k.max(PROBE / 2))
                .collect();
            prioritize_expansion(probe, &pool.ids, &expansion.priority, groups, PROBE);
            for &i in probe.iter() {
                if first.len() == PROBE {
                    break;
                }
                if admitted.contains(&i) && !first.contains(&i) {
                    first.push(i);
                }
            }
            *probe = first;
        }
        Admission {
            coarse,
            probe,
            limit,
            adaptive,
        }
    }

    pub(super) fn rerank(&mut self, candidates: &Candidates) -> Result<Ranking> {
        let Candidates {
            records,
            expansion,
            rollups,
            ..
        } = candidates;
        let groups = &expansion.groups;
        let context = self.read.context;
        let plan = &self.plan;
        let rerank_queries = self.rerank_queries;
        let scopes = self.aspect_scopes(candidates);
        let turns = evidence::turn_map(records);
        // Independently phrased questions need an attributable winner: a turn cannot
        // claim its neighbour's answer. Neighbours still enter recall as separate originals.
        let independent =
            plan.intent == QueryIntent::Lookup && !plan.bridge_needed && rerank_queries > 1;
        let adjacent: Vec<_> = records
            .iter()
            .map(|r| {
                if independent {
                    Vec::new()
                } else {
                    evidence::neighbors(r, plan.bridge_needed, &turns)
                }
            })
            .collect();
        let passages = vec![std::cell::OnceCell::<String>::new(); records.len()];
        let document = |i: usize| -> &str {
            let r = &records[i];
            if rollups.contains_key(&r.memory.id) {
                return &r.memory.body;
            }
            passages[i].get_or_init(|| {
                if groups.contains_key(&r.memory.id) {
                    evidence::summary_document(r)
                } else {
                    evidence::passage(context, r, &adjacent[i])
                }
            })
        };
        let document_keys = self.engine.models.yuanbao.then(|| {
            records
                .iter()
                .zip(&adjacent)
                .map(|(r, neighbors)| yuanbao::DocKey::for_record(context, r, neighbors))
                .collect::<Vec<_>>()
        });
        let start = Instant::now();
        let admission = self.admit(candidates);
        self.profile.gate_time = start.elapsed();
        let (direct, aspects) = self.score_waves(
            candidates,
            &admission,
            &scopes,
            document,
            document_keys.as_deref(),
        )?;
        let mut ranking = Ranking {
            order: admission.coarse,
            direct,
            aspects,
            chain: Vec::new(),
            snippets: Vec::new(),
        };
        let relevance = ranking.reorder(candidates, self.k);
        if self.plan.intent == QueryIntent::Inventory {
            self.select_inventory(candidates, &mut ranking);
        }
        // Capture owned evidence while the lazy first-pass passages are live.
        self.seed_follow_up(candidates, &mut ranking, &relevance, document);
        Ok(ranking)
    }

    fn score_waves<'a>(
        &mut self,
        candidates: &Candidates,
        admission: &Admission,
        scopes: &[Vec<usize>],
        document: impl Fn(usize) -> &'a str,
        document_keys: Option<&[Option<yuanbao::DocKey>]>,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let Candidates {
            pool,
            records,
            expansion,
            probe_scores,
            ..
        } = candidates;
        let Admission {
            coarse,
            probe,
            limit,
            adaptive,
        } = admission;
        let plan = &self.plan;
        let k = self.k;
        let candidate_count = records.len();
        let context = self.read.context;
        let yuanbao = self.engine.models.yuanbao;
        let questions: Vec<_> = plan.variants[..self.rerank_queries]
            .iter()
            .map(|q| context.query(q))
            .collect();
        let mut direct: Vec<_> = pool
            .ids
            .iter()
            .map(|id| {
                probe_scores
                    .as_ref()
                    .and_then(|scores| scores.get(id))
                    .copied()
                    .unwrap_or(f32::NEG_INFINITY)
            })
            .collect();
        self.profile.first_pass_rerank_calls = usize::from(self.profile.probe_pairs != 0);
        let mut aspect_scores = Vec::new();
        let admitted = &coarse[..coarse.len().min(*limit)];
        let (first, tail) = if let Some(head) = probe {
            (
                head.as_slice(),
                admitted
                    .iter()
                    .copied()
                    .filter(|i| !head.contains(i))
                    .collect::<Vec<_>>(),
            )
        } else {
            (admitted, Vec::new())
        };
        let ceiling = if yuanbao {
            self.engine.models.main_budget.ceiling
        } else {
            *limit
        };
        let extra = &coarse[admitted.len()..coarse.len().min(ceiling)];
        for (stage, wave) in [first, tail.as_slice(), extra].into_iter().enumerate() {
            if self.profile.probe_accepted {
                break;
            }
            if wave.is_empty() {
                continue;
            }
            if stage == 2 && k <= admitted.len() {
                let saturated = !self.aggregate
                    && enough_positive_originals(
                        &direct,
                        scopes,
                        &aspect_scores,
                        &pool.ids,
                        &expansion.summaries,
                        k,
                    );
                if saturated
                    || (plan.intent == QueryIntent::Inventory
                        && scopes.is_empty()
                        && plan.inventory.len() == 1
                        && scored_inventory_hit(
                            admitted,
                            &direct,
                            records,
                            self.read.side,
                            context,
                            &plan.inventory,
                        ))
                {
                    break;
                }
            }
            let mut pairs: Vec<_> = wave.iter().map(|&i| (questions[0].as_str(), i)).collect();
            if stage == 0 {
                add_aspect_pairs(&mut pairs, scopes, &questions[1..]);
            }
            self.profile.first_pass_rerank_calls += usize::from(!pairs.is_empty());
            let mut scores = self.engine.models.reranker.score_timed(
                &pairs,
                &document,
                document_keys.map(|keys| (self.engine.token_cache.as_ref(), keys)),
                &plan.keywords,
                &mut self.scoring,
                &mut self.memo,
            )?;
            self.profile.direct_pairs += wave.len();
            if stage == 0 {
                aspect_scores = scores.split_off(wave.len());
            }
            for (&i, score) in wave.iter().zip(scores) {
                direct[i] = score;
            }
            let more = (stage == 0 && !tail.is_empty()) || (stage < 2 && !extra.is_empty());
            if *adaptive
                && more
                && lookup_settled(
                    admitted
                        .iter()
                        .copied()
                        .filter(|&i| !records[i].memory.key.starts_with("__derived__/"))
                        .map(|i| (direct[i], records[i].memory.body.as_str())),
                    self.question,
                    &plan.keywords,
                    k,
                    self.engine.models.confidence,
                )
            {
                self.profile.lookup_pairs_skipped = tail
                    .iter()
                    .chain(extra)
                    .filter(|&&i| !direct[i].is_finite())
                    .count();
                break;
            }
        }
        let mut remaining = aspect_scores.as_slice();
        let aspects: Vec<_> = scopes
            .iter()
            .map(|scope| {
                let (subset, rest) = remaining.split_at(scope.len());
                remaining = rest;
                let mut aligned = vec![f32::NEG_INFINITY; candidate_count];
                for (&i, &score) in scope.iter().zip(subset) {
                    aligned[i] = score;
                }
                aligned
            })
            .collect();
        Ok((direct, aspects))
    }

    fn select_inventory(&mut self, candidates: &Candidates, ranking: &mut Ranking) {
        let Candidates {
            records,
            pool,
            rollups,
            expansion,
            ..
        } = candidates;
        let Ranking {
            direct,
            aspects,
            order,
            ..
        } = ranking;
        let yuanbao = self.engine.models.yuanbao;
        let groups = &expansion.groups;
        let side = self.read.side;
        let inventory_start = Instant::now();
        let relevant =
            |i: usize| !yuanbao || direct[i] >= 0. || aspects.iter().any(|scores| scores[i] >= 0.);
        let originals: Vec<_> = order
            .iter()
            .copied()
            .filter(|&i| !groups.contains_key(&pool.ids[i]) && !rollups.contains_key(&pool.ids[i]))
            .collect();
        let window = self
            .engine
            .models
            .inventory
            .select(&originals, records, self.k, |i| {
                relevant(i) || side.atoms.contains_key(&records[i].memory.id)
            });
        let inventory = select_inventory(
            &self.engine.models.splitter,
            splitter::InventoryQuery {
                question: &self.asked,
                filters: &self.plan.inventory,
            },
            self.read.context,
            records,
            order,
            window,
            Some(CachedInventory {
                side,
                yuanbao_scores: yuanbao.then_some(direct.as_slice()),
            }),
        );
        self.profile.inventory_time = inventory_start.elapsed();
        self.profile.inventory_facts = inventory.facts;
        self.profile.inventory_cached_records = inventory.cached_records;
        self.profile.inventory_online_records = inventory.online_records;
        self.profile.inventory_skipped_chunks = inventory.skipped_chunks;
        self.profile.inventory_skipped_matches = inventory.skipped_matches;
        self.profile.inventory_budget_exhausted = inventory.budget_exhausted;
        self.profile.inventory_fallback = inventory.fallback;
    }
}
