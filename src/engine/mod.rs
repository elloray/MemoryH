//! Local Qwen semantic recall, independent keyword recall and cross-encoder reranking.
mod adapters;
mod delivery;
mod distilled;
mod encoder;
mod evidence;
pub(crate) use evidence::role_body;
mod ggml;
mod hop;
mod inventory;
pub mod llm;
mod models;
mod probe;
mod ranking;
mod rerank;
mod scorer;
mod splitter;
#[cfg(test)]
mod tests;
mod yuanbao;

pub use crate::retrieval::scann::RecallOptions;
pub use crate::retrieval::{RecallHit, RecomputeOptions, VariantRecall};
pub use adapters::{
    EmbeddingAdapter, FP16_MARKER, HttpEmbeddingAdapter, HttpRerankAdapter, RerankAdapter,
    RerankBatch, RerankDialect, ScoreCalibration,
};
pub use delivery::DeliveryBlock;
pub use distilled::{DistilledKind, DistilledMeta, FacetDomain};
pub use encoder::DenseEncoder;
pub use evidence::{Date, QueryContext, session_date};
pub use models::EngineModels;
pub use splitter::QueryIntent;
pub use yuanbao::MEMORY_INSTRUCTION;

use crate::inference::{EncodedBatch, encode_inputs, inference_error};
use crate::retrieval::context::SessionAnchors;
use crate::retrieval::scann::{ScannLibrary, VectorIndex};
use crate::{Mutation, Options, Query, Record, Result, SharedStore, Store};
#[cfg(test)]
pub(in crate::engine) use inventory::InventoryOptions;
pub(in crate::engine) use inventory::InventorySelection;
use inventory::{CachedInventory, select_inventory};
use models::{MODEL_MARKER, MPS_MARKER, Q8_MARKER, bind_model, positive_setting};
use ranking::{
    add_aspect_pairs, aggregate_question, aspect_candidates, effective_scores,
    enough_positive_originals, fusion_order, fusion_scores, gated_order, lookup_covered,
    lookup_settled, prioritize_expansion, scored_inventory_hit,
};
use scorer::ScoreStats;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const TOP_K: usize = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceMode {
    #[default]
    OriginalsOnly,
    Hybrid,
}

#[derive(Default)]
pub struct SearchProfile {
    pub evidence_mode: EvidenceMode,
    /// Last fully processed source revision in the pinned v2 sidecar.
    pub distilled_through_revision: u64,
    /// Eligible rewritten candidates and their immutable original IDs across all hops.
    pub summary_sources: BTreeMap<String, Vec<String>>,
    pub records: Vec<Record>,
    /// Reader evidence in anchor rank order, within the configured evidence budget.
    pub delivery_blocks: Vec<DeliveryBlock>,
    pub delivery_time: Duration,
    pub variants: Vec<String>,
    pub bm25_keywords: Vec<String>,
    pub neighbor_candidates: usize,
    /// Number of eligible records before same-source summaries and originals compete.
    pub candidate_count: usize,
    /// Evidence order after provenance selection. Returned records are its prefix.
    pub ranked_ids: Vec<String>,
    pub scored_pairs: usize,
    /// Additional physical Yuanbao rows beyond the logical query/document pairs.
    pub extra_window_pairs: usize,
    pub direct_pairs: usize,
    pub gate_time: Duration,
    /// Logical scoring waves in the first pass, including the speculative probe and any adaptive tail.
    pub first_pass_rerank_calls: usize,
    /// Remaining whole-question candidates skipped after a strong grounded lookup hit.
    pub lookup_pairs_skipped: usize,
    pub follow_up_time: Duration,
    pub hop2_queries: Vec<String>,
    pub hop2_new_candidates: usize,
    pub follow_up_hops: usize,
    pub hop2_pairs: usize,
    pub hop2_error: Option<String>,
    /// Per variant, in the same order as variants, before candidate deduplication.
    pub recall_lanes: Vec<VariantRecall>,
    pub intent: QueryIntent,
    /// Evidence identities extracted for inventory selection, keyed by candidate ID.
    pub inventory_facts: BTreeMap<String, BTreeSet<String>>,
    pub inventory_cached_records: usize,
    pub inventory_online_records: usize,
    pub inventory_skipped_chunks: usize,
    pub inventory_skipped_matches: usize,
    pub inventory_budget_exhausted: bool,
    pub inventory_time: Duration,
    /// Reason the inventory stage could not verify some or all selected originals.
    pub inventory_fallback: Option<String>,
    pub planner_fallback: Option<String>,
    pub probe_pairs: usize,
    pub probe_accepted: bool,
    pub split: Duration,
    pub encode: Duration,
    pub recall: Duration,
    /// Wall time to assemble query-local, as-of preference cards. Included in recall.
    pub rollup_time: Duration,
    /// Wall time for vector search across all variants, included in recall.
    pub vector: Duration,
    /// Number of compact-SQ8 documents whose exact embeddings were resolved during search.
    pub recomputed_vectors: usize,
    /// Wall time spent selectively recomputing exact embeddings during vector recall.
    pub recompute_time: Duration,
    pub rerank: Duration,
    /// Time spent scoring whole-question and subquestion/document pairs with the cross-encoder.
    pub model_scoring: Duration,
}

// Reserve the entire set at once: multi-session imports cannot deadlock or
// observe a session's anchors between another writer's encoding and commit.
#[derive(Default)]
struct SessionWriters {
    active: Mutex<BTreeSet<String>>,
    released: std::sync::Condvar,
}

struct WritingSessions<'a> {
    writers: &'a SessionWriters,
    prefixes: BTreeSet<String>,
}

impl SessionWriters {
    fn acquire(
        &self,
        mutations: &[Mutation],
        index: &crate::RetrievalIndex,
    ) -> WritingSessions<'_> {
        let mut prefixes = BTreeSet::new();
        let mut add = |key: &str| {
            if let Some((prefix, _, _)) = crate::retrieval::context::turn(key) {
                prefixes.insert(prefix.to_owned());
            }
        };
        for m in mutations {
            if let Mutation::Put(m) | Mutation::Replace { memory: m, .. } = m {
                add(&m.index_key());
            }
            if let Mutation::Replace { expected_id, .. } | Mutation::Retract { expected_id, .. } = m
                && let Some(key) = index.document_key(expected_id)
            {
                add(key);
            }
            if let Mutation::Retract { key, .. } = m {
                add(key);
            }
        }
        let mut active = self
            .released
            .wait_while(self.active.lock().unwrap(), |set| {
                prefixes.iter().any(|prefix| set.contains(prefix))
            })
            .unwrap();
        active.extend(prefixes.iter().map(|prefix| prefix.to_string()));
        WritingSessions {
            writers: self,
            prefixes,
        }
    }
}

impl Drop for WritingSessions<'_> {
    fn drop(&mut self) {
        if self.prefixes.is_empty() {
            return;
        }
        let mut active = self.writers.active.lock().unwrap();
        for prefix in &self.prefixes {
            active.remove(prefix);
        }
        self.writers.released.notify_all();
    }
}

#[derive(Clone)]
pub struct MemoryEngine {
    token_cache: Arc<yuanbao::TokenCache>,
    recompute_cache: Option<Arc<Mutex<lru::LruCache<String, Arc<Vec<f32>>>>>>,
    store: SharedStore,
    scann: Arc<VectorIndex>,
    models: EngineModels,
    writers: Arc<SessionWriters>,
    distilled: Option<Arc<distilled::Distiller>>,
}

impl MemoryEngine {
    pub fn open(path: impl AsRef<Path>, options: Options, models: EngineModels) -> Result<Self> {
        let path = path.as_ref();
        let scann = ScannLibrary::load(&models.scann_library, models.recall)?;
        let store = Store::open(path, options)?;
        bind_model(
            path,
            &store,
            models.encoder.marker(),
            models.encoder.dimension(),
        )?;
        let store = store.into_shared();
        let scann = Arc::new(VectorIndex::open(store.clone(), scann)?);
        let distilled = match std::env::var("MEMORYH_DERIVED_VIEWS").as_deref() {
            Ok("0") => None,
            Ok("1") | Err(std::env::VarError::NotPresent) => {
                Some(Arc::new(distilled::Distiller::open(
                    path,
                    store.clone(),
                    models.clone(),
                    scann.library.clone(),
                )?))
            }
            _ => return Err(inference_error("MEMORYH_DERIVED_VIEWS must be 0 or 1")),
        };
        let recompute_cache = std::num::NonZeroUsize::new(models.recompute.cache_capacity)
            .map(|cap| Arc::new(Mutex::new(lru::LruCache::new(cap))));
        Ok(Self {
            store,
            distilled,
            scann,
            writers: Arc::default(),
            token_cache: Arc::default(),
            recompute_cache,
            models,
        })
    }

    /// Strip raw FP32 vectors from cold sealed WAL segments into compact SQ8 format.
    pub fn compact_sealed_vectors(
        &self,
        keep_recent_fp32: usize,
    ) -> Result<crate::CompactionStats> {
        let stats = self.store.compact_sealed_vectors(keep_recent_fp32)?;
        if stats.compacted_segments > 0 {
            self.scann.after_commit();
        }
        Ok(stats)
    }

    /// Rotate the active segment and strip raw FP32 vectors from all sealed segments.
    pub fn compact_vectors(&self) -> Result<crate::CompactionStats> {
        let stats = self.store.compact_vectors()?;
        if stats.compacted_segments > 0 {
            self.scann.after_commit();
        }
        Ok(stats)
    }

    pub fn apply(&self, mutations: &[Mutation]) -> Result<u64> {
        let _foreground = self.models.foreground();
        distilled::validate_originals(mutations)?;
        let _sessions = self
            .writers
            .acquire(mutations, self.store.retrieval_snapshot()?.as_ref());
        let snapshot = self.store.retrieval_snapshot()?;
        let mut sessions = snapshot.context.sessions.clone();
        let mut written = HashMap::new();
        let batch = self.encode_turns(&snapshot, &mut sessions, &mut written, mutations)?;
        let revision = batch.commit(&self.store, mutations, mutations.len().max(1))?;
        if !mutations.is_empty() {
            self.after_commit(mutations.len() > 1);
        }
        Ok(revision)
    }

    /// Ordered bulk import with independent durable commits of up to 128 mutations.
    /// An error can leave a committed prefix. Use apply for a single atomic transaction.
    pub fn ingest(&self, mutations: &[Mutation]) -> Result<u64> {
        let _foreground = self.models.foreground();
        distilled::validate_originals(mutations)?;
        let _sessions = self
            .writers
            .acquire(mutations, self.store.retrieval_snapshot()?.as_ref());
        let snapshot = self.store.retrieval_snapshot()?;
        let mut sessions = snapshot.context.sessions.clone();
        let mut written = HashMap::new();
        crate::inference::ingest_encoded(
            &self.store,
            mutations,
            |batch| self.encode_turns(&snapshot, &mut sessions, &mut written, batch),
            || self.after_commit(true),
        )
    }

    pub fn revision(&self) -> Result<u64> {
        self.store.revision()
    }

    pub fn get(&self, key: &str) -> Result<Option<Record>> {
        self.store.get(key)
    }

    pub fn get_by_id(&self, id: &str) -> Result<Option<Record>> {
        self.store.get_by_id(id)
    }

    pub fn archive_retired_segments(&self, keep_recent: u64) -> Result<u64> {
        self.store.archive_retired_segments(keep_recent)
    }

    pub fn get_at(&self, key: &str, revision: u64) -> Result<Option<Record>> {
        self.store.get_at(key, revision)
    }

    pub fn history(&self, key: &str) -> Result<Vec<crate::Version>> {
        self.store.history(key)
    }

    fn after_commit(&self, bulk: bool) {
        self.scann.after_commit();
        if let Some(d) = &self.distilled {
            d.notify(bulk);
        }
    }

    fn encode_turns(
        &self,
        snapshot: &crate::RetrievalIndex,
        sessions: &mut SessionAnchors,
        written: &mut HashMap<String, String>,
        batch: &[Mutation],
    ) -> Result<EncodedBatch> {
        let mut prepared = crate::retrieval::PreparedText::batch(batch);
        for (mutation, text) in batch.iter().zip(&mut prepared) {
            if let Mutation::Put(m) | Mutation::Replace { memory: m, .. } = mutation
                && let Some(meta) = &m.meta
                && let Some(text) = text
            {
                text.add_entities(&meta.entities);
            }
        }
        let inputs = batch
            .iter()
            .zip(&prepared)
            .map(|(m, text)| {
                if let Mutation::Replace { expected_id, .. }
                | Mutation::Retract { expected_id, .. } = m
                {
                    let old = written.remove(expected_id);
                    if let Some(key) = old
                        .as_deref()
                        .or_else(|| snapshot.document_key(expected_id))
                    {
                        let doc = snapshot.document_number(expected_id).unwrap_or(u64::MAX);
                        sessions.set(key, doc, None);
                    }
                }
                if let Mutation::Put(memory) | Mutation::Replace { memory, .. } = m {
                    let view = memory.index_key();
                    if crate::retrieval::context::turn(&view).is_some() {
                        written.insert(memory.id.clone(), view.into_owned());
                    }
                }
                sessions.envelope(
                    m,
                    text.as_ref().map_or(&[], |t| t.anchors.as_slice()),
                    |body| self.models.encoder.index_body(body),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mut encoded =
            encode_inputs(inputs.into_iter(), |texts| self.models.encoder.embed(texts))?;
        encoded.prepared = prepared;
        Ok(encoded)
    }

    /// Inventory queries return up to five originals. Other intents default to three.
    pub fn retrieve(&self, question: &str) -> Result<Vec<Record>> {
        self.retrieve_with_context(question, &QueryContext::default())
    }

    /// Return up to k reranked originals from the same deduplicated candidate pool.
    pub fn retrieve_top_k(&self, question: &str, k: usize) -> Result<Vec<Record>> {
        Ok(self.retrieve_profiled(question, k)?.records)
    }

    pub fn retrieve_profiled(&self, question: &str, k: usize) -> Result<SearchProfile> {
        self.retrieve_profiled_with_context(question, Some(k), &QueryContext::default())
    }

    pub fn retrieve_with_context(
        &self,
        question: &str,
        context: &QueryContext,
    ) -> Result<Vec<Record>> {
        Ok(self
            .retrieve_profiled_with_context(question, None, context)?
            .records)
    }

    pub fn retrieve_profiled_with_context(
        &self,
        question: &str,
        k: Option<usize>,
        context: &QueryContext,
    ) -> Result<SearchProfile> {
        self.retrieve_with_options(question, k, context, EvidenceMode::OriginalsOnly)
    }

    pub fn retrieve_with_options(
        &self,
        question: &str,
        k: Option<usize>,
        context: &QueryContext,
        mode: EvidenceMode,
    ) -> Result<SearchProfile> {
        let _foreground = self.models.foreground();
        if k == Some(0) || question.trim().is_empty() {
            return Ok(SearchProfile {
                evidence_mode: mode,
                ..Default::default()
            });
        }
        let side = self
            .distilled
            .as_ref()
            .map(|d| d.snapshot())
            .unwrap_or_default();
        let (snapshot, heads, source_heads, revision) = self.store.retrieval_directories()?;
        let base = self.scann.current();
        let read = distilled::ReadSnapshot {
            distiller: self.distilled.as_deref(),
            raw: &snapshot,
            source: &self.store,
            side: &side,
            library: &self.scann.library,
            base: &base,
            heads: &heads,
            source_heads: &source_heads,
            revision: revision.revision(),
            context,
            recomputer: Some(distilled::Recomputer {
                encoder: &self.models.encoder,
                options: self.models.recompute,
                cache: self.recompute_cache.as_deref(),
            }),
        };
        let encode_whole = || {
            let now = Instant::now();
            self.models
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
                let plan = self.models.splitter.plan(question, context.question_date);
                (plan, now.elapsed())
            });
            let encoded = encode_whole();
            let probe = if self.models.yuanbao
                && mode == EvidenceMode::OriginalsOnly
                && asked_k <= probe::SIZE
                && self.models.main_budget.initial >= probe::SIZE
                && !aggregate_question(question)
                && !task.is_finished()
                && let Ok((vectors, _)) = &encoded
            {
                probe::Probe::run(self, &read, question, &vectors[0], &mut scoring, &mut memo)
                    .map(Some)
            } else {
                Ok(None)
            };
            (task.join().expect("splitter panicked"), encoded, probe)
        });
        let plan = match planned {
            Ok(plan) => plan,
            Err(error) => {
                return probe::planner_fallback(
                    self,
                    &read,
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
                        distilled_through_revision: side.through_revision,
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
        let probe = probe.filter(|p| p.covers(question, &plan, asked_k, self.models.confidence));
        let probe_accepted = probe.is_some();
        let mut direct_pairs = 0;
        let inventory_view = plan.inventory_recall_view();
        let mut variants = plan.variants;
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
        vectors.extend(self.models.encoder.embed_queries(&variants[1..])?);
        encode += now.elapsed();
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
        let mut lookup_pairs_skipped = 0;
        let (mut pool, mut expansion) = if let Some(p) = probe {
            let (pool, scores) = p.into_scores();
            direct_pairs = scores.len();
            lookup_pairs_skipped = pool
                .ids
                .len()
                .min(self.models.main_budget.ceiling)
                .saturating_sub(direct_pairs);
            probe_scores = Some(scores);
            (pool, distilled::Expansion::default())
        } else {
            read.recall(&queries, plan.intent, distilled::Stage::First)?
        };
        let asked = context.query(question);
        let rollup_start = Instant::now();
        let mut rollups = if let Some(tokens) = &self.models.card_tokenizer {
            let guaranteed = tokens.guaranteed_budget(&asked);
            let mut budget = None;
            read.side.rollups(
                &read.as_of(),
                &mut expansion,
                question,
                plan.intent,
                |body, bound| {
                    if bound.is_some_and(|n| n + 3 <= guaranteed) {
                        return Ok(true);
                    }
                    let limit = match budget {
                        Some(n) => n,
                        None => {
                            let n = tokens.budget(&asked)?;
                            budget = Some(n);
                            n
                        }
                    };
                    tokens.fits(body, limit, bound)
                },
            )?
        } else {
            HashMap::new()
        };
        let rollup_time = rollup_start.elapsed();
        let original_count = pool.ids.len();
        let anchor_count = k.clamp(4, 12);
        for lane in pool.lanes.iter().filter(|_| !probe_accepted) {
            for hit in lane
                .vector
                .iter()
                .take(anchor_count)
                .chain(lane.keyword.iter().take(anchor_count))
            {
                for key in evidence::neighbor_keys(snapshot.key_of(&hit.id)) {
                    if let Some(id) = heads.get(&key) {
                        pool.ids.push(id.to_owned());
                    }
                }
            }
        }
        pool.ids.sort_unstable();
        pool.ids.dedup();
        let mut neighbor_candidates = pool.ids.len() - original_count;
        pool.ids.extend(expansion.priority.iter().cloned());
        pool.ids.sort_unstable();
        pool.ids.dedup();
        let mut records = read.records(&pool.ids, &expansion)?;
        pool.ids = records.iter().map(|r| r.memory.id.clone()).collect();
        if context.question_date.is_some()
            || context.as_of_ms.is_some()
            || !context.filter.tags.is_empty()
            || context.filter.namespace.is_some()
        {
            let live: std::collections::HashSet<_> = pool.ids.iter().map(String::as_str).collect();
            for lane in &mut pool.lanes {
                lane.vector.retain(|h| live.contains(h.id.as_str()));
                lane.keyword.retain(|h| live.contains(h.id.as_str()));
            }
        }
        let mut groups = expansion.groups;
        let whole = &pool.lanes[0];
        let whole_head: BTreeSet<_> = whole
            .vector
            .iter()
            .take(8)
            .chain(whole.keyword.iter().take(8))
            .map(|h| h.id.as_str())
            .collect();
        let scopes: Vec<_> = pool.lanes[1..rerank_queries]
            .iter()
            .enumerate()
            .map(|(a, lane)| {
                let limit = self.models.aspect_limit;
                let mut scope = aspect_candidates(&pool.ids, lane, &whole_head, limit);
                if pool.ids.len() > limit
                    && let Some(priority) = expansion.aspect_priority.get(a)
                {
                    prioritize_expansion(&mut scope, &pool.ids, priority, &groups, limit);
                    scope.truncate(limit);
                }
                scope.retain(|&i| !rollups.contains_key(&pool.ids[i]));
                scope
            })
            .collect();
        let lookup_heads = (plan.intent == QueryIntent::Lookup).then_some(&heads);
        let mut recall = start.elapsed() + probe_recall;
        let candidate_count = records.len();
        let start = Instant::now();
        let turns = evidence::turn_map(&records);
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
        let questions: Vec<_> = variants[..rerank_queries]
            .iter()
            .map(|q| context.query(q))
            .collect();
        let limit = if self.models.yuanbao {
            self.models.main_budget.initial
        } else {
            candidate_count
        };
        const PROBE: usize = 16;
        let single_lookup = self.models.yuanbao
            && plan.intent == QueryIntent::Lookup
            && !plan.bridge_needed
            && rerank_queries == 1;
        let aggregate = plan.intent == QueryIntent::Inventory || aggregate_question(question);
        let adaptive = single_lookup && !aggregate && k <= limit;
        // A wider Top-K already needs the admitted wave. Test its scores before
        // expanding to the ceiling, without splitting 24 rows into 20 + 4.
        let short_probe = adaptive && k <= PROBE && candidate_count.min(limit) > PROBE;
        let gate_start = Instant::now();
        let mut coarse = if candidate_count > limit || short_probe {
            gated_order(&pool.ids, &pool.lanes, self.models.yuanbao)
        } else {
            (0..candidate_count).collect()
        };
        let mut probe = short_probe.then(|| coarse.clone());
        if candidate_count > limit || short_probe {
            prioritize_expansion(&mut coarse, &pool.ids, &expansion.priority, &groups, limit);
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
            prioritize_expansion(probe, &pool.ids, &expansion.priority, &groups, PROBE);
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
        let gate_time = gate_start.elapsed();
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
        let ranker = &self.models.reranker;
        let yuanbao = self.models.yuanbao;
        let document_keys = yuanbao.then(|| {
            records
                .iter()
                .zip(&adjacent)
                .map(|(r, neighbors)| yuanbao::DocKey::for_record(context, r, neighbors))
                .collect::<Vec<_>>()
        });
        let mut first_pass_rerank_calls = usize::from(probe_pairs != 0);
        let mut aspect_scores = Vec::new();
        let admitted = &coarse[..coarse.len().min(limit)];
        let (first, tail) = if let Some(ref head) = probe {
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
            self.models.main_budget.ceiling
        } else {
            limit
        };
        let extra = &coarse[admitted.len()..coarse.len().min(ceiling)];
        for (stage, wave) in [first, tail.as_slice(), extra].into_iter().enumerate() {
            if probe_accepted {
                break;
            }
            if wave.is_empty() {
                continue;
            }
            if stage == 2 && k <= admitted.len() {
                let saturated = !aggregate
                    && enough_positive_originals(
                        &direct,
                        &scopes,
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
                            &records,
                            &side,
                            context,
                            &plan.inventory,
                        ))
                {
                    break;
                }
            }
            let mut pairs: Vec<_> = wave.iter().map(|&i| (questions[0].as_str(), i)).collect();
            if stage == 0 {
                add_aspect_pairs(&mut pairs, &scopes, &questions[1..]);
            }
            first_pass_rerank_calls += usize::from(!pairs.is_empty());
            let mut scores = ranker.score_timed(
                &pairs,
                document,
                document_keys
                    .as_deref()
                    .map(|keys| (self.token_cache.as_ref(), keys)),
                &plan.keywords,
                &mut scoring,
                &mut memo,
            )?;
            direct_pairs += wave.len();
            if stage == 0 {
                aspect_scores = scores.split_off(wave.len());
            }
            for (&i, score) in wave.iter().zip(scores) {
                direct[i] = score;
            }
            let more = (stage == 0 && !tail.is_empty()) || (stage < 2 && !extra.is_empty());
            if adaptive
                && more
                && lookup_settled(
                    admitted
                        .iter()
                        .copied()
                        .filter(|&i| !records[i].memory.key.starts_with("__derived__/"))
                        .map(|i| (direct[i], records[i].memory.body.as_str())),
                    question,
                    &plan.keywords,
                    k,
                    self.models.confidence,
                )
            {
                lookup_pairs_skipped = tail
                    .iter()
                    .chain(extra)
                    .filter(|&&i| !direct[i].is_finite())
                    .count();
                break;
            }
        }
        let mut remaining = aspect_scores.as_slice();
        let mut aspects: Vec<_> = scopes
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
        let mut order = evidence::evidence_order(
            &direct,
            &aspects,
            coarse,
            &fusion_scores(&pool.ids, &pool.lanes),
        );
        let relevance = effective_scores(&direct, &aspects);
        evidence::diversify(&mut order, &records, &relevance, k);
        evidence::retain_channel_winners(&mut order, &pool.ids, &pool.lanes[0], &relevance, k);
        let inventory_start = Instant::now();
        let inventory = if plan.intent == QueryIntent::Inventory {
            let relevant = |i: usize| {
                !yuanbao || direct[i] >= 0. || aspects.iter().any(|scores| scores[i] >= 0.)
            };
            let originals: Vec<_> = order
                .iter()
                .copied()
                .filter(|&i| {
                    !groups.contains_key(&pool.ids[i]) && !rollups.contains_key(&pool.ids[i])
                })
                .collect();
            let window = self.models.inventory.select(&originals, &records, k, |i| {
                relevant(i) || side.atoms.contains_key(&records[i].memory.id)
            });
            select_inventory(
                &self.models.splitter,
                splitter::InventoryQuery {
                    question: &asked,
                    filters: &plan.inventory,
                },
                context,
                &records,
                &mut order,
                window,
                Some(CachedInventory {
                    side: &side,
                    yuanbao_scores: yuanbao.then_some(&direct),
                }),
            )
        } else {
            InventorySelection::default()
        };
        let inventory_time = if plan.intent == QueryIntent::Inventory {
            inventory_start.elapsed()
        } else {
            Duration::ZERO
        };
        let mut follow_up_time = Duration::ZERO;
        let mut hop2_queries = Vec::new();
        let mut hop2_new_candidates = 0;
        let mut hop2_pairs = 0;
        let mut hop_retrieval = Duration::ZERO;
        let mut hop2_error = None;
        let mut chain = Vec::new();
        let mut follow_up_hops = 0;
        if !probe_accepted
            && self.models.max_hops > 1
            && yuanbao
            && let Some(&anchor) = order.first()
            && hop::needed(
                plan.intent,
                plan.bridge_needed,
                anchor,
                &direct,
                &aspects,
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
            let mut snippets =
                hop::snippets(&order, &records, |i| document(i).into(), &clues, context);
            let mut visited = BTreeSet::new();
            chain.push(anchor);
            for _ in 1..self.models.max_hops {
                let since = Instant::now();
                let follow =
                    self.models
                        .splitter
                        .follow_up(question, &snippets, plan.bridge_needed);
                follow_up_time += since.elapsed();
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
                        hop2_error = Some(e.to_string());
                        break;
                    }
                };
                let result = hop::HopSearch {
                    store: self,
                    read: &read,
                    intent: plan.intent,
                }
                .run(&asked, follow, &records, &mut memo);
                match result {
                    Ok(next) => {
                        follow_up_hops += 1;
                        let previous_count = records.len();
                        groups.extend(next.groups);
                        variants.extend(next.queries.iter().cloned());
                        hop2_queries.extend(next.queries);
                        hop2_new_candidates += next.records.len();
                        hop2_pairs += next.scoring.pairs;
                        direct_pairs += next.direct.len();
                        scoring.pairs += next.scoring.pairs;
                        scoring.extra_windows += next.scoring.extra_windows;
                        scoring.elapsed += next.scoring.elapsed;
                        hop_retrieval += next.encode + next.recall;
                        encode += next.encode;
                        recall += next.recall;
                        pool.vector_time += next.vector;
                        pool.recomputed_vectors += next.recomputed_vectors;
                        pool.recompute_time += next.recompute_time;
                        pool.lanes.extend(next.lanes);
                        pool.ids
                            .extend(next.records.iter().map(|r| r.memory.id.clone()));
                        records.extend(next.records);
                        direct.extend(next.direct);
                        for a in &mut aspects {
                            a.resize(records.len(), f32::NEG_INFINITY);
                        }
                        let start_aspect = aspects.len();
                        aspects.extend(next.aspects);
                        order.extend(previous_count..records.len());
                        order = evidence::evidence_order(
                            &direct,
                            &aspects,
                            order,
                            &fusion_scores(&pool.ids, &pool.lanes),
                        );
                        let relevance = effective_scores(&direct, &aspects);
                        evidence::diversify(&mut order, &records, &relevance, k);
                        evidence::retain_channel_winners(
                            &mut order,
                            &pool.ids,
                            &pool.lanes[0],
                            &relevance,
                            k,
                        );
                        let Some(target) = hop::pin(&mut order, &chain, &aspects[start_aspect..])
                        else {
                            break;
                        };
                        chain.push(target);
                        if follow_up_hops + 1 < self.models.max_hops {
                            let mut frontier: Vec<_> = chain.iter().rev().copied().collect();
                            frontier.extend(order.iter().copied());
                            snippets = hop::snippets(
                                &frontier,
                                &records,
                                |i| {
                                    let r = &records[i];
                                    if groups.contains_key(&r.memory.id) {
                                        evidence::summary_document(r).into()
                                    } else {
                                        context.document(r).into()
                                    }
                                },
                                &[],
                                context,
                            );
                        }
                    }
                    Err(e) => {
                        hop2_error = Some(e.to_string());
                        break;
                    }
                }
            }
        }
        let mut bridge_read = Duration::ZERO;
        if let Some(heads) = lookup_heads {
            let extra = evidence::lookup_bridges(&mut order, &records, heads, &direct, &aspects, k);
            if !extra.is_empty() {
                let read = Instant::now();
                records.extend(self.store.recalled_records(&extra)?);
                bridge_read = read.elapsed();
                recall += bridge_read;
                neighbor_candidates += extra.len();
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
                for r in self.store.recalled_records(&missing)? {
                    if context.visible(&r) {
                        pool.ids.push(r.memory.id.clone());
                        records.push(r);
                        relevance.push(f32::NEG_INFINITY);
                    }
                }
            }
            let elapsed = since.elapsed();
            recall += elapsed;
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
                && aggregate
                && !plan.bridge_needed
                && rerank_queries == 1);
        let core_anchors = if pack {
            evidence::pack_anchors(
                &mut order,
                &records,
                &relevance,
                &inventory.facts,
                &protected,
                k,
            )
        } else {
            0
        };

        let delivery_start = Instant::now();
        let delivery_blocks = delivery::Delivery {
            core_anchors,
            heads: &heads,
            source_heads: &source_heads,
            context,
            sources: &groups,
            budget: self.models.delivery_tokens,
            tokenizer: self.models.card_tokenizer.as_ref(),
        }
        .build(
            &records,
            &order[..order.len().min(k)],
            |ids| self.store.recalled_records(ids),
            question,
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
            evidence_mode: mode,
            rollup_time,
            distilled_through_revision: side.through_revision,
            summary_sources: groups.into_iter().collect(),
            records,
            delivery_blocks,
            delivery_time,
            variants,
            bm25_keywords: plan.keywords,
            neighbor_candidates,
            candidate_count: total_candidates,
            ranked_ids,
            scored_pairs: scoring.pairs,
            extra_window_pairs: scoring.extra_windows,
            direct_pairs,
            gate_time,
            first_pass_rerank_calls,
            lookup_pairs_skipped,
            follow_up_time,
            hop2_queries,
            hop2_new_candidates,
            follow_up_hops,
            hop2_pairs,
            hop2_error,
            recall_lanes: pool.lanes,
            intent: plan.intent,
            inventory_facts: inventory.facts,
            inventory_cached_records: inventory.cached_records,
            inventory_online_records: inventory.online_records,
            inventory_skipped_chunks: inventory.skipped_chunks,
            inventory_skipped_matches: inventory.skipped_matches,
            inventory_budget_exhausted: inventory.budget_exhausted,
            inventory_time,
            inventory_fallback: inventory.fallback,
            planner_fallback: None,
            probe_pairs,
            probe_accepted,
            split,
            encode,
            recall,
            vector: pool.vector_time,
            recomputed_vectors: pool.recomputed_vectors,
            recompute_time: pool.recompute_time,
            rerank: start
                .elapsed()
                .saturating_sub(bridge_read + follow_up_time + hop_retrieval + delivery_time),
            model_scoring: scoring.elapsed,
        })
    }
}
