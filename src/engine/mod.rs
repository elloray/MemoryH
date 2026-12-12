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
mod search;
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

use crate::inference::{EncodedBatch, encode_inputs};
use crate::retrieval::context::SessionAnchors;
use crate::retrieval::scann::{ScannLibrary, VectorIndex};
use crate::{Mutation, Options, Query, Record, Result, SharedStore, Store};
use inventory::{CachedInventory, select_inventory};
#[cfg(test)]
pub(in crate::engine) use inventory::{InventoryOptions, InventorySelection};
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
    recompute_cache: Option<Arc<distilled::RecomputeCache>>,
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
        let distilled = if models.derived_views_enabled()? {
            Some(Arc::new(distilled::Distiller::open(
                path,
                store.clone(),
                models.clone(),
                scann.library.clone(),
            )?))
        } else {
            None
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
        let prepared = crate::retrieval::PreparedText::batch(batch);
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
        let mut side = self
            .distilled
            .as_ref()
            .map(|d| d.snapshot())
            .unwrap_or_default();
        let (snapshot, heads, source_heads, revision) = self.store.retrieval_directories()?;
        let snapshot = snapshot.for_query(context);
        side.restrict_time(context, &snapshot);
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
        search::run(self, &read, question, k, mode)
    }
}
