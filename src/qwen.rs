//! Local Qwen semantic recall, independent keyword recall and cross-encoder reranking.
mod distilled;
pub use distilled::{DistilledKind, DistilledMeta, FacetDomain};
mod adapters;
mod encoder;
pub use adapters::{
    EmbeddingAdapter, FP16_MARKER, HttpEmbeddingAdapter, HttpRerankAdapter, RerankAdapter,
    RerankBatch, RerankDialect,
};
mod delivery;
mod evidence;
pub use delivery::DeliveryBlock;
mod hop;
#[cfg(test)]
mod hop_tests;
pub mod llm;
mod mps;
pub use evidence::{Date, QueryContext, session_date};
pub use splitter::QueryIntent;
use std::collections::{BTreeMap, BTreeSet, HashMap};

mod rerank;
mod splitter;
use crate::retrieval::scann::{ScannLibrary, VectorIndex};
pub use crate::retrieval::{RecallHit, VariantRecall};
use std::time::{Duration, Instant};
mod yuanbao;
pub use yuanbao::MEMORY_INSTRUCTION;

use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::inference::{EncodedBatch, encode_inputs, inference_error};
use crate::retrieval::context::SessionAnchors;
use crate::{Mutation, Options, Query, Record, Result, SharedStore, Store};
pub use encoder::Qwen3Embedding;
use rerank::CrossEncoder;

enum Reranker {
    MiniLm(Box<CrossEncoder>),
    Yuanbao(Box<yuanbao::Yuanbao>),
}

enum Scorer {
    Local(Rankers),
    Adapter(Arc<dyn RerankAdapter>, String),
}
#[derive(Default)]
struct ScoreStats {
    elapsed: Duration,
    pairs: usize,
    extra_windows: usize,
}
impl Scorer {
    fn score_timed<'a>(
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
struct Rankers {
    local_gpu: bool,
    preparer: Option<yuanbao::Preparer>,
    slots: Vec<Mutex<Option<Reranker>>>,
    load: Box<dyn Fn() -> Result<Reranker> + Send + Sync>,
}

impl Rankers {
    fn new(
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
        slots.resize_with(n, || Mutex::new(None));
        Self {
            local_gpu,
            slots,
            preparer,
            load: Box::new(load),
        }
    }
    fn score_timed<'a>(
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

pub use crate::retrieval::scann::RecallOptions;
const TOP_K: usize = 3;
const MPS_MARKER: &str = "QWEN3_EMBEDDING_06B_MPS_FP16_V2";
const Q8_MARKER: &str = "QWEN3_EMBEDDING_06B_GGML_Q8_0_V1";
const MODEL_MARKER: &str = "QWEN3_EMBEDDING_06B_INT8_V2";

/// Resident models can be shared by multiple store handles.
#[derive(Clone)]
pub struct QwenModels {
    encoder: Arc<Qwen3Embedding>,
    reranker: Arc<Scorer>,
    ranker_dir: PathBuf,
    instruction: String,
    splitter: splitter::Splitter,
    scann_library: PathBuf,
    recall: RecallOptions,
    aspect_limit: usize,
    yuanbao: bool,
    card_tokenizer: Option<yuanbao::CardTokenizer>,
    main_budget: MainBudget,
    max_hops: usize,
    confidence: f32,
    inventory: InventoryOptions,
    delivery_tokens: usize,
}

impl QwenModels {
    fn foreground(&self) -> Option<distilled::Foreground<'static>> {
        use llm::{LlmRole, ResourceKind::LocalGpu};
        let gpu_ranker = match self.reranker.as_ref() {
            Scorer::Local(rankers) => rankers.local_gpu,
            Scorer::Adapter(adapter, _) => adapter.resource_kind() == LocalGpu,
        };
        (self.encoder.local_gpu()
            || gpu_ranker
            || [
                LlmRole::Plan,
                LlmRole::Inventory,
                LlmRole::FollowUp,
                LlmRole::Distill,
            ]
            .iter()
            .any(|&role| self.splitter.router.adapter(role).resource_kind() == LocalGpu))
        .then(|| distilled::ACTIVITY.enter())
    }

    pub fn with_recall_options(mut self, options: RecallOptions) -> Self {
        self.recall = options;
        self
    }

    /// Override the local Qwen3.5-2B endpoint for this set of models.
    pub fn with_splitter(mut self, address: std::net::SocketAddr) -> Result<Self> {
        self.splitter = splitter::Splitter::new(address)?;
        Ok(self)
    }

    /// Total recall rounds including the initial search.
    pub fn with_max_hops(mut self, max_hops: usize) -> Result<Self> {
        if max_hops == 0 {
            return Err(inference_error("max_hops must be positive"));
        }
        self.max_hops = max_hops;
        Ok(self)
    }

    pub fn llm_router(&self) -> &llm::ModelRouter {
        &self.splitter.router
    }

    /// Set the default generation backend and optional per-role overrides.
    pub fn with_llm_router(mut self, router: llm::ModelRouter) -> Self {
        self.splitter = splitter::Splitter::with_router(router);
        self
    }

    /// Override the native ScaNN library location before opening a store.
    pub fn with_scann(mut self, library: impl AsRef<Path>) -> Result<Self> {
        self.scann_library = library.as_ref().canonicalize()?;
        Ok(self)
    }

    /// Configure Qwen3.5-2B and ScaNN alongside the resident ONNX models.
    pub fn load(
        encoder: impl AsRef<Path>,
        reranker: impl AsRef<Path>,
        runtime: impl AsRef<Path>,
        threads: usize,
    ) -> Result<Self> {
        Self::load_with_instruction(encoder, reranker, runtime, threads, None)
    }

    /// Use the memory prompt by default. A custom instruction applies only to Yuanbao.
    pub fn load_with_instruction(
        encoder: impl AsRef<Path>,
        reranker: impl AsRef<Path>,
        runtime: impl AsRef<Path>,
        threads: usize,
        instruction: Option<&str>,
    ) -> Result<Self> {
        Self::load_with_adapters(
            encoder.as_ref(),
            reranker.as_ref(),
            runtime.as_ref(),
            threads,
            instruction,
            None,
            None,
        )
    }

    pub fn with_embedding_adapter(mut self, adapter: impl EmbeddingAdapter + 'static) -> Self {
        self.encoder = Arc::new(self.encoder.with_adapter(Arc::new(adapter)));
        self
    }
    pub fn with_rerank_adapter(mut self, adapter: impl RerankAdapter + 'static) -> Result<Self> {
        self.yuanbao = adapter.is_yuanbao();
        self.main_budget = MainBudget::load(adapter.resource_kind())?;
        self.aspect_limit = positive_setting(
            "MEMORYH_ASPECT_CANDIDATES",
            if self.yuanbao { 16 } else { 40 },
        )?;
        self.card_tokenizer = if self.yuanbao {
            let (p, pinned, _) = yuanbao::Preparer::load(&self.ranker_dir, &self.instruction)?;
            Some(p.card_tokenizer(pinned)?)
        } else {
            None
        };
        self.reranker = Arc::new(Scorer::Adapter(Arc::new(adapter), self.instruction.clone()));
        Ok(self)
    }
    /// Resolve explicit host adapters before environment settings and local model loading.
    pub fn load_with_adapters(
        encoder: &Path,
        reranker: &Path,
        runtime: &Path,
        threads: usize,
        instruction: Option<&str>,
        embedding: Option<Arc<dyn EmbeddingAdapter>>,
        ranking: Option<Arc<dyn RerankAdapter>>,
    ) -> Result<Self> {
        if threads == 0 {
            return Err(inference_error("thread count must be positive"));
        }
        let embedding = match embedding {
            Some(a) => Some(a),
            None => adapters::embedding_from_env()?,
        };
        let ranking = match ranking {
            Some(a) => Some(a),
            None => adapters::rerank_from_env(reranker)?,
        };
        let encoder = Arc::new(match embedding {
            Some(a) => Qwen3Embedding::from_adapter(encoder, a)?,
            None => Qwen3Embedding::load(encoder, runtime, threads)?,
        });
        let task_instruction = instruction.unwrap_or(MEMORY_INSTRUCTION).to_owned();
        let splitter = splitter::Splitter::from_env()?;
        let ranker_path = reranker.to_owned();
        let dir = ranker_path.clone();
        let runtime = runtime.to_owned();
        let instruction = instruction.map(str::to_owned);
        let rank_runtime = runtime.clone();
        let make = move || -> Result<Reranker> {
            Ok(
                if std::env::var_os("MEMORYH_YUANBAO_MPS_DIR").is_some()
                    || dir.join("yuanbao.onnx").try_exists()?
                {
                    Reranker::Yuanbao(Box::new(yuanbao::Yuanbao::load(
                        &dir,
                        &rank_runtime,
                        threads,
                        instruction.as_deref().unwrap_or(MEMORY_INSTRUCTION),
                    )?))
                } else if instruction.is_some() {
                    return Err(inference_error(
                        "custom instruction requires a Yuanbao reranker",
                    ));
                } else {
                    Reranker::MiniLm(Box::new(CrossEncoder::load(&dir, &rank_runtime, threads)?))
                },
            )
        };
        let resource = ranking
            .as_ref()
            .map_or(llm::ResourceKind::LocalGpu, |a| a.resource_kind());
        let (reranker, yuanbao, card_tokenizer) = if let Some(adapter) = ranking {
            let yuanbao = adapter.is_yuanbao();
            let card = if yuanbao {
                let (p, pinned, _) = yuanbao::Preparer::load(reranker, &task_instruction)?;
                Some(p.card_tokenizer(pinned)?)
            } else {
                None
            };
            (
                Scorer::Adapter(adapter, task_instruction.clone()),
                yuanbao,
                card,
            )
        } else {
            let first = make()?;
            let card = match &first {
                Reranker::Yuanbao(y) => Some(y.card_tokenizer()?),
                _ => None,
            };
            let yuanbao = card.is_some();
            let slots =
                positive_setting("MEMORYH_RERANKER_INSTANCES", if yuanbao { 2 } else { 1 })?
                    .min(threads);
            (
                Scorer::Local(Rankers::new(first, make, slots)),
                yuanbao,
                card,
            )
        };
        Ok(Self {
            encoder,
            card_tokenizer,
            yuanbao,
            reranker: Arc::new(reranker),
            ranker_dir: ranker_path,
            instruction: task_instruction,
            splitter,
            scann_library: ScannLibrary::default_path(),
            recall: RecallOptions::default(),
            aspect_limit: positive_setting(
                "MEMORYH_ASPECT_CANDIDATES",
                if yuanbao { 16 } else { 40 },
            )?,
            main_budget: MainBudget::load(resource)?,
            max_hops: positive_setting("MEMORYH_MAX_HOPS", 2)?,
            confidence: match std::env::var("MEMORYH_DIRECT_THRESHOLD") {
                Ok(s) => s
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| inference_error("MEMORYH_DIRECT_THRESHOLD must be finite"))?,
                Err(std::env::VarError::NotPresent) => 2.0,
                Err(e) => return Err(inference_error(e)),
            },
            delivery_tokens: positive_setting("MEMORYH_DELIVERY_TOKENS", 4096)?,
            inventory: InventoryOptions {
                window: positive_setting("MEMORYH_INVENTORY_WINDOW", 40)?,
                budget: Duration::from_secs(
                    positive_setting("MEMORYH_INVENTORY_BUDGET_SECS", 30)? as u64
                ),
            },
        })
    }
}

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
    /// Model submissions in the first retrieval pass, including an adaptive tail if used.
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
    pub split: Duration,
    pub encode: Duration,
    pub recall: Duration,
    /// Wall time to assemble query-local, as-of preference cards. Included in recall.
    pub rollup_time: Duration,
    /// Wall time for vector search across all variants, included in recall.
    pub vector: Duration,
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
    prefixes: BTreeSet<&'a str>,
}

impl SessionWriters {
    fn acquire<'a>(&'a self, mutations: &'a [Mutation]) -> WritingSessions<'a> {
        let prefixes: BTreeSet<_> = mutations
            .iter()
            .filter_map(|m| {
                let key = match m {
                    Mutation::Put(m) | Mutation::Replace { memory: m, .. } => &m.key,
                    Mutation::Retract { key, .. } => key,
                };
                crate::retrieval::context::turn(key).map(|(prefix, _, _)| prefix)
            })
            .collect();
        let mut active = self
            .released
            .wait_while(self.active.lock().unwrap(), |set| {
                prefixes.iter().any(|prefix| set.contains(*prefix))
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
            active.remove(*prefix);
        }
        self.writers.released.notify_all();
    }
}

#[derive(Clone)]
pub struct QwenStore {
    token_cache: Arc<yuanbao::TokenCache>,
    store: SharedStore,
    scann: Arc<VectorIndex>,
    models: QwenModels,
    writers: Arc<SessionWriters>,
    distilled: Option<Arc<distilled::Distiller>>,
}

impl QwenStore {
    pub fn open(path: impl AsRef<Path>, options: Options, models: QwenModels) -> Result<Self> {
        let path = path.as_ref();
        let scann = ScannLibrary::load(&models.scann_library, models.recall)?;
        let store = Store::open(path, options)?;
        bind_model(path, &store, models.encoder.marker())?;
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
        Ok(Self {
            store,
            distilled,
            scann,
            writers: Arc::default(),
            token_cache: Arc::default(),
            models,
        })
    }

    pub fn apply(&self, mutations: &[Mutation]) -> Result<u64> {
        let _foreground = self.models.foreground();
        distilled::validate_originals(mutations)?;
        let _sessions = self.writers.acquire(mutations);
        let mut sessions = self.store.retrieval_snapshot()?.context.sessions.clone();
        let batch = self.encode_turns(&mut sessions, mutations)?;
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
        let _sessions = self.writers.acquire(mutations);
        let mut sessions = self.store.retrieval_snapshot()?.context.sessions.clone();
        crate::inference::ingest_encoded(
            &self.store,
            mutations,
            |batch| self.encode_turns(&mut sessions, batch),
            || self.after_commit(true),
        )
    }

    fn after_commit(&self, bulk: bool) {
        self.scann.after_commit();
        if let Some(d) = &self.distilled {
            d.notify(bulk);
        }
    }

    fn encode_turns(
        &self,
        sessions: &mut SessionAnchors,
        batch: &[Mutation],
    ) -> Result<EncodedBatch> {
        let prepared = crate::retrieval::PreparedText::batch(batch);
        let inputs = batch
            .iter()
            .zip(&prepared)
            .map(|(m, text)| {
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
        let (snapshot, heads, revision) = self.store.retrieval_with_heads()?;
        let base = self.scann.current();
        let read = distilled::ReadSnapshot {
            distiller: self.distilled.as_deref(),
            raw: &snapshot,
            source: &self.store,
            side: &side,
            library: &self.scann.library,
            base: &base,
            heads: &heads,
            revision: revision.revision(),
            context,
        };
        let encode_whole = || {
            let now = Instant::now();
            self.models
                .encoder
                .embed_queries(&[question.to_owned()])
                .map(|v| (v, now.elapsed()))
        };
        let ((plan, split), (mut vectors, mut encode)) =
            std::thread::scope(|scope| -> Result<_> {
                let task = scope.spawn(|| {
                    let now = Instant::now();
                    self.models
                        .splitter
                        .plan(question, context.question_date)
                        .map(|plan| (plan, now.elapsed()))
                });
                let direct = encode_whole();
                Ok((task.join().expect("splitter panicked")?, direct?))
            })?;
        let mut scoring = ScoreStats::default();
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
            .zip(&vectors)
            .enumerate()
            .map(|(i, (v, embedding))| Query {
                text: if i == 0 { &lexical } else { v },
                embedding: Some(embedding),
            })
            .collect();
        let (mut pool, mut expansion) =
            read.recall(&queries, plan.intent, distilled::Stage::First)?;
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
        for lane in &pool.lanes {
            for hit in lane
                .vector
                .iter()
                .take(anchor_count)
                .chain(lane.keyword.iter().take(anchor_count))
            {
                for key in evidence::neighbor_keys(snapshot.key_of(&hit.id)) {
                    if let Some(id) = heads.get(&key) {
                        pool.ids.push(id.clone());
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
        if context.question_date.is_some() {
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
        let mut recall = start.elapsed();
        let candidate_count = records.len();
        let start = Instant::now();
        let turns = records.iter().map(|r| (r.memory.key.as_str(), r)).collect();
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
        let adaptive =
            single_lookup && k <= PROBE && candidate_count.min(limit) > PROBE && !aggregate;
        let gate_start = Instant::now();
        let mut coarse = if candidate_count > limit || adaptive {
            gated_order(&pool.ids, &pool.lanes, self.models.yuanbao)
        } else {
            (0..candidate_count).collect()
        };
        let mut probe = adaptive.then(|| coarse.clone());
        if candidate_count > limit || adaptive {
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
        let mut direct = vec![f32::NEG_INFINITY; candidate_count];
        let ranker = &self.models.reranker;
        let yuanbao = self.models.yuanbao;
        let document_keys = yuanbao.then(|| {
            records
                .iter()
                .zip(&adjacent)
                .map(|(r, neighbors)| yuanbao::DocKey::for_record(context, r, neighbors))
                .collect::<Vec<_>>()
        });
        let mut first_pass_rerank_calls = 0;
        let mut aspect_scores = Vec::new();
        let mut lookup_pairs_skipped = 0;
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
                && admitted
                    .iter()
                    .filter(|&&i| {
                        direct[i].is_finite() && !expansion.summaries.contains_key(&pool.ids[i])
                    })
                    .take(k)
                    .count()
                    == k
                && admitted.iter().any(|&i| {
                    direct[i] >= 4.5f32.max(self.models.confidence)
                        && !expansion.summaries.contains_key(&pool.ids[i])
                        && lookup_covered(question, &plan.keywords, &records[i].memory.body)
                })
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
        if self.models.max_hops > 1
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
                .run(&asked, follow, &records);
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
        let records = order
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
            split,
            encode,
            recall,
            vector: pool.vector_time,
            rerank: start
                .elapsed()
                .saturating_sub(bridge_read + follow_up_time + hop_retrieval + delivery_time),
            model_scoring: scoring.elapsed,
        })
    }
}

#[derive(Clone, Copy)]
struct InventoryOptions {
    window: usize,
    budget: Duration,
}

struct InventoryWindow {
    indices: Vec<usize>,
    slots: usize,
    budget: Duration,
}

impl InventoryOptions {
    fn select(
        self,
        order: &[usize],
        records: &[Record],
        k: usize,
        supports: impl Fn(usize) -> bool,
    ) -> InventoryWindow {
        let head = &order[..order.len().min(self.window)];
        // A user can mention an acquisition in passing in an otherwise weak turn.
        // Repeated sessions leave room in the first round for the next ranked
        // session in the same bounded window. Keep all Top-20 sessions first.
        let mut sessions = HashMap::new();
        for (rank, &i) in head.iter().enumerate() {
            if sessions.len() == evidence::INVENTORY_HEAD {
                break;
            }
            sessions
                .entry(evidence::session_key(&records[i]))
                .or_insert(rank);
        }
        let mut represented = BTreeSet::new();
        let representatives: HashMap<_, _> = head
            .iter()
            .copied()
            .filter_map(|i| {
                let r = &records[i];
                if evidence::role_body(&r.memory.body).0 != Some("user") {
                    return None;
                }
                let session = evidence::session_key(r);
                let &rank = sessions.get(session)?;
                if represented.insert(session) {
                    Some((i, usize::from(rank >= evidence::INVENTORY_HEAD)))
                } else if evidence::turn(&r.memory.key).is_some_and(|(_, n, _)| n == 0) {
                    // Later advice may outrank the opening user turn containing the premise.
                    Some((i, 2))
                } else {
                    None
                }
            })
            .collect();
        let exhaustive = order.len() <= self.window
            || (representatives.is_empty() && !head.iter().any(|&i| supports(i)));
        let mut visits = HashMap::<_, usize>::new();
        // Compute rounds in ranked order, before sorting. Ties keep their input rank.
        let mut schedule: Vec<_> = head
            .iter()
            .copied()
            .filter(|&i| exhaustive || representatives.contains_key(&i) || supports(i))
            .map(|i| {
                let r = &records[i];
                let assistant = matches!(
                    evidence::role_body(&r.memory.body).0,
                    Some("assistant" | "system")
                );
                let visit = visits
                    .entry((assistant, evidence::session_key(r)))
                    .or_default();
                let priority = (
                    representatives.get(&i).copied().unwrap_or(3),
                    assistant,
                    *visit,
                );
                *visit += 1;
                (priority, i)
            })
            .collect();
        schedule.sort_by_key(|(priority, _)| *priority);
        InventoryWindow {
            indices: schedule.into_iter().map(|(_, i)| i).collect(),
            slots: k.min(head.len()),
            budget: self.budget,
        }
    }
}

#[derive(Default)]
struct InventorySelection {
    cached_records: usize,
    online_records: usize,
    facts: BTreeMap<String, BTreeSet<String>>,
    skipped_chunks: usize,
    skipped_matches: usize,
    budget_exhausted: bool,
    fallback: Option<String>,
}

struct CachedInventory<'a> {
    side: &'a distilled::Snapshot,
    yuanbao_scores: Option<&'a [f32]>,
}

fn select_inventory(
    splitter: &splitter::Splitter,
    query: splitter::InventoryQuery<'_>,
    context: &QueryContext,
    records: &[Record],
    order: &mut Vec<usize>,
    window: InventoryWindow,
    cache: Option<CachedInventory<'_>>,
) -> InventorySelection {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut result = InventorySelection::default();
    let Some(deadline) = Instant::now().checked_add(window.budget) else {
        result.fallback = Some("invalid inventory deadline".into());
        return result;
    };
    let mut pending = Vec::new();
    let mut extraction_error = None;
    let (cached, tail): (Vec<_>, Vec<_>) = window.indices.iter().copied().partition(|&i| {
        cache.as_ref().is_some_and(|cache| {
            let side = cache.side;
            records[i].revision <= side.through_revision
                || side.atoms.contains_key(&records[i].memory.id)
        })
    });
    result.cached_records = cached.len();
    result.online_records = tail.len();
    if let Some(CachedInventory {
        side,
        yuanbao_scores,
    }) = cache
    {
        let filters = query.filters;
        if !cached.is_empty() && filters.is_empty() {
            result.fallback =
                Some("Planner supplied no inventory filters for indexed originals".into());
        }
        for i in cached {
            if let Some(atoms) = side.atoms.get(&records[i].memory.id) {
                use splitter::atoms::TopicSupport;
                let support = if yuanbao_scores.is_some_and(|scores| scores[i] >= 2.) {
                    if atoms.len() == 1 && filters.len() == 1 {
                        TopicSupport::StrongSingle
                    } else {
                        TopicSupport::StrongMixed
                    }
                } else {
                    TopicSupport::Tags
                };
                pending.extend(
                    atoms
                        .iter()
                        .filter_map(|a| a.fact(&records[i], context, filters, support))
                        .map(|f| (i, f)),
                );
            }
        }
    }
    // Visit the first chunk of each original before revisiting a long record.
    let mut work: Vec<_> = tail
        .iter()
        .map(|&i| {
            let body = &records[i].memory.body;
            let assistant = evidence::role_body(body).0 == Some("assistant");
            let long = body.len() > splitter::CHUNK_BYTES;
            let list = assistant
                && long
                && body
                    .lines()
                    .filter(|line| {
                        let line = line.trim_start();
                        line.starts_with(['-', '*', '•'])
                            || line
                                .trim_start_matches(|c: char| c.is_ascii_digit())
                                .strip_prefix(['.', ')'])
                                .is_some()
                    })
                    .take(3)
                    .count()
                    >= 3;
            (
                assistant,
                i,
                splitter::chunks(body).take(if list { 1 } else { usize::MAX }),
            )
        })
        .collect();
    let mut facts = vec![BTreeSet::new(); records.len()];
    'rounds: loop {
        let round: Vec<_> = work
            .iter_mut()
            .filter_map(|(priority, i, chunks)| chunks.next().map(|c| (*priority, (*i, c))))
            .collect();
        if round.is_empty() {
            break;
        }
        // Group short statements across originals to share the request.
        if Instant::now() >= deadline {
            result.budget_exhausted = true;
            break 'rounds;
        }
        for tier in round.chunk_by(|a, b| a.0 == b.0) {
            let round: Vec<_> = tier.iter().map(|item| item.1).collect();
            let retry_unsupported = pending.is_empty();
            let sources: Vec<_> = round
                .iter()
                .map(|&(i, text)| splitter::InventoryChunk {
                    text,
                    session: evidence::session_key(&records[i]).to_owned(),
                    day: context.date_of(&records[i]),
                })
                .collect();
            // Keep dated events and the premise that locates them in one source.
            // Independent premises still run concurrently on the available lanes.
            let dated = query.has_date_bound();
            let groups = splitter::InventoryChunk::batches(&sources, |pos| {
                let record = &records[round[pos].0];
                dated
                    && evidence::role_body(&record.memory.body).0 == Some("user")
                    && evidence::turn(&record.memory.key).is_some_and(|(_, turn, _)| turn == 0)
                    && !splitter::single_sentence(sources[pos].text)
            });
            let extract = |range: std::ops::Range<usize>| {
                if Instant::now() >= deadline {
                    return Ok(None);
                }
                splitter
                    .extract_group(query, &sources[range], deadline, retry_unsupported)
                    .map(Some)
            };
            let next = AtomicUsize::new(0);
            let lane = || {
                let mut done = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(group) = groups.get(i) else { break };
                    done.push((i, extract(group.clone())));
                }
                done
            };
            let mut extracted = std::thread::scope(|scope| {
                let lanes = splitter
                    .router
                    .foreground_lanes(llm::LlmRole::Inventory)
                    .min(groups.len());
                let tasks: Vec<_> = (1..lanes).map(|_| scope.spawn(lane)).collect();
                let mut items = lane();
                for task in tasks {
                    items.extend(task.join().expect("inventory extraction panicked"));
                }
                items
            });
            extracted.sort_unstable_by_key(|(i, _)| *i);
            for (range, (_, answer)) in groups.into_iter().zip(extracted) {
                let group = &round[range];
                let extracted = match answer {
                    Ok(Some(items)) => items,
                    Ok(None) => {
                        result.budget_exhausted = true;
                        result.skipped_chunks += group.len();
                        continue;
                    }
                    Err(e) => {
                        extraction_error.get_or_insert_with(|| e.to_string());
                        result.skipped_chunks += group.len();
                        continue;
                    }
                };
                for (&(i, _), extraction) in group.iter().zip(extracted) {
                    result.skipped_chunks += usize::from(extraction.incomplete);
                    pending.extend(extraction.facts.into_iter().map(|item| (i, item)));
                }
            }
        }
    }
    let labels = if result.cached_records > 0 {
        splitter::exact_labels(&pending)
    } else {
        splitter.identify_cluster(query.question, &pending, deadline)
    };
    for ((i, _), label) in pending.into_iter().zip(labels) {
        facts[i].insert(label);
    }
    result.budget_exhausted |= Instant::now() >= deadline;
    if facts.iter().all(BTreeSet::is_empty)
        && (result.skipped_chunks + result.skipped_matches > 0 || result.budget_exhausted)
    {
        result.fallback = extraction_error.or_else(|| {
            Some("No verified inventory evidence within the chunk and time limits".into())
        });
    } else {
        result.facts = window
            .indices
            .iter()
            .map(|&i| (records[i].memory.id.clone(), facts[i].clone()))
            .collect();
        *order = evidence::cover_facts(std::mem::take(order), &facts, window.slots);
    }
    result
}

#[derive(Clone, Copy)]
struct MainBudget {
    initial: usize,
    ceiling: usize,
}

impl MainBudget {
    fn load(resource: llm::ResourceKind) -> Result<Self> {
        if std::env::var_os("MEMORYH_MAIN_CANDIDATES").is_some() {
            let limit = positive_setting("MEMORYH_MAIN_CANDIDATES", 24)?;
            return Ok(Self {
                initial: limit,
                ceiling: limit,
            });
        }
        Ok(Self {
            initial: if resource == llm::ResourceKind::RemoteApi {
                64
            } else {
                24
            },
            ceiling: 64,
        })
    }
}

// One verified match can exhaust a single inventory filter. Only use this
// shortcut on a scored original when the admitted scores also extend below zero.
fn scored_inventory_hit(
    admitted: &[usize],
    direct: &[f32],
    records: &[Record],
    side: &distilled::Snapshot,
    context: &QueryContext,
    filters: &[splitter::atoms::Filter],
) -> bool {
    admitted
        .iter()
        .any(|&i| direct[i] < 0. && !records[i].memory.key.starts_with("__derived__/"))
        && admitted
            .iter()
            .copied()
            .filter(|&i| direct[i] > 0.)
            .any(|i| {
                side.atoms.get(&records[i].memory.id).is_some_and(|rows| {
                    rows.iter().any(|a| {
                        a.fact(
                            &records[i],
                            context,
                            filters,
                            splitter::atoms::TopicSupport::Tags,
                        )
                        .is_some()
                    })
                })
            })
}

fn enough_positive_originals(
    direct: &[f32],
    scopes: &[Vec<usize>],
    aspect_scores: &[f32],
    ids: &[String],
    summaries: &HashMap<String, Record>,
    k: usize,
) -> bool {
    let original_hit = |i: usize, score: f32| score > 0. && !summaries.contains_key(&ids[i]);
    let mut hits: std::collections::HashSet<_> = direct
        .iter()
        .enumerate()
        .filter_map(|(i, &score)| original_hit(i, score).then_some(i))
        .collect();
    let mut remaining = aspect_scores;
    for scope in scopes {
        let (scores, rest) = remaining.split_at(scope.len());
        remaining = rest;
        let mut covered = false;
        for (&i, &score) in scope.iter().zip(scores) {
            if original_hit(i, score) {
                hits.insert(i);
                covered = true;
            }
        }
        if !covered {
            return false;
        }
    }
    hits.len() >= k.min(4)
}

fn positive_setting(name: &str, default: usize) -> Result<usize> {
    match std::env::var_os(name) {
        None => Ok(default),
        Some(s) => s
            .to_str()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| inference_error(format!("{name} must be a positive integer"))),
    }
}

/// Admit complete provenance groups so a rewrite competes against scored
/// originals. Reserve at least a third of the batch for the original recall lanes.
fn prioritize_expansion(
    order: &mut Vec<usize>,
    ids: &[String],
    priority: &[String],
    groups: &HashMap<String, Vec<String>>,
    budget: usize,
) {
    if priority.is_empty() {
        return;
    }
    let capacity = budget - budget.div_ceil(3);
    let mut selected = BTreeSet::<usize>::new();
    let mut promoted = Vec::new();
    for id in priority {
        let group = std::iter::once(id).chain(groups.get(id).into_iter().flatten());
        let additions: Vec<_> = group
            .filter_map(|id| ids.binary_search(id).ok())
            .filter(|i| !selected.contains(i))
            .collect();
        if promoted.len() + additions.len() <= capacity {
            selected.extend(&additions);
            promoted.extend(additions);
        }
    }
    let remaining = order.iter().copied().filter(|i| !selected.contains(i));
    promoted.extend(remaining.clone().filter(|&i| !groups.contains_key(&ids[i])));
    promoted.extend(remaining.filter(|&i| groups.contains_key(&ids[i])));
    *order = promoted;
}

// Ambiguous quantity questions need the larger scoring wave even if the
// planner returned a single lookup. This guard only disables a fast path.
fn aggregate_question(question: &str) -> bool {
    let q = crate::retrieval::normalized_text(question);
    let words = q
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>();
    words
        .windows(2)
        .any(|w| matches!(w, ["how", "many" | "much" | "often"] | ["number", "of"]))
        || words
            .iter()
            .any(|w| matches!(*w, "count" | "total" | "sum" | "combined" | "altogether"))
        || [
            "多少", "几次", "几件", "几个", "几种", "总共", "一共", "合计", "累计",
        ]
        .iter()
        .any(|s| q.contains(s))
}

fn lookup_covered(question: &str, keywords: &[String], body: &str) -> bool {
    let body = body.to_lowercase();
    let covered = |key: &str| {
        let key = key.trim().to_lowercase();
        !key.is_empty()
            && body.match_indices(&key).any(|(i, _)| {
                !key.is_ascii()
                    || (!body[..i].ends_with(|c: char| c.is_ascii_alphanumeric())
                        && !body[i + key.len()..].starts_with(|c: char| c.is_ascii_alphanumeric()))
            })
    };
    !keywords.is_empty()
        && keywords.iter().all(|key| covered(key))
        && question
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.bytes().any(|b| b.is_ascii_digit()))
            .all(covered)
}

fn effective_scores(direct: &[f32], aspects: &[Vec<f32>]) -> Vec<f32> {
    direct
        .iter()
        .enumerate()
        .map(|(i, &s)| aspects.iter().map(|a| a[i]).fold(s, f32::max))
        .collect()
}

fn add_aspect_pairs<'a>(
    pairs: &mut Vec<(&'a str, usize)>,
    scopes: &[Vec<usize>],
    queries: &'a [String],
) {
    for (scope, query) in scopes.iter().zip(queries) {
        pairs.extend(scope.iter().map(|&i| (query.as_str(), i)));
    }
}

/// Reciprocal-rank fusion uses ranks because BM25 and cosine have different scales.
fn fusion_scores(ids: &[String], lanes: &[VariantRecall]) -> Vec<f64> {
    let indices: HashMap<_, _> = ids.iter().enumerate().map(|(i, id)| (id, i)).collect();
    let mut scores = vec![0.0f64; ids.len()];
    for (i, lane) in lanes.iter().enumerate() {
        let weight = if i == 0 {
            1.0
        } else {
            0.5 / (lanes.len() - 1) as f64
        };
        for hits in [&lane.vector, &lane.keyword] {
            for (rank, hit) in hits.iter().enumerate() {
                if let Some(&i) = indices.get(&hit.id) {
                    scores[i] += weight / (61 + rank) as f64;
                }
            }
        }
    }
    scores
}

fn fusion_order(ids: &[String], lanes: &[VariantRecall]) -> Vec<usize> {
    let scores = fusion_scores(ids, lanes);
    let mut order: Vec<_> = (0..ids.len()).collect();
    order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order
}

fn gated_order(ids: &[String], lanes: &[VariantRecall], gate: bool) -> Vec<usize> {
    let mut fused = fusion_order(ids, lanes);
    if !gate || lanes.is_empty() {
        return fused;
    }
    let mut best = vec![f64::NEG_INFINITY; ids.len()];
    for hit in lanes.iter().flat_map(|lane| &lane.vector) {
        if let Ok(i) = ids.binary_search(&hit.id) {
            best[i] = best[i].max(hit.score);
        }
    }
    let mut semantic: Vec<_> = (0..ids.len()).filter(|&i| best[i].is_finite()).collect();
    semantic.sort_unstable_by(|&a, &b| best[b].total_cmp(&best[a]).then(a.cmp(&b)));
    let mut score = vec![0.; ids.len()];
    for (rank, &i) in semantic.iter().enumerate() {
        score[i] = 0.35 / (8 + rank) as f64;
    }
    for (rank, &i) in fused.iter().enumerate() {
        score[i] += 1. / (8 + rank) as f64;
    }
    for lane in lanes {
        for hit in lane
            .keyword
            .iter()
            .take(2)
            .chain(lane.vector.iter().take(2))
        {
            if let Ok(i) = ids.binary_search(&hit.id) {
                score[i] += 0.1;
            }
        }
    }
    fused.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
    fused
}

/// Alternate semantic and lexical ranks, deduplicating before charging the limit.
/// Small pools retain exhaustive aspect scoring, including hits from the other views.
fn aspect_candidates(
    ids: &[String],
    lane: &VariantRecall,
    whole_head: &BTreeSet<&str>,
    limit: usize,
) -> Vec<usize> {
    if ids.len() <= limit {
        return (0..ids.len()).collect();
    }
    let mut selected = BTreeSet::new();
    let mut deferred = Vec::new();
    for rank in 0..lane.vector.len().max(lane.keyword.len()) {
        for hit in [lane.vector.get(rank), lane.keyword.get(rank)]
            .into_iter()
            .flatten()
        {
            let i = ids.binary_search(&hit.id).expect("recall lane ID in union");
            if selected.len() >= limit.div_ceil(2) && whole_head.contains(hit.id.as_str()) {
                deferred.push(i);
            } else {
                selected.insert(i);
            }
            if selected.len() == limit {
                return selected.into_iter().collect();
            }
        }
    }
    for i in deferred {
        selected.insert(i);
        if selected.len() == limit {
            break;
        }
    }
    selected.into_iter().collect()
}

fn bind_model(path: &Path, store: &Store, selected: &str) -> Result<()> {
    const CUSTOM: &str = "MEMORYH_EMBED_SPACE_";
    let known = [MPS_MARKER, FP16_MARKER, Q8_MARKER, MODEL_MARKER];
    let custom;
    let selected = if known.contains(&selected) {
        selected
    } else {
        if selected.is_empty()
            || selected.len() > 160
            || !selected
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        {
            return Err(inference_error("invalid embedding space marker"));
        }
        custom = format!("{CUSTOM}{selected}");
        &custom
    };
    for entry in std::fs::read_dir(path)? {
        let name = entry?.file_name();
        if name
            .to_str()
            .is_some_and(|name| name.starts_with(CUSTOM) && name != selected)
        {
            return Err(inference_error(
                "existing store uses a different embedding space",
            ));
        }
    }
    let fp16 = matches!(selected, MPS_MARKER | FP16_MARKER);
    for marker in [MPS_MARKER, FP16_MARKER, Q8_MARKER, MODEL_MARKER] {
        if fp16 && matches!(marker, MPS_MARKER | FP16_MARKER) {
            continue;
        }
        if marker != selected && path.join(marker).try_exists()? {
            return Err(inference_error(
                "existing store uses a different encoder precision; open it with its original model or re-encode in a new store",
            ));
        }
    }
    let marker = if fp16 && path.join(MPS_MARKER).is_file() {
        path.join(MPS_MARKER)
    } else if fp16 && path.join(FP16_MARKER).is_file() {
        path.join(FP16_MARKER)
    } else {
        path.join(selected)
    };
    if store
        .index
        .retrieval
        .dimension
        .is_some_and(|d| d != encoder::DIMENSION)
        || path.join("QWEN3_EMBEDDING_06B_INT8_V1").try_exists()?
        || path.join("QWEN3_EMBEDDING_06B_MPS_FP16_V1").try_exists()?
        || (store.revision() > 0 && !marker.is_file())
    {
        return Err(inference_error(
            "existing store has a different or unknown embedding model; re-encode its originals in a new Qwen store",
        ));
    }
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&marker)
    {
        Ok(file) => {
            file.sync_all()?;
            File::open(path)?.sync_all()?;
        }
        Err(err) if err.kind() == ErrorKind::AlreadyExists && marker.is_file() => {}
        Err(err) => return Err(err.into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Memory;

    #[test]
    fn bounded_main_batch_scores_the_whole_admitted_source_group() {
        let ids = ["a", "b", "c", "d", "e", "f", "s", "t"].map(str::to_owned);
        let groups = HashMap::from([
            ("s".into(), vec!["a".into(), "b".into()]),
            ("t".into(), vec!["c".into(), "d".into()]),
        ]);
        let priority = ["s", "t", "a", "c", "b", "d"].map(str::to_owned);
        let mut order = vec![5, 4, 2, 3, 0, 1, 6, 7];
        prioritize_expansion(&mut order, &ids, &priority, &groups, 6);
        assert_eq!(&order[..3], &[6, 0, 1]);
        assert!(order[..6].contains(&5) && order[..6].contains(&4));
        assert!(!order[..6].contains(&7));
        order.sort_unstable();
        assert_eq!(order, (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn saturation_counts_distinct_originals_and_requires_each_aspect() {
        let ids = ["a", "b", "c", "d", "summary"].map(str::to_owned);
        let summary = Record {
            revision: 1,
            supersedes: None,
            memory: Memory {
                id: ids[4].clone(),
                key: "__derived__/summary/1".into(),
                source: String::new(),
                body: String::new(),
            },
        };
        let summaries = HashMap::from([(ids[4].clone(), summary)]);
        let enough = |scores: &[f32], aspects: &[Vec<usize>], flat: &[f32], k| {
            enough_positive_originals(scores, aspects, flat, &ids, &summaries, k)
        };
        let scores = [3., 2., 1., -1., 9.];
        assert!(!enough(&scores, &[], &[], 20));
        assert!(enough(&scores, &[], &[], 3));
        let aspects = [vec![0, 4], vec![3]];
        assert!(!enough(&scores, &aspects, &[0., 9., 2.], 20));
        assert!(!enough(&scores, &aspects, &[1., 9., 0.], 20));
        assert!(enough(&scores, &aspects, &[1., 9., 2.], 20));
        assert!(enough(&scores, &aspects, &[1., 9., 2.], 4));
    }

    #[test]
    fn inventory_extracts_supported_candidates_without_losing_slots_or_emptying_weak_pools() {
        let options = InventoryOptions {
            window: 3,
            budget: Duration::from_secs(30),
        };
        let order = [4, 1, 3, 2, 0];
        let records = order.map(|i| Record {
            memory: crate::Memory {
                key: i.to_string(),
                id: i.to_string(),
                source: String::new(),
                body: String::new(),
            },
            revision: 1,
            supersedes: None,
        });
        let selected = options.select(&order, &records, 5, |i| i == 1);
        assert_eq!(selected.indices, [1]);
        assert_eq!(selected.slots, 3);
        assert_eq!(
            options.select(&order, &records, 2, |_| false).indices,
            [4, 1, 3]
        );
        assert_eq!(
            options.select(&order[..2], &records, 2, |_| false).indices,
            [4, 1]
        );
    }
    #[test]
    fn aspect_shortlist_deduplicates_before_charging_the_budget() {
        let ids: Vec<_> = ["a", "b", "c", "d", "e"].map(str::to_owned).to_vec();
        let hit = |id: &str| RecallHit {
            id: id.into(),
            score: 1.,
        };
        let lane = VariantRecall {
            vector: vec![hit("d"), hit("a"), hit("e")],
            keyword: vec![hit("d"), hit("b")],
        };
        assert_eq!(
            aspect_candidates(&ids, &lane, &BTreeSet::new(), 3),
            [0, 1, 3]
        );
        assert_eq!(
            aspect_candidates(&ids, &lane, &BTreeSet::new(), 5),
            [0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn fusion_keeps_cross_channel_winners() {
        let ids = ["a", "b", "c"].map(str::to_owned);
        let hits = |a: &[&str]| {
            a.iter()
                .map(|id| RecallHit {
                    id: id.to_string(),
                    score: 1.,
                })
                .collect()
        };
        let lanes = [VariantRecall {
            vector: hits(&["a", "c"]),
            keyword: hits(&["b", "c"]),
        }];
        assert_eq!(fusion_order(&ids, &lanes), [2, 0, 1]);
    }

    #[test]
    fn different_encoder_cannot_claim_even_an_empty_marked_store() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path(), Options::default()).unwrap();
        bind_model(dir.path(), &store, MPS_MARKER).unwrap();
        assert!(bind_model(dir.path(), &store, MODEL_MARKER).is_err());
        assert!(bind_model(dir.path(), &store, Q8_MARKER).is_err());
        assert!(!dir.path().join(MODEL_MARKER).exists());
    }

    #[test]
    fn portable_fp16_reopens_mac_stores_and_sidecars_in_both_directions() {
        for (a, b) in [(FP16_MARKER, MPS_MARKER), (MPS_MARKER, FP16_MARKER)] {
            let dir = tempfile::tempdir().unwrap();
            let mut store = Store::open(dir.path(), Options::default()).unwrap();
            bind_model(dir.path(), &store, a).unwrap();
            store
                .apply_with_embeddings(
                    &[Mutation::Put(Memory {
                        id: "a".into(),
                        key: "k".into(),
                        source: String::new(),
                        body: "a".into(),
                    })],
                    &[Some(&[1.; encoder::DIMENSION])],
                )
                .unwrap();
            bind_model(dir.path(), &store, b).unwrap();
            assert!(bind_model(dir.path(), &store, Q8_MARKER).is_err());
            assert!(bind_model(dir.path(), &store, MODEL_MARKER).is_err());
        }
    }
    #[test]
    fn rejects_unmarked_vectors_even_with_a_matching_dimension() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = Store::open(dir.path(), Options::default()).unwrap();
        let memory = Memory {
            id: "1".into(),
            key: "k".into(),
            source: "s".into(),
            body: "b".into(),
        };
        store
            .apply_with_embeddings(
                &[Mutation::Put(memory)],
                &[Some(&[1.0; encoder::DIMENSION])],
            )
            .unwrap();
        assert!(bind_model(dir.path(), &store, MODEL_MARKER).is_err());
        assert!(!dir.path().join(MODEL_MARKER).exists());
    }
}
