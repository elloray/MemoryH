//! Local Qwen semantic recall, independent keyword recall and cross-encoder reranking.
mod distilled;
pub use distilled::{DistilledKind, DistilledMeta, FacetDomain};
mod encoder;
mod evidence;
mod hop;
#[cfg(test)]
mod hop_tests;
mod inventory;
pub mod llm;
mod mps;
mod views;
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

impl Reranker {
    fn score(&mut self, pairs: &[(&str, &str)]) -> Result<Vec<f32>> {
        match self {
            Self::MiniLm(model) => model.score(pairs),
            Self::Yuanbao(model) => model.score(pairs),
        }
    }

    fn score_timed(
        &mut self,
        pairs: &[(&str, &str)],
        elapsed: &mut Duration,
        count: &mut usize,
    ) -> Result<Vec<f32>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let now = Instant::now();
        let _gpu = distilled::ACTIVITY.enter();
        let scores = self.score(pairs)?;
        *elapsed += now.elapsed();
        *count += pairs.len();
        Ok(scores)
    }
}

struct Rankers {
    slots: Vec<Mutex<Option<Reranker>>>,
    load: Box<dyn Fn() -> Result<Reranker> + Send + Sync>,
}

impl Rankers {
    fn new(
        first: Reranker,
        load: impl Fn() -> Result<Reranker> + Send + Sync + 'static,
        n: usize,
    ) -> Self {
        let mut slots = vec![Mutex::new(Some(first))];
        slots.resize_with(n, || Mutex::new(None));
        Self {
            slots,
            load: Box::new(load),
        }
    }
    fn score_timed(
        &self,
        pairs: &[(&str, &str)],
        elapsed: &mut Duration,
        count: &mut usize,
    ) -> Result<Vec<f32>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let mut slot = self
            .slots
            .iter()
            .find_map(|s| s.try_lock().ok())
            .unwrap_or_else(|| self.slots[0].lock().unwrap());
        if slot.is_none() {
            *slot = Some((self.load)()?);
        }
        slot.as_mut().unwrap().score_timed(pairs, elapsed, count)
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
    reranker: Arc<Rankers>,
    splitter: splitter::Splitter,
    scann_library: PathBuf,
    recall: RecallOptions,
    aspect_limit: usize,
    yuanbao: bool,
    card_tokenizer: Option<yuanbao::CardTokenizer>,
    main_limit: usize,
    fast_lookup: bool,
    confidence: f32,
    inventory: InventoryOptions,
    inventory_pool: Arc<rayon::ThreadPool>,
}

impl QwenModels {
    pub fn with_recall_options(mut self, options: RecallOptions) -> Self {
        self.recall = options;
        self
    }

    /// Override the local Qwen3.5-2B endpoint for this set of models.
    pub fn with_splitter(mut self, address: std::net::SocketAddr) -> Result<Self> {
        self.splitter = splitter::Splitter::new(address)?;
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
        let splitter = splitter::Splitter::from_env()?;
        let runtime = runtime.as_ref();
        let dir = reranker.as_ref().to_owned();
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
        let ranker = make()?;
        let yuanbao = matches!(ranker, Reranker::Yuanbao(_));
        Ok(Self {
            encoder: Arc::new(Qwen3Embedding::load(encoder.as_ref(), &runtime, threads)?),
            card_tokenizer: match &ranker {
                Reranker::Yuanbao(model) => Some(model.card_tokenizer()?),
                _ => None,
            },
            yuanbao,
            reranker: Arc::new(Rankers::new(
                ranker,
                make,
                positive_setting("MEMORYH_RERANKER_INSTANCES", if yuanbao { 2 } else { 1 })?
                    .min(threads.max(1)),
            )),

            splitter,
            scann_library: ScannLibrary::default_path(),
            recall: RecallOptions::default(),
            aspect_limit: positive_setting(
                "MEMORYH_ASPECT_CANDIDATES",
                if yuanbao { 16 } else { 40 },
            )?,
            main_limit: positive_setting("MEMORYH_MAIN_CANDIDATES", 24)?,
            fast_lookup: match std::env::var("MEMORYH_FAST_LOOKUP").as_deref() {
                Ok("0") => false,
                Ok("1") | Err(std::env::VarError::NotPresent) => true,
                _ => return Err(inference_error("MEMORYH_FAST_LOOKUP must be 0 or 1")),
            },
            confidence: match std::env::var("MEMORYH_DIRECT_THRESHOLD") {
                Ok(s) => s
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| inference_error("MEMORYH_DIRECT_THRESHOLD must be finite"))?,
                Err(std::env::VarError::NotPresent) => 2.0,
                Err(e) => return Err(inference_error(e)),
            },
            inventory_pool: Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(positive_setting("MEMORYH_SPLITTER_SLOTS", 4)?.min(64))
                    .build()
                    .map_err(inference_error)?,
            ),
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
    /// Eligible rewritten candidates and their immutable original IDs across both hops.
    pub summary_sources: BTreeMap<String, Vec<String>>,
    pub records: Vec<Record>,
    pub variants: Vec<String>,
    pub bm25_keywords: Vec<String>,
    pub neighbor_candidates: usize,
    /// Number of eligible records before same-source summaries and originals compete.
    pub candidate_count: usize,
    /// Evidence order after provenance selection. The first k IDs match records.
    pub ranked_ids: Vec<String>,
    pub scored_pairs: usize,
    /// Time spent admitting first-hop candidates before cross-encoder inference.
    pub gate_time: Duration,
    pub direct_pairs: usize,
    /// Remaining whole-question candidates skipped after a strong grounded lookup hit.
    pub lookup_pairs_skipped: usize,
    pub follow_up_time: Duration,
    pub derived_sources: Vec<String>,
    pub hop2_queries: Vec<String>,
    pub hop2_new_candidates: usize,
    pub hop2_pairs: usize,
    pub hop2_error: Option<String>,
    pub fast_attempted: bool,
    pub split_fallback: bool,
    /// Per variant, in the same order as variants, before candidate deduplication.
    pub recall_lanes: Vec<VariantRecall>,
    pub intent: QueryIntent,
    /// Evidence identities extracted for inventory selection, keyed by candidate ID.
    pub inventory_facts: BTreeMap<String, BTreeSet<String>>,
    pub inventory_skipped_chunks: usize,
    pub inventory_skipped_matches: usize,
    pub inventory_budget_exhausted: bool,
    pub inventory_time: Duration,
    /// Set when the optional inventory stage returned the original reranker order.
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
    store: SharedStore,
    scann: Arc<VectorIndex>,
    models: QwenModels,
    writers: Arc<SessionWriters>,
    views: Option<Arc<views::Views>>,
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
        let views = match std::env::var("MEMORYH_DERIVED_VIEWS").as_deref() {
            Ok("0") => None,
            Ok("1") | Err(std::env::VarError::NotPresent) => {
                Some(Arc::new(views::Views::open_shared(
                    path,
                    store.clone(),
                    views::ViewStore::new(path, Some(models.encoder.marker())),
                )?))
            }
            _ => return Err(inference_error("MEMORYH_DERIVED_VIEWS must be 0 or 1")),
        };
        let distilled = views
            .as_ref()
            .map(|views| {
                distilled::Distiller::open(
                    path,
                    store.clone(),
                    views.db.clone(),
                    models.clone(),
                    scann.library.clone(),
                )
                .map(Arc::new)
            })
            .transpose()?;
        Ok(Self {
            store,
            distilled,
            scann,
            writers: Arc::default(),
            views,
            models,
        })
    }

    pub fn apply(&self, mutations: &[Mutation]) -> Result<u64> {
        views::validate_originals(mutations)?;
        let _sessions = self.writers.acquire(mutations);
        let mut sessions = self.store.retrieval_snapshot()?.context.sessions.clone();
        let batch = self.encode_turns(&mut sessions, mutations)?;
        let revision = batch.commit(&self.store, mutations, mutations.len().max(1))?;
        if !mutations.is_empty() {
            self.after_commit(mutations.len() > 1);
        }
        Ok(revision)
    }

    /// Ordered bulk import in frames of up to 128 mutations, with a shared durability barrier.
    /// An error can leave a committed prefix. Use apply for a single atomic transaction.
    pub fn ingest(&self, mutations: &[Mutation]) -> Result<u64> {
        views::validate_originals(mutations)?;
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
        if let Some(views) = &self.views {
            views.notify();
        }
    }

    fn encode_turns(
        &self,
        sessions: &mut SessionAnchors,
        batch: &[Mutation],
    ) -> Result<EncodedBatch> {
        let mut inputs = Vec::with_capacity(batch.len());
        let mut prepared = Vec::with_capacity(batch.len());
        for m in batch {
            let text = match m {
                Mutation::Put(m) | Mutation::Replace { memory: m, .. } => {
                    Some(crate::retrieval::PreparedText::new(&m.key, &m.body))
                }
                Mutation::Retract { .. } => None,
            };
            inputs.push(sessions.envelope(
                m,
                text.as_ref().map_or(&[], |v| v.anchors.as_slice()),
                |body| self.models.encoder.index_body(body),
            )?);
            prepared.push(text);
        }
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
        if k == Some(0) || question.trim().is_empty() {
            return Ok(SearchProfile {
                evidence_mode: mode,
                ..Default::default()
            });
        }
        let view_snapshot = self.views.as_ref().map(|v| (v, v.snapshot()));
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
        let mut fast = self.models.fast_lookup
            && splitter::simple_lookup(question)
            && !hop::structural_hint(question)
            && self.models.yuanbao;
        let fast_attempted = fast;
        let encode_whole = || {
            let _gpu = distilled::ACTIVITY.enter();
            let now = Instant::now();
            self.models
                .encoder
                .embed(&[question])
                .map(|v| (v, now.elapsed()))
        };
        let ((mut plan, mut split), (whole_vector, mut encode)) = if fast {
            (
                (splitter::Plan::lookup(question), Duration::ZERO),
                encode_whole()?,
            )
        } else {
            std::thread::scope(|scope| -> Result<_> {
                let task = scope.spawn(|| {
                    let now = Instant::now();
                    self.models
                        .splitter
                        .plan(question)
                        .map(|plan| (plan, now.elapsed()))
                });
                let direct = encode_whole();
                Ok((task.join().expect("splitter panicked")?, direct?))
            })?
        };
        let mut model_scoring = Duration::ZERO;
        let mut scored_pairs = 0;
        let mut direct_pairs = 0;
        let mut previous_recall = Duration::ZERO;
        let mut gate_time = Duration::ZERO;
        let mut previous_vector = Duration::ZERO;
        let mut rollup_time = Duration::ZERO;
        let mut previous_rerank = Duration::ZERO;
        let mut prior_query = None;
        let mut prior = HashMap::<String, f32>::new();
        loop {
            let mut vectors = whole_vector.clone();
            let personal = plan.personal_category.is_some();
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
            let category_lane = plan
                .inventory_probe
                .as_ref()
                .and(plan.personal_category.as_deref());
            variants.extend(plan.inventory_probe);
            let k = k.unwrap_or(if plan.intent == QueryIntent::Inventory {
                5
            } else {
                TOP_K
            });
            let now = Instant::now();
            vectors.extend(self.models.encoder.embed_queries(&variants[1..])?);
            encode += now.elapsed();
            let start = Instant::now();
            let lexical = if personal {
                inventory::inventory_lexical(question, &plan.keywords)
            } else {
                std::iter::once(question)
                    .chain(plan.keywords.iter().map(String::as_str))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let queries: Vec<_> = variants
                .iter()
                .zip(&vectors)
                .enumerate()
                .map(|(i, (v, embedding))| Query {
                    text: if i == 0 { &lexical } else { v },
                    embedding: Some(embedding),
                })
                .collect();
            let (mut pool, mut expansion) = read.recall(
                &queries,
                category_lane,
                plan.intent,
                distilled::Stage::First,
            )?;
            let rollup_start = Instant::now();
            let rollups = if let Some(tokens) = &self.models.card_tokenizer {
                let asked = if personal {
                    context.query(&format!(
                        "Which {}",
                        &question.trim_start()["how many ".len()..]
                    ))
                } else {
                    context.query(question)
                };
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
            rollup_time += rollup_start.elapsed();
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
            let mut view = if plan.bridge_needed || plan.intent == QueryIntent::Inventory {
                view_snapshot
                    .as_ref()
                    .map(|(v, baseline)| {
                        v.sources(
                            baseline,
                            question,
                            &plan.keywords,
                            revision,
                            &heads,
                            context,
                        )
                    })
                    .transpose()?
                    .unwrap_or_default()
            } else {
                views::ViewHits::default()
            };
            if !view.candidates.is_empty() {
                pool.ids.extend(view.candidates.iter().cloned());
                pool.ids.sort_unstable();
                pool.ids.dedup();
            }
            pool.ids.extend(expansion.priority.iter().cloned());
            pool.ids.sort_unstable();
            pool.ids.dedup();
            let mut records = read.records(&pool.ids, &expansion)?;
            pool.ids = records.iter().map(|r| r.memory.id.clone()).collect();
            if context.question_date.is_some() {
                let live: std::collections::HashSet<_> =
                    pool.ids.iter().map(String::as_str).collect();
                for lane in &mut pool.lanes {
                    lane.vector.retain(|h| live.contains(h.id.as_str()));
                    lane.keyword.retain(|h| live.contains(h.id.as_str()));
                }
                view.candidates.retain(|id| live.contains(id.as_str()));
                if view.proof.iter().any(|id| !live.contains(id.as_str())) {
                    view.proof.clear();
                    view.resolved_interval = false;
                }
            }
            let mut groups = expansion.groups;
            let gate_start = Instant::now();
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
            gate_time += gate_start.elapsed();
            let lookup_heads = (plan.intent == QueryIntent::Lookup).then_some(&heads);

            let inventory_index = personal.then_some(&snapshot);
            let mut recall = start.elapsed();
            let candidate_count = records.len();
            let start = Instant::now();
            let focus = plan.personal_category.as_deref().map(|category| {
                inventory::InventoryPassages::new(&records, question, category, &plan.keywords)
            });
            let documents = match &focus {
                Some(passages) => passages.documents(context, &records),
                None => evidence::documents(context, &records, plan.bridge_needed),
            };
            let mut documents = documents;
            for (i, r) in records.iter().enumerate() {
                if rollups.contains_key(&r.memory.id) {
                    documents[i] = r.memory.body.clone();
                } else if groups.contains_key(&r.memory.id) {
                    documents[i] = evidence::summary_document(r);
                }
            }
            let mut questions: Vec<_> = variants.iter().map(|q| context.query(q)).collect();
            let asked = context.query(question);
            if personal {
                // Keep the original subject, tense and qualifying actions in the main score.
                let target = &question.trim_start()["how many ".len()..];
                questions[0] = context.query(&format!("Which {target}"));
            }
            let limit = if self.models.yuanbao {
                self.models.main_limit
            } else {
                candidate_count
            };
            let gate_start = Instant::now();
            const PROBE: usize = 16;
            let adaptive = self.models.yuanbao
                && plan.intent == QueryIntent::Lookup
                && !plan.bridge_needed
                && !hop::structural_hint(question)
                && rerank_queries == 1
                && k <= PROBE
                && candidate_count.min(limit) > PROBE;
            let mut coarse = if candidate_count > limit || adaptive {
                gated_order(&pool.ids, &pool.lanes, self.models.yuanbao)
            } else {
                (0..candidate_count).collect()
            };
            let mut probe = adaptive.then(|| coarse.clone());
            if candidate_count > limit && !view.candidates.is_empty() {
                coarse.sort_by_key(|&i| !view.candidates.contains(&pool.ids[i]));
            }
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
            gate_time += gate_start.elapsed();
            let mut direct = vec![f32::NEG_INFINITY; candidate_count];
            let mut pairs = Vec::new();
            let mut indices = Vec::new();
            let ranker = &self.models.reranker;
            let yuanbao = self.models.yuanbao;
            let mut legacy_aspects = Vec::new();
            let mut lookup_pairs_skipped = 0;
            let admitted = &coarse[..coarse.len().min(limit)];
            if prior_query.as_deref() == Some(questions[0].as_str()) {
                for &i in admitted {
                    if let Some(score) = prior.get(&documents[i]) {
                        direct[i] = *score;
                    }
                }
            }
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
            for (stage, wave) in [first, tail.as_slice()].into_iter().enumerate() {
                if wave.is_empty() {
                    continue;
                }
                pairs.clear();
                let start = indices.len();
                for &i in wave {
                    if !direct[i].is_finite() {
                        indices.push(i);
                        pairs.push((questions[0].as_str(), documents[i].as_str()));
                    }
                }
                if !yuanbao {
                    add_aspect_pairs(&mut pairs, &scopes, &questions[1..], &documents);
                }
                let mut scores =
                    ranker.score_timed(&pairs, &mut model_scoring, &mut scored_pairs)?;
                let scored = &indices[start..];
                direct_pairs += scored.len();
                legacy_aspects = scores.split_off(scored.len());
                for (&i, score) in scored.iter().zip(scores) {
                    direct[i] = score;
                }
                if stage == 0
                    && !tail.is_empty()
                    && wave
                        .iter()
                        .filter(|&&i| !expansion.summaries.contains_key(&pool.ids[i]))
                        .take(k)
                        .count()
                        == k
                    && wave.iter().any(|&i| {
                        direct[i] >= 4.5f32.max(self.models.confidence)
                            && !expansion.summaries.contains_key(&pool.ids[i])
                            && lookup_covered(question, &plan.keywords, &records[i].memory.body)
                    })
                {
                    lookup_pairs_skipped = tail.iter().filter(|&&i| !direct[i].is_finite()).count();
                    break;
                }
            }
            let best = direct.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if fast && candidate_count > 0 && best < self.models.confidence {
                prior_query = Some(questions[0].clone());
                for &i in &indices {
                    prior.insert(documents[i].clone(), direct[i]);
                }
                previous_rerank += start.elapsed();
                previous_vector += pool.vector_time;
                previous_recall += recall;
                let now = Instant::now();
                plan = self.models.splitter.plan(question)?;
                split += now.elapsed();
                fast = false;
                continue;
            }
            let mut scopes = scopes;
            let mut skipped_leaders = vec![false; scopes.len()];
            let scores = if yuanbao && !scopes.is_empty() {
                let mut leaders: Vec<_> = (0..candidate_count)
                    .filter(|&i| direct[i] >= self.models.confidence)
                    .collect();
                leaders.sort_by(|&a, &b| direct[b].total_cmp(&direct[a]));
                leaders.truncate(k.min(8));
                for (scope, skipped) in scopes.iter_mut().zip(&mut skipped_leaders) {
                    let before = scope.len();
                    scope.retain(|i| !leaders.contains(i));
                    *skipped = scope.len() != before;
                }
                pairs.clear();
                add_aspect_pairs(&mut pairs, &scopes, &questions[1..], &documents);
                ranker.score_timed(&pairs, &mut model_scoring, &mut scored_pairs)?
            } else {
                legacy_aspects
            };

            let mut remaining = scores.as_slice();
            let mut aspects: Vec<_> = scopes
                .iter()
                .zip(skipped_leaders)
                .map(|(scope, skipped)| {
                    let (subset, rest) = remaining.split_at(scope.len());
                    remaining = rest;
                    let mut aligned = vec![f32::NEG_INFINITY; candidate_count];
                    if skipped && subset.iter().all(|&score| score < 0.) {
                        return aligned;
                    }
                    for (&i, &score) in scope.iter().zip(subset) {
                        aligned[i] = score;
                    }
                    aligned
                })
                .collect();
            let mut order = evidence::evidence_order(&direct, &aspects, coarse);
            if lookup_pairs_skipped > 0 {
                order.retain(|&i| direct[i].is_finite());
            }
            let relevance = effective_scores(&direct, &aspects);
            evidence::diversify(&mut order, &records, &relevance, k);
            evidence::retain_channel_winners(&mut order, &pool.ids, &pool.lanes[0], &relevance, k);
            if let (Some(passages), Some(index)) = (&focus, inventory_index) {
                let vectors = pool
                    .ids
                    .iter()
                    .map(|id| index.embedding_of(id))
                    .collect::<Vec<_>>();
                passages.fuse(&mut order, &records, &pool.lanes[0], &vectors);
            }
            let inventory_start = Instant::now();
            let inventory = if plan.intent == QueryIntent::Inventory {
                let relevant = |i: usize| {
                    !yuanbao || direct[i] >= 0. || aspects.iter().any(|scores| scores[i] >= 0.)
                };
                let originals_and_atoms: Vec<_> = order
                    .iter()
                    .copied()
                    .filter(|&i| !rollups.contains_key(&pool.ids[i]))
                    .collect();
                let mut window = self.models.inventory.select(&originals_and_atoms, k, |i| {
                    relevant(i) || focus.as_ref().is_some_and(|p| p.supports(i))
                });
                let extraction_focus = focus.as_ref().filter(|p| {
                    candidate_count > self.models.inventory.window
                        && window
                            .indices
                            .iter()
                            .filter(|&&i| p.best(i).is_some())
                            .take(4)
                            .count()
                            == 4
                });
                if let Some(passages) = extraction_focus {
                    passages.select_sources(&mut window.indices, &records, window.slots, relevant);
                }
                if side.through_revision == revision.revision() {
                    window.settled = read.inventory_items(question, &records, &window.indices);
                }
                self.models.inventory_pool.install(|| {
                    select_inventory(
                        &self.models.splitter,
                        &asked,
                        context,
                        &records,
                        &mut order,
                        window,
                        extraction_focus,
                    )
                })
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
            let mut pinned = None;
            if yuanbao
                && !(plan.intent == QueryIntent::Lookup && view.resolved_interval)
                && !view.supported_chain(&pool.ids, &direct)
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
                clues.extend(view.proof.iter().cloned());
                let snippets = hop::snippets(&order, &records, &documents, &clues, context);
                let since = Instant::now();
                let follow = self.models.splitter.follow_up(question, &snippets);
                follow_up_time = since.elapsed();
                let result = follow.and_then(|f| {
                    f.map(|f| {
                        hop::HopSearch {
                            store: self,
                            read: &read,
                            intent: plan.intent,
                        }
                        .run(&asked, f, &records)
                    })
                    .transpose()
                });
                match result {
                    Ok(Some(next)) => {
                        groups.extend(next.groups);
                        hop2_queries = next.queries;
                        hop2_new_candidates = next.records.len();
                        hop2_pairs = next.pairs;
                        direct_pairs += next.direct.len();
                        scored_pairs += next.pairs;
                        model_scoring += next.scoring;
                        hop_retrieval = next.encode + next.recall;
                        encode += next.encode;
                        recall += next.recall;
                        pool.vector_time += next.vector;
                        variants.extend(hop2_queries.iter().cloned());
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
                        order.extend(candidate_count..records.len());
                        order = evidence::evidence_order(&direct, &aspects, order);
                        let relevance = effective_scores(&direct, &aspects);
                        evidence::diversify(&mut order, &records, &relevance, k);
                        evidence::retain_channel_winners(
                            &mut order,
                            &pool.ids,
                            &pool.lanes[0],
                            &relevance,
                            k,
                        );
                        pinned = hop::pin(&mut order, anchor, &aspects[start_aspect..])
                            .map(|target| (anchor, target));
                    }
                    Err(e) => hop2_error = Some(e.to_string()),
                    Ok(None) => {}
                }
            }
            let mut bridge_read = Duration::ZERO;
            if let Some(heads) = lookup_heads {
                let extra =
                    evidence::lookup_bridges(&mut order, &records, heads, &direct, &aspects, k);
                if !extra.is_empty() {
                    let read = Instant::now();
                    records.extend(self.store.recalled_records(&extra)?);
                    bridge_read = read.elapsed();
                    recall += bridge_read;
                    neighbor_candidates += extra.len();
                    pool.ids.extend(extra);
                }
            }
            if let Some((anchor, target)) = pinned {
                for (pos, id) in [anchor, target].into_iter().enumerate() {
                    let at = order.iter().position(|i| *i == id).unwrap();
                    order[pos..=at].rotate_right(1);
                }
            }
            if plan.intent != QueryIntent::Inventory {
                view.promote(&mut order, &records, k, pinned);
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
            order = evidence::select_with_rollups(
                order, &pool.ids, &groups, &rollups, &relevance, mode,
            );
            for (id, card) in rollups {
                groups.insert(id, card.sources);
            }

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
            return Ok(SearchProfile {
                evidence_mode: mode,
                rollup_time,
                distilled_through_revision: side.through_revision,
                summary_sources: groups.into_iter().collect(),
                records,
                variants,
                bm25_keywords: plan.keywords,
                neighbor_candidates,
                candidate_count: total_candidates,
                ranked_ids,
                scored_pairs,
                direct_pairs,
                lookup_pairs_skipped,
                gate_time,
                derived_sources: view.candidates,
                follow_up_time,
                hop2_queries,
                hop2_new_candidates,
                hop2_pairs,
                hop2_error,
                fast_attempted,
                split_fallback: fast_attempted && !fast,
                recall_lanes: pool.lanes,
                intent: plan.intent,
                inventory_facts: inventory.facts,
                inventory_skipped_chunks: inventory.skipped_chunks,
                inventory_skipped_matches: inventory.skipped_matches,
                inventory_budget_exhausted: inventory.budget_exhausted,
                inventory_time,
                inventory_fallback: inventory.fallback,
                split,
                encode,
                recall: recall + previous_recall,
                vector: pool.vector_time + previous_vector,
                rerank: previous_rerank
                    + start
                        .elapsed()
                        .saturating_sub(bridge_read + follow_up_time + hop_retrieval),
                model_scoring,
            });
        }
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
    settled: BTreeMap<usize, splitter::InventoryFact>,
    budget: Duration,
}

impl InventoryOptions {
    fn select(
        self,
        order: &[usize],
        k: usize,
        supports: impl Fn(usize) -> bool,
    ) -> InventoryWindow {
        let head = &order[..order.len().min(self.window)];
        // In a large pool the diversity step can bring clearly off-topic turns into
        // the head. Use Yuanbao's existing yes/no decision for fact extraction only.
        let mut indices: Vec<_> = head
            .iter()
            .copied()
            .filter(|&i| order.len() <= self.window || supports(i))
            .collect();
        if indices.is_empty() {
            indices.extend_from_slice(head);
        }
        InventoryWindow {
            indices,
            slots: k.min(head.len()),
            settled: Default::default(),
            budget: self.budget,
        }
    }
}

#[derive(Default)]
struct InventorySelection {
    facts: BTreeMap<String, BTreeSet<String>>,
    skipped_chunks: usize,
    skipped_matches: usize,
    budget_exhausted: bool,
    fallback: Option<String>,
}

fn select_inventory(
    splitter: &splitter::Splitter,
    asked: &str,
    context: &QueryContext,
    records: &[Record],
    order: &mut Vec<usize>,
    mut window: InventoryWindow,
    focus: Option<&inventory::InventoryPassages<'_>>,
) -> InventorySelection {
    use llm::CompletionError;
    let mut result = InventorySelection::default();
    let Some(deadline) = Instant::now().checked_add(window.budget) else {
        result.fallback = Some("invalid inventory deadline".into());
        return result;
    };
    // Visit the first chunk of each original before revisiting a long record.
    let mut work: Vec<_> = window
        .indices
        .iter()
        .filter(|i| !window.settled.contains_key(i))
        .map(|&i| {
            let body = &records[i].memory.body;
            let assistant = body
                .split_once(':')
                .is_some_and(|(speaker, _)| speaker.trim().eq_ignore_ascii_case("assistant"));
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
                (assistant, long),
                i,
                splitter::chunks(focus.and_then(|p| p.best(i)).unwrap_or(body)).take(if list {
                    1
                } else {
                    usize::MAX
                }),
            )
        })
        .collect();
    work.sort_by_key(|(priority, _, _)| *priority);
    let mut known = Vec::new();
    let mut pending: Vec<_> = std::mem::take(&mut window.settled).into_iter().collect();
    let batch_identity = focus.is_some() || !pending.is_empty() || window.indices.len() > 4;
    let mut facts = vec![BTreeSet::new(); records.len()];
    'rounds: loop {
        let batch: Vec<_> = work
            .iter_mut()
            .filter_map(|(priority, i, chunks)| chunks.next().map(|c| (*priority, *i, c)))
            .collect();
        if batch.is_empty() {
            break;
        }
        for tier in batch.chunk_by(|a, b| a.0 == b.0) {
            let (lists, round): (Vec<_>, Vec<_>) = tier
                .iter()
                .map(|&(_, i, c)| (i, c))
                .partition(|&(i, text)| focus.is_some_and(|p| p.enumerates(i, text)));
            // Give an explicit list its own item-array extraction. Group short
            // statements across the remaining originals to share the request.
            use rayon::prelude::*;
            let groups: Vec<_> = lists
                .chunks(1)
                .map(|g| (g, false))
                .chain(round.chunks(4).map(|g| (g, true)))
                .collect();
            if Instant::now() >= deadline {
                result.budget_exhausted = true;
                break 'rounds;
            }
            let answers: Vec<_> = groups
                .par_iter()
                .map(|&(group, compact)| {
                    if Instant::now() >= deadline {
                        return Ok(None);
                    }
                    let sources: Vec<_> = group
                        .iter()
                        .map(|&(i, text)| splitter::InventoryChunk {
                            // A short original can name the category or owner in the sentence before its list.
                            text: if !compact
                                && records[i].memory.body.len() <= splitter::CHUNK_BYTES
                            {
                                &records[i].memory.body
                            } else {
                                text
                            },
                            header: context.header(&records[i]),
                            day: context.date_of(&records[i]),
                        })
                        .collect();
                    let personal_statements = compact
                        && focus.is_some_and(|p| {
                            group.iter().all(|&(i, text)| p.best(i) == Some(text))
                        });
                    splitter
                        .extract_group(asked, &sources, deadline, personal_statements)
                        .map(Some)
                })
                .collect();
            for ((group, _), answer) in groups.into_iter().zip(answers) {
                let extracted = match answer {
                    Ok(Some(groups)) => groups,
                    Ok(None) => {
                        result.budget_exhausted = true;
                        result.skipped_chunks += group.len();
                        continue;
                    }
                    Err(error) => {
                        result.fallback = Some(error.to_string());
                        return result;
                    }
                };
                for (&(i, _), extraction) in group.iter().zip(extracted) {
                    let splitter::ExtractedChunk::Verified(items) = extraction else {
                        result.skipped_chunks += 1;
                        continue;
                    };
                    if batch_identity {
                        pending.extend(items.into_iter().map(|fact| (i, fact)));
                        continue;
                    }
                    for item in items {
                        match splitter.identify(asked, item, &mut known, deadline) {
                            Ok(identity) => {
                                facts[i].insert(identity);
                            }
                            Err(CompletionError::Timeout) => result.skipped_matches += 1,
                            Err(error) => {
                                result.fallback = Some(crate::Error::from(error).to_string());
                                return result;
                            }
                        }
                    }
                }
            }
        }
    }
    if !pending.is_empty() {
        match splitter.identify_batch(asked, &pending, deadline) {
            Ok(identities) => {
                for ((i, _), identity) in pending.into_iter().zip(identities) {
                    if let Some(id) = identity {
                        facts[i].insert(id);
                    } else {
                        result.skipped_matches += 1;
                    }
                }
            }
            Err(error) => {
                result.fallback = Some(error.to_string());
                return result;
            }
        }
    }
    result.budget_exhausted |= Instant::now() >= deadline;
    if facts.iter().all(BTreeSet::is_empty)
        && (result.skipped_chunks + result.skipped_matches > 0 || result.budget_exhausted)
    {
        result.fallback =
            Some("No verified inventory evidence within the chunk and time limits".into());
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

fn lookup_covered(question: &str, keywords: &[String], body: &str) -> bool {
    let derived;
    let keys = if keywords.is_empty() {
        derived = inventory::inventory_terms(question).collect::<Vec<_>>();
        &derived
    } else {
        keywords
    };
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
    !keys.is_empty()
        && keys.iter().all(|key| covered(key))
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
    pairs: &mut Vec<(&'a str, &'a str)>,
    scopes: &[Vec<usize>],
    queries: &'a [String],
    documents: &'a [String],
) {
    for (scope, query) in scopes.iter().zip(queries) {
        pairs.extend(
            scope
                .iter()
                .map(|&i| (query.as_str(), documents[i].as_str())),
        );
    }
}

/// Reciprocal-rank fusion uses ranks because BM25 and cosine have different scales.
fn fusion_order(ids: &[String], lanes: &[VariantRecall]) -> Vec<usize> {
    let mut scores = vec![0.0f64; ids.len()];
    for (i, lane) in lanes.iter().enumerate() {
        let weight = if i == 0 {
            1.0
        } else {
            0.5 / (lanes.len() - 1) as f64
        };
        for hits in [&lane.vector, &lane.keyword] {
            for (rank, hit) in hits.iter().enumerate() {
                scores[ids.binary_search(&hit.id).expect("recall ID in pool")] +=
                    weight / (61 + rank) as f64;
            }
        }
    }
    let mut order: Vec<_> = (0..ids.len()).collect();
    order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order
}

/// Blend cross-channel rank with the strongest available cosine across the question and its aspects.
/// Keep leading lexical and semantic hits even if only one channel found them.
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
    for marker in [MPS_MARKER, Q8_MARKER, MODEL_MARKER] {
        if marker != selected && path.join(marker).try_exists()? {
            return Err(inference_error(
                "existing store uses a different encoder precision; open it with its original model or re-encode in a new store",
            ));
        }
    }
    let marker = path.join(selected);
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
    fn inventory_extracts_supported_candidates_without_losing_slots_or_emptying_weak_pools() {
        let options = InventoryOptions {
            window: 3,
            budget: Duration::from_secs(30),
        };
        let order = [4, 1, 3, 2, 0];
        let selected = options.select(&order, 5, |i| i == 1);
        assert_eq!(selected.indices, [1]);
        assert_eq!(selected.slots, 3);
        assert_eq!(options.select(&order, 2, |_| false).indices, [4, 1, 3]);
        assert_eq!(options.select(&order[..2], 2, |_| false).indices, [4, 1]);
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
    fn router_and_fusion_keep_complex_queries_and_cross_channel_winners() {
        for text in [
            "When did I move?",
            "When did I first visit?",
            "Which cafe did I visit last Tuesday?",
            "What brand of laptop did I buy?",
            "Did I prefer the window seat?",
            "Where have I lived since 2022?",
            "What was my best time?",
            "我的钥匙在哪里？",
            "What color was my coat?",
        ] {
            assert!(splitter::simple_lookup(text), "{text}");
        }
        for text in [
            "When did I move and where did I work?",
            "How many coats did I buy?",
            "Where should I go?",
            "Which cafe is best for me?",
            "Where have I worked since I moved?",
            "Which city did I visit more often?",
            "我的钥匙和电脑在哪里？",
            "比较两个班次分别几点到？",
            "推荐我去哪？",
            "列出我买过的书",
        ] {
            assert!(!splitter::simple_lookup(text), "{text}");
        }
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
