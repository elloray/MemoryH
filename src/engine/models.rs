use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use super::inventory::InventoryOptions;
use super::rerank::CrossEncoder;
use super::scorer::{Rankers, Reranker, Scorer};
use super::{
    DenseEncoder, EmbeddingAdapter, FP16_MARKER, MEMORY_INSTRUCTION, RecallOptions,
    RecomputeOptions, RerankAdapter, adapters, distilled, llm, splitter, yuanbao,
};
use crate::inference::inference_error;
use crate::retrieval::scann::ScannLibrary;
use crate::{Result, Store};

pub(super) const MPS_MARKER: &str = "QWEN3_EMBEDDING_06B_MPS_FP16_V2";
pub(super) const Q8_MARKER: &str = "QWEN3_EMBEDDING_06B_GGML_Q8_0_V1";
pub(super) const MODEL_MARKER: &str = "QWEN3_EMBEDDING_06B_INT8_V2";

/// Resident models can be shared by multiple store handles.
#[derive(Clone)]
pub struct EngineModels {
    pub(super) encoder: Arc<DenseEncoder>,
    pub(super) reranker: Arc<Scorer>,
    pub(super) ranker_dir: PathBuf,
    pub(super) instruction: String,
    pub(super) splitter: splitter::Splitter,
    pub(super) scann_library: PathBuf,
    pub(super) recall: RecallOptions,
    pub(super) recompute: RecomputeOptions,
    derived_views: Option<bool>,
    pub(super) aspect_limit: usize,
    pub(super) yuanbao: bool,
    pub(super) card_tokenizer: Option<yuanbao::CardTokenizer>,
    pub(super) main_budget: MainBudget,
    pub(super) max_hops: usize,
    pub(super) confidence: f32,
    pub(super) inventory: InventoryOptions,
    pub(super) delivery_tokens: usize,
}

impl EngineModels {
    pub(super) fn gpu_ranker(&self) -> bool {
        match self.reranker.as_ref() {
            Scorer::Local(rankers) => rankers.local_gpu,
            Scorer::Adapter(adapter, _) => adapter.resource_kind() == llm::ResourceKind::LocalGpu,
        }
    }

    pub(super) fn foreground(&self) -> Option<distilled::Foreground<'_>> {
        use llm::{LlmRole, ResourceKind::LocalGpu};
        (self.encoder.local_gpu()
            || self.gpu_ranker()
            || [
                LlmRole::Plan,
                LlmRole::Inventory,
                LlmRole::FollowUp,
                LlmRole::Distill,
            ]
            .iter()
            .any(|&role| self.splitter.router.adapter(role).resource_kind() == LocalGpu))
        .then(|| self.splitter.router.activity.enter())
    }

    pub fn with_recall_options(mut self, options: RecallOptions) -> Self {
        self.recall = options;
        self
    }

    /// Select background distillation per engine, overriding MEMORYH_DERIVED_VIEWS.
    pub fn with_derived_views(mut self, enabled: bool) -> Self {
        self.derived_views = Some(enabled);
        self
    }

    pub(super) fn derived_views_enabled(&self) -> Result<bool> {
        if let Some(enabled) = self.derived_views {
            return Ok(enabled);
        }
        match std::env::var("MEMORYH_DERIVED_VIEWS").as_deref() {
            Ok("0") => Ok(false),
            Ok("1") | Err(std::env::VarError::NotPresent) => Ok(true),
            _ => Err(inference_error("MEMORYH_DERIVED_VIEWS must be 0 or 1")),
        }
    }

    pub fn with_recompute_options(mut self, options: RecomputeOptions) -> Self {
        self.recompute = options;
        self
    }

    /// Override the local Qwen3.5-2B endpoint for this set of models.
    pub fn with_splitter(self, address: std::net::SocketAddr) -> Result<Self> {
        Ok(self.with_llm_router(splitter::Splitter::new(address)?.router))
    }

    pub fn with_plan_timeout(mut self, timeout: Duration) -> Result<Self> {
        if timeout.is_zero() || timeout > Duration::from_secs(3600) {
            return Err(inference_error(
                "planner timeout must be positive and at most one hour",
            ));
        }
        self.splitter.plan_timeout = timeout;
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
    pub fn with_llm_router(mut self, mut router: llm::ModelRouter) -> Self {
        router.activity = self.splitter.router.activity.clone();
        self.splitter.router = router;
        self
    }

    /// Override the native ScaNN library location before opening a store.
    pub fn with_scann(mut self, library: impl AsRef<Path>) -> Result<Self> {
        self.scann_library = std::path::absolute(library)?;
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
        self.yuanbao = adapter.calibration().is_some();
        self.main_budget = MainBudget::load(adapter.resource_kind())?;
        self.aspect_limit = positive_setting(
            "MEMORYH_ASPECT_CANDIDATES",
            if self.yuanbao { 16 } else { 40 },
        )?;
        self.card_tokenizer = if adapter.is_yuanbao() {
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
            Some(a) => DenseEncoder::from_adapter(encoder, a)?,
            None => DenseEncoder::load(encoder, runtime, threads)?,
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
                if super::ggml::reranker_dir().is_some() || dir.join("yuanbao.onnx").try_exists()? {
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
            let yuanbao = adapter.calibration().is_some();
            let card = if adapter.is_yuanbao() {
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
            recompute: recompute_from_env()?,
            derived_views: None,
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

#[derive(Clone, Copy)]
pub(super) struct MainBudget {
    pub(super) initial: usize,
    pub(super) ceiling: usize,
}

impl MainBudget {
    pub(super) fn load(resource: llm::ResourceKind) -> Result<Self> {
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

pub(super) fn positive_setting(name: &str, default: usize) -> Result<usize> {
    match std::env::var_os(name) {
        None => Ok(default),
        Some(s) => s
            .to_str()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| inference_error(format!("{name} must be a positive integer"))),
    }
}

fn recompute_from_env() -> Result<RecomputeOptions> {
    let mut opts = RecomputeOptions::default();
    if let Some(s) = std::env::var_os("MEMORYH_COMPACT_RECOMPUTE_BUDGET") {
        opts.max_recompute = s
            .to_str()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or_else(|| {
                inference_error("MEMORYH_COMPACT_RECOMPUTE_BUDGET must be a non-negative integer")
            })?;
    }
    if let Some(s) = std::env::var_os("MEMORYH_COMPACT_RECOMPUTE_SIGMA") {
        let s = s
            .to_str()
            .ok_or_else(|| inference_error("MEMORYH_COMPACT_RECOMPUTE_SIGMA must be UTF-8"))?;
        opts.sigma_multiplier = if s.eq_ignore_ascii_case("inf") || s.eq_ignore_ascii_case("exact")
        {
            f64::INFINITY
        } else {
            s.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| {
                    inference_error(
                        "MEMORYH_COMPACT_RECOMPUTE_SIGMA must be a non-negative number or 'inf'",
                    )
                })?
        };
    }
    Ok(opts)
}

pub(super) fn bind_model(
    path: &Path,
    store: &Store,
    selected: &str,
    dimension: usize,
) -> Result<()> {
    if dimension == 0 {
        return Err(inference_error("embedding dimension must be positive"));
    }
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
        .is_some_and(|d| d != dimension)
        || path.join("QWEN3_EMBEDDING_06B_INT8_V1").try_exists()?
        || path.join("QWEN3_EMBEDDING_06B_MPS_FP16_V1").try_exists()?
        || (store.revision() > 0 && !marker.is_file())
    {
        return Err(inference_error(
            "existing store has a different or unknown embedding model; re-encode its originals in a new store with the selected encoder",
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
