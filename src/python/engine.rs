use super::{Write, annotated, compaction_stats, python_error};
use crate::engine::{
    EmbeddingAdapter, EngineModels, EvidenceMode, FP16_MARKER, MemoryEngine, QueryContext,
    RerankAdapter,
    llm::{CompletionError, LlmAdapter, LlmRole, ResourceKind, StructuredRequest},
    session_date,
};
use crate::{Mutation, Options};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use serde_json::{Value, json};
use std::path::PathBuf;

struct PythonAdapter {
    resource: ResourceKind,
    callback: Py<PyAny>,
    marker: String,
    dimension: usize,
    yuanbao: bool,
    probability: bool,
    concurrency: usize,
}

impl EmbeddingAdapter for PythonAdapter {
    fn resource_kind(&self) -> ResourceKind {
        self.resource
    }
    fn marker(&self) -> &str {
        &self.marker
    }
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn embed(&self, texts: &[&str], timeout: std::time::Duration) -> crate::Result<Vec<Vec<f32>>> {
        Python::try_attach(|py| -> PyResult<_> {
            let request = PyDict::new(py);
            request.set_item("texts", texts.to_vec())?;
            request.set_item("timeout_s", timeout.as_secs_f64())?;
            self.callback.call1(py, (request,))?.extract(py)
        })
        .ok_or_else(|| crate::inference::inference_error("Python interpreter unavailable"))?
        .map_err(crate::inference::inference_error)
    }
}
impl RerankAdapter for PythonAdapter {
    fn resource_kind(&self) -> ResourceKind {
        self.resource
    }
    fn is_yuanbao(&self) -> bool {
        self.yuanbao
    }
    fn concurrency(&self) -> usize {
        self.concurrency
    }
    fn calibration(&self) -> Option<crate::engine::ScoreCalibration> {
        Some(if self.probability {
            crate::engine::ScoreCalibration::Probability
        } else {
            crate::engine::ScoreCalibration::LogOdds
        })
    }
    fn score(
        &self,
        instruction: &str,
        pairs: &[(&str, &str)],
        timeout: std::time::Duration,
    ) -> crate::Result<Vec<f32>> {
        Python::try_attach(|py| -> PyResult<_> {
            let request = PyDict::new(py);
            request.set_item("instruction", instruction)?;
            request.set_item("pairs", pairs.to_vec())?;
            request.set_item("timeout_s", timeout.as_secs_f64())?;
            self.callback.call1(py, (request,))?.extract(py)
        })
        .ok_or_else(|| crate::inference::inference_error("Python interpreter unavailable"))?
        .map_err(crate::inference::inference_error)
    }
}

impl LlmAdapter for PythonAdapter {
    fn resource_kind(&self) -> ResourceKind {
        self.resource
    }
    fn complete(&self, req: StructuredRequest<'_>) -> Result<Value, CompletionError> {
        let request = json!({"role":req.role.as_str(),"instruction":req.instruction,"input":req.input,
            "schema":req.schema.native(),"grammar":req.schema.grammar(),"max_tokens":req.max_tokens,"timeout_s":req.timeout.as_secs_f64()});
        Python::try_attach(|py| -> PyResult<Value> {
            let args = pythonize::pythonize(py, &request)?;
            let reply = self.callback.call1(py, (args,))?;
            Ok(pythonize::depythonize(reply.bind(py))?)
        })
        .ok_or_else(|| CompletionError::failed("Python interpreter unavailable"))?
        .map_err(|err| {
            Python::attach(|py| {
                if err.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) {
                    CompletionError::Timeout
                } else {
                    CompletionError::failed(err)
                }
            })
        })
    }
}

#[pyclass(name = "MemoryEngine")]
pub(super) struct PyMemoryEngine(Option<MemoryEngine>);

impl PyMemoryEngine {
    fn store(&self) -> PyResult<&MemoryEngine> {
        self.0
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("MemoryH store is closed"))
    }
}

#[pymethods]
impl PyMemoryEngine {
    #[new]
    #[pyo3(signature=(path,encoder,reranker,runtime,threads=4,*,callbacks=None,cache_bytes=None,segment_bytes=None,embedding_space=None,embedding_dimension=1024,rerank_family="yuanbao",rerank_concurrency=1,vector_storage="fp32"))]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        encoder: PathBuf,
        reranker: PathBuf,
        runtime: PathBuf,
        threads: usize,
        callbacks: Option<&Bound<'_, PyDict>>,
        cache_bytes: Option<usize>,
        segment_bytes: Option<u64>,
        embedding_space: Option<String>,
        embedding_dimension: usize,
        rerank_family: &str,
        rerank_concurrency: usize,
        vector_storage: &str,
    ) -> PyResult<Self> {
        let mut options = Options::default()
            .with_vector_storage(vector_storage.parse().map_err(PyValueError::new_err)?);
        if let Some(size) = cache_bytes {
            options.cache_bytes = size;
        }
        if let Some(size) = segment_bytes {
            options.segment_bytes = size;
        }
        if embedding_dimension == 0 || (embedding_dimension != 1024 && embedding_space.is_none()) {
            return Err(PyValueError::new_err(
                "set a positive dimension and an embedding_space for a custom space",
            ));
        }
        let (yuanbao, probability) = match rerank_family {
            "yuanbao" => (true, false),
            "log_odds" => (false, false),
            "probability" => (false, true),
            _ => {
                return Err(PyValueError::new_err(
                    "expected yuanbao, log_odds or probability",
                ));
            }
        };
        if !(1..=64).contains(&rerank_concurrency) {
            return Err(PyValueError::new_err("rerank_concurrency must be 1..64"));
        }
        let (mut embedding, mut rerank) = (None, None);
        let mut overrides = Vec::new();
        let mut default = None;
        for (key, val) in callbacks.into_iter().flat_map(|callbacks| callbacks.iter()) {
            let name = key.extract::<String>()?;
            let (resource, callback) = val.extract::<(String, Py<PyAny>)>()?;
            let resource = match resource.as_str() {
                "local_gpu" => ResourceKind::LocalGpu,
                "remote_api" => ResourceKind::RemoteApi,
                _ => return Err(PyValueError::new_err("expected local_gpu or remote_api")),
            };
            if !callback.bind(py).is_callable() {
                return Err(PyValueError::new_err("expected a callable adapter"));
            }
            let adapter = PythonAdapter {
                resource,
                callback,
                marker: embedding_space.as_deref().unwrap_or(FP16_MARKER).into(),
                dimension: embedding_dimension,
                yuanbao,
                probability,
                concurrency: rerank_concurrency,
            };
            match name.as_str() {
                "embedding" => {
                    embedding =
                        Some(std::sync::Arc::new(adapter) as std::sync::Arc<dyn EmbeddingAdapter>)
                }
                "rerank" => {
                    rerank = Some(std::sync::Arc::new(adapter) as std::sync::Arc<dyn RerankAdapter>)
                }
                "default" => default = Some(adapter),
                "plan" => overrides.push((LlmRole::Plan, adapter)),
                "followup" => overrides.push((LlmRole::FollowUp, adapter)),
                "inventory" => overrides.push((LlmRole::Inventory, adapter)),
                "distill" => overrides.push((LlmRole::Distill, adapter)),
                _ => return Err(PyValueError::new_err("unknown LLM role")),
            }
        }
        py.detach(move || {
            let models = EngineModels::load_with_adapters(
                &encoder, &reranker, &runtime, threads, None, embedding, rerank,
            )?;
            let mut router = models.llm_router().clone();
            if let Some(adapter) = default {
                router = router.with_default(adapter);
            }
            for (role, adapter) in overrides {
                router = router.with_role(role, adapter);
            }
            MemoryEngine::open(path, options, models.with_llm_router(router))
                .map(|store| Self(Some(store)))
        })
        .map_err(python_error)
    }
    /// Rotate the active segment and compact all FP32 vectors into SQ8.
    fn compact_vectors(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let store = self.store()?;
        compaction_stats(
            py,
            py.detach(|| store.compact_vectors())
                .map_err(python_error)?,
        )
    }

    /// Compact sealed segments except for the most recent keep_recent_fp32.
    #[pyo3(signature = (keep_recent_fp32=0))]
    fn compact_sealed_vectors(
        &self,
        py: Python<'_>,
        keep_recent_fp32: usize,
    ) -> PyResult<Py<PyDict>> {
        let store = self.store()?;
        compaction_stats(
            py,
            py.detach(|| store.compact_sealed_vectors(keep_recent_fp32))
                .map_err(python_error)?,
        )
    }
    #[pyo3(signature=(records,*,metadata=None))]
    fn apply(
        &self,
        py: Python<'_>,
        records: Vec<Write>,
        metadata: Option<&Bound<'_, pyo3::types::PyList>>,
    ) -> PyResult<u64> {
        let ops = annotated(records, metadata)?;
        let store = self.store()?;
        py.detach(|| store.apply(&ops)).map_err(python_error)
    }
    #[pyo3(signature=(records,*,metadata=None))]
    fn ingest(
        &self,
        py: Python<'_>,
        records: Vec<Write>,
        metadata: Option<&Bound<'_, pyo3::types::PyList>>,
    ) -> PyResult<u64> {
        let ops = annotated(records, metadata)?;
        let store = self.store()?;
        py.detach(|| store.ingest(&ops)).map_err(python_error)
    }

    fn get_at(&self, py: Python<'_>, key: &str, revision: u64) -> PyResult<Option<Py<PyDict>>> {
        let store = self.store()?;
        py.detach(|| store.get_at(key, revision))
            .map_err(python_error)?
            .map(|r| super::record_dict(py, r))
            .transpose()
    }

    fn history(&self, py: Python<'_>, key: &str) -> PyResult<Vec<(u64, Option<String>)>> {
        let store = self.store()?;
        py.detach(|| {
            store
                .history(key)
                .map(|h| h.into_iter().map(|v| (v.revision, v.id)).collect())
        })
        .map_err(python_error)
    }

    fn retract(&self, py: Python<'_>, key: String, expected_id: String) -> PyResult<u64> {
        let store = self.store()?;
        py.detach(|| store.apply(&[Mutation::Retract { key, expected_id }]))
            .map_err(python_error)
    }
    #[pyo3(signature=(question,k=None,*,question_date=None, namespace=None, tags=None, as_of_ms=None))]
    fn search(
        &self,
        py: Python<'_>,
        question: &str,
        k: Option<usize>,
        question_date: Option<&str>,
        namespace: Option<String>,
        tags: Option<Vec<String>>,
        as_of_ms: Option<i64>,
    ) -> PyResult<Vec<(String, String, String)>> {
        let store = self.store()?;
        let context = dated_context(question_date, namespace, tags, as_of_ms)?;
        py.detach(|| {
            store
                .retrieve_profiled_with_context(question, k, &context)
                .map(|result| {
                    result
                        .records
                        .into_iter()
                        .map(|r| (r.memory.id, r.memory.source, r.memory.body))
                        .collect()
                })
        })
        .map_err(python_error)
    }
    /// Budgeted reader evidence with immutable source and anchor IDs.
    #[pyo3(signature=(question,k=None,*,question_date=None,hybrid=false, namespace=None,tags=None,as_of_ms=None))]
    fn search_blocks(
        &self,
        py: Python<'_>,
        question: &str,
        k: Option<usize>,
        question_date: Option<&str>,
        hybrid: bool,
        namespace: Option<String>,
        tags: Option<Vec<String>>,
        as_of_ms: Option<i64>,
    ) -> PyResult<Vec<Py<PyDict>>> {
        let store = self.store()?;
        let context = dated_context(question_date, namespace, tags, as_of_ms)?;
        let mode = if hybrid {
            EvidenceMode::Hybrid
        } else {
            EvidenceMode::OriginalsOnly
        };
        let blocks = py
            .detach(|| {
                store
                    .retrieve_with_options(question, k, &context, mode)
                    .map(|p| p.delivery_blocks)
            })
            .map_err(python_error)?;
        blocks
            .into_iter()
            .map(|block| {
                let row = PyDict::new(py);
                row.set_item("text", block.text)?;
                row.set_item("anchor_ids", block.anchor_ids)?;
                row.set_item("source_ids", block.source_ids)?;
                if let Some(lines) = block.line_sources {
                    row.set_item("line_sources", lines)?;
                }
                Ok(row.unbind())
            })
            .collect()
    }
    fn close(&mut self, py: Python<'_>) {
        py.detach(|| drop(self.0.take()));
    }
}

fn dated_context(
    date: Option<&str>,
    namespace: Option<String>,
    tags: Option<Vec<String>>,
    as_of_ms: Option<i64>,
) -> PyResult<QueryContext> {
    let question_date = date
        .map(|s| session_date(s).ok_or_else(|| PyValueError::new_err("invalid question_date")))
        .transpose()?;
    Ok(QueryContext {
        question_date,
        filter: crate::MemoryFilter {
            namespace,
            tags: tags.unwrap_or_default(),
        },
        as_of_ms,
        ..Default::default()
    })
}

impl Drop for PyMemoryEngine {
    fn drop(&mut self) {
        // A distillation callback may be waiting on the GIL while the worker joins.
        if self.0.is_some()
            && Python::try_attach(|py| self.close(py)).is_none()
            && let Some(store) = self.0.take()
        {
            std::thread::spawn(move || drop(store));
        }
    }
}
