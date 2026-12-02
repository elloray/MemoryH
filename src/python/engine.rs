use super::{Write, mutations, python_error};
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
}

impl EmbeddingAdapter for PythonAdapter {
    fn resource_kind(&self) -> ResourceKind {
        self.resource
    }
    fn marker(&self) -> &'static str {
        FP16_MARKER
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
        true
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
        let output = Python::try_attach(|py| -> PyResult<String> {
            let json = py.import("json")?;
            let args = json.call_method1("loads", (request.to_string(),))?;
            let reply = self.callback.call1(py, (args,))?;
            json.call_method1("dumps", (reply,))?.extract()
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
        })?;
        serde_json::from_str(&output).map_err(CompletionError::failed)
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
    #[pyo3(signature=(path,encoder,reranker,runtime,threads=4,*,callbacks=None))]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        encoder: PathBuf,
        reranker: PathBuf,
        runtime: PathBuf,
        threads: usize,
        callbacks: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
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
            let adapter = PythonAdapter { resource, callback };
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
            MemoryEngine::open(path, Options::default(), models.with_llm_router(router))
                .map(|store| Self(Some(store)))
        })
        .map_err(python_error)
    }
    fn apply(&self, py: Python<'_>, records: Vec<Write>) -> PyResult<u64> {
        let store = self.store()?;
        py.detach(|| store.apply(&mutations(records)))
            .map_err(python_error)
    }
    fn retract(&self, py: Python<'_>, key: String, expected_id: String) -> PyResult<u64> {
        let store = self.store()?;
        py.detach(|| store.apply(&[Mutation::Retract { key, expected_id }]))
            .map_err(python_error)
    }
    #[pyo3(signature=(question,k=None,*,question_date=None))]
    fn search(
        &self,
        py: Python<'_>,
        question: &str,
        k: Option<usize>,
        question_date: Option<&str>,
    ) -> PyResult<Vec<(String, String, String)>> {
        let store = self.store()?;
        let context = dated_context(question_date)?;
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
    #[pyo3(signature=(question,k=None,*,question_date=None,hybrid=false))]
    fn search_blocks(
        &self,
        py: Python<'_>,
        question: &str,
        k: Option<usize>,
        question_date: Option<&str>,
        hybrid: bool,
    ) -> PyResult<Vec<Py<PyDict>>> {
        let store = self.store()?;
        let context = dated_context(question_date)?;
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

fn dated_context(date: Option<&str>) -> PyResult<QueryContext> {
    let question_date = date
        .map(|s| session_date(s).ok_or_else(|| PyValueError::new_err("invalid question_date")))
        .transpose()?;
    Ok(QueryContext {
        question_date,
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
