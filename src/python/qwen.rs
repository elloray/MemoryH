use super::{Write, mutations, python_error};
use crate::qwen::{
    QueryContext, QwenModels, QwenStore,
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

#[pyclass(name = "QwenStore")]
pub(super) struct PyQwenStore(Option<QwenStore>);

impl PyQwenStore {
    fn store(&self) -> PyResult<&QwenStore> {
        self.0
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("MemoryH store is closed"))
    }
}

#[pymethods]
impl PyQwenStore {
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
                "default" => default = Some(adapter),
                "plan" => overrides.push((LlmRole::Plan, adapter)),
                "followup" => overrides.push((LlmRole::FollowUp, adapter)),
                "inventory" => overrides.push((LlmRole::Inventory, adapter)),
                "distill" => overrides.push((LlmRole::Distill, adapter)),
                _ => return Err(PyValueError::new_err("unknown LLM role")),
            }
        }
        py.detach(move || {
            let models = QwenModels::load(encoder, reranker, runtime, threads)?;
            let mut router = models.llm_router().clone();
            if let Some(adapter) = default {
                router = router.with_default(adapter);
            }
            for (role, adapter) in overrides {
                router = router.with_role(role, adapter);
            }
            QwenStore::open(path, Options::default(), models.with_llm_router(router))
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
        let question_date = question_date
            .map(|s| session_date(s).ok_or_else(|| PyValueError::new_err("invalid question_date")))
            .transpose()?;
        py.detach(|| {
            let context = QueryContext {
                question_date,
                ..Default::default()
            };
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
    fn close(&mut self, py: Python<'_>) {
        py.detach(|| drop(self.0.take()));
    }
}

impl Drop for PyQwenStore {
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
