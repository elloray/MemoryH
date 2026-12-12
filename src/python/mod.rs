#[cfg(feature = "engine")]
mod engine;
use std::path::PathBuf;

use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{
    Error, Memory, MemoryFilter, Mutation, Options, PrefixLeaf, Query, Ranking, Record,
    SearchMethod, SearchOptions, Store, TreeLayout,
};

type QueryInput = (String, Option<Vec<f32>>);
type Write = (String, String, String, String, Option<String>);
type PrefixLayout = Vec<Vec<(String, String)>>;
type PyRanking = (
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
);
type PySearch = (
    PyRanking,
    Vec<PyRanking>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
);

fn compaction_stats(py: Python<'_>, stats: crate::CompactionStats) -> PyResult<Py<PyDict>> {
    let result = PyDict::new(py);
    result.set_item("compacted_segments", stats.compacted_segments)?;
    result.set_item("compacted_vectors", stats.compacted_vectors)?;
    result.set_item("bytes_before", stats.bytes_before)?;
    result.set_item("bytes_after", stats.bytes_after)?;
    Ok(result.unbind())
}

#[pyclass(name = "Store")]
struct PyStore(Option<Store>);

#[pymethods]
impl PyStore {
    #[new]
    #[pyo3(signature = (path, cache_bytes=None, *, uncached_disk=false, block_cache_bytes=0, vector_storage="fp32"))]
    fn new(
        path: PathBuf,
        cache_bytes: Option<usize>,
        uncached_disk: bool,
        block_cache_bytes: usize,
        vector_storage: &str,
    ) -> PyResult<Self> {
        let mut options = Options::default()
            .with_vector_storage(vector_storage.parse().map_err(PyValueError::new_err)?);
        if let Some(bytes) = cache_bytes {
            options.cache_bytes = bytes;
        }
        let mut store =
            Store::open_with_block_cache(path, options, block_cache_bytes).map_err(python_error)?;
        store
            .set_uncached_reads(uncached_disk)
            .map_err(python_error)?;
        Ok(Self(Some(store)))
    }

    fn close(&mut self) {
        self.0 = None;
    }

    /// Rotate the active segment and compact all FP32 vectors into SQ8.
    fn compact_vectors(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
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
        &mut self,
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

    #[pyo3(signature = (records, embeddings=None, *, metadata=None))]
    fn apply(
        &mut self,
        records: Vec<Write>,
        embeddings: Option<Vec<Option<Vec<f32>>>>,
        metadata: Option<&Bound<'_, pyo3::types::PyList>>,
    ) -> PyResult<u64> {
        let mutations = annotated(records, metadata)?;
        let store = self.store()?;
        match embeddings {
            Some(vectors) => {
                let vectors: Vec<_> = vectors.iter().map(Option::as_deref).collect();
                store.apply_with_embeddings(&mutations, &vectors)
            }
            None => store.apply(&mutations),
        }
        .map_err(python_error)
    }

    /// Return up to top_k live records using a single retrieval method.
    #[pyo3(signature = (queries, top_k=5, *, method="flat", beam_width=2, prefixes=None))]
    fn retrieve(
        &mut self,
        py: Python<'_>,
        queries: Vec<QueryInput>,
        top_k: usize,
        method: &str,
        beam_width: usize,
        prefixes: Option<PrefixLayout>,
    ) -> PyResult<Vec<Py<PyDict>>> {
        self.retrieve_filtered(py, queries, top_k, method, beam_width, prefixes, None, None)
    }

    /// Require one namespace (None selects the default) and all supplied tags.
    #[expect(
        clippy::too_many_arguments,
        reason = "Named parameters of the Python API"
    )]
    #[pyo3(signature = (queries, top_k=5, *, method="flat", beam_width=2, prefixes=None, namespace=None, tags=None))]
    fn retrieve_filtered(
        &mut self,
        py: Python<'_>,
        queries: Vec<QueryInput>,
        top_k: usize,
        method: &str,
        beam_width: usize,
        prefixes: Option<PrefixLayout>,
        namespace: Option<String>,
        tags: Option<Vec<String>>,
    ) -> PyResult<Vec<Py<PyDict>>> {
        let method = match method {
            "keywords" => SearchMethod::Keywords,
            "flat" => SearchMethod::Flat,
            "tree" => SearchMethod::Tree,
            _ => {
                return Err(PyValueError::new_err(
                    "method must be keywords, flat or tree",
                ));
            }
        };
        let options = SearchOptions {
            top_k,
            beam_width,
            tree: tree_layout(prefixes),
        };
        let filter = MemoryFilter {
            namespace,
            tags: tags.unwrap_or_default(),
        };
        let store = self.store()?;
        py.detach(|| store.retrieve_filtered(&borrow_queries(&queries), &options, method, &filter))
            .map_err(python_error)?
            .into_iter()
            .map(|r| record_dict(py, r))
            .collect()
    }

    /// Diagnostic rankings, including the complete flat vector order.
    #[pyo3(signature = (queries, top_k, beam_width, prefixes=None))]
    fn search(
        &mut self,
        queries: Vec<QueryInput>,
        top_k: usize,
        beam_width: usize,
        prefixes: Option<PrefixLayout>,
    ) -> PyResult<PySearch> {
        let queries = borrow_queries(&queries);
        let tree = tree_layout(prefixes);
        let result = self
            .store()?
            .search(
                &queries,
                &SearchOptions {
                    top_k,
                    beam_width,
                    tree,
                },
            )
            .map_err(python_error)?;
        Ok((
            ranking(result.whole),
            result.parts.into_iter().map(ranking).collect(),
            result.flat_split,
            result.tree_split,
            result.flat_vector_first,
            result.tree_vector_first,
        ))
    }

    fn visible_keys(&mut self) -> PyResult<Vec<(String, String)>> {
        let store = self.store()?;
        Ok(store
            .visible_keys(store.revision())
            .map_err(python_error)?
            .map(|(key, id)| (id.to_owned(), key.to_owned()))
            .collect())
    }

    fn read(&mut self, id: &str) -> PyResult<Option<(String, String)>> {
        Ok(self
            .store()?
            .get_by_id(id)
            .map_err(python_error)?
            .map(|record| (record.memory.source, record.memory.body)))
    }

    fn cache_stats(&mut self) -> PyResult<(u64, u64, u64)> {
        let stats = self.store()?.cache_stats();
        Ok((stats.hits, stats.misses, stats.disk_reads))
    }

    fn block_cache_stats(&mut self) -> PyResult<(u64, u64)> {
        let stats = self.store()?.cache_stats();
        Ok((stats.block_hits, stats.block_reads))
    }
}

fn borrow_queries(queries: &[QueryInput]) -> Vec<Query<'_>> {
    queries
        .iter()
        .map(|(text, vector)| Query {
            text,
            embedding: vector.as_deref(),
        })
        .collect()
}

fn tree_layout(prefixes: Option<PrefixLayout>) -> TreeLayout {
    match prefixes {
        Some(branches) => TreeLayout::Prefixes(
            branches
                .into_iter()
                .map(|leaves| {
                    leaves
                        .into_iter()
                        .map(|(label, key_prefix)| PrefixLeaf { label, key_prefix })
                        .collect()
                })
                .collect(),
        ),
        None => TreeLayout::Semantic,
    }
}

fn record_dict(py: Python<'_>, r: Record) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("id", r.memory.id)?;
    d.set_item("key", r.memory.key)?;
    d.set_item("source", r.memory.source)?;
    d.set_item("metadata", pythonize::pythonize(py, &r.memory.meta)?)?;
    d.set_item("body", r.memory.body)?;
    d.set_item("revision", r.revision)?;
    d.set_item("supersedes", r.supersedes)?;
    Ok(d.unbind())
}

fn annotated(
    records: Vec<Write>,
    metadata: Option<&Bound<'_, pyo3::types::PyList>>,
) -> PyResult<Vec<Mutation>> {
    let mut ops = mutations(records);
    if let Some(items) = metadata {
        if items.len() != ops.len() {
            return Err(PyValueError::new_err(
                "one metadata slot is required per record",
            ));
        }
        for (op, data) in ops.iter_mut().zip(items.iter()) {
            if data.is_none() {
                continue;
            }
            if let Mutation::Put(m) | Mutation::Replace { memory: m, .. } = op {
                m.meta = Some(Box::new(pythonize::depythonize(&data)?));
            }
        }
    }
    Ok(ops)
}

fn mutations(records: Vec<Write>) -> Vec<Mutation> {
    records
        .into_iter()
        .map(|(id, key, source, body, supersedes)| {
            let memory = Memory {
                meta: None,
                id,
                key,
                source,
                body,
            };
            match supersedes {
                Some(expected_id) => Mutation::Replace {
                    expected_id,
                    memory,
                },
                None => Mutation::Put(memory),
            }
        })
        .collect::<Vec<_>>()
}

impl PyStore {
    fn store(&mut self) -> PyResult<&mut Store> {
        self.0
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("MemoryH store is closed"))
    }
}

fn python_error(error: Error) -> PyErr {
    match error {
        Error::Conflict(_) | Error::InvalidQuery(_) | Error::BatchTooLarge => {
            PyValueError::new_err(error.to_string())
        }
        Error::Io(_) => PyOSError::new_err(error.to_string()),
        _ => PyRuntimeError::new_err(error.to_string()),
    }
}

fn ranking(result: Ranking) -> PyRanking {
    (
        result.lexical,
        result.flat,
        result.tree,
        result.flat_vector,
        result.tree_vector,
        result.routes,
    )
}

#[pyfunction]
fn query_variants(question: &str) -> Vec<String> {
    crate::query_variants(question)
        .into_iter()
        .map(str::to_owned)
        .collect()
}

#[pymodule]
fn memoryh_store(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyStore>()?;
    #[cfg(feature = "engine")]
    module.add_class::<engine::PyMemoryEngine>()?;
    module.add_function(wrap_pyfunction!(query_variants, module)?)?;
    Ok(())
}
