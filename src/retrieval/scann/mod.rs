//! Immutable ScaNN searcher owned by one generation of the Rust index.
mod background;
pub(crate) use background::{ScannBase, VectorIndex};
use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

use crate::{Error, Result};
use libloading::Library;

type Build =
    unsafe extern "C" fn(*const f32, u32, u32, u32, u32, u32, *mut c_char, usize) -> *mut c_void;
type Search = unsafe extern "C" fn(
    *const c_void,
    *const f32,
    u32,
    i32,
    *mut u32,
    *mut f32,
    *mut c_char,
    usize,
) -> i32;
type Destroy = unsafe extern "C" fn(*mut c_void);

/// Each query variant independently retrieves up to these limits before ID deduplication.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RecallOptions {
    pub vector_limit: usize,
    pub keyword_limit: usize,
    /// Use exact dot products through this many active vectors, inclusive.
    pub exact_threshold: u32,
    /// None probes half the partitions (rounded up). Values above the leaf count probe all.
    pub partitions_to_search: Option<u32>,
}

impl Default for RecallOptions {
    fn default() -> Self {
        Self {
            vector_limit: 128,
            keyword_limit: 32,
            exact_threshold: 19_999,
            partitions_to_search: None,
        }
    }
}

pub(crate) struct ScannLibrary {
    pub(super) options: RecallOptions,
    path: PathBuf,
    native: OnceLock<Option<Arc<Native>>>,
}

type Save = unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_char, usize) -> i32;
type Load = unsafe extern "C" fn(*const c_char, *mut c_char, usize) -> *mut c_void;

struct Native {
    save: Option<Save>,
    load: Option<Load>,
    build: Build,
    search: Search,
    destroy: Destroy,
    _library: Library,
}

impl ScannLibrary {
    pub(crate) fn default_path() -> PathBuf {
        std::env::var_os("MEMORYH_SCANN_LIB")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                Path::new("target/scann-eval/deps/build")
                    .join(libloading::library_filename("scann_core"))
            })
    }

    pub(crate) fn load(path: &Path, options: RecallOptions) -> Result<Arc<Self>> {
        if !(1..=i32::MAX as usize).contains(&options.vector_limit)
            || options.keyword_limit == 0
            || options.partitions_to_search == Some(0)
        {
            return Err(scann_error("invalid recall limits or partition count"));
        }
        Ok(Arc::new(Self {
            path: path.into(),
            options,
            native: Default::default(),
        }))
    }

    fn native(&self) -> Option<&Arc<Native>> {
        self.native
            .get_or_init(|| match Native::load(&self.path) {
                Ok(native) => Some(Arc::new(native)),
                Err(e) => {
                    eprintln!("MemoryH using SQ8 for vector search: {e}");
                    None
                }
            })
            .as_ref()
    }
}

impl Native {
    fn load(path: &Path) -> Result<Self> {
        unsafe {
            let lib = Library::new(
                path.canonicalize()
                    .map_err(|err| scann_error(format!("{}: {err}", path.display())))?,
            )
            .map_err(scann_error)?;
            Ok(Self {
                save: lib.get(b"memoryh_scann_save_v1").ok().map(|s| *s),
                load: lib.get(b"memoryh_scann_load_v1").ok().map(|s| *s),
                build: *lib.get(b"memoryh_scann_build_v2").map_err(scann_error)?,
                search: *lib.get(b"memoryh_scann_search_v2").map_err(|err| {
                    scann_error(format!(
                        "rebuild the score-returning bridge with scripts/build-scann.sh ({err})"
                    ))
                })?,
                destroy: *lib.get(b"memoryh_scann_drop_v1").map_err(scann_error)?,
                _library: lib,
            })
        }
    }
}

fn scann_error(error: impl std::fmt::Display) -> Error {
    Error::InvalidQuery(format!("ScaNN: {error}"))
}

// Translate native row numbers through the pinned read snapshot. Even a retired
// and reinserted logical key receives a new document number.
#[derive(serde::Serialize, serde::Deserialize)]
enum DocNumbers {
    Small(Vec<u32>),
    Wide(Vec<u64>),
}
impl DocNumbers {
    fn len(&self) -> usize {
        match self {
            Self::Small(v) => v.len(),
            Self::Wide(v) => v.len(),
        }
    }
    fn get(&self, row: usize) -> Option<u64> {
        match self {
            Self::Small(v) => v.get(row).map(|&n| u64::from(n)),
            Self::Wide(v) => v.get(row).copied(),
        }
    }
}

pub(super) struct ScannVectors {
    lib: Arc<Native>,
    index: NonNull<c_void>,
    ids: DocNumbers,
    dim: u32,
}

// ScannInterface supports concurrent const Search. Rows and the handle are never mutated
// after publication, and the snapshot outlives all searches.
unsafe impl Send for ScannVectors {}
unsafe impl Sync for ScannVectors {}

impl ScannVectors {
    pub(super) fn build<V: AsRef<[f32]>>(
        library: &Arc<ScannLibrary>,
        docs: impl IntoIterator<Item = (u64, V)>,
        dim: usize,
    ) -> Result<Option<Self>> {
        let mut ids = Vec::new();
        let mut rows = Vec::new();
        for (id, v) in docs {
            let v = v.as_ref();
            if v.len() != dim || dim == 0 {
                return Err(scann_error("inconsistent document vector dimensions"));
            }
            ids.push(id);
            rows.extend_from_slice(v);
        }
        Self::build_packed(library, ids, &rows, dim)
    }

    pub(super) fn build_packed(
        library: &Arc<ScannLibrary>,
        ids: Vec<u64>,
        rows: &[f32],
        dim: usize,
    ) -> Result<Option<Self>> {
        if ids.is_empty() {
            return Ok(None);
        }
        let Some(native) = library.native() else {
            return Ok(None);
        };
        let ids = if ids.iter().all(|&n| n <= u64::from(u32::MAX)) {
            DocNumbers::Small(ids.into_iter().map(|n| n as u32).collect())
        } else {
            DocNumbers::Wide(ids)
        };
        let count = u32::try_from(ids.len()).map_err(scann_error)?;
        let dim = u32::try_from(dim).map_err(scann_error)?;
        let mut error = [0; 512];
        // Initialize copies the dense rows into the owned native index.
        let raw = unsafe {
            (native.build)(
                rows.as_ptr(),
                count,
                dim,
                library.options.vector_limit as u32,
                library.options.exact_threshold,
                library.options.partitions_to_search.unwrap_or(0),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let index = NonNull::new(raw).ok_or_else(|| {
            scann_error(unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy())
        })?;
        Ok(Some(Self {
            lib: native.clone(),
            index,
            ids,
            dim,
        }))
    }

    fn path_string(path: &Path) -> Result<std::ffi::CString> {
        std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).map_err(scann_error)
    }

    fn save(&self, path: &Path) -> Result<bool> {
        let Some(save) = self.lib.save else {
            return Ok(false);
        };
        let dir = Self::path_string(path)?;
        let mut error = [0; 512];
        if unsafe {
            save(
                self.index.as_ptr(),
                dir.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        } != 0
        {
            return Err(scann_error(
                unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy(),
            ));
        }
        Ok(true)
    }

    fn restore(lib: &ScannLibrary, path: &Path, ids: DocNumbers, dim: u32) -> Option<Self> {
        let native = lib.native()?;
        let dir = Self::path_string(path).ok()?;
        let mut error = [0; 512];
        let index =
            NonNull::new(unsafe { (native.load?)(dir.as_ptr(), error.as_mut_ptr(), error.len()) })?;
        Some(Self {
            lib: native.clone(),
            index,
            ids,
            dim,
        })
    }

    pub(super) fn search(&self, vector: &[f32], limit: usize) -> Result<Vec<(u64, f64)>> {
        if vector.len() != self.dim as usize {
            return Err(scann_error("query dimension mismatch"));
        }
        let k = i32::try_from(limit.min(self.ids.len())).map_err(scann_error)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut rows = vec![0; k as usize];
        let mut scores = vec![0_f32; k as usize];
        let mut error = [0; 512];
        let n = unsafe {
            (self.lib.search)(
                self.index.as_ptr(),
                vector.as_ptr(),
                self.dim,
                k,
                rows.as_mut_ptr(),
                scores.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if n < 0 || n > k {
            return Err(scann_error(
                unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy(),
            ));
        }
        rows[..n as usize]
            .iter()
            .zip(scores)
            .map(|(&i, score)| {
                self.ids
                    .get(i as usize)
                    .filter(|_| score.is_finite())
                    .map(|id| (id, f64::from(score)))
                    .ok_or_else(|| scann_error("invalid result row"))
            })
            .collect()
    }
}

impl Drop for ScannVectors {
    fn drop(&mut self) {
        unsafe { (self.lib.destroy)(self.index.as_ptr()) };
    }
}
