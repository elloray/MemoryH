//! The model owns its llama context. One mutable borrow covers a prefix and all its rows.
use crate::{Result, inference::inference_error};
use libloading::Library;
use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    path::Path,
    ptr::NonNull,
};

type Open = unsafe extern "C" fn(
    *const c_char,
    bool,
    *mut *mut c_void,
    *mut bool,
    *mut c_char,
    usize,
) -> c_int;
type Prefix = unsafe extern "C" fn(*mut c_void, *const u32, usize, *mut c_char, usize) -> c_int;
type Batch = unsafe extern "C" fn(
    *mut c_void,
    *const *const u32,
    *const u32,
    u32,
    *mut f32,
    usize,
    *mut c_char,
    usize,
) -> c_int;
#[repr(C)]
struct Group {
    prefix: *const u32,
    prefix_len: usize,
    rows: *const *const u32,
    lengths: *const u32,
    count: u32,
}
type Grouped = unsafe extern "C" fn(
    *mut c_void,
    *const Group,
    usize,
    *mut f32,
    usize,
    *mut c_char,
    usize,
) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void);

pub(super) struct Native {
    handle: NonNull<c_void>,
    prefix: Option<Prefix>,
    batch: Batch,
    grouped: Option<Grouped>,
    close: Close,
    width: usize,
    pub q8: bool,
    pending: Vec<f32>,
    _library: Library,
}

// The handle has no thread affinity and every call requires exclusive access to it.
unsafe impl Send for Native {}

fn checked(f: impl FnOnce(*mut c_char, usize) -> c_int) -> Result<()> {
    let mut error = [0; 512];
    if f(error.as_mut_ptr(), error.len()) == 0 {
        return Ok(());
    }
    error[511] = 0;
    Err(inference_error(
        unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy(),
    ))
}

impl Native {
    pub fn open(lib: &Path, model: &Path, embedding: bool) -> Result<Self> {
        let path = CString::new(model.as_os_str().as_encoded_bytes()).map_err(inference_error)?;
        // The package exports this versioned ABI. Resolve every symbol before allocating a handle.
        unsafe {
            let library = Library::new(lib).map_err(inference_error)?;
            let (open, prefix, batch, grouped, close): (
                Open,
                Option<Prefix>,
                Batch,
                Option<Grouped>,
                Close,
            ) = if let Ok(open) = library.get::<Open>(b"memoryh_ggml_open") {
                (
                    *open,
                    None,
                    *library
                        .get(b"memoryh_ggml_embed")
                        .map_err(inference_error)?,
                    Some(
                        *library
                            .get(b"memoryh_ggml_score_grouped")
                            .map_err(inference_error)?,
                    ),
                    *library
                        .get(b"memoryh_ggml_close")
                        .map_err(inference_error)?,
                )
            } else {
                (
                    *library
                        .get(b"memoryh_ggml_open_v1")
                        .map_err(inference_error)?,
                    Some(
                        *library
                            .get(b"memoryh_ggml_prefix_v1")
                            .map_err(inference_error)?,
                    ),
                    *library
                        .get(b"memoryh_ggml_batch_v1")
                        .map_err(inference_error)?,
                    None,
                    *library
                        .get(b"memoryh_ggml_close_v1")
                        .map_err(inference_error)?,
                )
            };
            let mut ptr = std::ptr::null_mut();
            let mut q8 = false;
            checked(|err, size| open(path.as_ptr(), embedding, &mut ptr, &mut q8, err, size))?;
            Ok(Self {
                handle: NonNull::new(ptr).ok_or_else(|| inference_error("null ggml model"))?,
                prefix,
                batch,
                grouped,
                close,
                q8: embedding && q8,
                width: if embedding { 1024 } else { 2 },
                pending: Vec::new(),
                _library: library,
            })
        }
    }
    pub fn score_groups(&mut self, groups: &[(&[u32], Vec<&[u32]>)]) -> Result<Option<Vec<f32>>> {
        let Some(call) = self.grouped else {
            return Ok(None);
        };
        let buffers: Vec<_> = groups
            .iter()
            .map(|(_, rows)| {
                let pointers = rows.iter().map(|r| r.as_ptr()).collect::<Vec<_>>();
                let lengths = rows
                    .iter()
                    .map(|r| u32::try_from(r.len()))
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(inference_error)?;
                Ok((pointers, lengths))
            })
            .collect::<Result<_>>()?;
        let frames = groups
            .iter()
            .zip(&buffers)
            .map(|((prefix, rows), (pointers, lengths))| {
                Ok(Group {
                    prefix: prefix.as_ptr(),
                    prefix_len: prefix.len(),
                    rows: pointers.as_ptr(),
                    lengths: lengths.as_ptr(),
                    count: u32::try_from(rows.len()).map_err(inference_error)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut out = vec![0.; groups.iter().map(|(_, rows)| rows.len()).sum::<usize>() * 2];
        // frames only borrows slices retained by groups and buffers until the call returns.
        checked(|err, size| unsafe {
            call(
                self.handle.as_ptr(),
                frames.as_ptr(),
                frames.len(),
                out.as_mut_ptr(),
                out.len(),
                err,
                size,
            )
        })?;
        Ok(Some(out))
    }
    pub fn prefix(&mut self, ids: &[u32]) -> Result<()> {
        let prefix = self
            .prefix
            .ok_or_else(|| inference_error("ranker requires a grouped prefix"))?;
        checked(|err, size| unsafe {
            prefix(self.handle.as_ptr(), ids.as_ptr(), ids.len(), err, size)
        })
    }
    pub fn send(&mut self, rows: &[impl AsRef<[u32]>]) -> Result<()> {
        let pointers: Vec<_> = rows.iter().map(|r| r.as_ref().as_ptr()).collect();
        let lengths: Vec<_> = rows
            .iter()
            .map(|r| u32::try_from(r.as_ref().len()))
            .collect::<std::result::Result<_, _>>()
            .map_err(inference_error)?;
        let count = u32::try_from(rows.len()).map_err(inference_error)?;
        let start = self.pending.len();
        self.pending.resize(start + rows.len() * self.width, 0.);
        let out = &mut self.pending[start..];
        checked(|err, size| unsafe {
            (self.batch)(
                self.handle.as_ptr(),
                pointers.as_ptr(),
                lengths.as_ptr(),
                count,
                out.as_mut_ptr(),
                out.len(),
                err,
                size,
            )
        })
    }
    pub fn drain(&mut self, count: usize) -> Result<Vec<f32>> {
        if count != self.pending.len() {
            return Err(inference_error("incorrect ggml result size"));
        }
        Ok(std::mem::take(&mut self.pending))
    }
}
impl Drop for Native {
    fn drop(&mut self) {
        unsafe { (self.close)(self.handle.as_ptr()) }
    }
}
