//! Embedded storage for versioned memories with a bounded RAM cache and a
//! durable, append-only disk tier. All mutations in a batch share one revision.

#[cfg(feature = "engine")]
pub mod engine;
#[cfg(feature = "engine")]
mod inference;
mod metadata;
#[cfg(feature = "python")]
mod python;
pub use metadata::MemoryMeta;
mod retrieval;
mod storage;

#[cfg(any(test, feature = "engine"))]
pub(crate) use retrieval::RetrievalIndex;
pub use retrieval::{
    MemoryFilter, PrefixLeaf, Query, Ranking, SearchMethod, SearchOptions, SearchResult,
    TreeLayout, query_variants,
};
pub(crate) use storage::embedding_values;
pub use storage::{CacheStats, CompactionStats, RevisionCursor, SharedStore, Store};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("database is already open")]
    Locked,
    #[error("memory mutation conflict: {0}")]
    Conflict(String),
    #[error("invalid search query: {0}")]
    InvalidQuery(String),
    #[cfg(feature = "inference")]
    #[error("local inference error: {0}")]
    Embedding(String),
    #[error("corrupt memory store: {0}")]
    Corrupt(String),
    #[error("encoded batch exceeds 64 MiB")]
    BatchTooLarge,
    #[error("sequence exhausted")]
    SequenceExhausted,
    #[error("write outcome is uncertain; reopen the store to recover")]
    RecoveryRequired,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Memory {
    pub meta: Option<Box<MemoryMeta>>,
    pub id: String,
    pub key: String,
    pub source: String,
    pub body: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Mutation {
    /// A new ID for a key with no current memory.
    Put(Memory),
    /// Atomically supersede the current version of the same key.
    Replace { expected_id: String, memory: Memory },
    /// Make a key invisible to current reads, keeping prior versions readable.
    Retract { key: String, expected_id: String },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Record {
    pub memory: Memory,
    pub revision: u64,
    pub supersedes: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Version {
    pub revision: u64,
    /// A missing ID is a retraction.
    pub id: Option<String>,
}

/// How dense vectors are persisted in WAL segments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorStorage {
    /// Persist full FP32 vectors in WAL segments.
    #[default]
    Fp32,
    /// Strip raw FP32 vectors on write and persist compact SQ8 codes with
    /// residual bounds (~4× smaller vector footprint). Uncertain boundary
    /// candidates can be selectively recomputed on demand when an encoder
    /// is attached.
    CompactSq8,
}

impl std::str::FromStr for VectorStorage {
    type Err = String;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fp32" => Ok(Self::Fp32),
            "compact_sq8" | "compact-sq8" | "sq8" => Ok(Self::CompactSq8),
            _ => Err(format!(
                "invalid vector_storage {raw:?} (expected 'fp32' or 'compact_sq8')"
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    /// RAM budget for caching. Zero sends all record reads to disk.
    pub cache_bytes: usize,
    /// Target disk segment length. Oversized batches occupy one whole segment.
    pub segment_bytes: u64,
    /// Persistence format for dense vectors written into WAL segments.
    pub vector_storage: VectorStorage,
}

impl Options {
    pub fn with_vector_storage(mut self, vector_storage: VectorStorage) -> Self {
        self.vector_storage = vector_storage;
        self
    }
}

impl Default for Options {
    fn default() -> Self {
        Self {
            cache_bytes: 16 * 1024 * 1024,
            segment_bytes: 64 * 1024 * 1024,
            vector_storage: VectorStorage::Fp32,
        }
    }
}
