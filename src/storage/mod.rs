mod cache;
pub(crate) mod checkpoint;
pub(crate) mod format;
mod group;
mod index;
mod journal;
pub(crate) mod log;

use std::path::Path;
use std::sync::{Arc, Mutex};

pub use cache::CacheStats;
use cache::{BLOCK_SIZE, BlockCache, Cache};
use format::{Operation, decode_batch, decode_operation, encode_batch_with_storage};
pub use group::SharedStore;
pub(crate) use index::{Index, RecordLocation, embedding_values, owned_mutations, visible_version};
pub use journal::RevisionCursor;
pub use log::CompactionStats;
use log::{Log, LogReader};

use crate::{
    Error, Memory, Mutation, Options, Query, Record, Result, SearchMethod, SearchOptions,
    SearchResult, VectorStorage, Version, retrieval,
};

/// The exclusive handle to a MemoryH directory. The handle releases its file
/// lock when dropped. Calls on the same handle are serialized by the caller.
pub struct Store {
    pub(super) log: Log,
    pub(crate) index: Index,
    pub(super) reader: Arc<Mutex<RecordReader>>,
    pub(super) recovery_required: bool,
    pub(super) vector_storage: VectorStorage,
}

pub(super) struct RecordReader {
    pub(super) log: LogReader,
    pub(super) cache: Cache,
    pub(super) blocks: Option<BlockCache>,
}

impl Store {
    pub fn open(path: impl AsRef<Path>, options: Options) -> Result<Self> {
        Self::open_with_block_cache(path, options, 0)
    }

    /// Reserve part of the RAM budget for aligned 4 KiB disk blocks. Records
    /// larger than a block use the exact-read path. A zero block budget
    /// selects record-only caching.
    pub fn open_with_block_cache(
        path: impl AsRef<Path>,
        options: Options,
        block_cache_bytes: usize,
    ) -> Result<Self> {
        let record_cache_bytes = options
            .cache_bytes
            .checked_sub(block_cache_bytes)
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "block budget exceeds total cache budget",
                )
            })?;
        let blocks = BlockCache::new(block_cache_bytes)?;
        let mut index = Index {
            delta: cfg!(all(unix, target_endian = "little")).then(checkpoint::Delta::default),
            ..Default::default()
        };
        let log = Log::open(path.as_ref(), options.segment_bytes, &mut index)?;
        Ok(Self {
            reader: Arc::new(Mutex::new(RecordReader {
                log: log.reader(),
                cache: Cache::new(record_cache_bytes),
                blocks,
            })),
            log,
            index,
            recovery_required: false,
            vector_storage: options.vector_storage,
        })
    }

    pub fn vector_storage(&self) -> VectorStorage {
        self.vector_storage
    }

    /// Strip raw FP32 vectors from cold sealed WAL segments into compact SQ8
    /// format, keeping the most recent `keep_recent_fp32` sealed segments (and
    /// the active tail) untouched.
    pub fn compact_sealed_vectors(&mut self, keep_recent_fp32: usize) -> Result<CompactionStats> {
        self.ensure_available()?;
        let stats = self
            .log
            .compact_sealed_segments(keep_recent_fp32, &mut self.index)?;
        if stats.compacted_segments > 0 {
            let mut reader = self.reader.lock().unwrap();
            reader.log.clear_handles();
            if let Some(blocks) = &mut reader.blocks {
                blocks.clear();
            }
        }
        Ok(stats)
    }

    /// Rotate the active segment if non-empty and strip raw FP32 vectors from
    /// all sealed segments into compact SQ8 format.
    pub fn compact_vectors(&mut self) -> Result<CompactionStats> {
        self.ensure_available()?;
        self.log.rotate_for_compaction(&mut self.index)?;
        self.compact_sealed_vectors(0)
    }

    pub fn revision(&self) -> u64 {
        self.index.revision
    }

    /// Validate a batch, sync it to disk, then advance the visible revision.
    /// If a write or sync fails, drop this handle and reopen before retrying.
    pub fn apply(&mut self, mutations: &[Mutation]) -> Result<u64> {
        self.commit(mutations, None)
    }

    /// Persist supplied embeddings in the same transaction as their records.
    /// Each entry corresponds to one mutation. A store uses one vector dimension.
    pub fn apply_with_embeddings(
        &mut self,
        mutations: &[Mutation],
        embeddings: &[Option<&[f32]>],
    ) -> Result<u64> {
        self.commit(mutations, Some(embeddings))
    }

    fn commit(
        &mut self,
        mutations: &[Mutation],
        embeddings: Option<&[Option<&[f32]>]>,
    ) -> Result<u64> {
        self.ensure_available()?;
        let mut payload = encode_batch_with_storage(mutations, embeddings, self.vector_storage)?;
        if mutations.is_empty() {
            return Ok(self.revision());
        }
        self.append_batch(&mut payload, true)
    }

    // A group holds the store lock until its final sync. Its private index changes
    // let later requests validate against the latest accepted head in queue order.
    pub(super) fn append_batch(&mut self, payload: &mut [u8], sync_now: bool) -> Result<u64> {
        self.append_prepared(payload, sync_now, &mut [].iter_mut())
    }

    pub(super) fn append_prepared(
        &mut self,
        payload: &mut [u8],
        sync_now: bool,
        prepared: &mut std::slice::IterMut<'_, Option<retrieval::PreparedText>>,
    ) -> Result<u64> {
        self.ensure_available()?;
        let revision = self.index.next_revision()?;
        payload[..8].copy_from_slice(&revision.to_le_bytes());
        let (_, entries) = decode_batch(payload)?;
        self.index.validate(&entries)?;

        let appended = self
            .log
            .append_frame(payload, &mut self.index)
            .and_then(|location| {
                if sync_now {
                    self.log.sync_pending()?;
                }
                Ok(location)
            });
        let location = match appended {
            Ok(location) => location,
            Err(error) => {
                self.recovery_required = true;
                return Err(error);
            }
        };
        let map = entries
            .iter()
            .any(|e| e.embedding.is_mappable())
            .then(|| self.log.vector_frame(location, payload.len()))
            .flatten();
        self.index.install(
            revision,
            location,
            payload,
            entries,
            prepared,
            map.as_ref().map(|m| (m, 0)),
        );
        Ok(revision)
    }

    // Summary vectors and unindexed sidecar metadata share one atomic WAL frame.
    #[cfg(feature = "engine")]
    pub(crate) fn apply_derived(
        &mut self,
        ops: &[Mutation],
        embeddings: Option<&[Option<&[f32]>]>,
    ) -> Result<u64> {
        if ops.is_empty() {
            return self.apply(ops);
        }
        let mut bytes = encode_batch_with_storage(ops, embeddings, self.vector_storage)?;
        let (_, entries) = decode_batch(&bytes)?;
        let offsets: Vec<_> = entries.into_iter().map(|e| e.span.start).collect();
        for offset in offsets {
            bytes[offset] = match bytes[offset] {
                1 => 6,
                2 => 7,
                tag => tag,
            };
        }
        self.append_batch(&mut bytes, true)
    }

    /// Number of successful data-file syncs since open, excluding segment creation.
    pub fn data_syncs(&self) -> u64 {
        self.log.data_syncs
    }

    /// Share the open directory between callers and group concurrent durable writes.
    pub fn into_shared(self) -> SharedStore {
        SharedStore::new(self)
    }

    /// Search current records by keyword with native BM25.
    pub fn search_keywords(&self, text: &str, limit: usize) -> Result<Vec<String>> {
        self.ensure_available()?;
        self.index.retrieval.lexical(text, limit)
    }

    /// Rank the whole question followed by optional subquestions. Vectors come
    /// from the selected embedding model. Results contain stable record IDs.
    pub fn search(
        &mut self,
        queries: &[Query<'_>],
        options: &SearchOptions,
    ) -> Result<SearchResult> {
        self.ensure_available()?;
        Arc::make_mut(&mut self.index.retrieval).search(queries, options)
    }

    /// Return the original records for one search method, up to `top_k`.
    /// Hybrid methods reserve each subquestion's first vector hit before RRF fill.
    pub fn retrieve(
        &mut self,
        queries: &[Query<'_>],
        options: &SearchOptions,
        method: SearchMethod,
    ) -> Result<Vec<Record>> {
        self.retrieve_ids(queries, options, method)?
            .iter()
            .map(|id| {
                self.get_by_id(id)?
                    .ok_or_else(|| Error::Corrupt(format!("missing indexed record {id:?}")))
            })
            .collect()
    }

    fn retrieve_ids(
        &mut self,
        queries: &[Query<'_>],
        options: &SearchOptions,
        method: SearchMethod,
    ) -> Result<Vec<String>> {
        let mut ids = match method {
            SearchMethod::Keywords => {
                let question = queries
                    .first()
                    .ok_or_else(|| Error::InvalidQuery("missing question".into()))?;
                self.search_keywords(question.text, options.top_k)?
            }
            SearchMethod::Flat => self.search(queries, options)?.flat_vector_first,
            SearchMethod::Tree => self.search(queries, options)?.tree_vector_first,
        };
        ids.truncate(options.top_k);
        Ok(ids)
    }

    pub fn get(&mut self, key: &str) -> Result<Option<Record>> {
        self.get_at(key, self.revision())
    }

    /// Read the version visible at a committed revision. Revision 0 is empty.
    pub fn get_at(&mut self, key: &str, revision: u64) -> Result<Option<Record>> {
        self.ensure_available()?;
        match self.index.head_at(key, revision) {
            Some(id) => {
                let location = self.index.by_id[id];
                self.reader.lock().unwrap().load(id, location).map(Some)
            }
            None => Ok(None),
        }
    }

    /// Look up a stable record ID, including superseded or retracted versions.
    pub fn get_by_id(&mut self, id: &str) -> Result<Option<Record>> {
        self.ensure_available()?;
        self.index
            .by_id
            .get(id)
            .copied()
            .map(|location| self.reader.lock().unwrap().load(id, location))
            .transpose()
    }

    pub fn history(&self, key: &str) -> Result<&[Version]> {
        self.ensure_available()?;
        Ok(self.index.versions.get(key).map_or(&[], Vec::as_slice))
    }

    /// Visit each committed batch in journal order, including corrections and retractions.
    /// This exports original mutations without carrying over model-specific vectors.
    pub fn visit_mutations(
        &self,
        mut visit: impl FnMut(u64, &[Mutation]) -> Result<()>,
    ) -> Result<()> {
        self.ensure_available()?;
        self.log.visit_committed(|payload| {
            let (revision, batch) = owned_mutations(payload)?;
            visit(revision, &batch)
        })
    }

    /// Visit new durable transactions after this same store's cursor.
    /// Persist the cursor to resume. It advances only after the callback succeeds.
    pub fn visit_mutations_since(
        &self,
        cursor: &mut RevisionCursor,
        visit: impl FnMut(u64, &[Mutation]) -> Result<()>,
    ) -> Result<()> {
        self.ensure_available()?;
        cursor.visit(self.log.directory(), self.log.end(), visit)
    }

    /// Enumerate visible keys and their record IDs for a retrieval index.
    pub fn visible_keys(&self, revision: u64) -> Result<impl Iterator<Item = (&str, &str)>> {
        self.ensure_available()?;
        Ok(self
            .index
            .versions
            .iter()
            .filter_map(move |(key, versions)| {
                visible_version(versions, revision).map(|id| (key.as_str(), id))
            }))
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.reader.lock().unwrap().cache.stats()
    }

    /// On macOS, request uncached I/O for disk-tier reads. The RAM cache remains
    /// controlled by `Options::cache_bytes`.
    pub fn set_uncached_reads(&mut self, enabled: bool) -> Result<()> {
        self.ensure_available()?;
        self.reader
            .lock()
            .unwrap()
            .log
            .set_uncached_reads(enabled)?;
        Ok(())
    }

    pub(super) fn ensure_available(&self) -> Result<()> {
        if self.recovery_required {
            return Err(Error::RecoveryRequired);
        }
        Ok(())
    }
}

impl RecordReader {
    pub(super) fn load(&mut self, id: &str, record: RecordLocation) -> Result<Record> {
        let Self { log, cache, blocks } = self;
        if let Some(record) = cache.get(id) {
            return Ok(record);
        }
        let (data, disk_read, block_reads) = match blocks {
            Some(blocks) if record.len <= BLOCK_SIZE => {
                let (data, loads) = blocks.read(log, record.location, record.len)?;
                (data, loads > 0, loads)
            }
            _ => (log.read(record.location, record.len)?, true, 0),
        };
        if crc32fast::hash(&data) != record.checksum {
            return Err(Error::Corrupt(format!(
                "record checksum mismatch for {id:?}"
            )));
        }
        let Operation::Write {
            id,
            key,
            source,
            body,
            supersedes,
        } = decode_operation(&data)?
        else {
            return Err(Error::Corrupt("record index points to a retraction".into()));
        };
        let record = Record {
            memory: Memory {
                id: id.into(),
                key: key.into(),
                source: source.into(),
                body: body.into(),
            },
            revision: record.revision,
            supersedes: supersedes.map(str::to_owned),
        };
        cache.loaded(&record, disk_read, block_reads);
        Ok(record)
    }
}
