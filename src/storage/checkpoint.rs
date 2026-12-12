//! Derived segment indexes. The WAL is authoritative. A crash before rename,
//! a stale source fingerprint, or an unreadable sidecar takes the WAL path.
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bincode::Options as _;
use bytemuck::Pod;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use super::history;
use super::{Index, RecordLocation, log};
use crate::{Error, Result, retrieval::sealed};

const MAGIC: &[u8; 8] = b"MHIDX007";
const FOOTER: usize = 20;
const CHECK_BYTES: usize = 64 * 1024;

// A single cache-line-local probe avoids searching unrelated mapped tables.
pub(crate) struct Bloom(Vec<u64>);

impl Bloom {
    pub fn new(keys: usize) -> Self {
        Self(vec![0; keys.div_ceil(4).max(1)])
    }
    pub fn hash(key: &str) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        key.hash(&mut h);
        h.finish()
    }
    fn bits(&self, h: u64) -> (usize, u64) {
        (
            (h >> 24) as usize % self.0.len(),
            (1 << (h & 63)) | (1 << ((h >> 6) & 63)) | (1 << ((h >> 12) & 63)),
        )
    }
    pub fn insert(&mut self, key: &str) {
        let (page, mask) = self.bits(Self::hash(key));
        self.0[page] |= mask;
    }
    pub fn contains(&self, hash: u64) -> bool {
        let (page, mask) = self.bits(hash);
        self.0[page] & mask == mask
    }
}

pub(crate) fn replace_prefix<T: Clone>(tables: &mut im::Vector<T>, count: usize, merged: T) {
    *tables = tables.skip(count);
    tables.push_front(merged);
}

struct Integrity {
    end: usize,
    blocks: Vec<(u32, std::sync::OnceLock<bool>)>,
}

impl Integrity {
    fn verify(&self, map: &Mmap, start: usize, end: usize) -> Result<()> {
        if start == end {
            return Ok(());
        }
        for i in start / CHECK_BYTES..end.div_ceil(CHECK_BYTES) {
            let (crc, verified) = &self.blocks[i];
            if !verified.get_or_init(|| {
                crc32fast::hash(&map[i * CHECK_BYTES..self.end.min((i + 1) * CHECK_BYTES)]) == *crc
            }) {
                return Err(Error::Corrupt("checkpoint block checksum mismatch".into()));
            }
        }
        Ok(())
    }
}

#[derive(Copy, Clone, Serialize, Deserialize)]
pub(crate) struct Span {
    start: u64,
    bytes: u64,
}

pub(crate) struct Mapping {
    pub(crate) wal: WalMapping,
    file: Arc<Mmap>,
    data_end: usize,
    integrity: Option<Arc<Integrity>>,
}

#[derive(Clone)]
pub(crate) struct Mapped<T> {
    integrity: Option<Arc<Integrity>>,
    mapping: Arc<Mmap>,
    start: usize,
    end: usize,
    element: PhantomData<T>,
}

impl<T: Pod> Mapped<T> {
    pub(crate) fn verify(&self) -> Result<()> {
        if let Some(i) = &self.integrity {
            i.verify(&self.mapping, self.start, self.end)?;
        }
        Ok(())
    }
    pub(crate) fn as_slice(&self) -> &[T] {
        bytemuck::cast_slice(&self.mapping[self.start..self.end])
    }
}

impl Mapping {
    fn new(map: Mmap, data_end: usize, dir: &Path, through_segment: u64) -> Self {
        Self {
            integrity: None,
            file: Arc::new(map),
            data_end,
            wal: WalMapping::new(dir, through_segment),
        }
    }

    pub(crate) fn array<T: Pod>(&self, span: Span) -> Result<Mapped<T>> {
        let end = span
            .start
            .checked_add(span.bytes)
            .filter(|&n| n <= self.data_end as u64)
            .ok_or_else(|| Error::Corrupt("invalid checkpoint array bounds".into()))?
            as usize;
        let start = span.start as usize;
        bytemuck::try_cast_slice::<_, T>(&self.file[start..end])
            .map_err(|_| Error::Corrupt("invalid checkpoint array layout".into()))?;
        Ok(Mapped {
            integrity: self.integrity.clone(),
            mapping: self.file.clone(),
            start,
            end,
            element: PhantomData,
        })
    }
}

pub(crate) struct WalMapping {
    dir: PathBuf,
    through_segment: u64,
    segments: std::cell::RefCell<std::collections::HashMap<u64, Arc<Mmap>>>,
}
impl WalMapping {
    fn new(dir: &Path, through_segment: u64) -> Self {
        Self {
            dir: dir.into(),
            through_segment,
            segments: Default::default(),
        }
    }
    pub(crate) fn vector_bytes(
        &self,
        segment: u64,
        offset: u64,
        byte_len: usize,
    ) -> Result<(Arc<Mmap>, usize)> {
        let invalid = || Error::Corrupt("invalid WAL vector reference".into());
        if segment == 0 || segment > self.through_segment || byte_len == 0 {
            return Err(invalid());
        }
        let mut segments = self.segments.borrow_mut();
        let map = match segments.entry(segment) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let wal = log::read_segment(&self.dir, segment)?;
                // Only sealed WAL segments are referenced. Publication and reads share the directory lock.
                e.insert(Arc::new(unsafe { Mmap::map(&wal)? }))
            }
        };
        let start = usize::try_from(offset).map_err(|_| invalid())?;
        if start < 4 || start.checked_add(byte_len).is_none_or(|end| end > map.len()) {
            return Err(invalid());
        }
        Ok((map.clone(), start))
    }

    pub(crate) fn tag(&self, segment: u64, offset: u64) -> Result<u8> {
        let (map, start) = self.vector_bytes(segment, offset, 1)?;
        Ok(map[start])
    }
}

pub(crate) struct Writer<'a> {
    pub(crate) wal: WalMapping,
    output: BufWriter<&'a mut File>,
    hash: crc32fast::Hasher,
    checks: Vec<u32>,
    position: u64,
}

impl Writer<'_> {
    fn bytes(&mut self, data: &[u8]) -> Result<()> {
        self.output.write_all(data)?;
        let mut remaining = data;
        while !remaining.is_empty() {
            let n = remaining
                .len()
                .min(CHECK_BYTES - self.position as usize % CHECK_BYTES);
            self.hash.update(&remaining[..n]);
            self.position += n as u64;
            remaining = &remaining[n..];
            if (self.position as usize).is_multiple_of(CHECK_BYTES) {
                self.checks.push(std::mem::take(&mut self.hash).finalize());
            }
        }
        Ok(())
    }

    pub(crate) fn array<T: Pod>(&mut self, values: &[T]) -> Result<Span> {
        let padding = (8 - self.position % 8) % 8;
        self.bytes(&[0; 8][..padding as usize])?;
        let data = bytemuck::cast_slice(values);
        let span = Span {
            start: self.position,
            bytes: data.len() as u64,
        };
        self.bytes(data)?;
        Ok(span)
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Edit {
    pub(crate) key: String,
    pub(crate) id: Option<String>,
    pub(crate) revision: u64,
    pub(crate) record: Option<RecordLocation>,
}

#[derive(Default)]
pub(crate) struct Delta {
    pub(crate) retired: Vec<String>,
    pub(crate) edits: Vec<Edit>,
    pub(crate) first_revision: u64,
    pub(crate) first_generation: u64,
    pub(crate) previous_hash: u32,
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Source {
    segment: u64,
    length: u64,
    // Device, inode, length and modification time survive same-filesystem archival.
    identity: (u64, u64, i64, i64),
}

#[cfg(unix)]
fn source(path: &Path, segment: u64) -> Result<Source> {
    use std::os::unix::fs::MetadataExt;
    let m = log::read_segment(path, segment)?.metadata()?;
    Ok(Source {
        segment,
        length: m.len(),
        identity: (m.dev(), m.ino(), m.mtime(), m.mtime_nsec()),
    })
}

#[cfg(not(unix))]
fn source(_: &Path, _: u64) -> Result<Source> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "checkpoint source identity unavailable",
    )
    .into())
}

#[derive(Serialize, Deserialize)]
struct Metadata {
    retired: Vec<String>,
    source: Source,
    query_heads: Option<history::Directory>,
    previous: (u64, u32),
    through: (u64, u32, u32),
    edits: history::Directory,
    retrieval: sealed::Segment,
}

pub(crate) fn path_for(dir: &Path, id: u64) -> PathBuf {
    dir.join(format!("{id:016x}.mhi"))
}

pub(crate) fn remove_segment_checkpoints(dir: &Path, from: u64, through: u64) -> Result<()> {
    for seg in from..=through {
        for path in [path_for(dir, seg), compact_path(dir, seg)] {
            match fs::remove_file(path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
    }
    let manifest_path = dir.join(MANIFEST);
    if let Some(manifest) = Manifest::read(&manifest_path)
        && manifest.sources.last().is_some_and(|s| s.segment >= from)
    {
        if let Some(last) = manifest.sources.last() {
            let _ = fs::remove_file(compact_path(dir, last.segment));
        }
        match fs::remove_file(&manifest_path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

struct LoadedIndex {
    edits: Arc<history::Table>,
    through: (u64, u32, u32),
    retrieval: sealed::Loaded,
    query_heads: Option<Arc<history::Table>>,
    retired: Vec<String>,
}
fn read_checkpoint(path: &Path, src: &Source, previous: (u64, u32)) -> Result<LoadedIndex> {
    let descriptor = File::open(path)?;
    // Published files are immutable. Only the store's exclusive lock holder
    // publishes replacements, always by rename, never by truncating a mapping.
    let file = unsafe { Mmap::map(&descriptor)? };
    let invalid = || Error::Corrupt("invalid segment checkpoint".into());
    let end = file.len().checked_sub(FOOTER).ok_or_else(invalid)?;
    if &file[end + 12..] != MAGIC {
        return Err(invalid());
    }
    let data_end = u64::from_le_bytes(file[end..end + 8].try_into().unwrap());
    let checksum = u32::from_le_bytes(file[end + 8..end + 12].try_into().unwrap());
    let data_end = usize::try_from(data_end).map_err(|_| invalid())?;
    if data_end > end {
        return Err(invalid());
    }
    if crc32fast::hash(&file[data_end..end + 8]) != checksum {
        return Err(invalid());
    }
    let (meta_end, integrity) = {
        let n = data_end.div_ceil(CHECK_BYTES);
        let meta_end = end
            .checked_sub(8 + n * 4)
            .filter(|&m| m >= data_end)
            .ok_or_else(invalid)?;
        let stamp = u64::from_le_bytes(file[end - 8..end].try_into().unwrap());
        let blocks = file[meta_end..end - 8]
            .chunks_exact(4)
            .map(|bytes| {
                (
                    u32::from_le_bytes(bytes.try_into().unwrap()),
                    Default::default(),
                )
            })
            .collect();
        let integrity = Arc::new(Integrity {
            end: data_end,
            blocks,
        });
        // A changed timestamp requests eager recovery. It is only a hint: every
        // mapped posting still verifies its own blocks on first access.
        if descriptor
            .metadata()?
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()
            != Some(std::time::Duration::from_secs(stamp))
        {
            integrity.verify(&file, 0, data_end)?;
        }
        (meta_end, Some(integrity))
    };
    let meta: Metadata = bincode::DefaultOptions::new()
        .with_limit((meta_end - data_end) as u64)
        .deserialize(&file[data_end..meta_end])
        .map_err(|_| invalid())?;
    if meta.source != *src || meta.previous != previous || meta.through.0 <= previous.0 {
        return Err(invalid());
    }
    let mut mapping = Mapping::new(file, data_end, path.parent().unwrap(), src.segment);
    mapping.integrity = integrity;
    Ok(LoadedIndex {
        edits: meta.edits.load(&mapping)?,
        through: meta.through,
        retrieval: meta.retrieval.load(&mapping)?,
        query_heads: meta.query_heads.map(|h| h.load(&mapping)).transpose()?,
        retired: meta.retired,
    })
}

impl Index {
    pub(crate) fn resume_segment(&mut self, dir: &Path, segment: u64) -> bool {
        if cfg!(target_endian = "big") || self.delta.is_none() {
            return false;
        }
        let result = source(dir, segment).and_then(|src| {
            read_checkpoint(
                &path_for(dir, segment),
                &src,
                (self.revision, self.history_hash),
            )
        });
        let Ok(loaded) = result else {
            return false;
        };
        self.prefixes.seal(segment, loaded.through);
        self.install_checkpoint(loaded);
        true
    }

    fn install_checkpoint(&mut self, loaded: LoadedIndex) {
        let LoadedIndex {
            edits,
            through: (revision, hash, mutation_hash),
            retrieval,
            query_heads,
            retired,
        } = loaded;
        if let Some(table) = query_heads {
            self.query_heads
                .get_or_insert_with(|| self.heads.clone())
                .seal(table);
        }
        let index = Arc::make_mut(&mut self.retrieval);
        for old in retired {
            index.remove(&old);
        }
        index.install_segment(retrieval, false);
        self.heads.seal(edits.clone());
        self.by_id.seal(edits);
        self.versions.clear();
        self.audits = Default::default();
        self.revision = revision;
        self.history_hash = hash;
        self.mutation_hash = mutation_hash;
        self.start_delta();
    }

    fn start_delta(&mut self) {
        self.delta = Some(Delta {
            first_revision: self.revision,
            previous_hash: self.history_hash,
            first_generation: self.retrieval.generation(),
            edits: Vec::new(),
            retired: Vec::new(),
        });
    }

    pub(crate) fn seal(&mut self, dir: &Path, segment: u64) {
        self.prefixes.seal(
            segment,
            (self.revision, self.history_hash, self.mutation_hash),
        );
        let Some(delta) = self.delta.take() else {
            return;
        };
        // A sidecar failure cannot invalidate an already durable transaction.
        // Keep this handle's in-memory index and rebuild from WAL on next open.
        match self.publish(dir, segment, delta) {
            Ok(()) => self.start_delta(),
            Err(e) => eprintln!("MemoryH checkpoint for segment {segment} deferred: {e}"),
        }
    }

    fn publish(&mut self, dir: &Path, segment: u64, delta: Delta) -> Result<()> {
        let src = source(dir, segment)?;
        let previous = (delta.first_revision, delta.previous_hash);
        const PENDING: &str = ".memoryh-pending-checkpoint";
        // A process may have stopped before publishing the previous segment.
        match fs::remove_file(dir.join(PENDING)) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        let mut tmp = tempfile::Builder::new()
            .prefix(PENDING)
            .rand_bytes(0)
            .tempfile_in(dir)?;
        let mut writer = Writer {
            wal: WalMapping::new(dir, segment),
            output: BufWriter::new(tmp.as_file_mut()),
            hash: Default::default(),
            checks: Vec::new(),
            position: 0,
        };
        let retrieval = self.retrieval.save_segment(
            delta.edits.iter().filter_map(|e| e.id.as_deref()),
            delta.first_generation,
            &self.by_id,
            &mut writer,
        )?;
        let edits = history::Directory::write(&delta.edits, &mut writer)?;
        let query_heads = self
            .query_heads
            .as_ref()
            .map(|h| {
                let entries = h.tail_edits(&self.by_id, self.revision);
                history::Directory::write(&entries, &mut writer)
            })
            .transpose()?;
        let start = writer.position;
        let meta = Metadata {
            retired: delta.retired,
            source: src,
            query_heads,
            previous,
            through: (self.revision, self.history_hash, self.mutation_hash),
            edits,
            retrieval,
        };
        let stamp = writer.finish(&meta)?;
        stamp_file(&tmp, stamp)?;
        // The writer already owns the decoded directory. Install its mapped
        // arrays without decoding a second copy of all the document metadata.
        let map = unsafe { Mmap::map(tmp.as_file())? };
        let mapping = Mapping::new(map, start as usize, dir, segment);
        let loaded = meta.retrieval.load(&mapping)?;
        let history = meta.edits.load(&mapping)?;
        let query_table = meta.query_heads.map(|h| h.load(&mapping)).transpose()?;
        tmp.persist(path_for(dir, segment)).map_err(|e| e.error)?;
        log::sync_directory(dir)?;
        if let Some(table) = query_table {
            self.query_heads
                .as_mut()
                .expect("projected directory")
                .seal(table);
        }
        self.heads.seal(history.clone());
        self.by_id.seal(history);
        self.versions.clear();
        self.audits = Default::default();
        Arc::make_mut(&mut self.retrieval).install_segment(loaded, true);
        Ok(())
    }
}

impl Writer<'_> {
    fn finish(mut self, meta: &Metadata) -> Result<u64> {
        let start = self.position;
        let metadata = bincode::DefaultOptions::new()
            .serialize(meta)
            .map_err(|e| Error::Corrupt(e.to_string()))?;
        if !start.is_multiple_of(CHECK_BYTES as u64) {
            self.checks.push(std::mem::take(&mut self.hash).finalize());
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let mut crc = crc32fast::Hasher::new();
        for data in [
            &metadata[..],
            bytemuck::cast_slice(&self.checks),
            &stamp.to_le_bytes(),
            &start.to_le_bytes(),
        ] {
            self.output.write_all(data)?;
            crc.update(data);
        }
        self.output.write_all(&crc.finalize().to_le_bytes())?;
        self.output.write_all(MAGIC)?;
        self.output.flush()?;
        Ok(stamp)
    }
}

fn stamp_file(tmp: &tempfile::NamedTempFile, stamp: u64) -> Result<()> {
    tmp.as_file()
        .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(stamp))?;
    tmp.as_file().sync_all()?;
    Ok(())
}

/// The manifest binds every WAL file to the compacted prefix. A mismatched or
/// incomplete cache always falls back to the original journal.
#[derive(Serialize, Deserialize)]
struct Manifest {
    sources: Vec<Source>,
    // The individual .mhi files are retired after merging. Preserve their
    // cumulative hashes so cursors inside this prefix can still fast-forward.
    through: Vec<super::journal::Through>,
}
const MANIFEST: &str = ".memoryh-compaction-v7";

impl Manifest {
    fn read(path: &Path) -> Option<Self> {
        let bytes = fs::read(path).ok()?;
        let (data, trailer) = bytes.split_last_chunk::<4>()?;
        if crc32fast::hash(data).to_le_bytes() != *trailer {
            return None;
        }
        bincode::DefaultOptions::new()
            .with_limit(data.len() as u64)
            .deserialize(data)
            .ok()
    }

    fn write(&self, out: &mut impl Write) -> Result<()> {
        let data = bincode::DefaultOptions::new()
            .serialize(self)
            .map_err(|e| Error::Corrupt(e.to_string()))?;
        out.write_all(&data)?;
        out.write_all(&crc32fast::hash(&data).to_le_bytes())?;
        Ok(())
    }
}
fn compact_path(dir: &Path, last: u64) -> PathBuf {
    dir.join(format!("{last:016x}.mhc"))
}

impl Index {
    pub(super) fn resume_compacted(&mut self, dir: &Path, active: u64) -> Option<u64> {
        self.delta.as_ref()?;
        let manifest = Manifest::read(&dir.join(MANIFEST))?;
        let last = manifest.sources.last()?;
        if last.segment >= active
            || last.segment != manifest.sources.len() as u64
            || manifest.through.len() != manifest.sources.len()
            || manifest.through.windows(2).any(|w| w[0].0 >= w[1].0)
        {
            return None;
        }
        for (i, s) in manifest.sources.iter().enumerate() {
            if s.segment != i as u64 + 1 || source(dir, s.segment).ok().as_ref() != Some(s) {
                return None;
            }
        }
        let loaded = read_checkpoint(&compact_path(dir, last.segment), last, (0, 0)).ok()?;
        if manifest.through.last()? != &loaded.through {
            return None;
        }
        self.prefixes.sealed = manifest.through.into_iter().collect();
        self.install_checkpoint(loaded);
        Some(last.segment)
    }
}

/// Captures a prefix after seal. All data retained by the worker is immutable.
pub(super) struct Compaction {
    dir: PathBuf,
    segment: u64,
    through: (u64, u32, u32),
    prefixes: im::Vector<super::journal::Through>,
    projected_keys: bool,
    prefix_tables: usize,
    locations: super::Locations,
    retrieval: Arc<crate::retrieval::RetrievalIndex>,
}
pub(super) struct CompactedTables {
    count: usize,
    edits: Arc<history::Table>,
    query_heads: Option<Arc<history::Table>>,
    docs: Arc<crate::retrieval::forward::Table>,
}

impl CompactedTables {
    pub fn install(self, index: &mut Index) {
        index.heads.replace_prefix(self.count, self.edits.clone());
        if let Some(heads) = &mut index.query_heads {
            // Projection can first become necessary after the worker captured its prefix.
            heads.replace_prefix(
                self.count,
                self.query_heads.unwrap_or_else(|| self.edits.clone()),
            );
        }
        index.by_id.replace_prefix(self.count, self.edits);
        Arc::make_mut(&mut index.retrieval).replace_forward_prefix(self.count, self.docs);
    }
}
impl Compaction {
    pub fn new(dir: &Path, segment: u64, index: &Index) -> Self {
        Self {
            dir: dir.into(),
            segment,
            through: (index.revision, index.history_hash, index.mutation_hash),
            prefixes: index.prefixes.sealed.clone(),
            projected_keys: index.query_heads.is_some(),
            locations: index.by_id.clone(),
            prefix_tables: index.by_id.table_count(),
            retrieval: index.retrieval.clone(),
        }
    }
    pub fn run(self) -> Result<CompactedTables> {
        let dir = &self.dir;
        let sources = (1..=self.segment)
            .map(|s| source(dir, s))
            .collect::<Result<Vec<_>>>()?;
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        let mut writer = Writer {
            wal: WalMapping::new(dir, self.segment),
            output: BufWriter::new(tmp.as_file_mut()),
            hash: Default::default(),
            checks: Vec::new(),
            position: 0,
        };
        let mut entries: Vec<_> = self.locations.all_edits().collect();
        let edits = history::Directory::write(&entries, &mut writer)?;
        let query_heads = if self.projected_keys {
            entries.retain_mut(|e| {
                let Some(key) =
                    e.id.as_deref()
                        .and_then(|id| self.retrieval.document_key(id))
                else {
                    return false;
                };
                if let Some(owner) = self.retrieval.coordinate_head(key)
                    && e.id.as_deref() != Some(owner)
                {
                    return false;
                }
                e.key = key.to_owned();
                true
            });
            Some(history::Directory::write(&entries, &mut writer)?)
        } else {
            None
        };
        drop(entries);
        let retrieval = self.retrieval.compact(&self.locations, &mut writer)?;
        let meta = Metadata {
            retired: Vec::new(),
            source: source(dir, self.segment)?,
            query_heads,
            previous: (0, 0),
            through: self.through,
            edits,
            retrieval,
        };
        let start = writer.position;
        let stamp = writer.finish(&meta)?;
        stamp_file(&tmp, stamp)?;
        let mapping = Mapping::new(
            unsafe { Mmap::map(tmp.as_file())? },
            start as usize,
            dir,
            self.segment,
        );
        let tables = CompactedTables {
            count: self.prefix_tables,
            edits: meta.edits.load(&mapping)?,
            query_heads: meta.query_heads.map(|h| h.load(&mapping)).transpose()?,
            docs: meta.retrieval.map_forward(&mapping)?,
        };
        tmp.persist(compact_path(dir, self.segment))
            .map_err(|e| e.error)?;
        log::sync_directory(dir)?;
        let mut manifest = tempfile::NamedTempFile::new_in(dir)?;
        Manifest {
            sources,
            through: self.prefixes.into_iter().collect(),
        }
        .write(&mut manifest)?;
        manifest.as_file().sync_all()?;
        manifest.persist(dir.join(MANIFEST)).map_err(|e| e.error)?;
        log::sync_directory(dir)?;
        for segment in 1..=self.segment {
            let _ = fs::remove_file(path_for(dir, segment));
            if segment != self.segment && segment.is_multiple_of(32) {
                let _ = fs::remove_file(compact_path(dir, segment));
            }
        }
        Ok(tables)
    }
}
#[cfg(all(test, unix, target_endian = "little"))]
mod tests {
    use super::*;
    use crate::{Memory, Mutation, Options, Query, SearchOptions, Store};
    use std::io::{Read, Seek, SeekFrom};

    #[test]
    fn archived_compacted_and_single_segments_resume_and_live_tables_keep_the_tail() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let options = Options {
            segment_bytes: 32,
            ..Default::default()
        };
        let mut store = Store::open(dir, options.clone()).unwrap();
        let put = |n: u64| {
            let memory = Memory {
                id: format!("v{n}"),
                key: "host".into(),
                body: format!("text{n}"),
                ..Default::default()
            }
            .with_metadata(crate::MemoryMeta {
                session_id: Some("chat".into()),
                turn_index: Some(n),
                ..Default::default()
            });
            if n == 1 {
                Mutation::Put(memory)
            } else {
                Mutation::Replace {
                    expected_id: format!("v{}", n - 1),
                    memory,
                }
            }
        };
        for n in 1..=32 {
            store.apply(&[put(n)]).unwrap();
        }
        let pinned = store.index.query_heads.clone().unwrap();
        let old_index = store.index.retrieval.clone();
        for n in 33..=36 {
            store.apply(&[put(n)]).unwrap();
        }
        assert_eq!(store.archive_retired_segments(0).unwrap(), 35);
        assert_eq!(store.index.by_id.table_count(), 4);
        assert!(
            store
                .index
                .query_heads
                .as_ref()
                .unwrap()
                .tail_edits(&store.index.by_id, 36)
                .len()
                <= 2
        );
        assert_eq!(
            store.index.query_heads.as_ref().unwrap().get("chat:36"),
            Some("v36")
        );
        assert_eq!(store.index.retrieval.lexical("text36", 1).unwrap(), ["v36"]);
        assert!(
            store
                .index
                .retrieval
                .lexical("text32", 1)
                .unwrap()
                .is_empty()
        );
        assert_eq!(pinned.get("chat:32"), Some("v32"));
        assert_eq!(old_index.lexical("text32", 1).unwrap(), ["v32"]);
        assert_eq!(store.get_at("host", 31).unwrap().unwrap().memory.id, "v31");
        drop(store);
        let mut mapped = Index {
            delta: Some(Delta::default()),
            ..Default::default()
        };
        assert_eq!(mapped.resume_compacted(dir, 36), Some(32));
        assert_eq!(
            mapped.query_heads.as_ref().unwrap().get("chat:32"),
            Some("v32")
        );
        for segment in 33..36 {
            assert!(mapped.resume_segment(dir, segment));
        }
        let heads = mapped.query_heads.unwrap();
        assert!(heads.get("chat:32").is_none());
        assert_eq!(heads.get("chat:35"), Some("v35"));
        let mut reopened = Store::open(dir, options).unwrap();
        assert_eq!(reopened.get("host").unwrap().unwrap().memory.id, "v36");
        assert_eq!(reopened.history("host").unwrap().len(), 36);
        drop(reopened);
        // Even a well-formed directory of sources cannot supply cursor
        // checkpoints if its checksum trailer has been corrupted.
        let path = dir.join(MANIFEST);
        let mut bytes = fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&path, bytes).unwrap();
        assert!(Manifest::read(&path).is_none());
        let recovered = Store::open(dir, Options::default()).unwrap();
        assert_eq!(recovered.index.prefixes.sealed.len(), 35);
        assert_eq!(recovered.revision(), 36);
    }

    #[test]
    fn formerly_distinct_coordinates_replay_without_losing_either_host_record() {
        use crate::storage::format::{SEGMENT_HEADER, encode_batch, frame_header};
        let temp = tempfile::tempdir().unwrap();
        let options = Options {
            segment_bytes: 32,
            ..Default::default()
        };
        let put = |key: &str, id: &str| {
            Mutation::Put(Memory {
                key: key.into(),
                id: id.into(),
                body: format!("evidence {id}"),
                ..Default::default()
            })
        };
        let mut wal = File::create(log::segment_path(temp.path(), 1)).unwrap();
        wal.write_all(SEGMENT_HEADER).unwrap();
        let mut batch = encode_batch(&[put("chat:01", "v1"), put("chat_c1", "v2")], None).unwrap();
        batch[..8].copy_from_slice(&1u64.to_le_bytes());
        wal.write_all(&frame_header(&batch)).unwrap();
        wal.write_all(&batch).unwrap();
        drop(wal);
        let mut store = Store::open(temp.path(), options.clone()).unwrap();
        store.apply(&[put("tail", "tail")]).unwrap();
        drop(store);
        let mut store = Store::open(temp.path(), options).unwrap();
        assert_eq!(store.search_keywords("evidence", 4).unwrap().len(), 3);
        assert!(store.apply(&[put("chat:1", "v3")]).is_err());
        assert_eq!(
            store.index.query_heads.as_ref().unwrap().get("chat:1"),
            Some("v2")
        );
        store
            .apply(&[Mutation::Retract {
                key: "chat_c1".into(),
                expected_id: "v2".into(),
            }])
            .unwrap();
        assert_eq!(
            store.index.query_heads.as_ref().unwrap().get("chat:1"),
            Some("v1")
        );
        assert!(store.apply(&[put("chat:1", "v3")]).is_err());
        assert_eq!(store.get("chat:01").unwrap().unwrap().memory.id, "v1");
    }

    #[test]
    fn sealed_layers_match_wal_across_edits_rebuilds_and_a_torn_tail() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path();
        let options = Options {
            segment_bytes: 128,
            ..Options::default()
        };
        let memory = |n: usize, key: String| Memory {
            meta: None,
            id: format!("v{n}"),
            key,
            body: format!("user: term{} shared", n % 7),
            source: String::new(),
        };
        let rank = |store: &mut Store| {
            store
                .search(
                    &[Query {
                        text: "shared term3",
                        embedding: Some(&[0.8, 0.2]),
                    }],
                    &SearchOptions {
                        top_k: 160,
                        ..Default::default()
                    },
                )
                .unwrap()
        };
        let mut store = Store::open(path, options.clone()).unwrap();
        let batch: Vec<_> = (0..135)
            .map(|n| Mutation::Put(memory(n, format!("k{n}"))))
            .collect();
        store
            .apply_with_embeddings(&batch, &vec![Some([1.0, 0.0].as_slice()); batch.len()])
            .unwrap();
        let earlier = store.index.retrieval.clone();
        store
            .apply_with_embeddings(
                &[
                    Mutation::Replace {
                        expected_id: "v0".into(),
                        memory: memory(135, "k0".into()),
                    },
                    Mutation::Replace {
                        expected_id: "v135".into(),
                        memory: memory(136, "k0".into()),
                    },
                    Mutation::Retract {
                        key: "k3".into(),
                        expected_id: "v3".into(),
                    },
                ],
                &[Some(&[0., 1.]), Some(&[0., 1.]), None],
            )
            .unwrap();
        store
            .apply(&[Mutation::Put(memory(137, "tail".into()))])
            .unwrap();
        assert_eq!(earlier.lexical("term3", 200).unwrap().len(), 19);
        let expected = rank(&mut store);
        let verify = |store: &mut Store| {
            assert_eq!(store.revision(), 3);
            assert_eq!(rank(store), expected);
            assert_eq!(store.get_at("k0", 1).unwrap().unwrap().memory.id, "v0");
            assert_eq!(store.get("k0").unwrap().unwrap().memory.id, "v136");
            assert_eq!(store.history("k0").unwrap().len(), 3);
            assert!(store.get("k3").unwrap().is_none());
        };
        drop(earlier);
        drop(store);
        // Independently exercise the actual mapped load, without permitting WAL fallback.
        let mut from_sidecars = Index {
            delta: Some(Delta::default()),
            ..Index::default()
        };
        assert!(from_sidecars.resume_segment(path, 1));
        assert!(from_sidecars.resume_segment(path, 2));
        assert_eq!(from_sidecars.revision, 2);
        drop(from_sidecars);
        let tail = log::segment_path(path, 3);
        let size = fs::metadata(&tail).unwrap().len();
        File::options()
            .append(true)
            .open(&tail)
            .unwrap()
            .write_all(&[9, 8, 7])
            .unwrap();
        verify(&mut Store::open(path, options.clone()).unwrap());
        assert_eq!(fs::metadata(&tail).unwrap().len(), size);
        // A missing older index and a bit flip in a newer one rebuild independently.
        fs::write(
            path.join(".memoryh-pending-checkpoint"),
            b"interrupted publication",
        )
        .unwrap();
        fs::remove_file(path_for(path, 1)).unwrap();
        let mut sidecar = File::options()
            .read(true)
            .write(true)
            .open(path_for(path, 2))
            .unwrap();
        let mut byte = [0];
        sidecar.read_exact(&mut byte).unwrap();
        sidecar.rewind().unwrap();
        sidecar.write_all(&[byte[0] ^ 1]).unwrap();
        drop(sidecar);
        verify(&mut Store::open(path, options.clone()).unwrap());
        verify(&mut Store::open(path, options.clone()).unwrap());
        assert!(!path.join(".memoryh-pending-checkpoint").exists());
        // A same-size change to sealed WAL must invalidate the derived index.
        let mut sealed = File::options()
            .write(true)
            .open(log::segment_path(path, 1))
            .unwrap();
        sealed.seek(SeekFrom::End(-1)).unwrap();
        sealed.write_all(&[0x7f]).unwrap();
        drop(sealed);
        assert!(matches!(Store::open(path, options), Err(Error::Corrupt(_))));
    }

    #[test]
    fn changed_posting_with_preserved_timestamp_is_rejected_on_first_use() {
        let dir = tempfile::tempdir().unwrap();
        let opts = Options {
            segment_bytes: 64,
            ..Default::default()
        };
        let mut store = Store::open(dir.path(), opts.clone()).unwrap();
        // A posting-only checksum page is verified on first lexical use. Pages
        // shared with eagerly read directories can instead recover during open.
        let batch: Vec<_> = (0..4097)
            .map(|i| {
                Mutation::Put(Memory {
                    meta: None,
                    id: i.to_string(),
                    key: i.to_string(),
                    body: "term".into(),
                    source: String::new(),
                })
            })
            .collect();
        store.apply(&batch).unwrap();
        store
            .apply(&[Mutation::Retract {
                key: "0".into(),
                expected_id: "0".into(),
            }])
            .unwrap();
        drop(store);
        let path = path_for(dir.path(), 1);
        let mut f = File::options().read(true).write(true).open(&path).unwrap();
        let stamp = f.metadata().unwrap().modified().unwrap();
        f.write_all(&[123]).unwrap();
        f.set_modified(stamp).unwrap();
        drop(f);
        let reopened = Store::open(dir.path(), opts).unwrap();
        assert!(matches!(
            reopened.search_keywords("term", 1),
            Err(Error::Corrupt(_))
        ));
    }

    #[test]
    fn valid_replacement_wal_invalidates_later_checkpoints_from_the_old_history() {
        let current = tempfile::tempdir().unwrap();
        let replacement = tempfile::tempdir().unwrap();
        let options = Options {
            segment_bytes: 32,
            ..Default::default()
        };
        for (dir, first) in [(current.path(), "ember"), (replacement.path(), "ocean")] {
            let mut store = Store::open(dir, options.clone()).unwrap();
            for (id, body) in [("first", first), ("second", "next"), ("tail", "last")] {
                store
                    .apply(&[Mutation::Put(Memory {
                        meta: None,
                        id: id.into(),
                        key: id.into(),
                        body: body.into(),
                        source: String::new(),
                    })])
                    .unwrap();
            }
        }
        let second = path_for(current.path(), 2);
        let old_index = fs::read(&second).unwrap();
        fs::copy(
            log::segment_path(replacement.path(), 1),
            log::segment_path(current.path(), 1),
        )
        .unwrap();
        let mut reopened = Store::open(current.path(), options).unwrap();
        assert_eq!(reopened.revision(), 3);
        assert_eq!(reopened.get("first").unwrap().unwrap().memory.body, "ocean");
        assert_eq!(
            reopened.index.retrieval.lexical("ocean", 1).unwrap(),
            ["first"]
        );
        assert!(
            reopened
                .index
                .retrieval
                .lexical("ember", 1)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            reopened.index.retrieval.lexical("next", 1).unwrap(),
            ["second"]
        );
        assert_ne!(fs::read(second).unwrap(), old_index);
    }

    #[test]
    #[ignore = "opt-in production-size storage benchmark"]
    fn benchmark_checkpoint_open() {
        use std::time::Instant;
        let rows: usize = std::env::var("MEMORYH_BENCH_ROWS")
            .unwrap_or_else(|_| "100000".into())
            .parse()
            .unwrap();
        let dim: usize = std::env::var("MEMORYH_BENCH_DIM")
            .unwrap_or_else(|_| "1024".into())
            .parse()
            .unwrap();
        let mode = std::env::var("MEMORYH_CHECKPOINT_BENCH_PHASE");
        let Ok(mode) = mode else {
            let tmp = tempfile::tempdir().unwrap();
            let mut evidence = Vec::new();
            for phase in ["build", "mapped", "wal", "wal", "mapped", "mapped", "wal"] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--ignored",
                        "--exact",
                        "storage::checkpoint::tests::benchmark_checkpoint_open",
                        "--nocapture",
                    ])
                    .env("MEMORYH_CHECKPOINT_BENCH_PHASE", phase)
                    .env("MEMORYH_CHECKPOINT_BENCH_DIR", tmp.path())
                    .output()
                    .unwrap();
                let log = String::from_utf8_lossy(&output.stderr);
                eprint!("{log}");
                assert!(output.status.success());
                if let Some(ids) = log.lines().find_map(|line| line.strip_prefix("hits=")) {
                    evidence.push(ids.to_owned());
                }
            }
            assert_eq!(evidence.len(), 6);
            assert!(evidence.iter().all(|ids| ids == &evidence[0]));
            return;
        };
        let directory = PathBuf::from(std::env::var_os("MEMORYH_CHECKPOINT_BENCH_DIR").unwrap());
        let opts = Options {
            segment_bytes: 16 * 1024 * 1024,
            ..Options::default()
        };
        if mode != "build" {
            let mut index = Index {
                delta: (mode == "mapped").then(Delta::default),
                ..Default::default()
            };
            let now = Instant::now();
            let _wal = log::Log::open(&directory, opts.segment_bytes, &mut index).unwrap();
            let elapsed = now.elapsed();
            assert_eq!(index.revision, rows.div_ceil(256) as u64);
            let hits = index.retrieval.lexical("project837", 10).unwrap();
            let rss = std::process::Command::new("ps")
                .args(["-o", "rss=", "-p", &std::process::id().to_string()])
                .output()
                .unwrap();
            #[cfg(target_os = "macos")]
            {
                let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v2>::uninit();
                // libproc writes the V2 layout selected by the flavor. Footprint
                // also accounts for compressed private memory that RSS omits.
                unsafe {
                    assert_eq!(
                        libc::proc_pid_rusage(
                            libc::getpid(),
                            libc::RUSAGE_INFO_V2,
                            usage.as_mut_ptr().cast()
                        ),
                        0
                    );
                    eprintln!(
                        "phase={mode} footprint_bytes={}",
                        usage.assume_init().ri_phys_footprint
                    );
                }
            }
            eprintln!("hits={hits:?}");
            eprintln!(
                "rows={rows} dim={dim} phase={mode} open={elapsed:?} rss_KiB={}",
                String::from_utf8_lossy(&rss.stdout).trim()
            );
            return;
        }
        let mut store = Store::open(&directory, opts).unwrap();
        let mut vectors = vec![vec![0.0f32; dim]; 256];
        let mut seed = 0xa341316cu32;
        let started = Instant::now();
        for first in (0..rows).step_by(256) {
            let batch: Vec<_> = (first..rows.min(first + 256))
                .map(|n| {
                    let id = format!("turn{n}");
                    Mutation::Put(Memory {
                        meta: None,
                        key: id.clone(),
                        id,
                        body: format!("user: project{} meeting notes", n % 1003),
                        source: "benchmark".into(),
                    })
                })
                .collect();
            // Distinct dense rows keep VM compression of repeated coordinates
            // from dominating the memory comparison on constrained machines.
            for value in vectors[..batch.len()].iter_mut().flatten() {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                *value = (seed as i32 as f32) / (i32::MAX as f32);
            }
            let embeddings: Vec<_> = (0..batch.len())
                .map(|i| Some(vectors[i].as_slice()))
                .collect();
            store.apply_with_embeddings(&batch, &embeddings).unwrap();
        }
        eprintln!("rows={rows} dim={dim} build={:?}", started.elapsed());
        let mut sizes = std::collections::BTreeMap::<_, u64>::new();
        for entry in fs::read_dir(&directory).unwrap().map(|e| e.unwrap()) {
            if let Some(ext) = entry.path().extension().and_then(|e| e.to_str()) {
                *sizes.entry(ext.to_owned()).or_default() += entry.metadata().unwrap().len();
            }
        }
        eprintln!("store_bytes={sizes:?}");
    }
}
