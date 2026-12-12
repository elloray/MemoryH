use lru::LruCache;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::num::NonZeroUsize;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::Index;
use super::checkpoint;
use super::format::{
    FRAME_HEADER_SIZE, SEGMENT_HEADER, compact_payload_to_sq8, frame_header, frame_info,
};
use crate::{Error, Result};

/// Summary of stripping raw FP32 vectors into compact SQ8 format across WAL segments.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CompactionStats {
    pub compacted_segments: usize,
    pub compacted_vectors: usize,
    pub bytes_before: u64,
    pub bytes_after: u64,
}

#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, serde::Serialize, serde::Deserialize,
)]
pub(crate) struct Location {
    pub(crate) segment: u64,
    pub(crate) offset: u64,
}

pub(crate) struct Log {
    directory: PathBuf,
    active: File,
    segment: u64,
    length: u64,
    target_bytes: u64,
    dirty: bool,
    pub(crate) data_syncs: u64,
    #[cfg(test)]
    pub(crate) fail_next_sync: bool,
    compact: Option<std::thread::JoinHandle<Result<super::checkpoint::CompactedTables>>>,
    last_compact: u64,
    _lock: DirectoryLock,
}

struct DirectoryLock(File);

impl Drop for DirectoryLock {
    fn drop(&mut self) {
        // A concurrent fork can retain this open file description until exec.
        // Releasing our lock explicitly makes a subsequent open deterministic.
        let _ = self.0.unlock();
    }
}

impl Log {
    pub(crate) fn open(path: &Path, target_bytes: u64, state: &mut Index) -> Result<Self> {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        builder.mode(0o700);
        match builder.create(path) {
            Ok(()) => {
                let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
                sync_directory(parent.unwrap_or_else(|| Path::new(".")))?;
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists && path.is_dir() => {}
            Err(error) => return Err(error.into()),
        }
        let directory = fs::canonicalize(path)?;
        let lock = private_file_options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(directory.join("LOCK"))?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Err(Error::Locked),
            Err(TryLockError::Error(error)) => return Err(error.into()),
        }

        let lock = DirectoryLock(lock);
        let segments = list_segments(&directory)?;
        let last_compact = segments
            .last()
            .and_then(|&last| state.resume_compacted(&directory, last))
            .unwrap_or(0);
        let mut active = None;
        for (index, segment) in segments.iter().copied().enumerate() {
            if segment <= last_compact {
                continue;
            }
            let last = index + 1 == segments.len();
            if !last && state.resume_segment(&directory, segment) {
                continue;
            }
            let file = if last {
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(segment_path(&directory, segment))?
            } else {
                read_segment(&directory, segment)?
            };
            // Replay only truncates an incomplete tail; no published row refers to it.
            let mapping = unsafe { memmap2::Mmap::map(&file) }
                .ok()
                .map(std::sync::Arc::new);
            let (file, length) = replay_segment(file, segment, last, &mut |location, payload| {
                state
                    .replay(location, payload, mapping.as_ref())
                    .map_err(|err| {
                        at_batch(err, segment, location.offset - FRAME_HEADER_SIZE as u64)
                    })
            })?;
            if last {
                active = Some((segment, file, length));
            } else {
                state.seal(&directory, segment);
            }
        }
        let (segment, active, length) = match active {
            Some(active) => active,
            None => (
                1,
                create_segment(&directory, 1)?,
                SEGMENT_HEADER.len() as u64,
            ),
        };
        Ok(Self {
            directory,
            active,
            segment,
            length,
            target_bytes,
            dirty: false,
            data_syncs: 0,
            #[cfg(test)]
            fail_next_sync: false,
            compact: None,
            last_compact,
            _lock: lock,
        })
    }

    pub(crate) fn end(&self) -> Location {
        Location {
            segment: self.segment,
            offset: self.length,
        }
    }
    pub(crate) fn directory(&self) -> &Path {
        &self.directory
    }

    /// Read verified, complete frames under the source store's exclusive handle.
    pub(crate) fn visit_committed(&self, mut visit: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
        for segment in 1..=self.segment {
            let file = read_segment(&self.directory, segment)?;
            replay_segment(file, segment, false, &mut |_, payload| visit(payload))?;
        }
        Ok(())
    }

    pub(crate) fn append_frame(&mut self, payload: &[u8], state: &mut Index) -> Result<Location> {
        if self
            .compact
            .as_ref()
            .is_some_and(|worker| worker.is_finished())
        {
            self.finish_compaction(state);
        }
        let frame_size = (FRAME_HEADER_SIZE + payload.len()) as u64;
        let next_length = self.length.saturating_add(frame_size);
        if self.length > SEGMENT_HEADER.len() as u64 && next_length > self.target_bytes {
            self.sync_pending()?;
            let next_segment = self
                .segment
                .checked_add(1)
                .ok_or(Error::SequenceExhausted)?;
            self.active = create_segment(&self.directory, next_segment)?;
            state.seal(&self.directory, self.segment);
            if state.delta.is_some()
                && self.segment.is_multiple_of(32)
                && self.segment >= self.last_compact.saturating_mul(2)
                && self.compact.is_none()
            {
                let work = super::checkpoint::Compaction::new(&self.directory, self.segment, state);
                let worker = std::thread::Builder::new()
                    .name("memoryh-compact".into())
                    .spawn(move || work.run());
                if let Ok(worker) = worker {
                    self.compact = Some(worker);
                    self.last_compact = self.segment;
                }
            }
            self.segment = next_segment;
            self.length = SEGMENT_HEADER.len() as u64;
        }
        let location = Location {
            segment: self.segment,
            offset: self.length + FRAME_HEADER_SIZE as u64,
        };
        self.active.write_all(&frame_header(payload))?;
        self.active.write_all(payload)?;
        self.dirty = true;
        self.length += frame_size;
        Ok(location)
    }

    pub(crate) fn sync_pending(&mut self) -> Result<()> {
        if self.dirty {
            #[cfg(test)]
            if std::mem::take(&mut self.fail_next_sync) {
                return Err(io::Error::other("injected data sync failure").into());
            }
            self.active.sync_all()?;
            self.dirty = false;
            self.data_syncs += 1;
        }
        Ok(())
    }

    pub(crate) fn rotate_for_compaction(&mut self, state: &mut Index) -> Result<()> {
        self.finish_compaction(state);
        if self.length <= SEGMENT_HEADER.len() as u64 {
            return Ok(());
        }
        self.sync_pending()?;
        let next_segment = self
            .segment
            .checked_add(1)
            .ok_or(Error::SequenceExhausted)?;
        self.active = create_segment(&self.directory, next_segment)?;
        state.seal(&self.directory, self.segment);
        self.segment = next_segment;
        self.length = SEGMENT_HEADER.len() as u64;
        Ok(())
    }

    pub(crate) fn compact_sealed_segments(
        &mut self,
        keep_recent_fp32: usize,
        state: &mut Index,
        recovery_required: &mut bool,
        before_first_replace: impl FnOnce(),
    ) -> Result<CompactionStats> {
        self.finish_compaction(state);
        self.sync_pending()?;
        let sealed = self.segment.saturating_sub(1);
        let cutoff = sealed.saturating_sub(keep_recent_fp32 as u64);
        if cutoff == 0 {
            return Ok(CompactionStats::default());
        }
        let mut stats = CompactionStats::default();
        let mut staged = Vec::new();
        for seg in 1..=cutoff {
            let primary = segment_path(&self.directory, seg);
            let path = if primary.try_exists()? {
                primary
            } else {
                segment_path(&self.directory.join(ARCHIVE), seg)
            };
            let parent = path.parent().unwrap_or(&self.directory);
            let mut out: Option<BufWriter<tempfile::NamedTempFile>> = None;
            let mut seg_vectors = 0usize;
            let (_, before) =
                replay_segment(File::open(&path)?, seg, false, &mut |at, payload| {
                    let (rewritten, count) = compact_payload_to_sq8(payload)?;
                    if out.is_none() && count != 0 {
                        // Start only on the first change. Copy any already verified
                        // prefix, then stream one frame at a time instead of retaining
                        // an entire segment in addition to the live index.
                        let mut writer = BufWriter::new(tempfile::NamedTempFile::new_in(parent)?);
                        let prefix = at.offset - FRAME_HEADER_SIZE as u64;
                        let mut input = File::open(&path)?.take(prefix);
                        if io::copy(&mut input, &mut writer)? != prefix {
                            return Err(Error::Corrupt("short segment during compaction".into()));
                        }
                        out = Some(writer);
                    }
                    if let Some(writer) = &mut out {
                        writer.write_all(&frame_header(&rewritten))?;
                        writer.write_all(&rewritten)?;
                    }
                    seg_vectors += count;
                    Ok(())
                })?;
            let Some(writer) = out else { continue };
            let tmp = writer.into_inner().map_err(|e| e.into_error())?;
            tmp.as_file().sync_all()?;
            let after = tmp.as_file().metadata()?.len();
            // Close each synced file before preparing the next. TempPath
            // cleans up every unpublished replacement on an early return.
            staged.push((seg, path, tmp.into_temp_path()));
            stats.compacted_segments += 1;
            stats.compacted_vectors += seg_vectors;
            stats.bytes_before += before;
            stats.bytes_after += after;
        }
        let Some(&(first, _, _)) = staged.first() else {
            return Ok(stats);
        };
        // All reads, encoding, and file syncs finish while the old offsets
        // are still valid. Only publication needs to exclude layout readers.
        before_first_replace();
        let mut archived = false;
        for (_, path, tmp) in staged {
            tmp.persist(&path).map_err(|e| e.error)?;
            // Any error after a rename must fence readers until recovery.
            *recovery_required = true;
            archived |= path.parent() != Some(self.directory.as_path());
        }
        if archived {
            sync_directory(&self.directory.join(ARCHIVE))?;
        }
        sync_directory(&self.directory)?;
        checkpoint::remove_segment_checkpoints(&self.directory, first, sealed)?;
        sync_directory(&self.directory)?;
        self.reload_index(state)?;
        Ok(stats)
    }

    fn reload_index(&mut self, state: &mut Index) -> Result<()> {
        let mut fresh = Index {
            delta: cfg!(all(unix, target_endian = "little")).then(checkpoint::Delta::default),
            ..Default::default()
        };
        let segments = list_segments(&self.directory)?;
        let last_compact = segments
            .last()
            .and_then(|&last| fresh.resume_compacted(&self.directory, last))
            .unwrap_or(0);
        for (index, segment) in segments.iter().copied().enumerate() {
            if segment <= last_compact {
                continue;
            }
            let last = index + 1 == segments.len();
            if !last && fresh.resume_segment(&self.directory, segment) {
                continue;
            }
            let file = if last {
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(segment_path(&self.directory, segment))?
            } else {
                read_segment(&self.directory, segment)?
            };
            let mapping = unsafe { memmap2::Mmap::map(&file) }
                .ok()
                .map(std::sync::Arc::new);
            let (file, length) = replay_segment(file, segment, last, &mut |location, payload| {
                fresh
                    .replay(location, payload, mapping.as_ref())
                    .map_err(|err| {
                        at_batch(err, segment, location.offset - FRAME_HEADER_SIZE as u64)
                    })
            })?;
            if last {
                self.active = file;
                self.segment = segment;
                self.length = length;
            } else {
                fresh.seal(&self.directory, segment);
            }
        }
        self.last_compact = last_compact;
        *state = fresh;
        Ok(())
    }

    fn finish_compaction(&mut self, index: &mut Index) {
        if let Some(worker) = self.compact.take() {
            match worker.join() {
                Ok(Ok(tables)) => tables.install(index),
                Ok(Err(e)) => eprintln!("MemoryH compaction deferred: {e}"),
                Err(_) => eprintln!("MemoryH compaction worker panicked"),
            }
        }
    }

    pub(super) fn archive_retired(&mut self, index: &mut Index, keep_recent: u64) -> Result<u64> {
        self.finish_compaction(index);
        let live: std::collections::HashSet<_> = index
            .by_id
            .keys()
            .chain(index.versions.keys().map(String::as_str))
            .filter_map(|k| index.heads.get(k))
            .filter_map(|id| index.by_id.get(id).map(|r| r.location.segment))
            .collect();
        let archive = self.directory.join(ARCHIVE);
        let mut moved = 0;
        for segment in 1..self.segment.saturating_sub(keep_recent) {
            let from = segment_path(&self.directory, segment);
            if live.contains(&segment) || !from.try_exists()? {
                continue;
            }
            if moved == 0 {
                fs::create_dir_all(&archive)?;
            }
            let to = segment_path(&archive, segment);
            if to.try_exists()? {
                return Err(Error::Corrupt("duplicate archived segment".into()));
            }
            fs::rename(from, to)?;
            moved += 1;
        }
        if moved > 0 {
            sync_directory(&archive)?;
            sync_directory(&self.directory)?;
        }
        Ok(moved)
    }

    pub(crate) fn reader(&self) -> LogReader {
        LogReader {
            directory: self.directory.clone(),
            handles: Mutex::new((false, LruCache::new(NonZeroUsize::new(16).unwrap()))),
        }
    }
}

impl Drop for Log {
    fn drop(&mut self) {
        if let Some(worker) = self.compact.take() {
            let _ = worker.join();
        }
    }
}

pub(crate) struct LogReader {
    directory: PathBuf,
    handles: Mutex<(bool, LruCache<u64, Arc<File>>)>,
}

impl LogReader {
    fn segment(&self, number: u64) -> io::Result<Arc<File>> {
        let uncached = {
            let mut handles = self.handles.lock().unwrap();
            #[cfg(unix)]
            if let Some(file) = handles.1.get(&number) {
                return Ok(file.clone());
            }
            handles.0
        };
        let file = Arc::new(read_segment(&self.directory, number)?);
        if uncached {
            disable_read_cache(&file)?;
        }
        #[cfg(unix)]
        {
            let mut handles = self.handles.lock().unwrap();
            // A concurrent mode change drops the cached descriptors. This read
            // can finish in its original mode without republishing its handle.
            if handles.0 == uncached {
                if let Some(other) = handles.1.get(&number) {
                    return Ok(other.clone());
                }
                handles.1.put(number, file.clone());
            }
        }
        Ok(file)
    }

    pub(crate) fn read(&self, location: Location, len: usize) -> Result<Vec<u8>> {
        let handle = self.segment(location.segment)?;
        #[allow(unused_mut)]
        let mut file = handle.as_ref();
        let mut data = vec![0; len];
        #[cfg(unix)]
        file.read_exact_at(&mut data, location.offset)?;
        #[cfg(not(unix))]
        {
            file.seek(SeekFrom::Start(location.offset))?;
            file.read_exact(&mut data)?;
        }
        Ok(data)
    }

    pub(crate) fn read_block(&self, location: Location, len: usize) -> Result<Vec<u8>> {
        let handle = self.segment(location.segment)?;
        #[allow(unused_mut)]
        let mut file = handle.as_ref();
        let mut data = vec![0; len];
        let mut read = 0;
        #[cfg(not(unix))]
        file.seek(SeekFrom::Start(location.offset))?;
        while read < len {
            #[cfg(unix)]
            let next = file.read_at(&mut data[read..], location.offset + read as u64);
            #[cfg(not(unix))]
            let next = file.read(&mut data[read..]);
            match next {
                Ok(0) => break,
                Ok(n) => read += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        data.truncate(read);
        Ok(data)
    }

    pub(crate) fn clear_handles(&self) {
        self.handles.lock().unwrap().1.clear();
    }

    pub(crate) fn set_uncached_reads(&self, enabled: bool) -> io::Result<()> {
        if enabled && !cfg!(target_os = "macos") {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "uncached reads require macOS",
            ));
        }
        let mut handles = self.handles.lock().unwrap();
        if handles.0 != enabled {
            handles.1.clear();
            handles.0 = enabled;
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
fn disable_read_cache(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;

    // The descriptor is open for the lifetime of the call. F_NOCACHE takes an int.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn disable_read_cache(_: &File) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "uncached reads require macOS",
    ))
}

pub(crate) fn segment_path(directory: &Path, id: u64) -> PathBuf {
    directory.join(format!("{id:016x}.mhl"))
}

const ARCHIVE: &str = ".memoryh-archive";

pub(crate) fn read_segment(dir: &Path, id: u64) -> io::Result<File> {
    match File::open(segment_path(dir, id)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            File::open(segment_path(&dir.join(ARCHIVE), id))
        }
        result => result,
    }
}

fn list_segments(directory: &Path) -> Result<Vec<u64>> {
    let mut segments = Vec::new();
    for dir in [directory.to_owned(), directory.join(ARCHIVE)] {
        let entries = match fs::read_dir(&dir) {
            Err(e) if e.kind() == io::ErrorKind::NotFound && dir != directory => continue,
            result => result?,
        };
        for entry in entries {
            let entry = entry?;
            let name = entry.file_name();
            let Some(stem) = name.to_str().and_then(|s| s.strip_suffix(".mhl")) else {
                continue;
            };
            let id = u64::from_str_radix(stem, 16)
                .map_err(|_| Error::Corrupt("invalid segment name".into()))?;
            if stem != format!("{id:016x}") || !entry.file_type()?.is_file() {
                return Err(Error::Corrupt("invalid segment file".into()));
            }
            segments.push(id);
        }
    }
    segments.sort_unstable();
    if segments.iter().enumerate().any(|(i, &s)| s != i as u64 + 1) {
        return Err(Error::Corrupt(
            "duplicate or gap in segment sequence".into(),
        ));
    }
    Ok(segments)
}

fn create_segment(directory: &Path, id: u64) -> Result<File> {
    let path = segment_path(directory, id);
    if path.try_exists()? {
        return Err(Error::Corrupt(format!("segment {id} already exists")));
    }
    // Only the current lock holder can publish a segment. A pending file from
    // an interrupted publication can be removed without touching any segment.
    let temporary = directory.join(".memoryh-pending-segment");
    match fs::remove_file(&temporary) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let mut file = private_file_options()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    file.write_all(SEGMENT_HEADER)?;
    file.sync_all()?;
    fs::rename(temporary, &path)?;
    sync_directory(directory)?;
    Ok(OpenOptions::new().read(true).append(true).open(path)?)
}

pub(crate) fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

fn private_file_options() -> OpenOptions {
    let mut options = OpenOptions::new();
    #[cfg(unix)]
    options.mode(0o600);
    options
}

fn replay_segment(
    file: File,
    segment: u64,
    last: bool,
    replay: &mut impl FnMut(Location, &[u8]) -> Result<()>,
) -> Result<(File, u64)> {
    let length = file.metadata()?.len();
    let mut reader = BufReader::new(file);
    let mut segment_header = [0; SEGMENT_HEADER.len()];
    if length < SEGMENT_HEADER.len() as u64 {
        return Err(Error::Corrupt(format!("short header in segment {segment}")));
    }
    reader.read_exact(&mut segment_header)?;
    if segment_header != *SEGMENT_HEADER {
        return Err(Error::Corrupt(format!(
            "unknown format in segment {segment}"
        )));
    }
    let mut offset = SEGMENT_HEADER.len() as u64;
    let mut payload = Vec::new();
    while length - offset >= FRAME_HEADER_SIZE as u64 {
        let mut header = [0; FRAME_HEADER_SIZE];
        reader.read_exact(&mut header)?;
        let (len, checksum) =
            frame_info(header).map_err(|error| at_batch(error, segment, offset))?;
        let start = offset + FRAME_HEADER_SIZE as u64;
        if length - start < len as u64 {
            break;
        }
        payload.resize(len, 0);
        reader.read_exact(&mut payload)?;
        if crc32fast::hash(&payload) != checksum {
            return Err(Error::Corrupt(format!(
                "checksum mismatch in segment {segment} at byte {offset}"
            )));
        }
        replay(
            Location {
                segment,
                offset: start,
            },
            &payload,
        )?;
        offset = start + len as u64;
    }
    let mut file = reader.into_inner();
    if offset != length {
        if !last {
            return Err(Error::Corrupt(format!(
                "incomplete batch in sealed segment {segment}"
            )));
        }
        file.set_len(offset)?;
        file.sync_all()?;
    }
    if last {
        file.seek(SeekFrom::Start(offset))?;
    }
    Ok((file, offset))
}

fn at_batch(error: Error, segment: u64, offset: u64) -> Error {
    Error::Corrupt(format!("segment {segment} at byte {offset}: {error}"))
}

#[cfg(all(test, unix))]
mod tests {
    use crate::{Error, Options, Store};

    #[test]
    fn dropping_store_releases_lock_with_a_duplicated_descriptor() {
        let directory = tempfile::tempdir().unwrap();
        let open = || Store::open(directory.path(), Options::default());
        let store = open().unwrap();
        let duplicate = store.log._lock.0.try_clone().unwrap();
        assert!(matches!(open(), Err(Error::Locked)));
        drop(store);
        let reopened = open().unwrap();
        drop(duplicate);
        assert!(matches!(open(), Err(Error::Locked)));
        drop(reopened);
        assert!(open().is_ok());
    }
}
