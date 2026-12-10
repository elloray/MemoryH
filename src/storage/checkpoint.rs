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

use super::{Index, RecordLocation, log};
use crate::{Error, Result, Version, retrieval::sealed};

const MAGIC: &[u8; 8] = b"MHIDX004";
const MAGIC_V3: &[u8; 8] = b"MHIDX003";
const LEGACY: &[u8; 8] = b"MHIDX002";
const FOOTER: usize = 20;
const CHECK_BYTES: usize = 64 * 1024;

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
    pub(crate) wal_backed: bool,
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
    fn new(map: Mmap, data_end: usize, dir: &Path, through_segment: u64, wal_backed: bool) -> Self {
        Self {
            integrity: None,
            file: Arc::new(map),
            data_end,
            wal: WalMapping::new(dir, through_segment),
            wal_backed,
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
                let wal = File::open(log::segment_path(&self.dir, segment))?;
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
    pub(crate) edits: Vec<Edit>,
    pub(crate) first_revision: u64,
    pub(crate) first_generation: u64,
    pub(crate) previous_hash: u32,
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Source {
    segment: u64,
    length: u64,
    // Identity and change time prevent a copied, replaced or modified WAL from
    // being mistaken for the exact file verified when the sidecar was written.
    identity: (u64, u64, i64, i64),
}

#[cfg(unix)]
fn source(path: &Path, segment: u64) -> Result<Source> {
    use std::os::unix::fs::MetadataExt;
    let m = fs::metadata(log::segment_path(path, segment))?;
    Ok(Source {
        segment,
        length: m.len(),
        identity: (m.dev(), m.ino(), m.ctime(), m.ctime_nsec()),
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
    source: Source,
    previous: (u64, u32),
    through: (u64, u32),
    edits: Vec<Edit>,
    retrieval: sealed::Segment,
}

pub(crate) fn path_for(dir: &Path, id: u64) -> PathBuf {
    dir.join(format!("{id:016x}.mhi"))
}

pub(crate) fn remove_segment_checkpoints(dir: &Path, from: u64, through: u64) -> Result<()> {
    for seg in from..=through {
        match fs::remove_file(path_for(dir, seg)) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

fn read_checkpoint(
    path: &Path,
    src: &Source,
    previous: (u64, u32),
) -> Result<(Vec<Edit>, (u64, u32), sealed::Loaded)> {
    let descriptor = File::open(path)?;
    // Published files are immutable. Only the store's exclusive lock holder
    // publishes replacements, always by rename, never by truncating a mapping.
    let file = unsafe { Mmap::map(&descriptor)? };
    let invalid = || Error::Corrupt("invalid segment checkpoint".into());
    let end = file.len().checked_sub(FOOTER).ok_or_else(invalid)?;
    let wal_backed = &file[end + 12..] == MAGIC || &file[end + 12..] == MAGIC_V3;
    if !wal_backed && &file[end + 12..] != LEGACY {
        return Err(invalid());
    }
    let data_end = u64::from_le_bytes(file[end..end + 8].try_into().unwrap());
    let checksum = u32::from_le_bytes(file[end + 8..end + 12].try_into().unwrap());
    let data_end = usize::try_from(data_end).map_err(|_| invalid())?;
    if data_end > end {
        return Err(invalid());
    }
    let crc_start = if wal_backed { data_end } else { 0 };
    if crc32fast::hash(&file[crc_start..end + 8]) != checksum {
        return Err(invalid());
    }
    let (meta_end, integrity) = if wal_backed {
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
    } else {
        (end, None)
    };
    let meta: Metadata = bincode::DefaultOptions::new()
        .with_limit((meta_end - data_end) as u64)
        .deserialize(&file[data_end..meta_end])
        .map_err(|_| invalid())?;
    if meta.source != *src || meta.previous != previous || meta.through.0 <= previous.0 {
        return Err(invalid());
    }
    let mut mapping = Mapping::new(
        file,
        data_end,
        path.parent().unwrap(),
        src.segment,
        wal_backed,
    );
    mapping.integrity = integrity;
    Ok((meta.edits, meta.through, meta.retrieval.load(&mapping)?))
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
        let Ok((edits, (revision, hash), retrieval)) = result else {
            return false;
        };
        let index = Arc::make_mut(&mut self.retrieval);
        for edit in edits {
            if let Some(old) = self.heads.remove(&edit.key) {
                index.remove(&old);
            }
            if let (Some(id), Some(at)) = (&edit.id, edit.record) {
                self.heads.insert(edit.key.clone(), id.clone());
                self.by_id.insert(id.clone(), at);
            }
            self.versions.entry(edit.key).or_default().push(Version {
                revision: edit.revision,
                id: edit.id,
            });
        }
        index.install_segment(retrieval, false);
        self.revision = revision;
        self.history_hash = hash;
        self.start_delta();
        true
    }

    fn start_delta(&mut self) {
        self.delta = Some(Delta {
            first_revision: self.revision,
            previous_hash: self.history_hash,
            first_generation: self.retrieval.generation(),
            edits: Vec::new(),
        });
    }

    pub(crate) fn seal(&mut self, dir: &Path, segment: u64) {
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
        let start = writer.position;
        let meta = Metadata {
            source: src,
            previous,
            through: (self.revision, self.history_hash),
            edits: delta.edits,
            retrieval,
        };
        let metadata = bincode::DefaultOptions::new()
            .serialize(&meta)
            .map_err(|e| Error::Corrupt(e.to_string()))?;
        if !start.is_multiple_of(CHECK_BYTES as u64) {
            writer
                .checks
                .push(std::mem::take(&mut writer.hash).finalize());
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let mut crc = crc32fast::Hasher::new();
        for data in [
            &metadata[..],
            bytemuck::cast_slice(&writer.checks),
            &stamp.to_le_bytes(),
            &start.to_le_bytes(),
        ] {
            writer.output.write_all(data)?;
            crc.update(data);
        }
        writer.output.write_all(&crc.finalize().to_le_bytes())?;
        writer.output.write_all(MAGIC)?;
        writer.output.flush()?;
        drop(writer);
        tmp.as_file()
            .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(stamp))?;
        tmp.as_file().sync_all()?;
        // The writer already owns the decoded directory. Install its mapped
        // arrays without decoding a second copy of all the document metadata.
        let map = unsafe { Mmap::map(tmp.as_file())? };
        let mapping = Mapping::new(map, start as usize, dir, segment, true);
        let loaded = meta.retrieval.load(&mapping)?;
        tmp.persist(path_for(dir, segment)).map_err(|e| e.error)?;
        log::sync_directory(dir)?;
        Arc::make_mut(&mut self.retrieval).install_segment(loaded, true);
        Ok(())
    }
}

#[cfg(all(test, unix, target_endian = "little"))]
mod tests {
    use super::*;
    use crate::{Memory, Mutation, Options, Query, SearchOptions, Store};
    use std::io::{Read, Seek, SeekFrom};

    #[test]
    fn sealed_layers_match_wal_across_edits_rebuilds_and_a_torn_tail() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path();
        let options = Options {
            segment_bytes: 128,
            ..Options::default()
        };
        let memory = |n: usize, key: String| Memory {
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
        for i in 0..2 {
            store
                .apply(&[Mutation::Put(Memory {
                    id: i.to_string(),
                    key: i.to_string(),
                    body: "term ".repeat(50),
                    source: String::new(),
                })])
                .unwrap();
        }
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
                        "checkpoint::tests::benchmark_checkpoint_open",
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
