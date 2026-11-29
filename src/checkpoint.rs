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

use crate::{Error, Index, RecordLocation, Result, Version, log, retrieval::sealed};

const MAGIC: &[u8; 8] = b"MHIDX002";
const FOOTER: usize = 20;

#[derive(Copy, Clone, Serialize, Deserialize)]
pub(crate) struct Span {
    start: u64,
    bytes: u64,
}

pub(crate) struct Mapping {
    file: Arc<Mmap>,
    data_end: usize,
}

#[derive(Clone)]
pub(crate) struct Mapped<T> {
    mapping: Arc<Mmap>,
    start: usize,
    end: usize,
    element: PhantomData<T>,
}

impl<T: Pod> Mapped<T> {
    pub(crate) fn as_slice(&self) -> &[T] {
        bytemuck::cast_slice(&self.mapping[self.start..self.end])
    }
}

impl Mapping {
    fn open(file: &File, data_end: usize) -> Result<Self> {
        // The lock holder publishes by rename and never mutates this inode.
        let map = unsafe { memmap2::MmapOptions::new().len(data_end.max(1)).map(file)? };
        Ok(Self {
            file: Arc::new(map),
            data_end,
        })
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
            mapping: self.file.clone(),
            start,
            end,
            element: PhantomData,
        })
    }
}

pub(crate) struct Writer<'a> {
    output: BufWriter<&'a mut File>,
    hash: crc32fast::Hasher,
    position: u64,
}

impl Writer<'_> {
    fn bytes(&mut self, data: &[u8]) -> Result<()> {
        self.output.write_all(data)?;
        self.hash.update(data);
        self.position += data.len() as u64;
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

fn path_for(dir: &Path, id: u64) -> PathBuf {
    dir.join(format!("{id:016x}.mhi"))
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
    if &file[end + 12..] != MAGIC {
        return Err(invalid());
    }
    let data_end = u64::from_le_bytes(file[end..end + 8].try_into().unwrap());
    let checksum = u32::from_le_bytes(file[end + 8..end + 12].try_into().unwrap());
    if data_end > end as u64 || crc32fast::hash(&file[..end + 8]) != checksum {
        return Err(invalid());
    }
    let meta: Metadata = bincode::DefaultOptions::new()
        .with_limit((end - data_end as usize) as u64)
        .deserialize(&file[data_end as usize..end])
        .map_err(|_| invalid())?;
    if meta.source != *src || meta.previous != previous || meta.through.0 <= previous.0 {
        return Err(invalid());
    }
    // CRC verification touched every page. Use a fresh, demand-paged view
    // for the lifetime of the index instead of retaining that resident scan.
    drop(file);
    let mapping = Mapping::open(&descriptor, data_end as usize)?;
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
            output: BufWriter::new(tmp.as_file_mut()),
            hash: Default::default(),
            position: 0,
        };
        let retrieval = self.retrieval.save_segment(
            delta.edits.iter().filter_map(|e| e.id.as_deref()),
            delta.first_generation,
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
        writer.bytes(&metadata)?;
        writer.bytes(&start.to_le_bytes())?;
        writer
            .output
            .write_all(&std::mem::take(&mut writer.hash).finalize().to_le_bytes())?;
        writer.output.write_all(MAGIC)?;
        writer.output.flush()?;
        drop(writer);
        tmp.as_file().sync_all()?;
        // The writer already owns the decoded directory. Install its mapped
        // arrays without decoding a second copy of all the document metadata.
        let mapping = Mapping::open(tmp.as_file(), start as usize)?;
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
        assert_eq!(earlier.lexical("term3", 200).len(), 19);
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
        assert_eq!(reopened.index.retrieval.lexical("ocean", 1), ["first"]);
        assert!(reopened.index.retrieval.lexical("ember", 1).is_empty());
        assert_eq!(reopened.index.retrieval.lexical("next", 1), ["second"]);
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
            let hits = index.retrieval.lexical("project837", 10);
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
