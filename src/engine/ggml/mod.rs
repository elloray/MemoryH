//! In-process GGML inference and the legacy framed Metal worker transport.
mod native;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::Result;
use crate::inference::inference_error;

pub(super) struct Ggml {
    dir: PathBuf,
    embedding: bool,
    pub(super) ragged: bool,
    pub(super) q8: bool,
    worker: Option<Worker>,
}

pub(super) struct Worker {
    backend: Backend,
    legacy_prefix: Option<Vec<u32>>,
    pub(super) grouped: bool,
    ragged: bool,
    q8: bool,
}

enum Backend {
    Native(native::Native),
    Pipe(Pipe),
}

struct Pipe {
    input: ChildStdin,
    output: ChildStdout,
    child: Child,
}

pub(super) fn budgets() -> Result<(usize, usize)> {
    let cuda = cfg!(target_os = "linux");
    let rows = super::positive_setting("MEMORYH_GGML_MAX_ROWS", if cuda { 128 } else { 32 })?;
    let tokens =
        super::positive_setting("MEMORYH_GGML_TOKEN_BUDGET", if cuda { 8192 } else { 4096 })?;
    if rows > 256 || !(2048..=65536).contains(&tokens) {
        return Err(inference_error("invalid GGML device budget"));
    }
    Ok((rows, tokens))
}

impl Ggml {
    pub(super) fn open(dir: &Path) -> Result<Self> {
        Self::open_model(dir, false)
    }

    pub(super) fn open_model(dir: &Path, embedding: bool) -> Result<Self> {
        let dir = dir.canonicalize()?;
        let worker = Worker::open(&dir, embedding)?;
        Ok(Self {
            dir,
            embedding,
            ragged: worker.ragged,
            q8: worker.q8,
            worker: Some(worker),
        })
    }

    fn reopen(&self) -> Result<Worker> {
        let worker = Worker::open(&self.dir, self.embedding)?;
        if worker.q8 != self.q8 || worker.ragged != self.ragged {
            return Err(inference_error("Metal model changed while store was open"));
        }
        Ok(worker)
    }

    pub(super) fn grouped(&self) -> bool {
        self.worker.as_ref().is_some_and(|w| w.grouped)
    }

    pub(super) fn default_batch_size(&self) -> usize {
        if self.ragged {
            if cfg!(target_os = "linux") { 128 } else { 32 }
        } else if self.worker.as_ref().unwrap().legacy_prefix.is_some() {
            8
        } else {
            16
        }
    }

    // One entire question owns the pipe. A partial write, short read or bad
    // logit invalidates its framing; a later question must start at a handshake.
    pub(super) fn run(&mut self, score: impl FnOnce(&mut Worker) -> Result<()>) -> Result<()> {
        if self.worker.is_none() {
            self.worker = Some(self.reopen()?);
        }
        if let Err(error) = score(self.worker.as_mut().unwrap()) {
            drop(self.worker.take());
            return match self.reopen() {
                Ok(replacement) => {
                    self.worker = Some(replacement);
                    Err(error)
                }
                Err(restart) => Err(inference_error(format!(
                    "Metal inference failed ({error}), restarting worker failed ({restart})"
                ))),
            };
        }
        Ok(())
    }
}

impl Worker {
    fn open(dir: &Path, embedding: bool) -> Result<Self> {
        let library = dir.join(libloading::library_filename("memoryh-ggml-ffi"));
        if library.try_exists()? {
            let model = dir.join(if embedding {
                "qwen-embedding.gguf"
            } else {
                "yuanbao.gguf"
            });
            let native = native::Native::open(&library, &model, embedding)?;
            return Ok(Self {
                q8: native.q8,
                backend: Backend::Native(native),
                grouped: true,
                ragged: true,
                legacy_prefix: None,
            });
        }
        let ggml = dir.join("memoryh-ggml").is_file();
        let name = if ggml {
            "memoryh-ggml"
        } else if embedding
            && dir.join("qwen-embedding-mps-v2").is_file()
            && dir.join("qwen-embedding-mps-v2.pt").is_file()
        {
            "qwen-embedding-mps-v2"
        } else if embedding {
            "qwen-embedding-mps"
        } else if dir.join("yuanbao-mps-sdpa").try_exists()? {
            "yuanbao-mps-sdpa"
        } else if dir.join("yuanbao-mps-v2").try_exists()? {
            "yuanbao-mps-v2"
        } else {
            "yuanbao-mps"
        };
        let mut command = Command::new(dir.join(name));
        if ggml {
            let (file, mode) = if embedding {
                ("qwen-embedding.gguf", "embedding")
            } else {
                ("yuanbao.gguf", "rank")
            };
            command.arg(dir.join(file)).arg(mode);
        } else {
            command.arg(dir.join(format!("{name}.pt")));
        }
        let mut child = command
            .env("PYTORCH_ENABLE_MPS_FALLBACK", "0")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut pipe = Pipe {
            input: child.stdin.take().unwrap(),
            output: child.stdout.take().unwrap(),
            child,
        };
        let mut hello = [0; 4];
        pipe.output.read_exact(&mut hello)?;
        let mut worker = Self {
            backend: Backend::Pipe(pipe),
            legacy_prefix: None,
            grouped: false,
            ragged: ggml,
            q8: false,
        };
        if ggml {
            worker.q8 = embedding && &hello == b"GGEQ";
            if !worker.q8 && hello != *(if embedding { b"GGE1" } else { b"GGR1" }) {
                return Err(inference_error("invalid ggml-metal handshake"));
            }
            worker.grouped = true;
        } else if embedding {
            worker.grouped = &hello == b"EMB2";
            if !worker.grouped && &hello != b"EMB1" {
                return Err(inference_error("invalid Qwen embedding handshake"));
            }
        } else if &hello == b"MPS1" {
            worker.legacy_prefix = Some(Vec::new());
        } else if &hello == b"MPS3" {
            worker.grouped = true;
        } else if &hello != b"MPS2" {
            return Err(inference_error("invalid Yuanbao MPS handshake"));
        }
        Ok(worker)
    }

    pub(super) fn score_groups(
        &mut self,
        groups: &[(&[u32], Vec<&[u32]>)],
    ) -> Result<Option<Vec<f32>>> {
        match &mut self.backend {
            Backend::Native(native) => native.score_groups(groups),
            Backend::Pipe(_) => Ok(None),
        }
    }
    pub(super) fn prefix(&mut self, ids: &[u32]) -> Result<()> {
        let pipe = match &mut self.backend {
            Backend::Native(n) => return n.prefix(ids),
            Backend::Pipe(p) => p,
        };
        if let Some(legacy) = &mut self.legacy_prefix {
            legacy.clear();
            legacy.extend_from_slice(ids);
        } else {
            let mut frame = Vec::with_capacity(8 + 4 * ids.len());
            frame.extend_from_slice(&0_u32.to_le_bytes());
            frame.extend_from_slice(&(ids.len() as u32).to_le_bytes());
            frame.extend(ids.iter().flat_map(|id| id.to_le_bytes()));
            pipe.input.write_all(&frame)?;
        }
        Ok(())
    }

    pub(super) fn send(&mut self, tails: &[impl AsRef<[u32]>]) -> Result<()> {
        let pipe = match &mut self.backend {
            Backend::Native(n) => return n.send(tails),
            Backend::Pipe(p) => p,
        };
        let width = tails.iter().map(|row| row.as_ref().len()).max().unwrap();
        let mut request = Vec::with_capacity(
            8 + 4 * tails
                .iter()
                .map(|row| 1 + row.as_ref().len())
                .sum::<usize>(),
        );
        request.extend_from_slice(&(tails.len() as u32).to_le_bytes());
        if let Some(prefix) = &self.legacy_prefix {
            // Existing FP16 exports accept padded i64 IDs and a full mask.
            let width = prefix.len() + width;
            request.extend_from_slice(&(width as u32).to_le_bytes());
            for tail in tails.iter().map(AsRef::as_ref) {
                for &id in prefix.iter().chain(tail) {
                    request.extend_from_slice(&i64::from(id).to_le_bytes());
                }
                request.resize(request.len() + 8 * (width - prefix.len() - tail.len()), 0);
            }
            for tail in tails.iter().map(AsRef::as_ref) {
                for i in 0..width {
                    request
                        .extend_from_slice(&i64::from(i < prefix.len() + tail.len()).to_le_bytes());
                }
            }
        } else {
            request.extend_from_slice(&(width as u32).to_le_bytes());
            for tail in tails.iter().map(AsRef::as_ref) {
                request.extend_from_slice(&(tail.len() as u32).to_le_bytes());
            }
            for tail in tails.iter().map(AsRef::as_ref) {
                request.extend(tail.iter().flat_map(|id| id.to_le_bytes()));
            }
        }
        pipe.input.write_all(&request)?;
        pipe.input.flush()?;
        Ok(())
    }

    pub(super) fn receive(&mut self, rows: usize) -> Result<Vec<f32>> {
        self.receive_group(rows * 2)
    }

    pub(super) fn receive_group(&mut self, count: usize) -> Result<Vec<f32>> {
        let pipe = match &mut self.backend {
            Backend::Native(n) => return n.drain(count),
            Backend::Pipe(p) => p,
        };
        if self.grouped {
            pipe.input.write_all(&[0; 8])?;
            pipe.input.flush()?;
        }
        self.receive_values(count)
    }

    pub(super) fn receive_values(&mut self, count: usize) -> Result<Vec<f32>> {
        let pipe = match &mut self.backend {
            Backend::Native(n) => return n.drain(count),
            Backend::Pipe(p) => p,
        };
        let mut bytes = vec![0; count * 4];
        pipe.output.read_exact(&mut bytes)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect())
    }
}

impl Drop for Pipe {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::{env, fs};

    #[test]
    fn failed_frame_exchange_cannot_supply_logits_to_the_next_query() {
        for (fault, interrupt_restart) in [("short", false), ("invalid", true)] {
            let temp = tempfile::tempdir().unwrap();
            let executable = temp.path().join("yuanbao-mps");
            let first_reply = if fault == "short" {
                r"printf '\000\000'; exit 0"
            } else {
                // Nonfinite logits followed by a valid, stale frame.
                r"printf '\000\000\200\177\000\000\000\000\000\000\000\000\000\000\020\101'"
            };
            let script = format!(
                r#"#!/bin/sh
printf MPS1
if [ ! -e "$1.started" ]; then
    : > "$1.started"
    dd bs=1 count=48 of=/dev/null 2>/dev/null
    {first_reply}
else
    dd bs=1 count=24 of=/dev/null 2>/dev/null
    printf '\000\000\000\000\000\000\240\100'
fi
exec cat >/dev/null
"#
            );
            fs::write(&executable, script).unwrap();
            fs::set_permissions(&executable, fs::Permissions::from_mode(0o700)).unwrap();
            let mut mps = Ggml::open(temp.path()).unwrap();
            let backup = temp.path().join("unavailable");
            if interrupt_restart {
                fs::rename(&executable, &backup).unwrap();
            }
            let result = mps.run(|worker| {
                worker.send(&[vec![1]])?;
                worker.send(&[vec![2]])?;
                crate::engine::yuanbao::scatter(&mut [0.], &[0], &worker.receive(1)?)
            });
            assert!(result.is_err());
            if interrupt_restart {
                assert!(mps.worker.is_none());
                fs::rename(&backup, &executable).unwrap();
            }
            mps.run(|worker| {
                worker.send(&[vec![3]])?;
                assert_eq!(worker.receive(1)?, [0., 5.]);
                Ok(())
            })
            .unwrap();
        }
    }

    #[test]
    #[ignore = "requires the native Metal worker and real Yuanbao FP16 weights"]
    fn local_gpu_restarts_after_a_broken_write_and_scores_again() {
        let dir = PathBuf::from(env::var_os("MEMORYH_TEST_MPS_DIR").expect("MEMORYH_TEST_MPS_DIR"));
        let mut mps = Ggml::open(&dir).unwrap();
        let score = |mps: &mut Ggml| {
            let mut logits = Vec::new();
            mps.run(|worker| {
                worker.prefix(&[40])?;
                worker.send(&[vec![50]])?;
                logits = worker.receive(1)?;
                Ok(())
            })
            .unwrap();
            assert!(logits.iter().all(|x| x.is_finite()));
            logits
        };
        let reference = score(&mut mps);
        let pid = |m: &Ggml| match &m.worker.as_ref().unwrap().backend {
            Backend::Pipe(p) => p.child.id(),
            _ => panic!("requires a pipe worker"),
        };
        let first_pid = pid(&mps);
        let err = mps.run(|worker| {
            worker.prefix(&[70])?;
            worker.send(&[vec![80]])?;
            let Backend::Pipe(p) = &mut worker.backend else {
                unreachable!()
            };
            p.child.kill()?;
            p.child.wait()?;
            worker.send(&[vec![2]])
        });
        assert!(err.is_err());
        assert_ne!(pid(&mps), first_pid);
        assert_eq!(score(&mut mps), reference);
    }
}

pub(in crate::engine) fn encoder_dir() -> Option<std::ffi::OsString> {
    std::env::var_os("MEMORYH_ENCODER_GGML_DIR")
        .or_else(|| std::env::var_os("MEMORYH_ENCODER_MPS_DIR"))
}

pub(in crate::engine) fn reranker_dir() -> Option<std::ffi::OsString> {
    std::env::var_os("MEMORYH_RERANKER_GGML_DIR")
        .or_else(|| std::env::var_os("MEMORYH_YUANBAO_MPS_DIR"))
}
