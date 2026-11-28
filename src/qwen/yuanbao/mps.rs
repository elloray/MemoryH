//! Persistent native Metal worker. Rust owns all tokenization and ranking.
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::Result;
use crate::inference::inference_error;

pub(super) struct Mps {
    dir: PathBuf,
    worker: Option<Worker>,
}

pub(super) struct Worker {
    child: Child,
    input: ChildStdin,
    output: ChildStdout,
    legacy_prefix: Option<Vec<u32>>,
}

impl Mps {
    pub(super) fn open(dir: &Path) -> Result<Self> {
        let dir = dir.canonicalize()?;
        let worker = Worker::open(&dir)?;
        Ok(Self {
            dir,
            worker: Some(worker),
        })
    }

    pub(super) fn default_batch_size(&self) -> usize {
        if self.worker.as_ref().unwrap().legacy_prefix.is_some() {
            8
        } else {
            16
        }
    }

    // One entire question owns the pipe. A partial write, short read or bad
    // logit invalidates its framing; a later question must start at a handshake.
    pub(super) fn run(&mut self, score: impl FnOnce(&mut Worker) -> Result<()>) -> Result<()> {
        if self.worker.is_none() {
            self.worker = Some(Worker::open(&self.dir)?);
        }
        if let Err(error) = score(self.worker.as_mut().unwrap()) {
            drop(self.worker.take());
            return match Worker::open(&self.dir) {
                Ok(replacement) => {
                    self.worker = Some(replacement);
                    Err(error)
                }
                Err(restart) => Err(inference_error(format!(
                    "Yuanbao MPS scoring failed ({error}); restarting worker failed ({restart})"
                ))),
            };
        }
        Ok(())
    }
}

impl Worker {
    fn open(dir: &Path) -> Result<Self> {
        let name = if dir.join("yuanbao-mps-v2").try_exists()? {
            "yuanbao-mps-v2"
        } else {
            "yuanbao-mps"
        };
        let mut child = Command::new(dir.join(name))
            .arg(dir.join(format!("{name}.pt")))
            .env("PYTORCH_ENABLE_MPS_FALLBACK", "0")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut worker = Self {
            input: child.stdin.take().unwrap(),
            output: child.stdout.take().unwrap(),
            child,
            legacy_prefix: None,
        };
        let mut hello = [0; 4];
        worker.output.read_exact(&mut hello)?;
        if &hello == b"MPS1" {
            worker.legacy_prefix = Some(Vec::new());
        } else if &hello != b"MPS2" {
            return Err(inference_error("invalid Yuanbao MPS handshake"));
        }
        Ok(worker)
    }

    pub(super) fn prefix(&mut self, ids: &[u32]) -> Result<()> {
        if let Some(legacy) = &mut self.legacy_prefix {
            legacy.clear();
            legacy.extend_from_slice(ids);
        } else {
            let mut frame = Vec::with_capacity(8 + 4 * ids.len());
            frame.extend_from_slice(&0_u32.to_le_bytes());
            frame.extend_from_slice(&(ids.len() as u32).to_le_bytes());
            frame.extend(ids.iter().flat_map(|id| id.to_le_bytes()));
            self.input.write_all(&frame)?;
        }
        Ok(())
    }

    pub(super) fn send(&mut self, tails: &[Vec<u32>]) -> Result<()> {
        let width = tails.iter().map(Vec::len).max().unwrap();
        let mut request =
            Vec::with_capacity(8 + 4 * tails.iter().map(|row| 1 + row.len()).sum::<usize>());
        request.extend_from_slice(&(tails.len() as u32).to_le_bytes());
        if let Some(prefix) = &self.legacy_prefix {
            // Existing FP16 exports accept padded i64 IDs and a full mask.
            let width = prefix.len() + width;
            request.extend_from_slice(&(width as u32).to_le_bytes());
            for tail in tails {
                for &id in prefix.iter().chain(tail) {
                    request.extend_from_slice(&i64::from(id).to_le_bytes());
                }
                request.resize(request.len() + 8 * (width - prefix.len() - tail.len()), 0);
            }
            for tail in tails {
                for i in 0..width {
                    request
                        .extend_from_slice(&i64::from(i < prefix.len() + tail.len()).to_le_bytes());
                }
            }
        } else {
            request.extend_from_slice(&(width as u32).to_le_bytes());
            for tail in tails {
                request.extend_from_slice(&(tail.len() as u32).to_le_bytes());
            }
            for tail in tails {
                request.extend(tail.iter().flat_map(|id| id.to_le_bytes()));
            }
        }
        self.input.write_all(&request)?;
        self.input.flush()?;
        Ok(())
    }

    pub(super) fn receive(&mut self, rows: usize) -> Result<Vec<f32>> {
        let mut bytes = vec![0; rows * 8];
        self.output.read_exact(&mut bytes)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect())
    }
}

impl Drop for Worker {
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
            let mut mps = Mps::open(temp.path()).unwrap();
            let backup = temp.path().join("unavailable");
            if interrupt_restart {
                fs::rename(&executable, &backup).unwrap();
            }
            let result = mps.run(|worker| {
                worker.send(&[vec![1]])?;
                worker.send(&[vec![2]])?;
                super::super::scatter(&mut [0.], &[0], &worker.receive(1)?)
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
        let mut mps = Mps::open(&dir).unwrap();
        let score = |mps: &mut Mps| {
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
        let first_pid = mps.worker.as_ref().unwrap().child.id();
        let err = mps.run(|worker| {
            worker.prefix(&[70])?;
            worker.send(&[vec![80]])?;
            worker.child.kill()?;
            worker.child.wait()?;
            worker.send(&[vec![2]])
        });
        assert!(err.is_err());
        assert_ne!(mps.worker.as_ref().unwrap().child.id(), first_pid);
        assert_eq!(score(&mut mps), reference);
    }
}
