//! Resumable read of a fixed, committed WAL prefix without holding the writer lock.
use crate::{
    Error, Mutation, Result,
    format::{FRAME_HEADER_SIZE, SEGMENT_HEADER, frame_info},
    log::{self, Location},
};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RevisionCursor {
    pub(crate) position: Location,
    pub(crate) revision: u64,
    pub(crate) hash: u32,
}
impl Default for RevisionCursor {
    fn default() -> Self {
        Self {
            position: Location {
                segment: 1,
                offset: SEGMENT_HEADER.len() as u64,
            },
            revision: 0,
            hash: 0,
        }
    }
}
impl RevisionCursor {
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub(crate) fn visit(
        &mut self,
        dir: &Path,
        end: Location,
        mut visit: impl FnMut(u64, &[Mutation]) -> Result<()>,
    ) -> Result<()> {
        self.frames(dir, end, |next, payload| {
            let (_, batch) = crate::owned_mutations(payload)?;
            visit(next.revision, &batch)
        })
    }
    pub(crate) fn frames(
        &mut self,
        dir: &Path,
        end: Location,
        mut visit: impl FnMut(Self, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let corrupt = || Error::Corrupt("invalid revision cursor or WAL frame".into());
        if self.position > end {
            return Err(corrupt());
        }
        let mut payload = Vec::new();
        while self.position < end {
            let mut segment = self.position.segment;
            let mut offset = self.position.offset;
            let mut file = File::open(log::segment_path(dir, segment))?;
            let mut magic = [0; SEGMENT_HEADER.len()];
            file.read_exact(&mut magic)?;
            if &magic != SEGMENT_HEADER {
                return Err(corrupt());
            }
            let limit = if segment == end.segment {
                end.offset
            } else {
                file.metadata()?.len()
            };
            if offset < magic.len() as u64 || offset > limit {
                return Err(corrupt());
            }
            file.seek(SeekFrom::Start(offset))?;
            while offset < limit {
                let mut header = [0; FRAME_HEADER_SIZE];
                file.read_exact(&mut header)?;
                let (length, crc) = frame_info(header)?;
                offset = offset
                    .checked_add((length + FRAME_HEADER_SIZE) as u64)
                    .filter(|v| *v <= limit)
                    .ok_or_else(corrupt)?;
                payload.resize(length, 0);
                file.read_exact(&mut payload)?;
                let revision = u64::from_le_bytes(payload[..8].try_into().unwrap());
                if self.revision.checked_add(1) != Some(revision)
                    || crc32fast::hash(&payload) != crc
                {
                    return Err(corrupt());
                }
                let mut hash = crc32fast::Hasher::new_with_initial(self.hash);
                hash.update(&payload);
                let next = Self {
                    position: Location { segment, offset },
                    revision,
                    hash: hash.finalize(),
                };
                visit(next, &payload)?;
                *self = next;
            }
            if segment < end.segment {
                segment += 1;
                self.position = Location {
                    segment,
                    offset: magic.len() as u64,
                };
            }
        }
        Ok(())
    }
}
