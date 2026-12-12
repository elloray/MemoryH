use std::hash::{BuildHasher, RandomState};
use std::io;
use std::mem::size_of;
use std::num::NonZeroUsize;
use std::sync::Mutex;

use lru::LruCache;

use super::log::{Location, LogReader};
use crate::{Record, Result};

pub(crate) const BLOCK_SIZE: usize = 4096;

/// Counters cover this open handle. The byte charge includes the cloned record,
/// metadata and owned buffers, excluding allocator overhead and the lookup index.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CacheStats {
    /// Reads served by the decoded-record cache.
    pub hits: u64,
    /// Misses in the decoded-record cache, including subsequent block hits.
    pub misses: u64,
    /// Successful record reads that needed at least one disk access.
    pub disk_reads: u64,
    /// Record reads served entirely by cached blocks after a decoded-record miss.
    pub block_hits: u64,
    /// Disk block loads. A straddling record can require two loads.
    pub block_reads: u64,
    pub evictions: u64,
    pub entries: usize,
    pub bytes: usize,
}

pub(crate) struct RecordCache {
    hash: RandomState,
    shards: Vec<Mutex<Cache>>,
}

impl RecordCache {
    pub(crate) fn new(bytes: usize) -> Self {
        let n = (bytes / (64 * 1024)).clamp(1, 32);
        Self {
            hash: RandomState::new(),
            shards: (0..n)
                .map(|i| Mutex::new(Cache::new(bytes / n + usize::from(i < bytes % n))))
                .collect(),
        }
    }

    pub(crate) fn shard(&self, id: &str) -> &Mutex<Cache> {
        &self.shards[self.hash.hash_one(id) as usize % self.shards.len()]
    }

    pub(crate) fn stats(&self) -> CacheStats {
        let mut sum = CacheStats::default();
        for shard in &self.shards {
            let stats = shard.lock().unwrap().stats();
            sum.hits += stats.hits;
            sum.misses += stats.misses;
            sum.disk_reads += stats.disk_reads;
            sum.block_hits += stats.block_hits;
            sum.block_reads += stats.block_reads;
            sum.evictions += stats.evictions;
            sum.entries += stats.entries;
            sum.bytes += stats.bytes;
        }
        sum
    }
}

pub(crate) struct Cache {
    contents: LruCache<String, (Record, usize)>,
    budget: usize,
    stats: CacheStats,
}

impl Cache {
    pub(crate) fn new(budget: usize) -> Self {
        Self {
            contents: LruCache::unbounded(),
            budget,
            stats: CacheStats::default(),
        }
    }

    pub(crate) fn get(&mut self, id: &str) -> Option<Record> {
        match self.contents.get(id) {
            Some((record, _)) => {
                self.stats.hits += 1;
                Some(record.clone())
            }
            None => {
                self.stats.misses += 1;
                None
            }
        }
    }

    pub(crate) fn loaded(&mut self, record: &Record, disk_reads: bool, block_reads: u64) {
        self.stats.disk_reads += u64::from(disk_reads);
        self.stats.block_hits += u64::from(!disk_reads);
        self.stats.block_reads += block_reads;
        let memory = &record.memory;
        let charge = size_of::<(String, Record, usize)>()
            + 2 * memory.id.len()
            + memory.key.len()
            + memory.source.len()
            + memory.body.len()
            + record.supersedes.as_ref().map_or(0, String::len)
            + memory.meta.as_deref().map_or(0, |meta| {
                // String and Vec clones retain the contents, not spare capacity.
                size_of::<crate::MemoryMeta>()
                    + meta.session_id.as_ref().map_or(0, String::len)
                    + meta.role.as_ref().map_or(0, String::len)
                    + meta.namespace.as_ref().map_or(0, String::len)
                    + (meta.tags.len() + meta.entities.len()) * size_of::<String>()
                    + meta
                        .tags
                        .iter()
                        .chain(&meta.entities)
                        .map(String::len)
                        .sum::<usize>()
            });
        if charge > self.budget || self.contents.contains(&memory.id) {
            return;
        }
        while charge > self.budget - self.stats.bytes {
            let (_, (_, size)) = self.contents.pop_lru().expect("positive cache byte charge");
            self.stats.bytes -= size;
            self.stats.evictions += 1;
        }
        self.contents
            .put(memory.id.clone(), (record.clone(), charge));
        self.stats.bytes += charge;
    }

    pub(crate) fn stats(&self) -> CacheStats {
        CacheStats {
            entries: self.contents.len(),
            ..self.stats
        }
    }
}

pub(crate) struct BlockCache {
    shards: Vec<Mutex<LruCache<Location, Vec<u8>>>>,
    hash: RandomState,
}

impl BlockCache {
    pub(crate) fn new(budget: usize) -> io::Result<Option<Self>> {
        if budget == 0 {
            return Ok(None);
        }
        let charge = BLOCK_SIZE + size_of::<(Location, Vec<u8>)>();
        let capacity = NonZeroUsize::new(budget / charge).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "block budget cannot hold a 4 KiB block",
            )
        })?;
        Ok(Some(Self {
            shards: (0..capacity.get().min(32))
                .map(|i| {
                    let n = capacity.get().min(32);
                    Mutex::new(LruCache::new(
                        NonZeroUsize::new(capacity.get() / n + usize::from(i < capacity.get() % n))
                            .unwrap(),
                    ))
                })
                .collect(),
            hash: RandomState::new(),
        }))
    }

    pub(crate) fn clear(&self) {
        for shard in &self.shards {
            shard.lock().unwrap().clear();
        }
    }

    pub(crate) fn read(
        &self,
        log: &LogReader,
        location: Location,
        len: usize,
    ) -> Result<(Vec<u8>, u64)> {
        let mut data = Vec::with_capacity(len);
        let mut disk_reads = 0;
        while data.len() < len {
            let offset = location.offset + data.len() as u64;
            let start = (offset % BLOCK_SIZE as u64) as usize;
            let count = (len - data.len()).min(BLOCK_SIZE - start);
            let end = start + count;
            let block_at = Location {
                segment: location.segment,
                offset: offset - start as u64,
            };
            let shard = &self.shards[self.hash.hash_one(block_at) as usize % self.shards.len()];
            if let Some(block) = shard
                .lock()
                .unwrap()
                .get(&block_at)
                .filter(|b| b.len() >= end)
            {
                data.extend_from_slice(&block[start..end]);
                continue;
            }
            let block = log.read_block(block_at, BLOCK_SIZE)?;
            if block.len() < end {
                return Err(
                    io::Error::new(io::ErrorKind::UnexpectedEof, "short record block").into(),
                );
            }
            disk_reads += 1;
            data.extend_from_slice(&block[start..end]);
            let mut blocks = shard.lock().unwrap();
            if blocks.peek(&block_at).is_none_or(|b| b.len() < block.len()) {
                blocks.put(block_at, block);
            }
        }
        Ok((data, disk_reads))
    }
}
