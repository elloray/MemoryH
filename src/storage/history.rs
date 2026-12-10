//! Two sorted indexes over the same immutable edit rows. Only the current segment
//! and histories actually requested by the caller allocate per-version strings.
use super::{
    RecordLocation,
    checkpoint::{Bloom, Edit, Mapped, Mapping, Span, Writer},
    log::Location,
};
use crate::{Error, Result, Version};
use std::sync::Arc;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Row {
    revision: u64,
    segment: u64,
    offset: u64,
    len: u32,
    crc: u32,
    key: [u32; 2],
    id: [u32; 2],
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Directory {
    strings: Span,
    rows: Span,
    ids: Span,
}

pub(super) struct Table {
    strings: Mapped<u8>,
    rows: Mapped<Row>,
    ids: Mapped<u32>,
    bloom: Bloom,
}

fn invalid() -> Error {
    Error::Corrupt("invalid checkpoint history index".into())
}
fn range(pair: [u32; 2]) -> std::ops::Range<usize> {
    pair[0] as usize..pair[1] as usize
}

impl Directory {
    pub fn write(edits: &[Edit], writer: &mut Writer) -> Result<Self> {
        let mut bytes = Vec::new();
        let mut append = |text: &str| -> Result<_> {
            let start = u32::try_from(bytes.len()).map_err(|_| Error::BatchTooLarge)?;
            bytes.extend_from_slice(text.as_bytes());
            Ok([
                start,
                u32::try_from(bytes.len()).map_err(|_| Error::BatchTooLarge)?,
            ])
        };
        let mut order: Vec<_> = edits.iter().collect();
        // Stable sort preserves multiple changes to one key in the same revision.
        order.sort_by(|a, b| a.key.cmp(&b.key));
        let mut rows = Vec::with_capacity(order.len());
        let mut ids = Vec::new();
        for (i, e) in order.iter().enumerate() {
            if e.id.is_some() {
                ids.push(i as u32);
            }
            rows.push(Row {
                revision: e.revision,
                key: append(&e.key)?,
                id: append(e.id.as_deref().unwrap_or(""))?,
                segment: e.record.map_or(0, |r| r.location.segment),
                offset: e.record.map_or(0, |r| r.location.offset),
                len: e.record.map_or(0, |r| r.len as u32),
                crc: e.record.map_or(0, |r| r.checksum),
            });
        }
        ids.sort_unstable_by(|a, b| order[*a as usize].id.cmp(&order[*b as usize].id));
        Ok(Self {
            strings: writer.array(&bytes)?,
            rows: writer.array(&rows)?,
            ids: writer.array(&ids)?,
        })
    }
    pub fn load(self, mapping: &Mapping) -> Result<Arc<Table>> {
        let rows: Mapped<Row> = mapping.array(self.rows)?;
        let mut t = Table {
            bloom: Bloom::new(rows.as_slice().len()),
            rows,
            strings: mapping.array(self.strings)?,
            ids: mapping.array(self.ids)?,
        };
        t.strings.verify()?;
        t.rows.verify()?;
        t.ids.verify()?;
        let strings = std::str::from_utf8(t.strings.as_slice()).map_err(|_| invalid())?;
        if t.rows
            .as_slice()
            .iter()
            .any(|r| strings.get(range(r.key)).is_none() || strings.get(range(r.id)).is_none())
            || t.ids
                .as_slice()
                .iter()
                .any(|&i| i as usize >= t.rows.as_slice().len())
        {
            return Err(invalid());
        }
        for r in t.rows.as_slice() {
            t.bloom.insert(&strings[range(r.key)]);
            if r.segment != 0 {
                t.bloom.insert(&strings[range(r.id)]);
            }
        }
        Ok(Arc::new(t))
    }
}
impl Table {
    fn text(&self, pair: [u32; 2]) -> &str {
        // Every referenced slice was checked when the immutable mapping was loaded.
        unsafe { std::str::from_utf8_unchecked(&self.strings.as_slice()[range(pair)]) }
    }
    pub fn edits(&self) -> impl Iterator<Item = (&str, Option<&str>, u64)> {
        self.rows.as_slice().iter().map(|r| {
            (
                self.text(r.key),
                (r.segment != 0).then(|| self.text(r.id)),
                r.revision,
            )
        })
    }
    fn versions(&self, key: &str) -> &[Row] {
        let rows = self.rows.as_slice();
        let lo = rows.partition_point(|r| self.text(r.key) < key);
        let rest = &rows[lo..];
        &rest[..rest.partition_point(|r| self.text(r.key) == key)]
    }
    fn location(&self, id: &str, hash: u64) -> Option<RecordLocation> {
        if !self.bloom.contains(hash) {
            return None;
        }
        let rows = self.rows.as_slice();
        let ids = self.ids.as_slice();
        let slot = ids
            .binary_search_by(|i| self.text(rows[*i as usize].id).cmp(id))
            .ok()?;
        let r = rows[ids[slot] as usize];
        Some(RecordLocation {
            revision: r.revision,
            location: Location {
                segment: r.segment,
                offset: r.offset,
            },
            len: r.len as usize,
            checksum: r.crc,
        })
    }
}
#[derive(Clone, Default)]
pub(crate) struct Locations {
    tail: im::HashMap<String, RecordLocation>,
    tables: im::Vector<Arc<Table>>,
}
impl Locations {
    pub(super) fn table_count(&self) -> usize {
        self.tables.len()
    }
    pub fn get(&self, id: &str) -> Option<RecordLocation> {
        self.tail.get(id).copied().or_else(|| {
            let hash = Bloom::hash(id);
            self.tables.iter().rev().find_map(|t| t.location(id, hash))
        })
    }
    pub fn insert(&mut self, id: String, at: RecordLocation) {
        self.tail.insert(id, at);
    }
    pub(super) fn replace_prefix(&mut self, count: usize, merged: Arc<Table>) {
        super::checkpoint::replace_prefix(&mut self.tables, count, merged);
    }
    pub(super) fn seal(&mut self, table: Arc<Table>) {
        self.tables.push_back(table);
        self.tail.clear();
    }
    pub fn head_at<'a>(&'a self, key: &str, revision: u64) -> Option<&'a str> {
        for t in self.tables.iter().rev() {
            let rows = t.versions(key);
            let end = rows.partition_point(|r| r.revision <= revision);
            if let Some(i) = end.checked_sub(1) {
                let r = rows[i];
                return (r.segment != 0).then(|| t.text(r.id));
            }
        }
        None
    }
    pub(super) fn all_edits(&self) -> impl Iterator<Item = Edit> + '_ {
        self.tables.iter().flat_map(|table| {
            table.rows.as_slice().iter().map(|r| {
                let at = (r.segment != 0).then_some(RecordLocation {
                    revision: r.revision,
                    location: Location {
                        segment: r.segment,
                        offset: r.offset,
                    },
                    len: r.len as usize,
                    checksum: r.crc,
                });
                Edit {
                    key: table.text(r.key).into(),
                    id: at.map(|_| table.text(r.id).into()),
                    revision: r.revision,
                    record: at,
                }
            })
        })
    }
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.tables
            .iter()
            .flat_map(|t| t.edits().map(|(k, _, _)| k))
    }
    pub fn history(&self, key: &str) -> Vec<Version> {
        self.tables
            .iter()
            .flat_map(|t| {
                t.versions(key).iter().map(|r| Version {
                    revision: r.revision,
                    id: (r.segment != 0).then(|| t.text(r.id).into()),
                })
            })
            .collect()
    }
}

/// Current heads borrow sealed checkpoint strings. The tail also holds tombstones
/// so a retract never exposes a head from an earlier segment.
#[derive(Clone, Default)]
pub(crate) struct Heads {
    tail: im::HashMap<String, Option<String>>,
    tables: im::Vector<Arc<Table>>,
}
impl Heads {
    pub(super) fn tail_edits(&self, locations: &Locations, revision: u64) -> Vec<Edit> {
        self.tail
            .iter()
            .map(|(key, id)| Edit {
                key: key.clone(),
                record: id
                    .as_deref()
                    .map(|id| locations.get(id).expect("live head location")),
                id: id.clone(),
                revision,
            })
            .collect()
    }
    pub fn get(&self, key: &str) -> Option<&str> {
        if let Some(head) = self.tail.get(key) {
            return head.as_deref();
        }
        let hash = Bloom::hash(key);
        for table in self.tables.iter().rev() {
            if !table.bloom.contains(hash) {
                continue;
            }
            if let Some(row) = table.versions(key).last() {
                return (row.segment != 0).then(|| table.text(row.id));
            }
        }
        None
    }
    pub fn insert(&mut self, key: String, id: String) {
        self.tail.insert(key, Some(id));
    }
    pub fn remove(&mut self, key: &str) {
        if self.tables.is_empty() {
            self.tail.remove(key);
        } else {
            self.tail.insert(key.to_owned(), None);
        }
    }
    pub(super) fn replace_prefix(&mut self, count: usize, merged: Arc<Table>) {
        super::checkpoint::replace_prefix(&mut self.tables, count, merged);
    }
    pub(super) fn seal(&mut self, table: Arc<Table>) {
        self.tables.push_back(table);
        self.tail.clear();
    }
}
#[cfg(test)]
impl FromIterator<(String, String)> for Heads {
    fn from_iter<I: IntoIterator<Item = (String, String)>>(iter: I) -> Self {
        let mut heads = Self::default();
        for (k, v) in iter {
            heads.insert(k, v);
        }
        heads
    }
}
