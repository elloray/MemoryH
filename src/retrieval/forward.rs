//! Segment-local document directory. String and term slices borrow immutable mappings.
use super::Document;
use crate::storage::checkpoint::{Bloom, Mapped, Mapping, Span, Writer};
use crate::{Error, Result};
use std::sync::Arc;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Row {
    number: u64,
    vector: u64,
    context_signature: u64,
    id: [u32; 2],
    key: [u32; 2],
    terms: [u32; 2],
    length: u32,
    user: u32,
}
#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Directory {
    strings: Span,
    rows: Span,
    terms: Span,
    pub anchors: Vec<(u32, Vec<String>)>,
}
pub(crate) struct Table {
    bloom: Bloom,
    strings: Mapped<u8>,
    rows: Mapped<Row>,
    terms: Mapped<u64>,
}
#[derive(Clone, Copy)]
pub(super) struct View<'a> {
    pub key: &'a str,
    pub number: u64,
    pub vector: Option<u64>,
    pub context_signature: u64,
    pub terms: &'a [u64],
    pub len: usize,
    pub user: bool,
}
impl<'a> From<&'a Document> for View<'a> {
    fn from(d: &'a Document) -> Self {
        Self {
            key: &d.key,
            number: d.number,
            vector: d.vector,
            context_signature: d.context_signature,
            terms: &d.terms,
            len: d.len,
            user: d.user,
        }
    }
}
fn range(pair: [u32; 2]) -> std::ops::Range<usize> {
    pair[0] as usize..pair[1] as usize
}
fn append<T: Copy>(v: &mut Vec<T>, data: &[T]) -> Result<[u32; 2]> {
    let a = u32::try_from(v.len()).map_err(|_| Error::BatchTooLarge)?;
    v.extend_from_slice(data);
    Ok([a, u32::try_from(v.len()).map_err(|_| Error::BatchTooLarge)?])
}
impl Directory {
    pub fn write<'a>(
        docs: impl Iterator<Item = (&'a str, View<'a>, &'a [String])>,
        w: &mut Writer,
    ) -> Result<Self> {
        let (mut strings, mut rows, mut terms, mut anchors) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, (id, d, names)) in docs.enumerate() {
            if !names.is_empty() && super::context::turn(d.key).is_some() {
                anchors.push((i as u32, names.to_vec()));
            }
            rows.push(Row {
                id: append(&mut strings, id.as_bytes())?,
                key: append(&mut strings, d.key.as_bytes())?,
                terms: append(&mut terms, d.terms)?,
                length: d.len as u32,
                user: u32::from(d.user),
                number: d.number,
                vector: d.vector.unwrap_or(0),
                context_signature: d.context_signature,
            });
        }
        Ok(Self {
            strings: w.array(&strings)?,
            rows: w.array(&rows)?,
            terms: w.array(&terms)?,
            anchors,
        })
    }
    pub fn map(&self, m: &Mapping) -> Result<Arc<Table>> {
        let rows: Mapped<Row> = m.array(self.rows)?;
        let mut table = Table {
            bloom: Bloom::new(rows.as_slice().len()),
            rows,
            strings: m.array(self.strings)?,
            terms: m.array(self.terms)?,
        };
        table.strings.verify()?;
        table.rows.verify()?;
        table.terms.verify()?;
        let err = || Error::Corrupt("invalid forward index".into());
        let strings = std::str::from_utf8(table.strings.as_slice()).map_err(|_| err())?;
        if table.rows.as_slice().iter().any(|r| {
            strings.get(range(r.id)).is_none()
                || strings.get(range(r.key)).is_none()
                || table.terms.as_slice().get(range(r.terms)).is_none()
        }) {
            return Err(err());
        }
        for r in table.rows.as_slice() {
            table.bloom.insert(&strings[range(r.id)]);
        }
        Ok(Arc::new(table))
    }
}
impl Table {
    fn text(&self, pair: [u32; 2]) -> &str {
        // Every referenced slice was checked before publication.
        unsafe { std::str::from_utf8_unchecked(&self.strings.as_slice()[range(pair)]) }
    }
    fn view(&self, r: &Row) -> View<'_> {
        View {
            key: self.text(r.key),
            number: r.number,
            vector: (r.vector != 0).then_some(r.vector),
            context_signature: r.context_signature,
            terms: &self.terms.as_slice()[range(r.terms)],
            len: r.length as usize,
            user: r.user != 0,
        }
    }
    pub(super) fn get(&self, id: &str, hash: u64) -> Option<View<'_>> {
        if !self.bloom.contains(hash) {
            return None;
        }
        let rows = self.rows.as_slice();
        let i = rows.binary_search_by(|r| self.text(r.id).cmp(id)).ok()?;
        Some(self.view(&rows[i]))
    }
    pub(super) fn iter(&self) -> impl Iterator<Item = (&str, View<'_>)> {
        self.rows
            .as_slice()
            .iter()
            .map(|r| (self.text(r.id), self.view(r)))
    }
}
