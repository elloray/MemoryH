//! Sparse 128-document bitmap pages. Index updates copy only the affected pages
//! when an older generation is pinned by a reader.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryFilter {
    pub namespace: Option<String>,
    /// A record must carry every requested tag.
    pub tags: Vec<String>,
}
impl MemoryFilter {
    #[cfg(feature = "engine")]
    pub(crate) fn matches(&self, meta: Option<&crate::MemoryMeta>) -> bool {
        self.namespace.as_deref() == meta.and_then(|m| m.namespace.as_deref())
            && self
                .tags
                .iter()
                .all(|tag| meta.is_some_and(|m| m.tags.contains(tag)))
    }
}
#[derive(Clone, Default)]
pub(super) struct Bitmap {
    pages: im::OrdMap<u64, u128>,
    count: usize,
}
impl Bitmap {
    pub(super) fn set(&mut self, n: u64, add: bool) {
        let page = n / 128;
        let bit = 1u128 << (n % 128);
        if add {
            let mask = self.pages.entry(page).or_default();
            self.count += usize::from(*mask & bit == 0);
            *mask |= bit;
        } else if let Some(mask) = self.pages.get_mut(&page) {
            self.count -= usize::from(*mask & bit != 0);
            *mask &= !bit;
            if *mask == 0 {
                self.pages.remove(&page);
            }
        }
    }
    #[cfg(all(test, feature = "engine"))]
    pub(super) fn has(&self, n: u64) -> bool {
        self.pages
            .get(&(n / 128))
            .is_some_and(|bits| bits & (1u128 << (n % 128)) != 0)
    }
    fn page(&self, page: u64) -> u128 {
        self.pages.get(&page).copied().unwrap_or(0)
    }
}

/// Sparse for the common undated case. Row zero means there is no vector.
/// Only persisted timestamps are needed to rebuild the ordered range index.
#[derive(Clone, Default)]
pub(super) struct Times {
    pub by_doc: im::HashMap<u64, crate::metadata::RecordTime>,
    #[cfg(feature = "engine")]
    chronological: im::OrdMap<(i64, u64), u64>,
    #[cfg(feature = "engine")]
    dated: Bitmap,
    #[cfg(feature = "engine")]
    dated_vectors: Bitmap,
}

impl Times {
    pub fn insert(&mut self, n: u64, _row: Option<u64>, time: crate::metadata::RecordTime) {
        self.by_doc.insert(n, time);
        #[cfg(feature = "engine")]
        if let Some(ms) = time.instant() {
            self.chronological.insert((ms, n), _row.unwrap_or(0));
            self.dated.set(n, true);
            if let Some(row) = _row {
                self.dated_vectors.set(row - 1, true);
            }
        }
    }

    pub fn remove(&mut self, n: u64) {
        let _time = self.by_doc.remove(&n);
        #[cfg(feature = "engine")]
        if let Some(ms) = _time.and_then(|t| t.instant()) {
            self.dated.set(n, false);
            if let Some(row) = self.chronological.remove(&(ms, n)).filter(|&r| r != 0) {
                self.dated_vectors.set(row - 1, false);
            }
        }
    }
}

#[derive(Clone, Default)]
struct Groups {
    spaces: im::HashMap<String, Bitmap>,
    tags: im::HashMap<String, Bitmap>,
    named: Bitmap,
}
impl Groups {
    fn update(map: &mut im::HashMap<String, Bitmap>, key: &str, n: u64, add: bool) {
        if add {
            map.entry(key.to_owned()).or_default().set(n, true);
        } else if let Some(bits) = map.get_mut(key) {
            bits.set(n, false);
            if bits.pages.is_empty() {
                map.remove(key);
            }
        }
    }

    fn update_fields(&mut self, n: u64, fields: &MemoryFilter, add: bool) {
        if let Some(ns) = &fields.namespace {
            Self::update(&mut self.spaces, ns, n, add);
            self.named.set(n, add);
        }
        for tag in &fields.tags {
            Self::update(&mut self.tags, tag, n, add);
        }
    }

    fn mask(&self, page: u64, filter: &MemoryFilter) -> u128 {
        let mask = match &filter.namespace {
            Some(ns) => self.spaces.get(ns).map_or(0, |bits| bits.page(page)),
            None => !self.named.page(page),
        };
        filter.tags.iter().fold(mask, |m, tag| {
            m & self.tags.get(tag).map_or(0, |bits| bits.page(page))
        })
    }
}

#[derive(Clone, Default)]
pub(super) struct Facets {
    pub metadata: im::HashMap<u64, MemoryFilter>,
    docs: Groups,
    vectors: Groups,
}
impl Facets {
    pub fn insert(&mut self, n: u64, row: Option<u64>, fields: MemoryFilter) {
        if fields.namespace.is_none() && fields.tags.is_empty() {
            return;
        }
        self.docs.update_fields(n, &fields, true);
        if let Some(g) = row {
            self.vectors.update_fields(g - 1, &fields, true);
        }
        self.metadata.insert(n, fields);
    }
    pub fn remove(&mut self, n: u64, row: Option<u64>) {
        if let Some(fields) = self.metadata.remove(&n) {
            self.docs.update_fields(n, &fields, false);
            if let Some(g) = row {
                self.vectors.update_fields(g - 1, &fields, false);
            }
        }
    }
    pub fn restricts(&self, filter: &MemoryFilter) -> bool {
        filter.namespace.is_some() || !filter.tags.is_empty() || !self.docs.spaces.is_empty()
    }
    pub fn contains(&self, n: u64, filter: &MemoryFilter) -> bool {
        self.docs.mask(n / 128, filter) & (1u128 << (n % 128)) != 0
    }
    #[cfg(feature = "engine")]
    pub fn matching_vectors(&self, index: &super::RetrievalIndex, filter: &MemoryFilter) -> usize {
        if filter.tags.is_empty() {
            return match &filter.namespace {
                None => index.vector_ids.len() - self.vectors.named.count,
                Some(ns) => self.vectors.spaces.get(ns).map_or(0, |b| b.count),
            };
        }
        // Every bit of a positive tag posting belongs to a live vector.
        self.vector_pages(index, filter)
            .values()
            .map(|bits| bits.count_ones() as usize)
            .sum()
    }
    pub fn vector_pages(
        &self,
        index: &super::RetrievalIndex,
        filter: &MemoryFilter,
    ) -> BTreeMap<u64, u128> {
        let mask = |page: u64| {
            let bits = self.vectors.mask(page, filter);
            (bits != 0).then_some((page, bits))
        };
        // Start from the smallest requested posting bitmap. For a default-namespace
        // query with no tags, subtract the named rows from each existing vector block.
        let mut smallest = None;
        for group in filter
            .namespace
            .iter()
            .map(|n| self.vectors.spaces.get(n))
            .chain(filter.tags.iter().map(|t| self.vectors.tags.get(t)))
        {
            let Some(group) = group else {
                return BTreeMap::new();
            };
            if smallest.is_none_or(|b: &Bitmap| group.pages.len() < b.pages.len()) {
                smallest = Some(group);
            }
        }
        match smallest {
            Some(group) => group.pages.keys().copied().filter_map(mask).collect(),
            None => index.vectors.pages().filter_map(mask).collect(),
        }
    }
}
