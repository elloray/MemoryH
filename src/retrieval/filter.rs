//! Sparse 128-document bitmap pages. Index updates copy only the affected pages
//! when an older generation is pinned by a reader.
use serde::{Deserialize, Serialize};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
};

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
    pub(super) fn has(&self, n: u64) -> bool {
        self.pages
            .get(&(n / 128))
            .is_some_and(|bits| bits & (1u128 << (n % 128)) != 0)
    }

    fn page_counts(&self, mask: impl Fn(u64) -> u128) -> impl Iterator<Item = usize> {
        self.pages
            .iter()
            .map(move |(&page, &bits)| (bits & mask(page)).count_ones() as usize)
    }

    fn matching(&self, mask: impl Fn(u64) -> u128) -> impl Iterator<Item = u64> {
        self.pages.iter().flat_map(move |(&page, &bits)| {
            let mut left = bits & mask(page);
            std::iter::from_fn(move || {
                if left == 0 {
                    return None;
                }
                let doc = page * 128 + u64::from(left.trailing_zeros());
                left &= left - 1;
                Some(doc)
            })
        })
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

impl super::RetrievalIndex {
    /// Apply a query-local bitmap before *either* channel chooses its top K.
    /// The pinned index and concurrent queries never see the exclusions.
    #[cfg(feature = "engine")]
    pub(crate) fn for_query(&self, context: &crate::engine::QueryContext) -> Cow<'_, Self> {
        use std::ops::Bound::{Excluded, Unbounded};
        let mut view = Cow::Borrowed(self);
        if let Some(end) = context.cutoff_ms() {
            // A narrow tag/namespace intersection already bounds both
            // channels. Check its dates directly, including host overrides,
            // even when the cutoff is in the middle of a large timeline.
            if let Some(candidates) = self.facets.sparse_docs(&context.filter, self.count) {
                for doc in candidates {
                    let id = &self.names[&doc];
                    if !context.visible_time(id, self.times.by_doc.get(&doc).copied()) {
                        view.to_mut().hide(id);
                    }
                }
                return Self::visible_context(view, &context.filter);
            }
            // Walk from both ends only until the shorter range runs out.
            // Early cutoffs can start with all dated rows hidden, then
            // restore a short prefix. Undated rows stay visible either way.
            let times = &self.times.chronological;
            let past = ..=(end, u64::MAX);
            let future = (Excluded((end, u64::MAX)), Unbounded);
            let mut prefix = times.range(past);
            let early = self.facets.docs.hidden.count == 0
                && times.range(future).any(|_| prefix.next().is_none());
            if early {
                let masks = &mut view.to_mut().facets;
                masks.docs.hidden = self.times.dated.clone();
                masks.vectors.hidden = self.times.dated_vectors.clone();
                for (&(_, n), &row) in times.range(past) {
                    masks.set_hidden(n, row, false);
                }
            } else {
                for (&(_, n), &row) in times.range(future) {
                    view.to_mut().facets.hide(n, row);
                }
            }
            // Overrides can move a record in either direction, including undated rows.
            for id in context.session_dates.keys() {
                if let Some(doc) = self.document(id)
                    && !self.facets.docs.hidden.has(doc.number)
                {
                    let hidden =
                        !context.visible_time(id, self.times.by_doc.get(&doc.number).copied());
                    if hidden != view.facets.docs.hidden.has(doc.number) {
                        view.to_mut().facets.set_hidden(
                            doc.number,
                            doc.vector.unwrap_or(0),
                            hidden,
                        );
                    }
                }
            }
        }
        Self::visible_context(view, &context.filter)
    }

    /// A visible turn may otherwise inherit hidden names in BM25, a
    /// recomputation request, or the document sent to the hop reranker.
    pub(super) fn visible_context<'a>(
        mut view: Cow<'a, Self>,
        filter: &MemoryFilter,
    ) -> Cow<'a, Self> {
        let docs = &view.facets.docs;
        let producers = &view.context.producers;
        if producers.count == 0 || (filter.tags.is_empty() && docs.hidden.count == 0) {
            return view;
        }
        let turns = &view.context.turns;
        let visible = if filter.tags.is_empty() && filter.namespace.is_none() {
            turns
        } else {
            let Some(group) = docs.smallest_posting(filter) else {
                return view;
            };
            if group.pages.len() <= turns.pages.len() {
                group
            } else {
                turns
            }
        };
        // A small upper bound can be cheaper than counting the opposite
        // bitmap's pages. Otherwise count the actual intersections: two
        // common tags can share just a handful of turns.
        let excluded = filter.tags.iter().fold(docs.hidden.count, |n, tag| {
            n.saturating_add(view.count - docs.tags[tag].count)
        });
        let survivors = visible.count.min(view.count - docs.hidden.count);
        if excluded == 0 || survivors == 0 {
            return view;
        }
        let hidden = if filter.tags.is_empty() && docs.hidden.pages.len() < producers.pages.len() {
            &docs.hidden
        } else {
            producers
        };
        let visible_mask = |p| turns.page(p) & docs.mask(p, filter);
        let hidden_mask =
            |p| producers.page(p) & docs.namespace_mask(p, filter) & !docs.mask(p, filter);
        let from_visible = if survivors <= hidden.pages.len() {
            true
        } else if producers.count.min(excluded) <= visible.pages.len() {
            false
        } else {
            let count = visible.page_counts(visible_mask).sum::<usize>();
            if count == 0 {
                return view;
            }
            count <= hidden.page_counts(hidden_mask).sum::<usize>()
        };
        let mut sessions = view.context.sessions.clone();
        let affected = if from_visible {
            view.look_back_from_visible(filter, visible.matching(visible_mask), &mut sessions)
        } else {
            view.look_ahead_from_hidden(filter, hidden.matching(hidden_mask), &mut sessions)
        };
        if affected.is_empty() {
            return view;
        }
        view.to_mut().context.sessions = sessions;
        // A visible row can follow many hidden turns. Update its inherited
        // terms and SQ8 validity once, after all exclusions are in place.
        for doc in affected {
            let key = view
                .document_key(&view.names[&doc])
                .expect("live session turn");
            let names = view.context.sessions.context(key);
            view.to_mut().refresh_context(doc, &names);
        }
        view
    }

    fn look_back_from_visible(
        &self,
        filter: &MemoryFilter,
        visible: impl Iterator<Item = u64>,
        sessions: &mut super::context::SessionAnchors,
    ) -> BTreeSet<u64> {
        use super::context::{MAX_DISTANCE, turn};
        let mut affected = BTreeSet::new();
        for doc in visible {
            let key = self
                .document_key(&self.names[&doc])
                .expect("live session turn");
            let Some((session, n, _)) = turn(key) else {
                continue;
            };
            let start = n.saturating_sub(MAX_DISTANCE);
            for (seq, prev) in self.context.sessions.docs_in_window(session, start, n) {
                if seq < n
                    && self.context.producers.has(prev)
                    && !self.facets.contains(prev, filter)
                {
                    sessions.remove(session, seq, prev);
                    affected.insert(doc);
                }
            }
        }
        affected
    }

    fn look_ahead_from_hidden(
        &self,
        filter: &MemoryFilter,
        hidden: impl Iterator<Item = u64>,
        sessions: &mut super::context::SessionAnchors,
    ) -> BTreeSet<u64> {
        use super::context::{MAX_DISTANCE, turn};
        let mut affected = BTreeSet::new();
        for doc in hidden {
            let key = self
                .document_key(&self.names[&doc])
                .expect("live session turn");
            let Some((session, n, _)) = turn(key) else {
                continue;
            };
            let end = n.saturating_add(MAX_DISTANCE);
            let mut needed = false;
            for (seq, id) in self.context.sessions.docs_in_window(session, n, end) {
                if seq > n && self.facets.contains(id, filter) {
                    needed = true;
                    affected.insert(id);
                }
            }
            if needed {
                sessions.remove(session, n, doc);
            }
        }
        affected
    }

    #[cfg(feature = "engine")]
    pub(crate) fn record_time(&self, id: &str) -> Option<crate::metadata::RecordTime> {
        self.times.by_doc.get(&self.document(id)?.number).copied()
    }

    #[cfg(feature = "engine")]
    pub(crate) fn hide(&mut self, id: &str) {
        if let Some(doc) = self.document(id) {
            self.facets.hide(doc.number, doc.vector.unwrap_or(0));
        }
    }
}

#[derive(Clone, Default)]
struct Groups {
    spaces: im::HashMap<String, Bitmap>,
    tags: im::HashMap<String, Bitmap>,
    named: Bitmap,
    hidden: Bitmap,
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

    // Called with at least one positive predicate. A missing posting makes
    // the whole intersection empty, even when other tags are common.
    fn smallest_posting(&self, filter: &MemoryFilter) -> Option<&Bitmap> {
        let mut groups = filter
            .namespace
            .iter()
            .map(|n| self.spaces.get(n))
            .chain(filter.tags.iter().map(|t| self.tags.get(t)));
        let first = groups.next()??;
        groups.try_fold(first, |smallest, group| {
            let group = group?;
            Some(
                if (group.pages.len(), group.count) < (smallest.pages.len(), smallest.count) {
                    group
                } else {
                    smallest
                },
            )
        })
    }

    fn namespace_mask(&self, page: u64, filter: &MemoryFilter) -> u128 {
        match &filter.namespace {
            Some(ns) => self.spaces.get(ns).map_or(0, |bits| bits.page(page)),
            None => !self.named.page(page),
        }
    }

    fn mask(&self, page: u64, filter: &MemoryFilter) -> u128 {
        let mask = self.namespace_mask(page, filter);
        filter
            .tags
            .iter()
            .fold(mask & !self.hidden.page(page), |m, tag| {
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
    #[cfg(feature = "engine")]
    pub(super) fn hide(&mut self, n: u64, row: u64) {
        self.set_hidden(n, row, true);
    }
    #[cfg(feature = "engine")]
    fn set_hidden(&mut self, n: u64, row: u64, hidden: bool) {
        self.docs.hidden.set(n, hidden);
        if row != 0 {
            self.vectors.hidden.set(row - 1, hidden);
        }
    }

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
        filter.namespace.is_some()
            || !filter.tags.is_empty()
            || !self.docs.spaces.is_empty()
            || self.docs.hidden.count != 0
    }
    pub fn contains(&self, n: u64, filter: &MemoryFilter) -> bool {
        self.docs.mask(n / 128, filter) & (1u128 << (n % 128)) != 0
    }

    /// Reuse a sparse intersection for point lookups on very common terms.
    /// Stop counting as soon as the intersection would be too large.
    pub(super) fn sparse_docs(&self, filter: &MemoryFilter, total: usize) -> Option<Vec<u64>> {
        if filter.namespace.is_none() && filter.tags.is_empty() {
            return None;
        }
        let Some(group) = self.docs.smallest_posting(filter) else {
            return Some(Vec::new());
        };
        let limit = (total / 64).min(256);
        let mask = |page| self.docs.mask(page, filter);
        if group.count > limit {
            group
                .page_counts(mask)
                .try_fold(limit, usize::checked_sub)?;
        }
        Some(group.matching(mask).collect())
    }
    #[cfg(feature = "engine")]
    pub fn matching_vectors(&self, index: &super::RetrievalIndex, filter: &MemoryFilter) -> usize {
        if filter.tags.is_empty() {
            let count = match &filter.namespace {
                None => index.vector_ids.len() - self.vectors.named.count,
                Some(ns) => self.vectors.spaces.get(ns).map_or(0, |b| b.count),
            };
            let hidden = self
                .vectors
                .hidden
                .page_counts(|page| self.vectors.namespace_mask(page, filter))
                .sum::<usize>();
            return count - hidden;
        }
        // Every bit of a positive tag posting belongs to a live vector.
        self.vectors.smallest_posting(filter).map_or(0, |group| {
            group
                .page_counts(|page| self.vectors.mask(page, filter))
                .sum()
        })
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
        if filter.namespace.is_none() && filter.tags.is_empty() {
            return index.vectors.pages().filter_map(mask).collect();
        }
        let Some(group) = self.vectors.smallest_posting(filter) else {
            return BTreeMap::new();
        };
        group.pages.keys().copied().filter_map(mask).collect()
    }
}
