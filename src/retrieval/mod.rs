mod block_max;
pub(crate) mod context;
mod filter;
pub(crate) mod forward;
mod fusion;
pub use filter::MemoryFilter;
mod numbers;
#[cfg(feature = "engine")]
mod refine;
mod rows;
#[cfg(feature = "engine")]
pub(crate) mod scann;
pub(crate) mod sealed;
#[cfg(test)]
mod tests;
mod text;
mod tree;

use fusion::{fuse, merge_variants, ranked, top_scores};
#[cfg(feature = "engine")]
pub use rows::RecomputeOptions;
pub(crate) use rows::WalVectorSource;
#[cfg(feature = "engine")]
use scann::{ScannBase, ScannLibrary};
use std::collections::{HashMap, HashSet};
pub use text::query_variants;
pub(crate) use text::{PreparedText, SEGMENTER, dot, normalize, normalized_text, tokenize};
use tree::Tree;

#[cfg(feature = "engine")]
use rayon::prelude::*;
use std::sync::Arc;

use crate::{Error, Result};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum TreeLayout {
    #[default]
    Semantic,
    /// Two levels below the root. Each leaf matches the first component of a logical key.
    Prefixes(Vec<Vec<PrefixLeaf>>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixLeaf {
    pub label: String,
    pub key_prefix: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchMethod {
    Keywords,
    Flat,
    Tree,
}

#[derive(Clone, Debug)]
pub struct SearchOptions {
    pub top_k: usize,
    pub beam_width: usize,
    pub tree: TreeLayout,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            top_k: 3,
            beam_width: 2,
            tree: TreeLayout::Semantic,
        }
    }
}

pub struct Query<'a> {
    pub text: &'a str,
    pub embedding: Option<&'a [f32]>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Ranking {
    pub lexical: Vec<String>,
    pub flat: Vec<String>,
    pub tree: Vec<String>,
    pub flat_vector: Vec<String>,
    pub tree_vector: Vec<String>,
    pub routes: Vec<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct SearchResult {
    pub whole: Ranking,
    pub parts: Vec<Ranking>,
    pub flat_split: Vec<String>,
    pub tree_split: Vec<String>,
    pub flat_vector_first: Vec<String>,
    pub tree_vector_first: Vec<String>,
}

/// Identifies a physical layout for in-process cursors and native vector bases.
/// Clones share a layout. Reopening or reloading the WAL creates a fresh one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LayoutId(u64);

impl Default for LayoutId {
    fn default() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

#[derive(Clone, Default)]
pub(crate) struct RetrievalIndex {
    pub(crate) layout: LayoutId,
    pub(crate) context: context::ContextIndex,
    documents: im::OrdMap<Arc<str>, Arc<Document>>,
    frozen_docs: im::Vector<Arc<forward::Table>>,
    count: usize,
    facets: filter::Facets,
    times: filter::Times,
    vector_generation: u64,
    vectors: rows::VectorRows,
    // Only live vectors, ordered by insertion generation for bounded delta scans.
    vector_ids: numbers::VectorIds,
    #[cfg(feature = "engine")]
    user_turns: filter::Bitmap,
    #[cfg(feature = "engine")]
    changed_context: im::HashSet<Arc<str>>,
    lexicon: im::HashMap<Arc<str>, u64>,
    postings: im::HashMap<u64, PostingList>,
    names: numbers::DocNames,
    logical_prefixes: im::HashMap<u64, Arc<str>>,
    next_doc: u64,
    next_term: u64,
    total_terms: usize,
    pub(crate) dimension: Option<usize>,
    tree: Arc<std::sync::RwLock<Option<(TreeLayout, MemoryFilter, Arc<Tree>)>>>,
}

#[derive(Clone, Debug)]
pub struct RecallHit {
    pub id: String,
    #[cfg_attr(not(any(test, feature = "engine")), allow(dead_code))]
    pub score: f64,
}

/// Each channel is in descending score order, with rank one at index zero.
#[cfg(feature = "engine")]
#[derive(Debug)]
pub struct VariantRecall {
    pub vector: Vec<RecallHit>,
    pub keyword: Vec<RecallHit>,
}

#[cfg(feature = "engine")]
pub(crate) struct RecallPool {
    pub ids: Vec<String>,
    pub lanes: Vec<VariantRecall>,
    pub vector_time: std::time::Duration,
    pub recomputed_vectors: usize,
    pub recompute_time: std::time::Duration,
}

#[derive(Clone)]
struct PostingList {
    frozen: Option<Arc<sealed::PostingRun>>,
    live: usize,
    term: Arc<str>,
    hits: im::Vector<Posting>,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Posting {
    doc: u64,
    frequency: u32,
    length: u32,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Document {
    context_signature: u64,
    anchors: Vec<String>,
    user: bool,
    number: u64,
    pub(super) key: String,
    terms: Vec<u64>,
    len: usize,
    vector: Option<u64>,
}

impl RetrievalIndex {
    #[cfg(test)]
    pub(crate) fn insert(&mut self, id: &str, key: &str, body: &str, embedding: Option<Vec<f32>>) {
        self.insert_prepared_compact(
            id,
            key,
            body,
            embedding,
            None,
            None,
            PreparedText::new(key, body, None),
        )
    }

    pub(crate) fn verify_vector_tail(&self) -> Result<()> {
        self.vectors.verify_tail()
    }

    pub(crate) fn insert_prepared_compact(
        &mut self,
        id: &str,
        key: &str,
        body: &str,
        embedding: Option<Vec<f32>>,
        compact_dim: Option<usize>,
        original: Option<WalVectorSource>,
        prepared: PreparedText,
    ) {
        let PreparedText {
            terms,
            anchors,
            len,
        } = prepared;
        let number = self.next_doc;
        self.next_doc += 1;

        let user = body
            .split_once(':')
            .is_some_and(|(role, _)| role.trim().eq_ignore_ascii_case("user"));
        #[cfg(feature = "engine")]
        if user {
            self.user_turns.set(number, true);
        }
        let id: Arc<str> = id.into();
        self.names.insert(number, id.clone());
        let mut term_ids = Vec::with_capacity(terms.len());
        for (term, frequency) in terms {
            let term_id = match self.lexicon.get(term.as_str()) {
                Some(&term_id) => term_id,
                None => {
                    let term: Arc<str> = term.into();
                    let term_id = self.next_term;
                    self.next_term += 1;
                    self.lexicon.insert(term.clone(), term_id);
                    self.postings.insert(
                        term_id,
                        PostingList {
                            term,
                            frozen: None,
                            live: 0,
                            hits: Default::default(),
                        },
                    );
                    term_id
                }
            };
            // A single log frame is limited to 64 MiB, bounding term counts and length.
            let list = self.postings.get_mut(&term_id).unwrap();
            list.live += 1;
            list.hits.push_back(Posting {
                doc: number,
                frequency,
                length: len as u32,
            });
            term_ids.push(term_id);
        }
        self.total_terms += len;
        let dim = embedding.as_ref().map(Vec::len).or(compact_dim);
        let vector = dim.map(|dim| {
            self.dimension = Some(dim);
            self.vector_generation += 1;
            self.vector_ids.insert(self.vector_generation, number);
            self.vectors.insert_with_source(
                self.vector_generation,
                dim,
                embedding.as_deref(),
                original,
            );
            self.vector_generation
        });
        let context = anchors.clone();
        term_ids.sort_unstable();
        self.count += 1;
        self.documents.insert(
            id,
            Arc::new(Document {
                context_signature: vector.map_or(0, |_| {
                    context::signature(&self.context.sessions.context(key))
                }),
                anchors,
                user,
                number,
                key: key.into(),
                terms: term_ids,
                len,
                vector,
            }),
        );
        self.set_context(key, number, Some(context));
        self.tree = Default::default();
    }

    pub(crate) fn document_key(&self, id: &str) -> Option<&str> {
        #[cfg(test)]
        tests::KEY_LOOKUPS.set(tests::KEY_LOOKUPS.get() + 1);
        self.document(id).map(|d| d.key)
    }
    pub(crate) fn set_facets(
        &mut self,
        id: &str,
        key: &str,
        source: &str,
        meta: Option<&crate::MemoryMeta>,
    ) {
        let doc = self.document(id).expect("inserted document");
        let (number, row) = (doc.number, doc.vector);
        if let Some(time) = crate::metadata::RecordTime::new(source, meta) {
            self.times.insert(number, row, time);
        }
        if self.document_key(id) != Some(key) {
            self.logical_prefixes
                .insert(number, key.split('.').next().unwrap_or(key).into());
        }
        let Some(meta) = meta else {
            return;
        };
        if let Some(role) = &meta.role {
            let user = role.eq_ignore_ascii_case("user") || role == "用户";
            Arc::make_mut(self.documents.get_mut(id).expect("active metadata")).user = user;
            #[cfg(feature = "engine")]
            if user {
                self.user_turns.set(number, true);
            } else {
                self.user_turns.set(number, false);
            }
        }
        self.facets.insert(
            number,
            row,
            MemoryFilter {
                namespace: meta.namespace.clone(),
                tags: meta.tags.clone(),
            },
        );
    }
    pub(crate) fn matches_filter(&self, id: &str, filter: &MemoryFilter) -> bool {
        self.document(id)
            .is_some_and(|d| self.facets.contains(d.number, filter))
    }
    fn document(&self, id: &str) -> Option<forward::View<'_>> {
        Self::find_document(&self.documents, &self.frozen_docs, &self.names, id)
    }
    fn find_document<'a>(
        active: &'a im::OrdMap<Arc<str>, Arc<Document>>,
        tables: &'a im::Vector<Arc<forward::Table>>,
        names: &numbers::DocNames,
        id: &str,
    ) -> Option<forward::View<'a>> {
        active.get(id).map(|d| d.as_ref().into()).or_else(|| {
            let hash = crate::storage::checkpoint::Bloom::hash(id);
            tables
                .iter()
                .rev()
                .find_map(|t| t.get(id, hash))
                .filter(|d| names.contains_key(&d.number))
        })
    }
    pub(crate) fn coordinate_head(&self, key: &str) -> Option<&str> {
        let (session, n, _) = context::turn(key)?;
        let (_, number) = self
            .context
            .sessions
            .docs_in_window(session, n, n)
            .next_back()?;
        self.names.get(number)
    }

    #[cfg(feature = "engine")]
    pub(crate) fn document_number(&self, id: &str) -> Option<u64> {
        self.document(id).map(|d| d.number)
    }

    #[cfg(feature = "engine")]
    pub(crate) fn session_window<'a>(
        &'a self,
        session: &str,
        start: u64,
        end: u64,
    ) -> impl Iterator<Item = (u64, &'a str)> {
        self.context
            .sessions
            .docs_in_window(session, start, end)
            .map(|(n, doc)| (n, self.names.get(doc).expect("live session document")))
    }

    fn set_context(&mut self, key: &str, doc: u64, entry: Option<Vec<String>>) {
        for (n, names) in self.context.set(key, doc, entry) {
            self.refresh_context(n, &names);
        }
    }

    fn refresh_context(&mut self, n: u64, names: &[String]) {
        let doc = Self::find_document(
            &self.documents,
            &self.frozen_docs,
            &self.names,
            &self.names[&n],
        )
        .expect("live context document");
        #[cfg(feature = "engine")]
        if let Some(row) = doc.vector
            && self.vectors.is_compact(row)
        {
            if doc.context_signature != context::signature(names) {
                self.changed_context
                    .insert(self.names.shared(n).unwrap().clone());
            } else {
                self.changed_context.remove(&self.names[&n]);
            }
        }
        self.context.refresh(n, names, doc.len, |term| {
            self.lexicon
                .get(term)
                .is_none_or(|id| doc.terms.binary_search(id).is_err())
        });
    }

    pub(crate) fn remove(&mut self, id: &str) {
        if let Some(document) = self.document(id) {
            let (key, number, vector, len, terms) = (
                document.key.to_owned(),
                document.number,
                document.vector,
                document.len,
                document.terms.to_vec(),
            );
            self.documents.remove(id);
            self.count -= 1;
            self.facets.remove(number, vector);
            self.times.remove(number);
            self.set_context(&key, number, None);
            #[cfg(feature = "engine")]
            self.user_turns.set(number, false);
            if let Some(row) = vector {
                self.vector_ids.remove(&row);
                #[cfg(feature = "engine")]
                self.changed_context.remove(id);
                self.vectors.remove(row);
                self.vector_generation += 1;
            }
            self.total_terms -= len;
            self.names.remove(&number);
            self.logical_prefixes.remove(&number);
            for term in &terms {
                let list = self.postings.get_mut(term).expect("indexed document term");
                if let Ok(at) = list.hits.binary_search_by_key(&number, |p| p.doc) {
                    list.hits.remove(at);
                }
                list.live -= 1;
                if list.live == 0 {
                    let empty = self.postings.remove(term).unwrap();
                    self.lexicon.remove(&empty.term);
                }
            }
            self.tree = Default::default();
        }
    }

    fn vector_name(&self, generation: u64) -> &str {
        &self.names[&self.vector_ids.get(&generation)]
    }
    fn vector(&self, doc: forward::View<'_>) -> Option<std::borrow::Cow<'_, [f32]>> {
        doc.vector
            .map(|row| self.vectors.get(row, self.dimension.unwrap()))
    }

    fn vector_entries<'a>(
        &'a self,
        filter: &'a MemoryFilter,
    ) -> impl Iterator<Item = (&'a str, std::borrow::Cow<'a, [f32]>)> {
        let restricted = self.facets.restricts(filter);
        self.vector_ids
            .range(..)
            .filter(move |g| !restricted || self.facets.contains(self.vector_ids.get(g), filter))
            .map(|g| {
                (
                    self.vector_name(g),
                    self.vectors.get(g, self.dimension.unwrap()),
                )
            })
    }

    pub(crate) fn lexical(&self, text: &str, limit: usize) -> Result<Vec<String>> {
        self.lexical_filtered(text, limit, &Default::default())
    }
    fn lexical_filtered(
        &self,
        text: &str,
        limit: usize,
        filter: &MemoryFilter,
    ) -> Result<Vec<String>> {
        let restricted = self.facets.restricts(filter);
        let selected = self.facets.sparse_docs(filter, self.count);
        Ok(self
            .lexical_scores_matching(text, limit, selected.as_deref(), |n| {
                !restricted || self.facets.contains(n, filter)
            })?
            .into_iter()
            .map(|(id, _)| id.to_owned())
            .collect())
    }

    #[cfg(test)]
    fn lexical_scores(&self, text: &str, limit: usize) -> Result<Vec<(&str, f64)>> {
        self.lexical_scores_matching(text, limit, None, |_| true)
    }

    fn lexical_scores_matching(
        &self,
        text: &str,
        limit: usize,
        selected: Option<&[u64]>,
        include: impl Fn(u64) -> bool,
    ) -> Result<Vec<(&str, f64)>> {
        if self.total_terms == 0 || limit == 0 || selected.is_some_and(<[u64]>::is_empty) {
            return Ok(Vec::new());
        }
        let count = self.count as f64;
        let average_len = self.total_terms as f64 / count;
        let mut terms = HashSet::new();
        let mut query_terms = Vec::new();
        let normalized = normalized_text(text);
        for term in tokenize(&normalized) {
            if !terms.insert(term) {
                continue;
            }
            let term_id = self.lexicon.get(term);
            let postings = term_id.map(|id| &self.postings[id]);
            if let Some(list) = postings {
                for run in std::iter::successors(list.frozen.as_deref(), |r| r.previous.as_deref())
                {
                    run.hits.verify()?;
                }
            }
            let inherited = self.context.postings.get(term);
            let matched =
                (postings.map_or(0, |p| p.live) + inherited.map_or(0, |p| p.len())) as f64;
            let idf = ((count - matched + 0.5) / (matched + 0.5)).ln();
            let idf = if idf > 0.0 { idf } else { 1e-6 };
            query_terms.push(block_max::Term {
                body: postings,
                inherited,
                idf,
            });
        }
        let scores = if let Some(docs) = selected.filter(|docs| {
            // A handful of binary searches beats scanning a large posting.
            // For short terms keep the ordinary sequential path.
            query_terms.iter().any(|t| {
                t.body.map_or(0, |p| p.live) + t.inherited.map_or(0, |p| p.len()) > docs.len() * 32
            })
        }) {
            block_max::score_selected(&query_terms, docs, average_len, include)
        } else if query_terms.iter().any(|t| {
            t.body
                .and_then(|p| p.frozen.as_ref())
                .is_some_and(|r| r.total >= 2048)
        }) {
            block_max::search(self, &query_terms, limit, average_len, include)
        } else {
            let mut scores = HashMap::new();
            for block_max::Term {
                body: postings,
                inherited,
                idf,
            } in query_terms
            {
                for (&number, &len) in inherited.into_iter().flatten() {
                    if include(number) {
                        *scores.entry(number).or_insert(0.0) +=
                            block_max::inherited_score(idf, len, average_len);
                    }
                }
                let Some(postings) = postings else { continue };
                let retired = postings.live
                    < postings.hits.len() + postings.frozen.as_ref().map_or(0, |run| run.total);
                let frozen = std::iter::successors(postings.frozen.as_deref(), |run| {
                    run.previous.as_deref()
                })
                .flat_map(|run| run.hits.as_slice())
                .filter(|hit| !retired || self.names.contains_key(&hit.doc));
                for posting in postings.hits.iter().chain(frozen) {
                    if !include(posting.doc) {
                        continue;
                    }
                    let score =
                        block_max::bm25(idf, posting.frequency, posting.length, average_len);
                    *scores.entry(posting.doc).or_insert(0.0) += score;
                }
            }
            scores
        };
        // Resolve names only for winners. Preserve the historical lexical ID
        // tiebreak even if a tie straddles the numeric selection boundary.
        let mut by_number: Vec<_> = scores.into_iter().collect();
        if by_number.len() > limit {
            by_number.select_nth_unstable_by(limit - 1, |a, b| b.1.total_cmp(&a.1));
            let cutoff = by_number[limit - 1].1;
            if by_number[limit..].iter().any(|&(_, score)| score == cutoff) {
                let tied: HashSet<_> = by_number
                    .iter()
                    .filter(|p| p.1 == cutoff)
                    .map(|p| p.0)
                    .collect();
                by_number.retain(|p| p.1 > cutoff);
                let needed = limit - by_number.len();
                let mut ties: Vec<_> = tied.into_iter().collect();
                ties.sort_unstable_by(|a, b| self.names[a].cmp(&self.names[b]));
                by_number.extend(ties.into_iter().take(needed).map(|n| (n, cutoff)));
            } else {
                by_number.truncate(limit);
            }
        }
        Ok(top_scores(
            by_number
                .into_iter()
                .map(|(n, s)| (&self.names[&n], s))
                .collect(),
            limit,
        ))
    }

    #[cfg(feature = "engine")]
    pub(crate) fn contains_id(&self, id: &str) -> bool {
        self.document(id).is_some()
    }

    #[cfg(feature = "engine")]
    pub(crate) fn key_of(&self, id: &str) -> &str {
        self.document(id).expect("live document").key
    }

    #[cfg(feature = "engine")]
    pub(crate) fn embedding_of(&self, id: &str) -> Option<std::borrow::Cow<'_, [f32]>> {
        self.vector(self.document(id)?)
    }

    /// Use one immutable generation for both channels and every query variant.
    #[cfg(all(feature = "engine", test))]
    pub(crate) fn candidates(
        &self,
        queries: &[Query<'_>],
        lib: &ScannLibrary,
        base: &ScannBase,
    ) -> Result<RecallPool> {
        self.candidates_filtered(queries, lib, base, &MemoryFilter::default())
    }

    #[cfg(feature = "engine")]
    pub(crate) fn candidates_filtered(
        &self,
        queries: &[Query<'_>],
        lib: &ScannLibrary,
        base: &ScannBase,
        filter: &MemoryFilter,
    ) -> Result<RecallPool> {
        self.candidates_with_recompute(
            queries,
            lib,
            base,
            filter,
            RecomputeOptions {
                max_recompute: 0,
                ..Default::default()
            },
            |_| Ok(HashMap::new()),
        )
    }

    /// Dual-channel recall with optional metadata filtering and selective on-demand
    /// exact embedding recomputation for compact-SQ8 boundary and top-anchor candidates.
    #[cfg(feature = "engine")]
    pub(crate) fn candidates_with_recompute(
        &self,
        queries: &[Query<'_>],
        lib: &ScannLibrary,
        base: &ScannBase,
        filter: &MemoryFilter,
        recompute_opts: RecomputeOptions,
        recompute: impl FnMut(&[&str]) -> Result<HashMap<String, Arc<Vec<f32>>>>,
    ) -> Result<RecallPool> {
        use std::collections::BTreeSet;
        use std::time::Instant;
        let vectors: Vec<_> = queries.iter().filter_map(|q| q.embedding).collect();
        if vectors
            .iter()
            .any(|v| self.dimension.is_some_and(|d| d != v.len()))
        {
            return Err(Error::InvalidQuery(
                "query dimension does not match the store".into(),
            ));
        }
        let restricted = self.facets.restricts(filter);
        let selected = self.facets.sparse_docs(filter, self.count);
        let plan = refine::Refinement {
            limit: lib.options.vector_limit,
            options: recompute_opts,
            changed: &self.changed_context,
        };
        let (keywords, semantic) = rayon::join(
            || {
                queries
                    .par_iter()
                    .map(|q| {
                        Ok(self
                            .lexical_scores_matching(
                                q.text,
                                lib.options.keyword_limit,
                                selected.as_deref(),
                                |n| !restricted || self.facets.contains(n, filter),
                            )?
                            .into_iter()
                            .map(|(id, score)| RecallHit {
                                id: id.to_owned(),
                                score,
                            })
                            .collect())
                    })
                    .collect::<Result<Vec<_>>>()
            },
            || {
                let now = Instant::now();
                let batch = self.vector_hits(&vectors, lib.options, base, filter, plan)?;
                Ok::<_, Error>((batch, now.elapsed()))
            },
        );
        let keywords = keywords?;
        let (batch, scan_time) = semantic?;
        let now = Instant::now();
        let (scored, stats) = plan.finish(batch, &vectors, &keywords, recompute)?;
        let vector_time = scan_time + now.elapsed();
        let mut scored = scored.into_iter();
        let semantic = queries.iter().map(|q| {
            q.embedding
                .map(|_| scored.next().expect("one lane per vector"))
                .unwrap_or_default()
        });
        let mut ids = BTreeSet::new();
        let mut lanes = Vec::with_capacity(queries.len());
        for (vector, keyword) in semantic.zip(keywords) {
            let lane = VariantRecall { vector, keyword };
            ids.extend(
                lane.vector
                    .iter()
                    .chain(&lane.keyword)
                    .map(|hit| hit.id.clone()),
            );
            lanes.push(lane);
        }
        Ok(RecallPool {
            ids: ids.into_iter().collect(),
            lanes,
            vector_time,
            recomputed_vectors: stats.recomputed,
            recompute_time: stats.elapsed,
        })
    }

    #[cfg(feature = "engine")]
    fn vector_hits(
        &self,
        queries: &[&[f32]],
        opts: scann::RecallOptions,
        base: &ScannBase,
        filter: &MemoryFilter,
        plan: refine::Refinement<'_>,
    ) -> Result<refine::ScoredBatch<'_>> {
        use refine::ScoredBatch;
        if queries.is_empty() {
            return Ok(ScoredBatch::default());
        }
        let restricted = self.facets.restricts(filter);
        let scan = |queries: &[&[f32]]| -> Result<_> {
            let pages = restricted.then(|| self.facets.vector_pages(self, filter));
            self.vectors.verify_selected(pages.as_ref())?;
            Ok(self
                .vectors
                .score_for_refinement(queries, true, pages.as_ref(), plan, |g| self.vector_name(g)))
        };
        if !base.partitioned_for(self, opts) {
            return scan(queries);
        }
        let opts = scann::RecallOptions {
            vector_limit: plan.scan_limit(),
            ..opts
        };
        if !restricted {
            return Ok(ScoredBatch {
                hits: base.search_batch(self, queries, opts)?,
                ..Default::default()
            });
        }
        let live = self.vector_ids.len();
        let matches = self.facets.matching_vectors(self, filter);
        if matches == 0 || matches < live.div_ceil(4) {
            return scan(queries);
        }
        let target = opts.vector_limit.min(matches);
        let oversampled = target.saturating_mul(live).div_ceil(matches).min(live);
        let mut hits = base.search_batch(
            self,
            queries,
            scann::RecallOptions {
                vector_limit: oversampled,
                ..opts
            },
        )?;
        let mut underfilled = Vec::new();
        for (i, lane) in hits.iter_mut().enumerate() {
            lane.retain(|h| self.matches_filter(&h.id, filter));
            lane.truncate(target);
            if lane.len() < target {
                underfilled.push(i);
            }
        }
        // Only queries whose probed partitions missed the tenant need a bitmap scan.
        let mut uncertain = Vec::new();
        if !underfilled.is_empty() {
            let missing: Vec<_> = underfilled.iter().map(|&i| queries[i]).collect();
            let rescanned = scan(&missing)?;
            uncertain = rescanned.uncertain;
            for (i, full) in underfilled.into_iter().zip(rescanned.hits) {
                hits[i] = full;
            }
        }
        Ok(ScoredBatch { hits, uncertain })
    }

    fn tree(&self, layout: &TreeLayout, filter: &MemoryFilter) -> Arc<Tree> {
        if let Some((_, _, tree)) = self
            .tree
            .read()
            .unwrap()
            .as_ref()
            .filter(|(l, f, _)| l == layout && f == filter)
        {
            return tree.clone();
        }
        let mut slot = self.tree.write().unwrap();
        if slot
            .as_ref()
            .is_none_or(|(l, f, _)| l != layout || f != filter)
        {
            *slot = Some((
                layout.clone(),
                filter.clone(),
                Arc::new(Tree::build(self, layout, filter)),
            ));
        }
        slot.as_ref().unwrap().2.clone()
    }

    fn query_vectors(&self, queries: &[Query<'_>]) -> Result<Vec<Option<Vec<f32>>>> {
        queries
            .iter()
            .map(|query| {
                query
                    .embedding
                    .map(|vector| {
                        if self.dimension.is_some_and(|size| size != vector.len()) {
                            return Err(Error::InvalidQuery(
                                "embedding dimension does not match the store".into(),
                            ));
                        }
                        normalize(vector.iter().copied()).ok_or_else(|| {
                            Error::InvalidQuery("embedding must be finite and nonzero".into())
                        })
                    })
                    .transpose()
            })
            .collect()
    }

    pub(crate) fn retrieve_ids(
        &self,
        queries: &[Query<'_>],
        options: &SearchOptions,
        method: SearchMethod,
        filter: &MemoryFilter,
    ) -> Result<Vec<String>> {
        let question = queries
            .first()
            .ok_or_else(|| Error::InvalidQuery("missing question".into()))?;
        let mut lexical = std::borrow::Cow::Borrowed(self);
        if !filter.tags.is_empty() && queries.iter().any(|q| !q.text.is_empty()) {
            lexical = Self::visible_context(lexical, filter);
        }
        if method == SearchMethod::Keywords {
            return lexical.lexical_filtered(question.text, options.top_k, filter);
        }
        if options.beam_width == 0 {
            return Err(Error::InvalidQuery("beam width must be positive".into()));
        }
        let vectors = self.query_vectors(queries)?;
        // Split retrieval reserves a vector winner per subquestion. The public search()
        // diagnostics additionally return the complete whole-question and tree rankings.
        let start = usize::from(queries.len() > 1);
        let limit = options.top_k.saturating_mul(3);
        let embeddings: Vec<_> = vectors[start..]
            .iter()
            .filter_map(Option::as_deref)
            .collect();
        let pages = (!embeddings.is_empty() && self.facets.restricts(filter))
            .then(|| self.facets.vector_pages(self, filter));
        if !embeddings.is_empty() {
            self.vectors.verify_selected(pages.as_ref())?;
        }
        let mut flat = if method == SearchMethod::Flat {
            self.vectors.scores_selected(
                &embeddings,
                limit,
                true,
                |g| self.vector_name(g),
                pages.as_ref(),
            )
        } else {
            Vec::new()
        }
        .into_iter();
        let tree = (method == SearchMethod::Tree && !embeddings.is_empty())
            .then(|| self.tree(&options.tree, filter));
        let mut parts = Vec::new();
        for (query, vector) in queries[start..].iter().zip(&vectors[start..]) {
            let hits = match (vector, tree.as_deref()) {
                (Some(v), Some(tree)) => {
                    let ids = tree
                        .route(v, options.beam_width)
                        .into_iter()
                        .flat_map(|leaf| leaf.ids.iter().map(String::as_str));
                    self.rank_vectors(ids, &[v])
                }
                (Some(_), None) => flat.next().unwrap().into_iter().map(|h| h.id).collect(),
                _ => Vec::new(),
            };
            parts.push((
                fuse(
                    &lexical.lexical_filtered(query.text, limit, filter)?,
                    &hits,
                    limit,
                ),
                hits,
            ));
        }
        if start == 0 {
            let mut ids = parts.pop().unwrap().0;
            ids.truncate(options.top_k);
            Ok(ids)
        } else {
            Ok(fusion::merge(
                &parts
                    .iter()
                    .map(|(f, v)| (f.as_slice(), v.as_slice()))
                    .collect::<Vec<_>>(),
                true,
                options.top_k,
            ))
        }
    }

    pub(crate) fn search(
        &self,
        queries: &[Query<'_>],
        options: &SearchOptions,
    ) -> Result<SearchResult> {
        let filter = &MemoryFilter::default();
        let Some(question) = queries.first() else {
            return Err(Error::InvalidQuery("missing question".into()));
        };
        if options.beam_width == 0 {
            return Err(Error::InvalidQuery("beam width must be positive".into()));
        }
        let embeddings = self.query_vectors(queries)?;
        let vectors: Vec<_> = embeddings.iter().flatten().collect();
        if !vectors.is_empty() {
            self.vectors.verify()?;
        }
        let tree = (!vectors.is_empty()).then(|| self.tree(&options.tree, filter));
        let whole = self.rank(question.text, &vectors, options, tree.as_deref())?;
        let parts: Vec<_> = queries[1..]
            .iter()
            .zip(&embeddings[1..])
            .map(|(query, embedding)| {
                self.rank(
                    query.text,
                    &embedding.iter().collect::<Vec<_>>(),
                    options,
                    tree.as_deref(),
                )
            })
            .collect::<Result<_>>()?;
        let (flat_split, flat_vector_first) = merge_variants(
            &whole.flat,
            &parts,
            |part| (&part.flat, &part.flat_vector),
            options.top_k,
        );
        let (tree_split, tree_vector_first) = merge_variants(
            &whole.tree,
            &parts,
            |part| (&part.tree, &part.tree_vector),
            options.top_k,
        );
        Ok(SearchResult {
            whole,
            parts,
            flat_split,
            tree_split,
            flat_vector_first,
            tree_vector_first,
        })
    }

    fn rank(
        &self,
        text: &str,
        vectors: &[&Vec<f32>],
        options: &SearchOptions,
        tree: Option<&Tree>,
    ) -> Result<Ranking> {
        let limit = options.top_k.saturating_mul(3);
        let lexical = self.lexical(text, limit)?;
        let mut routes = Vec::new();
        let mut tree_ids = Vec::new();
        if let Some(tree) = tree {
            let mut seen = HashSet::new();
            for vector in vectors {
                for leaf in tree.route(vector, options.beam_width) {
                    if seen.insert(&leaf.label) {
                        routes.push(leaf.label.clone());
                        tree_ids.extend(leaf.ids.iter().map(String::as_str));
                    }
                }
            }
        }
        let flat_vector = self.rank_vectors(
            self.vector_ids
                .range(..)
                .map(|g| self.vector_name(g))
                .filter(|id| {
                    !self.facets.restricts(&MemoryFilter::default())
                        || self.matches_filter(id, &MemoryFilter::default())
                }),
            vectors,
        );
        let tree_vector = self.rank_vectors(tree_ids.into_iter(), vectors);
        let flat = fuse(&lexical, &flat_vector, limit);
        let tree = fuse(&lexical, &tree_vector, limit);
        Ok(Ranking {
            lexical,
            flat,
            tree,
            flat_vector,
            tree_vector,
            routes,
        })
    }

    fn rank_vectors<'a>(
        &self,
        ids: impl Iterator<Item = &'a str>,
        vectors: &[&Vec<f32>],
    ) -> Vec<String> {
        if vectors.is_empty() {
            return Vec::new();
        }
        let scores = ids.filter_map(|id| {
            let candidate = self.vector(self.document(id)?)?;
            let score = vectors
                .iter()
                .map(|query| dot(query, &candidate))
                .max_by(f32::total_cmp)?;
            Some((id, f64::from(score)))
        });
        ranked(scores, usize::MAX)
    }
}
