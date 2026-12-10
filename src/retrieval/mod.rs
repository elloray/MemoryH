mod block_max;
pub(crate) mod context;
mod fusion;
mod numbers;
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

#[derive(Clone, Default)]
pub(crate) struct RetrievalIndex {
    pub(crate) context: context::ContextIndex,
    documents: im::OrdMap<Arc<str>, Arc<Document>>,
    vector_generation: u64,
    vectors: rows::VectorRows,
    // Only live vectors, ordered by insertion generation for bounded delta scans.
    vector_ids: numbers::VectorIds,
    #[cfg(feature = "engine")]
    user_turns: im::HashSet<u64>,
    lexicon: im::HashMap<Arc<str>, u64>,
    postings: im::HashMap<u64, PostingList>,
    names: numbers::DocNames,
    next_doc: u64,
    next_term: u64,
    total_terms: usize,
    pub(crate) dimension: Option<usize>,
    tree: Option<(TreeLayout, Arc<Tree>)>,
}

#[cfg(feature = "engine")]
#[derive(Clone, Debug)]
pub struct RecallHit {
    pub id: String,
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
            PreparedText::new(key, body),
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
            self.user_turns.insert(number);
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
        let context = (number, anchors.clone());
        term_ids.sort_unstable();
        self.documents.insert(
            id,
            Arc::new(Document {
                anchors,
                user,
                number,
                key: key.into(),
                terms: term_ids,
                len,
                vector,
            }),
        );
        self.set_context(key, Some(context));
        self.tree = None;
    }

    fn set_context(&mut self, key: &str, entry: Option<(u64, Vec<String>)>) {
        self.context.set(key, entry, |n, term| {
            let doc = &self.documents[&self.names[&n]];
            self.lexicon
                .get(term)
                .is_none_or(|id| doc.terms.binary_search(id).is_err())
                .then_some(doc.len)
        });
    }

    pub(crate) fn remove(&mut self, id: &str) {
        if let Some(document) = self.documents.remove(id) {
            self.set_context(&document.key, None);
            #[cfg(feature = "engine")]
            self.user_turns.remove(&document.number);
            if let Some(row) = document.vector {
                self.vector_ids.remove(&row);
                self.vectors.remove(row);
                self.vector_generation += 1;
            }
            self.total_terms -= document.len;
            self.names.remove(&document.number);
            for term in &document.terms {
                let list = self.postings.get_mut(term).expect("indexed document term");
                if let Ok(at) = list.hits.binary_search_by_key(&document.number, |p| p.doc) {
                    list.hits.remove(at);
                }
                list.live -= 1;
                if list.live == 0 {
                    let empty = self.postings.remove(term).unwrap();
                    self.lexicon.remove(&empty.term);
                }
            }
            self.tree = None;
        }
    }

    fn vector_name(&self, generation: u64) -> &str {
        &self.names[&self.vector_ids.get(&generation)]
    }
    fn vector(&self, doc: &Document) -> Option<std::borrow::Cow<'_, [f32]>> {
        doc.vector
            .map(|row| self.vectors.get(row, self.dimension.unwrap()))
    }

    fn vector_entries(&self) -> impl Iterator<Item = (&str, std::borrow::Cow<'_, [f32]>)> {
        self.documents
            .iter()
            .filter_map(|(id, doc)| Some((id.as_ref(), self.vector(doc)?)))
    }

    pub(crate) fn lexical(&self, text: &str, limit: usize) -> Result<Vec<String>> {
        Ok(self
            .lexical_scores(text, limit)?
            .into_iter()
            .map(|(id, _)| id.to_owned())
            .collect())
    }

    fn lexical_scores(&self, text: &str, limit: usize) -> Result<Vec<(&str, f64)>> {
        self.lexical_scores_matching(text, limit, |_| true)
    }

    fn lexical_scores_matching(
        &self,
        text: &str,
        limit: usize,
        include: impl Fn(u64) -> bool,
    ) -> Result<Vec<(&str, f64)>> {
        if self.total_terms == 0 || limit == 0 {
            return Ok(Vec::new());
        }
        let count = self.documents.len() as f64;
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
        let scores = if query_terms.iter().any(|t| {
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
                        let len = len as f64;
                        *scores.entry(number).or_insert(0.0) +=
                            0.25 * idf * 2.2 / (1.0 + 1.2 * (0.25 + 0.75 * len / average_len));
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
                    let frequency = f64::from(posting.frequency);
                    let len = f64::from(posting.length);
                    let score = idf * (frequency * 2.2)
                        / (frequency + 1.2 * (0.25 + 0.75 * len / average_len));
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
                by_number.extend(
                    self.documents
                        .values()
                        .filter(|doc| tied.contains(&doc.number))
                        .take(needed)
                        .map(|doc| (doc.number, cutoff)),
                );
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
        self.documents.contains_key(id)
    }

    #[cfg(feature = "engine")]
    pub(crate) fn key_of(&self, id: &str) -> &str {
        &self.documents[id].key
    }

    #[cfg(feature = "engine")]
    pub(crate) fn embedding_of(&self, id: &str) -> Option<std::borrow::Cow<'_, [f32]>> {
        self.vector(self.documents.get(id)?)
    }

    /// Use one immutable generation for both channels and every query variant.
    #[cfg(feature = "engine")]
    pub(crate) fn candidates(
        &self,
        queries: &[Query<'_>],
        lib: &ScannLibrary,
        base: &ScannBase,
    ) -> Result<RecallPool> {
        self.candidates_with_recompute(
            queries,
            lib,
            base,
            RecomputeOptions {
                max_recompute: 0,
                ..Default::default()
            },
            |_| Ok(HashMap::new()),
        )
    }

    /// Dual-channel recall with optional selective on-demand exact embedding
    /// recomputation for compact-SQ8 boundary and top-anchor candidates.
    #[cfg(feature = "engine")]
    pub(crate) fn candidates_with_recompute(
        &self,
        queries: &[Query<'_>],
        lib: &ScannLibrary,
        base: &ScannBase,
        recompute_opts: RecomputeOptions,
        mut recompute: impl FnMut(&[&str]) -> Result<HashMap<String, Arc<Vec<f32>>>> + Send,
    ) -> Result<RecallPool> {
        use std::collections::BTreeSet;
        use std::time::Instant;
        let vectors = queries
            .iter()
            .map(|q| {
                let vector = q
                    .embedding
                    .ok_or_else(|| Error::InvalidQuery("missing query embedding".into()))?;
                if self.dimension.is_some_and(|d| d != vector.len()) {
                    return Err(Error::InvalidQuery(
                        "query dimension does not match the store".into(),
                    ));
                }
                Ok(vector)
            })
            .collect::<Result<Vec<_>>>()?;
        let (keywords, semantic) = rayon::join(
            || {
                queries
                    .par_iter()
                    .map(|q| {
                        Ok(self
                            .lexical_scores(q.text, lib.options.keyword_limit)?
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
                let (hits, stats) = base.search_batch_with_recompute(
                    self,
                    &vectors,
                    lib.options,
                    recompute_opts,
                    &mut recompute,
                )?;
                Ok::<_, Error>((hits, stats, now.elapsed()))
            },
        );
        let (semantic, stats, vector_time) = semantic?;
        let mut ids = BTreeSet::new();
        let mut lanes = Vec::with_capacity(queries.len());
        for (vector, keyword) in semantic.into_iter().zip(keywords?) {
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

    pub(crate) fn search(
        &mut self,
        queries: &[Query<'_>],
        options: &SearchOptions,
    ) -> Result<SearchResult> {
        let Some(question) = queries.first() else {
            return Err(Error::InvalidQuery("missing question".into()));
        };
        if options.beam_width == 0 {
            return Err(Error::InvalidQuery("beam width must be positive".into()));
        }
        let embeddings: Vec<_> = queries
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
            .collect::<Result<_>>()?;
        let vectors: Vec<_> = embeddings.iter().flatten().collect();
        if !vectors.is_empty() {
            self.vectors.verify()?;
        }
        if !vectors.is_empty()
            && self
                .tree
                .as_ref()
                .is_none_or(|(layout, _)| *layout != options.tree)
        {
            self.tree = Some((
                options.tree.clone(),
                Arc::new(Tree::build(self, &options.tree)),
            ));
        }
        let whole = self.rank(question.text, &vectors, options)?;
        let parts: Vec<_> = queries[1..]
            .iter()
            .zip(&embeddings[1..])
            .map(|(query, embedding)| {
                self.rank(query.text, &embedding.iter().collect::<Vec<_>>(), options)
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

    fn rank(&self, text: &str, vectors: &[&Vec<f32>], options: &SearchOptions) -> Result<Ranking> {
        let limit = options.top_k.saturating_mul(3);
        let lexical = self.lexical(text, limit)?;
        let mut routes = Vec::new();
        let mut tree_ids = Vec::new();
        if let Some((_, tree)) = &self.tree {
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
        let flat_vector = self.rank_vectors(self.documents.keys().map(AsRef::as_ref), vectors);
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
            let candidate = self.vector(&self.documents[id])?;
            let score = vectors
                .iter()
                .map(|query| dot(query, &candidate))
                .max_by(f32::total_cmp)?;
            Some((id, f64::from(score)))
        });
        ranked(scores, usize::MAX)
    }
}
