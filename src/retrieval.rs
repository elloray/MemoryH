mod block_max;
pub(crate) mod context;
#[cfg(test)]
mod context_tests;
mod numbers;
mod rows;
#[cfg(feature = "qwen")]
pub(crate) mod scann;
pub(crate) mod sealed;
#[cfg(all(test, feature = "qwen"))]
use scann::ScannVectors;
#[cfg(feature = "qwen")]
use scann::{ScannBase, ScannLibrary};
use std::collections::{BTreeMap, HashMap, HashSet};

use jieba_rs::Jieba;
#[cfg(feature = "qwen")]
use rayon::prelude::*;
use std::sync::{Arc, LazyLock};
use unicode_normalization::UnicodeNormalization;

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
    #[cfg(feature = "qwen")]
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

#[cfg(feature = "qwen")]
#[derive(Clone, Debug)]
pub struct RecallHit {
    pub id: String,
    pub score: f64,
}

/// Each channel is in descending score order, with rank one at index zero.
#[cfg(feature = "qwen")]
#[derive(Debug)]
pub struct VariantRecall {
    pub vector: Vec<RecallHit>,
    pub keyword: Vec<RecallHit>,
}

#[cfg(feature = "qwen")]
pub(crate) struct RecallPool {
    pub ids: Vec<String>,
    pub lanes: Vec<VariantRecall>,
    pub vector_time: std::time::Duration,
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
    key: String,
    terms: Vec<u64>,
    len: usize,
    vector: Option<u64>,
}

pub(crate) struct PreparedText {
    terms: Vec<(String, u32)>,
    pub(crate) anchors: Vec<String>,
    len: usize,
}
impl PreparedText {
    pub(crate) fn batch(mutations: &[crate::Mutation]) -> Vec<Option<Self>> {
        let prepare = |mutation: &crate::Mutation| match mutation {
            crate::Mutation::Put(m) | crate::Mutation::Replace { memory: m, .. } => {
                Some(Self::new(&m.key, &m.body))
            }
            crate::Mutation::Retract { .. } => None,
        };
        #[cfg(feature = "qwen")]
        if mutations.len() > 1 {
            use rayon::prelude::*;
            return mutations.par_iter().map(prepare).collect();
        }
        mutations.iter().map(prepare).collect()
    }

    pub(crate) fn new(key: &str, body: &str) -> Self {
        let normalized = normalized_text(body);
        let mut terms = BTreeMap::new();
        let mut len = 0;
        for term in tokenize(&normalized) {
            *terms.entry(term).or_insert(0u32) += 1;
            len += 1;
        }
        Self {
            terms: terms
                .into_iter()
                .map(|(term, count)| (term.to_owned(), count))
                .collect(),
            anchors: if context::turn(key).is_some() {
                context::entities(body)
            } else {
                Vec::new()
            },
            len,
        }
    }
}

impl RetrievalIndex {
    #[cfg(test)]
    pub(crate) fn insert(&mut self, id: &str, key: &str, body: &str, embedding: Option<Vec<f32>>) {
        self.insert_prepared(id, key, body, embedding, None, PreparedText::new(key, body))
    }

    pub(crate) fn verify_vector_tail(&self) -> Result<()> {
        self.vectors.verify_tail()
    }

    pub(crate) fn insert_prepared(
        &mut self,
        id: &str,
        key: &str,
        body: &str,
        embedding: Option<Vec<f32>>,
        original: Option<(Arc<memmap2::Mmap>, usize)>,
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
        #[cfg(feature = "qwen")]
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
        let vector = embedding.map(|values| {
            self.dimension = Some(values.len());
            self.vector_generation += 1;
            self.vector_ids.insert(self.vector_generation, number);
            self.vectors
                .insert(self.vector_generation, &values, original);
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
            #[cfg(feature = "qwen")]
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

    #[cfg(feature = "qwen")]
    pub(crate) fn contains_id(&self, id: &str) -> bool {
        self.documents.contains_key(id)
    }

    #[cfg(feature = "qwen")]
    pub(crate) fn key_of(&self, id: &str) -> &str {
        &self.documents[id].key
    }

    #[cfg(feature = "qwen")]
    pub(crate) fn embedding_of(&self, id: &str) -> Option<std::borrow::Cow<'_, [f32]>> {
        self.vector(self.documents.get(id)?)
    }

    /// Use one immutable generation for both channels and every query variant.
    #[cfg(feature = "qwen")]
    pub(crate) fn candidates(
        &self,
        queries: &[Query<'_>],
        lib: &ScannLibrary,
        base: &ScannBase,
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
                let hits = base.search_batch(self, &vectors, lib.options)?;
                Ok::<_, Error>((hits, now.elapsed()))
            },
        );
        let (semantic, vector_time) = semantic?;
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

pub(crate) fn normalized_text(text: &str) -> std::borrow::Cow<'_, str> {
    if text.is_ascii() && !text.bytes().any(|b| b.is_ascii_uppercase()) {
        return text.into();
    }
    text.nfkc()
        .map(|c| c.to_ascii_lowercase())
        .collect::<String>()
        .into()
}

static SEGMENTER: LazyLock<Jieba> = LazyLock::new(Jieba::new);

/// Borrow words from the one normalized buffer; ASCII serial numbers stay intact.
pub(crate) fn tokenize(normalized: &str) -> Vec<&str> {
    let mut terms = Vec::new();
    for word in normalized
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
    {
        let mut start = 0;
        let mut ascii = word.as_bytes()[0].is_ascii();
        for (i, c) in word.char_indices() {
            if ascii != c.is_ascii() {
                let run = &word[start..i];
                if ascii {
                    terms.push(run);
                } else {
                    terms.extend(SEGMENTER.cut(run, true));
                }
                start = i;
                ascii = c.is_ascii();
            }
        }
        let run = &word[start..];
        if ascii {
            terms.push(run);
        } else {
            terms.extend(SEGMENTER.cut(run, true));
        }
    }
    terms
}

/// Produce the whole question and, when present, distinct substantive clauses.
pub fn query_variants(question: &str) -> Vec<&str> {
    let mut clauses = Vec::new();
    let mut start = 0;
    for (index, c) in question.char_indices() {
        if index < start {
            continue;
        }
        let delimiter = if "？?；;。！!".contains(c) {
            c.len_utf8()
        } else {
            ["另外", "以及", "并且", "还有"]
                .into_iter()
                .find(|word| question[index..].starts_with(word))
                .map_or(0, str::len)
        };
        if delimiter > 0 {
            clauses.push(&question[start..index]);
            start = index + delimiter;
        }
    }
    clauses.push(&question[start..]);
    clauses = clauses
        .into_iter()
        .map(|text| text.trim_matches([' ', '，', ',', '、']))
        .filter(|text| text.chars().take(4).count() == 4)
        .collect();
    let mut variants = vec![question];
    if clauses.len() > 1 {
        let mut seen = HashSet::new();
        variants.extend(clauses.into_iter().filter(|clause| seen.insert(*clause)));
    }
    variants
}

pub(crate) fn normalize(values: impl Iterator<Item = f32>) -> Option<Vec<f32>> {
    let vector: Vec<_> = values.collect();
    let norm = vector
        .iter()
        .map(|&v| f64::from(v).powi(2))
        .sum::<f64>()
        .sqrt();
    (norm > 0.0 && norm.is_finite()).then(|| {
        vector
            .into_iter()
            .map(|v| (f64::from(v) / norm) as f32)
            .collect()
    })
}

pub(crate) fn dot(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        // The feature check above precedes every call into the AVX2 kernel.
        return unsafe { dot_avx2(left, right) };
    }
    #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return unsafe { dot_neon(left, right) };
    }
    let mut sums = [0.; 8];
    let mut a = left.chunks_exact(8);
    let mut b = right.chunks_exact(8);
    for (a, b) in a.by_ref().zip(b.by_ref()) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum::<f32>()
        + a.remainder()
            .iter()
            .zip(b.remainder())
            .map(|(a, b)| a * b)
            .sum::<f32>()
}

#[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut sums = [_mm256_setzero_ps(); 4];
    let mut a = left.chunks_exact(32);
    let mut b = right.chunks_exact(32);
    for (x, y) in a.by_ref().zip(b.by_ref()) {
        for (i, sum) in sums.iter_mut().enumerate() {
            // Each input chunk contains four complete unaligned eight-float lanes.
            let (u, v) = unsafe {
                (
                    _mm256_loadu_ps(x.as_ptr().add(i * 8)),
                    _mm256_loadu_ps(y.as_ptr().add(i * 8)),
                )
            };
            *sum = _mm256_add_ps(*sum, _mm256_mul_ps(u, v));
        }
    }
    let mut lanes = [0.; 8];
    unsafe {
        _mm256_storeu_ps(
            lanes.as_mut_ptr(),
            _mm256_add_ps(
                _mm256_add_ps(sums[0], sums[1]),
                _mm256_add_ps(sums[2], sums[3]),
            ),
        )
    };
    lanes.iter().sum::<f32>()
        + a.remainder()
            .iter()
            .zip(b.remainder())
            .map(|(x, y)| x * y)
            .sum::<f32>()
}
#[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot_neon(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let mut sums = [vdupq_n_f32(0.); 4];
    let mut a = left.chunks_exact(16);
    let mut b = right.chunks_exact(16);
    for (x, y) in a.by_ref().zip(b.by_ref()) {
        for (i, sum) in sums.iter_mut().enumerate() {
            let (u, v) = unsafe {
                (
                    vld1q_f32(x.as_ptr().add(i * 4)),
                    vld1q_f32(y.as_ptr().add(i * 4)),
                )
            };
            *sum = vaddq_f32(*sum, vmulq_f32(u, v));
        }
    }
    vaddvq_f32(vaddq_f32(
        vaddq_f32(sums[0], sums[1]),
        vaddq_f32(sums[2], sums[3]),
    )) + a
        .remainder()
        .iter()
        .zip(b.remainder())
        .map(|(x, y)| x * y)
        .sum::<f32>()
}

fn ranked<'a>(scores: impl IntoIterator<Item = (&'a str, f64)>, limit: usize) -> Vec<String> {
    top_scores(scores.into_iter().collect(), limit)
        .into_iter()
        .map(|(id, _)| id.to_owned())
        .collect()
}

fn top_scores(mut scores: Vec<(&str, f64)>, limit: usize) -> Vec<(&str, f64)> {
    let order = |(a_id, a): &(&str, f64), (b_id, b): &(&str, f64)| {
        b.total_cmp(a).then_with(|| a_id.cmp(b_id))
    };
    if scores.len() > limit {
        scores.select_nth_unstable_by(limit, order);
        scores.truncate(limit);
    }
    scores.sort_unstable_by(order);
    scores
}

fn fuse(lexical: &[String], vector: &[String], limit: usize) -> Vec<String> {
    let mut scores = HashMap::new();
    for ranking in [lexical, vector] {
        for (index, id) in ranking.iter().take(limit).enumerate() {
            *scores.entry(id.as_str()).or_insert(0.0) += 1.0 / (61 + index) as f64;
        }
    }
    ranked(scores, usize::MAX)
}

fn merge_variants(
    whole: &[String],
    parts: &[Ranking],
    select: impl Fn(&Ranking) -> (&[String], &[String]),
    limit: usize,
) -> (Vec<String>, Vec<String>) {
    if parts.is_empty() {
        return (whole.to_vec(), whole.to_vec());
    }
    let parts: Vec<_> = parts.iter().map(select).collect();
    (merge(&parts, false, limit), merge(&parts, true, limit))
}

fn merge(parts: &[(&[String], &[String])], reserve: bool, limit: usize) -> Vec<String> {
    let mut seen = HashSet::new();
    let first = parts.iter().filter_map(|(_, vectors)| vectors.first());
    let mut result: Vec<_> = if reserve {
        first
            .filter(|id| seen.insert(*id))
            .take(limit)
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    let mut queues: Vec<_> = parts.iter().map(|(ranking, _)| ranking.iter()).collect();
    while result.len() < limit {
        let before = result.len();
        for queue in &mut queues {
            if let Some(id) = queue.find(|id| seen.insert(*id)) {
                result.push(id.clone());
            }
            if result.len() == limit {
                break;
            }
        }
        if before == result.len() {
            break;
        }
    }
    result
}

struct Tree {
    branches: Vec<Branch>,
}

struct Branch {
    centroid: Vec<f32>,
    leaves: Vec<Leaf>,
}

struct Leaf {
    label: String,
    centroid: Vec<f32>,
    ids: Vec<String>,
}

impl Tree {
    fn build(index: &RetrievalIndex, layout: &TreeLayout) -> Self {
        let documents = &index.documents;
        let vectors: BTreeMap<_, _> = index.vector_entries().collect();
        let groups: Vec<_> = match layout {
            TreeLayout::Semantic => {
                let ids = vectors.keys().copied().collect();
                partition(ids, &vectors)
                    .into_iter()
                    .enumerate()
                    .map(|(branch, ids)| {
                        partition(ids, &vectors)
                            .into_iter()
                            .enumerate()
                            .map(|(leaf, ids)| (format!("{branch}{leaf}"), ids))
                            .collect()
                    })
                    .collect()
            }
            TreeLayout::Prefixes(branches) => branches
                .iter()
                .map(|branch| {
                    branch
                        .iter()
                        .map(|leaf| {
                            let ids = vectors
                                .keys()
                                .copied()
                                .filter(|id| {
                                    documents[*id].key.split('.').next()
                                        == Some(leaf.key_prefix.as_str())
                                })
                                .collect();
                            (leaf.label.clone(), ids)
                        })
                        .collect()
                })
                .collect(),
        };
        let branches = groups
            .into_iter()
            .filter_map(|leaves: Vec<(_, Vec<_>)>| {
                let ids: Vec<_> = leaves
                    .iter()
                    .flat_map(|(_, ids)| ids.iter().copied())
                    .collect();
                let branch_centroid = centroid(&ids, &vectors)?;
                let leaves = leaves
                    .into_iter()
                    .filter_map(|(label, ids)| {
                        let centroid = centroid(&ids, &vectors)?;
                        Some(Leaf {
                            label,
                            centroid,
                            ids: ids.into_iter().map(str::to_owned).collect(),
                        })
                    })
                    .collect();
                Some(Branch {
                    centroid: branch_centroid,
                    leaves,
                })
            })
            .collect();
        Self { branches }
    }

    fn route<'a>(&'a self, query: &[f32], beam_width: usize) -> Vec<&'a Leaf> {
        let mut frontier: Vec<_> = self
            .branches
            .iter()
            .map(|node| (node, f64::from(dot(query, &node.centroid))))
            .collect();
        frontier.sort_by(|(_, a), (_, b)| b.total_cmp(a));
        frontier.truncate(beam_width);
        let mut candidates: Vec<_> = frontier
            .into_iter()
            .flat_map(|(branch, score)| {
                branch
                    .leaves
                    .iter()
                    .map(move |leaf| (leaf, score + f64::from(dot(query, &leaf.centroid))))
            })
            .collect();
        candidates.sort_by(|(_, a), (_, b)| b.total_cmp(a));
        candidates
            .into_iter()
            .take(beam_width)
            .map(|(leaf, _)| leaf)
            .collect()
    }
}

fn summed(ids: &[&str], vectors: &BTreeMap<&str, std::borrow::Cow<'_, [f32]>>) -> Option<Vec<f32>> {
    let mut sum = vectors[*ids.first()?].to_vec();
    for id in &ids[1..] {
        for (total, value) in sum.iter_mut().zip(vectors[id].iter()) {
            *total += value;
        }
    }
    Some(sum)
}

fn centroid(
    ids: &[&str],
    vectors: &BTreeMap<&str, std::borrow::Cow<'_, [f32]>>,
) -> Option<Vec<f32>> {
    let sum = summed(ids, vectors)?;
    // Opposing vectors can cancel. A zero centroid keeps the branch routable.
    Some(normalize(sum.iter().copied()).unwrap_or(sum))
}

fn partition<'a>(
    mut ids: Vec<&'a str>,
    vectors: &BTreeMap<&str, std::borrow::Cow<'_, [f32]>>,
) -> [Vec<&'a str>; 2] {
    if ids.len() < 2 {
        return [ids, Vec::new()];
    }
    let mut center = summed(&ids, vectors).expect("nonempty partition");
    for value in &mut center {
        *value /= ids.len() as f32;
    }
    let farthest = |axis: &[f32]| {
        ids.iter()
            .copied()
            .min_by(|left, right| {
                dot(&vectors[left], axis)
                    .total_cmp(&dot(&vectors[right], axis))
                    .then_with(|| left.cmp(right))
            })
            .expect("nonempty partition")
    };
    let first = &vectors[farthest(&center)][..];
    let second = &vectors[farthest(first)][..];
    let axis: Vec<_> = second.iter().zip(first).map(|(b, a)| b - a).collect();
    ids.sort_unstable_by(|left, right| {
        dot(&vectors[left], &axis)
            .total_cmp(&dot(&vectors[right], &axis))
            .then_with(|| left.cmp(right))
    });
    let right = ids.split_off(ids.len() / 2);
    [ids, right]
}

#[cfg(test)]
mod lexical_tests {
    use super::*;
    #[cfg(feature = "qwen")]
    #[test]
    fn personal_keyword_hits_follow_live_speaker_turns_across_corrections() {
        let mut index = RetrievalIndex::default();
        index.insert("u", "turn:0", "user: I joined a studio.", None);
        index.insert("a", "turn:1", "assistant: The studio sounds good.", None);
        let old = index.clone();
        index.remove("u");
        index.insert(
            "updated",
            "turn:0",
            "assistant: The studio is closed.",
            None,
        );
        let personal = |index: &RetrievalIndex| {
            index
                .lexical_scores_matching("studio", 1, |n| index.user_turns.contains(&n))
                .unwrap()
                .into_iter()
                .map(|(id, _)| id.to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(personal(&old), ["u"]);
        assert!(personal(&index).is_empty());
        assert_eq!(index.lexical("studio", 2).unwrap().len(), 2);
    }

    #[test]
    fn equal_bm25_scores_at_cutoff_keep_lexical_id_order() {
        let mut index = RetrievalIndex::default();
        for id in ["z", "y", "x", "b", "a", "c"] {
            index.insert(id, id, "same", None);
        }
        assert_eq!(index.lexical("same", 3).unwrap(), ["a", "b", "c"]);
        index.remove("b");
        assert_eq!(index.lexical("same", 3).unwrap(), ["a", "c", "x"]);
    }
}

#[cfg(all(test, feature = "qwen"))]
mod candidate_tests {
    use super::*;

    #[test]
    #[ignore = "hot exact-search comparison with the native ScaNN library"]
    fn dense_blocks_match_native_exact_search_at_three_sizes() {
        let lib = ScannLibrary::load(&ScannLibrary::default_path(), Default::default()).unwrap();
        let mut seed = 42_u64;
        let mut vector = || {
            normalize((0..1024).map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 32) as i32) as f32 / i32::MAX as f32
            }))
            .unwrap()
        };
        let queries: Vec<_> = (0..16).map(|_| vector()).collect();
        let mut index = RetrievalIndex::default();
        for n in 1..=19_999 {
            let id = format!("v{n}");
            index.insert(&id, &id, "", Some(vector()));
            if ![419, 5000, 19_999].contains(&n) {
                continue;
            }
            let native = ScannVectors::build(
                &lib,
                index
                    .vector_entries()
                    .map(|(id, v)| (index.documents[id].number, v)),
                1024,
            )
            .unwrap()
            .unwrap();
            let mut block_times = Vec::new();
            let mut native_times = Vec::new();
            for i in 0..80 {
                let query = &queries[i % queries.len()];
                let time = std::time::Instant::now();
                let hits = index
                    .vectors
                    .scores_batch(&[query], 128, true, |g| index.vector_name(g))
                    .remove(0);
                let block = time.elapsed();
                let time = std::time::Instant::now();
                let ids = native.search(query, 128).unwrap();
                let native_elapsed = time.elapsed();
                for (id, score) in &ids {
                    let row = index.vector(&index.documents[&index.names[id]]).unwrap();
                    assert!((score - f64::from(dot(&row, query))).abs() < 1e-5);
                }
                // FP32 implementations may exchange numerically tied neighbors.
                let cutoff = hits.last().unwrap().score;
                let names: HashSet<_> = ids.iter().map(|(id, _)| &index.names[id]).collect();
                assert_eq!(hits.len(), 128);
                assert_eq!(names.len(), 128);
                assert!(
                    hits.iter()
                        .all(|h| names.contains(h.id.as_str()) || h.score - cutoff < 1e-6)
                );
                if i >= queries.len() {
                    block_times.push(block);
                    native_times.push(native_elapsed);
                }
            }
            block_times.sort();
            native_times.sort();
            eprintln!(
                "{n} rows, 64 hot calls: block P50 {:?} P95 {:?}, native P50 {:?} P95 {:?}",
                block_times[31], block_times[60], native_times[31], native_times[60]
            );
        }
    }

    #[test]
    #[ignore = "requires the native ScaNN shared library"]
    fn default_recall_partitions_at_twenty_thousand_active_vectors() {
        let lib = ScannLibrary::load(&ScannLibrary::default_path(), Default::default()).unwrap();
        let mut index = RetrievalIndex::default();
        for i in 0..19_999 {
            let angle = std::f32::consts::TAU * i as f32 / 20_000.0;
            let id = i.to_string();
            index.insert(&id, &id, "", Some(vec![angle.cos(), angle.sin()]));
        }
        // Request every row to observe the scope of the default probe, independently of Top K.
        let probed_count = |index: &RetrievalIndex| {
            ScannVectors::build(
                &lib,
                index
                    .vector_entries()
                    .map(|(id, v)| (index.documents[id].number, v)),
                2,
            )
            .unwrap()
            .unwrap()
            .search(&[1., 0.], 20_000)
            .unwrap()
            .len()
        };
        assert_eq!(probed_count(&index), 19_999);
        index.insert("last", "last", "", Some(vec![1., 0.]));
        assert!((1..20_000).contains(&probed_count(&index)));
    }

    #[test]
    #[ignore = "requires the native ScaNN shared library"]
    fn configurable_recall_exceeds_nine_and_exact_and_all_probes_match() {
        for (count, exact_threshold, probes, limit) in [(64, 64, None, 32), (65, 64, Some(100), 37)]
        {
            let lib = ScannLibrary::load(
                &ScannLibrary::default_path(),
                scann::RecallOptions {
                    vector_limit: limit,
                    keyword_limit: 1,
                    exact_threshold,
                    partitions_to_search: probes,
                },
            )
            .unwrap();
            let mut index = RetrievalIndex::default();
            for n in 0..count {
                let angle = n as f32 * 0.02;
                let id = format!("v{n:02}");
                index.insert(&id, &id, "", Some(vec![angle.cos(), angle.sin()]));
            }
            let query = Query {
                text: "",
                embedding: Some(&[1., 0.]),
            };
            let base = ScannBase::build(&lib, &index).unwrap();
            let ids = index.candidates(&[query], &lib, &base).unwrap().ids;
            assert_eq!(
                ids,
                (0..limit).map(|n| format!("v{n:02}")).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    #[ignore = "requires the native ScaNN shared library"]
    fn scann_rebuilds_after_corrections_without_changing_old_snapshots() {
        let lib = ScannLibrary::load(
            &ScannLibrary::default_path(),
            scann::RecallOptions {
                vector_limit: 1,
                keyword_limit: 1,
                exact_threshold: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let mut index = RetrievalIndex::default();
        for n in 0..28 {
            let angle = n as f32 * 0.2;
            let id = format!("id{n:02}");
            index.insert(&id, &id, "memory", Some(vec![angle.cos(), angle.sin()]));
        }
        let base = ScannBase::build(&lib, &index).unwrap();
        let nearest = |index: &RetrievalIndex| {
            index
                .candidates(
                    &[Query {
                        text: "",
                        embedding: Some(&[1., 0.]),
                    }],
                    &lib,
                    &base,
                )
                .unwrap()
                .ids
        };
        assert_eq!(nearest(&index), ["id00"]);
        let old = index.clone();
        index.remove("id00");
        index.insert("revised", "id00", "corrected", Some(vec![1., 0.]));
        assert_eq!(nearest(&index), ["revised"]);
        assert_eq!(nearest(&old), ["id00"]);
    }

    #[test]
    #[ignore = "requires the native ScaNN shared library"]
    fn union_retains_single_channel_hits_and_deduplicates_across_clauses() {
        let lib = ScannLibrary::load(
            &ScannLibrary::default_path(),
            scann::RecallOptions {
                vector_limit: 1,
                keyword_limit: 1,
                exact_threshold: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let mut index = RetrievalIndex::default();
        index.insert("lex", "k1", "预订编号 NJ042", Some(vec![0., 1.]));
        index.insert("vec", "k2", "其他内容", Some(vec![1., 0.]));
        let base = ScannBase::build(&lib, &index).unwrap();
        let query = || Query {
            text: "ＮＪ０４２",
            embedding: Some(&[1., 0.]),
        };
        let pool = index.candidates(&[query(), query()], &lib, &base).unwrap();
        assert_eq!(pool.ids, ["lex", "vec"]);
        assert_eq!(pool.lanes.len(), 2);
        for lane in pool.lanes {
            assert_eq!(lane.vector[0].id, "vec");
            assert_eq!(lane.vector[0].score, 1.);
            assert_eq!(lane.keyword[0].id, "lex");
            assert!(lane.keyword[0].score > 0.);
        }
        let old = index.clone();
        index.remove("vec");
        assert_eq!(
            index.candidates(&[query()], &lib, &base).unwrap().ids,
            ["lex"]
        );
        assert_eq!(
            old.candidates(&[query()], &lib, &base).unwrap().ids,
            ["lex", "vec"]
        );
    }
}
