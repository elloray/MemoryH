//! Upper bounds over aligned document-number ranges let sealed BM25 queries skip
//! whole posting slices. Strict cutoff comparisons preserve lexical tie breaking.
use super::{Posting, PostingList, RetrievalIndex};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

pub(super) struct Term<'a> {
    pub idf: f64,
    pub body: Option<&'a PostingList>,
    pub inherited: Option<&'a im::OrdMap<u64, usize>>,
}

const DOCS: u64 = 128;

pub(super) struct Bounds {
    page: u64,
    start: usize,
    end: usize,
    frequency: u32,
    min_length: u32,
}

pub(super) fn bounds(hits: &[Posting]) -> Vec<Bounds> {
    let mut result = Vec::new();
    let mut start = 0;
    for slice in hits.chunk_by(|a, b| a.doc / DOCS == b.doc / DOCS) {
        result.push(Bounds {
            page: slice[0].doc / DOCS,
            start,
            end: start + slice.len(),
            frequency: slice.iter().map(|p| p.frequency).max().unwrap(),
            min_length: slice.iter().map(|p| p.length).min().unwrap(),
        });
        start += slice.len();
    }
    result
}

fn bm25(idf: f64, tf: u32, length: u32, average: f64) -> f64 {
    let frequency = f64::from(tf);
    idf * (frequency * 2.2) / (frequency + 1.2 * (0.25 + 0.75 * f64::from(length) / average))
}

enum Contribution<'a> {
    Point(u64, f64),
    Slice(&'a [Posting], f64, bool),
}

#[derive(Default)]
struct Page<'a> {
    upper: f64,
    parts: Vec<Contribution<'a>>,
}

pub(super) fn search(
    index: &RetrievalIndex,
    terms: &[Term<'_>],
    limit: usize,
    avg: f64,
    include: impl Fn(u64) -> bool,
) -> HashMap<u64, f64> {
    let mut pages = BTreeMap::<u64, Page>::new();
    for term in terms {
        for (&id, &len) in term.inherited.into_iter().flatten() {
            let score = 0.25 * term.idf * 2.2 / (1.0 + 1.2 * (0.25 + 0.75 * len as f64 / avg));
            let page = pages.entry(id / DOCS).or_default();
            page.upper += score;
            page.parts.push(Contribution::Point(id, score));
        }
        let Some(body) = term.body else {
            continue;
        };
        for hit in &body.hits {
            let score = bm25(term.idf, hit.frequency, hit.length, avg);
            let page = pages.entry(hit.doc / DOCS).or_default();
            page.upper += score;
            page.parts.push(Contribution::Point(hit.doc, score));
        }
        let retired = body.live < body.hits.len() + body.frozen.as_ref().map_or(0, |r| r.total);
        for run in std::iter::successors(body.frozen.as_deref(), |r| r.previous.as_deref()) {
            let hits = run.hits.as_slice();
            for block in run.bounds.get_or_init(|| bounds(hits)) {
                let page = pages.entry(block.page).or_default();
                page.upper += bm25(term.idf, block.frequency, block.min_length, avg);
                page.parts.push(Contribution::Slice(
                    &hits[block.start..block.end],
                    term.idf,
                    retired,
                ));
            }
        }
    }
    let mut order: Vec<_> = pages.into_values().collect();
    order.sort_unstable_by(|a, b| b.upper.total_cmp(&a.upper));
    let mut best = BinaryHeap::<Reverse<u64>>::new();
    let mut winners = HashMap::new();
    let cutoff = |heap: &BinaryHeap<Reverse<u64>>| {
        heap.peek()
            .filter(|_| heap.len() == limit)
            .map_or(0., |v| f64::from_bits(v.0))
    };
    for page in order {
        if page.upper < cutoff(&best) {
            break;
        }
        let mut scores = HashMap::<u64, f64>::new();
        for part in page.parts {
            match part {
                Contribution::Point(id, score) => {
                    if include(id) {
                        *scores.entry(id).or_default() += score;
                    }
                }
                Contribution::Slice(hits, idf, retired) => {
                    for hit in hits {
                        if include(hit.doc) && (!retired || index.names.contains_key(&hit.doc)) {
                            *scores.entry(hit.doc).or_default() +=
                                bm25(idf, hit.frequency, hit.length, avg);
                        }
                    }
                }
            }
        }
        for (id, score) in scores {
            if score >= cutoff(&best) {
                best.push(Reverse(score.to_bits()));
                if best.len() > limit {
                    best.pop();
                }
                winners.insert(id, score);
            }
        }
    }
    winners
}

#[cfg(test)]
mod tests {
    use crate::{Memory, Mutation, Options, Store};
    #[test]
    fn sealed_bounds_match_exhaustive_scoring_after_retractions_and_ties() {
        let dir = tempfile::tempdir().unwrap();
        let options = Options {
            segment_bytes: 128,
            ..Default::default()
        };
        let mut store = Store::open(dir.path(), options).unwrap();
        let mut reference = crate::RetrievalIndex::default();
        let ops: Vec<_> = (0..3072)
            .map(|i| {
                let id = format!("d{i}");
                let body = format!(
                    "popular {} {}",
                    "red ".repeat(i % 4),
                    if i < 12 { "unique" } else { "common" }
                );
                reference.insert(&id, &id, &body, None);
                Mutation::Put(Memory {
                    meta: None,
                    key: id.clone(),
                    id,
                    body,
                    source: String::new(),
                })
            })
            .collect();
        store.apply(&ops).unwrap();
        for n in [0, 2, 11] {
            let id = format!("d{n}");
            reference.remove(&id);
            store
                .apply(&[Mutation::Retract {
                    key: id.clone(),
                    expected_id: id,
                }])
                .unwrap();
        }
        assert!(
            store
                .index
                .retrieval
                .postings
                .values()
                .any(|p| p.frozen.as_ref().is_some_and(|r| r.total >= 2048))
        );
        for q in [
            "popular unique red",
            "popular common",
            "red popular",
            "red red",
        ] {
            for k in [1, 8, 100] {
                assert_eq!(
                    store.index.retrieval.lexical_scores(q, k).unwrap(),
                    reference.lexical_scores(q, k).unwrap()
                );
            }
        }
    }
}
