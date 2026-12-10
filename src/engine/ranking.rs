use std::collections::{BTreeSet, HashMap};

use super::{QueryContext, VariantRecall, distilled, splitter};
use crate::Record;

// One verified match can exhaust a single inventory filter. Only use this
// shortcut on a scored original when the admitted scores also extend below zero.
pub(super) fn scored_inventory_hit(
    admitted: &[usize],
    direct: &[f32],
    records: &[Record],
    side: &distilled::Snapshot,
    context: &QueryContext,
    filters: &[splitter::atoms::Filter],
) -> bool {
    admitted
        .iter()
        .any(|&i| direct[i] < 0. && !records[i].memory.key.starts_with("__derived__/"))
        && admitted
            .iter()
            .copied()
            .filter(|&i| direct[i] > 0.)
            .any(|i| {
                side.atoms
                    .get(&records[i].memory.id)
                    .ok()
                    .flatten()
                    .is_some_and(|rows| {
                        rows.iter().any(|a| {
                            a.fact(
                                &records[i],
                                context,
                                filters,
                                splitter::atoms::TopicSupport::Tags,
                            )
                            .is_some()
                        })
                    })
            })
}

pub(super) fn enough_positive_originals(
    direct: &[f32],
    scopes: &[Vec<usize>],
    aspect_scores: &[f32],
    ids: &[String],
    summaries: &HashMap<String, Record>,
    k: usize,
) -> bool {
    let original_hit = |i: usize, score: f32| score > 0. && !summaries.contains_key(&ids[i]);
    let mut hits: std::collections::HashSet<_> = direct
        .iter()
        .enumerate()
        .filter_map(|(i, &score)| original_hit(i, score).then_some(i))
        .collect();
    let mut remaining = aspect_scores;
    for scope in scopes {
        let (scores, rest) = remaining.split_at(scope.len());
        remaining = rest;
        let mut covered = false;
        for (&i, &score) in scope.iter().zip(scores) {
            if original_hit(i, score) {
                hits.insert(i);
                covered = true;
            }
        }
        if !covered {
            return false;
        }
    }
    hits.len() >= k.min(4)
}

/// Admit complete provenance groups so a rewrite competes against scored
/// originals. Reserve at least a third of the batch for the original recall lanes.
pub(super) fn prioritize_expansion(
    order: &mut Vec<usize>,
    ids: &[String],
    priority: &[String],
    groups: &HashMap<String, Vec<String>>,
    budget: usize,
) {
    if priority.is_empty() {
        return;
    }
    let capacity = budget - budget.div_ceil(3);
    let mut selected = BTreeSet::<usize>::new();
    let mut promoted = Vec::new();
    for id in priority {
        let group = std::iter::once(id).chain(groups.get(id).into_iter().flatten());
        let additions: Vec<_> = group
            .filter_map(|id| ids.binary_search(id).ok())
            .filter(|i| !selected.contains(i))
            .collect();
        if promoted.len() + additions.len() <= capacity {
            selected.extend(&additions);
            promoted.extend(additions);
        }
    }
    let remaining = order.iter().copied().filter(|i| !selected.contains(i));
    promoted.extend(remaining.clone().filter(|&i| !groups.contains_key(&ids[i])));
    promoted.extend(remaining.filter(|&i| groups.contains_key(&ids[i])));
    *order = promoted;
}

// Ambiguous quantity questions need the larger scoring wave even if the
// planner returned a single lookup. This guard only disables a fast path.
pub(super) fn aggregate_question(question: &str) -> bool {
    let q = crate::retrieval::normalized_text(question);
    let words = q
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>();
    words
        .windows(2)
        .any(|w| matches!(w, ["how", "many" | "much" | "often"] | ["number", "of"]))
        || words
            .iter()
            .any(|w| matches!(*w, "count" | "total" | "sum" | "combined" | "altogether"))
        || [
            "多少", "几次", "几件", "几个", "几种", "总共", "一共", "合计", "累计",
        ]
        .iter()
        .any(|s| q.contains(s))
}

/// A strong literal match or an isolated positive can settle a single fact.
pub(super) fn lookup_settled<'a>(
    originals: impl Iterator<Item = (f32, &'a str)>,
    question: &str,
    keywords: &[String],
    k: usize,
    confidence: f32,
) -> bool {
    let (mut scored, mut positive) = (0, 0);
    let (mut best, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    let mut winner = "";
    for (score, body) in originals.filter(|(s, _)| s.is_finite()) {
        scored += 1;
        positive += usize::from(score > 0.);
        if score > best {
            second = best;
            best = score;
            winner = body;
        } else {
            second = second.max(score);
        }
    }
    if scored < k || best < confidence.max(2.) || keywords.is_empty() {
        return false;
    }
    let margin = best - second;
    // Require a wider margin when the planner and original use different words.
    if positive == 1 && second.is_finite() && margin >= 4. {
        return matched_lookup_terms(question, keywords, winner) >= keywords.len().div_ceil(2);
    }
    best >= 4.5
        && (positive >= k.min(4) || margin >= 2.)
        && lookup_covered(question, keywords, winner)
}

pub(super) fn lookup_covered(question: &str, keywords: &[String], body: &str) -> bool {
    !keywords.is_empty() && matched_lookup_terms(question, keywords, body) == keywords.len()
}

fn matched_lookup_terms(question: &str, keywords: &[String], body: &str) -> usize {
    let body = body.to_lowercase();
    let covered = |key: &str| {
        let key = key.trim().to_lowercase();
        !key.is_empty()
            && body.match_indices(&key).any(|(i, _)| {
                !key.is_ascii()
                    || (!body[..i].ends_with(|c: char| c.is_ascii_alphanumeric())
                        && !body[i + key.len()..].starts_with(|c: char| c.is_ascii_alphanumeric()))
            })
    };
    if question
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.bytes().any(|b| b.is_ascii_digit()))
        .all(covered)
    {
        keywords.iter().filter(|key| covered(key)).count()
    } else {
        0
    }
}

pub(super) fn effective_scores(direct: &[f32], aspects: &[Vec<f32>]) -> Vec<f32> {
    direct
        .iter()
        .enumerate()
        .map(|(i, &s)| aspects.iter().map(|a| a[i]).fold(s, f32::max))
        .collect()
}

pub(super) fn add_aspect_pairs<'a>(
    pairs: &mut Vec<(&'a str, usize)>,
    scopes: &[Vec<usize>],
    queries: &'a [String],
) {
    for (scope, query) in scopes.iter().zip(queries) {
        pairs.extend(scope.iter().map(|&i| (query.as_str(), i)));
    }
}

/// Reciprocal-rank fusion uses ranks because BM25 and cosine have different scales.
pub(super) fn fusion_scores(ids: &[String], lanes: &[VariantRecall]) -> Vec<f64> {
    let indices: HashMap<_, _> = ids.iter().enumerate().map(|(i, id)| (id, i)).collect();
    let mut scores = vec![0.0f64; ids.len()];
    for (i, lane) in lanes.iter().enumerate() {
        let weight = if i == 0 {
            1.0
        } else {
            0.5 / (lanes.len() - 1) as f64
        };
        for hits in [&lane.vector, &lane.keyword] {
            for (rank, hit) in hits.iter().enumerate() {
                if let Some(&i) = indices.get(&hit.id) {
                    scores[i] += weight / (61 + rank) as f64;
                }
            }
        }
    }
    scores
}

pub(super) fn fusion_order(ids: &[String], lanes: &[VariantRecall]) -> Vec<usize> {
    let scores = fusion_scores(ids, lanes);
    let mut order: Vec<_> = (0..ids.len()).collect();
    order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order
}

pub(super) fn gated_order(ids: &[String], lanes: &[VariantRecall], gate: bool) -> Vec<usize> {
    let mut fused = fusion_order(ids, lanes);
    if !gate || lanes.is_empty() {
        return fused;
    }
    let mut best = vec![f64::NEG_INFINITY; ids.len()];
    for hit in lanes.iter().flat_map(|lane| &lane.vector) {
        if let Ok(i) = ids.binary_search(&hit.id) {
            best[i] = best[i].max(hit.score);
        }
    }
    let mut semantic: Vec<_> = (0..ids.len()).filter(|&i| best[i].is_finite()).collect();
    semantic.sort_unstable_by(|&a, &b| best[b].total_cmp(&best[a]).then(a.cmp(&b)));
    let mut score = vec![0.; ids.len()];
    for (rank, &i) in semantic.iter().enumerate() {
        score[i] = 0.35 / (8 + rank) as f64;
    }
    for (rank, &i) in fused.iter().enumerate() {
        score[i] += 1. / (8 + rank) as f64;
    }
    for lane in lanes {
        for hit in lane
            .keyword
            .iter()
            .take(2)
            .chain(lane.vector.iter().take(2))
        {
            if let Ok(i) = ids.binary_search(&hit.id) {
                score[i] += 0.1;
            }
        }
    }
    fused.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
    fused
}

/// Alternate semantic and lexical ranks, deduplicating before charging the limit.
/// Small pools retain exhaustive aspect scoring, including hits from the other views.
pub(super) fn aspect_candidates(
    ids: &[String],
    lane: &VariantRecall,
    whole_head: &BTreeSet<&str>,
    limit: usize,
) -> Vec<usize> {
    if ids.len() <= limit {
        return (0..ids.len()).collect();
    }
    let mut selected = BTreeSet::new();
    let mut deferred = Vec::new();
    for rank in 0..lane.vector.len().max(lane.keyword.len()) {
        for hit in [lane.vector.get(rank), lane.keyword.get(rank)]
            .into_iter()
            .flatten()
        {
            let i = ids.binary_search(&hit.id).expect("recall lane ID in union");
            if selected.len() >= limit.div_ceil(2) && whole_head.contains(hit.id.as_str()) {
                deferred.push(i);
            } else {
                selected.insert(i);
            }
            if selected.len() == limit {
                return selected.into_iter().collect();
            }
        }
    }
    for i in deferred {
        selected.insert(i);
        if selected.len() == limit {
            break;
        }
    }
    selected.into_iter().collect()
}
