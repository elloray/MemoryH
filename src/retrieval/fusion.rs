use std::collections::{HashMap, HashSet};

use super::Ranking;

pub(super) fn ranked<'a>(
    scores: impl IntoIterator<Item = (&'a str, f64)>,
    limit: usize,
) -> Vec<String> {
    top_scores(scores.into_iter().collect(), limit)
        .into_iter()
        .map(|(id, _)| id.to_owned())
        .collect()
}

pub(super) fn top_scores(mut scores: Vec<(&str, f64)>, limit: usize) -> Vec<(&str, f64)> {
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

pub(super) fn fuse(lexical: &[String], vector: &[String], limit: usize) -> Vec<String> {
    let mut scores = HashMap::new();
    for ranking in [lexical, vector] {
        for (index, id) in ranking.iter().take(limit).enumerate() {
            *scores.entry(id.as_str()).or_insert(0.0) += 1.0 / (61 + index) as f64;
        }
    }
    ranked(scores, usize::MAX)
}

pub(super) fn merge_variants(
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

pub(super) fn merge(parts: &[(&[String], &[String])], reserve: bool, limit: usize) -> Vec<String> {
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
