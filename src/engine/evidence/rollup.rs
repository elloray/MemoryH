use std::collections::{BTreeSet, HashMap, HashSet};

use crate::Record;

pub(in crate::engine) fn summary_document(r: &Record) -> String {
    let meta: crate::engine::DistilledMeta =
        serde_json::from_str(&r.memory.source).expect("validated summary");
    let mut text = String::new();
    if let Some(date) = meta.event_date {
        text.push_str(&format!("[Date: {date}] "));
    }
    if let Some((start, end)) = meta.valid_window {
        text.push_str(&format!("[Valid: {start} / {end}] "));
    }
    text.push_str(&r.memory.body);
    text
}

fn wins_rollup(
    card: &crate::engine::distilled::Rollup,
    parent: f32,
    indices: &HashMap<&String, usize>,
    scores: &[f32],
) -> bool {
    if parent < 0. {
        return false;
    }
    let mut sum = 0.;
    let mut count = 0;
    for &index in card.members.iter().filter_map(|id| indices.get(id)) {
        if scores[index].is_finite() {
            sum += scores[index];
            count += 1;
        }
    }
    count > 0 && parent > sum / count as f32
}

pub(in crate::engine) fn missing_rollup_originals(
    cards: &HashMap<String, crate::engine::distilled::Rollup>,
    ids: &[String],
    scores: &[f32],
) -> Vec<String> {
    let indices: HashMap<_, _> = ids.iter().enumerate().map(|(i, id)| (id, i)).collect();
    let mut needed = BTreeSet::new();
    for (id, card) in cards {
        if !wins_rollup(card, scores[indices[id]], &indices, scores) {
            continue;
        }
        for cluster in &card.clusters {
            if !cluster.iter().any(|id| indices.contains_key(id)) {
                needed.extend(cluster.first().cloned());
            }
        }
    }
    needed.into_iter().collect()
}

pub(in crate::engine) fn select_with_rollups(
    mut order: Vec<usize>,
    ids: &[String],
    groups: &HashMap<String, Vec<String>>,
    cards: &HashMap<String, crate::engine::distilled::Rollup>,
    relevance: &[f32],
    mode: crate::engine::EvidenceMode,
) -> Vec<usize> {
    if cards.is_empty() {
        return select_groups(order, ids, groups, relevance, mode);
    }
    let indices: HashMap<_, _> = ids.iter().enumerate().map(|(i, id)| (id, i)).collect();
    let mut winners = HashMap::new();
    let mut covered = HashSet::new();
    let mut anchors = HashSet::new();
    for (id, card) in cards {
        let parent = indices[id];
        if !wins_rollup(card, relevance[parent], &indices, relevance) {
            continue;
        }
        let mut representatives: Vec<_> = card
            .clusters
            .iter()
            .filter_map(|cluster| {
                cluster
                    .iter()
                    .filter_map(|id| indices.get(id).copied())
                    .max_by(|&a, &b| {
                        relevance[a]
                            .total_cmp(&relevance[b])
                            .then_with(|| b.cmp(&a))
                    })
            })
            .collect();
        representatives.sort_by(|&a, &b| {
            relevance[b]
                .total_cmp(&relevance[a])
                .then_with(|| a.cmp(&b))
        });
        if let Some(&best) = representatives.first() {
            anchors.insert(best);
        }
        covered.extend(
            card.sources
                .iter()
                .chain(&card.members)
                .filter_map(|id| indices.get(id))
                .copied(),
        );
        winners.insert(parent, representatives);
    }
    order.retain(|i| !cards.contains_key(&ids[*i]) || winners.contains_key(i));
    let order = select_groups(order, ids, groups, relevance, mode);
    let mut result = Vec::new();
    let mut tail = Vec::new();
    let mut seen = HashSet::new();
    for i in order {
        if let Some(representatives) = winners.get(&i) {
            if mode == crate::engine::EvidenceMode::Hybrid {
                result.push(i);
            } else {
                result.extend(representatives.iter().copied().filter(|c| seen.insert(*c)));
            }
        } else if covered.contains(&i)
            && !(mode == crate::engine::EvidenceMode::Hybrid && anchors.contains(&i))
        {
            tail.push(i);
        } else if seen.insert(i) {
            result.push(i);
        }
    }
    result.extend(tail.into_iter().filter(|i| seen.insert(*i)));
    result
}

pub(in crate::engine) fn select_groups(
    order: Vec<usize>,
    ids: &[String],
    groups: &HashMap<String, Vec<String>>,
    relevance: &[f32],
    mode: crate::engine::EvidenceMode,
) -> Vec<usize> {
    if groups.is_empty() {
        return order;
    }
    let indices: HashMap<_, _> = ids.iter().enumerate().map(|(i, id)| (id, i)).collect();
    let mut winners = HashMap::new();
    let mut raw_winners = HashMap::new();
    let mut anchors = HashSet::new();
    let mut deferred = HashSet::new();
    for (summary, children) in groups {
        let parent = indices[summary];
        let mut ranked: Vec<_> = children
            .iter()
            .filter_map(|id| indices.get(id).copied())
            .collect();
        ranked.sort_by(|&a, &b| relevance[b].total_cmp(&relevance[a]).then(a.cmp(&b)));
        let Some(&best) = ranked.first() else {
            continue;
        };
        let margin = relevance[parent] - relevance[best];
        if relevance[best] >= 2.0 && margin <= 1.5 {
            raw_winners.insert(parent, best);
            anchors.insert(best);
        } else if relevance[parent] >= 0. && margin > 1.5 {
            anchors.insert(best);
            deferred.extend(ranked.iter().skip(1).copied());
            winners.insert(parent, ranked);
        }
    }
    let mut result = Vec::new();
    let mut tail = Vec::new();
    let mut seen = HashSet::new();
    let mut represented = HashSet::new();
    for i in order {
        if let Some(ranked) = winners.get(&i) {
            if !represented.insert(ranked) {
                continue;
            }
            if mode == crate::engine::EvidenceMode::Hybrid {
                result.push(i);
            } else {
                for &child in ranked.iter().take(2) {
                    if seen.insert(child) {
                        result.push(child);
                    }
                }
            }
        } else if let Some(&child) = raw_winners.get(&i) {
            if (mode == crate::engine::EvidenceMode::OriginalsOnly || !deferred.contains(&child))
                && seen.insert(child)
            {
                result.push(child);
            }
        } else if !groups.contains_key(&ids[i]) {
            if deferred.contains(&i)
                && (mode == crate::engine::EvidenceMode::Hybrid || !anchors.contains(&i))
            {
                tail.push(i);
            } else if seen.insert(i) {
                result.push(i);
            }
        }
    }
    if mode == crate::engine::EvidenceMode::OriginalsOnly {
        result.extend(tail.into_iter().filter(|i| seen.insert(*i)));
    } else {
        // A reserved aspect or a hop pin may have put a child before its winning
        // parent. Lead that slot with the summary, preserving unrelated positions.
        let positions: HashMap<_, _> = result
            .iter()
            .copied()
            .enumerate()
            .map(|(p, i)| (i, p))
            .collect();
        result.sort_by_key(|i| {
            let pos = positions[i];
            let anchor = winners
                .get(i)
                .and_then(|children| positions.get(&children[0]));
            (anchor.map_or(pos, |&p| p.min(pos)), anchor.is_none())
        });
    }
    result
}
