use std::collections::{BTreeSet, HashMap, HashSet};

use super::*;
use crate::Record;

/// Defer repeated wording and dense runs within a bounded relevance window.
/// Positive and negative turns are diversified independently so a negative hit
/// never displaces a nonnegative turn, while the negative tail still avoids
/// letting one session or ±1 adjacent turns monopolize remaining Top-K slots.
pub(in crate::engine) fn diversify(
    order: &mut [usize],
    records: &[Record],
    relevance: &[f32],
    k: usize,
) {
    let keys: Vec<_> = records.iter().map(|r| r.memory.index_key()).collect();
    let sessions: Vec<_> = keys
        .iter()
        .map(|key| turn(key).map(|(prefix, _, _)| prefix))
        .collect();
    if sessions.iter().all(Option::is_none) {
        return;
    }
    // Stable on both sides, including ties and previously reserved aspects.
    // An unrelated session may not borrow a slot from a nonnegative turn.
    order.sort_by_key(|&i| relevance[i] < 0.);
    let positive = order.partition_point(|&i| relevance[i] >= 0.);
    let mut counts = HashMap::new();
    let mut seen = HashSet::new();
    let mut covered_neighbors = HashSet::new();
    let mut last = None;
    let mut run = 0;
    {
        let pos_order = &mut order[..positive];
        let depth = k.min(pos_order.len());
        let quota = depth.div_ceil(5).max(2);
        for pos in 0..depth {
            let end = pos_order.len().min(pos + depth.min(32));
            let best = (pos..end)
                .min_by_key(|&j| {
                    let m = &records[pos_order[j]].memory;
                    let Some(s) = sessions[pos_order[j]] else {
                        return (false, false);
                    };
                    (
                        seen.contains(&(s, m.body.as_str())),
                        counts.get(s).copied().unwrap_or(0) >= quota
                            || (last == Some(s) && run >= 2),
                    )
                })
                .unwrap();
            // Keep the relative order of every deferred candidate.
            pos_order[pos..=best].rotate_right(1);
            let chosen = pos_order[pos];
            let m = &records[chosen].memory;
            let session = sessions[chosen];
            if let Some(s) = session {
                *counts.entry(s).or_insert(0) += 1;
                seen.insert((s, m.body.as_str()));
                covered_neighbors.extend(offset_keys(&keys[chosen], &[-1, 1]));
            }
            run = if session == last { run + 1 } else { 1 };
            last = session;
        }
    }
    if positive < k && positive < order.len() {
        let tail = &mut order[positive..];
        let depth = (k - positive).min(tail.len());
        let tail_quota = 2usize;
        for pos in 0..depth {
            let end = tail.len().min(pos + depth.min(32));
            let best = (pos..end)
                .min_by_key(|&j| {
                    let idx = tail[j];
                    let m = &records[idx].memory;
                    let Some(s) = sessions[idx] else {
                        return (false, false, false);
                    };
                    (
                        seen.contains(&(s, m.body.as_str())),
                        covered_neighbors.contains(keys[idx].as_ref()),
                        counts.get(s).copied().unwrap_or(0) >= tail_quota
                            || (last == Some(s) && run >= 2),
                    )
                })
                .unwrap();
            tail[pos..=best].rotate_right(1);
            let chosen = tail[pos];
            let m = &records[chosen].memory;
            let session = sessions[chosen];
            if let Some(s) = session {
                *counts.entry(s).or_insert(0) += 1;
                seen.insert((s, m.body.as_str()));
                covered_neighbors.extend(offset_keys(&keys[chosen], &[-1, 1]));
            }
            run = if session == last { run + 1 } else { 1 };
            last = session;
        }
    }
}

/// Reserve the strongest evidence for each independently scored aspect. The whole-query
/// winner leads, then remaining slots follow the strongest whole or aspect score.
pub(in crate::engine) fn evidence_order(
    whole: &[f32],
    aspects: &[Vec<f32>],
    mut direct: Vec<usize>,
    fusion: &[f64],
) -> Vec<usize> {
    // An explicit rejection is weak evidence about relative rank. Give that
    // tail back to retrieval, with a bounded logit contribution. Unscored
    // originals keep their full fusion signal and no cross-encoder bonus.
    let max = fusion.iter().copied().fold(0.0, f64::max).max(f64::EPSILON);
    let calibrated = |i: usize, score: f32| {
        if score > -0.5 {
            return f64::from(score);
        }
        let weak = if score.is_finite() {
            1.0 / (1.0 - f64::from(score))
        } else {
            0.0
        };
        -2.0 + fusion[i] / max + 0.1 * weak
    };
    let sort = |order: &mut [usize], scores: &[f32]| {
        order.sort_by(|&a, &b| {
            calibrated(b, scores[b])
                .total_cmp(&calibrated(a, scores[a]))
                .then(a.cmp(&b))
        });
    };
    sort(&mut direct, whole);
    let Some(&first) = direct.first() else {
        return direct;
    };
    let mut seen = HashSet::new();
    let mut order = vec![first];
    seen.insert(first);
    for scores in aspects {
        // In a tie prefer the document ranked higher against the whole question.
        let mut winner = first;
        for &i in &direct {
            if scores[i] > scores[winner] {
                winner = i;
            }
        }
        if scores[winner] > 0. && seen.insert(winner) {
            order.push(winner);
        }
    }
    if !aspects.is_empty() {
        let scores = crate::engine::effective_scores(whole, aspects);
        sort(&mut direct, &scores);
    }
    order.extend(direct.into_iter().filter(|i| !seen.contains(i)));
    order
}

/// Restore omitted positive aspect winners after diversity and provenance selection.
pub(in crate::engine) fn reserve_aspects(
    order: &mut [usize],
    aspects: &[Vec<f32>],
    k: usize,
    pinned: &[usize],
    ids: &[String],
    groups: &HashMap<String, Vec<String>>,
) -> Vec<usize> {
    let end = order.len().min(k);
    if end == 0 || aspects.is_empty() {
        return pinned.to_vec();
    }
    // Carry a removed summary's score to its first delivered source, or a removed
    // source's score to its delivered summary. All indices here survived as-of selection.
    let mut projections = Vec::new();
    if !groups.is_empty() {
        let indices: HashMap<_, _> = ids.iter().enumerate().map(|(i, id)| (id, i)).collect();
        let positions: HashMap<_, _> = order.iter().enumerate().map(|(pos, &i)| (i, pos)).collect();
        for (summary, children) in groups {
            let Some(&parent) = indices.get(summary) else {
                continue;
            };
            let members = children.iter().filter_map(|id| indices.get(id).copied());
            if positions.contains_key(&parent) {
                projections.extend(
                    members
                        .filter(|i| !positions.contains_key(i))
                        .map(|i| (i, parent)),
                );
            } else if let Some(child) = members
                .filter(|i| positions.contains_key(i))
                .min_by_key(|i| positions[i])
            {
                projections.push((parent, child));
            }
        }
        projections.sort_by_key(|&(_, to)| positions[&to]);
    }
    let mut reserved = Vec::new();
    for scores in aspects {
        let mut score = 0.;
        let mut winner = None;
        for &i in order.iter() {
            if let Some(&s) = scores.get(i)
                && s > score
            {
                winner = Some(i);
                score = s;
            }
        }
        for &(from, to) in &projections {
            if let Some(&s) = scores.get(from)
                && s > score
            {
                score = s;
                winner = Some(to);
            }
        }
        if let Some(i) = winner
            && !reserved.contains(&i)
            && reserved.len() < end
        {
            reserved.push(i);
        }
    }
    for &i in pinned {
        if reserved.len() < end && order[..end].contains(&i) && !reserved.contains(&i) {
            reserved.push(i);
        }
    }
    for &winner in &reserved {
        if let Some(offset) = order[end..].iter().position(|i| *i == winner) {
            let slot = order[..end]
                .iter()
                .rposition(|i| !reserved.contains(i))
                .unwrap();
            order[end..=end + offset].rotate_right(1);
            order.swap(slot, end);
        }
    }
    reserved
}

/// Reorder the head for delivery and return the length of its supported prefix.
/// The complete ranking (and thus the caller's requested k) survives packing.
pub(in crate::engine) fn pack_anchors(
    order: &mut Vec<usize>,
    records: &[Record],
    relevance: &[f32],
    facts: &std::collections::BTreeMap<String, BTreeSet<String>>,
    protected: &[usize],
    k: usize,
) -> usize {
    let slots = k.min(INVENTORY_HEAD).min(order.len());
    // A caller asking for a longer ranked list still gets its full selection.
    let candidates = if k > slots {
        &order[..k.min(order.len())]
    } else {
        order.as_slice()
    };
    let mut counts = HashMap::<String, usize>::new();
    let mut neighbors = HashSet::new();
    let mut covered = HashSet::new();
    let mut third = Vec::new();
    let mut adjacent = Vec::new();
    let mut selected = Vec::new();
    let supported = |i: usize| {
        relevance[i] >= -0.5
            || protected.contains(&i)
            || facts
                .get(&records[i].memory.id)
                .is_some_and(|fs| !fs.is_empty())
    };
    for &i in candidates {
        if selected.len() == slots {
            break;
        }
        if !supported(i) {
            continue;
        }
        let m = &records[i].memory;
        let labels = facts.get(&m.id);
        let independent = protected.contains(&i)
            || labels.is_some_and(|fs| fs.iter().any(|f| !covered.contains(f)));
        let key = m.index_key();
        if let Some((s, _, _)) = turn(&key) {
            let count = counts.entry(s.to_owned()).or_default();
            if !independent {
                if *count >= 3 {
                    continue;
                }
                if neighbors.contains(key.as_ref()) {
                    adjacent.push((i, s.to_owned()));
                    continue;
                }
                if *count == 2 {
                    third.push((i, s.to_owned()));
                    continue;
                }
            }
            *count += 1;
            neighbors.extend(offset_keys(&key, DELIVERY_OFFSETS));
        }
        selected.push(i);
        covered.extend(labels.into_iter().flatten());
    }
    // If distinct sessions run out, admit a third uncovered anchor before
    // spending any remaining slots on already-covered adjacent turns.
    for (i, s) in third.into_iter().chain(adjacent) {
        if selected.len() == slots {
            break;
        }
        let count = counts.get_mut(&s).unwrap();
        if *count < 3 {
            *count += 1;
            selected.push(i);
        }
    }
    let core_len = selected.len();
    if core_len == 0 && slots >= 8 {
        // With no supported hits, the head can contain only assistant advice
        // for an otherwise relevant session. Pair up to two such sessions
        // with a ranked user account, without introducing any new session.
        let head = &candidates[..slots];
        let mut assistant_only: HashSet<_> =
            head.iter().map(|&i| session_key(&records[i])).collect();
        for &i in head {
            if record_role(&records[i]) != Some("assistant") {
                assistant_only.remove(&session_key(&records[i]));
            }
        }
        let premises: Vec<_> = candidates[slots..candidates.len().min(2 * slots)]
            .iter()
            .copied()
            .filter(|&i| {
                record_role(&records[i]) == Some("user")
                    && assistant_only.remove(&session_key(&records[i]))
            })
            .take((slots / 8).min(2))
            .collect();
        let repeated_advice: Vec<_> = (0..slots)
            .rev()
            .filter(|&rank| {
                let r = &records[head[rank]];
                record_role(r) == Some("assistant")
                    && head[..rank]
                        .iter()
                        .any(|&i| session_key(&records[i]) == session_key(r))
            })
            .take(premises.len())
            .collect();
        selected.extend(
            head.iter()
                .enumerate()
                .filter(|(rank, _)| !repeated_advice.contains(rank))
                .map(|(_, &i)| i),
        );
        selected.extend(premises.into_iter().take(repeated_advice.len()));
    } else {
        // Explore only near misses already in the calibrated head. Deeper hits need
        // independent evidence to displace a ranked turn from its delivery window.
        let mut sessions: HashSet<_> = selected.iter().map(|&i| session_key(&records[i])).collect();
        let spare = slots - selected.len();
        selected.extend(
            candidates[..slots]
                .iter()
                .copied()
                .filter(|&i| {
                    (-3.0..-0.5).contains(&relevance[i])
                        && sessions.insert(session_key(&records[i]))
                })
                .take(spare.min(2)),
        );
    }
    let admitted: HashSet<_> = selected.iter().copied().collect();
    selected.extend(order.iter().copied().filter(|i| !admitted.contains(i)));
    *order = selected;
    core_len
}

/// Preserve a channel winner corroborated near the top of the other channel.
/// Only promote omitted evidence, leaving the leading reranked originals in place.
pub(in crate::engine) fn retain_channel_winners(
    order: &mut [usize],
    ids: &[String],
    lane: &crate::engine::VariantRecall,
    relevance: &[f32],
    k: usize,
) {
    let end = k.min(order.len());
    let slots = (end / 8).min(2);
    if slots == 0 || end == order.len() {
        return;
    }
    let mut winners = Vec::new();
    for (channel, other) in [(&lane.vector, &lane.keyword), (&lane.keyword, &lane.vector)] {
        if let Some(hit) = channel.first()
            && other.iter().take(32).any(|h| h.id == hit.id)
        {
            let index = ids
                .iter()
                .position(|id| id == &hit.id)
                .expect("whole question candidate");
            if !winners.contains(&index) {
                winners.push(index);
            }
        }
    }
    winners.truncate(slots);
    for &index in &winners {
        if let Some(offset) = order[end..].iter().position(|&i| i == index) {
            let Some(at) = order[..end].iter().rposition(|i| {
                !winners.contains(i) && (relevance[index] >= 0. || relevance[*i] < 0.)
            }) else {
                continue;
            };
            order[end..=end + offset].rotate_right(1);
            order.swap(at, end);
        }
    }
}

/// Restore the dialogue around the leading positive lookup hit. Returned IDs
/// are live originals outside the scored pool, in the order to append to it.
pub(in crate::engine) fn lookup_bridges(
    order: &mut Vec<usize>,
    records: &[Record],
    heads: &crate::storage::Heads,
    direct: &[f32],
    aspects: &[Vec<f32>],
    k: usize,
) -> Vec<String> {
    let end = k.min(order.len());
    let selected = &order[..end];
    let Some(&anchor) = selected.first().filter(|&&i| direct[i] > 0.) else {
        return Vec::new();
    };
    let neighbors: Vec<_> = offset_keys(&records[anchor].memory.index_key(), &[-2, -1, 1])
        .filter_map(|key| heads.get(&key))
        .collect();
    let missing: Vec<_> = neighbors
        .iter()
        .copied()
        .filter(|&id| !selected.iter().any(|&i| records[i].memory.id == id))
        .collect();
    let slots: Vec<_> = (0..end)
        .rev()
        .filter(|&pos| {
            let i = selected[pos];
            direct[i] < 0.
                && aspects.iter().all(|a| a[i] < 0.)
                && !neighbors.contains(&records[i].memory.id.as_str())
        })
        .take(missing.len())
        .collect();
    let mut extra = Vec::new();
    for (slot, id) in slots.into_iter().rev().zip(missing) {
        let position = order[end..]
            .iter()
            .position(|&i| records.get(i).is_some_and(|r| r.memory.id == id));
        let from = match position {
            Some(pos) => end + pos,
            None => {
                order.push(records.len() + extra.len());
                extra.push(id.to_owned());
                order.len() - 1
            }
        };
        order.swap(slot, from);
    }
    extra
}

/// Greedy set coverage. The input order breaks ties and fills any slots left after coverage.
pub(in crate::engine) fn cover_facts(
    mut order: Vec<usize>,
    facts: &[BTreeSet<String>],
    slots: usize,
) -> Vec<usize> {
    let mut covered = BTreeSet::new();
    let mut prefix = Vec::new();
    while prefix.len() < slots {
        let mut best = None;
        let mut best_gain = 0;
        for (position, &i) in order.iter().enumerate() {
            let gain = facts[i].difference(&covered).count();
            if gain > best_gain {
                best = Some(position);
                best_gain = gain;
            }
        }
        let Some(position) = best else {
            break;
        };
        let i = order.remove(position);
        covered.extend(facts[i].iter().cloned());
        prefix.push(i);
    }
    prefix.extend(order);
    prefix
}
