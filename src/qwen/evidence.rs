use crate::Record;
use std::collections::{BTreeSet, HashMap, HashSet};
pub use time::Date;

/// Dates belong to the question and the original session, independently of storage revisions.
#[derive(Default)]
pub struct QueryContext {
    pub question_date: Option<Date>,
    /// Explicit session dates keyed by immutable record ID take precedence over a dated source.
    pub session_dates: HashMap<String, Date>,
}

/// Accept ISO and LongMemEval date prefixes, including a following time or weekday.
pub fn session_date(source: &str) -> Option<Date> {
    let source = source.trim_start();
    let prefix = source.get(..10)?;
    let separator = prefix.as_bytes()[4];
    if !matches!(separator, b'/' | b'-')
        || prefix.as_bytes()[7] != separator
        || source
            .as_bytes()
            .get(10)
            .is_some_and(|b| !matches!(b, b' ' | b'T' | b'(' | b'\t'))
    {
        return None;
    }
    let year = prefix.get(..4)?.parse().ok()?;
    let month: u8 = prefix.get(5..7)?.parse().ok()?;
    let day = prefix.get(8..)?.parse().ok()?;
    Date::from_calendar_date(year, month.try_into().ok()?, day).ok()
}

fn weekday(date: Date) -> &'static str {
    ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        [date.weekday().number_days_from_monday() as usize]
}

impl QueryContext {
    pub(super) fn query(&self, text: &str) -> String {
        match self.question_date {
            Some(date) => format!(
                "Question date / 提问日期: {date} ({})\n{text}",
                weekday(date)
            ),
            None => text.to_owned(),
        }
    }

    pub(super) fn date_of(&self, record: &Record) -> Option<Date> {
        self.session_dates
            .get(&record.memory.id)
            .copied()
            .or_else(|| session_date(&record.memory.source))
    }

    pub(super) fn visible(&self, record: &Record) -> bool {
        self.question_date
            .is_none_or(|q| self.date_of(record).is_none_or(|d| d <= q))
    }

    pub(super) fn header(&self, record: &Record) -> String {
        let Some(date) = self.date_of(record) else {
            return String::new();
        };
        let mut hints = vec![weekday(date).to_owned()];
        if let Some(asked) = self.question_date {
            let days = (asked - date).whole_days();
            if days == 0 {
                hints.push("question day / 提问当天".into());
            } else {
                let (earlier, later, direction, zh) = if days > 0 {
                    (date, asked, "before", "前")
                } else {
                    (asked, date, "after", "后")
                };
                let n = days.abs();
                let mut span = format!("{n} day{}", if n == 1 { "" } else { "s" });
                if n % 7 == 0 {
                    let w = n / 7;
                    span.push_str(&format!(" / {w} week{}", if w == 1 { "" } else { "s" }));
                }
                hints.push(format!("{span} {direction} question / 提问{zh} {n} 天"));
                let weeks = (n + i64::from(earlier.weekday().number_days_from_monday())
                    - i64::from(later.weekday().number_days_from_monday()))
                    / 7;
                if weeks > 0 && n % 7 != 0 {
                    hints.push(format!(
                        "{weeks} calendar week{} {direction}",
                        if weeks == 1 { "" } else { "s" }
                    ));
                }
                let months = (later.year() - earlier.year()) * 12 + later.month() as i32
                    - earlier.month() as i32;
                if months > 0 {
                    hints.push(format!(
                        "{months} calendar month{} {direction}",
                        if months == 1 { "" } else { "s" }
                    ));
                }
            }
        }
        format!("Session date / 会话日期: {date} ({})\n", hints.join(", "))
    }

    pub(super) fn document(&self, record: &Record) -> String {
        let mut text = self.header(record);
        text.push_str(&record.memory.body);
        text
    }
}

pub(super) use crate::retrieval::context::turn;

pub(super) fn session_key(record: &Record) -> &str {
    let key = record.memory.key.as_str();
    turn(key).map_or(key, |(s, _, _)| s)
}

pub(super) const DELIVERY_OFFSETS: &[i64] = &[-1, 1, -2, 2];
pub(super) const INVENTORY_HEAD: usize = 20;

pub(super) fn offset_keys(key: &str, offsets: &'static [i64]) -> impl Iterator<Item = String> {
    turn(key).into_iter().flat_map(move |(session, n, width)| {
        offsets
            .iter()
            .filter_map(move |&offset| n.checked_add_signed(offset))
            .map(move |i| format!("{session}{i:0width$}"))
    })
}

pub(super) fn neighbor_keys(key: &str) -> impl Iterator<Item = String> {
    offset_keys(key, &[-1, 1])
}

fn append_adjacent(text: &mut String, body: &str) {
    text.push_str("\nAdjacent turn: ");
    // Keep a long reply's closing question as well as its opening. Use
    // character boundaries so that raw Chinese and English turns both fit.
    let head = body.char_indices().nth(64);
    let tail = body.char_indices().nth_back(95);
    match (head, tail) {
        (Some((end, _)), Some((start, _))) if end < start => {
            text.push_str(&body[..end]);
            text.push_str(" … ");
            text.push_str(&body[start..]);
        }
        _ => text.push_str(body),
    }
}

pub(super) fn role_label(label: &str) -> Option<&'static str> {
    match label.trim().to_ascii_lowercase().as_str() {
        "user" | "用户" => Some("user"),
        "assistant" | "助手" => Some("assistant"),
        "system" | "系统" => Some("system"),
        "speaker" | "说话人" | "发言人" => Some("speaker"),
        _ => None,
    }
}

pub(super) fn role_body(text: &str) -> (Option<&'static str>, &str) {
    if let Some((label, body)) = text.trim_start().split_once([':', '：'])
        && let Some(role) = role_label(label)
    {
        (Some(role), body.trim_start())
    } else {
        (None, text)
    }
}

// An acknowledgement can borrow a neighbour's answer when both texts are
// reranked as one passage. Keep the bridge attributable to a substantive turn.
pub(super) fn acknowledgement(body: &str) -> bool {
    let text = body
        .split_once(':')
        .filter(|(role, _)| {
            role.eq_ignore_ascii_case("user") || role.eq_ignore_ascii_case("assistant")
        })
        .map_or(body, |(_, text)| text)
        .trim_matches(|c: char| {
            c.is_whitespace() || c.is_ascii_punctuation() || "。！".contains(c)
        });
    text.len() <= 24
        && [
            "ok",
            "okay",
            "thanks",
            "thank you",
            "好的",
            "嗯",
            "谢谢",
            "收到",
        ]
        .iter()
        .any(|s| text.eq_ignore_ascii_case(s))
}

pub(super) fn uses_neighbors(record: &Record, bridge: bool) -> bool {
    record.memory.body.len() <= 512 && !(bridge && acknowledgement(&record.memory.body))
}

pub(super) fn neighbors<'a>(
    record: &Record,
    bridge: bool,
    turns: &HashMap<&str, &'a Record>,
) -> Vec<&'a Record> {
    if !uses_neighbors(record, bridge) {
        return Vec::new();
    }
    neighbor_keys(&record.memory.key)
        .filter_map(|key| turns.get(key.as_str()).copied())
        .collect()
}

pub(super) fn passage(context: &QueryContext, record: &Record, adjacent: &[&Record]) -> String {
    let mut text = context.document(record);
    for neighbor in adjacent {
        append_adjacent(&mut text, &neighbor.memory.body);
    }
    text
}

#[cfg(test)]
pub(super) fn documents(context: &QueryContext, records: &[Record], bridge: bool) -> Vec<String> {
    let turns = records.iter().map(|r| (r.memory.key.as_str(), r)).collect();
    records
        .iter()
        .map(|r| passage(context, r, &neighbors(r, bridge, &turns)))
        .collect()
}

/// Defer repeated wording and dense runs within a bounded relevance window.
pub(super) fn diversify(order: &mut [usize], records: &[Record], relevance: &[f32], k: usize) {
    let sessions: Vec<_> = records
        .iter()
        .map(|r| turn(&r.memory.key).map(|(prefix, _, _)| prefix))
        .collect();
    if sessions.iter().all(Option::is_none) {
        return;
    }
    // Stable on both sides, including ties and previously reserved aspects.
    // An unrelated session may not borrow a slot from a nonnegative turn.
    order.sort_by_key(|&i| relevance[i] < 0.);
    let positive = order.partition_point(|&i| relevance[i] >= 0.);
    let order = &mut order[..positive];
    let mut counts = HashMap::new();
    let mut seen = HashSet::new();
    let mut last = None;
    let mut run = 0;
    let depth = k.min(order.len());
    let quota = depth.div_ceil(5).max(2);
    for pos in 0..depth {
        let end = order.len().min(pos + depth.min(32));
        let best = (pos..end)
            .min_by_key(|&j| {
                let m = &records[order[j]].memory;
                let Some(s) = sessions[order[j]] else {
                    return (false, false);
                };
                (
                    seen.contains(&(s, m.body.as_str())),
                    counts.get(s).copied().unwrap_or(0) >= quota || (last == Some(s) && run >= 2),
                )
            })
            .unwrap();
        // Keep the relative order of every deferred candidate.
        order[pos..=best].rotate_right(1);
        let m = &records[order[pos]].memory;
        let session = sessions[order[pos]];
        if let Some(s) = session {
            *counts.entry(s).or_insert(0) += 1;
            seen.insert((s, m.body.as_str()));
        }
        run = if session == last { run + 1 } else { 1 };
        last = session;
    }
}

/// Reserve the strongest evidence for each independently scored aspect. The whole-query
/// winner leads, then remaining slots follow the strongest whole or aspect score.
pub(super) fn evidence_order(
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
        let scores = super::effective_scores(whole, aspects);
        sort(&mut direct, &scores);
    }
    order.extend(direct.into_iter().filter(|i| !seen.contains(i)));
    order
}

/// Restore omitted positive aspect winners after diversity and provenance selection.
pub(super) fn reserve_aspects(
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
pub(super) fn pack_anchors(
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
    let mut counts = HashMap::<&str, usize>::new();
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
        if let Some((s, _, _)) = turn(&m.key) {
            let count = counts.entry(s).or_default();
            if !independent {
                if *count >= 3 {
                    continue;
                }
                if neighbors.contains(&m.key) {
                    adjacent.push((i, s));
                    continue;
                }
                if *count == 2 {
                    third.push((i, s));
                    continue;
                }
            }
            *count += 1;
            neighbors.extend(offset_keys(&m.key, DELIVERY_OFFSETS));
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
        let count = counts.get_mut(s).unwrap();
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
            if role_body(&records[i].memory.body).0 != Some("assistant") {
                assistant_only.remove(session_key(&records[i]));
            }
        }
        let premises: Vec<_> = candidates[slots..candidates.len().min(2 * slots)]
            .iter()
            .copied()
            .filter(|&i| {
                role_body(&records[i].memory.body).0 == Some("user")
                    && assistant_only.remove(session_key(&records[i]))
            })
            .take((slots / 8).min(2))
            .collect();
        let repeated_advice: Vec<_> = (0..slots)
            .rev()
            .filter(|&rank| {
                let r = &records[head[rank]];
                role_body(&r.memory.body).0 == Some("assistant")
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
pub(super) fn retain_channel_winners(
    order: &mut [usize],
    ids: &[String],
    lane: &super::VariantRecall,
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
pub(super) fn lookup_bridges(
    order: &mut Vec<usize>,
    records: &[Record],
    heads: &im::HashMap<String, String>,
    direct: &[f32],
    aspects: &[Vec<f32>],
    k: usize,
) -> Vec<String> {
    let end = k.min(order.len());
    let selected = &order[..end];
    let Some(&anchor) = selected.first().filter(|&&i| direct[i] > 0.) else {
        return Vec::new();
    };
    let neighbors: Vec<_> = offset_keys(&records[anchor].memory.key, &[-2, -1, 1])
        .filter_map(|key| heads.get(&key).map(String::as_str))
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
pub(super) fn cover_facts(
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

pub(super) fn summary_document(r: &Record) -> String {
    let meta: super::DistilledMeta =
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
    card: &super::distilled::Rollup,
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

pub(super) fn missing_rollup_originals(
    cards: &HashMap<String, super::distilled::Rollup>,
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

pub(super) fn select_with_rollups(
    mut order: Vec<usize>,
    ids: &[String],
    groups: &HashMap<String, Vec<String>>,
    cards: &HashMap<String, super::distilled::Rollup>,
    relevance: &[f32],
    mode: super::EvidenceMode,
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
            if mode == super::EvidenceMode::Hybrid {
                result.push(i);
            } else {
                result.extend(representatives.iter().copied().filter(|c| seen.insert(*c)));
            }
        } else if covered.contains(&i)
            && !(mode == super::EvidenceMode::Hybrid && anchors.contains(&i))
        {
            tail.push(i);
        } else if seen.insert(i) {
            result.push(i);
        }
    }
    result.extend(tail.into_iter().filter(|i| seen.insert(*i)));
    result
}

pub(super) fn select_groups(
    order: Vec<usize>,
    ids: &[String],
    groups: &HashMap<String, Vec<String>>,
    relevance: &[f32],
    mode: super::EvidenceMode,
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
            if mode == super::EvidenceMode::Hybrid {
                result.push(i);
            } else {
                for &child in ranked.iter().take(2) {
                    if seen.insert(child) {
                        result.push(child);
                    }
                }
            }
        } else if let Some(&child) = raw_winners.get(&i) {
            if (mode == super::EvidenceMode::OriginalsOnly || !deferred.contains(&child))
                && seen.insert(child)
            {
                result.push(child);
            }
        } else if !groups.contains_key(&ids[i]) {
            if deferred.contains(&i)
                && (mode == super::EvidenceMode::Hybrid || !anchors.contains(&i))
            {
                tail.push(i);
            } else if seen.insert(i) {
                result.push(i);
            }
        }
    }
    if mode == super::EvidenceMode::OriginalsOnly {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Memory;

    fn originals(keys: &[&str]) -> Vec<Record> {
        keys.iter()
            .map(|key| Record {
                memory: Memory {
                    key: (*key).into(),
                    id: format!("latest-{key}"),
                    source: String::new(),
                    body: format!("turn {key}"),
                },
                revision: 1,
                supersedes: None,
            })
            .collect()
    }

    #[test]
    fn positive_turns_keep_their_slots_across_sessions_including_zero_score() {
        let records = originals(&["D1:0", "D1:1", "D1:2", "D1:3", "D2:0", "D3:0"]);
        let scores = [3., 2., 1., 0., -1., -2.];
        let mut order = vec![0, 4, 1, 2, 3, 5];
        diversify(&mut order, &records, &scores, 4);
        assert_eq!(order, [0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn aggregate_slots_keep_novel_facts_then_uncovered_windows_across_the_score_boundary() {
        let rows = originals(&[
            "S:0", "S:1", "S:2", "S:5", "S:8", "S:11", "S:12", "U:0", "legacy",
        ]);
        let facts = [
            (0, "first"),
            (1, "first"),
            (2, "second"),
            (5, "third"),
            (6, "fourth"),
        ]
        .into_iter()
        .map(|(i, f)| (rows[i].memory.id.clone(), BTreeSet::from([f.to_string()])))
        .collect();
        let mut order: Vec<_> = (0..rows.len()).collect();
        let scores = [2., 2., 2., 1., 1., 1., 1., -1., -8.];
        let core = pack_anchors(&mut order, &rows, &scores, &facts, &[], 8);
        assert_eq!(&order[..core], &[0, 2, 5, 6]);
        assert_eq!(&order[..8], &[0, 2, 5, 6, 7, 1, 3, 4]);
        let mut order: Vec<_> = (0..rows.len()).collect();
        let core = pack_anchors(&mut order, &rows, &scores, &Default::default(), &[], 5);
        assert_eq!(core, 3);
        assert_eq!(&order[..5], &[0, 3, 4, 1, 2]);
        let mut single = (0..7).collect();
        pack_anchors(&mut single, &rows, &scores, &Default::default(), &[], 20);
        assert_eq!(single, [0, 3, 4, 1, 2, 5, 6]);
    }

    #[test]
    fn one_long_session_keeps_full_top_k_and_deep_negatives_cannot_buy_diversity() {
        let keys: Vec<_> = (0..30).map(|n| format!("A:{n}")).collect();
        let mut rows = originals(&keys.iter().map(String::as_str).collect::<Vec<_>>());
        let keys: Vec<_> = (0..30).map(|n| format!("tail{n}:0")).collect();
        rows.extend(originals(
            &keys.iter().map(String::as_str).collect::<Vec<_>>(),
        ));
        let mut order: Vec<_> = (0..rows.len()).collect();
        let mut scores = vec![1.; 30];
        scores.resize(rows.len(), -8.);
        let core = pack_anchors(&mut order, &rows, &scores, &Default::default(), &[], 20);
        assert_eq!(&order[..core], &[0, 3, 6]);
        assert_eq!(
            order[..20].iter().copied().collect::<BTreeSet<_>>(),
            (0..20).collect()
        );
        assert_eq!(&order[20..], &(20..rows.len()).collect::<Vec<_>>());
    }

    #[test]
    fn all_weak_inventory_keeps_a_user_account_for_an_assistant_only_head_session() {
        let mut rows = originals(&[
            "A:5", "B:0", "B:1", "B:2", "B:3", "B:4", "B:5", "B:6", "C:0", "A:2",
        ]);
        for (i, row) in rows.iter_mut().enumerate() {
            row.memory.body = if matches!(i, 0 | 7) {
                "assistant: Try this."
            } else {
                "user: I have one."
            }
            .into();
        }
        let mut order: Vec<_> = (0..rows.len()).collect();
        let core = pack_anchors(&mut order, &rows, &[-7.; 10], &Default::default(), &[], 8);
        assert_eq!(core, 0);
        assert_eq!(&order[..8], &[0, 1, 2, 3, 4, 5, 6, 9]);
        assert_eq!(&order[8..], &[7, 8]);
    }

    #[test]
    fn lookup_restores_live_bridge_ids_only_in_unrelated_tail_slots() {
        let records = originals(&["D43:4", "D2:0", "D7:8", "D9:0", "D9:1", "D43:5", "D43:3"]);
        let mut heads: im::HashMap<_, _> = records
            .iter()
            .map(|r| (r.memory.key.clone(), r.memory.id.clone()))
            .collect();
        heads.insert("D43:2".into(), "corrected-version".into()); // outside both recall lanes
        let scores = [8., 0., -1., -2., -3., -4., -5.];
        let aspects = [vec![-1., -1., 2., -1., -1., -1., -1.]];
        let mut order = vec![0, 1, 2, 5, 3, 4, 6];
        let extra = lookup_bridges(&mut order, &records, &heads, &scores, &aspects, 6);
        assert_eq!(extra, ["corrected-version"]);
        assert_eq!(&order[..6], &[0, 1, 2, 5, 7, 6]);
        order.sort_unstable();
        assert_eq!(order, (0..8).collect::<Vec<_>>());

        let mut smaller = vec![0, 1, 2, 5, 3, 4, 6];
        assert!(lookup_bridges(&mut smaller, &records, &heads, &scores, &aspects, 4).is_empty());
        assert_eq!(smaller, [0, 1, 2, 5, 3, 4, 6]); // all slots protected
        let mut no_anchor = scores;
        no_anchor[0] = 0.;
        assert!(lookup_bridges(&mut smaller, &records, &heads, &no_anchor, &aspects, 6).is_empty());
        heads.remove("D43:2"); // retracted turn must not be synthesized
        assert!(lookup_bridges(&mut smaller, &records, &heads, &scores, &aspects, 6).is_empty());
        assert_eq!(smaller, [0, 1, 2, 5, 3, 6, 4]);
    }

    #[test]
    fn adjacent_excerpt_keeps_the_closing_question_and_preserves_originals() {
        let mut records = originals(&["D43:3", "D43:4"]);
        let opening = "开".repeat(64);
        let ending = "Do you have any favorite features or tips for using the Cartwheel app?";
        records[0].memory.body = format!("{opening}{}{ending}", "中".repeat(200));
        let before = records[1].memory.body.clone();
        let docs = documents(&QueryContext::default(), &records, false);
        assert!(docs[1].contains(&opening));
        assert!(docs[1].ends_with(ending));
        assert!(!docs[1].contains(&"中".repeat(96)));
        assert_eq!(records[1].memory.body, before);
        let mut short = String::new();
        append_adjacent(&mut short, "短回复？");
        assert_eq!(short, "\nAdjacent turn: 短回复？");
    }

    #[test]
    fn dates_anchor_each_text_and_handle_missing_dates_and_leap_days() {
        let record = Record {
            memory: Memory {
                id: "s".into(),
                key: "s".into(),
                source: "2024/02/28 (Wed) 09:10".into(),
                body: "今天买了书".into(),
            },
            revision: 9,
            supersedes: None,
        };
        let mut context = QueryContext {
            question_date: session_date("2024-03-10"),
            ..Default::default()
        };
        assert!(context.document(&record).contains("11 days before"));
        context
            .session_dates
            .insert("s".into(), session_date("2024-02-29").unwrap());
        assert!(context.document(&record).contains("10 days before"));
        assert!(context.query("十天前买了什么？").contains("2024-03-10"));
        context.question_date = session_date("2024-03-07");
        assert!(context.query("when?").contains("2024-03-07 (Thu)"));
        let header = context.header(&record);
        assert!(header.contains("Thu, 7 days / 1 week before question"));
        assert!(header.contains("1 calendar month before"));
        assert!(session_date("2023-02-29").is_none());
        assert!(session_date("undated session").is_none());
    }

    #[test]
    fn session_neighbors_and_diversity_follow_keys_and_preserve_originals() {
        assert_eq!(
            neighbor_keys("chat:x:000").collect::<Vec<_>>(),
            ["chat:x:001"]
        );
        assert_eq!(neighbor_keys("D1:9").collect::<Vec<_>>(), ["D1:8", "D1:10"]);
        assert_eq!(
            neighbor_keys("session_7_c9").collect::<Vec<_>>(),
            ["session_7_c8", "session_7_c10"]
        );
        assert_eq!(neighbor_keys("legacy").count(), 0);
        let mut records: Vec<_> = ["D1:0", "D1:1", "D1:2", "D1:3", "D2:1", "unstructured"]
            .iter()
            .enumerate()
            .map(|(i, &key)| Record {
                memory: Memory {
                    id: format!("immutable-{i}"),
                    key: key.into(),
                    source: String::new(),
                    body: if i == 1 {
                        "the dog is called Max"
                    } else if i == 2 {
                        "a retriever"
                    } else {
                        "hello"
                    }
                    .into(),
                },
                revision: 1,
                supersedes: None,
            })
            .collect();
        let docs = documents(&QueryContext::default(), &records, false);
        assert!(docs[1].contains("a retriever"));
        assert!(!docs[4].contains("Adjacent turn"));
        assert_eq!(records[1].memory.body, "the dog is called Max");
        records[1].memory.body = "hello".into();
        let mut order = vec![0, 1, 2, 3, 4, 5];
        diversify(&mut order, &records, &[1.; 6], 5);
        assert_eq!(order[0], 0);
        assert_eq!(order[1], 2);
        assert_eq!(order[2], 4);
        assert!(order.iter().position(|&i| i == 1).unwrap() > 2);
        order.sort_unstable();
        assert_eq!(order, [0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn late_corroborated_winners_fill_two_slots_without_displacing_each_other() {
        use crate::qwen::{RecallHit, VariantRecall};
        let ids: Vec<_> = (0..25).map(|i| format!("r{i:02}")).collect();
        let hit = |i: usize| RecallHit {
            id: ids[i].clone(),
            score: 1.,
        };
        let lane = VariantRecall {
            vector: vec![hit(23), hit(24)],
            keyword: vec![hit(24), hit(23)],
        };
        let mut order: Vec<_> = (0..ids.len()).collect();
        retain_channel_winners(&mut order, &ids, &lane, &[1.; 25], 20);
        assert_eq!(&order[..18], &(0..18).collect::<Vec<_>>());
        assert_eq!(&order[18..20], &[24, 23]);
        order.sort_unstable();
        assert_eq!(order, (0..ids.len()).collect::<Vec<_>>());
        let mut scores = [1.; 25];
        scores[23..].fill(-1.);
        retain_channel_winners(&mut order, &ids, &lane, &scores, 20);
        assert_eq!(order, (0..ids.len()).collect::<Vec<_>>());
    }

    #[test]
    fn separate_evidence_and_novel_facts_survive_top_five() {
        let direct = [9., 8., 7., 6., 5., 4., 3.];
        let order = evidence_order(
            &direct,
            &[
                vec![1., 1., 1., 1., 1., 1., 10.],
                vec![0., 1., 1., 1., 1., 9., 1.],
            ],
            (0..direct.len()).collect(),
            &[0.; 7],
        );
        assert_eq!(&order[..3], &[0, 6, 5]);
        let facts =
            ["桌", "桌", "桌", "椅", "柜", "床垫", "架"].map(|f| BTreeSet::from([f.to_owned()]));
        assert_eq!(
            &cover_facts((0..7).collect(), &facts, 5)[..5],
            &[0, 3, 4, 5, 6]
        );
        let combined = [
            BTreeSet::from(["桌".into()]),
            BTreeSet::from(["床垫".into(), "桌".into()]),
            BTreeSet::from(["椅".into()]),
        ];
        assert_eq!(cover_facts(vec![0, 1, 2], &combined, 2), [1, 2, 0]);
    }
}
