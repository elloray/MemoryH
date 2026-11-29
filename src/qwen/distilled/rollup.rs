//! Query-local cards contain only verbatim L1 sentences and immutable source IDs.
use super::*;
use crate::qwen::{Date, evidence::turn};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::hash::Hash;

#[derive(
    Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Clone, Copy, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum FacetDomain {
    Diet,
    Health,
    Work,
    Tech,
    Travel,
    Home,
    Social,
    Finance,
    Hobby,
    #[default]
    Other,
}

impl FacetDomain {
    pub(in crate::qwen) fn from_topics(topics: &[String]) -> Self {
        // Older sidecars only have fine topics. Migrate unambiguous literal labels
        // in memory and leave genuinely open topics in their own fine-topic buckets.
        let mut found = Self::Other;
        for t in topics {
            let domain = match topic(t).as_str() {
                "diet" | "food" | "coffee" | "fasting" | "nutrition" | "饮食" | "咖啡" | "断食" => {
                    Self::Diet
                }
                "health" | "medical" | "健康" => Self::Health,
                "work" | "career" | "工作" => Self::Work,
                "tech" | "technology" | "科技" => Self::Tech,
                "travel" | "旅行" => Self::Travel,
                "home" | "household" | "家居" => Self::Home,
                "social" | "friendship" | "社交" => Self::Social,
                "finance" | "budget" | "财务" => Self::Finance,
                "hobby" | "hobbies" | "兴趣" => Self::Hobby,
                _ => continue,
            };
            if found != Self::Other && found != domain {
                return Self::Other;
            }
            found = domain;
        }
        found
    }

    fn mentioned(question: &str) -> BTreeSet<Self> {
        // Directly requested domains should survive even if all recalled seeds
        // happen to concern just one part of a broad summary question.
        let words: BTreeSet<_> = question.split(|c: char| !c.is_alphabetic()).collect();
        [
            (Self::Work, &["work", "career", "工作", "职业"][..]),
            (
                Self::Home,
                &[
                    "home",
                    "residence",
                    "housing",
                    "住所",
                    "居住",
                    "住房",
                    "搬家",
                ],
            ),
            (Self::Health, &["health", "medical", "健康", "医疗"]),
            (Self::Diet, &["diet", "food", "饮食"]),
            (Self::Tech, &["tech", "technology", "科技"]),
            (Self::Travel, &["travel", "旅行"]),
            (Self::Social, &["social", "friendship", "社交"]),
            (Self::Finance, &["finance", "finances", "财务"]),
            (Self::Hobby, &["hobby", "hobbies", "爱好"]),
        ]
        .into_iter()
        .filter_map(|(domain, names)| {
            names
                .iter()
                .any(|word| {
                    if word.is_ascii() {
                        words.contains(word)
                    } else {
                        question.contains(word)
                    }
                })
                .then_some(domain)
        })
        .collect()
    }

    fn label(self) -> &'static str {
        match self {
            Self::Diet => "diet",
            Self::Health => "health",
            Self::Work => "work",
            Self::Tech => "tech",
            Self::Travel => "travel",
            Self::Home => "home",
            Self::Social => "social",
            Self::Finance => "finance",
            Self::Hobby => "hobby",
            Self::Other => "other",
        }
    }
}

#[derive(Default)]
pub(in crate::qwen) struct Rollup {
    pub sources: Vec<String>,
    pub clusters: Vec<Vec<String>>,
    pub members: Vec<String>,
}

fn topic(s: &str) -> String {
    crate::retrieval::normalized_text(s.trim()).to_lowercase()
}

fn update_bucket<K: Hash + Eq + Clone>(
    map: &mut im::HashMap<K, im::OrdSet<String>>,
    key: K,
    id: &str,
    insert: bool,
) {
    if insert {
        map.entry(key).or_default().insert(id.into());
    } else if let Some(ids) = map.get_mut(&key) {
        ids.remove(id);
        if ids.is_empty() {
            map.remove(&key);
        }
    }
}

impl Snapshot {
    pub(super) fn index_facets(&mut self, s: &Summary, insert: bool) {
        let id = &s.record.memory.id;
        for name in &s.meta.entities {
            update_bucket(&mut self.by_entity, topic(name), id, insert);
        }
        if s.meta.kind != DistilledKind::Preference
            && !(s.meta.kind == DistilledKind::Relation
                && s.meta.valid_window.is_none()
                && s.meta.event_date.is_none())
        {
            update_bucket(&mut self.by_event_domain, s.meta.domain, id, insert);
            return;
        }
        update_bucket(&mut self.by_domain, s.meta.domain, id, insert);
        for name in &s.meta.topics {
            update_bucket(&mut self.by_topic, topic(name), id, insert);
        }
    }
}

struct Atom<'a> {
    summary: &'a Summary,
    vector: std::borrow::Cow<'a, [f32]>,
    date: String,
    hot_topic: bool,
}

struct Line<'a> {
    latest: Atom<'a>,
    members: Vec<&'a Summary>,
    cluster: usize,
}

fn global_question(q: &str) -> bool {
    let q = q.to_lowercase();
    q.split(|c: char| !c.is_alphabetic()).any(|s| {
        matches!(
            s,
            "summary"
                | "events"
                | "happened"
                | "summarize"
                | "overall"
                | "habit"
                | "habits"
                | "preference"
                | "preferences"
                | "timeline"
                | "history"
                | "evolution"
                | "overview"
                | "changes"
                | "usually"
        )
    }) || [
        "总结",
        "习惯",
        "偏好",
        "变化",
        "平时",
        "历程",
        "时间线",
        "发生",
        "事件",
        "演变",
        "梳理",
    ]
    .iter()
    .any(|s| q.contains(s))
}

// A high cosine alone can equate "no longer" with the original preference, or two doses.
fn qualifiers(body: &str) -> (bool, bool, Vec<&str>) {
    let lower = body.to_lowercase();
    let negative = [
        "not ",
        "n't ",
        "avoid",
        "never ",
        "no longer",
        "allerg",
        "stopped ",
        "忌",
        "不",
        "停止",
        "戒",
        "过敏",
    ]
    .iter()
    .any(|s| lower.contains(s));
    let change = [
        "switched",
        "used to",
        "instead",
        "changed",
        "现在改",
        "改喝",
        "改为",
        "改成",
    ]
    .iter()
    .any(|s| lower.contains(s));
    (
        negative,
        change,
        body.split(|c: char| !c.is_ascii_digit())
            .filter(|s| !s.is_empty())
            .collect(),
    )
}

fn cluster<'a>(mut atoms: Vec<Atom<'a>>) -> Vec<Line<'a>> {
    atoms.sort_by(|a, b| {
        a.date
            .cmp(&b.date)
            .then(
                a.summary
                    .meta
                    .through_revision
                    .cmp(&b.summary.meta.through_revision),
            )
            .then(a.summary.record.revision.cmp(&b.summary.record.revision))
            .then(a.summary.record.memory.id.cmp(&b.summary.record.memory.id))
    });
    let mut lines: Vec<Line> = Vec::new();
    let mut next_cluster = 0;
    for atom in atoms {
        let nearest = lines
            .iter()
            .enumerate()
            .map(|(i, line)| (i, crate::retrieval::dot(&line.latest.vector, &atom.vector)))
            .max_by(|a, b| a.1.total_cmp(&b.1));
        let body = &atom.summary.record.memory.body;
        let cluster = match nearest {
            Some((i, score))
                if score > 0.90
                    && qualifiers(body)
                        == qualifiers(&lines[i].latest.summary.record.memory.body) =>
            {
                lines[i].members.push(atom.summary);
                lines[i].latest = atom;
                continue;
            }
            Some((i, score)) if score >= 0.65 => lines[i].cluster,
            _ => {
                next_cluster += 1;
                next_cluster - 1
            }
        };
        lines.push(Line {
            members: vec![atom.summary],
            latest: atom,
            cluster,
        });
    }
    // Give each distinct habit a slot before another change from the same habit.
    // Prefer newer evidence when more than thirty distinct lines survive.
    lines.sort_by(|a, b| {
        b.latest
            .hot_topic
            .cmp(&a.latest.hot_topic)
            .then(b.latest.date.cmp(&a.latest.date))
    });
    let mut counts = BTreeMap::<usize, usize>::new();
    let mut ranked = Vec::with_capacity(lines.len());
    for line in lines {
        let n = counts.entry(line.cluster).or_default();
        ranked.push((*n, line));
        *n += 1;
    }
    ranked.sort_by_key(|(round, _)| *round);
    let mut lines: Vec<_> = ranked.into_iter().take(30).map(|(_, l)| l).collect();
    lines.sort_by(|a, b| a.latest.date.cmp(&b.latest.date));
    lines
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Bucket {
    Entity(String),
    Events(FacetDomain),
    Preference(FacetDomain),
}

impl Bucket {
    fn title(&self) -> String {
        match self {
            Self::Entity(name) => format!("Entity: {name}"),
            Self::Events(d) => format!("Event Timeline: {}", d.label()),
            Self::Preference(d) => format!("Preference Timeline: {}", d.label()),
        }
    }
    fn key(&self) -> String {
        match self {
            Self::Entity(name) => {
                format!("entity/{}", name.replace('%', "%25").replace('/', "%2F"))
            }
            Self::Events(d) => format!("events/{}", d.label()),
            Self::Preference(d) => d.label().into(),
        }
    }
}

fn chronological_lines(mut atoms: Vec<Atom<'_>>) -> Vec<Line<'_>> {
    // Similar wording on different days can be two independent occurrences.
    atoms.sort_by(|a, b| {
        a.date
            .cmp(&b.date)
            .then(a.summary.record.memory.id.cmp(&b.summary.record.memory.id))
    });
    let mut groups = HashMap::new();
    let mut lines = Vec::<Line>::new();
    for atom in atoms {
        let key = (
            &atom.summary.record.memory.body,
            &atom.summary.meta.source_ids,
            atom.date.clone(),
        );
        let i = *groups.entry(key).or_insert(lines.len());
        if let Some(line) = lines.get_mut(i) {
            line.members.push(atom.summary);
        } else {
            lines.push(Line {
                members: vec![atom.summary],
                latest: atom,
                cluster: i,
            });
        }
    }
    lines.drain(..lines.len().saturating_sub(30));
    lines
}

fn timeline(bucket: &Bucket, lines: &[&Line]) -> String {
    fn label(date: &str) -> &str {
        if date.is_empty() { "undated" } else { date }
    }

    let mut text = format!(
        "[{} | {}..{}]",
        bucket.title(),
        label(&lines.first().unwrap().latest.date),
        label(&lines.last().unwrap().latest.date)
    );
    for line in lines {
        let meta = &line.latest.summary.meta;
        let date = label(&line.latest.date);
        let stamp = match (bucket, &meta.valid_window, &meta.event_date) {
            (Bucket::Preference(_), _, _) => date.to_owned(),
            (_, Some((from, until)), _) => format!("plan {from}..{until}"),
            (_, _, None) => format!("recorded {date}"),
            _ => date.to_owned(),
        };
        text.push_str(&format!(
            "\n- [{stamp}] {}",
            line.latest.summary.record.memory.body
        ));
    }
    text
}

fn pack<'a>(
    bucket: &Bucket,
    lines: &'a [Line<'a>],
    fits: &mut impl FnMut(&str, Option<usize>) -> Result<bool>,
) -> Result<Vec<(String, Vec<&'a Line<'a>>)>> {
    let mut cards = Vec::new();
    let mut remaining = lines;
    while !remaining.is_empty() && cards.len() < 3 {
        let newest_first = !matches!(bucket, Bucket::Preference(_));
        let batch: Vec<_> = if newest_first {
            &remaining[remaining.len().saturating_sub(10)..]
        } else {
            &remaining[..remaining.len().min(10)]
        }
        .iter()
        .collect();
        let page = |n| {
            if newest_first {
                &batch[batch.len() - n..]
            } else {
                &batch[..n]
            }
        };
        let mut count = batch.len();
        let mut body = timeline(bucket, &batch);
        let bound = |text: &str, n| {
            page(n).iter().try_fold(text.len(), |total, row| {
                let atom = row.latest.summary;
                Some(total - atom.record.memory.body.len() + atom.row_bound?)
            })
        };
        if !fits(&body, bound(&body, count))? {
            // Most cards fit in one BPE pass. Only search shorter prefixes on overflow.
            let (mut lo, mut hi) = (0, count);
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                let shorter = timeline(bucket, page(mid));
                if fits(&shorter, bound(&shorter, mid))? {
                    lo = mid;
                    body = shorter;
                } else {
                    hi = mid;
                }
            }
            count = lo;
        }
        if count > 0 {
            cards.push((body, page(count).to_vec()));
        }
        remaining = if newest_first {
            &remaining[..remaining.len() - count.max(1)]
        } else {
            &remaining[count.max(1)..]
        };
    }
    Ok(cards)
}

fn provenance(lines: &[&Line]) -> (Rollup, serde_json::Value) {
    let mut info = Rollup::default();
    let mut clusters = BTreeMap::<usize, Vec<String>>::new();
    let mut source_refs = BTreeMap::new();
    let mut line_sources = Vec::new();
    for line in lines.iter().rev() {
        let mut refs = BTreeSet::new();
        let ids = clusters.entry(line.cluster).or_default();
        // Prefer the latest original if none of this cluster's sources were directly scored.
        for atom in line.members.iter().rev() {
            info.members.push(atom.record.memory.id.clone());
            for (key, id) in &atom.meta.source_ids {
                if !ids.contains(id) {
                    ids.push(id.clone());
                }
                refs.insert(id.as_str());
                source_refs.insert(id.as_str(), key.as_str());
            }
        }
        line_sources.push(refs);
    }
    line_sources.reverse();
    info.clusters = clusters.into_values().collect();
    info.sources = source_refs.keys().map(|s| (*s).to_owned()).collect();
    let pairs: Vec<_> = source_refs.into_iter().map(|(id, k)| (k, id)).collect();
    (
        info,
        json!({"source_ids":pairs,"line_sources":line_sources}),
    )
}

impl Snapshot {
    pub(in crate::qwen) fn rollups(
        &self,
        view: &AsOf,
        exp: &mut Expansion,
        question: &str,
        intent: QueryIntent,
        mut fits: impl FnMut(&str, Option<usize>) -> Result<bool>,
    ) -> Result<HashMap<String, Rollup>> {
        let mut cards = HashMap::new();
        let asks_for_summary = global_question(question);
        let global = intent != QueryIntent::Lookup || asks_for_summary;
        let asked = topic(question);
        let mut seeds = BTreeMap::<Bucket, Vec<&Summary>>::new();
        // A named query can open a bucket even when its first recalled passage
        // was an original and no corresponding L1 summary made the recall head.
        let explicit_domains = if asks_for_summary {
            FacetDomain::mentioned(&asked)
        } else {
            BTreeSet::new()
        };
        for &domain in &explicit_domains {
            if self.by_event_domain.contains_key(&domain) {
                seeds.entry(Bucket::Events(domain)).or_default();
            }
        }
        if !self.by_entity.is_empty() {
            // Names in the index are at most 64 characters. Probe bounded substrings of
            // the question so lowercase names and unsegmented Chinese work without a corpus scan.
            for (start, first) in asked.char_indices() {
                if !first.is_alphanumeric()
                    || first.is_ascii_alphanumeric()
                        && asked[..start].ends_with(|c: char| c.is_ascii_alphanumeric())
                {
                    continue;
                }
                for (offset, c) in asked[start..].char_indices().take(64) {
                    let end = start + offset + c.len_utf8();
                    if c.is_ascii_alphanumeric()
                        && asked[end..].starts_with(|c: char| c.is_ascii_alphanumeric())
                    {
                        continue;
                    }
                    let name = &asked[start..end];
                    if self.by_entity.contains_key(name) {
                        seeds.entry(Bucket::Entity(name.to_owned())).or_default();
                    }
                }
            }
        }
        for id in &exp.priority {
            if !exp.groups.contains_key(id) {
                continue;
            }
            let s = &self.entries[id];
            for name in &s.meta.entities {
                let name = topic(name);
                if let Some(members) = seeds.get_mut(&Bucket::Entity(name)) {
                    members.push(s);
                }
            }
            let domain = s.meta.domain;
            if self
                .by_domain
                .get(&domain)
                .is_some_and(|ids| ids.contains(id))
            {
                seeds.entry(Bucket::Preference(domain)).or_default().push(s);
            } else if global && domain != FacetDomain::Other {
                seeds.entry(Bucket::Events(domain)).or_default().push(s);
            }
        }
        let mut buckets: Vec<_> = seeds
            .into_iter()
            .filter(|(b, s)| {
                !matches!(b, Bucket::Preference(_))
                    || global
                    || s.iter()
                        .filter(|x| x.meta.kind == DistilledKind::Preference)
                        .count()
                        >= 4
            })
            .collect();
        // Explicitly named people, places or objects lead a profile request.
        buckets.sort_by_key(|(bucket, s)| {
            (
                !matches!(bucket, Bucket::Entity(_))
                    && !matches!(bucket, Bucket::Events(d) if explicit_domains.contains(d)),
                std::cmp::Reverse(s.len()),
            )
        });
        let as_of = view.context.question_date.map(|d| d.to_string());
        let mut per_domain = Vec::new();
        let mut seen_pages = HashSet::new();
        for (bucket, seeds) in buckets {
            let pool = match &bucket {
                Bucket::Entity(n) => &self.by_entity[n],
                Bucket::Events(d) => &self.by_event_domain[d],
                Bucket::Preference(d) => &self.by_domain[d],
            };
            let topics: BTreeSet<_> = seeds
                .iter()
                .flat_map(|s| s.meta.topics.iter().map(|s| topic(s)))
                .collect();
            let related: BTreeSet<_>;
            let ids: Box<dyn Iterator<Item = &String> + '_> =
                if bucket == Bucket::Preference(FacetDomain::Other) {
                    related = topics
                        .iter()
                        .filter_map(|t| self.by_topic.get(t))
                        .flatten()
                        .collect();
                    Box::new(related.iter().copied().filter(|id| pool.contains(*id)))
                } else {
                    Box::new(pool.iter())
                };
            let mut sessions = BTreeSet::new();
            let mut atoms = Vec::new();
            for id in ids {
                let s = &self.entries[id];
                if s.meta.through_revision > view.revision
                    || !s.meta.valid_on(as_of.as_deref())
                    || view.raw.contains_id(id)
                {
                    continue;
                }
                if !s
                    .meta
                    .source_ids
                    .iter()
                    .zip(&s.meta.source_days)
                    .all(|((k, id), day)| {
                        view.heads.get(k) == Some(id) && visible_day(view.context, id, *day)
                    })
                {
                    continue;
                }
                let vector = if matches!(bucket, Bucket::Preference(_)) {
                    let Some(vector) = self.index.embedding_of(id) else {
                        continue;
                    };
                    vector
                } else {
                    std::borrow::Cow::Borrowed(&[][..])
                };
                for (key, _) in &s.meta.source_ids {
                    sessions.insert(turn(key).map_or(key.as_str(), |(prefix, _, _)| prefix));
                }
                let date = s
                    .meta
                    .valid_window
                    .as_ref()
                    .map(|(from, _)| from.clone())
                    .or_else(|| s.meta.event_date.clone())
                    .or_else(|| {
                        s.meta
                            .source_ids
                            .iter()
                            .zip(&s.meta.source_days)
                            .filter_map(|((_, id), day)| source_day(view.context, id, *day))
                            .max()
                            .and_then(|d| Date::from_julian_day(d).ok())
                            .map(|d| d.to_string())
                    })
                    .unwrap_or_default();
                atoms.push(Atom {
                    summary: s,
                    vector,
                    hot_topic: s.meta.topics.iter().any(|t| topics.contains(&topic(t))),
                    date,
                });
            }
            if sessions.len() < 2 || atoms.len() < 2 {
                continue;
            }
            let lines = if matches!(bucket, Bucket::Preference(_)) {
                cluster(atoms)
            } else {
                chronological_lines(atoms)
            };
            let mut packed = Vec::new();
            for (body, lines) in pack(&bucket, &lines, &mut fits)? {
                let (card, mut meta) = provenance(&lines);
                if card.members.len() < 2 && matches!(bucket, Bucket::Preference(_)) {
                    continue;
                }
                // An entity's complete work history may be the very same work timeline.
                if !seen_pages.insert(card.members.clone()) {
                    continue;
                }
                meta["kind"] = json!("rollup");
                match &bucket {
                    Bucket::Entity(name) => {
                        meta["card_type"] = json!("entity");
                        meta["entity"] = json!(name);
                    }
                    Bucket::Events(domain) => {
                        meta["card_type"] = json!("event_timeline");
                        meta["domain"] = json!(domain);
                    }
                    Bucket::Preference(domain) => {
                        meta["card_type"] = json!("preference");
                        meta["domain"] = json!(domain);
                    }
                }
                meta["through_revision"] = json!(view.revision);
                packed.push((body, card, meta));
            }
            if !packed.is_empty() {
                per_domain.push((bucket, packed.into_iter()));
            }
            if per_domain.len() == 3 {
                break;
            }
        }
        let mut priority = Vec::new();
        for page in 0..3 {
            for (bucket, pages) in &mut per_domain {
                if cards.len() == 3 {
                    break;
                }
                let Some((body, card, meta)) = pages.next() else {
                    continue;
                };
                let id = format!("__derived__/rollup/{}/{page}", bucket.key());
                if view.raw.contains_id(&id) || self.entries.contains_key(&id) {
                    continue;
                }
                exp.summaries.insert(
                    id.clone(),
                    Record {
                        revision: view.revision,
                        supersedes: None,
                        memory: crate::Memory {
                            key: id.clone(),
                            id: id.clone(),
                            source: meta.to_string(),
                            body,
                        },
                    },
                );
                priority.push(id.clone());
                // Score a constituent alongside a card even when it was found by entity name alone.
                if let Some(member) = card
                    .members
                    .iter()
                    .find(|m| exp.groups.contains_key(*m))
                    .or(card.members.first())
                {
                    let summary = &self.entries[member];
                    let children = exp.groups.entry(member.clone()).or_insert_with(|| {
                        summary
                            .meta
                            .source_ids
                            .iter()
                            .map(|(_, id)| id.clone())
                            .collect()
                    });
                    exp.summaries
                        .entry(member.clone())
                        .or_insert_with(|| summary.record.clone());
                    priority.push(member.clone());
                    priority.extend(children.iter().cloned());
                }
                cards.insert(id, card);
            }
        }
        priority.append(&mut exp.priority);
        let mut seen = HashSet::new();
        priority.retain(|id| seen.insert(id.clone()));
        exp.priority = priority;
        Ok(cards)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paging_never_truncates_a_line_and_allocates_at_most_three_cards() {
        let labels: Vec<_> = (0..36)
            .map(|i| {
                if i == 0 {
                    "X".repeat(800)
                } else {
                    format!("Original sentence {i}.")
                }
            })
            .collect();
        let atoms: Vec<_> = labels
            .iter()
            .enumerate()
            .map(|(i, body)| Summary {
                row_bound: None,
                meta: DistilledMeta {
                    entities: vec![],
                    kind: DistilledKind::Preference,
                    domain: FacetDomain::Diet,
                    event_date: None,
                    valid_window: None,
                    topics: vec![],
                    source_ids: vec![(format!("k{i}"), format!("id{i}"))],
                    source_days: vec![None],
                    through_revision: 1,
                },
                record: Record {
                    revision: 1,
                    supersedes: None,
                    memory: crate::Memory {
                        id: format!("s{i}"),
                        key: format!("s{i}"),
                        source: String::new(),
                        body: body.clone(),
                    },
                },
            })
            .collect();
        let lines: Vec<_> = atoms
            .iter()
            .enumerate()
            .map(|(i, s)| Line {
                latest: Atom {
                    summary: s,
                    vector: std::borrow::Cow::Borrowed(&[]),
                    date: "2025-01-01".into(),
                    hot_topic: false,
                },
                members: vec![s],
                cluster: i,
            })
            .collect();
        for budget in [100, 220, 500] {
            let packed = pack(
                &Bucket::Preference(FacetDomain::Diet),
                &lines,
                &mut |s, _| Ok(s.len() <= budget),
            )
            .unwrap();
            assert_eq!(packed.len(), 3);
            for (text, rows) in packed {
                assert!(text.len() <= budget && rows.len() <= 10 && !text.contains("XXXX"));
                for line in rows {
                    assert!(text.contains(&line.latest.summary.record.memory.body));
                }
            }
        }
        assert!(
            pack(
                &Bucket::Preference(FacetDomain::Diet),
                &lines,
                &mut |_, _| Ok(false)
            )
            .unwrap()
            .is_empty()
        );
    }
}
