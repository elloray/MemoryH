//! Searchable, versioned rewrites of small dialogue windows.
mod atom_index;
mod rollup;
mod worker;
pub use rollup::FacetDomain;
pub(super) use rollup::{Rollup, merge_winning_pages};
pub(super) use worker::{Activity, Distiller, Foreground, validate_originals};

use super::{QueryContext, QueryIntent, fusion_order, session_date};
use crate::retrieval::{
    RetrievalIndex,
    scann::{ScannBase, ScannLibrary},
};
use crate::{Query, Record, Result, SharedStore};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

#[derive(Debug, PartialEq, Eq, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistilledKind {
    Episodic,
    Relation,
    Preference,
    Foresight,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistilledMeta {
    pub kind: DistilledKind,
    #[serde(default)]
    pub domain: FacetDomain,
    pub event_date: Option<String>,
    pub valid_window: Option<(String, String)>,
    pub topics: Vec<String>,
    /// Core names present in both the summary and a cited original excerpt.
    #[serde(default)]
    pub entities: Vec<String>,
    /// Immutable (turn key, version ID) pairs in the generating window.
    pub source_ids: Vec<(String, String)>,
    /// Gregorian Julian day per source, in source_ids order. Legacy rows are hydrated on open.
    #[serde(default)]
    pub source_days: Vec<Option<i32>>,
    pub through_revision: u64,
}

#[derive(Deserialize)]
pub(super) struct Draft {
    kind: DistilledKind,
    #[serde(default)]
    domain: FacetDomain,
    body: String,
    #[serde(default)]
    event_date: String,
    #[serde(default)]
    valid_from: String,
    #[serde(default)]
    valid_until: String,
    #[serde(default)]
    limit_quote: String,
    topics: Vec<String>,
    sources: Vec<usize>,
}

pub(super) struct Line<'a> {
    pub record: &'a Record,
    pub text: &'a str,
    pub tail: Option<&'a str>,
}

/// One numbered row per original. Opening and closing slices remain separate
/// so the model cannot quote across the omitted middle.
pub(super) fn lines(rows: &[Record], total_rows: usize) -> Vec<Line<'_>> {
    let budget = 4000 / total_rows.max(1);
    let mut lines = Vec::new();
    for record in rows {
        let body = record.memory.body.as_str();
        if body.len() <= budget {
            if !body.trim().is_empty() {
                lines.push(Line {
                    record,
                    text: body,
                    tail: None,
                });
            }
            continue;
        }
        let mut head = budget * 2 / 3;
        let mut tail = body.len() - (budget - head);
        while !body.is_char_boundary(head) {
            head -= 1;
        }
        while !body.is_char_boundary(tail) {
            tail += 1;
        }
        let (text, tail) = (&body[..head], &body[tail..]);
        if !text.trim().is_empty() || !tail.trim().is_empty() {
            lines.push(Line {
                record,
                text,
                tail: Some(tail),
            });
        }
    }
    lines
}

pub(super) fn day(s: &str) -> bool {
    s.len() == 10 && session_date(s).is_some_and(|d| d.to_string() == s)
}

fn source_day(context: &QueryContext, id: &str, stored: Option<i32>) -> Option<i32> {
    context
        .session_dates
        .get(id)
        .map(|d| d.to_julian_day())
        .or(stored)
}

fn visible_source(
    context: &QueryContext,
    raw: &RetrievalIndex,
    id: &str,
    stored: Option<i32>,
) -> bool {
    if !raw.matches_filter(id, &context.filter) {
        return false;
    }
    let time = raw.record_time(id).or_else(|| {
        let day = super::Date::from_julian_day(stored?).ok()?;
        Some(crate::metadata::RecordTime::Day(
            day.year(),
            u8::from(day.month()),
            day.day(),
        ))
    });
    context.visible_time(id, time)
}

impl DistilledMeta {
    fn valid_on(&self, date: Option<&str>) -> bool {
        date.is_none_or(|d| {
            self.event_date.as_deref().is_none_or(|e| e <= d)
                && self
                    .valid_window
                    .as_ref()
                    .is_none_or(|(from, until)| from.as_str() <= d && d <= until.as_str())
        })
    }

    fn valid(&self) -> bool {
        let ids = &self.source_ids;
        (1..=6).contains(&ids.len())
            && (self.source_days.is_empty() || self.source_days.len() == ids.len())
            && self
                .source_days
                .iter()
                .flatten()
                .all(|&d| super::Date::from_julian_day(d).is_ok())
            && ids.iter().map(|(key, _)| key).collect::<HashSet<_>>().len() == ids.len()
            && ids.iter().map(|(_, id)| id).collect::<HashSet<_>>().len() == ids.len()
            && self
                .event_date
                .as_ref()
                .is_none_or(|s| day(s) || (s.len() == 7 && day(&format!("{s}-01"))))
            && match &self.valid_window {
                Some((from, until)) => day(from) && day(until) && from <= until,
                None => self.kind != DistilledKind::Foresight,
            }
    }
}

impl Draft {
    /// A fixed-position wire tuple. Translate its request-wide citations to this
    /// window's own line numbers before allowing normal provenance validation.
    pub(super) fn from_tuple(
        value: &serde_json::Value,
        offset: usize,
        count: usize,
    ) -> Option<Self> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Dates {
            Event(String),
            Limited((String, String, String, String)),
        }
        let (refs, kind, domain, body, topics, dates): (
            Vec<usize>,
            DistilledKind,
            FacetDomain,
            String,
            Vec<String>,
            Option<Dates>,
        ) = serde_json::from_value(value.clone()).ok()?;
        let (event_date, valid_from, valid_until, limit_quote) = match dates {
            None => Default::default(),
            Some(Dates::Event(day)) => (day, String::new(), String::new(), String::new()),
            Some(Dates::Limited(window)) => window,
        };
        let sources = refs
            .into_iter()
            .map(|id| id.checked_sub(offset).filter(|id| (1..=count).contains(id)))
            .collect::<Option<_>>()?;
        Some(Self {
            kind,
            domain,
            body,
            topics,
            sources,
            event_date,
            valid_from,
            valid_until,
            limit_quote,
        })
    }

    pub(super) fn ground(
        self,
        lines: &[Line<'_>],
        revision: u64,
    ) -> Option<(String, DistilledMeta)> {
        let body = self.body.trim();
        if body.is_empty()
            || ["user", "assistant", "speaker", "用户", "助手"]
                .iter()
                .any(|r| body.eq_ignore_ascii_case(r))
            || body.chars().count() > 240
            || !(1..=6).contains(&self.sources.len())
        {
            return None;
        }
        let mut sources = Vec::new();
        let mut cited = Vec::new();
        let mut source_days = Vec::new();
        for line in self.sources {
            let excerpt = lines.get(line.checked_sub(1)?)?;
            let m = &excerpt.record.memory;
            cited.push(excerpt.text);
            cited.extend(excerpt.tail);
            if !sources.iter().any(|(_, id)| id == &m.id) {
                sources.push((m.key.clone(), m.id.clone()));
                source_days.push(m.session_day().map(|d| d.to_julian_day()));
            }
        }
        let event_date = match self.event_date.as_str() {
            "" => None,
            s if day(s) || (s.len() == 7 && day(&format!("{s}-01"))) => Some(s.to_owned()),
            _ => return None,
        };
        let valid_window = if self.valid_from.is_empty()
            && self.valid_until.is_empty()
            && self.limit_quote.is_empty()
            && self.kind != DistilledKind::Foresight
        {
            None
        } else if day(&self.valid_from)
            && day(&self.valid_until)
            && self.valid_from <= self.valid_until
            && !self.limit_quote.trim().is_empty()
            && cited.iter().any(|text| text.contains(&self.limit_quote))
        {
            Some((self.valid_from, self.valid_until))
        } else {
            return None;
        };
        if self.topics.len() > 6
            || self
                .topics
                .iter()
                .any(|s| s.trim().is_empty() || s.chars().count() > 64)
        {
            return None;
        }
        Some((
            body.into(),
            DistilledMeta {
                kind: self.kind,
                domain: if self.domain == FacetDomain::Other {
                    FacetDomain::from_topics(&self.topics)
                } else {
                    self.domain
                },
                event_date,
                valid_window,
                entities: crate::retrieval::context::entities(body)
                    .into_iter()
                    .filter(|name| cited.iter().any(|q| q.contains(name.as_str())))
                    .collect(),
                topics: self.topics,
                source_ids: sources,
                source_days,
                through_revision: revision,
            },
        ))
    }
}

#[derive(Clone)]
struct Summary {
    row_bound: Option<usize>,
    record: Record,
    meta: DistilledMeta,
}

impl Summary {
    // The sidecar stores the maximum explicit timestamp. Other sources may
    // only carry dates, including summaries created by earlier versions.
    fn latest_source_ms(&self) -> Option<i64> {
        let timestamp = self
            .record
            .memory
            .meta
            .as_ref()
            .and_then(|m| m.timestamp_ms);
        let day = self
            .meta
            .source_days
            .iter()
            .flatten()
            .max()
            .and_then(|&d| super::Date::from_julian_day(d).ok())
            .map(|d| d.midnight().assume_utc().unix_timestamp() * 1000);
        timestamp.max(day)
    }
}

#[derive(Clone, Default)]
pub(super) struct Snapshot {
    tokenizer: Option<super::yuanbao::CardTokenizer>,
    pub through_revision: u64,
    pub atoms: atom_index::AtomIndex,
    index: Arc<RetrievalIndex>,
    base: Arc<ScannBase>,
    entries: im::HashMap<String, Arc<Summary>>,
    latest_sources: im::OrdSet<(i64, String)>,
    calendar: Calendar,
    by_domain: im::HashMap<FacetDomain, im::OrdSet<String>>,
    by_topic: im::HashMap<String, im::OrdSet<String>>,
    by_entity: im::HashMap<String, im::OrdSet<String>>,
    by_event_domain: im::HashMap<FacetDomain, im::OrdSet<String>>,
}

// Cover an inclusive interval with disjoint nodes of a binary day tree. A point
// lookup visits one root path, independently of the number of expired plans.
#[derive(Clone, Default)]
struct Calendar(im::HashMap<u64, im::OrdSet<String>>);

impl Calendar {
    fn leaf(day: super::Date) -> u64 {
        (1u64 << 32) + (i64::from(day.to_julian_day()) - i64::from(i32::MIN)) as u64
    }
    fn update(&mut self, id: &str, from: &str, until: &str, insert: bool) {
        let (Some(from), Some(until)) = (session_date(from), session_date(until)) else {
            return;
        };
        let (mut left, mut right) = (Self::leaf(from), Self::leaf(until) + 1);
        let mut visit = |node| {
            if insert {
                self.0.entry(node).or_default().insert(id.to_owned());
            } else if let Some(ids) = self.0.get_mut(&node) {
                ids.remove(id);
                if ids.is_empty() {
                    self.0.remove(&node);
                }
            }
        };
        while left < right {
            if left % 2 == 1 {
                visit(left);
                left += 1;
            }
            if right % 2 == 1 {
                right -= 1;
                visit(right);
            }
            left /= 2;
            right /= 2;
        }
    }
    fn supplement(&self, date: super::Date, ids: &mut Vec<String>, visible: impl Fn(&str) -> bool) {
        let limit = ids.len() + 4;
        let mut node = Self::leaf(date);
        while node > 0 {
            if let Some(active) = self.0.get(&node) {
                for id in active {
                    if !ids.contains(id) && visible(id) {
                        ids.push(id.clone());
                    }
                    if ids.len() == limit {
                        return;
                    }
                }
            }
            node /= 2;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Stage {
    First,
    FollowUp,
}

#[derive(Default)]
struct SideRecall {
    top: Vec<String>,
    aspects: Vec<Vec<String>>,
}

impl Snapshot {
    fn insert(&mut self, mut summary: Summary) {
        if let Some(tok) = &self.tokenizer {
            summary.row_bound = tok.row_bound(&summary.record.memory.body);
        }
        let id = summary.record.memory.id.clone();
        if let Some(ms) = summary.latest_source_ms() {
            self.latest_sources.insert((ms, id.clone()));
        }
        if summary.meta.kind == DistilledKind::Foresight
            && let Some((start, until)) = &summary.meta.valid_window
        {
            self.calendar.update(&id, start, until, true);
        }
        self.index_facets(&summary, true);
        self.entries.insert(id, Arc::new(summary));
    }

    fn remove(&mut self, id: &str) {
        if let Some(s) = self.entries.remove(id) {
            if let Some(ms) = s.latest_source_ms() {
                self.latest_sources.remove(&(ms, id.to_owned()));
            }
            if s.meta.kind == DistilledKind::Foresight
                && let Some((start, until)) = &s.meta.valid_window
            {
                self.calendar.update(id, start, until, false);
            }
            self.index_facets(&s, false);
        }
    }

    /// Mask future summaries once on this query's private snapshot, before
    /// either recall channel or the first/follow-up stage spends its quota.
    pub(super) fn restrict_time(&mut self, context: &QueryContext, raw: &RetrievalIndex) {
        let Some(end) = context.cutoff_ms() else {
            return;
        };
        if context.session_dates.is_empty() {
            let Some(first) = end.checked_add(1) else {
                return;
            };
            for (_, id) in self.latest_sources.range((first, String::new())..) {
                Arc::make_mut(&mut self.index).hide(id);
            }
        } else {
            // Host overrides can move even undated or earlier sources past the
            // cutoff, or bring a future source back into the visible set.
            for (id, s) in &self.entries {
                if s.meta
                    .source_ids
                    .iter()
                    .zip(&s.meta.source_days)
                    .any(|((_, source), day)| !visible_source(context, raw, source, *day))
                {
                    Arc::make_mut(&mut self.index).hide(id);
                }
            }
        }
    }

    fn recall(
        &self,
        q: &[Query<'_>],
        library: &ScannLibrary,
        intent: QueryIntent,
        context: &QueryContext,
        stage: Stage,
    ) -> Result<SideRecall> {
        if self.entries.is_empty() {
            return Ok(SideRecall::default());
        }
        let pool = self
            .index
            .candidates_filtered(q, library, &self.base, &context.filter)?;
        let mut ids: Vec<_> = fusion_order(&pool.ids, &pool.lanes)
            .into_iter()
            .map(|i| pool.ids[i].clone())
            .filter(|id| self.entries.contains_key(id))
            .take(match stage {
                Stage::First => 16,
                Stage::FollowUp => 8,
            })
            .collect();
        let question = q[0].text.to_lowercase();
        if stage == Stage::First
            && let Some(date) = context.cutoff_date().filter(|_| {
                intent == QueryIntent::Recommendation
                    || [
                        "current",
                        "today",
                        "upcoming",
                        "planned",
                        "my plans",
                        "recent",
                        "soon",
                        "this month",
                        "this week",
                        "right now",
                        "近期",
                        "最近",
                        "接下来",
                        "本周",
                        "目前",
                        "现在",
                        "计划",
                        "今天",
                    ]
                    .iter()
                    .any(|s| question.contains(s))
            })
        {
            self.calendar.supplement(date, &mut ids, |id| {
                self.index.matches_filter(id, &context.filter)
            });
        }
        let aspects = pool
            .lanes
            .iter()
            .skip(1)
            .map(|lane| {
                fusion_order(&pool.ids, std::slice::from_ref(lane))
                    .into_iter()
                    .map(|i| &pool.ids[i])
                    .filter(|id| {
                        ids.contains(id)
                            && lane
                                .vector
                                .iter()
                                .chain(&lane.keyword)
                                .any(|hit| &hit.id == *id)
                    })
                    .take(4)
                    .cloned()
                    .collect()
            })
            .collect();
        Ok(SideRecall { top: ids, aspects })
    }

    fn expand(
        &self,
        ids: &[String],
        raw: &RetrievalIndex,
        heads: &crate::storage::Heads,
        revision: u64,
        context: &QueryContext,
    ) -> Expansion {
        let mut expansion = Expansion::default();
        let date = context.cutoff_date().map(|d| d.to_string());
        let mut routes = Vec::new();
        for id in ids {
            let s = &self.entries[id];
            if !context.filter.matches(s.record.memory.meta.as_deref()) {
                continue;
            }
            if s.meta.through_revision > revision {
                continue;
            }
            let children: Vec<_> = s
                .meta
                .source_ids
                .iter()
                .zip(&s.meta.source_days)
                .filter(|((key, id), day)| {
                    heads.get(key) == Some(id) && visible_source(context, raw, id, **day)
                })
                .map(|((_, id), _)| id.clone())
                .collect();
            let valid = s.meta.valid_on(date.as_deref());
            // A raw record may legally have any ID, including one used inside the sidecar.
            let stale = s
                .meta
                .source_ids
                .iter()
                .any(|(key, id)| heads.get(key) != Some(id));
            let expired = date.as_ref().is_some_and(|d| {
                s.meta
                    .valid_window
                    .as_ref()
                    .is_some_and(|(_, until)| until < d)
            });
            if stale || expired {
                expansion
                    .repair_ids
                    .extend(s.meta.source_ids.iter().map(|(_, id)| id.clone()));
            }
            let mut route = Vec::new();
            if children.len() == s.meta.source_ids.len() && valid && !raw.contains_id(id) {
                route.push(id.clone());
                expansion.summaries.insert(id.clone(), s.record.clone());
                expansion.groups.insert(id.clone(), children.clone());
            }
            route.extend(children);
            routes.push(route);
        }
        let mut seen = HashSet::new();
        for depth in 0..7 {
            for route in &routes {
                if let Some(id) = route.get(depth)
                    && seen.insert(id.clone())
                {
                    expansion.priority.push(id.clone());
                }
            }
        }
        expansion
    }
}

#[derive(Default)]
pub(super) struct Expansion {
    repair_ids: Vec<String>,
    pub aspect_priority: Vec<Vec<String>>,
    pub priority: Vec<String>,
    pub summaries: HashMap<String, Record>,
    pub groups: HashMap<String, Vec<String>>,
}

// A model is bound to the engine and a record ID fixes the body, role and day.
// Only the preceding anchors can change between snapshots of the same record.
#[derive(Hash, PartialEq, Eq)]
pub(super) struct RecomputeKey {
    id: String,
    anchors: Vec<String>,
}

pub(super) type RecomputeCache = std::sync::Mutex<lru::LruCache<RecomputeKey, Arc<Vec<f32>>>>;

pub(super) struct Recomputer<'a> {
    pub encoder: &'a super::DenseEncoder,
    pub options: super::RecomputeOptions,
    pub cache: Option<&'a RecomputeCache>,
}

impl Recomputer<'_> {
    fn resolve(
        &self,
        raw: &RetrievalIndex,
        source: &SharedStore,
        ids: &[&str],
    ) -> Result<HashMap<String, Arc<Vec<f32>>>> {
        let mut found = HashMap::with_capacity(ids.len());
        let mut missing = Vec::new();
        let mut keys = Vec::new();
        if let Some(cache) = self.cache {
            // Derive keys before locking. A late fill from an old snapshot can
            // coexist with, but never satisfy, a query against corrected turns.
            let requested = ids
                .iter()
                .map(|&id| RecomputeKey {
                    id: id.to_owned(),
                    anchors: raw
                        .context
                        .sessions
                        .context(raw.document_key(id).expect("live vector")),
                })
                .collect::<Vec<_>>();
            let mut guard = cache.lock().unwrap();
            for key in requested {
                if let Some(vec) = guard.get(&key) {
                    found.insert(key.id, Arc::clone(vec));
                } else {
                    missing.push(key.id.clone());
                    keys.push(key);
                }
            }
        } else {
            missing.extend(ids.iter().map(|id| (*id).to_owned()));
        }
        if missing.is_empty() {
            return Ok(found);
        }
        let records = source.recalled_records(&missing)?;
        let mut unique_texts: Vec<String> = Vec::with_capacity(records.len());
        let mut by_text: HashMap<String, usize> = HashMap::with_capacity(records.len());
        let mut positions = Vec::with_capacity(records.len());
        for r in &records {
            let text = raw
                .context
                .sessions
                .format_envelope(&r.memory, |body| self.encoder.index_body(body))?
                .into_owned();
            let pos = match by_text.get(&text) {
                Some(&i) => i,
                None => {
                    let i = unique_texts.len();
                    by_text.insert(text.clone(), i);
                    unique_texts.push(text);
                    i
                }
            };
            positions.push(pos);
        }
        let text_refs: Vec<&str> = unique_texts.iter().map(String::as_str).collect();
        let embedded = self.encoder.embed(&text_refs)?;
        let normalized: Vec<Arc<Vec<f32>>> = embedded
            .into_iter()
            .map(|v| {
                Arc::new(
                    crate::retrieval::normalize(v.into_iter())
                        .expect("encoder produced nonzero vector"),
                )
            })
            .collect();
        for (r, pos) in records.iter().zip(positions) {
            found.insert(r.memory.id.clone(), Arc::clone(&normalized[pos]));
        }
        if let Some(cache) = self.cache {
            let mut guard = cache.lock().unwrap();
            for key in keys {
                if let Some(vector) = found.get(&key.id) {
                    guard.put(key, Arc::clone(vector));
                }
            }
        }
        Ok(found)
    }
}

pub(super) struct ReadSnapshot<'a> {
    pub distiller: Option<&'a Distiller>,
    pub raw: &'a RetrievalIndex,
    pub source: &'a SharedStore,
    pub side: &'a Snapshot,
    pub library: &'a ScannLibrary,
    pub base: &'a ScannBase,
    pub heads: &'a crate::storage::Heads,
    pub source_heads: &'a crate::storage::Heads,
    pub revision: u64,
    pub context: &'a QueryContext,
    pub recomputer: Option<Recomputer<'a>>,
}

pub(super) struct AsOf<'a> {
    raw: &'a RetrievalIndex,
    heads: &'a crate::storage::Heads,
    revision: u64,
    context: &'a QueryContext,
}

impl ReadSnapshot<'_> {
    pub(super) fn as_of(&self) -> AsOf<'_> {
        AsOf {
            raw: self.raw,
            heads: self.source_heads,
            revision: self.revision,
            context: self.context,
        }
    }

    pub(super) fn recall_raw(&self, queries: &[Query<'_>]) -> Result<crate::retrieval::RecallPool> {
        match &self.recomputer {
            Some(recomputer) => self.raw.candidates_with_recompute(
                queries,
                self.library,
                self.base,
                &self.context.filter,
                recomputer.options,
                |ids| recomputer.resolve(self.raw, self.source, ids),
            ),
            None => self
                .raw
                .candidates_filtered(queries, self.library, self.base, &self.context.filter),
        }
    }

    pub fn recall(
        &self,
        queries: &[Query<'_>],
        intent: QueryIntent,
        stage: Stage,
    ) -> Result<(crate::retrieval::RecallPool, Expansion)> {
        if self.side.entries.is_empty() {
            return Ok((self.recall_raw(queries)?, Expansion::default()));
        }
        let (raw, side) = rayon::join(
            || self.recall_raw(queries),
            || {
                self.side
                    .recall(queries, self.library, intent, self.context, stage)
            },
        );
        let side = side?;
        let mut expansion = self.side.expand(
            &side.top,
            self.raw,
            self.source_heads,
            self.revision,
            self.context,
        );
        for aspect in side.aspects {
            let mut priority = Vec::new();
            for id in aspect {
                if let Some(children) = expansion.groups.get(&id) {
                    priority.push(id);
                    priority.extend(children.iter().cloned());
                }
            }
            let mut seen = HashSet::new();
            priority.retain(|id| seen.insert(id.clone()));
            expansion.aspect_priority.push(priority);
        }
        if let Some(d) = self.distiller
            && !expansion.repair_ids.is_empty()
        {
            expansion.repair_ids.sort_unstable();
            expansion.repair_ids.dedup();
            let mut keys = Vec::new();
            let mut retired = Vec::new();
            for id in &expansion.repair_ids {
                if let Some(key) = self.raw.document_key(id) {
                    keys.push(key.to_owned());
                } else {
                    retired.push(id.clone());
                }
            }
            if !retired.is_empty() {
                keys.extend(
                    self.source
                        .recalled_records(&retired)?
                        .iter()
                        .map(|r| r.memory.index_key().into_owned()),
                );
            }
            d.repair(self.revision, &keys);
        }
        Ok((raw?, expansion))
    }

    pub(super) fn neighbors<'a>(&'a self, id: &'a str) -> impl Iterator<Item = &'a str> {
        super::evidence::neighbor_keys(self.raw.key_of(id))
            .filter_map(|key| self.heads.get(&key))
            .filter(|id| self.raw.matches_filter(id, &self.context.filter))
    }

    /// Keep the ID array, record rows and per-channel hits aligned on both
    /// the planned and planner-fallback paths without reordering either.
    pub(super) fn materialize(
        &self,
        pool: &mut crate::retrieval::RecallPool,
        expansion: &Expansion,
    ) -> Result<Vec<Record>> {
        let records = self.records(&pool.ids, expansion)?;
        if records.len() != pool.ids.len() {
            let live: HashSet<_> = records.iter().map(|r| r.memory.id.as_str()).collect();
            pool.ids.retain(|id| live.contains(id.as_str()));
            for lane in &mut pool.lanes {
                lane.vector.retain(|hit| live.contains(hit.id.as_str()));
                lane.keyword.retain(|hit| live.contains(hit.id.as_str()));
            }
        }
        Ok(records)
    }

    /// Resolve immutable IDs at the pinned snapshot and exclude future sessions from every lane.
    pub fn records(&self, ids: &[String], expansion: &Expansion) -> Result<Vec<Record>> {
        if expansion.summaries.is_empty() {
            let mut raw = self.source.recalled_records(ids)?;
            raw.retain(|r| self.context.visible(r));
            return Ok(raw);
        }
        let raw: Vec<_> = ids
            .iter()
            .filter(|id| !expansion.summaries.contains_key(*id))
            .cloned()
            .collect();
        let mut originals = self.source.recalled_records(&raw)?.into_iter();
        Ok(ids
            .iter()
            .filter_map(|id| {
                if let Some(s) = expansion.summaries.get(id) {
                    return Some(s.clone());
                }
                originals.next().filter(|r| self.context.visible(r))
            })
            .collect())
    }
}

#[cfg(test)]
mod tests;
