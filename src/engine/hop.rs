//! Evidence-conditioned searches share the original read snapshot.
use super::*;
use crate::retrieval::RecallPool;

// Keep both the original and its closing/adjacent evidence within the 2B context.
pub(super) fn snippet(text: &str) -> String {
    if text.len() <= 1024 {
        return text.to_owned();
    }
    let mut head = 720;
    while !text.is_char_boundary(head) {
        head -= 1;
    }
    let mut tail = text.len() - 296;
    while !text.is_char_boundary(tail) {
        tail += 1;
    }
    format!("{} … {}", &text[..head], &text[tail..])
}

#[derive(serde::Serialize)]
struct QuotedTurn {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    text: String,
}

#[derive(serde::Serialize)]
pub(super) struct Evidence {
    turns: Vec<QuotedTurn>,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_date: Option<String>,
}

impl Evidence {
    pub(super) fn new(body: &str, date: Option<Date>) -> Self {
        let mut turns: Vec<QuotedTurn> = Vec::new();
        for line in snippet(body).split('\n') {
            let adjacent = line.strip_prefix("Adjacent turn: ");
            let (role, text) = evidence::role_body(adjacent.unwrap_or(line));
            if role.is_none()
                && adjacent.is_none()
                && let Some(turn) = turns.last_mut()
            {
                turn.text.push('\n');
                turn.text.push_str(text);
            } else {
                turns.push(QuotedTurn {
                    role,
                    text: text.to_owned(),
                });
            }
        }
        Self {
            turns,
            session_date: date.map(|d| d.to_string()),
        }
    }
}

/// Give the planner the ranked anchor and the live originals behind a matched card.
pub(super) fn snippets<'a>(
    order: &[usize],
    records: &[Record],
    document: impl Fn(usize) -> std::borrow::Cow<'a, str>,
    proof: &[String],
    context: &QueryContext,
) -> Vec<Evidence> {
    let mut indices = Vec::with_capacity(4);
    let limit = if proof.is_empty() { 3 } else { 4 };
    let sources = proof
        .iter()
        .filter_map(|id| records.iter().position(|r| r.memory.id == *id));
    for i in order
        .first()
        .copied()
        .into_iter()
        .chain(sources)
        .chain(order.iter().copied())
    {
        if !indices.contains(&i) {
            indices.push(i);
            if indices.len() == limit {
                break;
            }
        }
    }
    indices
        .into_iter()
        .map(|i| {
            let header = context.header(&records[i]);
            let text = document(i);
            let body = text.strip_prefix(&header).unwrap_or(&text);
            Evidence::new(body, context.date_of(&records[i]))
        })
        .collect()
}

pub(super) struct FollowUp {
    pub anchor: String,
    pub queries: Vec<String>,
    pub keywords: Vec<String>,
}
impl FollowUp {
    pub fn grounded(
        reply: &serde_json::Value,
        evidence: &[Evidence],
        question: &str,
        bridge_needed: bool,
    ) -> Option<Self> {
        if reply["status"] != "need_hop2" {
            return None;
        }
        let corpus: Vec<_> = evidence
            .iter()
            .flat_map(|e| {
                e.turns
                    .iter()
                    .map(|t| t.text.as_str())
                    .chain(e.session_date.as_deref())
            })
            .map(str::to_lowercase)
            .collect();
        let grounded = |term: &str| {
            let label = term.trim_matches(|c: char| !c.is_alphanumeric());
            !label.is_empty()
                && evidence::role_label(label).is_none()
                && corpus
                    .iter()
                    .any(|text| text.contains(&term.to_lowercase()))
        };
        let strings = |key: &str, limit: usize| {
            let mut result = Vec::<String>::new();
            for s in reply[key]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_str())
                .map(str::trim)
            {
                if !s.is_empty()
                    && s.chars().count() <= 240
                    && !result.iter().any(|x| x.eq_ignore_ascii_case(s))
                {
                    result.push(s.to_owned());
                    if result.len() == limit {
                        break;
                    }
                }
            }
            result
        };
        let keywords: Vec<_> = strings("keywords", 4)
            .into_iter()
            .filter(|s| grounded(s))
            .collect();
        let raw = reply["anchor"].as_str()?.trim();
        if evidence::role_label(raw.trim_matches(|c: char| !c.is_alphanumeric())).is_some() {
            return None;
        }
        let anchor = if !raw.is_empty() && raw.chars().count() <= 120 && grounded(raw) {
            raw
        } else {
            keywords.first()?
        };
        let mut queries = strings("queries", 2);
        let normalize = |s: &str| {
            s.trim()
                .trim_end_matches(['?', '？', '.', '。'])
                .to_lowercase()
        };
        let asked = normalize(question);
        queries.retain(|q| normalize(q) != asked);
        if !bridge_needed && first_person(question) {
            queries.retain(|q| first_person(q));
        }
        if queries.is_empty() || keywords.is_empty() {
            return None;
        }
        Some(Self {
            anchor: anchor.into(),
            queries,
            keywords,
        })
    }
}

fn first_person(text: &str) -> bool {
    let q = crate::retrieval::normalized_text(text);
    q.contains('我')
        || q.split(|c: char| !c.is_alphanumeric()).any(|w| {
            matches!(
                w,
                "i" | "my" | "me" | "mine" | "myself" | "we" | "us" | "our" | "ours"
            )
        })
}

pub(super) fn needed(
    intent: QueryIntent,
    structural: bool,
    top: usize,
    direct: &[f32],
    aspects: &[Vec<f32>],
    keywords: &[String],
    body: &str,
) -> bool {
    if intent == QueryIntent::Inventory {
        return false;
    }
    let max = |v: &[f32]| v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let best = max(direct);
    let covered = if aspects.is_empty() {
        let body = body.to_lowercase();
        direct[top] >= 3.
            && !keywords.is_empty()
            && keywords.iter().all(|w| body.contains(&w.to_lowercase()))
    } else {
        // Independent operands can be answered by different records.
        aspects.iter().all(|a| max(a) >= 2.)
    };
    !covered
        && (structural
            || (-1.5..3.0).contains(&best)
            || (aspects.iter().any(|a| max(a) >= 2.) && aspects.iter().any(|a| max(a) < 0.)))
}

#[derive(Default)]
pub(super) struct Increment {
    pub records: Vec<Record>,
    pub groups: HashMap<String, Vec<String>>,
    pub direct: Vec<f32>,
    pub aspects: Vec<Vec<f32>>,
    pub queries: Vec<String>,
    pub lanes: Vec<VariantRecall>,
    pub encode: Duration,
    pub recall: Duration,
    pub vector: Duration,
    pub recomputed_vectors: usize,
    pub recompute_time: Duration,
    pub scoring: super::ScoreStats,
}

pub(super) struct HopSearch<'a> {
    pub store: &'a MemoryEngine,
    pub read: &'a distilled::ReadSnapshot<'a>,
    pub intent: QueryIntent,
}
impl HopSearch<'_> {
    pub fn run(
        &self,
        asked: &str,
        follow: FollowUp,
        original: &[Record],
        memo: &mut scorer::ScoreMemo,
    ) -> Result<Increment> {
        let mut out = Increment {
            queries: follow
                .queries
                .iter()
                .map(|q| {
                    if q.to_lowercase().contains(&follow.anchor.to_lowercase())
                        || !follow.anchor.chars().any(char::is_alphabetic)
                    {
                        q.clone()
                    } else {
                        format!("{q} [Known clue: {}]", follow.anchor)
                    }
                })
                .collect(),
            ..Default::default()
        };
        let start = Instant::now();
        let vectors = self.store.models.encoder.embed_queries(&out.queries)?;
        out.encode = start.elapsed();
        let start = Instant::now();
        let lexical: Vec<_> = out
            .queries
            .iter()
            .map(|q| format!("{q} {}", follow.keywords.join(" ")))
            .collect();
        let qs: Vec<_> = lexical
            .iter()
            .zip(&vectors)
            .map(|(q, v)| Query {
                text: q,
                embedding: Some(v),
            })
            .collect();
        let (
            RecallPool {
                ids,
                lanes,
                vector_time,
                recomputed_vectors,
                recompute_time,
            },
            expansion,
        ) = self
            .read
            .recall(&qs, self.intent, distilled::Stage::FollowUp)?;
        let old: HashMap<_, _> = original
            .iter()
            .enumerate()
            .map(|(i, r)| (r.memory.id.as_str(), i))
            .collect();
        // A previously recalled original can answer a new follow-up. Reuse its whole-question score.
        let budget = if self.store.models.yuanbao {
            self.store.models.main_budget.initial.min(24)
        } else {
            48
        };
        let mut selected = Vec::new();
        let mut seen = std::collections::HashSet::<&str>::new();
        for id in &expansion.priority {
            let mut group = vec![id];
            if let Some(children) = expansion.groups.get(id) {
                group.extend(children);
            }
            let cost = group
                .iter()
                .filter(|id| !seen.contains(id.as_str()))
                .count();
            if selected.len() + cost > budget * 2 / 3 {
                continue;
            }
            for member in group {
                if seen.insert(member.as_str()) {
                    selected.push(member.clone());
                }
            }
        }
        let mut raw_ids = Vec::new();
        for (rank, i) in fusion_order(&ids, &lanes).into_iter().enumerate() {
            let id = &ids[i];
            if seen.insert(id.as_str()) {
                raw_ids.push(id.clone());
            }
            if rank < 8 {
                for key in evidence::neighbor_keys(self.read.raw.key_of(id)) {
                    if let Some(neighbor) = self.read.heads.get(&key)
                        && seen.insert(neighbor)
                    {
                        raw_ids.push(neighbor.to_owned());
                    }
                }
            }
        }
        out.records = self.read.records(&selected, &expansion)?;
        let capacity = budget - out.records.len();
        for chunk in raw_ids.chunks(capacity.max(1)) {
            if out.records.len() == budget {
                break;
            }
            out.records.extend(
                self.read
                    .records(chunk, &expansion)?
                    .into_iter()
                    .take(budget - out.records.len()),
            );
        }
        for (id, children) in expansion.groups {
            if old.contains_key(id.as_str()) || out.records.iter().any(|r| r.memory.id == id) {
                out.groups.insert(id, children);
            }
        }
        out.vector = vector_time;
        out.recomputed_vectors = recomputed_vectors;
        out.recompute_time = recompute_time;
        out.lanes = lanes;
        out.recall = start.elapsed();
        let mut keys = Vec::with_capacity(out.records.len());
        let mut docs = Vec::with_capacity(out.records.len());
        for r in &out.records {
            if out.groups.contains_key(&r.memory.id) {
                keys.push(None);
                docs.push(evidence::summary_document(r));
                continue;
            }
            let mut text = self.read.context.document(r);
            let names = if evidence::acknowledgement(&r.memory.body) {
                Vec::new()
            } else {
                self.read
                    .raw
                    .context
                    .sessions
                    .context(&r.memory.index_key())
            };
            if !names.is_empty() {
                text = format!("[Session context: {}]\n{text}", names.join(", "));
            }
            keys.push(yuanbao::DocKey::for_hop(self.read.context, r, names));
            docs.push(text);
        }
        let mut new = Vec::new();
        let mut destinations = Vec::new();
        for (i, record) in out.records.iter().enumerate() {
            destinations.push(
                old.get(record.memory.id.as_str())
                    .copied()
                    .unwrap_or_else(|| {
                        new.push(i);
                        original.len() + new.len() - 1
                    }),
            );
        }
        let questions: Vec<_> = out
            .queries
            .iter()
            .map(|q| self.read.context.query(q))
            .collect();
        let mut pairs: Vec<_> = new.iter().map(|&i| (asked, i)).collect();
        for q in &questions {
            pairs.extend((0..docs.len()).map(|i| (q.as_str(), i)));
        }
        let mut scores = self.store.models.reranker.score_timed(
            &pairs,
            |i| docs[i].as_str(),
            Some((&self.store.token_cache, &keys)),
            &follow.keywords,
            &mut out.scoring,
            memo,
        )?;
        let aspect_scores = scores.split_off(new.len());
        out.direct = scores;
        for scores in aspect_scores.chunks(docs.len().max(1)) {
            let mut aligned = vec![f32::NEG_INFINITY; original.len() + new.len()];
            for (&i, &s) in destinations.iter().zip(scores) {
                aligned[i] = s;
            }
            out.aspects.push(aligned);
        }
        out.records
            .retain(|r| !old.contains_key(r.memory.id.as_str()));
        Ok(out)
    }
}

/// Pin the original bridge and the best positively supported distinct target.
pub(super) fn pin(order: &mut [usize], chain: &[usize], aspects: &[Vec<f32>]) -> Option<usize> {
    let anchor = *chain.last()?;
    let target = order
        .iter()
        .copied()
        .filter(|i| !chain.contains(i))
        .map(|i| {
            (
                i,
                aspects
                    .iter()
                    .map(|a| a[i])
                    .fold(f32::NEG_INFINITY, f32::max),
            )
        })
        .filter(|(_, s)| *s > 0.)
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i)?;
    for (pos, id) in [anchor, target].into_iter().enumerate() {
        let at = order.iter().position(|i| *i == id).unwrap();
        order[pos..=at].rotate_right(1);
    }
    Some(target)
}
