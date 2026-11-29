//! At most one evidence-conditioned search, against the original read snapshot.
use super::*;
use crate::retrieval::RecallPool;

pub(super) fn structural_hint(q: &str) -> bool {
    let lower = q.to_lowercase();
    [
        "the person who",
        "the colleague who",
        " who introduced",
        "who recommended",
        "my sister",
        "my brother",
        "before i moved",
        "after i moved",
        "的同事",
        "介绍我",
        "推荐给我",
        "我姐",
        "我哥",
        "搬进",
        "搬家之前",
    ]
    .iter()
    .any(|s| lower.contains(s))
}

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

/// Give the planner the ranked anchor and the live originals behind a matched card.
pub(super) fn snippets(
    order: &[usize],
    records: &[Record],
    documents: &[String],
    proof: &[String],
    context: &QueryContext,
) -> Vec<String> {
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
            let body = documents[i].strip_prefix(&header).unwrap_or(&documents[i]);
            let mut text = snippet(body);
            if let Some(date) = context.date_of(&records[i]) {
                text.push_str(&format!("\n[Session date: {date}]"));
            }
            text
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
        evidence: &[String],
        question: &str,
    ) -> Option<Self> {
        if reply["status"] != "need_hop2" {
            return None;
        }
        let corpus = evidence.join("\n").to_lowercase();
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
            .filter(|s| corpus.contains(&s.to_lowercase()))
            .collect();
        let raw = reply["anchor"].as_str()?.trim();
        let anchor = if !raw.is_empty()
            && raw.chars().count() <= 120
            && corpus.contains(&raw.to_lowercase())
        {
            raw
        } else {
            keywords.first()?
        };
        let mut queries = strings("queries", 2);
        if question.to_lowercase().contains(&anchor.to_lowercase()) {
            let normalize = |s: &str| {
                s.trim()
                    .trim_end_matches(['?', '？', '.', '。'])
                    .to_lowercase()
            };
            let asked = normalize(question);
            queries.retain(|q| normalize(q) != asked);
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
        direct[top] >= 0. && aspects.iter().all(|a| a[top] >= 0.)
    };
    (structural && !covered)
        || (-1.5..3.0).contains(&best)
        || (aspects.iter().any(|a| max(a) >= 2.) && aspects.iter().any(|a| max(a) < 0.))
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
    pub scoring: Duration,
    pub pairs: usize,
}

pub(super) struct HopSearch<'a> {
    pub store: &'a QwenStore,
    pub read: &'a distilled::ReadSnapshot<'a>,
    pub intent: QueryIntent,
}
impl HopSearch<'_> {
    pub fn run(&self, asked: &str, follow: FollowUp, original: &[Record]) -> Result<Increment> {
        let mut out = Increment {
            queries: follow
                .queries
                .iter()
                .map(|q| format!("{q} [Known clue: {}]", follow.anchor))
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
            },
            expansion,
        ) = self
            .read
            .recall(&qs, None, self.intent, distilled::Stage::FollowUp)?;
        let old: std::collections::HashSet<_> =
            original.iter().map(|r| r.memory.id.as_str()).collect();
        // Admit complete groups. An original already scored in hop one costs no new pair.
        let budget = if self.store.models.yuanbao {
            self.store.models.main_limit.min(24)
        } else {
            48
        };
        let mut selected = Vec::new();
        let mut seen = old.clone();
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
                if seen.insert(member) {
                    selected.push(member.clone());
                }
            }
        }
        let mut raw_ids = Vec::new();
        for (rank, i) in fusion_order(&ids, &lanes).into_iter().enumerate() {
            let id = &ids[i];
            if seen.insert(id) {
                raw_ids.push(id.clone());
            }
            if rank < 8 {
                for key in evidence::neighbor_keys(self.read.raw.key_of(id)) {
                    if let Some(neighbor) = self.read.heads.get(&key)
                        && seen.insert(neighbor)
                    {
                        raw_ids.push(neighbor.clone());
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
            if old.contains(id.as_str()) || out.records.iter().any(|r| r.memory.id == id) {
                out.groups.insert(id, children);
            }
        }
        out.vector = vector_time;
        out.lanes = lanes;
        out.recall = start.elapsed();
        let decorate = |r: &Record| {
            if out.groups.contains_key(&r.memory.id) {
                return evidence::summary_document(r);
            }
            let text = self.read.context.document(r);
            if evidence::acknowledgement(&r.memory.body) {
                return text;
            }
            let names = self.read.raw.context.sessions.context(&r.memory.key);
            if names.is_empty() {
                text
            } else {
                format!("[Session context: {}]\n{text}", names.join(", "))
            }
        };
        let delta: Vec<_> = out.records.iter().map(decorate).collect();
        let questions: Vec<_> = out
            .queries
            .iter()
            .map(|q| self.read.context.query(q))
            .collect();
        let mut pairs: Vec<_> = delta.iter().map(|d| (asked, d.as_str())).collect();
        for q in &questions {
            pairs.extend(delta.iter().map(|d| (q.as_str(), d.as_str())));
        }
        let mut scores =
            self.store
                .models
                .reranker
                .score_timed(&pairs, &mut out.scoring, &mut out.pairs)?;
        let aspect_scores = scores.split_off(delta.len());
        out.direct = scores;
        let per_query = delta.len();
        for (i, _) in questions.iter().enumerate() {
            let scores = &aspect_scores[i * per_query..(i + 1) * per_query];
            let mut aligned = vec![f32::NEG_INFINITY; original.len()];
            aligned.extend_from_slice(&scores[..delta.len()]);
            out.aspects.push(aligned);
        }
        Ok(out)
    }
}

/// Pin the original bridge and the best positively supported distinct target.
pub(super) fn pin(order: &mut [usize], anchor: usize, aspects: &[Vec<f32>]) -> Option<usize> {
    let target = order
        .iter()
        .copied()
        .filter(|&i| i != anchor)
        .map(|i| {
            (
                i,
                aspects
                    .iter()
                    .map(|a| a[i])
                    .fold(f32::NEG_INFINITY, f32::max),
            )
        })
        .filter(|(_, s)| *s >= 0.)
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i)?;
    for (pos, id) in [anchor, target].into_iter().enumerate() {
        let at = order.iter().position(|i| *i == id).unwrap();
        order[pos..=at].rotate_right(1);
    }
    Some(target)
}
