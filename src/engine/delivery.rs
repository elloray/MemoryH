//! Assemble reader evidence from the query's pinned head IDs after ranking.
use super::{QueryContext, evidence, yuanbao};
use crate::{Record, Result};
use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};

#[derive(Debug, serde::Serialize)]
pub struct DeliveryBlock {
    pub text: String,
    pub anchor_ids: Vec<String>,
    pub source_ids: Vec<String>,
    /// Original IDs for each chronological row of a delivered rollup.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line_sources: Option<Vec<Vec<String>>>,
}

pub(super) struct Delivery<'a> {
    pub core_anchors: usize,
    pub heads: &'a crate::storage::Heads,
    pub source_heads: &'a crate::storage::Heads,
    pub context: &'a QueryContext,
    pub sources: &'a HashMap<String, Vec<String>>,
    pub budget: usize,
    pub tokenizer: Option<&'a yuanbao::CardTokenizer>,
}

#[derive(Default)]
struct Draft<'a> {
    rows: Vec<(&'a Record, Cow<'a, str>)>,
    anchors: Vec<String>,
    text: String,
    cost: usize,
    first_rank: Option<usize>,
}

impl Delivery<'_> {
    fn measure(&self, text: &str) -> Result<usize> {
        self.tokenizer
            .map_or_else(|| Ok(text.len()), |t| t.reader_length(text))
    }

    fn excerpt<'a>(
        &self,
        body: &'a str,
        terms: &HashMap<String, u32>,
        cap: usize,
    ) -> Result<Cow<'a, str>> {
        if let Some(t) = self.tokenizer {
            return Ok(t.reader_excerpt(body, terms, cap)?.into());
        }
        // Without a reader tokenizer the existing budget is in UTF-8 bytes.
        let width = cap.saturating_sub(6);
        let floor = |i: usize| {
            (i.saturating_sub(3)..=i)
                .rev()
                .find(|&j| body.is_char_boundary(j))
                .unwrap()
        };
        let head = floor((width / 3).min(48));
        let hit = crate::retrieval::tokenize(body)
            .into_iter()
            .filter_map(|word| {
                let weight = terms.get(crate::retrieval::normalized_text(word).as_ref())?;
                let pos = word.as_ptr() as usize - body.as_ptr() as usize;
                Some((*weight, std::cmp::Reverse(pos)))
            })
            .max()
            .map_or(0, |(_, pos)| pos.0);
        if hit < width {
            return Ok(format!("{}…", &body[..floor(width)]).into());
        }
        let span = width - head;
        let start = floor(hit.saturating_sub(span / 2).min(body.len() - span));
        let end = floor((start + span).min(body.len()));
        Ok(format!("{}…{}…", &body[..head], &body[start..end]).into())
    }

    pub fn build(
        &self,
        records: &[Record],
        selected: &[usize],
        read: impl FnOnce(&[String]) -> Result<Vec<Record>>,
        query: &str,
        keywords: &[String],
    ) -> Result<Vec<DeliveryBlock>> {
        let mut known: HashMap<_, _> = records.iter().map(|r| (r.memory.id.as_str(), r)).collect();
        let live = |r: &Record| {
            self.context.visible(r)
                && (self.sources.contains_key(&r.memory.id)
                    || self.source_heads.get(&r.memory.key) == Some(&r.memory.id))
        };
        let selected: Vec<_> = selected
            .iter()
            .copied()
            .filter(|&i| live(&records[i]))
            .collect();
        let mut openers = vec![None; selected.len()];
        let neighborhoods: Vec<Vec<&str>> = selected
            .iter()
            .enumerate()
            .map(|(rank, &i)| {
                let m = &records[i].memory;
                if self.sources.contains_key(&m.id) {
                    return vec![];
                }
                let key = m.index_key();
                if let Some((session, n, width)) = evidence::turn(&key)
                    && n >= 4
                {
                    openers[rank] = self.heads.get(&format!("{session}{:0width$}", 0));
                }
                evidence::offset_keys(&key, evidence::DELIVERY_OFFSETS)
                    .filter_map(|key| self.heads.get(&key))
                    .collect()
            })
            .collect();
        let missing: BTreeSet<_> = neighborhoods
            .iter()
            .flatten()
            .copied()
            .chain(openers.iter().flatten().copied())
            .filter(|id| !known.contains_key(*id))
            .map(str::to_owned)
            .collect();
        let cold = if missing.is_empty() {
            vec![]
        } else {
            read(&missing.into_iter().collect::<Vec<_>>())?
        };
        known.extend(cold.iter().map(|r| (r.memory.id.as_str(), r)));
        // Give overlapping visible windows one block, in best-anchor order.
        let mut owners = HashMap::new();
        let mut parent: Vec<_> = (0..selected.len()).collect();
        fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for (rank, &index) in selected.iter().enumerate() {
            for id in std::iter::once(records[index].memory.id.as_str())
                .chain(neighborhoods[rank].iter().copied())
            {
                if !known.get(id).is_some_and(|r| self.context.visible(r)) {
                    continue;
                }
                if let Some(other) = owners.insert(id, rank) {
                    let a = root(&mut parent, other);
                    let b = root(&mut parent, rank);
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
        let groups: Vec<_> = (0..selected.len()).map(|i| root(&mut parent, i)).collect();
        let anchors: HashSet<_> = selected
            .iter()
            .map(|&i| records[i].memory.id.as_str())
            .collect();
        let terms = yuanbao::query_terms(query, keywords);
        let bodies: Vec<_> = selected
            .iter()
            .map(|&i| records[i].memory.evidence_body())
            .collect();
        let lengths = bodies
            .iter()
            .map(|b| self.measure(b))
            .collect::<Result<Vec<_>>>()?;
        // Price the complete set of anchors before spending anything on context.
        // If their shared soft cap still overflows, shrink it and price the actual
        // rendered blocks again, including separators, dates and provenance IDs.
        let mut cap = if selected.len() == 1 {
            lengths[0].max(240)
        } else {
            240
        };
        let (mut drafts, mut remaining) = loop {
            let mut drafts: Vec<Draft> = (0..selected.len()).map(|_| Draft::default()).collect();
            let mut spent: usize = 0;
            for (rank, &i) in selected.iter().enumerate() {
                let row = &records[i];
                let m = &row.memory;
                let body = if lengths[rank] > cap && !self.sources.contains_key(&m.id) {
                    self.excerpt(&bodies[rank], &terms, cap)?
                } else {
                    Cow::Borrowed(bodies[rank].as_ref())
                };
                let d = &mut drafts[groups[rank]];
                let pos = insert(d, row, body);
                let (text, cost) = self.price(d, &anchors)?;
                let total = spent - d.cost + cost;
                if cap == 16 && total > self.budget {
                    d.rows.remove(pos);
                    continue;
                }
                spent = total;
                d.text = text;
                d.cost = cost;
                d.first_rank.get_or_insert(rank);
                d.anchors.push(m.id.clone());
            }
            if spent <= self.budget {
                break (drafts, self.budget - spent);
            }
            cap = (cap.saturating_mul(self.budget) / spent)
                .min(cap.saturating_sub(cap.div_ceil(8)))
                .max(16);
        };

        // A gap of at most three missing turns fits in the union of two ±2 windows.
        let mut extents = HashMap::<String, Vec<u64>>::new();
        for &i in &selected {
            if let Some((session, n, _)) = evidence::turn(&records[i].memory.index_key()) {
                extents.entry(session.to_owned()).or_default().push(n);
            }
        }
        for turns in extents.values_mut() {
            turns.sort_unstable();
        }
        let mut candidates = Vec::new();
        let mut costs = HashMap::new();
        for (rank, neighbors) in neighborhoods.iter().enumerate() {
            if !drafts[groups[rank]]
                .anchors
                .contains(&records[selected[rank]].memory.id)
            {
                continue;
            }
            for (offset, &id) in neighbors.iter().chain(openers[rank].iter()).enumerate() {
                let Some(&row) = known.get(id) else {
                    continue;
                };
                if anchors.contains(id) || !live(row) {
                    continue;
                }
                let cost = match costs.entry(id) {
                    std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        *e.insert(self.measure(&row.memory.evidence_body())?)
                    }
                };
                let key = row.memory.index_key();
                let (session, n, _) = evidence::turn(&key).unwrap();
                let turns = &extents[session];
                let at = turns.partition_point(|&t| t < n);
                let bridge = at > 0 && at < turns.len() && turns[at] - turns[at - 1] <= 4;
                let opener = offset == neighbors.len();
                let role = evidence::record_role(row);
                if opener && (cost > 160 || matches!(role, Some("assistant" | "system"))) {
                    continue;
                }
                let tier = match (cost <= 160, bridge, opener) {
                    (true, _, true) if rank < self.core_anchors => 0,
                    (true, true, _) => 0,
                    (true, false, false) => 1,
                    (true, false, true) => 2,
                    _ => 3,
                };
                candidates.push(((tier, rank, offset), row));
            }
        }
        candidates.sort_by_key(|(priority, _)| *priority);
        let mut seen = HashSet::new();
        for ((_, rank, _), row) in candidates {
            if !seen.insert(&row.memory.id) {
                continue;
            }
            let d = &mut drafts[groups[rank]];
            let pos = insert(d, row, row.memory.evidence_body());
            let (text, cost) = self.price(d, &anchors)?;
            if cost > remaining + d.cost {
                d.rows.remove(pos);
                continue;
            }
            remaining = remaining + d.cost - cost;
            d.cost = cost;
            d.text = text;
        }
        // Restore verbatim anchors when the remaining space can pay for them.
        for (rank, &i) in selected.iter().enumerate() {
            let d = &mut drafts[groups[rank]];
            let Some(pos) = d.rows.iter().position(|(r, body)| {
                r.memory.id == records[i].memory.id && matches!(body, Cow::Owned(_))
            }) else {
                continue;
            };
            let excerpt =
                std::mem::replace(&mut d.rows[pos].1, Cow::Borrowed(bodies[rank].as_ref()));
            let (text, cost) = self.price(d, &anchors)?;
            if cost <= remaining + d.cost {
                remaining = remaining + d.cost - cost;
                d.cost = cost;
                d.text = text;
            } else {
                d.rows[pos].1 = excerpt;
            }
        }
        drafts.sort_by_key(|draft| draft.first_rank);
        drafts
            .into_iter()
            .filter(|d| !d.anchors.is_empty())
            .map(|d| {
                #[derive(serde::Deserialize)]
                struct CardSources {
                    line_sources: Vec<Vec<String>>,
                }
                let line_sources = match d.rows.as_slice() {
                    [(r, _)]
                        if self.sources.contains_key(&r.memory.id)
                            && r.memory.key.starts_with("__derived__/rollup/") =>
                    {
                        Some(
                            serde_json::from_str::<CardSources>(&r.memory.source)
                                .map_err(crate::inference::inference_error)?
                                .line_sources,
                        )
                    }
                    _ => None,
                };
                let mut seen = HashSet::new();
                let mut sources = Vec::new();
                for (r, _) in d.rows {
                    let id = &r.memory.id;
                    for source in self
                        .sources
                        .get(id)
                        .map(Vec::as_slice)
                        .unwrap_or(std::slice::from_ref(id))
                    {
                        if seen.insert(source) {
                            sources.push(source.clone());
                        }
                    }
                }
                Ok(DeliveryBlock {
                    text: d.text,
                    anchor_ids: d.anchors,
                    source_ids: sources,
                    line_sources,
                })
            })
            .collect()
    }
    fn price(&self, d: &Draft, anchors: &HashSet<&str>) -> Result<(String, usize)> {
        let mut text = render(&d.rows, self.context, anchors);
        let len = text.len();
        text.push_str("\n\n");
        let cost = self.measure(&text)?;
        text.truncate(len);
        Ok((text, cost))
    }
}

fn insert<'a>(draft: &mut Draft<'a>, row: &'a Record, body: Cow<'a, str>) -> usize {
    let number = |r: &Record| evidence::turn(&r.memory.index_key()).map(|(_, n, _)| n);
    let pos = draft
        .rows
        .partition_point(|(r, _)| number(r) <= number(row));
    draft.rows.insert(pos, (row, body));
    pos
}

fn render(
    rows: &[(&Record, Cow<'_, str>)],
    context: &QueryContext,
    anchors: &HashSet<&str>,
) -> String {
    let mut text = String::new();
    let mut date = None;
    for (r, body) in rows {
        if !text.is_empty() {
            text.push('\n');
        }
        let day = context.date_of(r);
        if day != date {
            if let Some(day) = day {
                text.push_str(&format!("[{day}]\n"));
            }
            if day.is_none() {
                text.push_str("[undated]\n");
            }
            date = day;
        }
        let m = &r.memory;
        text.push('[');
        if m.key != m.id {
            text.push_str(&m.key);
            text.push_str(" | ");
        }
        text.push_str(&m.id);
        text.push_str(if anchors.contains(m.id.as_str()) {
            " | anchor] "
        } else {
            " | context] "
        });
        text.push_str(body);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::session_date;
    use crate::{Memory, Mutation, Options, Store};

    #[test]
    fn annotated_anchor_and_cold_neighbor_render_their_host_keys() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path(), Options::default())
            .unwrap()
            .into_shared();
        let row = |id: &str, key: &str, session: Option<&str>, n, ns: &str| {
            Memory {
                id: id.into(),
                key: key.into(),
                body: "original text".into(),
                ..Default::default()
            }
            .with_metadata(crate::MemoryMeta {
                namespace: Some(ns.into()),
                session_id: session.map(str::to_owned),
                turn_index: n,
                role: Some("user".into()),
                ..Default::default()
            })
        };
        store
            .apply(&[
                Mutation::Put(row("a", "host.anchor", Some("chat"), Some(2), "blue")),
                Mutation::Put(row("b", "chat_c001", None, Some(1), "blue")),
                Mutation::Put(row("c", "private", Some("chat"), Some(3), "red")),
            ])
            .unwrap();
        let (_, heads, source_heads, _) = store.retrieval_directories().unwrap();
        let records = store.recalled_records(&["a".into()]).unwrap();
        let context = QueryContext {
            filter: crate::MemoryFilter {
                namespace: Some("blue".into()),
                ..Default::default()
            },
            ..Default::default()
        };
        let delivery = Delivery {
            core_anchors: 0,
            heads: &heads,
            source_heads: &source_heads,
            context: &context,
            sources: &HashMap::new(),
            budget: 512,
            tokenizer: None,
        };
        let blocks = delivery
            .build(
                &records,
                &[0],
                |ids| {
                    assert_eq!(ids, ["b"]);
                    store.recalled_records(ids)
                },
                "",
                &[],
            )
            .unwrap();
        assert_eq!(
            blocks[0].text,
            "[chat_c001 | b | context] user: original text\n[host.anchor | a | anchor] user: original text"
        );
        assert_eq!(blocks[0].source_ids, ["b", "a"]);
        assert_eq!(records[0].memory.body, "original text");
    }

    #[test]
    fn core_opener_precedes_a_weaker_anchors_short_neighbor() {
        let records: Vec<_> = ["A:4", "B:4", "A:0", "B:6"]
            .into_iter()
            .map(|id| Record {
                revision: 1,
                supersedes: None,
                memory: Memory {
                    meta: None,
                    id: id.into(),
                    key: id.into(),
                    body: "user: evidence".into(),
                    source: String::new(),
                },
            })
            .collect();
        let heads = records
            .iter()
            .map(|r| (r.memory.key.clone(), r.memory.id.clone()))
            .collect();
        let mut delivery = Delivery {
            core_anchors: 1,
            heads: &heads,
            source_heads: &heads,
            context: &Default::default(),
            sources: &HashMap::new(),
            budget: 0,
            tokenizer: None,
        };
        let row = |i: usize| (&records[i], Cow::Borrowed(records[i].memory.body.as_str()));
        let anchors = HashSet::from(["A:4", "B:4"]);
        delivery.budget = render(&[row(2), row(0)], delivery.context, &anchors).len()
            + render(&[row(1)], delivery.context, &anchors).len()
            + 4;
        for (core, expected) in [(1, "A:0"), (0, "B:6")] {
            delivery.core_anchors = core;
            let blocks = delivery
                .build(&records, &[0, 1], |_| unreachable!(), "", &[])
                .unwrap();
            let ids: Vec<_> = blocks.iter().flat_map(|b| &b.source_ids).collect();
            assert_eq!(ids.len(), 3);
            assert!(ids.iter().any(|id| id.as_str() == expected));
        }
    }

    #[test]
    fn long_ranked_turns_leave_room_for_bridges_symmetric_neighbors_and_premises() {
        let mut records = Vec::new();
        let mut heads = crate::storage::Heads::default();
        let mut add = |key: &str, body: String| {
            heads.insert(key.to_owned(), key.to_owned());
            records.push(Record {
                revision: 1,
                supersedes: None,
                memory: Memory {
                    meta: None,
                    key: key.into(),
                    id: key.into(),
                    source: String::new(),
                    body,
                },
            });
            records.len() - 1
        };
        let long = format!(
            "assistant: {} quartz ring {}",
            "suggestion ".repeat(100),
            "advice ".repeat(100)
        );
        let mut selected = vec![add("S:4", long.clone()), add("S:8", "user: last".into())];
        for (key, text) in [
            ("S:0", "user: premise"),
            ("S:2", "user: prior"),
            ("S:6", "user: bridge"),
            ("S:10", "user: next"),
        ] {
            add(key, text.into());
        }
        add("S:5", long.clone());
        for n in 0..18 {
            selected.push(add(&format!("other-{n}"), long.clone()));
        }
        let blocks = Delivery {
            core_anchors: 2,
            heads: &heads,
            source_heads: &heads,
            context: &Default::default(),
            sources: &HashMap::new(),
            budget: 4096,
            tokenizer: None,
        }
        .build(&records, &selected, |_| unreachable!(), "quartz", &[])
        .unwrap();
        let text = blocks
            .iter()
            .map(|b| format!("{}\n\n", b.text))
            .collect::<String>();
        assert!(text.len() <= 4096 && text.contains("quartz"));
        assert_eq!(blocks.iter().map(|b| b.anchor_ids.len()).sum::<usize>(), 20);
        for fact in ["user: bridge", "user: premise", "user: prior", "user: next"] {
            assert!(text.contains(fact), "{fact}");
        }
        assert!(!blocks[0].source_ids.iter().any(|id| id == "S:5"));
    }

    #[test]
    fn pinned_heads_survive_concurrent_replacement_and_skip_holes_and_future_turns() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(
            dir.path(),
            Options {
                cache_bytes: 0,
                ..Default::default()
            },
        )
        .unwrap()
        .into_shared();
        let memory = |key: &str, id: &str, date: &str| Memory {
            meta: None,
            key: key.into(),
            id: id.into(),
            body: format!("verbatim {id}"),
            source: date.into(),
        };
        let mut writes = Vec::new();
        for n in 10..=14 {
            writes.push(Mutation::Put(memory(
                &format!("D5:{n}"),
                &format!("v{n}"),
                if n == 14 { "2025-02-01" } else { "2025-01-01" },
            )));
        }
        writes.push(Mutation::Put(memory("note", "note-id", "")));
        store.apply(&writes).unwrap();
        store
            .apply(&[Mutation::Retract {
                key: "D5:11".into(),
                expected_id: "v11".into(),
            }])
            .unwrap();
        let (_, heads, _) = store.retrieval_with_heads().unwrap();
        store
            .apply(&[Mutation::Replace {
                expected_id: "v10".into(),
                memory: memory("D5:10", "new", "2025-01-01"),
            }])
            .unwrap();
        let mut records = store
            .recalled_records(&["v12".into(), "v13".into(), "note-id".into()])
            .unwrap();
        records.push(Record {
            memory: memory(
                "__derived__/rollup/diet/0",
                "page",
                r#"{"line_sources":[["s1"],["s2"]]}"#,
            ),
            revision: 1,
            supersedes: None,
        });
        let context = QueryContext {
            question_date: session_date("2025-01-15"),
            ..Default::default()
        };
        let sources = HashMap::from([("page".to_owned(), vec!["s1".to_owned(), "s2".to_owned()])]);
        let delivery = Delivery {
            core_anchors: 0,
            heads: &heads,
            source_heads: &heads,
            context: &context,
            sources: &sources,
            budget: 4096,
            tokenizer: None,
        };
        let blocks = delivery
            .build(
                &records,
                &[1, 2, 0, 3],
                |ids| {
                    assert_eq!(ids, ["v10", "v14"]);
                    store.recalled_records(ids)
                },
                "",
                &[],
            )
            .unwrap();
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0].anchor_ids, ["v13", "v12"]);
        assert_eq!(blocks[0].source_ids, ["v10", "v12", "v13"]);
        assert_eq!(
            blocks[0].text,
            "[2025-01-01]\n[D5:10 | v10 | context] verbatim v10\n[D5:12 | v12 | anchor] verbatim v12\n[D5:13 | v13 | anchor] verbatim v13"
        );
        assert_eq!(blocks[1].source_ids, ["note-id"]);
        assert_eq!(blocks[2].source_ids, ["s1", "s2"]);
        assert_eq!(
            blocks[2].line_sources.as_ref().unwrap(),
            &[vec!["s1"], vec!["s2"]]
        );
        let tight = Delivery {
            budget: blocks[1].text.len() + 2,
            ..delivery
        };
        let blocks = tight
            .build(
                &records,
                &[2, 0, 3],
                |ids| store.recalled_records(ids),
                "",
                &[],
            )
            .unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].anchor_ids, ["note-id"]);
    }
}
