//! Assemble reader evidence from the query's pinned head IDs after ranking.
use super::{QueryContext, evidence};
use crate::{Record, Result};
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
    pub heads: &'a im::HashMap<String, String>,
    pub context: &'a QueryContext,
    pub sources: &'a HashMap<String, Vec<String>>,
    pub budget: usize,
}

#[derive(Default)]
struct Draft<'a> {
    rows: Vec<&'a Record>,
    anchors: Vec<String>,
    text: String,
    cost: usize,
    first_rank: Option<usize>,
}

impl Delivery<'_> {
    pub fn build(
        &self,
        records: &[Record],
        selected: &[usize],
        read: impl FnOnce(&[String]) -> Result<Vec<Record>>,
        measure: impl Fn(&str) -> Result<usize>,
    ) -> Result<Vec<DeliveryBlock>> {
        let mut known: HashMap<_, _> = records.iter().map(|r| (r.memory.id.as_str(), r)).collect();
        let neighborhoods: Vec<Vec<&String>> = selected
            .iter()
            .map(|&i| {
                let m = &records[i].memory;
                if self.sources.contains_key(&m.id) || self.heads.get(&m.key) != Some(&m.id) {
                    return vec![];
                }
                evidence::offset_keys(&m.key, &[-1, 1, -2])
                    .filter_map(|key| self.heads.get(&key))
                    .collect()
            })
            .collect();
        let missing: BTreeSet<_> = neighborhoods
            .iter()
            .flatten()
            .filter(|id| !known.contains_key(id.as_str()))
            .map(|id| (*id).clone())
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
            for id in std::iter::once(&records[index].memory.id)
                .chain(neighborhoods[rank].iter().copied())
            {
                if !known
                    .get(id.as_str())
                    .is_some_and(|r| self.context.visible(r))
                {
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
        let mut drafts: Vec<Draft> = (0..selected.len()).map(|_| Draft::default()).collect();
        let mut remaining = self.budget;
        let mut admitted = vec![false; selected.len()];
        // Complete anchors first. Grow surviving blocks one neighbor per anchor per round.
        for pass in 0..=3 {
            for (rank, &i) in selected.iter().enumerate() {
                let row = if pass == 0 {
                    &records[i]
                } else {
                    if !admitted[rank] {
                        continue;
                    }
                    let Some(id) = neighborhoods[rank].get(pass - 1) else {
                        continue;
                    };
                    if anchors.contains(id.as_str()) {
                        continue;
                    }
                    known[id.as_str()]
                };
                if !self.context.visible(row)
                    || (!self.sources.contains_key(&row.memory.id)
                        && self.heads.get(&row.memory.key) != Some(&row.memory.id))
                {
                    continue;
                }
                let draft = &mut drafts[groups[rank]];
                if draft.rows.iter().any(|r| r.memory.id == row.memory.id) {
                    continue;
                }
                let number = |r: &Record| evidence::turn(&r.memory.key).map(|(_, n, _)| n);
                let pos = draft.rows.partition_point(|r| number(r) <= number(row));
                draft.rows.insert(pos, row);
                let mut text = render(&draft.rows, self.context, &anchors);
                // Also charge the blank line that separates reader blocks.
                let len = text.len();
                text.push_str("\n\n");
                let cost = measure(&text)?;
                text.truncate(len);
                if cost > remaining + draft.cost {
                    draft.rows.remove(pos);
                    continue;
                }
                remaining = remaining + draft.cost - cost;
                draft.cost = cost;
                draft.text = text;
                if pass == 0 {
                    draft.first_rank.get_or_insert(rank);
                    admitted[rank] = true;
                    draft.anchors.push(row.memory.id.clone());
                }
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
                    [r] if self.sources.contains_key(&r.memory.id)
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
                for r in d.rows {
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
}

fn render(rows: &[&Record], context: &QueryContext, anchors: &HashSet<&str>) -> String {
    let mut text = String::new();
    let mut date = None;
    for r in rows {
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
        text.push_str(&m.body);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen::session_date;
    use crate::{Memory, Mutation, Options, Store};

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
            heads: &heads,
            context: &context,
            sources: &sources,
            budget: 4096,
        };
        let blocks = delivery
            .build(
                &records,
                &[1, 2, 0, 3],
                |ids| {
                    assert_eq!(ids, ["v10", "v14"]);
                    store.recalled_records(ids)
                },
                |s| Ok(s.len()),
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
                |s| Ok(s.len()),
            )
            .unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].anchor_ids, ["note-id"]);
    }
}
