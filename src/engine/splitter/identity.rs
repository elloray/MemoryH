use super::{InventoryFact, LlmRole, MATCH_INSTRUCTION, Splitter};
use crate::engine::FacetDomain;
use serde_json::json;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    time::Instant,
};

pub(in crate::engine) fn exact_labels(pending: &[(usize, InventoryFact)]) -> Vec<String> {
    let mut labels = HashMap::new();
    let mut used = HashSet::new();
    pending
        .iter()
        .map(|(_, f)| {
            labels
                .entry((&f.folded_label, f.event_day, &f.undated_source))
                .or_insert_with(|| unique_label(&f.label, &mut used))
                .clone()
        })
        .collect()
}

fn unique_label(original: &str, used: &mut HashSet<String>) -> String {
    let mut label = original.to_owned();
    let mut suffix = 2;
    while !used.insert(label.clone()) {
        label = format!("{original} #{suffix}");
        suffix += 1;
    }
    label
}

impl Splitter {
    pub(in crate::engine) fn identify_cluster(
        &self,
        query: &str,
        pending: &[(usize, InventoryFact)],
        deadline: Instant,
    ) -> Vec<String> {
        // Keep every evidence location even when two exact names share a representative.
        let mut exact = HashMap::new();
        let mut representatives = Vec::<&InventoryFact>::new();
        let mut membership = Vec::with_capacity(pending.len());
        let mut mentions = Vec::<HashSet<(&str, &str)>>::new();
        for (_, fact) in pending {
            let key = (&fact.folded_label, fact.event_day);
            let group = *exact.entry(key).or_insert_with(|| {
                representatives.push(fact);
                mentions.push(HashSet::new());
                representatives.len() - 1
            });
            mentions[group].insert((&fact.session, &fact.quote));
            membership.push(group);
        }

        let mut roots: Vec<_> = (0..representatives.len()).collect();
        let mut buckets = BTreeMap::new();
        for (i, fact) in representatives.iter().enumerate() {
            let domain = FacetDomain::from_topics(std::slice::from_ref(&fact.folded_label));
            buckets
                .entry((domain, fact.event_day))
                .or_insert_with(Vec::new)
                .push(i);
        }
        // Co-enumerated items are already known to be distinct. A single call covers
        // every other non-trivial bucket, regardless of the number of source chunks.
        let buckets: Vec<_> = buckets
            .into_values()
            .filter(|ids| {
                ids.iter().enumerate().any(|(n, &i)| {
                    ids[..n]
                        .iter()
                        .any(|&j| mentions[i].is_disjoint(&mentions[j]))
                })
            })
            .collect();
        if !buckets.is_empty() && Instant::now() < deadline {
            let rows: Vec<_> = buckets
                .iter()
                .map(|ids| {
                    ids.iter()
                        .map(|&i| {
                            let f = representatives[i];
                            json!([
                                i + 1,
                                f.label,
                                f.quote.chars().take(110).collect::<String>(),
                                f.session,
                                f.event_day.map(|d| d.to_string())
                            ])
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            let ids: Vec<_> = buckets.iter().flatten().copied().collect();
            let n = ids.len();
            let schema = json!({"type":"object","required":["groups"],"additionalProperties":false,"properties":{
                "groups":{"type":"array","minItems":n,"maxItems":n,"items":{"type":"integer","minimum":1,"maximum":representatives.len()}}}});
            let input = json!({"question":query,"buckets":rows});
            let reply = self.complete(
                LlmRole::Inventory,
                MATCH_INSTRUCTION,
                &input.to_string(),
                schema,
                (n.saturating_mul(8) + 20).min(2048) as u32,
                Some((deadline, self.chunk_timeout)),
            );
            if let Ok(value) = reply
                && let Ok(assigned) = serde_json::from_value::<Vec<usize>>(value["groups"].clone())
                && assigned.len() == n
            {
                // Validate the entire assignment before publishing a single merge.
                let mut proposed = roots.clone();
                let mut seen = mentions.clone();
                let mut outputs = assigned.into_iter();
                let valid = buckets.iter().all(|bucket| {
                    bucket.iter().all(|&i| {
                        let Some(j) = outputs.next().and_then(|x| x.checked_sub(1)) else {
                            return false;
                        };
                        if !bucket.contains(&j) || j > i || proposed[j] != j {
                            return false;
                        }
                        if i != j {
                            if !seen[j].is_disjoint(&mentions[i]) {
                                return false;
                            }
                            seen[j].extend(&mentions[i]);
                        }
                        proposed[i] = j;
                        true
                    })
                });
                if valid {
                    roots = proposed;
                }
            }
        }

        let mut labels = Vec::<String>::with_capacity(roots.len());
        let mut used = HashSet::new();
        for (i, root) in roots.into_iter().enumerate() {
            let label = if root != i {
                labels[root].clone()
            } else {
                unique_label(&representatives[i].label, &mut used)
            };
            labels.push(label);
        }
        membership.into_iter().map(|i| labels[i].clone()).collect()
    }
}
