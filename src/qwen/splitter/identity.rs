use super::{CompletionError, InventoryFact, LlmRole, Splitter};
use crate::Result;

use serde_json::json;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

pub(super) enum Matches {
    Exact(usize),
    Candidates(Vec<usize>),
}

impl InventoryFact {
    pub(super) fn matches<'a>(&self, earlier: impl Iterator<Item = &'a InventoryFact>) -> Matches {
        let mut candidates = Vec::new();
        for (i, previous) in earlier.enumerate() {
            if matches!((self.event_day, previous.event_day), (Some(a), Some(b)) if a != b) {
                continue;
            }
            if self.quote == previous.quote && self.session == previous.session {
                if self.folded_label == previous.folded_label {
                    return Matches::Exact(i);
                }
                // Distinct items explicitly enumerated together are separate instances.
                continue;
            }
            let overlap = previous.terms.intersection(&self.terms).count();
            let same_label = previous.folded_label == self.folded_label;
            let named_in_evidence = previous.terms.intersection(&self.terms).any(|term| {
                previous.folded_label.contains(term) || self.folded_label.contains(term)
            });
            // Sharing only a place or purchase vocabulary is insufficient. A
            // paraphrase without a shared name needs substantially overlapping evidence.
            let close_quote =
                overlap >= 3 && overlap * 4 >= 3 * previous.terms.len().min(self.terms.len());
            if same_label || named_in_evidence || close_quote {
                candidates.push((same_label, overlap, i));
            }
        }
        candidates
            .sort_by_key(|&(same_label, overlap, _)| std::cmp::Reverse((same_label, overlap)));
        candidates.truncate(4);
        Matches::Candidates(candidates.into_iter().map(|(_, _, i)| i).collect())
    }
}

enum Decision {
    New,
    Same(usize),
    Skipped,
}

impl Splitter {
    /// Batch independent identity decisions after extracting the focused originals.
    /// References point backwards, so a later mention can reuse an earlier decision.
    pub(in crate::qwen) fn identify_batch(
        &self,
        query: &str,
        pending: &[(usize, InventoryFact)],
        deadline: Instant,
    ) -> Result<Vec<Option<String>>> {
        let mut decisions = Vec::with_capacity(pending.len());
        let mut ambiguous = Vec::new();
        let mut exact = HashMap::new();
        for (i, (_, fact)) in pending.iter().enumerate() {
            let key = (
                &fact.folded_label,
                &fact.session,
                &fact.quote,
                fact.event_day,
            );
            if let Some(&j) = exact.get(&key) {
                decisions.push(Decision::Same(j));
                continue;
            }
            exact.insert(key, i);
            decisions.push(match fact.matches(pending[..i].iter().map(|(_, f)| f)) {
                Matches::Exact(j) => Decision::Same(j),
                Matches::Candidates(js) if js.is_empty() => Decision::New,
                Matches::Candidates(js) => {
                    ambiguous.push((i, js));
                    Decision::Skipped
                }
            });
        }
        for (i, decision) in self.compare_batch(query, pending, &ambiguous, deadline)? {
            decisions[i] = decision;
        }
        let mut days: Vec<_> = pending.iter().map(|(_, f)| f.event_day).collect();
        let mut roots: Vec<Option<usize>> = Vec::with_capacity(pending.len());
        let mut identities: Vec<Option<String>> = Vec::with_capacity(pending.len());
        let mut used = HashSet::new();
        let mut mentions = HashMap::new();

        for (i, ((_, fact), decision)) in pending.iter().zip(decisions).enumerate() {
            let root = match decision {
                Decision::Skipped => None,
                Decision::New => Some(i),
                Decision::Same(j) => roots[j].map(|root| {
                    let mention = (root, fact.session.as_str(), fact.quote.as_str());
                    let conflict = matches!((fact.event_day, days[root]), (Some(a), Some(b)) if a != b)
                        || mentions.get(&mention).is_some_and(|&label| label != fact.folded_label);
                    if conflict { i } else { root }
                }),
            };
            let identity = root.map(|r| {
                mentions.insert(
                    (r, fact.session.as_str(), fact.quote.as_str()),
                    fact.folded_label.as_str(),
                );
                if days[r].is_none() {
                    days[r] = fact.event_day;
                }
                if r != i {
                    return identities[r].as_ref().unwrap().clone();
                }
                let mut label = fact.label.clone();
                let mut suffix = 2;
                while !used.insert(label.clone()) {
                    label = format!("{} #{suffix}", fact.label);
                    suffix += 1;
                }
                label
            });
            roots.push(root);
            identities.push(identity);
        }
        Ok(identities)
    }
    fn compare_batch(
        &self,
        query: &str,
        pending: &[(usize, InventoryFact)],
        batch: &[(usize, Vec<usize>)],
        deadline: Instant,
    ) -> Result<Vec<(usize, Decision)>> {
        if batch.is_empty() || Instant::now() >= deadline {
            return Ok(Vec::new());
        }
        // Each question can select only a shortlisted earlier source or zero.
        // Shared candidates appear once in the prompt for the whole batch.
        let mut evidence = BTreeMap::new();
        let mut properties = BTreeMap::new();
        for (i, candidates) in batch {
            let mut permitted = vec![0];
            permitted.extend(candidates.iter().map(|j| j + 1));
            properties.insert(
                (i + 1).to_string(),
                json!({"type":"integer","enum":permitted}),
            );
            for &j in std::iter::once(i).chain(candidates) {
                evidence.entry(j + 1).or_insert_with(|| {
                    let f = &pending[j].1;
                    json!([
                        f.label,
                        f.quote.chars().take(110).collect::<String>(),
                        f.session,
                        f.event_day.map(|d| d.to_string())
                    ])
                });
            }
        }
        let input = json!({"question":query, "items":evidence,
                "compare":batch.iter().map(|(i, js)| json!([i+1, js.iter().map(|j|j+1).collect::<Vec<_>>()])).collect::<Vec<_>>()});
        let schema = json!({"type":"object","properties":properties,
                "required":properties.keys().collect::<Vec<_>>(),"additionalProperties":false});
        let input = input.to_string();
        // Fit the local 2K context. Larger clouds can accept the whole inventory.
        let local = self.router.adapter(LlmRole::Inventory).resource_kind()
            == crate::qwen::llm::ResourceKind::LocalGpu;
        if batch.len() > 1 && ((local && input.len() > 3500) || batch.len() > 64) {
            let (left, right) = batch.split_at(batch.len() / 2);
            let (a, b) = rayon::join(
                || self.compare_batch(query, pending, left, deadline),
                || self.compare_batch(query, pending, right, deadline),
            );
            let mut out = a?;
            out.extend(b?);
            return Ok(out);
        }
        let result = match self.complete(
            LlmRole::Inventory,
            super::MATCH_INSTRUCTION,
            &input,
            schema,
            (batch.len() as u32 * 12 + 20).min(850),
            Some((deadline, self.chunk_timeout)),
        ) {
            Ok(output) => output,
            Err(CompletionError::Timeout) => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        let mut updates = Vec::with_capacity(batch.len());
        for (i, candidates) in batch {
            let selected = result[(i + 1).to_string()]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| super::split_error("invalid batched identity match"))?;
            let decision = if selected == 0 {
                Decision::New
            } else if candidates.contains(&(selected - 1)) {
                Decision::Same(selected - 1)
            } else {
                return Err(super::split_error("identity outside shortlist"));
            };
            updates.push((*i, decision));
        }
        Ok(updates)
    }
}
