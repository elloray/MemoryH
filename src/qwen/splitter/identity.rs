use super::InventoryFact;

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
