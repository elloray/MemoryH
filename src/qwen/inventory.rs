use super::evidence::{QueryContext, turn};
use super::splitter::evidence_sentences;
use crate::Record;
use std::collections::{BTreeSet, HashMap, HashSet};

/// Rank an explicit personal count against the speaker's own assertions. Retain
/// borrowed spans so extraction can cite the same original sentence verbatim.
pub(super) struct InventoryPassages<'a> {
    sentences: Vec<Vec<Statement<'a>>>,
}

struct Statement<'a> {
    text: &'a str,
    overlap: usize,
    firsthand: bool,
    observed: bool,
    enumerated: bool,
}

impl<'a> InventoryPassages<'a> {
    pub(super) fn new(
        records: &'a [Record],
        question: &str,
        category: &str,
        keywords: &[String],
    ) -> Self {
        let terms: HashSet<_> = std::iter::once(question)
            .chain(keywords.iter().map(String::as_str))
            .flat_map(inventory_terms)
            .collect();
        let category_nouns: HashSet<_> = std::iter::once(category)
            .chain(keywords.iter().map(String::as_str))
            .filter_map(|phrase| inventory_terms(phrase).last())
            .collect();
        let sentences = records
            .iter()
            .map(|r| {
                let Some((role, body)) = r.memory.body.split_once(':') else {
                    return Vec::new();
                };
                if !role.trim().eq_ignore_ascii_case("user") {
                    return Vec::new();
                }
                let mut statements: Vec<_> = evidence_sentences(body)
                    .filter(|s| !s.ends_with(['?', '？']))
                    .map(|s| {
                        let overlap = inventory_terms(s)
                            .filter(|term| terms.contains(term))
                            .collect::<HashSet<_>>()
                            .len();
                        let enumerated = lists_category_items(s, &category_nouns);
                        let firsthand = s.split(|c: char| !c.is_alphabetic()).any(|t| {
                            ["i", "my", "we", "our"]
                                .iter()
                                .any(|p| t.eq_ignore_ascii_case(p))
                        });
                        let observed = firsthand
                            && s.split(|c: char| !c.is_alphabetic()).any(|w| {
                                let w = w.to_ascii_lowercase();
                                (w.len() > 4 && w.ends_with("ed"))
                                    || matches!(
                                        w.as_str(),
                                        "had"
                                            | "was"
                                            | "were"
                                            | "saw"
                                            | "went"
                                            | "got"
                                            | "bought"
                                            | "recently"
                                            | "already"
                                    )
                            });
                        Statement {
                            text: s,
                            overlap,
                            firsthand,
                            observed,
                            enumerated,
                        }
                    })
                    .collect();
                statements.sort_by_key(|s| {
                    std::cmp::Reverse((s.overlap, s.enumerated, s.observed, s.firsthand))
                });
                statements
            })
            .collect();
        Self { sentences }
    }

    pub(super) fn best(&self, i: usize) -> Option<&'a str> {
        self.sentences[i].first().map(|s| s.text)
    }

    pub(super) fn enumerates(&self, i: usize, text: &str) -> bool {
        self.sentences[i]
            .first()
            .is_some_and(|s| s.enumerated && s.text == text)
    }

    pub(super) fn supports(&self, i: usize) -> bool {
        self.sentences[i]
            .iter()
            .any(|s| s.overlap > 0 && s.firsthand)
    }

    pub(super) fn documents(&self, context: &QueryContext, records: &[Record]) -> Vec<String> {
        records
            .iter()
            .zip(&self.sentences)
            .map(|(r, statements)| {
                if statements.is_empty() {
                    return context.document(r);
                }
                let mut doc = context.header(r);
                doc.push_str("user:");
                for s in statements.iter().take(4) {
                    doc.push(' ');
                    doc.push_str(s.text);
                }
                doc
            })
            .collect()
    }

    /// Allocate the scarce extraction calls to distinct sessions first in a
    /// weakly scored pool. An explicit list can cover several items by itself.
    pub(super) fn select_sources(
        &self,
        indices: &mut Vec<usize>,
        records: &[Record],
        slots: usize,
        relevant: impl Fn(usize) -> bool,
    ) {
        indices.retain(|&i| self.best(i).is_some());
        let strong = indices.iter().filter(|&&i| relevant(i)).count();
        let limit = slots.clamp(4, if strong >= 8 { 12 } else { 8 });
        let mut seen = HashSet::new();
        let mut lists = Vec::new();
        let mut first = Vec::new();
        let mut repeats = Vec::new();
        for &i in indices.iter() {
            let distinct =
                turn(&records[i].memory.key).is_none_or(|(session, _, _)| seen.insert(session));
            if self.sentences[i][0].enumerated {
                lists.push(i);
            } else if distinct {
                first.push(i);
            } else {
                repeats.push(i);
            }
        }
        indices.clear();
        indices.extend(lists.into_iter().chain(first).chain(repeats).take(limit));
    }

    pub(super) fn fuse(
        &self,
        order: &mut [usize],
        records: &[Record],
        lane: &super::VariantRecall,
        vectors: &[Option<&[f32]>],
    ) {
        if !(0..records.len()).any(|i| self.supports(i)) {
            return;
        }
        let keys: HashMap<_, _> = records
            .iter()
            .enumerate()
            .map(|(i, r)| (r.memory.id.as_str(), i))
            .collect();
        let mut scores = vec![0.0; order.len()];
        let weight = |rank: usize| 1.0 / (16 + rank) as f64;
        for (rank, &i) in order.iter().enumerate() {
            scores[i] = weight(rank);
        }
        for hits in [&lane.vector, &lane.keyword] {
            for (rank, hit) in hits.iter().enumerate() {
                let i = keys[hit.id.as_str()];
                if !self.sentences[i].is_empty() {
                    scores[i] += 0.5 * weight(rank);
                }
            }
        }
        // A corroborating personal statement can occur below the global cross-encoder
        // cutoff. Break lexical ties with the relevance scores already computed.
        let mut supported: Vec<_> = order
            .iter()
            .copied()
            .filter(|&i| self.supports(i))
            .collect();
        supported.sort_by(|&a, &b| {
            self.sentences[b][0]
                .overlap
                .cmp(&self.sentences[a][0].overlap)
                .then_with(|| scores[b].total_cmp(&scores[a]))
        });
        for (rank, &i) in supported.iter().enumerate() {
            scores[i] += weight(rank);
        }
        // Compare records against a few independently supported sessions. A
        // repeated description in one session contributes at most one peer vote.
        let sessions: Vec<_> = records
            .iter()
            .map(|r| turn(&r.memory.key).map(|t| t.0))
            .collect();
        let mut seen = HashSet::new();
        let anchors = supported
            .into_iter()
            .filter_map(|i| {
                let session = sessions[i]?;
                let vector = vectors[i]?;
                seen.insert(session).then_some((session, vector))
            })
            .take(3);
        let mut peer_vote = vec![0.0_f64; order.len()];
        for (session, vector) in anchors {
            let mut peers: Vec<_> = order
                .iter()
                .copied()
                .filter(|&i| {
                    self.sentences[i].iter().any(|s| s.firsthand)
                        && sessions[i].is_some_and(|s| s != session)
                })
                .filter_map(|i| vectors[i].map(|v| (i, crate::retrieval::dot(vector, v))))
                .filter(|&(_, sim)| sim > 0.)
                .collect();
            peers.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (rank, &(i, _)) in peers.iter().take(16).enumerate() {
                peer_vote[i] = peer_vote[i].max(weight(rank));
            }
        }
        for (score, vote) in scores.iter_mut().zip(peer_vote) {
            *score += vote;
        }
        let mut observations: Vec<_> = order
            .iter()
            .copied()
            .filter(|&i| self.sentences[i].iter().any(|s| s.observed))
            .collect();
        observations.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        for (rank, &i) in observations.iter().take(32).enumerate() {
            scores[i] += 0.75 * weight(rank);
        }
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    }
}

// Reserve full-original list extraction for coordinated items of the counted kind.
// An unrelated list of actions at one event still belongs in the short-statement batch.
fn lists_category_items(sentence: &str, nouns: &HashSet<String>) -> bool {
    let Some((leading, last)) = sentence
        .rsplit_once(", and ")
        .or_else(|| sentence.rsplit_once(", or "))
    else {
        return false;
    };
    let names_item = |part: &str| inventory_terms(part).any(|term| nouns.contains(&term));
    leading
        .rsplit_once(',')
        .is_some_and(|(_, previous)| names_item(previous) && names_item(last))
}

pub(super) fn counted_category(target: &str) -> String {
    const END: &[&str] = &[
        "did", "do", "does", "have", "has", "had", "are", "am", "was", "were", "that", "which",
        "should", "can", "could", "would", "will", "i", "we",
    ];
    let lower = target.to_ascii_lowercase();
    lower
        .split_whitespace()
        .skip_while(|w| matches!(*w, "different" | "distinct" | "unique"))
        .take_while(|w| !END.contains(w))
        .map(|w| singular(w.trim_matches(|c: char| !c.is_alphabetic())))
        .collect::<Vec<_>>()
        .join(" ")
}

pub(super) fn inventory_lexical(question: &str, keywords: &[String]) -> String {
    let mut terms = BTreeSet::new();
    for text in std::iter::once(question).chain(keywords.iter().map(String::as_str)) {
        for word in inventory_words(text) {
            terms.insert(singular(&word));
            terms.insert(word);
        }
    }
    terms.into_iter().collect::<Vec<_>>().join(" ")
}

// Used only after an English personal count has been recognized.
fn inventory_words(text: &str) -> impl Iterator<Item = String> + '_ {
    const STOP: &[&str] = &[
        "how",
        "many",
        "did",
        "do",
        "does",
        "the",
        "that",
        "and",
        "or",
        "are",
        "am",
        "from",
        "what",
        "which",
        "different",
        "distinct",
        "unique",
        "have",
        "has",
        "for",
        "was",
        "with",
        "our",
        "had",
        "been",
        "currently",
        "count",
        "of",
        "my",
        "we",
        "in",
        "it",
        "is",
        "to",
        "at",
        "as",
        "on",
        "an",
        "by",
        "me",
    ];
    text.split(|c: char| !c.is_ascii_alphabetic())
        .filter(|s| s.len() >= 2)
        .map(str::to_ascii_lowercase)
        .filter(|s| !STOP.contains(&s.as_str()))
}

fn singular(word: &str) -> String {
    if word.len() > 4
        && let Some(stem) = word.strip_suffix("ies")
    {
        return format!("{stem}y");
    }
    if word.len() > 2
        && !["ss", "us", "is", "as"].iter().any(|s| word.ends_with(s))
        && let Some(stem) = word.strip_suffix('s')
    {
        return stem.to_owned();
    }
    word.to_owned()
}

pub(super) fn inventory_terms(text: &str) -> impl Iterator<Item = String> + '_ {
    inventory_words(text).map(|w| singular(&w))
}

/// Fast path for an L1 topic that is also the complete object of an explicit ownership
/// assertion. Other predicates, compound sentences and qualified questions use extraction.
pub(super) fn owned_topic<'a>(question: &str, body: &str, topics: &'a [String]) -> Option<&'a str> {
    let question = question.trim().trim_end_matches('?').to_ascii_lowercase();
    let category = question
        .strip_prefix("how many ")
        .or_else(|| question.strip_prefix("which "))?
        .strip_suffix(" do i own")?;
    if !category.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    let (role, statement) = body.split_once(':')?;
    if !role.trim().eq_ignore_ascii_case("user") {
        return None;
    }
    let sentence = statement.trim().trim_end_matches('.');
    let owned = sentence
        .strip_prefix("I own a ")
        .or_else(|| sentence.strip_prefix("I own an "))?;
    let words: Vec<_> = owned.split_whitespace().collect();
    if !(1..=4).contains(&words.len())
        || words.iter().any(|w| {
            !w.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                || matches!(
                    w.to_ascii_lowercase().as_str(),
                    "and" | "or" | "with" | "for" | "of" | "no" | "not" | "without" | "like" | "in"
                )
        })
    {
        return None;
    }
    if words.last()?.to_ascii_lowercase() != singular(category) {
        return None;
    }
    topics
        .iter()
        .find(|t| t.eq_ignore_ascii_case(owned))
        .map(String::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Memory;

    #[test]
    fn cached_ownership_needs_an_exact_source_and_exact_predicate() {
        let topics = vec!["red tent".to_owned()];
        let owns = "How many tents do I own?";
        assert_eq!(
            owned_topic(owns, "user: I own a red tent.", &topics),
            Some("red tent")
        );
        for b in [
            "assistant: I own a red tent.",
            "user: I may own a red tent.",
            "user: I own a red tent. I sold it.",
            "user: I own a photo of a red tent.",
        ] {
            assert_eq!(owned_topic(owns, b, &topics), None);
        }
        assert_eq!(
            owned_topic(
                "How many tents did I buy?",
                "user: I own a red tent.",
                &topics
            ),
            None
        );
    }

    #[test]
    fn count_vocabulary_keeps_original_forms_and_short_aliases() {
        assert_eq!(
            counted_category("different libraries have I joined?"),
            "library"
        );
        assert_eq!(
            counted_category("items of clothing do we need to collect?"),
            "item of clothing"
        );
        let words = inventory_lexical("How many TVs have I owned?", &["television".into()]);
        assert_eq!(words, "owned television tv tvs");
    }

    #[test]
    fn extracts_a_personal_statement_verbatim_from_the_owning_turn() {
        let bodies = [
            "user: Can you recommend a studio? I was tired. I joined the Elm studio last week.",
            "assistant: A studio could be a good choice.",
            "undated plain note",
        ];
        let records: Vec<_> = bodies
            .iter()
            .enumerate()
            .map(|(i, body)| Record {
                memory: Memory {
                    id: i.to_string(),
                    key: format!("session:{i}"),
                    body: body.to_string(),
                    source: String::new(),
                },
                revision: 1,
                supersedes: None,
            })
            .collect();
        let focus =
            InventoryPassages::new(&records, "How many studios have I joined?", "studio", &[]);
        assert_eq!(focus.best(0), Some("I joined the Elm studio last week."));
        assert!(focus.supports(0));
        assert!(focus.best(1).is_none());
        let docs = focus.documents(&QueryContext::default(), &records);
        assert_eq!(docs[1], bodies[1]);
        assert_eq!(docs[2], bodies[2]);
        assert_eq!(records[0].memory.body, bodies[0]);
    }

    #[test]
    fn an_item_list_keeps_all_mentions_together() {
        let text = "I have a sleeping bag, a red bag, and a canvas bag.";
        let record = Record {
            memory: Memory {
                id: "n".into(),
                key: "trip:4".into(),
                body: format!("user: {text}"),
                source: String::new(),
            },
            revision: 1,
            supersedes: None,
        };
        let records = [record];
        let focus = InventoryPassages::new(&records, "How many bags do I own?", "bag", &[]);
        assert!(focus.enumerates(0, text));
        assert!(!focus.enumerates(0, "I have a sleeping bag,"));
    }

    #[test]
    fn enumerating_actions_at_an_event_does_not_list_several_events() {
        let nouns = HashSet::from(["festival".into(), "event".into()]);
        assert!(!lists_category_items(
            "At a film festival, we planned, shot, and edited a short film.",
            &nouns
        ));
        assert!(lists_category_items(
            "I attended the spring festival, the park event, and the winter festival.",
            &nouns
        ));
    }
}
