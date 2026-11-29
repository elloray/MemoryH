//! Question-independent inventory evidence. Only the numbered original supplies names and dates.
use super::{
    CompletionError, InventoryFact, LlmRole, SchemaSpec, Splitter, chunks, evidence_sentences,
    occurrence_day, split_error,
};
use crate::qwen::{QueryContext, evidence};
use crate::{Record, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub(in crate::qwen) enum State {
    Owned,
    Purchased,
    Completed,
    Pending,
    Planned,
}

const STATES: &[&str] = &["owned", "purchased", "completed", "pending", "planned"];

#[derive(Clone, Serialize, Deserialize, Debug, PartialEq, Eq)]
pub(in crate::qwen) struct Atom {
    name: String,
    quote: String,
    subject: String,
    state: State,
    topics: Vec<String>,
    day: String,
}

#[derive(Deserialize, Debug)]
pub(in crate::qwen) struct Filter {
    topics: Vec<String>,
    states: Vec<State>,
    subject: String,
    #[serde(default)]
    time_quote: String,
    from: String,
    until: String,
}

pub(super) fn filter_schema() -> Value {
    json!({"type":"array","maxItems":4,"items":{"type":"object","additionalProperties":false,
        "required":["topics","states","subject","time_quote","from","until"],"properties":{
        "topics":{"type":"array","minItems":1,"maxItems":4,"items":{"type":"string"}},
        "states":{"type":"array","minItems":1,"maxItems":5,"items":{"enum":STATES}},
        "subject":{"type":"string"},"time_quote":{"type":"string"},"from":{"type":"string"},"until":{"type":"string"}}}})
}

pub(super) fn filters(query: &str, decoded: &Value) -> Vec<Filter> {
    let mut filters: Vec<Filter> = serde_json::from_value(decoded.clone()).unwrap_or_default();
    for f in &mut filters {
        // The question's reference date alone never supplies a lower or upper bound.
        if f.time_quote.trim().is_empty() || !query.contains(f.time_quote.as_str()) {
            f.from.clear();
            f.until.clear();
        }
    }
    filters
}

fn speaker(body: &str) -> &str {
    body.split_once([':', '：'])
        .map(|(s, _)| s.trim())
        .filter(|s| s.len() <= 40 && !s.contains('\n'))
        .unwrap_or("")
}

fn is_assistant(role: &str) -> bool {
    role.eq_ignore_ascii_case("assistant") || role == "助手"
}

impl Atom {
    // An assistant listing a product supplies its name, but no link to the participant.
    // Require that link in the very same sentence, even when the model selected the row.
    fn attributed(&self, role: &str) -> bool {
        if !is_assistant(role) || !self.subject.eq_ignore_ascii_case("user") {
            return true;
        }
        let words = || self.quote.split(|c: char| !c.is_alphabetic());
        let has_word =
            |terms: &[&str]| words().any(|w| terms.iter().any(|v| w.eq_ignore_ascii_case(v)));
        let quote = self.quote.to_ascii_lowercase();
        // A compatible product on a list needs a quoted acquisition, not just its name.
        if self.state == State::Purchased
            && !has_word(&["bought", "purchased", "acquired", "ordered"])
            && ![
                "did buy",
                "paid for",
                "picked up",
                "买了",
                "买的",
                "买过",
                "我买",
                "购买",
                "购入",
                "入手",
                "淘到",
            ]
            .iter()
            .any(|s| quote.contains(s))
        {
            return false;
        }
        let addressed = self.quote.contains(['你', '您'])
            || self.quote.contains("用户")
            || has_word(&["you", "your", "yours", "user"]);
        addressed
            && !(matches!(
                self.state,
                State::Owned | State::Purchased | State::Completed
            ) && (has_word(&["if", "could", "should", "might"])
                || ["如果", "假如", "不妨", "可以考虑"]
                    .iter()
                    .any(|s| self.quote.contains(s))))
    }

    pub(in crate::qwen) fn fact(
        &self,
        record: &Record,
        context: &QueryContext,
        filters: &[Filter],
    ) -> Option<InventoryFact> {
        if !self.attributed(speaker(&record.memory.body)) {
            return None;
        }
        let day = occurrence_day(&self.day, &self.quote, context.date_of(record));
        let iso = day.map(|d| d.to_string());
        if (matches!(self.state, State::Completed | State::Purchased)
            && context
                .question_date
                .zip(day)
                .is_some_and(|(asked, event)| event > asked))
            || !filters.iter().any(|f| {
                (f.subject == "*" || f.subject.eq_ignore_ascii_case(&self.subject))
                    && (f.states.contains(&self.state)
                        || self.state == State::Purchased && f.states.contains(&State::Owned))
                    && (f.from.is_empty() || iso.as_ref().is_some_and(|d| d >= &f.from))
                    && (f.until.is_empty() || iso.as_ref().is_some_and(|d| d <= &f.until))
                    && f.topics.iter().any(|t| {
                        t == "*"
                            || self.name.eq_ignore_ascii_case(t)
                            || self.topics.iter().any(|a| a.eq_ignore_ascii_case(t))
                    })
            })
        {
            return None;
        }
        let session =
            evidence::turn(&record.memory.key).map_or(record.memory.key.as_str(), |(s, _, _)| s);
        let event = self.state == State::Completed;
        let mut fact = InventoryFact::new(
            &self.name,
            &self.quote,
            session,
            if event { day } else { None },
        );
        if event && day.is_none() {
            fact.undated_source = Some(record.memory.id.clone());
        }
        Some(fact)
    }
}

pub(in crate::qwen) type WindowAtoms = BTreeMap<String, Vec<Atom>>;

#[derive(Clone, Copy)]
struct Passage<'a> {
    id: &'a str,
    speaker: &'a str,
    text: &'a str,
}

impl Passage<'_> {
    fn subject(&self, proposed: String, state: State, name: &str) -> String {
        if !proposed.eq_ignore_ascii_case("user") {
            return proposed;
        }
        // A speaker may report another person's event. When the extracted verb
        // phrase immediately follows a named actor, that actor supplies the subject.
        if state == State::Completed
            && let Some((before, _)) = self.text.split_once(name)
        {
            let before = before.trim_end();
            if let Some(actor) = crate::retrieval::context::entities(before)
                .into_iter()
                .filter(|n| before.ends_with(n))
                .max_by_key(String::len)
            {
                return actor;
            }
        }
        if !self.speaker.is_empty()
            && !self.speaker.eq_ignore_ascii_case("user")
            && self.speaker != "用户"
            && !is_assistant(self.speaker)
        {
            return self.speaker.to_owned();
        }
        proposed
    }
}

const INSTRUCTION: &str = r#"List EVERYTHING each speaker actually owns, bought, did or has left to do. Read each numbered statement and copy each qualifying item name exactly from that statement. Include facts given as background to a question. Ignore recommendations and negated or hypothetical choices. A possession acquired from a shop counts as purchased. Identify the person as "user" for the user, otherwise copy the named person's name. Provide one or two common English category nouns in topics. For events copy an occurrence date phrase if given. The subject of an event is the person who did it. Copy the event as a short verb phrase. Example input: 0 user: I picked up a red oak desk at the flea market. 1 user: My colleague Asha won the relay on Tuesday. Example output: {"atoms":[{"source":0,"subject":"user","state":"purchased","name":"red oak desk","topics":["desk","furniture"],"day":""},{"source":1,"subject":"Asha","state":"completed","name":"won the relay","topics":["race","sport"],"day":"Tuesday"}]}"#;

fn batches<'a, 'p>(mut passages: &'a [Passage<'p>]) -> impl Iterator<Item = &'a [Passage<'p>]> {
    std::iter::from_fn(move || {
        if passages.is_empty() {
            return None;
        }
        let mut bytes = 0;
        let n = passages
            .iter()
            .take(36)
            .take_while(|p| {
                bytes += p.text.len() + p.speaker.len() + 20;
                bytes <= 3200
            })
            .count()
            .max(1);
        let (batch, rest) = passages.split_at(n);
        passages = rest;
        Some(batch)
    })
}

impl Splitter {
    pub(in crate::qwen) fn distill_atoms(
        &self,
        records: &[&Record],
        stop: &AtomicBool,
    ) -> Result<WindowAtoms> {
        let mut personal = Vec::new();
        let mut assistant = Vec::new();
        for &r in records {
            let speaker = speaker(&r.memory.body);
            let out = if is_assistant(speaker) {
                &mut assistant
            } else {
                &mut personal
            };
            out.extend(
                chunks(&r.memory.body)
                    .flat_map(evidence_sentences)
                    .map(|text| Passage {
                        id: &r.memory.id,
                        speaker,
                        text,
                    }),
            );
        }
        // Long assistant replies contain lists of recommendations and historical examples.
        // Select explicit personal evidence by sentence ID before naming any of those items.
        for batch in batches(&assistant) {
            let rows: Vec<_> = batch
                .iter()
                .enumerate()
                .map(|(i, p)| json!([i, p.text]))
                .collect();
            let schema = json!({"type":"object","required":["sources"],"additionalProperties":false,"properties":{
                "sources":{"type":"array","maxItems":batch.len(),"items":{"type":"integer","minimum":0,"maximum":batch.len()-1}}}});
            let value = self.router.background(stop, || self.complete(LlmRole::Distill,
                r#"These are sentences from an assistant's reply. Which sentences explicitly say that a conversation participant personally owns a named item, completed a named event, or has a specific outstanding task? Output just their source numbers. Exclude advice, instructions, hypotheticals, world knowledge and lists of suggested products. A generic assistant reply normally gives {"sources":[]}."#,
                &json!(rows).to_string(), schema, 192, None))?.ok_or_else(|| split_error("distiller stopped"))?;
            let selected: std::collections::BTreeSet<usize> =
                serde_json::from_value(value["sources"].clone()).map_err(split_error)?;
            personal.extend(selected.into_iter().filter_map(|i| batch.get(i).copied()));
        }
        let mut result = WindowAtoms::new();
        for batch in batches(&personal) {
            self.atom_batch(batch, stop, &mut result)?;
        }
        Ok(result)
    }

    fn atom_batch(
        &self,
        batch: &[Passage<'_>],
        stop: &AtomicBool,
        result: &mut WindowAtoms,
    ) -> Result<()> {
        let mut input = String::new();
        for (i, p) in batch.iter().enumerate() {
            use std::fmt::Write;
            let body = p
                .text
                .split_once(':')
                .filter(|(role, _)| role.trim() == p.speaker)
                .map_or(p.text, |(_, body)| body.trim());
            writeln!(input, "{i} {}: {body}", p.speaker).unwrap();
        }
        let schema = json!({"type":"object","required":["atoms"],"additionalProperties":false,"properties":{
            "atoms":{"type":"array","items":{"type":"object","additionalProperties":false,
                "required":["source","subject","state","name","topics","day"],"properties":{
                "source":{"type":"integer","minimum":0,"maximum":batch.len()-1},"subject":{"type":"string"},
                "state":{"enum":STATES},"name":{"type":"string"},"topics":{"type":"array","minItems":1,"maxItems":4,"items":{"type":"string"}},"day":{"type":"string"}}}}}});
        let literals = |v: Vec<String>| {
            v.iter()
                .map(|s| format!("{s:?}"))
                .collect::<Vec<_>>()
                .join(" | ")
        };
        let ids = literals((0..batch.len()).map(|n| n.to_string()).collect());
        let states = literals(STATES.iter().map(|s| format!("{s:?}")).collect());
        let request = |single: bool| {
            let mut schema = schema.clone();
            let tail = if single {
                schema["properties"]["atoms"]["maxItems"] = json!(1);
                ""
            } else {
                r#" ("," atom)*"#
            };
            let grammar = format!(
                r#"root ::= "{{\"atoms\":[" (atom{tail})? "]}}"
atom ::= "{{\"source\":" ({ids}) ",\"subject\":" string ",\"state\":" ({states}) ",\"name\":" string ",\"topics\":[" string ("," string){{0,3}} "],\"day\":" day "}}"
char ::= [^"\\\x00-\x1F] | "\\" ["\\/bfnrt]
string ::= "\"" char{{1,128}} "\""
day ::= "\"" char{{0,40}} "\""
"#
            );
            self.router.background(stop, || {
                let cap = Duration::from_secs(45);
                self.complete(
                    LlmRole::Distill,
                    INSTRUCTION,
                    &input,
                    SchemaSpec::Compact {
                        schema,
                        grammar,
                        fields: &[],
                    },
                    768,
                    Some((Instant::now() + cap, cap)),
                )
            })
        };
        let response = match request(false) {
            Err(CompletionError::Truncated) if batch.len() > 1 => {
                let (a, b) = batch.split_at(batch.len() / 2);
                self.atom_batch(a, stop, result)?;
                return self.atom_batch(b, stop, result);
            }
            // A provider can repeat the same named item even in one short sentence.
            // Retry with a single grounded row before abandoning the checkpoint.
            Err(CompletionError::Truncated) => request(true),
            outcome => outcome,
        };
        let value = response?.ok_or_else(|| split_error("distiller stopped"))?;
        for row in value["atoms"]
            .as_array()
            .ok_or_else(|| split_error("missing inventory atoms"))?
        {
            #[derive(Deserialize)]
            struct Entry {
                source: usize,
                name: String,
                state: State,
                subject: String,
                topics: Vec<String>,
                day: String,
            }
            let Entry {
                source,
                name,
                state,
                subject,
                topics,
                day,
            } = serde_json::from_value(row.clone()).map_err(split_error)?;
            let Some(p) = batch.get(source) else { continue };
            if name.trim().is_empty()
                || name.len() > 512
                || !p.text.contains(&name)
                || subject.trim().is_empty()
                || (!subject.eq_ignore_ascii_case("user")
                    && !p.text.contains(&subject)
                    && !p.speaker.eq_ignore_ascii_case(&subject))
                || topics.is_empty()
                || (!day.is_empty() && !p.text.contains(&day))
            {
                continue;
            }
            let subject = p.subject(subject, state, &name);
            let atom = Atom {
                name,
                quote: p.text.to_owned(),
                subject,
                state,
                topics,
                day,
            };
            if atom.attributed(p.speaker) {
                let rows = result.entry(p.id.to_owned()).or_default();
                if !rows.contains(&atom) {
                    rows.push(atom);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_named_actor_in_a_reported_event_takes_precedence_over_the_speaker() {
        let p = Passage {
            id: "1",
            speaker: "Caroline",
            text: "My colleague Mia joined the Atlas team.",
        };
        assert_eq!(
            p.subject("user".into(), State::Completed, "joined the Atlas team"),
            "Mia"
        );
        assert_eq!(p.subject("user".into(), State::Owned, "desk"), "Caroline");
    }

    #[test]
    fn an_assistant_product_list_does_not_establish_a_purchase() {
        let mut atom = Atom {
            name: "a wide-angle lens".into(),
            quote: "* a wide-angle lens (compatible option)".into(),
            subject: "user".into(),
            state: State::Purchased,
            topics: vec!["lens".into()],
            day: String::new(),
        };
        assert!(!atom.attributed("assistant"));
        atom.quote = "You could try a wide-angle lens.".into();
        assert!(!atom.attributed("assistant"));
        atom.state = State::Owned;
        assert!(!atom.attributed("assistant"));
        atom.state = State::Purchased;
        atom.quote = "You bought a wide-angle lens last month.".into();
        assert!(atom.attributed("assistant"));
        atom.quote = "你上周买了一枚广角镜头。".into();
        assert!(atom.attributed("助手"));
    }
}
