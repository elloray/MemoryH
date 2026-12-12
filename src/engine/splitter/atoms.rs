//! Question-independent inventory evidence. Only the numbered original supplies names and dates.
use super::{
    CompletionError, InventoryFact, LlmRole, SchemaSpec, Splitter, chunks, evidence_sentences,
    occurrence_day, split_error,
};
use crate::engine::{QueryContext, evidence};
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
pub(in crate::engine) enum State {
    Owned,
    Purchased,
    Completed,
    Pending,
    Planned,
}

pub(super) const STATES: &[&str] = &["owned", "purchased", "completed", "pending", "planned"];

#[derive(Clone, Serialize, Deserialize, Debug, PartialEq, Eq)]
pub(in crate::engine) struct Atom {
    name: String,
    quote: String,
    subject: String,
    state: State,
    topics: Vec<String>,
    day: String,
}

#[derive(Serialize, Deserialize, Debug)]
pub(in crate::engine) struct Filter {
    pub(super) topics: Vec<String>,
    states: Vec<State>,
    subject: String,
    #[serde(default)]
    time_quote: String,
    from: String,
    until: String,
}

// Calendar arithmetic is deterministic only for a range explicitly tied to the
// question day. An event used as a boundary must be resolved from its evidence.
fn question_window_start(quote: &str, asked: time::Date) -> Option<time::Date> {
    let phrase = quote.to_ascii_lowercase();
    let words: Vec<_> = phrase.split_whitespace().collect();
    let range = words
        .strip_prefix(&["in"])
        .or_else(|| words.strip_prefix(&["over"]))
        .unwrap_or(&words);
    let range = range.strip_prefix(&["the"]).unwrap_or(range);
    let (count, unit) = match range {
        [
            "since",
            "the",
            "start" | "beginning",
            "of",
            "the" | "this",
            "year",
        ] => return time::Date::from_ordinal_date(asked.year(), 1).ok(),
        ["past", unit] => (1, *unit),
        ["past" | "last", amount @ .., unit] => {
            let count = match amount {
                ["a" | "one"] => 1,
                ["two"] => 2,
                ["three" | "few"] | ["a", "few"] => 3,
                ["four"] => 4,
                [number] => number.parse::<u32>().ok().filter(|n| *n > 0)?,
                _ => return None,
            };
            (count, *unit)
        }
        _ => return None,
    };
    match unit {
        "day" | "days" => asked.checked_sub(time::Duration::days(i64::from(count))),
        "week" | "weeks" => asked.checked_sub(time::Duration::weeks(i64::from(count))),
        "month" | "months" => {
            let index = i64::from(asked.year()) * 12 + asked.month() as i64 - 1 - i64::from(count);
            let year = i32::try_from(index.div_euclid(12)).ok()?;
            let month = time::Month::try_from((index.rem_euclid(12) + 1) as u8).ok()?;
            time::Date::from_calendar_date(year, month, asked.day().min(month.length(year))).ok()
        }
        _ => None,
    }
}

impl Filter {
    pub(super) fn resolve_window(&mut self, query: &str, asked: time::Date) {
        let quote = self.time_quote.trim();
        if query.contains(quote)
            && let Some(start) = question_window_start(quote, asked)
        {
            self.from = start.to_string();
            self.until = asked.to_string();
        }
    }

    pub(super) fn allows_state(&self, state: State) -> bool {
        self.states.contains(&state)
            || (state == State::Purchased && self.states.contains(&State::Owned))
    }

    pub(super) fn has_date_bound(&self) -> bool {
        !self.from.is_empty() || !self.until.is_empty()
    }

    pub(super) fn allows_day(&self, iso: &str) -> bool {
        (self.from.is_empty() || iso >= self.from.as_str())
            && (self.until.is_empty() || iso <= self.until.as_str())
    }
}

pub(super) fn filter_schema() -> Value {
    json!({"type":"array","minItems":1,"maxItems":4,"items":{"type":"object","additionalProperties":false,
        "required":["topics","states","subject","time_quote","from","until"],"properties":{
        "topics":{"type":"array","minItems":1,"maxItems":6,"items":{"type":"string"}},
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

fn has_word(text: &str, terms: &[&str]) -> bool {
    text.split(|c: char| !c.is_alphabetic())
        .any(|w| terms.iter().any(|term| w.eq_ignore_ascii_case(term)))
}

fn addressed(text: &str) -> bool {
    text.contains(['你', '您'])
        || text.contains("用户")
        || has_word(text, &["you", "your", "yours", "user"])
}

// Category tags are English common nouns. Accept a regular plural even if
// the planner ignored the singular instruction (camera/cameras, lens/lenses).
fn same_category(a: &str, b: &str) -> bool {
    let (plural, singular) = if a.len() > b.len() { (a, b) } else { (b, a) };
    if plural.eq_ignore_ascii_case(singular) {
        return true;
    }
    if singular.len() < 3 || !singular.is_ascii() || !plural.is_ascii() {
        return false;
    }
    let (base, suffix) = plural.split_at(singular.len());
    base.eq_ignore_ascii_case(singular)
        && (suffix.eq_ignore_ascii_case("s")
            || suffix.eq_ignore_ascii_case("es")
                && ["s", "x", "z", "ch", "sh"]
                    .iter()
                    .any(|ending| singular.to_ascii_lowercase().ends_with(ending)))
}

// A category at the end of an English item name also grounds a narrower
// phrase such as "rangefinder camera". "Camera bag" has a different head.
fn named_category(name: &str, topic: &str, allow_model_suffix: bool) -> bool {
    let mut terms = topic.split_whitespace().rev();
    let Some(head) = terms.next() else {
        return false;
    };
    let mut words = name.split_whitespace().rev().skip_while(|word| {
        allow_model_suffix
            && !same_category(word, head)
            && (word.bytes().any(|b| b.is_ascii_digit())
                || word.bytes().all(|b| b.is_ascii_uppercase()))
    });
    words.next().is_some_and(|word| same_category(word, head))
        && terms.all(|t| words.next().is_some_and(|w| w.eq_ignore_ascii_case(t)))
}

// Attribution is state- and subject-dependent. An unaddressed sentence can
// still describe a named person, and a modal can introduce an outstanding task.
// Skip simple impersonal instructions and headings, leaving ambiguous prose
// (including scripts without case) for the selector.
fn assistant_candidate(text: &str) -> bool {
    if addressed(text) {
        return true;
    }
    let body = text
        .split_once([':', '：'])
        .filter(|(role, _)| is_assistant(role.trim()))
        .map_or(text, |(_, body)| body.trim());
    let mut words = body
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| !w.is_empty());
    let Some(first) = words.next() else {
        return false;
    };
    let generic_lead = [
        "try", "consider", "use", "check", "avoid", "choose", "ensure", "look", "remember", "here",
        "these", "this", "the", "it",
    ];
    let simple = !body.contains([',', ';', '(', '—'])
        && !has_word(
            body,
            &[
                "who", "whose", "that", "when", "while", "and", "but", "since", "after", "before",
                "for", "with",
            ],
        );
    !(simple
        && generic_lead.iter().any(|w| first.eq_ignore_ascii_case(w))
        && words.all(|w| w.bytes().all(|b| b.is_ascii_lowercase())))
}

#[derive(Clone, Copy, PartialEq)]
pub(in crate::engine) enum TopicSupport {
    Tags,
    // The reranker scores the whole original. For mixed inventories,
    // ground the category in this particular item's name.
    StrongMixed,
    StrongSingle,
}

impl Atom {
    // An assistant listing a product supplies its name, but no link to the participant.
    // Require that link in the very same sentence, even when the model selected the row.
    fn attributed(&self, role: &str) -> bool {
        // A request to describe or compare named products does not establish ownership.
        // Apply this on reads too, since older snapshots can contain such model labels.
        if self.subject.eq_ignore_ascii_case("user")
            && matches!(self.state, State::Owned | State::Purchased)
            && self.quote.trim_end().ends_with('?')
            && has_word(
                &self.quote,
                &[
                    "information",
                    "compare",
                    "comparison",
                    "differences",
                    "recommend",
                ],
            )
            && !has_word(
                &self.quote,
                &[
                    "i",
                    "we",
                    "my",
                    "mine",
                    "our",
                    "ours",
                    "your",
                    "yours",
                    "own",
                    "owned",
                    "bought",
                    "purchased",
                    "acquired",
                    "ordered",
                    "received",
                    "got",
                    "have",
                ],
            )
        {
            return false;
        }
        if !is_assistant(role) || !self.subject.eq_ignore_ascii_case("user") {
            return true;
        }
        let quote = self.quote.to_ascii_lowercase();
        // A compatible product on a list needs a quoted acquisition, not just its name.
        if self.state == State::Purchased
            && !has_word(&self.quote, &["bought", "purchased", "acquired", "ordered"])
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
        addressed(&self.quote)
            && !(matches!(
                self.state,
                State::Owned | State::Purchased | State::Completed
            ) && (has_word(&self.quote, &["if", "could", "should", "might"])
                || ["如果", "假如", "不妨", "可以考虑"]
                    .iter()
                    .any(|s| self.quote.contains(s))))
    }

    pub(in crate::engine) fn fact(
        &self,
        record: &Record,
        context: &QueryContext,
        filters: &[Filter],
        support: TopicSupport,
    ) -> Option<InventoryFact> {
        if !self.attributed(
            record
                .memory
                .meta
                .as_ref()
                .and_then(|m| m.role.as_deref())
                .unwrap_or_else(|| speaker(&record.memory.body)),
        ) {
            return None;
        }
        let day = occurrence_day(&self.day, &self.quote, context.date_of(record));
        let iso = day.map(|d| d.to_string());
        if (matches!(self.state, State::Completed | State::Purchased)
            && context
                .cutoff_date()
                .zip(day)
                .is_some_and(|(asked, event)| event > asked))
            || !filters.iter().any(|f| {
                (f.subject == "*" || f.subject.eq_ignore_ascii_case(&self.subject))
                    && f.allows_state(self.state)
                    && iso.as_ref().map_or_else(
                        || f.from.is_empty() && f.until.is_empty(),
                        |d| f.allows_day(d),
                    )
                    && f.topics.iter().any(|t| {
                        t == "*"
                            || named_category(&self.name, t, support == TopicSupport::StrongMixed)
                            || self.topics.iter().any(|a| same_category(a, t))
                            || (!t.trim().is_empty() && support == TopicSupport::StrongSingle)
                    })
            })
        {
            return None;
        }
        let session = evidence::session_key(record);
        let event = self.state == State::Completed;
        let mut fact = InventoryFact::new(
            &self.name,
            &self.quote,
            &session,
            if event { day } else { None },
        );
        if event && day.is_none() {
            fact.undated_source = Some(record.memory.id.clone());
        }
        Some(fact)
    }
}

pub(in crate::engine) type WindowAtoms = BTreeMap<String, Vec<Atom>>;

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

const INSTRUCTION: &str = r#"Extract inventory facts. Each numbered sentence is independent, possibly from another conversation. Return {"atoms":[]} if there are no facts. Include actual possessions and purchases, completed events, and specific pending or planned tasks. Ignore suggestions, instructions, hypothetical or negated choices, and generic descriptions. A habit or preference alone does not establish a purchase, ownership, a completed event, or a task. For example, "I usually ride the train" yields {"atoms":[]}. Require a literal item name or short event phrase and evidence linking it to its subject in the same source. A user's question may state a qualifying fact as background. Use "user" for the user and copy a named person's name for another actor. Use one or two English category nouns. For events copy the occurrence date phrase if present, otherwise use an empty string. Write each supported item once, in source order, as [source,subject,state,name,topics,day].
Input: 0 user: I picked up a red oak desk at the flea market. 1 assistant: Consider a standing desk. 2 user: My colleague Asha won the relay on Tuesday.
Output: {"atoms":[[0,"user","purchased","red oak desk",["desk","furniture"],""],[2,"Asha","completed","won the relay",["race","sport"],"Tuesday"]]}"#;

const ROWS_PER_SOURCE: usize = 3;

// Each source gets a bounded run in a mixed batch. A source that fills its
// run is revisited on its own, without spending the other sources' budget.
fn atom_grammar(sources: usize, single_row: bool) -> String {
    use std::fmt::Write;
    let mut rules = if sources == 1 {
        let tail = if single_row { "" } else { r#" ("," atom)*"# };
        format!(
            r#"root ::= "{{\"atoms\":[" (atom{tail})? "]}}"
atom ::= "[0" fields
"#
        )
    } else {
        let mut rules = String::from(
            r#"root ::= "{\"atoms\":[" rows0? "]}"
"#,
        );
        for i in 0..sources {
            writeln!(rules, r#"atom{i} ::= "[{i}" fields"#).unwrap();
            write!(
                rules,
                r#"rows{i} ::= atom{i} ("," atom{i}){{0,{}}}"#,
                ROWS_PER_SOURCE - 1
            )
            .unwrap();
            let next = i + 1;
            if next < sources {
                write!(rules, r#" ("," rows{next})? | rows{next}"#).unwrap();
            }
            rules.push('\n');
        }
        rules
    };
    let states = STATES
        .iter()
        .map(|v| format!("{:?}", format!("{v:?}")))
        .collect::<Vec<_>>()
        .join(" | ");
    writeln!(rules, r#"fields ::= "," string "," ({states}) "," string ",[" string ("," string){{0,3}} "]," day "]"
char ::= [^"\\\x00-\x1F] | "\\" ["\\/bfnrt]
string ::= "\"" char{{1,128}} "\""
day ::= "\"" char{{0,40}} "\"""#).unwrap();
    rules
}

fn batches<'a, 'p>(
    mut passages: &'a [Passage<'p>],
    max_rows: usize,
) -> impl Iterator<Item = &'a [Passage<'p>]> {
    std::iter::from_fn(move || {
        if passages.is_empty() {
            return None;
        }
        let mut bytes = 0;
        let n = passages
            .iter()
            .take(max_rows)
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
    pub(in crate::engine) fn distill_atoms(
        &self,
        records: &[&Record],
        stop: &AtomicBool,
    ) -> Result<WindowAtoms> {
        let mut personal = Vec::new();
        let mut assistant = Vec::new();
        for &r in records {
            let speaker = speaker(&r.memory.body);
            let reply = is_assistant(speaker);
            let out = if reply { &mut assistant } else { &mut personal };
            out.extend(
                chunks(&r.memory.body)
                    .flat_map(evidence_sentences)
                    .filter(|text| !reply || assistant_candidate(text))
                    .map(|text| Passage {
                        id: &r.memory.id,
                        speaker,
                        text,
                    }),
            );
        }
        // Long assistant replies contain lists of recommendations and historical examples.
        // Select explicit personal evidence by sentence ID before naming any of those items.
        for batch in batches(&assistant, 36) {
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
        for batch in batches(&personal, 12) {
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
            "atoms":{"type":"array","items":{"type":"array","minItems":6,"maxItems":6,"items":[
                {"type":"integer","minimum":0,"maximum":batch.len()-1},{"type":"string"},
                {"enum":STATES},{"type":"string"},{"type":"array","minItems":1,"maxItems":4,"items":{"type":"string"}},{"type":"string"}]}}}});
        if let [p] = batch {
            let known: Vec<_> = result
                .get(p.id)
                .into_iter()
                .flatten()
                .filter(|a| a.quote == p.text)
                .map(|a| (&a.subject, a.state, &a.name, &a.day))
                .collect();
            if !known.is_empty() {
                input.push_str(&format!(
                    "Already recorded: {}. Return only additional facts.\n",
                    json!(known)
                ));
            }
        }
        let request = |single: bool| {
            let mut schema = schema.clone();
            if single {
                schema["properties"]["atoms"]["maxItems"] = json!(1);
            }
            let grammar = atom_grammar(batch.len(), single);
            self.router.background(stop, || {
                let cap = Duration::from_secs(45);
                self.complete(
                    LlmRole::Distill,
                    INSTRUCTION,
                    &input,
                    SchemaSpec::Compact {
                        schema,
                        grammar,
                        fields: &["source", "subject", "state", "name", "topics", "day"],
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
        let mut accepted = vec![0; batch.len()];
        for row in value["atoms"]
            .as_array()
            .ok_or_else(|| split_error("missing inventory atoms"))?
        {
            // Serde also accepts a sequence in declaration order. Older
            // callbacks can continue returning the equivalent named object.
            #[derive(Deserialize)]
            struct Entry {
                source: usize,
                subject: String,
                state: State,
                name: String,
                topics: Vec<String>,
                day: String,
            }
            let Entry {
                source,
                subject,
                state,
                name,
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
                    accepted[source] += 1;
                }
            }
        }
        if batch.len() > 1 {
            // A repeated or ungrounded answer can fill the grammar's quota.
            // Revisit only when the source yielded a full run of new facts.
            for (p, count) in batch.iter().zip(accepted) {
                if count == ROWS_PER_SOURCE {
                    self.atom_batch(std::slice::from_ref(p), stop, result)?;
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
    fn grounded_rolling_windows_use_the_question_day_and_clamp_calendar_months() {
        let asked = crate::engine::session_date("2024-03-31").unwrap();
        for (quote, from) in [
            ("past month", "2024-02-29"),
            ("since the start of the year", "2024-01-01"),
            ("last two months", "2024-01-31"),
            ("in the past few months", "2023-12-31"),
            ("over the past two weeks", "2024-03-17"),
        ] {
            let query = format!("What did I finish {quote}?");
            let mut f = filters(
                &query,
                &json!([{"subject":"user","topics":["task"],
                "states":["completed"],"time_quote":quote,"from":"","until":""}]),
            )
            .pop()
            .unwrap();
            f.resolve_window(&query, asked);
            assert_eq!(f.from, from);
            assert_eq!(f.until, "2024-03-31");
            assert!(f.allows_day(from) && f.allows_day(&f.until));
            assert!(!f.allows_day("2024-04-01"));
        }
        let query = "What did I finish before I moved?";
        for quote in ["before I moved", "past month", ""] {
            let mut f = filters(
                query,
                &json!([{"subject":"user","topics":["task"],
                "states":["completed"],"time_quote":quote,"from":"","until":""}]),
            )
            .pop()
            .unwrap();
            f.resolve_window(query, asked);
            assert!(f.from.is_empty() && f.until.is_empty());
        }
    }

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
    fn plural_categories_still_match_on_weak_or_unscored_originals() {
        assert!(same_category("cameras", "camera"));
        assert!(named_category(
            "Canon rangefinder camera",
            "rangefinder cameras",
            false
        ));
        assert!(!named_category("camera bag", "camera", false));
        assert!(!named_category("camera bag", "camera", true));
        assert!(named_category("Canon camera M6", "camera", true));
        assert!(named_category("Canon DSLR", "DSLR", true));
        assert!(same_category("Lens", "LENSES"));
        assert!(!same_category("camera", "camera bag"));
        assert!(!same_category("lens", "license"));
        assert!(!same_category("相机", "相机包"));
    }

    #[test]
    fn asking_about_a_named_product_does_not_attribute_it_to_the_user() {
        let mut atom = Atom {
            name: "Canon 7".into(),
            quote: "Can you provide more information about the Canon 7 and Canon 7s?".into(),
            subject: "user".into(),
            state: State::Purchased,
            topics: vec!["camera".into()],
            day: String::new(),
        };
        assert!(!atom.attributed("user"));
        atom.quote = "Can you provide more information about the Canon 7 I bought?".into();
        assert!(atom.attributed("user"));
    }

    #[test]
    fn strong_topic_support_preserves_subject_state_and_date_constraints() {
        let record = Record {
            memory: crate::Memory {
                meta: None,
                id: "r".into(),
                key: "D1:2".into(),
                source: "2025-03-10".into(),
                body: "user: I bought a Leica M6 yesterday.".into(),
            },
            revision: 1,
            supersedes: None,
        };
        let atom = Atom {
            name: "Leica M6".into(),
            quote: record.memory.body.clone(),
            subject: "user".into(),
            state: State::Purchased,
            topics: vec!["photography".into()],
            day: "yesterday".into(),
        };
        let f = Filter {
            topics: vec!["camera".into()],
            states: vec![State::Owned],
            subject: "user".into(),
            time_quote: String::new(),
            from: "2025-03-09".into(),
            until: "2025-03-09".into(),
        };
        let mut filters = [f];
        let mut context = QueryContext::default();
        let matches = |ctx: &QueryContext, filters: &[Filter], mode| {
            atom.fact(&record, ctx, filters, mode).is_some()
        };
        assert!(!matches(&context, &filters, TopicSupport::Tags));
        assert!(!matches(&context, &filters, TopicSupport::StrongMixed));
        assert!(matches(&context, &filters, TopicSupport::StrongSingle));
        context.question_date = crate::engine::session_date("2025-03-08");
        assert!(!matches(&context, &filters, TopicSupport::StrongSingle));
        let day = context.question_date.unwrap().midnight().assume_utc();
        context.question_date = None;
        context.as_of_ms = Some(day.unix_timestamp() * 1000);
        assert!(!matches(&context, &filters, TopicSupport::StrongSingle));
        context.as_of_ms = Some((day.unix_timestamp() + 86400) * 1000);
        assert!(matches(&context, &filters, TopicSupport::StrongSingle));
        context.as_of_ms = None;
        filters[0].subject = "Asha".into();
        assert!(!matches(&context, &filters, TopicSupport::StrongSingle));
        filters[0].subject = "*".into();
        filters[0].from = "2025-03-10".into();
        assert!(!matches(&context, &filters, TopicSupport::StrongSingle));
        filters[0].from.clear();
        filters[0].states = vec![State::Planned];
        assert!(!matches(&context, &filters, TopicSupport::StrongSingle));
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
