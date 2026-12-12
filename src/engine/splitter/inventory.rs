use serde_json::{Value, json};
use std::time::{Duration, Instant};

use super::{CHUNK_BYTES, Splitter, atoms};
use crate::Result;
use crate::engine::evidence::{Date, session_date};
use crate::engine::llm::{CompletionError, LlmRole, SchemaSpec};

macro_rules! inventory_protocol {
    () => { r#"Answer the inventory question by extracting concrete names that literally appear in the supplied sentences. Sources start at zero. Output {"facts":[[source,["name","another name"],"confirmed","event_day"]]} in compact JSON.
Use "confirmed" when the item matches the question's requested state. Use "excluded" when the state conflicts with the question. For a question about unfinished tasks, pending items are confirmed and finished items are excluded.
For purchased furniture, "I bought an oak dining table and a reading chair yesterday." yields {"facts":[[0,["oak dining table","reading chair"],"confirmed",""]]}.
For parcels still to send, "I still need to send the book. I already sent the vase." yields {"facts":[[0,["book"],"confirmed",""],[1,["vase"],"excluded",""]]}.
A specific identified model answers a 'what' question. For a single-day activity copy its occurrence day verbatim. For possessions always use "". If no sentence matches, return {"facts":[]}. Never invent names or dates."# };
}
pub(super) const FACT_INSTRUCTION: &str = inventory_protocol!();
pub(super) const SHORT_FACT_INSTRUCTION: &str = concat!(
    inventory_protocol!(),
    " Keep each independent source's mention on its own row."
);
pub(super) const FILTERED_FACT_INSTRUCTION: &str = r#"Extract facts answering the inventory question. Match the subject, topic and state of one numbered filter, including a fact mentioned in passing in a user's question. Use the state supported by the sentence. For an activity topic, extract the named result of doing it (for example, a pot I made in a ceramics class is evidence of completed pottery). For an acquisition, receiving or getting an item establishes acquired ownership without a price. Mere continuing ownership does not establish a new acquisition or repair. Ignore suggestions and hypothetical events. Copy the literal item or event name and any stated occurrence day. Use "" for an unknown day. Exclude known dates outside the matching filter. Return one row per source, state and filter: [source,["literal name"],"state","event_day",filter_index], with zero-based indices. Example: for a purchase filter at index 0 and source 2 "I bought an oak table yesterday", return {"facts":[[2,["oak table"],"purchased","yesterday",0]]}. Return {"facts":[]} when no source qualifies."#;
pub(super) const MATCH_INSTRUCTION: &str = "Cluster the confirmed inventory items within each date/domain bucket. Rows contain [ID,name,quote,session,event day]. Return one group ID per row in input order. Use the earliest ID of the very same instance within its bucket, otherwise its own ID. Distinct possessions, recurring events and items enumerated together stay separate.";

pub(in crate::engine) struct InventoryFact {
    pub(super) label: String,
    pub(super) quote: String,
    pub(super) session: String,
    pub(super) event_day: Option<Date>,
    pub(super) folded_label: String,
    pub(super) undated_source: Option<String>,
}

impl InventoryFact {
    pub(in crate::engine) fn new(
        label: &str,
        quote: &str,
        session: &str,
        event_day: Option<Date>,
    ) -> Self {
        Self {
            undated_source: None,
            folded_label: {
                let normalized = crate::retrieval::normalized_text(label).to_lowercase();
                let name = normalized
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| !w.is_empty() && !matches!(*w, "a" | "an" | "the"))
                    .collect::<Vec<_>>()
                    .join(" ");
                if name.is_empty() { normalized } else { name }
            },
            label: label.into(),
            quote: quote.into(),
            session: session.into(),
            event_day,
        }
    }
}

#[derive(Default)]
pub(in crate::engine) struct ExtractedChunk {
    pub facts: Vec<InventoryFact>,
    pub incomplete: bool,
}

pub(in crate::engine) struct InventoryChunk<'a> {
    pub text: &'a str,
    pub session: String,
    pub day: Option<Date>,
}

#[derive(Clone, Copy)]
pub(in crate::engine) struct InventoryQuery<'a> {
    pub question: &'a str,
    pub filters: &'a [atoms::Filter],
}

impl InventoryQuery<'_> {
    pub(in crate::engine) fn has_date_bound(self) -> bool {
        self.filters.iter().any(atoms::Filter::has_date_bound)
    }

    fn schema(self, sources: usize) -> SchemaSpec {
        let filtered = !self.filters.is_empty();
        let indices = (0..sources)
            .map(|i| format!("\"{i}\""))
            .collect::<Vec<_>>()
            .join(" | ");
        let statuses = if filtered {
            atoms::STATES
        } else {
            &["confirmed", "excluded"]
        };
        let status_rule = statuses
            .iter()
            .map(|s| format!(r#""\"{s}\"""#))
            .collect::<Vec<_>>()
            .join(" | ");
        let (filter_field, filter_rules) = if filtered {
            let alternatives = (0..self.filters.len())
                .map(|i| format!(r#""{i}""#))
                .collect::<Vec<_>>()
                .join(" | ");
            (r#" "," filter"#, format!("filter ::= {alternatives}\n"))
        } else {
            ("", String::new())
        };
        let grammar = format!(
            r#"root ::= "{{\"facts\":[" (fact ("," fact)*)? "]}}"
fact ::= "[" source ",[" name ("," name)* "]," status "," day{filter_field} "]"
status ::= {status_rule}
{filter_rules}source ::= {indices}
name ::= "\"" char+ "\""
day ::= "\"" char{{0,32}} "\""
char ::= [^"\\\x00-\x1F] | "\\" ["\\/bfnrt]
"#
        );
        let mut columns = vec![
            json!({"type":"integer","minimum":0,"maximum":sources-1}),
            json!({"type":"array","items":{"type":"string"}}),
            json!({"type":"string","enum":statuses}),
            json!({"type":"string"}),
        ];
        let fields: &'static [&str] = if filtered {
            columns.push(json!({"type":"integer","minimum":0,"maximum":self.filters.len()-1}));
            &["source", "items", "state", "event_day", "filter_index"]
        } else {
            &["source", "items", "status", "event_day"]
        };
        let schema = json!({"type":"object","properties":{"facts":{"type":"array","items":{
            "type":"array","minItems":columns.len(),"maxItems":columns.len(),"items":columns}}},
            "required":["facts"],"additionalProperties":false});
        SchemaSpec::Compact {
            schema,
            grammar,
            fields,
        }
    }
}

pub(super) const PASSAGE_BYTES: usize = 1800;
pub(super) const PASSAGE_SENTENCES: usize = 16;

fn passage(source: usize, text: &str, day: Option<Date>) -> Value {
    json!({"source":source, "date":day.map(|d| d.to_string()), "text":text})
}

// Include JSON escaping, source indices, dates and delimiters in the wire size.
// A single indivisible sentence may exceed the limit and is tried on its own.
fn batch_ranges(
    costs: impl Iterator<Item = (usize, usize)>,
    originals: usize,
    separate: impl Fn(usize) -> bool,
) -> Vec<std::ops::Range<usize>> {
    let (mut start, mut end, mut bytes, mut sentences) = (0, 0, 2, 0);
    let mut batches = Vec::new();
    for (size, count) in costs {
        if start < end
            && (separate(end)
                || separate(start)
                || end - start == originals
                || bytes + size > PASSAGE_BYTES
                || sentences + count > PASSAGE_SENTENCES)
        {
            batches.push(start..end);
            (start, bytes, sentences) = (end, 2, 0);
        }
        end += 1;
        bytes += size;
        sentences += count;
    }
    if start < end {
        batches.push(start..end);
    }
    batches
}

impl InventoryChunk<'_> {
    pub(in crate::engine) fn batches(
        chunks: &[Self],
        separate: impl Fn(usize) -> bool,
    ) -> Vec<std::ops::Range<usize>> {
        batch_ranges(
            chunks.iter().map(|c| {
                evidence_sentences(c.text).fold((0, 0), |(bytes, n), text| {
                    (
                        bytes
                            + passage(PASSAGE_SENTENCES - 1, text, c.day)
                                .to_string()
                                .len()
                            + 1,
                        n + 1,
                    )
                })
            }),
            4,
            separate,
        )
    }
}

pub(in crate::engine) fn single_sentence(text: &str) -> bool {
    let text = text.trim();
    text.len() <= 480
        && text.ends_with(['.', '?', '!', '。', '？', '！'])
        && evidence_sentences(text).nth(1).is_none()
}

enum Passages {
    OneOriginal,
    SeparateOriginals,
}

impl Splitter {
    pub(in crate::engine) fn extract_group(
        &self,
        query: InventoryQuery<'_>,
        chunks: &[InventoryChunk<'_>],
        deadline: Instant,
        retry_unsupported: bool,
    ) -> Result<Vec<ExtractedChunk>> {
        if chunks.len() > 1 {
            // Ground each generated item against one sentence, then scatter the
            // evidence back to its original chunk even when the group mixes lengths.
            let short = chunks.iter().all(|c| single_sentence(c.text));
            let mut sentences = Vec::new();
            let mut owners = Vec::new();
            for (owner, chunk) in chunks.iter().enumerate() {
                for text in evidence_sentences(chunk.text) {
                    owners.push(owner);
                    sentences.push(InventoryChunk {
                        text,
                        session: chunk.session.clone(),
                        day: chunk.day,
                    });
                }
            }
            if sentences.is_empty() {
                return Ok(chunks.iter().map(|_| ExtractedChunk::default()).collect());
            }
            let protocol = if short {
                Passages::SeparateOriginals
            } else {
                Passages::OneOriginal
            };
            match self.indexed_facts(
                protocol,
                query,
                &sentences,
                deadline,
                self.chunk_timeout.saturating_mul(2),
            ) {
                Ok((items, unsupported))
                    if retry_unsupported
                        && unsupported
                        && items.iter().all(Vec::is_empty)
                        && deadline.saturating_duration_since(Instant::now())
                            >= self.chunk_timeout =>
                {
                    // The model named evidence but assigned it to the wrong sentence.
                    // Ask about the individual originals, preserving their ownership.
                }
                Ok((items, _)) => {
                    let mut found: Vec<Vec<_>> = (0..chunks.len()).map(|_| Vec::new()).collect();
                    for (owner, items) in owners.into_iter().zip(items) {
                        found[owner].extend(items);
                    }
                    return Ok(found
                        .into_iter()
                        .map(|facts| ExtractedChunk {
                            facts,
                            incomplete: false,
                        })
                        .collect());
                }
                Err(CompletionError::Failed(error)) => return Err(error),
                Err(CompletionError::ContextLimit) => {}
                Err(CompletionError::Truncated)
                    if deadline.saturating_duration_since(Instant::now()) >= self.chunk_timeout => {
                }
                // A timed-out request can still be running on the server. Only retry
                // a truncated reply when a full single-chunk attempt fits.
                Err(CompletionError::Timeout | CompletionError::Truncated) => {
                    return Ok(chunks
                        .iter()
                        .map(|_| ExtractedChunk {
                            incomplete: true,
                            facts: Vec::new(),
                        })
                        .collect());
                }
            }
        }
        Ok(chunks
            .iter()
            .map(|c| self.extract_chunk(query, c.text, &c.session, c.day, deadline))
            .collect())
    }

    fn indexed_facts(
        &self,
        kind: Passages,
        query: InventoryQuery<'_>,
        chunks: &[InventoryChunk<'_>],
        deadline: Instant,
        cap: Duration,
    ) -> std::result::Result<(Vec<Vec<InventoryFact>>, bool), CompletionError> {
        let filtered = !query.filters.is_empty();
        let instruction = if filtered {
            FILTERED_FACT_INSTRUCTION
        } else {
            match kind {
                Passages::OneOriginal => FACT_INSTRUCTION,
                Passages::SeparateOriginals => SHORT_FACT_INSTRUCTION,
            }
        };
        let passages: Vec<_> = chunks
            .iter()
            .enumerate()
            .map(|(i, c)| passage(i, c.text, c.day))
            .collect();
        let mut input = json!({"question":query.question,"passages":passages});
        if filtered {
            input["filters"] = json!(query.filters);
        }
        let result = self.complete(
            LlmRole::Inventory,
            instruction,
            &input.to_string(),
            query.schema(chunks.len()),
            768,
            Some((deadline, cap)),
        )?;
        let mut found: Vec<Vec<_>> = (0..chunks.len()).map(|_| Vec::new()).collect();
        let mut unsupported = false;
        for item in result["facts"]
            .as_array()
            .ok_or_else(|| CompletionError::failed("missing facts"))?
        {
            // Built-in dialects use tuples or named objects. Older host callbacks
            // can also supply a single exact mention in the former object format.
            let (source, names, status, span, filter_index) = if let Some(parts) = item.as_array() {
                let [source, names, status, span, rest @ ..] = parts.as_slice() else {
                    return Err(CompletionError::failed("invalid inventory tuple"));
                };
                (
                    source,
                    names.as_array().map(Vec::as_slice),
                    status,
                    span,
                    rest.first(),
                )
            } else {
                let names = item["items"]
                    .as_array()
                    .map(Vec::as_slice)
                    .or_else(|| item.get("mention").map(std::slice::from_ref));
                (
                    &item["source"],
                    names,
                    item.get("state").unwrap_or(&item["status"]),
                    &item["event_day"],
                    item.get("filter_index"),
                )
            };
            let i = source
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n < chunks.len())
                .ok_or_else(|| CompletionError::failed("invalid inventory source"))?;
            let c = &chunks[i];
            let constraints = if filtered {
                let Some(filter) = filter_index
                    .and_then(Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok())
                    .and_then(|n| query.filters.get(n))
                else {
                    continue;
                };
                let Ok(state) = serde_json::from_value::<atoms::State>(status.clone()) else {
                    continue;
                };
                if !filter.allows_state(state) {
                    continue;
                }
                Some((filter, state))
            } else if status == "confirmed" {
                None
            } else {
                continue;
            };
            let names = names.ok_or_else(|| CompletionError::failed("missing inventory items"))?;
            let span = span.as_str().unwrap_or("").trim();
            for mention in names.iter().filter_map(Value::as_str) {
                let Some((quote, name)) = evidence_sentences(c.text)
                    .filter_map(|quote| verbatim_mention(quote, mention).map(|name| (quote, name)))
                    .min_by_key(|(quote, _)| !quote.contains(span))
                else {
                    unsupported = true;
                    continue;
                };
                let mut day = extracted_day(span, quote, c.day);
                if let Some((filter, state)) = constraints {
                    if day.is_some_and(|d| !filter.allows_day(&d.to_string())) {
                        continue;
                    }
                    if matches!(state, atoms::State::Owned | atoms::State::Purchased) {
                        day = None;
                    }
                }
                found[i].push(InventoryFact::new(name, quote.trim(), &c.session, day));
            }
        }
        Ok((found, unsupported))
    }

    pub(in crate::engine) fn extract_chunk(
        &self,
        query: InventoryQuery<'_>,
        part: &str,
        session: &str,
        session_day: Option<Date>,
        deadline: Instant,
    ) -> ExtractedChunk {
        // A filtered original can contain a self-report after several unrelated
        // sentences. Give it one source number and ground each name in its own
        // sentence below, so its attribution survives the surrounding discussion.
        if query.has_date_bound() && part.len() <= CHUNK_BYTES {
            let original = InventoryChunk {
                text: part,
                session: session.to_owned(),
                day: session_day,
            };
            match self.indexed_facts(
                Passages::OneOriginal,
                query,
                &[original],
                deadline,
                self.chunk_timeout,
            ) {
                Ok((items, _)) => {
                    return ExtractedChunk {
                        facts: items.into_iter().flatten().collect(),
                        incomplete: false,
                    };
                }
                // A long original may still fit sentence by sentence.
                Err(CompletionError::ContextLimit | CompletionError::Truncated) => {}
                Err(_) => {
                    return ExtractedChunk {
                        facts: Vec::new(),
                        incomplete: true,
                    };
                }
            }
        }
        let sentences: Vec<_> = evidence_sentences(part)
            .map(|text| InventoryChunk {
                text,
                session: session.to_owned(),
                day: session_day,
            })
            .collect();
        let costs = sentences.iter().map(|s| {
            (
                passage(PASSAGE_SENTENCES - 1, s.text, s.day)
                    .to_string()
                    .len()
                    + 1,
                1,
            )
        });
        let mut chunk = ExtractedChunk::default();
        for range in batch_ranges(costs, PASSAGE_SENTENCES, |_| false) {
            match self.indexed_facts(
                Passages::OneOriginal,
                query,
                &sentences[range],
                deadline,
                self.chunk_timeout,
            ) {
                Ok((items, _)) => chunk.facts.extend(items.into_iter().flatten()),
                Err(_) => chunk.incomplete = true,
            }
        }
        chunk
    }
}

// Bound each extraction prompt without silently dropping the rest of a long original.
pub(in crate::engine) fn chunks(mut body: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        if body.is_empty() {
            return None;
        }
        let mut end = CHUNK_BYTES.min(body.len());
        while !body.is_char_boundary(end) {
            end -= 1;
        }
        if end < body.len()
            && let Some((i, c)) = body[..end]
                .rmatch_indices(['。', '！', '？', '.', '!', '?', '\n'])
                .next()
        {
            end = i + c.len();
        }
        let (chunk, rest) = body.split_at(end);
        body = rest;
        Some(chunk)
    })
}

/// Return the literal source span. Chinese names sometimes lose the particle
/// 的 in model output. No content word, qualifier or negation may be skipped.
pub(super) fn verbatim_mention<'a>(quote: &'a str, mention: &str) -> Option<&'a str> {
    let mention = mention.trim();
    if mention.is_empty() || mention.len() > 180 {
        return None;
    }
    if let Some(start) = quote.find(mention) {
        return Some(&quote[start..start + mention.len()]);
    }
    let name: Vec<_> = mention.chars().filter(|&c| c != '的').collect();
    if name.len() < 4 || !name.iter().all(|c| ('\u{3400}'..='\u{9fff}').contains(c)) {
        return None;
    }
    for (start, _) in quote.match_indices(name[0]) {
        let mut required = name.iter();
        for (offset, c) in quote[start..].char_indices().filter(|&(_, c)| c != '的') {
            if required.next() != Some(&c) {
                break;
            }
            if required.len() == 0 {
                return Some(&quote[start..start + offset + c.len_utf8()]);
            }
        }
    }
    None
}

pub(super) fn extracted_day(span: &str, quote: &str, session: Option<Date>) -> Option<Date> {
    if let Some(day) = occurrence_day(span, quote, session) {
        return Some(day);
    }
    // Some model replies echo an ISO session date for a quoted relative day.
    // Resolve only one unambiguous expression in the actual sentence.
    session_date(span)?;
    let days: std::collections::BTreeSet<_> = [
        "今天",
        "昨天",
        "前天",
        "明天",
        "后天",
        "today",
        "yesterday",
        "tomorrow",
        "last night",
    ]
    .iter()
    .filter_map(|word| occurrence_day(word, quote, session))
    .collect();
    if days.len() == 1 {
        days.first().copied()
    } else {
        None
    }
}

// Only resolve time expressions the extractor can point to in the event's original sentence.
pub(super) fn occurrence_day(span: &str, quote: &str, session: Option<Date>) -> Option<Date> {
    let span = span.trim();
    if span.is_empty() || !quote.contains(span) {
        return None;
    }
    let text = span.to_lowercase();
    if let Some(date) = session_date(&text) {
        return Some(date);
    }
    let day = session?;
    for (prefix, offset) in [
        ("今天", 0),
        ("昨天", -1),
        ("前天", -2),
        ("明天", 1),
        ("后天", 2),
        ("today", 0),
        ("yesterday", -1),
        ("tomorrow", 1),
        ("last night", -1),
    ] {
        if let Some(suffix) = text.strip_prefix(prefix) {
            // Allow a time of day, but not an interval such as “昨天到今天”.
            if [
                "",
                "早上",
                "早晨",
                "上午",
                "中午",
                "下午",
                "傍晚",
                "晚上",
                "夜里",
                " morning",
                " afternoon",
                " evening",
                " night",
            ]
            .contains(&suffix)
            {
                return day.checked_add(time::Duration::days(offset));
            }
        }
    }
    None
}

// A source index lets multiple items share their exact quote without asking the
// model to generate the same long sentence for each item.
pub(in crate::engine) fn evidence_sentences(mut text: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        loop {
            if text.is_empty() {
                return None;
            }
            let end = text
                .char_indices()
                .find_map(|(i, c)| {
                    let end = i + c.len_utf8();
                    if c == '.' {
                        let word = text[..i]
                            .rsplit(|c: char| !c.is_ascii_alphabetic())
                            .next()
                            .unwrap();
                        if (word.len() == 1 && word.as_bytes()[0].is_ascii_uppercase())
                            || ["Dr", "Mr", "Mrs", "Ms", "Prof", "Sr", "Jr", "St"]
                                .iter()
                                .any(|title| word.eq_ignore_ascii_case(title))
                        {
                            return None;
                        }
                    }
                    match c {
                        '。' | '！' | '？' | '\n' => Some(end),
                        '.' | '!' | '?'
                            if text[end..].chars().next().is_none_or(char::is_whitespace) =>
                        {
                            Some(end)
                        }
                        _ => None,
                    }
                })
                .unwrap_or(text.len());
            let (sentence, rest) = text.split_at(end);
            text = rest;
            if !sentence.trim().is_empty() {
                return Some(sentence.trim());
            }
        }
    })
}
