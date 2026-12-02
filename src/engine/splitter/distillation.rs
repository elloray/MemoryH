use super::{CompletionError, LlmRole, SchemaSpec, Splitter, split_error};
use crate::Result;
use crate::engine::{
    DistilledMeta, FacetDomain,
    distilled::{Draft, Line, lines},
    session_date,
};
use serde_json::json;
use std::fmt::Write;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum TimeCode {
    Plain,
    Event,
    Limit,
}

fn time_code(text: &str) -> TimeCode {
    let lower = text.to_lowercase();
    if lower
        .split(|c: char| !c.is_alphabetic())
        .any(|s| matches!(s, "until" | "through"))
        || ["截至", "为止", "到期"]
            .iter()
            .any(|word| lower.contains(word))
    {
        TimeCode::Limit
    } else if needs_date_resolution(&lower) {
        TimeCode::Event
    } else {
        TimeCode::Plain
    }
}

// A reference timestamp cannot be the event date of an explicitly different year.
fn relative_year_matches(
    text: &str,
    session: Option<crate::engine::Date>,
    event: &serde_json::Value,
) -> bool {
    let Some(day) = session else { return true };
    let lower = text.to_lowercase();
    let delta = if lower.contains("next year") || lower.contains("明年") {
        1
    } else if lower.contains("last year") || lower.contains("去年") {
        -1
    } else {
        return true;
    };
    let year = event
        .as_str()
        .and_then(|s| s.get(..4))
        .and_then(|s| s.parse::<i32>().ok());
    year == Some(day.year() + delta)
}

/// Each slot may cite only its own range. Formatting punctuation is literal:
/// the decoder spends no steps on indentation between tuple fields.
fn compact_grammar(sizes: &[usize], max_items: usize, dates: Option<&[Vec<TimeCode>]>) -> String {
    let keyed = dates.is_some();
    let kinds = sizes
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, _)| format!("entry{i}"))
        .collect::<Vec<_>>()
        .join(" | ");
    let extra = max_items * sizes.len() - 1;
    let list = if extra == 0 {
        "entry?".to_owned()
    } else {
        format!(r#"(entry ("," entry){{0,{extra}}})?"#)
    };
    let mut grammar = if keyed {
        let fields = (0..sizes.len())
            .map(|i| format!(r#""\"w{i}\":" block{i}"#))
            .collect::<Vec<_>>()
            .join(" \",\" ");
        format!("root ::= \"{{\" {fields} \"}}\"\n")
    } else {
        format!(
            r#"root ::= "{{\"memories\":[" {list} "]}}"
entry ::= {kinds}
"#
        )
    };
    grammar.push_str(include_str!("distill.gbnf"));
    let mut offset = 0;
    for (i, &count) in sizes.iter().enumerate() {
        if keyed {
            if count == 0 {
                writeln!(grammar, r#"block{i} ::= "\"full\"""#).unwrap();
            } else {
                writeln!(
                    grammar,
                    r#"block{i} ::= "\"full\"" | "[" (entry{i} ("," entry{i}){{0,3}})? "]""#
                )
                .unwrap();
            }
        }
        if count == 0 {
            continue;
        }
        let ids = |timed: Option<TimeCode>| {
            (0..count)
                .filter(|&n| timed.is_none_or(|expected| dates.unwrap()[i][n] == expected))
                .map(|n| format!(r#""{}""#, offset + n + 1))
                .collect::<Vec<_>>()
                .join(" | ")
        };
        if keyed {
            let mut entries = Vec::new();
            for (code, name, metadata) in [
                (
                    TimeCode::Plain,
                    "plain",
                    r#"observed "," domain "," labels ",null""#,
                ),
                (
                    TimeCode::Event,
                    "eventrow",
                    r#"observed "," domain "," labels "," event"#,
                ),
                (
                    TimeCode::Limit,
                    "timed",
                    r#"kind "," domain "," labels "," interval"#,
                ),
            ] {
                let choices = ids(Some(code));
                if choices.is_empty() {
                    continue;
                }
                writeln!(
                    grammar,
                    r#"{name}{i} ::= "[" ({choices}) "," {metadata} "]""#
                )
                .unwrap();
                entries.push(format!("{name}{i}"));
            }
            writeln!(grammar, "entry{i} ::= {}", entries.join(" | ")).unwrap();
        } else {
            writeln!(grammar, "id{i} ::= {}", ids(None)).unwrap();
            let more = if count > 1 {
                format!(r#" ("," id{i}){{0,5}}"#)
            } else {
                String::new()
            };
            writeln!(grammar, r#"entry{i} ::= "[[" id{i}{more} "]," fact"#).unwrap();
        }
        offset += count;
    }
    grammar
}

// Keep exact Unicode sentence slices and leave overlength statements to the full extractor.
fn source_sentences(text: &str, include_questions: bool) -> impl Iterator<Item = &str> {
    use unicode_segmentation::UnicodeSegmentation;
    text.unicode_sentences().map(str::trim).filter(move |s| {
        !s.is_empty()
            && (include_questions || !s.ends_with(['?', '？']))
            && s.chars().count() <= 240
    })
}

fn relative_time(lower: &str) -> bool {
    lower.split(|c: char| !c.is_alphabetic()).any(|w| {
        matches!(
            w,
            "ago" | "yesterday" | "today" | "tomorrow" | "last" | "next"
        )
    }) || [
        "今天",
        "昨天",
        "明天",
        "前天",
        "后天",
        "下周",
        "上周",
        "上个月",
        "下个月",
    ]
    .iter()
    .any(|day| lower.contains(day))
}

fn calendar_reference(lower: &str) -> bool {
    lower.split(|c: char| !c.is_alphanumeric()).any(|w| {
        matches!(
            w,
            "until"
                | "through"
                | "since"
                | "january"
                | "february"
                | "march"
                | "april"
                | "june"
                | "july"
                | "august"
                | "september"
                | "october"
                | "november"
                | "december"
        ) || (w.len() == 4 && w.bytes().all(|b| b.is_ascii_digit()))
    }) || ["月底", "截至", "之前", "到期", "年", "月"]
        .iter()
        .any(|p| lower.contains(p))
}

fn needs_date_resolution(sentence: &str) -> bool {
    let lower = sentence.to_lowercase();
    relative_time(&lower) || calendar_reference(&lower)
}

fn preceding_turn<'a>(
    previous: Option<&'a crate::Record>,
    current: &crate::Record,
) -> Option<&'a crate::Record> {
    let previous = previous?;
    match (
        crate::engine::evidence::turn(&previous.memory.key),
        crate::engine::evidence::turn(&current.memory.key),
    ) {
        (Some((s, n, _)), Some((t, m, _))) if s == t && n.checked_add(1) == Some(m) => {
            Some(previous)
        }
        (None, None) => Some(previous),
        _ => None,
    }
}

/// A compact candidate may contain an adjacent assistant question and its literal
/// user answer. Both immutable records are needed to make that evidence visible.
fn qa_question<'a>(
    previous: Option<&'a crate::Record>,
    answer: &crate::Record,
) -> Option<Line<'a>> {
    use unicode_segmentation::UnicodeSegmentation;
    let previous = preceding_turn(previous, answer)?;
    let (role, text) = previous.memory.body.split_once(':')?;
    let (speaker, reply) = answer.memory.body.split_once(':')?;
    let reply = reply.trim();
    if !(role.trim().eq_ignore_ascii_case("assistant") || role.trim() == "助手")
        || !(speaker.trim().eq_ignore_ascii_case("user") || speaker.trim() == "用户")
        || reply.is_empty()
        || reply.ends_with(['?', '？'])
        || reply.chars().count() > 56
        || reply.split_whitespace().count() > 8
    {
        return None;
    }
    let question = text.unicode_sentences().last()?.trim();
    if !question.ends_with(['?', '？'])
        || question.chars().count() + reply.chars().count() + 1 > 240
    {
        return None;
    }
    Some(Line {
        record: previous,
        text: question,
        tail: None,
    })
}

/// A compact citation may carry its immediately preceding statement as context.
/// Rust retains both verbatim slices and checks both versions during recall.
fn antecedent<'a>(
    previous: Option<&'a crate::Record>,
    current: &crate::Record,
    sentence: &str,
) -> Option<Line<'a>> {
    let lower = sentence.to_lowercase();
    if !(lower
        .split_whitespace()
        .next()
        .is_some_and(|w| matches!(w, "he" | "she" | "it" | "they" | "his" | "her" | "their"))
        || lower.starts_with(['他', '她', '它']))
    {
        return None;
    }
    let previous = preceding_turn(previous, current)?;
    let body = previous.memory.body.trim();
    let text = body
        .split_once(':')
        .filter(|(role, _)| {
            matches!(
                role.trim().to_ascii_lowercase().as_str(),
                "user" | "assistant" | "用户" | "助手"
            )
        })
        .map_or(body, |(_, s)| s);
    use unicode_segmentation::UnicodeSegmentation;
    let last = text.unicode_sentences().last()?.trim();
    if last.is_empty() || last.chars().count() + 1 + sentence.chars().count() > 240 {
        return None;
    }
    Some(Line {
        record: previous,
        text: last,
        tail: None,
    })
}

pub(in crate::engine) fn needs_full_window(rows: &[crate::Record]) -> bool {
    rows.iter().enumerate().any(|(i, r)| {
        let (role, text) = r
            .memory
            .body
            .split_once(':')
            .filter(|(r, _)| {
                matches!(
                    r.trim().to_ascii_lowercase().as_str(),
                    "user" | "assistant" | "用户" | "助手"
                )
            })
            .unwrap_or(("", &r.memory.body));
        // A user question can contain a personal premise. Quotation-only extraction
        // omits questions, so give those turns to the line-grounded protocol up front.
        if (role.trim().eq_ignore_ascii_case("user") || role.trim() == "用户")
            && text.contains(['?', '？'])
        {
            return true;
        }
        !matches!(
            role.trim().to_ascii_lowercase().as_str(),
            "assistant" | "助手"
        ) && source_sentences(text, false).take(3).any(|s| {
            let lower = s
                .trim_start_matches(|c: char| !c.is_alphabetic() && !c.is_numeric())
                .to_lowercase();
            let first = lower
                .split(|c: char| !c.is_alphabetic())
                .next()
                .unwrap_or("");
            let antecedent = matches!(
                first,
                "he" | "she" | "it" | "they" | "his" | "her" | "their"
            ) || lower.starts_with(['他', '她', '它']);
            // An ISO interval can use the compact date protocol. A relative date
            // elsewhere in the same sentence still needs the full calendar.
            (antecedent && qa_question(i.checked_sub(1).map(|j| &rows[j]), r).is_none())
                || relative_time(&lower)
                || (calendar_reference(&lower)
                    && !s.as_bytes().windows(10).any(|b| {
                        std::str::from_utf8(b)
                            .ok()
                            .is_some_and(crate::engine::distilled::day)
                    }))
        })
    })
}

impl Splitter {
    pub(in crate::engine) fn distill(
        &self,
        windows: &[&[crate::Record]],
        revision: u64,
        stop: &std::sync::atomic::AtomicBool,
    ) -> Result<Vec<Vec<(String, DistilledMeta)>>> {
        if windows.iter().any(|rows| rows.len() > 1) {
            return self.distill_sessions(windows, revision, stop);
        }
        self.distill_grounded(windows, revision, stop)
    }

    fn distill_grounded(
        &self,
        windows: &[&[crate::Record]],
        revision: u64,
        stop: &std::sync::atomic::AtomicBool,
    ) -> Result<Vec<Vec<(String, DistilledMeta)>>> {
        let total = windows.iter().map(|w| w.len()).sum();
        let excerpts: Vec<_> = windows.iter().map(|rows| lines(rows, total)).collect();
        if excerpts.iter().all(Vec::is_empty) {
            return Ok(vec![Vec::new(); windows.len()]);
        }
        let mut offset = 0;
        let mut turns = Vec::new();
        for block in &excerpts {
            let mut rows = Vec::new();
            let mut calendar = Vec::new();
            let mut previous_day = None;
            for line in block {
                offset += 1;
                let text = line
                    .tail
                    .map_or_else(|| json!(line.text), |tail| json!([line.text, tail]));
                rows.push(json!([offset, text]));
                let day = session_date(&line.record.memory.source);
                if day != previous_day {
                    calendar.push(json!([offset, day.map(|day| day.to_string())]));
                    previous_day = day;
                }
            }
            turns.push(json!({"lines":rows,"calendar":calendar}));
        }
        let mut schema = json!({"type":"object","required":["memories"],"additionalProperties":false,"properties":{"memories":{"type":"array","maxItems":4*windows.len(),"items":{"type":"array","minItems":6,"maxItems":6,"items":[
            {"type":"array","minItems":1,"maxItems":6,"items":{"type":"integer","minimum":1,"maximum":offset}},
            {"enum":["episodic","relation","preference","foresight"]},{"enum":["diet","health","work","tech","travel","home","social","finance","hobby","other"]},
            {"type":"string","minLength":1,"maxLength":240},{"type":"array","maxItems":6,"items":{"type":"string","maxLength":64}},
            {"anyOf":[{"type":"null"},{"type":"string"},{"type":"array","minItems":4,"maxItems":4,"items":{"type":"string"}}]}
        ]}}}});
        let prompt = r#"Return one flat JSON list {"memories":[tuple,...]}. Read every conversation separately and cite only its own line IDs. Keep a user's repeatable choices, habitual likes and avoidance as preference, even if mentioned only once. Food, drinks and meal timing are diet, even at work or for health reasons. A session timestamp is not an event date. Example tuple: [[3],"preference","diet","The user drinks tea during meetings.",["tea"],null]. Each memory tuple is [supporting line IDs,kind,domain,one brief standalone sentence in the original language,specific topics,dates]. Rows are [ID,text]; long text has separate exact opening and closing excerpts. Cite all required lines including pronoun antecedents. Keep negation and tentative plans. Kind is episodic for an event, relation for a link, preference for a choice/habit, foresight for an explicitly time-limited plan. Each calendar entry applies from its line until the next entry and only resolves relative time. Dates is normally null. Use an ISO date string for an explicitly dated event, or [event date or empty string,inclusive start day,end day,verbatim limit quote] for a temporary constraint. Never copy a date from an example or treat a calendar timestamp as an event by default."#;
        let input = serde_json::to_string(&turns).map_err(split_error)?;
        let sizes: Vec<_> = excerpts.iter().map(Vec::len).collect();
        let request = |schema, max_items| {
            let timeout = Duration::from_secs(30);
            self.router
                .background(stop, || {
                    self.complete(
                        LlmRole::Distill,
                        prompt,
                        &input,
                        SchemaSpec::Compact {
                            schema,
                            grammar: compact_grammar(&sizes, max_items, None),
                            fields: &["sources", "kind", "domain", "body", "topics", "time"],
                        },
                        640,
                        Some((Instant::now() + timeout, timeout)),
                    )
                })?
                .ok_or_else(|| CompletionError::failed("distiller stopped"))
        };
        let response = match request(schema.clone(), 4) {
            Err(CompletionError::Truncated) if windows.len() > 1 => {
                let (a, b) = windows.split_at(windows.len() / 2);
                let mut result = self.distill_grounded(a, revision, stop)?;
                result.extend(self.distill_grounded(b, revision, stop)?);
                return Ok(result);
            }
            Err(CompletionError::Truncated) => {
                schema["properties"]["memories"]["maxItems"] = json!(1);
                request(schema, 1)?
            }
            result => result?,
        };
        let mut offset = 0;
        let mut results = Vec::with_capacity(windows.len());
        for (block, rows) in excerpts.iter().zip(windows) {
            let entries = response["memories"]
                .as_array()
                .ok_or_else(|| split_error("missing conversation memories"))?;
            let mut grounded: Vec<_> = entries
                .iter()
                .filter_map(|entry| Draft::from_tuple(entry, offset, block.len()))
                .filter_map(|draft| draft.ground(block, revision))
                .take(4)
                .collect();
            // Packed generation occasionally copies a neighbouring domain label.
            // Ask about the original window alone when the model contradicts its
            // own unambiguous topic labels; keep grounded facts if that retry is empty.
            let conflict = grounded.iter().any(|(_, meta)| {
                let topic = FacetDomain::from_topics(&meta.topics);
                topic != FacetDomain::Other && topic != meta.domain
            });
            let missing = grounded.is_empty();
            if windows.len() > 1 && !block.is_empty() && (missing || conflict) {
                let independent = self
                    .distill_grounded(&[rows], revision, stop)?
                    .pop()
                    .unwrap();
                if !independent.is_empty() {
                    grounded = independent;
                }
            }
            results.push(grounded);
            offset += block.len();
        }
        Ok(results)
    }
    /// A self-contained statement can be returned by sentence ID. Resolve that ID
    /// locally, so the decoder spends no tokens copying it and cannot alter a name,
    /// number or negation. Full extraction handles cross-turn and dated facts.
    fn distill_sessions(
        &self,
        windows: &[&[crate::Record]],
        revision: u64,
        stop: &std::sync::atomic::AtomicBool,
    ) -> Result<Vec<Vec<(String, DistilledMeta)>>> {
        if windows.len() == 1 && needs_full_window(windows[0]) {
            self.distill_grounded(windows, revision, stop)
        } else {
            self.distill_compact(windows, revision, stop)
        }
    }

    fn distill_compact(
        &self,
        windows: &[&[crate::Record]],
        revision: u64,
        stop: &std::sync::atomic::AtomicBool,
    ) -> Result<Vec<Vec<(String, DistilledMeta)>>> {
        let mut blocks = Vec::new();
        let mut input = String::new();
        let mut properties = serde_json::Map::new();
        let mut keys = Vec::new();
        let mut count = 0;
        for (i, rows) in windows.iter().enumerate() {
            let key = format!("w{i}");
            writeln!(input, "{key}").unwrap();
            let mut sentences = Vec::new();
            let mut questions = Vec::new();
            let mut reference_day = None;
            let first = count + 1;
            for (j, record) in rows.iter().enumerate() {
                let day = session_date(&record.memory.source);
                if day != reference_day {
                    writeln!(
                        input,
                        "Reference day: {}",
                        day.map_or_else(|| "unknown".into(), |d| d.to_string())
                    )
                    .unwrap();
                    reference_day = day;
                }
                let text = record.memory.body.trim();
                let (role, text) = text
                    .split_once(':')
                    .filter(|(r, _)| {
                        matches!(
                            r.trim().to_ascii_lowercase().as_str(),
                            "user" | "assistant" | "用户" | "助手"
                        )
                    })
                    .unwrap_or(("", text));
                let start = sentences.len();
                if !matches!(
                    role.trim().to_ascii_lowercase().as_str(),
                    "assistant" | "助手"
                ) {
                    for sentence in source_sentences(text, windows.len() > 1).take(3) {
                        count += 1;
                        let previous = j.checked_sub(1).map(|p| &rows[p]);
                        let question = qa_question(previous, record)
                            .or_else(|| antecedent(previous, record, sentence));
                        if let Some(q) = &question {
                            writeln!(input, "{count} Prior: {} Reply: {sentence}", q.text).unwrap();
                        } else {
                            writeln!(input, "{count} {sentence}").unwrap();
                        }
                        questions.push(question);
                        sentences.push(Line {
                            record,
                            text: sentence,
                            tail: None,
                        });
                    }
                }
                if sentences.len() == start {
                    writeln!(
                        input,
                        "Context: {}",
                        text.chars()
                            .take(if windows.len() > 1 { 64 } else { 120 })
                            .collect::<String>()
                    )
                    .unwrap();
                }
            }
            let codes = json!({"type":"array","minItems":5,"maxItems":5,"items":[
                {"type":"integer","minimum":first,"maximum":count.max(first)},
                {"enum":["episodic","relation","preference","foresight"]},{"enum":["diet","health","work","tech","travel","home","social","finance","hobby","other"]},
                {"type":"array","maxItems":2,"items":{"type":"string","maxLength":64}},{"anyOf":[{"type":"null"},{"type":"string"},{"type":"array","minItems":4,"maxItems":4,"items":{"type":"string"}}]}]});
            let shape = if sentences.is_empty() {
                json!({"const":"full"})
            } else {
                json!({"anyOf":[{"const":"full"},{"type":"array","maxItems":4,"items":codes}]})
            };
            keys.push(key.clone());
            properties.insert(key, shape);
            blocks.push((sentences, questions));
        }
        // A pack of long, independently valid quotations can still overflow a
        // planner slot. Split at session boundaries and regenerate local IDs.
        if input.len() > 8_000 {
            if windows.len() == 1 {
                return Ok(vec![self.distill_full(windows[0], stop, revision)?]);
            }
            let (left, right) = windows.split_at(windows.len() / 2);
            let mut groups = self.distill(left, revision, stop)?;
            groups.extend(self.distill(right, revision, stop)?);
            return Ok(groups);
        }
        let sizes: Vec<_> = blocks.iter().map(|(block, _)| block.len()).collect();
        let dates: Vec<Vec<_>> = blocks
            .iter()
            .map(|(block, questions)| {
                block
                    .iter()
                    .zip(questions)
                    .map(|(l, q)| {
                        time_code(l.text)
                            .max(q.as_ref().map_or(TimeCode::Plain, |q| time_code(q.text)))
                    })
                    .collect()
            })
            .collect();
        let prompt = r#"Index each conversation w0, w1, etc. independently. A numbered passage is a quotation or a Q/A pair. Selecting a pair cites both original turns together. Select personal facts, possessions, preferences or completed events by ID. Ignore requests for general information. A question can be evidence only for a concrete personal premise explicitly stated in it. Search the later turns for specific possessions, names, dates and actual choices. Select up to four distinct facts in each window. For each return [sentence ID,kind,domain,[one or two topic words],time]. For example, a statement about owning a Canon EOS is relation,tech; liking tea is preference,diet. A general question about cameras supplies no personal fact. Use foresight ONLY for an explicit time-limited restriction. Time is normally null. An explicit event date uses YYYY-MM or YYYY-MM-DD. For a temporary restriction use ["",inclusive start day,end day,exact time-limit phrase]. Reference dates only resolve relative times. Use relation for ownership or relationships, preference for lasting choices, episodic for events. Choose the actual domain of the fact. Use diet for food and drinks. Preserve the speaker's meaning. Select only quotations that make sense alone. Use "full" only when a concrete personal fact cannot be represented by the supplied quotations or a numbered Q/A pair. Use [] if the conversation has no personal facts. Ignore generic questions and advice. Return one JSON field per conversation."#;
        let schema = json!({"type":"object","properties":properties,"required":keys,"additionalProperties":false});
        let timeout = Duration::from_secs(30);
        let reply = if count == 0 {
            None
        } else {
            let call = self.router.background(stop, || {
                self.complete(
                    LlmRole::Distill,
                    prompt,
                    &input,
                    SchemaSpec::Compact {
                        schema,
                        grammar: compact_grammar(&sizes, 4, Some(&dates)),
                        fields: &["sentence", "kind", "domain", "topics", "time"],
                    },
                    640,
                    Some((Instant::now() + timeout, timeout)),
                )
            });
            match call {
                Ok(Some(value)) => Some(value),
                Err(CompletionError::Truncated) => None,
                Err(e) => return Err(e.into()),
                Ok(None) => return Err(split_error("distiller stopped")),
            }
        };
        let mut groups = Vec::new();
        let mut recover = Vec::new();
        let mut offset = 0;
        for (i, (block, questions)) in blocks.into_iter().enumerate() {
            let entries = reply.as_ref().and_then(|v| v[format!("w{i}")].as_array());
            let mut atoms = Vec::new();
            let mut dated = false;
            if let Some(entries) = entries {
                let mut seen = std::collections::BTreeSet::new();
                for entry in entries.iter().take(4) {
                    let Some(fields) = entry.as_array().filter(|fields| fields.len() == 5) else {
                        continue;
                    };
                    let Some(local) = fields[0]
                        .as_u64()
                        .and_then(|id| usize::try_from(id).ok())
                        .and_then(|id| id.checked_sub(offset + 1))
                    else {
                        continue;
                    };
                    let Some(line) = block.get(local) else {
                        continue;
                    };
                    let time = &fields[4];
                    let lower = line.text.to_lowercase();
                    let code = dates[i][local];
                    let antecedent = lower
                        .split_whitespace()
                        .next()
                        .is_some_and(|w| matches!(w, "he" | "she" | "it" | "they"))
                        || ["他", "她", "它"].iter().any(|w| lower.starts_with(w));
                    if (antecedent && questions[local].is_none())
                        || (code == TimeCode::Limit && !time.is_array())
                        || (time.is_array() && code != TimeCode::Limit)
                        || !relative_year_matches(
                            line.text,
                            session_date(&line.record.memory.source),
                            time,
                        )
                        || (!time.is_null() && code == TimeCode::Plain)
                        || (time.is_null() && (fields[1] == "foresight" || code != TimeCode::Plain))
                        || time.as_array().is_some_and(|w| {
                            w.get(3)
                                .and_then(|q| q.as_str())
                                .is_none_or(|q| !needs_date_resolution(q))
                        })
                    {
                        dated = true;
                        continue;
                    }
                    let mut support = Vec::with_capacity(2);
                    let body = if let Some(q) = &questions[local] {
                        support.push(Line {
                            record: q.record,
                            text: q.text,
                            tail: None,
                        });
                        format!("{} {}", q.text, line.text)
                    } else {
                        line.text.to_owned()
                    };
                    support.push(Line {
                        record: line.record,
                        text: line.text,
                        tail: None,
                    });
                    let ids: Vec<_> = (1..=support.len()).collect();
                    let tuple = json!([ids, fields[1], fields[2], body, fields[3], time]);
                    match Draft::from_tuple(&tuple, 0, support.len())
                        .and_then(|d| d.ground(&support, revision))
                    {
                        Some(atom) if seen.insert(local) => atoms.push(atom),
                        None if !time.is_null() => dated = true,
                        _ => {}
                    }
                }
            }
            let needs_full = dated
                || entries.is_none_or(|items| !items.is_empty() && atoms.is_empty())
                || (windows.len() == 1
                    && atoms.is_empty()
                    && block.iter().any(|l| {
                        let s = l.text.to_lowercase();
                        s.split(|c: char| !c.is_alphabetic())
                            .any(|w| matches!(w, "i" | "my" | "we" | "our"))
                            || s.contains('我')
                    }));
            if needs_full {
                recover.push(i);
            }
            groups.push(atoms);
            offset += block.len();
        }
        if !recover.is_empty() {
            let unresolved: Vec<_> = recover.iter().map(|&i| windows[i]).collect();
            let recovered = if unresolved.len() == 1 {
                vec![self.distill_full(unresolved[0], stop, revision)?]
            } else {
                self.distill_grounded(&unresolved, revision, stop)?
            };
            for (i, fresh) in recover.into_iter().zip(recovered) {
                // Keep individually grounded citations even if resolving another fact fails.
                for fact in fresh {
                    if !groups[i].iter().any(|(body, metadata)| {
                        *body == fact.0 && metadata.source_ids == fact.1.source_ids
                    }) {
                        groups[i].push(fact);
                    }
                }
            }
        }
        Ok(groups)
    }

    fn distill_full(
        &self,
        rows: &[crate::Record],
        stop: &std::sync::atomic::AtomicBool,
        revision: u64,
    ) -> Result<Vec<(String, DistilledMeta)>> {
        let lines = lines(rows, rows.len());
        if lines.is_empty() {
            return Ok(Vec::new());
        }
        let turns: Vec<_> = lines.iter().enumerate().map(|(i,line)| json!({
            "line":i+1,"session_date":session_date(&line.record.memory.source).map(|d| d.to_string()),"text":line.tail.map_or_else(|| line.text.to_owned(), |tail| format!("{} … {tail}", line.text))
        })).collect();
        let source = json!({"type":"integer","minimum":1,"maximum":lines.len()});
        let schema = json!({"type":"object","properties":{"memories":{"type":"array","maxItems":4,"items":{
            "type":"object","properties":{"sources":{"type":"array","minItems":1,"maxItems":6,"items":source},
            "kind":{"enum":["episodic","relation","preference","foresight"]},"domain":{"enum":["diet","health","work","tech","travel","home","social","finance","hobby","other"]},"body":{"type":"string"},
            "topics":{"type":"array","items":{"type":"string"},"maxItems":6},"event_date":{"type":"string"},"valid_from":{"type":"string"},"valid_until":{"type":"string"},"limit_quote":{"type":"string"}},
            "required":["sources","kind","domain","body","topics"],"additionalProperties":false}}},
            "required":["memories"],"additionalProperties":false});
        let prompt = r#"You write standalone memory sentences from conversations. Each body must state what happened or what the person prefers, in the dialogue's language. Produce up to four different memories. List the numeric line IDs supporting every detail, including the lines that supply names for pronouns. Use only the displayed lines. Keep negation and tentative plans. Classify a repeated choice or avoidance as a preference. Choose the domain of the choice itself: food, drink and fasting belong to diet even at work or when motivated by health. Use health for symptoms or treatment. Use specific topics for the details. Skip greetings and generic advice.
One supported statement is sufficient, including in a one-line window. Example: 1 "I avoid peanuts." -> {"memories":[{"body":"The user avoids peanuts.","domain":"diet","kind":"preference","sources":[1],"topics":["peanuts"]}]}.
When a fact spans turns, cite each required line. Example: 1 "Mia is my cousin." 2 "She joined Acme on 2025-03-10." -> {"memories":[{"body":"Mia, the user's cousin, joined Acme on 2025-03-10.","domain":"work","kind":"episodic","event_date":"2025-03-10","sources":[1,2],"topics":["employment"]}]}.
Assign kind and domain independently for each fact.
Use episodic for events, relation for entity links, preference for preferences/habits, foresight for explicitly time-limited plans. Use an event_date (YYYY-MM-DD or YYYY-MM) only for a dated event. Interpret relative dates using the session date. Omit date fields and limit_quote when they do not apply. A temporary constraint requires a verbatim limit_quote and both inclusive ISO days. Keep each entry brief. A recurring time of day or day of the week is a habit, not a validity window. The session timestamp alone never limits a preference. Return {"memories":[]} if no supported fact exists."#;
        let timeout = Duration::from_secs(30);
        let input = serde_json::to_string(&turns).map_err(split_error)?;
        let request = |schema| {
            self.router
                .background(stop, || {
                    self.complete(
                        LlmRole::Distill,
                        prompt,
                        &input,
                        schema,
                        640,
                        Some((Instant::now() + timeout, timeout)),
                    )
                })?
                .ok_or_else(|| CompletionError::failed("distiller stopped"))
        };
        let response = match request(schema.clone()) {
            Err(CompletionError::Truncated) => {
                // A long generation must not strand the durable cursor at this window.
                let mut single = schema;
                single["properties"]["memories"]["maxItems"] = json!(1);
                request(single)?
            }
            result => result?,
        };
        let entries = response["memories"]
            .as_array()
            .ok_or_else(|| split_error("missing memories"))?;
        Ok(entries
            .iter()
            .filter_map(|entry| serde_json::from_value::<Draft>(entry.clone()).ok())
            .filter_map(|draft| draft.ground(&lines, revision))
            .collect())
    }
}

#[cfg(test)]
mod temporal_tests {
    use super::*;

    #[test]
    fn compact_dates_distinguish_event_years_from_explicit_limits() {
        let reference = session_date("2022-09-01");
        let wedding = "My friend is getting married next year.";
        assert!(matches!(time_code(wedding), TimeCode::Event));
        assert!(!relative_year_matches(
            wedding,
            reference,
            &json!("2022-09-01")
        ));
        assert!(relative_year_matches(wedding, reference, &json!("2023-04")));
        assert!(matches!(
            time_code("I can only work until 2022-09-10."),
            TimeCode::Limit
        ));
        assert!(matches!(time_code("I own a camera."), TimeCode::Plain));
    }
}
