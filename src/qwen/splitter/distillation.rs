use super::{CompletionError, LlmRole, SchemaSpec, Splitter, split_error};
use crate::Result;
use crate::qwen::{
    DistilledMeta, FacetDomain,
    distilled::{Draft, Line, lines},
    session_date,
};
use serde_json::json;
use std::fmt::Write;
use std::time::{Duration, Instant};

/// Each slot may cite only its own range. Formatting punctuation is literal:
/// the decoder spends no steps on indentation between tuple fields.
fn compact_grammar(sizes: &[usize], max_items: usize, dates: Option<&[Vec<bool>]>) -> String {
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
        let ids = |timed: Option<bool>| {
            (0..count)
                .filter(|&n| timed.is_none_or(|expected| dates.unwrap()[i][n] == expected))
                .map(|n| format!(r#""{}""#, offset + n + 1))
                .collect::<Vec<_>>()
                .join(" | ")
        };
        if keyed {
            let mut entries = Vec::new();
            for timed in [false, true] {
                let choices = ids(Some(timed));
                if choices.is_empty() {
                    continue;
                }
                let name = if timed { "timed" } else { "plain" };
                let time = if timed { "dates" } else { r#""null""# };
                writeln!(
                    grammar,
                    r#"{name}{i} ::= "[" ({choices}) "," kind "," domain "," labels "," {time} "]""#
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
fn source_sentences(text: &str) -> impl Iterator<Item = &str> {
    use unicode_segmentation::UnicodeSegmentation;
    text.unicode_sentences()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.ends_with(['?', '？']) && s.chars().count() <= 240)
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

pub(in crate::qwen) fn needs_full_window(rows: &[crate::Record]) -> bool {
    // A terse answer to the preceding speaker's question cannot be selected as
    // a standalone quotation. The full protocol can cite both original turns.
    if rows.windows(2).any(|pair| {
        let Some((questioner, question)) = pair[0].memory.body.split_once(':') else {
            return false;
        };
        let Some((speaker, answer)) = pair[1].memory.body.split_once(':') else {
            return false;
        };
        let assistant = matches!(
            questioner.trim().to_lowercase().as_str(),
            "assistant" | "助手"
        );
        let user = matches!(speaker.trim().to_lowercase().as_str(), "user" | "用户");
        let answer = answer.trim();
        assistant
            && user
            && question.trim_end().ends_with(['?', '？'])
            && !answer.is_empty()
            && !answer.ends_with(['?', '？'])
            && answer.chars().count() <= 56
            && answer.split_whitespace().count() <= 8
    }) {
        return true;
    }
    rows.iter().any(|r| {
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
        !matches!(
            role.trim().to_ascii_lowercase().as_str(),
            "assistant" | "助手"
        ) && source_sentences(text).take(3).any(|s| {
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
            antecedent
                || relative_time(&lower)
                || (calendar_reference(&lower)
                    && !s.as_bytes().windows(10).any(|b| {
                        std::str::from_utf8(b)
                            .ok()
                            .is_some_and(crate::qwen::distilled::day)
                    }))
        })
    })
}

impl Splitter {
    pub(in crate::qwen) fn distill(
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
            for line in block {
                offset += 1;
                let text = line
                    .tail
                    .map_or_else(|| json!(line.text), |tail| json!([line.text, tail]));
                rows.push(json!([offset, text]));
                if let Some(day) = session_date(&line.record.memory.source) {
                    calendar.push(json!([offset, day.to_string()]));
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
        let prompt = r#"Return one flat JSON list {"memories":[tuple,...]}. Read every conversation separately and cite only its own line IDs. Keep a user's repeatable choices, habitual likes and avoidance as preference, even if mentioned only once. Food, drinks and meal timing are diet, even at work or for health reasons. A session timestamp is not an event date. Example tuple: [[3],"preference","diet","The user drinks tea during meetings.",["tea"],null]. Each memory tuple is [supporting line IDs,kind,domain,one brief standalone sentence in the original language,specific topics,dates]. Rows are [ID,text]; long text has separate exact opening and closing excerpts. Cite all required lines including pronoun antecedents. Keep negation and tentative plans. Kind is episodic for an event, relation for a link, preference for a choice/habit, foresight for an explicitly time-limited plan. The calendar is reference metadata only for resolving relative time. Dates is normally null. Use an ISO date string for an explicitly dated event, or [event date or empty string,inclusive start day,end day,verbatim limit quote] for a temporary constraint. Never copy a date from an example or treat a calendar timestamp as an event by default."#;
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
        let (full, compact): (Vec<_>, Vec<_>) = windows
            .iter()
            .copied()
            .enumerate()
            .partition(|(_, rows)| needs_full_window(rows));
        let mut routed = vec![Vec::new(); windows.len()];
        for (set, grounded) in [(&full, true), (&compact, false)] {
            if set.is_empty() {
                continue;
            }
            let rows: Vec<_> = set.iter().map(|(_, r)| *r).collect();
            let results = if grounded {
                self.distill_grounded(&rows, revision, stop)?
            } else {
                self.distill_compact(&rows, revision, stop)?
            };
            for (&(i, _), result) in set.iter().zip(results) {
                routed[i] = result;
            }
        }
        Ok(routed)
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
            let mut reference_day = None;
            let first = count + 1;
            for record in *rows {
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
                    for sentence in source_sentences(text).take(3) {
                        count += 1;
                        writeln!(input, "{count} {sentence}").unwrap();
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
                        text.chars().take(120).collect::<String>()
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
            blocks.push(sentences);
        }
        // Twenty-four long, independently valid quotations can still overflow a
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
        let sizes: Vec<_> = blocks.iter().map(Vec::len).collect();
        let dates: Vec<Vec<_>> = blocks
            .iter()
            .map(|block| {
                block
                    .iter()
                    .map(|l| needs_date_resolution(l.text))
                    .collect()
            })
            .collect();
        let prompt = r#"Index each conversation w0, w1, etc. independently. Numbered sentences are exact quotations. Pick up to four distinct self-contained personal facts, possessions, lasting preferences or completed events. For each return [sentence ID,kind,domain,[one or two topic words],time]. Time is normally null. An explicit event date uses YYYY-MM or YYYY-MM-DD. For a temporary restriction use ["",inclusive start day,end day,exact time-limit phrase]. Reference dates only resolve relative times. Use relation for ownership or relationships, preference for lasting choices, episodic for events. Choose the actual domain of the fact. Use diet for food and drinks. Preserve the speaker's meaning. Select only quotations that make sense alone. Return the string "full" for the WHOLE conversation if an important fact needs multiple turns, an antecedent, or evidence outside a numbered sentence. Use [] if the conversation has no personal facts. Ignore generic questions and advice. Return one JSON field per conversation."#;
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
        let mut offset = 0;
        for (i, (rows, block)) in windows.iter().zip(blocks).enumerate() {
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
                    let limited = lower
                        .split(|c: char| !c.is_alphabetic())
                        .any(|w| matches!(w, "until" | "through"))
                        || ["截至", "为止", "到期"].iter().any(|w| lower.contains(w));
                    let antecedent = lower
                        .split_whitespace()
                        .next()
                        .is_some_and(|w| matches!(w, "he" | "she" | "it" | "they"))
                        || ["他", "她", "它"].iter().any(|w| lower.starts_with(w));
                    if antecedent
                        || (limited && !time.is_array())
                        || (!time.is_null() && !dates[i][local])
                        || (time.is_null() && (fields[1] == "foresight" || dates[i][local]))
                        || time.as_array().is_some_and(|w| {
                            w.get(3)
                                .and_then(|q| q.as_str())
                                .is_none_or(|q| !needs_date_resolution(q))
                        })
                    {
                        dated = true;
                        continue;
                    }
                    let tuple = json!([
                        [local + 1],
                        fields[1],
                        fields[2],
                        line.text,
                        fields[3],
                        time
                    ]);
                    match Draft::from_tuple(&tuple, 0, block.len())
                        .and_then(|d| d.ground(&block, revision))
                    {
                        Some(atom) if seen.insert(line.text) => atoms.push(atom),
                        None if !time.is_null() => dated = true,
                        _ => {}
                    }
                }
            }
            let needs_full = dated
                || entries.is_none_or(|items| !items.is_empty() && atoms.is_empty())
                || (atoms.is_empty()
                    && block.iter().any(|l| {
                        let s = l.text.to_lowercase();
                        s.split(|c: char| !c.is_alphabetic())
                            .any(|w| matches!(w, "i" | "my" | "we" | "our"))
                            || s.contains('我')
                    }));
            if needs_full {
                let complete = self.distill_full(rows, stop, revision)?;
                if !complete.is_empty() {
                    atoms = complete;
                }
            }
            groups.push(atoms);
            offset += block.len();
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
