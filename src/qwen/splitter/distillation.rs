use super::{CompletionError, LlmRole, SchemaSpec, Splitter, split_error};
use crate::Result;
use crate::qwen::{
    DistilledMeta,
    distilled::{Draft, lines},
    session_date,
};
use serde_json::json;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

fn constraints(line_count: usize, max_items: usize) -> SchemaSpec {
    let schema = json!({"type":"object","required":["memories"],"additionalProperties":false,"properties":{"memories":{"type":"array","maxItems":max_items,"items":{"type":"array","minItems":6,"maxItems":6,"items":[
        {"type":"array","minItems":1,"maxItems":6,"items":{"type":"integer","minimum":1,"maximum":line_count}},
        {"enum":["episodic","relation","preference","foresight"]},{"enum":["diet","health","work","tech","travel","home","social","finance","hobby","other"]},
        {"type":"string","minLength":1,"maxLength":240},{"type":"array","maxItems":6,"items":{"type":"string","maxLength":64}},
        {"anyOf":[{"type":"null"},{"type":"string"},{"type":"array","minItems":4,"maxItems":4,"items":{"type":"string"}}]}
    ]}}}});

    let ids = (1..=line_count)
        .map(|id| format!(r#""{id}""#))
        .collect::<Vec<_>>()
        .join(" | ");
    let list = if max_items == 1 {
        "entry?".to_owned()
    } else {
        format!(r#"(entry ("," entry){{0,{}}})?"#, max_items - 1)
    };
    let extra_ids = if line_count > 1 {
        r#" ("," id){0,5}"#
    } else {
        ""
    };
    let grammar = format!(
        r#"root ::= "{{\"memories\":[" {list} "]}}"
id ::= {ids}
entry ::= "[[" id{extra_ids} "]," fact
{}"#,
        include_str!("distill.gbnf")
    );
    SchemaSpec::Compact {
        schema,
        grammar,
        fields: &["sources", "kind", "domain", "body", "topics", "time"],
    }
}

impl Splitter {
    pub(in crate::qwen) fn distill(
        &self,
        rows: &[crate::Record],
        revision: u64,
        stop: &AtomicBool,
    ) -> Result<Vec<(String, DistilledMeta)>> {
        let lines = lines(rows);
        if lines.is_empty() {
            return Ok(Vec::new());
        }
        let turns: Vec<_> = lines.iter().enumerate().map(|(i,line)| json!({
            "line":i+1,"turn":line.turn+1,"session_date":session_date(&line.record.memory.source).map(|d| d.to_string()),"text":line.text
        })).collect();
        let prompt = r#"Return one flat JSON list {"memories":[tuple,...]}. Cite the line IDs supporting each fact. Keep a user's repeatable choices, habitual likes and avoidance as preference, even if mentioned only once. Food, drinks and meal timing are diet, even at work or for health reasons. A session timestamp is not an event date. Example tuple: [[3],"preference","diet","The user drinks tea during meetings.",["tea"],null]. Each memory tuple is [supporting line IDs,kind,domain,one brief standalone sentence in the original language,specific topics,dates]. Each numbered line is an exact excerpt with a turn number and a reference date. Cite all required lines including pronoun antecedents. Keep negation and tentative plans. Kind is episodic for an event, relation for a link, preference for a choice/habit, foresight for an explicitly time-limited plan. The session date is reference metadata only for resolving relative time. Dates is normally null. Use an ISO date string for an explicitly dated event, or [event date or empty string,inclusive start day,end day,verbatim limit quote] for a temporary constraint. Never copy a date from an example or treat a calendar timestamp as an event by default."#;
        let timeout = Duration::from_secs(30);
        let input = serde_json::to_string(&turns).map_err(split_error)?;
        let request = |max_items| {
            self.router
                .background(stop, || {
                    self.complete(
                        LlmRole::Distill,
                        prompt,
                        &input,
                        constraints(lines.len(), max_items),
                        640,
                        Some((Instant::now() + timeout, timeout)),
                    )
                })?
                .ok_or_else(|| CompletionError::failed("distiller stopped"))
        };
        let response = match request(4) {
            Err(CompletionError::Truncated) => request(1)?,
            result => result?,
        };
        let entries = response["memories"]
            .as_array()
            .ok_or_else(|| split_error("missing memories"))?;
        Ok(entries
            .iter()
            .filter_map(Draft::from_tuple)
            .filter_map(|draft| draft.ground(&lines, revision))
            .collect())
    }
}
