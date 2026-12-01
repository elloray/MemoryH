mod distillation;
#[cfg(test)]
use distillation::needs_full_window;
mod identity;
pub(super) use identity::exact_labels;
pub(super) mod atoms;
use super::evidence::{Date, session_date};
use super::llm::{
    CompletionError, HttpAdapter, LlmRole, ModelRouter, ResourceKind, SchemaSpec, StructuredRequest,
};
use crate::{Error, Result};

use serde_json::{Value, json};
use std::{
    net::SocketAddr,
    time::{Duration, Instant},
};

pub(super) const CHUNK_BYTES: usize = 896;

const INSTRUCTION: &str = concat!(
    "bridge_needed 只在需要先查到未具名的人、地点或事件日期才能回答时为 true。并列的独立问题为 false。",
    "你负责记忆检索。",
    "只分析问题，不作答，检索用语保持与原问题同一语言。",
    "intent 选 lookup（单次特定事件的事实、时间，或两项事实的差值和先后比较）、recommendation（用户要适合自己情况的建议、选择或方案）、inventory（需要清点、列举不同物件或事件，包括累计次数、件数、总费用或总时长）。",
    "清点用户拥有、参与或待办理的项目一律选 inventory。计算时间间隔或数量差选 lookup。子问保留原问题的人称和条件，不泛化成通常情况。",
    "比较或计算（含询问某事发生时多大或已经多久）若依赖分别存储的事实，必须把两个操作数分别写成独立子问，保留对象与时间；",
    "询问两件事谁先发生，分别查两者日期；询问某事件之前做过多少事，分别查符合条件的事件和界定范围的事件，intent 仍为 inventory。并列问题也拆开。",
    "单个事实，或不依赖另一事件、只有一种收录条件的清点题，subquestions 必须是空数组。清点题若明确并列两种动作或状态，分别检索各自的证据。不要生成背景知识、同义追问或后续任务。",
    "subquestions 为零或二至四条，不补充事实。keywords 写二至四个同语言的核心实体、简称或同义词。英文名词用单数，补充说话者可能使用的另一种动作或身份表达，不写 count 等问题类型，不猜答案。",
    "仅 inventory 输出 inventory_filters，每种收录条件一组。topics 用英文单数类别及同义词，states 选拥有 owned、购买 purchased、完成 completed、待办 pending、计划 planned，subject 填 user、人名或不限 *。time_quote 照抄题中时间范围，from/until 填 ISO 起止日，无限制三项留空。提问日期仅供换算。",
    "仅在明确征求建议时选 recommendation。问本人已有物品的名称或型号、列举一段时间内完成的事，都选 inventory；单问某事发生的日期选 lookup。只从问题正文抄 time_quote，不能抄 Question date；没有限定时填写空串。",
    r#"例：问某事发生时我多大，subquestions 分别查我的出生日期（或已知年龄及其日期）和该事件的日期。清点日期例：before April 2024 对应 time_quote="before April 2024", from="", until="2024-03-31"。"#,
    r#"
先判断：答案是否需要两条独立的记忆？只要需要，就填写两个 subquestions；即使只有一个筛选条件也要拆分。事件先后 → 查每个事件的日期；差值 → 查两个数值；以另一次经历为界的累计 → 选 inventory，分别查待累计的经历和边界事件的时间。只有单一事实或无需另一个事件的普通清点才输出 []。
例：Which came first, signing the lease or changing schools? 输出 {"bridge_needed":false,"intent":"lookup","keywords":["lease","school"],"subquestions":["When was the lease signed?","When did the school change happen?"]}。
例：How many classes had I taken before I got my license? 输出 {"bridge_needed":true,"intent":"inventory","keywords":["class","license"],"subquestions":["Which classes did I take, and when?","When did I get my license?"],"inventory_filters":[{"subject":"user","states":["completed"],"topics":["class"],"time_quote":"before I got my license","from":"","until":""}]}。
问获得物品（acquire/get/receive）且未限定付费时，states 同时填 purchased 和 owned，收礼也算获得；明确问购买才只选 purchased。已完成活动的 topics 可包含活动及其产物类别。
相对提问日期的滚动范围必须换算成具体 ISO 起止日。例：Question date 2024-06-20，past two weeks 为 from="2024-06-06", until="2024-06-20"；last two months 为 from="2024-04-20", until="2024-06-20"。"#,
);
const PLAN_GRAMMAR: &str = r#"root ::= "{\"bridge_needed\":" boolean ",\"intent\":" (ordinary | inventory) "}"
ordinary ::= ("\"lookup\"" | "\"recommendation\"") common
inventory ::= "\"inventory\"" common ",\"inventory_filters\":[" filter ("," filter){0,3} "]"
common ::= ",\"keywords\":[" string "," string ("," string){0,2} "],\"subquestions\":[" (string ("," string){1,3})? "]"
filter ::= "{\"subject\":" string ",\"states\":[" state ("," state){0,4} "],\"topics\":[" string ("," string){0,3} "],\"time_quote\":" (unbounded | bounded) "}"
unbounded ::= "\"\",\"from\":\"\",\"until\":\"\""
bounded ::= "\"" char+ "\"" ",\"from\":" date ",\"until\":" date
state ::= "\"owned\"" | "\"purchased\"" | "\"completed\"" | "\"pending\"" | "\"planned\""
boolean ::= "true" | "false"
string ::= "\"" char* "\""
char ::= [^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
date ::= "\"\"" | "\"" [0-9]{4} "-" [0-9]{2} "-" [0-9]{2} "\""
"#;

macro_rules! inventory_protocol {
    () => { r#"Answer the inventory question by extracting concrete names that literally appear in the supplied sentences. Sources start at zero. Output {"facts":[[source,["name","another name"],"confirmed","event_day"]]} in compact JSON. Example: "I bought an oak dining table and a reading chair yesterday." for purchased furniture yields {"facts":[[0,["oak dining table","reading chair"],"confirmed",""]]}. A specific identified model answers a 'what' question. For errands still to do, include items that remain outstanding and exclude items already collected. For a single-day activity copy its occurrence day verbatim; for possessions always use "". Use "excluded" for a named item that fails the question's inclusion conditions. If no sentence matches, return {"facts":[]}. Never invent names or dates."# };
}
const FACT_INSTRUCTION: &str = inventory_protocol!();
const SHORT_FACT_INSTRUCTION: &str = concat!(
    inventory_protocol!(),
    " Keep each independent source's mention on its own row."
);
const FILTERED_FACT_INSTRUCTION: &str = r#"Extract facts answering the inventory question. Match the subject, topic and state of one numbered filter, including a fact mentioned in passing in a user's question. Use the state supported by the sentence. For an activity topic, extract the named result of doing it (for example, a pot I made in a ceramics class is evidence of completed pottery). For an acquisition, receiving or getting an item establishes acquired ownership without a price. Mere continuing ownership does not establish a new acquisition or repair. Ignore suggestions and hypothetical events. Copy the literal item or event name and any stated occurrence day. Use "" for an unknown day. Exclude known dates outside the matching filter. Return one row per source, state and filter: [source,["literal name"],"state","event_day",filter_index], with zero-based indices. Example: for a purchase filter at index 0 and source 2 "I bought an oak table yesterday", return {"facts":[[2,["oak table"],"purchased","yesterday",0]]}. Return {"facts":[]} when no source qualifies."#;
const MATCH_INSTRUCTION: &str = "Cluster the confirmed inventory items within each date/domain bucket. Rows contain [ID,name,quote,session,event day]. Return one group ID per row in input order. Use the earliest ID of the very same instance within its bucket, otherwise its own ID. Distinct possessions, recurring events and items enumerated together stay separate.";

pub(super) struct InventoryFact {
    label: String,
    quote: String,
    session: String,
    event_day: Option<Date>,
    folded_label: String,
    undated_source: Option<String>,
}

impl InventoryFact {
    pub(super) fn new(label: &str, quote: &str, session: &str, event_day: Option<Date>) -> Self {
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
pub(super) struct ExtractedChunk {
    pub facts: Vec<InventoryFact>,
    pub incomplete: bool,
}

pub(super) struct InventoryChunk<'a> {
    pub text: &'a str,
    pub session: String,
    pub day: Option<Date>,
}

#[derive(Clone, Copy)]
pub(super) struct InventoryQuery<'a> {
    pub question: &'a str,
    pub filters: &'a [atoms::Filter],
}

impl InventoryQuery<'_> {
    pub(super) fn has_date_bound(self) -> bool {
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

const PASSAGE_BYTES: usize = 1800;
const PASSAGE_SENTENCES: usize = 16;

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
    pub(super) fn batches(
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

pub(super) fn single_sentence(text: &str) -> bool {
    let text = text.trim();
    text.len() <= 480
        && text.ends_with(['.', '?', '!', '。', '？', '！'])
        && evidence_sentences(text).nth(1).is_none()
}

enum Passages {
    OneOriginal,
    SeparateOriginals,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum QueryIntent {
    #[default]
    Lookup,
    Recommendation,
    Inventory,
}

pub(super) struct Plan {
    pub bridge_needed: bool,
    pub intent: QueryIntent,
    pub variants: Vec<String>,
    pub keywords: Vec<String>,
    pub inventory: Vec<atoms::Filter>,
}

impl Plan {
    pub(super) fn inventory_recall_view(&self) -> Option<String> {
        if self.intent != QueryIntent::Inventory || self.variants.len() != 1 {
            return None;
        }
        let mut terms: Vec<&str> = Vec::new();
        for term in self
            .inventory
            .iter()
            .flat_map(|f| &f.topics)
            .chain(&self.keywords)
        {
            let term = term.trim();
            if !term.is_empty()
                && term != "*"
                && term.chars().count() <= 64
                && !terms.iter().any(|t| t.eq_ignore_ascii_case(term))
            {
                terms.push(term);
            }
        }
        let view = terms.join(" ");
        (!view.is_empty() && !view.eq_ignore_ascii_case(&self.variants[0])).then_some(view)
    }
}

#[derive(Clone)]
pub(super) struct Splitter {
    pub(super) router: ModelRouter,
    chunk_timeout: Duration,
}

impl Splitter {
    pub(super) fn from_env() -> Result<Self> {
        Ok(Self::with_router(ModelRouter::from_env()?))
    }

    pub(super) fn new(addr: SocketAddr) -> Result<Self> {
        Ok(Self::with_router(ModelRouter::new(HttpAdapter::local(
            addr,
        )?)))
    }

    pub(super) fn with_router(router: ModelRouter) -> Self {
        Self {
            router,
            chunk_timeout: Duration::from_secs(12),
        }
    }
    pub(super) fn plan(&self, query: &str, date: Option<Date>) -> Result<Plan> {
        let ordinary = json!({"type":"object","properties":{
            "bridge_needed":{"type":"boolean"},"intent":{"enum":["lookup","recommendation"]},
            "subquestions":{"type":"array","items":{"type":"string"},"maxItems":4},
            "keywords":{"type":"array","items":{"type":"string"},"minItems":2,"maxItems":4}
        },"required":["intent","subquestions","keywords","bridge_needed"],"additionalProperties":false});
        let mut inventory = ordinary.clone();
        inventory["properties"]["intent"] = json!({"const":"inventory"});
        inventory["properties"]["inventory_filters"] = atoms::filter_schema();
        inventory["required"] = json!([
            "intent",
            "subquestions",
            "keywords",
            "bridge_needed",
            "inventory_filters"
        ]);
        // Hosted strict decoders require an object root. Keep the disjoint
        // branches inside that object while retaining the native flat protocol.
        let schema = SchemaSpec::GrammarAlternatives {
            grammar: PLAN_GRAMMAR,
            native: json!({"oneOf":[ordinary,inventory]}),
            portable: json!({"type":"object","properties":{"plan":{"anyOf":[ordinary,inventory]}}}),
        };
        let dated;
        let input = if let Some(day) = date {
            dated = format!("Question date: {day}\n{query}");
            &dated
        } else {
            query
        };
        let output = self.complete(LlmRole::Plan, INSTRUCTION, input, schema, 512, None)?;
        let mut plan = parse(query, output.get("plan").unwrap_or(&output))?;
        if let Some(day) = date
            && !plan.bridge_needed
        {
            for filter in &mut plan.inventory {
                filter.resolve_window(query, day);
            }
        }
        if let [filter] = plan.inventory.as_slice()
            && !plan.bridge_needed
            && filter.has_date_bound()
            && let [_, first, second] = plan.variants.as_slice()
            && (same_dated_action(first, second) || same_dated_action(second, first))
        {
            plan.variants.truncate(1);
        }
        Ok(plan)
    }

    pub(super) fn follow_up(
        &self,
        question: &str,
        evidence: &[super::hop::Evidence],
        bridge_needed: bool,
    ) -> Result<Option<super::hop::FollowUp>> {
        let list =
            |limit| json!({"type":"array","items":{"type":"string"},"minItems":1,"maxItems":limit});
        // In particular, disallow a "sufficient" decision accompanied by unanswered queries.
        let schema = json!({"oneOf":[
            {"type":"object","properties":{"anchor":{"type":"string","minLength":1},"keywords":list(4),
              "queries":list(2),"status":{"const":"need_hop2"}},
             "required":["anchor","keywords","queries","status"],"additionalProperties":false},
            {"type":"object","properties":{"anchor":{"const":""},"status":{"const":"sufficient"}},
             "required":["anchor","status"],"additionalProperties":false}
        ]});
        let schema = SchemaSpec::Alternatives {
            native: schema,
            portable: json!({"type":"object","properties":{
                "status":{"type":"string","enum":["need_hop2","sufficient"]},"anchor":{"type":"string"},
                "queries":{"type":"array","items":{"type":"string"},"maxItems":2},
                "keywords":{"type":"array","items":{"type":"string"},"maxItems":4}}}),
        };
        let input = json!({"question":question,"evidence":evidence});
        let timeout = Duration::from_secs(8);
        let instruction = r#"Resolve a serial memory question from quoted evidence. Read the missing attribute separately from the clue that identifies its owner. If a passage identifies the owner but gives no value for that attribute, copy the owner's name as anchor and search for the attribute. Use a session date only for a time question.
Example question: Which instrument does the teacher who hired Jo play?
Evidence: Mara hired Jo. Some teachers play music.
Return: {"anchor":"Mara","keywords":["Mara"],"queries":["Which instrument does Mara play?"],"status":"need_hop2"}
If another passage says Mara plays the harp, return {"anchor":"","status":"sufficient"}. Use the same empty response when no evidence identifies the referenced person or event. Check the direction of the relationship and which person owns the missing fact. Roles identify speakers and cannot be clues. Keep the original subject of each action, including first-person references. Respond in the question's language."#;
        let reply = self.complete(
            LlmRole::FollowUp,
            instruction,
            &input.to_string(),
            schema,
            192,
            Some((Instant::now() + timeout, timeout)),
        )?;
        Ok(super::hop::FollowUp::grounded(
            &reply,
            evidence,
            question,
            bridge_needed,
        ))
    }

    pub(super) fn extract_group(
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

    pub(super) fn extract_chunk(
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

    fn complete(
        &self,
        role: LlmRole,
        instruction: &str,
        input: &str,
        constraints: impl Into<SchemaSpec>,
        max_tokens: u32,
        deadline: Option<(Instant, Duration)>,
    ) -> std::result::Result<Value, CompletionError> {
        let _lane = if role == LlmRole::Inventory {
            Some(self.router.inventory_permit(deadline.map(|d| d.0))?)
        } else {
            None
        };
        let adapter = self.router.adapter(role);
        let _query = (role != LlmRole::Distill
            && adapter.resource_kind() == ResourceKind::LocalGpu)
            .then(|| super::distilled::ACTIVITY.enter());
        let start = Instant::now();
        let timeout = match deadline {
            Some((end, cap)) => end
                .checked_duration_since(start)
                .filter(|d| !d.is_zero())
                .ok_or(CompletionError::Timeout)?
                .min(cap),
            None => Duration::from_secs(120),
        };
        let output = adapter.complete(StructuredRequest {
            role,
            instruction,
            input,
            schema: constraints.into(),
            max_tokens,
            timeout,
        })?;
        if start.elapsed() > timeout {
            return Err(CompletionError::Timeout);
        }
        if !output.is_object() {
            return Err(CompletionError::failed("expected a JSON object"));
        }
        Ok(output)
    }
}

fn split_error(err: impl std::fmt::Display) -> Error {
    Error::InvalidQuery(format!("memory splitter: {err}"))
}

// Bound each extraction prompt without silently dropping the rest of a long original.
pub(super) fn chunks(mut body: &str) -> impl Iterator<Item = &str> {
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
fn verbatim_mention<'a>(quote: &'a str, mention: &str) -> Option<&'a str> {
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

fn extracted_day(span: &str, quote: &str, session: Option<Date>) -> Option<Date> {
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
fn occurrence_day(span: &str, quote: &str, session: Option<Date>) -> Option<Date> {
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
pub(super) fn evidence_sentences(mut text: &str) -> impl Iterator<Item = &str> {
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

// Strip grammatical variations while retaining the order of entities and
// relationships. A single changed name, number or qualifier can be an operand.
fn clause_terms(normalized: &str) -> Vec<&str> {
    const FUNCTION_WORDS: &[&str] = &[
        "a", "an", "the", "is", "are", "was", "were", "do", "does", "did", "的", "是", "请问",
        "呢", "吗",
    ];
    crate::retrieval::tokenize(normalized)
        .into_iter()
        .filter(|word| !FUNCTION_WORDS.contains(word))
        .collect()
}

// A bounded inventory already checks when each event happened. Only collapse
// "which X did S do, and when?" / "when did S do X?" when the subject,
// predicate and object match in order after moving the interrogative object.
fn same_dated_action(items: &str, time: &str) -> bool {
    let items = crate::retrieval::normalized_text(items);
    let time = crate::retrieval::normalized_text(time);
    let tokens = crate::retrieval::tokenize(&items);
    let ["which" | "what", clause @ .., "and", "when"] = tokens.as_slice() else {
        return false;
    };
    let Some(aux) = clause
        .iter()
        .position(|t| matches!(*t, "do" | "does" | "did"))
    else {
        return false;
    };
    let (object, action) = clause.split_at(aux);
    let tokens = crate::retrieval::tokenize(&time);
    let Some(timed) = tokens.strip_prefix(&["when"]) else {
        return false;
    };
    !object.is_empty()
        && action.len() > 1
        && action
            .iter()
            .chain(object)
            .filter(|&&w| w != "the")
            .eq(timed.iter().filter(|&&w| w != "the"))
}

fn remove_restatements(query: &str, clauses: &mut Vec<&str>, allow_omissions: bool) {
    let original = crate::retrieval::normalized_text(query);
    let terms = clause_terms(&original);
    let normalized: Vec<_> = clauses
        .iter()
        .map(|s| crate::retrieval::normalized_text(s))
        .collect();
    let variants: Vec<_> = normalized.iter().map(|s| clause_terms(s)).collect();
    // Allow a small omission only when no sibling uses the missing word.
    // Thus two long clauses differing by just a name or date remain distinct.
    let used: std::collections::HashSet<_> = variants.iter().flatten().copied().collect();
    let shared: Vec<_> = terms.iter().copied().filter(|w| used.contains(w)).collect();
    let equivalent =
        shared.len() == terms.len() || (allow_omissions && shared.len() * 5 >= terms.len() * 4);
    if !shared.is_empty() && equivalent {
        for (index, clause) in variants.iter().enumerate().rev() {
            if *clause == shared {
                clauses.remove(index);
            }
        }
    }
}

fn parse(query: &str, decoded: &Value) -> Result<Plan> {
    let intent = match decoded["intent"].as_str() {
        Some("lookup") => QueryIntent::Lookup,
        Some("recommendation") => QueryIntent::Recommendation,
        Some("inventory") => QueryIntent::Inventory,
        _ => return Err(split_error("invalid query intent")),
    };
    let list = decoded["subquestions"]
        .as_array()
        .ok_or_else(|| split_error("expected subquestions list"))?;
    if list.len() > 4 {
        return Err(split_error("too many subquestions"));
    }
    let mut clauses = Vec::new();
    for item in list {
        let clause = item
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| split_error("empty or invalid subquestion"))?;
        if clause != query && !clauses.contains(&clause) {
            clauses.push(clause);
        }
    }
    let bridge_needed = decoded["bridge_needed"].as_bool().unwrap_or(false);
    if clauses.len() > 1 && intent != QueryIntent::Inventory {
        let allow_omissions = !bridge_needed && !super::aggregate_question(query);
        remove_restatements(query, &mut clauses, allow_omissions);
    }
    if intent == QueryIntent::Lookup && clauses.len() < 2 {
        // The planner occasionally collapses two fully written questions into
        // one lookup. Keep independent question sentences as retrieval views.
        let mut explicit = Vec::new();
        for sentence in evidence_sentences(query).filter(|s| s.ends_with(['?', '？'])) {
            if !sentence.trim_end_matches(['?', '？']).trim().is_empty()
                && !explicit.contains(&sentence)
            {
                explicit.push(sentence);
                if explicit.len() > 4 {
                    break;
                }
            }
        }
        if (2..=4).contains(&explicit.len()) {
            clauses = explicit;
        }
    }
    let mut variants = vec![query.to_owned()];
    if clauses.len() > 1 {
        variants.extend(clauses.into_iter().map(str::to_owned));
    }
    let mut keywords = Vec::new();
    if let Some(items) = decoded["keywords"].as_array() {
        for item in items.iter().take(4) {
            if let Some(term) = item.as_str().map(str::trim)
                && !term.is_empty()
                && term.chars().count() <= 64
                && !keywords
                    .iter()
                    .any(|k: &String| k.eq_ignore_ascii_case(term))
            {
                keywords.push(term.to_owned());
            }
        }
    }
    Ok(Plan {
        inventory: if intent == QueryIntent::Inventory {
            atoms::filters(query, &decoded["inventory_filters"])
        } else {
            Vec::new()
        },
        bridge_needed,
        intent,
        variants,
        keywords,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_inventory_adds_one_recall_view_without_an_aspect() {
        let mut plan = parse("Which exhibitions did I visit?", &json!({
            "intent":"inventory","keywords":["Exhibition","gallery visit"], "subquestions":[],
            "inventory_filters":[{"states":["completed"],"subject":"user","topics":["exhibition","*","show"],
              "from":"","until":""}]
        })).unwrap();
        assert_eq!(
            plan.inventory_recall_view().as_deref(),
            Some("exhibition show gallery visit")
        );
        assert_eq!(plan.variants.len(), 1);
        plan.intent = QueryIntent::Lookup;
        assert!(plan.inventory_recall_view().is_none());
        plan.intent = QueryIntent::Inventory;
        plan.variants.push("boundary".into());
        assert!(plan.inventory_recall_view().is_none());
    }

    #[test]
    fn compound_lookup_keeps_explicit_questions_when_the_model_returns_no_clauses() {
        let output = json!({"intent":"lookup","subquestions":[],"keywords":["coat","notebook"]});
        let query = "Answer separately. What color was my coat? Where is my notebook?";
        assert_eq!(
            parse(query, output.get("plan").unwrap_or(&output))
                .unwrap()
                .variants,
            [query, "What color was my coat?", "Where is my notebook?"]
        );
        let query = "外套是什么颜色？笔记本在哪里？";
        assert_eq!(
            parse(query, output.get("plan").unwrap_or(&output))
                .unwrap()
                .variants,
            [query, "外套是什么颜色？", "笔记本在哪里？"]
        );
        let query = "What color was my coat?";
        assert_eq!(
            parse(query, output.get("plan").unwrap_or(&output))
                .unwrap()
                .variants,
            [query]
        );
    }

    #[test]
    fn single_fact_restatements_do_not_create_aspect_lanes() {
        let query = "What was my recorded score in the final round?";
        let output = json!({"intent":"lookup","subquestions":[
            "What is my score in the final round?", "When did I play the final round?"
        ]});
        assert_eq!(parse(query, &output).unwrap().variants, [query]);

        let query = "请问我的成绩是多少？";
        let output =
            json!({"intent":"lookup","subquestions":["我的成绩是多少呢？","我何时参加比赛？"]});
        assert_eq!(parse(query, &output).unwrap().variants, [query]);
    }

    #[test]
    fn aggregate_lookup_keeps_the_count_and_its_event_boundary() {
        let query =
            "How many charity events had I organized during my first year teaching before moving?";
        let count = "How many charity events had I organized during my first year teaching?";
        let boundary = "When did I move?";
        let output = json!({"intent":"lookup","subquestions":[count,boundary]});
        assert_eq!(
            parse(query, &output).unwrap().variants,
            [query, count, boundary]
        );
    }

    #[test]
    fn dated_action_projection_preserves_distinct_actors_objects_and_actions() {
        let items = "Which classes did I attend, and when?";
        assert!(same_dated_action(items, "When did I attend the classes?"));
        for other in [
            "When did she attend the classes?",
            "When did I teach the classes?",
            "When did I attend the lectures?",
            "Which classes did I attend first?",
        ] {
            assert!(!same_dated_action(items, other));
        }
    }

    #[test]
    fn overlapping_operands_keep_dates_and_relationship_direction() {
        let query = "Was my commute from Oak to Pine in May longer than in June?";
        let may = "How long was my commute from Oak to Pine in May?";
        let june = "How long was my commute from Oak to Pine in June?";
        let output = json!({"intent":"lookup","subquestions":[may,june]});
        assert_eq!(parse(query, &output).unwrap().variants, [query, may, june]);

        let query = "Did Rowan introduce Sam to Jo?";
        let other = "Did Sam introduce Rowan to Jo?";
        let place = "Where were they introduced?";
        let output = json!({"intent":"lookup","subquestions":[other,place]});
        assert_eq!(
            parse(query, &output).unwrap().variants,
            [query, other, place]
        );
    }

    #[test]
    fn extracted_fact_requires_an_observed_mention_in_quoted_evidence() {
        let source = "上月买了一盏台灯。\nIt cost 2.50 euros! I visited Dr. Patel.";
        assert_eq!(
            evidence_sentences(source).collect::<Vec<_>>(),
            [
                "上月买了一盏台灯。",
                "It cost 2.50 euros!",
                "I visited Dr. Patel."
            ]
        );
        assert_eq!(verbatim_mention("上月买了一盏台灯。", "台灯"), Some("台灯"));
        assert!(verbatim_mention("上月买了一盏台灯。", "吊灯").is_none());
        let long = "转了一圈，看到了日出。".repeat(170);
        assert_eq!(chunks(&long).collect::<String>(), long);
        assert!(chunks(&long).all(|chunk| chunk.len() <= CHUNK_BYTES));
    }

    #[test]
    fn repeated_events_use_the_occurrence_day_in_the_quote() {
        let day = session_date("2025-06-02");
        assert_eq!(
            occurrence_day("昨天早上", "昨天早上去了公园", day),
            session_date("2025-06-01")
        );
        assert_eq!(occurrence_day("今天", "今天又去了公园", day), day);
        assert!(occurrence_day("昨天", "下次再去", day).is_none());
        assert!(occurrence_day("昨天到今天", "昨天到今天", day).is_none());
        assert_eq!(
            extracted_day("2025-06-02", "昨天早上去了公园", day),
            session_date("2025-06-01")
        );
        assert_eq!(extracted_day("2025-06-02", "昨天到今天", day), None);
        assert_eq!(
            verbatim_mention("参加了南山的越野跑活动。", "南山越野跑活动"),
            Some("南山的越野跑活动")
        );
        assert_eq!(
            verbatim_mention("昨天没有参加南山越野跑", "昨天参加南山越野跑"),
            None
        );
    }

    #[test]
    fn retains_whole_query_and_distinct_subquestions() {
        let result = parse(
            "整题",
            &json!({"intent":"lookup","subquestions":["甲","乙","甲"]}),
        )
        .unwrap();
        assert_eq!(result.variants, ["整题", "甲", "乙"]);
        assert!(parse("整题", &json!({})).is_err());
    }
}

#[cfg(test)]
mod recovery_tests;
