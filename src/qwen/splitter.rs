mod identity;
use super::evidence::{Date, session_date};
use crate::{Error, Result};
use identity::Matches;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    net::SocketAddr,
    time::{Duration, Instant},
};

pub(super) const CHUNK_BYTES: usize = 896;

const INSTRUCTION: &str = concat!(
    "bridge_needed 只在需要先查到未具名的人、地点或事件日期才能回答时为 true。并列的独立问题为 false。",
    "你负责记忆检索。",
    "只分析问题，不作答，检索用语保持与原问题同一语言。",
    "intent 选 lookup（普通事实、时间、计算和比较）、recommendation（用户要适合自己情况的建议、选择或方案）、inventory（需要清点、列举不同物件或事件，包括数有几件或几次）。",
    "清点用户拥有、参与或待办理的项目一律选 inventory。计算时间间隔或数量差选 lookup。子问保留原问题的人称和条件，不泛化成通常情况。",
    "比较或计算若依赖分别存储的事实，把每个必要操作数写成独立子问题，保留对象与时间；",
    "并列问题也拆开。",
    "单个事实，或只有一种收录条件的清点题，subquestions 必须是空数组。清点题若明确并列两种动作或状态，分别检索各自的证据。不要生成背景知识、同义追问或后续任务。",
    "subquestions 为零或二至四条，不补充事实。keywords 写二至四个同语言的核心实体、简称或同义词。英文名词用单数，补充说话者可能使用的另一种动作或身份表达，不写 count 等问题类型，不猜答案。",
);
const PERSONAL_INVENTORY_PLAN: &str = concat!(
    "Find everyday synonyms for the supplied category in a personal history search. In keywords include the category, ",
    "then two or three alternate nouns, professional terms or abbreviations for the same kind of entity. ",
    "For example, for 'novel' return ['novel', 'book', 'fiction']; for 'train' return ['train','railway','rail']. ",
    "Do not put actions, counts, concrete examples, names, or near-identical inflections in keywords. ",
    "Only return subquestions when the full question has explicitly independent conditions. Keep the language of the question.",
);
const FACT_INSTRUCTION: &str = concat!(
    "Read these numbered sentences. An inventory asks for a list of specific items. ",
    "For each evidence sentence, copy all the individual item names from that sentence into its items array. ",
    "For example, if the text says 'I own a red tent, a two-room tent and a camping hammock', the array is ['red tent','two-room tent','camping hammock']. ",
    "If the question asks how many, still extract the names. Never put a general category or a number in items. ",
    "Confirm only the owner, kind and state asked for. A pending task counts if asked for outstanding items. ",
    "For single-day events only, copy the occurrence day into event_day. Leave event_day empty for possessions.",
);
const SHORT_FACT_INSTRUCTION: &str = concat!(
    "从多条各自独立的原句中，清点已经符合问题条件的物品或活动。每个结果给出原句编号 source（从 0 开始）和原句中的名称 mention。",
    "mention 必须是所问类别的物品或活动的具体名词短语。举例：‘昨天买了两把蓝伞’清点购买物时摘‘蓝伞’，日期、地点、用途都不是物品。",
    "保留同一实例在不同原句中的提及，稍后统一去重。类别、主体和状态都符合问题才标 confirmed。问已发生则排除仅有计划，问待办理则保留明确未完成的实例。否定、类别不符或仅有建议标 excluded。",
    "event_day 仅限已发生的单日活动，逐字摘取该句的发生日。原句说昨天就写昨天，不换算成会话日期。其他情况填空字符串。无符合项返回空数组。",
);
const PERSONAL_FACT_INSTRUCTION: &str = concat!(
    "For each numbered personal statement return [] unless the speaker describes a specific item ",
    "that meets the question's owner, kind and status. For a match return pairs [exact identifying ",
    "phrase from that source, occurrence day]. Use an empty day except for a single-day event ",
    "whose day is stated in that sentence. Do not return generic categories, suggestions or counts. ",
    "Example: if asked what I own, 'I bought a red tent' gives [[\"red tent\",\"\"]].",
);
const MATCH_INSTRUCTION: &str = concat!(
    "合并用户日记中的清点记录。将新条目与候选清单比较，match 返回同一实例的候选编号（从 1 开始），都不匹配返回 0。",
    "不同种类的物品分别计数。",
    "同一物品的购买、送到、保养是它的不同阶段；",
    "‘那张’等回指与名称、位置吻合时可以合并。",
    "两段信息详略不同本身不是矛盾。",
    "对于活动，用会话日期解释相对时间，合并同一次事件的回顾，区分不同日期重复参加的场次。",
    "有证据为同一实例才合并。",
);

pub(super) struct InventoryFact {
    label: String,
    quote: String,
    session: String,
    event_day: Option<Date>,
    identity: String,
    terms: HashSet<String>,
    folded_label: String,
}

impl InventoryFact {
    fn new(label: &str, quote: &str, session: &str, event_day: Option<Date>) -> Self {
        Self {
            identity: label.into(),
            terms: match_terms(label, quote),
            folded_label: label.to_lowercase(),
            label: label.into(),
            quote: quote.into(),
            session: session.into(),
            event_day,
        }
    }
}

pub(super) enum ExtractedChunk {
    Verified(Vec<InventoryFact>),
    Skipped,
}

pub(super) struct InventoryChunk<'a> {
    pub text: &'a str,
    pub header: String,
    pub day: Option<Date>,
}

impl InventoryChunk<'_> {
    fn single_sentence(&self) -> bool {
        let text = self.text.trim();
        text.len() <= 480
            && text.ends_with(['.', '?', '!', '。', '？', '！'])
            && evidence_sentences(text).nth(1).is_none()
    }
}

enum Passages {
    OneOriginal,
    SeparateOriginals,
}

pub(super) enum CompletionError {
    Timeout,
    Truncated,
    Failed(Error),
}

impl CompletionError {
    fn failed(reason: impl std::fmt::Display) -> Self {
        Self::Failed(split_error(reason))
    }

    fn transport(error: ureq::Error) -> Self {
        match error {
            ureq::Error::Timeout(_) | ureq::Error::StatusCode(408 | 504) => Self::Timeout,
            ureq::Error::Io(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                Self::Timeout
            }
            other => Self::failed(other),
        }
    }

    fn json(err: serde_json::Error) -> Self {
        if err.is_eof() {
            Self::Truncated
        } else {
            Self::failed(err)
        }
    }
}

impl From<CompletionError> for Error {
    fn from(error: CompletionError) -> Self {
        match error {
            CompletionError::Timeout => split_error("request timed out"),
            CompletionError::Truncated => split_error("incomplete response"),
            CompletionError::Failed(error) => error,
        }
    }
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
    pub personal_category: Option<String>,
    pub inventory_probe: Option<String>,
}

impl Plan {
    pub(super) fn lookup(query: &str) -> Self {
        Self {
            bridge_needed: false,
            intent: QueryIntent::Lookup,
            variants: vec![query.to_owned()],
            keywords: Vec::new(),
            personal_category: None,
            inventory_probe: None,
        }
    }
}

/// Separate the owner of a measurement from an event that only supplies its date.
/// The model sees the original measurement clause in isolation when finding its baseline.
fn temporal_operands(query: &str) -> Option<(&str, &str)> {
    let q = query.trim().trim_end_matches(['?', '？']).trim_end();
    let lower = q.to_ascii_lowercase();
    if ["how old ", "how long ", "how many years "]
        .iter()
        .any(|prefix| lower.starts_with(prefix))
    {
        for separator in [" when ", " by the time "] {
            if let Some(i) = lower.find(separator) {
                let (measure, event) = (q[..i].trim(), q[i + separator.len()..].trim());
                if !event.is_empty()
                    && lower[..i].split_ascii_whitespace().any(|w| {
                        matches!(
                            w,
                            "will" | "would" | "was" | "were" | "had" | "did" | "have" | "has"
                        )
                    })
                    && measure.split_ascii_whitespace().any(|w| {
                        ["i", "my", "we", "our"]
                            .iter()
                            .any(|p| w.eq_ignore_ascii_case(p))
                    })
                {
                    return Some((measure, event));
                }
            }
        }
    }
    for separator in ["的时候", "那一年", "那年"] {
        if let Some((event, measure)) = q.split_once(separator) {
            let measure = measure.trim_start_matches(['，', ',', ' ']);
            if !event.is_empty()
                && measure.contains('我')
                && ["多少岁", "几岁", "多大", "多久", "几年"]
                    .iter()
                    .any(|unit| measure.contains(unit))
            {
                return Some((measure, event));
            }
        }
    }
    None
}

/// Try short, single-clause factual questions before paying for a model plan.
pub(super) fn simple_lookup(query: &str) -> bool {
    let q = query
        .trim()
        .trim_end_matches(['?', '？'])
        .trim_end()
        .to_lowercase();
    if temporal_operands(query).is_some()
        || q.is_empty()
        || q.chars().count() > 140
        || q.contains([
            '?', '？', '.', '。', ',', '，', ':', '：', ';', '；', '、', '\n',
        ])
    {
        return false;
    }
    let words: Vec<_> = q
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    const COMPLEX: &[&str] = &[
        "and",
        "or",
        "both",
        "between",
        "before",
        "after",
        "until",
        "earlier",
        "later",
        "most",
        "least",
        "more",
        "less",
        "many",
        "average",
        "averaging",
        "combined",
        "than",
        "compared",
        "altogether",
        "often",
        "all",
        "each",
        "every",
        "list",
        "total",
        "count",
        "times",
        "compare",
        "difference",
        "versus",
        "recommend",
        "recommendation",
        "recommendations",
        "should",
        "suggest",
        "suggestions",
        "advice",
    ];
    if words.iter().any(|w| COMPLEX.contains(w))
        || q.contains("number of ")
        || q.contains(" as well as ")
    {
        return false;
    }
    if let Some(i) = words.iter().position(|w| *w == "since")
        && words.get(i + 1).is_none_or(|w| {
            !w.chars().any(|c| c.is_ascii_digit())
                && !matches!(
                    *w,
                    "last"
                        | "yesterday"
                        | "monday"
                        | "tuesday"
                        | "wednesday"
                        | "thursday"
                        | "friday"
                        | "saturday"
                        | "sunday"
                )
        })
    {
        return false;
    }
    if q.is_ascii() || words.first().is_some_and(|w| w.is_ascii()) {
        if words.contains(&"best")
            && (q.contains(" for me")
                || q.contains(" to buy")
                || !words
                    .iter()
                    .any(|w| matches!(*w, "my" | "i" | "was" | "did" | "had")))
        {
            return false;
        }
        if let ["how", measure, rest @ ..] = words.as_slice() {
            return matches!(*measure, "long" | "much" | "far" | "old" | "tall" | "heavy")
                && !rest.contains(&"when")
                && words.len() <= 24;
        }
        return words.len() <= 24
            && words.first().is_some_and(|w| {
                matches!(
                    *w,
                    "what"
                        | "which"
                        | "who"
                        | "whose"
                        | "when"
                        | "where"
                        | "did"
                        | "do"
                        | "does"
                        | "is"
                        | "was"
                        | "were"
                        | "are"
                        | "have"
                        | "has"
                        | "had"
                )
            });
    }
    ["是谁", "什么时候", "在哪", "叫什么", "是什么颜色", "几点"]
        .iter()
        .any(|s| q.contains(s))
        && ![
            "和", "或", "与", "且", "还", "分别", "比较", "比", "多少", "几次", "哪些", "建议",
            "推荐", "应该", "之前", "之后", "最", "更", "所有", "总共", "一共",
        ]
        .iter()
        .any(|s| q.contains(s))
}

#[derive(Clone)]
pub(super) struct Splitter {
    agent: ureq::Agent,
    url: String,
    chunk_timeout: Duration,
}

impl Splitter {
    pub(super) fn from_env() -> Result<Self> {
        let address = match std::env::var("MEMORYH_SPLITTER_ADDR") {
            Ok(address) => address.parse().map_err(split_error)?,
            Err(std::env::VarError::NotPresent) => SocketAddr::from(([127, 0, 0, 1], 8080)),
            Err(error) => return Err(split_error(error)),
        };
        Self::new(address)
    }

    pub(super) fn new(addr: SocketAddr) -> Result<Self> {
        if !addr.ip().is_loopback() {
            return Err(Error::InvalidQuery(
                "splitter requires a local loopback socket".into(),
            ));
        }
        let agent = ureq::Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(120)))
            .build()
            .into();
        Ok(Self {
            agent,
            url: format!("http://{addr}/v1/chat/completions"),
            chunk_timeout: Duration::from_secs(12),
        })
    }
    pub(super) fn plan(&self, query: &str) -> Result<Plan> {
        if let Some((measure, event)) = temporal_operands(query) {
            let schema = json!({"type":"object","properties":{"baseline":{"type":"string"},
                "keywords":{"type":"array","items":{"type":"string"},"maxItems":4}},
                "required":["baseline","keywords"],"additionalProperties":false});
            let prompt = concat!(
                "The speaker wants to compute a value at another time. Write ONE question that retrieves ",
                "the independent starting fact from their past statements (age or birth date for an age, ",
                "start date for an elapsed duration). Preserve the owner and the object exactly. Do not ",
                "calculate or invent a value. Use the speaker's language and first person. Include two short retrieval keywords."
            );
            let reply = self.complete(prompt, measure, schema, 128, None)?;
            let event_query = if query.trim_start().to_ascii_lowercase().starts_with("how ") {
                format!("What is the date or timing of this event: {event}?")
            } else {
                format!("这件事发生或计划在什么时间？{event}")
            };
            let baseline = reply["baseline"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty() && s.chars().count() <= 240)
                .unwrap_or(measure);
            let mut plan = parse(
                query,
                &json!({"intent":"lookup","keywords":reply["keywords"],
                "subquestions":[baseline,event_query]}),
            )?;
            // A terse rewrite may repeat the original unit ("years"). Carry the
            // independent datum (e.g. age, birth date) into this aspect's vector and score.
            if !plan.keywords.is_empty() && plan.variants.len() > 1 {
                plan.variants[1] = format!("{baseline} ({})", plan.keywords.join(", "));
            }
            return Ok(plan);
        }
        let schema = json!({"type":"object","properties":{
            "bridge_needed":{"type":"boolean"},
            "intent":{"type":"string","enum":["lookup","recommendation","inventory"]},
            "subquestions":{"type":"array","items":{"type":"string"},"maxItems":4},
            "keywords":{"type":"array","items":{"type":"string"},"minItems":2,"maxItems":4}
        },"required":["intent","subquestions","keywords","bridge_needed"],"additionalProperties":false});
        if personal_count(query) {
            let target = &query.trim_start()["how many ".len()..];
            let category = super::inventory::counted_category(target);
            let mut schema = schema;
            schema["properties"]
                .as_object_mut()
                .unwrap()
                .remove("intent");
            schema["properties"]
                .as_object_mut()
                .unwrap()
                .remove("bridge_needed");
            schema["required"] = json!(["keywords", "subquestions"]);
            let input = json!({"category":category, "question":query});
            let mut output = self.complete(
                PERSONAL_INVENTORY_PLAN,
                &input.to_string(),
                schema,
                512,
                None,
            )?;
            output["intent"] = json!("inventory");
            let mut plan = parse(query, &output)?;
            // Splitting a simple count into synonyms can change what is counted.
            // Keep only independent clauses grounded in the question's own conditions.
            let lower = target.to_ascii_lowercase();
            if lower.contains(" or ") || lower.contains(" and ") {
                let conditions: HashSet<_> = super::inventory::inventory_terms(target)
                    .filter(|term| !category.split_whitespace().any(|word| word == term))
                    .collect();
                plan.variants.retain(|v| {
                    v == query
                        || super::inventory::inventory_terms(v).any(|t| conditions.contains(&t))
                });
            } else {
                plan.variants.truncate(1);
            }
            if plan.variants.len() < 3 {
                plan.variants.truncate(1);
                let aliases = plan.keywords.join(", ");
                plan.inventory_probe = Some(format!("Which {target} ({aliases})"));
            }
            plan.personal_category = Some(category);
            return Ok(plan);
        }
        let output = self.complete(INSTRUCTION, query, schema, 512, None)?;
        parse(query, &output)
    }

    pub(super) fn distill(
        &self,
        rows: &[crate::Record],
        revision: u64,
    ) -> Result<Vec<(String, super::DistilledMeta)>> {
        use super::distilled::{Draft, lines};
        let lines = lines(rows);
        if lines.is_empty() {
            return Ok(Vec::new());
        }
        let turns: Vec<_> = lines.iter().enumerate().map(|(i,line)| json!({
            "line":i+1,"turn":line.turn+1,"session_date":session_date(&line.record.memory.source).map(|d| d.to_string()),"text":line.text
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
            self.complete(
                prompt,
                &input,
                schema,
                640,
                Some((Instant::now() + timeout, timeout)),
            )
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

    pub(super) fn follow_up(
        &self,
        question: &str,
        evidence: &[String],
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
        let input = json!({"question":question,"evidence":evidence});
        let timeout = Duration::from_secs(8);
        let instruction = r#"Resolve a serial memory question from quoted evidence. Read the missing attribute separately from the clue that identifies its owner. If a passage identifies the owner but gives no value for that attribute, copy the owner's name as anchor and search for the attribute. Use a session date only for a time question.
Example question: Which instrument does the teacher who hired Jo play?
Evidence: Mara hired Jo. Some teachers play music.
Return: {"anchor":"Mara","keywords":["Mara"],"queries":["Which instrument does Mara play?"],"status":"need_hop2"}
If another passage says Mara plays the harp, return {"anchor":"","status":"sufficient"}. Use the same empty response when no evidence identifies the referenced person or event. Check the direction of the relationship and which person owns the missing fact. Preserve first-person references when another person only supplies an event date. Respond in the question's language."#;
        let reply = self.complete(
            instruction,
            &input.to_string(),
            schema,
            192,
            Some((Instant::now() + timeout, timeout)),
        )?;
        Ok(super::hop::FollowUp::grounded(&reply, evidence, question))
    }

    pub(super) fn extract_group(
        &self,
        query: &str,
        chunks: &[InventoryChunk<'_>],
        deadline: Instant,
        personal_statements: bool,
    ) -> Result<Vec<ExtractedChunk>> {
        // Every short original has its own source index in the grouped response.
        if personal_statements {
            return match self.personal_facts(query, chunks, deadline) {
                Ok(groups) => Ok(groups.into_iter().map(ExtractedChunk::Verified).collect()),
                Err(CompletionError::Timeout | CompletionError::Truncated) => {
                    Ok(chunks.iter().map(|_| ExtractedChunk::Skipped).collect())
                }
                Err(CompletionError::Failed(error)) => Err(error),
            };
        }
        if chunks.len() > 1 && chunks.iter().all(InventoryChunk::single_sentence) {
            match self.indexed_facts(
                Passages::SeparateOriginals,
                query,
                chunks,
                deadline,
                self.chunk_timeout.saturating_mul(2),
            ) {
                Ok(groups) => {
                    return Ok(groups.into_iter().map(ExtractedChunk::Verified).collect());
                }
                Err(CompletionError::Failed(error)) => return Err(error),
                Err(CompletionError::Truncated)
                    if deadline.saturating_duration_since(Instant::now()) >= self.chunk_timeout => {
                }
                // A timed-out request can still be running on the server. Only retry
                // a truncated reply when a full single-chunk attempt fits.
                Err(CompletionError::Timeout | CompletionError::Truncated) => {
                    return Ok(chunks.iter().map(|_| ExtractedChunk::Skipped).collect());
                }
            }
        }
        chunks
            .par_iter()
            .map(
                |c| match self.extract_chunk(query, c.text, &c.header, c.day, deadline) {
                    Ok(items) => Ok(ExtractedChunk::Verified(items)),
                    Err(CompletionError::Timeout | CompletionError::Truncated) => {
                        Ok(ExtractedChunk::Skipped)
                    }
                    Err(CompletionError::Failed(error)) => Err(error),
                },
            )
            .collect()
    }

    fn personal_facts(
        &self,
        query: &str,
        chunks: &[InventoryChunk<'_>],
        deadline: Instant,
    ) -> std::result::Result<Vec<Vec<InventoryFact>>, CompletionError> {
        let pair = json!({"type":"array","items":{"type":"string"},"minItems":2,"maxItems":2});
        let mut properties = serde_json::Map::new();
        let mut passages = serde_json::Map::new();
        for (i, c) in chunks.iter().enumerate() {
            properties.insert(i.to_string(), json!({"type":"array","items":pair}));
            passages.insert(
                i.to_string(),
                json!({"text":c.text,"date":c.day.map(|d|d.to_string())}),
            );
        }
        let schema = json!({"type":"object","properties":properties,
            "required":properties.keys().collect::<Vec<_>>(),"additionalProperties":false});
        let input = json!({"question":query,"passages":passages});
        let output = self.complete(
            PERSONAL_FACT_INSTRUCTION,
            &input.to_string(),
            schema,
            384,
            Some((deadline, self.chunk_timeout)),
        )?;
        chunks
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let entries = output[i.to_string()]
                    .as_array()
                    .ok_or_else(|| CompletionError::failed("missing inventory source"))?;
                let mut facts = Vec::new();
                for entry in entries {
                    let name = entry[0]
                        .as_str()
                        .ok_or_else(|| CompletionError::failed("missing inventory item"))?;
                    let day = entry[1]
                        .as_str()
                        .ok_or_else(|| CompletionError::failed("missing occurrence day"))?;
                    if let Some(mention) = verbatim_mention(c.text, name) {
                        facts.push(InventoryFact::new(
                            mention,
                            c.text,
                            &c.header,
                            extracted_day(day, c.text, c.day),
                        ));
                    }
                }
                Ok(facts)
            })
            .collect()
    }

    fn indexed_facts(
        &self,
        kind: Passages,
        query: &str,
        chunks: &[InventoryChunk<'_>],
        deadline: Instant,
        cap: Duration,
    ) -> std::result::Result<Vec<Vec<InventoryFact>>, CompletionError> {
        let (instruction, field, value) = match kind {
            Passages::OneOriginal => (
                FACT_INSTRUCTION,
                "items",
                json!({"type":"array","items":{"type":"string"}}),
            ),
            Passages::SeparateOriginals => {
                (SHORT_FACT_INSTRUCTION, "mention", json!({"type":"string"}))
            }
        };
        let passages: Vec<_> = chunks
            .iter()
            .enumerate()
            .map(|(i, c)| json!({"source":i,"date":c.day.map(|d| d.to_string()),"text":c.text}))
            .collect();
        let input = json!({"question":query,"passages":passages});
        let schema = json!({"type":"object","properties":{"facts":{"type":"array","items":{"type":"object",
            "properties":{"source":{"type":"integer","minimum":0,"maximum":chunks.len()-1},
            (field):value,"status":{"type":"string","enum":["confirmed","excluded"]},"event_day":{"type":"string"}},
            "required":["source",field,"status","event_day"],"additionalProperties":false}}},
            "required":["facts"],"additionalProperties":false});
        let result = self.complete(
            instruction,
            &input.to_string(),
            schema,
            768,
            Some((deadline, cap)),
        )?;
        let mut found: Vec<Vec<_>> = (0..chunks.len()).map(|_| Vec::new()).collect();
        for item in result["facts"]
            .as_array()
            .ok_or_else(|| CompletionError::failed("missing facts"))?
        {
            let i = item["source"]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n < chunks.len())
                .ok_or_else(|| CompletionError::failed("invalid inventory source"))?;
            let c = &chunks[i];
            if item["status"] != "confirmed" {
                continue;
            }
            let names = match kind {
                Passages::OneOriginal => item[field]
                    .as_array()
                    .map(Vec::as_slice)
                    .ok_or_else(|| CompletionError::failed("missing inventory items"))?,
                Passages::SeparateOriginals => std::slice::from_ref(&item[field]),
            };
            let day = item["event_day"]
                .as_str()
                .and_then(|span| extracted_day(span, c.text, c.day));
            for mention in names
                .iter()
                .filter_map(Value::as_str)
                .filter_map(|m| verbatim_mention(c.text, m))
            {
                found[i].push(InventoryFact::new(mention, c.text.trim(), &c.header, day));
            }
        }
        Ok(found)
    }

    pub(super) fn extract_chunk(
        &self,
        query: &str,
        part: &str,
        date_header: &str,
        session_day: Option<Date>,
        deadline: Instant,
    ) -> std::result::Result<Vec<InventoryFact>, CompletionError> {
        let sentences: Vec<_> = evidence_sentences(part)
            .map(|text| InventoryChunk {
                text,
                header: date_header.to_owned(),
                day: session_day,
            })
            .collect();
        if sentences.is_empty() {
            return Ok(Vec::new());
        }
        let items = self.indexed_facts(
            Passages::OneOriginal,
            query,
            &sentences,
            deadline,
            self.chunk_timeout,
        )?;
        Ok(items.into_iter().flatten().collect())
    }

    pub(super) fn identify(
        &self,
        query: &str,
        mut fact: InventoryFact,
        known: &mut Vec<InventoryFact>,
        deadline: Instant,
    ) -> std::result::Result<String, CompletionError> {
        let candidates = match fact.matches(known.iter()) {
            Matches::Exact(i) => return Ok(known[i].identity.clone()),
            Matches::Candidates(indices) => indices,
        };
        if !candidates.is_empty() {
            let summary = |item: &InventoryFact| {
                json!({"名称":item.label,
                "证据":item.quote.chars().take(150).collect::<String>(), "会话":item.session,
                "发生日":item.event_day.map(|d| d.to_string())})
            };
            let input = json!({"问题":query, "新条目":summary(&fact),
                "候选":candidates.iter().map(|&i| summary(&known[i])).collect::<Vec<_>>()});
            let schema = json!({"type":"object","properties":{"match":{"type":"integer","minimum":0,
                "maximum":candidates.len()}},"required":["match"],"additionalProperties":false});
            let result = self.complete(
                MATCH_INSTRUCTION,
                &input.to_string(),
                schema,
                32,
                Some((deadline, self.chunk_timeout)),
            )?;
            let index = result["match"]
                .as_u64()
                .filter(|&n| n <= candidates.len() as u64)
                .ok_or_else(|| CompletionError::failed("invalid identity match"))?;
            if index > 0 {
                return Ok(known[candidates[index as usize - 1]].identity.clone());
            }
        }
        let mut suffix = 2;
        while known.iter().any(|f| f.identity == fact.identity) {
            fact.identity = format!("{} #{suffix}", fact.label);
            suffix += 1;
        }
        let identity = fact.identity.clone();
        known.push(fact);
        Ok(identity)
    }

    fn complete(
        &self,
        instruction: &str,
        user: &str,
        schema: Value,
        max_tokens: u32,
        deadline: Option<(Instant, Duration)>,
    ) -> std::result::Result<Value, CompletionError> {
        let format = json!({"type":"json_schema","json_schema":{"name":"result","strict":true,"schema":schema}});
        let payload = json!({"model":"memoryh-qwen3.5-2b","messages":[
            {"role":"system","content":instruction},{"role":"user","content":user}],
            "response_format":format,"temperature":0,"seed":42,"max_tokens":max_tokens,"cache_prompt":true,
            "chat_template_kwargs":{"enable_thinking":false}});
        let timeout = match deadline {
            Some((end, cap)) => end
                .checked_duration_since(Instant::now())
                .filter(|d| !d.is_zero())
                .ok_or(CompletionError::Timeout)?
                .min(cap),
            None => Duration::from_secs(120),
        };
        let bytes = self
            .agent
            .post(&self.url)
            .config()
            .timeout_global(Some(timeout))
            .build()
            .send_json(payload)
            .map_err(CompletionError::transport)?
            .body_mut()
            .read_to_vec()
            .map_err(CompletionError::transport)?;
        let response: Value = serde_json::from_slice(&bytes).map_err(CompletionError::json)?;
        let choice = &response["choices"][0];
        match choice["finish_reason"].as_str() {
            Some("stop") => {}
            Some("length") => return Err(CompletionError::Truncated),
            reason => {
                return Err(CompletionError::failed(format!(
                    "unexpected finish reason {reason:?}"
                )));
            }
        }
        let body = choice["message"]["content"]
            .as_str()
            .ok_or_else(|| CompletionError::failed("missing content"))?;
        serde_json::from_str(body).map_err(CompletionError::json)
    }
}

fn split_error(err: impl std::fmt::Display) -> Error {
    Error::InvalidQuery(format!("Qwen3.5-2B splitter: {err}"))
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

// Only discriminating words are useful when shortlisting previous instances.
fn match_terms(label: &str, quote: &str) -> HashSet<String> {
    const STOP_WORDS: &[&str] = &[
        "the",
        "and",
        "for",
        "was",
        "that",
        "this",
        "with",
        "have",
        "from",
        "some",
        "my",
        "of",
        "to",
        "in",
        "an",
        "at",
        "on",
        "it",
        "is",
        "today",
        "yesterday",
        "我的",
        "一个",
        "已经",
        "今天",
        "昨天",
    ];
    let text = crate::retrieval::normalized_text(&format!("{label} {quote}")).into_owned();
    crate::retrieval::tokenize(&text)
        .into_iter()
        .filter(|term| term.chars().count() >= 2 && !STOP_WORDS.contains(term))
        .map(str::to_owned)
        .collect()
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

// A direct personal item count stays an inventory even if the planner
// interprets a qualifier such as a pending action as a request for advice.
fn personal_count(query: &str) -> bool {
    let lower = query.to_ascii_lowercase();
    let Some(target) = lower.trim_start().strip_prefix("how many ") else {
        return false;
    };
    let unit = target.split_ascii_whitespace().next().unwrap_or_default();
    !matches!(
        unit,
        "more"
            | "fewer"
            | "less"
            | "seconds"
            | "minutes"
            | "hours"
            | "days"
            | "weeks"
            | "months"
            | "years"
            | "dollars"
            | "pounds"
            | "miles"
            | "kilometers"
            | "grams"
            | "cups"
            | "ounces"
            | "calories"
            | "degrees"
            | "percent"
    ) && target
        .split(|c: char| !c.is_alphabetic())
        .any(|w| matches!(w, "i" | "my" | "we" | "our"))
}

fn parse(query: &str, decoded: &Value) -> Result<Plan> {
    let intent = match decoded["intent"].as_str() {
        Some("lookup") => QueryIntent::Lookup,
        Some("recommendation") => QueryIntent::Recommendation,
        Some("inventory") => QueryIntent::Inventory,
        _ => return Err(split_error("invalid query intent")),
    };
    let intent = if personal_count(query) {
        QueryIntent::Inventory
    } else {
        intent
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
        bridge_needed: decoded["bridge_needed"].as_bool().unwrap_or(false)
            || super::hop::structural_hint(query),
        intent,
        variants,
        keywords,
        personal_category: None,
        inventory_probe: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn time_anchored_measurements_keep_the_original_owners_in_separate_clauses() {
        for (q, measurement, event) in [
            (
                "How long had I worked at the clinic when Mira opened her studio?",
                "How long had I worked at the clinic",
                "Mira opened her studio",
            ),
            (
                "How old will my dog be by the time Pat graduates?",
                "How old will my dog be",
                "Pat graduates",
            ),
            ("小林毕业的时候，我工作了几年？", "我工作了几年", "小林毕业"),
        ] {
            assert_eq!(temporal_operands(q), Some((measurement, event)));
            assert!(!simple_lookup(q));
        }
        assert!(temporal_operands("When did my friend move?").is_none());
    }

    #[test]
    fn compound_lookup_keeps_explicit_questions_when_the_model_returns_no_clauses() {
        let output = json!({"intent":"lookup","subquestions":[],"keywords":["coat","notebook"]});
        let query = "Answer separately. What color was my coat? Where is my notebook?";
        assert_eq!(
            parse(query, &output).unwrap().variants,
            [query, "What color was my coat?", "Where is my notebook?"]
        );
        let query = "外套是什么颜色？笔记本在哪里？";
        assert_eq!(
            parse(query, &output).unwrap().variants,
            [query, "外套是什么颜色？", "笔记本在哪里？"]
        );
        let query = "What color was my coat?";
        assert_eq!(parse(query, &output).unwrap().variants, [query]);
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
    fn explicit_personal_counts_keep_inventory_through_qualifiers() {
        let output = json!({"intent":"lookup","subquestions":[]});
        assert_eq!(
            parse("How many deliveries do I still need to collect?", &output)
                .unwrap()
                .intent,
            QueryIntent::Inventory
        );
        assert_eq!(
            parse("How many weeks since my last delivery?", &output)
                .unwrap()
                .intent,
            QueryIntent::Lookup
        );
        assert_eq!(
            parse("How many more books did I read this year?", &output)
                .unwrap()
                .intent,
            QueryIntent::Lookup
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
