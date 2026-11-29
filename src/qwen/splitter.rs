mod distillation;
mod identity;
use super::evidence::{Date, session_date};
use super::llm::{
    CompletionError, HttpAdapter, LlmRole, ModelRouter, ResourceKind, SchemaSpec, StructuredRequest,
};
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
    "比较或计算（含询问某事发生时多大或已经多久）若依赖分别存储的事实，把每个必要操作数写成独立子问题，保留对象与时间；",
    "并列问题也拆开。",
    "单个事实，或只有一种收录条件的清点题，subquestions 必须是空数组。清点题若明确并列两种动作或状态，分别检索各自的证据。不要生成背景知识、同义追问或后续任务。",
    "subquestions 为零或二至四条，不补充事实。keywords 写二至四个同语言的核心实体、简称或同义词。英文名词用单数，补充说话者可能使用的另一种动作或身份表达，不写 count 等问题类型，不猜答案。",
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
    pub(super) fn plan(&self, query: &str) -> Result<Plan> {
        let schema = json!({"type":"object","properties":{
            "bridge_needed":{"type":"boolean"},
            "intent":{"type":"string","enum":["lookup","recommendation","inventory"]},
            "subquestions":{"type":"array","items":{"type":"string"},"maxItems":4},
            "keywords":{"type":"array","items":{"type":"string"},"minItems":2,"maxItems":4}
        },"required":["intent","subquestions","keywords","bridge_needed"],"additionalProperties":false});
        let output = self.complete(LlmRole::Plan, INSTRUCTION, query, schema, 512, None)?;
        parse(query, &output)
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
If another passage says Mara plays the harp, return {"anchor":"","status":"sufficient"}. Use the same empty response when no evidence identifies the referenced person or event. Check the direction of the relationship and which person owns the missing fact. Preserve first-person references when another person only supplies an event date. Respond in the question's language."#;
        let reply = self.complete(
            LlmRole::FollowUp,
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
    ) -> Result<Vec<ExtractedChunk>> {
        // Every short original has its own source index in the grouped response.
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
            LlmRole::Inventory,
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
                LlmRole::Inventory,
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
        role: LlmRole,
        instruction: &str,
        input: &str,
        constraints: impl Into<SchemaSpec>,
        max_tokens: u32,
        deadline: Option<(Instant, Duration)>,
    ) -> std::result::Result<Value, CompletionError> {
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
        bridge_needed: decoded["bridge_needed"].as_bool().unwrap_or(false),
        intent,
        variants,
        keywords,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
