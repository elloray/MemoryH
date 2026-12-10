use serde_json::{Value, json};
use std::time::{Duration, Instant};

use super::{Splitter, atoms, evidence_sentences, split_error};
use crate::Result;
use crate::engine::evidence::Date;
use crate::engine::hop;
use crate::engine::llm::{LlmRole, SchemaSpec};

pub(super) const INSTRUCTION: &str = concat!(
    "bridge_needed 只在需要先查到未具名的人、地点或事件日期才能回答时为 true。并列的独立问题为 false。",
    "你负责记忆检索。",
    "只分析问题，不作答，检索用语保持与原问题同一语言。",
    "intent 选 lookup（单次特定事件的事实、时间，或两项事实的差值和先后比较）、recommendation（用户要适合自己情况的建议、选择或方案）、inventory（需要清点、列举不同物件或事件，包括累计次数、件数、总费用或总时长）。",
    "清点用户拥有、参与或待办理的项目一律选 inventory。计算时间间隔或数量差选 lookup。子问保留原问题的人称和条件，不泛化成通常情况。",
    "比较或计算（含询问某事发生时多大或已经多久）若依赖分别存储的事实，必须把两个操作数分别写成独立子问，保留对象与时间；",
    "询问两件事谁先发生，分别查两者日期；询问某事件之前做过多少事，分别查符合条件的事件和界定范围的事件，intent 仍为 inventory。并列问题也拆开。",
    "单个事实，或不依赖另一事件、只有一种收录条件的清点题，subquestions 必须是空数组。清点题若明确并列两种动作或状态，分别检索各自的证据。不要生成背景知识、同义追问或后续任务。",
    "subquestions 为零或二至四条，不补充事实。keywords 写二至六个同语言的核心实体、简称、同义词或常见下位词。英文名词用单数，补充说话者可能使用的另一种动作或身份表达，不写 count 等问题类型，不猜答案。",
    "涉及集合类或泛称名词时，keywords 和 topics 需补充日常口语中最常见的具体成员或下位词（如 pet 补 dog、cat；vehicle 补 car、bike）。",
    "仅 inventory 输出 inventory_filters，每种收录条件一组。topics 用英文单数类别、同义词及常见具体下位词，states 选拥有 owned、购买 purchased、完成 completed、待办 pending、计划 planned，subject 填 user、人名或不限 *。time_quote 照抄题中时间范围，from/until 填 ISO 起止日，无限制三项留空。提问日期仅供换算。",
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
common ::= ",\"keywords\":[" string "," string ("," string){0,4} "],\"subquestions\":[" (string ("," string){1,3})? "]"
filter ::= "{\"subject\":" string ",\"states\":[" state ("," state){0,4} "],\"topics\":[" string ("," string){0,5} "],\"time_quote\":" (unbounded | bounded) "}"
unbounded ::= "\"\",\"from\":\"\",\"until\":\"\""
bounded ::= "\"" char+ "\"" ",\"from\":" date ",\"until\":" date
state ::= "\"owned\"" | "\"purchased\"" | "\"completed\"" | "\"pending\"" | "\"planned\""
boolean ::= "true" | "false"
string ::= "\"" char* "\""
char ::= [^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
date ::= "\"\"" | "\"" [0-9]{4} "-" [0-9]{2} "-" [0-9]{2} "\""
"#;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum QueryIntent {
    #[default]
    Lookup,
    Recommendation,
    Inventory,
}

pub(in crate::engine) struct Plan {
    pub bridge_needed: bool,
    pub intent: QueryIntent,
    pub variants: Vec<String>,
    pub keywords: Vec<String>,
    pub inventory: Vec<atoms::Filter>,
}

impl Plan {
    pub(in crate::engine) fn inventory_recall_view(&self) -> Option<String> {
        if self.intent != QueryIntent::Inventory {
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
        if terms.is_empty() {
            return None;
        }
        let view = terms.join(" ");
        if self.variants.iter().any(|v| v.eq_ignore_ascii_case(&view)) {
            return None;
        }
        if self.variants.len() > 1 {
            let existing: std::collections::HashSet<String> = self
                .variants
                .iter()
                .flat_map(|v| {
                    let norm = crate::retrieval::normalized_text(v).into_owned();
                    crate::retrieval::tokenize(&norm)
                        .into_iter()
                        .map(str::to_owned)
                        .collect::<Vec<_>>()
                })
                .collect();
            let adds_term = terms.iter().any(|t| {
                let norm = crate::retrieval::normalized_text(t);
                crate::retrieval::tokenize(&norm)
                    .into_iter()
                    .any(|tok| !existing.contains(tok))
            });
            if !adds_term {
                return None;
            }
        }
        Some(view)
    }
}

impl Splitter {
    pub(in crate::engine) fn plan(&self, query: &str, date: Option<Date>) -> Result<Plan> {
        let ordinary = json!({"type":"object","properties":{
            "bridge_needed":{"type":"boolean"},"intent":{"enum":["lookup","recommendation"]},
            "subquestions":{"type":"array","items":{"type":"string"},"maxItems":4},
            "keywords":{"type":"array","items":{"type":"string"},"minItems":2,"maxItems":6}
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
        let timeout = self.plan_timeout;
        let output = self.complete(
            LlmRole::Plan,
            INSTRUCTION,
            input,
            schema,
            512,
            Some((Instant::now() + timeout, timeout)),
        )?;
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

    pub(in crate::engine) fn follow_up(
        &self,
        question: &str,
        evidence: &[hop::Evidence],
        bridge_needed: bool,
    ) -> Result<Option<hop::FollowUp>> {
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
        let instruction = r#"Resolve a serial memory question from quoted evidence. Read the missing attribute separately from the clue that identifies its owner. Never repeat the original question verbatim. If a passage identifies the owner but gives no value for that attribute, copy the owner's name as anchor and search for the attribute. If a comparison or difference question needs two separately stored facts and the evidence only gives one value, copy a grounded clue from the evidence as anchor and search directly for the missing second fact. Use a session date only for a time question.
Example 1 (entity bridge): Which instrument does the teacher who hired Jo play?
Evidence: Mara hired Jo. Some teachers play music.
Return: {"anchor":"Mara","keywords":["Mara"],"queries":["Which instrument does Mara play?"],"status":"need_hop2"}
Example 2 (missing operand): How much heavier is my current pack than my old pack?
Evidence: My old pack weighed 12 pounds.
Return: {"anchor":"pack","keywords":["pack"],"queries":["How much does my current pack weigh?"],"status":"need_hop2"}
If the evidence already supplies all needed values, return {"anchor":"","status":"sufficient"}. Use the same empty response when no evidence identifies the referenced person, object, or event. Check the direction of the relationship and which person owns the missing fact. Roles identify speakers and cannot be clues. Keep the original subject of each action, including first-person references. Respond in the question's language."#;
        let reply = self.complete(
            LlmRole::FollowUp,
            instruction,
            &input.to_string(),
            schema,
            192,
            Some((Instant::now() + timeout, timeout)),
        )?;
        Ok(hop::FollowUp::grounded(
            &reply,
            evidence,
            question,
            bridge_needed,
        ))
    }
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
pub(super) fn same_dated_action(items: &str, time: &str) -> bool {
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

pub(super) fn parse(query: &str, decoded: &Value) -> Result<Plan> {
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
        let allow_omissions = !bridge_needed && !crate::engine::aggregate_question(query);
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
        for item in items.iter().take(6) {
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
