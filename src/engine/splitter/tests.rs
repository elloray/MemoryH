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
    // Multi-variant inventory keeps the recall view when topics/keywords add novel terms.
    plan.variants.push("Which exhibitions did I visit last year?".into());
    assert_eq!(
        plan.inventory_recall_view().as_deref(),
        Some("exhibition show gallery visit")
    );
    // When every topic/keyword token is already present in variants, skip the redundant view.
    plan.variants
        .push("Did I attend any exhibition, gallery visit, or show?".into());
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
