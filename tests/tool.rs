// The board as a tool: grounding decides priority, calls only grow the log, replays agree, and the JSON-lines protocol.
use reason_lm::engine::claim_log::Board;
use reason_lm::engine::tool::{BoardTool, SourceKind, handle_line};
use serde_json::{Value, json};

fn dosing_module_json() -> Value {
    let variable = |name: &str, sort: &str, role: &str, unit: &str, allowed: &[&str]| json!({
        "name": name, "sort": sort, "role": role, "unit": unit, "allowed": allowed, "description": name.replace('_', " "),
    });
    json!({
        "name": "dosing",
        "smtlib": "(declare-const activity_score Real) (declare-const body_surface_area Real) (declare-const planned_dose Real)
                   (declare-const avoid Bool) (declare-const starting_dose Real)
                   (assert (= avoid (<= activity_score 0.5)))
                   (assert (= starting_dose (ite avoid 0.0 (* planned_dose body_surface_area))))",
        "variables": [
            variable("activity_score", "real", "input", "", &["0", "0.5", "1", "1.5", "2"]),
            variable("body_surface_area", "real", "input", "m2", &[]),
            variable("planned_dose", "real", "input", "mg/m2", &[]),
            variable("avoid", "bool", "goal", "", &[]),
            variable("starting_dose", "real", "goal", "", &[]),
        ],
    })
}

fn dosing_tool() -> BoardTool {
    let mut tool = BoardTool::new();
    tool.add_module(serde_json::from_value(dosing_module_json()).unwrap()).unwrap();
    tool.add_source("chart", "DPYD activity score 2, BSA 1.8 m2, planned 1000 mg/m2", SourceKind::Record).unwrap();
    tool.add_source("old_chart", "activity score 0.5 on the 2019 visit", SourceKind::Record).unwrap();
    tool.add_source("guideline", "patients with score 1 get a reduced dose", SourceKind::Retrieved).unwrap();
    tool.add_source("thinking", "the activity score is 0.5, so avoid", SourceKind::Thought).unwrap();
    tool
}

fn event_of(answer: &Value) -> usize {
    answer["event"].as_u64().unwrap() as usize
}

fn goal_board(tool: &mut BoardTool) -> Board {
    let ideal = tool.log().every_event();
    let mut log_copy = reason_lm::engine::claim_log::ClaimLog::default();
    for event in tool.log().events() {
        log_copy.append(&event.producer, &event.after, event.entries.clone()).unwrap();
    }
    log_copy.defeasible_board(&ideal).unwrap()
}

#[test]
fn grounding_sets_the_priority_not_the_caller() {
    let mut tool = dosing_tool();
    let in_record = tool.set("activity_score", "2", "chart").unwrap();
    assert_eq!((in_record["grounded"].clone(), in_record["priority"].clone()), (json!(true), json!("premise")));
    assert!(in_record.get("reason").is_none());
    let from_me = tool.set("activity_score", "2", "me").unwrap();
    assert_eq!((from_me["grounded"].clone(), from_me["priority"].clone()), (json!(false), json!("assumed")));
    let absent = tool.set("activity_score", "1", "chart").unwrap();
    assert_eq!((absent["grounded"].clone(), absent["priority"].clone()), (json!(false), json!("assumed")));
    assert_eq!(absent["reason"], json!("value not written in the source"));
    assert_eq!(tool.set("activity_score", "1", "nowhere").unwrap()["reason"], json!("no such source"));
    let retrieved = tool.set("activity_score", "1", "guideline").unwrap();
    assert_eq!((retrieved["grounded"].clone(), retrieved["priority"].clone()), (json!(true), json!("retrieved")));
    let thought = tool.set("activity_score", "0.5", "thinking").unwrap();
    assert_eq!((thought["grounded"].clone(), thought["priority"].clone()), (json!(true), json!("inferred")));
    let producers: Vec<&str> = tool.log().events().iter().map(|event| event.producer.as_str()).collect();
    // a value the chart does not write is the model's, not the chart's
    assert_eq!(producers, ["knowledge", "chart", "model", "model", "model", "guideline", "thinking"]);
    // a number is compared as a number: "2.0" is the "2" the record writes
    assert_eq!(tool.set("activity_score", "2.0", "chart").unwrap()["grounded"], json!(true));
}

#[test]
fn a_boolean_is_never_grounded_by_text() {
    let mut tool = BoardTool::new();
    let mut module = dosing_module_json();
    module["smtlib"] = json!("(declare-const on_warfarin Bool) (declare-const avoid Bool) (assert (= avoid on_warfarin))");
    module["variables"] = json!([{"name": "on_warfarin", "sort": "bool", "role": "input"}, {"name": "avoid", "sort": "bool", "role": "goal"}]);
    tool.add_module(serde_json::from_value(module).unwrap()).unwrap();
    tool.add_source("chart", "on warfarin: true", SourceKind::Record).unwrap();
    let answer = tool.set("on_warfarin", "true", "chart").unwrap();
    assert_eq!((answer["grounded"].clone(), answer["priority"].clone()), (json!(false), json!("assumed")));
    assert_eq!(answer["reason"], json!("a boolean needs the data pipe to confirm it"));
}

#[test]
fn set_rejects_what_the_board_cannot_take() {
    let mut tool = dosing_tool();
    assert!(tool.set("weight", "70", "me").is_err());
    assert!(tool.set("avoid", "true", "me").is_err());
    assert!(tool.set("activity_score", "0.75", "me").is_err());
    assert!(tool.set("planned_dose", "lots", "me").is_err());
    assert_eq!(tool.log().events().len(), 1);
}

#[test]
fn calls_only_grow_the_log_and_the_board_knows_more() {
    let mut tool = dosing_tool();
    let mut boards = vec![goal_board(&mut tool)];
    for (variable, value, source) in [("planned_dose", "1000", "chart"), ("activity_score", "2", "chart"), ("body_surface_area", "1.8", "chart")] {
        let before = tool.log().events().len();
        tool.set(variable, value, source).unwrap();
        assert_eq!(tool.log().events().len(), before + 1);
        boards.push(goal_board(&mut tool));
    }
    for later in 1..boards.len() {
        assert!(boards[later - 1].knows_at_most(&boards[later]), "board {later} lost knowledge");
    }
    assert_eq!(tool.ask("starting_dose").unwrap()["value"], json!("1800"));
    // after the last event, every event precedes the next one
    for (event_id, event) in tool.log().events().iter().enumerate() {
        assert_eq!(event.after, (0..event_id).collect::<Vec<_>>());
    }
}

#[test]
fn a_retraction_by_the_same_producer_takes_the_value_back() {
    let mut tool = dosing_tool();
    tool.set("planned_dose", "1000", "chart").unwrap();
    tool.set("body_surface_area", "1.8", "chart").unwrap();
    let activity = tool.set("activity_score", "2", "chart").unwrap();
    assert_eq!(tool.ask("starting_dose").unwrap()["value"], json!("1800"));
    let answer = tool.retract(event_of(&activity)).unwrap();
    let goals = answer["goals"].as_array().unwrap();
    let dose = goals.iter().find(|state| state["goal"] == "starting_dose").unwrap();
    assert_eq!(dose["status"], json!("unknown"));
    assert_eq!(tool.log().events().last().unwrap().producer, "chart");
    assert!(tool.retract(event_of(&activity)).is_err());
    assert!(tool.retract(0).is_err(), "the module event was not made through set");
    assert!(tool.retract(99).is_err());
}

fn overridden_producers(state: &Value) -> Vec<(String, String, Vec<String>)> {
    state["overridden"].as_array().map_or(Vec::new(), |entries| entries.iter().map(|entry| (
        entry["variable"].as_str().unwrap().to_string(), entry["value"].as_str().unwrap().to_string(),
        entry["producers"].as_array().unwrap().iter().map(|producer| producer.as_str().unwrap().to_string()).collect(),
    )).collect())
}

#[test]
fn data_outranks_the_model() {
    let mut tool = dosing_tool();
    tool.set("activity_score", "2", "chart").unwrap();
    tool.set("planned_dose", "1000", "chart").unwrap();
    tool.set("body_surface_area", "1.8", "chart").unwrap();
    let assumed = tool.set("body_surface_area", "2.5", "me").unwrap();
    assert_eq!(assumed["priority"], json!("assumed"));
    let state = tool.ask("starting_dose").unwrap();
    assert_eq!(state["value"], json!("1800"));
    assert_eq!(overridden_producers(&state), [("body_surface_area".to_string(), "2.5".to_string(), vec!["model".to_string()])]);
    assert_eq!(tool.why("starting_dose").unwrap()["overridden"][0]["producers"], json!(["model"]));
    let retracted = tool.retract(event_of(&assumed)).unwrap();
    assert!(retracted["goals"].as_array().unwrap().iter().all(|goal| goal.get("overridden").is_none()));
}

#[test]
fn retrieved_loses_to_a_premise_and_to_a_thought() {
    let mut tool = dosing_tool();
    tool.set("activity_score", "1", "guideline").unwrap();
    tool.set("activity_score", "0.5", "old_chart").unwrap();
    assert_eq!(tool.ask("avoid").unwrap()["value"], json!(true));

    let mut tool = dosing_tool();
    tool.set("activity_score", "1", "guideline").unwrap();
    tool.set("activity_score", "0.5", "thinking").unwrap();
    let state = tool.ask("avoid").unwrap();
    assert_eq!(state["value"], json!(true));
    assert_eq!(overridden_producers(&state), [("activity_score".to_string(), "1".to_string(), vec!["guideline".to_string()])]);
}

#[test]
fn an_assumed_value_nobody_contradicts_decides_the_goal() {
    let mut tool = dosing_tool();
    tool.set("activity_score", "2", "me").unwrap();
    let state = tool.ask("avoid").unwrap();
    assert_eq!(state["value"], json!(false));
    assert!(state.get("overridden").is_none());
    let support = tool.why("avoid").unwrap();
    assert_eq!(support["rests_on"][0]["priority"], json!("assumed"));
    assert_eq!(support["rests_on"][0]["producers"], json!(["model"]));
}

#[test]
fn replay_and_reload_give_identical_answers() {
    let operations = vec![
        json!({"op": "set", "variable": "planned_dose", "value": "1000", "source": "chart"}),
        json!({"op": "set", "variable": "activity_score", "value": "1", "source": "me"}),
        json!({"op": "set", "variable": "body_surface_area", "value": "1.8", "source": "chart"}),
        json!({"op": "retract", "event": 2}),
        json!({"op": "set", "variable": "activity_score", "value": "2", "source": "chart"}),
    ];
    let queries = [json!({"op": "ask", "goal": "avoid"}), json!({"op": "ask", "goal": "starting_dose"}),
                   json!({"op": "why", "goal": "starting_dose"})];
    let answers = |tool: &mut BoardTool| -> Vec<Value> { queries.iter().map(|query| tool.call(query).unwrap()).collect() };

    let mut first = dosing_tool();
    let mut second = dosing_tool();
    for operation in &operations {
        assert_eq!(first.call(operation).unwrap(), second.call(operation).unwrap());
    }
    let first_answers = answers(&mut first);
    assert_eq!(first_answers, answers(&mut second));
    assert_eq!(first_answers[1]["value"], json!("1800"));

    let path = std::env::temp_dir().join(format!("board_tool_{}.json", std::process::id()));
    first.save_to_file(&path).unwrap();
    let mut reopened = BoardTool::open_from_file(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(first_answers, answers(&mut reopened));
    assert_eq!(first.sources(), reopened.sources());
    assert!(reopened.retract(5).is_ok(), "set events survive a save");
    assert!(reopened.retract(2).is_err(), "retracted events stay retracted");
}

#[test]
fn missing_data_returns_the_deciding_inputs_and_the_question() {
    let mut tool = dosing_tool();
    tool.set("activity_score", "1.5", "me").unwrap();
    tool.set("planned_dose", "1000", "chart").unwrap();
    let state = tool.ask("starting_dose").unwrap();
    assert_eq!(state["status"], json!("unknown"));
    assert_eq!(state["deciding_inputs"], json!([["body_surface_area"]]));
    assert_eq!(state["question"], json!("To settle starting dose, I need body surface area."));
    assert!(tool.ask("activity_score").is_err());
}

#[test]
fn conflicting_records_name_both_producers() {
    let mut tool = dosing_tool();
    tool.set("activity_score", "2", "chart").unwrap();
    tool.set("activity_score", "0.5", "old_chart").unwrap();
    let state = tool.ask("avoid").unwrap();
    assert_eq!(state["status"], json!("conflict"));
    let mut producers: Vec<String> = state["entries"].as_array().unwrap().iter()
        .flat_map(|entry| entry["producers"].as_array().unwrap().iter().map(|producer| producer.as_str().unwrap().to_string())).collect();
    producers.sort();
    assert_eq!(producers, ["chart", "old_chart"]);
}

#[test]
fn why_lists_exactly_the_values_the_goal_rests_on() {
    let mut tool = dosing_tool();
    tool.set("activity_score", "0.5", "old_chart").unwrap();
    tool.set("planned_dose", "1000", "chart").unwrap();
    let state = tool.why("starting_dose").unwrap();
    let variables: Vec<&str> = state["rests_on"].as_array().unwrap().iter().map(|entry| entry["variable"].as_str().unwrap()).collect();
    assert_eq!(variables, ["activity_score"], "an avoided drug is 0 whatever the dose or area");
    assert_eq!(state["rests_on"][0]["producers"], json!(["old_chart"]));
    assert_eq!(state["value"], json!("0"));
}

#[test]
fn the_schema_names_the_modules_variables() {
    let tool = dosing_tool();
    let schema = tool.schema();
    let functions: Vec<&str> = schema.as_array().unwrap().iter().map(|spec| spec["function"]["name"].as_str().unwrap()).collect();
    assert_eq!(functions, ["set", "ask", "why", "retract", "claim"]);
    let properties = &schema[0]["function"]["parameters"]["properties"];
    assert_eq!(properties["variable"]["enum"], json!(["activity_score", "body_surface_area", "planned_dose"]));
    assert_eq!(properties["source"]["enum"], json!(["chart", "guideline", "old_chart", "thinking", "me"]));
    assert_eq!(schema[1]["function"]["parameters"]["properties"]["goal"]["enum"], json!(["avoid", "starting_dose"]));
    assert!(properties["variable"]["description"].as_str().unwrap().contains("planned_dose: planned dose (mg/m2)"));
}

#[test]
fn the_real_cpic_module_loads_and_asks() {
    let module_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../items/cpic/dpyd-module.json");
    let Ok(module_text) = std::fs::read_to_string(module_path) else { return };
    let mut tool = BoardTool::new();
    tool.add_module(serde_json::from_str(&module_text).unwrap()).unwrap();
    let state = tool.ask("avoid").unwrap();
    assert_eq!(state["status"], json!("unknown"));
}

#[test]
fn the_protocol_answers_one_line_per_request() {
    let mut tool = BoardTool::new();
    let module_line = json!({"op": "add_module", "module": dosing_module_json()}).to_string();
    let added: Value = serde_json::from_str(&handle_line(&mut tool, &module_line)).unwrap();
    assert_eq!(added, json!({"ok": true, "event": 0, "variables": ["activity_score", "body_surface_area", "planned_dose", "avoid", "starting_dose"]}));

    let source_line = r#"{"op": "add_source", "name": "chart", "text": "activity score 0, dose 1000 mg/m2", "kind": "record"}"#;
    assert_eq!(handle_line(&mut tool, source_line), r#"{"name":"chart","ok":true}"#);
    let set_answer: Value = serde_json::from_str(&handle_line(&mut tool,
        r#"{"op": "set", "variable": "activity_score", "value": 0, "source": "chart"}"#)).unwrap();
    assert_eq!(set_answer, json!({"ok": true, "event": 1, "grounded": true, "priority": "premise"}));
    let ask_answer: Value = serde_json::from_str(&handle_line(&mut tool, r#"{"op": "ask", "goal": "avoid"}"#)).unwrap();
    assert_eq!(ask_answer, json!({"ok": true, "goal": "avoid", "value": true}));

    for bad_line in ["not json", "[1]", "{}", r#"{"op": "dance"}"#, r#"{"op": "set", "variable": "avoid", "value": "1", "source": "me"}"#,
                     r#"{"op": "add_module", "module": {"name": 3}}"#, r#"{"op": "retract", "event": -1}"#] {
        let answer: Value = serde_json::from_str(&handle_line(&mut tool, bad_line)).unwrap();
        assert_eq!(answer["ok"], json!(false), "{bad_line}");
        assert!(answer["error"].is_string());
    }
    let after_errors: Value = serde_json::from_str(&handle_line(&mut tool, r#"{"op": "ask", "goal": "avoid"}"#)).unwrap();
    assert_eq!(after_errors, ask_answer);
}

#[test]
fn an_alias_is_stored_as_the_allowed_name_and_grounds_in_a_record_that_writes_it() {
    let module_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../items/cpic/dpyd-module.json");
    let mut tool = BoardTool::new();
    tool.add_module(serde_json::from_str(&std::fs::read_to_string(module_path).unwrap()).unwrap()).unwrap();
    tool.add_source("lab", "DPYD genotype *1/*2A", SourceKind::Record).unwrap();
    let answer = tool.set("second_allele", "*13", "lab").unwrap();
    assert_eq!((answer["grounded"].clone(), answer["priority"].clone()), (json!(false), json!("assumed")));
    let answer = tool.set("second_allele", "c.1905+1G>A", "lab").unwrap();
    assert_eq!((answer["grounded"].clone(), answer["priority"].clone()), (json!(true), json!("premise")));
    let answer = tool.set("second_allele", "*2a", "lab").unwrap();
    assert_eq!((answer["grounded"].clone(), answer["priority"].clone()), (json!(true), json!("premise")));
    let stored = &tool.log().events().last().unwrap().entries[0].claim;
    assert!(matches!(stored, reason_lm::engine::claim_log::Claim::Value { value, .. } if value == "c.1905+1G>A (*2A)"));
}

fn reading_tool() -> BoardTool {
    let mut tool = BoardTool::new();
    tool.add_source("story", "Bob is big. Bob is not tall. Bob is not red. Yumpuses are red. Bob is a yumpus. If something is big then it is red.", SourceKind::Record).unwrap();
    tool.add_source("notes", "Bob is small.", SourceKind::Retrieved).unwrap();
    tool
}

fn claim_lines(tool: &mut BoardTool, source: &str, sentence: &str, lines: &[&str]) -> Value {
    tool.call(&json!({"op": "claim", "source": source, "sentence": sentence, "claims": lines})).unwrap()
}

fn truth_of(tool: &mut BoardTool, query: &str) -> Value {
    tool.call(&json!({"op": "ask", "query": query})).unwrap()["truth"].clone()
}

#[test]
fn a_fact_and_a_rule_make_the_atom_true() {
    let mut tool = reading_tool();
    let answer = claim_lines(&mut tool, "story", "Bob is big.", &["bob is big"]);
    assert_eq!((answer["lines"][0]["grounded"].clone(), answer["lines"][0]["priority"].clone()), (json!(true), json!("premise")));
    claim_lines(&mut tool, "story", "If something is big then it is red.", &["if something is big then it is red"]);
    let asked = tool.call(&json!({"op": "ask", "query": "bob is red"})).unwrap();
    assert_eq!(asked["truth"], json!("True"));
    assert_eq!(asked["rests_on"].as_array().unwrap().len(), 2);
    assert_eq!(asked["rests_on"][0]["producers"], json!(["story"]));
    assert_eq!(truth_of(&mut tool, "bob is not red"), json!("False"));
}

#[test]
fn a_negated_head_makes_the_atom_false_and_a_missing_fact_unknown() {
    let mut tool = reading_tool();
    claim_lines(&mut tool, "story", "Bob is big.", &["bob is big"]);
    claim_lines(&mut tool, "story", "If something is big then it is red.", &["if something is big and it is not tall then it is not red"]);
    assert_eq!(truth_of(&mut tool, "bob is red"), json!("Unknown"), "the body needs bob not tall");
    claim_lines(&mut tool, "story", "Bob is not tall.", &["bob is not tall"]);
    assert_eq!(truth_of(&mut tool, "bob is red"), json!("False"));
    assert_eq!(truth_of(&mut tool, "carol is red"), json!("Unknown"));
    assert_eq!(truth_of(&mut tool, "bob is yumpus"), json!("Unknown"));
}

#[test]
fn a_contradiction_inside_one_layer_is_both() {
    let mut tool = reading_tool();
    claim_lines(&mut tool, "story", "Bob is big.", &["bob is big"]);
    claim_lines(&mut tool, "story", "Bob is not red.", &["bob is not red"]);
    claim_lines(&mut tool, "story", "If something is big then it is red.", &["if something is big then it is red"]);
    assert_eq!(truth_of(&mut tool, "bob is red"), json!("Both"));
}

#[test]
fn a_line_failing_the_copy_check_is_assumed_and_a_premise_overrides_it() {
    let mut tool = reading_tool();
    let answer = claim_lines(&mut tool, "story", "Bob is big.", &["bob is small"]);
    let line = &answer["lines"][0];
    assert_eq!((line["grounded"].clone(), line["priority"].clone()), (json!(false), json!("assumed")));
    assert_eq!(line["reason"], json!("not in the sentence: small"));
    assert_eq!(tool.log().events()[line["event"].as_u64().unwrap() as usize].producer, "model");
    assert_eq!(truth_of(&mut tool, "bob is small"), json!("True"), "alone, the model's belief stands");
    claim_lines(&mut tool, "story", "Bob is big.", &["bob is not big"]);
    let from_me = claim_lines(&mut tool, "me", "Bob is big.", &["bob is big"]);
    assert_eq!(from_me["lines"][0]["reason"], json!("no source given"));
    let asked = tool.call(&json!({"op": "ask", "query": "bob is big"})).unwrap();
    assert_eq!(asked["truth"], json!("False"), "the Premise stands over the model's contrary belief");
    assert_eq!(asked["overridden"][0]["priority"], json!("assumed"));
    assert_eq!(asked["overridden"][0]["producers"], json!(["model"]));
}

#[test]
fn a_sentence_the_source_does_not_hold_is_not_grounded_in_it() {
    let mut tool = reading_tool();
    let answer = claim_lines(&mut tool, "story", "Bob is rich.", &["bob is rich"]);
    assert_eq!(answer["lines"][0]["reason"], json!("sentence not in the source"));
    assert_eq!(claim_lines(&mut tool, "nowhere", "Bob is rich.", &["bob is rich"])["lines"][0]["reason"], json!("no such source"));
    let retrieved = claim_lines(&mut tool, "notes", "Bob is small.", &["bob is small"]);
    assert_eq!(retrieved["lines"][0]["priority"], json!("retrieved"));
    let inline = claim_lines(&mut tool, "retrieved:web", "Bob is rich.", &["bob is rich"]);
    assert_eq!(inline["lines"][0]["priority"], json!("retrieved"));
}

#[test]
fn a_thoughts_rule_can_be_retracted() {
    let mut tool = reading_tool();
    claim_lines(&mut tool, "story", "Bob is big.", &["bob is big"]);
    let thought = claim_lines(&mut tool, "thought", "If something is big then it is red.", &["if something is big then it is red"]);
    assert_eq!(thought["lines"][0]["priority"], json!("inferred"));
    assert_eq!(truth_of(&mut tool, "bob is red"), json!("True"));
    let retracted = tool.call(&json!({"op": "retract", "event": thought["lines"][0]["event"]})).unwrap();
    assert!(retracted["event"].is_u64());
    assert_eq!(truth_of(&mut tool, "bob is red"), json!("Unknown"));
}

#[test]
fn a_parse_error_is_reported_for_its_line_and_the_rest_go_in() {
    let mut tool = reading_tool();
    let answer = claim_lines(&mut tool, "story", "Bob is big. Bob is not tall.", &["bob is big; bob runs", "if bob is big", "bob is", "none", "bob is not tall"]);
    let lines = answer["lines"].as_array().unwrap();
    assert_eq!(lines.len(), 6);
    assert_eq!(lines[0]["grounded"], json!(true));
    for failed in [&lines[1], &lines[2], &lines[3]] {
        assert!(failed["error"].is_string(), "{failed}");
    }
    assert_eq!(lines[4]["none"], json!(true));
    assert_eq!(lines[5]["grounded"], json!(true));
    assert_eq!(truth_of(&mut tool, "bob is not tall"), json!("True"));
    let rejected: Value = serde_json::from_str(&handle_line(&mut tool, r#"{"op": "ask", "query": "bob is red and big"}"#)).unwrap();
    assert_eq!(rejected["ok"], json!(true), "a multi word word is still one literal");
    let not_a_fact: Value = serde_json::from_str(&handle_line(&mut tool, r#"{"op": "ask", "query": "if bob is big then bob is red"}"#)).unwrap();
    assert_eq!(not_a_fact["ok"], json!(false));
    let bad_claims: Value = serde_json::from_str(&handle_line(&mut tool, r#"{"op": "claim", "source": "story", "sentence": "x", "claims": "bob"}"#)).unwrap();
    assert_eq!(bad_claims["ok"], json!(false));
}

#[test]
fn a_plural_in_the_sentence_grounds_the_singular_word() {
    let mut tool = reading_tool();
    let answer = claim_lines(&mut tool, "story", "Yumpuses are red.", &["if something is a yumpus then it is red"]);
    assert_eq!(answer["lines"][0]["grounded"], json!(true));
    assert_eq!(answer["lines"][0]["claim"], json!({"rule": {"body": [{"predicate": "yumpus", "positive": true}], "head": {"predicate": "red", "positive": true}, "entity": null}}));
    claim_lines(&mut tool, "story", "Bob is a yumpus.", &["bob is a yumpus"]);
    assert_eq!(truth_of(&mut tool, "bob is red"), json!("True"));
    let wrong = claim_lines(&mut tool, "story", "Yumpuses are red.", &["if something is a wumpus then it is red"]);
    assert_eq!(wrong["lines"][0]["grounded"], json!(false));
}

#[test]
fn claim_lines_parse_as_in_claim_read() {
    use reason_lm::engine::claim_lines::parse_claim_line;
    use reason_lm::engine::claim_log::{Claim, NamedLiteral};
    let literal = |predicate: &str, positive: bool| NamedLiteral { predicate: predicate.to_string(), positive };
    let claim_of = |line: &str| parse_claim_line(line).unwrap().claim.unwrap();
    assert_eq!(claim_of("Tom is not a big cat"), Claim::Fact { entity: "tom".to_string(), literal: literal("big cat", false) });
    assert_eq!(claim_of("the bald eagle is big"), Claim::Fact { entity: "bald eagle".to_string(), literal: literal("big", true) });
    assert_eq!(claim_of("everything is big"), Claim::Rule { body: vec![], head: literal("big", true), entity: None });
    assert_eq!(claim_of("if Tom is big and it is not red then it is kind"),
        Claim::Rule { body: vec![literal("big", true), literal("red", false)], head: literal("kind", true), entity: Some("tom".to_string()) });
    assert_eq!(claim_of("if something is big then Anne is red"),
        Claim::Rule { body: vec![literal("big", true)], head: literal("red", true), entity: Some("anne".to_string()) });
    assert_eq!(parse_claim_line("none").unwrap().claim, None);
    assert_eq!(parse_claim_line("if tom is big then tom is not a thing").unwrap_err(), "a word is missing after `is`");
    assert!(parse_claim_line("tom").is_err());
    assert!(parse_claim_line("is big").is_err());
}
