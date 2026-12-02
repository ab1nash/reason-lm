// Compiled modules and value claims on the board, and the goal reports built on them.
use reason_lm::engine::claim_log::{Claim, ClaimLog, Entry, Priority};
use reason_lm::engine::goals::{deciding_inputs, goal_reports, guidance_text};
use reason_lm::engine::modules::{GoalValue, Module, ModuleVariable, VariableRole, VariableSort};
use reason_lm::engine::solver::Truth;
use std::collections::BTreeMap;

pub fn dosing_module() -> Module {
    let variable = |name: &str, sort, role, unit: &str, allowed: &[&str]| ModuleVariable {
        name: name.to_string(), sort, role, unit: unit.to_string(), allowed: allowed.iter().map(|value| value.to_string()).collect(), aliases: BTreeMap::new(), unit_spellings: Vec::new(),
        description: name.replace('_', " "),
    };
    Module {
        name: "dosing".to_string(),
        smtlib: "(declare-const activity_score Real) (declare-const body_surface_area Real) (declare-const planned_dose Real)
                 (declare-const avoid Bool) (declare-const starting_dose Real)
                 (assert (= avoid (<= activity_score 0.5)))
                 (assert (= starting_dose (ite avoid 0.0 (* planned_dose body_surface_area))))".to_string(),
        variables: vec![
            variable("activity_score", VariableSort::Real, VariableRole::Input, "", &["0", "0.5", "1", "1.5", "2"]),
            variable("body_surface_area", VariableSort::Real, VariableRole::Input, "m2", &[]),
            variable("planned_dose", VariableSort::Real, VariableRole::Input, "mg/m2", &[]),
            variable("avoid", VariableSort::Bool, VariableRole::Goal, "", &[]),
            variable("starting_dose", VariableSort::Real, VariableRole::Goal, "", &[]),
        ],
    }
}

fn value(variable: &str, value: &str, unit: &str) -> Entry {
    Entry { claim: Claim::Value { variable: variable.to_string(), value: value.to_string(), unit: unit.to_string() }, priority: Priority::Premise }
}

fn module_log(values: Vec<Entry>) -> ClaimLog {
    let mut log = ClaimLog::default();
    let knowledge = log.append("knowledge", &[], vec![Entry { claim: Claim::Module(dosing_module()), priority: Priority::Premise }]).unwrap();
    log.append("data", &[knowledge], values).unwrap();
    log
}

#[test]
fn full_data_decides_every_goal() {
    let mut log = module_log(vec![value("activity_score", "2", ""), value("body_surface_area", "1.8", "m2"), value("planned_dose", "1000", "mg/m2")]);
    let board = log.board(&log.every_event()).unwrap();
    assert_eq!(board.goals["avoid"], GoalValue::Truth(Truth::False));
    assert_eq!(board.goals["starting_dose"], GoalValue::Number("1800".to_string()));
}

#[test]
fn an_avoided_drug_needs_no_body_surface_area() {
    let mut log = module_log(vec![value("activity_score", "0", "")]);
    let board = log.board(&log.every_event()).unwrap();
    assert_eq!(board.goals["avoid"], GoalValue::Truth(Truth::True));
    assert_eq!(board.goals["starting_dose"], GoalValue::Number("0".to_string()));
}

#[test]
fn a_missing_input_leaves_the_dose_unknown() {
    let mut log = module_log(vec![value("activity_score", "1.5", ""), value("planned_dose", "1000", "mg/m2")]);
    let board = log.board(&log.every_event()).unwrap();
    assert_eq!(board.goals["avoid"], GoalValue::Truth(Truth::False));
    assert_eq!(board.goals["starting_dose"], GoalValue::Truth(Truth::Unknown));
}

#[test]
fn conflicting_values_are_both() {
    let mut log = module_log(vec![value("activity_score", "2", ""), value("activity_score", "0.5", "")]);
    assert_eq!(log.board(&log.every_event()).unwrap().goals["avoid"], GoalValue::Truth(Truth::Both));
}

#[test]
fn a_value_outside_the_allowed_set_contradicts() {
    let mut log = module_log(vec![value("activity_score", "0.75", "")]);
    assert_eq!(log.board(&log.every_event()).unwrap().goals["avoid"], GoalValue::Truth(Truth::Both));
}

#[test]
fn wrong_units_and_unknown_variables_are_rejected() {
    let mut log = module_log(vec![value("body_surface_area", "1.8", "ft2"), value("weight", "70", "kg"), value("activity_score", "two", "")]);
    let board = log.board(&log.every_event()).unwrap();
    assert_eq!(board.rejected.len(), 3);
    assert_eq!(board.goals["avoid"], GoalValue::Truth(Truth::Unknown));
}

fn module_entry() -> Entry {
    Entry { claim: Claim::Module(dosing_module()), priority: Priority::Premise }
}

#[test]
fn the_missing_area_is_what_decides_the_dose() {
    let entries = vec![module_entry(), value("activity_score", "1.5", ""), value("planned_dose", "1000", "mg/m2")];
    assert_eq!(deciding_inputs(&entries, "starting_dose"), vec![vec!["body_surface_area".to_string()]]);
    assert_eq!(deciding_inputs(&entries, "avoid"), vec![Vec::<String>::new()]);
}

#[test]
fn with_no_data_the_score_decides_avoidance_and_all_three_the_dose() {
    let entries = vec![module_entry()];
    assert_eq!(deciding_inputs(&entries, "avoid"), vec![vec!["activity_score".to_string()]]);
    let names = |list: &[&str]| list.iter().map(|name| name.to_string()).collect::<Vec<_>>();
    assert_eq!(deciding_inputs(&entries, "starting_dose"), vec![names(&["activity_score", "body_surface_area", "planned_dose"])]);
}

#[test]
fn reports_ask_for_what_is_missing_and_name_who_disagrees() {
    let mut log = ClaimLog::default();
    let knowledge = log.append("knowledge", &[], vec![module_entry()]).unwrap();
    let lab = log.append("lab report", &[knowledge], vec![value("activity_score", "2", ""), value("planned_dose", "1000", "mg/m2")]).unwrap();
    let first_state = log.every_event();
    let reports = goal_reports(&mut log, &first_state).unwrap();
    let variables: BTreeMap<String, ModuleVariable> = dosing_module().variables.into_iter().map(|variable| (variable.name.clone(), variable)).collect();
    let dose_report = reports.iter().find(|report| report.goal == "starting_dose").unwrap();
    assert_eq!(guidance_text(dose_report, &variables).unwrap(), "To settle starting dose, I need body surface area.");

    log.append("clinic note", &[lab], vec![value("activity_score", "0.5", "")]).unwrap();
    let second_state = log.every_event();
    let reports = goal_reports(&mut log, &second_state).unwrap();
    let avoid_report = reports.iter().find(|report| report.goal == "avoid").unwrap();
    assert_eq!(avoid_report.value, GoalValue::Truth(Truth::Both));
    let producers: Vec<&String> = avoid_report.conflict.iter().flat_map(|(_, names)| names).collect();
    assert!(producers.contains(&&"lab report".to_string()) && producers.contains(&&"clinic note".to_string()));
    assert!(guidance_text(avoid_report, &variables).unwrap().starts_with("The data disagree about avoid"));
}

fn allele_module() -> Module {
    let allele = |name: &str| ModuleVariable {
        name: name.to_string(), sort: VariableSort::Name, role: VariableRole::Input, unit: String::new(),
        allowed: vec!["*1".to_string(), "*2A".to_string(), "c.2846A>T".to_string()], aliases: BTreeMap::new(), unit_spellings: Vec::new(), description: name.replace('_', " "),
    };
    Module {
        name: "alleles".to_string(),
        smtlib: "(declare-const first_allele Real) (declare-const second_allele Real) (declare-const avoid Bool)
                 (define-fun activity ((allele Real)) Real (ite (= allele 0.0) 1.0 (ite (= allele 1.0) 0.0 0.5)))
                 (assert (= avoid (<= (+ (activity first_allele) (activity second_allele)) 0.5)))".to_string(),
        variables: vec![allele("first_allele"), allele("second_allele"),
                        ModuleVariable { name: "avoid".to_string(), sort: VariableSort::Bool, role: VariableRole::Goal, unit: String::new(), allowed: Vec::new(), aliases: BTreeMap::new(), unit_spellings: Vec::new(), description: String::new() }],
    }
}

#[test]
fn names_index_their_allowed_texts() {
    let mut log = ClaimLog::default();
    let knowledge = log.append("knowledge", &[], vec![Entry { claim: Claim::Module(allele_module()), priority: Priority::Premise }]).unwrap();
    log.append("lab", &[knowledge], vec![value("first_allele", "*2a", ""), value("second_allele", "c.2846A>T", "")]).unwrap();
    let board = log.board(&log.every_event()).unwrap();
    assert_eq!(board.goals["avoid"], GoalValue::Truth(Truth::True));

    let entries = vec![Entry { claim: Claim::Module(allele_module()), priority: Priority::Premise }, value("first_allele", "*1", "")];
    assert_eq!(deciding_inputs(&entries, "avoid"), vec![Vec::<String>::new()]);
    let entries = vec![Entry { claim: Claim::Module(allele_module()), priority: Priority::Premise }, value("first_allele", "*2A", "")];
    assert_eq!(deciding_inputs(&entries, "avoid"), vec![vec!["second_allele".to_string()]]);
    let mut log = module_log_of(allele_module(), vec![value("first_allele", "*7", "")]);
    assert_eq!(log.board(&log.every_event()).unwrap().rejected.len(), 1);
}

#[test]
fn the_cpic_module_gives_the_gold_dose() {
    let module_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../items/cpic/dpyd-module.json");
    let module: Module = serde_json::from_str(&std::fs::read_to_string(module_path).unwrap()).unwrap();
    let mut log = module_log_of(module.clone(), vec![value("first_allele", "*1", ""), value("second_allele", "HapB3", ""),
                                                     value("height_cm", "172", "cm"), value("weight_kg", "68.5", "kg"), value("planned_dose", "1000", "mg/m2")]);
    let board = log.board(&log.every_event()).unwrap();
    // items/test_cpic_module.py: the same facts on the same SMT-LIB2 in Python's z3
    assert_eq!(board.goals["reduce"], GoalValue::Truth(Truth::True));
    assert_eq!(board.goals["starting_dose"], GoalValue::Number("904.541013".to_string()));

    let entries = vec![Entry { claim: Claim::Module(module), priority: Priority::Premise }, value("first_allele", "*2A", ""),
                       value("height_cm", "172", "cm"), value("weight_kg", "68.5", "kg"), value("planned_dose", "1000", "mg/m2")];
    assert_eq!(deciding_inputs(&entries, "starting_dose"), vec![vec!["second_allele".to_string()]]);
}

#[test]
fn a_module_must_list_every_constant_it_declares() {
    let mut module = dosing_module();
    module.variables.retain(|variable| variable.name != "planned_dose");
    let mut log = ClaimLog::default();
    assert!(log.append("knowledge", &[], vec![Entry { claim: Claim::Module(module), priority: Priority::Premise }]).is_err());
}

fn module_log_of(module: Module, values: Vec<Entry>) -> ClaimLog {
    let mut log = ClaimLog::default();
    let knowledge = log.append("knowledge", &[], vec![Entry { claim: Claim::Module(module), priority: Priority::Premise }]).unwrap();
    log.append("data", &[knowledge], values).unwrap();
    log
}

#[test]
fn more_data_only_adds_knowledge() {
    let mut log = ClaimLog::default();
    let knowledge = log.append("knowledge", &[], vec![Entry { claim: Claim::Module(dosing_module()), priority: Priority::Premise }]).unwrap();
    let score = log.append("data", &[knowledge], vec![value("activity_score", "1", "")]).unwrap();
    log.append("data", &[score], vec![value("body_surface_area", "2", "m2"), value("planned_dose", "500", "mg/m2")]).unwrap();
    let boards: Vec<_> = [vec![0], vec![0, 1], vec![0, 1, 2]].iter()
        .map(|event_ids| log.board(&event_ids.iter().copied().collect()).unwrap()).collect();
    assert!(boards[0].knows_at_most(&boards[1]) && boards[1].knows_at_most(&boards[2]));
    assert_eq!(boards[2].goals["starting_dose"], GoalValue::Number("1000".to_string()));
}

#[test]
fn a_module_whose_smtlib_does_not_parse_is_rejected() {
    let append_smtlib = |smtlib: &str| {
        let mut module = dosing_module();
        module.smtlib = smtlib.to_string();
        ClaimLog::default().append("knowledge", &[], vec![Entry { claim: Claim::Module(module), priority: Priority::Premise }])
    };
    let declarations = "(declare-const activity_score Real) (declare-const body_surface_area Real) (declare-const planned_dose Real)
                        (declare-const avoid Bool) (declare-const starting_dose Real)";
    assert!(append_smtlib(&format!("{declarations} (assert (= avoid (<= activity_score 0.5))")).is_err());
    assert!(append_smtlib(&format!("{declarations} (assert (= avoid (<= activity_score 0.5))) (assert (= starting_dose (+ 1)")).is_err());
    assert!(append_smtlib(&format!("{declarations} (assert (= avoid (<= nowhere 0.5)))")).is_err());
    assert!(append_smtlib(&format!("{declarations} ; (assert (nothing here\n(assert (= avoid (<= activity_score 0.5)))")).is_ok());
    assert!(append_smtlib(declarations).is_ok());
}

fn value_at(variable: &str, value: &str, unit: &str, priority: Priority) -> Entry {
    Entry { claim: Claim::Value { variable: variable.to_string(), value: value.to_string(), unit: unit.to_string() }, priority }
}

#[test]
fn value_layers_resolve_from_premise_down() {
    let mut log = ClaimLog::default();
    let knowledge = log.append("knowledge", &[], vec![Entry { claim: Claim::Module(dosing_module()), priority: Priority::Premise }]).unwrap();
    let premise = value_at("activity_score", "0", "", Priority::Premise);
    let retrieved = value_at("activity_score", "2", "", Priority::Retrieved);
    let inferred = value_at("activity_score", "1", "", Priority::Inferred);
    let assumed_first = value_at("body_surface_area", "1.5", "m2", Priority::Assumed);
    let assumed_second = value_at("body_surface_area", "2", "m2", Priority::Assumed);
    let assumed_dose = value_at("planned_dose", "100", "mg/m2", Priority::Assumed);
    log.append("record", &[knowledge], vec![premise.clone()]).unwrap();
    log.append("retrieval", &[knowledge], vec![retrieved.clone()]).unwrap();
    log.append("thinking", &[knowledge], vec![inferred.clone()]).unwrap();
    log.append("model", &[knowledge], vec![assumed_first.clone(), assumed_second.clone(), assumed_dose.clone()]).unwrap();
    let board = log.board(&log.every_event()).unwrap();
    assert_eq!(board.goals["avoid"], GoalValue::Truth(Truth::True));
    let mut overridden = board.overridden.clone();
    overridden.sort();
    let mut expected = vec![retrieved, inferred, assumed_second];
    expected.sort();
    assert_eq!(overridden, expected, "the first assumed area stays, the second clashes with it");
    assert_eq!(board.goals["starting_dose"], GoalValue::Number("0".to_string()));

    let every_event = log.every_event();
    let reports = goal_reports(&mut log, &every_event).unwrap();
    assert!(reports.iter().all(|report| report.overridden.len() == 3));
    assert!(reports[0].overridden.iter().any(|(entry, producers)| entry.priority == Priority::Retrieved && producers == &["retrieval".to_string()]));
}

#[test]
fn an_overridden_value_leaves_its_input_given_by_the_higher_layer() {
    let entries = vec![Entry { claim: Claim::Module(dosing_module()), priority: Priority::Premise },
                       value_at("activity_score", "1.5", "", Priority::Premise), value_at("activity_score", "2", "", Priority::Assumed),
                       value_at("planned_dose", "1000", "mg/m2", Priority::Assumed)];
    assert_eq!(deciding_inputs(&entries, "starting_dose"), vec![vec!["body_surface_area".to_string()]]);
}

#[test]
fn the_top_layer_stays_whole_when_it_disagrees_with_itself() {
    let mut log = module_log(vec![value("activity_score", "2", ""), value("activity_score", "0.5", ""),
                                  value_at("activity_score", "1", "", Priority::Assumed)]);
    let board = log.board(&log.every_event()).unwrap();
    assert_eq!(board.goals["avoid"], GoalValue::Truth(Truth::Both));
    assert_eq!(board.overridden.len(), 1);
}

fn cpic_module() -> Module {
    let module_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../items/cpic/dpyd-module.json");
    serde_json::from_str(&std::fs::read_to_string(module_path).unwrap()).unwrap()
}

fn cpic_unit(input_name: &str) -> &'static str {
    match input_name {
        "height_cm" => "cm",
        "weight_kg" => "kg",
        "planned_dose" => "mg/m2",
        _ => "",
    }
}

#[test]
fn two_records_naming_one_allele_differently_do_not_clash() {
    let mut log = module_log_of(cpic_module(), vec![value("first_allele", "*2A", ""), value("first_allele", "c.1905+1G>A", ""),
                                                    value("first_allele", "c.1905+1g>a (*2a)", ""), value("second_allele", "*1", "")]);
    let board = log.board(&log.every_event()).unwrap();
    assert_eq!(board.goals["avoid"], GoalValue::Truth(Truth::False));
    assert_eq!(board.goals["reduce"], GoalValue::Truth(Truth::True));
    let mut log = module_log_of(cpic_module(), vec![value("first_allele", "*2A", ""), value("first_allele", "*1", ""), value("second_allele", "*1", "")]);
    let board = log.board(&log.every_event()).unwrap();
    assert_eq!(board.goals["avoid"], GoalValue::Truth(Truth::False));
    assert_eq!(board.goals["reduce"], GoalValue::Truth(Truth::Both));
}

#[test]
fn a_height_clash_leaves_avoid_decided_and_makes_the_dose_both() {
    let alleles = vec![value("first_allele", "*1", ""), value("second_allele", "*1", ""), value("weight_kg", "70", "kg"), value("planned_dose", "1000", "mg/m2")];
    let mut log = module_log_of(cpic_module(), [alleles.clone(), vec![value("height_cm", "170", "cm"), value("height_cm", "180", "cm")]].concat());
    let board = log.board(&log.every_event()).unwrap();
    assert_eq!(board.goals["avoid"], GoalValue::Truth(Truth::False));
    assert_eq!(board.goals["reduce"], GoalValue::Truth(Truth::False));
    assert_eq!(board.goals["starting_dose"], GoalValue::Truth(Truth::Both));
    let every_event = log.every_event();
    let reports = goal_reports(&mut log, &every_event).unwrap();
    let dose_report = reports.iter().find(|report| report.goal == "starting_dose").unwrap();
    assert_eq!(dose_report.conflict.len(), 2);
    assert!(dose_report.conflict.iter().all(|(entry, producers)| matches!(&entry.claim, Claim::Value { variable, .. } if variable == "height_cm")
        && producers == &["data".to_string()]));

    // an avoided drug has dose 0 whichever height is right: the readings agree and the dose stays
    let avoided = vec![value("first_allele", "*2A", ""), value("second_allele", "*13", ""), value("weight_kg", "70", "kg"),
                       value("planned_dose", "1000", "mg/m2"), value("height_cm", "170", "cm"), value("height_cm", "180", "cm")];
    let mut log = module_log_of(cpic_module(), avoided);
    let board = log.board(&log.every_event()).unwrap();
    assert_eq!(board.goals["starting_dose"], GoalValue::Number("0".to_string()));
    assert_eq!(board.goals["avoid"], GoalValue::Truth(Truth::True));
}

#[test]
fn a_contradiction_elsewhere_does_not_hide_what_is_missing() {
    let entries = vec![Entry { claim: Claim::Module(cpic_module()), priority: Priority::Premise }, value("first_allele", "*1", ""),
                       value("second_allele", "*1", ""), value("height_cm", "170", "cm"), value("height_cm", "180", "cm"),
                       value("planned_dose", "1000", "mg/m2")];
    let mut log = ClaimLog::default();
    log.append("data", &[], entries).unwrap();
    let every_event = log.every_event();
    let reports = goal_reports(&mut log, &every_event).unwrap();
    let dose_report = reports.iter().find(|report| report.goal == "starting_dose").unwrap();
    assert_eq!(dose_report.value, GoalValue::Truth(Truth::Unknown));
    assert_eq!(dose_report.deciding_inputs, vec![vec!["weight_kg".to_string()]]);
}

#[test]
fn rust_and_python_agree_on_the_realistic_cpic_gold() {
    let cases_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../items/cpic/realistic/cases.jsonl");
    let Ok(cases_text) = std::fs::read_to_string(cases_path) else { return };
    for case_line in cases_text.lines() {
        let case: serde_json::Value = serde_json::from_str(case_line).unwrap();
        let mut entries = Vec::new();
        for document in case["documents"].as_array().unwrap() {
            for (input_name, text) in document["facts"].as_object().unwrap() {
                entries.push(value(input_name, text.as_str().unwrap(), cpic_unit(input_name)));
            }
        }
        let mut log = module_log_of(cpic_module(), entries);
        let board = log.board(&log.every_event()).unwrap();
        for (goal, gold) in case["gold"].as_object().unwrap() {
            let expected = match gold.as_str().unwrap() {
                "True" => GoalValue::Truth(Truth::True),
                "False" => GoalValue::Truth(Truth::False),
                "Unknown" => GoalValue::Truth(Truth::Unknown),
                "Both" => GoalValue::Truth(Truth::Both),
                number => GoalValue::Number(number.to_string()),
            };
            assert_eq!(board.goals[goal], expected, "{} {goal}", case["id"]);
        }
    }
}
