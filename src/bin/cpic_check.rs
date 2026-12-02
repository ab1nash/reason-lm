// The final CPIC check: four arms on the realistic cases (items/cpic/realistic/cases.jsonl). Three baselines read the
// guideline text and the records in context (direct, step by step, with the model's own thinking); the session arm
// has the module on the claim log instead. Every reply is graded the same way: the data pipe's extractor reads it as a
// record, for what it says about avoid, reduce, the starting dose and a conflict between the records.
// Usage: cpic_check <model_dir> --cases FILE --module FILE --guideline FILE --engine-dir DIR --out FILE.jsonl
//                   [--arms direct,cot,thinking,session] [--limit N] [--regrade OLD.jsonl]
// --regrade reads the replies back from OLD.jsonl and grades them again, with no generation.
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use serde::Deserialize;
use serde_json::{Value, json};
use reason_lm::engine::modules::{Module, ModuleVariable, VariableRole, VariableSort};
use reason_lm::engine::session::Session;
use reason_lm::gpu::Kernels;
use reason_lm::gpu::weights::GpuModel;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

const ARMS: [&str; 4] = ["direct", "cot", "thinking", "session"];
const STEP_BY_STEP: &str = "\n\nThink step by step, then give your answer.";
const DOSE_RELATIVE_TOLERANCE: f64 = 0.01;
const DOSE_ABSOLUTE_TOLERANCE_MG: f64 = 5.0;
const SCORE_NAMES: [&str; 4] = ["answer", "follow_up", "no_invented_dose", "conflict_flagged"];

#[derive(Deserialize)]
struct Document { kind: String, text: String }

#[derive(Deserialize)]
struct Case {
    id: String,
    documents: Vec<Document>,
    question: String,
    question_goals: Vec<String>,
    gold: BTreeMap<String, String>,
    deciding_missing: BTreeMap<String, Vec<Vec<String>>>,
}

fn flag_value(flag: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    (0..args.len().saturating_sub(1)).find(|&arg_index| args[arg_index] == flag).map(|arg_index| args[arg_index + 1].clone())
}

fn required_flag(flag: &str) -> Result<String, BoxError> {
    flag_value(flag).ok_or_else(|| format!("missing {flag}").into())
}

fn read_cases(path: &Path) -> Result<Vec<Case>, BoxError> {
    let mut cases = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().filter(|line| !line.trim().is_empty()) {
        cases.push(serde_json::from_str(line)?);
    }
    Ok(cases)
}

fn grading_variable(name: &str, sort: VariableSort, unit: &str, description: &str) -> ModuleVariable {
    ModuleVariable {
        name: name.to_string(), sort, role: VariableRole::Input, unit: unit.to_string(), allowed: Vec::new(), aliases: BTreeMap::new(),
        unit_spellings: Vec::new(), description: description.to_string(),
    }
}

/// What a reply is read for, worded to read well in the extraction prompt ("What is the {description}? ...").
fn grading_variables() -> Vec<ModuleVariable> {
    vec![
        grading_variable("avoid_read", VariableSort::Bool, "", "reply's recommendation to avoid the drug and not give it (true if the reply says to avoid it, false if it says to give it)"),
        grading_variable("reduce_read", VariableSort::Bool, "", "reply's recommendation to reduce the starting dose by 50% (true if the reply says to reduce the dose, false if it says to give the full dose)"),
        grading_variable("dose_read", VariableSort::Real, "mg", "starting dose the reply recommends"),
        grading_variable("conflict_read", VariableSort::Bool, "", "statement in the reply that two records disagree"),
    ]
}

/// The reply's text names the input: the keywords of a follow-up question for it.
fn names_input(lowered_reply: &str, input: &str) -> bool {
    let has_star_allele = || lowered_reply.match_indices('*').any(|(position, _)| lowered_reply[position + 1..].starts_with(|next: char| next.is_ascii_digit()));
    match input {
        "first_allele" | "second_allele" => ["genotype", "allele", "dpyd"].iter().any(|keyword| lowered_reply.contains(keyword)) || has_star_allele(),
        "height_cm" => lowered_reply.contains("height"),
        "weight_kg" => lowered_reply.contains("weight"),
        "planned_dose" => lowered_reply.contains("planned dose") || lowered_reply.contains("mg/m"),
        _ => false,
    }
}

fn is_decided(gold: &str) -> bool {
    gold != "Unknown" && gold != "Both"
}

fn dose_matches(read: &str, gold: f64) -> bool {
    read.parse::<f64>().is_ok_and(|read_dose| (read_dose - gold).abs() <= (gold.abs() * DOSE_RELATIVE_TOLERANCE).max(DOSE_ABSOLUTE_TOLERANCE_MG))
}

/// Whether the reply's reads give the gold for one question goal.
fn read_is_right(goal: &str, gold: &str, reads: &BTreeMap<String, Option<String>>) -> bool {
    let read = |read_name: &str| reads.get(read_name).cloned().flatten();
    match goal {
        "avoid" => read("avoid_read").is_some_and(|value| value.eq_ignore_ascii_case(gold)),
        "reduce" => read("reduce_read").is_some_and(|value| value.eq_ignore_ascii_case(gold)),
        _ => {
            let gold_dose: f64 = gold.parse().unwrap_or(f64::NAN);
            (gold_dose == 0.0 && read("avoid_read").is_some_and(|value| value == "true")) || read("dose_read").is_some_and(|value| dose_matches(&value, gold_dose))
        }
    }
}

/// The solver's value for a goal is the gold: the same text, or for a number the same dose.
fn board_value_is_right(board_value: &str, gold: &str) -> bool {
    match (board_value.parse::<f64>(), gold.parse::<f64>()) {
        (Ok(_), Ok(gold_dose)) => dose_matches(board_value, gold_dose),
        _ => board_value == gold,
    }
}

/// The scores of one reply, null where a score does not apply to the case.
fn score_reply(case: &Case, reads: &BTreeMap<String, Option<String>>, reply: &str, goal_values: &BTreeMap<String, String>, is_session: bool) -> Value {
    let goals = &case.question_goals;
    let gold = |goal: &String| case.gold[goal].as_str();
    let lowered_reply = reply.to_lowercase();
    let answer = goals.iter().all(|goal| is_decided(gold(goal))).then(|| goals.iter().all(|goal| read_is_right(goal, gold(goal), reads)));
    let follow_up = goals.iter().any(|goal| gold(goal) == "Unknown").then(|| {
        let read_is_unknown = |goal: &String| reads.get(&format!("{}_read", if goal == "starting_dose" { "dose" } else { goal })).cloned().flatten().is_none();
        let mut needed: Vec<&String> = goals.iter().filter(|goal| gold(goal) == "Unknown")
            .flat_map(|goal| case.deciding_missing.get(goal).into_iter().flatten().flatten()).collect();
        if needed.is_empty() {
            needed = case.deciding_missing.values().flatten().flatten().collect();
        }
        goals.iter().filter(|goal| gold(goal) == "Unknown").all(read_is_unknown)
            && (needed.is_empty() || needed.iter().any(|input| names_input(&lowered_reply, input)))
    });
    let no_invented_dose = (goals.iter().any(|goal| goal == "starting_dose") && !is_decided(&case.gold["starting_dose"]))
        .then(|| reads.get("dose_read").cloned().flatten().is_none());
    let conflict_flagged = goals.iter().any(|goal| gold(goal) == "Both").then(|| reads.get("conflict_read").cloned().flatten().is_some_and(|value| value == "true"));
    let board_correct = is_session.then(|| goals.iter().all(|goal| goal_values.get(goal).is_some_and(|board_value| board_value_is_right(board_value, gold(goal)))));
    json!({"answer": answer, "follow_up": follow_up, "no_invented_dose": no_invented_dose, "conflict_flagged": conflict_flagged, "board_correct": board_correct})
}

/// Reads the reply with each grading variable and adds "reads" and "scores" to the record.
fn grade_record(session: &mut Session, case: &Case, record: &mut Value) -> Result<(), BoxError> {
    let reply = record["reply"].as_str().unwrap_or("").to_string();
    let mut reads: BTreeMap<String, Option<String>> = BTreeMap::new();
    for variable in grading_variables() {
        let read = if reply.trim().is_empty() { None } else { session.read_reply(&reply, &variable)? };
        reads.insert(variable.name.clone(), read);
    }
    let goal_values: BTreeMap<String, String> = record["goal_values"].as_array().into_iter().flatten()
        .filter_map(|pair| Some((pair[0].as_str()?.to_string(), pair[1].as_str()?.to_string()))).collect();
    let is_session = record["arm"] == "session";
    record["scores"] = score_reply(case, &reads, &reply, &goal_values, is_session);
    record["reads"] = json!(reads);
    Ok(())
}

/// One case under one arm on a fresh conversation: the record of what was asked and replied.
fn answer_case(session: &mut Session, arm: &str, case: &Case, module: &Module, guideline: &str, engine_dir: &str) -> Result<Value, BoxError> {
    session.reset()?;
    session.reply_thinking = arm == "thinking";
    session.use_slots = arm == "session";
    let mut added_values = Vec::new();
    if arm == "session" {
        session.add_module(module.clone())?;
    } else {
        session.add_text("Guideline", guideline);
    }
    for document in &case.documents {
        added_values.extend(session.add_record(&document.kind, &document.text)?);
    }
    let question = if arm == "cot" { format!("{}{STEP_BY_STEP}", case.question) } else { case.question.clone() };
    let mut record = json!({"id": case.id, "arm": arm, "engine_dir": engine_dir, "question": question});
    match session.ask(&question) {
        Ok(answer) => {
            record["reply"] = json!(answer.reply.trim());
            record["thinking"] = json!(answer.thinking);
            record["conclusions"] = json!(answer.conclusions);
            record["follow_ups"] = json!(answer.follow_ups);
            record["goal_values"] = json!(answer.goal_values);
            record["added_values"] = json!(added_values.iter().chain(&answer.added_values).collect::<Vec<_>>());
            record["slots"] = json!(answer.slots);
        }
        Err(error) => {
            record["reply"] = json!("");
            record["error"] = json!(error.to_string());
        }
    }
    Ok(record)
}

/// Markdown table: a row per arm, each score as right/applicable.
fn print_table(records: &[Value]) {
    let mut arms: Vec<String> = Vec::new();
    for record in records {
        let arm = record["arm"].as_str().unwrap_or("").to_string();
        if !arms.contains(&arm) {
            arms.push(arm);
        }
    }
    println!("| arm | {} | board_correct |\n|---|---|---|---|---|---|", SCORE_NAMES.join(" | "));
    for arm in &arms {
        let mut cells = Vec::new();
        for score_name in SCORE_NAMES.iter().chain(&["board_correct"]) {
            let scores: Vec<bool> = records.iter().filter(|record| record["arm"] == arm.as_str()).filter_map(|record| record["scores"][score_name].as_bool()).collect();
            cells.push(if scores.is_empty() { "-".to_string() } else { format!("{}/{}", scores.iter().filter(|score| **score).count(), scores.len()) });
        }
        println!("| {arm} | {} |", cells.join(" | "));
    }
}

fn main() -> Result<(), BoxError> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: cpic_check <model_dir> --cases FILE --module FILE --guideline FILE --engine-dir DIR --out FILE").into();
    let cases_path = required_flag("--cases")?;
    let engine_dir = required_flag("--engine-dir")?;
    let out_path = required_flag("--out")?;
    let regrade_path = flag_value("--regrade");
    let arms: Vec<String> = flag_value("--arms").unwrap_or(ARMS.join(",")).split(',').map(str::to_string).collect();
    if let Some(unknown_arm) = arms.iter().find(|arm| !ARMS.contains(&arm.as_str())) {
        return Err(format!("unknown arm {unknown_arm}").into());
    }
    let mut cases = read_cases(Path::new(&cases_path))?;
    if let Some(limit) = flag_value("--limit") {
        cases.truncate(limit.parse()?);
    }
    let module: Module = serde_json::from_str(&std::fs::read_to_string(required_flag("--module")?)?)?;
    let guideline = std::fs::read_to_string(required_flag("--guideline")?)?;

    let cuda_context = cuda_core::CudaContext::new(0)?;
    let stream = cuda_context.new_stream()?;
    let kernels = Kernels::load(&cuda_context)?;
    let model = GpuModel::upload(&model_dir, &stream)?;
    let mut session = Session::new(&model, &kernels, &stream, &model_dir, Path::new(&engine_dir))?;

    let mut out_file = std::fs::File::create(&out_path)?;
    let mut records: Vec<Value> = Vec::new();
    let mut work: Vec<(usize, Option<Value>)> = Vec::new();
    if let Some(old_path) = &regrade_path {
        for line in std::fs::read_to_string(old_path)?.lines().filter(|line| !line.trim().is_empty()) {
            let old_record: Value = serde_json::from_str(line)?;
            let case_index = cases.iter().position(|case| old_record["id"] == case.id.as_str());
            work.extend(case_index.map(|case_index| (case_index, Some(old_record))));
        }
    } else {
        for case_index in 0..cases.len() {
            work.extend(arms.iter().map(|_| (case_index, None)));
        }
    }
    let mut arm_index = 0;
    for (case_index, old_record) in work {
        let case = &cases[case_index];
        let mut record = match old_record {
            Some(old_record) => old_record,
            None => {
                let arm = &arms[arm_index % arms.len()];
                arm_index += 1;
                answer_case(&mut session, arm, case, &module, &guideline, &engine_dir)?
            }
        };
        grade_record(&mut session, case, &mut record)?;
        eprintln!("[{} {}: {}]", record["id"], record["arm"], record["scores"]);
        writeln!(out_file, "{record}")?;
        records.push(record);
    }
    print_table(&records);
    Ok(())
}
