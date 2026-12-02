//! The board as a tool (design/HLD.md §8, build steps 1 and 2): `set`, `ask`, `why`, `retract` and `claim` over the claim
//! log, as JSON values. A call only names variables, values and sources, or writes claim lines whose words must be in
//! the sentence read; it cannot carry a word the source lacks. Priority comes from grounding in
//! the named source (the data pipe's copy-only candidates), never from the caller: a record gives a Premise, retrieved
//! text Retrieved, the model's thinking Inferred, and anything ungrounded Assumed. Text answers only, no model.
use crate::engine::claim_lines::parse_claim_line;
use crate::engine::claim_log::{Claim, ClaimLog, Entry, Event, NamedLiteral, Priority, module_premises, solve_entries, undefeated};
use crate::engine::extract::candidates;
use crate::engine::goals::{GoalReport, goal_reports, guidance_text};
use crate::engine::modules::{GoalValue, Module, ModuleVariable, VariableRole, VariableSort, canonical_name, value_literal};
use crate::engine::solver::Truth;
use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

/// The producer of values the caller wrote as "me", or found in no known source.
pub const MODEL_PRODUCER: &str = "model";
/// The producer of modules added through the tool.
pub const KNOWLEDGE_PRODUCER: &str = "knowledge";
pub const ME_SOURCE: &str = "me";
/// The `claim` source for what the model read in its own thinking, with no source text to look up.
pub const THOUGHT_SOURCE: &str = "thought";
/// The prefix of a `claim` source naming retrieved text that was not added as a source.
pub const RETRIEVED_PREFIX: &str = "retrieved";

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SourceKind { Record, Retrieved, Thought }

#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct Source { pub text: String, pub kind: SourceKind }

/// The file `save` writes: the claim log's events and what the tool tracks beside them.
#[derive(Serialize, Deserialize)]
struct SavedBoard {
    events: Vec<Event>,
    sources: BTreeMap<String, Source>,
    #[serde(default)]
    set_events: BTreeSet<usize>,
    #[serde(default)]
    retracted_events: BTreeSet<usize>,
}

#[derive(Default)]
pub struct BoardTool {
    log: ClaimLog,
    sources: BTreeMap<String, Source>,
    /// events made through `set` or `claim`, the only ones `retract` takes back
    set_events: BTreeSet<usize>,
    retracted_events: BTreeSet<usize>,
}

fn bad_request(message: String) -> Error {
    Error::Request(message)
}

fn text_argument(request: &Value, argument: &str) -> Result<String> {
    match request.get(argument) {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Number(number)) => Ok(number.to_string()),
        Some(Value::Bool(flag)) => Ok(flag.to_string()),
        _ => Err(bad_request(format!("missing argument `{argument}`"))),
    }
}

fn same_number(first: &str, second: &str) -> bool {
    matches!((first.parse::<f64>(), second.parse::<f64>()), (Ok(first_value), Ok(second_value)) if first_value == second_value)
}

fn same_value(variable: &ModuleVariable, first: &str, second: &str) -> bool {
    match variable.sort {
        VariableSort::Real => same_number(first, second),
        VariableSort::Bool | VariableSort::Name => first.eq_ignore_ascii_case(second),
    }
}

fn priority_name(priority: Priority) -> Value {
    serde_json::to_value(priority).unwrap_or(Value::Null)
}

fn goal_value_json(value: &GoalValue) -> Option<Value> {
    match value {
        GoalValue::Truth(Truth::True) => Some(json!(true)),
        GoalValue::Truth(Truth::False) => Some(json!(false)),
        GoalValue::Number(number) => Some(json!(number)),
        GoalValue::Truth(Truth::Unknown) | GoalValue::Truth(Truth::Both) => None,
    }
}

impl BoardTool {
    pub fn new() -> Self {
        BoardTool::default()
    }

    pub fn sources(&self) -> &BTreeMap<String, Source> {
        &self.sources
    }

    pub fn log(&self) -> &ClaimLog {
        &self.log
    }

    /// Every append goes after every event the tool has seen.
    fn after_every_event(&self) -> Vec<usize> {
        (0..self.log.events().len()).collect()
    }

    fn declared_variables(&self) -> BTreeMap<String, ModuleVariable> {
        let entries: Vec<Entry> = self.log.entries(&self.log.every_event()).into_iter().collect();
        module_premises(&entries).0
    }

    /// One request object: {"op": ..., arguments}. Unknown ops and bad arguments are errors, never panics.
    pub fn call(&mut self, request: &Value) -> Result<Value> {
        let operation = text_argument(request, "op")?;
        match operation.as_str() {
            "add_module" => {
                let module: Module = serde_json::from_value(request.get("module").cloned().unwrap_or(Value::Null))?;
                self.add_module(module)
            }
            "add_source" => {
                let kind: SourceKind = serde_json::from_value(request.get("kind").cloned().unwrap_or(Value::Null))
                    .map_err(|_| bad_request("`kind` must be \"record\", \"retrieved\" or \"thought\"".to_string()))?;
                self.add_source(&text_argument(request, "name")?, &text_argument(request, "text")?, kind)
            }
            "set" => self.set(&text_argument(request, "variable")?, &text_argument(request, "value")?, &text_argument(request, "source")?),
            "ask" if request.get("query").is_some() => self.ask_atom(&text_argument(request, "query")?),
            "ask" => self.ask(&text_argument(request, "goal")?),
            "claim" => {
                let claim_lines: Vec<String> = request.get("claims").and_then(Value::as_array)
                    .and_then(|lines| lines.iter().map(|line| line.as_str().map(str::to_string)).collect())
                    .ok_or_else(|| bad_request("`claims` must be a list of claim lines".to_string()))?;
                self.claim(&text_argument(request, "source")?, &text_argument(request, "sentence")?, &claim_lines)
            }
            "why" => self.why(&text_argument(request, "goal")?),
            "retract" => {
                let event = request.get("event").and_then(Value::as_u64)
                    .ok_or_else(|| bad_request("`event` must be an event id".to_string()))?;
                self.retract(event as usize)
            }
            "schema" => Ok(self.schema()),
            "save" => {
                self.save_to_file(Path::new(&text_argument(request, "path")?))?;
                Ok(json!({}))
            }
            "load" => {
                *self = BoardTool::open_from_file(Path::new(&text_argument(request, "path")?))?;
                Ok(json!({"events": self.log.events().len(), "sources": self.sources.len()}))
            }
            other => Err(bad_request(format!("unknown op `{other}`"))),
        }
    }

    pub fn add_module(&mut self, module: Module) -> Result<Value> {
        let variables: Vec<String> = module.variables.iter().map(|variable| variable.name.clone()).collect();
        let after = self.after_every_event();
        let event = self.log.append(KNOWLEDGE_PRODUCER, &after, vec![Entry { claim: Claim::Module(module), priority: Priority::Premise }])?;
        Ok(json!({"event": event, "variables": variables}))
    }

    pub fn add_source(&mut self, source_name: &str, text: &str, kind: SourceKind) -> Result<Value> {
        if source_name.is_empty() || source_name == ME_SOURCE {
            return Err(bad_request(format!("a source cannot be named `{source_name}`")));
        }
        self.sources.insert(source_name.to_string(), Source { text: text.to_string(), kind });
        Ok(json!({"name": source_name}))
    }

    /// Writes `value_text` of `variable_name` from `source_name`. The priority is the source's kind if its text
    /// writes the value, else Assumed; an Assumed value is the model's, never credited to the source it named.
    pub fn set(&mut self, variable_name: &str, value_text: &str, source_name: &str) -> Result<Value> {
        let variables = self.declared_variables();
        let variable = variables.get(variable_name)
            .ok_or_else(|| bad_request(format!("unknown variable `{variable_name}`")))?;
        if variable.role != VariableRole::Input {
            return Err(bad_request(format!("`{variable_name}` is not an input")));
        }
        let value_text = value_text.trim();
        let stored_value = match variable.sort {
            VariableSort::Name => canonical_name(variable, value_text),
            VariableSort::Bool => Some(value_text.to_lowercase()).filter(|text| value_literal(variable, text).is_some()),
            VariableSort::Real => Some(value_text.to_string()).filter(|text| value_literal(variable, text).is_some()),
        }.filter(|text| variable.sort != VariableSort::Real || variable.allowed.is_empty()
            || variable.allowed.iter().any(|allowed| same_number(allowed, text)))
            .ok_or_else(|| bad_request(format!("`{value_text}` is not a value `{variable_name}` can take")))?;

        let source = self.sources.get(source_name).filter(|_| source_name != ME_SOURCE);
        let (priority, unground_reason) = match source {
            None if source_name == ME_SOURCE => (Priority::Assumed, Some("no source given")),
            None => (Priority::Assumed, Some("no such source")),
            Some(_) if variable.sort == VariableSort::Bool => (Priority::Assumed, Some("a boolean needs the data pipe to confirm it")),
            Some(source) if !candidates(&source.text, variable).iter().any(|candidate| same_value(variable, candidate, &stored_value)) =>
                (Priority::Assumed, Some("value not written in the source")),
            Some(source) => (match source.kind {
                SourceKind::Record => Priority::Premise,
                SourceKind::Retrieved => Priority::Retrieved,
                SourceKind::Thought => Priority::Inferred,
            }, None),
        };
        let producer = if unground_reason.is_none() { source_name } else { MODEL_PRODUCER };
        let entry = Entry {
            claim: Claim::Value { variable: variable_name.to_string(), value: stored_value, unit: variable.unit.clone() },
            priority,
        };
        let after = self.after_every_event();
        let event = self.log.append(producer, &after, vec![entry])?;
        self.set_events.insert(event);
        let mut answer = json!({"event": event, "grounded": unground_reason.is_none(), "priority": priority_name(priority)});
        if let Some(reason) = unground_reason {
            answer["reason"] = json!(reason);
        }
        Ok(answer)
    }

    fn reports(&mut self) -> Result<(Vec<GoalReport>, BTreeMap<String, ModuleVariable>)> {
        let variables = self.declared_variables();
        let ideal = self.log.every_event();
        Ok((goal_reports(&mut self.log, &ideal)?, variables))
    }

    fn goal_state(report: &GoalReport, variables: &BTreeMap<String, ModuleVariable>) -> Value {
        let mut state = json!({"goal": report.goal});
        match &report.value {
            GoalValue::Truth(Truth::Unknown) => {
                state["status"] = json!("unknown");
                state["deciding_inputs"] = json!(report.deciding_inputs);
                state["question"] = json!(guidance_text(report, variables));
            }
            GoalValue::Truth(Truth::Both) => {
                state["status"] = json!("conflict");
                state["entries"] = Value::Array(report.conflict.iter().map(|(entry, entry_producers)| {
                    let mut described = entry_json(entry, entry_producers);
                    if described.is_null() {
                        described = json!({"claim": "module"});
                    }
                    described
                }).collect());
            }
            decided => state["value"] = goal_value_json(decided).unwrap_or(Value::Null),
        }
        if !report.overridden.is_empty() {
            state["overridden"] = Value::Array(report.overridden.iter().map(|(entry, entry_producers)| entry_json(entry, entry_producers)).collect());
        }
        state
    }

    fn goal_states(&mut self) -> Result<Vec<Value>> {
        let (reports, variables) = self.reports()?;
        Ok(reports.iter().map(|report| BoardTool::goal_state(report, &variables)).collect())
    }

    pub fn ask(&mut self, goal_name: &str) -> Result<Value> {
        self.require_goal(goal_name)?;
        let goal_states = self.goal_states()?;
        goal_states.into_iter().find(|state| state["goal"] == goal_name)
            .ok_or_else(|| bad_request(format!("unknown goal `{goal_name}`")))
    }

    fn require_goal(&self, goal_name: &str) -> Result<()> {
        match self.declared_variables().get(goal_name) {
            Some(variable) if variable.role == VariableRole::Goal => Ok(()),
            _ => Err(bad_request(format!("unknown goal `{goal_name}`"))),
        }
    }

    /// The value entries whose removal changes the goal's value.
    pub fn why(&mut self, goal_name: &str) -> Result<Value> {
        self.require_goal(goal_name)?;
        let ideal = self.log.every_event();
        let current = undefeated(&self.log.entries(&ideal));
        let producers = self.log.producers(&ideal);
        let goal_in = |entries: &BTreeSet<Entry>| solve_entries(entries).goals.get(goal_name).cloned();
        let full_value = goal_in(&current);
        let mut support = Vec::new();
        for entry in &current {
            if !matches!(entry.claim, Claim::Value { .. }) {
                continue;
            }
            let mut without = current.clone();
            without.remove(entry);
            if goal_in(&without) != full_value {
                support.push(entry_json(entry, producers.get(entry).map_or(&[][..], Vec::as_slice)));
            }
        }
        let overridden: Vec<Value> = solve_entries(&current).overridden.iter()
            .map(|entry| entry_json(entry, producers.get(entry).map_or(&[][..], Vec::as_slice))).collect();
        let value = full_value.as_ref().and_then(goal_value_json);
        let status = match &full_value {
            Some(GoalValue::Truth(Truth::Unknown)) | None => "unknown",
            Some(GoalValue::Truth(Truth::Both)) => "conflict",
            _ => "decided",
        };
        let mut answer = json!({"goal": goal_name, "status": status, "value": value, "rests_on": support});
        if !overridden.is_empty() {
            answer["overridden"] = json!(overridden);
        }
        Ok(answer)
    }

    /// Takes back every claim of an event made through `set` or `claim`, as the same producer at the same priority.
    pub fn retract(&mut self, event_id: usize) -> Result<Value> {
        if !self.set_events.contains(&event_id) {
            return Err(bad_request(format!("event {event_id} was not made through `set` or `claim`")));
        }
        if self.retracted_events.contains(&event_id) {
            return Err(bad_request(format!("event {event_id} is already retracted")));
        }
        let original = &self.log.events()[event_id];
        let producer = original.producer.clone();
        let retractions: Vec<Entry> = original.entries.iter()
            .map(|entry| Entry { claim: Claim::Retract { claim: Box::new(entry.claim.clone()) }, priority: entry.priority }).collect();
        let after = self.after_every_event();
        let event = self.log.append(&producer, &after, retractions)?;
        self.retracted_events.insert(event_id);
        Ok(json!({"event": event, "goals": self.goal_states()?}))
    }

    /// The priority a source gives the claims of `sentence_text`, and why it gives none (Assumed) when it cannot stand
    /// behind the sentence: a named source must contain it, "thought" and "retrieved..." have no text to look up.
    fn claim_source_priority(&self, source_name: &str, sentence_text: &str) -> (Priority, Option<&'static str>) {
        if source_name == ME_SOURCE {
            return (Priority::Assumed, Some("no source given"));
        }
        if let Some(source) = self.sources.get(source_name) {
            let squashed = |text: &str| text.split_whitespace().collect::<Vec<&str>>().join(" ").to_lowercase();
            if !squashed(&source.text).contains(&squashed(sentence_text)) {
                return (Priority::Assumed, Some("sentence not in the source"));
            }
            return (match source.kind {
                SourceKind::Record => Priority::Premise,
                SourceKind::Retrieved => Priority::Retrieved,
                SourceKind::Thought => Priority::Inferred,
            }, None);
        }
        if source_name == THOUGHT_SOURCE {
            (Priority::Inferred, None)
        } else if source_name.starts_with(RETRIEVED_PREFIX) {
            (Priority::Retrieved, None)
        } else {
            (Priority::Assumed, Some("no such source"))
        }
    }

    /// Claim lines read from `sentence_text`, one event per claim so each can be retracted. Lines joined by `;` are
    /// separate claims. A line is grounded when its source stands behind the sentence and every name and word of the
    /// line is written in it (a plural "yumpuses" grounds "yumpus"); else it is Assumed, the model's own. A line that
    /// does not parse is an error in its own answer, and the others still go in.
    pub fn claim(&mut self, source_name: &str, sentence_text: &str, claim_lines: &[String]) -> Result<Value> {
        let (source_priority, source_problem) = self.claim_source_priority(source_name, sentence_text);
        let sentence_words: BTreeSet<String> = sentence_text.split_whitespace().map(|word| trim_word(word).to_lowercase()).collect();
        let written = |word: &str| [word.to_string(), format!("{word}s"), format!("{word}es")].iter().any(|form| sentence_words.contains(form));
        let mut line_answers = Vec::new();
        for claim_line in claim_lines.iter().flat_map(|line| line.split(';')) {
            let parsed = match parse_claim_line(claim_line) {
                Ok(parsed) => parsed,
                Err(message) => {
                    line_answers.push(json!({"line": claim_line.trim(), "error": message}));
                    continue;
                }
            };
            let Some(claim) = parsed.claim else {
                line_answers.push(json!({"line": claim_line.trim(), "none": true}));
                continue;
            };
            let missing_words: Vec<String> = parsed.words.iter().map(|word| trim_word(word).to_string()).filter(|word| !written(word)).collect();
            let (priority, unground_reason) = match (source_problem, missing_words.is_empty()) {
                (Some(problem), _) => (Priority::Assumed, Some(problem.to_string())),
                (None, false) => (Priority::Assumed, Some(format!("not in the sentence: {}", missing_words.join(", ")))),
                (None, true) => (source_priority, None),
            };
            let producer = if unground_reason.is_none() { source_name } else { MODEL_PRODUCER };
            let after = self.after_every_event();
            let event = self.log.append(producer, &after, vec![Entry { claim: claim.clone(), priority }])?;
            self.set_events.insert(event);
            let mut line_answer = json!({
                "line": claim_line.trim(), "claim": serde_json::to_value(&claim)?, "event": event,
                "grounded": unground_reason.is_none(), "priority": priority_name(priority),
            });
            if let Some(reason) = unground_reason {
                line_answer["reason"] = json!(reason);
            }
            line_answers.push(line_answer);
        }
        Ok(json!({"lines": line_answers}))
    }

    /// The truth of one claim line as a question ("bob is red") on the defeasible board: True, False, Unknown or Both,
    /// the claims it rests on (those whose removal changes it) and the lower-priority claims a higher layer set aside.
    pub fn ask_atom(&mut self, query_text: &str) -> Result<Value> {
        let (entity, literal) = match parse_claim_line(query_text).map_err(bad_request)?.claim {
            Some(Claim::Fact { entity, literal }) => (entity, literal),
            _ => return Err(bad_request("the query is one fact line, `<name> is [not] <word>`".to_string())),
        };
        let ideal = self.log.every_event();
        let current = undefeated(&self.log.entries(&ideal));
        let producers = self.log.producers(&ideal);
        let (kept, overridden) = layered_claims(&current);
        let truth = atom_truth(&kept, &entity, &literal);
        let mut rests_on = Vec::new();
        if truth != Truth::Unknown {
            for entry in kept.iter().filter(|entry| is_atom_claim(entry)) {
                let mut without = kept.clone();
                without.remove(entry);
                if atom_truth(&without, &entity, &literal) != truth {
                    rests_on.push(claim_entry_json(entry, producers.get(entry).map_or(&[][..], Vec::as_slice)));
                }
            }
        }
        let mut answer = json!({"query": query_text.trim(), "truth": truth_name(truth), "rests_on": rests_on});
        if !overridden.is_empty() {
            answer["overridden"] = Value::Array(overridden.iter()
                .map(|entry| claim_entry_json(entry, producers.get(entry).map_or(&[][..], Vec::as_slice))).collect());
        }
        Ok(answer)
    }

    /// OpenAI-style function specs for set, ask, why, retract and claim, named from the modules on the board.
    pub fn schema(&self) -> Value {
        let variables = self.declared_variables();
        let described = |role: VariableRole| -> (Vec<String>, String) {
            let names: Vec<String> = variables.values().filter(|variable| variable.role == role).map(|variable| variable.name.clone()).collect();
            let lines: Vec<String> = variables.values().filter(|variable| variable.role == role).map(|variable| {
                let description = if variable.description.is_empty() { variable.name.replace('_', " ") } else { variable.description.clone() };
                let unit = if variable.unit.is_empty() { String::new() } else { format!(" ({})", variable.unit) };
                format!("{}: {description}{unit}", variable.name)
            }).collect();
            (names, lines.join("; "))
        };
        let (input_names, input_lines) = described(VariableRole::Input);
        let (goal_names, goal_lines) = described(VariableRole::Goal);
        let mut source_names: Vec<String> = self.sources.keys().cloned().collect();
        source_names.push(ME_SOURCE.to_string());
        let named_property = |names: Vec<String>, description: String| {
            let mut property = json!({"type": "string", "description": description});
            if !names.is_empty() {
                property["enum"] = json!(names);
            }
            property
        };
        let function = |function_name: &str, description: &str, properties: Value, required: &[&str]| json!({
            "type": "function",
            "function": {
                "name": function_name,
                "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required},
            },
        });
        json!([
            function("set", "Give the value of an input, copied from a source: a record name, or \"me\" for your own belief. \
                      Values found in a record outrank your own.",
                json!({
                    "variable": named_property(input_names, format!("The input. {input_lines}")),
                    "value": {"type": "string", "description": "A number, name, true or false, as written in the source."},
                    "source": named_property(source_names.clone(), "The record the value is written in, or \"me\".".to_string()),
                }), &["variable", "value", "source"]),
            function("ask", "The value of a goal, or what is missing to decide it, or what clashes. Or, with `query`, whether one \
                      claim line is True, False, Unknown or Both on the claims read so far.",
                json!({
                    "goal": named_property(goal_names.clone(), format!("The goal. {goal_lines}")),
                    "query": {"type": "string", "description": "A claim line as a question, like \"bob is red\". Instead of a goal."},
                }), &[]),
            function("why", "The values a goal's value rests on, with where each came from.",
                json!({"goal": named_property(goal_names, format!("The goal. {goal_lines}"))}), &["goal"]),
            function("retract", "Take back a value you set, by the event id `set` returned.",
                json!({"event": {"type": "integer", "description": "The event id returned by set or claim."}}), &["event"]),
            function("claim", "Say what a sentence claims, as claim lines in controlled English: `<name> is [not] <word>`, \
                      `if <name or something> is [not] <word> and it is [not] <word> then it is [not] <word>`, or `none`. \
                      Every name and word must be copied from the sentence, plurals written singular.",
                json!({
                    "source": named_property(source_names.clone(), "The record the sentence is in, \"thought\" for your own thinking, or \"me\".".to_string()),
                    "sentence": {"type": "string", "description": "The sentence read, as written."},
                    "claims": {"type": "array", "items": {"type": "string"}, "description": "One claim line per claim of the sentence."},
                }), &["source", "sentence", "claims"]),
        ])
    }

    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        let saved = SavedBoard {
            events: self.log.events().to_vec(),
            sources: self.sources.clone(),
            set_events: self.set_events.clone(),
            retracted_events: self.retracted_events.clone(),
        };
        std::fs::write(path, serde_json::to_string(&saved)?)?;
        Ok(())
    }

    pub fn open_from_file(path: &Path) -> Result<Self> {
        let saved: SavedBoard = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let mut tool = BoardTool::new();
        for event in saved.events {
            tool.log.append(&event.producer, &event.after, event.entries)?;
        }
        tool.sources = saved.sources;
        tool.set_events = saved.set_events.into_iter().filter(|&event| event < tool.log.events().len()).collect();
        tool.retracted_events = saved.retracted_events.into_iter().filter(|&event| event < tool.log.events().len()).collect();
        Ok(tool)
    }
}

/// A value entry with its producers; Null for other claims.
fn entry_json(entry: &Entry, producers: &[String]) -> Value {
    match &entry.claim {
        Claim::Value { variable, value, unit } => json!({
            "variable": variable, "value": value, "unit": unit, "priority": priority_name(entry.priority), "producers": producers,
        }),
        _ => Value::Null,
    }
}

/// A word without the punctuation around it.
fn trim_word(word: &str) -> &str {
    word.trim_matches(|character: char| ".,;:!?\"'()".contains(character))
}

fn truth_name(truth: Truth) -> &'static str {
    match truth {
        Truth::True => "True",
        Truth::False => "False",
        Truth::Unknown => "Unknown",
        Truth::Both => "Both",
    }
}

fn is_atom_claim(entry: &Entry) -> bool {
    matches!(entry.claim, Claim::Fact { .. } | Claim::Rule { .. })
}

/// A fact or rule entry with its producers.
fn claim_entry_json(entry: &Entry, producers: &[String]) -> Value {
    json!({"claim": serde_json::to_value(&entry.claim).unwrap_or(Value::Null), "priority": priority_name(entry.priority), "producers": producers})
}

/// The truth of `literal` about `entity` from the fact and rule entries. A rule that says the atom follows from itself
/// puts the entity and the word on the board without adding a fact, so a rule about everything reaches an entity no
/// claim names (as `edge_read.solve_query` does for the query's entity).
fn atom_truth(entries: &BTreeSet<Entry>, entity: &str, literal: &NamedLiteral) -> Truth {
    let atom = NamedLiteral { predicate: literal.predicate.clone(), positive: true };
    let mut with_atom = entries.clone();
    with_atom.insert(Entry {
        claim: Claim::Rule { body: vec![atom.clone()], head: atom, entity: Some(entity.to_string()) },
        priority: Priority::Premise,
    });
    match (solve_entries(&with_atom).truth(entity, &literal.predicate), literal.positive) {
        (Truth::True, false) => Truth::False,
        (Truth::False, false) => Truth::True,
        (truth, _) => truth,
    }
}

/// Fact and rule entries resolved by priority, as values are: the highest layer stands whole (a clash inside it stays
/// Both), and a lower entry is kept only if it makes no atom Both that was not already. Returns the entries that stand
/// and the ones set aside.
fn layered_claims(entries: &BTreeSet<Entry>) -> (BTreeSet<Entry>, Vec<Entry>) {
    let mut layers: BTreeMap<Priority, Vec<Entry>> = BTreeMap::new();
    let mut kept: BTreeSet<Entry> = BTreeSet::new();
    for entry in entries {
        if is_atom_claim(entry) {
            layers.entry(entry.priority).or_default().push(entry.clone());
        } else {
            kept.insert(entry.clone());
        }
    }
    let both_atoms = |entries: &BTreeSet<Entry>| -> BTreeSet<(String, String)> {
        solve_entries(entries).truths.into_iter().filter(|(_, truth)| *truth == Truth::Both).map(|(atom, _)| atom).collect()
    };
    let mut overridden = Vec::new();
    let mut baseline: Option<BTreeSet<(String, String)>> = None;
    for (_, layer) in layers.into_iter().rev() {
        let Some(standing) = &baseline else {
            kept.extend(layer);
            baseline = Some(both_atoms(&kept));
            continue;
        };
        for entry in layer {
            let mut with_entry = kept.clone();
            with_entry.insert(entry.clone());
            if both_atoms(&with_entry).is_subset(standing) {
                kept = with_entry;
            } else {
                overridden.push(entry);
            }
        }
    }
    (kept, overridden)
}

/// One JSON-lines request in, one answer line out: {"ok": true, ...} or {"ok": false, "error": ...}. Never panics.
pub fn handle_line(tool: &mut BoardTool, line: &str) -> String {
    let outcome = match serde_json::from_str::<Value>(line) {
        Err(error) => Err(Error::Json(error)),
        Ok(request) if !request.is_object() => Err(bad_request("a request is a JSON object".to_string())),
        Ok(request) => catch_unwind(AssertUnwindSafe(|| tool.call(&request)))
            .unwrap_or_else(|_| Err(bad_request("internal error while handling the request".to_string()))),
    };
    let answer = match outcome {
        Ok(Value::Object(mut fields)) => {
            fields.insert("ok".to_string(), json!(true));
            Value::Object(fields)
        }
        Ok(other) => json!({"ok": true, "result": other}),
        Err(error) => json!({"ok": false, "error": error.to_string()}),
    };
    answer.to_string()
}
