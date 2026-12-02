//! The claim log and its board (paper §3.2, R1). Producers (the prompt read, the model's thinking, retrieval, a data
//! pipe) append events of claims; nothing is ever deleted. The board is a function of the claims alone, so it is the
//! same under every schedule of parallel producers, a pause is a saved log, and a claim set's signature keys a
//! solver cache. A retraction is itself a claim: the default board ignores it and stays monotone, the defeasible
//! board drops what it defeats.
use crate::engine::edge_read::{IdentityDecision, Kind};
use crate::engine::modules::{GoalValue, Module, ModuleVariable, VariableRole, constant, goal_values, module_formula, undeclared_constants, unparsed_assertions, value_literal};
use crate::engine::program::{AtomKey, Literal, Program, Scope};
use crate::engine::solver::{Clause, Grounding, Truth, solve_clauses};
use crate::engine::words::Word;
use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Write;
use std::path::Path;
use z3::ast::Bool;
use z3::{SatResult, Solver};

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Serialize, Deserialize)]
pub struct NamedLiteral { pub predicate: String, pub positive: bool }

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Claim {
    Fact { entity: String, literal: NamedLiteral },
    /// About `entity` only, or about every entity when None.
    Rule { body: Vec<NamedLiteral>, head: NamedLiteral, entity: Option<String> },
    /// Takes `claim` back wherever it was asserted at this retraction's priority or below, so a thought can withdraw
    /// its own rule but not a premise.
    Retract { claim: Box<Claim> },
    /// Compiled knowledge with declared variables.
    Module(Module),
    /// An input's value from data: "true"/"false" or a decimal, in the module's unit for it.
    Value { variable: String, value: String, unit: String },
}

/// Who stands behind a claim, lowest first: a value the model asserted with no source (assumed), a retrieved fact, a
/// claim inferred in a thought, a premise.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Priority { Assumed, Retrieved, Inferred, Premise }

/// One element of the grow-only set: a claim at a priority.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Serialize, Deserialize)]
pub struct Entry { pub claim: Claim, pub priority: Priority }

/// A producer's step: its claims, after the events in `after` (happens-before; transitive).
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct Event { pub producer: String, pub after: Vec<usize>, pub entries: Vec<Entry> }

/// Truth per named atom (entity, predicate), an atom not on the board being Unknown; each module goal's value; and the
/// value claims no module could take (undeclared variable, wrong unit, unreadable value); and the value claims a
/// higher layer set aside (see `module_premises`).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Board {
    pub truths: BTreeMap<(String, String), Truth>,
    pub goals: BTreeMap<String, GoalValue>,
    pub rejected: Vec<Entry>,
    pub overridden: Vec<Entry>,
}

/// Bits (entailed, negation entailed) of Belnap's four values.
fn knowledge_bits(truth: Truth) -> (bool, bool) {
    match truth {
        Truth::Unknown => (false, false),
        Truth::True => (true, false),
        Truth::False => (false, true),
        Truth::Both => (true, true),
    }
}

/// The knowledge order: Unknown below True and False, both below Both.
pub fn knows_at_most(lower: Truth, upper: Truth) -> bool {
    let (lower_true, lower_false) = knowledge_bits(lower);
    let (upper_true, upper_false) = knowledge_bits(upper);
    (!lower_true || upper_true) && (!lower_false || upper_false)
}

impl Board {
    pub fn truth(&self, entity: &str, predicate: &str) -> Truth {
        self.truths.get(&(entity.to_string(), predicate.to_string())).copied().unwrap_or(Truth::Unknown)
    }

    /// Pointwise knowledge order against `other`; a number sits above Unknown and below Both.
    pub fn knows_at_most(&self, other: &Board) -> bool {
        let goal_below = |name: &String, value: &GoalValue| match (value, other.goals.get(name)) {
            (GoalValue::Truth(Truth::Unknown), _) => true,
            (_, Some(GoalValue::Truth(Truth::Both))) => true,
            (GoalValue::Truth(truth), Some(GoalValue::Truth(other_truth))) => knows_at_most(*truth, *other_truth),
            (GoalValue::Number(number), Some(GoalValue::Number(other_number))) => number == other_number,
            _ => false,
        };
        self.truths.iter().all(|((entity, predicate), &truth)| knows_at_most(truth, other.truth(entity, predicate)))
            && self.goals.iter().all(|(name, value)| goal_below(name, value))
    }
}

/// The modules' variables by name (the first declaration wins) and, per entry index, the formula a module or value
/// entry adds; value entries no module can take are returned apart. Value entries are resolved by priority: modules
/// are always kept, the highest layer of values is kept whole (a disagreement inside it stays a contradiction), and
/// each lower layer's entries, in entry order, are kept only while the premises kept so far stay satisfiable.
pub fn module_premises(entries: &[Entry]) -> (BTreeMap<String, ModuleVariable>, Vec<(usize, Bool)>, Vec<usize>) {
    let (variables, premises, rejected, _) = resolved_premises(entries);
    (variables, premises, rejected)
}

/// `module_premises` and, as a fourth part, the entry indices of the value entries a higher layer overrode.
pub fn resolved_premises(entries: &[Entry]) -> (BTreeMap<String, ModuleVariable>, Vec<(usize, Bool)>, Vec<usize>, Vec<usize>) {
    let mut variables: BTreeMap<String, ModuleVariable> = BTreeMap::new();
    for entry in entries {
        if let Claim::Module(module) = &entry.claim {
            for variable in &module.variables {
                variables.entry(variable.name.clone()).or_insert_with(|| variable.clone());
            }
        }
    }
    let (mut kept, mut rejected) = (Vec::new(), Vec::new());
    let mut value_formulas: Vec<(usize, Bool)> = Vec::new();
    for entry_index in 0..entries.len() {
        match &entries[entry_index].claim {
            Claim::Module(module) => kept.push((entry_index, module_formula(module))),
            Claim::Value { variable, value, unit } => {
                let formula = variables.get(variable).filter(|declared| declared.unit == *unit)
                    .and_then(|declared| value_literal(declared, value).map(|value| constant(declared).eq(&value)));
                match formula {
                    Some(formula) => value_formulas.push((entry_index, formula)),
                    None => rejected.push(entry_index),
                }
            }
            _ => {}
        }
    }
    let top_priority = value_formulas.iter().map(|(entry_index, _)| entries[*entry_index].priority).max();
    let solver = Solver::new();
    for (_, formula) in &kept {
        solver.assert(formula);
    }
    let mut overridden = Vec::new();
    for (entry_index, formula) in &value_formulas {
        if Some(entries[*entry_index].priority) == top_priority {
            solver.assert(formula);
            kept.push((*entry_index, formula.clone()));
        }
    }
    for (entry_index, formula) in value_formulas {
        if Some(entries[entry_index].priority) == top_priority {
            continue;
        }
        solver.push();
        solver.assert(&formula);
        if solver.check() == SatResult::Unsat {
            solver.pop(1);
            overridden.push(entry_index);
        } else {
            kept.push((entry_index, formula));
        }
    }
    kept.sort_by_key(|(entry_index, _)| *entry_index);
    (variables, kept, rejected, overridden)
}

/// Most readings of contested variables tried; past it goal values fall back to one solve of every kept premise, where
/// any contradiction makes every goal Both.
pub const MAX_READINGS: usize = 64;

/// Goal values read per consistent choice of one value for each contested variable (one with several distinct kept
/// values), and what the goals reports need of them.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct GoalReadings {
    pub values: BTreeMap<String, GoalValue>,
    /// for a Both goal, the contested variables whose choice changes the goal (all of them when none does alone)
    pub contested: BTreeMap<String, Vec<String>>,
    /// the kept entries of the first consistent reading; None past MAX_READINGS or with no consistent reading
    pub first_reading: Option<BTreeSet<usize>>,
}

/// Each goal's value across the readings of `kept` (see `resolved_premises`): the value every consistent reading gives
/// it, else Both; every goal Both when no reading is consistent. Without a contested variable this is one solve of the
/// premises. Only kept entries take part, so what a higher layer overrode never makes a variable contested.
pub fn goal_readings(entries: &[Entry], variables: &BTreeMap<String, ModuleVariable>, kept: &[(usize, Bool)]) -> GoalReadings {
    let goals: Vec<&ModuleVariable> = variables.values().filter(|variable| variable.role == VariableRole::Goal).collect();
    let mut base: Vec<(usize, Bool)> = Vec::new();
    // per variable, its kept entries grouped by distinct value
    let mut groups_by_variable: BTreeMap<&String, Vec<Vec<(usize, Bool)>>> = BTreeMap::new();
    let mut group_keys: BTreeMap<&String, Vec<String>> = BTreeMap::new();
    for (entry_index, formula) in kept {
        match &entries[*entry_index].claim {
            Claim::Value { variable, value, .. } => {
                let value_key = value_literal(&variables[variable], value).map(|literal| literal.to_string()).unwrap_or_default();
                let keys = group_keys.entry(variable).or_default();
                let groups = groups_by_variable.entry(variable).or_default();
                match keys.iter().position(|key| *key == value_key) {
                    Some(group_index) => groups[group_index].push((*entry_index, formula.clone())),
                    None => {
                        keys.push(value_key);
                        groups.push(vec![(*entry_index, formula.clone())]);
                    }
                }
            }
            _ => base.push((*entry_index, formula.clone())),
        }
    }
    let contested: Vec<(&String, &Vec<Vec<(usize, Bool)>>)> = groups_by_variable.iter().filter(|(_, groups)| groups.len() > 1)
        .map(|(variable, groups)| (*variable, groups)).collect();
    for groups in groups_by_variable.values().filter(|groups| groups.len() == 1) {
        base.extend(groups[0].iter().cloned());
    }
    let reading_count = contested.iter().try_fold(1usize, |count, (_, groups)| count.checked_mul(groups.len())).unwrap_or(usize::MAX);
    if reading_count > MAX_READINGS {
        let every_formula: Vec<Bool> = kept.iter().map(|(_, formula)| formula.clone()).collect();
        return GoalReadings { values: goal_values(&every_formula, &goals), ..GoalReadings::default() };
    }
    // each consistent reading: the group chosen per contested variable, and the goals' values under it
    let mut readings: Vec<(Vec<usize>, BTreeMap<String, GoalValue>)> = Vec::new();
    for reading_index in 0..reading_count {
        let mut choices = Vec::new();
        let mut remaining = reading_index;
        for contest_index in 0..contested.len() {
            choices.push(remaining % contested[contest_index].1.len());
            remaining /= contested[contest_index].1.len();
        }
        let mut formulas: Vec<Bool> = base.iter().map(|(_, formula)| formula.clone()).collect();
        for contest_index in 0..contested.len() {
            formulas.extend(contested[contest_index].1[choices[contest_index]].iter().map(|(_, formula)| formula.clone()));
        }
        let solver = Solver::new();
        for formula in &formulas {
            solver.assert(formula);
        }
        if solver.check() != SatResult::Unsat {
            readings.push((choices, goal_values(&formulas, &goals)));
        }
    }
    let mut result = GoalReadings::default();
    for goal in &goals {
        let first = readings.first().map(|(_, values)| values[&goal.name].clone());
        let agree = readings.iter().all(|(_, values)| Some(&values[&goal.name]) == first.as_ref());
        result.values.insert(goal.name.clone(), match first {
            Some(value) if agree => value,
            _ => GoalValue::Truth(Truth::Both),
        });
        if readings.is_empty() || agree {
            continue;
        }
        let mut changing: Vec<String> = Vec::new();
        for contest_index in 0..contested.len() {
            let mut values_by_choice: Vec<Vec<&GoalValue>> = vec![Vec::new(); contested[contest_index].1.len()];
            for (choices, values) in &readings {
                let choice_values = &mut values_by_choice[choices[contest_index]];
                if !choice_values.contains(&&values[&goal.name]) {
                    choice_values.push(&values[&goal.name]);
                }
            }
            let same_set = |first: &Vec<&GoalValue>, second: &Vec<&GoalValue>| first.len() == second.len() && first.iter().all(|value| second.contains(value));
            if values_by_choice.iter().any(|choice_values| !same_set(choice_values, &values_by_choice[0])) {
                changing.push(contested[contest_index].0.clone());
            }
        }
        if changing.is_empty() {
            changing = contested.iter().map(|(variable, _)| (*variable).clone()).collect();
        }
        result.contested.insert(goal.name.clone(), changing);
    }
    if let Some((choices, _)) = readings.first() {
        let mut first_reading: BTreeSet<usize> = base.iter().map(|(entry_index, _)| *entry_index).collect();
        for contest_index in 0..contested.len() {
            first_reading.extend(contested[contest_index].1[choices[contest_index]].iter().map(|(entry_index, _)| *entry_index));
        }
        result.first_reading = Some(first_reading);
    }
    result
}

/// An entry's 64-bit hash; SipHash with fixed keys stands in for the random oracle.
fn entry_hash(entry: &Entry) -> u64 {
    let mut hasher = DefaultHasher::new();
    entry.hash(&mut hasher);
    hasher.finish()
}

/// Sum of the entries' hashes mod 2^64: additive over disjoint sets, so one append updates it in O(1).
pub fn signature(entries: &BTreeSet<Entry>) -> u64 {
    entries.iter().fold(0u64, |total, entry| total.wrapping_add(entry_hash(entry)))
}

/// Entries not defeated by a retraction of their claim at their priority or above.
pub fn undefeated(entries: &BTreeSet<Entry>) -> BTreeSet<Entry> {
    let mut retracted: HashMap<&Claim, Priority> = HashMap::new();
    for entry in entries {
        if let Claim::Retract { claim } = &entry.claim {
            let highest = retracted.entry(claim.as_ref()).or_insert(entry.priority);
            *highest = (*highest).max(entry.priority);
        }
    }
    entries.iter().filter(|entry| retracted.get(&entry.claim).is_none_or(|&retract_priority| entry.priority > retract_priority)).cloned().collect()
}

/// The board of a claim set: every named entity crossed with every named predicate, two solver calls per atom.
/// Rules about every entity are grounded on every named entity; retractions entail nothing.
pub fn solve_entries(entries: &BTreeSet<Entry>) -> Board {
    let (mut entity_names, mut predicate_names) = (BTreeSet::new(), BTreeSet::new());
    for entry in entries {
        match &entry.claim {
            Claim::Fact { entity, literal } => {
                entity_names.insert(entity.clone());
                predicate_names.insert(literal.predicate.clone());
            }
            Claim::Rule { body, head, entity } => {
                entity_names.extend(entity.iter().cloned());
                predicate_names.extend(body.iter().chain([head]).map(|literal| literal.predicate.clone()));
            }
            Claim::Retract { .. } | Claim::Module(_) | Claim::Value { .. } => {}
        }
    }
    let entity_index: BTreeMap<&String, usize> = entity_names.iter().enumerate().map(|(index, name)| (name, index)).collect();
    let predicate_index: BTreeMap<&String, usize> = predicate_names.iter().enumerate().map(|(index, name)| (name, index)).collect();
    let indexed = |literal: &NamedLiteral| Literal { predicate: predicate_index[&literal.predicate], positive: literal.positive };
    let (mut facts, mut clauses) = (Vec::new(), Vec::new());
    for entry in entries {
        match &entry.claim {
            Claim::Fact { entity, literal } => facts.push((entity_index[entity], indexed(literal))),
            Claim::Rule { body, head, entity } => clauses.push(Clause {
                body: body.iter().map(indexed).collect(),
                head: indexed(head),
                grounding: entity.as_ref().map_or(Grounding::Every, |entity| Grounding::On(entity_index[entity])),
            }),
            Claim::Retract { .. } | Claim::Module(_) | Claim::Value { .. } => {}
        }
    }
    let entities: BTreeSet<usize> = (0..entity_names.len()).collect();
    let atoms: Vec<AtomKey> = (0..entity_names.len())
        .flat_map(|entity| (0..predicate_names.len()).map(move |predicate| AtomKey { entity, predicate })).collect();
    let truths = solve_clauses(&facts, &clauses, &entities, &atoms);
    let entity_list: Vec<&String> = entity_names.iter().collect();
    let predicate_list: Vec<&String> = predicate_names.iter().collect();

    let entry_list: Vec<Entry> = entries.iter().cloned().collect();
    let (variables, premises, rejected, overridden) = resolved_premises(&entry_list);
    let goal_values = goal_readings(&entry_list, &variables, &premises).values;
    Board {
        truths: (0..atoms.len())
            .map(|atom_index| ((entity_list[atoms[atom_index].entity].clone(), predicate_list[atoms[atom_index].predicate].clone()), truths[atom_index]))
            .collect(),
        goals: goal_values,
        rejected: rejected.into_iter().map(|entry_index| entry_list[entry_index].clone()).collect(),
        overridden: overridden.into_iter().map(|entry_index| entry_list[entry_index].clone()).collect(),
    }
}

/// The events of a run, append only, and boards solved so far keyed by (signature, defeasible).
#[derive(Default)]
pub struct ClaimLog {
    events: Vec<Event>,
    cache: HashMap<(u64, bool), Board>,
    /// boards actually solved, not served from the cache
    pub solver_runs: usize,
}

impl ClaimLog {
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// Appends an event after the events in `after`, which must exist (so happens-before stays acyclic); returns its id.
    pub fn append(&mut self, producer: &str, after: &[usize], entries: Vec<Entry>) -> Result<usize> {
        if let Some(missing) = after.iter().find(|&&event_id| event_id >= self.events.len()) {
            return Err(Error::OutOfBounds(format!("event {missing} is not in a log of {} events", self.events.len())));
        }
        for entry in &entries {
            if let Claim::Module(module) = &entry.claim {
                if let Some(constant_name) = undeclared_constants(module).first() {
                    return Err(Error::Missing(format!("module {}: {constant_name} is declared in its SMT-LIB2 but not a variable", module.name)));
                }
                if let Some(problem) = unparsed_assertions(module) {
                    return Err(Error::Missing(format!("module {}: {problem}", module.name)));
                }
            }
        }
        self.events.push(Event { producer: producer.to_string(), after: after.to_vec(), entries });
        Ok(self.events.len() - 1)
    }

    /// Every event: the state of a run that has finished.
    pub fn every_event(&self) -> BTreeSet<usize> {
        (0..self.events.len()).collect()
    }

    /// Whether `ideal` is down-closed under happens-before: a state some pause of the run can be in.
    pub fn is_order_ideal(&self, ideal: &BTreeSet<usize>) -> bool {
        ideal.iter().all(|&event_id| event_id < self.events.len() && self.events[event_id].after.iter().all(|earlier| ideal.contains(earlier)))
    }

    /// The union of the entries of the events in `ideal`.
    pub fn entries(&self, ideal: &BTreeSet<usize>) -> BTreeSet<Entry> {
        ideal.iter().flat_map(|&event_id| self.events[event_id].entries.iter().cloned()).collect()
    }

    /// The producers that appended each entry of `ideal`, sorted, without repeats.
    pub fn producers(&self, ideal: &BTreeSet<usize>) -> HashMap<Entry, Vec<String>> {
        let mut producers: HashMap<Entry, BTreeSet<String>> = HashMap::new();
        for &event_id in ideal {
            for entry in &self.events[event_id].entries {
                producers.entry(entry.clone()).or_default().insert(self.events[event_id].producer.clone());
            }
        }
        producers.into_iter().map(|(entry, names)| (entry, names.into_iter().collect())).collect()
    }

    /// The monotone board s_C of the claims in `ideal` (retractions ignored).
    pub fn board(&mut self, ideal: &BTreeSet<usize>) -> Result<Board> {
        self.cached_board(ideal, false)
    }

    /// The defeasible board: entailment from the claims no retraction defeats.
    pub fn defeasible_board(&mut self, ideal: &BTreeSet<usize>) -> Result<Board> {
        self.cached_board(ideal, true)
    }

    fn cached_board(&mut self, ideal: &BTreeSet<usize>, defeasible: bool) -> Result<Board> {
        if !self.is_order_ideal(ideal) {
            return Err(Error::Shape(format!("events {ideal:?} are not down-closed under happens-before")));
        }
        let entries = self.entries(ideal);
        let key = (signature(&entries), defeasible);
        if let Some(board) = self.cache.get(&key) {
            return Ok(board.clone());
        }
        let board = solve_entries(&if defeasible { undefeated(&entries) } else { entries });
        self.solver_runs += 1;
        self.cache.insert(key, board.clone());
        Ok(board)
    }

    /// A pause: the events as JSON lines. The schedule is not stored; any one that respects `after` gives the same board.
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut file = std::fs::File::create(path)?;
        for event in &self.events {
            writeln!(file, "{}", serde_json::to_string(event)?)?;
        }
        Ok(())
    }

    /// Resumes a saved log; every event's `after` is checked again.
    pub fn load(path: &Path) -> Result<Self> {
        let mut log = ClaimLog::default();
        for line in std::fs::read_to_string(path)?.lines().filter(|line| !line.trim().is_empty()) {
            let event: Event = serde_json::from_str(line)?;
            log.append(&event.producer, &event.after, event.entries)?;
        }
        Ok(log)
    }
}

/// The name of each read identity: the lower-cased text of its first word in the prompt, per kind (Pred, Const).
pub fn identity_names(identity: &[IdentityDecision], words: &[Word], prompt: &str) -> (BTreeMap<usize, String>, BTreeMap<usize, String>) {
    let (mut predicate_names, mut entity_names) = (BTreeMap::new(), BTreeMap::new());
    for decision in identity {
        let word = &words[decision.word];
        let name = prompt[word.start..word.end].trim().trim_matches(|character: char| !character.is_alphanumeric()).to_lowercase();
        let names = if decision.kind == Kind::Const { &mut entity_names } else { &mut predicate_names };
        names.entry(decision.id).or_insert(name);
    }
    (predicate_names, entity_names)
}

/// The read program's statements as entries at `priority`, identities named by `identity_names`. A fact or a rule
/// about no entity says nothing and is left out, as in the solver.
pub fn program_entries(program: &Program, predicate_names: &BTreeMap<usize, String>, entity_names: &BTreeMap<usize, String>,
                       priority: Priority) -> Vec<Entry> {
    let named = |literal: &Literal| NamedLiteral { predicate: predicate_names[&literal.predicate].clone(), positive: literal.positive };
    let mut entries = Vec::new();
    for fact in &program.facts {
        if let Some(entity) = fact.entity {
            entries.push(Entry { claim: Claim::Fact { entity: entity_names[&entity].clone(), literal: named(&fact.literal) }, priority });
        }
    }
    for rule in &program.rules {
        let entity = match (rule.scope, rule.entity) {
            (Scope::All, _) => None,
            (Scope::Entity, Some(entity)) => Some(entity_names[&entity].clone()),
            (Scope::Entity, None) => continue,
        };
        entries.push(Entry { claim: Claim::Rule { body: rule.body.iter().map(named).collect(), head: named(&rule.head), entity }, priority });
    }
    entries
}
