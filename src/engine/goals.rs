//! Goal-directed solving: what to ask when a goal is Unknown, and whom to doubt when it is Both.
//! A set S of missing inputs decides a goal when no two models of the premises agree on S and differ on the goal
//! (two copies of the premises, S tied across them): S's values, once given, fix the goal whatever they are. The
//! smallest such sets are the follow-up questions. A Both goal comes with the entries of the contested variables whose
//! choice changes it (an unsat core over the module and value entries when none is contested), each named with the
//! producers that appended it.
use crate::engine::claim_log::{Claim, ClaimLog, Entry, goal_readings, module_premises, resolved_premises};
use crate::engine::modules::{GoalValue, ModuleVariable, VariableRole, VariableSort, constant};
use crate::engine::solver::Truth;
use crate::error::Result;
use std::collections::{BTreeMap, BTreeSet};
use z3::ast::{Ast, Bool, Dynamic, Real};
use z3::{SatResult, Solver};

/// Largest set of inputs asked for at once, and most sets listed per goal.
pub const MAX_DECIDING_SET: usize = 3;
pub const MAX_DECIDING_SETS: usize = 4;

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GoalReport {
    pub goal: String,
    pub value: GoalValue,
    /// for an Unknown goal, the smallest sets of missing inputs that would decide it
    pub deciding_inputs: Vec<Vec<String>>,
    /// for a Both goal, entries that cannot hold together, with their producers
    pub conflict: Vec<(Entry, Vec<String>)>,
    /// value entries a higher priority layer set aside, with their producers
    pub overridden: Vec<(Entry, Vec<String>)>,
}

fn copy_constant(variable: &ModuleVariable) -> Dynamic {
    let copy_name = format!("{}__copy", variable.name);
    match variable.sort {
        VariableSort::Bool => Dynamic::from_ast(&Bool::new_const(copy_name)),
        VariableSort::Real | VariableSort::Name => Dynamic::from_ast(&Real::new_const(copy_name)),
    }
}

/// The inputs a value entry gave, by variable name.
fn given_inputs(entries: &[Entry], premise_indices: &BTreeSet<usize>) -> BTreeSet<String> {
    premise_indices.iter().filter_map(|&entry_index| match &entries[entry_index].claim {
        Claim::Value { variable, .. } => Some(variable.clone()),
        _ => None,
    }).collect()
}

fn subsets_of_size(items: &[String], size: usize) -> Vec<Vec<String>> {
    if size == 0 {
        return vec![Vec::new()];
    }
    let mut subsets = Vec::new();
    for first in 0..items.len() {
        for mut rest in subsets_of_size(&items[first + 1..], size - 1) {
            rest.insert(0, items[first].clone());
            subsets.push(rest);
        }
    }
    subsets
}

/// The smallest sets of missing inputs that decide `goal` under `entries`, smallest first; empty when none of up to
/// MAX_DECIDING_SET inputs does, `[[]]` when the goal is already decided.
pub fn deciding_inputs(entries: &[Entry], goal: &str) -> Vec<Vec<String>> {
    let (variables, premises, _) = module_premises(entries);
    let Some(goal_variable) = variables.get(goal) else { return Vec::new() };
    let premise_indices: BTreeSet<usize> = premises.iter().map(|(entry_index, _)| *entry_index).collect();
    let given = given_inputs(entries, &premise_indices);
    let missing: Vec<String> = variables.values()
        .filter(|variable| variable.role == VariableRole::Input && !given.contains(&variable.name))
        .map(|variable| variable.name.clone()).collect();

    let originals: Vec<Dynamic> = variables.values().map(constant).collect();
    let copies: Vec<Dynamic> = variables.values().map(copy_constant).collect();
    let renaming: Vec<(&Dynamic, &Dynamic)> = (0..originals.len()).map(|index| (&originals[index], &copies[index])).collect();
    let solver = Solver::new();
    for (_, formula) in &premises {
        solver.assert(formula);
        solver.assert(&formula.substitute(&renaming));
    }
    solver.assert(&constant(goal_variable).ne(&copy_constant(goal_variable)));
    // one indicator per missing input: assuming it ties the input across the copies
    let indicators: BTreeMap<&String, Bool> = missing.iter().map(|name| (name, Bool::new_const(format!("{name}__tied")))).collect();
    for name in &missing {
        solver.assert(&indicators[name].implies(constant(&variables[name]).eq(&copy_constant(&variables[name]))));
    }
    if solver.check() == SatResult::Unsat {
        return vec![Vec::new()];
    }
    let mut found: Vec<Vec<String>> = Vec::new();
    for size in 1..=MAX_DECIDING_SET.min(missing.len()) {
        for subset in subsets_of_size(&missing, size) {
            if found.len() >= MAX_DECIDING_SETS || found.iter().any(|smaller| smaller.iter().all(|name| subset.contains(name))) {
                continue;
            }
            let assumptions: Vec<Bool> = subset.iter().map(|name| indicators[name].clone()).collect();
            if solver.check_assumptions(&assumptions) == SatResult::Unsat {
                found.push(subset);
            }
        }
    }
    found
}

/// Module and value entries that cannot hold together (an unsat core, not always the smallest).
pub fn conflicting_entries(entries: &[Entry]) -> Vec<Entry> {
    let (_, premises, _) = module_premises(entries);
    let solver = Solver::new();
    let trackers: Vec<(usize, Bool)> = premises.iter()
        .map(|(entry_index, formula)| {
            let tracker = Bool::new_const(format!("entry__{entry_index}"));
            solver.assert_and_track(formula.clone(), &tracker);
            (*entry_index, tracker)
        }).collect();
    if solver.check() != SatResult::Unsat {
        return Vec::new();
    }
    let core = solver.get_unsat_core();
    trackers.iter().filter(|(_, tracker)| core.contains(tracker)).map(|(entry_index, _)| entries[*entry_index].clone()).collect()
}

/// A report per module goal on the defeasible board of `ideal`: what decides each Unknown goal, what clashes in each Both.
pub fn goal_reports(log: &mut ClaimLog, ideal: &BTreeSet<usize>) -> Result<Vec<GoalReport>> {
    let board = log.defeasible_board(ideal)?;
    let entries: Vec<Entry> = crate::engine::claim_log::undefeated(&log.entries(ideal)).into_iter().collect();
    let producers = log.producers(ideal);
    let (variables, kept, _, _) = resolved_premises(&entries);
    let readings = goal_readings(&entries, &variables, &kept);
    // an Unknown goal is asked about on the first consistent reading: a contradiction elsewhere must not hide what is missing
    let reading_entries: Vec<Entry> = match &readings.first_reading {
        Some(first_reading) => entries.iter().enumerate()
            .filter(|(entry_index, entry)| !matches!(entry.claim, Claim::Value { .. }) || first_reading.contains(entry_index))
            .map(|(_, entry)| entry.clone()).collect(),
        None => entries.clone(),
    };
    let overridden: Vec<(Entry, Vec<String>)> = board.overridden.iter()
        .map(|entry| (entry.clone(), producers.get(entry).cloned().unwrap_or_default())).collect();
    let mut reports = Vec::new();
    for (goal, value) in &board.goals {
        let (deciding, conflict) = match value {
            GoalValue::Truth(Truth::Unknown) => (deciding_inputs(&reading_entries, goal), Vec::new()),
            GoalValue::Truth(Truth::Both) => {
                // the kept entries of the contested variables whose choice changes this goal, else an unsat core
                let clashing: Vec<Entry> = match readings.contested.get(goal) {
                    Some(contested) => kept.iter().map(|(entry_index, _)| &entries[*entry_index])
                        .filter(|entry| matches!(&entry.claim, Claim::Value { variable, .. } if contested.contains(variable))).cloned().collect(),
                    None => conflicting_entries(&entries),
                };
                let named_entries = clashing.into_iter()
                    .map(|entry| {
                        let names = producers.get(&entry).cloned().unwrap_or_default();
                        (entry, names)
                    })
                    .collect();
                (Vec::new(), named_entries)
            }
            _ => (Vec::new(), Vec::new()),
        };
        reports.push(GoalReport { goal: goal.clone(), value: value.clone(), deciding_inputs: deciding, conflict, overridden: overridden.clone() });
    }
    Ok(reports)
}

/// One plain sentence for a report that needs one: what to ask, or what disagrees. None for a decided goal.
pub fn guidance_text(report: &GoalReport, variables: &BTreeMap<String, ModuleVariable>) -> Option<String> {
    let describe = |name: &String| variables.get(name).map_or(name.replace('_', " "), |variable| {
        if variable.description.is_empty() { name.replace('_', " ") } else { variable.description.clone() }
    });
    match &report.value {
        GoalValue::Truth(Truth::Unknown) => Some(match report.deciding_inputs.first() {
            Some(inputs) if !inputs.is_empty() => format!("To settle {}, I need {}.", describe(&report.goal),
                inputs.iter().map(describe).collect::<Vec<_>>().join(" and ")),
            _ => format!("The data given cannot settle {}.", describe(&report.goal)),
        }),
        GoalValue::Truth(Truth::Both) => {
            let clashing: Vec<String> = report.conflict.iter().filter_map(|(entry, producers)| match &entry.claim {
                Claim::Value { variable, value, unit } => Some(format!("{} = {value}{} (from {})", describe(variable),
                    if unit.is_empty() { String::new() } else { format!(" {unit}") }, producers.join(", "))),
                _ => None,
            }).collect();
            Some(format!("The data disagree about {}: {}.", describe(&report.goal), clashing.join("; ")))
        }
        _ => None,
    }
}
