//! Compiled knowledge: a module is SMT-LIB2 with its variables declared (inputs, goals, internal ones), written once
//! and checked once; value claims give inputs from data. A Boolean goal comes out in Belnap's four values, a numeric
//! goal as a number when the claims fix it, Unknown when they do not, Both when they contradict each other.
use crate::engine::solver::Truth;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use z3::ast::{Bool, Dynamic, Real};
use z3::{SatResult, Solver};

/// A Name takes one of its `allowed` texts (an allele, a drug); the SMT-LIB2 sees it as a Real holding the whole-number
/// index into them (a Real, not an Int: a module with Mosteller's square root stays in nonlinear real arithmetic, which
/// z3 decides; mixed with integers it answers unknown).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VariableSort { Bool, Real, Name }

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VariableRole { Input, Goal, Internal }

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Serialize, Deserialize)]
pub struct ModuleVariable {
    pub name: String,
    pub sort: VariableSort,
    pub role: VariableRole,
    /// the unit a value claim must carry ("" for none)
    #[serde(default)]
    pub unit: String,
    /// for an input, the values it can take ("true"/"false", decimals); asserted, and what extraction chooses from
    #[serde(default)]
    pub allowed: Vec<String>,
    /// for a Name, other texts that mean one of `allowed` (alias -> that allowed text), matched case aside
    #[serde(default)]
    pub aliases: BTreeMap<String, String>,
    /// other ways a record writes `unit` after a number ("centimetres" for "cm")
    #[serde(default)]
    pub unit_spellings: Vec<String>,
    /// plain words for a follow-up question and for extraction
    #[serde(default)]
    pub description: String,
}

/// The SMT-LIB2 must declare every variable it uses with `declare-const`, under the same names as `variables`.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Serialize, Deserialize)]
pub struct Module { pub name: String, pub smtlib: String, pub variables: Vec<ModuleVariable> }

/// Number: a decided Real goal, or a decided Name goal's text.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GoalValue { Truth(Truth), Number(String) }

pub fn constant(variable: &ModuleVariable) -> Dynamic {
    match variable.sort {
        VariableSort::Bool => Dynamic::from_ast(&Bool::new_const(variable.name.as_str())),
        VariableSort::Real => Dynamic::from_ast(&Real::new_const(variable.name.as_str())),
        VariableSort::Name => Dynamic::from_ast(&Real::new_const(variable.name.as_str())),
    }
}

/// The allowed text `text` names for a Name: itself or an alias of it, case aside.
pub fn canonical_name(variable: &ModuleVariable, text: &str) -> Option<String> {
    let text = text.trim();
    variable.allowed.iter().find(|allowed| allowed.eq_ignore_ascii_case(text)).cloned().or_else(|| {
        variable.aliases.iter().find(|(alias, _)| alias.eq_ignore_ascii_case(text))
            .and_then(|(_, canonical)| variable.allowed.iter().find(|allowed| allowed.eq_ignore_ascii_case(canonical)).cloned())
    })
}

/// `text` as a value of `variable`: for a Name, the index of the allowed text it names (an alias counts, case aside);
/// else `literal`.
pub fn value_literal(variable: &ModuleVariable, text: &str) -> Option<Dynamic> {
    match variable.sort {
        VariableSort::Name => canonical_name(variable, text).and_then(|canonical| variable.allowed.iter().position(|allowed| *allowed == canonical))
            .and_then(|index| Real::from_rational_str(&index.to_string(), "1")).map(|index| Dynamic::from_ast(&index)),
        sort => literal(sort, text),
    }
}

/// `text` as a constant of `sort`: "true"/"false", or a decimal such as "-1.25" (kept exact). None for a Name.
pub fn literal(sort: VariableSort, text: &str) -> Option<Dynamic> {
    let text = text.trim();
    match sort {
        VariableSort::Name => None,
        VariableSort::Bool => match text {
            "true" => Some(Dynamic::from_ast(&Bool::from_bool(true))),
            "false" => Some(Dynamic::from_ast(&Bool::from_bool(false))),
            _ => None,
        },
        VariableSort::Real => {
            let (sign, digits) = text.strip_prefix('-').map_or(("", text), |rest| ("-", rest));
            let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
            if whole.is_empty() && fraction.is_empty() || !(whole.chars().chain(fraction.chars()).all(|character| character.is_ascii_digit())) {
                return None;
            }
            let numerator = format!("{sign}{whole}{fraction}").trim_start_matches('0').to_string();
            let numerator = if numerator.is_empty() || numerator == "-" { "0".to_string() } else { numerator };
            let denominator = format!("1{}", "0".repeat(fraction.len()));
            Real::from_rational_str(&numerator, &denominator).map(|real| Dynamic::from_ast(&real))
        }
    }
}

/// Constants the SMT-LIB2 declares that `variables` does not list. They must be none: goal reports rename every
/// variable to compare two worlds, and an unlisted one would be shared between them.
pub fn undeclared_constants(module: &Module) -> Vec<String> {
    module.smtlib.split("(declare-const").skip(1)
        .filter_map(|declaration| declaration.split_whitespace().next().map(str::to_string))
        .filter(|constant_name| !module.variables.iter().any(|variable| variable.name == *constant_name))
        .collect()
}

/// Why the SMT-LIB2 did not parse completely, None when it did. z3 swallows parse errors, so the count of `(assert`
/// forms (comments aside) is compared with the assertions z3 kept.
pub fn unparsed_assertions(module: &Module) -> Option<String> {
    let code: String = module.smtlib.lines().map(|line| line.split(';').next().unwrap_or("")).collect::<Vec<_>>().join("\n");
    let written = code.match_indices("(assert").filter(|(start, form)| {
        code[start + form.len()..].chars().next().is_none_or(|next| next.is_whitespace() || next == '(')
    }).count();
    let parser = Solver::new();
    parser.from_string(module.smtlib.as_str());
    let parsed = parser.get_assertions().len();
    (parsed != written).then(|| format!("SMT-LIB2 does not parse: {written} assert forms written, {parsed} read"))
}

/// The module's assertions, then `variable ∈ allowed` for each input with allowed values.
pub fn module_formula(module: &Module) -> Bool {
    let parser = Solver::new();
    parser.from_string(module.smtlib.as_str());
    let mut formulas = parser.get_assertions();
    for variable in &module.variables {
        let choices: Vec<Bool> = variable.allowed.iter().filter_map(|text| value_literal(variable, text)).map(|value| constant(variable).eq(&value)).collect();
        if !choices.is_empty() {
            formulas.push(Bool::or(&choices));
        }
    }
    Bool::and(&formulas)
}

/// A number as exact a decimal as z3 gives it.
pub fn number_text(value: &Real) -> String {
    match value.as_rational() {
        Some((numerator, 1)) => numerator.to_string(),
        _ => {
            let text = value.approx(6);
            if text.contains('.') { text.trim_end_matches('0').trim_end_matches('.').to_string() } else { text }
        }
    }
}

/// Each goal's value under `premises` (formulas already over the modules' constants).
pub fn goal_values(premises: &[Bool], goals: &[&ModuleVariable]) -> BTreeMap<String, GoalValue> {
    let solver = Solver::new();
    for premise in premises {
        solver.assert(premise);
    }
    let consistent = solver.check() == SatResult::Sat;
    let proves = |goal: &Bool| {
        solver.push();
        solver.assert(goal.not());
        let refuted = solver.check() == SatResult::Unsat;
        solver.pop(1);
        refuted
    };
    let mut values = BTreeMap::new();
    for goal in goals {
        let value = if !consistent {
            GoalValue::Truth(Truth::Both)
        } else {
            match goal.sort {
                VariableSort::Bool => {
                    let atom = Bool::new_const(goal.name.as_str());
                    GoalValue::Truth(match (proves(&atom), proves(&atom.not())) {
                        (true, true) => Truth::Both,
                        (true, false) => Truth::True,
                        (false, true) => Truth::False,
                        (false, false) => Truth::Unknown,
                    })
                }
                VariableSort::Real => {
                    let quantity = Real::new_const(goal.name.as_str());
                    solver.check();
                    let model_value = solver.get_model().and_then(|model| model.eval(&quantity, true));
                    match model_value {
                        Some(model_value) if proves(&quantity.eq(&model_value)) => GoalValue::Number(number_text(&model_value)),
                        _ => GoalValue::Truth(Truth::Unknown),
                    }
                }
                VariableSort::Name => {
                    let index = Real::new_const(goal.name.as_str());
                    solver.check();
                    let model_value = solver.get_model().and_then(|model| model.eval(&index, true));
                    let allowed_text = model_value.as_ref().and_then(Real::as_rational)
                        .and_then(|(model_index, denominator)| goal.allowed.get(usize::try_from(model_index).ok().filter(|_| denominator == 1)?));
                    match (model_value, allowed_text) {
                        (Some(model_value), Some(allowed_text)) if proves(&index.eq(&model_value)) => GoalValue::Number(allowed_text.clone()),
                        _ => GoalValue::Truth(Truth::Unknown),
                    }
                }
            }
        };
        values.insert(goal.name.clone(), value);
    }
    values
}
