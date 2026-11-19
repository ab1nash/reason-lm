use crate::engine::program::{AtomKey, Literal, Program, Scope};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use z3::ast::Bool;
use z3::{SatResult, Solver};

/// What the premises settle about an atom or a query.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum Truth { True, False, Unknown, Both }

/// Why no board is written.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Abstain { NoEntity, Both, Dropped }

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BoardAtom { pub atom: AtomKey, pub truth: Truth }

/// The program's facts and grounded rules asserted in one solver, with one z3 variable per atom.
struct Premises {
    solver: Solver,
    variables: HashMap<AtomKey, Bool>,
}

impl Premises {
    fn variable(&mut self, atom: AtomKey) -> Bool {
        self.variables.entry(atom)
            .or_insert_with(|| Bool::new_const(format!("atom_{}_{}", atom.entity, atom.predicate)))
            .clone()
    }

    fn formula(&mut self, entity: usize, literal: &Literal) -> Bool {
        let variable = self.variable(AtomKey { entity, predicate: literal.predicate });
        if literal.positive { variable } else { variable.not() }
    }

    /// Facts, and rules grounded as `edge_read.solve_query` does: scope all over every entity in
    /// `entities`, scope entity on its own entity only. A fact or rule without an entity says nothing.
    fn new(program: &Program, entities: &BTreeSet<usize>) -> Self {
        let mut premises = Premises { solver: Solver::new(), variables: HashMap::new() };
        for fact in &program.facts {
            if let Some(entity) = fact.entity {
                let formula = premises.formula(entity, &fact.literal);
                premises.solver.assert(formula);
            }
        }
        for rule in &program.rules {
            let grounded: Vec<usize> = match (rule.scope, rule.entity) {
                (Scope::All, _) => entities.iter().copied().collect(),
                (Scope::Entity, entity) => entity.into_iter().collect(),
            };
            for entity in grounded {
                let body: Vec<Bool> = rule.body.iter().map(|literal| premises.formula(entity, literal)).collect();
                let head = premises.formula(entity, &rule.head);
                premises.solver.assert(Bool::and(&body).implies(head));
            }
        }
        premises
    }

    /// The premises plus the negation of `goal` are unsat.
    fn proves(&self, goal: &Bool) -> bool {
        self.solver.check_assumptions(&[goal.not()]) == SatResult::Unsat
    }

    fn truth(&mut self, atom: AtomKey) -> Truth {
        let variable = self.variable(atom);
        match (self.proves(&variable), self.proves(&variable.not())) {
            (true, true) => Truth::Both,
            (true, false) => Truth::True,
            (false, true) => Truth::False,
            (false, false) => Truth::Unknown,
        }
    }
}

/// Every entity a fact, a rule or the query names, plus the entities of `atoms`.
fn named_entities(program: &Program, atoms: &[AtomKey]) -> BTreeSet<usize> {
    let fact_entities = program.facts.iter().filter_map(|fact| fact.entity);
    let rule_entities = program.rules.iter().filter_map(|rule| rule.entity);
    fact_entities.chain(rule_entities).chain(program.query.entity)
        .chain(atoms.iter().map(|atom| atom.entity)).collect()
}

/// Truth of each atom under the program, in the order given: `graph_engine.solve_atoms`.
pub fn solve_atoms(program: &Program, atoms: &[AtomKey]) -> Vec<Truth> {
    let mut premises = Premises::new(program, &named_entities(program, atoms));
    atoms.iter().map(|&atom| premises.truth(atom)).collect()
}

/// Truth of the query literal, Unknown with no query entity: `edge_read.solve_query`.
pub fn solve_query(program: &Program) -> Truth {
    let Some(query_atom) = program.query.atom() else { return Truth::Unknown };
    match (solve_atoms(program, &[query_atom])[0], program.query.positive) {
        (Truth::True, false) => Truth::False,
        (Truth::False, false) => Truth::True,
        (truth, _) => truth,
    }
}

/// Truth of the query's atom (a negated query maps to its atom's opposite), or why nothing is
/// written: `kv_slot_engine.solver_truth`.
pub fn query_atom_truth(program: &Program) -> Result<Truth, Abstain> {
    let query_atom = program.query.atom().ok_or(Abstain::NoEntity)?;
    match solve_atoms(program, &[query_atom])[0] {
        Truth::Both => Err(Abstain::Both),
        Truth::Unknown if program.dropped > 0 => Err(Abstain::Dropped),
        truth => Ok(truth),
    }
}

/// The atoms written to the board: the query atom first, then the others sorted by (entity,
/// predicate). Both atoms are left out, and Unknown ones after a dropped group:
/// `kv_slot_engine.solved_atoms`. No size cap.
pub fn board_atoms(program: &Program) -> Result<Vec<BoardAtom>, Abstain> {
    query_atom_truth(program)?;
    let query_atom = program.query.atom().ok_or(Abstain::NoEntity)?;
    let mut atoms = program.mentioned_atoms();
    atoms.retain(|&atom| atom != query_atom);
    atoms.insert(0, query_atom);
    let truths = solve_atoms(program, &atoms);
    Ok((0..atoms.len())
        .map(|atom_index| BoardAtom { atom: atoms[atom_index], truth: truths[atom_index] })
        .filter(|board_atom| match board_atom.truth {
            Truth::Both => false,
            Truth::Unknown => program.dropped == 0,
            _ => true,
        })
        .collect())
}
