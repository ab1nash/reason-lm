use z3::ast::Bool;
use z3::{SatResult, Solver};
use crate::engine::assembly::{Literal, Program, Statement};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Truth { True, False, Unknown, Both }

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Verdict {
    pub truth: Truth,
    pub rests_on: Vec<usize>, // statement indices, sorted
}

/// What the engine would write for the query.
#[derive(Clone, Debug)]
pub struct QueryDecision {
    pub verdict: Verdict,
    /// Unknown after a dropped premise: the missing premise may have decided it, so it is never written
    pub unclear: bool,
    /// lowest statement confidence over `rests_on` and the query itself
    pub confidence: f32,
}

/// z3 entailment per atom, as `engine_pipeline.solve`. Each premise is asserted with its own tracker; an atom
/// is proved when the premises plus its negation are unsat, and the unsat core names the premises the proof used.
/// True / False when only one side is proved, Both when both are (the premises contradict), Unknown when
/// neither, resting on every premise. One verdict per entry of `atoms`, in that order.
pub fn solve(program: &Program, atoms: &[usize]) -> Vec<Verdict> {
    let solver = Solver::new();
    let atom_variables: Vec<Bool> = (0..program.atoms.len()).map(|atom| Bool::new_const(format!("atom_{atom}"))).collect();
    let literal_formula = |literal: &Literal| {
        if literal.positive { atom_variables[literal.atom].clone() } else { atom_variables[literal.atom].not() }
    };
    let mut trackers = Vec::new();
    let mut premise_statements = Vec::new();
    for statement_index in 0..program.statements.len() {
        let formula = match &program.statements[statement_index] {
            Statement::Fact(literal) => literal_formula(literal),
            Statement::Rule { body, head } => literal_formula(body).implies(literal_formula(head)),
            Statement::Query(_) => continue,
        };
        let tracker = Bool::new_const(format!("statement_{statement_index}"));
        solver.assert_and_track(formula, &tracker);
        trackers.push(tracker);
        premise_statements.push(statement_index);
    }

    // statements a proof of `goal` needs, or None when the premises do not prove it
    let proof_core = |goal: Bool| -> Option<Vec<usize>> {
        if solver.check_assumptions(&[goal.not()]) != SatResult::Unsat {
            return None;
        }
        let unsat_core = solver.get_unsat_core();
        let mut core_statements = Vec::new();
        for tracker_index in 0..trackers.len() {
            if unsat_core.contains(&trackers[tracker_index]) {
                core_statements.push(premise_statements[tracker_index]);
            }
        }
        Some(core_statements)
    };

    atoms.iter().map(|&atom| {
        let true_core = proof_core(atom_variables[atom].clone());
        let false_core = proof_core(atom_variables[atom].not());
        match (true_core, false_core) {
            (Some(true_core), Some(false_core)) => {
                let mut rests_on = true_core;
                rests_on.extend(false_core);
                rests_on.sort();
                rests_on.dedup();
                Verdict { truth: Truth::Both, rests_on }
            }
            (Some(true_core), None) => Verdict { truth: Truth::True, rests_on: true_core },
            (None, Some(false_core)) => Verdict { truth: Truth::False, rests_on: false_core },
            (None, None) => Verdict { truth: Truth::Unknown, rests_on: premise_statements.clone() },
        }
    }).collect()
}

/// The query's verdict and confidence, as `engine_pipeline.engine_decision`. The query is the last statement.
pub fn decide_query(program: &Program) -> QueryDecision {
    let query_statement = program.statements.len() - 1;
    let Statement::Query(query_atom) = program.statements[query_statement] else {
        panic!("assemble always ends a program with its query");
    };
    let verdict = solve(program, &[query_atom]).remove(0);
    let unclear = verdict.truth == Truth::Unknown && program.dropped > 0;
    let confidence = verdict.rests_on.iter().chain([&query_statement])
        .map(|&statement| program.statement_confidence[statement])
        .fold(f32::INFINITY, f32::min);
    QueryDecision { verdict, unclear, confidence }
}
