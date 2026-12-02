// The claim log against the propositions of the paper's board section (§3.2).
use reason_lm::engine::claim_log::{Claim, ClaimLog, Entry, NamedLiteral, Priority, knows_at_most, signature, solve_entries};
use reason_lm::engine::solver::Truth;
use std::collections::BTreeSet;

fn literal(predicate: &str, positive: bool) -> NamedLiteral {
    NamedLiteral { predicate: predicate.to_string(), positive }
}

fn fact(entity: &str, predicate: &str, positive: bool, priority: Priority) -> Entry {
    Entry { claim: Claim::Fact { entity: entity.to_string(), literal: literal(predicate, positive) }, priority }
}

fn rule_for_all(body: &[(&str, bool)], head: (&str, bool), priority: Priority) -> Entry {
    let body = body.iter().map(|&(predicate, positive)| literal(predicate, positive)).collect();
    Entry { claim: Claim::Rule { body, head: literal(head.0, head.1), entity: None }, priority }
}

fn retract(entry: &Entry, priority: Priority) -> Entry {
    Entry { claim: Claim::Retract { claim: Box::new(entry.claim.clone()) }, priority }
}

fn ideal(event_ids: &[usize]) -> BTreeSet<usize> {
    event_ids.iter().copied().collect()
}

/// Two producers in parallel after one prompt event: the prompt states a fact, the thought a rule, retrieval a fact.
fn parallel_run(thought_first: bool) -> ClaimLog {
    let mut log = ClaimLog::default();
    let prompt = log.append("prompt", &[], vec![fact("sam", "fep", true, Priority::Premise)]).unwrap();
    let thought = vec![rule_for_all(&[("fep", true)], ("wug", true), Priority::Inferred)];
    let retrieved = vec![fact("max", "fep", true, Priority::Retrieved)];
    if thought_first {
        log.append("thought", &[prompt], thought).unwrap();
        log.append("retrieval", &[prompt], retrieved).unwrap();
    } else {
        log.append("retrieval", &[prompt], retrieved).unwrap();
        log.append("thought", &[prompt], thought).unwrap();
    }
    log
}

#[test]
fn every_schedule_reaches_the_same_board() {
    let (mut first, mut second) = (parallel_run(true), parallel_run(false));
    let (first_board, second_board) = (first.board(&first.every_event()).unwrap(), second.board(&second.every_event()).unwrap());
    assert_eq!(first_board, second_board);
    assert_eq!(first_board.truth("sam", "wug"), Truth::True);
    assert_eq!(first_board.truth("max", "wug"), Truth::True);
    assert_eq!(signature(&first.entries(&first.every_event())), signature(&second.entries(&second.every_event())));
}

#[test]
fn joint_claims_entail_more_than_either_alone() {
    let mut log = parallel_run(true);
    let (with_fact, with_rule) = (log.board(&ideal(&[0])).unwrap(), log.board(&ideal(&[0, 1])).unwrap());
    assert_eq!(with_fact.truth("sam", "wug"), Truth::Unknown);
    assert_eq!(with_rule.truth("sam", "wug"), Truth::True);
    let rule_alone = solve_entries(&[rule_for_all(&[("fep", true)], ("wug", true), Priority::Inferred)].into_iter().collect());
    assert_eq!(rule_alone.truth("sam", "wug"), Truth::Unknown);
}

#[test]
fn only_down_closed_sets_are_states() {
    let mut log = parallel_run(true);
    assert!(log.is_order_ideal(&ideal(&[0, 2])));
    assert!(!log.is_order_ideal(&ideal(&[1])));
    assert!(log.board(&ideal(&[1])).is_err());
    assert!(log.append("thought", &[7], Vec::new()).is_err());
}

#[test]
fn pause_and_resume_pass_through_a_knowledge_chain() {
    let path = std::env::temp_dir().join("claim_log_pause.jsonl");
    let mut log = ClaimLog::default();
    let first = log.append("prompt", &[], vec![fact("sam", "fep", true, Priority::Premise)]).unwrap();
    let paused_board = log.board(&log.every_event()).unwrap();
    log.save(&path).unwrap();

    let mut resumed = ClaimLog::load(&path).unwrap();
    assert_eq!(resumed.events(), log.events());
    assert_eq!(resumed.board(&resumed.every_event()).unwrap(), paused_board);
    let second = resumed.append("thought", &[first], vec![rule_for_all(&[("fep", true)], ("dax", false), Priority::Inferred)]).unwrap();
    let middle_board = resumed.board(&resumed.every_event()).unwrap();
    resumed.append("thought", &[second], vec![rule_for_all(&[("dax", false)], ("wug", true), Priority::Inferred)]).unwrap();
    let final_board = resumed.board(&resumed.every_event()).unwrap();
    assert!(paused_board.knows_at_most(&middle_board) && middle_board.knows_at_most(&final_board));
    assert_eq!(final_board.truth("sam", "wug"), Truth::True);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn signatures_add_over_disjoint_sets_and_ignore_repeats() {
    let left: BTreeSet<Entry> = [fact("sam", "fep", true, Priority::Premise)].into_iter().collect();
    let right: BTreeSet<Entry> = [fact("sam", "dax", false, Priority::Premise), rule_for_all(&[("fep", true)], ("wug", true), Priority::Inferred)]
        .into_iter().collect();
    let union: BTreeSet<Entry> = left.union(&right).cloned().collect();
    assert_eq!(signature(&union), signature(&left).wrapping_add(signature(&right)));
    let mut log = ClaimLog::default();
    let first = log.append("prompt", &[], left.iter().cloned().collect()).unwrap();
    log.append("prompt again", &[first], left.iter().cloned().collect()).unwrap();
    assert_eq!(signature(&log.entries(&log.every_event())), signature(&left));
}

#[test]
fn a_state_reached_twice_is_solved_once() {
    let mut log = parallel_run(true);
    log.append("prompt again", &[0], vec![fact("sam", "fep", true, Priority::Premise)]).unwrap();
    log.board(&ideal(&[0])).unwrap();
    log.board(&ideal(&[0, 3])).unwrap();
    assert_eq!(log.solver_runs, 1);
    log.board(&log.every_event()).unwrap();
    assert_eq!(log.solver_runs, 2);
}

#[test]
fn retraction_defeats_only_at_its_priority_or_below() {
    let thought_rule = rule_for_all(&[("fep", true)], ("wug", true), Priority::Inferred);
    let premise = fact("sam", "fep", true, Priority::Premise);
    let mut log = ClaimLog::default();
    let first = log.append("prompt", &[], vec![premise.clone()]).unwrap();
    let second = log.append("thought", &[first], vec![thought_rule.clone()]).unwrap();
    let before = log.defeasible_board(&log.every_event()).unwrap();
    assert_eq!(before.truth("sam", "wug"), Truth::True);

    log.append("thought", &[second], vec![retract(&thought_rule, Priority::Inferred), retract(&premise, Priority::Inferred)]).unwrap();
    let after = log.defeasible_board(&log.every_event()).unwrap();
    assert_eq!(after.truth("sam", "wug"), Truth::Unknown);
    assert_eq!(after.truth("sam", "fep"), Truth::True);
    assert!(!before.knows_at_most(&after));
    assert_eq!(log.board(&log.every_event()).unwrap().truth("sam", "wug"), Truth::True);
}

#[test]
fn knowledge_order_is_belnaps() {
    assert!(knows_at_most(Truth::Unknown, Truth::True) && knows_at_most(Truth::True, Truth::Both));
    assert!(!knows_at_most(Truth::True, Truth::False) && !knows_at_most(Truth::Both, Truth::True));
}
