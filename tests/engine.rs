use reason_lm::engine::assembly::{Literal, Statement, assemble};
use reason_lm::engine::side_channel::{Tag, Word};
use reason_lm::engine::solver::{Truth, decide_query, solve};

/// A read word with no rows: assembly and the solver only look at tags, IDs and confidences.
fn word(tag: Tag, identity: Option<usize>, tag_confidence: f32) -> Word {
    Word { first_token: 0, last_token: 0, read_row: Vec::new(), identity_row: Vec::new(), tag, tag_confidence, identity, identity_confidence: 1.0 }
}

/// "Name is property" as words: Const, "is" (Nil), optional Not, Pred.
fn literal_words(entity: usize, predicate: usize, positive: bool) -> Vec<Word> {
    let mut words = vec![word(Tag::Const, Some(entity), 1.0), word(Tag::Nil, None, 1.0)];
    if !positive {
        words.push(word(Tag::Not, None, 1.0));
    }
    words.push(word(Tag::Pred, Some(predicate), 1.0));
    words
}

fn end() -> Word {
    word(Tag::End, None, 1.0)
}

/// ENGINE_DESIGN example: "Sam is fep. Sam is not dax if Sam is fep. Whenever Sam is not dax, Sam is wug. Is Sam wug?"
fn spec_example_words() -> Vec<Word> {
    let (fep, dax, wug) = (0, 1, 2);
    let mut words = literal_words(0, fep, true);
    words.push(end());
    words.extend(literal_words(0, dax, false));
    words.push(word(Tag::If, None, 0.91));
    words.extend(literal_words(0, fep, true));
    words.push(end());
    words.push(word(Tag::If, None, 1.0));
    words.extend(literal_words(0, dax, false));
    words.push(word(Tag::Nil, None, 1.0)); // ","
    words.extend(literal_words(0, wug, true));
    words.push(end());
    words.push(word(Tag::Query, None, 1.0));
    words.push(word(Tag::Const, Some(0), 1.0));
    words.push(word(Tag::Pred, Some(wug), 1.0));
    words.push(end());
    words
}

#[test]
fn spec_example_assembles_and_is_true() {
    let program = assemble(&spec_example_words(), false).expect("parses");
    assert_eq!(program.atoms.len(), 3);
    assert_eq!(program.statements, vec![
        Statement::Fact(Literal { atom: 0, positive: true }),
        Statement::Rule { body: Literal { atom: 0, positive: true }, head: Literal { atom: 1, positive: false } },
        Statement::Rule { body: Literal { atom: 1, positive: false }, head: Literal { atom: 2, positive: true } },
        Statement::Query(2),
    ]);
    let decision = decide_query(&program);
    assert_eq!(decision.verdict.truth, Truth::True);
    assert_eq!(decision.verdict.rests_on, vec![0, 1, 2]);
    assert!(!decision.unclear);
    assert_eq!(decision.confidence, 0.91);
}

/// ENGINE_DESIGN item 0-206: affirming the consequent, nothing follows about seteba.
#[test]
fn affirming_the_consequent_is_unknown_on_every_premise() {
    let (golif, kinado, dipusel, seteba) = (0, 1, 2, 3);
    let mut words = literal_words(0, golif, true);
    words.push(end());
    words.extend(literal_words(0, kinado, true));
    words.push(word(Tag::If, None, 1.0));
    words.extend(literal_words(0, dipusel, true));
    words.push(end());
    words.push(word(Tag::If, None, 1.0));
    words.extend(literal_words(0, seteba, false));
    words.extend(literal_words(0, kinado, false));
    words.push(end());
    words.push(word(Tag::If, None, 1.0));
    words.extend(literal_words(0, kinado, false));
    words.push(word(Tag::Then, None, 1.0));
    words.extend(literal_words(0, golif, true));
    words.push(end());
    words.push(word(Tag::Query, None, 1.0));
    words.extend(literal_words(0, seteba, true));
    words.push(end());
    let program = assemble(&words, false).expect("parses");
    let decision = decide_query(&program);
    assert_eq!(decision.verdict.truth, Truth::Unknown);
    assert_eq!(decision.verdict.rests_on, vec![0, 1, 2, 3]);

    let all_atoms: Vec<usize> = (0..program.atoms.len()).collect();
    let truths: Vec<Truth> = solve(&program, &all_atoms).iter().map(|verdict| verdict.truth).collect();
    assert_eq!(truths, vec![Truth::True, Truth::Unknown, Truth::Unknown, Truth::Unknown]);
}

#[test]
fn contradicting_premises_are_both() {
    let mut words = literal_words(0, 0, true);
    words.push(end());
    words.extend(literal_words(0, 0, false));
    words.push(end());
    words.push(word(Tag::Query, None, 1.0));
    words.extend(literal_words(0, 0, true));
    words.push(end());
    let decision = decide_query(&assemble(&words, false).expect("parses"));
    assert_eq!(decision.verdict.truth, Truth::Both);
    assert_eq!(decision.verdict.rests_on, vec![0, 1]);
}

/// A premise that does not parse fails the whole program, unless partial; then Unknown is Unclear.
#[test]
fn partial_drops_a_broken_premise() {
    let mut words = literal_words(0, 0, true);
    words.push(end());
    words.push(word(Tag::Pred, Some(1), 0.4)); // a Pred with no name before it
    words.push(end());
    words.push(word(Tag::Query, None, 1.0));
    words.extend(literal_words(0, 2, true));
    words.push(end());
    assert!(assemble(&words, false).is_none());
    let program = assemble(&words, true).expect("parses without the broken premise");
    assert_eq!(program.dropped, 1);
    let decision = decide_query(&program);
    assert_eq!(decision.verdict.truth, Truth::Unknown);
    assert!(decision.unclear);
}

#[test]
fn negative_query_and_missing_query_do_not_assemble() {
    let mut words = literal_words(0, 0, true);
    words.push(end());
    assert!(assemble(&words, true).is_none());
    words.push(word(Tag::Query, None, 1.0));
    words.extend(literal_words(0, 0, false));
    words.push(end());
    assert!(assemble(&words, true).is_none());
}
