mod fixtures;

use fixtures::{pool_items, read_fixtures, repo_root};
use reason_lm::engine::program::{AtomKey, Fact, Literal, Program, Query, Rule, Scope};
use reason_lm::engine::solver::{Abstain, BoardAtom, Truth, board_atoms, query_atom_truth, solve_atoms, solve_query};
use reason_lm::engine::words::prompt_words;
use std::collections::HashMap;
use tokenizers::Tokenizer;

const SAM: usize = 0;
const MAX: usize = 1;

// ---------------------------------------------------------------- hand-built programs

/// A program built statement by statement; each statement gets its own word so predicate words stay distinct.
struct Sketch {
    program: Program,
    next_word: usize,
}

fn literal(predicate: usize, positive: bool) -> Literal {
    Literal { predicate, positive }
}

impl Sketch {
    fn new(query_entity: Option<usize>, query_predicate: usize, query_positive: bool) -> Self {
        let query = Query { entity: query_entity, predicate: query_predicate, positive: query_positive };
        let program = Program {
            facts: vec![], rules: vec![], query, query_word: 1000,
            predicate_of_word: HashMap::from([(1000, query_predicate)]),
            const_words: vec![], dropped: 0,
        };
        Sketch { program, next_word: 0 }
    }

    fn fact(mut self, entity: Option<usize>, predicate: usize, positive: bool) -> Self {
        let word = self.next_word;
        self.next_word += 1;
        self.program.predicate_of_word.insert(word, predicate);
        self.program.facts.push(Fact { entity, literal: literal(predicate, positive), words: vec![word], end: word + 1 });
        self
    }

    fn rule(mut self, scope: Scope, entity: Option<usize>, body: &[(usize, bool)], head: (usize, bool)) -> Self {
        let body: Vec<Literal> = body.iter().map(|&(predicate, positive)| literal(predicate, positive)).collect();
        let words: Vec<usize> = (0..=body.len()).map(|offset| self.next_word + offset).collect();
        self.next_word += words.len();
        for word_index in 0..body.len() {
            self.program.predicate_of_word.insert(words[word_index], body[word_index].predicate);
        }
        self.program.predicate_of_word.insert(words[body.len()], head.0);
        let end = self.next_word;
        self.program.rules.push(Rule { body, head: literal(head.0, head.1), scope, entity, words, end });
        self
    }

    fn dropped(mut self, dropped: usize) -> Self {
        self.program.dropped = dropped;
        self
    }
}

fn atom(entity: usize, predicate: usize) -> AtomKey {
    AtomKey { entity, predicate }
}

#[test]
fn chained_rules_prove_the_query() {
    // Sam is fep. Sam is not dax if Sam is fep. Whenever Sam is not dax, Sam is wug. Is Sam wug?
    let (fep, dax, wug) = (0, 1, 2);
    let program = Sketch::new(Some(SAM), wug, true)
        .fact(Some(SAM), fep, true)
        .rule(Scope::Entity, Some(SAM), &[(fep, true)], (dax, false))
        .rule(Scope::Entity, Some(SAM), &[(dax, false)], (wug, true))
        .program;
    assert_eq!(solve_query(&program), Truth::True);
    assert_eq!(query_atom_truth(&program), Ok(Truth::True));
}

#[test]
fn affirming_the_consequent_is_unknown() {
    // Max is golif. Max is kinado if Max is dipusel. Whenever Max is not seteba, Max is not kinado.
    // If Max is not kinado, then Max is golif. Is Max seteba?
    let (golif, kinado, dipusel, seteba) = (0, 1, 2, 3);
    let program = Sketch::new(Some(MAX), seteba, true)
        .fact(Some(MAX), golif, true)
        .rule(Scope::Entity, Some(MAX), &[(dipusel, true)], (kinado, true))
        .rule(Scope::Entity, Some(MAX), &[(seteba, false)], (kinado, false))
        .rule(Scope::Entity, Some(MAX), &[(kinado, false)], (golif, true))
        .program;
    assert_eq!(solve_query(&program), Truth::Unknown);
}

#[test]
fn scope_all_rule_covers_every_entity() {
    let (bird, flies) = (0, 1);
    let program = Sketch::new(Some(SAM), flies, true)
        .fact(Some(SAM), bird, true)
        .fact(Some(MAX), bird, true)
        .rule(Scope::All, None, &[(bird, true)], (flies, true))
        .program;
    assert_eq!(solve_atoms(&program, &[atom(SAM, flies), atom(MAX, flies)]), [Truth::True, Truth::True]);
}

#[test]
fn scope_entity_rule_stays_on_its_entity() {
    let (bird, flies) = (0, 1);
    let program = Sketch::new(Some(MAX), flies, true)
        .fact(Some(SAM), bird, true)
        .fact(Some(MAX), bird, true)
        .rule(Scope::Entity, Some(SAM), &[(bird, true)], (flies, true))
        .program;
    assert_eq!(solve_atoms(&program, &[atom(SAM, flies), atom(MAX, flies)]), [Truth::True, Truth::Unknown]);
}

#[test]
fn facts_and_query_without_entity() {
    let program = Sketch::new(None, 0, true).fact(Some(SAM), 0, true).program;
    assert_eq!(solve_query(&program), Truth::Unknown);
    assert_eq!(query_atom_truth(&program), Err(Abstain::NoEntity));
    let entityless_fact = Sketch::new(Some(SAM), 0, true).fact(None, 0, true).program;
    assert_eq!(solve_query(&entityless_fact), Truth::Unknown);
}

#[test]
fn contradictory_facts_are_both_and_write_no_board() {
    let program = Sketch::new(Some(SAM), 0, true).fact(Some(SAM), 0, true).fact(Some(SAM), 0, false).program;
    assert_eq!(solve_query(&program), Truth::Both);
    assert_eq!(query_atom_truth(&program), Err(Abstain::Both));
    assert_eq!(board_atoms(&program), Err(Abstain::Both));
}

#[test]
fn dropped_group_leaves_unknown_atoms_off_the_board() {
    let sketch = Sketch::new(Some(SAM), 0, true)
        .fact(Some(SAM), 0, true)
        .rule(Scope::Entity, Some(MAX), &[(1, true)], (2, true));
    let full_board = board_atoms(&sketch.program).unwrap();
    assert_eq!(full_board.len(), 3);
    assert_eq!(full_board[0], BoardAtom { atom: atom(SAM, 0), truth: Truth::True });
    assert_eq!(full_board[1..].iter().map(|board_atom| board_atom.atom).collect::<Vec<_>>(), [atom(MAX, 1), atom(MAX, 2)]);
    let dropped_board = board_atoms(&sketch.dropped(1).program).unwrap();
    assert_eq!(dropped_board, [BoardAtom { atom: atom(SAM, 0), truth: Truth::True }]);
}

#[test]
fn dropped_group_with_unknown_query_abstains() {
    let program = Sketch::new(Some(SAM), 0, true).fact(Some(SAM), 1, true).dropped(1).program;
    assert_eq!(query_atom_truth(&program), Err(Abstain::Dropped));
}

#[test]
fn negated_query_maps_to_its_atom() {
    let program = Sketch::new(Some(SAM), 0, false).fact(Some(SAM), 0, true).program;
    assert_eq!(solve_query(&program), Truth::False);
    assert_eq!(query_atom_truth(&program), Ok(Truth::True));
}

#[test]
fn board_puts_the_query_first_then_sorts() {
    let program = Sketch::new(Some(MAX), 5, true)
        .fact(Some(MAX), 7, true)
        .fact(Some(SAM), 9, true)
        .fact(Some(MAX), 2, false)
        .program;
    let board = board_atoms(&program).unwrap();
    let order: Vec<AtomKey> = board.iter().map(|board_atom| board_atom.atom).collect();
    assert_eq!(order, [atom(MAX, 5), atom(SAM, 9), atom(MAX, 2), atom(MAX, 7)]);
}

// ---------------------------------------------------------------- fixtures

fn truth_letter(truth: Truth) -> &'static str {
    match truth {
        Truth::True => "T",
        Truth::False => "F",
        Truth::Unknown => "U",
        Truth::Both => "B",
    }
}

#[test]
fn solver_matches_fixtures() {
    let (_, fixtures) = read_fixtures();
    let mut checked = 0;
    for fixture in &fixtures {
        let (Some(program), Some(atom_truths)) = (&fixture.program, &fixture.atom_truths) else { continue };
        let atoms: Vec<AtomKey> = atom_truths.iter().map(|&(entity, predicate, _)| atom(entity, predicate)).collect();
        let expected: Vec<Truth> = atom_truths.iter().map(|&(_, _, truth)| truth).collect();
        assert_eq!(solve_atoms(program, &atoms), expected, "atom truths of {}", fixture.id);

        let slot_truth = query_atom_truth(program).ok().map(truth_letter);
        assert_eq!(slot_truth, fixture.query_slot_truth.as_deref(), "query slot truth of {}", fixture.id);

        let board = board_atoms(program).unwrap_or_default();
        let mut next_board_atom = 0;
        for expected_atom in &fixture.board {
            let expected_key = atom(expected_atom.entity, expected_atom.predicate);
            let found = board[next_board_atom..].iter().position(|board_atom| board_atom.atom == expected_key)
                .unwrap_or_else(|| panic!("board atom {expected_key:?} of {} missing or out of order", fixture.id));
            next_board_atom += found + 1;
            assert_eq!(truth_letter(board[next_board_atom - 1].truth), expected_atom.truth, "board truth of {}", fixture.id);
        }
        checked += 1;
    }
    println!("solver fixtures checked: {checked} of {}", fixtures.len());
    assert!(checked > 0);
}

#[test]
fn words_match_fixtures() {
    let (_, fixtures) = read_fixtures();
    let items = pool_items(&fixtures);
    let tokenizer = Tokenizer::from_file(repo_root().join("models/qwen3-1.7b/tokenizer.json")).unwrap();
    for fixture in &fixtures {
        let item = &items[&fixture.id];
        let prompt = item.direct_prompt().unwrap();
        let encoding = tokenizer.encode(prompt.as_str(), false).unwrap();
        assert_eq!(encoding.get_ids(), fixture.token_ids, "token ids of {}", fixture.id);

        let words = prompt_words(&encoding, &item.field_spans(&prompt, 0).unwrap());
        assert_eq!(words.len(), fixture.words.len(), "word count of {}", fixture.id);
        for word_index in 0..words.len() {
            let (word, expected) = (&words[word_index], &fixture.words[word_index]);
            let found = (word.first_token, word.last_token, word.start, word.end, word.field);
            let wanted = (expected.first_token, expected.last_token, expected.start, expected.end, expected.field);
            assert_eq!(found, wanted, "word {word_index} of {}", fixture.id);
        }
    }
    println!("word fixtures checked: {}", fixtures.len());
}
