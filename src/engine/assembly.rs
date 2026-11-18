use std::collections::HashMap;
use crate::engine::side_channel::{Tag, Word};

/// A name ID and a property ID. The word fields are the first words that carried each ID (for printing
/// and for comparing with the gold program by name).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Atom {
    pub entity: usize,
    pub predicate: usize,
    pub entity_word: usize,
    pub predicate_word: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Literal {
    pub atom: usize,
    pub positive: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Statement {
    Fact(Literal),
    Rule { body: Literal, head: Literal },
    Query(usize), // atom index
}

#[derive(Debug)]
pub struct Program {
    pub atoms: Vec<Atom>,
    /// premises in prompt order, then the query last
    pub statements: Vec<Statement>,
    // lowest tag or ID confidence among the statement's words
    pub statement_confidence: Vec<f32>,
    /// premises that did not parse and were left out (partial assembly only)
    pub dropped: usize,
}

/// One literal as word indices: the name, the property, and whether a negation sat between them.
struct WordLiteral {
    entity_word: usize,
    predicate_word: usize,
    positive: bool,
}

/// Literals and connectives of one statement, as `engine_pipeline.parse_statement`. A marker is a
/// connective tag with the number of literals before it. None if the words do not form literals.
fn parse_statement(words: &[Word], statement_words: &[usize]) -> Option<(Vec<WordLiteral>, Vec<(Tag, usize)>)> {
    let mut literals = Vec::new();
    let mut markers = Vec::new();
    let mut position = 0;
    while position < statement_words.len() {
        let tag = words[statement_words[position]].tag;
        match tag {
            Tag::Const => {
                // a run of Not is one multi-word negation ("far from"); so "not not" also counts once
                let mut predicate_position = position + 1;
                while predicate_position < statement_words.len() && words[statement_words[predicate_position]].tag == Tag::Not {
                    predicate_position += 1;
                }
                if predicate_position >= statement_words.len() || words[statement_words[predicate_position]].tag != Tag::Pred {
                    return None;
                }
                literals.push(WordLiteral {
                    entity_word: statement_words[position],
                    predicate_word: statement_words[predicate_position],
                    positive: predicate_position == position + 1,
                });
                position = predicate_position + 1;
            }
            Tag::If | Tag::Then | Tag::Query => {
                // a run of one connective tag is one multi-word connective ("as long as")
                if position == 0 || words[statement_words[position - 1]].tag != tag {
                    markers.push((tag, literals.len()));
                }
                position += 1;
            }
            _ => return None,
        }
    }
    Some((literals, markers))
}

/// Atoms keyed by (name ID, property ID), in order of first use.
struct AtomTable {
    atoms: Vec<Atom>,
    atom_index: HashMap<(usize, usize), usize>,
    // first word that carried each (tag, ID)
    first_words: HashMap<(Tag, usize), usize>,
}

impl AtomTable {
    fn literal_of(&mut self, words: &[Word], word_literal: &WordLiteral) -> Literal {
        let entity = words[word_literal.entity_word].identity.expect("Const words always get an ID");
        let predicate = words[word_literal.predicate_word].identity.expect("Pred words always get an ID");
        let entity_word = *self.first_words.entry((Tag::Const, entity)).or_insert(word_literal.entity_word);
        let predicate_word = *self.first_words.entry((Tag::Pred, predicate)).or_insert(word_literal.predicate_word);
        let next_atom = self.atoms.len();
        let atom = *self.atom_index.entry((entity, predicate)).or_insert(next_atom);
        if atom == next_atom {
            self.atoms.push(Atom { entity, predicate, entity_word, predicate_word });
        }
        Literal { atom, positive: word_literal.positive }
    }
}

/// The program up to the first query, as `engine_pipeline.assemble`. Every End closes a statement, Nil words
/// are skipped. None when a statement does not parse, the query is negative, or no query comes.
/// `partial`: a premise that does not parse is dropped (counted in `dropped`); the query must still parse.
pub fn assemble(words: &[Word], partial: bool) -> Option<Program> {
    let mut atom_table = AtomTable { atoms: Vec::new(), atom_index: HashMap::new(), first_words: HashMap::new() };
    let mut statements = Vec::new();
    let mut statement_confidence = Vec::new();
    let mut dropped = 0;
    let mut statement_words: Vec<usize> = Vec::new();
    for word_index in 0..words.len() {
        match words[word_index].tag {
            Tag::Nil => continue,
            Tag::End => {}
            _ => {
                statement_words.push(word_index);
                continue;
            }
        }
        if statement_words.is_empty() {
            continue;
        }
        let is_query = statement_words.iter().any(|&statement_word| words[statement_word].tag == Tag::Query);
        let confidence = statement_words.iter()
            .map(|&statement_word| words[statement_word].tag_confidence.min(words[statement_word].identity_confidence))
            .fold(f32::INFINITY, f32::min);
        let parsed = parse_statement(words, &statement_words);
        statement_words.clear();
        let Some((literals, markers)) = parsed else {
            if partial && !is_query {
                dropped += 1;
                continue;
            }
            return None;
        };
        let marker_tags: Vec<Tag> = markers.iter().map(|marker| marker.0).collect();
        if markers.is_empty() && literals.len() == 1 {
            statements.push(Statement::Fact(atom_table.literal_of(words, &literals[0])));
        } else if marker_tags == [Tag::Query] && markers[0].1 == 0 && literals.len() == 1 {
            let query_literal = atom_table.literal_of(words, &literals[0]);
            if !query_literal.positive {
                return None;
            }
            statements.push(Statement::Query(query_literal.atom));
            statement_confidence.push(confidence);
            return Some(Program { atoms: atom_table.atoms, statements, statement_confidence, dropped });
        } else if (marker_tags == [Tag::If] || marker_tags == [Tag::If, Tag::Then]) && literals.len() == 2 && markers[0].1 < 2 {
            let body_index = markers[0].1;
            let body = atom_table.literal_of(words, &literals[body_index]);
            let head = atom_table.literal_of(words, &literals[1 - body_index]);
            statements.push(Statement::Rule { body, head });
        } else if partial && !is_query {
            dropped += 1;
            continue;
        } else {
            return None;
        }
        statement_confidence.push(confidence);
    }
    None
}
