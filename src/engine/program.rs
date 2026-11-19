use serde::{Deserialize, Deserializer};
use std::collections::{BTreeMap, HashMap};

/// A predicate with its sign, serialized as `[predicate, positive]`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Deserialize)]
pub struct Literal { pub predicate: usize, pub positive: bool }

/// Whether a rule talks about its own entity or about every entity.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope { Entity, All }

#[derive(Clone, PartialEq, Eq, Debug, Deserialize)]
pub struct Fact { pub entity: Option<usize>, pub literal: Literal, pub words: Vec<usize>, pub end: usize }

#[derive(Clone, PartialEq, Eq, Debug, Deserialize)]
pub struct Rule {
    pub body: Vec<Literal>,
    pub head: Literal,
    pub scope: Scope,
    pub entity: Option<usize>,
    pub words: Vec<usize>,
    pub end: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Deserialize)]
pub struct Query { pub entity: Option<usize>, pub predicate: usize, pub positive: bool }

/// The logic program read off the activations (the dict `edge_read.read_program` returns).
#[derive(Clone, PartialEq, Eq, Debug, Deserialize)]
pub struct Program {
    pub facts: Vec<Fact>,
    pub rules: Vec<Rule>,
    pub query: Query,
    pub query_word: usize,
    #[serde(deserialize_with = "read_pairs")]
    pub predicate_of_word: HashMap<usize, usize>,
    pub const_words: Vec<usize>,
    pub dropped: usize,
}

/// One atom: a predicate about an entity.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct AtomKey { pub entity: usize, pub predicate: usize }

fn read_pairs<'de, D: Deserializer<'de>>(deserializer: D) -> Result<HashMap<usize, usize>, D::Error> {
    Ok(Vec::<(usize, usize)>::deserialize(deserializer)?.into_iter().collect())
}

impl Query {
    /// The query's atom, or None when no entity came before the question.
    pub fn atom(&self) -> Option<AtomKey> {
        self.entity.map(|entity| AtomKey { entity, predicate: self.predicate })
    }
}

impl Program {
    /// Atoms with an entity that the program's predicate words and its query name, sorted and without
    /// repeats: `graph_engine.program_mentions` plus the query atom.
    pub fn mentioned_atoms(&self) -> Vec<AtomKey> {
        let mut mention_of_word: BTreeMap<usize, (Option<usize>, usize)> = BTreeMap::new();
        for fact in &self.facts {
            mention_of_word.insert(fact.words[0], (fact.entity, fact.literal.predicate));
        }
        for rule in &self.rules {
            for word in &rule.words {
                mention_of_word.insert(*word, (rule.entity, self.predicate_of_word[word]));
            }
        }
        mention_of_word.insert(self.query_word, (self.query.entity, self.query.predicate));
        let mut atoms: Vec<AtomKey> = mention_of_word.values()
            .filter_map(|&(entity, predicate)| entity.map(|entity| AtomKey { entity, predicate }))
            .chain(self.query.atom())
            .collect();
        atoms.sort();
        atoms.dedup();
        atoms
    }
}
