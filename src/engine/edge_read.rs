use crate::engine::items::Field;
use crate::engine::passes::PromptPass;
use crate::engine::program::{Fact, Literal, Program, Query, Rule, Scope};
use crate::engine::words::Word;
use crate::error::Result;
use crate::weights::read_f32_vec;
use half::bf16;
use memmap2::Mmap;
use safetensors::SafeTensors;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::Path;

/// What a word is (the class order of the kind head).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind { Pred, Const, Other }

/// What a predicate mention is in its statement (the class order of the role head).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role { Premise, Conclusion, Fact, Query }

const KINDS: [Kind; 3] = [Kind::Pred, Kind::Const, Kind::Other];
const ROLES: [Role; 4] = [Role::Premise, Role::Conclusion, Role::Fact, Role::Query];

/// One linear probe: `weight` [classes, inputs] row-major, `bias` [classes].
pub struct LinearHead { weight: Vec<f32>, bias: Vec<f32>, inputs: usize }

impl LinearHead {
    fn read_tables(tables: &SafeTensors, head_name: &str, classes: usize, inputs: usize) -> Result<Self> {
        Ok(Self {
            weight: read_f32_vec(tables, &format!("{head_name}.weight"), &[classes, inputs])?,
            bias: read_f32_vec(tables, &format!("{head_name}.bias"), &[classes])?,
            inputs,
        })
    }

    pub fn logits(&self, input: &[f32]) -> Vec<f32> {
        (0..self.bias.len()).map(|class| {
            let class_weights = &self.weight[class * self.inputs..(class + 1) * self.inputs];
            self.bias[class] + class_weights.iter().zip(input).map(|(weight, value)| weight * value).sum::<f32>()
        }).collect()
    }

    /// Argmax; the first maximum wins ties, as torch.
    pub fn class(&self, input: &[f32]) -> usize {
        let logits = self.logits(input);
        (1..logits.len()).fold(0, |best_class, class| if logits[class] > logits[best_class] { class } else { best_class })
    }
}

#[derive(Deserialize)]
struct Thresholds {
    #[serde(rename = "Pred")]
    pred: f32,
    #[serde(rename = "Const")]
    constant: f32,
}

#[derive(Deserialize)]
struct Manifest { read_layer: usize, identity_heads: Vec<(usize, usize)>, thresholds: Thresholds, source_sha256: String }

/// The exported probes of `edge_read.py` and the identity heads with their thresholds.
pub struct EdgeRead {
    pub read_layer: usize,
    /// (layer, head) pairs whose mean attention is the identity score
    pub identity_heads: Vec<(usize, usize)>,
    pub pred_threshold: f32,
    pub const_threshold: f32,
    pub source_sha256: String,
    pub kind: LinearHead,
    pub boundary: LinearHead,
    pub role: LinearHead,
    pub sign: LinearHead,
    pub scope: LinearHead,
}

/// One join-or-new decision of `edge_read.attention_ids`: best summed score over earlier IDs (None for the first word).
#[derive(Clone, Copy, Debug)]
pub struct IdentityDecision { pub word: usize, pub kind: Kind, pub best_score: Option<f32>, pub id: usize }

pub struct Reading {
    /// None outside both fields
    pub kinds: Vec<Option<Kind>>,
    /// Some in the context only
    pub boundaries: Vec<Option<bool>>,
    /// Pred words first, then Const words
    pub identity: Vec<IdentityDecision>,
    /// None without predicate words, or without one in the question
    pub program: Option<Program>,
}

/// Per word, the word closing its statement: the first boundary at or after it in the context (else the last context
/// word), the question's last word in the question; as `edge_read.statement_ends`.
pub fn statement_ends(words: &[Word], boundaries: &[Option<bool>]) -> Vec<Option<usize>> {
    let words_in = |field: Field| (0..words.len()).filter(|&word_index| words[word_index].field == Some(field)).collect::<Vec<_>>();
    let (context_words, question_words) = (words_in(Field::Context), words_in(Field::Question));
    let mut ends = vec![None; words.len()];
    let mut next_end = context_words.last().copied();
    for &word_index in context_words.iter().rev() {
        if boundaries[word_index] == Some(true) {
            next_end = Some(word_index);
        }
        ends[word_index] = next_end;
    }
    for &word_index in &question_words {
        ends[word_index] = question_words.last().copied();
    }
    ends
}

/// The mention's row, its statement's closing row and their product (`edge_read.closed_statement_inputs`).
pub fn closed_statement_input(mention_row: &[f32], closing_row: &[f32]) -> Vec<f32> {
    let product: Vec<f32> = (0..mention_row.len()).map(|index| mention_row[index] * closing_row[index]).collect();
    [mention_row, closing_row, &product].concat()
}

impl EdgeRead {
    /// Reads `edge-read.json` and `edge-read.safetensors` of the export directory.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let manifest: Manifest = serde_json::from_slice(&std::fs::read(dir.join("edge-read.json"))?)?;
        let table_file = unsafe { Mmap::map(&File::open(dir.join("edge-read.safetensors"))?)? };
        let tables = SafeTensors::deserialize(&table_file)?;
        let hidden_size = tables.tensor("kind.weight")?.shape()[1];
        let (word_inputs, mention_inputs) = (hidden_size, 3 * hidden_size);
        Ok(Self {
            read_layer: manifest.read_layer,
            identity_heads: manifest.identity_heads,
            pred_threshold: manifest.thresholds.pred,
            const_threshold: manifest.thresholds.constant,
            source_sha256: manifest.source_sha256,
            kind: LinearHead::read_tables(&tables, "kind", KINDS.len(), word_inputs)?,
            boundary: LinearHead::read_tables(&tables, "boundary", 2, word_inputs)?,
            role: LinearHead::read_tables(&tables, "role", ROLES.len(), mention_inputs)?,
            sign: LinearHead::read_tables(&tables, "sign", 2, mention_inputs)?,
            scope: LinearHead::read_tables(&tables, "scope", 2, mention_inputs)?,
        })
    }

    /// Sorted layers of the identity heads, what the prompt pass captures.
    pub fn identity_layers(&self) -> Vec<usize> {
        let mut layers: Vec<usize> = self.identity_heads.iter().map(|&(layer, _)| layer).collect();
        layers.sort();
        layers.dedup();
        layers
    }

    /// The word's last-token row after the read layer, divided by its RMS (`engine_probes.normalized`).
    pub fn word_row(&self, pass: &PromptPass, word: &Word) -> Vec<f32> {
        let hidden_size = pass.hidden_size;
        let row = &pass.layer_output(self.read_layer)[word.last_token * hidden_size..(word.last_token + 1) * hidden_size];
        let root_mean_square = (row.iter().map(|value| value * value).sum::<f32>() / hidden_size as f32).sqrt();
        row.iter().map(|value| value / root_mean_square).collect()
    }

    /// Mean over the identity heads of the attention from `later_word`'s last token, summed over each earlier word's
    /// tokens (`edge_read.identity_scores`). A head's attention is the softmax over keys 0..=query token, from BF16 bits.
    fn identity_scores(&self, pass: &PromptPass, words: &[Word], later_word: usize, earlier_words: &[usize]) -> Vec<f32> {
        let query_token = words[later_word].last_token;
        let (query_width, key_width) = (pass.queries[0].len() / pass.positions(), pass.keys[0].len() / pass.positions());
        let mut scores = vec![0.0; earlier_words.len()];
        for &(layer, head) in &self.identity_heads {
            let layer_index = pass.identity_layers.iter().position(|&captured| captured == layer).expect("identity layer in the read pass");
            let query = &pass.queries[layer_index][query_token * query_width + head * pass.head_dim..][..pass.head_dim];
            let key_offset = (head / pass.group_size) * pass.head_dim;
            let mut probabilities: Vec<f32> = (0..=query_token).map(|key_token| {
                let key = &pass.keys[layer_index][key_token * key_width + key_offset..][..pass.head_dim];
                let dot: f32 = (0..pass.head_dim).map(|dim| bf16::from_bits(query[dim]).to_f32() * bf16::from_bits(key[dim]).to_f32()).sum();
                dot / (pass.head_dim as f32).sqrt()
            }).collect();
            let largest = probabilities.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.0;
            for probability in &mut probabilities {
                *probability = (*probability - largest).exp();
                total += *probability;
            }
            for position in 0..earlier_words.len() {
                let earlier = &words[earlier_words[position]];
                scores[position] += probabilities[earlier.first_token..=earlier.last_token].iter().sum::<f32>() / total;
            }
        }
        scores.iter().map(|score| score / self.identity_heads.len() as f32).collect()
    }

    /// Greedy left to right (`edge_read.attention_ids`): join the earlier ID with the largest summed score if it clears
    /// `threshold` (strict), else start a new ID. Returns the ID per word, and the decisions with their scores.
    fn attention_ids(&self, pass: &PromptPass, words: &[Word], word_indices: &[usize], threshold: f32, kind: Kind)
        -> (HashMap<usize, usize>, Vec<IdentityDecision>) {
        let (mut ids, mut decisions, mut id_count) = (HashMap::new(), Vec::new(), 0);
        for position in 0..word_indices.len() {
            let word = word_indices[position];
            let mut best_score = None;
            let mut joined = None;
            if position > 0 {
                let scores = self.identity_scores(pass, words, word, &word_indices[..position]);
                let mut totals = vec![0.0; id_count];
                for earlier in 0..position {
                    totals[ids[&word_indices[earlier]]] += scores[earlier];
                }
                let best_id = (1..id_count).fold(0, |best, id| if totals[id] > totals[best] { id } else { best });
                best_score = Some(totals[best_id]);
                joined = (totals[best_id] > threshold).then_some(best_id);
            }
            let id = joined.unwrap_or(id_count);
            id_count = id_count.max(id + 1);
            ids.insert(word, id);
            decisions.push(IdentityDecision { word, kind, best_score, id });
        }
        (ids, decisions)
    }

    /// The kinds, boundaries, identities and program read off one prompt (`edge_read.read_program`, `gold_read=False`).
    pub fn read(&self, words: &[Word], pass: &PromptPass) -> Reading {
        let word_rows: Vec<Vec<f32>> = words.iter().map(|word| self.word_row(pass, word)).collect();
        let kinds: Vec<Option<Kind>> = (0..words.len())
            .map(|word_index| words[word_index].field.map(|_| KINDS[self.kind.class(&word_rows[word_index])])).collect();
        let boundaries: Vec<Option<bool>> = (0..words.len())
            .map(|word_index| (words[word_index].field == Some(Field::Context)).then(|| self.boundary.class(&word_rows[word_index]) == 1)).collect();
        let words_of = |kind: Kind| (0..words.len()).filter(|&word_index| kinds[word_index] == Some(kind)).collect::<Vec<_>>();
        let (pred_words, const_words) = (words_of(Kind::Pred), words_of(Kind::Const));
        let (predicate_of_word, mut identity) = self.attention_ids(pass, words, &pred_words, self.pred_threshold, Kind::Pred);
        let (entity_of_const, const_decisions) = self.attention_ids(pass, words, &const_words, self.const_threshold, Kind::Const);
        identity.extend(const_decisions);
        let program = self.assemble(words, &boundaries, &word_rows, &pred_words, &const_words, predicate_of_word, &entity_of_const);
        Reading { kinds, boundaries, identity, program }
    }

    /// Facts, rules and the query from the read mentions, one group per closing boundary.
    fn assemble(&self, words: &[Word], boundaries: &[Option<bool>], word_rows: &[Vec<f32>], pred_words: &[usize], const_words: &[usize],
                predicate_of_word: HashMap<usize, usize>, entity_of_const: &HashMap<usize, usize>) -> Option<Program> {
        let ends = statement_ends(words, boundaries);
        let mention_inputs: HashMap<usize, Vec<f32>> = pred_words.iter()
            .map(|&word| (word, closed_statement_input(&word_rows[word], &word_rows[ends[word].expect("a Pred word is in a field")]))).collect();
        let role_of = |word: usize| ROLES[self.role.class(&mention_inputs[&word])];
        let literal_of = |word: usize| Literal { predicate: predicate_of_word[&word], positive: self.sign.class(&mention_inputs[&word]) == 0 };
        let entity_of = |word: usize| const_words.iter().rev()
            .find(|&&const_word| const_word < word && words[const_word].field == words[word].field).map(|const_word| entity_of_const[const_word]);

        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &word in pred_words {
            if words[word].field == Some(Field::Context) {
                groups.entry(ends[word].expect("a context word has an end")).or_default().push(word);
            }
        }
        let (mut facts, mut rules, mut dropped) = (Vec::new(), Vec::new(), 0);
        for (group_end, group) in &groups {
            let group_with = |role: Role| group.iter().copied().filter(|&word| role_of(word) == role).collect::<Vec<_>>();
            let (premises, conclusions, fact_words) = (group_with(Role::Premise), group_with(Role::Conclusion), group_with(Role::Fact));
            if !premises.is_empty() && !conclusions.is_empty() {
                let scope_all_total: f32 = group.iter().map(|word| softmax_second(&self.scope.logits(&mention_inputs[word]))).sum();
                let scope = if scope_all_total / group.len() as f32 > 0.5 { Scope::All } else { Scope::Entity };
                for &conclusion in &conclusions {
                    rules.push(Rule {
                        body: premises.iter().map(|&word| literal_of(word)).collect(),
                        head: literal_of(conclusion),
                        scope,
                        entity: if scope == Scope::All { None } else { entity_of(conclusion) },
                        words: group.clone(),
                        end: *group_end,
                    });
                }
            } else if !fact_words.is_empty() && fact_words.len() == group.len() {
                for &word in &fact_words {
                    facts.push(Fact { entity: entity_of(word), literal: literal_of(word), words: vec![word], end: *group_end });
                }
            } else {
                dropped += 1;
            }
        }
        let query_word = pred_words.iter().rev().copied().find(|&word| words[word].field == Some(Field::Question))?;
        let query = Query { entity: entity_of(query_word), predicate: predicate_of_word[&query_word], positive: literal_of(query_word).positive };
        Some(Program { facts, rules, query, query_word, predicate_of_word: predicate_of_word.clone(), const_words: const_words.to_vec(), dropped })
    }
}

/// Probability of class 1 under the softmax of two logits.
fn softmax_second(logits: &[f32]) -> f32 {
    let largest = logits[0].max(logits[1]);
    let (first, second) = ((logits[0] - largest).exp(), (logits[1] - largest).exp());
    second / (first + second)
}
