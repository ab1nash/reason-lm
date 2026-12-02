//! The host side of the KV slots (design/LLD.md): which prefix rows address an atom, the features taken from them,
//! the adapter that turns features and a truth into two residual rows, and the plan of the whole board.
use crate::engine::passes::PromptPass;
use crate::engine::program::{AtomKey, Program, Scope};
use crate::engine::solver::{BoardAtom, Truth};
use crate::engine::words::Word;
use crate::error::{Error, Result};
use crate::weights::read_f32_vec;
use safetensors::SafeTensors;
use serde::Deserialize;
use std::collections::BTreeSet;
use std::path::Path;

/// At most this many atoms are written, as `export_engine.MAX_BOARD_SLOTS`.
pub const MAX_BOARD_SLOTS: usize = 15;
/// Rows per slot and input kinds (own, closing, linked rows) of the adapter, `kv_slot_adapter.SLOT_ROWS` and `INPUT_KINDS`.
pub const SLOT_ROWS: usize = 2;
pub const INPUT_KINDS: usize = 3;
/// The adapter's verdict rows, in `kv_slot_adapter.VERDICT_TRUTHS` order ("T", "F", "U").
const VERDICTS: [Truth; 3] = [Truth::True, Truth::False, Truth::Unknown];

#[cfg(feature = "gpu")]
const _: () = assert!(SLOT_ROWS == crate::gpu::board::SLOT_ROWS && MAX_BOARD_SLOTS * SLOT_ROWS <= crate::gpu::board::MAX_BOARD_ROWS);

/// The three row sets of an atom in the prefix tokens, sorted and without repeats.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct AddressRows { pub own: Vec<usize>, pub closing: Vec<usize>, pub linked: Vec<usize> }

impl AddressRows {
    /// A slot needs all three sets.
    pub fn is_complete(&self) -> bool {
        !self.own.is_empty() && !self.closing.is_empty() && !self.linked.is_empty()
    }
}

/// A fact or a rule as the address reads it.
struct Statement<'program> { scope: Option<Scope>, entity: Option<usize>, words: &'program [usize], end: usize }

/// Token rows overlapping the byte span [start, end): `kv_slot_sources.span_rows`.
pub fn span_rows(offsets: &[(usize, usize)], start: usize, end: usize) -> Vec<usize> {
    (0..offsets.len()).filter(|&row| offsets[row].0 < end && offsets[row].1 > start).collect()
}

/// The rows addressing `atom` in the prefix tokens, `offsets` being their byte spans in the prompt:
/// `kv_slot_engine.read_address_rows`. A fact has no scope, so it applies by its entity only.
pub fn address_rows(program: &Program, words: &[Word], prefix_offsets: &[(usize, usize)], atom: AtomKey) -> AddressRows {
    let word_rows = |word_index: usize| span_rows(prefix_offsets, words[word_index].start, words[word_index].end);
    let facts = program.facts.iter().map(|fact| Statement { scope: None, entity: fact.entity, words: &fact.words, end: fact.end });
    let rules = program.rules.iter().map(|rule| Statement { scope: Some(rule.scope), entity: rule.entity, words: &rule.words, end: rule.end });
    let applying: Vec<Statement> = facts.chain(rules)
        .filter(|statement| statement.scope == Some(Scope::All) || statement.entity == Some(atom.entity)).collect();

    let (mut own, mut closing, mut linked) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for statement in &applying {
        let own_words: Vec<usize> = statement.words.iter().copied().filter(|word| program.predicate_of_word[word] == atom.predicate).collect();
        for &own_word in &own_words {
            own.extend(word_rows(own_word));
            let name_word = program.const_words.iter().copied().filter(|&const_word| const_word < own_word).last();
            if let (Some(name_word), false) = (name_word, statement.scope == Some(Scope::All)) {
                own.extend(word_rows(name_word));
            }
        }
        if !own_words.is_empty() {
            closing.extend(word_rows(statement.end).last());
        }
    }

    let mut linked_predicates = BTreeSet::from([atom.predicate]);
    let mut grew = true;
    while grew {
        grew = false;
        for rule in program.rules.iter().filter(|rule| rule.scope == Scope::All || rule.entity == Some(atom.entity)) {
            let rule_predicates: BTreeSet<usize> = rule.body.iter().map(|literal| literal.predicate).chain([rule.head.predicate]).collect();
            if !rule_predicates.is_disjoint(&linked_predicates) && !rule_predicates.is_subset(&linked_predicates) {
                linked_predicates.extend(rule_predicates);
                grew = true;
            }
        }
    }
    for statement in &applying {
        if statement.words.iter().any(|word| linked_predicates.contains(&program.predicate_of_word[word])) {
            linked.extend(word_rows(statement.end).last());
        }
    }
    AddressRows { own: own.into_iter().collect(), closing: closing.into_iter().collect(), linked: linked.into_iter().collect() }
}

/// Per layer, the means of the residual rows entering it over the own, closing and linked rows: [layers, 3, hidden],
/// as `kv_slot_adapter.atom_features`.
pub fn atom_features(pass: &PromptPass, rows: &AddressRows, hidden_size: usize) -> Vec<f32> {
    let mut features = Vec::with_capacity(pass.layer_inputs.len() * INPUT_KINDS * hidden_size);
    for layer_rows in &pass.layer_inputs {
        for kind_rows in [&rows.own, &rows.closing, &rows.linked] {
            for hidden_index in 0..hidden_size {
                let total: f32 = kind_rows.iter().map(|&row| layer_rows[row * hidden_size + hidden_index]).sum();
                features.push(total / kind_rows.len() as f32);
            }
        }
    }
    features
}

/// `slot-adapter.json` of `items/export_engine.write_slot_adapter`.
#[derive(Deserialize)]
struct AdapterManifest { layers: usize, slot_rows: usize, input_kinds: usize, rank: usize, verdicts: Vec<String>, max_board_slots: usize, source_sha256: String }

/// `kv_slot_adapter.SlotAdapter`: features and a truth to the residual rows of one slot.
pub struct SlotAdapter {
    /// hash of the Python adapter file the tables were exported from
    pub source_sha256: String,
    pub layer_count: usize,
    pub hidden_size: usize,
    rank: usize,
    mix: Vec<f32>,          // [layers, slot rows, kinds]
    down: Vec<f32>,         // [layers, slot rows, kinds * hidden, rank]
    up: Vec<f32>,           // [layers, slot rows, rank, hidden]
    verdict_rows: Vec<f32>, // [layers, slot rows, verdicts, hidden]
    input_scale: Vec<f32>,  // [layers, kinds]
}

impl SlotAdapter {
    pub fn from_dir(adapter_dir: &Path) -> Result<Self> {
        let manifest: AdapterManifest = serde_json::from_slice(&std::fs::read(adapter_dir.join("slot-adapter.json"))?)?;
        if manifest.slot_rows != SLOT_ROWS || manifest.input_kinds != INPUT_KINDS || manifest.verdicts != ["T", "F", "U"]
            || manifest.max_board_slots != MAX_BOARD_SLOTS {
            return Err(Error::BadHeader("slot-adapter.json does not match the slot layout".into()));
        }
        let table_bytes = std::fs::read(adapter_dir.join("slot-adapter.safetensors"))?;
        let tables = SafeTensors::deserialize(&table_bytes)?;
        let (layer_count, rank, hidden_size) = (manifest.layers, manifest.rank, tables.tensor("up")?.shape()[3]);
        Ok(SlotAdapter {
            source_sha256: manifest.source_sha256, layer_count, hidden_size, rank,
            mix: read_f32_vec(&tables, "mix", &[layer_count, SLOT_ROWS, INPUT_KINDS])?,
            down: read_f32_vec(&tables, "down", &[layer_count, SLOT_ROWS, INPUT_KINDS * hidden_size, rank])?,
            up: read_f32_vec(&tables, "up", &[layer_count, SLOT_ROWS, rank, hidden_size])?,
            verdict_rows: read_f32_vec(&tables, "verdict_rows", &[layer_count, SLOT_ROWS, VERDICTS.len(), hidden_size])?,
            input_scale: read_f32_vec(&tables, "input_scale", &[layer_count, INPUT_KINDS])?,
        })
    }

    /// The two residual rows [2, hidden] a slot writes at one layer, from that layer's features [3, hidden]. Layers are
    /// independent. An atom that comes out Both has no slot.
    pub fn layer_rows(&self, layer_index: usize, layer_features: &[f32], truth: Truth) -> Result<Vec<f32>> {
        let verdict_index = VERDICTS.iter().position(|&verdict| verdict == truth)
            .ok_or_else(|| Error::Unsupported("an atom that is both true and false gets no slot".into()))?;
        let hidden_size = self.hidden_size;
        let scaled_features: Vec<f32> = (0..INPUT_KINDS * hidden_size)
            .map(|feature_index| layer_features[feature_index] / self.input_scale[layer_index * INPUT_KINDS + feature_index / hidden_size])
            .collect();
        let mut rows = Vec::with_capacity(SLOT_ROWS * hidden_size);
        for slot_row in 0..SLOT_ROWS {
            let layer_row = layer_index * SLOT_ROWS + slot_row;
            let mut low_rank = vec![0.0f32; self.rank];
            for feature_index in 0..INPUT_KINDS * hidden_size {
                let down_row = &self.down[(layer_row * INPUT_KINDS * hidden_size + feature_index) * self.rank..][..self.rank];
                for rank_index in 0..self.rank {
                    low_rank[rank_index] += scaled_features[feature_index] * down_row[rank_index];
                }
            }
            let verdict_row = &self.verdict_rows[(layer_row * VERDICTS.len() + verdict_index) * hidden_size..][..hidden_size];
            for hidden_index in 0..hidden_size {
                let mut value = verdict_row[hidden_index];
                for kind in 0..INPUT_KINDS {
                    value += self.mix[layer_row * INPUT_KINDS + kind] * layer_features[kind * hidden_size + hidden_index];
                }
                for rank_index in 0..self.rank {
                    value += low_rank[rank_index] * self.up[(layer_row * self.rank + rank_index) * hidden_size + hidden_index];
                }
                rows.push(value);
            }
        }
        Ok(rows)
    }

    /// The slot's rows [layers, 2, hidden] from its features [layers, 3, hidden].
    pub fn slot_rows(&self, features: &[f32], truth: Truth) -> Result<Vec<f32>> {
        let layer_width = INPUT_KINDS * self.hidden_size;
        let mut rows = Vec::with_capacity(self.layer_count * SLOT_ROWS * self.hidden_size);
        for layer_index in 0..self.layer_count {
            rows.extend(self.layer_rows(layer_index, &features[layer_index * layer_width..][..layer_width], truth)?);
        }
        Ok(rows)
    }
}

/// The atoms to write, in board order, and how many complete ones the cap left out.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BoardPlan { pub slots: Vec<(BoardAtom, AddressRows)>, pub overflow: usize }

/// The board's slots: atoms whose three row sets are not all there are skipped, the first `MAX_BOARD_SLOTS` complete ones
/// kept (the query atom comes first in `board_atoms`): the loop of `export_engine.fixture_line`.
pub fn plan_board(program: &Program, board_atoms: &[BoardAtom], words: &[Word], prefix_offsets: &[(usize, usize)]) -> BoardPlan {
    let mut plan = BoardPlan { slots: Vec::new(), overflow: 0 };
    for &board_atom in board_atoms {
        let rows = address_rows(program, words, prefix_offsets, board_atom.atom);
        if !rows.is_complete() {
            continue;
        }
        if plan.slots.len() < MAX_BOARD_SLOTS {
            plan.slots.push((board_atom, rows));
        } else {
            plan.overflow += 1;
        }
    }
    plan
}

/// Each slot's rows [layers, 2, hidden] stacked layer-major, [layers, slots * 2, hidden]: what `SlotBoard::write` takes.
pub fn stack_slot_rows(slot_rows: &[Vec<f32>], layer_count: usize) -> Vec<f32> {
    let mut stacked = Vec::new();
    for layer_index in 0..layer_count {
        for rows in slot_rows {
            let layer_width = rows.len() / layer_count;
            stacked.extend_from_slice(&rows[layer_index * layer_width..][..layer_width]);
        }
    }
    stacked
}
