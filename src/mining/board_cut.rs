//! Board mining (paper: Utility): per item, how much each (layer, head, row type) block's view of the board moves the
//! answer. The engine builds the item's board; a cut clears one block's visibility bit, the rest of the current mask
//! held fixed, and the question rows run again over the same cache and board. Three samples per item:
//!   right       the solver's board (its query slot agrees with the gold label); target: the gold label
//!   wrong atom  the board without the query slot; target: the plain model's answer (the other slots must not move it)
//!   flipped     the query slot with the opposite truth (True and False only); target: the flipped verdict
//! A block's utility on a sample is the drop in the target's margin when it is cut, so positive = the block helps the
//! wanted behaviour on every kind; `by_block` is the mean over the samples. The question rows are the only query rows,
//! all of type question, so only those blocks are measured; the other row types stay 0.
use std::collections::BTreeMap;
use serde::Serialize;
use crate::engine::items::Item;
use crate::engine::run::Engine;
use crate::engine::slots::stack_slot_rows;
use crate::engine::solver::Truth;
use crate::error::{Error, Result};
use crate::gpu::board::{ROW_PROMPT, ROW_QUESTION, ROW_TYPE_COUNT};

const VERDICTS: [&str; 3] = ["True", "False", "Unknown"];
/// The strongest blocks whose pairs are cut together, to measure the interaction residual (additivity).
pub const PAIR_BLOCKS: usize = 6;

#[derive(Serialize)]
pub struct BoardSample {
    pub kind: &'static str,
    pub target: usize,
    pub board_margin: f32,
    pub plain_margin: f32,
}

/// One line of `board_mine`, what `items/mask_select.py` reads as utility.
#[derive(Serialize)]
pub struct BoardUtility {
    pub id: String,
    /// the prompt, for the SimHash neighbourhood
    pub text: String,
    pub factors: BTreeMap<String, String>,
    pub samples: Vec<BoardSample>,
    /// [layers * heads * row types], (layer, head, row type) major to minor: mean drop of the target's margin
    pub by_block: Vec<f32>,
    /// (block, block, joint drop minus the two single drops), mean over the samples
    pub pair_residuals: Vec<(usize, usize, f32)>,
}

fn verdict_index(truth: Truth) -> Option<usize> {
    match truth {
        Truth::True => Some(0),
        Truth::False => Some(1),
        Truth::Unknown => Some(2),
        Truth::Both => None,
    }
}

/// Log-probability margin of `target` over the best other verdict.
fn margin(logits: &[f32; 3], target: usize) -> f32 {
    let best_other = (0..3).filter(|&verdict| verdict != target).map(|verdict| logits[verdict]).fold(f32::MIN, f32::max);
    logits[target] - best_other
}

/// The question rows again after the prefix, over the board already written; the answer logits.
fn question_logits(engine: &mut Engine, prefix_length: usize, question_ids: &[u32]) -> Result<[f32; 3]> {
    engine.state.position = prefix_length;
    engine.state.position_offset = 1;
    engine.model.prefill(engine.kernels, engine.stream, &mut engine.state, &mut engine.scratch, question_ids)?;
    engine.answer_logits()
}

/// Target margin with the given visibility words.
fn margin_with(engine: &mut Engine, words: &[u32], prefix_length: usize, question_ids: &[u32], target: usize) -> Result<f32> {
    engine.state.board.set_visibility(engine.stream, words)?;
    Ok(margin(&question_logits(engine, prefix_length, question_ids)?, target))
}

/// None when the item has no query slot or the solver's verdict is not the gold label.
pub fn board_utility(engine: &mut Engine, item: &Item) -> Result<Option<BoardUtility>> {
    let (solved, question_ids) = engine.solve_prompt(item)?;
    let label_index = VERDICTS.iter().position(|verdict| *verdict == item.label)
        .ok_or_else(|| Error::Missing(format!("item {}: label {}", item.id, item.label)))?;
    if !solved.query_slot_first || verdict_index(solved.slots[0].truth) != Some(label_index) {
        return Ok(None);
    }
    let plain_logits = engine.answer_logits()?;
    let plain_answer = (0..3).fold(0, |best, verdict| if plain_logits[verdict] > plain_logits[best] { verdict } else { best });
    let (layer_count, head_count) = (engine.model.cfg.num_hidden_layers, engine.model.cfg.num_attention_heads);
    let prefix_length = engine.pass.token_count - question_ids.len();

    let mut boards: Vec<(&'static str, usize, Vec<f32>)> = vec![("right", label_index, stack_slot_rows(&solved.slot_rows, layer_count))];
    if solved.slot_rows.len() > 1 {
        boards.push(("wrong atom", plain_answer, stack_slot_rows(&solved.slot_rows[1..], layer_count)));
    }
    let flipped_truth = match solved.slots[0].truth {
        Truth::True => Some(Truth::False),
        Truth::False => Some(Truth::True),
        _ => None,
    };
    if let Some(flipped_truth) = flipped_truth {
        let mut flipped_rows = solved.slot_rows.clone();
        flipped_rows[0] = engine.adapter.slot_rows(&solved.slot_features[0], flipped_truth)?;
        boards.push(("flipped", verdict_index(flipped_truth).expect("True or False"), stack_slot_rows(&flipped_rows, layer_count)));
    }

    let stream = engine.stream;
    engine.state.board.set_row_types(stream, prefix_length, question_ids.len(), ROW_QUESTION)?;
    let base_words = engine.state.board.visibility.clone();
    let block_of = |layer: usize, head: usize| (layer * head_count + head) * ROW_TYPE_COUNT + ROW_QUESTION as usize;
    let cut_words = |cut_heads: &[usize]| -> Vec<u32> {
        let mut words = base_words.clone();
        for &word_index in cut_heads {
            words[word_index] &= !(1 << ROW_QUESTION);
        }
        words
    };
    let seen_heads: Vec<usize> = (0..layer_count * head_count).filter(|&word_index| (base_words[word_index] >> ROW_QUESTION) & 1 != 0).collect();

    let mut samples = Vec::new();
    let mut by_sample: Vec<Vec<f32>> = Vec::new();
    for (kind, target, board_rows) in &boards {
        engine.state.board.write(engine.model, engine.kernels, stream, &engine.state.rope_table, board_rows, prefix_length)?;
        let board_margin = margin_with(engine, &base_words, prefix_length, &question_ids, *target)?;
        let mut drops = vec![0.0; layer_count * head_count * ROW_TYPE_COUNT];
        for &word_index in &seen_heads {
            let cut_margin = margin_with(engine, &cut_words(&[word_index]), prefix_length, &question_ids, *target)?;
            drops[block_of(word_index / head_count, word_index % head_count)] = board_margin - cut_margin;
        }
        samples.push(BoardSample { kind, target: *target, board_margin, plain_margin: margin(&plain_logits, *target) });
        by_sample.push(drops);
    }
    let sample_count = by_sample.len() as f32;
    let by_block: Vec<f32> = (0..by_sample[0].len()).map(|block| by_sample.iter().map(|drops| drops[block]).sum::<f32>() / sample_count).collect();

    let mut strongest = seen_heads.clone();
    strongest.sort_by(|first, second| {
        let strength = |word_index: &usize| by_block[block_of(word_index / head_count, word_index % head_count)].abs();
        strength(second).total_cmp(&strength(first))
    });
    strongest.truncate(PAIR_BLOCKS);
    let mut pair_residuals = Vec::new();
    for first_position in 0..strongest.len() {
        for second_position in first_position + 1..strongest.len() {
            let (first_head, second_head) = (strongest[first_position], strongest[second_position]);
            let (first_block, second_block) = (block_of(first_head / head_count, first_head % head_count), block_of(second_head / head_count, second_head % head_count));
            let mut residual_sum = 0.0;
            for sample_index in 0..boards.len() {
                let (_, target, board_rows) = &boards[sample_index];
                engine.state.board.write(engine.model, engine.kernels, stream, &engine.state.rope_table, board_rows, prefix_length)?;
                let joint_drop = samples[sample_index].board_margin
                    - margin_with(engine, &cut_words(&[first_head, second_head]), prefix_length, &question_ids, *target)?;
                residual_sum += joint_drop - by_sample[sample_index][first_block] - by_sample[sample_index][second_block];
            }
            pair_residuals.push((first_block, second_block, residual_sum / sample_count));
        }
    }

    engine.state.board.set_visibility(stream, &base_words)?;
    engine.state.board.set_row_types(stream, prefix_length, question_ids.len(), ROW_PROMPT)?;
    engine.state.board.clear(stream)?;
    let factors = BTreeMap::from([("source".to_string(), "prompt".to_string()), ("kind".to_string(), "query".to_string())]);
    Ok(Some(BoardUtility { id: item.id.clone(), text: item.direct_prompt()?, factors, samples, by_block, pair_residuals }))
}
