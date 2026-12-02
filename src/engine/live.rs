//! Live point cuts (paper: Checking the choice live, without labels). At each answer the session asks `LiveCuts` for
//! a decision: with probability epsilon one block the mask shows is cut, drawn uniformly, so block b is cut with the
//! known probability pi_b = epsilon / (visible blocks). The session runs the answer with and without the cut and logs a
//! `LiveEvent`: the board-follow margin (log-probability margin of the board's own verdict, no label needed), and for a
//! cut its drop. `items/live_check.py` turns the log into Horvitz-Thompson utilities, the transfer flag and the
//! forward-chained blind bound.
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use serde::{Deserialize, Serialize};
use crate::error::Result;

pub const LIVE_EPSILON: f64 = 0.01;

/// One cut decision of one answer.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct LiveCut {
    /// (layer, head, row type) major to minor, as `by_block` of board mining
    pub block: usize,
    pub probability: f64,
    /// follow margin with the block cut
    pub cut_margin: f32,
}

/// One line of the live log, written for every answer the board decides.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct LiveEvent {
    pub decision: u64,
    /// the use trie's factors of this answer (source, distance, kind; the neighbourhood comes from `text`)
    pub factors: BTreeMap<String, String>,
    pub text: String,
    pub board_verdict: usize,
    pub follow_margin: f32,
    pub cut: Option<LiveCut>,
}

/// The cut sampler, seeded so a session can be replayed.
pub struct LiveCuts {
    pub epsilon: f64,
    rng_state: u64,
    decision: u64,
}

impl LiveCuts {
    pub fn new(epsilon: f64, seed: u64) -> Self {
        LiveCuts { epsilon, rng_state: seed, decision: 0 }
    }

    /// SplitMix64, uniform in [0, 1).
    fn next_uniform(&mut self) -> f64 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.rng_state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^= mixed >> 31;
        (mixed >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The next decision's number and, with probability epsilon, a block to cut among those `words` show, with its
    /// cut probability. Independent of the traffic, as the unbiased estimate needs.
    pub fn draw(&mut self, words: &[u32], row_type_count: usize) -> (u64, Option<(usize, f64)>) {
        let decision = self.decision;
        self.decision += 1;
        let visible: Vec<usize> = (0..words.len() * row_type_count)
            .filter(|&block| (words[block / row_type_count] >> (block % row_type_count)) & 1 != 0)
            .collect();
        if visible.is_empty() || self.next_uniform() >= self.epsilon {
            return (decision, None);
        }
        let chosen = ((self.next_uniform() * visible.len() as f64) as usize).min(visible.len() - 1);
        (decision, Some((visible[chosen], self.epsilon / visible.len() as f64)))
    }
}

/// `words` with one block's bit cleared.
pub fn cut_words(words: &[u32], block: usize, row_type_count: usize) -> Vec<u32> {
    let mut cut = words.to_vec();
    cut[block / row_type_count] &= !(1 << (block % row_type_count));
    cut
}

/// Log-probability margin of `verdict` over the best other answer token.
pub fn follow_margin(logits: &[f32; 3], verdict: usize) -> f32 {
    let best_other = (0..3).filter(|&other| other != verdict).map(|other| logits[other]).fold(f32::MIN, f32::max);
    logits[verdict] - best_other
}

pub fn append_event(log_path: &Path, event: &LiveEvent) -> Result<()> {
    let mut log_file = std::fs::OpenOptions::new().create(true).append(true).open(log_path)?;
    writeln!(log_file, "{}", serde_json::to_string(event)?)?;
    Ok(())
}
