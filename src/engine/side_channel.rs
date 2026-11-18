use crate::engine::probes::Probes;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum Tag { Const, Pred, Not, If, Then, Query, End, Nil }

// same order as the probe's output rows (TAGS in engine_probes.py)
pub const TAGS: [Tag; 8] = [Tag::Const, Tag::Pred, Tag::Not, Tag::If, Tag::Then, Tag::Query, Tag::End, Tag::Nil];

pub struct Word {
    pub first_token: usize,
    pub last_token: usize,
    // residual after the read layer at the word's last token, divided by its RMS
    pub read_row: Vec<f32>,
    // mean residual after the identity layer over the word's tokens, divided by its RMS
    pub identity_row: Vec<f32>,
    pub tag: Tag,
    pub tag_confidence: f32,
    // Const and Pred words only
    pub identity: Option<usize>,
    pub identity_confidence: f32,
}

// the word whose tokens are still arriving
struct OpenWord {
    word_id: Option<u32>,
    first_token: usize,
    last_token: usize,
    read_row: Vec<f32>,
    identity_row_sum: Vec<f32>,
}

/// Words of the prompt as they close, with their tags and identities.
pub struct SideChannel {
    pub words: Vec<Word>,
    open_word: Option<OpenWord>,
    // one key per ID, the key of the word that started it
    entity_keys: Vec<Vec<f32>>,
    predicate_keys: Vec<Vec<f32>>,
}

/// Row divided by its root mean square (no epsilon, as in engine_probes.normalized).
fn rms_normalized(row: &[f32]) -> Vec<f32> {
    let mean_square = row.iter().map(|value| value * value).sum::<f32>() / row.len() as f32;
    let rms = mean_square.sqrt();
    row.iter().map(|value| value / rms).collect()
}

impl SideChannel {
    pub fn new() -> Self {
        SideChannel { words: Vec::new(), open_word: None, entity_keys: Vec::new(), predicate_keys: Vec::new() }
    }

    /// Takes one token's residuals after `probes.config.read_layer` and `probes.config.identity_layer`.
    /// Returns the index of the word this token closed: a word closes when a token
    /// with a different word ID arrives, as in `engine_probes.prompt_words`.
    pub fn push_token(&mut self, position: usize, word_id: Option<u32>, read_row: &[f32], identity_layer_row: &[f32]) -> Option<usize> {
        if let Some(open_word) = &mut self.open_word {
            if open_word.word_id == word_id {
                open_word.last_token = position;
                open_word.read_row.copy_from_slice(read_row);
                for value_index in 0..identity_layer_row.len() {
                    open_word.identity_row_sum[value_index] += identity_layer_row[value_index];
                }
                return None;
            }
        }
        let closed_word = self.close_open_word();
        self.open_word = Some(OpenWord {
            word_id,
            first_token: position,
            last_token: position,
            read_row: read_row.to_vec(),
            identity_row_sum: identity_layer_row.to_vec(),
        });
        closed_word
    }

    /// Closes the last word once the prompt is over.
    pub fn finish(&mut self) -> Option<usize> {
        self.close_open_word()
    }

    fn close_open_word(&mut self) -> Option<usize> {
        let open_word = self.open_word.take()?;
        let token_count = (open_word.last_token - open_word.first_token + 1) as f32;
        let identity_row_mean: Vec<f32> = open_word.identity_row_sum.iter().map(|value| value / token_count).collect();
        self.words.push(Word {
            first_token: open_word.first_token,
            last_token: open_word.last_token,
            read_row: rms_normalized(&open_word.read_row),
            identity_row: rms_normalized(&identity_row_mean),
            tag: Tag::Nil,
            tag_confidence: 0.0,
            identity: None,
            identity_confidence: 1.0,
        });
        Some(self.words.len() - 1)
    }

    /// Tags a closed word, then identifies it.
    pub fn tag_and_identify(&mut self, word_index: usize, probes: &Probes) {
        self.tag(word_index, probes);
        self.identify(word_index, probes);
    }

    /// The probe's most likely tag and its probability.
    pub fn tag(&mut self, word_index: usize, probes: &Probes) {
        let tag_probabilities = probes.tag.tag_probabilities(&self.words[word_index].read_row);
        let mut best_tag_index = 0;
        for tag_index in 1..tag_probabilities.len() {
            if tag_probabilities[tag_index] > tag_probabilities[best_tag_index] {
                best_tag_index = tag_index;
            }
        }
        let word = &mut self.words[word_index];
        word.tag = TAGS[best_tag_index];
        word.tag_confidence = tag_probabilities[best_tag_index];
    }

    /// For a Const or Pred word (after `tag`, and any retag): joins the best earlier ID of the same kind
    /// above the threshold, or starts a new one (greedy, left to right).
    pub fn identify(&mut self, word_index: usize, probes: &Probes) {
        let word = &mut self.words[word_index];
        let kind_keys = match word.tag {
            Tag::Const => &mut self.entity_keys,
            Tag::Pred => &mut self.predicate_keys,
            _ => return,
        };
        let key = probes.identity.key(&word.identity_row);
        let mut best_identity = None;
        let mut best_probability = 0.0;
        for identity in 0..kind_keys.len() {
            let probability = probes.identity.same_referent_probability(&kind_keys[identity], &key);
            if best_identity.is_none() || probability > best_probability {
                best_identity = Some(identity);
                best_probability = probability;
            }
        }
        if best_identity.is_some() && best_probability > probes.config.same_referent_threshold {
            word.identity = best_identity;
            word.identity_confidence = best_probability;
            return;
        }
        word.identity_confidence = if best_identity.is_some() { 1.0 - best_probability } else { 1.0 };
        word.identity = Some(kind_keys.len());
        kind_keys.push(key);
    }
}
