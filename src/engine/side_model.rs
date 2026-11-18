use crate::engine::items::{Field, Item};
use crate::engine::probes::read_f32_vec;
use crate::engine::side_channel::{TAGS, Tag};
use crate::error::{Error, Result};
use crate::ops::linear;
use crate::weights::Matrix;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

/// Between the two copies of the side model's text (`engine_side.ECHO_SEPARATOR`).
pub const ECHO_SEPARATOR: &str = "\n\n";

/// `side.json`, written by `items/engine_side.py`.
#[derive(Debug, Deserialize)]
pub struct SideConfig {
    pub side_model_dir: String,
    pub trained_layers: usize,
    pub tags: Vec<String>,
}

/// One word of the echo's second copy, as `engine_side.side_readings` without the identity key.
/// `field` and `end` locate it in the item, so it maps onto the same word of the main prompt.
#[derive(Debug, Serialize, Deserialize)]
pub struct SideWord {
    pub field: Option<Field>,
    pub end: Option<usize>,
    pub text: String,
    pub tag: Tag,
    pub confidence: f32,
}

/// The side model's input, context and question twice (`engine_side.echo_words`), and where the second
/// copy starts. Every word is read on the second copy, so it has seen its whole sentence.
pub fn echo_text(item: &Item) -> (String, usize) {
    let plain_text = format!("{}\n{}", item.context, item.question);
    let copy_start = plain_text.len() + ECHO_SEPARATOR.len();
    (format!("{plain_text}{ECHO_SEPARATOR}{plain_text}"), copy_start)
}

/// The fine-tuned final norm and the tag head, on the host: one row per word.
pub struct SideTagHead {
    pub final_norm: Vec<f32>,
    pub weights: Matrix, // 8 x hidden_size
    pub bias: Vec<f32>,
    pub eps: f32,
}

impl SideTagHead {
    pub fn load(config: &SideConfig, tables: &SafeTensors, hidden_size: usize, eps: f32) -> Result<Self> {
        let tag_names: Vec<String> = TAGS.iter().map(|tag| format!("{tag:?}")).collect();
        if config.tags != tag_names {
            return Err(Error::Shape(format!("side tags {:?}, want {tag_names:?}", config.tags)));
        }
        Ok(SideTagHead {
            final_norm: read_f32_vec(tables, "backbone.norm.weight", &[hidden_size])?,
            weights: Matrix { rows: TAGS.len(), cols: hidden_size, data: read_f32_vec(tables, "tag_head.weight", &[TAGS.len(), hidden_size])? },
            bias: read_f32_vec(tables, "tag_head.bias", &[TAGS.len()])?,
            eps,
        })
    }

    /// Most likely tag and its probability, from a word's last-token residual after the last layer
    /// (before the final norm).
    pub fn tag(&self, residual_row: &[f32]) -> (Tag, f32) {
        let mean_square = residual_row.iter().map(|value| value * value).sum::<f32>() / residual_row.len() as f32;
        let inverse_rms = 1.0 / (mean_square + self.eps).sqrt();
        let normed_row: Vec<f32> = (0..residual_row.len()).map(|index| residual_row[index] * inverse_rms * self.final_norm[index]).collect();
        let mut logits = vec![0.0; TAGS.len()];
        linear(&mut logits, &self.weights, Some(self.bias.as_slice()), &normed_row);
        let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let total: f32 = logits.iter().map(|logit| (logit - max_logit).exp()).sum();
        let mut best_tag_index = 0;
        for tag_index in 1..logits.len() {
            if logits[tag_index] > logits[best_tag_index] {
                best_tag_index = tag_index;
            }
        }
        (TAGS[best_tag_index], 1.0 / total) // the best tag's logit is max_logit
    }
}
