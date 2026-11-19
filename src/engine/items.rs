use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// One generated item (`items/generate.py`), only the fields the engine reads.
#[derive(Debug, Deserialize)]
pub struct Item {
    pub id: String,
    pub context: String,
    pub question: String,
    /// "True", "False" or "Unknown"
    pub label: String,
    /// where the context splits into separate paragraphs (two-turn items)
    #[serde(default)]
    pub turn_breaks: Vec<usize>,
}

pub const DIRECT_INSTRUCTION: &str = "Answer with exactly one word: True, False or Unknown.";

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Field { Context, Question }

/// Where an item's context and question sit in one text (byte ranges).
pub struct FieldSpans {
    spans: [(Field, usize, usize); 2],
}

impl FieldSpans {
    /// A word's field and its end relative to the field, clipped to it (a final "." can merge with the
    /// newline after it), or None outside both, as `engine_probes.word_fields`. The same fields tokenized
    /// inside another text give the same pairs, so words map across texts.
    pub fn word_field(&self, word_start: usize, word_end: usize) -> Option<(Field, usize)> {
        let mut word_field = None;
        for &(field, field_start, field_end) in &self.spans {
            if field_start <= word_start && word_start < field_end {
                word_field = Some((field, word_end.min(field_end) - field_start));
            }
        }
        word_field
    }
}

pub fn read_items(path: &Path) -> Result<Vec<Item>> {
    let file_text = std::fs::read_to_string(path)?;
    file_text.lines().filter(|line| !line.trim().is_empty()).map(|line| Ok(serde_json::from_str(line)?)).collect()
}

impl Item {
    /// The direct-stage prompt of `items/measure_gaps.py`, character for character:
    /// context paragraphs, question and instruction, inside the Qwen3 chat template
    /// (non-thinking, so an empty think block), then a forced "Answer:".
    pub fn direct_prompt(&self) -> Result<String> {
        let mut turn_starts = vec![0];
        turn_starts.extend(&self.turn_breaks);
        let mut turn_ends = self.turn_breaks.clone();
        turn_ends.push(self.context.len());
        let mut paragraphs = Vec::new();
        for turn_index in 0..turn_starts.len() {
            let turn_text = self.context.get(turn_starts[turn_index]..turn_ends[turn_index])
                .ok_or_else(|| Error::OutOfBounds(format!("item {}: turn break inside a character", self.id)))?;
            paragraphs.push(turn_text.trim().to_string());
        }
        paragraphs.push(self.question.clone());
        paragraphs.push(DIRECT_INSTRUCTION.to_string());
        let user_text = paragraphs.join("\n\n");
        Ok(format!("<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"))
    }

    /// The context, then the question after it, found in `text` from `search_from` on.
    pub fn field_spans(&self, text: &str, search_from: usize) -> Result<FieldSpans> {
        let missing = || Error::Missing(format!("item {}: context or question not in the text", self.id));
        let context_start = search_from + text[search_from..].find(&self.context).ok_or_else(missing)?;
        let context_end = context_start + self.context.len();
        let question_start = context_end + text[context_end..].find(&self.question).ok_or_else(missing)?;
        Ok(FieldSpans { spans: [
            (Field::Context, context_start, context_end),
            (Field::Question, question_start, question_start + self.question.len()),
        ] })
    }
}
