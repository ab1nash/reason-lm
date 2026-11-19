use crate::engine::items::{Field, FieldSpans};
use tokenizers::Encoding;

/// A run of tokens of one word, with its byte range in the prompt and the field it starts in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Word {
    pub first_token: usize,
    pub last_token: usize,
    pub start: usize,
    pub end: usize,
    pub field: Option<Field>,
}

/// Consecutive tokens with the same word id form a word (so runs of special tokens, which have no id,
/// merge too), as `engine_probes.prompt_words` and `word_fields`.
pub fn prompt_words(encoding: &Encoding, field_spans: &FieldSpans) -> Vec<Word> {
    let word_ids = encoding.get_word_ids();
    let offsets = encoding.get_offsets();
    let mut words: Vec<Word> = Vec::new();
    for position in 0..word_ids.len() {
        match words.last_mut() {
            Some(word) if position > 0 && word_ids[position] == word_ids[position - 1] => {
                word.last_token = position;
                word.end = offsets[position].1;
            }
            _ => words.push(Word {
                first_token: position,
                last_token: position,
                start: offsets[position].0,
                end: offsets[position].1,
                field: None,
            }),
        }
    }
    for word in &mut words {
        word.field = field_spans.word_field(word.start, word.end).map(|(field, _)| field);
    }
    words
}
