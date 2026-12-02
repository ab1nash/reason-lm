//! The data pipe: values of a module's input variables read from a record by constrained extraction, the Rust port
//! of `items/claim_read.py`'s copy-only decoding. For each input the model may answer only a value copied from the
//! record (a number in it, preferring those written with the variable's unit, kept to the variable's allowed values when it has them; an allowed name or one of its aliases it writes, as the allowed name; true or
//! false for a Boolean) or
//! "unknown". The grammar is a finite set, so constrained decoding is exact: every candidate's log-probability after
//! one cached prompt, the best one wins. "unknown" yields no claim; the goal report then asks for the value.
use crate::engine::modules::{ModuleVariable, VariableSort};

pub const UNKNOWN: &str = "unknown";

/// Numbers written in `text`, in order of first appearance, thousands separators dropped ("1,800" -> "1800").
pub fn numbers_in(text: &str) -> Vec<String> {
    let mut numbers: Vec<String> = Vec::new();
    for (number, _) in number_spans(text) {
        if !numbers.contains(&number) {
            numbers.push(number);
        }
    }
    numbers
}

/// `text` lower-cased with the superscript two written as a digit, so "m²" and "m2" compare equal.
fn unit_form(text: &str) -> Vec<char> {
    text.chars().map(|character| if character == '²' { '2' } else { character }).flat_map(char::to_lowercase).collect()
}

/// Numbers of `text` written with one of `unit_spellings` right after them (spaces aside), in order of first appearance.
/// A spelling matches case aside, with "²" as "2" and an optional plural "s", and must end the word: no letter, digit
/// or "/" runs on ("cm" is not in "cmd" or "cm2", "mg" is not in "mg/m2").
pub fn numbers_with_unit(text: &str, unit_spellings: &[String]) -> Vec<String> {
    let characters = unit_form(text);
    let spellings: Vec<Vec<char>> = unit_spellings.iter().map(|spelling| unit_form(spelling)).filter(|spelling| !spelling.is_empty()).collect();
    let ends_word = |position: usize| characters.get(position).is_none_or(|next| !next.is_alphanumeric() && *next != '/');
    let mut numbers: Vec<String> = Vec::new();
    if characters.len() != text.chars().count() {
        // a character whose lower case is longer shifts the spans: no number is taken as written with a unit
        return numbers;
    }
    for (number, number_end) in number_spans(text) {
        let mut unit_start = number_end;
        while characters.get(unit_start).is_some_and(|character| *character == ' ' || *character == '\t') {
            unit_start += 1;
        }
        let written = spellings.iter().any(|spelling| {
            let unit_end = unit_start + spelling.len();
            characters.get(unit_start..unit_end) == Some(spelling.as_slice())
                && (ends_word(unit_end) || (characters.get(unit_end) == Some(&'s') && ends_word(unit_end + 1)))
        });
        if written && !numbers.contains(&number) {
            numbers.push(number);
        }
    }
    numbers
}

/// Every number written in `text`, each with the char index just after it.
fn number_spans(text: &str) -> Vec<(String, usize)> {
    let characters: Vec<char> = text.chars().collect();
    let mut numbers: Vec<(String, usize)> = Vec::new();
    let mut index = 0;
    while index < characters.len() {
        let starts_word = index == 0 || !characters[index - 1].is_alphanumeric();
        let negative = characters[index] == '-' && index + 1 < characters.len() && characters[index + 1].is_ascii_digit() && starts_word;
        if !(characters[index].is_ascii_digit() && starts_word) && !negative {
            // a word with digits in it ("rs3918290", "v2.0") holds no number: skip all of it
            if characters[index].is_alphanumeric() {
                while index < characters.len() && (characters[index].is_alphanumeric()
                    || (characters[index] == '.' && characters.get(index + 1).is_some_and(|next| next.is_alphanumeric()))) {
                    index += 1;
                }
            } else {
                index += 1;
            }
            continue;
        }
        let mut number = String::new();
        if negative {
            number.push('-');
            index += 1;
        }
        while index < characters.len() {
            let character = characters[index];
            let next_is_digit = index + 1 < characters.len() && characters[index + 1].is_ascii_digit();
            if character.is_ascii_digit() {
                number.push(character);
            } else if character == '.' && next_is_digit && !number.contains('.') {
                number.push('.');
            } else if character == ',' && !number.contains('.')
                && (1..=3).all(|offset| characters.get(index + offset).is_some_and(char::is_ascii_digit))
                && characters.get(index + 4).is_none_or(|after| !after.is_ascii_digit()) {
                // a thousands separator: skip it
            } else {
                break;
            }
            index += 1;
        }
        numbers.push((number, index));
    }
    numbers
}

/// The numbers a Real variable may copy: those written with its unit or a declared spelling of it when the record has
/// any, else every number.
fn unit_numbers(record: &str, variable: &ModuleVariable) -> Vec<String> {
    if variable.unit.is_empty() {
        return numbers_in(record);
    }
    let spellings: Vec<String> = std::iter::once(variable.unit.clone()).chain(variable.unit_spellings.iter().cloned()).collect();
    let with_unit = numbers_with_unit(record, &spellings);
    if with_unit.is_empty() { numbers_in(record) } else { with_unit }
}

/// What the model may answer for `variable` from `record`, "unknown" last.
pub fn candidates(record: &str, variable: &ModuleVariable) -> Vec<String> {
    let mut answers: Vec<String> = match variable.sort {
        VariableSort::Bool => vec!["true".to_string(), "false".to_string()],
        VariableSort::Real => unit_numbers(record, variable).into_iter()
            .filter(|number| variable.allowed.is_empty() || variable.allowed.iter().any(|allowed| same_number(allowed, number)))
            .collect(),
        VariableSort::Name => variable.allowed.iter().filter(|allowed| writes_name(record, allowed)
            || variable.aliases.iter().any(|(alias, canonical)| canonical.eq_ignore_ascii_case(allowed) && writes_name(record, alias))).cloned().collect(),
    };
    answers.push(UNKNOWN.to_string());
    answers
}

/// How `record` writes `candidate`, the text the model is scored on: for a Name, the spelling (canonical or alias)
/// written earliest; otherwise the candidate itself.
pub fn written_form(record: &str, variable: &ModuleVariable, candidate: &str) -> String {
    if variable.sort != VariableSort::Name {
        return candidate.to_string();
    }
    let spellings = std::iter::once(candidate).chain(variable.aliases.iter()
        .filter(|(_, canonical)| canonical.eq_ignore_ascii_case(candidate)).map(|(alias, _)| alias.as_str()));
    let lowered_record = record.to_lowercase();
    spellings.filter(|spelling| writes_name(record, spelling))
        .min_by_key(|spelling| lowered_record.find(&spelling.to_lowercase()).unwrap_or(usize::MAX))
        .map_or(candidate.to_string(), str::to_string)
}

/// Whether `record` writes `name` (case aside) as a whole: no letter or digit runs on from either end ("*2" is not in
/// "*2A"). An end that is not a letter or digit already separates ("DPYD*2A" writes "*2A").
fn writes_name(record: &str, name: &str) -> bool {
    let (record, name) = (record.to_lowercase(), name.to_lowercase());
    let is_word = |character: Option<char>| character.is_some_and(char::is_alphanumeric);
    let (first_is_word, last_is_word) = (is_word(name.chars().next()), is_word(name.chars().last()));
    record.match_indices(&name).any(|(start, _)| {
        !(first_is_word && is_word(record[..start].chars().last())) && !(last_is_word && is_word(record[start + name.len()..].chars().next()))
    })
}

fn same_number(first: &str, second: &str) -> bool {
    match (first.parse::<f64>(), second.parse::<f64>()) {
        (Ok(first_value), Ok(second_value)) => first_value == second_value,
        _ => false,
    }
}

/// The question asked for one variable, inside the Qwen3 non-thinking chat template, the reply opened with the
/// "**Answer:**" the model writes before a value of its own accord (it otherwise answers in a sentence first, and a
/// bare value scores far below what it means). Candidates are scored as " " + their written form after it.
pub fn extraction_prompt(record: &str, variable: &ModuleVariable) -> String {
    let description = if variable.description.is_empty() { variable.name.replace('_', " ") } else { variable.description.clone() };
    let unit = if variable.unit.is_empty() { String::new() } else { format!(" (in {})", variable.unit) };
    let form = match variable.sort {
        VariableSort::Bool => "Answer true or false as the record states it",
        VariableSort::Real => "Copy the number from the record",
        VariableSort::Name => "Copy the name from the record",
    };
    format!("<|im_start|>user\nRecord:\n{record}\n\nWhat is the {description}{unit}? {form}. If the record does not give it, \
             answer unknown.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n**Answer:**")
}

#[cfg(feature = "gpu")]
pub use gpu_extractor::Extractor;

#[cfg(feature = "gpu")]
mod gpu_extractor {
    use super::{UNKNOWN, candidates, extraction_prompt, written_form};
    use crate::engine::modules::ModuleVariable;
    use crate::error::{Error, Result};
    use crate::gpu::Kernels;
    use crate::gpu::model::{GpuState, PrefillScratch};
    use crate::gpu::weights::GpuModel;
    use cuda_core::CudaStream;
    use tokenizers::Tokenizer;

    const MAX_RECORD_TOKENS: usize = 1536;

    /// Its own cache: the extraction prompts never enter the conversation.
    pub struct Extractor<'gpu> {
        model: &'gpu GpuModel,
        kernels: &'gpu Kernels,
        stream: &'gpu CudaStream,
        tokenizer: Tokenizer,
        end_token_id: u32,
        state: GpuState,
        scratch: PrefillScratch,
    }

    fn log_softmax_at(logits: &[f32], token_id: u32) -> f32 {
        let max_logit = logits.iter().cloned().fold(f32::MIN, f32::max);
        let log_sum = max_logit + logits.iter().map(|logit| (logit - max_logit).exp()).sum::<f32>().ln();
        logits[token_id as usize] - log_sum
    }

    impl<'gpu> Extractor<'gpu> {
        pub fn new(model: &'gpu GpuModel, kernels: &'gpu Kernels, stream: &'gpu CudaStream, tokenizer: Tokenizer) -> Result<Self> {
            let end_token_id = tokenizer.token_to_id("<|im_end|>").ok_or_else(|| Error::Tokenizer("no <|im_end|> token".into()))?;
            Ok(Extractor {
                model, kernels, stream, tokenizer, end_token_id,
                state: GpuState::new(model, MAX_RECORD_TOKENS + 64, stream)?,
                scratch: PrefillScratch::new(model, 512, stream)?,
            })
        }

        fn token_ids(&self, text: &str) -> Result<Vec<u32>> {
            Ok(self.tokenizer.encode(text, false).map_err(|error| Error::Tokenizer(error.to_string()))?.get_ids().to_vec())
        }

        /// The value `record` gives for `variable`, None for "unknown", by constrained greedy decoding: at each step
        /// only tokens that continue some candidate's written form (or end one that is complete) are allowed, the
        /// best of them is taken, and the candidates narrow to those it continues. The choice falls at the token
        /// where the candidates part, so a name of several tokens is not outscored by a one-token "unknown" for its
        /// length. Also each candidate's log-probability at that first parting step, for inspection.
        pub fn extract(&mut self, record: &str, variable: &ModuleVariable) -> Result<(Option<String>, Vec<(String, f32)>)> {
            let prompt_ids = self.token_ids(&extraction_prompt(record, variable))?;
            if prompt_ids.len() > MAX_RECORD_TOKENS {
                return Err(Error::OutOfBounds(format!("extraction prompt of {} tokens, at most {MAX_RECORD_TOKENS}", prompt_ids.len())));
            }
            self.state.restart(self.stream)?;
            self.model.prefill(self.kernels, self.stream, &mut self.state, &mut self.scratch, &prompt_ids)?;
            let candidate_texts = candidates(record, variable);
            let mut candidate_ids = Vec::new();
            for candidate in &candidate_texts {
                candidate_ids.push(self.token_ids(&format!(" {}", written_form(record, variable, candidate)))?);
            }

            let mut alive: Vec<usize> = (0..candidate_texts.len()).collect();
            let mut scored: Vec<(String, f32)> = Vec::new();
            let mut step = 0;
            while alive.len() > 1 {
                let finished: Vec<usize> = alive.iter().copied().filter(|&index| candidate_ids[index].len() == step).collect();
                let continuing: Vec<usize> = alive.iter().copied().filter(|&index| candidate_ids[index].len() > step).collect();
                if continuing.is_empty() {
                    alive = finished;
                    break;
                }
                let logits = self.state.logits.to_host_vec(self.stream)?;
                let mut allowed: Vec<u32> = continuing.iter().map(|&index| candidate_ids[index][step]).collect();
                if !finished.is_empty() {
                    allowed.push(self.end_token_id);
                }
                allowed.sort_unstable();
                allowed.dedup();
                if scored.is_empty() && allowed.len() > 1 {
                    for &index in &alive {
                        let token_id = candidate_ids[index].get(step).copied().unwrap_or(self.end_token_id);
                        scored.push((candidate_texts[index].clone(), log_softmax_at(&logits, token_id)));
                    }
                }
                let chosen_token = allowed.iter().copied().max_by(|first, second| logits[*first as usize].total_cmp(&logits[*second as usize]))
                    .expect("a continuing candidate gives a token");
                if chosen_token == self.end_token_id {
                    alive = finished;
                    break;
                }
                alive = continuing.into_iter().filter(|&index| candidate_ids[index][step] == chosen_token).collect();
                if alive.len() > 1 {
                    self.model.forward(self.kernels, self.stream, &mut self.state, chosen_token)?;
                }
                step += 1;
            }
            let chosen = alive.first().map(|&index| candidate_texts[index].clone());
            Ok((chosen.filter(|candidate| candidate != UNKNOWN), scored))
        }
    }
}
