// The engine on the GPU, one item at a time. The prompt up to the tail goes through a tensor-core prefill and
// every word is tagged and identified as it closes; the tail (from two tokens after the question's "?" to
// "Answer:") is prefilled plainly for the engine-off logits. Then assembly and the solver, and, when there is a
// verdict to write, the tail is prefilled again with it written back, for the engine-on logits.
// Prints one JSON record per item.
// Usage: engine_run <model_dir> --items FILE [--engine-dir ../items/engine] [--probes-dir DIR] [--limit N]
//                   [--partial] [--write engine|gold] [--side-words FILE [--unsure-below 0.95]]
// --write gold writes the item's label instead of the engine's verdict (checks the write alone).
// --side-words takes side_run's output: where the probe's tag confidence is below --unsure-below, the side
// model's tag and confidence are used instead (engine_pipeline.use_side_tags). Identities stay the probe's.
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use tokenizers::Tokenizer;

use reason_lm::engine::assembly::{Literal, Program, Statement, assemble};
use reason_lm::engine::items::{Field, FieldSpans, read_items};
use reason_lm::engine::probes::Probes;
use reason_lm::engine::side_channel::{SideChannel, Tag};
use reason_lm::engine::side_model::SideWord;
use reason_lm::engine::solver::{Truth, decide_query};
use reason_lm::engine::write_back::{GpuWriteTables, WriteBack, WriteTables, verdict_index};
use reason_lm::gpu::Kernels;
use reason_lm::gpu::model::{GpuState, PrefillScratch};
use reason_lm::gpu::weights::GpuModel;

/// Longest prompt: one prefill chunk, so the captured layer rows cover a whole part of the prompt.
const MAX_CTX: usize = 1024;
/// Answer tokens are " True", " False", " Unknown" (`measure_gaps.verdict_token_ids`), in verdict index order.
const VERDICT_TEXTS: [&str; 3] = ["True", "False", "Unknown"];

type BoxError = Box<dyn std::error::Error + Send + Sync>;

fn flag_value(flag: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let flag_index = args.iter().position(|arg| arg == flag)?;
    args.get(flag_index + 1).cloned()
}

/// Statements spelled with first-mention words, as `engine_pipeline.program_signature` (unsorted).
fn statement_texts(program: &Program, word_texts: &[&str]) -> Vec<String> {
    let literal_text = |literal: &Literal| {
        let atom = &program.atoms[literal.atom];
        format!("{}{} {}", if literal.positive { "" } else { "not " }, word_texts[atom.entity_word], word_texts[atom.predicate_word])
    };
    program.statements.iter().map(|statement| match statement {
        Statement::Fact(literal) => literal_text(literal),
        Statement::Rule { body, head } => format!("{} -> {}", literal_text(body), literal_text(head)),
        Statement::Query(atom) => format!("? {}", literal_text(&Literal { atom: *atom, positive: true })),
    }).collect()
}

/// The side model's tags for one item's words, by (field, end in the field).
struct SideTags<'prompt> {
    tags: HashMap<(Field, usize), (Tag, f32)>,
    field_spans: FieldSpans,
    offsets: &'prompt [(usize, usize)],
    unsure_below: f32,
}

/// What the side model did on a run (as engine_pipeline.use_side_tags prints).
#[derive(Default)]
struct SideCounts {
    swapped: usize,
    changed: usize,
    unmatched: usize,
}

/// Tags a closed word, takes the side model's tag if the probe is unsure, then identifies it.
fn close_word(side_channel: &mut SideChannel, word_index: usize, probes: &Probes, side_tags: Option<&SideTags>, side_counts: &mut SideCounts) {
    side_channel.tag(word_index, probes);
    if let Some(side_tags) = side_tags {
        let word = &mut side_channel.words[word_index];
        if word.tag_confidence < side_tags.unsure_below {
            let word_field = side_tags.field_spans.word_field(side_tags.offsets[word.first_token].0, side_tags.offsets[word.last_token].1);
            match word_field.and_then(|word_field| side_tags.tags.get(&word_field)) {
                Some(&(side_tag, side_confidence)) => {
                    side_counts.swapped += 1;
                    side_counts.changed += (side_tag != word.tag) as usize;
                    word.tag = side_tag;
                    word.tag_confidence = side_confidence;
                }
                None => side_counts.unmatched += word_field.is_some() as usize,
            }
        }
    }
    side_channel.identify(word_index, probes);
}

/// Pushes the tokens of the last prefill chunk (positions first_position..) into the side channel.
fn read_chunk(side_channel: &mut SideChannel, scratch: &PrefillScratch, probes: &Probes, word_ids: &[Option<u32>],
              first_position: usize, hidden_size: usize, side_tags: Option<&SideTags>, side_counts: &mut SideCounts) {
    let layer_outputs = scratch.layer_outputs.as_ref().unwrap();
    let (read_rows, identity_layer_rows) = (&layer_outputs[probes.config.read_layer], &layer_outputs[probes.config.identity_layer]);
    for position in first_position..word_ids.len() {
        let chunk_row = position - first_position;
        let row = chunk_row * hidden_size..(chunk_row + 1) * hidden_size;
        if let Some(closed_word) = side_channel.push_token(position, word_ids[position], &read_rows[row.clone()], &identity_layer_rows[row]) {
            close_word(side_channel, closed_word, probes, side_tags, side_counts);
        }
    }
}

fn main() -> Result<(), BoxError> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: engine_run <model_dir> --items FILE [--limit N] [--partial] [--write engine|gold]").into();
    let engine_dir: PathBuf = flag_value("--engine-dir").unwrap_or("../items/engine".to_string()).into();
    let probes_dir: PathBuf = flag_value("--probes-dir").map(PathBuf::from).unwrap_or(engine_dir.clone());
    let items_path: PathBuf = flag_value("--items").expect("--items required").into();
    let limit: usize = flag_value("--limit").unwrap_or(usize::MAX.to_string()).parse()?;
    let partial = std::env::args().any(|arg| arg == "--partial");
    let write_gold = match flag_value("--write").as_deref() {
        None | Some("engine") => false,
        Some("gold") => true,
        Some(other) => return Err(format!("--write {other}: expected engine or gold").into()),
    };
    let unsure_below: f32 = flag_value("--unsure-below").unwrap_or("0.95".to_string()).parse()?;
    let mut side_words_by_item: HashMap<String, Vec<SideWord>> = HashMap::new();
    if let Some(side_words_path) = flag_value("--side-words") {
        for line in std::fs::read_to_string(side_words_path)?.lines().filter(|line| !line.trim().is_empty()) {
            let mut record: serde_json::Value = serde_json::from_str(line)?;
            let item_id = record["id"].as_str().ok_or("side words record without an id")?.to_string();
            side_words_by_item.insert(item_id, serde_json::from_value(record["words"].take())?);
        }
    }
    let mut side_counts = SideCounts::default();

    let cuda_context = cuda_core::CudaContext::new(0)?;
    let stream = cuda_context.new_stream()?;
    let kernels = Kernels::load(&cuda_context)?;
    let model = GpuModel::upload(&model_dir, &stream)?;
    let hidden_size = model.cfg.hidden_size;
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let probes = Probes::load(&probes_dir, hidden_size)?;
    let write_tables = Rc::new(GpuWriteTables::upload(&WriteTables::load(&engine_dir, "tail", hidden_size)?, &stream)?);
    let tail_length = write_tables.tail_length;
    let mut answer_token_ids = Vec::new();
    for verdict_text in VERDICT_TEXTS {
        answer_token_ids.push(tokenizer.encode(format!(" {verdict_text}"), false)?.get_ids()[0]);
    }
    let items = read_items(&items_path)?;

    let mut scratch = PrefillScratch::new(&model, MAX_CTX, &stream)?;
    scratch.layer_outputs = Some(vec![vec![0.0; MAX_CTX * hidden_size]; model.cfg.num_hidden_layers]);
    for item in items.iter().take(limit) {
        let prompt = item.direct_prompt()?;
        let encoding = tokenizer.encode(prompt.as_str(), false)?;
        let (token_ids, word_ids, offsets) = (encoding.get_ids(), encoding.get_word_ids(), encoding.get_offsets());
        if token_ids.len() > MAX_CTX || token_ids.len() < tail_length + 2 {
            return Err(format!("{}: prompt of {} tokens", item.id, token_ids.len()).into());
        }
        let tail_start = token_ids.len() - tail_length;
        // the "?" closes when the next token arrives, so the tail starts two tokens after it (engine_write.tail_length)
        if !prompt[offsets[tail_start - 2].0..offsets[tail_start - 2].1].contains('?') {
            return Err(format!("{}: the tail does not start two tokens after the question mark", item.id).into());
        }
        let answer_logits = |state: &GpuState| -> Result<Vec<f32>, BoxError> {
            let logits = state.logits.to_host_vec(&stream)?;
            Ok(answer_token_ids.iter().map(|&token_id| logits[token_id as usize]).collect())
        };

        let side_tags = if side_words_by_item.is_empty() {
            None
        } else {
            let side_words = side_words_by_item.get(&item.id).ok_or_else(|| format!("{}: no side words", item.id))?;
            let mut tags = HashMap::new();
            for side_word in side_words {
                if let (Some(field), Some(field_end)) = (side_word.field, side_word.end) {
                    tags.insert((field, field_end), (side_word.tag, side_word.confidence));
                }
            }
            Some(SideTags { tags, field_spans: item.field_spans(&prompt, 0)?, offsets, unsure_below })
        };

        let mut state = GpuState::new(&model, MAX_CTX, &stream)?;
        let mut side_channel = SideChannel::new();
        model.prefill(&kernels, &stream, &mut state, &mut scratch, &token_ids[..tail_start])?;
        read_chunk(&mut side_channel, &scratch, &probes, &word_ids[..tail_start], 0, hidden_size, side_tags.as_ref(), &mut side_counts);
        model.prefill(&kernels, &stream, &mut state, &mut scratch, &token_ids[tail_start..])?;
        read_chunk(&mut side_channel, &scratch, &probes, word_ids, tail_start, hidden_size, side_tags.as_ref(), &mut side_counts);
        if let Some(closed_word) = side_channel.finish() {
            close_word(&mut side_channel, closed_word, &probes, side_tags.as_ref(), &mut side_counts);
        }
        let off_logits = answer_logits(&state)?;

        let program = assemble(&side_channel.words, partial);
        let query_decision = program.as_ref().map(decide_query);
        let written_truth = if write_gold {
            Some(match item.label.as_str() {
                "True" => Truth::True,
                "False" => Truth::False,
                _ => Truth::Unknown,
            })
        } else {
            query_decision.as_ref().filter(|query_decision| !query_decision.unclear).map(|query_decision| query_decision.verdict.truth)
        };
        let mut on_logits = None;
        if let Some(verdict) = written_truth.and_then(verdict_index) {
            state.position = tail_start;
            let layer_outputs = scratch.layer_outputs.take(); // nothing left to read: skip the copies
            scratch.write_back = Some(WriteBack { tables: write_tables.clone(), verdict, tail_start });
            model.prefill(&kernels, &stream, &mut state, &mut scratch, &token_ids[tail_start..])?;
            scratch.write_back = None;
            scratch.layer_outputs = layer_outputs;
            on_logits = Some(answer_logits(&state)?);
        }

        let word_texts: Vec<&str> = side_channel.words.iter().map(|word| prompt[offsets[word.first_token].0..offsets[word.last_token].1].trim()).collect();
        let words: Vec<serde_json::Value> = (0..side_channel.words.len()).map(|word_index| {
            let word = &side_channel.words[word_index];
            serde_json::json!({
                "text": word_texts[word_index],
                "tag": format!("{:?}", word.tag),
                "tag_confidence": word.tag_confidence,
                "identity": word.identity,
                "identity_confidence": word.identity_confidence,
            })
        }).collect();
        let decision = program.as_ref().zip(query_decision.as_ref()).map(|(program, query_decision)| serde_json::json!({
            "statements": statement_texts(program, &word_texts),
            "dropped": program.dropped,
            "truth": format!("{:?}", query_decision.verdict.truth),
            "rests_on": query_decision.verdict.rests_on,
            "unclear": query_decision.unclear,
            "confidence": query_decision.confidence,
        }));
        println!("{}", serde_json::json!({
            "id": item.id, "token_ids": token_ids, "words": words, "decision": decision,
            "written": on_logits.as_ref().and(written_truth).map(|truth| format!("{truth:?}")),
            "off_logits": off_logits, "on_logits": on_logits,
        }));
    }
    if !side_words_by_item.is_empty() {
        eprintln!("side model: {} unsure words read by it, {} retagged, {} words in a field with no side word",
                  side_counts.swapped, side_counts.changed, side_counts.unmatched);
    }
    Ok(())
}
