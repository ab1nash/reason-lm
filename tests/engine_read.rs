#![cfg(feature = "gpu")]
mod common;
mod fixtures;

use common::*;
use fixtures::*;
use reason_lm::engine::edge_read::{EdgeRead, Kind, Reading, closed_statement_input, statement_ends, word_row};
use reason_lm::engine::passes::{ReadPass, read_pass};
use reason_lm::engine::words::{Word, prompt_words};
use reason_lm::gpu::model::{GpuState, PrefillScratch};
use reason_lm::gpu::weights::GpuModel;
use std::path::PathBuf;
use tokenizers::Tokenizer;

const MAX_CTX: usize = 1024;
const MAX_PROMPT: usize = 512;
// GPU BF16 math differs slightly from HF eager: a head flips only where its two classes are this close
const LOGIT_MARGIN: f32 = 0.5;
// an identity decision flips only where the Python best score is this close to the threshold
const SCORE_MARGIN: f32 = 0.01;

fn model_dir() -> PathBuf {
    repo_root().join("models/qwen3-1.7b")
}

fn kind_name(kind: Kind) -> &'static str {
    match kind { Kind::Pred => "Pred", Kind::Const => "Const", Kind::Other => "Other" }
}

/// The two classes' logit gap, for reporting a flip.
fn margin(logits: &[f32], read_class: usize, fixture_class: usize) -> f32 {
    (logits[read_class] - logits[fixture_class]).abs()
}

/// Pred words whose role or sign top two logits, or scope logits, lie within `LOGIT_MARGIN`: where a numeric flip can change the program.
fn near_ties(edge_read: &EdgeRead, words: &[Word], pass: &ReadPass, reading: &Reading) -> Vec<String> {
    let ends = statement_ends(words, &reading.boundaries);
    let mut ties = Vec::new();
    for word in 0..words.len() {
        if reading.kinds[word] != Some(Kind::Pred) {
            continue;
        }
        let input = closed_statement_input(&word_row(pass, &words[word]), &word_row(pass, &words[ends[word].unwrap()]));
        for (head_name, head) in [("role", &edge_read.role), ("sign", &edge_read.sign), ("scope", &edge_read.scope)] {
            let mut logits = head.logits(&input);
            logits.sort_by(|first, second| second.total_cmp(first));
            if logits[0] - logits[1] < LOGIT_MARGIN {
                ties.push(format!("{head_name} word {word} margin {:.3}", logits[0] - logits[1]));
            }
        }
    }
    ties
}

#[test]
fn edge_read_matches_python() -> TestResult {
    let (header, fixtures) = read_fixtures();
    let edge_read = EdgeRead::from_dir(&engine_dir())?;
    assert_eq!(edge_read.source_sha256, header.edge_read_sha256, "stale fixtures: edge-read export and fixtures come from different edge_read.py");
    let items = pool_items(&fixtures);
    let tokenizer = Tokenizer::from_file(model_dir().join("tokenizer.json")).map_err(|error| error.to_string())?;

    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let mut state = GpuState::new(&model, MAX_CTX, &stream)?;
    let mut scratch = PrefillScratch::new(&model, MAX_PROMPT, &stream)?;
    let identity_layers = edge_read.identity_layers();

    let (mut exact_programs, mut tied_programs, mut flip_count, mut max_score_difference) = (0, 0, 0, 0.0f32);
    for fixture in &fixtures {
        let item = &items[&fixture.id];
        let prompt = item.direct_prompt()?;
        let encoding = tokenizer.encode(prompt.as_str(), false).map_err(|error| error.to_string())?;
        assert_eq!(encoding.get_ids(), fixture.token_ids.as_slice(), "{}: token ids", fixture.id);
        let words = prompt_words(&encoding, &item.field_spans(&prompt, 0)?);
        assert_eq!(words.len(), fixture.words.len(), "{}: word count", fixture.id);
        for word_index in 0..words.len() {
            let (word, fixture_word) = (&words[word_index], &fixture.words[word_index]);
            assert_eq!((word.first_token, word.last_token, word.field), (fixture_word.first_token, fixture_word.last_token, fixture_word.field),
                       "{}: word {word_index}", fixture.id);
        }

        let pass = read_pass(&model, &kernels, &stream, &mut state, &mut scratch, &fixture.token_ids, edge_read.read_layer, &identity_layers)?;
        let reading = edge_read.read(&words, &pass);

        let mut flips = Vec::new();
        for word_index in 0..words.len() {
            let fixture_word = &fixture.words[word_index];
            let row = word_row(&pass, &words[word_index]);
            if let (Some(read_kind), Some(fixture_kind)) = (reading.kinds[word_index], fixture_word.kind.as_deref()) {
                if kind_name(read_kind) != fixture_kind {
                    let class_of = |name: &str| ["Pred", "Const", "Other"].iter().position(|&kind| kind == name).unwrap();
                    let gap = margin(&edge_read.kind.logits(&row), class_of(kind_name(read_kind)), class_of(fixture_kind));
                    assert!(gap < LOGIT_MARGIN, "{}: word {word_index} kind {} vs fixture {fixture_kind}, margin {gap}", fixture.id, kind_name(read_kind));
                    flips.push(format!("kind word {word_index} {} -> {fixture_kind} margin {gap:.3}", kind_name(read_kind)));
                }
            } else {
                assert_eq!(reading.kinds[word_index].is_some(), fixture_word.kind.is_some(), "{}: word {word_index} kind presence", fixture.id);
            }
            assert_eq!(reading.boundaries[word_index].is_some(), fixture_word.boundary.is_some(), "{}: word {word_index} boundary presence", fixture.id);
            if let (Some(read_boundary), Some(fixture_boundary)) = (reading.boundaries[word_index], fixture_word.boundary) {
                if read_boundary != (fixture_boundary == 1) {
                    let gap = margin(&edge_read.boundary.logits(&row), read_boundary as usize, fixture_boundary as usize);
                    assert!(gap < LOGIT_MARGIN, "{}: word {word_index} boundary {read_boundary} vs fixture {fixture_boundary}, margin {gap}", fixture.id);
                    flips.push(format!("boundary word {word_index} {read_boundary} -> {fixture_boundary} margin {gap:.3}"));
                }
            }
        }

        // identity decisions are compared while both sides saw the same earlier IDs: up to a kind flip, or an identity flip
        let same_words = reading.identity.len() == fixture.identity_decisions.len()
            && (0..reading.identity.len()).all(|index| reading.identity[index].word == fixture.identity_decisions[index].word
                && kind_name(reading.identity[index].kind) == fixture.identity_decisions[index].kind);
        if same_words {
            for kind in [Kind::Pred, Kind::Const] {
                for index in 0..reading.identity.len() {
                    let (decision, fixture_decision) = (&reading.identity[index], &fixture.identity_decisions[index]);
                    if decision.kind != kind {
                        continue;
                    }
                    if let (Some(score), Some(fixture_score)) = (decision.best_score, fixture_decision.best_score) {
                        max_score_difference = max_score_difference.max((score - fixture_score).abs());
                    }
                    if decision.id != fixture_decision.id {
                        let threshold = if kind == Kind::Pred { edge_read.pred_threshold } else { edge_read.const_threshold };
                        let fixture_score = fixture_decision.best_score.expect("the first word of a kind has ID 0 on both sides");
                        assert!((fixture_score - threshold).abs() < SCORE_MARGIN,
                                "{}: {} word {} ID {} vs fixture {}, fixture score {fixture_score} threshold {threshold}",
                                fixture.id, kind_name(kind), decision.word, decision.id, fixture_decision.id);
                        flips.push(format!("identity {} word {} ID {} -> {} fixture score {fixture_score:.4} threshold {threshold:.4}",
                                           kind_name(kind), decision.word, decision.id, fixture_decision.id));
                        break;
                    }
                }
            }
        }

        if flips.is_empty() {
            assert!(same_words, "{}: identity words differ without a flip", fixture.id);
            if reading.program == fixture.program {
                exact_programs += 1;
            } else {
                // a program differs without a kind, boundary or identity flip only through a mention head near a tie
                let ties = near_ties(&edge_read, &words, &pass, &reading);
                assert!(!ties.is_empty(), "{}: program differs without a flip or a near tie", fixture.id);
                for tie in &ties {
                    println!("mismatch {}: {tie}", fixture.id);
                }
                tied_programs += 1;
            }
        } else {
            flip_count += flips.len();
            for flip in &flips {
                println!("flip {}: {flip}", fixture.id);
            }
        }
    }
    println!("items {}, exact programs {exact_programs}, programs off at a near tie {tied_programs}, flips {flip_count}, max best_score difference {max_score_difference:.6}",
             fixtures.len());
    Ok(())
}
