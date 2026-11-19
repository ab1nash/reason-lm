#![cfg(feature = "gpu")]
mod common;

use std::path::PathBuf;
use common::*;
use reason_lm::gpu::board::SlotBoard;
use reason_lm::gpu::model::{GpuState, PrefillScratch};
use reason_lm::gpu::weights::GpuModel;
use tokenizers::Tokenizer;

const MAX_CTX: usize = 256;
const MAX_PROMPT: usize = 128;
const PROMPT: &str = "<|im_start|>user\nSam is a cat. Every cat is a mammal. Every mammal is warm. Is Sam warm? \
Answer True, False or Unknown.<|im_end|>\n<|im_start|>assistant\n";

fn model_dir() -> PathBuf {
    let model_name = if cfg!(feature = "qwen3") { "qwen3-1.7b" } else { "qwen2.5-0.5b-instruct" };
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../models").join(model_name)
}

fn prompt_ids() -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let tokenizer = Tokenizer::from_file(model_dir().join("tokenizer.json")).map_err(|error| error.to_string())?;
    Ok(tokenizer.encode(PROMPT, false).map_err(|error| error.to_string())?.get_ids().to_vec())
}

/// An empty board, fresh or written then cleared, must leave prefill bit for bit the plain model (HLD basic tests).
#[test]
fn empty_board_is_plain_prefill() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let token_ids = prompt_ids()?;
    let mut scratch = PrefillScratch::new(&model, MAX_PROMPT, &stream)?;

    let mut plain = GpuState::new(&model, MAX_CTX, &stream)?;
    model.prefill(&kernels, &stream, &mut plain, &mut scratch, &token_ids)?;
    let plain_logits = plain.logits.to_host_vec(&stream)?;

    let mut boarded = GpuState::new(&model, MAX_CTX, &stream)?;
    boarded.board = Some(SlotBoard::new(&model, &stream)?);
    model.prefill(&kernels, &stream, &mut boarded, &mut scratch, &token_ids)?;
    assert_eq!(boarded.logits.to_host_vec(&stream)?, plain_logits, "fresh empty board");

    let mut cleared = GpuState::new(&model, MAX_CTX, &stream)?;
    let mut board = SlotBoard::new(&model, &stream)?;
    let junk_rows = vec![1.0; model.cfg.num_hidden_layers * 4 * model.cfg.hidden_size];
    board.write(&model, &kernels, &stream, &cleared.rope_table, &junk_rows, 7)?;
    board.clear();
    cleared.board = Some(board);
    model.prefill(&kernels, &stream, &mut cleared, &mut scratch, &token_ids)?;
    assert_eq!(cleared.logits.to_host_vec(&stream)?, plain_logits, "cleared board");
    Ok(())
}

/// A token moved from the cache to the board (same residual rows, same position) must give the same next-token
/// logits: the board is one more key tile in the same softmax. Stale rows past row_count must stay masked.
#[test]
fn board_row_matches_cache_row() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let token_ids = prompt_ids()?;
    let (layer_count, hidden_size) = (model.cfg.num_hidden_layers, model.cfg.hidden_size);
    let moved_row = token_ids.len() / 2;

    let mut scratch = PrefillScratch::new(&model, MAX_PROMPT, &stream)?;
    scratch.layer_inputs = Some(vec![vec![0.0; MAX_PROMPT * hidden_size]; layer_count]);
    let mut reference = GpuState::new(&model, MAX_CTX, &stream)?;
    model.prefill(&kernels, &stream, &mut reference, &mut scratch, &token_ids)?;
    let reference_logits = reference.logits.to_host_vec(&stream)?;
    let layer_inputs = scratch.layer_inputs.take().ok_or("layer inputs not captured")?;
    let moved_rows: Vec<f32> = (0..layer_count)
        .flat_map(|layer_index| layer_inputs[layer_index][moved_row * hidden_size..(moved_row + 1) * hidden_size].to_vec())
        .collect();

    let mut boarded = GpuState::new(&model, MAX_CTX, &stream)?;
    let mut board = SlotBoard::new(&model, &stream)?;
    let stale_rows: Vec<f32> = (0..layer_count)
        .flat_map(|layer_index| layer_inputs[layer_index][..3 * hidden_size].to_vec())
        .collect();
    board.write(&model, &kernels, &stream, &boarded.rope_table, &stale_rows, moved_row)?;
    board.write(&model, &kernels, &stream, &boarded.rope_table, &moved_rows, moved_row)?;
    assert_eq!((board.row_count, board.version), (1, 2));
    model.prefill(&kernels, &stream, &mut boarded, &mut scratch, &token_ids[..moved_row])?;
    boarded.board = Some(board); // only rows after the moved token may see it
    boarded.position_offset = 1; // the rest keeps its positions, one cache row earlier
    model.prefill(&kernels, &stream, &mut boarded, &mut scratch, &token_ids[moved_row + 1..])?;
    let boarded_logits = boarded.logits.to_host_vec(&stream)?;

    let max_difference = (0..boarded_logits.len()).map(|index| (boarded_logits[index] - reference_logits[index]).abs()).fold(0.0f32, f32::max);
    println!("board row vs cache row: logits max abs diff {max_difference:.4}");
    // other rows are earlier in the softmax sum and the board GEMM runs on one row: close, not bitwise
    assert_close("board logits", &boarded_logits, &reference_logits, 0.25, 2e-2);
    assert!(model.forward(&kernels, &stream, &mut boarded, token_ids[0]).is_err(), "decode must refuse a board");
    Ok(())
}
