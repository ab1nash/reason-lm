#![cfg(feature = "gpu")]
mod common;

use std::path::PathBuf;
use common::*;
use reason_lm::gpu::Kernels;
use reason_lm::gpu::graph::TokenGraph;
use reason_lm::gpu::model::{GpuState, PrefillScratch, SampleSettings, enqueue_sample};
use reason_lm::gpu::weights::GpuModel;
use cuda_core::CudaStream;
use tokenizers::Tokenizer;

const MAX_CTX: usize = 256;
const MAX_PROMPT: usize = 128;
const DECODE_STEPS: usize = 4;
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

fn argmax(values: &[f32]) -> u32 {
    (0..values.len()).fold(0, |best, index| if values[index] > values[best] { index } else { best }) as u32
}

/// Per layer, rows first_row.. of the captured residual entering it: [layers, rows, hidden], what the board writes.
fn captured_rows(layer_inputs: &[Vec<f32>], first_row: usize, row_count: usize, hidden_size: usize) -> Vec<f32> {
    layer_inputs.iter().flat_map(|layer_rows| layer_rows[first_row * hidden_size..(first_row + row_count) * hidden_size].to_vec()).collect()
}

/// Prefills the prompt into `state` with row `moved_row` taken out of the cache and put on the board as `board_rows`,
/// at the same position: the rest keeps its positions, one cache row earlier.
fn prefill_moved_row(model: &GpuModel, kernels: &Kernels, stream: &CudaStream, scratch: &mut PrefillScratch, state: &mut GpuState,
                     token_ids: &[u32], moved_row: usize, board_rows: &[f32]) -> TestResult {
    model.prefill(kernels, stream, state, scratch, &token_ids[..moved_row])?; // only rows after the moved token may see it
    state.board.write(model, kernels, stream, &state.rope_table, board_rows, moved_row)?;
    state.position_offset = 1;
    model.prefill(kernels, stream, state, scratch, &token_ids[moved_row + 1..])?;
    Ok(())
}

/// An empty board, written then cleared, must leave prefill and decode bit for bit the plain model (HLD basic tests).
#[test]
fn empty_board_is_plain_model() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let token_ids = prompt_ids()?;
    let mut scratch = PrefillScratch::new(&model, MAX_PROMPT, &stream)?;

    let mut plain = GpuState::new(&model, MAX_CTX, &stream)?;
    model.prefill(&kernels, &stream, &mut plain, &mut scratch, &token_ids)?;
    let mut cleared = GpuState::new(&model, MAX_CTX, &stream)?;
    let junk_rows = vec![1.0; model.cfg.num_hidden_layers * 4 * model.cfg.hidden_size];
    cleared.board.write(&model, &kernels, &stream, &cleared.rope_table, &junk_rows, 7)?;
    cleared.board.clear(&stream)?;
    model.prefill(&kernels, &stream, &mut cleared, &mut scratch, &token_ids)?;
    assert_eq!(cleared.logits.to_host_vec(&stream)?, plain.logits.to_host_vec(&stream)?, "prefill");

    for step in 0..DECODE_STEPS {
        model.forward(&kernels, &stream, &mut plain, token_ids[step])?;
        model.forward(&kernels, &stream, &mut cleared, token_ids[step])?;
        assert_eq!(cleared.logits.to_host_vec(&stream)?, plain.logits.to_host_vec(&stream)?, "decode step {step}");
    }
    Ok(())
}

/// A token moved from the cache to the board (same residual rows, same position) must give the same next-token
/// logits: the board is one more key tile in the same softmax. Stale rows past row_count must stay masked.
#[test]
fn board_row_matches_cache_row() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let token_ids = prompt_ids()?;
    let hidden_size = model.cfg.hidden_size;
    let moved_row = token_ids.len() / 2;

    let mut scratch = PrefillScratch::new(&model, MAX_PROMPT, &stream)?;
    scratch.layer_inputs = Some(vec![vec![0.0; MAX_PROMPT * hidden_size]; model.cfg.num_hidden_layers]);
    let mut reference = GpuState::new(&model, MAX_CTX, &stream)?;
    model.prefill(&kernels, &stream, &mut reference, &mut scratch, &token_ids)?;
    let layer_inputs = scratch.layer_inputs.take().ok_or("layer inputs not captured")?;

    let mut boarded = GpuState::new(&model, MAX_CTX, &stream)?;
    model.prefill(&kernels, &stream, &mut boarded, &mut scratch, &token_ids[..moved_row])?;
    let stale_rows = captured_rows(&layer_inputs, 0, 3, hidden_size);
    boarded.board.write(&model, &kernels, &stream, &boarded.rope_table, &stale_rows, moved_row)?;
    boarded.board.write(&model, &kernels, &stream, &boarded.rope_table, &captured_rows(&layer_inputs, moved_row, 1, hidden_size), moved_row)?;
    assert_eq!((boarded.board.row_count, boarded.board.version), (1, 2));
    boarded.position_offset = 1;
    model.prefill(&kernels, &stream, &mut boarded, &mut scratch, &token_ids[moved_row + 1..])?;
    let (boarded_logits, reference_logits) = (boarded.logits.to_host_vec(&stream)?, reference.logits.to_host_vec(&stream)?);

    let max_difference = (0..boarded_logits.len()).map(|index| (boarded_logits[index] - reference_logits[index]).abs()).fold(0.0f32, f32::max);
    println!("board row vs cache row: logits max abs diff {max_difference:.4}");
    // other rows are earlier in the softmax sum and the board GEMM runs on one row: close, not bitwise
    assert_close("board logits", &boarded_logits, &reference_logits, 0.25, 2e-2);
    Ok(())
}

/// Decode must read the board as prefill does: the rows after the board, prefilled or stepped one token at a time,
/// end at the same logits up to the BF16-vs-f32 gap of `prefill_matches_token_by_token`, and much nearer than stepping
/// them with the board left out.
#[test]
fn decode_reads_board_as_prefill_does() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let token_ids = prompt_ids()?;
    let hidden_size = model.cfg.hidden_size;
    let moved_row = token_ids.len() / 2;

    let mut scratch = PrefillScratch::new(&model, MAX_PROMPT, &stream)?;
    scratch.layer_inputs = Some(vec![vec![0.0; MAX_PROMPT * hidden_size]; model.cfg.num_hidden_layers]);
    model.prefill(&kernels, &stream, &mut GpuState::new(&model, MAX_CTX, &stream)?, &mut scratch, &token_ids)?;
    let layer_inputs = scratch.layer_inputs.take().ok_or("layer inputs not captured")?;
    let moved_rows = captured_rows(&layer_inputs, moved_row, 1, hidden_size);

    let mut prefilled = GpuState::new(&model, MAX_CTX, &stream)?;
    prefill_moved_row(&model, &kernels, &stream, &mut scratch, &mut prefilled, &token_ids, moved_row, &moved_rows)?;
    let mut stepped = GpuState::new(&model, MAX_CTX, &stream)?;
    let mut stepped_without_board = GpuState::new(&model, MAX_CTX, &stream)?;
    for state in [&mut stepped, &mut stepped_without_board] {
        model.prefill(&kernels, &stream, state, &mut scratch, &token_ids[..moved_row])?;
        state.position_offset = 1;
    }
    stepped.board.write(&model, &kernels, &stream, &stepped.rope_table, &moved_rows, moved_row)?;
    for &token_id in &token_ids[moved_row + 1..] {
        model.forward(&kernels, &stream, &mut stepped, token_id)?;
        model.forward(&kernels, &stream, &mut stepped_without_board, token_id)?;
    }

    let prefilled_logits = prefilled.logits.to_host_vec(&stream)?;
    let max_difference = |state: &GpuState| -> Result<f32, Box<dyn std::error::Error>> {
        let logits = state.logits.to_host_vec(&stream)?;
        Ok((0..logits.len()).map(|index| (logits[index] - prefilled_logits[index]).abs()).fold(0.0f32, f32::max))
    };
    let (board_difference, control_difference) = (max_difference(&stepped)?, max_difference(&stepped_without_board)?);
    println!("stepped vs prefilled over the board: logits max abs diff {board_difference:.4}, stepped without the board {control_difference:.4}");
    assert_close("stepped logits", &stepped.logits.to_host_vec(&stream)?, &prefilled_logits, 0.5, 5e-2);
    assert_eq!(argmax(&stepped.logits.to_host_vec(&stream)?), argmax(&prefilled_logits), "top-1");
    assert!(board_difference < control_difference / 2.0, "stepping does not read the board");
    Ok(())
}

/// A captured token graph reads the board's row count on device: a board rewritten, then cleared, after capture is
/// what the next replay attends to, bit for bit as the same token without a graph (live updates, LLD §4.6).
#[test]
fn token_graph_sees_board_rewrite() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let token_ids = prompt_ids()?;
    let hidden_size = model.cfg.hidden_size;
    let moved_row = token_ids.len() / 2;

    let mut scratch = PrefillScratch::new(&model, MAX_PROMPT, &stream)?;
    scratch.layer_inputs = Some(vec![vec![0.0; MAX_PROMPT * hidden_size]; model.cfg.num_hidden_layers]);
    model.prefill(&kernels, &stream, &mut GpuState::new(&model, MAX_CTX, &stream)?, &mut scratch, &token_ids)?;
    let layer_inputs = scratch.layer_inputs.take().ok_or("layer inputs not captured")?;
    let (moved_rows, rewritten_rows) = (captured_rows(&layer_inputs, moved_row, 1, hidden_size), captured_rows(&layer_inputs, 0, 3, hidden_size));

    let mut graphed = GpuState::new(&model, MAX_CTX, &stream)?;
    let mut direct = GpuState::new(&model, MAX_CTX, &stream)?;
    for state in [&mut graphed, &mut direct] {
        prefill_moved_row(&model, &kernels, &stream, &mut scratch, state, &token_ids, moved_row, &moved_rows)?;
    }
    let settings = SampleSettings { temperature: 0.0, top_p: 1.0, seed: 0 };
    let mut graph = TokenGraph::capture(&stream, &mut graphed, |state| {
        enqueue_sample(&kernels, &stream, state, &settings)?;
        model.enqueue_token(&kernels, &stream, state)
    })?;

    for (label, rewrite) in [("rewritten", Some(&rewritten_rows)), ("cleared", None)] {
        for state in [graph.state(), &mut direct] {
            match rewrite {
                Some(board_rows) => state.board.write(&model, &kernels, &stream, &state.rope_table, board_rows, moved_row)?,
                None => state.board.clear(&stream)?,
            }
        }
        let next_token = argmax(&direct.logits.to_host_vec(&stream)?);
        assert_eq!(graph.replay(&stream)?, next_token, "{label}: sampled token");
        model.forward(&kernels, &stream, &mut direct, next_token)?;
        assert_eq!(graph.state().logits.to_host_vec(&stream)?, direct.logits.to_host_vec(&stream)?, "{label}: logits");
    }
    Ok(())
}
