#![cfg(feature = "gpu")]
mod common;

use std::path::PathBuf;
use common::*;
use cuda_core::CudaStream;
use reason_lm::gpu::graph::BatchGraph;
use reason_lm::gpu::kernels::ops::batch::BATCH;
use reason_lm::gpu::model::{BatchEndTokens, GpuBatchState, GpuState, PrefillScratch};
use reason_lm::gpu::weights::GpuModel;
use tokenizers::Tokenizer;

const MAX_CTX: usize = 512;
const PROMPT: &str = "<|im_start|>system\nYou are Qwen2. You are a helpful assistant.<|im_end|>\n\
<|im_start|>user\nExplain in a few sentences why the sky looks blue during the day but turns red and orange at sunset. \
Mention how sunlight interacts with the atmosphere and which wavelengths are scattered the most.<|im_end|>\n\
<|im_start|>assistant\n";
const GREEDY_STEPS: usize = 20;

fn model_dir() -> PathBuf {
    let model_name = if cfg!(feature = "qwen3") { "qwen3-1.7b" } else { "qwen2.5-0.5b-instruct" };
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../models").join(model_name)
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_index = 0;
    for index in 1..logits.len() {
        if logits[index] > logits[best_index] {
            best_index = index;
        }
    }
    best_index as u32
}

/// Prefill (tensor cores, chunked, split over two calls) must leave the same logits and KV cache as
/// token-by-token decode: same top-1, close logits, same greedy continuation.
#[test]
fn prefill_matches_token_by_token() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let tokenizer = Tokenizer::from_file(model_dir().join("tokenizer.json")).map_err(|error| error.to_string())?;
    let token_ids = tokenizer.encode(PROMPT, false).map_err(|error| error.to_string())?.get_ids().to_vec();

    let mut stepped = GpuState::new(&model, MAX_CTX, &stream)?;
    for &token_id in &token_ids {
        model.forward(&kernels, &stream, &mut stepped, token_id)?;
    }
    // 32-row chunks and a split at 37: covers padded tiles, chunking, and attention to earlier cache rows
    let mut batched = GpuState::new(&model, MAX_CTX, &stream)?;
    let mut scratch = PrefillScratch::new(&model, 32, &stream)?;
    let split = 37;
    model.prefill(&kernels, &stream, &mut batched, &mut scratch, &token_ids[..split])?;
    model.prefill(&kernels, &stream, &mut batched, &mut scratch, &token_ids[split..])?;
    assert_eq!(batched.position, stepped.position);

    let stepped_logits = stepped.logits.to_host_vec(&stream)?;
    let batched_logits = batched.logits.to_host_vec(&stream)?;
    assert_eq!(argmax(&batched_logits), argmax(&stepped_logits), "top-1 after prompt");
    let max_difference = (0..batched_logits.len()).map(|index| (batched_logits[index] - stepped_logits[index]).abs()).fold(0.0f32, f32::max);
    println!("prompt {} tokens, prefill vs stepped logits max abs diff {max_difference:.4}", token_ids.len());
    // prefill rounds every GEMM input to BF16, decode keeps f32: loose on purpose
    assert_close("prefill logits", &batched_logits, &stepped_logits, 0.5, 5e-2);

    let mut stepped_ids = Vec::new();
    let mut batched_ids = Vec::new();
    for _ in 0..GREEDY_STEPS {
        stepped_ids.push(argmax(&stepped.logits.to_host_vec(&stream)?));
        batched_ids.push(argmax(&batched.logits.to_host_vec(&stream)?));
        model.forward(&kernels, &stream, &mut stepped, stepped_ids[stepped_ids.len() - 1])?;
        model.forward(&kernels, &stream, &mut batched, batched_ids[batched_ids.len() - 1])?;
    }
    let decode_text = |reply_ids: &[u32]| tokenizer.decode(reply_ids, false).map_err(|error| error.to_string());
    assert_eq!(decode_text(&batched_ids)?, decode_text(&stepped_ids)?);
    Ok(())
}

const BATCH_NEW_TOKENS: usize = 16;

/// Steps until every row is done. Rows stop on device, so the step count only bounds the loop.
fn run_until_done(graph: &mut BatchGraph, stream: &CudaStream) -> TestResult {
    for _ in 0..=BATCH_NEW_TOKENS {
        if graph.all_done(stream)? {
            return Ok(());
        }
        graph.step(stream)?;
    }
    assert!(graph.all_done(stream)?, "rows still running after {BATCH_NEW_TOKENS} steps");
    Ok(())
}

/// Batch-32 greedy decode (cuBLASLt, BF16 GEMM inputs). A row in the full batch must equal the same prompt
/// run alone (exact: rows are independent). Against single-stream f32 decode, BF16 inputs make near ties
/// possible, so: same first token everywhere, same full sequence on at least 90% of rows.
#[test]
fn batch_matches_single_stream() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let tokenizer = Tokenizer::from_file(model_dir().join("tokenizer.json")).map_err(|error| error.to_string())?;
    let special_id = |token_text: &str| tokenizer.token_to_id(token_text).ok_or(format!("no token {token_text}"));
    let end_tokens = BatchEndTokens { first: special_id("<|im_end|>")?, second: special_id("<|endoftext|>")? };
    let mut prompts = Vec::with_capacity(BATCH);
    for index in 0..BATCH {
        let prompt = format!("<|im_start|>user\nWhat is {index} + {}?<|im_end|>\n<|im_start|>assistant\n", 7 * index);
        prompts.push(tokenizer.encode(prompt, false).map_err(|error| error.to_string())?.get_ids().to_vec());
    }
    let mut scratch = PrefillScratch::new(&model, 64, &stream)?;

    let mut single_stream = Vec::with_capacity(BATCH);
    for prompt in &prompts {
        let mut state = GpuState::new(&model, MAX_CTX, &stream)?;
        model.prefill(&kernels, &stream, &mut state, &mut scratch, prompt)?;
        let mut generated = Vec::new();
        for _ in 0..BATCH_NEW_TOKENS {
            let next_token_id = argmax(&state.logits.to_host_vec(&stream)?);
            generated.push(next_token_id);
            if next_token_id == end_tokens.first || next_token_id == end_tokens.second {
                break;
            }
            model.forward(&kernels, &stream, &mut state, next_token_id)?;
        }
        single_stream.push(generated);
    }

    let mut full_batch = GpuBatchState::new(&model, MAX_CTX, &stream)?;
    for batch_row in 0..BATCH {
        model.prefill_batch_row(&kernels, &stream, &mut full_batch, &mut scratch, batch_row, &prompts[batch_row], BATCH_NEW_TOKENS)?;
    }
    model.enqueue_batch_logits(&kernels, &stream, &mut full_batch)?;
    let mut full_graph = BatchGraph::capture(&stream, &mut full_batch, |batch| model.enqueue_batch_step(&kernels, &stream, batch, &end_tokens))?;
    run_until_done(&mut full_graph, &stream)?;
    let mut batched = Vec::with_capacity(BATCH);
    for batch_row in 0..BATCH {
        batched.push(full_graph.generated_tokens(&stream, batch_row, prompts[batch_row].len())?);
    }
    drop(full_graph); // Qwen3's batch KV cache is ~1.9 GB: two at once crowd an 8 GB card

    // isolation: each row alone (every other row done) in a second batch state, one captured graph reused
    let mut solo_batch = GpuBatchState::new(&model, MAX_CTX, &stream)?;
    let mut solo_graph = BatchGraph::capture(&stream, &mut solo_batch, |batch| model.enqueue_batch_step(&kernels, &stream, batch, &end_tokens))?;
    for batch_row in 0..BATCH {
        solo_graph.batch().done.copy_from_host(&stream, &[1u32; BATCH])?;
        model.prefill_batch_row(&kernels, &stream, solo_graph.batch(), &mut scratch, batch_row, &prompts[batch_row], BATCH_NEW_TOKENS)?;
        model.enqueue_batch_logits(&kernels, &stream, solo_graph.batch())?;
        run_until_done(&mut solo_graph, &stream)?;
        let alone = solo_graph.generated_tokens(&stream, batch_row, prompts[batch_row].len())?;
        assert_eq!(batched[batch_row], alone, "row {batch_row}: full batch vs alone");
    }

    let mut matching_rows = 0;
    for batch_row in 0..BATCH {
        assert_eq!(batched[batch_row][0], single_stream[batch_row][0], "row {batch_row}: first token");
        if batched[batch_row] == single_stream[batch_row] {
            matching_rows += 1;
            continue;
        }
        let longer_length = batched[batch_row].len().max(single_stream[batch_row].len());
        let first_difference = (0..longer_length).find(|&step| batched[batch_row].get(step) != single_stream[batch_row].get(step)).unwrap_or(0);
        let decode_text = |reply_ids: &[u32]| tokenizer.decode(reply_ids, false).map_err(|error| error.to_string());
        println!("row {batch_row} differs at step {first_difference}:\n  batch  {:?}\n  single {:?}",
                 decode_text(&batched[batch_row])?, decode_text(&single_stream[batch_row])?);
    }
    println!("batch vs single stream: {matching_rows}/{BATCH} rows identical");
    assert!(matching_rows * 10 >= BATCH * 9, "only {matching_rows}/{BATCH} rows match single-stream greedy");
    Ok(())
}
