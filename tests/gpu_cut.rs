#![cfg(feature = "gpu")]
mod common;

use std::path::PathBuf;
use common::*;
use cuda_core::CudaStream;
use reason_lm::gpu::Kernels;
use reason_lm::gpu::model::{AttentionCut, GpuState, PrefillScratch};
use reason_lm::gpu::weights::GpuModel;
use tokenizers::Tokenizer;

const MAX_CTX: usize = 256;
const MAX_PROMPT: usize = 128;
const SPAN_ROWS: usize = 4;
const PROMPT: &str = "<|im_start|>user\nSam is a cat. Every cat is a mammal. Every mammal is warm. Is Sam warm? \
Answer True, False or Unknown.<|im_end|>\n<|im_start|>assistant\n";
/// rows after the cut span; rows up to its end keep type 0
const AFTER_SPAN: u32 = 1;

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

fn max_abs_difference(got: &[f32], want: &[f32]) -> f32 {
    (0..got.len()).map(|index| (got[index] - want[index]).abs()).fold(0.0f32, f32::max)
}

/// The cut span (rows span_start..span_start + SPAN_ROWS), its row types, and the rows after it cut in the heads
/// set in each layer's head mask.
fn span_cut(model: &GpuModel, stream: &CudaStream, span_start: usize, layer_heads: Vec<u32>) -> Result<AttentionCut, Box<dyn std::error::Error>> {
    let span_end = span_start + SPAN_ROWS;
    let row_types: Vec<u32> = (0..MAX_CTX).map(|position| if position < span_end { 0 } else { AFTER_SPAN }).collect();
    assert_eq!(layer_heads.len(), model.cfg.num_hidden_layers);
    let head_count = model.cfg.num_attention_heads;
    let mut cut = AttentionCut::new(stream, layer_heads.len() * head_count, span_start, span_end, &row_types)?;
    let words: Vec<u32> = (0..layer_heads.len() * head_count)
        .map(|word_index| if (layer_heads[word_index / head_count] >> (word_index % head_count)) & 1 != 0 { 1 << AFTER_SPAN } else { 0 })
        .collect();
    cut.set_words(stream, &words)?;
    Ok(cut)
}

fn prefill_logits(model: &GpuModel, kernels: &Kernels, stream: &CudaStream, scratch: &mut PrefillScratch, token_ids: &[u32])
                  -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut state = GpuState::new(model, MAX_CTX, stream)?;
    model.prefill(kernels, stream, &mut state, scratch, token_ids)?;
    Ok(state.logits.to_host_vec(stream)?)
}

/// A cut with no head in any layer must leave prefill bit for bit the plain model.
#[test]
fn empty_cut_is_plain_model() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let token_ids = prompt_ids()?;
    let mut scratch = PrefillScratch::new(&model, MAX_PROMPT, &stream)?;

    let plain_logits = prefill_logits(&model, &kernels, &stream, &mut scratch, &token_ids)?;
    scratch.cut = Some(span_cut(&model, &stream, token_ids.len() / 3, vec![0; model.cfg.num_hidden_layers])?);
    let cut_logits = prefill_logits(&model, &kernels, &stream, &mut scratch, &token_ids)?;
    assert_eq!(cut_logits, plain_logits);
    Ok(())
}

/// Every head of every layer cut off a span, at every row after it, must give what skipping the span gives: the same
/// tokens at the same positions, with the span's rows never in the cache. One head cut must move the logits too.
#[test]
fn full_cut_matches_skipped_span() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let token_ids = prompt_ids()?;
    let span_start = token_ids.len() / 3;
    let layer_count = model.cfg.num_hidden_layers;
    let all_heads = (1u32 << model.cfg.num_attention_heads) - 1;
    let mut scratch = PrefillScratch::new(&model, MAX_PROMPT, &stream)?;

    let plain_logits = prefill_logits(&model, &kernels, &stream, &mut scratch, &token_ids)?;
    let mut skipped = GpuState::new(&model, MAX_CTX, &stream)?;
    model.prefill(&kernels, &stream, &mut skipped, &mut scratch, &token_ids[..span_start])?;
    skipped.position_offset = SPAN_ROWS;
    model.prefill(&kernels, &stream, &mut skipped, &mut scratch, &token_ids[span_start + SPAN_ROWS..])?;
    let skipped_logits = skipped.logits.to_host_vec(&stream)?;

    scratch.cut = Some(span_cut(&model, &stream, span_start, vec![all_heads; layer_count])?);
    let cut_logits = prefill_logits(&model, &kernels, &stream, &mut scratch, &token_ids)?;
    let mut one_head = vec![0; layer_count];
    one_head[layer_count / 2] = 1;
    scratch.cut = Some(span_cut(&model, &stream, span_start, one_head)?);
    let one_head_logits = prefill_logits(&model, &kernels, &stream, &mut scratch, &token_ids)?;

    let (cut_difference, plain_difference) = (max_abs_difference(&cut_logits, &skipped_logits), max_abs_difference(&plain_logits, &skipped_logits));
    println!("full cut vs skipped span: logits max abs diff {cut_difference:.4}, plain vs skipped {plain_difference:.4}, \
              one head vs plain {:.4}", max_abs_difference(&one_head_logits, &plain_logits));
    // key tiles fall at other cache rows, so the softmax sums in another order: close, not bitwise
    assert_close("cut logits", &cut_logits, &skipped_logits, 0.25, 2e-2);
    assert_eq!(argmax(&cut_logits), argmax(&skipped_logits), "top-1");
    assert!(cut_difference < plain_difference / 4.0, "the cut does not remove the span");
    assert_ne!(one_head_logits, plain_logits, "one cut head changes nothing");
    Ok(())
}
