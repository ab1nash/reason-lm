//! Exact ablation: per sample, the change in the answer's loss when one block stops seeing the stated conclusion.
//! The prefix up to the conclusion's end is prefilled once; each cut prefills only the rows after it (rows before the
//! conclusion cannot see it), at the same cache rows and positions. First per (layer, head) with every row type cut,
//! then per row type for the heads whose effect clears `fine_threshold`.
use serde::{Deserialize, Serialize};
use std::path::Path;
use cuda_core::CudaStream;
use crate::error::{Error, Result};
use crate::gpu::Kernels;
use crate::gpu::model::{AttentionCut, GpuState, PrefillScratch};
use crate::gpu::weights::GpuModel;

/// Row types of `items/slot_mining.py`: 0 = rows up to the conclusion's end (never cut), then statement end, entity,
/// predicate, other thought token, answer tail.
pub const ROW_TYPE_COUNT: usize = 6;
const VERDICTS: [&str; 3] = ["True", "False", "Unknown"];
const MAX_PROMPT_CHUNK: usize = 512;

/// One line of `samples.jsonl`.
#[derive(Deserialize)]
pub struct MiningSample {
    pub id: String,
    pub kind: String,
    pub group: usize,
    pub token_ids: Vec<u32>,
    /// the conclusion's token rows, start..end
    pub span: [usize; 2],
    pub row_types: Vec<u32>,
    pub label: String,
    /// " True", " False", " Unknown"
    pub answer_token_ids: [u32; 3],
}

/// A head refined per row type: cut loss minus plain loss, indexed by row type (0 is never cut, left at 0).
#[derive(Serialize)]
pub struct HeadByRowType {
    pub layer: usize,
    pub head: usize,
    pub by_row_type: Vec<f32>,
}

/// One line of `utility.jsonl`. A utility is the loss with the block cut minus the plain loss, on the gold label:
/// positive where reading the conclusion helps the answer, negative where it hurts.
#[derive(Serialize)]
pub struct SampleUtility {
    pub id: String,
    pub kind: String,
    pub group: usize,
    pub plain_loss: f32,
    pub plain_logits: [f32; 3],
    /// [layers * heads], layer-major, every row type cut
    pub by_head: Vec<f32>,
    pub refined: Vec<HeadByRowType>,
}

pub fn read_samples(path: &Path) -> Result<Vec<MiningSample>> {
    let file_text = std::fs::read_to_string(path)?;
    file_text.lines().filter(|line| !line.trim().is_empty()).map(|line| Ok(serde_json::from_str(line)?)).collect()
}

/// The model's buffers for one sample at a time, reused sample after sample.
pub struct Miner<'gpu> {
    model: &'gpu GpuModel,
    kernels: &'gpu Kernels,
    stream: &'gpu CudaStream,
    state: GpuState,
    scratch: PrefillScratch,
}

impl<'gpu> Miner<'gpu> {
    pub fn new(model: &'gpu GpuModel, kernels: &'gpu Kernels, stream: &'gpu CudaStream, max_ctx: usize) -> Result<Self> {
        let mut scratch = PrefillScratch::new(model, MAX_PROMPT_CHUNK, stream)?;
        let word_count = model.cfg.num_hidden_layers * model.cfg.num_attention_heads;
        scratch.cut = Some(AttentionCut::new(stream, word_count, 0, 0, &vec![0; max_ctx])?);
        Ok(Miner { model, kernels, stream, state: GpuState::new(model, max_ctx, stream)?, scratch })
    }

    fn cut(&mut self) -> &mut AttentionCut {
        self.scratch.cut.as_mut().expect("Miner::new sets the cut")
    }

    /// Cross-entropy of the three verdict logits against the label, and the logits, with the current cut, after
    /// prefilling the sample's rows from the conclusion's end onward.
    fn suffix_loss(&mut self, sample: &MiningSample, label_index: usize) -> Result<(f32, [f32; 3])> {
        self.state.position = sample.span[1];
        self.model.prefill(self.kernels, self.stream, &mut self.state, &mut self.scratch, &sample.token_ids[sample.span[1]..])?;
        let logits = self.state.logits.to_host_vec(self.stream)?;
        let verdict_logits = sample.answer_token_ids.map(|token_id| logits[token_id as usize]);
        let max_logit = verdict_logits.iter().cloned().fold(f32::MIN, f32::max);
        let log_sum = max_logit + verdict_logits.iter().map(|logit| (logit - max_logit).exp()).sum::<f32>().ln();
        Ok((log_sum - verdict_logits[label_index], verdict_logits))
    }

    fn cut_loss(&mut self, sample: &MiningSample, label_index: usize, layer: usize, head: usize, row_type_mask: u32) -> Result<f32> {
        let head_count = self.model.cfg.num_attention_heads;
        let stream = self.stream;
        let cut = self.cut();
        let mut words = vec![0; cut.words.len()];
        words[layer * head_count + head] = row_type_mask;
        cut.set_words(stream, &words)?;
        Ok(self.suffix_loss(sample, label_index)?.0)
    }

    pub fn sample_utility(&mut self, sample: &MiningSample, fine_threshold: f32) -> Result<SampleUtility> {
        let [span_start, span_end] = sample.span;
        let token_count = sample.token_ids.len();
        if span_start >= span_end || span_end >= token_count || sample.row_types.len() != token_count || token_count > self.state.max_ctx {
            return Err(Error::Shape(format!("sample {}: span {span_start}..{span_end}, {} row types, {token_count} tokens, max {}",
                sample.id, sample.row_types.len(), self.state.max_ctx)));
        }
        let label_index = VERDICTS.iter().position(|verdict| *verdict == sample.label)
            .ok_or_else(|| Error::Missing(format!("sample {}: label {}", sample.id, sample.label)))?;
        let (layer_count, head_count) = (self.model.cfg.num_hidden_layers, self.model.cfg.num_attention_heads);

        let mut padded_types = sample.row_types.clone();
        padded_types.resize(self.state.max_ctx, 0);
        let stream = self.stream;
        let cut = self.cut();
        cut.row_types.copy_from_host(stream, &padded_types)?;
        (cut.key_start, cut.key_end) = (span_start, span_end);
        let no_cut = vec![0; cut.words.len()];
        cut.set_words(stream, &no_cut)?;

        self.state.restart(self.stream)?;
        self.model.prefill(self.kernels, self.stream, &mut self.state, &mut self.scratch, &sample.token_ids[..span_end])?;
        let (plain_loss, plain_logits) = self.suffix_loss(sample, label_index)?;

        let every_cut_type = ((1u32 << ROW_TYPE_COUNT) - 1) & !1;
        let mut by_head = Vec::with_capacity(layer_count * head_count);
        for layer in 0..layer_count {
            for head in 0..head_count {
                by_head.push(self.cut_loss(sample, label_index, layer, head, every_cut_type)? - plain_loss);
            }
        }
        let mut refined = Vec::new();
        for layer in 0..layer_count {
            for head in 0..head_count {
                if by_head[layer * head_count + head].abs() < fine_threshold {
                    continue;
                }
                let mut by_row_type = vec![0.0; ROW_TYPE_COUNT];
                for row_type in 1..ROW_TYPE_COUNT {
                    by_row_type[row_type] = self.cut_loss(sample, label_index, layer, head, 1 << row_type)? - plain_loss;
                }
                refined.push(HeadByRowType { layer, head, by_row_type });
            }
        }
        Ok(SampleUtility { id: sample.id.clone(), kind: sample.kind.clone(), group: sample.group, plain_loss, plain_logits, by_head, refined })
    }
}
