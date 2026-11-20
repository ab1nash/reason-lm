//! What the engine's prompt pass leaves for the host side (design/LLD.md §4.1). One prefill of the whole prompt with
//! an empty board keeps what the edge read and the slot features need, for every row: the read never sees a board.
//! The buffers are allocated once and reused prompt after prompt.

/// The prompt pass: the residual entering every layer, and the identity layers' attention inputs.
/// Every buffer holds `positions` rows; rows `token_count..` are left from older prompts.
pub struct PromptPass {
    pub token_count: usize,
    pub hidden_size: usize,
    /// per layer, [positions, hidden]: the residual entering it (index 0 = embeddings, HF `hidden_states[layer]`)
    pub layer_inputs: Vec<Vec<f32>>,
    /// ascending; `queries[index]` and `keys[index]` belong to `identity_layers[index]`
    pub identity_layers: Vec<usize>,
    /// [positions, q_heads * head_dim] BF16 bits, after QK-norm and RoPE, as attention reads them
    pub queries: Vec<Vec<u16>>,
    /// [positions, kv_heads * head_dim] BF16 bits, the cache rows
    pub keys: Vec<Vec<u16>>,
    pub head_dim: usize,
    /// query heads per kv head
    pub group_size: usize,
}

impl PromptPass {
    /// Rows every buffer holds: the longest prompt.
    pub fn positions(&self) -> usize {
        self.layer_inputs[0].len() / self.hidden_size
    }

    /// The residual after `layer` (HF `hidden_states[layer + 1]`), [positions, hidden].
    pub fn layer_output(&self, layer: usize) -> &[f32] {
        &self.layer_inputs[layer + 1]
    }
}

#[cfg(feature = "gpu")]
mod gpu_pass {
    use super::PromptPass;
    use crate::error::{Error, Result};
    use crate::gpu::Kernels;
    use crate::gpu::model::{GpuState, PrefillScratch, QueryProbe, copy_rows_to_host};
    use crate::gpu::weights::GpuModel;
    use cuda_core::CudaStream;
    use std::mem::take;

    impl PromptPass {
        /// Capture buffers for prompts of up to `positions` tokens.
        pub fn new(model: &GpuModel, identity_layers: Vec<usize>, positions: usize) -> Self {
            let cfg = &model.cfg;
            let key_width = cfg.num_key_value_heads * cfg.head_dim();
            PromptPass {
                token_count: 0,
                hidden_size: cfg.hidden_size,
                layer_inputs: vec![vec![0.0; positions * cfg.hidden_size]; cfg.num_hidden_layers],
                queries: vec![vec![0; positions * cfg.attention_width()]; identity_layers.len()],
                keys: vec![vec![0; positions * key_width]; identity_layers.len()],
                identity_layers,
                head_dim: cfg.head_dim(),
                group_size: cfg.num_attention_heads / cfg.num_key_value_heads,
            }
        }

        /// Runs `token_ids` from position 0 on `state` (restarted: empty board, no offset) and captures every row.
        /// Leaves the prompt in the cache and the plain model's next-token logits in `state.logits`.
        pub fn run(&mut self, model: &GpuModel, kernels: &Kernels, stream: &CudaStream, state: &mut GpuState,
                   scratch: &mut PrefillScratch, token_ids: &[u32]) -> Result<()> {
            if token_ids.is_empty() || token_ids.len() > self.positions() {
                return Err(Error::OutOfBounds(format!("prompt of {} tokens, the prompt pass holds {}", token_ids.len(), self.positions())));
            }
            state.restart(stream)?;
            scratch.layer_inputs = Some(take(&mut self.layer_inputs));
            scratch.query_probe = Some(QueryProbe { layers: self.identity_layers.clone(), rows: take(&mut self.queries) });
            let prefill_result = model.prefill(kernels, stream, state, scratch, token_ids);
            let (Some(layer_inputs), Some(query_probe)) = (scratch.layer_inputs.take(), scratch.query_probe.take()) else {
                unreachable!("both captures are set above")
            };
            (self.layer_inputs, self.queries) = (layer_inputs, query_probe.rows);
            prefill_result?;

            self.token_count = token_ids.len();
            let key_width = model.cfg.num_key_value_heads * self.head_dim;
            for probe_index in 0..self.identity_layers.len() {
                let layer_index = self.identity_layers[probe_index];
                copy_rows_to_host(stream, &state.k_cache[layer_index], key_width, self.token_count, &mut self.keys[probe_index], 0)?;
            }
            Ok(())
        }
    }
}
