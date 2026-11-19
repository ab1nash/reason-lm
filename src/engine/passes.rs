//! What the engine's GPU passes leave for the host side (design/LLD.md §4.1). The read pass runs the whole prompt
//! and keeps what the edge read needs; the prefix pass runs the text before the question and keeps the residual
//! entering every layer, for slot features. Each pass is one prefill chunk: captures hold the last chunk only.

/// The read pass of one prompt: rows after the read layer, and the identity layers' attention inputs.
pub struct ReadPass {
    pub token_count: usize,
    /// [tokens, hidden] residual after `read_layer` (HF `hidden_states[read_layer + 1]`)
    pub read_rows: Vec<f32>,
    /// ascending; `queries[index]` and `keys[index]` belong to `identity_layers[index]`
    pub identity_layers: Vec<usize>,
    /// [tokens, q_heads * head_dim] BF16 bits, after QK-norm and RoPE, as attention reads them
    pub queries: Vec<Vec<u16>>,
    /// [tokens, kv_heads * head_dim] BF16 bits, the cache rows
    pub keys: Vec<Vec<u16>>,
    pub head_dim: usize,
    /// query heads per kv head
    pub group_size: usize,
}

/// The prefix pass: per layer, the residual entering it (index 0 = embeddings, HF `hidden_states[layer]`),
/// [tokens, hidden] each.
pub struct PrefixPass {
    pub token_count: usize,
    pub layer_inputs: Vec<Vec<f32>>,
}

#[cfg(feature = "gpu")]
mod gpu_passes {
    use super::{PrefixPass, ReadPass};
    use crate::error::{Error, Result};
    use crate::gpu::Kernels;
    use crate::gpu::model::{GpuState, PrefillScratch, QueryProbe};
    use crate::gpu::weights::GpuModel;
    use cuda_core::CudaStream;

    fn check_one_chunk(token_ids: &[u32], scratch: &PrefillScratch) -> Result<()> {
        if token_ids.is_empty() || token_ids.len() > scratch.max_prompt {
            return Err(Error::OutOfBounds(format!("prompt of {} tokens, one prefill chunk holds {}", token_ids.len(), scratch.max_prompt)));
        }
        Ok(())
    }

    /// Runs `token_ids` from position 0 on `state` (restarted) and keeps the read layer's rows and the identity
    /// layers' queries and keys.
    pub fn read_pass(model: &GpuModel, kernels: &Kernels, stream: &CudaStream, state: &mut GpuState, scratch: &mut PrefillScratch,
                     token_ids: &[u32], read_layer: usize, identity_layers: &[usize]) -> Result<ReadPass> {
        check_one_chunk(token_ids, scratch)?;
        let cfg = &model.cfg;
        let (token_count, hidden_size) = (token_ids.len(), cfg.hidden_size);
        let query_width = cfg.attention_width();
        let key_width = cfg.num_key_value_heads * cfg.head_dim();
        state.restart();
        scratch.layer_outputs = Some(vec![vec![0.0; scratch.max_prompt * hidden_size]; cfg.num_hidden_layers]);
        scratch.query_probe = Some(QueryProbe::new(identity_layers.to_vec(), model, scratch.max_prompt));
        let prefill_result = model.prefill(kernels, stream, state, scratch, token_ids);
        let (Some(mut layer_outputs), Some(query_probe)) = (scratch.layer_outputs.take(), scratch.query_probe.take()) else {
            unreachable!("both captures are set above")
        };
        prefill_result?;

        let mut read_rows = std::mem::take(&mut layer_outputs[read_layer]);
        read_rows.truncate(token_count * hidden_size);
        let mut queries = query_probe.rows;
        for layer_queries in &mut queries {
            layer_queries.truncate(token_count * query_width);
        }
        let mut keys = Vec::with_capacity(identity_layers.len());
        for &layer_index in identity_layers {
            let mut layer_keys = state.k_cache[layer_index].to_host_vec(stream)?;
            layer_keys.truncate(token_count * key_width);
            keys.push(layer_keys);
        }
        Ok(ReadPass {
            token_count, read_rows, identity_layers: identity_layers.to_vec(), queries, keys,
            head_dim: cfg.head_dim(), group_size: cfg.num_attention_heads / cfg.num_key_value_heads,
        })
    }

    /// Runs `prefix_ids` from position 0 on `state` (restarted) and keeps the residual entering every layer. The
    /// prefix stays in the cache, so the question can follow it.
    pub fn prefix_pass(model: &GpuModel, kernels: &Kernels, stream: &CudaStream, state: &mut GpuState, scratch: &mut PrefillScratch,
                       prefix_ids: &[u32]) -> Result<PrefixPass> {
        check_one_chunk(prefix_ids, scratch)?;
        let cfg = &model.cfg;
        let (token_count, hidden_size) = (prefix_ids.len(), cfg.hidden_size);
        state.restart();
        scratch.layer_inputs = Some(vec![vec![0.0; scratch.max_prompt * hidden_size]; cfg.num_hidden_layers]);
        let prefill_result = model.prefill(kernels, stream, state, scratch, prefix_ids);
        let Some(mut layer_inputs) = scratch.layer_inputs.take() else { unreachable!("the capture is set above") };
        prefill_result?;
        for layer_rows in &mut layer_inputs {
            layer_rows.truncate(token_count * hidden_size);
        }
        Ok(PrefixPass { token_count, layer_inputs })
    }
}

#[cfg(feature = "gpu")]
pub use gpu_passes::{prefix_pass, read_pass};
