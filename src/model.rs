use crate::error::{Error, Result};
use crate::weights::Model;
use crate::ops::{linear, rmsnorm, rope, silu, softmax};

pub struct State {
    max_ctx: usize,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    residual: Vec<f32>,
    scratch_residual: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    // QK-norm writes each head here, then copies it back
    normed_head: Vec<f32>,
    attn: Vec<f32>,
    scores: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    block_out: Vec<f32>,
    pub logits: Vec<f32>,
    // tokens already in the KV cache, i.e. the position of the next token
    pub position: usize,
    // ------------for tests------------
    // opt-in probe: residual after each layer, filled by forward when Some
    pub layer_outputs: Option<Vec<Vec<f32>>>,
    // gauge check: added to the RoPE index only, cache rows still use pos
    pub position_offset: usize
}

impl State {
    pub fn new(model: &Model, max_ctx: usize) -> Self {
        let cfg = &model.cfg;
        let hidden_size = cfg.hidden_size;
        let (num_kv_heads, head_dim) = (cfg.num_key_value_heads, cfg.head_dim());
        let imd_size = cfg.intermediate_size;
        let zeros = |len| vec![0.0; len];

        State {
            max_ctx,
            k_cache: vec![zeros(max_ctx * num_kv_heads * head_dim); cfg.num_hidden_layers],
            v_cache: vec![zeros(max_ctx * num_kv_heads * head_dim); cfg.num_hidden_layers],
            attn: zeros(cfg.attention_width()),
            residual: zeros(hidden_size),
            scratch_residual: zeros(hidden_size),
            block_out: zeros(hidden_size),
            q: zeros(cfg.attention_width()),
            k: zeros(num_kv_heads * head_dim),
            v: zeros(num_kv_heads * head_dim),
            normed_head: zeros(head_dim),
            gate: zeros(imd_size),
            up: zeros(imd_size),
            scores: zeros(max_ctx),
            logits: zeros(cfg.vocab_size),
            position: 0,
            layer_outputs: None,
            position_offset: 0
        } 
    }
}


impl Model {

    // forward pass for one token at state.position, then advances it
    pub fn forward(&self, state: &mut State, token_id: u32) -> Result<()> {
        let pos = state.position;
        if pos >= state.max_ctx {
            return Err(Error::OutOfBounds(format!("pos {pos} is over max context {}", state.max_ctx)));
        }

        let cfg = &self.cfg;
        let (head_dim, num_kv_heads, group_size) = (cfg.head_dim(), cfg.num_key_value_heads, cfg.group_size());
        let hidden_size = cfg.hidden_size;

        // tokenid -> embedding
        let embedding_start = token_id as usize * hidden_size;
        state.residual.copy_from_slice(&self.token_embeddings.data[embedding_start..embedding_start + hidden_size]);

        // run forward pass
        for (idx, layer) in self.layers.iter().enumerate() {
            // norm and update q,k,v for this layer
            rmsnorm(&mut state.scratch_residual, &state.residual, &layer.attn_norm, cfg.rms_norm_eps);
            linear(&mut state.q, &layer.q, layer.q_bias.as_deref(),  &state.scratch_residual);
            linear(&mut state.k, &layer.k, layer.k_bias.as_deref(), &state.scratch_residual);
            linear(&mut state.v, &layer.v, layer.v_bias.as_deref(), &state.scratch_residual);

            // QK-norm (Qwen3), then add position angles to heads
            for head in state.q.chunks_exact_mut(head_dim) {
                if let Some(q_norm) = &layer.q_norm {
                    rmsnorm(&mut state.normed_head, head, q_norm, cfg.rms_norm_eps);
                    head.copy_from_slice(&state.normed_head);
                }
                rope(head, pos + state.position_offset, cfg.rope_theta);
            }
            for head in state.k.chunks_exact_mut(head_dim) {
                if let Some(k_norm) = &layer.k_norm {
                    rmsnorm(&mut state.normed_head, head, k_norm, cfg.rms_norm_eps);
                    head.copy_from_slice(&state.normed_head);
                }
                rope(head, pos + state.position_offset, cfg.rope_theta);
            }
            ///// cache code
            let kv_row_width = head_dim * num_kv_heads; // 64 * 2
            let cache_row_start = pos * kv_row_width;
            state.k_cache[idx][cache_row_start..cache_row_start + kv_row_width].copy_from_slice(&state.k);
            state.v_cache[idx][cache_row_start..cache_row_start + kv_row_width].copy_from_slice(&state.v);
            let scale = 1.0 / (head_dim as f32).sqrt();
            for q_head in 0..cfg.num_attention_heads {
                let kv_head_offset = (q_head/group_size) * head_dim;
                let q = &state.q[q_head*head_dim .. (q_head+1)*head_dim];
                // inference is future-blind
                let scores = &mut state.scores[..=pos];
                for (score, cached_k) in 
                    scores.iter_mut().zip(state.k_cache[idx].chunks_exact(kv_row_width)) {
                        let k_head = &cached_k[kv_head_offset .. kv_head_offset+head_dim];
                        *score = q.iter().zip(k_head).map(|(qi,ki)| qi*ki).sum::<f32>() * scale;
                    }
                softmax(scores);
                // slice query head output in block output
                let q_head_output = &mut state.attn[q_head*head_dim .. (q_head+1)*head_dim];
                q_head_output.fill(0.0);

                for past_token_index in 0..=pos {
                    let attn_weight = scores[past_token_index];
                    let v_row_start = past_token_index * kv_row_width;
                    let v_head_start = v_row_start + kv_head_offset;
                    let v_head = &state.v_cache[idx][v_head_start .. v_head_start+head_dim];
                    for dim in 0..head_dim {
                        q_head_output[dim] += attn_weight * v_head[dim];
                    }
                }
            }
            ///// end cache
            
            linear(&mut state.block_out, &layer.o, None, &state.attn);
            for (res_elem, blk_elem) in state.residual.iter_mut().zip(&state.block_out) {
                *res_elem += blk_elem;
            }
            //--end attn
            
            rmsnorm(&mut state.scratch_residual, &state.residual, &layer.mlp_norm, cfg.rms_norm_eps);
            // the next two are parallel ops
            linear(&mut state.gate, &layer.gate, None, &state.scratch_residual);
            linear(&mut state.up, &layer.up, None, &state.scratch_residual);
            // swish gate
            for (gate_elem, up_elem) in state.gate.iter_mut().zip(&state.up) {
                *gate_elem = silu(*gate_elem) * up_elem;
            }
            linear(&mut state.block_out, &layer.down, None, &state.gate);
            for (res_elem, blk_elem) in state.residual.iter_mut().zip(&state.block_out) {
                *res_elem += blk_elem;
            }
            if let Some(layer_outputs) = &mut state.layer_outputs {
                layer_outputs[idx].copy_from_slice(&state.residual);
            }
        }

        // norm and build final logits
        rmsnorm(&mut state.scratch_residual, &state.residual, &self.final_norm, cfg.rms_norm_eps);
        linear(&mut state.logits, &self.token_embeddings, None, &state.scratch_residual);
        state.position += 1;
        
        Ok(())
    }
}
