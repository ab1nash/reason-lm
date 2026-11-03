use crate::config::Config;
use crate::error::{Error, Result};
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use safetensors::tensor::TensorView;
use std::path::Path;

pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>
}

pub struct Layer {
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub o: Matrix,
    pub q_bias: Vec<f32>,
    pub k_bias: Vec<f32>,
    pub v_bias: Vec<f32>,
    pub attn_norm: Vec<f32>,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
    pub mlp_norm: Vec<f32>,
}

pub struct Model {
    pub cfg: Config,
    pub token_embeddings: Matrix,
    pub layers: Vec<Layer>,
    pub final_norm: Vec<f32>
}

fn checked_bf16_tensor<'data>(checkpoint: &'data SafeTensors, tensor_name: &str, expected_shape: &[usize]) -> Result<TensorView<'data>> {
    let stored_tensor = checkpoint.tensor(tensor_name)?;
    if stored_tensor.dtype() != Dtype::BF16 {
        return Err(Error::Dtype(format!("{tensor_name}:{:?}", stored_tensor.dtype())));
    }
    if stored_tensor.shape() != expected_shape {
        return Err(Error::Shape(format!("{tensor_name}: got {:?}, want {expected_shape:?}", stored_tensor.shape())));
    }
    Ok(stored_tensor)
}

// turn BF16 into Vec<f32>
// if we ever support other dtypes in the future add
// parse logic for them here.
pub fn read_bf16_vec(checkpoint: &SafeTensors, tensor_name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    Ok(checked_bf16_tensor(checkpoint, tensor_name, expected_shape)?.data().chunks_exact(2).map(|bf16_bytes|
    bf16::from_le_bytes([bf16_bytes[0], bf16_bytes[1]]).to_f32()).collect())
}

/// Same checks as `read_bf16_vec`, but keeps the raw BF16 bits for upload.
pub fn read_bf16_bits(checkpoint: &SafeTensors, tensor_name: &str, expected_shape: &[usize]) -> Result<Vec<u16>> {
    Ok(checked_bf16_tensor(checkpoint, tensor_name, expected_shape)?.data().chunks_exact(2).map(|bf16_bytes|
    u16::from_le_bytes([bf16_bytes[0], bf16_bytes[1]])).collect())
}

// parse matrix (stored as a sequence of rows anyway)
fn read_bf16_matrix(checkpoint: &SafeTensors, tensor_name: &str, rows: usize, cols: usize) -> Result<Matrix> {
    Ok(Matrix {rows, cols, data: read_bf16_vec(checkpoint, tensor_name, &[rows, cols])? })
}

// Ideally, we dont need to pass sizes as params all the time, as
// long as we ensure that config file matches the safetensor file.
// Doing this is also a poor design choice. But let's keep them here for
// the sake of learning.
impl Model {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = Config::load(&dir.join("config.json"))?;
        let checkpoint_bytes = std::fs::read(&dir.join("model.safetensors"))?;
        let checkpoint = SafeTensors::deserialize(&checkpoint_bytes)?;
        let token_embeddings = read_bf16_matrix(&checkpoint, "model.embed_tokens.weight", cfg.vocab_size, cfg.hidden_size)?;
        let layers = (0..cfg.num_hidden_layers).map(
            |layer_idx| {
                let layer_prefix = format!("model.layers.{layer_idx}");
                let weight_matrix = |module: &str, rows, cols| read_bf16_matrix(&checkpoint, &format!("{layer_prefix}.{module}.weight"), rows, cols);
                let bias_vec = |module: &str, bias_len| read_bf16_vec(&checkpoint, &format!("{layer_prefix}.{module}.bias"), &[bias_len]);
                let norm_vec = |module: &str| read_bf16_vec(&checkpoint, &format!("{layer_prefix}.{module}.weight"), &[cfg.hidden_size]);
                Ok(Layer {
                    attn_norm: norm_vec("input_layernorm")?,
                    q: weight_matrix("self_attn.q_proj", cfg.hidden_size, cfg.hidden_size)?,
                    q_bias: bias_vec("self_attn.q_proj", cfg.hidden_size)?,
                    k: weight_matrix("self_attn.k_proj", cfg.num_key_value_heads * cfg.head_dim(), cfg.hidden_size)?,
                    k_bias: bias_vec("self_attn.k_proj", cfg.num_key_value_heads * cfg.head_dim())?,
                    v: weight_matrix("self_attn.v_proj", cfg.num_key_value_heads * cfg.head_dim(), cfg.hidden_size)?,
                    v_bias: bias_vec("self_attn.v_proj", cfg.num_key_value_heads * cfg.head_dim())?,
                    o: weight_matrix("self_attn.o_proj", cfg.hidden_size, cfg.hidden_size)?,
                    mlp_norm: norm_vec("post_attention_layernorm")?,
                    gate: weight_matrix("mlp.gate_proj", cfg.intermediate_size, cfg.hidden_size)?,
                    up: weight_matrix("mlp.up_proj", cfg.intermediate_size, cfg.hidden_size)?,
                    down: weight_matrix("mlp.down_proj", cfg.hidden_size, cfg.intermediate_size)?,
                })
            }
        ).collect::<Result<Vec<_>>>()?;
        let final_norm = read_bf16_vec(&checkpoint, "model.norm.weight", &[cfg.hidden_size])?;

        Ok(Model {cfg, token_embeddings, layers, final_norm})

    }

    pub fn print_param_stats(self: &Self) -> () {

        println!("{} model family", self.cfg.model_type);
        let token_params: usize = self.token_embeddings.data.len();
        let attn_params: usize = self.layers.iter().map(
            |l| {
                l.attn_norm.len()
                + l.q.data.len() + l.q_bias.len()
                + l.k.data.len() + l.k_bias.len()
                + l.v.data.len() + l.v_bias.len()
                + l.o.data.len()
            }
        ).sum();
        let mlp_params: usize = self.layers.iter().map(|l| {
            l.mlp_norm.len() + l.up.data.len()
            + l.down.data.len() + l.gate.data.len()
        }).sum();

        println!("{token_params} tokens");
        println!("{attn_params} attn pms");
        println!("{mlp_params} mlp pms");
    }

}
