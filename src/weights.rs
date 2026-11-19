use crate::config::Config;
use crate::error::{Error, Result};
use half::bf16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use safetensors::tensor::TensorView;
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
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
    // Qwen2 only
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    // Qwen3 only: RMSNorm gain for every q and k head, `head_dim` long
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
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

#[derive(Deserialize)]
struct CheckpointIndex {
    // tensor name -> shard file name
    weight_map: HashMap<String, String>
}

/// Maps the checkpoint's safetensors files: `model.safetensors`, or every
/// shard listed in `model.safetensors.index.json` (Qwen3-1.7B ships two).
/// Mapped, not read: the f32 copies made from them already fill most of RAM.
pub fn map_checkpoint_files(dir: &Path) -> Result<Vec<Mmap>> {
    let file_names: BTreeSet<String> = if dir.join("model.safetensors").exists() {
        BTreeSet::from(["model.safetensors".to_string()])
    } else {
        let index: CheckpointIndex = serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
        index.weight_map.into_values().collect()
    };
    file_names.iter().map(|file_name| {
        let file = File::open(dir.join(file_name))?;
        // safe as long as nothing rewrites the checkpoint while it is mapped
        Ok(unsafe { Mmap::map(&file)? })
    }).collect()
}

pub fn parse_checkpoint_files(checkpoint_files: &[Mmap]) -> Result<Vec<SafeTensors<'_>>> {
    checkpoint_files.iter().map(|file_bytes| Ok(SafeTensors::deserialize(file_bytes)?)).collect()
}

// looks the tensor up in whichever shard holds it
fn checked_bf16_tensor<'data>(checkpoint: &[SafeTensors<'data>], tensor_name: &str, expected_shape: &[usize]) -> Result<TensorView<'data>> {
    let stored_tensor = checkpoint.iter().find_map(|shard| shard.tensor(tensor_name).ok())
        .ok_or_else(|| Error::Missing(tensor_name.to_string()))?;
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
pub fn read_bf16_vec(checkpoint: &[SafeTensors], tensor_name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    Ok(checked_bf16_tensor(checkpoint, tensor_name, expected_shape)?.data().chunks_exact(2).map(|bf16_bytes|
    bf16::from_le_bytes([bf16_bytes[0], bf16_bytes[1]]).to_f32()).collect())
}

/// Same checks as `read_bf16_vec`, but keeps the raw BF16 bits for upload.
pub fn read_bf16_bits(checkpoint: &[SafeTensors], tensor_name: &str, expected_shape: &[usize]) -> Result<Vec<u16>> {
    Ok(checked_bf16_tensor(checkpoint, tensor_name, expected_shape)?.data().chunks_exact(2).map(|bf16_bytes|
    u16::from_le_bytes([bf16_bytes[0], bf16_bytes[1]])).collect())
}

// probe tables are f32, unlike the model's BF16 weights
pub fn read_f32_vec(tables: &SafeTensors, tensor_name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let stored_tensor = tables.tensor(tensor_name)?;
    if stored_tensor.dtype() != Dtype::F32 {
        return Err(Error::Dtype(format!("{tensor_name}:{:?}", stored_tensor.dtype())));
    }
    if stored_tensor.shape() != expected_shape {
        return Err(Error::Shape(format!("{tensor_name}: got {:?}, want {expected_shape:?}", stored_tensor.shape())));
    }
    Ok(stored_tensor.data().chunks_exact(4).map(|f32_bytes|
    f32::from_le_bytes([f32_bytes[0], f32_bytes[1], f32_bytes[2], f32_bytes[3]])).collect())
}

// parse matrix (stored as a sequence of rows anyway)
fn read_bf16_matrix(checkpoint: &[SafeTensors], tensor_name: &str, rows: usize, cols: usize) -> Result<Matrix> {
    Ok(Matrix {rows, cols, data: read_bf16_vec(checkpoint, tensor_name, &[rows, cols])? })
}

// Ideally, we dont need to pass sizes as params all the time, as
// long as we ensure that config file matches the safetensor file.
// Doing this is also a poor design choice. But let's keep them here for
// the sake of learning.
impl Model {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = Config::load(&dir.join("config.json"))?;
        let checkpoint_files = map_checkpoint_files(dir)?;
        let checkpoint = parse_checkpoint_files(&checkpoint_files)?;
        let token_embeddings = read_bf16_matrix(&checkpoint, "model.embed_tokens.weight", cfg.vocab_size, cfg.hidden_size)?;
        let (attention_width, kv_width) = (cfg.attention_width(), cfg.num_key_value_heads * cfg.head_dim());
        let layers = (0..cfg.num_hidden_layers).map(
            |layer_idx| {
                let layer_prefix = format!("model.layers.{layer_idx}");
                let weight_matrix = |module: &str, rows, cols| read_bf16_matrix(&checkpoint, &format!("{layer_prefix}.{module}.weight"), rows, cols);
                let bias_vec = |module: &str, bias_len| -> Result<Option<Vec<f32>>> {
                    if !cfg.has_qkv_bias() {
                        return Ok(None);
                    }
                    Ok(Some(read_bf16_vec(&checkpoint, &format!("{layer_prefix}.{module}.bias"), &[bias_len])?))
                };
                let head_norm_vec = |module: &str| -> Result<Option<Vec<f32>>> {
                    if !cfg.has_qk_norm() {
                        return Ok(None);
                    }
                    Ok(Some(read_bf16_vec(&checkpoint, &format!("{layer_prefix}.{module}.weight"), &[cfg.head_dim()])?))
                };
                let norm_vec = |module: &str| read_bf16_vec(&checkpoint, &format!("{layer_prefix}.{module}.weight"), &[cfg.hidden_size]);
                Ok(Layer {
                    attn_norm: norm_vec("input_layernorm")?,
                    q: weight_matrix("self_attn.q_proj", attention_width, cfg.hidden_size)?,
                    q_bias: bias_vec("self_attn.q_proj", attention_width)?,
                    q_norm: head_norm_vec("self_attn.q_norm")?,
                    k: weight_matrix("self_attn.k_proj", kv_width, cfg.hidden_size)?,
                    k_bias: bias_vec("self_attn.k_proj", kv_width)?,
                    k_norm: head_norm_vec("self_attn.k_norm")?,
                    v: weight_matrix("self_attn.v_proj", kv_width, cfg.hidden_size)?,
                    v_bias: bias_vec("self_attn.v_proj", kv_width)?,
                    o: weight_matrix("self_attn.o_proj", cfg.hidden_size, attention_width)?,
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
        let optional_len = |values: &Option<Vec<f32>>| values.as_ref().map_or(0, Vec::len);
        let attn_params: usize = self.layers.iter().map(
            |l| {
                l.attn_norm.len()
                + l.q.data.len() + optional_len(&l.q_bias) + optional_len(&l.q_norm)
                + l.k.data.len() + optional_len(&l.k_bias) + optional_len(&l.k_norm)
                + l.v.data.len() + optional_len(&l.v_bias)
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
