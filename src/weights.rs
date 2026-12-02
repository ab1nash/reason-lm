use half::bf16;
use memmap2::Mmap;
use std::path::{Path, PathBuf};
use std::fs::File;
use safetensors::{Dtype, SafeTensors};

use crate::config::Config;
use crate::error::{Error, Result};

pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<bf16>
}

pub struct Layer {
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub o: Matrix,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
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

// turn BF16 into Vec<bg16>
// if we ever support other dtypes in the future add
// parse logic for them here.
fn read_bf16(shards: &[SafeTensors], tensor_name: &str, expected_shape: &[usize]) -> Result<Vec<bf16>> {
    let stored_tensor = shards.iter().find_map(|shard| shard.tensor(tensor_name).ok())
        .ok_or_else(|| Error::Missing(tensor_name.to_string()))?;
    if stored_tensor.dtype() != Dtype::BF16 {
        return Err(Error::Dtype(format!("{tensor_name}:{:?}", stored_tensor.dtype())));
    }
    if stored_tensor.shape() != expected_shape {
        return Err(Error::Shape(format!("{tensor_name}: got {:?}, want {expected_shape:?}", stored_tensor.shape())));
    }

    Ok(stored_tensor.data().chunks_exact(2).map(|bf16_bytes|
    bf16::from_le_bytes([bf16_bytes[0], bf16_bytes[1]])).collect())
}

// turn BF16 into Vec<f32>
// if we ever support other dtypes in the future add
// parse logic for them here.
fn read_bf16_vec(shards: &[SafeTensors], tensor_name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let stored_tensor = shards.iter().find_map(|shard| shard.tensor(tensor_name).ok())
        .ok_or_else(|| Error::Missing(tensor_name.to_string()))?;
    if stored_tensor.dtype() != Dtype::BF16 {
        return Err(Error::Dtype(format!("{tensor_name}:{:?}", stored_tensor.dtype())));
    }
    if stored_tensor.shape() != expected_shape {
        return Err(Error::Shape(format!("{tensor_name}: got {:?}, want {expected_shape:?}", stored_tensor.shape())));
    }

    Ok(stored_tensor.data().chunks_exact(2).map(|bf16_bytes|
    bf16::from_le_bytes([bf16_bytes[0], bf16_bytes[1]]).to_f32()).collect())
}

// parse matrix (stored as a sequence of rows anyway)
fn read_bf16_matrix(shards: &[SafeTensors], tensor_name: &str, rows: usize, cols: usize) -> Result<Matrix> {
    Ok(Matrix {rows, cols, data: read_bf16(shards, tensor_name, &[rows, cols])? })
}

// Ideally, we dont need to pass sizes as params all the time, as
// long as we ensure that config file matches the safetensor file.
// Doing this is also a poor design choice. But let's keep them here for
// the sake of learning.
impl Model {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = Config::load(&dir.join("config.json"))?;
        // one model.safetensors, or model-0000N-of-0000M.safetensors shards
        let mut shard_paths = std::fs::read_dir(dir)?
            .map(|entry| entry.map(|entry| entry.path()))
            .collect::<std::io::Result<Vec<PathBuf>>>()?;
        shard_paths.retain(|path| path.extension().is_some_and(|extension| extension == "safetensors"));
        shard_paths.sort();
        if shard_paths.is_empty() {
            return Err(Error::Missing(format!("no .safetensors files in {}", dir.display())));
        }
        // mapped bytes must outlive the SafeTensors views that borrow them
        let shard_bytes = shard_paths.iter().map(|path| {
            let shard_file = File::open(path)?;
            unsafe {Mmap::map(&shard_file)}
        }).collect::<std::io::Result<Vec<Mmap>>>()?;
        let shards = shard_bytes.iter().map(|bytes| SafeTensors::deserialize(bytes))
            .collect::<std::result::Result<Vec<SafeTensors>, _>>()?;
        let token_embeddings = read_bf16_matrix(&shards, "model.embed_tokens.weight", cfg.vocab_size, cfg.hidden_size)?;
        
        // qwen2 has q/k/v biases, qwen3 has per-head q/k norms instead
        let has_attention_bias = cfg.model_type == "qwen2";
        let query_width = cfg.num_attention_heads * cfg.head_dim();
        let kv_width = cfg.num_key_value_heads * cfg.head_dim();
        let layers = (0..cfg.num_hidden_layers).map(
            |layer_idx| {
                let layer_prefix = format!("model.layers.{layer_idx}");
                let weight_matrix = |module: &str, rows, cols| read_bf16_matrix(&shards, &format!("{layer_prefix}.{module}.weight"), rows, cols);
                let bias_vec = |module: &str, bias_len| -> Result<Option<Vec<f32>>> {
                    if has_attention_bias { read_bf16_vec(&shards, &format!("{layer_prefix}.{module}.bias"), &[bias_len]).map(Some) } else { Ok(None) }
                };
                let head_norm_vec = |module: &str| -> Result<Option<Vec<f32>>> {
                    if has_attention_bias { Ok(None) } else { read_bf16_vec(&shards, &format!("{layer_prefix}.{module}.weight"), &[cfg.head_dim()]).map(Some) }
                };
                let norm_vec = |module: &str| read_bf16_vec(&shards, &format!("{layer_prefix}.{module}.weight"), &[cfg.hidden_size]);
                Ok(Layer {
                    attn_norm: norm_vec("input_layernorm")?,
                    q: weight_matrix("self_attn.q_proj", query_width, cfg.hidden_size)?,
                    q_bias: bias_vec("self_attn.q_proj", query_width)?,
                    k: weight_matrix("self_attn.k_proj", kv_width, cfg.hidden_size)?,
                    k_bias: bias_vec("self_attn.k_proj", kv_width)?,
                    v: weight_matrix("self_attn.v_proj", kv_width, cfg.hidden_size)?,
                    v_bias: bias_vec("self_attn.v_proj", kv_width)?,
                    o: weight_matrix("self_attn.o_proj", cfg.hidden_size, query_width)?,
                    mlp_norm: norm_vec("post_attention_layernorm")?,
                    gate: weight_matrix("mlp.gate_proj", cfg.intermediate_size, cfg.hidden_size)?,
                    up: weight_matrix("mlp.up_proj", cfg.intermediate_size, cfg.hidden_size)?,
                    down: weight_matrix("mlp.down_proj", cfg.hidden_size, cfg.intermediate_size)?,
                    q_norm: head_norm_vec("self_attn.q_norm")?,
                    k_norm: head_norm_vec("self_attn.k_norm")?
                })
            }
        ).collect::<Result<Vec<_>>>()?;
        let final_norm = read_bf16_vec(&shards, "model.norm.weight", &[cfg.hidden_size])?;

        Ok(Model {cfg, token_embeddings, layers, final_norm})

    }

    pub fn print_param_stats(self: &Self) -> () {

        println!("{} model family", self.cfg.model_type);
        let token_params: usize = self.token_embeddings.data.len();
        let opt_len = |values: &Option<Vec<f32>>| values.as_ref().map_or(0, Vec::len);
        let attn_params: usize = self.layers.iter().map(
            |l| {
                l.attn_norm.len()
                + l.q.data.len() + opt_len(&l.q_bias) + opt_len(&l.q_norm)
                + l.k.data.len() + opt_len(&l.k_bias) + opt_len(&l.k_norm)
                + l.v.data.len() + opt_len(&l.v_bias)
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
