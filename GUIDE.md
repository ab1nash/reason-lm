# Guide: Qwen2.5-0.5B-Instruct inference

Plan: CPU reference first (plain Rust, f32). Then port op by op to cuda-oxide. CPU code = oracle for GPU kernels.
Each step has: Why, How, Watch out, Rust design, Done when.

## Step 0: Project layout

Why

- Small modules = each piece testable alone.
- One file per concern. Easy to swap CPU op for GPU op later.

How

- `config.rs`: parse config.json into `Config`.
- `weights.rs`: build typed `Model` struct from views.
- `ops.rs`: linear, rmsnorm, rope, silu, softmax. Pure functions.
- `model.rs`: forward pass + KV cache.
- `sampler.rs`: argmax, temperature, top-k, top-p.
- `chat.rs`: stdin loop, prompt template, tokenizer.
- `main.rs`

Code (`Cargo.toml` additions, CPU side)

```toml
serde = { version = "1", features = ["derive"] }
serde_json = "1"
safetensors = "0.6"
half = "2"
tokenizers = "0.23"
```

Code (`src/lib.rs`)

```rust
pub mod config;
pub mod error;
pub mod model;
pub mod ops;
pub mod sample;
pub mod weights;
```

Code (`src/bin/chat.rs` imports)

```rust
use loader::{model::State, sampler::Sampler, weights::Model};
```

Code (`error.rs`, one error type for whole crate)

```rust
use std::fmt;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Json(serde_json::Error),
    SafeTensors(safetensors::SafeTensorError),
    OutOfBounds(String),
    Dtype(String),
    Shape(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Json(e) => write!(f, "json: {e}"),
            Error::SafeTensors(e) => write!(f, "safetensors: {e}"),
            Error::OutOfBounds(s) => write!(f, "out of bounds: {s}"),
            Error::Dtype(s) => write!(f, "unsupported dtype: {s}"),
            Error::Shape(s) => write!(f, "bad shape: {s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self { Error::Io(e) }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self { Error::Json(e) }
}

impl From<safetensors::SafeTensorError> for Error {
    fn from(e: safetensors::SafeTensorError) -> Self { Error::SafeTensors(e) }
}
```

Watch out

- `mod load-model;` invalid. Module names use underscore: `load_model`.
- Two `main` functions in one binary not allowed. Use `src/bin/`.

Rust design

- Library crate (`lib.rs`) + thin binaries. Tests live in library.
- Public API small. Keep helpers private.

Done when

- [x] `cargo oxide build` passes with empty module stubs.
- [x] Each module has one clear job in one sentence.

## Step 1: Read config.json

Why

- Shapes come from config. Hard-coded numbers rot. Wrong model = silent garbage.
- Config tells you: layers, heads, KV heads, hidden size, vocab, eps, rope theta, tied embeddings.

How

- `serde` + `serde_json`. Struct with `#[derive(Deserialize)]`. Pick only fields you need.
- Derive: `head_dim = hidden_size / num_attention_heads` (64).
- Derive: `group = num_attention_heads / num_key_value_heads` (7).

Code (`config.rs`)

```rust
use crate::error::{Error, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
pub struct Config {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let cfg: Config = serde_json::from_slice(&std::fs::read(path)?)?;
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        if self.model_type != "qwen2" {
            return Err(Error::Shape(format!("model_type {} is not qwen2", self.model_type)));
        }
        if !self.tie_word_embeddings {
            return Err(Error::Shape("untied lm_head not supported".into()));
        }
        if self.hidden_size % self.num_attention_heads != 0
            || self.num_attention_heads % self.num_key_value_heads != 0
        {
            return Err(Error::Shape("heads do not divide evenly".into()));
        }
        Ok(())
    }

    pub fn head_dim(&self) -> usize { self.hidden_size / self.num_attention_heads }
    pub fn group(&self) -> usize { self.num_attention_heads / self.num_key_value_heads }
}
```

Quick check (print derived dims, expect 64, 2, 7):

```rust
let cfg = Config::load(Path::new("../models/qwen2.5-0.5b-instruct/config.json"))?;
println!("{} {} {}", cfg.head_dim(), cfg.num_key_value_heads, cfg.group());
```

Serde ignores JSON keys not in the struct. So listing only needed fields is fine.

Watch out

- Check `hidden_size % num_attention_heads == 0`. Check `heads % kv_heads == 0`.
- Check `model_type == "qwen2"`. Check `tie_word_embeddings`. Other models differ.
- `eos_token_id` in config is one id. `generation_config.json` lists two (151645, 151643). Stop on both.
- `max_position_embeddings` 32768. KV cache for full length = ~800 MB f32. Cap your own context (e.g. 2048).

Rust design

- Return `Result<Config, Error>`. No `unwrap` in library code.
- Validate in one `Config::validate()`. Fail early with clear message.
- Config immutable after load.

Done when

- [x] Print derived dims. Match: 64, 128, 7.
- [x] Wrong model_type gives clear error, not panic.

## Step 2: Read safetensors file

Why

- File = 8-byte length (for n) + JSON header of length n + raw bytes. Header says where each tensor lives.
- The `safetensors` crate parses and validates all of it (length, offsets, overflow, shape vs bytes).

How

- `cargo add safetensors`.
- `SafeTensors::deserialize(&bytes)` borrows the bytes, no copy.
- `st.tensor(name)` gives a `TensorView`: `dtype()`, `shape()`, `data()`.
- Missing name = `SafeTensorError::TensorNotFound(name)`. Already named, no custom variant.
- Print name, dtype, shape. Expect 290 tensors, all `BF16`.
- Sanity: 24 layers x 12 tensors + token_embeddings + final norm = 290.

Inspect the file (expect 290 lines):

```rust
let bytes = std::fs::read("../models/qwen2.5-0.5b-instruct/model.safetensors")?;
let st = SafeTensors::deserialize(&bytes)?;
for (name, t) in st.tensors() { println!("{name} {:?} {:?}", t.dtype(), t.shape()); }
println!("{} tensors", st.len());
```

Watch out

- No `lm_head.weight` in this file. Output head = `model.embed_tokens.weight` (tied).

Done when

- [x] 290 tensors listed. Names and shapes match what you read.

## Step 3: Load weights into typed model

- Step 2 gave us an index: tensor name -> raw BF16 bytes inside the file buffer. Nothing is usable for math yet.
- Step 3 copies every tensor out of that buffer into our own Rust structs holding plain `f32` numbers. After this step the file bytes are thrown away. The forward pass only ever touches the structs.
- Every token inside the model is a vector of 896 numbers (`hidden_size`). Every weight tensor is some transformation of such vectors.
- A weight matrix with shape `[out, in]` turns an `in`-long vector into an `out`-long vector. It is stored as **one flat list**, row after row: element (row `o`, column `i`) sits at index `o * in + i`.
- A transformer layer (we have 24) has two halves: attention (q, k, v, o matrices) and an MLP (gate, up, down matrices), each preceded by a norm (a vector of 896 scale factors).
- Attention splits its work into heads. Think of a head as one small independent attention unit working on a slice of 64 numbers (`head_dim` = 896 / 14 heads = 64).
  - q ("query") has 14 heads: 14 x 64 = 896 numbers. So `q_proj` is `[896, 896]`.
  - k ("key") and v ("value") normally also have 14 heads. This model saves memory by giving them only 2 heads (`num_key_value_heads`): 2 x 64 = 128 numbers. So `k_proj` and `v_proj` are `[128, 896]`: they squeeze 896 numbers down to 128.
  - The 14 query heads share the 2 key/value heads: 14 / 2 = 7 query heads per kv head (`group`). This sharing is called grouped-query attention (GQA). You do not need to use it in this step, just know why k and v are smaller than q.
  - `o_proj` takes the 896 attention output back to 896.
- Tied embeddings: the `token_embeddings` matrix `[151936, 896]` has one row per vocabulary token. Input side: token id -> its row = the starting vector. Output side: the model needs a score for each of the 151936 tokens, which is "multiply final 896-vector by a `[151936, 896]` matrix". Tied means that output matrix is the same numbers as `token_embeddings`, so the file stores it once and there is no `lm_head.weight`. We reuse `token_embeddings` later in Step 6.

What to do

1. Decide how to get the file bytes: `std::fs::read` (simple, 1 GB in RAM) or `memmap2` (no copy, OS pages lazily). Start with `read`.
2. Write a helper that loads one tensor by name. Given a name and the shape you expect, it must: find the tensor, check it is BF16, check its shape equals what you expect, then convert each 2-byte value to `f32` (BF16 is the top 16 bits of an f32, so nothing is lost: `f32::from_bits((u16 as u32) << 16)`, or `half::bf16::to_f32`).
3. Define the structs: `Matrix` (rows, cols, flat data), `Layer` (one field per tensor listed below), `Model` (config, token_embeddings, list of layers, final norm).
4. Write `Model::load`: read config, read bytes, parse, then fill every field using the helper. Compute expected shapes from the config (`hidden_size`, `num_key_value_heads * head_dim()`, `intermediate_size`) instead of typing numbers, so a wrong file fails loudly.
5. Check it worked with the parameter count and spot check at the end of this step.

Tensors to load, as `[out, in]` (h = 896, kv = 128, ff = 4864)

- `model.embed_tokens.weight`: `[151936, 896]`. Token embeddings, also the output head.
- Per layer `model.layers.{i}.`, for i in 0..24:
  - `input_layernorm.weight`: `[896]`. Scales the vector before attention.
  - `self_attn.q_proj.weight` `[896, 896]` and `.bias` `[896]`.
  - `self_attn.k_proj.weight` `[128, 896]` and `.bias` `[128]`.
  - `self_attn.v_proj.weight` `[128, 896]` and `.bias` `[128]`.
  - `self_attn.o_proj.weight`: `[896, 896]`, no bias.
  - `post_attention_layernorm.weight`: `[896]`. Scales the vector before the MLP.
  - `mlp.gate_proj.weight` `[4864, 896]`, `mlp.up_proj.weight` `[4864, 896]`: expand 896 to 4864.
  - `mlp.down_proj.weight`: `[896, 4864]`. Shrinks back to 896.
- `model.norm.weight`: `[896]`. Final scaling before the output head.

Code (`weights.rs`)

```rust
use crate::config::Config;
use crate::error::{Error, Result};
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use std::path::Path;

pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub q: Matrix,
    pub q_bias: Vec<f32>,
    pub k: Matrix,
    pub k_bias: Vec<f32>,
    pub v: Matrix,
    pub v_bias: Vec<f32>,
    pub o: Matrix,
    pub mlp_norm: Vec<f32>,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

pub struct Model {
    pub cfg: Config,
    pub token_embeddings: Matrix,
    pub layers: Vec<Layer>,
    pub final_norm: Vec<f32>,
}

/// BF16 tensor to f32.
fn read_bf16_vec(checkpoint: &SafeTensors, tensor_name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let stored_tensor = checkpoint.tensor(tensor_name)?;
    if stored_tensor.dtype() != Dtype::BF16 {
        return Err(Error::Dtype(format!("{tensor_name}: {:?}", stored_tensor.dtype())));
    }
    if stored_tensor.shape() != expected_shape {
        return Err(Error::Shape(format!("{tensor_name}: got {:?}, want {expected_shape:?}", stored_tensor.shape())));
    }
    Ok(stored_tensor.data().chunks_exact(2).map(|bf16_bytes| bf16::from_le_bytes([bf16_bytes[0], bf16_bytes[1]]).to_f32()).collect())
}

fn read_bf16_matrix(checkpoint: &SafeTensors, tensor_name: &str, rows: usize, cols: usize) -> Result<Matrix> {
    Ok(Matrix { rows, cols, data: read_bf16_vec(checkpoint, tensor_name, &[rows, cols])? })
}

impl Model {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = Config::load(&dir.join("config.json"))?;
        let safetensors_bytes = std::fs::read(dir.join("model.safetensors"))?;
        let checkpoint = SafeTensors::deserialize(&safetensors_bytes)?;

        let token_embeddings = read_bf16_matrix(&checkpoint, "model.embed_tokens.weight", cfg.vocab_size, cfg.hidden_size)?;
        let layers = (0..cfg.num_hidden_layers)
            .map(|layer_idx| {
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
            })
            .collect::<Result<Vec<_>>>()?;
        let final_norm = read_bf16_vec(&checkpoint, "model.norm.weight", &[cfg.hidden_size])?;
        Ok(Model { cfg, token_embeddings, layers, final_norm })
    }
}
```

Loading takes a few seconds. `safetensors_bytes` (1 GB) drops at end of `load`. Peak RAM ~3 GB.

Param count check:

```rust
let n = model.token_embeddings.data.len()
    + model.final_norm.len()
    + model.layers.iter().map(|l| {
        l.attn_norm.len() + l.mlp_norm.len()
            + l.q.data.len() + l.q_bias.len()
            + l.k.data.len() + l.k_bias.len()
            + l.v.data.len() + l.v_bias.len()
            + l.o.data.len()
            + l.gate.data.len() + l.up.data.len() + l.down.data.len()
    }).sum::<usize>();
println!("{n} params"); // ~494M
```

Watch out

- Assert each shape against config. Wrong shape now = easy error. Later = nonsense text.
- Layout is row-major `[out, in]`. `y[o] = sum_i W[o*in + i] * x[i]`. Do not transpose by habit.
- f32 copy = ~2 GB RAM. Fine on CPU. On GPU keep BF16 (1 GB). VRAM is 8 GB.
- BF16 is exact in f32. No precision loss converting up.
- `memmap2` needs `unsafe`. File changed by another process = undefined behavior. Prefer `read` first. Simple.
- Weight names have exactly these spellings. One typo = `MissingTensor`.
- Sum element count of unique tensors. Expect ~494M.

Rust design

- Use structs with named fields, not a `HashMap<String, Vec<f32>>`. With a map, a misspelled name only fails at runtime; with a struct field it fails at compile time.
- `Matrix` stores `rows`, `cols` and the flat data together, so later code never has to guess a shape.
- `Model` owns all the weights. The forward pass only borrows it (`&Model`), so nothing is copied per token.
- `Model::load(path) -> Result<Model>` does all the reading and checking in one place. If it returns `Ok`, every tensor is present and the right shape.
- Do not `clone()` weight vectors (they are huge). Pass `&[f32]` slices.

Done when

- [x] Param count ~494M.
- [ ] Spot check: first 5 values of token_embeddings row 0 match Python `safetensors` output.
- [ ] Missing tensor gives named error.

## Step 4: Tokenizer and chat template

Why

- Model reads integers, not text. Wrong ids = wrong model input.
- Chat template shapes behavior. Instruct model without template rambles.

How

- Add `tokenizers` crate (HF CPU tokenizer, not candle). `Tokenizer::from_file(tokenizer.json)`.
- `encode(text, false)` gives ids. `decode(ids, true)` gives text.
- Prompt format:

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
{message}<|im_end|>
<|im_start|>assistant
```

- Special ids: `<|im_start|>` 151644, `<|im_end|>` 151645, `<|endoftext|>` 151643. Look up with `token_to_id`, do not hard-code.

Code (tokenizer)

```rust
use tokenizers::Tokenizer;

let tk = Tokenizer::from_file(dir.join("tokenizer.json"))?;
let im_end = tk.token_to_id("<|im_end|>").unwrap(); // 151645
let eos = [im_end, tk.token_to_id("<|endoftext|>").unwrap()]; // 151645, 151643

let ids = tk.encode("<|im_start|>user\nhi<|im_end|>\n", false)?.get_ids().to_vec();
println!("{ids:?}"); // compare with Python
let text = tk.decode(&ids, true)?;
```

Code (template builder)

```rust
const SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

fn build_turn(user: &str, first: bool) -> String {
    let sys = if first { format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n") } else { String::new() };
    format!("{sys}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
}
```

`tokenizers` errors are `Box<dyn Error + Send + Sync>`. Make `main` return `Result<(), Box<dyn std::error::Error + Send + Sync>>` so `?` works on them.

Watch out

- Pass `add_special_tokens = false`. Template already has them.
- Newlines matter. `\n` after role name and after `<|im_end|>`.
- Vocab size in config (151936) bigger than real tokenizer vocab. Extra rows unused. Fine.
- Streaming print: decode whole reply, print only new suffix. One-token decode splits UTF-8 characters.
- Compare ids with Python tokenizer on same prompt before anything else.

Rust design

- Wrap in `struct Chat { tokenizer, eos_ids: Vec<u32> }`.
- Template building in one function `fn build_prompt(system, user) -> String`. Easy to test.

Done when

- [ ] Ids for `"<|im_start|>user\nhi<|im_end|>\n"` match Python exactly.
- [ ] Round trip `decode(encode(x)) == x` for plain ASCII.

## Step 5: Math primitives ([ops.rs](http://ops.rs))

Why

- Whole model = few ops repeated. Get each right in isolation.
- Each CPU op becomes oracle for matching GPU kernel.

How

- `linear(y, w, bias, x)`: `y[o] = dot(w_row, x) + b[o]`.
- `rmsnorm(y, x, w, eps)`: `y = x / sqrt(mean(x^2) + eps) * w`. Qwen2 uses `w`, not `1 + w`. eps 1e-6.
- `silu(x) = x / (1 + exp(-x))`.
- `softmax(v)`: subtract max, exp, divide by sum.
- `rope(head, pos, theta)`: rotate pair `(j, j + 32)` per 64-wide head. theta 1_000_000.
  - `freq_j = theta^(-2j/64)`, angle = `pos * freq_j`.
  - `a' = a cos - b sin`, `b' = b cos + a sin`.

Code (`ops.rs`)

```rust
use crate::weights::Matrix;

/// y = W x + b, W is [out, in] row-major
pub fn linear(y: &mut [f32], w: &Matrix, bias: Option<&[f32]>, x: &[f32]) {
    debug_assert_eq!(x.len(), w.cols);
    debug_assert_eq!(y.len(), w.rows);
    for (o, row) in w.data.chunks_exact(w.cols).enumerate() {
        let dot: f32 = row.iter().zip(x).map(|(a, b)| a * b).sum();
        y[o] = dot + bias.map_or(0.0, |b| b[o]);
    }
}

/// Qwen2 uses plain w, not (1 + w)
pub fn rmsnorm(y: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), w.len());
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    for ((y, x), w) in y.iter_mut().zip(x).zip(w) {
        *y = x * s * w;
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn softmax(v: &mut [f32]) {
    // diy
    // avoid overflow: subtract max from all scores
}

/// rotate_half layout: pairs are (j, j + half)
pub fn rope(head: &mut [f32], pos: usize, theta: f32) {
    let half = head.len() / 2;
    for j in 0..half {
        let freq = theta.powf(-((2 * j) as f32) / head.len() as f32);
        let (s, c) = (pos as f32 * freq).sin_cos();
        let (a, b) = (head[j], head[j + half]);
        head[j] = a * c - b * s;
        head[j + half] = b * c + a * s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_unit_weight() {
        let x = [3.0, 4.0];
        let mut y = [0.0; 2];
        rmsnorm(&mut y, &x, &[1.0, 1.0], 0.0);
        let rms = (12.5f32).sqrt(); // sqrt((9 + 16) / 2)
        assert!((y[0] - 3.0 / rms).abs() < 1e-6);
        assert!((y[1] - 4.0 / rms).abs() < 1e-6);
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut v = [1000.0, 1001.0, 999.0]; // would overflow without max-subtract
        softmax(&mut v);
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(v[1] > v[0] && v[0] > v[2]);
    }

    #[test]
    fn rope_pos_zero_is_identity() {
        let mut h = [1.0, 2.0, 3.0, 4.0];
        rope(&mut h, 0, 10000.0);
        assert_eq!(h, [1.0, 2.0, 3.0, 4.0]);
    }
}
```

Rust trap in `rope`: `-(2 * j) as f32` does not compile. Unary minus binds before `as`, and `usize` cannot be negated. Write `-((2 * j) as f32)`.

Watch out

- RoPE pairing is #1 bug source. Pairs are `(j, j+32)`. Not `(2j, 2j+1)`.
- RoPE applies after bias, to q and k only. Never to v.
- Softmax without max-subtract overflows to inf then NaN.
- Sum in f32. Long sums in bf16 lose precision.
- `x.len()` mismatch silently truncates with `zip`. Assert lengths in debug.

Rust design

- Pure functions on slices: `fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32)`.
- Caller owns output buffer. No allocation inside op.
- `debug_assert_eq!` on lengths. Free in release.
- One unit test per op with tiny hand-computed input.

Done when

- [ ] Each op has a test with known answer.
- [ ] Tests for rmsnorm, softmax, rope compare against Python on same input.

## Step 6: Forward pass for one token ([model.rs](http://model.rs))

Why

- Generating text = repeat: token in, logits out. One function does it.
- Process prompt token by token too. Slow but one code path. Batch prefill later.

How

- `residual = embed_row(token_id)`. This is the running hidden state of the token.
- Per layer:
  - `scratch_residual = rmsnorm(residual, attn_norm)`.
  - `q, k, v = linear(scratch_residual)` with bias. Shapes 896, 128, 128.
  - rope on each q head (14) and k head (2).
  - Append `k, v` to this layer's cache at position `pos`.
  - Per q head `q_head`: KV head `= q_head / 7`. Scores over cache positions `0..=pos`, scale `1/sqrt(64)`. Softmax. Weighted sum of V.
  - `residual += o_proj(att)`.
  - `scratch_residual = rmsnorm(residual, mlp_norm)`.
  - `residual += down(silu(gate(scratch_residual)) * up(scratch_residual))`.
- `residual = rmsnorm(residual, final_norm)`. `logits = token_embeddings @ residual`, shape 151936.

Naming for flat-buffer indices

The caches are flat `Vec<f32>`. One row per position, each row `num_kv_heads * head_dim` long. Index names follow one convention:

- `*_width`: a length. Example: `kv_row_width` (2 * 64 = 128).
- `*_start`: an absolute index into a flat `Vec`. Examples: `cache_row_start`, `v_row_start`, `v_head_start`.
- `*_offset`: a relative position inside a row. Example: `kv_head_offset`.
- A start plus an offset gives a slice start: `v_head_start = v_row_start + kv_head_offset`.

Code (`model.rs`)

```rust
use crate::error::{Error, Result};
use crate::ops::{linear, rmsnorm, rope, silu, softmax};
use crate::weights::Model;

pub struct State {
    max_ctx: usize,
    k_cache: Vec<Vec<f32>>, // per layer: [max_ctx * num_kv_heads * head_dim]
    v_cache: Vec<Vec<f32>>,
    residual: Vec<f32>,
    scratch_residual: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    scores: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    layer_out: Vec<f32>,
    pub logits: Vec<f32>,
}

impl State {
    pub fn new(model: &Model, max_ctx: usize) -> Self {
        let config = &model.cfg;
        let hidden_size = config.hidden_size;
        let (num_kv_heads, head_dim) = (config.num_key_value_heads, config.head_dim());
        let intermediate_size = config.intermediate_size;
        let zeros = |len| vec![0.0; len];
        State {
            max_ctx,
            k_cache: vec![zeros(max_ctx * num_kv_heads * head_dim); config.num_hidden_layers],
            v_cache: vec![zeros(max_ctx * num_kv_heads * head_dim); config.num_hidden_layers],
            residual: zeros(hidden_size),
            scratch_residual: zeros(hidden_size),
            q: zeros(hidden_size),
            k: zeros(num_kv_heads * head_dim),
            v: zeros(num_kv_heads * head_dim),
            att: zeros(hidden_size),
            scores: zeros(max_ctx),
            gate: zeros(intermediate_size),
            up: zeros(intermediate_size),
            attn_out: zeros(hidden_size),
            mlp_out: zeros(hidden_size),
            logits: zeros(config.vocab_size),
        }
    }
}

fn add_in_place(target: &mut [f32], addend: &[f32]) {
    target.iter_mut().zip(addend).for_each(|(slot, extra)| *slot += extra);
}

impl Model {
    /// One token at absolute position `pos`. Fills `state.logits`.
    pub fn forward(&self, state: &mut State, token_id: u32, pos: usize) -> Result<()> {
        if pos >= state.max_ctx {
            return Err(Error::OutOfBounds(format!("pos {pos} >= max_ctx {}", state.max_ctx)));
        }
        let config = &self.cfg;
        let (head_dim, num_kv_heads, group) = (config.head_dim(), config.num_key_value_heads, config.group());
        let hidden_size = config.hidden_size;

        let embedding_start = token_id as usize * hidden_size;
        state.residual.copy_from_slice(&self.token_embeddings.data[embedding_start..embedding_start + hidden_size]);

        for (layer_index, layer) in self.layers.iter().enumerate() {
            rmsnorm(&mut state.scratch_residual, &state.residual, &layer.attn_norm, config.rms_norm_eps);
            linear(&mut state.q, &layer.q, Some(&layer.q_bias), &state.scratch_residual);
            linear(&mut state.k, &layer.k, Some(&layer.k_bias), &state.scratch_residual);
            linear(&mut state.v, &layer.v, Some(&layer.v_bias), &state.scratch_residual);

            for head in state.q.chunks_exact_mut(head_dim).chain(state.k.chunks_exact_mut(head_dim)) {
                rope(head, pos, config.rope_theta);
            }
            //////
            let kv_row_width = num_kv_heads * head_dim;
            let cache_row_start = pos * kv_row_width;
            state.k_cache[layer_index][cache_row_start..cache_row_start + kv_row_width].copy_from_slice(&state.k);
            state.v_cache[layer_index][cache_row_start..cache_row_start + kv_row_width].copy_from_slice(&state.v);

            let scale = 1.0 / (head_dim as f32).sqrt();
            for q_head in 0..config.num_attention_heads {
                let kv_head_offset = (q_head / group) * head_dim; // this head's slice inside one cache row
                let q = &state.q[q_head * head_dim..(q_head + 1) * head_dim];
                let scores = &mut state.scores[..=pos];
                // one cache row per position; zip stops at pos
                for (score, cached_k) in scores.iter_mut().zip(state.k_cache[layer_index].chunks_exact(kv_row_width)) {
                    let k_head = &cached_k[kv_head_offset..kv_head_offset + head_dim];
                    *score = q.iter().zip(k_head).map(|(q_value, k_value)| q_value * k_value).sum::<f32>() * scale;
                }
                softmax(scores);
                let q_head_output = &mut state.att[q_head * head_dim..(q_head + 1) * head_dim];
                q_head_output.fill(0.0);
                for past_token_index in 0..=pos {
                    let attention_weight = scores[past_token_index];
                    let v_row_start = past_token_index * kv_row_width;
                    let v_head_start = v_row_start + kv_head_offset;
                    let v_head = &state.v_cache[layer_index][v_head_start..v_head_start + head_dim];
                    for dim in 0..head_dim {
                        q_head_output[dim] += attention_weight * v_head[dim];
                    }
                }
            }
            //////
            
            linear(&mut state.attn_out, &layer.o, None, &state.att);
            add_in_place(&mut state.residual, &state.attn_out);
            /// --end of attn, start of MLP

            rmsnorm(&mut state.scratch_residual, &state.residual, &layer.mlp_norm, config.rms_norm_eps);
            // the next two linears are parallel ops
            linear(&mut state.gate, &layer.gate, None, &state.scratch_residual);
            linear(&mut state.up, &layer.up, None, &state.scratch_residual);
            for (gate_value, up_value) in state.gate.iter_mut().zip(&state.up) {
                *gate_value = silu(*gate_value) * up_value;
            }
            linear(&mut state.mlp_out, &layer.down, None, &state.gate);
            add_in_place(&mut state.residual, &state.mlp_out);
        } // end layer loop

        rmsnorm(&mut state.scratch_residual, &state.residual, &self.final_norm, config.rms_norm_eps);
        linear(&mut state.logits, &self.token_embeddings, None, &state.scratch_residual);
        Ok(())
    }
}
```

**debug build of this loop is very slow. Run with** `cargo run --release`**.**

Borrow-checker note: `State` fields are separate `Vec`s so `&mut state.q` and `&state.scratch_residual` can be borrowed together. One big `Vec` split by index would fight the borrow checker.

Watch out

- Residual add uses `residual` from before norm, not `scratch_residual`.
- Causal mask free for inference: cache holds only past and current positions.
- KV cache index math: `pos * kv_row_width + kv_head * head_dim + d`.
- `pos` must be absolute position in whole conversation, not in current turn.
- Logits matmul = 136M multiply-adds. Biggest single op. Optimize first on GPU.
- Cache size: 24 layers x 2 x 128 x 4 B = 24 KB per position. Cap context.
- Hit cache limit: stop or error. Do not wrap silently.

Rust design

- Split: `Model` (immutable weights) vs `State` (KV cache, scratch buffers). Many states per model possible. Fits "per session" logic stream state later.
- `State::new(&Config, max_ctx)` preallocates everything. No `Vec::new()` in the token loop.
- Scratch buffers (`q`, `k`, `v`, `att`, `scratch_residual`, `gate`, `up`, `attn_out`, `mlp_out`, `logits`) live in `State`. Reuse.
- `fn forward(&self, state: &mut State, token_id: u32, pos: usize) -> &[f32]` returns logits slice.

Done when (--get this checked by a clanker, the code for it is in the next few steps) 

- [x] Logits after one token match Python top-5 within ~1e-3.
- [x] Layer 0 hidden state matches Python `output_hidden_states`.
- [x] No allocation inside `forward` (check with a quick counter or by reading code).

## Step 7: Sampling ([sampler.rs](http://sampler.rs))

After each model pass, the model outputs one score (logit) per vocabulary token. Sampling picks the next token from those scores.

Start with greedy decoding: always pick the highest score. It is repeatable, so it is the easiest way to debug. Once greedy output is correct, switch to sampling.

Greedy (temperature near 0) returns `argmax` of the raw logits. Otherwise:

1. Top-k 16. Keep only the 16 highest logits.
2. Divide those logits by temperature (0.72), then softmax to get probabilities.
3. Top-p 0.8. Walk from the most likely token down. Keep tokens until their probabilities add up to at least 0.8.
4. Draw one of the kept tokens at random, weighted by probability.

Code (`sampler.rs`)

```rust
use crate::ops::softmax;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    rng: StdRng
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_index = 0;
    for token_id in 0..logits.len() {
        if logits[token_id] > logits[best_index] {
            best_index = token_id;
        }
    }
    best_index as u32
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Sampler {
            temperature: 0.72,
            top_k: 16,
            top_p: 0.8,
            rng: StdRng::seed_from_u64(seed)
        }
    }

    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        if self.temperature <= 0.01 {
            return argmax(logits);
        }

        // Top-k: (token_id, logit) pairs, best logit first.
        let mut candidates: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        let highest_logit_first =
            |left: &(usize, f32), right: &(usize, f32)| right.1.total_cmp(&left.1);
        let keep_k = self.top_k.clamp(1, candidates.len());
        candidates.select_nth_unstable_by(keep_k - 1, highest_logit_first);
        candidates.truncate(keep_k);
        candidates.sort_unstable_by(highest_logit_first);

        // Softmax over the top-k logits, after temperature.
        let mut probs: Vec<f32> = candidates.iter().map(|&(_, logit)| logit / self.temperature).collect();
        softmax(&mut probs);

        // Top-p: keep the best tokens until they cover top_p of the probability.
        let mut keep_p = 0;
        let mut kept_prob = 0.0;
        for index in 0..probs.len() {
            kept_prob += probs[index];
            keep_p = index + 1;
            if kept_prob >= self.top_p {
                break;
            }
        }

        // Draw proportionally to probs. kept_prob is below 1, so scale the random number to it.
        let target = self.rng.random::<f32>() * kept_prob;
        let mut running_prob = 0.0;
        for index in 0..keep_p {
            running_prob += probs[index];
            if running_prob >= target {
                return candidates[index].0 as u32;
            }
        }
        candidates[keep_p - 1].0 as u32
    }
}
```

Why sort by logit, not probability: softmax keeps the order, so the ranking is the same and skips `exp` over 151,936 values. Sorting all of them every token is still slow, so `select_nth_unstable_by` finds the best `top_k` in O(n) and only those are sorted. The sort is needed because top-p walks tokens best first.

Common mistakes

- Debug with greedy decoding only. Random sampling hides bugs.
- Temperature 0 divides by zero. `sample` returns `argmax` below 0.01.
- The same seed must give the same output. That is why `Sampler` owns a seeded `StdRng`.
- In rand 0.10 the method trait is `RngExt`, not `Rng`.

Done when

- [x] Greedy: "What is 2+2?" answer says 4.
- [x] Same seed gives same output twice.

## Step 8: Chat loop ([chat.rs](http://chat.rs))

Why

- Turn pieces into a usable tool. Also shows state handling over many turns.

How

- Loop: read line from stdin. `exit` or EOF quits.
- Build turn text: `<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n`.
- First turn: prepend system block.
- Feed turn tokens through `forward`, `pos` increasing.
- Generate: sample, print, feed back, until eos id or `max_new_tokens`.
- After eos: feed `<|im_end|>` and `\n` too, so cache matches the written conversation.
- Command `/reset`: clear state, `pos = 0`.

Code (`src/bin/chat.rs`)

```rust
use loader::{model::State, sampler::Sampler, weights::Model};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use tokenizers::Tokenizer;

// SYSTEM and build_turn: copy from Step 4
const MAX_CTX: usize = 2048;
const MAX_NEW: usize = 256;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let dir: PathBuf = std::env::args().nth(1).expect("usage: chat <model dir> [--greedy]").into();

    let model = Model::load(&dir)?;
    let tk = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let eos = ["<|im_end|>", "<|endoftext|>"].map(|t| tk.token_to_id(t).unwrap());

    let mut state = State::new(&model, MAX_CTX);
    let mut sampler = Sampler::new(42);
    if std::env::args().any(|a| a == "--greedy") {
        sampler.temperature = 0.0;
    }
    let mut pos = 0usize;
    let mut first = true;

    for line in std::io::stdin().lock().lines() {
        let line = line?;
        if line == "exit" { break; }
        if line == "/reset" { pos = 0; first = true; continue; }

        let mut pending = tk.encode(build_turn(&line, first), false)?.get_ids().to_vec();
        first = false;
        let mut reply: Vec<u32> = Vec::new();
        let mut printed = 0;
        for _ in 0..MAX_NEW {
            for &t in &pending {
                model.forward(&mut state, t, pos)?;
                pos += 1;
            }
            let next = sampler.sample(&mut state.logits);
            if eos.contains(&next) { break; }
            reply.push(next);
            let s = tk.decode(&reply, true)?;
            print!("{}", &s[printed..]); // print only the new suffix
            std::io::stdout().flush()?;
            printed = s.len();
            pending = vec![next];
        }
        println!();
        // feed <|im_end|>\n so the cache matches the written history
        for t in tk.encode("<|im_end|>\n", false)?.get_ids() {
            model.forward(&mut state, *t, pos)?;
            pos += 1;
        }
    }
    Ok(())
}
```

Run:

```bash
cargo run --release --bin chat -- ../models/qwen2.5-0.5b-instruct --greedy
```

Verified output on this model, greedy:

```text
> What is 2+2?
2+2 equals 4.
> My name is Bisco.
Hello! How can I assist you today?
> What is my name?
Your name is Bisco.
```

Watch out

- Forget to feed `<|im_end|>\n` after reply: next turn sees wrong history.
- Stop token itself should not be printed.
- Flush stdout after each printed piece (`io::stdout().flush()`).
- Ctrl-C mid-generation: acceptable for now.
- Context full: tell user, offer `/reset`.

Rust design

- `main` returns `Result<(), Box<dyn Error>>`. Use `?`.
- Chat loop owns `State` and `pos`. Model borrowed.
- Keep IO in binary. Logic in library. Library testable without stdin.

Done when

- [x] Multi-turn: "My name is X." then "What is my name?" answers X.
- [x] `/reset` forgets it.

## Step 9: Verify against oracle

Why

- No oracle = cannot tell kernel bug from model bug.
- Compare numbers, not vibes. Fluent text can still be wrong.

How

- Python (if `torch` + `transformers` installed): load same folder in float32, run same prompt.
- Compare: token ids exact. Top-5 logits ~1e-3. Greedy 20 tokens identical.
- Bisect on mismatch: compare embedding, then layer 0 output, then layer 1, find first diverging layer.
- Inside layer: compare after norm, after q/k/v, after rope, after attention, after mlp.
- Save Python outputs as `.bin` or `.json` fixtures. Rust tests read them. No Python needed later.

Code (Rust compare helper)

```rust
pub fn assert_close(name: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let tol = atol + rtol * w.abs();
        assert!((g - w).abs() <= tol, "{name}[{i}]: got {g}, want {w}, tol {tol}");
    }
}
```

Code (Python reference, needs `torch` + `transformers`; not installed in `datasc`, try `uv pip install torch transformers`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

p = "models/qwen2.5-0.5b-instruct"
tok = AutoTokenizer.from_pretrained(p)
m = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float32)
prompt = "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n"
ids = tok(prompt).input_ids
print(ids)
out = m(torch.tensor([ids]), output_hidden_states=True)
print(out.logits[0, -1].topk(5))
# hidden_states[0] = embeddings, hidden_states[1] = after layer 0, ...
print(out.hidden_states[1][0, -1, :8])
```

Rust side, same prompt: feed all tokens one by one, then print top 5 of `state.logits` and the first 8 values of the hidden state after layer 0. Add a debug field or return value for that. Compare by eye first, then turn it into a fixture test.

Fast sanity check without Python: greedy chat from Step 8. If "2+2" answers 4 and the model recalls your name across turns, the forward pass is right to a good degree. Bugs in RoPE or the KV mapping usually give fluent but wrong or repeating text.

Watch out

- BF16 weights in float32 compute: small drift grows over 24 layers. Expect ~1e-3, not 1e-7.
- Python in bf16 will differ more. Use float32 for reference.
- Mismatch at layer 0 = usually RoPE, bias missing, or layout `[out, in]` mixup.
- Wrong KV mapping `hq / 7` shows up as plausible but wrong text.

Rust design

- Tests in `tests/` read fixtures. `cargo test` checks regressions.
- Helper `assert_close(a, b, atol, rtol)` prints first bad index and values.

Done when

- [x] Fixture test passes for logits.
- [x] Fixture test passes for layer 0 hidden state.

## Step 10: Move to GPU (cuda-oxide)

Why

- Goal of project. CPU code gives correct answer. GPU gives speed and logic stream integration.
- CPU 1 token/s. GPU target: many tokens/s.

How

- Upload weights once at startup: `DeviceBuffer::<half::bf16>::from_host(&stream, &slice)`. Keep BF16. Compute in f32 inside kernel.
- Option: one big buffer + offset table. One allocation. Fewer calls.
- Activations and KV cache: f32 `DeviceBuffer`, allocated once at max context.
- Port order, check each vs CPU op on same input:
  - `linear` (one block per output row, warp-shuffle reduction). Biggest win.
  - `rmsnorm`
  - `rope`
  - silu * up
  - residual add
  - attention (one block per head)
  - final logits (reuse `linear`)
- Per token: copy only logits (608 KB) back. Sample on CPU first.

Code (upload weights as raw BF16 bits)

Read tensor bytes as `u16` (or `half::bf16`). Keep the bits, convert inside the kernel.

```rust
use cuda_core::{CudaContext, DeviceBuffer};

let ctx = CudaContext::new(0)?;
let stream = ctx.default_stream();

// bytes: &[u8] for one tensor, from `st.tensor(name)?.data()`
let bits: Vec<u16> = bytes
    .chunks_exact(2)
    .map(|c| u16::from_le_bytes([c[0], c[1]]))
    .collect();
let w_dev = DeviceBuffer::from_host(&stream, &bits)?; // DeviceBuffer<u16>
```

Add a fn for this next to `read_bf16_vec()` in `weights.rs`: `pub fn load_bits(st: &SafeTensors, name, expect) -> Result<Vec<u16>>`.

Code (first kernel: `linear`, one warp per output row, BF16 weights)

Verified on RTX 3070 with `cargo oxide run`: 896x896 matrix, worst relative error 7.7e-7 vs f32 CPU math.

```rust
use cuda_core::simt::LaunchConfig;
use cuda_core::{CudaContext, DeviceBuffer};
use cuda_device::{DisjointSlice, kernel, thread, warp};
use cuda_host::cuda_module;

#[cuda_module]
mod kernels {
    use super::*;

    /// y = W x + b. One warp per output row. W is BF16 bits, [rows, cols] row-major.
    #[kernel]
    pub fn linear(w: &[u16], x: &[f32], bias: &[f32], cols: u32, mut y: DisjointSlice<f32>) {
        let gid = thread::index_1d().get();
        let row = gid / 32;
        let lane = warp::lane_id() as usize;
        if row >= y.len() {
            return;
        }
        let cols = cols as usize;
        let mut acc = 0.0f32;
        let mut c = lane;
        while c < cols {
            let wv = f32::from_bits((w[row * cols + c] as u32) << 16);
            acc += wv * x[c];
            c += 32;
        }
        acc += warp::shuffle_xor_f32(acc, 16);
        acc += warp::shuffle_xor_f32(acc, 8);
        acc += warp::shuffle_xor_f32(acc, 4);
        acc += warp::shuffle_xor_f32(acc, 2);
        acc += warp::shuffle_xor_f32(acc, 1);
        if lane == 0 {
            // SAFETY: each warp writes only its own row, row < y.len()
            unsafe { *y.get_unchecked_mut(row) = acc + bias[row] };
        }
    }
}
```

Host side launch and check:

```rust
let module = kernels::load(&ctx)?;
let cfg = LaunchConfig {
    block_dim: (256, 1, 1),
    grid_dim: ((rows as u32 * 32).div_ceil(256), 1, 1),
    shared_mem_bytes: 0,
};
// SAFETY: one warp per row, buffers cover all accesses.
unsafe { module.linear(stream.as_ref(), cfg, &w_dev, &x_dev, &b_dev, cols as u32, &mut y_dev)? };
let y = y_dev.to_host_vec(&stream)?;
// compare y against ops::linear on the same data with assert_close
```

Notes on the kernel:

- Lanes read `w[row*cols + lane + 32*i]`. Neighbouring lanes read neighbouring `u16`: coalesced loads.
- `shuffle_xor` butterfly: after 5 steps every lane holds the full sum.
- No bias? Pass a zeroed `DeviceBuffer<f32>` of length `rows`.
- Scalars (`cols: u32`) are plain kernel arguments.
- Next kernels follow the same shape: `rmsnorm` (reduction over 896 values: shared memory + `sync_threads`), `rope` (one thread per pair), `silu_mul`, `residual_add`, `attention`.

Watch out

- Check VRAM before upload: 1 GB weights + KV cache + scratch << 8 GB. Fine here.
- f32 KV cache at 2048 tokens = 49 MB read per token, 5% of weight traffic. BF16 halves it. Same bit trick as weights.
- Upload is slow and blocking if paged host memory. Pinned buffer (`PinnedHostBuffer`) speeds up. Not needed first.
- Kernels async on a stream. Copy to host synchronizes. Time correctly.
- BF16 to f32 in kernel: same bit shift trick, or `cuda-device` convert functions.
- Reduction needs `sync_threads` and shared memory. Wrong sync = race. Use `compute-sanitizer racecheck`.
- Bounds: guard `if idx < n` in every kernel. Launch grid rounds up.
- After toolkit change: delete `target/`. Stale PTX causes `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.
- cuda-oxide wants pinned nightly. See `rust-toolchain.toml`.
- Keep `Cargo.lock`. A fresh lock resolves a newer cuda-oxide whose `cuda-core` 0.4 clashes with `cuda-core = "0.3.1"`. Symptom: "multiple different versions of crate `cuda_core`".

Rust design

- Trait or enum `Backend { Cpu, Gpu }` per op, or separate `GpuModel` mirroring `Model`.
- Keep CPU `ops.rs` untouched. Tests call both, compare.
- Wrap `DeviceBuffer` + shape in `GpuMatrix`. Same idea as CPU `Matrix`.
- `unsafe` only at kernel load and launch. Comment the safety contract. Keep `unsafe` blocks tiny.
- Reuse kernel launch config via `prepare_*`. Geometry checked once.
- Errors: wrap `DriverError` in own error enum.

Done when

- [ ] Each kernel matches CPU op, atol ~1e-4 f32.
- [ ] `racecheck` clean on shared-memory kernels.
- [ ] `nvidia-smi` memory jump ~ weights bytes.
- [ ] Full chat on GPU gives same greedy text as CPU.

## Step 11: Measure and clean up

Why

- Know where time goes before optimizing.

How

- Time tokens/s. Time per layer. Use Nsight Compute for kernels.
- Expect `linear` to dominate. Memory-bound: bytes moved / bandwidth = lower bound. RTX 3070 ~448 GB/s, 1 GB weights, so ceiling ~400 tokens/s.
- Then: fuse small ops, batch prompt prefill, tile matmul.
- Batched prefill and batched decode are not optional. Logic stream solves between layers of a batched prefill. Eval needs ~54k items: ~15 h single stream, < 1 h at batch 32.
- Count launches per token. ~4 µs each. Logic stream budget: at most 2 extra per token.

Code (tokens per second)

```rust
let t0 = std::time::Instant::now();
let mut n = 0;
// ... generation loop, n += 1 per generated token ...
let secs = t0.elapsed().as_secs_f32();
eprintln!("{n} tokens, {:.2} tok/s", n as f32 / secs);
```

Code (time one kernel correctly: kernels are async)

```rust
let t0 = std::time::Instant::now();
unsafe { module.linear(stream.as_ref(), cfg, &w_dev, &x_dev, &b_dev, cols as u32, &mut y_dev)? };
let _ = y_dev.to_host_vec(&stream)?; // copy to host forces a sync
println!("{:?}", t0.elapsed());
```

Run many iterations and divide. One launch includes warm-up cost.

Watch out

- Do not optimize before correctness fixture passes.
- One change at a time. Re-run fixtures after each.

Done when

- [ ] Tokens/s number written down.
- [ ] Profile shows top 3 kernels by time.

## Step 12: Baseline: chain of thought

Why

- Strongest baseline that pays in tokens. Logic stream must beat it on worst-form accuracy first. ms per correct answer recorded, gate later.
- Same runs give the gap numbers for 0.5B (ROADMAP M0b).
- Same engine, weights, sampler. Only prompt and token budget change. Fair comparison.

How

- Same items, three modes:
  - direct: "Answer with True, False or Unknown."
  - CoT: "Think step by step. End with `Answer: True`, `Answer: False` or `Answer: Unknown`."
  - CoT + self-consistency: k samples at temperature 0.7, majority vote. k = 5, 10.
- Greedy for main number. Greedy skips the repetition penalty. Sampled modes (self-consistency) use 1.1.
- Budget: `max_new_tokens` 512. Stop on 151645 or 151643. Budget hit without answer = wrong, counted separately.
- Parse last `Answer:` line only. Strict match. No fuzzy match.
- Record per item: correct, prompt tokens, generated tokens, elapsed ms.
- Cost per correct answer = total ms over all items / correct count. Time spent on wrong answers counts.
- Report per hop count, per inference form, per split (decorrelated, belief-conflict, exception, conflict, monotonicity).
- Items from hard set only (ROADMAP, Measurement strategy). Headline = worst-form accuracy at depth 6 or more.
- Items per cell: ~390 to see 10 points, ~1570 to see 5 points. Paired items halve it.
- Fit `p` per mode from accuracy vs depth: `acc(d) = 1/3 + (2/3) p^d`.

Code (answer parse and per-item record)

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    True,
    False,
    Unknown,
}

pub fn parse_verdict(generated_text: &str) -> Option<Verdict> {
    let answer_line = generated_text
        .lines()
        .rev()
        .find(|line| line.trim_start().starts_with("Answer:"))?;
    let answer_word = answer_line.trim_start().trim_start_matches("Answer:").trim().trim_end_matches('.');
    match answer_word {
        "True" => Some(Verdict::True),
        "False" => Some(Verdict::False),
        "Unknown" => Some(Verdict::Unknown),
        _ => None,
    }
}

pub struct ItemResult {
    pub hop_count: u32,
    pub inference_form: String,
    pub split: String,
    pub correct: bool,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub elapsed_ms: f32,
}
```

Watch out

- `State::new(&model, max_ctx)` with `max_ctx` >= longest prompt + 512. Allocated once, not per item.
- 0.5B loops under greedy. Budget hits are a result, not a bug. Log them.
- Zero-shot or few-shot: fix once in M0. Few-shot examples cost prefill: count them.
- Tune CoT prompt on dev split only. Never on test items.
- Self-consistency costs k times. Report cost, not only accuracy.

Rust design

- `src/bin/eval.rs`: thin binary. Items JSONL in, results JSONL out.
- Reuse generate loop from chat. No new kernel.
- Qwen2.5-1.5B loads with same code if no magic numbers (see cross-cutting checklist). Run it as matched-cost baseline.

Done when

- [ ] Accuracy per hop count and worst-form accuracy for direct, CoT, CoT + self-consistency. 3 seeds, bootstrap CI.
- [ ] ms per correct answer and tokens per correct answer for each mode.
- [ ] Same table for plain Qwen2.5-1.5B.
- [ ] Gap numbers with CI: `p`, `Δ_MT`, fallacy acceptance, `Δ_decor`, `Δ_belief` (ROADMAP M0b).

## Step 13: Revisit the papers

Why

- Design paused on 2026-10-16 until the engine works. Papers found then were read for direction, not for detail.
- Now there are numbers. Read with them: which gap is big, which design choice it decides.

How

- Go through ROADMAP Reading list, in this order:
  - Logic grounding: Lobster and Scallop first (closest solver, provenance semirings), then Maher (defeasible layer), BoardgameQA, Liu et al. (exceptions), MED (monotonicity).
  - Chain of thought: Sprague et al., then the limits papers. Compare with own M0b numbers.
  - Neuroscience: Monti, Prado, Houdé, brain-guided steering. Only the parts that change a design decision.
  - Hard benchmarks: ZebraLogic, JustLogic, PrOntoQA-OOD, ProsQA.
- For each paper: one line in ROADMAP. What it changes, or "nothing".
- Then resume design: open questions, state type order, M0 thresholds.

Done when

- [ ] Every paper above has its one line.
- [ ] M0 thresholds fixed with M0b numbers in hand.

## Cross-cutting checklist

Error handling

- [ ] Library returns `Result`. Only `main` prints errors.
- [ ] No `unwrap`/`expect` on file data or user input.
- [ ] Error messages name the tensor, file, or index.

Memory

- [ ] Allocate in constructors. Not in per-token loop.
- [ ] Borrow (`&[f32]`) not clone.
- [ ] Know byte budget: weights, KV cache, scratch.

Types

- [ ] Enum for dtype. Newtype or struct for shapes.
- [ ] Config values come from `Config`. No magic `896`, `64`, `7` in code.

Testing

- [ ] Unit test per op. Fixture test per stage.
- [ ] Deterministic: fixed seed, greedy for tests.

Safety

- [ ] `unsafe` isolated, commented with contract.
- [ ] Validate all file-derived offsets and sizes.

Style

- [ ] Follow existing code format. No drive-by reformatting.
- [ ] One concept per module.