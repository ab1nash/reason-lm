use std::cell::Cell;
use std::path::Path;
use cuda_core::{CudaStream, DeviceBuffer};
use half::bf16;
use safetensors::SafeTensors;
use crate::config::Config;
use crate::engine::probes::read_f32_vec;
use crate::error::{Error, Result};
use crate::gpu::kernels::ops::attention::{GROUP_SIZE, HEAD_DIM};
use crate::weights::{map_checkpoint_files, parse_checkpoint_files, read_bf16_bits, read_bf16_vec};

/// 128 bytes = 64 BF16 values. Every matrix starts on this boundary.
const ARENA_ALIGN_ELEMENTS: usize = 64;

/// A BF16 matrix inside `GpuModel::arena`: element offset and shape. Row-major [rows, cols], rows = output
/// features, cols = input features, so `y = W · x` reads one row per output. Starts on a 128 B boundary.
#[derive(Clone, Copy, Debug)]
pub struct GpuMatrix {
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
}

impl GpuMatrix {
    /// Bytes of BF16 weights: what one GEMV over this matrix reads from DRAM.
    pub fn byte_count(&self) -> usize {
        self.rows * self.cols * 2
    }
}

/// One decoder layer on the device. Norm weights and the qkv bias are f32 buffers; matrices live in the arena.
/// q, k, v are fused into one matrix and gate, up into another, so each is a single GEMV or GEMM per layer.
pub struct GpuLayer {
    pub attn_norm: DeviceBuffer<f32>,
    pub qkv: GpuMatrix,               // [q_rows + 2 * kv_width, hidden]: q rows, then k, then v
    pub qkv_bias: DeviceBuffer<f32>,  // zeros for Qwen3, which has none
    // Qwen3 only: QK-norm gains, [head_dim] each
    pub q_norm: Option<DeviceBuffer<f32>>,
    pub k_norm: Option<DeviceBuffer<f32>>,
    pub o: GpuMatrix,
    pub mlp_norm: DeviceBuffer<f32>,
    pub gate_up: GpuMatrix,           // [2 * intermediate, hidden]: rows interleaved, 2j = gate j, 2j + 1 = up j
    pub down: GpuMatrix,
}

/// The whole model on the device, read-only after `upload`. Every BF16 matrix sits in one `arena` allocation
/// (one pointer for kernels, one upload); `GpuMatrix` offsets index into it. The logits head is tied to
/// `token_embeddings`. Forward passes live in `gpu::model` and take this by shared reference.
pub struct GpuModel {
    pub cfg: Config,
    pub arena: DeviceBuffer<u16>,
    pub token_embeddings: GpuMatrix,
    pub layers: Vec<GpuLayer>,
    pub final_norm: DeviceBuffer<f32>,
}

/// F32 tensors that replace the checkpoint's at upload (a fine-tuned side model's top layers). A checkpoint
/// name `model.X` is looked up here as `name_prefix` + `X`. Matrices are rounded to BF16.
pub struct WeightOverrides<'data> {
    pub tables: SafeTensors<'data>,
    pub name_prefix: String,
}

/// Host staging: all BF16 matrices back to back, each start padded to 128 B.
struct ArenaBuilder {
    bits: Vec<u16>,
}

impl ArenaBuilder {
    fn start_matrix(&mut self) -> usize {
        let offset = self.bits.len().next_multiple_of(ARENA_ALIGN_ELEMENTS);
        self.bits.resize(offset, 0);
        offset
    }

    /// Appends row blocks stacked vertically as one matrix.
    fn push_matrix(&mut self, row_blocks: &[Vec<u16>], rows: usize, cols: usize) -> GpuMatrix {
        let offset = self.start_matrix();
        for row_block in row_blocks {
            self.bits.extend_from_slice(row_block);
        }
        assert_eq!(self.bits.len() - offset, rows * cols, "matrix size does not match shape");
        GpuMatrix { offset, rows, cols }
    }

    /// Rows alternate: even_rows[0], odd_rows[0], even_rows[1], ... One warp then reads gate j and up j side by side.
    fn push_interleaved_rows(&mut self, even_rows: &[u16], odd_rows: &[u16], rows_each: usize, cols: usize) -> GpuMatrix {
        let offset = self.start_matrix();
        for row in 0..rows_each {
            self.bits.extend_from_slice(&even_rows[row * cols..(row + 1) * cols]);
            self.bits.extend_from_slice(&odd_rows[row * cols..(row + 1) * cols]);
        }
        GpuMatrix { offset, rows: 2 * rows_each, cols }
    }
}

impl GpuModel {
    /// Reads `config.json` and the safetensors file(s) from `dir`, packs every BF16 matrix into the arena on the host
    /// (fusing qkv, interleaving gate/up), then uploads once. Norm weights and biases are widened to f32.
    /// Fails if the config does not match the compile-time kernel sizes (HEAD_DIM, GROUP_SIZE, 16 B row loads).
    pub fn upload(dir: &Path, stream: &CudaStream) -> Result<Self> {
        Self::upload_with_overrides(dir, None, stream)
    }

    /// `upload`, with some tensors taken from `overrides` instead. Fails unless every override tensor under
    /// `name_prefix` replaced one from the checkpoint.
    pub fn upload_with_overrides(dir: &Path, overrides: Option<&WeightOverrides>, stream: &CudaStream) -> Result<Self> {
        let cfg = Config::load(&dir.join("config.json"))?;
        if cfg.head_dim() != HEAD_DIM || cfg.group_size() != GROUP_SIZE {
            return Err(Error::Shape(format!("kernels are built for head_dim {HEAD_DIM}, group {GROUP_SIZE}; config has {}, {}", cfg.head_dim(), cfg.group_size())));
        }
        if cfg.hidden_size % 8 != 0 || cfg.intermediate_size % 8 != 0 {
            return Err(Error::Shape("hidden and intermediate sizes must be multiples of 8 for 16 B loads".into()));
        }
        let checkpoint_files = map_checkpoint_files(dir)?;
        let checkpoint = parse_checkpoint_files(&checkpoint_files)?;
        let hidden_size = cfg.hidden_size;
        let attention_width = cfg.attention_width();
        let kv_width = cfg.num_key_value_heads * cfg.head_dim();
        let intermediate_size = cfg.intermediate_size;

        let replaced_count = Cell::new(0);
        let override_values = |tensor_name: &str, expected_shape: &[usize]| -> Result<Option<Vec<f32>>> {
            let Some(overrides) = overrides else { return Ok(None) };
            let override_name = format!("{}{}", overrides.name_prefix, tensor_name.strip_prefix("model.").unwrap_or(tensor_name));
            if overrides.tables.tensor(&override_name).is_err() {
                return Ok(None);
            }
            replaced_count.set(replaced_count.get() + 1);
            Ok(Some(read_f32_vec(&overrides.tables, &override_name, expected_shape)?))
        };
        let matrix_bits = |tensor_name: &str, rows: usize, cols: usize| -> Result<Vec<u16>> {
            match override_values(tensor_name, &[rows, cols])? {
                Some(values) => Ok(values.iter().map(|&value| bf16::from_f32(value).to_bits()).collect()),
                None => read_bf16_bits(&checkpoint, tensor_name, &[rows, cols]),
            }
        };
        let vector_values = |tensor_name: &str, element_count: usize| -> Result<Vec<f32>> {
            match override_values(tensor_name, &[element_count])? {
                Some(values) => Ok(values),
                None => read_bf16_vec(&checkpoint, tensor_name, &[element_count]),
            }
        };

        let mut arena = ArenaBuilder { bits: Vec::new() };
        let embedding_bits = matrix_bits("model.embed_tokens.weight", cfg.vocab_size, hidden_size)?;
        let token_embeddings = arena.push_matrix(&[embedding_bits], cfg.vocab_size, hidden_size);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer_index in 0..cfg.num_hidden_layers {
            let layer_prefix = format!("model.layers.{layer_index}");
            let weight_bits = |module: &str, rows, cols| matrix_bits(&format!("{layer_prefix}.{module}.weight"), rows, cols);
            let f32_vec = |tensor_suffix: &str, element_count| vector_values(&format!("{layer_prefix}.{tensor_suffix}"), element_count);
            let upload_f32 = |values: Vec<f32>| DeviceBuffer::from_host(stream, &values);

            let qkv = arena.push_matrix(&[
                weight_bits("self_attn.q_proj", attention_width, hidden_size)?,
                weight_bits("self_attn.k_proj", kv_width, hidden_size)?,
                weight_bits("self_attn.v_proj", kv_width, hidden_size)?,
            ], attention_width + 2 * kv_width, hidden_size);
            let qkv_bias = if cfg.has_qkv_bias() {
                let mut qkv_bias = f32_vec("self_attn.q_proj.bias", attention_width)?;
                qkv_bias.extend(f32_vec("self_attn.k_proj.bias", kv_width)?);
                qkv_bias.extend(f32_vec("self_attn.v_proj.bias", kv_width)?);
                qkv_bias
            } else {
                vec![0.0; attention_width + 2 * kv_width]
            };
            let (q_norm, k_norm) = if cfg.has_qk_norm() {
                (Some(upload_f32(f32_vec("self_attn.q_norm.weight", cfg.head_dim())?)?),
                 Some(upload_f32(f32_vec("self_attn.k_norm.weight", cfg.head_dim())?)?))
            } else {
                (None, None)
            };
            let o = arena.push_matrix(&[weight_bits("self_attn.o_proj", hidden_size, attention_width)?], hidden_size, attention_width);
            let gate_up = arena.push_interleaved_rows(
                &weight_bits("mlp.gate_proj", intermediate_size, hidden_size)?,
                &weight_bits("mlp.up_proj", intermediate_size, hidden_size)?,
                intermediate_size, hidden_size);
            let down = arena.push_matrix(&[weight_bits("mlp.down_proj", hidden_size, intermediate_size)?], hidden_size, intermediate_size);

            layers.push(GpuLayer {
                attn_norm: upload_f32(f32_vec("input_layernorm.weight", hidden_size)?)?,
                qkv,
                qkv_bias: upload_f32(qkv_bias)?,
                q_norm,
                k_norm,
                o,
                mlp_norm: upload_f32(f32_vec("post_attention_layernorm.weight", hidden_size)?)?,
                gate_up,
                down,
            });
        }
        let final_norm = DeviceBuffer::from_host(stream, &vector_values("model.norm.weight", hidden_size)?)?;
        if let Some(overrides) = overrides {
            let prefixed_count = overrides.tables.names().iter().filter(|override_name| override_name.starts_with(&overrides.name_prefix)).count();
            if replaced_count.get() != prefixed_count {
                return Err(Error::Missing(format!("{} of {prefixed_count} override tensors replaced a checkpoint tensor", replaced_count.get())));
            }
        }

        let arena_device = DeviceBuffer::from_host(stream, &arena.bits)?;
        assert_eq!(arena_device.cu_deviceptr() % 128, 0, "arena base not 128 B aligned");
        Ok(GpuModel { cfg, arena: arena_device, token_embeddings, layers, final_norm })
    }
}
