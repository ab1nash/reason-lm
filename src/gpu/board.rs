//! The slot board (design/LLD.md, D12 and D13): solved atoms as K/V rows in a buffer beside the KV cache, every row
//! at one RoPE position. Prefill attention reads it after the cache; a rewrite never moves a cache row.
use serde::Deserialize;
use std::path::Path;
use cuda_core::{CudaStream, DeviceBuffer};
use crate::error::{Error, Result};
use crate::gpu::{Kernels, launch_blocks, launch_per_element};
use crate::gpu::model::{launch_gemm, launch_qk_norm};
use crate::gpu::weights::GpuModel;

/// Rows per slot: the adapter writes two residual rows per atom.
pub const SLOT_ROWS: usize = 2;
/// One prefill key tile: 15 slots of two rows fit, with room to spare.
pub const MAX_BOARD_ROWS: usize = 32;
/// Query row types of the visibility mask (paper: prompt, question, thought, answer, other).
pub const ROW_PROMPT: u32 = 0;
pub const ROW_QUESTION: u32 = 1;
pub const ROW_THOUGHT: u32 = 2;
pub const ROW_ANSWER: u32 = 3;
pub const ROW_OTHER: u32 = 4;
pub const ROW_TYPE_COUNT: usize = 5;
/// A visibility word where every row type sees the board.
pub const EVERY_ROW_TYPE: u32 = (1 << ROW_TYPE_COUNT) - 1;

/// The part of `mask.json` the kernel reads: one row-type word per (layer, q head), layer-major.
#[derive(Deserialize)]
struct MaskFile {
    words: Vec<u32>,
}

pub struct SlotBoard {
    pub keys: Vec<DeviceBuffer<u16>>,   // per layer [MAX_BOARD_ROWS, kv_width] BF16, rotated to `position`
    pub values: Vec<DeviceBuffer<u16>>,
    pub row_count: usize,
    /// [row_count], what decode reads, so a captured token graph sees every rewrite
    pub row_count_on_device: DeviceBuffer<u32>,
    pub position: usize,
    /// Bumped on every write or clear, so a caller can tell rows computed under an older board.
    pub version: u64,
    /// The visibility mask M: per (layer, q head), bit t set = query rows of type t see the board. [layers * heads]
    pub visibility: Vec<u32>,
    pub visibility_on_device: DeviceBuffer<u32>,
    /// One row type per position, [max_ctx]; decode reads the type at its position on device.
    pub row_types: Vec<u32>,
    pub row_types_on_device: DeviceBuffer<u32>,
    // per-layer working rows of a write
    residual_rows: DeviceBuffer<f32>,   // [MAX_BOARD_ROWS, hidden]
    normed_bits: DeviceBuffer<u16>,     // [MAX_BOARD_ROWS, hidden]
    qkv: DeviceBuffer<f32>,             // [MAX_BOARD_ROWS, qkv_rows]
}

impl SlotBoard {
    /// An empty board for `model` (about 3.7 MB for Qwen3-1.7B), seen by every row; rows up to `max_ctx` are prompt rows.
    pub fn new(model: &GpuModel, max_ctx: usize, stream: &CudaStream) -> Result<Self> {
        let cfg = &model.cfg;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim();
        let board_layers = || (0..cfg.num_hidden_layers)
            .map(|_| DeviceBuffer::<u16>::zeroed(stream, MAX_BOARD_ROWS * kv_width))
            .collect::<std::result::Result<Vec<_>, _>>();
        let visibility = vec![EVERY_ROW_TYPE; cfg.num_hidden_layers * cfg.num_attention_heads];
        let row_types = vec![ROW_PROMPT; max_ctx];
        Ok(SlotBoard {
            keys: board_layers()?,
            values: board_layers()?,
            row_count: 0,
            row_count_on_device: DeviceBuffer::zeroed(stream, 1)?,
            position: 0,
            version: 0,
            visibility_on_device: DeviceBuffer::from_host(stream, &visibility)?,
            visibility,
            row_types_on_device: DeviceBuffer::from_host(stream, &row_types)?,
            row_types,
            residual_rows: DeviceBuffer::zeroed(stream, MAX_BOARD_ROWS * cfg.hidden_size)?,
            normed_bits: DeviceBuffer::zeroed(stream, MAX_BOARD_ROWS * cfg.hidden_size)?,
            qkv: DeviceBuffer::zeroed(stream, MAX_BOARD_ROWS * model.layers[0].qkv.rows)?,
        })
    }

    /// Sets the visibility mask, one row-type word per (layer, q head).
    pub fn set_visibility(&mut self, stream: &CudaStream, words: &[u32]) -> Result<()> {
        if words.len() != self.visibility.len() {
            return Err(Error::Shape(format!("{} visibility words, want {}", words.len(), self.visibility.len())));
        }
        self.visibility.copy_from_slice(words);
        Ok(self.visibility_on_device.copy_from_host(stream, words)?)
    }

    /// Sets the visibility mask from a `mask.json` of `items/mask_select.py`; its other fields (rectangles,
    /// certificate) are for reading, not for the kernel.
    pub fn read_visibility(&mut self, stream: &CudaStream, path: &Path) -> Result<()> {
        let mask: MaskFile = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        if mask.words.iter().any(|&word| word > EVERY_ROW_TYPE) {
            return Err(Error::Shape(format!("{}: a word sets a bit past the {ROW_TYPE_COUNT} row types", path.display())));
        }
        self.set_visibility(stream, &mask.words)
    }

    /// Marks positions first_position..first_position + count as rows of `row_type`.
    pub fn set_row_types(&mut self, stream: &CudaStream, first_position: usize, count: usize, row_type: u32) -> Result<()> {
        if first_position + count > self.row_types.len() || row_type as usize >= ROW_TYPE_COUNT {
            return Err(Error::OutOfBounds(format!("row type {row_type} at positions {first_position}..{}", first_position + count)));
        }
        self.row_types[first_position..first_position + count].fill(row_type);
        Ok(self.row_types_on_device.copy_from_host(stream, &self.row_types)?)
    }

    pub fn clear(&mut self, stream: &CudaStream) -> Result<()> {
        self.row_count = 0;
        self.row_count_on_device.copy_from_host(stream, &[0])?;
        self.version += 1;
        Ok(())
    }

    /// Replaces the board with `slot_rows`, residual rows `[layers, rows, hidden]` entering each layer, all at
    /// `position`. Per layer: the model's own input norm, qkv projection and k norm, then RoPE, as for a prompt row.
    pub fn write(&mut self, model: &GpuModel, kernels: &Kernels, stream: &CudaStream, rope_table: &DeviceBuffer<f32>,
                 slot_rows: &[f32], position: usize) -> Result<()> {
        let cfg = &model.cfg;
        let layer_width = slot_rows.len() / cfg.num_hidden_layers;
        let row_count = layer_width / cfg.hidden_size;
        if slot_rows.len() != cfg.num_hidden_layers * row_count * cfg.hidden_size || row_count > MAX_BOARD_ROWS {
            return Err(Error::Shape(format!("{} slot values: want [{} layers, up to {MAX_BOARD_ROWS} rows, {}]",
                slot_rows.len(), cfg.num_hidden_layers, cfg.hidden_size)));
        }
        if position >= rope_table.len() / cfg.head_dim() {
            return Err(Error::OutOfBounds(format!("board position {position} is past the rope table")));
        }
        let mut padded_rows = vec![0.0; MAX_BOARD_ROWS * cfg.hidden_size];
        for (layer_index, layer) in model.layers.iter().enumerate() {
            padded_rows[..layer_width].copy_from_slice(&slot_rows[layer_index * layer_width..(layer_index + 1) * layer_width]);
            self.residual_rows.copy_from_host(stream, &padded_rows)?;
            // SAFETY: one block per slot row; the working buffers hold MAX_BOARD_ROWS >= row_count rows.
            unsafe { kernels.prefill.rmsnorm_rows_bf16(stream, launch_blocks(row_count, 256, 0), &self.residual_rows, &layer.attn_norm, cfg.rms_norm_eps, &mut self.normed_bits)? };
            launch_gemm(kernels, stream, model, &layer.qkv, row_count, &self.normed_bits, &layer.qkv_bias, false, &mut self.qkv)?;
            launch_qk_norm(kernels, stream, model, layer, row_count, &mut self.qkv)?;
            // SAFETY: one thread per (row, k or v pair); the board layers hold MAX_BOARD_ROWS rows; position is inside
            // the rope table (checked above).
            unsafe {
                kernels.prefill.rope_board_rows(stream, launch_per_element(row_count * cfg.num_key_value_heads * cfg.head_dim(), 256),
                    &self.qkv, rope_table, position as u32, row_count as u32, cfg.num_attention_heads as u32,
                    cfg.num_key_value_heads as u32, &mut self.keys[layer_index], &mut self.values[layer_index])?;
            }
        }
        self.row_count = row_count;
        self.row_count_on_device.copy_from_host(stream, &[row_count as u32])?;
        self.position = position;
        self.version += 1;
        Ok(())
    }
}
