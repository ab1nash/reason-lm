//! Forward passes on the GPU. Three paths, each with its own state, all reading the same `GpuModel`:
//!
//! - Single-stream decode (chat): `GpuState`, `forward` / `enqueue_token`, f32 activations and fused GEMVs.
//!   `enqueue_token` is what `graph::TokenGraph` captures.
//! - Prefill: `PrefillScratch`, `prefill` / `prefill_layers`, all prompt rows per layer on tensor cores,
//!   BF16 GEMM inputs. Fills the KV cache of either state.
//! - Batched decode (evals): `GpuBatchState`, `prefill_batch_row` + `enqueue_batch_step`, BATCH rows per step,
//!   cuBLASLt GEMMs with BF16 inputs. `enqueue_batch_step` is what `graph::BatchGraph` captures.
//!
//! Every `enqueue_*` function only enqueues work that reads device memory, so it can be captured into a graph.
//! Layer loops (`prefill_layers`, `enqueue_token`, `enqueue_batch_step`) are where per-layer hooks go.
use cuda_core::{CudaStream, DeviceBuffer, DeviceCopy, IntoResult, sys};
use cuda_core::simt::LaunchConfig;
use crate::error::{Error, Result};
use crate::gpu::{Kernels, WARP_SIZE, launch_blocks, launch_per_element};
use crate::gpu::kernels::cublas::{Cublas, CublasGemm};
use crate::gpu::kernels::ops::attention::{ATTENTION_CHUNK, ATTENTION_WARPS, GROUP_SIZE, HEAD_DIM, PREFILL_QUERY_ROWS, PREFILL_THREADS};
use crate::gpu::kernels::ops::batch::BATCH;
use crate::gpu::kernels::ops::gemm::{GEMM_THREADS, TILE_K, TILE_M, TILE_N};
use crate::gpu::kernels::ops::sample::TOP_K;
use crate::gpu::board::SlotBoard;
use crate::gpu::weights::{GpuLayer, GpuMatrix, GpuModel};
pub const GEMV_BLOCK_THREADS: u32 = 256;
/// Grid of the grid-stride logits kernel: 8 blocks per SM on the 46-SM RTX 3070.
const LOGITS_BLOCKS: usize = 46 * 8;

/// One sequence: activations, KV cache and control words for single-stream decode. Mirrors the CPU `State`.
/// Every buffer is allocated once, at a fixed device address (graphs need that). `position` is the host's copy
/// of the next position; the device copy is `token_and_position[POSITION_SLOT]`. `position_offset` shifts RoPE
/// angles only (cache rows stay at `position`).
pub struct GpuState {
    pub max_ctx: usize,
    pub residual: DeviceBuffer<f32>,       // [hidden]
    pub qkv: DeviceBuffer<f32>,            // [attention_width + 2 * kv_width]; Qwen2.5 writes only q here, k and v go to the cache
    pub attn: DeviceBuffer<f32>,           // [attention_width]
    pub activated: DeviceBuffer<f32>,      // [intermediate], silu(gate) * up
    pub logits: DeviceBuffer<f32>,         // [vocab]
    pub k_cache: Vec<DeviceBuffer<u16>>,   // per layer [max_ctx, kv_heads, head_dim] BF16
    pub v_cache: Vec<DeviceBuffer<u16>>,
    pub rope_table: DeviceBuffer<f32>,     // [max_ctx, head_dim / 2, (cos, sin)]
    pub partial_max: DeviceBuffer<f32>,    // [kv_heads, max_chunks + 1, group]; the last chunk is the board's
    pub partial_sum: DeviceBuffer<f32>,    // [kv_heads, max_chunks + 1, group]
    pub partial_output: DeviceBuffer<f32>, // [kv_heads, max_chunks + 1, group, head_dim]
    pub token_and_position: DeviceBuffer<u32>, // [token, position]
    pub top_values: DeviceBuffer<f32>,     // [TOP_K]
    pub top_ids: DeviceBuffer<u32>,        // [TOP_K]
    pub position: usize,
    pub position_offset: usize,
    // opt-in probe: residual after each layer, copied (with a sync) when Some. Never set while capturing a graph.
    pub layer_outputs: Option<Vec<Vec<f32>>>,
    /// Solved atoms as extra K/V rows that prefill and decode attend to. Empty: the plain model exactly.
    pub board: SlotBoard,
}

/// cos and sin per (position, pair), same f32 formula as `ops::rope`, so angles match bit for bit.
pub fn rope_table(max_ctx: usize, head_dim: usize, theta: f32) -> Vec<f32> {
    let half = head_dim / 2;
    let mut table = Vec::with_capacity(max_ctx * head_dim);
    for pos in 0..max_ctx {
        for pair_in_head in 0..half {
            let freq = theta.powf(-((2 * pair_in_head) as f32) / head_dim as f32);
            let (sine, cosine) = (freq * pos as f32).sin_cos();
            table.push(cosine);
            table.push(sine);
        }
    }
    table
}

impl GpuState {
    /// Zeroed state for up to `max_ctx` positions, at position 0. The KV cache is BF16, 2 x layers x max_ctx x kv_width.
    pub fn new(model: &GpuModel, max_ctx: usize, stream: &CudaStream) -> Result<Self> {
        let cfg = &model.cfg;
        let hidden_size = cfg.hidden_size;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim();
        let max_chunks = max_ctx.div_ceil(ATTENTION_CHUNK);
        let partial_slots = cfg.num_key_value_heads * (max_chunks + 1) * GROUP_SIZE;
        let zeros_f32 = |element_count| DeviceBuffer::<f32>::zeroed(stream, element_count);
        let cache_layers = || (0..cfg.num_hidden_layers)
            .map(|_| DeviceBuffer::<u16>::zeroed(stream, max_ctx * kv_width))
            .collect::<std::result::Result<Vec<_>, _>>();
        Ok(GpuState {
            max_ctx,
            residual: zeros_f32(hidden_size)?,
            qkv: zeros_f32(cfg.attention_width() + 2 * kv_width)?,
            attn: zeros_f32(cfg.attention_width())?,
            activated: zeros_f32(cfg.intermediate_size)?,
            logits: zeros_f32(cfg.vocab_size)?,
            k_cache: cache_layers()?,
            v_cache: cache_layers()?,
            rope_table: DeviceBuffer::from_host(stream, &rope_table(max_ctx, cfg.head_dim(), cfg.rope_theta))?,
            partial_max: zeros_f32(partial_slots)?,
            partial_sum: zeros_f32(partial_slots)?,
            partial_output: zeros_f32(partial_slots * HEAD_DIM)?,
            token_and_position: DeviceBuffer::<u32>::zeroed(stream, 2)?,
            top_values: zeros_f32(TOP_K)?,
            top_ids: DeviceBuffer::<u32>::zeroed(stream, TOP_K)?,
            position: 0,
            position_offset: 0,
            layer_outputs: None,
            board: SlotBoard::new(model, max_ctx, stream)?,
        })
    }

    /// Back to position 0 with no offset and an empty board, for a new prompt. Old cache rows stay but are
    /// never read again: attention reads rows up to the current position only.
    pub fn restart(&mut self, stream: &CudaStream) -> Result<()> {
        self.position = 0;
        self.position_offset = 0;
        self.board.clear(stream)
    }
}

/// Sampling for single-stream decode. temperature <= 0.01 means greedy. `seed` with the position picks the draw,
/// so a replayed graph needs no RNG state.
pub struct SampleSettings {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

/// Picks the next token from `state.logits` into `token_and_position[TOKEN_SLOT]`, on device.
/// Greedy = argmax straight into the token slot. Else top-k, then top-p draw.
pub fn enqueue_sample(kernels: &Kernels, stream: &CudaStream, state: &mut GpuState, settings: &SampleSettings) -> Result<()> {
    // SAFETY: argmax and top_k use one 1024-thread block; sample_top_p one warp; buffer sizes fixed in GpuState::new.
    unsafe {
        if settings.temperature <= 0.01 {
            kernels.reduce.argmax(stream, launch_blocks(1, 1024, 0), &state.logits, &mut state.token_and_position)?;
        } else {
            kernels.sample.top_k(stream, launch_blocks(1, 1024, 0), &state.logits, &mut state.top_values, &mut state.top_ids)?;
            kernels.sample.sample_top_p(stream, launch_blocks(1, 32, 0), &state.top_values, &state.top_ids,
                settings.temperature, settings.top_p, settings.seed, &mut state.token_and_position)?;
        }
    }
    Ok(())
}

/// Split-KV decode attention for one layer. Grid fixed at max_chunks plus the board's chunk (graph-safe);
/// blocks past pos, and the board's when it is empty, exit.
fn launch_attention(kernels: &Kernels, stream: &CudaStream, state: &mut GpuState, layer_index: usize, num_kv_heads: usize) -> Result<()> {
    let max_chunks = state.max_ctx.div_ceil(ATTENTION_CHUNK);
    let word_base = (layer_index * num_kv_heads * GROUP_SIZE) as u32;
    let partial_config = LaunchConfig { grid_dim: (max_chunks as u32 + 1, num_kv_heads as u32, 1), block_dim: ((ATTENTION_WARPS * WARP_SIZE) as u32, 1, 1), shared_mem_bytes: 0 };
    let combine_config = launch_blocks(num_kv_heads * GROUP_SIZE, HEAD_DIM as u32, 0);
    let board = &state.board;
    // SAFETY: grid matches (chunk, kv_head) indexing; partial buffers sized for max_chunks + 1;
    // caches hold max_ctx rows and pos < max_ctx (checked by the callers); the board holds MAX_BOARD_ROWS >= its row count.
    unsafe {
        kernels.attention.attention_partial(stream, partial_config, &state.qkv, &state.k_cache[layer_index], &state.v_cache[layer_index],
            &state.token_and_position, num_kv_heads as u32, &board.keys[layer_index], &board.values[layer_index], &board.row_count_on_device,
            &board.visibility_on_device, &board.row_types_on_device, word_base, max_chunks as u32,
            &mut state.partial_max, &mut state.partial_sum, &mut state.partial_output)?;
        kernels.attention.attention_combine(stream, combine_config, &state.partial_max, &state.partial_sum, &state.partial_output,
            &state.token_and_position, &board.row_count_on_device, max_chunks as u32, &mut state.attn)?;
    }
    Ok(())
}

/// QK-norm on `token_rows` f32 qkv rows, if the layer has it (Qwen3). One warp per q or k head of each row.
pub(crate) fn launch_qk_norm(kernels: &Kernels, stream: &CudaStream, model: &GpuModel, layer: &GpuLayer, token_rows: usize,
                  qkv: &mut DeviceBuffer<f32>) -> Result<()> {
    let (Some(q_norm), Some(k_norm)) = (&layer.q_norm, &layer.k_norm) else { return Ok(()) };
    let cfg = &model.cfg;
    let warps = token_rows * (cfg.num_attention_heads + cfg.num_key_value_heads);
    debug_assert!(qkv.len() >= token_rows * layer.qkv.rows);
    // SAFETY: one warp per (row, head), the kernel exits warps past the rows in `qkv`; gains hold head_dim values.
    unsafe {
        kernels.prefill.qk_norm_rows(stream, launch_per_element(warps * WARP_SIZE, 256), q_norm, k_norm, cfg.rms_norm_eps,
            cfg.num_attention_heads as u32, cfg.num_key_value_heads as u32, qkv)?;
    }
    Ok(())
}

fn launch_linear_residual(kernels: &Kernels, stream: &CudaStream, model: &GpuModel, matrix: &GpuMatrix,
                          input: &DeviceBuffer<f32>, residual: &mut DeviceBuffer<f32>) -> Result<()> {
    debug_assert_eq!(residual.len(), matrix.rows);
    debug_assert!(input.len() >= matrix.cols);
    let warps_per_block = GEMV_BLOCK_THREADS as usize / WARP_SIZE;
    let launch_config = launch_blocks(matrix.rows.div_ceil(warps_per_block), GEMV_BLOCK_THREADS, (matrix.cols * 4) as u32);
    // SAFETY: one warp per row = per residual element; shared holds `cols` f32; the matrix lies inside the arena.
    unsafe { kernels.fused.linear_residual(stream, launch_config, &model.arena, matrix.offset, matrix.cols as u32, input, residual)? };
    Ok(())
}

/// Prefill-only buffers, sized for the longest prompt chunk. Separate from GpuState: decode never touches them.
pub struct PrefillScratch {
    pub max_prompt: usize,
    pub token_ids: DeviceBuffer<u32>,        // [max_prompt]
    pub residual: DeviceBuffer<f32>,         // [max_prompt, hidden]
    pub normed_bits: DeviceBuffer<u16>,      // [max_prompt, hidden]
    pub qkv: DeviceBuffer<f32>,              // [max_prompt, qkv_rows]
    pub q_bits: DeviceBuffer<u16>,           // [max_prompt, hidden]
    pub attn_bits: DeviceBuffer<u16>,        // [max_prompt, hidden]
    pub gate_up: DeviceBuffer<f32>,          // [max_prompt, 2 * intermediate]
    pub activated_bits: DeviceBuffer<u16>,   // [max_prompt, intermediate]
    pub no_bias: DeviceBuffer<f32>,          // empty: GEMMs without bias
    pub no_cut_words: DeviceBuffer<u32>,     // [layers * heads] zeros: prefill without a cut
    // opt-in engine probes, copied (with a sync) when Some: the residual entering each layer (index 0 = embeddings,
    // HF hidden_states[l]), [positions, hidden] per layer, and the rotated query rows of chosen layers. Row r of a
    // call lands at position start_pos + r, so consecutive calls (a context, then its question) fill one capture.
    pub layer_inputs: Option<Vec<Vec<f32>>>,
    pub query_probe: Option<QueryProbe>,
    pub cut: Option<AttentionCut>,
}

/// Slot mining (ROADMAP Q21): query head h of layer l, at query rows whose type has its bit set in word
/// `words[l * heads + h]`, does not see cache rows key_start..key_end. One word per (layer, head) holds any union of
/// rectangles. All words 0 is the plain model. Set the words with `set_words`, which uploads them.
pub struct AttentionCut {
    pub words: Vec<u32>,
    pub words_on_device: DeviceBuffer<u32>,
    pub key_start: usize,
    pub key_end: usize,
    /// one row type (below 32) per position, max_ctx long
    pub row_types: DeviceBuffer<u32>,
}

impl AttentionCut {
    /// No cut yet, over cache rows key_start..key_end, for `layers * heads` words.
    pub fn new(stream: &CudaStream, word_count: usize, key_start: usize, key_end: usize, row_types: &[u32]) -> Result<Self> {
        Ok(AttentionCut {
            words: vec![0; word_count],
            words_on_device: DeviceBuffer::zeroed(stream, word_count)?,
            key_start,
            key_end,
            row_types: DeviceBuffer::from_host(stream, row_types)?,
        })
    }

    pub fn set_words(&mut self, stream: &CudaStream, words: &[u32]) -> Result<()> {
        if words.len() != self.words.len() {
            return Err(Error::Shape(format!("{} cut words, want {}", words.len(), self.words.len())));
        }
        self.words.copy_from_slice(words);
        Ok(self.words_on_device.copy_from_host(stream, words)?)
    }
}

/// BF16 query rows after RoPE, [positions, attention_width] per listed layer, as attention reads them.
pub struct QueryProbe {
    pub layers: Vec<usize>,
    pub rows: Vec<Vec<u16>>,
}

/// Copies rows 0..row_count of `source` into rows first_row.. of `capture`, then syncs (probes only).
pub(crate) fn copy_rows_to_host<T: DeviceCopy>(stream: &CudaStream, source: &DeviceBuffer<T>, row_width: usize, row_count: usize,
                                    capture: &mut [T], first_row: usize) -> Result<()> {
    let capture_length = capture.len();
    let capture_rows = capture.get_mut(first_row * row_width..(first_row + row_count) * row_width)
        .ok_or_else(|| Error::OutOfBounds(format!("capture of {} rows, rows {first_row}.. written", capture_length / row_width)))?;
    assert!(capture_rows.len() <= source.len());
    // SAFETY: both ranges hold capture_rows.len() elements (checked above); the sync below ends the copy before
    // `capture` can be touched again.
    unsafe {
        sys::cuMemcpyDtoHAsync_v2(capture_rows.as_mut_ptr().cast(), source.cu_deviceptr(), size_of_val(capture_rows), stream.cu_stream())
    }.result()?;
    stream.synchronize()?;
    Ok(())
}

impl PrefillScratch {
    /// Buffers for chunks of up to `max_prompt` rows. Longer prompts run in several chunks. Size it for the
    /// common prompt: memory grows linearly (the largest buffer is `gate_up`, max_prompt x 2 x intermediate f32).
    pub fn new(model: &GpuModel, max_prompt: usize, stream: &CudaStream) -> Result<Self> {
        let cfg = &model.cfg;
        let hidden_size = cfg.hidden_size;
        let qkv_rows = model.layers[0].qkv.rows;
        let intermediate_size = cfg.intermediate_size;
        Ok(PrefillScratch {
            max_prompt,
            token_ids: DeviceBuffer::zeroed(stream, max_prompt)?,
            residual: DeviceBuffer::zeroed(stream, max_prompt * hidden_size)?,
            normed_bits: DeviceBuffer::zeroed(stream, max_prompt * hidden_size)?,
            qkv: DeviceBuffer::zeroed(stream, max_prompt * qkv_rows)?,
            q_bits: DeviceBuffer::zeroed(stream, max_prompt * cfg.attention_width())?,
            attn_bits: DeviceBuffer::zeroed(stream, max_prompt * cfg.attention_width())?,
            gate_up: DeviceBuffer::zeroed(stream, max_prompt * 2 * intermediate_size)?,
            activated_bits: DeviceBuffer::zeroed(stream, max_prompt * intermediate_size)?,
            no_bias: DeviceBuffer::zeroed(stream, 0)?,
            no_cut_words: DeviceBuffer::zeroed(stream, cfg.num_hidden_layers * cfg.num_attention_heads)?,
            layer_inputs: None,
            query_probe: None,
            cut: None,
        })
    }
}

/// One cuBLASLt plan per batch GEMM shape, M = BATCH. Every layer shares the four layer shapes.
pub struct BatchGemms {
    pub qkv: CublasGemm,
    pub o: CublasGemm,
    pub gate_up: CublasGemm,
    pub down: CublasGemm,
    pub logits: CublasGemm,
}

/// Everything one batch step touches, `[BATCH, ...]`. Separate from GpuState: single-stream chat stays simple.
/// GEMM inputs are BF16 (as in prefill); the residual stays f32. Rows are independent sequences: row r has its
/// own cache region (`r * max_ctx * kv_width`), [token, position] pair, position limit, done flag and history row.
/// Rows never read each other, so a row's output does not depend on what the other rows hold.
pub struct GpuBatchState {
    pub max_ctx: usize,
    pub residual: DeviceBuffer<f32>,           // [BATCH, hidden]
    pub normed_bits: DeviceBuffer<u16>,        // [BATCH, hidden]
    pub qkv: DeviceBuffer<f32>,                // [BATCH, qkv_rows]; q rotated in place, k and v go to the cache
    pub attn_bits: DeviceBuffer<u16>,          // [BATCH, hidden]
    pub gate_up: DeviceBuffer<f32>,            // [BATCH, 2 * intermediate], interleaved
    pub activated_bits: DeviceBuffer<u16>,     // [BATCH, intermediate]
    pub logits: DeviceBuffer<f32>,             // [BATCH, vocab]
    pub k_cache: Vec<DeviceBuffer<u16>>,       // per layer [BATCH, max_ctx, kv_width] BF16
    pub v_cache: Vec<DeviceBuffer<u16>>,
    pub rope_table: DeviceBuffer<f32>,
    pub partial_max: DeviceBuffer<f32>,        // [BATCH, kv_heads, max_chunks, group]
    pub partial_sum: DeviceBuffer<f32>,
    pub partial_output: DeviceBuffer<f32>,     // [BATCH, kv_heads, max_chunks, group, head_dim]
    pub token_and_position: DeviceBuffer<u32>, // [BATCH, 2]
    pub position_limit: DeviceBuffer<u32>,     // [BATCH]
    pub done: DeviceBuffer<u32>,               // [BATCH]; empty rows start done
    pub token_history: DeviceBuffer<u32>,      // [BATCH, max_ctx]
    pub position_offset: usize,
    pub gemms: BatchGemms,
    pub cublas: Cublas,
}

impl GpuBatchState {
    /// Zeroed state for BATCH rows of up to `max_ctx` positions each, every row done (empty). Also picks the
    /// cuBLASLt algorithm for each GEMM shape, so nothing is planned later, inside a graph capture.
    pub fn new(model: &GpuModel, max_ctx: usize, stream: &CudaStream) -> Result<Self> {
        let cfg = &model.cfg;
        let hidden_size = cfg.hidden_size;
        let intermediate_size = cfg.intermediate_size;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim();
        let qkv_rows = model.layers[0].qkv.rows;
        let max_chunks = max_ctx.div_ceil(ATTENTION_CHUNK);
        let partial_slots = BATCH * cfg.num_key_value_heads * max_chunks * GROUP_SIZE;
        let cache_layers = || (0..cfg.num_hidden_layers)
            .map(|_| DeviceBuffer::<u16>::zeroed(stream, BATCH * max_ctx * kv_width))
            .collect::<std::result::Result<Vec<_>, _>>();
        let cublas = Cublas::new(stream)?;
        let gemm_plan = |matrix: &GpuMatrix| CublasGemm::new(&cublas, BATCH, matrix.rows, matrix.cols);
        let layer = &model.layers[0];
        let gemms = BatchGemms {
            qkv: gemm_plan(&layer.qkv)?,
            o: gemm_plan(&layer.o)?,
            gate_up: gemm_plan(&layer.gate_up)?,
            down: gemm_plan(&layer.down)?,
            logits: gemm_plan(&model.token_embeddings)?,
        };
        Ok(GpuBatchState {
            max_ctx,
            residual: DeviceBuffer::zeroed(stream, BATCH * hidden_size)?,
            normed_bits: DeviceBuffer::zeroed(stream, BATCH * hidden_size)?,
            qkv: DeviceBuffer::zeroed(stream, BATCH * qkv_rows)?,
            attn_bits: DeviceBuffer::zeroed(stream, BATCH * cfg.attention_width())?,
            gate_up: DeviceBuffer::zeroed(stream, BATCH * 2 * intermediate_size)?,
            activated_bits: DeviceBuffer::zeroed(stream, BATCH * intermediate_size)?,
            logits: DeviceBuffer::zeroed(stream, BATCH * cfg.vocab_size)?,
            k_cache: cache_layers()?,
            v_cache: cache_layers()?,
            rope_table: DeviceBuffer::from_host(stream, &rope_table(max_ctx, cfg.head_dim(), cfg.rope_theta))?,
            partial_max: DeviceBuffer::zeroed(stream, partial_slots)?,
            partial_sum: DeviceBuffer::zeroed(stream, partial_slots)?,
            partial_output: DeviceBuffer::zeroed(stream, partial_slots * HEAD_DIM)?,
            token_and_position: DeviceBuffer::zeroed(stream, BATCH * 2)?,
            position_limit: DeviceBuffer::zeroed(stream, BATCH)?,
            done: DeviceBuffer::from_host(stream, &[1u32; BATCH])?,
            token_history: DeviceBuffer::zeroed(stream, BATCH * max_ctx)?,
            position_offset: 0,
            gemms,
            cublas,
        })
    }
}

/// Token ids that end a batch row (for Qwen: `<|im_end|>` and `<|endoftext|>`). `u32::MAX` never matches.
pub struct BatchEndTokens {
    pub first: u32,
    pub second: u32,
}

/// output[BATCH, N] = input[BATCH, K] · W[N, K]ᵀ + beta · output through cuBLASLt. beta = 1 adds into the residual.
fn launch_batch_gemm(stream: &CudaStream, cublas: &Cublas, gemm: &CublasGemm, model: &GpuModel, matrix: &GpuMatrix,
                     input_bits: &DeviceBuffer<u16>, beta: f32, output: &mut DeviceBuffer<f32>) -> Result<()> {
    debug_assert!(input_bits.len() >= BATCH * matrix.cols && output.len() >= BATCH * matrix.rows);
    let weight_address = model.arena.cu_deviceptr() + (matrix.offset * 2) as u64;
    // SAFETY: `gemm` was planned for (BATCH, rows, cols) of this matrix shape; the matrix lies inside the arena at a
    // 128 B boundary; input and output are whole allocations of at least that size; all outlive the stream work
    // (they live in the model and the batch state, which a graph borrows for its whole life).
    unsafe { gemm.run(cublas, stream, weight_address, input_bits.cu_deviceptr(), output.cu_deviceptr(), beta) }
}

/// output[M, N] (+)= input[M, K] · W[N, K]ᵀ + bias on tensor cores. Grid geometry lives here only.
pub fn launch_gemm(kernels: &Kernels, stream: &CudaStream, model: &GpuModel, matrix: &GpuMatrix, token_rows: usize,
                   input_bits: &DeviceBuffer<u16>, bias: &DeviceBuffer<f32>, accumulate: bool, output: &mut DeviceBuffer<f32>) -> Result<()> {
    if matrix.rows % TILE_N != 0 || matrix.cols % TILE_K != 0 {
        return Err(Error::Shape(format!("gemm_mma needs N % {TILE_N} == 0 and K % {TILE_K} == 0, got {} x {}", matrix.rows, matrix.cols)));
    }
    debug_assert!(input_bits.len() >= token_rows * matrix.cols && output.len() >= token_rows * matrix.rows);
    let launch_config = LaunchConfig {
        grid_dim: ((matrix.rows / TILE_N) as u32, token_rows.div_ceil(TILE_M) as u32, 1),
        block_dim: (GEMM_THREADS as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: grid covers N / 128 x ceil(M / 128) tiles; the kernel guards rows >= M; input holds M x K BF16;
    // output holds M x N f32; the matrix lies inside the arena.
    unsafe {
        kernels.gemm.gemm_mma(stream, launch_config, input_bits, &model.arena, matrix.offset, token_rows as u32, matrix.rows as u32,
                              matrix.cols as u32, bias, accumulate as u32, output)?;
    }
    Ok(())
}

impl GpuModel {
    /// Runs one prompt chunk through every layer, layer-major: all rows through layer l, then l + 1.
    /// Writes K and V for positions start_pos..start_pos + rows at `cache_base`. Leaves the final
    /// residual rows in `scratch.residual`. Takes caches instead of GpuState so a batch state can reuse it.
    ///
    /// Per layer: RMSNorm -> qkv GEMM (+bias) -> RoPE, KV write -> causal attention over cache rows
    /// 0..=position -> o GEMM added into the residual -> RMSNorm -> gate_up GEMM -> silu * up -> down GEMM added
    /// into the residual. Every GEMM input is BF16; the residual is f32. Rows of one chunk see each other
    /// causally and see every earlier cache row, so a prompt can be split across calls. With a board, every row
    /// also sees the board's rows.
    pub fn prefill_layers(&self, kernels: &Kernels, stream: &CudaStream, scratch: &mut PrefillScratch, token_ids: &[u32],
                          start_pos: usize, position_offset: usize, rope_table: &DeviceBuffer<f32>,
                          k_cache: &mut [DeviceBuffer<u16>], v_cache: &mut [DeviceBuffer<u16>], cache_base: usize, max_ctx: usize,
                          board: Option<&SlotBoard>) -> Result<()> {
        let token_rows = token_ids.len();
        if token_rows == 0 || token_rows > scratch.max_prompt {
            return Err(Error::OutOfBounds(format!("prompt chunk of {token_rows} rows, scratch holds {}", scratch.max_prompt)));
        }
        let word_count = self.layers.len() * self.cfg.num_attention_heads;
        if let Some(cut) = &scratch.cut {
            if cut.words.len() != word_count || cut.row_types.len() < start_pos + token_rows {
                return Err(Error::Shape(format!("cut: {} words for {word_count} heads, row types for {} positions, chunk ends at {}",
                    cut.words.len(), cut.row_types.len(), start_pos + token_rows)));
            }
        }
        if let Some(board) = board {
            if board.visibility.len() != word_count || board.row_types.len() < start_pos + token_rows {
                return Err(Error::Shape(format!("board: {} visibility words for {word_count} heads, row types for {} positions, chunk ends at {}",
                    board.visibility.len(), board.row_types.len(), start_pos + token_rows)));
            }
        }
        let cfg = &self.cfg;
        let hidden_size = cfg.hidden_size;
        let (num_q_heads, num_kv_heads) = (cfg.num_attention_heads, cfg.num_key_value_heads);
        let mut padded_ids = token_ids.to_vec();
        padded_ids.resize(scratch.max_prompt, 0);
        scratch.token_ids.copy_from_host(stream, &padded_ids)?;
        let rows_config = launch_blocks(token_rows, 256, 0);
        let attention_config = LaunchConfig {
            grid_dim: (token_rows.div_ceil(PREFILL_QUERY_ROWS) as u32, num_q_heads as u32, 1),
            block_dim: (PREFILL_THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        };

        // SAFETY (every launch): grids from token_rows and Config; scratch sized for max_prompt >= token_rows;
        // caches hold max_ctx rows per sequence and start_pos + token_rows <= max_ctx (checked by the caller).
        unsafe {
            kernels.prefill.embed_rows(stream, launch_per_element(token_rows * hidden_size, 256), &self.arena, self.token_embeddings.offset,
                &scratch.token_ids, 1, token_rows as u32, hidden_size as u32, &mut scratch.residual)?;
        }
        for (layer_index, layer) in self.layers.iter().enumerate() {
            if let Some(layer_inputs) = &mut scratch.layer_inputs {
                copy_rows_to_host(stream, &scratch.residual, hidden_size, token_rows, &mut layer_inputs[layer_index], start_pos)?;
            }
            unsafe { kernels.prefill.rmsnorm_rows_bf16(stream, rows_config, &scratch.residual, &layer.attn_norm, cfg.rms_norm_eps, &mut scratch.normed_bits)? };
            launch_gemm(kernels, stream, self, &layer.qkv, token_rows, &scratch.normed_bits, &layer.qkv_bias, false, &mut scratch.qkv)?;
            launch_qk_norm(kernels, stream, self, layer, token_rows, &mut scratch.qkv)?;
            unsafe {
                kernels.prefill.rope_kv_rows(stream, launch_per_element(token_rows * layer.qkv.rows / 2, 256), &scratch.qkv, rope_table,
                    start_pos as u32, position_offset as u32, token_rows as u32, num_q_heads as u32, num_kv_heads as u32, cache_base,
                    &mut scratch.q_bits, &mut k_cache[layer_index], &mut v_cache[layer_index])?;
            }
            if let Some(query_probe) = &mut scratch.query_probe {
                if let Some(probe_index) = query_probe.layers.iter().position(|&probed_layer| probed_layer == layer_index) {
                    copy_rows_to_host(stream, &scratch.q_bits, cfg.attention_width(), token_rows, &mut query_probe.rows[probe_index], start_pos)?;
                }
            }
            // no board: the cache and zero words stand in for the board buffers, the token ids for its row types;
            // none is read with 0 rows
            let (board_keys, board_values, board_rows, board_words, board_row_types) = match board {
                Some(board) => (&board.keys[layer_index], &board.values[layer_index], board.row_count,
                                &board.visibility_on_device, &board.row_types_on_device),
                None => (&k_cache[layer_index], &v_cache[layer_index], 0, &scratch.no_cut_words, &scratch.token_ids),
            };
            // no cut: zero words, so the token ids standing in for the row types are never read
            let (cut_words, cut_key_start, cut_key_end, cut_row_types) = match &scratch.cut {
                Some(cut) => (&cut.words_on_device, cut.key_start, cut.key_end, &cut.row_types),
                None => (&scratch.no_cut_words, 0, 0, &scratch.token_ids),
            };
            let word_base = (layer_index * num_q_heads) as u32;
            unsafe {
                kernels.attention.attention_prefill(stream, attention_config, &scratch.q_bits, &k_cache[layer_index], &v_cache[layer_index],
                    start_pos as u32, token_rows as u32, num_kv_heads as u32, max_ctx as u32, cache_base, board_keys, board_values,
                    board_rows as u32, board_words, board_row_types, cut_words, cut_key_start as u32, cut_key_end as u32, cut_row_types,
                    word_base, &mut scratch.attn_bits)?;
            }
            launch_gemm(kernels, stream, self, &layer.o, token_rows, &scratch.attn_bits, &scratch.no_bias, true, &mut scratch.residual)?;
            unsafe { kernels.prefill.rmsnorm_rows_bf16(stream, rows_config, &scratch.residual, &layer.mlp_norm, cfg.rms_norm_eps, &mut scratch.normed_bits)? };
            launch_gemm(kernels, stream, self, &layer.gate_up, token_rows, &scratch.normed_bits, &scratch.no_bias, false, &mut scratch.gate_up)?;
            let activated_elements = token_rows * cfg.intermediate_size;
            unsafe { kernels.prefill.silu_mul_rows_bf16(stream, launch_per_element(activated_elements, 256), &scratch.gate_up, activated_elements as u32, &mut scratch.activated_bits)? };
            launch_gemm(kernels, stream, self, &layer.down, token_rows, &scratch.activated_bits, &scratch.no_bias, true, &mut scratch.residual)?;
        }
        Ok(())
    }

    /// Prompt path on tensor cores, in chunks of `scratch.max_prompt` rows starting at `state.position`.
    /// Appends: a later call continues the same conversation. Logits for the last row only, in `state.logits`.
    /// Leaves `token_and_position` = [last prompt token, next position], ready for the decode graph,
    /// and `state.position` advanced by the prompt length.
    pub fn prefill(&self, kernels: &Kernels, stream: &CudaStream, state: &mut GpuState, scratch: &mut PrefillScratch, token_ids: &[u32]) -> Result<()> {
        let Some(&last_token_id) = token_ids.last() else { return Ok(()) };
        if state.position + state.position_offset + token_ids.len() > state.max_ctx {
            return Err(Error::OutOfBounds(format!("prompt ends at {} (+ offset {}) > max context {}",
                state.position + token_ids.len(), state.position_offset, state.max_ctx)));
        }
        for chunk_ids in token_ids.chunks(scratch.max_prompt) {
            self.prefill_layers(kernels, stream, scratch, chunk_ids, state.position, state.position_offset, &state.rope_table,
                                &mut state.k_cache, &mut state.v_cache, 0, state.max_ctx, Some(&state.board))?;
            state.position += chunk_ids.len();
        }
        let last_chunk_rows = (token_ids.len() - 1) % scratch.max_prompt + 1;
        let hidden_size = self.cfg.hidden_size;
        // SAFETY: one thread per column; row last_chunk_rows - 1 exists in scratch, row 0 in state.residual;
        // norm_logits as in enqueue_token.
        unsafe {
            kernels.prefill.copy_row(stream, launch_per_element(hidden_size, 256), &scratch.residual, (last_chunk_rows - 1) as u32, 0,
                                     hidden_size as u32, &mut state.residual)?;
            kernels.fused.norm_logits(stream, launch_blocks(LOGITS_BLOCKS, GEMV_BLOCK_THREADS, (hidden_size * 4) as u32), &self.arena,
                self.token_embeddings.offset, &state.residual, &self.final_norm, self.cfg.rms_norm_eps, &mut state.logits)?;
        }
        state.token_and_position.copy_from_host(stream, &[last_token_id, state.position as u32])?;
        Ok(())
    }

    /// One token without a graph: host writes [token, position], then the same kernels as the graph.
    /// Leaves the next-token logits in `state.logits` and advances `state.position`. Slower than replaying a
    /// `TokenGraph` (one launch per kernel), but the host can read anything in between (tests, `layer_outputs`).
    pub fn forward(&self, kernels: &Kernels, stream: &CudaStream, state: &mut GpuState, token_id: u32) -> Result<()> {
        if state.position + state.position_offset >= state.max_ctx {
            return Err(Error::OutOfBounds(format!("pos {} (+ offset {}) is over max context {}", state.position, state.position_offset, state.max_ctx)));
        }
        state.token_and_position.copy_from_host(stream, &[token_id, state.position as u32])?;
        self.enqueue_token(kernels, stream, state)?;
        state.position += 1;
        Ok(())
    }

    /// Every launch for one token: 6 kernels per layer. Reads token and position from device memory only,
    /// so the same calls can be captured into a graph. Ends with advance_position.
    ///
    /// Per layer: norm + qkv + RoPE + KV write (fused) -> split-KV attention (partial, combine) -> o added into
    /// the residual -> norm + gate_up + silu (fused) -> down added into the residual. All activations are f32;
    /// only weights and the KV cache are BF16. Then final norm + logits for the one row.
    pub fn enqueue_token(&self, kernels: &Kernels, stream: &CudaStream, state: &mut GpuState) -> Result<()> {
        let cfg = &self.cfg;
        let hidden_size = cfg.hidden_size;
        let warps_per_block = GEMV_BLOCK_THREADS as usize / WARP_SIZE;
        let input_shared = (hidden_size * 4) as u32;
        let (num_q_heads, num_kv_heads) = (cfg.num_attention_heads as u32, cfg.num_key_value_heads as u32);

        // SAFETY (every launch): grids = rows (or pairs) / warps per block, shared = input length * 4,
        // matrices inside the arena, all state buffers sized from Config.
        unsafe { kernels.elementwise.embed_lookup(stream, launch_per_element(hidden_size, 256), &self.arena, self.token_embeddings.offset, &state.token_and_position, &mut state.residual)? };
        for (layer_index, layer) in self.layers.iter().enumerate() {
            let qkv_pairs = layer.qkv.rows / 2;
            if layer.q_norm.is_some() {
                // Qwen3: QK-norm needs whole heads before RoPE, so the projection, the norm and RoPE are three launches.
                // rope_kv_batch on one row: row 0's cache region and [token, position] pair are this state's.
                unsafe {
                    kernels.fused.norm_linear(stream, launch_blocks(layer.qkv.rows.div_ceil(warps_per_block), GEMV_BLOCK_THREADS, input_shared),
                        &self.arena, layer.qkv.offset, &state.residual, &layer.attn_norm, cfg.rms_norm_eps, &mut state.qkv)?;
                }
                launch_qk_norm(kernels, stream, self, layer, 1, &mut state.qkv)?;
                unsafe {
                    kernels.batch.rope_kv_batch(stream, launch_per_element(qkv_pairs, 256), &layer.qkv_bias, &state.rope_table,
                        &state.token_and_position, state.position_offset as u32, num_q_heads, num_kv_heads, state.max_ctx as u32,
                        &mut state.qkv, &mut state.k_cache[layer_index], &mut state.v_cache[layer_index])?;
                }
            } else {
                unsafe {
                    kernels.fused.norm_qkv_rope_kv(stream, launch_blocks(qkv_pairs.div_ceil(warps_per_block), GEMV_BLOCK_THREADS, input_shared),
                        &self.arena, layer.qkv.offset, &state.residual, &layer.attn_norm, cfg.rms_norm_eps, &layer.qkv_bias, &state.rope_table,
                        &state.token_and_position, state.position_offset as u32, num_q_heads, num_kv_heads,
                        &mut state.qkv, &mut state.k_cache[layer_index], &mut state.v_cache[layer_index])?;
                }
            }
            launch_attention(kernels, stream, state, layer_index, cfg.num_key_value_heads)?;
            launch_linear_residual(kernels, stream, self, &layer.o, &state.attn, &mut state.residual)?;
            unsafe {
                kernels.fused.norm_gate_up_silu(stream, launch_blocks(cfg.intermediate_size.div_ceil(warps_per_block), GEMV_BLOCK_THREADS, input_shared),
                    &self.arena, layer.gate_up.offset, &state.residual, &layer.mlp_norm, cfg.rms_norm_eps, &mut state.activated)?;
            }
            launch_linear_residual(kernels, stream, self, &layer.down, &state.activated, &mut state.residual)?;

            if let Some(layer_outputs) = &mut state.layer_outputs {
                state.residual.copy_to_host(stream, &mut layer_outputs[layer_index])?; // syncs: probe only
            }
        }
        unsafe {
            kernels.fused.norm_logits(stream, launch_blocks(LOGITS_BLOCKS, GEMV_BLOCK_THREADS, input_shared), &self.arena,
                self.token_embeddings.offset, &state.residual, &self.final_norm, cfg.rms_norm_eps, &mut state.logits)?;
            kernels.sample.advance_position(stream, launch_blocks(1, 32, 0), &mut state.token_and_position)?;
        }
        Ok(())
    }

    /// Puts a prompt into batch row `batch_row`: prefill_layers into the row's cache region (in chunks of
    /// `scratch.max_prompt`), last residual row copied into batch.residual. Logits come from `enqueue_batch_logits`.
    /// Sets the row's control words: [last prompt token, prompt length], limit = prompt length + max_new_tokens,
    /// done = 0. Replaces whatever the row held, so a done row can be refilled between steps (graph still valid).
    /// Syncs (host round-trips of the control buffers): call at setup, not per step.
    pub fn prefill_batch_row(&self, kernels: &Kernels, stream: &CudaStream, batch: &mut GpuBatchState, scratch: &mut PrefillScratch,
                             batch_row: usize, token_ids: &[u32], max_new_tokens: usize) -> Result<()> {
        let Some(&last_token_id) = token_ids.last() else { return Err(Error::OutOfBounds(format!("row {batch_row}: empty prompt"))) };
        let prompt_length = token_ids.len();
        let position_limit = prompt_length + max_new_tokens;
        if batch_row >= BATCH || position_limit + batch.position_offset > batch.max_ctx {
            return Err(Error::OutOfBounds(format!("row {batch_row}: {position_limit} positions (+ offset {}) > max context {}",
                batch.position_offset, batch.max_ctx)));
        }
        let kv_width = self.cfg.num_key_value_heads * self.cfg.head_dim();
        let mut start_pos = 0;
        for chunk_ids in token_ids.chunks(scratch.max_prompt) {
            self.prefill_layers(kernels, stream, scratch, chunk_ids, start_pos, batch.position_offset, &batch.rope_table,
                                &mut batch.k_cache, &mut batch.v_cache, batch_row * batch.max_ctx * kv_width, batch.max_ctx, None)?;
            start_pos += chunk_ids.len();
        }
        let last_chunk_rows = (prompt_length - 1) % scratch.max_prompt + 1;
        let hidden_size = self.cfg.hidden_size;
        // SAFETY: one thread per column; source row last_chunk_rows - 1 exists in scratch, row batch_row in batch.residual.
        unsafe {
            kernels.prefill.copy_row(stream, launch_per_element(hidden_size, 256), &scratch.residual, (last_chunk_rows - 1) as u32,
                                     batch_row as u32, hidden_size as u32, &mut batch.residual)?;
        }
        // per-row control words: small host round-trips at setup, outside any graph
        let mut token_and_position = batch.token_and_position.to_host_vec(stream)?;
        token_and_position[batch_row * 2] = last_token_id;
        token_and_position[batch_row * 2 + 1] = prompt_length as u32;
        batch.token_and_position.copy_from_host(stream, &token_and_position)?;
        let mut position_limits = batch.position_limit.to_host_vec(stream)?;
        position_limits[batch_row] = position_limit as u32;
        batch.position_limit.copy_from_host(stream, &position_limits)?;
        let mut done = batch.done.to_host_vec(stream)?;
        done[batch_row] = 0;
        batch.done.copy_from_host(stream, &done)?;
        Ok(())
    }

    /// Final norm + logits for all rows from batch.residual, into `batch.logits` [BATCH, vocab].
    /// Call once after the prompts (the first step's argmax reads these); every step then ends with it.
    pub fn enqueue_batch_logits(&self, kernels: &Kernels, stream: &CudaStream, batch: &mut GpuBatchState) -> Result<()> {
        // SAFETY: one block per batch row; buffers are [BATCH, hidden].
        unsafe { kernels.prefill.rmsnorm_rows_bf16(stream, launch_blocks(BATCH, 256, 0), &batch.residual, &self.final_norm, self.cfg.rms_norm_eps, &mut batch.normed_bits)? };
        launch_batch_gemm(stream, &batch.cublas, &batch.gemms.logits, self, &self.token_embeddings, &batch.normed_bits, 0.0, &mut batch.logits)
    }

    /// One decode step for all rows: argmax, forward, logits, advance. Device memory only: capturable.
    ///
    /// argmax_batch turns the previous logits into each row's token; the forward pass runs it at the row's
    /// position (same layer order as `prefill_layers`, GEMMs on cuBLASLt with M = BATCH); advance_batch records
    /// the token in `token_history`, marks the row done on an end token or its limit, else moves its position on.
    /// Done rows still flow through the GEMMs (fixed M) but change nothing: same position, same cache row.
    pub fn enqueue_batch_step(&self, kernels: &Kernels, stream: &CudaStream, batch: &mut GpuBatchState, end_tokens: &BatchEndTokens) -> Result<()> {
        let cfg = &self.cfg;
        let hidden_size = cfg.hidden_size;
        let (num_q_heads, num_kv_heads) = (cfg.num_attention_heads, cfg.num_key_value_heads);
        let rows_config = launch_blocks(BATCH, 256, 0);
        let max_chunks = batch.max_ctx.div_ceil(ATTENTION_CHUNK);
        let partial_config = LaunchConfig {
            grid_dim: (max_chunks as u32, num_kv_heads as u32, BATCH as u32),
            block_dim: ((ATTENTION_WARPS * WARP_SIZE) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let combine_config = LaunchConfig { grid_dim: (num_q_heads as u32, BATCH as u32, 1), block_dim: (HEAD_DIM as u32, 1, 1), shared_mem_bytes: 0 };

        // SAFETY (every launch): grids are BATCH x the single-stream grid; every buffer is [BATCH, ...] and every
        // row's position stays below its limit <= max_ctx (prefill_batch_row checks, advance_batch stops there).
        unsafe {
            kernels.batch.argmax_batch(stream, launch_blocks(BATCH, 1024, 0), &batch.logits, cfg.vocab_size as u32, &batch.done,
                &mut batch.token_and_position)?;
            kernels.prefill.embed_rows(stream, launch_per_element(BATCH * hidden_size, 256), &self.arena, self.token_embeddings.offset,
                &batch.token_and_position, 2, BATCH as u32, hidden_size as u32, &mut batch.residual)?;
        }
        for (layer_index, layer) in self.layers.iter().enumerate() {
            unsafe { kernels.prefill.rmsnorm_rows_bf16(stream, rows_config, &batch.residual, &layer.attn_norm, cfg.rms_norm_eps, &mut batch.normed_bits)? };
            launch_batch_gemm(stream, &batch.cublas, &batch.gemms.qkv, self, &layer.qkv, &batch.normed_bits, 0.0, &mut batch.qkv)?;
            launch_qk_norm(kernels, stream, self, layer, BATCH, &mut batch.qkv)?; // Qwen3 has no bias, so norm before bias is fine
            unsafe {
                kernels.batch.rope_kv_batch(stream, launch_per_element(BATCH * layer.qkv.rows / 2, 256), &layer.qkv_bias, &batch.rope_table,
                    &batch.token_and_position, batch.position_offset as u32, num_q_heads as u32, num_kv_heads as u32, batch.max_ctx as u32,
                    &mut batch.qkv, &mut batch.k_cache[layer_index], &mut batch.v_cache[layer_index])?;
                // no board: the grid has no board chunk, so the stand-in board arguments are never read
                kernels.attention.attention_partial(stream, partial_config, &batch.qkv, &batch.k_cache[layer_index], &batch.v_cache[layer_index],
                    &batch.token_and_position, num_kv_heads as u32, &batch.k_cache[layer_index], &batch.v_cache[layer_index],
                    &batch.token_and_position, &batch.token_and_position, &batch.token_and_position, 0, max_chunks as u32,
                    &mut batch.partial_max, &mut batch.partial_sum, &mut batch.partial_output)?;
                kernels.batch.attention_combine_batch(stream, combine_config, &batch.partial_max, &batch.partial_sum, &batch.partial_output,
                    &batch.token_and_position, max_chunks as u32, &mut batch.attn_bits)?;
            }
            launch_batch_gemm(stream, &batch.cublas, &batch.gemms.o, self, &layer.o, &batch.attn_bits, 1.0, &mut batch.residual)?;
            unsafe { kernels.prefill.rmsnorm_rows_bf16(stream, rows_config, &batch.residual, &layer.mlp_norm, cfg.rms_norm_eps, &mut batch.normed_bits)? };
            launch_batch_gemm(stream, &batch.cublas, &batch.gemms.gate_up, self, &layer.gate_up, &batch.normed_bits, 0.0, &mut batch.gate_up)?;
            let activated_elements = BATCH * cfg.intermediate_size;
            unsafe { kernels.prefill.silu_mul_rows_bf16(stream, launch_per_element(activated_elements, 256), &batch.gate_up, activated_elements as u32, &mut batch.activated_bits)? };
            launch_batch_gemm(stream, &batch.cublas, &batch.gemms.down, self, &layer.down, &batch.activated_bits, 1.0, &mut batch.residual)?;
        }
        self.enqueue_batch_logits(kernels, stream, batch)?;
        // SAFETY: one thread per row.
        unsafe {
            kernels.batch.advance_batch(stream, launch_blocks(1, BATCH as u32, 0), end_tokens.first, end_tokens.second, batch.max_ctx as u32,
                &batch.position_limit, &mut batch.token_and_position, &mut batch.done, &mut batch.token_history)?;
        }
        Ok(())
    }
}
