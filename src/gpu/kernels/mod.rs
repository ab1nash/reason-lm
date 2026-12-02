//! Low-level GPU math: the device kernels (`ops`), the device helpers they call, and the cuBLASLt bindings.
//! Model code above this level only launches these through `Kernels` and `CublasGemm`.
use cuda_device::cuda_module;

pub mod device;
pub mod cublas;

// this is the only cuda module being called. 
// adding other #[cuda-modules] can/will cause a mismatch and undef behavior.
#[cuda_module]
pub mod ops {
    pub mod elementwise {
        use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
        use cuda_device::convert;
        use super::sample::TOKEN_SLOT;

        #[kernel]
        #[launch_bounds(256)]
        #[launch_contract(domain = 1, block = (256, 1, 1), requires = (addend.len() >= target.len()))]
        pub fn residual_add(mut target: DisjointSlice<f32>, addend: &[f32]) {
            let idx = thread::index_1d();
            let el_idx = idx.get();
            // some bc thread safe
            if let Some(target_value) = target.get_mut(idx) {
                *target_value += addend[el_idx];
            }
        }

        /// residual = row `token_and_position[TOKEN_SLOT]` of the BF16 embedding matrix, widened to f32.
        #[kernel]
        pub fn embed_lookup(arena: &[u16], embed_offset: usize, token_and_position: &[u32], mut residual: DisjointSlice<f32>) {
            let index = thread::index_1d();
            let element = index.get();
            let hidden_size = residual.len();
            let token_id = token_and_position[TOKEN_SLOT] as usize;
            if let Some(residual_value) = residual.get_mut(index) {
                *residual_value = convert::bf16_to_f32(arena[embed_offset + token_id * hidden_size + element]);
            }
        }
    }

    pub mod reduce {
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread};
        use crate::gpu::kernels::device::{MAX_WARPS, block_argmax};

        /// result[0] = index of the largest logit. One block of 1024 threads.
        #[kernel]
        pub fn argmax(logits: &[f32], mut result: DisjointSlice<u32>) {
            static mut PARTIAL_VALUES: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            static mut PARTIAL_INDICES: SharedArray<u32, MAX_WARPS> = SharedArray::UNINIT;
            let thread_in_block = thread::threadIdx_x() as usize;
            let block_threads = thread::blockDim_x() as usize;

            let mut best_value = f32::NEG_INFINITY;
            let mut best_index = u32::MAX;
            let mut token_id = thread_in_block;
            while token_id < logits.len() {
                // indices rise inside one thread, so strict `>` keeps the lowest index on ties
                if logits[token_id] > best_value {
                    best_value = logits[token_id];
                    best_index = token_id as u32;
                }
                token_id += block_threads;
            }
            // SAFETY: all threads call; both arrays have MAX_WARPS slots.
            let (_, winner) = unsafe {
                block_argmax(best_value, best_index,
                    SharedArray::as_raw_mut_ptr(&raw mut PARTIAL_VALUES),
                    SharedArray::as_raw_mut_ptr(&raw mut PARTIAL_INDICES))
            };
            if thread_in_block == 0 {
                // SAFETY: one writer, slot 0.
                unsafe { *result.get_unchecked_mut(0) = winner };
            }
        }
    }

    pub mod attention {
        use cuda_device::async_copy::{cp_async_cg_zfill_16, cp_async_commit_group, cp_async_wait_group};
        use cuda_device::convert::{bf16_to_f32, f32_to_bf16_rne};
        use cuda_device::wmma::{ldmatrix_x4, ldmatrix_x4_trans, mma_m16n8k16_f32_bf16};
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};
        use crate::gpu::kernels::device::{WARP_SIZE, warp_sum};
        use super::sample::POSITION_SLOT;

        /// Register arrays need compile-time sizes. The host asserts these against Config.
        /// Qwen2.5-0.5B: 64 and 7. Qwen3-1.7B (feature `qwen3`): 128 and 2.
        #[cfg(not(feature = "qwen3"))]
        pub const HEAD_DIM: usize = 64;
        #[cfg(not(feature = "qwen3"))]
        pub const GROUP_SIZE: usize = 7;
        #[cfg(feature = "qwen3")]
        pub const HEAD_DIM: usize = 128;
        #[cfg(feature = "qwen3")]
        pub const GROUP_SIZE: usize = 2;
        /// Cache positions per `attention_partial` block.
        pub const ATTENTION_CHUNK: usize = 64;
        pub const ATTENTION_WARPS: usize = 4;
        const DIMS_PER_LANE: usize = HEAD_DIM / WARP_SIZE;

        /// GQA + split-KV (Flash-Decoding). Grid = (max_chunks, num_kv_heads, batch rows), ATTENTION_WARPS warps.
        /// One block handles ATTENTION_CHUNK positions of one KV head for all GROUP_SIZE q heads in it:
        /// each K/V row is loaded once and used 7 times. Writes unnormalized (max, sum, acc)
        /// per q head; `attention_combine` merges the chunks. Blocks past `pos` exit at once.
        /// Batch row = blockIdx.z: every buffer holds gridDim.z equal row regions, `token_and_position` a
        /// [token, position] pair per row. gridDim.z = 1 is single-stream decode.
        /// Chunk `cache_chunks` (single stream only, grid x = cache_chunks + 1) is the slot board: rows
        /// 0..board_rows[0]. q head h sees them when the bit of the token's type (`board_row_types` at its position)
        /// is set in `board_words[word_base + h]`; a head that does not ends with sum 0, which combine adds as 0.
        /// Row count, words and types are read on device, so a captured graph sees board rewrites.
        #[kernel]
        pub fn attention_partial(qkv: &[f32], k_cache: &[u16], v_cache: &[u16], token_and_position: &[u32], num_kv_heads: u32,
                                 board_keys: &[u16], board_values: &[u16], board_rows: &[u32], board_words: &[u32],
                                 board_row_types: &[u32], word_base: u32, cache_chunks: u32,
                                 mut partial_max: DisjointSlice<f32>, mut partial_sum: DisjointSlice<f32>,
                                 mut partial_output: DisjointSlice<f32>) {
            static mut WARP_MAX: SharedArray<f32, { ATTENTION_WARPS * GROUP_SIZE }> = SharedArray::UNINIT;
            static mut WARP_SUM: SharedArray<f32, { ATTENTION_WARPS * GROUP_SIZE }> = SharedArray::UNINIT;
            static mut WARP_OUTPUT: SharedArray<f32, { ATTENTION_WARPS * GROUP_SIZE * HEAD_DIM }> = SharedArray::UNINIT;
            let chunk = thread::blockIdx_x() as usize;
            let max_chunks = thread::gridDim_x() as usize;
            let kv_head = thread::blockIdx_y() as usize;
            let batch_row = thread::blockIdx_z() as usize;
            let batch_rows = thread::gridDim_z() as usize;
            let qkv_base = batch_row * (qkv.len() / batch_rows);
            let cache_base = batch_row * (k_cache.len() / batch_rows);
            let state_base = batch_row * (partial_max.len() / batch_rows);
            let on_board = chunk == cache_chunks as usize;
            let positions = token_and_position[batch_row * 2 + POSITION_SLOT] as usize + 1;
            let (chunk_start, chunk_end) = if on_board {
                (0, board_rows[0] as usize)
            } else {
                (chunk * ATTENTION_CHUNK, (chunk * ATTENTION_CHUNK + ATTENTION_CHUNK).min(positions))
            };
            if chunk_start >= chunk_end {
                return; // whole block exits together; combine never reads this chunk
            }
            let (key_rows, value_rows, rows_base) = if on_board { (board_keys, board_values, 0) } else { (k_cache, v_cache, cache_base) };
            let kv_width = num_kv_heads as usize * HEAD_DIM;
            let lane = warp::lane_id() as usize;
            let warp_index = thread::threadIdx_x() as usize / WARP_SIZE;
            let lane_dim = lane * DIMS_PER_LANE;
            let scale = 1.0 / (HEAD_DIM as f32).sqrt();
            let warp_max_slots = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WARP_MAX) };
            let warp_sum_slots = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WARP_SUM) };
            let warp_output_slots = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WARP_OUTPUT) };

            // Fixed-trip loops are `#[unroll] while` so the per-head arrays stay in registers (see gemm_mma).
            let mut q_part = [[0.0f32; DIMS_PER_LANE]; GROUP_SIZE];
            let mut head_in_group = 0;
            #[unroll]
            while head_in_group < GROUP_SIZE {
                let q_start = qkv_base + (kv_head * GROUP_SIZE + head_in_group) * HEAD_DIM + lane_dim;
                let mut slot = 0;
                #[unroll]
                while slot < DIMS_PER_LANE {
                    q_part[head_in_group][slot] = qkv[q_start + slot] * scale;
                    slot += 1;
                }
                head_in_group += 1;
            }
            let mut head_sees_board = [true; GROUP_SIZE];
            if on_board {
                let row_type = board_row_types[positions - 1];
                let mut head_in_group = 0;
                #[unroll]
                while head_in_group < GROUP_SIZE {
                    let word = board_words[word_base as usize + kv_head * GROUP_SIZE + head_in_group];
                    head_sees_board[head_in_group] = (word >> row_type) & 1 != 0;
                    head_in_group += 1;
                }
            }
            // not -inf: -inf - -inf = NaN in the first correction
            let mut running_max = [f32::MIN; GROUP_SIZE];
            let mut running_sum = [0.0f32; GROUP_SIZE];
            let mut running_output = [[0.0f32; DIMS_PER_LANE]; GROUP_SIZE];

            let mut cached_pos = chunk_start + warp_index;
            while cached_pos < chunk_end {
                let row_start = rows_base + cached_pos * kv_width + kv_head * HEAD_DIM + lane_dim;
                let mut k_part = [0.0f32; DIMS_PER_LANE];
                let mut v_part = [0.0f32; DIMS_PER_LANE];
                let mut slot = 0;
                #[unroll]
                while slot < DIMS_PER_LANE {
                    k_part[slot] = bf16_to_f32(key_rows[row_start + slot]);
                    v_part[slot] = bf16_to_f32(value_rows[row_start + slot]);
                    slot += 1;
                }
                let mut head_in_group = 0;
                #[unroll]
                while head_in_group < GROUP_SIZE {
                    let mut lane_dot = 0.0f32;
                    let mut slot = 0;
                    #[unroll]
                    while slot < DIMS_PER_LANE {
                        lane_dot += q_part[head_in_group][slot] * k_part[slot];
                        slot += 1;
                    }
                    let score = warp_sum(lane_dot);
                    let score = if head_sees_board[head_in_group] { score } else { f32::NEG_INFINITY };
                    let new_max = running_max[head_in_group].max(score);
                    let correction = (running_max[head_in_group] - new_max).exp();
                    let weight = (score - new_max).exp();
                    let mut slot = 0;
                    #[unroll]
                    while slot < DIMS_PER_LANE {
                        running_output[head_in_group][slot] = running_output[head_in_group][slot] * correction + weight * v_part[slot];
                        slot += 1;
                    }
                    running_sum[head_in_group] = running_sum[head_in_group] * correction + weight;
                    running_max[head_in_group] = new_max;
                    head_in_group += 1;
                }
                cached_pos += ATTENTION_WARPS;
            }

            // SAFETY: slot (warp, head) is written by that warp only; read after the barrier.
            unsafe {
                let mut head_in_group = 0;
                #[unroll]
                while head_in_group < GROUP_SIZE {
                    let state_slot = warp_index * GROUP_SIZE + head_in_group;
                    if lane == 0 {
                        *warp_max_slots.add(state_slot) = running_max[head_in_group];
                        *warp_sum_slots.add(state_slot) = running_sum[head_in_group];
                    }
                    let mut slot = 0;
                    #[unroll]
                    while slot < DIMS_PER_LANE {
                        *warp_output_slots.add(state_slot * HEAD_DIM + lane_dim + slot) = running_output[head_in_group][slot];
                        slot += 1;
                    }
                    head_in_group += 1;
                }
            }
            thread::sync_threads();

            // 128 threads merge GROUP_SIZE x HEAD_DIM outputs, strided
            let block_threads = ATTENTION_WARPS * WARP_SIZE;
            let mut output_index = thread::threadIdx_x() as usize;
            while output_index < GROUP_SIZE * HEAD_DIM {
                let head_in_group = output_index / HEAD_DIM;
                let dim = output_index % HEAD_DIM;
                let mut chunk_max = f32::MIN;
                for other_warp in 0..ATTENTION_WARPS {
                    chunk_max = chunk_max.max(unsafe { *warp_max_slots.add(other_warp * GROUP_SIZE + head_in_group) });
                }
                let mut chunk_sum = 0.0f32;
                let mut chunk_output = 0.0f32;
                for other_warp in 0..ATTENTION_WARPS {
                    let state_slot = other_warp * GROUP_SIZE + head_in_group;
                    let correction = (unsafe { *warp_max_slots.add(state_slot) } - chunk_max).exp();
                    chunk_sum += unsafe { *warp_sum_slots.add(state_slot) } * correction;
                    chunk_output += unsafe { *warp_output_slots.add(state_slot * HEAD_DIM + dim) } * correction;
                }
                let state_index = state_base + (kv_head * max_chunks + chunk) * GROUP_SIZE + head_in_group;
                // SAFETY: (kv_head, chunk, head_in_group, dim) has one writer; dim 0 also writes max and sum.
                unsafe {
                    *partial_output.get_unchecked_mut(state_index * HEAD_DIM + dim) = chunk_output;
                    if dim == 0 {
                        *partial_max.get_unchecked_mut(state_index) = chunk_max;
                        *partial_sum.get_unchecked_mut(state_index) = chunk_sum;
                    }
                }
                output_index += block_threads;
            }
        }

        /// Merges the chunks of `attention_partial`, the board's chunk (index `cache_chunks`) too when it has rows.
        /// One block of HEAD_DIM threads per q head. out = sum(acc_i * exp(m_i - m)) / sum(l_i * exp(m_i - m)), m = max(m_i).
        #[kernel]
        pub fn attention_combine(partial_max: &[f32], partial_sum: &[f32], partial_output: &[f32], token_and_position: &[u32],
                                 board_rows: &[u32], cache_chunks: u32, mut attn: DisjointSlice<f32>) {
            let q_head = thread::blockIdx_x() as usize;
            let dim = thread::threadIdx_x() as usize;
            let kv_head = q_head / GROUP_SIZE;
            let head_in_group = q_head % GROUP_SIZE;
            let cache_chunk_count = (token_and_position[POSITION_SLOT] as usize + 1).div_ceil(ATTENTION_CHUNK);
            let chunk_count = cache_chunk_count + (board_rows[0] > 0) as usize;
            let chunk_base = kv_head * (cache_chunks as usize + 1);
            // the board's chunk sits at cache_chunks, after the unused cache chunks
            let chunk_slot = |chunk: usize| if chunk < cache_chunk_count { chunk } else { cache_chunks as usize };

            let mut global_max = f32::MIN;
            for chunk in 0..chunk_count {
                global_max = global_max.max(partial_max[(chunk_base + chunk_slot(chunk)) * GROUP_SIZE + head_in_group]);
            }
            let mut total_sum = 0.0f32;
            let mut output = 0.0f32;
            for chunk in 0..chunk_count {
                let state_index = (chunk_base + chunk_slot(chunk)) * GROUP_SIZE + head_in_group;
                let correction = (partial_max[state_index] - global_max).exp();
                total_sum += partial_sum[state_index] * correction;
                output += partial_output[state_index * HEAD_DIM + dim] * correction;
            }
            // SAFETY: one writer per (q_head, dim).
            unsafe { *attn.get_unchecked_mut(q_head * HEAD_DIM + dim) = output / total_sum };
        }

        /// Query rows per `attention_prefill` block: 4 warps x 16 rows (one m16 tile each).
        pub const PREFILL_QUERY_ROWS: usize = 64;
        pub const PREFILL_THREADS: usize = 128;
        const PREFILL_KEY_TILE: usize = 64;
        const KV_WORDS_PER_ROW: usize = HEAD_DIM / 2;          // 128 B rows (256 B for Qwen3)
        const KV_TILE_WORDS: usize = PREFILL_KEY_TILE * KV_WORDS_PER_ROW;
        const KV_CHUNKS_PER_ROW: usize = HEAD_DIM / 8;          // 16 B chunks
        /// Scores: 8 C fragments x 4 slots over 64 keys.
        const FRAGMENT_ELEMENTS: usize = (PREFILL_KEY_TILE / 8) * 4;
        /// Output: HEAD_DIM / 8 C fragments x 4 slots. Equal to FRAGMENT_ELEMENTS only when HEAD_DIM = 64.
        const OUTPUT_ELEMENTS: usize = (HEAD_DIM / 8) * 4;

        /// u32 offset of 16 B chunk `chunk` (0..HEAD_DIM / 8) of row `row` in a [64, HEAD_DIM] BF16 tile.
        /// Rows that are a multiple of 128 B put all 8 rows of an ldmatrix on the same banks; XOR with row % 8 spreads them.
        #[inline(always)]
        fn kv_tile_word(row: usize, chunk: usize) -> usize {
            row * KV_WORDS_PER_ROW + (chunk ^ (row % 8)) * 4
        }

        #[inline(always)]
        fn pack_bf16_rne(low: f32, high: f32) -> u32 {
            f32_to_bf16_rne(low) as u32 | ((f32_to_bf16_rne(high) as u32) << 16)
        }

        /// Causal FlashAttention-2 forward over a prompt chunk. Grid = (ceil(rows / 64), num_q_heads), 128 threads.
        /// Warp w owns query rows w*16 .. w*16+16 of its block. Query row i sits at position start_pos + i and
        /// attends cache rows 0..=start_pos + i: earlier turns plus this chunk. Scores never leave registers.
        /// `cache_base` = element offset of this sequence's cache rows (0 single-stream).
        /// Then, if `board_rows` > 0, one more key tile: the slot board's first `board_rows` rows (every board row
        /// sits at a position before every query row). A query row sees them when the bit of its type
        /// (`board_row_types`, by position) is set in this head's visibility word `board_words[word_base + q_head]`.
        /// A row that sees none gets weight 0 and correction 1: bit for bit as with no board rows.
        /// Cut (slot mining): a query row whose type (`cut_row_types`, by position) has its bit set in this head's
        /// word `cut_words[word_base + q_head]` does not see cache rows cut_key_start..cut_key_end. With a zero word
        /// nothing is cut and `cut_row_types` is never read; with no board rows `board_row_types` is never read.
        #[kernel]
        pub fn attention_prefill(q_bits: &[u16], k_cache: &[u16], v_cache: &[u16], start_pos: u32, token_rows: u32,
                                 num_kv_heads: u32, max_ctx: u32, cache_base: usize, board_keys: &[u16], board_values: &[u16],
                                 board_rows: u32, board_words: &[u32], board_row_types: &[u32], cut_words: &[u32],
                                 cut_key_start: u32, cut_key_end: u32, cut_row_types: &[u32], word_base: u32,
                                 mut attn_bits: DisjointSlice<u16>) {
            static mut K_TILE: SharedArray<u32, KV_TILE_WORDS, 128> = SharedArray::UNINIT;
            static mut V_TILE: SharedArray<u32, KV_TILE_WORDS, 128> = SharedArray::UNINIT;
            let k_tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut K_TILE) };
            let v_tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut V_TILE) };
            let (start_pos, token_rows, max_ctx) = (start_pos as usize, token_rows as usize, max_ctx as usize);
            let query_tile = thread::blockIdx_x() as usize;
            let q_head = thread::blockIdx_y() as usize;
            let hidden_size = thread::gridDim_y() as usize * HEAD_DIM;
            let kv_head = q_head / GROUP_SIZE;
            let kv_width = num_kv_heads as usize * HEAD_DIM;
            let thread_in_block = thread::threadIdx_x() as usize;
            let lane = warp::lane_id() as usize;
            let warp_index = thread_in_block / WARP_SIZE;
            let (group, thread_in_group) = (lane / 4, lane % 4);
            let scale = 1.0 / (HEAD_DIM as f32).sqrt();

            // this lane's two query rows (C layout: group and group + 8)
            let row_low = query_tile * PREFILL_QUERY_ROWS + warp_index * 16 + group;
            let rows = [row_low, row_low + 8];
            let query_pos = [start_pos + rows[0], start_pos + rows[1]];
            let word_index = word_base as usize + q_head;
            let cut_word = cut_words[word_index];
            let row_cut = |row: usize| cut_word != 0 && row < token_rows && (cut_word >> cut_row_types[start_pos + row]) & 1 != 0;
            let rows_cut = [row_cut(rows[0]), row_cut(rows[1])];
            let (cut_key_start, cut_key_end) = (cut_key_start as usize, cut_key_end as usize);
            let board_word = board_words[word_index];
            let row_sees_board = |row: usize| board_rows > 0 && row < token_rows && (board_word >> board_row_types[start_pos + row]) & 1 != 0;
            let rows_see_board = [row_sees_board(rows[0]), row_sees_board(rows[1])];

            // Q fragments for 16 rows x HEAD_DIM dims (HEAD_DIM / 16 k16 steps), read once from global
            let q_pair = |row: usize, dim: usize| -> u32 {
                if row < token_rows {
                    let index = row * hidden_size + q_head * HEAD_DIM + dim;
                    q_bits[index] as u32 | ((q_bits[index + 1] as u32) << 16)
                } else {
                    0
                }
            };
            // Fixed-trip loops are `#[unroll] while` so the fragment arrays stay in registers (see gemm_mma).
            // Loops over FRAGMENT_ELEMENTS walk (group, slot) of 8 C fragments: group = element / 4, slot = element % 4.
            let mut q_fragments = [[0u32; 4]; HEAD_DIM / 16];
            let mut k_step = 0;
            #[unroll]
            while k_step < HEAD_DIM / 16 {
                let dim = k_step * 16 + thread_in_group * 2;
                q_fragments[k_step] = [q_pair(rows[0], dim), q_pair(rows[1], dim), q_pair(rows[0], dim + 8), q_pair(rows[1], dim + 8)];
                k_step += 1;
            }

            // not -inf: -inf - -inf = NaN in the first correction
            let mut row_max = [f32::MIN; 2];
            let mut row_sum = [0.0f32; 2];   // this lane's share; quad-reduced at the end
            let mut output = [[0.0f32; 4]; HEAD_DIM / 8];

            let block_last_row = ((query_tile + 1) * PREFILL_QUERY_ROWS).min(token_rows) - 1;
            let key_tiles = (start_pos + block_last_row) / PREFILL_KEY_TILE + 1; // causal: tiles past the last query are skipped
            let board_rows = board_rows as usize;
            let tile_count = key_tiles + (board_rows > 0) as usize;
            for tile_index in 0..tile_count {
                let on_board = tile_index == key_tiles;
                let key_start = if on_board { 0 } else { tile_index * PREFILL_KEY_TILE };
                let (key_source, value_source, source_base, source_rows) = if on_board {
                    (board_keys.as_ptr(), board_values.as_ptr(), 0, board_rows)
                } else {
                    (k_cache.as_ptr(), v_cache.as_ptr(), cache_base, max_ctx)
                };
                // K and V tiles: 64 rows x HEAD_DIM / 8 chunks each, spread over the 128 threads
                let mut load = 0;
                #[unroll]
                while load < PREFILL_KEY_TILE * KV_CHUNKS_PER_ROW / PREFILL_THREADS {
                    let chunk_index = thread_in_block + load * PREFILL_THREADS;
                    let (row, chunk) = (chunk_index / KV_CHUNKS_PER_ROW, chunk_index % KV_CHUNKS_PER_ROW);
                    let key_pos = key_start + row;
                    let valid = key_pos < source_rows;
                    let source_index = source_base + (if valid { key_pos } else { 0 }) * kv_width + kv_head * HEAD_DIM + chunk * 8;
                    let source_bytes = if valid { 16 } else { 0 };
                    // SAFETY: 16 B aligned chunk inside this tile; source in bounds (row 0 when invalid, 0 bytes copied).
                    unsafe {
                        cp_async_cg_zfill_16(k_tile.add(kv_tile_word(row, chunk)), key_source.add(source_index).cast(), source_bytes);
                        cp_async_cg_zfill_16(v_tile.add(kv_tile_word(row, chunk)), value_source.add(source_index).cast(), source_bytes);
                    }
                    load += 1;
                }
                unsafe {
                    cp_async_commit_group();
                    cp_async_wait_group(0);
                }
                thread::sync_threads();

                // S = Q Kᵀ: 16 rows x 64 keys = 8 n8 tiles. K tile is [key][dim] = B in "col" layout.
                let mut scores = [[0.0f32; 4]; PREFILL_KEY_TILE / 8];
                let mut k_step = 0;
                #[unroll]
                while k_step < HEAD_DIM / 16 {
                    let mut key_pair = 0;
                    #[unroll]
                    while key_pair < PREFILL_KEY_TILE / 16 {
                        let row = key_pair * 16 + lane % 8 + (lane / 16) * 8;
                        let chunk = k_step * 2 + (lane / 8) % 2;
                        // SAFETY: all lanes converged; tile visible after the barrier above.
                        unsafe {
                            let registers = ldmatrix_x4(k_tile.add(kv_tile_word(row, chunk)) as *const u32);
                            scores[2 * key_pair] = mma_m16n8k16_f32_bf16(scores[2 * key_pair], q_fragments[k_step], [registers[0], registers[1]]);
                            scores[2 * key_pair + 1] = mma_m16n8k16_f32_bf16(scores[2 * key_pair + 1], q_fragments[k_step], [registers[2], registers[3]]);
                        }
                        key_pair += 1;
                    }
                    k_step += 1;
                }

                // scale, mask (causal and cut on the cache, row count and visibility on the board), per-row tile max
                let mut tile_max = [f32::MIN; 2];
                let mut element = 0;
                #[unroll]
                while element < FRAGMENT_ELEMENTS {
                    let (key_group, slot) = (element / 4, element % 4);
                    let half = slot / 2;
                    let key_pos = key_start + key_group * 8 + thread_in_group * 2 + slot % 2;
                    let key_cut = rows_cut[half] && cut_key_start <= key_pos && key_pos < cut_key_end;
                    let visible = if on_board { key_pos < board_rows && rows_see_board[half] } else { key_pos <= query_pos[half] && !key_cut };
                    let value = if visible { scores[key_group][slot] * scale } else { f32::NEG_INFINITY };
                    scores[key_group][slot] = value;
                    tile_max[half] = tile_max[half].max(value);
                    element += 1;
                }
                // the 4 lanes of a quad hold the same two rows: reduce across them
                let mut correction = [0.0f32; 2];
                let mut half = 0;
                #[unroll]
                while half < 2 {
                    tile_max[half] = tile_max[half].max(warp::shuffle_xor_f32(tile_max[half], 1));
                    tile_max[half] = tile_max[half].max(warp::shuffle_xor_f32(tile_max[half], 2));
                    let new_max = row_max[half].max(tile_max[half]);
                    correction[half] = (row_max[half] - new_max).exp();
                    row_max[half] = new_max;
                    half += 1;
                }
                let mut tile_sum = [0.0f32; 2];
                let mut element = 0;
                #[unroll]
                while element < FRAGMENT_ELEMENTS {
                    let (key_group, slot) = (element / 4, element % 4);
                    let weight = (scores[key_group][slot] - row_max[slot / 2]).exp();
                    scores[key_group][slot] = weight;
                    tile_sum[slot / 2] += weight;
                    element += 1;
                }
                let mut element = 0;
                #[unroll]
                while element < OUTPUT_ELEMENTS {
                    let (dim_group, slot) = (element / 4, element % 4);
                    output[dim_group][slot] *= correction[slot / 2];
                    element += 1;
                }
                row_sum[0] = row_sum[0] * correction[0] + tile_sum[0];
                row_sum[1] = row_sum[1] * correction[1] + tile_sum[1];

                // O += P V. The C fragments of key groups 2s and 2s+1 are exactly the A fragment of k-step s.
                // V tile is [key][dim]: B needs k = key contiguous, so ldmatrix .trans.
                let mut k_step = 0;
                #[unroll]
                while k_step < PREFILL_KEY_TILE / 16 {
                    let weight_fragment = [
                        pack_bf16_rne(scores[2 * k_step][0], scores[2 * k_step][1]),
                        pack_bf16_rne(scores[2 * k_step][2], scores[2 * k_step][3]),
                        pack_bf16_rne(scores[2 * k_step + 1][0], scores[2 * k_step + 1][1]),
                        pack_bf16_rne(scores[2 * k_step + 1][2], scores[2 * k_step + 1][3]),
                    ];
                    let mut dim_pair = 0;
                    #[unroll]
                    while dim_pair < HEAD_DIM / 16 {
                        let row = k_step * 16 + lane % 8 + ((lane / 8) % 2) * 8;
                        let chunk = dim_pair * 2 + lane / 16;
                        // SAFETY: all lanes converged; tile visible after the barrier above.
                        unsafe {
                            let registers = ldmatrix_x4_trans(v_tile.add(kv_tile_word(row, chunk)) as *const u32);
                            output[2 * dim_pair] = mma_m16n8k16_f32_bf16(output[2 * dim_pair], weight_fragment, [registers[0], registers[1]]);
                            output[2 * dim_pair + 1] = mma_m16n8k16_f32_bf16(output[2 * dim_pair + 1], weight_fragment, [registers[2], registers[3]]);
                        }
                        dim_pair += 1;
                    }
                    k_step += 1;
                }
                thread::sync_threads(); // next tile overwrites K and V
            }

            let mut half = 0;
            #[unroll]
            while half < 2 {
                row_sum[half] += warp::shuffle_xor_f32(row_sum[half], 1);
                row_sum[half] += warp::shuffle_xor_f32(row_sum[half], 2);
                half += 1;
            }
            let mut element = 0;
            #[unroll]
            while element < OUTPUT_ELEMENTS {
                let (dim_group, slot) = (element / 4, element % 4);
                let half = slot / 2;
                if rows[half] < token_rows {
                    let dim = dim_group * 8 + thread_in_group * 2 + slot % 2;
                    // SAFETY: (row, q_head, dim) has one owner lane.
                    unsafe { *attn_bits.get_unchecked_mut(rows[half] * hidden_size + q_head * HEAD_DIM + dim) = f32_to_bf16_rne(output[dim_group][slot] / row_sum[half]) };
                }
                element += 1;
            }
        }
    }

    pub mod sample {
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};
        use crate::gpu::kernels::device::{MAX_WARPS, WARP_SIZE, block_argmax, warp_max, warp_sum};

        pub const TOP_K: usize = 16;
        pub const TOKEN_SLOT: usize = 0;
        pub const POSITION_SLOT: usize = 1;

        /// SplitMix64 finalizer on (seed, counter): same inputs, same number. No state to carry
        /// between tokens, so it works inside a replayed graph. Returns [0, 1).
        #[inline(always)]
        fn uniform_from_counter(seed: u64, counter: u64) -> f32 {
            let mut mixed = seed ^ counter.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            mixed ^= mixed >> 31;
            (mixed >> 40) as f32 / (1u64 << 24) as f32
        }

        /// The TOP_K largest logits, sorted descending. One block of 1024 threads.
        /// Each thread keeps its own sorted top-K over a strided slice; then TOP_K rounds of
        /// block argmax over the threads' current heads pick the global order.
        #[kernel]
        pub fn top_k(logits: &[f32], mut top_values: DisjointSlice<f32>, mut top_ids: DisjointSlice<u32>) {
            static mut PARTIAL_VALUES: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            static mut PARTIAL_INDICES: SharedArray<u32, MAX_WARPS> = SharedArray::UNINIT;
            let thread_in_block = thread::threadIdx_x() as usize;
            let block_threads = thread::blockDim_x() as usize;

            let mut local_values = [f32::NEG_INFINITY; TOP_K];
            let mut local_ids = [u32::MAX; TOP_K];
            let mut token_id = thread_in_block;
            while token_id < logits.len() {
                let value = logits[token_id];
                if value > local_values[TOP_K - 1] {
                    let mut slot = TOP_K - 1;
                    while slot > 0 && local_values[slot - 1] < value {
                        local_values[slot] = local_values[slot - 1];
                        local_ids[slot] = local_ids[slot - 1];
                        slot -= 1;
                    }
                    local_values[slot] = value;
                    local_ids[slot] = token_id as u32;
                }
                token_id += block_threads;
            }

            let partial_values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTIAL_VALUES) };
            let partial_indices = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTIAL_INDICES) };
            let mut head = 0usize;
            for round in 0..TOP_K {
                let (offer_value, offer_id) = if head < TOP_K { (local_values[head], local_ids[head]) } else { (f32::NEG_INFINITY, u32::MAX) };
                // SAFETY: every thread runs every round; both arrays have MAX_WARPS slots.
                let (winner_value, winner_id) = unsafe { block_argmax(offer_value, offer_id, partial_values, partial_indices) };
                if offer_id == winner_id {
                    head += 1; // each token id lives in exactly one thread, so only the winner pops
                }
                if thread_in_block == 0 {
                    // SAFETY: slot `round` has one writer.
                    unsafe {
                        *top_values.get_unchecked_mut(round) = winner_value;
                        *top_ids.get_unchecked_mut(round) = winner_id;
                    }
                }
            }
        }

        /// One warp, lane i = candidate i. Same steps as `Sampler::sample` after top-k:
        /// softmax with temperature, keep candidates until cumulative prob >= top_p, draw.
        /// Writes the drawn token into token_and_position[TOKEN_SLOT].
        #[kernel]
        pub fn sample_top_p(top_values: &[f32], top_ids: &[u32], temperature: f32, top_p: f32, seed: u64, mut token_and_position: DisjointSlice<u32>) {
            let lane = warp::lane_id();
            let active = (lane as usize) < TOP_K;
            let scaled = if active { top_values[lane as usize] / temperature } else { f32::NEG_INFINITY };
            let max_value = warp_max(scaled);
            let weight = if active { (scaled - max_value).exp() } else { 0.0 };
            let probability = weight / warp_sum(weight);

            // inclusive prefix sum across lanes (Hillis-Steele with shuffle_up)
            let mut running = probability;
            let mut distance = 1u32;
            while distance < WARP_SIZE as u32 {
                let from_below = warp::shuffle_up_f32(running, distance);
                if lane >= distance {
                    running += from_below;
                }
                distance *= 2;
            }

            let first_reaching_top_p = warp::ballot(active && running >= top_p).trailing_zeros();
            let last_kept = first_reaching_top_p.min(TOP_K as u32 - 1);
            let kept_probability = warp::shuffle_f32(running, last_kept);
            // SAFETY: read of the position slot; this kernel writes only the token slot, after this read.
            let position = unsafe { *token_and_position.get_unchecked_mut(POSITION_SLOT) };
            let target = uniform_from_counter(seed, position as u64) * kept_probability;
            let chosen_lane = warp::ballot(active && lane <= last_kept && running >= target).trailing_zeros().min(last_kept);
            if lane == 0 {
                // SAFETY: single writer.
                unsafe { *token_and_position.get_unchecked_mut(TOKEN_SLOT) = top_ids[chosen_lane as usize] };
            }
        }

        /// Last kernel of every token: the next token goes one position further.
        #[kernel]
        pub fn advance_position(mut token_and_position: DisjointSlice<u32>) {
            if thread::index_1d().get() == 0 {
                // SAFETY: launched with one thread.
                unsafe { *token_and_position.get_unchecked_mut(POSITION_SLOT) += 1 };
            }
        }
    }

    pub mod fused {
        use cuda_device::convert::f32_to_bf16_rne;
        use cuda_device::vector::{self, U16x8};
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};
        use crate::gpu::kernels::device::{MAX_WARPS, WARP_SIZE, lane_dot_from_shared, norm_into_shared, rope_pair, silu, stage_input_in_shared, warp_sum};
        use super::attention::HEAD_DIM;
        use super::sample::POSITION_SLOT;

        /// RMSNorm + qkv projection + bias + RoPE + BF16 KV write.
        /// One warp per RoPE pair: rows j and j + 32 of one head, so the rotation happens in lane 0's registers.
        /// q goes to `qkv` (attention reads it there); k and v go straight to the cache.
        #[kernel]
        pub fn norm_qkv_rope_kv(arena: &[u16], qkv_offset: usize, residual: &[f32], attn_norm: &[f32], eps: f32, qkv_bias: &[f32],
                                rope_table: &[f32], token_and_position: &[u32], position_offset: u32, num_q_heads: u32, num_kv_heads: u32,
                                mut qkv: DisjointSlice<f32>, mut k_cache: DisjointSlice<u16>, mut v_cache: DisjointSlice<u16>) {
            static mut PARTIALS: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            let hidden_size = attn_norm.len();
            // SAFETY: launched with hidden * 4 shared bytes; all threads reach this.
            let shared_input = unsafe { norm_into_shared(residual, attn_norm, eps, SharedArray::as_raw_mut_ptr(&raw mut PARTIALS)) };

            let half = HEAD_DIM / 2;
            let qkv_rows = qkv.len();
            let pair_index = thread::index_1d().get() / WARP_SIZE;
            if pair_index >= qkv_rows / 2 {
                return;
            }
            let head = pair_index / half;
            let pair_in_head = pair_index % half;
            let first_row = head * HEAD_DIM + pair_in_head;
            let second_row = first_row + half;
            let vectors_per_row = hidden_size / 8;
            let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[qkv_offset..qkv_offset + qkv_rows * hidden_size]) else { return };
            let first_vectors = &weight_vectors[first_row * vectors_per_row..(first_row + 1) * vectors_per_row];
            let second_vectors = &weight_vectors[second_row * vectors_per_row..(second_row + 1) * vectors_per_row];
            // SAFETY: shared_input holds hidden / 4 quads.
            let first_sum = warp_sum(unsafe { lane_dot_from_shared(first_vectors, shared_input) }) + qkv_bias[first_row];
            let second_sum = warp_sum(unsafe { lane_dot_from_shared(second_vectors, shared_input) }) + qkv_bias[second_row];
            if warp::lane_id() != 0 {
                return;
            }

            let (num_q_heads, num_kv_heads) = (num_q_heads as usize, num_kv_heads as usize);
            let rotated_heads = num_q_heads + num_kv_heads;
            let pos = token_and_position[POSITION_SLOT] as usize;
            let (first_value, second_value) = if head < rotated_heads {
                let table_index = ((pos + position_offset as usize) * half + pair_in_head) * 2;
                rope_pair(first_sum, second_sum, rope_table[table_index], rope_table[table_index + 1])
            } else {
                (first_sum, second_sum) // v: no RoPE
            };
            // SAFETY: rows first_row and second_row belong to this warp; cache slots are derived from them, so also unique.
            unsafe {
                if head < num_q_heads {
                    *qkv.get_unchecked_mut(first_row) = first_value;
                    *qkv.get_unchecked_mut(second_row) = second_value;
                } else {
                    let is_k = head < rotated_heads;
                    let kv_head = if is_k { head - num_q_heads } else { head - rotated_heads };
                    let cache_index = pos * num_kv_heads * HEAD_DIM + kv_head * HEAD_DIM + pair_in_head;
                    let cache_base = if is_k { k_cache.as_mut_ptr() } else { v_cache.as_mut_ptr() };
                    *cache_base.add(cache_index) = f32_to_bf16_rne(first_value);
                    *cache_base.add(cache_index + half) = f32_to_bf16_rne(second_value);
                }
            }
        }

        /// RMSNorm + gate/up projection + silu * up. Rows interleaved: row 2j = gate j, 2j + 1 = up j.
        /// One warp per j writes only activated[j]; gate and up never reach memory.
        #[kernel]
        pub fn norm_gate_up_silu(arena: &[u16], gate_up_offset: usize, residual: &[f32], mlp_norm: &[f32], eps: f32, mut activated: DisjointSlice<f32>) {
            static mut PARTIALS: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            let hidden_size = mlp_norm.len();
            // SAFETY: launched with hidden * 4 shared bytes; all threads reach this.
            let shared_input = unsafe { norm_into_shared(residual, mlp_norm, eps, SharedArray::as_raw_mut_ptr(&raw mut PARTIALS)) };
            let intermediate_size = activated.len();
            let element = thread::index_1d().get() / WARP_SIZE;
            if element >= intermediate_size {
                return;
            }
            let vectors_per_row = hidden_size / 8;
            let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[gate_up_offset..gate_up_offset + 2 * intermediate_size * hidden_size]) else { return };
            let gate_row = 2 * element;
            let gate_vectors = &weight_vectors[gate_row * vectors_per_row..(gate_row + 1) * vectors_per_row];
            let up_vectors = &weight_vectors[(gate_row + 1) * vectors_per_row..(gate_row + 2) * vectors_per_row];
            // SAFETY: shared_input holds hidden / 4 quads.
            let gate = warp_sum(unsafe { lane_dot_from_shared(gate_vectors, shared_input) });
            let up = warp_sum(unsafe { lane_dot_from_shared(up_vectors, shared_input) });
            if warp::lane_id() == 0 {
                // SAFETY: one warp per element.
                unsafe { *activated.get_unchecked_mut(element) = silu(gate) * up };
            }
        }

        /// RMSNorm + projection, no epilogue: output[row] = W[row] · norm(residual). Qwen3's qkv in single-stream
        /// decode: QK-norm needs a whole head before RoPE, so q, k, v land in `output` and `qk_norm_rows` and
        /// `rope_kv_batch` (one row) follow.
        #[kernel]
        pub fn norm_linear(arena: &[u16], weight_offset: usize, residual: &[f32], norm_weight: &[f32], eps: f32, mut output: DisjointSlice<f32>) {
            static mut PARTIALS: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            let hidden_size = norm_weight.len();
            // SAFETY: launched with hidden * 4 shared bytes; all threads reach this.
            let shared_input = unsafe { norm_into_shared(residual, norm_weight, eps, SharedArray::as_raw_mut_ptr(&raw mut PARTIALS)) };
            let rows = output.len();
            let row = thread::index_1d().get() / WARP_SIZE;
            if row >= rows {
                return;
            }
            let vectors_per_row = hidden_size / 8;
            let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[weight_offset..weight_offset + rows * hidden_size]) else { return };
            let row_vectors = &weight_vectors[row * vectors_per_row..(row + 1) * vectors_per_row];
            // SAFETY: shared_input holds hidden / 4 quads.
            let row_sum = warp_sum(unsafe { lane_dot_from_shared(row_vectors, shared_input) });
            if warp::lane_id() == 0 {
                // SAFETY: one warp per row.
                unsafe { *output.get_unchecked_mut(row) = row_sum };
            }
        }

        /// residual[row] += W[row] · input. Used for o_proj (input = attn) and down (input = activated).
        #[kernel]
        pub fn linear_residual(arena: &[u16], weight_offset: usize, cols: u32, input: &[f32], mut residual: DisjointSlice<f32>) {
            let cols = cols as usize;
            // SAFETY: launched with cols * 4 shared bytes; all threads reach this.
            let shared_input = unsafe { stage_input_in_shared(input, cols) };
            let rows = residual.len();
            let row = thread::index_1d().get() / WARP_SIZE;
            if row >= rows {
                return;
            }
            let vectors_per_row = cols / 8;
            let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[weight_offset..weight_offset + rows * cols]) else { return };
            let row_vectors = &weight_vectors[row * vectors_per_row..(row + 1) * vectors_per_row];
            // SAFETY: shared_input holds cols / 4 quads.
            let row_sum = warp_sum(unsafe { lane_dot_from_shared(row_vectors, shared_input) });
            if warp::lane_id() == 0 {
                // SAFETY: one warp owns residual[row]; it reads then writes, no other thread touches it.
                unsafe { *residual.get_unchecked_mut(row) += row_sum };
            }
        }

        /// Final RMSNorm + logits. Grid-stride over rows: a fixed grid (a few blocks per SM)
        /// pays the norm prologue once per block instead of once per 8 rows of 151936.
        #[kernel]
        pub fn norm_logits(arena: &[u16], embed_offset: usize, residual: &[f32], final_norm: &[f32], eps: f32, mut logits: DisjointSlice<f32>) {
            static mut PARTIALS: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            let hidden_size = final_norm.len();
            // SAFETY: launched with hidden * 4 shared bytes; all threads reach this.
            let shared_input = unsafe { norm_into_shared(residual, final_norm, eps, SharedArray::as_raw_mut_ptr(&raw mut PARTIALS)) };
            let vocab_size = logits.len();
            let vectors_per_row = hidden_size / 8;
            let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[embed_offset..embed_offset + vocab_size * hidden_size]) else { return };
            let total_warps = thread::gridDim_x() as usize * thread::blockDim_x() as usize / WARP_SIZE;
            let mut row = thread::index_1d().get() / WARP_SIZE;
            while row < vocab_size {
                let row_vectors = &weight_vectors[row * vectors_per_row..(row + 1) * vectors_per_row];
                // SAFETY: shared_input holds hidden / 4 quads.
                let row_sum = warp_sum(unsafe { lane_dot_from_shared(row_vectors, shared_input) });
                if warp::lane_id() == 0 {
                    // SAFETY: one warp per row.
                    unsafe { *logits.get_unchecked_mut(row) = row_sum };
                }
                row += total_warps;
            }
        }
    }

    pub mod gemm {
        use cuda_device::async_copy::{cp_async_cg_16, cp_async_cg_zfill_16, cp_async_commit_group, cp_async_wait_group};
        use cuda_device::wmma::{ldmatrix_x4, mma_m16n8k16_f32_bf16};
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};
        use crate::gpu::kernels::device::WARP_SIZE;

        pub const TILE_M: usize = 128;
        pub const TILE_N: usize = 128;
        pub const TILE_K: usize = 32;
        pub const GEMM_THREADS: usize = 128;
        const WARP_TILE_M: usize = 64;
        const WARP_TILE_N: usize = 64;
        const MMA_TILES_M: usize = WARP_TILE_M / 16;   // 4 m16 tiles per warp
        const MMA_TILES_N: usize = WARP_TILE_N / 8;    // 8 n8 tiles per warp
        const CHUNKS_PER_ROW: usize = TILE_K / 8;      // 16 B chunks (8 BF16) per tile row
        const WORDS_PER_ROW: usize = TILE_K / 2;       // u32 words per tile row
        const STAGE_WORDS: usize = TILE_M * WORDS_PER_ROW;

        /// u32 offset of 16 B chunk `chunk` of tile row `row`. Rows are 64 B, so 8 consecutive
        /// rows (one ldmatrix 8x8) land on 2 of the 8 bank groups: 4-way conflict. XOR the chunk with
        /// (row / 2) % 4 and the 8 rows hit 8 different bank groups. Writes and reads use the same map.
        #[inline(always)]
        fn swizzled_word(row: usize, chunk: usize) -> usize {
            row * WORDS_PER_ROW + (chunk ^ ((row >> 1) & 3)) * 4
        }

        /// output[M, N] (+)= input[M, K] · W[N, K]ᵀ + bias. Tensor cores (mma.m16n8k16 BF16, f32 accumulate),
        /// ldmatrix from swizzled shared tiles, cp.async double buffer. Block tile 128x128x32, 4 warps in 2x2,
        /// warp tile 64x64. Grid = (N / 128, ceil(M / 128)). N must be a multiple of 128 and K of 32.
        /// Empty `bias` = no bias. `accumulate` != 0 adds into output (residual epilogue).
        #[kernel]
        pub fn gemm_mma(input_bits: &[u16], arena: &[u16], weight_offset: usize, token_rows: u32, out_features: u32, in_features: u32,
                        bias: &[f32], accumulate: u32, mut output: DisjointSlice<f32>) {
            static mut INPUT_TILES: SharedArray<u32, { 2 * STAGE_WORDS }, 128> = SharedArray::UNINIT;
            static mut WEIGHT_TILES: SharedArray<u32, { 2 * STAGE_WORDS }, 128> = SharedArray::UNINIT;
            let (token_rows, out_features, in_features) = (token_rows as usize, out_features as usize, in_features as usize);
            let block_col = thread::blockIdx_x() as usize * TILE_N;
            let block_row = thread::blockIdx_y() as usize * TILE_M;
            let weights = &arena[weight_offset..weight_offset + out_features * in_features];
            let input_tiles = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INPUT_TILES) };
            let weight_tiles = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WEIGHT_TILES) };
            let thread_in_block = thread::threadIdx_x() as usize;
            let lane = warp::lane_id() as usize;
            let warp_index = thread_in_block / WARP_SIZE;
            let warp_row = (warp_index / 2) * WARP_TILE_M;
            let warp_col = (warp_index % 2) * WARP_TILE_N;
            let mut tile_sums = [[[0.0f32; 4]; MMA_TILES_N]; MMA_TILES_M];
            let k_tiles = in_features / TILE_K;

            // Step s loads K tile s into stage s % 2, then computes tile s - 1 from the other stage.
            // SAFETY (all cp.async / ldmatrix / mma below): every thread runs every call (the branches are
            // uniform over the block), shared addresses are 16 B aligned chunks inside a stage, and a stage
            // is read only after cp_async_wait_group + sync_threads, and refilled only after the next barrier.
            // Fixed-trip loops are `#[unroll] while`: register arrays indexed by a loop counter stay in
            // registers only when every index is a constant (cuda-oxide does not unroll `for` ranges).
            for step in 0..=k_tiles {
                if step < k_tiles {
                    let stage_offset = (step % 2) * STAGE_WORDS;
                    let tile_start = step * TILE_K;
                    let mut load = 0;
                    #[unroll]
                    while load < TILE_M * CHUNKS_PER_ROW / GEMM_THREADS {
                        let chunk_index = thread_in_block + load * GEMM_THREADS;
                        let (row, chunk) = (chunk_index / CHUNKS_PER_ROW, chunk_index % CHUNKS_PER_ROW);
                        let shared_word = stage_offset + swizzled_word(row, chunk);
                        let input_row = block_row + row;
                        // input rows past token_rows copy 0 source bytes: zero-filled, address kept in bounds
                        let row_valid = input_row < token_rows;
                        let source_row = if row_valid { input_row } else { 0 };
                        unsafe {
                            let input_source = input_bits.as_ptr().add(source_row * in_features + tile_start + chunk * 8);
                            cp_async_cg_zfill_16(input_tiles.add(shared_word), input_source.cast(), if row_valid { 16 } else { 0 });
                            let weight_source = weights.as_ptr().add((block_col + row) * in_features + tile_start + chunk * 8);
                            cp_async_cg_16(weight_tiles.add(shared_word), weight_source.cast());
                        }
                        load += 1;
                    }
                }
                unsafe { cp_async_commit_group() }; // empty group on the last step: keeps "all but the newest" true
                if step == 0 {
                    continue;
                }
                unsafe { cp_async_wait_group(1) }; // everything but the newest group has landed: tile step - 1 is ready
                thread::sync_threads();

                let input_stage = unsafe { input_tiles.add(((step - 1) % 2) * STAGE_WORDS) };
                let weight_stage = unsafe { weight_tiles.add(((step - 1) % 2) * STAGE_WORDS) };
                let mut k_step = 0;
                #[unroll]
                while k_step < TILE_K / 16 {
                    let mut input_fragments = [[0u32; 4]; MMA_TILES_M];
                    let mut tile_m = 0;
                    #[unroll]
                    while tile_m < MMA_TILES_M {
                        let row = warp_row + tile_m * 16 + lane % 16;
                        let chunk = k_step * 2 + lane / 16;
                        input_fragments[tile_m] = unsafe { ldmatrix_x4(input_stage.add(swizzled_word(row, chunk)) as *const u32) };
                        tile_m += 1;
                    }
                    let mut weight_fragments = [[0u32; 2]; MMA_TILES_N];
                    let mut tile_pair = 0;
                    #[unroll]
                    while tile_pair < MMA_TILES_N / 2 {
                        let row = warp_col + tile_pair * 16 + lane % 8 + (lane / 16) * 8;
                        let chunk = k_step * 2 + (lane / 8) % 2;
                        let registers = unsafe { ldmatrix_x4(weight_stage.add(swizzled_word(row, chunk)) as *const u32) };
                        weight_fragments[2 * tile_pair] = [registers[0], registers[1]];
                        weight_fragments[2 * tile_pair + 1] = [registers[2], registers[3]];
                        tile_pair += 1;
                    }
                    let mut tile_m = 0;
                    #[unroll]
                    while tile_m < MMA_TILES_M {
                        let mut tile_n = 0;
                        #[unroll]
                        while tile_n < MMA_TILES_N {
                            tile_sums[tile_m][tile_n] = unsafe { mma_m16n8k16_f32_bf16(tile_sums[tile_m][tile_n], input_fragments[tile_m], weight_fragments[tile_n]) };
                            tile_n += 1;
                        }
                        tile_m += 1;
                    }
                    k_step += 1;
                }
                thread::sync_threads(); // the next step's cp.async refills this stage
            }

            let (group, thread_in_group) = (lane / 4, lane % 4);
            let accumulate = accumulate != 0;
            let mut tile_m = 0;
            #[unroll]
            while tile_m < MMA_TILES_M {
                let mut tile_n = 0;
                #[unroll]
                while tile_n < MMA_TILES_N {
                    let col = block_col + warp_col + tile_n * 8 + thread_in_group * 2;
                    let mut slot = 0;
                    #[unroll]
                    while slot < 4 {
                        let row = block_row + warp_row + tile_m * 16 + group + (slot / 2) * 8;
                        let slot_col = col + slot % 2;
                        if row < token_rows {
                            let value = tile_sums[tile_m][tile_n][slot] + bias.get(slot_col).copied().unwrap_or(0.0);
                            // SAFETY: the C layout gives each (row, col) to exactly one (lane, slot).
                            unsafe {
                                let output_value = output.get_unchecked_mut(row * out_features + slot_col);
                                if accumulate { *output_value += value } else { *output_value = value }
                            }
                        }
                        slot += 1;
                    }
                    tile_n += 1;
                }
                tile_m += 1;
            }
        }
    }

    /// Row-wise kernels around the prefill GEMMs. Every GEMM input is BF16, the residual stays f32.
    pub mod prefill {
        use cuda_device::convert::{bf16_to_f32, f32_to_bf16_rne};
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};
        use crate::gpu::kernels::device::{MAX_WARPS, WARP_SIZE, block_sum, rope_pair, silu, warp_sum};
        use super::attention::HEAD_DIM;

        const DIMS_PER_LANE: usize = HEAD_DIM / WARP_SIZE;

        /// QK-norm (Qwen3), in place on f32 qkv rows [rows, (q_heads + 2 * kv_heads) * HEAD_DIM], before RoPE.
        /// One warp per (row, head) over the q and k heads: RMSNorm over the head's HEAD_DIM values, times the
        /// q or k gain. v is left alone. Every path (prefill, batch, single-stream) has its rows in this layout.
        #[kernel]
        pub fn qk_norm_rows(q_norm: &[f32], k_norm: &[f32], eps: f32, num_q_heads: u32, num_kv_heads: u32, mut qkv: DisjointSlice<f32>) {
            let (num_q_heads, num_kv_heads) = (num_q_heads as usize, num_kv_heads as usize);
            let normed_heads = num_q_heads + num_kv_heads;
            let qkv_rows = (num_q_heads + 2 * num_kv_heads) * HEAD_DIM;
            let warp_in_grid = thread::index_1d().get() / WARP_SIZE;
            let (row, head) = (warp_in_grid / normed_heads, warp_in_grid % normed_heads);
            if row >= qkv.len() / qkv_rows {
                return; // whole warp exits together, before the shuffle
            }
            let gain = if head < num_q_heads { q_norm } else { k_norm };
            let lane_dim = warp::lane_id() as usize * DIMS_PER_LANE;
            let head_start = row * qkv_rows + head * HEAD_DIM;
            // SAFETY: (row, head) belongs to this warp, and each lane reads and writes only its own DIMS_PER_LANE values.
            unsafe {
                let mut values = [0.0f32; DIMS_PER_LANE];
                let mut sum_of_squares = 0.0f32;
                let mut slot = 0;
                #[unroll]
                while slot < DIMS_PER_LANE {
                    values[slot] = *qkv.get_unchecked_mut(head_start + lane_dim + slot);
                    sum_of_squares += values[slot] * values[slot];
                    slot += 1;
                }
                let rms = (eps + warp_sum(sum_of_squares) / HEAD_DIM as f32).sqrt();
                let mut slot = 0;
                #[unroll]
                while slot < DIMS_PER_LANE {
                    *qkv.get_unchecked_mut(head_start + lane_dim + slot) = values[slot] * gain[lane_dim + slot] / rms;
                    slot += 1;
                }
            }
        }

        /// residual[row] = embedding row token_ids[row * token_stride]. One thread per element.
        /// token_stride = 1 for a prompt, 2 for a batch's [token, position] pairs.
        #[kernel]
        pub fn embed_rows(arena: &[u16], embed_offset: usize, token_ids: &[u32], token_stride: u32, token_rows: u32, hidden_size: u32,
                          mut residual: DisjointSlice<f32>) {
            let element = thread::index_1d().get();
            let hidden_size = hidden_size as usize;
            if element >= token_rows as usize * hidden_size {
                return;
            }
            let (row, col) = (element / hidden_size, element % hidden_size);
            let token_id = token_ids[row * token_stride as usize] as usize;
            // SAFETY: one thread per element.
            unsafe { *residual.get_unchecked_mut(element) = bf16_to_f32(arena[embed_offset + token_id * hidden_size + col]) };
        }

        /// RMSNorm per row, output rounded to BF16 for the tensor-core GEMM. One block per row.
        #[kernel]
        pub fn rmsnorm_rows_bf16(input: &[f32], weight: &[f32], eps: f32, mut output_bits: DisjointSlice<u16>) {
            static mut PARTIALS: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            let hidden_size = weight.len();
            let row_start = thread::blockIdx_x() as usize * hidden_size;
            let thread_in_block = thread::threadIdx_x() as usize;
            let block_threads = thread::blockDim_x() as usize;
            let mut sum_of_squares = 0.0f32;
            let mut col = thread_in_block;
            while col < hidden_size {
                let value = input[row_start + col];
                sum_of_squares += value * value;
                col += block_threads;
            }
            // SAFETY: all threads call; PARTIALS has MAX_WARPS slots.
            let total = unsafe { block_sum(sum_of_squares, SharedArray::as_raw_mut_ptr(&raw mut PARTIALS)) };
            let rms = (eps + total / hidden_size as f32).sqrt();
            col = thread_in_block;
            while col < hidden_size {
                // SAFETY: column `col` of this row has one writer.
                unsafe { *output_bits.get_unchecked_mut(row_start + col) = f32_to_bf16_rne(input[row_start + col] * weight[col] / rms) };
                col += block_threads;
            }
        }

        /// After the qkv GEMM (bias added in its epilogue). One thread per (row, pair) over all qkv_rows / 2 pairs:
        /// RoPE on q and k pairs; q to the BF16 q buffer; k and v rounded into cache row start_pos + row.
        /// `cache_base` = element offset of this sequence's cache (0 single-stream).
        #[kernel]
        pub fn rope_kv_rows(qkv: &[f32], rope_table: &[f32], start_pos: u32, position_offset: u32, token_rows: u32,
                            num_q_heads: u32, num_kv_heads: u32, cache_base: usize,
                            mut q_bits: DisjointSlice<u16>, mut k_cache: DisjointSlice<u16>, mut v_cache: DisjointSlice<u16>) {
            let half = HEAD_DIM / 2;
            let (num_q_heads, num_kv_heads) = (num_q_heads as usize, num_kv_heads as usize);
            let rotated_heads = num_q_heads + num_kv_heads;
            let qkv_rows = (num_q_heads + 2 * num_kv_heads) * HEAD_DIM;
            let pairs_per_row = qkv_rows / 2;
            let index = thread::index_1d().get();
            if index >= token_rows as usize * pairs_per_row {
                return;
            }
            let (row, pair_index) = (index / pairs_per_row, index % pairs_per_row);
            let (head, pair_in_head) = (pair_index / half, pair_index % half);
            let first = row * qkv_rows + head * HEAD_DIM + pair_in_head;
            let pos = start_pos as usize + row;
            let (first_value, second_value) = if head < rotated_heads {
                let table_index = ((pos + position_offset as usize) * half + pair_in_head) * 2;
                rope_pair(qkv[first], qkv[first + half], rope_table[table_index], rope_table[table_index + 1])
            } else {
                (qkv[first], qkv[first + half]) // v: no RoPE
            };
            // SAFETY: (row, head, pair) is unique per thread; every target index is derived from it.
            unsafe {
                if head < num_q_heads {
                    let q_index = row * num_q_heads * HEAD_DIM + head * HEAD_DIM + pair_in_head;
                    *q_bits.get_unchecked_mut(q_index) = f32_to_bf16_rne(first_value);
                    *q_bits.get_unchecked_mut(q_index + half) = f32_to_bf16_rne(second_value);
                } else {
                    let is_k = head < rotated_heads;
                    let kv_head = if is_k { head - num_q_heads } else { head - rotated_heads };
                    let cache_index = cache_base + pos * num_kv_heads * HEAD_DIM + kv_head * HEAD_DIM + pair_in_head;
                    let cache_start = if is_k { k_cache.as_mut_ptr() } else { v_cache.as_mut_ptr() };
                    *cache_start.add(cache_index) = f32_to_bf16_rne(first_value);
                    *cache_start.add(cache_index + half) = f32_to_bf16_rne(second_value);
                }
            }
        }

        /// Slot rows after the qkv GEMM, all at one position: RoPE on k, then k and v rounded into board rows
        /// 0..token_rows. One thread per (row, pair) over the k and v heads; q is not used.
        #[kernel]
        pub fn rope_board_rows(qkv: &[f32], rope_table: &[f32], position: u32, token_rows: u32, num_q_heads: u32, num_kv_heads: u32,
                               mut board_keys: DisjointSlice<u16>, mut board_values: DisjointSlice<u16>) {
            let half = HEAD_DIM / 2;
            let (num_q_heads, num_kv_heads) = (num_q_heads as usize, num_kv_heads as usize);
            let qkv_rows = (num_q_heads + 2 * num_kv_heads) * HEAD_DIM;
            let pairs_per_row = num_kv_heads * HEAD_DIM; // k heads then v heads, half a head of pairs each
            let index = thread::index_1d().get();
            if index >= token_rows as usize * pairs_per_row {
                return;
            }
            let (row, pair_index) = (index / pairs_per_row, index % pairs_per_row);
            let (kv_head_slot, pair_in_head) = (pair_index / half, pair_index % half);
            let is_key = kv_head_slot < num_kv_heads;
            let kv_head = if is_key { kv_head_slot } else { kv_head_slot - num_kv_heads };
            let first = row * qkv_rows + (num_q_heads + kv_head_slot) * HEAD_DIM + pair_in_head;
            let (first_value, second_value) = if is_key {
                let table_index = (position as usize * half + pair_in_head) * 2;
                rope_pair(qkv[first], qkv[first + half], rope_table[table_index], rope_table[table_index + 1])
            } else {
                (qkv[first], qkv[first + half])
            };
            let board_index = (row * num_kv_heads + kv_head) * HEAD_DIM + pair_in_head;
            // SAFETY: (row, k or v head, pair) is unique per thread; the board holds at least token_rows rows.
            unsafe {
                let board_start = if is_key { board_keys.as_mut_ptr() } else { board_values.as_mut_ptr() };
                *board_start.add(board_index) = f32_to_bf16_rne(first_value);
                *board_start.add(board_index + half) = f32_to_bf16_rne(second_value);
            }
        }

        /// activated[e] = silu(gate_up[2e]) * gate_up[2e + 1], BF16 out. Interleaved gate/up rows
        /// make this a flat loop over [rows, intermediate].
        #[kernel]
        pub fn silu_mul_rows_bf16(gate_up: &[f32], element_count: u32, mut activated_bits: DisjointSlice<u16>) {
            let element = thread::index_1d().get();
            if element >= element_count as usize {
                return;
            }
            // SAFETY: one thread per element.
            unsafe { *activated_bits.get_unchecked_mut(element) = f32_to_bf16_rne(silu(gate_up[2 * element]) * gate_up[2 * element + 1]) };
        }

        /// destination[destination_row] = source[source_row], rows of `row_width`. One thread per column.
        #[kernel]
        pub fn copy_row(source: &[f32], source_row: u32, destination_row: u32, row_width: u32, mut destination: DisjointSlice<f32>) {
            let col = thread::index_1d().get();
            let row_width = row_width as usize;
            if col < row_width {
                // SAFETY: one thread per column of one row.
                unsafe { *destination.get_unchecked_mut(destination_row as usize * row_width + col) = source[source_row as usize * row_width + col] };
            }
        }
    }

    /// Batched decode around the cuBLASLt GEMMs. Every buffer is [BATCH, ...]; row r reads its own
    /// [token, position] pair at token_and_position[2r..2r + 2] and its cache region at r * max_ctx * kv_width.
    pub mod batch {
        use cuda_device::convert::f32_to_bf16_rne;
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread};
        use crate::gpu::kernels::device::{MAX_WARPS, block_argmax, rope_pair};
        use super::attention::{ATTENTION_CHUNK, GROUP_SIZE, HEAD_DIM};
        use super::sample::{POSITION_SLOT, TOKEN_SLOT};

        pub const BATCH: usize = 32;

        /// After the qkv GEMM. One thread per (row, pair): bias, RoPE at the row's own position, q rotated in
        /// place (attention_partial reads f32 q from qkv), k and v rounded into the row's cache.
        #[kernel]
        pub fn rope_kv_batch(qkv_bias: &[f32], rope_table: &[f32], token_and_position: &[u32], position_offset: u32,
                             num_q_heads: u32, num_kv_heads: u32, max_ctx: u32,
                             mut qkv: DisjointSlice<f32>, mut k_cache: DisjointSlice<u16>, mut v_cache: DisjointSlice<u16>) {
            let half = HEAD_DIM / 2;
            let (num_q_heads, num_kv_heads) = (num_q_heads as usize, num_kv_heads as usize);
            let rotated_heads = num_q_heads + num_kv_heads;
            let qkv_rows = qkv_bias.len();
            let pairs_per_row = qkv_rows / 2;
            let index = thread::index_1d().get();
            if index >= qkv.len() / 2 {
                return;
            }
            let (batch_row, pair_index) = (index / pairs_per_row, index % pairs_per_row);
            let (head, pair_in_head) = (pair_index / half, pair_index % half);
            let first_feature = head * HEAD_DIM + pair_in_head;
            let first = batch_row * qkv_rows + first_feature;
            let pos = token_and_position[batch_row * 2 + POSITION_SLOT] as usize;
            // SAFETY: (row, head, pair) is unique per thread; it reads and writes only its own two q slots,
            // and its cache slots are derived from it.
            unsafe {
                let first_sum = *qkv.get_unchecked_mut(first) + qkv_bias[first_feature];
                let second_sum = *qkv.get_unchecked_mut(first + half) + qkv_bias[first_feature + half];
                let (first_value, second_value) = if head < rotated_heads {
                    let table_index = ((pos + position_offset as usize) * half + pair_in_head) * 2;
                    rope_pair(first_sum, second_sum, rope_table[table_index], rope_table[table_index + 1])
                } else {
                    (first_sum, second_sum) // v: no RoPE
                };
                if head < num_q_heads {
                    *qkv.get_unchecked_mut(first) = first_value;
                    *qkv.get_unchecked_mut(first + half) = second_value;
                } else {
                    let is_k = head < rotated_heads;
                    let kv_head = if is_k { head - num_q_heads } else { head - rotated_heads };
                    let kv_width = num_kv_heads * HEAD_DIM;
                    let cache_index = (batch_row * max_ctx as usize + pos) * kv_width + kv_head * HEAD_DIM + pair_in_head;
                    let cache_start = if is_k { k_cache.as_mut_ptr() } else { v_cache.as_mut_ptr() };
                    *cache_start.add(cache_index) = f32_to_bf16_rne(first_value);
                    *cache_start.add(cache_index + half) = f32_to_bf16_rne(second_value);
                }
            }
        }

        /// `attention_combine` per row, BF16 out for the o_proj GEMM. Grid = (num_q_heads, BATCH), HEAD_DIM threads.
        #[kernel]
        pub fn attention_combine_batch(partial_max: &[f32], partial_sum: &[f32], partial_output: &[f32], token_and_position: &[u32],
                                       max_chunks: u32, mut attn_bits: DisjointSlice<u16>) {
            let q_head = thread::blockIdx_x() as usize;
            let num_q_heads = thread::gridDim_x() as usize;
            let batch_row = thread::blockIdx_y() as usize;
            let dim = thread::threadIdx_x() as usize;
            let (kv_head, head_in_group) = (q_head / GROUP_SIZE, q_head % GROUP_SIZE);
            let num_kv_heads = num_q_heads / GROUP_SIZE;
            let chunk_base = (batch_row * num_kv_heads + kv_head) * max_chunks as usize;
            let chunk_count = (token_and_position[batch_row * 2 + POSITION_SLOT] as usize + 1).div_ceil(ATTENTION_CHUNK);

            let mut global_max = f32::MIN;
            for chunk in 0..chunk_count {
                global_max = global_max.max(partial_max[(chunk_base + chunk) * GROUP_SIZE + head_in_group]);
            }
            let mut total_sum = 0.0f32;
            let mut output = 0.0f32;
            for chunk in 0..chunk_count {
                let state_index = (chunk_base + chunk) * GROUP_SIZE + head_in_group;
                let correction = (partial_max[state_index] - global_max).exp();
                total_sum += partial_sum[state_index] * correction;
                output += partial_output[state_index * HEAD_DIM + dim] * correction;
            }
            // SAFETY: one writer per (batch_row, q_head, dim).
            unsafe { *attn_bits.get_unchecked_mut((batch_row * num_q_heads + q_head) * HEAD_DIM + dim) = f32_to_bf16_rne(output / total_sum) };
        }

        /// Greedy per row: grid = BATCH blocks of 1024 threads. Writes the row's token slot. Done rows skip.
        #[kernel]
        pub fn argmax_batch(logits: &[f32], vocab_size: u32, done: &[u32], mut token_and_position: DisjointSlice<u32>) {
            static mut PARTIAL_VALUES: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            static mut PARTIAL_INDICES: SharedArray<u32, MAX_WARPS> = SharedArray::UNINIT;
            let batch_row = thread::blockIdx_x() as usize;
            if done[batch_row] != 0 {
                return; // whole block exits together, before any barrier
            }
            let vocab_size = vocab_size as usize;
            let row_start = batch_row * vocab_size;
            let thread_in_block = thread::threadIdx_x() as usize;
            let block_threads = thread::blockDim_x() as usize;
            let mut best_value = f32::NEG_INFINITY;
            let mut best_index = u32::MAX;
            let mut token_id = thread_in_block;
            while token_id < vocab_size {
                // indices rise inside one thread, so strict `>` keeps the lowest index on ties
                if logits[row_start + token_id] > best_value {
                    best_value = logits[row_start + token_id];
                    best_index = token_id as u32;
                }
                token_id += block_threads;
            }
            // SAFETY: all threads of the block call; both arrays have MAX_WARPS slots.
            let (_, winner) = unsafe {
                block_argmax(best_value, best_index,
                    SharedArray::as_raw_mut_ptr(&raw mut PARTIAL_VALUES),
                    SharedArray::as_raw_mut_ptr(&raw mut PARTIAL_INDICES))
            };
            if thread_in_block == 0 {
                // SAFETY: one writer per row.
                unsafe { *token_and_position.get_unchecked_mut(batch_row * 2 + TOKEN_SLOT) = winner };
            }
        }

        /// Last kernel of a step. One thread per row: record the token just processed at its position, mark the
        /// row done on an end token or at its position limit, else advance. Done rows keep recomputing their
        /// last position, which writes only their own cache row.
        #[kernel]
        pub fn advance_batch(end_token_first: u32, end_token_second: u32, max_ctx: u32, position_limit: &[u32],
                             mut token_and_position: DisjointSlice<u32>, mut done: DisjointSlice<u32>, mut token_history: DisjointSlice<u32>) {
            let batch_row = thread::index_1d().get();
            if batch_row >= done.len() {
                return;
            }
            // SAFETY: thread batch_row owns its two control slots, its done flag and its history row.
            unsafe {
                if *done.get_unchecked_mut(batch_row) != 0 {
                    return;
                }
                let token = *token_and_position.get_unchecked_mut(batch_row * 2 + TOKEN_SLOT);
                let pos = *token_and_position.get_unchecked_mut(batch_row * 2 + POSITION_SLOT);
                *token_history.get_unchecked_mut(batch_row * max_ctx as usize + pos as usize) = token;
                if token == end_token_first || token == end_token_second || pos + 1 >= position_limit[batch_row] {
                    *done.get_unchecked_mut(batch_row) = 1;
                } else {
                    *token_and_position.get_unchecked_mut(batch_row * 2 + POSITION_SLOT) = pos + 1;
                }
            }
        }
    }
}