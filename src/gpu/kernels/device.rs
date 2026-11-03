//! Device helpers called from kernels. Plain fns, inlined into each kernel that calls them.
use cuda_device::{DynamicSharedArray, device, thread, warp};
use cuda_device::convert::bf16_to_f32;
use cuda_device::vector::{F32x4, U16x8};

pub const WARP_SIZE: usize = 32;
/// 1024 threads per block max = 32 warps. Shared partial arrays use this size.
pub const MAX_WARPS: usize = 32;
/// Weight loads each lane issues before the first FMA in `lane_dot_from_shared`.
const UNROLL: usize = 4;

/// Butterfly: after 5 steps every lane holds the sum of all 32 lanes.
#[device]
pub fn warp_sum(mut value: f32) -> f32 {
    let mut lane_mask = 16;
    while lane_mask > 0 {
        value += warp::shuffle_xor_f32(value, lane_mask);
        lane_mask /= 2;
    }
    value
}

#[device]
pub fn warp_max(mut value: f32) -> f32 {
    let mut lane_mask = 16;
    while lane_mask > 0 {
        value = value.max(warp::shuffle_xor_f32(value, lane_mask));
        lane_mask /= 2;
    }
    value
}

/// Sum over the whole block; every thread gets the total.
/// Every warp reduces the partials itself, so the total needs no second broadcast barrier.
///
/// # Safety
/// `partials` points to MAX_WARPS shared f32 slots. Every thread of the block calls this.
#[device]
pub unsafe fn block_sum(value: f32, partials: *mut f32) -> f32 {
    let warp_total = warp_sum(value);
    let lane = warp::lane_id() as usize;
    let warp_index = thread::threadIdx_x() as usize / WARP_SIZE;
    let warp_count = thread::blockDim_x() as usize / WARP_SIZE;
    if lane == 0 {
        unsafe { *partials.add(warp_index) = warp_total };
    }
    thread::sync_threads();
    let partial = if lane < warp_count { unsafe { *partials.add(lane) } } else { 0.0 };
    let block_total = warp_sum(partial);
    thread::sync_threads(); // nobody overwrites `partials` until every warp has read them
    block_total
}

/// Larger value wins; on a tie the lower index wins (same as CPU strict `>` scan).
#[inline(always)]
fn better(value: f32, index: u32, other_value: f32, other_index: u32) -> bool {
    other_value > value || (other_value == value && other_index < index)
}

#[device]
pub fn warp_argmax(mut value: f32, mut index: u32) -> (f32, u32) {
    let mut lane_mask = 16;
    while lane_mask > 0 {
        let other_value = warp::shuffle_xor_f32(value, lane_mask);
        let other_index = warp::shuffle_xor(index, lane_mask);
        if better(value, index, other_value, other_index) {
            value = other_value;
            index = other_index;
        }
        lane_mask /= 2;
    }
    (value, index)
}

/// # Safety
/// `partial_values` and `partial_indices` point to MAX_WARPS shared slots each. Every thread calls this.
#[device]
pub unsafe fn block_argmax(value: f32, index: u32, partial_values: *mut f32, partial_indices: *mut u32) -> (f32, u32) {
    let (warp_value, warp_index_of_best) = warp_argmax(value, index);
    let lane = warp::lane_id() as usize;
    let warp_index = thread::threadIdx_x() as usize / WARP_SIZE;
    let warp_count = thread::blockDim_x() as usize / WARP_SIZE;
    if lane == 0 {
        unsafe {
            *partial_values.add(warp_index) = warp_value;
            *partial_indices.add(warp_index) = warp_index_of_best;
        }
    }
    thread::sync_threads();
    let (candidate_value, candidate_index) = if lane < warp_count {
        unsafe { (*partial_values.add(lane), *partial_indices.add(lane)) }
    } else {
        (f32::NEG_INFINITY, u32::MAX)
    };
    let best = warp_argmax(candidate_value, candidate_index);
    thread::sync_threads();
    best
}

/// Dot product of 8 BF16 weights (one 16 B load) with 8 f32 inputs (two 16 B loads).
#[inline(always)]
pub fn dot_bf16x8(weights: U16x8, input_low: F32x4, input_high: F32x4) -> f32 {
    let weight_bits = weights.0;
    let (low, high) = (input_low.0, input_high.0);
    let mut sum = 0.0f32;
    for element in 0..4 {
        sum += bf16_to_f32(weight_bits[element]) * low[element];
    }
    for element in 0..4 {
        sum += bf16_to_f32(weight_bits[4 + element]) * high[element];
    }
    sum
}

/// Copies input[..cols] into dynamic shared memory, barriers, returns it as F32x4 quads.
///
/// # Safety
/// Launch with `shared_mem_bytes >= cols * 4`. Every thread of the block calls this.
#[device]
pub unsafe fn stage_input_in_shared(input: &[f32], cols: usize) -> *const F32x4 {
    let shared_input: *mut f32 = DynamicSharedArray::<f32, 16>::get();
    let mut col = thread::threadIdx_x() as usize;
    while col < cols {
        unsafe { *shared_input.add(col) = input[col] };
        col += thread::blockDim_x() as usize;
    }
    thread::sync_threads();
    shared_input as *const F32x4
}

/// RMSNorm prologue. Every block recomputes rms(residual) (3.5 KB, from L2) and stores
/// residual * weight / rms in dynamic shared memory. Returns it as quads for dot_bf16x8.
///
/// # Safety
/// `shared_mem_bytes >= hidden * 4`, `partials` has MAX_WARPS shared slots, every thread calls this.
#[device]
pub unsafe fn norm_into_shared(residual: &[f32], norm_weight: &[f32], eps: f32, partials: *mut f32) -> *const F32x4 {
    let hidden_size = norm_weight.len();
    let shared_input: *mut f32 = DynamicSharedArray::<f32, 16>::get();
    let thread_in_block = thread::threadIdx_x() as usize;
    let block_threads = thread::blockDim_x() as usize;
    let mut sum_of_squares = 0.0f32;
    let mut col = thread_in_block;
    while col < hidden_size {
        let value = residual[col];
        unsafe { *shared_input.add(col) = value };
        sum_of_squares += value * value;
        col += block_threads;
    }
    let rms = (eps + unsafe { block_sum(sum_of_squares, partials) } / hidden_size as f32).sqrt();
    col = thread_in_block;
    while col < hidden_size {
        // same thread wrote this slot above: no barrier needed before rewriting it
        unsafe { *shared_input.add(col) = *shared_input.add(col) * norm_weight[col] / rms };
        col += block_threads;
    }
    thread::sync_threads();
    shared_input as *const F32x4
}

/// This lane's share of one row's dot product with the shared input, UNROLL loads in flight.
/// Finish with `warp_sum`.
///
/// # Safety
/// `shared_input` holds `row_vectors.len() * 2` quads.
#[device]
pub unsafe fn lane_dot_from_shared(row_vectors: &[U16x8], shared_input: *const F32x4) -> f32 {
    let lane = warp::lane_id() as usize;
    let vectors_per_row = row_vectors.len();
    let mut partial_sum = 0.0f32;
    let mut vector_index = lane;
    while vector_index < vectors_per_row {
        let mut weights = [U16x8::splat(0); UNROLL];
        for step in 0..UNROLL {
            let step_index = vector_index + step * WARP_SIZE;
            if step_index < vectors_per_row {
                weights[step] = row_vectors[step_index];
            }
        }
        for step in 0..UNROLL {
            let step_index = vector_index + step * WARP_SIZE;
            if step_index < vectors_per_row {
                let (input_low, input_high) = unsafe { (*shared_input.add(2 * step_index), *shared_input.add(2 * step_index + 1)) };
                partial_sum += dot_bf16x8(weights[step], input_low, input_high);
            }
        }
        vector_index += UNROLL * WARP_SIZE;
    }
    partial_sum
}

#[inline(always)]
pub fn rope_pair(x: f32, y: f32, cosine: f32, sine: f32) -> (f32, f32) {
    (x * cosine - y * sine, y * cosine + x * sine)
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
