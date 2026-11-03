use std::path::PathBuf;
use std::time::Instant;
use cuda_core::{CudaContext, DeviceBuffer};
use cuda_core::simt::LaunchConfig;
use reason_lm::config::Config;
use reason_lm::gpu::bench::{Timing, gigabytes_per_second, kv_bytes_per_position, print_row, time_kernel, weight_bytes_per_token};
use reason_lm::benchmark::append_score;
use reason_lm::gpu::graph::{BatchGraph, TokenGraph};
use reason_lm::gpu::kernels::ops::batch::BATCH;
use reason_lm::gpu::kernels::ops::gemm::{GEMM_THREADS, TILE_M, TILE_N};
use reason_lm::gpu::model::{BatchEndTokens, GpuBatchState, GpuState, PrefillScratch, SampleSettings, enqueue_sample};
use reason_lm::gpu::weights::GpuModel;
use reason_lm::gpu::{Kernels, launch_blocks, launch_per_element};

type BoxError = Box<dyn std::error::Error + Send + Sync>;

const DRAM_GIGABYTES_PER_SECOND: f32 = 448.0;
const COPY_ELEMENTS: usize = 64 << 20; // 256 MB of f32, far beyond the 4 MB L2
const BF16_ONE: u16 = 0x3f80;
const GEMM_ROWS: usize = 512;
const BENCH_MAX_CTX: usize = 2048;
const DECODE_TOKENS: usize = 512;

fn main() -> Result<(), BoxError> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: gpu_bench <model_dir>").into();
    let cfg = Config::load(&model_dir.join("config.json"))?;

    let weight_bytes = weight_bytes_per_token(&cfg);
    let kv_bytes_at_2048 = 2048 * kv_bytes_per_position(&cfg);
    let ceiling_ms = weight_bytes as f32 / (DRAM_GIGABYTES_PER_SECOND * 1e6);
    println!("weights per token: {:.1} MB, KV at 2048: {:.1} MB", weight_bytes as f32 / 1e6, kv_bytes_at_2048 as f32 / 1e6);
    println!("ceiling: {ceiling_ms:.2} ms/token = {:.0} tok/s", 1000.0 / ceiling_ms);

    let cuda_context = CudaContext::new(0)?;
    // a created stream: the legacy default stream cannot be captured into a graph
    let stream = cuda_context.new_stream()?;
    let kernels = Kernels::load(&cuda_context)?;

    let empty_timing = time_kernel(&stream, 1000, || {
        // SAFETY: no arguments, no memory access.
        unsafe { kernels.bench.empty(stream.as_ref(), launch_blocks(1, 32, 0))? };
        Ok::<(), BoxError>(())
    })?;
    println!("launch cost: {:.2} µs", empty_timing.micros_per_call);

    let source = DeviceBuffer::<f32>::zeroed(&stream, COPY_ELEMENTS)?;
    let mut destination = DeviceBuffer::<f32>::zeroed(&stream, COPY_ELEMENTS)?;
    let copy_timing: Timing = time_kernel(&stream, 20, || {
        // SAFETY: one thread per element, both buffers COPY_ELEMENTS long.
        unsafe { kernels.bench.copy_f32(stream.as_ref(), launch_per_element(COPY_ELEMENTS, 256), &source, &mut destination)? };
        Ok::<(), BoxError>(())
    })?;
    let copy_bytes = 2 * COPY_ELEMENTS * 4;
    let copy_gigabytes_per_second = gigabytes_per_second(copy_bytes, &copy_timing);
    print_row("copy_f32 256 MB", &copy_timing, copy_bytes, copy_gigabytes_per_second);
    drop((source, destination));

    // --- tensor-core GEMM at M = 512, same shapes as gemm_baseline (compare TFLOPS with its M = 512 rows) ---
    let hidden_size = cfg.hidden_size;
    let kv_width = cfg.num_key_value_heads * cfg.head_dim();
    let gemm_shapes = [
        ("qkv", hidden_size + 2 * kv_width, hidden_size),
        ("o", hidden_size, hidden_size),
        ("gate_up", 2 * cfg.intermediate_size, hidden_size),
        ("down", hidden_size, cfg.intermediate_size),
        ("logits", cfg.vocab_size, hidden_size),
    ];
    let gemm_input = DeviceBuffer::from_host(&stream, &vec![BF16_ONE; GEMM_ROWS * cfg.intermediate_size])?;
    let no_bias = DeviceBuffer::<f32>::zeroed(&stream, 0)?;
    for (shape_name, out_features, in_features) in gemm_shapes {
        let weight = DeviceBuffer::from_host(&stream, &vec![BF16_ONE; out_features * in_features])?;
        let mut output = DeviceBuffer::<f32>::zeroed(&stream, GEMM_ROWS * out_features)?;
        let launch_config = LaunchConfig {
            grid_dim: ((out_features / TILE_N) as u32, GEMM_ROWS.div_ceil(TILE_M) as u32, 1),
            block_dim: (GEMM_THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let timing = time_kernel(&stream, 10, || {
            // SAFETY: grid covers N / 128 x M / 128 tiles; input holds M x K BF16, output M x N f32, weight N x K.
            unsafe {
                kernels.gemm.gemm_mma(stream.as_ref(), launch_config, &gemm_input, &weight, 0, GEMM_ROWS as u32, out_features as u32,
                                      in_features as u32, &no_bias, 0, &mut output)?
            };
            Ok::<(), BoxError>(())
        })?;
        let tflops = 2.0 * (GEMM_ROWS * out_features * in_features) as f32 / (timing.micros_per_call * 1e6);
        println!("{:<32} {:>10.2} µs {:>8.2} TFLOPS", format!("gemm_mma {shape_name} M={GEMM_ROWS}"), timing.micros_per_call, tflops);
    }
    drop(gemm_input);

    // --- end to end: needs the real model. Wall clock: includes host work, as a user sees it ---
    let model = GpuModel::upload(&model_dir, &stream)?;
    let mut scratch = PrefillScratch::new(&model, BENCH_MAX_CTX, &stream)?;
    let prompt_ids: Vec<u32> = (0..BENCH_MAX_CTX).map(|index| 1000 + (index % 5000) as u32).collect(); // ids only matter for shape

    for prompt_rows in [128usize, 512, BENCH_MAX_CTX - 1] {
        let mut state = GpuState::new(&model, BENCH_MAX_CTX, &stream)?;
        model.prefill(&kernels, &stream, &mut state, &mut scratch, &prompt_ids[..prompt_rows])?; // warm-up
        state.position = 0;
        stream.synchronize()?;
        let started = Instant::now();
        model.prefill(&kernels, &stream, &mut state, &mut scratch, &prompt_ids[..prompt_rows])?;
        stream.synchronize()?;
        let seconds = started.elapsed().as_secs_f32();
        println!("prefill {prompt_rows:>5} rows: {:>8.2} ms, {:>8.0} tok/s", seconds * 1e3, prompt_rows as f32 / seconds);
    }

    {
        let mut state = GpuState::new(&model, BENCH_MAX_CTX, &stream)?;
        model.prefill(&kernels, &stream, &mut state, &mut scratch, &prompt_ids[..128])?;
        let settings = SampleSettings { temperature: 0.0, top_p: 1.0, seed: 0 };
        let mut graph = TokenGraph::capture(&stream, &mut state, |state| {
            enqueue_sample(&kernels, &stream, state, &settings)?;
            model.enqueue_token(&kernels, &stream, state)
        })?;
        graph.replay(&stream)?; // warm-up
        let started = Instant::now();
        for _ in 0..DECODE_TOKENS {
            graph.replay(&stream)?; // includes the 8-byte copy back, as in chat
        }
        let tokens_per_second = DECODE_TOKENS as f32 / started.elapsed().as_secs_f32();
        let ceiling = 1000.0 / ceiling_ms;
        println!("decode batch 1 (ctx 128..640): {tokens_per_second:>8.1} tok/s = {:.0}% of the {ceiling:.0} tok/s ceiling",
                 100.0 * tokens_per_second / ceiling);
    }

    // end tokens that never match: every row runs to its limit, so the timed step count is exact
    let never_stop = BatchEndTokens { first: u32::MAX, second: u32::MAX };
    {
        let mut batch = GpuBatchState::new(&model, BENCH_MAX_CTX, &stream)?;
        for batch_row in 0..BATCH {
            model.prefill_batch_row(&kernels, &stream, &mut batch, &mut scratch, batch_row, &prompt_ids[..128], DECODE_TOKENS + 1)?;
        }
        model.enqueue_batch_logits(&kernels, &stream, &mut batch)?;
        let mut graph = BatchGraph::capture(&stream, &mut batch, |batch| model.enqueue_batch_step(&kernels, &stream, batch, &never_stop))?;
        graph.step(&stream)?; // warm-up
        stream.synchronize()?;
        let started = Instant::now();
        for _ in 0..DECODE_TOKENS {
            graph.step(&stream)?;
        }
        stream.synchronize()?;
        let seconds = started.elapsed().as_secs_f32();
        let tokens_per_second = (BATCH * DECODE_TOKENS) as f32 / seconds;
        println!("decode batch {BATCH} (ctx 128..640): {:>8.2} ms/step, {tokens_per_second:>8.0} tok/s", seconds * 1e3 / DECODE_TOKENS as f32);
        append_score("bench-batch32", tokens_per_second)?;
    }

    // eval-shaped: 32 items of 128 prompt tokens, prefill + capture + 512 new tokens each, as one eval batch would run
    {
        let mut batch = GpuBatchState::new(&model, BENCH_MAX_CTX, &stream)?;
        stream.synchronize()?;
        let started = Instant::now();
        for batch_row in 0..BATCH {
            model.prefill_batch_row(&kernels, &stream, &mut batch, &mut scratch, batch_row, &prompt_ids[..128], DECODE_TOKENS)?;
        }
        model.enqueue_batch_logits(&kernels, &stream, &mut batch)?;
        stream.synchronize()?;
        let prefill_seconds = started.elapsed().as_secs_f32();
        let mut graph = BatchGraph::capture(&stream, &mut batch, |batch| model.enqueue_batch_step(&kernels, &stream, batch, &never_stop))?;
        let mut steps = 0;
        while !graph.all_done(&stream)? {
            graph.step(&stream)?;
            steps += 1;
        }
        let seconds = started.elapsed().as_secs_f32();
        println!("eval batch {BATCH} x (128 prompt + {DECODE_TOKENS} new): {:>8.2} s total, prefill {:.1} ms, {steps} steps, {:>8.0} new tok/s",
                 seconds, prefill_seconds * 1e3, (BATCH * DECODE_TOKENS) as f32 / seconds);
    }
    Ok(())
}
