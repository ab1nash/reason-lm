use cuda_core::{CudaStream, DriverError, sys};
use crate::config::Config;

pub struct Timing {
    pub micros_per_call: f32,
}

const WARMUP_CALLS: usize = 3;
const MEASURED_RUNS: usize = 7;

/// Median over MEASURED_RUNS of (time for `iterations` calls) / iterations.
/// Events are recorded on the stream, so the GPU clock measures, not the CPU.
/// Generic error: bins pass closures returning their own error type.
pub fn time_kernel<E: From<DriverError>>(stream: &CudaStream, iterations: usize, mut enqueue: impl FnMut() -> Result<(), E>) -> Result<Timing, E> {
    for _ in 0..WARMUP_CALLS {
        enqueue()?;
    }
    let timing_flags = Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT);
    let mut run_micros = Vec::with_capacity(MEASURED_RUNS);
    for _ in 0..MEASURED_RUNS {
        let start = stream.record_event(timing_flags)?;
        for _ in 0..iterations {
            enqueue()?;
        }
        let end = stream.record_event(timing_flags)?;
        end.synchronize()?;
        run_micros.push(start.elapsed_ms(&end)? * 1000.0 / iterations as f32);
    }
    run_micros.sort_by(|left, right| left.total_cmp(right));
    Ok(Timing { micros_per_call: run_micros[MEASURED_RUNS / 2] })
}

pub fn gigabytes_per_second(bytes: usize, timing: &Timing) -> f32 {
    bytes as f32 / (timing.micros_per_call * 1e3)
}

/// Lives in `benchmark.rs` so the CPU-only build has it too.
pub use crate::benchmark::weight_bytes_per_token;

/// BF16 K and V bytes read per cached position, all layers.
pub fn kv_bytes_per_position(cfg: &Config) -> usize {
    cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim() * 2
}

pub fn print_row(label: &str, timing: &Timing, bytes: usize, copy_gigabytes_per_second: f32) {
    let achieved = gigabytes_per_second(bytes, timing);
    println!("{label:<32} {:>10.2} µs {:>8.1} GB/s {:>6.1}%", timing.micros_per_call, achieved, 100.0 * achieved / copy_gigabytes_per_second);
}
