use std::path::PathBuf;
use cuda_core::{CudaContext, DeviceBuffer};
use reason_lm::config::Config;
use reason_lm::gpu::bench::time_kernel;
use reason_lm::gpu::kernels::cublas::{Cublas, CublasGemm};

type BoxError = Box<dyn std::error::Error + Send + Sync>;

fn main() -> Result<(), BoxError> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: gemm_baseline <model_dir>").into();
    let cfg = Config::load(&model_dir.join("config.json"))?;
    let hidden_size = cfg.hidden_size;
    let kv_width = cfg.num_key_value_heads * cfg.head_dim();
    let intermediate_size = cfg.intermediate_size;
    let shapes = [
        ("qkv", hidden_size + 2 * kv_width, hidden_size),
        ("o", hidden_size, hidden_size),
        ("gate_up", 2 * intermediate_size, hidden_size),
        ("down", hidden_size, intermediate_size),
        ("logits", cfg.vocab_size, hidden_size),
    ];

    let cuda_context = CudaContext::new(0)?;
    let stream = cuda_context.default_stream();
    let cublas = Cublas::new(&stream)?;
    const BF16_ONE: u16 = 0x3f80;

    println!("{:<10} {:>5} {:>10} {:>9} {:>8}", "shape", "M", "µs", "GB/s", "TFLOPS");
    for (shape_name, out_features, in_features) in shapes {
        let weight = DeviceBuffer::from_host(&stream, &vec![BF16_ONE; out_features * in_features])?;
        for token_rows in [1usize, 32, 512] {
            let input = DeviceBuffer::from_host(&stream, &vec![BF16_ONE; token_rows * in_features])?;
            let output = DeviceBuffer::<f32>::zeroed(&stream, token_rows * out_features)?;
            let gemm = CublasGemm::new(&cublas, token_rows, out_features, in_features)?;
            let timing = time_kernel(&stream, 20, || {
                // SAFETY: buffers sized from the same shape as `gemm`, all live for the whole loop.
                unsafe { gemm.run(&cublas, &stream, weight.cu_deviceptr(), input.cu_deviceptr(), output.cu_deviceptr(), 0.0) }
            })?;
            let bytes = out_features * in_features * 2 + token_rows * in_features * 2 + token_rows * out_features * 4;
            let flops = 2.0 * (token_rows * out_features * in_features) as f32;
            println!("{shape_name:<10} {token_rows:>5} {:>10.2} {:>9.1} {:>8.2}", timing.micros_per_call,
                     bytes as f32 / (timing.micros_per_call * 1e3), flops / (timing.micros_per_call * 1e6));
        }
    }
    Ok(())
}
