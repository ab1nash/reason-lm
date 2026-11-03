#![allow(dead_code)]
use std::sync::Arc;
use cuda_core::{CudaContext, CudaStream};
use reason_lm::gpu::Kernels;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

pub fn assert_close(label: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for index in 0..got.len() {
        let tolerance = atol + rtol * want[index].abs();
        let difference = (got[index] - want[index]).abs();
        assert!(difference <= tolerance, "{label}[{index}]: got {}, want {}, tolerance {tolerance}", got[index], want[index]);
    }
}

/// Values in [-1, 1). Same seed, same values.
pub fn random_vec(element_count: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..element_count).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
}

pub fn gpu_setup() -> Result<(Arc<CudaContext>, Arc<CudaStream>, Kernels), Box<dyn std::error::Error>> {
    let cuda_context = CudaContext::new(0)?;
    let stream = cuda_context.new_stream()?; // the legacy default stream cannot be captured into a graph
    let kernels = Kernels::load(&cuda_context)?;
    Ok((cuda_context, stream, kernels))
}
