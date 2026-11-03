#![cfg(feature = "gpu")]
mod common;

use common::*; // later steps add helpers to common
use cuda_core::{DeviceBuffer, LaunchConfig1D};

#[test]
fn residual_add_matches_cpu() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let hidden_size = 896;
    let target = random_vec(hidden_size, 1);
    let addend = random_vec(hidden_size, 2);
    let mut target_device = DeviceBuffer::from_host(&stream, &target)?;
    let addend_device = DeviceBuffer::from_host(&stream, &addend)?;

    let launch = kernels.elementwise.prepare_residual_add(LaunchConfig1D::new((hidden_size as u32).div_ceil(256), 256, 0))?;
    kernels.elementwise.residual_add(&stream, &launch, &mut target_device, &addend_device)?;

    let got = target_device.to_host_vec(&stream)?;
    let want: Vec<f32> = (0..hidden_size).map(|index| target[index] + addend[index]).collect();
    assert_close("residual_add", &got, &want, 0.0, 0.0);
    Ok(())
}
