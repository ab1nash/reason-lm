//! GPU backend. Top level: what the model and the board touch, `weights` (upload), `model` (prefill, decode,
//! batch), `graph` (captured replays), `board` (slot K/V beside the cache). `kernels/` holds the math below it.
pub mod kernels;
pub mod bench;
pub mod weights;
pub mod model;
pub mod graph;
pub mod board;

use std::sync::Arc;
use cuda_core::CudaContext;
use cuda_core::simt::LaunchConfig;
use crate::error::Result;
use kernels::ops;

pub use kernels::device::WARP_SIZE;

pub struct Kernels {
    pub elementwise: ops::elementwise::LoadedModule,
    pub bench: ops::bench::LoadedModule,
    pub reduce: ops::reduce::LoadedModule,
    pub attention: ops::attention::LoadedModule,
    pub sample: ops::sample::LoadedModule,
    pub fused: ops::fused::LoadedModule,
    pub gemm: ops::gemm::LoadedModule,
    pub prefill: ops::prefill::LoadedModule,
    pub batch: ops::batch::LoadedModule,
}

impl Kernels {
    pub fn load(cuda_context: &Arc<CudaContext>) -> Result<Self> {
        // this is the only cuda module being called. 
        // adding other #[cuda-modules] can/will cause a mismatch and undef behavior.
        let module = unsafe {ops::load(cuda_context)?};
        Ok(Kernels {
            elementwise: ops::elementwise::LoadedModule::from_parent(&module)?,
            bench: ops::bench::LoadedModule::from_parent(&module)?,
            reduce: ops::reduce::LoadedModule::from_parent(&module)?,
            attention: ops::attention::LoadedModule::from_parent(&module)?,
            sample: ops::sample::LoadedModule::from_parent(&module)?,
            fused: ops::fused::LoadedModule::from_parent(&module)?,
            gemm: ops::gemm::LoadedModule::from_parent(&module)?,
            prefill: ops::prefill::LoadedModule::from_parent(&module)?,
            batch: ops::batch::LoadedModule::from_parent(&module)?,
        })
    }
}

pub fn launch_per_element(element_count: usize, block_threads: u32) -> LaunchConfig {
    LaunchConfig { 
        grid_dim: ((element_count as u32).div_ceil(block_threads), 1, 1),
        block_dim: (block_threads, 1, 1),
        shared_mem_bytes: 0 
    }
}

pub fn launch_blocks(block_count: usize, block_threads: u32, shared_mem_bytes: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (block_count as u32, 1, 1),
        block_dim: (block_threads, 1, 1),
        shared_mem_bytes,
    }
}
