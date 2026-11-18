use crate::engine::probes::read_f32_vec;
use crate::engine::solver::Truth;
use crate::error::Result;
use safetensors::SafeTensors;
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
pub struct WriteConfig {
    // residual after these layers, i.e. the input of layer + 1
    pub write_layers: Vec<usize>,
    /// last prompt tokens written: from two tokens after the question's "?" to "Answer:"
    pub tail_length: usize,
    /// tail offsets actually written (all of them, or the last only)
    pub write_offsets: Vec<usize>,
}

/// Directions, targets and gates from `items/engine_write.py`, f32 on the host.
pub struct WriteTables {
    pub config: WriteConfig,
    pub truth_directions: Vec<f32>, // [write layers, tail, hidden], unit rows
    pub known_directions: Vec<f32>,
    pub truth_targets: Vec<f32>,    // [write layers, tail, 3]: projection target per verdict
    pub known_targets: Vec<f32>,
    pub truth_gates: Vec<f32>,      // [write layers]
    pub known_gates: Vec<f32>,
}

/// Row of the targets for a verdict (`engine_write.VERDICT_INDEX`). Both is never written.
pub fn verdict_index(truth: Truth) -> Option<u32> {
    match truth {
        Truth::True => Some(0),
        Truth::False => Some(1),
        Truth::Unknown => Some(2),
        Truth::Both => None,
    }
}

impl WriteTables {
    /// Reads `write-<positions>.safetensors` and `.json` from `dir`, positions "tail" or "last".
    pub fn load(dir: &Path, positions: &str, hidden_size: usize) -> Result<Self> {
        let config: WriteConfig = serde_json::from_slice(&std::fs::read(dir.join(format!("write-{positions}.json")))?)?;
        let table_bytes = std::fs::read(dir.join(format!("write-{positions}.safetensors")))?;
        let tables = SafeTensors::deserialize(&table_bytes)?;
        let (layer_count, tail_length) = (config.write_layers.len(), config.tail_length);
        let direction_shape = [layer_count, tail_length, hidden_size];
        let target_shape = [layer_count, tail_length, 3];
        Ok(WriteTables {
            truth_directions: read_f32_vec(&tables, "truth_directions", &direction_shape)?,
            known_directions: read_f32_vec(&tables, "known_directions", &direction_shape)?,
            truth_targets: read_f32_vec(&tables, "truth_targets", &target_shape)?,
            known_targets: read_f32_vec(&tables, "known_targets", &target_shape)?,
            truth_gates: read_f32_vec(&tables, "truth_gates", &[layer_count])?,
            known_gates: read_f32_vec(&tables, "known_gates", &[layer_count])?,
            config,
        })
    }
}

#[cfg(feature = "gpu")]
pub use device::{GpuWriteTables, WriteBack};

#[cfg(feature = "gpu")]
mod device {
    use std::rc::Rc;
    use cuda_core::{CudaStream, DeviceBuffer};
    use super::WriteTables;
    use crate::error::Result;
    use crate::gpu::{Kernels, launch_blocks};

    fn silu(value: f32) -> f32 {
        value / (1.0 + (-value).exp())
    }

    /// The write tables on the device. Gates stay on the host: each launch takes its layer's silu(gate).
    pub struct GpuWriteTables {
        pub write_layers: Vec<usize>,
        pub tail_length: usize,
        pub truth_scales: Vec<f32>,
        pub known_scales: Vec<f32>,
        pub truth_directions: DeviceBuffer<f32>,
        pub known_directions: DeviceBuffer<f32>,
        pub truth_targets: DeviceBuffer<f32>,
        pub known_targets: DeviceBuffer<f32>,
        pub written_offsets: DeviceBuffer<f32>, // [tail]: 1 where written, else 0
    }

    impl GpuWriteTables {
        pub fn upload(tables: &WriteTables, stream: &CudaStream) -> Result<Self> {
            let mut written_offsets = vec![0.0f32; tables.config.tail_length];
            for &offset in &tables.config.write_offsets {
                written_offsets[offset] = 1.0;
            }
            Ok(GpuWriteTables {
                write_layers: tables.config.write_layers.clone(),
                tail_length: tables.config.tail_length,
                truth_scales: tables.truth_gates.iter().map(|&gate| silu(gate)).collect(),
                known_scales: tables.known_gates.iter().map(|&gate| silu(gate)).collect(),
                truth_directions: DeviceBuffer::from_host(stream, &tables.truth_directions)?,
                known_directions: DeviceBuffer::from_host(stream, &tables.known_directions)?,
                truth_targets: DeviceBuffer::from_host(stream, &tables.truth_targets)?,
                known_targets: DeviceBuffer::from_host(stream, &tables.known_targets)?,
                written_offsets: DeviceBuffer::from_host(stream, &written_offsets)?,
            })
        }
    }

    /// One verdict written into the prompt's tail: positions tail_start..tail_start + tail_length.
    pub struct WriteBack {
        pub tables: Rc<GpuWriteTables>,
        pub verdict: u32, // write_back::verdict_index
        pub tail_start: usize,
    }

    impl WriteBack {
        /// Corrects the tail rows of a prefill chunk (positions start_pos..start_pos + token_rows) after
        /// `layer_index`, if it is a write layer.
        pub fn enqueue(&self, kernels: &Kernels, stream: &CudaStream, layer_index: usize, start_pos: usize, token_rows: usize,
                       residual: &mut DeviceBuffer<f32>) -> Result<()> {
            let Some(write_index) = self.tables.write_layers.iter().position(|&write_layer| write_layer == layer_index) else { return Ok(()) };
            let tables = &self.tables;
            // SAFETY: one block per chunk row, rows outside the tail exit; residual holds token_rows rows of hidden.
            unsafe {
                kernels.prefill.write_tail_rows(stream, launch_blocks(token_rows, 256, 0), &tables.truth_directions, &tables.known_directions,
                    &tables.truth_targets, &tables.known_targets, &tables.written_offsets, tables.truth_scales[write_index],
                    tables.known_scales[write_index], write_index as u32, self.verdict, start_pos as u32, self.tail_start as u32, residual)?;
            }
            Ok(())
        }
    }
}
