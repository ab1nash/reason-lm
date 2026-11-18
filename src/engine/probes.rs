use crate::error::{Error, Result};
use crate::ops::linear;
use crate::weights::Matrix;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use std::path::Path;

/// Softmax regression from a word's read row to one of the 8 tags.
pub struct TagProbe {
    pub weights: Matrix, // 8 x hidden_size
    pub bias: Vec<f32>,
}

/// Projects a word's identity row to a key; two words name the same thing with
/// probability `sigmoid(bias - |key_a - key_b|^2)`.
pub struct IdentityProbe {
    pub projection: Matrix, // 64 x hidden_size
    pub bias: f32,
}

#[derive(Debug, Deserialize)]
pub struct ProbeConfig {
    // residual after this layer, i.e. HF hidden_states[layer + 1]
    pub read_layer: usize,
    pub identity_layer: usize,
    pub tags: Vec<String>,
    pub key_size: usize,
    pub same_referent_threshold: f32,
    pub tag_lookahead: usize,
}

pub struct Probes {
    pub config: ProbeConfig,
    pub tag: TagProbe,
    pub identity: IdentityProbe,
}

// probe tables are f32, unlike the model's BF16 weights
pub(crate) fn read_f32_vec(tables: &SafeTensors, tensor_name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let stored_tensor = tables.tensor(tensor_name)?;
    if stored_tensor.dtype() != Dtype::F32 {
        return Err(Error::Dtype(format!("{tensor_name}:{:?}", stored_tensor.dtype())));
    }
    if stored_tensor.shape() != expected_shape {
        return Err(Error::Shape(format!("{tensor_name}: got {:?}, want {expected_shape:?}", stored_tensor.shape())));
    }
    Ok(stored_tensor.data().chunks_exact(4).map(|f32_bytes|
    f32::from_le_bytes([f32_bytes[0], f32_bytes[1], f32_bytes[2], f32_bytes[3]])).collect())
}

impl Probes {
    /// Reads `probes.safetensors` and `probes.json` from `dir` (written by `items/engine_probes.py`).
    pub fn load(dir: &Path, hidden_size: usize) -> Result<Self> {
        let config: ProbeConfig = serde_json::from_slice(&std::fs::read(dir.join("probes.json"))?)?;
        if config.tag_lookahead != 0 {
            return Err(Error::Shape("tag lookahead is not supported".into()));
        }
        let table_bytes = std::fs::read(dir.join("probes.safetensors"))?;
        let tables = SafeTensors::deserialize(&table_bytes)?;
        let tag_count = config.tags.len();
        let tag = TagProbe {
            weights: Matrix { rows: tag_count, cols: hidden_size, data: read_f32_vec(&tables, "tag_weights", &[tag_count, hidden_size])? },
            bias: read_f32_vec(&tables, "tag_bias", &[tag_count])?,
        };
        let identity = IdentityProbe {
            projection: Matrix { rows: config.key_size, cols: hidden_size, data: read_f32_vec(&tables, "identity_projection", &[config.key_size, hidden_size])? },
            bias: read_f32_vec(&tables, "identity_bias", &[1])?[0],
        };
        Ok(Probes { config, tag, identity })
    }
}

impl TagProbe {
    /// Probability of every tag for one normalized read row.
    pub fn tag_probabilities(&self, read_row: &[f32]) -> Vec<f32> {
        let mut logits = vec![0.0; self.weights.rows];
        linear(&mut logits, &self.weights, Some(self.bias.as_slice()), read_row);
        let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exponentials: Vec<f32> = logits.iter().map(|logit| (logit - max_logit).exp()).collect();
        let total: f32 = exponentials.iter().sum();
        exponentials.iter().map(|exponential| exponential / total).collect()
    }
}

impl IdentityProbe {
    pub fn key(&self, identity_row: &[f32]) -> Vec<f32> {
        let mut key = vec![0.0; self.projection.rows];
        linear(&mut key, &self.projection, None, identity_row);
        key
    }

    pub fn same_referent_probability(&self, first_key: &[f32], second_key: &[f32]) -> f32 {
        let mut squared_distance = 0.0;
        for key_index in 0..first_key.len() {
            let difference = first_key[key_index] - second_key[key_index];
            squared_distance += difference * difference;
        }
        1.0 / (1.0 + (squared_distance - self.bias).exp())
    }
}
