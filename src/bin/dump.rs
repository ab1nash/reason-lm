// Sanity-bench helper: runs a prompt through a backend and prints one JSON record.
// Used by sanity/ (pytest). Usage: dump <model_dir> --backend cpu --prompt <text> --greedy-steps 20
use std::path::PathBuf;
use tokenizers::Tokenizer;

use reason_lm::model::State;
use reason_lm::sampler::Sampler;
use reason_lm::weights::Model;

const MAX_CTX: usize = 2048;

fn flag_value(flag: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let flag_index = args.iter().position(|arg| arg == flag)?;
    args.get(flag_index + 1).cloned()
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: dump <model_dir> --backend cpu --prompt <text> --greedy-steps N").into();
    let backend = flag_value("--backend").unwrap_or("cpu".to_string());
    let prompt = flag_value("--prompt").expect("--prompt required");
    let greedy_steps: usize = flag_value("--greedy-steps").unwrap_or("20".to_string()).parse()?;

    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let token_ids: Vec<u32> = tokenizer.encode(prompt, false)?.get_ids().to_vec();
    let position_offset: usize = flag_value("--position-offset").unwrap_or("0".to_string()).parse()?;

    let (prompt_logits, layer_outputs, greedy_ids) = match backend.as_str() {
        "cpu" => run_cpu(&model_dir, &token_ids, greedy_steps, position_offset)?,
        #[cfg(feature = "gpu")]
        "gpu" => run_gpu(&model_dir, &token_ids, greedy_steps, position_offset)?,
        _ => return Err(format!("backend '{backend}' not available in this build").into()),
    };

    let record = serde_json::json!({
        "token_ids": token_ids,
        "logits": prompt_logits,
        "layer_outputs": layer_outputs,
        "greedy_ids": greedy_ids,
    });
    println!("{record}");
    Ok(())
}

type DumpOutput = (Vec<f32>, Vec<Vec<f32>>, Vec<u32>);

fn run_cpu(model_dir: &std::path::Path, token_ids: &[u32], greedy_steps: usize, position_offset: usize)
    -> Result<DumpOutput, Box<dyn std::error::Error + Send + Sync>> {
    let model = Model::load(model_dir)?;

    let hidden_size = model.cfg.hidden_size;
    let mut state = State::new(&model, MAX_CTX);
    state.layer_outputs = Some(vec![vec![0.0; hidden_size]; model.cfg.num_hidden_layers]);

    state.position_offset = position_offset;

    for &token_id in token_ids {
        model.forward(&mut state, token_id)?;
    }
    let prompt_logits = state.logits.clone();
    let layer_outputs = state.layer_outputs.take().unwrap();

    // greedy decode, no stop at EOS so the length matches the reference
    let mut sampler = Sampler::new(0);
    sampler.temperature = 0.0;
    let mut greedy_ids: Vec<u32> = Vec::new();
    for _ in 0..greedy_steps {
        let next = sampler.sample(&mut state.logits);
        greedy_ids.push(next);
        model.forward(&mut state, next)?;
    }
    Ok((prompt_logits, layer_outputs, greedy_ids))
}

/// Prompt through `forward` with the layer probe, then greedy steps through the CUDA graph,
/// so one record checks both the stream path and the graph path.
#[cfg(feature = "gpu")]
fn run_gpu(model_dir: &std::path::Path, token_ids: &[u32], greedy_steps: usize, position_offset: usize)
    -> Result<DumpOutput, Box<dyn std::error::Error + Send + Sync>> {
    use reason_lm::gpu::{Kernels, graph::TokenGraph, model::{GpuState, SampleSettings, enqueue_sample}, weights::GpuModel};
    let cuda_context = cuda_core::CudaContext::new(0)?;
    // a created stream: the legacy default stream cannot be captured into a graph
    let stream = cuda_context.new_stream()?;
    let kernels = Kernels::load(&cuda_context)?;
    let model = GpuModel::upload(model_dir, &stream)?;
    let mut state = GpuState::new(&model, MAX_CTX, &stream)?;
    state.layer_outputs = Some(vec![vec![0.0; model.cfg.hidden_size]; model.cfg.num_hidden_layers]);
    state.position_offset = position_offset;

    for &token_id in token_ids {
        model.forward(&kernels, &stream, &mut state, token_id)?;
    }
    let prompt_logits = state.logits.to_host_vec(&stream)?;
    let layer_outputs = state.layer_outputs.take().unwrap();

    let settings = SampleSettings { temperature: 0.0, top_p: 1.0, seed: 0 };
    let mut graph = TokenGraph::capture(&stream, &mut state, |state| {
        enqueue_sample(&kernels, &stream, state, &settings)?;
        model.enqueue_token(&kernels, &stream, state)
    })?;
    let greedy_ids = (0..greedy_steps).map(|_| graph.replay(&stream)).collect::<Result<Vec<u32>, _>>()?;
    Ok((prompt_logits, layer_outputs, greedy_ids))
}
