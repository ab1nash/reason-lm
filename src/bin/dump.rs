// Sanity-bench helper: runs a prompt through a backend and prints one JSON record.
// Used by sanity/ (pytest). Usage: dump <model_dir> --backend cpu --prompt <text> --greedy-steps 20
use std::path::PathBuf;
use tokenizers::Tokenizer;

use loader::model::State;
use loader::sampler::Sampler;
use loader::weights::Model;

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

    if backend != "cpu" {
        return Err(format!("backend '{backend}' not implemented").into());
    }

    let model = Model::load(&model_dir)?;
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let token_ids: Vec<u32> = tokenizer.encode(prompt, false)?.get_ids().to_vec();

    let hidden_size = model.cfg.hidden_size;
    let mut state = State::new(&model, MAX_CTX);
    state.layer_outputs = Some(vec![vec![0.0; hidden_size]; model.cfg.num_hidden_layers]);

    state.position_offset = flag_value("--position-offset").unwrap_or("0".to_string()).parse()?;

    let mut pos = 0;
    for &token_id in &token_ids {
        model.forward(&mut state, token_id, pos)?;
        pos += 1;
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
        model.forward(&mut state, next, pos)?;
        pos += 1;
    }

    let record = serde_json::json!({
        "token_ids": token_ids,
        "logits": prompt_logits,
        "layer_outputs": layer_outputs,
        "greedy_ids": greedy_ids,
    });
    println!("{record}");
    Ok(())
}
