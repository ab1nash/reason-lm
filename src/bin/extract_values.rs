// The data pipe on one record (engine/extract.rs): every module input's candidates with their log-probabilities and
// the value chosen, to see why an input was or was not read.
// Usage: extract_values <model_dir> --module FILE --record FILE
use std::path::PathBuf;
use tokenizers::Tokenizer;

use reason_lm::engine::extract::Extractor;
use reason_lm::engine::modules::{Module, VariableRole};
use reason_lm::gpu::Kernels;
use reason_lm::gpu::weights::GpuModel;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

fn flag_value(flag: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let flag_index = args.iter().position(|arg| arg == flag)?;
    args.get(flag_index + 1).cloned()
}

fn main() -> Result<(), BoxError> {
    let usage = "usage: extract_values <model_dir> --module FILE --record FILE";
    let model_dir: PathBuf = std::env::args().nth(1).expect(usage).into();
    let module: Module = serde_json::from_str(&std::fs::read_to_string(flag_value("--module").expect(usage))?)?;
    let record = std::fs::read_to_string(flag_value("--record").expect(usage))?;

    let cuda_context = cuda_core::CudaContext::new(0)?;
    let stream = cuda_context.new_stream()?;
    let kernels = Kernels::load(&cuda_context)?;
    let model = GpuModel::upload(&model_dir, &stream)?;
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let mut extractor = Extractor::new(&model, &kernels, &stream, tokenizer)?;
    for variable in module.variables.iter().filter(|variable| variable.role == VariableRole::Input) {
        let (chosen, scored) = extractor.extract(&record, variable)?;
        let scored_text: Vec<String> = scored.iter().map(|(candidate, log_probability)| format!("{candidate} {log_probability:.2}")).collect();
        println!("{}: {} <- [{}]", variable.name, chosen.as_deref().unwrap_or("unknown"), scored_text.join(", "));
    }
    Ok(())
}
