// The engine on the GPU over a pool of items, one JSON line per item (design/LLD.md §5): the read program's verdict,
// the slots written, and the answer logits of the plain, query slot and board arms. Scored by sanity/test_engine_run.py.
// Usage: engine_run <model_dir> --items FILE [--engine-dir ../items/engine-rust] [--offset N] [--limit N]
use std::path::PathBuf;

use reason_lm::engine::items::read_items;
use reason_lm::engine::run::Engine;
use reason_lm::gpu::Kernels;
use reason_lm::gpu::weights::GpuModel;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

fn flag_value(flag: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let flag_index = args.iter().position(|arg| arg == flag)?;
    args.get(flag_index + 1).cloned()
}

fn main() -> Result<(), BoxError> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: engine_run <model_dir> --items FILE [--offset N] [--limit N]").into();
    let engine_dir: PathBuf = flag_value("--engine-dir").unwrap_or("../items/engine-rust".to_string()).into();
    let items_path: PathBuf = flag_value("--items").expect("--items required").into();
    let offset: usize = flag_value("--offset").unwrap_or("0".to_string()).parse()?;
    let limit: usize = flag_value("--limit").unwrap_or(usize::MAX.to_string()).parse()?;

    let cuda_context = cuda_core::CudaContext::new(0)?;
    let stream = cuda_context.new_stream()?;
    let kernels = Kernels::load(&cuda_context)?;
    let model = GpuModel::upload(&model_dir, &stream)?;
    let mut engine = Engine::new(&model, &kernels, &stream, &model_dir, &engine_dir)?;
    for item in read_items(&items_path)?.iter().skip(offset).take(limit) {
        println!("{}", serde_json::to_string(&engine.run_item(item)?)?);
    }
    Ok(())
}
