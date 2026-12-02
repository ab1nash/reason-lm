// Slot mining (ROADMAP Q21) on the GPU: per sample of items/slot_mining.py, the answer's loss change when one
// (layer, head) block, then one (layer, head, row type) block, stops seeing the conclusion stated in the thought.
// Appends one JSON line per sample to --out and skips samples already there, so a stopped run resumes.
// Usage: slot_mine ablate <model_dir> --samples FILE --out FILE [--fine-threshold 0.05] [--limit N]
use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use reason_lm::gpu::Kernels;
use reason_lm::gpu::weights::GpuModel;
use reason_lm::mining::ablate::{Miner, read_samples};

type BoxError = Box<dyn std::error::Error + Send + Sync>;

const MAX_CTX: usize = 2048;
const USAGE: &str = "usage: slot_mine ablate <model_dir> --samples FILE --out FILE [--fine-threshold 0.05] [--limit N]";

fn flag_value(flag: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let flag_index = args.iter().position(|arg| arg == flag)?;
    args.get(flag_index + 1).cloned()
}

fn main() -> Result<(), BoxError> {
    let subcommand = std::env::args().nth(1).expect(USAGE);
    if subcommand != "ablate" {
        return Err(format!("unknown subcommand {subcommand}; {USAGE}").into());
    }
    let model_dir: PathBuf = std::env::args().nth(2).expect(USAGE).into();
    let samples_path: PathBuf = flag_value("--samples").expect(USAGE).into();
    let out_path: PathBuf = flag_value("--out").expect(USAGE).into();
    let fine_threshold: f32 = flag_value("--fine-threshold").unwrap_or("0.05".to_string()).parse()?;
    let limit: usize = flag_value("--limit").unwrap_or(usize::MAX.to_string()).parse()?;

    let done_ids: HashSet<String> = match std::fs::read_to_string(&out_path) {
        Ok(out_text) => out_text.lines().filter(|line| !line.trim().is_empty())
            .map(|line| Ok(serde_json::from_str::<serde_json::Value>(line)?["id"].as_str().unwrap_or_default().to_string()))
            .collect::<Result<_, BoxError>>()?,
        Err(_) => HashSet::new(),
    };
    let pending: Vec<_> = read_samples(&samples_path)?.into_iter().filter(|sample| !done_ids.contains(&sample.id)).take(limit).collect();
    eprintln!("slot_mine: {} done, {} to go", done_ids.len(), pending.len());

    let cuda_context = cuda_core::CudaContext::new(0)?;
    let stream = cuda_context.new_stream()?;
    let kernels = Kernels::load(&cuda_context)?;
    let model = GpuModel::upload(&model_dir, &stream)?;
    let mut miner = Miner::new(&model, &kernels, &stream, MAX_CTX)?;
    let mut out_file = std::fs::OpenOptions::new().create(true).append(true).open(&out_path)?;
    let start_time = Instant::now();
    for sample_index in 0..pending.len() {
        let utility = miner.sample_utility(&pending[sample_index], fine_threshold)?;
        writeln!(out_file, "{}", serde_json::to_string(&utility)?)?;
        out_file.flush()?;
        let seconds_per_sample = start_time.elapsed().as_secs_f32() / (sample_index + 1) as f32;
        eprintln!("  {}/{} {}: plain loss {:.3}, {} heads refined, {seconds_per_sample:.1} s/sample, eta {:.0} min",
                  sample_index + 1, pending.len(), utility.id, utility.plain_loss, utility.refined.len(),
                  seconds_per_sample * (pending.len() - sample_index - 1) as f32 / 60.0);
    }
    Ok(())
}
