// Board mining on the GPU (paper: Utility): per item, the drop in the target's margin when one (layer, head) block
// stops seeing the engine's board, on the right, wrong-atom and flipped boards, plus pair interaction residuals.
// Appends one JSON line per item to --out (the utility input of items/mask_select.py) and skips items already there.
// Usage: board_mine <model_dir> --items FILE --out FILE [--engine-dir ../items/engine-rust] [--mask FILE] [--limit N]
use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use reason_lm::engine::items::read_items;
use reason_lm::engine::run::Engine;
use reason_lm::gpu::Kernels;
use reason_lm::gpu::weights::GpuModel;
use reason_lm::mining::board_cut::board_utility;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

const USAGE: &str = "usage: board_mine <model_dir> --items FILE --out FILE [--engine-dir ../items/engine-rust] [--mask FILE] [--limit N]";

fn flag_value(flag: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let flag_index = args.iter().position(|arg| arg == flag)?;
    args.get(flag_index + 1).cloned()
}

fn main() -> Result<(), BoxError> {
    let model_dir: PathBuf = std::env::args().nth(1).expect(USAGE).into();
    let items_path: PathBuf = flag_value("--items").expect(USAGE).into();
    let out_path: PathBuf = flag_value("--out").expect(USAGE).into();
    let engine_dir: PathBuf = flag_value("--engine-dir").unwrap_or("../items/engine-rust".to_string()).into();
    let limit: usize = flag_value("--limit").unwrap_or(usize::MAX.to_string()).parse()?;

    let done_ids: HashSet<String> = match std::fs::read_to_string(&out_path) {
        Ok(out_text) => out_text.lines().filter(|line| !line.trim().is_empty())
            .map(|line| Ok(serde_json::from_str::<serde_json::Value>(line)?["id"].as_str().unwrap_or_default().to_string()))
            .collect::<Result<_, BoxError>>()?,
        Err(_) => HashSet::new(),
    };
    let pending: Vec<_> = read_items(&items_path)?.into_iter().filter(|item| !done_ids.contains(&item.id)).take(limit).collect();
    eprintln!("board_mine: {} done, {} to go", done_ids.len(), pending.len());

    let cuda_context = cuda_core::CudaContext::new(0)?;
    let stream = cuda_context.new_stream()?;
    let kernels = Kernels::load(&cuda_context)?;
    let model = GpuModel::upload(&model_dir, &stream)?;
    let mut engine = Engine::new(&model, &kernels, &stream, &model_dir, &engine_dir)?;
    if let Some(mask_path) = flag_value("--mask") {
        engine.read_visibility(&PathBuf::from(mask_path))?;
    }
    let mut out_file = std::fs::OpenOptions::new().create(true).append(true).open(&out_path)?;
    let start_time = Instant::now();
    let mut written = 0;
    for item_index in 0..pending.len() {
        let Some(utility) = board_utility(&mut engine, &pending[item_index])? else { continue };
        writeln!(out_file, "{}", serde_json::to_string(&utility)?)?;
        out_file.flush()?;
        written += 1;
        let seconds_per_item = start_time.elapsed().as_secs_f32() / (item_index + 1) as f32;
        let margins: Vec<String> = utility.samples.iter().map(|sample| format!("{} {:.2}", sample.kind, sample.board_margin)).collect();
        eprintln!("  {}/{} {} ({written} written): board margins {}, {seconds_per_item:.1} s/item, eta {:.0} min", item_index + 1,
                  pending.len(), utility.id, margins.join(", "), seconds_per_item * (pending.len() - item_index - 1) as f32 / 60.0);
    }
    Ok(())
}
