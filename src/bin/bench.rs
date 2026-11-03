use std::path::PathBuf;
use reason_lm::config::Config;
use reason_lm::benchmark::{print_scoreboard, weight_bytes_per_token};

const DRAM_GIGABYTES_PER_SECOND: f32 = 448.0;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: scoreboard <model_dir>").into();
    let cfg = Config::load(&model_dir.join("config.json"))?;
    let ceiling = DRAM_GIGABYTES_PER_SECOND * 1e9 / weight_bytes_per_token(&cfg) as f32;
    print_scoreboard(ceiling)?;
    Ok(())
}