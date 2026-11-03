//! Decode speed per milestone. Appends to scoreboard.csv in the working directory.
use std::io::Write;
use chrono::prelude::*;
use crate::config::Config;
use crate::error::Result;

const SCOREBOARD_FILE: &str = "scoreboard.csv";
const BAR_WIDTH: f32 = 50.0;

/// BF16 weight bytes read for one decode token: every matrix once, plus the tied logits head.
pub fn weight_bytes_per_token(cfg: &Config) -> usize {
    let hidden_size = cfg.hidden_size;
    let kv_width = cfg.num_key_value_heads * cfg.head_dim();
    let layer_params = 2 * hidden_size * hidden_size        // q, o
        + 2 * kv_width * hidden_size                         // k, v
        + 3 * cfg.intermediate_size * hidden_size;           // gate, up, down
    (layer_params * cfg.num_hidden_layers + cfg.vocab_size * hidden_size) * 2
}

pub fn append_score(label: &str, tokens_per_second: f32) -> Result<()> {
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(SCOREBOARD_FILE)?;
    let utc_now: DateTime<Utc> = Utc::now();
    writeln!(file, "{label},{tokens_per_second:.2}, {}", utc_now.format("%Y-%m-%d %H:%M UTC").to_string())?;
    Ok(())
}

/// Best run per label, in the order labels first appeared. Log scale: 1 tok/s and 400 tok/s both fit on one screen.
pub fn print_scoreboard(ceiling_tokens_per_second: f32) -> Result<()> {
    let recorded = std::fs::read_to_string(SCOREBOARD_FILE)?;
    let mut best_runs: Vec<(String, f32)> = Vec::new();
    for line in recorded.lines() {
        let mut columns = line.split(',');
        let (Some(label), Some(value)) = (columns.next(), columns.next()) else { continue };
        let Ok(tokens_per_second) = value.trim().parse::<f32>() else { continue };
        match best_runs.iter_mut().find(|(known_label, _)| known_label == label) {
            Some((_, best)) => *best = best.max(tokens_per_second),
            None => best_runs.push((label.to_string(), tokens_per_second)),
        }
    }
    let bar_length = |tokens_per_second: f32| (tokens_per_second.max(1.0).log10() / ceiling_tokens_per_second.log10() * BAR_WIDTH) as usize;
    for (label, tokens_per_second) in &best_runs {
        let percent = 100.0 * tokens_per_second / ceiling_tokens_per_second;
        println!("{label:<18} {tokens_per_second:>8.1} tok/s {percent:>5.1}%  {}", "█".repeat(bar_length(*tokens_per_second)));
    }
    println!("{:<18} {ceiling_tokens_per_second:>8.1} tok/s {:>5.1}%  {}|", "gpu-ceiling", 100.0, " ".repeat(BAR_WIDTH as usize));
    Ok(())
}