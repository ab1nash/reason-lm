use std::io::{BufRead, Write};
use std::path::PathBuf;
use tokenizers::Tokenizer;

use loader::model::State;
use loader::weights::Model;
use loader::sampler::Sampler;

const SYSTEM: &str = "You are Qwen2. You are a helpful assistant.";

fn build_turn(user: &str, first: bool) -> String {
    let sys = if first { format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n") } else { String::new() };
    format!("{sys}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
}

const MAX_CTX: usize = 2048;
const MAX_NEW: usize = 256;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let dir: PathBuf = std::env::args().nth(1).expect("usage: chat <model_dir> [--greedy]").into();
    let model = Model::load(&dir)?;
    let tk = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let eos = ["<|im_end|>", "<|endoftext|>"].map(|t| tk.token_to_id(t).unwrap());

    let mut state = State::new(&model, MAX_CTX);
    let mut sampler = Sampler::new(4431452);
    if std::env::args().any(|a| a =="--greedy") {
        sampler.temperature = 0.0;
    }
    let mut pos :usize = 0;
    let mut first = true;

    print!("> "); std::io::stdout().flush()?;
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        if line == "/exit" || line == "/quit" { break; }
        if line == "/reset" {
            pos = 0;
            first = true;
            print!("> "); std::io::stdout().flush()?;
            continue;
        }

        let mut pending = tk.encode(build_turn(&line, first), false)?.get_ids().to_vec();
        first = false;
        let mut reply: Vec<u32> = Vec::new();
        let mut printed = 0;
        print!(">> "); std::io::stdout().flush()?;
        for _ in 0..MAX_NEW {
            for &t in &pending {
                model.forward(&mut state, t, pos)?;
                pos += 1;
            }
            let next = sampler.sample(&mut state.logits);
            if eos.contains(&next) { break; }
            reply.push(next);
            let s = tk.decode(&reply, true)?;
            print!("{}", &s[printed..]);

            std::io::stdout().flush()?;
            printed = s.len();
            pending = vec![next];
        }
        println!();
        for t in tk.encode("<|im_end|>\n", false)?.get_ids() {
            model.forward(&mut state, *t, pos)?;
            pos += 1;
        }
        print!("> "); std::io::stdout().flush()?;
    }

    Ok(())
}