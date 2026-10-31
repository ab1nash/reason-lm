use std::io::{BufRead, Write};
use std::path::PathBuf;
use tokenizers::Tokenizer;

use loader::model::State;
use loader::weights::Model;
use loader::sampler::Sampler;

const SYSTEM: &str = "You are Qwen2. You are a helpful assistant.";
const MAX_CTX: usize = 2048;
const MAX_REPLY_TOKENS: usize = 256;

type BoxError = Box<dyn std::error::Error + Send + Sync>;


struct Session<'a> {
    model: &'a Model,
    state: State,
    // Number of tokens already in the KV cache, i.e. the position of the next token.
    cache_position: usize,
}

impl Session<'_> {
    // Runs tokens through the model one by one, filling the KV cache and advancing cache_position.
    fn feed_tokens(&mut self, token_ids: &[u32]) -> Result<(), BoxError> {
        for &token_id in token_ids {
            self.model.forward(&mut self.state, token_id, self.cache_position)?;
            self.cache_position += 1;
        }
        Ok(())
    }
    
    // Wraps one user message in the right format. The system prompt is only needed on the first turn,
    // later turns reuse it from the KV cache.
    fn build_turn(&self, user_message: &str) -> String {
        let system_prefix = if self.cache_position == 0 { format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n") } else { String::new() };
        format!("{system_prefix}<|im_start|>user\n{user_message}<|im_end|>\n<|im_start|>assistant\n")
    }
}

fn print_sth(marker: &str) -> Result<(), BoxError> {
    print!("{marker} ");
    std::io::stdout().flush()?;
    Ok(())
}

fn main() -> Result<(), BoxError> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: chat <model_dir> [--greedy]").into();
    let model = Model::load(&model_dir)?;
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let end_token_ids = ["<|im_end|>", "<|endoftext|>"].map(|token_text| tokenizer.token_to_id(token_text).unwrap());

    let mut session = Session { model: &model, state: State::new(&model, MAX_CTX), cache_position: 0 };
    let mut sampler = Sampler::new(4431452);
    if std::env::args().any(|arg| arg =="--greedy" || arg == "-g") {
        sampler.temperature = 0.0;
    }

    print_sth(">")?;
    for input_line in std::io::stdin().lock().lines() {
        let input_line = input_line?;

        if input_line == "/exit" || input_line == "/quit" { break; }
        if input_line == "/reset" {
            // Forget the conversation: restart the cache and send the system prompt again.
            session.cache_position = 0;
            print_sth(">")?;
            continue;
        }

        let prompt_encoding = tokenizer.encode(session.build_turn(&input_line), false)?;
        let mut reply_token_ids: Vec<u32> = Vec::new();
        let mut printed_bytes = 0;
        session.feed_tokens(prompt_encoding.get_ids())?;
        
        print_sth(">>")?;
        for _ in 0..MAX_REPLY_TOKENS {
            let sampled_token_id = sampler.sample(&mut session.state.logits);
            if end_token_ids.contains(&sampled_token_id) { break; }
            reply_token_ids.push(sampled_token_id);

            // Decode the whole reply each time (tokens can span partial characters)
            // and print only the part not yet shown.
            let decoded_reply = tokenizer.decode(&reply_token_ids, true)?;
            print!("{}", &decoded_reply[printed_bytes..]);
            std::io::stdout().flush()?;
            printed_bytes = decoded_reply.len();

            session.feed_tokens(&[sampled_token_id])?;
        }
        println!();

        // Close the assistant turn in the cache so the next user turn starts cleanly.
        let end_turn_enc = tokenizer.encode("<|im_end|>\n", false)?;
        session.feed_tokens(end_turn_enc.get_ids())?;

        print_sth(">")?;
    }

    Ok(())
}
