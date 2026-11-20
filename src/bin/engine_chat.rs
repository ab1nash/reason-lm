// Chat over the engine's board (design/LLD.md §4.6). A line's last question splits it: the claims before it join the
// claims of earlier lines, and the engine reads them all with the question on its own prompt, where the board is
// empty (the read never sees a board), solves them with z3 and rewrites the chat's board right before the question.
// The reply decodes over that board. Lines without a question only add claims.
// Usage: engine_chat <model_dir> [--engine-dir ../items/engine-rust] [--greedy]
use std::io::{BufRead, Write};
use std::path::PathBuf;
use tokenizers::Tokenizer;

use reason_lm::engine::items::Item;
use reason_lm::engine::run::{Engine, Solved};
use reason_lm::engine::slots::stack_slot_rows;
use reason_lm::gpu::Kernels;
use reason_lm::gpu::graph::TokenGraph;
use reason_lm::gpu::model::{GpuState, PrefillScratch, SampleSettings, enqueue_sample};
use reason_lm::gpu::weights::GpuModel;
use reason_lm::sampler::Sampler;
use cuda_core::CudaStream;

const SYSTEM: &str = "You are a helpful assistant.";
const MAX_CTX: usize = 2048;
const MAX_REPLY_TOKENS: usize = 256;
const MAX_PROMPT_CHUNK: usize = 512;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

fn flag_value(flag: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let flag_index = args.iter().position(|arg| arg == flag)?;
    args.get(flag_index + 1).cloned()
}

/// Where the line's last question starts: after the sentence before it, without the space. None without a '?'.
fn question_start(line: &str) -> Option<usize> {
    let question_end = line.rfind('?')?;
    let sentence_start = line[..question_end].rfind(['.', '!', '?']).map_or(0, |sentence_end| sentence_end + 1);
    Some(question_end - line[sentence_start..question_end].trim_start().len())
}

/// The conversation on the GPU: its own cache and board, apart from the engine's.
struct Chat<'gpu> {
    model: &'gpu GpuModel,
    kernels: &'gpu Kernels,
    stream: &'gpu CudaStream,
    tokenizer: &'gpu Tokenizer,
    state: GpuState,
    scratch: PrefillScratch,
}

impl Chat<'_> {
    fn feed_text(&mut self, text: &str) -> Result<(), BoxError> {
        let encoding = self.tokenizer.encode(text, false)?;
        self.model.prefill(self.kernels, self.stream, &mut self.state, &mut self.scratch, encoding.get_ids())?;
        Ok(())
    }

    /// Rewrites the board with the solved slots at the next position, one RoPE position the rows after it skip.
    /// Without slots the board is cleared: the old one no longer holds.
    fn write_board(&mut self, solved: &Solved) -> Result<(), BoxError> {
        let state = &mut self.state;
        if solved.slot_rows.is_empty() {
            state.board.clear(self.stream)?;
            return Ok(());
        }
        let board_rows = stack_slot_rows(&solved.slot_rows, self.model.cfg.num_hidden_layers);
        let board_position = state.position + state.position_offset;
        state.board.write(self.model, self.kernels, self.stream, &state.rope_table, &board_rows, board_position)?;
        state.position_offset += 1;
        Ok(())
    }

    /// Samples until an end token or MAX_REPLY_TOKENS on one captured graph, printing as it goes. The end token is
    /// not left in the cache: the caller closes the turn with "<|im_end|>\n".
    fn reply(&mut self, settings: &SampleSettings, end_token_ids: &[u32]) -> Result<(), BoxError> {
        let (model, kernels, stream) = (self.model, self.kernels, self.stream);
        let mut graph = TokenGraph::capture(stream, &mut self.state, |state| {
            enqueue_sample(kernels, stream, state, settings)?;
            model.enqueue_token(kernels, stream, state)
        })?;
        let mut reply_token_ids = Vec::new();
        let mut printed_bytes = 0;
        for _ in 0..MAX_REPLY_TOKENS {
            let sampled_token_id = graph.replay(stream)?;
            if end_token_ids.contains(&sampled_token_id) {
                // the graph already ran the end token; step back so "<|im_end|>\n" overwrites its cache row
                graph.state().position -= 1;
                break;
            }
            reply_token_ids.push(sampled_token_id);
            // the whole reply each time: tokens can split a character
            let reply_text = self.tokenizer.decode(&reply_token_ids, true)?;
            print!("{}", &reply_text[printed_bytes..]);
            std::io::stdout().flush()?;
            printed_bytes = reply_text.len();
        }
        println!();
        Ok(())
    }
}

fn describe(solved: &Solved) -> String {
    let verdict = solved.query_verdict.map_or("no verdict".to_string(), |truth| format!("z3 {truth:?}"));
    match solved.abstain {
        Some(reason) => format!("{verdict}, no board ({reason})"),
        None => format!("{verdict}, {} slots, {} left off", solved.slots.len(), solved.board_overflow),
    }
}

fn main() -> Result<(), BoxError> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: engine_chat <model_dir> [--engine-dir DIR] [--greedy]").into();
    let engine_dir: PathBuf = flag_value("--engine-dir").unwrap_or("../items/engine-rust".to_string()).into();
    let mut sampler = Sampler::new(4431452);
    if std::env::args().any(|arg| arg == "--greedy") {
        sampler.temperature = 0.0;
    }
    let settings = SampleSettings { temperature: sampler.temperature, top_p: sampler.top_p, seed: 4431452 };

    let cuda_context = cuda_core::CudaContext::new(0)?;
    // a created stream: the legacy default stream cannot be captured into a graph
    let stream = cuda_context.new_stream()?;
    let kernels = Kernels::load(&cuda_context)?;
    let model = GpuModel::upload(&model_dir, &stream)?;
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let end_token_ids = ["<|im_end|>", "<|endoftext|>"].map(|token_text| tokenizer.token_to_id(token_text).unwrap());
    let mut engine = Engine::new(&model, &kernels, &stream, &model_dir, &engine_dir)?;
    let mut chat = Chat {
        model: &model, kernels: &kernels, stream: &stream, tokenizer: &tokenizer,
        state: GpuState::new(&model, MAX_CTX, &stream)?,
        scratch: PrefillScratch::new(&model, MAX_PROMPT_CHUNK, &stream)?,
    };
    let mut claims: Vec<String> = Vec::new();

    print!("> ");
    std::io::stdout().flush()?;
    for input_line in std::io::stdin().lock().lines() {
        let input_line = input_line?;
        if input_line == "/exit" || input_line == "/quit" {
            break;
        }
        if input_line == "/reset" {
            chat.state.restart(&stream)?;
            claims.clear();
            print!("> ");
            std::io::stdout().flush()?;
            continue;
        }

        let system_prefix = if chat.state.position == 0 { format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n") } else { String::new() };
        let turn_start = format!("{system_prefix}<|im_start|>user\n");
        // non-thinking, as the engine's prompt the adapter was trained on
        let turn_end = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        match question_start(&input_line) {
            None => {
                claims.push(input_line.trim().to_string());
                chat.feed_text(&format!("{turn_start}{input_line}{turn_end}"))?;
            }
            Some(question_start) => {
                let (before_question, from_question) = input_line.split_at(input_line[..question_start].trim_end().len());
                if !before_question.trim().is_empty() {
                    claims.push(before_question.trim().to_string());
                }
                let question = &input_line[question_start..=input_line.rfind('?').expect("a question ends in '?'")];
                let item = Item { id: "chat".into(), context: claims.join("\n\n"), question: question.into(), label: String::new(), turn_breaks: Vec::new() };
                let solved = if claims.is_empty() { Solved { abstain: Some("no claims"), ..Solved::default() } } else { engine.solve(&item)? };
                eprintln!("[board: {}]", describe(&solved));
                chat.feed_text(&format!("{turn_start}{before_question}"))?;
                chat.write_board(&solved)?;
                chat.feed_text(&format!("{from_question}{turn_end}"))?;
            }
        }
        print!(">> ");
        std::io::stdout().flush()?;
        chat.reply(&settings, &end_token_ids)?;
        chat.feed_text("<|im_end|>\n")?;
        print!("> ");
        std::io::stdout().flush()?;
    }
    Ok(())
}
