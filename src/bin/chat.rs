use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

use reason_lm::model::State;
use reason_lm::weights::Model;
use reason_lm::sampler::Sampler;
use reason_lm::benchmark::append_score;
#[cfg(feature = "gpu")]
use std::sync::Arc;
#[cfg(feature = "gpu")]
use cuda_core::{CudaContext, CudaStream};
#[cfg(feature = "gpu")]
use reason_lm::gpu::{Kernels, graph::TokenGraph, model::{GpuState, PrefillScratch, SampleSettings, enqueue_sample}, weights::GpuModel};

const SYSTEM: &str = "You are Qwen2. You are a helpful assistant.";
const MAX_CTX: usize = 2048;
const MAX_REPLY_TOKENS: usize = 256;
/// Rows per prefill chunk on the GPU; longer prompts run in several chunks.
#[cfg(feature = "gpu")]
const MAX_PROMPT_CHUNK: usize = 512;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

enum Backend {
    Cpu { model: Model, state: State },
    #[cfg(feature = "gpu")]
    Gpu { model: GpuModel, state: GpuState, scratch: PrefillScratch, kernels: Kernels, stream: Arc<CudaStream> },
}

impl Backend {
    /// CPU: one token at a time. GPU: all tokens at once through the tensor-core prefill.
    fn feed_tokens(&mut self, token_ids: &[u32]) -> Result<(), BoxError> {
        match self {
            Backend::Cpu { model, state } => {
                for &token_id in token_ids {
                    model.forward(state, token_id)?;
                }
            }
            #[cfg(feature = "gpu")]
            Backend::Gpu { model, state, scratch, kernels, stream } => model.prefill(kernels, stream, state, scratch, token_ids)?,
        }
        Ok(())
    }

    fn position(&self) -> usize {
        match self {
            Backend::Cpu { state, .. } => state.position,
            #[cfg(feature = "gpu")]
            Backend::Gpu { state, .. } => state.position,
        }
    }

    fn reset(&mut self) {
        match self {
            Backend::Cpu { state, .. } => state.position = 0,
            #[cfg(feature = "gpu")]
            Backend::Gpu { state, .. } => state.position = 0,
        }
    }
}

fn load_backend(model_dir: &std::path::Path, use_gpu: bool) -> Result<Backend, BoxError> {
    if !use_gpu {
        let model = Model::load(model_dir)?;
        let state = State::new(&model, MAX_CTX);
        return Ok(Backend::Cpu { model, state });
    }
    #[cfg(feature = "gpu")]
    {
        let cuda_context = CudaContext::new(0)?;
        // a created stream: the legacy default stream cannot be captured into a graph
        let stream = cuda_context.new_stream()?;
        let kernels = Kernels::load(&cuda_context)?;
        let model = GpuModel::upload(model_dir, &stream)?;
        let state = GpuState::new(&model, MAX_CTX, &stream)?;
        let scratch = PrefillScratch::new(&model, MAX_PROMPT_CHUNK, &stream)?;
        return Ok(Backend::Gpu { model, state, scratch, kernels, stream });
    }
    #[cfg(not(feature = "gpu"))]
    Err("built without gpu".into())
}

struct Session<'a> {
    backend: Backend,
    tokenizer: &'a Tokenizer,
}

impl Session<'_> {
    /// Runs text through the model, filling the KV cache. Returns the token count.
    fn feed_text(&mut self, text: &str) -> Result<usize, BoxError> {
        let encoding = self.tokenizer.encode(text, false)?;
        self.backend.feed_tokens(encoding.get_ids())?;
        Ok(encoding.get_ids().len())
    }
    
    /// Wraps one user message in the right format. The system prompt is only needed on the first turn,
    /// later turns reuse it from the KV cache.
    fn build_turn(&self, user_message: &str) -> String {
        let system_prefix = if self.backend.position() == 0 { format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n") } else { String::new() };
        format!("{system_prefix}<|im_start|>user\n{user_message}<|im_end|>\n<|im_start|>assistant\n")
    }

    /// Samples until an end token or MAX_REPLY_TOKENS, printing as it goes. Returns the reply length.
    /// The end token is not left in the cache: the caller closes the turn with "<|im_end|>\n".
    fn reply(&mut self, sampler: &mut Sampler, end_token_ids: &[u32]) -> Result<usize, BoxError> {
        let tokenizer = self.tokenizer;
        let mut reply_token_ids = Vec::new();
        let mut printed_bytes = 0;
        match &mut self.backend {
            Backend::Cpu { model, state } => {
                for _ in 0..MAX_REPLY_TOKENS {
                    let sampled_token_id = sampler.sample(&mut state.logits);
                    if end_token_ids.contains(&sampled_token_id) { break; }
                    reply_token_ids.push(sampled_token_id);
                    printed_bytes = print_new_text(tokenizer, &reply_token_ids, printed_bytes)?;
                    model.forward(state, sampled_token_id)?;
                }
            }
            #[cfg(feature = "gpu")]
            Backend::Gpu { model, state, kernels, stream, .. } => {
                let settings = SampleSettings { temperature: sampler.temperature, top_p: sampler.top_p, seed: 4431452 };
                // One capture per reply: sample, forward the sampled token, advance. Only 8 bytes come back per token.
                let mut graph = TokenGraph::capture(stream, state, |state| {
                    enqueue_sample(kernels, stream, state, &settings)?;
                    model.enqueue_token(kernels, stream, state)
                })?;
                for _ in 0..MAX_REPLY_TOKENS {
                    let sampled_token_id = graph.replay(stream)?;
                    if end_token_ids.contains(&sampled_token_id) {
                        // the graph already ran the end token; step back so "<|im_end|>\n" overwrites its cache row
                        graph.state().position -= 1;
                        break;
                    }
                    reply_token_ids.push(sampled_token_id);
                    printed_bytes = print_new_text(tokenizer, &reply_token_ids, printed_bytes)?;
                }
            }
        }
        Ok(reply_token_ids.len())
    }
}

// Decode the whole reply each time (tokens can span partial characters)
// and print only the part not yet shown.
fn print_new_text(tokenizer: &Tokenizer, reply_token_ids: &[u32], printed_bytes: usize) -> Result<usize, BoxError> {
    let decoded_reply = tokenizer.decode(reply_token_ids, true)?;
    print!("{}", &decoded_reply[printed_bytes..]);
    std::io::stdout().flush()?;
    Ok(decoded_reply.len())
}

fn print_sth(marker: &str) -> Result<(), BoxError> {
    print!("{marker} ");
    std::io::stdout().flush()?;
    Ok(())
}

fn main() -> Result<(), BoxError> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: chat <model_dir> [--greedy] [--gpu]").into();
    let use_gpu = std::env::args().any(|arg| arg == "--gpu");
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let end_token_ids = ["<|im_end|>", "<|endoftext|>"].map(|token_text| tokenizer.token_to_id(token_text).unwrap());

    let mut session = Session { backend: load_backend(&model_dir, use_gpu)?, tokenizer: &tokenizer };
    let mut sampler = Sampler::new(4431452);
    if std::env::args().any(|arg| arg =="--greedy" || arg == "-g") {
        sampler.temperature = 0.0;
    }
    let benchmark_label = std::env::args().skip_while(|arg| arg != "--bench").nth(1);

    print_sth(">")?;
    for input_line in std::io::stdin().lock().lines() {
        let input_line = input_line?;

        if input_line == "/exit" || input_line == "/quit" { break; }
        if input_line == "/reset" {
            session.backend.reset();
            print_sth(">")?;
            continue;
        }

        // 1. PREFILL: run the whole prompt through the model, filling the KV cache.
        // GPU prefill ends with a synchronous copy, so the timer sees the finished prompt.
        let prefill_marker = Instant::now();
        let prompt_token_count = session.feed_text(&session.build_turn(&input_line))?;
        eprintln!("[prefill: {prompt_token_count} tokens, {:.2} ms]", prefill_marker.elapsed().as_secs_f32() * 1000.0);

        // 2. DECODE: sample one token at a time, print it, and feed it back in.
        let decode_marker = Instant::now();
        print_sth(">>")?;
        let reply_token_count = session.reply(&mut sampler, &end_token_ids)?;
        let tok_ps = reply_token_count as f32 / decode_marker.elapsed().as_secs_f32();
        eprintln!("[decoder: {} tokens, {tok_ps:.2} tok/s]", reply_token_count);
        if let Some(label) = &benchmark_label {append_score(label, tok_ps)?;}
        println!();

        // Close the assistant turn in the cache so the next user turn starts cleanly.
        session.feed_text("<|im_end|>\n")?;

        print_sth(">")?;
    }

    Ok(())
}
