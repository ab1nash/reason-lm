// The side model (items/engine_side.py) on the GPU: Qwen2.5-0.5B with the fine-tuned top layers and final
// norm of side.safetensors, one prefill per item over the echo text (context and question, twice). Each word
// of the second copy is tagged from its last token's row after the last layer. Prints one JSON record per
// item (id, words), which engine_run --side-words reads. Built with the default kernels (Qwen2.5's head
// shape), so not with --features qwen3.
// Usage: side_run <side_model_dir> --items FILE [--side-dir ../items/engine-side] [--limit N]
use std::path::PathBuf;
use safetensors::SafeTensors;
use tokenizers::Tokenizer;

use reason_lm::engine::items::read_items;
use reason_lm::engine::side_model::{SideConfig, SideTagHead, SideWord, echo_text};
use reason_lm::gpu::Kernels;
use reason_lm::gpu::model::{GpuState, PrefillScratch};
use reason_lm::gpu::weights::{GpuModel, WeightOverrides};

/// Longest echo text: one prefill chunk, so the captured last-layer rows cover all of it.
const MAX_CTX: usize = 2048;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

fn flag_value(flag: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let flag_index = args.iter().position(|arg| arg == flag)?;
    args.get(flag_index + 1).cloned()
}

/// A word of the echo: its tokens and its byte span in the text.
struct EchoWord {
    last_token: usize,
    start: usize,
    end: usize,
}

fn main() -> Result<(), BoxError> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: side_run <side_model_dir> --items FILE [--side-dir DIR] [--limit N]").into();
    let side_dir: PathBuf = flag_value("--side-dir").unwrap_or("../items/engine-side".to_string()).into();
    let items_path: PathBuf = flag_value("--items").expect("--items required").into();
    let limit: usize = flag_value("--limit").unwrap_or(usize::MAX.to_string()).parse()?;

    let side_config: SideConfig = serde_json::from_slice(&std::fs::read(side_dir.join("side.json"))?)?;
    let table_bytes = std::fs::read(side_dir.join("side.safetensors"))?;
    let overrides = WeightOverrides { tables: SafeTensors::deserialize(&table_bytes)?, name_prefix: "backbone.".to_string() };

    let cuda_context = cuda_core::CudaContext::new(0)?;
    let stream = cuda_context.new_stream()?;
    let kernels = Kernels::load(&cuda_context)?;
    let model = GpuModel::upload_with_overrides(&model_dir, Some(&overrides), &stream)?;
    let hidden_size = model.cfg.hidden_size;
    let tag_head = SideTagHead::load(&side_config, &overrides.tables, hidden_size, model.cfg.rms_norm_eps)?;
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let items = read_items(&items_path)?;

    let mut scratch = PrefillScratch::new(&model, MAX_CTX, &stream)?;
    scratch.layer_outputs = Some(vec![vec![0.0; MAX_CTX * hidden_size]; model.cfg.num_hidden_layers]);
    for item in items.iter().take(limit) {
        let (text, copy_start) = echo_text(item);
        let encoding = tokenizer.encode(text.as_str(), false)?;
        let (token_ids, word_ids, offsets) = (encoding.get_ids(), encoding.get_word_ids(), encoding.get_offsets());
        if token_ids.len() > MAX_CTX {
            return Err(format!("{}: echo text of {} tokens", item.id, token_ids.len()).into());
        }
        // second-copy words, grouped by tokenizer word id as engine_side.echo_words
        let mut echo_words: Vec<EchoWord> = Vec::new();
        for position in 0..token_ids.len() {
            if offsets[position].1 <= copy_start {
                continue;
            }
            match echo_words.last_mut() {
                Some(echo_word) if word_ids[position] == word_ids[position - 1] => {
                    echo_word.last_token = position;
                    echo_word.end = offsets[position].1;
                }
                _ => echo_words.push(EchoWord { last_token: position, start: offsets[position].0, end: offsets[position].1 }),
            }
        }

        let mut state = GpuState::new(&model, MAX_CTX, &stream)?;
        model.prefill(&kernels, &stream, &mut state, &mut scratch, token_ids)?;
        let last_layer_rows = &scratch.layer_outputs.as_ref().unwrap()[model.cfg.num_hidden_layers - 1];
        let field_spans = item.field_spans(&text, copy_start)?;
        let side_words: Vec<SideWord> = echo_words.iter().map(|echo_word| {
            let (tag, confidence) = tag_head.tag(&last_layer_rows[echo_word.last_token * hidden_size..(echo_word.last_token + 1) * hidden_size]);
            let word_field = field_spans.word_field(echo_word.start, echo_word.end);
            SideWord {
                field: word_field.map(|(field, _)| field),
                end: word_field.map(|(_, field_end)| field_end),
                text: text[echo_word.start..echo_word.end].trim().to_string(),
                tag,
                confidence,
            }
        }).collect();
        println!("{}", serde_json::json!({ "id": item.id, "words": side_words }));
    }
    Ok(())
}
