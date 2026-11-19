//! One item through the engine on the GPU (design/LLD.md §4.1): the read pass and the edge read, z3 on the program,
//! the prefix pass and the slots, then the question three times: plain, with the query slot, with the whole board.
//! The arms match `kv_slot_engine.py`: plain, "read address, solver verdict", "read board, shared position".
use crate::engine::edge_read::EdgeRead;
use crate::engine::items::Item;
use crate::engine::passes::{prefix_pass, read_pass};
use crate::engine::slots::{SlotAdapter, atom_features, plan_board, stack_slot_rows};
use crate::engine::solver::{Abstain, Truth, board_atoms, solve_query};
use crate::engine::words::prompt_words;
use crate::error::{Error, Result};
use crate::gpu::Kernels;
use crate::gpu::board::SlotBoard;
use crate::gpu::model::{GpuState, PrefillScratch};
use crate::gpu::weights::GpuModel;
use cuda_core::CudaStream;
use serde::Serialize;
use std::path::Path;
use tokenizers::Tokenizer;

/// Longest prompt: one prefill chunk, so the captures cover the whole prompt.
pub const MAX_PROMPT: usize = 1024;
/// Answer tokens " True", " False", " Unknown" (`measure_gaps.verdict_token_ids`), in this order in every logits array.
const VERDICT_TEXTS: [&str; 3] = ["True", "False", "Unknown"];

/// A slot written to the board.
#[derive(Serialize)]
pub struct SlotRecord { pub entity: usize, pub predicate: usize, pub truth: Truth }

/// One line of `engine_run` (design/LLD.md §5). Slot logits are None when nothing is written.
#[derive(Serialize)]
pub struct ItemRun {
    pub id: String,
    pub label: String,
    /// z3 on the read program, None without a program
    pub query_verdict: Option<Truth>,
    pub dropped: usize,
    /// "no program", "no entity", "both" or "dropped": why no board was written
    pub abstain: Option<&'static str>,
    pub slots: Vec<SlotRecord>,
    pub board_overflow: usize,
    pub plain_logits: [f32; 3],
    pub query_slot_logits: Option<[f32; 3]>,
    pub board_logits: Option<[f32; 3]>,
}

fn abstain_text(abstain: Abstain) -> &'static str {
    match abstain {
        Abstain::NoEntity => "no entity",
        Abstain::Both => "both",
        Abstain::Dropped => "dropped",
    }
}

/// The model, the trained read and adapter, and one sequence's buffers, reused item after item.
pub struct Engine<'gpu> {
    model: &'gpu GpuModel,
    kernels: &'gpu Kernels,
    stream: &'gpu CudaStream,
    tokenizer: Tokenizer,
    edge_read: EdgeRead,
    adapter: SlotAdapter,
    answer_token_ids: [u32; 3],
    state: GpuState,
    scratch: PrefillScratch,
}

impl<'gpu> Engine<'gpu> {
    /// `engine_dir` holds the exported read and adapter (`items/export_engine.py`).
    pub fn new(model: &'gpu GpuModel, kernels: &'gpu Kernels, stream: &'gpu CudaStream, model_dir: &Path, engine_dir: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|error| Error::Tokenizer(error.to_string()))?;
        let mut answer_token_ids = [0; 3];
        for verdict_index in 0..VERDICT_TEXTS.len() {
            answer_token_ids[verdict_index] = token_ids(&tokenizer, &format!(" {}", VERDICT_TEXTS[verdict_index]))?[0];
        }
        // prefix and question tokenized apart can take a few more tokens than the prompt, plus the board's position
        let mut state = GpuState::new(model, MAX_PROMPT + 16, stream)?;
        state.board = Some(SlotBoard::new(model, stream)?);
        Ok(Engine {
            model, kernels, stream, tokenizer, answer_token_ids, state,
            edge_read: EdgeRead::from_dir(engine_dir)?,
            adapter: SlotAdapter::from_dir(engine_dir)?,
            scratch: PrefillScratch::new(model, MAX_PROMPT, stream)?,
        })
    }

    pub fn run_item(&mut self, item: &Item) -> Result<ItemRun> {
        let (model, kernels, stream) = (self.model, self.kernels, self.stream);
        let prompt = item.direct_prompt()?;
        let encoding = self.tokenizer.encode(prompt.as_str(), false).map_err(|error| Error::Tokenizer(error.to_string()))?;
        let words = prompt_words(&encoding, &item.field_spans(&prompt, 0)?);
        let identity_layers = self.edge_read.identity_layers();
        let read = read_pass(model, kernels, stream, &mut self.state, &mut self.scratch, encoding.get_ids(), self.edge_read.read_layer, &identity_layers)?;
        let reading = self.edge_read.read(&words, &read);

        // the question is computed after the board, so the prefix (up to the question) is tokenized on its own
        let question_start = prompt.find(&item.question).ok_or_else(|| Error::Missing(format!("item {}: question not in the prompt", item.id)))?;
        let prefix_encoding = self.tokenizer.encode(&prompt[..question_start], false).map_err(|error| Error::Tokenizer(error.to_string()))?;
        let rest_ids = token_ids(&self.tokenizer, &prompt[question_start..])?;
        let prefix = prefix_pass(model, kernels, stream, &mut self.state, &mut self.scratch, prefix_encoding.get_ids())?;

        let mut run = ItemRun {
            id: item.id.clone(), label: item.label.clone(), query_verdict: None, dropped: 0, abstain: None, slots: Vec::new(),
            board_overflow: 0, plain_logits: [0.0; 3], query_slot_logits: None, board_logits: None,
        };
        let mut slot_rows = Vec::new();
        let mut query_slot_written = false;
        match &reading.program {
            None => run.abstain = Some("no program"),
            Some(program) => {
                run.query_verdict = Some(solve_query(program));
                run.dropped = program.dropped;
                match board_atoms(program) {
                    Err(abstain) => run.abstain = Some(abstain_text(abstain)),
                    Ok(atoms) => {
                        let plan = plan_board(program, &atoms, &words, prefix_encoding.get_offsets());
                        run.board_overflow = plan.overflow;
                        for (board_atom, rows) in &plan.slots {
                            let features = atom_features(&prefix, rows, model.cfg.hidden_size);
                            slot_rows.push(self.adapter.slot_rows(&features, board_atom.truth)?);
                            run.slots.push(SlotRecord { entity: board_atom.atom.entity, predicate: board_atom.atom.predicate, truth: board_atom.truth });
                        }
                        query_slot_written = plan.slots.first().is_some_and(|(board_atom, _)| program.query.atom() == Some(board_atom.atom));
                    }
                }
            }
        }

        let prefix_length = prefix.token_count;
        let layer_count = model.cfg.num_hidden_layers;
        run.plain_logits = self.question_logits(prefix_length, &rest_ids, None)?;
        if query_slot_written {
            run.query_slot_logits = Some(self.question_logits(prefix_length, &rest_ids, Some(&slot_rows[0]))?);
        }
        if !slot_rows.is_empty() {
            run.board_logits = Some(self.question_logits(prefix_length, &rest_ids, Some(&stack_slot_rows(&slot_rows, layer_count)))?);
        }
        Ok(run)
    }

    /// Answer-token logits of the question after the prefix in the cache. With slot rows (layer-major), the board holds
    /// them at the position right after the prefix and the question starts one later; without, the board is empty and
    /// the question follows the prefix directly (the plain model).
    fn question_logits(&mut self, prefix_length: usize, rest_ids: &[u32], slot_rows: Option<&[f32]>) -> Result<[f32; 3]> {
        let state = &mut self.state;
        let board = state.board.as_mut().expect("the engine's state always has a board");
        state.position = prefix_length;
        match slot_rows {
            None => {
                board.clear();
                state.position_offset = 0;
            }
            Some(slot_rows) => {
                board.write(self.model, self.kernels, self.stream, &state.rope_table, slot_rows, prefix_length)?;
                state.position_offset = 1;
            }
        }
        self.model.prefill(self.kernels, self.stream, state, &mut self.scratch, rest_ids)?;
        let logits = state.logits.to_host_vec(self.stream)?;
        Ok(self.answer_token_ids.map(|token_id| logits[token_id as usize]))
    }
}

fn token_ids(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let encoding = tokenizer.encode(text, false).map_err(|error| Error::Tokenizer(error.to_string()))?;
    Ok(encoding.get_ids().to_vec())
}
