//! One item through the engine on the GPU (design/LLD.md §4.1): the prompt pass (the plain arm), the edge read and
//! z3 on the program, the slots, then the question again with the query slot and with the whole board.
//! The arms match `kv_slot_engine.py`: plain, "read address, solver verdict", "read board, shared position".
use crate::engine::edge_read::EdgeRead;
use crate::engine::items::Item;
use crate::engine::passes::PromptPass;
use crate::engine::slots::{AddressRows, MAX_BOARD_SLOTS, SlotAdapter, atom_features, plan_board, span_rows, stack_slot_rows};
use crate::engine::solver::{Abstain, Truth, board_atoms, solve_query};
use crate::engine::words::prompt_words;
use crate::error::{Error, Result};
use crate::gpu::Kernels;
use crate::gpu::board::{ROW_PROMPT, ROW_QUESTION};
use crate::gpu::model::{GpuState, PrefillScratch};
use crate::gpu::weights::GpuModel;
use cuda_core::CudaStream;
use serde::Serialize;
use std::path::Path;
use tokenizers::Tokenizer;

/// Longest prompt, what the prompt pass holds.
pub const MAX_PROMPT: usize = 1024;
/// Answer tokens " True", " False", " Unknown" (`measure_gaps.verdict_token_ids`), in this order in every logits array.
const VERDICT_TEXTS: [&str; 3] = ["True", "False", "Unknown"];

/// A slot written to the board.
#[derive(Serialize)]
pub struct SlotRecord { pub entity: usize, pub predicate: usize, pub truth: Truth }

/// The read, z3 and the slots of one prompt: what the board gets.
#[derive(Serialize, Default)]
pub struct Solved {
    /// z3 on the read program, None without a program
    pub query_verdict: Option<Truth>,
    pub dropped: usize,
    /// "no program", "no entity", "both" or "dropped": why no board was written
    pub abstain: Option<&'static str>,
    pub slots: Vec<SlotRecord>,
    pub board_overflow: usize,
    /// per slot, residual rows [layers, SLOT_ROWS, hidden], in the order of `slots`
    #[serde(skip)]
    pub slot_rows: Vec<Vec<f32>>,
    /// per slot, the adapter's input features, so a slot can be rewritten with another truth
    #[serde(skip)]
    pub slot_features: Vec<Vec<f32>>,
    /// the first slot is the question's atom
    #[serde(skip)]
    pub query_slot_first: bool,
}

/// One line of `engine_run` (design/LLD.md §5). Slot logits are None when nothing is written.
#[derive(Serialize)]
pub struct ItemRun {
    pub id: String,
    pub label: String,
    #[serde(flatten)]
    pub solved: Solved,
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
    pub(crate) model: &'gpu GpuModel,
    pub(crate) kernels: &'gpu Kernels,
    pub(crate) stream: &'gpu CudaStream,
    tokenizer: Tokenizer,
    edge_read: EdgeRead,
    pub(crate) adapter: SlotAdapter,
    answer_token_ids: [u32; 3],
    pub(crate) state: GpuState,
    pub(crate) scratch: PrefillScratch,
    pub(crate) pass: PromptPass,
}

impl<'gpu> Engine<'gpu> {
    /// `engine_dir` holds the exported read and adapter (`items/export_engine.py`), and the mask the adapter was trained
    /// under when there is one.
    pub fn new(model: &'gpu GpuModel, kernels: &'gpu Kernels, stream: &'gpu CudaStream, model_dir: &Path, engine_dir: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|error| Error::Tokenizer(error.to_string()))?;
        let mut answer_token_ids = [0; 3];
        for verdict_index in 0..VERDICT_TEXTS.len() {
            answer_token_ids[verdict_index] = token_ids(&tokenizer, &format!(" {}", VERDICT_TEXTS[verdict_index]))?[0];
        }
        let edge_read = EdgeRead::from_dir(engine_dir)?;
        if edge_read.read_layer + 1 >= model.cfg.num_hidden_layers {
            return Err(Error::OutOfBounds(format!("read layer {} has no layer after it to capture", edge_read.read_layer)));
        }
        let mut engine = Engine {
            model, kernels, stream, tokenizer, answer_token_ids,
            // plus the board's position
            state: GpuState::new(model, MAX_PROMPT + 1, stream)?,
            pass: PromptPass::new(model, edge_read.identity_layers(), MAX_PROMPT),
            edge_read,
            adapter: SlotAdapter::from_dir(engine_dir)?,
            scratch: PrefillScratch::new(model, MAX_PROMPT, stream)?,
        };
        if engine_dir.join("mask.json").exists() {
            engine.read_visibility(&engine_dir.join("mask.json"))?;
        }
        Ok(engine)
    }

    /// The prompt pass on the item's direct prompt (empty board: the read never sees one), the edge read, z3 and the
    /// slots. Leaves the prompt in the engine's cache and the plain model's logits after it.
    /// The board's visibility mask from a `mask.json` (`items/mask_select.py`); every board arm reads through it.
    pub fn read_visibility(&mut self, mask_path: &Path) -> Result<()> {
        self.state.board.read_visibility(self.stream, mask_path)
    }

    pub fn solve(&mut self, item: &Item) -> Result<Solved> {
        Ok(self.solve_prompt(item)?.0)
    }

    pub fn run_item(&mut self, item: &Item) -> Result<ItemRun> {
        let (solved, question_ids) = self.solve_prompt(item)?;
        let plain_logits = self.answer_logits()?;
        let prefix_length = self.pass.token_count - question_ids.len();
        let mut run = ItemRun { id: item.id.clone(), label: item.label.clone(), solved, plain_logits, query_slot_logits: None, board_logits: None };
        let slot_rows = &run.solved.slot_rows;
        if run.solved.query_slot_first {
            run.query_slot_logits = Some(self.boarded_question_logits(prefix_length, &question_ids, &slot_rows[0])?);
        }
        if !slot_rows.is_empty() {
            let board_rows = stack_slot_rows(slot_rows, self.model.cfg.num_hidden_layers);
            run.board_logits = Some(self.boarded_question_logits(prefix_length, &question_ids, &board_rows)?);
        }
        Ok(run)
    }

    /// `solve`, and the prompt's tokens from the question's first on: the board arms compute them again after the board.
    pub(crate) fn solve_prompt(&mut self, item: &Item) -> Result<(Solved, Vec<u32>)> {
        let (model, kernels, stream) = (self.model, self.kernels, self.stream);
        let prompt = item.direct_prompt()?;
        let encoding = self.tokenizer.encode(prompt.as_str(), false).map_err(|error| Error::Tokenizer(error.to_string()))?;
        let words = prompt_words(&encoding, &item.field_spans(&prompt, 0)?);
        self.pass.run(model, kernels, stream, &mut self.state, &mut self.scratch, encoding.get_ids())?;
        let reading = self.edge_read.read(&words, &self.pass);

        let question_start = prompt.find(&item.question).ok_or_else(|| Error::Missing(format!("item {}: question not in the prompt", item.id)))?;
        let offsets = encoding.get_offsets();
        let prefix_length = offsets.iter().position(|&(token_start, _)| token_start >= question_start).unwrap_or(offsets.len());
        if offsets.get(prefix_length).map(|&(token_start, _)| token_start) != Some(question_start) {
            return Err(Error::Tokenizer(format!("item {}: a token crosses into the question", item.id)));
        }
        let question_ids = encoding.get_ids()[prefix_length..].to_vec();

        let mut solved = Solved::default();
        let Some(program) = &reading.program else {
            solved.abstain = Some("no program");
            return Ok((solved, question_ids));
        };
        solved.query_verdict = Some(solve_query(program));
        solved.dropped = program.dropped;
        let atoms = match board_atoms(program) {
            Ok(atoms) => atoms,
            Err(abstain) => {
                solved.abstain = Some(abstain_text(abstain));
                return Ok((solved, question_ids));
            }
        };
        let plan = plan_board(program, &atoms, &words, &offsets[..prefix_length]);
        solved.board_overflow = plan.overflow;
        for (board_atom, rows) in &plan.slots {
            let features = atom_features(&self.pass, rows, model.cfg.hidden_size);
            solved.slot_rows.push(self.adapter.slot_rows(&features, board_atom.truth)?);
            solved.slot_features.push(features);
            solved.slots.push(SlotRecord { entity: board_atom.atom.entity, predicate: board_atom.atom.predicate, truth: board_atom.truth });
        }
        solved.query_slot_first = plan.slots.first().is_some_and(|(board_atom, _)| program.query.atom() == Some(board_atom.atom));
        Ok((solved, question_ids))
    }

    /// Answer-token logits of the question after the prefix in the cache, with `slot_rows` (layer-major) on the board
    /// at the position right after the prefix; the question starts one later. The question's rows are of row type
    /// question while they run, so the visibility mask reads them as the questions it was chosen on.
    pub(crate) fn boarded_question_logits(&mut self, prefix_length: usize, rest_ids: &[u32], slot_rows: &[f32]) -> Result<[f32; 3]> {
        let state = &mut self.state;
        state.board.write(self.model, self.kernels, self.stream, &state.rope_table, slot_rows, prefix_length)?;
        state.position = prefix_length;
        state.position_offset = 1;
        state.board.set_row_types(self.stream, prefix_length, rest_ids.len(), ROW_QUESTION)?;
        let prefilled = self.model.prefill(self.kernels, self.stream, state, &mut self.scratch, rest_ids);
        state.board.set_row_types(self.stream, prefix_length, rest_ids.len(), ROW_PROMPT)?;
        prefilled?;
        self.answer_logits()
    }

    /// Slots for statements decided elsewhere (a module's goals), written as lines of `context`: each statement is a
    /// byte span of `context` (its own rows), the end of its line (closing and linked rows) and its truth. The
    /// features come from the direct prompt of `context` and `question`, as the edge read's slots do.
    pub fn text_slot_rows(&mut self, context: &str, question: &str, statements: &[(usize, usize, usize, Truth)]) -> Result<Vec<Vec<f32>>> {
        let item = Item { id: "statements".into(), context: context.into(), question: question.into(), label: String::new(), turn_breaks: Vec::new() };
        let prompt = item.direct_prompt()?;
        let context_start = prompt.find(context).ok_or_else(|| Error::Missing("statements: context not in the prompt".into()))?;
        let encoding = self.tokenizer.encode(prompt.as_str(), false).map_err(|error| Error::Tokenizer(error.to_string()))?;
        self.pass.run(self.model, self.kernels, self.stream, &mut self.state, &mut self.scratch, encoding.get_ids())?;
        let offsets = encoding.get_offsets();
        let mut slot_rows = Vec::new();
        for &(span_start, span_end, line_end, truth) in statements.iter().take(MAX_BOARD_SLOTS) {
            let closing: Vec<usize> = span_rows(offsets, context_start + line_end - 1, context_start + line_end).into_iter().last().into_iter().collect();
            let rows = AddressRows { own: span_rows(offsets, context_start + span_start, context_start + span_end), linked: closing.clone(), closing };
            if !rows.is_complete() {
                return Err(Error::Missing(format!("statements: no rows for bytes {span_start}..{line_end}")));
            }
            let features = atom_features(&self.pass, &rows, self.model.cfg.hidden_size);
            slot_rows.push(self.adapter.slot_rows(&features, truth)?);
        }
        Ok(slot_rows)
    }

    /// The answer tokens' logits after the last prefill.
    pub(crate) fn answer_logits(&self) -> Result<[f32; 3]> {
        let logits = self.state.logits.to_host_vec(self.stream)?;
        Ok(self.answer_token_ids.map(|token_id| logits[token_id as usize]))
    }
}

fn token_ids(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let encoding = tokenizer.encode(text, false).map_err(|error| Error::Tokenizer(error.to_string()))?;
    Ok(encoding.get_ids().to_vec())
}
