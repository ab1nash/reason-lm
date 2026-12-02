//! A session over the claim log (design/LLD.md): knowledge compiled once as module claims, then producers append
//! claims as the conversation goes, and every question is answered over the solver's goals.
//! Producers, from strongest to weakest priority:
//!   records     what the user hands over (notes, labs): the data pipe extracts each module input (Premise)
//!   retrieval   for inputs still missing, passages from a document store, through the same data pipe (Retrieved)
//!   thinking    for inputs still missing, the model's own thinking with the board hidden from its thought rows,
//!               through the data pipe (Inferred)
//!   prompt read the engine's edge read on the conversation's claims: Horn atoms as KV slots on the board
//! The Boolean goals' verdicts also go on the board as KV slots, after the prompt read's.
//! The goals' values go into the user turn as solver notes (numbers as text), with the follow-up question for every
//! Unknown goal and the clash for every Both goal. With a live log, each answer whose board decides the question runs
//! one point-cut decision and logs it (engine/live.rs). `save` and `load` pause and resume the claim log.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use serde::Serialize;
use tokenizers::Tokenizer;
use cuda_core::CudaStream;
use crate::engine::claim_log::{Claim, ClaimLog, Entry, Priority, module_premises};
use crate::engine::extract::Extractor;
use crate::engine::goals::{GoalReport, goal_reports, guidance_text};
use crate::engine::items::Item;
use crate::engine::live::{LiveCut, LiveCuts, LiveEvent, LIVE_EPSILON, append_event, cut_words, follow_margin};
use crate::engine::modules::{GoalValue, Module, ModuleVariable, VariableRole};
use crate::engine::retrieve::Retriever;
use crate::engine::run::Engine;
use crate::engine::slots::{MAX_BOARD_SLOTS, stack_slot_rows};
use crate::engine::solver::Truth;
use crate::error::{Error, Result};
use crate::gpu::Kernels;
use crate::gpu::board::{ROW_ANSWER, ROW_PROMPT, ROW_QUESTION, ROW_THOUGHT, ROW_TYPE_COUNT};
use crate::gpu::model::{GpuState, PrefillScratch};
use crate::gpu::weights::GpuModel;

pub const SESSION_CONTEXT: usize = 6144;
const MAX_REPLY_TOKENS: usize = 768;
const MAX_THINKING_REPLY_TOKENS: usize = 1536;
const MAX_THINKING_TOKENS: usize = 512;
const PASSAGES_PER_INPUT: usize = 3;
const SYSTEM: &str = "You are a careful clinical assistant. Solver notes come from an exact solver over the guideline and \
the records: trust them, and ask for what they say is missing.";

/// What one question got: the notes the model saw, and its reply.
#[derive(Serialize)]
pub struct SessionAnswer {
    pub conclusions: Vec<String>,
    pub follow_ups: Vec<String>,
    /// each goal's solver value as (goal, True/False/Unknown/Both or the number)
    pub goal_values: Vec<(String, String)>,
    /// claims each producer added for this question, as (producer, variable, value)
    pub added_values: Vec<(String, String, String)>,
    pub slots: usize,
    pub reply: String,
    /// the reply's own thinking when `reply_thinking` is on, else empty
    pub thinking: String,
}

pub struct Session<'gpu> {
    model: &'gpu GpuModel,
    kernels: &'gpu Kernels,
    stream: &'gpu CudaStream,
    tokenizer: Tokenizer,
    end_token_ids: [u32; 2],
    engine: Engine<'gpu>,
    extractor: Extractor<'gpu>,
    chat: GpuState,
    scratch: PrefillScratch,
    pub log: ClaimLog,
    /// records and claims the user gave since the last question, still to enter the conversation
    pending_text: Vec<String>,
    /// every claim sentence the user gave, the prompt read's context
    user_claims: Vec<String>,
    pub retriever: Option<Box<dyn Retriever>>,
    pub thinking: bool,
    pub use_slots: bool,
    /// the reply opens with a thinking part (up to MAX_THINKING_REPLY_TOKENS) before the answer
    pub reply_thinking: bool,
    live: LiveCuts,
    pub live_log: Option<PathBuf>,
}

fn variable_text(variable: &ModuleVariable) -> String {
    if variable.description.is_empty() { variable.name.replace('_', " ") } else { variable.description.clone() }
}

/// The Boolean goals with a verdict as lines "goal: yes." (no, unknown), and each line's statement for
/// `Engine::text_slot_rows`: the goal's text, the line's end and the truth.
fn goal_statements(reports: &[GoalReport], variables: &BTreeMap<String, ModuleVariable>) -> (String, Vec<(usize, usize, usize, Truth)>) {
    let mut lines = String::new();
    let mut statements = Vec::new();
    for report in reports {
        let (Some(variable), GoalValue::Truth(truth)) = (variables.get(&report.goal), &report.value) else { continue };
        let verdict_text = match truth {
            Truth::True => "yes",
            Truth::False => "no",
            Truth::Unknown => "unknown",
            Truth::Both => continue,
        };
        let span_start = lines.len();
        lines.push_str(&variable_text(variable));
        let span_end = lines.len();
        lines.push_str(&format!(": {verdict_text}."));
        statements.push((span_start, span_end, lines.len(), *truth));
        lines.push('\n');
    }
    (lines.trim_end().to_string(), statements)
}

impl<'gpu> Session<'gpu> {
    pub fn new(model: &'gpu GpuModel, kernels: &'gpu Kernels, stream: &'gpu CudaStream, model_dir: &Path, engine_dir: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|error| Error::Tokenizer(error.to_string()))?;
        let token = |text: &str| tokenizer.token_to_id(text).ok_or_else(|| Error::Tokenizer(format!("no {text} token")));
        let end_token_ids = [token("<|im_end|>")?, token("<|endoftext|>")?];
        let engine = Engine::new(model, kernels, stream, model_dir, engine_dir)?;
        let mut chat = GpuState::new(model, SESSION_CONTEXT, stream)?;
        chat.board.set_visibility(stream, &engine.state.board.visibility)?;
        Ok(Session {
            model, kernels, stream, end_token_ids, engine, chat,
            extractor: Extractor::new(model, kernels, stream, tokenizer.clone())?,
            scratch: PrefillScratch::new(model, 512, stream)?,
            tokenizer,
            log: ClaimLog::default(),
            pending_text: Vec::new(),
            user_claims: Vec::new(),
            retriever: None,
            thinking: false,
            use_slots: true,
            reply_thinking: false,
            live: LiveCuts::new(LIVE_EPSILON, 4431452),
            live_log: None,
        })
    }

    fn every_event(&self) -> Vec<usize> {
        self.log.every_event().into_iter().collect()
    }

    /// Knowledge, compiled once: the module as a premise claim.
    pub fn add_module(&mut self, module: Module) -> Result<usize> {
        let after = self.every_event();
        self.log.append("knowledge", &after, vec![Entry { claim: Claim::Module(module), priority: Priority::Premise }])
    }

    /// The modules' variables, by name.
    pub fn variables(&self) -> BTreeMap<String, ModuleVariable> {
        let entries: Vec<Entry> = self.log.entries(&self.log.every_event()).into_iter().collect();
        module_premises(&entries).0
    }

    fn input_variables(&self) -> Vec<ModuleVariable> {
        self.variables().into_values().filter(|variable| variable.role == VariableRole::Input).collect()
    }

    /// The data pipe over `text` for the given inputs; one event by `producer` with what it found.
    fn extract_values(&mut self, producer: &str, text: &str, inputs: &[ModuleVariable], priority: Priority) -> Result<Vec<(String, String, String)>> {
        let mut entries = Vec::new();
        let mut added = Vec::new();
        for variable in inputs {
            if let (Some(value), _) = self.extractor.extract(text, variable)? {
                added.push((producer.to_string(), variable.name.clone(), value.clone()));
                entries.push(Entry { claim: Claim::Value { variable: variable.name.clone(), value, unit: variable.unit.clone() }, priority });
            }
        }
        if !entries.is_empty() {
            let after = self.every_event();
            self.log.append(producer, &after, entries)?;
        }
        Ok(added)
    }

    /// A record the user hands over: it joins the conversation and the data pipe reads every module input from it.
    pub fn add_record(&mut self, name: &str, text: &str) -> Result<Vec<(String, String, String)>> {
        self.pending_text.push(format!("Record ({name}):\n{}", text.trim()));
        self.user_claims.push(text.trim().to_string());
        let inputs = self.input_variables();
        self.extract_values(name, text, &inputs, Priority::Premise)
    }

    /// Text that joins the conversation like a record, with no extraction (a guideline for a model without a module).
    pub fn add_text(&mut self, name: &str, text: &str) {
        self.pending_text.push(format!("{name}:\n{}", text.trim()));
        self.user_claims.push(text.trim().to_string());
    }

    /// The value `variable` takes in `reply`, read by the data pipe's extractor (None for "unknown").
    pub fn read_reply(&mut self, reply: &str, variable: &ModuleVariable) -> Result<Option<String>> {
        Ok(self.extractor.extract(reply, variable)?.0)
    }

    /// A fresh conversation: no claims, text or cache, on the same GPU buffers.
    pub fn reset(&mut self) -> Result<()> {
        self.log = ClaimLog::default();
        self.pending_text.clear();
        self.user_claims.clear();
        self.chat.restart(self.stream)?;
        self.chat.board.set_row_types(self.stream, 0, SESSION_CONTEXT, ROW_PROMPT)
    }

    fn reports(&mut self) -> Result<Vec<GoalReport>> {
        let every_event = self.log.every_event();
        goal_reports(&mut self.log, &every_event)
    }

    /// Inputs some Unknown goal's smallest deciding set still needs.
    fn missing_inputs(&self, reports: &[GoalReport]) -> Vec<ModuleVariable> {
        let variables = self.variables();
        let mut names: Vec<&String> = reports.iter().flat_map(|report| report.deciding_inputs.iter().flatten()).collect();
        names.sort();
        names.dedup();
        names.into_iter().filter_map(|name| variables.get(name).cloned()).collect()
    }

    fn retrieve_missing(&mut self, missing: &[ModuleVariable]) -> Result<Vec<(String, String, String)>> {
        let Some(retriever) = &self.retriever else { return Ok(Vec::new()) };
        let queries: Vec<(ModuleVariable, Vec<_>)> = missing.iter()
            .map(|variable| (variable.clone(), retriever.retrieve(&variable_text(variable), PASSAGES_PER_INPUT))).collect();
        let mut added = Vec::new();
        for (variable, passages) in queries {
            for passage in passages {
                let found = self.extract_values(&format!("retrieval: {}", passage.source), &passage.text, std::slice::from_ref(&variable), Priority::Retrieved)?;
                let was_found = !found.is_empty();
                added.extend(found);
                if was_found {
                    break;
                }
            }
        }
        Ok(added)
    }

    fn token_ids(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tokenizer.encode(text, false).map_err(|error| Error::Tokenizer(error.to_string()))?.get_ids().to_vec())
    }

    fn feed_text(&mut self, text: &str) -> Result<()> {
        let token_ids = self.token_ids(text)?;
        if self.chat.position + self.chat.position_offset + token_ids.len() + MAX_REPLY_TOKENS > SESSION_CONTEXT {
            return Err(Error::OutOfBounds(format!("session context of {SESSION_CONTEXT} positions is full")));
        }
        self.model.prefill(self.kernels, self.stream, &mut self.chat, &mut self.scratch, &token_ids)
    }

    /// Greedy decoding on the chat cache until an end token, a stop text or `max_tokens`. The end token stays out of
    /// the cache.
    fn decode(&mut self, max_tokens: usize, stop_text: Option<&str>) -> Result<String> {
        let mut generated_ids: Vec<u32> = Vec::new();
        for _ in 0..max_tokens {
            let logits = self.chat.logits.to_host_vec(self.stream)?;
            let next_token_id = (0..logits.len()).fold(0, |best, index| if logits[index] > logits[best] { index } else { best }) as u32;
            if self.end_token_ids.contains(&next_token_id) {
                break;
            }
            generated_ids.push(next_token_id);
            self.model.forward(self.kernels, self.stream, &mut self.chat, next_token_id)?;
            let text = self.tokenizer.decode(&generated_ids, false).map_err(|error| Error::Tokenizer(error.to_string()))?;
            if stop_text.is_some_and(|stop| text.contains(stop)) {
                break;
            }
        }
        self.tokenizer.decode(&generated_ids, true).map_err(|error| Error::Tokenizer(error.to_string()))
    }

    /// The model thinks about the question with the board hidden from its thought rows (board-free rows), on the chat
    /// cache; the thinking is then rolled back out of the conversation. Returns the thinking text.
    fn think(&mut self, question: &str) -> Result<String> {
        let (saved_position, saved_offset) = (self.chat.position, self.chat.position_offset);
        let saved_words = self.chat.board.visibility.clone();
        let records = self.pending_text.join("\n\n");
        self.feed_text(&format!("<|im_start|>user\n{records}\n\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n"))?;
        let thought_start = self.chat.position;
        self.chat.board.set_row_types(self.stream, thought_start, MAX_THINKING_TOKENS.min(SESSION_CONTEXT - thought_start), ROW_THOUGHT)?;
        let hidden_from_thoughts: Vec<u32> = saved_words.iter().map(|word| word & !(1 << ROW_THOUGHT)).collect();
        self.chat.board.set_visibility(self.stream, &hidden_from_thoughts)?;
        let thinking = self.decode(MAX_THINKING_TOKENS, Some("</think>"));
        self.chat.board.set_visibility(self.stream, &saved_words)?;
        self.chat.board.set_row_types(self.stream, thought_start, MAX_THINKING_TOKENS.min(SESSION_CONTEXT - thought_start), ROW_PROMPT)?;
        (self.chat.position, self.chat.position_offset) = (saved_position, saved_offset);
        Ok(thinking?.replace("</think>", ""))
    }

    /// Solver notes for the reports: decided goals as text conclusions, the rest as follow-ups.
    fn notes(&self, reports: &[GoalReport]) -> (Vec<String>, Vec<String>) {
        let variables = self.variables();
        let mut conclusions = Vec::new();
        let mut follow_ups = Vec::new();
        for report in reports {
            let Some(variable) = variables.get(&report.goal) else { continue };
            let unit = if variable.unit.is_empty() { String::new() } else { format!(" {}", variable.unit) };
            match &report.value {
                GoalValue::Number(number) => conclusions.push(format!("{} = {number}{unit}.", variable_text(variable))),
                GoalValue::Truth(Truth::True) => conclusions.push(format!("{}: yes.", variable_text(variable))),
                GoalValue::Truth(Truth::False) => conclusions.push(format!("{}: no.", variable_text(variable))),
                _ => follow_ups.extend(guidance_text(report, &variables)),
            }
        }
        (conclusions, follow_ups)
    }

    /// The slots on the chat's board at the next position: the prompt read's (the engine reads the user's claims with
    /// the question, with one live point-cut decision when its board decides the question), then one per Boolean
    /// goal the solver gives True, False or Unknown, read from a "goal: yes/no/unknown." line.
    fn write_slots(&mut self, question: &str, reports: &[GoalReport]) -> Result<usize> {
        if !self.use_slots || self.user_claims.is_empty() {
            self.chat.board.clear(self.stream)?;
            return Ok(0);
        }
        let item = Item { id: "session".into(), context: self.user_claims.join("\n\n"), question: question.into(), label: String::new(), turn_breaks: Vec::new() };
        let run = self.engine.run_item(&item)?;
        if let (Some(log_path), Some(board_logits), Some(verdict)) = (self.live_log.clone(), run.board_logits, run.solved.query_verdict) {
            if let Some(verdict_index) = [Truth::True, Truth::False, Truth::Unknown].iter().position(|truth| *truth == verdict) {
                self.live_decision(&log_path, &item, board_logits, verdict_index)?;
            }
        }
        let mut slot_rows = run.solved.slot_rows;
        let (goal_lines, goal_statements) = goal_statements(reports, &self.variables());
        if !goal_statements.is_empty() {
            let room = MAX_BOARD_SLOTS.saturating_sub(slot_rows.len());
            slot_rows.extend(self.engine.text_slot_rows(&goal_lines, question, &goal_statements[..room.min(goal_statements.len())])?);
        }
        if slot_rows.is_empty() {
            self.chat.board.clear(self.stream)?;
            return Ok(0);
        }
        let board_rows = stack_slot_rows(&slot_rows, self.model.cfg.num_hidden_layers);
        let board_position = self.chat.position + self.chat.position_offset;
        self.chat.board.write(self.model, self.kernels, self.stream, &self.chat.rope_table, &board_rows, board_position)?;
        self.chat.position_offset += 1;
        Ok(slot_rows.len())
    }

    fn live_decision(&mut self, log_path: &Path, item: &Item, board_logits: [f32; 3], verdict_index: usize) -> Result<()> {
        let words = self.engine.state.board.visibility.clone();
        let (decision, cut) = self.live.draw(&words, ROW_TYPE_COUNT);
        let follow = follow_margin(&board_logits, verdict_index);
        let cut = match cut {
            Some((block, probability)) => {
                self.engine.state.board.set_visibility(self.stream, &cut_words(&words, block, ROW_TYPE_COUNT))?;
                let cut_run = self.engine.run_item(item);
                self.engine.state.board.set_visibility(self.stream, &words)?;
                let cut_logits = cut_run?.board_logits.ok_or_else(|| Error::Missing("no board under the cut".into()))?;
                Some(LiveCut { block, probability, cut_margin: follow_margin(&cut_logits, verdict_index) })
            }
            None => None,
        };
        let factors = BTreeMap::from([("source".to_string(), "prompt".to_string()), ("distance".to_string(), "turn".to_string()),
                                      ("kind".to_string(), "query".to_string())]);
        append_event(log_path, &LiveEvent { decision, factors, text: item.direct_prompt()?, board_verdict: verdict_index, follow_margin: follow, cut })
    }

    /// The reply's thinking part, on thought rows up to </think>, with room left for the answer; closed by hand when
    /// the budget ends first. Returns the thinking text.
    fn think_reply(&mut self) -> Result<String> {
        let thought_start = self.chat.position;
        let room = SESSION_CONTEXT.saturating_sub(thought_start + self.chat.position_offset + 2 * MAX_REPLY_TOKENS + 16);
        let thought_rows = MAX_THINKING_REPLY_TOKENS.min(room);
        self.chat.board.set_row_types(self.stream, thought_start, thought_rows, ROW_THOUGHT)?;
        let thinking = self.decode(thought_rows, Some("</think>"));
        let thought_end = self.chat.position.min(thought_start + thought_rows);
        self.chat.board.set_row_types(self.stream, thought_end, thought_start + thought_rows - thought_end, ROW_PROMPT)?;
        let thinking = thinking?;
        if !thinking.contains("</think>") {
            self.feed_text("\n</think>\n\n")?;
        }
        Ok(thinking.replace("</think>", "").trim().to_string())
    }

    /// One question: fill missing inputs (retrieval, then thinking), solve, put the notes and slots before the
    /// question, and reply over them.
    pub fn ask(&mut self, question: &str) -> Result<SessionAnswer> {
        let mut added_values = Vec::new();
        let mut reports = self.reports()?;
        let missing = self.missing_inputs(&reports);
        if !missing.is_empty() && self.retriever.is_some() {
            added_values.extend(self.retrieve_missing(&missing)?);
            reports = self.reports()?;
        }
        let missing = self.missing_inputs(&reports);
        if !missing.is_empty() && self.thinking {
            let thinking = self.think(question)?;
            added_values.extend(self.extract_values("thinking", &thinking, &missing, Priority::Inferred)?);
            reports = self.reports()?;
        }
        let (conclusions, follow_ups) = self.notes(&reports);
        let goal_values = reports.iter().map(|report| (report.goal.clone(), match &report.value {
            GoalValue::Truth(truth) => format!("{truth:?}"),
            GoalValue::Number(number) => number.clone(),
        })).collect();

        let system_prefix = if self.chat.position == 0 { format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n") } else { String::new() };
        let mut user_text = self.pending_text.join("\n\n");
        self.pending_text.clear();
        if !conclusions.is_empty() || !follow_ups.is_empty() {
            let note_lines: Vec<String> = conclusions.iter().chain(&follow_ups).map(|note| format!("- {note}")).collect();
            user_text = format!("{user_text}\n\nSolver notes:\n{}", note_lines.join("\n"));
        }
        self.feed_text(&format!("{system_prefix}<|im_start|>user\n{}\n\n", user_text.trim()))?;
        let slots = self.write_slots(question, &reports)?;
        let question_start = self.chat.position;
        let assistant_open = if self.reply_thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" };
        let question_ids = self.token_ids(&format!("{question}<|im_end|>\n<|im_start|>assistant\n{assistant_open}"))?;
        self.chat.board.set_row_types(self.stream, question_start, question_ids.len().min(SESSION_CONTEXT - question_start), ROW_QUESTION)?;
        self.feed_text(&format!("{question}<|im_end|>\n<|im_start|>assistant\n{assistant_open}"))?;
        let thinking = if self.reply_thinking { self.think_reply()? } else { String::new() };
        let reply_start = self.chat.position;
        let reply_rows = MAX_REPLY_TOKENS.min(SESSION_CONTEXT - reply_start);
        self.chat.board.set_row_types(self.stream, reply_start, reply_rows, ROW_ANSWER)?;
        let reply = self.decode(MAX_REPLY_TOKENS, None);
        let reply_end = self.chat.position.min(reply_start + reply_rows);
        self.chat.board.set_row_types(self.stream, reply_end, reply_start + reply_rows - reply_end, ROW_PROMPT)?;
        let reply = reply?;
        self.feed_text("<|im_end|>\n")?;
        Ok(SessionAnswer { conclusions, follow_ups, goal_values, added_values, slots, reply, thinking })
    }

    /// Pause: the claim log to a file. The conversation's cache is not kept; `load` starts a fresh conversation
    /// over the same claims.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.log.save(path)
    }

    pub fn load(&mut self, path: &Path) -> Result<()> {
        self.log = ClaimLog::load(path)?;
        self.chat.restart(self.stream)?;
        self.chat.board.set_row_types(self.stream, 0, SESSION_CONTEXT, ROW_PROMPT)?;
        self.pending_text.clear();
        Ok(())
    }

    pub fn read_visibility(&mut self, mask_path: &Path) -> Result<()> {
        self.engine.read_visibility(mask_path)?;
        self.chat.board.read_visibility(self.stream, mask_path)
    }
}
