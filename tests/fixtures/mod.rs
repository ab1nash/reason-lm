#![allow(dead_code)]
// fixtures.jsonl of items/export_engine.py: the Python engine's outputs per item, the reference of every parity test
use reason_lm::engine::items::{Field, Item, read_items};
use reason_lm::engine::program::Program;
use reason_lm::engine::solver::Truth;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::PathBuf;

/// Hashes of the Python files the fixtures came from; the exported manifests carry the same as `source_sha256`.
#[derive(Deserialize)]
pub struct FixtureHeader { pub edge_read_sha256: String, pub adapter_sha256: String }

#[derive(Deserialize)]
pub struct FixtureWord {
    pub first_token: usize,
    pub last_token: usize,
    pub start: usize,
    pub end: usize,
    pub field: Option<Field>,
    /// "Pred", "Const" or "Other"; None outside both fields
    pub kind: Option<String>,
    /// 0 or 1 in the context, None elsewhere
    pub boundary: Option<u8>,
}

/// One join-or-new decision of `edge_read.attention_ids`: best summed score over earlier IDs, None for the first word.
#[derive(Deserialize)]
pub struct FixtureDecision { pub word: usize, pub kind: String, pub best_score: Option<f32>, pub id: usize }

/// A board slot: the atom, its truth letter ("T", "F" or "U") and its address rows in the prefix tokens.
#[derive(Deserialize)]
pub struct FixtureSlot {
    pub entity: usize,
    pub predicate: usize,
    pub truth: String,
    pub own_rows: Vec<usize>,
    pub closing_rows: Vec<usize>,
    pub linked_rows: Vec<usize>,
}

/// The query slot at layers 0, 13 and 27 only: features [3 layers, 3 kinds, hidden], rows [3 layers, 2, hidden].
#[derive(Deserialize)]
pub struct FixtureQuerySlot { pub features: Vec<Vec<Vec<f32>>>, pub rows: Vec<Vec<Vec<f32>>> }

pub const QUERY_SLOT_LAYERS: [usize; 3] = [0, 13, 27];

/// Logits of the answer tokens (True, False, Unknown) per arm; an arm is None when nothing was written.
#[derive(Deserialize)]
pub struct FixtureLogits { pub plain: Vec<f32>, pub query_slot: Option<Vec<f32>>, pub board: Option<Vec<f32>> }

#[derive(Deserialize)]
pub struct FixtureItem {
    pub id: String,
    pub pool: String,
    pub token_ids: Vec<u32>,
    pub prefix_ids: Vec<u32>,
    pub rest_ids: Vec<u32>,
    pub words: Vec<FixtureWord>,
    pub identity_decisions: Vec<FixtureDecision>,
    pub program: Option<Program>,
    pub atom_truths: Option<Vec<(usize, usize, Truth)>>,
    pub query_verdict: Option<Truth>,
    pub query_slot_truth: Option<String>,
    pub board: Vec<FixtureSlot>,
    pub query_slot: Option<FixtureQuerySlot>,
    pub logits: FixtureLogits,
}

/// The repository root (items/, models/).
pub fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// `items/engine-rust`, or the repository-relative ENGINE_DIR (another export, e.g. one under a mask).
pub fn engine_dir() -> PathBuf {
    repo_root().join(std::env::var("ENGINE_DIR").unwrap_or("items/engine-rust".to_string()))
}

pub fn read_fixtures() -> (FixtureHeader, Vec<FixtureItem>) {
    let fixture_text = std::fs::read_to_string(engine_dir().join("fixtures.jsonl")).unwrap();
    let mut lines = fixture_text.lines().filter(|line| !line.trim().is_empty());
    let header = serde_json::from_str(lines.next().unwrap()).unwrap();
    (header, lines.map(|line| serde_json::from_str(line).unwrap()).collect())
}

/// Each fixture's item, by id, from items/<pool>.jsonl.
pub fn pool_items(fixtures: &[FixtureItem]) -> HashMap<String, Item> {
    let mut pools: HashMap<String, Vec<Item>> = HashMap::new();
    let mut items = HashMap::new();
    for fixture in fixtures {
        let pool = pools.entry(fixture.pool.clone())
            .or_insert_with(|| read_items(&repo_root().join(format!("items/{}.jsonl", fixture.pool))).unwrap());
        let item_index = pool.iter().position(|item| item.id == fixture.id).unwrap();
        items.insert(fixture.id.clone(), pool.swap_remove(item_index));
    }
    items
}
