#[cfg(feature = "gpu")]
mod common;
mod fixtures;

use fixtures::*;
use reason_lm::engine::slots::{AddressRows, SlotAdapter, address_rows, plan_board};
use reason_lm::engine::solver::{Truth, board_atoms};
use reason_lm::engine::words::prompt_words;
use tokenizers::Tokenizer;

fn truth_of_letter(letter: &str) -> Truth {
    match letter {
        "T" => Truth::True,
        "F" => Truth::False,
        "U" => Truth::Unknown,
        other => panic!("truth letter {other}"),
    }
}

fn truth_letter(truth: Truth) -> &'static str {
    match truth {
        Truth::True => "T",
        Truth::False => "F",
        Truth::Unknown => "U",
        Truth::Both => panic!("a Both atom on the board"),
    }
}

/// Largest difference over the largest magnitude of `want`.
fn relative_difference(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let largest = want.iter().fold(0.0f32, |largest, value| largest.max(value.abs()));
    (0..got.len()).fold(0.0f32, |worst, index| worst.max((got[index] - want[index]).abs())) / largest
}

#[test]
fn adapter_matches_fixture_rows() {
    let (header, fixtures) = read_fixtures();
    let adapter = SlotAdapter::from_dir(&engine_dir()).unwrap();
    assert_eq!(adapter.source_sha256, header.adapter_sha256);
    let (mut worst, mut checked) = (0.0f32, 0);
    for fixture in &fixtures {
        let Some(query_slot) = &fixture.query_slot else { continue };
        let truth = truth_of_letter(fixture.query_slot_truth.as_ref().unwrap());
        for layer_position in 0..QUERY_SLOT_LAYERS.len() {
            let layer_features: Vec<f32> = query_slot.features[layer_position].concat();
            let rows = adapter.layer_rows(QUERY_SLOT_LAYERS[layer_position], &layer_features, truth).unwrap();
            let difference = relative_difference(&rows, &query_slot.rows[layer_position].concat());
            assert!(difference < 1e-3, "{} layer {}: relative difference {difference}", fixture.id, QUERY_SLOT_LAYERS[layer_position]);
            worst = worst.max(difference);
            checked += 1;
        }
    }
    println!("adapter rows checked: {checked}, worst relative difference {worst:.2e}");
}

#[test]
fn address_rows_and_board_plan_match_fixtures() {
    let (_, fixtures) = read_fixtures();
    let items = pool_items(&fixtures);
    let tokenizer = Tokenizer::from_file(repo_root().join("models/qwen3-1.7b/tokenizer.json")).unwrap();
    let (mut slot_count, mut overflow_count) = (0, 0);
    for fixture in &fixtures {
        let item = &items[&fixture.id];
        let prompt = item.direct_prompt().unwrap();
        let words = prompt_words(&tokenizer.encode(prompt.as_str(), false).unwrap(), &item.field_spans(&prompt, 0).unwrap());
        let question_start = prompt.find(&item.question).unwrap();
        let prefix = tokenizer.encode(&prompt[..question_start], false).unwrap();
        let rest = tokenizer.encode(&prompt[question_start..], false).unwrap();
        assert_eq!(prefix.get_ids(), fixture.prefix_ids, "prefix ids of {}", fixture.id);
        assert_eq!(rest.get_ids(), fixture.rest_ids, "rest ids of {}", fixture.id);

        let Some(program) = &fixture.program else {
            assert!(fixture.board.is_empty(), "{}: board without a program", fixture.id);
            continue;
        };
        let atoms = board_atoms(program).unwrap_or_default();
        let plan = plan_board(program, &atoms, &words, prefix.get_offsets());
        let planned: Vec<(usize, usize, &str)> = plan.slots.iter()
            .map(|(board_atom, _)| (board_atom.atom.entity, board_atom.atom.predicate, truth_letter(board_atom.truth))).collect();
        let expected: Vec<(usize, usize, &str)> = fixture.board.iter().map(|slot| (slot.entity, slot.predicate, slot.truth.as_str())).collect();
        assert_eq!(planned, expected, "board atoms of {}", fixture.id);
        for slot_index in 0..plan.slots.len() {
            let slot = &fixture.board[slot_index];
            let wanted = AddressRows { own: slot.own_rows.clone(), closing: slot.closing_rows.clone(), linked: slot.linked_rows.clone() };
            assert_eq!(plan.slots[slot_index].1, wanted, "plan rows of slot {slot_index} of {}", fixture.id);
            let rows = address_rows(program, &words, prefix.get_offsets(), plan.slots[slot_index].0.atom);
            assert_eq!(rows, wanted, "address rows of slot {slot_index} of {}", fixture.id);
        }
        slot_count += plan.slots.len();
        overflow_count += plan.overflow;
    }
    println!("items {}, board slots checked {slot_count}, overflow {overflow_count}", fixtures.len());
}

/// The features of the query atom from the prompt pass on the GPU, against the Python ones (from the prefix alone).
#[cfg(feature = "gpu")]
#[test]
fn query_features_match_fixture() -> common::TestResult {
    use reason_lm::engine::edge_read::EdgeRead;
    use reason_lm::engine::passes::PromptPass;
    use reason_lm::engine::slots::atom_features;
    use reason_lm::gpu::model::{GpuState, PrefillScratch};
    use reason_lm::gpu::weights::GpuModel;

    let (_, fixtures) = read_fixtures();
    let (_cuda_context, stream, kernels) = common::gpu_setup()?;
    let model = GpuModel::upload(&repo_root().join("models/qwen3-1.7b"), &stream)?;
    let max_prompt = fixtures.iter().map(|fixture| fixture.token_ids.len()).max().unwrap();
    let mut scratch = PrefillScratch::new(&model, max_prompt, &stream)?;
    let mut state = GpuState::new(&model, max_prompt, &stream)?;
    let mut pass = PromptPass::new(&model, EdgeRead::from_dir(&engine_dir())?.identity_layers(), max_prompt);
    let hidden_size = model.cfg.hidden_size;
    let (mut worst_cosine, mut worst_embedding_difference, mut checked) = (1.0f32, 0.0f32, 0);
    for fixture in &fixtures {
        // the engine splits the prompt's tokens at the question: the prefix tokenized alone must be their start
        assert!(fixture.token_ids.starts_with(&fixture.prefix_ids), "{}: the prefix's tokens differ inside the prompt", fixture.id);
        let Some(query_slot) = &fixture.query_slot else { continue };
        let slot = &fixture.board[0];
        let rows = AddressRows { own: slot.own_rows.clone(), closing: slot.closing_rows.clone(), linked: slot.linked_rows.clone() };
        pass.run(&model, &kernels, &stream, &mut state, &mut scratch, &fixture.token_ids)?;
        let features = atom_features(&pass, &rows, hidden_size);
        for layer_position in 0..QUERY_SLOT_LAYERS.len() {
            let layer_index = QUERY_SLOT_LAYERS[layer_position];
            for kind in 0..3 {
                let got = &features[(layer_index * 3 + kind) * hidden_size..][..hidden_size];
                let want = &query_slot.features[layer_position][kind];
                let dot: f32 = (0..hidden_size).map(|index| got[index] * want[index]).sum();
                let norm = |values: &[f32]| values.iter().map(|value| value * value).sum::<f32>().sqrt();
                let cosine = dot / (norm(got) * norm(want));
                assert!(cosine >= 0.999, "{} layer {layer_index} kind {kind}: cosine {cosine}", fixture.id);
                worst_cosine = worst_cosine.min(cosine);
                if layer_index == 0 {
                    let difference = relative_difference(got, want);
                    assert!(difference < 1e-4, "{} embeddings kind {kind}: relative difference {difference}", fixture.id);
                    worst_embedding_difference = worst_embedding_difference.max(difference);
                }
                checked += 1;
            }
        }
    }
    println!("feature rows checked: {checked}, worst cosine {worst_cosine:.6}, worst embedding difference {worst_embedding_difference:.2e}");
    Ok(())
}
