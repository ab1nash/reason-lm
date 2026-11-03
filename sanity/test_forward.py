"""Rust forward pass vs HF float32 oracle. One test per check."""
import numpy as np

from compare import assert_close, first_diverging_layer, first_diverging_step
from conftest import END_TOKEN_IDS, GAUGE_OFFSET, LAYER_TOL, LOGITS_TOL, tolerance_for


def test_token_ids(rust_record, reference_record):
    assert rust_record["token_ids"] == reference_record["token_ids"]


def test_top5_ids(rust_record, reference_record):
    rust_top5 = np.argsort(rust_record["logits"])[::-1][:5].tolist()
    reference_top5 = np.argsort(reference_record["logits"])[::-1][:5].tolist()
    assert rust_top5 == reference_top5


def test_logits_close(backend, rust_record, reference_record):
    assert_close("logits", rust_record["logits"], reference_record["logits"], **tolerance_for(backend, LOGITS_TOL))


def test_layer_outputs(backend, rust_record, reference_record):
    layer_index = first_diverging_layer(
        rust_record["layer_outputs"], reference_record["layer_outputs"], **tolerance_for(backend, LAYER_TOL)
    )
    assert layer_index is None, f"first diverging layer: {layer_index}"


def test_greedy_ids(backend, rust_record, reference_record):
    rust_ids, reference_ids = rust_record["greedy_ids"], reference_record["greedy_ids"]
    if backend == "gpu":
        compared_steps = next((step + 1 for step in range(len(reference_ids)) if reference_ids[step] in END_TOKEN_IDS), len(reference_ids))
        rust_ids, reference_ids = rust_ids[:compared_steps], reference_ids[:compared_steps]
    step = first_diverging_step(rust_ids, reference_ids)
    assert step is None, (
        f"first divergent greedy step {step}: "
        f"rust {rust_ids} vs reference {reference_ids}"
    )


def test_gauge(get_rust_record, backend, prompt_name, rust_record):
    shifted_record = get_rust_record(backend, prompt_name, GAUGE_OFFSET)
    assert_close("gauge logits", shifted_record["logits"], rust_record["logits"], **tolerance_for(backend, LOGITS_TOL))
