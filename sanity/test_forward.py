"""Rust forward pass vs HF float32 oracle. One test per check."""
import numpy as np

from compare import assert_close, first_diverging_layer, first_diverging_step
from conftest import GAUGE_OFFSET, LAYER_TOL, LOGITS_TOL


def test_token_ids(rust_record, reference_record):
    assert rust_record["token_ids"] == reference_record["token_ids"]


def test_top5_ids(rust_record, reference_record):
    rust_top5 = np.argsort(rust_record["logits"])[::-1][:5].tolist()
    reference_top5 = np.argsort(reference_record["logits"])[::-1][:5].tolist()
    assert rust_top5 == reference_top5


def test_logits_close(rust_record, reference_record):
    assert_close("logits", rust_record["logits"], reference_record["logits"], **LOGITS_TOL)


def test_layer_outputs(rust_record, reference_record):
    layer_index = first_diverging_layer(
        rust_record["layer_outputs"], reference_record["layer_outputs"], **LAYER_TOL
    )
    assert layer_index is None, f"first diverging layer: {layer_index}"


def test_greedy_ids(rust_record, reference_record):
    step = first_diverging_step(rust_record["greedy_ids"], reference_record["greedy_ids"])
    assert step is None, (
        f"first divergent greedy step {step}: "
        f"rust {rust_record['greedy_ids']} vs reference {reference_record['greedy_ids']}"
    )


def test_gauge(get_rust_record, backend, prompt_name, rust_record):
    shifted_record = get_rust_record(backend, prompt_name, GAUGE_OFFSET)
    assert_close("gauge logits", shifted_record["logits"], rust_record["logits"], **LOGITS_TOL)
