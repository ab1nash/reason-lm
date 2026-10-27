"""Comparison helpers shared by all sanity tests."""
import numpy as np


def close_mask(got, want, atol, rtol):
    got, want = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    assert got.shape == want.shape, f"shape {got.shape} vs {want.shape}"
    return np.abs(got - want) <= atol + rtol * np.abs(want)


def assert_close(label, got, want, atol, rtol):
    ok = close_mask(got, want, atol, rtol)
    got, want = np.asarray(got, dtype=np.float64).ravel(), np.asarray(want, dtype=np.float64).ravel()
    max_diff = float(np.abs(got - want).max())
    max_rel_diff = float((np.abs(got - want) / np.maximum(np.abs(want), 1e-12)).max())
    print(f"{label}: max abs diff {max_diff:.3e}, max rel diff {max_rel_diff:.3e} (atol {atol}, rtol {rtol})")
    if ok.all():
        return
    first_bad = int(np.argmin(ok.ravel()))
    raise AssertionError(
        f"{label}: {int((~ok).sum())}/{ok.size} bad, max abs diff {max_diff:.3e}, "
        f"first bad [{first_bad}]: got {got[first_bad]}, want {want[first_bad]}"
    )


def first_diverging_layer(got_layers, want_layers, atol, rtol):
    """Index of the first layer that is out of tolerance, or None."""
    assert len(got_layers) == len(want_layers), "layer count"
    layer_diffs = [
        float(np.abs(np.asarray(got_layers[i]) - np.asarray(want_layers[i])).max())
        for i in range(len(got_layers))
    ]
    worst_layer = int(np.argmax(layer_diffs))
    print(f"layer_outputs: max abs diff per layer, worst layer {worst_layer} = {layer_diffs[worst_layer]:.3e}")
    # print("  per layer: " + " ".join(f"{diff:.1e}" for diff in layer_diffs))
    for layer_index in range(len(got_layers)):
        if not close_mask(got_layers[layer_index], want_layers[layer_index], atol, rtol).all():
            return layer_index
    return None


def first_diverging_step(got_ids, want_ids):
    for step in range(min(len(got_ids), len(want_ids))):
        if got_ids[step] != want_ids[step]:
            return step
    return None if len(got_ids) == len(want_ids) else min(len(got_ids), len(want_ids))
