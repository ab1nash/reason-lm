"""The Rust engine (engine_run) against the Python engine (items/kv_slot_engine.py): design/HLD.md §6 flow tests.

Python's per-item logits come from `python items/kv_slot_engine.py --pools dev-general,dev-general-deep`, written to
items/kv-slot-engine/<pool>.jsonl. Rust arms against Python arms: plain against "plain", query slot against
"read address, shared position", board against "read board, shared position". An arm that writes nothing keeps the
plain answer, as in Python. Qwen3-1.7B only; run it with nothing else on the GPU.
"""
import functools
import json
import math
import subprocess
import tempfile

import pytest

from conftest import GPU_FEATURE, LOADER_DIR, MODEL_DIR

ITEMS_DIR = LOADER_DIR.parent / "items"
VERDICTS = ["True", "False", "Unknown"]
POOL_ITEM_COUNT = 250
PYTHON_ARMS = {"plain": "plain", "query_slot": "read address, shared position", "board": "read board, shared position"}
ENGINE_ARMS = ["query_slot", "board"]
# Rust's BF16 prefill and HF's differ by ~0.45 logit (median), so answers closer than this may flip on either side;
# the plain model sits on such near-ties often (14 of 250 dev-general items flip, all within 0.81)
NEAR_TIE = 1.0
HARD_FLIP_SHARE = 0.01
ACCURACY_TOL = 0.01
DEEP_SOLVER_ACCURACY = 0.93

pytestmark = pytest.mark.skipif(MODEL_DIR.name != "qwen3-1.7b", reason="the edge read and the adapter are trained on Qwen3-1.7B")


@functools.cache
def engine_binary():
    subprocess.run(["cargo", "oxide", "build", "--arch", "sm_86", "--", "--release", "--features", GPU_FEATURE, "-j", "1", "--bin", "engine_run"],
                   cwd=LOADER_DIR, check=True)
    return LOADER_DIR / "target" / "release" / "engine_run"


def run_engine(items_path, limit):
    result = subprocess.run([str(engine_binary()), str(MODEL_DIR), "--engine-dir", str(ITEMS_DIR / "engine-rust"), "--items", str(items_path),
                             "--limit", str(limit)], capture_output=True, text=True, check=True)
    return [json.loads(line) for line in result.stdout.splitlines()]


@functools.cache
def pool_runs(pool_name):
    return run_engine(ITEMS_DIR / f"{pool_name}.jsonl", POOL_ITEM_COUNT)


def item_runs(items):
    """engine_run on hand-written items (id, context, question, label)."""
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as items_file:
        items_file.write("".join(json.dumps(item) + "\n" for item in items))
        items_file.flush()
        return run_engine(items_file.name, len(items))


def rust_logits(run, arm):
    return run[f"{arm}_logits"] or run["plain_logits"]


def debiased_answers(logits_by_id):
    """(answer, margin over the runner-up) per item after subtracting each verdict's mean logit over the pool
    (measure_gaps.debias_direct)."""
    for item_id, logits in logits_by_id.items():
        assert all(math.isfinite(logit) for logit in logits), f"{item_id}: non-finite logits {logits}"
    mean_logits = [sum(logits[verdict_index] for logits in logits_by_id.values()) / len(logits_by_id) for verdict_index in range(len(VERDICTS))]
    answers = {}
    for item_id, logits in logits_by_id.items():
        shifted = [logits[verdict_index] - mean_logits[verdict_index] for verdict_index in range(len(VERDICTS))]
        ranked = sorted(shifted, reverse=True)
        answers[item_id] = (VERDICTS[shifted.index(ranked[0])], ranked[0] - ranked[1])
    return answers


def raw_answer(logits):
    return VERDICTS[logits.index(max(logits))]


def accuracy(answers, labels):
    return sum(answers[item_id][0] == labels[item_id] for item_id in answers) / len(answers)


# ---------------------------------------------------------------- flow tests on hand-written items


def test_two_step_chain():
    (run,) = item_runs([{"id": "chain", "label": "True", "question": "Is Sam wug?",
                         "context": "Sam is fep. Sam is not dax if Sam is fep. Whenever Sam is not dax, Sam is wug."}])
    print(run)
    assert run["query_verdict"] == "True"
    assert run["slots"][0]["truth"] == "True"
    assert raw_answer(run["board_logits"]) == "True"


def test_affirming_the_consequent():
    (run,) = item_runs([{"id": "consequent", "label": "Unknown", "question": "Is Sam fep?",
                         "context": "Whenever Sam is fep, Sam is wug. Sam is wug."}])
    print(run)
    assert run["query_verdict"] == "Unknown"
    assert run["slots"][0]["truth"] == "Unknown"
    assert raw_answer(run["board_logits"]) == "Unknown"


def test_contradiction_writes_no_board():
    (run,) = item_runs([{"id": "contradiction", "label": "Unknown", "question": "Is Sam wug?",
                         "context": "Sam is fep. Whenever Sam is fep, Sam is wug. Whenever Sam is fep, Sam is not wug."}])
    print(run)
    assert run["query_verdict"] == "Both"
    assert run["abstain"] == "both" and run["slots"] == [] and run["board_logits"] is None


def test_negated_question():
    (run,) = item_runs([{"id": "negated", "label": "False", "question": "Is Leo not vagiti?",
                         "context": "Leo is debuned. Whenever Leo is debuned, Leo is vagiti."}])
    print(run)
    assert run["query_verdict"] == "False"
    assert run["slots"][0]["truth"] == "True", "the slot carries the atom's truth, not the question's"
    assert raw_answer(run["board_logits"]) == "False"


# ---------------------------------------------------------------- flow tests on the pools


@pytest.mark.parametrize("pool_name", ["dev-general", "dev-general-deep"])
def test_dropped_statement_writes_no_unknown(pool_name):
    dropped_runs = [run for run in pool_runs(pool_name) if run["dropped"] > 0]
    for run in dropped_runs:
        assert all(slot["truth"] != "Unknown" for slot in run["slots"]), f"{run['id']}: Unknown slot after a dropped statement"
        if not run["slots"]:
            assert run["board_logits"] is None
    print(f"{pool_name}: {len(dropped_runs)} items with a dropped statement")


@pytest.mark.parametrize("pool_name", ["dev-general", "dev-general-deep"])
def test_pool_parity(pool_name):
    """Same answers as Python per arm, except on near-ties, and the engine arms' accuracy within ACCURACY_TOL.
    dev-general is the gate; dev-general-deep is printed (Python's board there is not capped at 15 slots)."""
    runs = pool_runs(pool_name)
    with open(ITEMS_DIR / "kv-slot-engine" / f"{pool_name}.jsonl") as python_file:
        python_records = {record["id"]: record for record in map(json.loads, python_file)}
    labels = {run["id"]: run["label"] for run in runs}
    print(f"\n{pool_name}: {len(runs)} items, {sum(run['board_overflow'] > 0 for run in runs)} with board overflow")
    failures = []
    for arm, python_arm in PYTHON_ARMS.items():
        rust_answers = debiased_answers({run["id"]: rust_logits(run, arm) for run in runs})
        python_answers = debiased_answers({item_id: python_records[item_id]["logits"][python_arm] for item_id in labels})
        flips = [item_id for item_id in labels if rust_answers[item_id][0] != python_answers[item_id][0]]
        hard_flips = [item_id for item_id in flips if python_answers[item_id][1] >= NEAR_TIE]
        rust_accuracy, python_accuracy = accuracy(rust_answers, labels), accuracy(python_answers, labels)
        print(f"  {arm:10s} rust {rust_accuracy:.3f}  python {python_accuracy:.3f}  flips {len(flips)}, beyond a near-tie {hard_flips}")
        if len(hard_flips) > HARD_FLIP_SHARE * len(labels) or (arm in ENGINE_ARMS and abs(rust_accuracy - python_accuracy) > ACCURACY_TOL):
            failures.append(arm)
    if pool_name == "dev-general":
        assert not failures, f"arms off Python: {failures}"


def test_deep_chains_solver():
    runs = pool_runs("dev-general-deep")
    solver_accuracy = sum(run["query_verdict"] == run["label"] for run in runs) / len(runs)
    print(f"dev-general-deep: z3 on the read program right on {solver_accuracy:.3f}")
    assert solver_accuracy >= DEEP_SOLVER_ACCURACY
