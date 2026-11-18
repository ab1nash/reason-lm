"""Rust engine (engine_run) vs the Python engine (items/engine_*.py) on the same prompts.

Read stage, assembly and solver, write back, and the end-to-end score. Qwen3-1.7B only, GPU prefill
(BF16 GEMM inputs). Rust runs first and exits before the reference loads, so the two models are never on
the GPU together. The write and end-to-end checks compare against saved Python results, without HF.
"""
import json
import subprocess
import sys

import pytest
import torch

from conftest import GPU_FEATURE, LOADER_DIR, MODEL_DIR

ITEMS_DIR = LOADER_DIR.parent / "items"
ITEM_COUNT = 3
CONFIDENCE_TOL = 1e-2
# messy reads (unseen wording) exercise dropped premises and programs that do not assemble
ASSEMBLY_ITEMS = "test-round-3.jsonl"
ASSEMBLY_ITEM_COUNT = 60
WRITE_ITEM_COUNT = 50
# python logits are BF16 (steps of 0.125 to 0.25 at these magnitudes)
LOGIT_TOL = 1.0
VERDICTS = ["True", "False", "Unknown"]

pytestmark = pytest.mark.skipif(MODEL_DIR.name != "qwen3-1.7b", reason="the engine probes are trained on Qwen3-1.7B")


def run_engine(items_name, item_count, *extra_flags):
    subprocess.run(["cargo", "oxide", "build", "--arch", "sm_86", "--", "--release", "--features", GPU_FEATURE, "--bin", "engine_run"], cwd=LOADER_DIR, check=True)
    result = subprocess.run(
        [str(LOADER_DIR / "target" / "release" / "engine_run"), str(MODEL_DIR), "--engine-dir", str(ITEMS_DIR / "engine"),
         "--items", str(ITEMS_DIR / items_name), "--limit", str(item_count), *extra_flags],
        capture_output=True, text=True, check=True,
    )
    return [json.loads(line) for line in result.stdout.splitlines()]


@pytest.fixture(scope="module")
def rust_readings():
    return run_engine("dev.jsonl", ITEM_COUNT)


@pytest.fixture(scope="module")
def python_readings(rust_readings):
    sys.path.insert(0, str(ITEMS_DIR))
    import engine_probes
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).cuda().eval()
    probe_tables = {table_name: table.cuda() for table_name, table in load_file(ITEMS_DIR / "engine" / "probes.safetensors").items()}
    readings = []
    for item in engine_probes.read_jsonl(ITEMS_DIR / "dev.jsonl")[:ITEM_COUNT]:
        text, token_ids, words = engine_probes.prompt_words(tokenizer, item)
        with torch.no_grad():
            hidden_states = model(torch.tensor([token_ids]).cuda(), output_hidden_states=True, logits_to_keep=1).hidden_states
        tag_inputs, identity_rows = engine_probes.word_rows(
            hidden_states[engine_probes.READ_LAYER + 1][0].float(), hidden_states[engine_probes.IDENTITY_LAYER + 1][0].float(), 0, words)
        tag_confidences, tags = torch.softmax(tag_inputs @ probe_tables["tag_weights"].T + probe_tables["tag_bias"], dim=-1).max(dim=-1)
        identities, _ = engine_probes.assign_identities(identity_rows @ probe_tables["identity_projection"].T, tags.tolist(), probe_tables["identity_bias"])
        readings.append({
            "id": item["id"], "token_ids": token_ids,
            "tags": [engine_probes.TAGS[tag] for tag in tags.tolist()], "tag_confidences": tag_confidences.tolist(), "identities": identities,
        })
    del model, probe_tables, hidden_states
    torch.cuda.empty_cache() # later Rust runs need the GPU
    return readings


def test_read_matches_python(rust_readings, python_readings):
    assert len(rust_readings) == len(python_readings) == ITEM_COUNT
    for item_index in range(ITEM_COUNT):
        rust_reading, python_reading = rust_readings[item_index], python_readings[item_index]
        assert rust_reading["token_ids"] == python_reading["token_ids"], f"{python_reading['id']}: token ids"
        rust_words = rust_reading["words"]
        assert len(rust_words) == len(python_reading["tags"]), f"{python_reading['id']}: word count"
        assert [word["tag"] for word in rust_words] == python_reading["tags"], f"{python_reading['id']}: tags"
        assert [word["identity"] for word in rust_words] == python_reading["identities"], f"{python_reading['id']}: identities"
        worst_confidence_diff = max(abs(rust_words[word_index]["tag_confidence"] - python_reading["tag_confidences"][word_index]) for word_index in range(len(rust_words)))
        print(f"{python_reading['id']}: {len(rust_words)} words, worst tag confidence diff {worst_confidence_diff:.2e}")
        assert worst_confidence_diff <= CONFIDENCE_TOL


def test_assembly_and_solver_match_python():
    """Rust assembly and z3 vs engine_pipeline.assemble / solve on the same read words (partial programs)."""
    sys.path.insert(0, str(ITEMS_DIR))
    import engine_pipeline

    rust_records = run_engine(ASSEMBLY_ITEMS, ASSEMBLY_ITEM_COUNT, "--partial")
    outcomes = {"not assembled": 0, "dropped premises": 0, "Unclear": 0}
    for rust_record in rust_records:
        words = [
            {"text": word["text"], "tag": word["tag"], "identity": word["identity"],
             "confidence": min(word["tag_confidence"], word["identity_confidence"])}
            for word in rust_record["words"]
        ]
        program = engine_pipeline.assemble(words, partial=True)
        rust_decision = rust_record["decision"]
        assert (program is None) == (rust_decision is None), f"{rust_record['id']}: assembled in one only"
        if program is None:
            outcomes["not assembled"] += 1
            continue
        signature = [statement for statement in engine_pipeline.program_signature(program) if statement != "split atoms"]
        assert sorted(rust_decision["statements"]) == signature, f"{rust_record['id']}: programs differ"
        assert rust_decision["dropped"] == program["dropped"], f"{rust_record['id']}: dropped"
        query_statement = len(program["statements"]) - 1
        query_atom = program["statements"][query_statement][1]
        verdict = engine_pipeline.solve(program, [query_atom])[query_atom]
        assert rust_decision["truth"] == verdict["truth"], f"{rust_record['id']}: truth"
        assert rust_decision["rests_on"] == verdict["rests_on"], f"{rust_record['id']}: rests on"
        assert rust_decision["unclear"] == (verdict["truth"] == "Unknown" and program["dropped"] > 0), f"{rust_record['id']}: unclear"
        confidence = min(program["confidences"][statement] for statement in verdict["rests_on"] + [query_statement])
        assert abs(rust_decision["confidence"] - confidence) <= 1e-6, f"{rust_record['id']}: confidence"
        outcomes["dropped premises"] += program["dropped"] > 0
        outcomes["Unclear"] += rust_decision["unclear"]
    print(f"{len(rust_records)} items: {outcomes}")


def test_write_matches_python():
    """Gold verdict written on the tail vs engine_write.py (write-tail-results.json, dev)."""
    python_results = json.load(open(ITEMS_DIR / "engine" / "write-tail-results.json"))
    rust_records = run_engine("dev.jsonl", WRITE_ITEM_COUNT, "--write", "gold")
    worst_diff = {"off": 0.0, "on": 0.0}
    same_prediction = {"off": 0, "on": 0}
    for rust_record in rust_records:
        for condition in worst_diff:
            rust_logits = rust_record[f"{condition}_logits"]
            python_logits = python_results[f"dev/{condition}"][rust_record["id"]]["logits"]
            worst_diff[condition] = max(worst_diff[condition], max(abs(rust_logits[index] - python_logits[index]) for index in range(len(VERDICTS))))
            same_prediction[condition] += rust_logits.index(max(rust_logits)) == python_logits.index(max(python_logits))
    print(f"{len(rust_records)} items: worst logit diff {worst_diff}, same prediction {same_prediction}")
    assert len(rust_records) == WRITE_ITEM_COUNT
    assert max(worst_diff.values()) <= LOGIT_TOL
    assert same_prediction["on"] == WRITE_ITEM_COUNT


def end_to_end_flags(items, off_logits, decisions, on_logits, threshold):
    """engine_pipeline.end_to_end_flags on saved logits."""
    sys.path.insert(0, str(ITEMS_DIR))
    import measure_gaps

    records = {}
    for item in items:
        written = item["id"] in on_logits and decisions[item["id"]]["confidence"] >= threshold
        records[item["id"]] = {"logits": on_logits[item["id"]] if written else off_logits[item["id"]]}
    debiased = measure_gaps.debias_direct(records)
    return {item["id"]: debiased[item["id"]]["prediction"] == item["label"] for item in items}


@pytest.mark.parametrize("split", ["dev", "test-round-3"])
def test_end_to_end_matches_python(split):
    """Full engine (partial programs) vs engine_pipeline.py (pipeline-partial-results.json), Python's threshold.

    test-round-3 is already scored; it is here only as messy reads for code equivalence.
    """
    python_results = json.load(open(ITEMS_DIR / "engine" / "pipeline-partial-results.json"))
    items = [json.loads(line) for line in open(ITEMS_DIR / f"{split}.jsonl")]
    rust_records = {record["id"]: record for record in run_engine(f"{split}.jsonl", len(items), "--partial")}
    rust_decisions = {}
    for item_id, record in rust_records.items():
        decision = record["decision"]
        if decision is None:
            rust_decisions[item_id] = {"truth": None, "confidence": 0.0}
        else:
            rust_decisions[item_id] = {"truth": "Unclear" if decision["unclear"] else decision["truth"], "confidence": decision["confidence"]}
    python_split = python_results[split]
    python_decisions = python_split["decisions"]["pipeline"]
    threshold = python_results["threshold"]
    rust_flags = end_to_end_flags(
        items, {item_id: record["off_logits"] for item_id, record in rust_records.items()}, rust_decisions,
        {item_id: record["on_logits"] for item_id, record in rust_records.items() if record["on_logits"] is not None}, threshold)
    python_flags = end_to_end_flags(items, python_split["off_logits"], python_decisions, python_split["on_logits"]["pipeline"], threshold)
    same_truth = sum(rust_decisions[item["id"]]["truth"] == python_decisions[item["id"]]["truth"] for item in items)
    same_flag = sum(rust_flags[item["id"]] == python_flags[item["id"]] for item in items)
    rust_accuracy, python_accuracy = sum(rust_flags.values()) / len(items), sum(python_flags.values()) / len(items)
    print(f"{split}: {len(items)} items, threshold {threshold}: same truth {same_truth}, same end-to-end flag {same_flag}, "
          f"end to end rust {rust_accuracy:.3f} python {python_accuracy:.3f}")
    assert same_truth >= 0.97 * len(items)
    assert abs(rust_accuracy - python_accuracy) <= 0.02
