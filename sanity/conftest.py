"""Config and shared fixtures. To extend: add a backend to BACKENDS, a prompt to PROMPTS.

SANITY_MODEL_DIR picks another model. For Qwen3-1.7B the GPU binary is built with `--features qwen3`.
The reference records are computed first and the HF model freed, so Rust never shares the GPU with it.
"""
import functools
import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

LOADER_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("SANITY_MODEL_DIR", LOADER_DIR.parent / "models" / "qwen2.5-0.5b-instruct"))
GPU_FEATURE = "qwen3" if MODEL_DIR.name.startswith("qwen3") else "gpu"

BACKENDS = ["cpu", "gpu"]
PROMPTS = {
    "short": "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
    "long": (
        "<|im_start|>system\nYou are Qwen2. You are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nExplain in a few sentences why the sky looks blue during the day "
        "but turns red and orange at sunset. Mention how sunlight interacts with the "
        "atmosphere and which wavelengths are scattered the most.<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
}
GREEDY_STEPS = 20
GAUGE_OFFSET = 100  # RoPE index shift for the gauge check

# float32 compute on bf16 weights: expect ~1e-3 drift, not 1e-7
LOGITS_TOL = {"atol": 1e-3, "rtol": 1e-3}
LAYER_TOL = {"atol": 1e-3, "rtol": 1e-3}
# gpu keeps the KV cache in BF16: ~1e-2 drift, so looser tolerance and greedy is only
# compared up to the first end token (after it, near-tie logits flip on that noise)
GPU_TOL = {"atol": 0.3, "rtol": 2e-2}
END_TOKEN_IDS = {151643, 151645}


def tolerance_for(backend, cpu_tolerance):
    return GPU_TOL if backend == "gpu" else cpu_tolerance


@pytest.fixture(scope="session")
def dump_binary():
    subprocess.run(["cargo", "oxide", "build", "--arch", "sm_86", "--", "--release", "--features", GPU_FEATURE, "--bin", "dump"], cwd=LOADER_DIR, check=True)
    return LOADER_DIR / "target" / "release" / "dump"


@pytest.fixture(scope="session")
def reference_records():
    from reference import load_reference, reference_record

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_reference(MODEL_DIR, device)
    records = {prompt_name: reference_record(model, tokenizer, prompt, GREEDY_STEPS) for prompt_name, prompt in PROMPTS.items()}
    del model
    torch.cuda.empty_cache()
    return records


@pytest.fixture(scope="session")
def get_rust_record(dump_binary, reference_records):
    @functools.lru_cache(maxsize=None)
    def run(backend, prompt_name, position_offset=0):
        result = subprocess.run(
            [str(dump_binary), str(MODEL_DIR), "--backend", backend,
             "--prompt", PROMPTS[prompt_name], "--greedy-steps", str(GREEDY_STEPS),
             "--position-offset", str(position_offset)],
            capture_output=True, text=True, check=True,
        )
        return json.loads(result.stdout)

    return run


@pytest.fixture(params=BACKENDS)
def backend(request):
    return request.param


@pytest.fixture(params=list(PROMPTS))
def prompt_name(request):
    return request.param


@pytest.fixture
def rust_record(get_rust_record, backend, prompt_name):
    return get_rust_record(backend, prompt_name)


@pytest.fixture
def reference_record(reference_records, prompt_name):
    return reference_records[prompt_name]
