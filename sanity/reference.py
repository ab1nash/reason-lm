"""Hugging Face float32 oracle. Produces the same record as the Rust `dump` binary."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_reference(model_dir, device):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
    return model, tokenizer


@torch.no_grad()
def reference_record(model, tokenizer, prompt, greedy_steps):
    device = next(model.parameters()).device
    token_ids = tokenizer(prompt).input_ids

    # hook the decoder layers: hidden_states[-1] in HF is after the final norm, hooks are not
    layer_outputs = []
    hooks = [
        layer.register_forward_hook(
            lambda module, inputs, output: layer_outputs.append(
                (output[0] if isinstance(output, tuple) else output)[0, -1].cpu().tolist()
            )
        )
        for layer in model.model.layers
    ]
    output = model(torch.tensor([token_ids], device=device), use_cache=True)
    for hook in hooks:
        hook.remove()

    prompt_logits = output.logits[0, -1]
    past_key_values = output.past_key_values

    # manual argmax loop: generate() would apply repetition_penalty from generation_config.json
    greedy_ids = []
    logits = prompt_logits
    for _ in range(greedy_steps):
        next_id = int(logits.argmax())
        greedy_ids.append(next_id)
        step = model(torch.tensor([[next_id]], device=device), past_key_values=past_key_values, use_cache=True)
        past_key_values = step.past_key_values
        logits = step.logits[0, -1]

    return {
        "token_ids": token_ids,
        "logits": prompt_logits.cpu().tolist(),
        "layer_outputs": layer_outputs,
        "greedy_ids": greedy_ids,
    }
