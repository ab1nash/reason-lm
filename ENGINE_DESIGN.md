# Engine design (running doc)

What the engine is right now, as built. `ENGINE_SPEC.md` is the plan and its reasoning; this file tracks the
state and gets edited as parts land. Experiments and numbers live in `README.md`.

Last updated 2026-11-18.

| Part | Python (`items/`) | Rust (`reason-lm/src/`) | Rust checked against Python |
|---|---|---|---|
| Model forward | HF | `gpu/` (Qwen3 via `--features qwen3`), `model.rs` (CPU) | yes, `sanity/test_forward.py` |
| Read: tags, identities | `engine_probes.py` | `engine/side_channel.rs`, `engine/probes.rs` | yes, 3 dev items |
| Side model (unsure words) | `engine_side.py` | `engine/side_model.rs`, `bin/side_run.rs` | yes, end to end on round 3 |
| Assembly | `engine_pipeline.assemble` | `engine/assembly.rs` | yes, 60 round-3 items |
| Solver | `engine_pipeline.solve` | `engine/solver.rs` | yes, same 60 |
| Write back | `engine_write.py` | `engine/write_back.rs`, kernel `prefill::write_tail_rows` | yes, gold verdicts on 50 dev items |
| End to end | `engine_pipeline.py` | `bin/engine_run.rs`, scored by `sanity/test_engine_run.py` | yes, dev and round 3 |

End to end, Python's threshold (0.0) and scoring, Rust vs Python:

| | Rust | Python | Same truth |
|---|---|---|---|
| dev, probe | 0.990 | 0.990 | 304 / 306 |
| round 3, probe | 0.405 | 0.407 | 906 / 918 |
| round 3, side model on unsure words | 0.598 | 0.598 | 903 / 918 |

## High level

```mermaid
flowchart LR
    prompt[item prompt] --> main[Qwen3-1.7B, frozen]
    main -- "rows after layer 11" --> tag[tag probe]
    main -- "rows after layer 2" --> identity[identity probe]
    tag -- "confidence < 0.95" --> side[side model, Qwen2.5-0.5B]
    side --> words
    tag --> words[tagged words with IDs]
    identity --> words
    words --> assembly
    assembly --> solver[z3]
    solver -- "query verdict, if confident" --> write[write back, layers 13-26]
    write --> main
```

- **Main model.** Qwen3-1.7B, frozen, non-thinking. Only the main model's activations are read and written.
- **Reading.** A word is closed when the next token has a different tokenizer word id. Its tag comes from the
  layer-11 row of its last token, and its identity key from the mean of its layer-2 rows. Identities are assigned
  greedily, left to right: join the closest earlier ID of the same kind above the threshold, or start a new one.
- **Side model.** It is a second opinion, used only on words where the probe's tag confidence is below 0.95.
  Identities are always the probe's. Today it is a trained head on Qwen2.5-0.5B rows (`engine_side.py`). Prompting
  it instead was measured and lost to the probe (README, section 11). The rewrite variant (the side model
  rewrites a sentence into seen wording) is parked: it comes close to the side agent outputting rules.
- **Assembly.** Every End closes a statement: a fact, a rule (`If` marks the condition, `Then` is optional), or
  the query, which ends the program. Partial mode drops premises that do not parse; the query must parse.
- **Solving.** z3 entailment per atom, each premise tracked. The query's confidence is the lowest statement
  confidence over the premises it rests on, plus the query. Unknown after a dropped premise is Unclear.
- **Writing.** Only the query verdict is written: True, False or Unknown, never Both or Unclear, and only when the
  confidence clears the dev threshold. At each write layer, the projections of the 22 tail rows onto a truth
  direction and a known direction are moved toward the verdict's targets. The tail is part of the prompt, so the
  write happens in prefill: the prompt up to the tail is read, the tail is prefilled plainly (engine-off logits),
  and after the decision the tail is prefilled again over the same KV positions with the write on.
- **Split.** Training in Python, inference in Rust. Python writes f32 tables, Rust loads them.
- **Pools.** Train and tune on `train*` and `dev`. `test-unseen` and `test-round-3` are already scored, so they are
  used only for checking that code matches. `test-round-4` is frozen and unread. `prompt-dev-*` are 100-item
  development pools in older held-out wordings.

## Low level: Rust

### `engine/`

```rust
// side_channel.rs
pub enum Tag { Const, Pred, Not, If, Then, Query, End, Nil }     // TAGS: probe output order
pub struct Word { first_token, last_token, read_row, identity_row, tag, tag_confidence,
                  identity: Option<usize>, identity_confidence }  // identity only for Const and Pred
SideChannel::push_token(position, word_id, read_row, identity_layer_row) -> Option<usize>  // closed word
SideChannel::tag_and_identify(word_index, &probes)
SideChannel::finish() -> Option<usize>

// assembly.rs
pub struct Atom { entity, predicate, entity_word, predicate_word }  // IDs, then first-mention word indices
pub struct Literal { atom, positive }
pub enum Statement { Fact(Literal), Rule { body: Literal, head: Literal }, Query(usize) }
pub struct Program { atoms, statements, statement_confidence, dropped }  // query is the last statement
pub fn assemble(words: &[Word], partial: bool) -> Option<Program>

// solver.rs
pub enum Truth { True, False, Unknown, Both }
pub struct Verdict { truth, rests_on: Vec<usize> }             // statement indices, sorted
pub struct QueryDecision { verdict, unclear: bool, confidence: f32 }
pub fn solve(program: &Program, atoms: &[usize]) -> Vec<Verdict>
pub fn decide_query(program: &Program) -> QueryDecision

// write_back.rs
pub struct WriteTables { .. }                                   // host f32, write-tail.*
pub fn verdict_index(truth: Truth) -> Option<u32>              // None for Both
pub struct GpuWriteTables { write_layers, tail_length, .. }     // device copies, silu(gates) on the host
pub struct WriteBack { tables: Rc<GpuWriteTables>, verdict: u32, tail_start: usize }

// side_model.rs (host)
pub fn echo_text(item: &Item) -> (String, usize)                // text, start of the second copy
pub struct SideTagHead { final_norm, weights, bias, eps }       // SideTagHead::tag(last-layer row) -> (Tag, f32)
pub struct SideWord { field: Option<Field>, end: Option<usize>, text, tag, confidence }

// items.rs
pub enum Field { Context, Question }
Item::field_spans(text, search_from) -> FieldSpans              // FieldSpans::word_field(start, end) -> Option<(Field, usize)>
```

`SideChannel::tag_and_identify` is `tag`, then `identify`. With side words, `engine_run` swaps in the side tag
between the two, so the identity sees the final tag. Words of the main prompt and the echo match by
`(field, end in the field)`.

Word confidence is `min(tag_confidence, identity_confidence)`, and a statement's confidence is the lowest over its
words. In partial mode, a dropped premise has no statement index.

### `gpu/` for Qwen3

The kernels are compiled for one head shape: `HEAD_DIM` and `GROUP_SIZE` are 64 and 7 by default (Qwen2.5-0.5B),
and 128 and 2 with `--features qwen3`. `GpuModel::upload` rejects a config that does not match.

| Path | Per layer, Qwen3 | Used by |
|---|---|---|
| Single-stream decode (`enqueue_token`, graph-capturable) | `norm_linear` (qkv) -> `qk_norm_rows` -> `rope_kv_batch` (one row) -> `attention_partial` / `attention_combine` -> `linear_residual` -> `norm_gate_up_silu` -> `linear_residual` | chat, `dump` |
| Prefill (`prefill_layers`) | `rmsnorm_rows_bf16` -> `gemm_mma` -> `qk_norm_rows` -> `rope_kv_rows` -> `attention_prefill` (FlashAttention-2, 2 x 16 KB shared K and V tiles) -> GEMMs, then `write_tail_rows` after a write layer | `engine_run`, `side_run` |
| Batch decode (`enqueue_batch_step`) | cuBLASLt GEMMs, `qk_norm_rows` -> `rope_kv_batch` -> split-KV attention | evals |

- **QK-norm.** `qk_norm_rows` runs in place on the f32 qkv rows, one warp per (row, q or k head). Qwen3 has no qkv
  bias, so its bias buffer is zeros.
- **Probes.** `layer_outputs: Option<Vec<Vec<f32>>>` on `GpuState` (one row per layer) and on `PrefillScratch`
  (`[max_prompt, hidden]` per layer, last chunk only). Copying them syncs the stream, so never set them while
  capturing a graph.
- **Write back.** `write_back: Option<WriteBack>` on `PrefillScratch`, applied after each write layer. One
  block per chunk row; rows outside the tail exit. Per row, the truth correction, then the known one.
- **Side model.** Its head shape is Qwen2.5-0.5B's, so `side_run` is built without `--features qwen3`.
  `GpuModel::upload_with_overrides` takes the fine-tuned layers (F32, rounded to BF16 as the autocast did) from
  `side.safetensors`, named `backbone.X` for the checkpoint's `model.X`, and fails if one goes unused.
- **Memory.** Qwen3's KV cache is about 112 KB per token (28 layers, 8 KV heads, 128 dims, K and V, BF16). A
  32-row batch at 512 positions is about 1.9 GB.

### Binaries

The two models never share a binary, so a run is two steps (round 3: 30 s, then 1 min 47 s):

```bash
target/release/side_run ../models/qwen2.5-0.5b-instruct --items ../items/test-round-3.jsonl > side.jsonl  # --features gpu
target/release/engine_run ../models/qwen3-1.7b --items ../items/test-round-3.jsonl --partial --side-words side.jsonl  # --features qwen3
```

- `side_run <side_model_dir> --items FILE [--side-dir ../items/engine-side] [--limit N]`: one prefill per item
  over the echo text, then the tag head on each second-copy word.
- `engine_run <model_dir> --items FILE [--engine-dir ../items/engine] [--probes-dir DIR] [--limit N] [--partial]
  [--write engine|gold] [--side-words FILE [--unsure-below 0.95]]`: the prompt up to the tail, then the tail, then
  assembly and the solver, then the tail again with the verdict written. `--write gold` writes the label instead,
  to check the write alone. The abstain threshold is left to scoring.

## Schemas

### Item (`items/*.jsonl`, written by `generate.py`)

| Field | Meaning |
|---|---|
| `id`, `form`, `label`, `depth` | `label`: True, False or Unknown; `form`: modus_ponens, modus_tollens, affirming_consequent, denying_antecedent |
| `context`, `question`, `turn_breaks` | prompt text; `turn_breaks` are character offsets where the context splits into turns |
| `atoms` | `[{entity, predicate}]`; an atom index is a position in this list |
| `facts` | `[{literal: [atom, positive], on_chain}]` |
| `rules` | `[{body: [atom, positive], head: [atom, positive], kind, on_chain}]` |
| `query`, `truth` | query atom index; `truth[atom]` is T, F or U from the generator's unit propagation |
| `mentions` | Pred spans: `{field, start, end, atom, role, polarity}`, offsets relative to the field |
| `marks` | every other tagged span: `{field, start, end, tag}` |

Gold tag of a word: the first mention or mark it overlaps, or Nil.

### Probe tables (`items/engine/`)

`probes.json`: `read_layer` 11, `identity_layer` 2, `tags` (order above), `key_size` 64,
`same_referent_threshold` 0.5, `tag_lookahead` 0 (Rust rejects anything else).

`probes.safetensors`, all F32:

| Table | Shape | Use |
|---|---|---|
| `tag_weights`, `tag_bias` | [8, 2048], [8] | softmax(W · rms_normalized(read row) + b) |
| `identity_projection` | [64, 2048] | key = P · rms_normalized(mean identity-layer row) |
| `identity_bias` | [1] | same referent = 1 / (1 + exp(‖key_a − key_b‖² − bias)) |

### Write tables (`items/engine/write-tail.*`)

`write-tail.json`: `write_layers` 13–26, `tail_length` 22, and `write_offsets` 0–21 (offsets into the tail).

`write-tail.safetensors`, all F32. The verdict index is True 0, False 1, Unknown 2.

| Table | Shape |
|---|---|
| `truth_directions`, `known_directions` | [14 layers, 22 offsets, 2048], unit vectors |
| `truth_targets`, `known_targets` | [14, 22, 3], the projection target per verdict |
| `truth_gates`, `known_gates` | [14] |

Per layer, offset and direction: `row += silu(gate) * (target[verdict] - row · direction) * direction`.

### Side model (`items/engine-side/`)

`side.json`: `side_model_dir`, `trained_layers` 4, `tags`, `key_size`, `train_items`, `epochs`, `learning_rate`,
`head_learning_rate`. `side.safetensors`: the trained top layers, the final norm and the heads. Words map to the
main prompt by `(field, end relative to the field)` (`engine_probes.word_fields`).

### `side_run` output, one line per item

```json
{"id": "19-884", "words": [{"field": "context", "end": 3, "text": "Ivo", "tag": "Const", "confidence": 0.99}]}
```

`field` is `context`, `question` or null, and `end` is in bytes from the field's start.

### `engine_run` output, one line per item

```json
{"id": "11-201", "token_ids": [...],
 "words": [{"text": "Leo", "tag": "Const", "tag_confidence": 0.99, "identity": 0, "identity_confidence": 1.0}],
 "decision": {"statements": ["not Leo vagiti -> not Leo debuned", "? Leo vagiti"], "dropped": 0,
              "truth": "True", "rests_on": [1, 3], "unclear": false, "confidence": 0.97},
 "written": "True", "off_logits": [31.6, 33.6, 28.1], "on_logits": [42.0, 34.2, 26.1]}
```

`decision` is null when the program does not assemble. `statements` use the same spelling as
`engine_pipeline.program_signature`, unsorted. Logits are for " True", " False", " Unknown" at "Answer:";
`written` and `on_logits` are null when nothing is written.

## Checks

| Check | Command |
|---|---|
| Qwen3 GPU vs HF, engine vs Python | `SANITY_MODEL_DIR=../models/qwen3-1.7b python -m pytest sanity -k "gpu or engine"` |
| Prefill and batch vs decode | `cargo oxide test --arch sm_86 -- --release --features qwen3 --test gpu_model` |
| Assembly and solver, worked examples | `cargo test --release --test engine` |

Known: three Qwen3 GPU sanity tests fail on tolerance only. The absolute tolerance is too tight for Qwen3's large
residual values, and the top-5 swap is a 0.004 tie in HF itself. Left as is.

## Next

1. A sanity test for the side model run (`side_run`, then `engine_run --side-words`, vs
   `pipeline-side-unsure-results.json`).
2. Back to research: identities (82% of round-3 items fully right) are now the limit, and one in seven
   written verdicts is wrong. The gold conditions (gold tags, gold ids, ...) stay in Python.
