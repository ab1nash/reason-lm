# The gold test

Status: draft, 2026-11-18. This is the low-level companion to [`../REASONING_ENGINE.md`](../REASONING_ENGINE.md). Code blocks are sketches, not compiled yet.

Qwen3-1.7B can use a conclusion when we hand it one, but it cannot work one out. Give it a short chain like "Sam is fep. Sam is not dax if Sam is fep. Whenever Sam is not dax, Sam is wug. Is Sam wug?" and on items like this it is barely above chance (0.42). Add the conclusions before the question ("Derived: Sam is not dax. Sam is wug.") and it gets 0.96. Two steps are enough to lose it. The reasoning engine is our attempt to do those steps for the model, inside its own activations instead of in text.

The engine has four parts. It reads the logic of the prompt off the model's residual stream, assembles that into a small logic program, solves the program, and writes the answer back into the stream where the model will look for it. Each part can fail on its own, and if we build the whole thing and it scores badly, we learn nothing about which part is to blame. So before anything else, we run the engine on items where we already know the right output of every part. That is the gold test.

The gold labels never enter the pipeline. They train the probes and the gates, and they score each stage as the item passes through. The one exception is the swap runs at the end, where we deliberately replace one stage's output with gold to see how many points that stage costs us. It is fine if every stage fails. What we want from this test is to know where things break.

## The setup

The model is Qwen3-1.7B, run frozen and non-thinking: 28 layers, a 2048-wide residual stream, 16 query heads over 8 KV heads. We read the logic after layer 11, about 42% of the way up, where the model has worked out what each word refers to but has not started on the logic. We write after layers 13 to 26. Layer 27 is left out because HF's last hidden state is already normed. Note that our `layer_outputs[i]` (the residual after layer `i`) is HF's `hidden_states[i + 1]`, which is an easy off-by-one to make when comparing the two.

The items come from `items/generate.py`, which we already use for every measurement so far. Probes and gates train on `items/train.jsonl` (3,060 items, chains of depth 1 to 3), thresholds are set on `items/dev.jsonl` (306 items, same depths), and the numbers we report come from `items/test.jsonl` (918 items, depth 4 to 12). Training on short chains and testing on long ones is the point: the engine should not care how long the chain is.

The prompt is exactly the one from the direct stage of `items/measure_gaps.py`, so our numbers line up with what we have measured already. That is the context, the question, and `Answer with exactly one word: True, False or Unknown.`, separated by blank lines, inside the HF chat template, followed by a forced `Answer:`. The answer is whichever of " True", " False" and " Unknown" has the highest debiased logit at the last token.

## What we build, and where

Training happens in Python, inference in Rust. Rust does have autograd libraries (burn, candle, tch-rs), but we already train against the frozen model in PyTorch (`items/write_back.py`), and hand-writing training loops in Rust would cost far more than it teaches us. Python produces a table file, Rust loads it and runs the engine.

There is one thing to do before Rust can run any of this: the engine only speaks Qwen2.5 today. `Config` rejects anything that is not qwen2, `Model::load` expects a single safetensors file while Qwen3 ships two shards, and Qwen3 applies an RMSNorm to every q and k head before RoPE (QK-norm) and drops the q, k, v biases. Python training does not need to wait for this port, but the Rust evaluation does.

On the Rust side the engine gets its own module, next to `gpu/`:

```
src/engine/
    mod.rs           pub mod lines only
    items.rs         serde types for the generator's jsonl; gold tags, IDs and program
    side_channel.rs  Tag, Word, SideChannel
    probes.rs        TagProbe, IdentityProbe (inference only, loaded from tables)
    assembly.rs      Program from the side channel
    solver.rs        z3 entailment, four-valued truth
    write_back.rs    LayerDirections, WriteBack
src/bin/gold_test.rs runs the pipeline on an item file, writes one JSON record per item
```

The existing code barely changes. `lib.rs` gains `pub mod engine;`. `State` and `GpuState` gain an opt-in `write_back: Option<WriteBack>`, the same pattern as `layer_outputs`. `error.rs` gains a `Solver(String)` variant, and `Cargo.toml` gains `z3`, which needs libz3 on the system (`apt install libz3-dev`).

On the Python side, in `items/` next to the scripts we already have: `generate.py --calibration` makes the one-step items the write directions are built from, `engine_probes.py` trains the probes, and `engine_write.py` builds the directions and trains the gates. They write `items/engine/probes.safetensors` and `items/engine/write-tail.safetensors` in f32 (targets are compared against projections, where BF16 rounding would show), each with a small JSON file of layer indices and thresholds.

## Following one prompt through the engine

Let's follow the prompt from the start of this doc:

> Sam is fep. Sam is not dax if Sam is fep. Whenever Sam is not dax, Sam is wug. Is Sam wug?

The real items use made-up words like these ("golif", "kinado", "seteba"), so the model's memory cannot supply the answer and only the logic can. The answer here is True: Sam is fep, so Sam is not dax, so Sam is wug. In the tables below, rows are mock 4-number rows; the real ones have 2048 numbers.

The whole engine fits in one loop over the prompt's tokens. Nothing is ever rewritten. The engine only appends: once the question is over, it decides what the answer is, and every token after that point gets the answer written into it on the way up.

```rust
for (position, &token_id) in token_ids.iter().enumerate() {
    model.forward(&mut state, token_id)?; // applies state.write_back, if set
    let layer_rows = state.layer_outputs.as_ref().unwrap();
    let (read_row, identity_layer_row) = (&layer_rows[probes.config.read_layer], &layer_rows[probes.config.identity_layer]);
    if let Some(closed_word) = side_channel.push_token(position, word_ids[position], read_row, identity_layer_row) {
        side_channel.tag_and_identify(closed_word, &probes);
        if side_channel.closes_query(closed_word) {
            let Some(program) = assemble(&side_channel) else { continue };
            let verdicts = solve_all(&program)?;
            state.write_back = build_write_back(&program, &verdicts, &tables, position + 1);
        }
    }
}
```

### Reading: from rows to tags and identities

The engine thinks in words, the model in tokens. "fep" is two tokens (" f" and "ep"), and only the second has seen the whole word, so a word's row is the row of its last token. The tokenizer already knows where words start and end (`Encoding::get_word_ids()`), so a word is closed as soon as the next token belongs to a different word.

When a word closes, the side channel records two things about it: what job it does in the logic (its tag), and what it refers to (its identity). Both are read off the word's row at layer 11 by small probes.

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tag { Const, Pred, Not, If, Then, Query, End, Nil }

pub struct Word {
    pub first_token: usize,
    pub last_token: usize,
    // residual after layer 11 at the word's last token, divided by its RMS
    pub read_row: Vec<f32>,
    // mean residual after layer 2 over the word's tokens, divided by its RMS
    pub identity_row: Vec<f32>,
    pub tag: Tag,
    pub tag_confidence: f32,
    // Const and Pred words only
    pub identity: Option<usize>,
    pub identity_confidence: f32,
}

pub struct SideChannel {
    pub words: Vec<Word>,
    entity_keys: Vec<Vec<f32>>,
    predicate_keys: Vec<Vec<f32>>,
}
```

These eight tags are the part of the full tag set (`REASONING_ENGINE.md`, section 4.2) that our generated items actually use. The tag probe is a plain softmax regression on the row: the most likely tag wins, and its probability becomes the confidence.

```rust
pub struct TagProbe {
    pub weights: Matrix, // 8 x hidden_size
    pub bias: Vec<f32>,
}
```

Identity is harder. Both mentions of "Sam" must get the same ID, and so must both mentions of "fep", but "fep" and "dax" must not. Language models are known to bind entities to their attributes with a kind of internal ID vector (Feng & Steinhardt 2024), so the identity probe projects a row to a short 64-number key and compares keys by distance: the chance that two words point to the same thing is `sigmoid(bias - |key_a - key_b|²)`. A new word is compared with every ID of its kind seen so far (names with names, properties with properties). If the best match is above 0.5, it joins that ID; otherwise it starts a new one, and its key becomes the key of that ID.

Our first try read identity from the same layer 11 row with a dot-product score, and it joined 39% of pairs of different made-up words. Earlier layers and a distance score fixed that. The identity probe now reads the mean row over the word's tokens after layer 2, where a made-up word is still mostly its spelling. That is all our items need, but it will not resolve "the capital of France" to Paris, which needs later layers.

```rust
pub struct IdentityProbe {
    pub projection: Matrix, // 64 x hidden_size
    pub bias: f32,
}
```

Both probes train in `engine_probes.py`: the tag probe with cross entropy, the identity probe with a logistic loss over every pair of names and every pair of properties in an item. Every row is divided by its RMS first, because the first token of the prompt (the attention sink) has a norm about 100 times the others. On the long test items, the tag probe gets every word right (expected with templated sentences), and the identity probe groups the IDs of 97.3% of items exactly right. The gold labels come straight from the item fields. Words inside a `mentions` span are `Pred`, entity names are `Const`, "If", "if" and "Whenever" are `If`, "then" is `Then`, "not" is `Not`, the "Is" that opens the question is `Query`, "." and "?" are `End`, and everything else, including the instruction and the chat template, is `Nil`. Gold IDs are the names and property words, numbered by first appearance.

We are not adding a reviewer in this test. In general a causal row can mislabel a word whose job depends on what comes after it, but every tag in our items can be read from the word and the words before it. If the tag errors turn out to cluster on words that need later context, the reviewer we would add is an echo pass: feed the prompt twice and read the tags off the second copy, which has seen all of the first (Springer et al. 2024). That is a separate read-only pass, so it adds nothing to the context the model answers from.

Here is our prompt after reading:

| Word | Mock row | Tag (confidence) | ID (confidence) |
| --- | --- | --- | --- |
| Sam | `[0.91, 0.05, -0.12, 0.02]` | `Const` (0.99) | entity 0, new |
| is | `[0.03, 0.10, 0.88, 0.01]` | `Nil` (0.97) | |
| fep | `[0.08, 0.84, 0.05, 0.03]` | `Pred` (0.95) | predicate 0, new |
| . | `[0.01, 0.02, 0.15, 0.00]` | `End` (0.99) | |
| Sam | `[0.89, 0.07, -0.10, 0.04]` | `Const` (0.99) | entity 0 (0.97) |
| is | `[0.04, 0.09, 0.86, 0.02]` | `Nil` (0.97) | |
| not | `[0.02, 0.05, 0.31, 0.92]` | `Not` (0.98) | |
| dax | `[0.10, 0.81, 0.07, 0.20]` | `Pred` (0.93) | predicate 1, new (0.91) |
| if | `[0.05, 0.03, 0.72, 0.10]` | `If` (0.96) | |
| Sam ... fep . | | as above | entity 0, predicate 0 (0.95) |
| Whenever ... wug . | | same pattern | "wug" is predicate 2, new (0.96) |
| Is | `[0.06, 0.04, 0.70, 0.05]` | `Query` (0.97) | |
| Sam | `[0.90, 0.06, -0.11, 0.03]` | `Const` (0.99) | entity 0 (0.98) |
| wug | `[0.09, 0.83, 0.04, 0.02]` | `Pred` (0.92) | predicate 2 (0.96) |
| ? | `[0.01, 0.03, 0.18, 0.01]` | `End` (0.99) | |

### Assembly: from tags to a program

Once the question mark closes, the side channel holds everything the solver needs, just not in a shape it can use. Assembly is plain code that turns the tagged words into the program the solver takes.

```rust
pub struct Atom { pub entity: usize, pub predicate: usize }
pub struct Literal { pub atom: usize, pub positive: bool }

pub enum Statement {
    Fact(Literal),
    Rule { body: Literal, head: Literal },
    Query(usize), // atom index
}

pub struct Program {
    pub atoms: Vec<Atom>,
    pub statements: Vec<Statement>,
    // lowest tag or ID confidence among the statement's words
    pub statement_confidence: Vec<f32>,
}

pub fn assemble(side_channel: &SideChannel) -> Option<Program>
```

The rules are few. Every `End` closes a statement. Inside a statement, a name, an optional `Not` and a property make a literal ("Sam is not dax"), and the pair of name ID and property ID is its atom. A statement with `Query` and one literal is the question. A statement with `If` and two literals is a rule, where the literal right after `If` is the condition and the other one the result. That one rule covers all three sentence shapes the generator uses: "If A, then B", "B if A" and "Whenever A, B". A statement with a single literal and neither tag is a fact. Anything else means the reading went wrong somewhere, so assembly gives up and the engine stays silent on that item.

Our prompt becomes:

```
atoms:  0 = Sam fep    1 = Sam dax    2 = Sam wug
0  Fact(+0)
1  Rule { body: +0, head: -1 }
2  Rule { body: -1, head: +2 }
3  Query(2)
statement_confidence: [0.95, 0.91, 0.92, 0.92]
```

### Solving

We are not writing our own solver. Logic-LM (Pan et al. 2023) pairs its formalizer with off-the-shelf solvers, and we take only that second half, with z3 as the backend. Each atom is a z3 `Bool`, and each fact and rule is asserted with its own tracker so we can later ask which statements an answer rested on.

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Truth { True, False, Unknown, Both }

pub struct Verdict {
    pub truth: Truth,
    pub rests_on: Vec<usize>, // statement indices
}

// one verdict per atom
pub fn solve_all(program: &Program) -> Result<Vec<Verdict>>
```

The premises prove something when the premises plus its opposite cannot all hold, which z3 reports as unsat. So for each atom we try both: if only the atom is proved it is True, if only its negation it is False, if neither it is Unknown, and if both, the premises contradict each other and it is Both. When something is proved, the unsat core tells us which statements the proof needed. When nothing is, the answer rests on everything we read, since any misread statement could have changed it.

Only the question's verdict gets written back. Its confidence is the lowest confidence among the statements it rests on, and if that falls below a threshold, the engine writes nothing. A Both verdict is not written either; it is counted, so we know how often the reading produces contradictions. We also keep the verdicts for every atom, and on the gold program we compare them with the item's own `truth` field from the generator's `propagate`. The generator uses unit propagation, which can miss things full entailment finds, so any disagreement gets reported rather than smoothed over.

For our prompt: the premises plus "Sam is not wug" cannot hold, while the premises plus "Sam is wug" can, so wug is True, resting on statements 0, 1 and 2. Their lowest confidence is 0.91, above a threshold of, say, 0.8, so the engine writes True.

### Writing it back

Now the engine has to tell the model, without text. The tokens after the question (the rest of the instruction, the chat template, and `Answer:`, about 25 tokens) get the verdict added into their rows at each write layer. The question mark is only known to be closed when the next token arrives, so writing starts two tokens after it.

What gets added is a correction, not a state. The model already has an opinion about the answer, and we can read that opinion off the row as a projection onto a direction. The engine moves the projection to where the model would put it if it had worked the answer out itself, and leaves everything else alone:

```
truth_delta = silu(truth_gate[layer]) * (truth_target[verdict] - row · truth_direction) * truth_direction
known_delta = silu(known_gate[layer]) * (known_target[verdict] - row · known_direction) * known_direction
```

Where the model already agrees with the verdict, the correction is close to zero and nothing changes. The gates go through a swish (`silu`), and since `silu(0) = 0`, gates at zero give back exactly the plain model, bit for bit. That turns "engine on versus off" into a clean A/B test, and it is one of the first things we check. This form is the ReFT intervention `h + Rᵀ(W h + b - R h)` (Wu et al. 2024), with `R` fixed to the model's own directions, the target fixed per verdict, and only the gates learned.

```rust
pub struct LayerDirections {
    pub truth_direction: Vec<f32>,
    pub known_direction: Vec<f32>,
    // indexed by Truth::True, False, Unknown
    pub truth_targets: [f32; 3],
    pub known_targets: [f32; 3],
    pub truth_gate: f32,
    pub known_gate: f32,
}

pub struct WriteBack {
    pub first_token: usize,
    pub verdict: Truth,
    pub write_layers: Vec<usize>,
    // indexed by tail offset, then write_index
    pub directions: Vec<Vec<LayerDirections>>,
}

impl WriteBack {
    pub fn apply(&self, layer_index: usize, position: usize, residual: &mut [f32]) {
        if position < self.first_token || position - self.first_token >= self.directions.len() {
            return;
        }
        let Some(write_index) = self.write_layers.iter().position(|&write_layer| write_layer == layer_index) else {
            return;
        };
        let layer_directions = &self.directions[position - self.first_token][write_index];
        let target_index = self.verdict as usize;
        add_correction(residual, &layer_directions.truth_direction, layer_directions.truth_targets[target_index], silu(layer_directions.truth_gate));
        add_correction(residual, &layer_directions.known_direction, layer_directions.known_targets[target_index], silu(layer_directions.known_gate));
    }
}

fn add_correction(residual: &mut [f32], direction: &[f32], target: f32, gate_scale: f32) {
    let mut belief = 0.0;
    for dim in 0..residual.len() {
        belief += residual[dim] * direction[dim];
    }
    let step = gate_scale * (target - belief);
    for dim in 0..residual.len() {
        residual[dim] += step * direction[dim];
    }
}
```

The hook in `model.rs` sits after the MLP residual add, before the `layer_outputs` copy:

```rust
if let Some(write_back) = &state.write_back {
    write_back.apply(idx, pos, &mut state.residual);
}
```

Because only the tail is written and attention never looks forward, a single HF forward pass with hooks that add the same corrections at the same positions gives exactly the same logits as the Rust loop. That is how `engine_write.py` trains the gates: two scalars per write layer, starting at zero, trained on the 3-way answer loss after `Answer:`, with the model and the directions frozen. Training uses the gold verdicts; evaluation uses whatever the pipeline produces.

Back to our prompt, with mock numbers at layer 20. Say the truth targets are 3.2 for True, -2.9 for False and 0.4 for Unknown, the known targets are 2.1 for True or False and -0.8 for Unknown, and both gates sit at 1, so `silu(1) = 0.73`:

| Tail token | Truth belief | Truth step | Known belief | Known step |
| --- | --- | --- | --- | --- |
| "word" (in the instruction) | 0.3 | `0.73 * (3.2 - 0.3) = 2.12` | 0.1 | `0.73 * (2.1 - 0.1) = 1.46` |
| ":" (last token of `Answer:`) | 0.6 | `0.73 * (3.2 - 0.6) = 1.90` | 0.2 | `0.73 * (2.1 - 0.2) = 1.39` |

The model's belief sits near Unknown, because it could not compose the two steps. The verdict is True, so every tail token is pushed hard toward True, and the logits at ":" pick it up. Had the model already believed True, the steps would have been close to zero.

First result (2026-11-18): with the gold verdict written, accuracy on the test items (depth 4 to 12) goes from 0.41 to 1.00, on every form and depth, with nothing trained but the 28 gates. The write channel works. It is also the easiest stage to pass, since it writes right where the answer is read; what it cannot tell us is whether the read side delivers the right verdict.

The whole pipeline, run in Python first (`items/engine_pipeline.py`, HF plus z3, before the Rust port): read, assemble, solve and write takes test from 0.41 to 0.99, at every depth. With gold tags and IDs every later stage is exact, so the whole remaining point is reading: identity errors, plus 5 items where a stray tag on a Nil word broke assembly. The first run also turned up a generator bug. `propagate` never noticed two opposite unit facts, so 4.6% of items carried a contradiction in their distractors ("Zoe is lutobap." and "Zoe is not lutobap."), which z3 rightly called Both. That is fixed and the splits regenerated (old ones in `items/before-conflict-fix/`). The abstain threshold came out at 0 on dev: a new identity's confidence is one minus its best match, which sits well below 0.8 too often to be useful. `items/tests/` (`cd items && pytest`) checks the generator, every split against z3, assembly and the solver.

Then we changed the wording. `test-held-out.jsonl` has the same logic in words training never used ("Given that A, B", "B as long as A", "isn't", "Does Sam count as fep?"). Everything after reading still holds (1.00 with gold tags and IDs), but the engine almost never writes: the plain model gets 0.35 and the engine adds under a point. The probes trained on three templates had learned the words, not the roles: "isn" read as a name, "We" read as a full stop. Training them on more varied wording (`train-varied.jsonl`, no word shared with the held-out set) fixes every tag but one: words that start a sentence and introduce a condition. "Given" is missed 70% of the time and "Assuming" 40%. A rule with no condition marker does not assemble, and nearly every item has one, so 1% of items assemble. Since we have now tuned against this set twice, any further fix gets scored on fresh held-out wording. The next step, reading each tag two words late, is in the README's Experiments section.

## Where the directions come from

The design doc leaves one question open: how does the engine know which directions mean "true" to this model? We took our cue from the steering literature. Directions taken as a difference of mean activations between two contrasting sets steer better than directions from trained probes or PCA (Marks & Tegmark 2024; Rimsky et al. 2024; Im & Li 2025), so that is what we use.

The contrasting sets come from calibration items (`generate.py --calibration`): made-up-word contexts with some distractor sentences, plus one fact about the atom in question. There are three groups: "Sam is fep." (True), "Sam is not fep." (False) and no fact about fep at all (Unknown). The question is always "Is Sam fep?". We run them through the plain model and keep only the items it answers correctly, so the directions are the model's own encoding of an answer it actually got right. Then, at every tail token and every write layer, the truth direction is the mean row of the True group minus that of the False group, and the known direction is the mean of True and False together minus that of Unknown, with its truth component removed. Each group's average projection becomes its target.

There are a few reasons for this setup. The question and the tail read exactly the same in all three groups, so the only difference left in the rows is whether the fact holds in context. That matters: truth directions learned from affirmative sentences alone end up mixing truth with the word "not" (Bürger et al. 2024). The setup also gets us truth in context rather than truth about the world, which is what an engine that treats every premise as a claim needs, and the made-up words keep the model's memory out of it. The known direction is the "association pushes toward yes" problem from the design doc: a stated fact pulls the model away from Unknown whichever way it points, and Unknown needs a way to push back. We do not add a separate negation direction. The solver already handles "not", and what the engine writes is a truth value, not a piece of grammar.

To keep ourselves honest, we also run a control: LoReFT with `R` learned instead of fixed (Wu et al. 2024), on the same positions and data. It is the equivalent of M2's trained write map. If it beats the fixed directions by a wide margin, the model's own directions are not enough, and that is worth knowing early.

## A harder case: Unknown

The first example ends in True, which is the easy kind. Here is a real item, `0-206`, where the right answer is Unknown and the trap is a classic fallacy:

> Max is golif. Max is kinado if Max is dipusel. Whenever Max is not seteba, Max is not kinado. If Max is not kinado, then Max is golif. Is Max seteba?

```
atoms:  0 = Max golif    1 = Max kinado    2 = Max dipusel    3 = Max seteba
0  Fact(+0)
1  Rule { body: +2, head: +1 }
2  Rule { body: -3, head: -1 }
3  Rule { body: -1, head: +0 }
4  Query(3)
```

Golif is true, and the last rule ends in golif, so it is tempting to run that rule backwards and conclude "not kinado", then "not seteba". That is affirming the consequent. Nothing actually follows about seteba, and z3 agrees: neither seteba nor its negation can be proved. On every tail token the truth correction pulls the belief to the Unknown target, and the known correction pulls it below the level a stated fact would give, so the model has no reason to fill the gap with an answer.

## How we will know what broke

Everything is reported on `items/test.jsonl`, split by inference form and by depth. Each stage gets its own number. For reading, that is tag accuracy per word and per tag, and the share of items whose IDs group exactly like the gold ones. For assembly, it is the share of items whose program matches the gold program (compared through the first-mention word of each ID). We run assembly once on gold tags and IDs too, so a bug in assembly cannot hide behind a probe error. The solver is checked against the item labels and the generator's `truth` field.

The headline is end-to-end accuracy with the engine on, against the plain model (0.42) and the text oracle (0.95 to 0.98), alongside how often the engine abstained, how many items came out Both, and how the LoReFT control did. We also try writing only the last token instead of the whole tail. Finally, the swap runs (`--gold-tags`, `--gold-ids`, `--gold-program`) replace one stage's output with gold at a time, so every point we lose can be traced to the stage that lost it. The abstain threshold is chosen on dev from the per-item records, without rerunning anything.

```bash
python items/generate.py --calibration --count 1800 --seed 3 --out items/calibration.jsonl
python items/engine_probes.py --model models/qwen3-1.7b
python items/engine_write.py --model models/qwen3-1.7b
cargo run --release --features gpu --bin gold_test -- ../models/qwen3-1.7b ../items/test.jsonl --gold-tags
```

We are done when the Rust read rows match HF's `hidden_states` within tolerance, the prompt tokens match `measure_gaps.py`, the gates-at-zero run is bit-identical to the plain model, and every number above is on the table.

## References

- Bürger, Hamprecht & Nadler 2024. Truth is Universal: Robust Detection of Lies in LLMs.
- Feng & Steinhardt 2024. How do Language Models Bind Entities in Context?
- Im & Li 2025. A Unified Understanding and Evaluation of Steering Methods.
- Marks & Tegmark 2024. The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets.
- Pan et al. 2023. Logic-LM: Empowering Large Language Models with Symbolic Solvers for Faithful Logical Reasoning.
- Rimsky et al. 2024. Steering Llama 2 via Contrastive Activation Addition.
- Springer et al. 2024. Repetition Improves Language Model Embeddings.
- Wu et al. 2024. ReFT: Representation Finetuning for Language Models.
