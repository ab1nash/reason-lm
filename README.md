# ReasonLM

ReasonLM is a framework to add a dedicated reasoning pipeline to small language models. A part of the problem with SLMs is a lack of deep enough composition (vertical processing over layers). This effectively means that even if we give such models a lot of context, they are bound by their vocabulary and training which does not actively utilize all the available information. i.e. we assume that it lacks thinking. Since retrieval, multi-modality, and tool usage have been more or less solved, we focus on improving the one part left, which is generalizing reasoning.

Current reasoning efforts do really well to be fair. However, they do not really touch the surface of low-level models. Most are brute forced or trained for specific problems, which mathematically amounts to learning associative patterns in memory. These are largely patterns stored in the MLP layers of such transformers. Thus, there is a basic bottleneck here: the model learns and stores solutions by memorizing them, owing to the acres of space available inside it.

But humans do not think in the same way. Past research suggests that our brains have a different, async path for reasoning beyond looking at things and thinking through (perception) [incomplete section, read all papers then rewrite]. We leverage the same path in transformers by introducing a separately running thinking board that takes in logical predicates from the chat context and processes them. This also makes it deterministic to an extent, which means we also have scope for adding other thinking techniques in a similar manner. See Fig. 1 for an architectural overview.

This project is a small effort to bridge that gap at the embedding level instead of through text-level engineering.

## Requirements

Linux
cuda-oxide (and a compatible GPU)

We intend to make this accessible on even smaller devices in the future.

## Setup

```bash
cargo oxide doctor
```

Fix anything doctor reports before building.

## Run

1. Download Qwen2.5 from Hugging Face and store it alongside this repo.

```bash
cargo run --release --bin chat -- ../models/qwen2.5-0.5b-instruct
```

Use `--greedy` for greedy sampling. By default, it applies top-k + top-p and then samples proportionally to pick the final output tokens.

## Test

#### Sanity check for rust code vs standard python impls

```python3
python -m pytest sanity -v 
```

Qwen3-1.7B: the GPU kernels are built for its head shape with `--features qwen3` (the tests do this). The CPU backend needs about 9 GB of RAM, so `-k gpu` skips it:

```bash
SANITY_MODEL_DIR=../models/qwen3-1.7b python -m pytest sanity -v -k "gpu or engine"
cargo oxide test --arch sm_86 -- --release --features qwen3 --test gpu_model
```

#### Engine checks (generator, z3, assembly, solver)

```bash
cd ../items && python -m pytest
```

## Experiments

These are the first tests of the reasoning engine ([engine-design-tail-write.md](../design/archive/engine-design-tail-write.md)), run in Python (HF transformers and z3) before the Rust port. The model is Qwen3-1.7B, frozen and non-thinking. Items are made-up-word deduction chains from `items/generate.py`: a chain of rules, one fact, some distractors, and a question whose answer is True, False or Unknown. Probes and gates train on chains of depth 1 to 3, and we test on depth 4 to 12. Scores are debiased accuracy on the 918 test items; chance is 0.33.

### 1. The model cannot do two steps, but can use the answer

Asked directly, Qwen3-1.7B scores 0.41. Given the derived conclusions as text before the question, it scores 0.96. So the model can use a conclusion, it just cannot work one out. The engine's job is to supply that conclusion through the residual stream instead of text.

### 2. The gold test

The engine reads tags (name, property, not, if, then, question, full stop) and identities off the residual stream after layers 11 and 2, assembles a logic program, solves it with z3, and writes the verdict into the tokens after the question with gated corrections along the model's own truth directions.

On the first run, z3 called 4.6% of items contradictory. The generator's unit propagation never noticed two opposite facts ("Zoe is lutobap." and "Zoe is not lutobap."), so contradictory items had passed its validity check. In classical logic one contradiction makes everything provable, and the engine correctly refused to write. We fixed the check and regenerated the items. The baselines did not move (0.42 plain, 0.96 with conclusions), and the test suite now checks every item against z3.

Every item so far used the same three sentence templates. We wrote a held-out set with the same logic in new words: "Given that A, B", "B as long as A", "isn't", "Does Sam count as fep?". Nothing from it is used in training.

The model gets 0.35 on it. With gold tags and identities the engine still scores 1.00, and with gold tags alone 0.95. But with its own tags, only 4% of items assemble, so the engine adds less than a point. The tag probe is 98% right per word, but an item has around ten statements, and one wrong tag breaks a statement. The errors show what the probe had learned: the template words, not their roles. "isn" read as a name, and "We" at the start of a sentence read as a full stop.

### Varied training fixes all but one role

We trained the probes on a third set of wording, again sharing no tagged word with the held-out set. On held-out wording, names, properties, negation, questions and full stops are now read perfectly. Conditions are not: "Given" is missed 70% of the time and "Assuming" 40%. A rule without its condition marker cannot be assembled, so still only 1% of items assemble.

The reason is causal attention. At "Given", the model has not seen the rest of the sentence, so its row cannot know a condition is coming. Connectives in the middle of a sentence ("provided", "as long as") follow a full clause, and those are read fine. Having looked at this held-out set twice, we score the next fix on a fresh one.

### Reading a word later helps, and exposes the next problem

The engine only assembles a statement once its full stop arrives, so it can afford to read each word's tag a little late. The tag probe now also gets the row two words further on. We fixed two in advance rather than tuning it. The fresh held-out set has new wording again: "Supposing A, B", "Granted A, B", "B on condition A", "is in no way", "Could Sam be fep?".

The lookahead does what it was meant to do. "Supposing" is read 98% of the time, up from 64%, and "Granted" 46%, up from 22%. But no item assembles, with or without it, because negation now fails. In "Sam is in no way fep", the probe tags "way" as the negation almost every time, and "no" only half the time. In training, the negation always sat right before the property, so the probe learned where negation goes, not which word negates. Two negation tags in one literal do not parse. On this set the model gets 0.39 alone, 0.92 with gold tags, and 1.00 with gold tags and identities.

All three failures come from the same place. A per-word linear probe trained on a handful of templates learns their words and positions. The stages after reading are exact on every set we built, so reading is where the work is now.

### 7. A bigger reader memorises more

We tried two changes together, scored on a third fresh set ("Presuming A, B", "B anytime A", "is far from", "Might Sam be fep?"). First, a run of negation tags now counts as one negation, as multi-word connectives already did. Second, a statement reader: at each full stop, a small two-layer transformer reads all of the statement's rows at once, in both directions. It has no position embedding, so it cannot learn slots.

| Reader | Items assembled | Accuracy |
|---|---|---|
| Engine off | | 0.40 |
| Per-word probe | 0% | 0.40 |
| Per-word probe, reading two words later | 27% | 0.53 |
| Statement reader | 0% | 0.40 |
| Gold tags | 100% | 0.91 |

Reading two words later, together with merged negation, gives the first real gain on unseen wording. The statement reader gives none. It reads all of the seen test perfectly, and it does use context: "Presuming" is read 85% of the time, against 50% for the per-word probe. But it calls "far" a property in "Sam is far from fep", since "is X" is always "is property" in training, and it never recognises "Might" as a question. Without a question, nothing assembles. Its training loss reached 0.0001: with more capacity, it learned the templates even better.

Identity also got worse on unseen wording: only 84% of items have every identity right, so even gold tags stop at 0.91. Both readers are bounded by the wording they were trained on, and the stronger one more so.

### 8. Template validation cannot pick a reader yet

To choose the read layer, lookahead and statement-reader size without touching another held-out set, we left one template family out of the varied training pool ("Once", "in case", "Every time", "Would Sam be fep?", "In fact, …") and scored exact gold programs under gold identities on that validation split. Each setting was trained three times.

One seed swings the exact share by up to half. The top mean is layer 20 with no lookahead (0.46), but its three seeds are 0.78, 0.32 and 0.29. Lookahead 1–3 is worse at every layer. The statement reader never beats the plain probe on mean. Most errors are harmless second words of a connective ("in" in "in case"); the real break is "In" in "In fact" being tagged as If or End. Validation and fit both negate only with "not", so this split does not test multi-word negation.

So the default goes back to the per-word probe without lookahead (layer 11, trained on the varied pool). The 27% from section 7 came with the negation merge in the same run, so it never showed lookahead itself helps; in training the word after a connective is always the same, and a probe that sees it learns the template's next word. Lookahead stays an experimental arm, and a fourth fresh held-out set is still unused.

### 9. Round 2: start over

Every held-out set above was used to choose the next fix, so none of them can score the result. We archived all splits, tables and results of round 1 (`items/round-1/`) and started again, with everything fixed before any training:

- New seeds for every split, so every item and pseudoword is new.
- One new wording pool, written once and scored once at the end: "Suppose A, B", "Insofar as A, B", "B the moment A", "is anything but", "Will Sam be fep?", "Are we sure Sam is fep?". No tagged word is shared with training.
- Reader: per-word tag probe after layer 11, no lookahead, trained on the varied pool. Identity, assembly rules (including merged negation and connective runs), solver and write unchanged.
- Probes trained with three seeds; we report the mean and the worst.

| Condition | Seen test | Unseen wording |
|---|---|---|
| Engine off | 0.44 | 0.37 |
| Pipeline (mean / worst of 3 seeds) | 0.974 / 0.969 | 0.376 / 0.375 |
| Gold tags (mean) | 0.989 | 0.944 |
| Gold tags and identities | 1.00 | 1.00 |

On the seen test the engine reproduces round 1, from new items and new pseudowords. On the unseen wording it adds nothing: 0.1 to 0.4% of items assemble, in all three seeds. Per word, the probe tags 85 to 87% of non-Nil words right, and one wrong tag in any of about ten statements breaks the item. Identity drops too (89 to 91% of items fully right), which is why gold tags stop at 0.94.

So the round 1 conclusion holds on a clean test: a linear per-word probe trained on a handful of templates does not read new wording. The low seed spread here, compared to section 8, is because the test is all-or-nothing on reading. This pool is now used; the next round needs a new one.

### 10. Partial understanding, in order

Until now one unreadable statement made the whole item abstain. Partial programs keep the statements that parse and drop the rest. Classical logic only gains conclusions from more premises, so a True or False from fewer premises still holds; an Unknown after a drop may only mean the dropped statement was needed, so it is reported as Unclear and never written.

| | Seen test | Unseen wording |
|---|---|---|
| All or nothing | 0.981 | 0.377 |
| Partial programs | 0.984 | 0.380 |
| Unclear | 9 | 887 |
| Written verdicts correct | 99.2% | 100% (6 items) |

The order works: on unseen wording 97% of items now assemble, and nothing wrong is written. But it rarely gets to write. The unseen errors are almost all one word: "anything" in "is anything but" is read as a property or as filler, so half of all negated literals break, and with them the chains.

We then tried reading by similarity: each word gets the tag whose mean row (from training words) it is closest to. This reads new markers far better ("anything" as negation 84% of the time, "Suppose" and "the moment" as conditions 95 to 100%), but it has no idea of filler: commas become Then and sentence openers become If, because filler has no single mean. A hybrid (the probe decides filler or not, similarity decides the role) lifts negation on two pools and loses conditions and names on others. Across four used pools, at most 15% of programs are exact.

Per word, both readers are at 70 to 95% on new markers, and a program needs every word right. A round 3 pool ("Say A, B", "Imagine A, B", "B at any point A", "is never", "Do we know whether …", "Was Sam fep?") was written before the hybrid was tried, and scored once with the round 2 reader and partial programs:

| Round 3 (mean / worst of 3 seeds) | |
|---|---|
| Engine off | 0.379 |
| Pipeline, partial programs | 0.407 / 0.391 |
| Items written | 4.9% / 2.6% |
| Written verdicts correct | 94.7% / 91.7% |
| Gold tags | 0.874 / 0.847 |
| Gold tags and identities | 1.00 |

The first gain on unseen wording, small and real. It comes from the few items read completely; the rest stay Unclear. Two warnings: 5 to 8% of written verdicts are wrong, so some statements are misread yet still parse, and identity falls further on this wording (gold tags stop at 0.87). The target is not 100% end to end but near-perfect written verdicts with as many items written as possible.

### 11. A side model reads the words

With gold tags and identities the engine is perfect on every pool, so reading is the whole problem. A linear probe cannot read wording it never saw, and hand rules for each new phrase never end. So we let a second, small model do the reading.

The side model (Qwen2.5-0.5B-instruct, `items/engine_side.py`) sees only the raw context and question, and says per word what it is (a tag) and which earlier word it names the same thing as (an identity key). It never sees the answer and never decides truth. The engine takes its words, assembles the program, and z3 solves it as before. The text is fed twice and read on the second copy, so every word has seen its whole sentence. Only its top 4 layers train, on the same varied pool as the probes.

| | Probe, seen | Side, seen | Probe, round 3 | Side, round 3 | Probe, unseen | Side, unseen |
|---|---|---|---|---|---|---|
| End to end | 0.984 | 0.930 | 0.407 | 0.467 | 0.380 | 0.379 |
| Items written | 98.9% | 98.9% | 5.1% | 22.0% | 0.7% | 34.6% |
| Written verdicts correct | 99.2% | 93.5% | 95.7% | 79.7% | 100% | 35.5% |
| Identities fully right | 0.98 | 0.87 | 0.82 | 0.70 | 0.91 | 0.45 |

It reads new markers better (round 3: four times as many items written) but identities worse, and it fails quietly. The probe, unsure of a new word, breaks the statement and the engine says Unclear. The side model reads "anything but" as filler, the statement still parses with the wrong sign, and a wrong verdict is written. More writes with more errors is a step back.

So each model does what it is good at. The probe reads every word and all identities from the main model; the side model is asked only about words the probe is unsure of (confidence below 0.95). On seen wording it is never needed (6 words on dev, none changed). On round 3:

| Round 3 | Probe | Side | Probe, side on unsure words |
|---|---|---|---|
| End to end | 0.407 | 0.467 | 0.598 |
| Programs exact | 2.3% | 10.5% | 31.0% |
| Items written | 5.1% | 22.0% | 46.1% |
| Written verdicts correct | 95.7% | 79.7% | 85.3% |

The best reading of new wording so far. One in seven written verdicts is still wrong, and identity (82% of items fully right) is now the limit. The round 4 pool stays unread.

The trained side model is really a second probe: it learns the task only from our training wording, so it overfits the same way. An instruct model can instead be asked. `items/side_prompt.py` gives it one sentence at a time, an instruction, and eight examples in training wording, with no training at all. It labels every word, and decoding is constrained so it may only pick a tag after each word. We tuned only on fresh pools in three older held-out wordings, so round 3 stays clean:

| Sentences parsed right | Probe | Prompted 0.5B | Prompted 1.5B |
|---|---|---|---|
| held_out | 0.78 | 0.36 | 0.39 |
| held_out_fresh | 0.67 | 0.37 | 0.43 |
| held_out_third | 0.37 | 0.19 | 0.48 |

Names, properties and punctuation come out right. Condition phrases it has not seen ("Assuming", "on condition", "anytime") and multi-word negations ("far from") do not, and rewording the prompt moves each pool by up to 20 points in no consistent direction. Labelling every word is too hard a task for models this small. Asking the side model to rewrite each sentence into seen wording would suit it better, but that comes close to the side agent writing rules, so it is parked.

### 12. Public benchmarks: the engine cannot read them

The full engine in Rust (`engine_run --partial`, with and without the side model) on three public sets, mapped to our item shape by `items/public_items.py`. A claim to judge becomes a question ("Charlie is kind." becomes "Is Charlie kind?"). Scored by `items/score_engine_runs.py`.

| | Model alone | With engine | Assembled | Written |
|---|---|---|---|---|
| ProofWriter, depth 5, open world (600, 3-way) | 0.377 | 0.377 | 37% | 2.3%, 14 of 14 right |
| PrOntoQA, 5 hops (500, True or False) | 0.506 two-way | 0.506 | 47% | 0 |
| BoardgameQA (600 of the shorter items, 3-way) | 0.473 | 0.473 | 2% | 0 |

The model alone is at or near chance on all three, so the room is there. The engine never uses it. Every item that assembles has dropped premises, because the rules of all three sets are general: "All quiet things are rough", "If something is kind and rough then it is red", "Each yumpus is aggressive". Our rules name one entity and have one condition, so a rule about "something" or a class has no entity and does not parse. With the rules dropped the query is Unknown and therefore Unclear, and nothing is written. The few writes on ProofWriter are lookups of a stated fact, which the model already gets right. BoardgameQA adds relations ("the coyote swears to the pigeon") and rule priorities, and almost nothing assembles. The side model changes none of this.

So the engine's coverage of these benchmarks is about zero, and the reason is grammar, not reading accuracy: general rules (a variable over everything that fits), conjunctions and relations. That is the first row of the gap table in [engine-design-tail-write.md](../design/archive/engine-design-tail-write.md).

## A word on clanker code

I started this project primarily to learn about Rust, and secondly to learn about the inner workings of transformers (and also how to leverage GPU shared memory, which is why we use `cuda-oxide` instead of the more accessible `cutile-rs`). The file [GUIDE.md](GUIDE.md) was built as a reference, and you'll find that the written code often diverges from it. The places where it matches are probably those where the GUIDE side was rewritten to encode the best programming practices. Almost all the code is written by hand, except for some parts (<10%) which are solved problems and standard across the community (like the chat interface).

As much as I dislike clankers, AI is an amazing tool for learning, only limited by your imagination and ability to talk with it. So there is no harm in getting code written by it, as long as you understand what is going on. I went through the rust book, did some abstract-ass DSA, and then decided to do this. I have made a conscious effort to keep the code readable for everyone, even people mostly unfamiliar with rust. We deliberately avoid some ZCAs which would have made the code shorter, choosing clarity instead. This was never intended as a research project, but only as an exercise to learn Rust. With that in mind, I hope this project does help you in some way!

Any and all feedback is welcome!

## Milestones

1. [x] Finalize prerequisites, scope out the project
2. [x] Write a device-independent LLM inference system for Qwen2.5-0.5-Instruct
3. [x] Move inference to GPU, by using `cuda-oxide`. Write GPU equivalents for:

   a. [x] math operations
     b. [x] model buffers
     c. [x] the forward pass
4. [ ] Add basic enhancements like CoT
5. [x] [baseline] Run tests to see base performance
6. [ ] Test research ideas (in progress: the reasoning engine, [HLD.md](../design/HLD.md), [LLD.md](../design/LLD.md))
7. [ ] If reasoning does not improve, then this is it. We had a lot of fun building this and learning more about Rust.
8. [ ] good god this actually worked.
9. [ ] add RAG and access to the internet.
10. [ ] add multimodality for processing images, videos, and audio.

A moonshot goal of this project is to solve genesis (create new ideas organically), but that is dependent on the rest of the foundational work first.