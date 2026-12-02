# ReasonLM

ReasonLM is a framework to add a dedicated reasoning pipeline to small language models. A part of the problem with SLMs is a lack of deep enough composition (vertical processing over layers). This effectively means that even if we give such models a lot of context, they are bound by their vocabulary and training to do only limited things. Since retrieval, multi-modality, and tool usage have been more or less solved, we focus on improving the one part left, which is generalizing reasoning.

Current reasoning efforts do really well to be fair. However, they do not really touch the surface of low-level models. Most are brute forced or trained for specific problems, which mathematically amounts to learning associative patterns in memory. These are largely patterns stored in the MLP layers of such transformers. Thus, there is a basic bottleneck here: the model learns and stores solutions by memorizing them, owing to the acres of space available inside it.

But humans do not think in the same way. Past research suggests that our brains have a different, async path for reasoning beyond looking at things and thinking through (perception) [incomplete section, read all papers then rewrite]. We leverage the same path in transformers by introducing a separately running thinking board that takes in logical predicates from the chat context and processes them. This also makes it deterministic to an extent, which means we also have scope for adding other thinking techniques in a similar manner. See Fig. 1 for an architectural overview.

This project is a small effort to bridge that gap at the embedding level instead of through text-level engineering.



## Dos and Donts

1. Don't update file weights when running. We use memmaps to save on loading everything into the memory.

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

## A word on clanker code

I started this project primarily to learn about Rust, and secondly to learn about the inner workings of transformers (and also how to leverage GPU shared memory, which is why we use `cuda-oxide` instead of the more accessible `cutile-rs`). The file [GUIDE.md](GUIDE.md) was built as a reference, and you'll find that the written code often diverges from it. The places where it matches are probably those where the GUIDE side was rewritten to encode the best programming practices. Almost all the code is written by hand, except for some parts (<10%) which are solved problems and standard across the community (like the chat interface).

As much as I dislike clankers, AI is an amazing tool for learning, only limited by your imagination and ability to talk with it. So there is no harm in getting code written by it, as long as you understand what is going on. I went through the rust book, did some abstract-ass DSA, and then decided to do this. I have made a conscious effort to keep the code readable for everyone, even people mostly unfamiliar with rust. We deliberately avoid some ZCAs which would have made the code shorter, choosing clarity instead. This was never intended as a research project, but only as an exercise to learn Rust. With that in mind, I hope this project does help you in some way!

Any and all feedback is welcome!

## Milestones

1. [x] Finalize prerequisites, scope out the project
2. [x] Write a device-independent LLM inference system for Qwen2.5-0.5-Instruct
3. [ ] Move inference to GPU, by using `cuda-oxide`. Write GPU equivalents for:

   a. [ ] math operations
     b. [ ] model buffers
     c. [ ] the forward pass
4. [ ] Add basic enhancements like CoT
5. [ ] [baseline] Run tests to see base performance
6. [ ] Test research ideas
7. [ ] If reasoning does not improve, then this is it. We had a lot of fun building this and learning more about Rust.
8. [ ] good god this actually worked.
9. [ ] add access to the internet.
10. [ ] add multimodality for processing images, videos, and audio.

A moonshot goal of this project is to solve genesis (create new ideas organically), but that is dependent on the rest of the foundational work first.