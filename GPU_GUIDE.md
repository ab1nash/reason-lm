# Guide, Step 10: Qwen2.5-0.5B-Instruct on GPU (cuda-oxide)

Continuation of [GUIDE.md](GUIDE.md). Assumes Steps 0 to 9 are done.

 Plan: port the CPU engine op by op to cuda-oxide, then push each kernel toward the hardware limit. CPU `ops.rs` = oracle for every kernel. BF16 weights only, no quantization: tiny model, accuracy matters.  
Assumes Rust knowledge. Assumes no familiarity with cuda-oxide or CUDA.  
Each step has: Why, Files, How, What to do, Hardware map, Rust to GPU, Watch out, Rust design, Break it, Check yourself, Done when.  
Code: every step has drafted code, marked `(draft)`. Drafts are not compiled or run. Run them, fix what breaks, compare with the CPU op. Blocks marked "Verified on RTX 3070" already ran.  
Break it: small deliberate bugs with the symptom to expect. Do them once the step passes; put the code back after.  
Check yourself: one or two questions per step, answer folded.

## GPU: RTX 3070 (GA104, sm_86)

- 46 SMs. Per SM: 4 partitions, 128 FP32 lanes, 4 tensor cores, 64K 32-bit registers, up to 1536 threads (48 warps), up to 16 blocks.
- Per SM: 128 KB L1 + shared memory combined. Shared up to 100 KB per SM, 48 KB per block by default, 99 KB with opt-in. 32 banks x 4 B.
- L2 4 MB. DRAM 8 GB GDDR6, 448 GB/s.
- FP32: ~20 TFLOPS. BF16 tensor cores with f32 accumulate: ~40 TFLOPS (dense).

Model - Qwen2.5-0.5B-Instruct (from `config.json`)

- hidden 896, 14 q heads, 2 kv heads, head_dim 64, group 7, intermediate 4864, 24 layers, vocab 151936.
- Per layer: q, o `[896, 896]`; k, v `[128, 896]`; gate, up `[4864, 896]`; down `[896, 4864]`. 14.9M params = 29.8 MB BF16.
- 24 layers = 716 MB. Logits head (tied `token_embeddings`) `[151936, 896]` = 272 MB. Total ~988 MB read per token.

## Scoreboard

One number follows you through the whole guide: decode tok/s in real chat. Each milestone appends a row to `scoreboard.csv`; `scoreboard` prints the best run per label as a log-scale bar chart next to the speed of light. Record the CPU row today, before any GPU code.


| label              | recorded at | how                                                        |
| ------------------ | ----------- | ---------------------------------------------------------- |
| `cpu`              | now         | `chat` without flags                                       |
| `10.6-hybrid`      | 10.6        | `chat --hybrid`: CPU forward, GPU GEMVs                    |
| `10.8-unfused`     | 10.8        | `chat --gpu`                                               |
| `10.9-graph`       | 10.9        | `chat --gpu` (graph replay)                                |
| `10.10-fused`      | 10.10       | `chat --gpu`                                               |
| `10.11-prefill`    | 10.11       | `chat --gpu` (decode unchanged; time to first token drops) |
| `bench-batch32`    | 10.12       | `gpu_bench` end-to-end (aggregate tok/s over 32 rows)      |
| `10.14-persistent` | 10.14       | `gpu_bench` decode row with `enqueue_token_persistent`     |


Same prompt every time, greedy, so rows compare:

```bash
echo "Write a 200 word story about a lighthouse keeper." | \
  cargo oxide run --features gpu --bin chat -- ../models/qwen2.5-0.5b-instruct --greedy --gpu --scoreboard 10.8-unfused
cargo run --release --bin scoreboard -- ../models/qwen2.5-0.5b-instruct
```

Code (`src/scoreboard.rs)`

```rust
//! Decode speed per milestone. Appends to scoreboard.csv in the working directory.
use std::io::Write;
use crate::config::Config;
use crate::error::Result;

const SCOREBOARD_FILE: &str = "scoreboard.csv";
const BAR_WIDTH: f32 = 50.0;

/// BF16 weight bytes read for one decode token: every matrix once, plus the tied logits head.
pub fn weight_bytes_per_token(cfg: &Config) -> usize {
    let hidden_size = cfg.hidden_size;
    let kv_width = cfg.num_key_value_heads * cfg.head_dim();
    let layer_params = 2 * hidden_size * hidden_size        // q, o
        + 2 * kv_width * hidden_size                         // k, v
        + 3 * cfg.intermediate_size * hidden_size;           // gate, up, down
    (layer_params * cfg.num_hidden_layers + cfg.vocab_size * hidden_size) * 2
}

pub fn append_score(label: &str, tokens_per_second: f32) -> Result<()> {
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(SCOREBOARD_FILE)?;
    writeln!(file, "{label},{tokens_per_second:.2}")?;
    Ok(())
}

/// Best run per label, in the order labels first appeared. Log scale: 1 tok/s and 400 tok/s both fit on one screen.
pub fn print_scoreboard(ceiling_tokens_per_second: f32) -> Result<()> {
    let recorded = std::fs::read_to_string(SCOREBOARD_FILE)?;
    let mut best_runs: Vec<(String, f32)> = Vec::new();
    for line in recorded.lines() {
        let Some((label, value)) = line.split_once(',') else { continue };
        let Ok(tokens_per_second) = value.parse::<f32>() else { continue };
        match best_runs.iter_mut().find(|(known_label, _)| known_label == label) {
            Some((_, best)) => *best = best.max(tokens_per_second),
            None => best_runs.push((label.to_string(), tokens_per_second)),
        }
    }
    let bar_length = |tokens_per_second: f32| (tokens_per_second.max(1.0).log10() / ceiling_tokens_per_second.log10() * BAR_WIDTH) as usize;
    for (label, tokens_per_second) in &best_runs {
        let percent = 100.0 * tokens_per_second / ceiling_tokens_per_second;
        println!("{label:<18} {tokens_per_second:>8.1} tok/s {percent:>5.1}%  {}", "█".repeat(bar_length(*tokens_per_second)));
    }
    println!("{:<18} {ceiling_tokens_per_second:>8.1} tok/s {:>5.1}%  {}|", "speed of light", 100.0, " ".repeat(BAR_WIDTH as usize));
    Ok(())
}
```

Code (`src/bin/scoreboard.rs`)

```rust
use std::path::PathBuf;
use loader::config::Config;
use loader::scoreboard::{print_scoreboard, weight_bytes_per_token};

const DRAM_GIGABYTES_PER_SECOND: f32 = 448.0;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: scoreboard <model_dir>").into();
    let cfg = Config::load(&model_dir.join("config.json"))?;
    let ceiling = DRAM_GIGABYTES_PER_SECOND * 1e9 / weight_bytes_per_token(&cfg) as f32;
    print_scoreboard(ceiling)?;
    Ok(())
}
```

Code (`src/bin/chat.rs`)

```rust
use std::time::Instant;
use loader::scoreboard::append_score;

// in main, next to the --greedy check:
    let scoreboard_label = std::env::args().skip_while(|arg| arg != "--scoreboard").nth(1);

// around the decode loop of each reply:
        let decode_started = Instant::now();
        // ... existing loop that fills reply_token_ids ...
        let tokens_per_second = reply_token_ids.len() as f32 / decode_started.elapsed().as_secs_f32();
        eprintln!("[{} tokens, {tokens_per_second:.1} tok/s]", reply_token_ids.len());
        if let Some(label) = &scoreboard_label {
            append_score(label, tokens_per_second)?;
        }
```

- `pub mod scoreboard;` in `lib.rs`, not behind the `gpu` feature. `gpu/bench.rs` re-exports `weight_bytes_per_token` from here.
- Decode only: the clock starts after the prompt is in the cache. Prompt speed is 10.11's own number.
- The timed span includes tokenizer decode and printing: that is what a user feels.

## Library policy

- Host plumbing: existing crates, no hand parsing. `safetensors` for tensor views, `half` for `bf16` on the CPU side, `tokenizers`, `serde`, `cuda-core` for context, streams, buffers, pinned memory, events.
- Device side: cuda-oxide built-ins where they exist (`convert` for BF16, `warp` shuffles, `wmma`, `cp_async_*`, `vector` for wide loads). Raw `ptx_asm!` only when a built-in is missing.
- Math kernels on the token path: written by hand. No cuBLAS, cuDNN, FlashInfer. Writing them is the point of this guide.
- cuBLASLt: yardstick only, in a dev binary (10.2). Not on the token path: decode is memory-bound, cuBLAS blocks fusion (10.10, logic stream hooks) and changes sum order between batch sizes.

## Reading map

Three kinds: papers (read fully, 5 total), blog posts (read when the step comes up), reference (look up, never read cover to cover). Brackets = step the item unlocks. Tick as you read.

Papers

- [x] Williams, Waterman, Patterson (2009), [Roofline](https://doi.org/10.1145/1498765.1498785). Memory-bound vs compute-bound in one chart. [10.2, 10.13]
- [ ] Milakov & Gimelshein (2018), [Online Normalizer Calculation for Softmax](https://arxiv.org/abs/1805.02867). 4 pages. Softmax in one pass. [10.7]
- [ ] Dao et al. (2022), [FlashAttention](https://arxiv.org/abs/2205.14135). Tiled attention, never stores the score matrix. [10.7, 10.11]
- [ ] Dao (2023), [FlashAttention-2](https://arxiv.org/abs/2307.08691). Work split across warps. [10.11]
- [ ] Ye et al. (2025), [FlashInfer](https://arxiv.org/abs/2501.01005). Sections on GQA decode and CUDA Graph compatible scheduling only. [10.7, 10.9, 10.12]

Blog posts, in step order

- [x] NVIDIA, [Introducing CUDA Rust](https://developer.nvidia.com/blog/introducing-cuda-rust-two-tracks-for-writing-gpu-kernels/). What cuda-oxide is. [10.1]
- [ ] Horace He, [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html). Compute vs memory vs overhead. [10.2]
- [ ] Kapoulkine, [LLM inference speed of light](https://zeux.io/2024/03/15/llm-inference-sol/). [10.2]
- [ ] kipply, [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/). [10.2]
- [ ] Mark Harris, [Optimizing Parallel Reduction in CUDA](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf) (slides). [10.5]
- [ ] Andrew Chan, [Fast LLM Inference From Scratch](https://andrewkchan.dev/posts/yalm.html). Closest to our path, in C++/CUDA. [10.6 to 10.10]
- [ ] Emre, [Writing A Megakernel For LLM Decode](https://emre570.bearblog.dev/megakernel-decode/). Qwen3-0.6B shapes, GEMV ladder with measured DRAM %. [10.6, 10.14]
- [ ] Dao, Haziza, Massa, Sizov, [Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html). Split-KV plus log-sum-exp combine. [10.7]
- [ ] NVIDIA, [Getting Started with CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/). [10.9]
- [ ] FlashInfer, [Sorting-Free GPU Kernels for LLM Sampling](https://flashinfer.ai/2025/03/10/sampling.html). [10.9]
- [ ] Hazy Research, [Look Ma, No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles). Launch bubbles, megakernel. [10.10, 10.14]
- [ ] Simon Boehm, [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance](https://siboehm.com/articles/22/CUDA-MMM). [10.11]
- [ ] Alex Armbruster, [How To Write A Fast Matrix Multiplication From Scratch With Tensor Cores](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html). `mma.sync`, `ldmatrix`, swizzle, pre-Hopper. [10.11]
- [ ] Aleksa Gordić, [Inside NVIDIA GPUs](https://www.aleksagordic.com/blog/matmul), parts 1 to 3. Part 4 is Hopper. [10.11]

Reference (look up when a step needs it)

- cuda-oxide book, **local copy at the pinned commit**: `~/.cargo/git/checkouts/cuda-oxide-6d394bb007f5e114/ec4aa47/cuda-oxide-book/`. The web book is ahead of `ec4aa47`; its API differs.
  - Before 10.1, read these four: `getting-started/hello-gpu`, `gpu-programming/execution-model`, `gpu-programming/kernels-and-device-functions`, `gpu-safety/the-safety-model`.
  - Rest on demand: `advanced/shared-memory-and-synchronization` and `advanced/warp-level-programming` [10.5], `appendix/supported-features` and `appendix/api-quick-reference` [any step].
- cuda-oxide examples at the same commit, `crates/rustc-codegen-cuda/examples/`. Each step names the ones it needs.
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) and [Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/): coalescing, occupancy, bank conflicts.
- [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/): state spaces (`.global`, `.shared`, `.param`, `.reg`, `.local`) [10.1]; `mma.m16n8k16` fragments, `ldmatrix`, `cp.async` [10.11].
- [Nsight Compute](https://docs.nvidia.com/nsight-compute/) and [compute-sanitizer](https://docs.nvidia.com/compute-sanitizer/) docs. [10.2, 10.5, 10.13]
- Code to read next to a step: [loom-infer](https://github.com/feichai0017/loom-infer) (cuda-oxide RMSNorm, decode attention), [calm](https://github.com/zeux/calm), [yalm](https://github.com/andrewkchan/yalm).

Not now

- Weight quantization (AWQ, GPTQ, Marlin): BF16 only.
- Speculative decoding: lossless, but no smaller Qwen2.5 to draft with.

Prior art checked (2026-10): no guide does Rust-written SIMT kernels + full transformer + tuning to hardware limit. Closest: [inferno.rs](https://inference.yashkothari.dev/) (Rust, Metal), [rvllm](https://ermolushka.github.io/posts/rvllm-cuda/) (Rust host, `.cu` kernels, cuBLAS), loom-infer (operators only), [cutile-rs FlashAttention](https://nvlabs.github.io/cutile-rs/main/tutorials/06-flash-attention.html) (tile model, not SIMT). C++ playbooks to translate: yalm, calm.

## Step 10.0: GPU project layout

Why

- GPU code lives in the same crate as the CPU code. Tests call both and compare.
- Same idea as Step 0: one file per concern. GPU files mirror CPU files, so a CPU line and its GPU line are easy to find.

Files

```text
reason-lm/
  Cargo.toml              update: [features], [[bin]] entries (10.2)
  build.rs                new (10.2): link cuBLASLt, only with feature `cublas-baseline`
  src/
    lib.rs                update: `pub mod gpu;`
    error.rs              update: CUDA error variants
    weights.rs            update (10.3): `read_bf16_bits`
    gpu/
      mod.rs              new: module list, grows step by step
      kernels.rs          new: the one `#[cuda_module]`, one inline sub-module per kernel family
      device.rs           new (10.5): device helpers called from kernels (`warp_sum`, `block_sum`)
      weights.rs          new (10.3): `GpuMatrix`, `GpuModel`, upload. Mirrors `weights.rs`
      model.rs            new (10.3): `GpuState`; (10.8) `GpuModel::forward`. Mirrors `model.rs`
      bench.rs            new (10.2): event timing, GB/s
      graph.rs            new (10.9): CUDA graph capture and replay
    bin/
      chat.rs             update (10.8): `--gpu`
      dump.rs             update (10.8): `--backend gpu`
      gpu_bench.rs        new (10.2): timing table per kernel and shape
      gemm_baseline.rs    new (10.2): cuBLASLt yardstick, feature `cublas-baseline`
  tests/
    common/mod.rs         new (10.1): `assert_close`, random inputs; (10.7) CPU attention reference
    gpu_ops.rs            new (10.1): each kernel vs its CPU op
    gpu_model.rs          new (10.8): layer 0, logits, greedy text vs CPU
  sanity/conftest.py      update (10.8): `BACKENDS = ["cpu", "gpu"]`
```

Kernel module tree inside `src/gpu/kernels/mod.rs` (one sub-module per step):

```text
ops                       #[cuda_module] root, no kernels
  elementwise             10.1, 10.4: residual_add, embed_lookup, silu_mul, rope, kv_write
  bench                   10.2: copy_f32, empty
  reduce                  10.5: rmsnorm, softmax, argmax
  gemv                    10.6: linear (+ ladder rungs)
  attention               10.7: attention_naive, attention_online, attention_partial, attention_combine; 10.11: attention_prefill
  sample                  10.9: top_k, sample_top_p, advance_position
  fused                   10.10: norm_qkv_rope_kv, linear_residual (o_proj and down), norm_gate_up_silu, norm_logits
  gemm                    10.11: mma_single, gemm_naive, gemm_tiled, gemm_mma
  prefill                 10.11: embed_rows, rmsnorm_rows_bf16, rope_kv_rows, silu_mul_rows_bf16, copy_row
  batch                   10.12: gemm_skinny_simt, gemm_skinny_mma, rope_kv_batch, attention_*_batch, argmax_batch, advance_batch
  megakernel              10.14: megakernel_token
```

Code (`Cargo.toml`, draft: GPU behind feature `gpu`, as GUIDE Step 10 says)

```toml
[features]
gpu = ["dep:cuda-device", "dep:cuda-host", "dep:cuda-core"]

[dependencies]
cuda-device = { git = "https://github.com/NVlabs/cuda-oxide.git", optional = true }
cuda-host = { git = "https://github.com/NVlabs/cuda-oxide.git", optional = true }
cuda-core = { version = "0.3.1", optional = true }
```

Code (`src/lib.rs`)

```rust
#[cfg(feature = "gpu")]
pub mod gpu;
```

Code (`src/gpu/mod.rs`, first version; add a line when a step creates the file)

```rust
pub mod kernels;
```

Code (`src/gpu/kernels/mod.rs`, draft skeleton; each step adds one inline sub-module)

```rust
// Every kernel lives inline in this one tree: #[cuda_module] only sees inline module bodies.
use cuda_device::cuda_module;

#[cuda_module]
pub mod ops {
    pub mod elementwise {
        use cuda_device::{DisjointSlice, kernel, thread};
        // 10.1, 10.4
    }
}
```

Code (`src/error.rs` additions, draft, same `thiserror` style as the existing variants)

```rust
    #[cfg(feature = "gpu")]
    #[error("cuda: {0}")]
    Cuda(#[from] cuda_core::DriverError),
    #[cfg(feature = "gpu")]
    #[error("cuda module: {0}")]
    CudaModule(#[from] cuda_core::EmbeddedModuleError),
```

Watch out

- `#[cuda_module]` only sees inline module bodies. Kernels in `mod child;` (separate file) get no launcher. All kernels go inline in `kernels.rs`. Example `cuda_module_nested`.
- Kernel names must be unique across the whole tree. PTX entry names are not namespace-qualified.
- `#[cuda_module]` in a library crate is supported (example `cuda_module_in_lib`). Bundle name = package name (`loader`).
- Device helpers in `device.rs` are plain fns. The compiler follows the call graph from each kernel. If one fails to compile from there, move it into `kernels.rs`.

Rust design

- `gpu` is a sibling of the CPU modules. CPU files do not import `gpu`. Only `bin/` and `tests/` see both.
- `GpuModel` mirrors `Model`, `GpuState` mirrors `State`. No shared trait: two similar files are easier to compare line by line.

Break it

- Move `elementwise` into its own file (`mod elementwise;` inside `ops`). Expect: its kernels get no launcher methods: `#[cuda_module]` only sees inline bodies.
- Give two kernels in different sub-modules the same name. Expect: a duplicate PTX entry error. Entry names are not namespaced.

Check yourself

- Why mirror CPU files (`gpu/model.rs` next to `model.rs`) instead of one trait with two backends?
AnswerTwo similar files compare line by line. A trait would hide the difference you are debugging behind dispatch, and the GPU side needs extra arguments (kernels, stream) anyway.

Done when

- [x] Scoreboard: `cpu` row recorded.
- [x] `cargo oxide build` passes with `gpu/mod.rs` and an empty `ops` module.
- [ ] Each new file has one clear job in one sentence.

## Step 10.1: Toolchain, execution model, first kernel

Why

- cuda-oxide compiles Rust to PTX. Know what each Rust line becomes before tuning anything.
- Every later kernel uses the same skeleton: kernel fn, launch, buffers, check vs CPU.

Files

- Update: `src/gpu/kernels/mod.rs` (`elementwise::residual_add`).
- New: `tests/common/mod.rs` (`assert_close` from Step 9, `random_vec(len, seed)`), `tests/gpu_ops.rs`.

How

- `cargo oxide doctor`. Pinned nightly from `rust-toolchain.toml`. `cargo oxide build`, `cargo oxide run`.
- Execution model:
  - Launch = grid of blocks. Blocks are independent, run in any order.
  - Block = up to 1024 threads. Runs on one SM, never moves. Only threads of one block share memory and barriers.
  - Warp = 32 threads of a block, issued together (SIMT). Divergent branches run one side after the other.
  - Thread = own registers and own index.

What to do

1. `kernels.rs`: `#[cuda_module] pub mod ops { pub mod elementwise { ... } }`. Inside: `residual_add(target: DisjointSlice<f32>, addend: &[f32])`, one thread per element. Use `#[launch_contract]` so the host gets the safe `prepare_residual_add` path.
2. `tests/common/mod.rs`: `assert_close` from the Step 9 snippet. Add a seeded `random_vec`.
3. `tests/gpu_ops.rs`: load module, upload two random 896-vectors, launch, download, compare with `add_in_place` logic (exact).
4. Read the PTX: `cargo oxide inspect` from `reason-lm/`. Find `.entry`, `ld.global`, `st.global`, the bounds-check branch. SASS: `cuobjdump -sass`, or Nsight Compute source view.
5. Measure one empty launch (kernel `bench::empty` lands in 10.2; a rough number now is enough).

Hardware map

- Grid: 896 / 256 = 4 blocks (rounded up). 4 of 46 SMs busy. Cost = launch latency, not work.
- Block: 256 threads = 8 warps.
- Warp: 32 lanes read 32 consecutive f32 = 128 B. One coalesced transaction.
- Thread: one element. Two loads, one store, few registers.

```text
residual_add, 896 elements, block 256:

grid      [ block 0 | block 1 | block 2 | block 3 ]          4 blocks -> 4 of 46 SMs busy
block 0   [ warp 0 | warp 1 | ... | warp 7 ]                  8 warps x 32 lanes
warp 0    lanes 0 1 2 ... 31  ->  elements 0 .. 31            one 128 B load per operand
block 3   elements 768 .. 895 live, threads 896 .. 1023 idle  (get_mut -> None: the guard)
```

Rust to GPU (running list, later steps extend it)

- `#[kernel]` marks the function the host launches. Helper functions it calls are inlined into it.
- A `&[T]` argument is a read-only slice in GPU memory. Indexing with `[]` is bounds-checked.
- `DisjointSlice<T>` is the output: each thread gets access to only its own element. `get_mut(thread::index_1d())` returns `None` for threads past the end, so no `unsafe` is needed.
- `thread::index_1d()` is the thread's global position: `blockIdx.x * blockDim.x + threadIdx.x`.
- Scalars such as `cols: u32` are passed by value.
- `LaunchConfig { grid_dim, block_dim, shared_mem_bytes }` sets blocks, threads per block, and shared memory per block (CUDA's `<<<grid, block, smem>>>`).
- `#[cuda_module]` embeds the compiled kernels in the binary and generates a typed `load` and one launch method per kernel.
- Host side: `CudaContext::new(0)`, `default_stream()`, `DeviceBuffer::from_host`, `to_host_vec`. Launches are asynchronous; only `to_host_vec` waits for the GPU.
- Kernels cannot use `Box`, `Vec`, `String`, or `dyn Trait`. A panic kills the launch. Debug with `gpu_printf!`.

Code (`src/gpu/kernels/mod.rs`, `elementwise` module, draft)

```rust
    pub mod elementwise {
        use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};

        /// target += addend. One thread per element.
        #[kernel]
        #[launch_bounds(256)]
        #[launch_contract(domain = 1, block = (256, 1, 1), requires = (addend.len() >= target.len()))]
        pub fn residual_add(mut target: DisjointSlice<f32>, addend: &[f32]) {
            let index = thread::index_1d();
            let element = index.get();
            if let Some(target_value) = target.get_mut(index) {
                *target_value += addend[element];
            }
        }
    }
```

- `get_mut(index)` returns `None` for the threads past the end of the last block. That is the guard.
- `launch_contract` makes the host check block size and `requires` before launch. Bad sizes become an error, not a trap.

Code (`src/gpu/mod.rs`, draft: one launcher view per kernel family, plus launch geometry helpers)

```rust
pub mod kernels;

use std::sync::Arc;
use cuda_core::CudaContext;
use cuda_core::simt::LaunchConfig;
use crate::error::Result;
use kernels::ops;

pub const WARP_SIZE: usize = 32;

/// Every kernel family shares one loaded CUDA module. Steps add one field per family.
pub struct Kernels {
    pub elementwise: ops::elementwise::LoadedModule,
}

impl Kernels {
    pub fn load(cuda_context: &Arc<CudaContext>) -> Result<Self> {
        let module = ops::load(cuda_context)?;
        Ok(Kernels {
            elementwise: ops::elementwise::LoadedModule::from_parent(&module)?,
        })
    }
}

/// One thread per element, grid rounded up.
pub fn launch_per_element(element_count: usize, block_threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((element_count as u32).div_ceil(block_threads), 1, 1),
        block_dim: (block_threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Fixed number of blocks, e.g. one block per row or per head.
pub fn launch_blocks(block_count: usize, block_threads: u32, shared_mem_bytes: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (block_count as u32, 1, 1),
        block_dim: (block_threads, 1, 1),
        shared_mem_bytes,
    }
}
```

- `ops::load` loads the PTX once. `from_parent` gives each sub-module its own typed launcher over the same module (example `cuda_module_nested`).
- `Kernels` is the one handle the forward pass, tests and bins pass around.

Code (`tests/common/mod.rs`, draft)

```rust
#![allow(dead_code)]
use std::sync::Arc;
use cuda_core::{CudaContext, CudaStream};
use loader::gpu::Kernels;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

pub fn assert_close(label: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for index in 0..got.len() {
        let tolerance = atol + rtol * want[index].abs();
        let difference = (got[index] - want[index]).abs();
        assert!(difference <= tolerance, "{label}[{index}]: got {}, want {}, tolerance {tolerance}", got[index], want[index]);
    }
}

/// Values in [-1, 1). Same seed, same values.
pub fn random_vec(element_count: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..element_count).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect()
}

pub fn gpu_setup() -> Result<(Arc<CudaContext>, Arc<CudaStream>, Kernels), Box<dyn std::error::Error>> {
    let cuda_context = CudaContext::new(0)?;
    let stream = cuda_context.default_stream();
    let kernels = Kernels::load(&cuda_context)?;
    Ok((cuda_context, stream, kernels))
}
```

Code (`tests/gpu_ops.rs`, draft)

```rust
#![cfg(feature = "gpu")]
mod common;

use common::*; // later steps add helpers to common
use cuda_core::{DeviceBuffer, LaunchConfig1D};

#[test]
fn residual_add_matches_cpu() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let hidden_size = 896;
    let target = random_vec(hidden_size, 1);
    let addend = random_vec(hidden_size, 2);
    let mut target_device = DeviceBuffer::from_host(&stream, &target)?;
    let addend_device = DeviceBuffer::from_host(&stream, &addend)?;

    let launch = kernels.elementwise.prepare_residual_add(LaunchConfig1D::new((hidden_size as u32).div_ceil(256), 256, 0))?;
    kernels.elementwise.residual_add(&stream, &launch, &mut target_device, &addend_device)?;

    let got = target_device.to_host_vec(&stream)?;
    let want: Vec<f32> = (0..hidden_size).map(|index| target[index] + addend[index]).collect();
    assert_close("residual_add", &got, &want, 0.0, 0.0);
    Ok(())
}
```

- One f32 add per element on both sides: exact, so tolerance 0.
- `to_host_vec` waits for the stream. It is the sync point of the test.

Watch out

- Grid rounds up. Last block has threads past the end. Guard every kernel.
- After toolkit change: delete `target/`. Stale PTX causes `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.
- Keep `Cargo.lock`. A fresh lock pulls a cuda-oxide whose `cuda-core` 0.4 clashes with `cuda-core = "0.3.1"`. Symptom: "multiple different versions of crate `cuda_core`".
- An out-of-bounds read traps. Error shows on the next stream call, not at the launch line.

Rust design

- Tests own the CUDA context. Library fns take `&Arc<CudaContext>` / `&CudaStream`, never create their own.
- One `#[test]` per kernel, named after the CPU op: `residual_add_matches_cpu`.

Break it

- Replace the `get_mut(index)` guard with `get_unchecked_mut(element)` and run under `compute-sanitizer --tool memcheck`. Expect: out-of-bounds writes from threads 896 .. 1023 of the last block. Without the sanitizer: silent corruption, or a trap reported at the next stream call.
- Launch `residual_add` with block size 128. Expect: the `launch_contract` check rejects it on the host before anything runs.

Check yourself

- 896 elements, 256 threads per block: how many blocks, and how many threads do nothing?
Answer4 blocks = 1024 threads; 128 idle threads, all in the last block.
- Why can this test demand exact equality while the rest use tolerances?
AnswerOne f32 add per element, same operands, same rounding on both sides. Any kernel that sums several values in a different order loses that.

Done when

- [x] `residual_add_matches_cpu` passes (exact).
- [ ] Can point at `.entry`, `ld.global`, `st.global` in its PTX.
- [x] Rough launch cost written down: 1.23 µs.

## Step 10.2: Speed of light and bench harness

Why

- Decode reads every weight once per token. Bandwidth sets the ceiling, not FLOPs.
- Without a ceiling number, no way to tell how far off a kernel is.
- Small kernels lie: L2 and launch overhead distort timings.

Files

- New: `src/gpu/bench.rs`, `src/bin/gpu_bench.rs`, `src/bin/gemm_baseline.rs`, `build.rs`.
- Update: `src/gpu/kernels/mod.rs` (`bench::copy_f32`, `bench::empty`), `src/gpu/mod.rs` (`pub mod bench;`), `Cargo.toml`.

How

- Bytes per token, batch 1:
  - Weights: ~988 MB (see Numbers).
  - KV read: 24 layers x 2 (K, V) x 128 x 2 B = 12 KB per cached position. 2048 positions = 25 MB. ~2.5%.
  - 988 MB / 448 GB/s = 2.2 ms per token. Ceiling ~450 tok/s. Good kernels reach 85 to 92%: target ~400 tok/s.
- Arithmetic intensity: M token rows do 2·M FLOPs per 2-byte weight = M FLOP/byte.
  - Ridge, BF16 tensor cores: 40 TFLOPS / 448 GB/s = ~90 FLOP/byte. FP32 lanes: ~45.
  - Batch 1 and batch 32 decode: below ridge, memory-bound. Prefill of hundreds of tokens: compute-bound.
- Overhead: ~16 kernels per layer unfused x 24 = ~380 launches per token. At ~3 µs each = ~1.1 ms. Half the budget. Reason for 10.9 and 10.10.
- Little's law: bandwidth x latency = bytes in flight. 448 GB/s x ~0.5 µs = ~220 KB across the GPU, ~5 KB per SM. A kernel with fewer bytes in flight cannot reach peak, however coalesced.

What to do

1. `kernels.rs`: `bench::copy_f32(source, destination)` (one thread per element) and `bench::empty()`.
2. `gpu/bench.rs`: `time_kernel(stream, iterations, enqueue: impl FnMut()) -> Timing { micros_per_call }`. Record event, run, record event, `elapsed_ms`. `gigabytes_per_second(bytes, timing)`. Bytes counted from shapes.
3. `bin/gpu_bench.rs`: prints bytes per token and ceiling tok/s from `Config`. Times `empty` (launch cost) and `copy_f32` on 256 MB (achievable bandwidth = 100% for every later percentage). Later steps add rows.
4. `Cargo.toml`:
  ```toml
     [features]
     cublas-baseline = []

     [[bin]]
     name = "gemm_baseline"
     required-features = ["cublas-baseline"]
  ```
5. `build.rs`: only when `CARGO_FEATURE_CUBLAS_BASELINE` is set, print `cargo:rustc-link-search=/usr/local/cuda/lib64` and `cargo:rustc-link-lib=cublasLt`.
6. `bin/gemm_baseline.rs`:
  - Hand-written `unsafe extern "C"` declarations: `cublasLtCreate`, `cublasLtMatmulDescCreate` (compute `CUBLAS_COMPUTE_32F`, scale `CUDA_R_32F`), `cublasLtMatrixLayoutCreate` (`CUDA_R_16BF`), `cublasLtMatmulPreferenceCreate`, `cublasLtMatmulAlgoGetHeuristic`, `cublasLtMatmul`, matching destroy calls.
  - Buffers via `DeviceBuffer::cu_deviceptr()`, stream via `CudaStream::cu_stream()`.
  - Layout: cuBLAS is column-major. Row-major `Y[M, N] = X[M, K] · W[N, K]ᵀ` = column-major `Yᵀ = W · Xᵀ`: weight as operand A with transpose, activations as B without ("TN").
  - Shapes: qkv `[1152, 896]`, o `[896, 896]`, gate_up `[9728, 896]`, down `[896, 4864]`, logits `[151936, 896]`. Each at M = 1, 32, 512. Print µs, GB/s, TFLOPS.
7. Paste both tables into this step.

Code (`src/gpu/kernels/mod.rs`, `bench` module, draft)

```rust
    pub mod bench {
        use cuda_device::{DisjointSlice, kernel, thread};

        /// destination = source. One f32 per thread. Bytes moved = 2 x buffer size.
        #[kernel]
        pub fn copy_f32(source: &[f32], mut destination: DisjointSlice<f32>) {
            let index = thread::index_1d();
            let element = index.get();
            if let Some(destination_value) = destination.get_mut(index) {
                *destination_value = source[element];
            }
        }

        /// Does nothing. Its time = launch cost.
        #[kernel]
        pub fn empty() {}
    }
```

Code (`src/gpu/bench.rs`, draft)

```rust
use cuda_core::{CudaStream, DriverError, sys};
use crate::config::Config;

pub struct Timing {
    pub micros_per_call: f32,
}

const WARMUP_CALLS: usize = 3;
const MEASURED_RUNS: usize = 7;

/// Median over MEASURED_RUNS of (time for `iterations` calls) / iterations.
/// Events are recorded on the stream, so the GPU clock measures, not the CPU.
/// Generic error: bins pass closures returning their own error type.
pub fn time_kernel<E: From<DriverError>>(stream: &CudaStream, iterations: usize, mut enqueue: impl FnMut() -> Result<(), E>) -> Result<Timing, E> {
    for _ in 0..WARMUP_CALLS {
        enqueue()?;
    }
    let timing_flags = Some(sys::CUevent_flags_enum_CU_EVENT_DEFAULT);
    let mut run_micros = Vec::with_capacity(MEASURED_RUNS);
    for _ in 0..MEASURED_RUNS {
        let start = stream.record_event(timing_flags)?;
        for _ in 0..iterations {
            enqueue()?;
        }
        let end = stream.record_event(timing_flags)?;
        end.synchronize()?;
        run_micros.push(start.elapsed_ms(&end)? * 1000.0 / iterations as f32);
    }
    run_micros.sort_by(|left, right| left.total_cmp(right));
    Ok(Timing { micros_per_call: run_micros[MEASURED_RUNS / 2] })
}

pub fn gigabytes_per_second(bytes: usize, timing: &Timing) -> f32 {
    bytes as f32 / (timing.micros_per_call * 1e3)
}

/// Lives in `scoreboard.rs` so the CPU-only build has it too.
pub use crate::scoreboard::weight_bytes_per_token;

/// BF16 K and V bytes read per cached position, all layers.
pub fn kv_bytes_per_position(cfg: &Config) -> usize {
    cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * cfg.head_dim() * 2
}

pub fn print_row(label: &str, timing: &Timing, bytes: usize, copy_gigabytes_per_second: f32) {
    let achieved = gigabytes_per_second(bytes, timing);
    println!("{label:<32} {:>10.2} µs {:>8.1} GB/s {:>6.1}%", timing.micros_per_call, achieved, 100.0 * achieved / copy_gigabytes_per_second);
}
```

- Median, not mean: one throttled run does not move it.
- `print_row` takes the measured copy bandwidth as 100%. Every later kernel is a percentage of it.

Code (`src/bin/gpu_bench.rs`, draft)

```rust
use std::path::PathBuf;
use cuda_core::{CudaContext, DeviceBuffer};
use loader::config::Config;
use loader::gpu::bench::{Timing, gigabytes_per_second, kv_bytes_per_position, print_row, time_kernel, weight_bytes_per_token};
use loader::gpu::{Kernels, launch_blocks, launch_per_element};

type BoxError = Box<dyn std::error::Error + Send + Sync>;

const DRAM_GIGABYTES_PER_SECOND: f32 = 448.0;
const COPY_ELEMENTS: usize = 64 << 20; // 256 MB of f32, far beyond the 4 MB L2

fn main() -> Result<(), BoxError> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: gpu_bench <model_dir>").into();
    let cfg = Config::load(&model_dir.join("config.json"))?;

    let weight_bytes = weight_bytes_per_token(&cfg);
    let kv_bytes_at_2048 = 2048 * kv_bytes_per_position(&cfg);
    let ceiling_ms = weight_bytes as f32 / (DRAM_GIGABYTES_PER_SECOND * 1e6);
    println!("weights per token: {:.1} MB, KV at 2048: {:.1} MB", weight_bytes as f32 / 1e6, kv_bytes_at_2048 as f32 / 1e6);
    println!("ceiling: {ceiling_ms:.2} ms/token = {:.0} tok/s", 1000.0 / ceiling_ms);

    let cuda_context = CudaContext::new(0)?;
    let stream = cuda_context.default_stream();
    let kernels = Kernels::load(&cuda_context)?;

    let empty_timing = time_kernel(&stream, 1000, || {
        // SAFETY: no arguments, no memory access.
        unsafe { kernels.bench.empty(stream.as_ref(), launch_blocks(1, 32, 0))? };
        Ok::<(), BoxError>(())
    })?;
    println!("launch cost: {:.2} µs", empty_timing.micros_per_call);

    let source = DeviceBuffer::<f32>::zeroed(&stream, COPY_ELEMENTS)?;
    let mut destination = DeviceBuffer::<f32>::zeroed(&stream, COPY_ELEMENTS)?;
    let copy_timing: Timing = time_kernel(&stream, 20, || {
        // SAFETY: one thread per element, both buffers COPY_ELEMENTS long.
        unsafe { kernels.bench.copy_f32(stream.as_ref(), launch_per_element(COPY_ELEMENTS, 256), &source, &mut destination)? };
        Ok::<(), BoxError>(())
    })?;
    let copy_bytes = 2 * COPY_ELEMENTS * 4;
    let copy_gigabytes_per_second = gigabytes_per_second(copy_bytes, &copy_timing);
    print_row("copy_f32 256 MB", &copy_timing, copy_bytes, copy_gigabytes_per_second);
    // later steps: GEMV table (10.6), attention table (10.7), end-to-end rows (10.13)
    Ok(())
}
```

- Add `pub bench: ops::bench::LoadedModule` to `Kernels` and `pub mod bench;` to `gpu/mod.rs`.

Code (`build.rs`, draft)

```rust
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_CUBLAS_BASELINE").is_some() {
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=cublasLt");
    }
}
```

Code (`src/bin/gemm_baseline.rs`, draft: cuBLASLt yardstick, hand-written FFI)

```rust
use std::ffi::c_void;
use std::path::PathBuf;
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use loader::config::Config;
use loader::gpu::bench::time_kernel;

type BoxError = Box<dyn std::error::Error + Send + Sync>;
type Status = i32;
type LtHandle = *mut c_void;
type MatmulDesc = *mut c_void;
type MatrixLayout = *mut c_void;
type MatmulPreference = *mut c_void;

const CUBLAS_STATUS_SUCCESS: Status = 0;
const CUBLAS_COMPUTE_32F: i32 = 68;
const CUDA_R_32F: i32 = 0;
const CUDA_R_16BF: i32 = 14;
const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;
const CUBLASLT_MATMUL_DESC_TRANSA: i32 = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: i32 = 4;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: i32 = 1;
const WORKSPACE_BYTES: usize = 32 << 20;

#[repr(C)]
#[derive(Clone, Copy)]
struct MatmulAlgo {
    opaque: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeuristicResult {
    algo: MatmulAlgo,
    workspace_size: usize,
    state: Status,
    waves_count: f32,
    reserved: [i32; 4],
}

unsafe extern "C" {
    fn cublasLtCreate(handle: *mut LtHandle) -> Status;
    fn cublasLtDestroy(handle: LtHandle) -> Status;
    fn cublasLtMatmulDescCreate(descriptor: *mut MatmulDesc, compute_type: i32, scale_type: i32) -> Status;
    fn cublasLtMatmulDescDestroy(descriptor: MatmulDesc) -> Status;
    fn cublasLtMatmulDescSetAttribute(descriptor: MatmulDesc, attribute: i32, value: *const c_void, value_bytes: usize) -> Status;
    fn cublasLtMatrixLayoutCreate(layout: *mut MatrixLayout, data_type: i32, rows: u64, cols: u64, leading_dim: i64) -> Status;
    fn cublasLtMatrixLayoutDestroy(layout: MatrixLayout) -> Status;
    fn cublasLtMatmulPreferenceCreate(preference: *mut MatmulPreference) -> Status;
    fn cublasLtMatmulPreferenceDestroy(preference: MatmulPreference) -> Status;
    fn cublasLtMatmulPreferenceSetAttribute(preference: MatmulPreference, attribute: i32, value: *const c_void, value_bytes: usize) -> Status;
    fn cublasLtMatmulAlgoGetHeuristic(
        handle: LtHandle, descriptor: MatmulDesc, a_layout: MatrixLayout, b_layout: MatrixLayout, c_layout: MatrixLayout,
        d_layout: MatrixLayout, preference: MatmulPreference, requested: i32, results: *mut HeuristicResult, returned: *mut i32,
    ) -> Status;
    fn cublasLtMatmul(
        handle: LtHandle, descriptor: MatmulDesc, alpha: *const c_void, a: *const c_void, a_layout: MatrixLayout,
        b: *const c_void, b_layout: MatrixLayout, beta: *const c_void, c: *const c_void, c_layout: MatrixLayout,
        d: *mut c_void, d_layout: MatrixLayout, algo: *const MatmulAlgo, workspace: *mut c_void, workspace_bytes: usize,
        stream: *mut c_void,
    ) -> Status;
}

fn check(status: Status, call_name: &str) -> Result<(), BoxError> {
    if status == CUBLAS_STATUS_SUCCESS { Ok(()) } else { Err(format!("{call_name} returned status {status}").into()) }
}

/// Row-major Y[M, N] = X[M, K] · W[N, K]ᵀ, computed as column-major Yᵀ = W · Xᵀ ("TN").
struct Gemm {
    descriptor: MatmulDesc,
    weight_layout: MatrixLayout,
    input_layout: MatrixLayout,
    output_layout: MatrixLayout,
    algorithm: MatmulAlgo,
}

impl Gemm {
    /// # Safety
    /// `handle` must be a live cuBLASLt handle.
    unsafe fn new(handle: LtHandle, token_rows: usize, out_features: usize, in_features: usize) -> Result<Self, BoxError> {
        let mut descriptor = std::ptr::null_mut();
        let mut weight_layout = std::ptr::null_mut();
        let mut input_layout = std::ptr::null_mut();
        let mut output_layout = std::ptr::null_mut();
        let mut preference = std::ptr::null_mut();
        let (transpose, no_transpose) = (CUBLAS_OP_T, CUBLAS_OP_N);
        let mut heuristic = std::mem::MaybeUninit::<HeuristicResult>::zeroed();
        let mut returned = 0;
        // SAFETY: every out-pointer is a valid local; attribute buffers live through each call.
        unsafe {
            check(cublasLtMatmulDescCreate(&mut descriptor, CUBLAS_COMPUTE_32F, CUDA_R_32F), "MatmulDescCreate")?;
            check(cublasLtMatmulDescSetAttribute(descriptor, CUBLASLT_MATMUL_DESC_TRANSA, (&raw const transpose).cast(), 4), "TRANSA")?;
            check(cublasLtMatmulDescSetAttribute(descriptor, CUBLASLT_MATMUL_DESC_TRANSB, (&raw const no_transpose).cast(), 4), "TRANSB")?;
            // W row-major [N, K] = column-major [K, N], leading dim K. Transposed by TRANSA.
            check(cublasLtMatrixLayoutCreate(&mut weight_layout, CUDA_R_16BF, in_features as u64, out_features as u64, in_features as i64), "layout W")?;
            // X row-major [M, K] = column-major [K, M] = Xᵀ.
            check(cublasLtMatrixLayoutCreate(&mut input_layout, CUDA_R_16BF, in_features as u64, token_rows as u64, in_features as i64), "layout X")?;
            // Yᵀ column-major [N, M] = Y row-major [M, N].
            check(cublasLtMatrixLayoutCreate(&mut output_layout, CUDA_R_32F, out_features as u64, token_rows as u64, out_features as i64), "layout Y")?;
            check(cublasLtMatmulPreferenceCreate(&mut preference), "PreferenceCreate")?;
            let workspace_bytes = WORKSPACE_BYTES as u64;
            check(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, (&raw const workspace_bytes).cast(), 8), "workspace")?;
            check(cublasLtMatmulAlgoGetHeuristic(handle, descriptor, weight_layout, input_layout, output_layout, output_layout, preference, 1, heuristic.as_mut_ptr(), &mut returned), "AlgoGetHeuristic")?;
            check(cublasLtMatmulPreferenceDestroy(preference), "PreferenceDestroy")?;
        }
        if returned == 0 {
            return Err("no cuBLASLt algorithm for this shape".into());
        }
        // SAFETY: returned == 1, so the heuristic slot was written.
        let algorithm = unsafe { heuristic.assume_init() }.algo;
        Ok(Gemm { descriptor, weight_layout, input_layout, output_layout, algorithm })
    }

    /// # Safety
    /// Buffers must match the shapes given to `new`. `workspace` must be WORKSPACE_BYTES long.
    unsafe fn run(&self, handle: LtHandle, stream: &CudaStream, weight: &DeviceBuffer<u16>, input: &DeviceBuffer<u16>,
                  output: &mut DeviceBuffer<f32>, workspace: &mut DeviceBuffer<u8>) -> Result<(), BoxError> {
        let (alpha, beta) = (1.0f32, 0.0f32);
        let output_pointer = output.cu_deviceptr() as *mut c_void;
        // SAFETY: device pointers come from live buffers of the right size (caller contract).
        unsafe {
            check(cublasLtMatmul(
                handle, self.descriptor, (&raw const alpha).cast(), weight.cu_deviceptr() as *const c_void, self.weight_layout,
                input.cu_deviceptr() as *const c_void, self.input_layout, (&raw const beta).cast(), output_pointer, self.output_layout,
                output_pointer, self.output_layout, &self.algorithm, workspace.cu_deviceptr() as *mut c_void, WORKSPACE_BYTES,
                stream.cu_stream() as *mut c_void,
            ), "Matmul")
        }
    }
}

impl Drop for Gemm {
    fn drop(&mut self) {
        // SAFETY: each handle was created in `new` and is destroyed once.
        unsafe {
            cublasLtMatrixLayoutDestroy(self.weight_layout);
            cublasLtMatrixLayoutDestroy(self.input_layout);
            cublasLtMatrixLayoutDestroy(self.output_layout);
            cublasLtMatmulDescDestroy(self.descriptor);
        }
    }
}

fn main() -> Result<(), BoxError> {
    let model_dir: PathBuf = std::env::args().nth(1).expect("usage: gemm_baseline <model_dir>").into();
    let cfg = Config::load(&model_dir.join("config.json"))?;
    let hidden_size = cfg.hidden_size;
    let kv_width = cfg.num_key_value_heads * cfg.head_dim();
    let intermediate_size = cfg.intermediate_size;
    let shapes = [
        ("qkv", hidden_size + 2 * kv_width, hidden_size),
        ("o", hidden_size, hidden_size),
        ("gate_up", 2 * intermediate_size, hidden_size),
        ("down", hidden_size, intermediate_size),
        ("logits", cfg.vocab_size, hidden_size),
    ];

    let cuda_context = CudaContext::new(0)?;
    let stream = cuda_context.default_stream();
    let mut handle = std::ptr::null_mut();
    // SAFETY: out-pointer is a valid local.
    check(unsafe { cublasLtCreate(&mut handle) }, "cublasLtCreate")?;
    let mut workspace = DeviceBuffer::<u8>::zeroed(&stream, WORKSPACE_BYTES)?;
    const BF16_ONE: u16 = 0x3f80;

    println!("{:<10} {:>5} {:>10} {:>9} {:>8}", "shape", "M", "µs", "GB/s", "TFLOPS");
    for (shape_name, out_features, in_features) in shapes {
        let weight = DeviceBuffer::from_host(&stream, &vec![BF16_ONE; out_features * in_features])?;
        for token_rows in [1usize, 32, 512] {
            let input = DeviceBuffer::from_host(&stream, &vec![BF16_ONE; token_rows * in_features])?;
            let mut output = DeviceBuffer::<f32>::zeroed(&stream, token_rows * out_features)?;
            // SAFETY: handle is live until cublasLtDestroy below.
            let gemm = unsafe { Gemm::new(handle, token_rows, out_features, in_features)? };
            let timing = time_kernel(&stream, 20, || {
                // SAFETY: buffers sized from the same shape as `gemm`.
                unsafe { gemm.run(handle, &stream, &weight, &input, &mut output, &mut workspace) }
            })?;
            let bytes = out_features * in_features * 2 + token_rows * in_features * 2 + token_rows * out_features * 4;
            let flops = 2.0 * (token_rows * out_features * in_features) as f32;
            println!("{shape_name:<10} {token_rows:>5} {:>10.2} {:>9.1} {:>8.2}", timing.micros_per_call,
                     bytes as f32 / (timing.micros_per_call * 1e3), flops / (timing.micros_per_call * 1e6));
        }
    }
    // SAFETY: no Gemm outlives this point.
    unsafe { cublasLtDestroy(handle) };
    Ok(())
}
```

- Same weight matrix every call: the 1.6 MB shapes sit in L2 and read too fast. Compare only the big shapes (gate_up, logits) against 10.6, or rotate copies as in the 10.6 bench.
- Workspace: cuBLASLt picks faster algorithms when it may use scratch memory.

Watch out

- L2 trap: re-running a kernel on a 1.6 MB matrix reads from L2 after the first call. Shows > 448 GB/s. Cycle through 8+ copies (> 32 MB) or time a whole layer.
- First launch includes module load. Warm up.
- Clocks boost and throttle. Run ≥ 100 ms total. Report median.
- Check every cuBLASLt return against `CUBLAS_STATUS_SUCCESS`.

Rust design

- `bench.rs` is not used by the forward pass. Only bins and tests.
- cuBLASLt FFI only in `gemm_baseline.rs`. Normal builds do not link cuBLAS.

Break it

- Time `copy_f32` on 1 MB instead of 256 MB. Expect: well above 448 GB/s. That is L2, not DRAM.
- Set `MEASURED_RUNS` to 1 and `WARMUP_CALLS` to 0. Expect: the first numbers jump around from run to run. The median and warm-up are what make the table trustworthy.

Check yourself

- Why does `copy_f32` count 2 x the buffer size as bytes moved?
AnswerEvery element is read once from `source` and written once to `destination`.
- Batch-1 decode on a GPU with twice the FLOPs and the same 448 GB/s: how much faster?
AnswerAbout the same. Batch-1 decode does ~1 FLOP per weight byte, far below the ~90 FLOP/byte ridge, so bandwidth sets the speed.

Done when

- [x] `gpu_bench` prints bytes per token and ceiling tok/s from `Config`.
- [x] Launch cost: 1.23 µs. Copy bandwidth: 349 GB/s (event timing); ~407 GB/s, 93.6% DRAM under `ncu`.
- [x] cuBLASLt table for all shapes at M = 1, 32, 512.

Measured on RTX 3070

```text
weights per token: 987.9 MB, KV at 2048: 25.2 MB
ceiling: 2.21 ms/token = 453 tok/s
launch cost: 1.23 µs
copy_f32 256 MB                     1534.40 µs    349.9 GB/s  100.0%
```

```text
shape          M         µs      GB/s   TFLOPS
qkv            1       9.93     208.5     0.21
qkv           32       9.27     244.9     7.13
qkv          512      43.84     121.8    24.11
o              1       7.05     228.5     0.23
o             32       8.82     201.5     5.82
o            512      57.80      75.4    14.22
gate_up        1      46.03     379.6     0.38
gate_up       32      67.07     279.3     8.32
gate_up      512     304.03     125.9    29.36
down           1      24.77     352.4     0.35
down          32      33.02     276.8     8.45
down         512     171.98      90.3    25.95
logits         1     763.24     357.5     0.36
logits        32     813.56     358.6    10.71
logits       512    3980.19     146.8    35.02
```

Observations

- `copy_f32` under `ncu --set roofline`: 1.32 ms, DRAM throughput 93.6%, compute 18%. On the memory roof; the event-timed 349 GB/s understates it.
- cuBLASLt `logits` M = 1 (357 GB/s, 272 MB, no L2 help) beats the copy number. Treat copy as a floor for 100%, not the roof.
- cuBLASLt qkv M = 1: CUTLASS `wmma` 32x32 tile, grid 8x5 = 40 blocks of 128 threads, 0.43 waves, DRAM 55%. Too few bytes in flight. Small batch-1 shapes (qkv, o, down) are where a hand GEMV (10.6) can win.
- M = 1 to 32 is nearly free (qkv 9.9 to 9.3 µs, logits 763 to 814 µs for 32x the work): memory-bound. Case for 10.12.
- M = 512 crosses the ridge: logits 35 TFLOPS, ~87% of tensor peak. `o` stays at 14 TFLOPS: too small to fill 46 SMs.
- Profiling: `ncu` is `/usr/local/cuda/bin/ncu`, needs `sudo -E` (driver `RmProfilingAdminOnly: 1`), writes `.ncu-repz`. Use `--filter-mode per-launch-config --launch-skip 3 --launch-count 1` for one launch per shape; plain `--launch-count` only reaches the first shape. Launch cost reads ~21 µs under `ncu`: profiler overhead.

## Step 10.3: Upload weights, allocate GPU state

Why

- Upload once. Kernels read fixed device addresses. CUDA graphs (10.9) need fixed addresses.
- Layout decides coalescing and wide loads. Wrong alignment = scalar loads forever.

Files

- Update: `src/weights.rs` (`read_bf16_bits`), `src/gpu/mod.rs` (`pub mod weights; pub mod model;`).
- New: `src/gpu/weights.rs` (`GpuMatrix`, `GpuLayer`, `GpuModel::upload`), `src/gpu/model.rs` (`GpuState::new`).

How

- Memory hierarchy, fastest first:
  - Registers: per thread. 64K x 4 B per SM.
  - Shared memory: per block. Up to 100 KB per SM. 32 banks x 4 B.
  - L1: shares the 128 KB with shared memory.
  - L2: 4 MB, whole GPU.
  - DRAM: 8 GB, 448 GB/s.
- Weights live in DRAM, streamed once per token. Activations (896 f32 = 3.5 KB) stay in L2; copy to shared memory when a block reuses them.
- Weights stay BF16, as `u16` bits. `DeviceBuffer<T>` needs `T: DeviceCopy`, implemented only for primitives. Orphan rule forbids implementing it for `half::bf16`.

What to do

1. `weights.rs`: `pub fn read_bf16_bits(checkpoint: &SafeTensors, tensor_name: &str, expected_shape: &[usize]) -> Result<Vec<u16>>`. Same dtype and shape checks as `read_bf16_vec`, no f32 conversion.
2. `gpu/weights.rs`:
  - `GpuMatrix { offset, rows, cols }`: position inside the arena.
  - `GpuLayer`: `qkv: GpuMatrix` (`[1152, 896]`: q rows, then k, then v), `qkv_bias: DeviceBuffer<f32>`, `o`, `gate_up` (`[9728, 896]`), `down`, `attn_norm`, `mlp_norm` (f32 buffers).
  - `GpuModel { cfg, arena: DeviceBuffer<u16>, token_embeddings: GpuMatrix, layers: Vec<GpuLayer>, final_norm }`.
  - `GpuModel::upload(dir, stream) -> Result<Self>`: read file, build one host `Vec<u16>` with every matrix, each start rounded up to 128 B, one `DeviceBuffer::from_host`. Norms and biases via existing `read_bf16_vec`.
3. `gpu/model.rs`: `GpuState::new(model, max_ctx, stream)`. f32 scratch: `residual`, `normed`, `qkv`, `attn`, `gate_up`, `block_out`, `logits`. BF16 KV cache per layer `[max_ctx, kv_heads, head_dim]` as `DeviceBuffer<u16>`. RoPE cos/sin table (filled in 10.4).
4. `tests/gpu_ops.rs`: download one matrix from the arena, compare bits with the file.

Hardware map

- 128-bit load needs a 16-byte aligned address.
- Row strides: 896 x 2 B = 1792 B = 14 x 128 B. 4864 x 2 B = 9728 B = 76 x 128 B. Every row starts 128 B aligned if the matrix does.
- DRAM sector 32 B, cache line 128 B. A warp reading 32 x 16 B contiguous = 512 B = 4 full lines.

Rust to GPU

- `DeviceBuffer<u16>` = `cuMemAlloc` pointer + length. Kernel sees `&[u16]`.
- Matrix in the arena: pass `(arena, offset)` to the kernel, unless `cuda-core` 0.3.1 has sub-buffer views (check).
- Wide loads: `cuda_device::vector`. The element type's alignment decides the load width, not the loop shape. `vector::as_vectors` checks alignment once. Example `vectorization`.

Code (upload one tensor as raw BF16 bits)

Verified on RTX 3070 (variable names since aligned with the naming rules).

```rust
use cuda_core::{CudaContext, DeviceBuffer};

let cuda_context = CudaContext::new(0)?;
let stream = cuda_context.default_stream();

// tensor_bytes: &[u8] for one tensor, from `checkpoint.tensor(tensor_name)?.data()`
let weight_bits: Vec<u16> = tensor_bytes
    .chunks_exact(2)
    .map(|bf16_bytes| u16::from_le_bytes([bf16_bytes[0], bf16_bytes[1]]))
    .collect();
let weight_device = DeviceBuffer::from_host(&stream, &weight_bits)?; // DeviceBuffer<u16>
```

Code (`src/weights.rs` change, draft: one checker, two readers)

```rust
fn checked_bf16_tensor<'data>(checkpoint: &'data SafeTensors, tensor_name: &str, expected_shape: &[usize]) -> Result<TensorView<'data>> {
    let stored_tensor = checkpoint.tensor(tensor_name)?;
    if stored_tensor.dtype() != Dtype::BF16 {
        return Err(Error::Dtype(format!("{tensor_name}:{:?}", stored_tensor.dtype())));
    }
    if stored_tensor.shape() != expected_shape {
        return Err(Error::Shape(format!("{tensor_name}: got {:?}, want {expected_shape:?}", stored_tensor.shape())));
    }
    Ok(stored_tensor)
}

pub fn read_bf16_vec(checkpoint: &SafeTensors, tensor_name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    Ok(checked_bf16_tensor(checkpoint, tensor_name, expected_shape)?.data().chunks_exact(2).map(|bf16_bytes|
    bf16::from_le_bytes([bf16_bytes[0], bf16_bytes[1]]).to_f32()).collect())
}

/// Same checks as `read_bf16_vec`, but keeps the raw BF16 bits for upload.
pub fn read_bf16_bits(checkpoint: &SafeTensors, tensor_name: &str, expected_shape: &[usize]) -> Result<Vec<u16>> {
    Ok(checked_bf16_tensor(checkpoint, tensor_name, expected_shape)?.data().chunks_exact(2).map(|bf16_bytes|
    u16::from_le_bytes([bf16_bytes[0], bf16_bytes[1]])).collect())
}
```

- Import `safetensors::tensor::TensorView`. `read_bf16_vec` becomes `pub`: the GPU upload reads norms and biases with it.

Code (`src/gpu/weights.rs`, draft)

```rust
use std::path::Path;
use cuda_core::{CudaStream, DeviceBuffer};
use safetensors::SafeTensors;
use crate::config::Config;
use crate::error::Result;
use crate::weights::{read_bf16_bits, read_bf16_vec};

/// 128 bytes = 64 BF16 values. Every matrix starts on this boundary.
const ARENA_ALIGN_ELEMENTS: usize = 64;

/// A matrix inside the arena: element offset and shape. Row-major [rows, cols].
#[derive(Clone, Copy, Debug)]
pub struct GpuMatrix {
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
}

impl GpuMatrix {
    pub fn byte_count(&self) -> usize {
        self.rows * self.cols * 2
    }
}

pub struct GpuLayer {
    pub attn_norm: DeviceBuffer<f32>,
    pub qkv: GpuMatrix,               // [q_rows + 2 * kv_width, hidden]: q rows, then k, then v
    pub qkv_bias: DeviceBuffer<f32>,
    pub o: GpuMatrix,
    pub mlp_norm: DeviceBuffer<f32>,
    pub gate_up: GpuMatrix,           // [2 * intermediate, hidden]: gate rows, then up (10.10 interleaves)
    pub down: GpuMatrix,
}

pub struct GpuModel {
    pub cfg: Config,
    pub arena: DeviceBuffer<u16>,
    pub token_embeddings: GpuMatrix,
    pub layers: Vec<GpuLayer>,
    pub final_norm: DeviceBuffer<f32>,
    /// One zero. `linear` adds `bias.get(row)`, so this buffer means "no bias".
    pub no_bias: DeviceBuffer<f32>,
}

/// Host staging: all BF16 matrices back to back, each start padded to 128 B.
struct ArenaBuilder {
    bits: Vec<u16>,
}

impl ArenaBuilder {
    /// Appends row blocks stacked vertically as one matrix.
    fn push_matrix(&mut self, row_blocks: &[Vec<u16>], rows: usize, cols: usize) -> GpuMatrix {
        let offset = self.bits.len().next_multiple_of(ARENA_ALIGN_ELEMENTS);
        self.bits.resize(offset, 0);
        for row_block in row_blocks {
            self.bits.extend_from_slice(row_block);
        }
        assert_eq!(self.bits.len() - offset, rows * cols, "matrix size does not match shape");
        GpuMatrix { offset, rows, cols }
    }
}

impl GpuModel {
    pub fn upload(dir: &Path, stream: &CudaStream) -> Result<Self> {
        let cfg = Config::load(&dir.join("config.json"))?;
        let checkpoint_bytes = std::fs::read(dir.join("model.safetensors"))?;
        let checkpoint = SafeTensors::deserialize(&checkpoint_bytes)?;
        let hidden_size = cfg.hidden_size;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim();
        let intermediate_size = cfg.intermediate_size;

        let mut arena = ArenaBuilder { bits: Vec::new() };
        let embedding_bits = read_bf16_bits(&checkpoint, "model.embed_tokens.weight", &[cfg.vocab_size, hidden_size])?;
        let token_embeddings = arena.push_matrix(&[embedding_bits], cfg.vocab_size, hidden_size);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer_index in 0..cfg.num_hidden_layers {
            let layer_prefix = format!("model.layers.{layer_index}");
            let weight_bits = |module: &str, rows, cols| read_bf16_bits(&checkpoint, &format!("{layer_prefix}.{module}.weight"), &[rows, cols]);
            let f32_vec = |tensor_suffix: &str, element_count| read_bf16_vec(&checkpoint, &format!("{layer_prefix}.{tensor_suffix}"), &[element_count]);
            let upload_f32 = |values: Vec<f32>| DeviceBuffer::from_host(stream, &values);

            let qkv = arena.push_matrix(&[
                weight_bits("self_attn.q_proj", hidden_size, hidden_size)?,
                weight_bits("self_attn.k_proj", kv_width, hidden_size)?,
                weight_bits("self_attn.v_proj", kv_width, hidden_size)?,
            ], hidden_size + 2 * kv_width, hidden_size);
            let mut qkv_bias = f32_vec("self_attn.q_proj.bias", hidden_size)?;
            qkv_bias.extend(f32_vec("self_attn.k_proj.bias", kv_width)?);
            qkv_bias.extend(f32_vec("self_attn.v_proj.bias", kv_width)?);
            let o = arena.push_matrix(&[weight_bits("self_attn.o_proj", hidden_size, hidden_size)?], hidden_size, hidden_size);
            let gate_up = arena.push_matrix(&[
                weight_bits("mlp.gate_proj", intermediate_size, hidden_size)?,
                weight_bits("mlp.up_proj", intermediate_size, hidden_size)?,
            ], 2 * intermediate_size, hidden_size);
            let down = arena.push_matrix(&[weight_bits("mlp.down_proj", hidden_size, intermediate_size)?], hidden_size, intermediate_size);

            layers.push(GpuLayer {
                attn_norm: upload_f32(f32_vec("input_layernorm.weight", hidden_size)?)?,
                qkv,
                qkv_bias: upload_f32(qkv_bias)?,
                o,
                mlp_norm: upload_f32(f32_vec("post_attention_layernorm.weight", hidden_size)?)?,
                gate_up,
                down,
            });
        }
        let final_norm = DeviceBuffer::from_host(stream, &read_bf16_vec(&checkpoint, "model.norm.weight", &[hidden_size])?)?;

        let arena_device = DeviceBuffer::from_host(stream, &arena.bits)?;
        assert_eq!(arena_device.cu_deviceptr() % 128, 0, "arena base not 128 B aligned");
        let no_bias = DeviceBuffer::from_host(stream, &[0.0f32])?;
        Ok(GpuModel { cfg, arena: arena_device, token_embeddings, layers, final_norm, no_bias })
    }
}
```

- One allocation for all weights. Offsets are multiples of 64 elements, and `cuMemAlloc` returns 256 B aligned memory, so every matrix start is 128 B aligned.
- The host `Vec<u16>` peaks at ~988 MB plus the file bytes. Fine on this machine. Pinned staging comes later if upload time matters.

Code (`src/gpu/model.rs`, draft: state only, `forward` lands in 10.8)

```rust
use cuda_core::{CudaStream, DeviceBuffer};
use crate::error::Result;
use crate::gpu::weights::GpuModel;

/// Mirrors `State`. Every buffer is allocated once, at a fixed device address.
pub struct GpuState {
    pub max_ctx: usize,
    pub residual: DeviceBuffer<f32>,       // [hidden]
    pub normed: DeviceBuffer<f32>,         // [hidden], CPU: scratch_residual
    pub qkv: DeviceBuffer<f32>,            // [hidden + 2 * kv_width]
    pub attn: DeviceBuffer<f32>,           // [hidden]
    pub block_out: DeviceBuffer<f32>,      // [hidden], o_proj and down output
    pub gate_up: DeviceBuffer<f32>,        // [2 * intermediate]; silu_mul writes the first half
    pub logits: DeviceBuffer<f32>,         // [vocab]
    pub k_cache: Vec<DeviceBuffer<u16>>,   // per layer [max_ctx, kv_heads, head_dim] BF16
    pub v_cache: Vec<DeviceBuffer<u16>>,
    pub rope_table: DeviceBuffer<f32>,     // [max_ctx, head_dim / 2, (cos, sin)], filled in 10.4
    pub position: usize,
    pub position_offset: usize,
}

impl GpuState {
    pub fn new(model: &GpuModel, max_ctx: usize, stream: &CudaStream) -> Result<Self> {
        let cfg = &model.cfg;
        let hidden_size = cfg.hidden_size;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim();
        let zeros_f32 = |element_count| DeviceBuffer::<f32>::zeroed(stream, element_count);
        let cache_layers = || (0..cfg.num_hidden_layers)
            .map(|_| DeviceBuffer::<u16>::zeroed(stream, max_ctx * kv_width))
            .collect::<std::result::Result<Vec<_>, _>>();
        Ok(GpuState {
            max_ctx,
            residual: zeros_f32(hidden_size)?,
            normed: zeros_f32(hidden_size)?,
            qkv: zeros_f32(hidden_size + 2 * kv_width)?,
            attn: zeros_f32(hidden_size)?,
            block_out: zeros_f32(hidden_size)?,
            gate_up: zeros_f32(2 * cfg.intermediate_size)?,
            logits: zeros_f32(cfg.vocab_size)?,
            k_cache: cache_layers()?,
            v_cache: cache_layers()?,
            rope_table: zeros_f32(max_ctx * cfg.head_dim())?,
            position: 0,
            position_offset: 0,
        })
    }
}
```

Code (`tests/gpu_ops.rs` addition, draft)

```rust
#[test]
fn arena_round_trip_matches_file() -> TestResult {
    let (_cuda_context, stream, _kernels) = gpu_setup()?;
    let model_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/qwen2.5-0.5b-instruct");
    let model = GpuModel::upload(&model_dir, &stream)?;
    let arena = model.arena.to_host_vec(&stream)?;

    let checkpoint_bytes = std::fs::read(model_dir.join("model.safetensors"))?;
    let checkpoint = safetensors::SafeTensors::deserialize(&checkpoint_bytes)?;
    let hidden_size = model.cfg.hidden_size;
    let file_q_proj = read_bf16_bits(&checkpoint, "model.layers.3.self_attn.q_proj.weight", &[hidden_size, hidden_size])?;
    let file_down = read_bf16_bits(&checkpoint, "model.layers.3.mlp.down_proj.weight", &[hidden_size, model.cfg.intermediate_size])?;

    let qkv = model.layers[3].qkv;
    assert_eq!(&arena[qkv.offset..qkv.offset + file_q_proj.len()], &file_q_proj[..]);
    let down = model.layers[3].down;
    assert_eq!(&arena[down.offset..down.offset + file_down.len()], &file_down[..]);
    for layer in &model.layers {
        for matrix in [layer.qkv, layer.o, layer.gate_up, layer.down] {
            assert_eq!(matrix.offset % 64, 0);
        }
    }
    Ok(())
}
```

- Imports: `loader::gpu::weights::GpuModel`, `loader::weights::read_bf16_bits`.
- Downloads the whole arena (~1 GB). Slow but simple; only this test does it.

Watch out

- f32 KV at 2048 ctx = 49 MB read per token. BF16 halves it. BF16 from the start (ROADMAP).
- `GpuModel::upload` reads the file directly. Do not build the f32 CPU `Model` (~2 GB RAM) too, except in tests.
- Upload from pageable memory is slow. `PinnedHostBuffer` staging speeds it up. Not needed first.
- VRAM: weights 988 MB + KV 25 MB at 2048 + logits 608 KB. << 8 GB.

Rust design

- Field names mirror `Layer` and `Model`. Fused fields (`qkv`, `gate_up`) are the only differences.
- Shapes from `Config`, asserted at upload. Every matrix start asserted 128 B aligned.
- `GpuState` preallocates everything, like `State::new`. No allocation in the token loop.

Break it

- Set `ARENA_ALIGN_ELEMENTS` to 1. Expect: the alignment asserts fire. Silence them and in 10.6 the wide rungs return zeros: `as_vectors` refuses misaligned slices.
- Read the bits with `u16::from_be_bytes`. Expect: the round-trip test still passes (both sides use the same reader), but `embed_lookup_matches_cpu` (10.4) fails. A test that compares a function with itself proves nothing.

Check yourself

- Why one arena for all weights instead of one `DeviceBuffer` per matrix?
AnswerOne allocation, fixed addresses for graphs (10.9), and full control of alignment. Every kernel takes the same arena plus an offset.
- Why are weights `u16` on the device, not `half::bf16`?
Answer`DeviceBuffer` needs `T: DeviceCopy`, implemented only for primitives, and the orphan rule forbids implementing a foreign trait for a foreign type. The kernel only needs the bits anyway.

Done when

- [ ] `nvidia-smi` jump ~1 GB after upload.
- [ ] Round trip test: downloaded bits equal the file.
- [ ] Alignment asserts pass.

## Step 10.4: Elementwise kernels

Why

- Simplest kernels after `residual_add`. Each is launch-bound. Correct now, fused in 10.10.

Files

- Update: `src/gpu/kernels/mod.rs` (`elementwise::embed_lookup`, `silu_mul`, `rope`, `kv_write`), `src/gpu/model.rs` (fill RoPE table in `GpuState::new`), `tests/gpu_ops.rs`.

What to do

1. `embed_lookup(arena, embed_offset, token_id, residual)`: row `token_id` of `token_embeddings`, BF16 to f32. One thread per element.
2. `silu_mul(gate_up, intermediate_size)`: gate is the first half of `gate_up`, up the second. `gate[i] = silu(gate[i]) * up[i]`. One thread per element (4864).
3. `rope(q, k, cos_sin_table, pos)`: one thread per pair `(j, j + 32)`. q: 14 heads x 32 = 448 threads. k: 2 x 32 = 64.
4. `GpuState::new`: cos/sin table `[max_ctx, head_dim / 2]`, computed on the host with the same f32 formula as `ops::rope`. Angles then match CPU bit for bit.
5. `kv_write(k, v, k_cache, v_cache, pos)`: f32 rounded to BF16, stored at row `pos`.
6. Tests: same random input to CPU op and kernel, `assert_close`. ~1e-6 relative for `silu` and `rope`.

Hardware map

- Grid: elements / 256 rounded up. 1 to 19 blocks. GPU mostly idle. Time ≈ launch cost.
- RoPE: thread j reads `j` and `j + 32` of one head. Two coalesced 128 B reads per warp.
- KV write: one warp per 64-wide head. 64 f32 in, 64 BF16 (128 B) out.

Rust to GPU

- `cuda_device::convert::bf16_to_f32(bits: u16) -> f32` for loads.
- `convert::cvt_bf16x2_f32(lo, hi) -> u32` packs two f32 into two BF16 (round to nearest even). `convert::cvt_f32x2_bf16x2(packed) -> (f32, f32)` unpacks.
- `f32::exp` in a kernel: check what it lowers to (libdevice or fast approximation). Example `libdevice_math`.
- `pos: u32` = plain `.param` argument (until 10.9 moves it to device memory).

Code (`src/gpu/kernels/mod.rs`, add to `elementwise`, draft)

```rust
        use cuda_device::convert;

        /// residual = row `token_id` of the BF16 embedding matrix, widened to f32.
        #[kernel]
        pub fn embed_lookup(arena: &[u16], embed_offset: usize, token_id: u32, mut residual: DisjointSlice<f32>) {
            let index = thread::index_1d();
            let element = index.get();
            let hidden_size = residual.len();
            if let Some(residual_value) = residual.get_mut(index) {
                *residual_value = convert::bf16_to_f32(arena[embed_offset + token_id as usize * hidden_size + element]);
            }
        }

        /// gate_up[i] = silu(gate_up[i]) * gate_up[intermediate_size + i]. In place, first half.
        #[kernel]
        pub fn silu_mul(mut gate_up: DisjointSlice<f32>, intermediate_size: u32) {
            let element = thread::index_1d().get();
            let intermediate_size = intermediate_size as usize;
            if element >= intermediate_size {
                return;
            }
            // SAFETY: only this thread touches gate_up[element] and gate_up[intermediate_size + element].
            unsafe {
                let gate = *gate_up.get_unchecked_mut(element);
                let up = *gate_up.get_unchecked_mut(intermediate_size + element);
                *gate_up.get_unchecked_mut(element) = gate / (1.0 + (-gate).exp()) * up;
            }
        }

        /// RoPE on q and k heads in place. q heads and k heads sit back to back at the start
        /// of `qkv`, so one flat loop covers both. One thread per (head, pair j): rotates
        /// elements j and j + head_dim / 2 of that head.
        #[kernel]
        pub fn rope(mut qkv: DisjointSlice<f32>, rope_table: &[f32], rope_pos: u32, rotated_heads: u32, head_dim: u32) {
            let pair_index = thread::index_1d().get();
            let head_dim = head_dim as usize;
            let half = head_dim / 2;
            if pair_index >= rotated_heads as usize * half {
                return;
            }
            let head = pair_index / half;
            let pair_in_head = pair_index % half;
            let first = head * head_dim + pair_in_head;
            let second = first + half;
            let table_index = (rope_pos as usize * half + pair_in_head) * 2;
            let (cosine, sine) = (rope_table[table_index], rope_table[table_index + 1]);
            // SAFETY: (head, pair) is unique per thread, so `first` and `second` are owned by this thread.
            unsafe {
                let x = *qkv.get_unchecked_mut(first);
                let y = *qkv.get_unchecked_mut(second);
                *qkv.get_unchecked_mut(first) = x * cosine - y * sine;
                *qkv.get_unchecked_mut(second) = y * cosine + x * sine;
            }
        }

        /// Rounds this token's k and v (after RoPE) to BF16, stores them at cache row `pos`.
        #[kernel]
        pub fn kv_write(qkv: &[f32], hidden_size: u32, pos: u32, mut k_cache: DisjointSlice<u16>, mut v_cache: DisjointSlice<u16>) {
            let element = thread::index_1d().get();
            let hidden_size = hidden_size as usize;
            let kv_width = (qkv.len() - hidden_size) / 2;
            if element >= kv_width {
                return;
            }
            let cache_index = pos as usize * kv_width + element;
            let k_value = qkv[hidden_size + element];
            let v_value = qkv[hidden_size + kv_width + element];
            // SAFETY: cache_index is unique per thread and inside row `pos`.
            unsafe {
                *k_cache.get_unchecked_mut(cache_index) = convert::f32_to_bf16_rne(k_value);
                *v_cache.get_unchecked_mut(cache_index) = convert::f32_to_bf16_rne(v_value);
            }
        }
```

- `rope_pos` = `pos + position_offset`. The cache row in `kv_write` stays `pos`, same split as the CPU gauge check.
- `get_mut` only takes the thread's own index. Kernels that write other slots (pairs, cache rows) use `get_unchecked_mut` and state why no two threads collide.
- `f32_to_bf16_rne` rounds to nearest even, like `half::bf16::from_f32`. The plain `f32_to_bf16` truncates: biased, avoid for the cache.

Code (`src/gpu/model.rs`, RoPE table in `GpuState::new`, draft)

```rust
/// cos and sin per (position, pair), same f32 formula as `ops::rope`, so angles match bit for bit.
fn rope_table(max_ctx: usize, head_dim: usize, theta: f32) -> Vec<f32> {
    let half = head_dim / 2;
    let mut table = Vec::with_capacity(max_ctx * head_dim);
    for pos in 0..max_ctx {
        for pair_in_head in 0..half {
            let freq = theta.powf(-((2 * pair_in_head) as f32) / head_dim as f32);
            let (sine, cosine) = (freq * pos as f32).sin_cos();
            table.push(cosine);
            table.push(sine);
        }
    }
    table
}

// in GpuState::new:
            rope_table: DeviceBuffer::from_host(stream, &rope_table(max_ctx, cfg.head_dim(), cfg.rope_theta))?,
```

Code (`tests/gpu_ops.rs` additions, draft)

```rust
use half::bf16;
use loader::gpu::launch_per_element;
use loader::gpu::model::rope_table;
use loader::ops;

fn to_bf16_bits(values: &[f32]) -> Vec<u16> {
    values.iter().map(|value| bf16::from_f32(*value).to_bits()).collect()
}

#[test]
fn embed_lookup_matches_cpu() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let (vocab_size, hidden_size, token_id) = (100, 896, 37u32);
    let embedding_bits = to_bf16_bits(&random_vec(vocab_size * hidden_size, 3));
    let embed_offset = 64; // non-zero offset, like a matrix inside the arena
    let mut arena = vec![0u16; embed_offset];
    arena.extend_from_slice(&embedding_bits);
    let arena_device = DeviceBuffer::from_host(&stream, &arena)?;
    let mut residual = DeviceBuffer::<f32>::zeroed(&stream, hidden_size)?;

    // SAFETY: one thread per residual element; reads stay inside row `token_id`.
    unsafe { kernels.elementwise.embed_lookup(stream.as_ref(), launch_per_element(hidden_size, 256), &arena_device, embed_offset, token_id, &mut residual)? };

    let row_start = token_id as usize * hidden_size;
    let want: Vec<f32> = embedding_bits[row_start..row_start + hidden_size].iter().map(|bits| bf16::from_bits(*bits).to_f32()).collect();
    assert_close("embed_lookup", &residual.to_host_vec(&stream)?, &want, 0.0, 0.0);
    Ok(())
}

#[test]
fn silu_mul_matches_cpu() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let intermediate_size = 4864;
    let gate_up = random_vec(2 * intermediate_size, 4);
    let mut gate_up_device = DeviceBuffer::from_host(&stream, &gate_up)?;
    // SAFETY: one thread per gate element; each writes only its own slot.
    unsafe { kernels.elementwise.silu_mul(stream.as_ref(), launch_per_element(intermediate_size, 256), &mut gate_up_device, intermediate_size as u32)? };

    let want: Vec<f32> = (0..intermediate_size).map(|index| ops::silu(gate_up[index]) * gate_up[intermediate_size + index]).collect();
    let got = gate_up_device.to_host_vec(&stream)?;
    assert_close("silu_mul", &got[..intermediate_size], &want, 1e-7, 1e-6);
    Ok(())
}

#[test]
fn rope_matches_cpu() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let (hidden_size, kv_width, head_dim, max_ctx, theta) = (896, 128, 64, 2048, 1_000_000.0f32);
    let rotated_heads = (hidden_size + kv_width) / head_dim;
    let table = rope_table(max_ctx, head_dim, theta);
    let table_device = DeviceBuffer::from_host(&stream, &table)?;
    for pos in [0usize, 1, 2047] {
        let qkv = random_vec(hidden_size + 2 * kv_width, 5 + pos as u64);
        let mut qkv_device = DeviceBuffer::from_host(&stream, &qkv)?;
        // SAFETY: one thread per (head, pair); each owns its two elements.
        unsafe { kernels.elementwise.rope(stream.as_ref(), launch_per_element(rotated_heads * head_dim / 2, 256), &mut qkv_device, &table_device, pos as u32, rotated_heads as u32, head_dim as u32)? };

        let mut want = qkv.clone();
        for head in want[..rotated_heads * head_dim].chunks_exact_mut(head_dim) {
            ops::rope(head, pos, theta);
        }
        assert_close(&format!("rope pos {pos}"), &qkv_device.to_host_vec(&stream)?, &want, 1e-6, 1e-6);
    }
    Ok(())
}

#[test]
fn kv_write_rounds_to_bf16() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let (hidden_size, kv_width, max_ctx, pos) = (896, 128, 16, 5);
    let qkv = random_vec(hidden_size + 2 * kv_width, 6);
    let qkv_device = DeviceBuffer::from_host(&stream, &qkv)?;
    let mut k_cache = DeviceBuffer::<u16>::zeroed(&stream, max_ctx * kv_width)?;
    let mut v_cache = DeviceBuffer::<u16>::zeroed(&stream, max_ctx * kv_width)?;
    // SAFETY: one thread per kv element; row `pos` < max_ctx.
    unsafe { kernels.elementwise.kv_write(stream.as_ref(), launch_per_element(kv_width, 128), &qkv_device, hidden_size as u32, pos as u32, &mut k_cache, &mut v_cache)? };

    let k_row = &k_cache.to_host_vec(&stream)?[pos * kv_width..(pos + 1) * kv_width];
    let v_row = &v_cache.to_host_vec(&stream)?[pos * kv_width..(pos + 1) * kv_width];
    assert_eq!(k_row, &to_bf16_bits(&qkv[hidden_size..hidden_size + kv_width])[..]);
    assert_eq!(v_row, &to_bf16_bits(&qkv[hidden_size + kv_width..])[..]);
    Ok(())
}
```

- `rope_table` must be `pub` in `gpu/model.rs` for the test.
- `rope_matches_cpu` checks pos 0 (identity), 1, and 2047 (largest angles, where f32 `sin_cos` error shows).

Watch out

- RoPE pairs `(j, j + 32)`, not `(2j, 2j + 1)`. After bias. q and k only.
- BF16 KV vs CPU f32 KV: attention will differ ~1e-3. 10.7 adds a CPU reference that rounds K and V to BF16.

Rust design

- Kernel names match CPU ops: `rope`, `silu_mul`, `residual_add`.

Break it

- In `rope`, pair `(2j, 2j + 1)` instead of `(j, j + head_dim / 2)`. Expect: `rope_matches_cpu` fails at pos 1 and 2047, passes at pos 0. In the full model (10.8) this gives fluent but wrong text.
- In `kv_write`, use `f32_to_bf16` (truncate) instead of `f32_to_bf16_rne`. Expect: about half the cache values differ by one BF16 step. Small per value, but a bias in one direction that adds up over 24 layers.

Check yourself

- Why does `rope` take `pos + position_offset` while `kv_write` takes plain `pos`?
AnswerThe gauge check (Step 9) shifts the rotation index but keeps the storage row. Same split as the CPU `State::position_offset`.
- Every kernel in this step takes about the same time, whatever its size. Why?
AnswerEach moves a few KB: nanoseconds of work. The ~3 µs launch dominates. Fusion (10.10) is the fix, not faster kernels.

Done when

- [ ] Each kernel matches its CPU op within the stated tolerance.
- [ ] RoPE matches at pos 0, 1, 2047.

## Step 10.5: Reductions: RMSNorm, softmax, argmax

Why

- First kernels where threads cooperate. Warp shuffles, shared memory, barriers.
- Same pattern returns in attention (10.7), sampling (10.9), fused GEMV (10.10).

Files

- New: `src/gpu/kernels/device.rs` (`warp_sum`, `warp_max`, `block_sum`, `block_max`).
- Update: `src/gpu/mod.rs` (`pub mod device;`), `src/gpu/kernels/mod.rs` (`reduce::rmsnorm`, `softmax`, `argmax`), `tests/gpu_ops.rs`.

How

- Two-level block reduction:
  1. Each thread sums a strided slice (thread t: elements t, t + 256, ...).
  2. Warp sum: `shuffle_xor` butterfly 16, 8, 4, 2, 1. Every lane ends with the warp total.
  3. Lane 0 of each warp writes its total to shared memory. `sync_threads()`.
  4. Warp 0 reduces the 8 partials, writes the block total to shared. `sync_threads()`.
  5. Every thread reads the total.

What to do

1. `device.rs`: `warp_sum(value) -> f32`, `warp_max(value) -> f32`, `block_sum(value, partials) -> f32`, `block_max`. Plain fns.
2. `reduce::rmsnorm(input, weight, eps, output)`: one block per row.
3. `reduce::softmax(row)`: `block_max`, then `block_sum` of `exp(x - max)`, then divide.
4. `reduce::argmax(logits, result)`: (value, index) pairs. One block of 1024 threads first, ~149 values each.
5. Tests vs `ops::rmsnorm`, `ops::softmax`, `sampler` argmax.
6. `cargo oxide sanitize`, or `compute-sanitizer --tool racecheck` and `--tool synccheck`.

Hardware map

- RMSNorm decode: grid 1 block. Block 256 threads = 8 warps. 896 / 256 = 3.5 elements per thread. Shared: 8 f32 = 32 B.
- 1 SM busy, 45 idle. Pure latency. Real fix: fuse into the GEMV (10.10).
- Shuffle moves registers between lanes. No shared memory. 5 steps for 32 lanes.
- 8 partials in 8 banks: no bank conflict.
- Argmax in one block: one SM cannot pull full DRAM bandwidth. Expect tens of µs. Two-pass multi-block version if it shows in the profile.

```text
block_sum, 256 threads = 8 warps:

thread t      sums elements t, t + 256, t + 512        each pass: 256 consecutive floats, coalesced
warp w        butterfly xor 16, 8, 4, 2, 1             all 32 lanes end with the warp total
lane 0 of w   -> partials[w]                           8 slots in 8 banks: no conflict
------------- sync_threads -------------------------------------------------------------
every warp    lane l < 8 reads partials[l], butterfly  every thread holds the block total
------------- sync_threads ------------------------------------------- partials free again
```

Rust to GPU

- `static mut PARTIALS: SharedArray<f32, 8> = SharedArray::UNINIT;` inside the kernel = `__shared__ float partials[8]`. One copy per block, uninitialized at block start. Access is `unsafe`: the compiler cannot prove which thread writes which slot.
- `thread::sync_threads()` = `bar.sync`. Every thread of the block must reach it. Inside `if lane == 0 { ... }` = hang or undefined behavior.
- `warp::shuffle_xor_f32(value, lane_mask)` = `shfl.sync.bfly` with full mask. All 32 lanes must be active.
- `DynamicSharedArray` = `extern __shared__`. Size set by `shared_mem_bytes` at launch.
- `warp::redux_sync_*` (`redux.sync`): integer add, min, max only. Float sums use shuffles.

Code (`src/gpu/kernels/device.rs`, draft)

```rust
//! Device helpers called from kernels. Plain fns, inlined into each kernel that calls them.
use cuda_device::{thread, warp};

pub const WARP_SIZE: usize = 32;
/// 1024 threads per block max = 32 warps. Shared partial arrays use this size.
pub const MAX_WARPS: usize = 32;

/// Butterfly: after 5 steps every lane holds the sum of all 32 lanes.
#[inline(always)]
pub fn warp_sum(mut value: f32) -> f32 {
    let mut lane_mask = 16;
    while lane_mask > 0 {
        value += warp::shuffle_xor_f32(value, lane_mask);
        lane_mask /= 2;
    }
    value
}

#[inline(always)]
pub fn warp_max(mut value: f32) -> f32 {
    let mut lane_mask = 16;
    while lane_mask > 0 {
        value = value.max(warp::shuffle_xor_f32(value, lane_mask));
        lane_mask /= 2;
    }
    value
}

/// Sum over the whole block; every thread gets the total.
/// Every warp reduces the partials itself, so the total needs no second broadcast barrier.
///
/// # Safety
/// `partials` points to MAX_WARPS shared f32 slots. Every thread of the block calls this.
#[inline(always)]
pub unsafe fn block_sum(value: f32, partials: *mut f32) -> f32 {
    let warp_total = warp_sum(value);
    let lane = warp::lane_id() as usize;
    let warp_index = thread::threadIdx_x() as usize / WARP_SIZE;
    let warp_count = thread::blockDim_x() as usize / WARP_SIZE;
    if lane == 0 {
        unsafe { *partials.add(warp_index) = warp_total };
    }
    thread::sync_threads();
    let partial = if lane < warp_count { unsafe { *partials.add(lane) } } else { 0.0 };
    let block_total = warp_sum(partial);
    thread::sync_threads(); // nobody overwrites `partials` until every warp has read them
    block_total
}

/// # Safety
/// Same contract as `block_sum`.
#[inline(always)]
pub unsafe fn block_max(value: f32, partials: *mut f32) -> f32 {
    let warp_best = warp_max(value);
    let lane = warp::lane_id() as usize;
    let warp_index = thread::threadIdx_x() as usize / WARP_SIZE;
    let warp_count = thread::blockDim_x() as usize / WARP_SIZE;
    if lane == 0 {
        unsafe { *partials.add(warp_index) = warp_best };
    }
    thread::sync_threads();
    let partial = if lane < warp_count { unsafe { *partials.add(lane) } } else { f32::NEG_INFINITY };
    let block_best = warp_max(partial);
    thread::sync_threads();
    block_best
}

/// Larger value wins; on a tie the lower index wins (same as CPU strict `>` scan).
#[inline(always)]
fn better(value: f32, index: u32, other_value: f32, other_index: u32) -> bool {
    other_value > value || (other_value == value && other_index < index)
}

#[inline(always)]
pub fn warp_argmax(mut value: f32, mut index: u32) -> (f32, u32) {
    let mut lane_mask = 16;
    while lane_mask > 0 {
        let other_value = warp::shuffle_xor_f32(value, lane_mask);
        let other_index = warp::shuffle_xor(index, lane_mask);
        if better(value, index, other_value, other_index) {
            value = other_value;
            index = other_index;
        }
        lane_mask /= 2;
    }
    (value, index)
}

/// # Safety
/// `partial_values` and `partial_indices` point to MAX_WARPS shared slots each. Every thread calls this.
#[inline(always)]
pub unsafe fn block_argmax(value: f32, index: u32, partial_values: *mut f32, partial_indices: *mut u32) -> (f32, u32) {
    let (warp_value, warp_index_of_best) = warp_argmax(value, index);
    let lane = warp::lane_id() as usize;
    let warp_index = thread::threadIdx_x() as usize / WARP_SIZE;
    let warp_count = thread::blockDim_x() as usize / WARP_SIZE;
    if lane == 0 {
        unsafe {
            *partial_values.add(warp_index) = warp_value;
            *partial_indices.add(warp_index) = warp_index_of_best;
        }
    }
    thread::sync_threads();
    let (candidate_value, candidate_index) = if lane < warp_count {
        unsafe { (*partial_values.add(lane), *partial_indices.add(lane)) }
    } else {
        (f32::NEG_INFINITY, u32::MAX)
    };
    let best = warp_argmax(candidate_value, candidate_index);
    thread::sync_threads();
    best
}
```

- `cuda_device::warp::reduce_sum_f32` exists and does the same butterfly. Written by hand here to see it; swap in the built-in later and diff the PTX.
- `block_sum` ends with a barrier. Softmax calls `block_max` then `block_sum` on the same slots; without it a fast warp overwrites a slot a slow warp still reads.

Code (`src/gpu/kernels/mod.rs`, `reduce` module, draft)

```rust
    pub mod reduce {
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread};
        use crate::gpu::kernels::device::{MAX_WARPS, block_argmax, block_max, block_sum};

        /// output = input * weight / rms(input). One block per row, rows = grid size.
        #[kernel]
        pub fn rmsnorm(input: &[f32], weight: &[f32], eps: f32, mut output: DisjointSlice<f32>) {
            static mut PARTIALS: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            let hidden_size = weight.len();
            let row_start = thread::blockIdx_x() as usize * hidden_size;
            let thread_in_block = thread::threadIdx_x() as usize;
            let block_threads = thread::blockDim_x() as usize;

            let mut sum_of_squares = 0.0f32;
            let mut col = thread_in_block;
            while col < hidden_size {
                let value = input[row_start + col];
                sum_of_squares += value * value;
                col += block_threads;
            }
            // SAFETY: every thread reaches this call; PARTIALS has MAX_WARPS slots.
            let total = unsafe { block_sum(sum_of_squares, SharedArray::as_raw_mut_ptr(&raw mut PARTIALS)) };
            let rms = (eps + total / hidden_size as f32).sqrt();

            col = thread_in_block;
            while col < hidden_size {
                // SAFETY: column `col` of this row belongs to this thread only.
                unsafe { *output.get_unchecked_mut(row_start + col) = input[row_start + col] * weight[col] / rms };
                col += block_threads;
            }
        }

        /// In-place softmax of each row of `values` ([rows, cols]). One block per row.
        #[kernel]
        pub fn softmax(mut values: DisjointSlice<f32>, cols: u32) {
            static mut PARTIALS: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            let cols = cols as usize;
            let row_start = thread::blockIdx_x() as usize * cols;
            let thread_in_block = thread::threadIdx_x() as usize;
            let block_threads = thread::blockDim_x() as usize;
            let partials = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTIALS) };

            let mut thread_max = f32::NEG_INFINITY;
            let mut col = thread_in_block;
            while col < cols {
                // SAFETY: strided columns are owned by this thread for the whole kernel.
                thread_max = thread_max.max(unsafe { *values.get_unchecked_mut(row_start + col) });
                col += block_threads;
            }
            // SAFETY: all threads call; MAX_WARPS slots.
            let row_max = unsafe { block_max(thread_max, partials) };

            let mut thread_sum = 0.0f32;
            col = thread_in_block;
            while col < cols {
                // SAFETY: as above.
                unsafe {
                    let slot = values.get_unchecked_mut(row_start + col);
                    *slot = (*slot - row_max).exp();
                    thread_sum += *slot;
                }
                col += block_threads;
            }
            let row_sum = unsafe { block_sum(thread_sum, partials) };

            col = thread_in_block;
            while col < cols {
                unsafe { *values.get_unchecked_mut(row_start + col) /= row_sum };
                col += block_threads;
            }
        }

        /// result[0] = index of the largest logit. One block of 1024 threads.
        #[kernel]
        pub fn argmax(logits: &[f32], mut result: DisjointSlice<u32>) {
            static mut PARTIAL_VALUES: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            static mut PARTIAL_INDICES: SharedArray<u32, MAX_WARPS> = SharedArray::UNINIT;
            let thread_in_block = thread::threadIdx_x() as usize;
            let block_threads = thread::blockDim_x() as usize;

            let mut best_value = f32::NEG_INFINITY;
            let mut best_index = u32::MAX;
            let mut token_id = thread_in_block;
            while token_id < logits.len() {
                // indices rise inside one thread, so strict `>` keeps the lowest index on ties
                if logits[token_id] > best_value {
                    best_value = logits[token_id];
                    best_index = token_id as u32;
                }
                token_id += block_threads;
            }
            // SAFETY: all threads call; both arrays have MAX_WARPS slots.
            let (_, winner) = unsafe {
                block_argmax(best_value, best_index,
                    SharedArray::as_raw_mut_ptr(&raw mut PARTIAL_VALUES),
                    SharedArray::as_raw_mut_ptr(&raw mut PARTIAL_INDICES))
            };
            if thread_in_block == 0 {
                // SAFETY: one writer, slot 0.
                unsafe { *result.get_unchecked_mut(0) = winner };
            }
        }
    }
```

- `static mut` inside a kernel = one `__shared__` array per block. `&raw mut` takes its address without a reference (Rust 2024 forbids `&mut STATIC`).
- `/ rms`, not `* (1 / rms)`: same operation order as `ops::rmsnorm`, closer results.
- Add `pub reduce: ops::reduce::LoadedModule` to `Kernels`, `pub mod device;` to `gpu/mod.rs`. Move `WARP_SIZE` from `gpu/mod.rs` into `device.rs` and re-export it: `pub use device::WARP_SIZE;`.

Code (`tests/gpu_ops.rs` additions, draft)

```rust
use loader::gpu::launch_blocks;
use loader::sampler::Sampler;

#[test]
fn rmsnorm_matches_cpu() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let (hidden_size, eps) = (896, 1e-6f32);
    let input = random_vec(hidden_size, 7);
    let weight = random_vec(hidden_size, 8);
    let input_device = DeviceBuffer::from_host(&stream, &input)?;
    let weight_device = DeviceBuffer::from_host(&stream, &weight)?;
    let mut output_device = DeviceBuffer::<f32>::zeroed(&stream, hidden_size)?;
    // SAFETY: one block, one row; block size multiple of 32.
    unsafe { kernels.reduce.rmsnorm(stream.as_ref(), launch_blocks(1, 256, 0), &input_device, &weight_device, eps, &mut output_device)? };

    let mut want = vec![0.0; hidden_size];
    ops::rmsnorm(&mut want, &input, &weight, eps);
    assert_close("rmsnorm", &output_device.to_host_vec(&stream)?, &want, 1e-6, 1e-5);
    Ok(())
}

#[test]
fn softmax_matches_cpu() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    for cols in [1usize, 37, 2048] {
        let values: Vec<f32> = random_vec(cols, 9).iter().map(|value| value * 10.0).collect();
        let mut values_device = DeviceBuffer::from_host(&stream, &values)?;
        // SAFETY: one block per row.
        unsafe { kernels.reduce.softmax(stream.as_ref(), launch_blocks(1, 256, 0), &mut values_device, cols as u32)? };
        let mut want = values.clone();
        ops::softmax(&mut want);
        assert_close(&format!("softmax {cols}"), &values_device.to_host_vec(&stream)?, &want, 1e-7, 1e-5);
    }
    Ok(())
}

#[test]
fn argmax_matches_cpu() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let vocab_size = 151936;
    let mut logits = random_vec(vocab_size, 10);
    logits[90000] = 5.0;
    logits[120000] = 5.0; // tie: lower index must win
    let logits_device = DeviceBuffer::from_host(&stream, &logits)?;
    let mut result = DeviceBuffer::<u32>::zeroed(&stream, 1)?;
    // SAFETY: one block of 1024 threads, one result slot.
    unsafe { kernels.reduce.argmax(stream.as_ref(), launch_blocks(1, 1024, 0), &logits_device, &mut result)? };

    let mut sampler = Sampler::new(0);
    sampler.temperature = 0.0;
    assert_eq!(result.to_host_vec(&stream)?[0], sampler.sample(&mut logits));
    assert_eq!(result.to_host_vec(&stream)?[0], 90000);
    Ok(())
}
```

Watch out

- Block size must be a multiple of 32. Partial warps break the full-mask shuffle.
- Read shared memory only after the barrier. Reusing a slot for the second reduction (softmax max, then sum) needs a barrier between.
- Tree sum order differs from CPU sequential sum. Tolerance ~1e-6 relative, not exact.
- Argmax ties: lowest index, same as CPU (strict `>`).

Rust design

- `block_sum` takes the shared partials as an argument. Shared memory belongs to the kernel, not the helper.

Break it

- Delete the last `sync_threads` in `block_sum` and run `softmax_matches_cpu` under `racecheck`. Expect: a reported hazard on `partials` between `block_max` and `block_sum`. Without the tool the test may still pass, which is the scary part.
- Launch `rmsnorm` with 100 threads. Expect: wrong sums or a hang. The last warp is partial, and the full-mask shuffle needs all 32 lanes.
- Move a `sync_threads` inside `if lane == 0 { ... }`. Expect: a hang; `synccheck` names the divergent barrier.

Check yourself

- In `block_sum`, every warp reduces the 8 partials, not just warp 0. What does that save?
AnswerWarp 0 would have to write the total back to shared memory, followed by another barrier so everyone can read it. Redundant work in 7 warps is cheaper than a barrier.
- Why can't RMSNorm match the CPU exactly?
AnswerThe CPU sums squares left to right; the GPU sums in a tree. Float addition is not associative, so the totals differ in the last bits.

Done when

- [ ] RMSNorm, softmax, argmax match CPU.
- [ ] `racecheck`, `synccheck` clean.
- [ ] Remove one `sync_threads`, see `racecheck` catch it, put it back.

## Step 10.6: Decode GEMV (`linear`)

Why

- 95%+ of bytes per token. This kernel's quality = tok/s.

Files

- Update: `src/gpu/kernels/mod.rs` (`gemv::linear` and ladder rungs), `src/bin/gpu_bench.rs` (GEMV table), `tests/gpu_ops.rs`, `src/bin/chat.rs` (`--hybrid`).
- New: `src/gpu/hybrid.rs` (payoff demo, deleted after 10.8).

How

Ladder. Measure GB/s at each rung on every shape (qkv, o, gate_up, down, logits). Each rung is its own kernel (`linear_thread_per_row`, `linear_warp_per_row`, `linear_wide`, ...) until the next one wins.

1. Thread per row. Lanes of a warp read addresses 1792 B apart: uncoalesced. Expect ~30% of peak.
2. Warp per row (code below). Lanes stride columns. 64 B contiguous per warp per step: coalesced but narrow.
3. 128-bit loads. Each lane reads 8 BF16 (16 B) per step. Warp reads 512 B per step. Unpack pairs with `cvt_f32x2_bf16x2`.
4. Input vector in shared memory. Each block copies 896 f32 (3.5 KB) once, all its warps reuse it.
5. Unroll: each lane issues 2 to 4 loads before using them. More bytes in flight (10.2).
6. Rows per warp 1, 2, 4, or grid-stride over rows. Tune.

- k and v alone = 128 rows = 16 blocks = 16 of 46 SMs. Fused `qkv` (10.3) fixes it.
- Logits: `[151936, 896]`, 272 MB. Biggest kernel: ~0.6 ms at peak.

What to do

1. `kernels.rs`: rung 2 below, then rungs 1, 3 to 6 next to it.
2. `gpu_bench.rs`: one row per (rung, shape): µs, GB/s, % of copy bandwidth, % of cuBLASLt at M = 1.
3. `tests/gpu_ops.rs`: best rung vs `ops::linear` on every shape.
4. After the table: rename the winner to `linear`. Keep losing rungs in the bench only.
5. Payoff: `hybrid.rs` + `chat --hybrid`. First real chat with GPU help; record the scoreboard row.

Hardware map (rung 3)

- Grid: rows / 8 blocks (8 warps per block, one row per warp). qkv: 144 blocks. gate_up: 1216. logits: 18992.
- Resident limit: 46 SMs x 48 warps = 2208 warps. qkv (1152 warps) fills about half the GPU, one wave. gate_up (9728 warps): ~4.4 waves.
- Warp: lane l reads vector l, l + 32, ... of the row. 32 x 16 B = 512 B per instruction.
- 896 cols = 112 vectors of 8 = 3.5 warp steps. 3 full steps + a half-warp tail.
- Thread: 8 BF16 weights + 8 f32 inputs per step, one f32 partial sum. Few registers: high occupancy possible.

```text
one row of W (896 BF16 = 1792 B), one warp:

rung 2   step s: lane l reads element l + 32 s          32 x 2 B  =  64 B per load, 28 steps
         |l0|l1|l2| ... |l31|l0|l1| ...                 (box = 2 B)

rung 3   step s: lane l reads vector l + 32 s           32 x 16 B = 512 B per load, 3.5 steps
         |  l0  |  l1  |  l2  | ... |  l31  |  l0  ...  (box = 16 B = 8 BF16)
         112 vectors = 3 x 32 + 16: lanes 16 .. 31 idle in the last step

rung 5   lane l issues loads for vectors l, l + 32, l + 64, l + 96 before the first FMA:
         4 x 16 B in flight per lane instead of 1
```

Rust to GPU

- Wide load: weight slice viewed as a 16-byte element type via `cuda_device::vector`. Check names at `ec4aa47`.
- Reduction: `warp_sum` from `device.rs`.
- Output: lane 0 writes `output[row]` with `get_unchecked_mut`. `unsafe`: each warp owns its row.
- Launch: raw `LaunchConfig` (unsafe) while laddering. `#[launch_contract]` + `prepare_linear` once the geometry is fixed.

Code (`src/gpu/kernels/mod.rs`, rung 2: one warp per output row, BF16 weights)

Verified on RTX 3070 with `cargo oxide run` (as a standalone module): 896x896 matrix, worst relative error 7.7e-7 vs f32 CPU math. Variable names since aligned with the naming rules.

```rust
use cuda_core::simt::LaunchConfig;
use cuda_core::{CudaContext, DeviceBuffer};
use cuda_device::{DisjointSlice, kernel, thread, warp};
use cuda_host::cuda_module;

#[cuda_module]
mod kernels {
    use super::*;

    /// output = W input + bias. One warp per output row. W is BF16 bits, [rows, cols] row-major.
    #[kernel]
    pub fn linear(weight_bits: &[u16], input: &[f32], bias: &[f32], cols: u32, mut output: DisjointSlice<f32>) {
        let global_thread = thread::index_1d().get();
        let row = global_thread / 32;
        let lane = warp::lane_id() as usize;
        if row >= output.len() {
            return;
        }
        let cols = cols as usize;
        let mut partial_sum = 0.0f32;
        let mut col = lane;
        while col < cols {
            let weight_value = f32::from_bits((weight_bits[row * cols + col] as u32) << 16);
            partial_sum += weight_value * input[col];
            col += 32;
        }
        partial_sum += warp::shuffle_xor_f32(partial_sum, 16);
        partial_sum += warp::shuffle_xor_f32(partial_sum, 8);
        partial_sum += warp::shuffle_xor_f32(partial_sum, 4);
        partial_sum += warp::shuffle_xor_f32(partial_sum, 2);
        partial_sum += warp::shuffle_xor_f32(partial_sum, 1);
        if lane == 0 {
            // SAFETY: each warp writes only its own row, row < output.len()
            unsafe { *output.get_unchecked_mut(row) = partial_sum + bias[row] };
        }
    }
}
```

Host side launch and check:

```rust
let module = kernels::load(&cuda_context)?;
let launch_config = LaunchConfig {
    block_dim: (256, 1, 1),
    grid_dim: ((rows as u32 * 32).div_ceil(256), 1, 1),
    shared_mem_bytes: 0,
};
// SAFETY: one warp per row, buffers cover all accesses.
unsafe { module.linear(stream.as_ref(), launch_config, &weight_device, &input_device, &bias_device, cols as u32, &mut output_device)? };
let output = output_device.to_host_vec(&stream)?;
// compare output against ops::linear on the same data with assert_close
```

In the crate, this kernel moves into `ops::gemv` and is renamed `linear_warp_per_row`. Rung 3 onward also take the arena offset (10.3).

Notes on the kernel:

- Lanes read `weight_bits[row * cols + lane + 32 * step]`. Neighbouring lanes read neighbouring `u16`: coalesced.
- `shuffle_xor` butterfly: after 5 steps every lane holds the full sum.
- No bias? Pass a zeroed `DeviceBuffer<f32>` of length `rows`.

Code (`src/gpu/kernels/device.rs` additions, draft)

```rust
use cuda_device::DynamicSharedArray;
use cuda_device::convert::bf16_to_f32;
use cuda_device::vector::{F32x4, U16x8};

/// Dot product of 8 BF16 weights (one 16 B load) with 8 f32 inputs (two 16 B loads).
#[inline(always)]
pub fn dot_bf16x8(weights: U16x8, input_low: F32x4, input_high: F32x4) -> f32 {
    let weight_bits = weights.0;
    let (low, high) = (input_low.0, input_high.0);
    let mut sum = 0.0f32;
    for element in 0..4 {
        sum += bf16_to_f32(weight_bits[element]) * low[element];
    }
    for element in 0..4 {
        sum += bf16_to_f32(weight_bits[4 + element]) * high[element];
    }
    sum
}

/// Copies input[..cols] into dynamic shared memory, barriers, returns it as F32x4 quads.
///
/// # Safety
/// Launch with `shared_mem_bytes >= cols * 4`. Every thread of the block calls this.
#[inline(always)]
pub unsafe fn stage_input_in_shared(input: &[f32], cols: usize) -> *const F32x4 {
    let shared_input: *mut f32 = DynamicSharedArray::<f32, 16>::get();
    let mut col = thread::threadIdx_x() as usize;
    while col < cols {
        unsafe { *shared_input.add(col) = input[col] };
        col += thread::blockDim_x() as usize;
    }
    thread::sync_threads();
    shared_input as *const F32x4
}
```

Code (`src/gpu/kernels/mod.rs`, `gemv` module with every rung, draft)

All rungs share one signature: `(arena, weight_offset, cols, input, bias, output)`. Rows = `output.len()`. `bias.get(row)` is `None` for rows past a short bias buffer, so the 1-element `no_bias` means "no bias".

```rust
    pub mod gemv {
        use cuda_device::convert::bf16_to_f32;
        use cuda_device::vector::{self, F32x4, U16x8};
        use cuda_device::{DisjointSlice, kernel, thread, warp};
        use crate::gpu::kernels::device::{WARP_SIZE, dot_bf16x8, stage_input_in_shared, warp_sum};

        /// Rung 1. One thread per row. Neighbouring lanes read 1792 B apart: uncoalesced.
        #[kernel]
        pub fn linear_thread_per_row(arena: &[u16], weight_offset: usize, cols: u32, input: &[f32], bias: &[f32], mut output: DisjointSlice<f32>) {
            let index = thread::index_1d();
            let row = index.get();
            let cols = cols as usize;
            if let Some(output_value) = output.get_mut(index) {
                let row_start = weight_offset + row * cols;
                let mut sum = 0.0f32;
                for col in 0..cols {
                    sum += bf16_to_f32(arena[row_start + col]) * input[col];
                }
                *output_value = sum + bias.get(row).copied().unwrap_or(0.0);
            }
        }

        /// Rung 2 (the verified kernel above, now on the arena). One warp per row, lanes stride columns.
        #[kernel]
        pub fn linear_warp_per_row(arena: &[u16], weight_offset: usize, cols: u32, input: &[f32], bias: &[f32], mut output: DisjointSlice<f32>) {
            let row = thread::index_1d().get() / WARP_SIZE;
            let lane = warp::lane_id() as usize;
            if row >= output.len() {
                return;
            }
            let cols = cols as usize;
            let row_start = weight_offset + row * cols;
            let mut partial_sum = 0.0f32;
            let mut col = lane;
            while col < cols {
                partial_sum += bf16_to_f32(arena[row_start + col]) * input[col];
                col += WARP_SIZE;
            }
            let row_sum = warp_sum(partial_sum);
            if lane == 0 {
                // SAFETY: each warp writes only its own row, row < output.len().
                unsafe { *output.get_unchecked_mut(row) = row_sum + bias.get(row).copied().unwrap_or(0.0) };
            }
        }

        /// Rung 3. 128-bit loads: each lane reads 8 BF16 weights + 8 f32 inputs per step.
        #[kernel]
        pub fn linear_wide(arena: &[u16], weight_offset: usize, cols: u32, input: &[f32], bias: &[f32], mut output: DisjointSlice<f32>) {
            let rows = output.len();
            let row = thread::index_1d().get() / WARP_SIZE;
            let lane = warp::lane_id() as usize;
            if row >= rows {
                return;
            }
            let cols = cols as usize;
            let vectors_per_row = cols / 8;
            let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[weight_offset..weight_offset + rows * cols]) else { return };
            let Some(input_vectors) = vector::as_vectors::<F32x4>(&input[..cols]) else { return };
            let row_vectors = &weight_vectors[row * vectors_per_row..(row + 1) * vectors_per_row];

            let mut partial_sum = 0.0f32;
            let mut vector_index = lane;
            while vector_index < vectors_per_row {
                partial_sum += dot_bf16x8(row_vectors[vector_index], input_vectors[2 * vector_index], input_vectors[2 * vector_index + 1]);
                vector_index += WARP_SIZE;
            }
            let row_sum = warp_sum(partial_sum);
            if lane == 0 {
                // SAFETY: one writer per row.
                unsafe { *output.get_unchecked_mut(row) = row_sum + bias.get(row).copied().unwrap_or(0.0) };
            }
        }

        /// Rung 4. Rung 3 with the input staged in shared memory once per block.
        #[kernel]
        pub fn linear_shared_input(arena: &[u16], weight_offset: usize, cols: u32, input: &[f32], bias: &[f32], mut output: DisjointSlice<f32>) {
            let cols = cols as usize;
            // SAFETY: launched with cols * 4 bytes of dynamic shared memory; all threads reach this.
            let shared_input = unsafe { stage_input_in_shared(input, cols) };
            let rows = output.len();
            let row = thread::index_1d().get() / WARP_SIZE;
            let lane = warp::lane_id() as usize;
            if row >= rows {
                return; // after the barrier: early exit is safe here
            }
            let vectors_per_row = cols / 8;
            let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[weight_offset..weight_offset + rows * cols]) else { return };
            let row_vectors = &weight_vectors[row * vectors_per_row..(row + 1) * vectors_per_row];

            let mut partial_sum = 0.0f32;
            let mut vector_index = lane;
            while vector_index < vectors_per_row {
                // SAFETY: 2 * vector_index + 1 < cols / 4 quads staged in shared.
                let (input_low, input_high) = unsafe { (*shared_input.add(2 * vector_index), *shared_input.add(2 * vector_index + 1)) };
                partial_sum += dot_bf16x8(row_vectors[vector_index], input_low, input_high);
                vector_index += WARP_SIZE;
            }
            let row_sum = warp_sum(partial_sum);
            if lane == 0 {
                unsafe { *output.get_unchecked_mut(row) = row_sum + bias.get(row).copied().unwrap_or(0.0) };
            }
        }

        const UNROLL: usize = 4;

        /// Rung 5, current `linear`. Each lane issues UNROLL weight loads before using any:
        /// more bytes in flight per warp (Little's law, 10.2). Rename if another rung wins.
        #[kernel]
        pub fn linear(arena: &[u16], weight_offset: usize, cols: u32, input: &[f32], bias: &[f32], mut output: DisjointSlice<f32>) {
            let cols = cols as usize;
            // SAFETY: see linear_shared_input.
            let shared_input = unsafe { stage_input_in_shared(input, cols) };
            let rows = output.len();
            let row = thread::index_1d().get() / WARP_SIZE;
            let lane = warp::lane_id() as usize;
            if row >= rows {
                return;
            }
            let vectors_per_row = cols / 8;
            let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[weight_offset..weight_offset + rows * cols]) else { return };
            let row_vectors = &weight_vectors[row * vectors_per_row..(row + 1) * vectors_per_row];

            let mut partial_sum = 0.0f32;
            let mut vector_index = lane;
            while vector_index < vectors_per_row {
                let mut weights = [U16x8::splat(0); UNROLL];
                for step in 0..UNROLL {
                    let step_index = vector_index + step * WARP_SIZE;
                    if step_index < vectors_per_row {
                        weights[step] = row_vectors[step_index];
                    }
                }
                for step in 0..UNROLL {
                    let step_index = vector_index + step * WARP_SIZE;
                    if step_index < vectors_per_row {
                        // SAFETY: step_index < vectors_per_row, quads staged in shared.
                        let (input_low, input_high) = unsafe { (*shared_input.add(2 * step_index), *shared_input.add(2 * step_index + 1)) };
                        partial_sum += dot_bf16x8(weights[step], input_low, input_high);
                    }
                }
                vector_index += UNROLL * WARP_SIZE;
            }
            let row_sum = warp_sum(partial_sum);
            if lane == 0 {
                unsafe { *output.get_unchecked_mut(row) = row_sum + bias.get(row).copied().unwrap_or(0.0) };
            }
        }

        const ROWS_PER_WARP: usize = 2;

        /// Rung 6. One warp computes ROWS_PER_WARP rows; each input quad read from shared serves all of them.
        #[kernel]
        pub fn linear_multi_row(arena: &[u16], weight_offset: usize, cols: u32, input: &[f32], bias: &[f32], mut output: DisjointSlice<f32>) {
            let cols = cols as usize;
            // SAFETY: see linear_shared_input.
            let shared_input = unsafe { stage_input_in_shared(input, cols) };
            let rows = output.len();
            let first_row = (thread::index_1d().get() / WARP_SIZE) * ROWS_PER_WARP;
            let lane = warp::lane_id() as usize;
            if first_row >= rows {
                return;
            }
            let vectors_per_row = cols / 8;
            let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[weight_offset..weight_offset + rows * cols]) else { return };

            let mut partial_sums = [0.0f32; ROWS_PER_WARP];
            let mut vector_index = lane;
            while vector_index < vectors_per_row {
                let (input_low, input_high) = unsafe { (*shared_input.add(2 * vector_index), *shared_input.add(2 * vector_index + 1)) };
                for row_in_warp in 0..ROWS_PER_WARP {
                    let row = first_row + row_in_warp;
                    if row < rows {
                        partial_sums[row_in_warp] += dot_bf16x8(weight_vectors[row * vectors_per_row + vector_index], input_low, input_high);
                    }
                }
                vector_index += WARP_SIZE;
            }
            for row_in_warp in 0..ROWS_PER_WARP {
                let row_sum = warp_sum(partial_sums[row_in_warp]);
                let row = first_row + row_in_warp;
                if lane == 0 && row < rows {
                    // SAFETY: rows first_row..first_row + ROWS_PER_WARP belong to this warp only.
                    unsafe { *output.get_unchecked_mut(row) = row_sum + bias.get(row).copied().unwrap_or(0.0) };
                }
            }
        }
    }
```

- `as_vectors` returns `None` if the slice start is not 16 B aligned. The arena layout (10.3) guarantees it; `None` = silent zero output, so a wrong offset shows up in the test, not as a crash.
- `cols / 8`: 896 and 4864 are multiples of 8. Assert it on the host.
- Shared reads in rungs 4 to 6: lane `l` reads quads `2l` and `2l + 1`, a 32 B stride. Look for bank conflicts in Nsight before fixing.
- Early `return` after the barrier is fine. Before a barrier it would hang the block.
- Add `pub gemv: ops::gemv::LoadedModule` to `Kernels`.

Code (`src/gpu/model.rs` addition, draft: the one place that computes GEMV geometry)

```rust
use crate::gpu::{Kernels, WARP_SIZE, launch_blocks};
use crate::gpu::weights::GpuMatrix;

pub const GEMV_BLOCK_THREADS: u32 = 256;

pub fn launch_linear(kernels: &Kernels, stream: &CudaStream, model: &GpuModel, matrix: &GpuMatrix,
                     bias: &DeviceBuffer<f32>, input: &DeviceBuffer<f32>, output: &mut DeviceBuffer<f32>) -> Result<()> {
    debug_assert_eq!(output.len(), matrix.rows);
    debug_assert!(input.len() >= matrix.cols && matrix.cols % 8 == 0);
    let warps_per_block = GEMV_BLOCK_THREADS as usize / WARP_SIZE;
    let launch_config = launch_blocks(matrix.rows.div_ceil(warps_per_block), GEMV_BLOCK_THREADS, (matrix.cols * 4) as u32);
    // SAFETY: one warp per row and rows = output.len(); shared memory holds `cols` f32;
    // the matrix lies inside the arena (asserted at upload).
    unsafe { kernels.gemv.linear(stream, launch_config, &model.arena, matrix.offset, matrix.cols as u32, input, bias, output)? };
    Ok(())
}
```

Code (`src/bin/gpu_bench.rs` addition, draft: GEMV table)

```rust
use cuda_core::{CudaStream, DriverError};

#[derive(Clone, Copy, Debug)]
enum GemvRung { ThreadPerRow, WarpPerRow, Wide, SharedInput, Unrolled, MultiRow }

const GEMV_RUNGS: [GemvRung; 6] = [GemvRung::ThreadPerRow, GemvRung::WarpPerRow, GemvRung::Wide, GemvRung::SharedInput, GemvRung::Unrolled, GemvRung::MultiRow];

fn launch_gemv_rung(kernels: &Kernels, stream: &CudaStream, rung: GemvRung, weight: &DeviceBuffer<u16>, rows: usize, cols: usize,
                    input: &DeviceBuffer<f32>, bias: &DeviceBuffer<f32>, output: &mut DeviceBuffer<f32>) -> Result<(), DriverError> {
    let shared_bytes = (cols * 4) as u32;
    let launch_config = match rung {
        GemvRung::ThreadPerRow => launch_per_element(rows, 256),
        GemvRung::MultiRow => launch_blocks(rows.div_ceil(2).div_ceil(8), 256, shared_bytes),
        _ => launch_blocks(rows.div_ceil(8), 256, shared_bytes),
    };
    let cols_arg = cols as u32;
    // SAFETY: geometry above matches each rung's row mapping; `weight` holds rows x cols at offset 0.
    unsafe {
        match rung {
            GemvRung::ThreadPerRow => kernels.gemv.linear_thread_per_row(stream, launch_config, weight, 0, cols_arg, input, bias, output),
            GemvRung::WarpPerRow => kernels.gemv.linear_warp_per_row(stream, launch_config, weight, 0, cols_arg, input, bias, output),
            GemvRung::Wide => kernels.gemv.linear_wide(stream, launch_config, weight, 0, cols_arg, input, bias, output),
            GemvRung::SharedInput => kernels.gemv.linear_shared_input(stream, launch_config, weight, 0, cols_arg, input, bias, output),
            GemvRung::Unrolled => kernels.gemv.linear(stream, launch_config, weight, 0, cols_arg, input, bias, output),
            GemvRung::MultiRow => kernels.gemv.linear_multi_row(stream, launch_config, weight, 0, cols_arg, input, bias, output),
        }
    }
}

// in main, after the copy row:
    let hidden_size = cfg.hidden_size;
    let kv_width = cfg.num_key_value_heads * cfg.head_dim();
    let shapes = [
        ("qkv", hidden_size + 2 * kv_width, hidden_size),
        ("o", hidden_size, hidden_size),
        ("gate_up", 2 * cfg.intermediate_size, hidden_size),
        ("down", hidden_size, cfg.intermediate_size),
        ("logits", cfg.vocab_size, hidden_size),
    ];
    let no_bias = DeviceBuffer::from_host(&stream, &[0.0f32])?;
    const BF16_ONE: u16 = 0x3f80;
    const ROTATION_BYTES: usize = 64 << 20; // cycle through > 32 MB so L2 never holds the weights
    for (shape_name, rows, cols) in shapes {
        let matrix_bytes = rows * cols * 2;
        let copy_count = ROTATION_BYTES.div_ceil(matrix_bytes).max(1);
        let weight_copies = (0..copy_count)
            .map(|_| DeviceBuffer::from_host(&stream, &vec![BF16_ONE; rows * cols]))
            .collect::<Result<Vec<_>, _>>()?;
        let input = DeviceBuffer::from_host(&stream, &vec![1.0f32; cols])?;
        let mut output = DeviceBuffer::<f32>::zeroed(&stream, rows)?;
        for rung in GEMV_RUNGS {
            let mut call_index = 0;
            let timing = time_kernel(&stream, 50, || {
                let weight = &weight_copies[call_index % copy_count];
                call_index += 1;
                launch_gemv_rung(&kernels, &stream, rung, weight, rows, cols, &input, &no_bias, &mut output)?;
                Ok::<(), BoxError>(())
            })?;
            print_row(&format!("{rung:?} {shape_name}"), &timing, matrix_bytes, copy_gigabytes_per_second);
        }
    }
```

Code (`tests/gpu_ops.rs` addition, draft)

```rust
use loader::weights::Matrix;

#[test]
fn linear_matches_cpu_on_every_shape() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let shapes = [(1152, 896), (896, 896), (9728, 896), (896, 4864), (151936, 896)];
    for (rows, cols) in shapes {
        let weight_bits = to_bf16_bits(&random_vec(rows * cols, rows as u64));
        let input = random_vec(cols, 11);
        let bias = random_vec(rows, 12);
        let weight_device = DeviceBuffer::from_host(&stream, &weight_bits)?;
        let input_device = DeviceBuffer::from_host(&stream, &input)?;
        let bias_device = DeviceBuffer::from_host(&stream, &bias)?;
        let mut output_device = DeviceBuffer::<f32>::zeroed(&stream, rows)?;
        let launch_config = launch_blocks(rows.div_ceil(8), 256, (cols * 4) as u32);
        // SAFETY: one warp per row, cols * 4 bytes of shared, weight holds rows x cols at offset 0.
        unsafe { kernels.gemv.linear(stream.as_ref(), launch_config, &weight_device, 0, cols as u32, &input_device, &bias_device, &mut output_device)? };

        let weight = Matrix { rows, cols, data: weight_bits.iter().map(|bits| bf16::from_bits(*bits).to_f32()).collect() };
        let mut want = vec![0.0; rows];
        ops::linear(&mut want, &weight, Some(&bias), &input);
        assert_close(&format!("linear {rows}x{cols}"), &output_device.to_host_vec(&stream)?, &want, 1e-4, 1e-5);
    }
    Ok(())
}
```

- Random weights, not all-ones: a swapped BF16 unpack order still sums right on symmetric data.
- Repeat the loop body for each rung while laddering, then keep only `linear`.

Payoff: hybrid chat

95% of the bytes per token go through `linear`. So the CPU forward pass with only the matrix-vector products moved to the GPU should already be far faster than the CPU alone. Everything else (norms, RoPE, attention, residuals) stays on the CPU, untouched. Each `linear` copies its input up (3.5 to 19 KB), launches, and copies the output down: two copies and one sync, ~97 times per token. That overhead is the lesson of this demo, and 10.8 removes it.

Code (`src/gpu/hybrid.rs`, draft: throwaway, delete after 10.8)

```rust
//! CPU forward pass, GPU matrix-vector products. Mirrors `Model::forward` line by line.
use cuda_core::{CudaStream, DeviceBuffer};
use crate::error::{Error, Result};
use crate::gpu::Kernels;
use crate::gpu::model::launch_linear;
use crate::gpu::weights::{GpuMatrix, GpuModel};
use crate::ops::{rmsnorm, rope, silu, softmax};
use crate::weights::Model;

/// Host activations and caches (same roles as `State`) plus one device buffer per GEMV input / output size.
pub struct HybridState {
    pub position: usize,
    pub logits: Vec<f32>,
    max_ctx: usize,
    residual: Vec<f32>,
    normed: Vec<f32>,
    qkv: Vec<f32>,
    attn: Vec<f32>,
    gate_up: Vec<f32>,
    block_out: Vec<f32>,
    scores: Vec<f32>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    hidden_input: DeviceBuffer<f32>,
    intermediate_input: DeviceBuffer<f32>,
    qkv_output: DeviceBuffer<f32>,
    hidden_output: DeviceBuffer<f32>,
    gate_up_output: DeviceBuffer<f32>,
    logits_output: DeviceBuffer<f32>,
}

impl HybridState {
    pub fn new(cpu_model: &Model, gpu_model: &GpuModel, max_ctx: usize, stream: &CudaStream) -> Result<Self> {
        let cfg = &cpu_model.cfg;
        let hidden_size = cfg.hidden_size;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim();
        let qkv_rows = gpu_model.layers[0].qkv.rows;
        let zeros = |element_count| vec![0.0f32; element_count];
        let device_zeros = |element_count| DeviceBuffer::<f32>::zeroed(stream, element_count);
        Ok(HybridState {
            position: 0,
            logits: zeros(cfg.vocab_size),
            max_ctx,
            residual: zeros(hidden_size),
            normed: zeros(hidden_size),
            qkv: zeros(qkv_rows),
            attn: zeros(hidden_size),
            gate_up: zeros(2 * cfg.intermediate_size),
            block_out: zeros(hidden_size),
            scores: zeros(max_ctx),
            k_cache: vec![zeros(max_ctx * kv_width); cfg.num_hidden_layers],
            v_cache: vec![zeros(max_ctx * kv_width); cfg.num_hidden_layers],
            hidden_input: device_zeros(hidden_size)?,
            intermediate_input: device_zeros(cfg.intermediate_size)?,
            qkv_output: device_zeros(qkv_rows)?,
            hidden_output: device_zeros(hidden_size)?,
            gate_up_output: device_zeros(2 * cfg.intermediate_size)?,
            logits_output: device_zeros(cfg.vocab_size)?,
        })
    }
}

/// output = W input (+ bias) on the GPU: copy up, launch, copy down (the copy down syncs).
fn gpu_linear(kernels: &Kernels, stream: &CudaStream, gpu_model: &GpuModel, matrix: &GpuMatrix, bias: &DeviceBuffer<f32>, input: &[f32],
              input_device: &mut DeviceBuffer<f32>, output_device: &mut DeviceBuffer<f32>, output: &mut [f32]) -> Result<()> {
    input_device.copy_from_host(stream, input)?;
    launch_linear(kernels, stream, gpu_model, matrix, bias, input_device, output_device)?;
    output_device.copy_to_host(stream, output)?;
    Ok(())
}

pub fn hybrid_forward(cpu_model: &Model, gpu_model: &GpuModel, kernels: &Kernels, stream: &CudaStream, state: &mut HybridState, token_id: u32) -> Result<()> {
    let pos = state.position;
    if pos >= state.max_ctx {
        return Err(Error::OutOfBounds(format!("pos {pos} is over max context {}", state.max_ctx)));
    }
    let cfg = &cpu_model.cfg;
    let (hidden_size, head_dim, group_size) = (cfg.hidden_size, cfg.head_dim(), cfg.group_size());
    let kv_width = cfg.num_key_value_heads * head_dim;
    let intermediate_size = cfg.intermediate_size;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let embedding_start = token_id as usize * hidden_size;
    state.residual.copy_from_slice(&cpu_model.token_embeddings.data[embedding_start..embedding_start + hidden_size]);

    for layer_index in 0..cfg.num_hidden_layers {
        let cpu_layer = &cpu_model.layers[layer_index];
        let gpu_layer = &gpu_model.layers[layer_index];

        rmsnorm(&mut state.normed, &state.residual, &cpu_layer.attn_norm, cfg.rms_norm_eps);
        gpu_linear(kernels, stream, gpu_model, &gpu_layer.qkv, &gpu_layer.qkv_bias, &state.normed,
                   &mut state.hidden_input, &mut state.qkv_output, &mut state.qkv)?;
        // q heads then k heads sit back to back in qkv
        for head in state.qkv[..hidden_size + kv_width].chunks_exact_mut(head_dim) {
            rope(head, pos, cfg.rope_theta);
        }
        let cache_start = pos * kv_width;
        state.k_cache[layer_index][cache_start..cache_start + kv_width].copy_from_slice(&state.qkv[hidden_size..hidden_size + kv_width]);
        state.v_cache[layer_index][cache_start..cache_start + kv_width].copy_from_slice(&state.qkv[hidden_size + kv_width..]);

        for q_head in 0..cfg.num_attention_heads {
            let q_start = q_head * head_dim;
            let kv_head_offset = (q_head / group_size) * head_dim;
            for cached_pos in 0..=pos {
                let k_start = cached_pos * kv_width + kv_head_offset;
                state.scores[cached_pos] = (0..head_dim).map(|dim| state.qkv[q_start + dim] * state.k_cache[layer_index][k_start + dim]).sum::<f32>() * scale;
            }
            softmax(&mut state.scores[..=pos]);
            state.attn[q_start..q_start + head_dim].fill(0.0);
            for cached_pos in 0..=pos {
                let v_start = cached_pos * kv_width + kv_head_offset;
                for dim in 0..head_dim {
                    state.attn[q_start + dim] += state.scores[cached_pos] * state.v_cache[layer_index][v_start + dim];
                }
            }
        }

        gpu_linear(kernels, stream, gpu_model, &gpu_layer.o, &gpu_model.no_bias, &state.attn,
                   &mut state.hidden_input, &mut state.hidden_output, &mut state.block_out)?;
        for index in 0..hidden_size {
            state.residual[index] += state.block_out[index];
        }

        rmsnorm(&mut state.normed, &state.residual, &cpu_layer.mlp_norm, cfg.rms_norm_eps);
        gpu_linear(kernels, stream, gpu_model, &gpu_layer.gate_up, &gpu_model.no_bias, &state.normed,
                   &mut state.hidden_input, &mut state.gate_up_output, &mut state.gate_up)?;
        // stacked layout (10.3): gate rows, then up rows
        for index in 0..intermediate_size {
            state.gate_up[index] = silu(state.gate_up[index]) * state.gate_up[intermediate_size + index];
        }
        gpu_linear(kernels, stream, gpu_model, &gpu_layer.down, &gpu_model.no_bias, &state.gate_up[..intermediate_size],
                   &mut state.intermediate_input, &mut state.hidden_output, &mut state.block_out)?;
        for index in 0..hidden_size {
            state.residual[index] += state.block_out[index];
        }
    }

    rmsnorm(&mut state.normed, &state.residual, &cpu_model.final_norm, cfg.rms_norm_eps);
    gpu_linear(kernels, stream, gpu_model, &gpu_model.token_embeddings, &gpu_model.no_bias, &state.normed,
               &mut state.hidden_input, &mut state.logits_output, &mut state.logits)?;
    state.position += 1;
    Ok(())
}
```

Code (`src/bin/chat.rs` change, draft: `--hybrid` backend)

```rust
// Backend gains:
    #[cfg(feature = "gpu")]
    Hybrid { cpu_model: Model, gpu_model: GpuModel, kernels: Kernels, stream: Arc<CudaStream>, state: HybridState },

// Backend::forward:
            #[cfg(feature = "gpu")]
            Backend::Hybrid { cpu_model, gpu_model, kernels, stream, state } => hybrid_forward(cpu_model, gpu_model, kernels, stream, state, token_id)?,
// Backend::logits:     Backend::Hybrid { state, .. } => &mut state.logits,
// Backend::position:   Backend::Hybrid { state, .. } => state.position,
// Backend::reset:      Backend::Hybrid { state, .. } => state.position = 0,

// load_backend, before the --gpu branch:
    #[cfg(feature = "gpu")]
    if std::env::args().any(|arg| arg == "--hybrid") {
        let cuda_context = CudaContext::new(0)?;
        let stream = cuda_context.default_stream();
        let kernels = Kernels::load(&cuda_context)?;
        let cpu_model = Model::load(model_dir)?;
        let gpu_model = GpuModel::upload(model_dir, &stream)?;
        let state = HybridState::new(&cpu_model, &gpu_model, MAX_CTX, &stream)?;
        return Ok(Backend::Hybrid { cpu_model, gpu_model, kernels, stream, state });
    }
```

- The `Backend` enum arrives in 10.8. Doing the hybrid now means writing that enum one step early; 10.8 then only adds the `Gpu` arm.
- `pub mod hybrid;` in `gpu/mod.rs`. Holds the f32 CPU model (~~2 GB RAM) and the GPU arena (~~1 GB VRAM) at once.
- Record the run: `--hybrid --scoreboard 10.6-hybrid`. Compare it with the `cpu` row. Then run Nsight Systems on it: the timeline is mostly gaps between short kernels, which is exactly what 10.8 to 10.10 attack.
- 10.10 interleaves the gate and up rows; this file assumes the stacked layout. Delete it then, or read `gate_up[2 i]` and `gate_up[2 i + 1]`.

Watch out

- Tail: 896 is not a multiple of 256. Guard the last partial step.
- BF16 unpack order: low half of the `u32` = element 2i (little-endian). Swapped order still gives plausible numbers. Test with non-symmetric data.
- Measure on shapes > 4 MB or cycle buffers (L2 trap, 10.2).
- Bias once, lane 0, after the reduction.
- `convert::bf16_to_f32` exists. Replace the `<< 16` trick with it and re-verify.

Rust design

- One `linear` kernel for every matrix. Shape and offset from `GpuMatrix`.
- Host wrapper `fn launch_linear(module, stream, model, matrix: &GpuMatrix, bias, input, output) -> Result<()>` in `gpu/model.rs`. One place computes the launch geometry.

Break it

- In `dot_bf16x8`, multiply the first 4 weights by `input_high` and the last 4 by `input_low`. Expect: the all-ones bench is unchanged, the random-data test fails. This is why tests never use symmetric data.
- Set `UNROLL` to 1 in `linear` and rerun the gate_up row. Expect: lower GB/s. Fewer bytes in flight per warp (Little's law, 10.2).
- Pass `weight_offset + 1` to `linear_wide`. Expect: output all zeros, no error. `as_vectors` returns `None` on misalignment and the kernel exits quietly.

Check yourself

- Rung 2 is already coalesced. Why is rung 3 faster?
AnswerRung 2 moves 64 B per warp load instruction, rung 3 moves 512 B. Same bytes, 8x fewer load instructions, and more bytes in flight per instruction.
- The CPU keeps q, k, v as three matrices. Why fuse them into `qkv` on the GPU?
Answerk and v alone are 128 rows = 16 blocks of 8 warps: 16 of 46 SMs. Fused, 1152 rows fill the GPU in one launch instead of three.

Done when

- [ ] Scoreboard: `10.6-hybrid` row recorded.
- [ ] GB/s table: every rung x every shape.
- [ ] Best rung ≥ 85% of measured copy bandwidth on gate_up, down, logits.
- [ ] Matches `ops::linear` (~1e-6 relative).

## Step 10.7: Decode attention

Why

- Only op whose cost grows with context. 25 MB KV per token at 2048 ctx.
- Small in bytes, but naive kernels idle most SMs. Costs far more than its bytes.

Files

- Update: `src/gpu/kernels/mod.rs` (`attention::attention_naive`, `attention_partial`, `attention_combine`), `src/gpu/model.rs` (split scratch for partial results), `tests/common/mod.rs` (CPU attention reference), `tests/gpu_ops.rs`, `src/bin/gpu_bench.rs` (time vs context).

How

Ladder:

1. Naive, mirrors CPU. One block per q head (14 blocks). Scores q·k into scratch, softmax (10.5), weighted sum of V.
2. Online softmax (Milakov & Gimelshein). One pass. Keep running max `m`, running sum `l`, running output `acc[64]`. For each new score `s`:
  - `m_new = max(m, s)`
  - `acc = acc * exp(m - m_new) + exp(s - m_new) * v`
  - `l = l * exp(m - m_new) + exp(s - m_new)`
  - Output `acc / l`. No scores buffer.
3. GQA grouping. One block per KV head runs its 7 q heads. Each K/V row loaded once, used 7 times. 7x less K/V traffic than rung 1.
4. Flash-Decoding (split-KV). Split positions into chunks. Grid = kv heads x chunks. Each block writes `(m, l, acc)` per q head. Combine kernel:
  - `m = max(m_i)`
  - `l = sum(l_i * exp(m_i - m))`
  - `out = sum(acc_i * exp(m_i - m)) / l`

What to do

1. `tests/common/mod.rs`: `attention_reference(q, k_cache, v_cache, pos, cfg) -> Vec<f32>`. Copy of the attention loop in `Model::forward`, with K and V rounded to BF16 first. `model.rs` stays untouched.
2. `kernels.rs`: rungs 1 to 4. Fold `1 / sqrt(64)` into q once. Accumulate in f32.
3. `gpu/model.rs`: `GpuState` gains partial buffers `[kv_heads, max_chunks, group, head_dim]` plus `m`, `l`.
4. `gpu_bench.rs`: time rungs 2 to 4 at context 128, 512, 2048.

Hardware map

- Rung 1: 14 blocks, 14 of 46 SMs. Rung 3: 2 blocks, 2 SMs: less traffic, worse fill. Rung 4 fixes fill: 2048 ctx, chunk 64 = 2 x 32 = 64 blocks.
- Block (rungs 3, 4): 4 warps. Warp w takes positions w, w + 4, ... Lanes split 64 dims (2 per lane), dot product via `warp_sum`. Each warp keeps `(m, l, acc)` for 7 heads in registers. Warps merge through shared memory at the end.
- Optional K/V staging in shared memory: 128 positions x 64 dims x 2 B x 2 = 32 KB. Fits the 48 KB default.
- One K row of one kv head = 64 BF16 = 128 B = one cache line. One `u32` (2 BF16) per lane: coalesced.

```text
attention_partial, ctx 2048, CHUNK 64:   grid = 32 chunks x 2 KV heads = 64 blocks

block (chunk c, kv head h), 4 warps:
  warp 0: positions 64c + 0, 4, 8, ...    warp 1: 64c + 1, 5, 9, ...    (16 positions per warp)
  per position: lane l holds dims 2l, 2l + 1 -> one 128 B K row and one 128 B V row per warp
                the 7 q heads of group h are scored against that same K row (7 warp_sums)
  registers per lane: q[7][2], running max[7], running sum[7], running output[7][2]
  end: 4 warps merge (max, sum, output) through shared -> partial for (h, c, 7 heads)

attention_combine: 14 blocks (one per q head) x 64 threads (one per dim), merge the chunk partials
```

Rust to GPU

- Per-head state as fixed arrays (`[f32; 14]`). Registers only if every index is a compile-time constant after unrolling. Dynamic index = spill to `.local` (slow). Check PTX for `.local`.
- Chunk size as a const generic (`const CHUNK: usize`). Example `const_generic`.

Code (`tests/common/mod.rs` additions, draft)

```rust
use half::bf16;
use loader::config::Config;
use loader::ops;

/// Qwen2.5-0.5B shapes without reading the model folder.
pub fn qwen_config() -> Config {
    serde_json::from_str(r#"{
        "model_type": "qwen2", "vocab_size": 151936, "tie_word_embeddings": true,
        "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "hidden_size": 896,
        "num_hidden_layers": 24, "intermediate_size": 4864,
        "num_key_value_heads": 2, "num_attention_heads": 14
    }"#).unwrap()
}

/// Attention loop of `Model::forward`, reading a BF16 cache. Oracle for every attention kernel.
pub fn attention_reference(q: &[f32], k_cache: &[u16], v_cache: &[u16], pos: usize, cfg: &Config) -> Vec<f32> {
    let head_dim = cfg.head_dim();
    let kv_width = cfg.num_key_value_heads * head_dim;
    let widen = |bits: u16| bf16::from_bits(bits).to_f32();
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut attn = vec![0.0f32; cfg.hidden_size];
    let mut scores = vec![0.0f32; pos + 1];
    for q_head in 0..cfg.num_attention_heads {
        let q_start = q_head * head_dim;
        let kv_head_offset = (q_head / cfg.group_size()) * head_dim;
        for cached_pos in 0..=pos {
            let k_start = cached_pos * kv_width + kv_head_offset;
            scores[cached_pos] = (0..head_dim).map(|dim| q[q_start + dim] * widen(k_cache[k_start + dim])).sum::<f32>() * scale;
        }
        ops::softmax(&mut scores);
        for cached_pos in 0..=pos {
            let v_start = cached_pos * kv_width + kv_head_offset;
            for dim in 0..head_dim {
                attn[q_start + dim] += scores[cached_pos] * widen(v_cache[v_start + dim]);
            }
        }
    }
    attn
}
```

Code (`src/gpu/kernels/mod.rs`, `attention` module, draft)

```rust
    pub mod attention {
        use cuda_device::convert::bf16_to_f32;
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};
        use crate::gpu::kernels::device::{MAX_WARPS, WARP_SIZE, block_max, block_sum, warp_sum};

        /// Register arrays need compile-time sizes. The host asserts these against Config.
        pub const HEAD_DIM: usize = 64;
        pub const GROUP_SIZE: usize = 7;
        const DIMS_PER_LANE: usize = HEAD_DIM / WARP_SIZE;
        const ATTENTION_WARPS: usize = 4;

        /// Rung 1: mirrors the CPU loop. One block per q head. Scores go to global scratch
        /// `scores` ([num_q_heads, max_ctx]), softmax in shared reductions, then one thread per dim sums V.
        #[kernel]
        pub fn attention_naive(qkv: &[f32], k_cache: &[u16], v_cache: &[u16], pos: u32, num_kv_heads: u32,
                               max_ctx: u32, mut scores: DisjointSlice<f32>, mut attn: DisjointSlice<f32>) {
            static mut PARTIALS: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            let partials = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTIALS) };
            let q_head = thread::blockIdx_x() as usize;
            let kv_head_offset = (q_head / GROUP_SIZE) * HEAD_DIM;
            let kv_width = num_kv_heads as usize * HEAD_DIM;
            let thread_in_block = thread::threadIdx_x() as usize;
            let block_threads = thread::blockDim_x() as usize;
            let positions = pos as usize + 1;
            let scale = 1.0 / (HEAD_DIM as f32).sqrt();
            let score_row = scores.as_mut_ptr().wrapping_add(q_head * max_ctx as usize);

            let mut thread_max = f32::NEG_INFINITY;
            let mut cached_pos = thread_in_block;
            while cached_pos < positions {
                let k_start = cached_pos * kv_width + kv_head_offset;
                let mut dot = 0.0f32;
                for dim in 0..HEAD_DIM {
                    dot += qkv[q_head * HEAD_DIM + dim] * bf16_to_f32(k_cache[k_start + dim]);
                }
                let score = dot * scale;
                // SAFETY: score slot `cached_pos` of this head's row is written by this thread only.
                unsafe { *score_row.add(cached_pos) = score };
                thread_max = thread_max.max(score);
                cached_pos += block_threads;
            }
            let row_max = unsafe { block_max(thread_max, partials) };

            let mut thread_sum = 0.0f32;
            cached_pos = thread_in_block;
            while cached_pos < positions {
                unsafe {
                    let weight = (*score_row.add(cached_pos) - row_max).exp();
                    *score_row.add(cached_pos) = weight;
                    thread_sum += weight;
                }
                cached_pos += block_threads;
            }
            // block_sum's barriers also make every weight visible to every thread below
            let row_sum = unsafe { block_sum(thread_sum, partials) };

            if thread_in_block < HEAD_DIM {
                let dim = thread_in_block;
                let mut output = 0.0f32;
                for cached_pos in 0..positions {
                    let weight = unsafe { *score_row.add(cached_pos) };
                    output += weight * bf16_to_f32(v_cache[cached_pos * kv_width + kv_head_offset + dim]);
                }
                // SAFETY: (q_head, dim) has one writer.
                unsafe { *attn.get_unchecked_mut(q_head * HEAD_DIM + dim) = output / row_sum };
            }
        }

        /// Rung 2: online softmax, one pass, no score buffer. One block (4 warps) per q head.
        /// Warp w takes positions w, w + 4, ...; each lane holds DIMS_PER_LANE dims of q and of the running output.
        #[kernel]
        pub fn attention_online(qkv: &[f32], k_cache: &[u16], v_cache: &[u16], pos: u32, num_kv_heads: u32, mut attn: DisjointSlice<f32>) {
            static mut WARP_MAX: SharedArray<f32, ATTENTION_WARPS> = SharedArray::UNINIT;
            static mut WARP_SUM: SharedArray<f32, ATTENTION_WARPS> = SharedArray::UNINIT;
            static mut WARP_OUTPUT: SharedArray<f32, { ATTENTION_WARPS * HEAD_DIM }> = SharedArray::UNINIT;
            let q_head = thread::blockIdx_x() as usize;
            let kv_head_offset = (q_head / GROUP_SIZE) * HEAD_DIM;
            let kv_width = num_kv_heads as usize * HEAD_DIM;
            let lane = warp::lane_id() as usize;
            let warp_index = thread::threadIdx_x() as usize / WARP_SIZE;
            let lane_dim = lane * DIMS_PER_LANE;
            let scale = 1.0 / (HEAD_DIM as f32).sqrt();

            let mut q_part = [0.0f32; DIMS_PER_LANE];
            for slot in 0..DIMS_PER_LANE {
                q_part[slot] = qkv[q_head * HEAD_DIM + lane_dim + slot] * scale;
            }
            let mut running_max = f32::MIN; // not -inf: -inf - -inf = NaN in the first correction
            let mut running_sum = 0.0f32;
            let mut running_output = [0.0f32; DIMS_PER_LANE];

            let mut cached_pos = warp_index;
            while cached_pos <= pos as usize {
                let row_start = cached_pos * kv_width + kv_head_offset + lane_dim;
                let mut lane_dot = 0.0f32;
                for slot in 0..DIMS_PER_LANE {
                    lane_dot += q_part[slot] * bf16_to_f32(k_cache[row_start + slot]);
                }
                let score = warp_sum(lane_dot);
                let new_max = running_max.max(score);
                let correction = (running_max - new_max).exp();
                let weight = (score - new_max).exp();
                for slot in 0..DIMS_PER_LANE {
                    running_output[slot] = running_output[slot] * correction + weight * bf16_to_f32(v_cache[row_start + slot]);
                }
                running_sum = running_sum * correction + weight;
                running_max = new_max;
                cached_pos += ATTENTION_WARPS;
            }

            // merge the 4 warps' (max, sum, output) through shared memory
            unsafe {
                if lane == 0 {
                    WARP_MAX[warp_index] = running_max;
                    WARP_SUM[warp_index] = running_sum;
                }
                for slot in 0..DIMS_PER_LANE {
                    WARP_OUTPUT[warp_index * HEAD_DIM + lane_dim + slot] = running_output[slot];
                }
            }
            thread::sync_threads();
            if warp_index == 0 {
                let mut block_max_value = f32::MIN;
                for other_warp in 0..ATTENTION_WARPS {
                    block_max_value = block_max_value.max(unsafe { WARP_MAX[other_warp] });
                }
                let mut total_sum = 0.0f32;
                let mut output = [0.0f32; DIMS_PER_LANE];
                for other_warp in 0..ATTENTION_WARPS {
                    let correction = (unsafe { WARP_MAX[other_warp] } - block_max_value).exp();
                    total_sum += unsafe { WARP_SUM[other_warp] } * correction;
                    for slot in 0..DIMS_PER_LANE {
                        output[slot] += unsafe { WARP_OUTPUT[other_warp * HEAD_DIM + lane_dim + slot] } * correction;
                    }
                }
                for slot in 0..DIMS_PER_LANE {
                    // SAFETY: one writer per (q_head, dim).
                    unsafe { *attn.get_unchecked_mut(q_head * HEAD_DIM + lane_dim + slot) = output[slot] / total_sum };
                }
            }
        }

        /// Rungs 3 and 4: GQA + split-KV (Flash-Decoding). Grid = (max_chunks, num_kv_heads).
        /// One block handles CHUNK positions of one KV head for all GROUP_SIZE q heads in it:
        /// each K/V row is loaded once and used 7 times. Writes unnormalized (max, sum, acc)
        /// per q head; `attention_combine` merges the chunks. CHUNK = max_ctx gives rung 3.
        #[kernel]
        pub fn attention_partial<const CHUNK: usize>(qkv: &[f32], k_cache: &[u16], v_cache: &[u16], pos: u32, num_kv_heads: u32,
                                                     mut partial_max: DisjointSlice<f32>, mut partial_sum: DisjointSlice<f32>,
                                                     mut partial_output: DisjointSlice<f32>) {
            static mut WARP_MAX: SharedArray<f32, { ATTENTION_WARPS * GROUP_SIZE }> = SharedArray::UNINIT;
            static mut WARP_SUM: SharedArray<f32, { ATTENTION_WARPS * GROUP_SIZE }> = SharedArray::UNINIT;
            static mut WARP_OUTPUT: SharedArray<f32, { ATTENTION_WARPS * GROUP_SIZE * HEAD_DIM }> = SharedArray::UNINIT;
            let chunk = thread::blockIdx_x() as usize;
            let max_chunks = thread::gridDim_x() as usize;
            let kv_head = thread::blockIdx_y() as usize;
            let chunk_start = chunk * CHUNK;
            let positions = pos as usize + 1;
            if chunk_start >= positions {
                return; // whole block exits together; combine never reads this chunk
            }
            let chunk_end = (chunk_start + CHUNK).min(positions);
            let kv_width = num_kv_heads as usize * HEAD_DIM;
            let lane = warp::lane_id() as usize;
            let warp_index = thread::threadIdx_x() as usize / WARP_SIZE;
            let lane_dim = lane * DIMS_PER_LANE;
            let scale = 1.0 / (HEAD_DIM as f32).sqrt();

            let mut q_part = [[0.0f32; DIMS_PER_LANE]; GROUP_SIZE];
            for head_in_group in 0..GROUP_SIZE {
                let q_start = (kv_head * GROUP_SIZE + head_in_group) * HEAD_DIM + lane_dim;
                for slot in 0..DIMS_PER_LANE {
                    q_part[head_in_group][slot] = qkv[q_start + slot] * scale;
                }
            }
            let mut running_max = [f32::MIN; GROUP_SIZE];
            let mut running_sum = [0.0f32; GROUP_SIZE];
            let mut running_output = [[0.0f32; DIMS_PER_LANE]; GROUP_SIZE];

            let mut cached_pos = chunk_start + warp_index;
            while cached_pos < chunk_end {
                let row_start = cached_pos * kv_width + kv_head * HEAD_DIM + lane_dim;
                let mut k_part = [0.0f32; DIMS_PER_LANE];
                let mut v_part = [0.0f32; DIMS_PER_LANE];
                for slot in 0..DIMS_PER_LANE {
                    k_part[slot] = bf16_to_f32(k_cache[row_start + slot]);
                    v_part[slot] = bf16_to_f32(v_cache[row_start + slot]);
                }
                for head_in_group in 0..GROUP_SIZE {
                    let mut lane_dot = 0.0f32;
                    for slot in 0..DIMS_PER_LANE {
                        lane_dot += q_part[head_in_group][slot] * k_part[slot];
                    }
                    let score = warp_sum(lane_dot);
                    let new_max = running_max[head_in_group].max(score);
                    let correction = (running_max[head_in_group] - new_max).exp();
                    let weight = (score - new_max).exp();
                    for slot in 0..DIMS_PER_LANE {
                        running_output[head_in_group][slot] = running_output[head_in_group][slot] * correction + weight * v_part[slot];
                    }
                    running_sum[head_in_group] = running_sum[head_in_group] * correction + weight;
                    running_max[head_in_group] = new_max;
                }
                cached_pos += ATTENTION_WARPS;
            }

            unsafe {
                for head_in_group in 0..GROUP_SIZE {
                    let state_slot = warp_index * GROUP_SIZE + head_in_group;
                    if lane == 0 {
                        WARP_MAX[state_slot] = running_max[head_in_group];
                        WARP_SUM[state_slot] = running_sum[head_in_group];
                    }
                    for slot in 0..DIMS_PER_LANE {
                        WARP_OUTPUT[state_slot * HEAD_DIM + lane_dim + slot] = running_output[head_in_group][slot];
                    }
                }
            }
            thread::sync_threads();

            // 128 threads merge GROUP_SIZE x HEAD_DIM outputs, strided
            let block_threads = ATTENTION_WARPS * WARP_SIZE;
            let mut output_index = thread::threadIdx_x() as usize;
            while output_index < GROUP_SIZE * HEAD_DIM {
                let head_in_group = output_index / HEAD_DIM;
                let dim = output_index % HEAD_DIM;
                let mut chunk_max = f32::MIN;
                for other_warp in 0..ATTENTION_WARPS {
                    chunk_max = chunk_max.max(unsafe { WARP_MAX[other_warp * GROUP_SIZE + head_in_group] });
                }
                let mut chunk_sum = 0.0f32;
                let mut chunk_output = 0.0f32;
                for other_warp in 0..ATTENTION_WARPS {
                    let state_slot = other_warp * GROUP_SIZE + head_in_group;
                    let correction = (unsafe { WARP_MAX[state_slot] } - chunk_max).exp();
                    chunk_sum += unsafe { WARP_SUM[state_slot] } * correction;
                    chunk_output += unsafe { WARP_OUTPUT[state_slot * HEAD_DIM + dim] } * correction;
                }
                let state_index = (kv_head * max_chunks + chunk) * GROUP_SIZE + head_in_group;
                // SAFETY: (kv_head, chunk, head_in_group, dim) has one writer; dim 0 also writes max and sum.
                unsafe {
                    *partial_output.get_unchecked_mut(state_index * HEAD_DIM + dim) = chunk_output;
                    if dim == 0 {
                        *partial_max.get_unchecked_mut(state_index) = chunk_max;
                        *partial_sum.get_unchecked_mut(state_index) = chunk_sum;
                    }
                }
                output_index += block_threads;
            }
        }

        /// Merges the chunks of `attention_partial`. One block of HEAD_DIM threads per q head.
        /// out = sum(acc_i * exp(m_i - m)) / sum(l_i * exp(m_i - m)), m = max(m_i).
        #[kernel]
        pub fn attention_combine(partial_max: &[f32], partial_sum: &[f32], partial_output: &[f32], pos: u32,
                                 max_chunks: u32, chunk_size: u32, mut attn: DisjointSlice<f32>) {
            let q_head = thread::blockIdx_x() as usize;
            let dim = thread::threadIdx_x() as usize;
            let kv_head = q_head / GROUP_SIZE;
            let head_in_group = q_head % GROUP_SIZE;
            let chunk_count = (pos as usize + 1).div_ceil(chunk_size as usize);
            let state_index = |chunk: usize| (kv_head * max_chunks as usize + chunk) * GROUP_SIZE + head_in_group;

            let mut global_max = f32::MIN;
            for chunk in 0..chunk_count {
                global_max = global_max.max(partial_max[state_index(chunk)]);
            }
            let mut total_sum = 0.0f32;
            let mut output = 0.0f32;
            for chunk in 0..chunk_count {
                let correction = (partial_max[state_index(chunk)] - global_max).exp();
                total_sum += partial_sum[state_index(chunk)] * correction;
                output += partial_output[state_index(chunk) * HEAD_DIM + dim] * correction;
            }
            // SAFETY: one writer per (q_head, dim).
            unsafe { *attn.get_unchecked_mut(q_head * HEAD_DIM + dim) = output / total_sum };
        }
    }
```

- Online update: when a bigger score arrives, the old running output and sum were scaled against the old max. Multiplying by `exp(old_max - new_max)` rescales them. Same rule merges warps and chunks.
- `attention_partial` calls `warp_sum` 7 times per position: 7 x 5 shuffles. Measure before optimizing; the K/V loads are the reason for the kernel.
- `q_part[head_in_group]` stays in registers only if the loops fully unroll. Check the PTX for `.local`.
- Add `pub attention: ops::attention::LoadedModule` to `Kernels`.

Code (`src/gpu/model.rs` additions, draft)

```rust
use cuda_core::simt::LaunchConfig;
use crate::gpu::kernels::ops::attention::{GROUP_SIZE, HEAD_DIM};

pub const ATTENTION_CHUNK: usize = 64;

// GpuState gains (allocated in new, max_chunks = max_ctx.div_ceil(ATTENTION_CHUNK)):
    pub partial_max: DeviceBuffer<f32>,   // [kv_heads, max_chunks, group]
    pub partial_sum: DeviceBuffer<f32>,   // [kv_heads, max_chunks, group]
    pub partial_output: DeviceBuffer<f32>,   // [kv_heads, max_chunks, group, head_dim]

/// Split-KV decode attention for one layer at `pos`. Grid fixed at max_chunks (graph-safe, 10.9).
pub fn launch_attention(kernels: &Kernels, stream: &CudaStream, state: &mut GpuState, layer_index: usize, pos: usize, num_kv_heads: usize) -> Result<()> {
    let max_chunks = state.max_ctx.div_ceil(ATTENTION_CHUNK);
    let partial_config = LaunchConfig { grid_dim: (max_chunks as u32, num_kv_heads as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    let combine_config = launch_blocks(num_kv_heads * GROUP_SIZE, HEAD_DIM as u32, 0);
    // SAFETY: grid matches (chunk, kv_head) indexing; partial buffers sized for max_chunks;
    // caches hold max_ctx rows and pos < max_ctx.
    unsafe {
        kernels.attention.attention_partial::<ATTENTION_CHUNK>(stream, partial_config, &state.qkv, &state.k_cache[layer_index],
            &state.v_cache[layer_index], pos as u32, num_kv_heads as u32, &mut state.partial_max, &mut state.partial_sum, &mut state.partial_output)?;
        kernels.attention.attention_combine(stream, combine_config, &state.partial_max, &state.partial_sum, &state.partial_output,
            pos as u32, max_chunks as u32, ATTENTION_CHUNK as u32, &mut state.attn)?;
    }
    Ok(())
}
```

- `GpuModel::upload` asserts `cfg.head_dim() == HEAD_DIM` and `cfg.group_size() == GROUP_SIZE`.

Code (`tests/gpu_ops.rs` addition, draft)

```rust
use cuda_core::simt::LaunchConfig;

#[test]
fn attention_rungs_match_reference() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let cfg = qwen_config();
    let (hidden_size, num_kv_heads, head_dim) = (cfg.hidden_size, cfg.num_key_value_heads, cfg.head_dim());
    let kv_width = num_kv_heads * head_dim;
    let (max_ctx, chunk) = (2048, 64);
    let max_chunks = max_ctx / chunk;
    let k_cache = to_bf16_bits(&random_vec(max_ctx * kv_width, 13));
    let v_cache = to_bf16_bits(&random_vec(max_ctx * kv_width, 14));
    let k_device = DeviceBuffer::from_host(&stream, &k_cache)?;
    let v_device = DeviceBuffer::from_host(&stream, &v_cache)?;
    let mut scores = DeviceBuffer::<f32>::zeroed(&stream, cfg.num_attention_heads * max_ctx)?;
    let mut partial_max = DeviceBuffer::<f32>::zeroed(&stream, num_kv_heads * max_chunks * cfg.group_size())?;
    let mut partial_sum = DeviceBuffer::<f32>::zeroed(&stream, num_kv_heads * max_chunks * cfg.group_size())?;
    let mut partial_output = DeviceBuffer::<f32>::zeroed(&stream, num_kv_heads * max_chunks * cfg.group_size() * head_dim)?;

    for pos in [0usize, 100, 2047] {
        let qkv: Vec<f32> = random_vec(hidden_size + 2 * kv_width, 15 + pos as u64).iter().map(|value| value * 4.0).collect();
        let qkv_device = DeviceBuffer::from_host(&stream, &qkv)?;
        let want = attention_reference(&qkv[..hidden_size], &k_cache, &v_cache, pos, &cfg);
        let mut attn = DeviceBuffer::<f32>::zeroed(&stream, hidden_size)?;

        // SAFETY (all launches): grids match each kernel's head / chunk indexing; buffers sized above.
        unsafe { kernels.attention.attention_naive(stream.as_ref(), launch_blocks(cfg.num_attention_heads, 256, 0), &qkv_device, &k_device, &v_device,
            pos as u32, num_kv_heads as u32, max_ctx as u32, &mut scores, &mut attn)? };
        assert_close(&format!("naive pos {pos}"), &attn.to_host_vec(&stream)?, &want, 1e-5, 1e-4);

        unsafe { kernels.attention.attention_online(stream.as_ref(), launch_blocks(cfg.num_attention_heads, 128, 0), &qkv_device, &k_device, &v_device,
            pos as u32, num_kv_heads as u32, &mut attn)? };
        assert_close(&format!("online pos {pos}"), &attn.to_host_vec(&stream)?, &want, 1e-5, 1e-4);

        let partial_config = LaunchConfig { grid_dim: (max_chunks as u32, num_kv_heads as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            kernels.attention.attention_partial::<64>(stream.as_ref(), partial_config, &qkv_device, &k_device, &v_device, pos as u32,
                num_kv_heads as u32, &mut partial_max, &mut partial_sum, &mut partial_output)?;
            kernels.attention.attention_combine(stream.as_ref(), launch_blocks(cfg.num_attention_heads, head_dim as u32, 0), &partial_max,
                &partial_sum, &partial_output, pos as u32, max_chunks as u32, chunk as u32, &mut attn)?;
        }
        assert_close(&format!("split-KV pos {pos}"), &attn.to_host_vec(&stream)?, &want, 1e-5, 1e-4);
    }
    Ok(())
}
```

- q scaled by 4: sharper softmax, so a wrong max or a missing correction shows. With q in [-1, 1] the weights are nearly uniform and bugs hide.

Code (`src/bin/gpu_bench.rs` addition, draft: attention vs context)

```rust
    let num_kv_heads = cfg.num_key_value_heads;
    let max_ctx = 2048;
    let max_chunks = max_ctx / 64;
    let qkv = DeviceBuffer::from_host(&stream, &vec![0.1f32; hidden_size + 2 * kv_width])?;
    let k_cache = DeviceBuffer::from_host(&stream, &vec![BF16_ONE; max_ctx * kv_width])?;
    let v_cache = DeviceBuffer::from_host(&stream, &vec![BF16_ONE; max_ctx * kv_width])?;
    let mut attn = DeviceBuffer::<f32>::zeroed(&stream, hidden_size)?;
    let mut partial_max = DeviceBuffer::<f32>::zeroed(&stream, num_kv_heads * max_chunks * 7)?;
    let mut partial_sum = DeviceBuffer::<f32>::zeroed(&stream, num_kv_heads * max_chunks * 7)?;
    let mut partial_output = DeviceBuffer::<f32>::zeroed(&stream, num_kv_heads * max_chunks * 7 * 64)?;
    for context in [128usize, 512, 2048] {
        let pos = (context - 1) as u32;
        let kv_bytes = 2 * context * kv_width * 2; // one layer, K and V
        let online = time_kernel(&stream, 200, || {
            unsafe { kernels.attention.attention_online(stream.as_ref(), launch_blocks(cfg.num_attention_heads, 128, 0), &qkv, &k_cache, &v_cache, pos, num_kv_heads as u32, &mut attn)? };
            Ok::<(), BoxError>(())
        })?;
        print_row(&format!("attention_online ctx {context}"), &online, kv_bytes, copy_gigabytes_per_second);
        let partial_config = cuda_core::simt::LaunchConfig { grid_dim: (max_chunks as u32, num_kv_heads as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let split = time_kernel(&stream, 200, || {
            unsafe {
                kernels.attention.attention_partial::<64>(stream.as_ref(), partial_config, &qkv, &k_cache, &v_cache, pos, num_kv_heads as u32, &mut partial_max, &mut partial_sum, &mut partial_output)?;
                kernels.attention.attention_combine(stream.as_ref(), launch_blocks(cfg.num_attention_heads, 64, 0), &partial_max, &partial_sum, &partial_output, pos, max_chunks as u32, 64, &mut attn)?;
            }
            Ok::<(), BoxError>(())
        })?;
        print_row(&format!("split-KV ctx {context}"), &split, kv_bytes, copy_gigabytes_per_second);
    }
```

- Rung 3 row: same as split-KV with `attention_partial::<2048>` and `max_chunks = 1`. Add it to see the fill problem in numbers.

Watch out

- `exp(m - m_new)` with `m = -inf` at start: `-inf - -inf = NaN`. Start `m` at `f32::MIN` or special-case the first position.
- Attend `0..=pos`. Chunk count from `pos + 1`.
- For graphs (10.9) the grid must be fixed: launch max chunks, blocks past `pos` write `l = 0` and exit.
- GQA mapping: q head h uses kv head `h / 7`. Same as CPU.

Future hook: attention later loops over real rows, then virtual slot rows (ROADMAP decision 18), and captures top-k edges in the epilogue (decision 11). Pass row source and row count as arguments, do not derive them inside the kernel.

Rust design

- `attention_partial` + `attention_combine` keep these names in 10.10. In 10.12 the body of `attention_partial` moves into `split_kv_chunk` so the batched kernel can share it.

Break it

- Start `running_max` at `f32::NEG_INFINITY`. Expect: NaN from the first position: `exp(-inf - -inf)` = `exp(NaN)`.
- Drop the `* correction` on the running output. Expect: wrong whenever a later score beats an earlier one. The q-scaled-by-4 test catches it; with unscaled q, weights are nearly uniform and it slips through.
- Launch `attention_partial` with a grid computed from `pos` instead of `max_chunks`. Expect: still correct here. In 10.9 the graph freezes that grid at capture time and later tokens lose their tail positions.

Check yourself

- Rung 3 (one block per KV head) reads 7x less K/V than rung 1 but is slower at long context. Why?
Answer2 blocks = 2 SMs. One SM cannot pull anywhere near 448 GB/s. Less traffic, much worse fill. Split-KV (rung 4) keeps the low traffic and restores fill.
- Why can `attention_combine` ignore partial slots of chunks past `pos`?
AnswerIt derives the chunk count from `pos`, so it never reads them. Those blocks exit early and their slots hold stale data that no one looks at.

Done when

- [ ] Each rung matches `attention_reference` ~1e-5.
- [ ] Time vs context 128, 512, 2048 for rungs 2 to 4.
- [ ] KV GB/s at 2048 ctx.

## Step 10.8: Full forward on GPU

Why

- Ops correct alone ≠ model correct. Wiring bugs: wrong offset, wrong buffer, stale state.

Files

- Update: `src/gpu/model.rs` (`GpuModel::forward`), `src/bin/chat.rs` (`--gpu`), `src/bin/dump.rs` (`--backend gpu`), `sanity/conftest.py` (`BACKENDS`).
- New: `tests/gpu_model.rs`.

What to do

1. `gpu/model.rs`: `impl GpuModel { pub fn forward(&self, module, stream, state: &mut GpuState, token_id: u32, pos: usize) -> Result<()> }`. Same order as `Model::forward` (Step 6). Each CPU op replaced by its kernel. Unfused. Host syncs allowed.
2. `tests/gpu_model.rs`:
  - Layer 0: same input on CPU and GPU, compare residual after attention and after MLP. Needs a `forward_layers(n)` debug entry or a layer limit argument.
  - All 24 layers: top-5 logits vs CPU.
  - Greedy: Step 8 conversation, identical text.
3. `bin/dump.rs`: accept `--backend gpu`. Same JSON record as CPU.
4. `sanity/conftest.py`: `BACKENDS = ["cpu", "gpu"]`. Existing pytest fixtures now check the GPU too.
5. `bin/chat.rs`: `--gpu` flag. Copy `state.logits` back (608 KB), CPU `Sampler` unchanged.
6. Mismatch: bisect with `dump.rs` and `sanity/` (Step 9). First diverging layer, then first diverging op.
7. First tok/s number into the 10.13 table.

Hardware map

- One token = ~380 small launches. Stream runs them in order. GPU idles between them. Nsight Systems timeline shows the gaps.

Rust to GPU

- All launches on one stream: in order, no sync between kernels. Host sync only at `to_host_vec`.
- Borrows: output `&mut DeviceBuffer`, inputs `&DeviceBuffer`. One buffer cannot be input and output in one launch. In-place ops (residual add) take the target as `DisjointSlice`: each thread reads then writes its own element.

Code (`src/gpu/model.rs` additions, draft)

```rust
use cuda_core::LaunchConfig1D;
use crate::error::Error;
use crate::gpu::launch_per_element;

// GpuState gains the same test probe as State:
    pub layer_outputs: Option<Vec<Vec<f32>>>,

fn launch_residual_add(kernels: &Kernels, stream: &CudaStream, target: &mut DeviceBuffer<f32>, addend: &DeviceBuffer<f32>) -> Result<()> {
    let launch = kernels.elementwise.prepare_residual_add(LaunchConfig1D::new((target.len() as u32).div_ceil(256), 256, 0))?;
    kernels.elementwise.residual_add(stream, &launch, target, addend)?;
    Ok(())
}

impl GpuModel {
    /// Mirrors `Model::forward`: one token at state.position, then advances it. Unfused, one kernel per CPU op.
    pub fn forward(&self, kernels: &Kernels, stream: &CudaStream, state: &mut GpuState, token_id: u32) -> Result<()> {
        let pos = state.position;
        let rope_pos = pos + state.position_offset;
        if pos >= state.max_ctx || rope_pos >= state.max_ctx {
            return Err(Error::OutOfBounds(format!("pos {pos} (+ offset {}) is over max context {}", state.position_offset, state.max_ctx)));
        }
        let cfg = &self.cfg;
        let hidden_size = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let kv_width = cfg.num_key_value_heads * head_dim;
        let rotated_heads = (hidden_size + kv_width) / head_dim;
        let norm_config = launch_blocks(1, 256, 0);

        // SAFETY (every launch below): grids come from the shapes the kernels index with;
        // every buffer was sized from the same Config in GpuState::new and GpuModel::upload.
        unsafe { kernels.elementwise.embed_lookup(stream, launch_per_element(hidden_size, 256), &self.arena, self.token_embeddings.offset, token_id, &mut state.residual)? };

        for (layer_index, layer) in self.layers.iter().enumerate() {
            unsafe { kernels.reduce.rmsnorm(stream, norm_config, &state.residual, &layer.attn_norm, cfg.rms_norm_eps, &mut state.normed)? };
            launch_linear(kernels, stream, self, &layer.qkv, &layer.qkv_bias, &state.normed, &mut state.qkv)?;
            unsafe {
                kernels.elementwise.rope(stream, launch_per_element(rotated_heads * head_dim / 2, 256), &mut state.qkv, &state.rope_table,
                    rope_pos as u32, rotated_heads as u32, head_dim as u32)?;
                kernels.elementwise.kv_write(stream, launch_per_element(kv_width, 128), &state.qkv, hidden_size as u32, pos as u32,
                    &mut state.k_cache[layer_index], &mut state.v_cache[layer_index])?;
            }
            launch_attention(kernels, stream, state, layer_index, pos, cfg.num_key_value_heads)?;
            launch_linear(kernels, stream, self, &layer.o, &self.no_bias, &state.attn, &mut state.block_out)?;
            launch_residual_add(kernels, stream, &mut state.residual, &state.block_out)?;

            unsafe { kernels.reduce.rmsnorm(stream, norm_config, &state.residual, &layer.mlp_norm, cfg.rms_norm_eps, &mut state.normed)? };
            launch_linear(kernels, stream, self, &layer.gate_up, &self.no_bias, &state.normed, &mut state.gate_up)?;
            unsafe { kernels.elementwise.silu_mul(stream, launch_per_element(cfg.intermediate_size, 256), &mut state.gate_up, cfg.intermediate_size as u32)? };
            launch_linear(kernels, stream, self, &layer.down, &self.no_bias, &state.gate_up, &mut state.block_out)?;
            launch_residual_add(kernels, stream, &mut state.residual, &state.block_out)?;

            if let Some(layer_outputs) = &mut state.layer_outputs {
                state.residual.copy_to_host(stream, &mut layer_outputs[layer_index])?; // syncs: probe only
            }
        }

        unsafe { kernels.reduce.rmsnorm(stream, norm_config, &state.residual, &self.final_norm, cfg.rms_norm_eps, &mut state.normed)? };
        launch_linear(kernels, stream, self, &self.token_embeddings, &self.no_bias, &state.normed, &mut state.logits)?;
        state.position += 1;
        Ok(())
    }
}
```

- Line for line the CPU `forward`. When a layer diverges, the CPU line next to the GPU line is the first suspect.
- `down` reads `gate_up` with `cols = intermediate_size`: only the first half, where `silu_mul` wrote.
- Nothing syncs except the probe. The caller syncs when it copies logits.

Code (`tests/gpu_model.rs`, draft)

```rust
#![cfg(feature = "gpu")]
mod common;

use std::path::PathBuf;
use common::*;
use loader::gpu::model::GpuState;
use loader::gpu::weights::GpuModel;
use loader::model::State;
use loader::sampler::Sampler;
use loader::weights::Model;
use tokenizers::Tokenizer;

const PROMPT: &str = "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n";
const MAX_CTX: usize = 512;

fn model_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../models/qwen2.5-0.5b-instruct")
}

fn top_k_ids(logits: &[f32], keep: usize) -> Vec<usize> {
    let mut token_ids: Vec<usize> = (0..logits.len()).collect();
    token_ids.sort_by(|left, right| logits[*right].total_cmp(&logits[*left]));
    token_ids.truncate(keep);
    token_ids
}

#[test]
fn gpu_forward_matches_cpu() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let cpu_model = Model::load(&model_dir())?;
    let gpu_model = GpuModel::upload(&model_dir(), &stream)?;
    let tokenizer = Tokenizer::from_file(model_dir().join("tokenizer.json")).map_err(|error| error.to_string())?;
    let token_ids = tokenizer.encode(PROMPT, false).map_err(|error| error.to_string())?.get_ids().to_vec();
    let (hidden_size, layer_count) = (cpu_model.cfg.hidden_size, cpu_model.cfg.num_hidden_layers);

    let mut cpu_state = State::new(&cpu_model, MAX_CTX);
    let mut gpu_state = GpuState::new(&gpu_model, MAX_CTX, &stream)?;
    cpu_state.layer_outputs = Some(vec![vec![0.0; hidden_size]; layer_count]);
    gpu_state.layer_outputs = Some(vec![vec![0.0; hidden_size]; layer_count]);

    for &token_id in &token_ids {
        cpu_model.forward(&mut cpu_state, token_id)?;
        gpu_model.forward(&kernels, &stream, &mut gpu_state, token_id)?;
        let cpu_layers = cpu_state.layer_outputs.as_ref().unwrap();
        let gpu_layers = gpu_state.layer_outputs.as_ref().unwrap();
        for layer_index in 0..layer_count {
            assert_close(&format!("token {token_id} layer {layer_index}"), &gpu_layers[layer_index], &cpu_layers[layer_index], 1e-3, 1e-3);
        }
    }
    let gpu_logits = gpu_state.logits.to_host_vec(&stream)?;
    assert_eq!(top_k_ids(&gpu_logits, 5), top_k_ids(&cpu_state.logits, 5));
    assert_close("logits", &gpu_logits, &cpu_state.logits, 1e-3, 1e-3);

    // greedy continuation: identical ids
    let mut sampler = Sampler::new(0);
    sampler.temperature = 0.0;
    cpu_state.layer_outputs = None;
    gpu_state.layer_outputs = None;
    let mut gpu_logits = gpu_logits;
    for step in 0..20 {
        let cpu_next = sampler.sample(&mut cpu_state.logits);
        let gpu_next = sampler.sample(&mut gpu_logits);
        assert_eq!(gpu_next, cpu_next, "greedy step {step}");
        cpu_model.forward(&mut cpu_state, cpu_next)?;
        gpu_model.forward(&kernels, &stream, &mut gpu_state, gpu_next)?;
        gpu_logits = gpu_state.logits.to_host_vec(&stream)?;
    }
    Ok(())
}
```

- The layer check runs after every prompt token, so the first failing (token, layer) pair is where to bisect.
- Holds the f32 CPU model (~2 GB RAM) and the GPU model at once. Test only.

Code (`src/bin/chat.rs` changes, draft: one enum picks the backend)

```rust
#[cfg(feature = "gpu")]
use std::sync::Arc;
#[cfg(feature = "gpu")]
use cuda_core::{CudaContext, CudaStream};
#[cfg(feature = "gpu")]
use loader::gpu::{Kernels, model::GpuState, weights::GpuModel};

enum Backend {
    Cpu { model: Model, state: State },
    #[cfg(feature = "gpu")]
    Gpu { model: GpuModel, state: GpuState, kernels: Kernels, stream: Arc<CudaStream>, host_logits: Vec<f32> },
}

impl Backend {
    fn forward(&mut self, token_id: u32) -> Result<(), BoxError> {
        match self {
            Backend::Cpu { model, state } => model.forward(state, token_id)?,
            #[cfg(feature = "gpu")]
            Backend::Gpu { model, state, kernels, stream, host_logits } => {
                model.forward(kernels, stream, state, token_id)?;
                state.logits.copy_to_host(stream, host_logits)?; // 608 KB down per token, sync; 10.9 removes it
            }
        }
        Ok(())
    }

    fn logits(&mut self) -> &mut [f32] {
        match self {
            Backend::Cpu { state, .. } => &mut state.logits,
            #[cfg(feature = "gpu")]
            Backend::Gpu { host_logits, .. } => host_logits,
        }
    }

    fn position(&self) -> usize {
        match self {
            Backend::Cpu { state, .. } => state.position,
            #[cfg(feature = "gpu")]
            Backend::Gpu { state, .. } => state.position,
        }
    }

    fn reset(&mut self) {
        match self {
            Backend::Cpu { state, .. } => state.position = 0,
            #[cfg(feature = "gpu")]
            Backend::Gpu { state, .. } => state.position = 0,
        }
    }
}

fn load_backend(model_dir: &std::path::Path, use_gpu: bool) -> Result<Backend, BoxError> {
    if !use_gpu {
        let model = Model::load(model_dir)?;
        let state = State::new(&model, MAX_CTX);
        return Ok(Backend::Cpu { model, state });
    }
    #[cfg(feature = "gpu")]
    {
        let cuda_context = CudaContext::new(0)?;
        let stream = cuda_context.default_stream();
        let kernels = Kernels::load(&cuda_context)?;
        let model = GpuModel::upload(model_dir, &stream)?;
        let state = GpuState::new(&model, MAX_CTX, &stream)?;
        let host_logits = vec![0.0; model.cfg.vocab_size];
        return Ok(Backend::Gpu { model, state, kernels, stream, host_logits });
    }
    #[cfg(not(feature = "gpu"))]
    Err("built without gpu".into())
}
```

- `Session` holds `backend: Backend` instead of `model` + `state`. `feed_tokens` calls `self.backend.forward`, `build_turn` reads `self.backend.position()`, `/reset` calls `reset()`, the sampler reads `session.backend.logits()`.
- `main`: `let use_gpu = std::env::args().any(|arg| arg == "--gpu");` then `load_backend(&model_dir, use_gpu)?`.

Code (`src/bin/dump.rs` change, draft: GPU branch with the same JSON record)

```rust
#[cfg(feature = "gpu")]
fn run_gpu(model_dir: &std::path::Path, token_ids: &[u32], greedy_steps: usize, position_offset: usize)
    -> Result<(Vec<f32>, Vec<Vec<f32>>, Vec<u32>), Box<dyn std::error::Error + Send + Sync>> {
    use loader::gpu::{Kernels, model::GpuState, weights::GpuModel};
    let cuda_context = cuda_core::CudaContext::new(0)?;
    let stream = cuda_context.default_stream();
    let kernels = Kernels::load(&cuda_context)?;
    let model = GpuModel::upload(model_dir, &stream)?;
    let mut state = GpuState::new(&model, MAX_CTX, &stream)?;
    state.layer_outputs = Some(vec![vec![0.0; model.cfg.hidden_size]; model.cfg.num_hidden_layers]);
    state.position_offset = position_offset;

    for &token_id in token_ids {
        model.forward(&kernels, &stream, &mut state, token_id)?;
    }
    let prompt_logits = state.logits.to_host_vec(&stream)?;
    let layer_outputs = state.layer_outputs.take().unwrap();

    let mut sampler = Sampler::new(0);
    sampler.temperature = 0.0;
    let mut logits = prompt_logits.clone();
    let mut greedy_ids = Vec::with_capacity(greedy_steps);
    for _ in 0..greedy_steps {
        let next_token_id = sampler.sample(&mut logits);
        greedy_ids.push(next_token_id);
        model.forward(&kernels, &stream, &mut state, next_token_id)?;
        logits = state.logits.to_host_vec(&stream)?;
    }
    Ok((prompt_logits, layer_outputs, greedy_ids))
}
```

- In `main`, replace the `backend != "cpu"` error with a match: `"cpu"` runs the existing loop, `"gpu"` calls `run_gpu` (or errors with "built without gpu"), both feed the same `serde_json::json!` record.

Code (`sanity/conftest.py` change, draft)

```python
BACKENDS = ["cpu", "gpu"]

@pytest.fixture(scope="session")
def dump_binary():
    subprocess.run(["cargo", "oxide", "build", "--release", "--features", "gpu", "--bin", "dump"], cwd=LOADER_DIR, check=True)
    return LOADER_DIR / "target" / "release" / "dump"
```

Watch out

- Drift grows over 24 layers (BF16 KV, sum order). If a token flips late in a long reply, check the top-2 logit gap first. Near tie = not a bug.
- `pos` absolute. KV offset per layer.
- `/reset`: `pos = 0`. No need to clear KV: rows past `pos` are never read.

Rust design

- `chat.rs` picks the backend once. Generation loop calls `forward` and reads logits the same way for both.
- `GpuModel::forward` signature mirrors `Model::forward` plus module and stream.

Break it

- Remove `state.position += 1` from `forward`. Expect: every token writes cache row 0 and attends only to itself. The output reads like a model that sees one word at a time.
- Skip the residual add after `o`. Expect: the layer check fails at layer 0 of the first token. The test names the exact (token, layer) to look at.
- Feed `state.normed` instead of `state.gate_up` into `down`. Expect: `debug_assert` on input length, or garbage from layer 0 on.

Check yourself

- The layer check passes for tokens 0 to 2 and fails at token 3, layer 0. Where do you look first?
AnswerThings that depend on position: the KV write row, the RoPE position, and the range attention reads (`0..=pos`). Per-token math is already proven by tokens 0 to 2.
- Greedy text matches for 15 tokens, then one token differs. Bug?
AnswerProbably not. BF16 KV and a different sum order shift logits by ~1e-3. Check the gap between the top 2 logits at that step: a near tie flips on noise.

Done when

- [ ] Scoreboard: `10.8-unfused` row recorded.
- [ ] Layer 0 matches CPU.
- [ ] Top-5 logits match CPU (~1e-3).
- [ ] `python -m pytest sanity -v` passes for `cpu` and `gpu`.
- [ ] Greedy chat from Step 8 gives identical text.
- [ ] Unfused tok/s: ___.

## Step 10.9: Device sampling and CUDA graphs

Why

- Per token now: 608 KB logits down, CPU sampling, token id up, ~380 launches from the CPU. Host time can exceed the 2.2 ms of kernel time.

Files

- New: `src/gpu/graph.rs` (`TokenGraph`: capture, instantiate, replay, drop).
- Update: `src/gpu/mod.rs` (`pub mod graph;`), `src/gpu/kernels/mod.rs` (`sample::top_k`, `sample_top_p`, `advance_position`), `src/gpu/model.rs` (`token_id` and `pos` in device memory; `forward` reads them), `src/bin/chat.rs` (replay graph per token), `tests/gpu_model.rs`.

What to do

1. Device sampling. Greedy = `reduce::argmax` (10.5). Top-k/top-p: `top_k` (k = 16, block reduction), then `sample_top_p` over 16 values in one small kernel. Random number from a counter-based hash of (seed, pos). Copy back 4 bytes.
2. `GpuState` gains `token_and_position: DeviceBuffer<u32>`. Kernels read it. `advance_position` writes the sampled token and bumps `pos`. Kernel arguments no longer change per token.
3. `graph.rs`: capture one full token on the raw stream (`CudaStream::cu_stream()`): `cuStreamBeginCapture_v2`, enqueue `forward` + sampling, `cuStreamEndCapture` returns a `CUgraph`. `cuGraphInstantiateWithFlags`, replay with `cuGraphLaunch`. All from `cuda_core::sys` (re-export of `cuda_bindings`). `Drop` calls `cuGraphExecDestroy`, `cuGraphDestroy`.
4. Attention launches max chunks (10.7). Loops bounded by device-side `pos`.
5. `chat.rs`: prompt tokens through `forward` as before; generation replays the graph and reads 4 bytes.
6. Count launches per token. tok/s before and after.

Hardware map

- One graph launch submits every kernel. CPU launch cost and most gaps go away.
- Kernels still separate: each has ramp-up and a tail where SMs idle while the last blocks finish. 10.10.

Rust to GPU

- `CudaStream` in `cuda-core` 0.3.1 has no capture or graph methods. Raw driver calls, `unsafe`.
- Capture records launches. Graph holds raw device pointers. Buffers must outlive the graph and never be reallocated. `TokenGraph<'state>` borrows `GpuState`: lifetimes enforce it.
- Capture contract: context current, stream not already capturing, no sync calls (`to_host_vec`) during capture.

Design of the device-side token loop:

- `token_and_position: DeviceBuffer<u32>` = `[token, position]`. Slot 0 = token to process, slot 1 = its position.
- Graph per token: sample writes slot 0, then every forward kernel reads slots 0 and 1, then `advance_position` bumps slot 1.
- Prompt tokens: the host writes `[token, position]` with one copy, then runs the same kernels outside the graph.

Code (`src/gpu/kernels/mod.rs`, kernel signature changes, draft: position from device memory)

Only the first lines change. `pos: u32` / `token_id: u32` become a read of `token_and_position`:

```rust
        // elementwise
        pub fn embed_lookup(arena: &[u16], embed_offset: usize, token_and_position: &[u32], mut residual: DisjointSlice<f32>) {
            let token_id = token_and_position[TOKEN_SLOT];
            // ... body unchanged

        pub fn rope(mut qkv: DisjointSlice<f32>, rope_table: &[f32], token_and_position: &[u32], position_offset: u32, rotated_heads: u32, head_dim: u32) {
            let rope_pos = token_and_position[POSITION_SLOT] + position_offset;
            // ... body unchanged

        pub fn kv_write(qkv: &[f32], hidden_size: u32, token_and_position: &[u32], mut k_cache: DisjointSlice<u16>, mut v_cache: DisjointSlice<u16>) {
            let pos = token_and_position[POSITION_SLOT];
            // ... body unchanged

        // attention: same for attention_partial and attention_combine
            let pos = token_and_position[POSITION_SLOT];
```

- `TOKEN_SLOT = 0`, `POSITION_SLOT = 1`, defined once in `sample` and imported by `elementwise` and `attention`.
- Grids never depend on `pos`: `attention_partial` already launches `max_chunks` blocks and idle ones exit (10.7).

Code (`src/gpu/kernels/mod.rs`, `sample` module, draft)

```rust
    pub mod sample {
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};
        use crate::gpu::kernels::device::{MAX_WARPS, WARP_SIZE, block_argmax, warp_max, warp_sum};

        pub const TOP_K: usize = 16;
        pub const TOKEN_SLOT: usize = 0;
        pub const POSITION_SLOT: usize = 1;

        /// SplitMix64 finalizer on (seed, counter): same inputs, same number. No state to carry
        /// between tokens, so it works inside a replayed graph. Returns [0, 1).
        #[inline(always)]
        fn uniform_from_counter(seed: u64, counter: u64) -> f32 {
            let mut mixed = seed ^ counter.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            mixed ^= mixed >> 31;
            (mixed >> 40) as f32 / (1u64 << 24) as f32
        }

        /// The TOP_K largest logits, sorted descending. One block of 1024 threads.
        /// Each thread keeps its own sorted top-K over a strided slice; then TOP_K rounds of
        /// block argmax over the threads' current heads pick the global order.
        #[kernel]
        pub fn top_k(logits: &[f32], mut top_values: DisjointSlice<f32>, mut top_ids: DisjointSlice<u32>) {
            static mut PARTIAL_VALUES: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            static mut PARTIAL_INDICES: SharedArray<u32, MAX_WARPS> = SharedArray::UNINIT;
            let thread_in_block = thread::threadIdx_x() as usize;
            let block_threads = thread::blockDim_x() as usize;

            let mut local_values = [f32::NEG_INFINITY; TOP_K];
            let mut local_ids = [u32::MAX; TOP_K];
            let mut token_id = thread_in_block;
            while token_id < logits.len() {
                let value = logits[token_id];
                if value > local_values[TOP_K - 1] {
                    let mut slot = TOP_K - 1;
                    while slot > 0 && local_values[slot - 1] < value {
                        local_values[slot] = local_values[slot - 1];
                        local_ids[slot] = local_ids[slot - 1];
                        slot -= 1;
                    }
                    local_values[slot] = value;
                    local_ids[slot] = token_id as u32;
                }
                token_id += block_threads;
            }

            let partial_values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTIAL_VALUES) };
            let partial_indices = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTIAL_INDICES) };
            let mut head = 0usize;
            for round in 0..TOP_K {
                let (offer_value, offer_id) = if head < TOP_K { (local_values[head], local_ids[head]) } else { (f32::NEG_INFINITY, u32::MAX) };
                // SAFETY: every thread runs every round; both arrays have MAX_WARPS slots.
                let (winner_value, winner_id) = unsafe { block_argmax(offer_value, offer_id, partial_values, partial_indices) };
                if offer_id == winner_id {
                    head += 1; // each token id lives in exactly one thread, so only the winner pops
                }
                if thread_in_block == 0 {
                    // SAFETY: slot `round` has one writer.
                    unsafe {
                        *top_values.get_unchecked_mut(round) = winner_value;
                        *top_ids.get_unchecked_mut(round) = winner_id;
                    }
                }
            }
        }

        /// One warp, lane i = candidate i. Same steps as `Sampler::sample` after top-k:
        /// softmax with temperature, keep candidates until cumulative prob >= top_p, draw.
        /// Writes the drawn token into token_and_position[TOKEN_SLOT].
        #[kernel]
        pub fn sample_top_p(top_values: &[f32], top_ids: &[u32], temperature: f32, top_p: f32, seed: u64, mut token_and_position: DisjointSlice<u32>) {
            let lane = warp::lane_id();
            let active = (lane as usize) < TOP_K;
            let scaled = if active { top_values[lane as usize] / temperature } else { f32::NEG_INFINITY };
            let max_value = warp_max(scaled);
            let weight = if active { (scaled - max_value).exp() } else { 0.0 };
            let probability = weight / warp_sum(weight);

            // inclusive prefix sum across lanes (Hillis-Steele with shuffle_up)
            let mut running = probability;
            let mut distance = 1u32;
            while distance < WARP_SIZE as u32 {
                let from_below = warp::shuffle_up_f32(running, distance);
                if lane >= distance {
                    running += from_below;
                }
                distance *= 2;
            }

            let first_reaching_top_p = warp::ballot(active && running >= top_p).trailing_zeros();
            let last_kept = first_reaching_top_p.min(TOP_K as u32 - 1);
            let kept_probability = warp::shuffle_f32(running, last_kept);
            // SAFETY: read of the position slot; this kernel writes only the token slot, after this read.
            let position = unsafe { *token_and_position.get_unchecked_mut(POSITION_SLOT) };
            let target = uniform_from_counter(seed, position as u64) * kept_probability;
            let chosen_lane = warp::ballot(active && lane <= last_kept && running >= target).trailing_zeros().min(last_kept);
            if lane == 0 {
                // SAFETY: single writer.
                unsafe { *token_and_position.get_unchecked_mut(TOKEN_SLOT) = top_ids[chosen_lane as usize] };
            }
        }

        /// Last kernel of every token: the next token goes one position further.
        #[kernel]
        pub fn advance_position(mut token_and_position: DisjointSlice<u32>) {
            if thread::index_1d().get() == 0 {
                // SAFETY: launched with one thread.
                unsafe { *token_and_position.get_unchecked_mut(POSITION_SLOT) += 1 };
            }
        }
    }
```

- Greedy needs no new kernel: `reduce::argmax` with `token_and_position` as its result buffer writes slot 0.
- `local_values[head]` and the insertion loop index registers with runtime values: they live in `.local` memory. 148 logits per thread, so it is cheap enough. Look at it in Nsight before changing it.
- `ballot(...).trailing_zeros()` = first lane where the condition holds, 32 if none.
- Add `pub sample: ops::sample::LoadedModule` to `Kernels`.

Code (`src/gpu/model.rs` changes, draft)

```rust
use crate::gpu::kernels::ops::sample::{TOKEN_SLOT, POSITION_SLOT, TOP_K};

// GpuState gains (allocated in new):
    pub token_and_position: DeviceBuffer<u32>,   // [token, position]
    pub top_values: DeviceBuffer<f32>,           // [TOP_K]
    pub top_ids: DeviceBuffer<u32>,              // [TOP_K]

pub struct SampleSettings {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

/// Greedy = argmax straight into the token slot. Else top-k, then top-p draw.
pub fn enqueue_sample(kernels: &Kernels, stream: &CudaStream, state: &mut GpuState, settings: &SampleSettings) -> Result<()> {
    // SAFETY: argmax and top_k use one 1024-thread block; sample_top_p one warp; buffer sizes fixed in GpuState::new.
    unsafe {
        if settings.temperature <= 0.01 {
            kernels.reduce.argmax(stream, launch_blocks(1, 1024, 0), &state.logits, &mut state.token_and_position)?;
        } else {
            kernels.sample.top_k(stream, launch_blocks(1, 1024, 0), &state.logits, &mut state.top_values, &mut state.top_ids)?;
            kernels.sample.sample_top_p(stream, launch_blocks(1, 32, 0), &state.top_values, &state.top_ids,
                settings.temperature, settings.top_p, settings.seed, &mut state.token_and_position)?;
        }
    }
    Ok(())
}

impl GpuModel {
    /// Prompt path: host writes [token, position], then the same kernels as the graph.
    pub fn forward(&self, kernels: &Kernels, stream: &CudaStream, state: &mut GpuState, token_id: u32) -> Result<()> {
        if state.position + state.position_offset >= state.max_ctx {
            return Err(Error::OutOfBounds(format!("pos {} is over max context {}", state.position, state.max_ctx)));
        }
        state.token_and_position.copy_from_host(stream, &[token_id, state.position as u32])?;
        self.enqueue_token(kernels, stream, state)?;
        state.position += 1;
        Ok(())
    }

    /// Every launch for one token. Reads token and position from device memory only,
    /// so the same calls can be captured into a graph. Ends with advance_position.
    pub fn enqueue_token(&self, kernels: &Kernels, stream: &CudaStream, state: &mut GpuState) -> Result<()> {
        // ... 10.8 body, with `token_id` / `pos` / `rope_pos` arguments replaced by
        //     `&state.token_and_position` (+ `state.position_offset as u32` for rope).
        //     The layer probe stays, guarded: never capture with `layer_outputs` set.
        // SAFETY: one thread.
        unsafe { kernels.sample.advance_position(stream, launch_blocks(1, 32, 0), &mut state.token_and_position)? };
        Ok(())
    }
}
```

- `launch_attention` passes `&state.token_and_position` instead of `pos`.
- `copy_from_host` of 8 bytes in `forward` is a host-to-device copy with a host value: fine outside capture, frozen inside one. That is why the graph path never calls `forward`.

Code (`src/gpu/graph.rs`, draft)

```rust
use std::ptr;
use cuda_core::{CudaStream, sys};
use crate::error::{Error, Result};
use crate::gpu::kernels::ops::sample::TOKEN_SLOT;
use crate::gpu::model::GpuState;

fn check(result: sys::CUresult, call_name: &str) -> Result<()> {
    if result == sys::cudaError_enum_CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::Graph(format!("{call_name}: {result:?}")))
    }
}

/// One captured token: sample, forward, advance. Borrows the state mutably for its whole
/// life: the graph holds raw pointers into its buffers, so they must not move or drop.
pub struct TokenGraph<'state> {
    graph: sys::CUgraph,
    graph_exec: sys::CUgraphExec,
    state: &'state mut GpuState,
}

impl<'state> TokenGraph<'state> {
    pub fn capture(stream: &CudaStream, state: &'state mut GpuState,
                   enqueue: impl FnOnce(&mut GpuState) -> Result<()>) -> Result<Self> {
        let raw_stream = stream.cu_stream();
        // SAFETY: the stream is live and not capturing. THREAD_LOCAL: other host threads unaffected.
        check(unsafe { sys::cuStreamBeginCapture_v2(raw_stream, sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) }, "cuStreamBeginCapture")?;
        let enqueue_result = enqueue(state);
        let mut graph = ptr::null_mut();
        // SAFETY: ends the capture begun above, also when enqueue failed, so the stream works again.
        let end_result = check(unsafe { sys::cuStreamEndCapture(raw_stream, &mut graph) }, "cuStreamEndCapture");
        enqueue_result?;
        end_result?;
        let mut graph_exec = ptr::null_mut();
        // SAFETY: `graph` is the graph just captured.
        check(unsafe { sys::cuGraphInstantiateWithFlags(&mut graph_exec, graph, 0) }, "cuGraphInstantiate")?;
        Ok(TokenGraph { graph, graph_exec, state })
    }

    /// Runs one token. Returns the sampled token (4 bytes down, the only per-token copy).
    pub fn replay(&mut self, stream: &CudaStream) -> Result<u32> {
        if self.state.position + self.state.position_offset >= self.state.max_ctx {
            return Err(Error::OutOfBounds(format!("pos {} is over max context {}", self.state.position, self.state.max_ctx)));
        }
        // SAFETY: graph_exec is live; every buffer it points into is borrowed by `self.state`.
        check(unsafe { sys::cuGraphLaunch(self.graph_exec, stream.cu_stream()) }, "cuGraphLaunch")?;
        let mut slots = [0u32; 2];
        self.state.token_and_position.copy_to_host(stream, &mut slots)?;
        self.state.position += 1;
        Ok(slots[TOKEN_SLOT])
    }

    pub fn state(&mut self) -> &mut GpuState {
        self.state
    }
}

impl Drop for TokenGraph<'_> {
    fn drop(&mut self) {
        // SAFETY: both handles were created in `capture` and are destroyed once, exec first.
        unsafe {
            sys::cuGraphExecDestroy(self.graph_exec);
            sys::cuGraphDestroy(self.graph);
        }
    }
}
```

- Add `#[cfg(feature = "gpu")] #[error("cuda graph: {0}")] Graph(String),` to `error.rs`, `pub mod graph;` to `gpu/mod.rs`.
- `slots` copies 8 bytes. Reading only the token slot would be 4; not worth a second buffer.

Code (`src/bin/chat.rs`, GPU reply loop, draft)

```rust
#[cfg(feature = "gpu")]
fn gpu_reply(model: &GpuModel, kernels: &Kernels, stream: &CudaStream, state: &mut GpuState, settings: &SampleSettings,
             tokenizer: &Tokenizer, end_token_ids: &[u32]) -> Result<(), BoxError> {
    let mut graph = TokenGraph::capture(stream, state, |state| {
        enqueue_sample(kernels, stream, state, settings)?;
        model.enqueue_token(kernels, stream, state)
    })?;
    let mut reply_token_ids = Vec::new();
    let mut printed_bytes = 0;
    for _ in 0..MAX_REPLY_TOKENS {
        let sampled_token_id = graph.replay(stream)?;
        if end_token_ids.contains(&sampled_token_id) {
            // the graph already ran the end token; step back so "<|im_end|>\n" overwrites its cache row
            let state = graph.state();
            state.position -= 1;
            break;
        }
        reply_token_ids.push(sampled_token_id);
        let decoded_reply = tokenizer.decode(&reply_token_ids, true)?;
        print!("{}", &decoded_reply[printed_bytes..]);
        std::io::stdout().flush()?;
        printed_bytes = decoded_reply.len();
    }
    Ok(())
}
```

- One capture per reply. Capture + instantiate costs ~1 ms, nothing next to a 256-token reply. Holding one graph for the whole session would need the graph and the state in one struct (self-referential); not worth it yet.
- Rewinding works because attention reads rows `0..=pos` only. The stale row is overwritten by the next token.
- Prompt and the closing `"<|im_end|>\n"` still go through `forward`.

Code (`tests/gpu_model.rs` addition, draft)

```rust
use cuda_core::DeviceBuffer;
use loader::gpu::graph::TokenGraph;
use loader::gpu::launch_blocks;
use loader::gpu::model::{SampleSettings, enqueue_sample};

#[test]
fn graph_greedy_matches_stream_greedy() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let tokenizer = Tokenizer::from_file(model_dir().join("tokenizer.json")).map_err(|error| error.to_string())?;
    let token_ids = tokenizer.encode(PROMPT, false).map_err(|error| error.to_string())?.get_ids().to_vec();
    let settings = SampleSettings { temperature: 0.0, top_p: 1.0, seed: 0 };

    // reference: plain forward + host argmax
    let mut state = GpuState::new(&model, MAX_CTX, &stream)?;
    for &token_id in &token_ids {
        model.forward(&kernels, &stream, &mut state, token_id)?;
    }
    let mut sampler = Sampler::new(0);
    sampler.temperature = 0.0;
    let mut want = Vec::new();
    for _ in 0..20 {
        let next_token_id = sampler.sample(&mut state.logits.to_host_vec(&stream)?);
        want.push(next_token_id);
        model.forward(&kernels, &stream, &mut state, next_token_id)?;
    }

    // graph: same prompt, then 20 replays
    let mut graph_state = GpuState::new(&model, MAX_CTX, &stream)?;
    for &token_id in &token_ids {
        model.forward(&kernels, &stream, &mut graph_state, token_id)?;
    }
    let mut graph = TokenGraph::capture(&stream, &mut graph_state, |state| {
        enqueue_sample(&kernels, &stream, state, &settings)?;
        model.enqueue_token(&kernels, &stream, state)
    })?;
    let got: Vec<u32> = (0..20).map(|_| graph.replay(&stream)).collect::<Result<_, _>>()?;
    assert_eq!(got, want);
    Ok(())
}

#[test]
fn device_top_k_matches_cpu() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let logits = random_vec(151936, 21);
    let logits_device = DeviceBuffer::from_host(&stream, &logits)?;
    let mut top_values = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
    let mut top_ids = DeviceBuffer::<u32>::zeroed(&stream, 16)?;
    // SAFETY: one block of 1024 threads, 16 output slots.
    unsafe { kernels.sample.top_k(stream.as_ref(), launch_blocks(1, 1024, 0), &logits_device, &mut top_values, &mut top_ids)? };
    let want: Vec<u32> = top_k_ids(&logits, 16).iter().map(|token_id| *token_id as u32).collect();
    assert_eq!(top_ids.to_host_vec(&stream)?, want);
    Ok(())
}
```

- Top-p sampling cannot match the CPU token for token (different RNG). Check it by distribution: sample 10k times from fixed logits, compare frequencies with the CPU `Sampler`.

Watch out

- Host values passed as kernel arguments during capture are frozen. `pos` must come from device memory.
- `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`: other host threads unaffected.
- Device RNG ≠ CPU `StdRng`. Compare CPU and GPU in greedy only.

Future hook: solver on a side stream; conflict flag (4 B) rides with the token copy (ROADMAP decode lag). Graphs can hold both streams via events.

Rust design

- `TokenGraph` is the only type with graph `unsafe`. One SAFETY comment per driver call.

Break it

- Inside the capture closure, pass `state.position as u32` to `kv_write` instead of reading `token_and_position`. Expect: every replay writes the same cache row, the one current at capture. Text degrades after a few tokens.
- Call `state.logits.to_host_vec(stream)` inside the capture closure. Expect: capture fails; a synchronizing call invalidates stream capture.
- Try to read `graph_state.position` while the `TokenGraph` is alive. Expect: a borrow error at compile time. That error is the lifetime doing its job: the graph holds raw pointers into that state.

Check yourself

- Why does sampling hash `(seed, position)` instead of keeping an RNG state on the device?
AnswerA replayed graph runs identical kernels with identical arguments. A counter-based hash needs no state to advance, and the position already changes every token.
- Why does the chat loop step the position back after an end token?
AnswerThe graph already ran the forward pass for the end token at that position. The host then feeds `"<|im_end|>\n"` itself, which should overwrite that cache row, not follow it.

Done when

- [ ] Scoreboard: `10.9-graph` row recorded.
- [ ] Per token: 4 bytes to host, 0 bytes up.
- [ ] Graph replays a whole token. Greedy text unchanged.
- [ ] Launches per token and tok/s, before and after.

## Step 10.10: Fusion

Why

- After graphs, each kernel still costs ramp-up, tail, and a reload of activations.
- ~380 kernels per token. Target ~6 per layer.
- Fusion points are where logic stream hooks land.

Files

- Update: `src/gpu/kernels/mod.rs` (`fused::*`), `src/gpu/kernels/device.rs` (prologue and epilogue helpers), `src/gpu/weights.rs` (interleave gate/up rows), `src/gpu/model.rs` (`forward` uses fused kernels; old body kept as `forward_unfused` for tests), `tests/gpu_model.rs`.

How

One fusion at a time. Re-run `tests/gpu_model.rs` after each.

- RMSNorm into the GEMV prologue. Each GEMV block recomputes sum of squares of `residual` (896 values, from L2), writes normalized input into shared memory, then runs the GEMV. Removes the RMSNorm kernel and the `normed` buffer.
- QKV epilogue: bias, RoPE, BF16 KV write. RoPE needs rows j and j + 32 of one head together: one warp computes both rows and rotates them in registers.
- gate_up + `silu_mul`: interleave rows at upload (gate row j, up row j). One warp computes both, writes `silu(gate) * up` only.
- o_proj + residual add: epilogue `residual[row] += sum`. One warp owns each row: no race.
- down + residual add: same.

What to do

1. `device.rs`: `norm_into_shared`, `rope_pair`, `store_kv_bf16`, `silu`.
2. `kernels.rs`, in order: `norm_logits` (final norm + logits), `norm_gate_up_silu`, `linear_residual` (serves both down and o_proj), `norm_qkv_rope_kv`.
3. `weights.rs`: `gate_up` rows interleaved. `forward_unfused` keeps the plain GEMV; `silu_mul` reads the interleaved pairs.
4. `model.rs`: per layer `norm_qkv_rope_kv`, `attention_partial`, `attention_combine`, `linear_residual` (o), `norm_gate_up_silu`, `linear_residual` (down). 6 kernels. x 24 + `norm_logits` + sampling = ~146 per token.
5. Re-capture the graph (10.9).

Hardware map

- Prologue cost: each of 144 qkv blocks reads 3.5 KB `residual` + 3.5 KB norm weight. ~1 MB extra, from L2, not DRAM. Check in Nsight: DRAM bytes ≈ weights only.
- Shared per GEMV block: normalized input, 896 f32 = 3.5 KB.

```text
norm_qkv_rope_kv, qkv rows (1152):

| q head 0 | q head 1 | ... | q head 13 | k head 0 | k head 1 | v head 0 | v head 1 |   64 rows each
one head:  | rows 0 .. 31 | rows 32 .. 63 |

warp p (0 .. 575): head = p / 32, j = p % 32  ->  rows head*64 + j and head*64 + j + 32
  all lanes: dot products of both rows with the normalized input in shared
  lane 0:    + bias, RoPE(x, y) for q and k heads, then store
             q -> qkv buffer, k / v -> BF16 cache row pos (never touch qkv)
```

Rust to GPU

- Many kernel arguments: check struct-by-value kernel params (examples `repr_align_block_args`, `packed_aggregate_abi`). Else keep explicit argument lists.
- Prologue and epilogue helpers are inlined into each fused kernel.

Code (`src/gpu/kernels/device.rs` additions, draft)

```rust
/// RMSNorm prologue. Every block recomputes rms(residual) (3.5 KB, from L2) and stores
/// residual * weight / rms in dynamic shared memory. Returns it as quads for dot_bf16x8.
///
/// # Safety
/// `shared_mem_bytes >= hidden * 4`, `partials` has MAX_WARPS shared slots, every thread calls this.
#[inline(always)]
pub unsafe fn norm_into_shared(residual: &[f32], norm_weight: &[f32], eps: f32, partials: *mut f32) -> *const F32x4 {
    let hidden_size = norm_weight.len();
    let shared_input: *mut f32 = DynamicSharedArray::<f32, 16>::get();
    let thread_in_block = thread::threadIdx_x() as usize;
    let block_threads = thread::blockDim_x() as usize;
    let mut sum_of_squares = 0.0f32;
    let mut col = thread_in_block;
    while col < hidden_size {
        let value = residual[col];
        unsafe { *shared_input.add(col) = value };
        sum_of_squares += value * value;
        col += block_threads;
    }
    let rms = (eps + unsafe { block_sum(sum_of_squares, partials) } / hidden_size as f32).sqrt();
    col = thread_in_block;
    while col < hidden_size {
        // same thread wrote this slot above: no barrier needed before rewriting it
        unsafe { *shared_input.add(col) = *shared_input.add(col) * norm_weight[col] / rms };
        col += block_threads;
    }
    thread::sync_threads();
    shared_input as *const F32x4
}

/// This lane's share of one row's dot product with the shared input, UNROLL loads in flight.
/// Finish with `warp_sum`.
///
/// # Safety
/// `shared_input` holds `row_vectors.len() * 2` quads.
#[inline(always)]
pub unsafe fn lane_dot_from_shared(row_vectors: &[U16x8], shared_input: *const F32x4) -> f32 {
    const UNROLL: usize = 4;
    let lane = warp::lane_id() as usize;
    let vectors_per_row = row_vectors.len();
    let mut partial_sum = 0.0f32;
    let mut vector_index = lane;
    while vector_index < vectors_per_row {
        let mut weights = [U16x8::splat(0); UNROLL];
        for step in 0..UNROLL {
            let step_index = vector_index + step * WARP_SIZE;
            if step_index < vectors_per_row {
                weights[step] = row_vectors[step_index];
            }
        }
        for step in 0..UNROLL {
            let step_index = vector_index + step * WARP_SIZE;
            if step_index < vectors_per_row {
                let (input_low, input_high) = unsafe { (*shared_input.add(2 * step_index), *shared_input.add(2 * step_index + 1)) };
                partial_sum += dot_bf16x8(weights[step], input_low, input_high);
            }
        }
        vector_index += UNROLL * WARP_SIZE;
    }
    partial_sum
}

#[inline(always)]
pub fn rope_pair(x: f32, y: f32, cosine: f32, sine: f32) -> (f32, f32) {
    (x * cosine - y * sine, y * cosine + x * sine)
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
```

- `lane_dot_from_shared` is the inner loop of `linear` (10.6 rung 5) pulled out. Every fused GEMV calls it, so tuning it once tunes all of them. Rewrite `linear` on top of it too.
- No separate `store_kv_bf16` helper: it is one `f32_to_bf16_rne` per value.

Code (`src/gpu/weights.rs` change, draft: interleave gate and up rows)

```rust
impl ArenaBuilder {
    /// Rows alternate: even_rows[0], odd_rows[0], even_rows[1], ... One warp then reads gate j and up j side by side.
    fn push_interleaved_rows(&mut self, even_rows: &[u16], odd_rows: &[u16], rows_each: usize, cols: usize) -> GpuMatrix {
        let offset = self.bits.len().next_multiple_of(ARENA_ALIGN_ELEMENTS);
        self.bits.resize(offset, 0);
        for row in 0..rows_each {
            self.bits.extend_from_slice(&even_rows[row * cols..(row + 1) * cols]);
            self.bits.extend_from_slice(&odd_rows[row * cols..(row + 1) * cols]);
        }
        GpuMatrix { offset, rows: 2 * rows_each, cols }
    }
}

// in upload:
            let gate_up = arena.push_interleaved_rows(
                &weight_bits("mlp.gate_proj", intermediate_size, hidden_size)?,
                &weight_bits("mlp.up_proj", intermediate_size, hidden_size)?,
                intermediate_size, hidden_size);
```

Code (`src/gpu/kernels/mod.rs`, `silu_mul` change for the unfused path, draft)

```rust
        /// activated[i] = silu(gate_up[2i]) * gate_up[2i + 1]. gate_up rows are interleaved now (10.10).
        #[kernel]
        pub fn silu_mul(gate_up: &[f32], mut activated: DisjointSlice<f32>) {
            let index = thread::index_1d();
            let element = index.get();
            if let Some(activated_value) = activated.get_mut(index) {
                let gate = gate_up[2 * element];
                *activated_value = gate / (1.0 + (-gate).exp()) * gate_up[2 * element + 1];
            }
        }
```

- Separate output buffer: in place, thread i would write slot i while thread i / 2 reads it. `GpuState` gains `activated: DeviceBuffer<f32>` (`[intermediate]`); `down` reads it.

Code (`src/gpu/kernels/mod.rs`, `fused` module, draft)

```rust
    pub mod fused {
        use cuda_device::convert::f32_to_bf16_rne;
        use cuda_device::vector::{self, U16x8};
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};
        use crate::gpu::kernels::device::{MAX_WARPS, WARP_SIZE, lane_dot_from_shared, norm_into_shared, rope_pair, silu, stage_input_in_shared, warp_sum};
        use super::attention::HEAD_DIM;
        use super::sample::POSITION_SLOT;

        /// RMSNorm + qkv projection + bias + RoPE + BF16 KV write.
        /// One warp per RoPE pair: rows j and j + 32 of one head, so the rotation happens in lane 0's registers.
        /// q goes to `qkv` (attention reads it there); k and v go straight to the cache.
        #[kernel]
        pub fn norm_qkv_rope_kv(arena: &[u16], qkv_offset: usize, residual: &[f32], attn_norm: &[f32], eps: f32, qkv_bias: &[f32],
                                rope_table: &[f32], token_and_position: &[u32], position_offset: u32, num_q_heads: u32, num_kv_heads: u32,
                                mut qkv: DisjointSlice<f32>, mut k_cache: DisjointSlice<u16>, mut v_cache: DisjointSlice<u16>) {
            static mut PARTIALS: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            let hidden_size = attn_norm.len();
            // SAFETY: launched with hidden * 4 shared bytes; all threads reach this.
            let shared_input = unsafe { norm_into_shared(residual, attn_norm, eps, SharedArray::as_raw_mut_ptr(&raw mut PARTIALS)) };

            let half = HEAD_DIM / 2;
            let qkv_rows = qkv.len();
            let pair_index = thread::index_1d().get() / WARP_SIZE;
            if pair_index >= qkv_rows / 2 {
                return;
            }
            let head = pair_index / half;
            let pair_in_head = pair_index % half;
            let first_row = head * HEAD_DIM + pair_in_head;
            let second_row = first_row + half;
            let vectors_per_row = hidden_size / 8;
            let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[qkv_offset..qkv_offset + qkv_rows * hidden_size]) else { return };
            let row_vectors = |row: usize| &weight_vectors[row * vectors_per_row..(row + 1) * vectors_per_row];
            // SAFETY: shared_input holds hidden / 4 quads.
            let first_sum = warp_sum(unsafe { lane_dot_from_shared(row_vectors(first_row), shared_input) }) + qkv_bias[first_row];
            let second_sum = warp_sum(unsafe { lane_dot_from_shared(row_vectors(second_row), shared_input) }) + qkv_bias[second_row];
            if warp::lane_id() != 0 {
                return;
            }

            let (num_q_heads, num_kv_heads) = (num_q_heads as usize, num_kv_heads as usize);
            let rotated_heads = num_q_heads + num_kv_heads;
            let pos = token_and_position[POSITION_SLOT] as usize;
            let (first_value, second_value) = if head < rotated_heads {
                let table_index = ((pos + position_offset as usize) * half + pair_in_head) * 2;
                rope_pair(first_sum, second_sum, rope_table[table_index], rope_table[table_index + 1])
            } else {
                (first_sum, second_sum) // v: no RoPE
            };
            // SAFETY: rows first_row and second_row belong to this warp; cache slots are derived from them, so also unique.
            unsafe {
                if head < num_q_heads {
                    *qkv.get_unchecked_mut(first_row) = first_value;
                    *qkv.get_unchecked_mut(second_row) = second_value;
                } else {
                    let is_k = head < rotated_heads;
                    let kv_head = if is_k { head - num_q_heads } else { head - rotated_heads };
                    let cache_index = pos * num_kv_heads * HEAD_DIM + kv_head * HEAD_DIM + pair_in_head;
                    let cache = if is_k { &mut k_cache } else { &mut v_cache };
                    *cache.get_unchecked_mut(cache_index) = f32_to_bf16_rne(first_value);
                    *cache.get_unchecked_mut(cache_index + half) = f32_to_bf16_rne(second_value);
                }
            }
        }

        /// RMSNorm + gate/up projection + silu * up. Rows interleaved: row 2j = gate j, 2j + 1 = up j.
        /// One warp per j writes only activated[j]; gate and up never reach memory.
        #[kernel]
        pub fn norm_gate_up_silu(arena: &[u16], gate_up_offset: usize, residual: &[f32], mlp_norm: &[f32], eps: f32, mut activated: DisjointSlice<f32>) {
            static mut PARTIALS: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            let hidden_size = mlp_norm.len();
            let shared_input = unsafe { norm_into_shared(residual, mlp_norm, eps, SharedArray::as_raw_mut_ptr(&raw mut PARTIALS)) };
            let intermediate_size = activated.len();
            let element = thread::index_1d().get() / WARP_SIZE;
            if element >= intermediate_size {
                return;
            }
            let vectors_per_row = hidden_size / 8;
            let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[gate_up_offset..gate_up_offset + 2 * intermediate_size * hidden_size]) else { return };
            let gate_row = 2 * element;
            let gate = warp_sum(unsafe { lane_dot_from_shared(&weight_vectors[gate_row * vectors_per_row..(gate_row + 1) * vectors_per_row], shared_input) });
            let up = warp_sum(unsafe { lane_dot_from_shared(&weight_vectors[(gate_row + 1) * vectors_per_row..(gate_row + 2) * vectors_per_row], shared_input) });
            if warp::lane_id() == 0 {
                // SAFETY: one warp per element.
                unsafe { *activated.get_unchecked_mut(element) = silu(gate) * up };
            }
        }

        /// residual[row] += W[row] · input. Used for o_proj (input = attn) and down (input = activated):
        /// the two fusions in the plan are one kernel launched twice.
        #[kernel]
        pub fn linear_residual(arena: &[u16], weight_offset: usize, cols: u32, input: &[f32], mut residual: DisjointSlice<f32>) {
            let cols = cols as usize;
            let shared_input = unsafe { stage_input_in_shared(input, cols) };
            let rows = residual.len();
            let row = thread::index_1d().get() / WARP_SIZE;
            if row >= rows {
                return;
            }
            let vectors_per_row = cols / 8;
            let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[weight_offset..weight_offset + rows * cols]) else { return };
            let row_sum = warp_sum(unsafe { lane_dot_from_shared(&weight_vectors[row * vectors_per_row..(row + 1) * vectors_per_row], shared_input) });
            if warp::lane_id() == 0 {
                // SAFETY: one warp owns residual[row]; it reads then writes, no other thread touches it.
                unsafe { *residual.get_unchecked_mut(row) += row_sum };
            }
        }

        /// Final RMSNorm + logits. Grid-stride over rows: a fixed grid (a few blocks per SM)
        /// pays the norm prologue once per block instead of once per 8 rows of 151936.
        #[kernel]
        pub fn norm_logits(arena: &[u16], embed_offset: usize, residual: &[f32], final_norm: &[f32], eps: f32, mut logits: DisjointSlice<f32>) {
            static mut PARTIALS: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            let hidden_size = final_norm.len();
            let shared_input = unsafe { norm_into_shared(residual, final_norm, eps, SharedArray::as_raw_mut_ptr(&raw mut PARTIALS)) };
            let vocab_size = logits.len();
            let vectors_per_row = hidden_size / 8;
            let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[embed_offset..embed_offset + vocab_size * hidden_size]) else { return };
            let total_warps = thread::gridDim_x() as usize * thread::blockDim_x() as usize / WARP_SIZE;
            let mut row = thread::index_1d().get() / WARP_SIZE;
            while row < vocab_size {
                let row_sum = warp_sum(unsafe { lane_dot_from_shared(&weight_vectors[row * vectors_per_row..(row + 1) * vectors_per_row], shared_input) });
                if warp::lane_id() == 0 {
                    unsafe { *logits.get_unchecked_mut(row) = row_sum };
                }
                row += total_warps;
            }
        }
    }
```

- `norm_qkv_rope_kv`: 1152 rows / 2 = 576 warps = 72 blocks. A block per head gives only 18 blocks; a warp per pair keeps RoPE local and fills more SMs.
- Every fused kernel still reads residual from L2 once per block. Nsight: DRAM bytes should stay ≈ weight bytes.
- Add `pub fused: ops::fused::LoadedModule` to `Kernels`.

Code (`src/gpu/model.rs`, fused `enqueue_token`, draft)

```rust
const LOGITS_BLOCKS: usize = 46 * 8;

impl GpuModel {
    /// 6 kernels per layer. The 10.9 body is kept as `enqueue_token_unfused` (oracle for this one).
    pub fn enqueue_token(&self, kernels: &Kernels, stream: &CudaStream, state: &mut GpuState) -> Result<()> {
        let cfg = &self.cfg;
        let hidden_size = cfg.hidden_size;
        let warps_per_block = GEMV_BLOCK_THREADS as usize / WARP_SIZE;
        let input_shared = (hidden_size * 4) as u32;
        let (num_q_heads, num_kv_heads) = (cfg.num_attention_heads as u32, cfg.num_key_value_heads as u32);

        // SAFETY (every launch): grids = rows (or pairs) / warps per block, shared = input length * 4,
        // matrices inside the arena, all state buffers sized from Config.
        unsafe { kernels.elementwise.embed_lookup(stream, launch_per_element(hidden_size, 256), &self.arena, self.token_embeddings.offset, &state.token_and_position, &mut state.residual)? };
        for (layer_index, layer) in self.layers.iter().enumerate() {
            let qkv_pairs = layer.qkv.rows / 2;
            unsafe {
                kernels.fused.norm_qkv_rope_kv(stream, launch_blocks(qkv_pairs.div_ceil(warps_per_block), GEMV_BLOCK_THREADS, input_shared),
                    &self.arena, layer.qkv.offset, &state.residual, &layer.attn_norm, cfg.rms_norm_eps, &layer.qkv_bias, &state.rope_table,
                    &state.token_and_position, state.position_offset as u32, num_q_heads, num_kv_heads,
                    &mut state.qkv, &mut state.k_cache[layer_index], &mut state.v_cache[layer_index])?;
            }
            launch_attention(kernels, stream, state, layer_index, cfg.num_key_value_heads)?;
            launch_linear_residual(kernels, stream, self, &layer.o, &state.attn, &mut state.residual)?;
            unsafe {
                kernels.fused.norm_gate_up_silu(stream, launch_blocks(cfg.intermediate_size.div_ceil(warps_per_block), GEMV_BLOCK_THREADS, input_shared),
                    &self.arena, layer.gate_up.offset, &state.residual, &layer.mlp_norm, cfg.rms_norm_eps, &mut state.activated)?;
            }
            launch_linear_residual(kernels, stream, self, &layer.down, &state.activated, &mut state.residual)?;
        }
        unsafe {
            kernels.fused.norm_logits(stream, launch_blocks(LOGITS_BLOCKS, GEMV_BLOCK_THREADS, input_shared), &self.arena,
                self.token_embeddings.offset, &state.residual, &self.final_norm, cfg.rms_norm_eps, &mut state.logits)?;
            kernels.sample.advance_position(stream, launch_blocks(1, 32, 0), &mut state.token_and_position)?;
        }
        Ok(())
    }
}

fn launch_linear_residual(kernels: &Kernels, stream: &CudaStream, model: &GpuModel, matrix: &GpuMatrix,
                          input: &DeviceBuffer<f32>, residual: &mut DeviceBuffer<f32>) -> Result<()> {
    let warps_per_block = GEMV_BLOCK_THREADS as usize / WARP_SIZE;
    let launch_config = launch_blocks(matrix.rows.div_ceil(warps_per_block), GEMV_BLOCK_THREADS, (matrix.cols * 4) as u32);
    // SAFETY: one warp per row = per residual element; shared holds `cols` f32.
    unsafe { kernels.fused.linear_residual(stream, launch_config, &model.arena, matrix.offset, matrix.cols as u32, input, residual)? };
    Ok(())
}
```

- 1 + 24 x 6 + 2 = 147 launches, plus 1 or 2 for sampling. Was ~380.
- The `qkv` buffer is now only the q part in use; k and v rows of it stay stale. Fine: nothing reads them.

Code (`tests/gpu_model.rs` addition, draft)

```rust
#[test]
fn fused_forward_matches_unfused() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let tokenizer = Tokenizer::from_file(model_dir().join("tokenizer.json")).map_err(|error| error.to_string())?;
    let token_ids = tokenizer.encode(PROMPT, false).map_err(|error| error.to_string())?.get_ids().to_vec();
    let mut fused_state = GpuState::new(&model, MAX_CTX, &stream)?;
    let mut unfused_state = GpuState::new(&model, MAX_CTX, &stream)?;
    for &token_id in &token_ids {
        model.forward(&kernels, &stream, &mut fused_state, token_id)?;
        model.forward_unfused(&kernels, &stream, &mut unfused_state, token_id)?;
        assert_close(&format!("logits after token {token_id}"), &fused_state.logits.to_host_vec(&stream)?,
            &unfused_state.logits.to_host_vec(&stream)?, 1e-3, 1e-3);
    }
    Ok(())
}
```

- `forward_unfused` = `forward` with `enqueue_token_unfused`. Two entry points, one shared prologue (write `[token, position]`).

Watch out

- Never read and write `residual` in one kernel unless each element has one owner thread that reads before writing.
- Fusion changes sum order slightly. Re-check greedy text.

Future hook: read map = 7 extra dot products in the RMSNorm prologue at layer `l_r`. Edge capture inside attention and `o_proj` (ROADMAP decision 11, memory mapping). Prologue and epilogue as separate device fns: adding one = one call.

Rust design

- `forward_unfused` stays as the GPU-side oracle for fused kernels. CPU stays the oracle for both.

Break it

- Delete the final `sync_threads` in `norm_into_shared`. Expect: `racecheck` flags it; some warps read half-normalized input. Results look almost right, which makes it dangerous.
- Upload `gate_up` stacked (10.3) but keep `norm_gate_up_silu`. Expect: `fused_forward_matches_unfused` fails at layer 0. The kernel multiplies two gate rows instead of gate by up.
- Launch `linear_residual` with half the blocks. Expect: rows past the half never get added; the residual drifts from layer 0.

Check yourself

- Every fused GEMV block recomputes RMSNorm. Why doesn't that cost DRAM bandwidth?
AnswerThe residual (3.5 KB) and the norm weight (3.5 KB) stay in the 4 MB L2 after the first block reads them. The repeats are L2 hits.
- Why is `norm_logits` grid-stride while the other fused kernels are one warp per row?
AnswerOne warp per row would be 18992 blocks, each repeating the norm prologue: about 133 MB of L2 reads. A fixed grid of a few blocks per SM pays the prologue a few hundred times instead.

Done when

- [ ] Scoreboard: `10.10-fused` row recorded.
- [ ] ≤ 7 kernels per layer.
- [ ] tok/s and % of ceiling. DRAM bytes per token ≈ weights + KV (Nsight).
- [ ] Greedy text unchanged.

## Step 10.11: Batched prefill: tensor cores and FlashAttention-2

Why

- Token-by-token prompt = one weight read per token. Batched = one weight read for all rows. Compute-bound.
- Logic stream solves between layers of a batched prefill (ROADMAP).

Files

- Update: `src/gpu/kernels/mod.rs` (`gemm::gemm_naive`, `gemm_tiled`, `gemm_mma`; `attention::attention_prefill`; `prefill` row helpers), `src/gpu/model.rs` (`GpuModel::prefill_layers`, `prefill`, `PrefillScratch` with `[max_prompt, ...]` buffers), `src/bin/chat.rs` (prompt via `prefill`), `src/bin/gpu_bench.rs` (GEMM table at M = 512), `tests/gpu_ops.rs`, `tests/gpu_model.rs`.

How

GEMM ladder. Each rung vs cuBLASLt at M = 512 (10.2 table).

1. Naive: one thread per output.
2. Shared memory tiling: block tile + K loop (Boehm kernels 2, 3).
3. Register tiling, then warp tiling (Boehm 4, 5, 10).
4. Tensor cores: `wmma::mma_m16n8k16_f32_bf16(acc, a_frag, b_frag)` per warp. Fragments from shared memory with `ldmatrix_x4`. Armbruster uses f16 `m16n8k8` on Turing: same ideas.
5. `cp.async` global to shared without registers (`cp_async_cg_16`, `cp_async_commit_group`, `cp_async_wait_group`). Double buffer: load tile k + 1 while computing tile k.
6. Swizzled shared layout: XOR row bits into the column index. Removes `ldmatrix` bank conflicts. Check `cuda_device::swizzle`.

- Prefill attention: causal FlashAttention-2 forward.
  - Block = 64 query rows of one q head. 4 warps x 16 rows (matches m16).
  - Loop over K/V tiles of 64 positions: `S = Q Kᵀ` (mma), online softmax per row in registers, `O += P V` (mma).
  - Causal: skip tiles above the diagonal, mask the diagonal tile.
  - GQA: one K/V tile serves the q tiles of 7 heads.

What to do

1. `tests/gpu_ops.rs`: a single `16 x 8 x 16` mma vs CPU before any full GEMM.
2. `kernels.rs`: GEMM rungs. Winner gets the 10.10 epilogues (bias, RoPE, KV write, `silu_mul`, residual).
3. `kernels.rs`: `attention_prefill`.
4. `model.rs`: `prefill(&self, kernels, stream, state, scratch, token_ids: &[u32]) -> Result<()>`, starting at `state.position`. Layer-major: all prompt tokens through layer l, then l + 1. Writes K, V for every prompt position.
5. `chat.rs`: prompt via `prefill`, then the decode graph.
6. Tests: logits after `prefill` = logits after token-by-token `forward` (tolerance). Greedy text identical.

Hardware map (starting point, tune)

- Block tile 128 (M) x 128 (N) x 32 (K). 4 warps, warp tile 64 x 64.
- Per warp per k16 step: 4 (m16) x 8 (n8) = 32 mma.
- Accumulators per thread: 64 x 64 / 32 = 128 f32 registers.
- Shared: A 128 x 32 BF16 = 8 KB, B 8 KB. Double buffer 32 KB.
- `m16n8k16` fragments per lane: A 4 x `u32` (8 BF16), B 2 x `u32`, C 4 x f32. `mma_frag` maps (lane, slot) to (row, col).
- `ldmatrix_x4`: each lane gives one 16 B row address, warp loads four 8 x 8 tiles. Rows with stride 64 B hit the same banks: conflicts until swizzled.
- ~1 to 2 blocks per SM (registers). Fine for GEMM: instruction-level parallelism matters more than occupancy.
- gate_up at M = 512: 4 x 76 = 304 blocks = ~6.6 waves on 46 SMs. Last wave partly empty (tail).

```text
gemm_mma: block tile 128 x 128 (M x N), K step 32; 4 warps in 2 x 2, warp tile 64 x 64

            N ->  0          64         128
   M   0   +----------+----------+
   |       |  warp 0  |  warp 1  |     warp tile = 4 (m16) x 8 (n8) mma tiles
   v  64   +----------+----------+     = 32 mma per k16 step, 128 f32 accumulators per lane
           |  warp 2  |  warp 3  |
     128   +----------+----------+

shared tile row = 32 BF16 = 64 B = 4 chunks of 16 B. Bank group (16 B = 4 banks) = (row * 4 + chunk) % 8
  ldmatrix reads chunk 0 of rows 0 .. 7:
    no swizzle:              groups 0 4 0 4 0 4 0 4   -> 4 rows per group: 4-way conflict
    chunk ^ ((row / 2) % 4): groups 0 4 1 5 2 6 3 7   -> all 8 groups: conflict-free

cp.async double buffer, per K tile:
    stage 0: [ load tile 0 ][ compute 0              ][ load tile 2 ][ compute 2 ] ...
    stage 1:                [ load tile 1 ][ compute 1               ][ load 3 ] ...
```

```text
attention_prefill, one warp = 16 query rows of one q head:

Q fragments (16 x 64)  --mma, K tile via ldmatrix-->        S: 8 C-fragments (16 rows x 64 keys)
S: scale, causal mask, row max over the 4 lanes of a quad, exp       registers only
C-fragments of key groups 2s and 2s+1  ==  A-fragment of k-step s    pack to BF16, no shuffle
P (A fragments)  --mma, V tile via ldmatrix.trans-->        O: 8 C-fragments (16 rows x 64 dims)
next K/V tile: O *= exp(old max - new max), repeat; end: O / row sum
```

Rust to GPU

- Fragments = `[u32; 4]`, `[u32; 2]`, `[f32; 4]` in registers. BF16 pairs packed into `u32`.
- `ldmatrix_*`, `mma_*`, `cp_async_*` are `unsafe fn`. Contracts: all 32 lanes converged, shared addresses 16 B aligned, `cp_async_wait_group` + `sync_threads` before reading staged data.
- `ldmatrix_x4(smem_ptr: *const u32)` takes a raw pointer into a `SharedArray`. `*_shared_u32` variants take a 32-bit shared address.
- Examples: `tiled_gemm`, `gemm`, `generated_ldmatrix`, `cp_async_small`, `cp_async_zfill`.

Layout facts every kernel below relies on (from the `mma_m16n8k16_f32_bf16` and `ldmatrix_x4` docs at `ec4aa47`). `group = lane / 4`, `thread_in_group = lane % 4`:

```text
mma.m16n8k16.row.col: D[16x8] = A[16x16] · B[16x8] + C
  A (row-major, 4 x u32, 2 BF16 each, low half = lower column):
    a[0] = A[group    ][2t, 2t+1]      a[2] = A[group    ][2t+8, 2t+9]
    a[1] = A[group + 8][2t, 2t+1]      a[3] = A[group + 8][2t+8, 2t+9]      (t = thread_in_group)
  B ("col" = stored as [n][k], k contiguous; exactly a row of W[N, K]):
    b[0] = B[k = 2t, 2t+1][n = group]  b[1] = B[k = 2t+8, 2t+9][n = group]
  C / D (4 x f32):
    c[0], c[1] = row group,     cols 2t, 2t+1
    c[2], c[3] = row group + 8, cols 2t, 2t+1

ldmatrix.x4: lane L gives the address of row (L % 8) of 8x8 matrix (L / 8).
  Returned register m = matrix m, row lane / 4, column pair lane % 4.
  .trans: register m = matrix m, rows 2t and 2t+1, column lane / 4 (transposed).

So, for a tile stored row-major in shared memory:
  A 16x16 at (row0, col0):         lane row = row0 + L % 16,                col = col0 + (L / 16) * 8
  B as [n][k], two n8 fragments:   lane n   = n0 + L % 8 + (L / 16) * 8,    k   = k0 + ((L / 8) % 2) * 8
                                   -> registers [0, 1] = fragment for n0..n0+8, [2, 3] = n0+8..n0+16
  B from [k][n] (V tile), .trans:  lane k   = k0 + L % 8 + ((L / 8) % 2) * 8, n = n0 + (L / 16) * 8
                                   -> registers [0, 1] = n0..n0+8, [2, 3] = n0+8..n0+16
```

- Prefill GEMM inputs are BF16 (tensor cores take BF16 A and B). The kernel that feeds a GEMM writes a BF16 copy of its output: RMSNorm, `silu_mul`, attention. Residual stays f32.
- `Y[M, N] = X[M, K] · W[N, K]ᵀ` maps directly: X is A, a weight row is a column of B. No transpose anywhere.

Code (`src/gpu/kernels/mod.rs`, `gemm` module, draft)

```rust
    pub mod gemm {
        use cuda_device::async_copy::{cp_async_cg_16, cp_async_cg_zfill_16, cp_async_commit_group, cp_async_wait_group};
        use cuda_device::convert::bf16_to_f32;
        use cuda_device::wmma::{ldmatrix_x4, mma_m16n8k16_f32_bf16};
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};
        use crate::gpu::kernels::device::WARP_SIZE;

        /// Epilogue shared by every rung: optional bias, then store or accumulate (residual add).
        ///
        /// # Safety
        /// `index` is written by exactly one thread of the launch.
        #[inline(always)]
        unsafe fn store_output(output: &mut DisjointSlice<f32>, index: usize, value: f32, accumulate: bool) {
            let slot = unsafe { output.get_unchecked_mut(index) };
            if accumulate { *slot += value } else { *slot = value }
        }

        /// One m16n8k16 straight from global memory, fragments built by hand from the layout table.
        /// left [16, 16] row-major, right [8, 16] (n rows, k cols), product [16, 8]. Launch: one warp.
        #[kernel]
        pub fn mma_single(left_bits: &[u16], right_bits: &[u16], mut product: DisjointSlice<f32>) {
            let lane = warp::lane_id() as usize;
            let (group, thread_in_group) = (lane / 4, lane % 4);
            let packed_pair = |bits: &[u16], index: usize| bits[index] as u32 | ((bits[index + 1] as u32) << 16);
            let col = thread_in_group * 2;
            let left_fragment = [
                packed_pair(left_bits, group * 16 + col),
                packed_pair(left_bits, (group + 8) * 16 + col),
                packed_pair(left_bits, group * 16 + col + 8),
                packed_pair(left_bits, (group + 8) * 16 + col + 8),
            ];
            let right_fragment = [packed_pair(right_bits, group * 16 + col), packed_pair(right_bits, group * 16 + col + 8)];
            // SAFETY: all 32 lanes converged, fragments in the documented layout.
            let result = unsafe { mma_m16n8k16_f32_bf16([0.0; 4], left_fragment, right_fragment) };
            for slot in 0..4 {
                let row = group + (slot / 2) * 8;
                // SAFETY: (row, col + slot % 2) is unique per (lane, slot).
                unsafe { *product.get_unchecked_mut(row * 8 + col + slot % 2) = result[slot] };
            }
        }

        /// Rung 1. One thread per output element. Neighbouring threads read different weight rows: slow.
        #[kernel]
        pub fn gemm_naive(input_bits: &[u16], arena: &[u16], weight_offset: usize, token_rows: u32, out_features: u32, in_features: u32,
                          bias: &[f32], accumulate: u32, mut output: DisjointSlice<f32>) {
            let (token_rows, out_features, in_features) = (token_rows as usize, out_features as usize, in_features as usize);
            let element = thread::index_1d().get();
            if element >= token_rows * out_features {
                return;
            }
            let (row, col) = (element / out_features, element % out_features);
            let mut sum = 0.0f32;
            for inner in 0..in_features {
                sum += bf16_to_f32(input_bits[row * in_features + inner]) * bf16_to_f32(arena[weight_offset + col * in_features + inner]);
            }
            // SAFETY: one thread per element.
            unsafe { store_output(&mut output, element, sum + bias.get(col).copied().unwrap_or(0.0), accumulate != 0) };
        }

        const SIMT_TILE: usize = 64;
        const SIMT_TILE_K: usize = 16;
        const SIMT_THREAD_TILE: usize = 4;

        /// Rungs 2 and 3. 64x64 block tile, K steps of 16 through shared memory (converted to f32 on load),
        /// each of the 256 threads accumulates a 4x4 register tile.
        #[kernel]
        pub fn gemm_tiled(input_bits: &[u16], arena: &[u16], weight_offset: usize, token_rows: u32, out_features: u32, in_features: u32,
                          bias: &[f32], accumulate: u32, mut output: DisjointSlice<f32>) {
            static mut INPUT_TILE: SharedArray<f32, { SIMT_TILE * SIMT_TILE_K }> = SharedArray::UNINIT;
            static mut WEIGHT_TILE: SharedArray<f32, { SIMT_TILE * SIMT_TILE_K }> = SharedArray::UNINIT;
            let (token_rows, out_features, in_features) = (token_rows as usize, out_features as usize, in_features as usize);
            let block_row = thread::blockIdx_y() as usize * SIMT_TILE;
            let block_col = thread::blockIdx_x() as usize * SIMT_TILE;
            let thread_in_block = thread::threadIdx_x() as usize;
            let thread_row = (thread_in_block / (SIMT_TILE / SIMT_THREAD_TILE)) * SIMT_THREAD_TILE;
            let thread_col = (thread_in_block % (SIMT_TILE / SIMT_THREAD_TILE)) * SIMT_THREAD_TILE;
            let mut tile_sums = [[0.0f32; SIMT_THREAD_TILE]; SIMT_THREAD_TILE];

            let mut tile_start = 0;
            while tile_start < in_features {
                for load in 0..(SIMT_TILE * SIMT_TILE_K / 256) {
                    let element = thread_in_block + load * 256;
                    let (tile_row, tile_inner) = (element / SIMT_TILE_K, element % SIMT_TILE_K);
                    let input_row = block_row + tile_row;
                    // SAFETY: element < tile size; each slot written by one thread, read after the barrier.
                    unsafe {
                        INPUT_TILE[element] = if input_row < token_rows { bf16_to_f32(input_bits[input_row * in_features + tile_start + tile_inner]) } else { 0.0 };
                        WEIGHT_TILE[element] = bf16_to_f32(arena[weight_offset + (block_col + tile_row) * in_features + tile_start + tile_inner]);
                    }
                }
                thread::sync_threads();
                for inner in 0..SIMT_TILE_K {
                    let mut input_values = [0.0f32; SIMT_THREAD_TILE];
                    let mut weight_values = [0.0f32; SIMT_THREAD_TILE];
                    for tile_index in 0..SIMT_THREAD_TILE {
                        unsafe {
                            input_values[tile_index] = INPUT_TILE[(thread_row + tile_index) * SIMT_TILE_K + inner];
                            weight_values[tile_index] = WEIGHT_TILE[(thread_col + tile_index) * SIMT_TILE_K + inner];
                        }
                    }
                    for row_index in 0..SIMT_THREAD_TILE {
                        for col_index in 0..SIMT_THREAD_TILE {
                            tile_sums[row_index][col_index] += input_values[row_index] * weight_values[col_index];
                        }
                    }
                }
                thread::sync_threads();
                tile_start += SIMT_TILE_K;
            }
            for row_index in 0..SIMT_THREAD_TILE {
                let row = block_row + thread_row + row_index;
                if row >= token_rows {
                    continue;
                }
                for col_index in 0..SIMT_THREAD_TILE {
                    let col = block_col + thread_col + col_index;
                    // SAFETY: each (row, col) belongs to one thread's register tile.
                    unsafe { store_output(&mut output, row * out_features + col, tile_sums[row_index][col_index] + bias.get(col).copied().unwrap_or(0.0), accumulate != 0) };
                }
            }
        }

        const TILE_M: usize = 128;
        const TILE_N: usize = 128;
        const TILE_K: usize = 32;
        const WARP_TILE_M: usize = 64;
        const WARP_TILE_N: usize = 64;
        const MMA_TILES_M: usize = WARP_TILE_M / 16;   // 4 m16 tiles per warp
        const MMA_TILES_N: usize = WARP_TILE_N / 8;    // 8 n8 tiles per warp
        const CHUNKS_PER_ROW: usize = TILE_K / 8;      // 16-byte chunks (8 BF16) per tile row
        const WORDS_PER_ROW: usize = TILE_K / 2;       // u32 words per tile row
        const STAGE_WORDS: usize = TILE_M * WORDS_PER_ROW;
        const GEMM_THREADS: usize = 128;

        /// u32 offset of 16-byte chunk `chunk` of tile row `row`. Rows are 64 B, so 8 consecutive
        /// rows (one ldmatrix 8x8) land on 2 of the 8 bank groups: 4-way conflict. XOR the chunk with
        /// (row / 2) % 4 and the 8 rows hit 8 different bank groups. Writes and reads use the same map.
        #[inline(always)]
        fn swizzled_word(row: usize, chunk: usize) -> usize {
            row * WORDS_PER_ROW + (chunk ^ ((row >> 1) & 3)) * 4
        }

        /// cp.async one K tile of X (rows block_row..+128) and W (rows block_col..+128) into one stage.
        /// X rows past `token_rows` copy 0 source bytes: zero-filled, address kept in bounds.
        ///
        /// # Safety
        /// Stage pointers point to STAGE_WORDS shared words, 16 B aligned. Weight rows block_col..+128 exist.
        #[inline(always)]
        unsafe fn load_stage(input_bits: &[u16], weights: &[u16], input_stage: *mut u32, weight_stage: *mut u32,
                             block_row: usize, block_col: usize, token_rows: usize, in_features: usize, tile_start: usize) {
            let thread_in_block = thread::threadIdx_x() as usize;
            for load in 0..(TILE_M * CHUNKS_PER_ROW / GEMM_THREADS) {
                let chunk_index = thread_in_block + load * GEMM_THREADS;
                let (row, chunk) = (chunk_index / CHUNKS_PER_ROW, chunk_index % CHUNKS_PER_ROW);
                let shared_word = swizzled_word(row, chunk);
                let input_row = block_row + row;
                let row_valid = input_row < token_rows;
                let source_row = if row_valid { input_row } else { 0 };
                unsafe {
                    let input_source = input_bits.as_ptr().add(source_row * in_features + tile_start + chunk * 8);
                    cp_async_cg_zfill_16(input_stage.add(shared_word), input_source.cast(), if row_valid { 16 } else { 0 });
                    let weight_source = weights.as_ptr().add((block_col + row) * in_features + tile_start + chunk * 8);
                    cp_async_cg_16(weight_stage.add(shared_word), weight_source.cast());
                }
            }
        }

        /// Rungs 4 to 6. Tensor cores (mma.m16n8k16 BF16, f32 accumulate), ldmatrix from swizzled shared
        /// tiles, cp.async double buffer. Block tile 128x128x32, 4 warps in 2x2, warp tile 64x64.
        /// Grid = (N / 128, ceil(M / 128)). N must be a multiple of 128 and K of 32 (true for every Qwen shape).
        #[kernel]
        pub fn gemm_mma(input_bits: &[u16], arena: &[u16], weight_offset: usize, token_rows: u32, out_features: u32, in_features: u32,
                        bias: &[f32], accumulate: u32, mut output: DisjointSlice<f32>) {
            static mut INPUT_TILES: SharedArray<u32, { 2 * STAGE_WORDS }, 128> = SharedArray::UNINIT;
            static mut WEIGHT_TILES: SharedArray<u32, { 2 * STAGE_WORDS }, 128> = SharedArray::UNINIT;
            let (token_rows, out_features, in_features) = (token_rows as usize, out_features as usize, in_features as usize);
            let block_col = thread::blockIdx_x() as usize * TILE_N;
            let block_row = thread::blockIdx_y() as usize * TILE_M;
            let weights = &arena[weight_offset..weight_offset + out_features * in_features];
            let input_tiles = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INPUT_TILES) };
            let weight_tiles = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WEIGHT_TILES) };
            let lane = warp::lane_id() as usize;
            let warp_index = thread::threadIdx_x() as usize / WARP_SIZE;
            let warp_row = (warp_index / 2) * WARP_TILE_M;
            let warp_col = (warp_index % 2) * WARP_TILE_N;
            let mut tile_sums = [[[0.0f32; 4]; MMA_TILES_N]; MMA_TILES_M];
            let k_tiles = in_features / TILE_K;

            // SAFETY (all cp.async / ldmatrix / mma below): every thread runs every call (no divergence
            // around them), shared addresses are 16 B aligned chunks inside the stage, and each stage is
            // read only after cp_async_wait_group + sync_threads.
            unsafe {
                load_stage(input_bits, weights, input_tiles, weight_tiles, block_row, block_col, token_rows, in_features, 0);
                cp_async_commit_group();
            }
            for k_tile in 0..k_tiles {
                let stage = k_tile % 2;
                if k_tile + 1 < k_tiles {
                    let next_stage = (k_tile + 1) % 2;
                    unsafe {
                        load_stage(input_bits, weights, input_tiles.add(next_stage * STAGE_WORDS), weight_tiles.add(next_stage * STAGE_WORDS),
                                   block_row, block_col, token_rows, in_features, (k_tile + 1) * TILE_K);
                    }
                }
                unsafe {
                    cp_async_commit_group();   // possibly empty group on the last tile: keeps the count uniform
                    cp_async_wait_group(1);    // everything but the newest group has landed: tile k_tile is ready
                }
                thread::sync_threads();

                let input_stage = unsafe { input_tiles.add(stage * STAGE_WORDS) };
                let weight_stage = unsafe { weight_tiles.add(stage * STAGE_WORDS) };
                for k_step in 0..(TILE_K / 16) {
                    let mut input_fragments = [[0u32; 4]; MMA_TILES_M];
                    for tile_m in 0..MMA_TILES_M {
                        let row = warp_row + tile_m * 16 + lane % 16;
                        let chunk = k_step * 2 + lane / 16;
                        input_fragments[tile_m] = unsafe { ldmatrix_x4(input_stage.add(swizzled_word(row, chunk)) as *const u32) };
                    }
                    let mut weight_fragments = [[0u32; 2]; MMA_TILES_N];
                    for tile_pair in 0..(MMA_TILES_N / 2) {
                        let row = warp_col + tile_pair * 16 + lane % 8 + (lane / 16) * 8;
                        let chunk = k_step * 2 + (lane / 8) % 2;
                        let registers = unsafe { ldmatrix_x4(weight_stage.add(swizzled_word(row, chunk)) as *const u32) };
                        weight_fragments[2 * tile_pair] = [registers[0], registers[1]];
                        weight_fragments[2 * tile_pair + 1] = [registers[2], registers[3]];
                    }
                    for tile_m in 0..MMA_TILES_M {
                        for tile_n in 0..MMA_TILES_N {
                            tile_sums[tile_m][tile_n] = unsafe { mma_m16n8k16_f32_bf16(tile_sums[tile_m][tile_n], input_fragments[tile_m], weight_fragments[tile_n]) };
                        }
                    }
                }
                thread::sync_threads(); // next iteration's cp.async overwrites this stage
            }

            let (group, thread_in_group) = (lane / 4, lane % 4);
            for tile_m in 0..MMA_TILES_M {
                for tile_n in 0..MMA_TILES_N {
                    let col = block_col + warp_col + tile_n * 8 + thread_in_group * 2;
                    for half in 0..2 {
                        let row = block_row + warp_row + tile_m * 16 + group + half * 8;
                        if row >= token_rows {
                            continue;
                        }
                        for col_offset in 0..2 {
                            let value = tile_sums[tile_m][tile_n][half * 2 + col_offset] + bias.get(col + col_offset).copied().unwrap_or(0.0);
                            // SAFETY: the C layout gives each (row, col) to exactly one (lane, slot).
                            unsafe { store_output(&mut output, row * out_features + col + col_offset, value, accumulate != 0) };
                        }
                    }
                }
            }
        }
    }
```

- Rung 5 (`cp.async`) and rung 6 (swizzle) are folded into `gemm_mma`. To see each one's effect: replace `cp_async_cg_16` with a plain load + store, or make `swizzled_word` return `row * WORDS_PER_ROW + chunk * 4`, and re-run the bench.
- `cp_async_wait_group(1)` with one group committed per iteration = "wait for all but the newest". Committing an empty group on the last iteration keeps that rule true.
- The epilogue writes 2 adjacent f32 per lane per row: 8 B stores. A shared-memory staged epilogue (write tile to shared, then 16 B coalesced stores) is the next rung if the profile shows store stalls.
- Bias and accumulate cover the GEMM epilogues prefill needs. RoPE, KV write and `silu_mul` stay separate cheap kernels over M rows (below); fusing them in is a later rung.
- Add `pub gemm: ops::gemm::LoadedModule` to `Kernels`.

Code (`src/gpu/kernels/mod.rs`, add to `attention`, draft: FlashAttention-2 prefill)

```rust
        use cuda_device::async_copy::{cp_async_cg_zfill_16, cp_async_commit_group, cp_async_wait_group};
        use cuda_device::convert::{f32_to_bf16_rne, pack_bf16_pair};
        use cuda_device::wmma::{ldmatrix_x4, ldmatrix_x4_trans, mma_m16n8k16_f32_bf16};

        const PREFILL_QUERY_ROWS: usize = 64;                   // per block, 16 per warp
        const PREFILL_KEY_TILE: usize = 64;
        const KV_TILE_WORDS: usize = PREFILL_KEY_TILE * HEAD_DIM / 2;
        const KV_WORDS_PER_ROW: usize = HEAD_DIM / 2;          // 128 B rows

        /// u32 offset of 16-byte chunk `chunk` (0..8) of row `row` in a [64, 64] BF16 tile.
        /// 128 B rows put all 8 rows of an ldmatrix on the same banks; XOR with row % 8 spreads them.
        #[inline(always)]
        fn kv_tile_word(row: usize, chunk: usize) -> usize {
            row * KV_WORDS_PER_ROW + (chunk ^ (row % 8)) * 4
        }

        #[inline(always)]
        fn pack_bf16_rne(low: f32, high: f32) -> u32 {
            pack_bf16_pair(f32_to_bf16_rne(low), f32_to_bf16_rne(high))
        }

        /// Causal FlashAttention-2 forward over a prompt chunk. Grid = (ceil(rows / 64), num_q_heads), 128 threads.
        /// Warp w owns query rows w*16 .. w*16+16 of its block. Query row i sits at position start_pos + i and
        /// attends cache rows 0..=start_pos + i: earlier turns plus this chunk. Scores never leave registers.
        #[kernel]
        pub fn attention_prefill(q_bits: &[u16], k_cache: &[u16], v_cache: &[u16], start_pos: u32, token_rows: u32,
                                 num_kv_heads: u32, max_ctx: u32, cache_base: usize, mut attn_bits: DisjointSlice<u16>) {
            static mut K_TILE: SharedArray<u32, KV_TILE_WORDS, 128> = SharedArray::UNINIT;
            static mut V_TILE: SharedArray<u32, KV_TILE_WORDS, 128> = SharedArray::UNINIT;
            let k_tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut K_TILE) };
            let v_tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut V_TILE) };
            let (start_pos, token_rows, max_ctx) = (start_pos as usize, token_rows as usize, max_ctx as usize);
            let query_tile = thread::blockIdx_x() as usize;
            let q_head = thread::blockIdx_y() as usize;
            let hidden_size = thread::gridDim_y() as usize * HEAD_DIM;
            let kv_head = q_head / GROUP_SIZE;
            let kv_width = num_kv_heads as usize * HEAD_DIM;
            let thread_in_block = thread::threadIdx_x() as usize;
            let lane = warp::lane_id() as usize;
            let warp_index = thread_in_block / WARP_SIZE;
            let (group, thread_in_group) = (lane / 4, lane % 4);
            let scale = 1.0 / (HEAD_DIM as f32).sqrt();

            // this lane's two query rows (C layout: group and group + 8)
            let row_low = query_tile * PREFILL_QUERY_ROWS + warp_index * 16 + group;
            let rows = [row_low, row_low + 8];
            let query_pos = [start_pos + rows[0], start_pos + rows[1]];

            // Q fragments for 16 rows x 64 dims (4 k16 steps), read once from global
            let q_pair = |row: usize, dim: usize| -> u32 {
                if row < token_rows {
                    let index = row * hidden_size + q_head * HEAD_DIM + dim;
                    q_bits[index] as u32 | ((q_bits[index + 1] as u32) << 16)
                } else {
                    0
                }
            };
            let mut q_fragments = [[0u32; 4]; HEAD_DIM / 16];
            for k_step in 0..(HEAD_DIM / 16) {
                let dim = k_step * 16 + thread_in_group * 2;
                q_fragments[k_step] = [q_pair(rows[0], dim), q_pair(rows[1], dim), q_pair(rows[0], dim + 8), q_pair(rows[1], dim + 8)];
            }

            let mut row_max = [f32::MIN; 2];
            let mut row_sum = [0.0f32; 2];   // this lane's share; quad-reduced at the end
            let mut output = [[0.0f32; 4]; HEAD_DIM / 8];

            let block_last_row = ((query_tile + 1) * PREFILL_QUERY_ROWS).min(token_rows) - 1;
            let key_tiles = (start_pos + block_last_row) / PREFILL_KEY_TILE + 1; // causal: tiles past the last query are skipped
            for key_tile in 0..key_tiles {
                let key_start = key_tile * PREFILL_KEY_TILE;
                // K and V tiles: 64 rows x 8 chunks = 512 chunks each, 4 per thread
                for load in 0..(PREFILL_KEY_TILE * 8 / 128) {
                    let chunk_index = thread_in_block + load * 128;
                    let (row, chunk) = (chunk_index / 8, chunk_index % 8);
                    let key_pos = key_start + row;
                    let valid = key_pos < max_ctx;
                    let source_index = cache_base + (if valid { key_pos } else { 0 }) * kv_width + kv_head * HEAD_DIM + chunk * 8;
                    let source_bytes = if valid { 16 } else { 0 };
                    // SAFETY: 16 B aligned chunk inside this tile; source in bounds (row 0 when invalid, 0 bytes copied).
                    unsafe {
                        cp_async_cg_zfill_16(k_tile.add(kv_tile_word(row, chunk)), k_cache.as_ptr().add(source_index).cast(), source_bytes);
                        cp_async_cg_zfill_16(v_tile.add(kv_tile_word(row, chunk)), v_cache.as_ptr().add(source_index).cast(), source_bytes);
                    }
                }
                unsafe {
                    cp_async_commit_group();
                    cp_async_wait_group(0);
                }
                thread::sync_threads();

                // S = Q Kᵀ: 16 rows x 64 keys = 8 n8 tiles. K tile is [key][dim] = B in "col" layout.
                let mut scores = [[0.0f32; 4]; PREFILL_KEY_TILE / 8];
                for k_step in 0..(HEAD_DIM / 16) {
                    for key_pair in 0..(PREFILL_KEY_TILE / 16) {
                        let row = key_pair * 16 + lane % 8 + (lane / 16) * 8;
                        let chunk = k_step * 2 + (lane / 8) % 2;
                        // SAFETY: all lanes converged; tile visible after the barrier above.
                        unsafe {
                            let registers = ldmatrix_x4(k_tile.add(kv_tile_word(row, chunk)) as *const u32);
                            scores[2 * key_pair] = mma_m16n8k16_f32_bf16(scores[2 * key_pair], q_fragments[k_step], [registers[0], registers[1]]);
                            scores[2 * key_pair + 1] = mma_m16n8k16_f32_bf16(scores[2 * key_pair + 1], q_fragments[k_step], [registers[2], registers[3]]);
                        }
                    }
                }

                // scale, causal mask, per-row tile max
                let mut tile_max = [f32::MIN; 2];
                for key_group in 0..(PREFILL_KEY_TILE / 8) {
                    for slot in 0..4 {
                        let half = slot / 2;
                        let key_pos = key_start + key_group * 8 + thread_in_group * 2 + slot % 2;
                        let value = if key_pos <= query_pos[half] { scores[key_group][slot] * scale } else { f32::NEG_INFINITY };
                        scores[key_group][slot] = value;
                        tile_max[half] = tile_max[half].max(value);
                    }
                }
                // the 4 lanes of a quad hold the same two rows: reduce across them
                for half in 0..2 {
                    tile_max[half] = tile_max[half].max(warp::shuffle_xor_f32(tile_max[half], 1));
                    tile_max[half] = tile_max[half].max(warp::shuffle_xor_f32(tile_max[half], 2));
                }
                let mut correction = [0.0f32; 2];
                for half in 0..2 {
                    let new_max = row_max[half].max(tile_max[half]);
                    correction[half] = (row_max[half] - new_max).exp();
                    row_max[half] = new_max;
                }
                let mut tile_sum = [0.0f32; 2];
                for key_group in 0..(PREFILL_KEY_TILE / 8) {
                    for slot in 0..4 {
                        let half = slot / 2;
                        let weight = (scores[key_group][slot] - row_max[half]).exp();
                        scores[key_group][slot] = weight;
                        tile_sum[half] += weight;
                    }
                }
                for half in 0..2 {
                    row_sum[half] = row_sum[half] * correction[half] + tile_sum[half];
                }
                for dim_group in 0..(HEAD_DIM / 8) {
                    for slot in 0..4 {
                        output[dim_group][slot] *= correction[slot / 2];
                    }
                }

                // O += P V. The C fragments of key groups 2s and 2s+1 are exactly the A fragment of k-step s.
                // V tile is [key][dim]: B needs k = key contiguous, so ldmatrix .trans.
                for k_step in 0..(PREFILL_KEY_TILE / 16) {
                    let weight_fragment = [
                        pack_bf16_rne(scores[2 * k_step][0], scores[2 * k_step][1]),
                        pack_bf16_rne(scores[2 * k_step][2], scores[2 * k_step][3]),
                        pack_bf16_rne(scores[2 * k_step + 1][0], scores[2 * k_step + 1][1]),
                        pack_bf16_rne(scores[2 * k_step + 1][2], scores[2 * k_step + 1][3]),
                    ];
                    for dim_pair in 0..(HEAD_DIM / 16) {
                        let row = k_step * 16 + lane % 8 + ((lane / 8) % 2) * 8;
                        let chunk = dim_pair * 2 + lane / 16;
                        unsafe {
                            let registers = ldmatrix_x4_trans(v_tile.add(kv_tile_word(row, chunk)) as *const u32);
                            output[2 * dim_pair] = mma_m16n8k16_f32_bf16(output[2 * dim_pair], weight_fragment, [registers[0], registers[1]]);
                            output[2 * dim_pair + 1] = mma_m16n8k16_f32_bf16(output[2 * dim_pair + 1], weight_fragment, [registers[2], registers[3]]);
                        }
                    }
                }
                thread::sync_threads(); // next tile overwrites K and V
            }

            for half in 0..2 {
                row_sum[half] += warp::shuffle_xor_f32(row_sum[half], 1);
                row_sum[half] += warp::shuffle_xor_f32(row_sum[half], 2);
            }
            for dim_group in 0..(HEAD_DIM / 8) {
                for slot in 0..4 {
                    let half = slot / 2;
                    if rows[half] < token_rows {
                        let dim = dim_group * 8 + thread_in_group * 2 + slot % 2;
                        // SAFETY: (row, q_head, dim) has one owner lane.
                        unsafe { *attn_bits.get_unchecked_mut(rows[half] * hidden_size + q_head * HEAD_DIM + dim) = f32_to_bf16_rne(output[dim_group][slot] / row_sum[half]) };
                    }
                }
            }
        }
```

- The trick that makes FlashAttention-2 cheap: the score accumulator of `Q Kᵀ` already sits in the A-operand layout of `P V`, so P goes from mma to mma in registers, rounded to BF16, no shared memory.
- Rows past `token_rows` still run (warps stay converged for mma) and are never stored.
- Every block reloads K/V for its own q head. GQA sharing (one K/V tile for the 7 q heads of a KV head: block = 16 rows x 7 heads) cuts K/V traffic 7x; it is the next rung once this one matches.
- Single-buffered K/V tiles. Double-buffer them like `gemm_mma` once correct.

Code (`src/gpu/kernels/mod.rs`, `prefill` module, draft: row-wise helpers around the GEMMs)

```rust
    pub mod prefill {
        use cuda_device::convert::{bf16_to_f32, f32_to_bf16_rne};
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread};
        use crate::gpu::kernels::device::{MAX_WARPS, block_sum, rope_pair};
        use super::attention::HEAD_DIM;

        /// residual[row] = embedding row token_ids[row * token_stride]. One thread per element.
        /// token_stride = 1 for a prompt, 2 for the batch's [token, position] pairs (10.12).
        #[kernel]
        pub fn embed_rows(arena: &[u16], embed_offset: usize, token_ids: &[u32], token_stride: u32, token_rows: u32, hidden_size: u32,
                          mut residual: DisjointSlice<f32>) {
            let element = thread::index_1d().get();
            let hidden_size = hidden_size as usize;
            if element >= token_rows as usize * hidden_size {
                return;
            }
            let (row, col) = (element / hidden_size, element % hidden_size);
            let token_id = token_ids[row * token_stride as usize] as usize;
            // SAFETY: one thread per element.
            unsafe { *residual.get_unchecked_mut(element) = bf16_to_f32(arena[embed_offset + token_id * hidden_size + col]) };
        }

        /// RMSNorm per row, output rounded to BF16 for the tensor-core GEMM. One block per row.
        #[kernel]
        pub fn rmsnorm_rows_bf16(input: &[f32], weight: &[f32], eps: f32, mut output_bits: DisjointSlice<u16>) {
            static mut PARTIALS: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            let hidden_size = weight.len();
            let row_start = thread::blockIdx_x() as usize * hidden_size;
            let thread_in_block = thread::threadIdx_x() as usize;
            let block_threads = thread::blockDim_x() as usize;
            let mut sum_of_squares = 0.0f32;
            let mut col = thread_in_block;
            while col < hidden_size {
                let value = input[row_start + col];
                sum_of_squares += value * value;
                col += block_threads;
            }
            let total = unsafe { block_sum(sum_of_squares, SharedArray::as_raw_mut_ptr(&raw mut PARTIALS)) };
            let rms = (eps + total / hidden_size as f32).sqrt();
            col = thread_in_block;
            while col < hidden_size {
                // SAFETY: column `col` of this row has one writer.
                unsafe { *output_bits.get_unchecked_mut(row_start + col) = f32_to_bf16_rne(input[row_start + col] * weight[col] / rms) };
                col += block_threads;
            }
        }

        /// After the qkv GEMM (bias added in its epilogue). One thread per (row, pair) over all qkv_rows / 2 pairs:
        /// RoPE on q and k pairs; q to the BF16 q buffer; k and v rounded into cache row start_pos + row.
        /// `cache_base` = element offset of this sequence's cache (0 single-stream, row * max_ctx * kv_width in a batch).
        #[kernel]
        pub fn rope_kv_rows(qkv: &[f32], rope_table: &[f32], start_pos: u32, position_offset: u32, token_rows: u32,
                            num_q_heads: u32, num_kv_heads: u32, cache_base: usize,
                            mut q_bits: DisjointSlice<u16>, mut k_cache: DisjointSlice<u16>, mut v_cache: DisjointSlice<u16>) {
            let half = HEAD_DIM / 2;
            let (num_q_heads, num_kv_heads) = (num_q_heads as usize, num_kv_heads as usize);
            let rotated_heads = num_q_heads + num_kv_heads;
            let qkv_rows = (num_q_heads + 2 * num_kv_heads) * HEAD_DIM;
            let pairs_per_row = qkv_rows / 2;
            let index = thread::index_1d().get();
            if index >= token_rows as usize * pairs_per_row {
                return;
            }
            let (row, pair_index) = (index / pairs_per_row, index % pairs_per_row);
            let (head, pair_in_head) = (pair_index / half, pair_index % half);
            let first = row * qkv_rows + head * HEAD_DIM + pair_in_head;
            let pos = start_pos as usize + row;
            let (first_value, second_value) = if head < rotated_heads {
                let table_index = ((pos + position_offset as usize) * half + pair_in_head) * 2;
                rope_pair(qkv[first], qkv[first + half], rope_table[table_index], rope_table[table_index + 1])
            } else {
                (qkv[first], qkv[first + half])
            };
            // SAFETY: (row, head, pair) is unique per thread; every target index is derived from it.
            unsafe {
                if head < num_q_heads {
                    let q_index = row * num_q_heads * HEAD_DIM + head * HEAD_DIM + pair_in_head;
                    *q_bits.get_unchecked_mut(q_index) = f32_to_bf16_rne(first_value);
                    *q_bits.get_unchecked_mut(q_index + half) = f32_to_bf16_rne(second_value);
                } else {
                    let is_k = head < rotated_heads;
                    let kv_head = if is_k { head - num_q_heads } else { head - rotated_heads };
                    let cache_index = cache_base + pos * num_kv_heads * HEAD_DIM + kv_head * HEAD_DIM + pair_in_head;
                    let cache = if is_k { &mut k_cache } else { &mut v_cache };
                    *cache.get_unchecked_mut(cache_index) = f32_to_bf16_rne(first_value);
                    *cache.get_unchecked_mut(cache_index + half) = f32_to_bf16_rne(second_value);
                }
            }
        }

        /// activated[e] = silu(gate_up[2e]) * gate_up[2e + 1], BF16 out. Interleaved rows (10.10) make
        /// this a flat loop over [rows, intermediate].
        #[kernel]
        pub fn silu_mul_rows_bf16(gate_up: &[f32], element_count: u32, mut activated_bits: DisjointSlice<u16>) {
            let element = thread::index_1d().get();
            if element >= element_count as usize {
                return;
            }
            let gate = gate_up[2 * element];
            // SAFETY: one thread per element.
            unsafe { *activated_bits.get_unchecked_mut(element) = f32_to_bf16_rne(gate / (1.0 + (-gate).exp()) * gate_up[2 * element + 1]) };
        }

        /// destination[destination_row] = source[source_row], rows of `row_width`. One thread per column.
        #[kernel]
        pub fn copy_row(source: &[f32], source_row: u32, destination_row: u32, row_width: u32, mut destination: DisjointSlice<f32>) {
            let col = thread::index_1d().get();
            let row_width = row_width as usize;
            if col < row_width {
                // SAFETY: one thread per column of one row.
                unsafe { *destination.get_unchecked_mut(destination_row as usize * row_width + col) = source[source_row as usize * row_width + col] };
            }
        }
    }
```

- Add `pub prefill: ops::prefill::LoadedModule` to `Kernels`. `attention_prefill` sits in `attention` next to the decode kernels.

Code (`src/gpu/model.rs` additions, draft)

```rust
pub const GEMM_TILE: usize = 128;

/// Prefill-only buffers, sized for the longest prompt chunk. Separate from GpuState: decode never touches them.
pub struct PrefillScratch {
    pub max_prompt: usize,
    pub token_ids: DeviceBuffer<u32>,        // [max_prompt]
    pub residual: DeviceBuffer<f32>,         // [max_prompt, hidden]
    pub normed_bits: DeviceBuffer<u16>,      // [max_prompt, hidden]
    pub qkv: DeviceBuffer<f32>,              // [max_prompt, qkv_rows]
    pub q_bits: DeviceBuffer<u16>,           // [max_prompt, hidden]
    pub attn_bits: DeviceBuffer<u16>,        // [max_prompt, hidden]
    pub gate_up: DeviceBuffer<f32>,          // [max_prompt, 2 * intermediate]
    pub activated_bits: DeviceBuffer<u16>,   // [max_prompt, intermediate]
}

impl PrefillScratch {
    pub fn new(model: &GpuModel, max_prompt: usize, stream: &CudaStream) -> Result<Self> {
        let cfg = &model.cfg;
        let hidden_size = cfg.hidden_size;
        let qkv_rows = model.layers[0].qkv.rows;
        let intermediate_size = cfg.intermediate_size;
        Ok(PrefillScratch {
            max_prompt,
            token_ids: DeviceBuffer::zeroed(stream, max_prompt)?,
            residual: DeviceBuffer::zeroed(stream, max_prompt * hidden_size)?,
            normed_bits: DeviceBuffer::zeroed(stream, max_prompt * hidden_size)?,
            qkv: DeviceBuffer::zeroed(stream, max_prompt * qkv_rows)?,
            q_bits: DeviceBuffer::zeroed(stream, max_prompt * hidden_size)?,
            attn_bits: DeviceBuffer::zeroed(stream, max_prompt * hidden_size)?,
            gate_up: DeviceBuffer::zeroed(stream, max_prompt * 2 * intermediate_size)?,
            activated_bits: DeviceBuffer::zeroed(stream, max_prompt * intermediate_size)?,
        })
    }
}

/// Y[M, N] (+)= X[M, K] · W[N, K]ᵀ + bias on tensor cores. Grid geometry lives here only.
pub fn launch_gemm(kernels: &Kernels, stream: &CudaStream, model: &GpuModel, matrix: &GpuMatrix, token_rows: usize,
                   input_bits: &DeviceBuffer<u16>, bias: &DeviceBuffer<f32>, accumulate: bool, output: &mut DeviceBuffer<f32>) -> Result<()> {
    debug_assert!(matrix.rows % GEMM_TILE == 0 && matrix.cols % 32 == 0);
    let launch_config = LaunchConfig {
        grid_dim: ((matrix.rows / GEMM_TILE) as u32, token_rows.div_ceil(GEMM_TILE) as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: grid covers N / 128 x ceil(M / 128) tiles; the kernel guards rows >= M; input holds M x K BF16;
    // output holds M x N f32; the matrix lies inside the arena.
    unsafe {
        kernels.gemm.gemm_mma(stream, launch_config, input_bits, &model.arena, matrix.offset, token_rows as u32, matrix.rows as u32,
                              matrix.cols as u32, bias, accumulate as u32, output)?;
    }
    Ok(())
}

impl GpuModel {
    /// Runs a prompt chunk through every layer, layer-major: all rows through layer l, then l + 1.
    /// Writes K and V for positions start_pos..start_pos + rows at `cache_base`. Leaves the final
    /// residual rows in `scratch.residual`. Shared by single-stream `prefill` and the batch (10.12).
    pub fn prefill_layers(&self, kernels: &Kernels, stream: &CudaStream, scratch: &mut PrefillScratch, token_ids: &[u32],
                          start_pos: usize, position_offset: usize, rope_table: &DeviceBuffer<f32>,
                          k_cache: &mut [DeviceBuffer<u16>], v_cache: &mut [DeviceBuffer<u16>], cache_base: usize, max_ctx: usize) -> Result<()> {
        let token_rows = token_ids.len();
        if token_rows == 0 || token_rows > scratch.max_prompt {
            return Err(Error::OutOfBounds(format!("prompt chunk of {token_rows} rows, scratch holds {}", scratch.max_prompt)));
        }
        let cfg = &self.cfg;
        let hidden_size = cfg.hidden_size;
        let (num_q_heads, num_kv_heads) = (cfg.num_attention_heads, cfg.num_key_value_heads);
        let mut padded_ids = token_ids.to_vec();
        padded_ids.resize(scratch.max_prompt, 0);
        scratch.token_ids.copy_from_host(stream, &padded_ids)?;
        let rows_config = launch_blocks(token_rows, 256, 0);

        // SAFETY (every launch): grids from token_rows and Config; scratch sized for max_prompt >= token_rows;
        // caches hold max_ctx rows per sequence and start_pos + token_rows <= max_ctx (checked by the caller).
        unsafe {
            kernels.prefill.embed_rows(stream, launch_per_element(token_rows * hidden_size, 256), &self.arena, self.token_embeddings.offset,
                &scratch.token_ids, 1, token_rows as u32, hidden_size as u32, &mut scratch.residual)?;
        }
        for (layer_index, layer) in self.layers.iter().enumerate() {
            unsafe { kernels.prefill.rmsnorm_rows_bf16(stream, rows_config, &scratch.residual, &layer.attn_norm, cfg.rms_norm_eps, &mut scratch.normed_bits)? };
            launch_gemm(kernels, stream, self, &layer.qkv, token_rows, &scratch.normed_bits, &layer.qkv_bias, false, &mut scratch.qkv)?;
            unsafe {
                kernels.prefill.rope_kv_rows(stream, launch_per_element(token_rows * layer.qkv.rows / 2, 256), &scratch.qkv, rope_table,
                    start_pos as u32, position_offset as u32, token_rows as u32, num_q_heads as u32, num_kv_heads as u32, cache_base,
                    &mut scratch.q_bits, &mut k_cache[layer_index], &mut v_cache[layer_index])?;
                let attention_config = LaunchConfig { grid_dim: (token_rows.div_ceil(64) as u32, num_q_heads as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                kernels.attention.attention_prefill(stream, attention_config, &scratch.q_bits, &k_cache[layer_index], &v_cache[layer_index],
                    start_pos as u32, token_rows as u32, num_kv_heads as u32, max_ctx as u32, cache_base, &mut scratch.attn_bits)?;
            }
            launch_gemm(kernels, stream, self, &layer.o, token_rows, &scratch.attn_bits, &self.no_bias, true, &mut scratch.residual)?;
            unsafe { kernels.prefill.rmsnorm_rows_bf16(stream, rows_config, &scratch.residual, &layer.mlp_norm, cfg.rms_norm_eps, &mut scratch.normed_bits)? };
            launch_gemm(kernels, stream, self, &layer.gate_up, token_rows, &scratch.normed_bits, &self.no_bias, false, &mut scratch.gate_up)?;
            let activated_elements = token_rows * cfg.intermediate_size;
            unsafe { kernels.prefill.silu_mul_rows_bf16(stream, launch_per_element(activated_elements, 256), &scratch.gate_up, activated_elements as u32, &mut scratch.activated_bits)? };
            launch_gemm(kernels, stream, self, &layer.down, token_rows, &scratch.activated_bits, &self.no_bias, true, &mut scratch.residual)?;
        }
        Ok(())
    }

    /// Single-stream prompt: all layers batched, then logits for the last row only.
    /// Leaves `token_and_position` ready for the decode graph (10.9).
    pub fn prefill(&self, kernels: &Kernels, stream: &CudaStream, state: &mut GpuState, scratch: &mut PrefillScratch, token_ids: &[u32]) -> Result<()> {
        let token_rows = token_ids.len();
        let start_pos = state.position;
        if start_pos + token_rows + state.position_offset > state.max_ctx {
            return Err(Error::OutOfBounds(format!("prompt ends at {} > max context {}", start_pos + token_rows, state.max_ctx)));
        }
        self.prefill_layers(kernels, stream, scratch, token_ids, start_pos, state.position_offset, &state.rope_table,
                            &mut state.k_cache, &mut state.v_cache, 0, state.max_ctx)?;
        let hidden_size = self.cfg.hidden_size;
        // SAFETY: one thread per column; row token_rows - 1 exists in scratch, row 0 in state.residual.
        unsafe {
            kernels.prefill.copy_row(stream, launch_per_element(hidden_size, 256), &scratch.residual, (token_rows - 1) as u32, 0,
                                     hidden_size as u32, &mut state.residual)?;
            kernels.fused.norm_logits(stream, launch_blocks(LOGITS_BLOCKS, GEMV_BLOCK_THREADS, (hidden_size * 4) as u32), &self.arena,
                self.token_embeddings.offset, &state.residual, &self.final_norm, self.cfg.rms_norm_eps, &mut state.logits)?;
        }
        state.position += token_rows;
        state.token_and_position.copy_from_host(stream, &[token_ids[token_rows - 1], state.position as u32])?;
        Ok(())
    }
}
```

- `prefill_layers` takes caches and `cache_base` instead of `&mut GpuState`: the batch state (10.12) has different caches but the same per-layer code.
- Only the last row needs logits: one 272 MB read instead of `rows` of them.
- Prompts longer than `max_prompt`: call `prefill` in chunks. `start_pos` grows; `attention_prefill` already attends to earlier rows in the cache.

Code (`src/bin/chat.rs` change, draft)

```rust
// Backend::Gpu gains `scratch: PrefillScratch` (PrefillScratch::new(&model, MAX_CTX, &stream)).
// feed_tokens on the GPU backend:
            Backend::Gpu { model, state, kernels, stream, scratch, .. } => model.prefill(kernels, stream, state, scratch, token_ids)?,
```

- Prompt and the closing `"<|im_end|>\n"` go through `prefill`; generated tokens through the decode graph. `host_logits` is only needed for the CPU path now.

Code (`tests/gpu_ops.rs` additions, draft)

```rust
#[test]
fn single_mma_matches_cpu() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let left_bits = to_bf16_bits(&random_vec(16 * 16, 30));
    let right_bits = to_bf16_bits(&random_vec(8 * 16, 31));
    let left_device = DeviceBuffer::from_host(&stream, &left_bits)?;
    let right_device = DeviceBuffer::from_host(&stream, &right_bits)?;
    let mut product = DeviceBuffer::<f32>::zeroed(&stream, 16 * 8)?;
    // SAFETY: exactly one warp.
    unsafe { kernels.gemm.mma_single(stream.as_ref(), launch_blocks(1, 32, 0), &left_device, &right_device, &mut product)? };

    let widen = |bits: u16| bf16::from_bits(bits).to_f32();
    let mut want = vec![0.0f32; 16 * 8];
    for row in 0..16 {
        for col in 0..8 {
            want[row * 8 + col] = (0..16).map(|inner| widen(left_bits[row * 16 + inner]) * widen(right_bits[col * 16 + inner])).sum();
        }
    }
    assert_close("mma 16x8x16", &product.to_host_vec(&stream)?, &want, 1e-5, 1e-5);
    Ok(())
}

/// CPU reference for Y = X · Wᵀ + bias with BF16 inputs.
fn gemm_reference(input_bits: &[u16], weight_bits: &[u16], bias: &[f32], token_rows: usize, out_features: usize, in_features: usize) -> Vec<f32> {
    let widen = |bits: u16| bf16::from_bits(bits).to_f32();
    let mut output = vec![0.0f32; token_rows * out_features];
    for row in 0..token_rows {
        for col in 0..out_features {
            let dot: f32 = (0..in_features).map(|inner| widen(input_bits[row * in_features + inner]) * widen(weight_bits[col * in_features + inner])).sum();
            output[row * out_features + col] = dot + bias[col];
        }
    }
    output
}

#[test]
fn gemm_mma_matches_cpu() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    // M not a multiple of 128 on purpose: exercises the zero-filled rows and the store guard
    for (token_rows, out_features, in_features) in [(77, 1152, 896), (130, 896, 4864), (1, 9728, 896)] {
        let input_bits = to_bf16_bits(&random_vec(token_rows * in_features, 32));
        let weight_bits = to_bf16_bits(&random_vec(out_features * in_features, 33));
        let bias = random_vec(out_features, 34);
        let input_device = DeviceBuffer::from_host(&stream, &input_bits)?;
        let weight_device = DeviceBuffer::from_host(&stream, &weight_bits)?;
        let bias_device = DeviceBuffer::from_host(&stream, &bias)?;
        let mut output = DeviceBuffer::<f32>::zeroed(&stream, token_rows * out_features)?;
        let launch_config = LaunchConfig { grid_dim: ((out_features / 128) as u32, token_rows.div_ceil(128) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: see launch_gemm.
        unsafe { kernels.gemm.gemm_mma(stream.as_ref(), launch_config, &input_device, &weight_device, 0, token_rows as u32, out_features as u32,
                                       in_features as u32, &bias_device, 0, &mut output)? };
        let want = gemm_reference(&input_bits, &weight_bits, &bias, token_rows, out_features, in_features);
        assert_close(&format!("gemm_mma {token_rows}x{out_features}x{in_features}"), &output.to_host_vec(&stream)?, &want, 1e-3, 1e-3);
    }
    Ok(())
}

#[test]
fn attention_prefill_matches_reference() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let cfg = qwen_config();
    let (hidden_size, num_kv_heads, head_dim) = (cfg.hidden_size, cfg.num_key_value_heads, cfg.head_dim());
    let kv_width = num_kv_heads * head_dim;
    let max_ctx = 512;
    let k_cache = to_bf16_bits(&random_vec(max_ctx * kv_width, 35));
    let v_cache = to_bf16_bits(&random_vec(max_ctx * kv_width, 36));
    let k_device = DeviceBuffer::from_host(&stream, &k_cache)?;
    let v_device = DeviceBuffer::from_host(&stream, &v_cache)?;
    // (start_pos, rows): fresh prompt, and a second-turn chunk that also attends to 37 earlier rows
    for (start_pos, token_rows) in [(0usize, 100usize), (37, 70)] {
        let q_values: Vec<f32> = random_vec(token_rows * hidden_size, 37).iter().map(|value| value * 4.0).collect();
        let q_bits = to_bf16_bits(&q_values);
        let q_device = DeviceBuffer::from_host(&stream, &q_bits)?;
        let mut attn_bits = DeviceBuffer::<u16>::zeroed(&stream, token_rows * hidden_size)?;
        let launch_config = LaunchConfig { grid_dim: (token_rows.div_ceil(64) as u32, cfg.num_attention_heads as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: grid covers (query tiles, q heads); caches hold max_ctx rows.
        unsafe { kernels.attention.attention_prefill(stream.as_ref(), launch_config, &q_device, &k_device, &v_device, start_pos as u32,
                                                     token_rows as u32, num_kv_heads as u32, max_ctx as u32, 0, &mut attn_bits)? };
        let got = attn_bits.to_host_vec(&stream)?;
        for row in 0..token_rows {
            let q_row: Vec<f32> = q_bits[row * hidden_size..(row + 1) * hidden_size].iter().map(|bits| bf16::from_bits(*bits).to_f32()).collect();
            let want = attention_reference(&q_row, &k_cache, &v_cache, start_pos + row, &cfg);
            let got_row: Vec<f32> = got[row * hidden_size..(row + 1) * hidden_size].iter().map(|bits| bf16::from_bits(*bits).to_f32()).collect();
            assert_close(&format!("prefill start {start_pos} row {row}"), &got_row, &want, 1e-2, 1e-2);
        }
    }
    Ok(())
}
```

- Tolerance 1e-2: P is rounded to BF16 before `P V`, and the output is stored as BF16 (8 mantissa bits, ~4e-3 relative).

Code (`tests/gpu_model.rs` addition, draft)

```rust
use loader::gpu::model::PrefillScratch;

#[test]
fn prefill_matches_token_by_token() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let tokenizer = Tokenizer::from_file(model_dir().join("tokenizer.json")).map_err(|error| error.to_string())?;
    let token_ids = tokenizer.encode(PROMPT, false).map_err(|error| error.to_string())?.get_ids().to_vec();

    let mut stepped = GpuState::new(&model, MAX_CTX, &stream)?;
    for &token_id in &token_ids {
        model.forward(&kernels, &stream, &mut stepped, token_id)?;
    }
    let mut batched = GpuState::new(&model, MAX_CTX, &stream)?;
    let mut scratch = PrefillScratch::new(&model, MAX_CTX, &stream)?;
    model.prefill(&kernels, &stream, &mut batched, &mut scratch, &token_ids)?;

    let stepped_logits = stepped.logits.to_host_vec(&stream)?;
    let batched_logits = batched.logits.to_host_vec(&stream)?;
    assert_eq!(top_k_ids(&batched_logits, 1), top_k_ids(&stepped_logits, 1));
    assert_close("prefill logits", &batched_logits, &stepped_logits, 5e-2, 5e-2);

    // the caches must agree too: decode 20 greedy tokens from both
    let mut sampler = Sampler::new(0);
    sampler.temperature = 0.0;
    let (mut stepped_logits, mut batched_logits) = (stepped_logits, batched_logits);
    for step in 0..20 {
        let stepped_next = sampler.sample(&mut stepped_logits);
        let batched_next = sampler.sample(&mut batched_logits);
        assert_eq!(batched_next, stepped_next, "greedy step {step}");
        model.forward(&kernels, &stream, &mut stepped, stepped_next)?;
        model.forward(&kernels, &stream, &mut batched, batched_next)?;
        stepped_logits = stepped.logits.to_host_vec(&stream)?;
        batched_logits = batched.logits.to_host_vec(&stream)?;
    }
    Ok(())
}
```

- Logit tolerance is loose on purpose: prefill rounds activations to BF16 at every GEMM input, decode keeps f32. Top-1 and greedy text are the real checks; if a late token flips, look at the top-2 gap first (10.8).

Code (`src/bin/gpu_bench.rs` addition, draft: GEMM table at M = 512)

```rust
#[derive(Clone, Copy, Debug)]
enum GemmRung { Naive, Tiled, Mma }

    let token_rows = 512;
    let input_bits = DeviceBuffer::from_host(&stream, &vec![BF16_ONE; token_rows * cfg.intermediate_size])?;
    for (shape_name, rows, cols) in shapes {
        let weight = DeviceBuffer::from_host(&stream, &vec![BF16_ONE; rows * cols])?;
        let mut output = DeviceBuffer::<f32>::zeroed(&stream, token_rows * rows)?;
        for rung in [GemmRung::Naive, GemmRung::Tiled, GemmRung::Mma] {
            let launch_config = match rung {
                GemmRung::Naive => launch_per_element(token_rows * rows, 256),
                GemmRung::Tiled => cuda_core::simt::LaunchConfig { grid_dim: ((rows / 64) as u32, token_rows.div_ceil(64) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                GemmRung::Mma => cuda_core::simt::LaunchConfig { grid_dim: ((rows / 128) as u32, token_rows.div_ceil(128) as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
            };
            let timing = time_kernel(&stream, 10, || {
                // SAFETY: each rung's grid matches its tiling; buffers sized for M = 512.
                unsafe {
                    match rung {
                        GemmRung::Naive => kernels.gemm.gemm_naive(stream.as_ref(), launch_config, &input_bits, &weight, 0, token_rows as u32, rows as u32, cols as u32, &no_bias, 0, &mut output)?,
                        GemmRung::Tiled => kernels.gemm.gemm_tiled(stream.as_ref(), launch_config, &input_bits, &weight, 0, token_rows as u32, rows as u32, cols as u32, &no_bias, 0, &mut output)?,
                        GemmRung::Mma => kernels.gemm.gemm_mma(stream.as_ref(), launch_config, &input_bits, &weight, 0, token_rows as u32, rows as u32, cols as u32, &no_bias, 0, &mut output)?,
                    }
                }
                Ok::<(), BoxError>(())
            })?;
            let tflops = 2.0 * (token_rows * rows * cols) as f32 / (timing.micros_per_call * 1e6);
            println!("{:<32} {:>10.2} µs {:>8.2} TFLOPS", format!("{rung:?} {shape_name} M=512"), timing.micros_per_call, tflops);
        }
    }
```

- Compute-bound now: report TFLOPS next to the cuBLASLt row from 10.2, not GB/s.
- The logits shape at M = 512 is a 151936-wide GEMM nobody runs (prefill takes logits for one row). Keep it in the table anyway as a big clean shape.

Watch out

- Fragment layout bugs give right magnitudes, wrong numbers. Hence the single-mma test first.
- Prompt length arbitrary: guard or pad M. Zero-fill loads with `cp_async_cg_zfill_16`.
- GeForce Ampere: f32-accumulate tensor peak is half the f16-accumulate number. Use f32 accumulate anyway.

Future hook: `prefill` stays layer-major, so the solver can run between `l_r` and `l_w`.

Rust design

- `prefill` and `forward` share weights and KV cache. Only scratch sizes differ.

Break it

- Make `swizzled_word` return `row * WORDS_PER_ROW + chunk * 4` (no XOR). Expect: still correct, lower TFLOPS. In Nsight, the shared-memory bank-conflict counter jumps.
- Replace `cp_async_wait_group(1)` with `cp_async_wait_group(0)`. Expect: still correct, slower. Loading tile k + 1 no longer overlaps computing tile k.
- Swizzle on the `cp.async` side but not on the `ldmatrix` side. Expect: plausible magnitudes, wrong values. The classic fragment bug, now on purpose.
- In `attention_prefill`, mask with `key_pos < query_pos` instead of `<=`. Expect: row 0 has no keys left, so its sum is 0 and the output is NaN. Every other row ignores itself.

Check yourself

- In FlashAttention-2, why does P never pass through shared memory?
AnswerThe C-fragment layout of `S = Q Kᵀ` for two adjacent key groups is exactly the A-fragment layout for `P V`. P goes from one mma's output registers to the next mma's input registers, rounded to BF16 in place.
- Prefill runs 24 layers for all prompt rows but computes logits for one row. Why?
AnswerSampling only needs the last position. Each logits row reads the 272 MB head, the largest matrix in the model.

Done when

- [ ] Scoreboard: `10.11-prefill` row recorded, plus time to first token before and after.
- [ ] GEMM at M = 512: % of cuBLASLt per shape.
- [ ] `attention_prefill` matches decode attention on the same prompt.
- [ ] Prefill tok/s at 128, 512, 2048 tokens.
- [ ] Greedy text after `prefill` = after token-by-token `forward`.

## Step 10.12: Batched decode (batch 32)

Why

- Eval: ~54k items. ~15 h single stream, < 1 h at batch 32 (ROADMAP).
- One weight read serves 32 rows.

Files

- Update: `src/gpu/kernels/mod.rs` (`batch` module: skinny GEMMs, batched RoPE/KV, attention, sampling, `advance_batch`), `src/gpu/model.rs` (`GpuBatchState`, `prefill_batch_row`, `enqueue_batch_step`), `src/gpu/graph.rs` (`CapturedGraph`, `BatchGraph`), `src/bin/gpu_bench.rs` (M = 32 table), `tests/gpu_model.rs`.
- GUIDE Step 12 `src/bin/eval.rs` calls `prefill_batch_row` and replays a `BatchGraph` of `enqueue_batch_step`.

How

- GEMV becomes skinny GEMM, M = 32. 32 FLOP/byte: still memory-bound (10.2). Goal: 10.6 GB/s with 32x the work.
  - Option A, SIMT: activation K-chunks in shared memory, warp per output row, each lane holds 32 partial sums.
  - Option B, tensor cores: M = 32 = 2 m16 tiles, weights as operand B. Fewer instructions per byte.
  - Measure both. Compare with cuBLASLt at M = 32.
- Static batching first: 32 items, run until all finish. Refill finished rows (continuous batching) later.
- Paged KV: skip. 32 x 2048 x 12 KB = 805 MB fits.

What to do

1. `model.rs`: `GpuBatchState`: KV cache `[batch, max_ctx, kv_heads, head_dim]`, `token_and_position` per row, done mask, f32 scratch `[batch, ...]`.
2. `kernels.rs`: `gemm_skinny` (options A and B), batched `attention_partial` (grid = batch x kv heads x chunks), batched sampling with one RNG stream per row.
3. `model.rs`: `forward_batch`. New items enter via `prefill` (10.11), one row at a time first.
4. `graph.rs`: one graph per batch size.
5. Tests: 32 different prompts, greedy, each row vs single-stream `forward`.

Hardware map

- Option A: K-chunk 256, 32 rows x 256 x 4 B = 32 KB shared. Each weight byte used 32 times from registers.
- Option B: per warp m32 x n8 tiles. Weights through shared memory.
- Attention: 32 x 2 = 64 blocks before splitting. Fills the SMs. Split-KV only for long contexts.

```text
gemm_skinny_simt, one warp = one output feature n, one 256-column chunk at a time:

shared:  X chunk [32 rows][256 cols] f32 = 32 KB, staged by the whole block
lane l:  W[n][256c + 8l .. +8]  -> one 16 B load, widened to 8 f32 once
         for b in 0..32: row_sums[b] += dot(those 8 weights, X[b][8l .. 8l + 8])   32 uses per load
end:     warp_sum(row_sums[b]) for each b; lane b writes Y[b][n]

weights read once per step for all 32 rows -> step time ~ batch-1 time, 32x the tokens
```

Rust to GPU

- Same building blocks. `const BATCH: usize` generic sizes the register arrays.

Design of the batch step:

- One fixed batch of `BATCH = 32` rows. Every buffer is `[BATCH, ...]`; unused rows are padding and cost nothing extra in the GEMMs (the weight read dominates).
- Per row on device: `token_and_position[2 * row ..]`, `position_limit[row]`, `done[row]`, cache region `row * max_ctx * kv_width`, `token_history[row * max_ctx ..]`.
- Step = sample all rows, forward all rows, `advance_batch` (record token, set done, bump position unless done). Captured once, replayed per step. Host reads the done mask every few steps, the history once at the end.
- Rows enter through `prefill_layers` (10.11) with `cache_base` pointing at their cache region.

Code (`src/gpu/kernels/mod.rs`, `batch` module, draft)

```rust
    pub mod batch {
        use cuda_device::async_copy::{cp_async_cg_16, cp_async_commit_group, cp_async_wait_group};
        use cuda_device::convert::{bf16_to_f32, f32_to_bf16_rne};
        use cuda_device::vector::{self, F32x4, U16x8};
        use cuda_device::wmma::{ldmatrix_x4, mma_m16n8k16_f32_bf16};
        use cuda_device::{DisjointSlice, SharedArray, kernel, thread, warp};
        use crate::gpu::kernels::device::{MAX_WARPS, WARP_SIZE, block_argmax, rope_pair, warp_sum};
        use super::attention::{GROUP_SIZE, HEAD_DIM};
        use super::sample::{POSITION_SLOT, TOKEN_SLOT};

        pub const BATCH: usize = 32;
        const SKINNY_CHUNK: usize = 256;                  // input columns per pass = 32 lanes x 8
        const CHUNK_WORDS_PER_ROW: usize = SKINNY_CHUNK / 2;

        /// Option A (SIMT). Y[b, n] (+)= X[b, :] · W[n, :] + bias[n] for all BATCH rows.
        /// One warp per output feature n. Lane l owns columns l*8 .. l*8+8 of each 256-column chunk and keeps
        /// BATCH partial sums. X chunks go through shared memory ([BATCH, 256] f32 = 32 KB): each 16 B weight
        /// load is used BATCH times from registers.
        #[kernel]
        pub fn gemm_skinny_simt(input: &[f32], arena: &[u16], weight_offset: usize, out_features: u32, in_features: u32,
                                bias: &[f32], accumulate: u32, mut output: DisjointSlice<f32>) {
            static mut INPUT_CHUNK: SharedArray<f32, { BATCH * SKINNY_CHUNK }, 16> = SharedArray::UNINIT;
            let input_chunk = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INPUT_CHUNK) };
            let (out_features, in_features) = (out_features as usize, in_features as usize);
            let row = thread::index_1d().get() / WARP_SIZE;
            let row_valid = row < out_features; // no early return: every thread stages input and hits the barriers
            let weight_row = weight_offset + row.min(out_features - 1) * in_features;
            let lane = warp::lane_id() as usize;
            let thread_in_block = thread::threadIdx_x() as usize;
            let block_threads = thread::blockDim_x() as usize;
            let mut row_sums = [0.0f32; BATCH];

            let mut chunk_start = 0;
            while chunk_start < in_features {
                let chunk_cols = SKINNY_CHUNK.min(in_features - chunk_start);
                let mut element = thread_in_block;
                while element < BATCH * SKINNY_CHUNK {
                    let (batch_row, col) = (element / SKINNY_CHUNK, element % SKINNY_CHUNK);
                    let value = if col < chunk_cols { input[batch_row * in_features + chunk_start + col] } else { 0.0 };
                    // SAFETY: element < BATCH * SKINNY_CHUNK, one writer per slot, read after the barrier.
                    unsafe { *input_chunk.add(element) = value };
                    element += block_threads;
                }
                thread::sync_threads();
                let col = lane * 8;
                // `if let`, not `let ... else { return }`: returning here would skip the barrier below and hang the block
                if col < chunk_cols
                    && let Some(weight_vectors) = vector::as_vectors::<U16x8>(&arena[weight_row + chunk_start..weight_row + chunk_start + chunk_cols])
                {
                    let weight_bits = weight_vectors[lane].0;
                    let mut weights = [0.0f32; 8];
                    for element_index in 0..8 {
                        weights[element_index] = bf16_to_f32(weight_bits[element_index]);
                    }
                    let quads = input_chunk as *const F32x4;
                    for batch_row in 0..BATCH {
                        let quad_index = (batch_row * SKINNY_CHUNK + col) / 4;
                        // SAFETY: both quads lie inside row batch_row of the staged chunk.
                        let (input_low, input_high) = unsafe { ((*quads.add(quad_index)).0, (*quads.add(quad_index + 1)).0) };
                        let mut sum = 0.0f32;
                        for element_index in 0..4 {
                            sum += weights[element_index] * input_low[element_index] + weights[4 + element_index] * input_high[element_index];
                        }
                        row_sums[batch_row] += sum;
                    }
                }
                thread::sync_threads();
                chunk_start += SKINNY_CHUNK;
            }
            for batch_row in 0..BATCH {
                let total = warp_sum(row_sums[batch_row]);
                if lane == batch_row && row_valid {
                    let value = total + bias.get(row).copied().unwrap_or(0.0);
                    // SAFETY: (batch_row, row) has one writer: lane batch_row of the warp that owns row.
                    unsafe {
                        let slot = output.get_unchecked_mut(batch_row * out_features + row);
                        if accumulate != 0 { *slot += value } else { *slot = value }
                    }
                }
            }
        }

        /// u32 offset of 16-byte chunk `chunk` (0..32) of row `row` in the [32, 256] BF16 input chunk.
        /// 512 B rows: XOR the low 3 chunk bits with row % 8 so ldmatrix rows spread over all banks.
        #[inline(always)]
        fn skinny_word(row: usize, chunk: usize) -> usize {
            row * CHUNK_WORDS_PER_ROW + (chunk ^ (row % 8)) * 4
        }

        /// Option B (tensor cores). X [32, K] BF16 = two m16 A tiles, weight rows = B. Each warp owns 8 output
        /// features (one n8 tile) and walks K in k16 steps. B fragments come straight from global: per step,
        /// lane loads W[n0 + group][k + 2t, +1] and [k + 2t + 8, +9]. X chunks staged in shared as BF16.
        #[kernel]
        pub fn gemm_skinny_mma(input_bits: &[u16], arena: &[u16], weight_offset: usize, out_features: u32, in_features: u32,
                               bias: &[f32], accumulate: u32, mut output: DisjointSlice<f32>) {
            static mut INPUT_CHUNK: SharedArray<u32, { BATCH * CHUNK_WORDS_PER_ROW }, 128> = SharedArray::UNINIT;
            let input_chunk = unsafe { SharedArray::as_raw_mut_ptr(&raw mut INPUT_CHUNK) };
            let (out_features, in_features) = (out_features as usize, in_features as usize);
            let lane = warp::lane_id() as usize;
            let (group, thread_in_group) = (lane / 4, lane % 4);
            let feature_base = (thread::index_1d().get() / WARP_SIZE) * 8;
            let tile_valid = feature_base < out_features;
            let weight_row = weight_offset + (feature_base + group).min(out_features - 1) * in_features;
            let thread_in_block = thread::threadIdx_x() as usize;
            let block_threads = thread::blockDim_x() as usize;
            let packed_pair = |index: usize| arena[index] as u32 | ((arena[index + 1] as u32) << 16);
            let mut tile_sums = [[0.0f32; 4]; BATCH / 16];

            let mut chunk_start = 0;
            while chunk_start < in_features {
                let chunk_cols = SKINNY_CHUNK.min(in_features - chunk_start);
                let mut chunk_index = thread_in_block;
                while chunk_index < BATCH * (SKINNY_CHUNK / 8) {
                    let (batch_row, chunk) = (chunk_index / (SKINNY_CHUNK / 8), chunk_index % (SKINNY_CHUNK / 8));
                    if chunk * 8 < chunk_cols {
                        // SAFETY: 16 B aligned chunk in shared and in global (rows are multiples of 8 BF16).
                        unsafe { cp_async_cg_16(input_chunk.add(skinny_word(batch_row, chunk)), input_bits.as_ptr().add(batch_row * in_features + chunk_start + chunk * 8).cast()) };
                    }
                    chunk_index += block_threads;
                }
                unsafe {
                    cp_async_commit_group();
                    cp_async_wait_group(0);
                }
                thread::sync_threads();
                for k_step in 0..(chunk_cols / 16) {
                    let inner = chunk_start + k_step * 16 + thread_in_group * 2;
                    let weight_fragment = [packed_pair(weight_row + inner), packed_pair(weight_row + inner + 8)];
                    for tile_m in 0..(BATCH / 16) {
                        let row = tile_m * 16 + lane % 16;
                        let chunk = k_step * 2 + lane / 16;
                        // SAFETY: all lanes converged (no early exit above); staged chunk visible after the barrier.
                        unsafe {
                            let input_fragment = ldmatrix_x4(input_chunk.add(skinny_word(row, chunk)) as *const u32);
                            tile_sums[tile_m] = mma_m16n8k16_f32_bf16(tile_sums[tile_m], input_fragment, weight_fragment);
                        }
                    }
                }
                thread::sync_threads();
                chunk_start += SKINNY_CHUNK;
            }
            if !tile_valid {
                return;
            }
            for tile_m in 0..(BATCH / 16) {
                for slot in 0..4 {
                    let batch_row = tile_m * 16 + group + (slot / 2) * 8;
                    let feature = feature_base + thread_in_group * 2 + slot % 2;
                    let value = tile_sums[tile_m][slot] + bias.get(feature).copied().unwrap_or(0.0);
                    // SAFETY: C layout gives each (batch_row, feature) to one (lane, slot).
                    unsafe {
                        let output_slot = output.get_unchecked_mut(batch_row * out_features + feature);
                        if accumulate != 0 { *output_slot += value } else { *output_slot = value }
                    }
                }
            }
        }

        /// RoPE + KV write for every batch row at its own position. q is rotated in place in `qkv`
        /// (f32, read by attention_partial_batch); k and v go to the row's cache region.
        /// One thread per (batch row, pair) over all qkv_rows / 2 pairs.
        #[kernel]
        pub fn rope_kv_batch(rope_table: &[f32], token_and_position: &[u32], position_offset: u32, num_q_heads: u32, num_kv_heads: u32,
                             max_ctx: u32, mut qkv: DisjointSlice<f32>, mut k_cache: DisjointSlice<u16>, mut v_cache: DisjointSlice<u16>) {
            let half = HEAD_DIM / 2;
            let (num_q_heads, num_kv_heads) = (num_q_heads as usize, num_kv_heads as usize);
            let rotated_heads = num_q_heads + num_kv_heads;
            let kv_width = num_kv_heads * HEAD_DIM;
            let qkv_rows = (num_q_heads + 2 * num_kv_heads) * HEAD_DIM;
            let pairs_per_row = qkv_rows / 2;
            let index = thread::index_1d().get();
            if index >= BATCH * pairs_per_row {
                return;
            }
            let (batch_row, pair_index) = (index / pairs_per_row, index % pairs_per_row);
            let (head, pair_in_head) = (pair_index / half, pair_index % half);
            let pos = token_and_position[batch_row * 2 + POSITION_SLOT] as usize;
            let first = batch_row * qkv_rows + head * HEAD_DIM + pair_in_head;
            // SAFETY: (batch_row, head, pair) unique per thread; every index below derives from it.
            unsafe {
                let (x, y) = (*qkv.get_unchecked_mut(first), *qkv.get_unchecked_mut(first + half));
                let (first_value, second_value) = if head < rotated_heads {
                    let table_index = ((pos + position_offset as usize) * half + pair_in_head) * 2;
                    rope_pair(x, y, rope_table[table_index], rope_table[table_index + 1])
                } else {
                    (x, y)
                };
                if head < num_q_heads {
                    *qkv.get_unchecked_mut(first) = first_value;
                    *qkv.get_unchecked_mut(first + half) = second_value;
                } else {
                    let is_k = head < rotated_heads;
                    let kv_head = if is_k { head - num_q_heads } else { head - rotated_heads };
                    let cache_index = (batch_row * max_ctx as usize + pos) * kv_width + kv_head * HEAD_DIM + pair_in_head;
                    let cache = if is_k { &mut k_cache } else { &mut v_cache };
                    *cache.get_unchecked_mut(cache_index) = f32_to_bf16_rne(first_value);
                    *cache.get_unchecked_mut(cache_index + half) = f32_to_bf16_rne(second_value);
                }
            }
        }

        /// Split-KV partial for every batch row: grid = (max_chunks, num_kv_heads, BATCH).
        /// Prologue re-bases inputs to the row; the body is `split_kv_chunk` (attention_partial's body, moved
        /// into an `unsafe fn` in `attention` that takes raw output pointers).
        #[kernel]
        pub fn attention_partial_batch<const CHUNK: usize>(qkv: &[f32], k_cache: &[u16], v_cache: &[u16], token_and_position: &[u32],
                                                           num_kv_heads: u32, max_ctx: u32, mut partial_max: DisjointSlice<f32>,
                                                           mut partial_sum: DisjointSlice<f32>, mut partial_output: DisjointSlice<f32>) {
            let batch_row = thread::blockIdx_z() as usize;
            let kv_width = num_kv_heads as usize * HEAD_DIM;
            let qkv_rows = (GROUP_SIZE + 2) * kv_width;
            let cache_rows = max_ctx as usize * kv_width;
            let states_per_row = thread::gridDim_y() as usize * thread::gridDim_x() as usize * GROUP_SIZE;
            let pos = token_and_position[batch_row * 2 + POSITION_SLOT];
            // SAFETY: each batch row owns its partial region; within it split_kv_chunk keeps 10.7's ownership rules.
            unsafe {
                super::attention::split_kv_chunk::<CHUNK>(
                    &qkv[batch_row * qkv_rows..], &k_cache[batch_row * cache_rows..], &v_cache[batch_row * cache_rows..], pos, num_kv_heads,
                    partial_max.as_mut_ptr().add(batch_row * states_per_row),
                    partial_sum.as_mut_ptr().add(batch_row * states_per_row),
                    partial_output.as_mut_ptr().add(batch_row * states_per_row * HEAD_DIM),
                );
            }
        }

        /// attention_combine for every batch row: grid = (num_q_heads, BATCH), HEAD_DIM threads.
        #[kernel]
        pub fn attention_combine_batch(partial_max: &[f32], partial_sum: &[f32], partial_output: &[f32], token_and_position: &[u32],
                                       max_chunks: u32, chunk_size: u32, mut attn: DisjointSlice<f32>) {
            let q_head = thread::blockIdx_x() as usize;
            let num_q_heads = thread::gridDim_x() as usize;
            let batch_row = thread::blockIdx_y() as usize;
            let dim = thread::threadIdx_x() as usize;
            let (kv_head, head_in_group) = (q_head / GROUP_SIZE, q_head % GROUP_SIZE);
            let num_kv_heads = num_q_heads / GROUP_SIZE;
            let max_chunks = max_chunks as usize;
            let row_states = batch_row * num_kv_heads * max_chunks * GROUP_SIZE;
            let pos = token_and_position[batch_row * 2 + POSITION_SLOT] as usize;
            let chunk_count = (pos + 1).div_ceil(chunk_size as usize);
            let state_index = |chunk: usize| row_states + (kv_head * max_chunks + chunk) * GROUP_SIZE + head_in_group;

            let mut global_max = f32::MIN;
            for chunk in 0..chunk_count {
                global_max = global_max.max(partial_max[state_index(chunk)]);
            }
            let mut total_sum = 0.0f32;
            let mut output = 0.0f32;
            for chunk in 0..chunk_count {
                let correction = (partial_max[state_index(chunk)] - global_max).exp();
                total_sum += partial_sum[state_index(chunk)] * correction;
                output += partial_output[state_index(chunk) * HEAD_DIM + dim] * correction;
            }
            // SAFETY: one writer per (batch_row, q_head, dim).
            unsafe { *attn.get_unchecked_mut((batch_row * num_q_heads + q_head) * HEAD_DIM + dim) = output / total_sum };
        }

        /// Greedy for every row: grid = BATCH blocks of 1024 threads. Writes each row's token slot.
        #[kernel]
        pub fn argmax_batch(logits: &[f32], vocab_size: u32, mut token_and_position: DisjointSlice<u32>) {
            static mut PARTIAL_VALUES: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            static mut PARTIAL_INDICES: SharedArray<u32, MAX_WARPS> = SharedArray::UNINIT;
            let batch_row = thread::blockIdx_x() as usize;
            let vocab_size = vocab_size as usize;
            let row_logits = &logits[batch_row * vocab_size..(batch_row + 1) * vocab_size];
            let thread_in_block = thread::threadIdx_x() as usize;
            let mut best_value = f32::NEG_INFINITY;
            let mut best_index = u32::MAX;
            let mut token_id = thread_in_block;
            while token_id < vocab_size {
                if row_logits[token_id] > best_value {
                    best_value = row_logits[token_id];
                    best_index = token_id as u32;
                }
                token_id += thread::blockDim_x() as usize;
            }
            // SAFETY: all threads call; MAX_WARPS slots each.
            let (_, winner) = unsafe {
                block_argmax(best_value, best_index, SharedArray::as_raw_mut_ptr(&raw mut PARTIAL_VALUES), SharedArray::as_raw_mut_ptr(&raw mut PARTIAL_INDICES))
            };
            if thread_in_block == 0 {
                // SAFETY: one writer per row.
                unsafe { *token_and_position.get_unchecked_mut(batch_row * 2 + TOKEN_SLOT) = winner };
            }
        }

        /// After the forward pass of a step. One thread per row: record the token just processed in the
        /// row's history at its position, mark the row done on an end token or at its position limit,
        /// advance the position of rows still running. Done rows keep recomputing their last position: harmless.
        #[kernel]
        pub fn advance_batch(end_token_first: u32, end_token_second: u32, max_ctx: u32, position_limit: &[u32],
                             mut token_and_position: DisjointSlice<u32>, mut done: DisjointSlice<u32>, mut token_history: DisjointSlice<u32>) {
            let batch_row = thread::index_1d().get();
            if batch_row >= BATCH {
                return;
            }
            // SAFETY: thread batch_row owns its two slots, its done flag, and its history row.
            unsafe {
                if *done.get_unchecked_mut(batch_row) != 0 {
                    return;
                }
                let token = *token_and_position.get_unchecked_mut(batch_row * 2 + TOKEN_SLOT);
                let pos = *token_and_position.get_unchecked_mut(batch_row * 2 + POSITION_SLOT);
                *token_history.get_unchecked_mut(batch_row * max_ctx as usize + pos as usize) = token;
                let finished = token == end_token_first || token == end_token_second || pos + 1 >= position_limit[batch_row];
                if finished {
                    *done.get_unchecked_mut(batch_row) = 1;
                } else {
                    *token_and_position.get_unchecked_mut(batch_row * 2 + POSITION_SLOT) = pos + 1;
                }
            }
        }
    }
```

- Option A keeps the f32 activations of single-stream decode, so per-row results stay close to `forward`. Option B needs BF16 inputs (like prefill) and does far fewer instructions per weight byte. Bench both; `forward_batch` below uses A.
- Option A's tail: 32 `warp_sum`s per row = 160 shuffles. A transpose-reduce (lanes exchange halves of `row_sums` at each butterfly step, so after 5 steps lane b holds row b's total) does it in 31 shuffles. Next rung if the profile shows shuffle stalls.
- Option B on o and down (896 features): 112 warps = 14 blocks of 8 warps. Split K across blocks (the epilogue already accumulates; use atomic adds) or use option A for those shapes.
- Refactor for `attention_partial_batch`: move the body of `attention_partial` (10.7) into `pub unsafe fn split_kv_chunk<const CHUNK: usize>(qkv: &[f32], k_cache: &[u16], v_cache: &[u16], pos: u32, num_kv_heads: u32, partial_max: *mut f32, partial_sum: *mut f32, partial_output: *mut f32)` in `attention`. It still reads `blockIdx.x` / `blockIdx.y` for chunk and KV head and keeps its `static mut` shared arrays (move them into the kernel and pass pointers if the compiler rejects shared statics in a device fn). `attention_partial` becomes a one-line call with the un-offset pointers.
- Top-k/top-p sampling for the batch: same rebasing as `argmax_batch` (`blockIdx.x` = row, logits row slice, row's token slot), RNG counter `(seed ^ row, position)`. Write `top_k_batch` and `sample_top_p_batch` that way when the eval needs temperature > 0.
- Add `pub batch: ops::batch::LoadedModule` to `Kernels`.

Code (`src/gpu/model.rs` additions, draft)

```rust
use crate::gpu::kernels::ops::batch::BATCH;

/// Everything one batch step touches, `[BATCH, ...]`. Separate from GpuState: single-stream chat stays simple.
pub struct GpuBatchState {
    pub max_ctx: usize,
    pub residual: DeviceBuffer<f32>,           // [BATCH, hidden]
    pub normed: DeviceBuffer<f32>,             // [BATCH, hidden]
    pub qkv: DeviceBuffer<f32>,                // [BATCH, qkv_rows]
    pub attn: DeviceBuffer<f32>,               // [BATCH, hidden]
    pub gate_up: DeviceBuffer<f32>,            // [BATCH, 2 * intermediate], interleaved
    pub activated: DeviceBuffer<f32>,          // [BATCH, intermediate]
    pub logits: DeviceBuffer<f32>,             // [BATCH, vocab], 19 MB
    pub k_cache: Vec<DeviceBuffer<u16>>,       // per layer [BATCH, max_ctx, kv_width]
    pub v_cache: Vec<DeviceBuffer<u16>>,
    pub rope_table: DeviceBuffer<f32>,
    pub partial_max: DeviceBuffer<f32>,        // [BATCH, kv_heads, max_chunks, group]
    pub partial_sum: DeviceBuffer<f32>,
    pub partial_output: DeviceBuffer<f32>,        // [BATCH, kv_heads, max_chunks, group, head_dim]
    pub token_and_position: DeviceBuffer<u32>, // [BATCH, 2]
    pub position_limit: DeviceBuffer<u32>,     // [BATCH]
    pub done: DeviceBuffer<u32>,               // [BATCH]
    pub token_history: DeviceBuffer<u32>,      // [BATCH, max_ctx]
    pub position_offset: usize,
}

impl GpuBatchState {
    pub fn new(model: &GpuModel, max_ctx: usize, stream: &CudaStream) -> Result<Self> {
        let cfg = &model.cfg;
        let hidden_size = cfg.hidden_size;
        let kv_width = cfg.num_key_value_heads * cfg.head_dim();
        let max_chunks = max_ctx.div_ceil(ATTENTION_CHUNK);
        let partial_states = BATCH * cfg.num_key_value_heads * max_chunks * cfg.group_size();
        let zeros_f32 = |element_count| DeviceBuffer::<f32>::zeroed(stream, element_count);
        let zeros_u32 = |element_count| DeviceBuffer::<u32>::zeroed(stream, element_count);
        let cache_layers = || (0..cfg.num_hidden_layers)
            .map(|_| DeviceBuffer::<u16>::zeroed(stream, BATCH * max_ctx * kv_width))
            .collect::<std::result::Result<Vec<_>, _>>();
        Ok(GpuBatchState {
            max_ctx,
            residual: zeros_f32(BATCH * hidden_size)?,
            normed: zeros_f32(BATCH * hidden_size)?,
            qkv: zeros_f32(BATCH * model.layers[0].qkv.rows)?,
            attn: zeros_f32(BATCH * hidden_size)?,
            gate_up: zeros_f32(BATCH * 2 * cfg.intermediate_size)?,
            activated: zeros_f32(BATCH * cfg.intermediate_size)?,
            logits: zeros_f32(BATCH * cfg.vocab_size)?,
            k_cache: cache_layers()?,
            v_cache: cache_layers()?,
            rope_table: DeviceBuffer::from_host(stream, &rope_table(max_ctx, cfg.head_dim(), cfg.rope_theta))?,
            partial_max: zeros_f32(partial_states)?,
            partial_sum: zeros_f32(partial_states)?,
            partial_output: zeros_f32(partial_states * cfg.head_dim())?,
            token_and_position: zeros_u32(BATCH * 2)?,
            position_limit: zeros_u32(BATCH)?,
            done: DeviceBuffer::from_host(stream, &vec![1u32; BATCH])?, // empty rows start done
            token_history: zeros_u32(BATCH * max_ctx)?,
            position_offset: 0,
        })
    }
}

fn launch_skinny(kernels: &Kernels, stream: &CudaStream, model: &GpuModel, matrix: &GpuMatrix, input: &DeviceBuffer<f32>,
                 bias: &DeviceBuffer<f32>, accumulate: bool, output: &mut DeviceBuffer<f32>) -> Result<()> {
    let warps_per_block = GEMV_BLOCK_THREADS as usize / WARP_SIZE;
    let launch_config = launch_blocks(matrix.rows.div_ceil(warps_per_block), GEMV_BLOCK_THREADS, 0);
    // SAFETY: one warp per output feature; input [BATCH, cols], output [BATCH, rows]; matrix inside the arena.
    unsafe {
        kernels.batch.gemm_skinny_simt(stream, launch_config, input, &model.arena, matrix.offset, matrix.rows as u32, matrix.cols as u32,
                                       bias, accumulate as u32, output)?;
    }
    Ok(())
}

pub struct BatchEndTokens {
    pub first: u32,
    pub second: u32,
}

impl GpuModel {
    /// Puts a prompt into batch row `batch_row`: all layers via prefill_layers into the row's cache region,
    /// last residual row copied into batch.residual. Logits come later from `enqueue_batch_logits`.
    pub fn prefill_batch_row(&self, kernels: &Kernels, stream: &CudaStream, batch: &mut GpuBatchState, scratch: &mut PrefillScratch,
                             batch_row: usize, token_ids: &[u32], max_new_tokens: usize) -> Result<()> {
        let token_rows = token_ids.len();
        let kv_width = self.cfg.num_key_value_heads * self.cfg.head_dim();
        let position_limit = token_rows + max_new_tokens;
        if position_limit + batch.position_offset > batch.max_ctx {
            return Err(Error::OutOfBounds(format!("row {batch_row}: {position_limit} positions > max context {}", batch.max_ctx)));
        }
        self.prefill_layers(kernels, stream, scratch, token_ids, 0, batch.position_offset, &batch.rope_table,
                            &mut batch.k_cache, &mut batch.v_cache, batch_row * batch.max_ctx * kv_width, batch.max_ctx)?;
        let hidden_size = self.cfg.hidden_size;
        // SAFETY: one thread per column; source row token_rows - 1 and destination row batch_row exist.
        unsafe {
            kernels.prefill.copy_row(stream, launch_per_element(hidden_size, 256), &scratch.residual, (token_rows - 1) as u32,
                                     batch_row as u32, hidden_size as u32, &mut batch.residual)?;
        }
        // per-row control words: small host writes, outside any graph
        let mut token_and_position = batch.token_and_position.to_host_vec(stream)?;
        token_and_position[batch_row * 2] = token_ids[token_rows - 1];
        token_and_position[batch_row * 2 + 1] = token_rows as u32;
        batch.token_and_position.copy_from_host(stream, &token_and_position)?;
        let mut limits = batch.position_limit.to_host_vec(stream)?;
        limits[batch_row] = position_limit as u32;
        batch.position_limit.copy_from_host(stream, &limits)?;
        let mut done = batch.done.to_host_vec(stream)?;
        done[batch_row] = 0;
        batch.done.copy_from_host(stream, &done)?;
        Ok(())
    }

    /// Final norm + logits for all rows from batch.residual. Runs once after the prompts, then inside every step.
    pub fn enqueue_batch_logits(&self, kernels: &Kernels, stream: &CudaStream, batch: &mut GpuBatchState) -> Result<()> {
        // SAFETY: one block per batch row.
        unsafe { kernels.reduce.rmsnorm(stream, launch_blocks(BATCH, 256, 0), &batch.residual, &self.final_norm, self.cfg.rms_norm_eps, &mut batch.normed)? };
        launch_skinny(kernels, stream, self, &self.token_embeddings, &batch.normed, &self.no_bias, false, &mut batch.logits)
    }

    /// One decode step for all rows: sample, forward, advance. Device memory only: capturable.
    pub fn enqueue_batch_step(&self, kernels: &Kernels, stream: &CudaStream, batch: &mut GpuBatchState, end_tokens: &BatchEndTokens) -> Result<()> {
        let cfg = &self.cfg;
        let hidden_size = cfg.hidden_size;
        let (num_q_heads, num_kv_heads) = (cfg.num_attention_heads, cfg.num_key_value_heads);
        let rows_config = launch_blocks(BATCH, 256, 0);
        let max_chunks = batch.max_ctx.div_ceil(ATTENTION_CHUNK);

        // SAFETY (every launch): grids are BATCH x the single-stream grid; every buffer is [BATCH, ...].
        unsafe {
            kernels.batch.argmax_batch(stream, launch_blocks(BATCH, 1024, 0), &batch.logits, cfg.vocab_size as u32, &mut batch.token_and_position)?;
            kernels.prefill.embed_rows(stream, launch_per_element(BATCH * hidden_size, 256), &self.arena, self.token_embeddings.offset,
                &batch.token_and_position, 2, BATCH as u32, hidden_size as u32, &mut batch.residual)?;
        }
        for (layer_index, layer) in self.layers.iter().enumerate() {
            unsafe { kernels.reduce.rmsnorm(stream, rows_config, &batch.residual, &layer.attn_norm, cfg.rms_norm_eps, &mut batch.normed)? };
            launch_skinny(kernels, stream, self, &layer.qkv, &batch.normed, &layer.qkv_bias, false, &mut batch.qkv)?;
            unsafe {
                kernels.batch.rope_kv_batch(stream, launch_per_element(BATCH * layer.qkv.rows / 2, 256), &batch.rope_table, &batch.token_and_position,
                    batch.position_offset as u32, num_q_heads as u32, num_kv_heads as u32, batch.max_ctx as u32,
                    &mut batch.qkv, &mut batch.k_cache[layer_index], &mut batch.v_cache[layer_index])?;
                let partial_config = LaunchConfig { grid_dim: (max_chunks as u32, num_kv_heads as u32, BATCH as u32), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                kernels.batch.attention_partial_batch::<ATTENTION_CHUNK>(stream, partial_config, &batch.qkv, &batch.k_cache[layer_index],
                    &batch.v_cache[layer_index], &batch.token_and_position, num_kv_heads as u32, batch.max_ctx as u32,
                    &mut batch.partial_max, &mut batch.partial_sum, &mut batch.partial_output)?;
                let combine_config = LaunchConfig { grid_dim: (num_q_heads as u32, BATCH as u32, 1), block_dim: (HEAD_DIM as u32, 1, 1), shared_mem_bytes: 0 };
                kernels.batch.attention_combine_batch(stream, combine_config, &batch.partial_max, &batch.partial_sum, &batch.partial_output,
                    &batch.token_and_position, max_chunks as u32, ATTENTION_CHUNK as u32, &mut batch.attn)?;
            }
            launch_skinny(kernels, stream, self, &layer.o, &batch.attn, &self.no_bias, true, &mut batch.residual)?;
            unsafe { kernels.reduce.rmsnorm(stream, rows_config, &batch.residual, &layer.mlp_norm, cfg.rms_norm_eps, &mut batch.normed)? };
            launch_skinny(kernels, stream, self, &layer.gate_up, &batch.normed, &self.no_bias, false, &mut batch.gate_up)?;
            unsafe { kernels.elementwise.silu_mul(stream, launch_per_element(BATCH * cfg.intermediate_size, 256), &batch.gate_up, &mut batch.activated)? };
            launch_skinny(kernels, stream, self, &layer.down, &batch.activated, &self.no_bias, true, &mut batch.residual)?;
        }
        self.enqueue_batch_logits(kernels, stream, batch)?;
        // SAFETY: one thread per row.
        unsafe {
            kernels.batch.advance_batch(stream, launch_blocks(1, BATCH as u32, 0), end_tokens.first, end_tokens.second, batch.max_ctx as u32,
                &batch.position_limit, &mut batch.token_and_position, &mut batch.done, &mut batch.token_history)?;
        }
        Ok(())
    }
}
```

- Same kernel list as unfused single-stream decode, every GEMV replaced by `gemm_skinny_simt`. The interleaved `silu_mul` from 10.10 is a flat loop, so `[BATCH, intermediate]` needs no new kernel.
- `rmsnorm` from 10.5 was one block per row from the start: grid = BATCH and it is batched.
- `prefill_batch_row` round-trips 3 small control buffers per row. Fine at batch setup; continuous batching (refilling done rows mid-run) would want one kernel that writes a row's control words.

Code (`src/gpu/graph.rs` refactor, draft: one capture type, two wrappers)

```rust
/// Owns a captured, instantiated graph. Knows nothing about the state it points into:
/// the wrappers below borrow that state for the graph's whole life.
pub struct CapturedGraph {
    graph: sys::CUgraph,
    graph_exec: sys::CUgraphExec,
}

impl CapturedGraph {
    pub fn capture(stream: &CudaStream, enqueue: impl FnOnce() -> Result<()>) -> Result<Self> {
        let raw_stream = stream.cu_stream();
        // SAFETY: as in 10.9.
        check(unsafe { sys::cuStreamBeginCapture_v2(raw_stream, sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) }, "cuStreamBeginCapture")?;
        let enqueue_result = enqueue();
        let mut graph = ptr::null_mut();
        let end_result = check(unsafe { sys::cuStreamEndCapture(raw_stream, &mut graph) }, "cuStreamEndCapture");
        enqueue_result?;
        end_result?;
        let mut graph_exec = ptr::null_mut();
        check(unsafe { sys::cuGraphInstantiateWithFlags(&mut graph_exec, graph, 0) }, "cuGraphInstantiate")?;
        Ok(CapturedGraph { graph, graph_exec })
    }

    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        // SAFETY: graph_exec is live; the owning wrapper keeps every buffer it points into borrowed.
        check(unsafe { sys::cuGraphLaunch(self.graph_exec, stream.cu_stream()) }, "cuGraphLaunch")
    }
}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        // SAFETY: created once in `capture`, destroyed once here, exec first.
        unsafe {
            sys::cuGraphExecDestroy(self.graph_exec);
            sys::cuGraphDestroy(self.graph);
        }
    }
}

// TokenGraph (10.9) becomes { captured: CapturedGraph, state: &'state mut GpuState }; its public API is unchanged.

pub struct BatchGraph<'state> {
    captured: CapturedGraph,
    batch: &'state mut GpuBatchState,
}

impl<'state> BatchGraph<'state> {
    pub fn capture(stream: &CudaStream, batch: &'state mut GpuBatchState, enqueue: impl FnOnce(&mut GpuBatchState) -> Result<()>) -> Result<Self> {
        let captured = CapturedGraph::capture(stream, || enqueue(batch))?;
        Ok(BatchGraph { captured, batch })
    }

    /// Enqueues one step. No host sync.
    pub fn step(&mut self, stream: &CudaStream) -> Result<()> {
        self.captured.launch(stream)
    }

    /// 128 bytes down: true when every row is done.
    pub fn all_done(&mut self, stream: &CudaStream) -> Result<bool> {
        Ok(self.batch.done.to_host_vec(stream)?.iter().all(|flag| *flag != 0))
    }

    /// The generated tokens of `batch_row`: history from `prompt_length` up to (excluding) the first unwritten slot.
    pub fn generated_tokens(&mut self, stream: &CudaStream, batch_row: usize, prompt_length: usize) -> Result<Vec<u32>> {
        let history = self.batch.token_history.to_host_vec(stream)?;
        let positions = self.batch.token_and_position.to_host_vec(stream)?;
        let last_position = positions[batch_row * 2 + 1] as usize;
        let row_start = batch_row * self.batch.max_ctx;
        Ok(history[row_start + prompt_length..=row_start + last_position].to_vec())
    }
}
```

- `one graph per batch size` from What to do collapses to one graph: the batch size is fixed at `BATCH` and empty rows start done.

Code (`tests/gpu_model.rs` addition, draft)

```rust
use loader::gpu::graph::BatchGraph;
use loader::gpu::model::{BatchEndTokens, GpuBatchState};

#[test]
fn batch_matches_single_stream() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let tokenizer = Tokenizer::from_file(model_dir().join("tokenizer.json")).map_err(|error| error.to_string())?;
    let end_tokens = BatchEndTokens { first: tokenizer.token_to_id("<|im_end|>").unwrap(), second: tokenizer.token_to_id("<|endoftext|>").unwrap() };
    let max_new_tokens = 16;
    let prompts: Vec<Vec<u32>> = (0..32)
        .map(|index| format!("<|im_start|>user\nWhat is {index} + {}?<|im_end|>\n<|im_start|>assistant\n", 7 * index))
        .map(|prompt| tokenizer.encode(prompt, false).map(|encoding| encoding.get_ids().to_vec()))
        .collect::<Result<_, _>>()
        .map_err(|error| error.to_string())?;
    let mut scratch = PrefillScratch::new(&model, MAX_CTX, &stream)?;

    // single stream, one prompt at a time
    let mut want = Vec::with_capacity(prompts.len());
    for prompt in &prompts {
        let mut state = GpuState::new(&model, MAX_CTX, &stream)?;
        model.prefill(&kernels, &stream, &mut state, &mut scratch, prompt)?;
        let mut sampler = Sampler::new(0);
        sampler.temperature = 0.0;
        let mut generated = Vec::new();
        for _ in 0..max_new_tokens {
            let next_token_id = sampler.sample(&mut state.logits.to_host_vec(&stream)?);
            generated.push(next_token_id);
            if next_token_id == end_tokens.first || next_token_id == end_tokens.second {
                break;
            }
            model.forward(&kernels, &stream, &mut state, next_token_id)?;
        }
        want.push(generated);
    }

    // batch: all 32 rows together
    let mut batch = GpuBatchState::new(&model, MAX_CTX, &stream)?;
    for batch_row in 0..prompts.len() {
        model.prefill_batch_row(&kernels, &stream, &mut batch, &mut scratch, batch_row, &prompts[batch_row], max_new_tokens)?;
    }
    model.enqueue_batch_logits(&kernels, &stream, &mut batch)?;
    let mut graph = BatchGraph::capture(&stream, &mut batch, |batch| model.enqueue_batch_step(&kernels, &stream, batch, &end_tokens))?;
    for _ in 0..max_new_tokens {
        graph.step(&stream)?;
    }
    assert!(graph.all_done(&stream)?);
    for batch_row in 0..prompts.len() {
        let got = graph.generated_tokens(&stream, batch_row, prompts[batch_row].len())?;
        assert_eq!(got, want[batch_row], "batch row {batch_row}");
    }
    Ok(())
}
```

- The single-stream side samples on the host from `forward` logits (GEMV + f32), the batch from skinny-GEMM logits. Different sum order: a row that differs late with a tiny top-2 gap is a near tie, not a bug.

Code (`src/bin/gpu_bench.rs` addition, draft: skinny GEMM table at M = 32)

```rust
    let batch_input = DeviceBuffer::from_host(&stream, &vec![1.0f32; 32 * cfg.intermediate_size])?;
    let batch_input_bits = DeviceBuffer::from_host(&stream, &vec![BF16_ONE; 32 * cfg.intermediate_size])?;
    for (shape_name, rows, cols) in shapes {
        let matrix_bytes = rows * cols * 2;
        let copy_count = ROTATION_BYTES.div_ceil(matrix_bytes).max(1);
        let weight_copies = (0..copy_count).map(|_| DeviceBuffer::from_host(&stream, &vec![BF16_ONE; rows * cols])).collect::<Result<Vec<_>, _>>()?;
        let mut output = DeviceBuffer::<f32>::zeroed(&stream, 32 * rows)?;
        let mut call_index = 0;
        let simt = time_kernel(&stream, 20, || {
            let weight = &weight_copies[call_index % copy_count];
            call_index += 1;
            // SAFETY: one warp per output feature; buffers sized [32, cols] and [32, rows].
            unsafe { kernels.batch.gemm_skinny_simt(stream.as_ref(), launch_blocks(rows.div_ceil(8), 256, 0), &batch_input, weight, 0, rows as u32, cols as u32, &no_bias, 0, &mut output)? };
            Ok::<(), BoxError>(())
        })?;
        print_row(&format!("skinny_simt {shape_name} M=32"), &simt, matrix_bytes, copy_gigabytes_per_second);
        let mma = time_kernel(&stream, 20, || {
            let weight = &weight_copies[call_index % copy_count];
            call_index += 1;
            // SAFETY: one warp per 8 output features.
            unsafe { kernels.batch.gemm_skinny_mma(stream.as_ref(), launch_blocks(rows.div_ceil(64), 256, 0), &batch_input_bits, weight, 0, rows as u32, cols as u32, &no_bias, 0, &mut output)? };
            Ok::<(), BoxError>(())
        })?;
        print_row(&format!("skinny_mma {shape_name} M=32"), &mma, matrix_bytes, copy_gigabytes_per_second);
    }
```

- Target: the same GB/s as the M = 1 `linear` row of the same shape. Then 32 rows cost what one row cost.

Watch out

- Batched vs single-stream: same output per row needs the same sum order. Tensor-core and SIMT paths differ. Either run batch 1 through the batched kernel (M padded) or accept tolerance. Measure the cost of padding.
- Stop per row (EOS, budget) on device. Host polls the done mask.

Future hook: one virtual slot buffer per batch row (ROADMAP decision 18).

Rust design

- `GpuBatchState` is separate from `GpuState`. Single-stream chat stays simple.

Break it

- In `gemm_skinny_simt`, turn the `if let` back into `let ... else { return }` and pass a misaligned `weight_offset`. Expect: a hang. Some threads skip the barrier the rest are waiting at.
- In `advance_batch`, advance the position even for done rows. Expect: done rows walk past `position_limit`; with enough steps their history and cache writes leave their region and `memcheck` reports it.
- Start empty rows with `done = 0`. Expect: `all_done` never turns true; empty rows decode garbage from token 0.

Check yourself

- Why does a 32-row step take about as long as a 1-row step?
AnswerThe step reads the same ~1 GB of weights either way. 32x the FLOPs is still below the ridge point, so bandwidth sets the time.
- Option B (tensor cores) needs BF16 inputs; option A does not. Why does that decide which one `enqueue_batch_step` uses?
AnswerOption A keeps the f32 activations of single-stream decode, so batched rows stay close to `forward`. Option B would need BF16 copies of every GEMM input, with prefill-like drift.

Done when

- [ ] Scoreboard: `bench-batch32` row recorded.
- [ ] 32 different prompts, greedy: batched outputs = single-stream outputs.
- [ ] Decode tok/s at batch 32. GB/s per step. % of cuBLASLt at M = 32.
- [ ] Eval-shaped run timed: 32 items, prefill + 512 decode tokens.

## Step 10.13: Profile and numbers

Why

- Know where time goes. One table, refreshed after every change.

Files

- Update: this step (results tables), `src/bin/gpu_bench.rs` (end-to-end rows), GUIDE.md Step 11 (final tok/s).

What to do

1. Nsight Compute per kernel: DRAM throughput, achieved occupancy, warp stall reasons, roofline. `ncu --set full` on one token.
2. Nsight Systems: timeline, gaps between kernels, host activity.
3. Table per kernel: µs, GB/s, % of copy bandwidth, % of cuBLASLt (GEMM shapes).
4. Table per run: tok/s batch 1, tok/s batch 32, prefill tok/s at 512.
5. `compute-sanitizer` `memcheck` and `racecheck` on every kernel once more.

Code (`src/bin/gpu_bench.rs` addition, draft: end-to-end rows)

```rust
use std::time::Instant;
use loader::gpu::graph::{BatchGraph, TokenGraph};
use loader::gpu::model::{BatchEndTokens, GpuBatchState, GpuState, PrefillScratch, SampleSettings, enqueue_sample};
use loader::gpu::weights::GpuModel;
use loader::scoreboard::append_score;

    // --- end to end: needs the real model ---
    let model = GpuModel::upload(&model_dir, &stream)?;
    let max_ctx = 2048;
    let mut scratch = PrefillScratch::new(&model, max_ctx, &stream)?;
    let prompt: Vec<u32> = (0..512).map(|index| 1000 + (index % 5000) as u32).collect(); // token ids only matter for shape

    // prefill tok/s at 128, 512, 2048 - 1 rows
    for prompt_rows in [128usize, 512, 2047] {
        let mut state = GpuState::new(&model, max_ctx, &stream)?;
        let token_ids: Vec<u32> = (0..prompt_rows).map(|index| prompt[index % prompt.len()]).collect();
        model.prefill(&kernels, &stream, &mut state, &mut scratch, &token_ids)?; // warm-up
        stream.synchronize()?;
        let started = Instant::now();
        state.position = 0;
        model.prefill(&kernels, &stream, &mut state, &mut scratch, &token_ids)?;
        stream.synchronize()?;
        let seconds = started.elapsed().as_secs_f32();
        println!("prefill {prompt_rows:>5} rows: {:>8.1} ms, {:>8.0} tok/s", seconds * 1e3, prompt_rows as f32 / seconds);
    }

    // decode tok/s, batch 1, graph replay
    {
        let mut state = GpuState::new(&model, max_ctx, &stream)?;
        model.prefill(&kernels, &stream, &mut state, &mut scratch, &prompt[..128])?;
        let settings = SampleSettings { temperature: 0.0, top_p: 1.0, seed: 0 };
        let mut graph = TokenGraph::capture(&stream, &mut state, |state| {
            enqueue_sample(&kernels, &stream, state, &settings)?;
            model.enqueue_token(&kernels, &stream, state)
        })?;
        let decode_tokens = 512;
        graph.replay(&stream)?; // warm-up
        let started = Instant::now();
        for _ in 0..decode_tokens {
            graph.replay(&stream)?; // includes the 4-byte copy back, as in chat
        }
        let seconds = started.elapsed().as_secs_f32();
        let tokens_per_second = decode_tokens as f32 / seconds;
        let ceiling = 1e6 / (weight_bytes as f32 / (DRAM_GIGABYTES_PER_SECOND * 1e3));
        println!("decode batch 1: {tokens_per_second:>8.1} tok/s = {:.0}% of the {ceiling:.0} tok/s ceiling", 100.0 * tokens_per_second / ceiling);
    }

    // decode tok/s, batch 32
    {
        let mut batch = GpuBatchState::new(&model, max_ctx, &stream)?;
        let decode_steps = 256;
        for batch_row in 0..32 {
            model.prefill_batch_row(&kernels, &stream, &mut batch, &mut scratch, batch_row, &prompt[..128], decode_steps + 8)?;
        }
        model.enqueue_batch_logits(&kernels, &stream, &mut batch)?;
        let end_tokens = BatchEndTokens { first: u32::MAX, second: u32::MAX }; // never stop: steady-state timing
        let mut graph = BatchGraph::capture(&stream, &mut batch, |batch| model.enqueue_batch_step(&kernels, &stream, batch, &end_tokens))?;
        graph.step(&stream)?;
        stream.synchronize()?;
        let started = Instant::now();
        for _ in 0..decode_steps {
            graph.step(&stream)?;
        }
        stream.synchronize()?;
        let seconds = started.elapsed().as_secs_f32();
        let tokens_per_second = 32.0 * decode_steps as f32 / seconds;
        println!("decode batch 32: {:>8.1} steps/s, {tokens_per_second:>8.0} tok/s", decode_steps as f32 / seconds);
        append_score("bench-batch32", tokens_per_second)?;
    }
```

- Wall-clock `Instant`, not events: end to end includes host work (graph launch, the 4-byte copy). That is the number a user sees.
- `weight_bytes` and `DRAM_GIGABYTES_PER_SECOND` come from the top of `gpu_bench` (10.2).

Code (shell, draft: profiling and sanitizer runs)

```bash
# build once with symbols for source view
cargo oxide build --release --features gpu

# Nsight Systems: timeline of one chat-like run (kernel gaps, host activity, graph launches)
nsys profile --trace=cuda,nvtx --output=profiles/decode \
  target/release/gpu_bench ../models/qwen2.5-0.5b-instruct

# Nsight Compute: full metrics for the kernels of one decode token.
# --launch-skip skips the warm-up launches; --launch-count covers one token (~150 kernels after 10.10).
ncu --set full --launch-skip 2000 --launch-count 150 --export profiles/token \
  target/release/gpu_bench ../models/qwen2.5-0.5b-instruct
# only the GEMV family, DRAM throughput and stall reasons:
ncu --kernel-name regex:"linear|norm_gate_up_silu|norm_logits|linear_residual" \
  --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__average_warp_latency_issue_stalled_long_scoreboard,sm__warps_active.avg.pct_of_peak_sustained_active \
  target/release/gpu_bench ../models/qwen2.5-0.5b-instruct

# correctness sweeps over the test binaries
compute-sanitizer --tool memcheck  cargo oxide test --release --features gpu
compute-sanitizer --tool racecheck cargo oxide test --release --features gpu --test gpu_ops
compute-sanitizer --tool synccheck cargo oxide test --release --features gpu --test gpu_ops
```

- `ncu` replays each kernel many times for its counters: one token takes minutes. Narrow with `--kernel-name` and `--launch-count`.
- If `compute-sanitizer` does not follow `cargo oxide test` into the test binary, run it on the binary under `target/release/deps/` directly.

Results (RTX 3070, 2026-11-03; nsys `--cuda-graph-trace=node` over `gpu_bench`, per-graph table from
`profiles/kernel_table.py`; copy = 342 GB/s; % cuBLASLt = cuBLASLt time / ours at the same M, from `gemm_baseline`)


| kernel                      | shape                   | µs     | GB/s        | % copy | % cuBLASLt |
| --------------------------- | ----------------------- | ------ | ----------- | ------ | ---------- |
| `norm_logits`               | logits, M = 1           | 718.6  | 379         | 111    | 106        |
| `norm_qkv_rope_kv`          | qkv, M = 1              | 9.8    | 211         | 62     | 93         |
| `norm_gate_up_silu`         | gate_up, M = 1          | 56.6   | 308         | 90     | 81         |
| `linear_residual`           | o + down per layer      | 35.9   | 287         | 84     | 82         |
| `attention_partial`+combine | ctx 128..640, batch 1   | 18.3   |             |        |            |
| `attention_partial`         | ctx 128..640, batch 32  | 52     | 119 (KV)    | 35     |            |
| `gemm_mma`                  | gate_up M = 512         | 253    | 35.3 TFLOPS |        | 109        |
| cuBLASLt (batch path)       | gate_up M = 32          | 60.3   | 289         | 84     | 100        |
| cuBLASLt (batch path)       | all GEMMs, 1 step       | 3642   | 271         | 79     | 100        |

Replaced on the way: `linear` (fused into the three `norm_*` kernels in 10.10) and `gemm_skinny_simt`
(cuBLASLt at M = 32 instead, per the research-first rule).


| run                                       | number                              |
| ----------------------------------------- | ----------------------------------- |
| decode tok/s, batch 1                     | 260 (57% of the 453 ceiling)        |
| decode tok/s, batch 32                    | 5880 (5.44 ms/step)                 |
| eval: 32 x (128 prompt + 512 new)         | 3.19 s, 5141 new tok/s              |
| prefill tok/s, 512 rows                   | 24.7k                               |
| launches per token                        | 148 batch 1, 269 per batch-32 step  |

Top 3 by time:
- Batch 1 (3.67 ms GPU per token): `norm_gate_up_silu` 37% at 90% of copy, `linear_residual` 23% at 84%,
  `norm_logits` 20% at 111%. All near speed of light: only fewer bytes would help.
- Batch 32 (5.44 ms per step, no host gaps): cuBLASLt GEMMs 67% at 79% of copy, `attention_partial` 23% at 35%
  of copy (the one kernel with headroom: 7 q heads per block, most blocks of the fixed grid exit at once),
  `rmsnorm_rows_bf16` 3%.

Sanitizers: `memcheck` 0 errors over `tests/gpu_model.rs` (prefill, batch).


Watch out

- Profiler serializes kernels and adds overhead. Per-kernel metrics only, not end-to-end tok/s.
- Clock locking (`nvidia-smi -lgc`) needs root. Else report median of runs.

Break it

- Run `ncu` without `--launch-skip`. Expect: you profile warm-up and module-load launches instead of a steady-state token.
- Time the end-to-end decode loop under `ncu`. Expect: tok/s collapses. The profiler serializes and replays every kernel; only per-kernel metrics mean anything there.

Check yourself

- A kernel runs at 95% of DRAM peak and is still in your top 3 by time. What now?
AnswerIt is at its speed of light; tuning its code cannot help. Only moving fewer bytes does: fuse it with a neighbour, skip work, or batch more rows per weight read.

Done when

- [ ] `scoreboard` printed and pasted next to the tables.
- [ ] Both tables filled.
- [ ] Top 3 kernels by time, each with % of speed of light.
- [ ] GUIDE.md Step 11 tok/s updated.

## Step 10.14 (optional): Persistent megakernel

Why

- Only if 10.13 shows kernel ramp-up and tails above ~10% of token time.
- ~146 kernels x ~2 µs of tail = ~0.3 ms of a 2.2 ms token.

Files

- Update: `src/gpu/kernels/mod.rs` (`megakernel` module), `src/gpu/model.rs` (`forward_persistent`, instruction list built once), `tests/gpu_model.rs`.

What to do

1. `model.rs`: build the instruction list per block on the host once: (op, layer, row range).
2. `kernels.rs`: one kernel, grid sized to stay resident (46 SMs x blocks per SM), lives for a whole token. Block takes its next instruction, waits on dependency counters in global memory, runs, signals.
3. The win: start weight loads for the next instruction before the previous one finishes.
4. Compare with `forward` (10.10) on greedy text and tok/s.

Hardware map

- One block per SM for the whole token. Shared memory reused across instructions, managed by hand.

```text
one block across two stages:

separate kernels:  [ stage s-1 ][ launch gap ][ load W from DRAM ... compute ]
megakernel:        [ stage s-1 ][ prefetch W -> L2 ... wait counter ][ compute, W hits L2 ]
                                  ^ DRAM already busy while the slowest block of s-1 finishes

stage with fewer instructions than blocks (attention: 14 of 46):
  blocks 0 .. 13   attention
  blocks 14 .. 45  prefetch their o_proj rows, then wait
```

Rust to GPU

- Dependency counters: `cuda_device::atomic` with acquire/release at GPU scope.
- Grid-wide sync: `cooperative_groups` (example `coop_groups_demo`). All `unsafe` with contracts.

Design (one token = one launch):

- Stages = the kernels of 10.10 in order: embed, then per layer `norm_qkv_rope_kv`, attention, o_proj + residual, `norm_gate_up_silu`, down + residual, then `norm_logits`. 1 + 24 x 5 + 1 = 122 stages.
- Each stage is split into at most `grid_blocks` instructions (a row range, pair range or q head range). Block b runs instructions b, b + grid, b + 2 x grid, ...: one per stage, in stage order.
- Before running an instruction of stage s, the block waits until `counter[s - 1]` = number of instructions in stage s - 1. After it, `counter[s] += 1`. Stage s - 1 done implies every earlier stage done (each of its instructions waited for s - 2), so one counter per stage is a full dependency.
- The win: while waiting, the block issues L2 prefetches for its own instruction's weights. Weights do not depend on activations, so the next stage's DRAM traffic starts during the previous stage's tail. Idle blocks during attention (14 instructions, 46 blocks) prefetch o_proj.
- No deadlock: a block only waits on earlier stages, and every block is resident (grid = SM count, one block per SM).

Code (`src/gpu/kernels/device.rs` additions, draft: types shared by host and device)

```rust
pub const OP_EMBED: u32 = 0;
pub const OP_NORM_QKV_ROPE_KV: u32 = 1;
pub const OP_ATTENTION: u32 = 2;
pub const OP_O_PROJ_RESIDUAL: u32 = 3;
pub const OP_NORM_GATE_UP_SILU: u32 = 4;
pub const OP_DOWN_RESIDUAL: u32 = 5;
pub const OP_NORM_LOGITS: u32 = 6;

/// One unit of work: an op over items first..first + count (pairs, q heads or rows).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Instruction {
    pub opcode: u32,
    pub layer: u32,
    pub first: u32,
    pub count: u32,
    pub stage: u32,
    pub wait_count: u32,         // instructions in stage - 1 (0 for stage 0)
    pub prefetch_offset: u64,    // arena element offset of the weights this instruction reads first
    pub prefetch_elements: u32,  // capped so all blocks together stay under the 4 MB L2
    pub padding: u32,
}

/// Device addresses of one layer's per-layer buffers and matrix offsets.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LayerTable {
    pub attn_norm: *const f32,
    pub qkv_bias: *const f32,
    pub mlp_norm: *const f32,
    pub k_cache: *mut u16,
    pub v_cache: *mut u16,
    pub qkv_offset: u64,
    pub o_offset: u64,
    pub gate_up_offset: u64,
    pub down_offset: u64,
}

/// Everything else the megakernel touches: raw device addresses of GpuModel / GpuState buffers, plus shapes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MegaArgs {
    pub arena: *const u16,
    pub residual: *mut f32,
    pub qkv: *mut f32,
    pub attn: *mut f32,
    pub activated: *mut f32,
    pub logits: *mut f32,
    pub rope_table: *const f32,
    pub token_and_position: *const u32,
    pub final_norm: *const f32,
    pub embed_offset: u64,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub vocab_size: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub position_offset: u32,
    pub eps: f32,
    pub padding: u32,
}
```

- Raw pointers instead of slices: one kernel touches ~20 buffers, and a struct of addresses is the one thing every op can take. All dereferences are `unsafe` with the contract "the plan was built for this model and state" (checked on the host).

Code (`src/gpu/kernels/mod.rs`, `megakernel` module, draft)

```rust
    pub mod megakernel {
        use core::slice;
        use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
        use cuda_device::convert::{bf16_to_f32, f32_to_bf16_rne};
        use cuda_device::vector::U16x8;
        use cuda_device::{DisjointSlice, DynamicSharedArray, SharedArray, kernel, ptx_asm, thread, warp};
        use crate::gpu::kernels::device::*;
        use super::attention::{GROUP_SIZE, HEAD_DIM};
        use super::sample::POSITION_SLOT;

        /// Pulls weight lines into L2 while the block waits. One 128 B line per thread per step.
        ///
        /// # Safety
        /// The range lies inside the arena.
        #[inline(always)]
        unsafe fn prefetch_l2(arena: *const u16, element_offset: u64, element_count: u32) {
            let start = unsafe { arena.add(element_offset as usize) } as u64;
            let byte_count = element_count as u64 * 2;
            let mut line = thread::threadIdx_x() as u64 * 128;
            while line < byte_count {
                let address = start + line;
                unsafe { ptx_asm!("prefetch.global.L2 [%0];", in("l") address) };
                line += thread::blockDim_x() as u64 * 128;
            }
        }

        /// Row-major [rows, cols] BF16 matrix at `offset` in the arena, viewed as 16-byte vectors.
        ///
        /// # Safety
        /// The matrix lies inside the arena and starts 16 B aligned (arena layout, 10.3).
        #[inline(always)]
        unsafe fn matrix_vectors<'arena>(args: &MegaArgs, offset: u64, rows: usize, cols: usize) -> &'arena [U16x8] {
            unsafe { slice::from_raw_parts(args.arena.add(offset as usize) as *const U16x8, rows * cols / 8) }
        }

        #[inline(always)]
        fn warp_index_and_count() -> (usize, usize) {
            (thread::threadIdx_x() as usize / WARP_SIZE, thread::blockDim_x() as usize / WARP_SIZE)
        }

        unsafe fn op_embed(args: &MegaArgs) {
            let hidden_size = args.hidden_size as usize;
            let token_id = unsafe { *args.token_and_position } as usize;
            let mut col = thread::threadIdx_x() as usize;
            while col < hidden_size {
                unsafe { *args.residual.add(col) = bf16_to_f32(*args.arena.add(args.embed_offset as usize + token_id * hidden_size + col)) };
                col += thread::blockDim_x() as usize;
            }
        }

        /// `norm_qkv_rope_kv` (10.10) over pairs first..first + count; warps stride the pairs.
        unsafe fn op_norm_qkv_rope_kv(args: &MegaArgs, layer: &LayerTable, partials: *mut f32, first: usize, count: usize) {
            let hidden_size = args.hidden_size as usize;
            let residual = unsafe { slice::from_raw_parts(args.residual as *const f32, hidden_size) };
            let attn_norm = unsafe { slice::from_raw_parts(layer.attn_norm, hidden_size) };
            let shared_input = unsafe { norm_into_shared(residual, attn_norm, args.eps, partials) };
            let (num_q_heads, num_kv_heads) = (args.num_q_heads as usize, args.num_kv_heads as usize);
            let rotated_heads = num_q_heads + num_kv_heads;
            let qkv_rows = (num_q_heads + 2 * num_kv_heads) * HEAD_DIM;
            let weight_vectors = unsafe { matrix_vectors(args, layer.qkv_offset, qkv_rows, hidden_size) };
            let vectors_per_row = hidden_size / 8;
            let half = HEAD_DIM / 2;
            let pos = unsafe { *args.token_and_position.add(POSITION_SLOT) } as usize;
            let (warp_index, warp_count) = warp_index_and_count();

            let mut pair_index = first + warp_index;
            while pair_index < first + count {
                let (head, pair_in_head) = (pair_index / half, pair_index % half);
                let first_row = head * HEAD_DIM + pair_in_head;
                let second_row = first_row + half;
                let row_vectors = |row: usize| &weight_vectors[row * vectors_per_row..(row + 1) * vectors_per_row];
                let first_sum = warp_sum(unsafe { lane_dot_from_shared(row_vectors(first_row), shared_input) }) + unsafe { *layer.qkv_bias.add(first_row) };
                let second_sum = warp_sum(unsafe { lane_dot_from_shared(row_vectors(second_row), shared_input) }) + unsafe { *layer.qkv_bias.add(second_row) };
                if warp::lane_id() == 0 {
                    let (first_value, second_value) = if head < rotated_heads {
                        let table_index = ((pos + args.position_offset as usize) * half + pair_in_head) * 2;
                        unsafe { rope_pair(first_sum, second_sum, *args.rope_table.add(table_index), *args.rope_table.add(table_index + 1)) }
                    } else {
                        (first_sum, second_sum)
                    };
                    unsafe {
                        if head < num_q_heads {
                            *args.qkv.add(first_row) = first_value;
                            *args.qkv.add(second_row) = second_value;
                        } else {
                            let is_k = head < rotated_heads;
                            let kv_head = if is_k { head - num_q_heads } else { head - rotated_heads };
                            let cache = if is_k { layer.k_cache } else { layer.v_cache };
                            let cache_index = pos * num_kv_heads * HEAD_DIM + kv_head * HEAD_DIM + pair_in_head;
                            *cache.add(cache_index) = f32_to_bf16_rne(first_value);
                            *cache.add(cache_index + half) = f32_to_bf16_rne(second_value);
                        }
                    }
                }
                pair_index += warp_count;
            }
        }

        /// Online-softmax attention (10.7 rung 2) for q heads first..first + count, one head at a time,
        /// all warps of the block on one head. Merge state lives in dynamic shared memory.
        unsafe fn op_attention(args: &MegaArgs, layer: &LayerTable, first: usize, count: usize) {
            let kv_width = args.num_kv_heads as usize * HEAD_DIM;
            let pos = unsafe { *args.token_and_position.add(POSITION_SLOT) } as usize;
            let (warp_index, warp_count) = warp_index_and_count();
            let lane = warp::lane_id() as usize;
            let lane_dim = lane * 2;
            let scale = 1.0 / (HEAD_DIM as f32).sqrt();
            let shared: *mut f32 = DynamicSharedArray::<f32, 16>::get();
            let (warp_max, warp_sum_slots, warp_output) = unsafe { (shared, shared.add(MAX_WARPS), shared.add(2 * MAX_WARPS)) };

            for q_head in first..first + count {
                let kv_head_offset = (q_head / GROUP_SIZE) * HEAD_DIM;
                let q_part = unsafe { [*args.qkv.add(q_head * HEAD_DIM + lane_dim) * scale, *args.qkv.add(q_head * HEAD_DIM + lane_dim + 1) * scale] };
                let mut running_max = f32::MIN;
                let mut running_sum = 0.0f32;
                let mut running_output = [0.0f32; 2];
                let mut cached_pos = warp_index;
                while cached_pos <= pos {
                    let row_start = cached_pos * kv_width + kv_head_offset + lane_dim;
                    let (k_part, v_part) = unsafe {
                        ([bf16_to_f32(*layer.k_cache.add(row_start)), bf16_to_f32(*layer.k_cache.add(row_start + 1))],
                         [bf16_to_f32(*layer.v_cache.add(row_start)), bf16_to_f32(*layer.v_cache.add(row_start + 1))])
                    };
                    let score = warp_sum(q_part[0] * k_part[0] + q_part[1] * k_part[1]);
                    let new_max = running_max.max(score);
                    let correction = (running_max - new_max).exp();
                    let weight = (score - new_max).exp();
                    running_output[0] = running_output[0] * correction + weight * v_part[0];
                    running_output[1] = running_output[1] * correction + weight * v_part[1];
                    running_sum = running_sum * correction + weight;
                    running_max = new_max;
                    cached_pos += warp_count;
                }
                unsafe {
                    if lane == 0 {
                        *warp_max.add(warp_index) = running_max;
                        *warp_sum_slots.add(warp_index) = running_sum;
                    }
                    *warp_output.add(warp_index * HEAD_DIM + lane_dim) = running_output[0];
                    *warp_output.add(warp_index * HEAD_DIM + lane_dim + 1) = running_output[1];
                }
                thread::sync_threads();
                if warp_index == 0 {
                    let mut block_max_value = f32::MIN;
                    for other_warp in 0..warp_count {
                        block_max_value = block_max_value.max(unsafe { *warp_max.add(other_warp) });
                    }
                    let mut total_sum = 0.0f32;
                    let mut output = [0.0f32; 2];
                    for other_warp in 0..warp_count {
                        let correction = (unsafe { *warp_max.add(other_warp) } - block_max_value).exp();
                        total_sum += unsafe { *warp_sum_slots.add(other_warp) } * correction;
                        output[0] += unsafe { *warp_output.add(other_warp * HEAD_DIM + lane_dim) } * correction;
                        output[1] += unsafe { *warp_output.add(other_warp * HEAD_DIM + lane_dim + 1) } * correction;
                    }
                    unsafe {
                        *args.attn.add(q_head * HEAD_DIM + lane_dim) = output[0] / total_sum;
                        *args.attn.add(q_head * HEAD_DIM + lane_dim + 1) = output[1] / total_sum;
                    }
                }
                thread::sync_threads(); // shared merge slots reused by the next head
            }
        }

        /// residual[row] += W[row] · input for rows first..first + count (o_proj and down).
        unsafe fn op_linear_residual(args: &MegaArgs, weight_offset: u64, rows: usize, cols: usize, input: *const f32, first: usize, count: usize) {
            let input = unsafe { slice::from_raw_parts(input, cols) };
            let shared_input = unsafe { stage_input_in_shared(input, cols) };
            let weight_vectors = unsafe { matrix_vectors(args, weight_offset, rows, cols) };
            let vectors_per_row = cols / 8;
            let (warp_index, warp_count) = warp_index_and_count();
            let mut row = first + warp_index;
            while row < first + count {
                let row_sum = warp_sum(unsafe { lane_dot_from_shared(&weight_vectors[row * vectors_per_row..(row + 1) * vectors_per_row], shared_input) });
                if warp::lane_id() == 0 {
                    unsafe { *args.residual.add(row) += row_sum };
                }
                row += warp_count;
            }
        }

        /// `norm_gate_up_silu` (10.10) for intermediate elements first..first + count.
        unsafe fn op_norm_gate_up_silu(args: &MegaArgs, layer: &LayerTable, partials: *mut f32, first: usize, count: usize) {
            let hidden_size = args.hidden_size as usize;
            let intermediate_size = args.intermediate_size as usize;
            let residual = unsafe { slice::from_raw_parts(args.residual as *const f32, hidden_size) };
            let mlp_norm = unsafe { slice::from_raw_parts(layer.mlp_norm, hidden_size) };
            let shared_input = unsafe { norm_into_shared(residual, mlp_norm, args.eps, partials) };
            let weight_vectors = unsafe { matrix_vectors(args, layer.gate_up_offset, 2 * intermediate_size, hidden_size) };
            let vectors_per_row = hidden_size / 8;
            let (warp_index, warp_count) = warp_index_and_count();
            let mut element = first + warp_index;
            while element < first + count {
                let gate_row = 2 * element;
                let gate = warp_sum(unsafe { lane_dot_from_shared(&weight_vectors[gate_row * vectors_per_row..(gate_row + 1) * vectors_per_row], shared_input) });
                let up = warp_sum(unsafe { lane_dot_from_shared(&weight_vectors[(gate_row + 1) * vectors_per_row..(gate_row + 2) * vectors_per_row], shared_input) });
                if warp::lane_id() == 0 {
                    unsafe { *args.activated.add(element) = silu(gate) * up };
                }
                element += warp_count;
            }
        }

        unsafe fn op_norm_logits(args: &MegaArgs, partials: *mut f32, first: usize, count: usize) {
            let hidden_size = args.hidden_size as usize;
            let residual = unsafe { slice::from_raw_parts(args.residual as *const f32, hidden_size) };
            let final_norm = unsafe { slice::from_raw_parts(args.final_norm, hidden_size) };
            let shared_input = unsafe { norm_into_shared(residual, final_norm, args.eps, partials) };
            let weight_vectors = unsafe { matrix_vectors(args, args.embed_offset, args.vocab_size as usize, hidden_size) };
            let vectors_per_row = hidden_size / 8;
            let (warp_index, warp_count) = warp_index_and_count();
            let mut row = first + warp_index;
            while row < first + count {
                let row_sum = warp_sum(unsafe { lane_dot_from_shared(&weight_vectors[row * vectors_per_row..(row + 1) * vectors_per_row], shared_input) });
                if warp::lane_id() == 0 {
                    unsafe { *args.logits.add(row) = row_sum };
                }
                row += warp_count;
            }
        }

        /// One whole token. Grid must be fully resident (one block per SM); `counters` zeroed before launch.
        ///
        /// # Safety
        /// `instructions` sorted by stage with each block's share in stage order (MegakernelPlan does this);
        /// every pointer in `args` and `layer_tables` is live for the launch; dynamic shared memory
        /// >= max(intermediate * 4, attention merge state).
        #[kernel]
        pub unsafe fn megakernel_token(instructions: &[Instruction], args: &[MegaArgs], layer_tables: &[LayerTable], mut counters: DisjointSlice<u32>) {
            static mut PARTIALS: SharedArray<f32, MAX_WARPS> = SharedArray::UNINIT;
            let partials = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTIALS) };
            let args = &args[0];
            let counter_base = counters.as_mut_ptr();
            let is_leader = thread::threadIdx_x() == 0;

            let mut instruction_index = thread::blockIdx_x() as usize;
            while instruction_index < instructions.len() {
                let instruction = instructions[instruction_index];
                let layer = &layer_tables[instruction.layer as usize];
                // start this instruction's DRAM traffic before its inputs are ready
                unsafe { prefetch_l2(args.arena, instruction.prefetch_offset, instruction.prefetch_elements) };

                if instruction.stage > 0 && is_leader {
                    // SAFETY: counters has one u32 per stage, 4 B aligned device memory.
                    let previous = unsafe { DeviceAtomicU32::from_ptr(counter_base.add(instruction.stage as usize - 1)) };
                    while previous.load(AtomicOrdering::Acquire) < instruction.wait_count {
                        unsafe { cuda_device::nanosleep(64) };
                    }
                }
                thread::sync_threads(); // the leader's acquire, then the whole block reads the stage's inputs

                let (first, count) = (instruction.first as usize, instruction.count as usize);
                let (hidden_size, intermediate_size) = (args.hidden_size as usize, args.intermediate_size as usize);
                unsafe {
                    match instruction.opcode {
                        OP_EMBED => op_embed(args),
                        OP_NORM_QKV_ROPE_KV => op_norm_qkv_rope_kv(args, layer, partials, first, count),
                        OP_ATTENTION => op_attention(args, layer, first, count),
                        OP_O_PROJ_RESIDUAL => op_linear_residual(args, layer.o_offset, hidden_size, hidden_size, args.attn, first, count),
                        OP_NORM_GATE_UP_SILU => op_norm_gate_up_silu(args, layer, partials, first, count),
                        OP_DOWN_RESIDUAL => op_linear_residual(args, layer.down_offset, hidden_size, intermediate_size, args.activated, first, count),
                        _ => op_norm_logits(args, partials, first, count),
                    }
                }

                thread::sync_threads(); // every thread's writes for this instruction are issued
                if is_leader {
                    cuda_device::threadfence(); // ... and visible GPU-wide before the signal
                    let current = unsafe { DeviceAtomicU32::from_ptr(counter_base.add(instruction.stage as usize)) };
                    current.fetch_add(1, AtomicOrdering::Release);
                }
                instruction_index += thread::gridDim_x() as usize;
            }
        }
    }
```

- `sync_threads` + leader `threadfence` + release add, then leader acquire load + `sync_threads` on the waiting side: the standard pattern for publishing a whole block's writes to another block. Check the PTX: the reads after the wait must be plain `ld.global`, not `ld.global.nc` (the read-only path can serve stale activations).
- Ops are the 10.10 kernel bodies with a row range instead of the grid index. Same helpers (`norm_into_shared`, `lane_dot_from_shared`), so a fix in one place fixes both paths.
- Attention per q head uses rung 2 (online softmax, all 8 warps). Splitting heads into position chunks like rung 4 gives more instructions in that stage; do it if the profile shows the attention stage is the long pole.

Code (`src/gpu/model.rs` additions, draft: the plan, built once)

```rust
use crate::gpu::kernels::device::{Instruction, LayerTable, MegaArgs, OP_ATTENTION, OP_DOWN_RESIDUAL, OP_EMBED, OP_NORM_GATE_UP_SILU,
                         OP_NORM_LOGITS, OP_NORM_QKV_ROPE_KV, OP_O_PROJ_RESIDUAL};
use cuda_core::DeviceCopy;

// SAFETY: plain #[repr(C)] data (integers and raw device addresses), no references or drop glue.
unsafe impl DeviceCopy for Instruction {}
unsafe impl DeviceCopy for LayerTable {}
unsafe impl DeviceCopy for MegaArgs {}

/// 46 blocks prefetching 64 KB each stays under the 4 MB L2.
const PREFETCH_ELEMENTS: usize = 32 * 1024;

struct StageBuilder {
    instructions: Vec<Instruction>,
    stage: u32,
    previous_count: u32,
    grid_blocks: usize,
}

impl StageBuilder {
    /// Splits `item_count` items into at most grid_blocks contiguous ranges, one instruction each.
    /// Item i reads weights at weight_base + i * elements_per_item (0 elements: nothing to prefetch).
    fn push_stage(&mut self, opcode: u32, layer: usize, item_count: usize, weight_base: usize, elements_per_item: usize) {
        let instruction_count = item_count.min(self.grid_blocks);
        let items_per_instruction = item_count.div_ceil(instruction_count);
        let mut pushed = 0;
        let mut first = 0;
        while first < item_count {
            let count = items_per_instruction.min(item_count - first);
            self.instructions.push(Instruction {
                opcode,
                layer: layer as u32,
                first: first as u32,
                count: count as u32,
                stage: self.stage,
                wait_count: self.previous_count,
                prefetch_offset: (weight_base + first * elements_per_item) as u64,
                prefetch_elements: (count * elements_per_item).min(PREFETCH_ELEMENTS) as u32,
                padding: 0,
            });
            first += count;
            pushed += 1;
        }
        self.previous_count = pushed;
        self.stage += 1;
    }
}

/// Device copy of the instruction list and address tables for one (model, state) pair.
pub struct MegakernelPlan {
    pub grid_blocks: usize,
    pub shared_bytes: u32,
    instructions: DeviceBuffer<Instruction>,
    args: DeviceBuffer<MegaArgs>,
    layer_tables: DeviceBuffer<LayerTable>,
    counters: DeviceBuffer<u32>,
    state_address: usize,
}

impl MegakernelPlan {
    /// `grid_blocks` = number of SMs (46): one resident block each.
    pub fn new(model: &GpuModel, state: &GpuState, grid_blocks: usize, stream: &CudaStream) -> Result<Self> {
        let cfg = &model.cfg;
        let hidden_size = cfg.hidden_size;
        let intermediate_size = cfg.intermediate_size;
        let mut builder = StageBuilder { instructions: Vec::new(), stage: 0, previous_count: 0, grid_blocks };
        builder.push_stage(OP_EMBED, 0, 1, model.token_embeddings.offset, 0);
        for (layer_index, layer) in model.layers.iter().enumerate() {
            builder.push_stage(OP_NORM_QKV_ROPE_KV, layer_index, layer.qkv.rows / 2, layer.qkv.offset, 2 * hidden_size); // approximate: pair p ~ rows 2p, 2p + 1
            builder.push_stage(OP_ATTENTION, layer_index, cfg.num_attention_heads, 0, 0);
            builder.push_stage(OP_O_PROJ_RESIDUAL, layer_index, layer.o.rows, layer.o.offset, hidden_size);
            builder.push_stage(OP_NORM_GATE_UP_SILU, layer_index, intermediate_size, layer.gate_up.offset, 2 * hidden_size);
            builder.push_stage(OP_DOWN_RESIDUAL, layer_index, layer.down.rows, layer.down.offset, intermediate_size);
        }
        builder.push_stage(OP_NORM_LOGITS, 0, cfg.vocab_size, model.token_embeddings.offset, hidden_size);
        let stage_count = builder.stage as usize;

        let layer_tables: Vec<LayerTable> = (0..model.layers.len()).map(|layer_index| {
            let layer = &model.layers[layer_index];
            LayerTable {
                attn_norm: layer.attn_norm.cu_deviceptr() as *const f32,
                qkv_bias: layer.qkv_bias.cu_deviceptr() as *const f32,
                mlp_norm: layer.mlp_norm.cu_deviceptr() as *const f32,
                k_cache: state.k_cache[layer_index].cu_deviceptr() as *mut u16,
                v_cache: state.v_cache[layer_index].cu_deviceptr() as *mut u16,
                qkv_offset: layer.qkv.offset as u64,
                o_offset: layer.o.offset as u64,
                gate_up_offset: layer.gate_up.offset as u64,
                down_offset: layer.down.offset as u64,
            }
        }).collect();
        let args = MegaArgs {
            arena: model.arena.cu_deviceptr() as *const u16,
            residual: state.residual.cu_deviceptr() as *mut f32,
            qkv: state.qkv.cu_deviceptr() as *mut f32,
            attn: state.attn.cu_deviceptr() as *mut f32,
            activated: state.activated.cu_deviceptr() as *mut f32,
            logits: state.logits.cu_deviceptr() as *mut f32,
            rope_table: state.rope_table.cu_deviceptr() as *const f32,
            token_and_position: state.token_and_position.cu_deviceptr() as *const u32,
            final_norm: model.final_norm.cu_deviceptr() as *const f32,
            embed_offset: model.token_embeddings.offset as u64,
            hidden_size: hidden_size as u32,
            intermediate_size: intermediate_size as u32,
            vocab_size: cfg.vocab_size as u32,
            num_q_heads: cfg.num_attention_heads as u32,
            num_kv_heads: cfg.num_key_value_heads as u32,
            position_offset: state.position_offset as u32,
            eps: cfg.rms_norm_eps,
            padding: 0,
        };
        // shared: the largest staged input (down: intermediate f32) or the attention merge state, whichever is bigger
        let attention_shared = (2 * MAX_WARPS + MAX_WARPS * HEAD_DIM) * 4;
        let shared_bytes = (intermediate_size * 4).max(attention_shared) as u32;
        Ok(MegakernelPlan {
            grid_blocks,
            shared_bytes,
            instructions: DeviceBuffer::from_host(stream, &builder.instructions)?,
            args: DeviceBuffer::from_host(stream, &[args])?,
            layer_tables: DeviceBuffer::from_host(stream, &layer_tables)?,
            counters: DeviceBuffer::zeroed(stream, stage_count)?,
            state_address: state as *const GpuState as usize,
        })
    }
}

impl GpuModel {
    /// One token in one persistent launch, plus advance_position. Same contract as `enqueue_token`: capturable.
    pub fn enqueue_token_persistent(&self, kernels: &Kernels, stream: &CudaStream, state: &mut GpuState, plan: &mut MegakernelPlan) -> Result<()> {
        assert_eq!(plan.state_address, state as *const GpuState as usize, "plan built for another GpuState");
        plan.counters.zero_async(stream)?;
        // SAFETY: the plan holds addresses into this model and this state (asserted above), which outlive the
        // launch and never reallocate; grid = one block per SM, so every block is resident; counters zeroed.
        unsafe {
            kernels.megakernel.megakernel_token(stream, launch_blocks(plan.grid_blocks, GEMV_BLOCK_THREADS, plan.shared_bytes),
                &plan.instructions, &plan.args, &plan.layer_tables, &mut plan.counters)?;
            kernels.sample.advance_position(stream, launch_blocks(1, 32, 0), &mut state.token_and_position)?;
        }
        Ok(())
    }
}
```

- `state_address` is a cheap guard, not a proof: `GpuState` must also not move after the plan is built (keep it in one place, e.g. a `Box` or a long-lived local).
- `MAX_WARPS` and `HEAD_DIM` imports come from `gpu::device` and `kernels::ops::attention`.
- Add `pub megakernel: ops::megakernel::LoadedModule` to `Kernels`.

Code (`tests/gpu_model.rs` addition, draft)

```rust
use loader::gpu::model::MegakernelPlan;

#[test]
fn persistent_matches_fused() -> TestResult {
    let (_cuda_context, stream, kernels) = gpu_setup()?;
    let model = GpuModel::upload(&model_dir(), &stream)?;
    let tokenizer = Tokenizer::from_file(model_dir().join("tokenizer.json")).map_err(|error| error.to_string())?;
    let token_ids = tokenizer.encode(PROMPT, false).map_err(|error| error.to_string())?.get_ids().to_vec();
    let settings = SampleSettings { temperature: 0.0, top_p: 1.0, seed: 0 };

    let mut fused_state = GpuState::new(&model, MAX_CTX, &stream)?;
    let mut persistent_state = Box::new(GpuState::new(&model, MAX_CTX, &stream)?);
    for &token_id in &token_ids {
        model.forward(&kernels, &stream, &mut fused_state, token_id)?;
        model.forward(&kernels, &stream, &mut persistent_state, token_id)?;
    }
    let mut plan = MegakernelPlan::new(&model, &persistent_state, 46, &stream)?;

    let mut fused_graph = TokenGraph::capture(&stream, &mut fused_state, |state| {
        enqueue_sample(&kernels, &stream, state, &settings)?;
        model.enqueue_token(&kernels, &stream, state)
    })?;
    let mut persistent_graph = TokenGraph::capture(&stream, &mut persistent_state, |state| {
        enqueue_sample(&kernels, &stream, state, &settings)?;
        model.enqueue_token_persistent(&kernels, &stream, state, &mut plan)
    })?;
    for step in 0..20 {
        assert_eq!(persistent_graph.replay(&stream)?, fused_graph.replay(&stream)?, "greedy step {step}");
    }
    Ok(())
}
```

- A hang here (test never returns) = a block waiting on a stage that never completes: wrong `wait_count`, a skipped signal, or a non-resident block. `compute-sanitizer` cannot see it; add a spin limit that writes the stuck stage to a debug buffer and traps.

Watch out

- Deadlock if a block waits on a block that is not resident. The whole grid must fit at once.
- Hard to debug. Keep `forward` (10.10) as fallback and oracle.

Break it

- Make one stage's `wait_count` one too high. Expect: a hang that never returns. This is what every megakernel dependency bug looks like.
- Launch twice as many blocks as SMs with shared memory sized so only one fits per SM. Expect: a hang when a resident block waits on a block that was never scheduled.
- Remove the `threadfence` before the release add. Expect: probably nothing on the 3070, maybe rare wrong tokens. Memory-ordering bugs hide; that is why the pattern is written down, not tuned by testing.

Check yourself

- Why is one counter per stage enough, when a stage really depends on several earlier stages?
AnswerEvery instruction of stage s - 1 waited for stage s - 2 before running, which waited for s - 3, and so on. Stage s - 1 complete implies every earlier stage complete.
- Why cap the prefetch at 64 KB per block?
Answer46 blocks x 64 KB ≈ 3 MB, under the 4 MB L2. More, and prefetched lines evict each other before the compute reads them.

Done when

- [ ] Scoreboard: `10.14-persistent` row recorded.
- [ ] tok/s beats 10.10 by more than noise, greedy text unchanged. Else delete it.

## Cross-cutting checklist

Correctness

- [ ] Every kernel has a test in `tests/gpu_ops.rs` against its `ops.rs` op.
- [ ] `tests/gpu_model.rs` and `sanity/` pass after every step that touches the forward pass.

Safety

- [ ] Every `unsafe` block has a SAFETY comment with its contract.
- [ ] Every kernel guards its index. Grid rounds up.
- [ ] `racecheck`, `synccheck` clean on every shared-memory kernel.

Memory

- [ ] No allocation per token. Buffers at fixed addresses (graphs).
- [ ] VRAM budget known: weights, KV, scratch.

Performance

- [ ] Every kernel has a GB/s or TFLOPS number next to its ceiling.
- [ ] One change at a time. Fixtures after each.

Style

- [ ] Naming rules apply to kernels and snippets.
- [ ] Follow existing code format. No drive-by reformatting.