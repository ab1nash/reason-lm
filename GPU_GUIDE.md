# Guide, Step 10: Qwen2.5-0.5B-Instruct on GPU (cuda-oxide)

Continuation of [GUIDE.md](GUIDE.md). Assumes Steps 0 to 9 are done: CPU engine works, fixtures in `sanity/` pass. This file is Step 10, split into 10.0 to 10.14. After 10.14, continue with GUIDE Step 11.
Plan: port the CPU engine op by op to cuda-oxide, then push each kernel toward the hardware limit. CPU `ops.rs` = oracle for every kernel. BF16 weights only, no quantization: tiny model, accuracy matters.  
Assumes Rust knowledge. Assumes no cuda-oxide and no CUDA.  
Each step has: Why, Files, How, What to do, Hardware map, Rust to GPU, Watch out, Rust design, Done when. Code blocks for kernels appear only after the kernel runs on the RTX 3070 and matches the CPU op.

## Numbers used throughout

GPU: RTX 3070 (GA104, sm_86)

- 46 SMs. Per SM: 4 partitions, 128 FP32 lanes, 4 tensor cores, 64K 32-bit registers, up to 1536 threads (48 warps), up to 16 blocks.
- Per SM: 128 KB L1 + shared memory combined. Shared up to 100 KB per SM, 48 KB per block by default, 99 KB with opt-in. 32 banks x 4 B.
- L2 4 MB. DRAM 8 GB GDDR6, 448 GB/s.
- FP32: ~20 TFLOPS. BF16 tensor cores with f32 accumulate: ~40 TFLOPS (dense).

Model (from `config.json`, never hard-code)

- hidden 896, 14 q heads, 2 kv heads, head_dim 64, group 7, intermediate 4864, 24 layers, vocab 151936.
- Per layer: q, o `[896, 896]`; k, v `[128, 896]`; gate, up `[4864, 896]`; down `[896, 4864]`. 14.9M params = 29.8 MB BF16.
- 24 layers = 716 MB. Logits head (tied `token_embeddings`) `[151936, 896]` = 272 MB. Total ~988 MB read per token.

## Library policy

- Host plumbing: existing crates, no hand parsing. `safetensors` for tensor views, `half` for `bf16` on the CPU side, `tokenizers`, `serde`, `cuda-core` for context, streams, buffers, pinned memory, events.
- Device side: cuda-oxide built-ins where they exist (`convert` for BF16, `warp` shuffles, `wmma`, `cp_async_*`, `vector` for wide loads). Raw `ptx_asm!` only when a built-in is missing.
- Math kernels on the token path: written by hand. No cuBLAS, cuDNN, FlashInfer. Writing them is the point of this guide.
- cuBLASLt: yardstick only, in a dev binary (10.2). Not on the token path: decode is memory-bound, cuBLAS blocks fusion (10.10, logic stream hooks) and changes sum order between batch sizes.

## Reading map

Three kinds: papers (read fully, 5 total), blog posts (read when the step comes up), reference (look up, never read cover to cover). Brackets = step the item unlocks. Tick as you read.

Papers

- [ ] Williams, Waterman, Patterson (2009), [Roofline](https://doi.org/10.1145/1498765.1498785). Memory-bound vs compute-bound in one chart. [10.2, 10.13]
- [ ] Milakov & Gimelshein (2018), [Online Normalizer Calculation for Softmax](https://arxiv.org/abs/1805.02867). 4 pages. Softmax in one pass. [10.7]
- [ ] Dao et al. (2022), [FlashAttention](https://arxiv.org/abs/2205.14135). Tiled attention, never stores the score matrix. [10.7, 10.11]
- [ ] Dao (2023), [FlashAttention-2](https://arxiv.org/abs/2307.08691). Work split across warps. [10.11]
- [ ] Ye et al. (2025), [FlashInfer](https://arxiv.org/abs/2501.01005). Sections on GQA decode and CUDA Graph compatible scheduling only. [10.7, 10.9, 10.12]

Blog posts, in step order

- [ ] NVIDIA, [Introducing CUDA Rust](https://developer.nvidia.com/blog/introducing-cuda-rust-two-tracks-for-writing-gpu-kernels/). What cuda-oxide is. [10.1]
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

Files (whole layout; each later step names the files it touches)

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

Kernel module tree inside `src/gpu/kernels.rs` (one sub-module per step):

```text
ops                       #[cuda_module] root, no kernels
  elementwise             10.1, 10.4: residual_add, embed_lookup, silu_mul, rope, kv_write
  bench                   10.2: copy_f32, empty
  reduce                  10.5: rmsnorm, softmax, argmax
  gemv                    10.6: linear (+ ladder rungs)
  attention               10.7: attention_naive, attention_partial, attention_combine; 10.11: attention_prefill
  sample                  10.9: top_k, sample_top_p, advance_position
  fused                   10.10: norm_qkv_rope_kv, o_proj_residual, norm_gate_up_silu, down_residual, norm_logits
  gemm                    10.11, 10.12: gemm_tiled, gemm_mma, gemm_skinny
```

Code (`src/lib.rs` addition)

```rust
pub mod gpu;
```

Code (`src/gpu/mod.rs`, first version; add a line when a step creates the file)

```rust
pub mod kernels;
```

Code (`src/error.rs` additions, same `thiserror` style as the existing variants)

```rust
    #[error("cuda: {0}")]
    Cuda(#[from] cuda_core::DriverError),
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

Done when

- [ ] `cargo oxide build` passes with `gpu/mod.rs` and an empty `ops` module.
- [ ] Each new file has one clear job in one sentence.

## Step 10.1: Toolchain, execution model, first kernel

Why

- cuda-oxide compiles Rust to PTX. Know what each Rust line becomes before tuning anything.
- Every later kernel uses the same skeleton: kernel fn, launch, buffers, check vs CPU.

Files

- Update: `src/gpu/kernels.rs` (`elementwise::residual_add`).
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

Rust to GPU (running list, later steps extend it)

- `#[kernel]` fn = PTX `.entry`. Helper fns it calls = device functions, inlined.
- `&[T]` argument = read-only `.global` pointer + length. Indexing with `[]` is bounds-checked.
- `DisjointSlice<T>` = output split so each thread writes only its own element. `get_mut(thread::index_1d())` returns `None` past the end: no `unsafe`. `get_unchecked_mut` needs `unsafe` and a stated contract.
- `thread::index_1d()` = `blockIdx.x * blockDim.x + threadIdx.x`. `thread::threadIdx_x()` = `threadIdx.x`. `warp::lane_id()` = `%laneid`.
- Scalars (`cols: u32`) = `.param` kernel arguments.
- `LaunchConfig { grid_dim, block_dim, shared_mem_bytes }` = `<<<grid, block, smem>>>`.
- `#[cuda_module]` = PTX embedded in the binary + typed `load` + one launch method per kernel.
- Host: `CudaContext::new(0)`, `default_stream()`, `DeviceBuffer::from_host`, `to_host_vec` (blocks until done). Launches are async on the stream.
- Not in kernels: heap (`Box`, `Vec`), `String`, `dyn Trait`. Panic = trap: the launch dies. Debug with `gpu_printf!`.

Watch out

- Grid rounds up. Last block has threads past the end. Guard every kernel.
- After toolkit change: delete `target/`. Stale PTX causes `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.
- Keep `Cargo.lock`. A fresh lock pulls a cuda-oxide whose `cuda-core` 0.4 clashes with `cuda-core = "0.3.1"`. Symptom: "multiple different versions of crate `cuda_core`".
- An out-of-bounds read traps. Error shows on the next stream call, not at the launch line.

Rust design

- Tests own the CUDA context. Library fns take `&Arc<CudaContext>` / `&CudaStream`, never create their own.
- One `#[test]` per kernel, named after the CPU op: `residual_add_matches_cpu`.

Done when

- [ ] `residual_add_matches_cpu` passes (exact).
- [ ] Can point at `.entry`, `ld.global`, `st.global` in its PTX.
- [ ] Rough launch cost written down: ___ µs.

## Step 10.2: Speed of light and bench harness

Why

- Decode reads every weight once per token. Bandwidth sets the ceiling, not FLOPs.
- Without a ceiling number, no way to tell how far off a kernel is.
- Small kernels lie: L2 and launch overhead distort timings.

Files

- New: `src/gpu/bench.rs`, `src/bin/gpu_bench.rs`, `src/bin/gemm_baseline.rs`, `build.rs`.
- Update: `src/gpu/kernels.rs` (`bench::copy_f32`, `bench::empty`), `src/gpu/mod.rs` (`pub mod bench;`), `Cargo.toml`.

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

Watch out

- L2 trap: re-running a kernel on a 1.6 MB matrix reads from L2 after the first call. Shows > 448 GB/s. Cycle through 8+ copies (> 32 MB) or time a whole layer.
- First launch includes module load. Warm up.
- Clocks boost and throttle. Run ≥ 100 ms total. Report median.
- Check every cuBLASLt return against `CUBLAS_STATUS_SUCCESS`.

Rust design

- `bench.rs` is not used by the forward pass. Only bins and tests.
- cuBLASLt FFI only in `gemm_baseline.rs`. Normal builds do not link cuBLAS.

Done when

- [ ] `gpu_bench` prints bytes per token and ceiling tok/s from `Config`.
- [ ] Launch cost: ___ µs. Copy bandwidth: ___ GB/s.
- [ ] cuBLASLt table for all shapes at M = 1, 32, 512.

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
3. `gpu/model.rs`: `GpuState::new(model, max_ctx, stream)`. f32 scratch: `residual`, `normed`, `qkv`, `att`, `gate_up`, `mlp_out`, `logits`. BF16 KV cache per layer `[max_ctx, kv_heads, head_dim]` as `DeviceBuffer<u16>`. RoPE cos/sin table (filled in 10.4).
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

Watch out

- f32 KV at 2048 ctx = 49 MB read per token. BF16 halves it. BF16 from the start (ROADMAP).
- `GpuModel::upload` reads the file directly. Do not build the f32 CPU `Model` (~2 GB RAM) too, except in tests.
- Upload from pageable memory is slow. `PinnedHostBuffer` staging speeds it up. Not needed first.
- VRAM: weights 988 MB + KV 25 MB at 2048 + logits 608 KB. << 8 GB.

Rust design

- Field names mirror `Layer` and `Model`. Fused fields (`qkv`, `gate_up`) are the only differences.
- Shapes from `Config`, asserted at upload. Every matrix start asserted 128 B aligned.
- `GpuState` preallocates everything, like `State::new`. No allocation in the token loop.

Done when

- [ ] `nvidia-smi` jump ~1 GB after upload.
- [ ] Round trip test: downloaded bits equal the file.
- [ ] Alignment asserts pass.

## Step 10.4: Elementwise kernels

Why

- Simplest kernels after `residual_add`. Each is launch-bound. Correct now, fused in 10.10.

Files

- Update: `src/gpu/kernels.rs` (`elementwise::embed_lookup`, `silu_mul`, `rope`, `kv_write`), `src/gpu/model.rs` (fill RoPE table in `GpuState::new`), `tests/gpu_ops.rs`.

What to do

1. `embed_lookup(arena, embed_offset, token_id, residual)`: row `token_id` of `token_embeddings`, BF16 to f32. One thread per element.
2. `silu_mul(gate, up)`: `gate[i] = silu(gate[i]) * up[i]`. One thread per element (4864).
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

Watch out

- RoPE pairs `(j, j + 32)`, not `(2j, 2j + 1)`. After bias. q and k only.
- BF16 KV vs CPU f32 KV: attention will differ ~1e-3. 10.7 adds a CPU reference that rounds K and V to BF16.

Rust design

- Kernel names match CPU ops: `rope`, `silu_mul`, `residual_add`.

Done when

- [ ] Each kernel matches its CPU op within the stated tolerance.
- [ ] RoPE matches at pos 0, 1, 2047.

## Step 10.5: Reductions: RMSNorm, softmax, argmax

Why

- First kernels where threads cooperate. Warp shuffles, shared memory, barriers.
- Same pattern returns in attention (10.7), sampling (10.9), fused GEMV (10.10).

Files

- New: `src/gpu/device.rs` (`warp_sum`, `warp_max`, `block_sum`, `block_max`).
- Update: `src/gpu/mod.rs` (`pub mod device;`), `src/gpu/kernels.rs` (`reduce::rmsnorm`, `softmax`, `argmax`), `tests/gpu_ops.rs`.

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

Rust to GPU

- `static mut PARTIALS: SharedArray<f32, 8> = SharedArray::UNINIT;` inside the kernel = `__shared__ float partials[8]`. One copy per block, uninitialized at block start. Access is `unsafe`: the compiler cannot prove which thread writes which slot.
- `thread::sync_threads()` = `bar.sync`. Every thread of the block must reach it. Inside `if lane == 0 { ... }` = hang or undefined behavior.
- `warp::shuffle_xor_f32(value, lane_mask)` = `shfl.sync.bfly` with full mask. All 32 lanes must be active.
- `DynamicSharedArray` = `extern __shared__`. Size set by `shared_mem_bytes` at launch.
- `warp::redux_sync_*` (`redux.sync`): integer add, min, max only. Float sums use shuffles.

Watch out

- Block size must be a multiple of 32. Partial warps break the full-mask shuffle.
- Read shared memory only after the barrier. Reusing a slot for the second reduction (softmax max, then sum) needs a barrier between.
- Tree sum order differs from CPU sequential sum. Tolerance ~1e-6 relative, not exact.
- Argmax ties: lowest index, same as CPU (strict `>`).

Rust design

- `block_sum` takes the shared partials as an argument. Shared memory belongs to the kernel, not the helper.

Done when

- [ ] RMSNorm, softmax, argmax match CPU.
- [ ] `racecheck`, `synccheck` clean.
- [ ] Remove one `sync_threads`, see `racecheck` catch it, put it back.

## Step 10.6: Decode GEMV (`linear`)

Why

- 95%+ of bytes per token. This kernel's quality = tok/s.

Files

- Update: `src/gpu/kernels.rs` (`gemv::linear` and ladder rungs), `src/bin/gpu_bench.rs` (GEMV table), `tests/gpu_ops.rs`.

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

Hardware map (rung 3)

- Grid: rows / 8 blocks (8 warps per block, one row per warp). qkv: 144 blocks. gate_up: 1216. logits: 18992.
- Resident limit: 46 SMs x 48 warps = 2208 warps. qkv (1152 warps) fills about half the GPU, one wave. gate_up (9728 warps): ~4.4 waves.
- Warp: lane l reads vector l, l + 32, ... of the row. 32 x 16 B = 512 B per instruction.
- 896 cols = 112 vectors of 8 = 3.5 warp steps. 3 full steps + a half-warp tail.
- Thread: 8 BF16 weights + 8 f32 inputs per step, one f32 partial sum. Few registers: high occupancy possible.

Rust to GPU

- Wide load: weight slice viewed as a 16-byte element type via `cuda_device::vector`. Check names at `ec4aa47`.
- Reduction: `warp_sum` from `device.rs`.
- Output: lane 0 writes `output[row]` with `get_unchecked_mut`. `unsafe`: each warp owns its row.
- Launch: raw `LaunchConfig` (unsafe) while laddering. `#[launch_contract]` + `prepare_linear` once the geometry is fixed.

Code (`src/gpu/kernels.rs`, rung 2: one warp per output row, BF16 weights)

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

Watch out

- Tail: 896 is not a multiple of 256. Guard the last partial step.
- BF16 unpack order: low half of the `u32` = element 2i (little-endian). Swapped order still gives plausible numbers. Test with non-symmetric data.
- Measure on shapes > 4 MB or cycle buffers (L2 trap, 10.2).
- Bias once, lane 0, after the reduction.
- `convert::bf16_to_f32` exists. Replace the `<< 16` trick with it and re-verify.

Rust design

- One `linear` kernel for every matrix. Shape and offset from `GpuMatrix`.
- Host wrapper `fn launch_linear(module, stream, model, matrix: &GpuMatrix, bias, input, output) -> Result<()>` in `gpu/model.rs`. One place computes the launch geometry.

Done when

- [ ] GB/s table: every rung x every shape.
- [ ] Best rung ≥ 85% of measured copy bandwidth on gate_up, down, logits.
- [ ] Matches `ops::linear` (~1e-6 relative).

## Step 10.7: Decode attention

Why

- Only op whose cost grows with context. 25 MB KV per token at 2048 ctx.
- Small in bytes, but naive kernels idle most SMs. Costs far more than its bytes.

Files

- Update: `src/gpu/kernels.rs` (`attention::attention_naive`, `attention_partial`, `attention_combine`), `src/gpu/model.rs` (split scratch for partial results), `tests/common/mod.rs` (CPU attention reference), `tests/gpu_ops.rs`, `src/bin/gpu_bench.rs` (time vs context).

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

Rust to GPU

- Per-head state as fixed arrays (`[f32; 14]`). Registers only if every index is a compile-time constant after unrolling. Dynamic index = spill to `.local` (slow). Check PTX for `.local`.
- Chunk size as a const generic (`const CHUNK: usize`). Example `const_generic`.

Watch out

- `exp(m - m_new)` with `m = -inf` at start: `-inf - -inf = NaN`. Start `m` at `f32::MIN` or special-case the first position.
- Attend `0..=pos`. Chunk count from `pos + 1`.
- For graphs (10.9) the grid must be fixed: launch max chunks, blocks past `pos` write `l = 0` and exit.
- GQA mapping: q head h uses kv head `h / 7`. Same as CPU.

Future hook: attention later loops over real rows, then virtual slot rows (ROADMAP decision 18), and captures top-k edges in the epilogue (decision 11). Pass row source and row count as arguments, do not derive them inside the kernel.

Rust design

- `attention_partial` + `attention_combine` keep these names when fused in 10.10.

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

Watch out

- Drift grows over 24 layers (BF16 KV, sum order). If a token flips late in a long reply, check the top-2 logit gap first. Near tie = not a bug.
- `pos` absolute. KV offset per layer.
- `/reset`: `pos = 0`. No need to clear KV: rows past `pos` are never read.

Rust design

- `chat.rs` picks the backend once. Generation loop calls `forward` and reads logits the same way for both.
- `GpuModel::forward` signature mirrors `Model::forward` plus module and stream.

Done when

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
- Update: `src/gpu/mod.rs` (`pub mod graph;`), `src/gpu/kernels.rs` (`sample::top_k`, `sample_top_p`, `advance_position`), `src/gpu/model.rs` (`token_id` and `pos` in device memory; `forward` reads them), `src/bin/chat.rs` (replay graph per token), `tests/gpu_model.rs`.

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

Watch out

- Host values passed as kernel arguments during capture are frozen. `pos` must come from device memory.
- `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`: other host threads unaffected.
- Device RNG ≠ CPU `StdRng`. Compare CPU and GPU in greedy only.

Future hook: solver on a side stream; conflict flag (4 B) rides with the token copy (ROADMAP decode lag). Graphs can hold both streams via events.

Rust design

- `TokenGraph` is the only type with graph `unsafe`. One SAFETY comment per driver call.

Done when

- [ ] Per token: 4 bytes to host, 0 bytes up.
- [ ] Graph replays a whole token. Greedy text unchanged.
- [ ] Launches per token and tok/s, before and after.

## Step 10.10: Fusion

Why

- After graphs, each kernel still costs ramp-up, tail, and a reload of activations.
- ~380 kernels per token. Target ~6 per layer.
- Fusion points are where logic stream hooks land.

Files

- Update: `src/gpu/kernels.rs` (`fused::*`), `src/gpu/device.rs` (prologue and epilogue helpers), `src/gpu/weights.rs` (interleave gate/up rows), `src/gpu/model.rs` (`forward` uses fused kernels; old body kept as `forward_unfused` for tests), `tests/gpu_model.rs`.

How

One fusion at a time. Re-run `tests/gpu_model.rs` after each.

- RMSNorm into the GEMV prologue. Each GEMV block recomputes sum of squares of `residual` (896 values, from L2), writes normalized input into shared memory, then runs the GEMV. Removes the RMSNorm kernel and the `normed` buffer.
- QKV epilogue: bias, RoPE, BF16 KV write. RoPE needs rows j and j + 32 of one head together: one block owns one head's 64 rows and does RoPE through shared memory.
- gate_up + `silu_mul`: interleave rows at upload (gate row j, up row j). One warp computes both, writes `silu(gate) * up` only.
- o_proj + residual add: epilogue `residual[row] += sum`. One warp owns each row: no race.
- down + residual add: same.

What to do

1. `device.rs`: `norm_into_shared`, `rope_pair`, `store_kv_bf16`, `silu`.
2. `kernels.rs`, in order: `norm_logits` (final norm + logits), `norm_gate_up_silu`, `down_residual`, `o_proj_residual`, `norm_qkv_rope_kv`.
3. `weights.rs`: `gate_up` rows interleaved. `forward_unfused` reads them with stride 2.
4. `model.rs`: per layer `norm_qkv_rope_kv`, `attention_partial`, `attention_combine`, `o_proj_residual`, `norm_gate_up_silu`, `down_residual`. 6 kernels. x 24 + `norm_logits` + sampling = ~146 per token.
5. Re-capture the graph (10.9).

Hardware map

- Prologue cost: each of 144 qkv blocks reads 3.5 KB `residual` + 3.5 KB norm weight. ~1 MB extra, from L2, not DRAM. Check in Nsight: DRAM bytes ≈ weights only.
- Shared per GEMV block: normalized input, 896 f32 = 3.5 KB.

Rust to GPU

- Many kernel arguments: check struct-by-value kernel params (examples `repr_align_block_args`, `packed_aggregate_abi`). Else keep explicit argument lists.
- Prologue and epilogue helpers are inlined into each fused kernel.

Watch out

- Never read and write `residual` in one kernel unless each element has one owner thread that reads before writing.
- Fusion changes sum order slightly. Re-check greedy text.

Future hook: read map = 7 extra dot products in the RMSNorm prologue at layer `l_r`. Edge capture inside attention and `o_proj` (ROADMAP decision 11, memory mapping). Prologue and epilogue as separate device fns: adding one = one call.

Rust design

- `forward_unfused` stays as the GPU-side oracle for fused kernels. CPU stays the oracle for both.

Done when

- [ ] ≤ 7 kernels per layer.
- [ ] tok/s and % of ceiling. DRAM bytes per token ≈ weights + KV (Nsight).
- [ ] Greedy text unchanged.

## Step 10.11: Batched prefill: tensor cores and FlashAttention-2

Why

- Token-by-token prompt = one weight read per token. Batched = one weight read for all rows. Compute-bound.
- Logic stream solves between layers of a batched prefill (ROADMAP).

Files

- Update: `src/gpu/kernels.rs` (`gemm::gemm_tiled`, `gemm_mma`; `attention::attention_prefill`), `src/gpu/model.rs` (`GpuModel::prefill`, prefill scratch `[max_prompt, ...]` in `GpuState`), `src/bin/chat.rs` (prompt via `prefill`), `src/bin/gpu_bench.rs` (GEMM table at M = 512), `tests/gpu_ops.rs`, `tests/gpu_model.rs`.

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
4. `model.rs`: `prefill(&self, module, stream, state, token_ids: &[u32], start_pos) -> Result<()>`. Layer-major: all prompt tokens through layer l, then l + 1. Writes K, V for every prompt position.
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

Rust to GPU

- Fragments = `[u32; 4]`, `[u32; 2]`, `[f32; 4]` in registers. BF16 pairs packed into `u32`.
- `ldmatrix_*`, `mma_*`, `cp_async_*` are `unsafe fn`. Contracts: all 32 lanes converged, shared addresses 16 B aligned, `cp_async_wait_group` + `sync_threads` before reading staged data.
- `ldmatrix_x4(smem_ptr: *const u32)` takes a raw pointer into a `SharedArray`. `*_shared_u32` variants take a 32-bit shared address.
- Examples: `tiled_gemm`, `gemm`, `generated_ldmatrix`, `cp_async_small`, `cp_async_zfill`.

Watch out

- Fragment layout bugs give right magnitudes, wrong numbers. Hence the single-mma test first.
- Prompt length arbitrary: guard or pad M. Zero-fill loads with `cp_async_cg_zfill_16`.
- GeForce Ampere: f32-accumulate tensor peak is half the f16-accumulate number. Use f32 accumulate anyway.

Future hook: `prefill` stays layer-major, so the solver can run between `l_r` and `l_w`.

Rust design

- `prefill` and `forward` share weights and KV cache. Only scratch sizes differ.

Done when

- [ ] GEMM at M = 512: % of cuBLASLt per shape.
- [ ] `attention_prefill` matches decode attention on the same prompt.
- [ ] Prefill tok/s at 128, 512, 2048 tokens.
- [ ] Greedy text after `prefill` = after token-by-token `forward`.

## Step 10.12: Batched decode (batch 32)

Why

- Eval: ~54k items. ~15 h single stream, < 1 h at batch 32 (ROADMAP).
- One weight read serves 32 rows.

Files

- Update: `src/gpu/kernels.rs` (`gemm::gemm_skinny`, batched variants of attention and sampling), `src/gpu/model.rs` (`GpuBatchState`, `forward_batch`), `src/gpu/graph.rs` (batch graph), `src/bin/gpu_bench.rs` (M = 32 table), `tests/gpu_model.rs`.
- GUIDE Step 12 `src/bin/eval.rs` calls `forward_batch`.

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

Rust to GPU

- Same building blocks. `const BATCH: usize` generic sizes the register arrays.

Watch out

- Batched vs single-stream: same output per row needs the same sum order. Tensor-core and SIMT paths differ. Either run batch 1 through the batched kernel (M padded) or accept tolerance. Measure the cost of padding.
- Stop per row (EOS, budget) on device. Host polls the done mask.

Future hook: one virtual slot buffer per batch row (ROADMAP decision 18).

Rust design

- `GpuBatchState` is separate from `GpuState`. Single-stream chat stays simple.

Done when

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

Watch out

- Profiler serializes kernels and adds overhead. Per-kernel metrics only, not end-to-end tok/s.
- Clock locking (`nvidia-smi -lgc`) needs root. Else report median of runs.

Done when

- [ ] Both tables filled.
- [ ] Top 3 kernels by time, each with % of speed of light.
- [ ] GUIDE.md Step 11 tok/s updated.

## Step 10.14 (optional): Persistent megakernel

Why

- Only if 10.13 shows kernel ramp-up and tails above ~10% of token time.
- ~146 kernels x ~2 µs of tail = ~0.3 ms of a 2.2 ms token.

Files

- Update: `src/gpu/kernels.rs` (`megakernel` module), `src/gpu/model.rs` (`forward_persistent`, instruction list built once), `tests/gpu_model.rs`.

What to do

1. `model.rs`: build the instruction list per block on the host once: (op, layer, row range).
2. `kernels.rs`: one kernel, grid sized to stay resident (46 SMs x blocks per SM), lives for a whole token. Block takes its next instruction, waits on dependency counters in global memory, runs, signals.
3. The win: start weight loads for the next instruction before the previous one finishes.
4. Compare with `forward` (10.10) on greedy text and tok/s.

Hardware map

- One block per SM for the whole token. Shared memory reused across instructions, managed by hand.

Rust to GPU

- Dependency counters: `cuda_device::atomic` with acquire/release at GPU scope.
- Grid-wide sync: `cooperative_groups` (example `coop_groups_demo`). All `unsafe` with contracts.

Watch out

- Deadlock if a block waits on a block that is not resident. The whole grid must fit at once.
- Hard to debug. Keep `forward` (10.10) as fallback and oracle.

Done when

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
