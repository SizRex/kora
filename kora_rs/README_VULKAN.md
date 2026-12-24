# Native GPU inference for kora-rs

[Windows x86-64 executable](bin/windows-x86_64/kora-rs-vulkan.exe) · [Measured results and raw runs](audit_vulkan.json) · [Reproduction script](check_vulkan.py)

Use a KORA1 model and a working graphics driver. The executable contains its WGSL kernels and statically links the Windows C runtime. No Vulkan SDK, GLSL compiler, CUDA installation, Python environment or separate model tokenizer is needed for inference.

```powershell
$exe = ".\bin\windows-x86_64\kora-rs-vulkan.exe"
$model = ".\models\full\q4_0.bin"
& $exe generate --device vulkan --model $model --prompt "Write a short example." --max-tokens 64 --stats
& $exe bench --device vulkan --model $model --batch 1 --max-tokens 64 --repeat 3 --spec
& $exe serve --device vulkan --model $model --host 127.0.0.1 --port 8080
```

## Building and choosing a device

```sh
cargo build --release --locked --features vulkan
cargo test --features vulkan
cargo clippy --features vulkan -- -D warnings
cargo test
```

`vulkan` is a Cargo alias for `gpu`. Both enable the same optional Rust dependencies. The regular Rust toolchain and its platform linker suffice. The backend uses wgpu 27 and Naga to compile WGSL for the selected adapter. A default build leaves the GPU dependencies out. The original `cuda` and `cuda-sim` features retain their own toolchain requirements.

| CLI device | Selection |
|---|---|
| `cpu` | Default. Runs the Rust CPU engine. |
| `vulkan` | Requires a hardware Vulkan adapter. Fails explicitly if none is usable. |
| `gpu` | Tries Vulkan, DX12 and Metal in order, preferring discrete adapters within each backend. |
| `auto` | Tries the compiled native GPU backend, then compiled CUDA, then CPU. |
| `cuda` | Uses the existing CUDA engine in a CUDA build. |

The selected backend appears in benchmark JSON and `/health`. Wgpu software adapters are excluded. For diagnostics, set `WGPU_BACKEND=dx12` with `--device gpu` to exercise DX12 on Windows. Set `KORA_GPU_SHARED=1` to force the portable workgroup reductions. An explicit `--device vulkan` always selects Vulkan.

```sh
kora-rs generate --model kora.bin --device auto --base --prompt "Once" --temperature 0.8 --top-p 0.95 --seed 42
kora-rs chat --model kora.bin --device gpu --spec
kora-rs batch-gen --model kora.bin --device vulkan --batch 16 --in prompts.jsonl --out answers.jsonl
kora-rs verify --model kora.bin --device vulkan --max-tokens 32
kora-rs bench --model kora.bin --device vulkan --batch 32 --max-tokens 384 --repeat 3
```

`generate` requires a prompt. It uses chat formatting unless `--base` is set. `--spec` requires an MTP head. `--bayes-guard` requires CopyDoc and greedy decoding. Only CUDA supports `--cuda-graph`. See the [CLI and HTTP reference](README.md#cli-commands) for batch JSONL, stop conditions and streaming.

## RX 7900 XTX results

Measured on the AMD Radeon RX 7900 XTX using Vulkan and AMD driver 26.12.1 (LLPC), with an AMD Ryzen 7 9800X3D and Rust 1.98.1. The supplied full-size KORA1 fixtures contain **189,108,388 synthetic parameters**. These measurements cover execution speed and numerical agreement. Model quality and MTP acceptance on trained weights require a separate evaluation.

### Decode throughput

GPU cells show **median / arithmetic mean** in aggregate output tokens per second over three measured repetitions. The published CPU column is the earlier Step 10 result. The live CPU column is the median of three new eight-thread runs on this host. Speedup divides the GPU batch-1 median by the live CPU median.

| Format | Published CPU B1 | Live CPU B1 | GPU B1 | GPU B1 with MTP | GPU B32 | B1 speedup |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 180.44 | 220.20 | 1071.21 / 1076.36 | 875.67 / 879.76 | 13401.02 / 13424.84 | 4.86x |
| Q8 | 351.19 | 430.07 | 1249.42 / 1252.68 | 1079.03 / 1079.26 | 14433.05 / 14398.89 | 2.91x |
| Q4_0 | 518.99 | 537.03 | 1447.23 / 1453.79 | 1195.92 / 1186.17 | 14363.99 / 14334.05 | 2.69x |

The primary timing series used the Windows GPU Engine counters. Each command started after a 0.5-second interval with no other process above 10% on any GPU engine. The harness retried a full command if external activity exceeded that limit during sampling. Windows charges some upload and paging traffic to its System copy engines. Their activity was recorded separately and excluded from this test. The audit preserves the original measurements under `initial_benchmarks` and the measured background activity for each primary run. Selection was independent of throughput.

Each lane starts with eight prompt tokens. B1 generates 64 tokens per repeat. B32 generates 384 per lane, or 12,288 tokens per repeat. GPU warmup uses three 64-token runs at B1 and one 64-token run at B32. Timing includes command encoding, submission, synchronization and token readback. It excludes model loading, shader creation, warmup and prompt prefill. The JSON includes every run and throughput including prefill.

The synthetic MTP head accepted 0 of 567 offered tokens during the timed B1 runs. All speculative outputs matched greedy. With no accepted pairs, drafting adds work to each step.

### GPU memory

Values are MiB. Dedicated memory is the per-process peak sampled every 10 ms using the Windows PDH GPU process counter. It includes driver and allocator overhead. The resident buffer columns count packed model storage, request state, activation scratch, KV and CopyDoc buffers. They exclude host staging. The packed model size is a storage measurement. Actual bytes read by the GPU per token depend on the active layers, lookups, cache traffic and batch reuse.

| Format | Packed weights | B1 buffers | B32 buffers | B1 peak | B1 MTP peak | B32 peak |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 361.50 | 367.67 | 814.86 | 397.75 | 397.75 | 853.27 |
| Q8 | 183.64 | 189.81 | 637.00 | 219.49 | 219.49 | 675.01 |
| Q4_0 | 102.36 | 108.53 | 555.72 | 138.24 | 138.24 | 593.76 |

### Maximum absolute error against the CPU

| Fixture | Raw LM logits | Mixed log probabilities | MTP logits | Copy gate lambda | Greedy IDs | Seeded IDs |
|---|---:|---:|---:|---:|---:|---:|
| small BF16 | 3.278e-7 | 9.537e-7 | 3.129e-7 | 5.960e-8 | 32/32 | 32/32 |
| small Q8 | 3.576e-7 | 9.537e-7 | 2.980e-7 | 5.960e-8 | 32/32 | 32/32 |
| small Q4_0 | 3.874e-7 | 9.537e-7 | 2.980e-7 | 7.451e-8 | 32/32 | 32/32 |
| full BF16 | 2.146e-6 | 2.861e-6 | 1.639e-6 | 1.043e-7 | 32/32 | 32/32 |
| full Q8 | 2.384e-6 | 2.861e-6 | 1.788e-6 | 1.043e-7 | 32/32 | 32/32 |
| full Q4_0 | 2.056e-6 | 2.861e-6 | 1.758e-6 | 8.941e-8 | 32/32 | 32/32 |

The audit also checks batches of 16 and 32 with uneven prompt and generation lengths. For each of the three full-size formats, the loopback server returned the correct health and model records. Greedy and seeded responses had byte-identical UTF-8 content in JSON and reassembled SSE, with equal usage counts and finish reasons. Streaming event envelopes and request IDs differ by design.

## What runs on the device

- [Packing](src/gpu/weights.rs) combines Q/K/V rows and their scale planes once. BF16 pairs retain their upper float bits. Q8 uses four signed bytes per word with an FP32 row scale. Q4_0 stores 16 nibble bytes and one FP16 scale per 32 weights in the file's separate aligned planes. Each nibble byte covers columns `i` and `i + 16`. Scales use the low or high half of a 32-bit word. Matrix weights remain packed in device storage.
- [GEMV](src/gpu/gemv.wgsl) assigns one 32-thread group to an output row. The [batched path](src/gpu/gemm.wgsl) reuses activation and weight vectors across four output features and four or eight inputs. Accumulation uses FP32. Subgroups accelerate supported adapters. A shared-memory implementation covers adapters without the required subgroup operations.
- [The dispatch plan](src/gpu/plan.rs) executes embedding, RMSNorm, QK-Norm, RoPE, causal GQA, SwiGLU, depth anchors and value routing. The full model uses Static Engram at layer indices 2 and 12 and SharedSemBank at 4, 8 and 12. CopyDoc attends to the previous source key, reads the source value and applies Witness, ConfidenceGuard, optional Bayesian evidence and EchoGuard.
- One prompt upload carries lane metadata, IDs, stop masks and the position-indexed SplitMix64 numerators used for sampling. A normal decode cycle records one compute pass and one copy in one command encoder. It submits once and reads a single 32-bit word per lane. The low half is the first ID. A nonzero high half contains an accepted second ID plus one. GPU logits, hidden vectors, KV and pointer history stay resident. The explicit verification path additionally downloads diagnostic buffers.
- The [sampler](src/gpu/sample.wgsl) quantizes relative weights in units of 2^-46 and uses weighted radix selection, stable ID ties and an inverse CDF in token order. Sampled batches use the same fused multiply-add order for every input row. A regression test replays a near-boundary Q8 draw with eight batch widths from 1 to 16. Speculative verification compares the proposal with the main model's actual greedy or sampled result. Only the committed tail advances the cursor, alignment, fence, evidence and previous hidden vector. The next write overwrites any rejected KV slots.
- KV capacity is reserved per layer for the longest request in the batch and reused across compatible requests. Prompt tiles process up to 64 rows. Plain prefill skips vocabulary projections when no lane needs a next-token distribution. Bayesian prefill observes every teacher token.

## Verification and limits

`verify --device vulkan` builds an independent same-format CPU reference locally. Supplying `--ref` adds the existing PyTorch reference checks. The audit compares all vocabulary scores for 20 prompt positions and the next 31 prefixes. It checks 32 greedy IDs and 32 sampled IDs per image, with and without speculation. Sampling uses temperature 1.2, top-p 0.95 and seed 42. A separate branch test forces both correct proposals and rejected document starts through the actual verifier. After each decision it compares all committed KV layers, draft KV, CopyDoc entries, Witness alignment, hidden state and control words bit for bit with serial GPU execution.

The hardware tests cover Windows Vulkan and DX12 on the RX 7900 XTX. The Q4_0 context test includes a 2,040-token prompt followed by eight generated tokens. A separate deterministic test model accepts three proposals in seven tokens and requires exactly four submissions and 16 bytes of readback. Other vendors, Linux and Metal require testing on their own hardware. This audit establishes parity on the supplied fixtures. Other checkpoints may differ at near-tied semantic routes, greedy decisions or sampling boundaries.

The backend accepts batches of 1–64, contexts up to 2,048 tokens, up to 64 transformer layers and single or disabled CopyDoc. [Dimension checks](src/gpu/layout.rs) enforce the supported vector widths and memory limits. The device must support 80 bytes of push constants and a storage binding large enough for the packed weights. The CPU engine remains available for unsupported model shapes.

## Reproducing the audit

Place the six images in `models/{small,full}/{bf16,q8,q4_0}.bin`. Run the following from the crate directory with Python 3.11 or later and the Rust toolchain.

```sh
python -B check_vulkan.py --exe bin/windows-x86_64/kora-rs-vulkan.exe --models models --build-checks --quiet-gpu --out audit_vulkan.json
```

On Windows, `--quiet-gpu` checks independent PDH counters before and during each benchmark. Omit it on other operating systems or to run under the current load. Each command has a five-minute limit for finding a quiet interval.

The optional `--step10-references` flag reads the supplied `small/reference-bf16.json`, `small/reference-q8.json` and the Q4_0 `ref.json` files in both directories. The optional `--cuda-tests` flag also requires the CUDA toolkit, CUDA runtime, cuBLAS libraries and a compatible host compiler. To compare the default build with an earlier version, pass its executable and saved `cargo tree` output through `--original-cpu-exe` and `--original-cpu-tree`.

The CPU-only release matched the original 1,557,504-byte executable size and dependency tree. Rust tests passed for the CPU, Vulkan, CUDA and CUDA simulator builds. CUDA tests here cover compilation and the existing host tests. No NVIDIA hardware inference was run.

The packaged executable was built for `x86_64-pc-windows-msvc` with `-Ctarget-feature=+crt-static` and build paths remapped. Its SHA-256 digest and each model's digest are recorded in the audit. No cloud compute was used.
