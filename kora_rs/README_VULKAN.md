# Native GPU inference for kora-rs

[Windows x86-64 release binary](https://github.com/SizRex/kora/releases) | [RDNA 3 measurements](audit_vulkan_rdna3.json) | [Reproduction script](check_rdna3.py)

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

## RX 7900 XTX results, December 24, 2026

Measured locally with Vulkan, AMD 26.12.1 (LLPC), a Ryzen 7 9800X3D and Rust 1.98.1. All six model digests match the [prior audit](audit_vulkan.json). The full KORA1 fixtures contain 189,108,388 synthetic parameters. These timings measure execution speed and numerical behavior. Trained-model quality and MTP acceptance need a trained checkpoint.

Each throughput cell shows **median / mean aggregate output tokens per second**. The baseline is the original 7,502,848-byte baseline binary (`a1e7332`) re-run on the same host. The last column is peak process dedicated memory in MiB for the optimized binary.

| Format | Workload | Before | After | Median gain | Peak MiB |
|---|---|---:|---:|---:|---:|
| BF16 | B1 | 1,030.5 / 1,029.8 | 1,469.7 / 1,469.4 | +42.6% | 398.25 |
| BF16 | B1 + MTP | 877.5 / 875.7 | 1,255.6 / 1,252.0 | +43.1% | 398.25 |
| BF16 | B32 | 13,404.4 / 13,410.4 | 18,918.0 / 18,962.6 | +41.1% | 853.77 |
| Q8 | B1 | 1,218.6 / 1,216.8 | 1,895.7 / 1,897.0 | +55.6% | 219.99 |
| Q8 | B1 + MTP | 1,003.6 / 1,007.9 | 1,594.4 / 1,594.9 | +58.9% | 219.99 |
| Q8 | B32 | 14,118.4 / 14,086.2 | 20,191.3 / 20,220.1 | +43.0% | 675.51 |
| Q4_0 | B1 | 1,307.1 / 1,341.3 | 2,494.1 / 2,495.8 | +90.8% | 138.74 |
| Q4_0 | B1 + MTP | 1,129.2 / 1,134.3 | 1,935.0 / 1,930.4 | +71.4% | 138.74 |
| Q4_0 | B32 | 14,334.3 / 14,321.7 | 20,016.6 / 20,040.4 | +39.6% | 594.26 |

Each command used three timed repetitions after warmup. Each lane started with eight prompt tokens. B1 emitted 64 tokens per repeat, B32 emitted 384 per lane. Timing includes encoding, queue submission, synchronization and token readback. It excludes model upload, shader compilation, warmup and prompt prefill. The synthetic MTP head accepted zero proposals in this series. The speculative outputs still matched greedy decoding exactly.

The paired driver alternates which executable runs first. Windows PDH recorded dedicated memory every 10 ms and sampled external engine load before and during each command. A run is retried above 10% external load. This filter excludes fixed-function video engines and records Windows System copy traffic separately because it includes uploads. No throughput threshold selects runs.

### GPU timestamps

Each cell gives **before / after microseconds** for one decode iteration, including all lanes. These are separate two-timestamp measurements of the compute pass. The [JSON report](audit_vulkan_rdna3.json) also contains per-stage, per-kernel, host and prefill timings from dedicated diagnostic passes. Timestamps after every dispatch increase serialization. Do not sum those stage times to predict production latency.

| Format | B1 | B1 + MTP | B32 | After dispatches B1 / MTP / B32 |
|---|---:|---:|---:|---:|
| BF16 | 795.0 / 575.0 | 943.5 / 688.5 | 2376.2 / 1547.2 | 150 / 184 / 166 |
| Q8 | 623.4 / 425.8 | 749.4 / 524.4 | 2172.2 / 1441.6 | 150 / 184 / 166 |
| Q4_0 | 475.3 / 300.6 | 637.1 / 398.7 | 2186.8 / 1459.3 | 166 / 185 / 166 |

The original plan used 182 dispatches for a greedy iteration and 202 for a speculative iteration. The feed-forward projections dominated B1 for wide formats. For Q4_0, attention, depth routing, and normalization were also significant. B32 spent most of its time on feed-forward matrices and the strided KV cache. The head-major layout brought attention from roughly 550 to 286-288 microseconds per B32 iteration in the dispatch profiles.

Counting 146,823,489 main-decode dense projection elements per token gives an after rate of 5.56, 5.93 and 5.88 useful TFLOP/s at B32 for BF16, Q8 and Q4_0. Multiplying the corresponding packed matrix sizes by B1 median throughput gives 432, 280 and 206 GB/s under a one-read assumption. These estimates omit unprojected tables, draft weights, cache reuse, interpolation and attention work. Physical DRAM traffic was not measured.

## Execution plan

- Wgpu reported subgroup widths 32-64 and in-pass timestamp support. The tuned path targets the tested Vulkan AMD device ID 0x744c. Other adapters keep the original subgroup or shared-memory paths. Set `KORA_GPU_PORTABLE=1` to skip AMD-specific kernels or `KORA_GPU_SHARED=1` to force shared reductions. The default CPU build has no wgpu dependencies.
- [Packing](src/gpu/weights.rs) keeps the original BF16 pairs, Q8 bytes with FP32 row scales, and Q4_0 nibbles with FP16 block scales. Q/K/V rows and scale planes are combined on upload. The [one- and two-token kernels](src/gpu/project.wgsl) reuse vector activations across the two halves of SwiGLU. The BF16 and Q8 single-row paths also fuse the post-attention RMSNorm. Q4_0 was faster with a separate RMSNorm. Wider quantized weight loads were measured and dropped after slowing down B1.
- The [split-K projection](src/gpu/split.wgsl) divides each long FFN row over 128 threads. [Tiled GEMM](src/gpu/lds.wgsl) uses 16 KiB of workgroup memory for 8 by 8 results with 256 inner columns per stage. Large quantized up and LM projections use a [register tile](src/gpu/quad.wgsl). Computation stays in FP32. Seeded batches use the portable projection reduction order to protect draws near CDF boundaries.
- [Attention](src/gpu/attention64.wgsl) processes 32 scores at a time with an eight-position tail. Keys and values use contiguous per-head planes. Bounds, BOS cuts and draft cursor rules are unchanged. Depth routes specialize the one to four live anchors. [Semantic selection](src/gpu/rank.wgsl) ranks the four candidates from each wave with stable index ties.
- [The runtime](src/gpu/device.rs) records the next command buffer during the current GPU iteration. The host checks tokens and cancellation before submitting that buffer. It never advances an extra token. Each submitted decode iteration has one compute pass, one submission and one 32-bit readback per lane. The low half holds the committed ID and a nonzero high half holds the accepted second ID plus one.
- Plain prefill skips vocabulary projections when no lane needs a next-token distribution. Bayesian prefill observes every teacher token. Only a committed prefix can advance the cursor, CopyDoc alignment, fence, evidence or hidden tail. Rejected slots are overwritten.

### Source guide

| Area | Local files |
|---|---|
| Request loop and command recording | [mod.rs](src/gpu/mod.rs), [device.rs](src/gpu/device.rs), [plan.rs](src/gpu/plan.rs) |
| Shader compilation and profiling | [kernels.rs](src/gpu/kernels.rs), [profile.rs](src/gpu/profile.rs), [audit.rs](src/gpu/audit.rs) |
| Packed projections | [project.wgsl](src/gpu/project.wgsl), [split.wgsl](src/gpu/split.wgsl), [tile_io.wgsl](src/gpu/tile_io.wgsl), [lds.wgsl](src/gpu/lds.wgsl), [quad.wgsl](src/gpu/quad.wgsl) |
| Attention and reductions | [common.wgsl](src/gpu/common.wgsl), [block.wgsl](src/gpu/block.wgsl), [head_shared.wgsl](src/gpu/head_shared.wgsl), [attention64.wgsl](src/gpu/attention64.wgsl) |
| Routing and memory | [norm.wgsl](src/gpu/norm.wgsl), [memory.wgsl](src/gpu/memory.wgsl), [rank.wgsl](src/gpu/rank.wgsl) |

## Verification

The default 51-position trace uses a ragged projection. Additional traces cap each tile at 1, 2 and 32 positions to exercise the optimized kernels. Every raw LM logit, mixed log probability and MTP logit is compared with the same-format CPU engine. Maximum absolute differences below are the worst over all four traces.

| Fixture | Raw LM | Mixed | MTP | Greedy, speculative and seeded |
|---|---:|---:|---:|---|
| small/bf16 | 3.576e-07 | 1.431e-06 | 3.278e-07 | 32/32 each |
| small/q8 | 3.576e-07 | 9.537e-07 | 2.980e-07 | 32/32 each |
| small/q4_0 | 4.172e-07 | 1.192e-06 | 2.980e-07 | 32/32 each |
| full/bf16 | 2.444e-06 | 2.861e-06 | 1.878e-06 | 32/32 each |
| full/q8 | 2.503e-06 | 3.338e-06 | 1.837e-06 | 32/32 each |
| full/q4_0 | 2.265e-06 | 2.861e-06 | 1.848e-06 | 32/32 each |

- Seeded sampling uses temperature 1.2, top-p 0.95 and seed 42, with and without MTP. Both ordinary and Bayesian rollback tests force acceptance and rejected document starts. The snapshot compares all committed layer and draft KV, CopyDoc, Witness, hidden, and control words bit-for-bit with serial GPU execution. CPU comparisons use exact tokens and the reported numeric tolerances.
- Ragged batches of 16 and 32 passed on all six models. The full Q8 boundary draw was repeated at eight batch widths. The Q4_0 context check includes a 2,040-token prompt plus eight outputs. Each full-size format passed loopback health, model listing and JSON versus reassembled SSE content, usage and finish-reason checks. Direct DX12, forced shared and portable Vulkan checks passed for all six images.
- Rust passed 27 default tests, 29 Vulkan tests and 31 CUDA simulator tests. Clippy passed with warnings denied for all targets in all three modes. The default CPU size remained 1,557,504 bytes. Its executable code section and dependency tree were identical. Only PE timestamps and the CodeView GUID changed between builds. Cargo.lock SHA-256 stayed `820362b0b099406a3617909775da1be2d60f7c17fe36784311168e6b9fa2c669`.
- The Windows executable uses static CRT linkage. The report includes both executable digests, fixture digests, source digests and raw repetitions. This validation covers the local AMD Windows host. Linux, Metal, other GPU families and real NVIDIA hardware were not measured here.

## Reproduction

Use the original Step 10 input tree with `small` and `full` subdirectories and `bf16.bin`, `q8.bin`, `q4_0.bin` in each. The fixture and Cargo build directories are transient. Run one hardware workload at a time from the crate directory with Python 3.11 or newer.

```powershell
$models = ".\models"
$before = ".\bin\windows-x86_64\kora-rs-vulkan-baseline.exe"
python -B check_rdna3.py --models $models --before $before --out paired.json
python -B check_rdna3.py --models $models --profile dispatch pass --out timestamps.json
python -B check_rdna3.py --models $models --qualify --out qualification.json
cargo test --locked
cargo test --locked --features vulkan
cargo test --locked --features cuda-sim
cargo clippy --locked --all-targets --features vulkan -- -D warnings
```

For manual diagnostics, set `KORA_GPU_PROFILE=dispatch` or `KORA_GPU_PROFILE=pass` before `bench`. The output under `gpu.profile` covers the last request only. Unset the variable before timing throughput. The original executable predates profiling. Its baseline stage profile came from an instrumented build of the original plan. A normal run allocates no query buffers. To select a diagnostic trace width, set `KORA_GPU_VERIFY_TILE` to an integer from 1 to 64 before `verify`.

The GPU backend supports 1-64 lanes, contexts up to 2,048, at most 64 layers and single or disabled CopyDoc. See [layout checks](src/gpu/layout.rs) for alignment constraints. The adapter needs 80 bytes of push constants and a binding large enough for the packed model. No cloud compute or remote data was used.
