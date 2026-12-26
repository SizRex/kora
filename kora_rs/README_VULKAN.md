# Native GPU inference for kora-rs

[GitHub Releases (`v0.1.0`)](https://github.com/SizRex/kora/releases/tag/v0.1.0) | [Pass 2 clean measurements](audit_vulkan_pass2_clean.json) | [Pass 1 archive](audit_vulkan_rdna3.json) | [Initial audit](audit_vulkan.json)

Use a KORA1 model and a working graphics driver. The executable contains its WGSL kernels and statically links the Windows C runtime. No Vulkan SDK, GLSL compiler, CUDA installation, Python environment or separate model tokenizer is needed for inference.

## Current build or published executable

In PowerShell from `kora_rs/`, put the published `kora-rs-windows-x86_64-vulkan.exe` and `kora-150m-rlvr-q8.bin` from [v0.1.0](https://github.com/SizRex/kora/releases/tag/v0.1.0) in this directory. Verify their hashes before opening either file. For a local build, use the build command below and set `$exe = "./target/release/kora-rs.exe"` instead of the release executable and its hash check. The model check applies to both routes.

```powershell
$exe = "./kora-rs-windows-x86_64-vulkan.exe"
$model = "./kora-150m-rlvr-q8.bin"
if ((Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash -ne "1e99df6082926ffbf209251be13f9958ad9e05bc8f228a7b0a6faa9be72c62b9") { throw "Expected the published Pass 2 executable" }
if ((Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash -ne "59195d14acb334a6da4fed18fada20b985aaa6d6d4a2ec93ea168f002950f4de") { throw "RLVR Q8 checksum mismatch" }
& $exe verify --device vulkan --model $model --max-tokens 32
& $exe bench --device vulkan --model $model --batch 1 --max-tokens 64 --repeat 3 --spec
& $exe bench --device vulkan --model $model --batch 1 --max-tokens 64 --repeat 3 --spec --prompt "Write a Python function that returns the sum of two integers."
& $exe bench --device vulkan --model $model --batch 32 --max-tokens 384 --repeat 3
```

## Release provenance

The annotated [v0.1.0 tag](https://github.com/SizRex/kora/tree/v0.1.0) resolves to `23d85db9539a0a45be038d5b63c742d5e73afd03` (Pass 1, source tree `100a0529…`). The [Pass 2 source commit](https://github.com/SizRex/kora/commit/4eb377eca8ad1e94b65c108d7ecc184d56ba2a8c) is `4eb377e` (tree `3214aacf…`). The Windows Vulkan asset was replaced after the tag. Its 7,651,840-byte Pass 2 SHA-256 is `1e99df6082926ffbf209251be13f9958ad9e05bc8f228a7b0a6faa9be72c62b9`. It matches the `after` digest in the [clean report](audit_vulkan_pass2_clean.json) and the [published checksums](https://github.com/SizRex/kora/releases/download/v0.1.0/SHA256SUMS.txt). Older downloads may still carry the Pass 1 digest below.

A Windows rebuild uses Rust 1.98.1, the locked dependencies, `RUSTFLAGS=-C target-feature=+crt-static` and `cargo build --release --locked --features vulkan` at the Pass 2 commit. Compiler and PE metadata can change the binary digest. Retain the old tag. The next release should pin Pass 2 sources immutably, archive the CI recipe and attach [third-party notices](THIRD_PARTY_NOTICES.md).

## Building and choosing a device

```sh
cargo build --release --locked --features vulkan
cargo test --features vulkan
cargo clippy --features vulkan -- -D warnings
cargo test
```

For the Windows GPU artifact set the Rust `target-feature` option to `+crt-static` for that build only. A plain `cargo build --release --locked` produces the CPU executable.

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

## Pass 2 on Radeon RX 7900 XTX

The Pass 2 binary (`kora-rs-windows-x86_64-vulkan.exe`, `7,651,840` bytes on [GitHub Releases `v0.1.0`](https://github.com/SizRex/kora/releases/tag/v0.1.0)) keeps FP32 activations, accumulators and KV. At B1 the full model now uses **102 greedy dispatches per token** and **125 per speculative cycle**. At B32 it uses 144 greedy dispatches per iteration. Pass 1 needed 166 / 185 / 166 respectively for Q4_0 and 150 / 184 / 166 for BF16 and Q8. The Windows build uses pure Rust, wgpu 27 and embedded WGSL compiled by Naga.

These are local measurements with AMD 26.12.1 (LLPC), a Ryzen 7 9800X3D and Rust 1.98.1. Pass 1 is the preserved 7,573,504-byte executable, digest `f372b0305e447e5f6b7c769392bdc70f5f152aec241093130d354ae2286d1c9d`.

### Clean uncontended results (idle RX 7900 XTX)

Measured on an idle GPU with alternating Pass 1 / Pass 2 order and 3 timed repetitions per case ([`audit_vulkan_pass2_clean.json`](audit_vulkan_pass2_clean.json)). B1 generated 64 tokens and B32 generated 384 per lane. Medians use three timed repetitions. Each `bench.bit_exact` check compares ordinary and speculative output IDs on the selected backend. CPU parity comes from separate verification cases. The clean timing report does not include CPU hashes per run.

#### Trained `Kora-150M RLVR` (`189.1M` parameters)

| Format | Workload | Pass 1 median (tok/s) | **Pass 2 median (tok/s)** | Gain | Accepted / offered (3 reps) |
|---|---|---:|---:|---:|---:|
| BF16 | B1 (standard prefix) | 1,483.7 | **1,753.8** | +18.2% | - |
| BF16 | B1 + MTP (standard prefix) | 2,385.0 | **2,801.8** | +17.5% | 90 / 102 (88.2%) |
| BF16 | B1 / B1 + MTP (text prompt) | 1,483.7 / 2,292.0 | **1,749.3 / 2,701.3** | +17.9% / +17.9% | 87 / 102 (85.3%) |
| Q8 | B1 (standard prefix) | 1,929.8 | **2,410.9** | +24.9% | - |
| Q8 | B1 + MTP (standard prefix) | 2,836.1 | **3,557.5** | +25.4% | 84 / 108 (77.8%) |
| **Q8** | **B1 / B1 + MTP (text prompt)** | 1,926.9 / 2,945.0 | **2,386.3 / 3,598.0** | +23.8% / **+22.2%** | **87 / 102 (85.3%)** |
| Q8 | B32 | 20,280.3 | **22,045.0** | +8.7% | - |
| Q4_0 | B1 (standard prefix) | 2,518.4 | **3,659.0** | **+45.3%** | - |
| Q4_0 | B1 + MTP (standard prefix) | 3,328.0 | **4,318.9** | +29.8% | 75 / 117 (64.1%) |
| **Q4_0** | **B1 / B1 + MTP (text prompt)** | 2,546.3 / 3,862.1 | **3,559.6 / 4,946.3** | +39.8% / **+28.1%** | **90 / 102 (88.2%)** |
| Q4_0 | B32 | 20,177.3 | **22,367.8** | +10.9% | - |

#### Synthetic `189.1M` & Long Context (`2,048` positions)

| Format | Workload | Pass 1 median (tok/s) | **Pass 2 median (tok/s)** | Gain |
|---|---|---:|---:|---:|
| BF16 | B1 / B1 + MTP / B32 | 1,452.5 / 1,231.9 / 18,815.5 | **1,727.2 / 1,476.7 / 21,248.9** | +18.9% / +19.9% / +12.9% |
| Q8 | B1 / B1 + MTP / B32 | 1,882.7 / 1,577.4 / 19,030.9 | **2,400.5 / 1,956.4 / 19,009.4** | +27.5% / +24.0% / -0.1% |
| Q4_0 | B1 / B1 + MTP / B32 | 2,503.7 / 1,940.8 / 19,929.0 | **3,632.5 / 2,639.6 / 22,238.7** | **+45.1%** / +36.0% / +11.6% |
| **Q4_0** | **Long context B1 (1,984 tokens)** | 940.3 | **2,047.1** | **+117.7% (2.18x)** |
| **Q4_0** | **Long context B1 + MTP (1,984 tokens)** | 728.0 | **1,639.0** | **+125.1% (2.25x)** |

**Earlier shared-desktop series (for historical reference).** Another application held about 3.2 GiB of dedicated memory and used several CPU cores during the initial Pass 2 audit below; the uncontended table above supersedes those absolute rates.

### Controls before desktop contention

These synthetic measurements came from development builds. The B1 and MTP columns use seven repetitions of the fused injection build. B32 uses three repetitions of the ordered projection build. The separate routed Q4_0 trial reached 3,608.8 tokens/s at B1. The uncontended table above reports the final executable.

| Format | B1 median | B1 + MTP median | B32 median |
|---|---:|---:|---:|
| BF16 | 1,701.2 | 1,444.2 | 21,180.3 |
| Q8 | 2,341.3 | 1,926.3 | 21,445.5 |
| Q4_0 | 3,554.5 | 2,639.2 | 22,102.4 |

### Paired results under desktop contention

Each rate is **median / arithmetic mean in aggregate output tokens per second**. Gains divide paired medians. Peak memory is per-process dedicated GPU memory in MiB for Pass 1 / Pass 2. Windows PDH samples memory every 10 ms. The harness checks external engine activity before and during a command, excludes fixed-function video and tracks System copy traffic separately. The before/after order alternates by case.

Each executable ran three timed repetitions per case after warmup. The standard prefix has eight IDs per lane. B1 emitted 64 tokens and B32 emitted 384 per lane. Wall time includes encoding, submissions, waiting, readback and final drains. It excludes model upload, shader compilation, warmup and prompt prefill. MTP acceptance counts proposals per repetition. Every timed speculative run also checked all its output IDs against ordinary Vulkan decoding. Pass 2 recorded zero CPU sampling checks and zero replay corrections in every timed throughput case.

### Synthetic KORA1, 189,108,388 parameters

The six Step 10 input digests matched [the original audit](audit_vulkan.json). All throughput measurements below use the full-size fixtures. The synthetic MTP head accepted zero proposals.

| Format | Workload | Pass 1 | Pass 2 | Median gain | Peak MiB, 1 / 2 |
|---|---|---:|---:|---:|---:|
| BF16 | B1 | 1,001.9 / 1,001.8 | 1,185.4 / 1,188.4 | +18.3% | 398.25 / 398.50 |
| BF16 | B1 + MTP | 837.8 / 852.9 | 948.8 / 949.8 | +13.2% | 398.25 / 398.50 |
| BF16 | B32 | 13,679.6 / 13,717.7 | 15,764.6 / 15,656.1 | +15.2% | 853.77 / 860.52 |
| Q8 | B1 | 1,323.8 / 1,320.3 | 1,856.4 / 1,891.7 | +40.2% | 219.99 / 220.24 |
| Q8 | B1 + MTP | 1,143.7 / 1,139.3 | 1,281.5 / 1,284.3 | +12.0% | 219.99 / 220.24 |
| Q8 | B32 | 14,250.8 / 14,292.9 | 14,677.5 / 14,925.7 | +3.0% | 675.51 / 682.13 |
| Q4_0 | B1 | 1,516.0 / 1,520.6 | 2,388.9 / 2,429.3 | +57.6% | 138.74 / 138.99 |
| Q4_0 | B1 + MTP | 1,241.0 / 1,255.6 | 1,763.4 / 1,758.8 | +42.1% | 138.74 / 138.99 |
| Q4_0 | B32 | 13,938.5 / 13,747.9 | 15,906.7 / 16,081.7 | +14.1% | 594.26 / 600.88 |

### Trained Kora-150M RLVR

The standard prefix is deliberately repetitive. Acceptance and speed depend on the input. All three checkpoints were opened read-only and hashed again after the runs. Separate historical checks reported identical CPU greedy, Vulkan greedy and Vulkan MTP 64-token outputs on the two tested prefixes. Timing records alone establish only same-backend speculative parity.

| Format | Workload | Pass 1 | Pass 2 | Median gain | Peak MiB, 1 / 2 | Accepted / offered |
|---|---|---:|---:|---:|---:|---:|
| BF16 | B1 | 1,068.3 / 1,059.0 | 1,290.3 / 1,280.8 | +20.8% | 398.25 / 398.50 | - |
| BF16 | B1 + MTP | 1,637.3 / 1,642.5 | 1,876.0 / 1,883.0 | +14.6% | 398.25 / 398.50 | 30 / 34 (88.24%) |
| Q8 | B1 | 1,348.1 / 1,348.8 | 1,705.0 / 1,701.0 | +26.5% | 219.99 / 220.24 | - |
| Q8 | B1 + MTP | 2,084.1 / 1,977.7 | 2,486.7 / 2,490.0 | +19.3% | 219.99 / 220.24 | 28 / 36 (77.78%) |
| Q8 | B32 | 13,189.3 / 13,239.2 | 16,041.4 / 15,675.3 | +21.6% | 675.51 / 682.13 | - |
| Q4_0 | B1 | 1,539.9 / 1,556.8 | 2,308.6 / 2,311.1 | +49.9% | 138.74 / 138.99 | - |
| Q4_0 | B1 + MTP | 2,059.7 / 2,059.2 | 2,666.7 / 2,671.5 | +29.5% | 138.74 / 138.99 | 25 / 39 (64.10%) |
| Q4_0 | B32 | 14,439.4 / 14,513.6 | 15,725.8 / 15,659.7 | +8.9% | 594.26 / 600.88 | - |

The second series used a plain prompt without chat formatting. It read "Write a Python function that returns the sum of two integers." These timings cover 64 output tokens with stops disabled.

| Format | Workload | Pass 1 | Pass 2 | Median gain | Peak MiB, 1 / 2 | Accepted / offered |
|---|---|---:|---:|---:|---:|---:|
| BF16 | B1 | 1,080.4 / 1,089.2 | 1,240.2 / 1,248.2 | +14.8% | 406.25 / 406.50 | - |
| BF16 | B1 + MTP | 1,596.5 / 1,601.5 | 1,923.9 / 1,932.8 | +20.5% | 406.25 / 406.50 | 29 / 34 (85.29%) |
| Q8 | B1 | 1,269.0 / 1,269.9 | 1,626.1 / 1,639.0 | +28.1% | 227.99 / 228.24 | - |
| Q8 | B1 + MTP | 1,981.4 / 1,982.3 | 2,378.6 / 2,409.9 | +20.0% | 227.99 / 228.24 | 29 / 34 (85.29%) |
| Q4_0 | B1 | 1,692.3 / 1,688.1 | 2,518.0 / 2,489.2 | +48.8% | 146.74 / 146.99 | - |
| Q4_0 | B1 + MTP | 2,593.3 / 2,447.9 | 3,162.9 / 3,168.3 | +22.0% | 146.74 / 146.99 | 30 / 34 (88.24%) |

### Longer prefixes and streaming

The long synthetic Q4_0 run emitted 1,984 tokens after the same eight input IDs. A separate correctness test fills the entire 2,048-position context with 2,040 inputs and eight outputs.

| Format | Workload | Pass 1 | Pass 2 | Median gain | Peak MiB, 1 / 2 |
|---|---|---:|---:|---:|---:|
| Q4_0 | B1 | 668.2 / 668.9 | 1,374.0 / 1,382.9 | +105.6% | 202.74 / 202.99 |
| Q4_0 | B1 + MTP | 479.2 / 486.2 | 1,147.4 / 1,140.9 | +139.4% | 202.74 / 202.99 |

The one-token RLVR Q8 loopback SSE check used MTP, three warmup requests and 51 timed requests. Median request-to-first-content time was 5.927 ms on Pass 1 and 6.151 ms on Pass 2. The corresponding means were 15.252 and 14.590 ms. These measurements include HTTP and prompt processing.

### GPU timestamps

Each cell gives **Pass 1 / Pass 2 microseconds per decode iteration** at the standard lengths. The diagnostic uses only two timestamps per compute pass. It runs one cycle per submission to reuse a single timestamp buffer. A production run may combine multiple cycles. Per-dispatch diagnostics introduce extra synchronization and are unsuitable for estimating wall time.

| Format | B1 | B1 + MTP | B32 |
|---|---:|---:|---:|
| BF16 | 849.8 / 715.0 | 951.4 / 905.5 | 2123.6 / 1995.5 |
| Q8 | 554.8 / 558.6 | 682.9 / 654.9 | 1955.4 / 1567.7 |
| Q4_0 | 457.1 / 291.2 | 569.9 / 464.4 | 1949.1 / 1716.0 |

## Implementation and measured tradeoffs

Hardware specialization requires a Vulkan AMD adapter with device ID 0x744c and subgroup reductions. Other adapters keep portable kernels. The optimized projections target width 768, FFN 2,560 and head size 64. `KORA_GPU_PORTABLE=1` disables AMD specialization. `KORA_GPU_SHARED=1` forces the workgroup reduction path.

- **V1.** The [runtime](src/gpu/device.rs) uses two readback slots and waits on the older submission index. A normal request starts with two cycles and can grow to eight, bounded by the 64-word output prefix, remaining lengths and worst-case MTP acceptance. Each cycle returns four bytes per lane. For the 64-token B1 run the device needed 10 submissions and 256 readback bytes. B32 needed 192 submissions and 49,152 bytes for 384 cycles. A stop set allows at most one queued idle cycle, drained and checked before return. [Streaming](src/gpu/mod.rs) submits one cycle at a time and waits for the token sink before submitting the next. Cancellation can occur between the two IDs of an accepted pair. The first stream command is recorded during prefill. Up to four prefix tiles can be in flight, which may increase B32 peak dedicated memory slightly. A one-token MTP request skips proposal scoring but still updates draft KV. Its committed state matches the two-row verifier bit-for-bit.
- **V2.** The [planner](src/gpu/plan.rs) combines input bookkeeping, embeddings and Engram. Each fusion eliminates a dispatch and its intervening wgpu dependency. Remaining dispatches keep the storage barriers required for ordered access to shared scratch. [RMS projections](src/gpu/rms_project.wgsl) reuse a normalized row or a pair across several output waves. [Routing](src/gpu/route_pre.wgsl) and memory injection read immutable residuals and publish into separate scratch slots. Full head-sized QKV workgroups reduced dispatch count but slowed execution. Moving RoPE into [attention](src/gpu/attention64.wgsl) kept the original projection parallelism. Draft prediction and draft KV-only updates share the same standalone rotation to avoid a one-bit difference observed on trained data. The [tail](src/gpu/greedy.wgsl) overlaps CopyDoc work with LM partitioning and commits eligible greedy rows in the same dispatch.
- **V3.** FP32 split attention uses 128-position segments for long, narrow requests. The merge combines maxima, masses and unnormalized values in fixed order. Long greedy selection indexes CopyDoc candidates by bitmap, checks complete IDs after collisions and accumulates contributions in source order. [Grouped online attention](src/gpu/attention_gqa.wgsl) reuses each KV load across three queries at 48-64 lanes. It gave no consistent B1 or B32 benefit. The cache format is unchanged.
- **V4.** The device requests the adapter workgroup storage limit, 32 KiB here. The proposed 32-by-32 tile left only 24 workgroups on an FFN down projection. It and the extra split-K combine were slower. The [selected panels](src/gpu/panel.wgsl) use four output features. Q4_0 unpacks each weight once for 32 sequences across all 768 columns. BF16 and Q8 use 16 sequences and 256 columns per stage. Q8 keeps the register tile for up and vocabulary projections. Long FFN rows retain the original 8-by-8 tile. B32 throughput remains below the projected 30,000-41,000 tokens/s.
- **V5.** [Packed loads](src/gpu/unpack.wgsl) mask nibbles before `unpack4xU8` and apply the original scale in FP32. Assigning a complete block per lane and four output rows per wave was slower. No activation quantization or reduced-precision KV mode was added.

### Sampling and exact rollback

The [seeded projection](src/gpu/ordered.wgsl) follows the CPU's 32-column FMA chains. The [GPU sampler](src/gpu/sample.wgsl) uses 46-bit integer masses and position-indexed SplitMix64 draws. FP32 rounding can still put a draw on opposite sides of a cumulative probability boundary. At a distance below 32 FP32 epsilons in peak-normalized mass, the device tags the ID for a [CPU reference check](src/gpu/boundary.rs) before delivery. This is a bounded numerical heuristic. It cannot prove parity for every possible seed and input.

A confirmed ID continues normally. A discrepancy causes Vulkan to replay the request with the corrected decision. All affected KV and pointer history are rebuilt, the random stream keeps its original indices, and an already delivered prefix is checked without emitting it again. A rare correction can therefore add latency to a seeded request. `gpu.last_request.cpu_cdf_checks` and `sample_replays` expose the counts. Greedy generation and greedy MTP never enter this path.

In the trained Q4_0 regression, seed 42, temperature 1.2 and top-p 0.95 changed the sixteenth ID on Pass 1. One check and one replay recovered the CPU result. Direct sink tests cancelled at positions 1, 15, 16, 17 and 32 with MTP on and off. Both seeded paths on all six standard fixtures used zero checks and zero replays.

## Verification

The four synthetic trace widths are 64, 1, 2 and 32. Each compares 51 rows of raw LM logits, mixed log probabilities, MTP logits, semantic slots and argmax decisions to the same-precision CPU model. Values below are worst absolute differences across the four tuned traces. All six also passed DX12, forced shared and portable Vulkan using the same 5e-6 score gate.

| Fixture | Raw LM | Mixed | MTP | Greedy, MTP, seeded and seeded MTP |
|---|---:|---:|---:|---|
| small/bf16 | 3.576e-7 | 1.431e-6 | 3.278e-7 | 32/32 each |
| small/q8 | 3.576e-7 | 9.537e-7 | 2.980e-7 | 32/32 each |
| small/q4_0 | 4.172e-7 | 1.192e-6 | 2.980e-7 | 32/32 each |
| full/bf16 | 2.265e-6 | 3.338e-6 | 1.907e-6 | 32/32 each |
| full/q8 | 2.503e-6 | 3.338e-6 | 1.837e-6 | 32/32 each |
| full/q4_0 | 2.444e-6 | 2.861e-6 | 1.818e-6 | 32/32 each |

The additional trained traces have larger absolute score differences than the synthetic gate. Their per-head maxima are identical in the two binaries and below the existing `verify` tolerance of 1e-4. The table shows each maximum against CPU, common to Pass 1 and Pass 2.

| RLVR | Raw LM | Mixed | MTP | Standard verification |
|---|---:|---:|---:|---|
| BF16 | 2.670e-5 | 2.670e-5 | 3.815e-5 | 32/32 each |
| Q8 | 2.670e-5 | 3.433e-5 | 3.433e-5 | 32/32 each |
| Q4_0 | 2.480e-5 | 2.289e-5 | 3.052e-5 | 32/32 each |

- Forced accept/reject runs compare the entire committed GPU prefix against serial execution, with and without the Bayesian guard. They cover all layer and draft KV, CopyDoc, Witness, hidden vectors, document boundaries, fences, evidence and control words. A queued early stop is compared bit-for-bit with a non-overlapping stream. The hardware stop test also passed with DX12, forced workgroup reductions and portable Vulkan.
- Ragged B16/B32, eight Q8 sampling widths, B48/B64, context boundaries, a late BOS reset, long-to-short cache reuse, textual stops, sink cancellation, output errors and EchoGuard were exercised. `--device auto` selected Vulkan and fell back to CPU when no compatible GPU backend was allowed.
- Loopback tests covered `/health`, `/v1/models`, `/v1/chat/completions` and `/v1/completions`. CPU and Vulkan returned 48 byte-identical JSON or SSE bodies across the three full synthetic and three trained formats. Requests share a creation second and request index, with optional timings disabled. The comparison includes the original metadata and SSE framing.
- Rust passed 27 default, 31 Vulkan and 31 CUDA-simulator tests. Clippy passed for all targets in all three modes with warnings denied. The 1,557,504-byte CPU executable retained its `.text` hash and dependency tree. Binary differences were confined to PE timestamps and the CodeView GUID. `Cargo.lock` retained SHA-256 `820362b0b099406a3617909775da1be2d60f7c17fe36784311168e6b9fa2c669`.

The archive includes detailed A/B trials for the head-tiled projection, packet loads, shared-memory tiles and grouped attention. Development trials are separate from the final paired rates.

The Vulkan series covered the local Windows AMD host only. Linux and Metal remain untested here. Separate [A100](../benchmarks/kora_rs_a100_bench.json) and [G4](../benchmarks/kora_rs_g4_bench.json) runs cover NVIDIA CUDA.

## Historical Pass 1 to Pass 2 comparison

Use the current-build example above for a single executable. This separate Windows A/B protocol needs the preserved original Pass 1 binary (`f372b0305e447e5f6b7c769392bdc70f5f152aec241093130d354ae2286d1c9d`), the published Pass 2 binary, three released RLVR files (BF16, Q8 and Q4) and the six synthetic fixtures. A fresh clone and today's release omit the original Pass 1 executable. An independently rebuilt binary is a new comparison and will fail the strict historical digest gate.

The [fixture builder and paired harness](check_pass2.py) uses the [Step 10 CPU model generator](check_kora_rs_cpu.py) and the [RDNA 3 timer](check_rdna3.py). The first two commands below can run without a GPU. For fixtures use Python 3.12, PyTorch 2.8.0+cpu, NumPy 2.2.6, tokenizers 0.22.2 and requests. Choose a new fixture directory. Collect the original executables and weights before checking inputs. Run `rerun` only on an idle RX 7900 XTX.

```powershell
python -B check_pass2.py fixtures --models target/step10
$Pair = @("--models", "target/step10", "--release", ".", "--before", "./kora-rs-vulkan-pass1.exe", "--exe", "./kora-rs-windows-x86_64-vulkan.exe")
python -B check_pass2.py check-inputs @Pair
python -B check_pass2.py rerun @Pair --out target/pass2-clean.json
```

The historical runner alternates order and rejects changed executable or fixture digests. It compares speed and acceptance across three timed repetitions. The [clean report](audit_vulkan_pass2_clean.json) records the historical inputs. To qualify a single GPU-enabled binary on synthetic fixtures, run these separately with `$exe` set as above. Use an executable outside Cargo's target directory if enabling build checks.

```powershell
python -B check_vulkan.py --models target/step10 --exe $exe --out target/vulkan-new.json --quiet-gpu
python -B check_rdna3.py --qualify --models target/step10 --exe $exe --out target/qualification.json
```

Set `KORA_GPU_PROFILE=pass` only for diagnostics, then unset it before timing. `KORA_GPU_VERIFY_TILE` accepts widths 1–64.

The [layout checks](src/gpu/layout.rs) allow 1-64 lanes, contexts up to 2,048, at most 64 layers and single or disabled CopyDoc. The adapter needs 80 bytes of push constants and a binding large enough for the packed model.
