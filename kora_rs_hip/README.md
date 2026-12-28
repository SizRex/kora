# kora-rs-hip

Pure-Rust 2024 native GPU training engine for **Kora v5.0 Iso-Param Lean-A** with **automatic AMD ROCm/HIP & NVIDIA CUDA vendor detection** (`--backend auto|hip|cuda`), **zero external Cargo dependencies** (`Cargo.toml` has an empty `[dependencies]` table), and **zero Python runtime**.

`kora-rs-hip` binds directly at runtime via OS dynamic loading (`kernel32` on Windows, `dlopen` on Linux) to either:
- **AMD ROCm 7.2+ (`gfx1100`, RX 7900 XTX):** `amdhip64`, `hiprtc` (`.hip_cache/*.hsaco`), and `rocblas` (256-solution `hipBLASLt` WMMA autotuner); or
- **NVIDIA CUDA 11/12/13 (`sm_80` A100, `sm_89` L4, `sm_90` H100, `sm_100` B200, `sm_120` G4 Blackwell):** `libcuda`/`nvcuda` Driver API, `nvrtc` (`.hip_cache/*.ptx`), and `cublas` (`CUBLAS_COMPUTE_32F` BF16/FP16/FP32 Tensor Cores).

It JIT-compiles **153 GPU kernel entry points** (Wave32 / Warp32, `0` atomics, `0 B` scratch spills on `gfx1100`, native PTX `mma.sync.aligned.m16n8k16` BF16 Tensor Core `FlashGQA` on NVIDIA), replays both the model and optimizer inside CUDA/HIP Graphs, and reads/writes the exact `KBIN0001` checkpoint format shared with [`kora-rs-burn`](../kora_rs_burn/README.md).

## Live RX 7900 XTX Throughput (Kora v5.0 Iso-Param Lean-A)

All rows below were measured live on a single **AMD Radeon RX 7900 XTX (24 GiB)** using real sharded `CorpusV2` data (`arena_16k_4gib` at 1K context and `corpus_v2_32k` at 4K context), BF16 weights/activations with FP32 master parameters and FP32 gradient accumulation, zero AMP overflows, and zero driver resets (TDRs).

| Preset (`Kora v5.0 Lean-A`) | Stored / Active | Micro-batch & Context | Pure-Rust Vulkan (`kora-rs-burn`) | **Pure-Rust Native HIP (`kora-rs-hip`)** | Speedup | GPU VRAM |
|---|---:|---|---:|---:|---:|---:|
| **Arena 25M** | `25.49M / 13.69M` | `B=8 × 1024 × A=4` (32K/step) | `44,794 tok/s` | **`80,585 tok/s`** *(peak `81,463`)* | **1.80×** | `4.69 GiB` |
| **Kora-150M** *(no grad-ckpt)* | `143.79M / 52.04M` | `B=2 × 4096 × A=8` (65K/step) | `21,853 tok/s` | **`41,479 tok/s`** *(peak `42,830`)* | **1.90×** | `9.32 GiB` |
| **Flagship 510M** *(no grad-ckpt)* | `510.2M / 159.9M` | `B=2 × 4096 × A=4` (32K/step) | `9,128 tok/s` | **`18,210 tok/s`** *(peak `18,674`)* | **2.00×** | `20.65 GiB` |
| **Flagship 510M** *(with `--grad-ckpt`)* | `510.2M / 159.9M` | `B=4 × 4096 × A=2` (32K/step) | `8,714 tok/s` | **`12,762 tok/s`** *(Wave 4)* | **1.46×** | `12.55 GiB` |

Raw `rocBLAS` (`hipBLASLt`) peak throughput measured by `bench-m1` on the same card: **111–115 TFLOP/s** BF16 and **117–120.8 TFLOP/s** FP16 (`0.000e0` CPU parity error).

## Architecture & Engineering Highlights

- **Zero dependencies & fast builds:** `cargo build --release` compiles the full engine in ~8–14 seconds with no CMake, PyTorch, or external crates.
- **106+ Wave32 `gfx1100` HIP kernels (0 atomics, 0 B scratch spills):**
  - `src/kernels_core.rs` (`46` kernels): vectorized `float4`/`uint2` BF16 conversions, Zero-Centered RMSNorm, packed `[B, T, 2, D]` `mHC2` + SO(2), `Canon4`, BSHD `ProPE`, `ReLU²`, `KDA` QK prep, `V4` multi-anchor values, `DepthRoute`/`Backout`, `LoopCue`, deterministic `Embed + SkipHashEngram`, and multi-wave `reduce_f32_partials`.
  - `src/kernels_attn.rs` (`15` kernels): BSHD BF16 WMMA & FP32 `FlashGQA` (two Shared Global KV banks via `accum_kv`, LDS `[72]` padding, single-doc half-tile WMMA fixing `<BOS>`-straddle overhead at exact **`0.00e0`** cross-BOS leakage) + 64-channel **Kimi KDA** (`CHUNK=32` WY factorization, LDS-staged forward/reverse scans, `<= 16 KiB` LDS).
  - `src/kernels_moe_ce_optim.rs` (`45` kernels): zero-atomic Top-2 MoE routing/pack/gather/combine/segmented `dW`, 32-key-parallel zero-shuffle FP32 `DualCopyDoc + Witness V5` (`19.3×` backward speedup over the initial port), direct-BF16 online-softmax `Copy-CE`, 2-stage coalesced 32-column `Sinkhorn`, and vectorized `AdamW`/`ZClip-4`/`NorMuon`/`Polar-Express`.
- **Autotuned `hipBLASLt` GEMMs:** `src/rocblas.rs` benchmarks up to 256 `rocblas_gemm_ex_get_solutions` candidates per unique shape (prioritizing negative WMMA solution IDs) and caches winners atomically in `.hip_cache/rocblas_tuned_v2.tsv`, avoiding scalar `BF16×BF16→F32` fallbacks.
- **Static GPU Arena & `hipGraphExec_t`:** `src/arena.rs` pre-allocates fixed 256-byte-aligned addresses so the model runs inside 4 WDDM-safe graph segments (`< 45 ms` each) and `Optim510MHip` captures the entire optimizer step (including dynamic `StepControl` LR/taper/bias rate and Polar-Express batched GEMMs) into a single `hipGraphExec_t` with zero host syncs.
- **Exact Burn MoE load balancing (`commit_load_1d`):** `src/optim.rs` mirrors `kora_rs_burn`'s loss-free MoE router bias controller (`EMA 0.15`, `tanh(2·ema)`, dynamic WSD `bias_rate = 0.025` with cosine tail freeze, zero-mean centering in `[-6.0, +6.0]`) inside the optimizer graph.
- **Crash-safe SHA-256 bit-exact `--resume`:** saves `model.kbin`, `model_optim.kbin` (moments, row EMAs, ZClip-4 state), `model_resume.cursor.json` (lossless `CorpusV2Cursor`), and `model_resume.json` (GPU RNG state + step counter commit marker) atomically. Supports `--stop-at-step N` for staged runs sharing one WSD schedule.

## Verification & Mini-Pretrain Proof

- **Static, CPU & offline CUDA IR gates:** `cargo fmt --check`, `cargo clippy --release --all-targets -- -D warnings` (`0` warnings), `cargo test --release` (**96/96 PASS** in `0.60 s`, including 16 unified HIP/CUDA FFI + NVRTC + cuBLAS tests and a CPU emulator verifying NVIDIA `mma.sync.m16n8k16` FlashGQA parity `1.049e-3` and `0.00e0` cross-BOS even with `NaN`/`Inf` in neighboring documents), offline Clang `gfx1100 -O3` check (`0` atomics, `0 B` scratch spills, byte-identical AMD assembly), and offline Clang CUDA LLVM IR check for `sm_80`, `sm_89`, `sm_90`, `sm_100`, and `sm_120`. *(Live hardware execution on NVIDIA GPUs awaits Colab/H100 run via `colab_bootstrap.sh`.)*
- **Live RX 7900 XTX `audit-all`:** `kernels_core` (`2.66e-7`), `kernels_attn` (`FlashGQA FP32 9.54e-7`, `BF16 1.22e-3`, `KDA 1.04e-7`, **`cross-BOS = 0.00e0`**), `kernels_moe_ce_optim`, `KoraHipModel` (5 directional VJPs `2.98e-4`, bit-exact 4-graph replay), and `Optim510MHip` (bit-exact graph + `save_state_kbin` resume replay) — **100% PASS**.
- **End-to-end bit-exact `--resume`:** verified live on RX 7900 XTX (`Arena 25M` + real `CorpusV2`): 6 continuous steps vs 3 + 3 steps (`--stop-at-step 3` then `--resume`) produced identical SHA-256 hashes for both `model.kbin` and `model_optim.kbin`.
- **Cross-engine `.kbin` interop (`kora-rs-hip` ↔ `kora-rs-burn`):** verified on both Mini roundtrip and a live 65.54M-token **Kora-150M v5.0 Lean-A @ 4K** mini-pretrain (`1,000` steps, `29m 07s`, `9.35 GiB` VRAM, `0` overflows):
  - `val_510m` dropped monotonically from `2.5196` → **`1.0104` Mix BPB** (`En 1.2110`, `Cosmo 0.8863`, **`Code 0.7981`**, **`OOD Wiki 1.3500`**).
  - Independent `kora-rs-burn eval-4domain` (Vulkan F16) on the saved checkpoint confirmed `mix_bpb = 1.0149`, `production_byte_weighted_bpb = 0.9626`, `code = 0.7194`, `copy_gain_mix = +0.0834 BPB`, and **`copy_gain_wiki = +0.2208 BPB`**.
  - Upgrading the router bias kernel from the initial `±0.5` clip (`gamma = 1e-3`) to exact Burn `commit_load_1d` (`rate = 0.025`, `EMA 0.15`, `[-6, +6]`) immediately improved controlled `Kora-150M` step-300 `val_510m` across all 4 domains (`1.2110 → 1.2048` Mix BPB, `−0.0062`, cutting starved experts on `L10` from `11/16` to `2/16` on the 128-token diagnostic probe).

## Quick Start

```bash
cd kora_rs_hip
cargo test --release
cargo build --release
```

On any Linux/Windows machine with AMD ROCm 7.2+ or NVIDIA CUDA 11/12/13 drivers installed (`--backend auto|hip|cuda` or `KORA_GPU_BACKEND=auto|hip|cuda`):

```bash
# 0. One-command Google Colab / Modal / Linux GPU bootstrap (installs rustc if missing, builds, runs probe + audit-all)
bash colab_bootstrap.sh

# 1. Probe auto-detected AMD or NVIDIA GPU, HIPRTC/NVRTC, and rocBLAS/cuBLAS
./target/release/kora-rs-hip probe

# 2. Run full live GPU kernel, model, and optimizer audits (force --backend cuda or --backend hip if both SDKs exist)
./target/release/kora-rs-hip audit-all

# 3. Train Kora-150M v5.0 Lean-A @ 4K with crash-safe --resume
./target/release/kora-rs-hip train \
  --preset kora150m --batch 2 --seq 4096 --accum 8 \
  --steps 1000 --warmup 100 --ce-chunk 512 --loop-passes 2 --seed 4829 \
  --corpus-v2 path/to/corpus_v2_manifest.json \
  --val-510m path/to/val_510m \
  --save-ckpt runs/kora150m_v50/model.kbin --resume \
  --log-every 25 --eval-every 100 --save-every 250
```
