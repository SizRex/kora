# kora-rs-hip

The **Kora v5.0 Iso-Param Lean-A** training engine uses one Rust binary for AMD ROCm/HIP and NVIDIA CUDA. Build with **Rust >= 1.88** (edition 2024). The engine has no external Cargo dependencies and runs without Python. Select a backend with `--backend auto|hip|cuda` or `KORA_GPU_BACKEND`.

`kora-rs-hip` binds directly at runtime via OS dynamic loading (`kernel32` on Windows, `dlopen` on Linux) to either:
- **AMD ROCm 7.2+ (`gfx1100`, RX 7900 XTX):** `amdhip64`, `hiprtc` (`.hip_cache/*.hsaco`), and `rocblas` (256-solution `hipBLASLt` WMMA autotuner); or
- **NVIDIA CUDA 11/12/13 (`sm_80` A100, `sm_89` L4, `sm_90` H100, `sm_100` B200, `sm_120` G4 Blackwell):** `libcuda`/`nvcuda` Driver API, `nvrtc` (`.hip_cache/*.ptx`), and `cublas` (`CUBLAS_COMPUTE_32F` BF16/FP16/FP32 Tensor Cores).

The runtime JIT-compiles Wave32/Warp32 kernels, replays the model and optimizer in CUDA/HIP Graphs, and exchanges `KBIN0001` weights with [`kora-rs-burn`](../kora_rs_burn/README.md). NVIDIA uses native PTX `mma.sync.aligned.m16n8k16` for BF16 FlashGQA and direct `BF16 -> FP32` cuBLAS GEMM. Each cuBLAS handle retains a **32 MiB** workspace on compute capability 9.x and newer (4 MiB on 8.x) and rebinds it after stream changes.

The `probe` command performs a live JIT smoke test: it compiles a minimal kernel bypassing the disk cache, loads the module through the selected driver, and resolves the kernel symbol so compiler/driver PTX or HSACO compatibility is verified before training.

## Live RX 7900 XTX Throughput (Kora v5.0 Iso-Param Lean-A)

All rows below were measured live on a single **AMD Radeon RX 7900 XTX (24 GiB)** using real sharded `CorpusV2` data (`arena_16k_4gib` at 1K context and `corpus_v2_32k` at 4K context), BF16 weights/activations with FP32 master parameters and FP32 gradient accumulation, zero AMP overflows, and zero driver resets (TDRs).

| Preset (`Kora v5.0 Lean-A`) | Stored / Active | Micro-batch & Context | Pure-Rust Vulkan (`kora-rs-burn`) | **Pure-Rust Native HIP (`kora-rs-hip`)** | Speedup | GPU VRAM |
|---|---:|---|---:|---:|---:|---:|
| **Arena 25M** | `25.49M / 13.69M` | `B=8 × 1024 × A=4` (32K/step) | `44,794 tok/s` | **`80,585 tok/s`** *(peak `81,463`)* | **1.80×** | `4.69 GiB` |
| **Kora-150M** *(no grad-ckpt)* | `143.79M / 52.04M` | `B=2 × 4096 × A=8` (65K/step) | `21,853 tok/s` | **`41,479 tok/s`** *(peak `42,830`)* | **1.90×** | `9.32 GiB` |
| **Flagship 510M** *(no grad-ckpt)* | `510.2M / 159.9M` | `B=2 × 4096 × A=4` (32K/step) | `9,128 tok/s` | **`18,210 tok/s`** *(peak `18,674`)* | **2.00×** | `20.65 GiB` |
| **Flagship 510M** *(with `--grad-ckpt`)* | `510.2M / 159.9M` | `B=4 × 4096 × A=2` (32K/step) | `8,714 tok/s` | **`12,762 tok/s`** *(Wave 4)* | **1.46×** | `12.55 GiB` |

Raw `rocBLAS` (`hipBLASLt`) peak throughput measured by `bench-m1` on the same card: **111–115 TFLOP/s** BF16 and **117–120.8 TFLOP/s** FP16 (`0.000e0` CPU parity error).

## Batch sizing for Colab and local training

These settings use a 4,096-token context and **no gradient checkpointing**. B is the micro-batch per device and A is the accumulation count. Cloud memory figures are Audit 4 estimates. The RX 7900 XTX figures are measured allocations from the runs above.

| Device | Preset | B × A | Tokens per step | VRAM |
|---|---|---:|---:|---:|
| H100 / G4 / B200 | Kora-150M | 16 × 1 | 65,536 | 57.37 GiB |
| H100 / G4 | Flagship 510M | 8 × 2 | 65,536 | 60.27 GiB |
| B200 | Flagship 510M | 16 × 1 | 65,536 | 113.71 GiB |
| RX 7900 XTX (24 GiB) | Kora-150M | 2 × 8 | 65,536 | 9.32 GiB |
| RX 7900 XTX (24 GiB) | Flagship 510M | 2 × 4 | 32,768 | 20.65 GiB |

## Architecture & Engineering Highlights

- **Zero dependencies & fast builds:** `cargo build --release` compiles the full engine in ~8–14 seconds with no CMake, PyTorch, or external crates.
- **GPU kernels**
  - `src/kernels_core.rs` implements vectorized BF16 conversions, zero-centered RMSNorm, packed `mHC2` + SO(2), Canon4, ProPE, ReLU², KDA QK preparation, multi-anchor values, DepthRoute/Backout, LoopCue and deterministic Embed + SkipHashEngram.
  - `src/kernels_attn.rs` implements 64-channel KDA with `CHUNK=32` and forward/reverse scans. **KDA ReadTile uses up to 24 KiB** of shared memory. FlashGQA uses **<= 17.8 KiB on AMD** and **<= 4.8 KiB on CUDA**. Both kernels isolate documents at BOS boundaries even when another document contains `NaN` or `Inf`.
  - `src/kernels_moe_ce_optim.rs` implements Top-2 MoE routing and segmented weight gradients, DualCopyDoc + Witness V5, BF16 Copy-CE, Sinkhorn, AdamW, ZClip-4, NorMuon and Polar-Express.
- **Autotuned `hipBLASLt` GEMMs:** `src/rocblas.rs` benchmarks up to 256 `rocblas_gemm_ex_get_solutions` candidates per unique shape (prioritizing negative WMMA solution IDs) and caches winners atomically in `.hip_cache/rocblas_tuned_v2.tsv`, avoiding scalar `BF16×BF16→F32` fallbacks.
- **Static GPU Arena & `hipGraphExec_t`:** `src/arena.rs` pre-allocates fixed 256-byte-aligned addresses so the model runs inside 4 WDDM-safe graph segments (`< 45 ms` each) and `Optim510MHip` captures the entire optimizer step (including dynamic `StepControl` LR/taper/bias rate and Polar-Express batched GEMMs) into a single `hipGraphExec_t` with zero host syncs.
- **Exact Burn MoE load balancing (`commit_load_1d`):** `src/optim.rs` mirrors `kora_rs_burn`'s loss-free MoE router bias controller (`EMA 0.15`, `tanh(2·ema)`, dynamic WSD `bias_rate = 0.025` with cosine tail freeze, zero-mean centering in `[-6.0, +6.0]`) inside the optimizer graph.

## Burn v5.0 Lean-A training parity

The warmup-stable-decay schedule defaults to **3% warmup** and a final learning rate of 2% of peak (`lr_floor = 0.020`). During the cosine cooldown, captured graphs read the current `base_anchor` (0.08 → 0.01) and dropout scale (1 → 0) on each replay. AdamW applies Burn's `identity_logit` and `mHC` row-norm softcaps. Before any parameter update, a GPU `found_nonfinite` guard scans gradients across all optimizer groups, including NorMuon. A nonfinite gradient skips the entire update.

## Checkpoints and telemetry

Each save stages a complete generation under `checkpoints/step_*/`. It includes model weights, optimizer state, the data cursor, GPU RNG state and step counter. SHA-256 checks protect the generation. The writer commits it by atomically replacing `LATEST` and retains the last two generations. Recovery falls back to the prior verified generation if the newest one is incomplete or corrupt.

- Use `--resume` when a verified checkpoint is required. Use `--resume-if-exists` to allow a fresh run when no checkpoint exists.
- Set `--save-every-mins` for wall-clock saves or `--save-every` for a step interval. Use `--stop-at-step` to pause while preserving the original `--steps` schedule.
- Set `--metrics-jsonl` to an append-only log path for training metrics, MoE load Gini and ZClip telemetry.

## Stage 3 supervised fine-tuning

`train-sft` runs natively in Rust on CUDA and HIP. Prepare its `KSFT0001` inputs offline with Python and Hugging Face `tokenizers`. From the engine directory, run the following command with the tokenizer and JSONL files staged under `./data`.

```bash
python -B ../kora_data_pipeline/prepare_colab_pack.py \
  --tokenizer ./data/tokenizer_510m.json \
  --sft-jsonl ./data/stage3_sft_v2.jsonl \
  --sft-jsonl ./data/stage3_sft_tools_v2.jsonl \
  --sft-max-tokens 2048 --seed 4829 \
  --pack-sft-out ./data/train.ksft \
  --val-split-count 512 --pack-sft-val-out ./data/val.ksft
```

Each JSONL row contains a `messages` array with an optional system turn followed by user/assistant pairs. The packer preserves preformatted tool responses and represents raw `tool` messages as user-side `<tool_response>` blocks. It skips whole conversations above the length limit (default 2,048 tokens) and draws the held-out samples from all eligible inputs using `--seed`. Omit both validation options for a training-only pack. Use `--dry-run` to check counts without writing files.

The little-endian file starts with a 72-byte header containing the raw tokenizer SHA-256 and sample and token counts. The header is followed by uint64 token offsets, uint16 token IDs and an unshifted byte mask. Each sample begins with `<|bos|>`. Only assistant content, including `<think>` and `<tool_call>` blocks, and its closing `<|end|>` receive loss. Role headers, prompts and tool results are masked out.

## Verification & Mini-Pretrain Proof

- **Static, CPU & offline CUDA IR gates:** `cargo fmt --check`, `cargo clippy --release --all-targets --locked -- -D warnings` (`0` warnings), `cargo test --release --locked` (**135/135 PASS** in `0.70 s`, including unified HIP/CUDA FFI + NVRTC + cuBLAS workspace/BF16→FP32 tests, NIST SHA-256 vectors, generational checkpoint corruption recovery, `KSFT0001` SFT packing/resume, and CPU emulators verifying NVIDIA `mma.sync.m16n8k16` FlashGQA + KDA strict cross-BOS `NaN`/`Inf` isolation at boundaries `15/16`, `31/32`, `63/64`), cross-language Python `prepare_colab_pack.py` → Rust `KsftDataset::open` verification on real ChatML + tool-calling dialogues, offline Clang `gfx1100 -O3` check (`0` atomics, `0 B` scratch spills across all kernels including `optim.rs` RouterBias), and offline Clang CUDA LLVM IR check for `sm_80`, `sm_89`, `sm_90`, `sm_100`, and `sm_120`. *(Live hardware execution on NVIDIA GPUs awaits Colab/H100 run via `colab_bootstrap.sh`.)*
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

# 1. Probe the GPU, compiler and BLAS runtime and check the live JIT smoke test
./target/release/kora-rs-hip probe

# 2. Run full live GPU kernel, model, and optimizer audits (force --backend cuda or --backend hip if both SDKs exist)
./target/release/kora-rs-hip audit-all

# 3. Train Kora-150M at 4K context, starting fresh if no checkpoint exists
./target/release/kora-rs-hip train \
  --preset kora150m --batch 2 --seq 4096 --accum 8 \
  --steps 1000 --ce-chunk 512 --loop-passes 2 --seed 4829 \
  --corpus-v2 /content/corpus_v2_32k/corpus_v2_manifest.json \
  --val-510m /content/val_510m \
  --save-ckpt runs/kora150m_v50/model.kbin --resume-if-exists \
  --metrics-jsonl runs/kora150m_v50/metrics.jsonl \
  --log-every 25 --eval-every 100 --save-every-mins 15
```
