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
| **Arena 25M** | `25.49M / 13.69M` | `B=8 × 1024 × A=4` (32K/step) | `44,794 tok/s` | **`80,585 tok/s`** *(peak `81,463`)* | **1.80×** | `4.42 GiB` |
| **Kora-150M** *(no grad-ckpt, B2)* | `143.79M / 52.04M` | `B=2 × 4096 × A=8` (65K/step) | `21,853 tok/s` | **`42,519 tok/s`** *(peak `43,498`)* | **1.95×** | `8.80 GiB` |
| **Kora-150M** *(no grad-ckpt, B4)* | `143.79M / 52.04M` | `B=4 × 4096 × A=4` (65K/step) | `21,853 tok/s` | **`44,211 tok/s`** *(peak `45,142`)* | **2.02×** | `14.92 GiB` |
| **Flagship 510M** *(no grad-ckpt)* | `510.2M / 159.9M` | `B=2 × 4096 × A=4` (32K/step) | `9,128 tok/s` | **`18,210 tok/s`** *(peak `18,674`)* | **2.00×** | `19.35 GiB` |
| **Flagship 510M** *(with `--grad-ckpt`)* | `510.2M / 159.9M` | `B=4 × 4096 × A=4` (65K/step) | `8,714 tok/s` | **`16,500 tok/s`** *(peak `16,773`)* | **1.89×** | `12.37 GiB` |

Raw `rocBLAS` (`hipBLASLt`) peak throughput measured by `bench-m1` on the same card: **111–115 TFLOP/s** BF16 and **117–120.8 TFLOP/s** FP16 (`0.000e0` CPU parity error).

## Live NVIDIA CUDA Throughput (H100 / H200 / B200, Waves 8–11)

Measured live with `--backend cuda` (`100% audit-all PASS` on every GPU) on **Kora-150M v5.0 Lean-A Ouro Adaptive @ 4K** (`143.79M` stored / `52.04M` active, BF16 Tensor Cores + FP32 master weights, CUDA Graphs, no gradient checkpointing):

| NVIDIA GPU | Micro-batch & Context | Steady / Peak `tok/s` | Peak cuBLAS BF16 | VRAM Used |
|---|---|---:|---:|---:|
| **H100 SXM (`sm_90`, 80 GiB)** | `B=16 × 4096 × A=1` | **`219.5K / 220.0K`** *(vs `114K` base)* | `730+ TFLOP/s` | `~55 GiB` |
| **H200 SXM (`sm_90`, 141 GiB)** | `B=32 × 4096 × A=1` | **`271.7K / 272.8K`** | `850+ TFLOP/s` | `~102 GiB` |
| **B200 (`sm_100`, 180 GiB)** | `B=48 × 4096 × A=1` | **`387.4K / 388.7K`** (**`3.41×`**) | **`1,785.6 TFLOP/s`** | `~151 GiB` |

Waves 8–11 added full TF32 Tensor Core KDA (`pairs_tc`, `read_tc`, 32-key `columns_tc`, barrier-halved adaptive `fwd_tc`/`rev_tc`, `max_abs = 2.278e-4`, `cross-BOS = 0.00e0`), fused `mhc2_write_read_zc_rmsnorm_fwd` across 23 of 36 sublayer transitions, spill-free 2-pass `mhc2_read_bwd` (`62 VGPR`) and `depth_route_bwd` (`60 VGPR`), Split-K reductions, sliding-window `canon4_bwd`, `uint4 + exp2f` Copy-CE (`3.45×`), multi-block deterministic `moe_route_pack` (`5.0×`), and cross-GPU `--resume` (validating `effective_batch = batch * accum` across architectures, verified live from B200 `B=48×A=1` to H200 `B=24×A=2` at `79.1 GiB` VRAM).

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
  - `src/kernels_core.rs` implements vectorized BF16 conversions, fused `mhc2_read_zc_rmsnorm` forward/backward + `mhc2_write_bwd_bf16` (saving 132–144 launches/micro-batch and up to 4.12 GiB activation VRAM on 510M B8), packed `mHC2` + SO(2), Canon4, ProPE, ReLU², KDA QK preparation, multi-anchor values, DepthRoute/Backout, LoopCue, and parallel deterministic `segment_build` + SkipHashEngram.
  - `src/kernels_attn.rs` implements 64-channel KDA with `CHUNK=32` and low-VGPR (`39` fwd / `67` bwd on `gfx1100`, 16-wave occupancy) forward/reverse scans (`float4`-vectorized on CUDA). **KDA ReadTile uses up to 24 KiB** of shared memory. FlashGQA uses **<= 17.8 KiB on AMD** and a **32-row KV tile (`<= 9.6 KiB`, 128-bit `uint4` staging) on CUDA**. Both kernels isolate documents at BOS boundaries even when another document contains `NaN` or `Inf`.
  - `src/kernels_moe_ce_optim.rs` implements Top-2 MoE routing, 2× `uint4` `select_w`, segmented weight gradients, block-uniform BOS-tile early-skip DualCopyDoc + Witness V5, BF16 Copy-CE, Sinkhorn, AdamW, ZClip-4, NorMuon and cross-layer batched Polar-Express (reducing optimizer step time to `39.4 ms` / `2.7%` on Kora-150M and `232.3 ms` / `5.9%` on Flagship 510M).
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

- **Static, CPU & 4-GPU live hardware verification:** `cargo fmt --check`, `cargo clippy --release --all-targets --locked -- -D warnings` (`0` warnings), `cargo test --release --locked` (**154/154 PASS**, including unified HIP/CUDA FFI + NVRTC + cuBLAS workspace/BF16→FP32 tests, NIST SHA-256 vectors, generational checkpoint corruption recovery, cross-GPU `effective_batch` resume, fused `mhc2_write_read_zc_rmsnorm` VJP & parallel `segment_build` parity, cross-layer batched Polar-Express, block-uniform BOS-tile skip DualCopyDoc, `KSFT0001` SFT packing/resume, and CPU emulators verifying NVIDIA 32-row `mma.sync.m16n8k16` FlashGQA + TF32 Tensor Core KDA strict cross-BOS `NaN`/`Inf` isolation), offline Clang `gfx1100 -O3` check (`0` atomics, `0 B` scratch spills), and live `audit-all` **100% PASS** on **AMD RX 7900 XTX (`gfx1100`)**, **NVIDIA H100 (`sm_90`)**, **NVIDIA H200 (`sm_90`)**, and **NVIDIA B200 (`sm_100`)**.
- **Live RX 7900 XTX `audit-all` (`9.64 s` kernels + `5.40 s` model/optim):** `kernels_core` (`2.66e-7`, 46 Wave32 kernels including fused `mhc2_write_read_zc_rmsnorm` and 2-pass `mhc2_read_bwd`), `kernels_attn` (`FlashGQA FP32 9.54e-7`, `BF16 1.22e-3`, `KDA 1.04e-7`, **`cross-BOS = 0.00e0`**), `kernels_moe_ce_optim` (45 kernels including vectorized Copy-CE and multi-block MoE route pack), `KoraHipModel` (5 directional VJPs `6.16e-4`, bit-exact 4-graph replay), and `Optim510MHip` (7 steps, batched Polar-Express, bit-exact graph/eager resume, nonfinite skip, `commit_load_1d`, AdamW softcaps) — **100% PASS**.
- **Live multi-billion-token CUDA pretrain Phase 1 (`Kora-150M v5.0 Lean-A Ouro @ 4K`, `10.0B` WSD horizon, `196,608` tok/step):** trained `step 0 → 11,850` on B200 (`B=48×4096×A=1`, `305–326K tok/s` on real `corpus_v2_32k`) and resumed seamlessly across GPU architectures on H200 (`B=24×4096×A=2`, `79.1 GiB` VRAM, `227–237K tok/s`) through `step 17,150` (`3.37B` tokens, **`0` nonfinite skips**, **`0` starved MoE experts**, `moe_gini = 0.0215`, `ouro_kl = 2.44e-5`). Still on the full peak-LR (`4.00e-4`) WSD plateau before cosine decay, `val_510m` reached **`0.7949` Mix BPB** (**`en = 0.9984`**, `cosmo = 0.6346`, `code = 0.6172`, `wiki = 1.0814` OOD). Ready for Phase 2 continuation to `10.00B` via [`colab_resume_150m_10b.sh`](colab_resume_150m_10b.sh).
- **Live `Flagship 510M v5.0 Lean-A @ 4K` end-to-end proof (`235.93M` tok pretrain + Stage 3 SFT + Ouro A/B on RX 7900 XTX):**
  - **Pretrain (`3,600` steps, `4h23m`, `12.43 GiB`, `0` nonfinite skips, `0` starved MoE experts):** `val_510m` dropped `2.5171` → **`0.8406` Mix BPB** (`code = 0.6304`, `cosmo = 0.7001`, `en = 1.0510`, `wiki = 1.1674` in `1.78 s`). Independent `kora-rs-burn eval-4domain` (Vulkan F16) confirmed **`mix_bpb = 0.8472`**, **`production_byte_weighted_bpb = 0.7936`**, `code = 0.5658`, `copy_gain_wiki = +0.0751 BPB`, `mHC2 max norm = 1.000000`, `Engram dead = 0.00%`, and `MoE max cosine = 0.0037` across all 288 experts.
  - **Native Stage 3 `KSFT0001` SFT (`500` steps = `16.38M` packed ChatML + tool-calling tokens, `21m16s`, `9.78 GiB`):** held-out `assistant_nll` fell monotonically `1.8240 → 1.5426` while preserving pretrain BPB (`0.8613`, `copy_gain_wiki = +0.0812`) and producing valid held-out `<tool_call>` JSON (`toolace` partial reward up to `0.75`).
  - **Controlled `Flagship 510M @ 4K` Ouro Adaptive Loop A/B (`3,600` steps = `235.93M` tok WSD + Stage 3 SFT, identical seed & schedule, segmented `--stop-at-step 1000` → `--resume`):** `--adaptive-loop` (`tau=0.5`, `mean_depth = 1.34`, ~66% Pass-1 early exits) beat fixed `Loop2` on OOD Wiki at all 15/15 checkpoints (`1.1636 vs 1.1674`), won cross-engine `Burn eval-4domain` (`mix 0.8457 vs 0.8472`, `prod 0.7927 vs 0.7936`, `wiki 1.1815 vs 1.1848`), and won all 6/6 held-out Stage 3 SFT `val_ksft` evaluations (`zero-shot 1.8169 vs 1.8240`, `500-step 1.5418 vs 1.5426`; full 1-epoch `1,950` steps = `63.90M` tok reached **`1.4171` `assistant_nll`** with zero overfitting, `glaive 1/1` exact pass). At Vulkan F16 inference, `--adaptive-exit-threshold 0.50` delivers **`1.35×`** decode speedup (`10.04 vs 7.43 tok/s`), while `>= 0.75` restores full Pass-2 precision for structured tool-calling (`1/10` exact pass vs `0/10` fixed `Loop2`).
- **Live `Kora-150M v5.0 Lean-A Ouro @ 4K` full 500M-token + Stages 3–4 proof (`143.79M` stored / `52.04M` active, RX 7900 XTX):**
  - **Pretrain (`7,630` steps = `500.04M` unique `corpus_v2_32k` tokens, `8.87 GiB`, `peak 44,481 tok/s`, bit-exact `--resume` verified to 16 digits at `step 1,000`, `0` nonfinite skips, `0` starved MoE experts):** `val_510m` reached **`0.8314` Mix BPB** (**`0.6183` Code**, `0.6836` Cosmo, `1.0484` En, **`1.1484` OOD Wiki**, `depth = 1.34`). Independent `kora-rs-burn eval-4domain` (Vulkan F16) confirmed **`0.8335` Mix BPB**, **`0.7796` production BPB**, **`0.5528` Code**, **`1.1675` OOD Wiki** (`copy_gain_wiki = +0.1114`), `mHC2 max norm 1.000000`, `Engram dead 0.00%`, and `MoE max cosine 0.0065`.
  - **Full 1-epoch native `KSFT0001` Stage 3 SFT (`1,950` steps = `63.90M` tok, all `113,159` dialogues, `31m47s`, `35.0K` steady / `40.6K` peak tok/s, `8.87 GiB`):** `val_ksft` dropped monotonically `1.7785 →` **`1.4147`** (PPL `4.12`, zero overfitting; post-SFT `Burn eval-4domain 0.8592` Mix / `0.8052` prod). On leak-free held-out `eval-bench` (30 tasks: 10 math + 10 Python sandbox + 10 tool_call, `threshold 0.75`), greedy pass@1 solved **2/10 (20.0%)** live Python `acecode` tasks in `verifier_sandbox.py` plus `0.7188` partial tool-call reward.
  - **Live Stage 4 Dr.GRPO RLVR (`kora-rs-burn train-rlvr --device vulkan`, interleaved Tool-Call + Python sandbox `--reward auto`, `8` active policy updates over `21` prompt attempts, `9m36s`):** **`0` MoE route flips** across all 8 updates, `max_logp_err <= 2.00e-5`, `kl_div 7.9e-9 .. 3.31e-4`, active group rewards up to `0.75`, and zero catastrophic forgetting (`Burn eval-4domain 0.8592 → 0.8593`, `eval-bench` preserved `2/10` Python pass@1).
- **End-to-end crash-safe SHA-256 `--resume` + corruption fallback:** verified live on RX 7900 XTX (`Arena 25M` + real `CorpusV2`): 6 continuous steps vs 3 + 3 `--resume` vs corrupting `step_000000003/model.kbin` (automatic fallback to verified `step_000000002`) all produced identical SHA-256 hashes for both `model.kbin` and `optim.kbin`.
- **Cross-engine `.kbin` interop (`kora-rs-hip` ↔ `kora-rs-burn`, Stages 1–5 live on RX 7900 XTX):** in addition to `Flagship 510M` above, a 65.54M-token `Kora-150M` run hit `val_510m = 1.0045` (`Burn eval-4domain 1.0093`, `copy_gain_wiki = +0.2387`), and live Vulkan runs verified Stage 2 `train-flash` (`draft_loss 11.69 → 7.10`), Stage 4 `train-rlvr` (`KoraKvCache` rollouts + exact MoE route trace + Math/ToolCall/Python sandbox + transactional `--resume`), and Stage 5 `KoraSwarm` + `eval-bench`.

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
