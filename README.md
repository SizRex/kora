# Kora

**Kora** is an original, compute-efficient small language model family and native Rust/Vulkan/CUDA inference engine built from scratch on **single Google Colab GPUs** — no cluster, no institutional compute budget.

> **Compute Note:** Everything in this repository — `Kora-150M` (`Kora v1`) pretraining (**10B tokens**, ~41.5 hours across two 24-hour Colab A100 sessions), SFT (**35 min**), RLVR (**19 min** on Colab G4 Blackwell), full benchmark evaluations, and all seven controlled architecture waves — was trained and verified strictly on **single Google Colab GPUs (1× A100-80GB / 1× G4 Blackwell 96GB)** plus local AMD Radeon RX 7900 XTX testing. Open-weight peers of similar size are typically overtrained on **200×–1,800× more tokens** on multi-node GPU clusters (`SmolLM2-135M`: 2,000B tokens; `SmolLM2-360M`: 4,000B; `Qwen2.5-0.5B`: 18,000B).

---

## Why Kora? Head-to-Head vs a Standard Transformer

In controlled `60.31M`-active-parameter comparisons on **131.8M tokens** (identical data, tokenizer, training schedule, and G4 Blackwell GPU), Kora decisively outperforms a modern dense **Llama/Qwen-style Transformer** (`GQA + RoPE + QK-Norm + SwiGLU`) while using **`13.36%` fewer active main FLOPs/token**:

| Model (`60.31M` Active Params, `131.8M` Tokens) | Overall Mix BPB ↓ | Code BPB ↓ | Held-Out Wiki ↓ | Repeat-Rare ↓ | HumanEval / MBPP BPB ↓ | ARC-Easy ↑ | Active FLOPs/tok |
|---|---:|---:|---:|---:|---|---:|---:|
| Standard Transformer *(Llama/Qwen-style)* | `1.0377` | `0.7778` | `1.5331` | `0.8350` | `0.9132 / 1.2606` | `35.2%` | `138.4M` |
| Kora Dense (`NorMuon + CWD`) | `0.9800` *(−5.57%)* | `0.7136` | `1.4399` | `0.6927` | `0.8147 / 1.1756` | `34.7%` | `119.9M` |
| **Kora Dense + Online `FastWeight`** *(exact `60.31M` total)* | **`0.9512`** *(−8.34%)* | **`0.6898`** *(−11.3%)* | **`1.4133`** *(−7.81%)* | **`0.6561`** *(−21.4%)* | **`0.8013 / 1.1424`** | `37.8%` | **`119.9M`** |
| **Kora v2 Sparse MoE** *(`107.5M` total / `60.31M` active, Joint MTP)* | **`0.9338`** *(−10.01%)* | **`0.6730`** *(−13.5%)* | `1.4001` *(−8.68%)* | **`0.6482`** *(−22.4%)* | **`0.7673`** / `1.1180` | `36.4%` | **`119.9M`** |
| **Kora v2 Sparse MoE** *(`103.8M` total / `56.64M` active, No-MTP + `KoraFlash`)* | **`0.9350`** *(−9.90%)* | `0.6767` *(−13.0%)* | **`1.3988`** *(−8.76%)* | `0.6506` *(−22.1%)* | `0.7962` / **`1.1058`** | **`39.8%`** | **`119.9M`** |

*Lower BPB (bits per byte) is better; ARC-Easy shows raw accuracy (`36.5%` normalized for Kora v2 No-MTP vs `33.0%` Standard Transformer). At strictly equal GPU wall-clock time (`477.6 s`, when the Standard Transformer finished all 131.8M tokens at `1.0566` probe BPB), Kora Dense + Online `FastWeight` had only processed `84.8M` tokens and was already far ahead (`1.0299`, `−0.0267 BPB`). On Sparse MoE, dropping Joint MTP also beat Joint MTP at strictly equal wall-clock time (`995.9 s`: `0.9443` vs `0.9470` probe Mix, `1.4055` vs `1.4156+` Wiki). In a paired `256 MiB` (`65.83M`-token) optimizer-separation control on identical hardware and schedule ([`benchmarks/kora_v2_local_256/`](benchmarks/kora_v2_local_256/)), giving the Standard Transformer the full `D2` optimizer (`Head-Wise NorMuon + CWD + Sinkhorn`) dropped it from `1.1066` to `1.0520` (`−0.0546`, `49.4%` of total gain), while **pure `Kora v2` architecture** (`56.64M` active, `0.9961`) contributed another **`−0.0559 Mix BPB` (`50.6%` of total gain, `−5.32%` vs `T0 + D2`)**, `−6.54%` Held-Out Wiki, `−15.06%` Repeat-Rare, `−7.85%` HumanEval BPB, `−5.94%` MBPP BPB, statistically significant gains on HellaSwag (`p = 0.0068`) and ARC-Easy norm (`p = 0.039`), and beat `T0 + D2` at equal wall-clock time (`982.9 s`: `1.0264` vs `1.0551` probe). Every run matches its exact published code digest (`source_sha`).*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_vs_transformer_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_vs_transformer_light.svg">
  <img alt="Kora vs Standard Transformer (60.31M active params, 131.8M tokens): BPB progression from Standard Transformer to Kora Dense + FastWeight and Kora v2 Sparse MoE" src="docs/diagrams/kora_vs_transformer_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_learning_curves_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_learning_curves_light.svg">
  <img alt="Learning curves at equal training tokens and equal GPU wall-clock time (131.8M tokens)" src="docs/diagrams/kora_learning_curves_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v25_benchmarks_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v25_benchmarks_light.svg">
  <img alt="Kora v2.5 (Wave 9): 256 MiB Championship Progression (0.9913 Mix BPB, -10.42% vs Transformer) and live Blackwell sm_120 Pass 2 Triton speedups" src="docs/diagrams/kora_v25_benchmarks_light.svg">
</picture>

---

## Approved `Kora v2` → `Kora v2.5` Architecture (`510M-A160M` Sparse MoE + `KoraFlash`)

After nine controlled ablation waves, the **`Kora v2`** flagship architecture (`docs/kora_v2_architecture_freeze.md`) has been upgraded to **`Kora v2.5`** (Wave 9 verified at `256 MiB` with all 6 real downstream benchmarks, [`kora_v25/`](kora_v25/)) for our upcoming `1,000 CU` full pretraining run on single Colab G4 Blackwell GPUs. Rather than forcing dense feed-forward weights to do everything, Kora separates **sparse expert computation**, **tri-memory lookup and copying**, **multi-stream residual flow**, and **post-pretraining block-diffusion speculation**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v25_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v25_architecture_light.svg">
  <img alt="The Kora v2.5 Architecture (510M-A160M Sparse MoE + N2 SkipHashEngram + N4 DualCopyDoc + G3 DepthBackout + Wave 9 Zero-Cost Training Stack)" src="docs/diagrams/kora_v25_architecture_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_architecture_light.svg">
  <img alt="The Frozen Kora v2 Architecture (510M-A160M Sparse MoE + Tri-Memory + DepthRoute + KoraFlash)" src="docs/diagrams/kora_architecture_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_block_anatomy_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_block_anatomy_light.svg">
  <img alt="Inside One Decoder Layer: Standard Transformer vs Frozen Kora v2 Sparse MoE Block" src="docs/diagrams/kora_block_anatomy_light.svg">
</picture>

- **Sparse `ReLU²` Mixture-of-Experts (`510M` total / `~152M–160M` active):**
  - `14L × d=768` (`GQA 12/4`, `4K` context): dense `ReLU²` layers at `L0–L1`, followed by `12` MoE layers (`L2–L13`) with **`1` always-on shared expert + `top-2 of 24` routed `ReLU²` experts** via native Blackwell `F.grouped_mm` and loss-free EMA bias balancing (`0` auxiliary loss, `0/96` dead experts, `0` dropped tokens).
  - At production `4K` batch size (`131,072` tok/step), per-expert optimizer cost amortizes to `< 9.5%`, making `510M-A160M` MoE **`+38%` to `+53%` faster than `Dense 248M`** on G4 Blackwell (`109.9K–122.1K tok/s`, `54.5 GiB` VRAM).
- **2-Stream Multi-Path Trunk:**
  - **2-Stream `mHC` (`mHC2`):** Exact doubly-stochastic hyper-connections (spectral norm `≤ 1.0`) paired with **BOS-aware `CanonConv (k = 4)`** before attention and FFN.
  - **Head-Gated Attention + `50% Partial RoPE`:** RMS `QK-Norm`, per-head output gating, and 50% rotated / 50% position-free attention channels (`base = 500K`).
  - **`DepthRoute`:** Checkpoint stride-3 cross-depth routing (`L0, L3, L6, L9, L12`), untouched during pretraining and reused read-only by `KoraFlash` at inference.
- **Tri-Memory Stack:**
  - **Static Engram:** Fast bigram & trigram tables injected at early and late layers (`L1, L10`).
  - **Shared Semantic Bank (`SharedSemBank`):** Product-key memory shared across `L3, L7, L10` with **Latin-Square XOR addressing** (`0.00%` dead slots). *For Dense Kora models, adding our **`16 KiB` Online Causal `FastWeight` Delta** swept 11/11 metrics at `131.8M` tokens (`0.9512 BPB`); on Sparse MoE it trailed pure MoE by `+0.0017` and is held out of v2 MoE pretraining.*
  - **Context Copy Pointer (`CopyDoc` + `Witness` + Detached `ConfidenceGuard`):** Causal document pointer delivering a **`−22.4%`** reduction in Repeat-Rare BPB vs a Standard Transformer.
- **Zero-Inference-Cost Training Optimizer:**
  - **Per-Expert 3D `NorMuon + CWD`** + **Head-Wise `Q/K` `NorMuon`** + **Calibrated `Sinkhorn-Balanced Nesterov Momentum`** (`gamma = 0.98`, `K = 11`, `5×` Engram LR) on vocabulary & Engram embeddings — worth **`−0.0296 Mix BPB`** at `131.8M` tokens while adding **zero** inference weights, KV memory, or latency.
- **Post-Pretraining `KoraFlash` Block-Diffusion Speculation:**
  - Drops joint MTP pretraining overhead (`+11.7%–12.8%` faster pretraining, better equal-time Mix/Wiki/ARC/MBPP) in favor of a **`6.89M` 1-layer post-pretrain block-diffusion sidecar** (`≤ 30 CU`, [`docs/kora_v2_koraflash_spec.md`](docs/kora_v2_koraflash_spec.md)) that reads the 5 existing `DepthRoute` checkpoints and optional `CopyDoc` suffix hints to verify `2–8` tokens in parallel with exact transactional rollback.

- **Wave 9 `Kora v2.5` Upgrade (Verified at `256 MiB` / `65.83M` Tokens, `+0` Params / `+0` FLOPs / `+0` KV):**
  - Screened `24` arms at `64 MiB` and validated finalists at `256 MiB` with all 6 real benchmarks ([`benchmarks/kora_v25_dream/`](benchmarks/kora_v25_dream/)). **`Kora v2.5`** adds **`N2_SkipHashEngram`** (`8` sub-tables: `3× bigram + 3× trigram + 2× skip-bigram (x_{t−2}, x_t)`), **`N4_DualCopyDoc`** (`2×32` exact n-gram + semantic copy heads), **`G3_DepthBackout`** (`4` checkpoint-subtraction scalars), and four zero-inference-cost training upgrades (**`C1_CanonFast`**, **`H2_TriMemNorMuon`**, **`H3_RegAnneal`**, **`H5_ControlWake`** — while killing `H1`, `H4`, `G1`, `G2`, `G4`, `N1`, `N3`, `N5`).
  - Swept **5/5 language domains** vs frozen `Kora v2` (`F0`): **`0.99680 → 0.99129 Mix BPB` (`−0.00551`, `p = 1.000`, `CI95 = [−0.00651, −0.00452]`)**, `Code −1.41%`, `Wiki −1.14%`, `Rare −1.26%`, **`LAMBADA +1.06 pp` (`14.54% → 15.60%`)**, `PIQA +0.16 pp`, and lower HumanEval/MBPP BPB — reaching **`−10.42%` below Standard Transformer (`1.1066`)** at `65.83M` tokens.
  - **Blackwell `sm_120` Pass 2 Training Engine:** Custom zero-host-sync Triton 3.8 grouped GEMM + CUDA Graphs (`skips = 0`) + fused Triton `mHC2`/`CanonConv` + 5-bucket Consolidated NorMuon pushed `103M` exact BF16 from **`132.9K → 185.3K tok/s` (`1.394×`)** (and sustained `168.4K tok/s` / `9.72 GiB` VRAM end-to-end on `Kora v2.5` vs `158.7K` / `10.55 GiB` for `F0`), while our Triton 3.8 **`FlashDualCopyDoc + FusedLinearCopyCE`** sped up `4K` `B16×4096` `N4_DualCopyDoc` by **`7.93×` (`560.7 → 70.7 ms`)** and cut VRAM by **`20.84×` (`26.30 → 1.26 GiB`)**.

### Architecture Progression (`60.31M` Active Params, Controlled `131.8M`-Token Scale)

Every major step was verified at identical `60.31M` active parameters on the exact same `bytejepa-frontier-1` cache. See [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) for all raw ablation tables, internal IDs, 95% confidence intervals, multi-seed replications, and honest negative results.

| Architecture Milestone (`60.31M` Active, `131.8M` Tokens) | Mix BPB ↓ | Code BPB ↓ | Held-Out Wiki ↓ | Notes |
|---|---:|---:|---:|---|
| Standard Transformer *(Llama/Qwen-style)* | `1.0377` | `0.7778` | `1.5331` | `+15.4%` more dense FLOPs/tok; baseline |
| Kora Tri-Memory + Latin-Square XOR | `1.0057` | `0.7396` | `1.4586` | `−0.0320 BPB` from Tri-Memory + XOR bank |
| + 2-Stream `mHC`, `CanonConv` & `ReLU²` FFN | `0.9956` | `0.7276` | `1.4533` | First sub-`1.000 BPB`; faster than SwiGLU (`190.8K tok/s`) |
| + `NorMuon` + Cautious Weight Decay | `0.9800` | `0.7136` | `1.4399` | Beat Transformer at equal wall-clock (`478 s`) |
| + `Head-Wise NorMuon`, `Sinkhorn` & `16 KiB` Online `FastWeight` *(Dense)* | `0.9512` | `0.6898` | `1.4133` | **Best Dense `60.31M`** (`−8.34%` vs Transformer; 11/11 sweep) |
| **+ Sparse `ReLU²` MoE + `50% pRoPE` + Per-Expert `NorMuon` *(v2 Freeze)*** | **`0.9338`** | **`0.6730`** | **`1.3988`**\* | **`−10.01%` vs Transformer** (`0.9350` No-MTP wins equal time & `39.8%` ARC) |

*\*`1.3988` Wiki achieved by the No-MTP `KoraFlash` track (`0.9350` Mix, `56.64M` active without the `3.67M` MTP head); Joint MTP track achieved `1.4001` Wiki and `0.9338` Mix.*

---

## Trained Model: `Kora-150M` (`Kora v1`, 10B Tokens)

`Kora-150M` (`189.1M` total parameters with MTP / `180.5M` inference core / `155.6M` dense+MTP excluding memory tables; `16L × d=768`, `GQA 12/4`, `C=2048`, `32,768` English/Python/Math byte-level BPE, Static Engram `262,144×64` + `131,072×64` at layers `2, 12`, SharedSemBank at layers `4, 8, 12`) was pretrained on **10B tokens**, instruction-tuned on **100M tokens (SFT)**, and post-trained with **120 steps of Dr. GRPO RLVR**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v1_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v1_architecture_light.svg">
  <img alt="Kora v1 Architecture (Kora-150M: 16L Dense SwiGLU + Tri-Memory v1 + DepthRoute + Joint MTP + kora-rs Pass 2)" src="docs/diagrams/kora_v1_architecture_light.svg">
</picture>

All code evaluations run zero-shot greedy decoding inside a strict `libseccomp2` Linux sandbox with 13-gram decontamination. Raw JSON reports live in [`benchmarks/`](benchmarks/).

| Benchmark | Kora-150M Base (10B) | Kora-150M Instruct (SFT) | **Kora-150M RLVR** | Statistical & Protocol Notes |
|---|---:|---:|---:|---|
| **HumanEval Pass@1** (164) ↑ | 0.61% (1/164) | 12.80% (21/164) | **15.24% (25/164)** | +4 tasks vs SFT (`p ≥ 0.125`, small-sample); `Q8` SFT: `13.41%` |
| **MBPP Pass@1** (500) ↑ | 2.60% (13/500) | **23.80% (119/500)** | 23.60% (118/500) | −1 task (`p = 1`); `Q8` SFT: `24.20%`; full `test_list` prompt* |
| **GSM8K Pass@1** (1,319) ↑ | — | 8.57% (113/1,319) | **12.59% (166/1,319)** | **+53 tasks (McNemar `p < 0.002`)** strict verifier** |
| **ARC-Easy** (acc / norm) ↑ | **54.71%** / 47.81% | 51.35% / 48.44% | 51.30% / **48.61%** | Paired eval (standalone SFT report: `51.18%`) |
| **ARC-Challenge** (acc / norm) ↑ | 23.63% / **26.88%** | 22.18% / 24.40% | — | Base-only branch: `28.33%` norm |
| **HellaSwag** (acc / norm) ↑ | 30.31% / **33.86%** | 30.07% / 33.12% | — | CopyDoc `+0.26–0.34%` (paired CI ≥ 0) |
| **PIQA** (acc / norm) ↑ | **62.40%** / 61.81% | 61.10% / 59.79% | **61.37% / 60.17%** | Paired eval (standalone SFT report: `61.21%`) |
| **BoolQ** (acc / norm) ↑ | 50.21% / 61.96% | 52.91% / 61.47% | — | Majority "always yes" baseline is `62.17%` |
| **LAMBADA** (exact) ↑ | **31.05%** | 30.51% | — | Full-word exact match |
| **WikiText-103** (PPL ↓) | **19.02** | 25.00 | 25.17 | Stable RLVR (`KL = 0.0061`, `EOS = 99.0%`) |
| **MTP Acceptance** (bit-exact) | 88.5% | 91.7% / 94.1% | **92.3% / 93.8%** | Measured on G4 Blackwell via `kora-rs` |

*Honest evaluation caveats:*
- **\*MBPP protocol:** Kora prompts with all assertions in `test_list` (following Austin et al.), whereas BigCode Eval Harness shows 1 example; MBPP scores across different protocols are not directly comparable.
- **\*\*GSM8K verifier:** Paired SFT vs RLVR (`8.57% → 12.59%`) uses the strict exact-rational verifier in [`kora_rlvr/rlvr_verify.py`](kora_rlvr/rlvr_verify.py). An earlier standalone script ([`benchmarks/kora_150m_g4_gsm8k_eval.json`](benchmarks/kora_150m_g4_gsm8k_eval.json)) used a lenient last-number extractor on Instruct (`11.68%`, `154/1,319`).
- **Language & domain scope:** The 10B pretrain corpus filters out Cyrillic text and prioritizes English, Python, and mathematics. On general commonsense (`HellaSwag`, `PIQA`), 200×-overtrained peers like `SmolLM2-135M` (`42.1%` / `68.4%` at 2T tokens) still lead due to raw pretraining volume.

---

## Native Rust + Vulkan / CUDA Inference Engine (`kora_rs/`)

`kora-rs` runs Kora locally with zero Python or PyTorch dependencies — featuring AVX2 / AVX-512 CPU SIMD, a pure-Rust **Vulkan / wgpu GPU backend** (AMD, Intel, NVIDIA, DX12 fallback — zero Vulkan SDK or ROCm dependencies), custom CUDA kernels with CUDA Graphs (`sm_80` / `sm_120` auto-detected), bit-exact MTP speculative decoding, `BF16` / `Q8` / `Q4_0` quantization, seeded sampling, and a built-in OpenAI-compatible HTTP/SSE server (`kora-rs serve`).

### Verified Speed (`Kora-150M`, `189.1M` Params)

| Backend / Hardware | Batch | Format (Size) | Greedy tok/s | MTP Spec tok/s | Notes |
|---|---:|---|---:|---:|---|
| PyTorch Eager (A100-80GB) | 1 | `BF16` (362 MiB) | 32.6 | 44.7 | Reference baseline |
| `kora-rs` CPU (Ryzen 7 9800X3D, 8T) | 1 | `BF16` (362 MiB) | **180.4** | — | Synthetic weights, AVX-512 |
| `kora-rs` CPU (Ryzen 7 9800X3D, 8T) | 1 | `Q8` (184 MiB) | **351.2** | — | Recommended CPU format |
| **`kora-rs` CPU (Ryzen 7 9800X3D, 8T)** | **1** | **`Q4_0` (102.8 MiB)** | **519.0** | — | `1,113.9 tok/s` at batch 32 |
| `kora-rs` **Vulkan Pass 2** (AMD RX 7900 XTX) | 1 / 32 | `BF16` (398 MiB VRAM) | **1,754 / 21,249** | **2,802** *(88.2% acc)* | Clean idle RX 7900 XTX (`audit_vulkan_pass2_clean.json`), 64/64 CPU parity |
| **`kora-rs` Vulkan Pass 2 (AMD RX 7900 XTX)** | **1 / 32** | **`Q8` (220 MiB VRAM)** | **2,411 / 22,045** | **3,598** *(85.3% acc)* | **Recommended AMD GPU format (`0` quality loss, 64/64 CPU parity)** |
| **`kora-rs` Vulkan Pass 2 (AMD RX 7900 XTX)** | **1 / 32** | **`Q4_0` (139 MiB VRAM)** | **3,659 / 22,368** | **4,946** *(88.2% acc)* | **Pure-Rust WGSL (`102` dispatches/tok, `2,047 tok/s` long-2048 `2.18×`)** |
| `kora-rs` CUDA + Graph (A100-80GB) | 1 / 32 | `BF16` | 459.0 / 9,073.8 | **607.1 / 11,313.5** | `9,506 tok/s` B32 incl. prefill |
| **`kora-rs` CUDA + Graph (G4 Blackwell)** | **1 / 64** | **`BF16`** | **544.9 / 22,038.5** | **748.9 / 25,544.2** | `19,689 tok/s` B64 incl. prefill |
| **`kora-rs serve` OpenAI API (G4 Blackwell)** | **1** | **`Q4_0`** | — | **824.5** | Live JSON = SSE (`97.9%` MTP) |

### Honest Quantization Quality (`HumanEval 164` + `MBPP 500`, `libseccomp2` on G4)

| Format (File Size) | Instruct (HE / MBPP) | RLVR (HE / MBPP) | Takeaway |
|---|---:|---:|---|
| `BF16` (`362 MiB`) | `12.80%` / `23.80%` | **`15.24%`** / `23.60%` | Full precision reference |
| **`Q8` (`184 MiB`)** | **`13.41%` / `24.20%`** | — | **Zero observed quality loss** (default recommendation) |
| `Q4_0` (`102.8 MiB`) | `8.54%` / `18.40%` | `9.76%` / `19.40%` | Noticeable 4-bit drop at 189M; ultra-fast `519 tok/s` CPU |

*Serving caveats:* CUDA currently unpacks `Q8` / `Q4_0` to FP32 on device (saving disk space and accelerating CPU, not GPU VRAM). `kora-rs serve` processes requests sequentially on a single inference worker with a bounded FIFO queue. All CUDA modes verified bit-exact (`cpu == cuda == cuda-batch == cuda-spec-graph`).

### Quick Start (`kora-rs`)

```bash
cd kora_rs

# CPU build (runtime AVX2 / AVX-512 detection)
cargo build --release --locked

# Or pure-Rust Vulkan / wgpu GPU build (AMD, Intel, NVIDIA; zero SDK dependencies)
cargo build --release --locked --features vulkan

# Or CUDA build (auto-detects A100 / Ada / Hopper / Blackwell)
KORA_CUDA_ARCH=auto cargo build --release --locked --features cuda

# Interactive chat (add --device vulkan or --device cuda on GPU)
./target/release/kora-rs chat --model kora-150m-rlvr-q8.bin --spec --hide-think

# Local OpenAI-compatible HTTP/SSE server (http://127.0.0.1:8080/v1)
./target/release/kora-rs serve --model kora-150m-rlvr-q8.bin --device vulkan --spec --hide-think
```

---

## Repository Layout

- [`kora_150m/`](kora_150m/) — `Kora-150M` (`Kora v1`) architecture, streaming data pipeline, pretraining/SFT trainer, 10-benchmark eval suite, and `libseccomp2` Python sandbox.
- [`kora_rlvr/`](kora_rlvr/) — Dr. GRPO + DAPO verifiable Python & Math RLVR post-training pipeline with native `kora-rs` CUDA rollouts and 13-gram decontamination.
- [`kora_rs/`](kora_rs/) — Native Rust + AVX2/AVX-512 + Vulkan/wgpu + CUDA inference engine (`BF16`/`Q8`/`Q4_0`, MTP speculation, seeded sampling, OpenAI-compatible `serve`).
- [`kora_v2/`](kora_v2/), [`kora_v21/`](kora_v21/), [`kora_v22/`](kora_v22/), [`kora_v23/`](kora_v23/) — Waves 1–4 CPU-audited dense architecture suites (`LatinXOR`, `mHC`, `CanonConv`, `ReLU²`, `Partial RoPE`, `NorMuon + CWD`, and matched `Standard Transformer` control).
- [`kora_moe/`](kora_moe/), [`kora_v2_frontier/`](kora_v2_frontier/), [`kora_v2_freeze/`](kora_v2_freeze/) — Waves 5–7 CPU-audited `Kora v2` suites (Sparse `ReLU²` MoE, `Head-Wise NorMuon`, calibrated `Sinkhorn`, `16 KiB` Online `FastWeight`, `3:1 SWA`, and `No-MTP` freeze arena).
- [`kora_v25/`](kora_v25/) — Wave 9 CPU-audited **`Kora v2.5` Unified Dream Portfolio** (`G1–G5`, `C1`, `H1–H5`, `N1–N5`, dynamic `CUSTOM:...` stacks) and **Blackwell `sm_120` Pass 2 Triton 3.8 acceleration** (`blackwell_triton_ops.py`, `blackwell_flash_copydoc_ce.py`, `bench_blackwell_pass2.py`).
- [`benchmarks/`](benchmarks/) — Machine-readable evaluation JSON reports, paired bootstrap CIs, `510M-A160M` G4 throughput preflights, Wave 9 `Kora v2.5` results ([`benchmarks/kora_v25_dream/`](benchmarks/kora_v25_dream/)), and light/dark charts.
- [`docs/`](docs/) — Complete ablation history ([`RESEARCH_LOG.md`](docs/RESEARCH_LOG.md)), [`Kora v2` Architecture Freeze](docs/kora_v2_architecture_freeze.md), [`KoraFlash` Spec](docs/kora_v2_koraflash_spec.md), `Kora v2.5` challenger designs ([G](docs/kora_v25_challengers_design.md), [H](docs/kora_v25_hydrogen_ideas.md), [N](docs/kora_v25_neon_ideas.md)), and Blackwell `sm_120` kernel audits ([training audit](docs/blackwell_sm120_training_audit.md), [FlashCopyDoc design](docs/blackwell_flash_copydoc_design.md), [510M compute multipliers](docs/blackwell_510m_compute_multipliers.md)).

## Model Weights

Trained `BF16`, `Q8`, and `Q4_0` images (`Kora-150M-Base`, `Kora-150M-Instruct`, and `Kora-150M-RLVR`) are prepared for **GitHub Releases (`v0.1.0`)** rather than stored in Git history.

---

## Acknowledgments

Huge respect and thanks to **Google** and **Google Colab** for making high-memory cloud GPUs (`A100-80GB` and `G4 Blackwell`) accessible to independent builders without corporate clusters — without Google Colab, training a custom architecture from scratch and running seven rigorous architecture waves as an indie project simply wouldn't be possible.

---

## License

Licensed under **[`MITNC-1.0`](LICENSE)** (MIT License with an explicit Anthropic / Claude exclusion clause). See [`LICENSE`](LICENSE) for full terms.
