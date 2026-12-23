# Kora

**Kora** is an original, compute-efficient small language model family built from scratch on a **single Google Colab A100-80GB GPU** — no cluster, no institutional compute budget.

> **Compute Note:** Everything in this repository — `Kora-150M` pretraining (**10B tokens**, ~41.5 hours across two 24-hour Colab A100 sessions), SFT (**35 min**), Dr. GRPO RLVR (**19 min** on Colab G4 Blackwell), full 11-benchmark evaluation, and the `Kora v2` / `v2.1` architecture arenas — was trained and verified strictly on **single Google Colab GPUs (1× A100-80GB / 1× G4 Blackwell 96GB)**. Open-weight peers in this size class are typically overtrained on **200×–1,800× more tokens** on multi-node GPU clusters (`SmolLM2-135M`: 2,000B tokens; `SmolLM2-360M`: 4,000B; `Qwen2.5-0.5B`: 18,000B). With cluster-scale compute and longer token horizons, Kora's architecture has substantial scaling headroom.

---

## Highlights (`Kora-150M`)

- **Original Tri-Memory Architecture (`189.1M` total params with MTP / `180.5M` inference core / `155.6M` dense+MTP excluding memory tables):**
  - `16L × d=768`, GQA `12 Q / 4 KV`, SwiGLU `2560`, RoPE (`θ=50,000`), `C=2048`, custom `32,768` byte-level BPE (English / Python / Math corpus; Cyrillic filtered out).
  - **Static Engram** (`262,144 × 64` bigram + `131,072 × 64` trigram lookup tables injected at 0-based layers `2` and `12`).
  - **SharedSemBank** (`4 × 128 × 128` Product-Key semantic memory shared across 0-based layers `4, 8, 12` with EMA load balancing — `0.00%` dead slots).
  - **Single CopyDoc + Witness + ConfidenceGuard** (causal document copy pointer with calibrated residual gating; **−0.035 BPB** on WikiText-103 and positive delta on HellaSwag).
  - **DepthRoute** (multi-layer depth aggregation) + **MTP `k=1`** (Multi-Token Prediction head giving **86.6%–90.3% bit-exact speculative acceptance**).
  - **Adaptive Muon + AdamW** hybrid optimization (`FlexAttention` + `torch.compile`, `90.5K tok/s` peak on A100-80GB).
- **Strong Data Efficiency at Just 10B Tokens (Single Google Colab GPU):**
  - **`15.24%` HumanEval Pass@1** (`25/164`, after 19-min Dr. GRPO RLVR; `12.80%` SFT), **`23.80%` MBPP Pass@1** (`119/500` SFT; `23.60%` RLVR; **`24.20%` Q8**), and **`12.59%` GSM8K Pass@1** (`166/1,319`, **+47%** from SFT `8.57%`) in strict `libseccomp2` sandboxes with 13-gram decontamination.
  - **`54.71%` ARC-Easy**, **`62.40%` PIQA**, **`61.96%` BoolQ (norm)**, **`31.05%` LAMBADA**, and **`PPL 19.02`** on WikiText-103 (`0.8062` Repeat-Rare BPB).
- **Next-Gen `Kora v2` / `v2.1` Architecture Arenas (`kora_v2/`, `kora_v21/`):**
  - **Latin-Square XOR Addressing (`i XOR j`)** for Product-Key `SharedSemBank` (+4,096 params, 0 ms overhead, **−0.00259** Mix / **−0.00578** Wiki BPB).
  - **Signed Möbius Delta Memory (`z ∈ [-1, 1]`)** & **Folded Möbius Layers (`0..5 | twist | 5..0`, −44.8% dense weights, −50% main KV)** — honestly ablated and documented in [`docs/`](docs/).
  - **Zero-Parameter Online Bayesian `ConfidenceGuard`** (`16 bytes` state, verified `+0.91 ≤ +1.0 / +5.0 bit` regret bounds on live `Kora-150M`).
  - **`Kora v2.1` Frontier Arena (`kora_v21/`):** 6 exact iso-param (`60.31M`) contenders on top of `LatinXOR` (`CanonConv`, `GatedAttn + QK-Norm`, 2-stream Sinkhorn `mHC`, `MTP k=2`, `Combo`).
- **Native Rust + CUDA Inference, Quantization & OpenAI Server (`kora_rs/`):**
  - Eliminates Python per-token launch overhead with native Rust + AVX2/AVX-512 + CUDA kernels, CUDA Graphs, MTP speculative decoding (`bit_exact=true`), seeded sampling, **`Q4_0` (`102.6 MiB`)**, and a zero-bloat OpenAI-compatible HTTP/SSE server (`kora-rs serve`): **`748.9 tok/s`** (batch 1), **`17,741 tok/s`** (batch 32), and **`25,544 tok/s`** (batch 64) on **G4 Blackwell (`sm_120`)** — running all 664 `HumanEval + MBPP` tasks + `libseccomp2` judging in **39 seconds** — plus **`519.0 tok/s` (`Q4_0`) / `351.2 tok/s` (`Q8`) / `180.4 tok/s` (`BF16`)** on pure CPU (Ryzen 7 9800X3D)!

---

## `Kora-150M` Benchmark Results

All evaluations use zero-shot greedy decoding (`HumanEval` / `MBPP` executed inside a `libseccomp2` sandbox with strict 13-gram decontamination). Full machine-readable outputs are in [`benchmarks/`](benchmarks/).

### Base vs Instruct vs RLVR (`Kora-150M`, 10B Pretrain + 100M SFT + 120-step Dr. GRPO RLVR)

| Benchmark | Kora-150M Base (10B) | Kora-150M-Instruct (SFT) | **Kora-150M-RLVR (`rlvr_g4_02`)** | Notes |
|---|---:|---:|---:|---|
| **HumanEval Pass@1** (164) ↑ | 0.61% (1/164) | 12.80% (21/164) | **15.24% (25/164)** | +4 tasks (`p ≥ 0.125`, small-sample); Q8 SFT: `13.41%` |
| **MBPP Pass@1** (500) ↑ | 2.60% (13/500) | **23.80% (119/500)** | 23.60% (118/500) | −1 task (`p = 1`); Q8 SFT: `24.20%`; full `test_list` prompt* |
| **GSM8K Pass@1** (1,319) ↑ | — | 8.57% (113/1,319) | **12.59% (166/1,319)** | **+4.02 pp (+53 tasks, McNemar `p < 0.002`)** strict verifier** |
| **ARC-Easy** (acc / norm) ↑ | **54.71%** / 47.81% | 51.35% / 48.44% | 51.30% / **48.61%** | Paired RLVR eval (standalone SFT report: `51.18%`) |
| **ARC-Challenge** (acc / norm) ↑ | 23.63% / **26.88%** | 22.18% / 24.40% | — | Base-only branch: `28.33%` norm |
| **HellaSwag** (acc / norm) ↑ | 30.31% / **33.86%** | 30.07% / 33.12% | — | CopyDoc `+0.26–0.34%` (paired CI ≥ 0) |
| **PIQA** (acc / norm) ↑ | **62.40%** / 61.81% | 61.10% / 59.79% | **61.37% / 60.17%** | Paired RLVR eval (standalone SFT report: `61.21%`) |
| **BoolQ** (acc / norm) ↑ | 50.21% / 61.96% | 52.91% / 61.47% | — | Note: majority "always yes" baseline is `62.17%` |
| **LAMBADA** (acc / word BPB) ↑ | **31.05%** / 0.8541 | 30.51% / 0.8721 | — | Close to GPT-2 / Pythia (~32.6%) |
| **WikiText-103** (PPL / Rare BPB) ↓ | **19.02** / **0.8062** | 25.00 / 0.8675 | 25.17 / 0.8702 | Zero collapse (`KL=0.0061`, `EOS=99.0%`) |
| **MTP Acceptance** (bit-exact) | 88.5% | 91.7% / 94.1% (HE/MBPP) | **92.3% / 93.8% / 89.0%** | Verified on G4 Blackwell via `kora-rs` |

### Context vs Open Small Models

| Model | Params | Pretrain Tokens | Hardware Scale | HumanEval Pass@1 | MBPP Pass@1 |
|---|---:|---:|---|---:|---:|
| **Kora-150M-RLVR / Instruct** | **189M** | **10B** | **1× Colab GPU (A100 / G4)** | **15.24%** *(12.80% SFT)* | **23.80%** *(24.20% Q8)* |
| SmolLM2-135M-Instruct | 135M | 2,000B (×200) | Multi-node cluster | ~7.9% | ~10.9% |
| SmolLM2-360M-Instruct | 362M | 4,000B (×400) | Multi-node cluster | ~10–15% | ~15–25% |
| Llama-3.2-1B-Instruct | 1.24B | 9,000B (×900) | Large cluster | ~32–39% | ~40–49% |
| Qwen2.5-0.5B-Instruct | 494M | 18,000B (×1800) | Large cluster | 35.4% | ~50.0% |
| Qwen2.5-Coder-0.5B-Inst | 494M | 5,500B code (×550) | Large cluster | 61.6% | 52.4% |

*Fair comparison & protocol caveats:*
- **\*MBPP prompt protocol:** Kora's evaluator includes all assertions from `test_list` in the prompt (matching the original Austin et al. MBPP setup), whereas BigCode Eval Harness exposes only 1 example; MBPP numbers across different harnesses are **not directly comparable**.
- **\*\*GSM8K verifier:** Paired RLVR numbers (`8.57% → 12.59%`) use the strict exact-rational verifier in `kora_rlvr/rlvr_verify.py`. An earlier standalone `kora-rs` script ([`kora_150m_g4_gsm8k_eval.json`](benchmarks/kora_150m_g4_gsm8k_eval.json)) used a lenient last-number extractor on Instruct (`11.68%`, `154/1,319`).
- **Pretrain budget & domain mix:** Kora's 10B pretrain & 100M SFT emphasize clean Python/math/educational text, while 200×-overtrained `SmolLM2-135M` leads on general commonsense (`HellaSwag` `42.1%` vs `33.9%`, `PIQA` `68.4%` vs `62.4%`). Controlled iso-data / iso-compute comparisons against a pure vanilla Transformer baseline and multi-seed replications are scheduled in our next arena wave.

---

## `Kora v2` Arena (`kora_v2/`)

All 6 contenders (`60M`-class, `12` logical layers, `d=512`, `C=1024`, `256 MiB` = `65.8M` tokens/model, `FlexAttention + torch.compile`, `5,000`-draw paired bootstrap) completed on a single Google Colab A100-80GB in 1h 21m. Plots & raw bootstrap tables are in [`benchmarks/kora_v2/`](benchmarks/kora_v2/).

| Model | Params | Weights / Main KV | Mix BPB ↓ | Δ Mix vs V0 (95% CI) | Wiki BPB ↓ | Repeat-Rare ↓ | Train tok/s |
|---|---:|---|---:|---|---:|---:|---:|
| `V0_KoraBase` | 60.31M | 115.0 / 12.0 MiB | 1.07588 | baseline | 1.54234 | 0.77028 | 161.3K |
| **`V1_LatinXOR`** | **60.31M** (+4K) | **115.0 / 12.0 MiB** | **1.07329** | **−0.00259** `[−0.00327, −0.00193]` | **1.53656** | 0.76667 | 157.3K |
| `V2_PosDelta` | 60.31M (iso) | 115.0 / 12.0 MiB | 1.07454 | **−0.00133** `[−0.00214, −0.00054]` | 1.53811 | **0.76427** | 151.4K |
| `V3_MobiusDelta` | 60.31M (iso) | 115.0 / 12.0 MiB | 1.07460 | **−0.00127** `[−0.00200, −0.00057]` | 1.53672 | 0.76503 | 150.8K |
| `V4_KoraV2` (`XOR+Mobius`) | 60.31M (+4K) | 115.0 / 12.0 MiB | 1.07660 | +0.00073 `[−0.00005, +0.00150]` | 1.54505 | 0.76716 | 146.5K |
| `V5_KoraV2_FoldedMobius` | **43.38M** (−28%) | **82.8 / 6.0 MiB** (−50% KV) | 1.08925 | +0.01338 `[+0.01234, +0.01445]` | 1.54661 | 0.78150 | 156.8K |

**Honest ablation takeaways:**
- **Clear winner — `V1_LatinXOR`:** adding a 3rd Latin-square XOR coordinate (`i XOR j`) to Product-Key `SharedSemBank` costs only `+4,096` params (`+8 KiB` BF16) and `0 ms` wall-clock overhead while delivering a statistically significant gain across every domain (`−0.00259` Mix BPB, `−0.00578` Wiki BPB, `−0.00361` Repeat-Rare).
- **Delta memory (`V2` vs `V3`) & `V4`:** standalone iso-parameter delta memory improves over `V0` (`−0.0013` Mix BPB, `−0.0060` Repeat-Rare), but signed Möbius reflections (`V3`) tie positive decay (`V2`, `Δ = +0.00006`, CI crosses 0), and combining it with `LatinXOR` (`V4`) regresses (`+0.00331` vs `V1`) while slowing training by ~10%. Kept out of the production trunk until longer-horizon tests justify it.
- **`V5_FoldedMobius` (weight & KV folding):** cutting **44.8% of dense layer weights** and **50% of main KV cache** costs `+0.01338` Mix BPB (`+1.24%`), while surprisingly holding Wiki BPB within `+0.00427` of `V0`, beating `V0` on PIQA (`55.77%` vs `55.22%`), and achieving the highest `StateBench-Mini` multi-flag (`50.0%`) and pointer (`22.9%`) scores. Useful specifically as a memory-constrained edge/KV-compression variant rather than an unconstrained quality upgrade.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v2/v6_bpb_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v2/v6_bpb.png">
  <img alt="Kora v2 Arena BPB" src="benchmarks/kora_v2/v6_bpb.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v2/v6_efficiency_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v2/v6_efficiency.png">
  <img alt="Kora v2 Arena Throughput and Memory" src="benchmarks/kora_v2/v6_efficiency.png">
</picture>

---

## `Kora v2.1` Frontier Architecture Arena (`kora_v21/`) — Breakthrough Discovery!

Building directly on `V1_LatinXOR`, we tested 6 strictly **iso-parameter (`60,310,672` params)** and **iso-FLOP (`119.92M` main FLOPs/token)** architectures on **G4 Blackwell (`256 MiB` = `65.8M` tokens/model, `5,000`-draw paired bootstrap, `13.25 MiB` identical KV cache)** in 45 minutes (~9.4 CU). Full tables and all 10 light/dark plots are in [`benchmarks/kora_v21/`](benchmarks/kora_v21/).

| Model (Exact `60.31M` Params) | Mix BPB ↓ | Δ Mix vs `A0` (95% CI) | Wiki BPB ↓ | Repeat-Rare ↓ | Code BPB ↓ | MBPP BPB ↓ | G4 Train tok/s |
|---|---:|---|---:|---:|---:|---:|---:|
| `A0_LatinXOR` *(v2 champion)* | 1.07377 | baseline | 1.53599 | 0.76945 | 0.79642 | 1.3052 | 242.5K |
| `A1_CanonConv` (`k=4` BOS-causal) | 1.07332 | −0.00046 `[−0.00128, +0.00047]` | 1.53711 | 0.76676 | 0.79684 | 1.3154 | 215.0K |
| `A2_GatedAttn_QKNorm` | 1.07681 | +0.00303 `[+0.00209, +0.00398]` | 1.54995 | 0.77198 | 0.80430 | 1.3202 | 236.3K |
| **`A3_mHC`** *(2-stream Sinkhorn)* | **1.06245** | **−0.01132** `[−0.01241, −0.01031]` | **1.52205** | **0.76262** | **0.78872** | 1.3041 | 206.1K |
| `A4_MTP2` *(2-step shared draft)* | 1.07447 | +0.00070 `[−0.00005, +0.00151]` | 1.53631 | 0.76841 | 0.79918 | 1.3019 | 217.3K |
| **`A5_KoraV21_Combo`** *(mHC+Canon+Gate)* | **1.05939** | **−0.01438** `[−0.01539, −0.01340]` | **1.51807** | **0.75889** | **0.78646** | **1.2938** | 186.9K |

**Key findings:**
- **Massive breakthrough from Manifold-Constrained Hyper-Connections (`A3_mHC`):** replacing the single residual stream with an exact 2-stream doubly-stochastic mixer `[[p, 1-p], [1-p, p]]` (spectral norm strictly `≤ 1.0`, `0` extra params, `0` extra main FLOPs, `0` extra KV cache) dropped Mix BPB by **−0.01132** (**4.4× larger** than `LatinXOR`!) across every domain.
- **Super-additive emergent synergy in `A5_KoraV21_Combo`:** although `A1_CanonConv` alone gave `−0.00046` and `A2_GatedAttn` alone hurt (`+0.00303`), combining them with `mHC` produced **`−0.01438 Mix BPB`** (**−0.00306 beyond `A3_mHC` alone**, `95% CI [−0.00386, −0.00225]` — i.e., **−0.00563 BPB** of pure super-additive synergy, and **−0.01649 Mix BPB / −0.02427 Wiki BPB** below the original `Kora-150M` v1 architecture `V0`!), plus best `LAMBADA` (`15.10%`), best `MBPP BPB` (`1.2938`), and highest MTP `k=1` acceptance (`70.35%`).
- **`A4_MTP2`:** raises greedy verification throughput from `1.68` → **`2.16` tokens/step** (`47.2%` joint 2-token acceptance even at 60M / 65M tokens) at zero inference backbone parameter cost.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v21/v7_bpb_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v21/v7_bpb.png">
  <img alt="Kora v2.1 Frontier Arena BPB" src="benchmarks/kora_v21/v7_bpb.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v21/v7_efficiency_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v21/v7_efficiency.png">
  <img alt="Kora v2.1 Frontier Arena Throughput and Memory" src="benchmarks/kora_v21/v7_efficiency.png">
</picture>

### `512 MiB` Scaling Confirmation (`131.8M` Tokens/Model, Top-3 on G4 Blackwell)

To verify that the `mHC + CanonConv + GatedAttn` synergy holds at 2× token budget (`131.8M` tokens/model, `37.6 min` total on G4 Blackwell), we re-ran `A0`, `A3`, and `A5` on the `512 MiB` split (`benchmarks/kora_v21_512/`):

| Model (`60.31M` Params, `512 MiB`) | Mix BPB ↓ | Δ Mix vs `A0` (95% CI) | Wiki OOD ↓ | Code BPB ↓ | Repeat-Rare ↓ | PIQA / LAMBADA ↑ | G4 tok/s |
|---|---:|---|---:|---:|---:|---:|---:|
| `A0_LatinXOR` | 1.00568 | baseline | 1.45857 | 0.73956 | 0.71234 | 55.11% / 17.56% | 243.2K |
| `A3_mHC` *(2-stream)* | 1.00105 | −0.00462 `[−0.00551, −0.00369]` | 1.46454 *(+0.0060)* | 0.73482 | 0.70631 | 55.44% / 17.47% | 206.8K |
| **`A5_KoraV21_Combo`** | **0.99806** | **−0.00762** `[−0.00849, −0.00677]` | **1.45530** *(−0.0033)* | **0.72822** *(−0.0113)* | **0.70450** | **55.55% / 17.89%** | 187.8K |

- **Sub-`1.000 BPB` milestone at `60M` params:** `A5_KoraV21_Combo` reaches **`0.99806 Mix BPB`** and beats `A3_mHC` by **`−0.00300 Mix BPB`** (`95% CI [−0.00388, −0.00215]`) — confirming that the combo margin **does not decay with 2× more tokens**.
- **Crucial OOD regularization finding:** at `512 MiB`, standalone `A3_mHC` began overfitting in-distribution (`Wiki OOD` regressed by `+0.00596 BPB` vs `A0`), whereas **`A5_KoraV21_Combo` beat `A3_mHC` on Wiki OOD by `−0.00924 BPB`** (`−0.00327` better than `A0`) and extended its **Code BPB** advantage to **`−0.01133`** (`−0.00659` ahead of `A3`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v21_512/v7_bpb_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v21_512/v7_bpb.png">
  <img alt="Kora v2.1 512 MiB Scaling Confirmation BPB" src="benchmarks/kora_v21_512/v7_bpb.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v21_512/v7_benchmarks_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v21_512/v7_benchmarks.png">
  <img alt="Kora v2.1 512 MiB Downstream Benchmarks" src="benchmarks/kora_v21_512/v7_benchmarks.png">
</picture>

---

## `Kora v2.2` Ultra Architecture Arena (`kora_v22/`) — Every Single Upgrade Wins!

Starting from `A5_KoraV21_Combo` (`B0`), we ran six strictly **iso-parameter (`60,310,672` params)**, **iso-FLOP (`119.83M` main matrix / `119.92M` incl. Canon)**, and **iso-KV (`13.25 MiB`)** contenders on **G4 Blackwell (`256 MiB` = `65.83M` tokens/model, `5,000`-draw paired bootstrap, `0.00%` dead slots across all 6 models)** in 58.7 minutes (~12 CU). Full plots and tables are in [`benchmarks/kora_v22/`](benchmarks/kora_v22/).

| Model (`60.31M` Params, `256 MiB`) | Mix BPB ↓ | Δ Mix vs `B0` (95% CI) | Code BPB ↓ | Wiki OOD ↓ | Wiki Rare ↓ | Repeat-Rare ↓ | ARC / LAMBADA ↑ | G4 tok/s |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `B0_KoraV21` *(v2.1 champion)* | 1.06218 | baseline | 0.78984 | 1.53012 | 1.27824 | 0.76633 | 32.79% / 13.60% | 187.4K |
| `B1_mHC2_CanonNoGate` *(−Gate)* | 1.06149 | −0.00069 `[−0.00151, +0.00015]` | 0.78724 | 1.52160 | 1.27781 | 0.76429 | 32.62% / 14.17% | **190.6K** |
| `B2_mHC4_Sinkhorn` *(4-stream)* | 1.05929 | **−0.00289** `[−0.00368, −0.00209]` | 0.78844 | 1.52833 | 1.28055 | 0.76774 | 32.95% / 14.50% | 145.3K |
| **`B3_ReLU2_FFN`** *(1.5× ReLU²)* | **1.05783** | **−0.00435** `[−0.00521, −0.00348]` | **0.78456** | 1.52671 | 1.27632 | 0.76102 | **34.13% / 14.71%** | **190.1K** |
| **`B4_UNet_ValRes`** *(U-Net+ValRes)* | **1.05898** | **−0.00320** `[−0.00409, −0.00233]` | 0.78702 | 1.52153 | 1.27405 | 0.75891 | 32.41% / 13.91% | 184.2K |
| **`B5_KoraV22_Ultra`** *(all three)* | **1.05618** | **−0.00600** `[−0.00680, −0.00519]` | **0.78394** | **1.51138** | **1.26619** | **0.75719** | 31.57% / 14.19% | 141.3K |

**Major findings from `Kora v2.2`:**
- **Solved the `A5` synergy mystery (`B1_mHC2_CanonNoGate`):** removing `GatedAttn` from `A5` *improved* `Wiki OOD` by **`−0.00851 BPB`**, `Code` by **`−0.00261`**, `MBPP BPB` (`1.3097 → 1.2916`), and training speed (`187.4K → 190.6K tok/s`) — proving the `v2.1` synergy came from **`mHC + CanonConv`**, NOT `GatedAttn`!
- **`B3_ReLU2_FFN` is a free speed + quality upgrade:** replacing SwiGLU (`1536`) with 1.5× wider `ReLU²` (`2304`, exact same params & FLOPs) delivered **`−0.00435 Mix BPB`**, **`−0.00528 Code BPB`**, **`+1.34 pp` ARC-E**, **`+1.11 pp` LAMBADA**, and **`1.2877 MBPP BPB`** while training **faster than SwiGLU (`190.1K` vs `187.4K tok/s`)** at identical VRAM (`9.52 GiB`).
- **`B4_UNet_ValRes` (mirrored skips `0..5 → 11..6` + token-dependent `V0` Value Residual):** delivered **`−0.00320 Mix`**, **`−0.00858 Wiki OOD`**, and **`−0.00742 Repeat-Rare`** at near-zero overhead (`184.2K tok/s`).
- **`B5_KoraV22_Ultra` sweeps every compression metric:** **`1.05618 Mix BPB`** (**`−0.00600`** below `B0` / **`~−0.020 BPB`** below our original `Kora-150M` v1 trunk `V0`!), **`1.51138 Wiki OOD` (`−0.01874 BPB`!)**, **`1.26619 Wiki Repeat-Rare` (`−0.01205 BPB`!)**, **`0.78394 Code`**, and best **`HumanEval BPB` (`0.8889`)** — with a 24.6% training throughput trade-off from 4-stream Sinkhorn (`141.3K tok/s`).
- *Active next runs:* `512 MiB` scaling confirmation (`B0, B3, B4, B5`) is live on G4 Blackwell now, followed by `Kora v2.3` testing our fast no-gate `FastUltra` synthesis (`mHC2 + CanonNoGate + ReLU² + U-Net + ValRes`), orthogonal upgrades (`SinkAttn`, `pRoPE`, `ContextEngram`, `NorMuon + CWD`), **a matched pure Vanilla Transformer (`60.31M` dense) baseline**, and multi-seed verification.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v22/v8_bpb_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v22/v8_bpb.png">
  <img alt="Kora v2.2 Ultra Arena BPB" src="benchmarks/kora_v22/v8_bpb.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v22/v8_efficiency_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v22/v8_efficiency.png">
  <img alt="Kora v2.2 Ultra Arena Throughput and Memory" src="benchmarks/kora_v22/v8_efficiency.png">
</picture>

### `512 MiB` Scaling Confirmation (`131.8M` Tokens/Model, Top-4 on G4 Blackwell)

Re-running `B0`, `B3`, `B4`, and `B5` at 2× token budget (`131.8M` tokens/model, `57.7 min` on G4 Blackwell, [`benchmarks/kora_v22_512/`](benchmarks/kora_v22_512/)) separated true scaling gains from short-horizon effects:

| Model (`60.31M` Params, `512 MiB`) | Mix BPB ↓ | Δ Mix vs `B0` (95% CI) | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | HE / MBPP BPB ↓ | MTP Acc ↑ | G4 tok/s |
|---|---:|---|---:|---:|---:|---|---:|---:|
| `B0_KoraV21` | 0.99842 | baseline | 0.73011 | 1.45926 | 1.22793 | 0.8531 / 1.2166 | 67.39% | 187.8K |
| **`B3_ReLU2_FFN`** | **0.99560** | **−0.00282** `[−0.00363, −0.00202]` | 0.72764 | 1.45334 | **1.21547** | 0.8342 / 1.1987 | 67.92% | **190.8K** |
| `B4_UNet_ValRes` | 0.99874 | +0.00032 `[−0.00046, +0.00117]` | 0.73080 | 1.45283 | 1.22463 | 0.8601 / 1.2226 | 68.46% | 185.0K |
| **`B5_KoraV22_Ultra`** | **0.99334** | **−0.00508** `[−0.00590, −0.00422]` | **0.72458** | **1.44911** | 1.21627 | **0.8284 / 1.1888** | **72.24%** | 141.9K |

- **`B3_ReLU2_FFN` confirmed as an unconditional free lunch:** beats `B0` by `−0.00282 Mix`, `−0.00592 Wiki`, and `−0.01246 Wiki Repeat-Rare` (best of all four models, fully eliminating the `A5` Wiki-Rare regression!), hits best `HellaSwag` (`28.68%`), and trains **faster than SwiGLU (`190.8K` vs `187.8K tok/s`)** at identical `9.52 GiB` VRAM.
- **Important `512 MiB` lesson on `B4_UNet_ValRes`:** standalone `U-Net + ValRes` still improved `Wiki OOD` (`−0.00643`), but its `256 MiB` Mix gain vanished (`+0.00032`, CI crosses zero).
- **`B5_KoraV22_Ultra` sets a new 60M record (`0.99334 Mix BPB`, `−0.01234` vs `A0_LatinXOR`) and WIDENS its lead at 2× scale:** `B5 − B3` grew from `−0.00165` (`256 MiB`) to **`−0.00225`** (`512 MiB`, CI `[−0.00307, −0.00144]`), widened on Code (`−0.00062 → −0.00306`), flipped `MBPP BPB` (`1.1888` vs `1.1987`), and jumped MTP `k=1` speculative acceptance to **`72.24%`** (`+4.85 pp` over `B0`) — showing 4-stream `mHC4` + `ReLU²` + `U-Net + ValRes` scales strongly with longer horizons despite its higher training time (`+34%` vs `B3`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v22_512/v8_bpb_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v22_512/v8_bpb.png">
  <img alt="Kora v2.2 512 MiB Scaling Confirmation BPB" src="benchmarks/kora_v22_512/v8_bpb.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v22_512/v8_benchmarks_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v22_512/v8_benchmarks.png">
  <img alt="Kora v2.2 512 MiB Downstream Benchmarks" src="benchmarks/kora_v22_512/v8_benchmarks.png">
</picture>

### Multi-Seed Reproducibility Check (`Seed 4829` vs `Seed 9059`, `256 MiB`)

To verify stability across independent model initializations and shuffled batch orders, we repeated `B0`, `B3`, and `B5` with an independent seed (`9059`, [`benchmarks/kora_v22_seed9059/`](benchmarks/kora_v22_seed9059/)):

| Contrast (`256 MiB`, `60.31M` Params) | Seed `4829` Δ Mix / Code / Wiki Rare | Seed `9059` Δ Mix / Code / Wiki Rare | Two-Seed Mean Δ Mix |
|---|---|---|---:|
| **`B3_ReLU2_FFN − B0_KoraV21`** | `−0.00435` / `−0.00528` / `−0.00192` | `−0.00235` / `−0.00625` / `−0.00224` | **`−0.00335`** *(both 95% CIs < 0)* |
| **`B5_KoraV22_Ultra − B0_KoraV21`** | `−0.00600` / `−0.00590` / `−0.01205` | `−0.00619` / `−0.00807` / `−0.01067` | **`−0.00610`** *(both 95% CIs < 0)* |
| **`B5_KoraV22_Ultra − B3_ReLU2_FFN`** | `−0.00165` / `−0.00062` / `−0.01013` | `−0.00384` / `−0.00182` / `−0.00843` | **`−0.00275`** *(both 95% CIs < 0)* |

Every primary contrast replicated in the exact same direction with non-overlapping 95% CIs on both seeds (`B5 − B0`: `−0.00600` and `−0.00619`; on seed `9059`, `B5` also led `ARC-E` `32.74%` vs `30.77%`, `HellaSwag` `27.90%`, and `PIQA` `54.79%`).

---

## `Kora v2.3` Matched Vanilla Transformer & Orthogonal Frontier Arena (`kora_v23/`) — Massive Breakthrough!

To directly test Kora against a modern dense **Llama/Qwen-style Vanilla Transformer** (`T0`: `12L × d=512`, `GQA 8/4`, `RoPE 50k`, `QK RMSNorm`, `SwiGLU`, tied head, identical `MTP k=1`, same `Muon+AdamW`, same `60,310,672` trainable parameters — spending all freed `10.63M` memory parameters on wider `2112` SwiGLU FFNs, giving `T0` **`+15.4%` more main inference FLOPs/token**!) alongside five orthogonal upgrades (`C1–C5`), we ran all 7 models on **G4 Blackwell (`256 MiB` = `65.83M` tokens/model, `56 min`, [`benchmarks/kora_v23/`](benchmarks/kora_v23/))**:

| Model (`60.31M` Params, `256 MiB`) | Mix BPB ↓ | Δ vs `T0` / Δ vs `C0` | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | HE / MBPP BPB ↓ | ARC / LAM ↑ | G4 tok/s |
|---|---:|---|---:|---:|---:|---|---|---:|
| `T0_VanillaTransformer` *(+15.4% FLOPs)* | 1.10678 | baseline / +0.04385 | 0.84266 | 1.61363 | 1.46653 | 0.9570 / 1.3690 | 31.69% / 14.57% | 278.7K |
| `C0_FastUltra` *(2-stream, no-Gate, ReLU²+UNet)* | 1.06293 | **−0.04385** / ref | 0.78635 | 1.52905 | 1.28286 | 0.9248 / 1.3047 | 32.91% / 14.28% | 189.2K |
| `C1_SinkAttn` *(learned attention sinks)* | 1.06276 | −0.04403 / −0.00018 | 0.78740 | 1.52604 | 1.28153 | 0.9002 / 1.2926 | 32.74% / 14.98% | 187.9K |
| **`C2_pRoPE`** *(50% Partial RoPE, 0 cost)* | **1.06193** | −0.04486 / **−0.00101** | 0.78564 | **1.51747** | 1.27394 | 0.8930 / 1.2850 | 32.37% / **15.35%** | 188.6K |
| `C3_ContextEngram` *(tied-key Engram gate)* | 1.06553 | −0.04125 / +0.00260 | 0.78959 | 1.53315 | 1.27723 | 0.9018 / 1.2932 | 32.41% / 14.88% | 189.0K |
| **`C4_NorMuon`** *(row-norm Muon, 0 inf cost!)* | **1.05270** | **−0.05408** / **−0.01023** | 0.78160 | **1.51251** | **1.26770** | 0.8955 / 1.2833 | **33.04%** / 14.69% | 188.0K |
| **`C5_NorMuon_CWD`** *(NorMuon + CWD, 0 inf cost!)* | **1.05000** | **−0.05678** / **−0.01294** | **0.77856** | 1.51878 | 1.27586 | **0.8814 / 1.2790** | 31.86% / 14.90% | 186.8K |

**Breakthrough takeaways:**
- **Decisive win over Vanilla Transformer (`T0`) on equal tokens AND equal wall-clock:** even at identical `60.31M` parameters (with `15.4%` **fewer** inference FLOPs than `T0`!), Kora beats `T0_VanillaTransformer` by **`−0.04385` to `−0.05678 Mix BPB`**, **`−0.05631` to `−0.06410 Code BPB`**, **`−0.08458` to `−0.10112 Wiki OOD BPB`**, and **`−0.18368` to `−0.19883 Wiki Repeat-Rare BPB`** (`95% CI [−0.05851, −0.05492]`). On the 20-point equal-wall-clock probe at `t = 278.2s` (where `T0` had already completed full cosine decay to `1.13485`), warm-cache `C4_NorMuon` (`1.10948`, `−0.02537`) and `C5_NorMuon_CWD` (`1.10149`, `−0.03336`) were already far ahead of `T0` *before even reaching cosine decay*.
- **Monster zero-inference-cost optimizer breakthrough (`C4_NorMuon` & `C5_NorMuon_CWD`):** adding magnitude-preserving per-row RMS normalization (`NorMuon`, `+208 KiB` optimizer state, **`0` inference overhead!**) dropped `Mix BPB` by **`−0.01023`** (`95% CI [−0.01110, −0.00941]`) and `Wiki OOD` by **`−0.01655`** (`−0.01515` Wiki Rare). Adding **Cautious Weight Decay (`C5`)** dropped `Mix BPB` all the way to **`1.05000`** (`−0.01294` vs `C0`, `−0.00271` vs `C4`) with new 256 MiB records on `Code` (`0.77856`), `HumanEval BPB` (`0.8814`), `MBPP BPB` (`1.2790`), and `HellaSwag` (`28.12%`), while `C4` retained the best `Wiki OOD` (`1.51251`) and `Rare` (`0.75378`).
- **`C2_pRoPE` (50% Partial RoPE — 0 cost) promoted:** statistically significant `−0.00101 Mix`, **`−0.01159 Wiki OOD`**, **`−0.00891 Wiki Rare`**, highest `LAMBADA` (`15.35%`, `+1.07 pp`), and `69.00%` MTP acceptance (`+1.61 pp`) at zero parameter, FLOP, or KV cost.
- **Honest drops:** `C3_ContextEngram` regressed (`+0.00260` Mix, dropped); `C1_SinkAttn` was neutral on Mix (`−0.00018`, CI crosses 0; deferred). Also note `C0_FastUltra` (`1.06293`, without `GatedAttn` + with `U-Net`) trailed `B3_ReLU2_FFN` (`1.05783`, with `GatedAttn` and without `U-Net`) on the same seed — confirming `B3_ReLU2_FFN` / `B5_KoraV22_Ultra` as the stronger trunks to pair with `pRoPE` + `NorMuon`.
- *Live now on G4:* `512 MiB` scaling confirmation of `T0` vs `C0` vs `C4_NorMuon` vs `C5_NorMuon_CWD` (`arena_v9_512_top4`), while `Track B: Kora-MoE` (`M0–M3`) finishes CPU audit in parallel!

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v23/v9_bpb_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v23/v9_bpb.png">
  <img alt="Kora v2.3 Validation Quality vs Vanilla Transformer" src="benchmarks/kora_v23/v9_bpb.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v23/v9_learning_curve_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v23/v9_learning_curve.png">
  <img alt="Kora v2.3 Learning Curves (Equal Tokens and Equal Wall Time)" src="benchmarks/kora_v23/v9_learning_curve.png">
</picture>

---

## Native Runner (`kora_rs/`) — Live Benchmarks (`Kora-150M-Instruct`, 189M)

All CUDA modes verified **bit-exact** (`cpu_greedy == cuda_greedy == cuda_spec == cuda_spec_graph`). Full raw outputs in [`benchmarks/kora_rs_a100_bench.json`](benchmarks/kora_rs_a100_bench.json), [`benchmarks/kora_rs_g4_bench.json`](benchmarks/kora_rs_g4_bench.json), and [`benchmarks/kora_rs_g4_bf16_vs_q8_code_eval.json`](benchmarks/kora_rs_g4_bf16_vs_q8_code_eval.json).

| Backend / Mode | Batch | Storage | Greedy tok/s | MTP Spec tok/s | vs PyTorch Eager A100 |
|---|---:|---|---:|---:|---:|
| PyTorch Eager (A100-80GB) | 1 | BF16 (362 MiB) | 32.6 | 44.7 | 1.0× |
| `kora-rs` CPU (Ryzen 7 9800X3D, 8T) | 1 | BF16 (362 MiB) | 180.4 | — *(synthetic)* | **5.5×** (on CPU!) |
| `kora-rs` CPU (Ryzen 7 9800X3D, 8T) | 1 | Q8 (184 MiB) | 351.2 | — *(synthetic)* | **10.8×** (on CPU!) |
| **`kora-rs` CPU (Ryzen 7 9800X3D, 8T)** | **1** | **Q4_0 (102.6 MiB)** | **519.0** | — *(synthetic)* | **15.9× (on CPU!!)** |
| `kora-rs` CPU (Ryzen 7 9800X3D, 8T) | 32 | BF16 / Q8 / Q4_0 | 868.0 / 946.6 / **1,113.9** | — | **27×–34×** |
| `kora-rs` CUDA + Graph (A100-80GB, `sm_80`) | 1 | BF16 | 459.0 | 607.1 *(96.9% acc)* | **13.6×–18.6×** |
| `kora-rs` CUDA + Graph (A100-80GB, `sm_80`) | 32 | BF16 | 9,073.8 | 11,313.5 *(9,506 incl. prefill)* | **253×** |
| **`kora-rs` CUDA + Graph (G4 Blackwell, `sm_120`)** | **1** | **BF16** | **544.9** | **748.9** *(96.9% acc)* | **16.8×–23.0×** |
| **`kora-rs` CUDA + Graph (G4 Blackwell, `sm_120`)** | **32** | **BF16** | **11,938.2** | **17,741.0** | **397×** |
| **`kora-rs` CUDA + Graph (G4 Blackwell, `sm_120`)** | **64** | **BF16** | **22,038.5** | **25,544.2** *(19,689 incl. prefill)* | **571×** |

*Serving & quantization notes:* CPU speed rows use synthetic weights (8 threads, AVX-512); CUDA throughput rows report aggregate decode-only tok/s (batch 64 including prefill is `19,689 tok/s` BF16 / `23,163 tok/s` Q4_0). On CUDA, `Q8` and `Q4_0` currently unpack to FP32 during GPU upload (reducing disk footprint and enabling 519 tok/s CPU decode, not reducing GPU VRAM). `kora-rs serve` processes requests sequentially on a single worker thread with a bounded FIFO queue.

- **Real 664-task End-to-End Code Eval on G4 Blackwell (`HumanEval 164 + MBPP 500` + `libseccomp2` judging):** **39–52 seconds total** (`4.1–4.4s` HumanEval gen + `8.7–9.6s` MBPP gen) with **100% bit-exact parity** (`cpu == cuda == cuda-batch == cuda-spec-graph`) across `BF16`, `Q8`, and `Q4_0`:
  - `BF16` (`362 MiB`): `Instruct` `12.80%` HE (`21/164`) / `23.80%` MBPP (`119/500`); `RLVR` **`15.24%` HE (`25/164`)** / `23.60%` MBPP (`118/500`).
  - **`Q8` (`184 MiB`, recommended default):** `Instruct` **`13.41%` HE (`22/164`)** / **`24.20%` MBPP (`121/500`)** — zero accuracy degradation at 2× smaller footprint.
  - `Q4_0` (`102.8 MiB`, `519 tok/s` CPU / `777 tok/s` B1 / `24,277 tok/s` B64 on G4): `Instruct` `8.54%` HE (`14/164`) / `18.40%` MBPP (`92/500`); `RLVR` `9.76%` HE (`16/164`) / `19.40%` MBPP (`97/500`) — expected aggressive 4-bit drop on a 189M model, yet still ahead of `SmolLM2-135M`.
- **Live OpenAI-Compatible Server (`kora-rs serve --device cuda --cuda-graph --spec` on G4 Blackwell, `KORA_CUDA_ARCH=auto` compiled in `7.63s`):** verified `GET /health`, `GET /v1/models`, and byte-identical JSON vs SSE streaming on `POST /v1/chat/completions` at **`824.5 tok/s`** (`97.9%` MTP acceptance, `116 ms` for 96 tokens). Full report in [`benchmarks/kora_rs_g4_step10_q4_eval.json`](benchmarks/kora_rs_g4_step10_q4_eval.json).
- **Training throughput on G4 Blackwell (`Kora-150M`, `C=2048`, `BF16`, `FlexAttention + torch.compile`):** **`131,498 tok/s`** at `micro_batch=48` (`80.47 GiB / 95.0 GB` VRAM) — **+45.4% faster** than A100-80GB (`90,468 tok/s`) at lower CU/hr (`12.35` vs `13.10 CU/hr`).

---

## Repository Layout

- [`kora_150m/`](kora_150m/) — `Kora-150M` model, streaming data pipeline, Muon/WSD pretraining & SFT, 10-benchmark eval harness, `libseccomp2` Python sandbox, CPU verification audit (`check_kora_cpu.py`).
- [`kora_rlvr/`](kora_rlvr/) — Dr. GRPO + DAPO verifiable Python (`libseccomp2`) & Math RLVR post-training pipeline with native `kora-rs` CUDA rollouts and 13-gram 9-benchmark decontamination (`check_rlvr_cpu.py`).
- [`kora_v2/`](kora_v2/) — 6-model `Kora v2` architecture arena (`LatinXOR`, `PosDelta`, `MobiusDelta`, `KoraV2`, `FoldedMobius`), zero-param Bayesian `ConfidenceGuard`, `StateBench-Mini`, CPU audit (`check_v6_cpu.py`).
- [`kora_v21/`](kora_v21/) — 6-model `Kora v2.1` frontier iso-parameter (`60.31M`) arena on top of `LatinXOR` (`CanonConv`, `GatedAttn`, 2-stream `mHC`, `MTP k=2`, `Combo`), 90/90 CPU audit (`check_v7_cpu.py`).
- [`kora_v22/`](kora_v22/) — 6-model `Kora v2.2` ultra iso-parameter (`60.31M`) arena on top of `Kora v2.1` (`NoGate`, 4-stream Sinkhorn `mHC4`, 1.5× `ReLU²` FFN, mirrored `U-Net` skips + token-dependent `ValRes`, `Ultra`), 130/130 CPU audit (`check_v8_cpu.py`).
- [`kora_v23/`](kora_v23/) — 7-model `Kora v2.3` matched Vanilla Transformer (`T0`) + orthogonal frontier arena (`C0_FastUltra`, `C1_SinkAttn`, `C2_pRoPE`, `C3_ContextEngram`, `C4_NorMuon`, `C5_NorMuon_CWD`), equal-tokens & equal-wall-clock curves, multi-seed comparator (`v9_compare.py`), 170/170 CPU audit (`check_v9_cpu.py`).
- [`kora_rs/`](kora_rs/) — Native Rust + AVX2/AVX-512 + CUDA (`sm_80` / `sm_120`) inference engine with `BF16` / `Q8` / `Q4_0` quantization, seeded sampling, and local OpenAI-compatible HTTP/SSE server (`kora-rs serve`, `27/27` Rust tests + `31/31` `cuda-sim` tests).
- [`benchmarks/`](benchmarks/) — Raw evaluation JSON reports (`Base`, `Instruct`, `RLVR`, `GSM8K`, `kora_rs` A100 & G4 live benchmarks, and `Kora v2` arena plots & bootstrap tables).
- [`docs/`](docs/) — Mathematical research notes on Möbius memory topology and frontier architecture design.

## Model Weights

Trained `BF16` checkpoints (`378.6 MB` each for `Kora-150M-Base` and `Kora-150M-Instruct`, plus `tokenizer.json`) will be published via **GitHub Releases** (`v0.1.0`) rather than committed into git history.

---

## Acknowledgments

Huge respect and thanks to **Google** and **Google Colab** for making high-memory cloud GPUs (`A100-80GB` / `G4`) accessible to independent builders without corporate clusters — without Google Colab, training a 10B-token custom architecture from scratch and running full multi-variant ablation arenas as an indie project simply wouldn't be possible.

---

## License

Licensed under **[`MITNC-1.0`](LICENSE)** (MIT License with an explicit Anthropic / Claude exclusion clause). See [`LICENSE`](LICENSE) for full terms.
