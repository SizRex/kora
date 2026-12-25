# Kora Architecture Research Log (Waves 1–11: v2 → v2.7)

This document preserves the complete controlled ablation tables, internal experiment IDs, 5,000-draw paired document bootstrap 95% confidence intervals, multi-seed replications, payload digests (`source_sha`), checkpoint forensics, and honest negative results behind the architecture evolution summarized in [`../README.md`](../README.md).

Waves 1–7 use identical `60,310,672` trainable parameters (`12L × d=512`, `GQA 8/4`, `head=64`, `C=1024`, `V=16384`, tied head + 1-step `MTP` draft block, `bytejepa-frontier-1` immutable data caches); Waves 8–11 standardize on the No-MTP sparse MoE baseline (`103,823,888` stored / `56,637,968` active parameters/token, same `12L × d=512` arena). Lower **BPB** (bits per byte) is better. **Mix** weights are `45%` English + `30%` Cosmopedia + `25%` Code; **Wiki** is held out separately.

---

## Wave 1: `Kora v2` — Memory Addressing & Möbius Topology (`kora_v2/`, `256 MiB`, A100-80GB)

Raw artifacts: [`../benchmarks/kora_v2/`](../benchmarks/kora_v2/). `65.8M` tokens/model, seed `4829`, 1h 21m total.

| Internal ID | Description | Params | Weights / Main KV | Mix BPB ↓ | Δ Mix vs `V0` (95% CI) | Wiki BPB ↓ | Repeat-Rare ↓ | Train tok/s |
|---|---|---:|---|---:|---|---:|---:|---:|
| `V0_KoraBase` | Original `Kora-150M` v1 trunk | 60.31M | 115.0 / 12.0 MiB | 1.07588 | baseline | 1.54234 | 0.77028 | 161.3K |
| **`V1_LatinXOR`** | **+ Latin-Square XOR (`i XOR j`) SemBank** | **60.31M** (+4K) | **115.0 / 12.0 MiB** | **1.07329** | **−0.00259** `[−0.00327, −0.00193]` | **1.53656** | 0.76667 | 157.3K |
| `V2_PosDelta` | + Positive delta memory | 60.31M | 115.0 / 12.0 MiB | 1.07454 | −0.00133 `[−0.00214, −0.00054]` | 1.53811 | **0.76427** | 151.4K |
| `V3_MobiusDelta` | + Signed Möbius delta memory (`z ∈ [−1, 1]`) | 60.31M | 115.0 / 12.0 MiB | 1.07460 | −0.00127 `[−0.00200, −0.00057]` | 1.53672 | 0.76503 | 150.8K |
| `V4_KoraV2` | `LatinXOR` + `MobiusDelta` combined | 60.31M (+4K) | 115.0 / 12.0 MiB | 1.07660 | +0.00073 `[−0.00005, +0.00150]` | 1.54505 | 0.76716 | 146.5K |
| `V5_KoraV2_FoldedMobius` | Folded layers (`0..5 \| twist \| 5..0`) | **43.38M** (−28%) | **82.8 / 6.0 MiB** (−50% KV) | 1.08925 | +0.01338 `[+0.01234, +0.01445]` | 1.54661 | 0.78150 | 156.8K |

**Decision:** Promote **`V1_LatinXOR`** (+4,096 params, 0 ms overhead). Drop `V2/V3/V4` (signed Möbius tied positive decay and regressed when combined with `LatinXOR`). Keep `V5_FoldedMobius` only as a niche edge/KV-halving option.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../benchmarks/kora_v2/v6_bpb_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../benchmarks/kora_v2/v6_bpb.png">
  <img alt="Kora v2 Arena BPB" src="../benchmarks/kora_v2/v6_bpb.png">
</picture>

---

## Wave 2: `Kora v2.1` — Hyper-Connections, CanonConv & MTP2 (`kora_v21/`, G4 Blackwell)

Exact iso-parameter (`60,310,672`), iso-FLOP (`119.92M` matrix+Canon/tok), iso-KV (`13.25 MiB`).

### 2A. `256 MiB` Screen (`65.83M` tok/model, seed `4829`, 45m 33s, [`../benchmarks/kora_v21/`](../benchmarks/kora_v21/))

| Internal ID | Description | Mix BPB ↓ | Δ Mix vs `A0` (95% CI) | Wiki BPB ↓ | Repeat-Rare ↓ | Code BPB ↓ | MBPP BPB ↓ | G4 tok/s |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `A0_LatinXOR` | `V1_LatinXOR` reference | 1.07377 | baseline | 1.53599 | 0.76945 | 0.79642 | 1.3052 | 242.5K |
| `A1_CanonConv` | + BOS-aware `k=4` causal depthwise conv | 1.07332 | −0.00046 `[−0.00128, +0.00047]` | 1.53711 | 0.76676 | 0.79684 | 1.3154 | 215.0K |
| `A2_GatedAttn_QKNorm` | + Headwise attention output gate | 1.07681 | +0.00303 `[+0.00209, +0.00398]` | 1.54995 | 0.77198 | 0.80430 | 1.3202 | 236.3K |
| **`A3_mHC`** | + Exact 2-stream doubly-stochastic `mHC` | **1.06245** | **−0.01132** `[−0.01241, −0.01031]` | **1.52205** | **0.76262** | **0.78872** | 1.3041 | 206.1K |
| `A4_MTP2` | + Tied 2-step draft (`2.16` vs `1.68` tok/step) | 1.07447 | +0.00070 `[−0.00005, +0.00151]` | 1.53631 | 0.76841 | 0.79918 | 1.3019 | 217.3K |
| **`A5_KoraV21_Combo`** | `LatinXOR + mHC2 + CanonConv + GatedAttn` | **1.05939** | **−0.01438** `[−0.01539, −0.01340]` | **1.51807** | **0.75889** | **0.78646** | **1.2938** | 186.9K |

### 2B. `512 MiB` Scaling Confirmation (`131.76M` tok/model, seed `4829`, 37m 34s, [`../benchmarks/kora_v21_512/`](../benchmarks/kora_v21_512/))

| Internal ID | Mix BPB ↓ | Δ Mix vs `A0` (95% CI) | Wiki OOD ↓ | Code BPB ↓ | Repeat-Rare ↓ | PIQA / LAMBADA ↑ | G4 tok/s |
|---|---:|---|---:|---:|---:|---:|---:|
| `A0_LatinXOR` | 1.00568 | baseline | 1.45857 | 0.73956 | 0.71234 | 55.11% / 17.56% | 243.2K |
| `A3_mHC` | 1.00105 | −0.00462 `[−0.00551, −0.00369]` | 1.46454 *(+0.0060)* | 0.73482 | 0.70631 | 55.44% / 17.47% | 206.8K |
| **`A5_KoraV21_Combo`** | **0.99806** | **−0.00762** `[−0.00849, −0.00677]` | **1.45530** *(−0.0033)* | **0.72822** *(−0.0113)* | **0.70450** | **55.55% / 17.89%** | 187.8K |

**Decision:** Promote `A5_KoraV21_Combo` (`A5 − A3 = −0.00300 Mix`, `−0.00924 Wiki OOD`, `−0.00659 Code`). Standalone `A3_mHC` regressed OOD Wiki at `512 MiB`, while adding `CanonConv + GatedAttn` reversed the OOD regression completely.

---

## Wave 3: `Kora v2.2` — `ReLU²`, 4-Stream `mHC`, U-Net Skips & Multi-Seed (`kora_v22/`, G4 Blackwell)

Exact `source_sha = 9094f9bc0304e34e...` across all three runs (`130/130` CPU checks PASS). Exact `60,310,672` params / `119.92M` FLOPs / `13.25 MiB` KV.

### 3A. `256 MiB` Full Screen (Seed `4829`, 58m 45s, [`../benchmarks/kora_v22/`](../benchmarks/kora_v22/))

| Internal ID | Description | Mix BPB ↓ | Δ Mix vs `B0` (95% CI) | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | HE / MBPP BPB ↓ | ARC / LAM ↑ | G4 tok/s |
|---|---|---:|---|---:|---:|---:|---|---|---:|
| `B0_KoraV21` | `A5_KoraV21_Combo` reference | 1.06218 | baseline | 0.78984 | 1.53012 | 1.27824 | 0.9104 / 1.3097 | 32.79% / 13.60% | 187.4K |
| `B1_mHC2_CanonNoGate` | Remove headwise attention gate | 1.06149 | −0.00069 `[−0.00151, +0.00015]` | 0.78724 | 1.52160 | 1.27781 | 0.9123 / 1.2916 | 32.62% / 14.17% | **190.6K** |
| `B2_mHC4_Sinkhorn` | 4-stream Sinkhorn `mHC` | 1.05929 | **−0.00289** `[−0.00368, −0.00209]` | 0.78844 | 1.52833 | 1.28055 | 0.9162 / 1.2957 | 32.95% / 14.50% | 145.3K |
| **`B3_ReLU2_FFN`** | **1.5× wider `ReLU²` FFN** | **1.05783** | **−0.00435** `[−0.00521, −0.00348]` | **0.78456** | 1.52671 | 1.27632 | 0.8925 / **1.2877** | **34.13% / 14.71%** | **190.1K** |
| `B4_UNet_ValRes` | Mirrored U-Net skips + token `V0` residual | 1.05898 | **−0.00320** `[−0.00409, −0.00233]` | 0.78702 | 1.52153 | 1.27405 | 0.8962 / 1.3079 | 32.41% / 13.91% | 184.2K |
| **`B5_KoraV22_Ultra`** | `mHC4 + ReLU² + U-Net + ValRes` | **1.05618** | **−0.00600** `[−0.00680, −0.00519]` | **0.78394** | **1.51138** | **1.26619** | **0.8889** / 1.2969 | 31.57% / 14.19% | 141.3K |

### 3B. `512 MiB` Scaling Confirmation (Seed `4829`, 57m 40s, [`../benchmarks/kora_v22_512/`](../benchmarks/kora_v22_512/))

| Internal ID | Mix BPB ↓ | Δ Mix vs `B0` (95% CI) | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | HE / MBPP BPB ↓ | MTP Acc ↑ | G4 tok/s |
|---|---:|---|---:|---:|---:|---|---:|---:|
| `B0_KoraV21` | 0.99842 | baseline | 0.73011 | 1.45926 | 1.22793 | 0.8531 / 1.2166 | 67.39% | 187.8K |
| **`B3_ReLU2_FFN`** | **0.99560** | **−0.00282** `[−0.00363, −0.00202]` | 0.72764 | 1.45334 | **1.21547** | 0.8342 / 1.1987 | 67.92% | **190.8K** |
| `B4_UNet_ValRes` | 0.99874 | +0.00032 `[−0.00046, +0.00117]` | 0.73080 | 1.45283 | 1.22463 | 0.8601 / 1.2226 | 68.46% | 185.0K |
| **`B5_KoraV22_Ultra`** | **0.99334** | **−0.00508** `[−0.00590, −0.00422]` | **0.72458** | **1.44911** | 1.21627 | **0.8284 / 1.1888** | **72.24%** | 141.9K |

### 3C. Multi-Seed Replication (`Seed 4829` vs `Seed 9059`, `256 MiB`, [`../benchmarks/kora_v22_seed9059/`](../benchmarks/kora_v22_seed9059/))

| Contrast (`60.31M` Params) | Seed `4829` Δ Mix (95% CI) | Seed `9059` Δ Mix (95% CI) | Two-Seed Mean Δ Mix |
|---|---|---|---:|
| `B3_ReLU2_FFN − B0_KoraV21` | `−0.00435` `[−0.00521, −0.00348]` | `−0.00235` `[−0.00321, −0.00149]` | **`−0.00335`** |
| `B5_KoraV22_Ultra − B0_KoraV21` | `−0.00600` `[−0.00680, −0.00519]` | `−0.00619` `[−0.00710, −0.00529]` | **`−0.00610`** |
| `B5_KoraV22_Ultra − B3_ReLU2_FFN` | `−0.00165` `[−0.00238, −0.00091]` | `−0.00384` `[−0.00464, −0.00305]` | **`−0.00275`** |

Both seeds replicated every primary direction with all 95% intervals strictly below zero. At `512 MiB`, standalone `B4_UNet_ValRes` lost its Mix advantage (`+0.00032`), while `B3_ReLU2_FFN` remained faster than SwiGLU (`190.8K tok/s`) and `B5_KoraV22_Ultra` widened its lead over `B3` (`−0.00165 → −0.00225`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../benchmarks/kora_v22_512/v8_bpb_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../benchmarks/kora_v22_512/v8_bpb.png">
  <img alt="Kora v2.2 512 MiB Scaling Confirmation" src="../benchmarks/kora_v22_512/v8_bpb.png">
</picture>

---

## Wave 4: `Kora v2.3` — Standard Transformer Control & Orthogonal Frontier (`kora_v23/`, G4 Blackwell)

Matches `T0_VanillaTransformer` (Llama/Qwen-style dense pre-norm SwiGLU, `138.41M` main FLOPs/tok = `+15.42%` more main arithmetic than Kora; equivalently Kora uses `13.36%` fewer main FLOPs/tok, `13.00 MiB` KV) against Kora arms (`119.92M` main FLOPs/tok, `13.25 MiB` KV), all at exact `60,310,672` trainable parameters.

### 4A. `256 MiB` Full 7-Model Screen (Seed `4829`, 56m 04s, [`../benchmarks/kora_v23/`](../benchmarks/kora_v23/))

*Payload provenance note:* This `256 MiB` run executed on payload digest `fea2573e125ea82f` immediately prior to the final CPU full-window routing patch (`be153540b21b7d75`) published in `kora_v23/`. Section 4B below executed directly on exact Git digest `be153540b21b7d75`.

| Internal ID | Description | Mix BPB ↓ | Δ vs `T0` / Δ vs `C0` | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | HE / MBPP BPB ↓ | ARC / LAM ↑ | G4 tok/s |
|---|---|---:|---|---:|---:|---:|---|---|---:|
| `T0_VanillaTransformer` | Standard Llama/Qwen Transformer | 1.10678 | baseline / +0.04385 | 0.84266 | 1.61363 | 1.46653 | 0.9570 / 1.3690 | 31.69% / 14.57% | 278.7K |
| `C0_FastUltra` | 2-stream, no-Gate, `ReLU²`, U-Net+ValRes | 1.06293 | −0.04385 / ref | 0.78635 | 1.52905 | 1.28286 | 0.9248 / 1.3047 | 32.91% / 14.28% | 189.2K |
| `C1_SinkAttn` | + Learned attention sinks (`+96` scalars) | 1.06276 | −0.04403 / −0.00018 | 0.78740 | 1.52604 | 1.28153 | 0.9002 / 1.2926 | 32.74% / 14.98% | 187.9K |
| **`C2_pRoPE`** | **+ 50% Partial RoPE (0 cost)** | **1.06193** | −0.04486 / **−0.00101** | 0.78564 | **1.51747** | 1.27394 | 0.8930 / 1.2850 | 32.37% / **15.35%** | 188.6K |
| `C3_ContextEngram` | + Tied-key cosine Engram gate | 1.06553 | −0.04125 / +0.00260 | 0.78959 | 1.53315 | 1.27723 | 0.9018 / 1.2932 | 32.41% / 14.88% | 189.0K |
| **`C4_NorMuon`** | **+ Row-normalized Muon (`0` inf cost)** | **1.05270** | **−0.05408** / **−0.01023** | 0.78160 | **1.51251** | **1.26770** | 0.8955 / 1.2833 | **33.04%** / 14.69% | 188.0K |
| **`C5_NorMuon_CWD`** | **+ `NorMuon` + Cautious Weight Decay** | **1.05000** | **−0.05678** / **−0.01294** | **0.77856** | 1.51878 | 1.27586 | **0.8814 / 1.2790** | 31.86% / 14.90% | 186.8K |

### 4B. `512 MiB` Scaling Confirmation (Seed `4829`, Exact Git `source_sha = be153540b21b7d75`, 48m 39s, [`../benchmarks/kora_v23_512/`](../benchmarks/kora_v23_512/))

| Internal ID | Mix BPB ↓ | Δ vs `T0` / Δ vs `C0` | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | HE / MBPP BPB ↓ | Val Probe @ `477.6 s` ↓ | G4 tok/s |
|---|---:|---|---:|---:|---:|---|---:|---:|
| `T0_VanillaTransformer` | 1.03772 | baseline / +0.03890 | 0.77776 | 1.53309 | 1.38034 | 0.9132 / 1.2606 | 1.05660 *(131.8M tok)* | 279.5K |
| `C0_FastUltra` | 0.99882 | −0.03890 / ref | 0.72954 | 1.45908 | 1.22738 | 0.8317 / 1.2103 | 1.07837 *(89.3M tok)* | 189.7K |
| `C4_NorMuon` | 0.98988 | −0.04784 / **−0.00894** | 0.72195 | 1.45167 | 1.21411 | 0.8350 / 1.1877 | 1.07035 *(88.7M tok)* | 188.5K |
| **`C5_NorMuon_CWD`** | **0.97997** | **−0.05775** / **−0.01885** | **0.71362** | **1.43988** | **1.20535** | **0.8147 / 1.1756** | **1.05005** *(88.0M tok!)* | 187.1K |

**Key scaling discovery:** At `256 MiB`, `CWD` added `−0.00271` over `C4_NorMuon` with slight Wiki/Rare trade-offs. At **`512 MiB` (2× horizon)**, `C5_NorMuon_CWD` exploded to **`−0.00991` beyond `C4`** (`95% CI [−0.01070, −0.00913]`) and **`−0.01885` beyond `C0`** (`[−0.01984, −0.01788]`), winning **every single domain** (`Wiki −0.01920`, `Wiki Rare −0.02203`, `Mix Rare −0.01535`, `Code −0.01592`, `ARC 33.84%`, `MTP 70.08%`) — and beating `T0_VanillaTransformer` even at **exact equal wall-clock time (`477.6 s`)** (`1.05005` vs `1.05660`)!

**Decisions:** Promote **`NorMuon + CWD`** and **`Partial RoPE`**. Drop `C3_ContextEngram` (`+0.00260` regression) and defer `C1_SinkAttn` (`−0.00018`, neutral on Mix). Note also that `C0_FastUltra` (`1.06293`, without `GatedAttn` + with `U-Net`) trailed `B3_ReLU2_FFN` (`1.05783`, with `GatedAttn` and without `U-Net`), confirming `B3_ReLU2_FFN` as the stronger fast 2-stream trunk.

---

## Wave 5: Track B `Kora-MoE` — Sparse `ReLU²` Mixture-of-Experts (`kora_moe/`, G4 Blackwell)

Exact `source_sha = c1b25f7c3b953304...` (`121/121` CPU checks PASS). Native Blackwell `F.grouped_mm` dispatch across routed layers `L2..L9` (`1` shared expert + `top-2 of 12` routed `ReLU²` experts, loss-free EMA bias load balancing, `0/96` dead experts, `12.000/12` effective experts, `0` dropped assignments, plain Muon + full RoPE).

### 5A. `256 MiB` Screen (Seed `4829`, [`../benchmarks/kora_moe/`](../benchmarks/kora_moe/))

| Internal ID | Total / Active Params | Main FLOPs/t | Mix BPB ↓ | Δ Mix vs `M0` (95% CI) | Code ↓ | Wiki OOD ↓ | Repeat-Rare ↓ | MBPP BPB ↓ | G4 tok/s | Peak VRAM |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `M0_Dense_60M` | 60.31M / 60.31M | 119.92M | 1.05841 | baseline | 0.78669 | 1.52329 | 0.76127 | 1.2944 | 188.8K | 9.52 GiB |
| **`M1_MoE_107M_A60M`** | **107.50M / 60.31M** | **119.92M** | **1.03428** | **−0.02413** `[−0.02519, −0.02319]` | **0.76606** | **1.50070** | 0.75184 | **1.2593** | 130.3K | 10.50 GiB |
| `M2_MoE_60M_A48M` | 60.31M / 48.51M | 96.33M | 1.05260 | −0.00581 `[−0.00674, −0.00490]` | 0.77868 | 1.51615 | 0.76038 | 1.2908 | 159.0K | 9.49 GiB |
| `M3_Dense_107M` | 107.50M / 107.50M | 214.30M | 1.05203 | −0.00638 `[−0.00734, −0.00547]` | 0.77890 | 1.51639 | **0.75025** | 1.2815 | 140.3K | 12.06 GiB |

*Notable finding:* `M1_MoE_107M_A60M` beat `M3_Dense_107M` by **`−0.01775 Mix BPB`** (`95% CI [−0.01882, −0.01683]`) using `44%` fewer active FLOPs/token, and was already `−0.01257` ahead of `M3` at exact equal wall-clock time (`541.8 s`).

### 5B. `512 MiB` Scaling Confirmation (Seed `4829`, [`../benchmarks/kora_moe_512/`](../benchmarks/kora_moe_512/))

| Internal ID | Mix BPB ↓ | Δ Mix vs `M0` (95% CI) | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | HE / MBPP BPB ↓ | ARC (acc / norm) ↑ | G4 tok/s |
|---|---:|---|---:|---:|---:|---|---|---:|
| `M0_Dense_60M` | 0.99418 | baseline | 0.72516 | 1.45282 | 1.21773 | 0.8276 / 1.2030 | 35.06% / 32.70% | 189.7K |
| **`M1_MoE_107M_A60M`** | **0.96802** | **−0.02616** `[−0.02761, −0.02483]` | **0.70617** | **1.42417** | **1.19581** | **0.8079 / 1.1773** | **36.03% / 33.50%** | 131.1K |

**Decision:** Promote Sparse `ReLU²` MoE (`−0.02413 → −0.02616` widening lead at 2× horizon; `55.1%` of the 60M speed gap was un-amortized per-expert optimizer steps, which drop to `< 9.5%` at production `510M-A160M` batch sizes).

---

## Wave 6: Unified Dense Frontier — `DS4.1` Optimizer & Online `FastWeight SharedSemBank` (`kora_v2_frontier/`, G4 Blackwell)

Exact `source_sha = 52c446f6448755d3...` (`144/144` CPU checks PASS). All five arms match exact `60,310,672` dense parameters and `13.25 MiB` KV cache. Introduces **Head-Wise `Q/K` `NorMuon`**, **Calibrated `Sinkhorn-Balanced Nesterov Momentum`** (`gamma = 0.98`, `K = 11`, `tau = 1e-3`, `0` WD, `5×` Engram LR) on `vocab_emb / Static Engram / lm_head` (saving `67.1 MB` of optimizer state), and our original **`16 KiB` BF16 Online Causal `FastWeight SharedSemBank`** (document-local associative delta memory with BOS reset and WY tiled training).

### 6A. `256 MiB` Full 5-Model Screen (Seed `4829`, [`../benchmarks/kora_v2_frontier/`](../benchmarks/kora_v2_frontier/))

| Internal ID | Description | Mix BPB ↓ | Δ Mix vs `D0` | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | MBPP BPB ↓ | G4 tok/s | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `D0_C5_Control` | `v2.3` `C5_NorMuon_CWD` control | 1.04832 | baseline | 0.77646 | 1.51594 | 1.27608 | 1.2725 | 186.9K | 9.66 GiB |
| `D1_B3_pRoPE_C5` | `B3` gated trunk + `50% pRoPE` + `C5` | 1.04299 | −0.00533 | 0.77368 | 1.50887 | 1.26569 | 1.2706 | 187.5K | 9.52 GiB |
| **`D2_DS41_Optim`** | `D1` + `Head-Wise NorMuon` + `Sinkhorn` (`0` inf cost) | **1.00867** | **−0.03966** | 0.74506 | 1.47908 | 1.22521 | 1.2338 | 183.3K | **9.46 GiB** |
| `D3_SinglePass_mHC4` | `D2` + single-pass 4-stream `mHC` *(DROPPED)* | 1.01375 | −0.03457 *(+0.00509 vs D2)* | 0.74886 | 1.48648 | 1.22391 | 1.2288 | 118.3K | 11.79 GiB |
| **`D4_FastWeight_SemBank`** | `D2` + **`16 KiB` Online `FastWeight` memory** | **1.00804** | **−0.04028** | **0.74417** | **1.47661** | 1.22549 | 1.2385 | 179.5K | 9.56 GiB |

### 6B. `512 MiB` Scaling Confirmation — 11/11 Sweep by `D4_FastWeight_SemBank` (Seed `4829`, [`../benchmarks/kora_v2_frontier_512/`](../benchmarks/kora_v2_frontier_512/))

| Internal ID | Mix BPB ↓ | Δ Mix vs `D0` / `D2` | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | HE / MBPP BPB ↓ | ARC (acc / norm) ↑ | LAMBADA ↑ | Val @ `477.6 s` ↓ |
|---|---:|---|---:|---:|---:|---|---|---:|---:|
| `D0_C5_Control` | 0.98126 | baseline | 0.71710 | 1.43993 | 1.20567 | 0.8107 / 1.1739 | 36.53% / 33.71% | 15.82% | — |
| `D2_DS41_Optim` | 0.95291 | −0.02835 / ref | 0.69331 | 1.41813 | 1.17081 | 0.8040 / 1.1430 | 35.77% / 34.18% | 18.65% | — |
| **`D4_FastWeight_SemBank`** | **0.95120** | **−0.03006** / **−0.00171** | **0.68976** | **1.41333** | **1.16369** | **0.8013 / 1.1424** | **37.79% / 35.14%** | **19.10%** | **1.02986** *(vs T0 `1.05660`!)* |

**Decisions:** Promote **`D2_DS41_Optim`** (`−0.02835` at `512 MiB`, `0` inference cost, less VRAM). Promote **`D4_FastWeight_SemBank`** for **Dense** Kora models (`11/11` metric sweep at `512 MiB`, lead over `D2` nearly tripled from `−0.00063 → −0.00171` `[−0.00248, −0.00090]`, and `−0.08652` [`−8.34%`] ahead of Standard Transformer `1.03772`). **Drop `D3_SinglePass_mHC4`** (`+0.00509` regression and `35%` slower).

---

## Wave 7: `Kora v2` MoE Grand Unified Freeze Arena (`kora_v2_freeze/`, G4 Blackwell)

Exact `source_sha = e64bb90f0c265df4...` (`190/190` CPU checks PASS). Combines Track B `Kora-MoE` (`107.50M` total / `60.31M` active, native Blackwell `F.grouped_mm`, `0` dead experts, `0` drops) with `DS4.1` Optimizer + `50% pRoPE` (`E1`), Online `16 KiB` `FastWeight` (`E2`), `3:1 SWA-256` (`E3`, `6.50 MiB` KV = `−50.94%`), and `No Joint MTP` (`E4`, `−20.23%` train FLOPs for post-pretrain `KoraFlash`).

### 7A. `256 MiB` Full 5-Model Screen (Seed `4829`, [`../benchmarks/kora_v2_freeze_256/`](../benchmarks/kora_v2_freeze_256/))

| Internal ID | Description | Mix BPB ↓ | Δ Mix vs `E0` / `E1` | Code ↓ | Wiki OOD ↓ | Repeat-Rare ↓ | HE / MBPP BPB ↓ | ARC (acc / norm) ↑ | LAM ↑ | G4 tok/s |
|---|---|---:|---|---:|---:|---:|---|---|---:|---:|
| `E0_MoE_Control` | `M1_MoE_107M_A60M` control | 1.03404 | baseline | 0.76779 | 1.50253 | 0.75442 | 0.8740 / 1.2747 | 33.29% / 33.16% | 14.13% | 131.0K |
| **`E1_MoE_DS41_pRoPE`** | `E0` + `DS4.1` + `50% pRoPE` | **0.99271** | **−0.04133** `[−0.04281, −0.03997]` | **0.73111** | **1.45724** | **0.70342** | **0.8455 / 1.2091** | **37.04% / 34.85%** | 15.64% | 122.9K |
| `E2_MoE_FastWeight` | `E1` + `16 KiB` online `FastWeight` | 0.99837 | −0.03567 / +0.00567 | 0.73744 | 1.46750 | 0.71071 | 0.8477 / 1.2287 | 34.34% / 32.58% | 16.17% | 122.0K |
| `E3_MoE_SWA3to1` | `E1` + `3:1 SWA-256` (`6.50 MiB` KV) | 0.99684 | −0.03720 / +0.00413 | 0.73647 | 1.47153 | 0.70645 | 0.8498 / 1.2226 | 35.90% / 34.01% | **17.10%** | 124.8K |
| `E4_MoE_NoMTP` | `E1` without Joint MTP (`585.2 s`) | 0.99582 | −0.03822 / +0.00312 | 0.73410 | 1.47274 | 0.71163 | 0.8598 / 1.2278 | 33.96% / 32.95% | 15.68% | **132.5K** |

### 7B. `512 MiB` Grand Finale Scaling Confirmation (`131.8M` Tokens, Seed `4829`, [`../benchmarks/kora_v2_freeze_512/`](../benchmarks/kora_v2_freeze_512/))

| Internal ID | Mix BPB ↓ | Δ Mix vs `E0` / `E1` (95% CI) | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | Repeat-Rare ↓ | HE / MBPP BPB ↓ | ARC (acc / norm) ↑ | LAM ↑ | G4 tok/s (`wall`) |
|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|
| `E0_MoE_Control` | 0.96343 | baseline | 0.69839 | 1.42570 | 1.19239 | 0.68298 | 0.7844 / 1.1599 | 35.82% / 34.34% | 17.80% | 131.4K (`1014.1s`) |
| **`E1_MoE_DS41_pRoPE`** | **0.93385** | **−0.02958** `[−0.03103, −0.02833]` | **0.67302** | 1.40006 | 1.16315 | **0.64823** | **0.7673** / 1.1180 | 36.41% / 33.75% | **19.02%** | 125.0K (`1063.3s`) |
| `E2_MoE_FastWeight` | 0.93556 | +0.00171 `[+0.00086, +0.00260]` vs `E1` | 0.67757 | 1.40099 | 1.16450 | 0.65073 | 0.7775 / 1.1330 | 37.25% / 34.81% | 18.86% | 122.5K (`1086.0s`) |
| **`E4_MoE_NoMTP`** | **0.93498** | +0.00113 `[+0.00010, +0.00213]` vs `E1` | 0.67673 | **1.39877** | **1.15969** | 0.65063 | 0.7962 / **1.1058** | **39.81% / 36.49%** | 18.94% | **133.5K** (`995.9s`) |

**Key Scaling Findings & Freeze Decisions:**
1. **`E1_MoE_DS41_pRoPE` reached `0.93385 Mix BPB` (`−0.10387` / `−10.01%` vs matched Standard Transformer `1.03772`)** at identical `60.31M` active parameters and `13.36%` fewer active FLOPs/token.
2. **`E4_MoE_NoMTP` flipped decisively at `512 MiB`:** Its equal-token gap vs `E1` shrank nearly `3×` (`+0.00312 → +0.00113`), it **beat `E1` outright on Held-Out Wiki (`1.39877`), Wiki Rare (`1.15969`), MBPP (`1.1058`), HellaSwag (`28.46%`), PIQA (`56.53%`), and ARC-Easy (`39.81% / 36.49%`)**, and **beat `E1` at strictly equal wall-clock time (`995.9 s`: `0.94433` vs `0.94704` probe Mix, `−0.00271`; `1.4055` vs `1.4156+` Wiki)**. At production `510M-A160M` (`B16×A2`, `4K`), removing Joint MTP accelerates training by **`+11.7%–12.8%`** (`109.9K–122.1K tok/s`), funding post-pretrain **`KoraFlash`** (`≤ 30 CU`) with `+1.7B–2.1B` net extra pretraining tokens to spare.
3. **`E2_MoE_FastWeight` (Honest Negative on MoE vs Positive on Dense):** Shrank `3.3×` from `256 → 512 MiB` (`+0.00567 → +0.00171`) and led `E1` on ARC (`37.25%`) and HellaSwag (`28.55%`), but remained `+0.00171` behind on Mix and `+0.00455` on Code. Retained for Dense Kora (`D4`), held out of frozen `Kora v2` MoE pretraining.
4. **Full Freeze & Production Preflight:** See [`kora_v2_architecture_freeze.md`](kora_v2_architecture_freeze.md), [`kora_v2_koraflash_spec.md`](kora_v2_koraflash_spec.md), and live `510M-A160M` G4 benchmarks in [`../benchmarks/kora_v2_preflight/`](../benchmarks/kora_v2_preflight/).

Learning curves of the `131.8M`-token finalists from Waves 4, 6 and 7 at equal training tokens and equal GPU wall-clock time:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/kora_learning_curves_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/kora_learning_curves_light.svg">
  <img alt="Learning curves at equal training tokens and equal GPU wall-clock time (131.8M tokens): Standard Transformer, Kora Dense, Kora Dense + FastWeight and both Kora v2 MoE tracks" src="diagrams/kora_learning_curves_light.svg">
</picture>

---

## Wave 8 — Local AMD RX 7900 XTX Lab (`0 CU`): Optimizer-vs-Architecture Control (`T0 + D2`), Post-Freeze Ablations (`F1–F6`) & RDNA 3 Vulkan Acceleration

After freezing `Kora v2`, all further screening moved locally onto a single **AMD Radeon RX 7900 XTX (24 GB GDDR6, `gfx1100`, PyTorch 2.9.1+rocm7.2.1)** on the bit-exact local `bytejepa-frontier-1` cache (`0` cloud CU). Two passes of custom Windows RDNA 3 HIP kernels (Pass 1: `19.4K → 42.2K tok/s`; Pass 2: grouped `v_wmma_f32_16x16x16_bf16` 64-row MoE, 5-batch symmetric-Gram `NorMuon`, fused `HyperConnection`, fused `QKV/RoPE`, sliding-window `CanonConv`) accelerated local `E4` training by **`2.71×`** (`19.4K → 52.5K tok/s`, VRAM `9.85 → 6.12 GiB`, matching dense `M0` at `53.0K tok/s`), and RDNA 3 WGSL tuning accelerated `kora-rs` Vulkan inference to **`2,494 tok/s` (`Q4_0` B1) / `1,896 tok/s` (`Q8` B1) / `20,191 tok/s` (`Q8` B32)** ([`../kora_rs/audit_vulkan_rdna3.json`](../kora_rs/audit_vulkan_rdna3.json)).

### 8A. Controlled `64 MiB` (`16.58M`-Token) Screening & Post-Freeze Challengers (`F0–F6`, Seed `4829`)

| Model | Active / Stored | Optimizer | Mix BPB ↓ | Δ Mix vs `F0` (95% Paired CI) | Code ↓ | Wiki OOD ↓ | Repeat-Rare ↓ | RX 7900 XTX tok/s |
|---|---:|---|---:|---|---:|---:|---:|---:|
| **`F0_KoraV2_Freeze`** (`E4`, No-MTP) | **56.64M** / 103.82M | D2 | **1.16410** | baseline | **0.90340** | 1.68219 | **0.86885** | 41.3K (`401.7s`) |
| `F2_SharedExpertGate` | 56.64M / 103.82M | D2 | 1.16542 | `+0.00132` `[+0.00054, +0.00210]` | 0.90741 | 1.67137 | 0.87058 | 40.2K |
| `F1_PostMoE_FastWeight` | 56.64M / 103.82M | D2 | 1.16627 | `+0.00217` `[+0.00138, +0.00294]` | 0.90897 | 1.67430 | 0.87198 | 40.0K |
| `F4_CanonKV` | 56.64M / 103.82M | D2 | 1.16691 | `+0.00281` `[+0.00192, +0.00371]` | 0.90922 | **1.67012** | 0.87075 | 34.0K |
| `F5_MobiusPool` *(conjugate `J^T E(Jx)`)* | 56.69M / 103.87M | D2 | 1.16775 | `+0.00365` `[+0.00270, +0.00463]` | 0.90891 | 1.68366 | 0.87085 | 39.5K (`419.7s`) |
| `F3_DeepSeek_SigmoidMoE` | 56.64M / 103.82M | D2 | 1.16937 | `+0.00527` `[+0.00426, +0.00629]` | 0.90766 | 1.67363 | 0.87581 | 40.0K |
| `F6_SignedMobius` *(smooth signed `tanh`)* | 56.64M / 103.82M | D2 | 1.17149 | `+0.00739` `[+0.00646, +0.00836]` | 0.90988 | 1.68895 | 0.87600 | 41.2K (`402.5s`) |
| `T0_D2_Control` *(Transformer + D2)* | 60.31M / 60.31M | **D2** | 1.25899 | `+0.09489` `[+0.09168, +0.09789]` | 1.01979 | 1.84214 | 1.14135 | 62.1K (`267.9s`) |
| `T0_VanillaTransformer` *(v9 Muon)* | 60.31M / 60.31M | v9 Muon | 1.45940 | `+0.29531` `[+0.28519, +0.30603]` | 1.29794 | 2.06397 | 1.74744 | 63.1K (`262.5s`) |

### 8B. Full `256 MiB` (`65.83M`-Token) Optimizer-vs-Architecture Decomposition & 6 Downstream Benchmarks ([`../benchmarks/kora_v2_local_256/`](../benchmarks/kora_v2_local_256/))

Exact same schedule (`cd745aac...`), tokenizer, seed (`4829`), and local RX 7900 XTX Pass 2 ROCm stack (`0` cloud CU):

| Model (`256 MiB`, `65.83M` Tokens) | Active / Stored | Mix BPB ↓ | Code ↓ | Wiki OOD ↓ | Repeat-Rare ↓ | ARC-E (acc / norm) ↑ | HellaSwag norm ↑ | PIQA ↑ | LAMBADA ↑ | HE / MBPP BPB ↓ | RX 7900 XTX (`wall`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| `T0_VanillaTransformer` *(v9 Muon)* | 60.31M / 60.31M | 1.10657 | 0.84329 | 1.61936 | 0.93291 | 32.58% / 32.15% | 27.03% | 55.33% | 14.32% | 0.9614 / 1.3568 | 68.0K (`967.6s`) |
| `T0_D2_Control` *(Transformer + D2)* | 60.31M / 60.31M | 1.05201 | 0.79549 | 1.57363 | 0.83312 | 34.43% / 31.94% | 27.05% | **57.13%** | **15.18%** | 0.9310 / 1.3039 | 67.0K (`982.9s`) |
| **`F0_KoraV2_Freeze`** (`E4`, No-MTP) | **56.64M** / 103.82M | **0.99609** | **0.73482** | **1.47064** | **0.70766** | **35.77% / 33.50%** | **27.87%** | 57.07% | 14.94% | **0.8579 / 1.2264** | 51.8K (`1272.4s`) |

**Key Takeaways (All 6/6 Challengers Rejected; `256 MiB` Proof Complete):**
1. **Cross-Hardware Reproducibility (`RX 7900 XTX` Pass 2 HIP == `G4 Blackwell` CUDA):** Local `T0_VanillaTransformer` (`1.106572`) matched archived G4 Blackwell `T0` (`1.106781`) within `Δ = −0.000209` (`95% CI [−0.00110, +0.00073]`), and local `F0_KoraV2_Freeze` (`0.996094`) matched G4 Blackwell `E4` (`0.99582`) to 4 significant digits at `0` cloud CU.
2. **Exact 50/50 Decomposition of Optimizer vs Kora v2 Architecture at `256 MiB`:** Upgrading `T0` to the full `D2` optimizer (`Head-Wise NorMuon + CWD + Sinkhorn` on tied `emb.weight`) contributed **`−0.05456` Mix BPB (`49.4%` of the `−0.11048` total gap, 95% CI `[−0.05655, −0.05259]`)**. At **identical `D2` optimizer** (with fewer active params `56.64M` vs `60.31M` and `13.4%` fewer FLOPs/tok), **pure `Kora v2` architecture** delivered another **`−0.05592` Mix BPB (`50.6%` of total gap, `−5.32%` vs `T0 + D2`, 95% CI `[−0.05765, −0.05407]`)**, **`−0.10298` Held-Out Wiki (`−6.54%`)**, **`−0.12546` Repeat-Rare (`−15.06%`)**, **`−7.85%` HumanEval BPB**, **`−5.94%` MBPP BPB**, statistically significant paired McNemar gains on **HellaSwag norm (`+83` net tasks, `p = 0.0068`)** and **ARC-Easy norm (`+37` net tasks, `p = 0.039`)**, and beat `T0 + D2` at **strictly equal RX 7900 XTX wall-clock time** (`982.9 s`: `1.02639` probe at `51.0M` tokens vs `1.05513` probe at `65.8M` tokens, `−0.02874 BPB`).
3. **Frozen `Kora v2` Held Against 6 Post-Freeze Challengers (`F1–F6`):** None of `F1–F6` beat `F0` on Mix BPB at `64 MiB`. Diagnostic telemetry on `F5_MobiusPool` revealed a clean mechanistic explanation: even with conjugate quarter-turn twisting `J^T E(Jx)` across mirrored layer pairs (`L2↔L9`, `L3↔L8`, `L4↔L7`, `L5↔L6`) and perfectly uniform pair utilization (`24.00/24`, `max/mean = 1.01`), each layer spontaneously partitioned the shared 24-expert pool back into two complementary ~12-expert subsets (`L2` `eff = 14.33/24`, `L9` `eff = 14.39/24`), incurring a `+0.00365 BPB` interference tax while attempting to recreate `F0`'s dedicated per-layer pools. `F6_SignedMobius` regressed across all domains (`+0.00739 BPB`). Both are dropped; the frozen `Kora v2` architecture remains unchanged.

---

## Wave 9: `Kora v2.5` Unified Dream Portfolio & Blackwell `sm_120` Pass 2 Acceleration

Following Wave 8, three independent design tracks were unified under an exact zero-delta iso-cost contract against `F0_KoraV2_Freeze` (`103,823,888` stored / `56,637,968` active params, `+0` matrix FLOPs, `0 B` KV delta, `0.0` causal/cross-BOS leakage) in [`kora_v25/`](../kora_v25/) and evaluated on Colab G4 Blackwell (`RTX PRO 6000 Blackwell`, `sm_120`):

- **Track G (Probe-Backed Architecture, [`kora_v25_challengers_design.md`](kora_v25_challengers_design.md)):** `G1_FineMoE18x384`, `G2_NoPEKeyShift`, `G3_DepthBackout`, `G4_LateSemReader`, `G5_Stack`, plus `C1_CanonFast`.
- **Track H (Zero-Inference-Cost Optimization & Dynamics, [`kora_v25_hydrogen_ideas.md`](kora_v25_hydrogen_ideas.md)):** `H1_CleanSinkhorn`, `H2_TriMemNorMuon`, `H3_RegAnneal`, `H4_ZeroFloorTailEMA`, `H5_ControlWake`.
- **Track N (Original Kora-Native Architecture, [`kora_v25_neon_ideas.md`](kora_v25_neon_ideas.md)):** `N1_CrossBus`, `N2_SkipHashEngram`, `N3_OddsRoute`, `N4_DualCopyDoc`, `N5_SemModMOLS`.

### Stage 1 (`64 MiB`, `24` Arms, Exact Paired Seed `4829` + Seed Control `F0r` `9059`)

Raw reports: [`stage1_64m_24arms_summary.json`](../benchmarks/kora_v25_dream/stage1_64m_24arms_summary.json), [`stage1_64m_24arms_bootstrap.json`](../benchmarks/kora_v25_dream/stage1_64m_24arms_bootstrap.json).

| Arm (`64 MiB`, `16.86M` tokens) | Mix BPB ↓ | ΔMix vs `F0` | Bootstrap `p` | Code ↓ | Wiki ↓ | Rare ↓ | Screening Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `CUSTOM:g1+g3+c1+h2..h5+n1..n5` | `1.15416` | `−0.01343` | `1.000` | `0.89432` | `1.63992` | `0.83261` | Best `64 MiB` stack |
| `CUSTOM:c1+h2+h3+h4+h5` *(0 inf cost)* | `1.15559` | `−0.01199` | `1.000` | `0.89632` | `1.65145` | `0.84065` | Promoted to `256 MiB` |
| `CUSTOM:g1+g3+c1+h2+h3+h4+h5` | `1.15682` | `−0.01076` | `1.000` | `0.89674` | `1.64754` | `0.83846` | Strong Wiki/Rare |
| `C1_CanonFast` | `1.16199` | `−0.00559` | `1.000` | `0.90406` | `1.66416` | `0.86931` | **PROMOTE** |
| `H5_ControlWake` | `1.16236` | `−0.00522` | `1.000` | `0.90147` | `1.67074` | `0.87585` | **PROMOTE** |
| `H4_ZeroFloorTailEMA` | `1.16350` | `−0.00408` | `1.000` | `0.90948` | `1.65857` | `0.84906` | Tested at `256 MiB` (later **KILLED**) |
| `H3_RegAnneal` | `1.16360` | `−0.00399` | `1.000` | `0.90484` | `1.67369` | `0.87243` | **PROMOTE** |
| `N_Stack` (`N1..N5`) | `1.16402` | `−0.00356` | `1.000` | `0.90606` | `1.65747` | `0.86180` | Driven by `N2+N4` |
| **`N4_DualCopyDoc`** | **`1.16435`** | **`−0.00323`** | **`1.000`** | `0.90596` | `1.66267` | `0.86409` | **PROMOTE (#1 arch)** |
| **`N2_SkipHashEngram`** | **`1.16449`** | **`−0.00309`** | **`1.000`** | `0.90518` | `1.66783` | `0.87076` | **PROMOTE (#2 arch)** |
| `H2_TriMemNorMuon` | `1.16536` | `−0.00223` | `1.000` | `0.90539` | `1.66873` | `0.86567` | **PROMOTE** |
| `G5_Stack` (`G1+G2+G3+G4`) | `1.16579` | `−0.00180` | `1.000` | `0.90165` | `1.67169` | `0.87280` | Driven by `G1+G3` |
| `G1_FineMoE18x384` | `1.16629` | `−0.00130` | `0.999` | `0.90732` | `1.66916` | `0.87159` | Tested at `256 MiB` (later **KILLED**) |
| **`G3_DepthBackout`** *(4 scalars)* | **`1.16664`** | **`−0.00095`** | **`0.987`** | `0.90835` | `1.66897` | `0.86896` | **PROMOTE** |
| `F0r` *(seed `9059`)* / `F0` *(ref)* | `1.16689` / `1.16758` | `−0.00070` / `0` | `0.923` | `0.90777` | `1.67680` | `0.87324` | Seed noise floor |
| `G1_N3` / `N1` / `G2` / `G4` / `N5` / `N3` | `1.16690`–`1.16827` | `−0.00068`..`+0.00069` | `<0.93` | — | — | — | **KILL (neutral/worse)** |
| `H_Stack` (`H1..H5`) / `H1_CleanSinkhorn` | `1.18302` / `1.19573` | `+0.01543` / `+0.02814` | `0.000` | — | — | — | **HARD KILL** (masking starved Engram momentum) |

### Stage 2 (`256 MiB`, `65.83M` Tokens + All 6 Real Downstream Benchmarks)

Raw reports: [`stage2a_256m_summary.json`](../benchmarks/kora_v25_dream/stage2a_256m_summary.json), [`stage2b_256m_champion_summary.json`](../benchmarks/kora_v25_dream/stage2b_256m_champion_summary.json), [`stage2b_256m_champion_bootstrap.json`](../benchmarks/kora_v25_dream/stage2b_256m_champion_bootstrap.json).

| Arm (`256 MiB`, `65.83M` tokens) | Mix BPB ↓ | ΔMix vs `F0` | `p` | en ↓ | cosmo ↓ | Code ↓ | Wiki ↓ | Rare ↓ | ARC | Hella | PIQA | LAMBADA | HE ↓ | MBPP ↓ | tok/s | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Kora v2.5` (`c1+h2+h3+h5+n2+n4+g3`)** | **`0.99129`** | **`−0.00551`** | **`1.000`** | **`1.23192`** | **`0.85110`** | **`0.72639`** | `1.46054` | `0.70370` | `34.81%` | `27.85%` | **`57.29%`** | **`15.60%`** | `0.8489` | `1.2133` | **`168,425`** | **`9.72 G`** |
| `Apex` no-H3 (`c1+h2+h5+n2+n4+g3`) | `0.99459` | `−0.00220` | `1.000` | `1.23536` | `0.85417` | `0.72971` | **`1.45839`** | `0.70480` | `35.19%` | **`28.38%`** | `56.64%` | `14.92%` | **`0.8466`** | **`1.2073`** | `162,005` | `9.71 G` |
| `Apex + H4` (`c1+h2+h3+h4+h5+n2+n4+g3`) | `0.99539` | `−0.00140` | `0.976` | `1.23568` | `0.85651` | `0.72953` | `1.45893` | **`0.69803`** | `34.89%` | `27.82%` | `57.02%` | `15.56%` | `0.8512` | `1.2193` | `152,708` | — |
| `F0` *(Kora v2 Freeze ref)* | `0.99680` | `0.00000` | ref | `1.23697` | `0.85324` | `0.73676` | `1.47744` | `0.71267` | `35.31%` | `28.02%` | `57.13%` | `14.54%` | `0.8503` | `1.2199` | `158,720` | `10.55 G` |
| `Apex-FineMoE + H4` (`+g1`) | `0.99858` | `+0.00179` | `0.005` | `1.23801` | `0.85972` | `0.73426` | `1.46578` | `0.70184` | **`35.69%`** | `27.69%` | `56.42%` | `14.71%` | `0.8531` | `1.2090` | `148,804` | — |
| `ZeroCost + H4` (`c1+h2+h3+h4+h5`) | `0.99995` | `+0.00315` | `0.000` | `1.23897` | `0.85932` | `0.73844` | `1.48027` | `0.70952` | `35.61%` | `28.14%` | `56.09%` | `14.87%` | `0.8596` | `1.2398` | `157,191` | — |

#### Key Wave 9 Mechanistic Findings
1. **Why `256 MiB` Validation Caught a Classic Short-Horizon Trap (`H4_ZeroFloorTailEMA`):** At `64 MiB` (`1,372` steps), `H4` won by `−0.00408 BPB`. At `256 MiB` (`5,368` steps), validation trajectories showed every `H4` arm leading `F0` by `−0.014` to `−0.019 BPB` at step `3,758` (`70%`), then stalling during steps `3,758 → 5,368` as `zero_floor = 0.005` starved late learning while `TailEMA` averaged in stale step-4,562 weights (`+0.00078` to `+0.00088` probe regression on all three `H4` arms). Removing `H4` immediately gained **`−0.00410 Mix BPB`** (`0.99539 → 0.99129`).
2. **`H3_RegAnneal` Shines Once `H4` Is Removed:** Without `H4`'s premature LR freeze, cosine annealing of `Static.dropout` (`0.15 → 0`), `pointer_dropout` (`0.10 → 0`), and `base_anchor` (`0.08 → 0.01`) over the final 20% contributed **`−0.00330 Mix BPB`** (`0.99459 → 0.99129`), accelerating the final 20% probe drop from `−0.0258` to `−0.0280 BPB`.
3. **`G1_FineMoE18x384` Dropped in Favor of Native `12×576 top-2`:** At `256 MiB`, `G1` trailed native `12×576 top-2` by `+0.00319 Mix BPB` (`0.99858` vs `0.99539`).
4. **Confirmed `Kora v2.5` Champion (`c1+h2+h3+h5+n2+n4+g3`):** Swept **5/5 language domains** at `p = 1.000` (`CI95 = [−0.00651, −0.00452]`): `en −0.00506`, `cosmo −0.00214`, `Code −0.01036 (−1.41%)`, `Wiki −0.01690 (−1.14%)`, `Rare −0.00897 (−1.26%)`, plus **`LAMBADA +1.06 pp` (`14.54% → 15.60%`)**, `PIQA +0.16 pp`, and lower HumanEval/MBPP BPB. Against the `256 MiB` Standard Transformer (`1.1066`) and `T0 + D2` (`1.0520`) controls, `Kora v2.5` (`0.99129`) reaches **`−10.42%`** below Standard Transformer and **`−5.77%`** below `T0 + D2`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/kora_v25_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/kora_v25_architecture_light.svg">
  <img alt="Kora v2.5 Champion Architecture" src="diagrams/kora_v25_architecture_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/kora_v25_benchmarks_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/kora_v25_benchmarks_light.svg">
  <img alt="Kora v2.5 Benchmarks vs Kora v2 Freeze and Controls" src="diagrams/kora_v25_benchmarks_light.svg">
</picture>

### Live Blackwell `sm_120` Training Acceleration (Pass 1 + Pass 2)

Deep kernel audits ([`blackwell_sm120_training_audit.md`](blackwell_sm120_training_audit.md), [`blackwell_flash_copydoc_design.md`](blackwell_flash_copydoc_design.md), [`blackwell_510m_compute_multipliers.md`](blackwell_510m_compute_multipliers.md)) diagnosed and fixed two root `PyTorch 2.14.1+cu130` bottlenecks on `RTX PRO 6000 Blackwell` (`sm_120`):
- **Root cause of `sm_120` CUDA Graph failures:** `F.grouped_mm` and `torch._scaled_grouped_mm` only dispatch to the CUDA fast path on compute capabilities `9.x` and `10.x`, falling back on `sm_120` to `_grouped_mm_fallback` which invokes `offs.cpu()` (`48` host syncs/step on `103M`, `144` on `510M`). Replacing the ragged product with zero-host-sync Triton 3.8 grouped GEMM kernels (`blackwell_triton_ops.py`) restored full CUDA Graph capture (`graph_skips = 0`) and enabled live `triton_fp8` MoE + `70`-layer `rowwise` FP8 trunk training.
- **Measured Pass 2 Throughput on Live `RTX PRO 6000 Blackwell` (`sm_120`)** ([`blackwell_pass2_astra.json`](../benchmarks/kora_v25_dream/blackwell_pass2_astra.json), [`blackwell_pass2_neon_4k.json`](../benchmarks/kora_v25_dream/blackwell_pass2_neon_4k.json)):
  - **`103M` Arena (`B12 × 1024`, exact BF16):** `132,887 → 160,377` (Pass 1) → **`185,275 tok/s` (`1.394×`, `66.19 ms/step`, `9.59 GiB`, `skips = 0`)** via 5-bucket Consolidated NorMuon (`28.0 → 12.1 ms`) + Triton grouped GEMM + CUDA Graphs + fused Triton `mHC2`/`CanonConv`. In full end-to-end `256 MiB` training of `Kora v2.5` (including `N4_DualCopyDoc`), `--turbo pass2` sustained `168,425 tok/s` (`~173.7K` steady, `9.72 GiB` VRAM — faster and leaner than `F0` on Pass 1).
  - **Triton 3.8 `FlashCopyDoc / FlashDualCopyDoc` + `FusedLinearCopyCE` (`block_m=32, block_n=32`, `O(B·T)` memory):**
    - `1K` `B12×1024` `CopyDoc`: `18.87 → 6.37 ms` (`2.96×`, `3.11×` less VRAM); `N4_DualCopyDoc`: `24.25 → 6.45 ms` (`3.76×`, `4.56×` less VRAM, CUDA BF16 `loss_diff = 3.81e-6`).
    - **`4K` Production `B16×4096` (`d=768, V=32,768`) `CopyDoc`:** `390.08 → 76.18 ms` (**`5.12×`**), `14.49 → 1.22 GiB` (**`11.84×` less VRAM**).
    - **`4K` Production `B16×4096` `N4_DualCopyDoc`:** `560.66 → 70.73 ms` (**`7.93×`**, saving `490 ms/microbatch`!), `26.30 → 1.26 GiB` (**`20.84×` less VRAM**, saving `25.04 GiB`!), making two-head `N4_DualCopyDoc` faster than single-head `CopyDoc` at `4K`.
  - **`510.4M / A160.1M` `4K` Production (`B16×4096`):** Astra Pass 2 cut optimizer overhead in half (`138.2 → 70.3 ms`) and qualified `70`-layer `rowwise` FP8 + `triton_fp8` MoE (`skips = 0`, `35.15 GiB`, `L8` delta `0.00018`); combining Astra Pass 2 with Neon's `FlashDualCopyDoc + FusedLinearCopyCE` and `50/30/20` (`1K→2K→4K`) context progression scales `1,000 CU` pretraining from `23.5B` to an estimated `45B–47B` tokens.

---

## Local Training Engine — ROCm Pass 3 (`gfx1100`, RX 7900 XTX)

To move fast `64 MiB` and `256 MiB` experimentation onto a single local `AMD Radeon RX 7900 XTX` (`gfx1100`, `24 GB`, `PyTorch 2.9.1+rocm7.2.1`, HIP `7.2.53211-158bd99533`, `0` cloud CU) without WDDM TDR resets, **ROCm Pass 3** ([`../kora_v27/rocm_pass3/README_ROCM_PASS3.md`](../kora_v27/rocm_pass3/README_ROCM_PASS3.md), audit JSON [`../benchmarks/kora_v27_wave10_11/audit_rocm_pass3.json`](../benchmarks/kora_v27_wave10_11/audit_rocm_pass3.json)) adds **25 new compiled HIP kernels** (`6` WMMA + `19` vector/elementwise/dispatch kernels alongside the `70` verified Pass 2 kernels) across `rocm_kernels_pass3.py::ABI`: `copy_{forward,adjoint,combine,ce}`, `engram`, `true_trace`, `balance_{momentum,sweep,columns}`, `gram_poly`, `gqa_{forward,delta,dq,dkv}`, `up_squared`, `down_squared`, `relu_square`, `hc_canon`, `hc_canon_grad`, `semantic_{select,grad}`, `sem_read`, `sem_read_grad`, `bank_adjoint`, and `router_choices`.

| Engine Benchmark (`12,288` tok/step, steps `5–20` median of 3 repeats) | Pass 2 `B6×1024, A2` | Pass 3 `B6×1024, A2` | Speedup | Pass 3 `B12×1024, A1` | VRAM Reserved (`B6×A2`: P2 → P3) |
|---|---:|---:|---:|---:|---:|
| **`F0_KoraV2_Freeze`** | `52,924 tok/s` (`232.18 ms`) | **`68,068 tok/s`** (`180.53 ms`, `opt 27.84 ms`) | **`+28.61%`** | **`68,110 tok/s`** (`180.41 ms`) | `6.12 → 4.87 GiB` (`alloc 5.94 → 4.29 GiB`) |
| **`Kora v2.5 Champion`** | `50,351 tok/s` (`244.05 ms`) | **`67,129 tok/s`** (`183.05 ms`, `opt 28.04 ms`) | **`+33.32%`** | **`66,714 tok/s`** (`184.19 ms`) | **`6.43 → 5.04 GiB`** (`−21.5%` / `−1.38 GiB`) |

**Qualification & Numerical Integrity Audit (`0` Cloud CU):**
1. **`B12 × A1` Equivalence & Strict Bit-Exact `--strict` Mode:** Single-graph `B12 × A1` matches `B6 × A2` bit-exact across gradients, logits, weights, and optimizer state (`b12_full_hashes_step_1_20` exact match after `B6` warmup priming). Enabling `--strict` matches eager BF16 bit-for-bit (`max_diff = 0.0`, `grad_cosine = 1.0`, `loss_abs = 0.0` across `103,823,888` gradient elements, `201,326,592` logit elements, `103,827,152` weights, and optimizer state at steps `1` and `20`, running at `22,167 tok/s` `F0` / `21,610 tok/s` `Champion`).
2. **Fast vs. Eager Parity, Leakage & Kernel Safety:** On `Champion` step `1`, fast Pass 3 vs eager agrees to `loss_abs = 0.00038`, `max Δgrad = 0.00659`, `grad_cos = 0.99561`; from shared step-`19` state, `loss_abs = 0.00021`, `max Δgrad = 0.00110`, `grad_cos = 0.99880` (`reverse` eager check `grad_cos = 0.99888` on `Champion`, `0.99953` on `F0`). Future and cross-BOS leakage are both `0.0`. Maximum single new HIP kernel runtime is `1.405 ms` (`gram_poly`; `1.519 ms` overall for `polar_syrk`), `max_aten_wait_ms = 12.512 ms`, with **`0` WDDM TDR display resets** across all stages.
3. **200-Step Quality & 5-Seed Statistical Equivalence (`seed 4829–4833`):** On `399` held-out validation documents at step `200`, `F0` measures `1.52987 → 1.53070 BPB` (`Δ = +0.00083`, `95% CI [−0.00023, +0.00185]`) and `Champion` measures `1.50278 → 1.50393` (`+0.00115`, `[+0.00027, +0.00202]`) on `seed 4829`. Across `5` seeds (`4829–4833`), `Champion` Pass 3 minus Pass 2 deltas are **`mean +0.000176 BPB, median −0.000029 BPB`**, with Pass 3 lower BPB in `3/5` seeds and Pass 2 lower in `2/5` seeds.

---

## Wave 10 (`Kora v2.6`) — `64 MiB` Screen (20 Arms) & `256 MiB` Scale-Flip Validation (12 Arms)

Raw artifacts: [`wave10_64m_20arms_results.json`](../benchmarks/kora_v27_wave10_11/wave10_64m_20arms_results.json), [`wave10_256m_12arms_results.json`](../benchmarks/kora_v27_wave10_11/wave10_256m_12arms_results.json).
Design specifications: Dynamics [`kora_v26_dynamics_ideas.md`](kora_v26_dynamics_ideas.md) (`J1–J5`), Architecture [`kora_v26_architecture_ideas.md`](kora_v26_architecture_ideas.md) (`P1–P5`), Geometric/Memory [`kora_v26_neon_ideas.md`](kora_v26_neon_ideas.md) (`Q1–Q5`). All experiments ran locally on RX 7900 XTX (`gfx1100`, ROCm Pass 3) using the Kora v2.5 (`V25_Base`) trunk at `seed 4829`.

### 10A. `64 MiB` Screen (`1,372` Steps, `16,576,137` Tokens, `20` Arms)

| Arm (`64 MiB`, `seed 4829`) | Mix BPB ↓ | ΔMix vs `V25_Base` | `p` ↑ | En ↓ | Cosmo ↓ | Code ↓ | Wiki ↓ | Rare ↓ | tok/s | VRAM | Screen Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `V25_Base` *(Pass 3 Kora v2.5)* | `1.15680` | baseline | — | `1.38508` | `1.03385` | `0.89344` | `1.65980` | `0.87240` | `65,825` | `5.02G` | Reference |
| `V26_J1_J2_J3_P1_P2_P4_Q4` | **`1.13907`** | **`−0.01773`** | `1.000` | `1.36588` | `1.01971` | `0.87403` | `1.62558` | **`0.82840`** | `34,166` | `5.74G` | Tested at `256M` *(flipped)* |
| `V26_J1_J2_J3_P1_P2_P4_Q1_Q4` | `1.14126` | `−0.01554` | `1.000` | `1.36880` | `1.02203` | `0.87475` | **`1.62526`** | `0.83100` | `32,031` | `6.15G` | Too slow (`Q1` eager overhead) |
| **`J3_TailPolishGatedSWA`** | **`1.14504`** | **`−0.01176`** | `1.000` | **`1.37136`** | **`1.02383`** | **`0.88312`** | **`1.62946`** | **`0.83454`** | **`65,186`** | `5.04G` | **PROMOTE to `256M`** (`#1` single) |
| `V26_J1_J2_J3` | `1.14576` | `−0.01104` | `1.000` | `1.37155` | `1.02446` | `0.88490` | `1.62867` | `0.82922` | `64,988` | `5.02G` | Tested at `256M` *(flipped)* |
| `V26_P1_P2_P4_Q4` | `1.15256` | `−0.00424` | `1.000` | `1.37997` | `1.03117` | `0.88887` | `1.65100` | `0.87376` | `34,338` | `5.74G` | Tested at `256M` *(flipped)* |
| `J1_WakeTaperPhaseLR` | `1.15279` | `−0.00401` | `1.000` | `1.38022` | `1.03143` | `0.88906` | `1.64784` | `0.85455` | `65,394` | `5.03G` | Stacked into `J1+J2+J3` |
| `J2_FullCooldownAnneal` | `1.15287` | `−0.00393` | `1.000` | `1.38047` | `1.03058` | `0.88993` | `1.64982` | `0.86208` | `64,760` | `5.04G` | Tested at `256M` *(flipped)* |
| `P1_KappaGapEngram` | `1.15526` | `−0.00154` | `1.000` | `1.38263` | `1.03349` | `0.89211` | `1.65977` | `0.86993` | `65,095` | `5.03G` | Tested at `256M` *(later killed)* |
| `Q4_GramSchmidtDepthRoute` | `1.15542` | `−0.00138` | `0.998` | `1.38461` | `1.03340` | `0.88932` | `1.65860` | `0.86854` | `35,577` | `5.40G` | Stacked into `P1+P2+P4+Q4` |
| `P4_CanonMatch` | `1.15565` | `−0.00114` | `0.996` | `1.38379` | `1.03338` | `0.89174` | `1.65289` | `0.86832` | `61,829` | `5.40G` | Tested at `256M` *(reserve)* |
| `P2_CopyBridge` | `1.15612` | `−0.00068` | `0.911` | `1.38438` | `1.03299` | `0.89300` | `1.65557` | `0.87486` | `65,335` | `5.04G` | Tested at `256M` *(later killed)* |
| `Q1_OctaSemTangent` | `1.15643` | `−0.00037` | `0.833` | `1.38476` | `1.03340` | `0.89306` | `1.66641` | `0.86689` | `57,704` | `5.17G` | Marginal, `-12%` tok/s |
| `J5_AntiSpikeCopyAnchor` | `1.15659` | `−0.00021` | `0.676` | `1.38341` | `1.03344` | `0.89609` | `1.65122` | `0.87058` | `54,721` | `5.21G` | `.item()` stall + noise |
| `P3_EngramRelay` | `1.15692` | `+0.00012` | `0.404` | `1.38472` | `1.03346` | `0.89502` | `1.66305` | `0.86905` | `65,511` | `5.04G` | **KILL at `64M`** |
| `P5_PtrBackout` | `1.15699` | `+0.00020` | `0.337` | `1.38475` | `1.03370` | `0.89499` | `1.66088` | `0.87081` | `64,645` | `5.16G` | **KILL at `64M`** |
| `Q2_CopyCtxReadout` | `1.15702` | `+0.00022` | `0.357` | `1.38483` | `1.03421` | `0.89433` | `1.67330` | `0.88777` | `64,591` | `5.12G` | **KILL at `64M`** |
| `Q3_ContextKeyedEngram` | `1.15812` | `+0.00132` | `0.001` | `1.38507` | `1.03552` | `0.89673` | `1.65938` | `0.87148` | `64,312` | `5.05G` | **KILL at `64M`** |
| `J4_SubtableDualPtrOpt` | `1.15893` | `+0.00213` | `0.000` | `1.38608` | `1.03496` | `0.89883` | `1.66651` | `0.87358` | `64,169` | `5.03G` | **KILL at `64M`** |
| `Q5_KroneckerAttnGate` | `1.16015` | `+0.00336` | `0.000` | `1.38759` | `1.03787` | `0.89752` | `1.66364` | `0.86793` | `61,151` | `5.41G` | **KILL at `64M`** |

### 10B. `256 MiB` Scale-Flip Validation (`5,368` Steps, `65,830,590` Tokens, `12` Arms)

| Arm (`256 MiB`, `seed 4829`) | Mix BPB ↓ | ΔMix vs `V25_Base` (95% CI) | `p` ↑ | En ↓ | Cosmo ↓ | Code ↓ | Wiki ↓ | Rare ↓ | HE / MBPP ↓ | PIQA (n) ↑ | LAM ↑ | tok/s | VRAM | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `V25_Base` | `0.99046` | baseline | — | `1.23084` | `0.85107` | `0.72506` | `1.45594` | `0.69742` | `0.8464 / 1.2115` | `56.47 / 55.50` | `15.37` | `66,240` | `5.02G` | Baseline |
| **`V26_J3`** *(`J3` TailPolish + Gated SWA)* | **`0.98640`** | **`−0.00406`** `[−0.00449, −0.00351]` | **`1.000`** | **`1.22638`** | **`0.84710`** | **`0.72160`** | **`1.45028`** | **`0.69522`** | **`0.8450 / 1.2090`** | `56.37 / 55.55` | **`15.43`** | `65,374` | `5.03G` | **CHAMPION (`5/5` doms)** |
| `P4_CanonMatch` *(isolated follow-up)* | `0.98987` | `−0.00060` `[−0.00153, +0.00034]` | `0.898` | `1.22995` | `0.85073` | `0.72470` | **`1.44788`** | `0.69987` | `0.8283 / 1.1987` | **`56.69` / `55.44`** | `15.58` | `62,614` | `5.40G` | Reserve (Wiki/Code gain) |
| `V26_J1_J2_J3_P1_P2_P4_Q4` | `0.99028` | `−0.00018` `[−0.00149, +0.00121]` | `0.600` | `1.23051` | `0.84830` | `0.72826` | `1.45612` | `0.69736` | `0.8662 / 1.1998` | `56.26 / 55.06` | `15.04` | `34,921` | `5.72G` | **KILL** (`P1/P2/J1/J2` canceled `J3`) |
| `V26_J2_J3` | `0.99042` | `−0.00004` `[−0.00123, +0.00124]` | `0.524` | `1.23036` | `0.84879` | `0.72850` | `1.45539` | `0.69990` | `0.8410 / 1.2234` | `56.09 / 55.01` | `15.49` | `64,763` | `5.04G` | **KILL** (`J2` erased `J3`!) |
| `V26_J1_J2_J3` | `0.99126` | `+0.00080` `[−0.00034, +0.00196]` | `0.087` | `1.23150` | `0.85049` | `0.72777` | `1.45822` | `0.70148` | `0.8414 / 1.2228` | `56.04 / 55.11` | `15.10` | `65,788` | `5.03G` | **KILL** (`J1` plateau lag + `J2`) |
| `V26_J2_J3_P1_P2_P4` | `0.99150` | `+0.00103` `[−0.00016, +0.00224]` | `0.046` | `1.23158` | `0.84935` | `0.72993` | `1.46142` | `0.69790` | `0.8325 / 1.2135` | `56.58 / 55.22` | **`16.05`** | `61,503` | `5.43G` | **KILL** |
| `V26_J2` *(`J2` FullCooldownAnneal)* | `0.99268` | `+0.00222` `[+0.00120, +0.00325]` | `0.000` | `1.23317` | `0.85088` | `0.72995` | `1.45709` | `0.70218` | `0.8396 / 1.2243` | `56.37 / 55.11` | `15.49` | `58,636` | `5.03G` | **KILL** |
| `P1_KappaGapEngram` *(isolated follow-up)* | `0.99269` | `+0.00223` `[+0.00136, +0.00309]` | `0.000` | `1.23290` | `0.85108` | `0.73025` | `1.45805` | `0.71059` | `0.8656 / 1.1995` | **`57.24` / `56.04`** | `15.20` | `65,447` | `5.02G` | **KILL** |
| `V26_P1_P2_P4` | `0.99503` | `+0.00457` `[+0.00348, +0.00568]` | `0.000` | `1.23553` | `0.85326` | `0.73226` | `1.46469` | `0.70361` | `0.8522 / 1.2154` | `55.77 / 55.39` | `15.39` | `52,440` | `5.42G` | **KILL** |
| `V26_P1_P2_P4_Q4` | `0.99613` | `+0.00567` `[+0.00457, +0.00673]` | `0.000` | `1.23593` | `0.85436` | `0.73462` | `1.45920` | `0.70728` | `0.8632 / 1.2115` | `57.18 / 55.71` | `14.96` | `35,055` | `5.69G` | **HARD KILL** (`2x` slower, flipped) |
| `P2_CopyBridge` *(isolated follow-up)* | `0.99780` | `+0.00734` `[+0.00639, +0.00834]` | `0.000` | `1.23759` | `0.85597` | `0.73639` | `1.46258` | `0.70802` | `0.8509 / 1.2109` | `56.26 / 55.88` | `15.68` | `56,910` | `5.03G` | **HARD KILL** *(proved main culprit!)* |

**Why `64 MiB` Flipped at `256 MiB` (`4×` Horizon):**
1. **`P1/P2/P4/Q4` Architecture Stack (`−0.00424` @ `64M` → `+0.00567` @ `256M`):** Isolated `256M` follow-ups pinpointed **`P2_CopyBridge` (`+0.00734`, `p=0.000`)** and **`P1_KappaGapEngram` (`+0.00223`, `p=0.000`)** as the culprits (while `Q4` drove `back_lam` to `-0.45` self-subtraction under eager Python at `35.0K tok/s`; only `P4_CanonMatch` stayed non-regressive at `-0.00060`).
2. **`J2_FullCooldownAnneal` (`−0.00393` @ `64M` → `+0.00222` @ `256M`) & `J1` (`+0.00080` stack):** At `5,368` steps, `J2`'s longer warmup/momentum ramp (`mu 0.85`) starved early Router bias balancing (`warmup bias starvation`), increased CWD weight shrinkage on late horizons, removed `z_loss` over the cooldown tail (accelerating `emb.weight` cone growth), and hurt `Code`/`MBPP` (`0.72506 → 0.72995`, `MBPP 1.2115 → 1.2243`) via `dropout=0` late memorization. `J1`'s flat `25%` plateau (`1,342` steps at `256M` vs `343` steps at `64M`) fell behind before `J3`'s `85%` tail polish began.
3. **`V26_J3` Unscathed (`−0.00406` @ `256M`, `p = 1.000`):** Alone among Wave 10 candidates, `J3`'s sharp end-of-training cosine polish held across **all 5 domains** (`En −0.00446`, `Cosmo −0.00397`, `Code −0.00346`, `Wiki −0.00566`, `Rare −0.00220`, `HE/MBPP` lower) at full Pass 3 speed (`65.4K tok/s`), establishing the clean `0.98640` baseline for Wave 11 (though post-run `256M` SWA was rejected: `0.99955 → 0.99972`, flagging `W` / weighting for `D3`).

---

## Wave 11 (`Kora v2.7`) — Live `256 MiB` Checkpoint Forensics & Full 17-Arm Tournament

Following Wave 10's scale-flip, three independent CPU checkpoint autopsies on the saved `256 MiB` `V25_Base.pt` and `V26_J3.pt` checkpoints diagnosed *why* components starved or collided over `5,368` steps and proposed three orthogonal `5`-arm slates inside `kora_v27/`:
- **Track D (Dynamics Autopsy & `D1–D5`, [`kora_v27_wave11_hydrogen_ideas.md`](kora_v27_wave11_hydrogen_ideas.md)):** Diagnosed the `438,000×` rank-1 mean-drift pump on `tied_vocab` Sinkhorn (`||mean(emb[:V])|| = 0.9669`, `top1_energy = 25.9%`, `PR = 14.60`), `H5` `8×` `wd=0` gate saturation (`semantic.*.gate.weight`), `J3`'s `87.5%` upward LR kink, global clip domination by `matrix + control` (`>90%` of `||g||^2`), and `pointer.v` Head-1 collapse.
- **Track Z (`Z1–Z5`, [`kora_v27_wave11_neon_ideas.md`](kora_v27_wave11_neon_ideas.md)):** Measured live `256 MiB` `SharedSemBank` gate death (`L3/L6/L9` `g = 0.00000 / 0.00003`), `Static Engram` `L10` `10×` residual-scale crushing (`550×` residual norm ramp), `GQA` sibling redundancy, and `MoE` shared-MLP signal loss.
- **Track W (`W1–W5`, [`kora_v27_wave11_opus_ideas.md`](kora_v27_wave11_opus_ideas.md)):** Proposed recycling `SharedSemBank` (`1.86M` active) into Engram + late MoE (`W1_SemRecycle`), `Static Engram` write caps (`W2`), `65K` bigram tables (`W3`), MoE depth shifting (`W4`), and FFN dense tilt (`W5`).

### 11A. Stage-0 CPU Verification (`24/24 PASS`) & 25-Step ROCm Pass 3 Smoke (`19` Arms)

Pure-CPU `check_v27_cpu.py` ([`audit_v27_cpu.json`](../benchmarks/kora_v27_wave10_11/audit_v27_cpu.json), `298.67 s`, `0% GPU`) passed **`24/24` arms**: exact `+0` stored (`103,823,888`), `+0` active (`56,637,968`), `<= 0` `T=16` matrix FLOPs (`2,902,951,968`), `+0 B` KV cache, `0.0` future and `0.0` cross-BOS leakage, `24/24` chunked decode parity (`max diff <= 1e-4`), NorMuon `r % 32 == 0` (`87` tensors, `81` on `W1`), zero Wave 11 parameters in `8×` `control` (`W2` cap=`2.0` diff=`0.0`), and live 2-step gradients across all new tensors.

On RX 7900 XTX ROCm Pass 3 (`25` steps, [`wave11_smoke_19arms.json`](../benchmarks/kora_v27_wave10_11/wave11_smoke_19arms.json)), all **`19` smoke arms** completed with zero host syncs or crashes at **`61.4K–71.9K tok/s`** single-arm (`W1_SemRecycle 71,882`, `D3 67,435`, `D1–D5 66.6K–67.3K`, `D_Stack 67,123 tok/s`) and **`52.9K–57.1K tok/s`** for the full `Z+W+D` super-stacks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/kora_v27_wave11_bridge_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/kora_v27_wave11_bridge_light.svg">
  <img alt="Kora v2.7 Wave 11 Optimization Synergy Bridge and Tournament Tornado" src="diagrams/kora_v27_wave11_bridge_light.svg">
</picture>

### 11B. Full 17-Arm `256 MiB` Tournament (`5,368` Steps, `65,830,590` Tokens, `seed 4829`)

Raw results: [`wave11_256m_17arms_results.json`](../benchmarks/kora_v27_wave10_11/wave11_256m_17arms_results.json). Every arm below uses identical Pass 3 hardware (`gfx1100`), cache digest `66b98126...`, schedule SHA `cd745aac...`, and paired `5,000`-draw document bootstrap against `V26_J3`:

| Arm (`256 MiB`, `seed 4829`) | Mix BPB ↓ | Δ vs `V26_J3` | `p` ↑ | En ↓ | Cosmo ↓ | Code ↓ | Wiki ↓ | Rare ↓ | HE / MBPP BPB ↓ | ARC (a/n) ↑ | Hella (a/n) ↑ | PIQA (a/n) ↑ | LAM ↑ | tok/s | VRAM | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`V27_J3_D1_D2_D3_D4` (`Kora v2.7`)** | **`0.97862`** | **`−0.00778`** | **`1.000`** | `1.22025` | `0.83995` | **`0.71010`** | `1.43590` | `0.67779` | **`0.8233 / 1.1592`** | `36.15 / 34.39` | `26.81 / 27.86` | `56.64 / 55.06` | `15.87` | `66,308` | `5.04G` | **PROMOTE (`+0` inf)** |
| `D_Stack` (`J3+D1+D2+D3+D4+D5`) | `0.97863` | `−0.00777` | `1.000` | **`1.22018`** | **`0.83899`** | `0.71140` | `1.43881` | **`0.67764`** | `0.8369 / 1.1849` | `35.86 / 34.43` | `26.81 / 27.96` | `56.64 / 55.60` | **`16.50`** | `66,337` | `5.04G` | Superseded (`D5` drops HE/MBPP) |
| `V27_J3_D1_D2_D3` | `0.97928` | `−0.00713` | `1.000` | `1.22106` | `0.84014` | `0.71102` | `1.43751` | `0.67952` | `0.8417 / 1.1883` | `35.73 / 34.72` | **`26.98 / 28.11`** | **`57.34 / 56.09`** | `15.70` | `63,505` | `5.03G` | Synergy rung #2 (`+0.00815` er) |
| `V27_J3_D1_D2_D3_D5` | `0.98039` | `−0.00602` | `1.000` | `1.22203` | `0.84100` | `0.71269` | `1.43745` | `0.68263` | `0.8208 / 1.1807` | `35.27 / 34.55` | `26.80 / 27.87` | `55.44 / 55.01` | `15.54` | `66,325` | `5.04G` | **KILL `D5`** (`+0.00111` vs `D123`) |
| `D1_SoftCenterSinkhorn` *(solo)* | `0.98143` | `−0.00498` | `1.000` | `1.22337` | `0.84179` | `0.71349` | `1.44519` | `0.68235` | `0.8268 / 1.1768` | `35.86 / 34.64` | `26.41 / 28.31` | `56.91 / 55.82` | `14.94` | `66,488` | `5.04G` | **PROMOTE** (`#1` solo) |
| `V27_J3_D1_D3` | `0.98159` | `−0.00481` | `1.000` | `1.22375` | `0.84199` | `0.71322` | `1.44576` | `0.68237` | `0.8266 / 1.1786` | `36.20 / 34.34` | `26.39` / **`28.33`** | `56.64 / 55.71` | `14.88` | `60,962` | `5.04G` | Synergy rung #1 (`D1+D3`) |
| `V27_J3_W1_D1_D2_D3_D4_D5` *(`D_Stack + W1`)* | `0.98219` | `−0.00421` | `1.000` | `1.22456` | `0.84229` | `0.71382` | **`1.43217`** | `0.68402` | **`0.8206` / 1.1772** | **`36.95` / 34.13** | `26.83 / 27.81` | `56.69 / 55.71` | `16.13` | `67,988` | `4.81G` | **Causal proof: `−SemBank` = `+0.00357`** |
| `D3_MonotonicPolishSWA` *(solo)* | `0.98629` | `−0.00012` | `0.775` | `1.22624` | `0.84685` | `0.72170` | `1.44865` | `0.69194` | `0.8454 / 1.2119` | `33.67 / 34.55` | `26.93 / 27.78` | `56.42 / 55.39` | `15.27` | `66,437` | `5.04G` | **PROMOTE** (`C¹` + `Tri-SWA`) |
| **`V26_J3`** *(Wave 10 Baseline)* | **`0.98640`** | `baseline` | — | `1.22638` | `0.84710` | `0.72160` | `1.45028` | `0.69522` | `0.8450 / 1.2090` | `33.84 / 34.55` | `26.81 / 27.75` | `56.37 / 55.55` | `15.43` | `65,374` | `5.03G` | Wave 10 Reference |
| `D2_BoundedControlTaper` *(solo)* | `0.98674` | `+0.00034` | `0.247` | `1.22698` | `0.84695` | `0.72205` | `1.45023` | `0.69767` | `0.8486 / 1.2011` | `35.56 / 33.80` | `26.74 / 27.95` | `56.69 / 55.33` | `15.10` | `66,388` | `5.03G` | **PROMOTE (synergy catalyst)** |
| `W3_BigramDensity` *(65K bigram)* | `0.98734` | `+0.00094` | `0.021` | `1.22709` | `0.84710` | `0.72407` | `1.44550` | `0.69406` | `0.8410 / 1.1794` | `35.35 / 33.42` | `26.96 / 28.18` | `56.47 / 55.88` | `16.03` | `66,114` | `5.03G` | Reject solo (`Wiki/MBPP` helper) |
| `W1_SemRecycle` *(solo)* | `0.98736` | `+0.00096` | `0.016` | `1.22671` | `0.84690` | `0.72508` | `1.44933` | `0.69549` | `0.8294 / 1.1989` | `34.34 / 33.92` | `27.05 / 27.97` | `56.09 / 56.31` | `15.60` | **`70,974`** | **`4.81G`** | **KILL** |
| `Z1_SemResurrect` *(solo)* | `0.99046` | `+0.00406` | `0.000` | `1.23056` | `0.84943` | `0.72754` | `1.45498` | `0.69790` | `0.8463 / 1.2092` | `35.90 / 34.22` | `26.92 / 28.00` | `56.20 / 55.93` | `15.91` | `64,885` | `5.13G` | **KILL** |
| `D4_ZeroSyncZClip` *(solo)* | `0.99073` | `+0.00433` | `0.000` | `1.23105` | `0.85035` | `0.72663` | `1.45175` | `0.70064` | `0.8557 / 1.2139` | `33.80 / 32.32` | `26.85 / 27.98` | `55.71 / 55.66` | `15.23` | `65,249` | `5.04G` | **PROMOTE (with `D2`, hurts at `8×`)** |
| `W4_MoEDepthShift` *(solo)* | `0.99090` | `+0.00449` | `0.000` | `1.23183` | `0.84952` | `0.72688` | `1.45342` | `0.70259` | `0.8429 / 1.2037` | `34.72 / 33.46` | `26.61 / 28.06` | `55.60 / 56.64` | `15.60` | `66,496` | `5.00G` | **KILL** |
| `D5_SubspaceBalance` *(solo)* | `0.99113` | `+0.00473` | `0.000` | `1.23132` | `0.85059` | `0.72745` | `1.45522` | `0.70257` | `0.8509 / 1.1983` | `35.73 / 33.71` | `27.02 / 27.78` | `56.53 / 55.71` | `15.10` | `61,773` | `5.04G` | **HARD KILL** |
| `Z3_IsoTiedEmb` *(solo)* | `0.99494` | `+0.00854` | `0.000` | `1.23417` | `0.85218` | `0.73563` | `1.45912` | `0.70197` | `0.8555 / 1.2315` | `34.68 / 33.00` | `26.89 / 28.01` | `56.58 / 55.93` | `16.01` | `65,612` | `5.07G` | **HARD KILL** |

### 11C. Mechanistic Synergy Waterfall (`D1 × D2 × D4`, Strictly `+0` Inference Cost)

Wave 11's **`−0.00778 Mix BPB`** leap over `V26_J3` (`−0.01184` over `V25_Base`) did not come from summing five independent wins — `D2` (`+0.00034`) and `D4` (`+0.00433`) were neutral or negative alone, yet unlocked **`−0.00297 Mix BPB`** beyond `D1+D3`:

1. **`D1` (`SoftCenterVocabSinkhorn` on `tied_vocab` `E[:V]` only):**
   - **Mechanism:** Applies Soft-SNR row gradient shrinkage (`tau = 0.25 * mean_row_norm`) before `BalancedNesterov`, cancels exact vocabulary mean-drift (`Δμ = μ_post − μ_pre`), and relaxes residual mean (`mean_relax = 0.10`), stopping the `438,000×` rank-1 cone pump while keeping `static_engram` untouched.
   - **Measured Checkpoint Autopsy (`V26_J3.pt` → `D1` / `Kora v2.7` / `D_Stack`):** `||mean(emb[:V])||` dropped **`307×` (`0.9669 → 0.00315`)**, `top1_energy` fell **`25.9% → 6.76%` (`6.85%` in `Kora v2.7`, `6.97%` in `D_Stack`)**, and participation ratio (`PR / 512`) expanded **`6.34×–6.57×` (`14.60 → 95.93` solo, `93.91` in `Kora v2.7`, `92.53` in `D_Stack`)** — delivering **`−0.00498 Mix BPB`** (`0.98640 → 0.98143`, `p = 1.000`).
2. **`D2` (`BoundedControlTaper`: `control_vec wd = 0.015`, `mult 4× → 1.5×`, token taper, logit priors):**
   - **Mechanism:** Moves `.gate.weight`, `.gate_ctx.weight`, `.query` (`numel >= 64`) out of `H5`'s `8×` `wd=0` bucket into `4×` `wd=0.015` cosine-tapered down to `1.5×` over `min(4B tokens, 0.70 * D)`, paired with soft logit priors above `2.5` on `*.identity_logit` (`0.004 * ctrl_lr`) and gentle decay on `semantic.*.gate.bias` (`0.01 * ctrl_lr`).
   - **Synergy Jump (`−0.00231 Mix BPB` onto `D1+D3`: `0.98159 → 0.97928`):** Neutral (`+0.00034`) while `emb[:V]` was locked in a `25.9%` rank-1 cone (`V26_J3`), `D2` cut `semantic.{3,6,9}.gate.weight` L2 norms in half (`2.53 / 2.34 / 3.59` in `V26_J3` → `1.49 / 1.14 / 1.50` in `Kora v2.7`), lowered saturated `depth_id_logits` (`L11: 5.342 → 4.767`), and revived `SharedSemBank` across real validation tokens (`L6` mean gate `0.00003 → 0.0074–0.0152` [`max 0.30–0.46`]; `L9` gate `0.00000` on `val_en` → mean `0.0158–0.0286` [`max 0.798` in `D1+D2+D3`, `0.980` in `Kora v2.7`] across the 4-domain probe).
3. **`D3` (`Monotonic C¹ Tail Polish` to `0.020, p = 1.8` + `HorizonCappedTriangularCPUSWA W ≤ 128`):**
   - Eliminated `J3`'s `87.5%` upward LR kink (`0.98640 → 0.98629`) and converted SWA from rejected (`V26_J3`: `0.99955 → 0.99972`) to accepted on every stacked `D3` arm (`Kora v2.7` `tri_linear`: `0.99027 → 0.99007`, `D3` `tri_quad`: `0.99959 → 0.99929`).
4. **`D4` (`DisjointDeviceZClip`: zero `.item()` syncs, `route 0.55` vs. `trunk 0.85`):**
   - Clipping routing parameters to `0.55` alone (`+0.00433`) conflicted with unregularized `8×` `H5` gates, stalling wakeup. **Once `D2` bounded `control_vec` (`4× → 1.5×`, `wd = 0.015`), adding `D4` delivered another `−0.00066 Mix BPB` (`0.97928 → 0.97862`), cut `40→70%` vs `70→100%` erosion by `−46%` (`+0.00815 → +0.00438`), restored `66,308 tok/s` throughput, and drove `MBPP` to `1.1592` (`−0.0523` vs `V25_Base`; `−0.0498` vs `V26_J3`) and `HumanEval` to `0.8233` (`−0.0231` vs `V25_Base`; `−0.0217` vs `V26_J3`).**
5. **`D5` (`pointer.{q,k,v} (2,32,d)` split + `v wd=0.01` + `beta2=0.99`) — KILLED:** Hurt solo (`+0.00473`), regressed `-0.00111` against `D1+D2+D3` when added (`0.98039` vs `0.97928`), and offered no Mix gain atop `Kora v2.7` (`D_Stack = 0.97863` vs `0.97862`) while hurting `HE`/`MBPP`.

### 11D. Direct Causal Proof of Tri-Memory `SharedSemBank` (`W1_SemRecycle` Counterfactual)

Because `SharedSemBank` gates were nearly dead in `V25_Base` and `V26_J3`, a parameter-matched swap (`W1_SemRecycle`, moving its `1.86M` active parameters into a `512d` bigram `65K` Engram table and wider late MoE at `L9–L11`) cost only `+0.00096 Mix BPB` solo (`0.98736` vs `0.98640`) while boosting speed to `70,974 tok/s`. Repeating the **exact same `W1_SemRecycle` swap** inside the healthy `D1–D5` optimization regime (`V27_J3_W1_D1_D2_D3_D4_D5`) against the matched 5-upgrade control (`D_Stack`) provides a clean causal test:
- **`D_Stack` (`D1–D5`, `SharedSemBank` alive):** **`0.97863 Mix BPB`** (`Kora v2.7 = 0.97862`)
- **`D_Stack + W1_SemRecycle` (`SharedSemBank` swapped out):** **`0.98219 Mix BPB`** (**`+0.00356` vs `D_Stack`**, paired 5,000-draw document bootstrap `95% CI [+0.0027, +0.0045]`, worse in `5,000/5,000` draws; `+0.00357` vs `Kora v2.7`, regressing `En +0.00438`, `Cosmo +0.00330`, `Code +0.00242`, `Rare +0.00638` vs `D_Stack`). Note the honest trade-off: held-out `Wiki` moved the other way (`1.43881 → 1.43217`, `−0.00664`), while all in-distribution Mix domains and repeat-rare tokens degraded sharply.
This directly confirms **`SharedSemBank` is genuinely load-bearing (`−0.0036 Mix BPB`)** in Tri-Memory; it was merely starved by optimizer overshoot in v2.5/v2.6 before `D1 + D2` revived its gates.

### 11E. Caveats & Next Verification

- **Single-seed Wave 11 `256 MiB` horizon:** All 17 Wave 11 `256 MiB` arms so far ran on `seed 4829` (`65.83M` tokens). Confidence intervals resample held-out documents, not random seeds or hardware.
- **Late-training erosion gate (`er = +0.00438 > 0.0005`):** Every Wave 11 arm containing `D1` fails the strict `0.0005` no-erosion gate: `Kora v2.7`'s validation-probe advantage over `V26_J3` narrows from `−0.0185 BPB` over `40–70%` of training to `−0.0141 BPB` over `70–100%` (`er = +0.00438`, even after `D4` cuts erosion by `−46%` from `D1+D2+D3`'s `+0.00815`). While the final held-out advantage remains large (`−0.00778 Mix BPB`, `p = 1.000`), longer-horizon validation is needed to confirm how much of the gain persists across `45B`-token WSD training.
- **Downstream multiple-choice noise:** On paired McNemar checks against `V26_J3`, raw `ARC-Easy` (`+2.3 pp`, `p ≈ 0.005`) is significant while normalized `ARC-Easy`, `HellaSwag`, `PIQA`, and `LAMBADA` are within noise (`p ≥ 0.23`); the clearest downstream improvements are code BPB (`HumanEval −0.0217`, `MBPP −0.0498`).
- **Next gates:** Multi-seed replication (`seed 9059`, `V26_J3` vs `Kora v2.7`) and transfer validation at `510M-A160M` (`45B`-token WSD, using `D1` `V=32,768`, `D2` `4.0B`-token capped taper, `D3` `0.020` `C¹` decay tail + `W ≤ 128` CPU SWA, and `D4` zero-sync `0.55/0.85` ZClip). All artifacts and reproduction instructions live in [`../kora_v27/README.md`](../kora_v27/README.md).
