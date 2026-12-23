# Kora Architecture Research Log (v2 → v2.3)

This document preserves the complete controlled ablation tables, internal experiment IDs, 5,000-draw paired document bootstrap 95% confidence intervals, multi-seed replications, payload digests (`source_sha`), and honest negative results behind the architecture evolution summarized in [`../README.md`](../README.md).

All experiments below use identical `60,310,672` trainable parameters (`12L × d=512`, `GQA 8/4`, `head=64`, `C=1024`, `V=16384`, tied head + 1-step `MTP` draft block, `bytejepa-frontier-1` immutable data caches). Lower **BPB** (bits per byte) is better. **Mix** weights are `45%` English + `30%` Cosmopedia + `25%` Code; **Wiki** is held out separately.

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
