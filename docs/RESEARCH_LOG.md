# Kora Architecture Research Log (Waves 1–14: v2 → v3.0)

This log summarizes small-arena experiments across Waves 1–12 and Wave 14 (Wave 13 Looped Kora experiments are currently in progress and excluded from verified totals). [Benchmark inventory and CPU replay](../benchmarks/README.md) lists the available evidence. The [legacy CPU check records](../benchmarks/legacy_cpu_checks.json) preserve historical test names and status. Original complete build logs, checkpoints and some wall-clock traces remain unavailable. Distinguish reported checkpoint observations from metrics derived from per-document arrays. Session durations below use the archived job-state timers when available.

**Reading the tables.** Lower validation bits per byte (BPB) is better. Δ is candidate minus reference, computed at full precision before rounding to the nearest displayed unit (ties to even). Tables preserve the original three decimals for RX reserved GiB. Mix weights English 45%, Cosmopedia 30% and Code 25%. Wiki is a separate validation source. Repeat-Rare is an overlapping subset of the same documents. HE and MBPP BPB score reference solutions. They measure a different quantity from pass@1.

Intervals use 5,000 paired document resamples with replacement within each domain. `p_better` in the raw files means bootstrap win fraction `Pr*(ΔMix < 0)`. Tables show the corresponding count out of 5,000. Only the exact two-sided McNemar tests on discordant item pairs below report p-values. Document intervals condition on the trained weights and omit uncertainty from seed, hardware, scheduling and candidate selection.

The 12-layer, width-512 arena uses a 16,384-token vocabulary and 1,024 positions. Budgets differ by pair. V0 stores 60,306,576 parameters, V5 stores 43,383,544. M1 stores 107,496,592 with 60,310,672 active including its draft, M2 activates 48,514,192 and M3 activates all 107,496,592. E3 and E4 have 6.50 and 12.25 MiB full BF16 KV respectively. Waves 8–11 use 103,823,888 stored / 56,637,968 active no-draft F0 as a reference. Active counts subtract unselected experts while retaining sparse tables. Main arithmetic counts matrix and CanonConv work, excluding training overhead, dispatch and memory traffic.

---

## Wave 1: `Kora v2` — Memory Addressing & Möbius Topology (`kora_v2/`, `256 MiB`, A100-80GB)

[Wave 1 evidence](../benchmarks/kora_v2/) records 65,830,590 targets per model, seed 4829 and 4,857.605 s total.

| Internal ID | Description | Params | Weights / Main KV | Mix BPB ↓ | Δ Mix vs `V0` (95% CI) | Wiki BPB ↓ | Repeat-Rare ↓ | Train tok/s |
|---|---|---:|---|---:|---|---:|---:|---:|
| `V0_KoraBase` | Original `Kora-150M` v1 trunk | 60.31M | 115.0 / 12.0 MiB | 1.07588 | baseline | 1.54234 | 0.77028 | 161.3K |
| **`V1_LatinXOR`** | **+ Latin-Square XOR (`i XOR j`) SemBank** | **60.31M** (+4K) | **115.0 / 12.0 MiB** | **1.07329** | **−0.00259** `[−0.00327, −0.00193]` | **1.53656** | 0.76667 | 157.3K |
| `V2_PosDelta` | + Positive delta memory | 60.31M | 115.0 / 12.0 MiB | 1.07454 | −0.00133 `[−0.00214, −0.00054]` | 1.53811 | **0.76427** | 151.4K |
| `V3_MobiusDelta` | + Signed Möbius delta memory (`z ∈ [−1, 1]`) | 60.31M | 115.0 / 12.0 MiB | 1.07460 | −0.00127 `[−0.00200, −0.00057]` | 1.53672 | 0.76503 | 150.8K |
| `V4_KoraV2` | `LatinXOR` + `MobiusDelta` combined | 60.31M (+4K) | 115.0 / 12.0 MiB | 1.07660 | +0.00073 `[−0.00005, +0.00150]` | 1.54505 | 0.76716 | 146.5K |
| `V5_KoraV2_FoldedMobius` | Folded layers (`0..5 \| twist \| 5..0`) | **43.38M** (−28%) | **82.7 / 6.0 MiB** (−50% KV) | 1.08925 | +0.01338 `[+0.01234, +0.01445]` | 1.54661 | 0.78150 | 156.8K |

**Decision.** Promote V1 LatinXOR. It adds 4,096 parameters and 24,576 FLOPs/token. The observed training rates were 161.3K → 157.3K tok/s. No isolated latency result was established. Drop V2/V3/V4 and retain the folded V5 only as a KV-halving option.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../benchmarks/kora_v2/v6_bpb_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../benchmarks/kora_v2/v6_bpb.png">
  <img alt="Kora v2 Arena BPB" src="../benchmarks/kora_v2/v6_bpb.png">
</picture>

---

## Wave 2: `Kora v2.1` — Hyper-Connections, CanonConv & MTP2 (`kora_v21/`, G4 Blackwell)

The A models match 60,310,672 parameters, 119.92M main matrix + CanonConv FLOPs/token and 12 MiB main KV. Full BF16 KV including the draft and pointer is 13.25 MiB except A4 with MTP2 at 14.25 MiB.

### 2A. 256 MiB screen (65.83M targets per model, seed 4829, [2,701.775 s](../benchmarks/kora_v21/by_document.json))

| Internal ID | Description | Mix BPB ↓ | Δ Mix vs `A0` (95% CI) | Wiki BPB ↓ | Repeat-Rare ↓ | Code BPB ↓ | MBPP BPB ↓ | G4 tok/s |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `A0_LatinXOR` | `V1_LatinXOR` reference | 1.07377 | baseline | 1.53599 | 0.76945 | 0.79642 | 1.3052 | 242.5K |
| `A1_CanonConv` | + BOS-aware `k=4` causal depthwise conv | 1.07332 | −0.00046 `[−0.00128, +0.00047]` | 1.53711 | 0.76676 | 0.79684 | 1.3154 | 215.0K |
| `A2_GatedAttn_QKNorm` | + Headwise attention output gate | 1.07681 | +0.00303 `[+0.00209, +0.00398]` | 1.54995 | 0.77198 | 0.80430 | 1.3202 | 236.3K |
| **`A3_mHC`** | + Exact 2-stream doubly-stochastic `mHC` | **1.06245** | **−0.01132** `[−0.01241, −0.01031]` | **1.52205** | **0.76262** | **0.78872** | 1.3041 | 206.1K |
| `A4_MTP2` | + Tied 2-step draft (`2.16` vs `1.68` tok/step) | 1.07447 | +0.00070 `[−0.00005, +0.00151]` | 1.53631 | 0.76841 | 0.79918 | 1.3019 | 217.3K |
| **`A5_KoraV21_Combo`** | `LatinXOR + mHC2 + CanonConv + GatedAttn` | **1.05939** | **−0.01438** `[−0.01539, −0.01340]` | **1.51807** | **0.75889** | **0.78646** | **1.2938** | 186.9K |

### 2B. `512 MiB` Scaling Confirmation (`131.76M` tok/model, seed `4829`, 37m 34s, [`../benchmarks/kora_v21_512/`](../benchmarks/kora_v21_512/))

| Internal ID | Mix BPB ↓ | Δ Mix vs `A0` (95% CI) | Wiki OOD ↓ | Code BPB ↓ | Repeat-Rare ↓ | PIQA norm / LAMBADA ↑ | G4 tok/s |
|---|---:|---|---:|---:|---:|---:|---:|
| `A0_LatinXOR` | 1.00568 | baseline | 1.45857 | 0.73956 | 0.71234 | 55.11% / 17.56% | 243.2K |
| `A3_mHC` | 1.00105 | −0.00462 `[−0.00551, −0.00369]` | 1.46454 *(+0.0060)* | 0.73482 | 0.70631 | 55.44% / 17.47% | 206.8K |
| **`A5_KoraV21_Combo`** | **0.99806** | **−0.00762** `[−0.00849, −0.00677]` | **1.45530** *(−0.0033)* | **0.72822** *(−0.0113)* | **0.70450** | **55.55% / 17.89%** | 187.8K |

**Decision:** Promote `A5_KoraV21_Combo` (`A5 − A3 = −0.00300 Mix`, `−0.00924 Wiki OOD`, `−0.00659 Code`). Standalone `A3_mHC` regressed OOD Wiki at `512 MiB`, while adding `CanonConv + GatedAttn` reversed the OOD regression completely.

---

## Wave 3: `Kora v2.2` — `ReLU²`, 4-Stream `mHC`, U-Net Skips & Multi-Seed (`kora_v22/`, G4 Blackwell)

Exact `source_sha = 9094f9bc0304e34e...` across all three runs (`130/130` CPU checks PASS). Exact `60,310,672` params / `119.92M` FLOPs / `13.25 MiB` KV.

### 3A. 256 MiB screen (seed 4829, [3,461.774 s](../benchmarks/kora_v22/by_document.json))

| Internal ID | Description | Mix BPB ↓ | Δ Mix vs `B0` (95% CI) | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | HE / MBPP BPB ↓ | ARC norm / LAM ↑ | G4 tok/s |
|---|---|---:|---|---:|---:|---:|---|---|---:|
| `B0_KoraV21` | `A5_KoraV21_Combo` reference | 1.06218 | baseline | 0.78984 | 1.53012 | 1.27824 | 0.9104 / 1.3097 | 32.79% / 13.60% | 187.4K |
| `B1_mHC2_CanonNoGate` | Remove headwise attention gate | 1.06149 | −0.00069 `[−0.00151, +0.00015]` | 0.78724 | 1.52160 | 1.27781 | 0.9123 / 1.2916 | 32.62% / 14.17% | **190.6K** |
| `B2_mHC4_Sinkhorn` | 4-stream Sinkhorn `mHC` | 1.05929 | **−0.00289** `[−0.00368, −0.00209]` | 0.78844 | 1.52833 | 1.28055 | 0.9162 / 1.2957 | 32.95% / 14.50% | 145.3K |
| **`B3_ReLU2_FFN`** | **1.5× wider `ReLU²` FFN** | **1.05783** | **−0.00435** `[−0.00521, −0.00348]` | **0.78456** | 1.52671 | 1.27632 | 0.8925 / **1.2877** | **34.13% / 14.71%** | **190.1K** |
| `B4_UNet_ValRes` | Mirrored U-Net skips + token `V0` residual | 1.05898 | **−0.00320** `[−0.00409, −0.00233]` | 0.78702 | 1.52153 | 1.27405 | 0.8962 / 1.3079 | 32.41% / 13.91% | 184.2K |
| **`B5_KoraV22_Ultra`** | `mHC4 + ReLU² + U-Net + ValRes` | **1.05618** | **−0.00600** `[−0.00680, −0.00519]` | **0.78394** | **1.51138** | **1.26619** | **0.8889** / 1.2969 | 31.57% / 14.19% | 141.3K |

### 3B. 512 MiB confirmation (seed 4829, [3,431.294 s](../benchmarks/kora_v22_512/by_document.json))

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
| `B5_KoraV22_Ultra − B3_ReLU2_FFN` | `−0.00165` `[−0.00238, −0.00091]` | `−0.00384` `[−0.00464, −0.00305]` | **`−0.00274`** |

Both seeds replicated every primary direction with all 95% intervals strictly below zero. At `512 MiB`, standalone `B4_UNet_ValRes` lost its Mix advantage (`+0.00032`), while `B3_ReLU2_FFN` remained faster than SwiGLU (`190.8K tok/s`) and `B5_KoraV22_Ultra` widened its lead over `B3` (`−0.00165 → −0.00225`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../benchmarks/kora_v22_512/v8_bpb_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../benchmarks/kora_v22_512/v8_bpb.png">
  <img alt="At 512 MiB B5 scored 0.99334 Mix BPB vs B0 at 0.99842. The smaller two-seed study used 256 MiB." src="../benchmarks/kora_v22_512/v8_bpb.png">
</picture>

---

## Wave 4: `Kora v2.3` — Standard Transformer Control & Orthogonal Frontier (`kora_v23/`, G4 Blackwell)

Matches `T0_VanillaTransformer` (Llama/Qwen-style dense pre-norm SwiGLU, `138.41M` main FLOPs/tok = `+15.42%` more main arithmetic than Kora; equivalently Kora uses `13.36%` fewer main FLOPs/tok, `13.00 MiB` KV) against Kora arms (`119.92M` main FLOPs/tok, `13.25 MiB` KV), all at exact `60,310,672` trainable parameters.

### 4A. 256 MiB seven-model screen (seed 4829, [3,312.762 s](../benchmarks/kora_v23/by_document.json))

*Payload provenance note:* This `256 MiB` run executed on payload digest `fea2573e125ea82f` immediately prior to the final CPU full-window routing patch (`be153540b21b7d75`) published in `kora_v23/`. Section 4B below executed directly on exact Git digest `be153540b21b7d75`.

| Internal ID | Description | Mix BPB ↓ | Δ vs `T0` / Δ vs `C0` | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | HE / MBPP BPB ↓ | ARC norm / LAM ↑ | G4 tok/s |
|---|---|---:|---|---:|---:|---:|---|---|---:|
| `T0_VanillaTransformer` | Standard Llama/Qwen Transformer | 1.10678 | baseline / +0.04385 | 0.84266 | 1.61363 | 1.46653 | 0.9570 / 1.3690 | 31.69% / 14.57% | 278.7K |
| `C0_FastUltra` | 2-stream, no-Gate, `ReLU²`, U-Net+ValRes | 1.06293 | −0.04385 / ref | 0.78635 | 1.52905 | 1.28286 | 0.9248 / 1.3047 | 32.91% / 14.28% | 189.2K |
| `C1_SinkAttn` | + Learned attention sinks (`+96` scalars) | 1.06276 | −0.04403 / −0.00018 | 0.78740 | 1.52604 | 1.28153 | 0.9002 / 1.2926 | 32.74% / 14.98% | 187.9K |
| **`C2_pRoPE`** | **+ 50% Partial RoPE (0 cost)** | **1.06193** | −0.04486 / **−0.00101** | 0.78564 | **1.51747** | 1.27394 | 0.8930 / 1.2850 | 32.37% / **15.35%** | 188.6K |
| `C3_ContextEngram` | + Tied-key cosine Engram gate | 1.06553 | −0.04125 / +0.00260 | 0.78959 | 1.53315 | 1.27723 | 0.9018 / 1.2932 | 32.41% / 14.88% | 189.0K |
| **`C4_NorMuon`** | **+ Row-normalized Muon (`0` inf cost)** | **1.05270** | **−0.05408** / **−0.01023** | 0.78160 | **1.51251** | **1.26770** | 0.8955 / 1.2833 | **33.04%** / 14.69% | 188.0K |
| **`C5_NorMuon_CWD`** | **+ `NorMuon` + Cautious Weight Decay** | **1.05000** | **−0.05678** / **−0.01294** | **0.77856** | 1.51878 | 1.27586 | **0.8814 / 1.2790** | 31.86% / 14.90% | 186.8K |

### 4B. 512 MiB confirmation (seed 4829, payload `be153540b21b7d75…`, [2,884.301 s](../benchmarks/kora_v23_512/by_document.json))

| Internal ID | Mix BPB ↓ | Δ vs `T0` / Δ vs `C0` | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | HE / MBPP BPB ↓ | Val Probe @ `477.6 s` ↓ | G4 tok/s |
|---|---:|---|---:|---:|---:|---|---:|---:|
| `T0_VanillaTransformer` | 1.03772 | baseline / +0.03890 | 0.77776 | 1.53309 | 1.38034 | 0.9132 / 1.2606 | 1.05660 *(131.8M tok)* | 279.5K |
| `C0_FastUltra` | 0.99882 | −0.03890 / ref | 0.72954 | 1.45908 | 1.22738 | 0.8317 / 1.2103 | 1.07837 *(89.3M tok)* | 189.7K |
| `C4_NorMuon` | 0.98988 | −0.04784 / **−0.00894** | 0.72195 | 1.45167 | 1.21411 | 0.8350 / 1.1877 | 1.07035 *(88.7M tok)* | 188.5K |
| **`C5_NorMuon_CWD`** | **0.97997** | **−0.05775** / **−0.01885** | **0.71362** | **1.43988** | **1.20535** | **0.8147 / 1.1756** | **1.05005** *(88.0M tok!)* | 187.1K |

At 256 MiB, C5−C4 was −0.00271 Mix BPB. At 512 MiB it reached −0.00991 [−0.01070, −0.00913], and C5−C0 was −0.01885 [−0.01984, −0.01788]. C5 improved Wiki by 0.01920, Wiki Rare by 0.02203, Mix Rare by 0.01535 and Code by 0.01592 vs C0. ARC norm was 33.84% and MTP acceptance was 70.08%. At 477.6 s, interpolated C5 probe BPB was 1.05005 vs T0 at 1.05660.

**Decisions:** Promote **`NorMuon + CWD`** and **`Partial RoPE`**. Drop `C3_ContextEngram` (`+0.00260` regression) and defer `C1_SinkAttn` (`−0.00018`, neutral on Mix). Note also that `C0_FastUltra` (`1.06293`, without `GatedAttn` + with `U-Net`) trailed `B3_ReLU2_FFN` (`1.05783`, with `GatedAttn` and without `U-Net`), confirming `B3_ReLU2_FFN` as the stronger fast 2-stream trunk.

---

## Wave 5: Track B `Kora-MoE` — Sparse `ReLU²` Mixture-of-Experts (`kora_moe/`, G4 Blackwell)

Exact `source_sha = c1b25f7c3b953304...` (`121/121` CPU checks PASS). Native Blackwell `F.grouped_mm` dispatch across routed layers `L2..L9` (`1` shared expert + `top-2 of 12` routed `ReLU²` experts, loss-free EMA bias load balancing, `0/96` dead experts, `12.000/12` effective experts, `0` dropped assignments, plain Muon + full RoPE).

### 5A. `256 MiB` Screen (Seed `4829`, [`../benchmarks/kora_moe/`](../benchmarks/kora_moe/))

| Internal ID | Total / Active Params | Main FLOPs/t | Mix BPB ↓ | Δ Mix vs `M0` (95% CI) | Code ↓ | Wiki OOD ↓ | Repeat-Rare ↓ | MBPP BPB ↓ | G4 tok/s | Peak VRAM |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `M0_Dense_60M` | 60.31M / 60.31M | 119.92M | 1.05841 | baseline | 0.78669 | 1.52329 | 0.76127 | 1.2944 | 188.8K | 9.52 GiB |
| **`M1_MoE_107M_A60M`** | **107.50M / 60.31M** | **119.92M** | **1.03428** | **−0.02413** `[−0.02519, −0.02319]` | **0.76606** | **1.50070** | 0.75184 | **1.2593** | 130.3K | 10.50 GiB |
| `M2_MoE_60M_A48M` | 60.31M / 48.51M | 96.33M | 1.05260 | −0.00581 `[−0.00659, −0.00497]` | 0.77868 | 1.51615 | 0.76038 | 1.2908 | 159.0K | 9.49 GiB |
| `M3_Dense_107M` | 107.50M / 107.50M | 214.30M | 1.05203 | −0.00638 `[−0.00708, −0.00569]` | 0.77890 | 1.51639 | **0.75025** | 1.2815 | 140.3K | 12.06 GiB |

M1 minus M3 was −0.01775 Mix BPB [−0.01882, −0.01683] at 44% fewer main FLOPs/token. Interpolated at M3’s elapsed time of 541.76053 s, M1 led by 0.01256 probe BPB.

### 5B. `512 MiB` Scaling Confirmation (Seed `4829`, [`../benchmarks/kora_moe_512/`](../benchmarks/kora_moe_512/))

| Internal ID | Mix BPB ↓ | Δ Mix vs `M0` (95% CI) | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | HE / MBPP BPB ↓ | ARC (acc / norm) ↑ | G4 tok/s |
|---|---:|---|---:|---:|---:|---|---|---:|
| `M0_Dense_60M` | 0.99418 | baseline | 0.72516 | 1.45282 | 1.21773 | 0.8276 / 1.2030 | 35.06% / 32.70% | 189.7K |
| **`M1_MoE_107M_A60M`** | **0.96802** | **−0.02616** `[−0.02761, −0.02483]` | **0.70617** | **1.42417** | **1.19581** | **0.8079 / 1.1773** | **36.03% / 33.50%** | 131.1K |

The sparse M1 advantage over M0 widened from −0.02413 to −0.02616 Mix BPB. Optimizer time accounted for 55.1% of the observed step-time gap in 5A and 56.8% in 5B. Larger-batch G4 proxies had a different optimizer share.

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

### 6B. 512 MiB confirmation (seed 4829, [D4 vs D2](../benchmarks/kora_v2_frontier_512/))

| Internal ID | Mix BPB ↓ | Δ Mix vs `D0` / `D2` | Code ↓ | Wiki OOD ↓ | Wiki Rare ↓ | HE / MBPP BPB ↓ | ARC (acc / norm) ↑ | LAMBADA ↑ | Val @ `477.6 s` ↓ |
|---|---:|---|---:|---:|---:|---|---|---:|---:|
| `D0_C5_Control` | 0.98126 | baseline | 0.71710 | 1.43993 | 1.20567 | 0.8107 / 1.1739 | 36.53% / 33.71% | 15.82% | — |
| `D2_DS41_Optim` | 0.95291 | −0.02835 / ref | 0.69331 | 1.41813 | 1.17081 | 0.8040 / 1.1430 | 35.77% / 34.18% | 18.65% | — |
| **`D4_FastWeight_SemBank`** | **0.95120** | **−0.03006** / **−0.00171** | **0.68976** | **1.41333** | **1.16369** | **0.8013 / 1.1424** | **37.79% / 35.14%** | **19.10%** | **1.02986** *(vs T0 `1.05660`!)* |

D2 improved Mix BPB by 0.02835 vs D0. Dense D4 improved on D2 by 0.00063 at the short horizon and 0.00171 [−0.00248, −0.00090] at the longer horizon. Its 512 MiB Δ vs T0 was **−0.08651 (−8.34%)**. The historical 11/11 description covers Mix, Code, Wiki, Wiki Rare, Mix Repeat-Rare, HE and MBPP reference BPB, ARC raw, HellaSwag norm, PIQA raw and LAMBADA exact. This is a retrospective metric selection. HellaSwag raw fell 0.21908 percentage points while normalized accuracy gained 0.07967. D3 regressed by 0.00509 vs D2 and ran 35% slower.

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
1. Sparse E1 reached 0.93385 Mix BPB (−0.10387 / −10.01% vs T0) at 60.31M active parameters including the draft and 13.36% fewer main matrix + CanonConv FLOPs/token. E1−E0 (−0.02958) compares two sparse models and changes both optimizer and partial RoPE.
2. Removing the joint draft (E4) cost +0.00312 at 256 MiB and +0.00113 at 512 MiB vs E1. At 512 MiB E4 improved Wiki (1.39877), Wiki Rare (1.15969), MBPP (1.1058), HellaSwag norm (28.46%), PIQA norm (56.53%) and ARC raw/norm (39.81% / 36.49%). **Interpolated at equal elapsed time** of 995.8672 s, probe Mix was 0.94433 vs 0.94704 (Δ −0.00271) and Wiki 1.40555 vs 1.41663 (Δ −0.01108). In the 4K G4 proxy, removing the draft yielded 11.7–12.8% higher throughput. The projected 1.7B–2.1B extra positions assume a 30 CU drafter reserve.
3. **`E2_MoE_FastWeight` (Honest Negative on MoE vs Positive on Dense):** Shrank `3.3×` from `256 → 512 MiB` (`+0.00567 → +0.00171`) and led `E1` on ARC (`37.25%`) and HellaSwag (`28.55%`), but remained `+0.00171` behind on Mix and `+0.00455` on Code. Retained for Dense Kora (`D4`), held out of frozen `Kora v2` MoE pretraining.
4. The [freeze specification](kora_v2_architecture_freeze.md), [KoraFlash design](kora_v2_koraflash_spec.md) and [G4 proxies](../benchmarks/kora_v2_preflight/) describe separate profiles and conditional budgets.

Learning curves of the `131.8M`-token finalists from Waves 4, 6 and 7 at equal training tokens and equal GPU wall-clock time:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/kora_learning_curves_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/kora_learning_curves_light.svg">
  <img alt="Learning curves at equal training tokens and equal GPU wall-clock time (131.8M tokens): Standard Transformer, Kora Dense, Kora Dense + FastWeight and both Kora v2 MoE tracks" src="diagrams/kora_learning_curves_light.svg">
</picture>

---

## Wave 8 — Local AMD RX 7900 XTX Lab (`0 CU`): Optimizer-vs-Architecture Control (`T0 + D2`), Post-Freeze Ablations (`F1–F6`) & RDNA 3 Vulkan Acceleration

The Wave 8 Windows lab used an RX 7900 XTX (gfx1100, PyTorch 2.9.1+rocm7.2.1). In the [original Pass 1 series](../benchmarks/kora_v2_local_64/pass1_paired.json) eager F0 reached 19,353 and fast F0 41,767 tok/s. The separate [Pass 2 paired test](../kora_v27/rocm_pass3/audit_rocm_pass2.json) reran Pass 1 at 42,211 vs Pass 2 at 52,477 tok/s for B6×A2 (M0 52,978). The [Vulkan Pass 1 inference report](../kora_rs/audit_vulkan_rdna3.json) covers a different workload. [Wave 8 reproduction](../kora_v27/rocm_pass3/README_ROCM.md) includes the data and source checks.

### 8A. [64 MiB RX screen](../benchmarks/kora_v2_local_64/) (16,576,137 targets, F0–F6 and dense controls, seed 4829)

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

All three RX Pass 2 runs use the same packed example order (`cd745aac…`), tokenizer, cache (`66b98126…`) and seed 4829. T0 and T0+D2 each count 56,637,968 active main parameters plus 3,672,704 draft parameters. F0 has the same main active count, 103,823,888 stored and no draft.

| Model (`256 MiB`, `65.83M` Tokens) | Active / Stored | Mix BPB ↓ | Code ↓ | Wiki OOD ↓ | Repeat-Rare ↓ | ARC-E (acc / norm) ↑ | HellaSwag norm ↑ | PIQA ↑ | LAMBADA ↑ | HE / MBPP BPB ↓ | RX 7900 XTX (`wall`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| `T0_VanillaTransformer` *(v9 Muon)* | 60.31M / 60.31M | 1.10657 | 0.84329 | 1.61936 | 0.93291 | 32.58% / 32.15% | 27.03% | 55.33% | 14.32% | 0.9614 / 1.3568 | 68.0K (`967.6s`) |
| `T0_D2_Control` *(Transformer + D2)* | 60.31M / 60.31M | 1.05201 | 0.79549 | 1.57363 | 0.83312 | 34.43% / 31.94% | 27.05% | **57.13%** | **15.18%** | 0.9310 / 1.3039 | 67.0K (`982.9s`) |
| **`F0_KoraV2_Freeze`** (`E4`, No-MTP) | **56.64M** / 103.82M | **0.99609** | **0.73482** | **1.47064** | **0.70766** | **35.77% / 33.50%** | **27.87%** | 57.07% | 14.94% | **0.8579 / 1.2264** | 51.8K (`1272.4s`) |

**What the three runs establish**
1. RX T0 minus G4 T0 was −0.00020894 BPB [−0.00110, +0.00073] (1.10657243 vs 1.10678136). RX F0 minus Wave 7 G4 E4 was +0.00027202 (0.99609435 vs 0.99582233). Equal packed order does not imply identical cache directories or numerical implementations.
2. **Sequential decomposition.** T0 → T0+D2 changed Mix by −0.05456 [−0.05655, −0.05259], 49.4% of the total −0.11048. T0+D2 → F0 changed it by −0.05592 [−0.05765, −0.05407], the remaining 50.6%. That step changes routing, memory, draft presence and execution. There is no F0 cell with T0 optimization or matched draft. The split is descriptive. Unadjusted exact two-sided McNemar p was 0.0068 for HellaSwag norm and 0.0391 for ARC norm. At 982.9 s, interpolated F0 probe BPB reached 1.02639 after about 51.0M targets vs T0+D2 at 1.05513 after 65.8M.
3. None of F1–F6 improved 64 MiB Mix over F0. [F5 diagnostics](../benchmarks/kora_v2_local_64/t0_f5_f6_results.json) show 14.33 and 14.39 effective experts at L2 and L9 in a shared pool of 24. F5 cost +0.00365 BPB, F6 +0.00739. Interference is one possible explanation, without a direct test of the mechanism.

---

## Wave 9: `Kora v2.5` Unified Dream Portfolio & Blackwell `sm_120` Pass 2 Acceleration

Wave 9 used G4 Blackwell (sm_120). The [CPU audit](../benchmarks/kora_v25_dream/audit_v25_dream_cpu.json) compared 25 tested configurations against F0 on stored and active parameters, a 1×16 exact-dispatch count including the LM head, nominal KV and short isolation probes. These tests do not establish equal latency.

- **Track G (Probe-Backed Architecture, [`kora_v25_challengers_design.md`](kora_v25_challengers_design.md)):** `G1_FineMoE18x384`, `G2_NoPEKeyShift`, `G3_DepthBackout`, `G4_LateSemReader`, `G5_Stack`, plus `C1_CanonFast`.
- **Track H (Zero-Inference-Cost Optimization & Dynamics, [`kora_v25_hydrogen_ideas.md`](kora_v25_hydrogen_ideas.md)):** `H1_CleanSinkhorn`, `H2_TriMemNorMuon`, `H3_RegAnneal`, `H4_ZeroFloorTailEMA`, `H5_ControlWake`.
- **Track N (Original Kora-Native Architecture, [`kora_v25_neon_ideas.md`](kora_v25_neon_ideas.md)):** `N1_CrossBus`, `N2_SkipHashEngram`, `N3_OddsRoute`, `N4_DualCopyDoc`, `N5_SemModMOLS`.

### Stage 1 (`64 MiB`, `24` Arms, Exact Paired Seed `4829` + Seed Control `F0r` `9059`)

[Summary](../benchmarks/kora_v25_dream/stage1_64m_24arms_summary.json) · [Bootstrap](../benchmarks/kora_v25_dream/stage1_64m_24arms_bootstrap.json) · [Restored stage manifests, per-document scores and probe curves](../benchmarks/kora_v25_dream/stage1_64m_24arms_validation.json). The complete-document prefix yielded 16,576,137 valid targets vs 16,859,136 padded positions (1,372 × 12 × 1,024). F0r changes initialization to 9059 and retains the packed order. One alternate initialization cannot estimate a noise floor.

| Arm (64 MiB, 16.58M valid / 16.86M padded) | Mix BPB ↓ | ΔMix vs F0 | Bootstrap wins / 5,000 | Code ↓ | Wiki ↓ | Rare ↓ | Screening verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `CUSTOM:g1+g3+c1+h2..h5+n1..n5` | `1.15416` | `−0.01343` | 5,000 | `0.89432` | `1.63992` | `0.83261` | Best `64 MiB` stack |
| `CUSTOM:c1+h2+h3+h4+h5` *(0 inf cost)* | `1.15559` | `−0.01199` | 5,000 | `0.89632` | `1.65145` | `0.84065` | Promoted to `256 MiB` |
| `CUSTOM:g1+g3+c1+h2+h3+h4+h5` | `1.15682` | `−0.01076` | 5,000 | `0.89674` | `1.64754` | `0.83846` | Strong Wiki/Rare |
| `C1_CanonFast` | `1.16199` | `−0.00559` | 5,000 | `0.90406` | `1.66416` | `0.86931` | **PROMOTE** |
| `H5_ControlWake` | `1.16236` | `−0.00522` | 5,000 | `0.90147` | `1.67074` | `0.87585` | **PROMOTE** |
| `H4_ZeroFloorTailEMA` | `1.16350` | `−0.00408` | 5,000 | `0.90948` | `1.65857` | `0.84906` | Tested at `256 MiB` (later **KILLED**) |
| `H3_RegAnneal` | `1.16360` | `−0.00399` | 5,000 | `0.90484` | `1.67369` | `0.87243` | **PROMOTE** |
| `N_Stack` (`N1..N5`) | `1.16402` | `−0.00356` | 5,000 | `0.90606` | `1.65747` | `0.86180` | Driven by `N2+N4` |
| **`N4_DualCopyDoc`** | **`1.16435`** | **`−0.00323`** | 5,000 | `0.90596` | `1.66267` | `0.86409` | **PROMOTE (#1 arch)** |
| **`N2_SkipHashEngram`** | **`1.16449`** | **`−0.00309`** | 5,000 | `0.90518` | `1.66783` | `0.87076` | **PROMOTE (#2 arch)** |
| `H2_TriMemNorMuon` | `1.16536` | `−0.00223` | 5,000 | `0.90539` | `1.66873` | `0.86567` | **PROMOTE** |
| `G5_Stack` (`G1+G2+G3+G4`) | `1.16579` | `−0.00180` | 4,999 | `0.90165` | `1.67169` | `0.87280` | Driven by `G1+G3` |
| `G1_FineMoE18x384` | `1.16629` | `−0.00130` | 4,996 | `0.90732` | `1.66916` | `0.87159` | Tested at `256 MiB` (later **KILLED**) |
| **`G3_DepthBackout`** *(4 scalars)* | **`1.16664`** | **`−0.00095`** | 4,936 | `0.90835` | `1.66897` | `0.86896` | **PROMOTE** |
| `F0r` *(seed `9059`)* / `F0` *(ref)* | `1.16689` / `1.16758` | `−0.00070` / `0` | 4,616 | `0.90777` | `1.67680` | `0.87324` | Alternate initialization |
| `G1_N3` / `N1` / `G2` / `G4` / `N5` / `N3` | `1.16690`–`1.16827` | `−0.00068`..`+0.00069` | 359–4,645 | — | — | — | **KILL (neutral/worse)** |
| `H_Stack` (`H1..H5`) / `H1_CleanSinkhorn` | `1.18302` / `1.19573` | `+0.01543` / `+0.02814` | 0 / 0 | — | — | — | **HARD KILL** (masking starved Engram momentum) |

### Stage 2 (256 MiB, 65,830,590 targets and six downstream metrics)

[Stage 2a](../benchmarks/kora_v25_dream/stage2a_256m_summary.json) · [Stage 2b](../benchmarks/kora_v25_dream/stage2b_256m_champion_summary.json) · [Bootstrap](../benchmarks/kora_v25_dream/stage2b_256m_champion_bootstrap.json) · [Validation, timing and stage identities](../benchmarks/kora_v25_dream/stage2b_256m_champion_validation.json). The four Stage 2a rows appear unchanged in Stage 2b. Only two new models were measured. G3 advanced despite −0.000947 vs the planned −0.0020 cutoff. The 512 MiB equal-time and no-regression gates were never completed. At 256 MiB the winner lost 0.505 percentage points on ARC raw and 0.169 on HellaSwag norm.

| Arm (256 MiB) | Mix BPB ↓ | ΔMix vs F0 | Bootstrap wins / 5,000 | En ↓ | Cosmo ↓ | Code ↓ | Wiki ↓ | Rare ↓ | ARC raw | Hella norm | PIQA raw | LAMBADA | HE ↓ | MBPP ↓ | Steady / whole tok/s | Peak alloc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Kora v2.5` (`c1+h2+h3+h5+n2+n4+g3`)** | **`0.99129`** | **`−0.00551`** | 5,000 | **`1.23192`** | **`0.85110`** | **`0.72639`** | `1.46054` | `0.70370` | `34.81%` | `27.85%` | **`57.29%`** | **`15.60%`** | `0.8489` | `1.2133` | 168,425 / 142,118 | **`9.72 G`** |
| `Apex` no-H3 (`c1+h2+h5+n2+n4+g3`) | `0.99459` | `−0.00220` | 5,000 | `1.23536` | `0.85417` | `0.72971` | **`1.45839`** | `0.70480` | `35.19%` | **`28.38%`** | `56.64%` | `14.92%` | **`0.8466`** | **`1.2073`** | 162,005 / 134,015 | `9.71 G` |
| `Apex + H4` (`c1+h2+h3+h4+h5+n2+n4+g3`) | `0.99539` | `−0.00140` | 4,881 | `1.23568` | `0.85651` | `0.72953` | `1.45893` | **`0.69803`** | `34.89%` | `27.82%` | `57.02%` | `15.56%` | `0.8512` | `1.2193` | 152,708 / 125,924 | — |
| `F0` *(Kora v2 Freeze ref)* | `0.99680` | `0.00000` | ref | `1.23697` | `0.85324` | `0.73676` | `1.47744` | `0.71267` | `35.31%` | `28.02%` | `57.13%` | `14.54%` | `0.8503` | `1.2199` | 158,720 / 153,955 | `10.55 G` |
| `Apex-FineMoE + H4` (`+g1`) | `0.99858` | `+0.00179` | 23 | `1.23801` | `0.85971` | `0.73426` | `1.46578` | `0.70184` | **`35.69%`** | `27.69%` | `56.42%` | `14.71%` | `0.8531` | `1.2090` | 148,804 / 123,424 | — |
| `ZeroCost + H4` (`c1+h2+h3+h4+h5`) | `0.99995` | `+0.00315` | 0 | `1.23897` | `0.85932` | `0.73844` | `1.48027` | `0.70952` | `35.61%` | `28.14%` | `56.09%` | `14.87%` | `0.8596` | `1.2398` | 157,191 / 132,151 | — |

The [checkpoint diagnostic](kora_v26_dynamics_ideas.md) reports mean Canon lag energy of 0.00278 in F0 and 0.13274 in v2.5 (47.75×, shown as approximately 48×). This comparison lacks a raw checkpoint trace. The [SkipHash calculation](kora_v25_neon_ideas.md) assumes three independent hashes and 10,000 frequent keys. With p = 1 − (1 − 1/65,536)^10,000, the modeled reduction in simultaneous three-slice collisions is p/p³ ≈ 49.9×.

#### Conditional Wave 9 comparisons
1. H4 alone improved by 0.00408 BPB on the 64 MiB prefix. At 256 MiB the three H4 combinations led F0 on the step 3,758 probe. The additional step 5,368 EMA evaluation raised their raw probe scores by roughly 0.0008 BPB. The corresponding configuration without H4 scored 0.99129 vs 0.99539 Mix (−0.00410) across Stages 2b and 2a, which used different source payloads.
2. Without H4, enabling H3 dropout and anchor annealing in Stage 2b changed Mix by −0.00330 (0.99459 → 0.99129).
3. **`G1_FineMoE18x384` Dropped in Favor of Native `12×576 top-2`:** At `256 MiB`, `G1` trailed native `12×576 top-2` by `+0.00319 Mix BPB` (`0.99858` vs `0.99539`).
4. The v2.5 winner improved on G4 F0 by −0.00551 Mix BPB [−0.00651, −0.00452], with 5,000/5,000 Mix bootstrap wins. All five reported metrics moved favorably (en −0.00506, Cosmo −0.00214, Code −0.01036, Wiki −0.01690, Rare −0.00897). Wave 9 archived only point deltas for these five metrics. LAMBADA gained **1.07 pp** (55/5,153) and PIQA raw gained 0.16 pp. Relative to G4 T0 (1.10678) the reduction was 10.43%. The RX rerun reached 0.99046 vs RX T0 at 1.10657 (−10.49%).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/kora_v25_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/kora_v25_architecture_light.svg">
  <img alt="The 12-layer G4 v2.5 winner reached 0.99129 vs 0.99680 for F0. The proposed larger topology still requires training." src="diagrams/kora_v25_architecture_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/kora_v25_benchmarks_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/kora_v25_benchmarks_light.svg">
  <img alt="G4 validation Mix BPB fell from F0 0.99680 to v2.5 0.99129. The separate 1.394x speedup uses a short synthetic F0 test." src="diagrams/kora_v25_benchmarks_light.svg">
</picture>

### Live Blackwell `sm_120` Training Acceleration (Pass 1 + Pass 2)

Deep kernel audits ([`blackwell_sm120_training_audit.md`](blackwell_sm120_training_audit.md), [`blackwell_flash_copydoc_design.md`](blackwell_flash_copydoc_design.md), [`blackwell_510m_compute_multipliers.md`](blackwell_510m_compute_multipliers.md)) diagnosed and fixed two root `PyTorch 2.14.1+cu130` bottlenecks on `RTX PRO 6000 Blackwell` (`sm_120`):
- The original PyTorch 2.14.1+cu130 grouped path could fall back to `offs.cpu()` on sm_120. The later Triton grouped implementation removed that transfer for the measured path. The earlier capture failures and later successful Pass 2 graph measurements are separate experiments.
- **Measured Pass 2 Throughput on Live `RTX PRO 6000 Blackwell` (`sm_120`)** ([`blackwell_pass2_astra.json`](../benchmarks/kora_v25_dream/blackwell_pass2_astra.json), [`blackwell_pass2_neon_4k.json`](../benchmarks/kora_v25_dream/blackwell_pass2_neon_4k.json)):
  - **Synthetic F0, B12×1024, BF16 without FP8.** Baseline 132,887 → T1+T2 rerun 160,377 (`native_bf16` grouped path) → final 185,275 tok/s (1.394×, 66.19 ms/update, 9.59 GiB, zero graph skips). The test used synthetic x and y, 30 total updates including 10 warmups with 12,264 valid targets per update. Timing excludes input and mask preparation. It missed 200K. Absolute loss drift 0.00509 and relative gradient-norm drift 0.01863 passed thresholds 0.05 and 0.15. Optimizer time went from 28.0 ms to 12.1 ms for ConsolidatedMuon and 12.3 ms for the final Triton mHC/Canon configuration.
  - **Real 256 MiB runs.** Steady rate excludes warmup and non-step time. The whole interval includes setup and probes through training, before final evaluation. Stage 2b v2.5 ran at **168,425 steady / 142,118 whole** tok/s (463.212 s, 9.72 GiB). Stage 2a F0 ran at **158,720 steady / 153,955 whole** (427.597 s). The ordering reverses with this denominator.
  - **Triton 3.8 `FlashCopyDoc / FlashDualCopyDoc` + `FusedLinearCopyCE` (`block_m=32, block_n=32`, `O(B·T)` memory):**
    - `1K` `B12×1024` `CopyDoc`: `18.87 → 6.37 ms` (`2.96×`, `3.11×` less VRAM); `N4_DualCopyDoc`: `24.25 → 6.45 ms` (`3.76×`, `4.56×` less VRAM, CUDA BF16 `loss_diff = 3.81e-6`).
    - **`4K` Production `B16×4096` (`d=768, V=32,768`) `CopyDoc`:** `390.08 → 76.18 ms` (**`5.12×`**), `14.49 → 1.22 GiB` (**`11.84×` less VRAM**).
    - At B16×4096, FlashDualCopyDoc measured 560.66 → 70.73 ms (7.93×) and 26.30 → 1.26 GiB (20.84× memory ratio) in isolation. The 4K parity field is empty. The loss check above belongs to the 1K N4 fixture. Neither isolated ratio measures a full update.
  - **4K Blackwell throughput fixture.** The 510,417,178 / 160,061,722 F0 shape uses 576-wide gated experts and two 262,144-row tables. Optimizer time dropped 138.2 → 70.3 ms. The FP8 path had 70 linear projections in 14 layers, zero graph skips, 35.15 GiB peak and L8 delta 0.00018. A separate 4K profile measured 75,774 positions/s over eight steps. The 45–47B estimate assumes FP8, 1K→2K→4K progression, 213,177 positions/s and 797.45–827.45 CU. See [profile differences](kora_v2_architecture_freeze.md).

---

## Local Training Engine — ROCm Pass 3 (`gfx1100`, RX 7900 XTX)

To move fast `64 MiB` and `256 MiB` experimentation onto a single local `AMD Radeon RX 7900 XTX` (`gfx1100`, `24 GB`, `PyTorch 2.9.1+rocm7.2.1`, HIP `7.2.53211-158bd99533`, `0` cloud CU) without WDDM TDR resets, **ROCm Pass 3** ([`../kora_v27/rocm_pass3/README_ROCM_PASS3.md`](../kora_v27/rocm_pass3/README_ROCM_PASS3.md), audit JSON [`../benchmarks/kora_v27_wave10_11/audit_rocm_pass3.json`](../benchmarks/kora_v27_wave10_11/audit_rocm_pass3.json)) adds **25 new compiled HIP kernels** (`6` WMMA + `19` vector/elementwise/dispatch kernels alongside the `70` verified Pass 2 kernels) across `rocm_kernels_pass3.py::ABI`: `copy_{forward,adjoint,combine,ce}`, `engram`, `true_trace`, `balance_{momentum,sweep,columns}`, `gram_poly`, `gqa_{forward,delta,dq,dkv}`, `up_squared`, `down_squared`, `relu_square`, `hc_canon`, `hc_canon_grad`, `semantic_{select,grad}`, `sem_read`, `sem_read_grad`, `bank_adjoint`, and `router_choices`.

| Engine Benchmark (`12,288` tok/step, steps `5–20` median of 3 repeats) | Pass 2 `B6×1024, A2` | Pass 3 `B6×1024, A2` | Speedup | Pass 3 `B12×1024, A1` | VRAM Reserved (`B6×A2`: P2 → P3) |
|---|---:|---:|---:|---:|---:|
| **`F0_KoraV2_Freeze`** | `52,924 tok/s` (`232.18 ms`) | **`68,068 tok/s`** (`180.53 ms`, `opt 27.84 ms`) | **`+28.61%`** | **`68,110 tok/s`** (`180.41 ms`) | `6.12 → 4.87 GiB` (`alloc 5.94 → 4.29 GiB`) |
| **`Kora v2.5 Champion`** | `50,351 tok/s` (`244.05 ms`) | **`67,129 tok/s`** (`183.05 ms`, `opt 28.04 ms`) | **`+33.32%`** | **`66,714 tok/s`** (`184.19 ms`) | **`6.43 → 5.04 GiB`** (`−21.5%` / `−1.38 GiB`) |

**Qualification & Numerical Integrity Audit (`0` Cloud CU):**
1. **`B12 × A1` Equivalence & Strict Bit-Exact `--strict` Mode:** Single-graph `B12 × A1` matches `B6 × A2` bit-exact across gradients, logits, weights, and optimizer state (`b12_full_hashes_step_1_20` exact match after `B6` warmup priming). Enabling `--strict` matches eager BF16 bit-for-bit (`max_diff = 0.0`, `grad_cosine = 1.0`, `loss_abs = 0.0` across `103,823,888` gradient elements, `201,326,592` logit elements, `103,827,152` model-state elements including buffers, and optimizer state at steps `1` and `20`, running at `22,167 tok/s` `F0` / `21,610 tok/s` `Champion`).
2. **Fast mode and measured safety window.** At Champion step 1, loss error was 0.00038 and gradient cosine 0.99561. At step 20 with shared starting state they were 0.00021 and 0.99880. Independent F0 step-20 gradients had cosine **−0.224272**. The tested perturbations gave zero future and cross-BOS differences. The maximum new HIP time was 1.405 ms (1.519 ms across all kernels) and maximum ATen wait was 12.512 ms. Zero display resets were observed during 2026-12-24 23:50:29 to 2026-12-25 01:42:13 UTC.
3. **200-step stability under fixed data order.** On 399 validation documents at seed 4829, F0 P3−P2 was +0.000826 [−0.000233, +0.001848]. Champion regressed +0.001152 [+0.000272, +0.002020]. Across initializations and dropout seeds 4829–4833, Champion deltas had mean +0.00017570, median −0.00002871 and sample SD 0.00088897. The illustrative two-sided t interval on the mean was [−0.00092811, +0.00127950]. With no specified margin, the short study cannot establish equivalence.

---

## Wave 10 (`Kora v2.6`) — `64 MiB` Screen (20 Arms) & `256 MiB` Scale-Flip Validation (12 Arms)

Raw artifacts: [`wave10_64m_20arms_results.json`](../benchmarks/kora_v27_wave10_11/wave10_64m_20arms_results.json), [`wave10_256m_12arms_results.json`](../benchmarks/kora_v27_wave10_11/wave10_256m_12arms_results.json).
Design specifications: Dynamics [`kora_v26_dynamics_ideas.md`](kora_v26_dynamics_ideas.md) (`J1–J5`), Architecture [`kora_v26_architecture_ideas.md`](kora_v26_architecture_ideas.md) (`P1–P5`), Geometric/Memory [`kora_v26_neon_ideas.md`](kora_v26_neon_ideas.md) (`Q1–Q5`). All experiments ran locally on RX 7900 XTX (`gfx1100`, ROCm Pass 3) using the Kora v2.5 (`V25_Base`) trunk at `seed 4829`.

### 10A. `64 MiB` Screen (`1,372` Steps, `16,576,137` Tokens, `20` Arms)

| Arm (`64 MiB`, `seed 4829`) | Mix BPB ↓ | ΔMix vs `V25_Base` | Bootstrap wins / 5,000 | En ↓ | Cosmo ↓ | Code ↓ | Wiki ↓ | Rare ↓ | Steady tok/s | Reserved | Screen Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `V25_Base` *(Pass 3 Kora v2.5)* | `1.15680` | baseline | — | `1.38508` | `1.03385` | `0.89344` | `1.65980` | `0.87240` | `65,825` | 5.021 GiB | Reference |
| `V26_J1_J2_J3_P1_P2_P4_Q4` | **`1.13907`** | **`−0.01773`** | 5,000 | `1.36588` | `1.01971` | `0.87403` | `1.62558` | **`0.82840`** | `34,166` | 5.744 GiB | Tested at `256M` *(flipped)* |
| `V26_J1_J2_J3_P1_P2_P4_Q1_Q4` | `1.14126` | `−0.01554` | 5,000 | `1.36880` | `1.02203` | `0.87475` | **`1.62526`** | `0.83100` | `32,031` | 6.154 GiB | Too slow (`Q1` eager overhead) |
| **`J3_TailPolishGatedSWA`** | **`1.14504`** | **`−0.01176`** | 5,000 | **`1.37136`** | **`1.02383`** | **`0.88312`** | **`1.62946`** | **`0.83454`** | **`65,186`** | 5.041 GiB | **PROMOTE to `256M`** (`#1` single) |
| `V26_J1_J2_J3` | `1.14576` | `−0.01104` | 5,000 | `1.37155` | `1.02446` | `0.88490` | `1.62867` | `0.82922` | `64,988` | 5.021 GiB | Tested at `256M` *(flipped)* |
| `V26_P1_P2_P4_Q4` | `1.15256` | `−0.00424` | 5,000 | `1.37997` | `1.03117` | `0.88887` | `1.65100` | `0.87376` | `34,338` | 5.744 GiB | Tested at `256M` *(flipped)* |
| `J1_WakeTaperPhaseLR` | `1.15279` | `−0.00401` | 5,000 | `1.38022` | `1.03143` | `0.88906` | `1.64784` | `0.85455` | `65,394` | 5.029 GiB | Stacked into `J1+J2+J3` |
| `J2_FullCooldownAnneal` | `1.15287` | `−0.00393` | 5,000 | `1.38047` | `1.03058` | `0.88993` | `1.64982` | `0.86208` | `64,760` | 5.041 GiB | Tested at `256M` *(flipped)* |
| `P1_KappaGapEngram` | `1.15526` | `−0.00154` | 5,000 | `1.38263` | `1.03349` | `0.89211` | `1.65977` | `0.86993` | `65,095` | 5.033 GiB | Tested at `256M` *(later killed)* |
| `Q4_GramSchmidtDepthRoute` | `1.15542` | `−0.00138` | 4,990 | `1.38461` | `1.03340` | `0.88932` | `1.65860` | `0.86854` | `35,577` | 5.402 GiB | Stacked into `P1+P2+P4+Q4` |
| `P4_CanonMatch` | `1.15565` | `−0.00114` | 4,978 | `1.38379` | `1.03338` | `0.89174` | `1.65289` | `0.86832` | `61,829` | 5.398 GiB | Tested at `256M` *(reserve)* |
| `P2_CopyBridge` | `1.15612` | `−0.00068` | 4,554 | `1.38438` | `1.03299` | `0.89300` | `1.65557` | `0.87486` | `65,335` | 5.037 GiB | Tested at `256M` *(later killed)* |
| `Q1_OctaSemTangent` | `1.15643` | `−0.00037` | 4,167 | `1.38476` | `1.03340` | `0.89306` | `1.66641` | `0.86689` | `57,704` | 5.170 GiB | Marginal, `-12%` tok/s |
| `J5_AntiSpikeCopyAnchor` | `1.15659` | `−0.00021` | 3,382 | `1.38341` | `1.03344` | `0.89609` | `1.65122` | `0.87058` | `54,721` | 5.213 GiB | `.item()` stall + noise |
| `P3_EngramRelay` | `1.15692` | `+0.00012` | 2,021 | `1.38472` | `1.03346` | `0.89502` | `1.66305` | `0.86905` | `65,511` | 5.037 GiB | **KILL at `64M`** |
| `P5_PtrBackout` | `1.15699` | `+0.00020` | 1,684 | `1.38475` | `1.03370` | `0.89499` | `1.66088` | `0.87081` | `64,645` | 5.162 GiB | **KILL at `64M`** |
| `Q2_CopyCtxReadout` | `1.15702` | `+0.00022` | 1,784 | `1.38483` | `1.03421` | `0.89433` | `1.67330` | `0.88777` | `64,591` | 5.121 GiB | **KILL at `64M`** |
| `Q3_ContextKeyedEngram` | `1.15812` | `+0.00132` | 4 | `1.38507` | `1.03552` | `0.89673` | `1.65938` | `0.87148` | `64,312` | 5.055 GiB | **KILL at `64M`** |
| `J4_SubtableDualPtrOpt` | `1.15893` | `+0.00213` | 0 | `1.38608` | `1.03496` | `0.89883` | `1.66651` | `0.87358` | `64,169` | 5.029 GiB | **KILL at `64M`** |
| `Q5_KroneckerAttnGate` | `1.16015` | `+0.00336` | 0 | `1.38759` | `1.03787` | `0.89752` | `1.66364` | `0.86793` | `61,151` | 5.408 GiB | **KILL at `64M`** |

### 10B. `256 MiB` Scale-Flip Validation (`5,368` Steps, `65,830,590` Tokens, `12` Arms)

| Arm (`256 MiB`, `seed 4829`) | Mix BPB ↓ | ΔMix vs `V25_Base` (95% CI) | Bootstrap wins / 5,000 | En ↓ | Cosmo ↓ | Code ↓ | Wiki ↓ | Rare ↓ | HE / MBPP ↓ | PIQA raw / norm ↑ | LAM ↑ | Steady tok/s | Reserved | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `V25_Base` | `0.99046` | baseline | — | `1.23084` | `0.85107` | `0.72506` | `1.45594` | `0.69742` | `0.8464 / 1.2115` | `56.47 / 55.50` | `15.37` | `66,240` | 5.021 GiB | Baseline |
| **`V26_J3`** *(`J3` TailPolish + Gated SWA)* | **`0.98640`** | **`−0.00406`** `[−0.00449, −0.00351]` | 5,000 | **`1.22638`** | **`0.84710`** | **`0.72160`** | **`1.45028`** | **`0.69522`** | **`0.8450 / 1.2090`** | `56.37 / 55.55` | **`15.43`** | `65,374` | 5.033 GiB | **CHAMPION (`5/5` metrics)** |
| `P4_CanonMatch` *(isolated follow-up)* | `0.98987` | `−0.00060` `[−0.00153, +0.00034]` | 4,488 | `1.22995` | `0.85073` | `0.72470` | **`1.44788`** | `0.69987` | `0.8283 / 1.1987` | **`56.69` / `55.44`** | `15.58` | `62,614` | 5.398 GiB | Reserve (Wiki/Code gain) |
| `V26_J1_J2_J3_P1_P2_P4_Q4` | `0.99028` | `−0.00018` `[−0.00149, +0.00121]` | 2,999 | `1.23051` | `0.84830` | `0.72826` | `1.45612` | `0.69736` | `0.8662 / 1.1998` | `56.26 / 55.06` | `15.04` | `34,921` | 5.721 GiB | **KILL** (`P1/P2/J1/J2` canceled `J3`) |
| `V26_J2_J3` | `0.99042` | `−0.00004` `[−0.00123, +0.00124]` | 2,620 | `1.23036` | `0.84879` | `0.72850` | `1.45539` | `0.69990` | `0.8410 / 1.2234` | `56.09 / 55.01` | `15.49` | `64,763` | 5.043 GiB | **KILL** (`J2` erased `J3`!) |
| `V26_J1_J2_J3` | `0.99126` | `+0.00080` `[−0.00034, +0.00196]` | 434 | `1.23150` | `0.85049` | `0.72777` | `1.45822` | `0.70148` | `0.8414 / 1.2228` | `56.04 / 55.11` | `15.10` | `65,788` | 5.033 GiB | **KILL** (`J1` plateau lag + `J2`) |
| `V26_J2_J3_P1_P2_P4` | `0.99150` | `+0.00103` `[−0.00016, +0.00224]` | 229 | `1.23158` | `0.84935` | `0.72993` | `1.46142` | `0.69790` | `0.8325 / 1.2135` | `56.58 / 55.22` | **`16.05`** | `61,503` | 5.428 GiB | **KILL** |
| `V26_J2` *(`J2` FullCooldownAnneal)* | `0.99268` | `+0.00222` `[+0.00120, +0.00325]` | 0 | `1.23317` | `0.85088` | `0.72995` | `1.45709` | `0.70218` | `0.8396 / 1.2243` | `56.37 / 55.11` | `15.49` | `58,636` | 5.033 GiB | **KILL** |
| `P1_KappaGapEngram` *(isolated follow-up)* | `0.99269` | `+0.00223` `[+0.00136, +0.00309]` | 0 | `1.23290` | `0.85108` | `0.73025` | `1.45805` | `0.71059` | `0.8656 / 1.1995` | **`57.24` / `56.04`** | `15.20` | `65,447` | 5.021 GiB | **KILL** |
| `V26_P1_P2_P4` | `0.99503` | `+0.00457` `[+0.00348, +0.00568]` | 0 | `1.23553` | `0.85326` | `0.73226` | `1.46469` | `0.70361` | `0.8522 / 1.2154` | `55.77 / 55.39` | `15.39` | `52,440` | 5.418 GiB | **KILL** |
| `V26_P1_P2_P4_Q4` | `0.99613` | `+0.00567` `[+0.00457, +0.00673]` | 0 | `1.23593` | `0.85436` | `0.73462` | `1.45920` | `0.70728` | `0.8632 / 1.2115` | `57.18 / 55.71` | `14.96` | `35,055` | 5.688 GiB | **HARD KILL** (`2x` slower, flipped) |
| `P2_CopyBridge` *(isolated follow-up)* | `0.99780` | `+0.00734` `[+0.00639, +0.00834]` | 0 | `1.23759` | `0.85597` | `0.73639` | `1.46258` | `0.70802` | `0.8509 / 1.2109` | `56.26 / 55.88` | `15.68` | `56,910` | 5.029 GiB | **HARD KILL** *(proved main culprit!)* |

**What changed between the screen and scale-up**
1. P1/P2/P4/Q4 improved Mix by 0.00424 at 64 MiB and regressed by 0.00567 at 256 MiB. At 256 MiB the P2 and P1 single-arm deltas were +0.00734 and +0.00223 (0/5,000 Mix wins each). P4 was −0.00060 with an interval spanning zero.
2. J2 changed from −0.00393 at 64 MiB to +0.00222 at 256 MiB. The larger-budget Code and MBPP BPBs rose from 0.72506 to 0.72995 and 1.2115 to 1.2243. Warmup length, dropout and momentum all changed. Their individual effects are unresolved.
3. J3 scored 0.98640 (−0.00406 vs Wave 10 RX v2.5, 5,000/5,000 Mix wins). En −0.00445, Cosmo −0.00397, Code −0.00346, Wiki −0.00566 and Rare −0.00219 all improved. The Code win fraction was 0.9990 and Rare was 0.9970. The 256 MiB SWA candidate was rejected on the probe (0.99955 → 0.99972).

---

## Wave 11 (Kora v2.7) — 256 MiB tournament and checkpoint hypotheses

Three design notes describe separate checkpoint probes. The training archives include some logits and pointer statistics, but omit checkpoint hashes, raw embedding spectra, complete probe IDs for this analysis, gate traces and a reproducible removal test. Treat the reported 438,000× drift, gate norms, `back_lam` and +0.00002 removal effect as notebook observations, with raw logs unavailable. The archived `pointer_v_pr` describes a different matrix.
- [Training dynamics](kora_v27_wave11_hydrogen_ideas.md) proposed D1–D5. The J3 tail is monotone. Its slope changes at 85%, and it briefly exceeds the v2.5 cosine by at most 0.00852 of peak at step 4,700 (87.6%).
- [Geometric proposals](kora_v27_wave11_neon_ideas.md) explored low SharedSemBank gates, Engram scaling, GQA redundancy and shared expert signal.
- [Architecture proposals](kora_v27_wave11_opus_ideas.md) tested bank replacement with a larger table and late dense FFNs (W1), write caps, bigram density, expert placement and FFN width.

### 11A. Stage-0 CPU Verification (`24/24 PASS`) & 25-Step ROCm Pass 3 Smoke (`19` Arms)

The [archived Stage-0 audit](../benchmarks/kora_v27_wave10_11/audit_v27_cpu.json) passed **24/24 named arms** at 103,823,888 stored and 56,637,968 active parameters. Matrix FLOPs did not increase (14 equal and 10 lower). The default-dispatch `features` count was 2,902,951,968 for one 16-position sequence without the LM head. The [current checker](../kora_v27/check_v27_cpu.py) adds the five custom tournament entries, requires exact FLOP equality for the winner, and compares hidden states, logits and mixed probabilities on short CPU fixtures. Nominal BF16 KV excludes carry buffers, host SWA storage and real decode latency.

[All 19 smoke arms](../benchmarks/kora_v27_wave10_11/wave11_smoke_19arms.json) completed 25 steps on the RX at 52.9K–71.9K tok/s. D1–D5 ran at 67,189.54, 67,237.62, 67,434.5, 67,215.31 and 67,330.59 tok/s respectively (**67.2K–67.4K**). Device-resident D4 clipping adds no explicit host readback. The B6×A2 loop retains nine explicit synchronizations (2×2+5), two final `.item()` reads and transfers of counters to the CPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/kora_v27_wave11_bridge_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/kora_v27_wave11_bridge_light.svg">
  <img alt="Wave 11 compared 16 candidates with one reused J3 control at seed 4829. D1–D4 improved from 0.98640 to 0.97862 Mix BPB." src="diagrams/kora_v27_wave11_bridge_light.svg">
</picture>

### 11B. Full 17-Arm `256 MiB` Tournament (`5,368` Steps, `65,830,590` Tokens, `seed 4829`)

[Wave 11 results](../benchmarks/kora_v27_wave10_11/wave11_256m_17arms_results.json) contain **16 comparisons + 1 reference**. J3 was imported verbatim from Wave 10. All rows used gfx1100, Pass 3, cache `66b98126…` and packed schedule `cd745aac…`. Reserved GiB values retain the archived precision. The last column records the original screening decision.

| Arm (`256 MiB`, `seed 4829`) | Mix BPB ↓ | Δ vs `V26_J3` | Bootstrap wins / 5,000 | En ↓ | Cosmo ↓ | Code ↓ | Wiki ↓ | Rare ↓ | HE / MBPP BPB ↓ | ARC (a/n) ↑ | Hella (a/n) ↑ | PIQA (a/n) ↑ | LAM ↑ | Steady tok/s | Reserved | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`V27_J3_D1_D2_D3_D4` (`Kora v2.7`)** | **`0.97862`** | **`−0.00778`** | 5,000 | `1.22025` | `0.83995` | **`0.71010`** | `1.43590` | `0.67779` | **`0.8233 / 1.1592`** | `36.15 / 34.39` | `26.81 / 27.86` | `56.64 / 55.06` | `15.87` | `66,308` | 5.037 GiB | **PROMOTE (matched budget)** |
| `D_Stack` (`J3+D1+D2+D3+D4+D5`) | `0.97863` | `−0.00777` | 5,000 | **`1.22018`** | **`0.83899`** | `0.71140` | `1.43881` | **`0.67764`** | `0.8369 / 1.1849` | `35.86 / 34.43` | `26.81 / 27.96` | `56.64 / 55.60` | **`16.50`** | `66,337` | 5.037 GiB | Superseded (`D5` drops HE/MBPP) |
| `V27_J3_D1_D2_D3` | `0.97928` | `−0.00713` | 5,000 | `1.22106` | `0.84014` | `0.71102` | `1.43751` | `0.67952` | `0.8417 / 1.1883` | `35.73 / 34.72` | **`26.98 / 28.11`** | **`57.34 / 56.09`** | `15.70` | `63,505` | 5.025 GiB | Synergy rung #2 (`+0.00815` er) |
| `V27_J3_D1_D2_D3_D5` | `0.98039` | `−0.00602` | 5,000 | `1.22203` | `0.84100` | `0.71269` | `1.43745` | `0.68263` | `0.8208 / 1.1807` | `35.27 / 34.55` | `26.80 / 27.87` | `55.44 / 55.01` | `15.54` | `66,325` | 5.037 GiB | **KILL `D5`** (`+0.00111` vs `D123`) |
| `D1_SoftCenterSinkhorn` *(solo)* | `0.98143` | `−0.00498` | 5,000 | `1.22337` | `0.84179` | `0.71349` | `1.44519` | `0.68235` | `0.8268 / 1.1768` | `35.86 / 34.64` | `26.41 / 28.31` | `56.91 / 55.82` | `14.94` | `66,488` | 5.037 GiB | **PROMOTE** (`#1` solo) |
| `V27_J3_D1_D3` | `0.98159` | `−0.00481` | 5,000 | `1.22375` | `0.84199` | `0.71322` | `1.44576` | `0.68237` | `0.8266 / 1.1786` | `36.20 / 34.34` | `26.39` / **`28.33`** | `56.64 / 55.71` | `14.88` | `60,962` | 5.037 GiB | Synergy rung #1 (`D1+D3`) |
| `V27_J3_W1_D1_D2_D3_D4_D5` *(`D_Stack + W1`)* | `0.98219` | `−0.00421` | 5,000 | `1.22456` | `0.84229` | `0.71382` | **`1.43217`** | `0.68402` | **`0.8206` / 1.1772** | **`36.95` / 34.13** | `26.83 / 27.81` | `56.69 / 55.71` | `16.13` | `67,988` | 4.812 GiB | **+0.00356 vs D_Stack** |
| `D3_MonotonicPolishSWA` *(solo)* | `0.98629` | `−0.00012` | 3,874 | `1.22624` | `0.84685` | `0.72170` | `1.44865` | `0.69194` | `0.8454 / 1.2119` | `33.67 / 34.55` | `26.93 / 27.78` | `56.42 / 55.39` | `15.27` | `66,437` | 5.037 GiB | **PROMOTE** (`C¹` + `Tri-SWA`) |
| **`V26_J3`** *(Wave 10 Baseline)* | **`0.98640`** | `baseline` | — | `1.22638` | `0.84710` | `0.72160` | `1.45028` | `0.69522` | `0.8450 / 1.2090` | `33.84 / 34.55` | `26.81 / 27.75` | `56.37 / 55.55` | `15.43` | `65,374` | 5.033 GiB | Wave 10 Reference |
| `D2_BoundedControlTaper` *(solo)* | `0.98674` | `+0.00034` | 1,234 | `1.22698` | `0.84695` | `0.72205` | `1.45023` | `0.69767` | `0.8486 / 1.2011` | `35.56 / 33.80` | `26.74 / 27.95` | `56.69 / 55.33` | `15.10` | `66,388` | 5.025 GiB | **PROMOTE (conditional gain)** |
| `W3_BigramDensity` *(65K bigram)* | `0.98734` | `+0.00094` | 103 | `1.22709` | `0.84710` | `0.72407` | `1.44550` | `0.69406` | `0.8410 / 1.1794` | `35.35 / 33.42` | `26.96 / 28.18` | `56.47 / 55.88` | `16.03` | `66,114` | 5.025 GiB | Reject solo (`Wiki/MBPP` helper) |
| `W1_SemRecycle` *(solo)* | `0.98736` | `+0.00096` | 78 | `1.22671` | `0.84690` | `0.72508` | `1.44933` | `0.69549` | `0.8294 / 1.1989` | `34.34 / 33.92` | `27.05 / 27.97` | `56.09 / 56.31` | `15.60` | **`70,974`** | 4.812 GiB | **KILL** |
| `Z1_SemResurrect` *(solo)* | `0.99046` | `+0.00406` | 0 | `1.23056` | `0.84943` | `0.72754` | `1.45498` | `0.69790` | `0.8463 / 1.2092` | `35.90 / 34.22` | `26.92 / 28.00` | `56.20 / 55.93` | `15.91` | `64,885` | 5.135 GiB | **KILL** |
| `D4_ZeroSyncZClip` *(solo)* | `0.99073` | `+0.00433` | 0 | `1.23105` | `0.85035` | `0.72663` | `1.45175` | `0.70064` | `0.8557 / 1.2139` | `33.80 / 32.32` | `26.85 / 27.98` | `55.71 / 55.66` | `15.23` | `65,249` | 5.037 GiB | **PROMOTE (with `D2`, hurts at `8×`)** |
| `W4_MoEDepthShift` *(solo)* | `0.99090` | `+0.00449` | 0 | `1.23183` | `0.84952` | `0.72688` | `1.45342` | `0.70259` | `0.8429 / 1.2037` | `34.72 / 33.46` | `26.61 / 28.06` | `55.60 / 56.64` | `15.60` | `66,496` | 5.000 GiB | **KILL** |
| `D5_SubspaceBalance` *(solo)* | `0.99113` | `+0.00473` | 0 | `1.23132` | `0.85059` | `0.72745` | `1.45522` | `0.70257` | `0.8509 / 1.1983` | `35.73 / 33.71` | `27.02 / 27.78` | `56.53 / 55.71` | `15.10` | `61,773` | 5.037 GiB | **HARD KILL** |
| `Z3_IsoTiedEmb` *(solo)* | `0.99494` | `+0.00854` | 0 | `1.23417` | `0.85218` | `0.73563` | `1.45912` | `0.70197` | `0.8555 / 1.2315` | `34.68 / 33.00` | `26.89 / 28.01` | `56.58 / 55.93` | `16.01` | `65,612` | 5.070 GiB | **HARD KILL** |

### 11C. Conditional contrasts within one training seed

D1–D4 scored **−0.00778 Mix BPB** vs J3 and −0.01184 vs the Wave 10 RX v2.5 rerun. D2 and D4 alone gave +0.00034 and +0.00433 vs J3. Adding both to D1+D3 changed Mix by −0.00297. These exploratory contrasts condition on the other flags.

1. **`D1` (`SoftCenterVocabSinkhorn` on `tied_vocab` `E[:V]` only):**
   - The update shrinks low-norm gradient rows (`tau = 0.25 × mean_row_norm`), subtracts the mean update and relaxes the residual mean (`mean_relax = 0.10`). The static table is unchanged.
   - D1 alone gained 0.00498 Mix BPB vs J3 (5,000/5,000 wins). Separate checkpoint notes report embedding participation ratio 14.60 for J3, 95.93 for D1, **93.91 for D1–D4 (6.43×)** and 92.53 for D_Stack. These embedding measurements cannot be reproduced from the tournament JSON.
2. **`D2` (`BoundedControlTaper`: `control_vec wd = 0.015`, `mult 4× → 1.5×`, token taper, logit priors):**
   - **Mechanism:** Moves `.gate.weight`, `.gate_ctx.weight`, `.query` (`numel >= 64`) out of `H5`'s `8×` `wd=0` bucket into `4×` `wd=0.015` cosine-tapered down to `1.5×` over `min(4B tokens, 0.70 * D)`, paired with soft logit priors above `2.5` on `*.identity_logit` (`0.004 * ctrl_lr`) and gentle decay on `semantic.*.gate.bias` (`0.01 * ctrl_lr`).
   - After D1+D3 the D2 contrast was **−0.00232** (0.98159 → 0.97928), with a paired interval [−0.00313544, −0.00146426]. L11 identity logits differed (5.342 vs 4.767). This comparison does not isolate a causal route through memory gates.
3. **`D3` (`Monotonic C¹ Tail Polish` to `0.020, p = 1.8` + `HorizonCappedTriangularCPUSWA W ≤ 128`):**
   - D3 joins the cosine smoothly after warmup and ends at 0.020 vs J3 at 0.045. D3 after D1 changed Mix by +0.00016742 [+0.00006267, +0.00026876]. At 5,368 steps, W=81, start=5,287 and stride=5. Including steps 5,367 and 5,368 gives **18 snapshots**. The target of 16 controls stride, with 22 snapshots for 1,372 steps and 17 for 343,323. **3/5 custom composite D3 arms** selected an average. D1+D2+D3+D5 and W1+D1–D5 retained raw weights. The separately named D_Stack also averaged. D1–D4 selected `tri_linear` (probe 0.99026695 → 0.99006991). The full validation score was 0.97862095.
4. **`D4` (`DisjointDeviceZClip`: zero `.item()` syncs, `route 0.55` vs. `trunk 0.85`):**
   - After D1+D2+D3, D4 changed Mix by **−0.00066** [−0.00154529, +0.00025560] (4,583/5,000 bootstrap wins). The interval spans zero. Erosion fell from +0.00815 to +0.00438. MBPP reached 1.1592 (−0.0523 vs v2.5, −0.0499 vs J3) and HumanEval 0.8233 (−0.0232 vs v2.5, −0.0217 vs J3). Steady rates were 66,308 vs 65,374 tok/s for J3. Rates including probes and SWA recording through the training loop were 66,031 and 65,052 respectively.
5. **D5.** The isolated delta was +0.00473. Adding D5 to D1+D2+D3 **increased Mix BPB by +0.00111** (0.97927673 → 0.98038738). Adding it to D1–D4 gave +0.000008 [−0.00088004, +0.00088685].

### 11D. Parameter-matched SharedSemBank replacement test

W1 replaces 1,860,111 parameters in the bank and readers. Table 0 grows from 262,144×16 to 325,280×16 (four subtables of 81,320). The two **dense** FFNs at L10 and L11 widen from 2,256 to 2,672 and 2,670. The MoE sites remain L2–L9. The added count is 63,136×16 + 830×1,024 + 15 restored norm parameters. W1 alone gave +0.00096 vs J3 and ran at 70,974 tok/s.
- **D_Stack**, D1–D5 with the bank, scored 0.97862858 Mix and 1.43881299 Wiki. The D1–D4 winner is a different row at 0.97862095 Mix.
- **W1 with D1–D5 fixed** scored 0.98219213 Mix and 1.43217433 Wiki. The clean replacement contrast was **+0.00356355 Mix** [+0.00270424, +0.00447677] and **−0.00663867 Wiki** [−0.00780686, −0.00543817]. En +0.00437, Cosmo +0.00330, Code +0.00242 and Rare +0.00638 all worsened. Every one of 5,000 draws had higher Mix and lower Wiki.
Comparing W1+D1–D5 to the D1–D4 winner gives +0.00357118 Mix / −0.00372675 Wiki and changes D5 as well. W1 simultaneously changes the bank, table, FFNs and norm. To isolate the mechanism, test W1 on D1–D4 and intervene on the bank with the remaining weights fixed.

### 11E. Caveats & Next Verification

- **Selection and validation overlap.** Raw, triangular linear and triangular quadratic averages compete on up to eight prefixes of 512 tokens per domain at indices `i·N//8`. The final validation includes those documents (24/337 in Mix, plus eight Wiki documents with zero selection weight). [Removing all 32 documents](../benchmarks/replay.py) leaves **−0.00766524 Mix BPB** [−0.00872806, −0.00659422] vs J3. This overlap concerns selection, without evidence of gradient exposure. The sensitivity check still conditions on one seed and a winner selected from 16 candidates. [Ordered validation IDs](../benchmarks/kora_v27_wave10_11/validation_ids.json) record the excluded indices.
- **Erosion.** The raw pre-SWA curves use windows [0.38, 0.72] (steps 2,147 / 2,684 / 3,221 / 3,758) and [0.68, 1] (3,758 / 4,294 / 4,831 / 5,368). The mean gap narrowed from −0.01847740 to −0.01409248. The resulting +0.00438492 and the disjoint-window +0.00556354 after omitting step 3,758 from the later window both exceed 0.0005. All six D1 rows fail this gate.
- **Paired downstream tests.** Exact two-sided McNemar p for ARC raw was 0.00510544 (214 wins, 159 losses, +2.315 percentage points). Bonferroni across the seven measures gives 0.03574, excluding the previous model-selection step. ARC norm, HellaSwag raw/norm, PIQA raw/norm and LAMBADA had unadjusted p ≥ 0.23. HumanEval and MBPP reference BPB changed by −0.0217 and −0.0499.
- **Next tests.** Preregister D1–D4 minus J3, lock a separate test split by source and group, and repeat across independent seeds (including 9059). Record the same budgets, unsuccessful runs, checkpoint digests, all candidate probe scores and per-seed contrasts. Check the [proposed larger profile](kora_v2_architecture_freeze.md) separately, including `vocab_rows=32768`. [Reproduction commands](../kora_v27/README.md) distinguish CPU replay and hardware training.

---

## Wave 12: `Kora v2.8` — Hinged Tangential SIGReg (`kora_v28/`, RX 7900 XTX)

[Wave 12 results](../benchmarks/kora_v30_wave12_14/w12_256m_results.json) evaluated zero-inference-cost Epps-Pulley SIGReg penalties on semantic reader query spheres (`SR1_Sem`) and DepthRoute anchors (`SR2_Depth`, `SR2b_DepthL36`) at `256 MiB` (`65,830,590` targets, `seed 4829`, ROCm Pass 3) against `V27_J3_D1_D2_D3_D4`. Pure-CPU verification ([`check_v28_cpu.py`](../kora_v28/check_v28_cpu.py), [`audit_v28_cpu.json`](../kora_v28/audit_v28_cpu.json)) passed with exact gradient isolation (`0.0` trunk leakage for `SR1_Sem`, `1.000001` analytic vs autograd cosine).

| Arm (`256 MiB`, `seed 4829`) | Mix BPB ↓ | ΔMix vs `V27` (95% CI) | Wins / 5,000 | En ↓ | Cosmo ↓ | Code ↓ | Wiki OOD ↓ | Rare ↓ | Erosion | Steady tok/s | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `V27_J3_D1_D2_D3_D4` | `0.97862` | baseline | — | `1.22025` | `0.83995` | `0.71010` | `1.43590` | `0.67779` | — | `66,308` | Reference |
| **`SR1_Sem`** | `0.97951` | `+0.00089` `[−0.00000, +0.00180]` | `128` | `1.22031` | `0.84104` | `0.71222` | **`1.43345`** (`−0.00245`, `5,000`) | `0.67846` | **`−0.00012`** | `60,440` | `SCALE-WATCH` (cured `SemBank` `64.0` uniq) |
| `SR2b_DepthL36` | `0.98115` | `+0.00253` `[+0.00168, +0.00338]` | `0` | `1.22292` | `0.84308` | `0.71166` | `1.43808` | `0.68020` | `+0.00210` | `62,608` | `KILL` |
| `SR2_Depth` | `0.98275` | `+0.00413` `[+0.00332, +0.00491]` | `0` | `1.22411` | `0.84335` | `0.71559` | `1.44412` | `0.68177` | `+0.00062` | `59,436` | `KILL` |

`SR1_Sem` eliminated `SharedSemBank` head collapse across all three reader layers (`uniq_top1 = 64.0`, `top1_agree = 70.2%–71.8%`, `head_pr = 22.1–24.1`), eliminated late erosion (`−0.00012`), and improved OOD Wiki by `−0.00245 BPB` (`5,000/5,000` bootstrap wins), while DepthRoute SIGReg (`SR2` / `SR2b`) hurt both Mix and Wiki and was dropped.

---

## Local Training Engine — ROCm Pass 4 (`gfx1100`, RX 7900 XTX)

[ROCm Pass 4](../benchmarks/kora_v30_wave12_14/audit_rocm_pass4.json) builds `58` wave32 kernels (`0` bytes scratch, `0` register spills, `0` atomics, max `65,536 B` LDS, `157` static BF16 WMMA instructions across `15` kernels). Gate 1 verified `542` comparisons (`max_kernel_ms = 1.7349 ms`), MoE stress passed `512/512` repeats, and `0` WDDM TDR display resets occurred.

| Model & Pass 4 Profile | Wall tok/s | vs Pass 3 | Median step / opt (ms) | Max graph (ms) | Alloc / reserved (GiB) | 3-Seed 200-step Gate 4 (`≤ 0.001 BPB`) |
|---|---:|---:|---:|---:|---:|---|
| `F0` Pass 3 `B6×A2` | `68,534` | — | `179.10` / `27.13` | — | `4.290` / `4.871` | Reference |
| `F0` Pass 4 `graph4` | `75,465` | `+10.1%` | `162.73` / `23.49` | `42.76` | `4.387` / `5.479` | Speed / parity check |
| `V27` Pass 3 `B6×A2` (`Turbo` pair) | `67,683` | — | `181.38` / `27.52` | — | `4.417` / `5.014` | Reference |
| **`V27` Pass 4 `Strict graph8`** (`B6×A2`) | **`72,647`** | `+7.0%` | `168.79` / `23.94` | **`33.00`** | `4.479` / `5.641` | **PASS (`max_abs_delta = 0.000466`)** |
| `V27` Pass 4 `Aligned graph4` (`B12×A1`) | `90,676` | `+34.4%` | `135.31` / `20.39` | `38.53` | `7.306` / `8.127` | Exceeded at `seed 4831` (`+0.002193`) |
| **`V27` Pass 4 `Turbo graph4`** (`B12×A1`) | **`95,298`** | **`+40.8%`** | `128.92` / `20.37` | `38.14` | `7.303` / `8.135` | Exceeded at `seed 4831` (`+0.001609`) |

On the 3-seed 200-step verification (`4829, 4830, 4831`), `Strict graph8` passed all four gates (`mean_delta = −0.000080`, `max_abs = 0.000466 <= 0.001`, max segment `33.44 ms`). `Turbo` (`+40.8%` vs Pass 3, `+89%` vs Pass 2 Champion `50,351 tok/s`) and `Aligned` drifted past `0.001 BPB` at `seed 4831` due to BLAS reduction order and top-2 routing flips.

---

## Native Sparse-MoE CPU Engine — `kora-rs-v27` (Phase 2)

[`kora-rs-v27`](../kora_rs_v27/README.md) ([Phase 2 audit](../kora_rs_v27/audit_kora_rs_v27_phase2.json), [Phase 1 audit](../kora_rs_v27/audit_kora_rs_v27.json)) compiles a `1,515,008`-byte (`1.51 MB`) static Windows executable (`18/18` Rust tests, `cargo fmt`, `clippy -D warnings` PASS) supporting AVX-512F/BW, AVX2/FMA and scalar execution, native ByteLevel BPE (`510/510` exact Hugging Face `0.22.2` match), an OpenAI HTTP/SSE server, and one-proposal `KoraFlash --spec` verification.

- **Ryzen 7 9800X3D (AVX-512, 6 threads, idle preflight <=25% load, 0 decode heap allocations):**
  - `103M` trained (`V27`): `Q4_0` **`4,248.1 tok/s`** B1 (`9,042.5` prefill, `69.95 MiB` RSS), **`4,703.9`** B8, **`5,482.4`** B16, **`5,378.4`** B32; `Q8_0` `1,929.2` B1 / `4,029.9` B32; `BF16` `851.4` B1 / `2,945.5` B32.
  - `510M-A160M` synthetic: `Q4_0` **`2,024.3 tok/s`** B1 (`3,907.8` prefill, `303.68 MiB` RSS), `1,732.6` B8, `1,477.8` B16, `2,075.4` B32; `Q8_0` `759.7` B1 / `1,565.4` B32; `BF16` `309.7` B1 / `830.4` B32.
- **Verified `Kora v3.0-E` `Q4_0` drop-in export:** Because `Kora v3.0-E` adds zero inference state, its trained `seed 4829` checkpoint exports directly to `65,578,368`-byte `Q4_0` `KORA2` (`296` tensors), matching PyTorch `Q4_0` across `64/64` greedy positions (`9.78e-6` max logit diff, `8.05e-6` max prob diff, `0.0` prefill/decode and cross-BOS diffs; see [Wave 14 report section 6.2](kora_v30_wave14_final_report.md#62-verified-v30_e2_e3_e4_e5-q4_0-drop-in-export-kora_rs_v27)).

---

## Wave 14 (`Kora v3.0`) — Two-Seed Proof & Super-Additive Synergy (`kora_v30/`, RX 7900 XTX)

Wave 14 ([`kora_v30/`](../kora_v30/README.md), [complete Wave 14 scientific report](kora_v30_wave14_final_report.md)) tested ten zero-inference-overhead training and iso-budget architectural interventions across `16` full `256 MiB` arms on `seed 4829` ([archive](../benchmarks/kora_v30_wave12_14/w14_256m_s4829_results.json)) and `3` independent replication arms on `seed 9059` ([archive](../benchmarks/kora_v30_wave12_14/w14_256m_s9059_results.json)). All `15` named arms and `CUSTOM:e1+v2+v5` passed `check_v30_cpu.py` (`ALL_PASS=True`, `0%` GPU, `103,823,888` stored / `56,637,968` active / `12,845,056 B` BF16 KV, zero future or cross-BOS leak, zero host syncs in training step AST).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/kora_v30_benchmarks_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/kora_v30_benchmarks_light.svg">
  <img alt="Kora v3.0 two-seed validation across seeds 4829 and 9059, ROCm Pass 4 throughput, and kora-rs-v27 CPU decode speed" src="diagrams/kora_v30_benchmarks_light.svg">
</picture>

- **Two-seed leaderboard:** **`Kora v3.0-E`** (`V30_E2_E3_E4_E5`) lowered two-seed mean Mix BPB from `0.980775` (`V27_Base`: `0.978621` / `0.982929`) to **`0.977255`** (`0.977979` / **`0.976530`**, pooled **`−0.003520 BPB`** `95% CI [−0.004151, −0.002870]`, `p_beat = 1.0000`), winning English `−0.003843` (`190/280`), Cosmopedia `−0.002248` (`171/286`), Code `−0.004466` (`75/108`), OOD Wiki **`−0.008065`** (`114/124` docs = `91.9%`), and Rare **`−0.004989`**, halving cross-seed spread by `2.97×` (`0.004308 -> 0.001449`), eliminating erosion (`+0.00004` / `−0.00001`), and lifting pooled LAMBADA by **`+0.65 pp`** (`356` vs `289` discordant items, exact two-sided McNemar **`p = 0.009304`**). Secondary winner **`V5_BilinearCopyVerify`** achieved strict `PROMOTE` on both seeds individually (`−0.000903` `p = 0.9750` on `4829`; `−0.002234` `p = 1.0000` on `9059`; pooled `−0.001569`), with a modest OOD Wiki trade-off (`+0.001916` pooled, `44/124` wins).
- **Super-additive synergy (`−0.003441 BPB`):** On `seed 4829`, `E3` alone (`+0.000840`), `E5` alone (`+0.001409`), and `V30_E2_E4` (`+0.000550`) summed linearly to `+0.002799`, whereas combining `E2 + E3 + E4 + E5` yielded `−0.000642` (`−0.003441 BPB` synergy) by simultaneously curing `SharedSemBank` collapse (`63.7–63.8` vs `22.4` unique keys), lifting Layer 9 semantic gates `3.40×` (`0.02514 -> 0.08549`) via four-bucket `ZClip-4`, removing `100% -> 0%` Layer 10 `hc[0].w0` saturation via `E5`, and cutting Engram row norms `~10×` via `E4`.
- **Autopsies:** `E1_SIZ_D1` regressed (`+0.000350`, `KILL`) after a sharp step `3221 -> 3758` kink (`+0.00580` probe jump); `V2_StreamMatchedSem` forced noisy gates (`+0.003715`, `KILL`) that masked training harm under post-hoc ablation; and stacking `V5` with `E3` HeadMuon (`V30_E2_E3_E4_E5_V5`, `+0.001464` vs `v3.0-E`, `KILL`) inverted `pointer.v` Head 0 polarity (`v_gate[0] = −0.09180`), isolating `E2 + E4 + E5 + ZClip-4 + V5` (without `pointer.v` HeadMuon) for Wave 15.

---

## Chinchilla-Saturated `1 GiB unique` Tournament (Modal B200, `19.32 tok/active_param`)

To verify whether Wave 14 dynamics (`E1–E5`), iso-budget architectures (`V1–V5`), and `2×` weight-tied core looping (`L1_LoopCore2x`) hold up at true **Chinchilla saturation** rather than undertrained `1.16 tok/active_param`, five matched `direct`-layout arms (`25,427,085` stored / `13,630,605` active parameters, `6.55 MB` BF16 KV, `seed 4829`) ran in parallel on **NVIDIA B200** GPUs across **`263,395,946` unique normalized tokens** (`8,045` steps, zero document repetition; [4-axis scorecards](../benchmarks/kora_v30_wave12_14/scale_arena_u1024m_b200_s4829_scorecards.md), [JSON summary](../benchmarks/kora_v30_wave12_14/scale_arena_u1024m_b200_s4829_summary.json)).

| Arm (`1 GiB unique`, `seed 4829`, B200) | tok/act | Mix BPB ↓ (`Δ` vs Base) | 95% CI (`p_beat`) | `en / cosmo / code` Δ×10⁻⁵ | OOD Wiki ↓ (`wins`) | Rare ↓ | ARC ↑ | Hella ↑ | PIQA ↑ | LAMB ↑ | HE / MBPP BPB ↓ | SWA | Steady tok/s |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| **`V27_Base`** | `19.32` | `0.947311` | baseline | baseline | `1.40339` | `0.65301` | `35.86%` | `26.72%` | `57.24%` | `17.60%` | `0.7881 / 1.1045` | `tri_quad` | `226,456` |
| `V30_E2_E3_E4_E5` | `19.32` | `0.947829` (`+0.00052`) | `[−0.00046, +0.00146]` (`0.149`) | `+161 / −72 / +4` | `1.40392` (`41.9%`) | `0.65557` | `36.83%` | `26.94%` | `56.47%` | `16.57%` | `0.7773 / 1.1051` | `tri_quad` | `208,835` |
| **`V30_E2_E4_E5_ZC4_V5`** | `19.32` | **`0.945677`** (**`−0.00163`**) | **`[−0.00258, −0.00075]` (`1.000`)** | **`−50 / −324 / −174`** | **`1.40005`** (**`75.8%`**) | **`0.65084`** | **`37.58%`** | `26.83%` | **`57.24%`** | **`17.64%`** | **`0.7733 / 1.1038`** | `tri_quad` | `208,860` |
| **`EV_GrandStack`** | `19.32` | **`0.944450`** (**`−0.00286`**) | **`[−0.00386, −0.00181]` (`1.000`)** | **`−191 / −353 / −376`** | `1.40175` (`64.5%`) | `0.65628` | `37.33%` | **`27.02%`** | `56.37%` | `17.08%` | `0.7777 / 1.1113` | `raw` | `200,468` |
| `L1_LoopCore2x` | `23.82` | `0.962462` (`+0.01515`) | `[+0.01401, +0.01628]` (`0.000`) | `+1489 / +1781 / +1244` | `1.42287` (`3.2%`) | `0.66358` | `35.86%` | `26.98%` | `56.53%` | `17.27%` | `0.8023 / 1.1312` | `tri_quad` | `226,895` |

- **Saturated-horizon takeaways:**
  1. **`E3` `pointer.v` HeadMuon hurts on long horizons (`KILL`), while `E2 + E4 + E5 + ZClip-4 + V5` wins all `11/11` metrics:** Removing the `pointer.v` split and adding zero-cost `V5_BilinearCopyVerify` turned `+0.00052` Mix (`p = 0.149`) into **`−0.001633` Mix (`p = 1.000`)**, **`−0.003337` OOD Wiki (`75.8%` doc wins)**, **`−0.002172` Rare**, **`+1.73 pp` ARC-Easy**, **`−0.01486` HumanEval BPB**, and `SemBank` `63.93/64` unique keys (`Head PR 21.28`).
  2. **`EV_GrandStack` (`E1–E5 + V1–V5`) flipped decisively positive at `19.32 tok/active_param`:** Lowest completed Mix BPB (`0.944450`, `−0.002860`, `p = 1.000`, `SemBank 64.00/64`, gate `0.359`), leading all `12/12` probe checkpoints from step `670` to `8,045` even with raw un-averaged weights. Its residual Rare/PIQA/LAMBADA/MBPP dips echo `E3` HeadMuon; a partial follow-up dropping `E1` and `E3` (`V30_VStack_E2_E4_E5_ZC4`) reached `probe = 1.028557` (`−0.00620 BPB` vs `V27_Base` at step `4,022`, ahead of `EV_GrandStack`'s `−0.00479`) before stopping at step `4,500` on the monthly Modal budget cap.
  3. **`L1_LoopCore2x` (`−33.31%` stored) is capacity-bound at saturation (`KILL`):** The gap vs `V27_Base` grew monotonically (`+0.00654 -> +0.01628`, `20–80%` slope `+0.00516`, `50–100%` slope `+0.01300`), while ARC (`35.86%`) and HellaSwag (`26.98%`) held baseline accuracy at 2/3 storage.
- **ROCm Pass 4 live `Kora v3.0-E` qualification (`RX 7900 XTX`, `gfx1100`):** Across `17` sessions (`67` wave32 kernels, `3` timed rounds with active `E2` on all `36` measured steps), `V30_E2_E3_E4_E5` reached **`84,963 tok/s`** Turbo `graph4` (`+30.0%` vs Pass 3 `65,373 tok/s`, `144.58 ms/step`, max graph `43.10 ms < 45 ms`, `8.49 GiB` reserved), **`83,145 tok/s`** Aligned, and **`67,380 tok/s`** Strict `graph8` (`35.20 ms` max graph), with `0` WDDM display resets, `0.0` future/cross-BOS leak across `15/15` probes, and bitwise graph & resume determinism inside Strict mode.

---

## Flagship `510M-A160M` Pretrain & Post-Train Stack (`kora_510m_prod/` & `kora_510m_posttrain/`)

The implemented flagship stack targets single-device `80–192 GiB` Hopper and Blackwell GPUs (`sm_90`, `sm_100`, `sm_120`) and stores `510,419,501` total / `160,064,045` active parameters (`57 MiB` BF16 KV at `4K` context) across 14 layers. Full `10B–45B` pretraining has **not** been executed yet, while Pass 4 + Pass 5c (`Hyper-BF16`) kernels, CUDA Graphs, strict checkpoint resume, and Stages 2–4 post-training have all been qualified live on **NVIDIA H100 80GB** and **NVIDIA B200**:

- [`kora_510m_prod/`](../kora_510m_prod/README_510M.md) passed **`35/35` CPU Stage-0 checks** ([`audit_510m_cpu.json`](../kora_510m_prod/audit_510m_cpu.json), `20/20` Triton kernels audited on CPU tile oracle, `zero_host_sync_ast 28/28`, strict `type(stream) is PackedStream` guard for `WSDStream` compatibility, `--v30-dynamics` defaulting to `E2 + ZClip-4 + E4 + E5` with monolithic `pointer.v` after the `1 GiB unique` Chinchilla finding).
  - **Live NVIDIA H100 80GB (`sm_90`, `accum=2`, CUDA Graphs ON):** **`199.0K / 185.0K / 178.7K tok/s`** (`1K / 2K / 4K`), **`190.5K tok/s`** WSD average (**`3.82×`** vs initial `49.9K`), **`56.78 GiB`** peak VRAM (`58.72 GiB` post-resume, down from `>79.2 GiB` OOM), step-14 loss `11.49684` vs `11.4981`.
  - **Live NVIDIA B200 (`sm_100`, `accum=1`, CUDA Graphs ON):** **`346.2K / 312.5K / 299.7K tok/s`** (`1K / 2K / 4K`), **`326.8K tok/s`** WSD average (**`6.55×`** vs baseline), **`107.98 GiB`** peak VRAM (`−34.0 GiB` vs `141.93 GiB`), step-14 loss `11.49734` (`Δ = 0.00027` vs `11.49761`).
- [`kora_510m_posttrain/`](../kora_510m_posttrain/README_POSTTRAIN.md) passed **`9/9` CPU Stage-0 sections** ([`audit_posttrain_cpu.json`](../kora_510m_posttrain/audit_posttrain_cpu.json)) **and live NVIDIA H100 E2E qualification** ([`audit_510m_posttrain_h100_stage4.json`](../benchmarks/kora_v30_wave12_14/audit_510m_posttrain_h100_stage4.json)): Stage 2 `KoraFlash MTP` init/resume, Stage 3 `SFT` bit-exact resume (`5.78502369` / `5.87122917`), Stage 4 `Dr.GRPO RLVR` with speculative KoraFlash rollouts (`61/96` accepted, **`0 / 7,824` expert flips**, **`5.25e-6` max logp replay error**, **`13.46 GiB` peak VRAM** under automatic IEEE FP32 replay), and Linux `libseccomp2` grading (`5/5 PASS`, including `HumanEval/129`, `MBPP/367`, and `import os` rejection).

---

## Pure-Rust Kora v4.0 → v5.0 Lean-A & Native ROCm/HIP (`kora-rs-burn` + `kora-rs-hip`)

- **Kora v5.0 Iso-Param Lean-A (2-seed 1 GiB unique probe, 19.66M tok/seed, RX 7900 XTX):** combining 3:1 64-channel **Kimi KDA** DeltaNet, **two Shared Global KV banks** (`L3/L7` reused by `L11`, cutting 4K live trunk KV by **82.5%** to `8.41 MiB`), **Zero-Centered RMSNorm**, **iso-parameter FFN reinvestment** (removing `SharedSemBank` and `E2`), and the 2× recurrent core (`12 → 18` effective layers) achieved **`1.25716` Mix BPB** (`s4829 = 1.25642`, `s9059 = 1.25789`; **`−0.00656`** vs v3.0 `1.26371`, **`−0.00237`** vs v4.0 `1.25953`, **`−0.00062`** vs v4.5 Full `1.25778`), **`1.63038` OOD Wiki BPB** (`−0.01519` vs v3.0, `−0.00874` vs v4.5 Full), and **`1.01468` Code BPB** ([v5.0 report](../benchmarks/kora_rs_burn_v50_report/comparison.md)). Opt-in **Ouro** adaptive early-exit (`+513` params) reached `1.25736` Mix BPB, **`1.01163` Code BPB**, and `mean_depth = 1.352` on seed `4829`.
- **Native pure-Rust ROCm/HIP engine ([`kora_rs_hip/`](../kora_rs_hip/README.md)):** zero external Cargo dependencies, 0% Python, direct FFI to ROCm 7.2+ (`amdhip64`, `hiprtc`, `rocblas`), 256-solution `hipBLASLt` GEMM autotuning, `106+` Wave32 `gfx1100` kernels (`0` atomics, `0 B` scratch spills), 4-segment WDDM-safe model `hipGraph` + single optimizer `hipGraph`, exact Burn `commit_load_1d` MoE balancing, and SHA-256 bit-exact `--resume` (verified across 6 continuous vs 3+3 resumed steps on `Arena 25M` + `CorpusV2`).
  - Live RX 7900 XTX real-data steady throughput (**1.80×–2.00×** vs Vulkan Burn): **Arena 25M @ 1K** `80,585 tok/s` (`81.5K` peak, `4.69 GiB`), **Kora-150M @ 4K** (`143.8M / 52.0M`, no grad-ckpt) `41,479 tok/s` (`42.8K` peak, `9.32 GiB`), **Flagship 510M @ 4K** (no grad-ckpt) `18,210 tok/s` (`18.7K` peak, `20.65 GiB`; `12,762 tok/s` in `12.55 GiB` with `--grad-ckpt`).
  - **Kora-150M v5.0 mini-pretrain (`65.54M` real `corpus_v2_32k` tokens, `1,000` steps, `29m 07s`, `9.35 GiB`, `0` overflows):** `val_510m` converged monotonically `2.5196 → 1.0104` Mix BPB (`En 1.2110`, `Cosmo 0.8863`, `Code 0.7981`, `OOD Wiki 1.3500`), confirmed cross-engine by `kora-rs-burn eval-4domain` (`1.0149` Mix, `0.9626` byte-weighted prod BPB, `+0.2208` copy gain Wiki). Diagnostic audit (`kora-rs-burn diagnose`) caught a `±0.5` router-bias clip bottleneck; porting Burn's `commit_load_1d` (`rate = 0.025`, `EMA 0.15`, `[-6, +6]`) immediately gained `−0.0062` Mix BPB across all 4 domains by step 300 (`1.2110 → 1.2048`) and cut starved experts on `L10` from `11/16` to `2/16`.
