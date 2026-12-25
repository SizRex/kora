# Kora v2 Architecture Freeze Specification (`510M-A160M` Sparse MoE + `KoraFlash`)

**Status:** Frozen for next-cycle full pretraining (`1,000 CU` Colab G4 Blackwell budget).
**Naming.** Kora-150M is the released v1. The 510M-A160M shorthand describes the target family. The frozen v2 specification, throughput fixtures and proposed v2.7 transfer have different parameter counts. No full-size pretraining result is claimed.

---

## 1. Executive Decision Summary

Seven waves tested several budgets. This table compares separate G4 experiments on the same packed order of 131,761,154 targets. T0 and E1 both have 60,310,672 active parameters including the draft. Their Mix BPB fell from 1.03772 to 0.93385 (−0.10387, −10.01%). E1 counts 13.36% fewer main matrix + CanonConv FLOPs/token. E4 omits the 3,672,704-parameter draft and has 56,637,968 active parameters.

| Milestone (131.8M targets) | Overall Mix BPB ↓ | Code BPB ↓ | Held-Out Wiki ↓ | Repeat-Rare ↓ | HumanEval / MBPP reference BPB ↓ | ARC-Easy (acc / norm) ↑ |
|---|---:|---:|---:|---:|---|---:|
| Standard Transformer *(Llama/Qwen-style, `138.4M` FLOPs)* | `1.03772` | `0.77776` | `1.53309` | `0.83502` | `0.9132 / 1.2606` | `35.19% / 33.00%` |
| Kora Dense (`mHC2 + Canon + ReLU² + NorMuon + CWD`) | `0.97997` | `0.71362` | `1.43988` | `0.69270` | `0.8147 / 1.1756` | `34.72% / 33.84%` |
| Kora Dense + `DS4.1` Optim + `16 KiB` Online `FastWeight` | `0.95120` | `0.68976` | `1.41333` | `0.65608` | `0.8013 / 1.1424` | `37.79% / 35.14%` |
| Kora Sparse MoE (`107M-A60M`, plain Muon) | `0.96343` | `0.69839` | `1.42570` | `0.68298` | `0.7844 / 1.1599` | `35.82% / 34.34%` |
| **Kora v2 Sparse MoE (`DS4.1 + 50% pRoPE`, Joint MTP)** | **`0.93385`** | **`0.67302`** | `1.40006` | **`0.64823`** | **`0.7673` / `1.1180`** | `36.41% / 33.75%` |
| **Kora v2 Sparse MoE (`DS4.1 + 50% pRoPE`, No Joint MTP)** | **`0.93498`** | `0.67673` | **`1.39877`** | `0.65063` | `0.7962 /` **`1.1058`** | **`39.81% / 36.49%`** |

### Key Freeze Verdicts

1. **PROMOTE — `510M-A160M` Sparse `ReLU²` MoE (`F.grouped_mm`, Loss-Free EMA Bias Balancing):**
   - Across separate 512 MiB runs, sparse [E1](../benchmarks/kora_v2_freeze_512/summary.json) minus dense [D2](../benchmarks/kora_v2_frontier_512/summary.json) was **−0.01906** Mix BPB at 119,924,866 main matrix + CanonConv FLOPs/token for both. E1 minus dense D4 was **−0.01735**. D4 adds 114,688 for FastWeight (120,039,554 total). The [within-wave M1 vs M0 test](../benchmarks/kora_moe_512/bootstrap.json) gives −0.02616. E1 recorded zero dead experts and zero dropped assignments in this small arena.
   - **G4 proxy preflights** at 131,072 positions per update gave 109,887 and 122,088 positions/s at B16×A2 vs 79,863 at B4×A8 for the 238.61M no-draft dense fixture (label `Dense_248M_4K_NoMTP`). Those best tested settings differ by +37.6% and +52.9%. With the same B4×A8 setting, [the sparse proxies](../benchmarks/kora_v2_preflight/g4_v3_preflight_results.json) reached 104,834 and 112,523 (+31.27%, +40.90%).
2. **Optimizer and 50% partial RoPE**
   - The paired contrast is **E1 minus E0, both sparse MoE**. Per-expert and head-wise NorMuon with cautious weight decay, calibrated Sinkhorn-balanced momentum and partial RoPE together gave −0.04133 Mix BPB at 65.83M targets and −0.02958 [−0.03103, −0.02833] at 131.76M. This combination leaves the parameter count unchanged. Inference latency was not measured here.
3. **PROMOTE — Drop Joint MTP Pretraining in Favor of Post-Pretrain `KoraFlash`:**
   - At 131.8M targets, E4 without joint MTP trailed E1 by 0.00113 Mix BPB (0.00312 at the smaller budget). E4 improved Wiki, Wiki Rare, MBPP reference BPB and ARC-Easy raw. [Interpolated at equal elapsed time](../benchmarks/kora_v2_freeze_512/wall_clock.json) of 995.8672 s, probe Mix was 0.94433 vs 0.94704 (Δ −0.00271) and Wiki was 1.40555 vs 1.41663 (Δ −0.01108).
   - Removing joint MTP raised throughput in the G4 B16×A2 proxy by 11.7% to 12.8%. Even after reserving 30 CU for the proposed 6.89M KoraFlash drafter, this projects an extra 1.68B to 2.10B positions.
4. **CONDITIONAL — `Global 4K` Default vs `3:1 SWA-1024` Day-1 Gate:**
   - At `1K` context (`W = 256`), `3:1 SWA` cut KV cache by **`50.94%`** (`13.25 → 6.50 MiB`) and hit the highest `LAMBADA` (`17.10%`), but cost `+0.00413 Mix` / `+0.01428 Wiki` because a 256-token window truncates multi-paragraph documents.
   - The 4K proxy with a 1,024-token local window reached 122,088 vs 109,887 positions/s for global attention. Its nominal BF16 main KV falls from 56 to 26 MiB. The projections below assume those rates persist.
   - **Freeze Policy:** Default to **`Global 4K`** (`23.49B` tokens, zero SWA risk) unless a `2 CU` Day-1 `4K`-context smoke screen confirms `3:1 SWA-1024` stays within `≤ +0.0015 Mix` on real 4K documents.
5. **KEEP-AS-IS — `DepthRoute` and `ConfidenceGuard` During Pretraining:**
   - Both remain unchanged during pretraining (`Block AttnRes` replacement killed; raw guard/entropy RL rewards killed). After pretraining, `KoraFlash` reads 5 existing `DepthRoute` checkpoints read-only (`0` extra pretrain params).
6. **TRACK-SPECIFIC — `16 KiB` Online `FastWeight SharedSemBank` (`D4` / `E2`):**
   - Dense D4 improved 11 selected metrics over D2 at 131.8M targets. The retrospective set comprises Mix, Code, Wiki, Wiki Rare, Mix Repeat-Rare, HumanEval and MBPP reference BPB, ARC raw, HellaSwag norm, PIQA raw and LAMBADA exact. HellaSwag raw instead fell 0.21908 percentage points while normalized accuracy gained 0.07967.
   - **Held out of `Kora v2` MoE pretraining:** On `107M-A60M` MoE (`E2` vs `E1`), `FastWeight`'s regression shrank `3.3×` from `256 → 512 MiB` (`+0.00567 → +0.00171`) and led on ARC (`37.25%`) and HellaSwag (`28.55%`), but still trailed pure `E1` on Mix (`+0.00171`, CI `[+0.00086, +0.00260]`) and Code (`+0.00455`). Held out of v2 MoE pretraining to keep the frozen trunk maximally clean and fast.
7. **DROPPED:** `Single-Pass mHC4` (`D3`, `+0.00509` worse & `35%` slower), `ContextEngram` (`C3`, `+0.00260`), `Block AttnRes`, `Dense Looped Core`, and `Qwen3-32B` off-policy teacher distillation.

---

## 2. Frozen Production Geometry (`Kora v2 — 510M-A160M`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/kora_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/kora_architecture_light.svg">
  <img alt="The frozen Kora v2 architecture: 510M-A160M sparse ReLU-squared MoE with Tri-Memory, DepthRoute and KoraFlash" src="diagrams/kora_architecture_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="diagrams/kora_block_anatomy_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="diagrams/kora_block_anatomy_light.svg">
  <img alt="Inside one decoder layer: a standard Transformer block vs a frozen Kora v2 sparse MoE block" src="diagrams/kora_block_anatomy_light.svg">
</picture>

| Component | Frozen `Kora v2` Specification |
|---|---|
| **Depth & Width** | `14` decoder layers, `d = 768`, `GQA 12 Q / 4 KV` heads (`head_dim = 64`), `C = 4,096` pretrain (`8,192` extended) |
| **Tokenizer & Head** | `32,768` English/Python/Math byte-level BPE (tied input embedding & LM head) |
| **Positional Encoding** | **`50% Partial RoPE`** (`base = 500,000`, rotate dims `0..31`, pass dims `32..63` position-free) |
| **Residual Topology** | **`mHC2`** (exact 2-stream doubly-stochastic hyper-connections, spectral norm `≤ 1.0`) + BOS-aware **`CanonConv (k = 4)`** before attention & FFN |
| **Attention** | RMS `QK-Norm` + **Head-Wise Output Gate** (`sigmoid(W_g z)`) + FlexAttention (`Global 4K` default; `3:1 SWA-1024` Day-1 gated option with global layers `L3, L7, L11, L13`) |
| **FFN / MoE** | **`ReLU²`** (`relu(x)^2`) everywhere: `L0–L1` dense (`d_ff = 3,168`); `L2–L13` **`1` shared expert (`1,440`) + `top-2 of 24` routed experts (`864`)**, native Blackwell `F.grouped_mm`, loss-free EMA bias balancing (`0` aux loss) |
| **Tri-Memory Stack** | **Static Engram** (`262,144×64` @ `L1`, `131,072×64` @ `L10`), **`SharedSemBank` (`Latin-Square XOR`, `4×128×128×128`)** @ `L3, L7, L10`, **`CopyDoc` + `Witness` + Detached `ConfidenceGuard`** (global document pointer), **`DepthRoute`** (stride `3`, 5 checkpoints `L0, L3, L6, L9, L12`) |
| **Parameter budget** | KoraFlash no-MTP template 502,027,802 stored / 151,672,346 active. Allow one extra width-768 BOS row in the benchmark model class. |
| **Projected resident weights** | Smaller second table, no draft. BF16 958.87 MiB, Q8 484.68 MiB, Q4_0 271.58 MiB. Add 6.62 MiB Q8 or 3.73 MiB Q4_0 for one KoraFlash layer. |
| **KV Cache (`4K` / `8K`, BF16)** | `Global 4K`: `56 + 1 MiB` (`CopyDoc`) · `3:1 SWA-1024`: **`26 + 1 MiB`** (`4K`), **`42 + 2 MiB`** (`8K`) |

**Keep the profiles separate.** The [Blackwell Pass 2 fixture](../benchmarks/kora_v25_dream/blackwell_pass2_astra.json) counts 510,417,178 stored / 160,061,722 active, uses 14 layers, gated 576-wide experts, two 262,144-row tables, F0 flags and ordinary CopyDoc. With a 131,072-row second table the same class counts 502,028,570 / 151,673,114 (8,388,608 fewer). Its BOS row explains the 768 difference from the [KoraFlash template](kora_v2_koraflash_spec.md). The separate no-MTP B4 preflight reported 501.78M / 151.42M. An integrated v2.7 transfer with SkipHash, DualCopyDoc, DepthBackout and D1 on 32,768 vocabulary rows still requires a census, parity tests and training.

---

## 3. G4 Blackwell proxy throughput and the 1,000 CU plan

[Measured matrix](../benchmarks/kora_v2_preflight/g4_v2_matrix_results.json) on an RTX PRO 6000 Blackwell Server Edition at 4K, 131,072 positions/update, B16×A2. This proxy uses a reduced copy score `(cq*ck).mean()` and lacks FP32 master weights. The [shape preflight](../benchmarks/kora_v2_preflight/bench_v3_shapes.py) and [tuning sweep](../benchmarks/kora_v2_preflight/tune_v3_throughput.py) are separate scripts. The sweep uses random IDs, reduced mHC and no full Witness path.

| Configuration (4K, B16×A2 proxy) | Fwd+Bwd | Optim | Total Step | Throughput | Peak reserved | Projected positions (797 CU no MTP / 827 CU joint) |
|---|---:|---:|---:|---:|---:|---:|
| `Global 4K + Joint MTP` | `1,231.3 ms` | `101.4 ms` | `1,332.8 ms` | `98,345 tok/s` | `61.3 GiB` | `21.81B` (`827 CU`) |
| **`Global 4K + No-MTP` *(Default)*** | `1,092.5 ms` | `100.3 ms` | `1,192.8 ms` | **`109,887 tok/s`** | `54.7 GiB` | **`23.49B`** (`797 CU` + `30 CU` `KoraFlash`) |
| `3:1 SWA-1024 + Joint MTP` | `1,110.1 ms` | `101.3 ms` | `1,211.5 ms` | `108,190 tok/s` | `61.3 GiB` | `23.99B` (`827 CU`) |
| **`3:1 SWA-1024 + No-MTP` *(Day-1 Gated)*** | `973.4 ms` | `100.2 ms` | `1,073.6 ms` | **`122,088 tok/s`** | `54.5 GiB` | **`26.09B`** (`797 CU` + `30 CU` `KoraFlash`) |
| `1:1 SWA-1024 + Joint MTP` | `1,145.9 ms` | `101.4 ms` | `1,247.3 ms` | `105,082 tok/s` | `61.2 GiB` | `23.31B` (`827 CU`) |

The matrix uses `positions = rate × cu_budget × 3600 × 0.92 / 12.35`. [The B4 preflight](../benchmarks/kora_v2_preflight/g4_v3_preflight_results.json) uses 797.45 or 827.45 CU. In the [five-cell tuning sweep](../benchmarks/kora_v2_preflight/g4_v3_tune_results.json), the historical field `proj_B_797CU` actually uses **797.45 CU**. At 797 CU exactly the five values in file order would be 25.60, 29.19, 29.91, 26.83 and 27.53B. The [45–47B scenario](blackwell_510m_compute_multipliers.md) assumes 213,177 positions/s, context changes and FP8 at 797.45–827.45 CU. It is a forecast. A different [4K Pass 2 fixture](../benchmarks/kora_v25_dream/blackwell_pass2_astra.json) measured 75,774 positions/s over eight steps.

### `1,000 CU` End-to-End Allocation (`12.35 CU/h`, `92%` productive time)

| Stage | Budget (CU) | Purpose |
|---|---:|---|
| 1. Day-1 `4K` SWA-1024 Gate & Checkpoint Preflight | `3 CU` | Verify `3:1 SWA-1024` vs `Global 4K` on 4K docs + Drive checkpoint resume |
| 2. Main Pretraining (`WSD`: 5% Warmup, 75% Stable, 10% Decay) | `~717 CU` | Core English, Code, Math, Cosmopedia streaming corpus |
| 3. High-Quality Annealing (`WSD` Final 10%) | `~80 CU` | Curated Python, verifiable Math, textbooks, long-document QA |
| 4. Post-Pretrain **`KoraFlash`** (`6.89M` Block-Diffusion Sidecar) | `≤ 30 CU` | Frozen-target 5-tap `DepthRoute` drafter + survival scheduler ([full spec](kora_v2_koraflash_spec.md)) |
| 5. Natural Instruction SFT + Evaluation | `~35 CU` | Clean multi-turn instruction/code/math SFT, `libseccomp2` benchmark suite |
| 6. **`CISPO`** Verifiable RLVR (Python + Math) | `~50 CU` | Pure external-verifier RL (`CISPO` upper clip `1.28`, zero `Qwen` distillation) |
| 7. Buffer / 8K extension / export | ~85 CU | [8K SWA-1024 B8×A2 tuning proxy](../benchmarks/kora_v2_preflight/g4_v3_tune_results.json) at 128,816 positions/s. Plan KORA2 export and audit. |
| **Total** | **1,000 CU** | Projected 23.5B–26.1B pretraining positions plus SFT, RLVR and KoraFlash |

---

## 4. Serving Roadmap (`KORA2` in `kora-rs`)

The [`KoraFlash` specification](kora_v2_koraflash_spec.md) defines the `KORA2` binary format, transactional prefix-commit/rollback engine, and roofline targets for `Kora v2` (`510M-A160M`, `T = 2,048` prior tokens, `B = 1` steady decode):

| Hardware / Format | Ordinary (`k = 1`) | With `KoraFlash` (Conservative / Optimistic) | Resident Size |
|---|---:|---:|---:|
| **AMD RX 7900 XTX (`Vulkan Q8`)** | `925 / 1,124 tok/s` | **`1,717 – 3,183 tok/s`** (`k = 6`, nominal `2,273 tok/s`) | `491.3 MiB` |
| **AMD RX 7900 XTX (`Vulkan Q4_0`)** | `1,020 / 1,232 tok/s` | **`1,918 – 3,597 tok/s`** (`k = 6`, up to `3,680` @ `k = 8`) | `275.3 MiB` |
| **Ryzen 7 9800X3D (`CPU Q4_0`, 8T)** | `388 / 483 tok/s` | **`480 – 731 tok/s`** (`k = 2` CPU compute sweet spot) | `275.3 MiB` |
| **Colab G4 Blackwell (`CUDA Q8`)** | `1,343 / 2,243 tok/s` | **`2,680 – 5,913 tok/s`** (`k = 6`, up to `6,079` @ `k = 8`) | `491.3 MiB` |

*All `KoraFlash` decode rates are conditional roofline projections pending trained `Kora v2` weights and `KORA2` kernel implementation.*
