# Kora v2.5 (510M-A160M) Compute & Quality-per-CU Multiplier Playbook for Colab G4 Blackwell (96 GiB)

**Status:** Read-only quantitative design & systems engineering playbook (0% GPU, 0 CU spent).  
**Date:** 2026-12-25  
**Target Hardware:** Single-GPU Google Colab G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120`, 96 GiB GDDR7 / ~95.0 GiB usable, 1,597 GB/s memory bandwidth, `12.35 CU/hr` -> `80.97 hours` = `291,498 s` per `1,000 CU`).  
**Target Model:** `Kora v2.5` (`510M-A160M` Sparse `ReLU^2` MoE, No-MTP pretraining, `14L`, `d=768`, `12/4 GQA`, `d_head=64`, `V=32,768`, Global `4K` with `50%` partial RoPE `base=500,000`, `mHC2`, `CanonConv(4)`, `DepthRoute`, `Static Engram`, `SharedSemBank` LatinXOR, `CopyDoc + Witness + ConfidenceGuard`, `NorMuon + CWD + H1-H5` optimizer stack).

---

## 0. Executive Summary & Shape Contract Reconciliation

At `12.35 CU/hr` and `92%` net training duty cycle (accounting for `torch.compile`, checkpoint I/O, validation probes, and shard transitions), the frozen pretraining allocation of `797.45 CU` yields `213,859` net GPU-seconds (`59.41` net hours). On the measured G4 Blackwell `Global4K_NoMTP_B16xA2` baseline (`109,887 tok/s`, `1,192.8 ms/step`), that budget buys only **`23.50B` tokens** (`~179,225` updates at `131,072 tok/step`), or `~22.5B` once real `O(T^2)` `CopyDoc + Witness` HBM traffic is included instead of the preflight proxy.

Composing **four orthogonal systems and curriculum multipliers** on top of Pass-1 (`FastMuon` + `FastFullCE`, already measured at `+22.24%` on `103M B12x1024`) and Pass-2 Blackwell Turbo (consolidated `NorMuon`, CUDA Graphs, Triton `mHC2`/`Canon`/`FlashCopyDoc`, native `sm_120` FP8) nearly **doubles pretraining token volume per CU** (`23.50B -> 45.59B` at `797.45 CU`, or `47.30B` at `827.45 CU`) while simultaneously compounding BPB and downstream capability per token via the zero-inference-cost `H1-H5` stack:

| Stack Tier | Core Accelerations | Harmonic Rate (`tok/s`) | Pretrain Tokens (`797.45 CU` / `827.45 CU`) | Token Multiplier vs Baseline | Net Projected Mix BPB Advantage |
|---|---|---:|---:|---:|---|
| **0. Frozen Baseline (`Global 4K`)** | `E4_MoE_NoMTP`, eager `NorMuon`, chunked CE (`1024`), eager `CopyDoc` | `109,887` *(105.3K w/ full eager CopyDoc)* | `23.50B` / `24.38B` | `1.00x` | Reference |
| **1. Pass-2 Turbo Exact-BF16 (`Pure 4K`)** | `FastOptim` + consolidated `NorMuon`, `FastFullCE`, CUDA Graphs, Triton `mHC2`/`Canon`/`FlashCopyDoc` | `146,367` | `31.30B` / `32.48B` | `1.33x` | `-0.004` to `-0.006` *(token scale)* + `H_Stack` |
| **2. Pass-2 Turbo Exact-BF16 (`50/30/20` `1K->2K->4K`)** | Tier 1 + progressive `1K -> 2K -> 4K` context curriculum + `FFD` bin packing | **`168,831`** | **`36.11B` / `37.46B`** | **`1.54x`** | `-0.006` to `-0.009` *(token scale)* + `H_Stack` |
| **3. Pass-2 Turbo + Trunk FP8 (`50/30/20` WSD)** | Tier 2 + `torchao` FP8 on `layers.*.q/kv/out/up/down` (`85%` FP8 -> `15%` BF16 cooldown) | `195,344` | `41.78B` / `43.35B` | `1.78x` | `-0.008` to `-0.012` *(token scale)* + `H_Stack` |
| **4. Pass-2 Turbo + Full FP8 (`50/30/20` WSD)** | Tier 3 + FP8 `F.grouped_mm` on routed MoE `experts.{up,down}` (`85%` FP8 -> `15%` BF16) | **`213,177`** *(`~245K` @ 1K FP8)* | **`45.59B` / `47.30B`** | **`1.94x`** *(`2.01x` @ 827 CU)* | **`-0.010` to `-0.013`** *(token scale)* + **`H_Stack` (`-0.008..-0.020`)** |

### Architecture & `ReLU^2` Width Reconciliation

To prevent parameter mismatches across historical documents (`docs/kora_v23_and_v3_blueprint.md`, `docs/kora_v25_challengers_design.md`, `kora_v3_preflight/tune_v3_throughput.py`), note the `1.5x` width conversion between 3-matrix SwiGLU and 2-matrix `ReLU^2`:

| Component | Original SwiGLU Equivalent | Production `ReLU^2` Contract (`No-MTP`) | Exact Count |
|---|---|---|---:|
| Dense FFN (`L0..L1`) | `w = 2,112` | `w = 3,168` (`2` matrices/layer) | `9,732,096` |
| MoE Shared FFN (`L2..L13`) | `s = 960` | `s = 1,440` (`2` matrices/layer) | `26,542,080` |
| MoE Routed (`24` experts, `top-2`) | `24 x 576 top-2` | **`24 x 864 top-2`** (`2 * 864 = 1,728` active) | `382,205,952` (`31.85M` active) |
| `G1` Granularity Upgrade (`36` exp, `top-3`) | `36 x 384 top-3` | **`36 x 576 top-3`** (`3 * 576 = 1,728` active, `-24` shared at 3 sites) | `382,205,952` (`31.85M` active) |
| Total Stored / Active (`No-MTP`) | `~502M / ~152M` | **`502,027,802` / `151,672,346`** *(with 7.62M MTP: `509.65M / 159.29M`)* | `100%` iso-cost |

*(By contrast, literal `24x576` in 2-matrix `ReLU^2` would yield only `372.9M–385.2M` stored params. All calculations below use the verified `502.03M / 151.67M` No-MTP `ReLU^2` contract from `kora_v3_preflight/g4_v2_matrix_results.json` and `docs/kora_v2_koraflash_spec.md`.)*

---

## 1. Progressive Context-Length Curriculum (`1K -> 2K -> 4K` vs Pure `4K`)

### 1.1 Exact FLOPs & HBM Traffic Breakdown (`T = 1024, 2048, 4096`)

For `510M-A160M` (`14L, d=768, 12/4 GQA, d_head=64, V=32,768`, No-MTP) at constant global batch **`131,072` tokens/step**:
- **Static `O(T)` model work (`T`-invariant per token):**
  - Forward matrix MACs: `118.13M MACs/tok` = **`236.26M` fwd FLOPs/tok** (plus `0.34M` Canon stencil equiv).
  - Standard training matrix FLOPs (`3x` fwd+bwd + `1x` checkpointed LM-head recompute `2*d*V = 50.33M`): **`759.11M` FLOPs/tok**.
  - With **`T2 FastFullCE` / Triton Linear-CE** (eliminating LM-head recomputation): **`708.79M` FLOPs/tok** (`-6.6%` static compute).
- **GQA Attention (`14L, 12/4 GQA`) `O(T^2)` Scaling:**
  - Causal Flash/FlexAttention performs `2 * L * d * T = 21,504 * T` fwd FLOPs/tok and `3.5x` fwd (`75,264 * T`) total training FLOPs/tok (recomputing `QK^T` in backward).
  - Under **real packed documents** (measured directly on `local_cache_v7`, `bytejepa-frontier-1`, `65.83M` tokens), `FlexAttention` `128x128` block-sparse skipping retains `84.61%` (`1K`), `67.25%` (`2K`), and `49.16%` (`4K`) of causal blocks.
- **`CopyDoc + Witness` (`O(T^2)`) Compute vs. HBM Trap:**
  - Matmul FLOPs (`q@k^T + att@v`, `d_k=d_v=64`) are negligible (`0.39M -> 1.57M` FLOPs/tok), **but eager `CopyDoc + Witness`** (`v11_core.py`) materializes `10+` un-fused `[B, T, T]` FP32/bool tensors (`allowed`, `legal`, `same`, `two`, `score`, `raw`, `diagonal`, `ratio`, `local`, `att`, `target_mass` + backward adjoints), driving **`~96 * T` bytes/tok** of HBM traffic (**`51.5 GB/step` at `4K`**!).
  - **Triton `FlashCopyDoc`** (tiled SRAM online softmax + fused diagonal Witness + `64x64` document-block skip) slashes CopyDoc HBM traffic by **`~16x–22x`**!

| Metric per Token / Step (`131,072` tok/step) | `T = 1024` (`B_tot=128`) | `T = 2048` (`B_tot=64`) | `T = 4096` (`B_tot=32`) | Ratio `4K / 1K` |
|---|---:|---:|---:|---:|
| Static Training FLOPs/tok (`FastCE` / ckpt CE) | `708.8M` / `759.1M` | `708.8M` / `759.1M` | `708.8M` / `759.1M` | `1.00x` |
| GQA Causal Attn Train FLOPs/tok (`100%` single-doc) | `77.1M` (`9.8%` of FastCE total) | `154.1M` (`17.8%`) | **`308.3M` (`30.3%`)** | `4.00x` |
| GQA Packed Flex Attn FLOPs/tok (`bytejepa-frontier-1`) | `65.2M` (`84.6%` blocks) | `103.7M` (`67.3%` blocks) | `151.6M` (`49.2%` blocks) | `2.32x` |
| GQA Flash/Flex HBM Traffic (`KiB/tok` / `GB/step`) | `196 KiB` / `25.7 GB` | `392 KiB` / `51.4 GB` | `784 KiB` / `102.8 GB` | `4.00x` |
| `CopyDoc + Witness` Matmul Train FLOPs/tok | `0.39M` | `0.79M` | `1.57M` | `4.00x` |
| **Eager `CopyDoc` HBM Traffic (`KiB/tok` / `GB/step`)** | `96.0 KiB` / `12.9 GB` | `192.0 KiB` / `25.8 GB` | **`384.0 KiB` / `51.5 GB`** | **`4.00x`** |
| **Triton `FlashCopyDoc` HBM (`KiB/tok` / `GB/step`)** | `10.2 KiB` / `1.4 GB` | `16.1 KiB` / `2.2 GB` | **`23.6 KiB` / `3.2 GB`** | `2.31x` |

### 1.2 Measured Blackwell Step Decomposition & Curriculum Speedup (`50/30/20` vs `40/30/30` vs Pure `4K`)

Anchoring directly to `g4_v2_matrix_results.json` (`Global4K_NoMTP_B16xA2`: `fb=1,092.5 ms`, `opt=100.3 ms`, `tot=1,192.8 ms` -> `109,887 tok/s`; `SWA3to1_NoMTP_B16xA2`: `fb=973.4 ms`, isolating `119.1 ms` saved on `10` layers at `W=1024`, i.e., `21.17 ms/layer` = `~296 ms` single-doc `4K` GQA attention) and `blackwell_turbo_bench.json` (`T1 FastOptim`: `2.15x` optimizer speedup):

| Step Component (`131,072` tok/step, `ms`) | Baseline `4K` | Pass-2 BF16 `1K` | Pass-2 BF16 `2K` | Pass-2 BF16 `4K` | Pass-2 Full FP8 `1K` | Pass-2 Full FP8 `2K` | Pass-2 Full FP8 `4K` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trunk + MoE GEMMs (`q/kv/out/up/down/exp`) | `566.0` | `535.0` | `535.0` | `540.0` | `345.0` | `345.0` | `350.0` |
| `14L` Global FlexAttention (packed/causal mix) | `296.0` *(195 packed)* | `58.0` | `112.0` | `215.0` | `58.0` | `112.0` | `215.0` |
| `mHC2 + Canon + RMSNorm` epilogues (Triton fused) | `135.0` | `40.0` | `42.0` | `45.0` | `40.0` | `42.0` | `45.0` |
| LM Head + CE (`1024` ckpt -> `FastFullCE/CutCE`) | `92.0` | `44.0` | `44.0` | `44.0` | `44.0` | `44.0` | `44.0` |
| `CopyDoc + Witness` (proxy `4` / eager `56` -> `Flash`) | `4.0` *(eager `56`)* | `1.5` | `3.0` | `5.0` | `1.5` | `3.0` | `5.0` |
| `NorMuon + CWD + Sinkhorn + AdamW` (`T1` fused) | `100.3` | `46.5` | `46.5` | `46.5` | `46.5` | `46.5` | `46.5` |
| **Total Step Time (`ms`)** | **`1,192.8`** *(`1,245` real)* | **`725.0`** | **`782.5`** | **`895.5`** | **`535.0`** | **`592.5`** | **`705.5`** |
| **Steady Throughput (`tok/s`)** | **`109,887`** | **`180,789`** | **`167,504`** | **`146,367`** | **`244,994`** | **`221,219`** | **`185,786`** |

Using the **harmonic mean** `R_harm = 1 / sum(w_i / R_i)` across exact token shares (with FP8 runs automatically switching to Exact-BF16 during the final `15%` WSD cooldown at `T=4096`):

| Curriculum Schedule (`1K / 2K / 4K`) | Exact-BF16 Harmonic `tok/s` | Extra B Tokens (`797.45 CU`) vs Pure `4K` | Turbo + FP8 (Trunk-Only, WSD) `tok/s` | Turbo + Full FP8 (WSD `85/15`) `tok/s` | Full FP8 Tokens (`797.45` / `827.45 CU`) | Extra B Tokens vs FP8 Pure `4K` |
|---|---:|---:|---:|---:|---:|---:|
| **Pure `4K` (`0 / 0 / 100`)** | `146,367` | `31.30B` (`+0.00B`) | `165,899` (`35.48B`) | `178,572` | `38.19B` / `39.63B` | `+0.00B` |
| **`40% / 30% / 30%` (`40/30/30`)** | `165,203` (`+12.9%`) | **`35.33B` (`+4.03B`)** | `190,503` (`40.74B`) | `207,425` (`+16.2%`) | `44.36B` / `46.03B` | **`+6.17B` / `+6.40B`** |
| **`50% / 30% / 20%` (`50/30/20`)** | **`168,831` (`+15.3%`)** | **`36.11B` (`+4.81B`)** | **`195,344` (`41.78B`)** | **`213,177` (`+19.4%`)** | **`45.59B` / `47.30B`** | **`+7.40B` / `+7.67B`** |

*Note on `G1 36x576 top-3`:* Because `G1` cuts `NorMuon polar5` FLOPs by `-25.8%` (`9.40 -> 6.98 TFLOP/update`), optimizer time drops a further `~10 ms` (`46.5 -> ~36.5 ms`), nudging `50/30/20` Full FP8 harmonic throughput from `213.2K` to **`~217.5K tok/s` (`46.5B` tokens @ `797.45 CU`)**.

### 1.3 Preserving `50% pRoPE`, Global Batch `131,072`, & `CopyDoc` Long-Context Adaptation

1. **Exact `131,072` Global Batch Invariance:**
   - Phase 1 (`1K`): `B=64, A=2` (zero SAC) or `B=128, A=1` (FP8 activation caching) -> `131,072 tok/step`.
   - Phase 2 (`2K`): `B=32, A=2` (zero SAC) or `B=64, A=1` (FP8 activation caching) -> `131,072 tok/step`.
   - Phase 3 (`4K`): `B=16, A=2` (zero SAC) or `B=32, A=1` (FP8 activation caching) -> `131,072 tok/step`.
   - Optimization dynamics (`NorMuon` batch SNR, `Sinkhorn` active row count, `SemBank`/`MoE` EMA bias updates) see identical `131,072` targets/step across all three phases.
2. **Why `50% pRoPE (base = 500,000)` Transfers Cleanly `1K -> 2K -> 4K`:**
   - Of `d_head = 64`, channels `16..31` and `48..63` (`32` dims) are pure NoPE (zero rotary decay -> instant zero-shot generalization from `1K` to `4K`).
   - Across the `16` rotated pairs (`j=0..15`, `base=500,000`), high-frequency pairs `j=0..7` (`wavelength <= 1,800` tokens) saturate in Phase 1 (`1K`), `j=8` (`wavelength = 4,443` tokens, phase `1.45 rad` @ `1K`, `5.79 rad` @ `4K`) calibrates in Phase 2 (`2K`), and ultra-low frequencies `j=9..15` (`wavelength 10.6K..1.38M`) smoothly calibrate across Phases 2 & 3 (`~22.8B` combined `2K+4K` tokens under `50/30/20`, including `9.1B` tokens at full `4K` — far exceeding the `2B–5B` context-extension window typical of frontier LLMs).
   - **Rule:** Keep `base = 500,000` constant across all phases; insert a `1%` linear LR micro-ramp (`~1,500` steps) or zero-reset only at phase boundaries while preserving WSD plateau state (`stage='A'`).
3. **How `CopyDoc + Witness` Adapts from `1K` to `4K`:**
   - When sequence length expands `1K -> 4K`, `CopyDoc`'s softmax denominator grows by `+ln(4) = +1.386` nats of background keys, and `Witness`'s `ratio = n * diagonal` (`n = legal.sum(-1) - 1`) scales upward by `4x` (`+1.39` log-units before the `clamp(max=3.0)` cap), while rare identifiers repeat `3x–6x` more often inside a single `4K` document.
   - **Recommended Policy (`40/30/30` if max 4K CopyDoc sharpness is prioritized; `50/30/20` if max token count is prioritized):**
     - **Never freeze `CopyDoc` or `ConfidenceGuard`** before Phase 3 (`4K`), and **run the entire `15%` WSD cooldown (`~6.8B` tokens) exclusively at `T = 4096`** (`20%` `4K` gives `5%` plateau settling at `4K` + `15%` cooldown at `4K`; `30%` `4K` gives `15%` plateau + `15%` cooldown).
     - Under `N4_DualCopyDoc`, bounded log-distance recency `rec_m = 2.0 * tanh(...)` (`log1p(dist)` shifts from `[0, 6.93]` at `1K` to `[0, 8.32]` at `4K`) lets Head 0 learn sharp local recency while Head 1 learns flat long-range entity copying across `4,096` tokens without overflowing logits.
     - Keep `H3_RegAnneal` (`pointer_dropout 0.10 -> 0.00`, `base_anchor 0.08 -> 0.01`) strictly inside the final `15%` `4K` WSD cooldown so `CopyDoc.gate` and `ConfidenceGuard` calibrate to exact `4K` distractor entropy.

---

## 2. `96 GiB` Blackwell Microbatch, Grad-Accum & Selective Checkpointing Sweet Spot

### 2.1 Exact Persistent & Activation VRAM Model (`510M-A160M`)

From direct regression on the measured G4 preflight points (`g4_v3_preflight_results.json` & `g4_v3_tune_results.json`: `19.03 GiB` @ `16K`, `29.50 GiB` @ `32K`, `54.18 GiB` @ `64K`), un-checkpointed trunk+MoE+FlexAttention activations scale at **`0.732 GiB` per `1,024` tokens/microbatch** (`~750 KiB/tok`) in BF16. Adding production FP32 masters/states and real `CopyDoc` yields:

1. **Static Persistent Floor (`502.03M` total params):**
   - FP32 master weights (`1.87 GiB`) + FP32 gradients (`1.87 GiB`) + `NorMuon` FP32 momentum (`442.6M * 4B = 1.65 GiB`, plus `0.002 GiB` `row_ema`) + `Sinkhorn` FP32 momentum (`50.33M * 4B = 0.19 GiB`) + `AdamW` `m,v` (`9.08M * 8B = 0.07 GiB`) = **`5.65 GiB` steady**.
   - During the final `15%` WSD cooldown with **`H4_ZeroFloorTailEMA`** (FP32 shadow weights on GPU): `+1.87 GiB` -> **`7.52 GiB` cooldown static floor**. *(If VRAM is tight, CPU pinned offload reduces this `+1.87 GiB` to `0 B`.)*
2. **VRAM Savings from `FastFullCE` / CutCE & `FlashCopyDoc`:**
   - **Eager `CopyDoc + Witness`:** Saves `~6` `[B, T, T]` FP32/bool intermediates (`~24 * B * T^2` bytes): **`+6.0 GiB` at `B16 @ 4K`**, **`+12.0 GiB` at `B32 @ 4K`** (plus `~2–3 GiB` transient scratch).
   - **Triton `FlashCopyDoc`:** Eliminates all `[B, T, T]` activation storage -> **`0.03 GiB`** (`-6.0 GiB` @ `B16 4K`, `-12.0 GiB` @ `B32 4K`).
   - **LM Head + Cross-Entropy:** Full un-checkpointed `[65536, 32768]` FP32 logits would cost `8.00 GiB` (`16.0 GiB` at `131K` tokens). Using **`FastFullCE` (`ce_large_chunk = 8192`)** caps CE logit memory at **`1.00 GiB`** (`+0.87 GiB` over `chunk=1024`, cutting recomputation tiles `8x`), or **Triton CutCE** drops it to **`~0.25 GiB`** with zero recomputation.
3. **Selective Activation Checkpointing (`SAC-MoE`) vs FP8 Activation Compression:**
   - Checkpointing only the `12` MoE FFN sub-blocks (`ReLU^2` + `grouped_mm` intermediates, keeping Attention un-checkpointed) saves `~31%` of trunk activations (`0.732 -> 0.505 GiB / 1K tok`) at `+10.5%` recompute FLOPs (`~+65 ms`).
   - Alternatively, **native FP8 linear layers (`tensorwise` / `rowwise`)** quantize saved input activations for `q/kv/out/up/down/experts` from BF16 to FP8 (`~0.50 GiB / 1K tok` without recomputation!).

| Configuration (`T`, Microbatch `B`, Accum `A`) | Tok/mb | Global Tok/step | Trunk + Attn (`GiB`) | CopyDoc (`GiB`) | CE (`GiB`) | Peak Alloc Base / +TailEMA (`GiB`) | Peak Reserved (`GiB`, `+3.2` CUDA/CG) | `M_exp` (`24` / `36` exp) | `NorMuon` `% of Step` (T1 BF16 / FP8) | Verdict on `96 GiB` (`95.0` usable) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B16xA2 @ 1K` *(32K global)* | `16K` | `32K` | `11.7` | `0.03` | `1.00` | `18.4 / 20.3` | `23.5` | `1,365` | `20.7% / 26.0%` | Under-utilizes VRAM & `NorMuon` (`4x` too frequent) |
| `B32xA1 @ 1K` *(32K global)* | `32K` | `32K` | `23.4` | `0.03` | `1.00` | `30.1 / 32.0` | `35.2` | `2,731` | `21.9% / 27.5%` | Fast `A1`, but `32K` batch wastes `>20%` on `NorMuon` |
| **`B64xA1 @ 1K`** *(64K global)* | `64K` | `64K` | `46.8` | `0.03` | `1.00` | **`53.5 / 55.4`** | **`58.6`** | **`5,461`** | `12.0% / 15.8%` | Best `64K`-batch option (zero `A`, zero SAC) |
| **`B64xA2 @ 1K`** *(128K global)* | `64K` | `128K` | `46.8` | `0.03` | `1.00` | **`53.5 / 55.4`** | **`58.6`** | **`5,461`** | **`6.4% / 8.7%`** | **BF16 SWEET SPOT @ `1K`** (zero SAC, `36 GiB` free) |
| `B128xA1 @ 1K` *(128K, No SAC, BF16)* | `128K` | `128K` | `93.7` | `0.03` | `1.00` | `100.4 / 102.2` | `105.4` | `10,923` | `—` | **OOM** in BF16 without SAC |
| **`B128xA1 @ 1K`** *(128K, FP8 / SAC-MoE)* | `128K` | `128K` | `~64.6` | `0.03` | `1.00` | **`71.3 / 73.2`** | **`76.4`** | **`10,923`** | `6.2% / 8.9%` | **FP8 SWEET SPOT @ `1K`** (if FP8 saved acts `<75 GiB`) |
| **`B32xA1 @ 2K`** *(64K global)* | `64K` | `64K` | `46.8` | `0.03` | `1.00` | **`53.5 / 55.4`** | **`58.6`** | **`5,461`** | `11.2% / 14.5%` | `A1` single-pass at `64K` global |
| **`B32xA2 @ 2K`** *(128K global)* | `64K` | `128K` | `46.8` | `0.03` | `1.00` | **`53.5 / 55.4`** | **`58.6`** | **`5,461`** | **`5.9% / 7.8%`** | **BF16 SWEET SPOT @ `2K`** (zero SAC, `36 GiB` free) |
| `B64xA1 @ 2K` *(128K, FP8 / SAC-MoE)* | `128K` | `128K` | `~64.6` | `0.03` | `1.00` | `71.3 / 73.2` | `76.4` | `10,923` | `5.7% / 8.0%` | Viable in FP8; slower in BF16 if SAC needed |
| `B16xA2 @ 4K` *(Baseline Eager)* | `64K` | `128K` | `46.8` | `6.00` | `0.13` | `58.6 / 60.5` | `63.7` | `5,461` | `8.4%` (`100.3ms`) | Current preflight baseline (`~31 GiB` free) |
| **`B16xA2 @ 4K` *(Turbo FlashCopy)*** | `64K` | `128K` | `46.8` | `0.03` | `1.00` | **`53.5 / 55.4`** | **`58.6`** | **`5,461`** | **`5.2% / 6.6%`** | **GLOBAL SWEET SPOT @ `4K`** (`-5.1 GiB` vs Eager) |
| `B32xA1 @ 4K` *(No SAC, BF16)* | `128K` | `128K` | `93.7` | `0.03` | `1.00` | `100.4 / 102.2` | `105.4` | `10,923` | `—` | **OOM** in BF16 without SAC |
| `B32xA1 @ 4K` *(SAC-MoE 12L)* | `128K` | `128K` | `64.6` | `0.03` | `1.00` | `71.3 / 73.2` | `76.4` | `10,923` | `5.0% / 6.3%` | Net **slower** in BF16 (`+10.5%` FLOPs > `A2->A1` gain) |

### 2.2 Why `65,536` Tokens/Microbatch (`A2` @ `131,072` Global) Dominates `A8`/`A4` and Beats BF16 `SAC`

1. **Preflight Empirical Gain (`16K -> 32K -> 64K` tok/mb):** In `g4_v3_preflight_results.json` and `g4_v3_tune_results.json` (`T=4096, SWA1024`), stepping microbatch from `B4xA8` (`16K` tok/mb, `M_exp=1,365`) -> `B8xA4` (`32K` tok/mb, `M_exp=2,731`) -> `B16xA2` (`64K` tok/mb, `M_exp=5,461`) cut `fwd+bwd` from `1,064.5 ms -> 994.1 ms -> 859.7 ms` (**`+21.3%` net step speedup**). At `M_exp = 5,461` (`~341` aligned 16-row blocks per expert), `F.grouped_mm` and FP8 Tensor Cores already sit on the compute-bound plateau (`>90%` of asymptotic GEMM MFU), and alignment padding drops below `0.3%`.
2. **Diminishing Returns of `A2 -> A1` in BF16:** Eliminating the final `A2 -> A1` accumulation barrier at constant `131,072` global batch removes only `1` Python/graph boundary per step (`~15–20 ms`, `~1.5%–2.0%`), whereas `128K` tok/mb in BF16 exceeds `96 GiB` (`~102 GiB`) and forces `SAC-MoE` (`+10.5%` FLOPs = `+65 ms`), yielding a **net `-5%` slowdown**. **Keep `65,536` tok/mb (`B64xA2 @ 1K`, `B32xA2 @ 2K`, `B16xA2 @ 4K`) for all BF16 runs.** Only promote `A1` (`128K` tok/mb) in FP8 if FP8 activation storage holds peak reserved VRAM below `85.5 GiB` (`90%` cap) with **zero** activation checkpointing!
3. **Amortizing `NorMuon` (`% of Step`):** Dropping global batch to `64K` (`B64xA1 @ 1K`, `B32xA1 @ 2K`) makes `NorMuon` (`46.5 ms`) run twice as often per billion tokens (`6.4% -> 12.0%` in BF16; `8.7% -> 15.8%` in FP8). Maintaining `131,072` tokens/step keeps `NorMuon + CWD` amortized below **`5.2%–6.6%` (`4K`)** and **`6.4%–8.7%` (`1K`)** — and **`4.1%–6.9%`** under `G1 (36x576 top-3)`.

---

## 3. FP8 Mixed-Precision Stability Policy over `180,000–250,000` WSD Steps

### 3.1 Exact Layer-by-Layer FP8 Eligibility Matrix for Kora v2.5

Over `180,000–250,000` WSD steps (`23.5B -> 45.6B` tokens), `sm_120` FP8 training requires strict separation between high-rank bulk GEMMs and low-rank / exponential / state-carrying control planes. Note that `kora_blackwell_turbo.py`'s current regex (`TRUNK_FP8_RE = ^layers\.\d+\.(?:q|kv|out|up|down)$`) converts only 2D trunk `nn.Linear` modules (`64.7%` of linear+FFN FLOPs); extending FP8 to 3D `experts.{up,down}` via `sm_120` FP8 `grouped_mm` captures the remaining **`35.3%`** of bulk FFN FLOPs.

| Subsystem / Parameter Group | Shape (`510M-A160M`) | Precision Policy | Rationale & Numerical Failure Mode Prevented |
|---|---|---|---|
| **Trunk Projections (`L1..L12`: `q, kv, out, up, down`)** | `[768,768]`, `[512,768]`, `[1440,768]` | **FP8 (`85%` WSD) -> BF16 (`15%` Cool)** | `64.7%` of linear+FFN MACs (`q, kv, out`, dense/shared FFN). High-dim inner products average E4M3 quantization noise cleanly; switching to BF16 in cooldown recovers exact final basins. |
| **Edge Trunk (`L0` and `L13`: `q/kv/out/up/down`)** | `[768,768]`, `[3168,768]` | **Monitor; Keep BF16 if outlier spikes** *(test `L1..L12` FP8 vs `L0..L13` FP8)* | `L0` receives raw `emb` + un-normalized `L1` Engram (`9.8%` step jump); `L13` feeds `final` RMSNorm + tied LM head + `CopyDoc` (`3,168` / `1,440` wide). Keeping `L0, L13` in BF16 costs only `~11%` of trunk GEMMs (`~25 ms`) while protecting input/output dynamic range. |
| **Routed MoE Experts (`L2..L13`: `experts.{up,down}`)** | `[24, 864, 768]` or `[36, 576, 768]` | **FP8 `grouped_mm` (`85%` WSD) -> BF16 (`15%`)** | `35.3%` of trunk+FFN MACs (`31.85M` active weights/tok). Crucially, `ReLU(x)^2` can produce heavy positive tails (`0..50+`) feeding `exp_down`: **NEVER use `tensorwise` on `exp_down` input**; require `rowwise` (per-token E4M3 activation scaling) on `exp_down`! |
| **`MoE Router` (`layers.*.experts.router`)** | `[24, 768]` / `[36, 768]` | **FP32 Compute (Mandatory)** | Hard top-k discrete tie-breaking + `N3` contrastive `logsumexp` margin (`u`) + `loss-free` EMA bias (`b`). FP8 rounding flips top-k assignments and destabilizes load balance. |
| **`mHC2` (`hc.{0,1}.proj` & stream arithmetic)** | `[4, 1536]`, `[B, T, 2, 768]` | **BF16 Linear / FP32 Control & Write** | `4`-output sigmoid doubly-stochastic mixing (`p ~ 0.99-1.00`, `w1 ~ 0.002`) controls dual-bus residual gain across 14 layers; E4M3 quantization noise causes exponential stream drift. |
| **`CanonConv` (`canon.{0,1}.weight`)** | `[4, 768]` | **BF16 / FP32 Stencil** | 4-tap depthwise stencil (`0.001%` of FLOPs); `C1_CanonFast` runs at `10x` LR without weight decay and is sensitive to sub-percent lag cancellation. |
| **`DepthRoute` (`query, identity_logit, value_logits`)** | `[768]`, `1`, `[4]` | **FP32 Compute (Mandatory)** | Exponential depth softmax (`w_null ~ 0.90-0.97`) + `V0` lerp; minuscule FLOPs, high gradient sensitivity (`H5`). |
| **`SharedSemBank` (`k1, k2, u, values, query, out, gate`)** | `[4,128,32]`, `[65536,128]`, `[256,768]` | **BF16 Matrix / FP32 Routing** | Product-key `top-8 -> top-4` shortlist (`decode_tie = 2^-15`) + `H2` `NorMuon` `out` + `H5` `gate` (`<1.2%` of FLOPs). Quantization shifts discrete slot routing. |
| **`Static Engram` (`tables.{0,1}`, `gates`, `out`)** | `[262144,64]`, `[131072,64]` | **BF16 Gather / FP32 Sinkhorn & Gate** | Sparse hash lookup tables + `H1` active-row Sinkhorn (`5x` LR). Zero GEMM speedup from FP8. |
| **`CopyDoc + Witness + ConfidenceGuard`** | `[64, 768]`, `[B, T, T]` | **FP32 Scores / BF16 `q,k,v` Proj** | `Witness` `log1p(n * diagonal)` and `ConfidenceGuard` require exact probability calibration for `BayesianCopyGuard B3` (`<= 0.91` bit bound). |
| **Tied `emb.weight` & LM Head (`V = 32,768`)** | `[32768, 768]` | **BF16 Matmul / FP32 Logits, LSE, CE** | Direct vocabulary loss surface (`z_loss` + `mix_nll`); FP8 logit rounding degrades tail token calibration (`rare_bpb`). |
| **All `RMSNorm`, `QK-Norm`, `H1_CleanSinkhorn`, `NorMuon`** | Vectors & FP32 masters | **FP32 Masters & Reductions** | `polar5` runs BF16 `bmm` with FP32 spectral/energy normalization (`normalize_rows` & `CWD` strictly FP32). Master weights stay FP32 throughout `180K-250K` steps. |

### 3.2 `tensorwise` vs `rowwise` vs `85% FP8 -> 15% BF16` WSD Annealing Policy

1. **`tensorwise` vs `rowwise` vs `rowwise_with_gw_hp` on `sm_120`:**
   - **`tensorwise` (Delayed Scaling):** Uses a single FP32 scalar scale per tensor (`~5%–8%` faster than `rowwise` because it avoids per-row max-reduction overhead), **but** over `200,000+` steps a single outlier token in `ReLU^2` (`M_exp` squaring amplifies `max(ReLU(x))` quadratically!) crushes the E4M3 dynamic range (`448` max, `3` mantissa bits) of all other `65,535` tokens in that microbatch! Safe **only** on pre-activation `q, kv, out, up` (after `RMSNorm` bounds token norms) — **unsafe on `down` and `experts.down`**.
   - **`rowwise` (`Float8LinearConfig.from_recipe_name("rowwise")`, DeepSeek-V3 style):** Computes per-token (rowwise) activation scales (`1x128` / per-row) and per-channel weight scales dynamically in CUDA/Triton (`0` delayed-amax staleness!). Absorbs `ReLU^2` activation spikes cleanly (`~1.50x–1.55x` GEMM speedup vs `~1.60x` for `tensorwise`), eliminating outlier collapse across `250K` steps.
   - **`rowwise_with_gw_hp`:** Keeps weight-gradient (`dW = dY^T @ X`) in high precision (BF16) while running `Y = X @ W^T` and `dX = dY @ W` in FP8 (`~1.30x–1.35x` speedup). Use as the immediate fallback if pure `rowwise` shows any `> +0.001` Mix BPB drift in a `512 MiB` FP8 parity check!
2. **DeepSeek-V3/V4 Style `85% FP8 -> 15% BF16` Cooldown Switch:**
   - **Phase `A` (`0% -> 85%` of tokens, `~212K` steps @ `1K->2K->4K`):** Run `rowwise` FP8 on `layers.1..12.{q,kv,out,up,down}` + FP8 `grouped_mm` on `experts.{up,down}` (keeping `L0/L13` BF16 or verified safe in `512 MiB` screen). Saves `~25%–28%` wall-clock over the plateau (`~38.7B` plateau tokens in `~520 CU`).
   - **Exact Pre-Decay Checkpoint & Precision Handoff (`85%` boundary):** Save exact FP32 master weights, FP32 `NorMuon` momentum & `row_ema`, FP32 `Sinkhorn` & `AdamW` moments, and data cursors; strip `Float8Linear` wrappers (converting back to exact `nn.Linear` referencing the identical FP32/BF16 master tensors), re-compile CUDA Graphs once (~`30 s`), and run the entire **`15%` WSD Cooldown (`~6.8B` tokens at `T = 4096`) in Exact-BF16** alongside:
     - `H3_RegAnneal`: `Static.dropout 0.15 -> 0.00`, `pointer_dropout 0.10 -> 0.00`, `base_anchor 0.08 -> 0.01`
     - `H4_ZeroFloorTailEMA`: LR cosine decay `1.0 -> 0.005` + FP32 `TailEMA` shadow averaging + final `5%` router/SemBank bias freeze.
   - **Why Zero-Loss Annealing Works:** Quantization noise in E4M3 acts like mild isotropic gradient noise during the flat plateau (`lr = peak`), where it is benign or slightly regularizing; during the final `15%` decay (`lr -> 0.005 * peak`), E4M3 mantissa truncation (`~6.25%` ULP step) would stall descent inside the quadratic minimum. Switching to Exact-BF16 for the final `6.8B` tokens completely anneals out the quantization floor at a minor blended throughput cost (`-4.2%` overall vs `100%` FP8).

---

## 4. Sequence Packing & Zero-Padding Data Efficiency

### 4.1 Empirical Corpus Packing Audit (`bytejepa-frontier-1`, `65.83M` Tokens)

Direct CPU inspection of the `54,526` verified training documents in `local_cache_v7` (`en`: `24,547` docs, mean `1,203.0` tok; `cosmo`: `21,546` docs, mean `787.4` tok; `code`: `8,433` docs, mean `2,292.6` tok; overall mean `1,207.3` tok) exposes a critical contrast between document truncation and intra-window waste:

| Context & Strategy | Pad Waste (`%`) | `BOS` Reset Rate | Short Docs (`<= T`) Split Across Windows | Long Docs (`> T`) Split (`%` of Tokens) | Mean Docs / Window | `CopyDoc` Legal Pairs (`%` of `T(T+1)/2`) | `FlexAttn` Active `128x128` Blocks (`%`) | `FlexAttn` Intra-Block Density (`%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`T=1024`, `PackedSchedule` (Random)** | `1.33%` *(0.001% @ 25B+)* | `0.083%` | `58.78%` *(stream-slice)* | `65.48%` | `1.85` | `74.35%` | `84.61%` | `78.18%` |
| **`T=1024`, FFD Bin-Pack (`8K`-doc shard)** | `2.85%` *(~0% w/ spill)* | `0.083%` | **`0.00%`** | `65.48%` | `—` | **`82.10%`** | `88.32%` | **`82.71%`** |
| **`T=2048`, `PackedSchedule` (Random)** | `0.64%` *(0.001% @ 25B+)* | `0.083%` | `37.91%` | `42.15%` | `2.69` | `58.83%` | `67.25%` | `82.38%` |
| **`T=2048`, FFD Bin-Pack (`8K`-doc shard)** | **`0.097%`** | `0.083%` | **`0.00%`** | `42.15%` | `—` | **`67.14%`** | `73.44%` | **`86.08%`** |
| **`T=4096`, `PackedSchedule` (Random)** | `0.35%` *(0.001% @ 25B+)* | `0.083%` | `22.23%` | `27.57%` | `4.39` | `43.45%` | `49.16%` | `85.71%` |
| **`T=4096`, FFD Bin-Pack (`8K`-doc shard)** | **`0.094%`** | `0.083%` | **`0.00%`** | `27.57%` | `—` | **`49.70%`** | `54.54%` | **`88.38%`** |

### 4.2 Two Critical Discoveries on Bucketing, `FlexAttention`, and `CopyDoc`

1. **Why `CopyDoc` Wastes `56.55%` of Compute at `4K` (and How Document-Block Sparsity Fixes It):**
   - Because `FlexAttention` already runs `create_block_mask(same_doc)`, at `T=4096` it **automatically skips `50.84%`** of `128x128` causal blocks (executing only `49.16%` of blocks at `85.71%` intra-block density).
   - By contrast, eager `CopyDoc` (`v11_core.py`) computes dense `[B, 4096, 4096]` matrices even though **`56.55%` of all causal pairs are cross-document (`legal == False`)** (`41.17%` wasted at `2K`, `25.65%` at `1K`)!
   - **Action:** In Pass 2's Triton `FlashCopyDoc`, emit a lightweight `64x64` block-range metadata array `(doc_min[q_blk], doc_max[k_blk])` alongside `FlexDocuments`: skip any `(q_blk, k_blk)` tile where `doc_max[k_blk] < doc_min[q_blk]` or `q_blk < k_blk`. This cuts `FlashCopyDoc` SRAM/ALU operations by **`~51%` at `4K`** (`~33%` at `2K`) with zero numerical approximation!
2. **Naive Length-Sorting vs. First-Fit Decreasing (FFD) Bin-Packing:**
   - Simply sorting documents by length before feeding `PackedSchedule`'s min-heap (`v11_data.py`) produces **nearly zero** change in `FlexAttention` density (`49.16% -> 49.14%` active blocks) because documents still cross `4K` boundaries arbitrarily (`0.998` boundary splits/window), slicing **`22.23%` of short documents at `4K` (`58.78%` at `1K`)** and stripping their `CopyDoc` prefix.
   - Replacing naive stream slicing with **Sharded First-Fit Decreasing (FFD) Bin-Packing** (`8,192`-doc shards):
     - **At `T=2048` and `T=4096`:** Keeps **`100%` of documents `<= T` intact** (`37.91% / 22.23% -> 0.00%` split rate) at **`< 0.10%` padding waste** (`0.097%` / `0.094%`), boosting valid intra-document `CopyDoc` context by **`+14.1%` relative (`58.8% -> 67.1%` at `2K`, `43.5% -> 49.7%` at `4K`)** and raising `FlexAttention` intra-block utilization to **`86.1%` / `88.4%`**!
     - **At `T=1024`:** Pure whole-doc FFD leaves `2.85%` padding (driven by `cosmo` median `723` tokens); therefore at `1K` use **FFD + Remainder Spill** (or `2%`-slack best-fit), holding pad waste to **`< 0.2%`** while eliminating `>85%` of short-doc splits.
   - **Avoid Pure Curriculum Length-Strata Skew:** Because `cosmo` has `99.9%` docs `<= 2,048` while `code` has `49.3%` of tokens in docs `> 4,096`, routing only short docs to `1K` and long docs to `4K` would severely starve Phase 1 of `code` and Phase 3 of `cosmo`. Always maintain the exact target domain mix (`WEIGHTS` / `ANNEAL`) inside every phase and apply FFD bin-packing *within* each domain-balanced macro-shard!

---

## 5. Optimal `1,000 CU` Master Budget Plan (`Pretrain + Cooldown + KoraFlash + SFT + RLVR`)

### 5.1 Complete `1,000 CU` Allocation Comparison

All scenarios target the `1,000.00 CU` (`80.97 h` at `12.35 CU/hr`) envelope on Colab G4 Blackwell (`92%` net pretrain duty). The Baseline uses the `797.45 CU` pretrain budget from `docs/kora_v3_dec2026_frontier_synthesis.md`; the **Optimal Master Plan** streamlines pilot/resume/eval overhead (`18.55 -> 12.00 CU` pilot + `79.90 -> 56.45 CU` eval/export/contingency) to allocate **`827.45 CU`** (`67.00 h`) to pretraining while fully preserving `KoraFlash` (`30.00 CU`), `SFT` (`24.70 CU`), and `RLVR` (`49.40 CU`). *(Note: at an unchanged `797.45 CU` pretraining cap, the exact token totals are `36.11B` for Turbo Exact-BF16 and `45.59B` for Turbo + Full FP8.)*

| Program Phase | Baseline Plan (`CU` / `Hours`) | Turbo Exact-BF16 Plan (`CU` / `Hours`) | Optimal Turbo + FP8 Plan (`CU` / `Hours`) | Deliverable & Stopping Gate |
|---|---:|---:|---:|---|
| **0. Preflight, Turbo Parity & Resume Check** | `18.55` (`1.50 h`) | `12.00` (`0.97 h`) | `12.00` (`0.97 h`) | Step-1..100 math parity, `grouped_mm` + `rowwise` FP8 `512M` smoke (`<= 0.001` delta) |
| **1a. WSD Warmup + Plateau — `T=1024` (`50%`)** | `—` | `386.36` (`31.28 h`) | `360.00` (`29.15 h`) | `B64xA2` (or `B128xA1` FP8): `3%` warmup + `47%` plateau (`18.73B` BF16 / `23.65B` FP8 @ `245K`) |
| **1b. WSD Plateau — `T=2048` (`30%`)** | `—` | `250.20` (`20.26 h`) | `239.21` (`19.37 h`) | `B32xA2`, FFD bin-packed (`11.24B` BF16 / `14.19B` FP8 @ `221K`) |
| **1c. WSD Plateau Tail — `T=4096` (`5%`)** | `677.83` (`54.89 h`, `85%` @ 4K) | `47.72` (`3.86 h`) | `47.47` (`3.84 h`) | `B16xA2`: `5%` plateau calibration at `4K` (`1.87B` BF16 / `2.37B` FP8) -> save pre-decay ckpt |
| **2. WSD Cooldown — `T=4096` (`15%`, Exact-BF16)** | `119.62` (`9.69 h`) | `143.17` (`11.59 h`) | `180.77` (`14.64 h`) | **Switch FP8 -> Exact-BF16**, `ANNEAL` mix, `H3_RegAnneal`, `H4_TailEMA` (`5.62B` / `7.10B` @ `146K`) |
| **Subtotal: Pretraining Backbone** | **`797.45` (`64.57 h`)** | **`827.45` (`67.00 h`)** | **`827.45` (`67.00 h`)** | `23.50B` (Base) -> `37.46B` (Exact-BF16) -> **`47.30B`** (Turbo + Full FP8) |
| **3. `KoraFlash` 1L Speculative Drafter** | `30.00` (`2.43 h`) | `30.00` (`2.43 h`) | `30.00` (`2.43 h`) | Frozen target, `8.39M` rollout tok, survival head calibration (`ECE <= 0.05`) |
| **4. `SFT` (100M+ Packed Assistant Targets)** | `24.70` (`2.00 h`) | `24.70` (`2.00 h`) | `24.70` (`2.00 h`) | `100M–200M` SFT tokens (`lr=1e-4`), assistant-only labels (`base_anchor=0.12`) |
| **5. `RLVR` (Code + Verifiable Math / CISPO)** | `49.40` (`4.00 h`) | `49.40` (`4.00 h`) | `49.40` (`4.00 h`) | `kora-rs` KORA2 / KoraFlash accelerated rollouts (`+13.4%`–`+25%` cycles/CU) |
| **6. Final Eval, Q8/Q4 Export & Contingency** | `79.90` (`6.47 h`) | `56.45` (`4.57 h`) | `56.45` (`4.57 h`) | `ARC/Hella/PIQA/LAMBADA/HumanEval/MBPP/GSM8K`, KORA2 parity & Q8 export |
| **TOTAL MASTER ENVELOPE** | **`1,000.00` (`80.97 h`)** | **`1,000.00` (`80.97 h`)** | **`1,000.00` (`80.97 h`)** | Exact `12.35 CU/hr` reconciliation (`291,498` total billed seconds) |

Both `827.45 CU` optimized plans yield **`74.6` tokens/stored-param (`247` tokens/active-param)** in Exact-BF16 (`37.46B` tokens) and **`94.2` tokens/stored-param (`312` tokens/active-param)** in Turbo + Full FP8 (`47.30B` tokens), compared with `46.8` tokens/stored-param (`155` tokens/active-param) on the `23.50B` Baseline.

### 5.2 Projected BPB & Downstream Quality Headroom (`23.5B` vs `36.1B–37.5B` vs `45.6B–47.3B`)

Ground projections strictly on two observed Kora empirical anchors (avoiding unverified extrapolations):
1. **Observed Log-Token Slope (`docs/kora_v3_dec2026_frontier_synthesis.md`, Sec. 5):** On `Kora-150M` (`189M` dense, `run_kora10b_01/02r`), median pairwise BPB slope per `ln(tokens)` was `-0.01739` (`2B -> 8.5B`) and `-0.01428` (`6B -> 8.5B`, before annealing). Because `510M-A160M` has `2.65x` the total capacity of `189M` (`46.8` vs `94.2` tok/stored-param across `23.5B -> 47.3B`), its pre-saturation scaling slope across `23B–47B` sits conservatively in **`-0.015` to `-0.020` BPB per `ln(N)`**.
2. **Observed `Kora-150M` (`189M`, `~10B` tokens) Downstream Anchors:**
   - Base `Wiki BPB = 1.0393` (`PPL = 19.02`), `Wiki Rare = 0.8062` (`kora/benchmarks/kora_150m_base_eval.json`).
   - Post-SFT + RLVR: `HumanEval pass@1 = 15.24%` (`12.80%` SFT -> `15.24%` RLVR), `MBPP = 23.80%` SFT (`23.60%` RLVR), `GSM8K = 12.59%` RLVR (`8.57%` SFT, `11.68%` longer Instruct BF16) (`kora/benchmarks/kora_150m_rlvr_summary.json`).
3. **Observed `H_Stack` & `G`-Track Architectural Multipliers:** In `run_dream_s1a_gh_64m_turbo/summary.json`, `G1` (`-0.00130 Mix`, `-0.00764 Wiki`) and `G3` (`-0.00095 Mix`, `-0.00783 Wiki`, `-0.00428 Rare`) improved Wiki strongly at `16.6M` tokens; `H_Stack` (`H1–H5`) targets `-0.008` to `-0.020` Mix BPB at `256 MiB` with widening advantage at `180K–250K` steps (`docs/kora_v25_hydrogen_ideas.md`).

| Metric / Benchmark | `Kora-150M` Observed (`10B` Dense) | `510M-A160M` Baseline (`23.5B` @ `797 CU`, `F0`) | `510M-A160M` Turbo Exact-BF16 (`37.5B` @ `827 CU` + `H_Stack`) | `510M-A160M` Turbo + Full FP8 (`47.3B` @ `827 CU` + `H_Stack`) |
|---|---|---|---|---|
| **Pretrain Token Volume** | `~10.0B` | `23.50B` (`46.8` tok/P) | **`37.46B`** (`74.6` tok/P, `+59.4%`) | **`47.30B`** (`94.2` tok/P, **`+101.3%`**) |
| **WSD Anneal Tokens (`15%` `ANNEAL` mix)** | `~1.5B` | `3.53B` | `5.62B` | **`7.10B`** (`2.01x` code/math anneal!) |
| **Projected `ΔMix BPB` vs `510M` Baseline** | `—` | `0.000` (Ref) | **`-0.015` to `-0.029`** *(`-0.007..-0.009` scale + `-0.008..-0.020` `H_Stack`)* | **`-0.018` to `-0.034`** *(`-0.011..-0.014` scale + `-0.008..-0.020` `H_Stack`, neutralized FP8 cool)* |
| **Projected `ΔCode BPB` vs `510M` Baseline** | `—` | `0.000` (Ref) | **`-0.014` to `-0.026`** *(FFD + `CopyDoc` + `2.1B` extra code)* | **`-0.019` to `-0.035`** *(strongest on `ANNEAL` `code`/`alg`/`snippet`)* |
| **Projected Base `Wiki BPB` (vs `1.0393` @ `10B`)** | `1.0393` (`PPL 19.0`) | `~0.93–0.96` *(est.)* | **`~0.90–0.93`** *(`G3/G1` + `H_Stack` + `1.6x` tok)* | **`~0.89–0.92`** *(`14–16` Wiki PPL band)* |
| **Downstream `HumanEval` (`pass@1` Headroom)** | `15.24%` (`12.8%` SFT) | `~22%–28%` *(modeled)* | `~27%–34%` *(modeled)* | **`~30%–38%`** *(modeled w/ SFT + RLVR)* |
| **Downstream `MBPP` (`pass@1` Headroom)** | `23.80%` (`23.6%` RLVR) | `~31%–37%` *(modeled)* | `~36%–43%` *(modeled)* | **`~39%–46%`** *(modeled w/ SFT + RLVR)* |
| **Downstream `GSM8K` (`pass@1` Headroom)** | `12.59%` (`8.6%` SFT) | `~22%–30%` *(modeled)* | `~29%–38%` *(modeled)* | **`~33%–43%`** *(modeled w/ `fm4`+`OpenMath` SFT+RLVR)* |

*(All `510M-A160M` downstream pass@1 and BPB entries are modeled headroom estimates derived from `Kora-150M` empirical baselines, `256 MiB` MoE deltas, and observed log-token slopes — not measured `510M` checkpoints.)*

---

## 6. Actionable Implementation Priority Checklist (Zero-Waste Execution Order)

1. **Keep Global Batch at `131,072` & Microbatch at `65,536` (`B64xA2 @ 1K` -> `B32xA2 @ 2K` -> `B16xA2 @ 4K`):** Captures `+21%` MFU over `B4xA8`, keeps `M_exp = 5,461`, avoids `SAC-MoE` recomputation loss, and caps `NorMuon` at `5.2%–6.6%` of step time (`~58.6 GiB` reserved out of `95.0 GiB`).
2. **Ship Triton `FlashCopyDoc` (`64x64` doc-block skip) + `FastFullCE` (`8192`-tile / CutCE) + Consolidated `NorMuon` + CUDA Graphs:** Reclaims `~240–270 ms/step` and `~6 GiB` VRAM in Exact-BF16 before enabling FP8.
3. **Add `50/30/20` (`1K -> 2K -> 4K`) Curriculum + Sharded FFD Bin-Packing:** Gains `+15.3%` extra Exact-BF16 speed (`+4.81B` tokens) and eliminates `22%–38%` short-document boundary splits (`2K`/`4K`) at `<0.10%` padding waste while preserving full `15%` WSD cooldown at `T=4096`.
4. **Enable `rowwise` Blackwell FP8 (`layers.1..12` trunk + FP8 `grouped_mm` experts) for `0% -> 85%`, then Switch to Exact-BF16 for `85% -> 100%` Cooldown:** Unlocks **`45.6B–47.3B` tokens in `1,000 CU`** (`~1.94x–2.01x` over the `23.5B` baseline) with zero terminal quantization floor and full `H3_RegAnneal + H4_ZeroFloorTailEMA` convergence.
