# Kora v2 Architecture Freeze Specification (`510M-A160M` Sparse MoE + `KoraFlash`)

**Status:** Frozen for next-cycle full pretraining (`1,000 CU` Colab G4 Blackwell budget).
**Naming Convention:** `Kora-150M` (`10B` tokens, dense tri-memory) is **`Kora v1`**. The next full pretrained flagship specified below is **`Kora v2`** (`510M` total parameters, `~152M–160M` active parameters per token).

---

## 1. Executive Decision Summary

Seven controlled ablation waves on single Colab GPUs (`60.31M` active parameters, identical `bytejepa-frontier-1` data caches, `131.8M`-token scaling confirmations, paired 5,000-draw document bootstraps) drove Mix BPB down from **`1.03772`** (matched Llama/Qwen-style Standard Transformer) to **`0.93385`** (`−0.10387 BPB`, **`−10.01%`**) at `13.36%` fewer active main FLOPs/token:

| Milestone (`60.31M` Active, `131.8M` Tokens) | Overall Mix BPB ↓ | Code BPB ↓ | Held-Out Wiki ↓ | Repeat-Rare ↓ | HumanEval / MBPP BPB ↓ | ARC-Easy (acc / norm) ↑ |
|---|---:|---:|---:|---:|---|---:|
| Standard Transformer *(Llama/Qwen-style, `138.4M` FLOPs)* | `1.03772` | `0.77776` | `1.53309` | `0.83502` | `0.9132 / 1.2606` | `35.19% / 33.00%` |
| Kora Dense (`mHC2 + Canon + ReLU² + NorMuon + CWD`) | `0.97997` | `0.71362` | `1.43988` | `0.69270` | `0.8147 / 1.1756` | `34.72% / 33.84%` |
| Kora Dense + `DS4.1` Optim + `16 KiB` Online `FastWeight` | `0.95120` | `0.68976` | `1.41333` | `0.65608` | `0.8013 / 1.1424` | `37.79% / 35.14%` |
| Kora Sparse MoE (`107M-A60M`, plain Muon) | `0.96343` | `0.69839` | `1.42570` | `0.68298` | `0.7844 / 1.1599` | `35.82% / 34.34%` |
| **Kora v2 Sparse MoE (`DS4.1 + 50% pRoPE`, Joint MTP)** | **`0.93385`** | **`0.67302`** | `1.40006` | **`0.64823`** | **`0.7673` / `1.1180`** | `36.41% / 33.75%` |
| **Kora v2 Sparse MoE (`DS4.1 + 50% pRoPE`, No Joint MTP)** | **`0.93498`** | `0.67673` | **`1.39877`** | `0.65063` | `0.7962 /` **`1.1058`** | **`39.81% / 36.49%`** |

### Key Freeze Verdicts

1. **PROMOTE — `510M-A160M` Sparse `ReLU²` MoE (`F.grouped_mm`, Loss-Free EMA Bias Balancing):**
   - At `131.8M` tokens, sparse MoE outperforms dense Kora by **`−0.02958` to `−0.01735` Mix BPB** at identical active FLOPs/token with **`0/96` dead experts**, **`12.00/12.00` effective experts**, and **`0` dropped tokens**.
   - At production `510M-A160M` scale (`4K` context, `131,072` tok/step), per-expert optimizer overhead amortizes to **`7.6%–9.3%`**, flipping MoE to **`+37.6%` to `+52.9%` faster than `Dense 248M`** on G4 Blackwell (`109.9K–122.1K tok/s` vs `79.9K tok/s`), delivering **`23.5B–26.1B` tokens** in one 1,000 CU cycle while keeping active inference weights small (`~152M` active, `485 MiB` Q8 / `272 MiB` Q4_0 total resident).
2. **PROMOTE — Zero-Inference-Cost `DS4.1` Optimizer Stack + `50% Partial RoPE`:**
   - **Per-Expert 3D `NorMuon + CWD`** + **Head-Wise `Q/K` `NorMuon + CWD`** + **Calibrated `Sinkhorn-Balanced Nesterov Momentum`** (`gamma = 0.98`, `K = 11`, `tau = 1e-3`, `0` WD, `5×` Engram LR) on `vocab_emb / Static Engram / lm_head` + **`50% Partial RoPE`** delivered **`−0.04133 Mix BPB`** at `65.8M` tokens and **`−0.02958 Mix BPB`** (`95% CI [−0.03103, −0.02833]`) at `131.8M` tokens on MoE — at **zero** inference parameter, memory, or latency cost.
3. **PROMOTE — Drop Joint MTP Pretraining in Favor of Post-Pretrain `KoraFlash`:**
   - At `131.8M` tokens, dropping Joint MTP (`No-MTP`) narrowed its equal-token Mix gap by nearly `3×` (`+0.00312 → +0.00113`), **beat Joint MTP outright on Held-Out Wiki (`1.39877` vs `1.40006`), Wiki Rare (`1.15969` vs `1.16315`), MBPP (`1.1058` vs `1.1180`), and ARC-Easy (`39.81%` vs `36.41%`)**, AND **beat Joint MTP at strictly equal wall-clock time** (`995.9 s`: `0.94433` vs `0.94704` probe Mix, `−0.00271`; `1.4055` vs `1.4156+` Wiki).
   - At production `510M-A160M` (`B16×A2`), removing Joint MTP speeds up training by **`+11.7%` to `+12.8%`** (`+1.68B` to `+2.10B` net extra pretraining tokens even *after* reserving `30 CU` for the post-pretrain `6.89M` 1-layer **`KoraFlash`** block-diffusion sidecar).
4. **CONDITIONAL — `Global 4K` Default vs `3:1 SWA-1024` Day-1 Gate:**
   - At `1K` context (`W = 256`), `3:1 SWA` cut KV cache by **`50.94%`** (`13.25 → 6.50 MiB`) and hit the highest `LAMBADA` (`17.10%`), but cost `+0.00413 Mix` / `+0.01428 Wiki` because a 256-token window truncates multi-paragraph documents.
   - At production `4K` context, `3:1 SWA-1024` uses a `4×` wider `1,024`-token local window (equal to the entire `1K` arena context), boosts throughput from `109.9K → 122.1K tok/s` (`23.49B → 26.09B` tokens), and cuts 4K KV cache from `56 MiB → 26 MiB`.
   - **Freeze Policy:** Default to **`Global 4K`** (`23.49B` tokens, zero SWA risk) unless a `2 CU` Day-1 `4K`-context smoke screen confirms `3:1 SWA-1024` stays within `≤ +0.0015 Mix` on real 4K documents.
5. **KEEP-AS-IS — `DepthRoute` and `ConfidenceGuard` During Pretraining:**
   - Both remain unchanged during pretraining (`Block AttnRes` replacement killed; raw guard/entropy RL rewards killed). After pretraining, `KoraFlash` reads 5 existing `DepthRoute` checkpoints read-only (`0` extra pretrain params).
6. **TRACK-SPECIFIC — `16 KiB` Online `FastWeight SharedSemBank` (`D4` / `E2`):**
   - **Promoted for Dense Kora models:** Swept **11/11 metrics** at `131.8M` tokens (`0.95120 Mix`, `−0.00171` vs `D2`, `−0.00480` Wiki, `−0.00712` Wiki Rare, `−0.00355` Code, `37.79%` ARC, `19.10%` LAMBADA).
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
| **Parameter Budget** | **`~503M–510M` total stored** (`~152M` active per token; `118.1M` active working weights excluding sparse table rows) |
| **Resident Serving Size** | `BF16`: `958.9 MiB` · **`Q8` (recommended): `484.7 MiB`** · `Q4_0`: `271.6 MiB` (`+6.62 MiB` Q8 / `+3.73 MiB` Q4_0 for 1-layer `KoraFlash`) |
| **KV Cache (`4K` / `8K`, BF16)** | `Global 4K`: `56 + 1 MiB` (`CopyDoc`) · `3:1 SWA-1024`: **`26 + 1 MiB`** (`4K`), **`42 + 2 MiB`** (`8K`) |

---

## 3. Live G4 Blackwell Throughput & `1,000 CU` Budget Matrix

Measured live on **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7)** at exact `510M-A160M` geometry (`4K` sequence length, `131,072` tokens/step, `B16 × accum 2`, `torch.compile + FlexAttention + F.grouped_mm + NorMuon+CWD`, [`../benchmarks/kora_v2_preflight/g4_v2_matrix_results.json`](../benchmarks/kora_v2_preflight/g4_v2_matrix_results.json)):

| Configuration (`510M-A160M`, `4K`, `B16×A2`) | Fwd+Bwd | Optim | Total Step | Throughput | Peak VRAM | Tokens (`797 CU` + `KoraFlash` / `827 CU` Joint) |
|---|---:|---:|---:|---:|---:|---:|
| `Global 4K + Joint MTP` | `1,231.3 ms` | `101.4 ms` | `1,332.8 ms` | `98,345 tok/s` | `61.3 GiB` | `21.81B` (`827 CU`) |
| **`Global 4K + No-MTP` *(Default)*** | `1,092.5 ms` | `100.3 ms` | `1,192.8 ms` | **`109,887 tok/s`** | `54.7 GiB` | **`23.49B`** (`797 CU` + `30 CU` `KoraFlash`) |
| `3:1 SWA-1024 + Joint MTP` | `1,110.1 ms` | `101.3 ms` | `1,211.5 ms` | `108,190 tok/s` | `61.3 GiB` | `23.99B` (`827 CU`) |
| **`3:1 SWA-1024 + No-MTP` *(Day-1 Gated)*** | `973.4 ms` | `100.2 ms` | `1,073.6 ms` | **`122,088 tok/s`** | `54.5 GiB` | **`26.09B`** (`797 CU` + `30 CU` `KoraFlash`) |
| `1:1 SWA-1024 + Joint MTP` | `1,145.9 ms` | `101.4 ms` | `1,247.3 ms` | `105,082 tok/s` | `61.2 GiB` | `23.31B` (`827 CU`) |

### `1,000 CU` End-to-End Allocation (`12.35 CU/h`, `92%` productive time)

| Stage | Budget (CU) | Purpose |
|---|---:|---|
| 1. Day-1 `4K` SWA-1024 Gate & Checkpoint Preflight | `3 CU` | Verify `3:1 SWA-1024` vs `Global 4K` on 4K docs + Drive checkpoint resume |
| 2. Main Pretraining (`WSD`: 5% Warmup, 75% Stable, 10% Decay) | `~717 CU` | Core English, Code, Math, Cosmopedia streaming corpus |
| 3. High-Quality Annealing (`WSD` Final 10%) | `~80 CU` | Curated Python, verifiable Math, textbooks, long-document QA |
| 4. Post-Pretrain **`KoraFlash`** (`6.89M` Block-Diffusion Sidecar) | `≤ 30 CU` | Frozen-target 5-tap `DepthRoute` drafter + survival scheduler ([full spec](kora_v2_koraflash_spec.md)) |
| 5. Natural Instruction SFT + Evaluation | `~35 CU` | Clean multi-turn instruction/code/math SFT, `libseccomp2` benchmark suite |
| 6. **`CISPO`** Verifiable RLVR (Python + Math) | `~50 CU` | Pure external-verifier RL (`CISPO` upper clip `1.28`, zero `Qwen` distillation) |
| 7. Buffer / Long-Context 8K Extension / Export | `~85 CU` | `8K` context extension (`128.8K tok/s` verified), `KORA2` `BF16/Q8/Q4_0` export & audit |
| **Total** | **`1,000 CU`** | **`23.5B – 26.1B` pretrained tokens + SFT + RLVR + `KoraFlash`** |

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
