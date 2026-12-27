# Kora

Kora is an independent project: an original family of small language models plus native Rust inference engines (`kora-rs` for Kora v1 and `kora-rs-v27` for Kora v2.5–v3.0), built from scratch on single cloud GPUs (Google Colab A100/G4 Blackwell and Modal H100/B200) and a local AMD Radeon RX 7900 XTX. No cluster, no institutional compute budget.

[Results](#kora-vs-a-standard-transformer) · [Kora v3.0](#kora-v30-two-seed-proof-wave-14) · [1 GiB Chinchilla Arena](#chinchilla-saturation-1-gib-unique-tournament-modal-b200) · [Architecture](#architecture-kora-v30-510m-a160m) · [Kora-150M](#kora-150m-shipped-weights-kora-v1) · [kora-rs](#kora-rs-native-inference-engine) · [kora-rs-burn (v4.0)](#kora-rs-burn-pure-rust-vulkan-trainer--kora-v40-hybrid-loop) · [Docs](docs/README.md) · [Research log](docs/RESEARCH_LOG.md) · [Download v0.1.0](https://github.com/SizRex/kora/releases/tag/v0.1.0)

## At a glance

- **G4 arena result.** At 131.8M targets and 60.31M active parameters including the draft, sparse Kora E1 scored 0.93385 vs 1.03772 Mix BPB for a dense Transformer. Its main matrix and CanonConv count was 13.36% lower.
- **Ships real weights.** Kora-150M (Kora v1) was pretrained on 10B tokens, then instruction-tuned and RL-tuned. The RLVR model scores 15.24% HumanEval, 23.60% MBPP and 12.59% GSM8K pass@1.
- **Native GPU & CPU inference.** On an RX 7900 XTX, Vulkan Pass 2 decoded Kora-150M RLVR weights at 4,946 tok/s (Q4_0) and 3,598 tok/s (Q8) with speculative decoding on one text prompt. On a Ryzen 7 9800X3D (AVX-512, 6 threads), `kora-rs-v27` Phase 2 decoded trained 103M Q4_0 at **4,248 tok/s** (B1) and **5,482 tok/s** (B16), synthetic 510M-A160M Q4_0 at **2,024 tok/s** (B1), and matched PyTorch `64/64` (`9.78e-6` max logit diff) on real trained **Kora v3.0-E** weights.
- **Kora v3.0 two-seed proof (65.83M RX arena).** Across two independent training seeds (`4829` and `9059`) on one RX 7900 XTX, **Kora v3.0-E** reached `0.97798` (`4829`) and **`0.97653`** (`9059`, `−0.00640 BPB`, `p = 1.000`, strict `PROMOTE`), improving pooled Mix BPB by **`−0.00352`** (`p = 1.000`), OOD Wiki by **`−0.00807`** (`114/124` docs), Rare Mix by **`−0.00499`**, and LAMBADA by **`+0.65 pp`** (exact McNemar `p = 0.0093`) with zero late erosion, `2.97×` tighter cross-seed spread, and **zero inference overhead**.
- **Chinchilla-saturated `1 GiB unique` tournament (`263.4M` targets, `19.32 tok/active_param`, Modal B200).** Scaling to true Chinchilla saturation (`25.4M` stored / `13.6M` active `direct` layout) exposed that `E3` `pointer.v` HeadMuon regresses on long horizons (`+0.00052` Mix, `KILL`), whereas removing it and pairing `E2+E4+E5+ZClip-4` with **`V5_BilinearCopyVerify`** (`Δ = 0` params/FLOPs/KV) won **11/11 metrics** (`−0.00163` Mix `p = 1.000`, `−0.00334` OOD Wiki with `75.8%` doc wins, `−0.00217` Rare, `+1.73 pp` ARC, `−0.01486` HumanEval BPB), and full **`EV_GrandStack`** (`E1–E5 + V1–V5`) flipped strongly positive for the lowest Mix BPB (**`0.94445`**, **`−0.00286`**, `p = 1.000`, leading all `12/12` trajectory checkpoints).
- **Flagship `510M-A160M` Pass 5c live H100/B200 qualification.** Lossless BF16 + CUDA Graphs reached **`346.2K / 312.5K / 299.7K tok/s`** at `1K / 2K / 4K` (**`326.8K` WSD average**, `6.55×` vs baseline, `108.0 GiB` VRAM at `accum=1`) on **NVIDIA B200** and **`199.0K / 185.0K / 178.7K tok/s`** (**`190.5K` WSD average**, `3.82×` vs baseline, `56.8 GiB` VRAM at `accum=2`) on **NVIDIA H100**; live H100 post-training verified Stage 2 MTP, bit-exact Stage 3 SFT resume, Stage 4 Dr.GRPO RLVR (`0 / 7,824` expert flips, `5.25e-6` max logp replay diff, `13.46 GiB` VRAM), and Linux `libseccomp2` (`5/5 PASS`).
- **ROCm Pass 4 (`gfx1100`).** Reached **95,298 tok/s** Turbo `graph4` on `V27` (`+40.8%` vs Pass 3, `+89%` vs Pass 2 Champion, 58 wave32 kernels, 0 TDR resets), **72,647 tok/s** Strict `graph8` (passing all four quality and speed gates), and **84,963 tok/s** Turbo `graph4` (`+30.0%` vs Pass 3 `65.4K`, `43.10 ms` max graph, 0 TDR resets) on full active-`E2+E3+E4+E5` `Kora v3.0-E`.
- **Pure-Rust Burn/CubeCL Vulkan stack & Kora v4.0 Hybrid-Loop ([`kora_rs_burn/`](kora_rs_burn/README.md)).** Full pretraining, post-training (Stages 2–4), evaluation, OpenAI SSE serving, and `KORA2` export in pure Rust (**Burn `0.22.1` + CubeCL `0.11.4`**, zero PyTorch/ROCm/C++, **15/15** fused SPIR-V kernel families, **`287/287`** CPU tests, **4/4** PyTorch parity `train_loss diff = 0.000e0`). On RX 7900 XTX (`F16`, `0` overflow retries): **97.6K tok/s** peak synthetic (`6.72×` over baseline), **71.4–76.7K tok/s** on real `1 GiB unique` `V_Stack` (**`+43%` faster than PyTorch ROCm + HIP graphs** `49.8K`), and **20.5K tok/s** on Flagship `510M-A160M` @ 4K **without gradient checkpointing** (`13.80 GiB` VRAM). **Kora v4.0 Hybrid-Loop2-V4A** (`3:1` Grouped Gated DeltaNet + SiLU + Householder `beta in (0, 2)` + iso-stored `18L` recurrent core with `V4` value anchors) swept **12/12 metrics across two independent seeds** (`1.25955` vs `1.26370` Mix BPB, **`−0.01050` OOD Wiki**) while cutting 4K live KV cache by **`−57.5%`** (`−74.4%` for non-looped `12L` Hybrid).

| Version | Status | Size | Evidence |
|---|---|---|---|
| **Kora v1** (Kora-150M) | Shipped ([weights](https://github.com/SizRex/kora/releases/tag/v0.1.0)) | 189.1M parameters, dense | Full 10B-token pretraining, SFT and RLVR |
| **Kora v2** | Architecture frozen | Proposed 14-layer sparse MoE | 60M-active arenas, 131.8M tokens |
| **Kora v2.5** | G4 and RX arena evaluations | 103.82M stored, 56.64M active | Separate 65.83M-token runs |
| **Kora v2.7** | Wave 11 one-seed leader | Same 12-layer inference graph as v2.5 | RX validation on 65.83M targets (`0.97862`, seed `4829`) |
| **Kora v2.8** | Wave 12 semantic-bank SIGReg screen | Same 12-layer inference graph as v2.5 | `0.97951` Mix, `−0.00245` Wiki OOD (`SCALE-WATCH`) |
| **Kora v3.0-E** | **Two-seed 103M arena champion** | **Same 12-layer inference graph (`0` cost)** | **`0.97798` (`4829`) & `0.97653` (`9059`); pooled `−0.00352 BPB`, `p = 1.000`** |
| **Kora v3.0 Chinchilla (`1 GiB unique`)** | **Saturated-horizon (`19.32 t/a`) proof** | `25.43M` stored / `13.63M` active (`direct`) | **`ZC4+V5` wins 11/11 (`−0.00163`, `p=1.000`); `EV_GrandStack` `−0.00286` (`p=1.000`)** |
| **Kora v3.0 (`510M-A160M`)** | Flagship stack (CPU + live H100/B200 qualified) | 14-layer sparse MoE (`510.42M` stored / `160.06M` active) | `35/35` pretrain + `9/9` post-train CPU PASS; `326.8K` B200 / `190.5K` H100 WSD; full pretraining pending |
| **Kora v4.0 Hybrid-Loop (`kora_rs_burn`)** | **Two-seed 1 GiB probe champion (pure-Rust Burn/CubeCL)** | `25.44M` stored / `13.64M` active (`3:1` DeltaNet + `18L` loop, `−57.5%` 4K KV) | **`1.25955` vs `1.26370` v3.0 (`−0.00415` Mix, `−0.01050` OOD Wiki, 12/12 wins); `15/15` CubeCL kernels, `287/287` CPU tests** |

Kora v2.6 (lower tail floor) and Kora v2.8 (semantic-bank SIGReg) were the stepping stones from v2.5 and v2.7 to v3.0. Kora v2 through v3.0 have not been pretrained at full 10B–45B scale yet; their empirical evidence comes from controlled small-scale and Chinchilla-saturated arenas plus live H100/B200 hardware qualification of the `510M-A160M` pretraining and post-training stacks.

## Kora vs a standard Transformer

These separate G4 experiments share a tokenizer, packed example order, 131,761,154 valid targets and seed 4829. The Transformer uses GQA, RoPE, QK-Norm and SwiGLU. It and E1 each have 56,637,968 active main parameters plus a 3,672,704-parameter draft. E1 uses 119,924,866 vs 138,413,056 main matrix + CanonConv FLOPs/token (−13.36%). The count excludes routing overhead, memory traffic and training operations. Lower bits per byte (BPB) is better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_vs_transformer_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_vs_transformer_light.svg">
  <img alt="Kora vs a standard Transformer across three controlled arenas: 1 GiB unique Burn/CubeCL Vulkan two-seed arena with Kora v4.0 Hybrid-Loop at 1.2595 vs 1.5195 (-17.11%, -57.5% 4K KV), RX 7900 XTX 65.83M-token evolution to Kora v3.0-E 0.9765 (-11.75%), and G4 Blackwell 131.8M-token ladder from 1.0377 to 0.9338 (-10.01%)" src="docs/diagrams/kora_vs_transformer_light.svg">
</picture>

| Model (131.8M tokens) | Params, active / total | Mix BPB ↓ | vs Transformer | Code BPB ↓ | Held-out Wiki BPB ↓ | Repeat-Rare BPB ↓ | ARC-Easy ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard Transformer | 60.31M / 60.31M | 1.0377 | baseline | 0.7778 | 1.5331 | 0.8350 | 35.2% |
| Kora Dense | 60.31M / 60.31M | 0.9800 | −5.57% | 0.7136 | 1.4399 | 0.6927 | 34.7% |
| Kora Dense + FastWeight memory | 60.31M / 60.31M | 0.9512 | −8.34% | 0.6898 | 1.4133 | 0.6561 | 37.8% |
| **Kora v2 sparse MoE**, joint MTP | 60.31M / 107.5M | **0.9338** | **−10.01%** | **0.6730** | 1.4001 | **0.6482** | 36.4% |
| **Kora v2 sparse MoE**, no MTP (frozen design) | 56.64M / 103.8M | 0.9350 | −9.90% | 0.6767 | **1.3988** | 0.6506 | **39.8%** |

- **Mix** averages English web text (45%), Cosmopedia (30%) and code (25%). **Wiki** is a separate WikiText evaluation, excluded from the arena mixture. **Repeat-Rare** scores earlier repeats in those same documents. Group separation alone cannot exclude cross-source text overlap.
- Parameter totals include the draft where present. The no-MTP row omits it. KoraFlash is a proposed separate drafter. ARC-Easy shows raw accuracy. Normalized accuracy is 36.5% for E4 and 33.0% for the Transformer.
- FastWeight, a 16 KiB online memory, helps dense models but trailed plain MoE by 0.0017 BPB, so Kora v2 leaves it out.
- **Equal elapsed time, interpolated.** At 477.6 s, the Transformer had finished 131.8M targets and the dense FastWeight model had seen about 84.8M. Their probe BPBs were 1.0566 and 1.0299 respectively.

The [research log](docs/RESEARCH_LOG.md) gives the measured contrasts and limitations. Run `python -B benchmarks/replay.py` with NumPy to recompute the published document intervals without a corpus or accelerator. [Full-size figures](docs/README.md#diagrams) are available in both themes.

### Kora v2.7 upgrade, measured on 65.83M tokens

This shorter RX 7900 XTX cohort uses 256 MiB, 65,830,590 valid targets, the same packed example order, seed 4829 and validation documents. The first three runs used ROCm Pass 2 and the last three Pass 3. Architectures, MTP, learning-rate schedules and numerical implementations vary. Interpret the ladder as an observed sequence on one device. The [Wave 8 controls](kora_v27/rocm_pass3/README_ROCM.md) and [Wave 10–11 instructions](kora_v27/README.md) describe their separate runners.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v27_benchmarks_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v27_benchmarks_light.svg">
  <img alt="One RX training seed, 65.83M targets. Validation Mix BPB fell from Transformer 1.1066 on Pass 2 to v2.7 0.9786 on Pass 3. The speed panel uses separate fixtures." src="docs/diagrams/kora_v27_benchmarks_light.svg">
</picture>

| 65.83M tokens, RX 7900 XTX | What changed | Mix BPB ↓ | vs Transformer |
|---|---|---:|---:|
| Standard Transformer · P2 | 56.64M main + 3.67M draft | 1.1066 | baseline |
| Transformer + Kora optimizer · P2 | Same model with the D2 optimizer | 1.0520 | −4.93% |
| Frozen Kora v2 · P2 | 56.64M active / 103.82M stored, no draft | 0.9961 | −9.98% |
| Kora v2.5 · P3 | Wave 10 RX rerun | 0.9905 | −10.49% |
| Kora v2.6 · P3 | J3 tail schedule and gated averaging | 0.9864 | −10.86% |
| **Kora v2.7 · P3** | **J3 with D1–D4** | **0.9786** | **−11.56%** |

Kora v2.6 improved Mix by 0.00406 vs the RX v2.5 rerun. The Wave 11 archive reuses that Wave 10 J3 reference. D1–D4 reached 66,308 vs 65,374 steady tok/s for J3. Over the training loop including probes and SWA recording the rates were 66,031 vs 65,052 tok/s. The winner peaked at 4.41 GiB allocated and 5.037 GiB reserved. Neither speed measures inference or host memory.

| 65.83M tokens, 56.64M active params | Kora v2.6 | Kora v2.7 | Change |
|---|---:|---:|---:|
| Mix BPB ↓ | 0.9864 | **0.9786** | −0.0078 (95% CI −0.0088 to −0.0068) |
| Code BPB ↓ | 0.7216 | **0.7101** | −1.59% |
| Held-out Wiki BPB ↓ | 1.4503 | **1.4359** | −0.99% |
| Repeat-Rare BPB ↓ | 0.6952 | **0.6778** | −2.51% |
| HumanEval / MBPP reference-solution BPB ↓ | 0.8450 / 1.2090 | **0.8233 / 1.1592** | −2.57% / −4.12% |
| LAMBADA ↑ | 15.43% | **15.87%** | +0.45 pp |

- **Validation and selection.** English, Cosmopedia, code, Wiki and Repeat-Rare each favored D1–D4 over J3 in 5,000/5,000 paired document resamples. `p_better` is a bootstrap win fraction. SWA selection reused prefixes of 24 of 337 Mix documents. Excluding all 32 probe documents across four domains still gives −0.00766524 [−0.00872806, −0.00659422]. Selection among 16 candidates and variation across training seeds remain unaccounted for.
- **Conditional effects.** D1 alone gained 0.00498 BPB. D2 after D1+D3 gained 0.00232. D4 after D1–D3 gained 0.00066, with an interval spanning zero [−0.00155, +0.00026]. D5 worsened D1–D3 by +0.00111 and changed D1–D4 by only +0.000008.
- **SharedSemBank replacement.** With **D1–D5 fixed**, reallocating the bank to a larger n-gram table, dense FFNs and norm parameters raised Mix by +0.00356355 (0.97863 → 0.98219) and improved Wiki by −0.00663867. The 0.97862 D1–D4 winner lacks D5. Its comparison to that replacement changes two things. The mechanism behind the difference remains open.
- **One seed and a shrinking lead.** The raw validation-probe gap narrowed from −0.01848 to −0.01409. The windows [38%, 72%] and [68%, 100%] share step 3,758. Erosion was +0.00438 (+0.00556 with the shared point removed from the later window), above 0.0005. Downstream ARC-Easy raw improved 2.315 percentage points (exact two-sided McNemar p = 0.005105, or 0.0357 across seven tests by Bonferroni). This correction excludes model selection. Normalized ARC changed by −0.168 points.
- **Separate G4 comparison.** Wave 9 F0 → v2.5 scored 0.99680 → 0.99129 (−0.00551, 95% document interval [−0.00651, −0.00452]). RX T0 minus G4 T0 was −0.00020894. RX F0 minus Wave 7 G4 E4 was +0.00027202. The packed orders match where documented, while historical cache digests and execution stacks differ.
- **Where the observed gap fell.** The [T0 → T0+D2 → F0 path](benchmarks/kora_v2_local_256/) splits the 0.11048 Mix reduction into 49.4% and 50.6%. The second step changes routing, memory, execution and draft removal. Without F0 trained with the original T0 optimizer and a matched draft this split cannot identify causal shares.
- **Blackwell Pass 2.** A synthetic F0 test on G4 improved from 132.9K to 185.3K tok/s (1.394×), with 30 updates including 10 warmups. BF16 used no FP8. Absolute loss and relative gradient-norm errors were 0.00509 and 0.01863 against limits of 0.05 and 0.15. The isolated B16×4K FlashDualCopyDoc operation measured 7.93× speed and a 20.84× memory ratio. The [4K report](benchmarks/kora_v25_dream/blackwell_pass2_neon_4k.json) has no B16 parity result.
- **ROCm Pass 3.** In interleaved B6×A2 tests, F0 rose from 52.9K to 68.1K tok/s and v2.5 from 50.4K to 67.1K. Fast BF16 changes rounding and some routes. At 200 steps on seed 4829, v2.5 P3−P2 was +0.001152 BPB [+0.000272, +0.002020]. F0 gradient cosine reached −0.224272 after 20 independent steps. Five short fixed-order repeats do not establish equivalence. The [standalone strict trainer](kora_v27/rocm_pass3/README_ROCM_PASS3.md) matched the tested eager trajectory at about 22K tok/s.

## Kora v3.0 two-seed proof (Wave 14)

Wave 12 ([`kora_v28/`](kora_v28/)) tested tangential Epps-Pulley SIGReg on semantic reader queries, curing head collapse (`64/64` unique top-1 keys) and improving OOD Wiki (`−0.00245` BPB) while trailing v2.7 slightly on Mix (`+0.00089`). Wave 14 ([`kora_v30/`](kora_v30/README.md)) evaluated ten dynamics and iso-budget architecture interventions (`16` paired arms on `seed 4829` and `3` independent replication arms on `seed 9059`) on the same RX 7900 XTX `65.83M`-target arena (`103.82M` stored / `56.64M` active / `12.85 MB` BF16 KV).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v30_benchmarks_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v30_benchmarks_light.svg">
  <img alt="Kora v3.0 two-seed RX 7900 XTX proof across seeds 4829 and 9059, ROCm Pass 4 training speeds, and kora-rs-v27 CPU throughput" src="docs/diagrams/kora_v30_benchmarks_light.svg">
</picture>

- **Primary Champion — Kora v3.0-E (`V30_E2_E3_E4_E5`, zero inference cost):** Combines four training-only upgrades that vanish completely at export: (1) adaptive headwise semantic-bank SIGReg with a softplus hinge and active-gate reader weighting, (2) per-head `pointer.v` NorMuon paired with four-bucket spike-only `ZClip-4`, (3) hit-normalized adaptive Engram hash-table decay (`HashGuard`), and (4) symmetric KV-head NorMuon splits with a soft `0.50` two-stream projection balance and a scale-safe `3%` `[128, 4096]` Tri-SWA window.
- **Secondary Architectural Winner — `V5_BilinearCopyVerify` (`Bilinear Copy Verification`):** Replaces linear copy-value verification on `pointer.v` with bilinear content-agreement verification at zero net parameter, matrix FLOP, or KV cost (`68,894–69,048 tok/s`).

| Two-seed proof (`65.83M` tokens/seed) | Kora v2.7 (`4829` / `9059`) | **Kora v3.0-E (`4829` / `9059`)** | **2-seed pooled Δ vs v2.7 (95% CI, `p_beat`)** | `V5_BilinearCopyVerify` (`4829` / `9059`) | 2-seed pooled Δ vs v2.7 |
|---|---|---:|---|---:|---|
| Mix BPB ↓ | `0.97862` / `0.98293` | `0.97798` / **`0.97653`** | **`−0.00352`** `[−0.00415, −0.00287]`, `p = 1.000` | `0.97772` / `0.98070` | **`−0.00157`** (`p = 1.000`) |
| English / Cosmopedia / Code BPB ↓ | `1.22217` / `0.84160` / `0.71327` *(mean)* | **`1.21833` / `0.83935` / `0.70880`** | **`−0.00384` / `−0.00225` / `−0.00447`** (`p = 1.000`) | `1.22044` / `0.84021` / `0.71179` | `−0.00174` / `−0.00139` / `−0.00148` |
| Held-out Wiki OOD BPB ↓ | `1.43590` / `1.44251` | **`1.42738` / `1.43491`** | **`−0.00807`** (**`114/124` docs**, `p = 1.000`) | `1.43748` / `1.44477` | `+0.00192` (`44/124` docs) |
| Repeat-Rare BPB ↓ | `0.67779` / `0.68369` | **`0.67610` / `0.67541`** | **`−0.00499`** `[−0.00682, −0.00316]`, `p = 1.000` | `0.67810` / `0.67975` | `−0.00182` (`p = 0.976`) |
| Cross-seed spread (`|9059 − 4829|`) ↓ | `0.00431` | **`0.00145` (`2.97×` tighter)** | `−0.00286` | `0.00298` | `−0.00133` |
| LAMBADA exact ↑ | `15.87%` / `15.87%` | **`17.00%` / `16.05%`** | **`+0.65 pp`** (pooled McNemar **`p = 0.0093`**) | `16.79%` / `15.35%` | `+0.19 pp` (`p = 0.448`) |
| Individual seed verdict | Reference | `SCALE-WATCH` (`p=0.938`) / **`PROMOTE` (`p=1.000`)** | Zero erosion (`+0.00004` / `−0.00001`) | **`PROMOTE` / `PROMOTE`** (`p=0.975` / `1.000`) | Erosion `+0.00071` / `−0.00074` |

- **Super-additive synergy (`−0.003441 BPB`).** On `seed 4829`, the partial components lost individually (`+0.00084` for `pointer.v` HeadMuon + `ZClip-4`, `+0.00141` for KV-head NorMuon + stream balance, `+0.00055` for adaptive semantic SIGReg + `HashGuard`), yet together scored `0.97798` (`−0.00064`). Curing semantic-reader subspace collapse (`63.7–63.8 / 64` unique top-1 keys vs `22.4` on `v2.7` seed `9059`) while switching from global ZClip to four-bucket clipping unlocked a `3.40×`–`3.99×` lift in Layer 9 semantic gate activation, while soft `0.50` `mHC2` balance cleared `100% -> 0%` Layer 10 write-ceiling saturation and `HashGuard` reduced median Engram slot norms by `~10×`.
- **Negative controls & next step.** Centered vocabulary homeostasis with hinge Z-loss regressed late Mix (`+0.00035`, `KILL`) via a sharp step-`3221 -> 3758` jump, and forced semantic-gate scaling was the worst arm (`+0.00372`, `KILL`) due to noisy residual co-adaptation. Stacking `Bilinear Copy Verification` directly onto `pointer.v` HeadMuon caused a Head 0 sign inversion (`+0.00146` vs Kora v3.0-E); keeping `ZClip-4` without `pointer.v` HeadMuon is the direct Wave 15 follow-up. See the [Wave 14 final report](docs/kora_v30_wave14_final_report.md), [`kora_v30/`](kora_v30/README.md), and the [Wave 12 & 14 JSON archives](benchmarks/kora_v30_wave12_14/).

### Chinchilla saturation: `1 GiB unique` tournament (Modal B200)

Wave 14's `65.83M`-target RX arena trained at `1.16` tokens per active parameter (strongly undertrained). To test which dynamics and architectures survive true **Chinchilla saturation (`19.32` tokens per active parameter, `23.82` for looped)** before committing to a full `510M-A160M` pretrain, five iso-budget `direct`-layout arms (`25,427,085` stored / `13,630,605` active parameters, `6.55 MB` BF16 KV, `seed 4829`) ran across **`263,395,946` unique normalized tokens** (`8,045` steps, `0` document repeats) on parallel **NVIDIA B200** GPUs ([full 4-axis scorecards](benchmarks/kora_v30_wave12_14/scale_arena_u1024m_b200_s4829_scorecards.md), [JSON summary](benchmarks/kora_v30_wave12_14/scale_arena_u1024m_b200_s4829_summary.json)):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_chinchilla_1gib_tournament_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_chinchilla_1gib_tournament_light.svg">
  <img alt="1 GiB unique Chinchilla tournament (263.4M tokens, 19.32 tokens per active parameter on NVIDIA B200) and Flagship 510M-A160M Pass 5c live H100 and B200 qualification: Full GrandStack 0.94445 Mix BPB (-0.00286), Zero-Cost plus Bilinear Copy 11 of 11 wins (0.94568, 75.8% OOD Wiki), 326.8K B200 and 190.5K H100 WSD throughput, and Stage 4 RLVR 0 of 7,824 route flips" src="docs/diagrams/kora_chinchilla_1gib_tournament_light.svg">
</picture>

| Arm (`1 GiB unique`, `263.4M` tok, B200) | Mix BPB ↓ (`Δ` vs Base) | `p_beat` | OOD Wiki ↓ (`doc wins`) | Rare ↓ | ARC ↑ | Hella ↑ | PIQA ↑ | LAMB ↑ | HE / MBPP BPB ↓ | Steady tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`V27_Base`** *(baseline)* | `0.94731` | — | `1.40339` | `0.65301` | `35.86%` | `26.72%` | `57.24%` | `17.60%` | `0.7881 / 1.1045` | `226.5K` |
| `V30_E2_E3_E4_E5` *(with `E3` `pointer.v` HeadMuon)* | `0.94783` (`+0.00052`) | `0.149` | `1.40392` (`41.9%`) | `0.65557` | `36.83%` | `26.94%` | `56.47%` | `16.57%` | `0.7773 / 1.1051` | `208.8K` |
| **`V30_E2_E4_E5_ZC4_V5`** *(no `E3` split + `V5`, `Δ=0`)* | **`0.94568`** (**`−0.00163`**) | **`1.000`** | **`1.40005`** (**`75.8%`**) | **`0.65084`** | **`37.58%`** | `26.83%` | **`57.24%`** | **`17.64%`** | **`0.7733 / 1.1038`** | `208.9K` |
| **`EV_GrandStack`** *(`E1–E5 + V1–V5`, `Δ=0`, raw)* | **`0.94445`** (**`−0.00286`**) | **`1.000`** | `1.40175` (`64.5%`) | `0.65628` | `37.33%` | **`27.02%`** | `56.37%` | `17.08%` | `0.7777 / 1.1113` | `200.5K` |
| `L1_LoopCore2x` *(`−33.3%` stored, `23.82 t/a`)* | `0.96246` (`+0.01515`) | `0.000` | `1.42287` (`3.2%`) | `0.66358` | `35.86%` | `26.98%` | `56.53%` | `17.27%` | `0.8023 / 1.1312` | `226.9K` |

- **Four key saturated-horizon findings:**
  1. **Dropping `pointer.v` HeadMuon (`E3`) is decisive at saturation.** `V30_E2_E3_E4_E5` regressed on Mix (`+0.00052`), Rare (`+0.00256`), OOD Wiki (`41.9%`), and LAMBADA (`−1.03 pp`). Replacing `pointer.v` HeadMuon with `ZClip-4` + `V5_BilinearCopyVerify` (**`V30_E2_E4_E5_ZC4_V5`**, zero parameter/FLOP/KV overhead) beat or tied `V27_Base` across **all 11/11 metrics** (`95% CI [−0.00258, −0.00075]`, `p = 1.000`, `SemBank` `63.93/64` unique keys). Accordingly, `kora_510m_prod` keeps `pointer.v.weight` monolithic (`wd=0.03`) while retaining `E2 + ZClip-4 + E4 + E5`.
  2. **Wave 14's `V1–V5` architectures flip strongly positive at Chinchilla saturation.** **`EV_GrandStack`** achieved the lowest completed Mix BPB (**`0.94445`**, `−0.00286`, `95% CI [−0.00386, −0.00181]`, `p = 1.000`, `SemBank` `64.00/64`), beating `V27_Base` at every single one of the `12/12` trajectory checkpoints (`en −0.00191`, `cosmo −0.00353`, `code −0.00376`) even without SWA. Its only trade-offs (`Rare +0.00327`, `LAMBADA −0.52 pp`, `MBPP +0.00686`) match the `E3` HeadMuon signature; an unfinished follow-up removing `E1` and `E3` (`V30_VStack_E2_E4_E5_ZC4`) reached `probe = 1.02856` (`−0.00620 BPB` vs `V27_Base` at step `4,022` / `131.8M` tokens, ahead of `EV_GrandStack`'s `−0.00479`) before hitting the monthly Modal budget cap at step `4,500`.
  3. **Weight-tied looping (`L1_LoopCore2x`, `−33.3%` stored) is parameter-capacity bound at `23.82 tok/active_param`.** Its Mix gap widened monotonically across training (`+0.00654` at step `670` → `+0.01628` at step `8,045`, `slope +0.00516`, `KILL`), though ARC-Easy (`35.86%`) and HellaSwag (`26.98%`) stayed at baseline for 2/3 storage.

### ROCm Pass 4 (`RX 7900 XTX`, `gfx1100`)

[ROCm Pass 4](benchmarks/kora_v30_wave12_14/audit_rocm_pass4.json) compiles `58` wave32 kernels for `V27` (`67` kernels with Wave 14 `Kora v3.0-E` extensions; zero register spills, zero scratch, zero atomics, zero WDDM TDR resets) and delivers up to **`95,298 tok/s`** wall throughput on `103.8M` Kora v2.7 (`+40.8%` over Pass 3, `+89%` over Pass 2 Champion) and **`84,963 tok/s`** (`+30.0%` over Pass 3 `65,373 tok/s`, `43.10 ms` max graph) on full active-`E2+E3+E4+E5` `Kora v3.0-E`.

| Engine & profile (`B12×1024` / `B6×A2`, RX 7900 XTX) | Wall tok/s | vs Pass 3 | Max graph segment | Peak alloc / reserved | Quality / determinism gate |
|---|---:|---:|---:|---:|---|
| ROCm Pass 2 (`Kora v2.5 Champion`, `B6×A2`) | `50,351` | — | — | `6.43 GiB` res | Reference |
| ROCm Pass 3 (`V27` / `V30-E`, `B6×A2`) | `67,683` / `65,373` | baseline | — | `4.42 / 5.01 GiB` | Reference |
| **Pass 4 `V27 Strict graph8` (`B6×A2`)** | **`72,647`** | `+7.0%` | **`33.00 ms`** | `4.48 / 5.64 GiB` | **PASS (`4/4` gates, 3-seed max `0.000466`)** |
| Pass 4 `V27 Aligned graph4` (`B12×A1`) | `90,676` | `+34.4%` | `38.53 ms` | `7.31 / 8.13 GiB` | Exceeded at `seed 4831` (`0.002193`) |
| **Pass 4 `V27 Turbo graph4` (`B12×A1`)** | **`95,298`** | **`+40.8%`** | `38.14 ms` | `7.30 / 8.13 GiB` | Exceeded at `seed 4831` (`0.001609`) |
| **Pass 4 `V30-E Turbo graph4` (`B12×A1`, active `E2`)** | **`84,963`** | **`+30.0%`** | `43.10 ms` | `7.42 / 8.49 GiB` | `0` TDR, `0.0` leak, bitwise graph & resume (`Strict`) |

## Architecture: Kora v3.0 (510M-A160M)

The `510M-A160M` flagship stack (`kora_510m_prod/` + `kora_510m_posttrain/`) targets single-device `80–192 GiB` Hopper and Blackwell GPUs (`sm_90`, `sm_100`, `sm_120`). Full `10B–45B`-token pretraining has **not** been executed yet, while the entire training, resume, post-training, and sandboxing chain has been qualified both on CPU (`35/35` pretrain PASS, `9/9` post-train PASS) and live on **NVIDIA H100 80GB** and **NVIDIA B200**:

| Flagship `510M-A160M` Pass 5c (`131,072` tok/step, CUDA Graphs ON) | `1K` tok/s | `2K` tok/s | `4K` tok/s | WSD avg tok/s | Speedup vs initial | Peak VRAM | Step-14 loss parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **NVIDIA H100 80GB (`sm_90`, `accum=2`)** | **`199.0K`** | **`185.0K`** | **`178.7K`** | **`190.5K`** | **`3.82×`** | **`56.78 GiB`** *(from >79.2 OOM)* | `11.49684` vs `11.4981` |
| **NVIDIA B200 (`sm_100`, `accum=1`)** | **`346.2K`** | **`312.5K`** | **`299.7K`** | **`326.8K`** | **`6.55×`** | **`107.98 GiB`** *(−34.0 GiB)* | `11.49734` (`Δ=0.00027`) |

- **Pass 4 + Pass 5c (`Hyper-BF16`) kernel stack:** Combines persistent non-parameter `BF16Shadow` weight buffers (`refresh_bf16_shadow()` preserving CUDA Graph addresses), Dynamo-opaque `@torch.library.custom_op` wrappers with full-Block `torch.compile`, warp-shuffle-only (`num_warps=1`) fused Triton `triton_hc_read_rms`, `triton_hc_write_read_rms`, and `triton_depth_route`, exact 4-key differentiated `Semantic` re-scoring, coalesced 2D BF16 transpose-cast, and adaptive `--ce-chunk 8192`.
- **Live H100 post-training qualification ([audit](benchmarks/kora_v30_wave12_14/audit_510m_posttrain_h100_stage4.json)):** Verified Stage 2 `KoraFlash MTP` init/resume, Stage 3 `SFT` bit-exact resume (`5.78502369` / `5.87122917`), Stage 4 `Dr.GRPO RLVR` with speculative KoraFlash rollouts (`61/96` accepted, **`0 / 7,824` discrete MoE route flips**, **`5.25e-6` max logp replay error**, **`13.46 GiB` VRAM** under automatic IEEE FP32 replay), and Linux `libseccomp2` grading (`5/5 PASS`, including `HumanEval/129`, `MBPP/367`, and `import os` rejection).
- **Default dynamics & parameter contract:** Stores **`510,419,501` total / `160,064,045` active parameters** (`57 MiB` BF16 KV at `4K` context) and enables `--v30-dynamics` (`E2_AdaSemReg + ZClip-4 + E4_HashGuard + E5_HeadKV_StreamBalance`, keeping `pointer.v` monolithic after the `1 GiB unique` Chinchilla finding; `--no-v30-dynamics` restores legacy v2.7), keeping the 14-layer inference graph identical to `kora-v2.7plus-relu2`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v27_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v27_architecture_light.svg">
  <img alt="14-layer v2.7+ / v3.0-E sparse decoder with two streams, three memory paths and a separate KoraFlash drafter. Empirical arena measurements come from the 12-layer small arena." src="docs/diagrams/kora_v27_architecture_light.svg">
</picture>

The design combines five components. The architecture changes were evaluated at small scale. The production figures below are specifications or preflight estimates.

- **Sparse mixture of experts.** The design uses 14 layers at width 768 and 4K context, two dense layers, then one shared and two of 24 routed experts per layer. In [G4 proxy preflights](benchmarks/kora_v2_preflight/), the best tested B16×A2 sparse settings exceeded a 238.61M dense B4×A8 baseline by 37.6% and 52.9% at equal positions per update. At B4×A8 throughout, the advantages were 31.27% and 40.90%.
- **Tri-Memory.** Static Engram supplies hashed n-grams, SharedSemBank shares product-key memory across three layers, and CopyDoc copies earlier tokens in the document. v2.5 splits n-grams into eight subtables with skip-bigrams and adds separate verbatim and semantic copy heads. The [replacement test](#kora-v27-upgrade-measured-on-6583m-tokens) measures a specific capacity trade. E1 improved Repeat-Rare BPB by about 22% over T0 at 131.8M targets.
- **Multi-stream trunk.** Two streams use doubly stochastic hyper-connections, CanonConv, gated attention with 50% partial RoPE and depth checkpoints every three layers. DepthBackout uses three subtraction weights (layers 3, 6, 9) and one stream-mix scalar.
- **Optimizer and schedule.** At 131.8M targets, E1 minus E0 was −0.02958 Mix BPB. Both were sparse MoE models. The contrast combines the optimizer and 50% partial RoPE. v2.5 adds a 10× CanonConv learning rate, NorMuon on memory projections, memory-dropout annealing and a different gate initialization. J3 lowers the learning-rate floor to 4.5% of peak.
- **Training changes in v2.7.** The [small-arena checks](kora_v27/check_v27_cpu.py) cover parameters, counted matrix operations, nominal cache sizes and isolation on short synthetic inputs. They do not measure decode latency or exclude every form of leakage.
  - *Soft-centered vocabulary Sinkhorn* dampens low-norm rows and recenters the tied vocabulary after each update.
  - *Bounded control taper* applies decay to gate vectors, tapers boosted learning rates and pulls back large DepthRoute logits.
  - *Monotonic polish and triangular SWA* finish at 2% of peak LR. D3 retained 18 snapshots over steps 5,287–5,368 on the 256 MiB schedule. Three of five custom composite D3 arms chose an average, including the winner. The 128-step window cap sets no fixed snapshot limit.
  - *Disjoint ZClip* treats route and trunk gradients separately. D4 clipping adds no explicit host readback. The B6×A2 training loop retains nine explicit synchronizations per update and reads metrics.
- **Planned KoraFlash drafter.** The G4 proxy measured 11.7–12.8% higher throughput without joint MTP. A proposed 6.89M-parameter drafter would propose 2–8 tokens for parallel verification with rollback ([specification](docs/kora_v2_koraflash_spec.md)).

### Inside a Kora v3.0 sparse decoder block

Every routed layer processes two parallel residual streams (`Stream 0` local/syntax and `Stream 1` deep/semantic) through Sinkhorn-exact `mHC2` mixing, 4-tap BOS-reset `CanonConv`, gated GQA with `QK-Norm`, 50% `Partial RoPE` and `V0` value residuals, a parallel shared + Top-2 sparse `ReLU²` MoE branch, and a stride-3 `DepthRoute` / `DepthBackout` bus:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v30_decoder_block_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v30_decoder_block_light.svg">
  <img alt="Inside one Kora v3.0 sparse decoder block: two-stream mHC2 residual rails, 4-tap BOS-reset CanonConv, GQA with QK-Norm, 50% Partial RoPE, V0 value residual and OutputGate, parallel shared ReLU-squared FFN plus Top-2 sparse MoE, and stride-3 DepthRoute with DepthBackout" src="docs/diagrams/kora_v30_decoder_block_light.svg">
</picture>

### How Tri-Memory works across three timescales

Kora splits memory into three orthogonal mechanisms so sparse MoE capacity focuses on reasoning rather than rote memorization: `O(1)` hashed n-grams (`SkipHashEngram`), shared Cartesian product-key memory (`SharedSemBank`, cured to `64/64` active keys in v3.0), and document-scoped pointer copying (`DualCopyDoc` with detached `ConfidenceGuard`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_tri_memory_mechanics_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_tri_memory_mechanics_light.svg">
  <img alt="How Kora Tri-Memory works across three orthogonal timescales: O(1) SkipHashEngram n-gram hashing, SharedSemBank LatinXOR product-key semantic memory cured to 64 of 64 active keys, and DualCopyDoc pointer-generator copying with detached ConfidenceGuard merged via P(y) = (1 - lambda) P_vocab + lambda P_copy" src="docs/diagrams/kora_tri_memory_mechanics_light.svg">
</picture>

### How Kora v3.0-E trains at zero inference cost

The four interacting Kora v3.0-E training controllers cure semantic key collapse, remove `mHC2` ceiling saturation, and eliminate late-tail erosion during optimization — then disappear cleanly at export, leaving an identical `KORA2` binary with zero inference overhead:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v30_training_dynamics_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v30_training_dynamics_light.svg">
  <img alt="How Kora v3.0-E achieves multi-seed quality gains at zero inference cost: four interacting training-time controllers form a super-additive optimization loop (-0.00344 BPB synergy) and drop away cleanly across the export boundary into an identical KORA2 inference binary" src="docs/diagrams/kora_v30_training_dynamics_light.svg">
</picture>

See the [architecture freeze and proxy budgets](docs/kora_v2_architecture_freeze.md), [Hopper/Blackwell 510M pretrainer (`35/35` CPU PASS + live H100/B200)](kora_510m_prod/README_510M.md), [510M post-training pipeline (`9/9` CPU PASS + live H100)](kora_510m_posttrain/README_POSTTRAIN.md), [Kora v3.0 arena (`15/15` CPU PASS)](kora_v30/README.md), and [ROCm reproduction guide](kora_v27/README.md).

## Kora-150M: shipped weights (Kora v1)

The shipped dense decoder has 16 layers, width 768, GQA 12/4, 2,048 positions and a 32,768-token BPE vocabulary. It stores 189,108,388 parameters including a one-step draft (180,453,668 without it). The Base and Instruct headers record 10,003,415,040 and 100,663,296 tokens. Their reported 41.5-hour and 35-minute training times lack full timing logs. The [RLVR report](benchmarks/kora_150m_rlvr_summary.json) records 120 updates in 1,082.53 s on G4.

[GitHub Releases v0.1.0](https://github.com/SizRex/kora/releases/tag/v0.1.0) provides nine KORA1 images, CPU and Vulkan executables, and [checksums](https://github.com/SizRex/kora/releases/download/v0.1.0/SHA256SUMS.txt). **The tag points to Pass 1 (`23d85db`).** The current `kora-rs-windows-x86_64-vulkan.exe` corresponds to [Pass 2 sources at `4eb377e`](https://github.com/SizRex/kora/commit/4eb377eca8ad1e94b65c108d7ecc184d56ba2a8c), SHA-256 `1e99df6082926ffbf209251be13f9958ad9e05bc8f228a7b0a6faa9be72c62b9`. The next release should pin Pass 2 sources under a separate immutable tag. See [binary provenance](kora_rs/README_VULKAN.md#release-provenance).

The [model card](MODEL_CARD.md) covers training inputs and usage limits. RLVR enabled [KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Commercial rights for the resulting weights need separate review.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v1_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v1_architecture_light.svg">
  <img alt="The Kora v1 (Kora-150M) architecture: a 16-layer dense SwiGLU decoder with Tri-Memory v1, DepthRoute and a joint MTP draft head" src="docs/diagrams/kora_v1_architecture_light.svg">
</picture>

Code pass@1 uses greedy decoding and a Linux `libseccomp2` sandbox. Base used completion prompts, SFT and RLVR used chat. Reference-solution BPB in the small arenas is a different metric. The [13-gram filter](kora_150m/README.md#decontamination--validation) covered named code and choice benchmarks. GSM8K and WikiText were outside that initial list. GSM8K exclusions were added at RLVR.

| Benchmark | Base | Instruct (SFT) | RLVR | Notes |
|---|---:|---:|---:|---|
| HumanEval pass@1 (164) ↑ | 0.61% (1) | 12.80% (21) | **15.24% (25)** | +4 tasks over SFT, not significant (p ≥ 0.125) |
| MBPP pass@1 (500) ↑ | 2.60% (13) | **23.80% (119)** | 23.60% (118) | −1 task (p = 1); see caveat 1 |
| GSM8K pass@1 (1,319) ↑ | — | 8.57% (113) | **12.59% (166)** | +53 tasks, McNemar p < 0.002; see caveat 2 |
| ARC-Easy, acc / norm ↑ | **54.71%** / 47.81% | 51.35% / 48.44% | 51.30% / **48.61%** | |
| ARC-Challenge, acc / norm ↑ | 23.63% / **26.88%** | 22.18% / 24.40% | — | |
| HellaSwag, acc / norm ↑ | 30.31% / **33.86%** | 30.07% / 33.12% | — | |
| PIQA, acc / norm ↑ | **62.40%** / 61.81% | 61.10% / 59.79% | 61.37% / 60.17% | |
| BoolQ, acc / norm ↑ | 50.21% / 61.96% | 52.91% / 61.47% | — | Below the 62.17% always-"yes" baseline |
| LAMBADA, full-word exact ↑ | **31.05%** | 30.51% | — | |
| WikiText-103 perplexity ↓ | **19.02** | 25.00 | 25.17 | |
| MTP draft acceptance | 88.5% | 91.7% / 94.1% | 92.3% / 93.8% | Bit-exact; HumanEval / MBPP runs for SFT and RLVR |

<a id="caveats-v1"></a>

**Caveats**

1. **MBPP protocol.** Kora's prompt includes every assertion in `test_list` (following Austin et al.); the BigCode Evaluation Harness shows one, so MBPP scores from different protocols are not directly comparable.
2. **GSM8K verifier.** SFT vs RLVR (8.57% → 12.59%) uses the [strict exact-rational verifier](kora_rlvr/rlvr_verify.py). An [older lenient extractor](benchmarks/kora_150m_g4_gsm8k_eval.json) yielded 154/1,319 for Instruct BF16 and 139/1,319 for Q8. The [aggregate comparison](benchmarks/kora_150m_rlvr_comparison.json) lacks item masks. The two-sided exact McNemar p bounds above cover all feasible answer overlaps, with GSM8K p ≤ 0.00180029, HumanEval p ≥ 0.125 and MBPP p = 1.
3. **Paired numbers.** Instruct ARC-Easy and PIQA come from the paired SFT vs RLVR evaluation; the standalone Instruct report gives 51.18% and 61.21%. Scored with the base LM distribution alone, without the CopyDoc mixture, ARC-Challenge reaches 28.33% normalized.
4. **External context.** The [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) and [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) cards report 2T and 4T pretraining tokens. The 135M card lists 42.1 HellaSwag and 68.4 PIQA. The [Qwen2.5 family](https://qwenlm.github.io/blog/qwen2.5/) used up to 18T. These third-party results use their own protocols. No common-harness comparison was run here.

## kora-rs: native inference engine

[`kora-rs`](kora_rs/) reads one memory-mapped file with weights, configuration and tokenizer. Backends include AVX2 / AVX-512 CPU, Vulkan through wgpu (measured on AMD) and CUDA with CUDA Graphs. It supports BF16, Q8 and Q4_0, speculative decoding, seeded sampling and an OpenAI-compatible HTTP/SSE server.

**Decode speed, Kora-150M (tok/s)**

| Backend | Hardware | Weights | Greedy, batch 1 | MTP, batch 1 | Batched greedy |
|---|---|---|---:|---:|---:|
| PyTorch eager (reference) | A100-80GB | BF16 | 32.6 | 44.7 | — |
| kora-rs CPU¹ | Ryzen 7 9800X3D, 8 threads | Q8 | 351.2 | — | 946.6 (batch 32) |
| kora-rs CPU¹ | Ryzen 7 9800X3D, 8 threads | Q4_0 | 519.0 | — | 1,113.9 (batch 32) |
| Vulkan² · standard prefix | RX 7900 XTX | Q8 | 2,410.9 | 3,557.5 | 22,045 (batch 32) |
| Vulkan² · text prompt | RX 7900 XTX | Q8 | 2,386.3 | **3,598.0** | — |
| Vulkan² · standard prefix | RX 7900 XTX | Q4_0 | 3,659.0 | 4,318.9 | 22,368 (batch 32) |
| Vulkan² · text prompt | RX 7900 XTX | Q4_0 | 3,559.6 | **4,946.3** | — |
| kora-rs CUDA + Graphs³ | A100-80GB | BF16 | 459.0 | 607.1 | 9,073.8 (batch 32) |
| kora-rs CUDA + Graphs³ | G4 Blackwell | BF16 | 544.9 | 748.9 | 22,038.5 (batch 64) |
| `kora-rs serve`, OpenAI API³ | G4 Blackwell | Q4_0 | — | 824.5 | — |

1. [Step 10 CPU rates](benchmarks/kora_rs_step10_cpu.json) use synthetic 189.1M weights. CPU MTP rates are omitted here because the draft accepted zero proposals.
2. [Vulkan Pass 2 medians](kora_rs/audit_vulkan_pass2_clean.json) use trained RLVR weights, three timed repetitions, 64 generated tokens at B1 and 384 per lane at B32. Compare greedy and MTP within each prefix. Text-prompt acceptance was 85.3% for Q8 and 88.2% for Q4_0. The `bench.bit_exact` flag compares ordinary to speculative IDs on the chosen backend. The timing report lacks per-run CPU hashes.
3. [A100](benchmarks/kora_rs_a100_bench.json) and [G4](benchmarks/kora_rs_g4_bench.json) CPU/CUDA checks cover their tested IDs and modes. The [824.5 tok/s serving figure](benchmarks/kora_rs_g4_step10_q4_eval.json) is decode telemetry for one 96-token answer with matching SSE and JSON output and 97.9% MTP acceptance.

**Quantization quality** (HumanEval 164 and MBPP 500, `libseccomp2` sandbox on G4)

| Weights (file size) | Instruct, HumanEval / MBPP | RLVR, HumanEval / MBPP | Takeaway |
|---|---:|---:|---|
| BF16 (362 MiB) | 12.80% / 23.80% | **15.24%** / 23.60% | Full-precision reference |
| **Q8 (184 MiB)** | **13.41% / 24.20%** | — | No observed drop on these two Instruct code runs |
| Q4_0 (102.8 MiB) | 8.54% / 18.40% | 9.76% / 19.40% | Clear 4-bit drop at this model size; fastest on CPU |

CUDA currently unpacks Q8 and Q4_0 to FP32 on the device, so quantization saves disk space and CPU time but not CUDA VRAM; the Vulkan backend keeps weights packed. `kora-rs serve` has a single inference worker with a bounded FIFO queue, so it handles one request at a time.

**Quick start**

```bash
cd kora_rs
curl -fLO https://github.com/SizRex/kora/releases/download/v0.1.0/kora-150m-rlvr-q8.bin
printf '%s  %s\n' 59195d14acb334a6da4fed18fada20b985aaa6d6d4a2ec93ea168f002950f4de kora-150m-rlvr-q8.bin | sha256sum --check - || exit 1
cargo build --release --locked
./target/release/kora-rs chat --device cpu --model kora-150m-rlvr-q8.bin --spec --hide-think
```

For local HTTP serving after exiting chat, use `./target/release/kora-rs serve --device cpu --model kora-150m-rlvr-q8.bin --spec --hide-think`. Optional builds below replace the same executable. Choose the appropriate backend from `kora_rs/` after verifying the model.

```bash
# Vulkan
cargo build --release --locked --features vulkan
./target/release/kora-rs chat --device vulkan --model kora-150m-rlvr-q8.bin --spec --hide-think
```

```bash
# CUDA with an installed toolkit
KORA_CUDA_ARCH=auto cargo build --release --locked --features cuda
./target/release/kora-rs chat --device cuda --model kora-150m-rlvr-q8.bin --spec --hide-think
```

The [kora-rs README](kora_rs/README.md) documents the CLI and HTTP API; the [native GPU notes](kora_rs/README_VULKAN.md) cover Vulkan setup and every measurement.

### `kora-rs-v27`: sparse-MoE CPU engine (Phase 2)

[`kora-rs-v27`](kora_rs_v27/README.md) is a standalone `1.51 MB` (`1,515,008`-byte) pure-Rust CPU engine for Kora v2.5–v3.0 sparse-MoE `KORA2` images with AVX-512F/BW, AVX2/FMA and scalar kernels, zero heap allocations inside decode loops, a native ByteLevel BPE tokenizer (`510/510` exact Hugging Face match), an OpenAI-compatible HTTP/SSE server, and one-proposal `KoraFlash --spec` verification.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_rs_decoder_speculative_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_rs_decoder_speculative_light.svg">
  <img alt="Native Rust CPU decoder kora-rs-v27 zero-allocation AVX-512 sparse MoE decode pipeline (B1 fused Shared plus Top-2 MoE and B8-B32 expert-grouped dispatch) and KoraFlash lossless 2-slot masked verification island with 4th temporary Canon lag slot rollback" src="docs/diagrams/kora_rs_decoder_speculative_light.svg">
</picture>

| Model (Ryzen 7 9800X3D, AVX-512, 6 threads) | Storage | Greedy B1 (tok/s) | Prefill B1 (tok/s) | B8 / B16 / B32 (tok/s) | Peak RSS (B1) |
|---|---|---:|---:|---:|---:|
| `103M` trained (`Kora v2.7` / drop-in `v3.0-E`) | **Q4_0** (`65.58 MB`) | **`4,248.1`** | **`9,042.5`** | `4,703.9` / **`5,482.4`** / `5,378.4` | **`69.95 MiB`** |
| `103M` trained | Q8_0 (`107.88 MB`) | `1,929.2` | `5,931.0` | `3,739.9` / `3,921.1` / `4,029.9` | `116.04 MiB` |
| `103M` trained | BF16 (`208.48 MB`) | `851.4` | `4,937.8` | `2,488.0` / `2,717.2` / `2,945.5` | `211.92 MiB` |
| `510M-A160M` synthetic | **Q4_0** (`313.14 MB`) | **`2,024.3`** | **`3,907.8`** | `1,732.6` / `1,477.8` / `2,075.4` | `303.68 MiB` |
| `510M-A160M` synthetic | Q8_0 (`523.94 MB`) | `759.7` | `2,249.4` | `855.2` / `1,410.8` / `1,565.4` | `515.05 MiB` |

- **Drop-in `Kora v3.0-E` parity:** Exporting trained `Kora v3.0-E` (`seed 4829`) directly into `Q4_0` `KORA2` (`65,578,368` bytes, `296` tensors) matches PyTorch `Q4_0` across `64/64` greedy positions (`max_logit_diff = 9.78e-6`, `max_prob_diff = 8.05e-6`, `0.0` prefill/decode and cross-BOS diffs; see [Wave 14 final report](docs/kora_v30_wave14_final_report.md) and [Phase 2 CPU audit](kora_rs_v27/audit_kora_rs_v27_phase2.json)).

```bash
cd kora_rs_v27
cargo test --locked
cargo build --release --locked
```

### `kora-rs-burn`: pure-Rust Vulkan trainer & Kora v4.0 Hybrid-Loop

[`kora_rs_burn/`](kora_rs_burn/README.md) ports the complete Kora v3.0 pretraining, Stage 2–4 post-training, 4-domain evaluation, OpenAI SSE streaming, and `KORA2` export stack to pure Rust (**Burn `0.22.1` + CubeCL `0.11.4`**, zero PyTorch/ROCm/C++) with **15 fused SPIR-V GPU kernel families** (including Wave64 F16 CMMA FlashGQA, streaming `O(B*T)` DualCopyDoc + Witness, zero-atomic MoE dispatch, factored Sinkhorn/NorMuon/AdamW, and a 12-kernel chunked WY Grouped Gated DeltaNet with `<= 15.38 KiB` LDS and exact `0.00e0` cross-BOS resets).

On one RX 7900 XTX (`F16`, `0` overflow retries):
- **Training throughput:** **`97.6K` peak** (`86.3K` avg) synthetic Arena25M (`6.72×` over baseline), **`71.4K–76.7K tok/s`** on real `1 GiB unique` `V_Stack` (**`+43%` faster than PyTorch ROCm + HIP graphs** `49.8K`), and **`20.5K` peak / `19.8K` E2-active** on Flagship `510M-A160M` @ 4K **without `--grad-ckpt`** (`13.80 GiB` in-use VRAM).
- **Kora v4.0 Hybrid-Loop2-V4A (two-seed `1 GiB unique` probe, `600` steps = `19.66M` tokens, [`comparison.md`](benchmarks/kora_rs_burn_v40_report/comparison.md)):** combines `3:1` Grouped Gated DeltaNet (`SiLU` Q/K feature map + ICLR 2025 Householder `beta in (0, 2)`) with an iso-stored `2×` middle core (`18` effective layers at `25.44M` weights) reusing `V4` value anchors, beating `Kora v3.0` on **all 12/12 domain×seed checks** while shrinking 4K live KV cache by **`−57.5%`** (`−74.4%` for `12L` Hybrid, verified to `0.00e0–2.98e-8` in `KoraKvCache`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v40_hybrid_loop_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v40_hybrid_loop_architecture_light.svg">
  <img alt="Kora v4.0 Hybrid-Loop Architecture: 3:1 Grouped Gated DeltaNet with Householder reflection beta in (0, 2) and iso-stored 2x recurrent core (18 effective layers from 12 stored layers at 25.44M weights), cutting live 4K FP32 KV cache by 57.5 percent to 74.4 percent" src="docs/diagrams/kora_v40_hybrid_loop_architecture_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v40_burn_benchmarks_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v40_burn_benchmarks_light.svg">
  <img alt="Kora v4.0 Hybrid-Loop two-seed 1 GiB proof (1.2595 vs 1.2637 Mix BPB, -0.0105 OOD Wiki, 12 of 12 wins) and pure-Rust Burn/CubeCL Vulkan optimization ladder on RX 7900 XTX (14.5K to 97.6K tok/s, +43% over PyTorch ROCm on real 1 GiB V_Stack, and Flagship 510M-A160M at 20.5K local Vulkan without gradient checkpointing)" src="docs/diagrams/kora_v40_burn_benchmarks_light.svg">
</picture>

| Model (`1 GiB unique`, `600` steps, RX 7900 XTX) | Seed | 4K Trunk KV | Stored / Active | Mix BPB ↓ | Prod BPB ↓ | EN ↓ | Cosmo ↓ | Code ↓ | OOD Wiki ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard Dense Transformer (`12L`) | `4829` | `48.00 MiB` | `10.10M / 10.10M` | `1.5195` | `1.4714` | `1.6910` | `1.3487` | `1.4158` | `2.0866` |
| `Kora v3.0 V_Stack` Control (`12L`) | `2-seed` | `48.00 MiB` | `25.43M / 13.63M` | `1.2637` | `1.2112` | `1.4742` | `1.1494` | `1.0221` | `1.6456` |
| `Kora v4.0 Hybrid` (`12L`, `3:1` DeltaNet) | `2-seed` | **`12.28 MiB (−74.4%)`** | `25.44M / 13.64M` | `1.2631` | `1.2108` | `1.4729` | `1.1503` | `1.0209` | `1.6480` |
| **`Kora v4.0 Hybrid-Loop2-V4A` (`18L`)** | **`2-seed`** | **`20.41 MiB (−57.5%)`** | **`25.44M / 13.64M`** | **`1.25955`** (`−0.00415`) | **`1.2071`** (`−0.00405`) | **`1.46925`** | **`1.14505`** | **`1.0195`** | **`1.63505`** (`−0.01050`) |

```bash
cd kora_rs_burn
cargo test --release --lib
cargo test --release --test integration_parity
cargo run --release -- audit-kernels
```

## Repository map

- [`kora_150m/`](kora_150m/): Kora v1 model, data pipeline, pretraining and SFT trainer, evaluation suite and `libseccomp2` Python sandbox.
- [`kora_rlvr/`](kora_rlvr/): RLVR post-training (Dr. GRPO + DAPO) with verifiable Python and math rewards.
- [`kora_rs/`](kora_rs/): the Kora-150M Rust inference engine (CPU, Vulkan, CUDA) and its OpenAI-compatible server.
- [`kora_rs_v27/`](kora_rs_v27/README.md): Phase 2 pure-Rust AVX-512/AVX2 Sparse-MoE engine for `KORA2` checkpoints (103M & 510M-A160M), native BPE, `KoraFlash --spec`, and OpenAI HTTP/SSE server.
- [`kora_rs_burn/`](kora_rs_burn/README.md): pure-Rust Burn `0.22.1` + CubeCL `0.11.4` Vulkan/CPU pretrainer, post-trainer (Stages 2–4), O(1) DeltaNet KV-cache inference/SSE server, 15 fused SPIR-V kernel families, `Kora v4.0 Hybrid-Loop`, and [12 architecture & kernel design papers](kora_rs_burn/docs/architecture_proposals/README.md).
- [`kora_v2/`](kora_v2/), [`kora_v21/`](kora_v21/), [`kora_v22/`](kora_v22/), [`kora_v23/`](kora_v23/): ablation waves 1–4, the dense architecture arenas and the matched Transformer control.
- [`kora_moe/`](kora_moe/), [`kora_v2_frontier/`](kora_v2_frontier/), [`kora_v2_freeze/`](kora_v2_freeze/): waves 5–7, the sparse MoE, optimizer and FastWeight arenas and the Kora v2 freeze.
- [`kora_v25/`](kora_v25/): wave 9, the Kora v2.5 arena and the Blackwell `sm_120` Triton training kernels.
- [`kora_v27/`](kora_v27/README.md): waves 10–11, the Kora v2.6 and v2.7 training arms and runners, and [ROCm Pass 3](kora_v27/rocm_pass3/README_ROCM_PASS3.md), the RX 7900 XTX trainer with its HIP kernels.
- [`kora_v28/`](kora_v28/): wave 12, hinged tangential SIGReg (`SR1–SR3`) and CPU verification (`audit_v28_cpu.json`).
- [`kora_v30/`](kora_v30/README.md): wave 14 (`Kora v3.0`), two-seed `E1–E5` / `V1–V5` suite, `ZClip-4`, `AdaSemReg`, `HashGuard`, `HeadKV`, and `15/15` Stage-0 CPU audit (`audit_v30_cpu.json`).
- [`kora_510m_prod/`](kora_510m_prod/README_510M.md): `510M-A160M` Hopper/Blackwell (`sm_90`/`sm_100`/`sm_120`) Pass 5c flagship pretrainer defaulting to `E2 + ZClip-4 + E4 + E5` zero-inference-cost dynamics (`35/35` CPU PASS; `326.8K` B200 / `190.5K` H100 WSD tok/s verified live).
- [`kora_510m_posttrain/`](kora_510m_posttrain/README_POSTTRAIN.md): flagship post-training pipeline (Stage 2 `KoraFlash` MTP, Stage 3 SFT, Stage 4 Dr.GRPO RLVR, paired evaluation, `seccomp`/Windows Job sandbox; `9/9` CPU PASS + live H100 Stage 2–4 & `libseccomp2` verified).
- [`benchmarks/`](benchmarks/): raw JSON reports and paired bootstrap confidence intervals, including [Wave 10–11 & Pass 3](benchmarks/kora_v27_wave10_11/), [Wave 12–14, ROCm Pass 4, `1 GiB unique` Chinchilla & H100 audits](benchmarks/kora_v30_wave12_14/), and [Kora v4.0 Hybrid-Loop two-seed report & SVGs](benchmarks/kora_rs_burn_v40_report/comparison.md).
- [`docs/`](docs/README.md): an [index](docs/README.md) of every design note, including the [research log](docs/RESEARCH_LOG.md), the [Wave 14 final report](docs/kora_v30_wave14_final_report.md), the [Kora v2 architecture freeze](docs/kora_v2_architecture_freeze.md), the [KoraFlash spec](docs/kora_v2_koraflash_spec.md), and the Blackwell kernel audits.

## Acknowledgments

Huge thanks to **Google** / **Google Colab** (A100-80GB and G4 Blackwell) and **Modal** (H100-80GB and B200) for making high-memory cloud GPUs accessible to independent builders. Without them, training a custom architecture from scratch, qualifying custom Hopper/Blackwell Triton kernels, and running controlled Chinchilla-saturated ablation tournaments as an indie project would not have been possible.

## License

[MITNC-1.0](LICENSE) is a source-available license with an Anthropic / Claude exclusion. It explicitly covers Kora software, documentation and model weights. Third-party terms remain separate. Review the [model card and KodCode attribution](MODEL_CARD.md) and [binary dependency notices](kora_rs/THIRD_PARTY_NOTICES.md) before redistribution.
