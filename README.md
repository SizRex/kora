# Kora

Kora is a family of small language models built from scratch on single GPUs. **[Kora-150M (v1)](#shipped-weights-kora-150m-kora-v1) is the model you can download today.** It is a dense decoder pretrained on 10 billion tokens.

Kora v2 through v5.0 are research models. They combine multi-timescale memory with a sparse mixture of experts (MoE) that selects specialized networks for each token. **Kora v5.0 Lean-A** upgrades v4.0 Hybrid-Loop with channel-wise Kimi KDA DeltaNet, two shared global KV banks (`−82.5%` 4K KV vs v3.0), zero-centered RMSNorm, iso-parameter FFN reinvestment (removing `SharedSemBank` and `E2`), and opt-in Ouro adaptive early-exit.

[Download v0.1.0](https://github.com/SizRex/kora/releases/tag/v0.1.0) · [Architecture](#how-kora-works) · [Benchmarks](#benchmarks--scaling) · [Rust engines](#native-rust-engines) · [Research log](docs/RESEARCH_LOG.md) · [Docs](docs/README.md)

## At a Glance

- **Released weights.** Choose Base, Instruct or RLVR. The last uses verifiable rewards and solved 25 of 164 HumanEval tasks.
- **Sparse models.** At 60.31M active parameters, Kora v2 used 10.01% fewer bits per byte than the dense Transformer on the same validation mix.
- **Latest experiment.** **Kora v5.0 Lean-A** reached **1.25716 Mix BPB** and **1.63038 OOD Wiki BPB** across two seeds (`−0.00656` Mix / `−0.01519` OOD Wiki vs v3.0, `−0.00237` Mix vs v4.0), cutting 4K live KV cache by **82.5%** (`8.41 MiB` vs `48.00 MiB`) while running `+12.5%` faster than v4.5 Full (`44.8K tok/s`).
- **Flagship & mid-tier training.** The 510M model averaged 190.5K tokens/s on H100 and 326.8K on B200 in Pass 5c hardware tests. On a single local RX 7900 XTX, the zero-dependency pure-Rust AMD HIP + NVIDIA CUDA engine ([`kora-rs-hip`](kora_rs_hip/README.md)) reaches **80.6K tok/s** on Arena 25M (`1.80×` Vulkan), **44.2K tok/s** (`45.1K` peak) on **Kora-150M** @ 4K (`143.8M` stored / `52.0M` active, `2.02×` Vulkan), and **18.2K tok/s** (`16.5K` with `--grad-ckpt` in `12.37 GiB`) on Flagship 510M @ 4K (`2.00×` Vulkan). Live 4K RX 7900 XTX runs verified all five pipeline stages end-to-end: **Kora-150M v5.0 Ouro** reached **0.8314 Mix BPB** (**0.6183 Code**, **1.1484 OOD Wiki**) at `500M` tokens, dropped `val_ksft` `1.7785 → 1.4147` in 1-epoch SFT (solving **20% [2/10]** held-out Python `acecode` sandbox tasks greedy pass@1), and completed live Stage 4 Dr.GRPO RLVR (`0` MoE route flips); **Flagship 510M v5.0 Ouro** beat fixed `Loop2` across 15/15 OOD Wiki checkpoints (`1.1636` vs `1.1674`) and 6/6 SFT checkpoints at `235.9M` tokens (`0.7927` Burn production BPB). Full multi-billion-token pretraining remains pending for v2–v5.0.

| Version roadmap | What it is | Evidence available |
|---|---|---|
| **Kora v1 · Shipped** | Kora-150M, 189.1M parameters including its draft model | [Weights and model card](MODEL_CARD.md) |
| **Kora v2–v3.0 · Sparse MoE** | Expert routing and Tri-Memory | Controlled experiments on smaller models |
| **510M-A160M · Flagship** | 510M stored parameters, 160M active per token (32K vocab) | H100/B200 training & post-training tests, local 4K Vulkan gate |
| **Kora v4.0 · Hybrid-Loop** | 3:1 Gated DeltaNet + 2× recurrent core (12 stored → 18 eff. L) | Two-seed 1 GiB RX 7900 XTX runs (`1.25953` Mix BPB) |
| **Kora v4.5 / v5.0 · Lean-A** | Channel-wise KDA + 2 Shared Global KV banks + zero-centered RMSNorm + iso-param FFN (no SemBank/E2) + Ouro adaptive early-exit + `Kora-150M` (`143.8M/52.0M`) | Two-seed 1 GiB (`1.25716` Mix, `−82.5%` 4K KV), `500M` Kora-150M (`0.8314` Mix, `20%` Python sandbox), `236M` 510M Ouro A/B, live Stages 1–5 |

## Kora vs a Standard Transformer

> **How to Read the Charts & Colors**
>
> - **Lower BPB is better.** Bits per byte measure how well the model predicts text. Mix weights English web text at 45%, Cosmopedia at 30% and code at 25%.
> - **Compare raw BPB only within the same arena and token budget.** The 1 GiB probe (19.7M tokens), RX (65.8M), G4 (131.8M) and B200 (263.4M) runs have different baselines. A larger gain can still leave a higher final BPB.
> - **Charts** use gray for the reference, blue for intermediate models or domain gains, green for the best result or main gain, amber for other hardware or trade-offs, and red for regressions or rejected runs.
> - **Architecture diagrams** use neutral tones for the main path and normalization, blue for sequence mixing (GQA or DeltaNet), amber for sparse experts, CopyDoc or speculative decoding, and green for memory, KV savings or the loop.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_vs_transformer_dark.svg"><img src="docs/diagrams/kora_vs_transformer_light.svg" alt="Dense and Kora validation scores in three separate experiments on RX 7900 XTX and G4 Blackwell."></picture>

Read each panel against its own Transformer baseline. The top panel tests v4.0 on a short sample, the lower left follows v2 through v3.0 on the RX 7900 XTX, and the lower right matches active parameter counts on G4.

| Training budget | Transformer Mix BPB | Kora Mix BPB | What was matched |
|---|---:|---:|---|
| 131.8M · G4 | 1.03772 | **0.93385** · v2 | 60.31M active each, including the draft |
| 19.7M · RX, 1 GiB probe | 1.51950 | **1.25716** · v5.0 Lean-A | Same tokens, different sizes and seed counts |

The G4 pair used the same tokenizer, example order and draft size. Kora used 13.36% fewer [counted operations per token](docs/README.md#g4-controls), excluding routing and memory traffic.

## How Kora Works

### Sparse MoE + 3:1 Kimi KDA & Shared Global KV (Kora v5.0 Lean-A)

In a dense Transformer layer, every token uses the same feed-forward network. In each routed **Kora v5.0 Lean-A** block, a token uses an expanded iso-parameter shared FFN plus two of twelve experts (16×640 on Kora-150M, 24×864 on Flagship 510M). **v5.0 keeps 100% of the sparse MoE blocks**, upgrades 9 of 12 layers to 64-channel **Kimi KDA** DeltaNet, collapses global GQA KV into **two Shared Global KV banks** (`L3` and `L7` reused by `L11`, cutting 4K trunk KV by **82.5%** to `8.41 MiB`), switches norms to **Zero-Centered RMSNorm**, removes `SharedSemBank`/`E2` to expand FFN width, and adds opt-in **Ouro** adaptive early-exit (`E[r] = 1.35`).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v50_architecture_dark.svg"><img src="docs/diagrams/kora_v50_architecture_light.svg" alt="Kora v5.0 Lean-A architecture: nine channel-wise Kimi KDA layers and two Shared Global KV banks surround a six-layer recurrent core with iso-parameter FFN, Top-2 Sparse MoE and opt-in Ouro early-exit."></picture>

Follow the green loop through the middle six layers (`L3–L8`). The second pass reuses the weights and reruns Top-2 routing, so each token can reach a different pair of experts (or exit early with Ouro enabled).

### Tri-Memory

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_tri_memory_mechanics_dark.svg"><img src="docs/diagrams/kora_tri_memory_mechanics_light.svg" alt="Engram looks up short patterns, SharedSemBank retrieves learned entries and CopyDoc points to earlier tokens."></picture>

**Engram** looks up short token patterns, **SharedSemBank** retrieves learned associations across layers, and **CopyDoc** can copy a token seen earlier in the current document. For a repeated variable name, CopyDoc can point straight back to its first occurrence.

### Zero-Inference-Cost Training

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v30_training_dynamics_dark.svg"><img src="docs/diagrams/kora_v30_training_dynamics_light.svg" alt="Four training controls in v3.0-E affect weight updates and leave the deployed decoder unchanged."></picture>

In v3.0-E, training encourages the model to use more memory entries, limits sudden spikes in updates and balances two parallel paths through the decoder. These controls disappear at export, so the decoder runs the same operations as v2.7.

<details><summary>Earlier architecture schematics (v1, v2.7, v3.0, v4.0)</summary>

**v4.0 Hybrid-Loop** introduced 3:1 scalar Gated DeltaNet and the 2× recurrent core alongside SharedSemBank (`−57.5%` 4K KV).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v40_hybrid_loop_architecture_dark.svg"><img src="docs/diagrams/kora_v40_hybrid_loop_architecture_light.svg" alt="Nine DeltaNet layers and three attention layers surround a six-layer core that runs twice with fresh expert routing."></picture>

**v1** uses a dense decoder with a one-token draft head.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v1_architecture_dark.svg"><img src="docs/diagrams/kora_v1_architecture_light.svg" alt="Kora-150M dense decoder with 16 layers, document copying and a draft head."></picture>

**v2.7** separates the proposed 14-layer design from its smaller training experiments.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v27_architecture_dark.svg"><img src="docs/diagrams/kora_v27_architecture_light.svg" alt="The 14-layer sparse design and the smaller v2.7 training setup."></picture>

**v3.0** mixes two residual streams, then combines attention with a shared feed-forward path and two selected experts.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v30_decoder_block_dark.svg"><img src="docs/diagrams/kora_v30_decoder_block_light.svg" alt="One routed block with two residual streams, gated attention and sparse experts."></picture>

</details>

## Benchmarks & Scaling

### v4.0 through v5.0 on the RX 7900 XTX

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v50_benchmarks_dark.svg"><img src="docs/diagrams/kora_v50_benchmarks_light.svg" alt="Two-seed quality comparison from v3.0 through v5.0 Lean-A above, pure-Rust Vulkan throughput and 150M/510M scaling below."></picture>

In the [600-step probe](benchmarks/kora_rs_burn_v50_report/comparison.md), **v5.0 Iso-Param Lean-A** swept v3.0 across every domain on both seeds (`−0.00656` Mix BPB, `−0.01519` OOD Wiki) and beat both v4.0 Hybrid-Loop (`−0.00237` Mix) and v4.5 Full (`−0.00062` Mix, `−0.00874` OOD Wiki, `+12.5%` faster) while cutting 4K trunk KV by **82.5%**.

| 19.66M tokens per run (2-seed mean) | Active parameters | Mean Mix BPB ↓ | Held-out Wiki ↓ | 4K trunk KV ↓ |
|---|---:|---:|---:|---:|
| Dense Transformer (one seed) | 10.10M | 1.51950 | 2.08660 | 48.00 MiB |
| v3.0 control | 13.63M | 1.26371 | 1.64557 | 48.00 MiB |
| v4.0 Hybrid (12L) | 13.64M | 1.26310 | 1.64795 | 12.28 MiB |
| v4.0 Hybrid-Loop (18L) | 13.64M | 1.25953 | 1.63503 | 20.41 MiB |
| v4.5 Full (18L KDA + Shared KV + ZC) | 13.75M | 1.25778 | 1.63912 | **8.41 MiB** |
| **v5.0 Iso-Param Lean-A (18L, no SemBank/E2)** | **13.69M** | **1.25716** | **1.63038** | **8.41 MiB (−82.5%)** |

On the 25M v3.0 model with real 1 GiB data, [Vulkan](kora_rs_burn/README.md) averaged **71.4K tokens/s**, 43% above PyTorch ROCm with HIP graphs (49.8K). The zero-dependency native AMD HIP / NVIDIA CUDA Rust engine ([`kora-rs-hip`](kora_rs_hip/README.md)) pushes real v5.0 Lean-A training **1.80×–2.02×** faster on the same RX 7900 XTX: **80.6K tok/s** on Arena 25M (`4.42 GiB`), **44.2K tok/s** (`45.1K` peak, `B4×A4`, `14.92 GiB`; `42.5K` at `B2×A8`, `8.80 GiB`) on **Kora-150M** @ 4K, and **18.2K tok/s** (`20.65 GiB` no ckpt) / **16.5K tok/s** (`12.37 GiB` with `--grad-ckpt`) on **Flagship 510M** @ 4K.

| Live RX 7900 XTX 4K runs (`corpus_v2_32k`) | Active / Stored | Tokens | `val_510m` Mix / Code / Wiki ↓ | Burn `eval-4domain` Mix / Prod ↓ | Stage 3 SFT `val_ksft` ↓ |
|---|---:|---:|---|---|---|
| Flagship 510M Fixed `Loop2` | 159.9M / 510.2M | 235.9M | `0.8406` / `0.6304` / `1.1674` | `0.8472` / `0.7936` | `1.8240 → 1.5426` *(500 st)* |
| **Flagship 510M Ouro Adaptive** | 159.9M / 510.2M | 235.9M | **`0.8407` / `0.6305` / `1.1636`** *(15/15 Wiki)* | **`0.8457` / `0.7927`** | **`1.8169 → 1.4171`** *(1 ep)* |
| **Kora-150M Ouro Adaptive** | **52.0M / 143.8M** | **500.0M** | **`0.8314` / `0.6183` / `1.1484`** | **`0.8335` / `0.7796`** | **`1.7785 → 1.4147`** *(1 ep)* |

All five v5.0 stages were verified live cross-engine between `kora-rs-hip` and `kora-rs-burn` (`385/385` Burn + `144/144` HIP CPU tests, `16/16` Vulkan CubeCL families including fused `KdaStepCube` `1.27e-7` and active-only `m=1` MoE): Stage 2 `KoraFlash` (`draft_loss 11.69 → 7.10`), Stage 3 native `KSFT0001` SFT (`113,159` dialogues, `0` overfitting; `Kora-150M 500M` solved **2/10 [20%]** held-out Python `acecode` sandbox tasks greedy pass@1), Stage 4 `Dr.GRPO RLVR` (`8/8` active updates on `Kora-150M 500M SFT` with `0` MoE route flips, `max_logp_err <= 2.0e-5`, and `0.8592 → 0.8593` zero forgetting), and Stage 5 `KoraSwarm` + `eval-bench`. See [`docs/colab_jan1_runbook.md`](docs/colab_jan1_runbook.md) for the Colab Ultra H100/B200 scale-up runbook.

<details><summary>Seed counts, cache accounting and Vulkan speed tests</summary>

- The dense run used seed 4829. Kora results average seeds 4829 and 9059 (19,660,800 tokens each from the 1 GiB corpus). The [Burn tables](kora_rs_burn/README.md) include both 12-layer Hybrid runs. The comparison archive includes only the first Hybrid seed. Averaging rounded rows gives 1.25955 vs 1.26370, while the finer archived scores give ΔMix −0.00419 and ΔWiki −0.01054.
- The 12-layer Hybrid saves 74.4% of trunk KV. Loop2 reuses value anchors and adds six layer evaluations, saving 57.5% at the same 25.44M stored weights. The 13.64M active count excludes unused experts and does not measure repeated work. Cache checks differed by 0 to 2.98e−8.
- F16 had zero overflow retries. The synthetic 25M peak was 6.72× the initial port (86.3K average). Real V_Stack reached 76.7K. At 510M, optimization 12 reached 20.5K peak (19.8K with regularization, 14.22 GiB). Optimization 13 used 13.80 GiB at 19.15K.
- The [six scores](docs/README.md#hybrid-loop-domain-scores) are Mix, production-weighted BPB, English, Cosmopedia, code and held-out Wiki. The first two summarize the same domains. The 12 wins therefore overlap across metrics and come from only two seeds.

</details>

### A full 1 GiB run and the 510M hardware tests

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_chinchilla_1gib_tournament_dark.svg"><img src="docs/diagrams/kora_chinchilla_1gib_tournament_light.svg" alt="Top panels compare five 25M experiments on B200. Bottom panels show 510M training speed and H100 post-training checks."></picture>

The upper panels compare five small models trained on **263.4M unique tokens** each, 19.32 tokens per active parameter for the baseline (the Chinchilla target). The lower panels test whether the **510M** pipeline can train, resume and grade answers on real hardware, ahead of the planned 10B–45B-token run.

| Experiment | Result | Interpretation |
|---|---|---|
| 25M · B200, one seed | 0.94731 → **0.94445** Mix BPB | The full stack beat the baseline at all 12 checkpoints |
| 25M · B200, same seed | **0.94568** Mix BPB | Bilinear copy matched or beat baseline on 11 selected metrics, including a tie on raw PIQA |
| 510M · H100 / B200 | **190.5K / 326.8K** tokens/s | Training schedule averages across 1K, 2K and 4K contexts |
| 510M · H100 | **0 / 7,824** expert choices changed | Post-training replay, with all five sandbox checks passing |

See the [B200 scorecards](benchmarks/kora_v30_wave12_14/scale_arena_u1024m_b200_s4829_scorecards.md), [training settings and confidence intervals](docs/README.md#b200-and-h100) and [H100 replay audit](benchmarks/kora_v30_wave12_14/audit_510m_posttrain_h100_stage4.json).

<details><summary>Historical arenas: Kora v3.0 Wave 14 (65.83M two-seed), Kora v2.7 Wave 11 &amp; ROCm Pass 4</summary>

**Wave 14 · two RX 7900 XTX seeds.** [Wave 12](kora_v28/) tested hinged tangential Epps-Pulley SIGReg (SR1–SR3) on reader queries. v2.8 used all 64 semantic keys and improved Wiki by 0.00245 BPB but lost 0.00089 on Mix (0.97951, SCALE-WATCH). [Wave 14](kora_v30/README.md) tested ten changes in 16 paired runs on seed 4829 and three replications on 9059 (103.82M stored / 56.64M active, 12.85 MB BF16 KV, 15/15 CPU checks).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v30_benchmarks_dark.svg"><img src="docs/diagrams/kora_v30_benchmarks_light.svg" alt="Wave 14 validation by seed, Pass 4 training rates and sparse Rust CPU decoding speeds."></picture>

- **v3.0-E** (`V30_E2_E3_E4_E5`) combines gate-weighted, headwise semantic SIGReg with a softplus hinge, per-head `pointer.v` NorMuon, four-bucket spike-only ZClip-4, hit-normalized Engram decay (HashGuard), symmetric KV-head NorMuon splits, 0.50 stream balance and 3% Tri-SWA (128–4,096 steps). All are training-only.
- **Bilinear copy verification** (`V5_BilinearCopyVerify`) replaces linear verification at unchanged parameter, matrix FLOP and KV counts (68,894–69,048 tokens/s). Its pooled Mix change was −0.001569 (95% CI [−0.002191, −0.000930]) with a Wiki trade-off of +0.001916.
- Read pairs in seed order 4829 / 9059. BPB win fractions (`p_beat`) use 5,000 paired document resamples. They quantify document uncertainty conditional on these seeds. LAMBADA uses pooled exact McNemar tests on 10,306 seed-item observations, with the same items repeated across seeds. Changes in accuracy are in percentage points (pp).

| 65.83M tokens/seed | v2.7 | v3.0-E | Pooled Δ vs v2.7 (95% CI where shown) | Bilinear copy | Pooled Δ vs v2.7 |
|---|---|---:|---|---:|---|
| Mix BPB ↓ | 0.97862 / 0.98293 | 0.97798 / 0.97653 | −0.00352 [−0.00415, −0.00287], win = 1.000 | 0.97772 / 0.98070 | −0.00157 (win = 1.000) |
| English / Cosmopedia / Code BPB ↓ | 1.22217 / 0.84160 / 0.71327 (mean) | 1.21833 / 0.83935 / 0.70880 | −0.00384 / −0.00225 / −0.00447 (win = 1.000) | 1.22044 / 0.84021 / 0.71179 | −0.00174 / −0.00139 / −0.00148 |
| Held-out Wiki OOD BPB ↓ | 1.43590 / 1.44251 | 1.42738 / 1.43491 | −0.00807 (114/124 docs, win = 1.000) | 1.43748 / 1.44477 | +0.00192 (44/124 docs) |
| Repeat-Rare BPB ↓ | 0.67779 / 0.68369 | 0.67610 / 0.67541 | −0.00499 [−0.00682, −0.00316], win = 1.000 | 0.67810 / 0.67975 | −0.00182 (win = 0.976) |
| Cross-seed spread (absolute) ↓ | 0.00431 | 0.00145 (2.97× tighter) | −0.00286 | 0.00298 | −0.00133 |
| LAMBADA exact ↑ | 15.87% / 15.87% | 17.00% / 16.05% | +0.65 pp (pooled McNemar p = 0.0093) | 16.79% / 15.35% | +0.19 pp (p = 0.448) |
| Individual seed verdict | Reference | SCALE-WATCH (win=0.938) / PROMOTE (win=1.000) | Late drift (+0.00004 / −0.00001) | PROMOTE / PROMOTE (win=0.975 / 1.000) | Erosion +0.00071 / −0.00074 |

- **Interaction (−0.003441 BPB).** On seed 4829, pointer HeadMuon + ZClip-4 lost 0.00084, KV-head NorMuon + stream balance lost 0.00141 and adaptive SIGReg + HashGuard lost 0.00055. Together they gained 0.00064 (0.97798), rising to 0.00640 on seed 9059. Unique top keys reached 63.7–63.8/64 vs 22.4 for v2.7 on 9059. Layer 9 semantic gate activation rose 3.40–3.99×, Layer 10 write saturation fell from 100% to 0% and median Engram slot norms fell about tenfold.
- **Negative controls.** Centered vocabulary homeostasis with hinge Z-loss regressed by 0.00035 after a jump between steps 3,221 and 3,758. Forced semantic-gate scaling lost 0.00372. Adding bilinear verification to pointer HeadMuon inverted the sign of head 0 (+0.00146 vs v3.0-E), motivating the subsequent ZClip-4 test without pointer HeadMuon. See the [Wave 14 final report](docs/kora_v30_wave14_final_report.md) and [Wave 12–14 archive](benchmarks/kora_v30_wave12_14/).

**Wave 11 · one RX seed.** This RX 7900 XTX cohort uses 256 MiB, 65,830,590 valid targets, the same packed example order, seed 4829 and validation documents. The first three runs used ROCm Pass 2 and the last three used Pass 3. Architectures, MTP, learning-rate schedules and numerical implementations vary. Interpret the ladder as an observed sequence on one device. The [Wave 8 controls](kora_v27/rocm_pass3/README_ROCM.md) and [Wave 10–11 instructions](kora_v27/README.md) describe their separate runners.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v27_benchmarks_dark.svg"><img src="docs/diagrams/kora_v27_benchmarks_light.svg" alt="Matched 65.83M-token RX results from the Transformer to v2.7, including domain scores and training rates."></picture>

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

**Training recipe and hardware controls.** The 14-layer design uses width 768 and 4K context, two dense layers, then one shared and two of 24 routed experts. In [G4 proxy preflights](benchmarks/kora_v2_preflight/), the best B16×A2 settings exceeded a 238.61M dense B4×A8 baseline by 37.6% and 52.9% at equal positions per update. At B4×A8 throughout, the advantages were 31.27% and 40.90%.

- v2.5 added eight n-gram subtables with skip-bigrams and separate verbatim and semantic copy heads. Sparse E1 improved Repeat-Rare by about 22% over T0. The v3.0 block has two mHC2 streams, a four-tap BOS-reset CanonConv, gated GQA with QK-Norm, 50% partial RoPE, V0 residuals and shared plus Top-2 ReLU² experts. DepthRoute uses stride three. DepthBackout uses three subtraction weights (layers 3, 6, 9) and one stream-mix scalar.
- **Optimizer and schedule.** At 131.8M targets, E1 minus E0 was −0.02958 Mix BPB. Both were sparse MoE models. The contrast combines the optimizer and 50% partial RoPE. v2.5 adds a 10× CanonConv learning rate, NorMuon on memory projections, memory-dropout annealing and a different gate initialization. J3 lowers the learning-rate floor to 4.5% of peak.
- **Training changes in v2.7.** The [small-arena checks](kora_v27/check_v27_cpu.py) cover parameters, counted matrix operations, nominal cache sizes and isolation on short synthetic inputs. They do not measure decode latency or exclude every form of leakage.
  - *Soft-centered vocabulary Sinkhorn* dampens low-norm rows and recenters the tied vocabulary after each update.
  - *Bounded control taper* applies decay to gate vectors, tapers boosted learning rates and pulls back large DepthRoute logits.
  - *Monotonic polish and triangular SWA* finish at 2% of peak LR. D3 retained 18 snapshots over steps 5,287–5,368 on the 256 MiB schedule. Three of five custom composite D3 arms chose an average, including the winner. The 128-step window cap sets no fixed snapshot limit.
  - *Disjoint ZClip* treats route and trunk gradients separately. D4 clipping adds no explicit host readback. The B6×A2 training loop retains nine explicit synchronizations per update and reads metrics.
- **Planned KoraFlash drafter.** The G4 proxy measured 11.7–12.8% higher throughput without joint MTP. A proposed 6.89M-parameter drafter would propose 2–8 tokens for parallel verification with rollback ([specification](docs/kora_v2_koraflash_spec.md)).

**ROCm Pass 4 · RX 7900 XTX (gfx1100).** The [audit](benchmarks/kora_v30_wave12_14/audit_rocm_pass4.json) recorded 58 wave32 kernels on v2.7 and 67 with Wave 14 extensions, with no spills, scratch, atomics or driver resets. Turbo on v2.7 gained 89% over Pass 2. Only Strict passed all four v2.7 gates. The v3.0-E run enabled E2–E5.

| Engine & profile (B12×1024 / B6×A2, RX 7900 XTX) | Wall tok/s | vs Pass 3 | Max graph segment | Peak alloc / reserved | Quality / determinism gate |
|---|---:|---:|---:|---:|---|
| ROCm Pass 2 (Kora v2.5 Champion, B6×A2) | 50,351 | — | — | 6.43 GiB res | Reference |
| ROCm Pass 3 (V27 / V30-E, B6×A2) | 67,683 / 65,373 | baseline | — | 4.42 / 5.01 GiB | Reference |
| Pass 4 V27 Strict graph8 (B6×A2) | 72,647 | +7.0% | 33.00 ms | 4.48 / 5.64 GiB | PASS (4/4 gates, 3-seed max 0.000466) |
| Pass 4 V27 Aligned graph4 (B12×A1) | 90,676 | +34.4% | 38.53 ms | 7.31 / 8.13 GiB | Exceeded at seed 4831 (0.002193) |
| Pass 4 V27 Turbo graph4 (B12×A1) | 95,298 | +40.8% | 38.14 ms | 7.30 / 8.13 GiB | Exceeded at seed 4831 (0.001609) |
| Pass 4 V30-E Turbo graph4 (B12×A1, active E2) | 84,963 | +30.0% | 43.10 ms | 7.42 / 8.49 GiB | 0 TDR, 0.0 leak, bitwise graph & resume (Strict) |

From the repository root, run `python -B benchmarks/replay.py` with NumPy to [replay document intervals through Wave 11](benchmarks/README.md) offline. See the [research log](docs/RESEARCH_LOG.md) and [Wave 10–11 data](benchmarks/kora_v27_wave10_11/).

</details>

## Native Rust Engines

| Engine | Model and hardware | Use it for |
|---|---|---|
| [kora-rs](kora_rs/README.md) | v1 · CPU, Vulkan or CUDA | Chat or serve the released weights |
| [kora-rs-v27](kora_rs_v27/README.md) | v2.5–v3.0 · AVX-512, AVX2 or scalar CPU | Decode sparse KORA2 models or serve over HTTP |
| [kora-rs-burn](kora_rs_burn/README.md) | v3.0–v5.0 · Vulkan or CPU | Train (`CorpusV2`), evaluate, RLVR (`math`/`tool-call`), export and serve OpenAI `tool_calls` in pure Rust with Burn/CubeCL |
| [kora-rs-hip](kora_rs_hip/README.md) | v5.0 Lean-A · Auto AMD HIP (`gfx1100`) & NVIDIA CUDA (`sm_80–120`) | Zero-dependency, 0%-Python Rust trainer (`153` GPU kernels, PTX `mma.sync` & RDNA3 WMMA `FlashGQA`, `rocBLAS`/`cuBLAS`, CUDA/HIP Graphs, SHA-256 bit-exact `--resume`, `1.80×–2.00×` Vulkan speed, `colab_bootstrap.sh`) |

For v1, [download and chat](#shipped-weights-kora-150m-kora-v1). To try the research engines from the repository root with Rust installed, run any CPU check independently.

```bash
(cd kora_rs_v27 && cargo test --locked && cargo build --release --locked)
(cd kora_rs_burn && cargo run --release -- audit)
(cd kora_rs_hip && cargo test --release --locked && cargo build --release --locked)
```

<details><summary>How speculative decoding works and what the engines measured</summary>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_rs_decoder_speculative_dark.svg"><img src="docs/diagrams/kora_rs_decoder_speculative_light.svg" alt="KoraFlash proposes a token, verifies it with the sparse decoder and restores the cache after a rejection."></picture>

A small KoraFlash model proposes a token for the main decoder to check. If the guess fails, the decoder rolls back the temporary state and keeps the main model's answer.

On a Ryzen 7 9800X3D, the trained 103M model decoded 4,248 tokens/s at batch 1 in Q4_0. The 510M test used synthetic weights. See [CPU and GPU timings, parity checks and build commands](docs/README.md#rust-engine-measurements).

</details>

## Shipped Weights: Kora-150M (Kora v1)

[Release v0.1.0](https://github.com/SizRex/kora/releases/tag/v0.1.0) includes nine model files, CPU and Vulkan executables and [checksums](https://github.com/SizRex/kora/releases/download/v0.1.0/SHA256SUMS.txt). For CPU chat with the Q8 RLVR model, run this from the repository root with Rust 1.89+, curl and sha256sum installed.

```bash
cd kora_rs
curl -fLO https://github.com/SizRex/kora/releases/download/v0.1.0/kora-150m-rlvr-q8.bin
printf '%s  %s\n' 59195d14acb334a6da4fed18fada20b985aaa6d6d4a2ec93ea168f002950f4de kora-150m-rlvr-q8.bin | sha256sum --check - || exit 1
cargo build --release --locked
./target/release/kora-rs chat --device cpu --model kora-150m-rlvr-q8.bin --spec --hide-think
```

See the [server and CUDA guide](kora_rs/README.md) and [Vulkan setup](kora_rs/README_VULKAN.md). The release tag points to Pass 1 (`23d85db`), while the [Windows Vulkan executable](kora_rs/README_VULKAN.md#release-provenance) uses [Pass 2](https://github.com/SizRex/kora/commit/4eb377eca8ad1e94b65c108d7ecc184d56ba2a8c).

| Greedy pass@1 | Base | Instruct (SFT) | RLVR |
|---|---:|---:|---:|
| HumanEval · 164 tasks | 0.61% (1) | 12.80% (21) | **15.24% (25)** |
| MBPP · 500 tasks | 2.60% (13) | **23.80% (119)** | 23.60% (118) |
| GSM8K · 1,319 tasks | — | 8.57% (113) | **12.59% (166)** |
| Q8 · 184 MiB · HumanEval / MBPP | — | 13.41% / 24.20% | — |
| Q4_0 · 102.8 MiB · HumanEval / MBPP | — | 8.54% / 18.40% | 9.76% / 19.40% |

The first three rows use BF16 (362 MiB). Q4_0 trades accuracy for size. Dashes mark unreported scores. RLVR solved 53 more GSM8K tasks than SFT (p < 0.002). The code differences (+4 HumanEval, −1 MBPP) were statistically inconclusive.

<a id="caveats-v1"></a>

**Evaluation caveats**

- Code pass@1 measures generated solutions with greedy decoding and a Linux `libseccomp2` sandbox. The small experiments score the text of reference solutions in BPB.
- Base used completion prompts. Instruct and RLVR used chat. MBPP prompts include every test assertion.
- The [13-gram filter](kora_150m/README.md#decontamination--validation) initially covered selected code and multiple-choice tasks. It omitted WikiText and GSM8K. RLVR added GSM8K exclusions.

<details><summary>Prompt rules and statistical limits</summary>

1. **MBPP protocol.** Kora's prompt includes every assertion in `test_list` (following Austin et al.). The BigCode Evaluation Harness shows one, so MBPP scores from different protocols are not directly comparable.
2. **GSM8K verifier.** SFT vs RLVR (8.57% → 12.59%) uses the [strict exact-rational verifier](kora_rlvr/rlvr_verify.py). An [older lenient extractor](benchmarks/kora_150m_g4_gsm8k_eval.json) yielded 154/1,319 for Instruct BF16 and 139/1,319 for Q8. The [aggregate comparison](benchmarks/kora_150m_rlvr_comparison.json) lacks item masks. The two-sided exact McNemar p bounds cover all feasible answer overlaps, with GSM8K p ≤ 0.00180029, HumanEval p ≥ 0.125 and MBPP p = 1.
3. **Paired numbers.** Instruct ARC-Easy and PIQA come from the paired SFT vs RLVR evaluation. The standalone Instruct report gives 51.18% and 61.21%. Scored with the base LM distribution alone, without the CopyDoc mixture, ARC-Challenge reaches 28.33% normalized.
4. **External context.** The [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) and [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) cards report 2T and 4T pretraining tokens. The 135M card lists 42.1 HellaSwag and 68.4 PIQA. The [Qwen2.5 family](https://qwenlm.github.io/blog/qwen2.5/) used up to 18T. These third-party results use their own protocols. No common-harness comparison was run here.

[Additional v1 scores and training records](docs/README.md#additional-v1-evaluations) include multiple-choice accuracy, perplexity and draft acceptance.

</details>

## Repository Map

- **Released model** · [v1 training and evaluation](kora_150m/) · [RLVR](kora_rlvr/) · [Rust runtime](kora_rs/)
- **Architecture experiments** · [v2](kora_v2/) · [v2.1](kora_v21/) · [v2.2](kora_v22/) · [v2.3](kora_v23/) · [MoE](kora_moe/) · [Frontier](kora_v2_frontier/) · [freeze](kora_v2_freeze/) · [design](docs/kora_v2_architecture_freeze.md)
- **Training experiments** · [v2.5](kora_v25/) · [v2.6–v2.7](kora_v27/README.md) · [v2.8](kora_v28/) · [v3.0](kora_v30/README.md) · [v4.0–v5.0 Burn](kora_rs_burn/README.md) · [v5.0 Native HIP](kora_rs_hip/README.md)
- **510M stack** · [Pretraining](kora_510m_prod/README_510M.md) · [Post-training](kora_510m_posttrain/README_POSTTRAIN.md) · [KoraFlash](docs/kora_v2_koraflash_spec.md)
- **Evidence** · [Raw benchmarks](benchmarks/) · [Research log](docs/RESEARCH_LOG.md) · [All diagrams](docs/README.md#diagrams) · [Documentation](docs/README.md)

## Acknowledgments

Thanks to Google Colab for access to A100 and G4 Blackwell GPUs and to Modal for H100 and B200 access.

## License

[MITNC-1.0](LICENSE) covers Kora code, documentation and weights and excludes Anthropic / Claude. Review the [model card](MODEL_CARD.md) and [binary notices](kora_rs/THIRD_PARTY_NOTICES.md) before redistribution. RLVR used [KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Commercial rights for the weights need separate review.
