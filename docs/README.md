# Kora documentation

These are the design notes, specifications and audits behind the [main README](../README.md). The README summarizes the results. These notes record how each version was designed, what was tested and which ideas did not survive. Raw measurements are in [`../benchmarks/`](../benchmarks/).

Most design notes were written before their ideas were trained, so their projections are hypotheses. Measured outcomes are in the [research log](RESEARCH_LOG.md) and the benchmark JSON files. Where a design note disagrees with them, the measurements are correct.

## Start here

| Document | What it covers |
|---|---|
| [Audit follow-up](AUDIT_RESOLUTION.md) | All 55 findings, changes and checks still requiring hardware or a release |
| [Research log](RESEARCH_LOG.md) | Waves 1–14 ablation summary (`v2 → v3.0`), `1 GiB unique` B200 Chinchilla tournament, ROCm Pass 4 (`V27` + `V30-E`), `kora-rs-v27`, `510M` Pass 5c live H100/B200 qualification, paired 95% intervals and negative results |
| [Wave 14 final report](kora_v30_wave14_final_report.md) | Complete Kora v3.0 two-seed (`4829` + `9059`) report, factorial synergy dissection, exact McNemar tests, failure autopsies and `Kora v3.0-E` `Q4_0` drop-in parity |
| [Statistical replay](../benchmarks/README.md) | CPU reproduction of document intervals, conditional contrasts and SWA selection sensitivity |
| [Source records](../benchmarks/README.md#source-provenance) | Historical lab fingerprints and the independently checked public inventory |
| [Model card](../MODEL_CARD.md) | Shipped v1 checkpoints, training sources and permissions |
| [Kora v2 architecture freeze](kora_v2_architecture_freeze.md) | The target architecture, separate G4 proxy preflights and the 1,000 CU pretraining plan |
| [KoraFlash, DepthRoute and ConfidenceGuard](kora_v2_koraflash_spec.md) | The planned one-layer block-diffusion drafter for speculative decoding, with exact verification by the main model |

## Design notes by version

Resource controls are pair-specific. Check stored and active parameters, the main matrix + CanonConv count, draft inclusion and full KV for each comparison. Dense, sparse, folded and sliding-window arms have different budgets. *Adopted* lists what made it into a version. Every other proposal was rejected or left for later.

| Version (wave) | Document | Proposals | Adopted |
|---|---|---|---|
| Kora v2 (wave 1) | [Architecture council](KORA_V2_FRONTIER_COUNCIL.md) | Frontier mechanisms screened for Kora v2: Bayesian ConfidenceGuard, Latin-square XOR addressing for SharedSemBank, signed Möbius delta memory, folded layer and KV sharing | Latin-square XOR addressing |
| Kora v2 (wave 1) | [Möbius memory](KORA_V2_MOBIUS_MEMORY.md) | Möbius-strip topology for neural memory: signed reflection recurrences, reversible fact edits, anti-periodic RoPE and failure modes | None; the folded variant stays a niche KV-halving option |
| Kora v2.3 (wave 4) | [v2.3 and v3 blueprint](kora_v23_and_v3_blueprint.md) | Six paired dense models (attention sinks, position policies, a context-matched Engram gate, row-normalized Muon), a sparse-FFN track and v3 sizing | 50% partial RoPE, NorMuon with cautious weight decay |
| Kora v3 planning | [December 2026 frontier synthesis](kora_v3_dec2026_frontier_synthesis.md) | Sparse vs dense, optimizer, attention layout, joint MTP removal and the WSD schedule | Led to the sparse 510M-A160M freeze without joint MTP |
| Kora v3 planning | [Architecture review](kora_v3_diagram_ideas_review.md) | Candidate ideas rated by equal-CU upside, KV and latency impact, and risk | Keep, kill or defer verdict for each idea |
| Kora v2.5 (wave 9) | [Architecture challengers](kora_v25_challengers_design.md) | G1–G5 and C1–C5, backed by a CPU probe of the trained 256 MiB Kora v2 | DepthBackout (G3), 10× CanonConv learning rate (C1) |
| Kora v2.5 (wave 9) | [Kora-native challengers](kora_v25_neon_ideas.md) | N1–N5, architecture changes built around Kora's own subsystems | SkipHashEngram (N2), DualCopyDoc (N4) |
| Kora v2.5 (wave 9) | [Zero-cost training upgrades](kora_v25_hydrogen_ideas.md) | H1–H5: optimization, initialization, regularization and objective | NorMuon on memory projections (H2), memory-dropout annealing (H3), control-gate start (H5) |
| Kora v2.6 (wave 10) | [Architecture ideas](kora_v26_architecture_ideas.md) | P1–P5 on top of the Kora v2.5 champion | None |
| Kora v2.6 (wave 10) | [Iso-cost architecture ideas](kora_v26_neon_ideas.md) | Q1–Q5, architecture changes with matched parameter counts and nonincreasing counted matrix FLOPs | None |
| Kora v2.6 (wave 10) | [Training-dynamics ideas](kora_v26_dynamics_ideas.md) | J1–J5, zero-inference-cost schedule and optimizer changes | Tail polish (J3) |
| Kora v2.7 (wave 11) | [Training-dynamics blueprint](kora_v27_wave11_hydrogen_ideas.md) | D1–D5, fixes for failures found in a checkpoint autopsy | Soft-centered Sinkhorn, bounded control taper, monotonic tail polish with capped SWA, device-resident ZClip (D1–D4) |
| Kora v2.7 (wave 11) | [Architecture challengers](kora_v27_wave11_neon_ideas.md) | Z1–Z5, iso-cost architecture changes | None |
| Kora v2.7 (wave 11) | [Checkpoint-probe challengers](kora_v27_wave11_opus_ideas.md) | W1–W5, from a CPU probe of the 256 MiB checkpoints | None; W1 became the SharedSemBank swap test |

## Systems and hardware notes

| Document | What it covers |
|---|---|
| [Blackwell `sm_120` training audit](blackwell_sm120_training_audit.md) | CPU-only audit of Kora v2.5 training and inference on the G4 Blackwell, with every number tagged as measured, derived or projected |
| [Blackwell 510M compute multipliers](blackwell_510m_compute_multipliers.md) | Projected compute and quality-per-CU multipliers for pretraining 510M-A160M on one 96 GiB G4 Blackwell |
| [FlashCopyDoc design](blackwell_flash_copydoc_design.md) | Fused CopyDoc, Witness and chunked copy cross-entropy kernels that avoid quadratic copy matrices and full-vocabulary logits at 4K–8K context |

Related notes elsewhere in the repository:

- [`kora_v30/`](../kora_v30/README.md): Wave 14 (`Kora v3.0`), two-seed `E1–E5` / `V1–V5` suite and `15/15` Stage-0 CPU audit.
- [`kora_v28/`](../kora_v28/): Wave 12, hinged tangential SIGReg (`SR1–SR3`) and CPU audit.
- [`kora_rs_v27/`](../kora_rs_v27/README.md): Phase 2 pure-Rust AVX-512/AVX2 Sparse-MoE inference engine (`103M` & `510M-A160M`), native BPE, `KoraFlash --spec`, and OpenAI HTTP/SSE server.
- [`kora_rs_burn/`](../kora_rs_burn/README.md): Pure-Rust Burn `0.22.1` + CubeCL `0.11.4` Vulkan/CPU trainer, post-trainer, O(1) DeltaNet KV-cache server, 15 fused SPIR-V kernel families, `Kora v4.0 Hybrid-Loop` two-seed proof ([comparison report](../benchmarks/kora_rs_burn_v40_report/comparison.md)), and [12 v3.1/v4.0 architecture & kernel design papers](../kora_rs_burn/docs/architecture_proposals/README.md).
- [`kora_510m_prod/`](../kora_510m_prod/README_510M.md): `510M-A160M` Hopper/Blackwell (`sm_90`/`sm_100`/`sm_120`) Pass 5c flagship pretrainer (`35/35` CPU PASS; `326.8K` B200 / `190.5K` H100 WSD tok/s verified live).
- [`kora_510m_posttrain/`](../kora_510m_posttrain/README_POSTTRAIN.md): Flagship post-training pipeline (Stage 2 `KoraFlash` MTP, Stage 3 SFT, Stage 4 Dr.GRPO RLVR, evaluation and `libseccomp2`/Windows Job sandbox; `9/9` CPU PASS + live H100 Stage 2–4 & seccomp verified).
- [`kora_v27/`](../kora_v27/README.md): the Kora v2.6 and v2.7 package, with arms, runners and reproduction steps.
- [ROCm Pass 3](../kora_v27/rocm_pass3/README_ROCM_PASS3.md): the RX 7900 XTX training engine, its paired speedups, parity checks and driver-safety limits.
- [`kora_v25/`](../kora_v25/README.md): the Kora v2.5 arena and Blackwell training kernels.
- [`kora_rs/`](../kora_rs/README.md): the inference engine's CLI and HTTP API, plus [native GPU notes](../kora_rs/README_VULKAN.md) on Vulkan setup and measurements.

## Diagrams

Open a figure link at full size for dense labels. Each figure lives in [`diagrams/`](diagrams/) as a light and dark SVG pair, generated by [`render_diagrams.py`](diagrams/render_diagrams.py). Pages select the reader's color scheme. From the repository root, `python -B docs/diagrams/render_diagrams.py --verify` checks data, SVG bytes, inventory and contrast without writing. Use `--write` explicitly to regenerate both themes.

| Figure | Shows | Used in |
|---|---|---|
| [Kora v4.0 Hybrid-Loop architecture](diagrams/kora_v40_hybrid_loop_architecture_light.svg) · [dark](diagrams/kora_v40_hybrid_loop_architecture_dark.svg) | `3:1` Grouped Gated DeltaNet (`SiLU`, Householder `beta in (0, 2)`), iso-stored `2×` recurrent core (`12 -> 18L`), `12` CubeCL SPIR-V kernels (`15.38 KiB` LDS) and live 4K `O(1)` KV cache (`−57.5%` to `−74.4%`) | Main README, `kora_rs_burn` README |
| [Kora v4.0 & Burn/CubeCL benchmarks](diagrams/kora_v40_burn_benchmarks_light.svg) · [dark](diagrams/kora_v40_burn_benchmarks_dark.svg) | Two-seed `1 GiB` probe proof (`12/12` wins, `−0.0105` OOD Wiki), `6.72×` RX 7900 XTX Vulkan optimization ladder (`97.6K` peak, `+43%` vs PyTorch ROCm), and Flagship `510M` scaling (`20.5K` local Vulkan, `190.5K` H100, `326.8K` B200) | Main README, `kora_rs_burn` README |
| [1 GiB Chinchilla & 510M cloud](diagrams/kora_chinchilla_1gib_tournament_light.svg) · [dark](diagrams/kora_chinchilla_1gib_tournament_dark.svg) | `263.4M`-token `1 GiB unique` Modal B200 Chinchilla tournament (`Full GrandStack` `0.94445`, `11/11` `Zero-Cost + Bilinear Copy`), Flagship `510M` Pass 5c (`326.8K` B200 / `190.5K` H100 WSD), and live H100 Stage 2–4 & `libseccomp2` audit | Main README |
| [Kora vs Transformer](diagrams/kora_vs_transformer_light.svg) · [dark](diagrams/kora_vs_transformer_dark.svg) | Three controlled Transformer arenas: latest `1 GiB` Burn Vulkan **Kora v4.0 Hybrid-Loop** (`−17.11%` Mix, `−28.0%` Code, `−57.5%` 4K KV), `65.83M` RX **Kora v3.0-E** (`−11.75%`), and `131.8M` G4 Blackwell (`−10.01%`) | Main README |
| [Kora v3.0 benchmarks](diagrams/kora_v30_benchmarks_light.svg) · [dark](diagrams/kora_v30_benchmarks_dark.svg) | Wave 14 two-seed proof (`4829` + `9059`), ROCm Pass 4 training speeds and `kora-rs-v27` CPU decode rates | Main README, Research log |
| [Kora v3.0 decoder block](diagrams/kora_v30_decoder_block_light.svg) · [dark](diagrams/kora_v30_decoder_block_dark.svg) | Inside one sparse decoder layer: two-stream `mHC2`, 4-tap `CanonConv`, gated GQA with `V0` residual, parallel shared + Top-2 `ReLU²` MoE and stride-3 `DepthRoute` / `DepthBackout` | Main README |
| [Tri-Memory mechanics](diagrams/kora_tri_memory_mechanics_light.svg) · [dark](diagrams/kora_tri_memory_mechanics_dark.svg) | Token flow through `SkipHashEngram`, `SharedSemBank` (`LatinXOR` product keys) and `DualCopyDoc` (`ConfidenceGuard` mixture) | Main README |
| [Kora v3.0-E training dynamics](diagrams/kora_v30_training_dynamics_light.svg) · [dark](diagrams/kora_v30_training_dynamics_dark.svg) | Four interacting zero-inference-cost training controllers, super-additive synergy loop and clean export boundary into `KORA2` | Main README |
| [Rust CPU decoder & KoraFlash](diagrams/kora_rs_decoder_speculative_light.svg) · [dark](diagrams/kora_rs_decoder_speculative_dark.svg) | `kora-rs-v27` zero-allocation AVX-512 sparse MoE decode pipeline and `KoraFlash` 2-slot masked verification with lossless 4th-slot Canon rollback | Main README, `kora_rs_v27` README |
| [Kora v2.7 benchmarks](diagrams/kora_v27_benchmarks_light.svg) · [dark](diagrams/kora_v27_benchmarks_dark.svg) | The RX Pass 2 and Pass 3 65.83M-target ladder, learning curves, domain gains and training-engine speeds | Main README |
| [Kora v2.7 architecture](diagrams/kora_v27_architecture_light.svg) · [dark](diagrams/kora_v27_architecture_dark.svg) | The proposed large model and the independently tested small-arena training stack | Main README |
| [Kora v1 architecture](diagrams/kora_v1_architecture_light.svg) · [dark](diagrams/kora_v1_architecture_dark.svg) | Kora-150M, the shipped dense model | Main README |
| [Wave 11 gain bridge](diagrams/kora_v27_wave11_bridge_light.svg) · [dark](diagrams/kora_v27_wave11_bridge_dark.svg) | Step-by-step gains from Kora v2.5 to v2.7 and the full Wave 11 ablation | Research log, wave 11 |
| [Kora v2.5 benchmarks](diagrams/kora_v25_benchmarks_light.svg) · [dark](diagrams/kora_v25_benchmarks_dark.svg) | Wave 9 results at 65.83M tokens and Blackwell Pass 2 speedups | Research log, wave 9 |
| [Kora v2.5 architecture](diagrams/kora_v25_architecture_light.svg) · [dark](diagrams/kora_v25_architecture_dark.svg) | The Kora v2.5 design | Research log, wave 9 |
| [Learning curves](diagrams/kora_learning_curves_light.svg) · [dark](diagrams/kora_learning_curves_dark.svg) | Validation BPB against tokens and against GPU time at 131.8M tokens | Research log, wave 7 |
| [Frozen Kora v2 architecture](diagrams/kora_architecture_light.svg) · [dark](diagrams/kora_architecture_dark.svg) | The frozen Kora v2 layer stack and memory hooks | Architecture freeze |
| [Decoder layer anatomy](diagrams/kora_block_anatomy_light.svg) · [dark](diagrams/kora_block_anatomy_dark.svg) | One standard Transformer layer next to one Kora v2 sparse MoE layer | Architecture freeze |

## Publication checks

Run from the repository root. The [publication scanner](../tools/check_publication.py) uses CommonMark with tables, HTML picture sources, explicit IDs and GitHub-style heading slugs. It checks case-sensitive paths among tracked and publishable untracked files, UTF-8 content, decoded JSON strings, PNG metadata, drive paths, email addresses and common credential patterns. It excludes Git internals and ignored build outputs. Pattern matching cannot rule out every kind of secret.

```bash
python -m pip install markdown-it-py==4.4.0 github-slugger==0.0.3
python -B tools/check_publication.py
python -B docs/diagrams/render_diagrams.py --verify
python -B docs/diagrams/test_render_diagrams.py
```

The [figure inputs](diagrams/evidence.json) pin the historical records used by the verifier. Their SHA-256 values use LF. The label contrast check samples the text anchor against the most recent covering background rectangle. It is a regression test for these figures, not a general accessibility certification.
