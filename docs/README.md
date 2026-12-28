# Kora documentation

These are the design notes, specifications and audits behind the [main README](../README.md). The README summarizes the results. These notes record how each version was designed, what was tested and which ideas did not survive. Raw measurements are in [`../benchmarks/`](../benchmarks/).

Most design notes were written before their ideas were trained, so their projections are hypotheses. Measured outcomes are in the [research log](RESEARCH_LOG.md) and the benchmark JSON files. Where a design note disagrees with them, the measurements are correct.

[Benchmark tables](#benchmark-tables) · [Diagrams and color key](#diagrams) · [Publication checks](#publication-checks)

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
- [`kora_rs_burn/`](../kora_rs_burn/README.md): Pure-Rust Burn `0.22.1` + CubeCL `0.11.4` Vulkan/CPU trainer, post-trainer, O(1) DeltaNet KV-cache server, 16 fused SPIR-V kernel families, `Kora v4.0`–`v5.0` two-seed proofs ([v4.0 comparison](../benchmarks/kora_rs_burn_v40_report/comparison.md), [v5.0 comparison](../benchmarks/kora_rs_burn_v50_report/comparison.md)), OpenAI `tool_calls` RLVR, and [18 architecture & kernel design papers](../kora_rs_burn/docs/architecture_proposals/README.md).
- [`kora_rs_hip/`](../kora_rs_hip/README.md): Zero-dependency, 0%-Python pure-Rust unified AMD ROCm/HIP + NVIDIA CUDA (`--backend auto|hip|cuda`) training engine for Kora v5.0 Lean-A (`153` Wave32/Warp32 kernels, PTX `mma.sync.m16n8k16` & RDNA3 WMMA `FlashGQA`, `rocBLAS`/`cuBLAS`, CUDA/HIP Graphs, SHA-256 bit-exact `--resume`, `1.80×–2.00×` faster than Vulkan on RX 7900 XTX, `colab_bootstrap.sh`, full `.kbin` interop with `kora_rs_burn`).
- [`kora_510m_prod/`](../kora_510m_prod/README_510M.md): `510M-A160M` Hopper/Blackwell (`sm_90`/`sm_100`/`sm_120`) Pass 5c flagship pretrainer (`35/35` CPU PASS; `326.8K` B200 / `190.5K` H100 WSD tok/s verified live).
- [`kora_510m_posttrain/`](../kora_510m_posttrain/README_POSTTRAIN.md): Flagship post-training pipeline (Stage 2 `KoraFlash` MTP, Stage 3 SFT, Stage 4 Dr.GRPO RLVR, evaluation and `libseccomp2`/Windows Job sandbox; `9/9` CPU PASS + live H100 Stage 2–4 & seccomp verified).
- [`kora_v27/`](../kora_v27/README.md): the Kora v2.6 and v2.7 package, with arms, runners and reproduction steps.
- [ROCm Pass 3](../kora_v27/rocm_pass3/README_ROCM_PASS3.md): the RX 7900 XTX training engine, its paired speedups, parity checks and driver-safety limits.
- [`kora_v25/`](../kora_v25/README.md): the Kora v2.5 arena and Blackwell training kernels.
- [`kora_rs/`](../kora_rs/README.md): the inference engine's CLI and HTTP API, plus [native GPU notes](../kora_rs/README_VULKAN.md) on Vulkan setup and measurements.

## Benchmark tables

### Hybrid-Loop domain scores

<details><summary>19.66M-token probe, individual domains and production weighting</summary>

These are the [Burn summary](../kora_rs_burn/README.md) values rounded before averaging. Production BPB weights domains by byte count. The [archived run comparison](../benchmarks/kora_rs_burn_v40_report/comparison.md) gives more precise results for both looped and control seeds.

| Model (1 GiB unique, 600 steps, RX 7900 XTX) | Seed | 4K Trunk KV | Stored / Active | Mix BPB ↓ | Prod BPB ↓ | EN ↓ | Cosmo ↓ | Code ↓ | OOD Wiki ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard Dense Transformer (12L) | 4829 | 48.00 MiB | 10.10M / 10.10M | 1.5195 | 1.4714 | 1.6910 | 1.3487 | 1.4158 | 2.0866 |
| Kora v3.0 V_Stack Control (12L) | 2-seed | 48.00 MiB | 25.43M / 13.63M | 1.2637 | 1.2112 | 1.4742 | 1.1494 | 1.0221 | 1.6456 |
| Kora v4.0 Hybrid (12L, 3:1 DeltaNet) | 2-seed | 12.28 MiB (−74.4%) | 25.44M / 13.64M | 1.2631 | 1.2108 | 1.4729 | 1.1503 | 1.0209 | 1.6480 |
| Kora v4.0 Hybrid-Loop2-V4A (18L) | 2-seed | 20.41 MiB (−57.5%) | 25.44M / 13.64M | 1.25955 (−0.00415) | 1.2071 (−0.00405) | 1.46925 | 1.14505 | 1.0195 | 1.63505 (−0.01050) |

</details>

### G4 controls

<details><summary>131.8M tokens, matched active parameters and domain scores</summary>

These G4 experiments share a tokenizer, packed example order, 131,761,154 valid targets and seed 4829. The Transformer uses GQA, RoPE, QK-Norm and SwiGLU. The v2 joint multi-token prediction (MTP) run, E1, and the Transformer each have 56,637,968 active main parameters plus a 3,672,704-parameter draft. E1 uses 119,924,866 vs 138,413,056 main matrix + CanonConv FLOPs/token (−13.36%). The count excludes routing overhead, memory traffic and training operations.

| Model (131.8M tokens) | Params, active / total | Mix BPB ↓ | vs Transformer | Code BPB ↓ | Held-out Wiki BPB ↓ | Repeat-Rare BPB ↓ | ARC-Easy ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard Transformer | 60.31M / 60.31M | 1.0377 | baseline | 0.7778 | 1.5331 | 0.8350 | 35.2% |
| Kora Dense | 60.31M / 60.31M | 0.9800 | −5.57% | 0.7136 | 1.4399 | 0.6927 | 34.7% |
| Kora Dense + FastWeight memory | 60.31M / 60.31M | 0.9512 | −8.34% | 0.6898 | 1.4133 | 0.6561 | 37.8% |
| **Kora v2 sparse MoE**, joint MTP | 60.31M / 107.5M | **0.9338** | **−10.01%** | **0.6730** | 1.4001 | **0.6482** | 36.4% |
| **Kora v2 sparse MoE**, no MTP (frozen design) | 56.64M / 103.8M | 0.9350 | −9.90% | 0.6767 | **1.3988** | 0.6506 | **39.8%** |

- Wiki is held-out WikiText. Repeat-Rare scores earlier repeats in those documents. Group separation alone cannot exclude cross-source text overlap.
- Parameter totals include the draft where present. The no-MTP row omits it. KoraFlash is a proposed separate drafter. ARC-Easy shows raw accuracy. Normalized accuracy is 36.5% for the no-MTP run and 33.0% for the Transformer.
- FastWeight, a 16 KiB online memory, helps dense models but trailed plain MoE by 0.0017 BPB, so Kora v2 leaves it out.
- **Equal elapsed time, interpolated.** At 477.6 s, the Transformer had finished 131.8M targets and the dense FastWeight model had seen about 84.8M. Their probe BPBs were 1.0566 and 1.0299 respectively.

</details>

### B200 and H100

<details><summary>1 GiB tournament, confidence intervals and flagship training settings</summary>

The [scorecards](../benchmarks/kora_v30_wave12_14/scale_arena_u1024m_b200_s4829_scorecards.md) and [JSON summary](../benchmarks/kora_v30_wave12_14/scale_arena_u1024m_b200_s4829_summary.json) cover 263,395,946 unique targets, 8,045 steps and no document repeats on seed 4829. The direct baseline has 25,427,085 stored / 13,630,605 active parameters and 6.55 MB BF16 KV. This gives 19.32 tokens per active parameter vs 1.16 in Wave 14. Intervals resample documents within a run. The bootstrap win fraction (p_beat) uses 5,000 draws. HE and MBPP score reference solutions in bits per byte.

| B200 run | Mix BPB ↓ (Δ vs baseline) | p_beat | OOD Wiki ↓ (doc wins) | Rare ↓ | ARC ↑ | Hella ↑ | PIQA ↑ | LAMB ↑ | HE / MBPP BPB ↓ | Steady tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| V27_Base (baseline) | 0.94731 | — | 1.40339 | 0.65301 | 35.86% | 26.72% | 57.24% | 17.60% | 0.7881 / 1.1045 | 226.5K |
| V30_E2_E3_E4_E5 | 0.94783 (+0.00052) | 0.149 | 1.40392 (41.9%) | 0.65557 | 36.83% | 26.94% | 56.47% | 16.57% | 0.7773 / 1.1051 | 208.8K |
| V30_E2_E4_E5_ZC4_V5 | 0.94568 (−0.00163) | 1.000 | 1.40005 (75.8%) | 0.65084 | 37.58% | 26.83% | 57.24% | 17.64% | 0.7733 / 1.1038 | 208.9K |
| EV_GrandStack | 0.94445 (−0.00286) | 1.000 | 1.40175 (64.5%) | 0.65628 | 37.33% | 27.02% | 56.37% | 17.08% | 0.7777 / 1.1113 | 200.5K |
| L1_LoopCore2x (−33.3% stored, 23.82 t/a) | 0.96246 (+0.01515) | 0.000 | 1.42287 (3.2%) | 0.66358 | 35.86% | 26.98% | 56.53% | 17.27% | 0.8023 / 1.1312 | 226.9K |

- **Copy verification.** The configuration with per-head pointer updates (E3) lost 0.00052 Mix, 0.00256 Rare and 1.03 percentage points on LAMBADA. Removing the split and adding V5 improved Mix (95% CI [−0.00258, −0.00075]), Wiki (−0.00334), Rare (−0.00217), ARC (+1.73 points) and HumanEval reference BPB (−0.01486), with 63.93/64 semantic keys. The 11 comparisons use raw multiple-choice accuracy. Normalized PIQA fell by 0.598 points. Changing both settings limits attribution.
- **Full stack.** E1–E5 plus V1–V5 led on Mix without weight averaging (95% CI [−0.00386, −0.00181], 64/64 keys). English, Cosmopedia and code improved by 0.00191, 0.00353 and 0.00376 BPB. Rare (+0.00327), LAMBADA (−0.52 points), PIQA and MBPP (+0.00686) regressed. The B200 follow-up without E1 and E3 scored 1.02856 at step 4,022 (131.8M tokens, −0.00620 vs baseline, compared with −0.00479 for the full stack) before the budget ran out at step 4,500.
- **Earlier loop.** With 33.3% fewer weights and 23.82 tokens per active parameter, its gap grew from +0.00654 at step 670 to +0.01628 at 8,045 (slope +0.00516). The v4.0 loop keeps the stored size.

| Pass 5c · 131,072 tokens/step | 1K tok/s | 2K tok/s | 4K tok/s | WSD avg tok/s | Speedup vs initial | Peak VRAM | Step-14 loss parity |
|---|---:|---:|---:|---:|---:|---:|---|
| NVIDIA H100 80GB (sm_90, accum=2) | 199.0K | 185.0K | 178.7K | 190.5K | 3.82× | 56.78 GiB (from >79.2 OOM) | 11.49684 vs 11.4981 |
| NVIDIA B200 (sm_100, accum=1) | 346.2K | 312.5K | 299.7K | 326.8K | 6.55× | 107.98 GiB (−34.0 GiB) | 11.49734 vs 11.49761 (Δ=0.00027) |

- **510M setup.** The [pretrainer](../kora_510m_prod/README_510M.md) targets 80–192 GiB Hopper and Blackwell GPUs. CUDA Graphs use stable BF16 buffers, compiled blocks, fused Triton stream and depth operations, exact four-key rescoring and 8,192-token loss chunks. The model stores 510,419,501 parameters, activates 160,064,045 and uses 57 MiB BF16 KV at 4K. It keeps monolithic pointer updates (decay 0.03) with E2, ZClip-4, E4 and E5. `--no-v30-dynamics` restores v2.7 training.
- **Qualification.** CPU checks passed 35/35 pretraining and 9/9 post-training sections. The [live H100 audit](../benchmarks/kora_v30_wave12_14/audit_510m_posttrain_h100_stage4.json) verified Stage 2 KoraFlash initialization and resume, bit-exact Stage 3 instruction tuning resume (5.78502369 / 5.87122917) and Stage 4 Dr.GRPO replay in IEEE FP32 (61/96 proposals accepted, max log-probability error 5.25e−6, 13.46 GiB). Linux libseccomp2 passed HumanEval/129 and MBPP/367 and rejected `import os`.

</details>

### Rust engine measurements

<details><summary>Decode rates, parity checks and training kernels</summary>

**Kora-150M decode rates in tokens/s**

The memory-mapped KORA1 image bundles weights, tokenizer and configuration. The runtime supports seeded sampling and speculative decoding on CPU, Vulkan and CUDA.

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

- **Vulkan².** [RX 7900 XTX medians](../kora_rs/audit_vulkan_pass2_clean.json) on a single text prompt with trained RLVR weights reached 3,598.0 tokens/s Q8 and 4,946.3 Q4_0 with speculation (85.3% and 88.2% acceptance). Three repeats generated 64 tokens at batch 1 and 384 per lane at batch 32. Compare the same prefixes. Bit-exact checks compare token IDs within a backend. The report lacks per-run CPU hashes.
- **CPU¹ and CUDA³.** [CPU rates](../benchmarks/kora_rs_step10_cpu.json) use synthetic 189.1M weights with zero draft acceptance. [A100](../benchmarks/kora_rs_a100_bench.json) and [G4](../benchmarks/kora_rs_g4_bench.json) checks cover only tested IDs and modes. The [824.5 tokens/s server result](../benchmarks/kora_rs_g4_step10_q4_eval.json) covers one 96-token answer (97.9% acceptance, matching streaming and JSON output). The server processes one request at a time. CUDA expands packed weights to FP32, while Vulkan keeps them packed.

**Sparse CPU rates on the Ryzen 7 9800X3D**

| Model (Ryzen 7 9800X3D, AVX-512, 6 threads) | Storage | Greedy B1 (tok/s) | Prefill B1 (tok/s) | B8 / B16 / B32 (tok/s) | Peak RSS (B1) |
|---|---|---:|---:|---:|---:|
| 103M trained (Kora v2.7 / drop-in v3.0-E) | Q4_0 (65.58 MB) | 4,248.1 | 9,042.5 | 4,703.9 / 5,482.4 / 5,378.4 | 69.95 MiB |
| 103M trained | Q8_0 (107.88 MB) | 1,929.2 | 5,931.0 | 3,739.9 / 3,921.1 / 4,029.9 | 116.04 MiB |
| 103M trained | BF16 (208.48 MB) | 851.4 | 4,937.8 | 2,488.0 / 2,717.2 / 2,945.5 | 211.92 MiB |
| 510M-A160M synthetic | Q4_0 (313.14 MB) | 2,024.3 | 3,907.8 | 1,732.6 / 1,477.8 / 2,075.4 | 303.68 MiB |
| 510M-A160M synthetic | Q8_0 (523.94 MB) | 759.7 | 2,249.4 | 855.2 / 1,410.8 / 1,565.4 | 515.05 MiB |

- **Sparse CPU.** The 1.51 MB engine (1,515,008 bytes) allocates no heap memory inside decode loops. Its tokenizer matched 510/510 tests. On a Ryzen 7 9800X3D (six AVX-512 threads), trained 103M Q4_0 reached 4,248.1 tokens/s at batch 1 and 5,482.4 at batch 16. The 510M result of 2,024.3 at batch 1 used synthetic weights. The [Phase 2 audit](../kora_rs_v27/audit_kora_rs_v27_phase2.json) and [v3.0-E export test](kora_v30_wave14_final_report.md) cover throughput and parity. Seed 4829 Q4_0 (65,578,368 bytes, 296 tensors) matched PyTorch on 64/64 greedy tokens, with maximum logit and probability errors of 9.78e−6 and 8.05e−6 and zero prefill/decode or cross-document difference.
- **Burn 0.22.1 and CubeCL 0.11.4.** The [Vulkan trainer](../kora_rs_burn/README.md) runs 16 fused SPIR-V kernel families without PyTorch, ROCm or C++. The suite passed 351/351 CPU tests (including clean checkouts without local fixtures) and 4/4 PyTorch parity checks with zero training loss difference. DeltaNet uses SiLU queries and keys, Householder β in (0, 2) and 64-channel Kimi KDA (`CHUNK=32`, at most 14.72 KiB shared memory). See the [18 design papers](../kora_rs_burn/docs/architecture_proposals/README.md).
- **Native Rust ROCm/HIP (`kora-rs-hip`).** The [zero-dependency HIP trainer](../kora_rs_hip/README.md) binds directly to ROCm 7.2+ (`amdhip64`, `hiprtc`, `rocblas`) with 106+ Wave32 `gfx1100` kernels (`0` atomics, `0 B` scratch spills), 256-solution `hipBLASLt` GEMM autotuning, 4-segment model + optimizer `hipGraph`, exact Burn `commit_load_1d` MoE balancing, and SHA-256 bit-exact `--resume`. Live RX 7900 XTX v5.0 Lean-A steady speeds reach **80.6K tok/s** (Arena 25M 1K, `4.69 GiB`, `1.80×` Vulkan), **41.5K tok/s** (Kora-150M 4K, `9.32 GiB`, `1.90×` Vulkan), and **18.2K tok/s** (Flagship 510M 4K without grad-ckpt, `20.65 GiB`, `2.00×` Vulkan). Passed 82/82 CPU tests, live `audit-all` (`0.00e0` cross-BOS leak), and cross-engine `.kbin` parity with `kora-rs-burn` on a 65.5M-token Kora-150M mini-pretrain (`1.0104` Mix BPB, `0.7981` Code, `1.3500` OOD Wiki).

</details>

<details><summary>Optional local server and GPU builds</summary>

After following the [CPU quick start](../README.md#shipped-weights-kora-150m-kora-v1), stay in `kora_rs/` with the verified weights.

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

For Burn, run these checks from `kora_rs_burn/`. The last command requires Vulkan hardware.

```bash
cargo test --release --lib
cargo test --release --test integration_parity
cargo run --release -- audit-kernels
```

</details>

### Additional v1 evaluations

<details><summary>Task scores, training records and executable provenance</summary>

| Additional evaluations | Base | Instruct | RLVR | Notes |
|---|---:|---:|---:|---|
| ARC-Easy, acc / norm ↑ | **54.71%** / 47.81% | 51.35% / 48.44% | 51.30% / **48.61%** | |
| ARC-Challenge, acc / norm ↑ | 23.63% / **26.88%** | 22.18% / 24.40% | — | |
| HellaSwag, acc / norm ↑ | 30.31% / **33.86%** | 30.07% / 33.12% | — | |
| PIQA, acc / norm ↑ | **62.40%** / 61.81% | 61.10% / 59.79% | 61.37% / 60.17% | |
| BoolQ, acc / norm ↑ | 50.21% / 61.96% | 52.91% / 61.47% | — | Below the 62.17% always-"yes" baseline |
| LAMBADA, full-word exact ↑ | **31.05%** | 30.51% | — | |
| WikiText-103 perplexity ↓ | **19.02** | 25.00 | 25.17 | |
| MTP draft acceptance | 88.5% | 91.7% / 94.1% | 92.3% / 93.8% | Bit-exact on HumanEval / MBPP runs for SFT and RLVR |

The shipped dense decoder has 16 layers, width 768, GQA 12/4, 2,048 positions and a 32,768-token BPE vocabulary. It stores 189,108,388 parameters including a one-step draft (180,453,668 without it). The Base and Instruct headers record 10,003,415,040 and 100,663,296 tokens. Their reported 41.5-hour and 35-minute training times lack full timing logs. The [RLVR report](../benchmarks/kora_150m_rlvr_summary.json) records 120 updates in 1,082.53 s on G4.

[GitHub Releases v0.1.0](https://github.com/SizRex/kora/releases/tag/v0.1.0) provides nine KORA1 images, CPU and Vulkan executables, and [checksums](https://github.com/SizRex/kora/releases/download/v0.1.0/SHA256SUMS.txt). **The tag points to Pass 1 (`23d85db`).** The current `kora-rs-windows-x86_64-vulkan.exe` corresponds to [Pass 2 sources at `4eb377e`](https://github.com/SizRex/kora/commit/4eb377eca8ad1e94b65c108d7ecc184d56ba2a8c), SHA-256 `1e99df6082926ffbf209251be13f9958ad9e05bc8f228a7b0a6faa9be72c62b9`. See [binary provenance](../kora_rs/README_VULKAN.md#release-provenance).

</details>

## Diagrams

Open a figure link at full size for dense labels. Each figure lives in [`diagrams/`](diagrams/) as a light and dark SVG pair, generated by [`render_diagrams.py`](diagrams/render_diagrams.py). Pages select the reader's color scheme. From the repository root, `python -B docs/diagrams/render_diagrams.py --verify` checks data, SVG bytes, inventory and contrast without writing. Use `--write` explicitly to regenerate both themes.

> **Unified Color Key**
>
> - **Charts** use gray for the reference, blue for intermediate models or domain gains, green for the best result or main gain, amber for other hardware or trade-offs, and red for regressions or rejected runs.
> - **Architecture diagrams** use neutral tones for the main path and normalization, blue for GQA or DeltaNet, amber for sparse experts, CopyDoc or speculative decoding, and green for memory, KV savings or the recurrent loop.

| Figure | Shows | Used in |
|---|---|---|
| [Kora v5.0 Lean-A architecture](diagrams/kora_v50_architecture_light.svg) · [dark](diagrams/kora_v50_architecture_dark.svg) | 3:1 channel-wise Kimi KDA, 2 Shared Global KV banks (`−82.5%` 4K KV), Zero-Centered RMSNorm, iso-parameter FFN, Top-2 Sparse MoE and opt-in Ouro early-exit | [README · How Kora Works](../README.md#how-kora-works) |
| [Kora v5.0 & Pure-Rust GPU benchmarks](diagrams/kora_v50_benchmarks_light.svg) · [dark](diagrams/kora_v50_benchmarks_dark.svg) | Two-seed v3.0 → v5.0 Lean-A probe (`1.2572` Mix, `−0.0152` OOD Wiki), Vulkan ladder and `kora-rs-hip` 1.80×–2.00× RX 7900 XTX scaling | [README · Benchmarks & Scaling](../README.md#benchmarks--scaling) |
| [Kora v4.0 Hybrid-Loop architecture](diagrams/kora_v40_hybrid_loop_architecture_light.svg) · [dark](diagrams/kora_v40_hybrid_loop_architecture_dark.svg) | Earlier 3:1 scalar Gated DeltaNet + SharedSemBank with fresh Top-2 expert routing on Pass 2 | [README · Earlier architecture schematics](../README.md#how-kora-works) (collapsed) · [Burn](../kora_rs_burn/README.md) |
| [Kora v4.0 & Burn/CubeCL benchmarks](diagrams/kora_v40_burn_benchmarks_light.svg) · [dark](diagrams/kora_v40_burn_benchmarks_dark.svg) | Archived alias of the Burn/CubeCL v4.0–v5.0 benchmark chart | [Burn](../kora_rs_burn/README.md) |
| [1 GiB Chinchilla & 510M cloud](diagrams/kora_chinchilla_1gib_tournament_light.svg) · [dark](diagrams/kora_chinchilla_1gib_tournament_dark.svg) | Five 25M runs on 263.4M unique tokens and separate 510M hardware checks | [README · Benchmarks & Scaling](../README.md#benchmarks--scaling) |
| [Kora vs Transformer](diagrams/kora_vs_transformer_light.svg) · [dark](diagrams/kora_vs_transformer_dark.svg) | Dense baselines for three separate token budgets on RX 7900 XTX and G4 | [README · Kora vs a Standard Transformer](../README.md#kora-vs-a-standard-transformer) |
| [Kora v3.0 benchmarks](diagrams/kora_v30_benchmarks_light.svg) · [dark](diagrams/kora_v30_benchmarks_dark.svg) | Two-seed Wave 14 quality, ROCm Pass 4 training and Rust CPU decoding | [README · Historical arenas](../README.md#benchmarks--scaling) (collapsed) · [Research log](RESEARCH_LOG.md) |
| [Kora v3.0 decoder block](diagrams/kora_v30_decoder_block_light.svg) · [dark](diagrams/kora_v30_decoder_block_dark.svg) | Two residual streams, gated attention and sparse experts in a routed layer | [README · Earlier architecture schematics](../README.md#how-kora-works) (collapsed) |
| [Tri-Memory mechanics](diagrams/kora_tri_memory_mechanics_light.svg) · [dark](diagrams/kora_tri_memory_mechanics_dark.svg) | Short patterns, learned associations and copying within a document | [README · How Kora Works](../README.md#how-kora-works) |
| [Kora v3.0-E training dynamics](diagrams/kora_v30_training_dynamics_light.svg) · [dark](diagrams/kora_v30_training_dynamics_dark.svg) | How four v3.0-E training controls leave the deployed decoder unchanged | [README · How Kora Works](../README.md#how-kora-works) |
| [Rust CPU decoder & KoraFlash](diagrams/kora_rs_decoder_speculative_light.svg) · [dark](diagrams/kora_rs_decoder_speculative_dark.svg) | Draft verification and rollback in the sparse Rust CPU decoder | [README · Speculative decoding](../README.md#native-rust-engines) (collapsed) · [Sparse CPU engine](../kora_rs_v27/README.md) |
| [Kora v2.7 benchmarks](diagrams/kora_v27_benchmarks_light.svg) · [dark](diagrams/kora_v27_benchmarks_dark.svg) | 65.83M-token RX results, learning curves and training speeds | [README · Historical arenas](../README.md#benchmarks--scaling) (collapsed) |
| [Kora v2.7 architecture](diagrams/kora_v27_architecture_light.svg) · [dark](diagrams/kora_v27_architecture_dark.svg) | Proposed 14-layer model and smaller training experiments | [README · Earlier architecture schematics](../README.md#how-kora-works) (collapsed) |
| [Kora v1 architecture](diagrams/kora_v1_architecture_light.svg) · [dark](diagrams/kora_v1_architecture_dark.svg) | Kora-150M, the released dense decoder | [README · Earlier architecture schematics](../README.md#how-kora-works) (collapsed) |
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
