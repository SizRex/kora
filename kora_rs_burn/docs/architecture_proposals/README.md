# Kora v3.1 / v4.0 / v5.0 Architecture Research Suite

**Pure-theory architectural design series · 18 papers & blueprints · ~176,000+ words · December 2026**

This directory contains ten independent, mathematically grounded design papers analyzing every subsystem of the **Kora v3.0** architecture (`Arena 25M Base / V_Stack`: `25,427,085` stored / `13,630,605` active; `Flagship 510M`: `510,419,501` stored / `160,064,045` active) directly against the verified Rust/Burn `0.22.1` implementation in [`src/`](../../src/).

> **Evidence discipline.** All parameter counts, memory budgets, FLOP counts, operator norms, and recall/collision bounds in these papers are analytical derivations from the actual source contracts. All projected held-out BPB improvements, throughput speedups, length-extrapolation curves, and quantization deltas are **falsifiable experimental hypotheses**, not measured results. Every paper includes a prioritized iso-parameter Arena 25M ablation protocol with explicit rejection gates.

---

## 1. Master Paper Index

| # | Document | Size | Subsystem & Core Diagnosis | Headline Proposals | Primary Track |
|---:|---|---:|---|---|---|
| 01 | [Residual Stream Topology & Depth Routing](01_mhc_stream_topology_and_routing.md) | ~9.1K words | Existing `mHC2` preserves unit spectral norm, but its direct contrast path retains only **6.14%** after 14 blocks at prior logits. | 3-stream mean-preserving Cayley rotations; identity-initialized rank-2 unified depth routing; lexical/semantic/structural stream specialization. | v4.0 |
| 02 | [LatinXOR v2 & Spectral E2 Geometry](02_next_gen_sem_bank_and_e2_geometry.md) | ~8.8K words | Full side-key utilization can mask diagonal joint-address collapse (`64/4,096` Arena, `128/16,384` Flagship); idealized spherical discrepancy is `0.59%` of the current hinge. | Walsh-packed LatinXOR (`2x–4x` logical address blocks at matched core FLOPs); spectral E2 + delayed Sinkhorn + hard coverage; `264 KB` Flagship episodic delta-rule cache. | v3.1 & v4.0 |
| 03 | [DualCopyDoc v2 & 128K Copy Retrieval](03_copydoc_witness_and_retrieval_head.md) | ~9.2K words | Dense pairwise copy scores and linear KV pointer scans scale quadratically in training and linearly per decode step. | Exact continuation count index + bounded sparse neural pointer (`55.19 MiB` total at `128K`); recursive Witness + 8-token `PhraseCopy`; calibrated uncertainty gate + adaptive base-gradient floor. | v3.1 & v4.0 |
| 04 | [Hierarchical SkipHashEngram (`N3`)](04_engram_ngrams_and_hierarchical_lexicon.md) | ~9.3K words | At Arena scale, 723K bigrams collide `97.17%` of types into 20,480 buckets, costing `29.43%` Zipf probability mass to more frequent occupants. | `N3` hierarchy (private unigram residual + byte suffix backoff + skip-4 in 8 lookups); frequency-tiered exclusive rows + `6.32x` INT4 / `8x` PQ compressed tails; pre-L0 lexical router synergy. | v3.1 & v4.0 |
| 05 | [Hybrid Sequence Mixers, MLA & Long-Context RoPE](05_attention_hybrid_linear_and_rope_v4.md) | ~9.5K words | GQA trunk KV, training attention maps, and copy history pressure three separate budgets as context grows toward `64K–128K`. | `Kora-Hybrid` 3:1 Gated DeltaNet + Global GQA (`3.5x–4x` KV cut with multi-BOS proofs); `Kora-MLA` (`2.3x–4x` KV compression preserving V4 algebra); Windowed-512 + global anchor NoPE/YaRN. | v3.1 & v4.0 |
| 06 | [Fine-Grained MoE, Dynamic-K & Zero-Collapse Routing](06_moe_routing_zero_drop_and_granularity.md) | ~10.0K words | Zero-drop routing still permits co-selected expert clones (vanishing softmax router gradients) and uniform compute on trivial tokens. | Iso-budget fine-grained MoE (`24x144 Top-4` Arena, `48x432 Top-4` Flagship); causal Dynamic-K (`0..4` experts, mean 2); depth-varying granularity + evidence-based expert revival. | v4.0 |
| 07 | [Beyond Optim510M: Spectral μP, Polar-Express & Power-EMA](07_optim_v4_second_order_and_scaling_laws.md) | ~12.6K words | Shared numeric hyperparameters shift meaning across scales (`25M -> 510M -> 2B -> 7B`); experts account for **80.7% (Arena)** and **90.1% (Flagship)** of polar GEMM FLOPs. | Exact spectral μP / CompleteP transfer rules across all 7 Kora parameter groups; interval-minimax Polar-Express (`30–40%` fewer polar GEMMs); event-time sparse momentum + streaming Power-EMA. | v3.1 & v4.0 |
| 08 | [KoraFlash v2, Native MTP-4 & Speculative Trees](08_koraflash_speculative_and_mtp_v2.md) | ~9.3K words | KoraFlash v1 drafts 1 token while discarding the Witness source alignments already computed by `DualCopyDoc`. | Parameter-free Witness-aligned `KoraFlash v2` (`4–8`-token copy drafts); native pretrain `MTP-4` (`+8.07M` params, `1.58%` of Flagship); closed-form `KoraTree` width/depth policy for AVX-512 `Q4_0` vs Vulkan `F16` + `KORA2 v3`. | v3.1 & v4.0 |
| 09 | [Recurrent Depth, Provenance-Aware Copy & Dr.GRPO v2](09_reasoning_rlvr_and_posttrain_architecture.md) | ~11.3K words | Fixed-depth 510M struggles on multi-step chains, `DualCopyDoc` faithfully copies earlier scratchpad errors, and outcome-only RLVR wastes unanimous-failure groups. | Zero-parameter `Kora-Loop` (repeating L4–L9 up to 32 effective block visits); think-scoped provenance-aware `DualCopyDoc`; `Dr.GRPO v2` (adaptive sampling, symbolic partial credit, self-distillation, verified replay). | v3.1 & v4.0 |
| 10 | [Hardware-Aware Co-Design for Rust, Burn & CubeCL](10_hardware_aware_rust_cubecl_kora_v4.md) | ~10.5K words | Odd widths (e.g. V1 `443`), unbounded `ReLU²` (`256^2 > F16::MAX`), dense host/device intermediates, and serial scatter bottlenecks limit RDNA3 WMMA and AVX-512 `Q4_0`. | `mod 64 == 0` v4 family (`25.43M`, `510.46M`, `1.500B`); bounded squared activations (`<= 256`) + calibrated Hadamard rotations; 4 `#[cube]` kernel specs (FlashAttention, Compact MoE, Segmented Engram, Fused Copy-CE). | v3.1 & v4.0 |
| 11 | [CubeCL 0.11.4 & Burn 0.22.1 Exact Kernel Blueprints](11_cubecl_011_exact_kernel_blueprints.md) | Engineering spec | Custom fused kernels must match Burn `0.22.1` Dispatch/Fusion/Autodiff and CubeCL `0.11.4` APIs verbatim. | Type-checked `#[cube]` + `Backward` blueprints for FlashAttention (`16 KiB` LDS), indirect Dropless MoE, segmented Engram backward, and fused `DualCopyDoc` + Witness (`9.06 MiB` vs `1.50 GiB` at 4K). | v3.1 & v4.0 |
| 12 | [RX 7900 XTX & Arena 25M Experiment Playbook](12_arena25m_v31_v40_experiment_playbook.md) | Operator runbook | Translating protocols and ablations into repeatable single-GPU-process runs without flag drift or checkpoint collisions. | 45 verified PowerShell blocks & 50 CLI commands covering Arms 0–4, full `1 GiB` (`8,045` steps) Arena Base vs `V_Stack` Chinchilla runs, atomic resume, Stage 2–4 post-training, and profiling decision trees. | v3.0 & v3.1 |
| 13 | [Kimi KDA Channel-Wise DeltaNet (CubeCL)](13_kimi_kda_channelwise_deltanet_cubecl.md) | ~9.3K words | Scalar per-head DeltaNet decay limits per-channel state retention across heterogeneous token patterns. | Channel-wise rank-32 KDA forget gate with exact `CHUNK=32` directional WY factorization, zero FP32 atomics, `<= 14.7 KiB` LDS, exact multi-BOS reset, zero extra KV bytes. | v4.5 |
| 14 | [Ouro Adaptive Early-Exit Loop Core](14_ouro_adaptive_early_exit_loop_core.md) | ~10.9K words | Fixed `Loop2`/`Loop3` spends uniform extra depth on trivial and hard tokens alike. | Shared FP32 `OuroHaltHead` (`+513` Arena / `+1,537` Flagship params), KL-regularized exit distribution, and causal `A-carry` early-exit KV/DeltaNet decode policy. | v5.0 |
| 15 | [Global-Layer KV Compression (Shared KV, MLA, YaRN)](15_global_layer_kv_compression_shared_mla_yarn.md) | ~9.7K words | Remaining global GQA layers dominate long-context KV footprint past 16K–256K. | Two shared global KV banks (`L3`/`L7` + `Loop2/3` reuse) cutting global KV by `33%` while preserving full V4 value routing; unified sparse block index & AMP KV sizing. | v4.5 & v5.0 |
| 16 | [v5.0 Wall-Clock ROI Pruning & RLVR Stability](16_v50_wallclock_roi_pruning_and_minimax_rlvr_stability.md) | ~11.9K words | Evaluates `ΔBPB / Δms` ROI across subsystems and guards hybrid DeltaNet/Loop models against Stage 4 Dr.GRPO drift. | Iso-parameter `Lean-A` (reinvesting SemBank+E2 budget into mod-64 FFN) and 5 RLVR stability guards (`|logp_drift| < 1e-4`, `0.25x` DeltaNet gate LR scaling). | v5.0 |
| 17 | [Edge Co-Design: PLE, Zero-Centered RMSNorm & KTDL](17_v50_edge_co_design_ple_distillation_vs_lfm2_qwen35_gemma4.md) | ~11.4K words | Benchmarks Kora v4/v5 memory traffic against LFM2, Qwen3.5, and Gemma 4 at edge Q4_0 decode budgets. | Zero-centered RMSNorm (`(1 + delta)`), `PLE + Engram` static lookup budget, offline Top-K distillation binary container (`KTDL0001`), and `KORA2 v3` roadmap. | v4.5 & v5.0 |
| 18 | [v4.5 / v5.0 Master Implementation & Experiment Roadmap](18_v45_v50_master_implementation_and_experiment_roadmap.md) | ~13.2K words | Coordinates release ladder, file ownership, parity gates, and 2-seed ablation protocols. | Release ladder from `v4.5 Precision Hybrid` (`KDA + SharedKV + ZC`) to `v5.0 Adaptive Lean` (`Iso-Lean-A + Ouro`) and Flagship 4K `< 16 GiB` gate. | v4.5 & v5.0 |

---

## 2. Five Cross-Cutting Architectural Insights

1. **Zero-Cost Diagnostics Before Structural Changes.**
   Multiple papers uncover failure modes that standard training metrics hide: `SharedSemBank` can report 100% side-key utilization while collapsing onto a 1D diagonal (`02`); balanced MoE load counts can hide functionally identical expert clones that starve router softmax gradients (`06`); `mHC2` keeps unit spectral norm while damping stream contrast to `6.14%` (`01`); and `DualCopyDoc` can copy wrong intermediate `<think>` calculations as eagerly as prompt constraints (`09`). Auditing these signals on existing v3.0 checkpoints costs almost zero compute and determines which structural upgrades are justified.
2. **Separate Execution-Schedule Wins (`v3.1`) From Checkpoint-Breaking Topology (`v4.0`).**
   Paper `10` draws a sharp engineering boundary: layer-wise activation checkpointing (`src/remat.rs`) + analytical `O(ce_chunk)` Copy-CE (`src/copy.rs`), Polar-Express Newton-Schulz (`07`), Windowed-512 attention schedules (`05`), Witness-aligned parameter-free copy drafting (`08`), calibrated copy gates (`03`), and `Dr.GRPO v2` (`09`) can all be evaluated without breaking existing weight formats or re-designing the full trunk.
3. **Sparse Tables Live on Observation Time, Not Optimizer Time.**
   Papers `04` and `07` converge on the same scaling law: as vocabulary, hash moduli (`20K -> 262K -> 1M`), and semantic tables (`64^2 -> 128^2 -> 256^2`) grow, average per-row update frequency drops by an order of magnitude at fixed batch size. Treating sparse rows with uniform dense-step decay and momentum corrupts rare-entry memory; event-time momentum (`07`) and frequency-tiered exclusive addressing (`04`) directly fix this mismatch.
4. **Hardware-Aligned Geometry Removes Friction on Both RDNA3 and AVX-512.**
   Paper `10` shows that enforcing `dim % 64 == 0` across all dense, shared, and expert widths eliminates L1 `443/448` tile waste, aligns `Q4_0` 32-weight blocks cleanly, and ensures every 2D projection qualifies for batched NorMuon/Polar-Express (`07`). Bounding `ReLU²` activations pre-square (`<= 256`) resolves F16 overflow structurally while calibrated Hadamard rotations protect `Q4_0` quantization sensitivity across router logits, 4-key retrieval, and copy mass.
5. **Memory Hierarchy + Copy Alignment Is Kora's Compounding Differentiator.**
   Rather than adding generic transformer parameters, Kora's strongest theoretical leverage comes from tightening the loop between its existing specialty subsystems: lexical `N3` Engram feeding local routing (`04`), Walsh-packed `LatinXOR` + episodic delta cache (`02`), sub-quadratic `DualCopyDoc v2` with provenance tracking (`03`, `09`), and reusing Witness alignments for `4–8`-token exact speculative drafts (`08`).

---

## 3. Unified Release Roadmap

### Track A — Kora v3.1 (Low-Risk / Checkpoint- or Schedule-Compatible)
Already implemented in **Wave 8** of `kora_rs_burn`:
- Exact layer-wise activation checkpointing ([`src/remat.rs`](../../src/remat.rs)) and exact analytical `O(ce_chunk)` Copy-CE ([`src/copy.rs`](../../src/copy.rs)), reducing Flagship 510M @ 4K F16 VRAM from `36.98 GiB` down to **`~15.5 GiB`** inside a single 24 GiB RX 7900 XTX.
- Pre-allocated geometric-growth `KoraKvCache` ([`src/kv_cache.rs`](../../src/kv_cache.rs)) eliminating `O(T)` `Tensor::cat` decode reallocations.

Next v3.1 experimental candidates (in priority order):
1. **Joint-address & clone telemetry (`02`, `06`)** — log 2D semantic address entropy and co-selected expert cosine similarity during Arena runs.
2. **Polar-Express minimax polynomial (`07`)** — drop-in replacement for Newton-Schulz on expert banks (`80.7%–90.1%` of polar GEMM FLOPs) + streaming Power-EMA vs `TriSWA`.
3. **Windowed-512 attention + global anchor layers (`05`)** — zero parameter-shape change; directly tests long-context memory and extrapolation.
4. **Calibrated copy uncertainty gate + adaptive base-gradient floor (`03`)** — isolated readout ablation on existing dense `DualCopyDoc`.
5. **Parameter-free Witness `KoraFlash v2` drafter (`08`)** — pure inference-time multi-token copy proposer with exact target verification.
6. **Provenance-aware copy + `Dr.GRPO v2` post-training (`09`)** — Stage 3/4 improvements at zero extra deployed parameters.

### Track B — Kora v4.0 (Clean-Break Hardware-Aligned Architecture)
Proposed unified topology pending Arena 25M gate clearance:
- **Mod-64 aligned parameter family (`10`)**: `25.43M / 510.46M / 1.500B` stored with bounded `ReLU²` (`<= 256`) and optional calibrated Hadamard rotations for `Q4_0`.
- **Sequence & Residual Core (`01`, `05`)**: 3-stream Cayley residual transport (`01`) + 3:1 `Kora-Hybrid` Gated DeltaNet / Global GQA (`05`) for `3.5x–4x` KV reduction at long contexts.
- **Sparse Compute & Memory (`02`, `04`, `06`)**: Fine-grained `24x144` / `48x432 Top-4` MoE with optional Dynamic-K (`06`), frequency-tiered `N3` Engram (`04`), and Walsh-packed `LatinXOR v2` (`02`).
- **Retrieval, Speculation & Reasoning (`03`, `08`, `09`)**: Sub-quadratic `DualCopyDoc v2` (`55.19 MiB @ 128K`), native `MTP-4` (`+1.58%` params if BPB-justified), and optional `Kora-Loop` test-time depth recurrence.
- **Custom CubeCL Kernels (`10`)**: 4 `#[cube]` kernels (causal block FlashAttention, compact descriptor MoE dispatch, segmented Engram backward, fused Copy-CE). See also [`MULTI_BACKEND_AND_CUBECL_ROADMAP.md`](../../MULTI_BACKEND_AND_CUBECL_ROADMAP.md) and [`VULKAN_OPTIMIZATION_REPORT.md`](../../VULKAN_OPTIMIZATION_REPORT.md).

---

## 4. Top-10 Prioritized Arena 25M Ablation Queue

All ablations run on the exact `1 GiB unique` Chinchilla curriculum (`263,395,946` unique targets, 4-domain heldout BPB + OOD Wiki + Copy gain, see [`BENCHMARK_PROTOCOL.md`](../../BENCHMARK_PROTOCOL.md)) against the `Arena 25M V_Stack` (`25,427,085 / 13,630,605`) baseline:

| Priority | Experiment | Source Paper | Parameter Delta | Primary Success Gate |
|---:|---|---|---:|---|
| 1 | Polar-Express minimax NS on expert banks + Power-EMA | [07](07_optim_v4_second_order_and_scaling_laws.md) | `0` | Equal or lower 4-domain mix BPB with measurable optimizer step speedup |
| 2 | Frequency-tiered exclusive rows in `SkipHashEngram` (FP32 iso-budget) | [04](04_engram_ngrams_and_hierarchical_lexicon.md) | `0` | Strictly lower mix & OOD Wiki BPB at identical memory and lookup count |
| 3 | 3-stream Cayley rotation vs 3-stream doubly-stochastic control | [01](01_mhc_stream_topology_and_routing.md) | `0` | Lower mix BPB than both 2-stream `mHC2` and 3-stream stochastic control |
| 4 | Fine-grained `24x144 Top-4` MoE vs `12x288 Top-2` | [06](06_moe_routing_zero_drop_and_granularity.md) | `0` | Lower mix BPB at equal training bytes AND equal wall-clock time |
| 5 | Walsh-packed `LatinXOR v2` (2x blocks) + joint-address entropy audit | [02](02_next_gen_sem_bank_and_e2_geometry.md) | `0` | Higher effective 2D address entropy and lower factual/Wiki BPB |
| 6 | Windowed-512 local + anchor-global attention (and `Kora-Hybrid` 3:1 DeltaNet) | [05](05_attention_hybrid_linear_and_rope_v4.md) | `0` | `<= +0.003` BPB at 1K–4K while unlocking `2x–4x` KV & long-context extrapolation |
| 7 | Bounded `ReLU²` (`<= 256`) + `mod 64` v4 shapes + Hadamard `Q4_0` eval | [10](10_hardware_aware_rust_cubecl_kora_v4.md) | `~0` | No F16 overflow retries; `< 0.005` BPB `Q4_0` degradation vs FP32 |
| 8 | Calibrated `DualCopyDoc` uncertainty gate + exact continuation count index | [03](03_copydoc_witness_and_retrieval_head.md) | `~0` | Higher copy gain on code/Wiki without base LM degradation |
| 9 | Spectral μP transfer freeze (Arena -> 100M / Flagship 510M) | [07](07_optim_v4_second_order_and_scaling_laws.md) | `0` | Zero-retuning LR/WD transfer matches tuned Flagship baseline |
| 10 | Native pretrain `MTP-4` + Witness-aligned `KoraFlash v2` + `Kora-Loop` | [08](08_koraflash_speculative_and_mtp_v2.md), [09](09_reasoning_rlvr_and_posttrain_architecture.md) | `+1.58%` / `0` | `MTP-4` pays for itself in target BPB; `Kora-Loop` beats matched-FLOP sampling |

---

## Related Project Documents

- [Crate Overview & CLI Reference](../../README.md)
- [GPU Benchmark Protocol (Arms 0–4)](../../BENCHMARK_PROTOCOL.md)
- [Vulkan SPIR-V & CubeCL Optimization Report](../../VULKAN_OPTIMIZATION_REPORT.md)
- [Multi-Backend & CubeCL Kernel Roadmap](../../MULTI_BACKEND_AND_CUBECL_ROADMAP.md)
