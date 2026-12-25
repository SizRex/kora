# Kora

Kora is an independent project: an original family of small language models plus a native Rust inference engine, `kora-rs`, built from scratch on single Google Colab GPUs (one A100-80GB or one G4 Blackwell at a time) and a local AMD Radeon RX 7900 XTX. No cluster, no institutional compute budget.

[Results](#kora-vs-a-standard-transformer) · [Architecture](#architecture-kora-v27-510m-a160m) · [Kora-150M](#kora-150m-shipped-weights-kora-v1) · [kora-rs](#kora-rs-native-inference-engine) · [Docs](docs/README.md) · [Research log](docs/RESEARCH_LOG.md) · [Download v0.1.0](https://github.com/SizRex/kora/releases/tag/v0.1.0)

## At a glance

- **G4 arena result.** At 131.8M targets and 60.31M active parameters including the draft, sparse Kora E1 scored 0.93385 vs 1.03772 Mix BPB for a dense Transformer. Its main matrix and CanonConv count was 13.36% lower.
- **Ships real weights.** Kora-150M (Kora v1) was pretrained on 10B tokens, then instruction-tuned and RL-tuned. The RLVR model scores 15.24% HumanEval, 23.60% MBPP and 12.59% GSM8K pass@1.
- **Native inference.** On an RX 7900 XTX, Vulkan Pass 2 decoded trained RLVR weights at 4,946 tok/s (Q4_0) and 3,598 tok/s (Q8) with speculative decoding on one text prompt.
- **Kora v2.7 in the small arena.** At 65.83M targets, one RX run reached 0.97862 validation Mix BPB, 0.00778 below v2.6 (95% document interval [−0.00881, −0.00677]) and 11.56% below the local Transformer. D1–D4 add no inference parameters, counted matrix FLOPs or nominal BF16 KV versus **v2.5** in this arena.

| Version | Status | Size | Evidence |
|---|---|---|---|
| **Kora v1** (Kora-150M) | Shipped ([weights](https://github.com/SizRex/kora/releases/tag/v0.1.0)) | 189.1M parameters, dense | Full 10B-token pretraining, SFT and RLVR |
| **Kora v2** | Architecture frozen | Proposed 14-layer sparse MoE | 60M-active arenas, 131.8M tokens |
| **Kora v2.5** | G4 and RX arena evaluations | 103.82M stored, 56.64M active | Separate 65.83M-token runs |
| **Kora v2.7** | One-seed arena leader | Same 12-layer inference graph as v2.5 | RX validation on 65.83M targets |

Kora v2.6, a lower learning-rate floor for the last 15% of training, was the stepping stone from v2.5 to v2.7. Kora v2 through v2.7 have not been pretrained at full size yet. Their evidence comes from controlled small-scale arenas.

## Kora vs a standard Transformer

These separate G4 experiments share a tokenizer, packed example order, 131,761,154 valid targets and seed 4829. The Transformer uses GQA, RoPE, QK-Norm and SwiGLU. It and E1 each have 56,637,968 active main parameters plus a 3,672,704-parameter draft. E1 uses 119,924,866 vs 138,413,056 main matrix + CanonConv FLOPs/token (−13.36%). The count excludes routing overhead, memory traffic and training operations. Lower bits per byte (BPB) is better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_vs_transformer_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_vs_transformer_light.svg">
  <img alt="Kora vs a standard Transformer at 60.31M active parameters and 131.8M tokens: Mix BPB falls from 1.0377 to 0.9338 (-10.01%)" src="docs/diagrams/kora_vs_transformer_light.svg">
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

## Architecture: Kora v2.7 (510M-A160M)

The 510M-A160M label denotes a **proposed** G4 pretraining profile with a planning budget of 1,000 compute units. It has not been pretrained at this scale. The 510,417,178 / 160,061,722 Blackwell fixture used gated width 576, two 262,144-row tables and plain CopyDoc. The freeze specifies ReLU² width 864 and tables of 262,144 and 131,072 rows. The integrated v2.7 proposal needs a fresh census and a 32,768-row D1 check.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v27_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v27_architecture_light.svg">
  <img alt="Proposed 14-layer v2.7 sparse decoder with two streams, three memory paths and a separate drafter. The D1–D4 measurements come from a smaller 12-layer arena." src="docs/diagrams/kora_v27_architecture_light.svg">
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

See the [architecture freeze and proxy budgets](docs/kora_v2_architecture_freeze.md), [Blackwell training code](kora_v25/) and [ROCm reproduction guide](kora_v27/README.md).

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

## Repository map

- [`kora_150m/`](kora_150m/): Kora v1 model, data pipeline, pretraining and SFT trainer, evaluation suite and `libseccomp2` Python sandbox.
- [`kora_rlvr/`](kora_rlvr/): RLVR post-training (Dr. GRPO + DAPO) with verifiable Python and math rewards.
- [`kora_rs/`](kora_rs/): the Rust inference engine (CPU, Vulkan, CUDA) and its OpenAI-compatible server.
- [`kora_v2/`](kora_v2/), [`kora_v21/`](kora_v21/), [`kora_v22/`](kora_v22/), [`kora_v23/`](kora_v23/): ablation waves 1–4, the dense architecture arenas and the matched Transformer control.
- [`kora_moe/`](kora_moe/), [`kora_v2_frontier/`](kora_v2_frontier/), [`kora_v2_freeze/`](kora_v2_freeze/): waves 5–7, the sparse MoE, optimizer and FastWeight arenas and the Kora v2 freeze.
- [`kora_v25/`](kora_v25/): wave 9, the Kora v2.5 arena and the Blackwell `sm_120` Triton training kernels.
- [`kora_v27/`](kora_v27/README.md): waves 10–11, the Kora v2.6 and v2.7 training arms and runners, and [ROCm Pass 3](kora_v27/rocm_pass3/README_ROCM_PASS3.md), the RX 7900 XTX trainer with its HIP kernels.
- [`benchmarks/`](benchmarks/): raw JSON reports and paired bootstrap confidence intervals, including the [wave 10–11 tournaments and ROCm Pass 3 audit](benchmarks/kora_v27_wave10_11/).
- [`docs/`](docs/README.md): an [index](docs/README.md) of every design note, including the [research log](docs/RESEARCH_LOG.md) of all eleven waves, the [Kora v2 architecture freeze](docs/kora_v2_architecture_freeze.md), the [KoraFlash spec](docs/kora_v2_koraflash_spec.md), the Kora v2.5–v2.7 design notes and the Blackwell kernel audits.

## Acknowledgments

Huge thanks to **Google** and **Google Colab** for making high-memory cloud GPUs (A100-80GB and G4 Blackwell) available to independent builders. Without Colab, training a custom architecture from scratch and running these controlled ablation waves as an indie project would not have been possible.

## License

[MITNC-1.0](LICENSE) is a source-available license with an Anthropic / Claude exclusion. It explicitly covers Kora software, documentation and model weights. Third-party terms remain separate. Review the [model card and KodCode attribution](MODEL_CARD.md) and [binary dependency notices](kora_rs/THIRD_PARTY_NOTICES.md) before redistribution.
