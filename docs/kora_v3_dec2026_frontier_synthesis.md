# Kora v3 | December 2026 architecture decision

| Decision | Verdict | What changes the decision |
|---|---|---|
| 510M-A160M sparse vs 248M dense | **PROMOTE sparse to first pilot. Keep dense as fallback.** | M1 beats M3 by 0.01775 BPB at equal tokens. M0 wins its equal-time probe. Require production results and serving parity. |
| NorMuon + cautious weight decay (CWD) | **PROMOTE to paired tests** | Port per physical expert. Test partial RoPE separately. |
| Full GQA vs three local blocks per global block | **Keep full as control. CHEAP-TEST SWA-1024 first, then 512.** | Require retrieval parity and a measured speed or memory benefit at 4K and 8K. |
| Gated DeltaNet / latent experts / shortcut | **DEFER** | Revisit DeltaNet if SWA still exceeds memory limits. Latent experts need a capacity control. A shortcut also changes feature timing. |
| Remove joint MTP / train a separate drafter | **CHEAP-TEST removal first** | A small loss of auxiliary learning can consume the token gain. Fund a drafter only for faster verified decoding. |
| WSD + annealing / QK-Clip | **PROMOTE existing WSD. DEFER clipping.** | Log actual attention scores and learned gains. |
| CISPO / on-policy distillation | **CHEAP-TEST conditionally after SFT** | Require meaningful clipping or reliable cross-tokenizer supervision, respectively. |

**24 Dec 2026.** Offline review, 0 CU. Only the completed 256 MiB Track B run enters the MoE verdict. Budgets assume 12.35 CU/h. Thresholds are proposals.

## 1. What the Blackwell run establishes

Seed 4829, PyTorch 2.14.1+cu130, BF16 FlexAttention, ordinary Muon, full RoPE. Same 5,368 packed updates of 12 x 1,024 positions and 65,830,590 valid targets per arm. Mix weights English/Cosmo/Code 45/30/25. Wiki is separate. Lower BPB is better.

| Arm | Total / active M | Mix | Code | Wiki | Steady / elapsed k targets/s | Clock s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 dense | 60.31 / 60.31 | 1.05841 | .78669 | 1.52329 | 188.8 / 155.8 | 422.59 | 9.52 |
| M1 sparse | 107.50 / 60.31 | **1.03428** | **.76606** | **1.50070** | 130.3 / 109.4 | 601.92 | 10.50 |
| M2 sparse | 60.31 / 48.51 | 1.05260 | .77868 | 1.51615 | 159.0 / 129.7 | 507.67 | 9.49 |
| M3 dense | 107.50 / 107.50 | 1.05203 | .77890 | 1.51639 | 140.3 / 121.5 | 541.76 | 12.06 |

**Matched targets.** M1-M0 = -0.024126 [-0.025191, -0.023188]. M1-M3 = -0.017749 [-0.018823, -0.016832]. All 120 interval endpoints reproduced within 2e-15 using 5,000 paired, stratified document draws (140/143/54/62 docs). These 95% intervals cover one seed.

M2-M0 = -0.005808. M2-M3 = +0.000570 [-0.000276, +0.001471]. M1 trails M3 on repeat-rare Mix (+0.001584, interval crosses zero) and HumanEval (.88232 vs .87793), wins MBPP (1.25926 vs 1.28150). Both code benchmarks score reference BPB only.

**Matched time.** Clock includes preflight, compile, updates and probes. It excludes shared data loading, model creation and final scoring. Each probe uses eight prefixes/domain, up to 512 tokens each.

| At the control's last probe | M1 bracket (s) | M1 targets M | M1 / control probe BPB | Delta | Delta using earlier M1 probe |
|---|---:|---:|---:|---:|---:|
| M0, 422.589 s | 399.264-424.559 | 42.62 | 1.12079 / 1.07943 | **+0.04137** | +0.05624 |
| M3, 541.760 s | 525.935-551.242 | 58.13 | 1.06512 / 1.07768 | **-0.01256** | -0.00694 |

M1 was still decaying. These are interpolated probes. M1 fails the time criterion for [Track B replication](../kora_moe/README.md) against M0. The 512 MiB pair cannot resolve M3's longer-run performance.

**Why M1 won at fixed targets, ranked by evidence**

1. **Specialization has evidence.** Across the same four domain probes, mean layerwise Jensen-Shannon divergence of normalized expert loads (equal domain weights) rose from .0073 to .1951 bits. Code/Wiki total variation rose from .0825 to .3772. Test balanced random routing to separate learned specialization from token composition.
2. **Muon geometry changed.** M3 widens FFNs to 6,144/6,096. M1 uses eight shared widths of 1,056-1,152 plus two of twelve 576-wide experts. Both 6,144 x 512 and 576 x 512 have maximum rank 512. Separate polar updates, initialization and peak up-projection LR differ (.06928 vs .02121 from `0.02 sqrt(max(1,rows/cols))`). No singular spectra were logged. Test tiled Muon on an identical dense function with matched update RMS.
3. **Either could be undertrained.** Each saw .612 targets/stored parameter, each M1 expert ~10.97M assignments. Extend M1/M3 with matched decay and retuned M3 LR. M3 tests FFN width. The 248M design also buys depth.

[Results](../benchmarks/kora_moe/summary.json) | [Bootstrap](../benchmarks/kora_moe/bootstrap.json) | [Costs](../benchmarks/kora_moe/costs.csv) | [Shape contract](../kora_moe/v10_contract.py) | [Initialization](../kora_moe/v10_frontier.py)

## 2. Where the time went

[CUDA events](../kora_moe/pilot_v10_kora_moe.py) bracket the complete Muon + AdamW step. These means pool updates 21-320. Steady rates above cover all post-warmup updates. Main forward including Canon is 119.925/119.925/96.332/214.297 MFLOPs for M0/M1/M2/M3. Training matrix counts include backward and tied-head CE replay, excluding Canon and optimizer.

| Arm | Train M FLOP/position | Polar G/update | Polar M/position | Total ms | Optimizer ms | Rest ms |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 471.677 | 465.064 | 37.847 | 65.446 | 6.506 | 58.940 |
| M1 | 471.677 | 1,205.443 | 98.099 | 95.272 | 22.929 | 72.343 |
| M2 | 400.898 | 365.321 | 29.730 | 78.278 | 9.008 | 69.270 |
| M3 | 754.793 | 948.248 | 77.169 | 87.417 | 14.074 | 73.343 |

**M1-M0 = +29.826 ms.** The optimizer accounts for +16.424 ms (55.1%). The remaining +13.402 ms combines routing, sort/pack, grouped forward/backward, scatter, shared GEMMs, sync and telemetry. Isolating polar5 or dispatch needs a trace. M2 spends longer optimizing than M0 with less polar work. M1-M3 splits into +8.855 ms optimizer and -1.001 ms elsewhere. M1/M0 first updates cost 91.70/69.18 s. Steady M1 loses 31.0% throughput (+44.9% time/target).

[F.grouped_mm](../kora_moe/v10_dispatch.py) passed. M1 relative L2 errors were 0% forward, up to .0564% dX and .0438% dW_up. Zero drops, retries or dead experts (0/96). Padding .3661% adds ~.044% training matrix work. Effective experts and max/mean averaged 11.999997 and 1.00145 cumulatively, 11.787 and 1.312 per step. Peak load reached 3.727x mean.

**At 131,072 positions/update**, fixing non-optimizer cost/position and optimizer cost/update gives M0/M1/M3 206.3/165.0/164.6k positions/s. Accumulation amortizes optimizer time only. At 32,768 positions/microbatch, top-2 of 24 averages 2,731 rows/expert vs 2,048 here. Commit aggregate valid load counts once per successful update. Recheck controller response per token.

### Production comparison

[V3 assumptions](./kora_v23_and_v3_blueprint.md) use d=768, 12/4 GQA, head 64, two streams, tied 32,768 vocabulary, ReLU2 trunk and a SwiGLU draft. Dense has 22 x 4,224 FFNs. Sparse has two at 3,168 then twelve shared 1,440 + top-2 of 24 x 864. Joint P/A = 248.132/248.132M vs 509.650/159.295M, Q8 ~242 vs 493 MiB. Without MTP, P/A = 238.887/238.887M vs 502.028/151.672M. Removing lookup tables gives greedy working sets of ~205.33M vs 118.12M.

| Shape | Polar T/update | Polar M/position | Train G/position at 4K / 8K, joint | Without MTP | Modeled k/s joint | Modeled k/s without |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 3.108 | 23.711 | 2.410 / 3.282 | 2.116 / 2.950 | 64.9 / 48.0 | 73.8 / 53.3 |
| Sparse | 9.620 | 73.391 | 1.575 / 2.145 | 1.291 / 1.822 | 74.2 / 56.0 | 88.5 / 65.0 |

**Scenario.** For F training and O amortized polar GFLOPs/position, `us = 1000*(F/R + O/U)` using the CSV's square-attention convention. Assume dense R=160 nominal TF/s between arena and prior 198 TF/s anchor. Set sparse R=160 x .81474 from the non-optimizer M0/M1 ratio. Measured optimizer times imply U=71.49/52.57 polar-equivalent TF/s including AdamW. Sparse breaks even at R ratios .703/.689 for 4K/8K joint, .663/.656 without MTP. Reprofile with NorMuon+CWD.

At 92% duty with 80% of positions at 4K and 20% at 8K, use harmonic rates. Joint for 827.45 CU yields **13.46B dense / 15.46B sparse**. Without MTP for 797.45 CU, **14.65B / 17.66B**. With no MTP, sparse falls to 13.41B at .60 relative efficiency or reaches 20.20B at .95. The 20B target requires 93.52k steady or 86.04k all-in positions/s on 797.45 CU. Track valid targets separately.

## 3. Latent MoE economics

Keep the shared FFN and FP32 router full-width. Down-project once per token per routed layer, mix experts, up-project once. Counts include expert pairs and both projections. J=sites, E=experts, k=2, r=expert width, l=latent width. Direct uses l=d and drops projection terms dl, N(d,l) and d+l.

- Stored P = `2J(dl + Elr)`. Active A = `2J(dl + klr)`. Forward = 2A and training = 6A FLOPs/position. Moving the router into latent space saves another `JE(d-l)` weights and MACs per position.
- [Polar5](../kora_moe/v10_optim.py) costs `N(a,b)=5(4u^2 v + 2u^3)` for u=min(a,b), v=max(a,b). Work/update = `2J[N(d,l)+E N(l,r)]` if both new projections join Muon explicitly. Routers stay on AdamW.
- Cold batch-one weight reads = 2A bytes BF16 or `A + 4J[(d+l)+k(l+r)]` bytes [row Q8](../kora_rs/export_kora_bin.py). Q4_0 with FP16 scales uses `18 rows ceil(cols/32)` bytes/matrix, including M2 tails. No activation traffic or cache reuse assumed.

| d / r / E / J | l | Stored P | Active A | Train MFLOP | Polar G/update | Q8 bytes/token |
|---|---:|---:|---:|---:|---:|---:|
| M1 512/576/12/8 | direct | 56,623,104 | 9,437,184 | 56.623 | 837.519 | 9,506,816 |
| | 256 | 30,408,704 | 6,815,744 | 40.894 | 190.589 | 6,893,568 |
| | 320 | 38,010,880 | 8,519,680 | 51.118 | 311.427 | 8,603,648 |
| M2 512/144/12/8 | direct | 14,155,776 | 2,359,296 | 14.156 | 46.502 | 2,401,280 |
| | 256 | 9,175,040 | 3,276,800 | 19.661 | 39.539 | 3,326,976 |
| | 320 | 11,468,800 | 4,096,000 | 24.576 | 53.234 | 4,152,320 |
| v3 768/864/24/12 | direct | 382,205,952 | 31,850,496 | 191.103 | 8,479.876 | 32,007,168 |
| | 384 | 198,180,864 | 23,003,136 | 138.019 | 1,861.768 | 23,178,240 |
| | 480 | 247,726,080 | 28,753,920 | 172.524 | 3,041.722 | 28,942,848 |
| Sensitivity 1024/1152/24/12 | direct | 679,477,248 | 56,623,104 | 339.739 | 20,100.447 | 56,832,000 |
| | 512 | 352,321,536 | 40,894,464 | 245.367 | 4,413.079 | 41,127,936 |
| | 640 | 440,401,920 | 51,118,080 | 306.708 | 7,210.009 | 51,369,984 |

With fixed expert counts and widths, active work falls only for `l/d < kr/(d+kr)`, .692 for M1/v3 but .360 for M2. At 384/480, v3 becomes **325.63/375.17M total, 150.45/156.20M active**, saving 3.37%/1.18% of joint 4K matrix work. Total polar falls to 3.001/4.181 T. Q8 traffic falls by 8.829/3.064 MB, equivalent to 177/61 us at an assumed 50 GB/s. Two serial projections and weaker small GEMMs can consume that benefit.

**Capacity control.** At l=384, top-3 of 47 restores 508.98M/158.62M including router. Polar drops to 4.721 T. Q8 branch plus FP32 router reads **41,472 more bytes/token** with 50% more assignments. All routed outputs share at most 384 dimensions. One GPU saves no inter-device traffic. Quality at 768 is unknown.

[NVIDIA](https://arxiv.org/html/2601.18089v1#S4) starts at d=2,048 and expands expert count. [K3](https://arxiv.org/html/2607.24653v2#S2.SS3) adds aggregate RMSNorm, a new GLU and quantile balancing. [Mistral's shortcut](https://sebastianraschka.com/blog/2026/mistral-5-architecture-notes.html) feeds pre-attention inputs to routed experts, enabling overlap. Defer both. Revisit the capacity control if optimization still takes >15% after accumulation.

## 4. Attention at 4K-16K

[Ergo](https://huggingface.co/docs/transformers/main/en/model_doc/ergo) uses squared ReLU, local RoPE over 512 tokens and global NoPE every fourth layer. Hold Kora's chosen positions fixed in the window test. [K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) uses 69 KDA + 24 gated DSA, replacing [K3's gated MLA](https://huggingface.co/moonshotai/Kimi-K3). The DeltaNet design below is a Kora proposal.

**MiB/sequence at 4K / 8K / 16K.** Every fourth and final layer is global (G=ceil(L/4), R=L-G). BF16 KV = `1024[GT + R min(T,W)] + 256T` bytes including global CopyDoc. SharedSemBank adds no per-token KV. Excludes IDs, Witness, Canon and speculative scratch. Add 4/8/16 MiB per full-context draft.

| Layers (G/R) | Full GQA | SWA-1024 | SWA-512 | Global KV + FP32 Delta state |
|---|---:|---:|---:|---:|
| 14 (4/10) | 57 / 114 / 228 | 27 / 44 / 78 | 22 / 39 / 73 | 18.875 / 35.875 / 69.875 |
| 22 (6/16) | 89 / 178 / 356 | 41 / 66 / 116 | 33 / 58 / 108 | 28 / 53 / 103 |

**Attention products.** Causal pairs per document `C(T,W)=Tw-w(w-1)/2`, w=min(T,W). QK+AV forward = `4d[G C(T,T)+R C(T,W)]` FLOPs, training ~3x before recomputation, decode `4d(GT+Rw)` per token. At 14 layers and 8K, SWA-512 retains 37.22% of pairs and cuts decode from 352.32M to 116.39M FLOPs. Projections remain. Packed documents and tile rounding change realized savings.

**SWA.** Add `0 <= q-k < W` to the [causal document mask](../kora_moe/v10_core.py). Share two [FlexAttention BlockMasks](https://docs.pytorch.org/docs/2.14/nn.attention.flex_attention.html) per pack. Check skipped tiles and gradients. Use layer-specific rings, absolute indices, document-relative RoPE and staged draft overwrites.

Keep CopyDoc global. It retrieves observed tokens. The bank provides learned patterns. Neither replaces global reasoning. One FP32 CopyDoc score plane costs 64/256/1,024 MiB per sequence. Tile queries with the prior raw Witness row and backward recomputation.

**[Gated DeltaNet](https://arxiv.org/html/2412.06464v1).** Assume 12 x 64 x 64 FP32 states (192 KiB/local layer, 96 KiB BF16). Prediction, rank-one correction and readout cost ~294,912 matrix FLOPs/token/layer plus decay and gates. Full-width Q/K/V/O and two scalar gates/head add 804,864 weights over 12/4 GQA with output gate unchanged. Incremental projections plus recurrence cost 1.905M FLOPs vs SWA-512's 1.573M local QK+AV.

Chunk size C needs WY/triangular solves, state scans and backward, roughly O(T H (h^2 + Ch + C^2)) for head width h. Rust/CUDA needs new prefill, recurrent decode, BOS resets, value routing and rollback. Savings over SWA-512 at 8K are only 3.125/5 MiB before convolution buffers.

**Engine limit.** The inspected [CPU cache](../kora_rs/src/cache.rs) and [CUDA path](../kora_rs/cuda/kora_cuda.cu) use FP32, doubling the BF16 KV portion. [CUDA](../kora_rs/cuda/kora_kernels.cuh) has MAX_T=4096 and fixed score scratch. KORA2 needs tiled softmax, BF16 storage and longer-context validation before promising 8K.

## 5. Joint MTP or a later drafter

**CHEAP-TEST no MTP against joint MTP.** M0/M1 draft training is exactly `3 x 26,214,400 + 16,777,216 = 95,420,416` of 471,677,318 matrix FLOPs (20.230%). This includes its CE replay. Joint shares fall to 18.08%/15.04% sparse and 12.22%/10.12% dense at 4K/8K. Wall savings are unmeasured. Bypass the [draft forward and CE](../kora_moe/v10_models.py) because zero loss weight still runs them.

For a 20B joint baseline, wall fraction f and drafter cost C, extra billions = `20[(1-C/827.45)/(1-f)-1]`. With f=16-18%, gross **+3.81 to +4.39B**, net **+2.95 to +3.51B** after 30 CU. In the production scenario above the net gain is **+2.20B sparse / +1.19B dense**, because joint training starts below 20B and costs differ.

**BPB value.** Deduplicating run 01 (`../kora_150m/run_kora10b_01/events.jsonl`) and 02r (`../kora_150m/run_kora10b_02r/events.jsonl`) by validation position on a 92,888-byte probe gives median pairwise BPB slopes per ln(position) of -0.01739 over 2-8.5B (27 points) and -0.01428 over 6-8.5B (11), before annealing. Transferred to 20B, **+20% implies -0.0026 to -0.0032 BPB**, or -0.0020 to -0.0028 net. Probe noise and a .002-.003 [auxiliary benefit](https://arxiv.org/abs/2404.19737) could erase this. Compare main BPB at equal tokens and CU with matched terminal schedules. Try late MTP if removal hurts.

[DeepSeek V4.1, pp. 8, 13-14](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) omits joint MTP, trains [DSpark](https://arxiv.org/abs/2607.05147) separately (three W=128 blocks, five positions, Markov head, confidence scheduling) and refreshes it during post-training with stopped backbone gradients. [DFlash](https://arxiv.org/abs/2602.06036) predicts masked blocks from target features. [Glimmer](https://arxiv.org/html/2610.24628v1) trains it on target rollouts.

**Proposed pilot.** After policy selection, freeze the target. Try one local block, tied head and 2-4 proposals. Cost a second block separately. Assume 20M generated tokens at 10k/s, 200M training positions at 35k/s including frozen forward and 900 s overhead. Total **2.39 h, 29.55 CU**. At 5k/25k it costs 44.25 CU. Reuse training rollouts or reduce volume to fit 30 CU (2.43 h).

For m proposals, expected committed tokens = `1 + sum_i Pr(first i accepted)`. Divide by measured cycle time relative to greedy. M1's 238/371 first accepts imply 1.642 tokens/verification on fixed prefixes. Require >=10% end-to-end gain at the target batch, identical greedy IDs and exact rejection sampling against the full CopyDoc mixture. Measure B1 and B32/64 separately. Rewind KV, draft, Witness, Canon, BOS and guard state on rejection.

## 6. Training and post-training

**1,000 CU envelope.** Pilot/resume 18.55, backbone 797.45, conditional drafter 30, SFT 24.70, RLVR including any teacher pilot 49.40, evaluation/export 49.40, reserve 30.50. Decide the drafter allocation before decay. If unnecessary, restore 827.45 CU to the backbone.

**[WSD](https://arxiv.org/abs/2404.06395) is [already implemented](../kora_150m/kora_train.py).** Warm up over min(105M, 3% of target), hold through 85%, then cosine to 5% of peak. At 20B this gives 105M / 16.895B / 3B. Pilot AdamW 5.6e-4, Muon .02 before shape correction. If validated, switch 4K to 8K at 80%. Freeze semantic bias updates in the last .75% of positions. Taper joint MTP .30 to .10 during decay.

**[Data quotas](../kora_150m/kora_data.py)** by token, subject to unique supply and contamination checks

- Base en/dclm/cosmo/Wiki/pes/code/opc/fm3 = 40/15/10/3/2/13/5/12%.
- Anneal en/dclm/cosmo/Wiki/code/algorithm/snippet/fm4/stack/talk = 25/10/10/5/15/5/5/15/5/5%.

Save periodic plateau and exact pre-decay checkpoints with optimizer, row EMA, controllers, RNG, tokenizer, cursor, spill, dedup ledger and loss counts. Verify replay after interruption. Extend the plateau across CU resets or fork at the exact decay boundary. Preserve any decay already started.

**QK-Clip.** [Production](../kora_150m/kora_model.py) and [v2.3](../kora_v23/v9_core.py) apply learned Q/K RMSNorm before RoPE. Orthogonality gives `abs(q.k/8) <= 8 maxabs(gamma_q) maxabs(gamma_k)`. Unit gains bound scores by 8. Two gains of 3 permit 72. [K2 weight rescaling](https://arxiv.org/html/2507.20534v1) largely cancels under RMSNorm. Log head maxima, entropy and gains. Test post-norm control only for persistent spikes. Gains are shared across heads. Monitor CopyDoc separately. Defer head-wise Muon and Sinkhorn. [Lookup values already get 5x LR](../kora_moe/v10_optim.py).

**CISPO vs Dr. GRPO/DAPO.** [Current loss](../kora_rlvr/rlvr_train.py) uses centered rewards, [fixed normalization](https://arxiv.org/abs/2503.20783), [asymmetric clipping](https://arxiv.org/abs/2503.14476) and reference KL. In `policy_terms`, test [MiniMax's upper-only form](https://arxiv.org/html/2506.13585v1) with Kora's cap. Replace the minimum with `gain = r.clamp_max(1.28).detach() * A[:,None] * live`, r=exp(live-old). Keep masks, denominator and KL. Add one flag plus gradient, mask and resume tests.

Clipped tokens retain gradients, increasing signal and drift risk. Epoch one has r=1. Only epoch two differs under [defaults](../kora_rlvr/rlvr_config.py). First measure suppressed advantage mass (A>0 and r>1.28, or A<0 and r<.80). Use temperature/top-p 1/1 for diagnosis. Raw scores differ from the [.8/.95 sampler](../kora_rlvr/rlvr_rollout.py). Compare pass@1, KL, entropy and length.

**Single-G4 OPD.** [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json) has 32.762B parameters. BF16 embeddings, output head and norms plus [FP8](https://huggingface.co/Qwen/Qwen3-32B-FP8) or 4-bit linears (FP16 scale per 32 for Q4) cost 31.96/19.25 GiB before overhead. Allow 34/21 GiB. BF16 KV = `4 x 64 x 8 x 128` bytes/token = 2 GiB/8K sequence. Score four at a time, preferably without cache. B64 x 8K KV alone costs 128 GiB.

Add 7.49 GiB for 502M FP32 student weights, gradients and Adam, 1.87 each for FP32 reference and rollout weights, 1 student KV, 8 teacher KV, .58 for 1,024 FP32 logit rows and 18 for activations/workspaces. Total **72.81/59.81 GiB** vs 88.48 GiB at 95 decimal GB. Serialize generation, no-grad scoring and updates. Profile reserved memory, cap at 90% and avoid BF16 teacher expansion. Scoring 1M positions costs ~64 PFLOPs before attention, 640 s at an assumed 100 TF/s.

**Tokenizer mismatch blocks direct KL.** Kora has 32,768 IDs, Qwen 151,936. First rank student rollouts by teacher log likelihood per response byte with aligned prompts plus verifiers. For [cross-tokenizer OPD](https://arxiv.org/abs/2610.08448), test exact shared byte spans with renormalized common support. Report coverage and lost mass. Compare with verifier-only RLVR at equal CU.

## 7. Ranked plan before the 1,000 CU run

Cap new spend at **110 CU** after any commitments already billed. At most another 20 CU goes to the closest unresolved decision. All work below is proposed.

| Order | CU cap | Experiment and stop rule |
|---|---:|---|
| 1 | 14 | Finish Step 15 D0-D4. Rank optimizer, position and fast-weight options by full Mix, Wiki, Code and elapsed time. Isolate fast weights from sparse changes. |
| 2 | 8 | Score the 512 MiB M0/M1 archive when available. Repeat in reverse order at seed 9059. Require negative full Mix deltas on both seeds and healthy routes. Report time deltas independently. |
| 3 | 17 | Step 16, 256 MiB, seed 4829. Replay M1, add NorMuon+CWD, then partial RoPE, then remove MTP from the chosen sparse arm. Pair with dense controls with/without MTP. Match order and decay endpoints. |
| 4 | 8 | Preflight both shapes at batch x length x accumulation 8 x 4096 x 4 and 4 x 8192 x 4. Halve batch and double accumulation if needed. Time 180 s per cell after warmup (2.47 CU timed). Log valid/packed rates, p50/p95 step, allocated/reserved peaks, graph breaks, load, padding and separate routing, GEMM and optimizer events. |
| 5 | 12 | On long documents compare full vs SWA-1024, then 512 if viable. Test retrieval beyond W, 2K and 4K, cross-BOS isolation, rare copies and identifiers. Require >=5% speedup or a binding memory constraint relieved, <=.001 Mix penalty and <=1 point retrieval loss. |
| 6 | 36 | Two production seeds, 9 CU per arm each (~44 min including startup, validation and resume). Match data streams, context schedule and terminal LR fraction. Score full held-out documents at equal spend. Save common-token checkpoints. |
| 7 | 10 | Start KORA2 CPU work early, reserve CU for GPU parity. Version feature flags and expert packs. Preserve FP32 router, lowest-ID ties, selection-only bias and twice the softmax-weighted expert sum in fused ReLU2 dispatch. Check BF16/Q8/Q4 against dequantized references on both engines. Test empty/hot experts, BOS, ring wrap, rejected drafts and B1/B32/64 p95. |
| 8 | 5 | Reserve for failed compiles or checkpoint replay. If 130 CU is available, extend the production pair by 10 CU per arm or repeat the decisive MTP comparison. |

Prior dense evidence (`../kora_v23/run_arena_v9_512_top4/extracted/results.json`) gives C5-C0 = -0.018854 Mix at 512 MiB. Partial RoPE (`../kora_v23/run_arena_v9_256_s4829/extracted/results.json`) gave C2-C0 = -0.001009 at 256 MiB. Do not add these deltas to M1. Use [FP32 NorMuon row state](../kora_v23/v9_optim.py) shaped `[E,rows,1]`, normalize each physical matrix independently and apply CWD once to the final direction. The expert row states alone cost 1,880,064 bytes at v3.

**Release gate.** Pick sparse only if both production seeds favor it at equal CU, mean Mix delta <= -0.003 with a negative upper paired-document bound per seed, Code/Wiki regress by at most .001, routes stay healthy, and native greedy IDs match the reference and native decode meets the predeclared serving target. Otherwise train dense. Recheck held-out curves on the plateau before decay.
