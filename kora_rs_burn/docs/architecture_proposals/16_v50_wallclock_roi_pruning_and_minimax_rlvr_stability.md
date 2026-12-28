# Paper 16 | Kora v5.0 Lean under a fixed GPU budget

## Wall-clock pruning and reliable Dr.GRPO for Hybrid-Loop

**Decision.** Test removal of the semantic readers, their bank and E2 first. Keep an unmodified single-pass Hybrid in every timing comparison. The largest observed incremental cost is the second core pass. On Arena it bought **0.00355 Mix BPB** over Hybrid at approximately **223 ms more per update**. A cheaper second pass may be worth more than deleting every small residual feature. For Stage 4, qualify full GQA and Hybrid with the same pass count before comparing the two endpoints. The current online scorer can silently omit the loop.

This is a design and source audit. **Measured** denotes an archived observation. **Counted** denotes arithmetic on the current shapes or explicit CubeCL calls under the stated branches. **Modeled** denotes a reproducible allocation of aggregate time. **Proposed** denotes an experiment, parameterization or gate. No device run is reported here. All local paths below start at the Burn package unless a link explicitly goes to a sibling.

## Part I | What the next token costs

### 1. Three different clocks on the RX 7900 XTX

The [Vulkan qualification tables](../../README.md) and [benchmark protocol](../../BENCHMARK_PROTOCOL.md) separate short engineering measurements, training averages and synchronized phase profiles. At fixed batch, the rate-equivalent cost is `1000 * batch * accum * T / effective_tok_s` in ms. A partial batch or an average of rates need not reproduce the mean of the recorded step times.

| Measured engineering arm | Reported tokens/s | Equivalent ms for 32,768 positions |
|---|---:|---:|
| Dense, real long documents, average (peak 160,102) | 154,208 | 212.49 |
| Dense, synthetic average | 195,621 | 167.51 |
| Trunk, synthetic average (peak 132,849) | 131,476 | 249.23 |
| Opt 12 Full, real, peak / E2 active | 83,604 / 76,469 | 391.94 / 428.51 |
| Opt 12 V_Stack, real, peak / E2 active | 76,712 / 73,307 | 427.16 / 447.00 |
| Opt 13 V_Stack, real, peak / average | 72,410 / 71,421 | 452.53 / 458.80 |

Opt 12 synthetic Full reached 97,613 before E2 and 89,099 with E2. Opt 13 reports 92,776 peak and 86,124 average with E2. The synthetic Dense-to-Trunk difference is 81.72 ms for the whole trunk change. Subtracting the real Dense time from synthetic Trunk would confound document length with architecture. Likewise the 19.84 ms V_Stack peak-to-E2 gap and 36.57 ms Full gap include phase and sampling effects. Neither isolates E2.

| Measured Flagship, T=4,096, batch=1, no rematerialization | accum=4, 16,384 positions | accum=8, 32,768 positions |
|---|---:|---:|
| Opt 12 Full | 17,497 tok/s profiled label | 20,494 peak, 19,785 E2 |
| Opt 13 Full | 16,447 tok/s | 19,150 tok/s |
| v4.0 Hybrid | 14,202 tok/s, 14.19 GiB in use | unavailable |

The Opt 12 synchronized breakdown is **2.99 ms data/layout (0.3%), 253.58 forward plus Copy-CE (26.4%), 466.06 backward plus accumulation (48.6%), 236.88 optimizer plus commit (24.7%)**. These sum to 959.51 ms against the reported 960.05 ms, leaving 0.54 ms. The latter implies about 17,066 tok/s at this batch, while 17,497 would imply 936.39 ms. Keep both records verbatim. Use the synchronized times for phase weights. The 20,494 peak uses twice as many positions per update. It cannot price a change of attention at fixed accumulation.

The real architecture comparison used the 1 GiB unique corpus, only **600 updates**, 8 x 4 x 1,024 positions per update, 19,660,800 positions, F16 and a 64-window four-domain probe. See the [grand report](../../../benchmarks/kora_rs_burn_v40_report/comparison.md), `Hybrid seed 9059 summary` and `Loop2 configuration`. The grand report omits the second single-pass Hybrid row. The README supplies it. The following calculations use its rounded scores and rates.

| Model | tok/s for 4829 / 9059 | Mix BPB for 4829 / 9059 | Mean Mix | Wiki mean from rows | ms at mean rate |
|---|---:|---:|---:|---:|---:|
| Dense | 150,956 / unavailable | 1.5195 / unavailable | 1.5195 | 2.0866 | 217.07 |
| v3.0 Full V_Stack, all GQA | 58,715 / 68,092 | 1.2639 / 1.2635 | 1.26370 | 1.64555 | 516.82 |
| v4.0 Hybrid | 65,204 / 65,321 | 1.2619 / 1.2643 | 1.26310 | 1.64795 | 502.10 |
| v4.0 Hybrid-Loop2-V4A | 45,513 / 44,824 | 1.2597 / 1.2594 | 1.25955 | 1.63505 | 725.45 |
| v4.0 Hybrid-Loop3-V4A | 34,292 / 34,372 | 1.2589 / 1.2609 | 1.25990 | 1.63965 | 954.44 |

Use the published rounded 63,403 and 45,169 means for the control and Loop2. The README's **0.00415 Mix and 0.01050 Wiki improvement** is against v3.0. Against single-pass Hybrid the improvements are **0.00355 and 0.01290**. Historical selection includes raw and averaged weights, and the `first control` used a different warmup and averaging setup. Hybrid loses 0.0008 Mix to the second control on seed 9059. Treat the two-seed speed ordering as descriptive. The 4K trunk cache goes from 48.00 MiB to 12.28 for Hybrid, 20.41 for Loop2 and 28.53 for Loop3. Flagship goes from 112.00 to 32.63 MiB for one pass. Copy history is separate.

### 2. Count the architecture before costing it

The common **proposed comparison baseline** is Full, V_Stack, hybrid enabled, two passes, top-2, ordinary packed mHC2. A denotes Arena, F denotes Flagship. The counts come from [KoraConfig::expected_full_counts](../../src/config.rs), [KoraModel::new and forward_inner](../../src/model.rs) and the component constructors. A single number means stored equals active under the repository convention. Only unselected routed expert matrices are subtracted. This convention counts entire lookup tables and counts a reused tensor once.

| Component | A stored / active | F stored / active | Allocation rule |
|---|---:|---:|---|
| Tied input and LM head | 4,194,560 | 25,165,824 | Input rows times d, Arena BOS excluded from output |
| Block pre/post and final RMS gains | 5,968 | 22,272 | (2L+1)d minus 432 folded gains on A |
| mHC2 | 49,152 | 172,032 | 16Ld |
| Canon4 | 24,576 | 86,016 | 8Ld |
| SkipHashEngram with V3DualBandStatic | 1,344,648 | 33,754,376 | Two tables and two injection sites |
| SharedSemBank | 544,768 | 8,429,568 | Four heads, two key axes, XOR code and values |
| Three V2Semantic readers | 299,562 | 1,784,106 | Query, output, pre-norm, temperature, gates and stream scales |
| E2_AdaSemReg | 0 | 0 | Training-only, uses the readers' query weights |
| DepthRoute including V4 | 2,891 | 10,157 | Includes 42 / 108 multi-anchor logits |
| DepthBackout | 4 | 4 | Three subtraction weights and one stream mix |
| Dense-site FFNs | 1,144,320 | 9,732,096 | A layers 0,1,10,11 and F layers 0,1 |
| Shared FFNs at routed sites | 1,212,416 | 26,542,080 | Twice d times sum of shared widths |
| Expert routers | 24,576 | 221,184 | J d E |
| Routed expert matrices | 14,155,776 / 2,359,296 | 382,205,952 / 31,850,496 | J E 2dw stored, J 2 2dw active |
| Remaining GQA layers | 593,280 | 6,328,832 | 3 / 4 times P |
| Grouped Gated DeltaNet layers | 1,789,074 | 15,883,560 | 9 / 10 times (P + 2dG + G) |
| DualCopyDoc, Witness, ConfidenceGuard, V5 | 50,748 | 151,612 | Includes 101 V5 parameters |
| Loop2 cue | 256 | 768 | One shared vector |
| **Total** | **25,436,575 / 13,640,095** | **510,490,439 / 160,134,983** | Inactive 11,796,480 / 350,355,456 |

Here `(L,d,H,G,J,E,w)` is `(12,256,4,2,8,12,288)` or `(14,768,12,4,12,24,864)`. P is `2d^2 + 2d(64G) + 128 + dH` for Q, fused KV, output, two QK gains and output gate. Both mixers use P. Moving to Hybrid adds 9,234 / 61,480 gate parameters. With GQA throughout, the attention row would total 2,373,120 / 22,150,912. All layer indices are zero-based. A has global layers 3,7,11 and F also forces layer 13 global. The nominal 3:1 design gives 10 recurrent and 4 global blocks on F.

**Reconciliation.** A V_Stack starts at 25,427,085 / 13,630,605. Add 9,234 and 256. The README's F baseline of 510,419,501 / 160,064,045 becomes **510,480,981 / 160,125,525** for Hybrid without V_Stack or the loop. Enabling V_Stack on F adds 1,542 to Engram, 6,939 to readers, 108 to depth and 101 to the pointer. The cue adds 768. No Arena folding applies on F. Thus the F total above is a counted configuration, with no measured F Loop2 record.

In [memory.rs](../../src/memory.rs), let m be 32 / 64, n be 64 / 128, and v be 32 / 128. Engram stores `(bi+tri)m + 2(2md + 2d + 2m + 4)`, with bi and tri each 20,480 / 262,144. A V3 read splits eight hash slices into five and three and writes both streams at layers 1 and 10. The bank costs `4(n^2 v + 2n*32 + 16n)`. Each reader costs `d + 256d + 4 + 4vd + 8v + 4d + 10`. LatinXOR ranks detached candidates, gathers four live scores and reads their weighted values. A reads at 3,6,9 and F at 3,7,10. V4 routes hidden states from stride-three anchors before adding the current anchor. Value mixing uses up to layers 0,3,6. Backout uses hidden anchors 3,6,9.

The A FFN widths in layer order are `[576,443,224,224,224,224,256,384,416,416,608,608]`. F uses 3,168 dense and 1,440 shared. Routed sites are 2 through 9 / 2 through 13. [DualCopyDoc](../../src/copy.rs) has two 32-channel heads, shifted keys, Witness credit and trust, a detached peak guard and the V5 query-context and agreement terms. Its base count is `197d + 215` before V5. The physical V5 tensors have sizes 64, 32, 2, 2 and 1. Historical iso-budget descriptions of V5 refer to the overall budget.

### 3. Counted CubeCL launches per successful pretraining step

Count one explicit kernel launch per selected call in the current source, with F16 operands, supported CMMA, full gradients, four microbatches, no retry, no rematerialization, no MTP, no 2D semantic balance and CE chunk 1,024. The first-pass rows cover each stored layer once. **All** repeated block work goes in the last row. Fwd includes the analytical CE gradient kernel. Opt includes AMP unscale and norm collection once per updated tensor. Assume every registered trainable tensor receives a gradient. E2 is active.

These are **conditional counts of explicit Kora kernels**. Actual Vulkan dispatch totals also include Burn GEMMs, reductions, indexing, gradient accumulation, generated fusions, copies and initialization. No per-module device trace is archived here. A zero in this table can still mean substantial device work. The table does not count shader workgroups as launches.

| Owner | A fwd / bwd / opt | F fwd / bwd / opt | What was counted |
|---|---:|---:|---|
| Tied head and Copy-CE | 32 / 0 / 23 | 16 / 0 / 23 | One fused CE call per row chunk, D1 update |
| Block and final RMS | 80 / 240 / 50 | 116 / 348 / 58 | Full-width norms only on the custom path |
| mHC2 | 192 / 672 / 48 | 224 / 784 / 84 | Two read/write pairs per block |
| Canon4 | 96 / 288 / 48 | 112 / 336 / 84 | Two convolutions per block |
| Engram + V3 | 12 / 8 / 66 | 12 / 8 / 66 | Hash and two stream blends |
| SemBank + V2 | 60 / 72 / 84 | 60 / 72 / 87 | Three reads, bank optimized once |
| E2 | 8 / 4 / 0 | 8 / 4 / 0 | Zero when collection is off |
| DepthRoute + V4 | 60 / 192 / 82 | 72 / 228 / 98 | Packed routes plus anchor blends |
| DepthBackout | 0 / 0 / 4 | 0 / 0 / 4 | Generic arithmetic and two small tensors |
| Dense FFNs | 16 / 16 / 32 | 8 / 8 / 16 | One ReLU-squared pair per site |
| Sparse MoE plus shared FFNs | 320 / 224 / 152 | 480 / 336 / 228 | One packed tile batch per routed site |
| CopyDoc + Witness + V5 | 12 / 32 / 56 | 12 / 32 / 57 | Tiled core, scalar reductions, pointer optimizer |
| Global GQA | 60 / 144 / 54 | 80 / 192 / 76 | Includes QK norms and rotary |
| DeltaNet | 180 / 540 / 216 | 200 / 600 / 270 | Includes QK norms and gates |
| **First pass** | **1,128 / 2,432 / 915** | **1,400 / 2,948 / 1,151** | Hybrid without cue |
| Increment for Loop2 | 540 / 1,084 / 2 | 740 / 1,516 / 2 | Cue and six / eight additional blocks |
| **Hybrid-Loop2** | **1,668 / 3,516 / 917** | **2,140 / 4,464 / 1,153** | **6,101 / 7,757 explicit launches** |

#### 3.1 How to reproduce the count

- In [kernels.rs](../../src/kernels.rs), a packed mHC2 read launches once. Its hidden and control outputs each have a three-launch backward. The write contributes one each way. That gives 4 forward and 14 backward per block. Canon4 and learned RMS each use one forward plus input, weight-partial and reduction kernels. [KoraBlock::post_norm](../../src/model.rs) uses ordinary tensor arithmetic for A layers 3,4,5,6,11. There are 20 / 29 custom block-plus-final norms. Each packed depth call uses 1+4 and each anchor blend 1+1. Value mixing and final subtraction use generic tensor operations.
- [kernels_sem.rs](../../src/kernels_sem.rs) dispatches one hash for both tables given a reset-aligned full layout. V3 uses two additional blends. Per V2 site count blend, pre-RMS, LatinXOR select, histogram, weighted gather, then 1+3+2 backward. The generic scatter into bank values is outside the explicit count. [dynamics.rs](../../src/dynamics.rs) and [kernels_e2.rs](../../src/kernels_e2.rs) combine all queries into one Epps-Pulley reduction, finalize and backward. The auxiliary branch reruns the query projection on detached inputs. It uses 16 random directions, nine knots including zero, a 5% delay, rise to 0.006 at 15%, and cosine tail from 85%. Arena takes every sixth row once there are at least 384 rows. F masks invalid targets and BOS without striding. A zero coefficient skips the branch.
- In [moe.rs](../../src/moe.rs), [kernels_moe.rs](../../src/kernels_moe.rs) and [kernels_moe_dispatch.rs](../../src/kernels_moe_dispatch.rs), let M be 8,192 / 4,096 rows per microbatch. Round `max(64,ceil(2M/(4E)))` up to a multiple of 64 to obtain tile width b. Tile count is `ceil(2M/b)+E-1`. The two geometries are **54 x 384** and **87 x 128**. Both products with expert width fit the 16,777,216-element limit. Four routing/packing calls, gather, two weight selects, activation and combine give nine forward. Gather, two selects, activation and two combine gradients give six backward. Add 1+1 for the shared FFN. Extra tile batches repeat both selects and the activation. Padding raises evaluated expert rows per input to 2.53125 / 2.71875 even though the active census counts two.
- [kernels_copy.rs](../../src/kernels_copy.rs) packs the configuration and executes two passes. Backward repacks, then launches ties, correction, query, KV, unpack and two reductions. [kernels_ce.rs](../../src/kernels_ce.rs) handles one chunk per call in `copy_ce_loss_and_grads_chunked`. The matrix products forming head and hidden gradients are Burn operations. Removing the pointer retains a base CE call for each chunk.
- [kernels_flash.rs](../../src/kernels_flash.rs) uses one CMMA forward, backward prep, prep reduction for multiple time tiles, dQ and dK/dV. Add two rotary forward/inverse pairs and two learned RMS calls to get **5+12**. The all-GQA first-pass attention subtotal would be **240/576/216** on A or **280/672/266** on F. [kernels_deltanet.rs](../../src/kernels_deltanet.rs) uses three forward and nine backward kernels per recurrent block, regardless of chunk count. Add two RMS calls to get **5+15**. The gate projections and SiLU normalization are outside the custom count.
- `forward_inner` repeats the half-open interval `[L/4,L-L/4)` using integer division. Layers 3 through 8 / 3 through 10 are all routed, including two global attention blocks each. Count one cue add and its backward, then repeat mHC2, Canon4, block norms, attention and FFNs. Four A post-norms in that interval are folded. The second pass reads the original layer-specific value-anchor prefix and adds expert counts to existing slots. It does not rerun outer hidden routing, Engram, semantic reads, E2 or CopyDoc.

#### 3.2 The optimizer is a separate budget

[train.rs](../../src/train.rs) accumulates microgradients before one `unscale_with_loss`. [Optim510M](../../src/optim_kora.rs) caches squared norms and applies spike-only ZClip-4 outside NorMuon. In [kernels_optim.rs](../../src/kernels_optim.rs), a tensor of size s costs `u(s)=1+I[s>2048]` explicit unscale calls. Add one for AdamW, two for NorMuon (transposed lookahead and cautious update), or 21 for a Sinkhorn table. The latter is lookahead plus four initial kernels, five two-kernel column steps, five one-kernel row steps and finalize. An FFN with width 443 still has minimum matrix dimension 256, which satisfies the NorMuon alignment test.

For example, V3 has two large tables, two large output matrices and six small AdamW tensors, giving `2*23 + 2*4 + 6*2 = 66`. Each routed site has four large NorMuon tensors and a large AdamW router, giving 19. The semantic bank has four large AdamW tensors. Each reader has two NorMuon matrices and eight AdamW tensors, of which only F's gate-context matrix exceeds 2,048 elements. The pointer has three large NorMuon matrices and 22 AdamW tensors, with one large head-control matrix on F. A cue vector costs two. Shared weights pay once even when their gradients have multiple paths.

The 915 / 1,151 first-pass optimizer calls omit generic work such as grouped polar products, row EMA normalization, D1 BOS-safe centering, E4 per-slice HashGuard, E5 head grouping and stream balancing, load commits, reader EMA, ZClip reductions, Tri-SWA and Power-EMA snapshots. The [training code](../../src/train.rs) updates Power-EMA outside the measured optimizer subinterval. Charge it to elapsed time. The 236.88 ms profile includes an entire update and commit. Turning off SemBank can recover only its share. Keep NS-5 and the monolithic pointer V projection fixed in the architecture experiment. Time Polar-Express separately.

### 4. A falsifiable allocation of milliseconds

**Modeled allocation.** A synchronized total gives one constraint for many unknown costs. To make the prior reproducible, interpolate halfway between launch share and arithmetic share for model work, and between update-launch share and stored-weight share for optimizer work. The midpoint is a modeling choice. In particular it overweights cheap launches when an expensive GEMM dominates and undercounts unrepresented memory traffic. Use it to decide which timers to install.

Let `C` be the one-pass Hybrid envelope, 502.095 ms on A and 1,153.640 ms on F. F transfers the measured non-V_Stack Hybrid rate to the proposed V_Stack shape. The four phase weights transfer the Opt 12 profile to both shapes. For first-pass row i, use the following allocation, with sums taken over first-pass rows only.

```text
K_i = forward_i + backward_i                   (per microbatch)
O_i = optimizer_i                             (per update)
W_i = stored_i
M_i = C / 960.05 * [
    719.64 / 2 * (K_i / sum K + X_i / sum X)
  + 236.88 / 2 * (O_i / sum O + W_i / sum W) ]
data and residual = C * 3.53 / 960.05
```

X is a proxy for dominant matrix work per position, in equivalent F16 multiply-accumulates. Use `r=49.08/11.88` from the README's synchronized F16 and FP32 GEMM ceilings. This ratio approximates the cost of FP32 work. Actual scan throughput remains unmeasured. Let `Q=2d^2+2d*64G+dH`, `U=(tiles*b/M)*2dw+rEd` and `s=ceil(M/6)/M` on A or 1 on F.

| Row | X proxy |
|---|---|
| Head, dense FFNs, routed sites | `d*output_vocab`, dense FFN weights, shared FFN weights plus `J*U` |
| Engram, readers, E2 | `4md`, `3*(4vd+r*(256d+4*80n+4d))`, `r*(3*256d+24*32*16*s)` |
| Copy | `3*64d+r*64*(T+1)` for projections and triangular score/value work |
| Each global / recurrent mixer | `Q+d*(T+1)` / `Q+r*(2dG+64^2*(2G+H))` |
| Remaining rows | Zero dominant GEMM credit, keep their launch and optimizer terms |

This proxy uses full causal triangles and the sequential recurrence as a work scale. WY staging, short documents, strided sampling, Witness corrections, transcendental functions and bandwidth can move the result. Check sums `(sum K, sum O, sum X)` are approximately `(890,915,16,404,508)` and `(1087,1151,152,100,818)`. For A assign the **observed rate difference** 725.453 minus 502.095 to the entire Loop2 increment. For F apply the same first-pass denominators to the extra visits, two global and six recurrent, eight routed sites, the cue and no second optimizer for shared weights. Their `(K,O,X,W)` is approximately `(564,2,68,300,971,768)`.

### 5. Pruning ledger and historical evidence

**Reading the table.** Time is modeled ms per update including allocated optimizer work, with percent of the corresponding Loop2 total in parentheses. The history column gives change in Mix BPB at the original token budget. Negative favors the named intervention. A proxy is a different intervention or scale. **Unknown** means no isolated removal measurement here. The wall column gives the maximum tolerable loss as a percentage of the reducible data term X_P at fixed wall time, assuming the entire priced row disappeared at zero replacement cost. X_P is measured in BPB, distinct from the work proxy X_i. The percentages are `100*[1-(1-M_i/M_total)^0.28]` for A and F respectively. Use them only for screening. For repeated components, explicitly add the change in second-pass time on remeasurement.

| Subsystem | A ms (%) | F ms (%) | Historical iso-token change or closest evidence | A / F iso-wall allowance | Lean verdict |
|---|---:|---:|---|---:|---|
| Tied vocabulary + CE | 61.58 (8.49) | 82.99 (5.28) | Unknown, common scoring law | 2.453% / 1.507%, infeasible deletion | **Keep** tied head |
| Block + final norms | 20.32 (2.80) | 53.32 (3.39) | Unknown, A already folds 432 gains | 0.792% / 0.961% | **Keep** |
| mHC2 | 49.04 (6.76) | 110.67 (7.04) | Ortho bundle 1.2688 vs 1.2639, +0.0049, no stream deletion | 1.941% / 2.023% | **Simplify** backward, keep two streams |
| Canon4 | 23.61 (3.25) | 54.96 (3.50) | C1 CanonFast -0.00559, training proxy | 0.922% / 0.991% | **Keep** |
| Engram + V3 | 9.18 (1.26) | 20.12 (1.28) | N2 -0.00309, V3 increment unknown | 0.356% / 0.360% | **Keep** |
| SharedSemBank + V2 | 28.22 (3.89) | 38.56 (2.45) | V2 alone +0.003715, Sem2D +0.0006, deleting bank unknown | 1.105% / 0.693% | **Prune-Test** jointly after E2-only arm |
| E2 | 10.05 (1.39) | 8.27 (0.53) | E2+E4 +0.000550 on one seed, E2-E5 -0.003520 pooled, solo unknown | 0.390% / 0.147% | **Prune-Test** alone first |
| DepthRoute + V4 | 18.88 (2.60) | 41.95 (2.67) | Q4 Gram-Schmidt variant -0.00138, V4 alone unknown | 0.736% / 0.754% | **Simplify** to V0 in a control, retain V4 in A/B |
| DepthBackout | 0.27 (0.04) | 0.50 (0.03) | G3 -0.00095 | 0.010% / 0.009% | **Keep** A, **Prune-Test** B |
| Dense FFNs | 19.77 (2.73) | 33.95 (2.16) | Isolated width return unknown | 0.771% / 0.609% | **Keep** and widen |
| Sparse MoE + shared | 125.86 (17.35) | 424.49 (27.00) | Fine top-4 +0.0005 / +0.0021 vs paired controls | 5.195% / 8.433% | **Keep** top-2, simplify padding |
| DualCopyDoc + Witness + V5 | 9.91 (1.37) | 14.96 (0.95) | N4 -0.00323, V5 -0.001569 pooled, Witness alone unknown | 0.385% / 0.267% | **Keep** with separate removal control |
| Global GQA | 31.72 (4.37) | 91.98 (5.85) | Last global layers never isolated here | 1.244% / 1.674% | **Keep** global anchors |
| Grouped Gated DeltaNet | 91.86 (12.66) | 172.68 (10.98) | Hybrid vs all GQA -0.00060 mean, Wiki +0.00240 | 3.720% / 3.205% gross, compare replacement below | **Keep** for pretrain, qualify RL separately |
| Extra Loop2 pass | 223.36 (30.79) | 418.75 (26.63) | -0.00355 vs single-pass Hybrid | 9.791% / 8.306% | **Simplify** with adaptive execution |
| Data and unattributed residual | 1.85 (0.25) | 4.24 (0.27) | No quality intervention | n/a | **Keep** in clock |
| **Total** | **725.45 (100)** | **1,572.39 (100)** | F Loop2 remains a projection | | |

Sources for the historical proxies are the [C1, N2, N4, G3 and Q4 screens](../../../docs/RESEARCH_LOG.md), [Wave 14 report](../../../docs/kora_v30_wave14_final_report.md) and [Burn ablations](../../README.md). The `ortho run` also used Polar-Express and Power-EMA. The [1 GiB tournament](../../../docs/RESEARCH_LOG.md) gives 0.944362 for the combined V_Stack recipe versus 0.947310 for V27. Strong interactions make a solo V2 regression poor evidence for deleting all memory. The `Loop2 seed 4829 probe` reports 0.22994 Mix copy gain at fixed weights. A retrained no-copy control is still needed.

**Sensitivity.** Moving all weight to dispatch counts or all weight to matrix work and stored weights gives roughly 26.6 to 49.9 ms for the A semantic package and 43.5 to 50.2 ms for F. For mHC2 on A those endpoints are about 0.2 and 97.8 ms. The latter interval illustrates why timings must precede surgery. Generic backout kernels are absent from both custom and matrix counts, so the 0.27 ms allocation is especially weak. Do not rank deletions by dividing unrelated historical gains by these modeled shares.

### 6. Which speedup pays for a BPB regression?

Let F be the full comparator and P the proposed replacement for this section. At a shared number D of valid training targets, define `delta = L_P(D)-L_F(D)` in BPB, `saved = ms_F-ms_P` at fixed batch and `s = throughput_P/throughput_F`. Report the ordered pair before the slope. A faster model with lower BPB dominates. A slower model with worse BPB fails. For a costlier feature, report `(L_without-L_with)/(ms_with-ms_without)` in BPB bought per extra ms per step. A vanishing denominator makes that ratio unusable.

| Historical contrast | Iso-token Mix improvement | Extra equivalent ms | BPB bought per extra ms | Fixed-clock interpretation |
|---|---:|---:|---:|---|
| Hybrid over v3.0 GQA | 0.00060 | -14.73 | Descriptive dominance | Faster on the mean, with a seed reversal and different control settings |
| Loop2 over Hybrid | 0.00355 | 223.36 | 0.00001589 | Single pass wins if its reducible term at D exceeds 0.03626 BPB |
| Loop2 over v3.0 | 0.00415 | 208.63 | 0.00001989 | GQA wins above 0.04582 BPB of reducible loss |
| Loop3 over Loop2 | -0.00035 | 228.99 | -0.00000153 | Reject as default on the two-seed means |

The `all-GQA Loop2 control on seed 4829` reached 53,379.20 tok/s and 1.261709 Mix. Hybrid-Loop2 on that seed reached 45,513.36 and 1.259680. This comparison spends about 106.09 ms for 0.002029 BPB, or 0.0000191 BPB/ms. It motivates a matched second seed. For single-pass Hybrid to Loop2, the seed-specific costs are about 217.42 and 229.39 ms, with gains about 0.00223 and 0.00489 from the unrounded summaries.

Use a local data curve `L_P(D)=C_P+B_P D^(-alpha_D)` with `X_P=B_P D^(-alpha_D)>0`. The [Chinchilla fit, equation 10](https://arxiv.org/pdf/2203.15556#page=25) supplies **0.28** as a sensitivity value for the data exponent. Its training distribution, units and model family differ. Fit the local floor and coefficient on held-out BPB at several matched prefixes. Do not apply 0.28 to total BPB or import a language-model loss floor in nats.

```text
fixed-time difference = L_P(sD) - L_F(D)
                      = delta - X_P * (1 - s^(-alpha_D))
P wins exactly under this model when the difference is negative.
For 0 <= delta < X_P, break-even s = (1 - delta / X_P)^(-1 / alpha_D).
```

If `delta >= X_P`, finite speed alone cannot recover the loss under that fit. If `delta < 0`, even a slowdown may be affordable. When cold setup differs across arms, use the actual ratio of valid tokens committed by the deadline in place of s. Cap D at the available unique data. For the 65,262.5 versus 45,169 rates, s is 1.44485, so a single-pass model earns back 9.791% of its reducible term. Hence `0.00355/0.09791 = 0.03626`.

| Hypothetical loss as fraction of X_P | Required speed ratio at 0.28 | Arena rate to tie 45,169 tok/s |
|---:|---:|---:|
| 1% | 1.03655 | 46,820 |
| 2% | 1.07482 | 48,549 |
| 5% | 1.20104 | 54,250 |
| 10% | 1.45687 | 65,805 |

Estimate X_P and alpha_D with controlled runs over multiple data budgets, each ending at the same schedule phase. Report uncertainty or keep the threshold symbolic when a fit is unstable. The endpoint scored at the actual deadline decides promotion. The README supplies no 30-minute Lean results.

### 7. Two exact-budget candidates

These are **new configurations to implement**. Both keep Full mode, V3 Engram, packed mHC2, Canon4, V4 value routing, global GQA sites, shared and top-2 routed FFNs, tied head, Witness and V5. Both remove the 3 readers, the entire bank, their load states, gate EMA and E2. Removing just the readers leaves an allocated bank in `KoraModel::new`. Changing to Trunk also deletes copy, Engram and routed experts. Neither operation implements this comparison.

**Critical isolation detail.** In [train.rs](../../src/train.rs) both schedule constructors receive `cfg.enable_e2_sigreg` as the v3.0 dynamics switch. Split the auxiliary-loss enable from the dynamics switch first. Set the E2 coefficient and collection to zero while retaining E4, E5, ZClip settings, averaging, bias schedule and optimizer grouping. Use independent feature bits for the bank and backout. Mirror them in the census, layout/load creation, optimizer registration, strict checkpoint metadata, evaluation, [KV decode](../../src/kv_cache.rs) and Stage 4. Assert that disabled tensors and their optimizer states are absent. Initialize common tensors from the same named seeds so deleting a constructor cannot shift every subsequent initialization.

#### v5.0-Lean-A | Reinvest the semantic budget in dense trunk width

Keep scalar DeltaNet, fixed Loop2 and all four backout scalars. Dense layers outside the repeated interval make the extra width payable once per token. On A the package frees 844,330 weights. Without reinvestment the census is 24,592,245 / 12,795,765. On F it frees 10,213,674, leaving 500,276,765 / 149,921,309. Each extra channel costs two d-vectors, one up and one down.

| Preset | New dense widths in original dense-layer order | Exact debit |
|---|---|---:|
| A | 960, 940, 992, 992 | 1,649 x 512 + 42 = 844,330 |
| F | 6,496, 6,489 | 6,649 x 1,536 + 810 = 10,213,674 |

In each candidate, spend the remainder on one zero-initialized trainable vector added to the first indicated number of **layer 1 FFN up-projection channels** before activation. Leave remaining channels bias-free. This is a proposed partial bias with real gradients. It requires a corresponding reduced-precision epilogue and AdamW registration. Keep the existing folded gains unchanged. Report the no-bias, width-only control too. Odd widths, tile waste and changing a fusion can outweigh a small amount of recovered capacity.

With frozen first-pass denominators, the gross semantic cut is 38.27 / 46.83 ms. Price the reallocation with `X_i = 2d * added_width`, `W_i = freed_weights`, `O_i = 2` and no extra custom forward/backward calls. This assumes a fused bias and unchanged kernel selection. The resulting reinvestment costs 11.88 / 32.13 ms. **Modeled** totals are 699.06 / 1,557.69 ms, speed ratios 1.03776 / 1.00944. The respective tolerable regressions are only **1.032% / 0.263% of X_P**. This weak forecast is a reason to run the unspent control first, especially on F.

#### v5.0-Lean-B | Move part of the saving to channel decay and adaptive depth

Also remove `backout_lam` and `backout_beta`. Use a fixed 0.6/0.4 stream mix before final RMS, with no anchor subtraction. Keep the hidden anchor stack for DepthRoute. Deleting four scalars alone is unlikely to justify losing the G3 effect. This candidate tests the interaction.

1. For each DeltaNet layer add a rank-one per-group modulation `a[g,c]=a_base[g]+(z U)[g]*V[g,c]`, where U has shape d by G and V has shape G by 64. Use `alpha=sigmoid(a)` on key columns, preserve scalar beta and replace the prior state by `S_prev diag(alpha)` before prediction. Initialize U nonzero and V zero so the scalar law is initially exact and V receives gradients. Increment `N_delta*G*(d+64)`. This is a proposed KDA-style diagonal decay. The scalar WY factorization cannot be reused without deriving new products and a matching backward. Gate the implementation on parity against a sequential reference including consecutive BOS.
2. Keep the existing cue. Add a shared continuation gate `p=sigmoid(h1 w+b)` costing d+1, with h1 the first-pass stream blend. For dense training mix corresponding streams as `(1-p)s1 + p s2`, optimizing the task loss plus a budget multiplier times mean continuation. Tune the multiplier on the training budget. Dense interpolation executes both passes. Credit zero skipped work until dispatch is actually sparse.
3. For an executable sparse variant decide at contiguous document segments or explicitly compact active tokens with a defined causal history. A safe first implementation chooses once from the first available causal state of a document, caches that choice and consistently runs or omits pass two for that document. Never consult later tokens. For finer exits, retain second-pass Canon history, KV and recurrent writes for skipped rows or train the exact missing-write rule. A transition from a skipped prefix to an active suffix otherwise changes the policy. Record every choice in replay. Train and evaluate hard execution separately from soft interpolation.

| Preset | Freed incl. backout | KDA-style factors | Gate | New dense widths | Width and partial bias |
|---|---:|---:|---:|---|---:|
| A | 844,334 | 9 x 2 x 320 = 5,760 | 257 | 960, 928, 992, 992 | 1,637 x 512 + 173 = 838,317 |
| F | 10,213,678 | 10 x 4 x 832 = 33,280 | 769 | 6,496, 6,467 | 6,627 x 1,536 + 557 = 10,179,629 |

Both proposals restore **25,436,575 / 13,640,095** and **510,490,439 / 160,134,983** exactly. Expert shape and top-k are unchanged. Report measured FLOPs, active rows and pass counts separately. Equal stored and static active counts do not imply equal execution.

Let q be the fraction of the full additional pass **time** still paid and C_new the incremental ms for diagonal decay, halting, packing, state maintenance, their backward and optimizer. With the same illustrative reallocation model, B costs `475.34 + 223.36q + C_new` on A or `1138.34 + 418.75q + C_new` on F. For a required speed s, demand `q < (M_full/s - base - C_new)/M_loop`. At 60,000 tok/s on A the ceiling is 546.13 ms. Even with free new kernels q must be below about 0.317, saving **68.3%** of repeated time. Matching single-pass Hybrid needs about **88.0%** saved. Compare observed q to this bound before investing in a fine-grained halt router.

## Part II | What the MiniMax warning actually predicts

### 8. Separate product choice, numerical evidence and Kora hypotheses

The [MiniMax M2 pretraining lead's account](https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model) describes choosing full attention for M2 after scale exposed multi-hop deficits, alongside memory-bound kernels, state precision, prefix reuse and speculative decoding costs. A separate attempt to convert an existing model to hybrid sliding-window attention during continued pretraining degraded long-context behavior. Retrieval and induction patterns had already formed. A fixed-size state can overwrite a distant binding needed by a later tool result. A local window can exclude it entirely. These mechanisms motivate tests with long gaps and distractors even when short BPB improves.

The documented RL precision incident belongs to [MiniMax-M1, section 3.2 and Figure 3](https://arxiv.org/pdf/2506.13585#page=7). Generation and training probabilities disagreed, reward growth stalled, and layerwise diagnosis identified large LM-head activations. An FP32 output head helped. M1 did run hybrid RL successfully. Neither source establishes a temporary mid-RLVR M2 layer rollback or attributes the incident to Kora's delta rule. The five mechanisms below are falsifiable Kora risks. Test the final policy head before blaming recurrence.

### 9. What Stage 4 runs today

| Point in the pipeline | Current code and invariant |
|---|---|
| Entry | [posttrain_cli.rs](../../src/posttrain_cli.rs), `run_posttrain_cli` option parsing for `train-rlvr`, `PosttrainArgs::codec/load`. Mini and 510m, optional V_Stack, strict checkpoint, matching vocabulary and control IDs 0 through 7. Pretraining's hybrid and loop switches are absent here. Arena's input-only BOS is incompatible with this codec. |
| Online behavior | `RolloutSource::collect` freezes the current policy and recomputes the **entire prefix** for each action. `online_features` uses FP32, no dropout or E2. `mixture_rows` in [generate.rs](../../src/generate.rs) computes the mixture. Exclude BOS, system, user and assistant, renormalize, sample at temperature 1 without truncation and save the selected log probability. Stop at END, EOS or the cap. |
| Route trace | `online_features` recomputes detached router logits plus load bias, takes first argmax then masks it for the second. It calls the experts separately. `checked_route_scores` rejects changes in overlapping prefixes. The packed kernel's consumed IDs still need a direct trace. |
| Replay | `Replay::new` shifts prompt plus response by one and masks only valid response targets. `Replay::score` uses the online scorer for live actions and `forward_features` for the frozen reference and stored path. `ReplayPointer` and `filtered_policy_chunk` in [posttrain.rs](../../src/posttrain.rs) reconstruct full copy mass, including repeated sources, apply the same guard, support and normalization, then gather the action. |
| Admission | `Replay::checked_behavior` checks ordered expert slots on prompt and response inputs through `prompt_len-1+response_len` rows, then calls `verify_replay_consistency(...,1e-4)`. It rejects nonfinite errors, invalid or empty masks and equality at the threshold. This check **already exists**. Stored `responses` have no live trace. Their old scores are recomputed from the initial frozen policy and assume that provenance. They cannot qualify online parity. |
| Update | `run_train_rlvr_with_reward` takes one prompt per attempt. It filters constant-reward groups before replay, KL and momentum. It backpropagates one response at a time, accumulates, checks finite loss and nonzero finite norm, clips globally at approximately 1, and performs one update with bias rate zero. A skipped group does not advance the schedule. |

**Blocking mismatch for Loop2.** With MoE present, `online_features` manually iterates `model.layers` once. It has no `loop_embed` or second traversal. [model.rs](../../src/model.rs) and [kv_cache.rs](../../src/kv_cache.rs) both implement the repeat. Merely exposing architecture flags could make the behavior and current replay agree on the wrong one-pass policy while the reference executes two passes. Even an initial KL error could be structural. First route both training and online evaluation through a common traversal with an optional trace observer. Verify reference, current, full-prefix and cached behavior at identical weights. Require ordered layer/pass visits and a nonzero-cue fixture. For a Full policy expect 8 / 14 routed visits on Arena with one / two passes and 12 / 20 on Flagship. Ordered top-2 therefore occupies 16 / 28 or 24 / 40 slots per input row. A passing pair of identical, incomplete traversals proves little.

#### 9.1 The actual objective

For an active group of binary rewards let `A_i = r_i - mean_group(r)`, with no standard-deviation division. Let N be the global number of active samples, H_max the fixed completion cap and m the valid response mask. Write l, old and ref for log probabilities of the same filtered copy mixture. The default [DrGrpoConfig](../../src/posttrain.rs) has lower and upper offsets 0.20 and 0.28, KL weight 0.02 and cap 256. The CLI defaults the cap to `min(256,context/2)`.

```text
d_it = l_it(action) - stopgrad(old_it(action))
ratio_it = exp(d_it)
gain_it = min(ratio_it A_i, clamp(ratio_it,0.80,1.28) A_i)
KL_it = sum over allowed y of p_it(y) [l_it(y) - stopgrad(ref_it(y))]
loss = sum m_it [-gain_it + 0.02 KL_it] / (N H_max)
```

`drgrpo_policy_loss_global` masks padding **before** subtraction and exp. When KL weight is positive, the CLI supplies `full_policy_kl` in the current-to-frozen-reference direction, chunked over response positions, summing over the entire vocabulary support. `kl_rows` neutralizes zero-probability entries before arithmetic. When beta is zero and there is no reference penalty the detached sampled diagnostic is `exp(d)-1-d` for old-to-current. The helper also has a sampled-reference branch. Neither sampled statistic replaces the active CLI's exact penalty. Logged KL and clip fraction use valid-token means, unlike the fixed training denominator.

[Python Stage 4](../../../kora_510m_posttrain/stage4_rlvr_drgrpo.py) checks parity on epoch zero and separately measures post-update router drift. It supports multiple epochs, response microbatches, allowed IDs and verified Python tasks. [Runtime precision selection](../../../kora_510m_posttrain/posttrain_common.py) maps Stage 4 auto to FP32 and disables CUDA TF32 for FP32. An explicitly requested CUDA BF16 path uses a looser 0.002 score tolerance in Python. Keep the strict FP32 gate here. [The archived H100 audit](../../../benchmarks/kora_v30_wave12_14/audit_510m_posttrain_h100_stage4.json) provides a useful positive and negative control.

| Python audit case | Changed expert slots | Maximum chosen logp error | Update |
|---|---:|---:|---|
| BF16 with TF32 allowed, fresh router | 881 / 7,824 | 0.706487 | rejected |
| BF16 with TF32 allowed, trained-scale router | 563 / 6,912 | 0.628270 | rejected |
| IEEE FP32, trained-scale router | 0 / 7,824 | 0.00000524521 | accepted |

That accepted case logged post-update router drift of 0.360677. Requiring zero drift after a real policy update would reject a different event. These are Python H100 results, with no evidence of Vulkan or Hybrid parity at 4K.

### 10. Five failure mechanisms and the corresponding tests

#### 10.1 Rollout versus replay state drift

Cached generation is a **proposed** Stage 4 path. Today the online loop recomputes prefixes, so differences can already arise from changing matrix shapes, prefix length, tile boundaries, ranking and policy-head arithmetic. Cached `attention_deltanet` calls `gated_deltanet_recurrent_step` token by token even during multi-token prefill. The cache stores a detached FP32 matrix per group and pass. The model's `forward_deltanet` uses a CHUNK=32 WY solve, state scan and readout on supported Cube devices with head size 64, FP32 inputs and I32 document IDs. Its fallback is `gated_deltanet_step_ref`. The WY function ignores the AMP flag for state math. [AmpLinear](../../src/layers.rs) can still multiply reduced-precision projections before casting back. F16 projection error and F16 state storage are different experiments. The production cache uses FP32 state.

For one group let S have value rows and key columns. Suppress batch, layer and pass indices. SiLU follows QK RMS normalization, then q and k are divided by their norms floored at `1e-6`. Values include the depth-anchor mixture. In exact arithmetic,

```text
a_t = sigmoid(z_t W_alpha + b_alpha)
b_t = 2 sigmoid(z_t W_beta - ln 3)
A_t = a_t (I - b_t k_t k_t^T)             set A_t = 0 on reset
B_t = b_t v_t k_t^T
S_t = S_(t-1) A_t + B_t                  o_t = S_t q_t
```

Reset still writes B. Both the previous-state derivative and the derivative through that reset decay vanish. With key norm at most one and b in [0,2], the eigenvalues of the parenthesis are 1 off the key direction and `1-b||k||^2` along it. Thus the spectral norm of A is at most a. For rounded keys use `a max(1,abs(1-b||k||^2))` as measured. For diagonal decay use `diag(a)(I-bkk^T)` and the maximum channel decay in the norm bound.

Let hats denote replay, E the Frobenius state discrepancy and e_t the difference of the two local numerical residuals relative to this recurrence. A WY residual can be reconstructed by instrumenting chunk endpoints and replaying the local innovations. Include differences in upstream projections, routes, anchors and gates in

```text
eta_t = ||S_hat_(t-1)||_F ||A_t-A_hat_t||_2 + ||B_t-B_hat_t||_F + ||e_t||_F
E_t <= rho_t E_(t-1) + eta_t                         rho_t = ||A_t||_2
E_T <= E_0 product_(j=1..T) rho_j
       + sum_(i=1..T) eta_i product_(j=i+1..T) rho_j
||o_t-o_hat_t|| <= E_t ||q_t|| + ||S_hat_t||_F ||q_t-q_hat_t||
```

Here E_0 includes the prompt. With a common reset it is zero immediately before the first write. For uniform `eta_t <= eta` and `rho_t <= rho <= 1`, the maximum additive term is `eta G_T(rho)` with `G_T=(1-rho^T)/(1-rho)` and `G_T(1)=T`. This worst-case envelope is tight for aligned residuals in an unmodified orthogonal direction. At initialization `W_alpha=W_beta=0`, beta is 0.5 and the extreme half-lives in [KoraAttention::new_layer](../../src/model.rs) are 64 and 4,096. Those are starting values only.

| T after prompt | G_T at half-life 64 | G_T at half-life 4,096 | G_T at unit retention | Accepted max token error | Absolute sum error bound |
|---:|---:|---:|---:|---:|---:|
| 512 | 92.47 | 490.49 | 512 | <0.0001 | <0.0512 |
| 1,024 | 92.83 | 940.27 | 1,024 | <0.0001 | <0.1024 |
| 2,048 | 92.83 | 1,730.93 | 2,048 | <0.0001 | <0.2048 |
| 4,096 | 92.83 | 2,954.89 | 4,096 | <0.0001 | <0.4096 |

For a scale check, binary32 and binary16 round-to-nearest unit roundoffs for normal values are respectively 2^(-24) and 2^(-11). If the only error were one state store per token against an exact store, and the pre-store Frobenius norm never exceeded S_max, the store contribution would be bounded by `G_T * u * S_max` in the absence of overflow or underflow. At unit retention and T=4,096 the coefficients are 0.000244140625 and 2. This deliberately restricted example excludes projection errors, dot products and the WY solve. For an actual cache-versus-WY audit use the two-sided residual above and include initial prompt drift. A length divisible by 32 has 16, 32, 64 or 128 response chunks at the four listed lengths when chunk-aligned. Vary prompt alignment as well.

**What can be bounded exactly?** Before admission there is no useful finite, checkpoint-independent logp guarantee from T and dtype alone. With no positive probability floor, an action can have mass approaching zero on one side, or zero under numeric underflow or a support mismatch. The unrestricted real log discrepancy has supremum infinity. Even at fixed routes, an arbitrarily large downstream projection can amplify small state error. Multiplying machine epsilon by T would ignore both local arithmetic and the readout.

For a **conditional certificate**, take the two vectors u and u_hat of pre-final-normalization log mixture weights on identical allowed support. Let `d=u-u_hat`. The log-normalizer difference lies between min d and max d, giving the sharp span bound `max_y |log p_y-log p_hat_y| <= max d-min d <= 2||d||_inf`. Include measured rounding of normalization and logging as an additive remainder. Alternatively if both selected probabilities exceed p_min, then `|delta logp| <= |delta p|/p_min`. Neither assumes a Lipschitz router across ties. For a finite trace the exact observed maximum is the masked reduction in `verify_replay_consistency`. A strict pass bounds every **computed** absolute error below the FP32 literal `1e-4`. Its largest representable passing value is `0.0000999999901978299`, the preceding FP32 number. This limit applies only to admitted traces.

**Fix.** Pin the whole behavior/current/reference graph to FP32 including the tied LM projection, gates, mixture, router and semantic shortlist. Disable reduced operands, relaxed precision and reassociation where supported, match contraction and reduction trees, and audit generated backend behavior. FP32 alone cannot make WY and sequential accumulation bitwise identical. Qualify against the same ordered recurrence on both sides first. Then admit cached decode versus WY only when the trace gate passes. On failure discard the group and any accumulated gradients. Recollect using the qualified path or stop. Never replace recorded old scores with replay to manufacture agreement.

#### 10.2 Importance ratios and long-horizon sensitivity

There are three distinct policies. Behavior generated the action. Current is differentiated. Reference is frozen at initialization. Numeric drift between behavior and its same-weight reconstruction is a correctness failure. Real current-to-old movement occurs with stale stored actions, repeated PPO epochs or policy lag. With fresh Rust groups and one update, admitted ratios must be between `exp(-0.0001)` and `exp(0.0001)`, about 0.999900 to 1.000100. A nonzero clip fraction in that regime demands investigation. The sum bound at 4,096 would permit a sequence likelihood ratio up to `exp(0.4096) = 1.5062`. Rust exponentiates each **token** difference, never that sum.

At fixed inputs the direct contribution of a single decay perturbation at i is `S_(i-1)(I-b_i k_i k_i^T) A_(i+1)...A_t`. Its norm is bounded by the entering state times the later retention product. A shared gate parameter accumulates these terms over i, each multiplied by the sigmoid derivative and input. Retention can decay exponentially with distance. Changing a common a changes `a^T` with derivative `T a^(T-1)`. The isolated state transition does not imply exponential gradient growth. Large effects arise through coherent repeated perturbations, downstream Jacobians, route discontinuities and finally exp of the log-ratio.

**Fix.** In `drgrpo_policy_loss_global`, keep masking before arithmetic. Log signed log-ratio tails and counts below `ln(0.8)` and above `ln(1.28)`. Reject nonfinite or unrepresentable raw ratios before exp. For positive advantage the exact gain uses `exp(min(d,ln 1.28))`. For negative advantage it uses `exp(max(d,ln 0.8))`. The negative branch remains unbounded above in ratio, so ordinary clipping is no overflow guard. Handle zero advantage separately. Retain the unclipped diagnostic on finite inputs, cancel invalid updates and use one fresh collection per update until stable. Reuse an old-policy snapshot for epoch-zero verification in any multi-epoch extension. Keep exact KL against the initial reference.

#### 10.3 Ordered top-2 route changes and recurrent memory

[The router](../../src/moe.rs) ranks FP32 logits plus bias and computes softmax weights from the selected **unbiased** logits. With per-logit error at most e, both first-to-second and second-to-third margins above 2e are sufficient for ordered stability. A rank swap and a set change deserve separate telemetry. Preserve the existing strict ordered-ID gate.

A flip at token k occurs in the FFN **after** that block's attention. It cannot change the already computed state of the same attention call. A changed residual can alter the next recurrent layer or a later pass at k. With equal subsequent transitions the injected discrepancy becomes `Delta S_k A_(k+1)...A_t`. It can affect every subsequent query in the document. Orthogonality, cancellation, forgetting or BOS can eliminate it. A GQA cache also propagates mistakes through a wrong K/V entry at k and later changed projections. Existing earlier entries stay fixed, whereas a delta update mixes history into the next state. Run a forced one-token route substitution on a frozen trace and plot downstream state, attention output and chosen logp error versus lag, with a reset as a negative control.

**Fix.** Emit the actual packed or fallback expert IDs at selection, indexed by sample, document, input position, layer, pass and rank. Compare every prompt row, overlapping prefix and response input. Also capture the four LatinXOR addresses per semantic head, anchor IDs, halt decisions and lowest routing margins. Compare scores after summing duplicate copy sources. Force neither experts nor token probabilities during the live check. A diagnostic replay with pinned routes can localize the source of divergence.

#### 10.4 Decay and write gates under binary rewards

A centered reward multiplies all response scores in a completion. A few successful long traces can correlate many gate gradients. Small a erases history. Large a preserves old errors and can let nearly aligned updates accumulate. The bound `||S_t||_F <= a_t ||S_(t-1)||_F + b_t ||v_t|| ||k_t||` makes the distinction explicit. Both sigmoid tails suppress the decay-logit derivative `a(1-a)`. The write-logit derivative is `b(1-b/2)`. Near b=0 there is little write, near b=2 the key direction can reflect. Saturation alone does not prove an exploding state Jacobian. Monitor state norm, products of retention, query/key norms, gate logits, gradient norms and saturation by layer, pass and response length against the starting checkpoint. Long retention is intentional at initialization.

**Fix.** Add a Stage 4 gate policy to `Optim510M::new_posttrain` in [optim_kora.rs](../../src/optim_kora.rs). Today `delta_alpha.weight` and `delta_beta.weight` are AdamW matrix parameters with multiplier 1 and `delta_alpha_bias` is a control with multiplier 0.5 after remapping. Apply overrides **after** that remapping by ParamId. In the freeze arm remove all three gradients before global clipping and skip their moment and weight-decay updates. In the slow arm use **0.25 times the scheduled base LR** for all three, including any new decay factors. At a 0.000003 peak that is 0.00000075. Scaling Adam's raw gradient by 0.25 is not equivalent. Retain the original decay policy for slow weights, no decay for bias. Keep pretraining Sinkhorn, ZClip and averaging disabled in posttraining.

Add a differentiable gate penalty alongside the exact action KL. Let a0, b0 and S0 be detached same-token outputs of the frozen Stage 3 reference. Use valid non-reset rows for decay, valid rows for writes and document-local chunk endpoints for state. Define `D_B(p||q)=p log(p/q)+(1-p) log((1-p)/(1-q))`. Evaluate via logits and stable log-sigmoid, excluding forced zero reset decays before arithmetic.

```text
L_decay_kl = mean [D_B(a || a0) + D_B(b/2 || b0/2)]
L_state = mean [log(eps + rms(S)) - log(eps + rms(S0))]^2
L_total = L_drgrpo + lambda_gate L_decay_kl + lambda_state L_state
```

Use the channel mean for diagonal a and count b once per group. Use the same positive epsilon on both sides. Average groups and layers within each response position, apply the response mask and accumulate over the same global fixed denominator as Dr.GRPO. Weight chunk statistics by the valid positions they represent. Skip empty reductions. Select multipliers on a separate pilot by increasing them from zero until reference-relative gate and norm changes stay inside the preregistered pilot envelope without erasing reward gain. Lock them before the paired comparison.

A frozen initial reference prevents the zero-gradient trap of a differentiable penalty against a freshly copied, identical policy on every single-step rollout. On the very first update both penalties still have zero slope at equality. Protect that step with the LR policy and a **post-step** check on the same tokens. Stage candidate weights and moments, reject excursions before commit and restore optimizer, load, RNG and schedule state together. Existing WY saves incoming states internally. Expose a differentiable auxiliary output and seed the reverse state scan with its gradient, or use differentiable sequential replay for the pilot. Detached cache telemetry cannot train this penalty.

#### 10.5 Loop2 compounds the policy gradient

For a shared core `h_r=F_theta(h_(r-1),anchors,cue_r)`, let J_r be its input Jacobian and P_r its direct parameter Jacobian. Conditional on the fixed anchor inputs,

```text
||d h_R / d h_0|| <= product_r ||J_r||
d h_R / d theta = sum_r J_R ... J_(r+1) P_r
```

Additional anchor paths contribute their own terms. At a common norm bound g, input sensitivity is bounded by `g^R`, and the direct shared gradient has a geometric-sum envelope. A contractive time-state update places no such bound on the full residual, FFN, normalization and routing map across depth. [kv_cache.rs](../../src/kv_cache.rs) gives each extra pass separate layer caches. Never feed the exit time-state of pass one into the start of pass two.

**Fix.** Measure per-pass activation RMS, backward norm ratio, shared-gradient cosine and Jacobian-vector gain on matched prefixes. Begin with full BPTT. At selected document-local CHUNK=32 boundaries, an experimental backward-only damping uses `stopgrad(S)+gamma*(S-stopgrad(S))` with gamma in [0,1]. Zero truncates, one preserves the full gradient. For the proposed damped cell choose gamma = 0.5 at each 32-token boundary, so each crossed boundary halves just the corresponding adjoint contribution. Apply the same construction at a pass boundary independently if needed. Implement it in the WY reverse scan or a segmented differentiable recurrence, never by zeroing the forward state. Leave BOS barriers exact and include all forward writes. Compare full, damped and truncated gradients on identical short traces first. Damping changes credit assignment and must earn its place on long-gap verification tasks.

### 11. Minimal implementation contract for the replay gate

Make these changes before collecting a comparative reward curve. The identifiers in this sketch describe proposed interfaces.

| Source | Change | Reject when |
|---|---|---|
| [model.rs](../../src/model.rs), [moe.rs](../../src/moe.rs), [memory.rs](../../src/memory.rs) | One traversal for features and trace, ordered events from the actual route decisions, explicit per-pass counters | An enabled block, route, reset or pass is missing |
| [kv_cache.rs](../../src/kv_cache.rs) | Add an FP32 behavior adapter around `KoraKvCache::prefill` and `decode_step`. Associate the cache with snapshot, loads, precision and pass plan. Reset between policies and on document boundaries | Cache reused across snapshots, mismatched document positions or silent eviction during qualification |
| [kernels_deltanet.rs](../../src/kernels_deltanet.rs) | Expose debug chunk-entry/exit norms, selective FP32 state snapshots, reset flags and adjoint seeds. Keep a sequential oracle | Nonfinite values, nonzero predecessor contribution across BOS or inconsistent state orientation |
| [posttrain.rs](../../src/posttrain.rs) | Share filtered action-law scoring, retain exact KL, add masked gate/state terms and finite log-ratio checks | Support mismatch, invalid masks, numerical failure or failed strict score gate |
| [posttrain_cli.rs](../../src/posttrain_cli.rs) | Parse and validate architecture and pass count, add task-aware verifier and trace storage, check behavior before commit and log first mismatch | Stored scores masquerade as online, incomplete trace, changed discrete decision or incorrect response offset |
| [optim_kora.rs](../../src/optim_kora.rs), [kbin.rs](../../src/kbin.rs) | Bind the gate LR policy to real parameter IDs, validate shapes and save the exact policy version | Missing gate or unexpected topology, partial optimizer commit |

```text
freeze behavior weights, loads, tokenizer, support and pass plan
collect actions and independent logp with actual ordered decisions
for each active response, before changing weights
    replay identical prompt and actions with gradients
    require visits == planned visits, including the repeated core
    require trace shapes equal and exact decisions on all causal inputs
    require finite hidden, state, mixture, logp and KL on live rows
    err = verify_replay_consistency(old, replay, response_mask, 1e-4)
    require err < 1e-4
    accumulate loss and gradients with the global group denominator
on any mismatch discard the entire group and pending gradients
otherwise check gradients, stage the optimizer update and check drift
commit atomically or restore the pre-update snapshot
```

For diagnostics, record the first failing sample, position, document, layer, pass, group, chunk offset, router margins, reset flag, state and output norms, base logp, copy mass, gate, support mass and final logp. Limit detailed state snapshots to the first divergence and nearby chunk boundaries. Compare frozen FP32 teacher forcing against prefix recomputation, then independent cache decode, then WY. Swap only one path at a time. If hidden states match but action scores disagree, inspect the projection and mixture first. If the score gate passes with changed IDs, still reject. Run a separate frozen audit on all-equal groups since training intentionally skips their replay.

## Part III | Preregistered RX 7900 XTX experiment

All rows below are proposed independent runs. **Optimize first.** Qualify shapes, memory and parity in short diagnostic runs before long timing or reward experiments. Check device ownership with `Get-CimInstance Win32_Process` before each approved GPU run. Use one GPU process, report the result, and wait for explicit approval before starting another arm. Each row needs its own authorization.

### 12. Fixed 30-minute pretraining comparison

1. **Freeze the inputs.** Save source revision and build identity, backend, driver, device, model census, exact feature switches, tokenizer, normalized shard order and validation document IDs. Use seeds 4829 and 9059 in paired order, reversing arm order on the second seed. For Arena use the archived 8 x 4 x 1,024 setup, 1,024-row CE chunks, Kora optimizer, cosine Arena schedule, peak 0.0004, initial scale 256, NS-5, ZClip-4, F16, no rematerialization, no MTP and no semantic 2D balance. Keep Tri-SWA and Power-EMA equally configured. Primary comparisons use raw weights. Record averaged candidates separately. Use the same initialization by tensor name for shared shapes.
2. **Profile and optimize.** With fixed replayable batches, time stable E2-off, E2-active and tail positions. Use the synchronized data, forward, backward and optimizer boundaries from [train.rs](../../src/train.rs). Inside them bracket one module at a time, attribute queue dispatches by pass and shape, and time its backward, unscale, polar group and load commit. Compare actual GPU labels to Section 3, including generic dispatches. Record host layout and Witness construction separately. Check packed tile utilization, F16 conversions, reduction precision, CE chunk size, microbatch at fixed effective batch and warm compilation. Validate each optimization for matching output and gradients before freezing the common engine. Run uninstrumented for the endpoint.
3. **Run an independent iso-token screen.** Reproduce the 600-update comparison and report actual valid targets, Mix, Prod, EN, Cosmo, Code, OOD Wiki, rare/repeated-token BPB, copy gain, semantic usage, expert counts and peak memory. Score identical documents and positions. Use the same full 600-step schedule for this screen. The first 600 updates of a longer timed run have a different schedule. Never substitute them for this control.
4. **Run the fixed clock separately.** Give each arm and seed exactly **1,800 seconds** of training opportunity. Precompile the same shapes and perform the same five warmup updates on disposable state, then restore model, optimizer, RNG, data cursor and averaging state. Report cold setup separately. Start a monotonic timer immediately before the first data fetch. Include layout, all forward and backward calls, retries, averaging, commits, scheduled logging and synchronization. Disable in-budget validation and checkpoint selection. Use the same wall-progress fraction for every schedule including E2 and cooldown. This requires a timed harness because current schedules consume steps. Set the step count for optimizer bias correction from accepted updates. Keep token-based counters explicit.
5. **Commit at the boundary.** Use a device completion fence per update with the same timing policy in all arms. Admit only updates completed by the deadline. Keep the last admissible model and load state transactionally, report any overrun separately and exclude its tokens and weights. Evaluate this state after the clock stops. Record total valid tokens, unique targets, successful updates, retries, per-phase medians and tails, actual seconds, peak allocated/reserved memory, q and the true distribution of pass visits. A steady 45,169 tok/s implies about 81.30M positions and 65,262.5 implies about 117.47M in 30 minutes. These are capacity estimates. Stop extrapolating at data exhaustion.
6. **Repeat on Flagship with an explicit data gate.** Use 1 x 4 x 4,096 and CE chunk 1,024 for the 4K primary. Reserve accumulation 8 for a separate throughput diagnostic. The [training guard](../../src/train.rs) currently restricts non-Arena builds to synthetic data. Use that path only for timing and memory. A real F BPB comparison requires a disjoint, correctly tokenized 32,768-row real-data loader with BOS 0 and matching evaluation first. Freeze a common F schedule and data prefix. Keep all F timings labeled as projections until measured. If a candidate does not fit, report it and qualify a matched smaller geometry or matched rematerialization path before restarting the pair. Keep the Arena and Flagship quality claims separate.

| Arm | Only change from specified parent | Question answered |
|---|---|---|
| P0, P1 | Full V_Stack GQA with one, then two passes | Price shared depth without recurrent attention |
| P2, P3 | Full V_Stack Hybrid with one, then two passes | P3 is v4.0 Full for this comparison. P2 is the speed control |
| P4 | P3 with only E2 collection off | Incremental E2 tax with dynamics held fixed |
| P5 | P4 without bank, readers and their state, widths unchanged | Pure semantic deletion and its interaction with E2 |
| P6 | P3 without backout, fixed stream blend | Four-scalar decision |
| P7, P8 | P3 with V0 only, then V0 with hidden DepthRoute bypassed | Value routing versus hidden routing |
| P9, P10, P11 | Independent P3 controls without V5, without Witness, without the entire pointer | Separate verification, alignment and complete copy value. Preserve base CE and document masks |
| P12, P13 | Independent P3 controls without Engram, or with identity Canon taps and bypassed convolution | Lexical memory and local mixing |
| P14, P15 | Independent P3 controls with one residual stream, or routed branch off while retaining shared FFNs | Gross cost only. Record changed capacity and bypass all related optimizer work |
| A | P5 with the exact Lean-A widths and bias | Return from reinvesting all released capacity |
| B0, B1 | P5 minus backout, then add rank-one diagonal gates at fixed width | Isolate the gate cost and state error |
| B2, B3 | B1 with the continuation gate and Lean-B widths, first forced two passes, then dense soft mixing | Capacity and learning effects with zero compute savings credited |
| B | B3 with real causal sparse execution and matched replay | Net speed, quality and any extra history cost |

Use paired **differences** in measured ms, including changes in optimizer time, for final ROI. Do not sum isolated deltas. For E2 and bank the feasible nested contrast is `P3-P4` then `P4-P5`. For depth and mixer interaction compare `(P3-P2)-(P1-P0)` in both ms and BPB. Only P3, P2, A and B are required for the initial 30-minute decision after qualification. Run informative controls under the same budget before assigning their own wall-clock verdicts.

**Decision rule.** Use the same 64-window four-domain evaluation for continuity, followed by a locked disjoint document set for confirmation. Bootstrap paired documents within domain and seed, recompute BPB from total negative log likelihood and bytes with fixed domain weights, and publish both seed effects and a paired 95% interval. Two seeds do not establish population-level seed variance. Promote a Lean arm only if its fixed-time Mix difference against P3 is negative on each seed with pooled upper bound below zero, no confirmed Code or Wiki regression, no nonfinite update, and the mandatory Stage 4 gate passes. Report iso-token regression explicitly. Reserve an unqualified quality-and-speed win for an arm also winning at fixed tokens. If P2 wins the clock, retain it as the deployment-cost comparator.

### 13. Stage 4 math and code matrix

#### 13.1 Eligibility and frozen parity

- Use architecture-matched 510m Stage 3 checkpoints trained on the same budgets, prompts and tokenizer. Match V_Stack, copy, router topology, training exposure and optimizer policy. Never turn a pretrained GQA checkpoint into a Hybrid by enabling uninitialized gates. Compare changes from each model's own held-out starting score as well as final levels. Mini is a plumbing fixture. An Arena run needs an explicit codec and output-mask port. Neither qualifies a 510m claim.
- Implement the common traced traversal and strict architecture metadata first. Use FP32 throughout Stage 4. A 24 GiB device passing an F16 pretraining run says little about FP32 replay with a frozen reference. Measure peak memory at the default cap using singleton replay and a 64-row response projection chunk. If necessary reduce projection chunks for all arms and qualify matched replay checkpointing. Do not silently downgrade precision. A capacity failure is a recorded result.
- Fix held-out traces at lengths 512, 1,024, 2,048 and 4,096 **response tokens**, including long `<think>` spans, far-back variable reuse, duplicate copy sources, tool-return distractors and near-tied rankings. Also exercise lengths 31, 32, 33 and BOS on both sides of WY boundaries, consecutive BOS and zero reset gradients. Use synthetic internal fixtures for BOS cases excluded from response support. Test both a fresh cache and a reused legal prefix. Reset cache when changing weights or precision.
- The collector checks `prompt_len + max_completion_tokens <= context`. A 4,096-token response with a nonempty prompt requires longer context, matching positional tables and requalified memory. At context 4,096 explicitly label a total-length test as such, or reduce the response cap by the prompt length. Do not claim 4,096 generated tokens from that run.
- Replay identical actions without learning. Compare FP32 sequential against sequential, prefix against WY, independent cached FP32 against WY, then the reduced-projection cache as a negative control only. Require zero ordered expert and semantic address mismatches, exact pass/halt/reset agreement, finite gradients, a matching support mask, and max valid action error strictly below 0.0001. At identical current/reference weights record full KL and investigate deviations from the same-path roundoff baseline. Use a deliberately changed rank, pass and logp at the tolerance boundary to prove each rejection path. No failing precision arm may update weights.

#### 13.2 Training cells

The proposed primary comparison uses **two task strata x four architectures x seeds 4829 and 9059**. Each cell begins from its own frozen Stage 3 baseline. Use separate math and code training/evaluation splits. Hold out long-gap and multi-hop subsets before tuning. Evaluate the same prompts with paired decoding seeds. Do not force identical generated actions across different policies except for the frozen numerical audits.

| Cell | Mixer and passes | Policy update | Purpose |
|---|---|---|---|
| G1 | All GQA, one | Standard posttrain | Production-style baseline |
| G2 | All GQA, two | Standard posttrain | Loop-only effect |
| H1 | Hybrid, one | Standard posttrain | Mixer-only effect at one pass |
| H2 | Hybrid, two | Standard posttrain | Primary G1 versus H2, matched G2 versus H2 |
| H2-F | H2 | Freeze both gates and decay bias | Isolate gate adaptation |
| H2-S | H2 | 0.25x gate LR | Retain slow adaptation |
| H2-K | H2-S | Add decay/write KL | Isolate gate trust region |
| H2-N | H2-K | Add state penalty | Separate state scale from retention |
| H2-D, H2-T | H2-N, separate cells | Damped or truncated temporal adjoints at chunk boundaries | Compare against full BPTT, then test pass damping separately |
| A, B | Qualified Lean checkpoints | Winning safe policy, own frozen reference | Confirm pruning does not conceal an RL regression |

1. **Data and rewards.** Pin prompt hashes, ordering, source and license, held-out exclusions, tokenizer and verifier versions using the [reference data protocol](../../../kora_510m_posttrain/README_POSTTRAIN.md). Rust's built-in `MathReward` uses `verify_math_answer` for strict terminal numeric answers. Use an identical verified numeric subset in both languages and exclude ambiguous gold.

   For code, wire `run_train_rlvr_with_reward` to an adapter keyed by immutable task ID. Current collection expects `answer` or `gold`, whereas Python code tasks carry an entry point, solution and tests. Map the ID to that manifest explicitly. Reuse [validate_task and code_grade](../../../kora_510m_posttrain/stage4_rlvr_drgrpo.py) with the [isolated verifier](../../../kora_510m_posttrain/verifier_sandbox.py). Require the reference to pass and the null stub to fail. Keep the reference 2.5 s per test and 8 s total limits. Use a qualified Linux sandbox with libseccomp2 for generated programs. Never execute candidate code in the trainer. If unavailable, block code scoring and report the gap. Separate verifier infrastructure failures from wrong answers.
2. **Primary settings.** Use the Rust group size 4, one prompt per attempt, singleton response replay, temperature 1, no speculative sampling, no top-k or top-p, cap 256, clip offsets 0.20 and 0.28, exact KL weight 0.02, peak LR 0.000003 and posttrain weight decay 0.01. Use the Rust cosine factor and freeze load-bias updates. Plan 200 successful updates per cell, matching the Python step default. The Rust limit `max(8*steps,steps+16)` allows 1,600 attempts. Report insufficient active groups as inconclusive. The Python defaults of eight samples, four prompts and microbatch two must be overridden for a matched implementation comparison.
3. **Collection and update.** Sample online from the current snapshot, compute binary rewards and log all attempts. Exclude constant groups completely from learning. Check every active response before accepting the accumulated group. Measure exact KL, mean and tail log-ratios, clip fraction, preclip norm, postclip norm, gate and per-pass gradients, state RMS, effective retention, route margins and post-update route drift on the same actions. Distinguish invalid arithmetic, pre-update mismatches, post-update changes and verifier timeouts. Stop immediately on a failed invariant. Requalify before resuming from the last intact state.
4. **Length stress.** Repeat the G2/H2 contrast and selected mitigation at 512, 1,024, 2,048 and, where qualified, 4,096 with matched prompt buckets and a fixed horizon within each cell. Keep shorter responses masked, log actual completion lengths and truncation rates. Repeat a fixed-collection second epoch only as a separate stress intervention with verified behavior provenance. The Rust single-update loop requires an explicit extension for this. Compare its ratio tails with epoch zero, never force a new policy to equal the old one.
5. **Endpoints.** Report held-out strict math accuracy, code pass@1, response and verified-success counts per wall hour, success per valid generated token, active-group fraction, response length, long-gap accuracy, peak memory and time spent in generation, verification, replay, KL, backward and update. Include queue waits and failed attempts in elapsed time. Evaluate before and after the same update count, then compare the latest complete updates at a common elapsed budget. Keep independent prompt-level paired intervals and per-seed effects. A decline in training reward from fewer easy prompts is not by itself a quality regression.
6. **Decision.** Require the frozen gate on every supported length, zero invalid commits and no hidden precision fallback. Compare `(H2-H1)-(G2-G1)` for the extra effect of looping under Hybrid. Compare each arm's change from its own pre-RLVR score on each task and long-gap slice. Require nonnegative paired effects on both seeds and a nonnegative lower 95% bound for a claim of no loss against matched GQA. If evidence is weak, mark it inconclusive. If parity is clean but long-gap quality drops, pursue the retrieval hypothesis and preserve a fully trained GQA control. If parity fails, fix the scorer or numeric path before interpreting rewards.

### 14. Release decision

The present evidence supports **testing** Lean-A first. It offers an identifiable deletion, a no-reinvestment control and an exact-budget replacement. Lean-B must demonstrate real skipped work after paying for diagonal decay, causal history and gate decisions. A fixed-token Loop2 win alone does not establish a fixed-time win. A small average KL alone does not establish behavior replay. Report both decisions separately and keep the faster qualified baseline whenever the proposed replacement fails either gate.
