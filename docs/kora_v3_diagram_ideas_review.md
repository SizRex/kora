# Kora v3 architecture review

**Keep 248M dense as the 1,000 CU default.** Choose 510M-A160M only after a win at equal billed time and native serving parity. Kora evidence comes from archives and local CPU tests. No live sessions were accessed. Review cost was 0 CU.

| Idea | Equal-CU upside | KV/latency impact | Risk | Verdict |
|---|---|---|---|---|
| Two-pass dense core for v3 | Saves stored weights, weak BPB case at matched work | 22 executions still need 22 histories | High | **KILL** |
| Optional second pass or looped experts | Possible reasoning gains on hard requests | Two-bank attention, state and routing changes | High | **DEFER** |
| Reuse LatinXOR slot IDs | Under 0.05% of v3 main matrix work | Zero KV saved, about 14 us/token in a CPU proxy | Lost specialization | **KILL** |
| CopyDoc query from one depth anchor | Plausible on locally copyable errors only | One scalar, no new KV | Unproven bottleneck | **DEFER** |
| Full stream concatenation or streamwise DepthRoute | No demonstrated marginal quality | Extra projections or depth reductions | Interference | **KILL** |
| ReLU2 and NorMuon + CWD (C5) | Best fast FFN and optimizer evidence | No extra inference state for C5 | Transfer to experts | **PROMOTE** |
| B3 gates, no skip bundle, partial RoPE, C5 | Plausible incremental gain, unmeasured stack | Same arena matrix and KV budgets | Interactions | **CHEAP-60M-TEST** |
| Tiled exact CopyDoc and BF16 KV parity | More headroom at 4K-8K | Lower scratch and storage | Numerical parity | **PROMOTE** |

## 1. B3 won as a package

B/C manifests match within each horizon on seed 4829, batch 12, tokenizer, corpus, document and schedule hashes, config, baseline optimizer and BF16 Flex. V9 added probes and step synchronization. Payloads differ (B `9094f9bc`, C256 `fea2573e`, C512 `be153540`). B summaries lack document rows for a cross-release interval. Deltas below are B3 minus C0, lower is better.

| Horizon | B3 / C0 Mix BPB | B3 minus C0 | Wiki | Wiki Repeat-Rare | Code | B3 / C0 steady K tok/s |
|---|---|---|---|---|---|---|
| 256 MiB | 1.057826 / 1.062934 | **-0.005108** | -0.002347 | -0.006537 | -0.001784 | 190.05 / 189.19 |
| 512 MiB | 0.995595 / 0.998822 | **-0.003226** | -0.005746 | -0.011905 | -0.001897 | 190.81 / 189.71 |

English and Cosmo account for 91% of the 256 MiB gap. Weighted contributions are -0.002838 English, -0.001824 Cosmo and -0.000446 code. Mix Repeat-Rare worsens 0.000351.

**Exact changes.** Both use mHC2, Canon, full RoPE, ReLU2 and 44 intercepts initialized to -2 for blending layer-zero values (V0). B3 scales each head before the output projection by `sigmoid(W_gate z)` from the filtered branch input. C0 exchanges `12*512*8 = 49,152` gate weights (98,304 FLOPs) for 48 extra L10 FFN units, widening 2,256 to 2,304. Its six mirrored two-stream skips and 44 token-dependent V0 slopes replace 56 pre-Canon gains. The new controls start at zero.

**CPU isolation.** All 236 corresponding equal-shape tensors matched bitwise. L10's up prefix matched but its down submatrix differed. On packed 2 x 31 FP32 inputs, B3's gate averaged 0.505. Bypassing it and substituting C0's L10 matrices reproduced initial hidden states, sorted slot sets, pointer alignments, gates and loss exactly. Common gradients differed by at most 9.4e-10. Every skip and slope received gradient. Thus the gate changes initial scale and the other controls can affect learning immediately.

**What the controls rule out.** On SwiGLU, removing the gate with width compensation gave B1-B0 = -0.000687 (95% document interval [-0.001505,+0.000153]). Adding skips and slopes gave B4-B0 = -0.003196, then +0.000323 at 512 MiB. The 256 MiB additive prediction misses C0 by `C0-B3-B1-B4+2*B0 = +0.008991`, including interactions and release effects. B3-B0 replicated at -0.00435 and -0.00235 across seeds. B5 beats B3 by 0.00225 at 512 MiB but runs 25.6% slower.

**Stronger evidence.** C2 partial RoPE scored 1.061926, a change of -0.001009 Mix, -0.011586 Wiki and -0.008914 Wiki Rare versus C0 at 256 MiB only. C4 NorMuon and C5 NorMuon+CWD scored 1.05270/1.05000 Mix at 256 and 0.98988/0.97997 at 512. C5-C4 improved from -0.002705 to -0.009913. At 512, C5-C0 was **-0.018854** [-0.019841,-0.017882], Wiki -0.019204, Wiki Rare -0.022032 and Code -0.015922 for 1.36% lower steady throughput. At 477.566 s C5 interpolates to 1.05005 at 88.04M targets versus T0's 1.05660 at 131.76M on eight prefixes/domain. C5 applies row EMA after polar5 and sign-masked decay to 60 trunk matrices. Combining it with B3 and C2 remains untested on real data.

## 2. Loop economics and stability

The diagram's 26 + 2 x 28 + 24 blocks use pass-specific gates and a joint softmax over 2,048 selected prefix positions and a 128-token local window. [Z.ai's comparison](https://z.ai/blog/glm-5.4) converted a pretrained model, spending about 10% more compute at equal parameters.

V5 ran `0..5 | twist | 5..0` with signed delta memory, independent reverse queries, a learned bridge, rank-16 adapters and forward-only KV. It saved 28% of weights (43.384M), halved main KV to 6 MiB (7.25 total) and still spent 117.627M main FLOPs versus V0's 119.900M. Mix regressed **+0.013376** [+0.012335,+0.014448] versus V0 and +0.012648 versus V4. That experiment confounds sharing with reverse order and KV reuse.

**Matched execution.** At d=768, GQA 12/4, one SwiGLU draft, convert trunk FFNs to 1.5x width ReLU2. Tie the middle eight in `3 + 8 + 8 + 3`, keep logical DepthRoute and three readers, add two scalar gates from d-wide reads. Count two FLOPs/MAC, square QK and AV, backward, draft and CE replays, excluding optimizer and pointwise work.

| Design | Stored M | Training G FLOPs/position at 2K / 4K / 8K | Scenario B positions at 2K / 4K / 8K |
|---|---:|---|---|
| Dense 22, FF 4,224 | 248.13 | 1.975 / 2.410 / 3.282 | 19.83 / 16.25 / 11.93 |
| Tied 14, 22 calls, FF 4,224 | 183.41 | 1.975 / 2.410 / 3.282 | 19.83 / 16.25 / 11.93 |
| Tied 14, 22 calls, FF 3,168 | 159.08 | 1.751 / 2.187 / 3.058 | 22.37 / 17.91 / 12.81 |
| Untied 22, FF 3,168 | 210.83 | 1.751 / 2.187 / 3.058 | 22.37 / 17.91 / 12.81 |
| MoE 14, active 159.29M | 509.65 | 1.291 / 1.575 / 2.145 | 23.86 / 19.55 / 14.36 |

**Budget scenarios.** Use 67 hours (827.45 CU), 92% duty and `131,498*1.50789/training_G` tok/s times 0.89 dense or 0.70 sparse. Constant efficiency across lengths is optimistic. At 4K the small loop needs 38.8% higher effective arithmetic throughput than MoE to tie its token rate. Its advantage over 248M in this calculation comes from width. Wide tying cuts persistent training state from 3.04 to 2.31 GiB and polar work from 3.108 to 1.978 T/update. At 131,072 positions/update this saves 0.00862 G/position, under 0.5% of 2K training work. Activations still span 22 calls.

[Iso-depth research](https://arxiv.org/abs/2604.21106) values two passes at 1.38 unique blocks, 1.57 with hyperconnections in that study. Revisit for constrained downloads, [reasoning](https://arxiv.org/abs/2502.17416) or [divergent expert routes](https://arxiv.org/abs/2605.09165). These results cannot forecast Kora BPB.

**State.** BF16 bytes/request are `4*T*((calls+1)*256+64)` including draft and pointer. At 4K/8K, dense and ordinary loops cost **93/186 MiB**, MoE **61/122**. A shared first-pass prefix plus eight 128-token KV rings costs **62/123**. Kora lacks the sparse position indexer. A dense prefix plus window still scans the prefix and adds 3.15M attention FLOPs/token. Validate one joint softmax, document cuts and rollback across both banks. Eight independent 2,048-entry int32 lists cost 64 KiB per query, up to 512 MiB if retained for all 8K queries. Tile prefill. Both loop policies require separate BOS-aware Canon rings and speculative staging per execution. FP32 rings cost `2*3*d*4` bytes per call, 396 KiB for 22 versus 252 KiB for 14.

Current Rust CPU and CUDA KV are FP32, doubling those BF16 figures. At 8K and batch 64, dense KV alone would occupy 23.25 GiB. CUDA expands packed weights to FP32 too. Versus 14 narrow calls, eight extra cold calls at 4K read 51.5 MB Q8 matrices plus 33.6 MB BF16 KV, 1.70 ms at 50 GB/s. The analogous FP32 path costs 273 us at 1 TB/s. These are illustrative bandwidth estimates. Reuse depends on cache residency. Both passes still execute serially.

**Stability is unproven.** For `y=x+b(x)(F(x)-x)`, `J=(1-b)I+b J_F+(F-x) grad(b)^T`. mHC2's frozen mixer has eigenvalues 1 and `2p-1`. Dynamic controls, writes up to 2 and branches escape that bound. Even constant b=0.25 with aligned gain 3 gives 2.25x over two passes. NorMuon and CWD constrain updates only. For research, damp both streams together per pass, start with zero weights and bias `-ln(3)`, backpropagate both passes, accumulate tied gradients once, clip at 1 and log RMS, clipping and saturation. A small gate still pays for F. Optional compute needs trained exits and a cache policy. Fix depth per request or rebuild missing pass-2 KV and Canon history before switching.

## 3. SharedSemBank reuse buys very little

V8, V9 Kora and Track B read at zero-based L3/6/9. T0 has none. V3 proposes L5/11/16 for 22 layers and L3/7/10 for 14. These are learned slots, distinct from GLM's past-token indices. The three readers share a four-head bank but have independent projections, temperatures, biases and gates. Biased marginals shortlist eight additive pairs. A centered cosine using 8+8 query components and `u[i XOR j]` selects four. Values use `i*N+j`. Read weights omit load bias. V1 LatinXOR improved Mix by 0.002586 over V0.

| Per reader, FLOPs/token | Query | Marginals | XOR cosine | Output + gate | All three readers |
|---|---:|---:|---:|---:|---:|
| Arena N=64, value=64 | 262,144 | 32,768 | 8,192 | 263,680 | 1,700,352 |
| v3 N=128, value=128 | 393,216 | 65,536 | 16,384 | 788,992 | 3,792,384 |

Reader/attention/FFN shares of main matrix FLOPs are 1.42/36.75/46.93% in B3, 0.55/50.26/41.46% dense and 0.92/53.26/32.95% sparse at 4K. Reusing IDs after dense scoring saves zero matrix FLOPs. Rescoring four fixed pairs costs `2*4*4*(32+32+16)=2,560` per follower. Two followers save 76,800 arena FLOPs (0.064%) or 158,720 v3 (0.023% dense, 0.038% sparse at 4K). With backward this is under 0.04% of v3 training matrices. Even sharing probabilities and deleting two queries saves just 950,272 v3 FLOPs. Followers lose independent retrieval and their load biases cease to select slots.

**CPU proxy.** Native `kora-rs` uses additive keys. I benchmarked a standalone Rust shortlist with its dot, normalization, softmax and BF16 projection kernels. One thread, AVX2/AVX-512, 512 synthetic inputs, three groups of nine hot trials. Median v3 us/reader were 4.00 query, 7.13 search, 8.81 output, 0.19 fixed-ID rescore. Removing the XOR bonus alone saved about 0.33 us/reader. Two reuses saved about 10 us/token arena or 13.9 v3, equivalent to **0.49% at 350 tok/s, 0.69% at 500**. This excludes value gathers, near-tie replay and threading. Profile replay frequency. CUDA needs 35.1 us/token saved for 2% at the older 569.5 tok/s Q4 reference. No native LatinXOR CUDA timing exists here.

## 4. CopyDoc and higher-return engineering

Before each block V9 reads `0.6*x0+0.4*x1`. DepthRoute uses RMS anchors at L0/3/6/9, a learned query per later layer and a null logit plus `log(K)`. Depth, Static and semantic corrections broadcast equally to both streams. The final normalized blend feeds the LM and one 64-wide CopyDoc. Query t scores key j-1 to copy observed j <= t within the document, excluding BOS and invalid history. One/two-token bonuses and Witness's shifted raw alignment refine scores. The gate uses h, value context, peak and Witness lift. ConfidenceGuard adds a learned multiple of `(clip(detach(log p_max),-12,0)+3)/3` from the base LM.

- Concatenated stream Q adds `64*d*(n-1)` weights, 49,152 or 147,456 at d=768 for two or four streams, twice that many FLOPs and no KV. Splitting all depth anchors with one shared query adds `4*d*(n-1)*sum_i(1+floor(i/stride))` FLOPs for i=1..L-1, or 218,112 for dense n=2. Neither ensures lexical specialization.
- A cheaper tap is `Q=Wq(h+tanh(g)*anchor)` from pre-L3 in the arena or pre-L4/L8 in v3. One zero-initialized scalar, 2d pointwise FLOPs plus tanh and no new KV. Leave K/V, gate, LM and draft unchanged. Keep the anchor call-local because near-tie replay can re-enter the trunk. My 24-token CPU fixture had exact zero-gate identity, nonzero gate gradient, no future or cross-BOS leakage and identical greedy IDs through three rejected BOS proposals at g=0.25. Maximum log-probability error versus full prefill was 1.91e-6 including BF16 KV.
- **Diagnose first.** Wiki Repeat-Rare counts earlier occurrences anywhere in a document. Evaluation resets every 1,024 positions. The 38,171 Wiki rare repeats in 62 documents at 512 MiB can include targets with no legal source. Split by eligibility and distance, then measure target copy mass, gate, mixed versus base BPB, exact identifier continuation and stale-copy rate. A tap can fix ranking only among visible sources.

**Long context.** One FP32 CopyDoc score plane costs 64/256 MiB per sequence at 4K/8K versus 1/2 MiB BF16 pointer KV. Tile queries with a differentiable preceding raw Witness row, absolute source offsets and backward recomputation. Check gradients and rollback. If KV still binds, 1,024-token local GQA except every fourth and final block gives 45/74 MiB dense and 31/52 MiB sparse with global pointer and draft. Validate real window kernels and long retrieval first. Partial RoPE saves no KV.

**Sparse qualification.** Track B's M0 matches B3 initialization and uses full RoPE and ordinary Muon. M1 routes to two of 12 experts at eight sites. V3 proposes two of 24 at twelve sites. Switching shared/routed SwiGLU 960/576 to ReLU2 1,440/864 preserves matrix counts but raises all-expert polar work from 8.376 to **9.620 T/update**, versus dense 3.108. At 131,072 positions/update that adds 73.4M versus 23.7M FLOPs/position. Require per-expert row state, zero dropped assignments, measured padding and at least 0.003 better Mix at equal CU with comparable Wiki/Code and native parity.

**MTP.** Keep one draft on the final blend. A second tied application uses the previous draft state and known embedding. At 4K/8K it adds 4/8 MiB KV and 12.2/10.1% dense or 18.1/15.0% sparse training work. Historical A4's 2.159 tokens/verification versus C5's 1.701 allows 26.9% extra cycle time to break even, 15.4% for a 10% speedup, assuming acceptance transfers. Verify on matched weights with three-row rollback.

## 5. One proposed G4 screen, no launch

Use one new payload with C5 optimization throughout. Predeclare D-A as primary. This four-arm path identifies conditional changes and leaves the gate-by-skip interaction unresolved.

| Arm | Exact delta from preceding arm | Contrast |
|---|---|---|
| A | Exact C5, full RoPE, C0 trunk | Matched control |
| B | Rotate only original pairs (j,j+32), j=0..15, in the trunk | B-A measures partial RoPE |
| C | Remove mirrored skips and token slopes, restore 56 gains, retain V0 intercepts | C-B measures the bundle removal |
| D | Restore B3 head gates, narrow L10 from 2,304 to 2,256 | D-C measures gates with their width payment |

I instantiated all four in memory. A and D matched C5 and B3 parameter initialization respectively. Each passed a synthetic CPU B=1, T=1,024 forward, backward and finite optimizer step at 60,310,672 parameters, 471,677,318 measured training matrix FLOPs/token and 13.25 MiB BF16 KV. This requires a new screen harness. The stock driver requires a full schedule.

Use the 256 MiB cache, seed 4829 and the same first 2,560 packed updates per arm, 12 x 1,024, BF16 Flex, CE tile 1,024, matched RNG, AdamW 0.0004, Muon 0.02, clip 1, 77-step warmup and cosine to 10%. Retain draft weight 0.30, base anchor 0.08 and z-loss 1e-4. Record valid tokens separately. Probe every 128 steps and score full Mix/Wiki/Code/rare once per arm. Skip downstream suites and plots.

**Hard cap 1,440 billed seconds = 4.94 CU at 12.35 CU/h.** At 160K positions/s allow 786.4 s for 125,829,120 positions, 4 x 95 s for startup/compile and 240 s shared for data, probes, scoring and export. Total 1,406.4 s. Archived C0/C2 startup overhead was roughly 74-75 s each. Stop at the cap and flag any missing endpoint. Interpolate probes at the latest common second. Report the preceding observations, setup and steady rates separately. Advance D only if D-A Mix <= -0.0015 with a negative upper 95% bound (5,000 paired, domain-stratified document draws), the equal-time direction agrees, speed is >=95% of A and Wiki/Code regressions are <=0.001. This is a screen. A second seed and longer horizon are needed before attributing a durable win.

*Evidence.* Local `RESEARCH_LOG.md`, B/C benchmark manifests, summaries and bootstrap files, `v6_models`, `v8/v9_models`, `frontier`, `core`, `semantic`, `cache`, `optim`, `costs`, `v9_data.repeats`, `v9_eval.score_documents`, Track B `v10_optim`, Rust `memory.rs`, `math.rs`, `cache.rs`, `cuda.rs` and `kora_cuda.cu`. Production assumptions follow the [blueprint](kora_v23_and_v3_blueprint.md) sections 9-11.
