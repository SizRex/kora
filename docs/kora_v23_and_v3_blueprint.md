# Kora v2.3 and v3 engineering blueprint

**Decision record | Step 12 | 24 December 2026 | Local CPU research, 0 CU**

## Decision in brief

1. **Run six dense, paired models.** Freeze the qualified v2.2 winner as C0. Test a learned attention sink, two alternative position policies, a context-matching Engram gate and row-normalized Muon independently. Keep the existing one-step draft throughout. The most attractive systems bets are C2 and C5. C4 directly targets a weakness visible in the archived Wiki data.
2. **Reserve a separate track for sparse FFNs.** A realizable 12-expert model matches the full 119,924,866 active matrix-plus-Canon FLOPs/token and 13.25 MiB KV, with 107,496,592 total parameters. A second control holds total parameters at 60,310,672 and spends less compute. Comparing both is essential.
3. **Plan v3 around a 248.13M dense model, Q8 first.** Budget about 19.8B training positions in 67 billed pretraining hours. A 350.40M alternative budgets 14.8B. A 509.65M sparse alternative budgets 23.9B under explicit performance assumptions. Promote sparse only after it wins on quality per billed hour, fits the serving envelope and passes native parity. Treat 30B to 40B dense tokens as a stretch requiring new measurements.
4. **Build KORA2 support before committing the run.** Prove the selected block on CPU, CUDA and streaming with small checkpoints. Keep k=1 as the production fallback. A second tied draft is a separately priced serving experiment.

The B-series winner is deliberately unassigned. No live session was queried or changed, no training or corpus fetch was performed, and no v2.3 package was built. All new measurements below are local CPU tests or calculations from completed archives. No exact Blackwell MoE training rate or end-to-end KORA2 inference rate exists in this evidence.

[Contender matrix](#2-step-12-contender-matrix) | [Sink tests](#3-c1-learned-sink-attention) | [Positions](#4-c2-and-c3-position-policies) | [Engram](#5-c4-context-matching-static-engram) | [Optimizer](#6-c5-and-optimizer-follow-ups) | [MoE](#7-kora-moe-in-track-b) | [Promotion](#8-promotion-remaining-cu-and-the-short-list) | [v3 sizing](#9-kora-v3-production-design) | [Quantization and MTP](#10-quantization-and-speculative-decoding) | [KORA2](#11-kora2-roadmap-for-kora-rs)

## 1. What the completed runs establish

Lower bits per byte (BPB) are better. Mix is 45% English, 30% Cosmo and 25% code. Wiki is a separate distribution. The 256 and 512 MiB runs used 65,830,590 and 131,761,154 training tokens per model. The same-seed comparisons matter more than absolute scores across runs.

| 512 MiB model | Mix | Wiki | Code | Mix Repeat-Rare | Wiki Repeat-Rare | Steady K tok/s |
|---|---:|---:|---:|---:|---:|---:|
| A0 LatinXOR | 1.00568 | 1.45857 | 0.73956 | 0.71234 | 1.21600 | 243.2 |
| A3 mHC2 | 1.00105 | 1.46454 | 0.73482 | 0.70631 | 1.22810 | 206.8 |
| A5 mHC2 + Canon + attention gate | 0.99806 | 1.45530 | 0.72822 | 0.70450 | 1.22475 | 187.8 |

- A5 minus A3 is -0.002997 Mix, paired 95% interval [-0.003876, -0.002149]. Wiki improves by 0.009236 and Code by 0.006594. The two additions together reversed the aggregate Wiki regression. Which addition helped, and whether the effect was regularization, remain open.
- **Wiki Repeat-Rare remains worse than A0.** A5 minus A0 is +0.008747, interval [+0.005394, +0.011860], across 38,171 eligible targets in 62 documents. A5 improved this slice relative to A3 by 0.003352. Track it separately. The improvement in the weighted rare score would hide this result.
- At 256 MiB, the excess over additive single-axis effects is `A5 - A3 - A1 - A2 + 2*A0 = -0.005634` Mix. I independently resampled the archived per-document rows 5,000 times, reproduced the 15 published pairwise BPB intervals, and obtained [-0.007407, -0.003964] for that contrast. It includes all pair interactions and the three-way interaction. Isolating the latter requires the missing two-factor cells. The 512 MiB run supports the joint A5 improvement but lacks A1 and A2.
- A5 runs 22.8% slower than A0 at 512 MiB despite the near-identical nominal work. PIQA 55.11% to 55.55% and LAMBADA 17.56% to 17.89% are descriptive. Neither a document interval nor one seed establishes downstream reliability.

Evidence comes from the [256 MiB results](../kora_v21/run_arena_v7_256/unpacked/results.json), [512 MiB results](../kora_v21/run_arena_v7_512_top3/extracted/results.json), [paired bootstrap](../kora_v21/run_arena_v7_512_top3/extracted/bootstrap.json) and [G4 manifest](../kora_v21/run_arena_v7_512_top3/extracted/manifest.json). The reported v2 LatinXOR gain over V0 was -0.00259 Mix and -0.00578 Wiki for 4,096 extra parameters. Keep LatinXOR fixed.

## 2. Step 12 contender matrix

**Freeze C0 first.** Use the actual promoted B0 through B5 checkpoint recipe, including widths, stream count, skips, gates and folded gains. If v2.2 produces no reproducible improvement over B0, keep B0. If the leading variant has a Wiki reversal, confirm at 512 MiB before freezing. Compare freshly initialized models from the same seed. A trained B checkpoint may serve as a parity fixture, never as the starting weights of just one arm.

All layer numbers are zero-based. Every row below inherits C0 and makes only the named change. Signs describe candidate minus C0. Thresholds are proposed decisions, not observed effects.

| ID | Change in the main trunk | Exact payment | Falsifiable primary expectation |
|---|---|---|---|
| C0 | Frozen v2.2 winner | None | Match the B reference state, forward, gradients and optimizer groups before training. |
| C1 | One learned zero-value sink per query head in all 12 blocks | +96 scalars, -96 redundant pre-Canon gains | Lower Mix by at least 0.0015. Reject a benefit confined to the first few tokens after BOS or lost at 512 MiB. |
| C2 | Partial RoPE in every layer, 16 of 32 original pairs | No tensors change size | Improve Wiki by 0.002 or more with Mix within +0.0005 or better. Check long-distance repeats and local code. |
| C3 | Full RoPE except NoPE at L3, L7, L11 | No tensors change size | Recover at least 0.003 Wiki Repeat-Rare with Mix within +0.0005. Compare directly with C2. |
| C4 | Context-matching Static Engram at L1 and L10 | Reuse both value projections and both 641-parameter gates | Improve Mix Repeat-Rare by 0.003 or Wiki Repeat-Rare by 0.004 without a Code regression above 0.001. |
| C5 | NorMuon with baseline update magnitude on the 60 trunk matrices | Optimizer state only | Lower Mix by 0.0015 or reach the same validation BPB in at least 5% less billed time. Require stable early steps. |

A pure optimizer arm identifies row normalization. Put Cautious Weight Decay (CWD) alone and NorMuon plus CWD in a follow-up 2 x 2 comparison with C0 and C5. If C1 fails the CUDA gradient preflight **before any scoring**, substitute CWD alone using a distinct name and a new manifest. Never silently turn off the sink. Save the two best complementary changes for a fresh factorial confirmation. Keep C2 and C3 mutually exclusive in that round.

### 2.1 Contract and cost audit

The local [model](../kora_v22/v8_models.py), [core](../kora_v22/v8_core.py), [frontier blocks](../kora_v22/v8_frontier.py), [optimizer](../kora_v22/v8_optim.py), [cost formula](../kora_v22/v8_costs.py) and [native counts](../kora_v22/costs.csv) agree on the following contract. Keep `d=512, Hq=8, Hkv=4, head=64, T=1024, theta=50000, V=16384`. BOS is an extra input row, excluded from the tied output head.

| Per model, all C rows | Exact value |
|---|---:|
| Main / tied MTP / total trainable parameters | 56,637,968 / 3,672,704 / 60,310,672 |
| Main matrix / four-tap Canon equivalent / sum per token | 119,826,562 / 98,304 / 119,924,866 |
| Draft matrix / training forward including draft per token | 26,214,400 / 146,040,962 |
| Forward + backward + both CE replays, matrix FLOPs/token | 471,677,318 |
| Main / pointer / one draft BF16 KV at batch one | 12 / 0.25 / 1 MiB |
| Total BF16 KV | 13,893,632 bytes = 13.25 MiB |
| FP32 Canon history outside KV | 147,456 bytes = 144 KiB |

Two FLOPs per MAC, dense square QK and AV, as in v8. For one block, matrix MACs are `2*d^2 + 2*d*Hkv*head + a*d*w + 2*T*d`, with `a=3` for SwiGLU or `2` for squared ReLU. Add the actual HC and output projections, tied head, reader, memory, pointer and depth products from `analytical`. The draft stays plain SwiGLU with width 1,536. Total training matrix work is `3*(119826562 + 26214400) + 2*(2*d*V)`. Canon costs `2*12*2*d*4`. KV bytes are `4*T*((12+1)*Hkv*head + 64)`.

Keep the exact baseline width vector. B0/B4 use eight 1,536 then four 1,504. B1 restores L10 to 1,536. B2 uses ten 1,472 then two 1,440. B3 uses eight 2,304 then four 2,256. B5 uses ten 2,208 then two 2,160. C1 adds eight folded channels to the existing count in each layer. I instantiated all six on the meta device and checked totals, analytical work and the no-decay assignment of the new sinks. Folded totals become 96 for B0 through B3, 152 for B4 and 164 for B5. Extend the v8 assertion to `folded = skip_gates + value_slopes + sink_count`.

Equal nominal work excludes elementwise arithmetic, normalization, selection, padding, the optimizer and actual hardware utilization. Report those separately. Re-run the release counter at B=1, T=1024 with math attention and real backward after implementation. For C1 use the matrix-preserving dense factorization. The explicit extra column is only a numerical oracle. Keep the stream snapshot, IDs, pointer alignment, staged cache state, activation scratch and CUDA workspace outside the KV line.

## 3. C1 learned sink attention

### 3.1 Equation and placement

For legal real-key scores `z_j`, let `L = log(sum_j exp(z_j))` and `A = sum_j softmax(z)_j v_j`. Adding one scalar logit `s_h` with a zero value gives exactly

```text
Y = sum_j exp(z_j) v_j / (exp(s_h) + sum_j exp(z_j))
  = sigmoid(L - s_h) A
dY/ds_h = -alpha (1 - alpha) A
dY/dz_j = alpha p_j (v_j - Y)          where p_j = softmax(z)_j
```

This is a head-specific learned abstention probability. It creates no key, position or persistent cache entry. The denominator depends on both key content and the number of legal keys. With equal zero scores and `s=0`, the real attention mass is `n/(n+1)`. Initialize the FP32 sink vector to zero, measure mass by prefix length, and retain any existing query-conditioned output gate. Its multiplier is independent of the key partition function. Use the same query head order as the existing GQA output. The [gpt-oss reference](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py) gives an explicit sink construction.

In `Block.attention`, leave QK RMSNorm, position policy, value mixing and cache storage unchanged. Put the attenuation on `[B,Hq,T,Dh]` before transpose, the optional `FrontierBlock.output_gate` and `out`. Do not touch the plain draft block. Keep `FlexDocuments` responsible for packed-document masks. Give it a static sink path with an LSE output. Construct the mask closure outside Dynamo exactly as in `flex_builder`.

```python
# Local 2.8 path. Use contiguous Q/K/V on CPU as in FlexDocuments.
a, L = flex_attention(q, k, v, block_mask=block, enable_gqa=True, return_lse=True)
alpha = torch.sigmoid(L.float() - sink.float()[None, :, None])
a = (a.float() * alpha[..., None]).to(a.dtype)
```

The public 2.8 API returns natural-log LSE. Its wrapper converts an internal base-two value. Do not multiply by `ln(2)` again. Backpropagate through **both** outputs. Each FP32 `[12,8,1024]` tensor is 384 KiB per layer. Attention backward may already save LSE. A saved alpha across all 12 layers costs another 4.5 MiB before fusion effects. No claim of zero latency follows from zero extra KV. See [PyTorch 2.8 API](https://docs.pytorch.org/docs/2.8/nn.attention.flex_attention.html) and [versioned wrapper](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/attention/flex_attention.py).

**Parameter payment.** Keep `sink` rank one, in AdamW no-decay. A per-channel gain feeding only Canon commutes with its four taps. When importing a non-unit gain, multiply all four taps for that channel by the old gain before fixing the gain to one. Fold the next eight available tail channels in `pre`. Never fold QK gains. At initialization the reparameterized Canon is equal to roundoff, while its optimization geometry changes. Include a folded-only shadow check with sink bypassed if C1 is a narrow winner.

### 3.2 Results on the actual local CPU wheel

Python 3.12.0, `python`, PyTorch `2.8.0+cpu`, five threads, fullgraph, static shapes, MSVC for native Inductor. CPU tensors only. The reference explicitly appended a sink logit, applied FP64 softmax and excluded the final zero-value column. Gradients used the same random upstream tensor. The tested loss depended only on Y. Generated Q/K/V were originally sequence-major, with K/V from an unbound combined projection. The tested attenuation was evaluated in FP32 before an optional final BF16 cast.

| B=2, T=137, Hq/Hkv=8/4, Dh=64, two packed masks | Max abs Y | Max abs L | Max abs dQ | Max abs dK | Max abs dV | Max abs dSink |
|---|---:|---:|---:|---:|---:|---:|
| FP32 Flex public call and fullgraph `aot_eager` | 8.40e-7 | 1.11e-6 | 1.39e-6 | 1.44e-6 | 2.41e-6 | 3.86e-6 |
| BF16 Flex fullgraph `aot_eager` vs same rounded inputs in FP64 | 0.01115 | 0.00846 | 0.01936 | 0.02345 | 0.02890 | 0.04919 |
| FP32 dense factorization, native CPU Inductor | 8.40e-7 | 1.11e-6 | 9.03e-7 | 1.34e-6 | 2.19e-6 | 3.51e-6 |
| Native CPU Inductor Flex with LSE | unsupported | unsupported | unsupported | unsupported | unsupported | unsupported |

Seed 4966, random normal Q/K/V and upstream derivative, sink logits linearly spaced from -1 to 4. The first mask has cuts at positions 134 and 136 with an additional cut at 8 in row two. The second uses document IDs `floor((t + row_offset)/35)` with offsets 0 and 2. Worst BF16 relative L2 over all six comparisons was 0.00507 or less. That is numerical agreement within dtype error. Exact algebra does not imply bitwise equality.

- **Negative control.** Detaching L kept the forward output but introduced 14.6% to 16.9% relative L2 error in dQ or dK, rounded. An output-only or finiteness-only test would miss it.
- **Integration.** Fullgraph AOTAutograd through the project's nested `FlexDocuments.run` and `masks` at T=145 with changing BOS layouts reached max absolute error below 2.39e-6 across outputs and gradients, including the combined KV producer. A fully masked synthetic row gave L=-infinity, output zero and zero gradients in the public Flex path.
- **Native limitation.** 2.8 CPU Inductor raised `NotImplementedError: torch.compile on CPU only supports inference and return_lse is not supported yet` during lowering. Native no-LSE inference at T=128 passed within 1.20e-6. Compiled dense FP32 forward and backward passed. This is a backend boundary confirmed in the [2.8 CPU lowering](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/_inductor/kernel/flex_attention.py#L966-L969).
- **Cached evaluation.** SDPA alone does not return LSE. For a memory-safe decode use the usual running maximum and denominator initialized to `m=s_h, denom=1, numerator=0`. For CPU reference use `m=max(s_h,max z)`, `u=exp(z-m)`, `Y=(u @ V)/(sum(u)+exp(s_h-m))`. This also handles empty rows. The stable formula and dense LSE factorization on valid rows differed from the explicit FP64 oracle by less than 6.04e-7 for key lengths 17 and 129, query widths 1, 3 and full, and sink range [-9,9]. Use the existing absolute cache cuts for rectangular attention. Never apply an upper-left causal triangle to a suffix query.

The completed Blackwell manifest records **2.14.1+cu130**, while the local wheel is 2.8 CPU. Select the API once before graph capture. The [2.14 documentation](https://docs.pytorch.org/docs/2.14/nn.attention.flex_attention.html) prefers `return_aux=AuxRequest(lse=True)` and `aux.lse`. The legacy flag is deprecated in that version. Verify the actual installed build. Require BF16 forward and all four gradients at uneven lengths and T=1024, two changing masks, scale and log-base checks, fullgraph, finite gradients and a nonzero sink gradient. Use the measured CPU relative errors to set a provisional 2% BF16 relative L2 bound on nondegenerate tensors. Test both packed and single-document scoring. The existing `configure_attention` only checks ordinary attention. Its success cannot certify C1.

## 4. C2 and C3 position policies

Preserve the existing order `linear -> per-head RMSNorm over all 64 channels -> position transform -> scale 1/sqrt(64)`. Do this for Q and K alone. K enters the cache in its final representation. Do not renormalize either half, change GQA grouping, rotate V, or change the full-RoPE draft. Reuse BOS-relative `rel` for full windows, packed documents, partial prefill, speculative verification and rollback.

| Policy | Exact implementation | Main risk and discriminating diagnostic |
|---|---|---|
| C2 partial RoPE | For pair `j=0..15` rotate channels `(j,j+32)` by `rel*50000^(-2*j/64)`. Pairs 16..31 stay at identity. Keep the original frequencies. | A content channel in every head can help repeated names but lose distance cues. Compare identifier continuation, bracket/indentation BPB and repeat distance. |
| C3 interleaved NoPE | Skip the rotation only when `i % 4 == 3`. All other layers retain the full original frequency grid and attention span. | Entire heads can retrieve unrotated content, with weaker explicit ordering in three blocks. L3 coincides with a semantic reader. Inspect its slot churn and the final L11 pointer input. |

`Block.rotate` splits the last dimension into two halves. Rotating a contiguous first 32 channels would re-pair dimensions and change two variables at once. A parity implementation can pad the last 16 cosine entries with ones and sine entries with zeros. Slice out the unchanged lanes for an optimized kernel. Skipping arithmetic can save 13,824 or 6,912 scalar operations/token respectively under a six-operation complex rotation count. Identity padding alone saves no work. Both policies use the same matrix FLOPs and KV as C0. Background comes from [Barbero et al. on low-frequency truncation](https://arxiv.org/abs/2410.06205) and [the Llama 4 NoPE schedule](https://huggingface.co/blog/llama4-release). No change to attention windows is proposed.

CopyDoc has its own 64-wide Q/K normalization, shifted key, one- and two-token match bonuses, Witness alignment and detached ConfidenceGuard. It sees the final hidden state, with no direct RoPE. Keep those rules and the BOS source exclusions unchanged. Measure mixed and base-only BPB, copy mass on target, gate when a legal source exists versus when it does not, and correctness on corrected facts. Bucket repeats by nearest same-document source at 1-16, 17-64, 65-256 and 257-1023 tokens. Report byte counts and rare counts. Better Wiki aggregate BPB alone cannot establish extrapolation beyond 1,024.

**Local checks.** FP32 B=2, T=19, d=512, Hq/Hkv=8/4. The identity-padded and split-pair implementations agreed exactly, maximum norm drift 9.54e-7. The three policies with packed math attention matched eager forward and gradients under fullgraph AOTAutograd. CPU Inductor max error was 7.16e-6. Altered earlier documents and future tokens had zero effect in the protected interval. The real CopyDoc produced zero attention outside the legal mask and zero BOS mixture weight. These are isolated functional tests, not perplexity evidence.

## 5. C4 context-matching Static Engram

**What is already present.** `history_ids` distinguishes missing history from BOS. `Static.forward` uses salts 7639 and 9157 for a bigram and trigram table, each 65,536 x 64. One 128-wide lookup vector `e` is reused at L1 and L10. Training drops the memory for a whole batch row with probability 0.15 using one shared draw. In `Model.features`, read the streams, apply DepthRoute, inject Static, then apply any semantic reader and broadcast the correction to all streams before the HC block. The independent semantic readers at L3/L6/L9 use the shared LatinXOR bank. Preserve this order.

Each site currently computes `h + sigmoid(Linear([h,e])) * Wv(e)`. The scalar gate already sees context, but its logit is additive in hidden state and memory. It lacks an explicit compatibility term. [DeepSeek Engram, section 2.3](https://arxiv.org/abs/2601.07372) motivates normalized matching with separate keys and values. C4 uses a deliberately smaller tied-key version.

```python
v = out_i(e)                                      # one 128 -> 512 projection
q = F.rms_norm(h.float(), (512,), eps=1e-5)
k = F.rms_norm(v.float(), (512,), eps=1e-5)       # Wk tied to Wv
match = (q * k) * (512 ** -0.5)
features = torch.cat((match, e.float()), dim=-1)
g = torch.sigmoid(F.linear(features, gate_i.weight.float(), gate_i.bias.float()))
result = h + g * v
```

Evaluate the gate logit in FP32 with autocast disabled. Leave the existing value projection on its normal precision path. Initialize the first 512 gate coefficients to one, preserve the paired 128 memory coefficients and bias -2. This gives a learned diagonal compatibility plus a memory prior. Dividing by `sqrt(d)` avoids early sigmoid saturation from an unscaled sum. Use no new RMSNorm gains. Do not initialize the value projection to zero. A dropped memory yields exactly the identity even with nonzero gate bias.

- Per site both paths have `128*512 + 640 + 1 = 66,177` parameters and `2*(128*512+640) = 132,352` matrix FLOPs/token. Both sites together use 132,354 parameters outside the shared 8,388,608 lookup values. The extra reductions and elementwise multiplies are real. No new history is needed.
- Log mean gate, saturation, gradient norms of both tables and projections, held-out collision counts, and repeat-versus-first-mention BPB. For collision diagnostics compare distinct exact n-grams mapped to each slot on an identical held-out stream. Report ambiguous and unambiguous groups separately.
- A separate full key projection would add 131,072 parameters and 262,144 matrix FLOPs/token across the sites if the same gates were retained. If tying proves restrictive, an independent rank-24 key costs `2*24*(128+512)=30,720` parameters. Pay with 20 total SwiGLU units or 30 ReLU2 units across the two sites. Benchmark the resulting narrower GEMMs separately.
- Defer a second short convolution. The main model already pays for 24 four-tap Canon filters. A dedicated four-tap filter at each injection would add 4,096 taps, 8,192 MAC-equivalent FLOPs/token and another transaction-aware ring. The existing two- and three-gram tables already supply two granularities. A future fourth order would need new history, hash and collision controls. Do not bundle these changes with the gate.

**Local checks.** The actual `Static` module with small 64-row tables, d=512 and B=2, T=19 was compared with the tied implementation. `FlopCounterMode` counted 132,352 matrix FLOPs/token/site for each. The new path matched its eager oracle under fullgraph AOTAutograd. CPU Inductor's largest forward or gradient difference was 7.16e-7. In a separate BF16 autocast probe with the gate in FP32, both the tied gate and the rank-24 alternative left a dropped row unchanged and gave finite gradients. Their worst eager versus AOTAutograd absolute differences across outputs and gradients were 0.00196 and 0.00062 respectively. The counter measured 163,072 matrix FLOPs per site for the rank-24 variant before FFN compensation. Folding a non-unit 14-channel tail into Canon changed its FP32 output by at most 2.39e-7.

## 6. C5 and optimizer follow-ups

### 6.1 Preserve the existing optimizer before changing its geometry

The [v8 optimizer](../kora_v22/v8_optim.py) matches exactly `layers.<i>.(q|kv|out|up|down).weight` for Muon. Shape buckets stack these 60 matrices. HC projections, output gates, Canon, the draft and the remaining modules currently stay on AdamW. Static and semantic values use 5x LR, keys including `u` use 2x, embedding and rank-one controls have no decay. Global clipping at 1 precedes the step. The [pilot](../kora_v22/pilot_v8_kora_v22.py) compiles the training graph separately from the optimizer, steps Muon then AdamW and commits reader loads once.

Keep the one-based warmup, cosine floor 0.10, AdamW peak 4e-4 and betas (0.9,0.95), Muon peak `0.02*sqrt(max(1,rows/cols))`, momentum 0.95 and decay 0.03. Do not change the first spectral bound, three fast iterations or final two energy-adaptive quintics of `polar5`. Use its short-side transpose internally and restore the physical `[out,in]` orientation before row statistics. Treat packed K/V and SwiGLU gate/value as their actual concatenated rows.

[More detail on NorMuon](https://arxiv.org/abs/2510.05491) explains the row second moment. The published step uses its own target RMS. **C5 instead preserves each existing Kora polar update's Frobenius norm.** This isolates the redistribution of row magnitudes while retaining the current LR calibration. Use FP32 for the row EMA and scale. This is a Kora adaptation.

```python
# Stack per shape. Reductions never mix matrices or experts.
m.lerp_(grad, 0.05)
u = polar5(grad.lerp(m, 0.95)).float()           # [N, rows, cols]
e = u.square().mean(-1, keepdim=True)
state.lerp_(e, 0.05)                              # zero-initialized [N, rows, 1]
a = 1.0 / (state.sqrt() + 1e-8)
ratio = (e.sum(-2, True) / (e * a.square()).sum(-2, True).clamp_min(1e-30)).sqrt()
direction = u * (ratio * a)
# C5 uses ordinary v8 decay with this direction.
```

The ratio follows from `||u||_F^2 = cols * sum(e)`. A zero matrix stays zero. A shared bias-correction scalar cancels in the ratio away from epsilon. Save each row state by parameter so skipped gradients or bucket changes cannot shift state ownership. Keep the existing step counters, scheduled multiplier and FP32 master parameters. Check that the normalizer never runs on [cols,rows] merely because `polar5` transposed a tall input.

### 6.2 CWD as a clean follow-up

With `direction` defined as the **positive quantity being subtracted**, use the pre-step weight in the sign test. For a CWD-only arm substitute the unmodified `u`. Leave AdamW unchanged.

```python
decay_source = torch.where(weight * direction > 0, weight, 0.0)
weight.add_(decay_source, alpha=-lr * wd)
weight.add_(direction, alpha=-lr)
```

This applies zero decay when the signs disagree or a coordinate is zero. It never suppresses a gradient. Do not test `-lr*direction`, do not apply ordinary decay as well, and do not estimate AdamW's update signs from raw gradients. Monitor actual decay mass, aligned fraction, weight norms and activation outliers because effective shrinkage can fall. See [Cautious Weight Decay](https://arxiv.org/abs/2510.12402).

### 6.3 Exact optimizer accounting

Let `P` be all Muon elements, `R` their total output rows and `m<=n` the sorted dimensions of each matrix. Baseline optimizer matrix FLOPs/step are `sum 5*(4*m*m*n + 2*m^3)`. No extra GEMM is needed. The following counts are arithmetic under a stated convention, not a count of physical GPU instructions.

| Base | P | R | FP32 row bytes | Existing NS FLOPs/update | C5 extra arithmetic/update | C5 + CWD extra |
|---|---:|---:|---:|---:|---:|---:|
| B0/B4 | 37,552,128 | 61,184 | 244,736 | 465,064,427,520 | 113,329,408 | 188,433,664 |
| B1 | 37,601,280 | 61,248 | 244,992 | 465,567,744,000 | 113,477,568 | 188,680,128 |
| B2 | 36,470,784 | 59,776 | 239,104 | 453,991,464,960 | 110,069,888 | 183,011,456 |
| B3 | 37,552,128 | 52,032 | 208,128 | 465,064,427,520 | 113,228,736 | 188,332,992 |
| B5 | 36,470,784 | 50,976 | 203,904 | 453,991,464,960 | 109,973,088 | 182,914,656 |

Count an add, multiply, division or square root as one, lerp as three, and a reduction over n as n-1 additions. C5 costs `3P+11R` using the row-energy identity above, plus one clamp per matrix. CWD adds `2P` net arithmetic versus the original decoupled scaling, plus P comparisons and selects. On a full 12,288-position step, B0 amortizes to 37,847,040 NS matrix FLOPs and about 15,335 extra scalar operations per position with both changes. Account for final-step padding separately. Inference parameters, tokens and KV are unchanged.

The persistent delta is 199.1 to 239.3 KiB. Temporary tensors can dominate it. One full extra FP32 B0 matrix set costs 143.25 MiB, and the eight equal up matrices alone cost 48 MiB. Process one bucket at a time, reuse the update after reducing its energy, avoid stacking all weights to construct a mask, and profile optimizer time and peak allocated/reserved memory independently. Per-matrix relative norm equality does not preserve exact orthogonality. Monitor min/median/max row RMS, `||lr*direction||/||weight||`, rare large row multipliers, logit maxima, clipping and loss spikes. Abort for non-finite updates, diagnose sustained >2x baseline update-to-weight ratios before scaling.

**CPU evidence.** The actual adaptive `polar5` ran in FP32 and BF16 with three-matrix buckets at 48x16, 16x48 and 16x16, including zeros and tiny gradients. Seven successive steps per shape matched a double-precision rescaling oracle. Maximum absolute Frobenius drift was 7.16e-7. The post-polar transformation and CWD passed fullgraph AOTAutograd and native CPU Inductor. Six signed/zero cases selected exactly the intended decay coordinates. The entire hybrid optimizer was not compiled.

**Later only.** Moving the five draft-block matrices to Muon adds 38,923,141,120 NS FLOPs/step, saving one FP32 moment on 3,145,728 weights (12 MiB). Including `mtp.fuse` gives 45,634,027,520 and 14 MiB saved. I exercised both groups on a d=32 synthetic draft. The v8 Muon optimizer completed two updates, reloaded its state and advanced every selected tensor to step three. Exclude the tied head. This change affects proposal learning and the trunk gradient, so defer until the verifier is timed. A last-10%-of-training EMA or checkpoint SWA can be scored offline against the same validation split. An FP32 shadow of a single arena model costs 230.07 MiB. Average parameters once per optimizer update, keep the calibrated final routing buffers, and recheck slot usage. The 2.8 `AveragedModel` and `get_ema_multi_avg_fn` smoke test on weights 0,1,2 yielded 0.0299 at decay 0.99 and SWA 1.0. No extra inference state is needed.

## 7. Kora-MoE in Track B

### 7.1 Three controls with exact budgets

Use the same C0 decoder, memory and draft. Replace only FFNs at L2 through L9, J=8 sites. Use one always-active shared expert of width `s_l`, E=12 routed experts of equal width r, k=2 distinct selections per token and a bias-free d-to-E router. Keep the FFN type of C0. Dense width at layer l is `w_l`. The learned-width multiplier a is 3 or 2 as in Section 2.

```text
P_dense_l   = d*a*w_l
P_active_l  = d*(a*(s_l + k*r) + E)
P_total_l   = d*(a*(s_l + E*r) + E)
delta_route = J*E/a = 32 SwiGLU or 48 ReLU2 units, paid once at L9
```

Pay all eight router projections at one layer to retain useful widths. Define `q_l = delta_route` at L9 and zero elsewhere. The equality is across the model. Bias-balancing vectors are buffers, with no trainable router bias.

| Control | r, SwiGLU / ReLU2 | Shared width | Total params | Route-adjusted active params | Main matrix + Canon FLOPs | BF16 KV |
|---|---:|---|---:|---:|---:|---:|
| M0 dense | - | Original FFNs | 60,310,672 | 60,310,672 | 119,924,866 | 13.25 MiB |
| M1 equal active work | 384 / 576 | `w_l - k*r - q_l` | 107,496,592 | 60,310,672 | 119,924,866 | 13.25 MiB |
| M2 equal total params | 96 / 144 | `w_l - E*r - q_l` | 60,310,672 | 48,514,192 | 96,331,906 | 13.25 MiB |

For B0, M1 shared widths at L2..L9 are 768 x 6, 736, 704. M2 uses 384 x 6, 352, 320. I checked positivity and both identities against each of the six width schedules. The extra inactive capacity of M1 is `8*10*3*512*384 = 47,185,920` parameters. M2 saves 11,796,480 active parameters. Matrix training costs, including replay, are 471,677,318 and 400,898,438 respectively, excluding padding and optimizer work. Because `P_total - P_active = J*(E-k)*a*d*r > 0`, no nontrivial routed layer can hold both budgets by this substitution alone.

**Counting convention.** Route-adjusted active means total minus unselected FFN weights, including the complete static and semantic tables and the tied draft for consistency with the dense label. It overstates the actual weights touched. Subtract the 3,672,704 draft parameters for greedy inference. A more useful upper proxy also subtracts 9,437,184 stored lookup values and adds at most `2*64 + 3*4*4*64 = 3,200` selected values per token. This gives about 47.20M for M0/M1. Never interpret total sparse capacity as the CPU bandwidth cost of a token.

### 7.2 Routing and optimization

The design uses [fine-grained shared experts](https://arxiv.org/abs/2401.06066) and [loss-free selection bias](https://arxiv.org/abs/2408.15664), adapted to the local [semantic reader](../kora_v22/v8_semantic.py).

1. Route the exact post-Canon FFN input z. Compute FP32 logits `l=Wrouter*z`. Select the top two of `l.detach()+bias` with a deterministic lower-index tie break. Compute differentiable `p=softmax(gather(l, ids))` without the load bias. A top-one softmax would have zero router gradient.
2. Start with `FFNshared(z) + k*sum_i p_i*FFNi(z)`. The factor k makes equally weighted selected slices sum like the original FFN. Check branch RMS and concentration. Initialize the router with small nonzero weights and zero bias buffer. Match the baseline fan-in and down-projection scaling. If initializing from dense slices, break symmetry deliberately and record the recipe. A from-scratch comparison is preferable.
3. Aggregate selected counts c over valid targets across the entire optimizer update. Set `D=k*valid_count`, `r=clip(E*c/D-1,-1,4)`, `ema=0.85*ema+0.15*r`, `b'=b-0.025*tanh(2*ema)`, `b=clip(b'-mean(b'),-6,6)`. These initial constants reproduce the local controller style. Each layer owns its own experts. Do not pool across unrelated layers. For D=0 or a skipped step leave both buffers unchanged. Commit once **after** the optimizer. Never mutate them in a forward, backward replay, evaluation or speculative decode. Store both in resumable checkpoints and freeze the final bias for serving.
4. No auxiliary loss is added. Selection still changes the main gradient and can cycle or collapse. Log counts, max/mean load, coefficient of variation, effective experts, dead experts, domain specialization, selected-score margins, churn, shared/routed RMS and overflow. Reject persistent dead experts, silent token drops, or sustained max/mean over 2 after warmup. Compare the same sequence alone and in arbitrary batches to detect routing leakage.
5. The existing Muon regex cannot see stacked expert tensors. Add explicit handling for `[E,out,in]`, use `polar5` on independent matrices, and derive multipliers on each physical matrix. Never flatten E into output channels. Keep the small router on AdamW and preserve the original trunk policy. Specify whether zero-hit experts get momentum and decay. For the main comparison use dense zero gradients and identical step semantics, then measure the cost. With a B0 base, updating all experts raises NS matrix work from 465.06G to 1,082.63G per update for M1, while M2 costs 361.75G. Total optimizer state and checkpoint I/O follow total capacity.

### 7.3 Dispatch experiments and launch criteria

Sort flattened expert IDs stably, derive counts by fixed-size scatter-add, prefix-sum to cumulative int32 group ends, gather routed rows, apply up/activation/down and invert the permutation. Reduce the two outputs in fixed proposal order. Keep the shared path dense. The kernel must never route or discard a token according to later tokens in the batch.

**Grouped GEMM.** The installed 2.8 CPU wheel exposes private `torch._grouped_mm`, with no `F.grouped_mm`. Its eager and compiled BF16 CPU calls fail because there is no CPU kernel. FP32 additionally fails the compile-time BF16 requirement. For an eligible G4 build, feature-test [the 2.14 public function](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.grouped_mm.html) with BF16 rows `[M,d]`, transposed per-expert weights `[E,d,up]` and `offs`. Probe repeated ends, empty groups, row alignment, offset bounds and ignored tails. The 2.14 documentation specifies a strict final offset bound. Test a trailing unused aligned row and mask it if required. Use default output dtype for training. Check both dX and dW against independent per-expert linear layers. Forward availability alone is insufficient. Test the actual SM120 build. [PyTorch's grouped GEMM discussion](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/) motivates the layout, with no transferable guarantee of speed.

**Padded BMM.** For Tflat=12,288 positions, E=12 and k=2, mean occupancy is 2,048. A fixed cap 2,560 gives 25% extra routed matmul work at perfect balance. For M1 this adds `2*8*3*512*(2*384)*0.25 = 4,718,592` main FLOPs/token, about 3.93% of the full reference. This path is not a physically equal-work result. Use an overflow flag before any invalid write. Retry the untouched step through a larger bucket or an exact dropless fallback, with identical RNG and controller state. Count retries in wall time. No clipping, silent substitution, batch-wide priority or dropped assignments.

**CPU verification.** The fixed-shape oracle used 96 rows, d=32, E=12, k=2, shared width 32, r=16, seed 397. A correctness-only cap of 96 accommodated every routing pattern. Stable sort, index-copy, two BMMs, inverse scatter and combination passed eager, fullgraph AOTAutograd and native CPU Inductor against evaluating all experts then gathering. Worst FP32 output and gradient errors were 1.50e-8 and 1.79e-7. The stress case sent all 96 rows to the same two experts. Router gradients stayed nonzero, overloaded biases decreased and an empty commit was a no-op. The cap used for this test would waste 6x routed work in training.

### 7.4 Local kora-rs timing

I timed the audited Step 10 [Rust math kernels](../kora/kora_rs/src/math.rs) directly, using `Matrix::project` for the dense and three separate paths, then `Matrix::row_dot` to schedule the three active experts together in two Rayon passes. The second pass computes all three down rows per output and combines them immediately. This temporary CPU microbenchmark adds no model or serving implementation.

| FFN shape d / E / s / r | Weight format | Dense equal active width | Separate shared + two | Fused rows |
|---|---|---:|---:|---:|
| 512 / 12 / 768 / 384 | Q8 | 46.98 | 94.21 | 46.93 |
| 512 / 12 / 768 / 384 | Q4_0 | 48.81 | 93.31 | 48.85 |
| 768 / 24 / 1024 / 640 | Q8 | 71.89 | 124.23 | 74.69 |
| 768 / 24 / 1024 / 640 | Q4_0 | 80.26 | 128.18 | 73.60 |
| 768 / 24 / 960 / 576 | Q8 | 65.66 | 117.79 | 68.63 |
| 768 / 24 / 960 / 576 | Q4_0 | 80.57 | 131.46 | 74.90 |

Units are **microseconds per token for one hot SwiGLU layer**, batch one, eight CPU threads, AVX-512, Rust 1.98.1 optimized build. Each row is the median of nine rotating-order trials after three warmups, 192 deterministic synthetic activations per trial, Q8 router, FP32 reductions and all experts visited. Serial and fused outputs agreed to displayed precision. For the 600M shape the fused Q8 range was 72.37-81.16 us and Q4_0 was 71.67-76.83 us. Cache residency, allocation and variability preclude ranking full models from these timings. Include Q8 and Q4_0 in actual tests. Shipping a separate Rayon launch per projection per expert is a poor default.

**Required future test.** On the same G4, compare M0, M1 grouped, M1 padded and M2 in the real compiled training step. Log build, GPU, graph breaks/recompiles, compile latency and effective valid tokens. Use the same frozen batches, BF16, optimizer, mask, CE and memory commits. Synchronize before and after timing, discard compile and at least 20 warmups, then report three 100-step windows, median and p95 step time, padding, optimizer share, peak allocated/reserved memory, valid tok/s and all-in CU per billion tokens. Test balanced, natural, collapsed and empty-expert cases. Fixed-shape speed alone cannot qualify a path.

On the 9800X3D time real KORA2 greedy and verified decoding at 1 and 8 threads, batch 1 and 32, Q8 and Q4_0, prompt lengths 8, 512 and 1,536, 128 generated tokens, at least five repeats. Separate cold load, prefill, decode, resident bytes and p95. Compare outputs to dequantized Python. Recheck CUDA batches 1/32/64 and HTTP/SSE separately. **500 Q4_0 and 350 Q8 tok/s are acceptance targets.** No trained sparse checkpoint or native sparse runtime was available to measure them. The 0-CU constraint excludes measuring G4. Do not publish extrapolations as benchmarks.

## 8. Promotion, remaining CU and the short list

### 8.1 Run protocol

- **Lock the fixtures.** Retain `bytejepa-frontier-1`, the exact byte budgets, tokenizer/frequency/document hashes, schedule SHA, BOS-aware packing, batch 12, context 1,024, seed 4829 and CE tile 1,024. Use `5,368` steps at 256 MiB and `10,727` at 512 MiB for the archived seed and schedule. Verify counts after changing seeds. No retokenization or per-arm shuffle. Preserve paired RNG streams for unaffected modules, dropout, data and optimizer. Use the same precision and compiler settings.
- **Before scoring.** Compare C0 to the chosen B implementation by tensor names, shapes, hashes, logits, full mixed probabilities, slots, loss parts and parameter gradients on packed synthetic inputs. Run a short step trajectory, restore a checkpoint, test future/cross-BOS independence and cache rollback, and verify measured and analytical totals. Separate new assertions from old B-index branching in `v8_contract`, `v8_models` and `v8_costs`. Preserve the archived package.
- **Screen.** For C1..C5 versus C0 report final and common-token learning curves, wall time including compilation and evaluation, steady rate, peak allocated/reserved memory, domain metrics, rare slices, base/mixed BPB, slot occupancy, draft probes and failure traces. Count validation checks uniformly. A 5% time-to-quality claim needs identical evaluation cadence and a threshold set before viewing results.
- **Estimate uncertainty.** Use paired whole-document resampling within each domain, recompute ratios of summed bits to summed bytes, and then apply Mix weights. Assert identical byte denominators. Keep all 15 pairwise intervals at 5,000 draws for continuity. For the five planned C-versus-C0 Mix tests, also report 99% two-sided Bonferroni intervals using at least 20,000 draws. Treat slices as diagnostics until independently confirmed. Rerun finalists at 512 MiB with C0 and a second matched seed, for example 9059. Show per-seed deltas rather than treating every document as a new training run.
- **Promote.** Proposed general gate is 512 MiB Mix improvement at least 0.0015, a paired 95% upper endpoint below zero on the primary seed and the same direction on seed two. A targeted OOD candidate may pass with its prespecified slice improvement, Mix within +0.0005, and a fresh held-out confirmation. Investigate aggregate Wiki or Code degradation above 0.001 and Wiki Repeat-Rare above +0.002. Require at least 95% of C0 steady speed for a routine dense upgrade. A slower upgrade must win equal-CU validation. Prefer the simpler model on a tie.
- **Confirm interactions.** Choose two complementary finalists X and Y. Run C0, X, Y, X+Y on matched data and estimate `L(X+Y)-L(X)-L(Y)+L(C0)` from paired draws. Reuse earlier cells only if source, config, seed, schedule and evaluation hashes match. If C1 looks redundant with the output gate, compare gate on/off x sink on/off on the same trunk. B1 only removes the gate on its own two-stream Canon base.
- **Qualify sparse separately.** Require M1 to beat the best dense alternative at equal tokens and equal billed CU, with consistent Wiki/Code direction at 512 MiB. A practical hurdle for extra engineering is at least 0.003 Mix over the qualified dense baseline, zero routing losses, a credible production pilot above 112.7K steady tok/s for a 25B target in 67 hours, and native CPU/CUDA/serve tests. A small M1 victory alone cannot qualify a 500M model. M2 answers whether the same footprint can reduce work while retaining quality.

### 8.2 Proposed 180-CU envelope

At 12.35 CU/hour, 180 CU buys 14.575 hours. Archived v2.1 totals were 2,702 seconds for six 256 MiB models and 2,254 seconds for three 512 MiB models. These are useful anchors for timeboxing. Recompute remaining CU after any ongoing work. These are future allocations only.

| Future work | Hour cap |
|---|---:|
| Unfinished prior work allowance and C0 choice | 0.75 |
| Preflight plus six dense contenders at 256 MiB | 1.25 |
| C0 and two finalists at 512 MiB | 1.25 |
| Matched second seed at 512 MiB | 1.25 |
| Factorial confirmation and CWD control | 1.50 |
| Sparse kernel and optimizer qualification | 1.50 |
| M0/M1/M2 screen and conditional confirmation | 2.00 |
| Production-shape throughput, memory and resume pilots | 2.00 |
| Quantization, draft and runtime parity on small trained checkpoints | 1.50 |
| Contingency | 1.00 |
| **Maximum planned** | **14.00 = 172.90 CU** |

This leaves 7.10 CU outside the plan. If less time remains, protect C0, confirmation, the production pilot and export parity. Drop speculative follow-ups first. Avoid starting a long run without enough budget for a resumable checkpoint. If sparse dispatch fails the cost gate, spend its remaining time on independent seeds and calibration.

### 8.3 Mechanisms to defer

| Idea | Decision and reason |
|---|---|
| [Differential Transformer V2](https://huggingface.co/blog/microsoft/diff-attn-v2) | Defer. Additional query projections, attention maps and subtraction change the active budget and overlap the sink/no-op question. Revisit only if diagnostics show persistent distractor attention. |
| [Cross-layer attention](https://arxiv.org/abs/2405.12981), [YOCO](https://arxiv.org/abs/2405.05254), [MLA](https://arxiv.org/abs/2412.19437) | Separate long-context track. Sharing or latent compression changes the KV contract, interacts with value routing and complicates transactional decode. CopyDoc still requires its own context. |
| [xIELU](https://arxiv.org/abs/2411.13010) | Wait for B3. A piecewise learned activation is a second FFN experiment and requires new CPU/CUDA math. Test it only against a competitive equal-work ReLU2 baseline. |
| CopyDoc v2, a second pointer or recency control | First bucket Wiki errors by copy eligibility, distance and stale-source overwrite. A full second 64-wide K/V pointer adds 0.25 MiB here and more quadratic training scratch. Preserve Witness and ConfidenceGuard. |
| Vocabulary changes or logit softcap | Keep tokenizer, byte denominators and z-loss `1e-4` fixed. A vocabulary change changes projection cost and data exposure. Softcap changes the probability calibration used by ConfidenceGuard. Reconsider only for observed outliers. |
| [QK-Clip](https://arxiv.org/abs/2507.20534) | Use logit telemetry first. Rescaling weights before RMSNorm is mostly canceled. With 64-wide Q/K normalization the absolute scaled dot is bounded by `8*max_abs(gamma_q)*max_abs(gamma_k)` before numerical rounding. Track learned gains. Revisit if spikes survive the current controls. |
| MTP k=2 / k=3 | k=2 deserves a serving trial in Section 10. Defer k=3 until marginal acceptance exceeds incremental verification time for k=2. |

## 9. Kora v3 production design

### 9.1 Concrete reference shapes

These are costing designs for the next reset. The production anchor is [Kora-150M](../kora_150m/kora_model.py), actually 189,108,388 parameters with the draft. It uses 32,768 vocabulary rows with BOS ID 0, context 2,048 and 64-wide heads. The arena uses a different tokenizer, BOS and context. Port the selected mechanism, never the arena token IDs or its checkpoint dimensions.

For sizing, use the production tied embedding/head and special IDs 0..7, four KV heads, theta 50,000, no bias on the main projections, DepthRoute stride 4, two Static sites, three shared readers, single CopyDoc with Witness and ConfidenceGuard and one tied draft. Retain the production 262,144/131,072 by 64 static tables, four semantic heads with side 128, key 32 and **actual** value width 128, plus LatinXOR `u`. Start with mHC2, both four-tap Canon filters, the head output gate and SwiGLU. All widths specified below are physical widths, with no hidden arena reduction. Recalculate if a different B/C recipe wins. Use L2 and L-3 for Static, and `floor(L/4), floor(L/2), floor(3L/4)` for the readers as a proposed depth mapping. Retain the same-token execution order if sites overlap. All dimensions below describe a planning template, independent of the final v2.2 result.

| Candidate | L / d / Hq | Base FF width | Sparse layers, E, k / shared / routed | Total P | Route-adjusted A including MTP | Greedy A excluding MTP |
|---|---|---:|---|---:|---:|---:|
| Dense 350M | 22 / 1024 / 16 | 3072 | - | 350,403,010 | 350,403,010 | 336,241,986 |
| Sparse 600M-A180M | 16 / 768 / 12 | 2304 | L2..14, 24, 2 / 1024 / 640 | 601,495,716 | 179,771,556 | 171,706,660 |
| Sparse 500M-A160M | 14 / 768 / 12 | 2112 | L2..13, 24, 2 / 960 / 576 | 509,650,330 | 159,294,874 | 151,672,346 |
| **Dense 250M** | **22 / 768 / 12** | **2816** | **-** | **248,132,034** | **248,132,034** | **238,887,490** |

Here A is the same route-adjusted convention as Track B. All designs include 33,554,432 lookup values. The effective greedy working-set proxy before adding selected values is 302.69M, 138.15M, 118.12M and 205.33M respectively. Their upper lookup contribution is 6,272 values/token, with possible reuse. Weight storage still follows total P.

**Reproducible shape algebra.** Let `V=32768, g=256, T=2048, f=base FF width, H=d/64`, J sparse layers, E experts and r their width. Set J=E=r=0 for dense. Define `U=2*d*d+2*d*g+3*d*f`. The draft is plain and uses f, even for sparse models.

```text
P_block      = U + 2*d + 128 + 8*d + H*d + 16*d
P_draft      = U + 2*d*d + 5*d + 128
P_static     = 25165824 + 2*(d + 128 + 1 + 128*d)
P_bank       = 8388608 + 2*4*128*32 + 4*128*16
P_readers    = 3*(d + 4 + 512 + 256*d + 512*d + d + 512 + 1)
P_pointer    = 3*64*d + 128 + 6 + d + 65 + 1
A            = V*d + d + L*P_block + (L-1)*(d+5) + P_draft
             + P_static + P_bank + P_readers + P_pointer + J*E*d
P            = A + J*(E-2)*3*d*r
MAC_main     = L*(U + 2*T*d + H*d + 16*d) + V*d + J*E*d
             + 2*(d + 128 + 128*d)
             + 3*(256*d + 2*4*32*128 + 4*128*16 + 512*d + d + 512)
             + sum_i=1..L-1 [2*d*(1+floor(i/4))] + 3*64*d + 2*T*64 + d + 65
MAC_draft    = 2*d*d + U + 2*T*d + V*d
F_train      = 6*(MAC_main + MAC_draft) + 4*d*V
KV_BF16      = 4*T*((L+1)*g + 64) bytes
```

The formula counts matrix work, including two checkpointed CE replays. Canon adds `16*L*d` main MAC-equivalent FLOPs. I cross-checked the unmodified 16-layer, d=768, f=2560 baseline by removing HC, Canon, the output gate and LatinXOR-specific terms. This reproduced [the existing count](../kora_150m/costs.csv) of 189,108,388 parameters, 395,150,978 main and 73,924,608 draft FLOPs/token and 2,115,271,393,280 Muon FLOPs/update. The 150M CSV's `training_flops_token` is forward only. Compare full training using the same convention for every row.

| Design | Main matrix M | Draft matrix M | Full training matrix G / position | All-expert NS T / update | BF16 KV MiB / request |
|---|---:|---:|---:|---:|---:|
| 189M anchor | 395.151 | 73.925 | 1.50789 | 2.115 | 34.5 |
| 350M | 790.392 | 103.809 | 2.81682 | 6.289 | 46.5 |
| 600M-A180M | 377.493 | 72.745 | 1.45138 | 10.287 | 34.5 |
| 500M-A160M | 324.851 | 71.860 | 1.29080 | 8.376 | 30.5 |
| 250M | 549.599 | 75.104 | 1.97477 | 3.108 | 46.5 |

### 9.2 Throughput and paid token budget

The [archived G4 training measurement](../kora/README.md) is **131,498 tok/s at microbatch 48, context 2,048, BF16, compiled FlexAttention and 80.47 GiB peak**. The completed A5 run is a smaller, different workload. Its 187.8K tok/s and 0.47168G training FLOPs give about 88.6 nominal TFLOP/s versus 198.3 for the production anchor. Kernel size, activation traffic and launch count matter. Do not copy the arena's rate into production.

Estimate `raw = 131498 * 1.507890054 / F_train_in_G`. Multiply by a **scenario factor**, then by billed seconds and 0.92 for data waits, evaluation, checkpoint and restart allowances within pretraining. The factors encode uncertainty about utilization relative to the old model, including HC, routing, optimizer and smaller microbatches. These are engineering scenarios, not fitted confidence intervals. The upper dense factor above 1 allows higher GEMM efficiency. Replace them after an equal-work production-shape pilot.

| Design | Raw K tok/s | Low / central / high factors | Steady K tok/s, low / central / high | B positions, 65h low / 67h central / 70h high |
|---|---:|---|---|---|
| 350M | 70.39 | 0.80 / 0.95 / 1.10 | 56.3 / 66.9 / 77.4 | 12.12 / 14.84 / 17.95 |
| 600M-A180M | 136.62 | 0.55 / 0.70 / 0.85 | 75.1 / 95.6 / 116.1 | 16.18 / 21.22 / 26.92 |
| 500M-A160M | 153.61 | 0.55 / 0.70 / 0.85 | 84.5 / 107.5 / 130.6 | 18.19 / 23.86 / 30.27 |
| **250M** | **100.41** | **0.78 / 0.89 / 1.00** | **78.3 / 89.4 / 100.4** | **16.86 / 19.83 / 23.28** |

**Reality check.** At 67 hours and 92% duty, the required steady rates for 20B, 25B, 30B, 35B and 40B are respectively 90.1K, 112.7K, 135.2K, 157.7K and 180.3K tok/s. Even the measured 189M rate delivers 29.18B under these assumptions. At 70 hours, a 350M run would need 86.3K to 107.8K for 20B to 25B. Sparse needs 107.8K to 151.0K for 25B to 35B. Dense 250M needs 129.4K to 172.5K for 30B to 40B. A smaller active parameter count cannot erase routing and optimizer costs.

**Default decision.** The 250M model gets about 80 positions per total parameter in the central case, versus 42 for 350M. It is the most credible fit near 250 MiB Q8. Choose 350M if a production-scale equal-CU comparison demonstrates a meaningful quality advantage and its larger footprint is acceptable. Choose 500M-A160M ahead of 600M-A180M for the first sparse pilot. It has more throughput headroom, but its artifact is about twice the size of dense 250M Q8. Compare actual held-out curves, native serving cost and calibration before committing. No scaling law here predicts which option wins.

### 9.3 VRAM model and preflight

Use FP32 master parameters and gradients with BF16 autocast. A Muon weight costs 12 persistent bytes including one FP32 momentum. An AdamW weight costs 16 with two moments. The lower bound is `(12*M + 16*(P-M))/2^30` GiB, where M counts all trunk projection and FFN tensors including every expert. Add row state if selected. This excludes cast caches, temporary optimizer stacks, activation checkpoint choices, compiler/allocator reserves, dense CopyDoc score tensors and CUDA context.

Estimate activation pressure from the 80.47 GiB anchor after subtracting its 2.373 GiB state. Use `1.627 GiB * microbatch * L*(d+f/2)/(16*(768+2560/2))` with a 1.15-1.50 multiplier for the dense v2.x trunk or 1.30-1.80 for sparse. Add model state. This deliberately rough envelope is for initial probe sizing only. It will miss shape-dependent workspaces, especially HC4 and padded dispatch.

| Design | M in millions | State floor GiB | First microbatch | Projected GiB at that batch | Probe ladder |
|---|---:|---:|---:|---:|---|
| 350M | 265.29 | 4.23 | 16 | 55.7-71.4 | 12, 16, 20 |
| 600M-A180M | 531.82 | 6.98 | 24 | 54.6-72.9 | 16, 20, 24 |
| 500M-A160M | 440.50 | 5.95 | 24 | 45.5-60.7 | 16, 20, 24 |
| 250M | 177.34 | 3.04 | 20 | 57.7-74.4 | 16, 20, 24 |

Use the lowest ladder point first if memory is uncertain. Verify total bytes directly. 95 decimal GB equals 88.48 GiB, while a runtime reporting 95 GiB has more capacity. Keep peak reserved memory below 90% of actual bytes under the worst packed batch and an optimizer step. For perspective, one FP32 CopyDoc `[24,2048,2048]` plane alone is 384 MiB. CE tiles of 1,024/2,048 at V=32,768 cost 128/256 MiB per full FP32 logits tile. The 24-row dense 250M upper estimate reaches 88.6 GiB. Never infer fit from the parameter footprint.

Start matched optimization trials at `16*4*2048 = 131,072` positions/update. Compare faster microbatches with matched accumulation or token-normalized effective batches. Test compiled and uncompiled paths, both CE tiles and representative document lengths. Measure after first optimizer state allocation, checkpoint save/resume and evaluation. Use real valid tokens and processed positions as separate counters. At the chosen batch, measure a stable 15-30 minute segment including at least one save and validation. If using a measured all-in rate, do not multiply by 0.92 again.

### 9.4 Reset calendar and training policy

At 12.35 CU/hour the mathematical maximum is 80.972 hours. An 80-hour plan costs 988 CU. Allocate 1.5 hours for pilot, compatibility and resume checks, **67 hours / 827.45 CU** for pretraining, 2 hours for SFT, 4 hours for RLVR, 4 hours for evaluations, exports and serving tests, and 1.5 hours for contingency. The remaining 12 CU covers rate uncertainty. A 70-hour pretrain leaves only 0.972 hour beyond ten post-training hours. Use that upper scenario only if other work has already been covered.

1. Reuse the production [data contract](../kora_150m/kora_data.py), isolated-digit byte BPE and fixed tokenizer hash. Preserve special IDs, provenance, train/test decontamination, per-source byte and token counters, duplicate tracking and exact cursor replay. Verify enough unique eligible data per source for the revised target before launch. The production pretrain mixture includes Wikipedia, unlike the arena. Maintain an independent overlap-checked Wiki split and a genuinely unseen OOD slice.
2. Keep the existing warmup-stable-decay schedule from [production training](../kora_150m/kora_train.py). Initial reference is AdamW peak 5.6e-4 and Muon peak 0.02 with the existing shape correction. Warm up for `min(105M,3% of target)`, hold through 85%, then cosine decay to 5% of peak. Re-evaluate the target from measured billable throughput early on the plateau. Save an exact pre-decay checkpoint and record the revised data boundary. Schedule by tokens. Do not stretch a decaying run to make up lost time.
3. Preserve the existing pretrain and anneal mixtures for the first controlled scale-up. Use base anchor 0.08, z-loss 1e-4 and MTP weight 0.30 falling to 0.10 in decay. The existing semantic freeze applies to the last 5% of the decay, or 0.75% of total tokens. Freeze controller updates for evaluation and SFT. Save optimizer state, row statistics, routing buffers, RNG, data cursor, packing, validation hashes and independent counts for each masked loss. Verify interrupted versus uninterrupted steps.
4. Start with approximately 100M packed SFT positions, assistant-only labels, LR 1e-4, base anchor 0.12 and draft weight 0.10. The [earlier SFT run](../kora_150m/run_sft_01/state.json) had 100.66M positions and 65.58M supervised targets. Count both. At two hours this target needs about 13.9K positions/s all-in. Stop on held-out quality, not budget exhaustion.
5. The [previous RLVR experiment](../kora/benchmarks/kora_150m_rlvr_summary.json) ran 120 steps, eight prompts by eight responses, 60% code, 511,092 response tokens and about 1,083 seconds including its workflow. Begin with that scale and verified, disjoint tasks. Keep the existing sandbox, limits, timeout/error accounting and deterministic evaluator. Evaluate regularly against SFT on fresh validation tasks. A gain in one reward can coexist with Wiki or MBPP regression. Freeze the final test split until selection. Preserve both Instruct and RLVR releases if their trade-offs differ.
6. If KORA2 parity or generation speed fails before the long run, prefer the last supported dense variant or a timed Python rollout path that fits the reserve. Do not spend the post-training window debugging missing native operators.

## 10. Quantization and speculative decoding

### 10.1 Q8 is the release baseline

The [BF16 versus Q8 report](../kora/benchmarks/kora_rs_g4_bf16_vs_q8_code_eval.json), [Step 10 Q4_0 report](../kora/benchmarks/kora_rs_g4_step10_q4_eval.json) and [RLVR comparison](../kora/benchmarks/kora_150m_rlvr_summary.json) cover 164 HumanEval and 500 MBPP tasks. These are execution-based pass@1 values. Arena code-continuation BPB is a different metric.

| 189M model | HumanEval | MBPP | Change from matched BF16, percentage points |
|---|---:|---:|---|
| Instruct BF16 | 21/164 = 12.80% | 119/500 = 23.80% | Reference |
| Instruct Q8 | 22/164 = 13.41% | 121/500 = 24.20% | +0.61 / +0.40 |
| Instruct Q4_0 | 14/164 = 8.54% | 92/500 = 18.40% | -4.27 / -5.40 |
| RLVR BF16 | 25/164 = 15.24% | 118/500 = 23.60% | Reference |
| RLVR Q4_0 | 16/164 = 9.76% | 97/500 = 19.40% | -5.49 / -4.20 |

Q8 shows **no observed aggregate loss on these Instruct splits**. One or two additional passes do not establish non-inferiority across tasks or architectures. There is no matched RLVR Q8 result here. Q4_0 lost 7 and 27 Instruct passes, and 9 and 21 RLVR passes. Larger models may tolerate quantization differently. Extra sparse parameters do not automatically improve the tolerance of small active experts or discontinuous routing decisions.

| Candidate | BF16 MiB | Q8 MiB | Q4_0 MiB | Q8 / Q4_0 CPU bandwidth-only reference, tok/s |
|---|---:|---:|---:|---:|
| 350M | 668.3 | 340.6 | 193.2 | 170 / 252 |
| 600M-A180M | 1147.3 | 581.1 | 326.6 | 373 / 552 |
| 500M-A160M | 972.1 | 493.0 | 277.3 | 437 / 645 |
| 250M | 473.3 | 242.0 | 137.0 | 251 / 371 |

These are shape-based weight estimates. Quantize tied embedding/head once, table values, trunk and draft Q/KV/out/up/down, draft fuse and individual expert matrices. Keep other control, semantic projection, pointer and normalization weights BF16 for this estimate. Keep routing state in FP32 outside the table. For each matrix `[r,c]`, estimate Q8 as `r*c+4*r` bytes and Q4_0 as `18*r*ceil(c/32)`. Add alignment, header, tokenizer, frequency and any precision promotions when exporting. BF16 is `2*P` before those additions. Thus a roughly 250 MiB Q8 file is plausible for the dense choice. RAM also needs KV, scratch, model mapping and runtime state. An initial mixed Q4 experiment should keep the tied head and sensitive projections in Q8, evaluate routed layers separately and promote outlier tensors by held-out loss per added byte.

The CPU column uses `[351.19,518.99]*146899236/working_set_proxy`. The [Step 10 CPU audit](../kora_rs/audit_step10.json) measured **synthetic** eight-thread greedy decode with eight prompt tokens and three 64-token repetitions on a 9800X3D. The scaled values assume identical effective bandwidth and ignore cache misses, branch arithmetic, small GEMM overhead and longer contexts. They are sensitivity calculations, not guarantees. For 600M-A180M the Q8 target of 350 tok/s allows only about 6.7% extra time over this idealization. A measured CPU gate is mandatory.

**Release tests.** For each BF16, Q8 and mixed-Q4 candidate save per-task IDs/outcomes, identical prompt template, decoding settings, stopping rules, judge version, sandbox, failures and timeouts. First compare each runtime against the Python model with the same dequantized weights. Separately compare each quantization against BF16 for Mix/Wiki/Code/rare BPB, calibration, copy decisions, LatinXOR slot changes, top-two router flips, acceptance and pass@1. Inspect small routing margins. Use paired resampling or an exact paired discordance test when task-level data exist. As an initial release budget, flag a drop over 1 point on either code split or over 0.003 Mix BPB, and expand held-out evaluation if uncertainty is large. Ship Q8 by default after passing. Mark Q4 as a separate size-quality option unless it meets the same gate.

### 10.2 Tied MTP k=2

The [v2.1 draft implementation](../kora_v21/v7_models.py) applies the same module to the first draft hidden sequence. Its second logical depth has its own KV. On 371 fixed 64-token prefixes A0 accepted 251 proposals. A4 accepted the first 255 times and both 175 times. Consequently

```text
K1 = 1 + 251/371             = 1.67655 committed tokens/verification
K2 = 1 + 255/371 + 175/371   = 2.15903
speedup over k=1             = (K2/K1) * (time_per_cycle_1/time_per_cycle_2)
```

The measured ratio is 1.288 from unrounded counts, consistent with the quoted 28.6% using rounded rates. It is an increase in tokens per verification. At 15% higher cycle latency the implied speedup is just 1.12x. At 28.8% higher latency the gain disappears. A5 already achieved 1.70350 on those prefixes. Against that denominator the first-order break-even is 1.267x, assuming A4 acceptance transfers, which must be tested. The 256 MiB A4 Mix delta was +0.000700 with interval [-0.000049,+0.001510].

**Training cost.** Reuse the tied weights. Leave k=1 in all C rows. A second draft adds 26,214,400 forward and 95,420,416 total training matrix FLOPs/token in the arena, taking full training work to 567,097,734 (+20.2%) and KV to 14.25 MiB. k=3 would cost 662,518,150 and 15.25 MiB. At production length a second draft adds 2 MiB BF16 KV per request, and full-run training overhead is 13.4% for 350M, 18.5% for 600M-A180M, 20.6% for 500M-A160M and 14.0% for 250M. Testing it on the last 10% of dense 250M training would cost about 1.4% extra matrix work, or less if tested on a separate short branch. Late introduction may lower acceptance. Time it before adoption.

**Integration recipe.** Keep total draft weight fixed and split equally across two independently normalized losses, masking `relative < depth`, BOS and ignored labels. Accumulate each depth by its own eligible count. Local AOTAutograd on a tiny tied draft (d=32, two query heads, one KV head, T=19) matched eager forward and gradients within 1.79e-7 and passed a prior-document perturbation. Use [the existing two-cache verifier](../kora_v21/v7_cache.py) as the oracle and [the v8 transaction model](../kora_v22/v8_cache.py) for Canon and optional skips. The target model verifies the main CopyDoc mixture, including any active guards. Commit 1, 2 or 3 rows. Rewind both draft histories and all transient state to the accepted prefix. A rejected BOS must never clear a live document.

Measure complete cycle time including draft projection, verifier, correction and cache commits at B=1/8/32/64 and several context lengths. Require at least 10% sustained speedup in a deployment mode and no change to greedy IDs before enabling k=2 there. Preserve the existing position-indexed target sampling for stochastic traffic, or keep speculation off until seed-exact parity is proven. A greedy match statistic is insufficient to validate sampling.

The [G4 Q4 archive](../kora/benchmarks/kora_rs_g4_step10_q4_eval.json) illustrates the batch effect. Instruct B1 was 569.5 greedy and 777.1 speculative tok/s. RLVR B64 was 23,373.9 and 24,276.8 aggregate tok/s. The reported 824.5 tok/s was one RLVR streaming decode of 96 tokens at 97.9% acceptance, with another 49.85 ms prefill. Keep throughput, time to first token and end-to-end request latency separate.

## 11. KORA2 roadmap for kora-rs

### 11.1 Start from the correct code

Use the audited [Step 10 production source](../kora/kora_rs/README.md) under `kora/kora_rs/`. Its [format.rs](../kora/kora_rs/src/format.rs) and [math.rs](../kora/kora_rs/src/math.rs) match the hashes in [audit_step10.json](../kora_rs/audit_step10.json). The loose sibling `kora_rs/src/format.rs` is older, with no Q4_0 in its accepted modes. The current [exporter](../kora/kora_rs/export_kora_bin.py) expects `kora-150m-v1`, a fixed vocabulary contract and rank-two quantization. The loader assumes a common FFN width, one optional draft and implicit doubling of semantic value width for shared memory. The old CPU reader implements additive product keys. Arena LatinXOR requires a different shortlist and scoring path.

A second distinction matters for capacity planning. The [Step 10 CUDA uploader](../kora/kora_rs/src/cuda.rs) expands Q8 and Q4_0 to FP32 before upload, and [the CUDA runtime](../kora/kora_rs/cuda/kora_cuda.cu) allocates float caches. Packed disk format does not imply packed device weights or BF16 KV. At B64, 46.5 MiB BF16 KV per sequence becomes 2.91 GiB, or 5.81 GiB with the existing FP32 policy, before scratch. Report device storage, cache dtype and arithmetic dtype independently.

### 11.2 Versioned binary and manifest

1. Preserve KORA1 read and parity tests. Dispatch on the eight bytes `KORA2\0\0\0` and version 2. Reuse the little-endian 64-byte `<8sIIQQ32s` prefix with magic, version, header length, total file length, tokenizer length and SHA-256 of bytes after the prefix. Store canonical UTF-8 JSON, 64-byte padding, tokenizer bytes, padding and aligned tensor planes. Hash the tokenizer separately. Use bounded checked arithmetic, deterministic ordering, atomic replacement and full readback before publishing.
2. Require a versioned architecture ID, mandatory feature bits and per-layer descriptors. Record d, layer count, Hq/Hkv/head, physical FF widths and activation, norm epsilon/gains, scale, RoPE pairing, base, pair count and NoPE mask, sink presence, output gate, HC stream count, control dimensions, priors, skip map, value slopes and Canon lag order. Encode fixed architecture defaults by version so a future implementation cannot reinterpret constants. Reject unrecognized required features.
3. Record input rows, output rows, tied slice, vocabulary, BOS/EOS/MISSING, special IDs, byte tokenizer hash and chat template version. Support production `32768 -> 32768, BOS=0` and a separate arena test profile `16385 -> 16384, BOS=16384`. Do not feed an arena sentinel into the output head. Record the Static tables, salts, missing-history rule, injection locations, gate version and shared key/value choice. Include actual semantic value width explicitly, H/N/key dimensions, LatinXOR `u`, multiplier, shortlist, top count, tie policy, final biases and temperature. Record DepthRoute checkpoints, CopyDoc, Witness, confidence and draft depth with a tied tensor reference.
4. Each tensor record needs a name, logical shape, physical layout, dtype, aligned offset, byte count and quantization descriptor. Keep Q8 signed rows with separate FP32 row scales. Preserve Q4_0 row-local blocks of 32 with 16 packed bytes, the original low/high half ordering, signed extremum convention, zero handling and aligned FP16 scale plane. Validate padded tails. Quantize experts independently as named matrices or explicitly flatten only leading expert/output axes for scales. The local Step 10 exporter returned BF16 for a synthetic rank-three expert bank in Q8 mode. Both row codecs passed the size formulas with 11 rows and widths 31, 32, 33, 96, 144, 384, 576 and 640, including an all-zero row. Expose O(1) expert offsets. Serialize routing biases separately from learned parameters. No optimizer state is needed in the inference image.
5. The loader should derive expected tensor shapes from the manifest, check bounds, duplicates, overlaps, alignment, finite scales, consistent tying, valid per-layer dimensions, layer indexes, power-of-two XOR side and feasible top-k. Reject truncated files, stale hashes or unsupported layouts before exposing mapped views or allocating CUDA resources. Include source revision, recipe, quantization policy and evaluation fingerprints in export metadata.

### 11.3 Implementation order and acceptance

| Milestone | Work | Evidence required to proceed |
|---|---|---|
| R0 format | New manifest, dual loader, exporter and small golden images. Keep KORA1 unchanged. | Exact tensor inventory and tokenizer round-trip. Negative tests for corrupt sizes, missing tensors, mixed precision and unknown features. |
| R1 CPU oracle | Start with FP32. Implement the winning dense trunk in `block.rs`, `memory.rs`, `model.rs` and `cache.rs`. Add quantized CPU fast paths only after numerical agreement. | Match Python hidden states, raw LM logits, mixed log probabilities, gates, slots, KV, Canon taps and first 128 greedy IDs on deterministic fixtures. |
| R2 cache and CUDA | Extend `generate.rs`, the Rust/C ABI and kernels. Implement device-resident HC scratch, Canon transaction staging, position policy, memory, pointer and optional sink. | CPU vs CUDA serial, batch, graph and uneven prefill. Confirm state after forced reject, one accepted draft, both accepted, EOS and BOS. Measure actual VRAM. |
| R3 serving | Reuse the Step 10 HTTP/SSE server. Expose storage, architecture and supported draft depths. Keep per-request cache ownership. | JSON and SSE concatenate to identical content and usage on the same request. Check stops, cancellation, backpressure, mixed lengths, concurrent requests, health and model discovery. |
| R4 conditional | Add grouped GPU experts, CPU fused rows or a second tied draft only if selected. | Dequantized parity, routing and timing gates. Retain dense and k=1 fallbacks with explicit capability checks. |

**Implementation traps.**

- Reproduce `seed_streams`, `read_streams`, the pre/post HC controls, and the optional B4/B5 same-token skip inputs exactly. Do not carry HC, UNet or layer-zero reference values across time. If HC4 wins, preserve six FP32 normalizations, marginal repair and the uniform lift. Reconstruct folded gains as unit tails or fold them once at export. Inference Canon stores the last three branch inputs per layer, committed in token order with BOS cuts.
- For LatinXOR, normalize the two subqueries, score both biased marginals for the additive top-eight shortlist, evaluate the centered cosine correction from the first eight components of each subquery and `u`, gather via `i XOR j`, rerank to four and recompute read weights from **unbiased** selected scores plus the correction. Preserve the CPU near-tie policy and reference replay tests. An exact full-grid XOR search would change the trained algorithm.
- Replace pair-only cache commit with a prefix length. Stage IDs, cuts, pointer K/V, shifted last key, raw Witness alignment, last hidden state, draft histories, Canon taps, sampling counters, echo and Bayesian state. Apply posterior updates only to committed rows. Reclaim only finished documents. A live document cannot be silently slid. Emit only committed IDs to HTTP/SSE.
- [The existing ABI](../kora/kora_rs/cuda/kora_abi.h) encodes one FF width and pair-oriented verification. Add a versioned structure with checked record counts and explicit layer descriptors, static size/offset assertions and an owned descriptor lifetime. The CUDA workspace currently has 128 verifier rows for 64 lanes. k=2 needs up to 192 rows or explicit tiling. Size every dependent buffer and stream output for three rows per lane. Key graph capture by shape, features, batch, cache dtype and maximum draft depth. Never reuse a graph after pointer relocation.
- Start with the existing FP32 GPU path as the correctness reference. Add packed CUDA GEMV/GEMM only after measuring bandwidth and quantization error. Preserve output order for global reductions and isolate batch lanes. Compare FP32 to the existing 1e-4 reference envelope, BF16 and quantized arithmetic to a same-weight oracle at the existing 2e-2 starting envelope. Test exact choices on fixed fixtures. Diagnose near ties individually before relaxing tolerances. Compare quantization quality to original BF16 in a separate report.

## 12. Evidence and handoff

The CPU experiments used only synthetic inputs or archived scalar/document aggregates. The exact v8 production-payload digest from `v8_contract.source_sha` was `9094f9bc0304e34e1fb63aa75c3ccb9cea0157d85c55a3d742ec7517fed5c45f`. The Step 10 Rust math source SHA-256 was `1672738892db94e8f7f89a3d992ac418910504c02900da5d9eda30b260825c45`. The native CPU setup pinned OMP, MKL and PyTorch to five threads, interop to one, fullgraph with `dynamic=False`, and disabled CUDA. AOTAutograd results refer to `backend="aot_eager"`. Native compilation results refer to `backend="inductor"`. The Rust benchmark used eight Rayon threads separately.

**Ready after B selection.** Freeze its exact flags and tensor initialization, copy its release tests into the new revision, implement one C delta at a time, then validate the CPU and CUDA paths independently. The unresolved evidence is the B winner, real C quality, G4 sink gradients and sparse dispatch performance, v3 pilot memory and duty cycle, quantization of trained v3 weights, and production KORA2 wall-clock rates. The recommendation remains dense 250M with Q8 unless measured equal-budget results clear the alternative gates.
