# Kora v2 | KoraFlash, DepthRoute and ConfidenceGuard

| Component / Change | Pretrain Risk | Serving Gain | Verdict |
|---|---|---|---|
| DepthRoute mixing, identity prior, value routing and the checkpoint's own anchor schedule | None if preserved | Keeps the target and its existing depth features stable | **KEEP-AS-IS** |
| Replace the residual path with Kimi Block AttnRes or move anchors for the drafter | High | No measured Kora gain, changes every downstream input | **KILL** for v2 |
| Read five pre-route states after pretraining, project only committed rows into private KV | None | Reuses the target pass, no second trunk pass | **PROMOTE** |
| One-layer KoraFlash with a frozen tied head and exact target verification | None | First candidate for low-batch GPU decode | **PROMOTE** to a gated prototype |
| Second draft layer, suffix embeddings, extra depth statistics | None | Possible longer accepted prefixes, each must pay for its own cost | **CHEAP-TEST** separately |
| Joint KoraFlash loss, trainable trunk taps or a second vocabulary matrix | High | Unnecessary for the proposed interface | **KILL** |
| Learned ConfidenceGuard and optional BayesianCopyGuard B3 | None if preserved | Protects model compatibility and both document bounds | **KEEP-AS-IS** |
| Prefix survival scheduling with an ordinary one-token fallback | None | Avoids unprofitable verification, especially on CPU and at high load | **PROMOTE** |
| Add guard statistics to scheduling, train a separate answer-confidence probe | None | Conditional on calibration and incremental utility | **CHEAP-TEST** |
| Reward high confidence, low entropy, large copy gates or acceptance directly | High if fed back | Misstates correctness and can reward repetition | **KILL** |
| Transactional multi-row verifier, deterministic replay and versioned KORA2 sidecar | None | Required for correct acceleration | **PROMOTE** |
| Stopped-gradient refresh during RLVR, fork-only exploration, upper-clipped CISPO | None for pretraining | Conditional on rollout cost, support and effective sample size | **CHEAP-TEST** independently |
| Always verify eight slots, force suffix tokens, or adapt B3 with speculative feedback | None for pretraining | Can slow decoding or change its law | **KILL** |

**Decision.** Freeze the pretraining design. Train KoraFlash after pretraining, with a separate optimizer and a hard 30 CU ceiling. Begin with one layer and no hints. Benchmark exact suffix lookup alone before spending on learned hints. At batch one, start profiling at two proposals on CPU and four on GPU. Allow six and eight only when the measured cost and calibrated survival justify them. At saturation, allow zero speculation. No speedup is a release promise.

**Planning estimates.** With the assumptions in Section 7, a conservative B1 Vulkan Q8 case moves from 925 to 1,717 output tokens/s at k=6. On CPU Q8 the same width slows down from 337 to 317. The 49.4 CU RLVR example yields 13.4% more collection cycles if actual batched rollout generation accelerates 1.30x. Measure acceptance on the final checkpoint before enabling either profile.

**Correctness rule.** Greedy and seeded replay can reproduce serial token IDs. Independent rejection sampling preserves the target distribution, with no promise of the same sequence for a fixed seed. A stale copy hint may waste work but must never override the target.

**Reader guide.** Sections 1 and 2 distinguish the source code from the proposed flagship. Sections 3 through 6 define the draft, transactional state, guards and scheduling. Section 7 gives the performance model. Sections 8 and 9 budget training and RLVR. Section 10 gives the release tests. The appendix is an executable calculator.

**Scope and evidence, 24 December 2026.** Kora-150M is v1. The flagship is **Kora v2**, the 510M-A160M sparse squared-ReLU MoE with a 1,000 CU program envelope and a target of approximately 29B tokens. Earlier directory names describe research stages. This specification used 0 CU, read-only local evidence, public papers and offline arithmetic. No model was trained, no GPU session was contacted and no inference implementation was modified. Numerical serving and RLVR results below are scenarios. PROMOTE authorizes an engineering priority within this design. Shipping still requires Section 10.

## 1. What the evidence supports

### 1.1 Model identity and shape contract

| Property | Measured or implemented source | Proposed KORA2 costing contract |
|---|---|---|
| Trunk | [M1 configuration](../kora_moe/v10_models.py) enforces 12 layers, d=512, 8/4 GQA, vocabulary 16,384 plus an input-only BOS, context 1,024 | 14 layers indexed 0..13, d=768, 12 query and 4 KV heads of 64, output vocabulary 32,768, context 4,096 initially |
| FFN | [M1 contract](../kora_moe/v10_contract.py) uses 12 experts, top two at layers 2..9, expert width 576. Dense widths are 2,304 then 2,256. Shared widths at routed sites are 1,152 on 2..7, 1,104 on 8 and 1,056 on 9 | G4 sweep shape ([tuning script](../benchmarks/kora_v2_preflight/tune_v3_throughput.py)) uses dense 3,168 on 0..1, shared 1,440 plus two of 24 experts of width 864 on 2..13. All FFNs use down(ReLU(up(z))^2) |
| Routing | [M1 selection](../kora_moe/v10_moe.py) chooses two distinct first maxima of FP32 logits plus detached load bias. Weights come from the original two logits | Preserve ordered IDs, lower ID on exact ties, shared output plus twice the probability-weighted expert sum, zero dropped assignments and no inference load updates |
| Residual and memory | [M1 blocks](../kora_moe/v10_frontier.py) have two mHC2 branches, two four-tap Canon filters, gated GQA and token-local depth mixing. Static sites 1,10 and semantic readers 3,6,9 | Model the sweep's static sites 1,10 and readers 3,7,10. Use the actual export for order, sites, RoPE pairing, theta, special IDs and cache precision. Reject a mismatched sidecar |
| Time attention | M1 is full causal. The [Step 17 small controls](../kora_v2_freeze/v11_contract.py) separate the FastWeight and SWA arms and use a 256-token window in the latter | Use the sweep's 10 local layers with W=1,024 including self and globals 3,7,11,13. Layer 13 is a forced final global. The resulting 10/4 count follows the 3:1 pattern with a partial last group |
| Semantic state | [Arena D4](../kora_v2_frontier/v10_models.py) adds FastWeight at the last reader. [M1](../kora_moe/v10_models.py) has a static learned SharedSemBank | Treat FastWeight as a manifest flag. Support exact rollback if present. Do not insert it to enable drafting |

The [M1 contract](../kora_moe/v10_contract.py) records 107,496,592 stored and 60,310,672 route-adjusted parameters with one MTP head. Its [fixed-prefix result](../benchmarks/kora_moe/summary.json) accepted 238/371 first greedy proposals, including 43/54 code and 78/128 English. This is a useful stress prior. It supplies neither a KoraFlash survival curve nor a depth/acceptance correlation.

**Which parameter count buys bandwidth?** The [sizing template](./kora_v23_and_v3_blueprint.md) gives 509,650,330 stored and 159,294,874 active with its 7,622,528-parameter auxiliary draft. Excluding that module gives 502,027,802 and 151,672,346. Squared ReLU with 1.5 times the width has the same two-matrix count as the template's three-matrix FFN. The [separate preflight](../benchmarks/kora_v2_preflight/g4_v3_preflight_results.json) reports 507.70/157.35M with its own auxiliary module and 501.78/151.42M without. Keep the 510M-A160M name. Use the no-MTP template for estimates, and recount the exported image before benchmarking.

### 1.2 What was timed

The [G4 tuning record](../benchmarks/kora_v2_preflight/g4_v3_tune_results.json), row `4K_SWA1024_B16xA2`, records 131,072 positions per step, 859.7 ms forward/backward, 100.2 ms optimizer, 959.9 ms total, **136,547 train positions/s**, 54.90 GiB allocated and 55.34 GiB reserved. The 8K B8xA2 row records 128,816 positions/s and 54.15 GiB allocated. The timing code ([tuning script](../benchmarks/kora_v2_preflight/tune_v3_throughput.py)) takes eight timed steps after three warmups. The projection assumes 92% utilization and 797.45 CU, despite the abbreviated historical field name. These measurements use a simplified synthetic workload. The [freeze comparison](kora_v2_architecture_freeze.md) separates profiles and budgets.

```text
136547 * (797.45 / 12.35) * 3600 * 0.92 = 29.20176 billion positions
```

The sweep uses random IDs, simplified mHC, hashed lookup proxies, and a small Q/K auxiliary term in place of full pointer likelihood. It has no production DepthRoute bank, full Witness/guard path or online FastWeight recurrence. The number cannot establish full training throughput, decode speed or the final anchor map. The [program allocation](./kora_v3_dec2026_frontier_synthesis.md) already assigns 30 CU to drafting and 49.4 CU to RLVR. Do not deduct either twice. At the same rate and utilization, 30 CU is approximately 1.10B pretraining positions of opportunity cost.

The primary [Vulkan audit](../kora_rs/audit_vulkan.json) uses the `benchmarks` series, one 189,108,388-parameter synthetic KORA1 image per format, eight prompt tokens and 64 generated tokens at B1. Medians over three runs include host submission and readback, excluding prefill and warmup. Memory columns are MiB.

| Format | Ryzen live B1 tok/s | RX 7900 XTX B1 tok/s | RX B1 MTP | RX B32 aggregate | Packed weights | B1 buffers | B1 peak dedicated |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 220.20 | 1,071.21 | 875.67 | 13,401.02 | 361.50 | 367.67 | 397.75 |
| Q8 | 430.07 | 1,249.42 | 1,079.03 | 14,433.05 | 183.64 | 189.81 | 219.49 |
| Q4_0 | 537.03 | 1,447.23 | 1,195.92 | 14,363.99 | 102.36 | 108.53 | 138.24 |

The synthetic MTP accepted **0/567** offered tokens across formats. Its slowdown is a real warning about unproductive proposals. The B32 numbers describe 32 independent lanes. They cannot be applied to a single sequence. The earlier CPU audit (`../benchmarks/kora_rs_step10_cpu.json`) gives B32 aggregate 946.58 Q8 and 1,113.92 Q4_0 tok/s with AVX-512, useful for bounding sustained small-matrix work.

## 2. DepthRoute decision and the feature interface

### 2.1 Preserve the exact operation

In [arena features](../kora_v2_frontier/v10_models.py) and [M1 features](../kora_moe/v10_models.py), take `h_i = 0.6*x0 + 0.4*x1` before depth routing, Static, semantic injection and the layer. The two-stream seed uses the embedding plus and minus a 0.05 channel-rolled offset. At an anchor store `a_i = h_i / sqrt(mean(h_i^2)+1e-5)` in FP32, without an affine gain. Append before reading, so the current layer can see its own pre-route anchor. For i>0 the [depth module](../kora_v2_frontier/v10_core.py) performs a softmax over depth independently at each token.

```text
K = number of visible anchors
(w_id,w_1,...,w_K) = softmax([b_i + ln K, dot(q_i,a_1),...,dot(q_i,a_K)])
r_i = w_id*h_i + sqrt(mean(h_i^2)+1e-5) * sum_j w_j*a_j
V_i' = lerp(V_i, V_0, sigmoid(value_logits_i))        # per KV head
```

Here `a_1..a_K` enumerate the visible bank in insertion order. The query is learned per layer. Its scores vary by token through the keys. The identity logit starts at 3.5, so with flat zero scores its weight is about 0.971 regardless of K. Value logits start at -2. Static and semantic corrections follow, then the same net correction goes to both streams. Value zero lives only for the current token tile. There is no cross-token depth cache.

**Exact placement audit.** Both 12-layer references use `i % depth_stride == 0`, stride 3, hence 0,3,6,9. Extending that rule to 14 gives **0,3,6,9,12**, with 39 anchor reads across 13 routed layers and `13*(768+4+1) = 10,049` route parameters. The [legacy production template](./kora_v23_and_v3_blueprint.md) uses stride 4, giving 0,4,8,12. The requested **0,3,7,10,13** is a valid explicit five-site map, also obtainable by rounding the 14-layer depth grid to nearest with halves up. No inspected 14-layer run proves that bank exists.

| Export case | Action after freezing | Pretraining cost |
|---|---|---|
| Manifest actually declares 0,3,7,10,13 | Borrow those exact pre-route normalized anchor tensors | Zero |
| Manifest declares stride 3 | Prefer its real 0,3,6,9,12 bank. For the requested map, borrow 0,3 and normalize the already computed pre-route reads at 7,10,13 in the adapter | Zero |
| Other schedule, including stride 4 | Borrow exact intersections and independently normalize missing taps. If fewer than five genuine anchors exist, use an explicit five-tap adapter profile | Zero |
| Missing internal interface | Add a read-only inference/export hook at the named pre-route points. Refuse an incompatible profile or fall back to ordinary decode | Zero |

The observer must never append an extra checkpoint to `DepthRoute`. A new anchor changes the softmax denominator, the identity prior and future layer inputs. Record both `route_anchor_ids` and `tap_ids`, stage, order, dtype and RMS epsilon. The adapter alone sees `[B,T,5,768]`. Capture detached views while live, convert to private BF16 tiles and free after projection. Five BF16 vectors cost 7,680 bytes per retained row, 30 MiB per full 4K lane if materialized. Only the last 256 committed rows need history projection at prefill. The hook is absent from the pretraining graph, optimizer, RNG, checkpoints and communication. Serving and post-training projection have a real cost.

### 2.2 Comparison with Kimi

[The cited report, Section 2.2](https://arxiv.org/html/2607.24653v2#S2.SS2) describes **Kimi K3**. The [K3.1 Pro model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) describes post-training from K3. The [K3.1 Pro configuration](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json) independently confirms `attn_res_block_size=12` with 93 language layers. This gives seven full groups plus a nine-layer tail. The equations below follow the K3 report. [Block AttnRes](https://arxiv.org/abs/2603.15031) accumulates layer outputs into completed block sums, uses the embedding and current partial sum as sources, scores RMS-normalized keys with learned pseudo-queries, and mixes the unnormalized values. K3 uses eight groups of up to twelve layers plus the embedding source and a final aggregation. Its inter-block work can be batched, with an online softmax merge for partial sums.

Kora stores normalized snapshots of the evolving two-stream read, has an explicit identity term and a separate V0 route. Both address depth per token. Replacing Kora's path would alter residual magnitudes, gradients, mHC2 inputs and cache parity. A five-vector bank on 14 layers offers little room for Kimi's large-scale communication savings. **KEEP-AS-IS** for pretraining. **CHEAP-TEST** a post-hoc tap comparison against the native bank and an equally sized last-state-only control. A measured gain there would justify the feature interface alone.

## 3. KoraFlash design

### 3.1 Time indexing and outputs

Use a one-token pipeline. The target cache contains `x[0..t-1]`. A target draw `x_t` is already known and held pending. The drafter sees its embedding, committed features through `t-1` and no target state from `t` onward. It proposes `y_j` for `x_(t+j)`, j=1..k. A single causal target call consumes `[x_t,y_1,...,y_k]`. Row 0 scores `y_1`, row k scores the all-accepted bonus. This explicitly pays for **k+1 target rows**. In the performance tables `k=1` means a normal one-row step with no drafter. Implementation variables should use `proposals=0` for that case. The transaction supports every draft length 2..8. The scheduler uses 2,4,6,8.

Adopt the one-pass masked block and per-layer history injection from [DFlash, Section 4](https://arxiv.org/html/2602.06036v2#S4). Use [DSpark's conditional survival and hardware-aware scheduling](https://arxiv.org/html/2607.05147v1#S3.SS2). Omit its sequential Markov head in the first version. This is a one-step denoiser. The clean anchor, hinted masks, target verification and optional correction are separate operations.

### 3.2 Implementable tensor contract

Let `D` be 1 or 2 independent draft layers, `C` the drafted capacity and `k<=C` the prefix actually verified. The fixed-width cost tables use `C=k`. All projections are bias-free except the two scalar heads. Use FP32 RMS reductions with epsilon 1e-5, standard pre-norm residuals, BF16 draft history, 12 query and four KV heads of width 64, and the target's exported RoPE convention and document-relative indices. No new vocabulary rows, MoE, Canon, recurrent state or CopyDoc branch in the adapter.

1. For committed row s, form `z_s = rms0(W_f concat(a_s[0..4]))` with a parameter-free RMS and `W_f[768,3840]`. Apply once per retained target row. Keep only the last 256 projected positions in the current document. During prefill the projection may run only for that tail. During verification store trial taps temporarily and project the accepted input prefix only.
2. Layer l maps history with its own `W_KV[l,512,768]` applied to `z_s`. Reuse that matrix for the block KV. Split K and V into four heads. Apply learned 64-channel K norm and RoPE to keys. Store these history K/V pairs in a dedicated per-layer ring. They never come from the target's time-attention KV. Incremental storage is `2*4*64*2 = 1,024` bytes/row/layer, 256 KiB/layer at full history.
3. Block input `X[0] = rms0(E[x_t]) + slot[0]`. For j>0 use the mask/hint expression in Section 3.3 plus `slot[j]`. E is the frozen target embedding and `slot[9,768]` is learned. The mask is a private 768-vector, never a tokenizer ID. Normalize the mask and hint to comparable scale.
4. For each layer set `u=RMSNorm(X)`. Compute `Q=W_Q u`, `[K_b,V_b]=W_KV u`, with learned Q norm and the same K norm and RoPE as above. Each row attends to same-document history `max(doc_start,t-256)..t-1` and **all** rows 0..C in its own masked block, including itself. Attention logits are divided by 8. There is no history query or history-to-block write. Concatenate history and block KV before softmax or use an algebraically equivalent online merge. Set `X <- X + W_O Attn(Q,[K_h,K_b],[V_h,V_b])`, then `X <- X + W_down (ReLU(W_up RMSNorm(X))^2)`. FFN width is 1,536.
5. The final learned RMSNorm feeds the shared frozen output matrix `E_out[32768,768]` for slots 1..C. Produce independent categorical proposals given this deterministic block. Any proposal temperature, token filters or quantization are part of q. The target remains authoritative. Destroy all candidate block KV after this call. Even accepted block activations attended to unverified slots and must never enter the next history.
6. A separate sigmoid linear head sees the 768 normalized hidden channels and 16 detached scalars per slot. Fit it with frozen draft features or stop its gradients at that input. Use the same input definition in serving and supervision. One bias is included. Section 6 defines the features, calibration and policy.

| Trainable component | Parameters |
|---|---:|
| Five-tap fusion | 2,949,120 |
| Mask, nine slot vectors, final norm | 8,448 |
| Ten-feature hint gate with bias, survival head with bias | 11 + 785 |
| Each layer's Q, KV and O | 1,572,864 |
| Each layer's two FFN matrices | 2,359,296 |
| Each layer's two width norms and two 64-dimensional Q/K norms | 1,664 |
| **One layer / two layers** | **6,892,188 / 10,826,012** |

The frozen head has 25,165,824 weights. Tying saves storage. It still costs 50,331,648 FLOPs per proposed slot and a second read if the target call evicts it. The two-layer candidate adds 3,933,824 parameters, 256 KiB per lane, an extra sequence of kernels and one more KV projection on accepted rows. Compare at equal wall cost, including prompt prefill. Keep layer two only with at least 3% more end-to-end output tok/s over the tuned one-layer winner on the relevant backend, a positive paired confidence bound, and no tail-latency regression beyond the release gate.

### 3.3 Exact suffix hints and a weak prior

[CopyDoc and Witness](../kora_v2_frontier/v10_core.py) use one 64-dimensional source alignment. Column s labels token `x_s` using a key from `s-1` and a value from s. The score includes learned one- and two-context matches. Witness computes an unmodified masked alignment first, shifts the previous raw row one column on a confirmed next symbol, applies local credit and a separate lift term, and saves the **raw** row. Never substitute the final reweighted alignment for that row.

Maintain a document-local index keyed by (n, token tuple), n in {2,3,4}. A practical bounded variant stores a rolling hash and up to eight most recent ends per key. Compare the full IDs after every hash hit. Collisions and eviction may only reduce hint recall. The committed index ends at t-1. Assemble the query suffix by including pending `x_t` virtually. A candidate ending at historical e must satisfy all of the following conditions.

```text
x[e-n+1..e] == x[t-n+1..t]
doc_start <= e-n+1,  e <= t-n,  e+1 <= t-1
available = min(C, t-1-e, contiguous legal tokens after e)
hint[j] = x[e+j] for 1 <= j <= available
```

Reject missing, BOS, stop, role-control and disallowed source spans. Respect request isolation, visibility and copy restrictions. Never read a continuation beyond t-1, wrap a source, chain a hint into another lookup, or search a rejected branch. Order survivors by longest n, highest previous raw mass `raw[t-1,e]` on the now-confirmed `x_e=x_t`, longest available continuation and most recent e, in that order. This aligns to column e+1 in the next row. Waiting for `alpha[t,e+1]` would require an extra target step. Missing raw mass contributes zero. Prefer a single coherent span per block.

For a valid hint use a sigmoid gate over exactly ten bounded scalars. Use `n/4`, `j/8`, `available/8`, `ln(1+t-e)/ln(1+context)`, clipped `ln(1+N*raw[t-1,e])/3`, previous Witness lift divided by 3, original copy gate g, effective lambda, clipped base log-pmax divided by 12, and the fraction of tied longest matches agreeing on this slot. N counts legal sources in the previous row. Use zero for missing optional statistics. Clamp the log-lift feature to [0,1]. Initialize weights to zero and bias to -2. For a missing hint branch before the embedding lookup and set gate exactly zero.

```text
hint_gate_j = valid_j * sigmoid(b + dot(w,features_j))
X[j] = slot[j] + (1-hint_gate_j)*rms0(mask) + hint_gate_j*rms0(E[hint[j]])
```

For an exact hit on `A B` in a committed prefix `A B C D ... A` with pending `B`, the legal hints begin with `C D`. If the historical `C` is a forbidden control token, leave every slot masked. The gate modifies draft inputs only. A stale variable, copied number with a new unit, outdated document clause, repeated header or common punctuation can spoil several slots through bidirectional attention. Train with whole-span dropout, suffix truncation and plausible wrong continuations. Recompute observable features from the substituted evidence, with no corruption flag. Compare no hints, raw deterministic suffix proposals, hard embeddings, gated embeddings and oracle-clean diagnostics on the same prefixes. A hard proposal has a point-mass q and still requires verification. Measure first-error position, survival on correct and stale spans, no-hit overhead and net speed by domain. Disable learned hints if the aggregate improvement is below 2% or a stale-hint slice loses more than 5% throughput versus mask-only. Never train the target to agree with the hint.

## 4. Verification and rollback are one contract

### 4.1 Three exactness claims

Let `p_j` be the serial target's actual law for the next token after `x_t,y_1,...,y_(j-1)`. Use the full base softmax plus normalized CopyDoc mass, optional Bayesian factor and runtime policy in serial order, including repeated source IDs, admissible masks, temperature and nucleus sampling. Compute each row from its own causal prefix. The trunk can run in parallel across rows. Predictor updates, EchoGuard, sampler constraints and stop decisions obey prefix order.

| Mode | Decision | Guarantee and limitation |
|---|---|---|
| Greedy | Propose draft argmax, accept iff it equals the target argmax with the same stable tie rule. On mismatch use the target winner | Identical IDs and bytes to greedy for the same target image, backend, numerical path and policy |
| Seeded replay | Compute the serial target draw using the exact same request seed and absolute output position. Accept iff the proposed ID equals that draw. Otherwise use that draw | Pathwise equality to serial sampling. Drafts may be deterministic, independently sampled or use the same per-position uniform for coupling. Calibrate this acceptance rule separately |
| Exact rejection sampling | Draw from the actual q with independent draft randomness. Accept y with `min(1,p(y)/q(y))`. At the first rejection draw the correction from normalized `max(p-q,0)` | Exact target **distribution** under the specified random law. Same-seed token equality is generally false |

The [speculative sampling identity](https://proceedings.mlr.press/v202/leviathan23a.html) follows because accepted mass at v is `min(p(v),q(v))`. Rejection has total probability `Z=sum_v max(p(v)-q(v),0)` and adds precisely the missing mass. Induction on the first uncommitted position proves sequence equality in law. A proposed symbol with q=0 indicates a bug. If Z=0 rejection is impossible. A zero p rejects a positive-q draw. Do not repair a numerical discrepancy with an epsilon or draw a fresh unadjusted p after rejection. Use a certified implementation or disable rejection mode before sampling. The same-seed counterexample is immediate for p=q=(1/2,1/2) with independent proposal and serial streams. Every proposal is accepted but the first IDs differ half the time.

For sampled rejection, **choose k before drawing the current block's IDs or coins**. Deterministic logits and committed features may influence it. Conditioning verification on sampled favorable proposals and then using their original q biases acceptance. If C>k, keep the prefix laws from the actual C-wide pass. Shortening a bidirectional block changes its logits. At a rejected position retain all q masses or deterministically regenerate the exact same row with the original masks, width and history. Use separate counter domains for proposal, acceptance, correction and bonus. The seeded-replay route always uses the unchanged serial counter for the target.

**Finite precision.** The [Rust sampler](../kora_rs/src/sampling.rs) and [WGSL path](../kora_rs/src/gpu/sample.wgsl) use 46-bit relative mass scaling, stable cutoff order, token-ID CDF order and 53-bit draws. Rust uses a floating-point product for the final index. WGSL uses integer arithmetic. Do not assert cross-backend bit equality. For an integer KORA2 sampler using `floor(u*A/2^53)` for total mass A and cumulative masses C, the exact category counts are `ceil(C_v*2^53/A)-ceil(C_prev*2^53/A)`. With both laws on this grid, draw a uniform integer below the sampled q count and compare with its p count. Sample the positive count differences by an unbiased bounded integer draw. Use widened intermediates, exact cutoff rules and rejection of out-of-range integers. This reproduces the implemented grid law under independent uniform bits. If the serial path still uses rounded FP64 products, derive its true intervals or use seeded replay. Do not silently substitute ideal softmax probabilities for quantized, masked or truncated draws.

### 4.2 Transaction protocol

The [arena cache](../kora_v2_frontier/v10_cache.py) supports one draft and stores at most first/end FastWeight states. Its `finish(keep)` cannot safely support all intermediate prefixes by raising the width limit. The [small SWA prototype](../kora_v2_freeze/v11_cache.py) already illustrates deferred ring writes. KORA2 needs the following per-lane extension.

```text
prefill(prompt) -> committed state S, pending target ID x_t, evidence for x_t
cycle(S, pending, limit):
    choose draft capacity C before using any new randomness
    if C > 0: make block distributions and pick k <= C
    else:     k = 0
    propose y[1..k] using the configured mode
    begin(base=S.pos, width=1+k)                       # committed buffers read-only
    tile = [pending.id] + y
    trial = target_causal_rows(S, tile)              # logits, pointer rows, state tape
    for i = 0..k:
        consume tile[i] in private serial policy state
        observe ORIGINAL previous-row evidence for tile[i], or reset on BOS
        save prefix state at m = i+1
        if terminal or budget exhausted: finish(m), return tile[:m] and no pending
        build p_next from trial[i] and private policy state
        if i < k and proposal i+1 passes: continue
        next = correction on rejection, otherwise target bonus
        pending_next = (next, original evidence for next from trial[i])
        finish(m), return tile[:m] and pending_next
```

The pending ID is known but has not been consumed by the target cache, charged to the output budget or streamed under this convention. The first rejection after `a` accepted drafts keeps `m=1+a` inputs and discards `r=k-a` rows, including the first wrong token. The correction becomes the next pending ID. With full acceptance, keep k+1 and carry a bonus. Never both append and rescore a correction as an extra committed row. The sequence `[x_t,A,B,C,D]` with A and B accepted and C wrong commits three inputs, drops C and D, and carries the correct replacement for C. At stops suppress the bonus, flush an already chosen terminal ID through the serial terminal policy, and avoid outputting control IDs or extra text. Clamp width to remaining real context and output room. Use the normal path for a one-row tail. If a length cap ends at the last input, do not draw, count or store another bonus. Handle empty prompts by inserting the manifest's legal BOS before prefill. On cancellation or backend failure `finish(0)` restores the original pending ID, counters and state. No candidate bytes may escape to a stream.

### 4.3 Prefix state tape

Let b be the original cache length and `e=b+m`. Positions are absolute within the cache generation. Masks also track the last committed BOS. Use a single writer per lane, immutable committed history during verification and a generation tag for stale buffers. After the decision, install the selected prefix atomically. Clear or invalidate the rest and complete the device fence before reusing storage.

| State | Stage during one verification | Install for m>0 |
|---|---|---|
| IDs, history, RoPE, Static | Save IDs, previous two symbols, document cuts, positions, EOS/stop automaton and any sampler constraints per prefix. Distinguish MISSING from BOS | Publish exactly the first m, last valid cut and relative offsets. Do not shift a live global document to make room |
| mHC2 and V0 | Stage each final two-stream vector and the final hidden row, with the serial precision. HC mixes only across depth and V0 is local to this tile | Save row m-1 for diagnostics and conditioning. Never seed the next token from those streams. Discard V0 |
| CanonConv | For each of 14 layers and both branches, concatenate the previous three ordered **post-RMS, pre-convolution** inputs with the trial input rows. The fourth tap is current. Mask each lag across BOS | For concatenation H take zero-based `H[m:m+3]`. Zero entries before the retained document. Scatter valid positions e-3..e-1 to `position mod 3`. Keep the BOS input when legal. This handles r>3 without inverse arithmetic |
| Local GQA | Stage rotated K and value-routed V in cache dtype. At row p, read old plus staged keys with `max(doc_start,p-1023) <= s <= p` | Write the m rows to `p mod 1024` only now. Keep absolute tags. On an in-place backend journal *every* overwritten cell and tag, restoring discarded writes in reverse order before moving the cursor |
| Global GQA | Preallocate four append-only histories. Staged rows are visible only to legal queries in the same document | Set valid end e. Invalidate trial suffix, preserving all prior global rows. Refuse context overflow |
| CopyDoc | For each source save the shifted previous key, current value and ID, plus the unshifted last key for each cut. BOS is never a legal source | Commit the first m source records, save the unshifted key from row m-1, and truncate legal width to e |
| Witness and suffix search | Stage each **pre-Witness** raw alignment, padded for shifted access. Read the previous committed row for the first query. Keep lookup changes private | Install raw row m-1 truncated to e with prior documents masked. Update suffix lists for committed tokens only. Reset on a committed BOS. Discard rejected links and lifts |
| SharedSemBank, router, DepthRoute | Fixed keys, values, bias, EMA and layer parameters stay read-only. Retain the selected taps and summary weights for each row | Project only the m retained taps to draft history, advance its ring by m and discard masked-block KV. Publish no usage or load updates |
| FastWeight | Save the immutable incoming carry and one exact state per trial prefix, including any BOS resets | Select the state at m as in Section 4.4 |
| ConfidenceGuard, Bayesian guard, EchoGuard | Original g is a per-row result. Stage the four evidence sums, pending original-label log scores, optional echo/fence history and known-token status | Install evidence through the m consumed IDs, and new pending evidence for the actual correction or bonus. Never observe a rejected proposal or count pending evidence twice |
| Random draws, branch version and stream | Use position-indexed target draw counters, a separate draft RNG domain, private stop and UTF-8 state and a frozen model/adapter version | Release only committed IDs and metadata. No accepted counters, adaptive statistics or RNG consumption from aborted trials |

For m=0 no part of the old state changes. A rejected BOS must be observationally inert. For a committed BOS clear prior-document eligibility before subsequent reads, including attention windows, Canon lags, Witness, suffixes, evidence and draft features. A new lane or RL branch gets its own mutable state. Shared pages require copy-on-write. A window cursor decrement alone cannot recover overwritten values.

### 4.4 FastWeight is a separate carry

The [static bank](../kora_v2_frontier/v10_semantic.py) selects a shortlist of eight product keys, applies a LatinXOR correction and reads four values per head. The [D4 dynamic reader](../kora_v2_frontier/v10_fast.py) reuses the first normalized semantic query and the bounded first value channels of the normalized reader input. A gated read is added before the reader's output projection. Only this extra matrix evolves.

For each head let k be a column key and v a column value. The three scalar controls use the frozen reader parameters.

```text
alpha = .75 + .245*sigmoid(decay)
beta  = .10 + .80*sigmoid(write)
gamma = .5*tanh(gate)
P_i   = alpha * fp32(S_(i-1))
r_i   = P_i^T k_i
S_i   = bf16_round(P_i + k_i [beta*(v_i-r_i)]^T)
output_i = gamma * r_i
```

BOS clears P and k, reads zero and cannot write. There is a rounding barrier **after every token** in BF16 mode, including prefill. The implementation uses the stepwise path for rounded caches. Its 64-row WY triangular solution is a different numerical path. A single BF16 cast at the end of a WY tile does not implement these semantics.

- For the arena shape `[4,32,64]`, 8,192 BF16 elements occupy 16 KiB per lane. Nine trial states cost 144 KiB additional at k=8, or 160 KiB including the original. If the exported value width is 128 as in the production-size static template and the dynamic reader inherits it, double those numbers. Require manifest dimensions. Static bank size never determines carry precision by itself.
- Save `S_0` and stage `S_1..S_w` during a short scan inside the last reader. Keep `S_(w-r)` and erase the suffix. This keeps the trunk parallel except for the small recurrence. A low-memory alternative logs k,v and reset bits and replays m updates from the original carry, with the same precision and reduction order.
- Across a 64-row boundary, preserve the pre-block incoming carry, true token count and partial-tile metadata. In a canonical per-token implementation the carry and count suffice. If an FP32 implementation retains unfinished WY tiles, save the tile origin, incoming state, occupied length and original K/V/reset operands. Rebuild the retained partial tile from that origin under the same grouping. Never invert a rounded outer product or subtract a suffix. Use the serial serving reference if WY regrouping changes any requested equality.

## 5. Keep the guards separate

### 5.1 Learned mixture

For `b=softmax(base_logits)` and normalized valid copy distribution `c(v)=sum_{s:x_s=v} alpha_s`, the [exact learned gate](../kora_moe/v10_core.py) is

```text
z = clamp(stop_gradient(log max_v b(v)), -12, 0)
g = enabled * sigmoid(pre_gate + confidence * (z+3)/3)
p1 = (1-g)*b + g*c
```

`pre_gate` already includes the context, peak source score and Witness term. The learned coefficient starts at -0.35. When no valid source exists the gate is zero. ConfidenceGuard has **no recurrent lambda state**. The calibrated probability that a continuation is safe, a free-form answer is correct, and the magnitude of the copy gate are three different quantities. Margin and entropy are proposed side features. The confidence term in the current gate consumes detached log-pmax only. Do not assume it is calibrated for any of the other tasks.

### 5.2 The two document bounds

The [frozen BayesianCopyGuard](../kora_moe/v10_bayes_guard.py) works on the same hidden states and observed labels for b and p1. Index four classes by the number of cuts in `(0.05,0.15,0.35)` satisfying `g >= cut`. Use the original g. Start d at zero on BOS. Before token y in class j compute

```text
rho = sigmoid(sum_c [log_sigmoid(d_c) + ln 2])
f   = rho + (1-rho)*sigmoid(d_j)
lambda_B3 = g*f
p3 = (1-f)*b + f*p1
d_j += ln p1(y) - ln b(y)             # after observing y only
```

B3 starts at f=0.75. Its prior puts 1/2 on always using p1 and distributes 1/2 uniformly over 16 fixed masks that choose b or p1 independently per class. Multiplying those class likelihoods yields the stated rho and class posterior. For a document of fixed, causal traces write `P_1` for the product under p1, `P_m` for a mask and L for cumulative negative log base two. Then

```text
P_B3 = (1/2)*P_1 + (1/32)*sum_m P_m
P_B3 >= P_1/2          => L_B3 <= L_B0 + 1 bit
P_B3 >= max_m P_m/32   => L_B3 <= min_m L_m + 5 bits
min_m L_m = L_B0 - sum_c max(0,-d_c/ln 2)
```

The all-on mask also contributes 1/32, so the first inequality sharpens to `log2(32/17)=0.91254` bits. B2 separately mixes the two global choices with equal prior and has a one-bit bound against the better global choice. The two B3 guarantees apply per document in real arithmetic. The implementation uses natural logs internally and converts cumulative losses to bits. They do not promise improvement on every document, correctness, calibration, or a regret bound for top-p, temperature, EchoGuard or any other transformed sampler.

**Non-negotiable invariants.** Predict before observe. Preserve the fixed prior, class cuts, document reset and original log scores. Score the actual consumed token, including a replacement, against the original unadjusted mixture. Never feed B3, a hint, a reward, an acceptance result or a sampled-policy score into the evidence. Run ordered updates on the speculative branch and commit only the retained prefix. A parallel exclusive scan must give the same per-document order in strict replay. Preserve zeros at BOS and avoid rounded cross-document subtraction. Any new multiplier must live outside this path. If changing the policy during RL, reset and evaluate on each frozen version separately.

The [M1 archive](../benchmarks/kora_moe/summary.json) has 448 guard documents across five slices. The largest observed excess is 0.912537159 bits over B0 and 4.978058107 bits over the best mask. Code BPB moves from 0.77002234 to 0.77006554 and overwrite from 0.99260927 to 0.99491981. These small regressions are consistent with the bounds. Keep B3 optional and preserve the caller's target mode. The [current Rust prediction path](../kora_rs/src/pointer.rs) separates original evidence from the adjusted gate. Its [generation guard](../kora_rs/src/generate.rs) currently restricts Bayesian decode to greedy. Enable sampled B3 only after a new tested contract.

## 6. Scheduling, depth signals and honest uncertainty

### 6.1 Role A | Decision before random proposals

Use two decisions. First, a small lookup table indexed by backend, format, active lanes, context bin, remaining output, sampler and recent completion rate selects ordinary decode or a maximum capacity C. Include the price of drafting, history projection, prefix state and verification. Second, one block pass produces q and slot confidence for that C. Select k from the legal prefixes of C before sampling proposals. At this stage the draft pass is already paid. Compare incremental verify and commit costs. A smaller k does not refund the larger draft pass. Keep C fixed for the recorded example, including when fitting survival labels.

The 16 side features are six causal target statistics, four hint statistics, three draft/position statistics and three depth statistics. Standardize continuous features using the training split only.

| Group | Definition available before drawing the proposals |
|---|---|
| Target, 6 | Clipped base log-pmax z, top-two base logit gap, base entropy divided by ln V, original g, effective lambda, last Witness lift. These come from the row that predicted the known anchor |
| Hints, 4 | Matched n/4, covered-slot flag, normalized age, confirmed historical raw alignment feature from Section 3 |
| Draft, 3 | j/8, C/8, maximum draft probability at j under its configured law |
| Depth, 3 | Average identity mass, mean non-identity weighted anchor depth, and share of non-identity mass on shallow anchors over the last four routed layers of the last committed token |

For each selected layer i let `u_i=1-w_id,i`. Compute the second depth feature as `sum_i sum_l w_il*(l/i) / sum_i u_i` and the third with `1[l<=i/3]` replacing `l/i`. Index l by its actual pre-layer anchor. If total routed mass is below 1e-4 set both ratios to zero and rely on the identity feature. Summarize on device. Do not retain all attention matrices or inspect trial rows to choose their own verify widths. When testing the value of depth, zero those three channels before fitting the baseline. The pure scheduling control uses position, q confidence and cost only.

For the exact acceptance event A and available features F, estimate

```text
c_j = Pr(A>=j | A>=j-1,F)
S_0 = 1,  S_j = product_{i=1..j} c_i
E[accepted at k] = sum_{j=1..k} S_j
R(k) = (1 + sum_{j=1..k} S_j) / E[cycle_ms(k)]
```

Use the ratio of totals on traces. Never average per-cycle throughput ratios. For each verification rule train binary cross-entropy on reachable slots only, with the first failure negative and later slots censored. For independent rejection sampling the exact conditional soft label at a reached prefix is `sum_v min(p_j(v),q_j(v)) = 1-TV(p_j,q_j)`. For greedy use equality. For shared-uniform replay the overlap of the actual CDF intervals gives the label. An independent q draw checked against a serial p draw has acceptance `sum_v p(v)q(v)`. These labels are not interchangeable. Use stopped features and a per-slot temperature fitted on disjoint documents, checking cumulative S calibration with reliability plots, Brier score and 15 equal-count ECE bins. Merge sparse bins and revert to a static schedule if calibration drifts.

A two-slot extension is worthwhile when `(S_(k+1)+S_(k+2))/delta_ms > R(k)` for a positive marginal cost, using the same draft context. Enumerate the legal widths for the final decision because cost need not be smooth. Include the ordinary one-row path, use a minimum 5% predicted advantage before starting speculation, require headroom for the latency objective and break ties toward shorter widths. Evaluate full throughput at phase one. At phase two use the cost already incurred at capacity C plus the candidate-specific remaining cost for whole-cycle accounting. On queued systems admit prefixes jointly under a total row budget. Compare total expected output over profiled batch time, retaining prefix dependencies. Use measured costs per lane group, not a universal confidence threshold.

Start with CPU C=2, GPU B1 C=4 and optional C=6/8 for favorable traces. At B32/B64 start with k=0 or 2. At short tails, after a backend switch, with unrecognized cache semantics or without a reliable profile, use ordinary decode. Keep 1% randomized full-width audit blocks inside an offline calibration budget to avoid censoring the long slots. Freeze profiles for deterministic benchmarking. In production track exponentially smoothed measured cost, first-failure histograms and committed tokens. Fall back on sustained loss over two 256-cycle windows.

**Turning the draft off and on.** For a permanently serial lane allocate no draft cache and collect no features. For a lane eligible to resume, keep a chronological BF16 tap ring for the most recent 256 committed rows (1.875 MiB per lane) plus a watermark naming the newest projected row. While bypassing the drafter, append taps only. At re-entry project just the missing portion of the current window, with the original absolute positions and document cut. After a longer bypass rebuild that entire window and invalidate the old generation. With D=1 the worst projection costs `2*256*(2949120+393216)=1.711` GFLOP before launch and memory overhead. Charge this cost to re-entry, together with the feature-copy tax on bypassed steps. If taps were never collected, stay serial until an adequate history has been collected or a correctly versioned re-prefill is affordable. Never splice a gap with masked-block KV. The k=1 costing baseline below is fully serial.

For a short response, amortize extra prefill, warmup and re-entry time over the remaining output. For example, nominal Vulkan Q8 k=6 with 2.50 accepted saves about `0.890-1.540/3.5=0.450` ms per token. A measured 4 ms startup premium would require at least nine more output tokens even before tail effects. Use a longer minimum under uncertainty, and compare time to first emitted token as well as mean decode rate.

**Depth hypothesis, CHEAP-TEST.** Strong early-anchor reads may accompany syntax and repeated code, while diffuse or later reads may coincide with decisions. A retrieval token can also require deep context. The archived results do not pair these weights with slot outcomes. The actual scalar reduction is read-only. No optimizer or new cross-layer query is needed. Test on disjoint document and repository splits, stratified by domain, copy hit, token frequency, entropy, sampler, position and context. Compare q-only, q+guard, q+guard+hints and all features, plus within-stratum shuffled depth. Measure held-out conditional log loss, calibration, first-error curves and latency including reductions. Retain the depth inputs only with at least 1% relative log-loss improvement and 2% end-to-end scheduler gain over the best simpler model, paired by document. Never hard-code shallow=8 or deep=2.

### 6.2 Role B | Separate uncertainty reports

A small frozen-feature probe can estimate `Pr(verifier_pass | prefix, task, policy)` or answer correctness. Fit separate token and answer targets. For example, collect mean and minimum log-pmax, mean top-two gap, 90th percentile entropy, average g, copy fraction, response length and domain at the answer boundary. Fit a regularized logistic predictor with a held-out isotonic or temperature calibration stage. For early branching use prefix-only aggregates and empirical success of independent continuations. Do not let final-answer features leak into earlier decisions. Exclude content carrying an answer key. Assess Brier, log loss, selective risk at fixed coverage, ECE and domain shift against base entropy and length controls.

**CHEAP-TEST** the detached probe for telemetry and abstention decisions outside the model. A proper scoring rule such as negative squared error against a verified binary outcome can train the probe with the policy stopped. **KILL** using raw g, low entropy, draft acceptance or the probe's confidence as a policy reward. A model can increase those quantities by copying templates or collapsing diversity. Keep external task verification authoritative. If RL changes the policy, recalibrate on its new on-policy samples. Stopping the side loss prevents an extra gradient into the LM. It does not prevent RL itself from changing calibration.

## 7. Serving economics for kora-rs

### 7.1 Accounting conventions and memory residency

These are reproducible roofline scenarios for steady B1, with T=2,048 **prior** tokens in a 4K context, a single document, BF16 KV, a one-layer draft, `C=k`, a packed backend, grouped expert reuse and no early stop. Greedy verification is the costing reference. Sampled decoding, grammar, rejection arithmetic, cold prompts, calibration overhead and queueing need separate timing. Decimal MB, GB/s, GFLOP and TFLOP/s are used for work and rates. Capacity uses binary KiB and MiB. Count two FLOPs per MAC.

An expert has `E=2*768*864=1,327,104` weights and 1,632 output rows across its up/down projections. There are 12 routed sites, 24 experts each, two selected per token. Active routed weights total 31,850,496 per token. Remove 33,554,432 sparsely accessed Static and semantic table values from the 151,672,346 active count, leaving **118,117,914** working weights at one token. The remaining non-expert work set is 86,267,418. Only touched table rows incur per-token traffic.

For the proposal's packed layout define `P(N,R)` in bytes for N elements across R matrix rows. Q8 uses `N+4R` with one FP32 scale per row. Q4_0 uses `18N/32` with one FP16 scale for each 32 packed weights. BF16 uses `2N`. Matrix widths in this inventory are multiples of 32. Small parameters and sensitive controls use FP32. Count alignment padding and any nonstandard tensor from the final image separately. The [existing exporter](../kora_rs/export_kora_bin.py) quantizes two-dimensional matrices. KORA2 must pack each expert as a matrix. A rank-three tensor would otherwise remain in BF16 under the legacy exporter.

```text
d=768, V=32768, W=V*d=25165824, F=3840*d=2949120
N = W + 14*(2*d*d + 512*d) + 2*d*(2*3168 + 12*1440)
      + 2*128*d + 3*(256+512)*d + 3*64*d                         = 85573632
R = V + 14*(2*d+512) + 2*(3168+d) + 12*(1440+d)
      + 2*d + 3*(256+d) + 3*64                                 = 100608
U = 86267418 - N                                                = 693786
target_resident = P(N,R) + 4*U + 288*P(E,1632) + P(33554432,458752)
draft_resident(D) = P(F + D*3932160,768 + D*4352) + 4*(9244 + D*1664)
```

| Format | Target weights MiB | One-layer addition MiB | Two-layer addition MiB |
|---|---:|---:|---:|
| Q8 | 484.68 | 6.62 | 10.40 |
| Q4_0 | 271.58 | 3.73 | 5.85 |
| BF16 | 958.87 | 13.17 | 20.67 |

These are payload estimates. The tied head appears once in resident weights. Add runtime metadata, routing buffers, allocator/driver overhead, activations, sampler, verification tape and user concurrency separately. A device's largest single storage binding can be smaller than the image. Partition at tensor boundaries and keep per-expert offsets.

At capacity L>=1,024, main BF16 KV per sequence is `1024*(10*1024+4*L)` bytes. CopyDoc adds `256*L`. At 4K these are 26+1 MiB, at 8K 42+2 MiB. Full 14-layer BF16 KV would be 56 and 112 MiB before CopyDoc. At B64, 4K target KV plus CopyDoc alone consumes 1,728 MiB. Add 256 KiB per draft layer, 252 KiB of FP32 Canon history, 6 KiB for the two final FP32 streams, the optional carry, ID lists and a 4L-byte FP32 raw alignment per lane. Store any separate last unshifted key in serial precision. At k=8, budgeting FP32 target and draft vocabulary rows for 9+8 positions costs 2.125 MiB per lane before reuse. Additional staging includes up to nine BF16 tap rows (67.5 KiB), nine FP32 Canon inputs per branch (756 KiB total), nine raw alignments (144 KiB at 4K), 90 KiB of local KV and the FastWeight tape. Greedy can stream argmax. Rejection needs the actual residual law, including a full distribution or an exact reconstruction.

### 7.2 Traffic and compute per cycle

For n target inputs, let `u` be the mean number of distinct experts touched **per routed layer**. The trace-exact weight term is `P(E,1632)*sum_l |union_rows(top2_l)|` for ideal grouped reuse. The independence scenario uses `u(n)=24*(1-(11/12)^n)`. The bounds are 2 and `min(24,2n)`. Expert execution still does exactly 2n assignments per layer. Measure re-reads in addition to the union. Treating every expert as shared across nine positions dramatically overstates speed.

Use n=1 and zero draft work for ordinary decoding. Otherwise n=k+1, `m=1+mean_accepted`. The local contribution below assumes T>=1,023.

```text
J = n*T + n*(n+1)/2
K = 1024*(10*min(T,1023) + 4*T) + 264*T
B_target = P(N,R) + 4*U + 12*u(n)*P(E,1632)
         + (1 + rho_mem*(n-1))*K + n*0.75 MiB

M = N + 24*E + 14*(16*d + 12*d) + 12*24*d + 2*(d+128)
    + 3*(2*4*128*32 + 4*128*16 + d+512) + 2*d*39 + d+65 + 14*2*4*d
  = 118221633 MAC-equivalents per target row before time attention
F_target = 2*n*M + 4*d*(10*n*1024 + 4*J) + 4*64*J

B_draft = draft_resident(D) + P(W,V) + D*256*1024 + C*0.25 MiB
F_draft = 2*[m*(F + D*393216) + (C+1)*D*3932160 + C*W]
        + 4*d*D*(C+1)*(256+C+1)
```

K counts previously cached K/V including 1,023 prior local keys, CopyDoc K/V, IDs and raw alignment. `rho_mem` is a reread assumption. For smaller T replace `n*1024` with `sum_{j=1..n} min(T+j,1024)` and shorten draft history as appropriate. For a different anchor map replace 39 by the actual total. M includes projection, router, gate, semantic score, depth, pointer and Canon MAC equivalents. The final terms of `F_target` pay for QK and AV in GQA and the pointer. The draft charges accepted-history projection once, block work at capacity and **all** proposed vocabulary projections. It assumes combining history and block KV weight reads within each draft pass. If separate, add the reread. The formula evaluates the roofline at the mean committed prefix length. At a memory/compute crossover, average complete measured cycle times over realized prefix lengths instead. The cycle formula is a steady-state average, so m from the previous transaction can be charged to this one.

The 0.75 and 0.25 MiB allowances model extra row traffic for writes, tables, intermediate tensors and logits. They are hypotheses, distinct from allocation capacity. Softmax, normalization, packing, small sequential scans and launches are covered by effective rates and residual times. The model omits an optional FastWeight in its base count. Per token its two dominant products add approximately `4*4*32*64=32768` operations, plus decay and rounding. An unfused read/write of a 16 KiB carry and a separate state snapshot can move up to another 48 KiB per row. Profile its synchronization cost.

Use the following two survival scenarios. They describe contiguous accepted prefixes, without assuming independent accept decisions. They are deliberately favorable to a trained drafter. A weaker M1-based sensitivity follows below.

```text
conservative S = [.70,.55,.44,.35,.27,.19,.14,.10]
optimistic   S = [.90,.80,.70,.60,.50,.40,.34,.26]
```

| k | Target rows | Mean experts/site | Target MB Q8 / Q4_0 / BF16, GPU rereads | Target GFLOP | Draft GFLOP low / high acceptance | Mean accepted low / high |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2.00 | 140.9 / 89.0 / 257.8 | 0.294 | 0.000 / 0.000 | 0.00 / 0.00 |
| 2 | 3 | 5.51 | 203.6 / 126.9 / 376.2 | 0.881 | 0.142 / 0.145 | 1.25 / 1.70 |
| 4 | 5 | 8.47 | 257.3 / 159.8 / 476.6 | 1.468 | 0.265 / 0.271 | 2.04 / 3.00 |
| 6 | 7 | 10.95 | 303.4 / 188.4 / 562.1 | 2.055 | 0.386 / 0.395 | 2.50 / 3.90 |
| 8 | 9 | 13.03 | 343.2 / 213.5 / 634.9 | 2.643 | 0.506 / 0.518 | 2.74 / 4.50 |

### 7.3 Hardware assumptions and calibration

The [RX 7900 XTX specification](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html) gives 960 GB/s peak. The [Ryzen 7 9800X3D](https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-7-9800x3d.html) supports AVX-512, 96 MiB L3 and dual-channel DDR5. At DDR5-5600 the theoretical two-channel rate is 89.6 GB/s. The actual host DRAM configuration is unknown. A single Q4 working set can approach L3 size, while larger expert unions exceed it. Do not equate aggregate DDR bandwidth with a cache-resident microbenchmark. Model [G4](https://cloud.google.com/blog/products/compute/introducing-g4-vm-with-nvidia-rtx-pro-6000) as one [RTX PRO 6000 Blackwell Server Edition](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) with 96 GB GDDR7 and a published 1,597 GB/s, without B200 HBM assumptions. No B1 CUDA decode observation is present in the G4 tuning JSON.

```text
ms(B,F)       = max(B_bytes/(1e6*BW_GBps), F_flops/(1e9*P_TFps))
verify_ms     = H1 + (n-1)*h_row + ms(B_target,F_target)
draft_ms      = 0 if ordinary else h_draft + ms(B_draft,F_draft)
cycle_ms      = verify_ms + draft_ms
output_tok_s  = 1000*m/cycle_ms
```

For CPU and Vulkan anchor H1 to the measured same-format KORA1 B1 median v. From its shape (`../benchmarks/kora_rs_step10_cpu.json`), remove the draft and lookup tables, leaving 146,899,236 working weights. The corresponding proxy is `B_old=P(146817024,164544)+4*82212+40*(16*2048+512)+0.75 MiB`, using about 40 prefix tokens and FP32 KV. This gives 149.922 MB Q8 and 85.031 MB Q4_0. Effective end-to-end traffic rates are 187.3/123.1 GB/s on Vulkan and 64.5/45.7 GB/s on CPU. Fit `H1=1000/v-B_old/(1e6*BW)+delta`. Delta is the assumed extra MoE and state handling time. One observed point cannot identify bandwidth and overhead independently. The Vulkan B32 dense rate times roughly 0.30 GFLOP/token implies about 4.3 TFLOP/s useful work. The CPU B32 equivalent is about 0.28/0.33 TFLOP/s. These motivate the assumed ceilings below. For CUDA set H1=delta directly.

| Path | Effective GB/s | Effective TFLOP/s | H1 ms | Delta ms | h_row ms | h_draft ms | rho_mem |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vulkan Q8 | 430 | 5.00 | 0.5617 | 0.110 | 0.018 | 0.085 | 0.125 |
| Vulkan Q4_0 | 380 | 4.70 | 0.5772 | 0.110 | 0.020 | 0.085 | 0.125 |
| CPU Q8 | 72 | 0.31 | 0.3830 | 0.140 | 0.045 | 0.090 | 0.250 |
| CPU Q4_0 | 60 | 0.35 | 0.5849 | 0.140 | 0.045 | 0.090 | 0.250 |
| CUDA Q8 | 720 | 14.00 | 0.2500 | 0.250 | 0.010 | 0.050 | 0.125 |
| CUDA BF16 | 900 | 21.00 | 0.2200 | 0.220 | 0.010 | 0.050 | 0.125 |

The fast kernel scenario uses the table unchanged. For the slower implementation multiply BW and P by 0.8, double `rho_mem` and `h_row`, multiply `h_draft` by 1.5 and add one more delta to H1 without refitting. These are engineering sensitivities. The nominal times below use the original table. All entries exclude thermal drift and external activity.

**Target memory time / compute time, ms, before overhead**

| Path | k=1 | k=2 | k=4 | k=6 | k=8 |
|---|---:|---:|---:|---:|---:|
| Vulkan Q8 | 0.33 / 0.06 | 0.47 / 0.18 | 0.60 / 0.29 | 0.71 / 0.41 | 0.80 / 0.53 |
| Vulkan Q4_0 | 0.23 / 0.06 | 0.33 / 0.19 | 0.42 / 0.31 | 0.50 / 0.44 | 0.56 / 0.56 |
| CPU Q8 | 1.96 / 0.95 | 2.90 / 2.84 | 3.71 / 4.74 | 4.42 / 6.63 | 5.04 / 8.53 |
| CPU Q4_0 | 1.48 / 0.84 | 2.20 / 2.52 | 2.82 / 4.19 | 3.38 / 5.87 | 3.88 / 7.55 |
| CUDA Q8 | 0.20 / 0.02 | 0.28 / 0.06 | 0.36 / 0.10 | 0.42 / 0.15 | 0.48 / 0.19 |
| CUDA BF16 | 0.29 / 0.01 | 0.42 / 0.04 | 0.53 / 0.07 | 0.62 / 0.10 | 0.71 / 0.13 |

**Verify + draft ms, nominal rates and conservative acceptance**

| Path | k=1 | k=2 | k=4 | k=6 | k=8 |
|---|---:|---:|---:|---:|---:|
| Vulkan Q8 | 0.890 + 0.000 | 1.071 + 0.162 | 1.232 + 0.163 | 1.375 + 0.164 | 1.504 + 0.186 |
| Vulkan Q4_0 | 0.811 + 0.000 | 0.951 + 0.135 | 1.078 + 0.141 | 1.193 + 0.167 | 1.300 + 0.193 |
| CPU Q8 | 2.341 + 0.000 | 3.368 + 0.549 | 5.299 + 0.945 | 7.284 + 1.335 | 9.268 + 1.721 |
| CPU Q4_0 | 2.069 + 0.000 | 3.192 + 0.495 | 4.960 + 0.847 | 6.728 + 1.193 | 8.496 + 1.535 |
| CUDA Q8 | 0.446 + 0.000 | 0.553 + 0.096 | 0.647 + 0.097 | 0.731 + 0.097 | 0.807 + 0.098 |
| CUDA BF16 | 0.506 + 0.000 | 0.658 + 0.122 | 0.790 + 0.123 | 0.905 + 0.123 | 1.005 + 0.124 |

The CPU Q8 verifier is near balance at three input rows and compute-limited by five. Q4_0 crosses by three. Fewer packed bytes do not reduce expert MACs, dequantization or the number of draft head evaluations. Vulkan Q4_0 approaches balance at nine rows. CUDA remains memory-limited at B1 under these assumptions. These statements are conditional on the rates in the table.

### 7.4 Output rates and the fallback decision

**B1 output tok/s, conservative implementation and survival / optimistic implementation and survival.** Round to whole tokens for arithmetic reproducibility. These values illustrate conditional scenarios. They carry no statistical confidence interval.

| Path | k=1 ordinary | k=2 | k=4 | k=6 | k=8 |
|---|---:|---:|---:|---:|---:|
| Vulkan Q8 | 925 / 1124 | 1430 / 2190 | 1673 / 2867 | 1717 / 3183 | 1649 / 3250 |
| Vulkan Q4_0 | 1020 / 1232 | 1618 / 2487 | 1897 / 3277 | 1918 / 3597 | 1837 / 3680 |
| CPU Q8 | 337 / 427 | 433 / 688 | 380 / 639 | 317 / 567 | 266 / 499 |
| CPU Q4_0 | 388 / 483 | 480 / 731 | 410 / 687 | 346 / 617 | 292 / 546 |
| CUDA Q8 | 1343 / 2243 | 2175 / 4162 | 2583 / 5377 | 2680 / 5913 | 2625 / 6079 |
| CUDA BF16 | 1253 / 1974 | 1916 / 3461 | 2233 / 4385 | 2291 / 4767 | 2231 / 4870 |

At Vulkan Q8, k=6 in the nominal kernel case takes about 1.540 ms. A mean of 2.50 accepted proposals yields 3.50 committed tokens and **2,273 tok/s**, compared with 1,124 at k=1. With the slower kernels the same acceptance yields 1,717 versus 925. At CPU Q8 the nominal k=6 case yields 406 versus 427. At k=2 it yields 574. Never divide the optimistic speculative rate by the conservative ordinary rate.

**Minimum mean accepted proposals for break-even, nominal kernels.** Solve `1+a = cycle_ms(a)/ordinary_ms` including accepted-history projection. The last column changes only survival to `S_j=(238/371)^j`, a stress test extrapolating one M1 observation. It deliberately assumes a constant conditional pass rate in the absence of multi-slot data.

| Path | k=2 | k=4 | k=6 | k=8 | Stress tok/s, k=2 / 4 / 6 / 8 |
|---|---:|---:|---:|---:|---|
| Vulkan Q8 | 0.39 | 0.57 | 0.73 | 0.90 | 1665 / 1782 / 1731 / 1621 |
| Vulkan Q4_0 | 0.34 | 0.50 | 0.67 | 0.84 | 1891 / 2041 / 1961 / 1837 |
| CPU Q8 | 0.67 | 1.66 | 2.68 | 3.70 | 524 / 399 / 310 / 250 |
| CPU Q4_0 | 0.78 | 1.80 | 2.83 | 3.86 | 557 / 429 / 337 / 273 |
| CUDA Q8 | 0.46 | 0.67 | 0.86 | 1.03 | 3165 / 3342 / 3215 / 3026 |
| CUDA BF16 | 0.54 | 0.80 | 1.03 | 1.23 | 2632 / 2725 / 2593 / 2425 |

Further sensitivities change the implementation decision.

- At Vulkan Q8, k=8 and 4.50 accepted, the nominal 3,250 tok/s drops to about 2,508 if each row loads its own history and the expert union reaches 18 per site. With no weight reuse at all the union formula is too optimistic. Compare against serial decode and disable speculation if the tuned path fails.
- At CPU Q8, drafting eight then verifying two yields about 445 tok/s versus 574 when drafting two directly, under the same 1.25 accepted assumption. Use a pre-draft cap.
- At Vulkan Q8 k=6 a second layer raises the nominal draft term from 0.164 to 0.175 ms. At CPU Q8 k=2 it rises from 0.549 to 0.637 ms. Ignoring extra launches, approximate break-even requires another 0.024 and 0.050 accepted proposals respectively. Measure the actual launch and prefill penalty before promotion.
- The [current Vulkan layout](../kora_rs/src/gpu/layout.rs) caps context at 2,048. The [legacy CUDA path](../kora_rs/README.md) expands weights to FP32. These forecasts require tiled 4K kernels, packed Q8 or native BF16 CUDA, batched tiny expert dispatch without 16-row training padding, device-resident sampling and one small multi-ID response per lane. A scalar loop over rows or a host round trip per expert invalidates the estimates.

## 8. Post-pretrain training, capped at 30 CU

**Do this only after a target has been selected.** First measure the rolling suffix baseline and a forced-accept verifier on representative hardware. Even a perfect draft cannot beat ordinary decoding if `cycle_ms >= (1+k)*ordinary_ms`. If the measured acceptance needed for a useful speedup is implausible, return unused capacity. No KoraFlash forward, auxiliary head, new parameters, target loss term or gradient path is needed during pretraining.

### 8.1 Data and learning objective

1. Pin the target weights, special IDs, tokenizer, chat template, policy filter order and precision. Run in evaluation mode with target gradients, dropout, bias/EMA commits and optimizer updates disabled. Detach target hidden tensors and both uses of tied E. Preserve gradients from the frozen output projection into the draft hidden state. Bind the sidecar to the frozen target digest.
2. Plan **8,388,608 newly generated response tokens**, equally split among code completion/editing, verifiable math, dialogue and long-document copying. Generate from the current frozen target. Use licensed, deduplicated prompts and exclude held-out benchmarks, hidden tests and reference answers. Partition by repository, problem family, document and dialogue before generating. Per domain allocate 1,835,008 train, 131,072 calibration and 131,072 test response tokens. Quotas are ceilings. Retain complete examples and stop at the nearest smaller count. Reserve a validation shard inside train for model selection. Keep the final test sealed.
3. Half of response tokens per domain come from greedy continuations, one quarter from T=1, top-p=1 and one quarter from T=0.8, top-p=0.95. Save the actual sampler mode, generated IDs and offsets. Use 64..512 prompt tokens on ordinary examples, 1,024..3,584 on long documents and up to 384 generated tokens inside 4K. Include repeated spans, competing identical prefixes, late edits, changed quantities, no-match passages and copy-prohibited spans. Keep incorrect and low-reward continuations to reproduce the served policy.
4. Save token streams and provenance. Stream a frozen teacher pass during training, or cache a bounded pressure-tested feature shard. Never cache the whole run's vocabulary logits. At five BF16 taps the response tokens alone would need 60 GiB before prompts. Recompute target probabilities in vocabulary tiles and release them. Cap total reserved device memory at 90% of the reported usable bytes. Halve the microbatch and accumulate if necessary.
5. For each training example choose a known generated anchor `x_t` and capacity C. Give the draft only history through t-1, the known anchor, masks and legal prefix-derived hints. Build independent attention islands even for overlapping blocks sampled from the same clean response. No future target states, future boundaries, other blocks or clean future embeddings are visible. Mask invalid *losses* after EOS/BOS, truncation or padding. Do not let future EOS position determine the visible mask layout.
6. Use up to 2,048 optimizer steps, each covering four 4,096-position teacher windows, one per domain, accumulated as necessary. Pack documents with strict BOS masks. Sample 128 valid anchors per window, with replacement when needed, 32 each for C=2,4,6,8. This budgets 33,554,432 teacher positions, 1,048,576 blocks and up to 5,242,880 supervised slots before masks. Reuse training windows as needed. The generation, teacher-input and slot counts measure different things.

For valid slots j, let `p*_j` be the frozen target law on that rollout's true causal prefix and `q_j` the full draft softmax before proposal-only truncation. For greedy examples use a target point mass at its chosen ID. Teacher distributions are available only in the loss. Start with

```text
w_j = valid_j * exp(-(j-1)/4)
L_draft = sum_j w_j * [0.75*(-ln q_j(x_(t+j))) + 0.25*KL(p*_j || q_j)] / sum_j w_j
```

Aggregate the numerator and denominator over the whole update. On an empty denominator skip the step. The KL smooths sampled labels. If full mixture scoring dominates the cap, use the predeclared hard-label-only fallback and record the ablation. Conditional survival is fit separately on actual proposals. Agreement with a teacher-forced continuation after a prior rejection is not a valid survival label.

Use BF16 matrix math, FP32 reductions and AdamW master state, betas (0.9,0.95), epsilon 1e-8, weight decay 0.01 only on projection matrices, gradient norm cap 1, peak LR 3e-4. Warm up over 5% of the selected steps, hold to 80%, cosine decay to 3e-5. Initialize projection weights with Xavier uniform, learned norms to one, slots and mask with standard deviation 0.02. Save optimizer, data cursor, RNG, calibration version and tap metadata every 256 updates.

**Training-time hint schedule, conditional on a legal match**

| Fraction of steps | Entire hint removed | Natural hint retained | Corrupted hint |
|---|---:|---:|---:|
| First 12.5% | 100% | 0% | 0% |
| Next 62.5% | 40% | 40% | 20% |
| Last 25% | 25% | 60% | 15% |

On a retained span truncate its tail at a uniformly selected internal cut with probability 0.15 when its length permits. On corruption replace the suffix starting at a random slot by an alternate earlier continuation, a same-type identifier or a wrong number from the legal prefix. Use masks if no such alternative exists. Preserve clean labels. Never choose a training hint by searching for the answer in future tokens. At evaluation separately mark naturally wrong hints using labels after the fact. Compare mask-only and gated behavior from the same checkpoint and a matched mask-only pilot.

### 8.2 Cost gate

At the local planning rate 12.35 CU/h, 30 CU buys 8,744.94 billed seconds. Assume one G4 and include setup, retained idle time, I/O, verification and teardown. No rates in this table were measured in this design task.

| Stage | Cap in seconds | CU at 12.35/h | Condition |
|---|---:|---:|---|
| Load, compile, baseline and 60-second microprofiles | 600 | 2.058 | Record real rate, memory and verification lower bound |
| Generate, prefill and persist target rollouts | 2,100 | 7.204 | Full target requires 3,995 net generated tokens/s including prompts and I/O |
| Train primary one-layer candidate including teacher replay | 3,300 | 11.321 | Full schedule requires 10,168 teacher positions/s, about 1.61 s/update |
| Matched short ablations | 600 | 2.058 | Up to 256 additional updates total, replay the incumbent's early prefix for a fair comparison |
| Verify proposals, train confidence head and calibrate | 900 | 3.088 | Collect disjoint on-policy traces, including censored slots |
| Held-out tests, parity and export | 700 | 2.401 | Do not ship incomplete evidence |
| Flush, stop and billing margin | 400 | 1.372 | No new training in this interval |
| **Maximum planned** | **8,600** | **29.503** | **144.94 seconds below the 30 CU boundary** |

At the start of each stage and before each additional unit of work compute the remaining cap from the **actual** billing rate and cumulative usage, with a shutdown reserve. Scale planned quotas by measured net rates after the pilot, round down to whole examples and optimizer updates, and retime the LR schedule. At 2,000 generated tokens/s cap generation at 4.20M. At 7,000 teacher positions/s cap training at 1,409 full updates before safety slack. Cut optional ablations first, then data volume. Keep the test split and verification reserve. An early two-layer pilot is a screen, never a license for an unbudgeted second full run. If a valid candidate cannot be evaluated within the cap, leave speculation disabled.

Train the survival head on actual reached proposal labels from **training** prompts using a fixed candidate, full-cap audit blocks and BCE. A starting budget is 32,768 blocks split over active proposal modes and domains, 256-block minibatches for two passes, AdamW at 1e-3 without decay. Use a held-out calibration split for per-slot temperature scaling and profile selection. A shortfall in reached later slots disables that width or profile. Keep test prompts out of all fitting.

## 9. One system across pretraining, RLVR and serving

### 9.1 Online proposal refresh

During pretraining, DepthRoute and the learned mixture remain ordinary target mechanisms. After pretraining KoraFlash learns to predict that frozen policy. After SFT, remeasure acceptance and rebind the sidecar to the actual rollout checkpoint. During RLVR make a versioned snapshot of the policy per collection cycle. The [DeepSeek V4.1 technical report, p. 14](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) describes a separate draft-training stage and continued alignment during post-training with draft gradients blocked at the backbone. This motivates an experiment on Kora. It does not establish a Kora speedup.

1. Pin policy, tokenizer, sampler, calibration, tap layout and draft versions for a batch. Verify **every** accepted ID against the current rollout policy. A stale but compatible draft can reduce acceptance while preserving the verified policy's distribution. A stale target changes the behavior policy. Never reuse target KV or projected feature KV across policy versions.
2. Collect all attempts, including failed and zero-variance groups, for proposal training. Keep the reward pipeline and eligibility for policy gradients separate. Cache only detached features from the current policy or replay a bounded token buffer under the pinned snapshot. Use a fresh version of the tied head for every policy snapshot. Never optimize the shared head, embeddings, router, DepthRoute or ConfidenceGuard through the draft loss.
3. Start with one short adapter update batch every eight rollout cycles, or after a 10% relative loss of tokens/verification over two windows. Cap the average cost at 0.1 s per cycle in the example below. Run in a separate optimizer on a disjoint schedule. Complete the old-policy collection first, then swap an independently validated proposal version between groups. Refresh calibration from fresh traces. Drop the refresh if its measured gain is smaller than its billed time.
4. Save the new policy digest, old-policy log probabilities, reference scores, request counters, prompt/group lineage, active precision and draft revision. Require an explicit compatible rebind for a changed target. Never interpret a draft score, gate, acceptance probability or corrected proposal log probability as the RL behavior log probability.

### 9.2 From decode acceleration to steps within 49.4 CU

The [local RLVR settings](../kora_rlvr/rlvr_config.py) use eight prompts, eight completions each, up to 256 response tokens, one replacement round and two optimizer epochs. The [collector](../kora_rlvr/rlvr_train.py) retains complete groups with reward variation. Current code calls generation without enabling speculative mode. The [native wrapper](../kora_rlvr/rlvr_rollout.py) includes image refresh and process overhead. It would need a versioned KORA2 rollout interface and explicit timing.

**Why profile B32/B64 separately.** For a stress calculation take BF16 CUDA, 512 previous tokens per lane and the nominal effective rates in Section 7. Replace `u(n)` by `u(B*n)`, charge each packed matrix once per batched pass, multiply history traffic, per-row allowances and both FLOP counts by B, and use the exact unsaturated local attention term. Keep one launch overhead per pass and one shared draft width. This assumes efficient grouping and full batches. The ratios below use the lower survival curve. They exclude sampler overhead, variable response lengths, host costs and verifier execution.

| Batch | Ordinary ms | k=2 ms / decode gain | k=4 ms / gain | k=6 ms / gain | k=8 ms / gain |
|---|---:|---:|---:|---:|---:|
| 32 | 1.504 | 1.964 / 1.72x | 2.685 / 1.70x | 3.679 / 1.43x | 4.670 / 1.20x |
| 64 | 1.847 | 3.087 / 1.35x | 5.060 / 1.11x | 7.027 / 0.92x | 8.990 / 0.77x |

At B64 the extra rows can exhaust compute even with ideal matrix reuse. For k=2 the model spends 2.365 ms on target compute versus 1.875 ms on memory. Sampled acceptance can be much lower than greedy acceptance. A code completion result at B1 cannot set the RL schedule.

**Budget model.** At 12.35 CU/h, 49.4 CU is 14,400 s. Set aside 1,200 s for initialization, periodic evaluation, persistence and teardown. A worked example assumes 96 attempted completions per collection cycle (eight original groups and four replacement groups), 160 tokens each and a net generation rate of 5,120 tok/s. That is 15,360 tokens and 3.0 s of accelerable generation. Allow another 2.0 s per cycle for remaining work including prompt handling, checks, policy/reference scoring and optimizer epochs. Assume at least one trainable group each cycle. These are explicit planning inputs. Local data do not establish that generation dominates.

```text
f = fraction of baseline cycle time actually accelerated
S = measured rollout generation speed ratio at the RL batch and sampler
r = extra refresh and scheduling cost divided by baseline cycle time
net cycle multiplier = 1 / (1-f + f/S + r)
cycles = floor((14400-1200) / (2 + 3/S + refresh_seconds))
```

| Generation gain S | Added s/cycle | Completed collection cycles | Attempted completions | Relative cycles |
|---|---:|---:|---:|---:|
| Ordinary, no refresh | 0 | 2,640 | 253,440 | 1.000x |
| 1.00x | 0.10 | 2,588 | 248,448 | 0.980x |
| 1.10x | 0.10 | 2,734 | 262,464 | 1.036x |
| 1.30x | 0.10 | 2,994 | 287,424 | 1.134x |
| 1.60x | 0.10 | 3,320 | 318,720 | 1.258x |

**Planning answer.** At 1.30x net generation speed, this buys 354 more collection cycles, 33,984 more attempted completions and up to 708 extra optimizer updates if every cycle trains for two epochs. The gain is about **13.4%**. These cycle counts describe hypothetical capacity. Keep the existing 200-step default until a separate RL experiment changes it. A fixed 200-step run would finish sooner. Break-even for refresh is `S>3/2.9=1.0345`. A 10% cycle improvement requires approximately 1.227x. For f=0.30 at S=1.30 and r=0.02 the gain falls to about 1.052x. If group retention changes, compare retained groups, verified successes and evaluation pass@1 per CU. Include billed model refresh, rejected groups, idle and any teacher pilot in the same budget.

### 9.3 CISPO compatibility

The [existing scorer and loss](../kora_rlvr/rlvr_train.py) use the base-plus-pointer log likelihood, centered group rewards, a clipped ratio minimum, lower/upper ratios 0.80/1.28, fixed default denominator, and reference penalty `beta=0.015`. The first epoch caches its own detached scores as old. With identical scoring the first-epoch ratio is one. The [sampler](../kora_rlvr/rlvr_rollout.py) defaults to 0.8/0.95 temperature/top-p, so those raw scores generally differ from the actual behavior law. This matters before introducing any new temperature policy.

Use a first diagnostic with T=1, top-p=1, matched mixed distributions and no extra guard transform absent from the scorer. Log the actual post-transform behavior probability of each committed token, including corrections and bonuses. Check precision and quantized sampling effects explicitly. When using transformed sampling, recompute the matching normalized target policies or log and correct the actual behavior. A removed token cannot be recovered by finite importance weights. Do not treat top-p samples as full-support raw-policy data.

[MiniMax-M1, Eq. 4](https://arxiv.org/html/2506.13585v1) clips a detached importance weight, preserving a log-policy gradient on highly weighted tokens. For a **Kora-specific** experiment retain the existing masks, fixed denominator and reference penalty, with an upper-only cap of 1.28. For each response token use

```text
mu         = actual behavior policy, including all sampling transforms
ratio      = exp(log pi_theta(y|s) - stop_gradient(log mu(y|s)))
adv        = reward - mean_reward_for_this_prompt_group
gain       = stop_gradient(min(ratio,1.28) * adv) * log pi_theta(y|s)
delta_ref  = log pi_ref(y|s) - log pi_theta(y|s)
loss       = sum_valid(-gain + beta*(exp(delta_ref)-1-delta_ref)) / fixed_denominator
```

For this matched-policy diagnostic the reference term follows the existing estimator. With a distinct behavior distribution it is no longer automatically an on-policy KL estimate. Evaluate the full categorical KL on sampled states or correct the estimator separately. CISPO clipping is deliberately biased. A token ratio alone does not undo changed prefix visitation or selective branching. Run CISPO and rollout acceleration as separate factors. Compare clipped advantage mass, entropy, KL, length, pass@1, usable groups and wall time. No draft loss may backpropagate through policy scores.

### 9.4 Uncertainty at reasoning forks

[High-entropy token research](https://arxiv.org/abs/2506.01939) motivates a test, with no established result for this model size. Estimate a prefix-only probability of a consequential fork from the full verified mixture's entropy, log-pmax, margin, g, Witness lift and optionally depth. Use separate calibration targets for uncertainty and branch utility. High entropy may represent spelling variation. A confident wrong arithmetic step may have low entropy.

- **PROMOTE** observation only. Record prefixes before the draw, after all committed updates. Estimate verifier-outcome variance and disagreement of sampled continuations. Compare uncertainty-selected prefixes with length-, domain-, entropy- and copy-matched random prefixes. Cap repeated punctuation, formatting and quoted boilerplate. Reward verified task outcomes only.
- **CHEAP-TEST** branching with the unchanged policy. Start with at most one fork per response, after token 16, at a held-out top-decile score with at least 32 tokens left. Branch into two suffixes from the same **pre-draw** state using independent RNG streams and copy-on-write caches. Never choose a fork because the first suffix failed. If the threshold is crossed inside a verified tile, commit only the prefix before the fork. Recreate the next distribution from that state, discard unconsumed proposals and use independent target draws. Do not cherry-pick the best suffix for policy gradients.
- **CHEAP-TEST** a predictable temperature policy only after the fixed-law control. For one selected decision use T=1.15, otherwise T=1, with top-p=1. Define `mu(v|s) proportional to p_old(v|s)^(1/T(s))`, log its normalizer, and apply the same deterministic rule in replay. To optimize the transformed policy, freeze the fork selector for that collection/update pair and score the same transform for old, live and reference. To target the untempered policy, prefer an independent control buffer or exact support-aware off-policy analysis. Changing temperature alters the behavior law even with perfect speculation.
- **KILL** using the proposal distribution as mu, treating selected branches as independent prompt samples, rewarding lower entropy, or relying on clipped token ratios to repair arbitrary search.

For one root prefix h and J suffixes, the unbiased conditional Monte Carlo form before clipping uses the **mean** suffix reward for the shared prefix and weight 1/J on each suffix. Use action-independent baselines for the corresponding decisions.

```text
G_root = (mean_j R_j - b_root) * sum_prefix grad log pi
       + (1/J) * sum_j (R_j - b_j) * sum_suffix_j grad log pi
```

Center across independent roots or use leave-one-root-out baselines. Centering only among siblings cancels the shared-prefix gradient. For adaptive J weight each root equally, include any selection probabilities if sub-sampling roots, and cluster bootstrap by original prompt. Verify the estimator separately from the existing zero-variance group filter. Four 160-token paths with a 64-token shared prefix cost 448 generated token positions versus 640 independent positions, a 1.43x upper work ratio before overhead. With sibling correlation 0.5 the effective sample count is only `4/(1+3*0.5)=1.6`. Fund branching from measured savings. Do not multiply this sharing ratio into the rollout forecast.

## 10. KORA2 implementation and release gates

### 10.1 Serving contract

Keep KORA1 readable as its own format. KORA2 declares target geometry, physical FFN and expert dimensions per layer, GQA grouping, dtype and pack format per tensor, rotary pairing/frequencies, SWA visibility map, Canon lag order, semantic and optional FastWeight shapes, document boundaries, special IDs and guard mode. The optional KoraFlash sidecar binds the exact target and tokenizer identities, numerical profile, feature stage/order, adapter dimensions, quantization and scale planes, allowed widths, sampler modes, calibration revision and backend table. A missing sidecar leaves serial decoding intact. Reject an incompatible explicit request with a diagnostic. In automatic mode stay serial and record the reason.

A minimal Rust interface separates these responsibilities.

```text
prefill(ids, manifest) -> (Committed, Pending)
draft(&Committed, &Pending, capacity) -> BlockLaws
plan(&Committed, &BlockLaws, profile) -> VerifyWidth
verify(&Committed, &Pending, &Proposals) -> Trial
resolve(&Trial, &BlockLaws, policy, counters) -> PrefixDecision
finish(Trial, PrefixDecision) -> (Committed, OptionalPending, EmittedIds)
abort(Trial) -> unchanged committed generation
```

- **CPU.** Extend the [existing shared-row math](../kora_rs/src/math.rs) with AVX-512 panels for the actual small widths. Preserve the single-row accumulation order. Bucket expert assignments stably by layer and ID, process each expert's rows together and gather in first/second router order. Measure the cost of the 9th row separately. Reuse scratch, avoid per-expert allocations and profile with eight pinned worker threads.
- **Vulkan.** Extend the [dispatch plan](../kora_rs/src/gpu/plan.rs) with per-lane lengths, staged KV, device-side expert indices and prefix commit. Replace the legacy two-ID response word with a count, finish code and up to nine IDs. Use one bounded submission and a small readback where feasible. Test subgroup and portable reductions, adapter storage limits, 4K scratch, buffer aliasing and misaligned scale planes. Keep the scalar reference for unsupported sampling arithmetic.
- **CUDA.** Replace FP32-expanded storage for the modeled formats. Capture graphs by capacity and batch bucket with device-side valid lengths. Use grouped or persistent small-row expert kernels and exact ordered accumulation. Avoid all-expert execution, capacity drops and training-time 16-row padding. Test graph and eager paths. Profile resident BF16 and Q8 independently. Revalidate the target distribution after any quantization change.

### 10.2 Evidence required to enable each backend

| Gate | Required tests and decision |
|---|---|
| Frozen target | Compare tensor digests, frozen gradients, routing statistics and logits with taps off/on. Require identical pretraining parameter set and graph. Compare full hidden states, depth reads, router IDs, semantic addresses, pointer mass and gates to a versioned serial oracle |
| Causality | Change every future label, another packed document, rejected tail and unrelated lane. Hold the draft inputs and q fixed for an unchanged prefix. Test a future-only match, identical suffixes, ties, unknown sources, collision, self-overlap, stale hints and no history |
| Transaction parity | For k=2..8 force every keep count 0..k+1, full rejection, full acceptance, BOS, EOS, stop strings and partial UTF-8. Exercise positions around 3, 64, 256, 1,024 and global capacity, wrapped rings, cancellation and nested RL forks. Compare all logical state and next 32 serial draws |
| Numerical parity | Test FP32 and per-write BF16, small and production shapes, stable expert ties, shortlist near ties, equal logits, repeated pointer IDs, empty rows and guard cut boundaries. Use a fixed-width reference or serial fallback for unstable paths. A tolerant logit comparison alone cannot establish equal greedy or sampled IDs |
| Sampler laws | Require zero greedy and seeded-replay ID, byte and finish-reason mismatches against the matching backend over at least 100,000 committed test tokens per enabled profile, including forced branches. For rejection use exact small-alphabet enumeration and a predeclared goodness-of-fit test over repeated samples. Verify disjoint/identical support, nucleus ties, temperature, masks and residual rounding. Do not demand identical seeds for independently coupled rejection |
| Bayesian guard | Re-evaluate the two bounds per document on original FP64 traces with 1e-8-bit tolerance. Compare production FP32 evidence to the serial FP32 path, including exact threshold classes. Stress huge positive/negative evidence, multiple BOS, pending corrections and no-copy rows |
| Speed and calibration | Warm up then interleave matched runs on real weights and realistic prompts at B1/8/32/64, T=128/1,024/2,048 and near 4K where supported. Profile ordinary, suffix-only, fixed 2/4/6/8, adaptive, one/two layers, hints off/on and guard/depth ablations. Record median, p95, TTFT, time per output token, batch makespan, tokens/s including and excluding prefill, peak memory, consultations, distinct experts, wasted rows, S_j, ECE and Brier |
| RL integrity | Verify logged propensity and reference consistency for every committed token. Confirm zero draft gradient in policy weights, exact branch RNG and replay, frozen old-policy scores, correct group weights, resume and no verifier leakage. Report verified successes per billed CU, uncertainty calibration and held-out pass@1 |
| Enablement | Predeclare each hardware/format/load/sampler bucket. Require at least 10% end-to-end gain over the best simpler correct baseline, a positive 95% paired document-bootstrap lower bound on gain, p95 time per token no more than 5% worse, survival ECE at most 0.05 on supported slots, and all correctness gates. Disable any unsupported bucket. Never extrapolate a successful greedy profile to sampled RL |

### 10.3 Checks completed for this specification

Offline arithmetic and reference checks cover the equations and indexing. A KORA2 binary still requires the preceding release tests.

- Recounted target and draft parameter inventories. Evaluated the economic equations independently in JavaScript and Python, including all six paths, all five widths, the two batch examples and the RLVR budget.
- Enumerated all 784 pairs of three-symbol distributions on a denominator-six grid with exact rational arithmetic. Accepted mass plus residual correction reproduced p in every case. Separately enumerated 1,533 finite-CDF examples including zeros and unequal totals.
- Checked all 448 archived M1 Bayesian documents against both inequalities. On 4,096 deterministic synthetic traces with 130,831 rows, the sequential predictor agreed with the explicit protected prior plus 16 mask likelihoods to within 9.24e-14 nats. The synthetic calculation used double precision.
- Compared 5,565 retained-prefix cases in an independent small-state simulation of a 1,024-slot ring, ordered three-tap history, BOS cut and per-write BF16-rounded carry. It covered tile widths 3..9, all keep counts, no reset and a reset at each trial row. This checks indexing and the tape design. Full-size model and hardware equality remain release work.

**Bottom line.** Preserve both target mechanisms, instrument them only at inference, and make the scheduler earn every extra target row. The strongest business case is low-batch GPU decode. The most useful RLVR result is a measured increase in verified, trainable groups per CU. Keep serial decode available regardless of adapter quality.

## Appendix | Reproduce the planning tables

This standalone arithmetic uses no model imports, device calls or network access. Set `case=2` for the M1 sensitivity. Pass `cap=8` with `k=2` to charge a wider draft. Use measured profile replacements before relying on any absolute rate.

```python
# Python 3, standard library only. Units are bytes, FLOPs and milliseconds.
from math import floor

MiB = 1 << 20
widths = (1, 2, 4, 6, 8)
survival = (
    (.70, .55, .44, .35, .27, .19, .14, .10),
    (.90, .80, .70, .60, .50, .40, .34, .26),
    tuple((238 / 371)**j for j in range(1, 9)),
)
# format, BW, compute, KORA1 B1, delta, h_row, h_draft, rho_mem
profiles = {
    "VK8":  (8, 430, 5, 1249.416776153319, .11, .018, .085, .125),
    "VK4":  (4, 380, 4.7, 1447.2270902820962, .11, .020, .085, .125),
    "CPU8": (8, 72, .31, 430.06619659535403, .14, .045, .090, .25),
    "CPU4": (4, 60, .35, 537.0321422128242, .14, .045, .090, .25),
    "G48":  (8, 720, 14, 0, .25, .010, .050, .125),
    "G4B":  (16, 900, 21, 0, .22, .010, .050, .125),
}

def costs(name, k, case=0, slow=False, batch=1, T=2048, D=1, cap=None, a=None):
    q, bw, tf, old, delta, hrow, hd, rho = profiles[name]

    def pack(N, R):
        return {4: N*18/32, 8: N+4*R, 16: 2*N}[q]

    old_bytes = pack(146817024,164544) + 4*82212 + 40*(16*2048+512) + .75*MiB
    H = delta + (1000/old - old_bytes/(bw*1e6) if old else 0)
    if slow:
        bw *= .8
        tf *= .8
        rho *= 2
        hrow *= 2
        hd *= 1.5
        H += delta
    draft = k != 1
    n = k+1 if draft else 1
    C = k if cap is None else cap
    if a is None:
        a = sum(survival[case][:k]) if draft else 0
    m = 1+a
    u = 24*(1-(11/12)**(n*batch))
    B = pack(85573632,100608) + 4*693786 + 12*u*pack(1327104,1632)
    hist = 1024*(10*min(T,1023)+4*T) + 264*T
    B += batch*((1+rho*(n-1))*hist + n*.75*MiB)
    local = sum(min(T+j,1024) for j in range(1,n+1))
    J = n*T + n*(n+1)/2
    F = batch*(2*n*118221633 + 4*768*(10*local+4*J) + 4*64*J)
    memory, compute = B/(1e6*bw), F/(1e9*tf)
    verify = H + (n-1)*hrow + max(memory,compute)
    dt = 0
    if draft:
        L = min(T,256)
        bd = pack(2949120+D*3932160,768+D*4352) + 4*(9244+D*1664)
        bd += pack(25165824,32768) + batch*(D*L*1024+C*.25*MiB)
        fd = 2*(m*(2949120+D*393216)+(C+1)*D*3932160+C*25165824)
        fd += 4*768*D*(C+1)*(L+C+1)
        dt = hd + max(bd/(1e6*bw), batch*fd/(1e9*tf))
    return 1000*batch*m/(verify+dt), verify, dt, memory, compute

def threshold(name, k):
    low, high = 0, k
    for _ in range(48):
        a = (low+high)/2
        if costs(name,k,a=a)[0] > costs(name,1)[0]:
            high = a
        else:
            low = a
    return (low+high)/2

for name in profiles:
    pairs = [(round(costs(name,k,slow=True)[0]), round(costs(name,k,1)[0]))
             for k in widths]
    print(name, pairs, [round(threshold(name,k),2) for k in widths[1:]])
for batch in (32,64):
    rates = [costs("G4B",k,batch=batch,T=512)[0] for k in widths]
    print(batch, [round(v/rates[0],2) for v in rates])
for speed in (1,1.1,1.3,1.6):
    cycles = floor(13200/(2.1+3/speed))
    print(speed, cycles, 96*cycles, round(cycles/2640,3))
```
