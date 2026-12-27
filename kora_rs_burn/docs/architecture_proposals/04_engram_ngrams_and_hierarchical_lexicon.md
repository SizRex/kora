# Kora v3.1 / v4.0 | A hierarchical lexicon for SkipHashEngram

**Architecture proposal 04 · Research design · 27 December 2026**

## Abstract

One Arena bigram slice can distinguish at most 20,480 addresses. A historical three-million-token sample contains 723,121 distinct bigrams. Even a perfectly balanced assignment would merge at least 97.17% of those types beyond the first occupant of each row. Yet under a finite Zipf model with exponent one, the expected probability mass that loses to a more frequent occupant is only 29.43%. This difference determines where to spend memory. A fifth bigram hash makes a complete address collision exceedingly unlikely, while a rare token can still receive five rows trained mostly on other contexts.

We propose three changes. **A** gives the current token a private residual and a shared byte suffix while keeping eight reads. **B** gives frequent phrases exclusive addresses and compresses the remaining rows. **C** reuses the pre-layer-0 lookup to modulate routing, local history and attention output. The first experiment should reserve frequent rows at the original FP32 census. It isolates the value of address ownership before precision, scale or extra routing decisions enter the comparison.

This paper derives costs and predictions. It reports no new training, execution traces or corpus measurements. Archived results, analytic expectations and proposed design points are identified separately. All layer and slot numbers are zero-based. MiB means $2^{20}$ bytes.

## 1. The computation that must be preserved

The reference is the Full model in [config.rs](../../src/config.rs), [memory.rs](../../src/memory.rs), [model.rs](../../src/model.rs) and [optim_kora.rs](../../src/optim_kora.rs). The structural switch `vstack` selects V3 together with V1, V2, V4 and V5. The optimizer switch `v30_dynamics` selects E4 on Engram tables. These are separate decisions. The default Flagship preset has `vstack=false`. Its published 510,419,501 stored and 160,064,045 active parameters describe the standard model. We use its dimensions for a V3 counterfactual, without assigning that census to the entire modified stack.

### 1.1 Physical rows, lexical keys and boundaries

Let $m=\text{mem}$, $w=m/4$, $D=8w=2m$, and let $M_0=\text{bi}$ and $M_1=\text{tri}$ be **per-slice** moduli. Physical table $T_j$ has shape $[4M_j,w]$. For the two production-scale examples $M_0=M_1=M$. Each position selects one row per slice, then concatenates them in physical order. The entire batch uses two embedding operations. The two injection sites share their result.

| Model or scenario | $d$ | Input vocabulary / BOS | $M$ | $w$ | Rows in both tables | Table scalars | FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arena 25M | 256 | 16,385 / 16,384 | 20,480 | 8 | 163,840 | 1,310,720 | 5 MiB |
| Flagship 510M | 768 | 32,768 / 0 | 262,144 | 16 | 2,097,152 | 33,554,432 | 128 MiB |
| 2B projection | unspecified | held fixed at Flagship | 1,048,576 | 16 | 8,388,608 | 134,217,728 | 512 MiB |

The crate has no 2B preset. The projection quadruples Flagship rows at fixed width and approximately preserves its 6.6% table share of stored weights. It specifies neither a trained model nor a tokenizer change. If a 2B model keeps 128 MiB and $w=16$, its FP32 collision column is exactly Flagship's for the same key population.

Write $x=x_t$, $b=x_{t-1}$, $a=x_{t-2}$ and $u=x_{t-4}$. [DocumentLayout](../../src/layers.rs) resets relative position on BOS and at a sequence start. An unavailable lag is the sentinel $V=\text{vocab}$, one beyond the last input ID. BOS itself is a legal current token and can be a previous token. Missing history is hashed. There is no automatic zero vector on BOS. Arena's last ID is input-only.

| Address family | $T_0[0,1,2,3]$ | $T_1[0,1,2,3]$ |
|---|---|---|
| N2 | $B,B,B,S_2$ | $T,T,T,S_2$ |
| V3 | $B,B,B,B$ | $B,T,T,S_2$ |

Here $B=(b,x)$, $T=(a,b,x)$ and $S_k=(x_{t-k},x)$. V3's fifth bigram uses the **tri modulus and table-1 decay**. Physical table names do not identify their full contents.

For a tuple $(v_0,\ldots,v_{n-1})$, use the corresponding `HASHES` triple $(s,p,c)$ in signed 64-bit arithmetic with $P=2,147,483,647$.

$$
h_0=v_0\mathbin{\mathrm{xor}}s,\qquad
h_i=(p h_{i-1}+v_i+9176i)\bmod P,\quad 1\le i<n,
$$
$$
z=((h_{n-1}\mathbin{\mathrm{xor}}(h_{n-1}\gg16))c)\bmod P,\qquad
I_{j,k}=kM_j+((z\mathbin{\mathrm{xor}}(z\gg13))\bmod M_j).
$$

| Slot $k$ | $T_0$ triple $(s,p,c)$ | $T_1$ triple $(s,p,c)$ |
|---:|---|---|
| 0 | 7639, 1000003, 2000000011 | 9157, 1000003, 2000000089 |
| 1 | 29717, 1000033, 2000000033 | 41611, 1000033, 2000000099 |
| 2 | 53411, 1000037, 2000000063 | 67801, 1000037, 2000000137 |
| 3 | 79193, 1000039, 2000000087 | 95203, 1000081, 2000000141 |

The host builds two $[BT,4]$ I32 arrays. The result $f_t\in\mathbb R^D$ is multiplied in training by a single unscaled Bernoulli keep mask of shape $[B,1,1]$ with keep probability $1-p_t$. The preset has $p=0.15$ and the regularizer cooldown in `StepRates::apply_regularizers` scales it by the remaining fraction. All new consumers must see the same masked features. Redrawing a mask per layer or bypassing it for the router would change the experiment.

### 1.2 What V3 changes after lookup

N2 uses $h+\sigma([h,f]W_g+b)fW_o$ with scalar bias initialized to $-2$. In V3, `V3EngramParams` provides two gate logits, a length-$D$ memory coefficient vector and two stream coefficients per site. The split is $A=f_{0:5w}$ and $B'=f_{5w:8w}$. With $\operatorname{sg}$ denoting stop-gradient, define

$$
r_T=\tfrac12\sum_{j=0}^1\sqrt{\operatorname{mean}(\operatorname{sg}(T_j)^2)+10^{-8}},
\quad r_{o,l}=\sqrt{\|\operatorname{sg}(W_{o,l})\|_F^2/d+10^{-6}},
\quad R(v)=\sqrt{\operatorname{mean}(v^2)+10^{-5}}.
$$

At $l\in\{1,10\}$, after the depth update, $h=0.6s_0+0.4s_1$. With row-vector convention and $b\in\{A,B'\}$ used here as a band index,

$$
g_{l,b}=\sigma\left((h/R(h))W_{g,l}^{(:,b)}+\beta_{l,b}
                  +\langle f_b/r_T,v_{l,b}\rangle\right),
\quad y_l=\frac{[g_{l,A}f_A,\ g_{l,B'}f_{B'}]W_{o,l}}{r_{o,l}r_T},
$$
$$
s_i\leftarrow s_i+0.60\,\sigma(\alpha_{l,i})\,\operatorname{sg}(R(s_i))\,y_l,\qquad i=0,1.
$$

The hidden normalization is differentiable. Table, projection and stream scale estimates are detached. Gate biases start at $(-1.5,-2.5)$, giving approximately $(0.182,0.076)$ at zero input. Stream logits start at $(-0.70,-1.39)$ and $(-1.61,-2.20)$ for L1 and L10. Normalizing the whole table preserves learned row magnitudes. Normalizing each selected row independently would amplify weak rows. The FP32 V3 projection and gate paths account for $2(dD+2d+D+4)$ parameters at two sites, 33,928 and 199,944 respectively. The increase over the N2 sites is $2(d+3)$.

### 1.3 E4 acts on the accumulated gradient

In `step_sinkhorn_2d` let $G_{kr}$ be a row gradient after all occurrences and sites have contributed. For each of four slices separately,

$$
\rho_{kr}=\|G_{kr}\|_2,\qquad a_{kr}=\mathbf1[\rho_{kr}>0],\qquad
\mu_k=\frac{\sum_r\rho_{kr}}{\max(1,\sum_r a_{kr})},\qquad
s_{kr}=a_{kr}\frac{\rho_{kr}}{\rho_{kr}+0.25\max(\mu_k,10^{-8})}.
$$

With $g=sG$, the real-arithmetic form of the two FP32 interpolations is $p^+=0.95p+0.05g$ and $L=0.95p^++0.05g$. Flatten to $[4M_j,w]$. Balancing first zeros rows whose lookahead norm is at most $10^{-3}$ times its table-wide mean. It alternates row and column L2 normalization eleven times, starting and ending on rows, with $10^{-20}$ added to each norm, then multiplies by $\sqrt w$. Calling this map $\mathcal B$,

$$
T^+_{j,kr}=(1-\eta\lambda_j(1-0.85s_{kr}))T_{j,kr}
            -\eta a_{kr}\,\mathcal B(L)_{kr},\qquad
(\lambda_0,\lambda_1)=(0.004,0.015).
$$

The effective $\eta$ includes the `static_engram` learning-rate rule with multiplier 5 and `SINK_GAMMA` of 0.98. Inactive rows still decay, and stale momentum can affect column normalization before the final hit mask. A row at the active mean above the floor has $s=0.8$ and receives 32% of nominal decay. An exact cancellation of two opposing gradients is a miss. Aligned colliders can receive full confidence. E4's “SNR” is a norm-based proxy with no occurrence count, type ID or measured gradient variance. It cannot unmix a collision.

For intuition, if $G_r=\sum_{i:h(i)=r}G_i$, then $\|G_r\|^2=\sum_i\|G_i\|^2+2\sum_{i<j}\langle G_i,G_j\rangle$ within that row. The second term explains both destructive cancellation and spurious confidence. This motivates separating high-frequency keys before modifying the optimizer.

## 2. Collision accounting at three scales

### 2.1 Exactly what can be inferred

The Wave 14 lexical census (`kora_v30_wave14_neon_architecture.md`, summarized in [Wave 14 final report](../../../docs/kora_v30_wave14_final_report.md)) reports $K_B=723{,}121$, $K_T=1{,}738{,}450$ and $K_{S_2}=1{,}133{,}570$ distinct keys in 3.0M training tokens. We reuse these **cardinalities** as a common load, without transferring their tokenizer, rank histogram or actual addresses to another preset. The archive's example of dividing by $4\times65{,}536$ counts physical rows. A specific salt in that example has only 65,536 choices. Each replica sees the entire key family.

For a fixed mapping, let $n_r$ count distinct keys in row $r$, let $p_i$ be the normalized key frequency and $q_r=\sum_{i:h(i)=r}p_i$. These definitions give exact empirical metrics if the keys and counts are available.

| Question | Exact expression for one slice |
|---|---|
| How many addresses are occupied? | $O=\sum_r\mathbf1[n_r>0]$ |
| What fraction of types exceed one representative per row? | $C=1-O/K$ |
| What fraction of types have any neighbor? | $F=1-\sum_r\mathbf1[n_r=1]/K$ |
| How many unordered distinct pairs coincide? | $J=\sum_r n_r(n_r-1)/2$ |
| How often do two independent draws differ yet hit the same row? | $D_2=\sum_r q_r^2-\sum_i p_i^2$ |
| What mass cannot be identified by the optimal one-label-per-row decoder? | $L=1-\sum_{r:n_r>0}\max_{i:h(i)=r}p_i$ |

For any deterministic hash, $C\ge\max(0,1-M/K)$. Write $K=qM+r$ with $0\le r<M$. Convexity of the pair count gives the stronger exact bound $J\ge Mq(q-1)/2+qr$ by filling rows as evenly as possible. These bounds require no assumption about salts. Actual $O$, $J$, $D_2$ and $L$ cannot be reconstructed from cardinalities alone. Two equally large vocabularies with different identities or rank assignments can have different values. The finite formulas below are exact **under the stated ensemble**. Decimal entries are rounded.

### 2.2 Uniform hashing and the birthday event

Under independent uniform assignment of distinct keys to $M$ rows, setting $a=1-1/M$ gives

$$
\Pr(J>0)=
\begin{cases}
1-\prod_{i=0}^{K-1}(1-i/M),&K\le M,\\
1,&K>M,
\end{cases}
\qquad \mathbb E[J]=\binom K2/M,
$$
$$
\mathbb E[O]=M(1-a^K),\qquad
\mathbb E[C]=1-M(1-a^K)/K,\qquad
\mathbb E[F]=1-a^{K-1}.
$$

The first $K$ with birthday probability at least 0.5 is 169, 604 and 1,206 respectively. All rows below except 2B bigrams have $K>M$, so a collision is certain. Even in that exception $\Pr(J=0)\le \exp(-249{,}339.7)$. “Any collision” has virtually no discriminatory power.

| Scale | Key | $K/M$ | Exact minimum $J$ | Expected $J$ | Expected $O$ | Minimum $C$ | Expected $C$ | Expected $F$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 25M | bi | 35.309 | 12,406,835 | 12,766,193 | 20,480.0 | 97.168% | 97.168% | ~100% |
| 25M | tri | 84.885 | 72,916,200 | 73,784,342 | 20,480.0 | 98.822% | 98.822% | ~100% |
| 510M | bi | 2.758 | 659,810 | 997,359 | 245,527.4 | 63.748% | 66.046% | 93.661% |
| 510M | tri | 6.632 | 4,925,676 | 5,764,402 | 261,798.5 | 84.921% | 84.941% | 99.868% |
| 2B projection | bi | 0.690 | 0 | 249,340 | 522,436.7 | 0% | 27.753% | 49.823% |
| 2B projection | tri | 1.658 | 689,874 | 1,441,100 | 848,784.9 | 39.683% | 51.176% | 80.946% |

For Arena the probabilities of a singleton **for a given key** are $4.63\times10^{-16}$ and $1.36\times10^{-37}$. Counts refer to distinct keys, so a million repeats of one phrase contribute one key and zero distinct-key pairs.

### 2.3 The skew that a row actually sees

Use the finite law $p_i=i^{-s}/H_{K,s}$, $H_{K,s}=\sum_{i=1}^{K}i^{-s}$, with ranks ordered by decreasing probability. We condition on $K$ and assign ranks independently of hash addresses. A draw at rank $i$ has a higher-priority co-occupant with probability $1-a^{i-1}$, with ties broken by rank. Consequently

$$
\mathbb E[D_2]=\frac{1-H_{K,2s}/H_{K,s}^2}{M},\qquad
\mathbb E[L]=\sum_{i=1}^{K}p_i(1-a^{i-1}).
$$

$D_2$ is unconditional and excludes repeat draws of the same key. Conditional on distinct draws the ensemble probability is $1/M$ for every $s$. $L$ is the Bayes error for recovering the lexical key from a single row ID. Neither metric is a language-model loss. Under the uniform law $L=C$ for each fixed hash. Under Zipf they can differ dramatically.

| Scale | Key | $D_2$ per million, $s=1$ | $L$ at $s=0.9$ | $L$ at $s=1$ | $L$ at $s=1.1$ |
|---|---|---:|---:|---:|---:|
| 25M | bi | 48.422 | 44.20% | 29.43% | 17.08% |
| 25M | tri | 48.469 | 50.24% | 33.58% | 19.29% |
| 510M | bi | 3.783 | 18.83% | 11.44% | 5.99% |
| 510M | tri | 3.787 | 27.41% | 16.52% | 8.43% |
| 2B projection | bi | 0.946 | 7.01% | 4.17% | 2.14% |
| 2B projection | tri | 0.947 | 13.37% | 7.78% | 3.81% |

These are sensitivity points, with no fitted exponent. For a different question, sampling $N$ i.i.d. occurrences from a vocabulary of size $U$, the expected observed count is $\sum_{i=1}^{U}[1-(1-p_i)^N]$. The fixed-hash expected number of visited rows is $\sum_r[1-(1-q_r)^N]$. Substituting a mean type count into a nonlinear occupancy expression is generally approximate. Real overlapping n-grams also violate independent sampling. A longer run needs its own cardinality profile.

### 2.4 Joint addresses, information and the cost of precision

For $k$ independent salts on **the same family**, a specified distinct pair matches all addresses with probability $\prod_j 1/M_j$. Expected complete pair coincidences are $\binom K2\prod_j1/M_j$. In V3 the bigram product is $M_0^{-4}M_1^{-1}$. The trigram product is $M_1^{-2}$. The fixed arithmetic of `HASHES` does not prove independence. In particular, some multipliers repeat across tables. Estimate joint rates from tuple counts before trusting small predicted tails.

| Scale | N2 bi, 3 salts | V3 bi, 5 salts | N2 tri, 3 salts | V3 tri, 2 salts |
|---|---:|---:|---:|---:|
| 25M | 0.03044 | $7.26\times10^{-11}$ | 0.17592 | 3,602.75 |
| 510M | $1.45\times10^{-5}$ | $2.11\times10^{-16}$ | $8.39\times10^{-5}$ | 21.99 |
| 2B projection | $2.27\times10^{-7}$ | $2.06\times10^{-19}$ | $1.31\times10^{-6}$ | 1.374 |

The model projects concatenated vectors. It has no free parameters indexed by their Cartesian product. Five mostly contaminated rows can form a unique tuple and still produce a poor feature. In a simple equal-weight averaging model, independent zero-mean per-slice noise with variance $\sigma^2$ falls to $\sigma^2/k$. Equal pairwise correlation $c$ changes this to $\sigma^2[1+(k-1)c]/k$. The idealized bigram variance ratio for five versus three salts is $3/5$, while reducing trigram replicas from three to two raises variance by $3/2$. Learned projections need not average equally.

For key $X$ and its deterministic address $I$, $I(X;I)=H(I)$ and $H(X\mid I)=H(X)-H(I)\ge\max(0,H(X)-\log_2 M)$. With uniform type weights, the lower bounds on unresolved identity for one Arena address round to 5.142 bits for bigrams and 6.407 bits for trigrams. At $s=1$ the corresponding input entropies are 13.140 and 13.859 bits, below Arena's 14.322-bit address ceiling. A zero lower bound still permits substantial ambiguity, as $L$ shows.

| Scale | Address ceiling per read | FP32 payload per read | Ceiling / payload | FP32 bytes per token, 8 rows |
|---|---:|---:|---:|---:|
| 25M | 14.322 bits | 256 bits | 5.59% | 256 |
| 510M | 18 bits | 512 bits | 3.52% | 512 |
| 2B projection | 20 bits | 512 bits | 3.91% | 512 |

This ratio measures address information conveyed per fetched bit. It cannot measure how many weight bits can be discarded. A vector also encodes evidence about the next token, and different keys can benefit from sharing. Evaluate $H(I)$, disagreement among next-token distributions in shared rows, and loss after quantization separately. With held-out next token $Y$ the cost of replacing $X$ by its address for an ideal predictor using only that input is $H(Y\mid I)-H(Y\mid X)=I(Y;X\mid I)$. Kora also has the trunk, semantic bank and copy distribution. The corresponding conditional diagnostic can include a fixed trunk feature on both sides.

### 2.5 Why V3 is plausible on Arena, and what the evidence permits

The historical census reports bigram coverage of 81.0% on code and 60.3% on Wiki, versus 44.9% and 19.7% for trigrams. More bigram replicas favor a frequently reusable signal. Two trigrams retain some code-specific context. Separate gates allow suppression of an unreliable second band without discarding a good first band. Stream-relative writes prevent the same absolute update from overwhelming a lower-RMS stream.

The Arena 1 GiB scorecard ([B200 tournament reference](../../../benchmarks/kora_v30_wave12_14/scale_arena_u1024m_b200_s4829_scorecards.md)) reports Mix 0.944362 versus 0.947311 for Base, paired difference $-0.002948$ BPB, 95% interval $[-0.003907,-0.001947]$, with 263,395,946 targets and seed 4829. This compares **whole stacks across hardware**. It does not isolate V3. The [103M Wave 14 report, section 5.3](../../../docs/kora_v30_wave14_final_report.md) gives a counterexample to assuming the shift always helps. In a short-data stack, L1 write RMS fell from 0.4590 to 0.0902 and dependence moved to L10. Any Arena claim about V3 alone needs independent controls for addresses, gates and write scaling.

## 3. The systems constraint comes before extra capacity

The [Vulkan implementation audit](../../VULKAN_OPTIMIZATION_REPORT.md) traces the Burn embedding gradient to zero initialization followed by indexed select-assign. In the audited CubeCL path, a work item owns a non-indexed coordinate and iterates serially over the indexed updates. With $N=BT$, the Engram gradient is

$$
G_j[r,c]=\sum_{p=0}^{4N-1}\mathbf1[I_j[p]=r]\,\delta_j[p,c].
$$

For $N=8192$ each table exposes just $w=8$ or 16 useful lanes, each visiting 32,768 positions. The two tables perform 524,288 or 1,048,576 scalar contributions. A larger modulus does not shorten that loop. Repeated addresses create reduction dependencies, but even distinct addresses suffer from this decomposition. This diagnosis is backend-specific and makes no timing claim about other Burn kernels.

| Logical cost | Arena | Flagship |
|---|---:|---:|
| FP32 weight / weight plus momentum / plus dense gradient | 5 / 10 / 15 MiB | 128 / 256 / 384 MiB |
| Host ID upload per token / per 8,192 tokens | 32 B / 0.25 MiB | 32 B / 0.25 MiB |
| Eight FP32 row reads per 8,192 tokens | 2 MiB | 4 MiB |
| One full V3 table RMS read per uncached forward | 5 MiB | 128 MiB |
| Dense gradient zero fill per backward, if materialized | 5 MiB | 128 MiB |
| Eleven balance stages, one read and write per element per stage | 110 MiB | 2,816 MiB |
| Both V3 sites, matrix products and memory dots per token | 67,840 FLOPs | 399,872 FLOPs |

The balance line describes logical traffic for a materialized implementation. Norm reductions, other optimizer operations, temporaries, clipping, averaging, cache reuse and kernel fusion change physical traffic and peak VRAM. A multiply-add counts as two FLOPs. The last row is $4(dD+2d+D)$, excluding nonlinearities, normalization and stream pointwise operations. Table addressing adds integer work and zero dense matrix FLOPs. The model's active census subtracts unselected expert matrices, so it counts every Engram scalar even though only $D$ are gathered.

**First optimization.** Stable-group $(j,r,p)$ by physical table and row, using position as the tie-break. Reduce each segment in parallel across rows and channels, then write one result per distinct row. Keep serial order within a row for strict FP32 parity. A fixed tree for exceptionally long segments is a separate numerical mode. At 8,192 tokens, two ping-pong buffers of eight-byte (row, position) records for all $8N$ updates take 1 MiB before histograms and segment offsets. Compare that traffic to the direct path. Avoid sorting full vectors. A hot head can create very long segments even though it removes collisions.

Keep the dense gradient contract for the first implementation. A touched-row-only E4 update changes momentum decay, global balancing and untouched weights. Likewise, recomputing $r_T$ for every decode token would swamp the lookup. [kv_cache.rs](../../src/kv_cache.rs) already caches the detached scale for fixed weights. In training share one reduction across sites and optionally across accumulation forwards with identical weights, then invalidate on every update, restore or weight swap. A packed inference image can store the equivalent derived scalar with its versioned metadata.

## 4. Proposal A · N3 hierarchical multi-scale memory

### 4.1 Spend two replicas on a different kind of evidence

The tied token embedding already distinguishes input IDs. A dedicated Engram unigram supplies an independently trainable *residual* outside the tied output geometry. A novel token ID still has a cold residual. A shared suffix can be trained through other IDs and tokenizations. This distinction matters for names ending in `_idx`, recurring numeric punctuation, and multibyte fragments split by byte-level BPE. The character-level precedent is [Bojanowski et al.](https://arxiv.org/abs/1607.04606). Here the primitive is a causal byte suffix so that incomplete Unicode sequences remain well defined.

Define an exact table $U$ with $V$ rows including BOS and a suffix range of $M_b=2M_0-V$ rows. The design requires $0<V<2M_0$. Retain two physical tensors, with logical lengths and row starts below. Each hashed slot keeps the salt triple at its physical position.

| Physical slot | Feature | Rows | Start within table | Band |
|---|---|---:|---:|---|
| 0.0 | $B_0=(b,x)$ | $M_0$ | 0 | A |
| 0.1 | $B_1=(b,x)$ | $M_0$ | $M_0$ | A |
| 0.2 | $U[x]$ direct, no hash | $V$ | $2M_0$ | A |
| 0.3 | $C_4$, last four bytes | $2M_0-V$ | $2M_0+V$ | A |
| 1.0 | $B_4=(b,x)$ | $M_1$ | 0 | A |
| 1.1 | $T_1=(a,b,x)$ | $M_1$ | $M_1$ | B |
| 1.2 | $S_4=(u,x)$ | $M_1$ | $2M_1$ | B |
| 1.3 | $S_2=(a,x)$ | $M_1$ | $3M_1$ | B |

Band A is now a local lexical band and band B is a context band. The concatenation, $5w:3w$ split, projection, dropout, scale estimates and both write sites remain unchanged. The two table-0 replacement ranges sum to $2M_0$ exactly. No parameter is parked in an unreachable padding row to pay for a new feature.

A useful intermediate **A2** keeps slot 1.2 as the second V3 trigram. The full **A3** layout above tests the opportunity cost of skip-4. Dropping from two independent trigram addresses to one changes the expected Arena complete trigram pair count from 3,603 to 73.78 million for the reference load. The other features can disambiguate some of those contexts. If code suffers, retain A2 or try **A4**, replacing the fifth bigram in 1.0 with skip-4 while keeping both trigrams and moving the split to $4w:4w$. A4 needs a matched split control. Two remaining bigram hashes give about 623 expected complete Arena bigram pairs, compared with 0.0304 for three.

### 4.2 Bounded, causal byte backoff

Use the raw `BpeTokenizer` symbol bytes in [generate.rs](../../src/generate.rs). At tokenizer load, precompute one eight-byte record per ID containing four trailing bytes, a length clipped to four, a control flag and two reserved bytes. The entire tokenizer belongs to the checkpoint identity. Do not recover bytes by decoding tokens one by one to Unicode strings. Replacement characters would collapse distinct byte sequences.

For an ordinary token append its bytes to the previous suffix, keep the last four, and left-pad missing positions with 256 before the four-element hash. It suffices to inspect the precomputed record and the previous four-byte state. Reset at a sequence start, BOS or declared text-control boundary. Use the all-padding suffix for a control. The ordinary token-lag features follow `DocumentLayout` document boundaries, with $u=V$ when relative position is below four. A multi-token suffix therefore agrees across alternative BPE splits at the same byte endpoint within a document. It never uses the next token, a future UTF-8 continuation or a target-validity flag.

For example, the segmentations `["foo", "_idx"]` and `["foo_", "id", "x"]` yield the same final byte key `[95,105,100,120]`. Their final exact unigram and bigram addresses can differ. This is deliberate sharing before hashing. Count distinct suffixes for $K_C$, not the number of source token tuples. The first experiment always reads the suffix. This avoids dependence on a frequency threshold or validation statistics. Any learned use of the backoff comes through the existing gates and projection. The architecture cannot guarantee recovery of unseen meanings.

**Optimizer requirement.** Replace the four equal-length SNR reductions for $T_0$ with segmented reductions of lengths $(M_0,M_0,V,2M_0-V)$. Keep the global balancing matrix $[4M_0,w]$ intact. An unchanged reshape would mix unigram and suffix norms, especially at Flagship. Retain the original table decay as the first control, including for $U$. There is no tied-vocabulary centering on this residual. A ragged-segment implementation using the old equal lengths must reproduce V3 before comparison.

### 4.3 Costs and collision hypotheses

| Quantity | Arena | Flagship |
|---|---:|---:|
| Unigram / byte rows | 16,385 / 24,575 | 32,768 / 491,520 |
| Table parameters / FP32 MiB | 1,310,720 / 5 | 33,554,432 / 128 |
| Host symbol records, bytes | 131,080 | 262,144 |
| Row reads / host ID transfer per token | 256 B / 32 B | 512 B / 32 B |
| Added floating-point lookup or projection FLOPs per token | 0 | 0 |
| Extra K/V bytes per context position | 0 | 0 |
| Suffix $K_C=65{,}536$, expected $C$ / $L$ | 65.11% / 13.52% | 6.38% / 1.11% |
| Skip-4 $K_{S_4}=1{,}500{,}000$, expected $C$ / $L$ | 98.63% / 32.91% | 82.58% / 15.69% |

Both new cardinalities are **stress assumptions**, with $s=1$, pending a training-only census. The exact unigram has $C=L=0$ under any frequency law. The remaining bigram, trigram and skip-2 slices keep their single-slice rates from section 2. At Flagship the illustrative 65,536 suffix types occupy only about 61,355 of 491,520 rows. If this persists, put only $M_C$ rows into suffixes and return $2M_0-V-M_C$ to a bigram range. Use a predeclared training histogram, then freeze the partition. This is a material risk to efficient use of capacity.

A3 uses seven hashed tuples and one direct ID. Counting one modular recurrence per extra tuple element and one final modular mix per hash gives 17 prime reductions per token versus V3's 18, plus final row moduli and suffix handling. The cost of additional host work, irregular reductions and larger metadata remains measurable. Incremental decode can derive lag four from the existing window and retain a four-byte suffix plus length per sequence. Rebuild that state from the visible document after a window rebase. No additional key or value vectors are cached.

## 5. Proposal B · Frequency tiers and compressed sparse tables

### 5.1 Separate address ownership from numerical precision

Start from V3 alone. For each family $B,T,S_2$, rank training keys by decreasing count, breaking ties by a canonical packed key. Freeze the first $H$ before optimization. A shared sorted directory per family stores exact tuples as unsigned 64-bit words using 16 bits per ID including the missing sentinel. Fixed arity is known from the family. The unused high bits are zero. This encoding requires $V\le65{,}535$. The family directory position is the head index. No duplicate dictionary or per-entry pointer is required for replicated salts.

For slice $j$ with $R=H+L_t$ rows and independent salt $j$, the within-slice address is

$$
i_j(k)=
\begin{cases}
\operatorname{rank}_0(k),&k\text{ is in the family directory},\\
H+h_j(k;L_t),&\text{otherwise}.
\end{cases}
$$

Use a separate value row for each replica, even for head keys. “Exact” means exclusive address ownership. FP16 head values introduce rounding. After selecting the top $H$ by frequency, sort those keys by their packed integer value. In the address formula, $\operatorname{rank}_0$ means position in that sorted array. A host binary search costs $O(\log H)$ comparisons per family and avoids false positives. Charge $24H$ bytes for the three directories even if they reside on the host. A constant-time dictionary would require its own memory ledger. No forward device readback or additional GPU index upload is needed.

At $s=1$, $H=1{,}024$ protects 53.38% of Arena bigram occurrences, 50.24% of trigrams and 51.72% of skip-2. At $H=8{,}192$ the corresponding Flagship scenario protects 68.15%, 64.15% and 66.04%. All use the common sample sizes. The first arm leaves **all** weights FP32 and sets $R=M$. It adds 24 KiB or 192 KiB of directory storage without changing the trainable parameter count.

Define tail mass $Q=\sum_{i>H}p_i$. Then

$$
\mathbb E[D_2^{\mathrm{tier}}]=\frac{Q^2-\sum_{i>H}p_i^2}{L_t},\qquad
\mathbb E[L^{\mathrm{tier}}]=\sum_{i>H}p_i\left[1-(1-1/L_t)^{i-H-1}\right].
$$

Expected occupied rows are $H+L_t[1-(1-1/L_t)^{K-H}]$ for $H\le K$. Expected colliding tail pairs are $\binom{K-H}{2}/L_t$. At fixed $R=M$ the tail becomes denser. Tiering improves the pair metric precisely when $(Q^2-\sum_{i>H}p_i^2)/(1-\sum_i p_i^2)<1-H/M$. For a flat vocabulary, overprotecting arbitrarily chosen head keys can be harmful. Re-estimate mass on each domain, keeping the directory frozen.

### 5.2 Two codecs and an FP8 control

The training strategy follows the idea of [simulated quantization during training](https://arxiv.org/abs/1712.05877) and the [straight-through gradient estimator](https://arxiv.org/abs/1308.3432). All rounding and codebook choices below are proposed for these short rows.

**QAT-Engram.** For an FP32 tail row $v$, let $a$ be a positive FP16 scale obtained by rounding $\max(\|v\|_\infty/7,2^{-14})$ to FP16. Reject a nonfinite input or scale. For signed INT4, set

$$
q_i=\operatorname{clip}(\operatorname{roundEven}(v_i/a),-7,7),\qquad
\hat v_i=a q_i,\qquad
\frac{\partial\hat v_i}{\partial v_i}\ \overset{\mathrm{STE}}{=}\ \mathbf1[|v_i|\le7a].
$$

Store two signed two's-complement nibbles per byte, even coordinate low, with $-8$ unused. Detach $a$. A scale rounded slightly downward can clip the maximum and mask its gradient. Prefer rounding the positive scale **up** to the next representable FP16 value when nearest rounding undershoots, and use that same rule in export. With no clipping the coordinate error is at most $a/2$ and the row error at most $\sqrt w\,a/2$. For the FP8 control use [E4M3FN](https://onnx.ai/onnx/technical/float8.html) with the same upward scale rule and divisor $1.75\times 2^8=448$, round to nearest even, saturate, and apply the corresponding in-range STE. A software unpack path is part of the design. Native acceleration is not assumed.

**PQ-Engram.** Divide each row into $w/4$ disjoint four-coordinate subvectors. Normalize by one positive FP16 row scale $a=\max(\|v\|_\infty,2^{-14})$ rounded upward. For each slot $j$ and subvector $b$, fit a separate 256-entry FP16 codebook $C_{jb}\in\mathbb R^{256\times4}$ on training weights. Minimize weighted reconstruction error by alternating nearest-centroid assignment and centroid updates. Weight rows by training hit mass with a positive floor so rare rows participate. Freeze books for the initial post-training comparison. Break ties at the lowest code.

$$
k_b=\arg\min_k\|v_b/a-C_{jbk}\|_2^2,\qquad
\hat v=a\,[C_{j1k_1},\ldots,C_{j,w/4,k_{w/4}}].
$$

The representation costs two index bits per scalar plus scale. The concatenation follows [product quantization](https://doi.org/10.1109/TPAMI.2010.57). [Shu and Nakayama](https://arxiv.org/abs/1711.01068) illustrate a related learned composition of embedding codes. Here disjoint subspaces give a fixed decode cost. The product code has at most $256^{w/4}$ index combinations per slice. Two different addresses can acquire identical codes and scales, which adds representation collisions beyond the address model. Report duplicate decoded rows, codebook entropy and distortion separately.

The initial frozen PQ comparison has no optimizer step. For a subsequent QAT arm with fixed books use $\tilde v=v+\operatorname{sg}(\hat v-v)$, an identity STE through the nearest-code assignment. Updating a codebook online would change all dependent rows at once and requires separate accounting. For trainable variants, apply E4 to FP32 masters with the resulting accumulated gradients. FP16 head round trips also use an identity surrogate in range. Maintain the original four SNR groups before considering head/tail-specific normalization. Master momentum and decay continue to evolve below a quantization step. Do not overwrite masters with the rounded forward values. For QAT, compute $r_T$ on the forward-equivalent decoded weights, using a streamed reduction with no persistent expanded copy. This adds full-table work in training. Inference computes that scale once for frozen weights. Track RMS drift and the fraction of nonzero master changes that leave codes unchanged.

### 5.3 Byte-exact capacity ledger

Let $B_{\max}=32Mw$ bytes be the original **table payload budget**. Store head rows in FP16. Use a structure of arrays for packed tail data and FP16 scales to avoid padding a 6- or 10-byte row to 16 bytes. With $b_t$ bytes per tail row and $B_C$ codebook bytes,

$$
B_{\rm image}=24H+8H(2w)+8L_tb_t+B_C,\qquad
L_t^{\max}=\left\lfloor\frac{B_{\max}-24H-16Hw-B_C}{8b_t}\right\rfloor.
$$

FP8 uses $b_t=w+2$, INT4 uses $w/2+2$, and PQ uses $w/4+2$ with $B_C=8(w/4)256(4)(2)=4096w$. All other $B_C$ are zero. The 25M budget is **5 MiB**, so its comparison is also resource-matched. The table excludes common gates, projections and checkpoint headers. Filesystem padding, device allocation granularity and any persistent layout metadata must use the shown slack or reduce $L_t$. Counts are address rows, never a promise of that many independently learned phrases.

| Scale | Format | Head $H$ per slice | Tail bytes/row | Tail rows/slice | All rows, 8 slices | Multiple | Image bytes | Unused bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 25M | FP32 baseline | 0 | 32 | 20,480 | 163,840 | 1.000x | 5,242,880 | 0 |
| 25M | FP8 | 1,024 | 10 | 63,590 | 516,912 | 3.155x | 5,242,848 | 32 |
| 25M | INT4 | 1,024 | 6 | 105,984 | 856,064 | 5.225x | 5,242,880 | 0 |
| 25M | PQ | 1,024 | 4 | 157,952 | 1,271,808 | 7.763x | 5,242,880 | 0 |
| 510M | FP32 baseline | 0 | 64 | 262,144 | 2,097,152 | 1.000x | 134,217,728 | 0 |
| 510M | FP8 | 8,192 | 18 | 916,138 | 7,394,640 | 3.526x | 134,217,632 | 96 |
| 510M | INT4 | 8,192 | 10 | 1,649,049 | 13,257,928 | 6.322x | 134,217,680 | 48 |
| 510M | PQ, capped at 8x | 8,192 | 6 | 2,088,960 | 16,777,216 | 8.000x | 102,629,376 | 31,588,352 |

For example, the Flagship INT4 head and dictionary consume 2,293,760 bytes. The balance buys $\lfloor131{,}923{,}968/80\rfloor=1{,}649{,}049$ tail rows per slice. The 8x PQ cap is a design choice to limit training state. Its raw capacity ceiling is 2,747,050 tail rows per slice, 10.51x total. At unchanged address counts the tiered INT4 payloads are **1.0390625 MiB** and **21.5625 MiB**. FP8 with per-row scales does not reach 4x at either width. INT4 cannot deliver the raw 8x ratio once head rows and scales are included.

| Model / $s=1$ | Head / tail strategy | $D_2$ per million, bi / tri | $L$, bi / tri | Expected complete trigram pairs, two salts |
|---|---|---:|---:|---:|
| 25M | Uniform V3 | 48.422 / 48.469 | 29.43% / 33.58% | 3,602.75 |
| 25M | Tiered, same rows | 11.173 / 12.725 | 28.50% / 32.70% | 3,987.27 |
| 25M | Tiered, INT4 capacity | 2.051 / 2.336 | 17.40% / 22.25% | 134.37 |
| 25M | Tiered, PQ capacity | 1.376 / 1.567 | 14.68% / 19.67% | 60.50 |
| 510M | Uniform V3 | 3.783 / 3.787 | 11.44% / 16.52% | 21.99 |
| 510M | Tiered, same rows | 0.399 / 0.506 | 10.76% / 15.89% | 23.21 |
| 510M | Tiered, INT4 capacity | 0.0615 / 0.0779 | 2.63% / 5.37% | 0.550 |
| 510M | Tiered, PQ at 8x | 0.0486 / 0.0615 | 2.12% / 4.45% | 0.343 |

These are address-only predictions. At the same row count all codecs share the same collision curve. In Arena, tiering can cut pair pressure by about four while slightly **increasing** complete trigram pair counts and moving $L$ by less than one percentage point. The head dominates pair probability. Rare-type success depends on additional tail space or better backoff.

### 5.4 Capacity is useful only when keys arrive

In the common 3.0M-token scenario there can be at most $5K_B+2K_T+K_{S_2}=8{,}226{,}075$ distinct (slice, key) pairs. The expected number of occupied addresses is $5\mathbb E[O_B]+2\mathbb E[O_T]+\mathbb E[O_{S_2}]$. The following comparison counts occupied physical rows, including replicas. It is still an upper bound on the number of different decoded vectors at those addresses.

| Scale | Uniform V3 occupied | INT4 design occupied / increase | PQ design occupied / increase | INT4 / PQ utilization |
|---|---:|---:|---:|---:|
| 25M | 163,840 | 855,479 / 5.22x | 1,263,514 / 7.71x | 99.93% / 99.35% |
| 510M | 2,009,906 | 5,924,878 / 2.95x | 6,315,773 / 3.14x | 44.69% / 37.64% |

Thus a 6.32x allocation buys only 2.95x as many occupied Flagship rows at this load. A larger vocabulary of observed contexts is needed to exploit the remaining space. This is a reason to compare the smaller same-address deployment image before training a wider table.

A second design choice follows analytically. For family $f$, let $n_f$ count replicas, $A_f=Q_f^2-\sum_{i>H_f}p_{fi}^2$, $c_f$ be the bytes per tail row and $\omega_f$ a predeclared loss weight. Given a remaining tail budget $B_t$, minimizing the pair-pressure surrogate $\sum_f n_f\omega_f A_f/L_f$ subject to $\sum_f n_fc_fL_f=B_t$ gives the continuous allocation

$$
L_f=\frac{B_t\sqrt{\omega_f A_f/c_f}}{\sum_g n_g\sqrt{\omega_g A_g c_g}}.
$$

This follows by equating marginal improvement per byte across families. Round to feasible row lengths and recheck the byte ledger. Equal lengths are the first control because they preserve E4's current grouping. The formula is an optional follow-up for unequal domain costs. Optimizing pair pressure alone may neglect minority mass.

### 5.5 Lookup traffic and training feasibility

Let $\pi=(5P_B+2P_T+P_{S_2})/8$, with $P$ the family head mass. At $s=1$ this gives 0.52386 and 0.66890. Read $8[\pi(2w)+(1-\pi)b_t]$ expected payload bytes per token, and perform $8w(1-\pi)$ expected scale multiplies for a compressed tail. The table reports logical bytes before cache-line amplification. The common 32 bytes of host IDs, output activation writes and site computations are excluded.

| Scale | Codec | All-tail / all-head B per token | Mean packed B per token | Extra PQ centroid B per token, mean | Mean decode multiplies |
|---|---|---:|---:|---:|---:|
| 25M | FP8 | 80 / 128 | 105.15 | 0 | 30.47 |
| 25M | INT4 | 48 / 128 | 89.91 | 0 | 30.47 |
| 25M | PQ | 32 / 128 | 82.29 | 60.95 | 30.47 |
| 510M | FP8 | 144 / 256 | 218.92 | 0 | 42.38 |
| 510M | INT4 | 80 / 256 | 197.73 | 0 | 42.38 |
| 510M | PQ | 48 / 256 | 187.13 | 84.76 | 42.38 |

Codebooks occupy 32 or 64 KiB. Repeated centroid fetches can be served by cache, yet PQ can require more logical reads than INT4. INT4 adds nibble unpack and sign extension. FP8 adds conversion. All codecs must gather packed rows **before** expansion. A full unpack on each forward destroys the inference bandwidth argument.

The payload constraint concerns deployment. At the expanded INT4 counts, FP32 masters alone require 26.125 MiB on Arena and 809.20 MiB on Flagship. Adding same-size momentum and a dense gradient gives 78.375 MiB and approximately 2,427.60 MiB before workspace or packed copies. The 8x Flagship PQ point would use 1 GiB of expanded FP32 masters alone if trained directly. A true 128 MiB training budget would require a different optimizer or offload contract. It cannot follow from STE. Expanded rows must be trained or distilled with their new moduli. Repacking an existing checkpoint cannot resolve past gradient interference.

## 6. Proposal C · Lexical priors before expert dispatch

### 6.1 One feature, three consumers

[Conditional memory](https://arxiv.org/abs/2601.07372) motivates using deterministic lookup alongside conditional computation. Kora already materializes the eight rows before entering L0. Derive a bounded descriptor $z_t\in\mathbb R^8$ once from the masked V3 feature,

$$
z_{t,j}=\operatorname{sg}\left(\operatorname{clip}
\left(\frac{\sum_{c=1}^w f_{t,j,c}}{\sqrt w\,r_T},-2,2\right)\right).
$$

Precompute the reciprocal once per forward. The stop-gradient keeps router and convolution losses out of HashGuard in the first arm. The descriptor preserves signed evidence and vanishes on a dropped sequence. A matched control replaces the sum by a fixed signed projection to diagnose systematic cancellation. Lookup complexity is constant in context length and table size. Feature reduction is $O(8w)$ and the consumers scale with the number of enabled layers and heads.

Choose four early routed blocks L2-L5 and four local/attention blocks L0-L3. Use independent bias-free, zero-initialized matrices for the following outputs. Denote $c_a(v)=\operatorname{clip}(v,-a,a)$. All caps are proposed starting values. Zero initialization yields the original forward computation for fixed tables, with a nonzero gradient through the linear map when the corresponding trunk signal is present.

**MoE.** In [moe.rs](../../src/moe.rs), $x_f$ is the flattened post-Canon FFN input and $E$ is the expert count. Set

$$
\ell=x_f W_r+c_{0.01}(zW_{\rm lex}^r),\qquad
S=\operatorname{Top2}(\operatorname{sg}(\ell)+b_{\rm load}),\qquad
p=\operatorname{softmax}(\ell_S).
$$

Keep both deterministic argmax passes, the lowest-ID tie rule, distinct expert IDs, valid-position counts and the existing load controller. The learned prior participates in both selection and the selected-logit softmax. The dynamic load bias participates only in ranking, as in [bias-based MoE balancing](https://arxiv.org/abs/2408.15664). A prior placed solely inside the detached ranking path cannot learn through that path. For a fixed token and input, a baseline second-to-third rank margin greater than $2(0.01)$ guarantees the same selected set after adding this bounded prior. It says nothing about multi-layer drift. Record margins and route flips.

In `KoraBlock::forward_kora`, the shared FFN currently executes before the call into the expert module. The lexical offset can be computed before L0. To route before **both** FFN projections, split ranking from expert execution after `canon1` and form the plan before evaluating the shared branch. Preserve the final shared-plus-routed sum. The trunk router still needs its contextual input and exactly two experts still run.

**Canon4.** [CanonConv](../../src/layers.rs) is a depthwise four-tap convolution. The current implementation has no learned per-token convolution gate. Add one bounded scalar for the historical taps of each of `canon0` and `canon1`. For normalized input $x$ and document-relative position $r_t$,

$$
a_{t,l,b}=1+c_{0.125}(z_tW^{c}_{l,b}),\qquad
y_t=w_0\odot x_t+\sum_{j=1}^3 \mathbf1[r_t\ge j]\,a_{t,l,b}(w_j\odot x_{t-j}).
$$

Preserve the existing pairwise sum $(0+1)+(2+3)$, scaling each history contribution before adding. Cache the original normalized history. The current token determines all three gains, so storing gated past inputs is incorrect. Historical taps start at zero. The gate initially has zero gradient until these taps move. Track their norms before interpreting a null result.

**Gated GQA.** For the existing post-attention query-head gate use $\sigma(x_aW_o^g+c_{0.25}(zW_{\rm lex}^g))$ in place of $\sigma(x_aW_o^g)$. Here $x_a$ is the `canon0` output. This controls the amplitude of each query head's context before the output projection. It adds no score bias, no pairwise lexical comparisons, no changes to causal masking, RoPE, value anchoring or KV shape. The same computation is required in cached attention.

### 6.2 Costs, collision exposure and failure modes

With $h$ query heads and four sites of each kind, $R_c=4(E+h+2)$ output scalars and $P_c=8R_c$ parameters suffice. Compute all priors as one small projection outside the layer loop, or materialize only the next layer's slice during decode. Under the first scheme the upper bound on added arithmetic is $8w+2P_c+R_c+24d$ per token. This counts one reduction and scaling per slice, a multiply-add per coefficient, one addition per output, and three history multiplies per channel in eight Canon calls. Comparisons, casts, memory movement and the shared reciprocal are excluded.

| Increment on top of V3 | Arena | Flagship |
|---|---:|---:|
| Router / Canon / GQA parameters | 384 / 64 / 128 | 768 / 64 / 384 |
| Total FP32 parameters / bytes | 576 / 2,304 | 1,216 / 4,864 |
| Projection FLOPs / total added FLOPs per token | 1,152 / 7,432 | 2,432 / 21,144 |
| FP32 descriptor / priors written per token if materialized | 32 B / 288 B | 32 B / 608 B |
| Additional hash reads / additional KV bytes | 0 / 0 | 0 / 0 |
| Rows taken from each of four $T_1$ slices to pay for all three | 18 | 19 |
| Revised $M_1$ / expected tri $L$ at $s=1$ | 20,462 / 33.581% | 262,125 / 16.522% |

The descriptor can be reduced during the existing gather. A separate reduction rereads 256 or 512 bytes per token. Reading the materialized priors once adds 288 or 608 bytes, and fusing a history gain into the tap calculation avoids another full activation pass. The unchanged dense and expert projections dominate total arithmetic, but these additional small operations can dominate dispatch overhead.

At a fixed modulus, C inherits all the original address collisions. A projection to eight numbers can lose further distinctions. For a deterministic descriptor on unmasked features, the data-processing inequality gives $I(X;z)\le I(X;f)$. Adding priors changes where evidence is used. It cannot recover an identity lost by the lookup. On the strictly compensated Arena variant the $T_1$ pair rate for trigrams rises from 48.469 to 48.511 per million at $s=1$. The more serious risk is correlated routing of unrelated colliders. Audit expert entropy conditional on frequent rows, top-2 margins, per-domain token counts, load-bias drift, and the loss of rare keys sharing a head-dominated row. A router-only failure should not veto the independent Canon or attention arms.

## 7. Prioritized Arena 25M experiments

### 7.1 Accounting and controls

Use the Full Arena `V_Stack` widths and folded post-normalization gains as the reference. Every trainable comparison in this matrix keeps **25,427,085 stored, 13,630,605 active by the crate census, and 11,796,480 inactive**. Do not equate this with identical FLOPs, bytes or runtime. Preserve expert matrices, tied vocabulary, $D=64$, the two injection sites, optimizer schedule, E2/E5, clipping, token windows and copy head. Weight allocation, derived metadata and packed bytes should be reported separately.

For N2-style gates the two sites save $2(256+3)=518$ scalars. Restore one L1 dense unit, $443\to444$, worth $2d=512$, and the six folded L6 post gains, $250\to256$. The comparison of two single-gate arms isolates address allocation. The comparison of single- and dual-gate arms with this compensation includes the small capacity transfer. For a strict same-shape gate control, pool the two V3 pre-sigmoid logits into one shared logit and retain both projections and all parameters. This changes effective functional rank, which is the intended intervention.

For C, reduce only $M_1$ by $P_c/(4w)$, an integer for each listed arm. One row removed from each of four slices frees 32 Arena weights. Use identical shrunken moduli in a descriptor control with the same prior matrices and a fixed unrelated eight-vector per token ID generated from a frozen seed. That control tests n-gram information beyond token identity. Zeroing the priors at evaluation diagnoses reliance, while the independent training control captures reoptimization.

| Priority | Arm | Change relative to parent | Exact budget mechanism | Primary decision |
|---|---|---|---|---|
| 0 | R | V3 + E4, unchanged V stack | Reference | Establish rate, eligible rows and paired losses |
| 0 | R-fast | R with stable segmented backward only | Same FP32 weights | Resolve the indexed reduction before scale studies |
| 1 | B1 | R with FP32 dedicated heads, $H=1{,}024$ | $H+19{,}456=20{,}480$ per slice | Does ownership help beyond smaller $D_2$? |
| 1 | B1-random | B1 with frequency-blind training keys | Same head size and directory | Separate frequency from the new addressing scheme |
| 1 | A1 | R, slot 0.2 exact $U$, 0.3 still a bigram | $16{,}385+24{,}575=40{,}960$ | Does a private residual beat the fourth replica? |
| 1 | A2 | A1, replace 0.3 by byte suffix | Same ragged lengths | Does shared spelling help rare or unseen contexts? |
| 2 | A3 | A2, replace 1.2 by skip-4 | Same rows | Is longer context worth losing a trigram? |
| 2 | A4 | A2, move to 4+4 bands, replace 1.0 by skip-4 | Same rows, include 4+4 A2 control | Preserve two trigram salts if code regresses |
| 2 | B2 / B3 | B1, FP16 head plus FP8 / INT4 simulated tail | Same FP32 master count | Isolate precision loss, include FP16-head-only control |
| 2 | C-r | R, priors on four routers | $M_1=20{,}468$, add 384 | Explain top-2 changes and load skew |
| 2 | C-c | R, history gates only | $M_1=20{,}478$, add 64 | Measure local-context sensitivity |
| 2 | C-g | R, attention output only | $M_1=20{,}476$, add 128 | Identify gain from head selection |
| 3 | C-all | Combine successful C arms only | All three use $M_1=20{,}462$, add 576 | Estimate interaction using matched descriptor controls |
| Mechanism | N / N-layout | N2 single gate on N2 / V3 keys | Restore 512 + 6 each | Contrast 3/3/2 against 5/2/1 with the same writes |
| Mechanism | G / W | R with pooled logits / stream RMS multipliers replaced by one | Retain both stream coefficients and projection | Separate band selectivity from relative write scaling |
| Mechanism | E-off | R with E4 branch bypassed only for tables | Same tables and momentum layout | Attribute changes to E4 without disabling all dynamics |

R-fast is an engineering comparison. Require agreement with R before using it as the common engine. G and W are separate interventions. W retains the $r_or_T$ denominator, so its possible amplitude change must be logged. Changing the global `vstack` or `v30_dynamics` switches would conflate mechanisms.

**Outside the iso-parameter matrix.** Fit frozen PQ books to B1 masters as a deployment distortion study and count the books. Then compare a separately trained expanded INT4 or PQ address space to R at equal packed bytes. Report original and expanded master counts, total model parameters, dense optimizer costs and total time. Never pool these arms with the fixed-census ranking. If the best variant combines A and B, rebuild the directory ledger for each distinct family, exclude direct IDs from hashing, and redo the byte calculation. Section 5 assumes exactly three directories and equal V3 slices.

### 7.2 Measurements that can reject the design

1. **Establish the baseline.** Before long runs, profile host hashing, transfer, gather, concatenation, V3 scale reductions, indexed backward, E4 sweeps, prior dispatch and peak memory separately. Report effective tokens/s and end-to-end time at fixed batch and context. Compare cold prefill, steady cached decode and training independently. Treat any speed prediction as unverified until stage timings explain it.
2. **Freeze the evaluation.** Pair initialization of unchanged tensors by name, data order, masking streams and optimizer state policy. Use the same 1 GiB unique Arena curriculum, 1K to 2K to 4K, 263,395,946 targets, with seed 4829 for screening and 9059 for independent confirmation. A short equal-prefix screen is useful for failures. A head directory for that screen may use only its allowed training prefix. Do not select promotions solely from short data. Keep raw and averaged checkpoints separate.
3. **Measure outcomes.** Follow [eval.rs](../../src/eval.rs) and the Arena scorecard protocol ([B200 scorecards](../../../benchmarks/kora_v30_wave12_14/scale_arena_u1024m_b200_s4829_scorecards.md)). Compute $\mathrm{BPB}_d=\sum_{i\in d}\mathrm{NLL}_i/(\ln(2)\sum_{i\in d}\mathrm{bytes}_i)$. Mix is $0.45\,\mathrm{EN}+0.30\,\mathrm{Cosmo}+0.25\,\mathrm{Code}$. Report both base-only and copy-mixture losses, held-out Wiki, rare-target BPB, and document-paired 95% intervals from 5,000 resamples. Use the same sampled documents for each pair and recompute ratios of totals. Document resampling does not estimate between-seed uncertainty.
4. **Probe the mechanism.** Bucket positions by training counts of the current context and separately of the next token, using 0, 1-4, 5-31 and 32+ occurrences. Report bytes and sample sizes, head/tail membership, suffix seen with a different tokenization, first versus repeated mention, code identifiers, operator sequences, digit runs and complete versus partial UTF-8 endpoints. Predeclare independent math and multilingual held-out panels if available. The four standard domains alone cannot establish those gains. No target information may enter lookup or routing.
5. **Observe failure directly.** Report $O,C,F,J,D_2,L$, joint tuple counts, top-row mass, and cross-salt covariance per family and domain. Sample the angle between a key's gradient and its row aggregate, hit fraction, effective decay, saturation, L1/L10 relative write RMS, and per-band projection contribution. For B add scale underflow, clipping, decoded norm drift, code churn and head/tail error. For C add expert occupancy, margin-conditioned flip rate, route entropy and load imbalance. Report the available-key fraction on unseen contexts separately from prediction quality.

For quality promotion retain the scorecard's negative Mix delta, paired win probability at least 0.95, no severe benchmark regression and slope at most $+0.0005$. Require the same direction on a second seed for a design recommendation. Predeclare B1 versus R and A2 versus A1 as the primary ownership and spelling contrasts. Adjust for multiple exploratory comparisons or validate a selected winner on fresh held-out documents. A decrease in collisions alone never passes the gate.

For deployment, a proposed separate non-inferiority criterion is an upper paired 95% bound of $+0.0005$ Mix BPB against the same addresses in FP32, with no material code or rare-target regression. This is a proposed tolerance, independent of the historical Arena quality verdict. Compare B3 against the FP16-head control to isolate tail precision, then against B1 to price the whole codec. An expanded model must also beat or match a same-byte alternative after the real costs of gathers and optimizer state are included.

## 8. Implementation blueprint for the Burn crate

The following changes are prospective. The unmodified reference path and its checkpoint interpretation remain the compatibility baseline.

| Component | Proposed responsibility and invariant |
|---|---|
| [config.rs](../../src/config.rs), [planner.rs](../../src/planner.rs) | Separate layout, gate, write, tier, codec and prior choices from the V stack bundle. Validate positive disjoint ranges, $D=8w$, valid group sizes, signed I32 address bounds, table sums and storage versus training ledgers. Derive counts from the layout. |
| [data.rs](../../src/data.rs), [generate.rs](../../src/generate.rs), [layers.rs](../../src/layers.rs) | Build frozen training-only directories and byte records from the matching tokenizer. Extend document-relative lag handling to four. Share a causal address builder between packed data, prefill and incremental decode. |
| [memory.rs](../../src/memory.rs) | Describe each slot by family, salt, physical start, length, band and precision. Preserve old IDs for unchanged slots. Produce two ID tensors and one masked feature. Fuse packed gather with decode and optional descriptor reduction. Expose one detached table scale per weight version. |
| [optim_kora.rs](../../src/optim_kora.rs) | Preserve the two FP32 master parameter IDs and momentum buffers. Use segmented active means for ragged slices, physical-table balancing and the existing per-table decay. Register zero-initialized prior matrices once in a small AdamW matrix group. Leave `outs` with NorMuon and V3 gate ownership unchanged. |
| [model.rs](../../src/model.rs), [moe.rs](../../src/moe.rs) | Create lexical priors once before L0. Pass only the current layer's views. Split top-2 selection from dispatch if ranking precedes the shared FFN. Preserve the load-bias separation and dropless routing. |
| [kv_cache.rs](../../src/kv_cache.rs) | Mirror the gate and router paths, including `CanonHistory::apply` and cached GQA. Keep raw three-tap history. Rebuild byte and lag state on document reset, eviction and prefix replacement. Invalidate cached scales when weights change. |
| [kbin.rs](../../src/kbin.rs), [train.rs](../../src/train.rs), [kora2_export.rs](../../src/kora2_export.rs) | Version the layout, salt order, offsets, tokenizer identity, directory contents, scale convention, nibble order, books and enabled consumers. Bind training resume to matching master and optimizer state. Reject incompatible legacy exports explicitly. |
| [eval.rs](../../src/eval.rs), [telemetry.rs](../../src/telemetry.rs) | Keep the standard BPB definitions. Emit aggregate diagnostics outside the hot path, with no per-token device readbacks. Distinguish derived metadata, trainable weights, transient buffers and packed deployment bytes. |

### 8.1 Exact offline census for a future implementation

The following specification makes the analytic estimates replaceable by model-specific counts. It requires a training split, tokenizer, packing policy, effective context and chosen layout. Reset boundaries exactly as they occur during training. Count every lookup for bandwidth and keep a separate histogram for supervised positions. The head directory must use the training split only.

1. Enumerate canonical pre-hash keys per family. Aggregate integer counts per distinct key, including sentinel tuples. Count byte-equivalent suffixes once per suffix identity. Record whether resets came from BOS or window starts.
2. For each distinct key, compute the exact per-slot ID with the frozen salt, range and optional directory. Accumulate per row the distinct count $n$, sum of counts $m$, sum of squared counts $v$, and maximum individual count $b$. Separately group full tuples of IDs for replicas of the same family. For very large vocabularies, merge sorted runs by family, row and key.
3. If the total count is $N$, compute $D_2=\sum_r(m_r^2-v_r)/N^2$, $L=1-\sum_r b_r/N$ and $H(I)=-\sum_{m_r>0}(m_r/N)\log_2(m_r/N)$. Use $N(N-1)$ instead of $N^2$ only for distinct positions sampled without replacement. Use sufficiently wide integer products. Evaluate joint $J$ from tuple group sizes. Compare measured joint coincidences with the product model and publish both.
4. On held-out data evaluate unseen-key mass and frozen routing separately. A training-majority decoder evaluated on held-out counts answers a generalization question. Reassigning its winners on held-out data answers a different oracle question. Never refit a deployment directory on validation text.

For numerical reproduction of section 2, evaluate $1-a^n$ as `-expm1(n * log1p(-1/M))` and the birthday product by summing log terms through $K-1$ when $K\le M$. For the Zipf columns use the finite sums at the reported $K$, with no infinite-tail approximation or simulated hash draws.

### 8.2 Acceptance sequence and recommendation

First establish identical old-layout IDs and masked outputs, repeated-index gradients, two E4 steps including an inactive and a cancelling row, and resume with unchanged optimizer state. Then compare full-prefix, chunked prefill and single-token paths at multiple BOS boundaries, an incomplete multibyte sequence, a four-token lag boundary and a sliding-window rebuild. Check that changing future tokens or a previous document cannot change current addresses. Verify zero priors reproduce original ranks, tied logits select two distinct experts, and dropout disables every lexical consumer. For packed images check endpoint codes, zero rows, scale rounding, byte order, codebook offsets, decoded RMS and refusal of mismatched layouts. These are future acceptance conditions.

**Recommended sequence.** Resolve serial accumulation and establish R. Compare B1 with its frequency-blind control, then A1 and A2. B1 is attractive because it changes ownership without changing the table shape or the optimizer. A2 isolates transfer through spelling while retaining both trigram salts. Advance INT4 only after showing acceptable same-address distortion. Reserve the 8x PQ design for a demonstrated memory constraint. Advance C one consumer at a time, beginning with routing. A change that improves only a proxy, saturates expert load or shifts useful L1 evidence to L10 without improving held-out prediction has failed its stated purpose.
