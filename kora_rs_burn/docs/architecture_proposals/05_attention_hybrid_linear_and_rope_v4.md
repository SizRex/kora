# Kora v3.1 / v4.0 sequence mixers for long documents

**Design paper 05 · Burn Full architecture · Theory and implementation proposal**

## Abstract

A longer Kora context puts pressure on three different resources. The decoder stores one compact key and one routed value per KV head. The training graph retains attention maps per **query** head. The copy head maintains an independent history and, during training, a second quadratic graph. An architecture can improve one budget while leaving the others unchanged.

We derive three alternatives from the Burn implementation. **Kora-Hybrid** keeps three global layers out of twelve in Arena and replaces the other nine with grouped gated delta updates. **Kora-MLA** compresses each layer into a joint latent and a shared rotary key, preserving the algebra of the V4 value route through a shared value decoder. **Windowed Kora** confines unscaled partial rotation to 512-token bands and places global retrieval at the existing depth anchors. We give document-isolation proofs, exact logical storage counts and explicit forward operation counts. All quality, throughput and length-generalization claims remain hypotheses.

**Recommendation.** Establish a memory-efficient reference first. Try the window schedule first for v3.1 because it preserves all trainable tensors. Prioritize the hybrid for v4.0 if long-prefix cost is decisive. Pursue MLA if resident cache capacity limits service concurrency and the extra latent reads are affordable.

| Decision at 4K, Arena Full with V4 | Gated GQA | A · Hybrid | B · MLA, $d/4$ | C · Windowed |
|:--|--:|--:|--:|--:|
| Trunk KV, MiB | 48 | 12 | 18 | 20 |
| Additional persistent recurrent state, MiB | 0 | 0.28125 | 0 | 0 |
| Two retained FP32 attention maps, GiB | 3.375 | 0.84375 | 3.375 | 1.594 |
| Mixer prefill, billion contraction FLOPs | 135.43 | 52.77 | 132.19 | 74.23 |
| Mixer decode, million contraction FLOPs | 55.08 | 17.94 | 71.85 | 25.72 |

The table uses one live document, matched FP32 cache precision, expanded MLA prefill and absorbed MLA decode. The two-map row covers softmax layers only. Section 6 gives the accounting conventions and exact integers. In particular, a fourfold reduction in Arena's retained trunk maps leaves substantial memory pressure elsewhere.

## 1. Architectural reference

### 1.1 Shapes and source contracts

The reference is the Full model with `with_vstack(true)` so that V4 and V5 are present. Both preset constructors default to `vstack=false`. Sizes of the trunk KV tensors are independent of this switch. The [preset definitions and census](../../src/config.rs) and [model overview](../../README.md) distinguish the following shapes. Indices start at zero. Throughout, 1K means 1,024 tokens and MiB and GiB are binary units.

| Preset | Layers $L$ | Width $d$ | Query heads $H$ | KV heads $G$ | Head width $p$ | $H/G$ | RoPE base | BOS | Hidden anchors |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--|
| Arena 25M | 12 | 256 | 4 | 2 | 64 | 2 | 50,000 | 16,384 | 0, 3, 6, 9 |
| Flagship 510M | 14 | 768 | 12 | 4 | 64 | 3 | 500,000 | 0 | 0, 3, 6, 9, 12 |

Arena's input-only BOS is outside the 16,384 output rows. Flagship has 32,768 input and output rows. Neither preset has a fixed inference length in its constructor. The 4K training horizon and 64K evaluation target below are experimental conditions.

| Source | Contract used in this paper |
|:--|:--|
| [model.rs](../../src/model.rs) · `KoraModel::forward_inner`, `KoraBlock::forward_kora`, `KoraAttention::forward_with_chunk` | Depth, stream and memory ordering, head grouping, query chunk sizes, value anchor lifetime, gate placement |
| [layers.rs](../../src/layers.rs) · `DocumentLayout::build`, `RopeTable::new`, `apply_split_half_prope`, `CanonConv`, `DepthRoute` | Legal pairs, relative phase, lag eligibility, hidden and value mixing |
| [kv_cache.rs](../../src/kv_cache.rs) · `LayerKvState`, `PointerKvState`, `KoraKvCache` | Actual resident rows, append policy, last-document semantics, rolling-window rebuilds |
| [copy.rs](../../src/copy.rs) · `DualCopyDoc` | Shifted keys, legal sources, Witness correction, V5 verification |
| [planner.rs](../../src/planner.rs) · `causal_pairs`, `retained_attention_bytes`, `budget` | Burn autodiff memory model and its scope |

### 1.2 What enters attention

Use column vectors in equations. `AmpLinear` stores the corresponding transposed matrices in `[input, output]` order. For row $t$ let $s_t$ be its most recent BOS position, or zero if none has occurred. Write $r_t=t-s_t$. The document begins **at** BOS, which is a valid trunk key. Row zero starts a segment even without BOS.

Before a block, Kora reads $h=0.6s^0+0.4s^1$ from the two residual streams. A stride-three hidden anchor is the unit-RMS normalization of this pre-route vector. V4 routes over earlier anchors only. The identity option receives logit $\eta+\log n$ for $n$ available anchors, and the other logits are dot products with the layer's learned depth query. The weighted anchor read is rescaled by the RMS of $h$. The current hidden anchor enters the bank after that read. Static and semantic memory injections then follow the existing site schedule.

The attention branch reads the resulting streams through the dynamic `hc0` controls. With $x_t=\mathrm{RMSNorm}_{pre}(\mathrm{hc0.read}_t)$, its input is

$$
z_t=\sum_{j=0}^{3}\mathbf 1[r_t\ge j]\,w_j\odot x_{t-j}.
$$

Unavailable terms are omitted. Each tap is a learned $d$-vector initialized to identity at lag zero and zero elsewhere. The reduction tree is $(0+1)+(2+3)$ when all taps exist. After the attention write through `hc0`, `hc1` reads again, applies post-normalization and a **second** Canon4 before the shared and routed feed-forward branches. Retain both filters, both stream writes and DepthBackout in all proposals. A second short convolution on Q, K or V would change the experiment.

### 1.3 Gated GQA and the two kinds of position information

For query head $h$, set $g(h)=\lfloor h/(H/G)\rfloor$. The bias-free Q projection maps $d$ to $d$, and one KV projection maps $d$ to $2Gp$, with all keys first. Each Q or K vector gets its own type of learned $p$-wide RMS gain, shared over heads, with $\epsilon=10^{-5}$. Define $R_r$ by rotating coordinates $(j,j+p/2)$ through $r\omega_j$ for $0\le j<p/4$, where

$$
\omega_j=\theta^{-2j/p}.
$$

Coordinates 16 through 31 and 48 through 63 pass unchanged at $p=64$. The denominator in the exponent is **64**. Replacing it by the 32 rotated channels would select a different frequency spectrum. Let $q,k$ denote the normalized projections before rotation. The exact legal-set form of the attention and output is

$$
e_{hti}=\frac{q_{ht}^{\top}R_{r_i-r_t}k_{g(h)i}}{\sqrt p},
\qquad a_{hti}=\mathrm{softmax}_{i\in[s_t,t]}(e_{hti}),
$$

$$
o_t=\sum_{h=0}^{H-1} O_h\,\sigma((W_{\rm gate}z_t)_h)
       \sum_{i=s_t}^{t}a_{hti}\,\bar v_{\ell,g(h),i}.
$$

$O_h$ is the $d\times p$ block of the output projection. The sigmoid is one scalar per query head after the value read. It can suppress a retrieved vector, but it does not change the probability distribution that produced it. The pass-through half contributes a content dot product, while the rotated half contributes a relative-phase dot product to **one** softmax. Competition between the two terms persists at long distance. Canon4 also makes the nominally unrotated channels sensitive to local order.

### 1.4 V4 is a same-position route along depth

The value producers are the first three stride anchors, $\{0,3,6\}$, in **both** presets. Layers 9 and 12 can be hidden anchors without publishing values. Let $\mathcal A_\ell=\{a\in\{0,3,6\}:a<\ell\}$. Suppressing the token index, set $\bar v_{0g}=v_{0g}$ and for $\ell>0$ use

$$
\bar v_{\ell g}=(1-\lambda_{\ell g})v_{\ell g}
+\lambda_{\ell g}\sum_{a\in\mathcal A_\ell}\pi_{\ell ga}\bar v_{ag},
\quad \lambda_{\ell g}=\sigma(b_{\ell g}),
\quad \pi_{\ell g\cdot}=\mathrm{softmax}(u_{\ell g\cdot}).
$$

A singleton has weight one. `mix_values_multi` implements the equivalent lerp, initially $b=-1.5$ with multi-anchor logits $(2,-1,\ldots)$. The value published by layer 3 already contains layer 0. Layer 6 publishes its own **mixed** value too. The non-V4 path uses only layer 0. No positional rotation is applied to values. During cached decoding only the new rows traverse this depth route. A second persistent copy of every anchor's value history would double-count state.

These paths have distinct roles. Canon4 supplies short-range order before the projections, RoPE modulates which positions compete, V4 changes what a selected position contributes, and the output gate controls how much the result enters the streams. An anchor cannot restore a position that a temporal mask excludes.

## 2. Boundaries, allocation and the cost of the reference

### 2.1 The document contract

For every lane define $D_t=\sum_{i=0}^t\mathbf 1[x_i=\mathrm{BOS}]$, using $x_i$ here for token IDs. Then $s_t\le i\le t$ is equivalent to $i\le t$ and $D_i=D_t$. The layout computes this relation once, indexes phase by $r_t$, sets missing predecessor IDs outside the document, and gives each Canon tap its own lag mask. Target validity and E2 sampling masks have different meanings. Neither is a recurrence reset flag.

**Isolation criterion.** With fixed weights, load biases and stochastic choices, changing any input strictly before $s_t$ must leave outputs from $s_t$ through $t$ unchanged. Equivalently, the Jacobian of those outputs with respect to the earlier input embeddings is zero wherever defined. Shared parameters and aggregate training losses can still couple examples during an optimizer update.

The proof is induction over blocks and causal positions. Embeddings, stream controls, depth routes and semantic reads operate on a single position given fixed model state. Engram uses document-masked predecessor IDs. Each Canon tap with an out-of-document index vanishes. A temporal operator that reads only the current segment preserves the inductive invariant. So do the residual writes and final normalization. Sections 3 through 5 establish that step separately for each proposed mixer.

For `DualCopyDoc`, a source must have a valid predecessor, be a non-BOS, non-missing token, and lie in the same causal document as a non-BOS query. A live document starting at index zero therefore admits columns $1,\ldots,t$ for query $t>0$. Column one can use the key **of** BOS. Witness uses the previous raw alignment shifted by one row and one column. The physically preceding row at a boundary may belong to a different document, but the boundary query has no legal confirmation. The correction and its gradient are zero there. At the next query the predecessor alignment is already in the new segment. Preserve zero copy mass on empty rows and additive scatter for repeated IDs.

The proof uses exclusion from the softmax domain. The reference implements trunk masking with a finite additive $-10^9$ in FP32, which normally underflows masked mass. A finite sentinel alone gives no real-arithmetic guarantee for arbitrarily large logits. A new kernel should skip illegal entries or explicitly set their mass and gradient to zero. Handle an empty copy row separately. Every trunk row includes itself.

### 2.2 What the decoder actually stores

`AmpLinear` returns FP32 even with reduced-precision matrix operands. `LayerKvState::attention` appends detached `k_rot` and `v_mixed` tensors of shape $[1,G,T,p]$. A live document of $T$ tokens costs $8GpT$ **bytes per layer** in the reference. Arena spends 1,024 bytes per layer per token and Flagship spends 2,048. Grouped query rows avoid repeating the cached heads. `Tensor::cat` may copy an old prefix and temporarily keep two buffers alive. All byte counts below describe logical contents, excluding such workspace, allocator rounding and backing storage retained by views.

| Preset | 1K per layer | 4K per layer | 32K per layer | 64K per layer | 128K per layer |
|:--|--:|--:|--:|--:|--:|
| Arena | 1,048,576 | 4,194,304 | 33,554,432 | 67,108,864 | 134,217,728 |
| Flagship | 2,097,152 | 8,388,608 | 67,108,864 | 134,217,728 | 268,435,456 |

Two three-slot Canon histories add $8Ld\min(3,T)$ bytes. The pointer stores two heads of width 32 for each of shifted K and unshifted V, two FP32 raw probabilities per position, 64 FP32 entries for the next shifted key and one FP32 count. For a nonempty document the common logical payload is

$$
F(T)=8Ld\min(3,T)+512T+8T+256+4.
$$

The final four bytes are a host scalar. The token window, log-distance lookup, RoPE tables, last vocabulary output, model-dependent semantic and Engram data, control constants and container metadata are outside $F$. A hypothetical two-byte cache halves the trunk KV budget from $8LGpT$ to $4LGpT$. At Flagship 4K this is 58,720,256 bytes. Adding a two-byte pointer K/V payload of 1,048,576 bytes gives 59,768,832 bytes before Witness and Canon. This compact convention differs from the Burn decoder's actual dtype.

`KoraKvCache::len` counts the retained prompt window. Tensor history covers only the suffix starting at the last BOS. On a new BOS, clear mutable layer and pointer histories, including `prev_key`, `prev_p0`, the count and cached output. A suffix with multiple BOS tokens can skip directly to its last document when only the final prediction is needed. Evicting a token from the **live** document under the existing finite-context contract forces a fresh prefill of the surviving window. Dropping a KV row, a local ring entry or a recurrent update alone cannot undo earlier hidden-state dependencies.

### 2.3 Why query chunking still leaves a quadratic graph

For $T\le1024$ the query chunk size $q$ is 256, otherwise 512. The short branch is a single square. Later blocks multiply their query rows by the prefix ending at the block's exclusive end. With $E=q\lfloor T/q\rfloor$ the executed pair count per head is

$$
P(T)=\sum_b(e_b-b_b)e_b=\frac{E(E+q)}{2}+(T-E)T.
$$

This also gives $T^2$ for $T<q$. The block diagonal includes future entries and the prefix can include other documents. The bias masks both. Thus 1K executes 655,360 pairs and 4K executes 9,437,184, or 62.5% and 56.25% of a square respectively. Ideal causal work on documents of lengths $n_j$ is $\sum_j n_j(n_j+1)/2$. The current path still executes $P(T)$ regardless of packing.

For microbatch $B_\mu$, [the planner](../../src/planner.rs) models $4m B_\mu HLP(T)$ retained bytes. Balanced checkpointing uses $m=2$ for the QK backup and exponential input. Ordinary autodiff uses $m=3$ for the exponential input, numerator and probabilities. Peak one-block score storage is only $4B_\mu HqT$ for these divisible lengths. At Flagship 4K and batch one that is 96 MiB versus **11.8125 GiB** for all two-map saves. Chunking the forward operation does not guarantee that its backward graph releases earlier blocks.

For Full, the planner separately reserves $4B_\mu(2H+1)T^2$ for reusable backward planes and the shared bias, plus $(88B_\mu+8)T^2$ for copy scores, masks, Witness intermediates and shared positional planes. Even the bias alone costs 4 GiB at 32K and 64 GiB at 128K for one sequence. These are analytical reservations. Weights, optimizer state, linear activations, CE logits, new mixer intermediates and allocator overhead require separate accounting.

## 3. Proposal A · Kora-Hybrid

### 3.1 Topology and update

Use a grouped adaptation of [Gated Delta Networks, Section 3](https://arxiv.org/html/2412.06464). Arena repeats three delta layers followed by one global gated GQA, placing globals at **3, 7, 11**. Flagship adds a delta layer at 12 and a final global at 13, giving **3, 7, 11, 13**. Fourteen layers cannot realize a 75% replacement exactly. These four globals retain a final exact content read and give a 3.5-fold reduction in the length-dependent trunk KV term. A three-global Flagship variant would change the comparison.

Keep stride-three hidden anchors and V4 producers fixed. Every layer computes the current $[G,p]$ raw value, applies the original route and publishes the mixed value at 0, 3 or 6. A recurrent producer publishes **before** its state update. Its state matrix and readout never become value anchors. This permits even layer 3, the first global, to read precisely the intended earlier value. A placement control with Arena globals at 0, 3, 6 keeps every producer global but leaves a five-layer recurrent tail.

Retain Q, KV, Q/K gains, the output gate and $O$. In a recurrent layer drop the rotary operation and L2-normalize each RMS-scaled query and key by $\max(\|x\|_2,10^{-6})$. This keeps the key norm at most one. Each KV group owns one FP32 state $S\in\mathbb R^{p\times p}$ and serves $H/G$ distinct queries. Add two bias-free $d\to G$ projections. One possible fixed initialization prior is

$$
\alpha_{tg}=\sigma\!\left((W_\alpha z_t)_g+\mathrm{logit}(2^{-1/\tau_g})\right),
\quad \beta_{tg}=\sigma((W_\beta z_t)_g),
\quad \tau_g=64\cdot 64^{g/(G-1)} .
$$

Start both projection matrices at zero for this arm. The initial retention half-lives span 64 to 4,096 positions along directions unaffected by writes. Compute gates, state updates and chunk reductions in FP32. For clarity suppress group indices below. Select the zero matrix before processing a segment start, including a BOS within a chunk,

$$
S_t^-=
\begin{cases}
0 & r_t=0,\\
\alpha_t S_{t-1} & r_t>0,
\end{cases}
\qquad
u_t=\beta_t(\bar v_t-S_t^- k_t),
\qquad
S_t=S_t^-+u_t k_t^\top,
\qquad
y_{ht}=S_t q_{ht}.
$$

Apply the original per-query gate and $O$ to $y$. Decay, write strength and output gating are three independent decisions. For a unit key, $S_t k_t=(1-\beta_t)S_t^- k_t+\beta_t\bar v_t$. Directions orthogonal to the key receive no write. The transition on old state is right multiplication by $\alpha_t(I-\beta_t k_t k_t^\top)$, with spectral norm at most $\alpha_t$. This explains the attraction for changing bindings. It cannot guarantee indefinite recall because correlated writes interfere and decay compounds. Global layers handle explicit token retrieval.

Use a scalar-gated additive control inspired by [Gated Linear Attention](https://arxiv.org/abs/2312.06635). Set $u_t=\beta_t\bar v_t$ with the same projections, shapes and resets. This isolates prediction subtraction from retention. It is a restricted gate family relative to full feature-wise GLA. Under identical keys the control accumulates past writes, whereas the delta update corrects a prediction.

### 3.2 A chunk algorithm with exact internal resets

Partition each lane into tiles of at most 64 rows. Split tiles **at every document start**. A segment that continues a preceding tile inherits its state. A segment starting at BOS or the true lane origin receives a literal zero state. An ordinary tile edge is never a reset. For a segment of length $n$, number rows $1,\ldots,n$ and write $S_0$ for its incoming state. Define

$$
D_{ij}=\prod_{a=j+1}^{i}\alpha_a\quad(0\le j\le i),\qquad D_{ii}=1.
$$

Expanding the recurrence gives the lower-triangular solve and parallel reads

$$
u_i+\sum_{j<i}\beta_i D_{ij}(k_j^\top k_i)u_j
=\beta_i(\bar v_i-D_{i0}S_0 k_i),
$$

$$
y_{hi}=D_{i0}S_0q_{hi}+\sum_{j\le i}D_{ij}(k_j^\top q_{hi})u_j,
\qquad
S_n=D_{n0}S_0+\sum_{j\le n}D_{nj}u_j k_j^\top .
$$

The solve has unit diagonal, hence a unique solution by forward substitution. The strict lower part uses only earlier innovations. The read includes the diagonal, so a BOS can attend to its own write. Compute decay products within segments using sums of stable log-sigmoids or direct products. Never divide cumulative decays across a reset. Preserve ragged lengths or use identity transitions on padding and suppress padded reads.

**Reset proof.** At every start $S_t=\beta_t\bar v_t k_t^\top$, independent of $S_{t-1}$, and $\partial S_t/\partial S_{t-1}=0$. Subsequent transitions depend only on this state and local inputs. In the triangular formulation all cross-segment coefficients are absent, and the incoming state is selected independently per segment. Induction therefore gives the same outputs and the same zero cross-boundary derivatives for any tiling in exact arithmetic. Consecutive BOS tokens are singleton segments. This proof also covers the additive control. Select zero before evaluating an invalid incoming state, since multiplication by zero does not sanitize a NaN. Floating-point reduction order can still affect agreement within a document.

For the backward pass, checkpoint states at physical tile boundaries, replay internal segments and solve the transposed unit-triangular system in reverse. For $LU=R$, with unit lower triangular $L$, solve $L^\top Z=\nabla_U$ and accumulate $\nabla_R=Z$ and $\nabla_L=-ZU^\top$ on the strict lower triangle only. Include incoming gradients from reads and exit states. Discard state adjoints at every reset. Internal BOS positions need no stored incoming matrix. A simple checkpoint budget for $J$ recurrent layers and physical tile width $b$ is at most $4B_\mu JGp^2\lceil T/b\rceil$ bytes for one saved matrix per tile, plus linear projections and tile workspace. Arena at 4K needs 18 MiB for this component with $b=64$. Saving a full state per token instead costs 1.125 GiB.

Each recurrent layer is linear in length for fixed tile and head sizes. With $M$ global layers the complete trunk still has an $O(MdT^2)$ term. The global layers account for exactly one quarter of the Arena reference KV slope and retained softmax maps. With state included, the 4K trunk ratio is 3.91. With the pointer and Canon payload included, it is 3.48.

## 4. Proposal B · Kora-MLA with latent V4

### 4.1 Joint compression and a constraint imposed by V4

[DeepSeek-V2, Sections 2.1.2 and 2.1.3](https://arxiv.org/html/2405.04434) motivate a joint KV latent and a separate rotary key. The comparison here starts from compact GQA. Choose $c=d_c=d/4$, $r=32$ rotary dimensions, $m=p-r=32$ content dimensions, and $u=c/G$ latent dimensions per value group. Arena has $(c,u)=(64,32)$ and Flagship has $(192,48)$. The following is a trainable Kora variant. It does not generally factor an arbitrary existing checkpoint exactly.

Form the cached content latent and a single rotary key shared across KV groups,

$$
c_{\ell t}=\mathrm{RMS}_1(W^D_\ell z_t),\qquad
k^R_{\ell t}=\mathcal R_{r_t}\left(\gamma^R_\ell\odot\mathrm{RMS}_1(W^R_\ell z_t)\right).
$$

$\mathrm{RMS}_1$ has unit gain. $\mathcal R$ packs the original 16 pairs into 32 channels using the original frequencies. Split the learned 64-dimensional K gain into $\gamma^C,\gamma^R$. Set $K_{\ell g}=\mathrm{diag}(\gamma^C_\ell)U^K_{\ell g}$ with $U^K_{\ell g}\in\mathbb R^{m\times c}$. Content keys are $K_{\ell g}c_{\ell t}$. Both content and rotary branches are trained with this normalization. Keep the original query projection and learned Q RMSNorm, then gather the pass-through and rotated coordinate sets into $q^C$ and $q^R$ respectively, applying $\mathcal R$ to the latter.

Let $E_g$ select a disjoint $u$-wide slice of $c$. Introduce **one depth-shared value decoder per group** $V_g\in\mathbb R^{p\times u}$. For a fixed token define raw $a_{\ell g}=E_gc_\ell$, mixed $b_{0g}=a_{0g}$ and

$$
b_{\ell g}=(1-\lambda_{\ell g})a_{\ell g}
+\lambda_{\ell g}\sum_{a\in\mathcal A_\ell}\pi_{\ell ga}b_{ag},
\qquad \bar v_{\ell g}=V_g b_{\ell g}.
$$

V4 remains a value-only route. The content key always uses the **raw** full latent. Because the same linear $V_g$ acts on all participating layers, multiplying the recurrence by $V_g$ gives precisely Section 1.4 with raw values $V_g a_{\ell g}$. Per-group coefficients remain distinct. Independent layer-specific value decoders would break this argument. The constraint limits each group's value subspace to rank at most $u$, a material quality risk for copy-sensitive features.

### 4.2 Absorption without a hidden second cache

During training or prefill, materialize expanded keys and mixed values for compact GQA in tiles. Persist only $(c_{\ell i},k^R_{\ell i})$. A naive implementation that also retains $b_{\ell g i}$ silently adds $c$ elements per position per layer. Instead, for fixed weights compute coefficient rows indexed by layer,

$$
f_{0g}=e_0,\qquad
f_{\ell g}=(1-\lambda_{\ell g})e_\ell+
\lambda_{\ell g}\sum_{a\in\mathcal A_\ell}\pi_{\ell ga}f_{ag}.
$$

Here $e_\ell$ is a one-hot vector over layers. Induction gives $b_{\ell g i}=\sum_j f_{\ell g,j}E_gc_{ji}$, with support only on the current layer and earlier producers. The rows are nonnegative and sum to one. Store these small model constants once. At decode, load raw anchor slices from the existing producer caches for the same source tile. Assemble $b$ once per group and tile, sharing it over query heads. These rereads cost bandwidth even though they allocate no second history. During training keep the construction differentiable or use the direct recurrence.

For $g=g(h)$ the absorbed computation is

$$
\hat q^C_{ht}=K_{\ell g}^{\top}q^C_{ht},\qquad
e_{hti}=\frac{(\hat q^C_{ht})^\top c_{\ell i}+(q^R_{ht})^\top k^R_{\ell i}}{\sqrt p},
\qquad
a_{hti}=\mathrm{softmax}_{i\in[s_t,t]}(e_{hti}),
$$

$$
z^V_{ht}=\sum_i a_{hti} b_{\ell g i},\qquad
o_t=\sum_h \sigma((W_{\rm gate}z_t)_h)
             \underbrace{(O_{\ell h}V_g)}_{\text{precompute for inference}}z^V_{ht}.
$$

The first identity is the transpose rule for a dot product. The second follows from linearity and a scalar head gate. The projection of the query takes place **after** its input-dependent RMSNorm. The scale remains $1/\sqrt{64}$ even though the absorbed dot is wider. An optional optimization folds the query gain and content up-projection into the linear numerator while still computing the original normalization denominator. A separate rotary key avoids commuting a position-dependent rotation through $K_{\ell g}$.

One cannot simply move the reference K RMSNorm through $U^K$. To retain that normalization in a control, project unnormalized content and shared rotary branches, compute each group's inverse RMS over the concatenated 64 channels before applying gains and store the resulting scalar per group and source. Multiply **both** dot products by it. This costs $4GLT$ extra FP32 bytes or a corresponding recomputation. The primary proposal changes K normalization explicitly to avoid that cost.

**Time bound.** With preallocated pages, the new cache write, query transformation and final value projection are constant in prefix length. Exact dense softmax still scans $T$ keys and accumulates $T$ contributions. A previously unseen query can change the relative weight of every source. Absorption gives $O(1)$ new rows and $O(T)$ work per decode step. The pointer also scans the live document. Even append alone can be linear with the current concatenation policy. No constant-time end-to-end decoding claim follows.

**Reset proof.** The latent construction, coefficient recursion and value decoding are pointwise in token position. In the expanded and absorbed forms the only operation crossing positions uses the same legal index set. Consequently no term from before $s_t$ can affect a read or its derivative. Reset every layer's page range together, including all three producers, so an absorbed read cannot fetch a stale slice by physical address. Depth coefficients may persist for unchanged model weights.

### 4.3 What compression is possible

The equal-dtype trunk ratio is $2Gp/(c+r)$. With $c=d/4$ this gives $256/96=2.667$ for Arena and $512/224=2.286$ for Flagship. Even eliminating the rotary key entirely would cap Flagship at $512/192=2.667$. The more ambitious target requires an explicit change.

| Design | Arena ratio | Flagship ratio | Principal cost |
|:--|--:|--:|:--|
| $d/4$, 32 rotary, matched dtype | 2.667 | 2.286 | Additional anchor reads and shared value basis |
| $d/8$, 32 rotary, matched dtype | 4.000 | 4.000 | Value ranks at most 16 and 24 |
| $d/4$, 32 rotary, two-byte rows against FP32 GQA | 5.333 | 4.571 | Includes a separate precision change |

At matched precision a sixfold target would require $c+r\le\lfloor 2Gp/6\rfloor$, leaving at most 10 content dimensions in Arena and 53 in Flagship before divisibility constraints. Use a matched reduced-precision GQA control whenever reporting a precision gain. The pointer keeps its own projections and Witness state in all arms. Architectural independence guarantees the same copy computation for identical hidden states. It provides no guarantee that a trained low-rank trunk will supply equally useful states.

### 4.4 The bandwidth cost of preserving the value route

Suppose a decode kernel reads each layer's own latent and rotary key once per source, reuses them across its heads, and fetches each required earlier producer once per consuming layer. Let $A_\Sigma=\sum_{\ell=1}^{L-1}|\mathcal A_\ell|$. This is $3+6+15=24$ for Arena and $3+6+21=30$ for Flagship. Reading every group slice of a producer consumes $Gu=c$ elements. The resulting logical reads per historical token across the stack are

$$
R_{\rm GQA}=2LGp,\qquad
R_{\rm MLA}=L(c+r)+A_\Sigma c .
$$

| Preset | GQA elements | B $d/4$ resident | B $d/4$ read | B $d/8$ resident | B $d/8$ read |
|:--|--:|--:|--:|--:|--:|
| Arena | 3,072 | 1,152 | 2,688 | 768 | 1,536 |
| Flagship | 7,168 | 3,136 | 8,896 | 1,792 | 4,672 |

Under this schedule the Flagship $d/4$ design reads **24.1% more elements** than GQA despite storing 56.25% fewer. The break-even rank is $c<L(2Gp-r)/(L+A_\Sigma)$, about 74.7 in Arena and 152.7 in Flagship for a strict reduction. Physical device-memory traffic also depends on cache hits, page layout and head reuse. Profile producer reads separately from reads of a layer's own latent. This distinction is especially important when the active prefix outgrows the device's last-level cache.

## 5. Proposal C · Partial RoPE, global NoPE and sliding windows

### 5.1 A schedule tied to existing depth anchors

Use $W=512$ **including the current token**. Global layers coincide with hidden anchors, so every group of two local layers can feed a later global read except at the trailing edge. The rationale follows [SWAN-GPT](https://openreview.net/attachment?id=mfK2h2LSBu&name=pdf), with a Kora-specific stride and half-head rotary layout.

| Preset | Global layers | Local partial-RoPE layers | Globals with YaRN in the mixed variant |
|:--|:--|:--|:--|
| Arena | 0, 3, 6, 9 | 1, 2, 4, 5, 7, 8, 10, 11 | 3, 9 |
| Flagship | 0, 3, 6, 9, 12 | 1, 2, 4, 5, 7, 8, 10, 11, 13 | 3, 9 |

The primary arm uses NoPE in every global layer, omitting rotation while preserving Q/K normalization and all 64 coordinates. The mixed arm retains partial RoPE at globals 3 and 9 and uses NoPE at the others. Both leave V4 producers unchanged. Arena has no layer 12. The all-global partial-RoPE model remains the reference.

For a local query use $\mathcal I_t=[\max(s_t,t-W+1),t]$. Keep the original table frequencies at every length. A local head observes only relative displacements from 0 to 511. The pre-attention Canon can admit information from three positions before the earliest directly attended key. In one branch the largest input lag through that route is $511+3=514$, bounded by the document start. The post-attention Canon can extend the block's dependency another three positions. Thus a 512-entry ring bounds the direct KV read, while the actual hidden receptive field can be longer. Global NoPE sees order indirectly through these features, causal prefixes and earlier layers.

**Reset proof.** Both local and global index sets are subsets of $[s_t,t]$. Tag ring entries with a segment generation and logical index, or reset the valid length and cursor atomically. Read at most $\min(W,r_t+1)$ valid entries after inserting the current key. Reusing the slot $t\bmod W$ discards precisely the key at $t-W$ when the window is full. Use $r_t$ for phase, never the ring slot. Reset both Canon histories and the pointer on BOS. Together with Section 2.1 this also covers a reset exactly at wraparound. Local ring rollover has different semantics from eviction of a live token by the outer prompt window.

### 5.2 A frequency rule for the mixed arm

Use the [YaRN by-parts interpolation and temperature rule, Sections 3.2 and 3.3](https://arxiv.org/html/2309.00071) as a specified candidate. Train the mixed topology through $L_0=4096$ with scale one. For an evaluation horizon $L_*$ choose $s=\max(1,L_*/L_0)$ before prefill. For each of the 16 **actual** rotary pairs set

$$
\nu_j=\frac{L_0\omega_j}{2\pi},\quad
\gamma_j=\mathrm{clip}\left(\frac{\nu_j-1}{32-1},0,1\right),\quad
\omega'_j=\omega_j\left(\gamma_j+\frac{1-\gamma_j}{s}\right),
\quad a_s=1+0.1\ln s .
$$

At the selected global layers compute the full partial-RoPE logit with frequencies $\omega'_j$ and multiply by $a_s^2$. Apply the factor before masking. Scaling only the rotated channels would also change the balance between positional and content evidence. Keep local and global NoPE scales fixed. Include a frequency-only control with $a_s=1$ because the published temperature fit used a different architecture.

The limited spectrum matters. At 4K the slowest rotated pair makes approximately 4.088 turns in Arena and 1.389 in Flagship. With the proposed thresholds **no pair** lies in the pure interpolation band. Arena leaves pairs 0 through 8 unchanged and blends 9 through 15. Flagship leaves 0 through 7 unchanged and blends 8 through 15. At 64K the scale is 16 and $a_s^2\approx1.6314$. This large global temperature change merits an independent check for attention collapse. Never change the frequency policy partway through a cached stream. A scale change invalidates both stored keys and downstream states.

The zero-shot claim to investigate is **training at or below 4K, followed by evaluation at 64K without weight updates**. Train each topology with its intended local masks and its intended NoPE layers. A post-hoc topology change on an existing checkpoint is a separate conversion experiment. At 64K an unscaled global query competes against up to sixteen times as many keys as at 4K. In a simple one-signal model with $n$ equal distractor logits and margin $\Delta$, signal mass is $1/(1+n e^{-\Delta})$. Holding mass fixed after a sixteenfold increase requires an additional $\ln 16$ in margin. Removing long-distance rotary phases alone cannot guarantee retrieval. Score early, middle and late positions separately.

## 6. Reproducible cost ledger

### 6.1 Resident history

The following counts are exact integer bytes for one live document, with no draft model or speculative branches. Let $M$ be the number of global layers in A, $N$ their count in C, $w=\min(T,W)$ and $k=8Gp$. Under the FP32 convention,

$$
K_0=kLT,\qquad K_A=kMT,\qquad S_A=4(L-M)Gp^2,
$$

$$
K_B=4L(c+r)T,\qquad K_C=k[NT+(L-N)w].
$$

$S_A$ is 294,912 bytes on Arena and 655,360 on Flagship. Each delta layer has a 32,768 or 65,536 byte state respectively. Each B layer stores 384 or 896 bytes per position. A full local C ring costs 524,288 or 1,048,576 bytes per layer.

| Preset | T | GQA | A global KV | A incl. state | B joint KV | C ring + global |
|:--|--:|--:|--:|--:|--:|--:|
| Arena | 1K | 12,582,912 | 3,145,728 | 3,440,640 | 4,718,592 | 8,388,608 |
| Arena | 4K | 50,331,648 | 12,582,912 | 12,877,824 | 18,874,368 | 20,971,520 |
| Arena | 32K | 402,653,184 | 100,663,296 | 100,958,208 | 150,994,944 | 138,412,032 |
| Arena | 64K | 805,306,368 | 201,326,592 | 201,621,504 | 301,989,888 | 272,629,760 |
| Arena | 128K | 1,610,612,736 | 402,653,184 | 402,948,096 | 603,979,776 | 541,065,216 |
| Flagship | 1K | 29,360,128 | 8,388,608 | 9,043,968 | 12,845,056 | 19,922,944 |
| Flagship | 4K | 117,440,512 | 33,554,432 | 34,209,792 | 51,380,224 | 51,380,224 |
| Flagship | 32K | 939,524,096 | 268,435,456 | 269,090,816 | 411,041,792 | 344,981,504 |
| Flagship | 64K | 1,879,048,192 | 536,870,912 | 537,526,272 | 822,083,584 | 680,525,824 |
| Flagship | 128K | 3,758,096,384 | 1,073,741,824 | 1,074,397,184 | 1,644,167,168 | 1,351,614,464 |

Adding $F(T)$ from Section 2.2 gives the **trunk, Canon and pointer payload** including A's state. These numbers exclude host-side prompt and lookup tables and should not be read as peak device allocations.

| Preset | T | GQA + common | A + state + common | B + common | C + common |
|:--|--:|--:|--:|--:|--:|
| Arena | 1K | 13,189,380 | 4,047,108 | 5,325,060 | 8,995,076 |
| Arena | 4K | 52,535,556 | 15,081,732 | 21,078,276 | 23,175,428 |
| Arena | 32K | 419,766,532 | 118,071,556 | 168,108,292 | 155,525,380 |
| Arena | 64K | 839,459,076 | 235,774,212 | 336,142,596 | 306,782,468 |
| Arena | 128K | 1,678,844,164 | 471,179,524 | 672,211,204 | 609,296,644 |
| Flagship | 1K | 30,150,916 | 9,834,756 | 13,635,844 | 20,713,732 |
| Flagship | 4K | 119,828,740 | 36,598,020 | 53,768,452 | 53,768,452 |
| Flagship | 32K | 956,821,764 | 286,388,484 | 428,339,460 | 362,279,172 |
| Flagship | 64K | 1,913,385,220 | 571,863,300 | 856,420,612 | 714,862,852 |
| Flagship | 128K | 3,826,512,132 | 1,142,812,932 | 1,712,582,916 | 1,420,030,212 |

At 128K, A reduces this combined history by 3.56 times in Arena and 3.35 times in Flagship. A separate copy cache is a growing fraction of the remaining budget. For Flagship at 4K, B and C both store 51,380,224 trunk bytes. At 32K, C already stores fewer, since nine rings stopped growing at 512.

### 6.2 Retained training maps

For local layers a true band kernel visits $P_W=wT-w(w-1)/2$ pairs on one document. For packed documents use $\sum_j P_W(n_j)$. C assumes compact band storage, while all global layers retain the current block-triangular layout. With $m=2$, the proposed map terms are $8B_\mu HMP$ for A, $8B_\mu HLP$ for expanded B and $8B_\mu H[NP+(L-N)P_W]$ for C. Multiplying a dense matrix by a window mask saves none of the local storage.

The table reports GiB rounded to four decimals for batch one. The final column is the common planner reserve from Section 2.3 if backward buffers, layout and copy remain unchanged. It must be added once to any map column. The modeled A and C columns assume their new kernels exist. B retains the baseline number of probability entries even with smaller KV.

| Preset | T | GQA or B, 3 maps | GQA or B, 2 maps | A globals, 2 maps | C, 2 maps | Other quadratic |
|:--|--:|--:|--:|--:|--:|--:|
| Arena | 1K | 0.3516 | 0.2344 | 0.0586 | 0.1719 | 0.1289 |
| Arena | 4K | 5.0625 | 3.3750 | 0.8438 | 1.5938 | 2.0625 |
| Arena | 32K | 292.5000 | 195.0000 | 48.7500 | 68.9688 | 132.0000 |
| Arena | 64K | 1161.0000 | 774.0000 | 193.5000 | 265.9688 | 528.0000 |
| Arena | 128K | 4626.0000 | 3084.0000 | 771.0000 | 1043.9688 | 2112.0000 |
| Flagship | 1K | 1.2305 | 0.8203 | 0.2344 | 0.6096 | 0.1914 |
| Flagship | 4K | 17.7188 | 11.8125 | 3.3750 | 5.8010 | 3.0625 |
| Flagship | 32K | 1023.7500 | 682.5000 | 195.0000 | 257.1447 | 196.0000 |
| Flagship | 64K | 4063.5000 | 2709.0000 | 774.0000 | 994.3947 | 784.0000 |
| Flagship | 128K | 16191.0000 | 10794.0000 | 3084.0000 | 3908.8947 | 3136.0000 |

At Arena 4K the two-map plus other-quadratic subtotal moves from 5.4375 to 2.90625 GiB with A, a **1.87-fold** change before recurrent checkpoints and other activations. At 32K even A retains 48.75 GiB of global maps, on top of 132 GiB in other quadratic reservations. This is the reason to address both the layout and the pointer before any long-context training proposal. Decode cache size alone predicts little about that graph.

### 6.3 Counting conventions and equations

Count one dense multiply-accumulate as two FLOPs, including the first term of a dot product. Count matrix projections, QK, PV, recurrent matrix contractions, triangular updates and weighted sums for the value route. Express each route as a single weighted reduction over raw current and mixed producer vectors, or the equivalent flattened coefficients for absorbed B. This is a fixed algebraic convention for the lerp. It need not match the number of instructions generated by a backend.

Exclude scalar gates and their nonlinearities, elementwise decay and scaling, mask arithmetic, reductions for normalization and softmax, rotary transforms, address movement, parameter preprocessing and padding. Include the **linear projections** generating gates. Canon, mHC2, hidden routing, FFNs, experts, memory, pointer and vocabulary head lie outside the mixer tables. In particular, the dense training pointer has another $4\cdot2\cdot32\,T^2=256T^2$ QK/PV FLOPs per sequence, and one ordinary pointer decode row costs $256T$ in these contractions. The tables count forward contractions, not training steps or wall time.

Let $X=\sum_{\ell=1}^{L-1}(1+|\mathcal A_\ell|)$, equal to 35 or 43. Set

$$
D=2(2d^2+2dGp+dH),\qquad V=2GpX,\qquad
\Delta_D=4dG,\qquad R=2(2G+H)p^2 .
$$

$D$ is the per-token projection cost of one GQA layer, $V$ is the network-wide V4 reduction and $\Delta_D$ pays for two extra grouped gate projections per delta layer. $R$ counts one state prediction and one rank-one write per group, plus one read per query head.

For a segment of $n$ rows let $J_-=n(n-1)/2$ and $J_+=n(n+1)/2$. The Section 3.2 algorithm costs

$$
F_{\rm seg}(n)=nR+4p(GJ_-+HJ_+).
$$

The first term includes incoming-state products with K and Q and the final state update. The strict lower term covers key inner products and triangular substitution. The inclusive lower term covers key-query products and innovation reads. We count the unpadded triangular operations and a regular incoming-state product even for the first zero state. Dense GEMMs over both triangles would raise the count. All tabulated lengths divide into full tiles $b=64$, giving $R_b=F_{\rm seg}(b)/b$ of 114,944 and 295,936 respectively. For ragged packs sum actual segment costs.

For B, charge a per-layer V up-projection in expanded prefill even though its parameters are shared. Decode precomputes $O_{\ell h}V_g$, computes $K_{\ell g}^{\top}q^C$ per head and reconstructs every attended latent tile once per group. Define

$$
D_B=2[2d^2+d(c+r)+Gmc+pc+dH],\qquad V_B=2cX,
$$

$$
D_B'=2[d^2+d(c+r)+dH+Hmc+Hdu].
$$

Here $m=32$ denotes content width, distinct from the map multiplicity in Section 2.3. The four reference schedules for one prefill are

$$
\begin{aligned}
F_0 &= T(LD+V)+4dLP,\\
F_A &= T[LD+V+(L-M)(\Delta_D+R_b)]+4dMP,\\
F_B &= T(LD_B+V_B)+4dLP,\\
F_C &= T(LD+V)+4d[NP+(L-N)P_W].
\end{aligned}
$$

For one ordinary decode step, $T$ includes the new token and no outer-window rebuild occurs. The exact counts under the same convention are

$$
\begin{aligned}
f_0 &= LD+V+4dLT,\\
f_A &= LD+V+(L-M)(\Delta_D+R)+4dMT,\\
f_B &= LD_B'+T[2HL(c+r+u)+V_B],\\
f_C &= LD+V+4d[NT+(L-N)w].
\end{aligned}
$$

B's $TV_B$ term is deliberate. The raw-only cache reconstructs historical mixed slices at every step. The two attention dot widths are now $c+r$ and $u$. Absorption can therefore increase arithmetic even as it reduces capacity. No model is credited for arithmetic saved by a hypothetical sparse global kernel.

For the additive GLA control, the state prediction and strict lower solve disappear. Replace $R$ by $R-2Gp^2$ and $R_b$ by $R_b-2Gp^2-2pG(b-1)$ in A. All storage terms and gate projections are unchanged.

### 6.4 Exact forward contraction FLOPs

**Single-document prefill**

| Preset | T | GQA | A, chunked | B, expanded | C, banded |
|:--|--:|--:|--:|--:|--:|
| Arena | 1K | 12,919,242,752 | 7,957,643,264 | 12,109,348,864 | 10,773,856,256 |
| Arena | 4K | 135,428,833,280 | 52,768,538,624 | 132,189,257,728 | 74,227,646,464 |
| Arena | 32K | 6,855,866,712,064 | 1,865,257,320,448 | 6,829,950,107,648 | 2,525,468,033,024 |
| Arena | 64K | 26,905,872,957,440 | 7,029,049,524,224 | 26,854,039,748,608 | 9,450,054,221,824 |
| Arena | 128K | 106,588,304,048,128 | 27,252,238,581,760 | 106,484,637,630,464 | 36,493,366,132,736 |
| Flagship | 1K | 73,569,665,024 | 56,593,219,584 | 68,279,205,888 | 66,328,985,600 |
| Flagship | 4K | 587,410,178,048 | 310,124,740,608 | 566,248,341,504 | 380,856,172,544 |
| Flagship | 32K | 24,902,807,584,768 | 8,253,433,970,688 | 24,733,512,892,416 | 10,287,712,043,008 |
| Flagship | 64K | 95,985,103,536,128 | 29,701,007,474,688 | 95,646,514,151,424 | 37,071,715,303,424 |
| Flagship | 128K | 376,688,160,538,624 | 112,178,573,082,624 | 376,010,981,769,216 | 140,117,745,074,176 |

**Single new token**

| Preset | T | GQA | A, recurrent | B, absorbed | C, ring |
|:--|--:|--:|--:|--:|--:|
| Arena | 1K | 17,335,040 | 8,506,112 | 20,340,736 | 13,140,736 |
| Arena | 4K | 55,083,776 | 17,943,296 | 71,852,032 | 25,723,648 |
| Arena | 32K | 407,405,312 | 106,023,680 | 552,624,128 | 143,164,160 |
| Arena | 64K | 810,058,496 | 206,686,976 | 1,102,077,952 | 277,381,888 |
| Arena | 128K | 1,615,364,864 | 408,013,568 | 2,200,985,600 | 545,817,344 |
| Flagship | 1K | 88,360,448 | 58,664,448 | 146,534,400 | 74,204,672 |
| Flagship | 4K | 220,481,024 | 96,413,184 | 478,015,488 | 121,390,592 |
| Flagship | 32K | 1,453,606,400 | 448,734,720 | 3,571,838,976 | 561,792,512 |
| Flagship | 64K | 2,862,892,544 | 851,387,904 | 7,107,637,248 | 1,065,108,992 |
| Flagship | 128K | 5,681,464,832 | 1,656,694,272 | 14,179,233,792 | 2,071,741,952 |

For a worked example, Arena 4K gives $D=395{,}264$, $V=8{,}960$, $P=9{,}437{,}184$ and $P_W=1{,}966{,}336$. The global contribution in A is $4\cdot256\cdot3P=28{,}991{,}029{,}248$ FLOPs. The remaining projections, value routes and delta chunks contribute 23,777,509,376. For a like-for-like training estimate, the reference planner charges $12dLP$ for forward and backward QK/PV. Recurrent replay, triangular adjoints and shared-parameter gradients need their own training ledger.

**Equal-precision compression control.** The following additional B arm changes only $c$ to $d/8$ in the cost equations. $r$ remains 32. The cache column is trunk-only and is exactly one quarter of reference GQA. The smaller rank lowers the history read cost, especially for Arena.

| Preset | T | B (d/8) KV bytes | B (d/8) expanded FLOPs | B (d/8) absorbed step FLOPs |
|:--|--:|--:|--:|--:|
| Arena | 1K | 3,145,728 | 11,805,065,216 | 12,640,256 |
| Arena | 4K | 12,582,912 | 130,972,123,136 | 43,114,496 |
| Arena | 32K | 100,663,296 | 6,820,213,030,912 | 327,540,736 |
| Arena | 64K | 201,326,592 | 26,834,565,595,136 | 652,599,296 |
| Arena | 128K | 402,653,184 | 106,445,689,323,520 | 1,302,716,416 |
| Flagship | 1K | 7,340,032 | 65,628,340,224 | 87,502,848 |
| Flagship | 4K | 29,360,128 | 555,644,878,848 | 269,758,464 |
| Flagship | 32K | 234,881,024 | 24,648,685,191,168 | 1,970,810,880 |
| Flagship | 64K | 469,762,048 | 95,476,858,748,928 | 3,914,870,784 |
| Flagship | 128K | 939,524,096 | 375,671,670,964,224 | 7,802,990,592 |

At Flagship 128K this narrower B still requires more decode contractions than GQA. Capacity, memory traffic and latency should be measured separately.

## 7. Arena 25M experiments at equal parameter count

### 7.1 Budget identity

Use the Full V_Stack census of **25,427,085 stored, 13,630,605 active** in the [Burn model overview](../../README.md). Eight top-two layers leave $8(12-2)2\cdot256\cdot288=11{,}796{,}480$ expert parameters inactive. Keep the experts, routers, folded norm gains, embedding, memory sites, V4 logits, V5 and pointer fixed. Every unit of the always-active shared or dense FFN width costs $2d=512$ parameters. Therefore the following adjustments preserve both counts exactly.

Start from the per-layer widths $(576,443,224,224,224,224,256,384,416,416,608,608)$ in `KoraConfig::with_vstack`. Apply the schedule **after** enabling V_Stack. Retain the Arena V1 variance correction using each new actual width.

| Arm | Mixer change across 12 layers | FFN compensation | Net stored and active change |
|:--|--:|:--|--:|
| Reference and every C variant | 0 | None | 0 |
| A, nine recurrent layers | $9(2dG)=+9{,}216$ | Remove 2 units at each of those nine sites | 0 |
| B, $c=64$ | $-438{,}272$ | Add 64 at layer 1 and 72 at each other layer, 856 total | 0 |
| B, $c=32$ | $-563{,}200$ | Add 88 at layer 1 and 92 at each other layer, 1,100 total | 0 |

For a clean A placement comparison, apply the **same** nine FFN changes at the canonical recurrent sites $\{0,1,2,4,5,6,8,9,10\}$ even when moving the globals. All A controls have nine recurrent layers. A's gate priors are fixed constants. Changing them to learned biases would invalidate the count.

To verify B algebraically, the baseline attention module has $2d^2+2dGp+dH+2p=197{,}760$ parameters per layer. B keeps $Q,O$, the output gate and $2p$ learned gains. It replaces the fused KV projection by $d(c+r)+Gmc$ parameters per layer and adds $pc$ shared across the network. Thus

$$
\Delta P_B=L[d(c+r)+Gmc-2dGp]+pc .
$$

At $c=64$ this is $12(-36{,}864)+4{,}096$. At $c=32$ it is $12(-47{,}104)+2{,}048$. Register the shared value decoder once at the model root. Duplicating it inside every block breaks both the derivation and optimizer accounting.

Equal parameter counts do not equalize compute. In Section 6, add $4dT\sum_\ell\Delta w_\ell$ forward FLOPs to the **difference** versus the reference when accounting for FFN resizing, or replace $T$ by one for decode. B's extra capacity in dense FFNs may also affect quality. Report an auxiliary fixed-width B diagnostic separately from the equal-budget comparison if attribution remains ambiguous.

### 7.2 Priority and falsifiable contrasts

Each row describes a future comparison. No result or execution is implied. Keep the same optimized global attention and pointer implementation for all arms, including the reference.

| Priority | Candidate | Matched comparison | Question and failure signal |
|:--|:--|:--|:--|
| 0 | Full V_Stack, all-global partial RoPE | Existing semantics versus tiled reference | Do logits, legal sets, gradients, cache reuse and copy mass agree before changing architecture? |
| 1 | C-local, $W=512$, global partial RoPE unchanged | Reference | What does restricting eight layers alone cost at 1K and 4K? |
| 2 | C-NoPE at 0, 3, 6, 9 | C-local | Does removing global phase improve long-distance recall without losing local order? |
| 3 | C-mixed at scale one during training, scaled globals 3 and 9 at evaluation | C-NoPE and the same mixed checkpoint with unscaled, frequency-only and full YaRN reads | Separate topology, interpolation and temperature. Watch 4K regression and head entropy. |
| 4 | A delta, globals 3, 7, 11 | Reference and best C | Does explicit overwrite improve changing bindings and memory per document? |
| 5 | A additive, same gates and positions | A delta | Is prediction subtraction useful at matched state capacity? |
| 6 | A delta, globals 0, 3, 6 | A delta at canonical positions | Does keeping all producers global outweigh losing a late exact read? |
| 7 | B $d/4$, FP32 cache | Reference, then expanded versus absorbed reads of the same B weights | Can lower resident bytes offset extra anchor traffic while preserving copy calibration? |
| 8 | B $d/8$, FP32 cache | B $d/4$ | Is fourfold compression acceptable at rank 16 per group? |
| 9 | Two-byte cache on finalists and reference | Same weights and FP32 histories | Attribute quantization error and capacity savings separately. |

Do not stack A and B initially. The B coefficient reconstruction assumes raw latents at every value producer, including 0 and 6. The canonical A schedule makes both recurrent. A combined variant would need explicit compatible producer projections and a new memory ledger.

### 7.3 Data, diagnostics and decision rules

1. **Match optimization exposure.** Fix tokenizer, normalized 1 GiB unique stream, boundaries, effective tokens per update, optimizer horizon, schedule, dropout, precision, seed and averaging policy. Use [the existing curriculum](../../src/eval.rs) with 50% of steps at 1K, 30% at 2K and 20% at 4K, with identical rounding and the same token budget in each update. Report consumed and supervised tokens separately. Use seed 4829 for screening and 9059 as an independent paired confirmation. Short screens can reject failures. A positive conclusion requires the complete matched horizon. Report raw and averaged checkpoints separately.
2. **Measure the trunk and the copy head separately.** Report base and mixture bits per byte (BPB), copy weight, correct-token copy mass, false-copy rate, Witness lift and V5 agreement. Break results out by English, Cosmo, code, held-out Wikipedia, rare tokens and repeated identifiers. Track expert occupancy and semantic-key usage to expose indirect regressions. Use the same held-out documents across arms.
3. **Separate retrieval from updating.** Generate held-out single and multiple key retrieval, repeated-key overwrite, delayed recall among similar keys and order-sensitive code probes. Include answers that cannot be emitted by copying one source token. Report exact match by source distance and position decile with and without the pointer contribution from the same hidden states. For A, track state norm, innovation norm, write strength and projected retention. For B, track singular values of $V_g$, effective rank of reconstructed values and bytes read from producer layers. For C, report attention mass by lag, head entropy and gate saturation.
4. **Freeze the extrapolation protocol.** Use 1K and 4K controls and 8K, 16K, 32K and 64K held-out single-document contexts. Reserve 128K as a cost and stress horizon. Keep the target suffix and its scoring denominator fixed across prefix lengths. Short packed documents cannot establish long dependency recall. Include beginning, middle and end placements and a control where the relevant key is deliberately outside the retained prompt. Never tune a scale on the final 64K holdout.
5. **Decide against a declared tolerance.** For candidate minus reference, require the upper paired 95% confidence bound to be at most $+0.001$ BPB on the 4K mixture and $+0.003$ BPB on each rare-token and code slice. Require the lower bound on repeated-identifier exact match to be at least $-1$ percentage point. These are proposed screening thresholds. Resample paired documents, keep windows from one document together, report both seeds separately and use an independent confirmation split after selection. For long-context promotion also require a positive lower bound on the prespecified 64K retrieval difference, or a separately declared non-inferiority margin for a capacity-only candidate. Reject any cross-document influence regardless of aggregate score.
6. **Charge the actual resource.** Record resident history, peak allocated and reserved memory, bytes moved per step, prefill time, ordinary decode latency and rebuild latency separately. Report effective tokens per second at fixed batch and attainable concurrency at fixed memory. Keep compilation and first-use tuning separate. A favorable FLOP count alone does not establish a speedup.

## 8. Implementation blueprint for the Burn crate

### Phase 0 · Remove shared quadratic allocations first

- **Layout.** In [layers.rs](../../src/layers.rs), expose document starts, relative positions and segment spans as linear metadata. Retain the small dense implementation as a reference. Let consumers request a range predicate or a tile bias. Keep the full-document pointer predicate separate from the local attention window. Today [copy.rs](../../src/copy.rs) derives legality directly from `layout.attn_bias`. Replacing that field with a local mask would silently truncate copy reach.
- **Global reference.** In [model.rs](../../src/model.rs) and [kv_cache.rs](../../src/kv_cache.rs), share a single pair-range specification. Use tiled online softmax with FP32 running maximum, denominator and weighted numerator. For block logits $e$ and old state $(m,l,v)$, set $m'=\max(m,\max e)$, $l'=e^{m-m'}l+\sum_i e^{e_i-m'}$ and $v'=e^{m-m'}v+\sum_i e^{e_i-m'}v_i$. Skip empty tiles and handle the first nonempty tile explicitly. Save row log-normalizers and outputs, then replay legal tiles in backward as in [FlashAttention](https://arxiv.org/abs/2205.14135). Expressing a loop in ordinary autodiff can still retain every intermediate. Specify a custom backward or an explicit replay boundary before claiming linear activation storage.
- **Copy reference.** Compute raw score log-normalizers in tiles. In a second pass reconstruct the previous row's shifted raw probability with a one-row, one-column halo, apply legal confirmation and recalculate corrected attention, target mass, peaks, sharpness, context and lift. Propagate both credit and lift derivatives into the earlier raw distribution. Preserve empty rows, gradients shared across tied legal maxima, and repeated-token scatter. The separate `chunked_copy_ce` vocabulary loop does not tile this graph.
- **Planner.** Replace the uniform layer multiplier in [planner.rs](../../src/planner.rs) with per-kind map, state, replay and tile terms. Keep the present reservations until equivalent compact backward paths exist. Use checked sizes and wide index arithmetic for rectangular products. At 64K even $T^2$ exceeds the largest unsigned 32-bit index count. Profile the reference's phase time and memory before any long run.

### Phase 1 · Make schedules explicit

- In [config.rs](../../src/config.rs) define a per-layer mixer kind, global or window range, rotary policy, optional delta tile size, latent width and cache dtype. Validate $H\bmod G=0$, $p\bmod4=0$, $c\bmod G=0$, positive windows, even rotary width and compatible producer representations. Keep the baseline as the default. Keep V4 publication independent of global placement.
- In [model.rs](../../src/model.rs) return the stream delta and an optional same-position anchor payload from each mixer. A and C expose mixed $[B_\mu,G,T,p]$ values. B exposes mixed $[B_\mu,G,T,u]$ slices to later layers in prefill. Keep the pre-route taps, V4 append-after-read ordering, post block and DepthBackout unchanged. Share the value decoder at model scope.
- In [layers.rs](../../src/layers.rs) key phase tables by base, original head width, rotary coordinates, horizon and scale. The current `DocumentLayout::build` requires the input length to fit `RopeTable`. Extend capacity deliberately, gather only the needed rows and bypass rotation at NoPE sites. Avoid changing the training mask when using a longer evaluation table.

### Phase 2 · Keep incremental and batched semantics aligned

- In [kv_cache.rs](../../src/kv_cache.rs) retain two Canon histories in every layer. Replace uniform K/V storage with appendable global pages, generation-tagged local rings, FP32 grouped delta matrices or raw latent and rotary pages. Reuse shared model constants only under a matching model, precision and schedule fingerprint. Invalidate `last_out` on any mismatch. Keep the current distinction between a document reset and a full model reset.
- Preserve `prefill_or_continue` semantics for identical prompts, strict suffixes, suffixes containing several BOS tokens, empty prompts and changes to an earlier token. A continuation starts with cached relative position, predecessor IDs, taps and state. A new lane or document starts with zero history. For a live-window eviction, rebuild all dependent layers and the pointer. The one-row decoder should never construct a square layout.
- In [optim_kora.rs](../../src/optim_kora.rs) keep head splits for ordinary Q and standard KV. Add explicit roles for the two delta gate matrices, low-rank down-projection, rotary key and group up-projections. Register shared tensors exactly once, including moments, clipping buckets and averaging. Match the parameter visitor and closed-form census. The present Arena `kv_split` assumes $2G$ blocks of width $p$ and cannot be reused blindly for a joint latent.
- Version the topology, phase policy and parameter names in [kbin.rs](../../src/kbin.rs) and resume metadata in [train.rs](../../src/train.rs). Validate schedule identity even for shape-compatible C checkpoints. [The existing KORA2 exporter](../../src/kora2_export.rs) targets standard non-V_Stack models and assumes conventional Q/KV projections. Reject unsupported exports explicitly until a compatible reader and schema exist.

### Phase 3 · Verification before scaling

The following are acceptance criteria for a future implementation.

| Invariant | Adversarial case | Expected relationship |
|:--|:--|:--|
| Document isolation | No initial BOS, adjacent BOS, BOS at 63/64/65, 255/256/257 and 511/512/513, different lane boundaries | Packed outputs equal isolated segments to the agreed precision. Earlier input gradients vanish for a suffix-only objective. |
| Delta recurrence | Partial last tile, several resets per tile, extreme decay, repeated keys | Serial and triangular reads, exit states and adjoints agree. Reset state is independent of every preceding segment. |
| MLA factorization | Distinct logits per group, all three producers, nontrivial output gates | Direct mixed values equal decoded latent mixtures. Expanded and absorbed logits and contexts agree for the same B weights. |
| Locality and phase | Lengths $W-1,W,W+1$, multiple wraps, long offsets and scale changes | Ring and band reads agree with dense legal-set attention. Changing the scale triggers a rebuild. |
| Pointer independence | Input-only BOS, first legal source, ties, duplicate token IDs, source older than 512 | Legal mass, Witness, copy weight and final distribution agree with the full-document pointer at fixed hidden states. |
| Incremental reuse | One-token versus suffix continuation, BOS inside suffix, live eviction | Reused and fresh windows give the same final distribution and copy weight within precision. |
| Accounting | Every schedule, tied value basis, checkpoint reload | Exact stored and active totals, one optimizer slot per parameter, no stale state after reload. |

Use the [local benchmark protocol](../../BENCHMARK_PROTOCOL.md) for any later hardware qualification. Establish numerical equivalence on small shapes first, then profile and optimize the limiting phase before scaling. Measurements need their own approval and resource checks.

## 9. Decision

C is the smallest change that directly addresses length extrapolation. Its local rotations stay inside a familiar displacement range and its global layers retain explicit token retrieval. A offers the strongest reduction in the length-dependent Arena cache and global attention maps, with a specific risk of interference between stored bindings. B serves a narrower capacity objective. At the requested $d/4$ rank its equal-precision savings fall below fourfold, and absorption moves work into the prefix scan.

The first implementation milestone is a reference that can process long documents without allocating a dense mask or retaining all Witness and attention planes. Against that reference, select a mixer using paired quality, prefix memory and measured latency. The formulas establish which costs can fall. Only the controlled comparisons can establish whether Kora retains its copy accuracy and generalizes from 4K to 64K.
