# DualCopyDoc v2 for Kora v3.1 and v4.0

## Exact lexical retrieval, recursive Witness evidence and calibrated copy decisions at 128K

**Architecture proposal 03 · Research design · No new measurements**

### Abstract

Kora already separates two questions that a vocabulary classifier must usually answer together. Which earlier context resembles the present one, and which token followed it? The first answer comes from two learned alignments. The second is an exact read of the document. This separation is especially valuable for identifiers and names whose local recurrence is much more predictable than their corpus frequency. Its current cost is a dense pairwise computation during training and a growing search on each cached decoding step.

We propose an exact count model over document-local continuations alongside a sparse neural pointer. A bounded search scores 256 recent sources, up to 32 retrieved semantic sources and four lexical representatives per query. All legal token IDs retain copy support, including those absent from this shortlist. A recursive Witness then follows consecutive alignments, and a span proposer uses them to draft tokens for verification. A separate gate learns when this evidence is useful while a training rule guarantees a minimum direct gradient coefficient for the base language model.

The proposed one-stream memory plan uses **55.19 MiB at 131,072 tokens** for all three copy extensions together, under explicit storage and execution assumptions. The bound covers the copy subsystem. A 128K model also needs a different treatment of trunk attention, layout masks, vocabulary projection and training activations. The design makes no claim of measured speed, dense probability equivalence after pruning, or improved held-out quality.

**Release recommendation.** For v3.1, isolate calibration and the anchor schedule on the existing dense head, then evaluate the exact count index as a separate readout. For v4.0, change the retrieval support and cache format together, and add recursive state only if its quality benefit pays for advancing every prefill row. Phrase proposals can be evaluated on frozen alignments independently of the recurrence.

### 1. What the existing head computes

The reference is the Burn implementation. [`DualCopyDoc::forward` and `chunked_copy_ce`](../../src/copy.rs) define the training path. The latter is the actual symbol for the operation sometimes called `copy_ce_loss_chunked`. [`PointerKvState::mixture`](../../src/kv_cache.rs) defines incremental inference. [`mixture_rows`](../../src/generate.rs) is a second, uncached inference path. The optional module is `V5CopyParams`, called `V5_BilinearCopyVerify` in research reports. These names matter when comparing checkpoints or changing the head.

#### 1.1. The source is the successor

Suppress the batch index. Row $q$ has observed $x_0,\ldots,x_q$ and predicts $y_q$, normally $x_{q+1}$. Let $b_q$ be the most recent BOS position or the physical window start if there is no BOS. Let $p_i(s)$ be the token $i$ positions before $s$ within its document, or $\bot$ when unavailable. The sentinel $\bot$ is the input vocabulary size. It is distinct from BOS. [`DocumentLayout::build`](../../src/layers.rs) resets relative position on **every** BOS, including consecutive ones.

For valid input IDs, the legal source set and its size are

$$
\mathcal L_q=\{s:b_q\le s\le q,\ x_q\ne\mathrm{BOS},\quad
x_s\notin\{\mathrm{BOS},\bot\},\ p_1(s)\ne\bot\},
\qquad n_q=|\mathcal L_q|.
$$

The first physical column has no predecessor, even in a window that starts mid-document. The token immediately after BOS can be copied. The key for that token comes from BOS. The diagonal $s=q$ is legal when the other conditions hold. It represents repeating an observed token. No source can expose $x_{q+1}$.

For head $m\in\{0,1\}$, write $R(z)=z/\sqrt{\operatorname{mean}(z^2)+10^{-5}}$. The final normalized trunk state $h$ drives three bias-free $d\to64$ projections, each split into two blocks of 32. In column-vector notation,

$$
Q_{qm}=w^Q_m\odot R(W^Q_m h_q),\quad
K_{sm}=w^K_m\odot R(W^K_m h_{s-1}),\quad
V_{sm}=W^V_m h_s.
$$

The key lags by one. The value and the emitted ID are unshifted. $V$ contributes evidence to the gate and head mixer. The pointer emits the actual ID $x_s$ by probability accumulation. There is no separate vocabulary projection of $V$ and no pointer-specific rotary transform.

On legal edges define three indicators

$$
a_{qs}=[x_q=p_1(s)] [p_1(s)\notin\{\mathrm{BOS},\bot\}],\quad
f_{qs}=a_{qs}[p_2(s)\ne\bot],\quad
b_{qs}=f_{qs}[p_1(q)=p_2(s)].
$$

Here $f$ confirms eligibility for Witness. It does **not** require the two-token match $b$. A BOS may serve as $p_2(s)$ in the equality. Invalid edges contribute zero. For $c=\mathrm{head\_ctrl}(h_q)$, let $r_m=2\tanh c_{1+m}$, $j_0=2\tanh c_3$, $j_1=2\tanh(\mathrm{self\_bias\_1})$. The initial alignment is

$$
\begin{aligned}
S^0_{qsm}&=\frac{\exp(\operatorname{clip}(\ell_m,\log 0.125,\log 4))}{\sqrt{32}}
 Q_{qm}^{\mathsf T}K_{sm}+\beta_{1m}a_{qs}+\beta_{2m}b_{qs}\\
&\quad+r_m\log(1+q-s)+j_m[s=q],\\
P^0_{qsm}&=\operatorname{softmax}_{s\in\mathcal L_q} S^0_{qsm}.
\end{aligned}
$$

The signed distance coefficient can favor old or recent sources. At initialization the lexical bonuses are $(1.5,2.0)$ for head zero and $(0.25,0.25)$ for head one. Given otherwise equal scores, a two-token match multiplies the odds by $e^{3.5}\approx33.1$ or $e^{0.5}\approx1.65$, respectively. Specialist behavior is encouraged by initialization and can change during training.

#### 1.2. Witness compares one diagonal predecessor with chance

With zero outside the legal domain, define

$$
\begin{aligned}
R_{qsm}&=f_{qs} n_{q-1} P^0_{q-1,s-1,m},\\
d_{qsm}&=f_{qs}\min\{3,\log(1+R_{qsm})-\log 2\},\\
L_{qm}&=\operatorname{clip}\left(\log\frac{1+\sum_s R_{qsm}}{1+\sum_s f_{qs}},-3,3\right),\\
S_{qsm}&=S^0_{qsm}+\mathrm{credit}_m d_{qsm},\qquad
\alpha_{qsm}=\operatorname{softmax}_{s\in\mathcal L_q} S_{qsm}.
\end{aligned}
$$

The code reads the preceding physical row's count before resetting it. The confirmation and legality masks make that value immaterial across BOS. A uniform predecessor gives $R=1$ on every confirmed edge, hence $d=L=0$. A very unlikely predecessor incurs at most $\log 2$ of negative local evidence before multiplication by credit. Positive evidence saturates at 3. Initial credit is $(0.6,0.2)$ and initial trust is $(0.35,0.15)$.

For example, in `BOS A B A` the last query can copy `B` from $s=2$. Its predecessor is the alignment from the earlier query `B` to the first `A` at $s-1=1$. If that predecessor had probability $0.9$ among two legal sources, $R=1.8$ and $d=\log(1.4)$. If it had probability $0.5$, the same literal match would earn zero extra credit. Both credit and lift differentiate through **raw** $P^0$. The corrected $\alpha$ never feeds the next Witness row. This is a one-step dependency even on a very long repeated phrase.

#### 1.3. Context verification, head selection and the outer gate

For nonempty rows define

$$
\begin{aligned}
C_m&=\sum_s\alpha_{qsm}V_{sm},&
A_m(v)&=\sum_{s:x_s=v}\alpha_{qsm},\\
u_m&=\operatorname{clip}(\max_s S_{qsm},-10^4,10^4),&
t_m&=\log\max(10^{-6},\max_s\alpha_{qsm}).
\end{aligned}
$$

The implementation shares the peak gradient uniformly among legal ties. The empty row has zero statistics, zero copy mass and a disabled gate. The optional V5 terms are diagonal bilinear forms with $\widehat C_m=R(C_m)$,

$$
\phi_m=\frac{(Q_{qm}\odot w^{\rm ver}_m)^\mathsf T\widehat C_m}{\sqrt{32}},
\qquad
\psi=\frac{(\widehat C_0\odot w^{\rm agr})^\mathsf T\widehat C_1}{\sqrt{32}}.
$$

Write $\Delta z=z_0-z_1$ and $\langle z\rangle_\pi=\pi_0z_0+\pi_1z_1$. Omitting $q$ on row statistics, the exact composition is

$$
\begin{aligned}
\pi_0&=\sigma\left(c_0+u_{\rm cmp}^{\mathsf T}[\Delta u,\Delta t,\Delta L]
+v^{\rm mix}_0\phi_0-v^{\rm mix}_1\phi_1\right),\quad \pi_1=1-\pi_0,\\
A(v)&=\langle A_m(v)\rangle_\pi,\\
g_{\rm pre}&=\mathrm{gate}([h_q,C_0,C_1,\langle u\rangle_\pi])
+\sum_m \pi_m(\mathrm{trust}_m L_m+v^{\rm gate}_m\phi_m)
+\sum_m w^{\rm sharp}_m t_m+v^{\rm agr}\psi .
\end{aligned}
$$

Set V5 contributions to zero when absent. When enabled, the two diagonal weight tensors start at one and all five mixing and gate coefficients start at $10^{-3}$. V5 can change the relative weight of the two channels and the decision to use them. It cannot retrieve a missing source. $\psi$ measures agreement of transformed contexts. Two heads can have a large $\psi$ while selecting different token IDs. The five V5 tensors contain $64+32+2+2+1=101$ scalars. The [Arena configuration](../../src/config.rs) offsets the whole V-Stack budget elsewhere. Adding these tensors to an arbitrary bare head costs 101 parameters.

#### 1.4. What a large copy gain means

Let $p$ be the tied base distribution, $\lambda$ the enabled copy weight and $M=(1-\lambda)p+\lambda A$. The improvement in bits for one target is

$$
G_y=\log_2(M_y/p_y)=\log_2\left(1+\lambda(A_y/p_y-1)\right).
$$

At $p_y=10^{-4}, A_y=0.5, \lambda=0.2$, the gain is about 9.97 bits. At $A_y=0$ the same gate costs 0.322 bits, independent of how surprising the target is. Repeated rare names on Wikipedia and file-local symbols in code offer exactly this asymmetry. The lagged key addresses an earlier use, repeated IDs accumulate mass, Witness checks continuity, and the gate limits false copies on first mentions. Boilerplate, repeated delimiters and superseded facts can reverse the advantage. Copy gain should therefore be reported by eligibility, distance and conflict between continuations.

| Historical comparison | Published observations in BPB | What the comparison identifies |
|---|---|---|
| [Frozen Kora-150M, 50 WikiText-103 documents](https://github.com/SizRex/kora/blob/93fcfe0/docs/KORA_V2_FRONTIER_COUNCIL.md) | Base 1.06822, guarded mixture 1.03309 | Reliance on an earlier CopyDoc at fixed weights |
| [Wave 11 V25 natural pass, code](https://github.com/SizRex/kora/blob/93fcfe0/docs/kora_v27_wave11_opus_ideas.md) | Base 0.81210, mixture 0.72501 | A large same-checkpoint code gain, with 47.6% induction tokens |
| [Wave 14 V5 versus V27, two seeds](https://github.com/SizRex/kora/blob/93fcfe0/docs/kora_v30_wave14_final_report.md) | Candidate minus control, Mix -0.001569, code -0.001481, OOD Wiki +0.001916 | Incremental verification helped Mix while Wiki regressed |

These are different models and protocols. They motivate the design without estimating a new Burn checkpoint's OOD gain. In particular, comparing two trained stacks does not isolate a pointer ablation. The closest conceptual precedents are the [pointer-sentinel mixture](https://arxiv.org/abs/1609.07843), [prefix matching in induction heads](https://www.transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) and [nearest-neighbor language modeling](https://arxiv.org/abs/1911.00172). Kora's index is confined to the current document.

### 2. Competition between the two losses

Let $z=E_{\rm out}h_q$, $Z=\log\sum_i e^{z_i}$, $p_i=e^{z_i-Z}$ and $\operatorname{sg}$ denote stop-gradient. ConfidenceGuard uses a detached peak log probability

$$
F_p=\frac{\operatorname{clip}(\operatorname{sg}(\max_i z_i-Z),-12,0)+3}{3},\quad
g=g_{\rm pre}+w_{\rm conf}F_p,\qquad \lambda=e_q\sigma(g).
$$

Here $e_q$ is the presence bit times a Bernoulli keep bit during pointer dropout. There is no inverse keep scaling. $F_p\in[-3,1]$ crosses zero at $p_{\max}=e^{-3}$. With the initial $w_{\rm conf}=-0.35$, the guard adds between $-0.35$ and $+1.05$ to the logit. The gate bias starts at $-2$. Holding all other inputs at zero gives copy weights from about 0.087 to 0.279. The learned coefficient can change sign. The base distribution cannot alter its logits through the detached feature to manipulate this decision.

For valid rows the Copy-CE contribution is

$$
\mathcal J_q=-\log M_y-a\log p_y+\zeta Z^2,\qquad M_y=(1-\lambda)p_y+\lambda A_y .
$$

[`forward_loss`](../../src/model.rs) averages over valid targets, applies the anchor only with a pointer, disables the z penalty in evaluation, and adds trunk regularization separately. Ignored labels, input-only BOS labels and out-of-range indices do not contribute. The returned `mix_nll` and `base_nll` metrics are detached after the training scalar is assembled. The loss is additive, without a division by $1+a$.

| Path | Anchor $a$ | Other terms |
|---|---:|---|
| [Arena25M and flagship presets](../../src/config.rs), [scheduled regularizers](../../src/optim_kora.rs) | $0.01+0.07\,r_{\rm rem}$ | Initial $r_{\rm rem}=1$, cooldown after 80% in the standard schedule, pointer dropout $0.10\,r_{\rm rem}$, training $\zeta=10^{-4}$ |
| [Stage 3 assistant-only SFT](../../src/posttrain_cli.rs) via [`sft_mixture_ce_loss`](../../src/posttrain.rs) | **0.12** | Pointer dropout off, $\zeta=0$ |
| [Four-domain evaluation](../../src/eval.rs) | Neither term added to BPB | Separate raw mixture and base log probabilities over identical bytes |

Define the posterior copy responsibility $\rho=\lambda A_y/M_y$ and base responsibility $1-\rho=(1-\lambda)p_y/M_y$. On enabled rows away from numerical floors, differentiation gives

$$
\begin{aligned}
\partial_g\mathcal J_q&=\lambda-\rho,\qquad
\partial_{w_{\rm conf}}\mathcal J_q=(\lambda-\rho)F_p,\\
\left.\partial_{z_i}\mathcal J_q\right|_{A,g}
&=(1-\rho+a)(p_i-[i=y])+2\zeta Zp_i,\\
\left.\partial_{\log A_y}\mathcal J_q\right|_{p,g}&=-\rho,\\
\left.\partial_{S_{qsm}}\mathcal J_q\right|_{\pi,g,\ {\rm direct}}
&=-\frac{\lambda\pi_m}{M_y}\alpha_{qsm}([x_s=y]-A_m(y)).
\end{aligned}
$$

The last line is the direct target-mass path. The full backward also carries changes in $\pi$, contexts, peaks, sharpness, V5, trust and both Witness paths into the previous raw row. For example, differentiating the head-mix logit at fixed $g$ gives $-\lambda\pi_0\pi_1(A_0(y)-A_1(y))/M_y$. Shared hidden states and tied embeddings receive the sum of all applicable paths. The two base CE gradients are collinear at the output logits. Competition arises from responsibility reducing the direct LM update and from other paths into shared parameters.

The previous row receives a particularly useful diagnostic gradient. Fix one head, write $\bar S_s$ and $\bar L$ for the incoming adjoints of corrected score and lift, and let $P_j=P^0_{q-1,j,m}$. Away from clipping boundaries let $c_s$ and $l$ indicate that local evidence and lift respectively are unsaturated. The extra adjoint at $j=s-1$ and its raw-logit contribution are

$$
\begin{aligned}
v_{s-1}&=n_{q-1}f_{qs}\left(
 \frac{c_s\,\mathrm{credit}_m\,\bar S_s}{1+R_{qsm}}+
 \frac{l\,\bar L}{1+\sum_i R_{qim}}\right),\\
\Delta\bar S^0_{q-1,j,m}&=P_j\left(v_j-\sum_i P_i v_i\right).
\end{aligned}
$$

Set unmatched $v_j$ to zero. The normalizer still couples every legal previous position. Saving only the probabilities at hits and detaching the previous log normalizer would drop the second term.

At $a=0.12$ and $\rho=0.99$ the base coefficient is 0.13. On a disabled row it is 1.12 with zero gate gradient. On an enabled miss $A_y=0$, the extra loss is $-\log(1-\lambda)$, the gate gradient is $\lambda$, and there is no alignment gradient through the absent target. The code explicitly selects this branch. For $0<A_y<10^{-30}$ the training log uses the floor and its local mass gradient vanishes below it. A stable log-add-exp with a detached shift splits equal branch contributions equally. These details matter when comparing sparse and dense gradients.

### 3. Where quadratic cost actually occurs

Training constructs dense causal and lexical features, the target-match mask, the raw normalization, the shifted Witness alignment and the corrected attention. The Rust loop visits the two heads separately. The logical shape $[B,2,T,T]$ is a unit of work and storage accounting, even when the two planes have different lifetimes. One such FP32 object costs $8BT^2$ bytes. A score object and a raw probability object together cost twice that amount if both are retained. The [layout](../../src/layers.rs) alone also constructs a $[B,1,T,T]$ FP32 bias. Chunking the tied head controls a separate $[\mathrm{chunk},V]$ allocation.

All tables use $B=1$, $1\mathrm{K}=1024$ tokens, $1\mathrm{MiB}=2^{20}$ bytes and a single long document. The dense columns count full physical planes, including masked entries. They are analytical object sizes, not a simultaneous peak estimate.

| Context | Dense score elements, two heads | One FP32 score object, MiB | Scores plus raw Witness probabilities, MiB | Layout bias, MiB | Current cached K/V and previous raw row, MiB |
|---:|---:|---:|---:|---:|---:|
| 1K | 2,097,152 | 8 | 16 | 4 | 0.508 |
| 4K | 33,554,432 | 128 | 256 | 64 | 2.031 |
| 32K | 2,147,483,648 | 8,192 | 16,384 | 4,096 | 16.250 |
| 128K | 34,359,738,368 | 131,072 | 262,144 | 65,536 | 65.000 |

At 4K, the two illustrated planes alone become 4 GiB at batch 16. At 32K, a flattened two-head index already needs more than a signed 32-bit element count. Tiling the dense reference can save memory by recomputing probabilities from row log normalizers, following the general [FlashAttention approach](https://arxiv.org/abs/2205.14135). It still scores every pair. A causal triangular implementation saves roughly a factor of two on one long document.

**Cached inference has a different bottleneck.** [`PointerKvState`](../../src/kv_cache.rs) keeps lagged keys, unshifted values, one pending unshifted key, the previous raw row and a legal count. [`AmpLinear`](../../src/layers.rs) returns FP32 even with reduced-precision matmul operands. Persistent K/V and `prev_p0` therefore use $(2\cdot64+2)4T=520T$ bytes before constant state, temporary features and concatenation. An ordinary decode step scores one row over the document. For a suffix of length $c$, the existing pointer appends $c$ projections but scores only $\min(c,2)$ queries. The last query needs only the penultimate raw row. An entire cold prompt can therefore be much cheaper for this pointer than training on every prompt position. Concatenating growing histories can add linear traffic on each append.

This distinction changes the deployment decision. A one-shot prefill serving only the last token need not benefit from building an index. Repeated decoding and all-row likelihood evaluation are the intended workloads. On live-document eviction [`append_window`](../../src/kv_cache.rs) requires a fresh prefill because surviving trunk states change. The following incremental bounds assume growth within the retained context or a document reset. They exclude that rebuild.

### 4. Proposal A · Hybrid CopyDoc with bounded neural retrieval

#### 4.1. A precise meaning of exact lexical copying

A fixed list of $W+K$ positions cannot represent arbitrary dense copy distributions. Consider a remote region with $K+1$ occurrences of the same prefix followed by different IDs, none represented locally. If only $K$ remote positions survive, one continuation is absent. Increasing the number of representatives by four simply moves the counterexample to $K+5$. Even retaining one occurrence of every ID would discard potentially different logits and values of duplicates. Conversely, enumerating every match in a document of identical tokens takes $\sum_q \Theta(q)=\Theta(T^2)$ visits.

The design provides three independently checkable guarantees.

1. For the indexed orders, every legal matching occurrence appears in a lossless posting list and contributes exactly one integer count. Equality is on IDs, never on a fingerprint alone.
2. Every ID that a dense legal pointer could emit has positive lexical probability on an enabled nonempty row. Its count-based probability can be evaluated without enumerating postings.
3. No query can retrieve an occurrence from another document, the future, or an uncommitted branch.

The neural posterior, the highest-scoring position, and the most probable continuation can all change. The guarantee is **100% lexical support and exact indexed counts**. A request for identical content-weighted dense probabilities would require a separate exact implementation or further structure on the scores.

#### 4.2. Exact inverted index and count distribution

Choose the fixed orders $\mathcal N=\{0,1,2,4,8\}$. For a source $s$, the key $k_n(s)=x_{s-n:s}$ uses a half-open interval. Its continuation is $x_s$. The query key $u_n(q)=x_{q-n+1:q+1}$ ends at the observed token. Positive-order keys must fit within the current document and contain no BOS or missing IDs. The empty key at order zero covers **every** legal source, including the first token after BOS. These index rules leave the original score predicates in Section 1 unchanged.

Insert source $s=q$ before lookup whenever it is legal. No entry for the still unknown successor of $x_q$ exists. Define the posting lists and counts

$$
\begin{aligned}
J_{n,q}(v)&=\{s\in\mathcal L_q:k_n(s)=u_n(q),\ x_s=v,\ \text{both keys valid}\},\\
C_{n,q}(v)&=|J_{n,q}(v)|,\quad N_{n,q}=\sum_v C_{n,q}(v),\qquad
\mathcal I_q=\{n:N_{n,q}>0\},\\
D_q(v)&=\sum_{n\in\mathcal I_q}
\frac{w_n}{\sum_{j\in\mathcal I_q}w_j}\frac{C_{n,q}(v)}{N_{n,q}},
\quad (w_0,w_1,w_2,w_4,w_8)=(1,2,4,8,16).
\end{aligned}
$$

The weights are a proposed first experiment. Every constituent is normalized, even when its matching positions overlap those of another order. Order zero implies $D_q(v)\ge C_{0,q}(v)/(31n_q)$ for $n_q>0$. This proof covers conflicting continuations and arbitrary key repetition. A longest-match-only fallback would lose that bound. The broader idea of using exact continuation counts is related to [Infini-gram](https://arxiv.org/abs/2401.17377). Here the data structure must accept causal online inserts and cheap resets.

For example, consider the prefix `BOS A U A V A`. The order-one posting lists for `A` end at positions 2 and 4, with one vote each for `U` and `V`. The last `A` is already a source under the empty key but has no observed successor. Orders two and above have no matching continuation. Thus $D(A)=1/5$ and $D(U)=D(V)=2/5$. Appending `BOS BOS A` makes the active order-zero histogram a single vote for `A`. Neither old alternative survives. A physical window beginning with `A` alone would instead have no legal source.

**A bounded implementation.** Use five separate compressed binary radix trees over the concatenation of the $n$ context IDs and one successor ID. Store each ID in 16 bits for both current vocabularies, in fixed bit order. The sentinel never enters the tree. Each distinct joint key has one leaf containing its count and newest position, two 32-bit fields. Each occurrence stores one 32-bit link to the previous occurrence of that joint key. An internal node holds two tagged child indices, its newest descendant position, and a packed split-bit index and subtree count. The latter fit in 8 and 18 bits at the stated limits. The node occupies 16 bytes. Reconstruct the full key from a representative position in the retained ID array.

For lookup, descend until the split bit is outside the prefix, or until a leaf is reached. Compare the entire requested prefix with a representative to check skipped bits. The subtree count is $N_{n,q}$ and its newest position is a bounded-cost lexical representative. A further exact lookup including $v$ gives $C_{n,q}(v)$. To insert a new key, find the first differing bit against the reached leaf, splice one branch at that split, and update counts and newest positions on the affected path. Duplicate insertion updates the leaf and its posting link. Split indices strictly increase down a path of at most $16(n+1)\le144$ bits. No scan depends on the number of hits. These are worst-case operation bounds for the stated fixed widths. Branching and pointer traffic are plausible latency risks.

At most $T$ leaves, $T-1$ internal nodes and $T$ links per order require at most $5(8+16+4)T=140T$ bytes. Use fixed pools, tagged indices and implicit key storage. A heap object per node would invalidate this budget. Clearing the five roots and resetting allocation cursors on BOS makes old records unreachable.

#### 4.3. Bounded semantic search and a shared support

Use $W=256$ and $K=32$. The local set is $\mathcal W_q=\{s\in\mathcal L_q:0\le q-s<W\}$. At query $q$ move source $q-W$ into the remote search structure if it is legal. A remote bucket therefore cannot fill up with local sources.

For each of the two heads use the signs of 12 fixed coordinates of the normalized, weighted key as a 12-bit address. Use the same coordinates of the query. A simple initial choice is coordinates 0 through 11. Probe the query address and three single-bit neighbors obtained by flipping the coordinates of smallest absolute query value, breaking ties by coordinate. Each of the 4,096 buckets per head retains the eight newest remote positions in a ring. At most $2\cdot4\cdot8=64$ positions are examined. Rank the deduplicated union by

$$
s\mapsto \max_{m\in\{0,1\}}
\frac{\exp(\operatorname{clip}(\ell_m,\log 0.125,\log 4))}{\sqrt{32}}Q_{qm}^{\mathsf T}K_{sm}.
$$

Break score ties by newer position and take at most 32 distinct positions $\mathcal H_q$. This is exact top-$K$ **within a bounded probe set**, with approximate global recall. Both collapsed signs and hot buckets are failure modes. A full query-by-key product followed by top-$K$ would reintroduce quadratic work. Record bucket occupancy, hit rate and dense attention mass missed. No learned routing matrix is required.

Take the newest matching position for each available positive order as $\mathcal X_q$, then form

$$
\mathcal S_q=\operatorname{unique}(\mathcal W_q\cup\mathcal H_q\cup\mathcal X_q)
\subseteq\mathcal L_q,\qquad |\mathcal S_q|\le U=256+32+4=292.
$$

Local positions are implicit offsets. Sorting the at most 36 remote IDs and merging them with local positions gives deterministic source order. The four lexical positions are charged explicitly. A strict 288-slot variant must reserve four of the 32 remote slots for them or omit the representatives. The count branch remains exact in either case.

Evaluate Section 1 over $\mathcal S_q$ with two substitutions. Use $|\mathcal S_{q-1}|$ for the previous count, and replace $f_{qs}$ in the Witness ratio, local term and lift denominator by

$$
I_{qs}=f_{qs}[s-1\in\mathcal S_{q-1}][b_q=b_{q-1}].
$$

For the first row set $I=0$. Preserve the original lexical bonuses. If a predecessor was pruned, its alignment is unobserved, so it receives neutral evidence. Using the full document length here would make uniform sparse attention appear increasingly confident as the document grows. Sorted rows allow the diagonal join in $O(U)$ by merging the previous list shifted by one with the current list. Denote the resulting neural distribution by $A^{S}_q$.

#### 4.4. Combining the channels and accounting for output work

The first parameter-free arm sets $\gamma=1/8$ and uses

$$
A^{A}_q(v)=(1-\gamma)A^{S}_q(v)+\gamma D_q(v),\qquad
M^{A}_q(v)=(1-\lambda)p(v)+\lambda A^{A}_q(v).
$$

On an empty row set the copy terms and $\lambda$ to zero. A legal ID has $A^A_q(v)\ge\gamma/(31n_q)$. A position repeated across orders affects the count experts according to their normalized weights and appears only once in the neural softmax. For fixed $p,\lambda,A^S$, adding the lexical branch can worsen a single target by at most $-\log_2(1-\gamma)\approx0.193$ bits relative to the sparse neural mixture. This bound follows from $M^A_y\ge(1-\gamma)M^S_y$ and says nothing about dense pruning error. The neural mass gradient is multiplied by its within-copy responsibility $(1-\gamma)A^S_y/A^A_y$. Report this quantity to detect lexical counts starving the learned path.

During teacher forcing, only $D_q(y_q)$ is required. The label enters solely as the final joint-key lookup and target-mass reduction. In particular it cannot influence routing, gate statistics or source selection. At temperature one without filtering, sample the generative branch, then the order and a successor by descending subtree counts. For a full vocabulary law, enumerate the **distinct leaves** below each matched prefix and add their weighted counts by ID. There are at most $5V$ such leaves on a row. This is needed for general filtering, temperature transforms, KL and some verification policies. Materializing all matching **occurrences** would be gratuitous.

| Operation | Per query, fixed widths | All $T$ rows |
|---|---|---|
| Five exact inserts and prefix or target lookups | $O(\sum_{n\in\mathcal N}16(n+1))$ with constant passes | $O(T)$ |
| Probe, rank and merge | At most 64 probes of stored vectors, bounded selection and merge | $O(T(W+K))$ for the specified fixed candidate budget |
| Two 32-wide scores, Witness, context and target reduction | $O(2\cdot32\cdot U)$ | $O(T(W+K))$ at fixed head width and orders |
| Full output distribution, when requested | Additional $O(V+\sum_n d_{n,q})$ for $d_{n,q}$ distinct continuations | Additional $O(TV)$ for fixed order count |
| Existing tied vocabulary projection | $O(dV)$ | $O(TdV)$ outside retrieval |

For a family of larger $K$, use proportional probe capacity, linear selection and bounded-width integer radix passes for deduplication and ordering. The $O(T(W+K))$ claim concerns retrieval and target scoring. It assumes preallocated arrays with indexed appends, fixed order and token widths, bounded probes, and no sliding rebuild. It excludes unrelated trunk work.

#### 4.5. Causal construction and memory

Process each stream in increasing row order. Reset document-local roots, previous key, Witness, phrase state and semantic bucket generation on BOS **before** processing that row. A bucket generation mismatch means empty. Do not clear thousands of buckets for each BOS. Keep separate generations per batch lane. Require an explicit reset on epoch wrap. Within a new document the first key is saved for the next source, with no posting for the first position. On later rows append lagged K and current V, insert the observed continuation, age the remote bucket, retrieve, normalize and save the raw sparse row. During batched prefill, a bucket ring built from the whole document and filtered by position could already have evicted a valid past hit. It violates prefix equivalence. Use causal construction or a versioned prefix view.

**Isolation argument.** At the first row, all reachable structures are empty. Each update adds only an observed same-document source or a previously eligible position aging out of the window. All lookup keys end no later than $q$. The diagonal join reads only the immediately preceding row of this document. Induction therefore gives the same candidate sets and counts for every prefix regardless of future tokens or earlier documents. For a whole-model invariance claim the trunk must independently satisfy its document mask, with fixed model and load state. On eviction inside the live document rebuild from the retained window, including all lagged keys and counts.

| Context | Sparse final score elements, upper bound | One materialized FP32 sparse score array, MiB | Packed pointer K/V, MiB | Index, IDs, starts and distances, MiB | A streamed total, MiB |
|---:|---:|---:|---:|---:|---:|
| 1K | 598,016 | 2.281 | 0.250 | 0.148 | 4.398 |
| 4K | 2,392,064 | 9.125 | 1 | 0.594 | 5.594 |
| 32K | 19,136,512 | 73 | 8 | 4.750 | 16.750 |
| 128K | 76,546,048 | 292 | 32 | 19.000 | **55.000** |

The score column counts $2TU$ final logits. The bounded semantic probe can require up to 128 extra head dot products per row before reuse. The materialized column is a warning about retaining all rows. It is absent from the streamed total. The proposed allocation is

$$
M_A(T)=\underbrace{256T}_{\rm BF16\ K,V}
+\underbrace{140T}_{\rm five\ indexes}
+\underbrace{12T}_{\rm u32\ IDs,\ starts,\ FP32\ log\ distances}
+4\cdot2^{20}\quad\text{bytes}.
$$

The fixed 4 MiB allowance is divided into four 1 MiB regions, each for a single stream. One holds FP32 copy parameters, including V5 even at $d=768$. One holds semantic rings and controls, with $2\cdot4096(8\cdot4+8)=327{,}680$ bytes for IDs, cursor and epoch. One holds row scratch, including pending key, current and previous sparse rows, reductions and temporary gathers. For example, expanding current K/V to FP32 takes $292\cdot128\cdot4=149{,}504$ bytes. One holds row-level vocabulary buffers, enough for eight FP32 vectors at 32,768 IDs. Reuse these regions between rows. There is no full-history repacking or second copy of the cache.

This is a storage design for inference with BF16 **stored** keys and values, FP32 reductions and an online allocator with bounded pools. Current AMP does not implement that cache format. Keeping FP32 K/V raises the A total to 87 MiB at 128K. Rounding can affect selection and needs a separate precision control. Training with autodiff, allocator reservations, runtime workspaces, model-wide KV, the dense layout, trunk states and a second speculative cache are outside the bound. Even ideal BF16 Arena trunk KV alone is $12\cdot2\cdot2\cdot64\cdot2T=6144T$ bytes, or **768 MiB** at 128K.

### 5. Proposal B · Recursive Witness and PhraseCopy

#### 5.1. A causal Markov state per active alignment

The existing Witness already tests one transition. A longer streak should add evidence only when **every** intervening transition was supported. Merely summing adjacent raw scores would let one strong predecessor survive a broken phrase. Keep Section 4's sparse $I_{qs}$, $R_{qsm}$, $d_{qsm}$ and $L_{qm}$. Write $R=0$ when $I=0$. Define a soft continuation factor, a streak counter shared by both heads and a scalar state for each head,

$$
\begin{aligned}
u_{qsm}^{+}&=I_{qs}\max\left(0,\frac{R_{qsm}-1}{R_{qsm}+1}\right),\\
k_{qs}&=I_{qs}\min(N,1+k_{q-1,s-1}),\\
F_{qsm}&=u^+_{qsm}\left(1+\delta F_{q-1,s-1,m}\right),\quad 0\le\delta<1,\\
B_{qsm}&=(1-\delta)(F_{qsm}-u^+_{qsm}),\\
S^{B}_{qsm}&=S^0_{qsm}+\mathrm{credit}_m(d_{qsm}+\kappa B_{qsm}).
\end{aligned}
$$

Initialize missing state to zero. Set $N=8$, $\delta=0.75$ and $\kappa=1$ for the first active arm. Retain the original lift in the gate to isolate the effect of longer alignment credit. Setting $\kappa=0$ or $\delta=0$ recovers Proposal A's one-step scores. The counter tracks exact consecutive confirmed matches up to saturation. The soft state resets on missing support, mismatch or evidence at or below chance. Negative one-step penalties remain available through $d$. $u^+$ is a bounded score, not a calibrated probability.

Along an active diagonal the recurrence expands to

$$
F_{qsm}=\sum_{j\ge1}\delta^{j-1}
\prod_{i=0}^{j-1}u^+_{q-i,s-i,m},\qquad
0\le F\le\frac{1}{1-\delta},\qquad 0\le B\le\delta.
$$

The term with $j=1$ cancels in $B$. Two, three and longer supported matches contribute progressively smaller terms. With $\delta=0.75$ and three consecutive $u^+=0.8$, $F$ evolves as $0.8,1.28,1.568$, and $B$ as $0,0.12,0.192$. A mismatch immediately returns both to zero. A sequence of uniform alignments adds no bonus, even when every literal token repeats.

The finite counter and the soft history serve different purposes. The scalar exponentially weighted history includes all earlier uninterrupted matches. Removing every term beyond a hard horizon $N$ would require access to old factors or recomputation. The normalized tail after $N$ terms is bounded by $\delta^N$. One scalar cannot return an independent vector of all historical match confidences. This design gives $O(1)$ extra state **per active edge**, independent of $N$, and $O(U)$ rolling state for the stream.

#### 5.2. Forward, backward and cache consequences

Store two sorted rows of position IDs, two raw probabilities per position, two $F$ values and a saturating counter. The diagonal join reads position $s-1$, never the preceding **slot**. Write current state only after the previous row has been read. $S^B$ changes corrected attention, never the raw $P^0$ used to compute $R$. Holding the discrete support fixed, the recurrent derivative is $\delta u^+\le\delta$, and $\partial F/\partial u^+=1+\delta F_{\rm prev}$. Differentiation must also propagate through the raw softmax and shared normalizer at every contributing predecessor. The contraction bound applies to the recurrent edge alone.

Each update is affine in the incoming $F$. For coefficients $(a,b)=(\delta u^+,u^+)$, composing consecutive updates gives $(a_2a_1,b_2+a_2b_1)$. A segmented scan on diagonals is possible once raw probabilities and candidate IDs are available. Boundaries or absent predecessors insert a zero map. For a memory-first implementation, checkpoint rolling states every $J$ queries and replay a block's raw rows and selections in backward. If IDs are retained for all rows, this still costs $O(TU)$ IDs. If recomputed, the causal index must be reproducible from snapshots or an undo log. Merely detaching every block would truncate the objective. Report that variant separately.

**Prefill is the critical regression risk.** The current cached pointer can skip all but two score rows on a long suffix. An exact recursive state requires advancing through every appended row, including intermediate rows of `prefill_or_continue`. A cold prompt therefore costs $O(TU)$ pointer scoring even if only its final distribution is returned. A cold-start approximation using only the last $J$ rows can be studied separately with the tail bound above on the normalized recurrence, conditional on identical raw rows and candidate sets. It cannot be labeled full-history parity.

#### 5.3. PhraseCopy uses the pending-token posterior

Consider a committed cache through $q$. The target sampler already selected pending token $u=x_{q+1}$, but the trunk has not consumed it. Save the corrected position weights **before** the vocabulary scatter. With $\bar\alpha_s=\sum_m\pi_m\alpha^B_{qsm}$ and $M$ the unfiltered target mixture including the lexical branch, compute

$$
\omega_s=\frac{\lambda(1-\gamma)\bar\alpha_s[x_s=u]}{M(u)}.
$$

For $M(u)>0$ these are posterior probabilities of individual neural copy positions under the model. Their sum is at most one. The remaining probability belongs to the base and lexical branches. Renormalizing over positions immediately would discard precisely the uncertainty needed to abstain. If $M(u)=0$ or the pending ID is a stop or reserved control token, do not draft. Filtering that changes the sampled law must be tracked separately from this model-based confidence.

For each matched $s$, allow a span of at most $H_s=\min(8,q-s)$ tokens, shortened before any disallowed ID. The candidate continuation is $x_{s+1:s+1+H_s}$. It ends no later than $q$, so a diagonal self-copy has length zero. Neither training labels nor an uncommitted suffix may serve as a source. The draft begins at **$q+2$**, since $u$ is already known.

A concrete parameter-free span head scores prefix $v_{1:j}$ by

$$
\begin{aligned}
e_s&=\tfrac12\left(1+(1-\delta)\sum_m\pi_m F_{qsm}\right),\\
P_j(v_{1:j})&=\sum_{s:H_s\ge j}\omega_s e_s
 [x_{s+1:s+j+1}=v_{1:j}].
\end{aligned}
$$

This score lies in $[0,1]$ and is nonincreasing down a fixed prefix. It measures weighted source support. It is not the probability of target acceptance. Construct a tiny prefix tree by accumulating identical continuations, choose the largest child at each step with ties by token ID, and stop at the first child below a prespecified threshold, initially 0.25. An equivalent single-path implementation scans only surviving positions at each depth and sums by token using a small touched-ID list. It requires $O(UH)$ work for $H\le8$ and no new projection. The phrase ablation replaces $e_s$ by one to distinguish streak evidence from source aggregation.

For `BOS red fox jumps high red` with pending `fox`, the earlier `fox` can propose `jumps high red`. The next source ID beyond that would be outside the committed prefix. An alternative earlier `fox sleeps` splits support at the first draft token. The threshold may then reject both even when the pointer was confident about `fox` itself.

#### 5.4. Integration with KoraFlash and target verification

[Existing KoraFlash](../../src/posttrain.rs) consumes five detached pre-route RMS taps, up to 256 strictly preceding history positions and the embedding of the pending token. Its two-row island emits **one** proposal distribution. The stored `hint_gate` and `survival` are unused in the present Stage 2 loss. Keep them untouched for this arm. The [CLI](../../src/posttrain_cli.rs) requires five taps. Arena25M has four at layers 0, 3, 6 and 9. Use the parameter-free span proposer alone on Arena, then evaluate the combination on a compatible five-tap mini or flagship configuration. A learned four-tap adapter would be a different experiment.

One integration is a single chain. If the chosen span is $v_{1:D}$, let $Q_F$ be the one-step Flash proposal. Use $Q_1=(1-\eta)Q_F+\eta\,\mathbf 1_{v_1}$ with point mass $\mathbf 1_{v_1}$ and $\eta=\min(0.9,P_1(v_1))$. Stop the phrase if the first sampled proposal differs from $v_1$. On a matching prefix take $Q_j$ to be a point mass at $v_j$ for $j>1$. In the Flash-free arm use point masses throughout. If no phrase qualifies, fall back to Flash alone where available or ordinary target sampling. The retrieval precedent is [REST](https://aclanthology.org/2024.naacl-long.88/).

For greedy decoding, commit only the matching prefix of target argmax decisions, then emit the target correction. For sampling, use the actual normalized proposal law and target law $P_j^\star$ after all relevant constraints at that prefix. As in [Leviathan, Kalman and Matias](https://proceedings.mlr.press/v202/leviathan23a.html), accept $v\sim Q_j$ with probability

$$
\min(1,P_j^\star(v)/Q_j(v)).
$$

On rejection draw from $(P_j^\star-Q_j)_+/\sum_i(P_j^\star(i)-Q_j(i))_+$ and discard the remaining speculative suffix. With a deterministic draft this reduces to accepting with target probability and sampling the other IDs on rejection. Equal laws never reject. After full acceptance use the bonus target row when allowed. Enforce stop and length rules after each committed token. This preserves the chosen target distribution in exact arithmetic. It provides no guarantee of seed-for-seed equality or faster execution.

The verifier must score each prefix with its own causal index version, trunk KV, raw Witness and $F$ state. Allow tentative prefix updates in a branch-local overlay. Publish only accepted history and the consumed pending token. A rejected token, rejected BOS, or rejected ring overwrite must leave no trace. Begin with a serial oracle and move to reversible logs or a shadow suffix only after verifying rollback. Prevent crossing a live-window rebuild mid-proposal by shortening the draft. A verifier that reserves a full second cache is outside the memory plan.

### 6. Proposal C · Calibrated odds and gradient separation

#### 6.1. The event that the gate estimates

Introduce a latent choice $Z_c\in\{0,1\}$ with emissions $p$ and $A$ for the base and copy experts. On a row with available sources, split observable context into prior features $h'$ and evidence $f$. Bayes' rule gives

$$
\operatorname{logit}P(Z_c=1\mid h',f)=
\operatorname{logit}P(Z_c=1\mid h')
+\log\frac{p(f\mid Z_c=1,h')}{p(f\mid Z_c=0,h')}.
$$

This is a motivation for a **joint** learned log-odds model. Entropy, sharpness and V5 agreement are correlated functions of the same network. Multiplying three marginal likelihood ratios would count related evidence more than once. The gate is a prior before observing the target. After observing $y$ the posterior is $\rho=\sigma(g+\log A_y-\log p_y)$ for positive mass and zero on a miss. A repeated target is not a ground-truth label for $Z_c$. If $A=p$, no likelihood can identify a unique gate.

#### 6.2. Three features without adding parameters

Keep the detached peak feature and V5 terms. Let $V$ denote the output vocabulary size and $n=|\mathcal S_q|$. With $t_m$ the neural log sharpness, compute

$$
\begin{aligned}
H_p&=-\sum_i p_i\log p_i=Z-\sum_i p_i z_i,\\
E&=2H_p/\log V-1,\\
J&=\begin{cases}
\sum_m\pi_m(\log n+t_m)/\log n,& n>1,\\
0,& n\le1,
\end{cases}\\
X&=J\tanh(\psi/\sqrt{32}).
\end{aligned}
$$

Take $E=0$ for a degenerate one-ID vocabulary. A uniform alignment gives $J=0$ and a point alignment approaches one. A singleton has no competition, so it supplies no sharpness evidence. $X$ allows agreement to matter differently when retrieval is concentrated. Keep the unmodified $\phi_m$ and $\psi$ paths as main effects. Compute entropy by accumulating the shifted softmax numerator and its logit moment in FP32 alongside the existing log normalizer. Using $\tilde z_i=z_i-\max z$ gives $H_p=\log\sum_i e^{\tilde z_i}-\sum_i e^{\tilde z_i}\tilde z_i/\sum_i e^{\tilde z_i}$. This needs one extra reduction and no additional $[T,V]$ tensor.

Replace the last three hidden coordinates **only in the outer gate input** by $(E,J,X)$. All other layers still see all $d$ features. With $g_{\rm rest}$ denoting Section 1's pre-gate with these three input components set to zero,

$$
g_C=\frac{g_{\rm rest}+w_{\rm conf}F_p+\theta_E E+\theta_J J+\theta_X X}{\tau},
\qquad \lambda=e_q\sigma(g_C).
$$

The three $\theta$ values occupy the three released gate coefficients. Initialize them to zero in both the new arm and a matched ablation that drops these coordinates. For the primary arm set $\tau=1$. If temperature scaling is studied, fit $\tau>0$ only on a separate calibration partition with frozen experts by minimizing mixture NLL. Fold its reciprocal into the outer gate coefficients and bias, confidence, trust, sharpness and V5 outer weights. Leave the head mixer and alignment scores unchanged. Count this as a fitted calibration degree of freedom in reporting, even after folding. [Guo et al.](https://arxiv.org/abs/1706.04599) motivate temperature scaling for classifiers. Whether it helps this latent mixture is empirical.

Because $E$ becomes available during the tied-head reduction, return partial gate terms from the pointer. Complete the gate inside `chunked_copy_ce` and every policy path. During decoding compute $E$ from the normalized base log probabilities before mixing. Do not feed mixture entropy back into the same gate.

#### 6.3. Explicit stop-gradient boundaries

There are three separable interventions. Start with the first two and keep the third as a controlled ablation.

1. **Detach evidence.** Detach $F_p,E$ and outer-gate inputs $h,C_m,u_m,t_m,L_m,\pi_m,Q_m$ at their use by the gate. Evaluate the outer bilinear verification on detached query and context vectors with live $w^{\rm ver},w^{\rm agr}$. The verifier weights, outer gate, trust, sharpness and confidence remain trainable. Detaching $\psi$ after its contraction instead would orphan $w^{\rm agr}$.
2. **Preserve alignment learning.** Compute $A$ with the live head mixer, V5 verification, Witness and corrected softmax. The outer decision no longer rewards distorting an alignment solely to persuade the gate. The target-mass gradient still trains retrieval. Discrete index choices and count statistics carry no gradients. Keep the direct base path to trunk states and tied embeddings.
3. **Vary the pointer-to-trunk gradient.** Feed pointer projections $h_{\xi}=\operatorname{sg}(h)+\xi(h-\operatorname{sg}(h))$ with $\xi\in\{1,0.5,0\}$. Forward values are identical. At zero, pointer parameters learn from frozen input features and the trunk still receives the LM gradient. This can prevent useful co-adaptation, so the primary setting is one.

In the resulting computational graph, the gate-specific gradient is $(\lambda-\rho)\nabla g_C$ and the live alignment receives $-\rho\nabla\log A_y$ where $A_y>0$. Shared V5 weights receive both intended paths. The detached paths define a surrogate update. They do not change the forward probabilities for fixed weights.

#### 6.4. An adaptive anchor with a provable local floor

Let $a_0(t)$ be the scheduled baseline anchor and let $m_\star=0.25$ be a candidate minimum direct base-CE coefficient. On valid training rows with a pointer set

$$
a_q(t)=a_0(t)+\left[m_\star-\{1-\operatorname{sg}(\rho_q)+a_0(t)\}\right]_+ .
$$

Compute responsibilities from the same guarded log terms as the mixture, with zero on disabled or empty-target-mass rows. Use `mean(mix_nll + a_q * base_nll)` on the original validity mask. Previously the scalar anchor could be applied after reduction. An adaptive one cannot. The detached per-row coefficient guarantees

$$
1-\rho_q+a_q(t)=\max\{1-\rho_q+a_0(t),m_\star\}.
$$

At Stage 3's $a_0=0.12$ and $\rho=0.99$ the anchor becomes 0.24 and the direct coefficient rises from 0.13 to 0.25. At $\rho=0$ the anchor stays at 0.12. For Arena pretraining the same rule follows its own cooldown baseline. The floor is a statement about one CE derivative, independent of z-loss, regularization, optimizer normalization and interference through shared parameters. It cannot guarantee that base-only BPB improves or that copy gain rises. A same-mean control with a detached batch-average anchor distinguishes selective protection from simply increasing the total LM loss.

#### 6.5. Calibration and failure diagnostics

On a held-out split use aggregate mixture NLL first. Within bins of predicted $\lambda$, entropy, distance and domain, report the signed score residual $\operatorname{mean}(\lambda-\rho)$ and the observed log gain $\operatorname{mean}\log(M_y/p_y)$. The residual is the derivative with respect to a bin-specific additive gate bias. A positive residual suggests reducing that bin's gate. It is a model-dependent diagnostic. Also report reliability of the **observable** final top-token probability against correctness, Brier score, false-copy loss on absent targets, and stale-copy rate after corrections. Treat reliability of the latent selector separately from calibration of observable token probabilities.

| Extension on top of A | Extra work per scored row | Persistent or scratch allowance per stream | Training consideration |
|---|---|---|---|
| Recursive Witness | $O(2U)$ plus an ordered diagonal join | Two rolling rows, $O(U)$ | Full-gradient replay or a segmented scan |
| PhraseCopy | $O(UH)$ for $H\le8$ when drafting | Shared 128 KiB allowance with the recurrence | Draft-only, frozen target in the first experiment |
| Calibrated gate and adaptive anchor | $O(V)$ entropy moment, $O(1)$ gate and anchor statistics | 64 KiB for fused reductions and scalars | Per-row weighting before reduction |

| Context | A alone, MiB | A + B, MiB | A + C, MiB | A + B + C, MiB |
|---:|---:|---:|---:|---:|
| 1K | 4.398 | 4.523 | 4.461 | 4.586 |
| 4K | 5.594 | 5.719 | 5.656 | 5.781 |
| 32K | 16.750 | 16.875 | 16.813 | 16.938 |
| 128K | 55.000 | 55.125 | 55.063 | **55.188** |

The 128 KiB B reserve permits one 32-byte record per candidate in each of two rolling rows ($2U\cdot32=18{,}688$ bytes), plus a bounded span workspace. For example, $UH$ records of 24 bytes take 56,064 bytes. The C reserve permits a tiled entropy reduction reusing the existing vocabulary buffers. The table excludes KoraFlash weights, trunk verification workspaces and any extra speculative state outside these regions. The figures are proposed allocation ceilings for a custom streaming implementation.

### 7. A prioritized, iso-parameter Arena25M study

#### 7.1. Controls and accounting

Use [`arena_25m(Full, context).with_vstack(true)`](../../src/config.rs) throughout. The [published Burn census](../../README.md) is **25,427,085 stored and 13,630,605 active**. The model has 12 layers of width 256, four query heads, two KV heads, 16,385 input IDs, 16,384 output IDs and input-only BOS 16,384. For this head,

$$
P_{\rm copy}=197d+215+101=50{,}748\quad(d=256).
$$

This counts $192d$ Q/K/V weights, the $d$ hidden coefficients of the gate, $4d$ control weights, the other 215 scalars and V5. A and B introduce no learned tensors. C reuses exactly three gate coefficients. All primary arms retain V5 and every trunk width. The dropped-coordinate control zeros three features without changing the stored tensor, reducing its effective feature dimension by three. Label that control accordingly. A frozen pointer-off readout is a diagnostic on the same weights. Replacing the whole model by a smaller trunk preset would confound this comparison.

Fix data order, tokenizer, document packing, total valid labels and bytes, batch tokens, initialization of common weights, optimizer grouping of `pointer.v`, precision, cooldown, regularization, checkpoint selection and averaging policy. Keep pointer dropout masks aligned by row and step. Use the same retained history at each paired comparison. Measure time, touched keys, memory bandwidth and total compute separately. Equal parameter counts do not imply equal FLOPs.

#### 7.2. Decision order

All experiments below are proposed. First profile the small reference and optimize the dominant allocation, lookup or reduction before committing to any long training arm. Use frozen paired traces to eliminate correctness failures, then a short matched training screen. Compare finalists over the same 1 GiB unique stream with paired seeds 4829 and 9059. Keep the second seed and a fresh evaluation slice out of tuning. Do not mix different hardware or precision choices into an architecture contrast.

| Priority | Candidate and reference | Only intended change | Decisive observation |
|---|---|---|---|
| 0 | Dense D and a streamed full-support oracle versus D | Replace dense storage, retain all sources, FP32, $\gamma=0$, $\kappa=0$ | Row distributions, empty cases, gate, raw alignments, loss and gradients agree within stated precision |
| 0 | Packed oracle versus FP32 oracle | Round stored K/V to BF16 only | Precision-induced BPB, score ties and routing flips are isolated |
| 1 | C-mask versus D, then C-features versus C-mask | Release three gate inputs, then add $E,J,X$ with live baseline gradient paths except detached LM evidence | Gain from information versus lost gate capacity |
| 1 | C-stop versus C-features | Detach outer-gate evidence, keep $\xi=1$ | Mixture, base, residuals and alignment specialization move in the intended direction |
| 1 | C-floor versus C-stop and same-mean control | Adaptive $m_\star=0.25$ versus baseline and equal mean anchor | Base-only protection beyond a larger average CE weight |
| 2 | A-local versus D | Window 256 only, one-step Witness with sparse normalization | Measure loss from removing all distant positions |
| 2 | A-count versus A-local | Add exact $D_q$ at $\gamma=1/8$, no added neural edges | All legal ID support recovered, including conflicting remote continuations |
| 2 | A-lex versus A-count | Add four latest lexical representatives | Increment from position-specific scoring above integer counts |
| 2 | A-full versus A-lex | Add the bounded 32-way semantic search | Retained dense mass, nonliteral recall and time per useful retrieval |
| 2 | A-full packed versus A-full FP32 | Change K/V storage only, including bucket addresses | End-to-end precision cost, memory and rank stability |
| 3 | B-one versus A-full, then B-rec versus B-one | Replay all rows first at $\kappa=0$, then enable recurrence | Separate cold-prefill execution cost from gains on long streaks |
| 3 | B-span versus B-rec on identical frozen weights | Draft only, compare $e_s=1$ and streak weighting | Target-law preservation, accepted prefix length and net decode time |
| 4 | A-full plus C, then A-full plus B-rec plus C | Add the selected C rule to each support-matched control | Detect sparse overconfidence or antagonism between streaks and the gate |
| 4 | Selected C versus $\xi=0.5$ and $\xi=0$ | Vary only the pointer gradient entering the trunk | Determine whether useful shared learning was suppressed |

The dense oracle at priority zero is a short-context correctness control. Do not allocate a 128K dense reference. For sparse routing quality at longer contexts, stream all legal positions for a fixed set of sampled queries and their raw predecessors. This costs $O(mT)$ for $m$ sampled queries and does not provide an all-row dense BPB. For the selected A and C variants report the interaction
$\Delta_{\rm int}=L(A+C)-L(A)-L(C)+L(D)$
on identical data and precision. A positive interaction in BPB means the combined gain is smaller than the additive prediction.

#### 7.3. Measurement and rejection rules

Use the [four-domain evaluator](../../src/eval.rs) convention. Domain BPB is summed NLL divided by $\log(2)$ times the number of scored UTF-8 bytes. Mix is $0.45\,\mathrm{English}+0.30\,\mathrm{Cosmopedia}+0.25\,\mathrm{Code}$. Report Wiki separately. Positive copy gain means $\mathrm{BPB}_{\rm base}-\mathrm{BPB}_{\rm mix}$ within the same checkpoint. Candidate deltas are candidate minus control. A larger copy gain alongside worse base BPB can signal a weaker LM. Always show both raw values.

| Slice | Required measurements | Failure it distinguishes |
|---|---|---|
| First mention, legal repeat, repeated prefix with changing successor | Base and mixture BPB, $A_y$, $\lambda$, $\rho$, false-copy loss, most recent versus stale successor | Gate error versus actual retrieval failure |
| Source distance 0, 1-16, 17-64, 65-255, 256-1,023, 1,024-4,095, 4,096-32,767, 32,768+ | Token and byte counts, eligible target coverage, retained dense mass, lexical count agreement | Local-window gains masquerading as long-range recall |
| Code identifiers, Wiki entities, rare continuations and overwritten facts | Exact continuation accuracy, corrected-fact error and span acceptance by depth | Long streaks that reinforce obsolete text |
| Equal-key hot buckets, identical tokens, $K+1$ conflicting remote continuations | Worst probes, skipped nodes, index bytes, support, duplicate mass and p99 latency | Accidental unbounded posting scans or missing IDs |
| Cold prefill, suffix extension, decode, live eviction and reset | Time to first token, steady tokens/s, bytes copied, peak live and reserved memory, rebuild rate | Fast steady state hiding a costly prefill or cache copy |
| Draft verification | Fraction proposed, accepted tokens per target call, rejected work, rollback cost, end-to-end tokens/s | Acceptance without a speed benefit |

For paired quality intervals resample complete documents within domain, recompute ratios of summed losses and bytes, then apply fixed Mix weights. Report per-seed deltas, the paired mean and 95% document-bootstrap intervals conditional on those seeds. Two seeds cannot estimate general run-to-run uncertainty precisely. Preserve long documents as clusters even when scored in windows. Compare 1K, 4K, 32K and 128K on matched scored suffixes with increasing left context. Report naturally long documents separately from planted repeats. A corpus of short documents packed behind BOS cannot demonstrate useful 128K retrieval.

Suggested thresholds for preregistration, subject to a pilot estimate of variance, are as follows.

- **Correctness is mandatory.** Reject any future read, cross-document mass, lost legal ID in A, incorrect posting count, invalid normalization, or mismatch after rejected branches. Compare exact integer objects exactly. Define floating tolerances by precision against the streamed oracle before ranking candidates.
- **For A**, require the one-stream copy allocation below 64 MiB at 128K and a lower long-context cost at matched precision. At tractable dense lengths require a one-sided 95% upper bound below +0.001 Mix BPB and +0.002 on each of Wiki and code. An inconclusive interval calls for more evidence.
- **For B**, require an improvement on held-out repeated spans without increased stale-copy errors beyond the declared margin. Promote drafting only if end-to-end decode time improves with the target law preserved. Evaluate cold and warm workloads separately.
- **For C**, require improved base-only BPB on high-responsibility examples defined by the frozen control, no material Mix regression by the same margin, and an independently supported improvement on Wiki or code. A calibrated-looking histogram alone is insufficient.

### 8. Implementation blueprint for Burn

The following changes are design targets. Keep the current dense path as the executable definition for short inputs.

| Boundary | Proposed change | Invariant to preserve |
|---|---|---|
| [`config.rs`](../../src/config.rs) and [`model.rs`](../../src/model.rs) | Version the retrieval mode, order set, $W,K$, storage precision, recurrence, gate feature schema and anchor rule independently of `vstack` | Existing checkpoints select the dense gate schema. Record semantic changes even when shapes do not change |
| [`layers.rs`](../../src/layers.rs) | Separate linear document metadata from eager dense attention bias. Supply start offsets and relative lags directly to the copy path | A 128K pointer call cannot transitively allocate a dense mask. Trunk attention needs an independent tiled or sparse path |
| [`copy.rs`](../../src/copy.rs) | Factor projection, support construction, row statistics, Witness update, gate evidence and target reduction. Share the same row equations with inference | The only label-dependent operations are loss bookkeeping and final target lookup. Keep live gradients through both raw Witness paths |
| [`kv_cache.rs`](../../src/kv_cache.rs) | Replace growing concatenation for pointer storage by fixed pages or indexed writes. Add per-stream radix pools, bucket generations, shifted key and rolling diagonal state | Reset on BOS, exact-prefix reuse only, rebuild after live eviction, reset on model, loads or precision change |
| [`generate.rs`](../../src/generate.rs) | Use the same support builder for selected rows. Stream prerequisite rows for recurrence. Expose bounded pre-scatter position weights | Scatter-add all duplicate ID mass. Exclude input-only BOS. Match cold and cached distributions |
| [`posttrain.rs`](../../src/posttrain.rs) and [`posttrain_cli.rs`](../../src/posttrain_cli.rs) | Complete entropy-aware gates in supervised loss, unfiltered policy scoring, filtered replay, full KL and teacher distributions. Add a transactional span proposer | A target-only scalar is sufficient only where the existing policy API permits it. Preserve assistant masks and proposal laws |
| [`optim_kora.rs`](../../src/optim_kora.rs) and [`eval.rs`](../../src/eval.rs) | Keep the current scalar cooldown as $a_0$. Apply adaptive weights inside unreduced CE. Log paired statistics and allocation high-water marks | No training anchor in reported BPB. Resume restores the same schedule and feature interpretation |

A minimal logical interface between the index, scoring kernel and sampler is shown below. This is pseudocode for a future implementation.

```text
advance(x_q, h_q, stream)
    if document_start(q) or is_bos(x_q)
        stream.reset_document()
    next_key, value = project_kv(h_q)
    if source_is_legal(q)
        store(q, stream.pending_key, value, x_q)
        insert_all_valid_orders(q)
    stream.pending_key = next_key
    age_remote_source_if_legal(q - W)
    support = union_sorted(local(q), bounded_semantic(q), lexical_representatives(q))
    raw = masked_raw_alignment(h_q, support)
    witness = diagonal_join(raw, stream.previous, support)
    corrected = normalize_with_credit(raw.scores, witness)
    stats = reduce_context_peaks_and_verification(corrected)
    stream.previous = retain_raw_and_recurrence(raw, witness, support)
    return row_view(stats, corrected, current_count_roots)

score_observed_label(row, label, base_reduction)
    mass = combine(row.neural_mass(label), row.count_probability(label))
    gate = finish_gate(row.stats, base_reduction)
    return guarded_log_mixture_and_anchor(mass, gate, base_reduction)
```

Consume the row view before mutating its index or retain a versioned snapshot. A teacher-forced implementation can compute and save the scalar count probability immediately after building a row. A full distribution consumer must enumerate distinct leaves against that same version. Never gather a label from the final index after processing the rest of the batch. During cold prefill with Proposal A alone, build the online index on every row and compute the final two raw rows at their own prefixes. Proposal B requires all intervening raw alignments. In both paths skip unnecessary vocabulary projections and context reductions when only state advancement is required.

**Implementation sequence.** First isolate an FP32 row reference, including gradient ties and empty rows. Next implement a causal, count-only index and reproduce the sparse row equations on identical supports. Profile index traversal, gathers, K/V writes, entropy reductions and synchronization separately. A host index can simplify an initial reference, but one host round trip per query could erase the savings. Keep an on-device or batched construction path under consideration. Only after the memory and numerical contracts hold should reduced-precision storage, recurrence, calibration and speculative verification be combined.

The most informative early result would be the fraction of dense target mass lost outside 256 tokens, split into continuations recoverable by counts and cases requiring a learned ranking. If counts recover almost all useful gain, the semantic search may not justify its traffic. If conflicts dominate, improving the gate and retaining better neural candidates should take precedence over longer streaks. The architecture decision should follow that distinction.
