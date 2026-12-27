# Fine-grained experts, adaptive compute, and dropless routing in Kora

**Architecture proposal 06 · Kora v3.1 / v4.0 · Design study**

## Abstract

Kora already executes every selected route, yet three distinct failures remain possible. A router can choose the same pair on every token. Balanced experts can learn interchangeable functions. A sparsely routed model can still evaluate every expert at decode time. This paper separates those problems and proposes a controlled sequence of changes to Kora's Full architecture.

The first candidate splits each routed expert into two narrower experts, doubles the selected count, and pays for the larger router from shared width. Arena then uses **24 experts of width 144, Top-4**, and Flagship uses **48 of width 432, Top-4**. Both preserve the exact stored and active parameter counts. A second design spends zero to four expert calls per token using the common component of the existing router logits. A third varies the number of experts with depth and intervenes only when persistent starvation coincides with weak learning signals. The decisive comparison is held-out bits per byte (BPB) at equal training bytes and at equal elapsed time. All budgets and traffic estimates below are analytical. Quality effects, throughput and recovery from collapse remain hypotheses.

## 1. What the current model computes

### 1.1 The block, the two gates, and the census

The source of truth is [`KoraConfig`](../../src/config.rs), [`KoraBlock::forward_kora`](../../src/model.rs), [`RoutedExperts::forward` and `pack_rows`](../../src/moe.rs), and [`commit_load_1d`](../../src/dynamics.rs). Indices are zero-based. The comparison holds the tokenizer, attention, two residual streams, memory modules, copy mechanism and all dense sites fixed within each preset. Arena uses `with_vstack(true)` unless explicitly marked Base. Flagship uses the published Full preset with `vstack=false`.

| Full model | Layers, hidden dimension $d$ | Routed sites | Dense widths in order | Shared widths at routed sites | Experts $E\times w$, selected $k$ |
|---|---|---|---|---|---|
| Arena Base | 12, 256 | 2–9 | 576, 576, 576, 576 | 288 throughout | $12\times288$, 2 |
| Arena V-Stack | 12, 256 | 2–9 | 576, 443, 608, 608 | 224, 224, 224, 224, 256, 384, 416, 416 | $12\times288$, 2 |
| Flagship | 14, 768 | 2–13 | 3,168, 3,168 | 1,440 throughout | $24\times864$, 2 |

After attention writes to the streams, the next mHC2 read, post-RMS normalization and document-aware Canon convolution produce the same row $z\in\mathbb R^d$ for both FFN branches. With bias-free matrices $U_i\in\mathbb R^{d\times w}$ and $D_i\in\mathbb R^{w\times d}$, write

$$
F_i(z)=[zU_i]_+^{\odot 2}D_i,\qquad
\ell=zW,\quad W\in\mathbb R^{d\times E}.
$$

The shared $F_s$ has the same form at width $s$. Let $\operatorname{sg}$ denote stop-gradient. Two FP32 argmax passes, masking the first winner, give distinct IDs $S$ in descending order of $\operatorname{sg}(\ell)+b$, with lower ID winning ties. The FFN contribution to the second mHC2 write is

$$
\delta(z)=F_s(z)+2\sum_{i\in S}p_i F_i(z),\qquad
p_i=\frac{\exp\ell_i}{\sum_{j\in S}\exp\ell_j}.
$$

The bias $b$ changes membership only. The differentiable weights use the original logits, and the factor two makes nearly uniform winners contribute about one each. For fixed membership, with $\bar F=\sum p_iF_i$, the derivative of the routed vector with respect to a selected logit is $2p_i(F_i-\bar F)$. Co-selected clones can therefore starve the router of task gradients even when all load counts look healthy. The single-winner version has zero softmax derivative. These observations motivate the learning rule in Section 4.

For an independently parameterized bank, define $P_0$ as everything outside the routed sites' shared FFNs, routers and expert matrices. Counts exclude non-trainable load state. With layers indexed by $l$,

$$
P=P_0+d\sum_l[2s_l+E_l+2E_lw_l],\qquad
A_t=P_0+d\sum_l[2s_l+E_l+2K_{tl}w_l].
$$

This is Kora's direct active census. It subtracts skipped expert matrices only. An embedding table counted in $A_t$ need not be streamed in full, and a dense evaluation of unused experts can cost more than $A_t$ suggests. Counting an FMA as two FLOPs, the logical forward matrix cost of these sites alone is $2(A_t-P_0)$. It excludes reductions, nonlinearities, indexed memory operations, padding, backward and optimizer work.

| Parameters | Arena V-Stack | Flagship |
|---|---:|---:|
| Fixed remainder $P_0$ | 10,034,317 | 101,450,285 |
| Shared FFNs on routed sites | 1,212,416 | 26,542,080 |
| Routers | 24,576 | 221,184 |
| All routed matrices | 14,155,776 | 382,205,952 |
| Selected routed matrices | 2,359,296 | 31,850,496 |
| **Stored $P$** | **25,427,085** | **510,419,501** |
| **Active $A$** | **13,630,605** | **160,064,045** |
| Inactive $P-A$ | 11,796,480 | 350,355,456 |
| Routed sites, logical forward matrix FLOPs per token | 7,192,576 | 117,227,520 |

### 1.2 What the pyramid buys

Arena's `V1_DeepPyramidFFN`, also called the pyramidal FFN, redistributes **dense and shared** width. The expert banks stay uniform. The dense sum moves from 2,304 to 2,235 and the shared sum from 2,304 to 2,368. Across the whole stack this frees five units, or 2,560 matrix weights. Folding 432 post-norm gains into fixed ones frees another 432 parameters. Together these offset the other V-Stack changes. The stock Flagship constructor installs no such width list.

The first four routed blocks have 800 active FFN channels each. The last two routed blocks have 992. A testable rationale is that early lexical patterns are reusable across contexts while later blocks must reconcile semantic reads, long-range evidence and copy candidates. The last two **dense** Arena blocks can then integrate those features without another expert decision. If late channels merely duplicate the copy head, the gain should disappear on non-copy targets. Compare base-distribution BPB and copy-adjusted BPB separately, and reverse the eight shared widths while preserving their sum in a dedicated placement control. The expert-depth reversal in Section 7 addresses a separate question.

### 1.3 Three meanings of sparsity

**Support diversity.** With distinct experts, the number of unordered supports is at most $\binom Ek$. Ordered logits, gate magnitudes and reachable hidden states are different sources of variation.

| Bank and choice | Supports | Maximum support entropy, bits |
|---|---:|---:|
| Arena 12 choose 2 | 66 | 6.04 |
| Flagship 24 choose 2 | 276 | 8.11 |
| 24 choose 4 | 10,626 | 13.38 |
| 48 choose 4 | 194,580 | 17.57 |
| 64 choose 4 | 635,376 | 19.28 |
| 64 choose 6 | 74,974,368 | 26.16 |

The last row illustrates combinatorics only. It spends six calls. For 24 experts, routing uniformly among 12 disjoint pairs gives perfectly uniform marginal load and only 12 supports. Track empirical support entropy, distinct supports at matched sample counts, pair co-selection and the participation ratio $1/\sum_i p_i^2$. For large support spaces, compare to a matched-size null simulation or collision rate. Plug-in entropy cannot exceed the log of the sample size.

**Neuron sparsity.** For a symmetric continuous preactivation $u$, $\Pr(u>0)=1/2$. For $u\sim\mathcal N(0,\sigma^2)$ and $h=[u]_+^2$, $\mathbb E h=\sigma^2/2$ and $\mathbb E h^2=3\sigma^4/2$. The derivative $2[u]_+$ vanishes on the negative half. The large-width energy participation statistic $(\sum h)^2/\sum h^2$ approaches $w/6$ under independent Gaussian inputs. This differs from the $w/2$ nonzero count. With random independent routing at initialization, about $k/(2E)$ of all bank channels are positive and selected, or $1/12$ on Arena and $1/24$ on Flagship. Learned routing conditions this distribution. Measure positive fraction, participation, gradient RMS and output norms on the selected rows of each expert. The current matrix kernels exploit no individual ReLU zeros.

**Physical work.** For $M=BT$ rows the small path evaluates all $E$ experts if $E\le8$ **or** $M\le256$, then combines with sparse weights. The large path counts and packs all $2M$ assignments on device, including ignored targets. Only the public histogram is multiplied by [`DocumentLayout.valid_f`](../../src/layers.rs), which requires an in-range target distinct from BOS. The target mask must never choose routes. The up projection can use AMP operands. The square, down projection, router and load reductions stay FP32. Squaring 256 already exceeds finite FP16 range.

### 1.4 Load control under domain shift

[`MoeLoadState`](../../src/moe.rs) stores one zero-initialized bias and EMA vector per site. [`KoraLoadStates::commit_usage`](../../src/dynamics.rs) consumes counts accumulated over a successful optimizer step. For $C=\sum_i c_i>0$ the update is

$$
r_i=\operatorname{clip}(Ec_i/C-1,-1,4),\quad
m_i^+=0.85m_i+0.15r_i,\quad u_i=b_i-\eta\tanh(2m_i^+),
$$
$$
b_i^+=\operatorname{clip}(u_i-\operatorname{mean}(u),-6,6).
$$

If $C=0$ both vectors are preserved. At zero rate the EMA still updates on nonempty counts and the bias remains unchanged. Clipping follows centering, so the final mean need not be exactly zero. The gentle floor and pooled reader counts in the two-dimensional semantic controller do not apply here. This is a relative-load variant of [auxiliary-loss-free balancing](https://arxiv.org/abs/2408.15664).

The phrase “0.025 to freeze” conflates schedules. [`KoraSchedule`](../../src/optim_kora.rs) keeps `CosineArena` at 0.025 through its last step. The [legacy optimizer branch](../../src/train.rs) also commits at 0.025. For `Wsd510M`, with scheduled tokens $D$, the base is

$$
\eta_0=\operatorname{clip}\left(0.025\sqrt{10^9/\max(D,10^9)},0.003,0.025\right).
$$

WSD holds this through the stable phase, then cosine-tapers. If decay length $L_d$ exceeds the SWA window, the last $\max(W_{\rm SWA},\operatorname{round}(0.03L_d))$ steps freeze bias. Otherwise the taper runs to the end. With scale-safe dynamics, the window is 3% of steps rounded and clamped to 128–4,096, capped by the horizon. Evaluation and generation must take an immutable snapshot.

Under a step change to a fixed relative error, the EMA retains $0.85^n$ of its old discrepancy after $n$ updates, a half-life of 4.27 updates. An expert going from balanced to empty while others still receive work first gets a pre-centering increment $0.025\tanh(0.3)\approx0.00728$. A prolonged deficit tends to $0.0241$ per step before centering. With router initialization standard deviation 0.001 and $\|z\|\approx\sqrt d$, initial logit standard deviations are only 0.016 and 0.0277. Bias oscillations can dominate early rank margins, especially at larger $E$. Locally, if a centered load mode has response slope $j>0$, linearization gives trace $1.85-0.30\eta j$ and determinant $0.85$ for the coupled bias/EMA map. The linear stability interval is $0<0.30\eta j<3.70$. Rank discontinuities, clipping and training drift preclude a global stability claim.

[`eval.rs`](../../src/eval.rs) weights EN, Cosmo and Code BPB by 0.45, 0.30 and 0.25. Wiki is held out. Math would require an additional disjoint evaluation slice. For domain $a$, let $q_{i|a}$ be its share of real assignments, $\pi_a$ its valid-token fraction and $\mu_a$ its mean real count. The pooled share is

$$
q_i=\frac{\sum_a\pi_a\mu_a q_{i|a}}{\sum_a\pi_a\mu_a}.
$$

For fixed Top-2, $\mu_a=2$. For dynamic routing, a code-heavy interval can change both factors. Alternating long single-domain blocks may cause feedback to penalize useful specialists just before the domain switches. Freezing preserves the learned offset while natural frequencies and rank margins continue to move. Log per-domain load, bias-to-margin ratio, routing changes with bias ablated offline, zero-count streaks, and BPB on fixed snapshots. Do not rebalance on Wiki, Math or a serving batch.

## 2. Two equalities every comparison must satisfy

Subtract the active census from the stored census, then divide both constraints by $2d$. With the remainder fixed, exact matching reduces to

$$
\sum_l(E_l-k_l)w_l=I,\qquad
\sum_l(s_l+k_lw_l+E_l/2)=H.
$$

| Model | $I$ | $H$ | Per-site inactive width | Per-site active width including router |
|---|---:|---:|---:|---:|
| Arena Base | 23,040 | 6,960 | 2,880 | 870 |
| Arena V-Stack | 23,040 | 7,024 | 2,880 | $s_l^0+582$ |
| Flagship | 228,096 | 38,160 | 19,008 | 3,180 |

Here $s_l^0$ is the actual baseline shared width. The $E/2$ debit pays for the trainable router, which has one matrix instead of two. At fixed $E,k$ a uniform independent bank has a unique per-site solution $w=I_l/(E-k)$ and $s_l=H_l-kw-E/2$. Half-integral $s_l$ can be alternately rounded down and up across an even number of identical sites. Preserve totals explicitly and disclose any per-site deviations. Dense widths, memory tables, norm gains and vocabulary cannot serve as hidden budget adjustments.

### 2.1 The 64-expert constraint

The following alternatives illustrate why comparing only total expert width is misleading. Counts include the entire Flagship model.

| Uniform Flagship bank | $k$ | $s$ | Stored | Active | Interpretation |
|---|---:|---:|---:|---:|---|
| $24\times864$ | 2 | 1,440 | 510,419,501 | 160,064,045 | Reference |
| $48\times432$ | 4 | 1,440 | 510,640,685 | 160,285,229 | Larger router uncharged |
| $64\times320$ | 4 | 1,440 | 506,069,549 | 152,175,149 | Both budgets underspent |
| $64\times320$ | 4 | 1,676 | 510,419,501 | 156,525,101 | Stored matched |
| $64\times320$ | 4 | 1,868 | 513,958,445 | 160,064,045 | Active matched |
| **$48\times432$** | **4** | **1,428** | **510,419,501** | **160,064,045** | **Exact, independent** |

At 64 experts the inactive width is $60\cdot320=19{,}200$, exceeding the target by 192 per site, or **3,538,944 weights** across the model. Shared width shifts both columns equally. Even variable integer widths at fixed $E=64,k=4$ cannot solve $60\sum_l w_l=228{,}096$. The quotient is 3,801.6. Two explicit design changes give exact matches.

1. **Independent banks, unrestricted Top-4.** Use 11 sites of $(E,w,s)=(64,320,1868)$ and one of $(52,352,1746)$, for example L2. Each has $H_l=3180$. The exceptional site has $(52-4)352=16{,}896$ inactive units, exactly cancelling $11\cdot192$ excess units elsewhere. This is the preferred near-64 comparator. Also reverse the location of the exceptional site if depth sensitivity matters.
2. **All 12 sites at $64\times320$, constrained Top-4.** Form 32 disjoint sibling pairs. Inside each pair tie six complete hidden channels, meaning the corresponding up columns and down rows. Save $32\cdot6=192$ stored channel pairs per site. Select the better sibling by biased score, then the best four pair winners, and apply softmax to the four raw logits. This maximizes the sum of ranking scores subject to one winner per pair. All four selected experts use 320 distinct channels each. At $s=1868$, stored width including router is $1868+64\cdot320-192+32=22{,}188$ and active width is $1868+4\cdot320+32=3{,}180$. The support count drops to $2^4\binom{32}{4}=575{,}360$. Each tied slice must have one physical parameter and one optimizer state with gradients accumulated from both siblings. Expanded duplicate tensors would invalidate the storage claim. This constrained choice is a separate architecture with a more difficult kernel.

Both rows yield **510,419,501 stored / 160,064,045 active**. The second row changes the feasible supports by design. Neither construction discards a selected route to meet a capacity limit.

## 3. Proposal A · How fine should the experts be?

[DeepSeekMoE](https://arxiv.org/abs/2401.06066) motivates isolating common features in a shared FFN while increasing the choices available to routed features. The [fine-grained scaling study](https://arxiv.org/pdf/2402.07871) defines granularity by splitting a reference FFN. Here $G=kw/w=k$ counts pieces of the **active routed branch**. The split factor relative to Kora Top-2 is $G/2$. The full active FFN ratio $(s+kw)/w$ includes the shared branch and is reported through its shared fraction $\rho=s/(s+kw)$. Holding $kw$ fixed controls the split. Changing $kw$ introduces a sharing trade-off.

### 3.1 Integer designs

In the Arena columns, $\Delta s$ is added to each actual V-Stack shared width. For Base, add it to 288. Where a half-unit appears, use floor on even routed-site ordinals starting with zero, ceiling on odd ordinals. The same rounding applies to Flagship $s$. Every row matches both model totals exactly. The even-$G$ rows hold $kw$ and $E/k$ fixed within each scale. Odd rows give nearby integer-width designs and change those two quantities.

| $G$ | Arena $E\times w$ | $kw$ | $\Delta s$ | Arena stored / active | Flagship $E\times w$ | $kw$ | $s$ | Flagship stored / active |
|---:|---|---:|---:|---|---|---:|---:|---|
| 2 | $12\times288$ | 576 | 0 | 25,427,085 / 13,630,605 | $24\times864$ | 1,728 | 1,440 | 510,419,501 / 160,064,045 |
| **4** | **$24\times144$** | **576** | **−6** | **25,427,085 / 13,630,605** | **$48\times432$** | **1,728** | **1,428** | **510,419,501 / 160,064,045** |
| 5 | $29\times120$ | 600 | −32.5 | 25,427,085 / 13,630,605 | $59\times352$ | 1,760 | 1,390.5 | 510,419,501 / 160,064,045 |
| 6 | $36\times96$ | 576 | −12 | 25,427,085 / 13,630,605 | $72\times288$ | 1,728 | 1,416 | 510,419,501 / 160,064,045 |
| 7 | $43\times80$ | 560 | +0.5 | 25,427,085 / 13,630,605 | $79\times264$ | 1,848 | 1,292.5 | 510,419,501 / 160,064,045 |
| 8 | $48\times72$ | 576 | −18 | 25,427,085 / 13,630,605 | $96\times216$ | 1,728 | 1,404 | 510,419,501 / 160,064,045 |

For example, the Arena Top-4 shared vector is $(218,218,218,218,250,378,410,410)$. The extra 24,576 router parameters cost 48 shared channels over the model. For the even splits, each expert still sees an expected $Mk/E$ rows under balanced routing. Because $E/k$ stays constant, splitting in two doubles the number of segments without halving their mean length. It halves each segment's inner FFN width.

**Preserve gain deliberately.** Use $g_k=k$ multiplying the selected softmax sum and $g_0=0$. A useful algebraic control splits a parent into $m$ disjoint channel blocks, replicates its logit and forces all $m$ children of each winning parent to run together. Each child receives $p_i/m$ and the new multiplier is $2m$. Summing child outputs recovers the original routed map exactly before redistributing shared width. Freeing the child rankings is the experimental treatment. A multiplier fixed at two would halve that map for $m=2$.

For independent initial down projections, conditional on $z$, define $V_h=\mathbb E [zU]_+^4$ per channel. If expert activations have matching moments, one output coordinate has approximate variance

$$
\sigma_D^2 V_h\left(s+g_k^2 w\sum_{i\in S}p_i^2\right).
$$

With uniform weights this becomes $\sigma_D^2 V_h(s+kw)$. Current [`KoraBlock::down_std`](../../src/model.rs) starts at $\sigma_0=0.02/\sqrt{2L}$ and rescales Arena V-Stack by $\sqrt{864/(s+576)}$ on routed sites and $\sqrt{576/s}$ on dense sites. Generalize the routed factor to $\sqrt{H_{\rm ref}/(s+kw)}$, taking $H_{\rm ref}=864$ on Arena and 3,168 on Flagship. Keep dense initialization unchanged. Log actual $\sum p_i^2$ and routed/shared RMS. A concentrated Top-4 can quadruple its uniform routed variance. A separate gain control $g_k=\sqrt{k/\sum p_i^2}$ normalizes this effect but changes the original gate derivative and parent-split identity.

### 3.2 Shared versus routed capacity

The practical question is how much unconditional compute to reserve. The following Top-4 alternatives each use the exact totals of Section 3.1. Arena's ratio uses the sum of shared widths divided by total active FFN width across its eight routed sites. All Flagship sites in each row are identical.

| Allocation | Arena $E\times w$ | $\Delta s$ | Mean shared : routed | $\rho$ | Flagship $E\times w$ | Shared : routed | $\rho$ |
|---|---|---:|---|---:|---|---|---:|
| More routed | $22\times160$ | −69 | 227 : 640 | 26.2% | $40\times528$ | 1,048 : 2,112 | 33.2% |
| First choice | $24\times144$ | −6 | 290 : 576 | 33.5% | $48\times432$ | 1,428 : 1,728 | 45.2% |
| More shared | $28\times120$ | +88 | 384 : 480 | 44.4% | $58\times352$ | 1,743 : 1,408 | 55.3% |

A conditional optimum can be derived. Let $R=kw$ and approximate the local excess BPB at fixed $s+R$ by $u s^{-p}+v R^{-p}$ with $u,v,p>0$. Equal marginal returns give

$$
\frac{s^\star}{R^\star}=(u/v)^{1/(p+1)},\qquad
\rho^\star=\frac{1}{1+(v/u)^{1/(p+1)}}.
$$

This prior narrows the search for widths. To impose the exact budgets, let $I_l$ and $H_l$ denote the two per-site allocations from Section 2. Then $E=k+I_l k/R$ and $s(R)=H_l-R-k/2-I_l k/(2R)$. The continuous stationary condition becomes

$$
u s^{-p-1}\left(1-\frac{I_l k}{2R^2}\right)=vR^{-p-1}.
$$

Apply this per site or sum the loss over the true width vector. Fit $u,v$ with a fixed or independently estimated $p$ on development data, then enumerate integer feasible banks and reject choices beyond the latency budget. The table changes $E$ along with $\rho$, so the comparison identifies a joint design choice. The two budget equations rule out changing the overall shared fraction alone at fixed $E$ and $k$ with uniform independent banks. Moving shared width between early and late sites at constant sum isolates placement. [Li et al.](https://arxiv.org/abs/2605.11689) report smaller effects for sharing than for count and granularity in their study. The central rows preserve Kora's existing fractions closely and minimize the assumptions needed for a first comparison.

### 3.3 A falsifiable BPB and time model

[Krajewski et al., Eq. 9 and Table 1](https://arxiv.org/pdf/2402.07871) fit $L=c+(a+gG^{-\gamma})N^{-\alpha}+bD^{-\beta}$ with $\gamma=0.58$ and $\beta=0.147$ in their setup. Their expansion, parameter convention and training distribution differ from Kora's. Using their numerical loss scale directly with Kora's full stored count would imply unjustified precision.

For domain $a$, convert a mean loss in nats per target to BPB by dividing by $\ln 2$ times the scored bytes per target. Let $B_{2,a}$ denote only the fitted granularity-dependent part of baseline BPB and $D_a^\ast$ the fitted data-dependent part at the reference horizon. Let $r$ be candidate tokens per second divided by baseline tokens per second for identical sequences. At equal **time**, a local sensitivity model for improvement (baseline minus candidate) is

$$
\mathcal G_a(G,r)=
B_{2,a}\left[1-(G/2)^{-\gamma}\right]
-D_a^\ast(r^{-\beta}-1)-\Delta_a.
$$

$\Delta_a$ is the residual penalty from changing sharing, precision, optimization or support usage. At equal tokens omit the time penalty by setting $r=1$. At equal time the predicted break-even speed ratio is $[1+(B_{2,a}(1-(G/2)^{-\gamma})-\Delta_a)/D_a^\ast]^{-1/\beta}$ when the bracket is positive. Aggregate gains with the same domain weights as BPB.

| Routed pieces | Fraction of $B_{2,a}$ removed under the borrowed exponent | Illustration if $B_{2,a}=0.010$ BPB and $\Delta_a=0$, equal tokens |
|---:|---:|---:|
| 4 | 33.1% | 0.00331 BPB |
| 6 | 47.1% | 0.00471 BPB |
| 8 | 55.2% | 0.00552 BPB |

These numbers illustrate sensitivity only. At $r=0.9$ and $D_a^\ast=0.100$ BPB the time penalty is 0.00156 BPB. If the true $B_{2,a}$ is 0.002, Top-4 would lose at that speed. Fit the even splits at matched checkpoints, estimate uncertainty by seed and document, compare against the zero-gain model, and hold out one granularity or horizon. Do not infer a BPB slope from the ratio of support counts.

## 4. Proposal B · Four optional routes and a shared-only path

A null expert here means **no routed contribution**. The shared FFN and both residual streams continue to operate. [AdaMoE](https://arxiv.org/abs/2406.13233) introduces null choices, [ReMoE](https://arxiv.org/abs/2412.14711) studies rectified gates, and [Expert Threshold routing](https://arxiv.org/abs/2603.11535) uses thresholds estimated from past observations. The proposed variant separates the decision of **how many** from **which** and keeps a hard maximum of four. It uses the original Top-2 banks and no extra trainable parameters.

### 4.1 A token-local cardinality gate

Decompose each existing linear router into common and centered components. Define

$$
\bar\ell=E^{-1}\sum_i\ell_i,\quad a_i=\ell_i-\bar\ell,\quad
q=\sqrt{E}\,\bar\ell/\sigma_l,\qquad \sigma_l=0.001\sqrt d
$$

as an initial scale. For a trained checkpoint replace $\sigma_l$ by a frozen, positive calibration scale for $\sqrt E\,\bar\ell$, estimated on training prefixes only. Computing $q$ requires one row reduction. Ranking and the selected softmax are invariant to a common logit shift in exact arithmetic. That otherwise unused scalar is a trainable direction for the count policy. Retain the original FP32 logits for ranking and gathering to avoid extra subtraction roundoff. If initialization from a trained router leaves this direction nearly constant, initialize its column mean separately while holding all column differences fixed.

**Threshold version.** With fixed increasing cutpoints $\theta=(-1.5,-0.5,0.5,1.5)$ in standardized units, form

$$
h_j=[q-\lambda_l-\theta_j]_+,\qquad
K=\sum_{j=1}^4\mathbf1[h_j>0].
$$

For $q-\lambda_l=(-2,-1,0,1,2)$ this gives $K=(0,1,2,3,4)$. A tie at a cutpoint spends less. Choose the first $K$ distinct real IDs under the existing biased rank. The remaining $4-K$ slots are null. No null participates in the real softmax, the assignment histogram or an expert projection. With $K=0$, return $F_s(z)$ immediately for this branch. Otherwise add $K\sum_{i\in S_K}p_iF_i(z)$ with the original selected-logit softmax. This matches the Top-2 map exactly when forced to two and keeps routed variance roughly proportional to the number of calls at diffuse gates.

**Top-P variant.** [Dynamic routing by confidence](https://arxiv.org/abs/2403.07652) motivates a second rule. Rank the four best real IDs, compute their raw-logit softmax and prefix masses $C_0=0,C_1,\ldots,C_4=1$. For $p=\operatorname{clip}((q-\lambda_l)/c,0,1)$, $c>0$, take the smallest $k\in\{0,\ldots,4\}$ with $C_k\ge p$. Equivalently, count strict passes over thresholds $cC_0,\ldots,cC_3$ for positive finite probabilities. Set the endpoints explicitly and perform the prefix sum in FP32. This nucleus is conditional on the four candidates. A single confident candidate can satisfy most of the requested mass. Normalizing over the whole bank and truncating at four would have different semantics. Prefer the fixed cutpoints first, because uncertainty about which expert to use need not correspond to the benefit of extra work.

A space, “the” or repeated boilerplate might use the shared path. Indentation inside code, an ambiguous reference or the sign in a derivation might justify more compute. No vocabulary list, future loss, target identity, domain label, batch percentile or token position in a packing buffer enters this decision. Explicitly measure whether the marginal BPB benefit actually grows with $q$.

**Causality argument.** Fix the model, load state, calibration and any per-token random draws for one forward. Identical document prefixes give identical causal inputs to the first router. Its row-local score and tie rule give the same count, IDs and gates. Packing permutes independent FFN evaluations, and the inverse restores rank order before reduction. By induction the same conclusion holds at each later site. This proof assumes the same arithmetic for a row regardless of the tile containing it. Different kernel reduction orders can perturb a near tie, which is why the implementation must record margins and compare prefill with incremental decoding.

### 4.2 Learning through an empty decision

Differentiating a hard comparison yields no useful count gradient. At $K=0$ there is no expert output to differentiate. At $K=1$ the softmax is exactly one. A training rule that only gathers selected logits cannot solve either case.

For an initial research implementation, add one logistic random variable of scale $\tau$ to $q$ **during training only**. Generate it reproducibly from seed, successful step, stable document ID, document-relative position and layer, independent of pack order. Define $T_0=1$, $T_5=0$ and

$$
T_j=\Pr(K\ge j\mid z)=\operatorname{sigmoid}((q-\lambda_l-\theta_j)/\tau),\qquad
\pi_k=T_k-T_{k+1}.
$$

Use a numerically stable log-difference for the interior events. Start at $\tau=0.5$ as a design prior and anneal toward 0.1 before a deterministic calibration tail. The same derivation works for the Top-P thresholds away from rank ties. The count is randomized, while expert identity conditional on the count remains deterministic. During a warm start force $K=2$ to establish nontrivial experts, then enable sampling. No application of noise is needed at inference.

For sampled count $k$, keep ordinary pathwise gradients through the shared path and selected networks. Add the score term

$$
\operatorname{sg}(R_{tl}-b_{tl}^{\rm ret})\,\nabla\log\pi_k,
$$

where $R_{tl}$ is the loss-to-go from that decision (including downstream positions it can affect within the training graph), and the control variate is independent of the current sampled action conditional on its history. Start with a lagged mean by layer and remaining sequence length. Include any priced compute costs in the return if optimizing a Lagrangian. For pure language loss use the same sum and normalization as the objective. A score term using just the current next-token loss is a biased shortcut when later attention can read this token. A single full-graph scalar return is valid but noisy. Use suffix returns only when document boundaries and all loss terms justify that factorization. Future labels supervise weights after forward and never route the present token.

This estimator trains $q$ even on shared-only rows. The centered identity contrasts still learn mainly from multi-winner rows. Monitor their gradient norms and the frequency of $K\ge2$ per layer. Compare to a frozen random count projection with the same histogram and to forced Top-2. High variance, a flat $q$, or loss of contrast gradients are reasons to abandon the policy. There is no auxiliary expert-balancing loss in this construction. The common-logit design assumes the original linear router. Normalizing columns for cosine routing couples identity and count during learning. Keep those arms separate.

### 4.3 A budget in expectation and a hard bound per token

With fixed banks the cost per additional real call is $f_l=4dw_l$ forward matrix FLOPs. Let $\mu_l=\mathbb E K_l$. The constraint is $\sum_l f_l\mu_l\le \sum_l 2f_l$ for the original banks. A stronger initial policy targets $\mu_l=2$ separately. For more general banks the entire shared and router debit must also be included. If scoring overhead costs an extra $F_{\rm gate}$ FLOPs per token, reserve that measured cost by subtracting it from the right-hand side before claiming total FLOP parity.

| Model, original bank | Stored | Active at all 0 | All 1 | Mean 2 | All 3 | All 4 | Per additional call at one site, FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arena V-Stack | 25,427,085 | 11,271,309 | 12,450,957 | **13,630,605** | 14,810,253 | 15,989,901 | 294,912 |
| Flagship | 510,419,501 | 128,213,549 | 144,138,797 | **160,064,045** | 175,989,293 | 191,914,541 | 2,654,208 |

For example, real-count probabilities $(0.10,0.20,0.40,0.20,0.10)$ give mean two and variance 1.2. The table gives expected active parity at that mean. The per-token extremes remain real. Assigning every possible input the same strict average of two would force the mean of a batch consisting solely of one repeated prefix to be two as well. A deterministic token-local rule permitting four calls therefore cannot promise this cap for **every** possible input distribution. A hard universal maximum of four and a calibrated mean on a named distribution are compatible.

**What the price should represent.** Let $L_l(z,k)$ be expected task loss after taking $k$ ranked routes at a given site and following a fixed continuation policy. With other decisions held fixed, the constrained best response minimizes $L_l(z,k)+\nu f_l k$ over the five actions for a nonnegative compute price $\nu$. If successive improvements $L_l(z,j-1)-L_l(z,j)$ decrease with $j$, the optimum takes the longest prefix with marginal improvement above $\nu f_l$. Without that assumption, compare all five objectives. The scalar cutpoints approximate this ordering with one learned feature. They cannot represent every possible sequence of benefits. The feedback law below controls frequency, while the task gradients must learn which prefixes deserve extra routes. The loss-to-go measurements in Section 7 can falsify the ordering assumption.

For an equality target, update a separate scalar price per site after a successful training step. Write $M_{\rm real}$ for the number of nonsynthetic input rows accumulated across its microbatches. The update is

$$
\hat\mu_l^+=0.95\hat\mu_l+0.05\,\frac{\sum_t K_{tl}}{M_{\rm real}},\qquad
\lambda_l^+=\operatorname{clip}(\lambda_l+0.02(\hat\mu_l^+-2),-8,8).
$$

Initialize $\hat\mu=2$ and $\lambda=0$. Count actual input rows, including those with ignored targets that still incur work, excluding synthetic padding rows. Skip empty steps. These constants are starting values. A high count raises the next price. With heterogeneous costs and a global target, compare $q$ against a common price times $f_l/f_{\rm ref}$ and update it from normalized aggregate excess cost. For an upper-bound dual variable project onto the nonnegative axis and keep a separate calibrated intercept. Maintain the existing expert bias using only valid **real** assignments and $C=\sum c_i$. On an all-null step hold the expert EMA and bias, but let the count controller lower its price. When count and identity use different inputs, identity biases cannot directly inflate $K$ in the threshold version.

Freeze weights and fit deterministic thresholds on a **separate training calibration split**. At a fixed layer with fixed input activations, the mean is a monotone staircase in its own price. Calibrate in increasing depth order with previous sites frozen, choose the feasible side of jumps, and report any underspend. A joint depth-wide bisection need not be monotone because later hidden states change. Serving, validation and cached decoding use frozen prices and bias. Report realized FLOPs by domain, worst-case memory, and p95/p99 latency. An OOD budget miss is a result, never permission to discard routes or to borrow a neighboring token's allocation.

## 5. Proposal C · Routing geometry, recovery and depth

The goal of “zero collapse” is to detect and correct preventable failures. A deterministic router seeing identical prefixes cannot guarantee that all experts are used. A guarantee of zero dropped assignments is much narrower and can be proven independently.

### 5.1 A pyramid with a matched reverse control

[DeepSpeed-MoE](https://arxiv.org/abs/2201.05596) studies pyramid-residual expert allocation. Here the proposed V1-MoE keeps the existing shared-width trend and changes the resolution of the routed bank. Early sites get fewer wider experts. Deep sites get more combinations of narrower experts. The hypothesis is that local syntax benefits from integrated features, while later semantic or code decisions can compose more specialized functions. Evaluate it against a reversed schedule with the same multiset of bank shapes.

| Band | Arena layers | Arena $E\times w$, $k$ | Actual Arena shared widths | Flagship layers | Flagship $E\times w$, $k$ | Flagship $s$ |
|---|---|---|---|---|---|---:|
| Early | 2–3 | $12\times288$, 2 | 224, 224 | 2–4 | $24\times864$, 2 | 1,440 |
| Middle | 4–7 | $24\times144$, 4 | 218, 218, 250, 378 | 5–10 | $48\times432$, 4 | 1,428 |
| Deep | 8–9 | $36\times96$, 6 | 404, 404 | 11–13 | $72\times288$, 6 | 1,416 |

| Schedule | Arena stored / active | Flagship stored / active | Mean calls per site | Sum of router outputs, Arena / Flagship |
|---|---|---|---:|---|
| Uniform Top-4 | 25,427,085 / 13,630,605 | 510,419,501 / 160,064,045 | 4 | 192 / 576 |
| Ascending 2, 4, 6 | 25,427,085 / 13,630,605 | 510,419,501 / 160,064,045 | 4 | 192 / 576 |
| Descending 6, 4, 2 | 25,427,085 / 13,630,605 | 510,419,501 / 160,064,045 | 4 | 192 / 576 |

Reverse the **bank and its router debit**, leaving the underlying V1 shared profile in place. Each site still satisfies both equalities. Uniform Top-4 and the two pyramids have equal total logical FFN work, equal mean calls and equal router parameter counts. A dense $M k E$ match mask costs 12.5% more in aggregate for either pyramid since $\mathbb E k^2=18$ versus 16. The reverse control also matches that cost. Do not combine this schedule blindly with Section 4. A cap of four cannot reproduce a deep-site mean of six. Re-solve the weighted budget first.

### 5.2 Remove magnitude as a shortcut, then test curvature

[Chi et al.](https://arxiv.org/abs/2204.09179) motivate hyperspherical routing to study representation collapse. The first Kora ablation keeps the full $d\times E$ matrix. For column $v_i$ of $W$, put $\hat x=x/\max(\|x\|_2,\epsilon)$ and use

$$
\ell_i^{\rm cos}=t_l\langle \hat z,\hat v_i\rangle,\qquad t_l=0.001d.
$$

Random directions have cosine standard deviation about $1/\sqrt d$, so this temperature multiplier approximately matches the initial linear-logit spread at unit RMS. For conversion of an existing checkpoint, calibrate the multiplier from the training distribution of centered logits, then freeze it. Normalize in FP32, cache normalized columns for inference, and keep the load bias outside the softmax. Report norm distributions and raw and biased rank gaps. Changing scale without adjusting the bias-to-gap ratio would confound geometry and load feedback. Under AdamW, monitor tiny column norms because the normalization Jacobian scales inversely with the norm.

The optional curved variant uses the [Poincare ball](https://arxiv.org/abs/1705.08039) at curvature $-1$. Use $x=r_z\hat z$ and $y_i=r_i\hat v_i$ with $r_z=0.9\tanh(\|z\|/\sqrt d)$ and $r_i=0.9\tanh(\|v_i\|/(0.001\sqrt d))$. Reuse column norms so there are no extra learned radii. Define

$$
D_i=\operatorname{acosh}\left(1+
\frac{2\|x-y_i\|^2}{(1-\|x\|^2)(1-\|y_i\|^2)}\right),\qquad
\ell_i^{\rm hyp}=-t_l D_i^2.
$$

Match the centered logit spread on training data before comparing. Evaluate the distance with dot products and norms, clamp negative squared distances from cancellation to zero, and use $\operatorname{acosh}(1+u)^2\approx2u-u^2/3$ near zero to avoid an infinite intermediate derivative. Never materialize $[M,E,d]$. Equal expert radii make **unbiased ranks identical to cosine ranks** for a fixed nonzero input. Softmax weights and biased ranks can still differ. A purported hierarchy must beat both cosine and an equal-radius distance control, show nontrivial radius dispersion, and justify the extra scalar math. Defer this branch until cosine is understood.

**Orthogonal initialization.** For $E\le d$ use the first $E$ columns of a seeded orthogonal matrix times $0.001\sqrt d$ for the router. For each expert use independent orthogonal frames for up and down, each with orthonormal columns if tall or rows if wide. For any shape $a\times b$ multiply the frame by $\sigma\sqrt{\max(a,b)}$ to match entry second moment $\sigma^2$. Choose $\sigma=1/\sqrt{3d}$ for the current uniform up initialization and the width-adjusted $\sigma_D$ for down. Independent frames avoid imposing transpose symmetry. $Ew>d$ makes mutually orthogonal channel sets across all experts impossible. When $w\ge d$, full-rank up subspaces can even coincide. Compare output correlations on identical probe rows in addition to the router Gram matrix.

### 5.3 Distinguish starvation from redundancy

Use detached training observations only. For each layer track assignment share $q_i$, gated mass, gradient RMS per parameter before the optimizer, output energy, support entropy and the effective expert count $\exp(-\sum_i q_i\log q_i)$. A rare expert with large gradients on a specific domain is evidence against indiscriminate revival. A uniform histogram with almost identical expert outputs is evidence against more histogram pressure.

Proposed starting rules for v2 follow. The thresholds are provisional and require validation.

1. **Keep the reference controller as a control arm.** For the v2 arm, use the same relative-load EMA but replace $m_i$ in the bias update by $\operatorname{sign}(m_i)\max(|m_i|-0.10,0)$. Limit the rate to $\min(\eta,0.25\max(g_l,10^{-4}))$, where $g_l$ is a lagged robust estimate of the absolute raw gap between the last winner and first loser at nontrivial decisions. Use a detached on-device histogram over completed steps. Fall back to the calibrated initial logit spread until a gap estimate exists. Keep centering and clipping. A wider deadband allows moderate specialization. Overly small rates can prolong starvation.
2. **Require evidence.** After warmup, accumulate nonoverlapping windows until each contains at least $128E$ valid real assignments and spans at least 16 successful updates. Flag an expert only after three consecutive windows below 5% of uniform share **and** below 10% of median per-expert gradient RMS, with a positive median. Require negligible gated contribution across represented training domains. Empty global windows indicate a count problem. A zero median indicates a layer-wide failure. Neither triggers per-expert replacement.
3. **Try a reversible intervention.** On the next window only, add a rank-only pulse of two lagged gap units to the flagged expert, bounded by the existing bias clip. Track temporary offsets separately so they expire exactly. Apply at most one pulse per layer at a time. Reassess after an unassisted window. Never assign a reserved fraction of the present batch. If a revived expert remains negligible in raw gate mass, increasing rank bias alone cannot fix it.
4. **Escalate only as a separate training arm.** For persistent failures select a well-trained, overloaded donor with strong gradients. Copy its up/down slices into the dead slot, add independent small orthogonal perturbations with 1% relative Frobenius norm, and rotate the copied router direction slightly at the original norm. Reset that slot's router moments, expert momentum, row statistics, usage EMA and transient offsets. Recenter biases. Leave the donor intact and record the event. This can change the function immediately, including when both siblings win. Require fresh evidence of distinct outputs and a BPB recovery after a cooldown. Disable mutation before averaging starts and throughout evaluation or post-training. A failed recovery rejects this arm.

A scalar per-expert bias cannot repel a particular pair independently of other pairs. When counts are healthy but expert outputs remain correlated, measure pairwise cosine on a small common set of training probes, weighted by co-selection frequency. Compare the independent orthogonal start first. As a secondary intervention, choose the next winner greedily by $\ell_i+b_i-\xi g_l\max_{j\in S}\max(0,\hat c_{ij})$, where $\hat c$ is a lagged detached output-correlation matrix and the penalty is zero for an empty prefix. Set $\xi=0$ for the reference and 0.25 for the probe. Preserve raw-logit mixing. This adds $O(E^2)$ state and $O(kE)$ selection work per row. Freeze and export the matrix if used. Reject it if it suppresses complementary co-specialists or merely redistributes counts without improving validation loss.

## 6. Systems analysis for RDNA3, Vulkan and CPU

### 6.1 What zero drop costs today

For $N=2M$ assignments the current device counting sort rounds the mean load up to a multiple of 32 and reserves a worst-case tile envelope

$$
W=32\left\lceil\frac{N}{32E}\right\rceil,\quad
T=\lceil N/W\rceil+E-1,\qquad P_{\rm rows}=TW.
$$

For nonnegative loads $n_i$ summing to $N$, repeated use of $\lceil x\rceil+\lceil y\rceil\le\lceil x+y\rceil+1$ proves $\sum_i\lceil n_i/W\rceil\le T$. The exclusive offsets of rounded loads give disjoint expert ranges. For assignment $j$ to $i$, the number of earlier assignments to $i$ gives its unique rank in that range. The inverse therefore preserves each token and rank even when every token picks the same pair. [`pack_rows`](../../src/moe.rs) builds these ranks with 64-row block scans, fills unused input slots with a dedicated zero row $M$, clamps unused tile owners to a legal index and gathers back only live outputs. A padding gradient must never alias token zero.

The current loop executes **all reserved tiles**, including unused tail tiles. For an extension to fixed $k$, substitute $N=Mk$. At $M=4096$, the following are exact consequences of that generalization. The FP32 match mask occupies $4MkE$ bytes. A single gathered FP32 output tensor in token/rank order occupies $4Mkd$ bytes. The last column charges $6Tdw$ bytes for one logical set of selected F16 up and FP32 down operands across tiles, matching the operand convention of [`planner.rs`](../../src/planner.rs).

| Per routed layer | $k$ | $W$ | $T$ | Physical rows / live | Mask MiB | Gathered output MiB | Tiled weights MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arena $12\times288$ | 2 | 704 | 23 | 16,192 / 8,192 | 0.375 | 8 | 9.70 |
| Arena $24\times144$ | 4 | 704 | 47 | 33,088 / 16,384 | 1.50 | 16 | 9.91 |
| Arena $36\times96$ | 6 | 704 | 70 | 49,280 / 24,576 | 3.375 | 24 | 9.84 |
| Arena $48\times72$ | 8 | 704 | 94 | 66,176 / 32,768 | 6.00 | 32 | 9.91 |
| Flagship $24\times864$ | 2 | 352 | 47 | 16,544 / 8,192 | 0.75 | 24 | 178.45 |
| Flagship $48\times432$ | 4 | 352 | 94 | 33,088 / 16,384 | 3.00 | 48 | 178.45 |
| Flagship $64\times320$ | 4 | 256 | 127 | 32,512 / 16,384 | 4.00 | 48 | 178.59 |
| Flagship $72\times288$ | 6 | 352 | 141 | 49,632 / 24,576 | 6.75 | 72 | 178.45 |
| Flagship $96\times216$ | 8 | 352 | 189 | 66,528 / 32,768 | 12.00 | 96 | 179.40 |

These payload sizes describe individual tensors. Actual memory traffic and simultaneous peak allocations depend on scheduling. FP32 master gathers, casts, scans, temporaries, backward retention and repeated owners add costs. For example, simply writing and rereading the extra 24 MiB of gathered output at Flagship Top-4 costs 48 MiB per layer if it crosses device memory. Across 12 layers this is 576 MiB, or 0.629 ms at the [RX 7900 XTX peak of 960 GB/s](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html). Fusion or cache residency changes that estimate. Fourfold mask growth and doubled output vectors matter even when the tiled-weight column is constant.

For a roofline model apply $\max(F_j/\Pi_j,B_j/\mathcal B_j)$ to each serialized stage $j$ and add launch and synchronization costs. Use measured effective rates separately for F16 up, FP32 down and integer routing. In particular, increasing $k$ leaves logical routed FLOPs $4dkw$ unchanged for the even splits, but a packed forward actually spends $4dwP_{\rm rows}$ per layer on routed projections. A smaller inner width may lower occupancy or waste matrix tiles. A model for first-pass deployment should profile widths 144, 96 and 72 on Arena and 432, 320 and 288 on Flagship. Account for the shared widths as well. Never silently round trainable dimensions.

### 6.2 A genuinely sparse execution path

The first optimization is to separate **allocated capacity** from **executed work**. A naive Dynamic-K generalization reserves $4M$ assignments and projects every padded row. At mean two and $M=4096$ this executes 31,648 rows on Arena and 33,088 on Flagship for 8,192 real calls. Such a kernel would spend about four times the useful routed work.

A compact alternative follows the dropless block-sparse principle of [MegaBlocks](https://arxiv.org/abs/2211.15841). It can use fixed allocation and device-side work counts.

1. Produce stable top IDs, raw mixing weights and live bits in token/rank order. A null has no expert ID for histogram purposes. Treat all-null softmax rows explicitly. Use a short deterministic partial selection with ascending ID ties. Avoid a host sort.
2. Count live assignments per input block and expert. Scan block histograms in order. Within a block add a stable local prefix to the exclusive block offset. This replaces a global $[M,k,E]$ match tensor with $O(Mk_{\max}+E\lceil Mk_{\max}/B_r\rceil)$ storage for block size $B_r$. Accumulate the separate valid-target histogram alongside the physical counts.
3. For a fixed row tile $b$ reserve at most $\lceil Mk_{\max}/b\rceil+E-1$ descriptors. Construct only $\sum_i\lceil n_i/b\rceil$ live tiles. Device-side indirect dispatch or a bounded worker grid with an early exit must skip all inactive tiles **before** gathering weights. Workers read bank offsets directly, caching an owner across consecutive tiles where useful. A fixed-shape Burn fallback remains the reference path.
4. Save an injective inverse for live slots. Null entries map to a distinct zero output or a predicated branch. Never scatter all nulls into a common writable slot. For $N_{\rm live}=0$ issue no routed projections and produce a defined zero routed output and zero counts. Reduce in rank order, and in backward segment repeated owner gradients in FP32 before updating masters. Preserve or exactly regenerate each discrete decision during checkpoint recomputation.

For $b=32$, row padding is bounded by $31E$ beyond the live assignments, independent of skew. At $M=4096$ and fixed Top-4, the resulting bounds are about 4.54% for 24 experts and 9.08% for 48 experts. It does **not** justify copying a whole weight matrix for every 32-row tile. Direct indexing or a grouped kernel is necessary. A hot expert must be divisible into many parallel tiles, and the zero-work path must remain valid even when it receives no rows.

[Cached continuation](../../src/kv_cache.rs) invokes the same expert forward function. At batch-one decode the current dense path evaluates every expert. For the routed sites' FP32 shared, router and full bank matrices this represents 58.719 MiB on Arena V-Stack and 1,560.094 MiB on Flagship per forward if read once. The corresponding selected-only payloads are 13.719 and 223.594 MiB. Build a small-$M$ gathered GEMV or grouped row path before expecting decode savings from any new policy. With independent uniform choices across $B$ rows the expected number of distinct experts is $E[1-(1-k/E)^B]$. Batching improves weight reuse but approaches a full bank read. Real correlated traffic needs a distinct-owner histogram.

### 6.3 Weight bandwidth at batch one

For one selected-only pass through **all routed sites**, count one FP32 router read and one read of each required shared and routed matrix. Exclude all other blocks, KV traffic, activations, metadata, dequantization and cache effects. An ideal Vulkan operand stream with resident F16 up and FP32 down uses

$$
B_{\rm mixed}=\sum_l d[6(s_l+K_lw_l)+4E_l].
$$

Current Burn casts from FP32 masters. A fully FP32 stream uses 8 instead of 6. CPU Flex uses FP32 in automatic precision. A separate hypothetical CPU deployment follows [KORA2's quantizer and tensor layout](../../src/kora2_export.rs). Up rows have $d$ columns and down rows have the FFN width $u$. Each 32-value Q4_0 block uses 16 packed bytes and a two-byte scale. The matrix pair costs

$$
Q_d(u)=18\left[u\left\lceil d/32\right\rceil+d\left\lceil u/32\right\rceil\right],
\qquad B_{\rm Q4}=\sum_l[Q_d(s_l)+K_l Q_d(w_l)+4dE_l].
$$

The formula assumes per-row tail blocks and omits tensor alignment gaps. Router weights stay FP32. These are prospective layouts for new shapes. Current KORA2 validators require Top-2.

| Model and policy | Mixed MiB | At 960 GB/s, microseconds | CPU Q4 MiB | At an assumed 50 GB/s, microseconds |
|---|---:|---:|---:|---:|
| Arena reference / B mean two | 10.313 | 11.26 | 2.010 | 42.15 |
| Arena A, Top-4 | 10.336 | 11.29 | 2.167 | 45.45 |
| Arena A, Top-6 | 10.359 | 11.32 | 2.184 | 45.80 |
| Arena A, Top-8 | 10.383 | 11.34 | 2.482 | 52.06 |
| Arena B, all zero to all four | 3.563–17.063 | 3.89–18.64 | 0.744–3.275 | 15.61–68.69 |
| Arena C, ascending | 10.336 | 11.29 | 2.132 | 44.71 |
| Flagship reference / B mean two | 167.906 | 183.40 | 32.168 | 674.61 |
| Flagship A, Top-4 | 168.117 | 183.63 | 33.269 | 697.70 |
| Flagship A, 11 sites at 64 plus one at 52 | 168.249 | 183.77 | 33.443 | 701.34 |
| Flagship A, all 64 with paired ties | 168.258 | 183.78 | 33.475 | 702.03 |
| Flagship A, Top-6 | 168.328 | 183.86 | 33.737 | 707.51 |
| Flagship A, Top-8 | 168.539 | 184.09 | 34.679 | 727.28 |
| Flagship B, all zero to all four | 76.781–259.031 | 83.87–282.93 | 15.082–49.254 | 316.29–1,032.93 |
| Flagship C, ascending | 168.117 | 183.63 | 33.111 | 694.38 |

Times are payload divided by bandwidth, conditional on a cold single read, with decimal GB/s and binary MiB. The paired-tie row is an idealized lower estimate for 320 logical channels. A real shared-slice layout must preserve identical quantization of the tied channels. Packing six-channel slices separately adds padding and indirection. At width 144 the CPU down row consumes five blocks for 144 values. At 72 it consumes three for 72. At 96 it uses three full blocks. This explains why parameter parity and even a smaller expert do not imply a cheaper quantized model.

Under the original widths, moving one token from $K=2$ to $K=0$ at every site saves exactly the ideal routed bytes that a second token moving from two to four consumes. At mean two the case for Dynamic-K is **better allocation at equal average work**. To claim a speed win, demonstrate a lower mean at matched BPB, better locality, or a more efficient kernel against an equally optimized fixed-$k$ control. On CPU, stream only selected matrices, prefetch in known rank order and measure cache misses and dequantization time. On Vulkan, separate dispatch, packing, expert matmuls, combine and backward from optimizer and attention time.

## 7. A prioritized Arena decision experiment

### 7.1 Controls and order

Use Arena Full V-Stack, unchanged dense widths, identical tokenizer and ordered 1 GiB unique corpus, the same 1K → 2K → 4K curriculum, optimizer, effective batch, precision policy and averaging rule. The [training reference](../../README.md) specifies 8,045 steps and 263,395,946 unique targets. Record actual scored bytes and targets in every arm. Pin the CosineArena schedule explicitly and hold its load rate constant except in the named controller studies. Keep semantic balancing, E2, clipping and copy behavior fixed. Pair common-weight initialization and data order by seed. Use independent random streams for new branches so routing noise cannot advance data or dropout RNGs.

All static rows below have **25,427,085 stored and 13,630,605 active**. The dynamic rows keep the same stored count and target that active count **in expectation**. The priority order is a decision tree. A later branch needs evidence from its control. No row constitutes an experiment result.

| Priority | Arena treatment | Direct comparison and decision |
|---|---|---|
| 0 | Existing $12\times288$, Top-2, then the same weights on compact dispatch | Require unchanged mathematical routes, counts, outputs and gradients within the precision contract. Profile the two paths first. Use the optimized Top-2 cost as denominator. |
| 1 | $24\times144$, Top-4, shared debit 6 | First quality candidate. Compare to optimized Top-2 at equal bytes and wall time. Check routed RMS and softmax concentration before attributing a change to granularity. |
| 2 | $36\times96$, Top-6, debit 12 | Estimate the incremental gain from four to six. Use the width-96 CPU result to separate padding effects from dispatch costs. |
| 3 | Top-4 $22\times160$ and $28\times120$, respective shared changes −69 and +88 | Bracket shared capacity around priority 1. Retain the center if gains are within uncertainty. |
| 4 | Ascending and descending 2/4/6, linear router and original controller | Compare both against uniform Top-4. Require the ascending order to beat the reverse before crediting depth. |
| 5 | Cosine only on original Top-2, then orthogonal router only, then independent expert frames only | Isolate score geometry from initialization. Recheck a winner on the best fixed bank. |
| 6 | Original Top-2 with a MoE-only WSD-style taper, then deadband/rate cap alone, then pulse recovery if indicated | Compare to constant 0.025 on the same domain stream. Hold semantic rate fixed. Only consider mutation or pair penalties for the failure actually observed. |
| 7 | Original bank with forced two, frozen random count projection, learned threshold count, then learned Top-P | Match per-layer mean and compare to priority 0. Use a static count mixture as a negative control for whether context matters. Reject if a random allocation is just as good. |
| 8 | Top-8, odd-$G$ interpolation, curved geometry or combined winners | Open only for a specific unresolved prediction. Hold out Top-8 for the scaling fit. Recalculate budgets before combining mechanisms. |

For a cheaper early read, compare common checkpoints at 10%, 50%, 80% and 100% of the full horizon. A shortened schedule with an early cooldown changes the hypothesis. Use early exits for numerical, capacity or clear cost failures. Reserve quality promotion for the complete data regime. A screening seed such as 4829 can rank candidates. Confirm finalists against a fresh matched baseline with 9059 and at least one additional prespecified seed. A single seed cannot establish replication.

### 7.2 Measurements and failure conditions

**Primary endpoint.** For each domain compute $\mathrm{BPB}_a=\sum_t-\ln p(y_t\mid x_{\le t})/(\ln 2\sum_t \mathrm{bytes}(y_t))$ on exactly matched scored targets. Use the final copy-adjusted distribution. Report the weighted Mix from Section 1.4 and the pooled byte-weighted score separately. Track base-distribution BPB, copy gain, Wiki, rare targets, Code and a separately registered Math slice. Report missing slices as unavailable. Pair documents within domain, resample their loss and byte sums together, recompute domain ratios and Mix, and show paired 95% intervals plus per-seed deltas. For finalists include between-seed uncertainty and use a locked confirmation set or a multiplicity correction for repeated comparisons.

**Allocation endpoint.** For each layer, report the count histogram, $\mathbb E[K]$, $\mathbb E[Kw]$, fraction at the cap, actual aggregate matrix FLOPs, load CV, longest dead streak, marginal and joint entropy, winner/loser gap, assignment mass, gradient and output RMS, and pair similarity. Sample evaluation prefixes across $q$ deciles. For a fixed layer and prefix, force $k$ and $k+1$ using the same ordered IDs, then recompute the affected suffix. Compare paired changes in NLL per extra FLOP, stratifying by domain, copy eligibility and token frequency. Use a separate diagnostic sample and report natural downstream routing changes. High $K$ on hard tokens alone only shows correlation. A positive interaction between $q$ and marginal benefit is evidence for useful allocation.

**Domain-shift endpoint.** Compare an interleaved EN/Cosmo/Code stream with a blocked stream of identical total composition and identical order within each domain. At each boundary record time to recover, peak load skew and the next frozen evaluation score. Measure Wiki and Math only with the precommitted snapshot. Repeat prefix evaluation after permuting unrelated documents, changing following tokens, switching from prefill to cached continuation and varying batch size. Any count or ID change for the same deterministic router input is a failure. Attribute upstream floating-point changes separately and report route flips near ties.

**Systems endpoint.** Report useful and physical expert rows, packed bytes, owner duplication, padding, peak allocator use, host readbacks, kernel time split, training tokens per second, batch-one decode latency and p95/p99 latency for representative mixed batches. Separate cold compilation and warm steady state. Compare an identical backend, dtype, device and precision convention. Use end-to-end time to a fixed validation BPB in addition to the loss at the fixed horizon. A Q4 deployment must remeasure BPB and route stability after quantization.

**Proposed promotion rule.** Before seeing outcomes, select a minimum useful gain and a noninferiority margin. A concrete starting policy is a Mix improvement of at least 0.001 BPB with a paired interval excluding zero, no mean regression above 0.002 BPB on Code or Wiki, a replicated direction across confirmation seeds, and nonnegative gain at matched time. For a speed-only candidate require at least 5% less elapsed time with the upper confidence limit on Mix regression below 0.0005 BPB. For B additionally require realized mean cost within 1% of the matched target on the prespecified mix and report all domain excursions. Flag p99 latency growth above 10% for a separate deployment decision. These margins are proposed experiment criteria. Zero lost assignments, zero forward dependence on unrelated tokens, finite gradients and honest parameter accounting are invariants in every arm.

## 8. Implementation blueprint for the Burn stack

The following changes are prospective. The current configuration and export validators accept only Top-2 for Full.

| Component | Required change | Compatibility boundary |
|---|---|---|
| [`config.rs`](../../src/config.rs) | Introduce one ordered site specification per routed layer with $E_l,w_l,s_l,k_{\max}$, count policy, gain, geometry and optional tying. Resolve V1 widths before applying the router debit. Validate positive widths, legal ranks, site order and both global budgets with checked arithmetic. | Preserve existing presets as uniform fixed Top-2. Replace the Flagship equality `shared + top_k * expert_width == ff` for new profiles with the two explicit ledgers. |
| [`model.rs`](../../src/model.rs) and [`kv_cache.rs`](../../src/kv_cache.rs) | Construct each bank from its site, generalize down initialization and the model visitor's inactive census. Share a single selection routine for full forward and cached continuation. | Return stored, fixed or expected active, realized active and worst-case active distinctly. Count tied parameters once. Keep sampling Top-K and Top-P separate from expert selection. |
| [`moe.rs`](../../src/moe.rs) | Separate scoring, token-local cardinality, stable selection, packing and combine. Carry IDs, live mask, raw weights, inverse and valid counts. Replace literal `2*M`, division by two, two-column reshapes and hard-coded gain. | Keep the two-argmax implementation as the fixed Top-2 oracle. Preserve the dedicated zero row, FP32 reductions, deterministic ties and no target-dependent route selection. |
| [`dynamics.rs`](../../src/dynamics.rs), [`train.rs`](../../src/train.rs) | Allocate per-site state, sum real valid counts and physical work separately across micros, commit new state once per successful step. Keep price, gap, revival and semantic state distinct. | No controller mutation during forward, failed AMP retries, replay, validation or serving. Never zip unequal site lists silently. |
| [`optim_kora.rs`](../../src/optim_kora.rs) | Register router AdamW, bank NorMuon3D and row EMA with actual per-site dimensions. Record shape-dependent learning-rate multipliers and polar grouping. Define event-specific moment resets. | A narrower matrix changes `muon_multiplier`. Include an optimizer sensitivity control if gains correlate with update-to-weight RMS. Keep state snapshots consistent with averaging. |
| [`planner.rs`](../../src/planner.rs) | Replace global expert shape assumptions in validation, momentum, row state and activation estimates. Size scratch buffers for $k_{\max}$ and the largest per-site worklist. Charge retained per-layer tensors across the full graph. | Never allocate against mean load. Track reserved, live and executed rows separately. Protect integer index limits before any dispatch. |
| [`kbin.rs`](../../src/kbin.rs) and [`eval.rs`](../../src/eval.rs) | Version the site list and controller state, preserve physical bank transposes, persist deterministic calibration and RNG conventions, expose per-domain counters. | Exact resume includes EMA, price, gap statistics, temporary pulses, cooldowns and noise schedule. Inference snapshots exclude training-only mutation and noise. |
| [`kora2_export.rs`](../../src/kora2_export.rs), [`kora2_posttrain_export.rs`](../../src/kora2_posttrain_export.rs) | Add an explicitly versioned layout and reader support before exporting nonuniform, tied or dynamic banks. Include score convention, count thresholds, scale, gain, tie policy, bias and any pair penalties. | Fail closed on unsupported readers. Do not write a legacy Top-2 header for a new policy. Validate FP32, mixed and quantized inference separately. |

**Suggested sequence.** First preserve the current route map while making small-row execution sparse and skipping inactive tiles. Next generalize the fixed-count selector and census, then implement the ascending and reverse schedules. Add geometry and telemetry before enabling recovery. Introduce Dynamic-K last, starting with forced-two equivalence and all-null safety. A versioned export follows after the corresponding reader exists.

**Future correctness checks.** Compare against a literal per-token expert sum for outputs, input gradients, bank gradients, selected router gradients and usage. Include exact ties, skew, ignored targets, all-zero, all-four and mixed counts, repeated owners, the 256/257 row path boundary, mixed-precision overflow, recomputation, optimizer retry, save/resume and cached suffix equivalence. Verify $\sum_i c_i=\sum_t v_tK_t$ for validity $v_t$, live inverse uniqueness, no gradient path through padding and zero unreported assignments. For stochastic count gradients compare the expected score estimator against an enumerated five-action toy objective. These are acceptance criteria for a future implementation.

## 9. Recommendation

Start v3.1 with compact dispatch and the exact Top-4 split. It changes support choice substantially while preserving active routed width, expected rows per expert and the full census. The most informative second comparison is ascending versus descending granularity. It holds the shape multiset fixed and asks whether specialized capacity belongs deeper.

Reserve v4.0 for learned count allocation if shared-only rows have small counterfactual cost and hard rows reliably benefit from extra experts. Prefer the independent 11-plus-one Flagship design for a near-64 study. Use tied siblings only when a uniform 64-way layout is itself the research question. Escalate from load feedback to weight replacement only with evidence of persistent starvation. The decision to scale should follow replicated BPB at the measured cost of serving and training the candidate.
