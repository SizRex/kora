# Paper 14. Adaptive early exit for the Kora Hybrid-Loop core

**Kora v4.5 / v5.0 engineering dossier** | Burn 0.22.1 | Full Arena25M and Flagship 510M-A160M

**Status** | Design proposal. Historical training results come from the archived runs. All adaptive results below are calculations, proposed acceptance criteria or hypotheses. No adaptive implementation or benchmark is claimed.

## 1. Decision and evidence

Start with two passes and **carry each layer's write inputs forward from its last executed pass**. A token can stop refining its two residual streams while remaining visible to every later token. For a skipped block, append the already rotated key and already mixed value, or apply the saved DeltaNet write to that pass's own matrix. Advance both causal convolution histories. Skip the query, readout, output projection, routed experts and shared FFN. Every token then takes the ordinary tail exactly once.

This preserves the existing model when every token continues. Sharing the first pass's memory for *all* tokens is a second architecture with a smaller cache. Keep it as a separate experiment. Dense training with one loss per depth teaches the gate. Only a genuinely sparse implementation can recover training time.

### 1.1 What was measured

The [published local summary](../../README.md) reports approximately **65.3K, 45.2K and 34.3K tokens/s** on the RX 7900 XTX for Hybrid, Hybrid-Loop2 and Hybrid-Loop3. Its headline Loop2 differences of **-0.00415 Mix BPB and -0.01050 OOD Wiki BPB** use the rounded **v3.0 V_Stack** control. For engineering comparisons, average the two original `summary.json` files per arm before rounding.

| Archived arm | Effective block visits | Seed 4829 tok/s | Seed 9059 tok/s | Mean tok/s | Mean Mix BPB | Mean Wiki BPB |
|---|---:|---:|---:|---:|---:|---:|
| v3.0 V_Stack | 12 | 58,715.11 | 68,091.57 | 63,403.34 | 1.263711 | 1.645568 |
| Hybrid | 12 | 65,203.62 | 65,320.98 | 65,262.30 | 1.263083 | 1.647955 |
| Hybrid-Loop2-V4A | 18 | 45,513.36 | 44,823.84 | 45,168.60 | 1.259525 | 1.635030 |
| Hybrid-Loop3-V4A | 24 | 34,292.03 | 34,372.18 | 34,332.11 | 1.259907 | 1.639697 |

Sources by seed, in table order, are `control 4829`, `9059`, `Hybrid 4829`, `9059`, `Loop2 4829`, `9059`, `Loop3 4829` and `9059`. The [comparison report](../../../benchmarks/kora_rs_burn_v40_report/comparison.md) omits Hybrid 9059. Its four-domain rows use the best Mix candidate per run. Loop2 selected raw for 4829 and short Power-EMA for 9059.

From unrounded records Loop2 improves on Hybrid by **0.003558 Mix** and **0.012925 Wiki** BPB. Loop3 loses 0.000382 Mix and 0.004668 Wiki against Loop2 on average. Its Mix improves on seed 4829 and regresses on 9059. This motivates a two-pass control. It does not identify which positions benefit.

### 1.2 What an easy token costs

At position $t$ the model has seen $x_{\le t}$ and predicts $y_t=x_{t+1}$. A space, article or closing delimiter in the prefix may precede an ambiguous identifier. Measure incremental loss conditioned on the visible prefix. Never use the next token, its validity or a batch-wide ranking to decide whether to continue. Report categories of the true next token only in retrospective diagnostics.

Use two FLOPs per multiply-accumulate and count the dense linear projections actually specified by [KoraAttention and Relu2Ffn](../../src/model.rs) and [RoutedExperts](../../src/moe.rs). Let $D,H,G,d$ be model width, query heads, KV groups and head width. Let $u_j$ be `block_ff_width(j)`, $m_j$ the routed-layer indicator, $e$ the number of experts, $k$ top-k, $w$ expert width and $\delta_j$ the DeltaNet indicator. Per row and layer, split matrix entries into

$$
P_j=2D^2+2DGd+2D(u_j+m_jkw),\qquad
C_j=DH+m_jDe+2\delta_jDG,\qquad F_j=2(P_j+C_j).
$$

$P_j$ counts Q, KV, output and the shared and selected expert matrices. $C_j$ counts the output gate, router and two DeltaNet gates. This is ideal useful work with zero padding. It excludes mHC, Canon, normalization, attention contractions, state scans, memory, pointer, optimizer and backward. The tied head adds $2DV_{\rm out}$ once in fixed or hard mode.

| Full topology | All stored blocks once, FLOPs | One extra core, FLOPs | One tied head, FLOPs | Extra core / Loop2 block projections | Extra core / Loop2 projections with head |
|---|---:|---:|---:|---:|---:|
| Arena V_Stack | 14,242,816 | 7,725,056 | 8,388,608 | 35.17% | 25.45% |
| Flagship | 181,112,832 | 103,538,688 | 50,331,648 | 36.37% | 30.91% |

An Arena position needing only one pass pays 6 redundant visits out of 18 in Loop2 and 12 out of 24 in Loop3. A position needing two out of three pays 6 out of 24. If hard mean depth is 1.25 or 1.40, respectively 37.5% or 30% of **two-pass core visits** are avoidable before state maintenance. The corresponding fractions of all 18 visits are 25% and 20%. Thus 30-40% is plausible for particular denominators. A corpus-wide fraction of wasted end-to-end FLOPs would require actual exit traces and an implementation cost profile. Measured time per token falls by 30.79% going from Loop2 to Hybrid, which sets a useful scale.

## 2. Source contract and exact parameter budget

### 2.1 The loop that exists today

[`KoraConfig`](../../src/config.rs), [`TrainArgs` and `build_config`](../../src/train.rs) and the `archived Loop2 configuration` identify the winning Arena as `arena_25m(Full, T).with_vstack(true).with_hybrid_deltanet(true).with_loop_passes(2)`. The separate `arena_25m_v4` preset changes widths and experts. The Flagship reference is `flagship_510m(Full, T)` with the same hybrid and loop switches. Its V_Stack variant is listed separately.

Use zero-based stored layers, one-based passes and half-open ranges. For $L$ stored blocks, $a=\lfloor L/4\rfloor$, $b=L-a$, $J=[a,b)$ and $c=b-a$. At fixed depth $R$, visits total $L+(R-1)c$. `with_loop_passes(1)` disables the loop. The legacy `--loop-core` requests at least two passes. Dense takes a different branch without a loop cue.

| Property | Arena25M V_Stack | Flagship 510M |
|---|---|---|
| $D,L,H,G,d$ | 256, 12, 4, 2, 64 | 768, 14, 12, 4, 64 |
| Input rows / output rows / BOS | 16,385 / 16,384 / 16,384 | 32,768 / 32,768 / 0 |
| Prefix, core, tail | [0,3), [3,9), [9,12) | [0,3), [3,11), [11,14) |
| Visits at $R=1,2,3,4$ | 12, 18, 24, 30 | 14, 22, 30, 38 |
| Global GQA layers | 3, 7, 11 | 3, 7, 11, 13 |
| DeltaNet layers / repeated subset | 9 / 4 | 10 / 6 |
| Repeated GQA layers | 3, 7 | 3, 7 |
| Routed sites / experts / top-k / width | 2 through 9 / 12 / 2 / 288 | 2 through 13 / 24 / 2 / 864 |
| Shared widths in $J$ | 224, 224, 224, 256, 384, 416 | 1,440 at all eight sites |
| Static injection / semantic readers | 1, 10 / 3, 6, 9 | 1, 10 / 3, 7, 10 |
| Hidden anchor sites | 0, 3, 6, 9 | 0, 3, 6, 9, 12 |

`is_deltanet_layer` reserves each fourth layer and always the last for GQA. Flagship's last layer breaks a perfectly periodic 3:1 ratio. Both cores are entirely routed. The [earlier design study](09_reasoning_rlvr_and_posttrain_architecture.md) uses different bounds from the current implementation.

In [`KoraModel::forward_inner`](../../src/model.rs) the residual pair is $X=(s_0,s_1)$, two `[B,T,D]` tensors on Flex or one `[B,T,2,D]` tensor in the packed CubeCL branch. `forward_features` returns the final normalized hidden tensor, MoE counts, semantic counts, gate sums and E2 loss. `forward_taps` also needs the same anchor history. Preserve both interfaces.

1. The ordinary pass visits each physical layer once. It reads $0.6s_0+0.4s_1$, routes hidden anchors, applies scheduled Engram and semantic injections, then runs the block. The core boundary occurs immediately after layer $b-1$ and before the first tail layer.
2. On repeat $r=2,\ldots,R$, add $(r-1)\,\text{loop_embed}$ to both streams of continuing rows once at entry. Reuse `layers[j]` through `forward_kora` or `forward_kora_packed`. Use the original `moe_layer_slot[j]` and the saved value-anchor prefix. Repeats skip outer hidden routing, anchor publication, static lookup/injection and semantic readers. Their counts add into the original slots.
3. Run the tail on the selected pair. At the end let $z=b_{\rm out}s_0+(1-b_{\rm out})s_1$ with learned `backout_beta`. For these presets apply `final_norm` to $z-\sqrt{\operatorname{mean}_D(z^2)+10^{-5}}\sum_{i=1}^{3}\text{backout_lam}_{i-1}A_i$, with $A_i$ the pre-route hidden anchors in publication order. The code uses three coefficients. Arena's $A_3$ comes from the chosen tail input. Flagship's $A_3$ is already recorded during the first core pass.

### 2.2 Gate and parameter census

For each reached boundary form $h_t^{(r)}=0.6s_{0,t}^{(r)}+0.4s_{1,t}^{(r)}$. This is a gate feature. Preserve both streams for continuation and the tail. Share one learned RMS gain $\gamma\in\mathbb R^D$, one $w_{\rm halt}\in\mathbb R^D$ and one bias. Use [`rms_norm_3d` and `AmpLinear`](../../src/layers.rs), FP32 throughout the decision.

$$
n(h)=\gamma\odot h/\sqrt{D^{-1}\textstyle\sum_i h_i^2+10^{-5}},\quad
z_{r,t}=w_{\rm halt}^{\mathsf T}n(h_t^{(r)})+b_{\rm halt},\quad
\lambda_r(x_t^{(r)})=\sigma(z_{r,t})\quad(r<R).
$$

The final boundary stops unconditionally. Skip its linear projection. Output shape is `[B,T,1]` per nonterminal depth before squeezing. Initialize gain to one and weight and bias to zero. This starts Loop2 at equal probabilities. At $R=3,4$ it starts with a censored constant hazard of 0.5, which differs from a uniform depth prior.

[`expected_full_counts`](../../src/config.rs) adds $N_\Delta(2DG+G)$ for DeltaNet and $D$ once for the existing cue. The new increment is **$2D+1$** regardless of $R$. Inactive expert weights equal $N_{\rm routed}(e-k)2Dw$ as in `KoraModel::census`. The active census counts unique top-k weights by convention. Repeated visits can select different experts.

| Full preset with hybrid enabled | Delta gates | Cue | Fixed Loop2/3/4 stored / active | Halt parameters | Adaptive stored / active |
|---|---:|---:|---:|---:|---:|
| Arena25M V_Stack | 9,234 | 256 | 25,436,575 / 13,640,095 | 513 | 25,437,088 / 13,640,608 |
| Flagship 510M, base routing | 61,480 | 768 | 510,481,749 / 160,126,293 | 1,537 | 510,483,286 / 160,127,830 |
| Flagship 510M, V_Stack | 61,480 | 768 | 510,490,439 / 160,134,983 | 1,537 | 510,491,976 / 160,136,520 |
| Arena25M Mod-64, separate preset | 9,234 | 256 | 25,379,517 / 13,189,821 | 513 | 25,380,030 / 13,190,334 |
| Flagship Mod-64, separate preset | 61,480 | 768 | 529,078,855 / 163,387,975 | 1,537 | 529,080,392 / 163,389,512 |

The FP32 parameter payload grows by 2,052 or 6,148 bytes, excluding archive metadata, gradients and optimizer state. From a single-pass Hybrid add the cue too, for 769 or 2,305 new parameters. Flagship V_Stack changes static gates, semantic reads, value logits and the pointer by $2(768+3)+3(3\cdot768+9)+108+101=8{,}690$ parameters over base routing.

## 3. Probabilistic depth and the training signal

[Zhu et al., *Scaling Latent Reasoning via Looped Language Models*, Sections 3.2-3.4 and Appendix A](https://arxiv.org/pdf/2510.25741) describe Ouro's conditional hazards, expected per-depth task loss with entropy, a later gate-only phase and cumulative-probability stopping. Their default depth prior is uniform. Their appendix reports weaker outcomes with geometric bias. The middle-only loop, learned RMS gain, copy loss, write policies and prospective calibration target below are Kora choices.

### 3.1 Survival and the decoding rule

Let $R=R_{\max}\in\{2,3,4\}$. Suppress the position index where convenient. Define survival **on entry** to pass $r$ and the exit mass by

$$
S_1=1,\quad S_r=\prod_{i<r}(1-\lambda_i),\quad
p_r=S_r\lambda_r\ (r<R),\quad p_R=S_R,\quad S_{R+1}=0.
$$

Equivalently set $\lambda_R=1$. Then $p_r=S_r-S_{r+1}\ge0$, $\sum_{r=1}^R p_r=S_1-S_{R+1}=1$, and $\mathbb E_p[r]=\sum_{r=1}^R S_r$ by telescoping. For three passes and hazards 0.6 and 0.25, $S=(1,0.4,0.3)$, $p=(0.6,0.1,0.3)$ and the mean is 1.7.

Use `loop_exit_threshold` $q\in(0,1]$ and stop at

$$
d_t(q)=\min\{r:F_{r,t}\ge q\},\qquad F_r=\sum_{i\le r}p_i=1-S_{r+1}.
$$

With $q=0.65$ the example stops at 2. A threshold on $\lambda_r$ would do something different. Compute FP32 log-survival with $\log(1-\lambda)=-\operatorname{softplus}(z)$, $\log\lambda=-\operatorname{softplus}(-z)$ and $\log p_R=\log S_R$. For $q<1$, compare $\log S_{r+1}$ to $\log(1-q)$ with the same tie rule everywhere. Reserve $q=1$ as an explicit force-full override to prevent FP32 saturation from ending a pass early. Force-one is a separate diagnostic. Reject nonfinite gate values.

For a fixed prefix trajectory a uniform random $q$ samples $p$. A single deployment quantile does not. Log both the soft mean and the actual mean $\bar d$ of hard decisions over physical rows, as well as a valid-target mean. A hard threshold can send every token to one depth even with high entropy. All speed tables use actual $\bar d$.

### 3.2 Where each loss is evaluated

A raw core boundary lacks tail processing, DepthBackout and the document pointer. Define a dense reference by saving every $X^{(r)}$ after its core pass. Fork the **same tail weights** at each boundary with a private copy of the pre-tail anchor lists and the common first-pass memory reads. Evaluate all rows in that branch at depth $r$. Each branch produces $H^{(r)}\in\mathbb R^{B\times T\times D}$, a separate pointer history and tied logits $H^{(r)}E_{\rm out}^{\mathsf T}$ with $E_{\rm out}=\text{emb}[0:V_{\rm out}]$. Stream vocabulary chunks. No extra learned heads are required.

For plain next-token prediction the Ouro task is $\sum_r p_{r,t}\operatorname{CE}(\text{logits}^{(r)}_t,y_t)$. For Kora Full use [the existing copy objective](../../src/copy.rs). Let $P_{r,t}$ be the base target probability, $M_{r,t}$ the pointer target mass, and $g_{r,t}$ the enabled copy probability including ConfidenceGuard. Set $g=0$ on disabled rows. For ordinary positive masses the per-row terms are

$$
\ell^{\rm mix}_{r,t}=-\log\big((1-g_{r,t})P_{r,t}+g_{r,t}M_{r,t}\big),\quad
\ell_{r,t}=\ell^{\rm mix}_{r,t}+0.08(-\log P_{r,t})+10^{-4}\operatorname{LSE}(\text{logits}^{(r)}_t)^2 .
$$

Retain the implementation's log-domain zero-mass branch, positive-mass floor, disabled-row path, detached confidence feature, pointer dropout and configured `base_anchor` and `z_loss`. The numbers are the two presets' configuration defaults. Use the live values after any training schedule updates. Held-out BPB uses only mixture NLL with dropout off. Let $v_t$ be `layout.valid_f` times the in-output-range check on the unclamped label, and $N=\max(1,\sum_t v_t)$ with the sum including batch. The proposed dense objective is

$$
\mathcal L_{\rm soft}=\frac1N\sum_t v_t
\left[\sum_r p_{r,t}\ell_{r,t}+\beta_{\rm depth}\operatorname{KL}(p_t\Vert\pi)\right]+\mathcal L_{\rm E2}.
$$

Accumulate E2 once from the ordinary reader set. Arena has one tail reader at 9. Use the deepest branch for that reader's E2 query, semantic load statistics and gate EMA in the dense reference. Flagship's readers all precede the fork. For dense training count all executed core visits and only the deepest tail's MoE statistics. In hard training count only actual visits and the one selected tail. Auxiliary branch costs still belong in timing. Reuse a single sampled Engram mask and a common pointer-dropout mask across branches to avoid rewarding random mask differences. Draw the joint E2 basis once in the existing order.

This is exact expected loss for a local distribution over **uniform-depth prefix trajectories**. It is not the expected joint NLL of independently exiting tokens. Earlier decisions change later states in both the repeated blocks and the tail. Enumerating all hard histories would in general require exponentially many paths. Section 5 measures this discrepancy explicitly.

### 3.3 Expected loss, hidden averaging and calibration

For fixed branch losses let $a_r$ denote the realized row loss or its conditional mean given the gate's information. Holding branch predictions fixed, the task derivative with respect to gate logit $z_j$ for $j<R$ is

$$
\frac{\partial\sum_r p_ra_r}{\partial z_j}
=S_j\lambda_j(1-\lambda_j)
\left(a_j-\sum_{r>j}\frac{p_r}{S_{j+1}}a_r\right).
$$

Indeed $p_j$ increases at rate $S_j\lambda_j(1-\lambda_j)$ while every $p_{r>j}$ decreases at rate $\lambda_j p_r$. Use a reverse conditional expectation recurrence when survival is tiny. With no regularizer, minimizing the linear objective over the simplex places mass on the minimum-loss depths. A unique minimum gives a vertex in the closure. Ties give an entire face. Finite shared sigmoid weights may only approximate these optima.

For a cheaper control take $h_{\rm out}=\sum_r p_r h^{(r)}$. If mixing before the tail, mix **both** streams with identical weights. If mixing final features, use a single tied head. In the latter case, let $l_r$ be the vector of tied logits at branch $r$. With a linear projection and base CE, convexity gives

$$
\operatorname{CE}\!\left(\sum_r p_r l_r,y\right)\le\sum_r p_r\operatorname{CE}(l_r,y).
$$

With target class 1, logits $(0,A,-A)$ and $(0,-A,A)$ each have loss $\log(1+2\cosh A)$, while the equal mixture gets $\log 3$. The gap is unbounded as $A$ grows. Perturb one branch slightly and the averaged solution still has an interior optimum while expected loss prefers the better endpoint. Hence an averaging head can exploit cancellation unavailable at any exit. If features coincide the gate is unidentifiable. The nonlinear Kora tail and copy mixture admit no general Jensen ordering. Even the alternative probability mixture $-\log\sum_r p_r P_r(y)$ rewards a different predictor.

**Sharpness and calibration are distinct.** Expected CE directly prices each executable branch. Neither expected CE nor hidden averaging guarantees calibrated probabilities that a deeper step is useful. For example, on 90% of examples sharing a gate input, depth one may win by 0.01 nat while depth two wins by 1 nat on the other 10%. Expected loss favors depth two even though depth one wins most often. The counterexample establishes a possible failure of representation averaging. It does not imply that all models collapse.

### 3.4 Entropy, compute preference and a second stage

Use a truncated geometric prior with **ratio** $\tau$ and normalize over the finite support,

$$
\pi_r=\frac{\tau^{r-1}}{Z_R},\qquad Z_R=\sum_{i=0}^{R-1}\tau^i,\qquad 0<\tau\le1.
$$

Then

$$
\beta_{\rm depth}\operatorname{KL}(p\Vert\pi)=
\beta_{\rm depth}\left[-H(p)+\log Z_R-\log(\tau)(\mathbb E_p[r]-1)\right].
$$

At $\tau=1$ this is Ouro's entropy term plus a constant. Below one it charges $-\beta_{\rm depth}\log\tau$ nats per extra expected visit. For $\beta_{\rm depth}>0$ and finite fixed losses, the Lagrangian stationarity condition $a_r+\beta_{\rm depth}(1+\log(p_r/\pi_r))+\nu=0$ gives the unique interior solution

$$
p_r^*=\frac{\pi_r\exp(-a_r/\beta_{\rm depth})}{\sum_i\pi_i\exp(-a_i/\beta_{\rm depth})}.
$$

The Hessian on the simplex interior is diagonal with entries $\beta_{\rm depth}/p_r>0$. This discourages both extreme collapses. Large loss differences, saturation and a shared gate can still yield near-point masses. For $R=2$ the optimal first-exit log odds are $(a_2-a_1)/\beta_{\rm depth}-\log\tau$. Start at $\beta_{\rm depth}=0.05$ nat and $\tau=1$. Test $\tau=0.8$ separately, a 0.01116-nat bias per extra pass. Monitor entropy, survival, logit extremes and hard histograms by domain.

Ouro's second stage fits a frozen model's gate to observed marginal gains. Kora needs a label available for the **first** decision. Proposed calibration uses detached *next*-pass improvement $I_{r,t}=\ell^{\rm mix}_{r,t}-\ell^{\rm mix}_{r+1,t}$ to form $Y_{r,t}=\mathbf{1}[I_{r,t}\le\kappa]$ for $r<R$, initially $\kappa=0.005$ nat. Only the loss sees the next branch and target. Fit binary cross-entropy to $\lambda_r$ on reached prefixes with frozen trunk, loads and normal prediction dropout disabled. The population risk at input $h$ is $-u\log\lambda-(1-u)\log(1-\lambda)$ with $u=\Pr(Y=1\mid h,\text{reached})$, minimized at $\lambda=u$. This is a proper score for the stated event under that data distribution. It does not certify performance on shifted prefixes or the globally optimal stopping policy. For $R>2$ record delayed improvements missed by a greedy label. Recalibrate on sampled hard prefixes, reporting Brier score, reliability bins, exit fractions and loss regret. Choose $q$ on a separate calibration slice, then lock it.

## 4. Causal execution of mixed depths

### 4.1 An exact contract for a skipped visit

Fix a batch row, document, physical layer $j\in J$ and pass $r$. Write $a_{r,t}=\mathbf{1}[d_t\ge r]$. Every token enters pass one. A decision after pass $r$ affects only $r+1$ and later. The residual pair of a halted row is the pair at its last **core boundary**, unchanged through all remaining repeats, including cue additions. For $d_t=1$, $X_t^{(2)}=X_t^{(1)}$ and $h_t^{(2)}=h_t^{(1)}$. The eventual tail still transforms it.

There is also a separate layer-local write record $W_{j,r,t}$. This contains the two normalized **pre-convolution** inputs $u^0,u^1$ and the attention memory contribution from that visit. The first is the pre-norm of the `hc0` read. The second is the post-norm of the `hc1` read after the attention residual, including Arena's folded unit-gain tail. Their dimensions are each $D$. Neither is recoverable in general from a single final boundary blend.

| Site | Record in addition to $u^0,u^1$ | State transition even for a halted row in A |
|---|---|---|
| Global GQA | $K^{\rm rot},V^{\rm mix}$, each $[G,64]$ | Append one pair at the original document position. |
| DeltaNet | $k,V^{\rm mix}$, each $[G,64]$, and $\alpha,\beta$, each $[G]$ | Apply one write to this pass's $[G,64,64]$ state. |
| Both Canon filters | Their own $u^i$ | Append raw normalized inputs to the two length-three rings. |

The default **A-carry** convention sets $W_{j,r,t}=W_{j,r-1,t}$ when inactive. Induction copies the deepest executed visit for this physical layer. A first-pass exit supplies pass-one records to every extra visit. A second-pass exit in Loop3 supplies pass-two records to pass three. At one-token decode these are transient scratch rows, released after the last consumer. At batch prefill they are aligned to the original row axis.

An alternative **A-project** recomputes pre-norm and Canon0 on the frozen pair, projects fresh KV and any write gates, omits the attention residual and computes the Canon1 input from the unchanged pair. It still advances both histories, skips FFN/MoE, and has the same cache dimensions. In general the frozen boundary differs from the original layer input. Reprojection defines its own reference and must be trained and evaluated with that convention. A-carry avoids these projections.

### 4.2 Strategy A, independent pass state with frozen carry

**Canon.** For branch $i=0,1$ of layer $j$, let $b_t$ be document start. [`CanonConv`](../../src/layers.rs) is a depthwise four-tap causal filter. For active outputs evaluate

$$
z^i_{j,r,t}=\sum_{\ell=0}^{\min(3,t-b_t)} w^i_{j,\ell}\odot u^i_{j,r,t-\ell}.
$$

Inactive rows still supply their record's $u^i$. This is precisely [`CanonHistory::apply`](../../src/kv_cache.rs) with the same lag guards and pairwise reduction, writing slot `rel % 3` after reading lag three. Packing adjacent active tokens as adjacent times would corrupt the next three reads, even with correct attention caches.

**GQA.** For an active query head $h$ use group $g=\lfloor h/(H/G)\rfloor$. Apply Q/K RMSNorm and document-relative split-half pRoPE to new Q/K. On live rows mix values before publication. For a query at $t'$ the compact grouped attention is

$$
o_{h,t'}=\sum_{s=b_{t'}}^{t'}
\frac{\exp(q_{h,t'}^{\mathsf T} K_{g,s}^{\rm rot}/\sqrt{64})}
{\sum_{u=b_{t'}}^{t'}\exp(q_{h,t'}^{\mathsf T} K_{g,u}^{\rm rot}/\sqrt{64})}
V_{g,s}^{\rm mix}.
$$

The row at $s=t<t'$ remains in the numerator and denominator for every later query in that document. For a carried record, neither rotate the key again nor mix the value again. Append before reading, so the current position remains legal. Preserve the output sigmoid gate and projection for active rows. Omitting even a zero-valued key changes the normalizer.

**DeltaNet.** The contract in [`kernels_deltanet.rs`](../../src/kernels_deltanet.rs) stores $M[d_v,d_k]$. In [`forward_deltanet`](../../src/model.rs), Q and K are projected independently, RMS-normalized, transformed by SiLU and divided by $\max(\|\cdot\|_2,10^{-6})$. There is no pRoPE on this branch. Per group, with $z=z^0_{j,r,t}$,

$$
\alpha=\sigma(W_\alpha^{\mathsf T} z+b_\alpha),\quad
\beta=2\sigma(W_\beta^{\mathsf T} z-\log 3),\quad
P_t=\begin{cases}0&t=b_t\\ \alpha_t M_{t-1}&t>b_t,\end{cases}
$$

$$
M_t=P_t+\beta_t(V_t^{\rm mix}-P_t k_t)k_t^{\mathsf T},\qquad
o_{h,t}=M_t q_{h,t}.
$$

Use FP32 recurrence. A query head reads only its own KV group, as in GQA. On a skipped row, use the carried $k,V^{\rm mix},\alpha,\beta$ and **the destination pass's own** $M_{t-1}$. Recompute the prediction error. Never copy a previous innovation computed against a different state. The read $M_tq$ and residual work are unnecessary at that row. A BOS still writes $\beta Vk^{\mathsf T}$ after clearing the incoming state.

Why copying a whole matrix fails follows from two incoming states $M$ and $M'$ receiving the same record off a reset. Their outgoing difference is

$$
\Delta M_{\rm out}=\alpha(M-M')(I-\beta kk^{\mathsf T}).
$$

For $k=e_1$ and an incoming difference supported on column two, the difference survives multiplied by $\alpha$. A later query with a component on $e_2$ can see it. Replacing pass two with pass one's state would erase information from earlier **active** pass-two rows. Skipping the transition entirely also loses decay and the current write. The map is nonexpansive in the prior state because $\|k\|_2\le1$ and $0\le\beta\le2$. This gives no global BPB bound on a nonlinear network with changing gates.

**Concrete trace.** In one core layer take original positions with depths `[2,1,2]` after a reset. Pass two appends live row 0, carried row 1, live row 2. At row 2 GQA sees all three rows. DeltaNet reads $U(W_{2,2},U(W_{1,1},U(W_{2,0},0)))$ with $U(W,M)$ the update above and indices `(pass, position)`. Both Canon filters read row 1 at lag one. If row 1 is itself BOS, row 0 disappears from all three dependencies.

### 4.3 Strategy B, sparse queries and first-pass memory

Separate the **choice of writes** from **which rows execute expensive computations**. Active-only query, FFN and MoE dispatch works with A as well. B additionally shares first-pass memory at every repeated site, including rows that continue.

- **B-GQA** reads $K_{j,1,s},V_{j,1,s}^{\rm mix}$ for every $s\le t$ in the same document. Compute current-pass Q, output gate and projection for active rows. Keep independent DeltaNet states using A. There is one compact GQA history per physical global layer.
- **B-shared** also defines $M_{j,r,t}=M_{j,1,t}$ for every repeat. Only pass one performs the DeltaNet write. At decode, the current token's pass-one state is already available when its repeats run. Deeper queries multiply that state without updating it. During training or multi-token prefill, a query at $t$ must read **the state at $t$**, never the final state of the batch. Reuse first-pass WY factors, chunk entry states and innovations with new Q, or replay the prefix scan. A single terminal matrix broadcast over time would leak the future.
- Both variants keep separate per-visit Canon histories. For an inactive row use the corresponding raw record from the last active pass. In B-shared the other write fields always come from pass one. Layer-local residuals still evolve for active rows.

The core first-pass write stream is independent of later decisions, so by induction on $t$ these shared reads equal a dense reference constrained to the same writes. They differ from fixed Kora-Loop whenever a deeper live row would have changed K/V or its update. In particular forcing all tokens to $R$ only restores the legacy model under A. The [Ouro project](https://ouro-llm.github.io/) also discusses last-loop cache reuse in decoding. That experiment does not establish equivalence for first-pass sharing in this hybrid recurrence.

### 4.4 V4 depth routing, memory and exact document isolation

**Anchor compatibility.** For V_Stack, compute a hidden anchor from the pre-route blend at each stride-three site and append it *after* that layer's hidden routing. The first pass publishes mixed value anchors only at 0, 3 and 6. With $n_j=\#\{i\in\{0,3,6\}:i<j\}$, use exactly `value_anchors[..va_len_at_layer[j]]` at every repeat. Thus layer 3 sees only 0, layers 4-6 see 0 and 3, and layers 7 onward see all three. No self-anchor enters. For each group the value route in [`DepthRoute::mix_values_multi`](../../src/layers.rs) is

$$
\bar V_g=\sum_{i<n_j}\operatorname{softmax}_i(L_{g,:})A^V_{i,g},\qquad
V_g^{\rm mix}=V_g+\sigma(l_g)(\bar V_g-V_g).
$$

Use the single anchor directly when $n_j=1$, bypass the route for zero anchors, and retain the base model's single V0 and its distinct hidden self-route convention when `vstack=false`. Packed values are `[B,T,G,64]` and the ordinary cache-facing layout is `[B,G,T,64]`. Gather on the token axis in the matching layout. Extra passes consume the saved prefix without publishing new anchors. This matches the physical layer's learned logit width even when its query rows are sparse.

**Memory and copy.** [`SharedSemBank`](../../src/memory.rs) normalizes parameter keys once. Its readers consume the original physical sites and frozen load biases. Engram uses document-relative predecessors with missing-ID sentinels. Flagship layer 10 receives its normal static injection and reader only on the ordinary pass. A hard exit rejoins the dense tail with its pair intact. The final pointer sees exactly one final hidden row per original token, including early exits.

[`DualCopyDoc`](../../src/copy.rs) and [`PointerKvState::mixture`](../../src/kv_cache.rs) use a shifted key from $s-1$ and token/value from $s$. Document column zero cannot be a source. Column one can use the BOS key. A legal source is causal, same-document, non-BOS, nonmissing and has a predecessor. The BOS query disables copy. Preserve the two 32-dimensional heads, `prev_key`, the **uncorrected** alignment `prev_p0`, `prev_n_legal` and the existing confidence guard. Witness uses the previous raw alignment at $(t-1,s-1)$ only for a legal confirmed match with a valid second predecessor. Thus even the training path's physical previous-row shift across a BOS cannot contribute a legal cross-document credit. Never shift over the list of active rows. For a suffix with multiple rows append all pointer projections, even if only the final logits are requested.

**Proof of prefix equivalence.** Define the reference by dense rows with the same A or B transition and a hard mask. Fix weights, load states, arithmetic and dropout draws. Assume all inputs and denominators are finite and illegal attention entries are excluded. Induct on original time within a document, then pass and layer for each time.

1. At row zero or BOS, [`DocumentLayout::build`](../../src/layers.rs) resets relative position, predecessor masks and the causal interval. Start every DeltaNet matrix at zero, clear both Canon rings and reset the pointer. Relative pRoPE starts at zero. A reset makes the incoming DeltaNet adjoints to the prior matrix and decay exactly zero.
2. Given identical legal prefixes, pre-convolution reads and writes match by the layer induction. A appends or advances exactly one record per layer and time. B reads the exact first-pass prefix. Active queries therefore have identical contexts. Inactive stream updates are identities. mHC, anchor mixing, static and semantic reads, routing and halting are token-local given these inputs. Bias updates occur after the optimizer step, outside the forward dependencies.
3. The tail and legal pointer sources now agree at $t$. The induction establishes equality of every selected output for pass-major prefill, token-major decoding and dense masked execution. Stable row packing changes only independent evaluations. No input from a prior document can affect the new document's prediction.

This is exact structural isolation for the specified model. It excludes cross-example optimization statistics such as E2 and future load updates. Floating-point reduction order, finite mask sentinels and threshold ties require separate checks. For a strict kernel, exclude illegal columns before max and sum, zero the empty pointer case and mask unused capacity. A finite additive `-1e9` sentinel in existing paths does not prove a bound for arbitrary unbounded scores. Compare gate margins after AMP conversion and require the same chosen depths in parity fixtures. Align the cached `inject_streams_v3_cached` FP32 path with `inject_streams_v3_cached_amp` when testing AMP parity.

## 5. Strategy C, soft training and hard deployment

C specifies **when** to train or dispatch a row. A or B specifies its **memory semantics**. The Ouro-style dense phase scores all branches with Section 3's loss. The deployed predictor takes the first CDF crossing, maintaining only one committed tail and pointer history. A packed training phase uses the identical hard policy, computes only the selected tail and its loss, and treats the threshold mask as a constant. This is a different optimization objective with a matched deployed forward pass.

### 5.1 How to bound the mismatch

Use the evaluator's [per-domain byte counts](../../src/eval.rs), the same frozen checkpoint and the same teacher-forced rows, without stochastic dropout. Denote by $l_{r,t}$ the dense branch **mixture** NLL in nats, by $p_{r,t}$ its dense gate mass, by $d_t$ the actual hard decision under its own history, and by $\tilde l_t$ its deployed NLL. Add and subtract $l_{d_t,t}$ to get

$$
\tilde l_t-\sum_r p_{r,t}l_{r,t}
=(\tilde l_t-l_{d_t,t})+\sum_{r\ne d_t}p_{r,t}(l_{d_t,t}-l_{r,t}).
$$

The first term includes altered GQA, DeltaNet, Canon, tail and pointer histories, even if the current depth agrees. The second term accounts for selecting a single branch. It also covers decisions shifted by earlier exits because the selected index is the actual one. For a domain with $B_{\rm bytes}>0$ define

$$
C_{\rm history}=\frac{\sum_t v_t|\tilde l_t-l_{d_t,t}|}{B_{\rm bytes}\ln 2},\qquad
C_{\rm select}=\frac{\sum_t v_t\sum_{r\ne d_t}p_{r,t}|l_{d_t,t}-l_{r,t}|}{B_{\rm bytes}\ln 2}.
$$

For a weighted loss over depth, the absolute BPB difference on these windows is at most $C_{\rm history}+C_{\rm select}$. A sufficient check is $C_{\rm history}<0.0005$ and $C_{\rm select}<0.0005$ BPB. Equivalently test their sum directly against 0.001. Record the signed difference as well. A loose upper bound can fail while the measured absolute aggregate gap passes. Do not call such a result certified by this bound. A more conservative selection bound replaces each inner sum with $(1-p_{d_t,t})(\max_r l_{r,t}-\min_r l_{r,t})$.

There is no distribution-free sub-0.001 guarantee from entropy or a threshold. A branch with arbitrarily small predicted target probability has arbitrarily large NLL. Forcing a small soft tail probability need not bound history drift. Calibrate on a disjoint slice, increase $q$ if needed, train on the resulting hard histories and repeat the paired audit on untouched windows. Require a per-domain check including Wiki. The in-domain weighted Mix inherits a common bound by convexity. A finite-sample certificate applies only to its audited set.

### 5.2 The zero-gap implementation target

For packed versus dense **hard** execution, compare the same $d_t$ rule, state convention, weights, arithmetic, input windows and enabled pointer. Section 4 then gives identical predictions in exact arithmetic, hence zero BPB gap. This removes a scheduling discrepancy. The learned predictor may still lag fixed Loop2. Keep three separate reports for soft versus hard, dense hard versus packed hard, and deployed hard versus fixed Loop2. Never substitute a soft expected CE or a training loss including KL for measured held-out BPB.

## 6. Cache accounting at 4,096 positions

### 6.1 What the cache stores

[`KoraKvCache::new` and `trunk`](../../src/kv_cache.rs) build `layers[L]` and, for non-Dense loops, `loop_layers[R-1][c]`. The index for repeat $r\ge2$ and layer $j$ is `[r-2][j-a]`. These are independent `LayerKvState` objects. `KvAppendBuf` allocates lazily and grows in power-of-two buckets starting at 64 up to the context bound. Each GQA visit has `k_rot` and `v_mixed` of shape `[1,G,capacity,64]`. A DeltaNet visit retains `delta_state` of shape `[1,G,64,64]`. Both retain two `CanonHistory` rings. There is one pointer outside both loops.

Count the **logical FP32 trunk payload** for batch one, a full single document and capacity $T=4096$. One MiB is $2^{20}$ bytes. F16 AMP changes projection operands. [`AmpLinear`](../../src/layers.rs) returns FP32, and these append buffers and recurrent states use FP32. Q4_0 describes eligible stored weights in a prospective CPU implementation. It does not divide activation bytes by eight. Use FP32 cache parity for both targets.

$$
K=2TGd\cdot4,\qquad M=Gd^2\cdot4,\qquad d=64.
$$

| Model | GQA bytes per visit $K$ | DeltaNet bytes per visit $M$ | Ordinary GQA / Delta visits | Extra visits per pass | Extra bytes per pass |
|---|---:|---:|---:|---:|---:|
| Arena | 4,194,304 | 32,768 | 3 / 9 | 2 / 4 | 8,519,680 |
| Flagship | 8,388,608 | 65,536 | 4 / 10 | 2 / 6 | 17,170,432 |

Let $g_0,m_0$ denote ordinary GQA and DeltaNet visits, $g_c,m_c$ their core counts and $n=R-1$. Then

$$
B_{\rm private}=B_{\rm carry}=(g_0+ng_c)K+(m_0+nm_c)M,\qquad
B_{\rm GQAshare}=g_0K+(m_0+nm_c)M,\qquad
B_{\rm shared}=g_0K+m_0M.
$$

### 6.2 Exact trunk payloads

| Model | $R$ | Private GQA MiB | Private Delta MiB | Private or materialized A-carry bytes | Private or A MiB | B-GQA MiB | B-shared MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arena | 1 | 12 | 0.28125 | 12,877,824 | 12.28125 | 12.28125 | 12.28125 |
| Arena | 2 | 20 | 0.40625 | 21,397,504 | 20.40625 | 12.40625 | 12.28125 |
| Arena | 3 | 28 | 0.53125 | 29,917,184 | 28.53125 | 12.53125 | 12.28125 |
| Arena | 4 | 36 | 0.65625 | 38,436,864 | 36.65625 | 12.65625 | 12.28125 |
| Flagship | 1 | 32 | 0.625 | 34,209,792 | 32.625 | 32.625 | 32.625 |
| Flagship | 2 | 48 | 1.000 | 51,380,224 | 49.000 | 33.000 | 32.625 |
| Flagship | 3 | 64 | 1.375 | 68,550,656 | 65.375 | 33.375 | 32.625 |
| Flagship | 4 | 80 | 1.750 | 85,721,088 | 81.750 | 33.750 | 32.625 |

At $R=2$, sharing both memory types saves 39.82% and 33.42% against private Loop2. The pure GQA component falls by 40% and 33.33%. The full-GQA single-pass baselines are 48 and 112 MiB. A-carry has the same dense KV capacity at every exit rate. B-shared still reads the visible history for every active query.

**Other state.** Two three-entry histories cost $24D[L+(R-1)c]$ bytes with compact FP32 rows, including 110,592 and 405,504 bytes at Loop2. One pointer's K and V are each `[1,2,T,32]`. Add `prev_key[2,1,32]`, `prev_p0[1,2,T]` and one FP32 count, totaling $4(128T+64+2T+1)=2{,}130{,}180$ bytes. These logical sizes exclude backing-storage retention by views, allocation overhead, tokens, RoPE tables, model-dependent normalized keys, host output buffers and kernel workspace.

A transient FP32 carry record with both raw inputs and transformed writes across the core costs $4[c(2D+2Gd)+2Gm_c]$ bytes per token, 18,496 or 65,728. Materializing it for all 8,192 Arena microbatch rows costs 144.5 MiB before gradients. Prefer views of existing activations and one record per layer reused across successive passes. A compact GQA alternative stores only live rows at each repeat and uses a last-live-pass map. Its ideal extra payload is $g_cK(\bar d-1)$ over the single-pass GQA baseline for a full document, plus indices, capacity padding and **all** private matrices. This requires an indirect attention kernel. The current append buffer cannot realize those savings.

## 7. Throughput and latency models

### 7.1 Training on the RX 7900 XTX

[`run_train`](../../src/train.rs) reports successful valid targets divided by synchronized steady seconds after warmup. Retries consume time. Attempted positions and logged nominal tokens are different counters. Fit reciprocal time to the two-seed means from Section 1. In microseconds per valid target,

$$
t_1=10^6/65{,}262.30=15.32278,\quad
t_2=10^6/45{,}168.60=22.13927,\quad
\Delta=t_2-t_1=6.81649.
$$

The measured third-pass increment is 6.98798 microseconds per valid target. Linear extrapolation predicts 34,535 tok/s at three passes versus 34,332 observed. This checks the fixed-depth scale and says little about sparse efficiency.

For Loop2 let $f$ be the fraction of extra-pass time still paid for a halted row, and $o$ the added gate, packing and synchronization overhead as a fraction of fixed Loop2 time. The modeled sparse cost is

$$
t_{\rm packed}=t_1+\Delta[(\bar d-1)+f(2-\bar d)]+o\,t_2,\qquad
v_{\rm packed}=10^6/t_{\rm packed}.
$$

Use $f=o=0$ as an ideal reference. For A assume $f=0.20$, $o=0.03$ for writes, serial scans, masked work and partially filled expert tiles. For an optimistic B-shared scenario use $f=0.08$, $o=0.03$, keeping the active-pass cost unchanged for simplicity. These assumed fractions parameterize the sensitivity analysis. Derive them later from forced-depth microprofiles. A dense mask after executing every block has $f=1$ before charging extra heads.

| Actual hard mean depth | Loop2 rows continuing | Ideal tok/s | A microseconds/target | A sparse tok/s | B sparse tok/s | A whole schedule tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1.25 | 25% | 58,731 | 18.714 | 53,437 | 55,248 | 49,044 |
| 1.40 | 40% | 55,404 | 19.532 | 51,199 | 52,519 | 47,427 |
| 1.60 | 60% | 51,513 | 20.622 | 48,491 | 49,273 | 45,430 |

The last column assumes the first 15% of targets cost an average $1.35t_2$ for the dense and calibration phases, then 85% cost $t_{\rm packed}$. Compute $10^6/(0.15\cdot1.35t_2+0.85t_{\rm packed})$. The initial multiplier is a scenario to replace with measurement. Dense soft Loop2 has $3+2\cdot6+2\cdot3=21$ Arena block visits plus two pointers and two tied heads, compared with 18 and one each in fixed Loop2. A dense soft-only run cannot claim the sparse rate.

At $\bar d=1.40$ a halt fraction of 0.60 yields time savings precisely when $o<0.60(1-f)\Delta/t_2$ in this model. For A this allows about 14.8% overhead in the sparse phase. A target of 60K tok/s requires $\bar d\le1.1972$ even with ideal linear skipping, unless other costs are reduced. At deeper caps sum each extra pass's measured incremental time times its actual active fraction plus the residual cost on inactive rows. A single mean cannot identify per-pass occupancy or padding.

### 7.2 CPU Q4_0 and Vulkan F16, batch-one 4K decode

The [static-shape decode table](../../README.md) reports Arena Vulkan F16 at 68.04, 67.32 and 65.14 tok/s for prompts of 64, 256 and 1,024 tokens. It does not supply a 4K Hybrid-Loop2 baseline. [`kora2_export.rs`](../../src/kora2_export.rs) specifies a Q4_0 storage policy. The [CPU engine](../../../kora_rs_v27/src/engine.rs) is a separate runtime. A compatible adaptive CPU port and a versioned export contract are prerequisites. Do not reuse throughput from another model as this model's baseline.

Model the step that brings a single live document to 4,096 positions, before any eviction. At a 4,096-token context cap the next token can trigger a full live-document rebuild in `append_window`. Time those rebuilds separately and include their frequency in sustained-generation results. Use a bandwidth-dominated proxy with one read of the selected matrices per token. For a set of layers sum $P_j,C_j$ from Section 1 to obtain $P,C$. Let $g,m$ count GQA and recurrent visits. The active traffic estimate in bytes is

$$
A(P,C,g,m)=b_w P+4C+8Gd(T+1)g+8Gd^2m+32D(g+m).
$$

For reproducibility, $(P,C)$ over all stored layers and over the extra core respectively are $(7{,}075{,}328,46{,}080)$ and $(3{,}833{,}856,28{,}672)$ on Arena. On Flagship they are $(90{,}144{,}768,411{,}648)$ and $(51{,}511{,}296,258{,}048)$. The last three terms represent a GQA prefix read plus current write, one matrix read and write, and two Canon histories each reading three rows and writing one. Count the two query-dependent GQA contractions against one K and one V scan. Ignore cache-line reuse, score buffers, expert padding beyond Q4 blocks, routing metadata, semantic lookup, pointer projections, launch stalls and quantization arithmetic. This is a relative cost model.

- For CPU, `encoded_byte_count` uses $n=\text{rows}\lceil\text{cols}/32\rceil$ blocks, `aligned64(16*n) + 2*n` bytes per eligible tensor. Use $b_w=18/32$ and account for Arena L1's 443-wide down projection by adding $256(448-443)=1{,}280$ padded slots once. The counted matrices have aligned packed spans. The tied output projection uses Q4_0 for this CPU model.
- For Vulkan, $b_w=2$ assumes resident F16 matrix operands. FP32 masters and on-demand casts can cost more. The actual [`generate::linear_logits`](../../src/generate.rs) uses FP32, so charge four bytes per output-head weight. Both proxies keep FP32 router and control matrices, recurrent state, GQA and pointer KV.

Let $B_0$ be ordinary-layer traffic plus the above padding, one $D V_{\rm out}$ head and $8\cdot64T$ pointer KV bytes. Let $B_1$ be one active extra core. For A a stopped token still reads its per-layer records, writes Canon rings and GQA rows, and updates the DeltaNet matrices. The resulting proxy is

$$
B_s=4[c(2D+2Gd)+2Gm_c]+8Dc+8Gdg_c+8Gd^2m_c.
$$

| Model and operand policy | $B_0$ bytes | $B_1$ bytes | $B_s$ bytes | Modeled added latency fraction $\eta$ |
|---|---:|---:|---:|---:|
| Arena CPU Q4_0 | 21,895,472 | 10,973,184 | 294,976 | 0.02 |
| Arena Vulkan F16 | 46,483,456 | 16,484,352 | 294,976 | 0.05 |
| Flagship CPU Q4_0 | 103,823,360 | 47,771,648 | 905,408 | 0.02 |
| Flagship Vulkan F16 | 319,913,984 | 121,819,136 | 905,408 | 0.05 |

For A, estimate speedup against each backend's own fixed Loop2 as

$$
\text{speedup}=\frac{B_0+B_1}{B_0+(\bar d-1)B_1+(2-\bar d)B_s+\eta(B_0+B_1)}.
$$

| Actual hard mean | Arena CPU Q4_0 | Arena Vulkan F16 | Flagship CPU Q4_0 | Flagship Vulkan F16 |
|---:|---:|---:|---:|---:|
| 1.25 | 1.288x | 1.167x | 1.269x | 1.184x |
| 1.40 | 1.212x | 1.116x | 1.198x | 1.129x |
| 1.60 | 1.124x | 1.056x | 1.116x | 1.063x |

Multiply a matched fixed rate by the factor, or divide matched latency by it. The $\eta$ assumptions model a larger dispatch penalty on Vulkan. A blocking scalar download for every decision can exceed the entire modeled saving. Current `KoraKvCache` synchronizes for the final distribution. A device-side mask followed by full GEMMs saves no launches. Prototype an explicit CPU branch, measure the Vulkan host-branch penalty separately, then consider device-side indirect dispatch or persistent kernels with static buffers. Report prefill and continuation separately, including p50 and p95 latency, context buckets, synchronization count and physical work. At batch sizes above one the slowest token can determine the cost of the whole launch.

## 8. Burn 0.22.1 implementation blueprint

The following changes are proposed against [the project dependency](../../Cargo.toml). Names introduced below are design interfaces. No new flag is available in the present binary.

### 8.1 Configuration, model construction and optimizer

Extend [`config.rs`](../../src/config.rs), [`main.rs`](../../src/main.rs) and [`train.rs`](../../src/train.rs) together. Resolve effective loop depth before validating adaptive flags. Use one validated policy across training, evaluation, uncached generation and `KoraKvCache`. Reject unsupported modes explicitly before allocating tensors.

| New field | Rust type and initial value | Meaning |
|---|---|---|
| `loop_exit_mode` | `LoopExitMode::Fixed` | Proposed variants `Fixed`, `Soft`, `Packed`. Soft and Packed evaluate with hard CDF exits unless an explicit diagnostic asks for branches. |
| `loop_write_policy` | `LoopWritePolicy::Carry` | Proposed variants `Carry`, `Project`, `ShareGqa`, `ShareAll`. |
| `loop_prior_beta` | `f64 = 0.05` | Nonnegative finite KL weight, equal to $\beta_{\rm depth}$. |
| `loop_prior_tau` | `f64 = 1.0` | Geometric ratio in $(0,1]$. |
| `loop_exit_threshold` | `f64 = 0.5` | CDF threshold in $(0,1]$, with 1 reserved for forced full depth. |
| `loop_gain_margin` | `f64 = 0.005` | Finite nonnegative calibration margin in nats. |
| `loop_soft_steps`, `loop_gate_steps` | `usize`, both zero for Fixed | Numbers of successful updates in the initial phases. |
| `halt_norm` | `Option<RmsNorm>` | Model-only, gain `[D]`. |
| `halt_gate` | `Option<AmpLinear>` | Model-only, weight `[D,1]` and bias `[1]`. |

Use kebab-case CLI names such as `--loop-exit-mode packed --loop-write-policy carry --loop-passes 2`. Existing `loop_passes` remains the only depth cap. Preserve Fixed defaults and legacy flags. Initially require Full, hybrid, $R\in\{2,3,4\}$ and `mtp_weight=0` for adaptive runs. Keep the existing MTP/remat exclusion. Support the actual Mini layout in reference fixtures without assuming a 64-wide head. Check the threshold after the FP32 cast to catch underflow and unintended rounding to the force-full value. Validate the phase counts against the schedule horizon. Ignore training-only fields in fixed inference. Persist the resolved model policy as skipped non-parameter metadata where required by Burn's module derive, like `heldout_precision`, and keep the two trainable modules visible to module visitors.

Suggested construction and boundary calculation in [`model.rs`](../../src/model.rs), using the file's current imports and a proposed boolean `adaptive`,

```rust
let halt_norm = adaptive.then(|| RmsNormConfig::new(cfg.d).with_epsilon(EPS).init(device));
let halt_gate = adaptive.then(|| AmpLinear::zeros(cfg.d, 1, true, device));

fn halt_logits(&self, s0: &Tensor<3>, s1: &Tensor<3>) -> Tensor<2> {
    let h = s0.clone() * 0.6 + s1.clone() * 0.4;
    let x = rms_norm_3d(self.halt_norm.as_ref().expect("adaptive norm"), h);
    self.halt_gate.as_ref().expect("adaptive gate")
        .forward_3d(x, AmpPrecision::F32)
        .squeeze_dim::<2>(2)
}
```

Use `streams_blend_cube` for the packed counterpart. Do not initialize any new random tensors when adaptive mode is disabled. Increment `expected_full_counts` by $2D+1$ only if the two modules are constructed. Confirm `census()` sees the same total. Extend `zclip4_bucket_map` and the explicit registration in [`Optim510M::new`](../../src/optim_kora.rs). Register all three parameter IDs with `ParamRole::AdamW`, group `"scalar"`, multiplier 1 and weight decay 0 for the first trial. This group maps to `TrunkAdam` in `zclip_bucket_for`. Leave the existing cue's role unchanged. Omitting optimizer metadata can silently skip a parameter in `Updater::map_float`. During gate-only updates skip trunk parameters, moments, regularizer mutations and load commits. During hard updates freeze the gate parameters and their optimizer state explicitly. A zero gradient alone can move a parameter with momentum.

### 8.2 A shared execution plan for training and inference

Extract a boundary structure from `forward_inner` holding streams, immutable prefix reads, a branch-local hidden-anchor vector and stack, saved value-prefix lengths, physical MoE slots and the current write records. Keep ordinary-layer scheduling and repeat-only scheduling separate. Provide a training-only `forward_depth_branches` iterator so the normal five-result `forward_features` interface never ambiguously returns an averaged hidden state. Use the same hard path for `forward_taps`, evaluation and uncached generation.

```text
ordinary layers [0,b) -> X, anchor lists, slot map, per-layer records W
survival = ones([B,T])
active = all physical rows
for r in 1..=R
    if r > 1
        add (r-1) * loop_embed to both streams of active rows only
        for each physical j in [a,b)
            read the saved value-anchor prefix for j
            build live u0, merge inactive u0 records, advance Canon0
            build live writes or select shared pass-one memory
            append all required KV rows or scan all required state writes
            gather active queries at their original positions and read context
            apply hc0 residual on active rows
            build live u1, merge inactive u1 records, advance Canon1
            dispatch shared FFN and top-k experts only on active rows
            apply hc1 residual and scatter to the original pair
            update live records and add valid counts to the physical slot
    if soft training
        fork a private tail from X and emit this branch's per-row loss
    if r == R
        assign remaining survival to R and finish the core
    otherwise
        update log-survival and exit mass from the gate at X
        in hard mode remove rows crossing the CDF threshold
in hard mode run ordinary layers [b,L), backout, final norm and pointer once
```

Dense soft training keeps all rows live. A hard all-exited batch still owes future cache writes on incremental decode. In stateless full-sequence training one may skip an entire remaining pass only when it has no consumers, no future continuation and no auxiliary read. Empty expert calls must produce zero counts without invoking zero-size kernels.

For [`kv_cache.rs`](../../src/kv_cache.rs), split `step_kora_block` into record, write, read and residual stages. Provide an append-only Canon method for inactive rows, a write-only recurrent step corresponding to `gated_deltanet_recurrent_step`, and a read-only GQA path that never appends twice. `trunk` must save ordinary records while computing `layers`, then update `loop_layers` with the destination state. Keep the existing outer vector lengths and shape assertions. For B leave unused buffers unallocated and borrow first-pass views for shared memory. Preserve `append_full`'s valid length and avoid retaining views across the next append.

- `clear_document` clears all ordinary and repeat states, pointer state, pending records and any per-row depth metadata. `reset` also invalidates cached semantic keys, table RMS, prefix and precision. Preserve `append_window` semantics for internal BOS and sliding-window eviction. If eviction changes the origin of the live document, rebuild its retained suffix and recompute decisions.
- `prefill_or_continue` currently reuses an exact prefix at matching precision. Add policy identity including $R$, threshold, write convention, model revision and load-state revision, or force reset whenever any changes. Invalidate `last_out` as well. Keep one stream per cache.
- A simple correctness path handles adaptive prefill token by token with identical state transitions to decode. A later batched path uses original positions and triangular masks, including for a single gathered query inside a longer prefill. The existing `causal_context` shortcut for one row assumes that it is the last live token. It is unsafe for an arbitrary compacted query. Never pass a final DeltaNet matrix to earlier queries.

### 8.3 Sparse dispatch, analytic loss and gradients

Implement a dense masked reference before changing [`kernels_flash.rs`](../../src/kernels_flash.rs), [`kernels_deltanet.rs`](../../src/kernels_deltanet.rs) or [`moe.rs`](../../src/moe.rs). Then compact in stages.

1. Stable-scan `active[B,T]` to original flat row IDs $i=b_{\rm row}T+t$. Keep dense clocks for KV, document IDs, relative positions, gates and both Canon histories. Gather `[N_live,D]` after Canon1, compute the shared FFN and route only those rows. Either reshape to `[1,N_live,D]` with a dedicated validity tensor or extract a row-only helper from `RoutedExperts::forward`. Do not reuse a mismatched `DocumentLayout`. Scatter back to the untouched stream pair. Preserve top-k tie-breaking, scaling, expert padding and zero-drop dispatch.
2. Keep `layout.valid_f` for statistics and loss only. The valid routed count at a core site must sum to $k\sum_{r,t}a_{r,t}\,\text{valid_f}_t$. Pad unused device slots with a separate occupancy mask that excludes outputs, gradients and counts. Use GPU-side prefix sums and fixed capacity buckets. Running all padded GEMMs still costs time. Instrument actual tile counts, inactive fraction and routing imbalance.
3. For sparse GQA dispatch, gather Q into `[N_live,H,64]` and use the original batch, time, document start and physical KV index for each query. The existing dense flash interface assumes a common time axis. Add indexed query bounds and matching backward, or keep Q dense as the initial baseline. Accumulate K/V gradients from all legal active queries.
4. DeltaNet retains `CHUNK=32`, original `doc_i32` and FP32 WY preparation and state scans. For A merge live and carried write tensors before scanning. A correctness path runs the existing dense readout with dummy inactive queries and zero read adjoints. Only a separate indexed readout saves that work. For B-shared reuse pass-one chunk factors and accumulate adjoints from all repeat queries before the write backward. The existing single-output call does not expose these factors.
5. For A-carry, $W_r=a_r W_r^{\rm live}+(1-a_r)W_{r-1}$ denotes a hard select. Route its gradient to its selected source, including both Canon inputs, prior transformed KV and DeltaNet gates. A carried row can get gradients from later active queries. Do not detach first-pass writes, value anchors or the identity stream path. Use selection rather than multiplying a nonfinite inactive branch by zero. In A-project backpropagate through the fresh projections instead.

The ordinary trainer uses [`copy_ce_loss_and_grads_chunked`](../../src/copy.rs) and a gradient proxy in `run_train`. The existing reduced `CopyCeMetrics` cannot be multiplied by a mean gate. Add a weighted sibling returning detached, unweighted per-row losses `[B,T]` and partials with row coefficient $v_tp_{r,t}/N$. Preserve the original denominator even when one branch gets little mass. Keep FP32 reductions, ignored-row handling, the current AMP unit-scale convention and `ce_chunk`. Apply the row weighting before reducing the embedding and guard gradients. Extend the fused [`kernels_ce.rs`](../../src/kernels_ce.rs) path only after the reference matches. The product rule is

$$
d\mathcal L_{\rm task}=\frac1N\sum_{r,t}v_t
\big[\operatorname{stop}(p_{r,t})\,d\ell_{r,t}+
\operatorname{stop}(\ell_{r,t})\,dp_{r,t}\big].
$$

For the first term retain the proxy contractions with `dh`, `demb_lm`, `d_pre_gate`, `d_target_mass` and `d_guard_weight`. Sum tied-head contributions before combining with the embedding lookup gradient. For the second term differentiate the live probabilities against detached per-row losses plus the live KL. Scale that gate proxy and E2 once by `amp_scale * valid_micro / valid_global`. The analytic partials already include that scale. Report unscaled task, KL, E2 and depth statistics separately. Handle all-ignored rows before gather and log operations. A hard packed update uses the ordinary one-head loss and E2 with fixed mask, with no fictitious gradient through the discrete comparison.

### 8.4 Checkpointed replay

[`remat.rs`](../../src/remat.rs) currently performs an untracked `Sweep::checkpoints` over `model.layers.iter().enumerate()`. `Tape.inputs` stores one pair and optional MoE site per physical layer. `Sweep::replay` walks those entries in reverse and infers anchor producers from the enumeration index. Neither sweep expands the loop or applies `loop_embed`. [`run_train`](../../src/train.rs) selects that path for `grad_ckpt` and currently checks the MTP conflict. A looped manifest alone cannot establish that its repeats ran.

**First safeguard.** Preserve the existing single-pass path. Until replay is extended, fail preflight for effective depth above one with `--grad-ckpt`, including fixed loops. Do not silently train a shallower graph. The archive-backed Arena baseline has `grad_ckpt=false`.

**Replay design.** Use an ordered visit tape with physical index, pass, kind (ordinary, cue, repeat, boundary, tail), physical MoE slot, stream input, read indices, publication flags and compact mask or original row IDs. Record the chosen hard trajectory once. Maintain the existing inner-tensor and `leaf` discipline, including checkpoint strategy. Replay one block graph at a time.

- Ordinary visits use `Sweep::layer`. Repeat visits call the repeat-only block path with the saved anchor prefix. Never pop hidden or value entries at a repeat. Track the producer of each carried input and accumulate its adjoints just as `ReadGrads` tracks anchors. Preserve reset barriers in both directions.
- A cue node contributes $(r-1)\sum_{t:a_{r,t}=1}(\bar s_{0,t}+\bar s_{1,t})$ to `loop_embed`, where bars denote upstream adjoints across batch and time. The frozen pair receives identity gradients. Gate boundary nodes accumulate both gate and state gradients. Shared layer weights accumulate into the same `ParamId` via `accumulate_grads`.
- For soft mode replace the single `FnOnce` head contract in `run` with a separate branch-aware path. Store the small per-row losses and gate values, replay each private tail into its own boundary and the shared read accumulators, then reverse the core with all incoming boundary adjoints. Recreate E2 once, replay the identical Engram lookup and pointer mask, and combine tied embedding gradients once. Until that branch graph exists, keep soft remat disabled.
- Use `derive_micro_seed`, successful-step phase selection and identical mask decisions under AMP retry and resume. Never reselect rows with a numerically different threshold during replay. Compare all parameter gradients, losses, usage and one optimizer update against the full graph before enabling the combination.

### 8.5 Archive and resume compatibility

Use [`visit_pytorch_weights`, `pytorch_weight_shapes` and `load_pytorch_weights_strict`](../../src/kbin.rs). The outer visitor adds `weight:`. Register the following shapes only for adaptive modules, retaining the existing cue.

| `KbinArchive` key | Burn shape | Archive shape and payload | Writer and reader |
|---|---|---|---|
| `weight:loop_embed` | `[D]` | `[D]` F32 | Existing `push_f32` / `load_param_1d` |
| `weight:halt_norm.weight` | `[D]` | `[D]` F32 | `push_f32` on gamma / `load_rms` with prefix `halt_norm` |
| `weight:halt_gate.weight` | `[D,1]` | `[1,D]` F32 | `push_linear` / `load_linear` with prefix `halt_gate` |
| `weight:halt_gate.bias` | `[1]` | `[1]` F32 | Same linear helpers, vector bias |

Reject extra halt keys on a fixed model, missing subsets on an adaptive model, transposed or scalar-bias shapes, dtype errors and nonfinite control tensors before replacing any parameter. Preserve `ParamId`. A separately named warm start from fixed Loop2 may initialize only the new modules and fresh optimizer state. It is never a resumable adaptive checkpoint.

For a proposed standalone adaptive archive include `meta:loop_policy_v1` as I32 `[3]` containing version 1, $R$ and policy code (0 Carry, 1 Project, 2 ShareGqa, 3 ShareAll), and `meta:loop_exit_threshold` as F32 `[1]` with the effective threshold. Check them before loading and allow only an explicit logged inference threshold override with cache reset. Write metadata outside the float parameter visitor using the archive writer. Validate, copy or regenerate it separately across streaming saves, snapshots, Power-EMA and Tri-SWA so integer metadata never enters an average. Keep fixed archives byte-schema compatible. Reject unsupported adaptive exports in `kora2_export.rs` and unported consumers until the CPU format records hybrid layers, cue, gate and policy.

Extend `TrainArgs::create_logger`, `manifest` and `validate_manifest`. Bind the existing effective `loop_core`, `loop_passes` and `hybrid_deltanet` plus exactly nine adaptive entries in `state_manifest.json`,

```json
{
  "loop_policy_version": 1,
  "loop_exit_mode": "Packed",
  "loop_write_policy": "Carry",
  "loop_prior_beta": 0.05,
  "loop_prior_tau": 1.0,
  "loop_exit_threshold": 0.5,
  "loop_gain_margin": 0.005,
  "loop_soft_steps": 60,
  "loop_gate_steps": 30
}
```

This is an additive fragment. Use the current 30 fields plus these nine for the adaptive schema. Match exact field sets, reject unknowns, duplicates, partial groups, invalid numbers and mismatches. Parse finite f64 configuration values with round-trip serialization and use a single validated FP32 conversion for the gate. Derive phase from `completed_step` and the two counts. Reject manifest-less adaptive resume, including the legacy flat fallback. Preserve valid 30-field fixed states and the existing older fixed migrations only when adaptive mode is off. Save raw model and loads with matching optimizer moments, scaler and dataset cursor under the existing generation publication protocol. Verify resume at both phase boundaries. A separately tuned deployment threshold belongs to a frozen inference configuration, without rewriting the training record.

## 9. Arena25M experiment and promotion protocol

### 9.1 Correctness and cost checks before any long run

These are proposed checks for implementation work. The initial comparison is CPU-only reference versus CPU-only reference. For a later authorized hardware study, profile the optimized path before budgeting training. Use a single local GPU process and obtain separate approval for every arm.

| Check | Required comparison | Proposed pass condition |
|---|---|---|
| Distribution | $R=2,3,4$, extreme logits, final mass, threshold equality, ignored targets | Nonnegative finite mass, FP32 sum error at most $2\cdot10^{-6}$, exact final stop and zero masked contributions |
| Legacy identity | A forced full versus fixed, A forced one versus same weights with repeats bypassed | Identical executed slots and legal sources, FP32 maximum probability and copy-weight errors at most $10^{-5}$ |
| Memory semantics | Alternating shallow/deep, all shallow, late continuation after a long shallow span, B versus its constrained reference | Per-visit KV lengths equal document length where allocated, correct ring contents, prefix matrix and output agreement |
| Document isolation | Change everything before the last BOS, including exit depths, with identical suffix | Identical suffix decisions, outputs and legal sources under deterministic same-path execution, zero cross-reset input gradients |
| Pointer | Repeated bigrams, two witnesses, input-only BOS, absent matches, changed previous depth | Compare shifted keys, raw alignment, legal counts, copy mass, confidence and final probabilities |
| Backward | Weighted CE versus full autograd, carry versus masked reference, remat versus ordinary graph | Every FP32 parameter satisfies absolute error $\le10^{-5}$ plus relative allowance $10^{-4}\lvert g_{\rm ref}\rvert$, including shared writes and tied head |
| Persistence | Fixed archive round trip, all malformed adaptive groups, policy mismatch, retry and resume across phases | Fail before mutation on mismatch, identical deterministic next step on success |
| Dispatch | Dense hard versus packed hard at locked policy | Same decisions in fixtures, no dropped live rows, no gradient through padding, paired absolute BPB difference below 0.0001 on each evaluation domain |

Extend the existing `kv_cache_loop_core_2x_and_3x_match_full_forward`, `kv_cache_v4_hybrid_loop_combined_matches_full_forward`, `train_grad_ckpt_matches_full_graph_on_mini_full_and_vstack` and manifest mismatch fixtures. Include BOS at positions 0, 1, 31, 32, 33 and consecutive resets. Probe lengths 1, 2, 3, 4, 63, 64, 65, 255, 256, 257 and 1,024, suffix continuation, divergent prompts and context eviction. Test both 32-wide Mini and 64-wide target heads. Compare dense and indexed paths at fixed arithmetic first, then log FP16 and Q4_0 decision flips separately. Check all three halt gradients after moving the zero-initialized weights away from zero.

For short profiles measure the ordinary pass, each repeat, tail, additional branch heads, WY preparation/scan/readout, Canon, GQA, FFN, expert padding, gradient replay, optimizer, synchronization and allocator peaks. Sweep forced continuation fractions 0, 0.25, 0.40, 0.60 and 1 with runs of adjacent and alternating inactive rows. Fit $f$ and $o$ to elapsed time. Reject a sparse kernel that reduces only counters. Keep layout, dtype and batch fixed for the initial comparison. Report any subsequent change as a separate matched baseline.

### 9.2 Prioritized two-seed matrix

Use seeds **4829 and 9059**, paired data order, normalized Unique1GiB, `Arena25M` Full V_Stack with hybrid on, Kora optimizer, CosineArena, LR 0.0004, ZClip4, `batch=8`, `accum=4`, `seq_len=1024`, `ce_chunk=1024`, F16, initial scale 256, 5 timing warmup steps and 600 successful steps. That is 32,768 nominal positions per step and 19,660,800 positions per arm and seed. Record valid target counts and cursors to avoid treating ignored tokens as supervision. Disable MTP, gradient checkpointing, curriculum, fine top-4, bounded ReLU2 and orthogonal mHC in the primary trial. Preserve the `archived optimizer and averaging flags`. Use raw weights for the primary decision. Report averaged candidates separately using a disjoint selection slice.

| Priority | Arm | Successful updates at the 600-step horizon | Comparison |
|---|---|---|---|
| P0 | Fixed Hybrid and fixed Loop2 | 600 ordinary updates each | Re-establish the local quality and time gap with paired seeds. |
| P1 | Ouro soft exit, A, $R=2$ | 570 dense expected-loss updates, then 30 gate-only updates | Evaluate hard exits with frozen carry. Record the dense reference and deployment discrepancy. |
| P2 | Sparse-dispatch exit, A, $R=2$ | 60 dense, 30 gate-only, 510 packed hard | Primary training-speed candidate, one committed tail and pointer. |
| P2 control | Dense masked hard, A | Same schedule and masks as P2 | Isolate packing overhead and verify equivalence before long timing. |
| P3 | B-GQA, then B-shared | P2 schedule with the same write rule in every phase | Admit only if measured memory savings justify the quality change. |
| P4 | Geometric prior or hidden-mixture control | Change one P1 variable at a time | Separate compute preference from loss averaging. |
| P5 | $R=3$, then $R=4$ | Matched fixed-depth and winning adaptive controls | Require a new quality gain at equal elapsed time before scaling. |

For the primary comparison predeclare $q=0.5$, $\tau=1$ and $\beta_{\rm depth}=0.05$. Separately sweep $q$ on calibration data to target actual depths 1.25, 1.40 and 1.60. Select one operating point before scoring the held-out windows, record the attained depth and account for calibration time. If the calibration budget is insufficient, report the miss. Never assign ranks within a test batch to hit a depth quota. The candidate must work on one arbitrary next token.

**Iso-token.** Evaluate matched checkpoints at 150, 300, 450 and 600 successful updates with identical token cursors. Use [`evaluate_with_mode`](../../src/eval.rs), ArenaProbe, 64 windows per domain, eval batch 8, same tokenizer and packing. Report EN, Cosmo, Code and OOD Wiki BPB, copy gain, production byte-weighted BPB and $\text{Mix}=0.45\,\text{EN}+0.30\,\text{Cosmo}+0.25\,\text{Code}$. Report both seed deltas and their mean. The two-seed spread is descriptive.

**Iso-wall-clock.** For each seed measure a fresh fixed Loop2 budget $W_s$ from the first training batch through the synchronized 600th committed update. Include warmup, retries, all phases, packing, calibration and optimizer time. Separately report cold compilation and evaluation costs identically for every arm. Use another paired comparison with a common, preregistered longer schedule horizon and sufficient unique tokens for every model, including a freshly timed control on that horizon. At $W_s/2$ and $W_s$ score the latest completed update at or before the deadline. Keep the same step-indexed schedule across arms, log actual time and cursor, and bound slack by one update. Save matching snapshots without selecting the most favorable step. Count any extra tuning work in a separate total-cost ledger. For this comparison keep the 60-step and 30-step phases in P2, then extend the packed phase. In P1 keep the 30 gate updates at the end of its predeclared dense phase, and charge for every gate update before reporting the calibrated score. An unfinished calibration at the deadline must be scored as deployed at that instant. If an arm exhausts its horizon early, mark the comparison censored and extend the matched design before drawing conclusions. BPB at equal time must be measured directly. Scaling a fixed-token BPB by a throughput ratio is invalid.

### 9.3 Stop rules

Define $\Delta$ as candidate minus paired fixed Loop2 BPB. Lower is better. The following thresholds are proposed design decisions. Lock them before evaluating the two seeds.

| Decision | PROMOTE | KILL |
|---|---|---|
| Correctness | All applicable reference, causality, persistence and dispatch checks pass. | Any future-token dependence, BOS leak, invalid pointer source, missing replay edge, nonfinite state or silent mismatch. |
| Soft to hard | Per-domain absolute gap below 0.001 BPB on both seeds. Report the Section 5 certificate separately. | Any observed domain gap at or above 0.001 after the predeclared calibration pass kills that operating point. |
| Iso-token at 600 | Mean $\Delta$Mix $\le+0.0010$ and $\Delta$Wiki $\le+0.0025$, with neither seed above +0.0020 Mix or +0.0050 Wiki. | Mean $\Delta$Mix $>+0.0020$ or $\Delta$Wiki $>+0.0050$, or regression against single-pass Hybrid on both seeds in Mix. |
| Iso-wall-clock | Mean $\Delta$Mix $\le-0.0010$, both seeds improve Mix and mean $\Delta$Wiki $\le0$. | Both seeds lose Mix at equal time or mean $\Delta$Wiki $>+0.0030$. |
| Sparse performance | Whole-schedule effective throughput at least 1.05x fixed Loop2 and matched Vulkan decode at least 1.08x at the selected depth. | No whole-schedule gain, no decode gain, or savings disappear after counting calibration and retries. |
| Shared memory | Retain the same quality gates and verify the Section 6 allocation reduction. | Any use of future states, double updates or failure to reduce measured trunk storage. |

P1 is a learning and inference control. Its training speed alone does not disqualify studying the gate. Promote a deployable sparse candidate only after all applicable promotion conditions pass. Intermediate results remain **HOLD**. Report raw paired deltas, per-domain history and selection costs, exit histograms, threshold margins, auxiliary losses, valid counts, elapsed time, memory and latency alongside the decision. A fast average depth without real work reduction is insufficient.

The first decision is whether A-carry retains the measured Loop2 quality advantage at a lower end-to-end cost. Only after that comparison should a smaller shared cache or a larger maximum depth compete for the same budget.
