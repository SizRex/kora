# Beyond Optim510M: spectral updates, sparse momentum and continuous averaging for Kora

**Kora v3.1 / v4.0 architecture proposal 07**

**Status** — Theory and prospective experimental design. All budgets are analytic. No model was run.

## Abstract

An Arena hyperparameter denotes a different intervention on Flagship even when its numeric value survives the move. A query head remains 64 channels wide while its input triples, a semantic value row becomes four times wider, and a uniformly selected row within a hash slice receives about one thirteenth as many lookups at fixed batch size. The learning-rate schedule also changes the integrated decay. We separate these effects by specifying the quantity each parameter group should preserve.

We propose three changes. **A** fixes the maximum RMS gain of a logical matrix update and the total contribution of repeated residual writes, with a separate rule for the tied vocabulary. **B** replaces adaptive quintics with interval-specific minimax compositions and bounds the distortion introduced by NorMuon row scaling. **C** measures sparse momentum in observed row updates and averages model weights continuously in accepted tokens. The first candidate for a speed improvement is B on expert matrices. Those matrices account for **80.7%** of Arena and **90.1%** of Flagship polar GEMM arithmetic under the source topology.

The exact results concern operator norms, decay products, polynomial errors, momentum kernels and averaging weights. Zero-retuning loss transfer, better rare-token retention, flatter solutions and elapsed-time gains are hypotheses. The proposed decision rule freezes all choices on Arena and allows a larger model to reject the recipe.

## 1. What scales in Kora

### 1.1 Source contract and notation

The reference is the Full training path in [config.rs](../../src/config.rs) and [optim_kora.rs](../../src/optim_kora.rs), especially `expected_full_counts`, `Optim510M::new`, `prepare_muon_directions`, `step_with_norms`, `step_sinkhorn_2d` and `TriSwa`. The forward equations follow [layers.rs](../../src/layers.rs), [model.rs](../../src/model.rs), [moe.rs](../../src/moe.rs), [memory.rs](../../src/memory.rs) and [copy.rs](../../src/copy.rs). Schedule-dependent auxiliary behavior, load feedback, candidate selection and persistence follow [dynamics.rs](../../src/dynamics.rs), [train.rs](../../src/train.rs) and [kbin.rs](../../src/kbin.rs).

Use column vectors and logical weights $W\in\mathbb R^{r\times c}$ in output-by-input order. Burn stores most linear maps transposed. A **tile** is one matrix sent to the polar transform. A **parent** is the registered tensor that receives a single learning rate today. An expert bank has one tile per expert, never one flattened matrix.

| Symbol | Meaning |
|---|---|
| $d,L,H,K,h$ | Stream width, layers, query heads, KV heads, head width $h=d/H$. Write $g=Kh$. |
| $E,J,f,s,w$ | Experts per routed layer, number of routed layers, dense width, shared width, expert width. Two experts are selected. |
| $M_b,M_t,m$ | Buckets per salted slice in the two tables and feature width per table. Each table has shape $4M_i\times m/4$. |
| $a,n,k,v$ | Semantic heads, side length, key width and value width. Define $N_{\rm sem}=n^2$ **per head**, with $aN_{\rm sem}$ physical rows. |
| $V,V_o$ | Embedding rows and predicted classes. BOS may be input-only. |
| $T,B,t$ | Planned optimizer steps, schedule tokens per step and one-based accepted step. Later $u_t$ counts actual accepted valid tokens. |
| $x_0$ | Arena reference for the same role, split policy and architecture variant. |

| Full topology | Mini | Arena25M | Flagship510M | 2B design | 7B design |
|---|---:|---:|---:|---:|---:|
| $d,L$ | 64, 5 | 256, 12 | 768, 14 | 1,280, 16 | 2,048, 22 |
| $H,K,h$ | 2, 1, 32 | 4, 2, 64 | 12, 4, 64 | 20, 5, 64 | 32, 8, 64 |
| $E,J$ | 4, 3 | 12, 8 | 24, 12 | 32, 14 | 32, 20 |
| $f,s,w$ | 192, 64, 64 | 576, 288, 288 | 3,168, 1,440, 864 | 5,280, 2,400, 1,440 | 8,448, 3,840, 2,304 |
| $M_b=M_t,\ m$ | 64, 16 | 20,480, 32 | 262,144, 64 | 524,288, 96 | 1,048,576, 128 |
| $a,n,k,v$ | 2, 8, 32, 16 | 4, 64, 32, 32 | 4, 128, 32, 128 | 4, 256, 32, 192 | 4, 256, 32, 256 |
| $V,V_o$, BOS | 128, 128, 0 | 16,385, 16,384, last | 32,768, 32,768, 0 | same as Flagship | same as Flagship |
| Stored, millions | .305838 | 25.427085 | 510.419501 | 2,029.342150 | 7,070.310057 |
| Active, millions | .256686 | 13.630605 | 160.064045 | 481.054150 | 1,407.999657 |

The first three model columns are presets. The last two are explicit extrapolations for this paper. They use Flagship policy, all layers from index 2 routed, $s=15d/8$, $w=9d/8$, $f=s+2w$, stride three, two static sites and three readers. For definiteness keep Flagship sites, $[1,10]$ and $[3,7,10]$, respectively. Arena uses static sites $[1,10]$, readers $[3,6,9]$ and routed layers 2 through 9. Mini uses $[1,3]$, $[1,2,3]$ and stride one. The census above has V-Stack off. Active count subtracts $2J(E-2)dw$ only. It includes the full embedding and memory tables. It cannot predict how many rows receive signal or how much optimizer work is performed.

**Why five numbers cannot specify the optimizer.** Holding $(d,L,E,N_{\rm sem},V)$ fixed while changing $K$, $m$, $v$, the routed sites or V1 leaves the tuple unchanged and changes actual fan-ins. Even the schedule kind can change the polar partition. A closed-form rule therefore needs a shape function $\mathcal S(d,L,E,N_{\rm sem},V)$ and a declared policy. The table defines $\mathcal S$ on the four target sizes. Elsewhere use the validated config itself. For instance $n=\sqrt{N_{\rm sem}}$ must be a power of two, $K$ divides $H$, $m$ is divisible by four and the code requires at least four depth anchors. A tuple alone also says nothing about the training corpus.

### 1.2 Three different clocks

1. **Residual depth.** There are $2L$ mHC2 writes, $L-1$ hidden depth routes, two static injections, three semantic injections and one output head. Giving all of them the same $1/L$ multiplier changes the relative contribution of memory.
2. **Optimizer time.** All groups see an accepted-step schedule. A missing parameter gradient skips the update. A dense gradient tensor with a zero row still advances the tensor's state.
3. **Observation time.** For $B_v$ valid tokens, uniform, independent routing gives the following reference scales. They are expectations of counts, before dropout and gradient cancellation. Identical repeated n-grams, shared readers and skew make empirical histograms essential.

$$
\mathbb E C_{\rm expert}=\frac{2B_v}{E},\qquad
\mathbb E C_{\rm hash}=\frac{B_v}{M_i},\qquad
\mathbb E C_{\rm value}=\frac{4R_sB_v}{N_{\rm sem}},\qquad
\mathbb E C_{\rm side}=\frac{4R_sB_v}{n}.
$$

$R_s=3$ readers contribute to one shared bank. Static features are looked up once and reused at both sites. There is no factor of two for independent static lookups. A vocabulary input row has expected count $B_v p_i$, while the tied softmax supplies a potentially dense gradient.

| Expected assignments per step at $B_v=65{,}536$ | Arena | Flagship | 2B | 7B |
|---|---:|---:|---:|---:|
| Per expert at one layer | 10,923 | 5,461 | 4,096 | 4,096 |
| Per hash row in one slice | 3.2 | 0.25 | 0.125 | 0.0625 |
| Per semantic value row, all readers | 192 | 48 | 12 | 12 |
| Per semantic side key, all readers | 12,288 | 6,144 | 3,072 | 3,072 |

For a uniformly selected hash row, $p_{\rm hit}=1-(1-1/M_i)^{B_v}$. It falls from about 0.959 to 0.221, 0.118 and 0.061. A single global momentum half-life cannot preserve all four hit histories. At the same time the mean semantic row can remain active almost every step. Sparse optimization of values must justify itself on the tail of the distribution.

## 2. Audit of Optim510M

### 2.1 Update geometry

For either Nesterov path the two interpolations, in real arithmetic, are

$$
m_t=.95m_{t-1}+.05g_t,\qquad G_t=.95m_t+.05g_t.
$$

The immediate coefficient of $g_t$ in $G_t$ is $0.0975$. For NorMuon the code Frobenius-normalizes $G_t$ with floor $10^{-7}$, transposes tall tiles, and forms $A=XX^\top$ on the shorter side. The first step rescales $X$ by $.97\max(\|A^2\|_F,10^{-12})^{-1/4}$. With inactive floors, this is equivalent to starting at $.97G_t/\|G_t\|_{S_8}$, where $\|G\|_{S_8}=(\sum_i\sigma_i^8)^{1/8}$. This follows by diagonalizing $A$. The starting spectral norm is at most 0.97, including when a floor reduces the scale.

Each quintic applies $aX+(bA+cA^2)X$. Rounds 1 through 3 use $(3.4445,-4.7750,2.0315)$. Rounds 4 and 5 interpolate from $(15/8,-5/4,3/8)$ toward the fast triple with weight $\operatorname{clip}((.80-\operatorname{tr}(A)/\min(r,c))/.30,0,1)$. Mean energy leaves the smallest singular value undetermined.

After restoring orientation, let $P$ denote the polar approximation, $e_i=\|P_{i:}\|_2^2/c$, $z_i^+=.95z_i+.05e_i$ and $b_i=(\sqrt{z_i^+}+10^{-8})^{-1}$. Away from the denominator floor,

$$
U=DP,\qquad D_{ii}=b_i\sqrt{\frac{\sum_j e_j}{\sum_j e_j b_j^2}},\qquad
\|U\|_F=\|P\|_F .
$$

This equality leaves $\|U\|_2$ free to change. In particular a singular-value certificate for $P$ needs a second argument for $U$. The row state is one FP32 number per output row per tile. This is second-moment adaptation in the sense of [NorMuon](https://proceedings.mlr.press/v306/li26dh.html). No Hessian is formed.

For registered dimensions $(r_p,c_p)$ the actual peak multiplier is $50\sqrt{\max(1,r_p/c_p)}$. The default Adam peak is $4\cdot10^{-4}$. Changing `adam_peak` also changes Muon because 50 is a fixed ratio. For a schedule factor $F_t$ and default peaks the update is

$$
\eta^M_t=.02F_t\sqrt{\max(1,r_p/c_p)},\qquad
W^+=W-\eta^M_tU-.03\eta^M_t\,W\odot{\bf1}_{W\odot U>0}.
$$

The mask implements cautious weight decay (CWD). For a full-rank exact polar, $\|U\|_F^2=\min(r,c)$ before row scaling. On an **unsplit** tile the current learning rate therefore produces update entry RMS $.02F_t/\sqrt c$ for either aspect ratio. Its RMS-to-RMS operator gain is $.02F_t\sqrt{\max(1,c/r)}$ before row adaptation. These are different invariants. A wide tile with a fixed number of rows becomes progressively more aggressive in its best-aligned input direction.

| Operation | Actual polar units | Transfer implication |
|---|---|---|
| Q | $H$ tiles $h\times d$ | Parent stays square. Per-tile gain grows as $\sqrt H$. |
| Packed K/V | Arena uses $2K$ tiles $h\times d$. Flagship with v3.0 dynamics uses two $g\times d$ tiles. Other production settings split K by head and retain V as one tile. | Changing the split changes the metric even at identical tensor shape. |
| Semantic query | $2a$ tiles $k\times d$ | Parent width $2ak$ hides the fixed 32-row tile. |
| Pointer Q, K, V | Three separate $64\times d$ matrices | Keep V monolithic. The two 32-dimensional forward heads do not imply a split optimizer. |
| FFN, memory outputs, attention out | One tile each, plus one tile per expert in each 3D bank | Recompute with actual widths and count all experts. |

The Arena policy applies when `CosineArena` is selected **or** $V_o<V$. Two-dimensional tiles fall back to AdamW matrix if the short side is below 32 or fails 32-alignment. Expert banks are registered separately. An Arena V1 width of 443 is legal for polar because the short side is 256. A proposed width of 223 would change the optimizer.

### 2.2 Every multiplier and decay

Write $\eta_g(t)=\eta_A F_t m_g(t)$, with $\eta_A=.0004$. AdamW uses $(\beta_1,\beta_2)=(.9,.95)$, bias correction per present tensor and $\epsilon=10^{-8}$. D2 linearly interpolates the indicated multipliers in the cosine taper variable, independently of $F_t$. Rates below describe the untapered peak before schedule multiplication.

| Group | $m_g$ | Peak | Decay | What can transfer from Arena |
|---|---:|---:|---:|---|
| `canon` | $10\to2.5$ | .004 | 0 | Four document-masked taps per channel have fixed fan-in. Keep the multiplier if lag statistics and taper match. |
| `control` | $8\to1.5$ | .0032 | 0 | Scalar depth identity, KV value mix, semantic temperature/base bias, pointer gate bias, confidence, scales, betas and witnesses. Units survive. Saturation, rank margins and the taper require auditing. |
| `values` | 5 | .002 | 0 | Shared semantic values use dense AdamW. Constant per-coordinate scale is plausible on an observed row. Moment age and read frequency change. |
| `control_vec` | $4\to1.5$ | .0016 | .015 | Depth query, base semantic gate and pointer gate when eligible. A coherent dot-product change grows with fan-in. Scale both taper endpoints. |
| `keys` | 2 | .0008 | 0 | `k1`, `k2`, `u`. Fixed 32/16-dimensional sphere geometry transfers locally. More competing keys change rank gaps. |
| `control_scalar` | 1 | .0004 | 0 | Backout, base memory biases, pointer controller bias, sharpness, comparison and self bias. No D2. |
| `scalar` | 1 | .0004 | 0 | RMS gains and pointer Q/K gains. Preserve fixed channel units and frozen FoldedNorm coordinates. |
| `matrix` | 1 | .0004 | .03 | mHC2 projections, output gates, routers, base memory gates, pointer head controller, polar fallbacks. Fan-in and cumulative shrink change. |
| `w14_wd01` | 1 | .0004 | **.015** | V2 context/read gate weights, V3 band weights and memory vectors, V5 verification and agreement weights. Apply fan-in rules only to growing reductions. |
| `w14_nodecay` | 1 | .0004 | 0 | Remaining V2/V3 controls, V4 anchor logits, V5 small gates. Neither extension group uses D2. |
| Tied vocabulary | $1\times.98$ | .000392 | D1 mean only | Unit row RMS transfers locally. The tied readout and BOS policy require separate treatment. |
| Static tables | $5\times.98$ | .00196 | E4 below | Hash collisions, exposure and density change. This is separate from `values`. |
| NorMuon | $50\sqrt{\max(1,r_p/c_p)}$ | variable | .03 CWD | Exact aspect-ratio transfer for the unsplit Frobenius criterion only. |

There are also post-Adam interventions. The depth identity logit loses $.004\eta_{\rm ctrl}(x-2.5)_+$, and the base semantic gate bias is multiplied by $1-.01\eta_{\rm ctrl}$. E5 applies a soft row ceiling to each updated mHC2 projection $w$ by multiplying it by $1-.005\eta_{\rm ctrl}(1-.50/\max(\|w\|_2,10^{-8}))_+$. This is a weak restoring force. It cannot guarantee a hard cap. V2's gate bias belongs to a different group.

### 2.3 BalancedNesterov, D1, E4 and clipping

For a lookahead matrix $G$, remove rows with norm at most $.001$ times the **all-row** mean norm. Apply eleven alternating row and column L2 divisions with $10^{-20}$ added to each divisor, starting and ending on rows. Multiply by $\sqrt c$. Write this map as $\mathcal B(G)$. Each surviving row has approximately unit coordinate RMS. Column balance after eleven passes depends on support. Squaring the entries identifies alternating diagonal scaling of $G^{\odot 2}$. `SINK_GAMMA=.98` multiplies the final learning rate. It provides no convergence guarantee for that scaling.

- **D1.** On non-BOS rows, attenuate $g_i$ by $\rho_i/(\rho_i+.25\max(\bar\rho,10^{-8}))$, $\rho_i=\|g_i\|_2$. BOS bypasses attenuation but participates in balancing. After subtracting the balanced direction, recenter the non-BOS matrix so its column mean is exactly $(1-.10\eta_{\rm vocab})\bar W_{\rm old}$ in real arithmetic. The resulting translation is shared across non-BOS rows. Arena BOS is last and input-only. Flagship BOS is first and belongs to the output matrix.
- **E4.** In each of four slices separately compute $h_i={\bf1}_{\rho_i>0}$, $\mu=\sum_i\rho_i/\max(1,\sum_i h_i)$ and $s_i=h_i\rho_i/(\rho_i+.25\max(\mu,10^{-8}))$. Apply Nesterov to $s_i g_i$, then balance the whole table. The update is $W_i^+=(1-\eta_{\rm hash}\lambda_i(1-.85s_i))W_i-\eta_{\rm hash}h_i\mathcal B(G)_i$, with table constants .004 and .015. A miss still decays the weight and momentum when the tensor is present. A stale row can influence another row through column scaling before the final hit mask. Without v3.0 dynamics static tables use plain BalancedNesterov.
- **ZClip-4.** Exclude NorMuon. The bucket caps are .85 vocabulary, .65 trunk Adam including Engram, .90 pointer/vector and .55 HC/route. Before observation 20 of each present bucket use $1.35C$. Then use $\min(1.35C,\max(C,\mu+2\sigma))$ with .97 winsorized EMA history. Empty buckets keep their clocks. Arena collects both scalar classes in trunk before pointer matching. Production can send pointer scalars to the pointer bucket and non-pointer control scalars to HC/route. Extension no-decay goes to trunk. A cap on a concatenated norm depends on parameter count, gradient correlations, reduction convention and batch. An invariant cap would need invariant gradient energy in that bucket.

**Transfer verdict.** Keep fixed-unit gains, fixed-width taps, the geometric balancing convention and .98 as reference constants. Recompute growing dot products, polar units, residual gains and cumulative shrink. Treat exposure, clipping frequency, scheduling and candidate selection as measured parts of the hypothesis.

### 2.4 Schedules and the decay integral

Let $p=t/T$, $C(x)=(1-\cos(\pi\operatorname{clip}(x,0,1)))/2$. Rounding below is ties-to-even. The exact small-horizon guards remain those of `KoraSchedule`.

| Component | CosineArena | Wsd510M |
|---|---|---|
| Warmup | $w_A=\max(1,\min(\lfloor T/3\rfloor,\max(50,\operatorname{round}(.03T))))$ | $w_W=\min(T,\max(1,\operatorname{round}(.03T)))$ |
| LR factor | $t/w_A$ during warmup, then $(.55+.45\cos(\pi(t-w_A)/(T-w_A)))(1-.8C(((p-.85)_+/.15)^{1.8}))$ | $t/w_W$, then 1 through $b=\max(w_W,\min(T-1,\operatorname{round}(.85T)))$, then $1-.98C((t-b)/(T-b))$ |
| D2 taper | $C((tB-.15Q)/\max(1,.85Q))$, $Q=\min(.70TB,4\cdot10^9)$ | Start at $\max(w_W,\operatorname{round}(.15b))$ and end at $b$, or $T$ for a degenerate interval |
| Dropout and base anchor | Cool from 80% to 100% | Cool with the WSD tail |
| E2 | Delay to 5%, sine-squared ramp to .006 at 15%, plateau to 85%, cosine tail | Same ramp, tail follows actual WSD boundary |
| Load feedback | .025, including the averaging tail | $\operatorname{clip}(.025\sqrt{10^9/\max(10^9,TB)},.003,.025)$ followed by a cosine cooldown and possible freeze |

The model multiplies memory and pointer dropout by the remaining regularizer fraction and interpolates the base anchor from .08 toward .01. E2 uses detached reader inputs and trains semantic queries. Arena subsamples every sixth row at 384 rows and above in `e2_inputs`. Full-vocabulary training combines the input and target masks. Load updates use clipped relative counts, a .15 EMA step and centered, clamped bias feedback. Each semantic reader mixes 75% local and 25% pooled evidence, with a gentler rate below bias spread .8. Ranking uses these biases, differentiable mixture scores omit them.

For a long WSD run the normalized LR area is approximately $.03/2+.82+.15(1+.02)/2=.9115$. Arena before the final polish has area $.03/2+.97(.55)=.5485$ and polish decreases it. Thus equal peak and step count give at least a roughly $1.66\times$ change in LR area for untapered groups. D2 groups require their own sum. Define the reference log-shrink budget for a decayed group

$$
D_{g,0}=-\sum_{t=1}^{T_0}\log(1-\lambda_{g,0}\eta_{g,0}(t)),\qquad
q_{g,t}=\frac{\eta_g(t)}{\sum_j\eta_g(j)},\qquad
\delta_{g,t}=1-\exp(-D_{g,0}q_{g,t}).
$$

For positive total area apply $(1-\delta_{g,t})W$ outside the gradient moments. The total factor is exactly $\exp(-D_{g,0})$. A zero-area or zero-decay group has $\delta=0$. This recovers $\lambda_g\approx\lambda_{g,0}\sum\eta_{g,0}/\sum\eta_g$ to first order. It matches contraction of the homogeneous part of the update under a known schedule. On CWD coordinates, E4 rows and E5 ceilings the corresponding factors are conditional. Record realized log shrink, including skipped updates. The schedule-only budget is an upper bound for a mask in $[0,1]$ when applied as $\delta$ times the mask. Keep the existing D1 and anchor forces in the first ablation and report their own integrated exposure.

### 2.5 What Tri-SWA actually stores

With scale-safe dynamics the window is $W=\min(T,\operatorname{clip}(\operatorname{round}(.03T),128,4096))$. The older branch uses .015 and $[16,128]$. WSD interpolates $\min(16,W)$ indices from $T-W+1$ to $T$. Arena starts at $\max(1,T-W)$, strides by $\max(1,\operatorname{round}(W/16))$ strictly before $T$, and appends $T$. The constructor's 18 is a selector. For $T=4{,}022$, $W=128$, the Arena stride is eight and there are 17 samples. For $T=10^6$ the window is just 0.4096% of the run.

For observation $j$, the two CPU FP32 recurrences have incoming weights $2/(j+1)$ and $6j/((j+1)(2j+1))$. They exactly implement weights proportional to $j$ and $j^2$ over sampled checkpoints. Persistent storage is already $O(1)$ in training length, $8P_\star$ bytes for $P_\star$ eligible entries. Routing biases are included and suffixes `.ema`, `.ema1`, `.ema2` and `_ema` excluded. The trainer can compare raw, linear and quadratic candidates. Replacing Tri-SWA also affects WSD if its freeze rule is removed accidentally. When decay length $D=T-b>W$, the freeze tail is $\max(W,\operatorname{round}(.03D))$ steps. Keep this policy independently defined during the averaging comparison.

## 3. Proposal A — Exact spectral μP and CompleteP for two streams

### 3.1 Define the invariant before choosing the rate

The [spectral condition for feature learning](https://arxiv.org/abs/2310.17813) motivates controlling $\sqrt{r/c}$ operator scales. [CompleteP, Table 1](https://arxiv.org/pdf/2505.01618#page=4) places the inverse depth factor on the residual branch for $\alpha=1$ and leaves internal learning rates independent of depth. Its reference is a pre-normalized transformer with untied embeddings and AdamW. A [small-scale Muon study by Tarlton](https://arxiv.org/abs/2612.32809) reports depth transfer under this choice and substantial sensitivity of width results to training length and update normalization. The study covers dense models up to 59M parameters. This motivates an explicit comparison of update metrics and horizons in Kora.

Write $\|x\|_{\rm rms}=\|x\|_2/\sqrt{\dim x}$. For any tile,

$$
\sup_{x\ne0}\frac{\|\Delta W x\|_{\rm rms}}{\|x\|_{\rm rms}}
=\sqrt{c/r}\,\|\Delta W\|_2.
\tag{1}
$$

The upper bound follows from submultiplicativity and equality follows by choosing a leading right singular vector. Define $\eta_{M,0}(t)$ from the Arena **parent** multiplier of the corresponding role, evaluated on the target schedule. The proposed **tile** coefficient and the exact ideal direction are

$$
\boxed{\eta_M(t;r,c)=\eta_{M,0}(t)
 \sqrt{\frac{r/c}{r_0/c_0}}},\qquad
\Delta W=-\eta_M\,U/\|U\|_2\quad(U\ne0).
\tag{2}
$$

Take the zero step when $U=0$. The coefficient alone is exact for a nonzero partial isometry. Equation (2) fixes (1) at $\eta_{M,0}\sqrt{c_0/r_0}$ even for an imperfect polar if the exact spectral norm is used. It matches the Arena scalar rate at its reference geometry. An arbitrary Arena row-conditioned direction may still change in magnitude. For a stack of tiles with equal gain bound $b$, the squared output RMS is a row-count-weighted mean of squared tile RMS values, hence is bounded by $b^2\|x\|_{\rm rms}^2$ even for correlated heads.

**Practical realization.** An exact norm oracle would undermine the arithmetic budget. Use a certified upper bound $b_U$ for the direction norm and divide by $b_U$ in the bounded variant. Section 4 gives such a bound. Record utilization $\|U\|_2/b_U$ on sampled tiles. The separate rate-only arm leaves $U$ untouched to isolate the coefficient. For A, fix K and V to per-head transforms at every size to avoid conflating the gain rule with a change of metric. A production-split control uses an Arena reference of two $128\times256$ tiles under that same policy. Its rate at Flagship is $.02\sqrt{(256/768)/(128/256)}=.01633$, compared with $.01155$ for a 64-row tile. Changing the schedule alone cannot force production splitting on input-only BOS.

For Adam dot products, impose the coordinatewise budget $|\Delta W_{ij}|\le\eta A$ on normalized directions with bound $A$. Then $|\Delta w^\top x|\le c\eta A\|x\|_{\rm rms}$, attained for constant-magnitude aligned inputs and steps. For independent mean-zero entries with variance $\sigma^2$, $\mathbb E[(w^\top x)^2\mid x]=c\sigma^2\|x\|_{\rm rms}^2$. The coherent-update and initial-energy rules are consequently

$$
\boxed{\eta_{\rm dot}(t;c)=\eta_{g,0}(t)c_0/c,\qquad
\sigma_{\rm fan}(c)=\sigma_0\sqrt{c_0/c}} .
\tag{3}
$$

For the configured Adam coefficients $A$ need not be exactly one. Cauchy-Schwarz on bias-corrected EMA weights $a_j,b_j$ gives $A_t^2\le\sum_{j=0}^{t-1}a_j^2/b_j$, finite uniformly in time because $.9^2/.95<1$. Explicitly this sum is

$$
\frac{(1-.9)^2(1-.95^t)}{(1-.95)(1-.9^t)^2}
\frac{1-(.9^2/.95)^t}{1-.9^2/.95}.
$$

Equation (3) multiplies the entire D2 curve. Fixed-width scalar controls and elementwise gains use ratio one. If gradients scale by a known factor $q>0$, Adam direction invariance requires $\epsilon'=q\epsilon$ since its numerator and square-root denominator both scale by $q$. Use the CompleteP reference $10^{-8}(d_0/d)(L_0/L)$ for residual Adam groups, $10^{-8}d_0/d$ for final dense readout-side groups, and retain $10^{-8}$ on sparse Adam rows until gradient scaling by exposure is established. Monitor $\epsilon/\sqrt{\hat v}$ on live coordinates. A uniform gradient multiplier for sparse and routed tensors is an assumption to challenge.

**Initialization has two legitimate metrics.** For the primary arm use (3) for fan-in variance on ordinary projections and the mixture correction in Section 3.3 for FFN outputs. For a strict spectral-initialization control, draw a uniformly oriented rectangular partial isometry $Q$ of rank $\min(r,c)$ and set

$$
W_{\rm spec}=\sigma_0\sqrt{\max(r_0,c_0)}
 \sqrt{\frac{r/c}{r_0/c_0}}Q,\qquad
\operatorname{std}(W_{ij})=\sigma_0
\sqrt{\frac{\max(r_0,c_0)}{\max(r,c)}\frac{r/c}{r_0/c_0}} .
\tag{4}
$$

Orthogonal invariance and $\|Q\|_F^2=\min(r,c)$ give the entry variance exactly. This matches the base entry variance and preserves (1) for the initial matrix. For a fixed 64-row head with increasing $c$, (4) makes entry standard deviation proportional to $1/c$ while (3) gives $1/\sqrt c$. These goals are incompatible in general. Indeed $\|W\|_F^2\le r\|W\|_2^2$ for a wide matrix, so a fixed RMS gain bound implies mean squared output for white unit-variance input at most $O(r/c)$. The primary design chooses nonvanishing initial V and pointer features plus exact **update** geometry. Equation (4) is a separately priced initialization ablation. A QR construction costs $O(\max(r,c)\min(r,c)^2)$ once per tile.

### 3.2 Depth must include the mHC2 transport

The two streams start at $e\pm.05\,\operatorname{roll}_{d/2}(e)$. On a normalized concatenation of the streams a $4\times2d$ projection emits mixing, read and two write logits. Let $p=\sigma(\ell_p+3)$, $a_r=\sigma(\ell_a)$ and $\omega=(2\sigma(\ell_0+.2),2\sigma(\ell_1-.2))^\top$. With $S$ stacking the streams and $P(p)$ having diagonal $p$ and off-diagonal $1-p$, the original write is $P(p)S+\omega\Delta^\top$. Its mean-stream eigenvalue is one and its difference eigenvalue is $2p-1$. Scaling just the residual leaves the difference mode contracting an increasing number of times.

For $L\ge L_0=12$ propose

$$
S^+=S+\gamma_L[(P(p)-I)S+\omega\Delta^\top],
\qquad \gamma_L=L_0/L.
\tag{5}
$$

This convex interpolation preserves the transport simplex. Its difference eigenvalue is $1-2\gamma_L(1-p)$, bounded in magnitude by one. At fixed $p$ the product over $2L$ writes tends to $\exp(-4L_0(1-p))$. Original transport instead tends to zero for fixed $0<p<1$. A depth route maps the pre-route mixture $h=.6s_0+.4s_1$ to $R(h)$. Replace it by $h+\gamma_D(R(h)-h)$ with $\gamma_D=(L_0-1)/(L-1)$. Preserve the ordering of route, anchor append and memory injections. Scale only the route difference. Apply $R_{s,0}/R_s$ and $R_{m,0}/R_m$ to semantic and static writes if their site counts grow. Both are one in the table. Mini is a structural proxy, outside the extrapolation range. For shallower proxies cap convex interpolation at one.

A useful stability bound follows by writing each map as $x^+=x+\gamma_j f_j(x)$. If on a fixed routing region $f_j$ has Lipschitz constant $K_j$ and the parameter change perturbs it by at most $\epsilon_j$ at fixed input, induction gives

$$
\|\delta x_{\rm end}\|\le
\exp\!\left(\sum_j\gamma_j K_j\right)
\left(\|\delta x_0\|+\sum_j\gamma_j\epsilon_j\right).
\tag{6}
$$

For bounded constants the weighted sums depend on the reference counts. The constants in this bound can still be large. ReLU-squared needs bounded activation norms and the normalized reads need nonvanishing denominators. A top-$k$ decision with score gap $m$ is unchanged if every score moves by less than $m/2$. Apply this separately to both semantic shortlists, the pair shortlist, reranking and expert selection. A near tie invalidates the smooth-region argument. Measure route margins and flips.

### 3.3 Initialization and rate ledger for all seven subsystems

The following recipe uses (2) for polar matrices, (3) for Adam reductions and the unscaled group curve for fixed-size controls. Define $u(c)=1/\sqrt{3c}$, the standard deviation of `new_uniform` with bounds $\pm1/\sqrt c$, and $b_0=.02/\sqrt{2L_0}$. “Fixed” below preserves the actual reference constant and group. Decay follows Section 2.4 unless a later arm replaces it. Separate V-Stack and base references throughout.

**1. mHC2, Canon4, depth routing and backout.** Initialize HC projection std $.003\sqrt{d_0/d}$, matrix LR $\eta_A F_t d_0/d$. The expected squared row norm is $2d_0(.003)^2$, so the .50 soft ceiling retains its reference units. Keep the read/write offsets, RMS gains initialized to one and Canon taps $(1,0,0,0)$ with their $10\to2.5$ factor. The depth query uses $.1/\sqrt d$ and the $4\to1.5$ curve times $d_0/d$. The identity starts at 2.2 plus the existing $\log K_a$ in the forward pass for $K_a$ available anchors, keeping null mass $\exp(2.2)/(\exp(2.2)+1)$ at equal zero scores. Keep value logits at $-1.5$. Backout still subtracts the RMS-scaled combination of anchors 1, 2 and 3 with three zero-initialized coefficients after the stream mixture initialized to .6. These controls have no width multiplier.

**2. Gated GQA.** Initialize Q, packed KV and output-gate weights at $u(d)$. Keep Q/K RMS, split-half partial RoPE, $1/\sqrt h$ attention temperature and gate sigmoid. Initialize out at $b_0\sqrt{d_0/d}$. Its update uses (2) with $r=c=d$. The output gate uses (3) with $c=d$. Per-head Q/K/V use $r=h,c=d$. GQA replication changes gradient correlation even with fixed $h$. Report the KV fan-out $H/K$ and attention entropy. Arena and Flagship also use different RoPE bases, 50,000 and 500,000. Freeze that choice during a pure width comparison.

**3. ReLU-squared FFN and MoE.** Shared and expert up matrices use $u(d)$. Router std is $.001\sqrt{d_0/d}$ and its LR factor is $d_0/d$. The forward pass ranks bias-adjusted logits, gathers the two original logits, then uses $2\sum_{j=1}^2p_jF_j$ alongside the shared FFN. For centered Gaussian preactivation of variance $q$, $\mathbb E[\operatorname{ReLU}(z)^4]=3q^2/2$. Conditional on independent down weights and matched activation second moments, output variance is proportional to

$$
\sigma_{\rm down}^2\,A_\ell,\qquad
A_\ell=\begin{cases}
f_\ell & \text{dense},\\
s_\ell+4w\sum_{j=1}^2p_j^2 & \text{routed}.
\end{cases}
$$

Use the balanced initialization proxy $\bar A_\ell=s_\ell+2w$ on routed layers and $f_\ell$ elsewhere. Set $\sigma_{\rm down}=b_0\sqrt{\bar A_{\ell,0}^{\rm base}/\bar A_\ell}$ for **both** shared and expert down matrices, with reference 864 routed and 576 dense. The independent down weights remove cross terms at initialization. The balanced proxy can understate the expert contribution by up to a factor of two. Use (2) with $(f_\ell,d),(s_\ell,d),(w,d)$ on up and reversed dimensions on down. $E$ changes token exposure and selection, while the mixture keeps two terms. Multiplying the rate by $\sqrt E$ would silently increase the conditional step. Keep the original factor two.

**4. SkipHashEngram.** Tables retain std .02 and a .00196 peak per observed balanced row. Base gates use $u(d+2m)$, bias $-2$ and matrix LR ratio $(d_0+2m_0)/(d+2m)$. Memory out uses $u(2m)$, $(r,c)=(d,2m)$ and (2). The unnormalized base gate mixes hidden and memory features with unequal energies. A refinement can split that gate into input blocks with separate (3) ratios and unchanged reference coefficients. The default keeps its original concatenation. Memory dropout masks a whole sequence without inverse keep scaling. Log the resulting hit distribution per slice.

**5. SharedSemBank.** Retain $\sigma_{k_1,k_2}=1/\sqrt k$, $\sigma_u=1/\sqrt{16}$ and value std .02. Keep per-coordinate key LR $.0008F_t\sqrt{k_0/k}$ for $k_1,k_2$ and $.0008F_t$ for the 16-dimensional XOR key. For unit raw-key norm this preserves a bound on angular displacement because the L2 update scales as $\sqrt{k}\,\eta$. Keys are normalized in the forward pass. Preserve initial temperature 8 clamped to $[2,32]$, XOR weight .5, the two eight-way shortlists, eight shortlisted pairs, and the final four-way read. A larger $n$ changes order statistics. It supplies no exact universal temperature correction. Keep the base values peak at .002 and isolate Proposal C. Queries use $u(d)$, tiles $(k,d)$. Base read RMS gains start at one, out std $b_0\sqrt{a_0v_0/(av)}$, tile $(d,av)$. The base gate starts at std $.01\sqrt{(d_0+a_0v_0)/(d+av)}$, bias $-.3$ and vector LR ratio $(d_0+a_0v_0)/(d+av)$. Keep query-only E2 and log side diversity separately from pair occupancy.

**6. DualCopyDoc and Witness.** Q, K and V use $u(d)$ and three monolithic $(64,d)$ tiles. Preserve two heads of 32, unit Q/K gains, log-scale zero, $\beta_1=(1.5,.25)$, $\beta_2=(2,.25)$, witness credit/trust pairs $(.6,.35),(.2,.15)$ and confidence $-.35$. Keep zero head controller, comparison, sharpness and self-bias initializations. The $4\times d$ controller uses LR ratio $d_0/d$. The gate consumes $d+65$ channels. Its std is $.01\sqrt{(d_0+65)/(d+65)}$, bias $-2$, vector LR ratio $(d_0+65)/(d+65)$. Preserve document legality and dropout. A change of tokenizer affects copy frequency independently of width.

**7. V1 through V5.** These are overrides, with no second application of a depth factor.

| Extension | Geometry and initialization | Rate rule |
|---|---|---|
| V1 DeepPyramidFFN | Arena widths $[576,443,224,224,224,224,256,384,416,416,608,608]$. The down formula above reproduces the source factors $\sqrt{576/f_\ell}$ and $\sqrt{864/(s_\ell+576)}$. FoldedNorm tails remain one. | Use actual up/down tiles. The source supplies no automatic pyramid outside Arena. For a proposed lift outside Arena, map each target layer to the closest relative-depth Arena layer of the same routed/dense type, ties to lower index, multiply target baseline width by that reference's width/base ratio and round to the nearest positive multiple of 32. Keep expert widths fixed by $\mathcal S$. Use the matched Arena tile for (2). |
| V2 StreamMatchedSem | Per-head read gain one. Context std $.01\sqrt{d_0/d}$ and read-gate std $.01\sqrt{v_0/v}$. Keep sharpness .25, bias $-1$ and stream logits $(-1.73,-2.20)$. | Context and read dot rates multiply by $d_0/d$ and $v_0/v$. Keep $.35\sigma(\ell)$, detached stream RMS and division by $\sqrt{\Vert W_{\rm out}\Vert _F^2/d+10^{-6}}$. The latter makes the raw output std a conditioning choice. |
| V3 DualBandEngram | Five slices and three slices, lengths $5m/4,3m/4$. Context uses $u(d)$, memory gate std $.01\sqrt{m_0/m}$. Keep band biases $(-1.5,-2.5)$ and site-specific stream logits. | Dot ratios $d_0/d,m_0/m$. Retain $.60\sigma(\ell)$, detached table RMS and output RMS. Do not equate the five/three bands with the physical four/four collision-decay groups. |
| V4 MultiAnchorValRoute | Append each new hidden anchor after routing. For at least two available value anchors, initialize each KV row at $(2,-1,\ldots)$ over at most the first three earlier anchors. | Fixed extension LR. The convex value interpolation stays inside attention. Only the hidden-route displacement gets $\gamma_D$. |
| V5 BilinearCopyVerify | Verification $2\times32$ and agreement $32$ weights start at one. Small gates and mixture coefficients start at .001. | Keep $1/\sqrt{32}$ and LR one times Adam peak schedule. Verification and agreement use .015 decay. New scalar gates are exempt. |

### 3.4 Tied input and output, and a numerical transfer card

The embedding entry std is .02. The current base logits are $e_i^\top h_{\rm final}$. Keep .02 and D1 on the shared parameter, and insert a single multiplier $d_0/d$ on the vocabulary logits **before** CE, confidence computations and z-loss, consistently in training, evaluation and generation. With $\|\Delta e_i\|_{\rm rms}\le\eta$ and unit-RMS $h$, the logit change at fixed $h$ is bounded by $d_0\eta$. The input embedding step retains its own coordinate RMS. On an independent random input the initial logit std now scales as $.02d_0/\sqrt d$. The unscaled source gives $.02\sqrt d$. Tying makes self-token correlations especially important. A $1/\sqrt d$ readout would preserve random variance while allowing the coherent step to grow. Choose the coherent bound and monitor both statistics. A checkpoint needs this forward multiplier in its architecture metadata.

$V$ enters through predicted support, the D1 mean over $V-1$ non-BOS rows, occupancy and the partition function. For equal logits $\log Z=\log V_o$ exactly. Changing $V_o$ shifts the z-loss even with identical coordinate scales. Keep the existing z-loss coefficient $10^{-4}$ in the primary arm and report $\log Z-\log V_o$. Centering the loss itself would change the objective and belongs to a separate comparison.

| Proposed quantity, default peak and base FFN | Arena | Flagship | 2B | 7B |
|---|---:|---:|---:|---:|
| $\gamma_L$ | 1 | .85714 | .75000 | .54545 |
| $\gamma_D$ | 1 | .84615 | .73333 | .52381 |
| HC init std | .003000 | .001732 | .001342 | .001061 |
| HC / router LR | .000400 | .0001333 | .0000800 | .0000500 |
| Depth query LR before taper | .001600 | .0005333 | .0003200 | .0002000 |
| Pointer gate LR before taper | .001600 | .0006166 | .0003819 | .0002431 |
| Q head, semantic query or pointer tile LR | .02000 | .01155 | .00894 | .00707 |
| Dense up / down LR | .03000 / .02000 | .04062 / .01477 | .04062 / .01477 | .04062 / .01477 |
| Expert up / down LR | .02121 / .02000 | .02121 / .02000 | .02121 / .02000 | .02121 / .02000 |
| Static out LR | .04000 | .04899 | .05164 | .05657 |
| Semantic out LR | .02828 | .02449 | .02582 | .02828 |
| Tied forward multiplier | 1 | .33333 | .20000 | .12500 |

For example, the old pointer-V gain bound for an exact polar is $.02\sqrt{d/64}$, rising from .04 to .0693 at Flagship. Equation (2) holds it at .04. Unchanged expert aspect ratios explain why the same argument leaves expert rates alone. Every number here is a coefficient before any safety division by $b_U$.

**Cost.** Precompute all ratios from shapes. The rate-only arm adds no persistent per-parameter state or polar GEMMs. Fusing (5) into the transport coefficients needs scalar operations per token and two stream writes already present. An unfused interpolation of two streams at both writes and one depth-route interpolation costs at most about $3(4L+L-1)B d$ elementary FLOPs per full batch, plus up to $B V_o$ multiplies for logits, removable by scaling $h$ in the vocabulary path only. Changes to V1 widths, E5 splits and fallback roles require a fresh census. Exact SVD normalization is an analytical reference. The bounded implementation uses the reductions in Section 4.

## 4. Proposal B — Minimax polar steps and decoupled spectral decay

### 4.1 A polynomial with a stated domain

Let $X_0$ be the source's rescaled input, with $\sigma_{\max}(X_0)\le .97$. A zero tile stays zero. Work on the larger interval $[\ell,1]$ to leave slack above the largest singular value. A positive lower endpoint is essential. Every odd polynomial maps zero to zero, so a uniform lower bound of .85 on arbitrarily small singular values is impossible by continuity. In particular a matrix of rank one cannot be made full rank by this procedure.

For $X=U\Sigma V^\top$, the matrix map $p[X]=aX+bXX^\top X+c(XX^\top)^2X$ maps each singular direction by $p(x)=ax+bx^3+cx^5$. Use the minimax construction of [Polar Express, Theorem 3.1 and Appendix F](https://arxiv.org/pdf/2505.16932). On $[l,u]$ solve

$$
\min_{a,b,c}\max_{x\in[l,u]}|1-p(x)| .
$$

The functions $x,x^3,x^5$ form a Chebyshev system on a positive interval since a nonzero combination has at most two positive roots. Four alternating extrema certify optimality. With $x_0=l,x_3=u$ and two internal stationary points, solve

$$
a x_j+b x_j^3+c x_j^5+(-1)^j e=1,\quad j=0,1,2,3,
\qquad
x_{1,2}^2=\frac{-3b\mp\sqrt{9b^2-20ac}}{10c}.
\tag{7}
$$

Initialize the two interior abscissae at the quarter and three-quarter points, solve the four linear equations, replace the interior points by the indicated stationary points and repeat to convergence. Set the next interval to $[1-e,1+e]$. Equation (7) specifies the coefficients independently of decimal rounding. The fixed-degree composition is minimax on the declared initial interval in exact arithmetic. Neither mixed precision nor an arbitrary distribution of gradient singular values enters that objective.

The tables give **new interval-specific coefficients** from (7). `polar3` and `polar4` count quintic rounds. They differ from their first round onward. Reuse the source first Gram and its square for the initial scale by applying $b s^2$ and $c s^4$ to the unscaled Gram powers when $X$ is multiplied by $s$.

| Plan | Round | $a$ | $b$ | $c$ | Outgoing $e$ |
|---|---:|---:|---:|---:|---:|
| `polar3`, $\ell=.020$ | 1 | 7.7109692459 | -22.1137547905 | 16.2487430177 | .8459574731 |
| | 2 | 3.2152759873 | -2.4111720103 | .5013000136 | .5134808154 |
| | 3 | 2.2183077524 | -1.5939896229 | .4107478875 | **.0931175112** |
| `polar4`, $\ell=.005$ | 1 | 8.2987034914 | -24.4304981482 | 18.0903041931 | .9585095363 |
| | 2 | 3.9152209605 | -2.9211302322 | .5592232598 | .8377642372 |
| | 3 | 3.1746036571 | -2.3804328339 | .4978263935 | .4950745298 |
| | 4 | 2.1894628398 | -1.5672206835 | .4078871580 | **.0828469355** |

For example, the first `polar3` interior extrema occur at approximately .3746430080 and .8223221083. Its next interval is $[.1540425269,1.8459574731]$. A reproducible scalar certificate evaluates each polynomial at its endpoints and at every derivative root in its interval. Preserve outward rounding when generating an implementation manifest. The tabulated errors refer to the unrounded solution.

By induction on the mapped intervals,

$$
\|\operatorname{polar}(X_0)-P_j\|_2\le e_j,\qquad
\|P_jP_j^\top-I\|_2\le 2e_j+e_j^2
\tag{8}
$$

for a full-row-rank wide tile in the interval. Use $P_j^\top P_j$ for tall tiles and the support projector for rank deficiency with all positive modes covered. The first claim uses the polar partial isometry on the support. A quintic refinement $(15x-10x^3+3x^5)/8$ alone satisfies $p(1+y)-1=(20y^3+15y^4+3y^5)/8$. Thus the minimax error on $[1-e,1+e]$ is bounded above by $(20+15e+3e^2)e^3/8$, giving local cubic convergence. The finite-round table is more informative than that local bound at startup.

Coverage must be defined **after** the Schatten normalization. For rank $q$ and positive-spectrum condition number $\kappa_+$, ignoring floors, the smallest positive normalized mode is at least $.97/(q^{1/8}\kappa_+)$. This sufficient condition is conservative. For $q=256$ this bound certifies `polar3` at $\kappa_+\le24.25$ and `polar4` at $\kappa_+\le97$. The inequalities may fail on actual expert gradients. Modes below $\ell$ remain below the covered interval under these polynomials because each is increasing from zero to the left endpoint. Count them, their energy and their nuclear mass separately. A uniform certificate on all nonzero modes requires a verified lower endpoint.

### 4.2 Protect the bound through NorMuon

With no restriction on $D$ in Section 2, even $P=I$ can leave the band under imbalanced historical row energies. Introduce a bounded version of the row preconditioner. Let $d_-,d_+$ be the smallest and largest original positive row factors on nonzero rows, $R=1.04$, and define

$$
\alpha=\begin{cases}
1 & d_+\le R d_- ,\\
(R-1)/(R-1+d_+-R d_-) & \text{otherwise},
\end{cases}
\qquad
\widetilde D=(1-\alpha)I+\alpha D,\qquad
D'=\widetilde D\frac{\|P\|_F}{\|\widetilde D P\|_F}.
$$

Zero rows have no effect and the all-zero tile is returned directly. Solving $(1-\alpha+\alpha d_+)\le R(1-\alpha+\alpha d_-)$ yields the formula. The weighted mean of squared final factors equals one, hence every contributing factor lies in $[1/R,R]$. Singular-value monotonicity under positive diagonal multiplication gives

$$
\frac{1-e-\xi}{R}\le\sigma_i(D'P_{\rm computed})\le R(1+e+\xi)
\tag{9}
$$

on the covered ordered modes if the computed polar differs from the exact polynomial by operator norm at most $\xi$ and normalization is exact. For $\xi\le.01$, `polar3` gives approximately $[.8624,1.1473]$ and `polar4` gives $[.8723,1.1366]$. The requested $[.85,1.15]$ band thus has a concrete error budget. Include final row-arithmetic errors in the remaining slack. The band concerns the direction **before** learning rate, safety division or weight decay. Without the limiter report the measured post-row spectrum independently.

Large alternating coefficients invite cancellation. Keep Gram construction, squared Gram, polynomial combination, scale powers, row state and reductions in FP32 for the first implementation. For a conservative perturbation calculation use $L_j=|a_j|+3|b_j|M_j^2+5|c_j|M_j^4$ on a norm ball of radius $M_j$ enclosing exact and computed iterates. Telescoping the matrix products yields $\xi_{j+1}\le L_j\xi_j+\epsilon_j$ for local rounding error $\epsilon_j$. This can be very loose. The .01 budget is a verification requirement, never an assumed FP32 guarantee. Reusing the fast path in reduced precision requires a new certificate.

For A's bounded variant an upper bound is $b_U=R(1+e+\xi)$, also valid for the smaller modes by the monotonicity argument. For the source quintics, the fast polynomial maps $[0,1.203]$ into $[0,1.203]$ by evaluating its two positive stationary points and endpoints. The refinement does too. Every convex interpolation preserves that enclosure. Use $R(1.203+\xi)$ with the limiter or the actual maximum normalized row factor in place of $R$ without it. Keeping the same conservative denominator across comparisons removes an accidental LR change. The limiter may suppress useful neuron adaptation. Compare the limiter alone before crediting a polynomial.

### 4.3 GEMM and memory budgets

Put $s'=\min(r,c)$ and $l'=\max(r,c)$. A full dense GEMM counts two FLOPs per multiply-add. The Gram, its square and final rectangular multiply cost

$$
C(r,c)=4{s'}^2 l'+2{s'}^3,\qquad
F_j=j\sum_{\rm tiles} C(r,c).
$$

There are 15, 12 and 9 GEMMs per tile for five, four and three quintics. Batch grouping reduces dispatches. A three-round update saves 40% of GEMM arithmetic. A four-round update saves **20%**. With $f_3,f_4,f_5$ denoting fractions of the original polar FLOPs assigned to each plan, the saving is $.40 f_3+.20 f_4$. Reaching 30% requires $2f_3+f_4\ge1.5$. For example, `polar3` on all experts and `polar5` elsewhere would save 32.3% on Arena and 36.0% on Flagship **if** expert coverage permits. A half-and-half split between `polar3` and `polar4` by cost saves 30%. A full preliminary polar pass to choose the plan would destroy the saving.

| Full, V-Stack off, original splits | Polar5 GFLOP/step | Polar4 | Polar3 | Expert share | Expert-only 3, rest 5 saving |
|---|---:|---:|---:|---:|---:|
| Arena | 129.67 | 103.73 | 77.80 | 80.74% | 32.30% |
| Flagship | 9,415.26 | 7,532.21 | 5,649.16 | 90.07% | 36.03% |
| 2B design | 65,831.50 | 52,665.20 | 39,498.90 | 92.77% | 37.11% |
| 7B design | 383,329.54 | 306,663.63 | 229,997.72 | 93.22% | 37.29% |

For reproduction, with $f_i$ the actual shared or dense width and $R_m$ static sites, the sum for one round is

$$
\begin{aligned}
F_1={}&L[H C(h,d)+C(d,d)+C_{KV}]
 +2\sum_i C(f_i,d)+2J E C(w,d)\\
 &+R_m C(d,2m)+R_s[2a C(k,d)+C(d,av)]+3 C(64,d),\\
C_{KV}={}&2K C(h,d)\ \text{(Arena)},\qquad 2C(g,d)\ \text{(Flagship E5)}.
\end{aligned}
$$

Exclude any Adam fallback and replace $C_{KV}$ if A fixes per-head splitting. The Arena V-Stack width vector gives 128.92 GFLOP for five rounds. These estimates assume all registered gradients are present. They omit elementwise work, memory traffic, padding, precision conversions and model forward/backward. If polar GEMMs occupy fraction $\phi$ of runtime, reducing their work by $s_p$ gives an ideal speedup $1/(1-\phi s_p)$ under unchanged throughput and zero added overhead.

Reuse the grouped tile buffers. A simple working set of two rectangular and two square FP32 buffers for $b$ concurrent tiles costs $4b(2rc+2{s'}^2)$ bytes, excluding gradients, allocator copies, stored directions and persistent state. The source group target is 16,777,216 input elements with an override for an indivisible set of copies. Concurrent outputs and intermediate buffers raise peak memory above this target. The 2B and 7B banks exceed this input target. A future planner should chunk experts without slicing one logical matrix. The limiter adds row-wise reductions and $O(br)$ scratch when reusing the existing norm pass. The coefficient tables add constant storage.

### 4.4 Decoupled spectral weight decay

CWD contracts selected coordinates. Removing entries can increase the largest singular value by undoing cancellations. As a minimal example, the matrix with rows $(1,1)$ and $(1,-1)$ has norm $\sqrt2$. Shrinking its bottom-right entry toward zero increases its largest singular value. A spectral target needs an operator-level intervention.

Use the leading-mode idea of [spectral norm regularization](https://arxiv.org/abs/1705.10941) outside the momentum and polar maps. Orient each tile $W$ short-by-long, maintain a unit vector $u$ on its short side, and write

$$
y=W^\top u,\quad z=Wy,\quad
\widehat\sigma=\|y\|_2,\qquad
\theta=\delta_{g,t}\left(1-\frac{\tau_g}{\widehat\sigma}\right)_+,\qquad
W^+=(I-\theta uu^\top)W-\eta_g U.
\tag{10}
$$

Skip the decay term for zero $\widehat\sigma$, normalize $z$ for the next tracker if nonzero, and transpose back. The outer product is $uy^\top$ using the **old** $u$. Set $\tau_g=\sigma_{\rm fan}(c)(\sqrt r+\sqrt c)$ as an explicit scale proxy in the fan-in arm, or use the known norm in (4). The actual initial norm can lie above that design threshold. An additional $\tau_g=0$ control separates mode selection from thresholding. Use the .03 reference decay budget and remove CWD on treated tiles. Do not send this term through clipping, moment estimation or orthogonalization.

Since $0\le\theta\le1$, $\|I-\theta uu^\top\|_2\le1$ for every unit vector, even a poor estimate. With an exact leading vector the new pre-gradient norm is $\max(\sigma_2,\sigma_1-\delta_{g,t}(\sigma_1-\tau_g)_+)$. With an approximate vector the squared Frobenius norm falls by $(2\theta-\theta^2)\widehat\sigma^2$. The full update obeys $\|W^+\|_2\le\|W\|_2+\eta_g\|U\|_2$. Only the decay operator has a guaranteed nonexpansion property. For fixed $W$ and nonzero initial overlap, power iteration gives $\tan\angle(u_j,u_1^\star)\le(\sigma_2/\sigma_1)^{2j}\tan\angle(u_0,u_1^\star)$. Moving weights and repeated top singular values weaken tracking. Report the estimated leading gap and the residual $\|z-\widehat\sigma^2u\|$.

Two matrix-vector products and one rank-one subtraction cost about $6rc$ FLOPs per treated tile plus vector reductions. Persistent memory is $4\sum\min(r,c)$ bytes. For all base tiles this is 0.252, 1.889, 4.740 and 10.791 MiB across the four scales, with 0.116, 2.656, 11.009 and 39.981 GFLOP per step. These streaming reads can be bandwidth-bound. If performed every $k_d$ steps, combine the corresponding $\delta$ values by $1-\prod(1-\delta)$, account for tracker staleness and compare at matched cumulative decay. The product is exact for a fixed direction and zero threshold. Prefer a separate decay ablation with the polynomial held fixed.

### 4.5 What convergence can be claimed for the optimizer

Let $G$ be the lookahead, $P_\star$ its polar partial isometry and $\|\cdot\|_*$ the nuclear norm. If $\|U-P_\star\|_2\le e_U$, duality gives $\langle G,U\rangle\ge(1-e_U)\|G\|_*$. With the limiter a sufficient bound is $e_U\le R(e+\xi)+(R-1)$ by adding and subtracting $D'P_\star$. For uncovered modes replace the first polar error term by a nuclear-mass-weighted deficit before accounting for row scaling. Specifically, a below-threshold nuclear fraction $\nu$ contributes at most $\nu$ to the relative inner-product loss before row scaling because the composed polynomial is nonnegative. Then bound the additional loss by $\|D'-I\|_2\|P\|_2$.

Let $\mathcal L$ be lower bounded and $L_f$-smooth in Frobenius norm along each step, and let $D_t$ denote the **entire** step divided by its scalar LR, including decay. If $\|D_t\|_F\le M$ and $\langle\nabla\mathcal L_t,D_t\rangle\ge c_\star\|\nabla\mathcal L_t\|_*-\epsilon_t$ with $c_\star>0$, summing the descent lemma gives

$$
\min_{t\le T}\|\nabla\mathcal L_t\|_*
\le\frac{\mathcal L_1-\mathcal L_{\inf}+\sum_t\eta_t\epsilon_t+
(L_fM^2/2)\sum_t\eta_t^2}{c_\star\sum_t\eta_t}.
\tag{11}
$$

For the unscaled direction and covered support, $c_\star=1-e_U$ suffices with error at most $[c_\star+\|U\|_2]\|\nabla\mathcal L_t-G_t\|_*+\|\nabla\mathcal L_t\|_*\|D_t-U\|_2$. This follows by adding and subtracting $G_t$ and using duality twice. With bounded initial gap, $\eta\propto T^{-1/2}$ gives an $O(T^{-1/2})$ term plus the weighted error floor. Equation (11) is a conditional single-block result. It cannot certify nonconvex training across discrete route changes, stochastic lookahead mismatch or a biased sparse sampler. Its diagnostic value is that decreasing polynomial error may be irrelevant when momentum misalignment dominates.

## 5. Proposal C — AdEMAMix-Sinkhorn and Power-EMA

### 5.1 Move sparse momentum to observed rows

Suppose a row is hit independently with probability $p$. In the existing global-step EMA for a present tensor, $g$ intervening misses attenuate its old state by $.95^g$. A gap of 100 steps leaves about .0059 of the previous state. If $G$ counts misses before the next hit, the mean retained fraction is

$$
\mathbb E[\beta^G]=\sum_{g\ge0}p(1-p)^g\beta^g
=\frac{p}{1-(1-p)\beta}.
$$

With $p=.01,\beta=.95$ that fraction is about .168. E4 suppresses unobserved direction writes but still advances momentum. Semantic values instead use dense AdamW whenever the tensor gradient is present. A row with zero current gradient can still move under stored first and second moments. The two failure modes require different controls.

Borrow the two time constants of [AdEMAMix](https://arxiv.org/abs/2409.03137) and replace coordinatewise second-moment division on treated rows with active-set balancing. This is a new optimizer. Keep D1, semantic keys, reader projections, E2, routing feedback, and all other groups on their current paths. Treat only the two physical Engram tables and `bank.values.weight`.

1. Unscale, combine all microbatches and shared-reader contributions, and coalesce repeated row IDs **before** norm computation. For distributed training coalesce across owners before ZClip. Opposite contributions can cancel. A hit means strictly positive final gradient norm after clipping. Raw lookup count remains a diagnostic. Count a row at most once per successful step.
2. On Engram compute E4 $s_i$ from current hits separately per salt as in Section 2. On semantic values set $s_i=1$ for a hit. Let $x_i=s_i g_i$. Use the actual pair IDs $h_s n^2+i n+j$ for zero-based semantic head $h_s$ from the four-way gather. Marginal key histograms do not identify value rows.
3. For each hit increment a 32-bit event counter $j_i$ and update two FP32 buffers. Proposed Arena constants are $\beta_f=.95$, $\beta_s=.995$, slow fraction ceiling $\lambda=.25$. The momentum half-lives are 13.51 and 138.28 **hits**. Update each buffer before mixing the two estimates.

   $$
   m_b^+=\beta_bm_b+(1-\beta_b)x_i,\quad
   \widehat m_b=m_b^+/(1-\beta_b^{j_i}),\quad b\in\{f,s\},
   $$

   $$
   f_i=.95\widehat m_f+.05x_i,\quad
   \lambda_i=.25(1-\beta_s^{j_i})
   {\bf1}_{\langle \widehat m_s,x_i\rangle>0},\qquad
   z_i=(1-\lambda_i)f_i+\lambda_i\widehat m_s .
   \tag{12}
   $$

   The slow contribution ramps in event time. The sign gate rejects stale disagreement. Use stable one-minus-power evaluation and saturate the count once both corrections round to one. Misses leave both buffers and the counter unchanged.
4. Compact current hits. Balance $z_i$ across hits of each physical hash table or semantic head separately. Preserve the eleven-pass row-first, row-last convention. Define the activity threshold on the compact set and report the changed support. If a direction vanishes or $\langle g_i,u_i\rangle<.1\sqrt{c_i}\|g_i\|_2$ after balancing, use $\sqrt{c_i}g_i/\|g_i\|_2$ for that row. This fallback protects current descent on conflicting or single-row supports. Report its frequency and the column imbalance **after** fallback. For a single hit use the normalized gradient directly.
5. On a hit subtract $\eta_i u_i$, with $\eta_{\rm hash}=.00196F_t$ and initially $\eta_{\rm value}=.002F_t$. Keep E4's multiplicative collision decay on all present-table rows. Semantic values have no decay and no motion on a miss. With an empty compact set skip balancing. Distinguish an absent tensor, which skips its entire update. Preserve the original optimizer step order for loads and averages.

The unit-RMS semantic direction can exceed a mature Adam step. Predeclare a second Arena-only rate-matched control using the median live-row Adam direction RMS measured on a separate baseline calibration prefix. Freeze this scalar before any larger-scale use. No target-scale fitting is allowed. Keeping the original rate in the primary arm exposes the size of the change.

**Efficient E4 decay.** A reference implementation may sweep all rows. To avoid a dense pass, store $W_t=A_t Z_t$ per table, starting at $A_0=1$, and $A_t=A_{t-1}(1-\eta_t\lambda_{\rm tab})$ on each present step. On hits only set

$$
Z_{i,t}=
\frac{1-\eta_t\lambda_{\rm tab}(1-.85s_i)}{1-\eta_t\lambda_{\rm tab}}
Z_{i,t-1}-\frac{\eta_t}{A_t}u_i .
\tag{13}
$$

This exactly reconstructs E4's decay factors in real arithmetic. Gradients and SNR must be in physical $W$ units. Divide a gradient with respect to $Z$ by the **pre-update** $A$ if differentiation went through that product. Maintain $\sum Z^2$ by touched-row differences for V3's detached table RMS or retain a separately costed reduction. Renormalize $Z$ and reset $A$ if its magnitude falls below one half. Materialize physical weights for export, comparison and averaging. Accumulated roundoff and rebase traffic must be measured.

### 5.2 Sparse guarantees, failure cases and cost

At $j$ hits, a bias-corrected EMA is a convex combination with weights $(1-\beta)\beta^{j-l}/(1-\beta^j)$ on observations $l$. A gap of arbitrary length changes none of them. This eliminates attenuation caused solely by misses. Collisions still mix n-gram identities, and E4 can still shrink weights. If event gradients have constant mean and independent coordinate noise variance $\sigma^2$, the EMA variance is

$$
\sigma^2\frac{1-\beta}{1+\beta}\frac{1+\beta^j}{1-\beta^j}.
$$

For means drifting by at most $\Delta$ per hit, the lag bias is at most $\Delta\beta/(1-\beta)$. For constant means the asymptotic variance factors are .02564 and .002506. Their estimates are correlated because they use the same gradient history. A data-dependent sign gate invalidates a naive independent-variance calculation. When drift follows elapsed tokens, a stale memory can be arbitrarily wrong after a long gap. Report disagreement by gap length and by estimated collision multiplicity.

For strictly positive squared compact entries $A_{ij}=z_{ij}^2$, define
$\Lambda=\max_{i,k,j,l} A_{ij}A_{kl}/(A_{il}A_{kj})$ and $\rho=(\sqrt\Lambda-1)/(\sqrt\Lambda+1)$. By [Franklin and Lorenz](https://www.sciencedirect.com/science/article/pii/0024379589904904), positive diagonal scaling contracts in Hilbert projective distance. Each multiplication by $A$ or $A^\top$ contracts by at most $\rho$ and reciprocal rescaling preserves that distance. Five full row-column cycles contract the scaling-vector error by at most $\rho^{10}$ before the last row pass, ignoring numerical floors. A sparse support can make $\rho=1$. No eleven-pass accuracy promise applies then. With $b$ live rows and $c$ columns, report $\max_j|\sum_i u_{ij}^2/b-1|$ and per-row RMS. Zero columns and structurally infeasible marginals must be visible.

For $L_f$-smooth loss on the current active subspace with the actual current gradient, no decay and common step $\eta$, the fallback rule and $\|u_i\|_2\le\sqrt{c_i}$ imply

$$
\mathcal L(W^+)-\mathcal L(W)
\le -.1\eta\sum_{i\in H}\sqrt{c_i}\|g_i\|_2
 +\tfrac12L_f\eta^2\sum_{i\in H}c_i .
$$

This conditional descent bound concerns the observed objective. A rare row's full-data gradient remains uncertain. Decay, changing routes and minibatch noise need the extra terms in (11).

Let $X=(M_b+M_t)m$, $Y=a n^2v$, $N_r=4(M_b+M_t)+a n^2$. Original sparse state costs $4X+8Y$ bytes. Two FP32 first moments plus one 32-bit count per row use $8(X+Y)+4N_r$ bytes. The increment is $4(X+N_r)$ because the semantic slow state replaces the Adam variance buffer. Keeping Adam variance as well adds $4Y$. Dense state is the safe worst-case allocation even if the update gathers only active rows.

For $Q=\sum_{i\in H}c_i$ active scalars, each balancing pass takes about $3Q$ ordinary operations (square, accumulate and rescale), plus one root and reciprocal per reduced vector. Eleven passes cost about $33Q$. A straightforward fused pair of EMA updates takes $6Q$, bias correction $2Q$, lookahead and mixing about $6Q$, two alignment dots about $4Q$, row norms, SNR, final scaling and weight application roughly another $8$ to $14Q$. Budget **59 to 65 ordinary operations per active scalar**, plus row functions, coalescing, gathers, scatter writes and fallback. These are counts under reciprocal multiplication. Exact totals depend on fusion. A dense gradient scan adds $O(X+Y)$ and row compaction alone cannot eliminate it. V3 needs (13) or a dense statistic. On small $n$ semantic values may be almost dense, making eleven reductions considerably more expensive than AdamW.

### 5.3 Continuous power-law averaging in accepted tokens

Adopt the power-function profile studied by [Karras et al., Appendix C](https://arxiv.org/abs/2312.02696), with a discrete rule for unequal batch sizes. Let $u_t=\sum_{i\le t}B_{v,i}$ be strictly increasing on accepted nonempty updates. Define $W(u)=W_t$ on $(u_{t-1},u_t]$ using the committed model and routing biases. For power $p>0$ define

$$
A_p(u)=\frac{1}{u^p}\int_0^u p s^{p-1}W(s)\,ds,
\qquad
A_{p,t}=A_{p,t-1}+\alpha_{p,t}(W_t-A_{p,t-1}),
\qquad
\boxed{\alpha_{p,t}=1-(u_{t-1}/u_t)^p}.
\tag{14}
$$

The recursion follows by splitting the integral at $u_{t-1}$. Initialize from the first accepted weights. Thereafter use $-\operatorname{expm1}(p\operatorname{log1p}(-B_{v,t}/u_t))$ in high precision for the scalar. Never exponentiate a raw token counter. The effective survival is exponential in log token time. There is no planned end step, manual start boundary or snapshot interval. No skipped AMP update changes $u_t$.

Choose three profiles **$p=50,100,200$** on Arena and freeze them. In continuous time the fractional age $1-s/u$ has mean $1/(p+1)$ and tail probability $\Pr(\text{age}>z)=(1-z)^p$. The median age is $1-2^{-1/p}$. A continuous linearly increasing tail of width .03 has mean age .01, and a quadratic one has .0075. The middle profile approximates the first moment of the linear tail. It assigns nonzero weight outside that tail and diverges further when the source window hits either clamp.

| Power | Mean age as % of history | Mass in last 3% | Approximate effective samples at $T$ equal steps |
|---|---:|---:|---:|
| 50 | 1.961% | 78.19% | $.0396T$ |
| 100 | .990% | 95.24% | $.0199T$ |
| 200 | .498% | 99.77% | $.009975T$ |

For equal steps the exact weights are $w_{i,T}=(i^p-(i-1)^p)/T^p$. They sum to one. The effective sample count is $1/\sum_i w_{i,T}^2\sim T(2p-1)/p^2$ for fixed $p>1/2$. This gives the variance reduction only for independent noise. For correlated iterates the covariance is $\sum_{ij}w_i w_j\operatorname{Cov}(W_i,W_j)$. Under a common locally positive semidefinite quadratic loss with Hessian $H$, the weighted mean loss minus the loss at the average is exactly $\frac12\sum_i w_i\|W_i-A\|_H^2$. The average can still underperform the last iterate. Interpolating across incompatible route assignments can make a new loss barrier.

**Tracking bound.** For a trajectory within $D$ parameter-norm units per unit fractional time of its endpoint in the sense $\|W(s)-W(u)\|\le D(1-s/u)$, averaging bias is at most $D/(p+1)$. For a convex objective and individual excess risk bounded by $C i^{-q}$, $0<q<p$, Jensen and the weights above give excess risk at most $C p T^{-q}/(p-q)$ by integrating $x^{-q}$ over each step interval. These are trajectory or convex bounds. For Kora, directly measure raw-to-average interpolation loss, route flips and held-out BPB.

### 5.4 CPU FP16 implementation and the bandwidth constraint

Keep three eligible-weight arrays in CPU FP16 and compute each update in FP32 before stochastic rounding to FP16. Stream one physical model chunk once to all three profiles, in optimizer-commit order. Include routing biases and preserve the current EMAs exactly as in `TriSwa::install_candidate`. A committed snapshot must be immutable during transfer. Chunk version fencing or a separately costed staging copy is necessary. A lagging consumer must apply backpressure. Dropping snapshots changes (14).

Deterministic FP16 round-to-nearest can freeze when $\alpha_{p,t}|W-A|$ drops below half an ulp. Use independent counter-based stochastic rounding keyed by logical element, profile, accepted step and run seed. Between adjacent representable numbers $l<h$, choose $h$ with probability $(x-l)/(h-l)$. The local error has zero conditional mean and variance at most $(h-l)^2/4$ if finite and in range. For deterministic input weights, with rounding error $\epsilon_i$ on each stored average,

$$
\widehat A_T-A_T=\sum_i(u_i/u_T)^p\epsilon_i,\qquad
\mathbb E|\widehat A_T-A_T|^2
\le\frac14\sum_i(u_i/u_T)^{2p}\operatorname{ulp}_i^2 .
$$

This accumulation can be material. For an independently rounded input transfer there is an additional error with weights $w_{i,T}$, shared across profiles. FP32 transfer avoids that term. Detect out-of-range values and nonfinite states before committing the averaging update. Compare against a continuously updated FP32 reference. If the error budget fails, price FP32 accumulators at $12P_\star$ bytes or keep Tri-SWA. Neither silent saturation nor a full unbudgeted error-feedback tensor is acceptable.

With $P_\star=P+JE+2R_san$ eligible entries, ignoring array headers, the three FP16 arrays use $6P_\star$ bytes, a **25%** persistent saving against the source's $8P_\star$. A single packed FP16 transfer still costs $2P_\star$ bytes per accepted step, or $4P_\star$ for FP32. CPU read-modify-write costs a minimum of $12P_\star$ bytes for the arrays plus at least one input read, and $9P_\star$ scalar FLOPs before conversions and random rounding. The required sustained transfer and host memory rates at $f_{\rm step}$ updates per second are at least $2P_\star f_{\rm step}$ and $14P_\star f_{\rm step}$ bytes/s respectively in the packed case. This is constant in the number of past snapshots and linear in model size **per step**. In contrast, the original WSD path observes at most 16 full snapshots over the run.

For a 7B design at one accepted step per second, the optimistic transfer floor is 13.17 GiB/s and the CPU traffic floor is about 92.19 GiB/s before staging, conversion or random number generation. At five steps/s multiply both by five. First profile real host bandwidth and overlap. If the streaming path exceeds the time budget, retain the original averages or declare a separate chunked approximation. Replacing a block of input models by its last model at token endpoint $b$ gives the same recursion with $\alpha=1-(u_a/u_b)^p$ for a constant block. For varying weights its error is bounded by the maximum within-block distance to the block endpoint times that block's probability mass, summed over blocks. Label this approximation separately in the results.

A possible exact saving on sparse, unchanged rows is lazy catch-up using the last materialized token time per row and (14) immediately before the next change, then a final flush. Charge those timestamps separately. E4's idle decay violates the constant-row premise. The reference budgets below assume no lazy averaging.

## 6. Resource ledger and integration contract

### 6.1 Reproducible state accounting

Let $P$ denote the Full stored count, $P_M$ the number of NorMuon scalars, $R_M$ their output-row count, $P_S=Vd+X$ the BalancedNesterov scalars, and $P_A=P-P_M-P_S$ the AdamW scalars. Under the source alignment conditions and no fallback,

$$
\begin{aligned}
P_M={}&L(2d^2+2dg)+2d\sum_i f_i+2JE dw+2R_m m d\\
&+R_s(2akd+avd)+3(64)d,\\
R_M={}&L(2d+2g)+\sum_i(f_i+d)+JE(w+d)+R_md\\
&+R_s(2ak+d)+3(64),\\
S_{\rm opt}={}&4(P_M+R_M+P_S+2P_A)\ \text{bytes}.
\end{aligned}
$$

Here $R_m m d$ denotes the number of static sites times memory width times model width. E5 partitions do not change the sum of output rows. Subtract any fallback matrix and its rows from $P_M,R_M$ and add its entries to $P_A$. These counts describe fully materialized moment tensors. Optimizer state is allocated lazily in the source.

| Base Full model | $P_M$ | $R_M$ | $P_S$ | $P_A$ | Moments, GiB | C extra, MiB | Moments + C, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arena | 19,251,200 | 71,360 | 5,505,280 | 670,605 | .0975 | 5.6875 | .1030 |
| Flagship | 442,613,760 | 537,856 | 58,720,256 | 9,085,485 | 1.9373 | 136.25 | 2.0704 |
| 2B design | 1,834,762,240 | 1,341,760 | 142,606,336 | 51,973,574 | 7.7585 | 401 | 8.1501 |
| 7B design | 6,663,569,408 | 3,047,872 | 335,544,320 | 71,196,329 | 26.6155 | 1,057 | 27.6478 |

Arena V-Stack preserves the same stored census while moving 2,560 scalars out of the polar group and removing five polar rows. Its base moment total is 104,686,420 bytes, compared with 104,676,200 for plain Arena. Add Section 4.4's tracker if enabled. A, bounded row scaling and the polynomial tables require no additional persistent parameter-sized buffers.

| Base Full model | Eligible $P_\star$ | Current CPU FP32 pair, GiB | Three CPU FP16 profiles, GiB | Minimum packed transfer, GiB/step |
|---|---:|---:|---:|---:|
| Arena | 25,428,717 | .1895 | .1421 | .0474 |
| Flagship | 510,422,861 | 3.8029 | 2.8522 | .9507 |
| 2B design | 2,029,348,742 | 15.1198 | 11.3399 | 3.7800 |
| 7B design | 7,070,316,841 | 52.6780 | 39.5085 | 13.1695 |

A GiB is $2^{30}$ bytes, a MiB is $2^{20}$ bytes. These are payload estimates. Excluded are FP32 masters and gradients (another $8P$ bytes when dense), activation storage, load feedback, cached identities, ZClip scalars, descriptors, allocator fragmentation, scratch, backups, in-flight copies and evaluation models. A full host backup for raw candidate selection alone costs about $4P_\star$ bytes. A memory feasibility decision must include peak live allocations.

### 6.2 State transitions, restart and inference

1. **Prepare.** Bind the source schedule, ordered tile manifest, variant, LR and initialization ledger, optimizer state version and token clock. Apply regularizers. Use the same dropout and data cursor for paired comparisons.
2. **Accumulate.** Unscale AMP gradients, check the loss and all gradients including NorMuon, coalesce duplicate sparse indices and collect exact bucket norms once. On overflow follow the scaler retry policy. Preserve the last accepted optimizer, routing and averaging state.
3. **Propose.** Clip only eligible groups. Compute the current Nesterov lookahead, the chosen polynomial from original inputs, row adaptation, optional spectral decay and the sparse event updates. If retrying a tile with a different polynomial, reuse the pre-update lookahead and old row EMA. An EMA must advance exactly once.
4. **Commit.** Apply weights, then route-count feedback and reader-gate EMA, then record the accepted step and physical-weight averages. Use a single logical commit index for all three profiles. A checkpoint waits for the same index on the host. A failed transfer must be replayed from its immutable snapshot or recovered from the last consistent checkpoint.
5. **Persist.** Save source-compatible raw model and load states plus a versioned optimizer extension. Include normalization and tile policy, coefficient identifiers and threshold, row limit, spectral vectors, sparse counters and both moments, table scales, aggregate sums, rebase status, profile powers, FP16 payload bits, accepted token count, stochastic-rounding seed, scaler, bucket clocks and cursor. Reject mismatched shapes, duplicate roles, nonfinite scales or partial profile sets before replacing live state. A legacy semantic variance tensor cannot be reinterpreted as a slow first moment. Either retain the legacy optimizer or declare an explicit cold start.
6. **Evaluate.** Install a candidate into a disposable model with the committed routing biases for that candidate and the source EMA exclusion policy. Keep raw optimizer and model synchronized for resume. Never resume training an averaged candidate with raw moments silently attached.

B and C change optimizer state and candidate weights only. Their deployed forward graph can remain unchanged. A changes the transport, route interpolation and tied readout. A future exporter and cached decoding path must honor those factors. Require an architecture version or a proven algebraic fold. In particular folding the vocabulary gain into a tied table would also change the input streams.

## 7. Prioritized Arena25M ablations and verification protocol

All entries are proposed future work. The priorities rank information value per unit of compute. A row is a decision point, never an instruction to launch a queue. Follow the [Burn benchmark protocol](../../BENCHMARK_PROTOCOL.md) for future device work. Profile first, optimize identified bottlenecks, then authorize each local GPU run separately. Check process ownership before any such run. Do not start a paid run without a budget check and explicit authorization.

### 7.1 Reference and controls

Use Full Arena, `Optim510M`, v3.0 dynamics, E2/E4/E5, ZClip-4, monolithic pointer V and `CosineArena`. Keep two references, plain and V-Stack. Use V-Stack for the main quality decision and plain Arena to expose interactions with the extension groups. State the actual schedule kind, split manifest, BOS mask, bucket map, precision and D2 curve in every record. Preserve model initialization, document ordering, dropout streams, E2 draws, routing tie order and loss reduction across paired arms. Where shapes differ, pair random streams by parameter role.

For arithmetic isolation use the existing short profile shape of eight sequences, accumulation four, context 1,024 and CE chunk 512. This yields 32,768 scheduled tokens per step. Profiled phase timings and unprofiled sustained throughput serve different purposes. For the real-data track use the same unique-byte manifest, byte-length map and held-out document IDs, with a predeclared context curriculum if enabled. At the source Arena horizon of $T=8{,}045$, $B=32{,}768$, the schedule has warmup 241, $W=241$ and 18 observations from 7,804 in strides of 15 plus the endpoint. Keep the final partial-batch handling identical. Do not infer the horizon from the illustrative counts in Section 1.

Use seed 4829 for mechanical screening, paired 4829 and 9059 for a preliminary quality comparison, and at least three independent paired training seeds for finalist claims. A prefix retains the full planned schedule horizon. A short optimization run cannot settle late-training retention or SWA quality.

### 7.2 Decision matrix

| Priority | Arm and paired reference | One change or factorial contrast | Primary evidence and rejection condition |
|---|---|---|---|
| P0 | R0, R1 | Plain and V-Stack source references | Verify counts, effective tokens, optimizer share, routing and held-out baselines. Stop on any nonfinite state or corrupt resume. |
| P0 | B0 vs R1 | Offline spectral census by role from future sampled lookaheads, no update change | Record normalized singular values, nuclear mass below .005/.020 and row-factor spread. Refuse an unconditional band claim on uncovered tiles. |
| P1 | B1 vs R1 | Row limiter only, original five rounds | Measure how often adaptation is suppressed and whether BPB shifts. This isolates a potentially costly loss of row flexibility. |
| P1 | B2, B3 vs B1 | Four rounds, then three rounds, with equal limiter and denominator policy | Check (7)–(9), orthogonality, nuclear alignment, optimizer time and full-step time. Record failures by shape. |
| P1 | B4 vs B1 | Freeze one role-based map of three, four or five rounds on Arena | Recompute $f_3,f_4,f_5$ including fallbacks and retries. Require at least 30% realized polar arithmetic savings to claim the cost target. |
| P1 | C0 vs R1 | Shadow raw, Tri-SWA and all three Power-EMA profiles on identical trajectories | Separate kernel shape, FP16 error and transfer overhead. Reject continuous CPU offload if it stalls training beyond budget. |
| P2 | C1 vs R1 | Engram event clock alone with fast moment, then compact balancing as a separate contrast | Report missed-row movement, collision decay, fallback rate and rare BPB by hit gap. |
| P2 | C2 vs C1 | Add slow moment, then sign gate, with E4 unchanged | Distinguish event-time retention from long-memory interference. Reject a benefit confined to hot buckets. |
| P2 | C3 vs R1 | Semantic values only, dense AdamW vs event AdamW vs event-balanced single and dual moments | Match live-row update RMS in the calibration control. Require pair coverage and reader gates to remain healthy. |
| P2 | A0 vs R1 | Reference-size identity for the coefficient-only rule, same split and original normalization | At reference dimensions all rate ratios and gains must be one. Isolate any intentional differences in epsilon, initialization or decay. |
| P2 | A1, A2 | Width-only and depth-only shape ladders, original rules vs (2), (3), (5) | Use role-wise coordinate and RMS-gain checks. Arena alone cannot establish scale transfer. |
| P2 | A3 | Joint ladder, per-head vs production KV, tied multiplier on/off, then (4) vs fan-in initialization | Reject drift localized to a changed partition or a collapsing value feature. Keep the vocabulary and data fixed first. |
| P3 | B5 | Replace CWD by (10), threshold on/off, with the selected polynomial fixed | Compare leading norms, tracker residual, achieved shrink, update alignment and BPB. Account for extra reads. |
| P3 | F | Selected A, B and C mechanisms with leave-one-out controls | Attribute interactions, compare raw and selected endpoints, then freeze the recipe before any target run. |

A staged ladder can use $d\in\{256,384,512\}$ with $h=64$, $H/K=2$, $L=12$ and proportionally scaled trunk widths. Hold memory capacities fixed for the first width contrast. Use $L\in\{12,16,20\}$ at $d=256$ for depth, keeping two static and three semantic sites. Keep the first two and last two layers dense on this ladder to preserve the Arena pattern, then introduce the all-routed-after-layer-one topology separately. Validate shape and alignment before interpretation. In the V-Stack ladder supply the proposed V1 lift explicitly or declare V1 disabled. A silently missing pyramid would invalidate a transfer conclusion.

### 7.3 Mechanical evidence required before a long run

| Area | Prospective verification |
|---|---|
| Source parity | On Mini and Arena enumerate every parameter once, check both BOS edges, tall/wide orientation, per-head and packed KV partitions, folded gains and 3D expert ordering. With all new mechanisms disabled, require unchanged source updates and snapshot indices. |
| Polar arithmetic | Compute an independent high-precision reference on zero, rank-one, repeated, near-threshold, diagonal, rotated tall/wide and ill-conditioned tiles. Check derivative roots and endpoints at every stage. Report $\Vert P-P_\star\Vert _2$, row spread, post-row mode extrema, below-threshold nuclear mass and relative Frobenius drift. Reject nonfinite or sign-reversing outputs. |
| Scale transfer | Measure initial residual RMS, stream difference/mean RMS, pre-gate logits, softmax entropy, router score gaps, actual $\Vert \Delta W x\Vert _{\rm rms}/\Vert x\Vert _{\rm rms}$, signed gradient alignment, CWD activity, clipping fires, moment-to-epsilon ratios and D1 means at matched token fractions. Report medians and tails by logical role. |
| Sparse updates | Include a row hit twice across microbatches, exact cancellation, a no-hit tensor, an absent tensor, one live row, a zero column, long gaps, conflicting collisions and reuse of the same semantic pair across readers. Compare dense E4 decay with (13) through a rebase. Verify no semantic motion on misses. |
| Averaging | Compare (14) with direct weighted sums for constant, ramp and impulse sequences, unequal valid-token increments, overflow retries, candidate installation and checkpoint restart. Record FP16 stagnation, rounding bias, max error, route flips and held-out drift against FP32. |
| Failure recovery | Interrupt before and after a load commit, during averaging transfer and immediately after a counter increment. Require a consistent raw checkpoint, unchanged accepted-step count on retry and reproducible rounded averages given the same seed. Reject any partial optimizer extension. |

Measure effective tokens/s using synchronized elapsed wall time, attempted tokens/s separately, warmup boundaries, overflow retries, peak live and reserved memory, device-to-host bytes, CPU queue lag, and the four existing phases `Data+Layout`, `Fwd+CopyCE`, `Bwd+Accum` and `Optim+Commit`. Within the last phase distinguish polar GEMMs, balancing, clipping, spectral tracking, load feedback and averaging. For a speed claim use the benchmark protocol's reproducible median gain above 5% across at least three separately approved warm runs per finalist. A reduction in estimated FLOPs alone cannot pass that gate.

### 7.4 Statistical decision and zero-retuning transfer

Use [the held-out evaluator](../../src/eval.rs) and report each domain's rate $\mathrm{BPB}=\sum_i(-\log p_i)/(\ln(2)\sum_i b_i)$ for scored byte counts $b_i$. Mix BPB is $.45\,\mathrm{en}+.30\,\mathrm{cosmo}+.25\,\mathrm{code}$, with Wiki held out separately. Prespecify rare n-gram strata using training-only frequencies and time since last hit. For cross-tokenizer comparisons define the rare events on common byte spans, respect document boundaries and report scored-byte coverage. Complement BPB with semantic pair and marginal occupancy, per-reader gate health, expert utilization, contextual copy accuracy and, where available, downstream code and completion scores.

Split documents into development and locked evaluation partitions. Select averaging profile on development data only, always include raw and always report raw-to-raw. This prevents a method with more candidates from winning through repeated evaluation. Estimate paired differences by resampling paired seeds and paired documents within each domain and recomputing the byte ratios. Report each seed, a 95% interval and worst-domain change. With few seeds, a document-only interval describes sampling over documents conditional on those seeds. Use family-wise correction for multiple finalist claims or reserve a single locked comparison.

Freeze the following proposed engineering thresholds on Arena before examining target-scale results.

- **Fidelity.** No nonfinite states, lost updates, unexplained role changes or mismatched resume. Require (9) on all covered reference modes, report the uncovered fraction, and require at least 99% nuclear mass coverage on each role assigned to a fast polynomial. If a target violates a bound, report the original locked recipe as failed even if a safe fallback completes training.
- **Speed arm.** Require the throughput gate above, an upper 95% bound on candidate-minus-control Mix BPB no larger than +.0005, and no Wiki or rare upper bound above +.0010. Otherwise classify as inconclusive or regressed.
- **Quality arm.** Require an upper 95% bound below zero on the designated primary difference, with the same guardrails and no more than 5% loss in effective throughput. For sparse memory designate rare BPB as primary and protect Mix at +.0005. For averaging require FP16-minus-FP32 absolute Mix drift at most .0002 and separately report host overhead. A statistic computed from a single training trajectory is exploratory.
- **Scale arm.** At matched fractions compare the median observed RMS gain of each major role with its reference and flag ratios outside $[.5,2]$, saturation or route collapse. The flag is diagnostic. Promotion needs the held-out criteria and acceptable resource use as well.

**Freeze protocol.** Choose constants, precision, polynomial role map, thresholds, powers, group exceptions and candidate-selection rule once on Arena. Record the full optimizer and schedule manifest. Run a fixed-token, fixed-tokenizer width/depth comparison first. Then change vocabulary, routing capacity and schedule one at a time where feasible. Evaluate native Flagship WSD with a matched source-optimizer control and repeat on the explicit 2B family only after acceptance. Compare the same underlying bytes within each native tokenizer experiment. Treat 7B as a resource projection until independently authorized and dimensioned. A separately labeled diagnostic LR sweep can estimate regret against a target-tuned oracle after the locked comparison. Any target-selected change becomes a new recipe and forfeits the zero-retuning claim for that comparison.

## 8. Recommendation

For **v3.1**, begin with the expert spectral census and the row-limiter control. They determine whether a three-round expert path has enough covered work to justify the speed target. Evaluate sparse event time independently on Engram before replacing semantic AdamW. Record the cost of continuous host averaging on the same trajectory and retain Tri-SWA when bandwidth or rounding dominates.

For **v4.0**, treat the forward multipliers in (5), the depth-route displacement and the tied readout as a single versioned architecture contract. Publish the exact invariants and the empirical transfer result separately. A failure at Flagship distinguishes a geometry error, an exposure shift or a schedule effect only if the corresponding controls survived the experiment.
