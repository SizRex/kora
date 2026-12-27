# Beyond two streams in Kora

## Residual transport, sparse depth routing and memory specialization for v3.1 and v4.0

**Architecture proposal 01 | Theory and experimental design | December 2026**

### Abstract

Kora already has a non-expansive two-stream residual matrix. Its weakness is directional. With the projection logits at their prior, the direct path preserves the stream mean but retains only 6.14% of an initial stream difference after 14 blocks. The actual network can regenerate that difference through branch writes, and the same controls can amplify gradients. A soft penalty on projection norms gives little information about either effect.

This paper separates three decisions. **A** compares stochastic mixing with rotations at fixed controller size. Three streams are the smallest system with a continuously learnable, mean-preserving rotation. **B** replaces four routing mechanisms with one rank-two coefficient map, including a signed terminal read and a typed value path. It starts as an exact identity on the stream state. **C** separates lexical and semantic writes, reserves a third stream for shared structure, and lets the copy mechanism retrieve and verify through different representations. The first recommended comparison pairs a three-stream rotation with a three-stream stochastic control at the exact Arena parameter budget. Defer the depth redesign until the cost and utility of stream contrast are known.

All costs below are analytic. Quality ranges are decision priors. No candidate has been trained, benchmarked or validated in this study.

## 1. Reference model and scope

The reference is the **Full** Burn model with `with_vstack(true)`. Layer indices start at zero. There are $N=2L$ local writes, one after attention and one after the FFN in each block. Let $g$ count KV heads, $v=64g$ be the total value width and $M=BT$ count physical token rows. For a single token, $X\in\mathbb R^{K\times d}$ has stream rows $s_i^\top$. Feature vectors in equations are columns. Token-local equations extend to whole documents by stacking rows. A branch Jacobian can couple causal positions.

| Quantity | Arena 25M | Flagship 510M |
|---|---:|---:|
| $d,L,N$ | 256, 12, 24 | 768, 14, 28 |
| Query heads, $g$, $v$ | 4, 2, 128 | 12, 4, 256 |
| Routed blocks, experts, selected | 2-9, 12, 2 | 2-13, 24, 2 |
| Engram writes | 1, 10 | 1, 10 |
| Semantic writes | 3, 6, 9 | 3, 7, 10 |
| Pre-route hidden anchors | 0, 3, 6, 9 | 0, 3, 6, 9, 12 |
| V4 value sources | 0, 3, 6 | 0, 3, 6 |
| DepthBackout sources | 3, 6, 9 | 3, 6, 9 |
| Base stored / active | 25,427,085 / 13,630,605 | 510,419,501 / 160,064,045 |
| **V_Stack stored / active** | **25,427,085 / 13,630,605** | **510,428,191 / 160,072,735** |

[Preset shapes and census](../../src/config.rs) and [the module census](../../src/model.rs) count inactive parameters as unselected expert matrices only. All proposed routing parameters are active by this convention. The Flagship factory defaults to `vstack = false`. Enabling the stack adds $2(d+3)$ Engram parameters, $3(3d+9)$ reader parameters, $27g$ value logits and 101 V5 parameters, or 8,690 in total. The Arena increments sum to 2,992. Its FFN widths sum to 4,603 instead of 4,608 and it fixes 432 post-norm gains at one, exactly paying $5(512)+432=2,992$. All subsequent deltas use the stacked reference, including at Flagship size.

### 1.1 What crosses a block boundary

Use $r_n(x)=\sqrt{x^\top x/n+10^{-5}}$ and $n(x)=x/r_n(x)$, with dimension inferred when unambiguous. Write $\operatorname{sg}$ for a stopped gradient. In [`forward_inner`](../../src/model.rs), a half-width channel permutation $R$ seeds $s_0=e+0.05Re$ and $s_1=e-0.05Re$. Define $b=(0.6,0.4)^\top$ and $x=X^\top b$. At a multiple of three the hidden anchor is $A_i=n(x)$, computed **before** routing and memory. In V4 the new anchor becomes eligible only after the current hidden read. The base path appends it before that read and uses only $V_0$ for value routing.

For layer $i>0$, set $a_i=\lceil i/3\rceil$ and $b_i=\min(a_i,3)$. [`DepthRoute`](../../src/layers.rs) implements

$$
(\pi_\varnothing,\pi_1,\ldots,\pi_{a_i})
 =\operatorname{softmax}(\iota_i+\log a_i,\{q_i^\top A_j\}_{j<i}),
\qquad
x'=\pi_\varnothing x+r_d(x)\sum_j\pi_j A_j,
\qquad X'=X+\mathbf1(x'-x)^\top.
$$

Here and below, an anchor index ranges over eligible layers only. The query has initialization standard deviation $0.1/\sqrt d$, and $\iota_i=2.2$. Equal zero anchor scores give $\pi_\varnothing=\sigma(2.2)\approx0.90025$ independently of anchor count. The null offset compensates for count, while large learned scores can still dominate it. At layer zero there is no depth read.

The stack applies this common shift first, then Engram, then the semantic reader, each memory site recomputing its own $0.6/0.4$ input. At Flagship layer 10 the semantic query therefore sees the Engram update. [`KoraBlock::forward_kora`](../../src/model.rs) then executes two independent [`Mhc2`](../../src/layers.rs) controllers. Each reads a hidden vector, applies learned RMSNorm and its own causal Canon4, evaluates one branch and writes both streams. The attention branch is gated GQA with QK normalization and partial RoPE. The FFN branch adds the selected expert result to the shared ReLU-squared path where routed. Canon4 computes

$$
C_t(z)=w_0\odot z_t+\sum_{j=1}^3
 \mathbf1[\mathrm{rel}_t\ge j]\,w_j\odot z_{t-j}.
$$

Its initial taps are $(1,0,0,0)$ per feature. The document-relative mask and the order **read, normalize, convolve, branch, write** are invariant across the designs.

Before the attention value contraction, each KV head $h$ uses

$$
V'_{i,h}=V_{i,h}+\sigma(v_{i,h})
  \left(\sum_{j\in F_i}\omega_{i,hj}V'_{j,h}-V_{i,h}\right),
\quad F_i=\{0,3,6\}\cap[0,i).
$$

The reference is the sole source if $b_i=1$. Otherwise $\omega$ is a per-head softmax with initial logits $(2,-1,\ldots)$. The lerp logit starts at $-1.5$. Stored value anchors are **post-mix** values. Later anchors can carry an indirect contribution from layer zero. Value weights are static across tokens, whereas the hidden weights depend on the input. Finally,

$$
u=X_{\rm end}^\top(\beta,1-\beta)^\top,\qquad
y=u-r_d(u)\sum_{j=1}^3\lambda_j A_{3j},\qquad
h_{\rm LM}=\gamma_f\odot n(y).
$$

The trainable $\beta$ starts at 0.6 and the three signed $\lambda_j$ start at zero. Neither has a simplex constraint. The fifth Flagship tap is available for depth routing and KoraFlash, outside this subtraction. Both the tied head and [`DualCopyDoc`](../../src/copy.rs) currently consume $h_{\rm LM}$.

### 1.2 What enters through memory

[`memory.rs`](../../src/memory.rs) uses a common write form at each V2 or V3 site,

$$
s_i^+=s_i+\alpha_i R_i f,\qquad
R_i=\operatorname{sg}(r_d(s_i)),\qquad
\alpha_i=c\,\sigma(l_i).
$$

For V3, $c=0.60$. Two gates see $n(x)$ and disjoint table features divided by the stopped mean of the two table RMS values. Five bigram slices form the first band. Two trigram slices and one skip-two slice form the second. With raw concatenated features $(m_b,m_t)$, gates $(g_b,g_t)$ and output matrix $W$ in Burn orientation,

$$
f_E=\frac{W^\top[g_bm_b\,\Vert\,g_tm_t]}
 {\rho_W\rho_{\rm tab}},\qquad
\rho_W=\operatorname{sg}\sqrt{\|W\|_F^2/d+10^{-6}}.
$$

Each table RMS adds $10^{-8}$ inside its square root. V3 starts with scale logits $(-0.70,-1.39)$ at the first site and $(-1.61,-2.20)$ at the second. The table lookup and dropout realization are reused across sites.

For V2, $c=0.35$ and $l=(-1.73,-2.20)$. A shared LatinXOR bank supplies four selected values per head. The shortlist is discrete. The retrieved scores are recomputed on the gradient path. For each head, normalize the weighted value with learned gains, producing $\hat r_h$. A sigmoid combines context, the retrieved vector, bias and detached sharpness

$$
p_h^{\rm sharp}=\operatorname{clip}_{[0,1]}\left(
1+\frac{\sum_j \bar p_{hj}\log\max(\bar p_{hj},10^{-7})}{\log4}
\right),\qquad \bar p=\operatorname{sg}(p).
$$

Then $f_S=W^\top[\Vert_h\,g_h\hat r_h]/\rho_W$. These are relative-amplitude writes. The scale denominators stop gradients, while the actual values, gates and projections still learn. E2 uses a separate detached query input. All three designs preserve that boundary.

## 2. Failure analysis

### 2.1 Direct transport, collapse and observability

The bias-free FP32 projection has shape $[2d,4]$ with independent normal entries of standard deviation 0.003. Let $\ell=W^\top n(\operatorname{vec}X)$, concatenating rows. The complete local update is

$$
p=\sigma(3+\ell_0),\quad a=\sigma(\ell_1),\quad
w=2\sigma((\ell_2+0.2,\ell_3-0.2)^\top),\quad
H=\begin{bmatrix}p&1-p\\1-p&p\end{bmatrix},
$$

$$
h=a s_0+(1-a)s_1,\qquad f=F(h),\qquad Y=HX+w f^\top .
$$

Write $m=(s_0+s_1)/2$, $c=(s_0-s_1)/2$. The recurrence diagonalizes exactly,

$$
m^+=m+\tfrac12(w_0+w_1)f,\quad
c^+=(2p-1)c+\tfrac12(w_0-w_1)f,\quad
h=m+(2a-1)c .
$$

The singular values of $H$ are $1$ and $|2p-1|$. At **zero projected logits** the second is $\tanh(1.5)=0.905148\ldots$. The following is the amplitude remaining on the direct contrast path, holding controls fixed and excluding injection.

| Blocks | 12 | 14 | 24 | 32 | 48 |
|---|---:|---:|---:|---:|---:|
| $\tanh(1.5)^{2L}$ | 0.09147 | 0.06140 | 0.008367 | 0.001698 | 0.0000700 |

The same factors act on the backward contrast along this path. This is a counterfactual calculation. Actual initialization has random logits, $c_0=0.05Re$, and a prior branch injection $\tfrac12(w_0-w_1)=\tanh(0.1)\approx0.09967$. Collapse is possible, never implied by the table alone. Near collapse, the read-logit derivative $a(1-a)(s_0-s_1)$ and the mixing-logit derivative both vanish. A common shift cannot replenish contrast. Conversely, contrast can survive and still be useless if every consumer reads the mean.

### 2.2 Why a norm-one matrix can amplify gradients

For any stream count, write $h=X^\top a$, $Y=H(X)X+w(X)F(h)^\top$. For a perturbation $D$,

$$
dY=HD+(dH)X+(dw)f^\top+
 w\left[J_F(D^\top a+X^\top da)\right]^\top .
$$

The induced local norm, with Frobenius norms on states, obeys

$$
\|J_Y\|\le\|H\|_2+\|X\|_F\|J_H\|+\|f\|_2\|J_w\|
 +\|w\|_2\|J_F\|\left(\|a\|_2+\|X\|_F\|J_a\|\right).
$$

For a sequence, use the corresponding block operators and maximum row factors. The bound is piecewise for a fixed discrete expert and memory selection. Even fixed controls admit expansion. If $s_0=s_1=x$, $w=(1,1)$ and $F(x)=\epsilon x$ with $\epsilon>0$, a common perturbation grows by $1+\epsilon$ at every write. Canon4 itself has norm at most $\sum_j\|w_j\|_\infty$ by the masked-shift triangle inequality. Training can move this above one.

The depth paths add fan-out. For fixed anchors let $z=\sum_j\pi_j A_j$. The hidden derivative with respect to the current read is $\pi_\varnothing I+zx^\top/(d\,r_d(x))$. For an earlier anchor it is

$$
\frac{\partial x'}{\partial A_j}
=\pi_j\left[r_d(x)I+(r_d(x)A_j-x')q_i^\top\right].
$$

Every descendant adds to that anchor's adjoint. For $b_\lambda=\sum_j\lambda_j A_{3j}$, the terminal derivative is $I-b_\lambda u^\top/(d\,r_d(u))$ and contributes $-r_d(u)\lambda_j\bar y$ directly to $A_{3j}$, where an overbar denotes a reverse-mode adjoint hereafter. Its local norm can reach above one for signed cancellation. Even the read coefficient norm $\sqrt{\beta^2+(1-\beta)^2}$ is unbounded if $\beta$ drifts. A convex value read can also send aligned gradients down multiple paths to $V'_0$.

### 2.3 RMS drift and what E5 controls

For one memory update let $\chi_i=s_i^\top f/(d R_i)$ and $q_f=\|f\|^2/d$. Including the RMS epsilon gives the exact forward identity

$$
\frac{r_d(s_i^+)^2}{R_i^2}=1+2\alpha_i\chi_i+\alpha_i^2 q_f .
$$

Even zero expected alignment leaves a positive quadratic term. Unequal gates and alignments can move the ratio $R_0/R_1$ in either direction. A common depth shift $b'$ changes the squared RMS gap by $2(s_0-s_1)^\top b'/d$ even though it preserves $c$. The stopped $R_i$ removes the direct derivative of the scale in memory backward. It leaves the forward drift intact.

In [`Optim510M::step_with_norms`](../../src/optim_kora.rs), let $\eta_c$ be `rates.lr("control", 8.0)` after schedule taper. For an updated HC projection column $u$ (a PyTorch output row), E5 applies, under v3.0 dynamics and positive control LR,

$$
u\leftarrow u\left[1-0.005\eta_c
 \max\left(0,1-\frac{0.50}{\max(\|u\|_2,10^{-8})}\right)\right].
$$

For example, $\eta_c=0.0032$ removes only 0.0016% of the excess norm in one update. The 0.50 threshold acts on **all four controller columns**. It sets neither a hard bound on the columns nor a target for stream RMS. The separate `identity_logit` anchor is $\iota\leftarrow\iota-0.004\eta_c(\iota-2.5)_+$. This is an upper-side pull, independent of the HC shrink condition. It cannot stop identity mass falling to zero. The local mixing bias 3 is a different quantity.

The architectural mismatch is now explicit. Local transport protects a mean mode, depth routing broadcasts a change computed from a biased read, value routing has separate per-head static weights, and the output subtracts three unconstrained directions. None measures how much useful contrast reaches either prediction head.

## 3. Proposal A for v3.1 | mHC-K with a fixed controller budget

[Hyper-Connections](https://arxiv.org/abs/2409.19606) motivate independent branch reads, writes and residual transport. [mHC](https://arxiv.org/abs/2512.24880) constrains transport, [mHC-lite](https://arxiv.org/abs/2601.05732) uses exact permutation mixtures, and [orthogonal hyper-connections](https://arxiv.org/abs/2609.02672) investigate rotations. The specific question for Kora is whether **mean-preserving** rotations can carry a usable difference to its asymmetric memory and copy reads.

### 3.1 A common experiment across two, three and four streams

Keep the original first two seeds. Extra streams start as $e$, so the mean stays $e$. Keep the two-input pre-route summary, hidden anchors, memory readers, memory destinations and terminal read on rows 0 and 1 for A. Broadcast the depth shift to all $K$ rows. Thus extra streams can influence the model through the ordinary branch reads and transport alone. Section 5 changes the memory interface explicitly.

Let $h_c$ be the number of learned transport coordinates and $m_c=h_c+2K-1$ the number of controller outputs. Normalize the full $Kd$-vector $z=n(\operatorname{vec}X)$. Use $h_c$ affine transport logits, $K-1$ bias-free read logits with final reference logit zero, and $K$ bias-free write logits. Define

$$
a=\operatorname{softmax}([\ell_{\rm read},0]),\qquad
w_j=2\sigma(\ell_{{\rm write},j}+\delta_j),\qquad
\delta=(0.2,-0.2,0,\ldots).
$$

For $K=2$ evaluate the read as one sigmoid and its complement. At zero logits every stream reads equally and the mean of the initial writes is one for every $K$. Use the same $Y=HX+w f^\top$ and one branch evaluation per site.

**Exact sparsity rule.** Spend $8d$ scalars per site, including $h_c$ trainable transport biases. Divide $8d-h_c$ coefficients among the $m_c$ outputs by quotient and remainder, giving the first remainder outputs one extra coefficient each. In channel-major, stream-interleaved order, take consecutive cyclic input coordinates for each output, starting each slice where the previous one ended. Offset the starting coordinate by the site index modulo $Kd$. This is a fixed gather map with no stored trainable zeros. No slice exceeds $Kd$. For Arena K3 with one transport coordinate this gives one slice of 342 and five of 341. A dense $Kd\times m_c$ replacement plus biases would add 61,464 parameters at Arena K3 and 215,068 at Flagship K3. The sparse controller makes the comparison affordable but changes its receptive field. Use the matched K2 control below.

**Column parameterization.** For each gathered column train $u$ and use

$$
\theta=\frac{c_j u}{\sqrt{0.1^2+u^\top u}},\qquad
\ell_j=\theta^\top z_{\mathcal I_j}+\text{optional bias}.
$$

Set $c_j=4/\sqrt{Kd}$ for reads and writes. Set $c_j=\eta/(2N\sqrt{Kd})$ for transport, with $\eta=0.5$. Initialize raw columns to zero, except in the separately specified legacy controls. The input-dependent transport perturbation is deliberately small. The scalar bias can still learn a large static rotation or leak. This design trades controller flexibility for a provable bound. A loosening experiment must report the changed bound. Remove **only** the E5 HC column shrink on this parameterization. Retain the KV optimizer split, E4, E2, ZClip, schedule, depth anchor and SWA policy. Average raw parameters for SWA and reconstruct the effective columns afterward.

### 3.2 A-D and A-S | Two ways to stay in the Birkhoff polytope

**A-D, cyclic mixture.** Let $P$ advance stream indices by one modulo $K$, $p=\sigma(\ell_0)$ and

$$
H=pI+(1-p)P .
$$

Initialize the learned bias at 3. At K2 this exactly recovers the legacy transport form. For larger $K$ it explores one edge of the polytope. The eigenvalues are $p+(1-p)e^{2\pi i j/K}$, so for $0<p<1$ every nonconstant Fourier mode contracts. Reverse mode uses $\bar\ell_0=p(1-p)\langle\bar H,I-P\rangle_F$.

**A-S, dense Sinkhorn with a finite correction.** Use $h_c=(K-1)^2$ coordinates in the leading square, leaving the last row and column of the learned perturbation zero. This removes the row and column potential redundancy of the converged scaling problem. Initialize all learned biases to zero. Form

$$
Z=(3+\log(K-1))I+\operatorname{pad}(4\tanh\ell_{\rm mix}),\qquad T_0=\exp Z
$$

elementwise. Perform four **row then column** normalization pairs. At initialization one pair already gives diagonal $\sigma(3)$ and equal off-diagonals. At general inputs a finite loop can miss the row sums. For the last column-normalized matrix $T$, compute

$$
r=T\mathbf1,\qquad Y_c=T+(\mathbf1-r)\mathbf1^\top/K,\qquad
m_*=\min(0,\min_{ij}(Y_c)_{ij}),\qquad
H=\frac{Y_c-m_*\mathbf1\mathbf1^\top}{1-Km_*}.
$$

Because $\mathbf1^\top r=K$, the row correction leaves column sums unchanged. Subtracting the minimum makes every entry nonnegative, and the denominator restores both marginals. This exact-arithmetic repair can bias the answer toward uniform mixing. Log the correction size and frequency. No claim of an exact entropic optimum is required.

For reverse mode set $D_*=1-Km_*$. Start with $\bar Y_c=\bar H/D_*$ and accumulate $\langle\bar H,KH-\mathbf1\mathbf1^\top\rangle_F/D_*$ on the minimizing entry if $m_*<0$. Split exact negative ties evenly and choose zero derivative at the zero boundary. Then $\bar T=\bar Y_c-(\bar Y_c\mathbf1)\mathbf1^\top/K$. Reverse each normalization on a vector $y=x/s$, $s=\mathbf1^\top x$, by $\bar x=(\bar y-\mathbf1\,y^\top\bar y)/s$, columns before rows. Finally $\bar Z=T_0\odot\bar T_0$, and the active square receives the factor $4(1-\tanh^2\ell_{\rm mix})$. Use the actual finite graph for differentiation.

For either construction Jensen's inequality gives

$$
\|Hx\|^2\le\sum_{ij}H_{ij}x_j^2=\|x\|^2 .
$$

Since $H\mathbf1=\mathbf1$, $\|H\|_2=1$. Double stochasticity guarantees mean preservation and permits complete erasure of contrast in one step, for example $H=\mathbf1\mathbf1^\top/K$.

### 3.3 A-O | Cayley rotation and its two-reflection implementation

Let $q=\mathbf1/\sqrt K$. For $K\ge3$, use the Helmert contrast basis $u_j=(\sum_{i=1}^j e_i-j e_{j+1})/\sqrt{j(j+1)}$ with **one-based** basis vectors here. Use the only contrast plane at K3. At K4 cycle through index pairs $(1,2),(2,3),(3,1)$ across successive writes. Call the selected orthonormal pair $u,v_c$. At K2 use the two coordinate axes instead. Set $D=uu^\top+v_cv_c^\top$, $J=v_cu^\top-uv_c^\top$ and $t=\ell_0$ with zero bias. Then

$$
H=(I-tJ)^{-1}(I+tJ)
 =I-\frac{2t^2}{1+t^2}D+\frac{2t}{1+t^2}J
 =R(u+t v_c)R(u),\qquad
R(x)=I-\frac{2xx^\top}{x^\top x}.
$$

Here $J^\top=-J$, $J^2=-D$ and $D^2=D$. The three expressions give the same matrix. The two Householder normals are nonzero even at initialization, where the reflections cancel. Use the closed form for the primary cost model. A separate Householder quality arm would duplicate the same function. The scalar adjoint is

$$
\bar t=\left\langle\bar H,
\frac{-4tD+2(1-t^2)J}{(1+t^2)^2}\right\rangle_F .
$$

Every singular value is one. At $K\ge3$, $Hq=q$, so the centered energy $\|(I-qq^\top)X\|_F^2$ is also preserved by transport alone. At K2 the mean-preserving orthogonal subgroup acts by $+1$ or $-1$ on a one-dimensional contrast. A continuous trainable K2 rotation necessarily moves the mean. Treat K2-O as a diagnostic for this cost. At K4 the schedule exposes three planes over three writes and cannot represent an arbitrary rotation at one write.

### 3.4 Backward equations and bounds across depth

For upstream $G=\bar Y$, accumulate

$$
\bar H=GX^\top,\quad\bar w=Gf,\quad \bar f=G^\top w,\quad
\bar h=J_F^\top\bar f,\quad
\bar a=X\bar h,\quad
\bar X_{\rm direct}=H^\top G+a\bar h^\top .
$$

Use $\bar\ell_{\rm read}=(\operatorname{diag}a-aa^\top)\bar a$ omitting the fixed coordinate, and $\bar\ell_{{\rm write},j}=w_j(1-w_j/2)\bar w_j$. Sum each $\bar\theta_j=z_{\mathcal I_j}\bar\ell_j$ across tokens and scatter-add $\theta_j\bar\ell_j$ into $\bar z$. For $s=\sqrt{0.1^2+u^\top u}$,

$$
\bar u=\frac{c_j}{s}(I-uu^\top/s^2)\bar\theta,\qquad
J_n(x)=I/r_n(x)-xx^\top/(n\,r_n(x)^3).
$$

Add the reshaped $J_n^\top\bar z$ to $\bar X_{\rm direct}$. Sum transport-logit adjoints into their biases. In the baseline, the same equations use an ordinary projection, the K2 cyclic derivative and fixed mixing bias.

**Direct path theorem.** Every A variant satisfies $\|\prod_{j=1}^N H_j\|_2\le1$ in real arithmetic for any realized control sequence. This holds equally for the reverse product of transposes. For arbitrary additive injections $B_j$ between transports,

$$
\|X_N\|_F\le\|X_0\|_F+\sum_j\|B_j\|_F .
$$

Include memory and depth shifts among the injections. This inequality permits state growth. A numerical error $\|H_j\|_2\le1+\epsilon$ gives the explicit allowance $e^{N\epsilon}$, about 1.00096 at 48 blocks for $\epsilon=10^{-5}$.

**Dynamic transport theorem.** For A-O, $\|\partial H/\partial t\|_2=2/(1+t^2)$ and $\|X\|_F/r_{Kd}(\operatorname{vec}X)\le\sqrt{Kd}$. Thus the additional Jacobian term from $(dH)X$ is at most $2c_j\sqrt{Kd}=\eta/N$. The transport-only derivative over 28 through 96 writes has maximum singular value at most $(1+\eta/N)^N\le e^{0.5}$ and minimum at least $(1-\eta/N)^N$ by perturbation of an isometry. For A-D, $\|\partial H/\partial\ell_0\|\le1/2$ gives the upper bound $e^{\eta/4}$, with no positive universal lower bound. A-S has only the direct path theorem here. Its normalization and correction derivatives require separate monitoring. None of these bounds covers the full branch, the depth graph or a change in discrete routing.

## 4. Proposal B for v4.0 | Depth-mHC

[Attention Residuals](https://arxiv.org/abs/2603.15031) motivate selective reads across depth. [Value residual learning](https://arxiv.org/abs/2410.17897) motivates keeping a separate value domain. This design shares **coefficients** across those domains. It never multiplies a $d$-wide hidden vector by a value tensor of width $v$. It is a standalone K2 replacement for both local controllers' semantics, DepthRoute, V4 and DepthBackout.

### 4.1 A typed, sparse rank-two map

Retain the two $[2d,4]$ projections per block with the existing normal initialization. Evaluate the first on the incoming streams **before** the depth and memory writes and the second on the post-attention streams. Each computes

$$
\ell=W^\top n(\operatorname{vec}X),\quad z=1+\tfrac12\tanh(\ell_{0:2}),\quad
c_f=2\sigma(\ell_{2:4}+(0.2,-0.2)^\top),\quad
a=\sigma(z_1-z_2).
$$

Slices are half-open, and $z_1,z_2$ name the two entries. At the original anchor sites save $A_j=n(X^\top b)$ and one shared key $k_j=\tanh(P^\top A_j)$ with $P\in\mathbb R^{d\times2}$ initialized at standard deviation $1/\sqrt d$. The key belongs to the **pre-route** state even when its corresponding stored value is post-mix.

Each site has two stream destination rows $U_s=\tanh D_s$ of shape $2\times2$. At attention sites $i>0$ add $g$ value rows $U_v=\tanh D_v$ of shape $g\times2$. The common coefficient generator before masks and fixed column scales is

$$
C=\begin{bmatrix}U_s\\U_v\end{bmatrix}
\operatorname{diag}(z)\,[\,e_1,\ e_2,\ \{k_j\},\ c_f\,] .
$$

Its rank is at most two per token and site. Sparse masks can increase the rank of the realized coefficient array. The rank claim concerns the factorization. It places no additional restriction on the feature-space rank of $X$. Reuse $B_s=U_s\operatorname{diag}(z)$ and $B_v=U_v\operatorname{diag}(z)$ for these operations.

1. **Transport and hidden anchors.** Use $\alpha=1/(4N)$. At attention layer $i>0$ let $E_i$ contain layer zero and the most recent strictly earlier stride-three anchor, deduplicated. Otherwise $E_i$ is empty. With $\kappa_J=1/(6J)$ for nonempty sets, compute

$$
X_* = X+\alpha B_s X+
 r_d(X^\top b)\,\kappa_{|E_i|}
 \sum_{j\in E_i}(B_s k_j)A_j^\top .
$$

2. **Memory and branch read.** On attention sites only, apply V3 and V2 to $X_*$ in their usual order. Multiply each site's two existing memory amplitudes by one shared scalar $\tanh m_{\rm site}$, five scalars in all. Denote the resulting streams by $\tilde X$. Read $\tilde X^\top(a,1-a)^\top$ through the existing norm, Canon4 and branch. The FFN site reads no depth anchors or cached values.

3. **Value transport inside GQA.** For $j\in F_i$ from Section 1, use the same key that labels the corresponding hidden source. The KV head operation is

$$
V'_{i,h}=V_{i,h}+
 \kappa_{b_i}\sum_{j\in F_i}(B_vk_j)_h(V'_{j,h}-V_{i,h}) .
$$

   At layer zero use the unmodified value. Apply the result before the attention contraction, then retain it if the layer is a value anchor. A hidden mask may omit an anchor still eligible for V4. The value coefficients are signed and token dependent.

4. **Branch write.** For the attention or FFN result $f$ compute $X^+=\tilde X+(B_sc_f) f^\top$. Local mixing, the anchor update and branch injection now share the same two destination rows.

5. **Terminal signed read.** Keep $\beta$ and replace the three free subtraction weights by the same key dictionary and one learned row $u_T=\tanh d_T\in\mathbb R^2$. For $T=\{3,6,9\}$ use

$$
y=u-r_d(u)\kappa_3\sum_{j\in T}(u_T^\top k_j)A_j .
$$

   This is the terminal row of the same generator with $z=(1,1)$ and no branch column. Keep final normalization, both output heads and all taps.

An empty edge set contributes zero. Omit its scale to avoid division by zero. The hidden support is bounded by two and the value support by three even at 48 blocks. For the last eligible slot at a stride boundary the key is computed before routing, withheld from the current read and published afterward. These rules prevent self-dependence.

### 4.2 Initialization, a bound and the cost of exact identity

Set $D_s,D_v,d_T,m_{\rm site}=0$ and $\beta=0.6$. Keep $W,P$ and all branch weights nonzero. Then $X_*=X$, $\tilde X=X$, $V'=V$, $X^+=X$ and $y=u$ for every input. Both stream state and stream Jacobian are exactly identity across all sites. The initial output before final normalization is $e+0.01Re$, since the original seeding and 0.6 read are preserved. This invariant concerns stream propagation. It does not reproduce the predictions of a trained v3.0 checkpoint.

For frozen coefficients, $\|B_s\|_2\le3$ gives $\|\prod(I+\alpha B_s)\|_2\le e^{3/4}$. The absolute anchor coefficient sum per destination is at most $1/2$ because $|(B k)_h|\le3$. The signed value operator can therefore have gain up to 2 in the maximum-over-sources norm, unlike the convex V4 lerp. Monitor value RMS separately. These local bounds leave key gradients, fan-out and branch dynamics outside the certificate.

As in [ReZero](https://arxiv.org/abs/2003.04887), zero output gates initially block gradients to the enclosed transformations. Stream rows, terminal rows and memory scalars can receive gradients immediately. Branch weights, the value rows behind the closed attention write and the dictionary receive task gradients only after a path opens. The separate E2 objective can still move query weights. Never also zero the branch outputs. Record time to first nonzero branch gradient and compare against a small-open control with $D_s=0.01I$ and $m_{\rm site}=0.01$. The control sacrifices exact identity and changes no counts.

### 4.3 Reverse sweep

Here is a complete vector-Jacobian recipe for the new edges. For any row update $y_i=x_i+\sum_j c_{ij}p_j$ and incoming $g_i$,

$$
\bar x_i\mathrel{+}=g_i,\qquad
\bar c_{ij}\mathrel{+}=g_i^\top p_j,\qquad
\bar p_j\mathrel{+}=\sum_i c_{ij}g_i .
$$

Apply it first to the terminal update and then to sites in reverse execution order. Use the actual signed coefficient and include all fixed factors. For a scaled payload $p_j=r_d(x)A_j$ accumulate $\bar A_j\mathrel{+}=r_d(x)\bar p_j$ and $\bar x\mathrel{+}=x\langle\bar p_j,A_j\rangle/(d r_d(x))$. For the value payload $p_{hj}=V'_{j,h}-V_{i,h}$, add $\bar p_{hj}$ to the cached source and subtract it from the current value in addition to the direct identity. This also differentiates indirect routes through earlier mixed values.

For the branch write with incoming $G$, accumulate $\bar f=G^\top B_s c_f$, $\bar B_s\mathrel{+}=(G f)c_f^\top$, $\bar c_f\mathrel{+}=B_s^\top G f$. Backpropagate through the branch, including its value operation, and accumulate $\bar a=\bar h^\top(\tilde s_0-\tilde s_1)$. Send $\bar a\,a(1-a)(1,-1)^\top$ to $z$ and the read-weighted $\bar h$ to both streams. For each memory gate $g_m=\tanh m$ with ungated increment $D_m$, $\bar m=(1-g_m^2)\langle G,D_m\rangle_F$ and $\bar D_m=g_m G$, retaining the explicit identity and stopped RMS semantics.

Accumulate $\bar B_s\mathrel{+}=\alpha G X^\top$ and $\bar X\mathrel{+}=\alpha B_s^\top G$ at the local transport, using its own incoming $G$. For each anchor contraction $c=B k_j$, send $\bar c k_j^\top$ to $B$ and $B^\top\bar c$ to $k_j$ after scaling $\bar c$ by the edge factor. Then

$$
\bar D=(1-U^2)\odot(\bar B\operatorname{diag}z),\qquad
\bar z\mathrel{+}=\operatorname{diag}(U^\top\bar B),\qquad
p_j=(1-k_j^2)\odot\bar k_j,
$$

$$
\bar P\mathrel{+}=A_j p_j^\top,\qquad \bar A_j\mathrel{+}=P p_j .
$$

Apply the same tanh derivative to the terminal row. Differentiate the two $z$ coordinates with $\tfrac12(1-\tanh^2\ell)$, the branch column with $c_f(1-c_f/2)$, and the original projection and RMS as in Section 3.4. At tap creation return the accumulated $J_n^\top\bar A_j$ through $b$. At the terminal read $\bar\beta=\bar u^\top(s_0-s_1)$. The shared key gradient must include every consumer before the tap is released.

## 5. Proposal C for v3.1 | Content-adaptive stream specialization

Build on A-O3. Assign row 0 to lexical evidence, row 1 to semantic evidence and row 2 to shared structure. Roles are local routing priors. Rotations and the common branches continue to exchange information. [Conditional memory via lookup](https://arxiv.org/abs/2601.07372) motivates separating local reconstruction from deeper computation. Whether the distinction persists in Kora is an experimental question.

### 5.1 Memory reads and writes

Keep every lookup, projection, dropout mask, shortlist and detached scale from Section 1. Change the context read, destination and distribution of two existing scale coefficients per site.

| Module | Context | Primary row $p$ | Shared row | Causal confidence $q$ |
|---|---|---:|---:|---|
| V3 SkipHashEngram | $0.6s_0+0.4s_2$ | 0 | 2 | $g_b-g_t$ |
| V2 SharedSemBank | $0.6s_1+0.4s_2$ | 1 | 2 | $2\,\mathrm{mean}_h(p_h^{\rm sharp})-1$ |

The Engram statistic is the relative preference of existing bands. It cannot certify collision-free retrieval. The semantic statistic measures concentration among the four selected entries. It remains detached. At a shared site finish V3 before computing V2's context.

For the original two scale logits define $a=c\sigma(l_0)$, $b'=c\sigma(l_1)$, $m=\min(a,b',c-a,c-b')$. Introduce one zero-initialized scalar $\theta$ per site and set

$$
\delta=\tfrac12 m \tanh(\theta)\,q,\qquad
\alpha_p=a+\delta,\qquad \alpha_2=b'-\delta,\qquad
s_i^+=s_i+\alpha_i R_i f\quad(i=p,2).
$$

The other specialist receives no direct write. The sum of **relative amplitudes** is exactly $a+b'$ and both coefficients remain inside $[0,c]$. At initialization the split equals the legacy pair on the new destinations. This conserves neither absolute norm nor variance when the destination RMS values differ.

The immediate interference claim is limited and testable. For two additive writes evaluated at a common state, let $d_{E,i}=\alpha_{E,i}R_i$ and similarly for $S$. The cross term in squared energy is now $2d_{E,2}d_{S,2}f_E^\top f_S$. All direct cross terms outside the shared row vanish. The actual sequential update can also transfer information through queries, so measure shared-row alignment and downstream quality separately. In particular, Arena has no simultaneous sites. Its relevant measurement is the downstream change after suppressing one write, while Flagship layer 10 admits an immediate overlap measurement.

### 5.2 Two copy views with one final norm

Keep $y$ and $h_{\rm LM}$ from DepthBackout. Add a vector $q_c\in\mathbb R^d$, initialized to zero. Define a content-dependent amount and two views with shared normalization gains,

$$
\xi=\tfrac12\sigma(q_c^\top h_{\rm LM}),\quad
x_L=(1-\xi)y+\xi s_0,\quad x_S=(1-\xi)y+\xi s_1,
\qquad h_L=\gamma_f\odot n(x_L),\quad h_S=\gamma_f\odot n(x_S).
$$

The initial amount is $1/4$. The tied head remains unchanged for a fixed trunk. Use $h_L$ for pointer Q, K and V in both 32-dimensional heads. Use $h_S$ for `head_ctrl` and the hidden slice of `gate([h, ctx_cat, peak_mix])`. Each view retains at least half the common pre-normalization feature. Keep the one-position key lag, the same-document legal-source mask, shifted Witness credit and lift, V5 bilinear verification and the detached language-model ConfidenceGuard. Copy-disabled rows still use the base distribution. No target, future token, validity mask derived from a target or target-match statistic enters either router. Cache the resulting pointer keys and values at source time.

This deliberately separates *retrieval* from *permission to copy*. A frequent identifier can be easy to retrieve and still wrong in context. Monitor false copy mass on rows whose gold token has no legal match as well as recall on repeat rows.

### 5.3 Backward and isolation controls

For one write let $g_i$ be the incoming stream gradient. The identity contributes $g_i$, and

$$
\bar f=\sum_{i=p,2}\alpha_iR_i g_i,\qquad
t_i=\bar\alpha_i=R_i\,g_i^\top f,\qquad \bar\delta=t_p-t_2 .
$$

$$
\bar\theta=\tfrac12 m q(1-\tanh^2\theta)\bar\delta,\quad
\bar q=\tfrac12 m\tanh\theta\,\bar\delta,\quad
\bar m=\tfrac12 q\tanh\theta\,\bar\delta .
$$

Add the minimum's signed subgradient to $(t_p,t_2)$, sharing ties, then multiply by $a(1-a/c)$ and $b'(1-b'/c)$ for the original logits. Add $(\bar q,-\bar q)$ to the V3 gate adjoints. Discard the detached sharpness adjoint in V2. The context adjoint returns with weights 0.6 and 0.4. No derivative passes through $R_i$.

For an enabled copy row with mixture $p_y=(1-\lambda)p_b+\lambda m_y$, the NLL adjoints are $-(1-\lambda)/p_y$ for $p_b$, $-\lambda/p_y$ for reachable copy mass and $\lambda(1-\lambda)(p_b-m_y)/p_y$ for the final copy logit. Preserve the existing zero-mass branch, base anchor and z-loss. Accumulate all retrieval adjoints into $\bar h_L$ and all controller adjoints into $\bar h_S$, including indirect effects of V5 and Witness. For $j=L,S$ let $g_j=J_n(x_j)^\top(\gamma_f\odot\bar h_j)$, with specialist index $p_j=0,1$ respectively. Then

$$
\bar y\mathrel{+}=(1-\xi)(g_L+g_S),\qquad
\bar s_{p_j}\mathrel{+}=\xi g_j,\qquad
t=\xi(1-2\xi)\sum_j g_j^\top(s_{p_j}-y).
$$

Add $t h_{\rm LM}$ to $\bar q_c$ and $t q_c$ to $\bar h_{\rm LM}$ before the ordinary final-norm backward. Sum gain gradients from all three norm uses. Compare fixed specialist destinations alone, adaptive writes alone on those destinations, and the copy views on top. A coefficient swap between primary and shared destinations is an optional negative control with unchanged counts.

## 6. Reproducible cost ledger

### 6.1 Accounting contract

All FLOP deltas refer to one **forward** token of the complete trunk under the explicit arithmetic model below. Multiply token terms by $M$ and add the setup terms once per forward. A multiply, add, subtraction, division, comparison, square root, exponential, sigmoid or tanh counts as one scalar operation each. A length-$n$ dot costs $2n-1$, a stable softmax $S(n)=5n-2$, an RMS $2n+2$, unit normalization $3n+2$, and a gain-bearing norm $4n+2$. Indexing, signs, permutations, copying, concatenation and compile-time constants are free. All dense small-matrix products evaluate structural zeros. These are operation counts with explicitly priced nonlinearities, not a latency model. Backpropagation depends on the chosen saved tensors and recomputation policy. The adjoints above specify it without assuming a universal training multiplier.

Keep the unchanged input summaries, anchor norms, ordinary branch computations, memory internals, logits and copy scorer common. Charge every new summary or norm. Evaluate both memory sites' context recomputations exactly as the reference does. When folding post-norm gains, still multiply by the full vector with the fixed tail reconstructed as ones.

### 6.2 A | Per-site work

The current projection costs $16d-4$, normalized concatenation $6d+2$, sigmoid controls with biases, scales and complements 11, read $3d$, and transport plus branch write $10d$. Thus $F_0=35d+9$ per site. For A, put $R_2=2$ and $R_K=S(K)$ otherwise. Let $C_H$ price the transport coefficients after logit projection.

$$
\begin{aligned}
F_A={}&(3Kd+2)+(16d-m_c-h_c)+R_K+3K+C_H\\
 &+(2K-1)d+K(2K+1)d,\\
\Delta F_A={}&N(F_A-F_0)+(L-1)(K-2)d,\\
\Delta P_A={}&N[(8d-h_c)+h_c-8d]=0.
\end{aligned}
$$

The last token term charges the extra depth broadcasts. Read and write priors use explicit adds, including zero write priors. A-D costs $C_H=2$ for the sigmoid and complement. A-O costs $5+4K^2$ using $u=t^2$, $s=2t/(1+u)$, $H=I-(ts)D+sJ$. Both have $h_c=1$. For A-S with $h_c=(K-1)^2$ the cost is

$$
C_H=2h_c+K+K^2+8K(2K-1)+K(K+1)+K^2+K^2+3+2K^2 .
$$

These terms cover bounded transport logits, diagonal prior, exponential, eight vector-normalization sweeps, row offsets, their addition, minimum including zero, reciprocal denominator, and final shift and scale. The table charges full matrix application even for the sparse cyclic kernel. A two-source cyclic application can save $2K(K-2)d$ per site. The common gather-column setup adds $N[3(8d-h_c)+2m_c]$ operations once per forward. A packed K3-O controller costs 147,672 setup operations at Arena and 516,348 at Flagship. Frozen inference weights can precompute them.

| Transport | $K$ | $m_c$ | Arena $\Delta F$/token | Flagship $\Delta F$/token | Arena / Flagship added stream checkpoints, MiB |
|---|---:|---:|---:|---:|---:|
| Cyclic A-D | 2 | 4 | -48 | -56 | 0 / 0 |
| Cayley or paired reflections A-O | 2 | 4 | +408 | +476 | 0 / 0 |
| Corrected Sinkhorn A-S | 2 | 4 | +1,848 | +2,156 | 0 / 0 |
| Cyclic A-D | 3 | 6 | +101,360 | +354,328 | 100 / 348 |
| Cayley or paired reflections A-O | 3 | 6 | +102,296 | +355,420 | 100 / 348 |
| Corrected Sinkhorn A-S | 3 | 9 | +105,752 | +359,452 | 100 / 348 |
| Cyclic A-D | 4 | 8 | +227,200 | +794,560 | 200 / 696 |
| Cayley or paired reflections A-O | 4 | 8 | +228,808 | +796,436 | 200 / 696 |
| Corrected Sinkhorn A-S | 4 | 16 | +235,144 | +803,828 | 200 / 696 |

A-D2 saves two scalar operations per site under this accounting because the learned transport bias consumes a feature coefficient and replaces the separate prior addition. The table makes no throughput prediction. For materialized dense K3-O the additional stream traffic alone at two FP32 transfers per extra element is at least $8Nd$ bytes per token for one load and one store per write if every boundary goes to device memory. That is 49,152 / 172,032 bytes at the two sizes. Fusion and cache residence are consequential.

### 6.3 B | Removed and replacement graph

Let $A=\lceil L/3\rceil$, $e_i=\min(a_i,2)$ and sum over $1\le i<L$. The tuples $(A,\sum a_i,\sum b_i,\sum e_i,\sum_{b_i>1} b_i)$ are $(4,26,24,19,21)$ and $(5,35,30,23,27)$.

$$
\begin{aligned}
P_{\rm old}&=16Ld+(L-1)(d+1+g)+g\sum_{b_i>1}b_i+4,\\
P_B&=16Ld+2d+4N+2g(L-1)+2+1+5 .
\end{aligned}
$$

The replacement charges the retained projections, dictionary, stream rows, KV rows, terminal row, $\beta$ and five memory scalars. It removes every old depth query, null logit, value logit, optional anchor matrix and three subtraction coefficients. The existing final norm cancels.

For the legacy graph use

$$
\begin{aligned}
H_0(a)&=a(2d-1)+S(a+1)+(2a-1)d+(2d+2)+3d+3d,\\
V_0(b)&=3v+\mathbf{1}[b>1]\,(2b-1)v,\qquad T_0=9d+2,\\
F_{\rm old}&=N F_0+\sum_i [H_0(a_i)+V_0(b_i)]+T_0 .
\end{aligned}
$$

The hidden terms are scores, simplex weights, anchor sum, RMS, blend and common shift. Value terms pay for a lerp and any nontrivial reference sum. Terminal cost excludes the common $\beta$ read.

For B use

$$
\begin{aligned}
H_B(e)&=2d+3+8e+4ed,\qquad
V_B(b)=2g+4gb+3vb,\\
F_B&=N(37d+27)+4dA+\sum_i[H_B(e_i)+V_B(b_i)]+T_0+10 .
\end{aligned}
$$

Per site the normalized projection costs $22d-2$, the two coordinates, branch column and read controls cost 15, and forming and scaling $B_s$ costs 8. Local transport with accumulation costs $8d$, the read $3d$, the write coefficients 6 and the final injection $4d$. Each hidden key costs $4d$ once. Each retained hidden edge uses two length-two scores, two coefficient scalings and two accumulated vector additions with products. Each value edge includes the current-value subtraction. The terminal increment is three length-two key scores plus one RMS scale multiply. Memory gates fold into the existing scale pair during setup.

| Replaced component | Arena old | Arena B | Flagship old | Flagship B |
|---|---:|---:|---:|---:|
| Parameters | 52,047 | 49,812 | 182,193 | 173,792 |
| Local work/token | 215,256 | 227,976 | 752,892 | 796,404 |
| Hidden edges/token | 46,495 | 25,273 | 177,613 | 90,847 |
| Value edges/token | 8,576 | 9,452 | 21,248 | 23,624 |
| Dictionary work/token | 0 | 4,096 | 0 | 15,360 |
| Terminal work/token | 2,306 | 2,316 | 6,914 | 6,924 |
| **Net change in parameters** | | **-2,235** | | **-8,401** |
| **Net change in operations/token** | | **-3,520** | | **-25,508** |

The old setup is $(L-1)(1+g)+g\sum_{b_i>1}S(b_i)+1$ for null offsets, lerp gates, value simplexes and the complement of $\beta$. B setup is $4N+2g(L-1)+2+5+10+1$ for tanh rows, memory gates, their two products per site and the complement. This saves 54 / 292 operations per forward. The small token saving can disappear under extra dispatches. Once Arena reallocates the saved weights in Section 7, its net token cost is **+580**.

### 6.4 C | Increment over A-O3

There are five new scalars and one vector, so $\Delta P_C=d+5$. The context mixes and number of per-site destination writes are unchanged. The two Engram confidence differences cost 2, the three four-head semantic reductions and rescalings cost 18, and five transfers cost 15. The readout amount and complement cost $2d+2$. Two view blends and two gain-bearing norms cost $6d+2(4d+2)$. The setup computes two complements, three minima, one tanh and two multiplies per site.

$$
\Delta F_{C\mid A}=35+16d+6,\qquad
\Delta F_{C\mid\rm old}=\Delta F_{\rm A\text{-}O3}+16d+41 .
$$

| C cost | Arena | Flagship |
|---|---:|---:|
| Extra stored and active parameters before compensation | +261 | +773 |
| Extra operations/token over A-O3 | +4,137 | +12,329 |
| Extra operations/token over stacked v3.0 | +106,433 | +367,749 |
| Extra setup over A-O3 per forward | +40 | +40 |

### 6.5 VRAM, checkpointing and decoding

Use a transparent training allocation model. Keep one FP32 stream snapshot on entry and after each of $N$ writes, retain the same existing hidden and value anchors, recompute control internals on backward, retain B's two floats per anchor and retain C's two normalized pointer views. Treat all replaced and newly trained routing weights as FP32 AdamW with FP32 gradient and two FP32 moments. The accounted device bytes are

$$
\Delta B_{\rm train}=16\Delta P+
4M\left[(N+1)(K-2)d+2A\,\mathbf1_B+2d\,\mathbf1_C\right].
$$

For unadjusted designs, FP32 inference weight bytes change by $4\Delta P$. The training ledger below uses $M=4,096$ and excludes forward-only scratch, optimizer workspaces, host SWA, allocator padding and shared branch tensors. A materialized cache of all effective A columns including biases adds $4N(8d)$ temporary bytes, 196,608 / 688,128. One site at a time suffices. Naively retaining all Sinkhorn iterations would additionally save up to $9NMK^2$ floats for the initial matrix and eight normalized states. Recompute these or tile the kernel.

| Raw change versus stacked reference | Arena train bytes | Flagship train bytes | Arena / Flagship FP32 weight bytes |
|---|---:|---:|---:|
| A, K2 | 0 | 0 | 0 / 0 |
| A, K3 | +104,857,600 | +364,904,448 | 0 / 0 |
| A, K4 | +209,715,200 | +729,808,896 | 0 / 0 |
| B, K2 | +95,312 | +29,424 | -8,940 / -33,604 |
| C including A-O3 | +113,250,384 | +390,082,640 | +1,044 / +3,092 |

The **incremental persistent decode KV is zero** for all proposals. Store each layer's mixed value in its original slot, keep one Canon history per branch and retain the existing pointer dimensions. With in-place updated streams, the extra live state per decode row is $4(K-2)d$ bytes plus $8A$ for B keys or $8d$ for C views if co-resident. This gives 1,024 / 3,072 bytes for A3, 2,048 / 6,144 for A4, 32 / 40 for B and 3,072 / 9,216 for C. Double buffering adds one more stream slab. These are storage deltas under stated lifetimes. They are insufficient to predict a backend's peak allocation.

## 7. Arena ablations and falsification

### 7.1 Budget and comparison contract

Every row below has exactly **25,427,085 stored, 13,630,605 active and 11,796,480 inactive** parameters. The inactive count is $8(12-2)2(256)(288)$. No row changes experts, top-k, vocabulary, table size, attention heads or sequence length. Use the Arena pyramid widths

$$
(576,443,224,224,224,224,256,384,416,416,608,608)
$$

and current fixed post-norm tail lengths $(0,0,0,42,142,141,6,0,0,0,0,101)$ except where a payment is specified. A fixed tail uses literal ones and has no optimizer state.

| Design | Raw change in both counts | Exact reallocation | Final change |
|---|---:|---|---:|
| All A and legacy controls | 0 | Fixed support budget, no width changes | 0 |
| B, either initialization | -2,235 | Layer 1 dense FFN 443 to 447 adds 2,048. Unfold 142 gains at layer 4 and 45 at layer 5 | 0 |
| C fixed assignment | 0 | Fixed role map, no new gates or views | 0 |
| C adaptive writes | +5 | Fold five more gains at layer 7 | 0 |
| C full, including swaps | +261 | Fold 131 gains at layer 7 and 130 at layer 8 in total | 0 |

B has $4(4d+1)=4,100$ additional operations/token for its extra FFN units, including ReLU and squaring. Recompute the Arena V1 down-projection initialization with the new width. Both layer 1 matrices retain the NorMuon layout because their smaller dimension remains 256. At full optimizer state the extra 2,048 FFN entries cost 12 bytes each for master, gradient and momentum, plus four FP32 output-row EMA entries. Net Arena B training storage after reallocation is $95{,}312+2{,}048(12)+4(4)+187(16)=122{,}896$ bytes above reference under the Section 6 convention. C full after reallocation costs 108 MiB more at 4,096 rows. A single fixed-width implementation carrying unused trainable padding would invalidate this ledger.

**Control the reallocation.** If B advances, repeat it with width 443 unchanged. Spend its 2,235 freed coefficients on widening the two-column key dictionary input by a shared residual transform with exactly 2,235 learned diagonal or off-diagonal entries in a $256\times256$ matrix, cyclically selecting diagonals 0 through 7 in full and the first 187 rows of diagonal 8. Use $A_j+SA_j$ for key creation only, initialize $S=0$, and keep the payload unchanged. This costs $2(2{,}235)A$ extra operations/token using accumulated sparse products. It is an alternative capacity allocation, with its own inductive bias. For C repeat the winning row with the same tail lengths moved to layers 0 and 2. Require the sign to survive. No parameter transfer can completely eliminate an allocation confound.

### 7.2 Ordered comparisons

The historical Arena 1 GiB scorecard ([B200 baseline reference](../../../benchmarks/kora_v30_wave12_14/scale_arena_u1024m_b200_s4829_scorecards.md)) reports 0.944362 Mix BPB for the stacked arm and 0.945677 for the E2/E4/E5/ZClip/V5 arm on seed 4829. The difference of about 0.0013 sets a useful scale for a multi-component change. It supplies no causal effect for these proposals. Re-establish a same-engine reference before judging any arm.

All ranges below are **subjective planning intervals** in $10^{-3}$ Mix BPB, candidate minus the named comparison, lower better. They are neither fitted confidence intervals nor results. A range of $[-0.8,+0.4]$ means a prior change between -0.0008 and +0.0004 BPB. Priorities order decisions, with K2 controls preceding the main K3 comparison. Do not select a winning baseline separately for each seed.

| Priority | Candidate | Compare with | Prior range | Main failure and specific stop rule |
|---|---|---|---:|---|
| 0 | R, Full V_Stack with original dynamics | Repeated R | 0 | Stop the study on any census, data cursor or evaluation mismatch |
| 0 | R-noHC, remove only HC shrink | R | [-0.2,+0.3] | If column norms and RMS tails rise together, keep E5 on legacy controllers |
| 0 | A-D2, new bounded columns and initialization | R-noHC | [-0.3,+0.6] | If worse by over 0.0005, separate the zero initialization from the support change before scaling K |
| 1 | A-D3, cyclic three-stream control | A-D2 | [-0.5,+0.5] | Stop expansion if extra memory buys neither observable contrast nor quality |
| 1 | **A-O3, mean-preserving rotation** | **A-D3** | **[-0.8,+0.4]** | Drop the rotation hypothesis if contrast survives but both paired seeds fail to improve |
| 1 | A-S3, corrected dense mixing | A-D3 | [-0.4,+0.5] | Drop if repair changes more than 1% of rows by over 0.05 in maximum entry norm or exceeds cost gate |
| 2 | C-fixed, role-specific destinations and reads | A-O3 | [-0.5,+0.5] | Drop on semantic starvation or lower repeat recall without a base-model gain |
| 2 | C-write, adaptive transfer | C-fixed | [-0.4,+0.2] | Drop the five scalars if the median absolute transfer stays below 0.1% of total amplitude after halfway |
| 2 | **C-full**, two copy views | C-write | **[-0.8,+0.3]** | Drop if mean copy probability on eligible no-match rows increases by over 0.01 absolute with no repeat-row improvement |
| 2 | C-swap, exchange $h_L,h_S$ consumers | C-full | [-0.3,+0.6] | If swap matches or beats full, withdraw the lexical/semantic interpretation |
| 3 | A-O2, mean-moving rotation | A-D2 | [-0.3,+0.8] | Stop on sustained common-mode loss paired with rising post-norm gradients |
| 3 | A-D4 and A-O4, separately | A-D3 and A-O3 respectively | [-0.4,+0.6] | Stop K4 if centered rank does not increase by 0.25 or the cost gate fails |
| 3 | A-S2 and A-S4, separately | A-D2 and A-D4 respectively | [-0.3,+0.5] | Only if A-S3 is competitive. At K2 this isolates parameterization of the same transport family |
| 4 | B-identity, rank two | R | [-1.0,+1.8] | Stop on persistent closed writes, signed value growth or sustained quality regression |
| 4 | B-open, same graph with small initial gates | B-identity | [-0.7,+0.5] | If only this arm works, reject the exact-identity training recommendation |
| 4 | B-permute, cyclically relabel value keys only for $b_i>1$ | B-identity | [-0.3,+0.8] | Equal quality weakens evidence that hidden and value anchors need matched labels |

B-permute keeps each actual value payload fixed and rotates its key assignment by one eligible slot. It remains strictly causal. The B comparisons use the same reallocation. No arm combines B and C in this first study. A K3 version of B would need its own rank, write and budget derivation.

**Separate rotation from initial leakage.** If A-O3 beats A-D3, repeat A-D3 with initial $p=0.999$ by setting the transport bias to $\log 999$. This changes only the starting point. At K3 the nonconstant eigenvalue magnitude is $\sqrt{1-3p(1-p)}$, so the 24-write direct contrast retention rises from roughly 0.17 at $\sigma(3)$ to 0.965 at 0.999. If the gap closes, slower mixing is the simpler explanation. If A-D2 itself fails, first restore random read and write logits by sampling the raw columns to match the original projected variance as closely as the cap permits. Preserve the same gather layout and bias budget.

### 7.3 Measurements that can reject the mechanism

For $Q=I-\mathbf1\mathbf1^\top/K$, log $E_c=\|QX\|_F^2/(\|X\|_F^2+10^{-12})$, per-stream RMS quantiles, $\max_i r_d(s_i)/\min_i r_d(s_i)$, and per-layer cosine matrices. Aggregate $G_c=\sum_{\rm valid}QXX^\top Q$ before computing effective rank $(\operatorname{tr}G_c)^2/(\operatorname{tr}(G_c^2)+10^{-12})$. K2 can reach only one centered direction. A high cosine alone is expected from the seed. Compare $E_c$ **before transport, after transport and after injection**. Also log the read contrast fraction $\|X^\top(a-\mathbf1/K)\|^2/(\|X^\top a\|^2+10^{-12})$. Zero read contrast with surviving state contrast indicates inaccessible capacity.

For A, record maximum singular value, row and column residuals where applicable, $\|Hq-q\|$ and the correction fraction. Sample full local adjoint gain $\|\bar X\|_F/(\|\bar Y\|_F+10^{-12})$ and its projection onto $Q$. Separate direct transport from accumulated depth contributions. Track the proportion of legacy controller columns exceeding 0.50 and the actual shrink magnitude. For B, log per-source absolute incoming weight, signed cancellation, $V'$ RMS relative to $V$, first active branch step, and gradients received by each shared key from hidden, value and terminal edges.

For C, stratify by token recurrence, code identifiers, rare tokens, context length and legal source availability. Compare base BPB, mixed BPB, copy gain, target mass, false copy probability, semantic uniqueness per side, query agreement and gate magnitude. On a fixed held-out subset, remove one specialist increment at a time and separately zero the centered component immediately before a read. These interventions measure downstream use. They do not establish that an entire stream encodes only one kind of information.

**Proposed common gates.** Apply them to matched checkpoints with the same precision and shared initialization for unchanged weights.

- **Correctness.** Stop immediately on a nonfinite state, a document leak, a mismatched parameter census, or an FP32 transport norm above $1+10^{-5}$ for A. For A-D and A-S check both marginal errors against $10^{-5}$ and negativity against $-10^{-6}$. For A-O check $\|H^\top H-I\|_2\le10^{-5}$ and mean preservation only when $K\ge3$.
- **Stability.** After warmup, stop on a 99th-percentile stream RMS ratio above 4 and twice R for three consecutive evaluations, or local gradient gain above three times the paired reference for the same interval. For B stop if over half the branches still have exactly zero task gradient at 1% of updates, or if the 99th-percentile value RMS ratio exceeds 3 for three evaluations. Use a denominator floor of $10^{-5}$ for ratio diagnostics.
- **Usefulness.** Flag collapse if median $E_c<10^{-4}$ across the final third of layers for three evaluations. Reject expansion if suppressing contrast changes held-out Mix by less than 0.0001 and there is no measurable advantage over the smaller arm. Flag semantic starvation if Arena mean unique keys per side falls below 56 of 64 for three evaluations and Wiki or rare BPB worsens.
- **Cost.** Profile before any long comparison. After one fusion and layout pass, reject a candidate for the production track if throughput is below 95% of R or peak device memory exceeds R by 10% at the same physical shape and accumulation. Record raw and compensated FLOPs independently. Count kernel launches, bytes moved, control gather time and peak live allocations alongside tokens per second.
- **Quality.** Stop a clearly inferior arm after 40% of targets if two consecutive matched probes are worse by at least 0.002 BPB and the gap is growing. At the endpoint reject mean regression of 0.0005 or more, Wiki or rare regression over 0.001, or a code regression over 0.001. Smaller ambiguous changes remain inconclusive.

Use the [Arena evaluation definition](../../src/eval.rs), with $\mathrm{BPB}_j=\sum_{t\in j}\mathrm{NLL}_t/(\ln(2)\,\mathrm{bytes}_j)$ for each domain. Mix is $0.45\,\mathrm{EN}+0.30\,\mathrm{Cosmo}+0.25\,\mathrm{Code}$. Freeze tokenizer, input-only BOS policy, target masks, 1,024 to 2,048 to 4,096 curriculum, 263,395,946 unique targets, 8,045 optimizer updates, cosine schedule, data order and SWA selection rule. Match dropout streams by module and update. Report raw and selected endpoints separately. Compare clocks on the same backend.

Screen on seed 4829. Confirm surviving comparisons on 9059 with a fresh paired reference. Resample whole documents within each domain 5,000 times, recomputing byte ratios, sharing draw indices across arms and seeds. Report each seed, the paired mean, a 95% interval conditional on these seeds and document win rates. For confirmatory comparisons within a family use Holm-adjusted one-sided paired tests on the prespecified endpoint, or label exploratory intervals explicitly. Two seeds support a replication check and leave seed-population uncertainty unresolved. Promote only if both seeds improve over R, mean improvement is at least 0.0005 BPB, the paired interval excludes zero on the favorable side, the declared comparison against the immediate parent also improves, and all guardrails hold. A change in mechanism without task benefit is a research result only.

## 8. Implementation sequence for `kora_rs_burn`

These are prospective steps. The existing code remains the reference.

1. **Declare the graph before changing math.** In [`config.rs`](../../src/config.rs) describe stream count, transport, support map version, depth policy, specialization and compensation as independent fields. Disallow unpriced combinations initially. Preserve `Full`, `Trunk` and `Dense` behavior for old configurations. Compute the modified `expected_full_counts` separately from the module visitor and require exact agreement. For Mini, derive depth masks from its actual stride and first three value slots. Do not copy literal Arena layer indices into it.
2. **Preserve an unmodified path.** In [`layers.rs`](../../src/layers.rs) and [`model.rs`](../../src/model.rs) keep the original `Mhc2` and add a fixed-K alternative with a contiguous token-major stream layout. Version the gather schedule. Name the incoming state, pending anchor, eligible anchors, current values and emitted values separately. Keep the two Canon histories and the one-branch-per-site contract. Give the primary K3 comparison the same initial read and write weights, data and optimizer ordering.
3. **Implement and profile A first.** Derive packed columns once per forward in FP32. Tile over tokens and channels, accumulate RMS and controller partial sums in FP32, and reuse the normalized read. Fuse transport with the branch write and the next read when lifetimes permit. Avoid materializing a per-token $K\times K\times d$ product or a dense zero-padded controller. Compare the cyclic sparse kernel with dense arithmetic and compare Cayley with the identical reflection product. Treat their numerical parity as an implementation question. Restrict Sinkhorn to a small on-chip matrix with recomputation.
4. **Route memory and copy together for C.** In [`memory.rs`](../../src/memory.rs) expose the two V3 gates and detached V2 sharpness alongside the existing projected vectors. Reuse scales and table reductions. Keep E2 query-only gradients. Carry a typed output containing the LM view and optional retrieval and verification views through [`copy.rs`](../../src/copy.rs), [`eval.rs`](../../src/eval.rs), [`generate.rs`](../../src/generate.rs) and [`kv_cache.rs`](../../src/kv_cache.rs). Compute each source view once. The existing single-feature API needs an explicit compatibility wrapper to avoid silently scoring both branches with the LM view.
5. **Introduce B behind a separate topology choice.** Replace the depth array and subtraction parameters with the dictionary, destination rows and typed masks. Produce the attention routing code on block entry, before memory. Accumulate shared-key gradients by source layer. Use a constant-size eligible list for hidden edges, save all KoraFlash taps, and mix values before storing the current layer's KV. With the new graph active, remove the old depth operation entirely. A second residual broadcast would break identity.
6. **Make optimizer and checkpoint ownership explicit.** In [`optim_kora.rs`](../../src/optim_kora.rs) keep raw HC matrices under matrix AdamW and apply the legacy soft ceiling only to legacy HC weights. Put new scalar gate and transport biases in no-decay controls, shared key and copy vectors in the control-vector group, and register all destination matrices once. Keep the original depth-logit anchor only where that parameter exists. Check ZClip ownership, optimizer moments, SWA reconstruction, parameter IDs and resume identity. Version [`kbin.rs`](../../src/kbin.rs) metadata and the [training fingerprint](../../src/train.rs) for support layout, masks and gain tails. The [KORA2 v2 exporter](../../src/kora2_export.rs) already rejects V_Stack. Keep unsupported topologies fail-closed until a versioned reader exists.
7. **Protect inference and post-training semantics.** Mirror every branch in the incremental cache, including pre-route versus post-mix tap timing. Check one-token, segmented prefill and full-sequence equivalence on packed documents, zero legal copy sources and resets. Preserve the five detached Flagship taps expected by [`posttrain.rs`](../../src/posttrain.rs). Update all policy likelihood and copy consumers before considering rollout training. A checkpoint with the same tensor shapes but different routing semantics still needs a distinct version.
8. **Qualify before scale.** First establish the unchanged reference, analytical gradients on smooth regions, initial invariants, coefficient marginals, cached decoding parity and exact stored/active counts. Freeze discrete masks and stopped scale values when checking local adjoints. Compare default versus compensated widths separately, then profile launches, bandwidth, memory lifetimes, dtype conversions and feasible microbatch size before committing to a long Arena arm. Only replicated Arena winners justify a separately budgeted Flagship study.

## 9. Decision

Start with **A-D3 versus A-O3** after the two-stream controls. These arms share the same controller size, reads, writes and memory interface. If preserving contrast changes no downstream prediction, keep two streams. If it helps, use C to locate the gain in lexical retrieval, semantic verification or both. Reserve B for the case where measurements implicate depth fan-out, repeated value reuse or terminal cancellation. Its attraction is a single low-rank decision shared across typed edges. Its chief risks are delayed learning and signed value amplification. A successful theory of routing must predict which of those measurements will change before it earns a larger run.
