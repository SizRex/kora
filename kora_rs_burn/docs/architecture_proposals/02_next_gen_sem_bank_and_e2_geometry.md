# LatinXOR v2 and the geometry of semantic memory in Kora

**Architecture proposal 02 | Kora v3.1 and v4.0 | Theoretical design**

## Abstract

A semantic head can visit every left key and every right key while using only one diagonal of its value table. At Arena scale that diagonal occupies 64 of 4,096 rows. At Flagship scale it occupies 128 of 16,384. This distinction changes what Kora should optimize. The first question is how much information reaches a joint address and survives the read gate. The second is how many useful associations each byte of that address can represent. A third, separate question is which associations should expire with the document.

This paper derives the current selection rule, a sufficient certificate for exact shortlist recall, and a decomposition of address entropy. It proposes three interventions. **A** gives a coarse product address two or four independently trainable coefficient blocks through a second Latin lookup and a Walsh transform. **B** corrects the spherical reference distribution in AdaSemReg, then separates spectral conditioning from delayed load control and hard coverage. **C** adds a document-local delta-rule store with one-token-delayed binding. Begin with a joint-address audit. The spherical reference swap is a useful control, though the idealized discrepancy it removes is only 0.59% of the current hinge threshold.

All counts below follow from tensor shapes or stated cost models. No experiment is reported. The factor of two or four in A is exact for addressable coefficient blocks. A corresponding increase in retained facts per byte is a falsifiable hypothesis.

## 1. What the current reader computes

### 1.1 Scope, notation and source map

The reference is the Burn full architecture. Indices start at zero. Use $d$ for model width, $R$ for reader count, $H$ for semantic heads, $N$ for side length, $K$ for a side's key dimension and $V$ for a head's value width. A superscript $-$ on state means the value available before a step. Write $\operatorname{sg}$ for stop-gradient, $\nu_\epsilon(x)=x/\max(\|x\|_2,\epsilon)$ and $\bar x=\partial L/\partial x$ for an adjoint. Information is measured in bits. Softmax, schedules and characteristic functions use natural logarithms where applicable.

| Source | Contract used in this paper |
|---|---|
| [Presets and census](../../src/config.rs), [model overview](../../README.md) | `arena_25m`, `flagship_510m`, `with_vstack`, `expected_full_counts` |
| [Memory](../../src/memory.rs) | `SharedSemBank`, `SemLoadState`, `spheres`, `shortlist`, `forward_with_normalized_keys`, `V2SemParams::write_streams` |
| [Model](../../src/model.rs), [layout and linear maps](../../src/layers.rs) | Stream ordering, `e2_inputs`, validity masks, output dimension of `AmpLinear` |
| [Dynamics](../../src/dynamics.rs), [optimizer](../../src/optim_kora.rs), [training](../../src/train.rs) | `AdaSemReg`, `commit_load_2d`, `KoraLoadStates`, `KoraSchedule`, `Optim510M`, accumulation and retry boundaries |

| Full architecture | $d$ | Reader sites | $H$ | $N$ | $K$ | $V$ | Stored / active parameters |
|---|---:|---|---:|---:|---:|---:|---:|
| Arena 25M, base or V_Stack | 256 | 3, 6, 9 | 4 | 64 | 32 | 32 | 25,427,085 / 13,630,605 |
| Flagship 510M, base | 768 | 3, 7, 10 | 4 | 128 | 32 | 128 | 510,419,501 / 160,064,045 |

The two presets default to `vstack = false`. Arena V_Stack compensates for changed module sizes with other width and gain changes. We use **Arena V_Stack and Flagship base** as the respective controls. The published active census subtracts inactive expert matrices. It includes the semantic table in full, even though each reader touches four rows per head. The reader arithmetic below is a separate quantity.

### 1.2 Two spheres, three score arrays and four live paths

At one site, $z=\operatorname{RMSNorm}_{10^{-5}}(h)$ with learned gain. In V2 the reader recomputes $h=0.6s_0+0.4s_1$ from the current streams. An FP32 linear map with no bias sends $z$ to $2HK$ coordinates. Split each head into two $K$-vectors and normalize each with $\nu_{10^{-8}}$ to obtain $a,b$. The product manifold is $S^{K-1}\times S^{K-1}$, with two 31-dimensional factors at both scales.

The shared bank holds raw keys `k1`, `k2`, `u` and one value matrix. Let $A_i,B_j,U_x$ denote rows normalized with $\nu_{10^{-12}}$. Key normalization is differentiable and shared across sites during one forward pass. Omit the head and site indices below.

$$
\begin{aligned}
\tau &= \exp(\operatorname{clip}(\log\tau,\ln 2,\ln 32)),\qquad \tau_{\rm init}=8,\\
c &= \nu_{10^{-12}}([a_{0:8},b_{0:8}]),\\
l_i &= \tau a^\top A_i,\qquad r_j=\tau b^\top B_j,\\
t_x &= c^\top U_x - N^{-1}\sum_{y=0}^{N-1} c^\top U_y,\\
D_{ij} &= l_i+r_j,\qquad f_{ij}=D_{ij}+\lambda_x t_{i\oplus j},\qquad \lambda_x=0.5 .
\end{aligned}
$$

The 16-coordinate code reuses the first eight coordinates of each sphere. It has no independent query projection. The center is a common shift at fixed head and token. It cancels in ideal rankings and softmax but matters to floating-point reproduction.

1. With detached scores, take the best $\min(8,N)$ entries on each side under $l_i+b^1_i$ and $r_j+b^2_j$. The two biases belong to this reader and head.
2. Form their Cartesian product. Keep the best eight pairs by $D'_{ij}=D_{ij}+b^1_i+b^2_j$.
3. Add $\lambda_x t_{i\oplus j}$ to those eight detached scores and keep four distinct pairs $S$. The rows addressed are $h_{\rm id}N^2+iN+j$.
4. Gather live scores **without either bias**. With $p=\operatorname{softmax}_S(f)$, the raw head read is $v=\sum_{e\in S}p_e W_e$. Training counts every selected pair once per valid target, independent of $p_e$.

This construction extends the [product-key search of Lample et al.](https://arxiv.org/abs/1907.05242). For additive scores a pair with a side rank greater than eight is dominated by eight pairs obtained by fixing its other side. The $8\times8$ grid therefore contains a global additive top eight, up to tie conventions. The proof ends before XOR reranking.

### 1.3 A recall certificate and a dense reference

Define $f'=D'+\lambda_x t$, with $t$ indexed by XOR. Let $d'_9$ be the ninth largest additive biased score across the entire table and $z'_4$ the fourth reranked score within the eight. Every omitted pair has $f'\le d'_9+\lambda_x\max_x t_x$. Thus

$$
z'_4>d'_9+\lambda_x\max_x t_x
\quad\Longrightarrow\quad S=\operatorname{Top4}_{N^2}(f').
$$

To compute $d'_9$ on an audit sample, widen **both** side lists to nine. The ninth entry of the original grid alone can underestimate the bound. A cheaper sufficient condition is $d'_4-d'_9>1$, since the span of $t$ is at most two. To certify the live, unbiased top four, also bound the selection bias. Let $B_{ij}=b^1_i+b^2_j$ and let $z'_5$ be the fifth reranked score. A sufficient condition is

$$
z'_4-\max\{z'_5,d'_9+\lambda_x\max_x t_x\}
> \max_{ij} B_{ij}-\min_{ij} B_{ij}.
$$

Equalities require an explicit tie policy. Failure of either certificate is inconclusive. A counterexample to unconditional recall is a ninth additive pair just below the fourth whose XOR class has the largest correction. No subsequent sort can recover it. The live top four can differ even with a perfect biased search.

On sampled tokens enumerate the full table offline. Report $|S\cap\operatorname{Top4}(f')|/4$, $|S\cap\operatorname{Top4}(f)|/4$ and the live dense mass $m=\sum_{e\in S}\pi_e$ with $\pi=\operatorname{softmax}_{N^2}(f)$. In exact arithmetic $p$ is $\pi$ conditioned on $S$. Its total variation distance from $\pi$ is $1-m$. Consequently

$$
\left\|v-\sum_e\pi_e W_e\right\|_2
\le (1-m)\max_{e,e'}\|W_e-W_{e'}\|_2 .
$$

Perfect top-four recall can coexist with negligible mass. At equal scores $m=4/N^2$, just 0.09766% at Arena and 0.02441% at Flagship. Dense attention is a diagnostic reference. A sparse model trained to specialize four rows can prefer its sparse read. Compare the projected write and the change in held-out loss as well.

### 1.4 Which collisions matter?

For $N=2^n$, XOR is a Latin square. Each $x$ labels $N$ pairs, one per row and column. Two distinct uniformly drawn pairs agree on $x$ with probability $(N-1)/(N^2-1)=1/(N+1)$. Two independent draws with replacement agree with probability $1/N$. Two different pairs never alias the stored value. They can share a rerank correction and a gradient into $U_x$. Pairs sharing exactly one side cannot collide on XOR.

There is also a spectral restriction. With $F_{qi}=(-1)^{\langle q,i\rangle_2}/\sqrt N$ the normalized Walsh matrix, $T_{ij}=t_{i\oplus j}$ satisfies

$$
FTF^\top=\sqrt N\,\operatorname{diag}(Ft).
$$

Substitute $j=i\oplus x$ and use orthogonality of the binary characters. The constant mode vanishes after centering. Every token uses the same eigenvectors, and $t$ ranges in a subspace of dimension at most $\min(16,N-1)$ for fixed keys. This last number bounds the dimension of the **family** of corrections. An individual $T$ can have rank $N-1$. Increasing $N$ buys more values much faster than it buys independent interactions.

For each reader and head, draw a valid token $X$ uniformly and an address $E=(I,J)$ from its four probabilities. Estimate the marginal $q_{ij}=\mathbb E_X[p_{ij}(X)]$ with zeros off support. Compute a second histogram with weights $1/4$ to match the controller. A third, normalized by total gate mass, can reveal rows that are selected and then silenced. Record the total gate mass alongside it.

$$
\begin{aligned}
H(E)&=H(I)+H(J)-I(I;J),\\
I(X;E)&=H(E)-\mathbb E_X H(p(X)),\\
N_{\rm eff}&=2^{H(E)},\qquad N_{\rm coll}=\left(\sum_{ij}q_{ij}^2\right)^{-1}.
\end{aligned}
$$

The first line isolates the loss to side dependence. The second separates global diversity from within-token uncertainty, which cannot exceed two bits. The third gives perplexity and the inverse probability that two independent draws hit the same stored row. For $I=J$ uniform, both side entropies are maximal, $H(E)=\log_2N$ and $H(I\oplus J)=0$. Conversely, $I$ and $I\oplus J$ can both be uniform while $J$ is constant. Track all three histograms and the joint table. Pool readers only after examining them individually, since the same row can receive conflicting updates from different sites.

| Scale | $N$ | Pairs/head | Maximum bits/head | All value rows | Key and code scalars | Value scalars | Bank FP32 MiB | Four-row fraction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arena 25M | 64 | 4,096 | 12 | 16,384 | 20,480 | 524,288 | 2.078125 | 1/1,024 |
| Flagship 510M | 128 | 16,384 | 14 | 65,536 | 40,960 | 8,388,608 | 32.15625 | 1/4,096 |
| Illustrative 2B | 256 | 65,536 | 16 | 262,144 | 81,920 | 33,554,432 | 128.3125 | 1/16,384 |

The 2B row extrapolates only the bank, holding $H=4,K=32,V=128$ fixed. It is an assumption, since the presets specify no 2B model. Each doubling of $N$ adds two address bits and quadruples rows. The first jump also quadruples $V$. The cost of the three score products is $2HN(2K+16)$ FLOPs per token per reader. A dense value mixture alone costs $2HN^2V$. At the three scales these are respectively 40,960 / 1,048,576, 81,920 / 16,777,216 and 163,840 / 67,108,864.

For a fixed $q$ and $n_s$ independent single-address draws the expected unvisited count is $\sum_e(1-q_e)^{n_s}$. Under uniformity, 100 billion valid tokens and four distinct equally likely selections per token yield about 24.4 million inclusions per Flagship row per reader. Long-lived zero counts under that exposure suggest structural exclusion or drift. A cumulative count conceals recent failure. Use rolling windows, time since last hit and value-gradient energy per row. Real draws within tokens and documents are correlated.

### 1.5 From a retrieved value to two streams

The base reader normalizes the concatenation of all $v_h$ with one RMSNorm, gates the output with a scalar sigmoid of the concatenated context and normalized read, and adds the projected delta to the hidden state. The stream update adds that difference to both streams. V2 replaces the base read and gate. For each head define

$$
\begin{aligned}
n_h&=\sqrt{V^{-1}\|v_h\|^2+10^{-5}},\quad y_h=w_h\odot v_h/n_h,\\
\chi_h&=\operatorname{sg}\left(\operatorname{clip}_{[0,1]}\left[
1+\frac{\sum_{e\in S}p_e\ln\max(p_e,10^{-7})}{\ln 4}\right]\right),\\
g_h&=\sigma\left((W_{\rm ctx}z)_h+d_h^\top y_h+w_h^{\rm sharp}\chi_h+b_h^g\right),\\
o&=W_o[g_1y_1,\ldots,g_Hy_H],\qquad
\rho=\operatorname{sg}\sqrt{\|W_o\|_F^2/d+10^{-6}},\\
s'_k&=s_k+\alpha_k\,\operatorname{sg}\sqrt{\|s_k\|^2/d+10^{-5}}\,o/\rho,\quad
\alpha_k=0.35\,\sigma(\xi_k),\quad k\in\{0,1\}.
\end{aligned}
$$

Here $\chi_h$ denotes sharpness. The output matrix is written in column-vector notation. Burn stores it as $[HV,d]$, so the denominator inside $\rho$ is $d$. Initial values are $w_h=\mathbf 1$, $w_h^{\rm sharp}=0.25$, $b_h^g=-1$ and $\xi=(-1.73,-2.20)$, giving stream multipliers near 0.0527 and 0.0349. Sharpness measures confidence within the selected set. It cannot see $m$ or an excluded winner. Per-head RMS normalization also hides raw cancellation until $n_h$ approaches its numerical floor. Log $(m,\chi_h,g_h,n_h,\|s'_k-s_k\|/\|s_k\|)$ jointly.

For a gradient $u_h$ entering $g_h y_h$ from the output projection, the logit adjoint is $a_h^g=g_h(1-g_h)u_h^\top y_h$. Then

$$
\bar y_h=g_h u_h+a_h^g d_h,\qquad
\bar v_h=\frac{w_h\odot\bar y_h}{n_h}
-\frac{v_h[v_h^\top(w_h\odot\bar y_h)]}{V n_h^3}.
$$

The context path adds $W_{\rm ctx}^\top a^g$ to $\bar z$. The output weight and stream multipliers remain live, while the two scale estimates and the sharpness statistic are detached. $w_h^{\rm sharp}$ still receives $a_h^g\chi_h$. On a fixed support, write $\delta_e=p_e\bar v^\top(W_e-v)$. Then

$$
\bar W_e\mathrel{+}=p_e\bar v,\quad
\bar l_i=\sum_{e:i_e=i}\delta_e,\quad
\bar r_j=\sum_{e:j_e=j}\delta_e,\quad
\bar t_x=\lambda_x\sum_{e:x_e=x}\delta_e .
$$

Center $\bar t$ before differentiating the code products. In exact arithmetic $\sum_e\delta_e=0$. The side gradients include $\bar A_i=\tau\bar l_i a$ and $\bar a=\tau\sum_i\bar l_i A_i$ plus the first-eight-coordinate contribution from $c$. The other side is symmetric. For an interior temperature, $\overline{\log\tau}=\sum_i l_i\bar l_i+\sum_j r_j\bar r_j$. Outside the clamp the derivative vanishes. Every ordinary normalization uses $J_\nu(x)=(I-\nu(x)\nu(x)^\top)/\|x\|$ above its floor and $I/\epsilon$ below. Hard indices receive no derivative. Sparse gradients sum across tokens, collisions and all readers.

### 1.6 What E2 and the load controller actually regulate

**AdaSemReg.** The auxiliary call recomputes the projected spheres from $\operatorname{sg}(z)$. The resulting $G=2HR=24$ groups contain $x=\sqrt K\,a$ or $\sqrt K\,b$. Only the reader query matrices receive this auxiliary gradient. Neither the normalized bank keys nor the context encoder receive it directly. The mechanism resembles [sketched isotropic Gaussian regularization](https://arxiv.org/abs/2511.08544). Its knots sample frequencies in a characteristic function. Treating them as physical charges on the learned key sphere would give the wrong gradient.

For a group, draw $S_p=16$ independent normalized Gaussian directions $u_s$. For valid-mask weights $m_n$, set $M=\sum_n m_n$, $\Delta=3/8$, $t_k=k\Delta$, $k=1,\ldots,8$. The nominal ninth knot is zero and contributes zero discrepancy. With $\mathrm i^2=-1$,

$$
\begin{aligned}
\widehat\phi_s(t)&=\frac{\sum_n m_n \exp(\mathrm i t u_s^\top x_n)}{\max(1,M)},\qquad \phi_0(t)=e^{-t^2/2},\\
\omega_k&=(2-\mathbf 1_{k=8})\Delta\,\phi_0(t_k),\\
D_g&=\frac{1}{S_p}\sum_{s,k}\omega_k|\widehat\phi_s(t_k)-\phi_0(t_k)|^2,\\
L_{E2}&=\mathbf 1_{M>0}\lambda_E\sum_g w_g\,0.005\,\operatorname{softplus}\left((D_g-0.020)/0.005\right).
\end{aligned}
$$

The detached weight for reader $r$ starts from a gate EMA of 0.015, updated as $e_r^+=0.95e_r+0.05\,\operatorname{mean}_{\rm valid}(g)$. Normalize $\operatorname{clip}(e_r/0.015,0.2,1.5)$ across readers and divide each share among its $2H$ groups. Whenever every reader exceeds 0.0225, the weights are equal. A strong V2 gate can thus remove most of the intended adaptive differentiation.

Arena samples flattened rows $0,6,12,\ldots$ once the microbatch has at least 384 rows. Its mask excludes BOS inputs and missing targets. Flagship uses all rows with non-BOS input and valid non-BOS target. The regularizer reduces in chunks of at most 1,024 selected rows. The auxiliary query projection precedes this sampling. Its cost still covers all input rows. The statistic is computed per microbatch, so averaging losses across microbatches differs from pooling characteristic functions first.

The Arena coefficient is zero through 5% progress, rises as $0.006\sin^2(\pi(p-0.05)/0.20)$ through 15%, holds at 0.006 through 85%, then follows a half-cosine to zero. Flagship WSD multiplies the same delayed ramp or plateau by the schedule's remaining cosine fraction after its rounded stable endpoint. Preserve these distinctions in controls.

**Load feedback.** The [loss-free bias principle](https://arxiv.org/abs/2408.15664) is applied independently to each side. For one head, with counts accumulated across the accepted step, use $\tilde c_r=0.75c_r+0.25 R^{-1}\sum_s c_s$. For a positive total,

$$
e^+=0.85e+0.15\,\operatorname{clip}\left(N\tilde c_r/\sum_i\tilde c_{ri}-1,-1,4\right),\qquad
b^+=\operatorname{clip}\left(\operatorname{center}(b-\eta_{\rm eff}\tanh(2e^+)),-6,6\right).
$$

The gentle floor multiplies the scheduled rate by $0.012/0.025$ while the head's bias standard deviation is below 0.8. The EMA still moves at zero learning rate. With zero counts, state is unchanged. Arena uses 0.025 throughout. For a planned $T$ tokens WSD starts from $\operatorname{clip}(0.025\sqrt{10^9/\max(T,10^9)},0.003,0.025)$ and cools toward a freeze when the tail permits. At 100B tokens the starting rate is 0.003, or 0.00144 under the gentle floor. Even sustained feedback has bounded authority. At $\tau=32$, a side gap of 64 exceeds the largest bias difference of 12.

**Optimizer boundary.** The shared `k1`, `k2` and `u` use AdamW at $2\times$ base rate. Values use $5\times$. Both groups have zero weight decay. The query map uses NorMuon tiles $(2H,K,d)$ and the output map one $(1,d,HV)$ tile. The temperature and base gate bias begin at $8\times$ in the control group and taper toward $1.5\times$. Only the base gate bias is marked `is_sem_gate_bias` and multiplied after Adam by $1-0.01\,\mathrm{lr}_{\rm control}$. V2 `gate_b`, `read_w`, `w_sharp` and `stream_scale` use untapered $1\times$ with zero decay. V2 `gate_ctx.weight` and `gate_r` use $1\times$ with decay 0.015. Changing that partition would confound a proposed routing gain with a change in gate dynamics.

## 2. Proposal A — Coarse-to-fine product keys with orthogonal value blocks

### 2.1 Reuse the full XOR score array

A second unrestricted lookup doubles several score products. Instead, exploit a specific property of the reference implementation. It computes all $N$ entries of $t$ even though only eight are used to rerank. Reuse those entries for a second, conditional decision. Keep the two side lists and eight coarse pairs unchanged. Assign each pair $P\in\{1,2,4\}$ fine addresses, called lanes below. Require $P\mid V$ and $N\ge P^2$. The full presets satisfy both constraints.

For lane $\ell$ and $i_{\rm lo}=i\bmod P$, define a triangular permutation on binary indices

$$
F_\ell(i)=i\oplus\ell\oplus\left[P\,(\ell\mathbin{\mathrm{AND}}i_{\rm lo})\right],
\qquad x_{ij\ell}=F_\ell(i)\oplus j .
$$

The low bits of $F_\ell(i)$ recover $i_{\rm lo}$ by XOR with $\ell$. The remaining bits can then be inverted. Each lane is Latin, and the $P$ candidates for fixed $(i,j)$ have distinct low bits. The high-bit shear makes candidate sets depend on $i$ even for equal coarse XOR. This avoids the systematic equivalence of all pairs in a coset under simple low-bit translations. It leaves some shared candidate sets, which should be counted.

For each of the eight pairs choose $\ell^*_{ij}=\arg\max_\ell t_{x_{ij\ell}}$. Rerank the eight by $D'_{ij}+\lambda_x t_{x_{ij\ell^*}}$. Gather the four winners with live $D_{ij}+\lambda_x t_{x_{ij\ell^*}}$ and the same four-way softmax. Rank ties deterministically by lane and then pair for the proposed path. Preserve the existing backend's selection order for an exact legacy mode. $P=1$ recovers the original indexing rule.

The hierarchy dedicates the first decision to a pair of global concepts and the second to a local variant selected by the 16-dimensional code. Only one variant per coarse pair can survive. Compare against both an unrestricted top four over $PN^2$ and an oracle that first maximizes over lanes for every pair. Their recall difference measures the one-lane constraint. The second oracle versus the implemented shortlist measures pruning. Maxima across more lanes can shift score distributions and sharpen or flatten the gate. Keep $\tau$ and $\lambda_x$ initialization fixed for the first comparison.

### 2.2 Orthogonal packing, its price and its adjoint

Reshape each stored row into $P$ coefficient vectors $C_{ij\ell}\in\mathbb R^{m}$, $m=V/P$. Let $H_P$ be the unnormalized Sylvester matrix with entries $\pm1$, and $e_\ell$ the coordinate vector of the lane. Define

$$
D_\ell=(H_P e_\ell/\sqrt P)\otimes I_m,\quad
D_\ell^\top D_k=\mathbf1_{\ell=k} I_m,\quad
\widetilde W_{ij\ell}=\sqrt P\,Q_{ij}D_\ell C_{ij\ell}.
$$

$Q_{ij}$ is a fixed signed permutation shared by the lanes of one row. The first version uses the identity. A second version rotates the bits of the output coordinate index by $(i+3j)\bmod\log_2 V$ positions for power-of-two widths. This moves the Walsh block bits among coordinate positions. Within one row, lane subspaces remain orthogonal. Across rows there is no general orthogonality guarantee. This use of Walsh structure differs from the randomized weight transforms in [QuIP#](https://arxiv.org/abs/2402.04396). There is no quantization assumption here.

The factors $\sqrt P$ cancel at implementation time. The decoder broadcasts a coefficient block with Walsh signs. A fused gather can toggle sign bits and permute integer indices, then perform the existing four full-width weighted accumulations. For $P=2$, the two maps are $u\mapsto[u,u]$ and $v\mapsto[v,-v]$. Independent coefficients initialized with standard deviation 0.02 preserve the baseline's marginal coordinate variance. Repeated coordinates introduce correlations. A full Walsh rotation of a single dense vector preserves dimension and gives no extra addresses.

Set $v=\sum_e p_e\widetilde W_e$. For fixed choices the score adjoints in Section 1.5 hold with the decoded vector. The value adjoint is

$$
\bar C_{ij\ell}\mathrel{+}=\sqrt P\,p_{ij\ell}D_\ell^\top Q_{ij}^\top\bar v .
$$

This is a signed sum of $P$ blocks. Only the winning lane receives a direct gradient. Gradients into $U$ use the chosen $x_{ij\ell}$ and flow through the code normalization. There is no straight-through estimate for the lane or the pair. Keep the $5\times$ value rate initially. If block gradient RMS grows, compare a predeclared $5/\sqrt P$ rate arm separately. Adam's moments make the effective step dependent on visit frequency. A signed reduction costs $(P-1)V/P$ additions per selected address in the backward pass.

### 2.3 Resource ledger

All ledgers use a multiply-accumulate cost of two FLOPs, MiB of $2^{20}$ bytes and FP32 bank storage unless specified. The core ledger includes projections, score products, gate dot products and four value accumulations. It excludes common normalization, scalar nonlinearities, score additions, comparisons, integer indexing and memory traffic. The proposed forward preserves even the number of score additions by maximizing the already computed $t$ before applying $\lambda_x$. Equality requires a signed-broadcast implementation. A generic dense Walsh multiply would break it.

$$
\begin{aligned}
P_{\rm bank}&=H[N(2K+16)+N^2V],\\
P_{\rm common}&=d+2dHK+H+HVd,\\
P_{\rm base}&=P_{\rm common}+2HV+d+1,\qquad
P_{\rm V2}=P_{\rm common}+2HV+dH+2H+2,\\
F_{\rm core}&=2[2dHK+HN(2K+16)+4HV+HVd+C_g],\\
C_{\rm base}&=d+HV,\qquad C_{\rm V2}=dH+HV.
\end{aligned}
$$

Parameter totals count the bank once and $R$ readers. The last two columns are per reader and token. Coefficient bytes assume coalesced FP32 reads without cache-line overfetch.

| Control and variant | Bank + readers | Logical slots/head | Coefficients/slot | FP32 bank MiB | Core FLOPs | Coefficient bytes |
|---|---:|---:|---:|---:|---:|---:|
| Arena V2, $P=1$ | 844,330 | 4,096 | 32 | 2.078125 | 240,896 | 2,048 |
| Arena V2, $P=2$ | 844,330 | 8,192 | 16 | 2.078125 | 240,896 | 1,024 |
| Arena V2, $P=4$ | 844,330 | 16,384 | 8 | 2.078125 | 240,896 | 512 |
| Flagship base, $P=1$ | 10,206,735 | 16,384 | 128 | 32.15625 | 1,268,224 | 8,192 |
| Flagship base, $P=2$ | 10,206,735 | 32,768 | 64 | 32.15625 | 1,268,224 | 4,096 |
| Flagship base, $P=4$ | 10,206,735 | 65,536 | 32 | 32.15625 | 1,268,224 | 2,048 |

For comparison the Arena base reader costs 239,360 core FLOPs and the hypothetical Flagship V2 reader costs 1,272,832. A full FP32 master, gradient and two Adam moments for the **bank alone** require 8.3125 and 128.625 MiB. A separate 16-bit serving copy costs 1.0390625 and 16.078125 MiB respectively. Peak allocator use also depends on activations and workspace.

The fine decision adds $8H(P-1)$ comparisons, 32 or 96 per reader per token. Save the lane in the flat coefficient index or spend $4H$ bytes per token with one byte per winner. Fusing expansion avoids an extra $4HV$-element temporary. If the baseline kernel computes XOR scores only for shortlisted indices, equal FLOPs must be re-established against that kernel. No inference-time speedup or equal backward cost follows from this table.

### 2.4 A measurable capacity claim

The maximum gain in **address entropy** is $\log_2P$ bits and the gain in slot count is $P$. The number of independent real coefficients is fixed. Each isolated lane can encode at most $V/P$ independent linear coordinates. Distinct slots at the same pair cannot jointly reconstruct arbitrary full-width vectors in a single lookup. If all queries choose one lane, the useful width shrinks with zero address gain.

Define $F_{90}$ as the largest load of distinct, randomly assigned entity–attribute bindings with at least 90% held-out exact recall under unseen paraphrases after a fixed interference interval. Use matched token budgets, answer distributions, distractors and contexts. Require a second probe without answer-bearing local context and a paired bank-disabled control to estimate the contribution of the rest of the model. Report $F_{90}/(4P_{\rm bank})$ and the analogous full-model ratio. Record joint entropy $H(I,J,\ell)$, lane entropy conditional on the pair, decoded covariance rank, and retrieval accuracy versus load. A twofold or fourfold **fact** gain requires the corresponding measured ratio. Width-sensitive facts or code collapse can make it less than one.

## 3. Proposal B — Spectral AdaSemReg and causal load control

A uniform query distribution, well-spaced keys and balanced hard assignments solve three different problems. A perfectly isotropic query distribution can still enter a tiny set of large Voronoi cells. Even uniformly distributed side assignments can use one diagonal. The design below separates the three mechanisms so that each can fail independently.

### 3.1 An exact spherical reference at the existing knots

If $a$ is uniform on $S^{K-1}$, the squared coordinate $(u^\top a)^2$ for a fixed unit vector $u$ follows $\operatorname{Beta}(1/2,(K-1)/2)$. This follows by normalizing independent standard Gaussians and dividing one squared component by their squared sum. For $X=\sqrt K\,u^\top a$,

$$
\mathbb E X^2=1,\quad \mathbb E X^4=\frac{3K}{K+2},\qquad
\phi_K(t)=\mathbb E e^{\mathrm i tX}
={}_0F_1\left(\,;\frac K2;-\frac{Kt^2}{4}\right).
$$

At $K=32$ the fourth moment is $96/34\approx2.8235$ versus 3 for a standard Gaussian. The discrepancy begins with $\phi_K(t)-\phi_0(t)=-t^4/[4(K+2)]+O(t^6)$. Whether it survives the existing hinge is an empirical question. The minimal v3.1 change replaces the target in $D_g$ with $\phi_K$ **only**. Keep the positive weights $\omega_k$ Gaussian, preserving the existing scale and avoiding a signed quadrature when a spherical characteristic function changes sign. Precompute eight constants in high precision by summing $a_0=1$, $a_{j+1}=a_j(-Kt^2/4)/[(j+1)(K/2+j)]$. Retain the current mask, seed, group weighting and schedule.

**How large is the mismatch?** For independent draws from the uniform sphere at $K=32$, insert the eight frequencies into the quadrature. The variance term is common to both targets and the squared bias is a separate constant.

$$
\begin{aligned}
\mathbb E[D_g^{\rm sphere}]&=\frac{1}{M}\sum_{k=1}^8\omega_k(1-\phi_{32}(t_k)^2)\approx\frac{1.059237}{M},\\
\mathbb E[D_g^{\rm Gaussian}]-\mathbb E[D_g^{\rm sphere}]&=\sum_{k=1}^8\omega_k(\phi_{32}(t_k)-\phi_0(t_k))^2\approx0.000118735 .
\end{aligned}
$$

The latter is 0.59% of the 0.020 hinge location. At 53 independent valid samples the variance term alone is about 0.020. Direction averaging reduces projection variability but leaves this expectation unchanged. The calculation concerns the discrepancy before the nonlinear hinge. It supplies no bound on a trained, anisotropic query distribution. It makes a useful prediction for the ablation. If the reference swap has a large effect, inspect small effective sample sizes, correlated projections and groups near the hinge before crediting a large geometric correction.

Let $d_R+\mathrm i d_I=\widehat\phi_s(t_k)-\phi_K(t_k)$ and $\theta=t_k u_s^\top x_n$. The exact gradient for $M>0$ is

$$
\frac{\partial D_g}{\partial x_n}=
\frac{2m_n}{MS_p}\sum_{s,k}\omega_k t_k
[-d_R\sin\theta+d_I\cos\theta]u_s.
$$

Multiply by $\lambda_E w_g\sigma((D_g-0.020)/0.005)$ and propagate through $\sqrt K\,J_\nu$ to the query matrix at detached $z$. No new bank gradient is introduced. Finite slices and knots still admit many distributions. Under independent uniform samples the expected squared error at one knot is $(1-|\phi_K|^2)/M$. Correlated tokens raise the effective noise floor. Monitor the fraction of groups above the hinge and the auxiliary-to-language gradient norm ratio before changing its threshold.

### 3.2 Three geometric alternatives

**Exact pairwise repulsion.** For $n$ unit vectors $q_i$ on one side, define the softened Riesz objective

$$
L_s=\frac{2}{n(n-1)}\sum_{i<j}(\|q_i-q_j\|^2+\epsilon^2)^{-s/2},
\qquad
\nabla_{q_i}L_s=\frac{-2s}{n(n-1)}\sum_{j\ne i}
\frac{q_i-q_j}{(\|q_i-q_j\|^2+\epsilon^2)^{s/2+1}}.
$$

Take $s=1$ for the Thomson-type energy, $\epsilon=10^{-3}$ for a finite training variant, and the unsoftened limit only for distinct points. This is the all-pairs objective studied in [minimum hyperspherical energy](https://arxiv.org/abs/1805.09298). Project through the normalization Jacobian. Using all selected queries costs $O(GM^2K)$, penalizes legitimate duplicate contexts and couples the auxiliary loss across examples. Applying it once to the $2H$ static side-key sets costs $O(HN^2K)$ independent of token count. This second arm updates the $2\times$ Adam key group, a deliberate departure from query-only E2. Evaluate `u` separately since it lies on $S^{15}$ and has a different role. Softening removes singularities, but an exactly duplicated pair has zero mutual force at equality. Neither finite energy minimization nor a uniform point set proves equal routing.

**Batch-free spectral whitening.** Borrow the variance and covariance motivation of [VICReg](https://arxiv.org/abs/2105.04906) without imposing invariance between different tokens. For a scaled sphere vector $x$, let $\mu=\mathbb E x$, $S=\mathbb E xx^\top$. With $\operatorname{tr}S=K$ the objective

$$
L_{\rm spec}=\frac{\|\mu\|^2}{2K}+\frac{\|S-I\|_F^2}{4K}
$$

penalizes a displaced center and unequal eigenvalues. The second term is $(K/r_{\rm eff}-1)/4$ for $r_{\rm eff}=(\operatorname{tr}S)^2/\operatorname{tr}(S^2)$. At zero mean $S$ equals the covariance. No unstable inverse square root is needed. The finite distribution on $\{\pm \sqrt K e_i\}$ with equal weights attains zero loss. This example shows why higher-order checks still matter.

Maintain detached per-group $\mu^-,S^-$, initialized at $0,I$. For each valid row use the lagged linearization

$$
\ell(x)=\frac{(\mu^-)^\top x}{K}+
\frac{x^\top(S^--I)x}{2K},\qquad
\nabla_x\ell=\frac{\mu^-+(S^--I)x}{K}.
$$

Symmetrize $S^-$ after updates. Average the losses with the existing masks and group weights. Collect detached sums of $x$ and $xx^\top$ across accepted microbatches. At commit blend the corresponding step means into each EMA with weight 0.02. Skip empty groups. Hold statistics fixed through a step, discard pending sums on retry and disable the objective at inference. The derivative is the population moment gradient at the lagged estimate. It is generally biased during drift. This is batch-free in its per-token gradient and can learn from a single valid row. There is no batch whitening transform on the inference path. A fully data-free key alternative evaluates $L_{\rm spec}$ on $x_i=\sqrt K A_i$ or $\sqrt K B_i$ with actual set moments, for gradient $[\mu+(S-I)x_i]/(NK)$ per row.

**Dependence between the two spheres.** Side-wise whitening cannot detect $a=b$. For a paired group, store $C^- \approx \mathbb E[x_a x_b^\top]$ and add $x_a^\top C^- x_b/K$ as a lagged linearization of $\|C\|_F^2/(2K)$. The adjoints are $C^-x_b/K$ and $(C^-)^\top x_a/K$. Use this only when both sides have near-zero means and dependence is associated with poor pair usage. Nonlinear dependence can survive zero cross-moment. Genuine semantic correlations may also be useful.

### 3.3 A joint information objective, with explicit support limits

For a frozen step history let $q_e^-$ be an EMA of the live four-way mass over all $N^2$ addresses of a reader and head. Smooth it by $\tilde q_e=(1-\delta)q_e^-+\delta/N^2$ with $\delta=0.01$. For a diagnostic training arm minimize

$$
L_{\rm info}(X)=\sum_{e\in S}p_e\ln\tilde q_e
-\kappa\sum_{e\in S}p_e\ln p_e .
$$

At a stationary, unsmoothed histogram and $\kappa=1$ this gives the local gradient of negative address mutual information, in nats. The additive derivative of marginal normalization cancels through softmax. Start with $\kappa=0$ to isolate the diversity term. Raising $\kappa$ encourages conditional sharpness and can induce gate saturation. For $u_e=\ln\tilde q_e-\kappa(\ln p_e+1)$ the logit derivative is $p_e(u_e-\sum_j p_j u_j)$. Use the existing selected scores recomputed with detached context, keys, codebook and temperature for a query-only arm. Update $q^-$ only after a successful step with EMA weight 0.02. The auxiliary branch cannot bring a missing pair into its own current support. Compare it with the control below before attributing a gain to uniformity.

### 3.4 Delayed Sinkhorn calibration

Directly solving a balanced transport problem on the tokens being predicted makes an earlier assignment depend on later tokens and unrelated documents. Instead solve a **training-only calibration problem after the forward decisions**. Each optimizer step uses immutable $b^-$ for all microbatches. Keep a detached sample of at most $L=256$ valid side-score rows per group from that step, chosen deterministically by row order or a replayable sample independent of the scores. Use raw $l$ or $r$ before bias. No examples are cached across steps.

For $L'>0$ sampled rows, seek a positive matrix with row mass 1 and column mass $L'/N$. The objective is to maximize $\langle Z,\Pi\rangle-\epsilon_T\sum_{ni}\Pi_{ni}(\ln\Pi_{ni}-1)$ with those marginals. Use the [entropic transport scaling of Cuturi](https://arxiv.org/abs/1306.0895). For $\epsilon_T=1$ and four iterations,

$$
K_{ni}^{T}=\exp((Z_{ni}-\max_j Z_{nj})/\epsilon_T),\quad v_0=\exp(b^-/\epsilon_T),
\qquad
u_k=1/(K^{T}v_{k-1}),\quad
v_k=(L'/N)/((K^{T})^\top u_k).
$$

Here the superscript $T$ labels the transport kernel. Use log-sum-exp updates when dynamic range requires them. Let $d=\operatorname{center}(\epsilon_T\ln v_4)$. A bounded hybrid replaces the single semantic bias update with

$$
b^+=\operatorname{clip}_{[-6,6]}\operatorname{center}\left[
b^--\eta_{\rm eff}\tanh(2e^+)+
\gamma\eta_{\rm eff}\tanh((d-b^-)/\epsilon_T)\right],\qquad \gamma=0.5 .
$$

Keep the existing pooled **hard** counts and EMA. Skip the dual term for an empty sample and honor every rate freeze. The dual is an absolute calibration estimate, hence the difference $d-b^-$ when initialization uses $b^-$. Measure both marginal residuals of the final plan. The last column normalization can leave row errors. No derivative crosses sampling, transport or commit. Query and key gradients still come only from the selected live scores and enabled auxiliary terms. This procedure is independent of the optimizer's matrix-balancing routine.

Soft column balance on sampled side scores cannot guarantee four hard selections after Cartesian pruning and XOR. A failed optimizer step must leave biases, EMAs and any coverage cursor unchanged. At validation and inference, freeze all three. Two inference requests with identical prefixes must obtain the same routes regardless of batching, neighboring documents or suffixes.

### 3.5 Hard coverage for very long training horizons

If dead bins require a guarantee, reserve one of the four positions at **one predetermined training anchor per accepted step**. The first non-BOS input of a designated stream in microbatch zero is identifiable from its prefix. Never consult its target to decide the current route. If its target later proves invalid, do not advance the coverage cursor. Use a fixed designated replica under distributed training and synchronize the accepted cursor. This intervention is optional and disabled at inference.

Let $k$ count successful valid anchors. For $P=1$, take $i=k\bmod N$, $d_k=\lfloor k/N\rfloor\bmod N$ and $j=L(i)\oplus d_k$. Choose a binary linear map $L$ for which both $L$ and $I+L$ are invertible. One construction partitions the bits into pairs and, for odd bit counts, one triple. Map $(a,b)\mapsto(b,a\oplus b)$ and $(a,b,c)\mapsto(b,c,a\oplus b)$. Each block is bijective and has no nonzero fixed point.

For any aligned block of $N$ anchors, $i$, $j$ and $i\oplus j$ each visit every bin once. Varying $d_k$ over the next dimension visits every pair in $N^2$ anchors. With A, set $\ell=\lfloor k/N^2\rfloor\bmod P$, $i=F_\ell^{-1}(k\bmod N)$ and $j=L(F_\ell(i))\oplus d_k$. This extends the same argument to the selected XOR and covers all $PN^2$ triples. Apply independent fixed phase offsets to heads or readers if desired.

If the pair is missing, replace the weakest winner. If it is present, use the scheduled lane. Recompute the four live logits. On this anchor alone use $p'=(1-\zeta)p+\zeta\,e_{\rm anchor}$, $\zeta=1/16$, so the selected slot has a mass floor. The value gradient uses $p'$, while the logit Jacobian is $(1-\zeta)(\operatorname{diag}p-pp^\top)$. Use $p'$ for detached sharpness and count exactly four pairs. No fifth read is required.

At 100B tokens and 65,536 tokens per accepted step there are about 1.53 million opportunities, or 93 complete Flagship sweeps for $P=1$ if each anchor qualifies. The precise guarantee is **inclusion and positive pre-gate mass per completed sweep**. It does not imply useful gradients, open gates, natural utilization or generalization. Keep separate forced and organic histograms. Stop forcing during a final natural-routing interval and report its length. A model that loses coverage immediately after forcing fails the intended objective.

### 3.6 Training and memory ledger for B

Every B variant adds zero trainable parameters and zero serving FLOPs or serving state beyond the existing exported biases. The estimates below describe individual arms. $G=24$ includes all readers. A row is one sampled token across those groups. Forward counts cover the named dense products. They exclude masks, reductions outside the products, transcendentals and backward unless specified. The same numbers apply to both scales when $G,K$ agree.

| Arm and accounting unit | Arena FLOPs | Flagship FLOPs | Extra FP32 storage, Arena / Flagship |
|---|---:|---:|---|
| Spherical target versus E2, per row | 0 | 0 | Replace eight existing constants |
| Lagged moments, per row, $S^-x$ and $xx^\top$ accumulation | 98,304 | 98,304 | 99 / 99 KiB history, same again for pending sums |
| Optional paired cross-moment, per row, $C^-x_b$ and outer product | 49,152 | 49,152 | 48 / 48 KiB history plus matching accumulator |
| Riesz on side keys, $2H$ full Gram matrices per application | 2,097,152 | 8,388,608 | 128 / 512 KiB for all Grams |
| Joint mass EMA alone, four gathers per head and site | $O(4RH)$ | $O(4RH)$ | 192 / 768 KiB history plus pending counts |
| Query-only information loss, four live score dot products per head and site on the existing detached-input E2 branch | 7,680 | 7,680 | Reuse selected indices and auxiliary queries |
| Four Sinkhorn iterations, per commit at $L=256$ | 6,291,456 | 12,582,912 | 1.5 / 3 MiB sample if kernel overwrites scores |
| Forced coverage, per anchor | Four-row mix plus $O(RH)$ | Same | One shared 64-bit cursor and fixed offsets |

The lagged row cost is $4GK^2$ under the two-FLOP accumulation convention. The Riesz line is $4HN^2K$ excluding $HN(N-1)$ pair potentials. The transport line counts $4GLN$ per iteration. A log-domain kernel adds exponentials and logarithms. A group-serial transport workspace needs at least the two scaling vectors in addition to the score reservoir. A dense FP32 E2 phase tile alone has $24\cdot8\cdot1024\cdot16$ entries, or 12 MiB. Current E2 projects $2GKS_p=24,576$ FLOPs per sampled row and evaluates 3,072 sine/cosine pairs. Recomputing queries on detached inputs costs $4RdHK$ per original row, 393,216 at Arena and 1,179,648 at Flagship. Replacing E2 removes its trigonometric work only if that branch is actually disabled. These quantities should be profiled separately from the forward reader.

## 4. Proposal C — A document-local fast-weight overlay

### 4.1 Asymmetric binding

Static rows represent associations shared across documents. An entity introduced in a document may need a temporary and contradictory binding. The proposed overlay is a direct-mapped associative store at the **last reader only**. It follows the fast-weight interpretation of [Schlag, Irie and Schmidhuber](https://arxiv.org/abs/2102.11174) and the prediction-error update used in [DeltaNet](https://arxiv.org/abs/2406.06484). Restricting the key to one slot makes a sparse implementation possible.

For each document and head maintain $F\in\mathbb R^{N\times V}$, $N$ integer tags initially empty, and one pending address initially empty. Choose slot $i$ and tag $j$ for the original reader, or tag $Pj+\ell$ with A. A hit requires both slot and tag agreement. The physical capacity is $N$ concurrent bindings per head, even if $N^2P$ identifiers exist. The static bank and its learned keys remain immutable during inference.

At input token $t$, use the existing four pairs and probabilities. For $e=(i,j,\ell)$ let $m_{te}$ be the indicator that the stored tag in slot $i$ agrees, evaluated before any write at $t$. Define

$$
o_t=\sum_{e\in S_t}p_{te}m_{te} F^-_{i_e},\qquad
v_t^*=v_t+\gamma_F o_t,\qquad \gamma_F=0.25 .
$$

Replace the raw head read **before** its existing normalization. For V2 use the resulting per-head gate $g_{ht}$ for the write rate $\beta_{ht}$. For the base reader broadcast its scalar gate to all heads. The overlay never adds a new logit to the four-way softmax. The sharpness feature retains its original definition. When no tags match, the forward read equals the static read exactly in real arithmetic.

After the read, bind the preceding token's pending top-one **live** address to a representation of the current input. For head $h$, take

$$
y_{ht}=0.02\,\operatorname{clip}_{[-4,4]}(z_{t,hV:(h+1)V}).
$$

Both full presets have $HV\le d$. This fixed partition of the output of `pre` needs no new projection. The scale matches the bank's initialization. A learned model can adapt its contextual features during training. For a pending slot $i$ and pending tag $j^*$ let $a_t=\mathbf1_{\rm tag_i=j^*}$, $f^-=a_tF_i^-$. Update only that slot,

$$
F_i^+=f^-+\beta_{ht}(y_{ht}-f^-),\qquad
\operatorname{tag}_i^+=j^* .
$$

A mismatched tag invalidates the old vector before the update. All other slots persist. Finally set the pending key to the highest-probability current address, using a fixed tie rule. No current address can read its own write. For the input fragment “Kestrel is amber”, the route at “is” can encode the contextual subject and relation. Only after “amber” arrives does the overlay bind that route to its representation. A later “Kestrel is” can retrieve it before predicting the answer. Obtaining the same route across paraphrases is a learned capability and a failure mode to measure.

The update is a one-hot delta rule. With slot basis $e_i$, after resetting a conflicting row to zero it is $F^+=F^-+\beta e_i(y-(F^-)^\top e_i)^\top$. Each coordinate stays within $[-0.08,0.08]$ from a zero start because the update is convex. Repeated matches at constant $\beta$ retain the old binding with coefficient $(1-\beta)^k$ after $k$ updates. The Hebbian control uses $F_i^+=f^-+\beta y$. Its norm can grow linearly for repeated identical evidence. Report clipping frequency for a separately bounded Hebbian control. Neither recurrence solves slot interference. Under independent uniform competing writes, survival after $u$ writes with distinct conflicting tags on a slot hit is $(1-1/N)^u$. The corresponding median is about 44 writes at Arena and 88 at Flagship. Suppressing low-confidence writes is a useful follow-up if this bottleneck dominates.

### 4.2 Causality, gradients and replay

At a document start clear the tags, vectors and pending addresses **before** the first read. Skip binding from or to BOS. Ignore padding by an input-presence mask. Never branch on `valid_f`, `valid_e2_f`, a future label or a look-ahead end marker during the overlay forward. A packed row with a new BOS starts a new store. A continued segment of the same stream must carry its store explicitly or use a declared cold start for both arms. With a fixed model, induction on token position gives prefix causality. All lookup inputs are functions of the current prefix, the prior store is a function of earlier inputs, and the post-read update uses only those two sources.

For a matched or reset slot with adjoint $u=\bar F_i^+$ from the future, the write contributes

$$
\bar y\mathrel{+}=\beta u,\qquad
\bar\beta\mathrel{+}=u^\top(y-f^-),\qquad
\bar F_i^-\mathrel{+}=a_t(1-\beta)u.
$$

Scatter $\bar y$ into the selected coordinates of $z$ with multiplier 0.02 inside the clipping interval. The rate adjoint joins the existing gate before its sigmoid derivative. For $w=\bar v_t^*$ the read contributes

$$
\bar F_{i_e}^-\mathrel{+}=\gamma_F p_{te}m_{te} w,\qquad
\bar p_{te}\mathrel{+}=\gamma_F m_{te} w^\top F_{i_e}^-,\qquad
\bar v_t\mathrel{+}=w .
$$

Add the static value contribution to $\bar p$ and use the ordinary softmax Jacobian. Untouched rows pass future adjoints through unchanged. Discrete tags and the pending argmax have no derivative. Reset and eviction sever the old write path. Reverse the write before backpropagating the read so the gate receives the future signal. For truncated training, detach carried state every 128 tokens while retaining its forward contents within a document. Compare against a fully detached write control and longer truncation on the same sequences. This choice limits gradient propagation while preserving the stored values.

An inference cache must own this state per sequence. Fork it for beams or speculative branches. Publish only accepted tokens, and undo rejected writes in reverse order or replay the accepted suffix from a snapshot. On sliding-window eviction, rebuild from the retained document if the declared model semantics are window-limited. Never reuse an overlay after a change of weights, load biases, precision, prefix or request identity. Exclude ephemeral state from shared weights, SWA, model exports and server-wide caches.

### 4.3 State and arithmetic

Store FP32 vectors, signed 32-bit tags with an empty sentinel, and one packed 32-bit pending address per head. The last reader adds $4HN(V+1)+4H$ bytes per stream. If every reader gets an independent store, multiply by $R$. At batch size $B$ the inference term scales as $O(BHNV)$ for a fixed number of sites. Distinct documents in one stream can reuse storage after reset.

| One final-reader overlay | Added parameters | Added FP32 state per stream | 16-bit vectors with 32-bit metadata | Worst-case added FLOPs/token | Four reads + one vector write, FP32 |
|---|---:|---:|---:|---:|---:|
| Arena | 0 | 33,808 B | 17,424 B | 1,792 | 2,560 B |
| Flagship | 0 | 264,208 B | 133,136 B | 7,168 | 10,240 B |

The arithmetic charges $8HV$ for four weighted hits, $2HV$ for scaled injection, $HV$ for the target scale and $3HV$ for the delta update. Comparisons, address packing and masked branches are separate. Vector traffic in the last column assumes the old write row is already resident or reset. A distinct old-row read adds up to $4HV$ bytes. Scores, tags and state synchronization incur additional traffic. A serving budget for 32 Flagship streams is 8,454,656 bytes in FP32 before speculative copies.

Training stores more than the live state. Naively saving $F$ at each position costs $O(BTHNV)$ for sequence length $T$. A reversible **log of overwritten rows** needs the prior row and tag plus the slot index for every accepted write. At 128 positions the FP32 row payload alone is 64 KiB per Arena stream and 256 KiB per Flagship stream. Restore the overwritten row before reading the old state in reverse. This works even at $\beta=1$ because no division is used. Alternatively checkpoint each chunk and replay. The sequential read–gate–write dependency can dominate wall time even with this small FLOP count. A scan that assumes write rates independent of the current read changes the model.

## 5. Prioritized Arena experiment design

### 5.1 Controls and decision rules

All rows below preserve **25,427,085 stored and 13,630,605 active parameters**. Keep the existing Arena V_Stack widths, three semantic sites, tokenizer, non-semantic dynamics, clipping policy, curriculum and optimizer partitions fixed. Use the same 1 GiB unique-data manifest and its 1K, 2K and 4K context phases. The [reference protocol in the project overview](../../README.md) records 263,395,946 unique targets over 8,045 steps. Use paired seeds 4829 and 9059 for screening finalists and an independent third seed for confirmation. These are proposed comparisons, not completed runs.

Before any long run, profile the score products, selection, reads, backward scatter, auxiliary projection, trigonometric tiles and state updates separately. Preserve the FP32 selection path. Profile a fused candidate gather and signed broadcast before interpreting a wall-time difference. Record allocator peak, saved tensors, effective value bytes, kernel count, training throughput and single-stream decode latency. Compare both equal-token and equal-wall-time checkpoints. All inference FLOP deltas below are relative to the V_Stack semantic subsystem, whose three readers cost 722,688 core FLOPs per token.

| Priority | Arm | Single change or specified interaction | Inference delta | Primary discriminator |
|---:|---|---|---|---|
| 0 | Control | Current V_Stack with untouched E2 and load controller | 0 | Joint mass, dense recall, gate-conditioned coverage, paired BPB |
| 0 | No E2 | Disable only auxiliary loss and its projection collection while retaining the optimizer schedule | 0 | Does E2 still protect usage at this scale? |
| 1 | Spherical E2 | Replace the eight reference values only | 0 | Hinge activity, effective rank, rare and mixed BPB |
| 2 | Lagged spectrum | Replace sliced loss with lagged first and second moments | 0 | Pair entropy per unit of training time |
| 2 | Cross-moment | Add the paired term to the lagged arm | 0 | Side dependence, rare-fact retention |
| 2 | Key energy | Add side-key Riesz energy to the control | 0 | Minimum key separation versus organic pair coverage |
| 3 | Joint information | Add the lagged mass term, initially $\kappa=0$ | 0 | Joint coverage versus conditional entropy and gate saturation |
| 3 | Delayed transport | Add only the bounded dual correction | 0 | Hard-route starvation, transport residuals, bias saturation |
| 3 | Coverage | Add the anchor schedule to delayed transport, then disable it for the final 10% | 0 | Organic survival after removal |
| 4 | Two lanes | $P=2$, identity $Q$, control E2 | 0 core FLOPs | $F_{90}$ per byte, lane entropy, backward cost |
| 4 | Packing control | Same two-lane addresses, zero-pad each block in its own coordinate interval and scale by $\sqrt2$ | Same core budget | Contribution of signed spreading versus separation alone |
| 5 | Four lanes | $P=4$ only if two lanes retain sufficient rank | 0 core FLOPs | Capacity curve at eight coefficients per slot |
| 5 | Interaction | Best eligible geometry arm with best packing arm | 0 core FLOPs | Complementarity versus both constituents |
| 6 | Episodic controls | Empty store, detached writes, Hebbian update and differentiable delta as separate arms | Up to +1,792 FLOPs and 33,808 B per stream | Entity binding, corrections, reset isolation, latency |

Use the same optimizer-step seeds for dropout and other stochastic branches. When removing random projections, isolate their random stream or consume the corresponding draws so later stochastic operations remain comparable. Preserve the schedule's dynamics flag even in the No E2 comparison. For new losses on different scales, use a short calibration prefix to match the median auxiliary gradient RMS at the affected weights relative to their language gradient. Freeze the resulting multiplier for all evaluation seeds. Record the calibration target and a fixed-coefficient sensitivity arm. For the key-energy arm use the language gradient of the keys as the denominator. A comparison that accidentally rescales all query updates cannot isolate geometry.

The following thresholds are design choices for preregistration. Use paired document resampling within source strata for the change in bits per byte (BPB), with per-seed effects reported separately. Select on development data and confirm one frozen candidate on untouched data. A general-purpose promotion requires a negative mixed-BPB change with a paired 95% upper bound below zero, no mean regression above 0.002 BPB on either rare text or out-of-domain reference text, and at most 3% slower training at matched tokens. Also report raw and identically selected SWA checkpoints. Do not select by entropy alone. Retain a specialist result separately when it improves targeted recall but misses the general-purpose gate.

For A, define the interference interval, binding-load grid and answer vocabulary before training. Count a $2\times$ or $4\times$ gain only when the lower confidence bound of the paired $F_{90}$-per-byte ratio clears that threshold. If an arm never reaches 90%, report the curve and a censored bound. For C, randomize entity spellings, insert contradictory updates and distractors, stratify by gap and compare to the unmodified copy mechanism. Measure first-answer and full-answer accuracy, wrong-document retrieval and stale-answer rate. Any suffix sensitivity, cross-request carryover or mismatch between full prefill and accepted incremental replay blocks promotion regardless of BPB.

### 5.2 How to interpret failures

| Observation | Discriminating follow-up |
|---|---|
| High marginal usage and low joint entropy | Inspect $I(I;J)$, XOR collisions and dependence across readers before increasing $N$. |
| Good biased recall and poor live recall | Inspect bias spans and raw score margins. A wider additive shortlist alone may preserve the wrong ranking. |
| High top-four recall and low dense mass | Compare downstream writes and loss under the dense diagnostic. Check whether specialization makes the sparse read useful. |
| Good row coverage and weak value gradients | Inspect probability mass, gate-conditioned counts, normalized read magnitudes and disagreement between reader gradients. |
| Uniform lanes and low $F_{90}$ | Inspect effective rank and isolated-lane reconstruction. Narrow blocks may lose essential feature dimensions. |
| Good forced counts and poor organic counts | Stop claiming recovery. Inspect clipped biases, dormant keys and side dependence during the unforced interval. |
| Cache hits without answer gains | Measure tag collisions, write-to-query alignment and survival by gap. Separate retrieval failures from decoding failures. |

## 6. Implementation blueprint for the Burn stack

1. **Represent semantics explicitly.** In [configuration](../../src/config.rs), separate the addressing version, lane count, E2 reference, geometry loss, post-step transport and episodic policy. Legacy defaults reproduce the present graph. Require a power-of-two side, adequate key width, lane divisibility and $HV\le d$ for the fixed writer. Keep the original table shape. Expose both logical addresses and physical coefficients in the census.
2. **Factor the reader at the support boundary.** In [memory](../../src/memory.rs), separate detached candidate selection, live score gathering, raw value aggregation and gate/write application. Return indices, optional lane IDs, live probabilities and detached aggregate counters without copying full score arrays to the host. Keep normalized keys scoped to the same differentiable forward. Use the same support routine in the full model and cached path. Collect the dense oracle only on a bounded diagnostic sample outside normal serving.
3. **Keep the optimizer transaction atomic.** In [dynamics](../../src/dynamics.rs), build the spherical target once and hold detached, typed moment buffers beside the existing load state. In [training](../../src/train.rs) accumulate pending sums and a bounded score sample. In [optimizer](../../src/optim_kora.rs), publish updates exactly once after a successful step. Discard pending state on overflow. Persist the step, seed policy, moments, cursor and controller configuration for exact resume. Keep bias calibration separate from NorMuon and existing optimizer balancing.
4. **Give episodic state an owner.** In [model execution](../../src/model.rs) scan the last reader in document order with independent batch lanes. In [incremental decoding](../../src/kv_cache.rs) extend the request cache, reset, suffix append and window rebuild paths. Reuse the precomputed normalized bank. Store rollback metadata with speculative branches. Avoid a mutable field on the shared model or on training load state. A cached append must advance the overlay exactly once for each previously unseen input.
5. **Version checkpoints and exports.** The [KBIN reader and writer](../../src/kbin.rs) load the same dense tensor shape for multiple possible interpretations. Require explicit lane layout, permutation and writer metadata, and fail closed on unknown versions. For warm starts, $C_\ell=D_\ell^\top Q_{ij}^\top W_{ij}/\sqrt P$ projects a legacy row into orthogonal components. Their decoded sum reconstructs the legacy row, but choosing one component changes the function. Reset affected optimizer moments or define a validated conversion. The [standard KORA2 exporter](../../src/kora2_export.rs) targets non-V_Stack Flagship models. Keep legacy inference available for training-only B changes. Require a reader-aware format and runtime for A and C.
6. **Establish correctness before scaling.** Future verification should include exhaustive small-table ranking with ties, the sufficient recall certificate, fixed-support gradient comparisons, masks at BOS and missing targets, empty steps, rejected-update replay, checkpoint restoration, lane inversion, packed-document permutation, prefill/decode equivalence, eviction and speculative rollback. Profile the chosen kernels before a full Arena comparison. Only then consider a Flagship transfer with its own V width, base gate and WSD controller.

## 7. Recommendation

Start v3.1 with the joint-address audit and exact spherical target. If side geometry is healthy but address dependence remains high, prioritize the joint information and cross-moment arms. If hard side starvation dominates, evaluate delayed calibration and the bounded coverage intervention. If meaningful rows are already well utilized, move to the two-lane reader and measure where reduced width first harms recall.

Reserve the document-local writer for v4.0 because it changes the execution contract for prefill, decoding and speculative acceptance. The central decision is empirical. Determine whether the next byte is worth more as a wider permanent value, an additional addressable coefficient block or a temporary binding whose lifetime ends at the document boundary.
