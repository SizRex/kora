# Paper 13. Channel-wise Kimi Delta Attention for grouped Kora Hybrid

**Kora v4.5 / v5.0 engineering proposal | Burn 0.22.1 | CubeCL 0.11.4 | RX 7900 XTX**

**Decision.** Give each of the 64 key coordinates in a recurrent KV group its own retention gate. Keep one write strength per group, the present global GQA layers and the existing FP32 state. Start with a rank-32 projection and a separate control at exactly the scalar parameter budget. One triangular system serves every value coordinate because decay acts on keys before prediction. Its two key operands differ.

This is a design and static source audit. The proposed kernels, flags, counts for new models and release gates are prospective. There are no new GPU measurements, test results, throughput predictions or BPB results here. The exact byte counts below describe explicit allocations and a specified access schedule. They do not predict physical DRAM traffic.

## 1. What changes in the live model

The reference is [Paper 05, section 3](05_attention_hybrid_linear_and_rope_v4.md) as implemented in [model.rs](../../src/model.rs), [kernels_deltanet.rs](../../src/kernels_deltanet.rs), [config.rs](../../src/config.rs) and [kv_cache.rs](../../src/kv_cache.rs). [Cargo.lock](../../Cargo.lock) pins the two versions above.

| Quantity | Arena `arena_25m_v4` | Flagship `flagship_510m_v4` |
|---|---:|---:|
| Model width $D$, query heads $H$, KV groups $G$ | 256, 4, 2 | 768, 12, 4 |
| Head width $p=D/H$, heads per group $m=H/G$ | 64, 2 | 64, 3 |
| Layers, recurrent layers $n$ | 12, 9 | 14, 10 |
| Global GQA indices, zero based | 3, 7, 11 | 3, 7, 11, 13 |
| Channel gate width $F=Gp$ | 128 | 256 |

`KoraConfig::is_deltanet_layer` requires hybrid mode, excludes every fourth layer and always excludes the last. A query head $h$ uses group $\lfloor h/m\rfloor$. With batch $B$ and length $T$, the core receives FP32 `q [B,T,H,p]`, `k,v [B,T,G,p]`, `beta [B,T,G]` and flattened I32 `doc_id [B*T]`. Replace `alpha [B,T,G]` by `[B,T,G,p]` only in the new mode. Return `[B,T,H,p]`.

Preserve the following order in `KoraAttention::forward_deltanet` (lines 280-363).

1. Project Q and joint KV. Apply the separate Q/K RMS norms, SiLU and row L2 normalization with denominator clamped below at $10^{-6}$. The core has no extra attention temperature or RoPE.
2. Run the existing optional DepthRoute value mix before writing memory. Publish that same mixed V through the caller's BSHD or BHSD anchor path.
3. Compute FP32 gates. Today `new_layer` zeroes both bias-free `AmpLinear` weights. The scalar gate is $\alpha=\sigma(zW_a+b_a)$ with group half-lives $64\cdot64^{g/(G-1)}$ or 512 for $G=1$. Keep $\beta=2\sigma(zW_b-\ln 3)$, initially 0.5. The public kernel comment says $(0,1)$ for beta, while both live callers permit $(0,2)$ and FP32 can reach the endpoints.
4. Apply the existing optional sigmoid output gate per query head, flatten to `[B,T,D]` and run `out`. Keep `AmpLinear::forward_3d` and its FP32 result policy from [layers.rs](../../src/layers.rs).

[Moonshot's Kimi Linear report, sections 3-4 and equations 1, 6-10](https://arxiv.org/pdf/2510.26692#page=4) uses diagonal key decay, a low-rank forget projection with rank equal to its head width of 128, short convolutions, a different output gate and global MLA. The [official release](https://github.com/MoonshotAI/Kimi-Linear) links the KDA implementation. Here the experiment isolates channel retention within Kora's grouping, normalized Q/K, extended beta range, value routing and GQA schedule. Kimi's model-level speed and quality numbers do not transfer.

### 1.1 Resolve the transpose before writing a kernel

Suppress batch and group. Let $M$ use the paper's key-by-value layout and let $S=M^\top$ use Rust's **value-by-key** layout `S[dv,dk]`. Write $D_i=\operatorname{Diag}(\alpha_i)$ and $J_i=I-\beta_i k_i k_i^\top$. With a reset selecting a literal zero predecessor, the equivalent recurrences are

$$
M_i=J_i D_i M_{i-1}+\beta_i k_i v_i^\top,\qquad
S_i=S_{i-1}D_i J_i+\beta_i v_i k_i^\top .
$$

In actual storage, form $P_i^*=S_{i-1}D_i$ or zero on reset, $u_i=\beta_i(v_i-P_i^* k_i)$, $S_i=P_i^*+u_i k_i^\top$ and $o_{ih}=S_i q_{ih}$. Thus `[B,G,1,p]` broadcasts over values. Equal channels recover the scalar recurrence. In general $J_iD_i\ne D_iJ_i$ since their off-diagonal difference is $-\beta_i k_{id}k_{if}(\alpha_{if}-\alpha_{id})$. Moving the gate after prediction changes the operator.

**Why the axis matters.** With key decay every earlier write contributes a scalar $k_i^\top D_i\cdots D_{j+1}k_j$ times the whole vector $u_j$ to the next prediction. All 64 value columns therefore share one triangular coefficient matrix. For value decay $M_i=J_i M_{i-1}D_i^{v}+\beta_i k_i v_i^\top$, the corresponding coefficient in column $f$ is $(k_i^\top k_j)\prod_{s=j+1}^{i}\alpha^v_{sf}$. Two identical unit keys and two different value gates already give two different coefficients. This rules out the same single solve on **unscaled innovations**.

Value decay also admits exact chunking. One can solve per value channel, or expand the common products of $J_i$ and attach value suffixes to writes. With strictly positive gates, dividing each innovation column by its own prefix would also give a shared unweighted solve, but that scaling is singular at a zero. The design below uses the KDA axis and one division-free solve shared by every value and query head in a group.

## 2. A 32-row factorization with document boundaries

Set $C=32$, $N=\lceil T/C\rceil$. A chunk starting at $t_0$ has $l=\min(C,T-t_0)$ valid rows and last index $e=l-1$. Use $S^-$ and $S^+$ for its incoming and outgoing Rust-layout states. Let $\rho_i$ indicate absolute position zero or an adjacent document-ID change, including the comparison to $t_0-1$ across a chunk boundary. Let $s_i=\sum_{a=0}^i \rho_a$. Thus $s_i=0$ means connected to $S^-$. Use $s=-1$ for padding and exclude invalid rows first. Counting changes even handles a repeated ID after an intervening document.

Within each channel use a fresh FP32 log prefix per chunk and reset it at each BOS. For a positive gate let $\ell_{id}=\log\alpha_{id}$. Set $g_{-1,d}=0$ and

$$
g_{id}=\begin{cases}
0 & \rho_i=1,\\
g_{i-1,d}+\ell_{id} & \rho_i=0 .
\end{cases}
$$

This is the inclusive sum of live log gates from the chunk start or immediately after the last reset. The BOS gate is dead. For valid rows define

$$
\begin{aligned}
P_{id}&=\mathbf 1[s_i=0]\prod_{a=0}^{i}\alpha_{ad},\\
\Gamma_{ijd}&=\mathbf 1[j\le i,\ s_i=s_j]\prod_{a=j+1}^{i}\alpha_{ad},\\
E_d&=P_{ed},\qquad R_{jd}=\Gamma_{ejd}K_{jd}.
\end{aligned}
$$

On their live branches these are $P_{id}=\exp(g_{id})$ and $\Gamma_{ijd}=\exp(g_{id}-g_{jd})$. The diagonal is exactly one, including on BOS. Use a literal zero on masked branches. Never divide prefixes. $P$ and $R$ are $32\times64$ each and $E$ is a row view. $\Gamma$ is a mathematical tensor only. A single FP32 $32\times32\times64$ allocation would cost 262,144 bytes.

### 2.1 Derive the triangular system

Pack tokens as rows. $K,V,Q_h,U$ are $C\times p$. Set $X=P\odot K$, $Q_h^0=P\odot Q_h$, and $\mathcal B=\operatorname{Diag}(\beta)$. Define the strict matrix $L$ and the causal read matrix $A_h$ by

$$
L_{ij}=\mathbf 1[j<i]\sum_d K_{id}\Gamma_{ijd}K_{jd},\qquad
(A_h)_{ij}=\mathbf 1[j\le i]\sum_d Q_{hid}\Gamma_{ijd}K_{jd}.
$$

Expanding the recurrence gives $S_i=S^-\operatorname{Diag}(P_i)+\sum_{j\le i}u_j(\Gamma_{ij}\odot k_j)^\top$. Insert only the earlier writes in $P_i^* k_i$. The resulting prediction matrix is $X(S^-)^\top+LU$, so

$$
\begin{aligned}
N_L&=I+\mathcal B L,\qquad
\mathcal T=N_L^{-1}\mathcal B,\\
W&=\mathcal T X,\qquad U_0=\mathcal T V,\qquad U=U_0-W(S^-)^\top,\\
O_h&=Q_h^0(S^-)^\top+A_h U,\qquad
S^+=S^-\operatorname{Diag}(E)+U^\top R.
\end{aligned}
$$

This is the chunked UT/WY representation. The transition on $S^-$ is right multiplication by $\operatorname{Diag}(E)-W^\top R$ with additive update $U_0^\top R$. Solve the two right-hand sides by substitution, $Y_i=B_i-\beta_i\sum_{j<i}L_{ij}Y_j$ for $B=\mathcal B X,\mathcal B V$. Every pivot is one. No explicit inverse, determinant, gate reciprocal or pivot division is needed. A reset inside the chunk erases the exit carry while earlier outputs may still depend on $S^-$. Do not blank the entire chunk.

**Why one prefix-scaled key matrix fails.** Within a positive segment define formal rows $K_i^+=K_i\odot\exp(g_i)$ and $K_i^-=K_i\odot\exp(-g_i)$. Equation 6 of the [report](https://arxiv.org/pdf/2510.26692#page=4) corresponds to

$$
\mathcal T=\left(I+\operatorname{strictLower}
  \left(\mathcal B K^+(K^-)^\top\right)\right)^{-1}\mathcal B
$$

with cross-segment entries removed. The efficient prefix construction uses two different operands. Using the same prefix-scaled tensor twice gives $g_i+g_j$ instead of $g_i-g_j$. For one live coordinate, two unit keys and consecutive prefixes $1/2,1/4$, the desired off-diagonal is $1/2$ and the same-factor product is $1/8$. More generally a segment of 32 identical unit keys with constant retention $a\in(0,1)$ has the natural unit-diagonal symmetric completion $a^{|i-j|}$ of rank 32 (successive row elimination gives determinant $(1-a^2)^{31}$). A single scaled active coordinate has rank at most one. Evaluate the causal differences directly in the kernel.

There is also a literal symmetric Gram interpretation, which gives an independent proof of the UT identity. For each coordinate construct auxiliary unit vectors $f_{id}$ in an independent $C$-dimensional space. Start with $f_{0d}=e_0$. For $i>0$ take $a=0$ on BOS and $a=\alpha_{id}$ otherwise, and define $f_{id}=a f_{i-1,d}+\sqrt{1-a^2}\,e_i$. Because the new basis vector is orthogonal to the preceding span, induction gives $f_{id}^\top f_{jd}=\Gamma_{ijd}$ for $i\ge j$. Concatenate $K_{id}f_{id}$ over $d$ to obtain each row of $\widetilde K$. Its Gram has exactly the desired lower triangle. Consequently

$$
\mathcal T=\left(I+\operatorname{strictLower}
\left(\mathcal B\widetilde K\widetilde K^\top\right)\right)^{-1}\mathcal B .
$$

This construction uses $C p=2048$ auxiliary coordinates per row before any compression. Its row span has dimension at most 32, so one could rotate into that span and zero-pad to 64. Neither the expanded features nor a decomposition of their Gram belongs in the execution path. At $\alpha=1$ the auxiliary square root is also a poor representation for differentiation. Use the original interval polynomial.

### 2.2 Numeric contract for both passes

* Require finite normalized Q/K, finite V and upstream gradients, $\alpha\in[0,1]$ and $\beta\in[0,2]$. Reject invalid inputs in qualification. Never turn a NaN into a valid gate. Keep the two projections for the rank path, gate nonlinearities, state, solves, sums, exponentials and adjoints in FP32.
* In the proposed fast path mark a channel within a single contiguous document segment for direct products if **any live gate in that segment of the chunk is below 0.5**. This conservative engineering threshold bounds normal prefixes to $[-32\ln2,0]$. For a live pair compute `exp(min(0, g_i - g_j))` and for a live prefix use `exp(min(0, g_i))`. The upper guard only restores monotonicity. There is no positive exponent, no evaluation of $K^-$ and no artificial positive floor. Branch on the mask before doing arithmetic.
* For a marked channel and segment carry raw alpha in the same scratch column. Use bounded products over exactly the intervals above, in ascending time order, including for $P$ and $R$. Avoid `log(0)`, `-inf - -inf` and reciprocal rescaling. A zero **channel** breaks only intervals containing that factor. Its own diagonal survives. Underflow may round a tiny product to zero. A backend that flushes subnormals needs a like-for-like oracle and an error report. A hard lower exponent clamp would change the function. The backward pass below excludes the differentiated factor even when the forward product rounded to zero.
* At $T=4096$ there are 128 independent prefix origins. No exponent spans all 4096 steps. For $\|k_i\|_2\le1$, $J_i$ has eigenvalues $1$ on the complement and $1-\beta_i\|k_i\|_2^2$ along the key. Thus $\|D_iJ_i\|_2\le1$, and with zero initial state $\|S_t\|_F\le2T\max_i\|v_i\|_2$. With output adjoints bounded by $J$ in vector norm the recurrent state adjoint is bounded by $mTJ$ for unit-bounded queries and zero terminal loss. These real-arithmetic bounds and the interval rules remove decay-induced blowups. They cannot guarantee finite FP32 results for arbitrary magnitudes, loss scaling or invalid inputs. Require finite intermediate buffers and numerical parity before promotion. Algebraic exactness does not imply identical rounding across reduction trees.

## 3. Exact five-input adjoint

An overbar denotes a loss gradient. For one group write $J_h^o=\bar O_h$ for each head's upstream rows and $F_s=\bar S^+$ for the adjoint arriving from the next chunk. The last chunk starts with $F_s=0$ because the training API returns only $O$. All sums over heads below run over the $m$ heads of this group.

### 3.1 Readout, solve and reverse scan

Differentiating $O_h$ and $S^+$ gives

$$
\begin{aligned}
\bar Q_h^0&=J_h^o S^-,&
\bar A_h&=\operatorname{tril}\left(J_h^o U^\top\right),\\
D_U&=\sum_h A_h^\top J_h^o,&
D_S&=\sum_h (J_h^o)^\top Q_h^0,\\
\bar R&=U F_s,&
\bar E_d&=\sum_f (F_s)_{fd}S^-_{fd},\\
\bar U&=D_U+R F_s^\top .
\end{aligned}
$$

Mask $\bar A_h$ to valid same-segment entries. Use the implicit system $N_L U=\mathcal B(V-X(S^-)^\top)$, which differentiates both forward solves without saving $W$ or $U_0$. Multiplying its differential by $Z=N_L^{-\top}\bar U$ eliminates $dU$. Precompute two right-hand sides independently for every chunk, then scan in reverse.

$$
\begin{aligned}
N_L^\top Z_0&=D_U,\qquad N_L^\top Y=R,\qquad Z=Z_0+YF_s^\top,\\
\bar S^-&=D_S+F_s\operatorname{Diag}(E)-Z^\top(\mathcal B X).
\end{aligned}
$$

For a transpose solve, row $i$ subtracts $\sum_{j>i}\beta_j L_{ji}Y_j$ from its right-hand side. Save $F_s$ before replacing it with $\bar S^-$. Within a chunk the value-row tiles of the scan are independent. If the first token resets, $\bar S^-=0$. If only a later token resets, $E=0$ and the prefix of $D_S-Z^\top\mathcal B X$ still propagates.

The remaining VJP (vector-Jacobian product) follows directly from the same differential.

$$
\begin{aligned}
\bar V&=\mathcal B Z,\qquad \bar X=-\mathcal B Z S^-,\\
\bar L_{ij}&=-\mathbf 1[j<i,\ s_i=s_j]\beta_i\langle Z_i,U_j\rangle,\\
\bar\beta_i&=\langle Z_i,V_i\rangle
-\langle(ZS^-)_i,X_i\rangle
-\sum_{j<i}L_{ij}\langle Z_i,U_j\rangle .
\end{aligned}
$$

The beta formula also holds at zero. In particular, computing it as a ratio involving $\beta_i$ would lose a valid derivative. These expressions account for future outputs through $F_s$, including the derivative of the state transition.

### 3.2 Key, query and log-decay terms

For each coordinate $d$ suppress its subscript on elementwise factors. Add both endpoints of every key pair.

$$
\begin{aligned}
\bar Q_{hid}&=P_{id}\bar Q^0_{hid}+\sum_{j\le i}\bar A_{hij}\Gamma_{ijd} K_{jd},\\
\bar K_{id}&=P_{id}\bar X_{id}+\Gamma_{eid}\bar R_{id}
+\sum_{j<i}\bar L_{ij}\Gamma_{ijd}K_{jd}\\
&\quad+\sum_{a>i}\bar L_{ai}\Gamma_{aid}K_{ad}
+\sum_h\sum_{a\ge i}\bar A_{hai}\Gamma_{aid}Q_{had}.
\end{aligned}
$$

Let $B_{id}$ and $C_{ijd}$ collect the adjoints of $P_{id}$ and $\Gamma_{ijd}$, including the exit terms.

$$
\begin{aligned}
B_{id}&=\sum_h Q_{hid}\bar Q^0_{hid}+K_{id}\bar X_{id}
+\mathbf 1[i=e]\bar E_d,\\
C_{ijd}&=K_{jd}\left(\sum_h Q_{hid}\bar A_{hij}
+K_{id}\bar L_{ij}+\mathbf 1[i=e]\bar R_{jd}\right).
\end{aligned}
$$

For positive gates accumulate endpoint differences and take one reverse sum **within the same segment**.

$$
\begin{aligned}
\bar g_{id}
&=P_{id}B_{id}+\sum_{j<i}\Gamma_{ijd} C_{ijd}
-\sum_{a>i}\Gamma_{aid} C_{aid},\\
\overline{\log\alpha}_{rd}
&=\mathbf 1[\neg \rho_r]\sum_{i\ge r,\ s_i=s_r}\bar g_{id},\qquad
\bar\alpha_{rd}=\overline{\log\alpha}_{rd}/\alpha_{rd}\quad(\alpha_{rd}>0).
\end{aligned}
$$

The quotient is an identity only. **The device never evaluates it.** Each term spanning row $r$ contributes its original product with factor $r$ removed. Explicitly, on a non-reset row,

$$
\bar\alpha_{rd}=
\sum_{\substack{i\ge r\\s_i=0}} B_{id}
 \prod_{\substack{0\le a\le i\\a\ne r}}\alpha_{ad}
+\sum_{\substack{j<r\le i\\s_i=s_j=s_r}} C_{ijd}
 \prod_{\substack{j<a\le i\\a\ne r}}\alpha_{ad}.
$$

Set $\bar\alpha_{rd}=0$ at every reset. This polynomial extension covers exactly zero, including two zeros in one interval. A single zero can have a nonzero derivative. A second zero in the same interval kills that term. On positive inputs $\alpha\odot\bar\alpha$ recovers the log gradient. Outside the custom operation, Burn differentiates the sigmoid as $\bar x_a=\bar\alpha\odot\alpha\odot(1-\alpha)$ and the doubled sigmoid as $\bar x_b=\bar\beta\odot\beta\odot(1-\beta/2)$.

### 3.3 Fuse the product derivative without storing a channel cube

The following sweep evaluates the polynomial in $O(C^2p)$ scalar operations per head or group on the log path. It eliminates both the endpoint subtraction and the division. Fix a target $i$ and coordinate $d$. Differentiate the scalar expression

$$
x\left(P_{id}c+\sum_{j\le i}\Gamma_{ijd}h_j K_{jd}\right).
$$

| Sweep | $x$ | $c$ | $h_j$ | Gradient of $x$ |
|---|---|---|---|---|
| One read head | $Q_{hid}$ | $\bar Q^0_{hid}$ | $\bar A_{hij}$ | $\bar Q_{hid}$ |
| Key as predictor | $K_{id}$ | $\bar X_{id}$ | $\bar L_{ij}$, strict | Part of $\bar K_{id}$ |
| Exit, only $i=e$ | 1 | $\bar E_d$ | $\bar R_{jd}$ | Discard |

For a fixed $i$ start with `left = c`. Process source rows in ascending order. The segment test for `gamma` applies to the complete interval. A BOS clears the accumulator **before** incorporating that row's write.

```text
for j = 0 .. i inclusive
    gamma = Gamma[i,j,d]
    if reset[j]
        left = 0
    else
        add x * gamma * left to d_alpha[j,d]
        left = alpha[j,d] * left
    add x * gamma * h[j] to d_key_as_source[j,d]
    left = left + h[j] * K[j,d]
add left to d_x if x is a variable
```

Induction gives `left` just before multiplying at $j$ as the weighted prefix through $j-1$. The derivative of the remaining suffix with respect to the updated accumulator is $x\Gamma_{ijd}$. Their product omits precisely $\alpha_{jd}$. On marked columns an on-demand interval loop can raise the worst-case arithmetic to $O(C^3p)$, with $C=32$ fixed. The proposed qualification schedule favors explicit products there. Profile marked-channel frequency and the cost of this path first.

**Independent recurrent check.** With $F=\bar S_i$ from later times, form $F'=F+\sum_h\bar o_{ih}q_{ih}^\top$, $w=F'k_i$ and $D^*=F'-\beta_i w k_i^\top$. Then $\bar q_{ih}=S_i^\top\bar o_{ih}$, $\bar v_i=\beta_i w$, $\bar\beta_i=w^\top(v_i-P_i^*k_i)$, $\bar k_i=(F')^\top u_i-\beta_i(P_i^*)^\top w$. Off BOS, $\bar\alpha_{id}=\sum_f D^*_{fd}(S_{i-1})_{fd}$ and $\bar S_{i-1}=D^*D_i$. At BOS set both to zero. This uses the sequential step alone and is an independent oracle for the signs and axes.

**Isolation.** A document change makes $L,A_h$ block diagonal in contiguous runs. Forward and transpose substitution preserve those blocks. $P$ connects only the initial unbroken run to $S^-$, while $R$ connects only the last run to $S^+$. The sweep resets `left` and suppresses the reset derivative. With finite operands, masked entries selected as literal zero, and fixed reduction order, a perturbation before BOS changes no suffix output or suffix input gradient. A suffix-only loss sends exactly `0.0` into every earlier input. This claim concerns the core for fixed inputs and upstream gradients. Shared model weights still receive contributions from every document.

## 4. Gate projection and exact parameter budget

Use the row-vector convention of `AmpLinear`. All gate matrices below have no internal bias. Keep the existing $D\times G$ beta projection. Add just one trainable flattened `a_bias [F]` with index $gp+d$ to channel logits before their sigmoid.

| Candidate | Alpha logits before bias | Alpha parameters including bias |
|---|---|---:|
| Scalar v4 | $zW_a$ | $DG+G$ |
| Full channel | $zW_f$ | $DF+F$ |
| Rank $r$ | $(zW_{\rm down})W_{\rm up}$ | $r(D+F)+F$ |
| Block, exact budget | Equation below | $G(D+1)$ |

Use a **single** $D\to r$ down projection shared across the groups of each recurrent layer, followed by $r\to F$. Start with linear rank 32. Rank 64 and SiLU between factors are separate comparisons. SiLU preserves the count but changes the function and checkpoint semantics. Initialize `down` with `AmpLinear::new_uniform` and `up` with `AmpLinear::zeros`. Two zero factors would leave both gradients zero. On the first step a zero up matrix intentionally delays the down-matrix gradient until the up matrix moves. For full projection start with zeros. Keep beta initialization unchanged.

For $d=0,\ldots,p-1$ choose the same log-spaced half-life grid in each group.

$$
\tau_d=2\cdot512^{d/(p-1)},\qquad
a_d^*=2^{-1/\tau_d},\qquad
b_{gd}=\log(a_d^*)-\log(1-a_d^*).
$$

Compute the prior in FP64 on the host using `-expm1(-ln(2)/tau)` for $1-a_d^*$, then cast to FP32 as in `new_layer`. For a degenerate one-channel reference choose $\tau=512$. The endpoints are 2 and 1024 tokens for passive decay, since $(a_d^*)^{\tau_d}=1/2$. Learned writes can shorten or redirect retention. This grid specifies the prior only.

**Exact-budget control.** Set $b=D/p$ (4 or 12) and partition the trunk features into $p$ blocks. For each group use $p(b-1)$ individual weights, one shared scalar $s_g$ and $p$ independently learned biases. Define

$$
x_{gd}=b_{gd}+\sum_{j=0}^{b-2}w_{gdj}z_{db+j}+s_g z_{db+b-1}.
$$

Zero $w,s$ initially. Every input feature participates and there are exactly $G[p(b-1)+1+p]=DG+G$ parameters. This trades dense connectivity for an exact match without removing any FFN width, freezing dummy weights or touching routing. For a prior ablation, initialize rank 32 with the original group half-life replicated over channels. Comparing that arm to rank 32 with the new half-lives isolates initialization without changing the trainable tensors.

### 4.1 Integer census

[`expected_full_counts` and the v4 preset assertions](../../src/config.rs) give Full, top-2, single-pass totals **before** Hybrid of 25,370,027 stored and 13,180,331 active for Arena, and 529,016,607 stored and 163,325,727 active for Flagship. The v4 Flagship preset name retains the historical 510M label. The separate `flagship_510m` preset has 510,419,501 and 160,064,045. Both Flagship geometries give the same gate deltas.

For an alpha count $A$, the complete per-layer gate count is $A+DG$ and the whole-model increment over scalar Hybrid is $n[A-(DG+G)]$. All gate weights are dense or always used in the block control. The inactive expert count stays at 12,189,696 or 365,690,880. Each delta below applies equally to stored and active. Cross-check the formula with the actual module visitor in [`KoraModel::census`](../../src/model.rs), which subtracts only inactive routed expert weights.

| Preset and projection | Alpha / layer | All gates / layer | All gates / model | Delta vs Hybrid | Stored | Active |
|---|---:|---:|---:|---:|---:|---:|
| Arena scalar | 514 | 1,026 | 9,234 | 0 | 25,379,261 | 13,189,565 |
| Arena block | 514 | 1,026 | 9,234 | 0 | 25,379,261 | 13,189,565 |
| Arena rank 32 | 12,416 | 12,928 | 116,352 | +107,118 | 25,486,379 | 13,296,683 |
| Arena rank 64 | 24,704 | 25,216 | 226,944 | +217,710 | 25,596,971 | 13,407,275 |
| Arena full | 32,896 | 33,408 | 300,672 | +291,438 | 25,670,699 | 13,481,003 |
| Flagship scalar | 3,076 | 6,148 | 61,480 | 0 | 529,078,087 | 163,387,207 |
| Flagship block | 3,076 | 6,148 | 61,480 | 0 | 529,078,087 | 163,387,207 |
| Flagship rank 32 | 33,024 | 36,096 | 360,960 | +299,480 | 529,377,567 | 163,686,687 |
| Flagship rank 64 | 65,792 | 68,864 | 688,640 | +627,160 | 529,705,247 | 164,014,367 |
| Flagship full | 196,864 | 199,936 | 1,999,360 | +1,937,880 | 531,015,967 | 165,325,087 |

With `--loop-passes 2` add one `loop_embed` of $D$ to both totals, with no replication of weight tensors. Rank 32 then gives **25,486,635 / 13,296,939** and **529,378,335 / 163,687,455**. Additional passes repeat compute. In single-pass forward, counting one multiply-add as two FLOPs, the additional rank-32 projection cost over the scalar gate is $2n[32(D+F)-DG]$, or 211,968 and 593,920 FLOPs per token before bias and activation. This says nothing about achieved speed.

## 5. CubeCL launch design

All names in the first table are existing symbols in [kernels_deltanet.rs](../../src/kernels_deltanet.rs). The short stage IDs in the second table define a proposed implementation. The design has **4 forward and 12 backward dispatches**. It recomputes decay metadata in backward to preserve the saved-state ABI. There are 15 distinct kernel bodies because F0 and B0 share one. Each dispatch uses at most ten tensor bindings.

### 5.1 Audit the 12 current kernels

Prefix the stem with `deltanet_` and append `_kernel`. Count every `Shared::<[f32]>::new_slice` and `Shared::<[i32]>::new_slice` at four bytes per entry, including fallback scratch. The source comments round or undercount several rows. For example, the forward scan allocates 10,752 bytes (10.50 KiB) and its comment lists 10.38 KiB. The peak is 15,744 bytes or 15.375 KiB.

| Current stem | Slice lengths in source order | Bytes | KDA replacement |
|---|---|---:|---|
| `fwd_wy_prep` | 2048 + 1024 + 512 + 4x32 | 14,848 | F0 and F1, gated key pairs and two solves |
| `fwd_state_scan` | 2048 + 2x256 + 4x32 | 10,752 | F2, vector $E$ and preweighted $R$ |
| `fwd_out` | 2048 + 1024 + 512 + 3x32 | 14,720 | F3, $Q^0$ and causal $A$ |
| `bwd_dq` | 2048 + 1024 + 512 + 256 + 3x32 | 15,744 | B1 prepares two adjoints, B2b finishes query gradients |
| `bwd_readout_grp` | 2048 + 1056 + 512 + 3x32 | 14,848 | B2a accumulates $D_U$, B2b accumulates key and decay terms |
| `bwd_ds_read` | 2048 + 1024 + 3x32 | 12,672 | B3, grouped $D_S$ |
| `bwd_wy_prep` | 2048 + 1024 + 512 + 4x32 | 14,848 | B0 and B4, two transpose solves |
| `bwd_state_scan` | 2048 + 2x256 + 4x32 | 10,752 | B5, reverse tiled scan |
| `bwd_dsout_terms` | 2048 + 512 + 256 + 4x32 | 11,776 | B6 prepares $\bar R,\bar E$, B8b applies the exit sweep |
| `bwd_sin_z` | 2048 + 512 + 256 + 4x32 | 11,776 | B7, $\bar X$ and first beta term |
| `bwd_l_terms` | 2048 + 1056 + 512 + 4x32 | 14,976 | B8a prepares $\bar L$, B8b differentiates both endpoints |
| `bwd_alpha_dv` | 2x1024 + 256 + 6x32 | 9,984 | B2b and B8b replace the scalar decay derivative, B9 finishes value and beta |

### 5.2 Grid, buffers and synchronization

Keep `CubeDim::new_2d(32, 8)`, `tid = 32*ty + tx` and `grid_1d` for all rows. Write $J=BGN$ and $J_h=BHN$ for chunk jobs. A grid of $8BG$ scans $N$ chunks **inside** a workgroup, while $8J$ partitions keys within individual chunks. Retain the uniform out-of-grid `terminate!()` before barriers. Allocate full 32-row scratch tiles even for tails. Initialize invalid entries to zero, never load a nonexistent input, and keep every lane in barriers and reductions.

For $J$ jobs define `Gbuf,P,R,W,U0,U,DU,Z0,Y,Z,dR,dX` with trailing `[32,64]`, state buffers `Sin,DS,Fs` with `[64,64]`, `dL` with `[32,32]`, `dE` with `[64]` and I32 `meta` with `[96]`. Their prefix is `[B,G,N]`. For $J_h$ jobs use `cQ [B,H,N,32,64]` and `dA [B,H,N,32,32]`. Return final gradients in the original input layouts. `Gbuf` holds log prefixes or raw alpha according to `meta[32+d]`, a 32-bit mask with bit $i$ selecting direct products for the segment containing row $i$. Use the I32 word as a bit pattern with unsigned shifts from 0 to 31. Replicate the same decision across the rows of each segment. `meta[0..32]` holds $s_i$. Recover reset at zero from $s_0>0$ and elsewhere from a segment increment.

Each term in the words column is one shared slice or a stated subdivision of a single reused slice. Metadata uses I32, including the 40-word subset for eight keys. Other slices use FP32. Count `sync_cube()` calls dynamically for the fixed padded schedule. In the sync column $u=0$ on a supported plane path and $u=7$ on the portable path, the exact number of barriers in one `reduce_wave32` fallback. One reduction call is concurrent across the eight rows. Scan counts are per chunk. Register ranges are **estimates** of live 32-bit values per lane, including working indices, before compiler allocation or spilling.

| Stage | Grid | Tensor bindings | Shared words by purpose | Bytes | Sync | Estimated registers |
|---|---:|---:|---|---:|---:|---:|
| F0 / B0 | $J$ | 7 | alpha 2048 + seg 32 | 8,320 | 1 | 12-24 |
| F1 | $J$ | 8 | work 2048 + triangle 1024 + meta 96 + beta 32 | 12,800 | 14 | 20-36 |
| F2 | $8BG$ | 6 | W/R 2048 + U 256 + reduce 256 + E 64 | 10,496 | $4+32u$ | 16-28 |
| F3 | $J_h$ | 8 | work 2048 + A 1024 + state tile 512 + meta 96 | 14,720 | 27 | 24-44 |
| B1 | $J_h$ | 5 | dO 2048 + tile 512 | 10,240 | 25 | 20-36 |
| B2a | $J$ | 6 | work 2048 + A 1024 + meta 96 | 12,672 | $1+10m$ | 24-44 |
| B2b | $8J$ | 10 | K/Gbuf/alpha 3x256 + seg/mode 40 + dA 1024 + reduce 256 | 8,352 | $2m-1+64mu$ | 24-44 |
| B3 | $2J$ | 4 | Q0 2048 + dO half 1024 | 12,288 | $2m$ | 16-32 |
| B4 | $J$ | 7 | work 2048 + triangle 1024 + meta 96 + beta 32 | 12,800 | 14 | 20-36 |
| B5 | $8BG$ | 8 | Y/betaX 2048 + Z 256 + reduce 256 + E 64 + beta 32 | 10,624 | $4+32u$ | 16-32 |
| B6 | $J$ | 5 | U 2048 + Fs tile 512 | 10,240 | 17 | 20-36 |
| B7 | $J$ | 7 | Z 2048 + state tile 512 + reduce 256 + beta 32 | 11,392 | $17+4u$ | 20-36 |
| B8a | $J$ | 8 | work 2048 + meta 96 + beta 32 + reduce 256 | 9,728 | $17+4u$ | 20-40 |
| B8b | $8J$ | 10 | K/Gbuf/alpha/dR 4x256 + seg/mode 40 + dL 1024 + reduce 256 | 9,376 | $1+64u$ | 24-48 |
| B9 | $J$ | 5 | beta 32 + reduce 256 | 1,152 | $1+4u$ | 12-24 |

The peak explicit payload is **14,720 bytes (14.375 KiB)**, with 1,664 bytes remaining under 16 KiB. No new physical allocation is implied by two names for one phase-reused slice. Verify the generated workgroup allocation, compiler temporaries and register spills before attributing occupancy. The 256 units correspond to eight Wave32 or four Wave64 waves. Keep `supports_plane_reduce32` and `reduce_wave32`. Use `plane_sum` only for 32, and XOR masks 16, 8, 4, 2, 1 for the two independent 32-lane halves at 64. Use the LDS tree if plane operations or the required lane mapping are unavailable. A full-wave sum on Wave64 would mix independent rows.

### 5.3 Reproducible phase schedule

The binding list below specifies tensor arguments in proposed launch order. Scalar shape arguments are omitted. `+` on a destination means the same read-write binding carries the previous partial gradient. The two scans use per-lane state registers and never read their own saved outputs.

```text
F0/B0  alpha K doc                          -> Gbuf P R meta
F1     K Gbuf meta P beta V                 -> W U0
F2     W U0 R P                             -> Sin U
F3     Q K Gbuf meta P Sin U                -> O
B1     dO U Sin                             -> cQ dA
B2a    Q K Gbuf meta dO                     -> DU
B2b    Q K Gbuf meta alpha cQ dA            -> dQ dK dAlpha
B3     Q P dO                               -> DS
B4     K Gbuf meta beta DU R                -> Z0 Y
B5     Y Z0 K P beta DS                     -> Fs Z
B6     U Fs Sin                             -> dR dE
B7     Z Sin K P beta                       -> dX dBeta
B8a    Z U K Gbuf meta beta                 -> dL +dBeta
B8b    K Gbuf meta alpha dX dL dR dE        -> +dK +dAlpha
B9     V Z beta                             -> dV +dBeta
```

The following phases specify the proposed barrier ledger. Global producer/consumer edges use ordered dispatches on the same client stream as the raw extension. There are no host readbacks between kernels.

* **F0 / B0.** Stage alpha with eight elements per lane. One lane reads the document sequence once including the predecessor when present, publishes segment numbers to LDS and global metadata, then all lanes synchronize. Owners `tid < 64` each inspect one column, choose a mode independently per segment and write one mode word, `Gbuf`, $P$ and $R$. A first pass can OR the row bits of a marked segment into a private word and a second pass can emit prefixes. Use the same-segment test before interpreting either operand. For $R$, zero all rows preceding the final segment. A single mode for the whole column would let a pre-BOS perturbation change post-BOS rounding. Each owner may reuse its own alpha column after the mode decision. No other owner reads that column. Read K once for $R$. Repeat identically at B0, releasing forward-only metadata after F3.
* **Shared pair calculation.** One lane owns $(i,j)=(ty+8a,tx)$ for $a=0,1,2,3$. Stage four successive 16-key panels. Each panel holds `32x16` left rows, right rows and `Gbuf`, at most 1,536 words in `work`. For a key/key contraction stage K once and use it twice. Apply $\Gamma_{ijd}$ **inside** the channel dot. Keep four FP32 sums. Use one publish and one reuse barrier per panel. The existing `col*32 + (row ^ col)` swizzle can be applied consistently to panel writes and reads. It changes no sizes.
* **F1 / B4.** One metadata and beta barrier, eight panel barriers, then publish $\beta_iL_{ij}$ and the first RHS together. Reuse `work` as one `32x64` RHS. As in the current kernel, `ty < 2` assigns one lane per column to the serial triangular substitution. Synchronize after solving, after the cooperative first store, after loading the second RHS and after solving it. Total $1+8+1+4=14$. F1 reloads K and reads P for $\mathcal B X$, then V for $\mathcal B V$. B4 reads $R,D_U$ for $Y,Z_0$. Both solutions are padded with zero.
* **F2 / B5.** Tile $f=8\,tile+ty$ in value rows. A lane owns key columns `tx` and `tx+32`, carrying two state registers across chunks. Save $S^-$ or $F_s$, load $W$ or $Y$, then synchronize. Do 32 uniform row reductions, with lane zero writing $U_0-W(S^-)^\top$ or $Z_0+YF_s^\top$ to the 256-word tile. Synchronize, store that tile and reuse the large slice for $R$ or $\mathcal B X$. Synchronize, update the two registers and synchronize again. F2 reads $E$ from the last valid row of P. B5 obtains $E$ from the same loads that build $\mathcal B X$ and adds the appropriate slice of $D_S$. Select literal zero on disconnected carry paths. Propagate backward in descending chunk order.
* **F3.** Publish metadata, spend eight barriers on the pair calculation, then publish $A_h$ and a reloaded $Q_h^0$ together. Stream $S^-$ in eight 512-word panels with two barriers each, accumulating eight outputs per lane. Replace `work` with U, synchronize and add $A_hU$. Total $1+8+1+16+1=27$.
* **B1.** Stage $J_h^o$ once. Form the unmasked products `dA` and `cQ` by streaming four U and eight $S^-$ panels of 512 words each. One initial barrier plus 24 panel barriers. B2b applies the validity, segment and causal masks to `dA` before use.
* **B2a.** One metadata barrier. Visit heads in ascending order, reconstruct $A_h$ using eight panel barriers, publish it with the staged $J_h^o$, accumulate eight entries of $D_U$ per lane and synchronize before reuse. Store once after all heads.
* **B2b / B8b.** A workgroup owns eight keys $d=8\,tile+ty$, with `tx` selecting target $i$. Stage the `32x8` columns and a full scalar coefficient matrix. Publish everything together. B2b loops over heads with a reuse and publication barrier for each replacement of `dA`. B8b uses `dL` once. Each row executes the section 3.3 sweep for **all 32** source positions, contributing zeros for invalid lanes and $j>i$. Reduce source-key and alpha contributions separately across the 32 targets at each $j$. Lane `tx == j` retains the sums for that source. In B8b the target $i=e$ alone runs a second accumulator for the exit terms, adding its two contributions before the same reductions. Add $\bar X$ through the predictor sweep's initial `left`. B2b writes final $\bar Q$ and initializes $\bar K,\bar\alpha$. B8b reads and updates its own disjoint entries, adding the predictor's final `left` to the key gradient. Force reset gradients to positive zero on store.
* **B3.** Split 64 value rows into two 32-row halves. Load $Q_h^0$ and the corresponding $J_h^o$ half per head. Publish, accumulate eight entries of $D_S$ per lane, then synchronize. Each half owns its output.
* **B6 / B7.** Stage U or Z and synchronize. Stream eight `8x64` panels of $F_s$ or $S^-$, with publish and reuse barriers. B6 computes $\bar R$ and assigns 64 owners to accumulate $\bar E$ from the same staged $F_s$ and separate $S^-$ reads. B7 writes $\bar X$ and starts $\bar\beta$ with the negative incoming prediction term, using four 32-lane reductions for the 32 rows.
* **B8a.** Publish metadata and beta. Keep the four $L_{ij}$ results per lane from the eight panel barriers in registers. Reuse `work` for four pairs of `32x16` Z/U panels with eight more barriers. Form the strict $\bar L$ and update beta from the unscaled $ZU^\top$ and $L$ using four reductions.
* **B9.** Publish beta once. Read Z and V, write $\bar V$ and add the last $\langle Z_i,V_i\rangle$ term with four reductions.

**Zero FP32 atomics.** Each query element has one B2b owner. The two scans own disjoint value rows. B2a and B3 loop over the group's heads internally. B2b and B8b each assign exactly one lane to the same $(b,t,g,d)$ in separate ordered launches. B7, B8a and B9 use one writer per beta slot in sequence. Treat read-modify-write tensors as one mutable binding each, without parallel aliases. There is no cross-workgroup accumulation within a launch. This proof covers the custom five-input operation, independently of how Burn implements unrelated model gradients.

### 5.4 Logical memory traffic

The unit is **bytes per valid token per KV group per recurrent layer call** for a full 32-token chunk. Count each scheduled global scalar load and store, including repeated workgroup loads and read-modify-write traffic. Exclude LDS, code, descriptors, allocator and cache effects, projection GEMMs, optimizer, any `into_contiguous` copies and compiler spills. This is an analytical access ledger. It cannot be used as a measured bandwidth result.

Let $F_b=256$ for one `[32,64]` FP32 tile divided by 32 tokens, $S_b=512$ for `[64,64]`, $L_b=128$ for `[32,32]`, $M_b=12$ for 96 I32 metadata entries. A scalar row vector costs 4 and one `[64]` vector costs 8. The eight column jobs together load $8(32+8)4/32=40$ metadata bytes. Let $d_b=4+4/32$ for the document stream including one predecessor outside the chunk. The first chunk uses $d_b=4$. The numerical columns below include a predecessor.

| Stage | Logical bytes | Arena $m=2$ | Flagship $m=3$ |
|---|---|---:|---:|
| F0 | $5F_b+M_b+d_b$ | 1,296.125 | 1,296.125 |
| F1 | $7F_b+M_b+4$ | 1,808 | 1,808 |
| F2 | $18F_b+S_b+64$ | 5,184 | 5,184 |
| F3 | $m(7F_b+S_b+M_b)$ | 4,632 | 6,948 |
| **Forward** | Sum F0-F3 | **12,920.125** | **15,236.125** |
| B0 | Same as F0 | 1,296.125 | 1,296.125 |
| B1 | $m(3F_b+S_b+L_b)$ | 2,816 | 4,224 |
| B2a | $4mF_b+M_b+F_b$ | 2,316 | 3,340 |
| B2b | $5F_b+40+m(8L_b+3F_b)$ | 4,904 | 6,696 |
| B3 | $5mF_b+S_b$ | 3,072 | 4,352 |
| B4 | $6F_b+M_b+4$ | 1,552 | 1,552 |
| B5 | $26F_b+2S_b+32$ | 7,712 | 7,712 |
| B6 | $2F_b+2S_b+8$ | 1,544 | 1,544 |
| B7 | $4F_b+S_b+8$ | 1,544 | 1,544 |
| B8a | $4F_b+M_b+12+L_b$ | 1,176 | 1,176 |
| B8b | $9F_b+8L_b+48$ | 3,376 | 3,376 |
| B9 | $3F_b+12$ | 780 | 780 |
| **Backward** | Sum B0-B9 | **32,088.125** | **37,592.125** |
| **Combined** | Per group | **45,008.25** | **52,828.25** |

For example, F2 reads W and R eight times each, reads $U_0$ once, writes U and $S^-$ once and reads E eight times. B5 reads Y, K and P eight times each plus the eight beta loads, reads $Z_0,D_S$ and writes $Z,F_s$. B2b rereads the head coefficient matrix for all eight channel tiles. The marked path loops exclusively over staged columns. At $T=4096$, multiply a combined table entry by 4096 and subtract 8 bytes per group for the two absent predecessor reads. This gives 184,353,784 bytes per Arena group or 216,384,504 per Flagship group for one forward and backward pair. For a partial chunk multiply a full-chunk entry by 32 to bound chunk bytes before dividing by the valid length.

The operator still saves $4(4096+2048)=24,576$ bytes per group and chunk for `Sin,U`, or 768 bytes per token on full chunks, in addition to parent checkpoints. Alpha alone grows by $4(64-1)=252$ bytes per token and group, and its gradient grows equally. F0's three panels and metadata require $3(8192)+384=24,960$ transient bytes per group and chunk. B1's two per-head panels add $8192+4096=12,288$ bytes per head and chunk. Recycle after the last ordered consumer. These are training costs, separate from the decode cache.

**Optimization order.** First compare B5 repeated loads, B2b/B8b reductions, direct-product fallback frequency, and exponent cost in the four pair contractions against the scalar profile. Then try reusing panel data or staging $\mathcal B X$ once where bandwidth dominates. A secondary split into smaller time panels may reduce exponential work but requires a fresh parity and byte ledger. The extra dispatches and slow columns may erase a BPB gain at equal time. No speedup is assumed.

## 6. Burn integration and decode

### 6.1 Preserve the existing public API

The following are the current type signatures in [kernels_deltanet.rs, lines 3448-3621](../../src/kernels_deltanet.rs), with `BT` the imported alias of `burn::tensor::Tensor`. The signatures are shown without bodies.

```rust
pub fn gated_deltanet_recurrent_step(
    state: BT<4>, q: BT<3>, k: BT<3>, v: BT<3>, alpha: BT<2>, beta: BT<2>,
) -> (BT<3>, BT<4>)

pub fn gated_deltanet_step_ref(
    q: BT<4>, k: BT<4>, v: BT<4>, alpha: BT<3>, beta: BT<3>, doc_id: &BT<1, Int>,
) -> BT<4>

pub fn gated_deltanet_bshd_cube(
    q: BT<4>, k: BT<4>, v: BT<4>, alpha: BT<3>, beta: BT<3>,
    doc_id: &BT<1, Int>, amp: AmpPrecision,
) -> BT<4>
```

Propose parallel `kda_recurrent_step`, `kda_step_ref` and `kda_bshd_cube` names with exactly the same ordering and returns, changing **only alpha** to `BT<3>` in the step and `BT<4>` in the sequence interfaces. Rust cannot pass a four-dimensional gate to the current `gated_deltanet_step_ref`. Mirror its sequential Burn graph in `kda_step_ref`. Slice `[B,1,G,p]` to `[B,G,p]`, expand the document mask to `[B,G,p]` for alpha and `[B,G,p,p]` for state, use `mask_fill` on both and retain graph connectivity even for the first row. Keep grouping and concatenation. Flex, unsupported devices and widths other than 64 use this path. The current `mini` preset has $64/2=32$ channels per head. Parameter creation must use `cfg.head()`, with the fixed 64 confined to the fast path.

The existing [backend extension and dispatch](../../src/kernels_deltanet.rs) support the following static compatibility plan.

| Existing contract | Required KDA change |
|---|---|
| `#[backend_extension(Cube, Fusion, Autodiff)]` on `KoraDeltaNetExt`, `#[fusion(dtype = q, shape = q)]` | Add a sibling operation following this macro pattern. Use the same five `FloatTensor<Self>` arguments in order Q, K, V, alpha, beta followed by `IntTensor<Self>` for documents. Output still matches Q. |
| `#[backend_extension(Cube, Fusion)]` on `KoraDeltaNetRawExt` | Mirror `deltanet_bshd_fwd_raw(q,k,v,alpha,beta,doc_id)` returning `(out,s_in,u)` and `deltanet_bshd_bwd(do_,q,k,v,alpha,beta,s_in,u,doc_id)` returning `(dq,dk,dv,d_alpha,d_beta)`. Backend float primitives are rank-erased. |
| `deltanet_fwd_raw_meta`, `deltanet_bwd_meta` | Reuse the metadata logic. Forward returns Q's spec plus `[B,G,N,64,64]` and `[B,G,N,32,64]` in Q's dtype. Backward clones the five input specs, including the new alpha shape. |
| `impl<B: KoraDeltaNetRawExt> Backward<B, 5> for DeltaNetGrad` | Give the sibling rule its matching raw trait and keep `type State = ([NodeId; 5], FloatTensor<B>, FloatTensor<B>, IntTensor<B>)`. Save the five parent IDs, `s_in`, U and document IDs. Recompute B0. |
| `Autodiff<B,C>` with `C: CheckpointStrategy` | Preserve `prepare::<C>`, `compute_bound()`, `stateful()`, both `OpsKind` branches, `retrieve_node_output` and ordered registration for present parents. Documents are nondifferentiable. The external gate graph supplies parameter gradients. |
| `CubeBackend` raw launches | Keep `into_contiguous`, all FP32/I32 checks, positive dimensions and `H % G == 0`. Change both raw alpha checks to `dims::<4>()` and allocate `d_alpha` as `[B,T,G,64]`. Preserve dtype checks for saved tensors and `do_`. |

Retain `supports_deltanet_cube`, including at least 10 bindings, 16,384 shared bytes, 256 units, dimensions of at least `(32,8)` and an X grid count limit of at least 65,535. Use checked multiplication for **every** shape and job count before `launch_unchecked`. In particular check $BHN\cdot2048$ for `cQ` and $BHN\cdot1024$ for `dA` in addition to the current $BGN\cdot4096$ and $BTH\cdot64$ checks. Guard padded counts, byte ranges, flattened grid IDs and Y limits. A narrow, short sequence can have much more padded scratch than unpadded input. These are source-level API checks. Compiler and runtime qualification remain outstanding.

### 6.2 Batch-one prefill and continuation

[`LayerKvState::attention_deltanet`](../../src/kv_cache.rs) takes `&mut self`, `attn: &KoraAttention`, `z: Tensor<3>`, `layout: &DocumentLayout`, `anchors: &[Tensor<4>]`, `route: Option<&DepthRoute>` and `amp: AmpPrecision`. Its return remains `(Tensor<3>, Tensor<4>)`. Use the same gate builder as training, preserving the existing BHSD anchor publication, output gate and projection. The proposed recurrent step changes the broadcast in [the present helper](../../src/kernels_deltanet.rs). Here `b` is batch size and `hd` is the actual head width.

```rust
let s_prev = state * alpha.reshape([b, g, 1, hd]);
let k_col = k.clone().unsqueeze_dim::<4>(3);
let pred_v = s_prev.clone().matmul(k_col).squeeze_dim::<3>(3);
let u_t = (v - pred_v) * beta.unsqueeze_dim::<3>(2);
let next_state = s_prev + u_t.unsqueeze_dim::<4>(3).matmul(k.unsqueeze_dim::<4>(2));
let q_t = q.reshape([b, g, groups, hd]).swap_dims(2, 3);
let out = next_state.clone().matmul(q_t).swap_dims(2, 3).reshape([b, h, hd]);
```

* For `t == 1` the reset condition remains `layout.rel_cpu[0] == 0`. Take the detached state or allocate zeros. On reset discard it and use zero state and zero `[1,G,p]` alpha. Otherwise squeeze gate axis 1 with `squeeze_dim::<3>(1)`. Beta remains `[1,G]`.
* For `t > 1` take the prior state **once**. At each position reset on relative position zero or an adjacent `docs_cpu` change. Slice alpha with `narrow(1, pos, 1).squeeze_dim::<3>(1)`. A nonzero relative position at the start of a cached suffix must keep its predecessor. Run the same step, collect outputs and detach only the state saved back into `self.delta_state`.
* Preserve `LayerKvState::clear`, `clear_document`, full reset and separate `loop_layers` per extra pass. Leave `k_rot` and `v_mixed` empty for the recurrent mixer. Invalidate reuse on model, weight, loads, precision or gate-mode changes. Recomputing a new prompt window must follow the existing replay policy.

| FP32 persistent recurrent state, batch one | Arena | Flagship |
|---|---:|---:|
| One instance, $4Gp^2$ bytes | 32,768 | 65,536 |
| One pass, $n$ instances | 294,912 | 655,360 |
| Loop2, $9+4$ or $10+6$ instances | 425,984 | 1,048,576 |
| Extra KV bytes over the same scalar schedule | **0** | **0** |

The loop ranges in [model.rs](../../src/model.rs) and [kv_cache.rs](../../src/kv_cache.rs) are `[3,9)` and `[3,11)`. Shared weights do not imply shared state. Only `[1,G,64,64]` persists per instance. Gate activations, prefixes and solves never enter the cache. Global GQA and other histories retain their existing costs. O(1) describes recurrent memory in sequence length.

## 7. Configuration, KBIN and KORA2

**Proposed interface.** Add `--deltanet-kda` as an opt-in modifier of `--hybrid-deltanet`. Reject the modifier alone so a topology error cannot silently change GQA placement. Default it to linear rank 32. For the planned experiments accept an explicit `--deltanet-kda-projection rank32|rank64|full|block` only with the modifier. Keep a single projection choice in `KoraConfig` and validate it in every preset builder. With the modifier absent preserve the scalar constructor, RNG consumption, dispatch, optimizer names and ordering, serialization and arithmetic exactly. Bit-for-bit compatibility is a release condition on the same backend and build settings. Tiling a scalar into KDA is only a numerical equivalence check.

* Wire [main.rs](../../src/main.rs) `preset_config`, `load_engine_from_flags`, `parse_train_args`, four-domain evaluation, diagnostics and the other hybrid parsers, plus [generate.rs](../../src/generate.rs) and [train.rs](../../src/train.rs) `TrainArgs`, `build_config`, recorded config and resume. Use `run_eval_4domain_with_config` with the complete configuration. The convenience `run_eval_4domain_with_flags` currently sets hybrid and loop off.
* Add optional KDA modules only on recurrent layers. Replace **all** checks of `delta_alpha.is_some()` used to select a mixer in both full-forward routes, the cache and checkpoint detection with an explicit mode-aware predicate. Never leave a dormant scalar projection in the KDA census. Register the new matrices in the same `GradBucket::TrunkAdam` as the scalar gates. In [optim_kora.rs](../../src/optim_kora.rs) mirror matrix AdamW at multiplier 1 and weight decay 0.03, and bias control at multiplier 4 and decay 0. For the block variant use matrix policy for $w,s$ and control policy for bias. Visit each parameter once for optimization, averages, gradients and snapshots.
* For resume keep the old serialized manifest unchanged when disabled. In KDA mode add exactly one required string field `deltanet_kda_projection` to the current 30-field manifest and require a matching complete 31-field schema. Update the whitelist, field-count and legacy branches together. Reject an absent field for KDA even for legacy flat manifests. Reject a KDA field on a scalar run. Future nonlinear bottlenecks need their own versioned selector.

### 7.1 Exact key namespace

[`load_pytorch_weights_strict`](../../src/kbin.rs) and [`visit_pytorch_weights`](../../src/kbin.rs) use `p = format!("layers.{i}")`. The KBIN prefix is **`weight:layers.{i}.`** with no `attn.` component. Burn `AmpLinear` stores `[in,out]`. The KBIN0001 F32 payload uses `[out,in]` via `push_linear` and `load_linear`. One-dimensional biases use `push_f32` and `load_param_1d`. All names below are literal suffixes. Only the first three already exist.

| Suffix | KBIN shape | Condition |
|---|---|---|
| `delta_alpha.weight` | `[G,D]` | Scalar only |
| `delta_alpha_bias` | `[G]` | Scalar only |
| `delta_beta.weight` | `[G,D]` | All recurrent modes |
| `delta_kda_down.weight` | `[r,D]` | Rank 32 or 64 |
| `delta_kda_up.weight` | `[F,r]` | Rank 32 or 64 |
| `delta_kda_full.weight` | `[F,D]` | Full |
| `delta_kda_block.weight` | `[F,D/p-1]` | Block, direct `Param<Tensor<2>>` in this shape |
| `delta_kda_shared` | `[G]` | Block |
| `delta_kda_bias` | `[F]` | All channel modes |

For example, Arena layer 0 in rank-32 mode carries `weight:layers.0.delta_kda_down.weight` of shape `[32,256]` and `weight:layers.0.delta_kda_up.weight` of shape `[128,32]`. Bias flattening follows group then key. Use `push_f32` and `load_param_2d` directly for the block parameter. Keep strict shape validation and `replace_param` to preserve IDs. Update `pytorch_weight_shapes` through the common visitor. Before replacing anything compare the exact set of gate keys per layer, including an empty set on global layers. Today's explicit check recognizes only `.delta_alpha.weight` and the expected-key loop alone does not exclude arbitrary extra gate tensors. Reject mixed families, missing factors, wrong ranks, wrong payloads, global-layer gates and model-mode mismatches. Leave the existing optional EMA handling untouched.

**Conversion is distinct from resume.** For an explicit scalar-to-full warm start, repeat each scalar weight row and bias over its 64 coordinates. For a linear rank $r\ge G$, place the $G$ scalar rows in the first $G$ down rows and use one-hot up rows selecting the corresponding group, then repeat the biases. Extra down rows may be independently initialized with zero up coefficients to avoid permanently dead rank capacity. Copy beta exactly. Do not apply the new prior in this conversion. The block design cannot represent every dense scalar map. Start a new optimizer history for changed shapes, require parity within tolerance and never silently convert a legacy load.

### 7.2 Export boundary

[`export_kora2`](../../src/kora2_export.rs) writes KORA2 version 2, validates Full topology and rejects `cfg.vstack || model.vstack`. Its tensor planner has no DeltaNet gate inventory. Both v4 presets set `vstack=true`. [The training export guard](../../src/train.rs) and the [v2 inspector](../../src/tools.rs) do not establish channel-gate support.

1. For the first implementation use KBIN. Fail a KDA export before v2 planning or publication, including a non-vstack custom configuration. Never label this model `kora-v2.7plus-relu2` or omit its gates to satisfy a legacy reader.
2. A proposed **KORA2 version 3** would retain 64-byte alignment, tensor checksums, image integrity checks and the `layers.{i}.` names above without `weight:`. Require a distinct architecture ID, ordered mixer indices, $D,H,G,p$, value-by-key state layout, decay axis and placement, beta transform, projection kind, rank, activation, bias order, output gate, value routing, v4 widths and loop schedule. Include the complete vstack and loop tensor inventories. Start gates in FP32 even for quantized trunk modes.
3. Land a matching exporter, inspector and native reader together. Reject unknown versions, tensor sets and semantics. Require KBIN-to-image agreement on multi-BOS prefill, continuation and reset before enabling this route. Keep existing v2 files and ordinary scalar execution unaffected.

## 8. Qualification and a two-seed Arena decision

The decision criteria below are **proposed thresholds**. Use the [Arena playbook](12_arena25m_v31_v40_experiment_playbook.md) and [benchmark protocol](../../BENCHMARK_PROTOCOL.md). No experiment is authorized by this paper.

### 8.1 Correctness and cost before a long run

1. **CPU algebra.** Compare sequential Flex autodiff, the section 3 recurrent VJP, chunked FP32 and small FP64 directional differences for all five inputs. Include nonuniform alpha on a single key coordinate, a non-axis-aligned key, unequal query heads sharing a group, zero keys, repeated keys, beta at 0, 0.5, 1, 1.99 and 2, alpha at 0, tiny positive, just below and above 0.5, and 1. At a boundary use the polynomial reference or a one-sided derivative. A scalar-broadcast control must agree with the scalar derivative **after summing channel gradients**.
2. **Boundaries.** Cover lengths 1, 2, 31, 32, 33, 63, 64, 65, 137, 192, 512 and 4096. Reuse the current `verify_deltanet_cube_parity` fixtures and add rows with BOS at 0, 1, 31, 32, 33, 63, 64 and the last valid position, adjacent resets, every-token resets, a long unbroken document and distinct layouts across batch rows. Force an earlier segment across the 0.5 mode threshold while keeping the suffix fixed. Demand exact zero reset-alpha gradients, exact `0.0` cross-document differences in the suffix and zero prefix gradients on suffix-only loss. Check the last partial chunk with a nonzero exit-state adjoint in an isolated chunk fixture.
3. **Integration.** Match `KoraModel::census` to `expected_full_counts`, check the optimizer role of each parameter, KBIN round trip, missing/extra key rejection, a resumed optimizer update and baseline identity with the flag absent. Compare full forward, prefill, tokenwise continuation, partial replay, cache clearing and Loop2. Check both anchor layouts. Verify that only `delta_state` is populated for recurrent attention and its shape and allocation count match section 6.
4. **Future device qualification.** After separate approval, compare the Cube forward and all five gradients to Flex. Retain the current [`check_close`](../../src/kernels_deltanet.rs) finite check and elementwise rule $|x-y|\le a+r|y|$ with $a=r=5\cdot10^{-5}$ for outputs and $2\cdot10^{-4}$ for gradients on the corresponding parity fixtures. Target maximum absolute error below $10^{-5}$ on small FP32 fixtures. Report max and RMS error by length and by gate regime. Investigate any miss before proceeding, including cancellation in the two solves. Verify generated LDS, both subgroup widths where supported and the portable reduction path.
5. **Optimize first.** Profile a short synchronized forward, backward, first optimizer allocation, steady update, validation and batch-one prefill/decode. Record phase times, effective valid targets/s, peak bytes, marked-column fraction, spills, actual subgroup width, precision and retries. Fix the dominant cost, recheck parity and freeze the build and microbatch before any quality run. On the local GPU inspect active processes with `Get-CimInstance Win32_Process` before a run. Use one process and one explicitly approved arm at a time. Report it and obtain fresh approval before the next arm.

### 8.2 Prespecified comparisons

Hold `arena25m-v4`, Full, `--hybrid-deltanet --loop-passes 2`, top-2 routing, tokenizer, unique packed 1 GiB corpus, optimizer, loss scaling, activation checkpointing, precision, held-out mode and all other features fixed. Begin qualification with the playbook's `batch 4 x accum 8 x seq 1024`, or 32,768 nominal positions per full update. If memory requires a change, requalify both arms at identical geometry. Freeze the data cursor and valid-target horizon separately per seed. The playbook's 8,045 steps belong to its own pinned packing. Do not copy that horizon to a new seed without recounting.

| Priority | Candidate and reference | Decision it isolates |
|---|---|---|
| 0 | Scalar Hybrid-Loop and a broadcast-scalar KDA implementation check | Is the new path correct, and what is its execution tax? |
| 1 | Linear rank 32 vs scalar Hybrid-Loop | Does channel retention improve quality at affordable cost? |
| 2 | Block control vs scalar at equal stored and active counts | Does the benefit survive exact parameter matching? |
| 3 | Rank 32 with the old group prior, then rank 64 or full only if justified | How much does the prior matter, and is gate capacity limiting? |

Screen on **4829**. Freeze one finalist and its gates before pairing it with a fresh control on **9059**. Run both paired seeds for any claim about the exact-budget variant. Use identical initial tensors on common modules, even if constructing extra factors changes random draws. Pin the packed examples and order, hashes, optimizer schedule in valid targets and evaluation set. Record any unpaired randomness. Treat additional variants as exploratory until separately confirmed.

Use the actual [`MIX_WEIGHTS`](../../src/eval.rs) and per-domain byte denominators. Report raw final Mix $=0.45\,\mathrm{EN}+0.30\,\mathrm{Cosmo}+0.25\,\mathrm{Code}$, OOD Wiki separately, base-only BPB, copy gain, longest-document slice, worst domain and identically selected Tri-SWA results separately. Record paired document-level losses and bytes. Bootstrap paired documents within domains, recompute domain ratios and Mix, then average the two seed effects with equal weight. Report the 95% interval conditional on those seeds and both individual effects. Two seeds alone cannot establish a population-level seed interval.

For each seed predeclare a common valid-target budget $N_*$ and wall budget $t_*$ supported by both arms from short profiles. At $N_*$ compare raw checkpoints with identical valid targets. At $t_*$ compare the last completed update at or before that time, saving both checkpoints at the deadline and reporting the actual time gap. Continue each arm to its token endpoint if needed. No extrapolation from final BPB or throughput. Time the same synchronized training interval including data, optimizer, retries and scheduled saves, with equal evaluation policy and warmup. Also report full-run elapsed time including startup. If a candidate cannot reach a planned comparison, mark it unavailable.

Let $\Delta_N,\Delta_t$ be candidate minus control Mix at equal targets and time, and $\rho$ be candidate/control effective valid targets per second. Lower BPB is better. Apply the following rules in order.

| Outcome | Prespecified rule |
|---|---|
| **KILL** | Any cross-document leak, wrong state orientation, nonfinite value, unresolved gradient or resume failure, or additional persistent recurrent KV bytes kills that implementation. After optimization reject a variant if mean $\Delta_N\ge0$, mean $\Delta_t>0$, either mean Code or Wiki regression exceeds 0.002 BPB, or median $\rho<0.90$. |
| **PROMOTE** | Both seeds have $\Delta_N<0$ and $\Delta_t\le0$, mean $\Delta_N\le-0.0010$ BPB with paired upper 95% bound below zero, mean $\Delta_t\le-0.0005$ BPB, each mean Code and Wiki regression at most 0.002 BPB, median $\rho\ge0.95$ and all engineering gates pass. |
| **HOLD** | Any remaining case, including a missing time checkpoint, a speed ratio in the undecided band, conflicting seeds, unresolved retries or an interval spanning zero. Record the bottleneck and decide whether another measurement is justified. |

Use the median of at least three separately approved paired sustained timing observations for a finalist, and require a gain above 5% before calling it a speed improvement. A quality promotion permits a small slowdown only with a measured equal-time win. A Flagship trial requires fresh profiling and its own control. The critical question is whether per-key forgetting earns back the added projection, pairwise decay and backward traffic within the same time budget.
