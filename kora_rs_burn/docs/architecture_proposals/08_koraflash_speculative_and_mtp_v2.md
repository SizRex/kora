# KoraFlash v2, native MTP-4 and copy-boosted speculative trees

**Kora v3.1 / v4.0 architecture proposal 08**

*Analytical design.* Existing measurements are attributed to their original fixtures. All other numerical scenarios are calculations under stated assumptions.

## Abstract

Kora already computes an alignment to earlier token positions while choosing each new token. Its deployed one-token draft ignores which occurrence the target may have copied. This paper proposes retaining that information for one more decision. Given the pending token, a drafter can advance several matching source positions, merge identical continuations and offer up to eight tokens for exact target verification. A second design trains four causal prediction depths from a shared projection of the trunk's five existing taps. A third chooses how much of the resulting prefix tree to evaluate using the cost of verification on each backend.

The central constraint is economic. A proposal that always agrees can still lose to an optimized single-row decoder. The relevant objective is **expected output tokens per unit of total time**, including the tied vocabulary projection, state maintenance, sampling and synchronization. We derive a closed-form tree policy under a specified rank law and piecewise-affine costs, give a counterexample to identifying width from top-one acceptance alone, and specify how to replace the law with calibrated prefix probabilities. The first recommended deployment is a parameter-free copy path with a target-only fallback. Native MTP should earn its pretraining budget independently through held-out target quality.

## 1. What the current system actually predicts

### 1.1 Coordinates and evidence

Use zero-based indices inside one live document. The target cache ends at $t$. The sampler has already selected $u=x_{t+1}$ from the target at $t$, but the trunk has yet to consume $u$. Call $u$ the **pending token**. A draft of length $D$ predicts $x_{t+2},\ldots,x_{t+D+1}$. A chain verifier consumes $D+1$ rows including $u$. If every proposal matches, the last verified row supplies a new pending token without another trunk call.

The diagram follows one cycle with three proposed inputs.

```text
already processed           pending     proposed inputs to the target
... x[t-1] x[t]                u        y1     y2     y3
            |                  |         |      |      |
            draws u            P1        P2     P3     P4
                               checks y1               supplies next pending if all match
```

Count output progress from one pending token to the next. The pending token and the bonus must never both be counted as extra progress. Away from finite output and context limits, $A$ accepted draft tokens yield $L=1+A$ positions of progress.

| Source of evidence | What it establishes |
|---|---|
| [Burn configuration](../../src/config.rs) and [trunk](../../src/model.rs) | Widths, anchor sites, pre-route reads and final backout |
| [Stage 2 definitions](../../src/posttrain.rs) and [training entry point](../../src/posttrain_cli.rs) | The two adapter graphs, gradient boundaries and selected loss |
| [DualCopyDoc](../../src/copy.rs), [cached inference](../../src/kv_cache.rs) and [generation](../../src/generate.rs) | Source indexing, Witness state, guarded distribution and Burn sampling |
| [Post-training writer](../../src/kora2_posttrain_export.rs) and [v27 loader](../../../kora_rs_v27/src/format.rs) | What an existing image can encode and what the reader accepts |
| [v27 Flash](../../../kora_rs_v27/src/flash.rs), [engine](../../../kora_rs_v27/src/engine.rs), [copy state](../../../kora_rs_v27/src/copy.rs) and [generation loop](../../../kora_rs_v27/src/generation.rs) | Actual execution order and verification semantics |

The production example uses `flagship_510m(Full, 4096)` without `vstack`. It has $d=768$, 14 layers, 12 query and four KV heads, head width $h=64$, KV width $g=4h=256$, $V=32{,}768$ output rows and $f=3{,}168$ for the dense and causal MTP blocks. Routed layers 2 through 13 use two of 24 experts plus a shared path. Counts are 510,419,501 stored and 160,064,045 active before adapters. The [v27 model inventory](../../../kora_rs_v27/README.md#kora-rs-v27) distinguishes the trained 103M pilot from this topology.

### 1.2 KoraFlash v1

Write $R_0(z)=z/\sqrt{\operatorname{mean}(z^2)+10^{-5}}$ and $R_\gamma(z)=\gamma\odot R_0(z)$. At layers $\ell\in\{0,3,6,9,12\}$, the trunk records the two-stream read **before** DepthRoute,

$$
a_i^\ell=R_0(0.6s_{0,i}^{\ell}+0.4s_{1,i}^{\ell}),\qquad
z_i=R_0(F\,\operatorname{sg}[a_i^0\Vert a_i^3\Vert a_i^6\Vert a_i^9\Vert a_i^{12}]).
$$

Here $\operatorname{sg}$ stops gradients and $F$ has serialized shape $[d,5d]$. The adapter maps $z_i$ through its own $W_{KV}$, applies learned headwise RMS normalization and document-relative split-half partial RoPE to keys, and retains values unrotated. Its last 256 committed rows form a separate history. At production width the FP32 ring occupies $256\cdot2g\cdot4=524{,}288$ bytes per stream.

At $s=t+1$ the island is $[R_0(\operatorname{sg}E_u)+e_0,\ R_0(m)+e_1]$. Both rows see the valid history strictly before $s$ and both island rows. The block uses pre-normalized GQA with normalized queries and keys, attention scale $h^{-1/2}$ and a residual feed-forward update

$$
X'=X+W_O\,\mathrm{GQA}(R_{\rm pre}(X)),\qquad
X''=X'+W_{\rm down}\big[\operatorname{ReLU}(W_{\rm up}R_{\rm post}(X'))\big]^2.
$$

The square is elementwise. Burn keeps the down projection after the square in FP32 to tolerate values outside the F16 range. Only row 1 produces logits, $\operatorname{sg}(E)R_{\rm final}(X''_1)$. No target activation at $s$ is available. The [native implementation](../../../kora_rs_v27/src/flash.rs) exploits the single layer by caching unrotated mask projections and omitting the known row's unused query and feed-forward output.

The nine slot vectors support only **one trained proposal** in this graph. Slots 2 through 8 never enter its forward pass. `hint_gate` and `survival` are stored, unused controls. The former starts at zero weights and bias $-2$. Their presence gives no evidence that either is calibrated.

### 1.3 Causal joint MTP and training objectives

The current `MtpHead` uses the previous final hidden state and the known token embedding. For a row $s$,

$$
b_s=U[R_{\rm hn}(\mathbf1_{\mathrm{rel}(s)>0}h_{s-1})\Vert R_{\rm en}(E_{x_s})],\qquad
q_s=\operatorname{softmax}(E R_{\rm final}(\mathrm{Block}_{f,\rm causal}(b_{\le s})_s)).
$$

The attention mask isolates documents. The shift is zero at a document start, and `mtp_ce_loss` masks that row as well as invalid labels. The head predicts $x_{s+1}$, one extra prediction beyond the previous trunk row. Unlike Flash, the joint forward graph permits gradients through its inputs. Both implementations use the same block *type* with independent parameters.

Let $B(w)$ count a block with feed-forward width $w$. Bias-free projections, two model-width gains and two head-width gains give

$$
\begin{aligned}
B(w)&=2d^2+2dg+2dw+2d+2h,\\
P_{\rm Flash}&=5d^2+10d+B(2d)+d+11+(d+17)=6{,}892{,}188,\\
P_{\rm joint}&=2d^2+B(f)+3d=7{,}622{,}528.
\end{aligned}
$$

The output table is tied in both cases. The generic `stage2_composite_loss` returns $\mathcal L_{\rm base}+0.30\mathcal L_{\rm draft}+0.02\mathcal L_{\rm KL}$ when the last term is supplied. In `run_train_koraflash` the target is frozen, that outer KL is absent, and the optional distillation weight $\delta$ operates **inside** the draft term,

$$
\mathcal L_{\rm draft}=\operatorname{mean}_{s\in\mathcal I}
\left[(1-\delta)(-\log q_s(x_{s+1}))+\delta\,D_{\rm KL}(\operatorname{sg}p_s\Vert q_s)\right].
$$

Eligible anchors have positive relative position and both input and label strictly above ID 5 and below the vocabulary bound. The teacher from `mixture_rows` already contains copy mass. Distillation communicates *which token* the teacher prefers. Repeated occurrences of that token collapse into a single probability, discarding the information needed to decide *which successor* to try. The CLI optimizes Flash separately. Exporting both heads does not create a cascade.

### 1.4 What survives the copy reduction

For a valid query $t$, let $\mathcal J_t$ contain causal, same-document source positions $j\le t$ with a valid predecessor, a non-BOS source token and no missing source ID. A BOS query disables copying. Each of the two width-32 specialists addresses **key $j-1$, token and value $j$**. With $I_1$ denoting a valid non-BOS match $x_t=x_{j-1}$, $I_2=I_1\mathbf1[x_{t-1}=x_{j-2}]$ when those predecessors exist, and $c_j=I_1\mathbf1[j-2\text{ exists}]$ on legal sources, the raw score and alignment are

$$
\begin{aligned}
S^m_{tj}&=\frac{\operatorname{clip}(\exp l_m,0.125,4)}{\sqrt{32}}\langle Q_t^m,K_{j-1}^m\rangle
+\beta_{1m} I_1+\beta_{2m} I_2\\
&\quad+r_{tm}\log(1+t-j)+b_{tm}\mathbf1[j=t],\\
P^{0,m}_{t}&=\operatorname{softmax}_{\mathcal J_t} S^m_t .
\end{aligned}
$$

$Q,K$ include learned head RMS gains. Recency and self terms use bounded controls. Witness compares the raw alignment of the preceding row at the preceding source against uniform mass. Write $n_{t-1}$ for its legal count. On the active document,

$$
\begin{aligned}
r^m_j&=c_j\, n_{t-1} P^{0,m}_{t-1,j-1},\\
\ell_m&=\operatorname{clip}\left(\log(1+\textstyle\sum_j r^m_j)-\log(1+\textstyle\sum_j c_j),-3,3\right),\\
A^m_t&=\operatorname{softmax}_{\mathcal J_t}
\left(S^m_{tj}+\mathrm{credit}_m c_j\min\{3,\log(1+r^m_j)-\log2\}\right)_{j}.
\end{aligned}
$$

The confirmation mask requires the second predecessor to exist. Its equality matters for $I_2$ only. The recurrent state is $P^0$, **before** credit. Write $\pi_t$ for the head-0 sigmoid mixture from the control and differences of peak score, log sharpness and lift. The pre-gate $g_t$ combines hidden state, both value contexts, blended peak, trust-weighted lifts and sharpness. Optional V5 terms also enter the mix and gate on supported Burn configurations. For base distribution $b_t=\operatorname{softmax}(Eh_t)$,

$$
\begin{aligned}
m_{tj}&=\pi_t A^0_{tj}+(1-\pi_t)A^1_{tj},\\
\lambda_t&=\mathbf1_{\mathcal J_t\ne\emptyset}\,
\sigma\left(g_t+w_{\rm conf}\frac{\operatorname{clip}(\log\max_v b_t(v),-12,0)+3}{3}\right),\\
p_t(v)&=(1-\lambda_t)b_t(v)+\lambda_t\sum_{j\in\mathcal J_t\,:\,x_j=v}m_{tj}.
\end{aligned}
$$

Take empty source sums as zero. ConfidenceGuard detaches the base peak feature in training. Inference disables pointer dropout. Burn's `CopyDocOutput.target_mass` is a label-specific scalar per row. It cannot provide a position or a continuation at inference. The opportunity is immediately before the scatter in `PointerKvState::mixture` or the final accumulation in v27 `CopyState::step`, where both corrected alignments still exist.

## 2. Acceptance and the price of an extra row

### 2.1 Two acceptance laws

Let $P$ denote the actual target draw law **after** the serving policy, including temperature, support restrictions, nucleus truncation and any other active filters. For greedy selection this law is a point mass under the backend's tie rule. The [v27 verification loop](../../../kora_rs_v27/src/engine.rs) takes the draft argmax $y$ and checks equality against the ordinary target draw. For a fixed prefix and a candidate set $C$ of distinct children chosen independently of that draw,

$$
\alpha_{\rm match}(y)=P(y),\qquad
\alpha_{\rm cover}(C)=\sum_{y\in C}P(y)\le\sum_{j=1}^{|C|}P_{(j)}.
$$

$P_{(j)}$ are sorted target probabilities. Thus a perfect one-token predictor of the mode can reach at most $\max P$ under sampling. If the drafter sees only features $Z$, its best average single-choice rate is $\mathbb E_Z[\max_y\mathbb E(P(y)\mid Z)]$. Multiple histories with the same $Z$ and different successors create an information ceiling even under greedy decoding. Adding a source index can split these histories. An independent random draw from $q$ would instead match with probability $\sum_y q(y)P(y)$.

The [speculative sampling algorithm of Leviathan, Kalman and Matias](https://proceedings.mlr.press/v202/leviathan23a.html) draws $y\sim q$ and accepts with $\min(1,P(y)/q(y))$. Its mean is $1-\operatorname{TV}(P,q)=\sum_y\min(P(y),q(y))$. On rejection it samples the normalized positive part of $P-q$. This preserves the distribution but generally changes seeded sequences. For $P=q=(0.5,0.5)$ the overlap is one and one deterministic proposal matches only half the draws. All designs below retain Kora's target-draw convention. They require no draft probability correction.

For a chain, let $\alpha_i$ be agreement conditional on reaching proposal $i$, including all previous matches. By the tail-sum identity,

$$
\bar A_D=\sum_{i=1}^{D}\prod_{j=1}^{i}\alpha_j,\qquad
R_D=\mathbb E[L]=1+\bar A_D,\qquad
R_D(\alpha)=\frac{1-\alpha^{D+1}}{1-\alpha}
$$

where the last equality assumes constant conditional agreement, with $R_D(1)=D+1$. The product formula requires no independence. A one-proposal v1 cycle has $R_1\le 2$. At EOS, a callback stop, a context limit or the last requested output, truncate progress to the usable positions. A long run of identical tokens is a useful ceiling control.

### 2.2 Latency model

For backend $H$ and a fixed prefix-length and request-load bucket, let $T_H$ be ordinary time per target step with sampling. Let $c_H(N)$ be the verifier time for $N$ rows, including the ordinary work of verification, with $c_H(1)=T_H$. Define $r_H(N)=c_H(N)/T_H$. Charge each incremental cost once. Write $d_H$ for normalized drafting and selection, $o_H$ for incremental synchronization, tree management and rollback, and $a_H$ for incremental history cost per committed row, all relative to $T_H$. For a stationary chain,

$$
S_H=\frac{R_D}{r_H(D+1)+d_H+o_H+a_H R_D},\qquad
\alpha_{\rm break,v1}=\frac{r_H(2)+d_H+o_H}{1-a_H}-1.
$$

The threshold assumes $a_H<1$ and fixed expected costs. v1 wins only above it. A threshold of one or more rules out a gain even with perfect proposals. Include a conditional cost in the expectation if work depends on rejection depth. In particular v27 computes two trunk and LM rows together but visits the second copy row only after a match. If $b_2$ is the normalized cost through the first draw and $b_+$ the extra accepted-row cost excluding history, then v1 wins when $\alpha(1-b_+-a_H)>b_2+d_H+o_H+a_H-1$. This avoids billing rejected rows for a second pointer scan.

Over a mixed workload, use $\sum L/\sum\mathrm{time}$ and compare with ordinary decoding of the same outputs. Prefix-dependent target time calls for summing the ordinary time of each displaced step. Averaging per-cycle speedups biases the result. For short requests add prefill and any history construction to both denominators as appropriate.

### 2.3 AVX-512 Q4_0 CPU

The [native CPU report](../../../kora_rs_v27/README.md#cpu-throughput) gives 4,248.1 tokens/s for the trained 103M pilot at B1 on six threads of a Ryzen 7 9800X3D, or **235.4 microseconds** per step. The 510M synthetic B1 result is 2,024.3 tokens/s, or **494.0 microseconds**. The first is a demanding latency reference. The second uses the intended geometry with synthetic routing. Neither measures a production Flash verifier.

The [pilot export topology](../../../kora_rs_v27/export_kora_v27.py) has $d=512$, 12 layers, four stride-three taps and input-only BOS 16384. v2 Flash requires five taps and BOS 0. A pilot experiment can use parameter-free copy proposals with a new verifier or an explicitly trained four-tap variant. Padding a fictitious fifth tap invalidates the comparison. Independent B16 throughput of 5,482.4 tokens/s implies $16(4248.1)/5482.4=12.40$ single-step times per batch. These lanes have independent caches. This ratio cannot stand in for shared-prefix verification.

At production width the optimized v1 proposal requires approximately

$$
M_{\rm propose}=2dg+5d^2+Vd=28{,}508{,}160,\qquad
M_{\rm append}=5d^2+2dg=3{,}342{,}336
$$

matrix multiply-accumulates (MACs) per attempt and per committed row, respectively. The former counts known-row KV, masked output, up/down and tied head. Attention adds roughly $2d(H_{\rm hist}+2)$ MACs for one query. Norms, RoPE, nonlinearities, lookup and reductions are extra. The head alone costs 25,165,824 MACs and reads 13.5 MiB of logical Q4_0 blocks for one complete scan. Tying saves parameters while leaving the second projection on the critical path. Measure weight reuse, dequantization, expert grouping, cache pressure and the serial pointer path separately.

For illustration, with $\alpha=0.70$, $r_H(2)=1.45$ and $a_H=0.04$, the remaining budget is $d_H+o_H<1.70(0.96)-1.45=0.182$. That permits 42.8 microseconds on the pilot time scale or 89.9 microseconds on the synthetic flagship scale. These are allowable costs under assumed ratios. The [five-layer, width-64 proxy](../../../kora_rs_v27/README.md#koraflash-and-server) already demonstrates the danger of extrapolating acceptance. Repetition gave 21/43 matches and 0.732x throughput. The deliberately memorized phrase gave 32/32 and 1.031x. Both include prefill.

### 2.4 RX 7900 XTX, Vulkan F16

Burn's [cached path](../../src/kv_cache.rs) calls the trunk sequentially for intermediate rows of an extension to a nonempty prefix, projects the final vocabulary row, and reads back $V+1$ FP32 values in `append_and_score`. The wire payload at production width is 131,076 bytes per readout. The extra scalar is the copy weight. This path cannot directly verify a speculative tree. A loop over `decode_step` charges approximately $N$ ordinary calls, placing speedup at or below one before draft costs.

F16 describes eligible matrix operands. [`linear_logits`](../../src/generate.rs) promotes the LM operands to FP32. One cold production head scan therefore represents 96 MiB of FP32 data, or about 105 microseconds at the [advertised 960 GB/s memory bandwidth](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html) if every byte arrives from external memory at peak rate. Cache residency, layout conversion and repeated access can change this substantially. This traffic estimate isolates a single projection. An F16 head would require separate numerical qualification.

A useful first-order model for each kernel group $k$ is

$$
c_{\rm GPU}(N)\simeq t_{\rm submit}+t_{\rm read}
+\sum_k\max\left(\frac{B_k(N)}{\mathrm{BW}_k},\frac{F_k(N)}{\mathrm{rate}_k}\right)
+t_{\rm path}(N).
$$

$B_k$ and $F_k$ count actual bytes and arithmetic after padding. Shared weight reads and submissions favor larger row batches. MoE fan-out, attention over a long prefix, host feature construction and readbacks limit that benefit. For uniform independent top-two selections among $E$ experts, the expected distinct count per routed layer is $E[1-(1-2/E)^N]$. Correlated copies can change this estimate, so bucket by measured expert overlap.

For an illustrative flat region with $r_{\rm GPU}(2)=1.12$, $\alpha=0.70$ and $a_{\rm GPU}=0.04$, the available draft and overhead budget is $0.512T_{\rm GPU}$. The [Vulkan protocol](../../BENCHMARK_PROTOCOL.md) specifies how to isolate cached decode. Its planned arms and the [training report](../../VULKAN_OPTIMIZATION_REPORT.md) supply no measured speculative $T_{\rm GPU}$ or $r_{\rm GPU}$. A production design should keep candidates, parent indices, reductions and preferably target sampling on-device, amortize one submission per tree and return only the chosen path. First compare against an equally optimized single-row path.

## 3. Proposal A for v3.1 | Copy-fused KoraFlash v2

### 3.1 Recover a source for the token already drawn

The actionable signal is the last **committed** pointer row. Using $A_{t+1}$ would require processing the pending token and defeat the overlap. In the mixture before serving transforms, the posterior responsibility of source $j$ for $u$ is

$$
\omega_j(u)=\frac{\lambda_t m_{tj}\mathbf1[x_j=u]}{p_t(u)},\qquad
\omega_{\rm base}(u)=\frac{(1-\lambda_t)b_t(u)}{p_t(u)}.
$$

These terms sum to one when $p_t(u)>0$. After greedy or truncated selection they remain useful features of the original mixture. They do not measure future acceptance. At zero or invalid denominator disable the branch. Retain up to $J=8$ high-mass source entries during the existing accumulation, then filter by $u$. Keeping the original denominator makes the retained sum a lower bound on full copy responsibility. A more expensive reference may scan all legal positions after the draw. Quantify missed mass before choosing the cap.

For each retained $j$, let $k_j$ be the longest legal continuation bounded by $\min(8,t-j)$, the remaining context, the output budget and the source span boundary. Require a common live document and an allowed source segment. Exclude missing rows, BOS and special control or stop IDs from proposed spans. Resolve control IDs from the actual tokenizer. The pilot has no ChatML control range. A self match $j=t$ gives no continuation. Never follow unverified output, evicted history, a different request or another packed document.

**Indexing example.** Suppose positions 8 through 12 are `let total = price +` in schematic token units. At position 40 the target has consumed `let` and selects pending `total`. A source at $j=9$ suggests positions 10, 11 and 12, beginning with `=`. A second occurrence followed by `+=` contributes a distinct child. Neither occurrence proposes `total` again. Actual implementation advances token IDs, preserving byte-level segmentation.

Merge the continuations into a trie. For a candidate prefix $v$ of length $i$ define

$$
M(v)=\sum_{j:k_j\ge i}\omega_j(u)\mathbf1[x_{j+1:j+i}=v],\qquad
q_C(y\mid v)=\frac{M(vy)}{\sum_w M(vw)} .
$$

Intervals in this paper include both endpoints. A zero denominator ends this branch. The ratio $\sum_w M(vw)/M(v)$ tracks how much evidence has a successor. Summing before ranking prevents duplicate sources from consuming multiple verification slots. Under a fixed metadata cap, lookup takes $O(Jk)$ token reads and comparisons after selection. Top-$J$ extraction still requires reductions over legal sources. Keeping a full pair of corrected FP32 rows for delayed selection would cost $8T$ bytes, or 32 KiB at $T=4096$. A compact eight-entry list of 32-bit indices and masses uses 64 bytes plus summaries. The near-zero FLOP claim applies to advancing integer IDs without an extra neural forward. Gate evaluation, memory traffic, selection, target verification and history updates remain chargeable.

### 3.2 Fuse the two proposal sources

Start with a parameter-free route using a threshold on the retained copy responsibility, positive mixture-weighted Witness lift and a minimum available length of four. Fit thresholds on held-out calibration data by net time saved. Always admit the ordinary target step as an action. Use Flash v1 as a fallback only where its independently estimated speedup exceeds one. A copy-only session can omit the Flash ring. A hybrid that might resume Flash must maintain that ring on every committed row or explicitly pay to reconstruct it.

The learned variant uses the following ordered feature vector.

$$
\begin{aligned}
f_t={}&(\lambda_t,\ \pi_t,\ \ell_0,\ \ell_1,\ \mathrm{sharp}_0,\ \mathrm{sharp}_1,\\
&\quad \textstyle\sum_{\rm retained}\omega_j,\ \max_{\rm retained}\omega_j,\ \max_y M(y),\ \max_j k_j/8).
\end{aligned}
$$

Use zero for empty maxima, $\mathrm{sharp}_m=\log\max(10^{-6},\max_j A^m_{tj})$ on enabled rows and zero on disabled rows. Fit and serialize feature normalization. Reuse the stored ten-input linear map with $g_C=\sigma(w^\top f_t+b)$. For a prefix $v$ supported by both branches, set $\gamma_v=g_C\,\sum_wM(vw)/M(v)$ and

$$
q_{\rm fuse}(y\mid v)=(1-\gamma_v)q_F(y\mid v)+\gamma_v q_C(y\mid v).
$$

Set $\gamma_v=0$ when continuation evidence is empty. The scheduler may choose pure copy without evaluating $q_F$, pure Flash, or both. In mixed mode take the union of high-ranking neural and copy children, deduplicate by parent and token, then rank by **calibrated target agreement**. The mixture never alters $p$ or $P$. A forced copy path on a weak match should cost time only.

To train the gate, apply the inner Stage 2 loss to the fused distribution on prefixes with both sources available. Keep a neural-only auxiliary term on those prefixes so a dominant copy signal cannot starve the neural branch.

Use the `survival` map for a conditional predictor with input $[a_t^{12}\Vert f_t\Vert e_i]$, where the six scalar features $e_i$ are $i/8$, $(i/8)^2$, $M(v)$, $M(vy)$, the surviving-source fraction and a neural-branch indicator for the proposed edge $v\to vy$ at depth $i$. This fits the existing $d+16$ input. Estimate each edge's hit conditional on reaching its parent. Fit binary cross-entropy on reached parents with a fixed target sampler, and calibrate sibling probabilities jointly with a miss category. A simple safe projection divides positive estimates by $\max(1,\sum_y\hat p_y)$ and assigns leftover mass to miss. Validate calibration after this projection. An unmatched ancestor censors deeper edges. Treating them as observed negatives would double-count rejection. Use independent held-out traces for pruning decisions.

### 3.3 Neural continuation beyond the first island

[EAGLE-3](https://arxiv.org/abs/2503.01840) motivates direct token supervision, multi-layer features and simulated multi-step drafting during training. Kora already owns multi-depth taps. Its missing capability is a trained way to continue after the target history runs out.

For step $i=1,\ldots,8$, put the known or proposed token $y_{i-1}$ at position $t+i$ with $y_0=u$. Use slot 0 for that row and slot $i$ for the mask at $t+i+1$. Apply the v1 island over the last 256 preceding rows, using true projected history through $t$ and temporary rows thereafter. Let $d_i$ be the final normalized masked state. Emit $q_F=\operatorname{softmax}(Ed_i)$. For the next step append a **draft-only** key/value pair

$$
[\tilde k_{t+i},\tilde v_{t+i}]=W_{KV}R_0(d_i),\qquad
\tilde k_{t+i}\leftarrow\operatorname{RoPE}_{t+i}(R_{\rm kn}(\tilde k_{t+i})).
$$

This surrogate summarizes the consumed input. It occupies the consumed position despite coming from a mask one position ahead. Its value is computed before choosing $y_i$, so siblings can share it. Child islands receive different known tokens. Discard the temporary sequence after verification and rebuild history entries from real committed taps. Concatenating slots 1 through 8 in a single bidirectional island would define a different training graph.

Train the frozen-target adapter on short rollouts with the same temporary history. Begin with teacher-forced tokens, then introduce draft prefixes. For a diverged prefix obtain a fresh teacher distribution on that prefix or mask the unmatched suffix. A reference continuation following another prefix is an invalid distillation target. Optimize the depth-weighted mean of the Stage 2 inner loss on valid rows, plus separately weighted calibration loss. A pure teacher KL is appropriate on generated prefixes without ground-truth labels. Never substitute downstream target taps into a draft rollout. The recurrent variant reuses **6,892,188** parameters, including dormant slots and controls, and adds zero matrices. The new forward semantics require a new family identifier.

### 3.4 Where 3x to 6x longer acceptance could occur

Use the same selected prefixes, sampler and model for all comparisons. Assume a hypothetical v1 acceptance of 0.80 on these prefixes and constant conditional continuation agreement. Report the ratio of accepted **draft tokens**, $\bar A_k/0.80$, separately from progress per target call.

| Copy length $k$ | Conditional hit | Expected accepted drafts | Accepted-length ratio | Progress $R_k$ | Progress relative to v1 |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.85 | 2.709 | 3.39x | 3.709 | 2.06x |
| 6 | 0.85 | 3.529 | 4.41x | 4.529 | 2.52x |
| 8 | 0.88 | 4.696 | 5.87x | 5.696 | 3.16x |

Thus **3x to 6x accepted length is a conditional hypothesis** for repeated code, same-document retrieval-augmented generation (RAG) quotations and repeated text. It requires both high first-token accuracy and sustained agreement. At $k=8$ the progress ratio against this v1 baseline is bounded by $9/1.8=5$ even at perfect agreement. A retrieval passage isolated by BOS contributes no eligible source. Branches with repeated identifiers followed by different literals are an adversarial case.

For a fraction $\phi$ of cycles routed to copy, normalized mean costs $C_C,C_F$ and corresponding progress $R_C,R_F$, the stationary throughput ratio relative to ordinary decoding is

$$
S_A=\frac{\phi R_C+(1-\phi)R_F}{\phi C_C+(1-\phi)C_F}.
$$

With $\phi=0.20$, the six-token case above, $C_C=2.2$ and ordinary fallback $C_F=R_F=1$, the illustrative speedup is only $1.706/1.24\approx 1.38\times$. Include selection overhead on misses. Compare against suffix matching at the same candidate budget to isolate the value of neural alignment. [REST](https://arxiv.org/abs/2311.08252) and [SuffixDecoding](https://arxiv.org/abs/2411.04975) motivate retrieval and empirical continuation controls.

## 4. Proposal B for v4.0 | Native pretraining with MTP-4

### 4.1 Four extra prediction depths, one projection

The base objective still predicts $x_{t+1}$. **MTP-4** means four auxiliary outputs $x_{t+2}$ through $x_{t+5}$ at a common origin $t$. This convention matches the pending-token runtime. [DeepSeek-V3, Section 2.2, equations 21-25](https://arxiv.org/pdf/2412.19437#page=10) motivates sequential conditioning on intervening embeddings and sharing the embedding and output table. The choice of four depths, a shared block and Kora taps is specific to this proposal. [Independent future heads](https://arxiv.org/abs/2404.19737) provide the parallel control.

Use a single trainable $F\in\mathbb R^{d\times5d}$ and one width-$2d$ `FlashTransformerBlock` with recurrent weight sharing. Let $\mathcal B$ return a causal block output before the final head norm. The four heads differ by learned depth offsets $e_k$ and output gains $\gamma_k$,

$$
\begin{aligned}
r_{t,0}&=R_0(F[a_t^0\Vert a_t^3\Vert a_t^6\Vert a_t^9\Vert a_t^{12}]),\\
b_{t,k}&=U[R_{\rm hn}(r_{t,k-1})\Vert R_{\rm en}(E_{x_{t+k}})]+e_k,\\
r_{t,k}&=R_{\gamma_k}\left(\mathcal B(b_{t,1:k})_k\right),\\
q_{t,k}&=\operatorname{softmax}(E_{\rm out}r_{t,k}),\qquad k=1,\ldots,4.
\end{aligned}
$$

$U$ is $[d,2d]$. $E_{\rm out}$ selects only legal output rows of the shared table. Each origin has its own short causal sequence over **depth**. Keep the four local KV rows separate from trunk KV. Use relative RoPE coordinates $\mathrm{rel}(t)+k$ and never attend across origins. In the recurrent block, cached keys and values come from the earlier $b_{t,j}$ inputs. Process one new row per depth. The trunk supplies long-range context through $r_{t,0}$, so local attention sees no later target features. This is a deliberate change from `MtpHead`, whose causal attention spans document time.

At inference, feed $u$ at depth one, then the chosen draft parent at each next depth. Siblings share the block cache through their common parent. Abandon the entire short cache at the next verified origin. A head can be cut off after any depth without retraining. The four full-vocabulary projections are serial along a chain. A parallel variant removes previous draft conditioning and uses a shared input plus depth offsets. It must be trained without the intervening reference embeddings or it will leak labels at inference.

### 4.2 Supervision and gradient paths

For each origin construct $m_{t,k}=1$ only when every required input and target through $t+k+1$ exists in the same example, no BOS or document boundary intervenes, and all intervening labels are valid under the example's loss mask. Respect ignored labels, padding, last-window boundaries and input-only BOS. Use target indices `targets[t+k]`. If a data loader provides a final label outside the visible window, require explicit continuity metadata or drop that origin-depth pair. Teacher forcing feeds $x_{t+k}$, never its successor.

With $n_k=\sum_t m_{t,k}$ and $w=(8,4,2,1)$, define

$$
\begin{aligned}
\mathcal L_k&=\frac{-\sum_t m_{t,k}\log q_{t,k}(x_{t+k+1})}{\max(1,n_k)},\\
\mathcal L_{\rm train}
&=\mathcal L_{\rm Kora}+
\eta(s)\frac{\sum_{k:n_k>0} w_k\mathcal L_k}{\max(1,\sum_{k:n_k>0} w_k)} .
\end{aligned}
$$

$\mathcal L_{\rm Kora}$ retains the original guarded copy NLL, base anchor, z-loss and existing trunk regularization. The flagship defaults for the base anchor and z-loss are 0.08 and $10^{-4}$. Keep pointer dropout confined to the intended training branch. A proposed starting schedule for training fraction $s$ is $\eta(s)=0.12\min(1,s/0.05)$ through 80%, followed by a linear decay to 0.03. Compare uniform depth weights and zero auxiliary loss. The Stage 2 coefficient 0.30 has a different gradient context.

Unlike frozen Flash training, backpropagate through $F$ into all five taps. Start with tied input and output weights receiving auxiliary gradients, and separately ablate stopping both embedding paths. A representation control stops both taps and shared embedding paths so that only auxiliary parameters learn. For a stable comparison keep data order, optimizer groups, regularizer schedules and averaging rules fixed. Track per-depth gradient norms, cosine with the main loss on early and late layers, expert occupancy and semantic-key usage. On resumed training restore origin sampling state, depth schedule and auxiliary optimizer moments. When exporting averaged target weights, select matched averaged heads and recompute calibration for the actual pair.

### 4.3 What a BPB improvement would mean

Consider two possible next decisions with similar immediate probability but different later obligations, such as a loop variable reused in a return statement. A shared representation that stores the binding can reduce several auxiliary losses. Intervening gold tokens can also reveal the binding directly. This shortcut can improve the heads while leaving the trunk unchanged.

With $Z_t$ representing the taps and $U_k=x_{t+1:t+k}$, the optimal log-loss advantage over an embedding-only predictor is $I(X_{t+k+1};Z_t\mid U_k)$. It can vanish when $U_k$ is sufficient. There is no general implication for next-token BPB. Locally, an extra SGD update $-\epsilon\eta g_{\rm aux}$ changes held-out mean target NLL by approximately $-\epsilon\eta\,g_{\rm val}^\top g_{\rm aux}$ to first order. For an adaptive optimizer use its actual update difference. The sign of gradient alignment is an empirical question.

Measure only the ordinary guarded target with all proposal heads disabled. On the same held-out tokenization, for a slice with $B$ original scored bytes and $n$ labels, define positive gain as

$$
G_{\rm BPB}=\mathrm{BPB}_{\rm base}-\mathrm{BPB}_{\rm MTP}
=\frac{\sum_i \ln[p_{\rm MTP}(x_i\mid x_{<i})/p_{\rm base}(x_i\mid x_{<i})]}{B\ln 2}
=\frac{\Delta\overline{\mathrm{NLL}}}{(B/n)\ln2}.
$$

For scale, 0.005 nats/token saved at 3.5 scored bytes/token gives 0.00206 BPB. This conversion is a sensitivity example. No observed Kora MTP-4 gain is available. Report code with long-range identifier reuse, non-copyable code, multi-step arithmetic traces, plan/constraint continuations and ordinary prose separately. Stratify by exact suffix overlap to distinguish repetition from planning. Pair BPB with final-answer accuracy, executable solution success or explicit constraint satisfaction. Better likelihood on explanations alone does not establish reasoning gains.

### 4.4 Compute and deployment economics

The shared design stores

$$
P_B=5d^2+2d^2+B(2d)+2d+4d+4d=8{,}070{,}272
$$

parameters, 1.58% of the flagship. Four separate existing joint heads would store 30,490,112 parameters and have a different attention layout. A jointly trained A+B image can share exactly one $F$, totaling $P_{\rm Flash}+P_B-5d^2=12{,}013{,}340$ auxiliary parameters. This saving requires equal weights by construction. A separately trained Flash projection cannot be silently replaced.

Let $B_{\rm mat}(w)=2d^2+2dg+2dw$. For a fully populated origin the forward matrix budget is

$$
M_B(K)=5d^2+K[2d^2+B_{\rm mat}(2d)+Vd],\qquad
M_B(4)=124{,}059{,}648\ \mathrm{MACs}.
$$

This excludes the small local attention, loss, activation and backward costs. The four tied readouts consume 100,663,296 MACs. At 1,024 origins, materializing all four FP32 logits matrices at once costs 512 MiB. Process depth-wise and chunk origins or use recomputation with a streaming CE backward to avoid retaining all logits. Sampling one in eight origins uniformly **before** the auxiliary projection reduces the expected matrix budget to 15.51M MACs per trunk token. Use deterministic sampling independent of label content and report realized valid counts. A uniform sparse pass trains all four depths jointly. Compare it with full coverage on an equal-time budget.

If $d_F$ is the normalized origin projection cost and $d_i$ the incremental neural depth cost including the shared LM readout, the chain speedup is

$$
S_B(K)=\frac{1+\sum_{i=1}^{K}\prod_{j=1}^i\alpha_j}
{r_H(K+1)+d_F+\sum_{i=1}^{K}d_i+o_H},\qquad K\le4 .
$$

At constant $\alpha=0.72$, $R_4=2.8804$. If $r_H(5)=1.8$ and $d_F+o_H=0.16$, the four depths together must cost less than $0.9204T_H$ to beat ordinary decoding. They may still lose to $K=1$ or copy alone. Export immediately after pretraining with no additional Stage 2 optimization. Retain the option of omitting every auxiliary tensor. Later SFT or RL updates can change target agreement, so recalibrate or disable the draft on that checkpoint. The quality case survives a decision to ship only the trunk.

## 5. Proposal C | KoraTree verification

### 5.1 Objective and identifiability

A tree $\mathcal T$ has a root for pending $u$, $m$ distinct non-root token prefixes and $N=1+m$ target rows. Define $W$ as maximum children per parent and $D$ as maximum number of draft edges from the root. Peak rows on a level are a separate memory statistic. A complete $W$-ary tree costs $1+\sum_{i=1}^{D}W^i$ rows. A pruned tree can have the same $(W,D)$ with far fewer rows.

For a node $v$, let $p_v$ be the probability that the ordinary target path reaches that exact prefix given the available drafting information. It is the product of conditional edge probabilities along its ancestry. For a known sampled policy use $P$ along each hypothetical prefix. For greedy requests use empirical agreement probabilities conditional on observable features. Once the full greedy target is known, each reach event is deterministic. The tree's expected progress and normalized objective are

$$
R(\mathcal T)=1+\sum_{v\ne\mathrm{root}}p_v,\qquad
S_H(\mathcal T)=\frac{R(\mathcal T)}{r_H(N)+d_H(\mathcal T)+o_H(\mathcal T)+a_H R(\mathcal T)} .
$$

Proof follows by assigning one unit of progress to each reached node and summing indicators. Two distinct siblings cannot both contribute to a realized path. Prefix deduplication is essential. This objective follows the line of [SpecInfer](https://arxiv.org/abs/2305.09781), [SpecExec](https://arxiv.org/abs/2406.02532) and [OPT-Tree](https://aclanthology.org/2025.tacl-1.8/). [EAGLE-2](https://arxiv.org/abs/2406.16858) motivates context-dependent confidence and [Sequoia](https://arxiv.org/abs/2402.12374) motivates hardware-specific budgets.

**Why a single measured $\alpha$ is insufficient.** Fix the root top-one agreement at 0.6 and budget two non-root nodes. Suppose that after the best child the best conditional agreement is again 0.6. A second node down that path contributes $0.6^2=0.36$. A root distribution $(0.6,0.4)$ favors width two. A root distribution $(0.6,0.1,0.1,0.1,0.1)$ favors depth two. The same $r_H(3)$ and $\alpha$ give different optimal shapes. An exact closed form must state the rank law, the available nodes and how drafting cost depends on shape.

### 5.2 A closed-form solution under a geometric rank law

Assume for this subsection that each reached parent has ranked conditional hit probabilities

$$
p(j\mid\mathrm{parent})=\alpha(1-\alpha)^{j-1},\qquad 0<\alpha<1,\quad j=1,2,\ldots
$$

with omitted tail mass counted as a miss, without renormalization. This geometric prior assigns mass to mutually exclusive **ranks**. Candidate siblings must carry distinct token IDs. A path of depth $d'$ and rank excess $b=\sum_i(j_i-1)$ then has mass $w=\alpha^{d'}(1-\alpha)^b$. Its multiplicity is $\binom{b+d'-1}{d'-1}$ by counting weak compositions. Under a fan-out cap $J$ use the coefficient of $z^b$ in $(1+z+\cdots+z^{J-1})^{d'}$ instead. Truncate depth at the available lookahead.

Sort admissible non-root weights as $w_1\ge\cdots\ge w_M$ with parents before children and a fixed tie rule. The list needs only the largest feasible node budget $M$. Define $R_m=1+\sum_{i=1}^m w_i$. For a fixed $m$ with shape-independent costs, the first $m$ nodes are optimal. Every ancestor has at least its child's probability, so this set is prefix-closed and achieves the largest sum over **all** size-$m$ subsets. The same proof holds for calibrated non-geometric probabilities if child mass never exceeds parent mass.

For a given backend let $C_H(m)=r_H(1+m)+d_H(m)+o_H(m)$. An incremental committed-row cost $a_H R_m$ common to every speculative option preserves their ordering because $R_m/(C_H(m)+a_H R_m)=1/(C_H(m)/R_m+a_H)$. Compare the winner separately with ordinary decoding at speed one. For any measured $C_H$, the exact finite-budget answer is the smallest maximizer of $R_m/C_H(m)$ over admissible $m\ge1$. The following forms eliminate a continuous optimization or a search over tree shapes.

**CPU form.** Within an affine segment $m\in[l,u]$, $C_H(m)=A_H+B_Hm$, $B_H\ge0$. For instance, obtain the verification part of the slope as $[r_H(1+u)-r_H(1+l)]/(u-l)$ when $u>l$, then add the incremental draft and management slopes. The next node improves throughput precisely when

$$
w_i C_H(i-1)>B_H R_{i-1}.
$$

The difference of the two sides at $i+1$ minus that at $i$ is $(w_{i+1}-w_i)C_H(i)\le0$. Consequently the smallest optimal integer is given by the finite closed form

$$
\boxed{m_H^*(l,u)=l+\sum_{i=l+1}^u
\mathbf1\!\left[w_i(A_H+B_H(i-1))>B_H R_{i-1}\right].}
$$

For a single CPU segment use $l=1,u=M$. Charge any fixed startup in $A_H$. Add a segment when grouped Q4_0 projections, cache capacity or expert dispersion change the slope. Cache these solutions for context and acceptance buckets. Never assume that the independent-lane throughput curve is a verifier curve.

**GPU form.** For a model of row tiles with capacity $Q$, let $C_G(m)=A_G+B_G m+J_G\lfloor m/Q\rfloor$ for $m\ge1$. The root consumes a slot. The jump occurs when $m+1$ first exceeds a tile multiple. In segment $b$ take $l_b=\max(1,bQ)$, $u_b=\min(M,(b+1)Q-1)$ and intercept $A_G+bJ_G$. Use the boxed expression in each nonempty segment. Choose the fastest segment winner, including the target-only option. When $B_G=0$ the optimal speculative candidate in each segment fills all positive-mass slots. A large jump can make one more node unattractive even when filling a later tile would win. Compare all segments. For irregular Vulkan dispatch costs use the measured table directly. $Q$ is a fitted row-capacity parameter, independent of any assumed subgroup width.

**Recovering $(W,D)$.** For the winning $m^*>0$, put $\tau=w_{m^*}$. In the unrestricted geometric tree the highest-probability depth-$d'$ path always takes rank one. The highest-probability rank-$j$ edge occurs at the root. With all ties at $\tau$ included,

$$
\boxed{\begin{aligned}
D^*&=\min\!\left(D_{\max},\left\lfloor\frac{\log\tau}{\log\alpha}\right\rfloor\right),\\
W^*&=\min\!\left(J,1+\left\lfloor\frac{\log(\tau/\alpha)}{\log(1-\alpha)}\right\rfloor\right).
\end{aligned}}
$$

For a partially admitted tie group use the largest depth and fan-out among the actual selected nodes. These formulas are exact under the stated assumptions. They describe a sparse tree, never a request to materialize the full rectangle or the complete $W$-ary tree. If $\alpha=0$, skip speculation. At $\alpha=1$ the prior becomes a single certain chain, so compare $(1+m)/C_H(m)$ at segment endpoints with the ordinary fallback. A zero-node result has $(W,D)=(0,0)$.

### 5.3 Worked hardware sensitivity

The following example isolates the effect of the cost curve. Assume $\alpha=0.70$, $M=15$, eligible depths through eight, sufficient siblings and $a_H=0$. Let CPU cost be $1.05+0.36m$ and GPU cost be $1.10+0.04m+0.32\lfloor m/8\rfloor$ for $m\ge1$. The dimensionless coefficients are hypothetical and serve only to illustrate sensitivity to the verification curve.

The first seven reach masses are $0.70,0.49,0.343,0.2401,0.21,0.16807,0.147$. The fifth node is a second root child. The seventh can be either rank sequence $(1,2)$ or $(2,1)$. The eighth adds the other one and crosses a GPU tile.

| Cost model | Best $m$ in segment | $N$ | $(W,D)$ | $R_m$ | Cost | Speed vs ordinary |
|---|---:|---:|---:|---:|---:|---:|
| AVX-512 Q4_0 illustration, 1 to 15 | 2 | 3 | (1, 2) | 2.190 | 1.77 | 1.237x |
| Vulkan F16 illustration, 1 to 7 | 7 | 8 | (2, 5) | 3.298 | 1.38 | 2.390x |
| Vulkan F16 illustration, 8 to 15 | 13 | 14 | (2, 7) | 3.954 | 1.94 | 2.038x |

A falsifiable CPU prediction is that a high marginal verifier slope suppresses breadth before it suppresses a confident copy chain. For Vulkan the important question is whether several distinct candidates fit under one submission and one shared weight scan. The table shows how to derive the answer after estimating both curves. It cannot establish a preferred production tile size.

### 5.4 From the prior to an implementable scheduler

Distinguish a proposal's probability from its cost. Two equal-mass children can require an integer gather and an extra serial vocabulary projection, respectively. Estimate $p_v$ from the calibrated conditional model in Section 3, with separate curves for policy, source, depth and prefix length. Keep copy and neural children in a shared trie. Use a best-first queue when prefix masses are available at equal cost. If expansion itself is expensive, bill the expansion even if its children are subsequently pruned.

For heterogeneous costs one exact small-budget alternative is to enumerate a finite menu of feasible trees and compare their full ratios. Include ordinary decoding, single Flash, copy chains of four through eight, MTP prefixes of one through four and mixed trees. For additive node cost $c_v$ and a fixed trial speed $s$, a subtree's optimal net value obeys

$$
F_v(s)=\max\left(0,\ (1-sa_H)p_v-s c_v+\sum_{w\in\mathrm{children}(v)}F_w(s)\right).
$$

A positive child requires its parent. Subtract fixed startup at the root and include the root's unit progress. For exact node or memory caps retain a budget index and combine children by a knapsack recurrence. Non-additive tile charges apply once to the total row count. The zero of the maximum net value is the optimal ratio, since $R-sC$ changes sign at $s=R/C$ for every fixed candidate. A lookup table over bounded menus is simpler for v3.1. Use conservative lower confidence bounds on expected progress and upper bounds on latency, with target-only fallback in uncalibrated buckets.

### 5.5 A transactional verifier for Kora state

Represent a node by `(parent, token, depth, scratch_row)`. Root depth is zero. Its absolute document position is $t+1$ and a child increments that position by one. Give each attention row access to committed history plus its own ancestor chain including itself. A breadth-first row number is never a position. Both existing [v27 layouts](../../../kora_rs_v27/src/transformer.rs), consecutive sequence and independent lanes, lack this ancestry relation. The fourth Canon slot in v1 protects a single rejection. It cannot isolate arbitrary siblings.

| State | Required behavior for a verified prefix |
|---|---|
| GQA and RoPE | Share immutable committed KV. Write new KV into node storage. Gather accepted rows into logical position order. Rotate using document-relative depth. |
| CanonConv and SkipHashEngram | Follow parent links for both branches' three Canon lags and all token lags. Continue into committed history at the root. Preserve missing-history sentinels. |
| Two streams, depth anchors and backout | Compute locally per row. Only verified pre-route taps enter the Flash history ring. Keep temporary neural history disjoint. |
| MoE and semantic memory | Preserve top-two and top-four choices, tie handling, loaded biases and reduction order. Batch grouping must not introduce capacity drops, cross-row normalization or updates to inference state. |
| DualCopyDoc | The value and ID at a source travel together with its predecessor key. Use the parent's raw alignment and legal count for Witness. Advance mixture and retained source metadata only on the chosen path. |
| Sampler and stream | Draw once per reached output from the ordinary policy. Preserve the seed, absolute output counter or mutable PRNG state, stop checks and request-local cache prefix. Suppress every unverified byte. |

A low-memory design verifies the trunk and tied head for every tree row, then performs **lazy path-only copy evaluation**. The target trunk has no dependency on pointer output. Retain the final hidden rows and logits, and execute `CopyState::step` or its device equivalent only on rows reached by the sampler. This avoids an $O(NT)$ buffer of branch-specific raw Witness alignments while leaving $O(LT)$ path work. An eager version can supply all distributions in parallel, but it must use parent-indexed raw alignments. Benchmark both designs at long context.

```text
Given committed state through t and pending u already emitted:
    choose a prefix-closed tree rooted at u within all live limits
    stage target trunk rows and tied logits without mutating committed history
    node = root
    repeat:
        evaluate target mixture for node using the live path
        commit this consumed row, its real taps and the new raw Witness row
        draw y from the ordinary target sampler at the next output position
        if y has no child:
            keep y as the next pending token and exit the cycle
        emit y through the ordinary callback
        if stopped or out of output budget:
            exit generation without consuming any further speculative row
        node = matching child
    discard unreachable scratch rows
```

The outer loop emits a pending token once before starting its cycle. On a mismatch the target draw itself becomes pending. A leaf produces the same result. If the callback stops on a matched token, preserve the ordinary convention for a last emitted but unconsumed token. Skip speculation across BOS, truncation or a live-window eviction. v27 rejects live context overflow. Burn may rebuild the surviving document after eviction. Honor each backend's ordinary behavior.

**Correctness argument.** Assume every staged row numerically equals ordinary decoding on its ancestor path, including every discrete routing decision. The root starts with identical state. The same mixture and sampler state give the same next token. If present, its child has exactly the new prefix and the induction repeats. Otherwise ordinary generation resumes with that token. Rejected branches can affect neither the state nor the sequence of random draws. [v27 sampling](../../../kora_rs_v27/src/sampling.rs) uses a counter-indexed draw. [Burn sampling](../../src/generate.rs) advances mutable state on stochastic calls. Drawing for siblings would violate the latter invariant.

The premise is a qualification gate. F16 tiling, a Q4_0 grouped reduction or a different scatter order can flip close routes or sampler thresholds. Greedy equality alone cannot certify sampled equality. Permit only qualified shapes and kernels in an exact mode. A fallback must start from a clean snapshot before any unverified output is visible. If a backend cannot maintain ordinary semantics, disable that speculative mode.

**Memory budget.** The scheduler adds zero learned parameters. For $N$ rows at production width, uncompressed FP32 trunk KV costs $N\cdot14\cdot2g\cdot4=28{,}672N$ bytes. Staging one Canon input per node per branch and layer costs $86{,}016N$ bytes. Five taps, a final hidden row and full FP32 logits add $15{,}360N$, $3{,}072N$ and $131{,}072N$ bytes. This illustrative subtotal is $264{,}192N$ bytes, about 4.03 MiB at 16 rows, before workspaces, pointer buffers, parent metadata and allocator padding. Preallocate bounded scratch per stream. Apply the memory cap before choosing a tree.

## 6. KORA2 deployment blueprint

### 6.1 Preserve the existing version 2 contract

The [writer](../../src/kora2_posttrain_export.rs) stores training adapters as FP32 `weight:<qualified name>` entries in KBIN. Linear weights are transposed to serialized `[out,in]` order. KORA2 images have a 64-byte little-endian prefix, magic `KORA2\0\0\0`, version at byte 8, JSON length at 12, payload base at 16, file length at 24 and SHA-256 over bytes from 64 onward at 32. The payload begins at `align64(64 + header_length)`. Descriptors give dtype, shape, payload-relative offset, byte count and CRC32. Current limits are a 4 MiB header and 8 GiB mapping. The [reader](../../../kora_rs_v27/src/format.rs) checks the prefix and JSON versions, aligned tensor coverage and checksums. The [weight loader](../../../kora_rs_v27/src/weights.rs) consumes the declared tensors.

| Version 2 image | Expected behavior in the existing native reader |
|---|---|
| Base | Ordinary decode. A future copy-only reader can derive its proposals from this unchanged image. |
| Joint only | `mtp_width=cfg.ff` and 13 `mtp.*` tensors. The joint draft is available for inspection. Current `--spec` requires Flash. |
| Flash only | `spec=true`, `has_flash=true`, `has_mtp=true`, `mtp_width=0`. The 17 `flash.*` tensors implement `koraflash_masked_block_v1`. |
| Both | `joint_mtp` describes the causal head. Positive `mtp_width` loads it. Flash takes precedence for drafting. |

The post-training exporter requires `Full` with `vstack=false`. Flash further requires BOS 0, five matching `pre_route_rms0` taps, matched head geometry and theta, history 256, one proposal, width-$2d$ FFN, `hints=false` and `emb.weight` as the tied output. The writer emits `calibration="unfitted"` and null tokenizer hashes. The target digest in the Flash metadata covers pre-encoding FP32 non-Flash entries, including joint weights when present. Its Flash digest strips the `flash.` prefix. The writer counts Flash separately as a sidecar and includes the joint head in stored counts. These conventions matter when comparing images.

A v3.1 runtime can combine **unchanged** v1 predictions with external copy routing and a new verifier while keeping v2 bytes intact. The current reader will still run its original behavior. Never change v2 `proposals`, enable its unused gates implicitly or append unknown tensors. For old consumers export a separate target-only image, or a separately qualified true v1 adapter. Recurrent weights require independent v1 qualification even if all dimensions match.

### 6.2 Proposed version 3 schema

Keep the framing, integrity checks, alignment and target equations. Set both version fields to 3, forcing an old reader to reject the file before interpretation. Separate mandatory target semantics from optional draft capabilities. A v3-aware reader can load a validated base without a supported optional head. Unknown required features, malformed sections or corrupt payloads fail the image. No fallback may silently change a V5 target into its legacy counterpart.

The following is an illustrative fragment for a jointly trained flagship image. Digest placeholders require actual values at export. The tree limit is total rows, including the root.

```json
{
  "format": "KORA2",
  "version": 3,
  "architecture": "kora-v2.7plus-relu2",
  "required": ["dual_copy_witness_v1", "confidence_guard_v1"],
  "target_sha256": "<base-only FP32 digest>",
  "tokenizer_sha256": "<tokenizer digest>",
  "tied_output": "emb.weight",
  "draft": {
    "optional": true,
    "target_sha256": "<base-only FP32 digest>",
    "tap_ids": [0, 3, 6, 9, 12],
    "tap_stage": "pre_route_rms0",
    "tap_dtype": "float32",
    "projection": "draft.tap.weight",
    "heads": [
      {
        "family": "koraflash_copy_v2",
        "prefix": "flash2",
        "history": 256,
        "max_proposals": 8,
        "surrogate": "masked_state_at_consumed_position_v1",
        "source": "committed_corrected_alignment_v1",
        "calibration": "draft.calibration.v1"
      },
      {
        "family": "mtp4_depth_shared_v1",
        "prefix": "mtp4",
        "depths": 4,
        "pending_offset": 1,
        "first_label_offset": 2,
        "attention_axis": "within_origin_depth",
        "ffn": 1536
      }
    ],
    "verification": {
      "family": "target_draw_tree_v1",
      "max_rows": 16,
      "max_depth": 8,
      "source_cap": 8
    }
  }
}
```

| Proposed namespace | Serialized tensors and validation |
|---|---|
| `draft.tap.weight` | $[d,5d]$ once for a genuinely shared projection. If independently trained, each head names its own projection and digest. |
| `flash2.*` | v1 slot $[9,d]$, mask $[d]$, block, final gain, hint and survival maps. The projection is now an explicit reference. Require the exact surrogate and feature version. |
| `mtp4.*` | `hn.weight` and `en.weight` each $[d]$, `fuse.weight` $[d,2d]$, one shared block, `depth` and `final.weight` each $[4,d]$. |
| `*.block.*` | Gains `pre,post` of length $d$, `qn,kn` of length $h$, matrices `q,out` $[d,d]$, `kv` $[2g,d]$, `up` $[2d,d]$, `down` $[d,2d]$. |
| `draft.calibration.v1` | Versioned feature order, centering and scales, threshold tables, sampler and quantization identifiers, sample counts, calibration split identity and adapter digest. Disable fitted routing if the binding differs. |

Use an explicit v3 storage allowlist. The v2 function recognizes specific names such as `flash.fuse.weight` and `mtp.block.q.weight`. Renaming them alone can force FP32 storage. Preserve mode selection for the projection, fusion matrices and block matrices. Store gains, slots, masks, depth vectors and calibration weights in FP32. Keep `emb.weight` unique. A Q4_0 matrix with $r$ rows and $c$ columns has $b=r\lceil c/32\rceil$ blocks and `align64(16*b) + 2*b` payload bytes before inter-tensor padding. Nibbles encode low and high halves with offset eight and aligned FP16 block scales. The current image modes are FP32, BF16, Q8_0 and Q4_0. Vulkan F16 execution is a backend policy. It introduces no implicit F16 wire encoding.

| Standalone adapter, flagship | Parameters | Q4_0-eligible matrix elements | FP32 elements | Payload bytes before inter-tensor padding |
|---|---:|---:|---:|---:|
| Flash v1 or recurrent A | 6,892,188 | 6,881,280 | 10,908 | 3,914,352 |
| Existing causal joint | 7,622,528 | 7,618,560 | 3,968 | 4,301,312 |
| Shared-depth B | 8,070,272 | 8,060,928 | 9,344 | 4,571,648 |
| Copy-only route or tree scheduler | 0 | 0 | 0 | 0 |

For production matrix dimensions the Q4_0 data sections align exactly. The table excludes calibration metadata and counts each standalone projection once. For v3 bind each draft to the canonical target-only digest, tokenizer, special IDs, ordered taps, architecture and output vocabulary. Record separate canonical adapter digests. Bind external hardware-specific calibration to the final encoded image digest to avoid a self-referential header. Store timing tables outside portable weights, keyed by image, runtime build, device, kernel, context and policy. Enforce checked shape arithmetic, finite values, unique tensor ownership, bounded scratch, acyclic references and complete descriptor coverage before enabling a head.

## 7. Prioritized ablation matrix

The following is a prospective research design. Each comparison isolates one mechanism and names the result that would change the deployment decision. Freeze a calibration split before selecting thresholds or trees. Hold out entire repositories, source documents and repeated templates across splits.

| Order | Question and controlled comparison | Primary readout | Decision rule |
|---|---|---|---|
| P0.1 | Compare ordinary target with a forced tree at every possible rejection depth, both greedy and seeded. Include all-accepted, no-match, sibling permutations, repeated IDs, BOS, stop callbacks, 256-row wrap, context end and eviction. | Output IDs, per-row mixed probabilities, raw Witness, Canon lags, KV, real taps, route choices and next ordinary step | Any seeded or state divergence blocks exact mode for that backend and shape. |
| P0.2 | Profile ordinary and shared-prefix verification at $N=1,2,3,4,5,7,8,9,12,16,24,32$ where feasible. Compare chains and branching at equal $N$. Separate cold prefill, warm decode and draft maintenance. | $r_H(N)$, effective bandwidth, dispatch/readback, unique experts, copy time, peak scratch, median and p95 latency | Optimize the dominant path first. If total cost reaches $D+1$, even perfect acceptance at depth $D$ cannot win. |
| P0.3 | Freeze target traces. Compare oracle continuation from all legal matching positions, top-eight source pruning, last exact suffix and a frequency-ranked suffix trie. | Eligible-cycle fraction, lost responsibility, longest matching prefix, upper bound on progress by domain | Stop copy work in buckets whose oracle progress cannot pay the measured verification cost. |
| P1.1 | Compare ordinary, fixed v1, suffix-only, pointer-only without Witness routing features, pointer plus lift, and mixed copy/Flash at matched verified rows. Keep the target's Witness active in every arm. | Conditional $\alpha_i$, accepted length, progress, net tokens/s, calibration error and false positives on diverging suffixes | Prefer the cheapest route whose paired speed interval clears ordinary and the strongest simpler baseline. |
| P1.2 | Cross $k=4,6,8$ with $J=1,4,8$ and all-source selection. Compare no ring, always-maintained ring and explicitly billed rebuild. | Cost of top-source extraction, source coverage, time per usable output and tail latency | Discard lengths and source caps dominated on both latency and progress. |
| P1.3 | Compare best chain, fixed tree, geometric policy and calibrated policy at equal row and scratch limits. Contrast eager and path-only pointer evaluation. | End-to-end speed, cost-model residuals, regret against the best feasible trace-replayed action, peak memory | Keep per-device policies only if they improve held-out workloads beyond a tuned chain. |
| P2.1 | Freeze one target and compare v1, recurrent neural islands with teacher forcing, rollout-trained islands and learned fusion. Match draft training tokens and report compute. | Second and later conditional hits, benefit per extra head read, gated speed vs copy-only | Reject learned recurrence if increased accuracy cannot repay serial vocabulary scans. |
| P2.2 | On matched data and seeds compare original pretraining, detached auxiliary control, native depth one, depths two and four, independent parallel heads and shared causal depth four. | Target-only BPB, task success, equal-token and equal-time frontiers, optimizer memory and valid labels/s | Advance native MTP only with reproducible quality or lifecycle-cost improvements and no material regression on protected slices. |
| P2.3 | Hold depth four fixed. Vary five taps vs final state, blocked embedding gradients, uniform vs decaying depth weights and one-eighth vs full origin coverage. | Gain per training hour, gradient alignment, long-range decisions, non-copy subsets, expert and semantic health | Choose the smallest stable configuration on the held-out quality and cost frontier. |
| P3 | Compare base-only, v2 adapter combinations and v3 optional heads under FP32 and intended storage modes. Include stale calibration, wrong tokenizer, reordered taps, missing weights and mixed-version readers. | Loader outcome, exact target fallback, post-quantization acceptance and matched runtime traces | Reject incompatible mandatory contracts. Disable unbound optional policies. Require a reproducible downgrade image. |

### 7.1 Measurement and inference rules

1. **Keep the CPU measurements distinct.** Use the trained pilot for latency context and copy-only feasibility. Use a trained, compatible five-tap checkpoint for Flash quality. Synthetic flagship weights are suitable for controlled shape costs only. Report AVX-512 kernel, thread count, power state, prefix length, cache warmth and storage mode.
2. **Profile the Vulkan path independently.** Use the same model, precision and sampler for each paired baseline. Separate host dispatch, GPU work, transfers and synchronization. Include an optimized single-row reference with identical output requirements. Do not equate GEMM throughput, training tokens/s or independent requests with tree verification.
3. **Fix both unit and denominator.** Log attempted cycles, eligible cycles, reached parents, proposals, accepted edges, verified rows, emitted tokens and wall time. Report accepted edges per attempted cycle, progress per target call, emitted tokens per verified row, time to first token, steady output rate and p95 token gaps. A burst of several tokens can conceal a longer wait before the first one.
4. **Control selection bias.** Replay all policies on paired prompts and seeds, then evaluate live policy time over complete requests. For prefix labels, use the actual target draw at the matching output offset. Distinguish teacher-forced agreement, greedy rollout and stochastic rollout. Log disabled paths and calibration misses. Report copy coverage on code, quotation-heavy RAG, repeated prose, novel prose and repeated prefixes with conflicting continuations.
5. **Quantify uncertainty.** Use paired document or repository cluster resampling for BPB and request-level paired resampling for latency. Compute the ratio of summed times for matched outputs in each resample. Report intervals across independent training seeds separately. Set quality and tail-latency tolerances before model selection. An example product gate is a 95% lower confidence bound above 1.05x speed with no more than 5% p95 regression and zero semantic mismatches. The thresholds are proposed for future evaluation.

### 7.2 Release recommendation

For **v3.1**, begin with last-row source retention, a bounded copy chain and a verifier that can decline speculation. Keep existing v2 images readable. Establish whether Witness metadata adds value over a suffix trie before training new gates. Introduce breadth only after the backend's own shared-prefix curve justifies it.

For **v4.0**, compare joint MTP-4 with the detached control at equal training time. If the heads improve target quality but decode poorly, export the trunk alone. If their principal benefit is serving cost, the break-even output volume is

$$
Q_{\rm break}=\frac{\Delta C_{\rm training}+\Delta C_{\rm packaging}}
{c_{\rm ordinary/token}-c_{\rm proposed/token}}
$$

in consistent cost units, with any avoided separate Stage 2 training subtracted from the numerator. A nonpositive per-token saving gives no serving-only payback for positive extra training cost.

The decisive experiment is whether a source index already computed by Kora buys enough **verified output per second** to justify keeping it. That question can be answered without changing the target distribution, training a second model or committing the project to a new weight format.
