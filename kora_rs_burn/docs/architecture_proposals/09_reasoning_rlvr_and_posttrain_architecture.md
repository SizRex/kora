# Reasoning under a fixed weight budget

## Recurrent depth, provenance-aware copying and verifiable reinforcement learning for Kora 510M-A160M

**Kora v3.1 / v4.0 architecture proposal 09**

**Scope** | Full flagship decoder, Stage 3 supervised fine-tuning, Stage 4 policy optimization and autoregressive inference

**Status** | Design study. All costs below are analytical. Quality improvements remain hypotheses.

### Abstract

A short failure trace motivates the design. A problem gives `unit_price = 17` and `quantity = 6`. The assistant writes `subtotal = 17 * 6 = 112`. Later it must use the price, the quantity and the subtotal. Faithfully retrieving the first two strings helps. Faithfully retrieving the third preserves a mistake. Additional internal computation could correct it, yet an outcome-only trainer learns nothing from four different wrong solutions if each earns zero.

This paper separates three decisions that such a trace couples. **A.** How many times should the decoder transform a token before committing to its successor? **B.** Which occurrence of an earlier symbol deserves copy probability? **C.** Which failed trajectories carry reliable information about the next update? Each decision has an independently measurable failure criterion. The design keeps the flagship's 510,419,501 stored parameters in its primary configuration. It spends extra computation, prefix state and verification work explicitly.

The recommended order is to establish a reproducible filtered policy and an efficient sampler, improve the supply of informative groups, calibrate copying on controlled errors, and only then buy more serial depth. A four-pass core reaches exactly 32 block applications. A single-pass fallback remains available throughout. The deciding outcome is strict task success at matched end-to-end cost.

| Decision | New learned parameters | Main incremental cost | Evidence that would justify it |
|---|---:|---|---|
| A. Repeat L4 through L9 | 0 with tied halt weights | 97.94 MFLOPs per extra visit at 1,024 visible positions under ideal top-2 dispatch | Deeper dependency chains improve more than matched-cost sampling or longer answers. |
| B. Track the source of each copied claim | 0 with fixed priors | $8n+4$ scalar FLOPs for a cached row with $n$ sources, plus parsing | Fewer repeated mistakes with intact clean constraint and identifier recall. |
| C. Recover and reuse verified learning signals | 0 in the deployed model | Additional verifier work, full-row reductions, teacher continuations and replay screening | Higher strict accuracy under a fixed training budget, including failed attempts. |

The paper distinguishes code contracts in Section 1, hypotheses in Section 2, proposed mechanisms in Sections 3 through 5, and the evaluation protocol in Sections 6 and 7.

## 1. What the current decoder actually optimizes

### 1.1 Model and notation

All layer indices are zero-based. The baseline is `KoraConfig::flagship_510m(ArchMode::Full, 4096)` with `vstack=false`. The [configuration and parameter census](../../src/config.rs), [decoder](../../src/model.rs), [routing layers](../../src/layers.rs), [experts](../../src/moe.rs) and [memory readers](../../src/memory.rs) specify the following contract.

| Component | Flagship contract | Consequence for this design |
|---|---|---|
| Width and vocabulary | $d=768$, $V=32{,}768$, tied embedding and output weights | Reading out every intermediate exit would cost $2dV$ FLOPs per exit for just the vocabulary projection. |
| Attention | 12 query heads, 4 KV heads, 64 channels per head, gated GQA, QK normalization, partial RoPE | A repeated block revisits the same position. It consumes no extra text position. |
| Streams | Two mHC2 streams, two Canon4 convolutions per block | Both streams and both causal convolution histories participate in recurrence. |
| Feed-forward | Dense L0 and L1 with width 3,168. L2 through L13 each have a shared width of 1,440 and two selected experts of width 864 from 24. | $1{,}440+2(864)=3{,}168$. Expert selection adds conditional capacity within a block. |
| Memory | SkipHashEngram at L1 and L10. SharedSemBank readers at L3, L7 and L10, four heads with $128^2$ addresses each. | A middle pass repeats the L7 read once. The two static injection sites stay outside. |
| Depth paths | Pre-route hidden anchors at L0, L3, L6, L9 and L12. DepthRoute applies at each layer after L0. DepthBackout uses the L3, L6 and L9 anchors. | Loop-local anchor replacement must preserve their physical identities. |
| Readout | Two 32-channel copy heads, Witness, ConfidenceGuard and an optional V5 verification path | The pointer sees one final hidden row per physical token. |

The census counts $510{,}419{,}501-12(24-2)2(768)(864)=160{,}064{,}045$ active parameters per standard pass. It subtracts inactive experts and retains entire lookup tables. It cannot be multiplied by two to recover the decoder's FLOPs. Repeated passes may visit different experts even with identical stored weights. The optional V-stack changes several modules. It is a separate baseline wherever enabled.

Let $x_t$ be the last consumed token and $y_t=x_{t+1}$ the action to predict. $h_t$ denotes the post-backout, final-normalized hidden vector. Write $b_t=\operatorname{softmax}(E h_t)$ for the tied language model with embedding rows $E_v$. All logarithms are natural unless a metric explicitly uses bits. A stop-gradient operator is written $\operatorname{sg}$. The symbols $t$ and $s$ index query and source positions within a sequence. Response-only sums use the corresponding shifted positions starting at the last prompt token.

### 1.2 The copy distribution is part of the policy

The equations here follow [`DualCopyDoc::forward`](../../src/copy.rs), [`ReplayPointer` and `score_policy`](../../src/posttrain.rs), and [`mixture_rows`](../../src/generate.rs). There are three different reasons to distinguish a source position from a token ID.

1. Legal sources satisfy $s\le t$, belong to the same causal document and have a valid predecessor. A BOS query or source is ineligible. A missing source or missing predecessor is ineligible. Self-copy at $s=t$ can be legal.
2. The normalized key comes from $h_{s-1}$. The value and the copied ID come from $h_s$ and $x_s$. This makes the pointer a predictor of the continuation of an earlier context.
3. Different positions can carry the same ID. Their probability masses add before filtering or temperature scaling.

For head $a\in\{0,1\}$ let $q^a,k^a$ include learned per-head RMS gains. On legal entries the raw score is

$$
u^a_{ts} =
\frac{\exp(\operatorname{clip}(\ell_a,\log 0.125,\log 4))}{\sqrt{32}}
 (q^a_t)^\top k^a_{s-1}
 +\beta^a_1 I^1_{ts}+\beta^a_2 I^2_{ts}
 +r^a_t\log(1+t-s)+d^a_t{\bf1}_{t=s}.
$$

$I^1$ indicates $x_t=x_{s-1}$ with a non-BOS predecessor. $I^2$ also requires an available second predecessor and $x_{t-1}=x_{s-2}$. The recency terms use $2\tanh$ of head controls. The self term uses the same range, with a learned scalar for head 1. Initial $(\beta_1,\beta_2)$ pairs are $(1.5,2.0)$ and $(0.25,0.25)$. Both heads can learn different functions.

Let $p^{0,a}_t$ be the masked softmax of $u^a_t$, $N_{t-1}$ the previous legal count and $C_{ts}$ the legal first-order match with an available second predecessor. Missing shifted entries are zero. Witness forms

$$
w^a_{ts}=C_{ts}N_{t-1}p^{0,a}_{t-1,s-1},\qquad
j^a_{ts}=C_{ts}\min\{3,\log(1+w^a_{ts})-\log 2\},
$$

$$
L^a_t=\operatorname{clip}\left(
\log\frac{1+\sum_s w^a_{ts}}{1+\sum_s C_{ts}},-3,3\right),\qquad
\alpha^a_t=\operatorname{softmax}_{\rm legal}(u^a_t+c_a j^a_t).
$$

The lag uses the **raw** prior alignment. There is no recursive feedback of the corrected distribution. This property explains why chunked replay needs one extra query row. Empty rows have zero copy mass and a disabled gate. The head selector $\omega_t$ combines hidden controls, differences in corrected peaks, log sharpness and lift, plus optional V5 terms. Let $g_t$ denote `pre_gate`, which uses both value contexts, a blended peak, the hidden vector, Witness trust, sharpness and optional V5 verification. Define

$$
a_{ts}=\omega_t\alpha^0_{ts}+(1-\omega_t)\alpha^1_{ts},\qquad
m_t(v)=\sum_{s:x_s=v}a_{ts},
$$

$$
f_t=\frac{\operatorname{clip}(\operatorname{sg}(\log\max_v b_t(v)),-12,0)+3}{3},\qquad
\lambda_t={\bf1}_{\rm enabled}\,\sigma(g_t+w_{\rm conf} f_t),
$$

$$
p_t(v)=(1-\lambda_t)b_t(v)+\lambda_t m_t(v).
$$

ConfidenceGuard starts at $w_{\rm conf}=-0.35$. Its feature lies in $[-3,1]$. At initialization, reducing the base peak from log probability $0$ to $-12$ changes the gate logit contribution from $-0.35$ to $+1.05$. A difficult arithmetic decision can therefore favor copying precisely when a recent false number is available. The feature measures base concentration. It has no test of arithmetic validity. Optional V5 computes query-context compatibility and agreement between heads, which can both be high for the same false string.

### 1.3 Stage 3 and Stage 4 use different normalizers

[ChatML construction and the training loop](../../src/posttrain_cli.rs) validate the tokenizer controls. IDs 0 through 7 are respectively BOS, EOS, system, user, assistant, end, `<think>` and `</think>`. The shifted [SFT mask](../../src/posttrain.rs) includes assistant content, both reasoning markers when present and the assistant end marker. It excludes the assistant role marker, user and system content, BOS and EOS. Content validation by itself does not establish a well-formed reasoning span.

For valid assistant targets $M_t$ the full-model Stage 3 objective is

$$
\mathcal L_3=-\frac{\sum_t M_t[\log p_t(y_t)+0.12\log b_t(y_t)]}
 {\max(1,\sum_t M_t)}.
$$

Pointer dropout is off on this path and the z-loss coefficient is zero. Without a pointer the CLI uses masked base CE alone. The extra base loss keeps a learning signal for arithmetic even on a perfectly copyable target. A selected-target copy mass suffices here.

For Stage 4 let $\mathcal S=\{0,\ldots,V-1\}\setminus\{0,2,3,4\}$. The normalized action law at temperature $\tau$ is

$$
\pi_\theta(v\mid x_{\le t})=
\frac{{\bf1}_{v\in\mathcal S}\,p_t(v)^{1/\tau}}
{\sum_{u\in\mathcal S}p_t(u)^{1/\tau}}.
$$

The online CLI uses $\tau=1$ without top-k or nucleus truncation. EOS and end terminate a rollout. Their sampled actions stay in the response mask and are stripped for reward decoding. A length-limited completion is scored on its visible content. The mixture is formed before support restriction. Computing only the chosen mass loses the denominator. The exact implementation scatters duplicate IDs with addition and uses chunked full rows for the normalized law.

`MathReward` validates numeric gold and scores strict equality of parsed values. It accepts a limited terminal answer grammar including standalone numbers, labeled answers and boxed values. A reasoning span, if present, must be one leading pair. Its contents are removed before terminal comparison. The built-in verifier neither proves intermediate equalities nor executes code. The `RewardFn` interface permits other scorers, but structured step evidence will require an extension.

The [Dr.GRPO implementation](../../src/posttrain.rs) centers rewards within each group of $G$ completions. Set $A_i=Y_i-G^{-1}\sum_j Y_j$. A group with equal rewards is removed before replay, KL and optimizer state updates. Define $N$ as the number of **completions** across live groups, $H$ as the configured maximum completion length, $M_{it}$ as the response mask and $\mu$ as the sampling policy. With frozen initial reference $\pi_0$,

$$
\rho_{it}=\exp(\log\pi_\theta(y_{it}\mid x_{\le t})-
                    \operatorname{sg}(\log\mu(y_{it}\mid x_{\le t}))),
$$

$$
S(\rho,A)=\min\{\rho A,\operatorname{clip}(\rho,0.80,1.28)A\},
\qquad
D_{it}=\sum_{v\in\mathcal S}\pi_\theta(v)\log\frac{\pi_\theta(v)}{\pi_0(v)},
$$

$$
\mathcal L_4=\frac{1}{NH}
 \sum_{i,t} M_{it}\left[-S(\rho_{it},A_i)+0.02D_{it}\right].
$$

Defaults are $G=4$ and $H=\min(256,\lfloor\text{context}/2\rfloor)$ in the CLI. The prompt plus $H$ must fit. The loop processes one prompt per attempt, backpropagates singleton replays under the same global denominator and makes one AdamW update for a live group. Reported KL and clipping diagnostics use valid-token means. The bounded retry loop seeks the requested number of updates within $\max(8n,n+16)$ attempts for $n$ requested steps. Retries consume generation budget even when they never produce a gradient. There is no division by group reward standard deviation or realized completion length. With positive KL weight, `full_policy_kl` differentiates through the current full filtered row and detaches the reference. The sampled k3 compatibility path has a different role.

Two implementation details determine what can be learned.

- **Fresh behavior.** Online generation records filtered action log probabilities. `checked_behavior` requires a maximum absolute error strictly below $10^{-4}$ before the update. Thus $\rho$ is effectively one on a fresh single-update batch. The online trace also checks ordered MoE choices over prompt and response-input rows. The derivative of $\rho$ still supplies the policy gradient. Changing the clip threshold alone should have no material effect here.
- **Supplied text.** The `responses` path appends an end token, permits a group size different from the online default and has no recorded behavior scores. The current loop scores these actions under the frozen initial checkpoint. That convention is valid only under a matching collection contract including stopping. Arbitrary successful text cannot provide an exact behavior likelihood.

[DeepSeekMath](https://arxiv.org/abs/2402.03300) motivates group-relative optimization. [Liu et al.](https://arxiv.org/abs/2503.20783) analyze length and difficulty bias. [DAPO](https://arxiv.org/abs/2503.14476) motivates decoupled clipping and dynamic sampling. Kora already implements asymmetric bounds, fixed-horizon normalization, group filtering and full reference KL. The proposal below changes how information reaches that objective.

## 2. Three bottlenecks with distinct predictions

### 2.1 Serial transformations per emitted token

Consider a dependency chain $z_{j+1}=F_j(z_j,c_j)$. In code it might resolve an alias, propagate an index update, evaluate a branch and then select the correct return value. In arithmetic it might convert units, form a subtotal and apply a discount. A query can retrieve many $c_j$ in parallel. When the next lookup depends on the computed value of $z_j$, parallel retrieval alone cannot supply that value.

Kora has 14 sequential block applications per position, each with attention followed by a feed-forward transform. Its two selected experts see the same feed-forward input and contribute to one residual write. They do not execute in sequence. The second mHC2 stream can preserve information, and DepthRoute can shorten paths to earlier features. Neither adds a second round of conditional computation after L13. Generation provides further rounds by emitting text, committing that text to history and paying another decoder step. The ceiling at issue is therefore a **per-token computation budget**. Fourteen blocks impose no theorem about the maximum number of mathematical operations a model can perform.

A diagnostic separates dependency depth from length. Hold the number of operands, prompt length, answer format and symbol frequencies approximately fixed. Compare parallel sums against nested compositions, and independent variable assignments against chains of dependent updates. Stratify by whether the correct answer occurs in the prompt. A serial bottleneck predicts a larger depth benefit on long dependency chains even when the answer is absent. A gain confined to literal retrieval favors a different explanation.

### 2.2 The wrong answer can be the best match

In the opening example, `subtotal =` repeats the two-token context that previously preceded `112`. Both $I^1$ and $I^2$ can fire, and Witness can reinforce the continuation. If the false token occurs $k$ times with equal corrected score $u$ against one correct token with score $v$, their within-head copy odds are $k\exp(u-v)$. With three false occurrences, the correct occurrence needs a score advantage above $\log 3$ just to win the copy component. Agreement between heads can reflect common exposure to the same repeated mistake.

Conversely, an unfamiliar identifier or a signed coefficient can be recovered exactly by the same mechanism. Suppressing all scratchpad copying discards valid variable bindings as well. The discriminating intervention is a matched prefix pair differing in a single verified or refuted intermediate, with the original prompt, target and surrounding syntax unchanged. Measure the next erroneous continuation, the later corrected answer and the source of the probability change.

### 2.3 Sparse rewards and declining exploration

Under conditionally independent binary rollouts with success probability $p$ for a fixed prompt,

$$
P_0=(1-p)^G,\qquad P_G=p^G,\qquad
P_{\rm live}=1-P_0-P_G.
$$

| Success probability $p$ | All wrong, $G=4$ | Live, $G=4$ | Expected groups per live group |
|---:|---:|---:|---:|
| 0.01 | 96.06% | 3.94% | 25.38 |
| 0.05 | 81.45% | 18.55% | 5.39 |
| 0.10 | 65.61% | 34.38% | 2.91 |
| 0.25 | 31.64% | 67.97% | 1.47 |
| 0.50 | 6.25% | 87.50% | 1.14 |

These entries are binomial calculations for fixed $p$. Kora rates require measurement. The reciprocal assumes repeated stationary draws. Averaging $p$ across a heterogeneous dataset before applying the formula can badly overestimate the live fraction. At small $p$, $P_{\rm live}\simeq Gp$. Raising $G$ raises the chance of a mixed group while the expected number of sampled completions per live group stays near $1/p$.

The interaction with the CLI's retry cap is quantitative. For $n=100$ requested updates, 800 attempts at $p=0.01$ would yield only $800(0.039404)\approx31.5$ live groups in expectation before early stopping. A large retry allowance can still end in the CLI's insufficient-active-groups error. Changing a clipping threshold cannot repair this shortage.

For a normalized legal logit perturbation induced by changes $\delta z$ to the pre-softmax scores, entropy has first variation

$$
\delta\mathcal H=-\operatorname{Cov}_{v\sim\pi}(\log\pi(v),\delta z(v)).
$$

Positive updates concentrated on already probable continuations lower entropy. A compact model with few successful strategies may repeatedly reinforce the same template, including copied prefixes. This scale-dependent risk remains a hypothesis. [Cui et al.](https://arxiv.org/abs/2505.22617) study entropy collapse in reasoning RL. The Kora-specific feedback is that failed groups disappear entirely, including their KL terms. The model can keep learning from a narrow band of prompts while hard prompts receive no direct correction. A falling mean entropy on the moving training distribution alone cannot identify collapse. Track a fixed prefix panel, distinct verified solution paths, duplicate completion rate, and the gap between single-sample and multi-sample success.

## 3. Proposal A — Kora-Loop with selective recurrent depth

### 3.1 Spend computation without removing capacity

[Universal Transformers](https://arxiv.org/abs/1807.03819) and [adaptive computation time](https://arxiv.org/abs/1603.08983) motivate tied transformations with learned stopping. [Geiping et al.](https://arxiv.org/abs/2502.05171) study recurrent latent computation in language models. [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) explores token-dependent recursion and KV reuse. Their results do not establish that a pretrained, routed Kora block can iterate stably.

There is relevant negative evidence in the [Kora scale-arena research log](https://github.com/SizRex/kora/blob/93fcfe0/docs/RESEARCH_LOG.md#L548-L563). In the 25M-class, single-seed, 1 GiB comparison, `L1_LoopCore2x` removed 33.31% of stored capacity and reached 0.962462 Mix BPB against 0.947311 for the baseline. This experiment changed capacity during pretraining. The present design retains every physical block and asks whether extra visits after pretraining improve verified reasoning. The earlier result justifies a retention control and a high bar for recurrence.

Let $B_{i:j}$ include all associated routing and memory operations. Let $S=(s_0,s_1)$ denote the full pair of streams. Suppressing prefix state temporarily,

$$
S_t^{(0)}=B_{0:3}(x_{\le t}),\qquad
S_t^{(r)}=B_{4:9}\big(\mathcal E_r(S_t^{(r-1)})\big),\quad
1\le r\le R_t\le4,
$$

$$
h_t=\operatorname{Readout}\big(B_{10:13}(S_t^{(R_t)})\big),\qquad
D_t=4+6R_t+4=14+6(R_t-1).
$$

The four depths are **14, 20, 26 and 32**. Exceeding 32 requires a fifth pass or a different core. The outer blocks, final backout, normalization, vocabulary projection and pointer execute once per token in normal decoding. Extra passes never insert a synthetic token.

### 3.2 A halt controller with no additional weights

An independently learned four-row step table and a scalar affine halt head would add $4d+d+1=3{,}841$ weights. Simply rounding the larger checkpoint to 510M would obscure this change. The primary proposal uses deterministic step embeddings and a learned projection tied to an existing DepthRoute parameter.

Use the three nonconstant rows of a four-channel Walsh basis, repeated 192 times along the feature dimension. Set $e_1=0$ and use the motifs $(+,+,-,-)$, $(+,-,+,-)$ and $(+,-,-,+)$ for $e_2,e_3,e_4$. Each nonzero vector has unit RMS and the three are orthogonal. With $\bar s=0.6s_0+0.4s_1$, define

$$
\mathcal E_1(S)=S,\qquad
\mathcal E_r(S)=
(s_0+\delta_r,s_1+\delta_r),\qquad
\delta_r=0.02\,\operatorname{sg}(\operatorname{RMS}(\bar s))\,e_r\quad(r>1).
$$

The perturbation preserves $s_0-s_1$. Generate the signs from the channel index. The amplitude is a fixed design choice. Force a no-perturbation control to distinguish step information from the effect of recurrence itself.

After each eligible pass $r<4$, reuse the existing **L9** `DepthRoute.query` vector $q_9$ and `identity_logit` scalar $b_9$ (the zero-based `depth[8]` entry). A proposed halt probability is

$$
z_{tr}=\operatorname{RMSNorm}_{\rm unit}(0.6s_{0,t}^{(r)}+0.4s_{1,t}^{(r)}),
\qquad
p^{\rm halt}_{tr}=\sigma\left(q_9^\top z_{tr}+b_9-2.2+0.5(r-1)\right).
$$

The offset centers the initialization of the existing identity logit. Both learned quantities remain the same parameter objects used by DepthRoute. They receive auxiliary gradients during Stage 3. The increasing prior probability of halting is fixed. Tying the gate introduces interference with anchor selection, so one-pass retention and anchor entropy are primary diagnostics.

Eligibility is a deterministic function of the consumed prefix. Initially allow extra passes only inside an assistant reasoning span, starting on the row consuming `<think>` and ending before the row consuming `</think>`. A second arm also permits the assistant opening row for a user problem containing an equation, and assistant rows immediately following a completed arithmetic operator or assignment delimiter. Use a tokenizer-aware finite-state scan of the decoded prefix, including partial byte sequences. The same scanner supplies Proposal B. Role text in user content cannot switch the assistant state. A malformed span loses extra computation until the next validated role boundary.

An ineligible row uses $R_t=1$. An eligible row stops at the first $p^{\rm halt}_{tr}\ge 0.5$, at the configured pass cap, or when the remaining extra-pass budget reaches zero. The fourth pass is mandatory exit. Subtract one budget unit for each extra pass and reset the budget per response. Training and replay must reconstruct the same deterministic scan. A fixed per-position cap is the initial parallel training implementation. A shared response budget adds a serial prefix dependency and requires an ordered scan or recorded, validated execution schedule.

### 3.3 Define the recurrent state before implementing the loop

The full-sequence forward and [cached decoder](../../src/kv_cache.rs) must denote the same causal function. A second call to an ordinary cache append would advance sequence time and corrupt both RoPE and Canon4. Use the following semantics.

| State | Within a repeated visit | What survives when the token exits |
|---|---|---|
| mHC2 and position | Feed both output streams back to L4. Keep document-relative position, RoPE and token identity fixed. | Send the selected stream pair to L10 once. |
| Hidden anchors | Start each visit from immutable L0 and L3. Rebuild L6 and L9 in their physical slots. In base mode insert the current anchor before routing. In V4 mode route first. | Pass the final visit's L6 and L9 anchors to the suffix. Append L12 normally. DepthBackout still reads L3, L6 and L9. |
| Value anchors | Keep V0 in base mode. In V4 retain V0 and V3 and regenerate V6 on each visit for later layers. | Keep one logical V6 for the suffix. Never grow the V4 anchor count. |
| Semantic and expert state | Use the physical L7 reader and its original load state. Recompute the shortlist and top four. Select two experts anew at every routed visit using the physical layer's bias. | Accumulate training counts per physical site over valid visits. Normalize by that site's valid visit count. Freeze load state during rollout and replay. |
| GQA and Canon4 | Address each core layer by physical layer, visit and document position. Keep rotated keys, mixed values and both normalized pre-convolution inputs. | Store each actual visit once. Reuse shallower history by the rule below. |
| Pointer | Do no copy computation during core recurrence. | Append a single shifted key, value and raw Witness row after the final suffix. |

For a query at $(t,r,\ell)$ and previous position $s<t$ define $j(s,r)=\min(r,R_s)$. Fetch $K_{\ell,s}^{j(s,r)}$ and $V_{\ell,s}^{j(s,r)}$. For $s=t$ use the current visit's key and value exactly once. For the two Canon4 convolutions apply the same map to each legal lag $s=t-1,t-2,t-3$ of its own normalized input. A shallow prompt token is therefore visible to all visits. A deep token queried on an early pass exposes only its matching earlier visit. The rule is a modeling choice. Using the last available visit even on early passes would define a different model.

A causal construction follows by induction. All rows at positions below $t$ have finalized $R_s$ and histories. The current row's next visit depends only on these histories and its own earlier visit. No future halt decision enters the lookup. In a pass-major teacher-forced implementation without a shared budget, a missing visit can alias its predecessor as soon as the token halts. In backward propagation, gradients from every alias must sum into the original visit. Never detach a training alias merely because the inference cache detaches rows.

Use position-to-visit indices or compact per-visit buffers. A dense implementation may carry forward inactive rows for correctness, but cannot count an executed masked matrix product as saved compute. Reset all visit histories, role state and budget at the appropriate document or response boundaries. Rebuild on context eviction unless the retained state is provably equivalent to recomputing the new window. Prefix sharing across rollouts requires immutable prompt state and independent suffix writes.

### 3.4 How the gate learns

Start from the full checkpoint with forced $R=1$. Introduce a second pass on selected assistant rows in Stage 3, then increase the cap to four. Retain one-pass examples in every phase. A concrete starting mix is half single-pass and half eligible, with the eligible cap drawn uniformly from the enabled depths above one. This exposes the suffix to multiple entrance distributions before allowing hard exits.

On a small fixed fraction of teacher-forced positions, branch from an identical cached prefix, force every reachable exit $j$, and compute the normal suffix and mixture for the known next target. Earlier tokens keep their actual visit histories. Use the resulting detached exit losses $\ell_{tj}=-\log p^{(j)}_t(y_t)$ to label a cost-sensitive stop decision,

$$
j^*_{tr}=\min\arg\min_{r\le j\le R_{\max}}
 \left[\operatorname{sg}(\ell_{tj})+\kappa(j-r)\right],\qquad
b^*_{tr}={\bf1}_{j^*_{tr}=r}.
$$

With $\kappa=0.02$ nats per extra pass as an initial price, minimize $\mathcal L_3+\eta_{\rm halt}\operatorname{mean}\operatorname{BCE}(p^{\rm halt}_{tr},b^*_{tr})$ over probed reachable decisions, starting at $\eta_{\rm halt}=0.05$. The BCE mean is zero if no position is probed. Keep targets and branch outcomes outside the causal features. A gold token may supervise a decision only after the forward pass. Full exit probes add up to three suffixes, vocabulary projections and pointer reads per probed row plus any unexecuted core passes. Budget them separately.

For Stage 4 use deterministic thresholding and gradients through the realized branch only. Freeze the shared controller weights initially. Upstream hidden states can still move a decision boundary. Recompute each policy's own decisions when scoring that policy. Log near-threshold frequencies and route disagreement for repeated scoring of identical weights. A stochastic controller would require logging and scoring latent decisions or exactly marginalizing them. Token probabilities conditional on an unrecorded random depth would invalidate the proposed replay ratios.

The exit target is local. Better next-token loss can coexist with worse downstream plans. Compare its decisions with strict final success under fixed depths, and reject the controller if a fixed-depth or random matched-cost schedule performs as well. Other failures include growing stream RMS, repeated routes with vanishing state changes, semantic key collapse, and forgetting the one-pass path. Track per-visit RMS, cosine change, expert overlap, L7 key diversity, and held-out single-pass loss. Reduce the cap or revert to one pass when these regressions persist.

### 3.5 Compute ledger

Count one multiply-accumulate as two FLOPs. The ledger counts major linear maps, attention contractions, the depth anchor dot products and weighted sums, and semantic score and value contractions. It excludes norms, elementwise activations, softmax, masking, embedding lookups, sorting, dispatch, bias additions and kernel padding. It describes one ideal incremental row with $n$ visible positions including the current position. It is reproducible arithmetic for a specified operator set. Backend work can be much larger.

Let $g=4(64)=256$, $h_q=12$, $E_c=24$, $f=3{,}168$. For one routed block, the fixed contraction cost is

$$
F_b=2(2d^2+2dg+dh_q)+4df+2dE_c+2(16d)
  =12{,}957{,}696.
$$

These terms account for Q/K/V/output and per-head gating, the shared and selected ReLU-squared paths, the router and two mHC2 projections. QK and probability-value contractions add $4dn$. A dense block omits $2dE_c$. For a base semantic site with $a=4$ heads, key width $k=32$, side $N_s=128$ and value width $v=128$,

$$
F_s=2[2dak+aN_s(2k+16)+4av+avd+(d+av)]
=1{,}268{,}224.
$$

The middle term includes the 16-dimensional XOR scoring code. Each base DepthRoute with $k_\ell$ available anchors contributes $4dk_\ell$ under this convention. The six core counts are $(2,2,3,3,3,4)$. Across L1 through L13 their sum is 39. Thus an **additional** visit costs

$$
C(n)=6F_b+F_s+4d(17)+24dn
=79{,}066{,}624+18{,}432n.
$$

For comparison the two static sites cost $F_e=4[128d+(d+128)]$. A cached pointer row costs $F_p(n)=2[3(64)d+4d+(d+65)]+256n$ for the projections, controls, gate and two 32-dimensional heads' score and value products. With cached raw Witness history,

$$
F_1(n)=14F_b-4dE_c+3F_s+4d(39)+F_e+2dV+F_p(n)+56dn
=236{,}289{,}666+43{,}264n.
$$

$$
F_R(n)=F_1(n)+(R-1)C(n).
$$

| Passes $R$ | Block visits | At 1,024 positions, MFLOPs | At 4,096 positions, MFLOPs | Relative to $R=1$ at 4,096 |
|---:|---:|---:|---:|---:|
| 1 | 14 | 280.59 | 413.50 | 1.000 |
| 2 | 20 | 378.53 | 568.06 | 1.374 |
| 3 | 26 | 476.47 | 722.63 | 1.748 |
| 4 | 32 | 574.41 | 877.19 | 2.121 |

A tied gate adds $2d=1{,}536$ dot-product FLOPs per evaluated decision, at most three. Step injection takes two vector additions plus the common shift construction. The table excludes these small terms. If a fraction $f_{\rm elig}$ of comparable rows is eligible and their mean pass count is $\bar R$, the mean increment is $f_{\rm elig}(\bar R-1)C(n)$. At 1,024 positions, one extra visit on a quarter of rows adds 24.49 MFLOPs per row, about 8.73%. For variable lengths use $\sum_t(R_t-1)C(n_t)$ directly, since long prefixes may attract extra passes.

**Dispatch can dominate.** [`RoutedExperts::forward`](../../src/moe.rs) evaluates all 24 experts before weighting on the small-row branch $M\le256$, where $M$ is the flattened row count. The excess per routed block is $4d(24-2)864=58{,}392{,}576$ FLOPs per row. Six such blocks add 350,355,456 FLOPs above $C(n)$ for each extra visit. At $n=1{,}024$ that makes a singleton visit about 448.30 MFLOPs. Larger routed batches also have padding. For the inspected packed path, $w=32\lceil\lceil2M/24\rceil/32\rceil$ and the allocated expert rows are $w(\lceil2M/w\rceil+23)$. Profile issued work and gather overhead before trusting the ideal ratios. Compaction that crosses the small-row boundary can make a selective model slower.

**Cache budget.** One extra core visit stores $6(2)(4)(64)=3{,}072$ K/V elements per visited position. For element size $b$ bytes the incremental payload is

$$
\Delta B_{\rm KV}=3{,}072 b\sum_{t=1}^{T}(R_t-1).
$$

At $T=4{,}096$, one extra visit everywhere costs 24 MiB at two bytes or 48 MiB at FP32. Three cost 72 or 144 MiB. The base 14-layer GQA payload is 56 or 112 MiB, respectively, and the two pointer K/V projections add 1 or 2 MiB. This reproduces the 59,768,832-byte two-byte base payload. The two-byte case is a storage scenario. FP32 replay needs its own accounting. Two three-lag Canon histories across 18 extra virtual layers add at most $18(2)(3)d=82{,}944$ elements, 324 KiB at FP32. Raw pointer history, maps, allocator capacity and training activations are additional. Parameter sharing saves neither activations nor optimizer-time recomputation.

## 4. Proposal B — Think-scoped DualCopyDoc and anti-echo calibration

### 4.1 Track claims at their source

[Pointer-generator networks](https://aclanthology.org/P17-1099/) provide the mixture precedent. The new variable here is **provenance at prediction time**. The first implementation adds no pointer head, no learned verifier and no trainable scalar. It augments the two existing heads with fixed, ablatable priors and fine-tunes their existing controls.

Build a role-aware prefix scanner with three independent pieces of state.

- **Role and phase.** Process control IDs, respecting document boundaries and validated ChatML turns. Interpret reasoning tags only in an assistant turn. Record which turn supplied each token. Treat system text, old turns, delimiters and ambiguous fragments as neutral. A user quoting a tag cannot activate a reasoning phase. On missing left context, remain neutral until an unambiguous boundary. A closed span stays identifiable as a source after its closing tag.
- **Source class.** Within the current problem, distinguish a user constraint $U$, an unresolved scratchpad claim $T^?$, a checked claim $T^+$, a refuted claim $T^-$ and an ordinary source $O$. Restrict $U$ to identified problem literals or declarations in a supported input grammar. A user guess, quotation or misleading worked example has no automatic authority. Keep free-form problem extraction as a separate ablation.
- **Evidence time.** Record the byte span, token span, binding version and first position at which the evidence is complete. A bounded parser may certify an exact rational equality built from available operands, a unit-preserving conversion, or a supported immutable assignment. Unsupported syntax, overflow, unknown aliases and ambiguous units yield unknown. A failed parse supplies no evidence of falsehood.

Classify the emitted ID at $s$, even though its key comes from $s-1$. An equation closing at $e$ can change the class of an earlier result token only for queries $t\ge e$. For a correction, retain the original refuted span and version the new binding. Relabel the result span alone when the premises are valid. A BPE token crossing a disputed boundary receives the conservative neutral class. Only prefix-visible inputs to the parser are allowed. The gold answer, future delimiters, hidden tests and the result of a later rollout are unavailable to the decoder.

For the running example, `17` and `6` are prompt facts in a supported schema. In `subtotal = 17 * 6 = 112` the emitted result starts unresolved. A completed line makes it refutable by exact arithmetic. A later `subtotal = 102` can acquire positive evidence when it is tied to the same checked product. This mechanism cannot prevent the first erroneous token by inspecting its future suffix.

### 4.2 Modify both source odds and total copy probability

Let $c_{ts}$ be the source class as known at $t$, and let $q_t$ now denote the query **phase** (work or answer), distinguished from a head query $q^a_t$. Define normalized age $d_{ts}=\log(1+t-s)/\log(4097)$ for the 4K preset. The following constants are starting hypotheses in logit units. They apply to assistant prediction rows only.

| Source class | Work intercept | Answer intercept | Age slope | Gate evidence, work | Gate evidence, answer |
|---|---:|---:|---:|---:|---:|
| $U$ | +0.50 | +0.35 | +0.50 | +0.20 | +0.10 |
| $T^+$ | +0.25 | +0.55 | +0.10 | +0.10 | +0.25 |
| $T^?$ | -0.15 | -0.65 | -0.20 | -0.10 | -0.50 |
| $T^-$ | -3.00 | -4.00 | 0 | -2.00 | -3.00 |
| $O$ | 0 | 0 | 0 | 0 | 0 |

Apply a common scale $\xi\in[0,1]$ to all entries. Let $B_{qc},D_c,W_{qc}$ denote the table columns. For legal sources set

$$
\tilde u^a_{ts}=u^a_{ts}+\xi(B_{q_t c_{ts}}+D_{c_{ts}}d_{ts}).
$$

The positive user slope compensates for learned recency decay over distance. It can overcompensate, which is why the slope is ablated separately. Recompute the raw alignment, Witness, corrected heads, contexts, peaks, sharpness, lifts, V5 terms and blend from these scores. The raw predecessor must use $c_{t-1,s-1}$, never today's reclassification of yesterday's evidence. This applies also to the extra row at a replay chunk boundary.

Write $\tilde a_{ts}$ for the new blended alignment and $\tilde g_t$ for the corresponding ordinary pre-gate. Add a row correction

$$
\Delta g_t=\xi\sum_{s}\tilde a_{ts} W_{q_t c_{ts}},\qquad
\tilde\lambda_t={\bf1}_{\rm enabled}\,
\sigma(\tilde g_t+\Delta g_t+w_{\rm conf}f_t).
$$

Then $\tilde m_t(v)=\sum_{s:x_s=v}\tilde a_{ts}$ and $\tilde p_t=(1-\tilde\lambda_t)b_t+\tilde\lambda_t\tilde m_t$. Keep the original legal mask, support filter, disabled-row fallback and detached ConfidenceGuard. For $\xi=0$ bypass the adjustment and recover the original pointer. The changes preserve normalization because each nonempty head still sums to one and the gate remains a convex weight.

**Why two changes?** Holding Witness and other statistics fixed, an equally recent user fact gains a factor $\exp(0.35+4)\approx77.5$ in raw answer-phase odds over a refuted claim at zero normalized age. Witness and the head blend can change the final odds. When *all* legal sources share the same false classification, a uniform negative score shift cancels in softmax. The explicit gate correction then subtracts 3 from the answer-phase logit at full scale, multiplying its odds by $\exp(-3)\approx0.050$ relative to the same adjusted pointer without that correction. This transfers probability to the base model even with no better source. If the correct answer is already present in both prompt and scratchpad, suppressing the entire vocabulary ID would instead discard legitimate mass.

### 4.3 Calibrate against paired mistakes

Construct training pairs from checked traces. Preserve an exact clean prefix and create one controlled error in a result span, keeping the task and correct continuation fixed where that continuation remains coherent. When coherence requires a correction, supply an explicit valid correction before the answer. Mask the injected erroneous targets out of SFT. Never train the model to emit the corruption. Keep a separate set of correct repetitions, signed constants, duplicate IDs across roles, long identifiers and legitimate mutable assignments.

For an audited next action $y_t$ let $B_t$ be the set of refuted source positions whose IDs conflict with the correct continuation. Define $\mathcal I$ only where the bad continuation is distinguishable at the token level. A proposed auxiliary loss is

$$
e_t=\tilde\lambda_t\sum_{s\in B_t}\tilde a_{ts},\qquad
\mathcal L_{\rm echo}=
-\frac{1}{\max(1,|\mathcal I|)}
 \sum_{t\in\mathcal I}\log\max(10^{-6},1-e_t).
$$

Use $\mathcal L_3+0.05\mathcal L_{\rm echo}$ as an initial experiment. This loss uses labels solely for supervision. If the competing strings share a first token, supervise the first distinguishable position. For complete numeric spans report the product of conditional probabilities along each candidate string, including a terminating delimiter to disambiguate prefixes. The ordinary mixture CE on clean examples and the base anchor remain active. A model can evade this loss by shutting off copying. Reject that outcome if identifier reconstruction or constraint recall degrades.

Measure the posterior copy contribution for an allowed realized action as

$$
P(\mathrm{copy},c\mid y_t,x_{\le t})=
\frac{\tilde\lambda_t\sum_{s:x_s=y_t,\ c_{ts}=c}\tilde a_{ts}}
{\tilde p_t(y_t)}.
$$

At unit temperature the common support normalizer cancels for allowed actions. This statistic is a component attribution and does not prove causal reliance. A paired intervention that disables one source class while recomputing the entire pointer gives complementary evidence.

### 4.4 Cost and failure boundaries

The primary variant adds **zero trainable parameters**. The five rows contain 25 fixed constants, or 100 bytes if represented explicitly in FP32. Fold $\xi$ and the age normalization into them. For $n$ visible positions, evaluate the affine score offset once per source and add it to both heads. This is $4n$ scalar FLOPs. Two per-head weighted evidence reductions use $4n$ more under the multiply-accumulate convention. A final blend and gate addition require four more with existing head weights. The incremental ledger is $8n+4$, or 32,772 FLOPs at 4,096 positions, excluding lookups, parser work and the auxiliary loss. Reconstructing a raw lag row can add another $4n$ where it is unavailable. Shared score buffers avoid a second attention matrix.

One possible representation uses a byte per role/class, a 16-bit evidence position and a byte for state flags, or 16 KiB for 4,096 sources before binding and event records. Positions with multiple changes need a time-ordered event list. Replay expands only the current chunk and its raw predecessor. A full dense class history would cost $T^2$ bytes even at one byte per pair. If these fixed rules are replaced with learned table entries, the same parameterization adds 25 stored scalars and requires an explicit new checkpoint contract.

The most serious failure is **verification leakage**. A full-sequence parser labeling every row from the final trace would appear to improve teacher-forced loss while misrepresenting live decoding. A second failure is false authority. A syntactically valid calculation using the wrong quantities can be arithmetically correct. Restrict positive evidence to its checked scope, abstain on ambiguous binding changes, and report both checker coverage and false-certification rate. A third failure is hidden-state echo. Even $\tilde\lambda=0$ cannot erase a wrong value stored in the trunk. Track the base-only wrong-span likelihood alongside the mixture to determine whether further pointer work can help.

## 5. Proposal C — Dr.GRPO v2 for sparse verifiable rewards

The objective is to increase **verified learning signal per unit of collection and replay cost**. A higher update count can arise from easier prompts, invented partial credit or repeated old trajectories. Each of these changes the interpretation of a training curve. Keep separate ledgers for fresh binary groups, fresh process-only groups, buffered groups and all skipped attempts.

### 5.1 Choose prompts by expected information yield

Partition training prompts by task family, supported verifier, dependency depth and coarse length. Maintain discounted success and failure counts $s_b,f_b$ for bucket $b$ using **all fresh attempts**, including zero-variance groups. For example, multiply both counts by 0.98 at each scheduling window before adding new outcomes. Use a beta posterior with parameters $a_b=1+s_b$, $b_b=1+f_b$. If $(x)_G$ denotes a rising factorial, the posterior predictive live rate under a common within-bucket Bernoulli parameter is

$$
\hat L_b=1-\frac{(a_b)_G+(b_b)_G}{(a_b+b_b)_G}.
$$

With sparse evidence the posterior shrinks extreme estimates. Within-bucket heterogeneity can still distort the prediction. Monitor calibration against observed live groups, split heterogeneous buckets and switch to empirical group rates once enough groups exist. In particular, a bucket made of half impossible and half trivial prompts can have average success 0.5 and zero mixed groups.

Let $q_b$ be a fixed target training mixture and $\hat C_b>0$ the recent mean collection plus verification cost per group. With $\epsilon=0.2$ as a starting exploration fraction, use

$$
w_b=\frac{q_b\hat L_b}{\hat C_b},\qquad
P(b)=\epsilon q_b+(1-\epsilon)\frac{w_b}{\sum_j w_j}.
$$

Fall back to $q$ when the score sum vanishes. Sample without replacement within a window if possible. Use a separate quota for valid but poorly covered hard families. After enabling process checks, count the empirically rescued fraction of all-wrong groups separately and add its disjoint probability to $\hat L_b$ for scheduling only. Never feed partial credit into the binary success posterior.

This is a curriculum with a deliberately changed prompt distribution. Report performance on the fixed target mixture. Multiplying an action ratio by itself cannot correct prompt selection. If estimating a target-mixture expectation from sampled prompts, the additional factor is $q_b/P(b)$, and live-group selection still changes the estimand. Keep a fixed-attempt or fixed-token comparison against uniform sampling. Bounded retries should stop at the generation budget even if the desired update count is missed.

### 5.2 Recover signal from a subset of all-wrong groups

[Process supervision](https://arxiv.org/abs/2305.20050) motivates evaluating intermediate steps. [Math-Shepherd](https://arxiv.org/abs/2312.08935) investigates automatic step supervision, and [STaR](https://arxiv.org/abs/2203.14465) provides a precedent for using a model's own verified reasoning. The following proposal limits credit to task-specific milestones and uses a frozen copy of Kora as a continuation teacher.

**Symbolic evidence.** A training task may supply a checked dependency graph with $K\ge1$ semantic milestones. Define it before inspecting the group's responses. For example, a subtotal followed by a fixed discount has two intermediate quantities if the task asks for the final amount payable. Accept equivalent rational forms and dependency-preserving orderings. Require every credited node to name previously available operands and have a checked relation to the task. Count it once. Unsupported language, irrelevant true identities, duplicate equations, and arithmetic on unsupported premises earn no milestone. A free-form numeric gold string alone supplies no graph.

For code, begin with a bounded language of immutable expressions and independently specified input-output subgoals. A test of a final program alone cannot locate a valid step. Code execution, if introduced separately, needs an isolated evaluator with limits and withheld cases. The present Rust math path provides no such evaluator. Until the evaluator exists, use a static expression interpreter for the restricted tasks and report general code results separately as unavailable.

Let $c_{ij}\in\{0,1\}$ indicate a certified milestone $j$ in response $i$. Record the endpoint $e_{ij}$ at its first conclusive check. For a missed milestone use the end of its designated attempt, or the end of the response if it is never attempted. For an explicitly corrected binding, apply a predeclared rule to the final valid version and record that version's endpoint. Count only milestones whose prerequisites hold. A verifier infrastructure error invalidates a group. A model's invalid expression earns zero under a supported schema. If the task lacks a reliable schema, abstain from process credit for the whole group.

**Self-distilled process value.** A checked intermediate can still be a poor route to a final solution. For a certified prefix $z_{ij}$, sample $M$ independent suffixes from the frozen initial policy $\pi_0$, with the same remaining horizon, stopping rules, filtered mixture and compute cap. Reconstruct the full response and apply only the strict terminal verifier $Y$. The teacher never sees gold. For a fixed $M=2$ pilot, define

$$
\hat v_{ij}=\frac{1+\sum_{m=1}^{M}Y(z_{ij}\Vert u_m)}{M+2},\qquad
u_{ij}=c_{ij}\left[(1-\gamma)+\gamma\operatorname{sg}(\hat v_{ij})\right],
\quad \gamma=0.25.
$$

Here $u_m$ denotes a sampled suffix. The smoothed estimate measures recoverability under that teacher and remaining budget. It has no authority to certify a false step. A frozen snapshot makes the reward stationary during a replay window. Memoize identical token prefixes with the teacher, schema, budget and policy version in the key. Cache the scalar labels for the entire group. A weak teacher can underrate a novel correct approach, so keep $\gamma=0$ as the symbolic control.

Apply teacher scoring to a predetermined subset of eligible groups, for example one in 16 by a stable prompt assignment, only after finding at least one symbolic contrast. Price all certified prefixes in that group before collection. If the budget cannot cover the full comparison, use $\gamma=0$ for the entire group. Shared identical prefixes must share the same estimate. Avoid random positive advantages due solely to Monte Carlo noise by enabling a channel only if the corresponding binary certifications vary across the group. The resulting soft step rewards are distilled into the student through its policy loss. There is no separate learned reward head or inference-time teacher.

**Assign credit to decisions that could affect a check.** Preserve ordinary centered binary advantages whenever $0<\sum_iY_i<G$. Skip unanimous success. On unanimous failure define $J=\{j : \min_i c_{ij}<\max_i c_{ij}\}$ and $\bar u_j=G^{-1}\sum_i u_{ij}$. Let $t$ now denote the one-based response action index, including any terminal stop. For a valid row set

$$
A_{it}=
\begin{cases}
Y_i-\bar Y & 0<\sum_iY_i<G,\\
\displaystyle\frac{\alpha}{K}\sum_{j\in J}
 {\bf1}_{t\le e_{ij}}(u_{ij}-\bar u_j) & \sum_iY_i=0,\quad |J|>0,\\
0 & \text{otherwise},
\end{cases}
\qquad \alpha=0.20.
$$

Use $\alpha/K$ even when only one milestone varies. The process term is bounded in absolute value by 0.20 per action. A completed step cannot directly reinforce a later wrong answer through that step's advantage. The centering is per milestone before the causal masks. The masked token advantages need not sum to zero at a common time index. This is an explicitly shaped surrogate with a return-to-go convention. It does not claim an unbiased gradient of binary task accuracy.

**Worked group.** Suppose $G=4$, $K=2$, all answers fail, $\gamma=0$, and the milestone rows are $(0,0),(1,0),(1,0),(1,1)$. Their column means are $0.75$ and $0.25$. Before both checks, the four advantages are $(-0.10,0,0,+0.10)$. After the first check in each response and before the second they are $(-0.025,-0.025,-0.025,+0.075)$ where those intervals exist. After both checks the process advantage is zero. The logged strict reward remains zero for all four trajectories.

A group is live only when its valid advantage tensor contains a nonzero entry. If all attempts are indistinguishable, no scheme based on those observations can infer which was better. Skip it completely, record why, and allocate future effort to easier prerequisite tasks or new verified supervision. Supplying a fabricated variance would undermine the meaning of RLVR.

### 5.3 Preserve exploratory choices with an entropy floor

An unconstrained entropy bonus can reward noise in copied constants and deterministic output syntax. Apply a one-sided floor on a subset of assistant reasoning rows defined only from the prefix and frozen reference. Let $U_{\mathcal S}$ be uniform on the 32,764 allowed IDs. For each filtered policy row,

$$
\mathcal H_t=-\sum_{v\in\mathcal S}\pi_\theta(v)\log\pi_\theta(v),\qquad
D_{\rm KL}(\pi_\theta\Vert U_{\mathcal S})=\log|\mathcal S|-\mathcal H_t.
$$

Start with $h_t^*=\min(1.5,0.7\operatorname{sg}(\mathcal H^0_t))$ nats where $\mathcal H^0_t$ is the frozen reference entropy on the **same prefix**. Set $I_t=1$ inside an assistant reasoning span when $\mathcal H^0_t\ge1$ nat and the prefix parser is outside a recognized literal or required delimiter. Otherwise $I_t=0$. Define

$$
P_t=\frac{I_t}{2}
\left[D_{\rm KL}(\pi_\theta\Vert U_{\mathcal S})
 -(\log|\mathcal S|-h_t^*)\right]_+^2
=\frac{I_t}{2}[h_t^*-\mathcal H_t]_+^2 .
$$

This term is a soft penalty. It supplies zero gradient above the floor and cannot guarantee a lower bound. Reference KL remains a separate constraint on *which* actions receive mass. Identical entropies can hide a complete change in action preferences. Use the same FP32 legal log rows as `full_policy_kl`. Exclude padding and forbidden IDs before arithmetic to avoid undefined products. If reference KL is disabled for an ablation, a reference-relative floor still requires reference rows.

The new loss over complete live groups is

$$
\mathcal L_{4v2}=\frac{1}{NH}
 \sum_{i,t} M_{it}
 \left[-S(\rho_{it},\operatorname{sg}(A_{it}))+
        \beta D_{it}+\eta_H P_{it}\right],
\quad \beta=0.02,\quad\eta_H=0.01.
$$

All new coefficients are proposed pilot settings. The loss retains valid-token KL and floor terms on a live response even after the last credited step. No such terms survive an entirely skipped group. Increasing $\eta_H$ can induce purposeless branching, longer traces or repeated opening tags. Monitor near-duplicate rationales, lengths, repeated reasoning markers, strict success and entropy by source class. If semantic diversity falls while token entropy rises, reject the intervention.

### 5.4 Verified whole-group replay with exact action ratios

[Proximal policy optimization](https://arxiv.org/abs/1707.06347) motivates a clipped surrogate. [Mao et al.](https://arxiv.org/abs/2606.01281) investigate prioritized off-policy reuse for ineffective RLVR groups. The conservative first Kora design retains complete, recently collected **mixed terminal** groups. This means at least one verified success and at least one failure sampled together under the same behavior policy. Process-only groups remain fresh in the first version. Keeping winners alone destroys the original comparison.

**Admission.** Store exact prompt and completion IDs, group identity and size, position masks, actual EOS/end/truncation reason, $H$, per-action FP32 $\log\mu$, reward evidence, sampler and tokenizer identity, model and load-state version, verifier version, role scanner, loop schedule and dispatch settings. Store the result of the fresh parity audit and a trace digest with retrievable route information for diagnosis. Reject non-finite scores, synthetic stop substitutions, incomplete groups and unknown behavior. Never reconstruct sampled IDs by re-tokenizing text. Keep raw supplied responses without proven provenance in the supervised data path.

For each sampled action on its original prefix use

$$
\Delta_{it}=\log\pi_\theta(y_{it}\mid x_{\le t})-\log\mu_{it},\qquad
\rho_{it}=\exp(\Delta_{it}),\qquad
\bar\rho_{it}=\exp\left[\operatorname{clip}(\Delta_{it},\log0.8,\log1.28)\right].
$$

Apply the mask **before** subtraction. Require the same legal support, mixture semantics and sampling transform. $\mu$ can vary between buffer entries. The reference $\pi_0$ remains fixed across entries. The numerator is a fresh evaluation of the current model, including its own copy gate, recurrence decisions and normalization. Store the original log probabilities as detached values. Do not compare a stale trajectory to a changed policy with the fresh $10^{-4}$ equality test. That test applies at admission under identical behavior weights.

The exact sign-sensitive implementation is

$$
S(\rho,A)=
\begin{cases}
 A\min(\rho,1.28) & A\ge0,\\
 A\max(\rho,0.80) & A<0 .
\end{cases}
$$

For example, $\rho=1.6$ and $A=0.5$ give a gain of $0.64$. At the same ratio and $A=-0.5$ the gain is $-0.8$. Replacing $\rho$ by $\bar\rho$ in both branches would incorrectly cap that negative term. Compute the effective log bound before exponentiating where clipping applies. For the unbounded branch reject stale or non-finite groups before computing the loss. Do not silently clamp bad data.

**What is exact?** The conditional action ratio and the stated clipping operation are exact given faithful behavior scores. At a fixed prompt, the full likelihood ratio of an independent sampled group under a common stopping protocol would be

$$
W_g=\exp\left(\sum_{i=1}^{G}\sum_{t:M_{it}=1}\Delta_{it}\right).
$$

This product can have extreme variance. The proposed loss uses local conditional ratios on behavior prefixes. It omits the prefix occupancy correction and conditions on buffer admission, age, curriculum and clipping. A replay distribution conditioned on successful groups is also a different group distribution. The resulting update is intentionally biased. Calling it unbiased off-policy recovery of the online objective would be incorrect.

**Reuse controls.** Use a 1,024-group FIFO capacity, sample uniformly among eligible groups, expire after 16 optimizer updates, and allow at most one reuse. For every three fresh live groups allow at most one replay group of the same $G$. Pool them under a single $NH$ denominator if updating jointly. This caps replay at one quarter of active samples. When insufficient fresh groups exist, wait for the next collection window or update on the available fresh groups alone. No replay-only momentum step follows an empty collection window.

Check the whole group before accepting its gradients. For $n_g$ valid actions use the diagnostics

$$
\operatorname{ESS}_{\rm token}=
\frac{(\sum_{it}\rho_{it})^2}{\sum_{it}\rho_{it}^2},\qquad
f_{\rm clip}=\frac{1}{n_g}\sum_{it}{\bf1}_{\rho_{it}\notin[0.8,1.28]},
$$

where sums include valid actions only. As conservative starting filters require $\max|\Delta|\le\log 4$, $\operatorname{ESS}_{\rm token}/n_g\ge0.8$ and $f_{\rm clip}\le0.2$. Also report the distribution of sequence log-ratio sums. Token ESS is a heuristic because neighboring actions are correlated. An entire sequence can drift even when its individual ratios look benign. Flush entries on tokenizer, verifier, support, role parser or loop-protocol changes. Recheck strict rewards before reuse. A changed reward under the same verifier version is a reproducibility failure.

To retain singleton backward memory, score stale groups without gradients for the acceptance decision, finalize $N$, then recompute accepted samples with gradients under unchanged weights. Count the screening forward and rejection rate in the budget. The new mixed batch requires a matched fresh-only accumulation control. Otherwise the effect of replay is confounded with a change in optimizer noise.

### 5.5 Post-training resource ledger

There are **zero added deployed parameters** in C. The teacher can share the frozen reference checkpoint. Buffer state, reference computation and additional collection remain real costs.

| Item | Cost under the proposed convention |
|---|---|
| Full entropy and reference floor | Reuse the two full log laws. Two weighted reductions cost about $4\lvert\mathcal S\rvert$ multiply-add FLOPs per valid row plus exponentials if probabilities are unavailable. At $G=4,H=256$ the maximum is 134,201,344 FLOPs per group under this convention. |
| Row storage | One FP32 `64 x 32768` chunk is 8 MiB. Two log laws occupy 16 MiB before temporary tensors and autodiff retention. Reduce entropy and KL in the chunk and retain row scalars. |
| Learned policy replay | For a completion of length $L$ after a prompt of length $P$, the trunk scores $P+L-1$ input rows. The LM head projects $L$ response rows per policy. The frozen reference has no backward pass. |
| Replay-only overhead | One admitted buffered group per three fresh groups adds up to one third as many training replays at equal lengths, plus one current-policy screening forward per candidate, including rejected groups. Online collection of that buffered group is saved on reuse. |
| Buffer payload | With $P=512,G=4,H=256$, one shared u32 prompt plus u32 actions and FP32 log probabilities costs $4P+8GH=10{,}240$ bytes per group, or 10 MiB for 1,024 groups. Metadata, route traces and evidence are additional. A short age limit may keep actual occupancy much smaller. |
| Self-distillation | With $M$ teacher samples per certified prefix, additional suffix actions are bounded by $M\sum_{ij:c_{ij}=1}(H-e_{ij})$. With $G=4,K=2,M=2,H=256$ the loose ceiling is 4,096 actions per selected group, plus prefix work. At one group in 16 this is at most 256 extra actions per attempted group on average under balanced assignment. |
| Symbolic checks | Charge parser CPU time, memory, refusals and timeouts separately. Bound expression depth, operation count, integer size and the number of admitted claims. Limit checks to supported deterministic semantics. |

For end-to-end costing, let $F_{\rm tr}(P,L)$ be the current-policy response replay forward, $F_{\rm ref}(P,L)$ the frozen forward and $B_{\rm tr}(P,L)$ the actual backward. Sum these over live completions, plus screening forwards, teacher generation and **all** attempted online rollouts. A provisional estimate $B_{\rm tr}\simeq2F_{\rm tr}$ is useful for large differentiable linear maps only. It excludes recomputation and the different backward costs of routing, pointer scatter and masked reductions. No wall-time speedup follows from that estimate.

## 6. Test-time compute and the order of implementation

### 6.1 Optimize the collection path before scaling depth

The inspected `RolloutSource::collect` builds a full layout on the growing history and calls `online_features` and `mixture_rows`. Only the last row needs the vocabulary prediction, while the feature path revisits the prefix. For $L$ generated actions following $P$ prompt tokens, the number of input rows processed by full-prefix features is

$$
\sum_{j=0}^{L-1}(P+j)=LP+\frac{L(L-1)}{2}.
$$

With $P=512$ and $L=256$ that is 163,712 rows per sample. Incremental decoding needs a 512-row prefill and 255 more rows, 767 total. Four independent full-prefix samples process 654,848 rows. A genuinely shared immutable prefill and four private suffixes need 1,532 rows. Latency also depends on the work per feature row. In particular, single-row dispatch can evaluate all experts, and readbacks, prefix copies, attention length and cache bandwidth differ.

The first systems work should isolate feature recomputation, dense MoE dispatch, router trace projection, pointer mask construction, vocabulary reduction and host sampling. Preserve the FP32 behavior path as an oracle. Extend [`KoraKvCache`](../../src/kv_cache.rs) to expose ordered route and semantic IDs, share the prefill, and isolate per-rollout updates. Capture the selected IDs from the actual expert dispatch to avoid a duplicate router projection. Check prefix equivalence before specializing a two-expert singleton kernel or compacting eligible rows. Changing the model while changing the sampler would make the source of a gain ambiguous.

### 6.2 What an extra pass must beat

At inference, compare three ways of spending a budget. A longer single trajectory can externalize intermediate state. Multiple independent samples can cover different strategies. A recurrent pass can reconsider a decision before it appears in the context. [Snell et al.](https://arxiv.org/abs/2408.03314) motivate difficulty-dependent allocation. Choose the policy using a development split and a fixed cost budget. The production selector has access only to the prompt, generated text and permitted verification signals.

For an incremental response beginning at a scored prefix of length $n_0$, price $L$ decisions as

$$
\mathcal C(L)=\sum_{j=0}^{L-1}
 \left[F_1(n_0+j)+(R_j-1)C(n_0+j)\right].
$$

Charge preceding prefill separately and count the first scored row once. As an illustrative fixed-depth control, take $n_0=1{,}024$ and 128 decisions. The contract in Section 3 gives 36.27 GFLOPs for $R=1$, 48.95 GFLOPs for $R=2$ and 74.33 GFLOPs for $R=4$. The latter two budgets buy 172 and 259 single-pass decisions respectively, before the configured horizon is applied. A 256-token cap truncates the latter comparison. Two 128-decision single-pass samples cost about 72.53 GFLOPs if charged for their first scored rows separately. These comparisons exclude dispatch padding, gate logic, prefill sharing and verifier costs.

Use multiple budget tiers and terminate before starting an extra pass that would exhaust the remaining allowance. Always reserve a minimum answer budget. Record forced exits, unclosed reasoning spans and truncation. For math, report exact-match performance of a specified selector such as plurality over normalized numeric answers with deterministic tie breaking. For code, use only public checks for selection. Report oracle pass@$k$ separately from selected accuracy. Gold-aware selection is an upper bound and cannot serve as deployed inference.

### 6.3 Implementation blueprint for `kora_rs_burn`

The following interfaces describe future changes. They are intentionally ordered so that each step can be disabled independently.

| Order | Location | Proposed contract and invariant |
|---|---|---|
| 1 | [`posttrain_cli.rs`](../../src/posttrain_cli.rs), [`model.rs`](../../src/model.rs), [`moe.rs`](../../src/moe.rs), [`memory.rs`](../../src/memory.rs) | Factor the online feature traversal and main traversal around a shared physical block visit. Return optional route traces from selection itself. Keep ordered MoE pairs and selected semantic addresses by physical site, visit and valid input row. A histogram cannot detect swapped choices. |
| 2 | [`kv_cache.rs`](../../src/kv_cache.rs), [`generate.rs`](../../src/generate.rs) | Add immutable prefill branching and cached behavior collection. Keep FP32 score accumulation and the exact filtered action law. Expose incremental pointer and routing diagnostics without another sample draw. |
| 3 | [`layers.rs`](../../src/layers.rs), [`copy.rs`](../../src/copy.rs), [`posttrain.rs`](../../src/posttrain.rs), generation and KV paths | Introduce one causal role/evidence timeline. Broadcast class features in `DualCopyDoc::forward`, `ReplayPointer::masks/chunk`, `mixture_rows` and `PointerKvState::mixture`. Share raw-lag semantics and the pre-gate adjustment. Keep selected-target CE and duplicate-ID scatter consistent. |
| 4 | [`posttrain_cli.rs`](../../src/posttrain_cli.rs) | Add a structured reward record containing strict outcome, per-milestone status, endpoints, verifier identity and failure reason. Preserve a binary adapter for `MathReward`. Treat new task schemas and restricted code evaluation as explicit opt-ins. |
| 5 | [`posttrain.rs`](../../src/posttrain.rs) | Generalize the scalar advantage interface to a masked $[B,L]$ tensor. Accept scalar expansion for exact backwards compatibility. Compute entropy on the current and frozen filtered chunks before discarding full rows. Preserve the global active-sample denominator. |
| 6 | [`posttrain_cli.rs`](../../src/posttrain_cli.rs), [`telemetry.rs`](../../src/telemetry.rs), [`kbin.rs`](../../src/kbin.rs) | Separate collection attempts, live groups, screening, gradient accumulation and successful optimizer updates. Track the reference independently of behavior. A future resumable Stage 4 state must include optimizer, reference identity, load state, sampler RNG, curriculum, cursor, buffer, teacher labels and schedule. The inspected Stage 4 rejects resume. |
| 7 | [`model.rs`](../../src/model.rs), [`layers.rs`](../../src/layers.rs), [`kv_cache.rs`](../../src/kv_cache.rs) | Add explicit physical-layer and visit indices. Replace monotonically advancing MoE iterators by physical-site lookup. Rebuild local anchors, implement Canon and K/V aliasing, and instrument budget use. Keep the cap at one until fixed-depth paths agree across scoring modes. |
| 8 | [`config.rs`](../../src/config.rs), [`kora2_export.rs`](../../src/kora2_export.rs), [`kora2_posttrain_export.rs`](../../src/kora2_posttrain_export.rs) | Version the execution contract separately from the tensor census. Require runtimes to understand recurrence, source classes and the gate constants or reject the new mode. An unchanged tensor layout alone does not provide equivalent generation. Revisit draft acceptance only after the target policy is stable. |

Stage 2 KoraFlash can remain disabled during attribution. A later speculative path must verify proposals under the same target law, including changes in phase after each accepted token. On rejection roll back visit indices, remaining depth budget, Canon histories, pointer lag and parser events together. An acceptance-rate improvement alone is insufficient if the target action distribution changes.

A proposed update transaction is

```text
collect fresh groups under one immutable behavior version
record attempted work and update difficulty statistics from strict outcomes
verify terminal fields and compute eligible symbolic contrasts
assign fixed teacher labels to the preselected complete comparisons
discard groups with no valid advantage signal
audit fresh behavior scores and discrete decisions before admission
screen complete replay candidates against the unchanged current policy
finalize the active sample count and fixed horizon
if no fresh live group exists, finish the window without an optimizer step
for each accepted trajectory
    score current and frozen laws in response chunks
    accumulate masked gradients using the same global denominator
abort the entire update on inconsistent fresh replay or non-finite gradients
clip the accumulated gradient once and update once
commit eligible fresh groups, advance replay ages and record costs
```

An accepted group must never lose a member halfway through the update. If a candidate is removed after $N$ is fixed, discard and rebuild the accumulation. Step counts remain tied to successful optimizer updates. The number of attempts and the collection budget remain independent counters.

## 7. Prioritized ablations and decision rules

### 7.1 Evaluation design

Split by problem generator, template family and near-duplicate clusters before constructing curricula or teacher prefixes. Keep all variants of a prompt in one split. Use a held-out development set to choose scalar settings, then lock a final evaluation set. Stratify reporting by dependency depth, input length, answer occurrence in the prompt, presence of repeated identifiers, arithmetic carry length, verifier coverage and whether a trace contains a refuted binding.

Use three panels. **Task accuracy** contains strict numeric tasks with and without supported graphs, restricted code tasks and, when an independent evaluator is available, held-out executable code. **Counterfactual copying** pairs correct and corrupted intermediates, repeated true constraints, user guesses, misleading quotations, valid corrections, multi-token numbers with shared prefixes, identifier renamings and matched noncopyable answers. **Retention** contains ordinary assistant turns and text held out from post-training, with mixture NLL, base NLL and copy precision reported separately.

For the counterfactual panel predefine the erroneous span $w_i$ and correct span $c_i$. With matched clean and corrupted prefixes $z_i,z'_i$, define the change in log odds

$$
E_i=\log\frac{P(w_i\mid z'_i)}{P(c_i\mid z'_i)}
    -\log\frac{P(w_i\mid z_i)}{P(c_i\mid z_i)}.
$$

Use the filtered continuation probability including a delimiter under the same inference schedule. Smaller $E_i$ indicates less sensitivity to the injected error. Also require correct final answers on the corrupted panel and intact clean recall. A model can reduce both candidate probabilities while improving an odds ratio.

### 7.2 Ablation matrix

Each row names a reference comparison. Retain the same tokenizer, initial checkpoint, prompt families, optimizer schedule in update units, sampling support and seed set wherever applicable. Allocate identical attempts or measured computation as specified. Keep failed attempts, teacher continuations and screening costs in every budget.

| Priority | Candidate and reference | Controlled question | Readout and rejection signal |
|---|---|---|---|
| P0.1 | Existing full-prefix policy vs cached exact policy at $R=1,\xi=0$ | Can the implementation reproduce one policy? | Zero same-weight discrete route changes, maximum valid action log error below $10^{-4}$, matching legal mass, stops, raw Witness lag and masks. Any failure blocks optimization claims. |
| P0.2 | Dense short-row vs selected-expert dispatch, identical model | Does the backend realize conditional sparsity? | Time per attempted group, issued expert rows, memory and parity. Revert if routing or logits drift. |
| P1.1 | Uniform prompt draws vs predictive curriculum, binary outcomes only | Does better allocation rescue work? | Fresh mixed groups per million generated tokens, hard-family coverage and held-out strict pass@1. Reject a gain explained only by easier training prompts. |
| P1.2 | Baseline pointer vs source intercepts, then age slopes, then row gate | Which change prevents false reuse? | Paired $E_i$, base and pointer wrong-span likelihoods, prompt-constraint recall, same-ID collisions and clean identifier accuracy. |
| P1.3 | Same paired SFT data with and without $\mathcal L_{\rm echo}$ | Does explicit calibration improve recovery beyond augmentation? | Corrected final answer, source posterior, empty rows and clean recall. Compare against disabling scratchpad copy entirely. |
| P1.4 | Strict binary vs symbolic rescue on the identical fresh groups | Do all-wrong groups contain verifiable contrasts? | Additional live groups, audited false credit, exact task success and output length. Reject reward without accuracy. |
| P2.1 | Existing reference KL vs KL plus entropy floor | Is exploration genuinely preserved? | Entropy on a fixed panel, distinct verified approaches, pass@1 and pass@4, malformed tags and truncation. |
| P2.2 | Symbolic only vs frozen self-distilled step values | Is continuation quality worth teacher cost? | Strict success per total generated token and per unit of time. Spend an equal extra budget on fresh rollouts in the control. |
| P2.3 | Fresh-only accumulation vs at most 25% verified replay | Can fresh samples be saved safely? | Effective sample fraction, age, sequence drift, acceptance, cost per strict success and performance on unseen families. |
| P2.4 | Upper clip 0.20 vs 0.28 with lower clip fixed at 0.20 | Does Clip-Higher affect the intended updates? | First use the fresh single-update null control. Then compare identical replay entries with admission frozen and report positive-advantage clipping separately. |
| P3.1 | Forced $R=1,2,3,4$ after matched-depth SFT, with and without step embeddings | Is there a recurrent depth benefit at all? | Dependency-depth interaction, matched-cost longer traces and multiple samples, single-pass retention, visit-level route diversity and peak memory. |
| P3.2 | Fixed depth vs reasoning-only schedule vs learned halt vs random matched-cost visits | Does the controller choose useful positions? | Quality at equal issued work, exit calibration, tail latency, one-pass damage and frequency of forced exits. |
| P4 | Winning A, B and C settings in a $2^3$ factorial comparison | Does extra depth correct or amplify copied errors under RL? | Marginal gains, pair interactions and three-way interaction on strict success, error sensitivity and cost. Drop components with no incremental benefit. |

The full factorial is conditional on successful isolated arms. For example, the A-by-B interaction at fixed C is $(Q_{11}-Q_{01})-(Q_{10}-Q_{00})$, where $Q$ is accuracy at equal budget and subscripts toggle A and B. Report the corresponding change in $E_i$. A deeper model that learns to repeat a false value more confidently is an especially informative failure.

### 7.3 Promotion criteria

Separate two comparisons. At **fixed training work**, report strict held-out success against total rollout, teacher, replay and screening cost. At **fixed inference work**, report the quality curve versus measured latency and issued FLOPs, including prefill and selection. Also report time to first token, median and 95th-percentile latency, peak live memory, mean visits by phase, EOS/end fractions, skipped-group reasons and the fraction of attempts ending without an update. A prompt scheduler cannot claim a gain by hiding the cost of the skipped prompts.

Use matched prompts across variants and a predeclared set of at least three independent training seeds for a confirmatory comparison. Bootstrap prompt families within seeds and summarize seed-level differences explicitly. Repeated samples from one problem are not independent problems. Report paired 95% intervals, absolute percentage-point differences and measured cost uncertainty. Choose the number of evaluation problems from a pilot estimate of paired disagreement and a predeclared minimum useful effect. Lock these choices before the final comparison.

Initial engineering decision rules are proposed here for review.

1. **Correctness is mandatory.** Require same-weight filtered replay parity, exact route and halt identity, causal evidence timelines, conserved mixture mass, no cross-document state and unchanged optimizer state on an empty update. Check identical gradients under singleton and grouped accumulation within a declared numerical tolerance.
2. **Preserve literal reliability.** Require the lower paired confidence bound on clean identifier and constraint recall to exceed -0.5 percentage points relative to the reference. Require improvement in wrong-span sensitivity to coincide with better recovery on corrupted prompts.
3. **Promote only a useful trade.** Require a positive lower paired confidence bound on strict success at matched cost, or a measured cost reduction with strict success noninferior within 0.5 percentage points. Preserve hard-family coverage. Treat intervals spanning both meaningful improvement and material harm as inconclusive.
4. **Bound complexity.** If longer ordinary traces or independent samples match the loop at the same end-to-end budget, keep the simpler execution schedule. If symbolic rescue matches teacher-shaped rewards, omit teacher sampling. If replay loses its gain after screening costs, retain the fresh-only trainer.

## 8. Recommendation

For **v3.1**, prioritize cached collection with route parity, difficulty-aware sampling, causal copy calibration and a narrowly scoped symbolic rescue path. These interventions expose whether Kora loses accuracy by failing to retrieve facts, trusting a false intermediate or receiving too little differentiated supervision. Each can be judged with the original 14-block policy.

For **v4.0**, make recurrent execution contingent on a fixed-depth gain at matched cost. Preserve all physical layers, introduce pass-specific history and train the tied stopping rule under supervised probes before exposing it to policy updates. Independently qualify self-distillation, entropy control and replay. The most useful result could be that only a small fraction of tokens justify another pass. The architecture should make that fraction measurable and permit it to be zero.
