# Kora v2.6 / v3 Original Iso-Cost Architectural Breakthroughs (`Q1–Q5`)

**Status:** First-principles architectural design & CPU-verified mathematical audit (0% GPU used, 0 CU spent, zero existing files modified).  
**Date:** 2026-12-25  
**New Frozen Baseline (`F0_v25`):** `Kora v2.5` (`CUSTOM:c1+h2+h3+h5+n2+n4+g3`) — **`0.99129 Mix BPB`** at `256 MiB` (`65.83M` tokens, `−0.00551` vs `F0_KoraV2_Freeze = 0.99680`, `p = 1.000`, `CI95 = [−0.00651, −0.00452]`, 5/5 domains won: `en 1.23192`, `cosmo 0.85110`, `code 0.72639`, `wiki 1.46054`, `rare 0.70370`, `LAMBADA 15.60%`, `PIQA 57.29%`, `HellaSwag 26.94%`).  
**Exact Iso-Cost Contract (Arena `103M` / Production `510M-A160M` No-MTP):**
- **Stored params:** `103,823,888` (`Δ = 0`) / `502,027,802` (`Δ = 0`)
- **Active params:** `56,637,968` (`Δ = 0`) / `151,672,346` (`Δ = 0`)
- **Matrix FLOPs/token (math-SDPA `T=1024`):** `≤ 119,826,562` (`≤ 119,924,866` with Canon) — **verified live on CPU via `FlopCounterMode`**
- **KV cache (BF16 `T=1024`):** `12,582,912 B` main + `262,144 B` CopyDoc (`Δ KV = 0 B`, `0 B` extra decode carry)
- **Isolation & Compatibility:** `0.0` future-token leakage, `0.0` cross-BOS leakage, exact `KoraFlash` pre-route checkpoint invariance, `12×576 top-2` (`24×864 top-2` at `510M`) intact, zero custom HIP/Triton kernel rewrites on RX 7900 XTX (`gfx1100` ROCm Pass 2/3) or Blackwell `sm_120` (`torch.compile(fullgraph=True)`, `FlashDualCopyDoc`).

---

## 0. Executive Summary & Ranked `Q1–Q5` Overview

Every proposal below is strictly orthogonal to both the Wave 1–9 graveyard (`G1/G2/G4`, `N1/N3/N5`, `F1–F6`, `V2–V4`, `H1/H4`, `DIFF`, `SmearGate`, `x0`, `FastWeight`-in-MoE, `Joint MTP`) and Hydrogen's finalized zero-inference-cost training dynamics stack (`J1–J5` in `docs/kora_v26_dynamics_ideas.md`). All `103M` parameter counts, `FlopCounterMode` FLOPs, KV-cache sizes, causality (`fut`), and cross-BOS (`bos`) bounds in the table below were **directly executed and verified on CPU** (`CUDA_VISIBLE_DEVICES=""`) against `v25_arms.build_v25_model("CUSTOM:c1+h2+h3+h5+n2+n4+g3")`.

| Rank / ID | Subsystem & Core Mechanism | Prior ΔMix @ `256 MiB` (vs `0.99129`) | Verified `Δ` Stored / Active | Verified `Δ` Matrix FLOPs (`103M` / `510M`) | `Δ` KV | RX 7900 XTX Pass 2/3 | Blackwell `sm_120` (`510M`, `4K`) | `64M → 45B` Scaling Verdict |
|---|---|---:|---|---:|---:|---|---|---|
| **`Q1_OctaSemTangent`** | `SharedSemBank`: `8×64×16×32` Octa-Head Subspace (`2×` slots) + Paired-Axis `NorMuon` ($a_h \perp b_h$) + Voronoi-Tangent Modulation + Per-Head Match Gate | **`−0.0022 … −0.0050`** *(broad `en/cosmo/wiki/rare`)* | `0 / 0` (`L8 −11`, `L0 Fold(361)`) | `−2,560` / `−4,608` | `0 B` | `≈ −0.2%` (`1`-line `_stable_scores` `half_u`; `0` HIP edits) | `≈ −0.1%` (same `(8,32,d)` `NorMuon` batch) | **STRENGTHENS** (`4`-head slots already `88.7%` full @ `256M`) |
| **`Q2_CopyCtxReadout`** | `DualCopyDoc → LM Head`: Unbottlenecks proven **Rank-1 collapse** of `pointer.v` & `copy_kv` into full **Rank-64** gated document-memory readout `h_lm` | **`−0.0018 … −0.0045`** *(`wiki/code/rare/LAMBADA` + `en`)* | `0 / 0` (`L2–L9 −4`, `L10 Fold(+6)`) | `0` / `0` | `0 B` | `≈ −0.1%` (`4` PyTorch lines after `_Copy`; `0` HIP edits) | `≈ −0.1%` (`4` lines after `FlashDualCopyDoc`; joins `(64,d)` `NorMuon`) | **SURGES @ `4K`** (`524 KiB` `copy_kv` V-cache unlocked `64×`) |
| **`Q3_ContextKeyedEngram`** | `SkipHashEngram`: Replaces saturated `1`-scalar gates (`0.9999`) with `8`-subspace context-keyed cosine collision rejection + bilinear value modulation | **`−0.0016 … −0.0040`** *(`code/wiki/rare/en`)* | `0 / 0` (`L2–L8 −16`, `L9 −15`, `L1 Fold(30)`) | `−512` / `−512` | `0 B` | `≈ −0.2%` (`2` sites only; `rocm_copy_pass3.static_memory` untouched) | `≈ −0.1%` (joins existing `(128,d)` `NorMuon` bucket) | **SURGES @ `45B`** (table hash collisions `10×` denser at `45B`) |
| **`Q4_GramSchmidtDepthRoute`** | `DepthRoute + DepthBackout`: Signed Gram-Schmidt orthogonalization & cosine-aware pull (`L1..L11` + `G3+`) using identical `KoraFlash` checkpoints | **`−0.0012 … −0.0032`** *(`en/cosmo/wiki/rare`)* | `0 / 0` (`0` FFN trim! `L11 Fold(73)`) | `0` / `0` | `0 B` | `≈ −0.1%` (single fused `bmm`, `depth_forward`; `0` HIP edits) | `≈ 0.0%` (Inductor fuses `[B,T,K]` dot into `DepthRoute`) | **STRENGTHENS** (`G3` grew `12×` `64M→256M`; deeper `14L` @ `510M`) |
| **`Q5_KroneckerAttnGate`** | `GQA Attention`: RoPE/NoPE-aware factorized elementwise output gate (`Linear(d,32)` + `[H,2,32]` signed polarity), breaking GQA sibling collapse | **`−0.0012 … −0.0030`** *(`en/cosmo/code`, `12/4` GQA)* | `0 / 0` (`L2–L7 −17`, rest `−16`; `0` Fold) | `−12,288` / `−21,504` | `0 B` | `≈ −0.4%` (`_QKVLinear/_QKVPost/_Flash` 100% intact) | `≈ −0.2%` (joins existing `(32,d)` `NorMuon` bucket) | **STRENGTHENS @ `510M`** (`12/4` = 3 siblings/KV; only `0.23%` active) |
| **`Q_Stack` (`Q1–Q5`)** | Complete orthogonal `Kora v2.6` architecture stack (disjoint trims & `FoldedNorm`s) | **`−0.0065 … −0.0155`** *(projected `~0.976–0.985` before `J_Stack`)* | **`0 / 0`** exact (`103,823,888` / `56,637,968`) | **`−15,360`** / **`−26,624`** | **`0 B`** | **`≈ −1.0%`** (all core HIP kernels intact) | **`≈ −0.5%`** (`0` graph breaks, `0` new `NorMuon` buckets) | **ALL-GREEN** (projected `~0.968–0.978` with `Q_Stack + J_Stack`) |

---

## 1. Forensic `Kora v2.5` Bottleneck Audit (`256 MiB` Ground Truth)

Inspecting the actual `256 MiB` (`65.83M` tokens, `5,368` steps) telemetry of `Kora v2.5` (`CUSTOM:c1+h2+h3+h5+n2+n4+g3`) versus `F0_KoraV2_Freeze` (`run_dream_s2b_256m_apex_pass2/results.json` and `run_dream_s2a_256m_finale/results.json`) reveals a stark domain asymmetry and **five concrete, quantifiable architectural bottlenecks** still leaking capacity inside `Kora v2.5`:

| Metric (`256 MiB`, `65.83M` tok) | `F0_KoraV2_Freeze` | `Apex-No34` (`c1+h2+h5+n2+n4+g3`) | **`Kora v2.5`** (`+h3`) | `v2.5 − F0` | Architectural Attribution |
|---|---:|---:|---:|---:|---|
| **Natural Mix BPB** | `0.99680` | `0.99459` | **`0.99129`** | **`−0.00551`** | `N2 + N4 + G3` = `−0.00220`, `H3` = `−0.00330` |
| **`en` BPB** (`45%` Mix weight) | `1.23697` | `1.23536` (`−0.00161`) | **`1.23192`** | `−0.00506` | Only `−0.00161` from architecture before `H3`! |
| **`cosmo` BPB** (`30%` Mix weight) | `0.85324` | `0.85417` (`+0.00094`) | **`0.85110`** | `−0.00214` | **Weakest domain** (architecture alone was `+0.00094`!) |
| **`code` BPB** (`20%` Mix weight) | `0.73676` | `0.72971` (`−0.00704`) | **`0.72639`** | **`−0.01036`** | Strong `N2` skip-bigram + `N4` dual-copy win |
| **`wiki` BPB** (`5%` Mix weight) | `1.47744` | `1.45839` (`−0.01905`) | **`1.46054`** | **`−0.01690`** | Massive `N2` + `N4` + `G3` synergy |
| **`rare_bpb`** | `0.71267` | `0.70480` (`−0.00787`) | **`0.70370`** | **`−0.00897`** | `N4` semantic head + `N2` multi-hash |
| **`LAMBADA` exact / `MBPP` BPB** | `14.54%` / `1.2199` | `14.92%` / `1.2073` | **`15.60%`** / `1.2133` | `+1.06 pp` / `−0.0066` | Long-range retrieval & code syntax |
| **`ARC` / `HellaSwag` (`acc_norm`)** | `33.08%` / `28.02%` | `33.67%` / `28.38%` | `33.71%` / `27.85%` | `+0.63` / `−0.17 pp` | Semantic trunk capacity still under-exploited |

### Five Quantified Structural Bottlenecks Exposed by `Kora v2.5` Diagnostics

1. **`SharedSemBank` Is Untouched Since Wave 1, `88.7%` Slot-Saturated, Cross-Layer Coupled, and 0th-Order Static (`1,860,111` params):**
   - `Kora v2.5` reports `effective_slots = [3634.6, 3615.9, 3629.9, 3598.8]` out of `4,096` (`88.7%` saturation already at `65.8M` tokens, with `0.0%` dead slots). All `3` readers (`L3, L6, L9`) contend for just `4` coarse `64`-dim heads (`16,384` total entries; `65,536` at `510M`).
   - Inside each reader (`v11_semantic.py`), `H2_TriMemNorMuon` splits `query.weight [256, 512]` into `(8, 32, 512)` — orthogonalizing `a_h` and `b_h` *separately* rather than *mutually*, allowing a product-key head's two axes $(a_h, b_h)$ to correlate redundantly.
   - `bonus()` hardcodes `sem_lambda = 0.5` unscaled by `tau ∈ [2, 32]`, drowning the Latin-Square XOR tiebreaker `16×–64×` at sharp temperatures.
   - `self.read` applies one joint `RMSNorm(256)` across all 4 heads and `self.gate` (`Linear(768, 1)`) forces one scalar gate across all 4 heads (destroying per-head match confidence $m_h = \max \text{raw}_h / \tau_h$ and sharpness $s_h = \log \max p_h$, and preventing `L3`, `L6`, and `L9` from selectively opening distinct head subsets). Finally, each slot returns a 0th-order piecewise-constant vector independent of the query's local coordinate inside the Voronoi cell.
   - *(Why `N5_SemModMOLS` failed at `+0.00056` in Wave 9 despite winning `wiki −0.00669` and `rare −0.00168`: it spent `+153,600` active params on `mod_a`/`mod_b` and gutted `L2–L8` shared FFN by `−150` units, losing `+0.00260` on `code` purely from FFN starvation while leaving `SharedSemBank` stuck at `4` coarse heads.)*

2. **Mathematically Proven Rank-1 Gradient Collapse of `DualCopyDoc.v` (`32,768` params) and Half of `copy_kv` (`131,072 B` / `524,288 B` at `4K`):**
   - Look directly at `v25_arms.py` (`DualCopyDoc.forward`): `v = self.v(h)` (`Linear(512, 64)`) stores `64`-dim values into `copy_kv` (50% of the pointer KV cache!), computes `ctx_0 = alpha_0 @ v_0` (`[B, T, 32]`) and `ctx_1 = alpha_1 @ v_1` (`[B, T, 32]`), concatenates `ctx = [ctx_0, ctx_1] ∈ ℝ^{64}`, and passes `ctx` **exclusively** into `self.gate(cat(h, ctx, peak_mix))` — a **`[1, 577]` rank-1 projection**!
   - By the chain rule, at every training step:
     $$\frac{\partial \mathcal{L}}{\partial \text{ctx}_{b,t}} = \frac{\partial \mathcal{L}}{\partial g_{b,t}} \cdot w_{\text{gate}, v}^\top \in \operatorname{span}\{w_{\text{gate}, v}\} \quad (\text{exact rank } 1!).$$
   - Consequently, **`63` out of `64` dimensions** of `pointer.v` (`49,152` params at `510M`, orthogonalized by `H2` `NorMuon`!) and **`63/64` of `copy_kv`'s value storage** receive zero independent semantic signal. Meanwhile, `Kora v2.5`'s `n4_beta1 = [1.3809, 0.0989]` and `n4_beta2 = [1.4326, −0.0299]` prove Head 1 already learned pure semantic document attention (`0` n-gram bias!), yet cannot contribute *anything* when the next token is a non-verbatim inflection, synonym, camelCase variant, or related API method (`target_mass = 0`).

3. **`SkipHashEngram` Spends `15.0%` of Active Params (`8.52M` / `25.17M` at `510M`) Behind Saturated `1`-Scalar Domain-Blind Gates:**
   - `N2_SkipHashEngram` delivered `−0.00309 Mix / −0.00897 Wiki` by splitting `Static` into `8` independent `[65536, 16]` hash subspaces (`3× bigram`, `3× trigram`, `2× skip-bigram`).
   - Yet `memory.gates[0]` (`L1`) stays saturated at **`0.9999`** (`9.8%` relative hidden-state jump) and `memory.gates[1]` (`L10`) stays at **`0.984`** (`1.4%` jump). One scalar gate cannot suppress an individual hash-collided slice without killing the other 7 clean slices, and `out[index](mem)` injects an identical 0th-order static vector regardless of whether the current context is Python code, math prose, or Wikipedia text. At `45B` tokens, where hash occupancy climbs `10×`, unrejected slice collisions become a primary source of irreducible lexical noise.

4. **The `DepthRoute` Positivity Prison (`L10/L11` Slammed to `99.8%` OFF While `G3_DepthBackout` Grew `12×` from `64M → 256M`):**
   - Look at `Kora v2.5`'s `256 MiB` diagnostics:
     - `depth_id_logits`: `L1 = 1.479`, `L2 = 1.468`, `L3 = 1.665`, `L4 = 1.848` (early layers pull aggressively from `L0/L3`), then rising sharply to **`L10 = 4.288` (`w_id = 99.6%`) and `L11 = 5.442` (`w_id = 99.87%`)** — completely turning `DepthRoute` OFF!
     - Immediately after `L11`, `G3_DepthBackout` learned **`backout_lam = [+0.05536, +0.02610, +0.09762]`** (12× larger than its `64M` values `[0.0018, 0.0079, 0.0029]`) and `backout_beta = 0.66771`.
   - The diagnosis is unmistakable: `DepthRoute` uses `softmax(-1)`, forcing all checkpoint weights $w_j \ge 0$. Deep layers (`L6–L11`) want to **subtract / orthogonalize out** stale mid-depth residue (`L3, L6, L9`), cannot do so through positive softmax, and therefore shut `DepthRoute` completely off — leaving only 3 static, token-blind scalars after `L11` (which cannot adapt when a token's alignment $\cos(x, \text{bank}_j)$ changes sign or magnitude!). Furthermore, `DepthRoute`'s pull score `bank @ self.query` ignores the current hidden state `x` completely.

5. **GQA Sibling Value Collapse & `V → O` Linear Bottleneck Across All `12` (`14`) Attention Layers (`9.49M` params):**
   - Every Attention block applies only a **1-scalar-per-head** output gate `sigmoid(Linear(d, H)(z))`. Under `8/4` GQA (`103M`) and especially **`12/4` GQA (`510M`, 3 query heads sharing every single 64-dim KV head!)**, sibling query heads read from the exact same value tensor $V_j$ and are locked into the same fixed linear subspace $W_{O,h} W_{V,j}$ scaled by one scalar.
   - As established by elementwise gated attention at scale, per-channel query-conditioned gating injects nonlinearity between $W_V$ and $W_O$ and lets sibling GQA heads carve disjoint feature channels out of shared $V_j$ — directly strengthening `en` and `cosmo`, the exact two domains where `Kora v2.5` gained least. Full `Linear(d, d)` gating (`K1`) was killed because it cost `+3.10M` params (`−252` FFN units/layer); a RoPE/NoPE-aware Kronecker factorization achieves per-head, per-channel gating at **`1/15`th** the cost (`−16` FFN units/layer, `0.23%` of active params at `510M`) while keeping `_QKVLinear`, `_QKVPost`, and `_Flash` 100% untouched.

---

## 2. Five Original Orthogonal Architectural Proposals (`Q1–Q5`)

All proposals below are ranked by expected `256 MiB` `ΔMix BPB` vs `Kora v2.5` (`0.99129`). Parameter names, `FoldedNorm` allocations, and FFN trims are designed to be **strictly additive and disjoint** when stacked into `Q_Stack`.

---

### 2.1 `Q1_OctaSemTangent` — Octa-Head Subspace `SharedSemBank` + Paired-Axis `NorMuon` + Voronoi-Tangent Locally-Linear Modulation

**Target Subsystem:** `SharedSemBank` (`L3, L6, L9` arena; `L3, L7, L10` `510M`).  
**Expected `256 MiB` `ΔMix BPB` vs `Kora v2.5`:** **`−0.0022 … −0.0050`** (broad lift across `en`, `cosmo`, `wiki`, `rare`).

#### Mechanism & Mathematical Formulation
`Q1` applies the exact multi-subspace compressed-sensing insight that made `N2_SkipHashEngram` succeed (`−0.00309`), elevated to Kora's differentiable Product-Key `SharedSemBank`, while fixing all four Wave-1 structural defects without `N5`'s destructive `−150` FFN trim:

1. **Iso-Param / Iso-FLOP / Iso-Bandwidth Octa-Head Subspace Refactorization:**
   Split `(sem_heads, sem_side, sem_key, sem_value, u_dim)` from `(4, 64, 32, 64, 16)` to **`(8, 64, 16, 32, 8)`** (production `510M`: `(4, 128, 32, 128, 16)` → **`(8, 128, 16, 64, 8)`**).
   - **Welch-Bound Packing Verification (CPU-checked):** On $S^{15}$ ($d_k = 16$), the Welch lower bound on worst-case key coherence is $0.2182$ for $N = 64$ and $0.2348$ for $N = 128$ — far below the $0.3333$–$0.3437$ crowding of $d_k = 8$, giving clean separation across all $64$ ($128$) sub-keys while **doubling physical memory slots** (`16,384 → 32,768` arena; `65,536 → 131,072` `510M`) and expanding the compositional address space by **`2.81 × 10^{14}×`** ($4096^4 \to 4096^8$) at **`Δ = 0` bank params, `Δ = 0` FLOPs, and `Δ = 0` bytes read** (`8 × 4 × 32 × 2 B = 2,048 B/tok`, one exact 64-byte cache line per `32`-dim BF16 vector!).
   - **Exact Paired-Axis `NorMuon` Orthogonality ($a_h \perp b_h$):** `query.weight` keeps exact shape `[256, 512]` (`[256, 768]` at `510M`) and **exact unchanged `H2` `NorMuon` split `(8, 32, d)`** (`r = 32 % 32 == 0`). Under `8` heads of `2 × 16 = 32`, each `[32, d]` orthogonalized block is now the paired `[a_h; b_h]` projection of a *single* product-key head — mathematically forcing $a_h \perp b_h$ so the two Cartesian axes of every head measure orthogonal semantic dimensions instead of collapsing onto correlated directions!

2. **`τ`-Scaled Latin-Square XOR Correction:**
   Replace hardcoded `0.5 * term.gather(-1, i ^ j)` with temperature-coupled:
   $$\text{bonus}_h(i, j) = \frac{\tau_h}{16}\,\operatorname{softplus}\!\bigl(\eta_h + \ln(e - 1)\bigr)\,\tilde{d}_h[i \oplus j], \qquad \eta_h(0) = 0.$$
   At init ($\tau_h = 8, \eta_h = 0$), $\text{bonus}_h = 0.5\,\tilde{d}_h[i \oplus j]$ identically; as $\tau_h \to 32$, LatinXOR maintains constant relative leverage instead of vanishing $4\times$.

3. **Zero-FLOP Voronoi-Tangent Locally-Linear Value Modulation:**
   For each head $h \in \{0..7\}$, let $\hat{k}_{1,h}, \hat{k}_{2,h}$ be the L2-normalized keys and $(i_r, j_r, p_r)_{r=0}^3$ the selected top-4 slots and softmax weights. Compute the weighted matched key prototype and **local Voronoi-cell tangent coordinate**:
   $$\bar{k}_{1,h} = \sum_{r=0}^3 p_{h,r}\,\hat{k}_{1,h}[i_r], \qquad \bar{k}_{2,h} = \sum_{r=0}^3 p_{h,r}\,\hat{k}_{2,h}[j_r], \qquad \delta_h = \operatorname{concat}\!\bigl(a_h - \bar{k}_{1,h},\; b_h - \bar{k}_{2,h}\bigr) \in \mathbb{R}^{32}.$$
   With per-head RMSNorm $r_h = \operatorname{RMSNorm}_{32}(\sum_r p_{h,r} v_{h,r}) \odot w_{\text{read},h}$ (eliminating cross-head energy crosstalk at exact `Δ = 0` params!), modulate every retrieved vector via learned `tan_scale` $c_h \in \mathbb{R}^{32}$ (`init = 0.0`, `0` matrix FLOPs):
   $$\tilde{r}_h = r_h \odot \Bigl(1 + 0.5\,\tanh(c_h) \odot \tanh(4.0\,\delta_h)\Bigr).$$
   *(At `510M` where $V = 64$ and $\delta_h \in \mathbb{R}^{32}$, reshape $r_h \in \mathbb{R}^{2 \times 32}$ and broadcast $\delta_h$ across both 32-dim halves.)* Every one of the `32,768` (`131,072` at `510M`) slots upgrades from a 0th-order constant vector into a 1st-order locally-linear field over its Voronoi cell — with `0` extra matrix FLOPs and `0` FFN trim.

4. **Independent Per-Head Match-Quality & Sharpness Gating:**
   Replace the single shared scalar `gate(cat(z, read))` with `8` independent per-head gates conditioned on context $z$, per-head read $r_h$, true pre-softmax cosine match quality $m_h = \max_r \text{raw}_{h,r} / \tau_h$, and softmax sharpness $s_h = \log \max_r p_{h,r}$:
   $$g_h = \sigma\!\Bigl(\bigl(W_{g,\text{ctx}} z\bigr)_h + b_{g,h} + \langle r_h,\; v_{g,h}\rangle + w_{m,h}\, m_h + w_{s,h}\, s_h\Bigr), \qquad h_{\text{out}} = h + W_{\text{out}}\bigl(\operatorname{concat}_h(g_h\,\tilde{r}_h)\bigr).$$
   Now `L3` can open lexical/syntactic heads while keeping deep factual heads shut, and `L9` can invert that mask — solving cross-layer shared-bank contention natively.

#### Exact Iso-Cost Contract & `510M-A160M` Mapping
- **Arena (`103M`, `d = 512`, `3` readers):**
  - Bank (`k1, k2, u, values`) + `query` + `out` + `read_w`: **exact `Δ = 0` params, `Δ = 0` FLOPs**.
  - Old `gate` (`3 × 769 = 2,307` params, `4,608` FLOPs) + old `log_tau` (`12`) replaced by `gate_ctx` (`3 × 4,104 = 12,312`, `24,576` FLOPs) + `gate_val` (`768`) + `tan_scale` (`768`) + `log_tau/eta/w_match/w_sharp` (`96`) = **`+11,625` net params** and **`+19,968` matrix FLOPs**.
  - **Compensation:** **`L8` shared FFN `−11` units** (`1104 → 1093`: `−11,264` params, `−22,528` FLOPs) + **`L0 post FoldedNorm(361)`** (`−361` scalars).
  - **Verified CPU `FlopCounterMode`:** `stored = 103,823,888 (Δ = 0)`, `active = 56,637,968 (Δ = 0)`, `flops = 119,824,002 (Δ = −2,560 ≤ 0)`, `Δ KV = 0 B`, `fut = 0.0`, `bos = 0.0`.
- **Production (`510M-A160M`, `d = 768`, `H = 8, N = 128, K = 16, V = 64`, `3` readers `L3, L7, L10`):**
  - Bank `values [131072, 64] = 8,388,608` (`Δ = 0`), `k1/k2 [8, 128, 16]` (`Δ = 0`), `u [8, 128, 8]` (`Δ = 0`), `query [256, 768]` (`NorMuon` `(8, 32, 768)`, `Δ = 0`), `out [768, 512]` (`Δ = 0`).
  - Gate/modulation delta: `3 × (6,152 + 512 + 256 + 32 − 1,281 − 4) = +17,001` params, `+29,184` matrix FLOPs.
  - **Compensation:** **`L12` shared FFN `−11` units** (`1440 → 1429`: `−16,896` params, `−33,792` FLOPs) + **`L0 post FoldedNorm(105)`**. Net `Δ stored = 0`, `Δ active = 0`, `Δ matrix FLOPs = −4,608 ≤ 0`, `Δ KV = 0 B`.

#### Hardware Speed, Scale-Invariance & Drop-In Sketch
- **Hardware:** Pure PyTorch `bmm` + `topk` + `gather` + `embedding` (`0` graph breaks under `torch.compile(fullgraph=True)`). On ROCm Pass 2/3, `_KeyProduct` is shape-generic and `_stable_scores` needs only a 1-line `half_u = bank.u.size(-1) // 2` guard (`≈ −0.2%` wall-clock; `0` HIP kernel edits). `query.weight` stays in the exact `(8, 32, d)` `NorMuon` batch.
- **Scale-Invariance (`64M → 45B`):** `4`-head `SharedSemBank` is already `88.7%` saturated at `256M` tokens. Doubling slots (`65,536 → 131,072` at `510M`) and adding Voronoi-tangent first-order interpolation directly alleviates polysemy/superposition at `45B` tokens, where gains widen monotonically.
- **Optimizer Groups:** `query.weight` (`split=(8, 32, d)`) & `out.weight` → `NorMuon + CWD`; `bank.{k1, k2, u}` → `adamw["keys"]`; `bank.values.weight` → `adamw["values"]`; `gate_ctx.{weight, bias}, gate_val, tan_scale, log_tau, eta, w_match, w_sharp` → `control` (`mult=8 → 2` under `J1`, `wd=0`).
- **Falsification Test:** Log per-reader `8`-head gate mean vector `g_h(L3), g_h(L6), g_h(L9)`, `mean(|tan_scale|)`, `effective_slots` across all 8 heads (target `> 26,000 / 32,768` at `256M`), and inter-axis orthogonality `mean(|cos(a_h, b_h)|)`. If `effective_slots` fails to exceed `20,000`, `g_h` shows zero cross-layer specialization (`max_h |g_h(L3) - g_h(L9)| < 0.05`), and `ΔMix > −0.0008` at `256M`, KILL.

```python
_INV_SP_1 = math.log(math.e - 1.0)

class OctaSemBank(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, n, dk, dv = 2 * c.sem_heads, c.sem_side, c.sem_key // 2, c.sem_value // 2
        self.k1 = nn.Parameter(torch.randn(h, n, dk) / math.sqrt(dk))
        self.k2 = nn.Parameter(torch.randn(h, n, dk) / math.sqrt(dk))
        self.values = nn.Embedding(h * n * n, dv)
        nn.init.normal_(self.values.weight, std=0.02)
        self.u = nn.Parameter(torch.randn(h, n, 8) / math.sqrt(8.0))

class OctaSemReader(nn.Module):
    decode_tie = 2.0**-15

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.h, self.n = 2 * c.sem_heads, c.sem_side
        self.dk, self.dv = c.sem_key // 2, c.sem_value // 2
        self.top, self.shortlist = 4, 8
        self.pre = v11_core.norm(c.d)
        self.query = v11_core.Linear(c.d, 2 * self.h * self.dk, bias=False)
        self.log_tau = nn.Parameter(torch.full((self.h,), math.log(8.0)))
        for name in ("b1", "b2", "ema1", "ema2"):
            self.register_buffer(name, torch.zeros(self.h, self.n))
        self.register_buffer("offset", torch.arange(self.h).view(1, 1, self.h, 1) * self.n * self.n, persistent=False)
        self.read_w = nn.Parameter(torch.ones(self.h, self.dv))
        self.out = v11_core.Linear(self.h * self.dv, c.d, bias=False)
        nn.init.normal_(self.out.weight, std=0.02 / math.sqrt(2 * c.layers))
        self.gate_ctx = v11_core.Linear(c.d, self.h, bias=True)
        nn.init.normal_(self.gate_ctx.weight, std=0.01)
        nn.init.constant_(self.gate_ctx.bias, -0.3)
        self.gate_val = nn.Parameter(torch.zeros(self.h, self.dv))
        self.tan_scale = nn.Parameter(torch.zeros(self.h, 2 * self.dk))  # [8, 32] in both 103M & 510M
        self.eta = nn.Parameter(torch.zeros(self.h))
        self.w_match = nn.Parameter(torch.zeros(self.h))
        self.w_sharp = nn.Parameter(torch.zeros(self.h))
        self.bias_rate = 0.025  # J2 LR-coupled cooldown hook

    def forward(self, h, info, bank, replay=None, layer=None, dynamic=None, ids=None, cache=None):
        with torch.autocast(h.device.type, enabled=False):
            z = self.pre(h.float())
            q = self.query(z).reshape(-1, self.h, 2, self.dk).transpose(0, 1)
            a, b = F.normalize(q, dim=-1, eps=1e-8).unbind(2)
            tau = self.log_tau.clamp(math.log(2.0), math.log(32.0)).exp()[:, None, None]
            k1n, k2n = F.normalize(bank.k1, dim=-1), F.normalize(bank.k2, dim=-1)
            left = v11_core.tile_bmm(self, a, k1n.mT) * tau
            right = v11_core.tile_bmm(self, b, k2n.mT) * tau
            ab = F.normalize(torch.cat((a[..., :4], b[..., :4]), -1), dim=-1)
            term = v11_core.tile_bmm(self, ab, F.normalize(bank.u, dim=-1).mT)
            term = term - term.mean(-1, keepdim=True)
            lam = (tau / 16.0) * F.softplus(self.eta.view(-1, 1, 1) + _INV_SP_1)
            with torch.no_grad():
                scores, i, j = v11_semantic.marginal_top(left + self.b1[:, None], right + self.b2[:, None], self.shortlist)
                _, order = (scores + lam * term.gather(-1, i ^ j)).topk(self.top)
                i, j = i.gather(-1, order), j.gather(-1, order)
                if replay is not None:
                    ids_r = replay.resolve(layer, i * self.n + j, torch.zeros_like(i[..., :1], dtype=torch.bool))
                    i, j = ids_r // self.n, ids_r % self.n
            raw = left.gather(-1, i) + right.gather(-1, j) + lam * term.gather(-1, i ^ j)
            prob = raw.softmax(-1)
            match_q = raw.amax(-1) / tau.squeeze(-1)
            sharp_q = prob.amax(-1).clamp_min(1e-6).log()
            k1_sel = k1n.unsqueeze(1).expand(-1, a.size(1), -1, -1).gather(2, i.unsqueeze(-1).expand(-1, -1, -1, self.dk))
            k2_sel = k2n.unsqueeze(1).expand(-1, b.size(1), -1, -1).gather(2, j.unsqueeze(-1).expand(-1, -1, -1, self.dk))
            delta = torch.cat((a - (prob.unsqueeze(-1) * k1_sel).sum(-2), b - (prob.unsqueeze(-1) * k2_sel).sum(-2)), -1)
            idx = (i * self.n + j).transpose(0, 1).reshape(*h.shape[:2], self.h, self.top)
            prob_bt = prob.transpose(0, 1).reshape(*h.shape[:2], self.h, self.top)
            delta_bt = delta.transpose(0, 1).reshape(*h.shape[:2], self.h, 2 * self.dk)
            m_bt = match_q.transpose(0, 1).reshape(*h.shape[:2], self.h)
            s_bt = sharp_q.transpose(0, 1).reshape(*h.shape[:2], self.h)
        v = bank.values(idx + self.offset)
        r_norm = F.rms_norm((v * prob_bt[..., None]).sum(-2).float(), (self.dv,), eps=1e-5) * self.read_w.float()
        tan_mod = 1.0 + 0.5 * torch.tanh(self.tan_scale.float()) * torch.tanh(4.0 * delta_bt.float())
        r_mod = (r_norm.unflatten(-1, (self.dv // (2 * self.dk), 2 * self.dk)) * tan_mod.unsqueeze(-2)).flatten(-2)
        g_logit = (
            self.gate_ctx(z).float()
            + (r_norm * self.gate_val.float()).sum(-1)
            + self.w_match.float() * m_bt
            + self.w_sharp.float() * s_bt
        )
        gate = v11_core.gate_sigmoid(self, g_logit).unsqueeze(-1)
        weights = prob_bt.detach()
        if self.training:
            idx, perm = idx.sort(dim=-1)
            weights = weights.gather(-1, perm)
        info.update(slots=idx, probs=weights, gate=gate.detach().mean((-1, -2)))
        return h + self.out((r_mod * gate).flatten(-2).to(h.dtype))
```

---

### 2.2 `Q2_CopyCtxReadout` — Full-Rank Document-Memory Value Readout Unbottlenecking `DualCopyDoc.v` & `copy_kv`

**Target Subsystem:** `DualCopyDoc` (`N4`) ↔ Tied LM Head (Tri-Memory Cross-Synergy).  
**Expected `256 MiB` `ΔMix BPB` vs `Kora v2.5`:** **`−0.0018 … −0.0045`** (lifts `wiki`, `code`, `rare`, `LAMBADA`, AND non-verbatim `en`/`cosmo`).

#### Mechanism & Mathematical Formulation
In `Kora v2.5`, `DualCopyDoc` already computes `ctx_0 = alpha_0 @ v_0 ∈ ℝ^{B×T×32}` (local verbatim/recency specialist) and `ctx_1 = alpha_1 @ v_1 ∈ ℝ^{B×T×32}` (global semantic specialist, `n4_beta1[1] = 0.099`, `n4_beta2[1] = −0.030`), along with per-head match peaks `peak_m` and sharpness `sharp_m = log(max alpha_m)`. Yet `ctx` feeds ONLY `self.gate` (`[1, 577]`), collapsing `pointer.v` (`32,768` params / `49,152` at `510M`) and `copy_kv`'s V-cache (`131 KiB` / `524 KiB` at `4K`) to **exact rank 1**!

`Q2_CopyCtxReadout` breaks this rank-1 bottleneck with **zero extra KV bytes, zero extra pointer attention FLOPs, and zero HIP/Triton kernel changes**:
1. Reuse the **already-computed** `(ctx_0, ctx_1, peak_0, peak_1, sharp_0, sharp_1, present)` outputs of `DualCopyDoc` (`rocm_copy_pass3._Copy` / Blackwell `FlashDualCopyDoc`).
2. Apply parameter-free per-head RMS normalization and bounded match-conditioned scalar gates $s_m \in (-0.5, 0.5)$ (`copy_out_ctrl ∈ ℝ^{2×3}`, initialized to `0.0`):
   $$s_m = 0.5\,\tanh\!\Bigl(b_m + w_{p,m}\,\frac{\text{peak}_m}{8} + w_{s,m}\,\text{sharp}_m\Bigr), \qquad m \in \{0, 1\},$$
   $$\tilde{c} = \mathbf{1}_{\text{present}} \cdot \operatorname{concat}\!\Bigl(s_0\,\operatorname{rms}_0(\text{ctx}_0),\; s_1\,\operatorname{rms}_0(\text{ctx}_1)\Bigr) \in \mathbb{R}^{B \times T \times 64},$$
   $$h_{\text{lm}} = h + W_{\text{copy\_out}}\,\tilde{c}, \qquad W_{\text{copy\_out}} \in \mathbb{R}^{d \times 64}.$$
3. Feed $h_{\text{lm}}$ into the unchanged tied LM head (`emb[:V]`) and `CopyCE` (`FusedLinearCopyCE` / `_LinearCE`). Apply the exact same annealed `pointer_dropout` mask (`drop_buf: 0.10 → 0.0` under `H3`/`J2`) to `present` during training so the trunk cannot over-rely on `copy_out` during plateau.

**Why This Works (Three Compounding Effects):**
- **64× Value-Rank Unlock:** `pointer.v` and `copy_kv`'s V-cache immediately receive full rank-64 semantic gradients directly from the vocabulary cross-entropy loss (`emb[:V]`).
- **Non-Verbatim Document Retrieval:** When a document defines `parse_json_stream` or `Marie Skłodowska-Curie` 2,000 tokens earlier and the next token is a *related* non-identical symbol (`json_err`, `Radium`, plural/tense inflection, method name), literal `scatter_add` gets `target_mass = 0`, whereas `copy_out(ctx_1)` directly injects the retrieved 32-dim semantic feature into `h_lm` to boost the exact target vocabulary cluster — effectively giving Kora a **13th (15th) global document-memory value readout at 0 B extra KV**!
- **Exact `BayesianCopyGuard B3` & `ConfidenceGuard` Safety:** Because `ctx` attends strictly to same-document causal positions `s <= t` (using `k[s] = key[s-1]` and `v[s] = v(h[s])`, never seeing `y[t]`), `h_lm` is a strictly causal representation before predicting `y[t]`. `ConfidenceGuard` receives exact `log max softmax(head(h_lm))` and `B3`'s `≤ 1.0`-bit worst-case regret law holds unchanged.

#### Exact Iso-Cost Contract & `510M-A160M` Mapping
- **Arena (`103M`, `d = 512`):**
  - Added: `copy_out: Linear(64, 512, bias=False)` (`+32,768` params, `+65,536` FLOPs) + `copy_out_ctrl` (`+6` scalars).
  - **Compensation:** **`L2–L9` shared FFN `−4` units each** (`−32 × 1,024 = −32,768` params, `−65,536` FLOPs) + **`L10 post FoldedNorm(+6)`** (`19 → 25`).
  - **Verified CPU `FlopCounterMode`:** `stored = 103,823,888 (Δ = 0)`, `active = 56,637,968 (Δ = 0)`, `flops = 119,826,562 (Δ = 0)`, `Δ KV = 0 B`, `fut = 0.0`, `bos = 0.0`.
- **Production (`510M-A160M`, `d = 768`):**
  - Added: `copy_out: Linear(64, 768, bias=False)` (`+49,152` params, `+98,304` FLOPs) + `copy_out_ctrl` (`+6` scalars).
  - **Compensation:** **`L13` shared FFN `−32` units** (`1440 → 1408`, **exact 16-aligned for FP8!** `−49,152` params, `−98,304` FLOPs) + **`L10 post FoldedNorm(+6)`**. Net `Δ stored = 0`, `Δ active = 0`, `Δ matrix FLOPs = 0`, `Δ KV = 0 B`.

#### Hardware Speed, Scale-Invariance & Drop-In Sketch
- **Hardware:** `4` lines of pure PyTorch after `rocm_copy_pass3._Copy` (ROCm Pass 3) or `apply_flash_dual_copydoc` (Blackwell `FlashDualCopyDoc`) — **zero HIP/Triton kernel rewrites** (`≈ −0.1%` overhead). `copy_out.weight [d, 64]` has short side `r = 64 % 32 == 0` and joins the exact existing `(64, d)` `NorMuon` batch on both GPUs (`0` new polar buckets).
- **Scale-Invariance (`64M → 4K @ 45B`):** At `T = 4096`, documents are `4×` longer and carry far denser long-range non-verbatim entity/code co-occurrence (especially when paired with FFD bin-packing in `510M`). Meanwhile `copy_out` shrinks to just `0.032%` of `510M` active parameters while unlocking `524 KiB` of `copy_kv` V-cache per lane.
- **Optimizer Groups:** `copy_out.weight` (`std = 0.02 / sqrt(2*L)`) → `NorMuon + CWD`; `copy_out_ctrl` (`0.0` init, exact step-0 neutrality, non-zero step-1 gradient via `copy_out`) → `control` (`mult=8 → 2` under `J1`, `wd=0`).
- **Falsification Test:** Log effective rank (SVD entropy) of trained `pointer.v.weight` (compare against `Kora v2.5` rank-1 collapse), trained `copy_out_ctrl` magnitudes (`|s_0|, |s_1|`), and **`base_only` BPB & `LAMBADA` gain** (not just `mix`!). If `||h_delta|| / ||h|| < 0.005` AND `base_only` BPB does not improve by `≤ −0.0010` at `256M`, KILL.

```python
# Inside DualCopyDoc.__init__ (after super().__init__(c)):
self.copy_out = v11_core.Linear(64, c.d, bias=False)
nn.init.normal_(self.copy_out.weight, std=0.02 / math.sqrt(2 * c.layers))
self.copy_out_ctrl = nn.Parameter(torch.zeros(2, 3))  # [head, (bias, w_peak, w_sharp)]

# Inside DualCopyDoc.forward / rocm_copy_pass3.pointer / apply_flash_dual_copydoc
# (immediately after ctxs=[ctx_0, ctx_1], peaks, sharps, and annealed `present` are computed):
c_parts = []
for m in (0, 1):
    w_m = self.copy_out_ctrl[m].float()
    s_m = 0.5 * torch.tanh(w_m[0] + w_m[1] * (peaks[m] / 8.0) + w_m[2] * sharps[m])
    c_parts.append(F.rms_norm(ctxs[m].float(), (32,), eps=1e-5) * s_m.unsqueeze(-1))
ctx_gated = torch.cat(c_parts, dim=-1) * present.to(torch.float32).unsqueeze(-1)
h_delta = self.copy_out(ctx_gated.to(h.dtype))
# In Model.features: return h + info["pointer"]["h_delta"], info
```

---

### 2.3 `Q3_ContextKeyedEngram` — 8-Subspace Context-Keyed Collision Rejection & Bilinear Modulation for `SkipHashEngram`

**Target Subsystem:** `Static Engram` (`N2_SkipHashEngram`, `8.52M` active params @ `103M` / `25.17M` @ `510M`, injected at `L1, L10`).  
**Expected `256 MiB` `ΔMix BPB` vs `Kora v2.5`:** **`−0.0016 … −0.0040`** (`code`, `wiki`, `rare`, `en`; widens dramatically at `45B`!).

#### Mechanism & Mathematical Formulation
`N2_SkipHashEngram` packs `8` independent `[N, 16]` hash lookups (`3× bigram (b, z)`, `3× trigram (a, b, z)`, `2× skip-bigram (a, z)`) into `mem ∈ ℝ^{B×T×8×16}`, then pushes all 8 slices through ONE saturated scalar gate (`0.9999` at `L1`, `0.984` at `L10`) and a static linear `out[index](mem)`.

`Q3_ContextKeyedEngram` keeps the exact hash lookup kernel (`rocm_copy_pass3.static_memory` and `N2` `[262144, 16]` tables 100% untouched!) and upgrades ONLY the two injection sites (`L1` and `L10`):
1. Remove the saturated 1-scalar `memory.gates.{0, 1}` (`Linear(d + 128, 1)`).
2. At each site `idx ∈ {0, 1}`, project RMS-normalized trunk state $\hat{h} = \operatorname{rms}_0(h)$ through ONE `NorMuon`-orthogonalized matrix `ctx_key[idx]: Linear(d, 128, bias=False)` reshaped to $k \in \mathbb{R}^{B \times T \times 8 \times 16}$.
3. **Per-Slice Semantic Collision-Rejection Gate ($\alpha_s$):**
   $$\alpha_s = \sigma\!\Bigl(\tau_s\,\langle \hat{k}_s,\; \hat{m}_s\rangle + b_s\Bigr) \in (0, 1), \qquad s \in \{0..7\},$$
   where $\tau_s = \exp(\text{clamp}(\text{slice\_log\_tau}_s, \ln 0.5, \ln 16))$ (`init = ln 4.0`) and `slice_bias` $b_s$ (`init = 0.5`, $\sigma(0.5) = 0.622$ — immediately open and non-saturated!). When hash slice $s$ suffers a heavy-hitter collision with an unrelated domain/syntax n-gram, $\langle \hat{k}_s, \hat{m}_s\rangle < 0 \implies \alpha_s \to 0$, **surgically zeroing only the collided slice** while keeping the other 7 clean slices intact!
4. **Per-Channel Context-Conditioned Bilinear Modulation (`mod_gain ∈ ℝ^{8×16}`, `init = 0.0`):**
   $$\tilde{m}_s = \alpha_s \cdot \Bigl(m_s \odot \bigl(1 + \tanh(\gamma_s) \odot \tanh(k_s)\bigr)\Bigr), \qquad h_{\text{out}} = h + W_{\text{out}}[\text{idx}]\bigl(\operatorname{flatten}(\tilde{m})\bigr).$$
   Every retrieved n-gram slice becomes a context-conditioned representation (e.g., `"self ."` or `"of the"` adapts dynamically to code vs. math vs. biography) using the exact same `k_s` tensor already in SRAM — `0` extra matrix FLOPs!

#### Exact Iso-Cost Contract & `510M-A160M` Mapping
- **Arena (`103M`, `d = 512`, `2` sites `L1, L10`):**
  - Removed: `gates.{0,1}` (`2 × 640 = 1,280` matrix params, `2,560` FLOPs, `2` biases).
  - Added: `ctx_key.{0,1}` (`2 × 65,536 = 131,072` matrix params, `262,144` FLOPs) + `mod_gain.{0,1}` (`256` params, `0` matrix FLOPs) + `slice_log_tau/bias` (`32` scalars).
  - Net params: `131,072 + 256 − 1,280 = +130,048` (**exact `127 × 1,024`!**) + `+30` scalars.
  - **Compensation:** **`L2–L8` shared FFN `−16` units (`−112`) and `L9` `−15` units (`−127` total = `−130,048` params, `−260,096` FLOPs)** + **`L1 post FoldedNorm(30)`**.
  - **Verified CPU `FlopCounterMode`:** `stored = 103,823,888 (Δ = 0)`, `active = 56,637,968 (Δ = 0)`, `flops = 119,826,050 (Δ = −512 ≤ 0)`, `Δ KV = 0 B`, `fut = 0.0`, `bos = 0.0`.
- **Production (`510M-A160M`, `d = 768`, `2` sites `L1, L10`):**
  - Removed: `gates.{0,1}` (`2 × 896 = 1,792` matrix params, `3,584` FLOPs, `2` biases).
  - Added: `ctx_key.{0,1}` (`2 × 98,304 = 196,608` matrix params, `393,216` FLOPs) + `mod_gain.{0,1}` (`256`) + `32` scalars.
  - Net params: `196,608 + 256 − 1,792 = +195,072` (**exact `127 × 1,536`!!**) + `+30` scalars!
  - **Compensation:** **`L2–L8` shared FFN `−16` units and `L9` `−15` units (`−127` units = `−195,072` params, `−390,144` FLOPs — only `0.7%` of `510M` shared FFN, unlocking `25.17M` Engram params = `128×` leverage!)** + **`L1 post FoldedNorm(30)`**. Net `Δ stored = 0`, `Δ active = 0`, `Δ matrix FLOPs = −512 ≤ 0`, `Δ KV = 0 B`.

#### Hardware Speed, Scale-Invariance & Drop-In Sketch
- **Hardware:** Runs at only `2` layers (`L1` and `L10`), leaving `rocm_copy_pass3.static_memory`, `_bridge_body`, `_Grouped`, and `FlashDualCopyDoc` 100% untouched (`≈ −0.2%` ROCm / `≈ −0.1%` Blackwell). `ctx_key.{0,1}.weight [128, d]` shares the **exact `(128, d)` `NorMuon` bucket** already created by `memory.out.{0,1}.weight [d, 128]` (`0` new polar buckets!). Composes directly with `J4`'s `[4, N, 16]` Subtable-Isolated Lazy Sparse Sinkhorn.
- **Scale-Invariance (`64M → 45B`):** Hash-table occupancy increases monotonically with corpus token diversity (`65.8M → 45B`). Context-keyed collision rejection turns `8`-slice redundancy into an error-correcting memory code whose advantage over blind gating **grows steeply** from `64M → 256M → 45B`.
- **Optimizer Groups:** `ctx_key.{0,1}.weight` → `NorMuon + CWD` (`(128, d)` bucket); `mod_gain, slice_log_tau, slice_bias` → `control` (`mult=8 → 2` under `J1`, `wd=0`).
- **Falsification Test:** Log per-slice gate mean & std `std(alpha_s)` across tokens at `L1` and `L10`, plus the mean gate difference `E[alpha_s | uncollided] − E[alpha_s | rare/collided]` on held-out tokens and `mean(|mod_gain|)`. If `std(alpha_s) < 0.05` on all 8 slices (collapsing back to constant open) and `ΔMix > −0.0008` at `256M`, KILL.

```python
class ContextKeyedSkipHash(v25_arms.SkipHashStatic):
    def __init__(self, c):
        super().__init__(c)
        del self.gates
        self.ctx_key = nn.ModuleList(v11_core.Linear(c.d, 2 * c.mem, bias=False) for _ in c.static_layers)
        self.mod_gain = nn.ParameterList(nn.Parameter(torch.zeros(8, 16)) for _ in c.static_layers)
        self.slice_log_tau = nn.ParameterList(nn.Parameter(torch.full((8,), math.log(4.0))) for _ in c.static_layers)
        self.slice_bias = nn.ParameterList(nn.Parameter(torch.full((8,), 0.5)) for _ in c.static_layers)

    def inject(self, h, mem, index):
        h_hat = F.rms_norm(h.float(), (self.c.d,), eps=1e-5).to(h.dtype)
        k = self.ctx_key[index](h_hat).float().unflatten(-1, (8, 16))
        m = mem.float().unflatten(-1, (8, 16))
        cos_sim = (F.normalize(k, dim=-1, eps=1e-8) * F.normalize(m, dim=-1, eps=1e-8)).sum(-1)
        tau = self.slice_log_tau[index].clamp(math.log(0.5), math.log(16.0)).exp()
        alpha = v11_core.gate_sigmoid(self, tau * cos_sim + self.slice_bias[index]).unsqueeze(-1)
        m_mod = alpha * (m * (1.0 + torch.tanh(self.mod_gain[index]) * torch.tanh(k)))
        return h + self.out[index](m_mod.flatten(-2).to(h.dtype))
```

---

### 2.4 `Q4_GramSchmidtDepthRoute` — Signed Gram-Schmidt Depth Orthogonalization & Cosine-Aware `DepthRoute` / `DepthBackout`

**Target Subsystem:** `DepthRoute` (`L1..L11`) + `DepthBackout` (`G3`).  
**Expected `256 MiB` `ΔMix BPB` vs `Kora v2.5`:** **`−0.0012 … −0.0032`** (`en`, `cosmo`, `wiki`, `rare`; **`0` FFN trim!**).

#### Mechanism & Mathematical Formulation
`Kora v2.5`'s `256 MiB` diagnostics showed `L10–L11` slamming `DepthRoute` to `99.8%` OFF (`id_logit = 4.29, 5.44`) because positive softmax cannot subtract stale checkpoints, while `G3_DepthBackout` jumped `12×` from `64M → 256M` (`lam = [+0.055, +0.026, +0.098]`). Yet static `G3` subtracts the exact same scalar multiple $\lambda_j\,\text{bank}_j$ regardless of whether $x$ is positively aligned, orthogonal, or anti-aligned with $\text{bank}_j$!

For any unit-RMS checkpoint $\text{bank}_j \in \mathbb{R}^D$ and current state $x \in \mathbb{R}^D$ with $\text{scale} = \operatorname{rms}(x)$ and $\hat{x} = x / \text{scale}$, the **exact orthogonal projection** of $x$ onto $\text{bank}_j$ is:
$$\operatorname{proj}_{\text{bank}_j}(x) = \text{scale} \cdot c_j \cdot \text{bank}_j, \qquad c_j = \frac{1}{D}\langle \hat{x},\; \text{bank}_j \rangle \in [-1, 1].$$
`Q4_GramSchmidtDepthRoute` upgrades BOTH `DepthRoute` (`L1..L11`) AND `G3_DepthBackout` using the **exact unchanged `KoraFlash` pre-route checkpoints** (`L0, L3, L6, L9` arena; `L0, L3, L6, L9, L12` `510M`):
1. **Cosine-Aware Positive Pull (`L1..L11`):** Condition the `DepthRoute` pull logits on current-state alignment $c_j$:
   $$s_j = \langle q_i,\; \text{bank}_j\rangle + \gamma_i\,c_j, \qquad (w_{\text{id}}, w_1, \dots, w_K) = \operatorname{softmax}\bigl([b_i + \ln K,\, s_1, \dots, s_K]\bigr).$$
2. **Fused Signed Gram-Schmidt Depth Backout (`L1..L11`, ONE single `bmm` → `Δ matrix FLOPs = 0`!):**
   Combine positive pull and token-adaptive Gram-Schmidt orthogonalization into a single signed coefficient vector `net_w` before reading `bank`:
   $$\text{net\_w}_{i,j} = w_{i,j} - \Bigl(\lambda_{i,j} + \tanh(\mu_{i,j})\,c_j\Bigr), \qquad x_{\text{routed}} = w_{\text{id}}\,x + \text{scale} \sum_{j=1}^K \text{net\_w}_{i,j}\,\text{bank}_j.$$
   When $\mu_{i,j} > 0$, subtracting $\tanh(\mu_{i,j})\,\operatorname{proj}_{\text{bank}_j}(x)$ **strictly contracts the redundant projection** along $\text{bank}_j$ regardless of sign, before `L4–L11` Attention & MoE run! When $\gamma_i = \lambda_{i,j} = \mu_{i,j} = 0$ at init, `Q4` is **bit-for-bit identical to `Kora v2.5`**.
3. **Token-Adaptive Gram-Schmidt `G3+` Readout (after `L11` / `L13`):**
   Upgrade `G3_DepthBackout` with cosine-conditioned final stream mixing $\beta_t = \operatorname{clip}(\beta + 0.25\,\tanh(\beta_{\cos})\,\cos(x^0, x^1), 0, 1)$ and Gram-Schmidt readout backout $\tilde{\lambda}_j = \lambda_j + \tanh(\mu_{\text{fin}, j})\,c_j$ across `L3, L6, L9` (`L3, L6, L9, L12` at `510M`).

#### Exact Iso-Cost Contract & `510M-A160M` Mapping
- **Arena (`103M`, `12L`, `K_sum = 29` visible anchor slots across `L1..L11`):**
  - Added: `cos_gamma (11)` + `back_lam (29)` + `back_gs (29)` + `backout_gs (3)` + `backout_beta_cos (1)` = **`+73` scalars (`0` matrices, `0` FFN trims!)**.
  - **Compensation:** **`L11 post FoldedNorm(73)`**.
  - **Verified CPU `FlopCounterMode`:** `stored = 103,823,888 (Δ = 0)`, `active = 56,637,968 (Δ = 0)`, **`flops = 119,826,562 (Δ = 0)`** (exact single `bmm`!), `Δ KV = 0 B`, `fut = 0.0`, `bos = 0.0`.
- **Production (`510M-A160M`, `14L`, stride-3 checkpoints `0,3,6,9,12`, `K_sum = 39` across `L1..L13`):**
  - Added: `cos_gamma (13)` + `back_lam (39)` + `back_gs (39)` + `backout_gs (4)` + `backout_beta_cos (1)` = **`+96` scalars (`0` FFN trims!)**.
  - **Compensation:** **`L13 post FoldedNorm(96)`**. Net `Δ stored = 0`, `Δ active = 0`, `Δ matrix FLOPs = 0`, `Δ KV = 0 B`.

#### Hardware Speed, Scale-Invariance & Drop-In Sketch
- **Hardware:** Pure `[B, T, K, D]` (`K <= 4` arena, `<= 5` `510M`) pointwise reductions + single `bmm` (`rocm_fast.depth_forward` path — `≈ −0.1%` ROCm, `≈ 0.0%` Blackwell under Inductor fusion, `0` HIP rewrites). Checkpoints are captured *before* `DepthRoute` from `read_streams(streams)` — **`100%` bit-identical `KoraFlash` tap contract!**
- **Scale-Invariance (`64M → 45B`):** `G3` grew `12×` stronger from `64M → 256M` because longer training builds sharper depth specialization (early = lexical, mid = entity/syntax, late = next-token). At `14L` (`510M`) and `45B` tokens, mid-depth orthogonalization at `L6–L13` becomes strictly more valuable while paying **zero FFN parameter tax**.
- **Optimizer Groups:** All `73` (`96`) scalars → `control` (`mult=8 → 2` under `J1`, `wd=0`, matching `J4`'s `G3` control rescue).
- **Falsification Test:** Log per-layer `back_lam`, `tanh(back_gs)`, `cos_gamma`, and `L10/L11` `depth_id_logits`. Verify that deep layers (`L6–L11`) learn non-trivial Gram-Schmidt projection (`max |tanh(back_gs)| > 0.05`) on `L3/L6/L9` anchors while keeping `L0` echo safe. If `max |back_lam|, |tanh(back_gs)| < 0.015` everywhere and `ΔMix > −0.0005` at `256M`, KILL.

```python
class GramSchmidtDepthRoute(v11_core.DepthRoute):
    def __init__(self, c, k_vis: int):
        super().__init__(c)
        with torch.no_grad():
            self.identity_logit.fill_(2.2)
            self.value_logits.fill_(-1.5)
        self.cos_gamma = nn.Parameter(torch.tensor(0.0))
        self.back_lam = nn.Parameter(torch.zeros(k_vis))
        self.back_gs = nn.Parameter(torch.zeros(k_vis))

    def forward(self, x, bank):
        with torch.autocast(x.device.type, enabled=False):
            b, t, k, d = bank.shape
            xf = x.float()
            scale = (xf.square().mean(-1, keepdim=True) + 1e-5).sqrt()
            x_hat = xf / scale
            c_align = (x_hat.unsqueeze(-2) * bank).mean(-1)  # [B, T, K] in [-1, 1]
            score = v11_core.linear(bank, self.query[None]).squeeze(-1) + self.cos_gamma * c_align
            null = (self.identity_logit + math.log(k)).expand(b, t, 1)
            weights = torch.cat((null, score), -1).softmax(-1)
            net_w = weights[..., 1:] - (self.back_lam + torch.tanh(self.back_gs) * c_align)
            read = torch.bmm(net_w.reshape(b * t, 1, k), bank.reshape(b * t, k, d)).view(b, t, d)
            routed = (xf * weights[..., :1] + scale * read).to(x.dtype)
        return routed, weights.detach()

# Final G3+ readout (inside Model.features, using identical checkpoints[..., 1:4, :] / 1:5 at 510M):
x0, x1 = streams.unbind(-2)
cos_01 = (F.rms_norm(x0.float(), (d,), eps=1e-5) * F.rms_norm(x1.float(), (d,), eps=1e-5)).mean(-1, keepdim=True)
beta = (self.backout_beta.float() + 0.25 * torch.tanh(self.backout_beta_cos.float()) * cos_01).clamp(0.0, 1.0)
h_fin = beta * x0.float() + (1.0 - beta) * x1.float()
rho = h_fin.square().mean(-1, keepdim=True).add(1e-5).sqrt()
c_taps = checkpoints[..., 1:, :].float()
c_align = ((h_fin / rho).unsqueeze(-2) * c_taps).mean(-1)
eff_lam = self.backout_lam.float() + torch.tanh(self.backout_gs.float()) * c_align
h = self.final((h_fin - rho * (eff_lam.unsqueeze(-1) * c_taps).sum(-2)).to(x0.dtype))
```

---

### 2.5 `Q5_KroneckerAttnGate` — RoPE/NoPE-Aware Factorized Elementwise GQA Output Gate

**Target Subsystem:** All `12` (`14`) GQA Attention Blocks (`output_gate` path, completely *after* `_Flash` and *before* `self.out`).  
**Expected `256 MiB` `ΔMix BPB` vs `Kora v2.5`:** **`−0.0012 … −0.0030`** (`en`, `cosmo`, `code`; grows substantially at `510M` `12/4 GQA`!).

#### Mechanism & Mathematical Formulation
Every Attention layer in `Kora v2.5` uses a headwise scalar gate `a = a * sigmoid(output_gate(z)).unsqueeze(-1)` (`[H, d]`). Under GQA (`8/4` in `103M`, **`12/4` = 3 query heads per KV head in `510M`!**), sibling query heads share the exact same 64-dim value vector $V_j$ and cannot select disjoint feature channels out of $V_j$. Full elementwise gating (`K1`) was killed at `+3.10M` params (`−252` FFN units/layer), and naive rank-64 `B(A(z))` (`C2`) still burned `+737K` params (`−60` FFN units/layer).

`Q5_KroneckerAttnGate` achieves full `[B, T, H, 64]` query-conditioned elementwise gating at **`1/15`th** the cost of `K1` and **`1/4`th** the cost of `C2`, respecting Kora's exact `50%` Partial-RoPE channel layout (`RoPE = {0..15, 32..47}`, `NoPE = {16..31, 48..63}`):
1. Keep existing `output_gate: Linear(d, H, bias=False)` intact (preserving exact step-0 neutrality!).
2. Project `z` through a `32`-dim bottleneck `chan_gate: Linear(d, 32, bias=False)` followed by parameter-free RMSNorm:
   $$u = \operatorname{rms}_0\bigl(W_{\text{cg}}\,z\bigr) \in \mathbb{R}^{B \times T \times 32}.$$
3. Apply a learned **per-head signed polarity tensor `chan_pol ∈ ℝ^{H × 2 × 32}`** (`init = 0.0`, `0` matrix FLOPs!), giving every query head $h \in \{0..H-1\}$ independent signed modulation of its 32 RoPE-half value channels (`chan_pol[h, 0, :]`) and its 32 NoPE-half value channels (`chan_pol[h, 1, :]`):
   $$\Delta g^{\text{rope}}_{h, k} = M_{h, 0, k}\, u_k, \qquad \Delta g^{\text{nope}}_{h, k} = M_{h, 1, k}\, u_k, \qquad k \in \{0..31\},$$
   interleaved into the exact 64-channel RoPE/NoPE layout `[r[0:16], n[0:16], r[16:32], n[16:32]]`:
   $$G_{h, c}(z) = \sigma\!\Bigl(g^{\text{head}}_h(z) + \Delta g_{h, c}(z)\Bigr), \qquad a'_{h, c} = G_{h, c}(z) \cdot a_{h, c}.$$
   - Because $M_{2j, :, k}$ and $M_{2j+1, :, k}$ (or $M_{3j}, M_{3j+1}, M_{3j+2}$ at `510M`) can take **opposite signs**, sibling GQA heads dynamically extract **orthogonal subsets of channels** from their shared $V_j$ on every token!
   - At step 0 ($M = 0$), $G_{h,c} \equiv \sigma(g^{\text{head}}_h)$ **bit-for-bit identical to `Kora v2.5`**; on step 1, `u = rms_0(W_cg z)` is non-zero $O(1)$, giving full-rank immediate gradient to $M$, and full-rank `r = 32` `NorMuon` updates to `W_cg` from step 2 onward.

#### Exact Iso-Cost Contract & `510M-A160M` Mapping
- **Arena (`103M`, `12L`, `d = 512`, `H = 8`):**
  - Added: `12 × (16,384 + 512) = 196,608` matrix params (`393,216` FLOPs) + `6,144` elementwise params (`0` matrix FLOPs) = **`+202,752` params (`exact 198 × 1,024`!)**.
  - **Compensation:** **`L0, L1, L8, L9, L10, L11` `−16` FFN units (`16`-aligned on all 4 dense layers!) and `L2–L7` `−17` units** (`−198` units = `−202,752` params, `−405,504` FLOPs; `0` `FoldedNorm` needed!).
  - **Verified CPU `FlopCounterMode`:** `stored = 103,823,888 (Δ = 0)`, `active = 56,637,968 (Δ = 0)`, `flops = 119,814,274 (Δ = −12,288 ≤ 0)`, `Δ KV = 0 B`, `fut = 0.0`, `bos = 0.0`.
- **Production (`510M-A160M`, `14L`, `d = 768`, `H = 12`):**
  - Added: `14 × (24,576 + 768) = 344,064` matrix params (`688,128` FLOPs) + `10,752` elementwise params (`0` matrix FLOPs) = **`+354,816` params (`exact 231 × 1,536`!! — only `0.23%` of active params!)**.
  - **Compensation:** **`L0–L12` `−16` FFN units (keeping 13/14 layers 100% `16`-aligned for Blackwell FP8!) + `L13` `−23` units** (`−231` units = `−354,816` params, `−709,632` FLOPs; remember `L13` is already BF16-protected in `docs/blackwell_510m_compute_multipliers.md`). Net `Δ stored = 0`, `Δ active = 0`, `Δ matrix FLOPs = −21,504 ≤ 0`, `Δ KV = 0 B`.

#### Hardware Speed, Scale-Invariance & Drop-In Sketch
- **Hardware:** Executes completely **after** `_QKVLinear`, `_QKVPost`, and `_Flash` inside `_bridge_body`, preserving 100% of ROCm Pass 2/3 Attention + MoE HIP kernels (`≈ −0.4%` ROCm / `≈ −0.2%` Blackwell). `chan_gate.weight [32, d]` has `r = 32 % 32 == 0`, joining the **exact existing `(32, d)` `NorMuon` bucket** (`semantic.*.query` & `J4` `pointer.{q,k}`) with `0` new polar buckets!
- **Scale-Invariance (`64M → 510M @ 45B`):** Strictly **stronger** at `510M-A160M` for two geometric reasons: (1) GQA compression jumps `2:1 → 3:1` (`12/4 GQA`), intensifying sibling value contention, and (2) `chan_gate`'s relative active-param cost drops `1.6×` (`0.36% → 0.23%`) because head dimension stays `64` while $d$ grows `512 → 768`.
- **Optimizer Groups:** `chan_gate.weight` (`[32, d]`) → `NorMuon + CWD`; `chan_pol` (`[H, 2, 32]`) → `control` (`mult=8 → 2` under `J1`, `wd=0`).
- **Falsification Test:** Compute sibling cosine similarity $\cos(M_{2j}, M_{2j+1})$ across GQA pairs (negative/near-zero cosine confirms sibling channel specialization!) and within-head gate variance `std_c(G_{h,c})`. If `std_c(G_{h,c}) < 0.03` across all layers and `ΔMix > −0.0008` at `256M`, KILL.

```python
# Added inside FrontierBlock.__init__:
self.chan_gate = v11_core.Linear(c.d, 32, bias=False)
self.chan_pol = nn.Parameter(torch.zeros(c.heads, 2, 32))

# Inside FrontierBlock.forward / _bridge_body (right after self.attention, before self.out):
a, value0 = self.attention(z_q, rope, allowed, cache, idx, value0, route)
u = F.rms_norm(self.chan_gate(z_q).float(), (32,), eps=1e-5)
d_rope = u.unsqueeze(-2) * self.chan_pol[:, 0, :].float()  # [B, T, H, 32]
d_nope = u.unsqueeze(-2) * self.chan_pol[:, 1, :].float()  # [B, T, H, 32]
delta_g = torch.cat((d_rope[..., :16], d_nope[..., :16], d_rope[..., 16:], d_nope[..., 16:]), -1)
gate = v11_core.gate_sigmoid(self, self.output_gate(z_q).float().unsqueeze(-1) + delta_g)
a = a * gate.to(a.dtype)
```

---

## 3. Ideas Considered & Self-Killed

Each candidate below looked tempting on paper and was rejected mathematically or via direct inspection of `rocm_fast.py`, `rocm_copy_pass3.py`, `blackwell_triton_ops.py`, and `run_dream_s2b_256m_apex_pass2/results.json`:

| Self-Killed Idea | Why Tempting | Decisive Mathematical & Hardware Kill Reason |
|---|---|---|
| **1. Paired Cross-Gated `ReLU²` inside MoE Experts (`PairReLU²`: $h_{2k} = \operatorname{ReLU}(u)\operatorname{ReLU}(u + \alpha v)$)** | Injects `SwiGLU`-style cross-neuron gating & inhibition at full `576` width (`0` extra matrices, `Δ FLOPs = 0`). | **Hardware kill on RX 7900 XTX Pass 2/3 & Blackwell:** `rocm_fast.py` `_Grouped` (`moe_up` / `moe_ddown` in `rocm_ops.hip`) fuses unary `ReLU(a)^2` directly into the `12×576` HIP GEMM epilogue; changing it forces fallback out of `_Grouped` (`−18.6 ms/step` = **`−8%` slowdown** without custom HIP rewrites!). Likewise `blackwell_triton_ops.py` `_expert_activation` expects unary `ReLU²` for FP8 `grouped_mm`. |
| **2. Depth-Local Cross-Layer Markov MoE Router Trajectory ($s^{(l)} = W_r z^{(l)} + T^{(l)} \operatorname{softmax}(s^{(l-1)})$)** | Only `+1,008` params (`7 × 12 × 12`), gives `L3–L9` routers visibility across Bus-1 blindness and sends gradients to unselected rows without `N3`'s gain instability. | **Churn-cascade & empirical kill:** Under loss-free EMA load balancing (`router_churn = 0.249` in `Kora v2.5`), feeding `s^{(l-1)}` forward propagates expert flips multiplicatively down `L2 → L9`, destabilizing load balance. Furthermore, `mHC2` (`hc[1]`) *deliberately* isolates MoE routing onto Bus 1 (`a ≤ 0.044`), and giving routers Bus-0 access in `N1_CrossBus` failed to win cleanly (`−0.00056, p = 0.906`). |
| **3. Data-Dependent Multi-Depth Value Shortcut (`V_prev` / Gated `V0`)** | `V_{l-1}` lives only in the current forward tile (`0 B` extra KV cache), and token-dependent `V0` gating could outperform static `value_logits [4]`. | **ROCm Pass 2/3 `_QKVPost` kill:** `rocm_fast.py` line 899 (`_qkv_attention`) hardcodes `route.value_logits.shape == (4,)` static `V0` lerp inside the fused `qkv_post` / `qkv_backward` HIP kernels (`QK-Norm + RoPE + V0 lerp`). Replacing it breaks `_QKVPost` (`−3%..−4%` wall-clock regression on RX 7900 XTX). |
| **4. Learned Biases / Channel-Wise Mixing Inside `mHC2` (`HyperConnection`)** | `HyperConnection.proj` uses `bias=False` with hardcoded `+3.0, +0.2, −0.2`, forcing weights to fight static offsets (`a ≈ 0.0003` at `L1`). | **Fused-bridge kill:** Both `rocm_fast.py` (`_HCEntry`/`_HCExit`: `hc_start2`, `hc_middle2`, `hc_combine`) and `blackwell_triton_ops.py` (`triton_hc_read` / `triton_hc_write`) hardcode `(4, 2*d)` zero-bias projections and exact shift constants; breaking them costs `−10%..−12%` wall-clock on RX 7900 XTX for negligible gain (the RMS-normalized `2d` input already spans bias shifts cleanly). |
| **5. 3-Gram / 4-Gram Exact Match Tier Inside `DualCopyDoc` (`C5+`)** | Could sharpen long-identifier verbatim copying in `Code` and `Wiki` at `4K` context. | **Dual-kernel & redundancy kill:** Requires expanding `cache.ids` (`context+2 → context+3`) and rewriting BOTH `rocm_copy_pass3.py` (`meta [B,T,5]` HIP kernel) AND `blackwell_flash_copydoc_ce.py` (`_copydoc_fwd_pass1_kernel` Triton kernels). Moreover, `Witness`'s recursive diagonal shift ALREADY chains verbatim matches of arbitrary length `n = 2, 3, ..., 50+` cleanly. |
| **6. Input-Gated Dynamic `CanonConv` (`z = y + (g_t − 1)(y − w_0 x)`)** | Keeps `_WindowCanon` intact via `lag = y − w_0 x` and lets `CanonConv` turn off lag smearing at sentence/clause boundaries (`canon_lag_energy_max = 0.318`). | **Overlap & budget priority kill:** Hydrogen's `J1_WakeTaperPhaseLR` (`canon` mult `10 → 2`) already cures `C1`'s late-run `canon_lag_energy_max` overshoot (`0.376 → <0.25`) at **`0` params, `0` FLOPs, `0%` runtime**. Spending `~50K–100K` FFN params + `24` extra branch gates (`−0.5%` wall-clock) has strictly lower ROI per param/ms than `Q1–Q5` (keep in reserve only if `J1` leaves residual `Canon` over-smearing at `4K`). |

---

## 4. Composition Blueprint (`Q_Stack` + `J_Stack`) & RX 7900 XTX Verification Protocol

### 4.1 Exact `Δ = 0` Composition of `Q_Stack` (`Q1–Q5`) and `J_Stack` (`J1–J5`)

Every architectural arm `Q1–Q5` has **completely disjoint `FoldedNorm` hosts**, **strictly additive FFN trims**, **zero new `NorMuon` polar buckets**, and **100% clean ownership under Hydrogen's `J1–J5` optimizer/dynamics stack**:

| Layer / Resource | `Kora v2.5` (`F0_v25`) | `Q1` | `Q2` | `Q3` | `Q4` | `Q5` | **`Q_Stack` (`103M` Verified)** | **`Q_Stack` (`510M-A160M`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`L0` FFN / `post Fold`** | `2304` / `0` | `0` / `+361` | `0` / `0` | `0` / `0` | `0` / `0` | `−16` / `0` | **`2288` / `361`** (`16`-aligned!) | `3152` / `105` (`16`-aligned!) |
| **`L1` FFN / `post Fold`** | `2304` / `0` | `0` / `0` | `0` / `0` | `0` / `+30` | `0` / `0` | `−16` / `0` | **`2288` / `30`** (`16`-aligned!) | `3152` / `30` (`16`-aligned!) |
| **`L2–L7` Shared FFN** | `1152` | `0` | `−4` | `−16` | `0` | `−17` | **`1115`** (`−3.2%` of shared) | `1408` (`−16 Q3, −16 Q5`, `16`-aligned!) |
| **`L8` Shared FFN** | `1104` | `−11` | `−4` | `−16` | `0` | `−16` | **`1057`** (`−4.3%`) | `1408` (`−16 Q3, −16 Q5`, `16`-aligned!) |
| **`L9` Shared FFN** | `1054` | `0` | `−4` | `−15` | `0` | `−16` | **`1019`** (`−3.3%`) | `1409` (`−15 Q3, −16 Q5`) |
| **`L10` FFN / `post Fold`** | `2256` / `19` | `0` / `0` | `0` / `+6` | `0` / `0` | `0` / `0` | `−16` / `0` | **`2240` / `25`** (`16`-aligned!) | `1424` / `+6` (`16`-aligned!) |
| **`L11` FFN / `post Fold`** | `2256` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `+73` | `−16` / `0` | **`2240` / `73`** (`16`-aligned!) | `1424` / `0` (`16`-aligned!) |
| **`L12` / `L13` (`510M` only)** | `1440` / `1440` | `L12 −11` | `L13 −32` | `0` | `L13 Fold(96)` | `L12 −16, L13 −23` | `—` | `1413` / `1385` (`Fold 96`) |
| **Routed MoE Geometry** | `12×576 top-2` | intact | intact | intact | intact | intact | **`12×576 top-2`** (`100%` intact) | **`24×864 top-2`** (`100%` intact) |
| **Stored / Active Params** | `103,823,888` / `56,637,968` | `Δ=0` | `Δ=0` | `Δ=0` | `Δ=0` | `Δ=0` | **`103,823,888` / `56,637,968`** | **`502,027,802` / `151,672,346`** |
| **Matrix FLOPs/tok (`103M`)** | `119,826,562` | `−2,560` | `0` | `−512` | `0` | `−12,288` | **`119,811,202` (`Δ = −15,360`)** | **`Δ = −26,624 ≤ 0`** |
| **KV Cache (BF16 `1K`)** | `12,582,912 + 262,144 B` | `0 B` | `0 B` | `0 B` | `0 B` | `0 B` | **`12,582,912 + 262,144 B`** | **`Δ = 0 B`** |

#### Exact `Q_Stack × J_Stack` Synergy Matrix (`0` Conflicts!)
- **`J1_WakeTaperPhaseLR` (`canon` `10→2`, `control` `8→2`):** Directly governs ALL new `Q1–Q5` control parameters (`Q1` `gate_ctx/gate_val/tan_scale/eta/w_match/w_sharp`, `Q2` `copy_out_ctrl`, `Q3` `mod_gain/slice_log_tau/slice_bias`, `Q4` `cos_gamma/back_lam/back_gs/backout_gs/backout_beta_cos`, `Q5` `chan_pol`) — waking every zero-init gate in the first ~200 steps and tapering smoothly to `2.0×` so none overheat across `5,368`–`343K` steps!
- **`J2_FullCooldownAnneal` (`H3+`):** `OctaSemReader` (`Q1`) honors `r.bias_rate` (`0.025 → 0.0025 → 0`) natively; `Q2` and `Q3` inherit `pointer.drop_buf` and `memory.drop_buf` (`→ 0.0` by `95%`) with zero graph breaks!
- **`J3_TailPolishGatedSWA`:** Pure parameter-level tail polish (`floor = 0.045`) + `2.5%` CPU-offload gated SWA — `100%` architecture-agnostic and provably non-regressing (`swa_probe < raw_probe`).
- **`J4_SubtableDualPtrOpt`:**
  - `Q3` preserves `N2`'s exact `[262144, 16]` tables -> `J4`'s `[4, N, 16]` Subtable-Isolated Lazy Sparse Sinkhorn runs unchanged and feeds cleaner, drift-free n-gram vectors into `Q3`'s cosine collision-rejection gate!
  - `Q1` (`query`: `(8, 32, d)`), `Q2` (`copy_out`: `(64, d)`), `Q3` (`ctx_key`: `(128, d)`), and `Q5` (`chan_gate`: `(32, d)`) ALL satisfy **`r % 32 == 0`** and slide into the **exact 3 existing `NorMuon` polar buckets** (`(32, d)`, `(64, d)`, `(128, d)`) alongside `J4`'s `(2, 32, d)` `pointer.{q, k}` split — **ZERO new polar buckets on ROCm `_MuonPlan` or Blackwell `ConsolidatedFastMuon`!**
- **`J5_AntiSpikeCopyAnchor`:** `ZClip` + tail-token scaling + copy-detached anchor `(1 − 0.75 * sg(lam))` acts downstream on `h_lm` (`Q2`) and gradients — stabilizing `Q1–Q5` seamlessly across `1K → 2K → 4K` transitions.

---

### 4.2 Exact Local RX 7900 XTX (`64 MiB → 256 MiB`) Verification Protocol

**Baseline (`F0_v25`):** `CUSTOM:c1+h2+h3+h5+n2+n4+g3` (`0.99129 Mix BPB` @ `256 MiB`, `B6×A2`, `12,288` tok/step, Pass 2/3 ROCm `~52K+ tok/s`).

#### Stage 0 — CPU-Only Qualification (`0% GPU`, `CUDA_VISIBLE_DEVICES=""`, ~6 min)
1. **Iso-Cost & Leakage Gate:** Run exact census (`stored == 103,823,888`, `active == 56,637,968`), `FlopCounterMode` (`flops <= 119,826,562`), `V25Cache` KV bytes (`12,582,912 + 262,144 B`), `future_max_abs == 0.0`, `cross_bos_max_abs == 0.0`, and `KoraFlash` pre-route checkpoint bit-identity across `Q1`, `Q2`, `Q3`, `Q4`, `Q5`, and `Q_Stack`.
2. **Decode Cache & Optimizer Ownership Gate:** Verify batch-1 `V25Cache` incremental decode matches full-prefix prefill within `1e-5` (FP32) for every arm (including `V25Cache` compaction across BOS), verify 1-to-1 parameter ownership with `J4`, and verify `r % 32 == 0` for all `NorMuon` matrices.
3. **2-Step Gradient Liveness Gate:** Assert every new zero-init control parameter (`tan_scale, copy_out_ctrl, mod_gain, cos_gamma, back_lam, back_gs, chan_pol`) gets non-zero finite gradient by step 1 and every new `NorMuon` matrix (`copy_out, ctx_key, chan_gate`) gets non-zero finite gradient by step 2.

#### Stage 1 — Local RX 7900 XTX `64 MiB` Single-Arm Screen (`1,372` steps, `B6×A2`, ~5.3 min/arm)
Run sequentially on identical `schedule_sha` against `F0_v25`:
`F0_v25` → `Q1` → `Q2` → `Q3` → `Q4` → `Q5` → `Q_Stack` (and optionally `Q_Stack + J_Stack`).
- **Anti-Trap Promotion Rule (learned from `G3` growing `12×` `64M → 256M` and `G1`/`H4` flipping):**
  - **Promote immediately to `256 MiB`:** any arm achieving `ΔMix(64M) <= −0.0005` (`p_better >= 0.90`) OR any scale-amplified arm (`Q1, Q3, Q4`) achieving `ΔMix(64M) <= +0.0002` with **all diagnostic health gates green** (`Q1` `effective_slots > 22K`, `Q2` `pointer.v` rank `> 16` & `base_only` drop, `Q3` `std(alpha_s) > 0.08`, `Q4` `max |tanh(back_gs)| > 0.03`, `Q5` negative/orthogonal sibling polarity cosine, `tok/s >= 0.985 × F0_v25`).
  - **Hard-Kill at `64 MiB`:** any arm with `ΔMix(64M) > +0.0010`, `tok/s < 0.975 × F0_v25`, dead experts (`effective_experts < 11.995`), or failed diagnostic falsification test.

#### Stage 2 — Local RX 7900 XTX `256 MiB` Confirmation (`5,368` steps, `B6×A2`, ~21 min/arm)
Run `F0_v25`, every Stage-1 winner individually (to isolate exact `256M` attribution), **`Q_Winners`**, and **`Kora v2.6 Candidate = Q_Winners + J_Stack`**, with full 6 downstream benchmarks (`ARC`, `HellaSwag`, `PIQA`, `LAMBADA`, `HumanEval`, `MBPP`) and `BayesianCopyGuard B3` audit.
- **Promotion Gate to `512 MiB` / `510M-A160M` `45B` WSD:**
  1. **`Q_Winners` alone:** `ΔMix <= −0.0035` vs `F0_v25` (`<= 0.9878 Mix BPB`, `p_better >= 0.999`, `CI95` upper bound `< 0`), improving `en` AND `cosmo` (not just `wiki`/`code`!).
  2. **`Q_Winners + J_Stack` combined:** `ΔMix <= −0.0080` vs `F0_v25` (`<= 0.9833 Mix BPB`, i.e., **`<= −0.0135` vs original `F0`!**).
  3. **Safety & Throughput Floor:** `0/96` dead experts (`effective_experts >= 11.999/12`), `0` dead semantic slots, `BayesianCopyGuard B3` max regret `<= 1.0` bit, `LAMBADA >= 16.0%`, no domain regresses `> +0.0010`, and RX 7900 XTX steady throughput `>= 0.985 × F0_v25`.
