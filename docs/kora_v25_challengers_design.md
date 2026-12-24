# Kora v2.5 Architectural Challengers (G1–G5): Design

**Status:** design only. No arm has been trained yet.
**Date:** 2026-12-25.
**Baseline:** `F0_KoraV2_Freeze` (`E4_MoE_NoMTP`), frozen.
**Compute spent on this design:** 0 GPU-seconds, 0 CU.

The evidence comes from four sources: the frozen trunk sources (`v11_models.py`, `v11_frontier.py`, `v11_core.py`, `v11_moe.py`, `v11_optim.py`, `v11_contract.py`, `v11_costs.py`), the research log for Waves 1–8, the 256 MiB local summary, and the Pass 2 ROCm notes (`rocm_fast.py`, `rocm_ops.hip`). A fifth source is new: a **CPU-only, read-only probe of the BF16 weights saved by the 256 MiB Pass 2 F0 run** (Section 2). That probe changed several verdicts.

---

## 0. Decision summary

**Promoted to the 64 MiB arena (G1–G5):**

| Arm | One-line mechanism | Why it can win where F1–F6 lost |
|---|---|---|
| **`G1_FineMoE18x384`** | 18 routed experts × 384 hidden units, top-3, at exactly F0's total, active and FLOP budget (×1.5 expert granularity) | Expert granularity is the one MoE axis never swept in the 60M arena. Its literature prior is strong and it costs nothing in active compute. F3 and F5/F6 changed routing *algebra* or *ownership*. G1 keeps both and changes only the combinatorics: C(18,3) = 816 expert sets versus C(12,2) = 66 |
| **`G2_NoPEKeyShift`** | Learned, BOS-safe one-token shift of the position-free (NoPE) half of every key | 21 of F0's 96 heads put ≥ 15% of their attention on token t−1. Induction heads build up from L5 and peak at L7–L9 (up to 22× above uniform). A NoPE key shift gives every layer a one-layer induction match without spending a head on the previous token. F4 put learned taps on K **and V** before QK-norm. G2 decouples K from Q on position-free channels only |
| **`G3_DepthBackout`** | Learned signed subtraction of the existing L3/L6/L9 DepthRoute checkpoints, plus a learned final stream read, before the final RMSNorm | With **frozen** F0 weights, three scalars fitted on half of the probe tokens cut held-out base NLL by **0.0072 nats/token**: about **−0.0016 Mix BPB** and **−0.0059 Wiki BPB**. The residue is real and linearly removable, and joint training can only exploit it further |
| **`G4_LateSemReader`** | Move the SharedSemBank reader from L3 to L11: readers (6, 9, 11) instead of (3, 6, 9) | The trained L3 reader gate is **0.0052** on average (p90 0.0124), so the reader is dead. L6 is at 0.114 and L9 at 0.411. Moving the reader repurposes 263,685 parameters and 0.57 M FLOPs/token at zero cost |
| **`G5_Stack`** | G1 + G2 + G3 + G4 | Each component is iso-cost and starts from F0. Wave 2 (`A5`) and Wave 3 (`B5`) showed that small orthogonal wins stack in this arena |

**Cheap ablations, run in the same 64 MiB batch:** `C1_CanonFast` (Canon taps get their own AdamW group, ×10 LR, no decay), `C2_LowRankElementGate` (rank-64 elementwise SDPA-output gate, FFN-compensated), `C3_PairDiffGate` (DIFF-style cross-subtraction inside each GQA pair, starts exactly at F0), `C4_SharedToRouted` (shared 576 + top-3 of 13 × 576) and `C5_CopyDoc3gram` (a third n-gram match bonus in CopyDoc).

**Killed:** full 512×512 elementwise gate; DIFF V2 with halved heads; DIFF V2 with 16 query heads; FoX/FiX forget-gate attention; SmearGate; explicit `x0` anchor; cosine router; stream-differentiated routing; key shift on RoPE or all dims; attention temperature arms; SDPA value-path gate; ReLU²-GLU; FP8 precision; and feeding CopyDoc back into the trunk.

---

## 1. Executive verdict table

Conventions:

- **ΔMix** is the prior expected change at 64 MiB versus F0 = 1.16410, where negative is better. It is design judgment, not a measurement.
- Parameters and FLOPs are **after** the stated exact compensation. The uncompensated cost is given where it matters.
- Matrix FLOPs follow the `v11_costs.analytical` convention: 2 FLOPs per MAC and dense-square attention at T = 1024. F0 = **119,826,562** FLOPs/token (119,924,866 with Canon). Active parameters follow the `v11_costs.storage` convention: all table rows count as active. F0 = **56,637,968** active, **103,823,888** total.
- KV is the BF16 main cache at 1K context. F0 = 12,582,912 B main + 262,144 B pointer.
- Pass 2 throughput is relative to E4 B6×A2 at 52,477 tok/s (234.16 ms/step). Blackwell throughput is relative to `Global 4K + No-MTP` at 510M-A160M, 109,887 tok/s (1,192.8 ms/step). Both are estimates unless marked as measured.

### 1A. Promoted

| ID | Verdict | Prior ΔMix @64 MiB | Δ active / Δ total | Δ FLOPs/tok | Δ KV | Pass 2 RX 7900 XTX | G4 Blackwell 510M-A160M |
|---|---|---:|---|---:|---|---|---|
| `G1_FineMoE18x384` | **PROMOTE-TO-64M-ARENA** | −0.002 … −0.008 | 0 / 0 (router +24,576, L9 shared −24 units) | 0 (router +49,152, shared −49,152) | 0 | Port A (k-generic `compact`): ≈ −7% (the measured cost of losing grouped dispatch + fused combine is 18.6 ms/step). Port B (HIP templates for 384, k = 3): −3% … +2%. Expert NorMuon polar work −28.6% (−239.6 GFLOP per update) | 36 × 576 top-3 via `F.grouped_mm`: −3% … +1% (smaller GEMMs, +50% gather traffic, −28.6% expert polar work) |
| `G2_NoPEKeyShift` | **PROMOTE-TO-64M-ARENA** | +0.001 … −0.004 | 0 / 0 (+48 θ, −48 folded gains) | 0 (≈ 4.6 K pointwise ops/token) | 0 B cache (+3,072 B constant decode carry) | `qkv=True` kept. Unfused shift after `qkv_post`: −0.5% … −1.0%. Fused into `qkv_post`: ≈ 0 | ≈ 0 (Inductor fuses the shift into the K producer) |
| `G3_DepthBackout` | **PROMOTE-TO-64M-ARENA** | 0.000 … −0.003 (Wiki −0.002 … −0.007) | 0 / 0 (+4 scalars, −4 folded gains) | 0 (≈ 1.5 K pointwise ops/token) | 0 | `interlayer=True` kept. ≈ 0 (−0.1%) | ≈ 0 |
| `G4_LateSemReader` | **PROMOTE-TO-64M-ARENA** | +0.0005 … −0.002 | 0 / 0 | 0 | 0 | 0 (same work at L11 instead of L3) | 0 |
| `G5_Stack` | **PROMOTE-TO-64M-ARENA** | −0.003 … −0.012 | 0 / 0 | 0 | 0 (+3,072 B carry) | Same as G1 + G2 | Same as G1 |

### 1B. Cheap ablations

| ID | Verdict | Prior ΔMix | Δ active / Δ total | Δ FLOPs/tok | Δ KV | Pass 2 | Blackwell |
|---|---|---:|---|---:|---|---|---|
| `C1_CanonFast` (Canon taps in their own AdamW group, ×10 LR, wd 0) | **CHEAP-ABLATION** (first in line) | +0.002 … −0.004 | 0 / 0 | 0 | 0 | 0 | 0 |
| `C2_LowRankElementGate` (r = 64, replaces the headwise gate, neutral init) | **CHEAP-ABLATION** | +0.001 … −0.002 | 0 / 0 (+737,280, −60 shared units in each layer) | 0 (+1,474,560 / −1,474,560) | 0 | −1% (two small GEMMs per layer; A/B join the existing `[144,64,512]` NorMuon batch) | −0.5% |
| `C3_PairDiffGate` (cross-sibling subtraction per GQA pair, λ = 0 at init) | **CHEAP-ABLATION** | +0.002 … −0.001 | 0 / 0 (+49,152, −4 units per layer) | 0 (+98,304 / −98,304) | 0 | −0.3% | ≈ 0 |
| `C4_SharedToRouted` (shared 1152 → 576, top-3 of 13 × 576) | **CHEAP-ABLATION** | +0.002 … −0.003 | 0 / 0 (shared −576 units per site; the 13th expert restores the total, +589,824 per site; router +512 per site offset by −4 units at L9) | 0 | 0 | Needs only the k = 3 half of G1's Port B; the 576-wide GEMMs are reused | −1% … +1% |
| `C5_CopyDoc3gram` (β₃ · 3-token exact-match bonus, β₃ = 0 at init) | **CHEAP-ABLATION** | 0.000 … −0.001 (Code −0.000 … −0.003) | 0 / 0 (+1, −1 folded gain) | 0 (O(B·T²) boolean compares only) | 0 (+1 history id per lane at decode) | −0.1% | ≈ 0 |

### 1C. Killed

| ID | Mechanism | Verdict | Δ active / Δ total | Δ FLOPs/tok | Δ KV | Pass 2 | Blackwell | Decisive reason |
|---|---|---|---|---:|---|---|---|---|
| K1 | Full elementwise SDPA-output gate `Linear(512,512)` | **KILL** | +3,096,576 / +3,096,576 uncompensated (+5.47% active). Compensating needs −252 shared units in **every** layer (routed-layer shared expert −22%) | +6,193,152 (+5.17%) uncompensated | 0 | −1.6% uncompensated | ≈ −1% | F0's headwise gate is already sparse and query-dependent (Section 2.2). The gain over headwise is small in the gated-attention study, and the compensation guts the shared expert. C2 tests the cheap form |
| K2 | DIFF V2 over GQA pairs, one output per pair (8 → 4 output heads) | **KILL** | 0 / 0 (W_O 512 → 256 inputs, +128 shared units per layer) | 0 | 0 | ≈ 0 | ≈ 0 | Halves the number of attention maps at d = 512. F0 has no attention sinks (BOS mass ≤ 0.039) and its mid-layer heads are sharp (top-8 mass 0.6–0.93), so there is little common-mode noise to cancel |
| K3 | DIFF V2 with 16 query heads (8 differential maps, KV unchanged) | **KILL** | +3,194,880 / +3,194,880 | **+31,555,584 (+26.3%)** at T = 1024, and more at 4K | 0 | `qkv_post` (8 Q heads hard-coded) and the `_Flash` 8:4 guard are both lost, plus 2× QK/AV: −25% … −35% | −20% … −30% | Cannot be matched on FLOPs |
| K4 | FoX/FiX data-dependent forget gate | **KILL** | +49,248 / +49,248 | +98,304 | +0.8% (one cumulative sum per KV head) or 0 | AOTriton varlen has no additive bias, so attention falls back to dense masked math: −20% … −40% | FlexAttention `score_mod`: −3% … −8% | See Section 3.5. The row term cancels, so FoX is a per-key bias −F_j, but in BF16 the bias resolution collapses as \|F_j\| grows |
| K5 | BOS-safe SmearGate on `emb(x)` | **KILL** | +13 / +13 (foldable) | 0 | 0 (+1 id carry) | 0 | 0 | Redundant: the Engram bigram/trigram injection at L1 is fully open (gate 0.9999, 9.8% relative change). L0 Canon shows no demand for raw-embedding lag (lag energy 0.2%) |
| K6 | Explicit `x0` anchor inside mHC2 or `read_streams` | **KILL** | +12…24 (foldable) | 0 | 0 | 0 | 0 | DepthRoute already reads the L0 checkpoint at every layer: 4.0% at L1, 7.7% at L2, 2.6–3.2% at L3–L4 |
| K7 | Cosine / RMS-normalized router with learned logit scale | **KILL** | +8 / +8 | ≈ 0 | 0 | −2% unless the module keeps the name `RoutedExperts` (the fused combine checks it) | 0 | Router inputs are already RMS-normalized. Trained router rows sit within −21% … +24% of their layer mean, so the change is at most a ±25% per-expert temperature, which the EMA bias already compensates. F3 lost |
| K8 | Stream-differentiated MoE routing (stream A → attention, stream B → MoE) | **KILL** | 0 / 0 | 0 | 0 | 0 | 0 | Already learned by mHC2: the FFN/MoE read coefficient is a ≤ 0.044 at L1–L10, i.e. it reads stream 1 almost exclusively (Section 2.3) |
| K9 | Key shift on RoPE dims or on all 64 dims | **KILL** | 0 / 0 | 0 | 0 | 0 | 0 | A rotated key moved one slot creates a hybrid relative position. Shifting all dims removes current-token content matching. G2 shifts NoPE dims only |
| K10 | Attention temperature / logit-scale arm | **KILL** | 0…12 / 0…12 | 0 | 0 | 0 | 0 | Not drift-limited: after 5,368 steps the q·k gain products are 0.84–1.73 (from 1.0) |
| K11 | SDPA value-path gate | **KILL** | +131,072 per layer (`Linear(512, 256)` on the 256-dim V), +1,572,864 total | +262,144 per layer, +3,145,728 total | 0 | Breaks the value-residual lerp fused into `qkv_post` | ≈ −1% | Inferior to output-side gating in the gated-attention study |
| K12 | ReLU²-GLU / SwiGLU-free gate variants | **KILL** | 0 at iso-param (narrower) | 0 | 0 | ≈ −1% | ≈ 0 | Wave 3 `B3`: wider ReLU² beat SwiGLU at iso-param. F0 is already ReLU² everywhere |
| K13 | Lower-precision ("optimizer-free precision", FP8) | **KILL** | 0 | 0 | 0 | gfx1100 has no FP8 WMMA | Possible speed-up, but numerics change and it is out of scope for an architecture wave | Not an architecture change, and not runnable in the local lab |
| K14 | Feed CopyDoc (or its context vector) back into mHC2 or DepthRoute | **KILL** | +O(d·64) | +O(d·64) | +pointer KV per site | Needs a second trunk pass | Same | CopyDoc consumes the *final* state. Feeding it back means re-running the trunk or adding a mid-trunk attention layer |

---

## 2. Evidence base: CPU-only probe of the trained 256 MiB F0

**Method.** The probe used a PyTorch 2.8 **CPU** build, so no GPU was reachable. The process ran at below-normal priority with 1–3 threads. It loaded the BF16 state dict saved by the 256 MiB Pass 2 F0 run into an FP32 `Model("E4_MoE_NoMTP")` with `strict=True`, in eval mode. The input was 16 validation windows of 1,024 positions, four each from en, cosmo, code and wiki, packed as `BOS + document …` exactly like the arena. Forward hooks observed the trunk without changing it. Attention probabilities were recomputed with an explicit softmax at the SDPA scale of 1/8 under the same document mask. Nothing was written into the project tree. Treat the numbers as diagnostics with sampling noise from 16,384 positions, not as benchmark results.

### 2.1 Attention: no sinks, many previous-token heads, late induction

| Statistic (per head, per layer) | Measured in trained F0 |
|---|---|
| Mass on the document's BOS (queries with rel ≥ 8) | max 0.0393 (L4 h3), typically 0.001–0.02. **No attention sinks** |
| Mass on key t−1 (queries with rel ≥ 2) | **21/96 heads ≥ 0.15** (L1: 1, L3: 5, L4: 1, L5: 2, L6: 4, L7: 5, L8: 2, L10: 1). **5 heads ≥ 0.30**: L4 h4 0.735, L6 h0 0.596, L6 h6 0.556, L3 h5 0.448, L7 h0 0.304 |
| Induction mass: keys j with x[j−1] = x[t] in the same document | Uniform baseline 0.019. Strong heads: **L9 h6 0.416 (22×)**, L7 h5 0.151, L9 h0 0.113. Moderate (≥ 3×): L5 h4, L9 h5, L10 h3, L11 h2. None below L5 |
| Normalized entropy / top-8 mass | L0 is near-uniform (entropy 0.86–0.92, top-8 0.17–0.25). L3–L8 contain sharp heads (top-8 0.6–0.93) |

Reading: the trunk spends about a fifth of its heads fetching token t−1 and builds induction only from L5 onward. That is the classic two-layer circuit: a previous-token head followed by an induction head. **CanonConv, which could supply t−1 for free, is almost unused** (Section 2.5).

### 2.2 Headwise output gate: already sparse and query-dependent

| Layer | Gate mean per head (min–max) | Fraction of gate values < 0.1 / < 0.3 | Std across tokens |
|---|---|---|---|
| L0 | 0.108–0.224 | 32.6% / 87.4% | 0.07–0.14 |
| L1–L2 | 0.115–0.429 | 20–25% / 60–75% | 0.12–0.27 |
| L3–L9 | 0.12–0.81 | 2–14% / 30–44% | 0.13–0.29 |
| L11 | 0.489–0.902 | 2.5% / 11.9% | 0.12–0.28 |

Reading: the headwise G1-position gate already supplies the query-dependent sparsity and non-linearity that the gated-attention study credits for most of its gain. Only the within-head, per-channel part is missing. C2 tests it cheaply. K1 would buy it at 5% of active parameters.

### 2.3 mHC2: the streams do not collapse, they specialize

| Layer | cos(x⁰, x¹) | ‖x⁰−x¹‖/‖x⁰+x¹‖ | Attention read a (hc0) | FFN read a (hc1) | Mixing p | FFN write into x⁰ / x¹ (hc1 w0 / w1) |
|---|---:|---:|---:|---:|---:|---|
| L0 | 0.995 | 0.05 | 0.61 | 0.56 | 0.80 / 0.43 | 0.13 / 0.0002 |
| L1 | −0.256 | 1.04 | 0.34 | 0.0003 | 0.98 / 0.95 | 0.043 / 0.004 |
| L3 | 0.657 | 0.82 | 0.71 | 0.0007 | 1.00 / 1.00 | 0.066 / 0.001 |
| L6 | 0.312 | 0.92 | 0.83 | 0.022 | 0.99 / 0.99 | 0.19 / 0.002 |
| L9 | 0.306 | 0.91 | 0.20 | 0.044 | 1.00 / 1.00 | 0.29 / 0.009 |
| L11 | 0.494 | 0.75 | 0.90 | 0.23 | 1.00 / 0.50 | 0.72 / 0.13 |

Reading: from L1 on, the two streams are strongly distinct, and the doubly stochastic mixing is essentially the identity (p ≥ 0.92 at L1–L10). **The FFN/MoE branch reads stream 1 almost exclusively and writes almost nothing back into it.** MoE layers therefore read a stream that holds embeddings, attention writes and memory injections, but no MoE outputs. Attention reads mostly stream 0, which holds the FFN outputs. "Stream-differentiated routing" (K8) is already what the model does.

### 2.4 Memories, DepthRoute and MoE

| Component | Measured |
|---|---|
| Engram L1 / L10 gate | **0.9999** / 0.984. Relative change of h: 9.8% / 1.4% |
| SharedSemBank reader gates L3 / L6 / L9 | **0.0052** (p90 0.0124) / 0.114 / 0.411. The trained L3 gate bias is still at its −1.0 init, but the weights drive it shut |
| DepthRoute null weight per layer | 0.886–0.995. Relative change of h 0.4%–10.8% (largest at L2, ≈ 0 at L10–L11). Identity logits 3.39–3.70 (init 3.5). Value-residual mix σ(value_logits) 0.11–0.21 (init 0.119) |
| MoE energy, routed / shared mean-square | 7.6×, 11.8×, 10.9×, 9.0×, 8.2×, 11.5×, 7.8×, 3.9× at L2–L9. Top-1 share of the top-2 weight 0.69–0.79 |
| Load (from the run summary) | 0/96 dead experts, effective 12.00/12 at every site |
| CopyDoc | λ mean 0.17 (p90 0.56), target mass mean 0.22 (p90 0.96). Trained β₁ 0.81, β₂ 1.24, witness credit 0.18, trust 0.19 |

### 2.5 Control-plane drift: Canon is near identity

| Parameter class (optimizer) | Init → trained after 5,368 steps |
|---|---|
| Canon taps (AdamW "matrix" group, lr 4e-4, **wd 0.03**) | w0 1.0 → 0.95–0.995 (branch 1 sits at ≈ 0.95, close to what weight decay alone produces). \|w1\| 0 → 0.020–0.051. Lag-energy share **0.2–0.6%** |
| QK-norm gains (AdamW nodecay) | 1.0 → 0.92–1.32 (q·k product: rotated 0.93–1.65, NoPE 0.84–1.73) |
| CopyDoc scalars (AdamW nodecay) | Moved 0.16–0.76, so consistent gradients do move scalars at this LR |

Reading: Canon's lag taps are not optimizer-starved in the absolute sense, since CopyDoc scalars under the same LR moved by up to 0.76. Their gradient is weak and inconsistent, and weight decay pulls them to zero, while attention heads learn previous-token patterns quickly under NorMuon at lr 0.02. Heads win the race. C1 tests whether Canon can win it with ×10 LR and no decay. G2 removes one reason for the race (the previous-token → induction composition) structurally.

### 2.6 Frozen-weight read-out probes (held-out)

The base LM head was fitted on 8 windows (8,187 tokens) and tested on the other 8 (8,187 tokens). Changes below are base NLL in nats/token, where negative is better. BPB conversion uses the measured validation bytes/token: en 4.074, cosmo 4.737, code 3.564, wiki 3.733.

| Probe | Fitted scalars | Held-out Δ (train Δ) | en / cosmo / code / wiki Δ (nats) | ≈ Mix / Wiki Δ BPB |
|---|---|---:|---|---|
| Final stream read β (scan) | β = 0.65 (F0: 0.60) | −0.0021 | — | ≈ −0.0008 / — |
| Backout of the L9 checkpoint | λ₉ = **0.073** | **−0.00658** (−0.00618) | −0.0016 / +0.0004 / −0.0082 / −0.0169 | −0.0010 / −0.0065 |
| Backout of L3 + L6 + L9 | λ = (0.008, −0.014, 0.059) | **−0.00721** (−0.00662) | −0.0038 / −0.0023 / −0.0075 / −0.0152 | **−0.0016 / −0.0059** |
| Subtract the L0 checkpoint or the current-token embedding | λ₀ = ±0.05 | **+0.022 … +0.041** (harmful) | — | — |

Reading: a linearly removable residue of the mid-depth state sits in the final representation, and three scalars recover about 0.0016 Mix BPB **without retraining**. The fit generalizes, with train and held-out within 10%. The current-token embedding is needed, so λ₀ is excluded. Per-domain numbers rest on about 2K tokens each, and the probe uses base NLL, so the pointer mixture will dilute part of the code/wiki effect.

---

## 3. Candidate-by-candidate vetting

### 3.1 Elementwise SDPA-output gate (G1-position gate)

*F0 today:* `a = a * sigmoid(output_gate(z)).unsqueeze(-1)`, with `output_gate = Linear(512, 8)`. The gate input z is `canon[0](pre(h))`, the same tensor that produces Q, K and V. In Pass 2 the gate is computed outside every fused kernel (`_bridge_body`).

*V→O bottleneck.* Per head, the value-to-output path is `W_O,h · diag(g_h(z)) · W_V,j(h)`. With a headwise gate, g_h is a scalar and the map stays a fixed rank-≤64 operator scaled per token. An elementwise gate makes the map query-dependent per channel. Its rank is still ≤ 64 per token, but the family of maps is far richer. The GQA-specific benefit is that heads 2j and 2j+1 share V_j, and only an elementwise gate lets the two siblings select different V channels.

*Cost math.*
- Full: replacing 8×512 with 512×512 costs +258,048 parameters and +516,096 FLOPs/token per layer, i.e. **+3,096,576 parameters and +6,193,152 FLOPs/token**. Matching both by FFN trimming needs −252 units in every layer: L0/L1 2304 → 2052, L2–L7 1152 → 900, L9 1056 → 804. **KILL (K1).**
- Rank 64: gate logits = `B(A z)` with A: 64×512 and B: 512×64. That is +61,440 parameters and +122,880 FLOPs per layer, matched **exactly** by −60 shared units per layer (60 × 1024 = 61,440 parameters, 60 × 2048 = 122,880 FLOPs). A and B fit Pass 2 NorMuon: short side 64, so they join the existing `[144,64,512]` batch. Initializing A[:8] = W_h, B = head-expansion matrix and the remaining A rows to small random values reproduces F0's headwise gate **exactly at init**. **CHEAP-ABLATION (C2).**

*Pass 2.* The QKV and AOTriton kernels are untouched. `_bridge_body` changes one line.

*Verdict.* The headwise gate is already sparse (87% of L0 gate values < 0.3), so the elementwise increment is small. C2 runs only if a 64 MiB slot is free.

### 3.2 DIFF V2 over paired GQA heads

*Head pairing.* For H_q = 8 and H_kv = 4, query head h uses KV head ⌊h/2⌋. That is the convention of SDPA `enable_gqa`, the explicit `repeat_interleave` path in `tile_attention` and AOTriton varlen GQA. Pairs (2j, 2j+1) therefore share K_j and V_j, and a DIFF-style subtraction needs **zero extra KV**.

*Variant A, one output per pair (K2).* O_j = (A₂ⱼ − λ_j(z)·A₂ⱼ₊₁)·V_j. This leaves 4 output heads × 64 = 256 inputs to W_O. It saves 131,072 parameters and 262,144 FLOPs per layer, so it can be reinvested exactly in +128 shared units per layer. The attention kernel and `qkv_post` are unchanged. **It halves the number of attention maps (8 → 4)** at d = 512.

*Variant B, 16 query heads (K3).* This preserves 8 differential maps, but Q grows to 1024 outputs and QK/AV work doubles: +262,144 MAC (Q projection) + 1,048,576 MAC (attention at T = 1024) + 4,096 MAC (λ projection) per layer, i.e. **+31,555,584 FLOPs/token (+26.3%)**, and the attention share grows further at 4K. Pass 2 loses `qkv_post` (8 query heads hard-coded) and the `_Flash` guard (`k.size(1)*2 == q.size(1)`).

*Variant C, cross-sibling subtraction (C3).* [O'₂ⱼ, O'₂ⱼ₊₁] = [O₂ⱼ − λ₂ⱼ O₂ⱼ₊₁, O₂ⱼ₊₁ − λ₂ⱼ₊₁ O₂ⱼ], with λ = tanh(W_λ z) and W_λ ∈ ℝ^{8×512} zero-initialized. This keeps 8 outputs and starts exactly at F0. It is a strict superset of F0 and of variant A up to W_O.

*Evidence against the mechanism here.* F0 has no sinks (BOS mass ≤ 0.039) and sharp mid-layer heads, and the headwise gate already gives null attention. **Verdict: K2 KILL, K3 KILL, C3 CHEAP-ABLATION**, and C3 should be revisited at 4K context, where common-mode attention noise grows.

### 3.3 SmearGate, Backout and the `x0` anchor

- **SmearGate (K5).** It adds a gated copy of emb(x_{t−1}) to the residual, BOS-masked by rel > 0. F0 already injects a hashed (x_{t−1}, x_t) bigram and (x_{t−2}, x_{t−1}, x_t) trigram embedding at L1 with its gate **fully open (0.9999)**. That signal is strictly richer than a smear of the raw previous embedding. The previous-token heads at L3–L8 fetch *contextual* layer-l features of t−1, which a smear at the embedding cannot supply. KILL.
- **Backout → G3.** The frozen-weight probe (Section 2.6) shows a removable mid-depth residue: the L9 checkpoint alone gives −0.0066 nats/token held-out. Using the existing DepthRoute checkpoints costs zero FLOPs and leaves `KoraFlash`'s taps untouched. PROMOTE.
- **`x0` anchor (K6).** DepthRoute's softmax read already includes the L0 checkpoint (the normalized embedding stream) at every layer, and the model uses it modestly: 4.0% at L1, 7.7% at L2, 2.6–3.2% at L3–L4. Direct `x0` injection is a fixed-weight special case of that read. KILL.

### 3.4 BOS-safe key shift and its interaction with Canon and partial RoPE

- **Partial RoPE layout.** `FrontierBlock.rotate` rotates the pairs (j, j+32) for j < 16 and passes dims **{16..31} ∪ {48..63}** through unrotated. Those 32 NoPE dims are position-free content channels. Shifting them by one token gives each key a content description of its *predecessor*, with no positional confound. Shifting rotated dims (K9) would put a key rotated at angle (t−1)θ at position t, splitting every head into two half-heads that target different relative positions.
- **Versus Canon (k = 4).** Canon mixes lags into z, which feeds Q, K, V, the gate and the router with the **same** per-channel taps. In trained F0 those taps are about 0.02 (Section 2.5). The key shift decouples K from Q on the NoPE half, so the query describes token t while the key describes token t−1. That is exactly the one-layer induction match. The two are complementary: Canon is a general lag feature that F0 ignores, and the key shift is a structural induction primitive. C1 and G2 separate them.
- **Versus F4 (`CanonKV`, killed at +0.00281).** F4 applied learned 4-tap filters to K **and V**, before `kn` and RoPE, on all channels, with identity init and slow AdamW taps, and it lost the fused QKV path. G2 never touches V or Q, acts after QK-norm on NoPE dims only, and uses a fast scalar per KV head that starts at 0.
- **Versus CopyDoc.** CopyDoc already uses a shifted key (`k = cat(tail, key[:, :-1])`) for *output* copying, which is why F0's repeat-rare score is strong. G2 brings the same primitive *into the trunk*, where F0 currently builds it from a previous-token head plus an induction head (Section 2.1).

### 3.5 FoX / FiX forget-gate attention versus 50% partial RoPE

FoX adds D_ij = Σ_{l=j+1}^{i} log f_l to the logits. Let F_i = Σ_{l≤i} log f_l, so D_ij = F_i − F_j. **F_i is constant along a softmax row and cancels**, which makes FoX exactly a causal **per-key bias −F_j**. In principle one extra key dimension carries it: k_ext = −F_j·s, q_ext = 1.

Why this still dies on our stack:

1. AOTriton varlen (`_flash_attention_forward`) accepts no additive bias. Head dim 65 must be padded, and Pass 2's `_Flash` and `qkv_post` assume 64.
2. In BF16 the bias resolution collapses: |F_j| grows linearly with position, reaching about 100 for f ≈ 0.9 after 1K tokens, where BF16 spacing is 0.5. Neighbouring keys then receive ±0.25-nat logit noise, which destroys local attention. FP32 biases need FlexAttention `score_mod` (Triton), which the Windows ROCm lab does not run.
3. F0 already has explicit recency (high-frequency RoPE half) and position-free content channels (NoPE half).

**KILL.** Revisit only on Blackwell FlexAttention, at 4K/8K context, after G-wave results.

### 3.6 MoE routing and expert trunk

- **Cosine router (K7).** z is RMS-normalized and Canon is about identity, so ‖z‖ is nearly constant. Router row norms are within −21% … +24% of each layer's mean (0.44–0.73 overall), so cosine routing changes at most a ±25% per-expert temperature, and the EMA selection bias already absorbs per-expert offsets. The differentiable softmax runs over only the 2 selected logits. KILL.
- **Granularity → G1.** This is the untested axis. Note that the Pass 2 grouped path is hard-wired to top-2 and width 576 (`grouped()`, `_moe_plan`, `MOE_GEMM` templates), and its 64-wide tiles reject 288. **18 × 384 top-3** is the only ×1.5 point that keeps total, active and FLOPs exact **and** stays 64-aligned. Its production analogue is 36 × 576 top-3 (from 24 × 864 top-2), also 64-aligned.
- **Shared versus routed width (C4).** Routed outputs carry 3.9–11.8× the energy of the shared expert (Section 2.4). C4 moves 576 shared units into one more active routed expert (top-3 of 13 × 576). The 13th expert keeps the stored total exact. Without it, top-3 of 12 would be iso-active and iso-FLOP but 4,718,592 parameters smaller in total. The existing 576 kernels are reused.
- **Stream-differentiated routing (K8).** Already learned (Section 2.3). KILL.
- **Tri-Memory.** The crisp, zero-leakage, zero-wall-clock upgrade is **G4** (dead L3 reader → L11). CopyDoc can gain a third exact-match tier (C5), which matters more at 4K. Feeding CopyDoc into mHC2 or DepthRoute (K14) needs a second pass. The Engram L1 gate is saturated at 1.0, so it is removable (641 parameters) but not worth an arm.
- **ReLU², SwiGLU-free gate, V-gate, precision (K11–K13).** F0 is already ReLU² everywhere. A value-path gate would break the value-residual lerp fused into `qkv_post` and was weaker than output gating in the gated-attention study. FP8 is unavailable on gfx1100. KILL.

---

## 4. Exact specifications of the promoted arms

All arms are built like the Step-18 F-arms: construct `Model("E4_MoE_NoMTP")` with `torch.manual_seed(4829)`, then attach the arm by patching that instance in a **new** arena module. The frozen sources and the dataset cache are never edited. New parameters are created **after** the frozen per-layer RNG forks, so every F0 parameter keeps its F0 initial value bit for bit, except where an arm changes a shape (G1's experts and L9 shared FFN, and the FFN trims of C2–C4).

### 4.1 `G1_FineMoE18x384` (production: 36 × 576 top-3)

**Geometry.** Routed sites L2–L9 change from 12 × 576 top-2 to **18 × 384 top-3**. Shared widths are L2–L7 1152, L8 1104 and **L9 1032**, where F0's L9 is 1056 and −24 pays for the larger routers. Dense layers are unchanged. Production analogue: L2–L13 go from 24 × 864 top-2 to 36 × 576 top-3. The routers grow by 110,592 parameters and 221,184 FLOPs/token, paid exactly by −24 shared units at three sites (1440 → 1416).

```python
# site l in 2..9; z = canon[1](post(h)) as in F0, shape [N, 512]
with torch.autocast(z.device.type, enabled=False):
    logits = F.linear(z.float(), W_r.float())              # [N, 18], FP32 router (16-row tiles on CPU)
    adj = logits.detach() + bias                           # loss-free EMA bias, selection only
    picks, rest = [], adj
    for _ in range(3):                                     # first-index ties, exactly as F0's argmax
        j = rest.argmax(-1, keepdim=True)
        picks.append(j)
        rest = rest.scatter(-1, j, -torch.inf)
    ids = torch.cat(picks, -1)                             # [N, 3]
    p = logits.gather(-1, ids).softmax(-1)                 # differentiable, bias-free
    margin = adj.gather(-1, ids[:, 2:]).squeeze(-1) - rest.amax(-1)
y = dispatch(z, ids, U, D)                                 # U: [18,384,512], D: [18,512,384], ReLU² experts
delta = shared_mlp(z) + 3.0 * (p.unsqueeze(-1) * y.float()).sum(1)
```

**Init.**
- U_e ~ U(±1/√512) and D_e ~ N(0, σ) with σ = 0.02/√24 · √(base/(width + 3·384)) = F0's formula. At L2 the scale factor is √(2304/2304) = 1, as in F0.
- W_r ~ N(0, 0.001). Bias and EMA start at zero.
- Variance is preserved: the active routed hidden width is 3·384 = 1152 = 2·576, and the 3·Σp combination matches F0's 2·Σp at uniform p.

**Exact matching, per site.**

| Quantity | F0 | G1 |
|---|---:|---:|
| Expert parameters | 12·2·576·512 = 7,077,888 | 18·2·384·512 = 7,077,888 |
| Inactive parameters | 10/12 = 5,898,240 | 15/18 = 5,898,240 |
| Router parameters | 6,144 | 9,216 |

Over 8 sites the routers add +24,576 parameters, offset by L9 shared −24 units × 1024. Router MACs add 8·512·6 = +24,576, offset by −24·2·512. **Net: Δtotal = Δactive = ΔFLOPs = 0.**

**Load balancing.** F0's commit rule is unchanged with E = 18: r = 18·c/Σc − 1 clamped to [−1, 4], EMA 0.85/0.15, step 0.025·tanh(2·ema), centered, clamped ±6. `histogram`/`routing_stats` must use E = 18 and K = 3 from the arm's own contract.

**Optimizer groups.**

| Parameters | Group |
|---|---|
| `experts.up` [18,384,512] | Per-expert 3D NorMuon + CWD (`STACKED` regex). lr 4e-4·50 = 0.02, because `muon_multiplier(384,512)` = 50 |
| `experts.down` [18,512,384] | Same group. lr 4e-4·57.74 = 0.0231 |
| Router | AdamW "matrix", wd 0.03 |
| L9 shared up/down | NorMuon, batch `[16,512,1152]` |

Pass 2 `_MuonPlan` gains batch (r = 384, ld = 512), and `[204,512,576]` shrinks to `[12,512,576]`. Expert polar work falls from 837.5 to 597.9 GFLOP per update (−28.6%).

**Leakage proof.** The MoE output at position t is a function of z_t and parameters/buffers only. Selection uses detached logits plus a buffer updated only after an optimizer step. Dispatch is dropless, so there is no capacity coupling between tokens. On CPU the FP32 router uses fixed 16-row tiles, so logits do not depend on batch composition, and ties resolve to the lowest index. The block therefore adds no temporal or cross-document path, and the F0 audit carries over. Required check: `future_max_abs == 0.0` and `cross_bos_max_abs == 0.0`, comparing `ids_2..ids_9` (now [B,T,3]) and `weights_2..9`.

**Compatibility.**
- *KoraFlash:* DepthRoute checkpoints are untouched. Verifier bandwidth is unchanged: for k verified rows the expected set of touched experts is E·(1 − (1 − K/E)^k), and K/E = 3/36 = 2/24, while width scales by 2/3.
- *KORA2/kora-rs:* per-layer expert count, width and top-k are already geometry fields in the KORA2 proposal. The Vulkan top-k shader must loop to k = 3 over 36 experts. Decode weight bytes per token are identical (3·576 = 2·864 per site).
- *Pass 2:* until ported, top-3 fails the `ids.size(-1) == 2` test and falls through to the PyTorch tiled dispatch. Do not time that state.
  - **Port A** (small): make `compact()` k-generic by replacing `view(-1, 2, dim)` with `view(-1, k, dim)` and `order // 2` with `order // k`, and relax the `ids.size(-1) == 2` test in `execution()` so that k = 3 reaches it. Expected cost is the measured +18.6 ms/step (−7%).
  - **Port B**: `MOE_GEMM` instantiations for (512, 384) and (384, 512), `grouped_dw<384,512>` and `<512,384>`, and k-generic `_moe_plan`, `moe_merge` and `moe_unsort`, plus `hc_combine` for k = 3 and the `_fused_combine` shape check. Expected −3% … +2%.
  - All other hooks are unchanged: `qkv`, `hc`, `bridge`, `canon`, `polar`, `ce` and `interlayer`.

### 4.2 `G2_NoPEKeyShift`

```python
NOPE = torch.zeros(64); NOPE[16:32] = 1; NOPE[48:64] = 1      # dims passed through by FrontierBlock.rotate
alpha = 1.5 * torch.tanh(theta)                               # theta: per layer, shape [4] (one per KV head), init 0
k = rotate(kn(k_raw))                                         # [B, 4, T, 64], exactly F0
prev = F.pad(k[..., :-1, :], (0, 0, 1, 0))                    # k_{t-1}; row 0 is filled from the decode carry or zero
m = (rel >= 1).to(k.dtype)[:, None, :, None]                  # rel = 0 on BOS and on a window's first column
k = k + alpha.view(1, 4, 1, 1).to(k.dtype) * m * NOPE.to(k.dtype) * (prev - k)
# Q and V are unchanged. Attention (Flex / AOTriton / SDPA) and the KV cache use the shifted k.
```

**Init.** θ = 0 gives α = 0, so the forward pass equals F0 bitwise up to the extra add of a zero term. α is bounded in (−1.5, 1.5), and α = 1 is a pure predecessor key on the NoPE half.

**Exact matching.** θ adds 12 × 4 = 48 parameters. L11 `post` becomes `FoldedNorm(512, folded=48)`, whose last 48 gains are absorbed by L11's per-channel `canon[1]` taps: g_c·w_{k,c} is one parameter. Net Δtotal = Δactive = 0, ΔFLOPs = 0 under the matrix convention, and ΔKV = 0.

**Optimizer groups.** `layers.N.kshift_theta` goes to a new AdamW group `shift` with mult 10 (lr peak 4e-3), wd 0 and betas (0.9, 0.95). Rationale: α must be able to reach O(1) inside the 64 MiB screen's ~1,350 steps, before heads lock into previous-token patterns (Section 2.5). The folded L11 `post` gain vector stays in nodecay.

**Leakage proof.**
1. *Causality.* k̃_t depends on z_t and z_{t−1} only. Query s reads k̃_t only for t ≤ s, so z_{>s} never enters.
2. *Cross-BOS.* rel_t ≥ 1 implies that t−1 lies in the same document and the same window, by the definition rel = t − last BOS cut. For rel_t = 0, m_t = 0 and k̃_t = k_t, so a document's first key never sees the previous document.
3. *Decode.* The carry holds the raw NoPE half of the last token per layer and KV head: 12 × 4 × 32 BF16 = 3,072 B. It is applied only when the chunk's first token has rel ≥ 1, it is reset on BOS, and it is part of every KoraFlash transaction, exactly like CopyDoc's `last_key`.
4. *Required tests.* The standard CPU audit (BOS at 0 and 32, future cut 40), **plus** a window that starts mid-document with no BOS in column 0, which exercises rel = 0 at the window edge.

**Compatibility.**
- *KoraFlash:* checkpoints are untouched. The carry joins the prefix-commit/rollback state.
- *KORA2/kora-rs:* one [layers, kv] FP32 tensor plus the 3 KiB carry. The attention-prep shader mixes the NoPE half before the KV write.
- *Pass 2:* `qkv=True` and `_Flash` are kept, because k keeps its shape [B,4,T,64]. `attention()` does not receive `rel`, so the arm stashes it on the layer in `_bridge_body` (and in the plain `forward`) before the call, then applies the shift right after `_QKVPost`. That is one elementwise op per layer, about 0.1 ms per layer per micro-batch unfused. It can later be folded into `qkv_post`, which already knows `rotated = 16`. The plain `Block.attention` path (eval, CPU, cache) gets the identical shift.

**Fallback variant `G2b` (diagnostic only).** If α stays below 0.05 everywhere at 64 MiB, run α fixed at 1 on KV heads 2–3 of every layer. That variant is variance-preserving but not neutral.

### 4.3 `G3_DepthBackout`

```python
x0, x1 = streams.unbind(-2)                                   # final streams after L11, [B, T, 512]
h = beta * x0 + (1.0 - beta) * x1                             # beta init 0.6 == F0 read_streams
rho = h.float().square().mean(-1, keepdim=True).add(1e-5).sqrt()
c = bank[..., 1:4, :].float()                                 # DepthRoute checkpoints L3, L6, L9 (RMS-normed); L0 excluded
h = (h.float() - rho * (lam.view(1, 1, 3, 1) * c).sum(-2)).to(h.dtype)   # lam init 0
h = final(h)                                                  # then tied LM head + CopyDoc, unchanged
```

**Init.** λ = 0 and β = 0.6 reproduce F0 exactly. The probe optimum is λ ≈ (0.008, −0.014, 0.059) at frozen weights. L0 is excluded because both signs are harmful (+0.022 … +0.041 nats).

**Exact matching.** λ (3) and β (1) add 4 parameters. L10 `post` becomes `FoldedNorm(512, folded=4)`. Net 0 parameters, 0 FLOPs, 0 KV.

**Optimizer groups.** λ and β go to AdamW nodecay (mult 1, wd 0). At lr 4e-4 the probe optimum is reachable in under 200 consistent steps.

**Leakage proof.** Every term is time-local. ĉ_{j,t} is the RMS-normed stream read at position t of layer 3j, which is already causal and document-local in F0, and ρ is a per-token norm. Nothing new connects positions.

**Compatibility.**
- *KoraFlash:* it reads the same checkpoints read-only, and the tap set and order are unchanged.
- *KORA2/kora-rs:* four FP32 scalars. The final-norm input formula changes, and the checkpoints are already held per token for DepthRoute.
- *Pass 2:* `interlayer=True` is kept. Replace the tail `h = self.final(before)` of `_bridge_features` with the formula above, using `x` (final streams) and `bank`, both in scope, and mirror it in `Model.features`.
- *Production:* λ for L3, L6, L9 and L12, plus β, gives 5 scalars.

### 4.4 `G4_LateSemReader`

**Change.** `Config(readers=(6, 9, 11))`. Nothing else changes, and the bank, values, keys and reader shapes are identical. The readers are created in the same order under `reseed(214)`, so the three reader parameter sets keep their F0 initial values (reader #1 now sits at L6, #2 at L9, #3 at L11).

**Exact matching.** 0 parameters, 0 FLOPs, 0 KV.

**Optimizer groups.** Unchanged:

| Parameters | Group |
|---|---|
| Reader `query`, `out`, `gate` | AdamW matrix |
| `log_tau`, norms | nodecay |
| `bank.k1`, `bank.k2`, `bank.u` | "keys" (mult 2) |
| `bank.values` | "values" (mult 5) |
| Tied embedding and Engram tables | Sinkhorn |

**Leakage proof.** A reader at t uses h_t only, through a product-key lookup into static parameters. Bias and EMA load updates commit only after a successful optimizer step, through `commit_readers`, which pools 0.75 local and 0.25 shared. Near-tie CPU replay (`PrefixRouting`) is decode-only and now stops at layer 11 instead of 9. Required check: compare `slots_6`, `slots_9` and `slots_11` in the CPU audit.

**Compatibility.**
- *KoraFlash:* checkpoints are taken *before* the semantic correction at each layer, so they are unaffected.
- *KORA2:* reader sites are already a declared field. Production moves (3, 7, 10) → (7, 10, 13).
- *Pass 2:* `_stable_scores` patches every reader by name, and `_bridge_features` iterates readers generically. No hook changes.

**Abort rule.** If the trained L11 gate mean is also < 0.02 at 64 MiB, try `(6, 9, 10)` once, then KILL.

### 4.5 `G5_Stack`

G1 + G2 + G3 + G4, with L9 shared 1032, `FoldedNorm(48)` at L11 `post` and `FoldedNorm(4)` at L10 `post`. Census: **103,823,888 total, 56,637,968 active, 119,826,562 matrix FLOPs/token (119,924,866 with Canon), 12,582,912 B main KV**, identical to F0, plus a 3,072 B decode carry. The leakage proof is the composition of 4.1–4.4, and the full CPU audit runs on the stacked model. Wall-clock equals G1 plus G2.

### 4.6 Cheap ablations (short specs)

- **`C1_CanonFast`.** Canon weights [4,512] move from AdamW "matrix" (wd 0.03) to a new group `canon` with mult 10 (lr 4e-3) and wd 0. There is no architecture change, and F0's init is unchanged. Success signal: lag-energy share > 10% at some layers and fewer heads with ≥ 0.15 mass on t−1.
- **`C2_LowRankElementGate`.** g = σ(B(A z)) reshaped to [8, 64] and multiplied into the head outputs before W_O. A[:8] = F0's gate weight init, B = block expansion (B[c, h] = 1 if channel c belongs to head h), and the remaining A rows are N(0, 0.02) with B columns 8..63 zero. Every layer loses 60 shared units, and A/B join NorMuon (regex extended to `gate_a|gate_b`).
- **`C3_PairDiffGate`.** See 3.2 variant C. W_λ goes to AdamW matrix (zero init), and every layer loses 4 shared units.
- **`C4_SharedToRouted`.** Shared widths become L2–L7 576, L8 528 and L9 476, and routing is top-3 of **13** × 576. The active routed width rises from 1152 to 1728. The 13th expert per site (+589,824) restores the stored total, and the wider router (+512 per site) is paid by −4 units at L9. Census: 103,823,888 total, 56,637,968 active, 119,826,562 FLOPs/token, all exact. Per-expert token share rises from 2/12 to 3/13. Needs the k = 3 half of Port B.
- **`C5_CopyDoc3gram`.** `three = two & (prev2[:, :, None] == p3[:, None, :]) & (p3 != MISSING)[:, None, :]`, and the score adds β₃·three with β₃ = 0 at init. It needs a third history column (`cache.ids` keeps 3 extra columns at decode), and one gain is folded.

---

## 5. Screening and promotion protocol

### Stage 0 — CPU qualification (0 GPU, about 10 min total)

1. **Census.** Each arm must reproduce F0's 103,823,888 / 56,637,968 / 119,826,562 / 119,924,866 exactly, or state the intended difference. The `FlopCounterMode` check of `v11_costs.measure_cost` must agree with the analytical count.
2. **Neutral init.** For G2, G3, C1 and C5, the logits at init must equal F0's to ≤ 1e-6 FP32 on CPU with the same seed. C2 and C3 are exactly neutral in the gate path but trim FFN width, which re-draws the shared down projections. They, G1, G4 and C4 change shapes or placement and instead report the init loss and the routed/shared energy ratio.
3. **Leakage.** `future_max_abs == 0.0` and `cross_bos_max_abs == 0.0` on CPU, batch 2 × 64, BOS at 0 and 32, future cut 40. Compare raw logits, log-probs, hidden states, every MoE `ids`/`weights` and every reader's `slots`. G2 also gets the mid-document window-start case.
4. **Optimizer partition dump.** Every parameter appears in exactly one group with the lr, wd and mult stated above, and the Sinkhorn groups still own exactly `emb.weight` and the two Engram tables.

### Stage 1 — 64 MiB screen (16.58M tokens, ~1,350 steps, B6×A2, seed 4829, Pass 2, about 5.5–6 min per arm)

**Run order** (one GPU, one process at a time, per the Pass 2 rules):

1. `F0r`, a replicate of F0 with init seed 9059 and the same data order, to measure the training-noise floor. If the runner ties init and data order to one seed, run a full seed-9059 F0 instead and say so in the report.
2. G3, G4, G2, C1 (no kernel work).
3. G1, C4 (after Port A).
4. G5.
5. C2, C3, C5.

Total ≈ 11 runs ≈ 65 min.

**Report** for each arm: Mix, Code, Wiki and Rare BPB; the paired 5,000-draw document bootstrap ΔMix versus F0 (the Wave 8A method); tok/s; peak VRAM; and the arm diagnostics:

| Arm | Diagnostics |
|---|---|
| G1 | Dead experts (must be 0/144), effective experts (≥ 17.9/18), top-3 margin |
| G2 | Trained α per layer and KV head; t−1 head count |
| G3 | λ and β |
| G4 | Gate means of the L6, L9 and L11 readers |
| C1 | Canon lag-energy share |

**Gate.**

| Outcome | Rule |
|---|---|
| **PASS** | ΔMix ≤ **−0.0020**, bootstrap CI upper bound < 0, no domain (Code, Wiki, Rare) worse by > +0.0030, 0 dropped assignments |
| **GREY** (−0.0020 < ΔMix ≤ −0.0008) | Replicate the arm and F0 at seed 9059. PASS if the two-seed mean ≤ −0.0015 and both signs agree |
| Otherwise | **KILL** |

**Why −0.0020.** The paired-bootstrap half-width at 64 MiB is 0.0008–0.0010 (Wave 8A). The bootstrap covers only evaluation sampling, not training stochasticity. Wave 3 shows that seed-to-seed variation of a contrast reaches about 0.002 (`B3−B0`: −0.00435 at seed 4829 versus −0.00235 at seed 9059). `F0r` calibrates this locally.

### Stage 2 — 256 MiB (65.83M tokens, 5,368 steps, ~21–23 min train + ~3 min benchmarks per arm)

**Entrants:** every Stage 1 PASS plus G5, with G5 rebuilt from the passing components only.

**Report:** the six downstream benchmarks (ARC-Easy acc/norm, HellaSwag norm, PIQA, LAMBADA, HumanEval and MBPP BPB) with McNemar tests on the paired correctness bitstrings already stored by the evaluator, plus the probe curve.

**Gate.**
- ΔMix ≤ **−0.0015** versus F0 = 0.99609 with CI < 0.
- Wiki Δ ≤ 0.
- No McNemar net loss significant at p < 0.05 on ARC-E or HellaSwag.
- At equal wall-clock, interpolate the arm's probe curve at F0's 1,272.4 s; the arm must not be worse. For G1/G5 this applies only after Port B; before that, report equal-token results plus the projected time.

### Stage 3 — 512 MiB confirmation (131.8M tokens, about 43 min per arm)

**Entrants:** the best single arm and G5.

**Gate:** ΔMix ≤ −0.0015 versus F0's 512 MiB reference (0.93498, from the G4 E4 run; rerun F0 locally at 512 MiB once so the comparison is paired) with CI < 0, and Wiki and MBPP not worse.

### Stage 4 — modifying the frozen `510M-A160M` spec

All of the following must hold for the stack, or the winning subset:

1. ΔMix ≤ **−0.0030** at 256 MiB **or** ≤ **−0.0020** at 512 MiB, CI < 0.
2. The sign replicates on a second seed at 64 or 256 MiB.
3. Every component is individually non-negative at 64 MiB, so no hitchhikers ride on a strong partner.
4. A ≤ 2 CU G4 Blackwell preflight at the production geometry (Global 4K, No-MTP, B16×A2, `torch.compile`, FlexAttention, `F.grouped_mm`) reaches ≥ 0.97 × 109,887 = **106,590 tok/s** with peak VRAM ≤ 56 GiB.
5. The CPU causality and cross-BOS audits return 0.0 at the production geometry.
6. A KORA2 export round-trip and kora-rs BF16/Q8 decode parity hold against the PyTorch reference at the existing release tolerances.
7. The KoraFlash tap contract is unchanged (L0, L3, L6, L9, L12).

**If only G3 and/or G4 pass,** they are zero-cost and zero-risk and may enter the spec at the Stage 2 gate alone. If G1 passes only with Port A speed, it may enter the production spec on Blackwell, where `F.grouped_mm` is native, provided criterion 4 holds.

---

## 6. Risks and what would change these verdicts

- **G1.** Fine granularity can underperform at tiny token budgets if the router learns too slowly (AdamW lr 4e-4, init std 0.001). Watch the top-3 margin and effective experts. If G1 wins clearly, the next point is 36 × 192 top-6 (also 64-aligned and exactly iso), which needs `_moe_plan` raised beyond 24 experts.
- **G2.** α may stay near 0 if heads win the race anyway. G2b and C1 together tell us whether the mechanism or its learnability is at fault. If α grows but BPB does not move, the previous-token heads serve local syntax rather than induction, and the shift is redundant.
- **G3.** The probe is base NLL on 16 windows. The pointer mixture may absorb part of the code/wiki gain. Joint training could also make the network stop writing the residue, which would show up as a gain at init that later vanishes.
- **G4.** The L11 reader may also shut. The abort rule handles this.
- **Methodology.** No result in this wave counts unless it beats `F0r`'s noise floor. The F-wave CIs did not include training-seed variance.

---

## Appendix A. F0 reference census (`E4_MoE_NoMTP`, arena geometry)

| Item | Value |
|---|---|
| Layers / d / heads / KV / head dim / context / vocab | 12 / 512 / 8 / 4 / 64 / 1024 / 16384 |
| Dense FFN widths (ReLU², no gate) | L0–L1 2304, L10–L11 2256 |
| Routed sites L2–L9 | Shared 1152 (L8 1104, L9 1056) + top-2 of 12 × 576 |
| Stored / active parameters | 103,823,888 / 56,637,968 (routed expert parameters 56,623,104; inactive 47,185,920) |
| Matrix FLOPs/token (2/MAC, dense square) | 119,826,562. Canon 98,304 more, total 119,924,866 |
| MAC breakdown per token | Blocks (Q, O, KV, QK+AV) 22,020,096 · FFN 18,628,608 · routed 9,486,336 · gates 49,152 · HC 98,304 · head 8,388,608 · Engram 132,352 · SemBank 850,176 · DepthRoute 29,696 · CopyDoc 229,953 |
| KV (BF16, 1K) | Main 12,582,912 B · CopyDoc 262,144 B |
| Muon matrix FLOPs per update | 1,125,289,820,160, of which experts are 837,518,622,720 |
| Pass 2 NorMuon batches | `[204,512,576]`, `[16,512,1152]`, `[8,512,2304]`, `[144,64,512]`, `[12,256,512]` |

## Appendix B. Pass 2 hook map per arm

| Hook (`fast_options`) | G1 | G2 | G3 | G4 | G5 | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|---|---|---|---|---|
| `qkv` (fused QKV/RoPE/value mix) | kept | kept (+ shift after) | kept | kept | kept | kept | kept | kept | kept | kept |
| `_Flash` AOTriton varlen | kept | kept | kept | kept | kept | kept | kept | kept | kept | kept |
| `dispatch="grouped"` + `combine` | Port A: lost (−7%). Port B: kept | kept | kept | kept | as G1 | kept | kept | kept | k = 3 port | kept |
| `bridge` / `hc` / `controls` | kept | kept (`rel` stash) | kept | kept | kept | kept | kept (gate line) | kept (gate line) | kept | kept |
| `interlayer` | kept | kept | kept (tail patched) | kept | kept | kept | kept | kept | kept | kept |
| `polar` / `turbo` NorMuon plan | new batch (384, 512) | kept | kept | kept | as G1 | kept | A/B join (64, 512) | kept | kept | kept |
| `canon` / `window` | kept | kept | kept | kept | kept | kept | kept | kept | kept | kept |
| `ce` (HIP tied head) | kept | kept | kept | kept | kept | kept | kept | kept | kept | kept |
| `witness` | kept | kept | kept | kept | kept | kept | kept | kept | kept | kept (the 3-gram bonus is added to the CopyDoc score before Witness) |
