# Kora v2.5 Original Architectural Challengers (N1–N5): First-Principles Design

**Status:** design and mathematical vetting only. No arm has been trained yet.
**Date:** 2026-12-25.
**Frozen Baseline:** `F0_KoraV2_Freeze` (`E4_MoE_NoMTP`), `103,823,888` stored / `56,637,968` active parameters, `119,826,562` matrix FLOPs/token (`119,924,866` with Canon), `12,582,912 B` main KV + `262,144 B` CopyDoc KV at `T = 1024`.
**Compute spent on this design:** 0 GPU-seconds, 0 CU.

This design complements the `G1–G5` / `C1–C5` challenger slate in `kora_v25_challengers_design.md` and the separate optimizer/training track. Every proposal below is original to Kora's multi-system topology (`mHC2` + `DepthRoute` + `Static Engram` + `Latin-Square XOR SharedSemBank` + `ReLU²` Sparse MoE + `CopyDoc`/`Witness`/`ConfidenceGuard`), avoids duplicating `G1–G5` or `C1–C5`, avoids resurrecting killed `K1–K14` or `F1–F6`, and stacks orthogonally with `G5_Stack` at exact zero parameter, FLOP, and KV budget delta.

---

## 0. Executive Decision Summary

The CPU weight and activation probe of the trained `256 MiB F0` checkpoint (`kora_v25_challengers_design.md`, Section 2) together with a first-principles algebraic audit of `v11_models.py`, `v11_frontier.py`, `v11_core.py`, `v11_semantic.py`, and `v11_moe.py` expose **five distinct structural bottlenecks**, one in each core Kora subsystem:

1. **`mHC2` self-organized into a Dual-Bus machine, yet every module is still single-bus coupled.** In trained `F0`, `mHC2` keeps `p ≈ 0.99–1.00` (streams never blur), MoE reads Bus 1 exclusively (`a ≤ 0.044`) and writes exclusively to Bus 0 (`w1 ≤ 0.009`), and Attention reads mostly Bus 0 (`0.61–0.90`), leaving `cos(x⁰, x¹) ∈ [−0.26, +0.49]`. Yet `Q`, `K`, and `V` are forced onto the same single stream blend; `Shared Expert`, `Routed Experts`, and the `MoE Router` are all forced onto Bus 1 (making the Shared Expert redundant at `1/8–1/12` routed energy and blinding the router to all prior MoE outputs on Bus 0); and `Engram`/`SharedSemBank` blindly read `0.6 x⁰ + 0.4 x¹` and broadcast equally `(1, 1)` to both streams.
2. **`Static Engram` spends `14.8%` of active parameters (`8.39M`) under catastrophic single-hash collision.** Every bigram and trigram maps to one `64`-dim bucket out of `65,536`. Against `100K` frequent trigrams, a rare trigram has a `78.3%` probability of total destruction by a single collision, and neither bigram nor trigram can match gapped code/syntax templates (`for _ in`, `def _(`, `self._ =`, `the _ of`).
3. **Kora's `MoE` router starves `(E − K)/E` of its experts of gradient on every token.** Because `p = logits.gather(-1, ids).softmax(-1)` is shift-invariant over only the `K` winners, `Σ_{m ∈ top-K} ∂L/∂s_m = 0` and all `E − K` unselected router rows receive **exact zero gradient** (`10/12` in `F0`, `15/18` in `G1`, `33/36` in production `G1`), while every token receives a constant routed gain `K` even when load-balancing bias forces a mismatched expert.
4. **`CopyDoc` forces verbatim n-gram continuation and long-range semantic entity copying into one `1 × 64` distance-blind softmax.** Single-head competition drove trained `β₁` down from `1.5 → 0.81` and `β₂` from `2.0 → 1.24`; `CopyDoc` has zero sensitivity to causal distance `t − j` (unable to prefer a recent variable binding over a stale one `900` tokens earlier); and its gate sees `peak = max score` rather than `ln(max α)`, fooling it on multi-match ties.
5. **`SharedSemBank` gates `4` independent product-key heads and `256` static value channels behind one match-blind scalar.** The `softmax(-1)` + joint `RMSNorm(256)` destroys absolute match confidence and sharpness before a single scalar gate (which drove `L3` to `0.0052` and suppressed `L6` to `0.114`), retrieved slots are 0th-order static additive vectors rather than context-modulated features, and the `LatinXOR` bonus is hardcoded at `0.5` (`16×` drowned out by `τ ∈ [2, 32]`) with only one Latin square.

### Ranked Promoted Challengers (`N1–N5`)

Conventions match `kora_v25_challengers_design.md`: **Prior ΔMix** is expected change at `64 MiB` vs `F0 = 1.16410` (negative is better); parameter and FLOP deltas are **after exact compensation** (`103,823,888` stored / `56,637,968` active / `119,826,562` matrix FLOPs / `119,924,866` with Canon); Pass 2 throughput is relative to `E4 B6×A2` (`52,477 tok/s`, `234.16 ms/step` on RX 7900 XTX); Blackwell throughput is relative to `Global 4K + No-MTP` (`109,887 tok/s` at `510M-A160M`).

| Rank / ID | Mechanism | Prior ΔMix @64 MiB | Δ stored / Δ active | Δ matrix FLOPs | Δ KV (1K BF16) | Pass 2 RX 7900 XTX | G4 Blackwell 510M-A160M | Synergy with `G1–G5` |
|---|---|---:|---|---:|---|---|---|---|
| **`N1_CrossBus`** | Dual-Bus Cross-Stream Role Decoupling (`Q/K/V`, `Shared/Routed/Router`, `Engram`/`SemBank`) | **`−0.0030 … −0.0080`** | `0 / 0` (`+20,480` mat, `+55` sc; `L8 −20` shared, `L0 FoldedNorm(55)`) | `0` | `0 B` | `−0.7%` (splits `_QKVLinear` into 3 GEMMs; keeps `_QKVPost`, `_Flash`, `grouped`, `hc_combine`, `ce`, `witness`) | `≈ −0.2%` (Inductor fuses stream blends; compute-bound GEMMs) | Amplifies `G1` (router sees `x⁰`) and `G4` (`L11` reader steers to `x⁰`) |
| **`N2_SkipHashEngram`** | Multi-Hash Subspace (`8 × 65536 × 16`) + Skip-Bigram `(x_{t−2}, x_t)` Static Engram | **`−0.0025 … −0.0070`** *(widens at 256/512 MiB & 25B)* | `0 / 0` (`2 × 262144 × 16` = exact `8,388,608`) | `0` | `0 B` | `≈ −0.1%` (runs once before the 12L trunk; `0` trunk hook changes) | `≈ −0.1%` (identical `Sinkhorn` byte footprint) | `100%` orthogonal to `G1–G5` & `C1–C5` |
| **`N3_OddsRoute`** | Contrastive Global-Odds MoE Routing (`g = 2σ(α·u)` from selected vs unselected LSE) | **`−0.0020 … −0.0055`** *(stronger on `G1` & 36-expert prod)* | `0 / 0` (`+8` sc; `L1 FoldedNorm(8)`) | `0` | `0 B` | **`0.0%`** (`hc_combine` already accepts arbitrary FP32 `prob`; `0` HIP edits) | **`0.0%`** (tiny `[N, E]` LSE fused by Inductor) | Direct fix for `G1_FineMoE18x384` slow-router / top-3 margin risk |
| **`N4_DualCopyDoc`** | Dual-Specialist (`2 × 32`) `CopyDoc` + Adaptive Log-Distance Recency + Sharpness Guard | **`−0.0020 … −0.0050`** *(Code/Wiki/Rare `−0.004 … −0.012`; grows at 4K/8K)* | `0 / 0` (`+2,048` mat, `+15` sc; `L9 −2` shared, `L10 FoldedNorm(15)`) | `0` | `0 B` main/ptr (`+4,096 B` alignment carry) | `−0.3%` (reuses HIP `witness` twice on `[B,T,T]`; `0` trunk hook changes) | `≈ −0.2%` (`0` extra KV; tiles identically to 1-head at 4K) | `100%` orthogonal to `G1–G5`; composes directly with `C5_CopyDoc3gram` |
| **`N5_SemModMOLS`** | Match-Aware Rank-64 Bilinear `SharedSemBank` + Per-Reader `GF(2^k)` MOLS-2 + `τ`-Scaled Latin Bonus | **`−0.0020 … −0.0045`** | `0 / 0` (`+153,600` mat, `+48` sc; `L2–L7 −24`, `L8 −6` shared, `L1 FoldedNorm(48)`) | `0` | `0 B` | `≈ −0.2%` (3 readers only; keeps `_stable_scores` and all trunk HIP kernels) | `≈ 0.0%` (64-aligned rank-64 GEMMs) | Composes directly with `G4_LateSemReader` (or revives `L3` standalone) |
| **`N_Stack` / `GN_GrandStack`** | `N1–N5` combined / `G5 + N1–N5` combined | **`−0.008 … −0.020`** (`N_Stack`) / **`−0.011 … −0.028`** (`GN_GrandStack`) | **`0 / 0`** exact (`103,823,888` / `56,637,968`) | **`0`** exact | `0 B` main/ptr (`+7,168 B` carry in `GN`) | `N_Stack`: `−1.3%`; `GN`: `G1 + (−1.3%)` | `N_Stack`: `−0.5%`; `GN`: `G1 + (−0.5%)` | All 9 components have disjoint `FoldedNorm` & FFN budgets |

---

## 1. `N1_CrossBus` — Dual-Bus Cross-Stream Role Decoupling

### 1.1 Mechanistic Motivation

The `256 MiB F0` probe revealed that `mHC2` spontaneously partitioned the trunk into two nearly orthogonal buses (`cos(x⁰, x¹) = −0.256` at `L1`, `0.306–0.312` at `L6–L9`; `‖x⁰ − x¹‖ / ‖x⁰ + x¹‖ = 0.75–1.04`; mixing `p = 0.98–1.00`):

- **Bus 0 (`x⁰`):** the FFN/MoE semantic accumulator (MoE writes `97–99%` of its output into `x⁰`, and Attention reads `71–90%` from `x⁰` at `L3–L11`).
- **Bus 1 (`x¹`):** the clean contextual/memory highway (MoE reads `95.6–99.97%` from `x¹` and writes `≤ 0.9%` back into `x¹`).

This explains why fixed stream assignment (`K8`) was redundant — `mHC2` already discovered stream specialization — while exposing **three severe single-bus bottlenecks** that `mHC2` *cannot* fix on its own:

1. **Attention `Q/K/V` Conflict:** `hc[0]` produces one scalar blend `h₀ = a₀ x⁰ + (1 − a₀) x¹` fed identically into `Q`, `K`, and `V`. A layer cannot query with the deep MoE semantic state (`Q ← x⁰`) while matching against clean lexical/Engram keys (`K ← x¹`) or retrieving values from a chosen bus (`V ← x⁰` or `x¹`).
2. **Shared vs. Routed Competition & Blind Router:** In `L2–L9`, `hc[1]` forces `a₁ ≤ 0.044`, so the Shared Expert (`1152` units), the Routed Experts, and the MoE Router all read `x¹`. The Shared Expert competes directly with Routed Experts on the exact same input (producing `1/7.6` to `1/11.8` of routed energy), while the MoE Router cannot see Bus 0 (`x⁰`), blinding routing decisions to every preceding MoE layer's semantic output unless Attention happened to copy it into `x¹`.
3. **Blind Tri-Memory Broadcast:** `Static Engram` (`L1, L10`) and `SharedSemBank` (`L3, L6, L9` or `L6, L9, L11`) always read fixed `0.6 x⁰ + 0.4 x¹` and add `delta` with equal weight `(1.0, 1.0)` to both buses, forcing Bus 1 and Bus 0 to receive identical memory updates despite their opposite roles.

### 1.2 Exact PyTorch Equations

Every decoupled read is parameterized as an **affine displacement along `d = x⁰ − x¹`** anchored at the existing `mHC2` read `h`:
$$h_{\text{role}} = h + \gamma_{\text{role}} \cdot (x^0 - x^1) = (a + \gamma_{\text{role}})\,x^0 + (1 - a - \gamma_{\text{role}})\,x^1, \qquad \gamma_{\text{role}} \in (-1, 1).$$

Why this parameterization strictly dominates logit shifting `σ(logit(a) + δ)`:
- The weights sum identically to `1.0`, so when `x⁰ ≈ x¹` (e.g. `L0`), `h_role ≈ x⁰` can never cancel to zero.
- At `L1–L3` MoE where `a₁ ≈ 0.0003` (`logit(a₁) ≈ −8.1`), logit shifting suffers `3,300×` sigmoid gradient vanishing (`a₁(1 − a₁) = 3×10⁻⁴`), whereas `tanh(0)' = 1.0` gives full unit-gain gradient immediately and reaches pure `x⁰` cleanly.
- It also permits modest signed-difference extrapolation (`a + γ ∈ (−1, 2)`), stabilized immediately by the shared `pre` / `post` `RMSNorm`.

```python
# --- Inside FrontierBlock (all 12 layers for Attention; routed sites L2..L9 for MoE) ---
# Added modules:
#   self.bus_attn = Linear(c.d, 2, bias=True)          # all 12 layers; weight=0, bias=0
#   self.bus_moe  = Linear(c.d, 2, bias=True)          # sites L2..L9 only; weight=0, bias=0

# 1. Attention Cross-Bus Read (keeps hc[0], pre, canon[0], q.weight, kv.weight shapes untouched)
h_q, c1 = self.hc[0](x)                                # [B, T, 512], exact F0
x0, x1 = x.unbind(-2)
diff0 = x0 - x1
p_q = self.pre(h_q)                                    # [B, T, 512], already computed in F0
z_q = self.canon[0](p_q, rel, cache, i, 0)             # [B, T, 512], exact F0
g_k, g_v = torch.tanh(self.bus_attn(p_q).float()).to(x0.dtype).unbind(-1)
z_k = self.pre(h_q + g_k.unsqueeze(-1) * diff0)        # [B, T, 512]
z_v = self.pre(h_q + g_v.unsqueeze(-1) * diff0)        # [B, T, 512]
# Attention projections reuse exact F0 weights (0 extra Q/K/V params or MACs):
#   q_raw = self.q(z_q)                                # [B, T, 512]
#   k_raw = linear_slice(self.kv, z_k, 0, c.kv*c.head) # [B, T, 256]
#   v_raw = linear_slice(self.kv, z_v, c.kv*c.head, 2*c.kv*c.head) # [B, T, 256]
# Output gate keeps z_q; QK-norm, 50% pRoPE, ValueRoute, SDPA/Flex/_Flash unchanged.

# 2. MoE Cross-Bus Read (sites L2..L9; keeps hc[1], post, canon[1], grouped() & hc_combine untouched)
h_1, c2 = self.hc[1](x)                                # [B, T, 512], exact F0
x0, x1 = x.unbind(-2)
diff1 = x0 - x1
p_1 = self.post(h_1)                                   # [B, T, 512], already computed in F0
z_routed = self.canon[1](p_1, rel, cache, i, 1)        # [B, T, 512], exact F0
if self.experts is not None:
    g_sh, g_rt = torch.tanh(self.bus_moe(p_1).float()).to(x0.dtype).unbind(-1)
    z_shared = self.post(h_1 + g_sh.unsqueeze(-1) * diff1)
    z_router = self.post(h_1 + g_rt.unsqueeze(-1) * diff1)
    shared_out = self.mlp(z_shared)
    delta, info = self.experts(z_routed, shared_out, router_in=z_router, trial=trial)
else:
    delta, info = self.mlp(z_routed), None

# --- Inside Model.features (Tri-Memory Asymmetric Stream Steering) ---
# Added parameters:
#   self.mem_bus_static = nn.Parameter(torch.zeros(len(c.static_layers), 3))  # 2 x 3 = 6 scalars
#   self.mem_bus_sem    = nn.Parameter(torch.zeros(len(c.readers), 3))        # 3 x 3 = 9 scalars
# KoraFlash checkpoints are captured from read_streams(x) BEFORE DepthRoute/memory (100% unchanged).
# After DepthRoute adds (h_depth - before) to both streams:
#   For each Static Engram or SharedSemBank injection at layer i with params (r, w0, w1) = tanh(p):
#     x0, x1 = x.unbind(-2)
#     h_cur = read_streams(x)
#     h_in = h_cur + r * (x0 - x1)
#     delta_m = mem_module(h_in, ...) - h_in
#     x = torch.stack((x0 + (1.0 + w0) * delta_m, x1 + (1.0 + w1) * delta_m), -2)
```

Note on CPU decode parity: `linear_slice` applies the identical 16-row eval padding rule as `v11_core.Linear` when `not training and not is_grad_enabled() and x.device.type == "cpu" and x.size(0) == 1 and x.size(1) < 16`.

### 1.3 Neutral Initialization Proof

At step 0:
- `bus_attn.weight = 0`, `bus_attn.bias = 0` ⇒ `g_k = g_v = 0` ⇒ `z_k = z_v = pre(h_q)`. Because `canon[0].weight = [1, 0, 0, 0]` at init, `z_q = pre(h_q) = z_k = z_v` bitwise.
- `bus_moe.weight = 0`, `bus_moe.bias = 0` ⇒ `g_sh = g_rt = 0` ⇒ `z_shared = z_router = post(h_1) = z_routed` bitwise.
- `mem_bus_static = 0`, `mem_bus_sem = 0` ⇒ `r = w0 = w1 = 0`. Since `read_streams(x + Δ·1) = read_streams(x) + Δ`, sequential `DepthRoute → Engram → SemBank` produces the exact same `h_in` and exact same `x + (h_depth − before) + delta_s + delta_m` as `F0` bitwise.
- Step-1 gradient is strictly non-zero on every new parameter because `x⁰ − x¹ = 0.1 · roll(x) ≠ 0` at `L0` and `‖x⁰ − x¹‖ ≈ 1.0` at `L1–L11`, `tanh'(0) = 1`, and `p_q, p_1 ≠ 0`.

### 1.4 Exact Iso-Param, Iso-FLOP & Production Scaling Accounting

| Component | Arena (`d = 512`, `12L`, `8` MoE sites) | Production (`510M-A160M`, `d = 768`, `14L`, `12` MoE sites) |
|---|---:|---:|
| `bus_attn` weights (`L × 2d`) | `+12,288` params / `+12,288` MACs | `+21,504` params / `+21,504` MACs |
| `bus_moe` weights (`S × 2d`) | `+8,192` params / `+8,192` MACs | `+18,432` params / `+18,432` MACs |
| Total matrix overhead | `+20,480` params / `+40,960` FLOPs | `+39,936` params / `+79,872` FLOPs |
| Exact matrix compensation | **`L8` shared FFN `−20` units** (`1104 → 1084`: `−20,480` params / `−40,960` FLOPs) | `L12–L13` shared FFN `−13` units each (`−26 × 1,536 = −39,936` params / `−79,872` FLOPs) |
| Scalar overhead (biases + 5 memory sites × 3) | `24 + 16 + 15 = +55` scalars (`0` MACs) | `28 + 24 + 15 = +67` scalars (`0` MACs) |
| Exact scalar compensation | **`L0 post` → `FoldedNorm(512, 55)`** (dense layer: `post` feeds `canon[1]` only) | `L0 post` → `FoldedNorm(768, 67)` |
| **Net Δ stored / Δ active / Δ FLOPs / Δ KV** | **`0` / `0` / `0` / `0 B`** | **`0` / `0` / `0` / `0 B`** |

### 1.5 Causality, Cross-BOS & Compatibility Proof

- **Causality & Cross-BOS (`0.0`):** `x⁰ − x¹`, `bus_attn(p_q)`, `bus_moe(p_1)`, and asymmetric memory writes are strictly token-local operations at position `t`. No new cross-position path exists; `z_k, z_v, z_shared, z_router` do not introduce any new `CanonConv` ring or temporal state. `future_max_abs == 0.0` and `cross_bos_max_abs == 0.0` follow immediately from `F0`.
- **KV Cache & Decode State:** `0 B` extra KV cache and `0 B` extra decode carry.
- **KoraFlash:** `L0, L3, L6, L9` (and `L12` in production) anchors are recorded from `read_streams(x)` before `DepthRoute` and memory injections, unchanged bit-for-bit.
- **Optimizer Groups:** `bus_attn.weight`, `bus_moe.weight` → AdamW `matrix` (`lr = 4e-4`, `wd = 0.03`); `bus_attn.bias`, `bus_moe.bias`, `mem_bus_static`, `mem_bus_sem` → new AdamW group `bus_ctrl` (`mult = 10`, `lr = 4e-3`, `wd = 0.0`, betas `(0.9, 0.95)`) so layer-level bus roles emerge in the first ~100 steps; `q.weight`, `kv.weight`, `experts.*` stay untouched in `NorMuon + CWD`; `Sinkhorn` still owns exactly `emb.weight` and `memory.tables.{0,1}.weight`.
- **Hardware Reality Check:**
  - *Pass 2 RX 7900 XTX:* `_QKVLinear` splits into 3 BF16 GEMMs (`[N, 512]@[512, 512]`, `[N, 512]@[512, 256]`, `[N, 512]@[512, 256]`) concatenated into `raw [N, 1024]`, keeping **`_QKVPost`, `_Flash`, `grouped`, `hc_combine`, `hc_start2` (on 7/12 layers), `hc_middle2`, `ce`, `witness`, and `_MuonPlan` 100% intact**. Estimated overhead: **`−0.7%`**.
  - *Blackwell `510M-A160M`:* Inductor fuses the `h + γ(x⁰ − x¹)` blends into `RMSNorm`; all three Q/K/V GEMMs at `N = 65,536` are compute-bound. Estimated overhead: **`≈ −0.2%`**.
- **Falsification Diagnostic:** Log trained per-layer `(g_k, g_v, g_sh, g_rt)` means/stds and `(r, w0, w1)` on the 5 memory sites, plus the `routed_ms / shared_ms` energy ratio. If `max |g_k|, |g_v|, |g_sh|, |g_rt| < 0.05` everywhere and `ΔMix > −0.0010`, the two streams do not need role-specific views — KILL.

---

## 2. `N2_SkipHashEngram` — Multi-Hash Subspace + Skip-Bigram Static Engram

### 2.1 Mechanistic Motivation

`Static Engram` holds `8,388,608` parameters (`14.8%` of `F0`'s active parameters, `25.17M` in `510M-A160M`), trained at `5×` `Sinkhorn` LR, and its `L1` gate is saturated at `0.9999` (`9.8%` relative change of `h`). Yet `v11_core.py` hashes each bigram `(x_{t−1}, x_t)` into **one** bucket of `65,536 × 64` and each trigram `(x_{t−2}, x_{t−1}, x_t)` into **one** bucket of `65,536 × 64`.

The information-theoretic collision math is brutal:
- Even against only the top `M = 10,000` heavy-hitter n-grams, a single hash suffers probability `p₁ = 1 − (1 − 1/65536)^{10000} = 14.15%` of landing directly on a heavy-hitter bucket, destroying **100% of all 64 dimensions** for any rare n-gram. Against `M = 100,000` frequent trigrams, `p₁ = 78.26%`.
- Replacing one `(65536, 64)` lookup with **3 independent `(65536, 16)` subspace hashes** (`48` dims) drops the probability that *all* slices collide with a heavy-hitter by **`49.9×`** (`14.15% → 0.283%`), while keeping the exact same `1×` memory-read traffic per token and exact same per-row load factor (unlike summed Count-Sketch, which multiplies memory bandwidth and per-row collision load by `K×`). Because the `K` collision noises are independent across slices, `out[0]` and `out[1]` linearly decode clean n-gram representations via compressed-sensing super-resolution.
- Simultaneously, allocating `2` of the `8` independent `(65536, 16)` subspaces (`32` dims) to **Skip-Bigrams `(x_{t−2}, x_t)`** captures high-frequency gapped syntax/code templates (`for _ in`, `def _(`, `self._ =`, `the _ of`, `not _ to`) where a rare variable/noun at `t − 1` makes *both* the bigram `(x_{t−1}, x_t)` and the trigram `(x_{t−2}, x_{t−1}, x_t)` unseen, while `(x_{t−2}, x_t)` has massive support.

### 2.2 Exact PyTorch Equations

```python
# Exact table storage: TWO nn.Embedding tables (preserves Sinkhorn ownership contract exactly!)
#   self.tables = nn.ModuleList([
#       nn.Embedding(4 * c.bi, c.mem // 4),   # [262144, 16] = 4,194,304 params (exact F0)
#       nn.Embedding(4 * c.tri, c.mem // 4),  # [262144, 16] = 4,194,304 params (exact F0)
#   ])
# Distinct all-prime (salt, mult, mix) tuples; all intermediates < 2^62 (zero INT64 overflow):
_HASH_SPEC_0 = (  # tables[0]: 3x bigram (b, z) + 1x skip-bigram (a, z)
    (7639,  1000003, 2000000011, 0),
    (29717, 1000033, 2000000033, 1),
    (53411, 1000037, 2000000063, 2),
    (79193, 1000039, 2000000087, 3),  # skip-bigram (a, z)
)
_HASH_SPEC_1 = (  # tables[1]: 3x trigram (a, b, z) + 1x skip-bigram (a, z)
    (9157,  1000003, 2000000089, 0),
    (41611, 1000033, 2000000099, 1),
    (67801, 1000037, 2000000137, 2),
    (95203, 1000081, 2000000141, 3),  # skip-bigram (a, z)
)

def hash_ngram_seeded(x, modulus, salt, mult, mix):
    h = x[..., 0] ^ salt
    for j in range(1, x.shape[-1]):
        h = (h * mult + x[..., j] + 9176 * j) % 2147483647
    h = ((h ^ (h >> 16)) * mix) % 2147483647
    return (h ^ (h >> 13)) % modulus

# Inside Static.forward(self, a, b, z, draw=None):
bi_in   = torch.stack((b, z), -1)
skip_in = torch.stack((a, z), -1)
tri_in  = torch.stack((a, b, z), -1)

idx0 = torch.stack([
    hash_ngram_seeded(skip_in if slot == 3 else bi_in, self.c.bi, s, m, mx) + slot * self.c.bi
    for s, m, mx, slot in _HASH_SPEC_0
], dim=-1)                                             # [B, T, 4]
idx1 = torch.stack([
    hash_ngram_seeded(skip_in if slot == 3 else tri_in, self.c.tri, s, m, mx) + slot * self.c.tri
    for s, m, mx, slot in _HASH_SPEC_1
], dim=-1)                                             # [B, T, 4]

mem = torch.cat((
    self.tables[0](idx0).flatten(-2),                  # [B, T, 64]
    self.tables[1](idx1).flatten(-2),                  # [B, T, 64]
), dim=-1)                                             # [B, T, 128], exact F0 shape!
# Existing sequence-level 15% dropout, gates[0..1], and out[0..1] are 100% unchanged.
```

### 2.3 Variance-Preserving Initialization & `Sinkhorn` Scaling Proof

- Each table entry is initialized `N(0, 0.02)`, identical to `F0`. Concatenating `8` independent `16`-dim slices produces `mem ∈ ℝ^{B×T×128}` with identical per-coordinate variance `0.02²` and identical expected squared norm `128 · 0.02²` as `F0`.
- **Exact `Sinkhorn` invariance (`v11_optim.py`):** `balance_direction` ends on odd iteration `i = 10` (row L2-normalization) and scales by `√(cols)`. Thus every active row in `[262144, 16]` has L2 norm `√16 = 4` and **per-element update RMS `4 / √16 = 1.0`**, identical to `[65536, 64]` (`8 / √64 = 1.0`), while removing cross-slice Sinkhorn coupling between independent hash subspaces.

### 2.4 Exact Iso-Param, Iso-FLOP & Production Scaling Accounting

| Metric | Arena (`bi = tri = 65,536`, `mem = 64`) | Production (`bi = 262,144`, `tri = 131,072`, `mem = 64`) |
|---|---:|---:|
| Table shapes (`tables[0]`, `tables[1]`) | `[262144, 16]`, `[262144, 16]` | `[1048576, 16]`, `[524288, 16]` |
| Stored & active parameters | `8,388,608` (**Δ = `0`**) | `25,165,824` (**Δ = `0`**) |
| Matrix FLOPs/token (`gates`, `out`) | `264,704` (**Δ = `0`**) | `395,776` (**Δ = `0`**) |
| Memory bytes read per token (BF16) | `8 × 16 × 2 = 256 B` (**Δ = `0`**; each slice = one 32 B GPU sector) | `256 B` (**Δ = `0`**) |
| **Net Δ stored / Δ active / Δ FLOPs / Δ KV** | **`0` / `0` / `0` / `0 B`** | **`0` / `0` / `0` / `0 B`** |

### 2.5 Causality, Cross-BOS & Compatibility Proof

- **Causality & Cross-BOS (`0.0`):** `a, b = history_ids(ids, cache)` sets `b = MISSING` whenever `z == BOS` and `a = MISSING` whenever `b == BOS` or `b == MISSING`. Hence `(a, z)` never reads across a `BOS` boundary or beyond `t`. At `rel = 1` (first token after `BOS`), `(a, z) = (MISSING, x₁)` acts cleanly as a document-start unigram hash. `future_max_abs == 0.0` and `cross_bos_max_abs == 0.0`.
- **KV Cache & KoraFlash:** `0 B` KV delta, `0 B` decode carry delta (`cache.ids` already keeps `prev2, prev`), `KoraFlash` untouched.
- **Optimizer Groups:** `memory.tables.0.weight` and `memory.tables.1.weight` remain the exact `static_engram` `Sinkhorn` group (`mult = 5`, `wd = 0`, `γ = 0.98`, `K = 11`). All other groups untouched.
- **Hardware Reality Check:** Runs once per microbatch before the 12-layer trunk loop; `8` small integer hashes and `32 B`-aligned embedding gathers add `~0.1 ms/step` (`−0.1%`) on both Pass 2 RX 7900 XTX and Blackwell, with **zero Pass 2 hook changes**.
- **Falsification Diagnostic:** Compare column-block Frobenius norms of `memory.out[0]` and `memory.out[1]` across the 3 bigram slices, 3 trigram slices, and 2 skip-bigram slices, plus per-slice active bucket coverage (`> 95%`) and Code/Wiki/Rare BPB deltas. If skip-bigram columns collapse (`< 2%` of `out[0]` energy) and multi-hash fails to beat `F0` by `≤ −0.0015`, test pure `4 × bigram + 4 × trigram` once; if still neutral, KILL.

---

## 3. `N3_OddsRoute` — Contrastive Global-Odds MoE Routing

### 3.1 Mechanistic Motivation

Inspecting `v11_moe.py` reveals a mathematical flaw in Kora's top-`K` router that grows worse as expert count `E` increases (from `12` in `F0`, to `18` in `G1`, to `24` in frozen `510M`, to `36` in production `G1`):

```python
logits = F.linear(x.float(), router.float())       # [N, E]
ids = top_k(logits.detach() + bias)                # [N, K]
p = logits.gather(-1, ids).softmax(-1)             # [N, K]
routed = K * (p.unsqueeze(-1) * values).sum(1)
```

Because `p` is a local softmax over only the `K` winners:
1. **Unselected Expert Gradient Starvation:** For every unselected expert `j ∉ ids`, `∂L/∂s_j ≡ 0`, and for the `K` winners, `Σ_{m ∈ ids} ∂L/∂s_m ≡ 0`. The router can *only* learn pairwise swaps among the `K` already-selected experts — never "both selected experts helped, pull them above the unselected runner-up" or "both hurt, push them below the runner-up."
2. **Constant Routed Gain Under Load-Bias Mismatches:** Because `Σ_m (K · p_m) ≡ K`, every token receives identical routed gain `K`, even when the EMA load-balancing `bias` forces a token into an under-loaded expert whose raw logit `s_e` is lower than unselected experts.
3. **Why Previous MoE Routing Arms (`F2`, `F3`) Failed:** `F3_DeepSeek_SigmoidMoE` (`+0.00527`) replaced the top-2 softmax with normalized `sigmoid`, flattening top-1 vs. top-2 contrast while *still* sending exact zero gradient to the `10` unselected experts. `F2_SharedExpertGate` (`+0.00132`) gated the weak shared branch instead of the dominant routed branch and left router gradients starved.

### 3.2 Exact PyTorch Equations

Define the bias-free **log-odds ratio** between the selected `K`-expert set and the unselected `(E − K)`-expert complement, centered at exact `0` for uniform logits:
$$u(s, \text{ids}) = \operatorname{logsumexp}_{m \in \text{ids}}(s_m) - \operatorname{logsumexp}_{j \notin \text{ids}}(s_j) - \ln\!\frac{K}{E - K},$$
$$g = 2\,\sigma\!\big(\alpha_\ell \cdot u\big) \in (0, 2), \qquad \alpha_\ell = \operatorname{softplus}(\theta_\ell).{\text{clamp\_max}}(2.0),$$
$$\text{prob}_m = g \cdot \operatorname{softmax}(s_{\text{ids}})_m, \qquad \text{routed} = K \sum_{m=1}^K \text{prob}_m\,y_{i_m}.$$

**Exact Contrastive Gradient Theorem:** Differentiating `u` with respect to all `E` logits yields:
$$\frac{\partial u}{\partial s_m} = +p_m^{\text{local}} \quad (m \in \text{ids}), \qquad \frac{\partial u}{\partial s_j} = -q_j^{\text{rest}} \quad (j \notin \text{ids}), \qquad q_j^{\text{rest}} = \frac{e^{s_j}}{\sum_{r \notin \text{ids}} e^{s_r}}.$$

Let `δ = ⟨∂L/∂routed, routed⟩` (negative when the routed output lowers loss, positive when it raises loss). Since `∂(ln g)/∂u = α_ℓ (1 − g/2) > 0`:
- When the chosen expert set **helps** (`δ < 0`), gradient descent pulls all selected experts **up** (`+p_m`) and pushes the hardest unselected runner-up experts **down** (`−q_j^{rest}`), directly maximizing the routing margin.
- When the chosen set **hurts** (`δ > 0`) — including when load-balancing `bias` forced a mismatched expert — gradient descent immediately **dampens** `g < 1` (since `u < 0` when raw `s_e` is below the unselected runners-up!) and pushes the mismatched experts down while lifting the runner-up experts up.
- Mean logit drift is identically zero: `Σ_{e=1}^E ∂u/∂s_e = 1 − 1 = 0`.

```python
# Per routed site l in sites (8 scalars in arena, 12 in production):
#   self.odds_theta = nn.Parameter(torch.tensor(-1.2586915494))  # softplus == 0.25000000

def selection_odds(x, router, bias, odds_theta, k=2, *, reference=False):
    with torch.autocast(x.device.type, enabled=False):
        if reference:
            rows = F.pad(x.float(), (0, 0, 0, (-len(x)) % 16)).view(-1, 16, x.size(-1))
            logits = torch.bmm(rows, router.float().T.expand(len(rows), -1, -1)).reshape(
                -1, len(bias)
            )[: len(x)]
        else:
            logits = F.linear(x.float(), router.float())
        e = logits.size(-1)
        adjusted = logits.detach() + bias
        picks, rest = [], adjusted
        for _ in range(k):
            j = rest.argmax(-1, keepdim=True)
            picks.append(j)
            rest = rest.scatter(-1, j, -torch.inf)
        ids = torch.cat(picks, -1)                               # [N, K]
        margin = adjusted.gather(-1, picks[-1]).squeeze(-1) - rest.amax(-1)

        top_logits = logits.gather(-1, ids)                      # [N, K]
        p_local = top_logits.softmax(-1)                         # [N, K], exact F0 contrast
        # Use finite -1e9 mask (exp(-1e9) == 0.0 in FP32) to guarantee zero NaN in any backend autograd.
        sel_mask = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, ids, True)
        lse_top = top_logits.logsumexp(-1)                       # [N]
        lse_rest = logits.masked_fill(sel_mask, -1e9).logsumexp(-1)  # [N]
        u = lse_top - lse_rest - math.log(k / (e - k))           # [N], exact 0 at uniform logits
        alpha = F.softplus(odds_theta.float()).clamp_max(2.0)
        scale = 2.0 * torch.sigmoid(alpha * u)                   # [N], strictly in (0, 2)
        prob = p_local * scale.unsqueeze(-1)                     # [N, K], drop-in for hc_combine
        return ids, prob, margin
```

### 3.3 Variance-Preserving Initialization Proof

- At init, `router.weight ~ N(0, 0.001)`, so `logits` have std `≈ 0.001`, `|u| ≈ 0.0015`, and with `α₀ = 0.25`, `|scale − 1.0| ≈ 1.9 × 10⁻⁴` (preserving exact F0 initial variance to `0.02%`) while ensuring **every unselected expert receives full contrastive gradients from step 1** (`α₀ > 0` avoids any 1-step dead zone; if strict `≤ 1e-6` init identity is desired for a diagnostic check, setting `α = 0` at step 0 reproduces `F0` bitwise).
- `scale ∈ (0, 2)` is hard-bounded, preventing the `E/K = 6×–12×` routed norm blow-up of unnormalized full-softmax routing.

### 3.4 Exact Iso-Param, Iso-FLOP & Production Scaling Accounting

| Metric | Arena (`8` routed sites `L2–L9`) | Production (`12` routed sites `L2–L13`) |
|---|---:|---:|
| New parameters (`odds_theta`) | `+8` scalars | `+12` scalars |
| Exact compensation | **`L1 post` → `FoldedNorm(512, 8)`** | `L1 post` → `FoldedNorm(768, 12)` |
| Matrix FLOPs delta | `0` (`~200` pointwise ops/tok across 8 sites) | `0` (`~450` pointwise ops/tok across 12 sites) |
| **Net Δ stored / Δ active / Δ FLOPs / Δ KV** | **`0` / `0` / `0` / `0 B`** | **`0` / `0` / `0` / `0 B`** |

### 3.5 Causality, Cross-BOS & Compatibility Proof

- **Causality & Cross-BOS (`0.0`):** `selection_odds` operates independently per token row `n ∈ [0, N)` on `x_n` and static buffers (`bias` updates only after optimizer step). `future_max_abs == 0.0` and `cross_bos_max_abs == 0.0`.
- **KV Cache & KoraFlash:** `0 B` KV delta, `0 B` decode carry, `KoraFlash` untouched.
- **Optimizer Groups:** `odds_theta` → AdamW `nodecay` (`mult = 1`, `lr = 4e-4`, `wd = 0.0`). `router.weight` stays in AdamW `matrix`; experts stay in `NorMuon + CWD`.
- **Hardware Reality Check:**
  - *Pass 2 RX 7900 XTX:* Inspection of `hc_combine` and `hc_combine_grad` in `rocm_ops.hip` confirms the fused kernel computes `2.f * (u * a + v * b)` directly from the passed FP32 `prob` buffer without assuming `u + v == 1`. **`grouped()`, `hc_combine`, `_Flash`, `qkv`, `bridge`, `ce`, `witness`, and `_MuonPlan` stay 100% untouched — `0.0%` wall-clock overhead!**
  - *Blackwell `510M-A160M`:* `torch.compile` fuses the `[N, E]` `logsumexp` into the router epilogue — **`0.0%` wall-clock overhead**, and directly amplifies `G1` (`36 × 576 top-3`).
  - *KORA2 / `kora-rs`:* One FP32 scalar per routed site (`32–48 B`); 4 extra lines in the Vulkan/CPU top-k router shader.
- **Falsification Diagnostic:** Track trained `α_ℓ` per layer, mean/std of `scale = prob.sum(-1)`, top-`K` routing margin vs. `F0`, and correlation between `scale` and token entropy. If `α_ℓ → 0` at every site (model shuts off global odds scaling) or margin fails to grow with `ΔMix > −0.0010`, KILL.

---

## 4. `N4_DualCopyDoc` — Dual-Specialist (`2 × 32`) `CopyDoc` + Adaptive Log-Distance Recency + Sharpness Guard

### 4.1 Mechanistic Motivation

In trained `F0`, `CopyDoc` supplies `17%` of all output probability mass on average (`56%` at p90, target mass `0.96` at p90) and drives Kora's huge Code, Wiki, and Repeat-Rare advantages. Yet `v11_core.py`'s `CopyDoc` has three clear structural flaws:

1. **Single-Head Mechanism Collision:** One `1 × 64` softmax must simultaneously execute (a) **verbatim / local n-gram continuation** (strong `β₁, β₂`, Witness diagonal lock-on, sharp recency for variable names and boilerplate) and (b) **long-range semantic entity copying** (flat global distance, weak/zero `β₁, β₂`, retrieving a rare entity mentioned 500 tokens ago in a different syntactic frame where `x_t ≠ x_{j−1}`). Putting both in one softmax forced trained `β₁` down (`1.5 → 0.81`) and `β₂` down (`2.0 → 1.24`) because common-token `same = True` hits drown out semantic targets.
2. **Total Blindness to Causal Distance `t − j`:** `CopyDoc` has no RoPE, no recency bias, and no self-stutter (`j = t`) term. When an identifier repeats across three functions at `j = 20, 400, 950`, all three get identical `β₁, β₂` bonuses, splitting probability mass across stale occurrences — a problem that gets `4×–8×` worse at `4K/8K` context. Unlike `FoX/FiX` (`K4`), which failed because FlashAttention cannot accept additive score biases, `CopyDoc` *already* computes its FP32 score matrix explicitly before `Witness`.
3. **Tie-Blind Gate (`peak` vs. `ln max α`):** `CopyDoc`'s gate sees `peak = max_j score_j`, not `sharp = ln(max_j α_j)`. A single unique hit with `score = 5.0` (`sharp ≈ −0.05`) and an ambiguous 10-way tie all at `score = 5.0` (`sharp ≈ −2.30`) present the *exact same* `peak = 5.0` to the gate.

### 4.2 Exact PyTorch Equations

Split `CopyDoc` from `1 × 64` into **`2 × 32` Dual-Specialist Heads** (Head 0: Verbatim/Local; Head 1: Semantic/Global), reusing the **exact same `64`-dim `q, k, v` projections and exact same `262,144 B` `copy_kv` cache**, and merging the two normalized alignments into one normalized pointer distribution `α_mix = π₀ α₀ + π₁ α₁` so `target_mass`, `mix_nll`, `ConfidenceGuard`, and `BayesianCopyGuard B3` (with its exact 1-bit / 5-bit per-document bounds) remain **100% invariant**.

```python
# Parameters in DualCopyDoc (d = c.d):
#   self.q, self.k, self.v = Linear(d, 64, bias=False) x 3     # exact F0 (98,304 params)
#   self.qn_w = nn.Parameter(torch.ones(2, 32))                # per-head RMSNorm(32) gains (64 params = F0)
#   self.kn_w = nn.Parameter(torch.ones(2, 32))                # per-head RMSNorm(32) gains (64 params = F0)
#   self.log_scale = nn.Parameter(torch.zeros(2))              # +1 vs F0
#   self.beta1 = nn.Parameter(torch.tensor([1.5, 0.25]))       # +1 vs F0 (Head 0 verbatim, Head 1 semantic)
#   self.beta2 = nn.Parameter(torch.tensor([2.0, 0.25]))       # +1 vs F0
#   self.witness = nn.ModuleList([Witness(), Witness()])       # +2 vs F0 (init credit=[0.6,0.2], trust=[0.35,0.15])
#   self.gate = Linear(d + 65, 1, bias=True)                   # exact F0 (578 params)
#   self.confidence = nn.Parameter(torch.tensor(-0.35))        # exact F0
#   self.head_ctrl = Linear(d, 4, bias=True)                   # +2,048 weights, +4 biases; weight=0, bias=0
#     -> outputs: [head_mix_base, rec_mod_0, rec_mod_1, self_mod_0]
#   self.w_sharp = nn.Parameter(torch.zeros(2))                # +2 scalars (pointer sharpness into pre_gate)
#   self.u_cmp   = nn.Parameter(torch.zeros(3))                # +3 scalars (peak/sharp/lift diff into head mixer)
#   self.self_bias_1 = nn.Parameter(torch.tensor(0.0))         # +1 scalar (Head 1 self-stutter bias)

def rms_head(x, w):  # x: [B, T, 2, 32], w: [2, 32]
    return F.rms_norm(x.float(), (32,), eps=1e-5) * w

# 1. Per-head Q, shifted K, V (zero extra KV bytes: cache.copy_kv remains [2, 1, C, 64])
q = rms_head(self.q(h).unflatten(-1, (2, 32)), self.qn_w)      # [B, T, 2, 32]
key = rms_head(self.k(h).unflatten(-1, (2, 32)), self.kn_w)    # [B, T, 2, 32]
v = self.v(h).unflatten(-1, (2, 32))                           # [B, T, 2, 32]
# Shift key by 1 (using cache.last_key reshaped to [1, 1, 2, 32]) & store flattened [B, T, 64] identically to F0.

# 2. Causal distance features (computed over legal same-document pairs only)
# q_pos: [T] = range(start, start + T); k_pos: [S] = range(0, S)
dist = (q_pos[:, None] - k_pos[None, :]).clamp_min(0)          # [T, S]
log_dist = torch.log1p(dist.float())[None]                     # [1, T, S]
is_self = (dist == 0).float()[None]                            # [1, T, S]

ctrl = self.head_ctrl(h).float()                               # [B, T, 4]
mix_base, rec0_raw, rec1_raw, self0_raw = ctrl.unbind(-1)
rec_0 = 2.0 * torch.tanh(rec0_raw)[..., None]                  # [B, T, 1], token-adaptive log-distance slope
rec_1 = 2.0 * torch.tanh(rec1_raw)[..., None]                  # [B, T, 1]
self_0 = 2.0 * torch.tanh(self0_raw)[..., None]                # [B, T, 1], token-adaptive stutter control
self_1 = 2.0 * torch.tanh(self.self_bias_1)                    # scalar

# 3. Per-head score + Witness + attention (each head calls exact F0/Pass-2 Witness on [B, T, S]!)
scale = self.log_scale.clamp(math.log(0.125), math.log(4.0)).exp() / math.sqrt(32.0)
alphas, ctxs, peaks, sharps, extras, lifts = [], [], [], [], [], []
for m, (rec_m, self_m) in enumerate(((rec_0, self_0), (rec_1, self_1))):
    sc = tile_bmm(self, q[:, :, m], k[:, :, m].transpose(1, 2)).float() * scale[m]
    sc = sc + self.beta1[m] * same + self.beta2[m] * two + rec_m * log_dist + self_m * is_self
    sc, extra_m, lift_m = self.witness[m](sc, legal, same & (p2 != MISSING)[:, None, :], cache_m)
    att_m = masked_attention(sc, legal)
    ctx_m = tile_bmm(self, att_m, v[:, :, m]).float()          # [B, T, 32]
    peak_m = sc.masked_fill(~legal, torch.finfo(sc.dtype).min).amax(-1).masked_fill(~present, 0.0)
    sharp_m = att_m.amax(-1).clamp_min(1e-6).log().masked_fill(~present, 0.0)
    alphas.append(att_m); ctxs.append(ctx_m); peaks.append(peak_m)
    sharps.append(sharp_m); extras.append(extra_m); lifts.append(lift_m)

# 4. Head mixer & single B3-compatible normalized pointer distribution
mix_logit = (
    mix_base
    + self.u_cmp[0] * (peaks[0] - peaks[1])
    + self.u_cmp[1] * (sharps[0] - sharps[1])
    + self.u_cmp[2] * (lifts[0] - lifts[1])
)
pi0 = gate_sigmoid(self, mix_logit)                            # [B, T]
pi1 = 1.0 - pi0
alpha = pi0[..., None] * alphas[0] + pi1[..., None] * alphas[1]  # [B, T, S], exact sum == 1 on present!
ctx = torch.cat((ctxs[0], ctxs[1]), dim=-1)                    # [B, T, 64]
peak_mix = pi0 * peaks[0] + pi1 * peaks[1]                     # [B, T]
gate = (
    self.gate(torch.cat((h, ctx, peak_mix[..., None]), -1)).float().squeeze(-1)
    + pi0 * extras[0] + pi1 * extras[1]
    + self.w_sharp[0] * sharps[0] + self.w_sharp[1] * sharps[1]
)
# Pointer dropout, ConfidenceGuard (apply_confidence), mix_nll, and BayesianCopyGuard B3 are 100% unchanged!
```

### 4.3 Variance-Preserving Initialization Proof

- Replacing `1/√64` with `1/√32` on `RMSNorm(32)` queries/keys preserves exact unit variance `Var(q_m · k_m / √32) = 1.0` per head.
- `head_ctrl = 0`, `w_sharp = 0`, `u_cmp = 0`, `self_bias_1 = 0` ⇒ at init `rec_0 = rec_1 = self_0 = self_1 = 0`, `π₀ = π₁ = 0.5`, and `ctx` has exact `[B, T, 64]` variance parity with `F0`.
- `beta1 = [1.5, 0.25]`, `beta2 = [2.0, 0.25]` cleanly breaks head symmetry at step 0 without perturbing overall copy gate magnitude (`gate.bias = -2.0`).

### 4.4 Exact Iso-Param, Iso-FLOP & Production Scaling Accounting

| Component | Arena (`d = 512`, `T = 1024`) | Production (`510M-A160M`, `d = 768`, `T = 4096`) |
|---|---:|---:|
| `q, k, v` projections + `qn, kn` + `gate` + `confidence` | `99,011` (`Δ = 0`) | `148,419` (`Δ = 0`) |
| `q @ k^T` and `att @ v` BMMs (`2 × 32 × T × 2` vs `1 × 64 × T × 2`) | `131,072` MACs (`Δ = 0`) | `524,288` MACs (`Δ = 0`) |
| `head_ctrl` weights (`4 × d`) | `+2,048` params / `+4,096` FLOPs | `+3,072` params / `+6,144` FLOPs |
| Exact matrix compensation | **`L9` shared FFN `−2` units** (`1056 → 1054`: `−2,048` params / `−4,096` FLOPs) | `L13` shared FFN `−2` units (`−3,072` params / `−6,144` FLOPs) |
| Extra scalars (`4` ctrl bias + `1` scale + `2` β + `2` witness + `2` w_sharp + `3` u_cmp + `1` self_1) | `+15` scalars (`0` MACs) | `+15` scalars (`0` MACs) |
| Exact scalar compensation | **`L10 post` → `FoldedNorm(512, 15)`** | `L10 post` → `FoldedNorm(768, 15)` |
| **Net Δ stored / Δ active / Δ FLOPs / Δ KV** | **`0` / `0` / `0` / `0 B` KV** (`+4,096 B` alignment carry) | **`0` / `0` / `0` / `0 B` KV** (`+16 KiB` alignment carry) |

### 4.5 Causality, Cross-BOS & Compatibility Proof

- **Causality & Cross-BOS (`0.0`):** `legal` masks out all `k > q`, all cross-document positions, all `BOS`, and all `MISSING` history. Because `dist = (q_pos − k_pos).clamp_min(0)` is only evaluated on `legal` pairs (where `q_pos − k_pos == rel_q − rel_k` identically inside one document), distance terms are 100% invariant to preceding documents. Both `Witness` modules shift only their own pre-Witness raw row along `legal & confirmed`, resetting on `BOS`. `head_ctrl(h)` is strictly token-local. Thus `future_max_abs == 0.0` and `cross_bos_max_abs == 0.0`.
- **BayesianCopyGuard B3 & KoraFlash:** `alpha = π₀ α₀ + π₁ α₁` is a single causal normalized distribution (`Σ_s α_s = 1` whenever `present`), so `BayesianCopyGuard B3` preserves its exact `0.91254`-bit / `5`-bit per-document regret bounds unchanged. For `KoraFlash` transactional rollback, `cache.last_alignment` stores `[1, 2, C]` instead of `[1, 1, C]` (`+4 KiB` at 1K, `+16 KiB` at 4K) and commits/truncates identically.
- **Optimizer Groups:** `head_ctrl.weight` → AdamW `matrix` (`lr = 4e-4`, `wd = 0.03`); `qn_w`, `kn_w`, `log_scale`, `beta1`, `beta2`, `witness.*`, `head_ctrl.bias`, `w_sharp`, `u_cmp`, `self_bias_1` → AdamW `nodecay` (`mult = 1`, `wd = 0.0`).
- **Hardware Reality Check:**
  - *Pass 2 RX 7900 XTX:* Both `self.witness[0]` and `self.witness[1]` invoke the exact existing Pass 2 HIP `witness` kernel on `[B, T, T]` (`0` HIP kernel changes!). All 12 trunk layers are untouched. Total overhead: `~0.6 ms/step` (`−0.3%`).
  - *Blackwell `510M-A160M`:* Exact same `q/k/v` and BMM FLOPs; at 4K/8K, tiled CopyDoc tiles each `d_k = 32` head identically to `1 × 64` with `0` extra KV bytes. Estimated overhead: `≈ −0.2%`.
- **Falsification Diagnostic:** Inspect trained `(β₁, β₂, mean rec_m, mean self_m, mean π₀)` for Head 0 vs. Head 1, plus Code / Wiki / Repeat-Rare BPB and head-entropy gap. If Head 0 and Head 1 converge to identical `(β, rec)` and `π₀` stays flat at `0.5` with `ΔMix > −0.0010`, dual-head specialization failed — KILL.

---

## 5. `N5_SemModMOLS` — Match-Aware Bilinear `SharedSemBank` + Per-Reader `GF(2^k)` MOLS-2

### 5.1 Mechanistic Motivation

`SharedSemBank` (`v11_semantic.py`) allocates `1.86M` active parameters in the arena (`~12M` in `510M-A160M`), and Wave 1 proved that even a tiny `0.5`-scaled `i ⊕ j` Latin-square bonus cut Mix BPB by `−0.00259`. Yet the `256 MiB F0` probe and source code reveal **four compounding bottlenecks**:

1. **Match-Blind Single-Scalar Gate:** `raw.softmax(-1)` discards the absolute match strength `max raw`, joint `RMSNorm(256)` couples all 4 heads' norms, and `self.gate(cat(z, read))` outputs **one scalar** for all `4 heads × 64 channels`. When 1 head retrieves a crisp fact and 3 heads retrieve noise, the gate must shut down all 4 heads (`L3 = 0.0052`, `L6 = 0.114`).
2. **Static Additive Values (`0`th-Order Readout):** Each slot `(h, i, j)` injects a fixed vector `W_out,h v[h, i, j]` regardless of the token's nuanced context `z`. Adding a rank-64 context modulation `mod_b(mod_a(z))` turns every one of the `16,384` slots into a **64-channel conditionally gated memory feature** (allowing one slot to encode multiple sub-attributes selected dynamically by `z`).
3. **Under-Scaled `LatinXOR` Bonus:** `left + right` scales with `τ ∈ [2, 32]` (std `~2.83`), while `bonus` is hardcoded to `0.5 * d` without `τ` (std `~0.125`, drowned out up to `16×`).
4. **Single Shared Latin Square Across All Depths:** All three readers share one `bank.u` along `c₁(i, j) = i ⊕ j`. In the Galois field `GF(2^k)` (`N = 64 = 2⁶`, primitive polynomial `x⁶ + x + 1 = 0x43`; production `N = 128 = 2⁷`, `x⁷ + x + 1 = 0x83`), the map `c₂(i, j) = i ⊕ (x · j)` is a **provably Mutually Orthogonal Latin Square (MOLS)** to `c₁(i, j) = i ⊕ j`: `(c₁(i, j), c₂(i, j))` forms an exact bijection onto `{0..N−1}²` (`4,096/4,096` unique pairs for `N = 64`, `16,384/16,384` for `N = 128`), forming an orthogonal array `OA(N², 4, N, 2)` where any two distinct slots share at most one of `{i, j, c₁, c₂}`. Giving each reader its own compact `u2 ∈ ℝ^{4 × N × 8}` lets `L6`, `L9`, and `L11` specialize their non-additive slot routing across depths while achieving an exact `1:1` param-to-MAC ratio.

### 5.2 Exact PyTorch Equations

```python
# SharedSemBank is UNCHANGED (k1, k2, values, u).
# Each Semantic reader (3 readers: L3/L6/L9, or L6/L9/L11 when stacked with G4) adds:
#   self.u2      = nn.Parameter(torch.randn(h, n, 8) / math.sqrt(8.0))  # 2,048 params/reader
#   self.eta1    = nn.Parameter(torch.zeros(h))                         # 4 scalars/reader
#   self.eta2    = nn.Parameter(torch.zeros(h))                         # 4 scalars/reader
#   self.w_match = nn.Parameter(torch.zeros(h))                         # 4 scalars/reader
#   self.w_sharp = nn.Parameter(torch.zeros(h))                         # 4 scalars/reader
#   self.mod_a   = Linear(c.d, 64, bias=False)                          # 32,768 params/reader, N(0, 0.02)
#   self.mod_b   = Linear(64, h * v, bias=False)                        # 16,384 params/reader, ZEROS!

# 1. Scores (disjoint query slice for u2; keeps exact _KeyProduct tiling on Pass 2)
def scores(self, z, bank):
    c = self.c
    q = self.query(z).reshape(-1, c.sem_heads, 2, c.sem_key).transpose(0, 1)
    a, b = F.normalize(q, dim=-1, eps=1e-8).unbind(2)
    tau = self.log_tau.clamp(math.log(2.0), math.log(32.0)).exp()[:, None, None]
    left = tile_bmm(self, a, F.normalize(bank.k1, dim=-1).mT) * tau
    right = tile_bmm(self, b, F.normalize(bank.k2, dim=-1).mT) * tau
    def cos(x, u):
        return tile_bmm(self, F.normalize(x, dim=-1), F.normalize(u, dim=-1).mT)
    d1 = cos(torch.cat((a[..., :8], b[..., :8]), -1), bank.u)
    d2 = cos(torch.cat((a[..., 8:12], b[..., 8:12]), -1), self.u2)
    return left, right, d1 - d1.mean(-1, keepdim=True), d2 - d2.mean(-1, keepdim=True), tau, a

# 2. GF(2^k) MOLS-2 + tau-proportional Latin bonus
def bonus(self, d1, d2, i, j, tau):
    n = self.c.sem_side
    poly = 0x43 if n == 64 else 0x83                          # x^6+x+1 (GF64) / x^7+x+1 (GF128)
    j_mul2 = ((j << 1) ^ torch.where((j & (n >> 1)) != 0, poly, 0)) & (n - 1)
    # softplus(ln(e - 1)) == softplus(0.541324854612918) == 1.0 -> at eta1=0, tau=8.0: lam1 == 0.500000 EXACT
    lam1 = (tau / 16.0) * F.softplus(self.eta1.view(-1, 1, 1) + 0.541324854612918)
    lam2 = (tau / 16.0) * torch.tanh(self.eta2.view(-1, 1, 1))  # exact 0.0 at eta2=0
    return lam1 * d1.gather(-1, i ^ j) + lam2 * d2.gather(-1, i ^ j_mul2)

# 3. Select returns exact F0 (ids, prob) PLUS scale-invariant match confidence & sharpness
#   raw = left.gather(-1, i) + right.gather(-1, j) + self.bonus(d1, d2, i, j, tau)
#   prob = raw.softmax(-1)
#   match_q = raw.amax(-1) / tau.squeeze(-1)                  # [H, B*T], scale-invariant peak match
#   sharp_q = prob.amax(-1).clamp_min(1e-6).log()             # [H, B*T], log(max prob) in [-ln 4, 0]

# 4. Forward: Match-Aware Bilinear Channel-Gated Readout
z, idx, prob, query, match_q, sharp_q = self.route(h, bank, replay, layer)
v = bank.values(idx + self.offset)                            # [B, T, 4, 4, 64]
read = self.read((v * prob[..., None]).sum(-2).flatten(-2))   # [B, T, 256]
if dynamic is not None:
    read = read + dynamic(z, query, ids, cache)
g_base = self.gate(torch.cat((z, read), -1)).float()          # [B, T, 1], exact F0
head_bias = (self.w_match * match_q + self.w_sharp * sharp_q).unsqueeze(-1)     # [B, T, 4, 1]
chan_mod = self.mod_b(self.mod_a(z)).float().unflatten(-1, (self.c.sem_heads, self.c.sem_value))  # [B, T, 4, 64]
gate = gate_sigmoid(self, g_base.unsqueeze(-1) + head_bias + chan_mod).flatten(-2)  # [B, T, 256]
return h + self.out(read * gate.to(read.dtype))
```

### 5.3 Neutral Initialization Proof

At step 0:
- `eta1 = 0`, `tau = 8.0` ⇒ `lam1 = (8 / 16) · softplus(ln(e − 1)) = 0.500000` exact.
- `eta2 = 0` ⇒ `lam2 = 0.0` exact ⇒ shortlist and top-4 selection match `F0` bitwise.
- `w_match = 0`, `w_sharp = 0`, `mod_b = 0` ⇒ `head_bias = 0`, `chan_mod = 0` ⇒ `gate` is constant across all `256` channels and equals `sigmoid(g_base)`. By linearity of `self.out`, `out(read * gate_scalar) == gate_scalar * out(read)` bitwise (to `≤ 1e-6` FP32 rounding).
- Step-1 gradients: `mod_b` gets full step-1 gradient via nonzero `mod_a(z)` (activating `mod_a` on step 2); `eta2` gets full step-1 gradient via nonzero `d2` (activating `u2` on step 2); `eta1`, `w_match`, `w_sharp` get full step-1 gradients immediately.

### 5.4 Exact Iso-Param, Iso-FLOP & Production Scaling Accounting

| Component (across 3 readers) | Arena (`d = 512`, `h = 4`, `n = 64`, `v = 64`) | Production (`d = 768`, `h = 4`, `n = 128`, `v = 128`) |
|---|---:|---:|
| `mod_a` (`3 × 64 × d`) | `+98,304` params / `+98,304` MACs | `+147,456` params / `+147,456` MACs |
| `mod_b` (`3 × (h·v) × 64`) | `+49,152` params / `+49,152` MACs | `+98,304` params / `+98,304` MACs |
| Per-reader `u2` (`3 × h × n × 8`) | `+6,144` params / `+6,144` MACs | `+12,288` params / `+12,288` MACs |
| Total matrix overhead | `+153,600` params / `+307,200` FLOPs | `+258,048` params / `+516,096` FLOPs |
| Exact matrix compensation | **`L2–L7` shared `−24` each (`1152 → 1128`, `144` u) + `L8 −6` (`1104 → 1098`)** = `−150 × 1,024 = −153,600` | `L2–L13` shared `−14` each (`1440 → 1426`) = `−168 × 1,536 = −258,048` |
| Scalar overhead (`3 × 16`) | `+48` scalars (`0` MACs) | `+48` scalars (`0` MACs) |
| Exact scalar compensation | **`L1 post` → `FoldedNorm(512, 48)`** | `L1 post` → `FoldedNorm(768, 48)` |
| **Net Δ stored / Δ active / Δ FLOPs / Δ KV** | **`0` / `0` / `0` / `0 B`** | **`0` / `0` / `0` / `0 B`** |

### 5.5 Causality, Cross-BOS & Compatibility Proof

- **Causality & Cross-BOS (`0.0`):** Every operation (`scores`, `bonus`, `select`, `mod_a/mod_b`, `head_bias`) is strictly token-local at position `t`, reading static `bank` and reader parameters only. Load bias commits only after optimizer steps via `commit_readers`. `PrefixRouting` near-tie replay automatically runs the updated `bonus` inside `features(..., addresses_only=True)`. `future_max_abs == 0.0` and `cross_bos_max_abs == 0.0`.
- **KV Cache & KoraFlash:** `0 B` KV delta, `0 B` decode carry. `KoraFlash` checkpoints are captured *before* semantic reads and are completely unaffected.
- **Optimizer Groups:** `mod_a.weight`, `mod_b.weight` → AdamW `matrix` (`lr = 4e-4`, `wd = 0.03`, matching `query`, `out`, `gate`); `u2` → AdamW `keys` (`mult = 2`, `lr = 8e-4`, `wd = 0.0`, matching `bank.u`); `eta1`, `eta2`, `w_match`, `w_sharp` → AdamW `sem_ctrl` (`mult = 10`, `lr = 4e-3`, `wd = 0.0`). `Sinkhorn` and `NorMuon` plans remain untouched.
- **Hardware Reality Check:**
  - *Pass 2 RX 7900 XTX:* `_stable_scores` adds one `_KeyProduct.apply(pair2, F.normalize(self.u2, dim=-1), self._key_tile)` line (`64`-aligned `u2` tile); `mod_a`/`mod_b` are two tiny 64-aligned BF16 GEMMs run on only 3 layers (`~0.1 ms` total, offset by trimming 150 shared FFN units). **All trunk HIP kernels (`qkv`, `_Flash`, `grouped`, `hc`, `bridge`, `interlayer`, `ce`, `witness`) stay 100% intact.** Net impact: `≈ −0.2%`.
  - *Blackwell `510M-A160M`:* `≈ 0.0%`.
- **Falsification Diagnostic:** Log per-reader per-head gate means/stds (`4` values per reader, plus channel std across the `64` dims), trained `lam1` and `lam2` magnitudes, and `w_match`, `w_sharp`. If `L3` (or `L11` with `G4`) remains shut (`max_h gate_h < 0.02`), `|lam2| < 0.05`, and channel std `< 0.02` with `ΔMix > −0.0010`, KILL.

---

## 6. Stacking Geometry: `N_Stack` (`N1–N5`) & `GN_GrandStack` (`G5 + N1–N5`)

All five `N`-challengers are mutually orthogonal and orthogonal to `G1–G4`, and their exact compensations compose cleanly with zero overlap:

| Layer | `F0` Shared Width | `N_Stack` (`N1–N5`) | `GN_GrandStack` (`G5 + N1–N5`) | `FoldedNorm` (`N_Stack` / `GN_GrandStack`) |
|---|---:|---:|---:|---|
| `L0` (dense) | `2304` | `2304` | `2304` | `L0 post`: `55` (`N1`) / `55` (`N1`) |
| `L1` (dense) | `2304` | `2304` | `2304` | `L1 post`: `56` (`8 N3 + 48 N5`) / `56` (`8 N3 + 48 N5`) |
| `L2–L7` (MoE) | `1152` | `1128` (`−24 N5`) | `1128` (`−24 N5`) | `0` |
| `L8` (MoE) | `1104` | `1078` (`−20 N1 − 6 N5`) | `1078` (`−20 N1 − 6 N5`) | `0` |
| `L9` (MoE) | `1056` | `1054` (`−2 N4`) | `1030` (`−24 G1 − 2 N4`) | `0` |
| `L10` (dense) | `2256` | `2256` | `2256` | `L10 post`: `15` (`N4`) / `19` (`4 G3 + 15 N4`) |
| `L11` (dense) | `2256` | `2256` | `2256` | `L11 post`: `0` / `48` (`G2`) |

**Exact Verified Census (`N_Stack` and `GN_GrandStack`):**
- Stored parameters: **`103,823,888`** (`Δ = 0`)
- Active parameters: **`56,637,968`** (`Δ = 0`)
- Matrix FLOPs/token: **`119,826,562`** (`119,924,866` with Canon, `Δ = 0`)
- Main + CopyDoc KV (1K BF16): **`12,582,912 B` + `262,144 B`** (`Δ = 0 B`; decode carry `+4,096 B` in `N_Stack`, `+7,168 B` in `GN_GrandStack`)
- Every `FoldedNorm` sits strictly on a dense layer (`L0, L1, L10, L11`) where `post` feeds only `canon[1]` (even under `N1_CrossBus`), and every folded count is `≤ 56` out of `512`.

### Recommended Screening Order (64 MiB Pass 2 Arena, Zero Kernel Rewrites First)

1. **Stage 0 CPU Audit (0% GPU):** Verify exact census (`103,823,888 / 56,637,968 / 119,826,562`), neutral init (`≤ 1e-6` for `N1`, `N5`; variance-preserving loss match for `N2`, `N3`, `N4`), strict `0.0 / 0.0 / 0.0` leakage (future, cross-BOS, mid-doc col-0), `Sinkhorn` ownership (`emb.weight`, `memory.tables.{0,1}.weight`), and non-zero step-1/step-2 gradients on all new parameters.
2. **Stage 1 64 MiB Screen (all 5 run natively on Pass 2 at `~52K tok/s` with `0` HIP kernel edits!):**
   - Run `N2_SkipHashEngram`, `N3_OddsRoute`, `N1_CrossBus`, `N4_DualCopyDoc`, `N5_SemModMOLS` sequentially (~`5.5 min` each, ~`28 min` total), scored against the `F0` + `F0r` noise floor under the exact Stage 1 gate (`ΔMix ≤ −0.0020`, bootstrap CI `< 0`, no domain regression `> +0.0030`).
   - Immediate high-synergy pair tests: `G1 + N3_OddsRoute` (tests whether contrastive global-odds gradients unlock fine-grained `18 × 384 top-3` at small token budgets) and `G4 + N5_SemModMOLS` (tests bilinear MOLS-2 at `(6, 9, 11)`).
   - Build `GN_GrandStack` strictly from individually passing arms only.

---

## 7. Ideas Considered & Self-Killed

Every candidate below was derived, checked against the `256 MiB F0` probe, costed for Pass 2 & Blackwell hardware, and rejected before promotion.

| ID | Candidate Mechanism | Why Rejected (Self-Kill Reason) |
|---|---|---|
| `S1` | **`PairBiReLU2`** — Self-sharing paired bilinear `ReLU²` (`a_{2k} = ReLU(u)²`, `a_{2k+1} = ReLU(v)(cos θ·ReLU(v) + √3 sin θ·u)`, exact variance `1.5`, full `1.5×` width, `0` extra params) | Mathematically sound and resolves `K12`'s width penalty, **but** Pass 2 `moe_up`/`moe_ddown` HIP WMMA kernels fuse `relu²` directly into the register epilogue. Covering routed experts loses `grouped()` (`−7%`) without a custom HIP rewrite, while Dense+Shared-only covers just `66%` of active FFN MACs. Strongest reserve candidate for a Blackwell-first (`torch.compile`) follow-up wave, not promoted over zero-HIP-rewrite `N1–N5`. |
| `S2` | **`ProjDepthOrth`** — In-trunk Gram-Schmidt projective orthogonalization `h ← h − Σ_j γ_{l,j} (⟨h, c_j⟩/d) c_j` across `L1–L11` | Directly inspired by `DepthRoute` shutting off at `L10–L11`, but heavily overlaps Opus's `G3_DepthBackout` at the linear LM readout; inside `L1–L9`, `W_Q/W_K/W_V/W_up` can already project out unwanted checkpoint directions linearly. Unlikely to clear `−0.0020` on top of `G3`. |
| `S3` | **`OrthMHC2`** — Replace doubly-stochastic `mHC2` mixer `M(p)` with `SO(2)` Givens rotation `R(θ)` (exact spectral norm `1`, condition number `1`) | Breaks the custom Pass 2 `hc_start2` / `hc_middle2` / `hc_combine` HIP kernels (major throughput loss without rewriting 6 HIP kernels), and because `F0`'s trained `mHC2` intentionally keeps `x⁰` and `x¹` isolated (`p ≈ 1.0`, `w₁ ≈ 0.002`), rotating `x⁰` into `x¹` risks re-polluting Bus 1 with MoE outputs. `N1_CrossBus` captures cross-stream interaction cleanly without polluting Bus 1 or touching `hc` kernels. |
| `S4` | **`AdaptiveRoPE` (`SemanticClock`)** — Data-dependent causal phase advance `φ_{t,g} = Σ_{s ≤ t} δ_{s,g}` rotated into `Q, K` before `_Flash` | Avoids `K4`'s AOTriton bias block and BF16 collapse, **but** strict `0.0` cross-BOS isolation forbids floating-point prefix subtraction `cs[t] − cs[cut]` (mantissa leakage from prior documents fails `cross_bos_max_abs == 0.0`), while exact masked `cumsum` costs `O(T²)` memory (`> 3.5 GiB` at 4K), and backward through `cumsum` introduces `O(T)` gradient variance growth. |
| `S5` | **`GateCanon` / `BilinearCanon`** — Token-gated or Hadamard multiplicative `4`-tap `CanonConv` (`x_t ⊙ (w₁ ⊙ x_{t−1})`) | Wave 2 `A1_CanonConv` was already nearly neutral (`−0.00046`), `C1_CanonFast` + `G2_NoPEKeyShift` already test local-lag learning and previous-token induction, and altering `CanonConv` disables the fused Pass 2 `canon_window` HIP kernel (`−1%` to `−2%`). |
| `S6` | **`MultiAnchorV`** — Route attention values from all `DepthRoute` anchor layers `(V₀, V₃, V₆, V₉)` instead of `V₀` only | `V₀` mix weights barely moved in trained `F0` (`0.11–0.21` from `0.119`), `DepthRoute` already delivers `(c₀, c₃, c₆, c₉)` into `h` immediately before `W_V`, and multi-anchor blending breaks Pass 2's fused `_QKVPost` lerp for an expected `< −0.0010` gain. |
| `S7` | **`AsymLMBridge`** — Residual linear adapter `h_lm = h + W_asym h` (`512 × 512`) before the tied LM head to break `e_u^T e_v` transition symmetry | Costs `262,144` params (`−256` shared FFN units), alters `KoraFlash`'s frozen tied-head contract, and is largely redundant at `12L` with `L11`'s `2256`-wide FFN plus `8.39M`-param bigram/trigram `Static Engram`. |
| `S8` | **`RouterMarkov`** — Learned `E × E` cross-layer routing transition `logits_l += M_l · p_{l−1}` (`L3–L9`) | Strictly dominated by `N1_CrossBus`: giving the MoE router direct access to the `512`-dim `x⁰` accumulator stream provides far richer preceding-MoE context than a `12`-dim routing probability vector. |
| `S9` | **Per-Head `QK-Norm` Gains & Per-Head Attention Temperature** | Adjacent to killed `K10`; trained shared `q·k` gain products (`0.84–1.73`) are not drift-limited, `W_Q,h` can already steer RoPE-vs-NoPE energy per head before `RMSNorm(64)`, and `qkv_post` in `rocm_ops.hip` hard-codes shared `wq[64], wk[64]`. Expected gain `< −0.0010`. |
