# Kora v2.6 / v3: Five Architecture Ideas on Top of the v2.5 Champion (P1–P5)

**Baseline:** Kora v2.5 champion `CUSTOM:c1+h2+h3+h5+n2+n4+g3`: `103,823,888` stored and `56,637,968` active parameters, `119,826,562` matrix FLOPs/token (`119,924,866` with Canon), `12,582,912 B` main KV plus `262,144 B` CopyDoc KV at `T = 1024`. At 256 MiB it scores Mix `0.99129`, against F0 `0.99680` (Δ `−0.00551`, 95% CI `[−0.00651, −0.00452]`). Domains: en `1.23192`, cosmo `0.85110`, code `0.72639`, wiki `1.46054`, rare `0.70370`.

**How this was produced:** CPU only, with `0` GPU and `0` cloud compute. The probes were read-only and ran on the arena token cache (`65.8M` training tokens across en/cosmo/code, plus the four validation domains). The only checkpoint available on this machine is the frozen 256 MiB F0 (`Kora v2 Freeze`); the champion's weights were not. Every model probe below therefore uses F0. Champion facts come from its results file. All numbers are reproducible from the methods in Appendix A.

**Bottom line.** Of the 30-odd mechanisms examined, five survive:

- **P1_KappaGapEngram.** Equivalence-class and gap-3 hash heads for N2. Zero cost. The strongest evidence of the five.
- **P2_CopyBridge.** Sends CopyDoc's retrieved context into the LM head. It also wakes a value channel that is starved today: participation ratio `2.3` of `64`.
- **P3_EngramRelay.** Moves the dead L10 Engram site to mid-depth. Zero cost.
- **P4_CanonMatch.** Equivalence-class match predicates inside DualCopyDoc. Four scalars.
- **P5_PtrBackout.** Gives the pointer its own G3 readout. Five scalars.

Example directions 4 (MoE router refinements) and 5 (attention / Canon / mHC2) produced no survivor; each candidate in them maps onto a measured kill or a hard kernel constraint (Section 10). One router idea is parked as reserve **R1** because it would revive the self-killed `S8`. All five P-arms stack with exact `0 / 0 / 0 / 0 B` deltas, keep `KoraFlash`'s tap and tied-head contracts, and need no change to any `rocm_ops.hip` kernel signature.

---

## 0. Summary Table

Conviction is H (high), M (medium) or L (low). Priors are expected ΔMix at 64 MiB against a fresh v2.5 run; negative is better.

| Rank | ID | Mechanism | Strongest evidence | Δ stored / active / FLOPs / KV after compensation | Compensation | Prior ΔMix @64 MiB | RX 7900 XTX Pass 2 | Blackwell 510M-A160M | Conviction |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `P1_KappaGapEngram` | Two N2 hash heads key on canonical token classes `κ` (case-, space- and NFKC-folded). The duplicated skip-2 head becomes a gap-3 head `(t−3, t)` | The 8-head n-gram proxy beats the v2.5 head set in every domain (−0.068…−0.086 bit/token in-domain, −0.186 wiki). `κ` merges 16,384 tokens into 11,742 classes, and 72.7% of training tokens fall in multi-member classes | `0 / 0 / 0 / 0` | none (same tables, same hashes per token) | `−0.0010 … −0.0025` | ≈ 0% | ≈ 0% | **H** |
| 2 | `P2_CopyBridge` | `h_lm ← h_lm + W_b · ctx`: DualCopyDoc's 64-d retrieved value vector enters the LM head (pointer-generator fusion). `W_b ∈ R^{512×64}`, zero-init | F0's pointer value channel is starved: `ctx` participation ratio `2.3/64`, top direction `65.6%`, because `W_v` only feeds a scalar gate. On exact-repeat tokens the base LM is `0.43` bit/token worse than the mixture (`1.408` vs `0.979`) | `0 / 0 / 0 / 0` | `−32` shared units at L7 (`1152 → 1120`) | `−0.0005 … −0.0020` | −0.3% … −0.8% | −0.2% … −0.5% | **M** |
| 3 | `P3_EngramRelay` | Static sites `(1, 10) → (1, 5)`. The second injection moves from where it is dead to where memory has washed out | Ablating L10 in F0 costs `+0.00003` Mix; ablating L1 costs `+0.01408`. Linear readability of the Engram vector (R²) falls from `0.233` at c3 to `0.067` at c6 and `0.031` at c11. The trigram half goes `0.115 → 0.015 → 0.000` | `0 / 0 / 0 / 0` | none (modules are moved) | `0 … −0.0012` | 0% | 0% | **M** |
| 4 | `P4_CanonMatch` | DualCopyDoc score `+= β3·same_κ + β4·two_κ`: canonical-class match predicates, exact-match terms unchanged, zero-init | Canonical-only repeats are `1.02%` of tokens. There the frozen pointer already has mass `0.528` but weight only `λ = 0.192` (`0.431` on exact repeats), at `1.733` vs `0.979` bit/token. Upper bound `≈ −0.0021` Mix, `≈ −0.0034` Wiki | `0 / 0 / 0 / 0` | `4` FoldedNorm folds at L11 post | `−0.0003 … −0.0010` | −0.3% … −0.6% | ≈ −0.1% (two predicate terms per tile) | **M** |
| 5 | `P5_PtrBackout` | The pointer gets its own G3 readout: `h_ptr = Final(β_p x0 + (1−β_p) x1 − ρ Σ_j μ_j c_j)`, signed over `c0, c3, c6, c9`. The LM head keeps G3 | G3's optimum depends on the consumer: base-objective λ `(0.013, −0.015, 0.057)` vs mixture-objective `(0.031, −0.014, −0.008)`. The champion applies the LM-optimal backout to the pointer as well. The frozen F0 probe is null (`−0.00001`) because F0 has no G3 | `0 / 0 / 0 / 0` | `5` FoldedNorm folds at L11 post | `0 … −0.0008` | −0.1% … −0.2% | ≈ −0.1% | **L–M** |
| R1 | `R1_RouteRelay` (reserve) | Previous layer's top-2 decision as a sparse 12×12 prior on the next router | Token-conditional cross-layer routing CMI `0.35–0.47` bits; routers read the MoE-free bus | `0 / 0 / 0 / 0` (`−63` Engram rows) | Engram rows | `0 … −0.0008` | ≈ 0% | ≈ 0% | revives `S8` (sign-off required) |

The full stack P1–P5 nets exactly to `103,823,888 / 56,637,968 / 119,826,562 / 12,845,056 B` (Section 8). The stacked prior at 256 MiB is `−0.002 … −0.005` Mix and `−0.006 … −0.015` Wiki.

---

## 1. What the Champion and the CPU Probes Say

### 1.1 Champion telemetry (256 MiB)

- **G3:** `λ = (0.05536, 0.02610, 0.09762)` on `(c3, c6, c9)`. At 64 MiB the same arm learned only `(0.002, 0.008, 0.003)`, so the readout keeps wanting more backout as training lengthens.
- **DualCopyDoc:**
  - Specialisation: `β1 = (1.3809, 0.0989)`, `β2 = (1.4326, −0.0299)`. Head group 0 is the exact n-gram matcher; head group 1 is broad and semantic.
  - Other controls: `u_cmp = (0.2477, 0.1285, 0.0136)`, `w_sharp = (−0.0109, −0.0090)`.
  - Train-time telemetry, main/anchor/gate/hit: `3.293 / 3.567 / 0.196 / 0.552`.
- **DepthRoute identity logits** rise with depth: L1 `1.48` … L9 `3.20`, L10 `4.29`, L11 `5.44` (H5 init `2.2`). The last two layers have effectively stopped reading anchors.
- **MoE:**
  - Health: `0` dead experts, top-prob `0.64–0.76`, margin `0.19–0.43`, churn `0.249`. Per-expert counts at every site sit within ±0.3% of the mean.
  - Shared/routed output RMS: L2 `52/89`, L4 `54/107`, L7 `29/78`, L9 `36/85`.
- **Canon:** lag energy mean `0.13274`, max `0.31762` (F0: `0.00278`).

### 1.2 Where the loss actually is

F0's mixture loss on the 96 captured windows was split by copy category. The categories are:

- **E:** the pair `(current, next)` already occurred earlier in the document.
- **CM:** a repeat only after mapping the current token to its class `κ`.
- **CT:** a repeat only after mapping the next token to its class.
- **CB:** a repeat only after mapping both.
- **N:** none of the above.

| Category | en+cosmo+code share | Mix bit/tok | Base bit/tok | Pointer mass on target | Effective copy weight `λ` | Share of loss | Wiki share | Wiki Mix bit/tok | Wiki `λ` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E (exact repeat) | 26.02% | 0.979 | 1.408 | 0.729 | 0.431 | 6.89% | 29.25% | 1.602 | 0.452 |
| CM (canonical match only) | 1.02% (n=552) | 1.733 | 2.126 | 0.528 | 0.192 | 0.48% | 0.60% (n=139) | 3.709 | 0.222 |
| CT (canonical target only) | 0.18% | 4.970 | 4.846 | 0.040 | 0.184 | 0.24% | 0.14% | 6.777 | 0.314 |
| CB (both canonical) | 0.13% | 4.039 | 4.109 | 0.071 | 0.148 | 0.14% | 0.01% | 1.898 | 0.098 |
| N (no repeat) | 72.65% | 4.692 | 4.745 | 0.074 | 0.072 | 92.25% | 70.00% | 6.834 | 0.153 |

Over every validation document (first 1024 tokens), the exact-repeat share is en `17.1%`, cosmo `12.5%`, code `41.6%`, wiki `28.7%`. The canonical-match-only addition is `+0.85%`, `+0.71%`, `+1.51%` and `+0.60%` respectively.

Three conclusions shape the slate:

1. **92% of the loss sits on non-repeat tokens**, where only the trunk and Engram can help. That is why the two Engram ideas, P1 and P3, rank high.
2. **On exact repeats the base LM is 0.43 bit/token behind the mixture.** The LM head never sees what the pointer retrieved. This motivates P2.
3. **On canonical-only repeats the pointer already finds the source** (mass `0.528`) but is not trusted (`λ = 0.192`). No exact predicate fires there. This motivates P4.

### 1.3 Engram

- **Site ablation (F0, all 96 windows):**
  - Removing L1 costs Mix `+0.01408`, Wiki `+0.01715`, Code `+0.01161`.
  - Removing L10 costs Mix `+0.00003`, Wiki `−0.00012`, Code `+0.00010`. **The late site is dead.**
- **Decay along depth:** test R² of a ridge read-out of the 128-d `mem(t)` from each depth.

  | Read-out source | c0 | c3 | c6 | c9 | c10 | c11 |
  |---|---:|---:|---:|---:|---:|---:|
  | full 128-d | −0.009 | 0.233 | 0.067 | 0.038 | 0.032 | 0.031 |
  | bigram-table half | −0.004 | 0.337 | 0.114 | 0.070 | — | 0.059 |
  | trigram-table half | −0.015 | 0.115 | 0.015 | 0.002 | — | 0.000 |

  The injected memory is readable right after L1 and gone by L6. The trigram half disappears fastest.
- **The gate is not the bottleneck.** The request's premise that injection is unconditional is not literally true: v2.5 has a learned scalar gate `σ(w·[h, mem] + b)` initialised at bias `−2`. In F0, however, the L1 gate is saturated at `0.9999`, so in practice it behaves unconditionally. Wave 4's `C3_ContextEngram` lost `+0.00260`. Gating has no room to work with.

### 1.4 Readout and pointer: frozen probes and their traps

| Frozen-F0 probe (fit on even windows, test on odd windows) | Fit domains | Test ΔMix | Test ΔWiki |
|---|---|---:|---:|
| G3 scalars, base-NLL objective | all 4 | **+0.00126** (test base NLL improves) | −0.0073 (base) |
| G3 scalars, mixture objective | all 4 | −0.00020 | −0.00084 |
| G3 scalars, mixture objective | en/cosmo/code | −0.00017 | −0.00042 |
| CopyBridge `W_c` 512×64, ridge 3e-2 | all 4 | +0.0018 | **−0.0181** |
| CopyBridge `W_c` 512×64, ridge 3e-2 | en/cosmo/code | +0.0003 | +0.0001 |
| Engram readout tap 512×128, ridge 3e-2 | en/cosmo/code | +0.0007 | +0.0006 |
| Per-channel / token-adaptive backout | all 4 | +0.0117 / +0.0067 | −0.0182 / −0.0029 |
| Agreement feature in copy gate (`log p_LM(ŷ_ptr) − peak`) | all 4 | +0.00007 (bias-only refit +0.00006) | −0.0036 (bias-only −0.0035) |
| Pointer-only readout (`β_p`, `μ` over c0/c3/c6/c9) | en/cosmo/code | −0.00001 | +0.00007 |

Two lessons:

- **The consumer's objective decides the optimal readout.** G3 fit on base NLL improves base NLL and *hurts* the mixture. This is the core argument for P5.
- **Wiki is validation-only (OOD).** A frozen probe fit on a set that contains wiki learns wiki-specific shifts, and its Wiki gain vanishes once wiki is removed from the fit set. Earlier Wiki gains of frozen high-dimensional probes were domain adaptation, not mechanism. Low-dimensional, trained-in-situ arms like G3 (frozen `−0.0002`, trained `−0.008` Wiki) cannot be screened this way; they need the arena.

### 1.5 Routing

Plug-in information (bits) on 77,374 F0 tokens, sites L2–L9:

| Pair | MI(top1_l; top1_{l+1}) | Token-conditional CMI(set_l; set_{l+1}) beyond a within-token shuffle |
|---|---:|---:|
| L2→L3 | 1.019 | 0.347 |
| L3→L4 | 0.965 | 0.357 |
| L4→L5 | 0.987 | 0.384 |
| L5→L6 | 1.010 | 0.355 |
| L6→L7 | 1.303 | 0.435 |
| L7→L8 | 1.571 | 0.435 |
| L8→L9 | 1.324 | 0.465 |

For scale:

- H(top1) is `3.52–3.56` bits.
- H(top-2 set) is `5.50–5.70` bits.
- MI(set; token) on frequent tokens is `2.4–3.0` bits.

Consecutive routers share context-dependent structure, and it grows with depth. Per the F0 mHC2 audit, routers read the MoE-free bus `x1` (read coefficient `≤ 0.044` on `x0`), so they see earlier MoE outputs only indirectly. This is the case for reserve R1. It is not promoted because of `S8` and the measured failure of `N1` (Section 9).

---

## 2. Conventions

- **FLOPs:** 2 FLOPs per MAC of matrix products only. Table lookups, gathers, pointwise and normalisation ops count `0` (`v11_costs` convention, as for N2, N3 and N4).
- **Exact compensation tools** at `d = 512` (production `d = 768`):

  | Tool | Δ stored = Δ active | Δ matrix FLOPs |
  |---|---|---|
  | Shared FFN unit at an MoE site | `∓1,024` (`∓1,536`) | `∓2,048` (`∓3,072`) |
  | FoldedNorm fold on a dense block's post-norm (gain fixed to 1 and absorbed by the following linear/Canon taps) | `∓1` | `0` |
  | Engram row trim (one 16-d row of one hash slot, via a per-slot modulus) | `−16` | `0` |

- **Neutrality at step 0:** P2, P4 and P5 are zero-initialised and must reproduce v2.5 step-0 logits bitwise. P1 and P3 change which rows or sites are used by design, so they are compared by training only.
- **Leakage:** for packed sequences, let `A(t) = {s ≤ t : doc(s) = doc(t)}`. Every new quantity at position `t` must be a function of inputs at `A(t)` only. The audits are `future_max_abs == 0.0` and `cross_bos_max_abs == 0.0`, checked on both the PyTorch reference and the ROCm fast path, plus cache-vs-full decode parity.
- **History ids:** `ℓ1(t) = prev`, `ℓ2(t) = prev2`, exactly as `history_ids` defines them. `ℓ1` is `MISSING` when `x_t = BOS`. `ℓ_k` is `MISSING` whenever `ℓ_{k−1} ∈ {BOS, MISSING}`. P1 adds `ℓ3` with the same recursion.

---

## 3. P1_KappaGapEngram (SkipHash v2): Equivalence-Class and Gap-3 Hash Heads

### 3.1 Mechanism and exact math

N2 stores 8 subspace heads of `65,536 × 16`:

- table 0: bigram ×3 plus skip-2;
- table 1: trigram ×3 plus skip-2.

Both skip-2 heads hash the same key `(ℓ2, x)`, so one of them only buys collision redundancy. P1 changes three of the eight keys and nothing else.

**Canonical classes.** `κ : V ∪ {BOS, MISSING} → C ∪ {BOS, MISSING}` is a fixed surjection computed once from the tokenizer vocabulary (rule in Appendix B):

1. Decode the token's bytes.
2. Whitespace-only tokens and invalid UTF-8 fragments map to themselves.
3. Otherwise strip one leading space, apply NFKC, and casefold.
4. `κ(BOS) = BOS` and `κ(MISSING) = MISSING`.

On the arena tokenizer, `|C| = 11,742` for `|V| = 16,384` (28.3% compression), and 72.7% of training tokens fall in multi-member classes. The largest classes are `{".", " ."}`, `{",", " ,"}`, `{" the", " The", "The", "the"}`, `{" and", "and", " And", "And"}` and `{" of", "of", " OF", " Of"}`.

**Key sets.** The hash function is the existing `hash_ngram_seeded`, with each slot keeping its existing `_HASH_SPEC` salt.

| Table / slot | v2.5 key | P1 key |
|---|---|---|
| T0 / 0, 1 | `(ℓ1, x)` | unchanged |
| T0 / 2 | `(ℓ1, x)` | **`(κℓ1, κx)`** |
| T0 / 3 | `(ℓ2, x)` | unchanged |
| T1 / 0, 1 | `(ℓ2, ℓ1, x)` | unchanged |
| T1 / 2 | `(ℓ2, ℓ1, x)` | **`(κℓ2, κℓ1, κx)`** |
| T1 / 3 | `(ℓ2, x)` | **`(ℓ3, x)`** |

```text
ℓ3(t) = MISSING if ℓ2(t) ∈ {BOS, MISSING} else x_{t−3}
idx_{g,j}(t) = hash(key_{g,j}(t); salt_{g,j}) mod 65,536 + j · 65,536
mem(t) = concat_{g∈{0,1}, j∈0..3} T_g[idx_{g,j}(t)] ∈ R^128
h ← h + σ(w_i · [h, mem] + b_i) · W_o,i mem            (unchanged, sites i ∈ static_layers)
```

**Why it should work.** Engram's output is additive over heads: `W_o mem = Σ_heads W_o,h e_h`. A canonical head therefore acts as a learned back-off that pools statistics across surface variants. It sees fewer distinct keys per bucket (`κ` is a surjection, so the `5.07M` distinct raw bigram keys can only merge, which cuts collisions). And it lets rare spellings borrow from frequent ones ("The cat" and " the cat" share a row). The gap-3 head adds information no current head carries.

This is the reference Engram design's "tokenizer compression" idea, applied only to a minority of heads, so exact identity is never lost.

### 3.2 Evidence (data proxy, CPU)

The proxy is a hashed (65,536-bucket) Dirichlet-smoothed count predictor per head. A head set is scored as the uniform mixture of its 8 heads plus unigram, and the reported number is held-out bits/token on validation. It is crude in absolute terms (unigram scores en `10.92`), so only relative orderings are used.

| Head set (α = 128) | en | cosmo | code | wiki |
|---|---:|---:|---:|---:|
| v2.5 (3bi+s2 / 3tri+s2) | 9.1571 | 8.8465 | 7.5089 | 10.4287 |
| canonical heads only (T1/3 = canonical skip-2) | −0.0643 | −0.0504 | −0.0501 | −0.2168 |
| **P1 = canonical heads + gap-3** | **−0.0855** | **−0.0677** | **−0.0690** | **−0.1864** |
| gap-3 only (v2.5 + T1/3 = skip-3) | −0.0433 | −0.0348 | −0.0395 | −0.0362 |
| P1 with rows rebalanced (bigram 49,152 / trigram 81,920) | −0.0202 | +0.0021 | −0.0159 | −0.1846 |

Robustness checks for a single key type, comparing 3 raw heads with 2 raw heads plus 1 canonical head:

- The canonical variant wins at α ∈ {16, 128, 1024} for bigram, trigram and skip-2 in every domain. In-domain gains are `−0.026 … −0.164`; wiki gains are `−0.086 … −0.462`.
- An *exact* (unhashed) canonical key alone loses to raw on bigram and skip-2 in-domain at low smoothing. Hence P1 keeps raw heads in the majority.

Key sparsity on training data:

| Key | Distinct keys | Keys per 65K bucket | en coverage (count ≥ 2) | wiki coverage (count ≥ 2) |
|---|---:|---:|---:|---:|
| bigram | 5.07M | 77 | 90.9% | 81.7% |
| trigram | 23.14M | 353 | 55.2% | 36.2% |
| skip-2 | 10.40M | 159 | 81.3% | 72.3% |
| skip-3 | 13.06M | 199 | 76.3% | 68.9% |
| 4-gram | 40.09M | 612 | 23.6% | 13.1% |

4-grams are too sparse at 66M tokens; skip-3 is the right gap extension.

### 3.3 Ledger

| | Arena (12L, d=512) | Production 510M-A160M (14L, d=768) |
|---|---|---|
| Parameters | `0` (same two tables, same 8 slots) | `0` |
| Buffers | `κ` as a persistent `int32[V+2]` (64 KiB, not a parameter) | `int32[32,770]` (128 KiB) |
| Matrix FLOPs | `0`. Hashes per token unchanged (8); +7 integer gathers | `0` |
| KV | `0` | `0` |
| **Net Δ stored / active / FLOPs / KV** | **`0 / 0 / 0 / 0 B`** | **`0 / 0 / 0 / 0 B`** |

### 3.4 Zero-leakage proof

- Every key at `t` is a function of `(x_t, ℓ1(t), ℓ2(t), ℓ3(t))`, mapped through the fixed `κ`.
- By the `history_ids` recursion, `ℓ_k(t)` is non-`MISSING` only if `x_{t−1}, …, x_{t−k+1}` are non-BOS tokens of the current document. So `x_{t−k}` is either in the current document or is its own BOS, and in both cases `t−k ∈ A(t)`.
- `κ` fixes BOS and MISSING, so a document boundary can never alias into a real class.
- Lookup and concatenation are per-position with no cross-position reduction, so `mem(t)` depends on `A(t)` only, and it is integer-exact.
- Injection is unchanged and per-position. Hence `future_max_abs = cross_bos_max_abs = 0.0` follows by the same argument as v2.5.
- **Decode:** `ℓ3` for the first row of a chunk is the committed id at `cache.ids[pos − 1]`, or MISSING when `pos = 0`. No new cache bytes are needed.

### 3.5 Hardware compatibility

- **RX 7900 XTX (Pass 2):**
  - Engram hashing runs in PyTorch integer ops inside both `features` and `_bridge_features`; no HIP kernel is involved.
  - The `BalancedNesterov` rows (`memory.tables.{0,1}`) and H3's annealed `Static.dropout` are unchanged.
  - Canonical heads concentrate updates on fewer rows. That is fine for row-sparse Nesterov.
  - Expected throughput change `≈ 0%`.
- **Blackwell:** same, under `torch.compile` (one more `index_select` on token ids). `≈ 0%`.
- **KoraFlash:** taps, order and dtype are unchanged. The prefix-state tape needs the last three committed ids instead of two, and they are already committed. The drafter does not run Engram.
- **FlashDualCopyDoc / FusedLinearCopyCE:** untouched.

### 3.6 Rejected variants

- **Context-gated Engram:** `C3_ContextEngram` lost, and the L1 gate is saturated at `0.9999`.
- **4-gram or prefix-token heads:** coverage `≤ 24%`, `612` keys/bucket.
- **Bucket rebalancing toward trigrams:** worse in the proxy, in-domain `−0.020` vs `−0.086`.
- **All-canonical heads:** exact identity loss; canonical alone loses to raw at low smoothing.
- **Canonical unigram head:** redundant with the token embedding.
- **A separate key family for the late site:** halves effective table capacity.
- **Data-derived table initialisation from n-gram counts:** spends uncounted compute on training data, out of scope.

### 3.7 Sub-arms and diagnostics

- **P1a** = full P1. **P1b** = canonical heads only (T1/3 = canonical skip-2). **P1c** = gap-3 only.
- Diagnostics:
  - per-slot row-norm and usage histograms (raw vs `κ` vs gap-3);
  - the L1 gate;
  - end-of-run per-slot ablation ΔNLL on CPU;
  - rare-token BPB.

---

## 4. P2_CopyBridge: Wake the Starved Pointer Value Channel into the LM Head

### 4.1 Mechanism and exact math

For head group `m ∈ {0, 1}`, DualCopyDoc already computes:

```text
α_m(t, ·) = softmax over legal(t)
v_m(s) = (W_v h_ptr(s))_m ∈ R^32
ctx_m(t) = Σ_s α_m(t,s) v_m(s)
ctx(t) = [ctx_0(t); ctx_1(t)] ∈ R^64
```

Today `ctx` feeds only the scalar copy gate, through 64 weights. P2 adds one read-only consumer:

```text
h_lm'(t) = h_lm(t) + e(t) · W_b ctx(t),     W_b ∈ R^{512×64}, bias-free, zero-initialised
e(t)     = present(t)   (in training this already includes the pointer-dropout draw)
z(t)     = E h_lm'(t)   (tied head; base NLL, ConfidenceGuard peak and mixture unchanged in form)
```

Keys, values and alignment are untouched. `h_lm'` is used only by the LM head; it is never fed back into the trunk or the pointer.

**Why it should work.**

- The value at a source is `v(s) = W_v h(s)`, taken from the *unshifted* state at the copied token. It encodes the copied token and the source's own next-token belief.
- Feeding it to the generator is the classic pointer-generator fusion (See et al., 2017). The generator conditions on the attended context and can agree with the copy, prefer a morphological or casing variant of the copied token (the CT/CB cases the exact copy cannot express), or use head group 1's semantic retrieval on non-repeat tokens.
- **Starvation evidence (F0):**
  - `ctx` has participation ratio `2.3` of `64` dims, and its top singular direction carries `65.6%` of the variance.
  - `W_v` itself has participation ratio `6.0`, top direction `40.1%`.
  - Both follow from `W_v`'s only gradient path being a 64-weight scalar gate. This is the pointer's analogue of the C1 and H5 starvation findings.
  - The frozen bridge probe is null for the same reason: with a near rank-1 `ctx` there is nothing to bridge. The idea must be judged trained.
- **Headroom:** on exact repeats, base NLL `1.408` vs mixture `0.979` bit/token. The LM head ignores what the pointer found on 26% of tokens.

### 4.2 Ledger

| | Arena | Production 510M-A160M |
|---|---|---|
| `W_b` | `+32,768` params, `+32,768` MACs (`+65,536` FLOPs) | `768 × 64`: `+49,152` params, `+98,304` FLOPs |
| Compensation | L7 shared FFN `1152 → 1120` (`−32` units: `−32,768` params, `−65,536` FLOPs) | L11 shared `1440 → 1408` (`−32 × 1,536 = −49,152` params, `−98,304` FLOPs) |
| KV | `0`. `ctx` is built from values already held in `copy_kv` (`262,144 B` at 1K, unchanged) | `0` |
| **Net Δ stored / active / FLOPs / KV** | **`0 / 0 / 0 / 0 B`** | **`0 / 0 / 0 / 0 B`** |

L7 was chosen because its shared-expert RMS (`29`) is among the smallest in the champion. The trim is `2.8%` of L7's shared width.

### 4.3 Zero-leakage proof

- `legal(t) ⊆ A(t)`: it is the intersection of the document-causal `allowed`, valid source ids, and `x_t ≠ BOS`.
- `α_m(t, s) = 0` exactly for `s ∉ legal(t)`: masked entries are `−inf` before softmax, and masked tiles are skipped in Flash.
- `v_m(s)` is a function of `h_ptr(s)`, which depends on `A(s) ⊆ A(t)` for `s ∈ A(t)`. So `ctx(t)` depends on `A(t)` only.
- When `present(t) = 0` (no legal source, or the pointer is dropped), `e(t) = 0` removes the term exactly.
- `h_lm'(t)` enters only the loss at `t`, so no new path into any other position or into the trunk exists. This is what separates P2 from `K14`.
- **Decode:** `ctx(t)` reads cached `v(s)` for `s ≤ t` only, exactly as the gate already does.

### 4.4 Hardware compatibility

- **RX 7900 XTX:**
  - The pointer is PyTorch tile code (Witness via HIP, unchanged). It must return `ctx` and the masked bridge term in its info dict.
  - The HIP tied-head CE receives `h_lm'` instead of `h`, so the kernel signature is unchanged.
  - `W_b`'s GEMM runs on rocBLAS. Against 32 fewer shared units the net is about `−0.3% … −0.8%`: one extra `[B·T, 64] × [64, 512]` forward and two backward GEMMs, plus one `[B, T, 512]` add.
- **Blackwell:**
  - FlashDualCopyDoc already outputs `ctx` and its backward already accepts `g_ctx`. The new `g_ctx = g_gate · w_gate,ctx + W_bᵀ g_h`.
  - FusedLinearCopyCE takes `h_lm'`. Fuse the add into its prologue to avoid a pass. About `−0.2% … −0.5%`.
- **KoraFlash:**
  - The frozen tied output matrix `E_out` is untouched, and the drafter's inputs (five pre-route taps) are untouched.
  - The verifier's target law is computed by the target model, which now includes the bridge. Prefix tape: CopyDoc already stores the per-source value.
  - Unlike `S7`, there is no `h → h` adapter, and the bridge adds information rather than capacity.
- **Optimizer:**
  - Primary: `W_b` in the AdamW matrix group (wd `0.0`, zero init), so its first steps are gradual.
  - `W_v` stays in NorMuon (H2 tri-memory) and now receives a rich gradient.
  - Sub-arm P2b puts `W_b` in NorMuon (`(512, 64)`, `r % 32 = 0`, multiplier `50·√8 = 141.4`) only if P2a passes.

### 4.5 Rejected variants

- **Bridge into mHC2 or DepthRoute:** `K14`, needs a second trunk pass.
- **Untied `h → h` adapter:** `S7`, 262K params, no new information.
- **Engram readout tap 512×128:** frozen probe negative (`+0.0007`).
- **π-weighted 32-d context:** discards head specialisation at the same cost.
- **Agreement feature in the copy gate:** frozen probe null.
- **Normalising `ctx` before `W_b`:** unnecessary, because `W_b` learns the scale.

### 4.6 Diagnostics

- `‖W_b‖`.
- Bridge-term RMS relative to `h_lm`.
- `ctx` participation ratio at the end of training. It should rise far above `2.3`.
- Base and mixture NLL split by copy category (E/CM/CT/CB/N).
- Copy weight `λ` on E tokens.

---

## 5. P3_EngramRelay: Move the Dead Late Site to Where Memory Has Washed Out

### 5.1 Mechanism and exact math

```text
static_layers: (1, 10) → (1, 5)
```

The second site's gate `Linear(640, 1)` and output `Linear(128, 512)` move unchanged in shape and init, together with their `index = 1` slot. At layer 5, after DepthRoute and before the block, exactly as v2.5 does at any static site:

```text
h ← h + σ(w_1·[h, mem] + b_1) · W_o,1 mem
```

Layer 5 is not an anchor layer, so no checkpoint changes position. The anchor `c6` now includes the second injection.

**Why it should work.**

- **Dead where it is:** the L10 site is worth `+0.00003` in F0, against `+0.01408` for L1.
- **Gone where it is needed:** the linearly readable part of `mem` drops from R² `0.233` (input of L3) to `0.067` (input of L6), and the trigram half from `0.115` to `0.015`. A fresh copy at L5 feeds the L5–L9 MoE experts, the L6/L9 SemBank readers, and F0's induction heads, which start at L5. The champion's late layers have stopped reading earlier depth anyway (identity logits `4.29 / 5.44`).
- **Placement precedent:** the reference conditional-memory design also places memory where early layers would otherwise rebuild static patterns, not near the readout.

### 5.2 Ledger

| | Arena | Production |
|---|---|---|
| Parameters / FLOPs | moved, not added: `66,177` params and `132,352` FLOPs at L5 instead of L10 | `(1, 10) → (1, 6)`, same relative depth `≈ 0.43`; add it to the planned static-site sweep |
| FoldedNorm counts | unchanged (L10 post keeps `19`) | unchanged |
| **Net** | **`0 / 0 / 0 / 0 B`** | **`0 / 0 / 0 / 0 B`** |

### 5.3 Zero-leakage proof

The injection at L5 is a per-position function of `h(t)` and `mem(t)`. Both depend on `A(t)` only (Section 3.4 and the v2.5 trunk audit). No new cross-position operation exists.

### 5.4 Hardware compatibility

- **RX 7900 XTX:** a configuration change only. Both `features` and the Pass 2 `_bridge_features` branch on `i in static_layers`. `0%`.
- **Blackwell:** `0%`.
- **KoraFlash:** the tap set and order are unchanged and no checkpoint is appended; the values of `c6` and `c9` change as for any trained arm.

### 5.5 Rejected variants

- **Keep L10 and add a third site:** breaks parity by +66K params.
- **Share one output projection across three sites:** not FLOP-exact (`−768` FLOPs residue).
- **Relocate to the readout:** the frozen readout tap is negative.
- **Relocate to L2:** memory is still fresh at c3 (R² `0.233`), so the injection is redundant.

### 5.6 Sub-arms and diagnostics

- **P3a** `(1, 5)`, **P3b** `(1, 4)`.
- Diagnostics:
  - per-site gate mean and output-norm ratio;
  - end-of-run CPU ablation of each site;
  - the R² decay curve (Appendix A.7) recomputed on the trained arm.
- Stage-0 note: if the champion checkpoint becomes available, ablate its L10 site first. If L10 is alive (`ΔMix > +0.0010`), move P3 to the end of the queue.

---

## 6. P4_CanonMatch: Equivalence-Class Match Predicates in DualCopyDoc

### 6.1 Mechanism and exact math

With `p1(s) = ℓ1(s)` and `p2(s) = ℓ2(s)` at the source, v2.5 has:

```text
same(t,s) = [x_t = p1(s)] ∧ p1(s) ∉ {BOS, MISSING}
two(t,s)  = same(t,s) ∧ [ℓ1(t) = p2(s)] ∧ p2(s) ≠ MISSING
```

P4 adds two disjoint predicates and two zero-initialised scalars per head group:

```text
same_κ(t,s) = [κx_t = κp1(s)] ∧ p1(s) ∉ {BOS, MISSING} ∧ ¬same(t,s)
two_κ(t,s)  = (same ∨ same_κ)(t,s) ∧ [κℓ1(t) = κp2(s)] ∧ p2(s) ≠ MISSING ∧ ¬two(t,s)

S_m(t,s) = γ_m⟨q_m(t), k_m(s)⟩ + β1_m·same + β2_m·two + β3_m·same_κ + β4_m·two_κ
           + r_m(t)·log(1 + t − s) + c_m(t)·1[s = t]                 (then Witness, softmax over legal)
β3, β4 ∈ R^2, init 0
```

- The Witness keeps the exact `confirmed = same ∧ p2 ≠ MISSING`, so its HIP kernel is untouched.
- The copy target is still the exact source token `x_s`. In the "The cat"/"the cat" case the continuation " cat" is identical, which is the dominant CM case.

**Why it should work.** On CM tokens the learned `q·k` already finds the source (mass `0.528`), but no exact predicate, bonus or Witness lift fires. The gate, which reads `peak`, therefore under-trusts the copy (`λ = 0.192` vs `0.431`). A class-level bonus raises both `peak` and the alignment mass where the evidence is real.

- **Bound:** if CM tokens reached E-level mixture NLL, Mix would improve by `≈ 0.48% × (1 − 0.979/1.733) ≈ 0.21%` of the loss, about `−0.0021` BPB. Wiki would improve by about `−0.0034`.
- **Scale:** canonical-only matches are `+0.6% … +1.5%` of all validation tokens, and their share grows with context (more repeats at 4K).

### 6.2 Ledger

| | Arena | Production |
|---|---|---|
| Parameters | `+4` scalars (`β3`, `β4` for 2 head groups) | `+4` |
| Compensation | L11 post `FoldedNorm(512, 4)` (`0 → 4` folds) | `4` folds on the last dense post-norm |
| Matrix FLOPs / KV | `0` / `0`. `κ` of cached source ids is derived from `cache.ids` | `0` / `0` |
| **Net** | **`0 / 0 / 0 / 0 B`** | **`0 / 0 / 0 / 0 B`** |

### 6.3 Zero-leakage proof

- The predicates combine `x_t` and `ℓ1(t)` (in `A(t)`) with `p1(s)` and `p2(s)` for `s ∈ legal(t) ⊆ A(t)`. `p_k(s)` lies in `A(s) ⊆ A(t)` by the `history_ids` recursion.
- `κ` fixes BOS and MISSING.
- The score is masked by `legal` after the bonus. So the new terms can never activate an inadmissible source, and they change the weights only within `A(t)`.
- At init, `β3 = β4 = 0` makes the score bitwise identical (exact `+0·1`).

### 6.4 Hardware compatibility

- **RX 7900 XTX:** two more `[B, T, T]` boolean predicate tensors per call in the PyTorch tile path, about `−0.3% … −0.6%`. The Witness HIP kernel and its inputs are unchanged.
- **Blackwell FlashDualCopyDoc:**
  - Pass `κ(x)` and `κ(ℓ1)` for query rows and `κ(p1)` and `κ(p2)` for source columns as `int16/int32` arrays.
  - Each tile adds two compares and two FMAs.
  - The backward accumulates `dβ3`, `dβ4` exactly like `dβ1`, `dβ2`.
  - This respects the kernel rule that a score change must be a per-token scalar times an `O(B·T)`-computable pair predicate. About `−0.1%`.
- **KoraFlash:** the verifier's target law includes the new terms. The tape stores ids as before, and `κ` is a pure function of them.

### 6.5 Sub-arm P4b (CanonTarget) and rejected variants

**P4b CanonTarget** spreads a learned fraction `ω = clamp(θ, 0, 0.5)` (θ init 0) of each source's copy mass uniformly over its class:

```text
p_ptr(y) = Σ_s α(s)·[(1−ω)·1[y = x_s] + ω·1[κy = κx_s] / n_κ(x_s)]
mass'(t) = (1−ω)·mass(t) + ω·Σ_s α(t,s)·[κx_s = κy_t] / n_κ(y_t)
```

This stays a normalised distribution because `Σ_y` of each bracket is `1`. It targets CT+CB, which is `0.31%` of tokens and `0.38%` of the loss. It also needs a class-size table in FusedLinearCopyCE and a class scatter in the verifier's full-probability path. So it is a sub-arm only (+1 fold).

Rejected variants:

- **Canonical Witness confirmation:** changes the HIP Witness kernel's boolean input for a small extra lift.
- **Exact 3-gram predicate:** already proposed as `C5_CopyDoc3gram`, not new.
- **Token-adaptive `β3` through `head_ctrl`:** +1,024 params for an unproven gain.

### 6.6 Diagnostics

- `β3`, `β4`.
- Mean `λ` and pointer mass on CM tokens.
- Mixture NLL by category.
- Pointer hit rate.

---

## 7. P5_PtrBackout: Consumer-Specific G3 for the Pointer

### 7.1 Mechanism and exact math

```text
u_lm  = β x0 + (1−β) x1 − ρ(u) · Σ_{j∈{3,6,9}} λ_j c_j          (v2.5 G3, unchanged)
u_ptr = β_p x0 + (1−β_p) x1 − ρ_p · Σ_{j∈{0,3,6,9}} μ_j c_j,     ρ_p = RMS(β_p x0 + (1−β_p) x1)
h_lm  = Final(u_lm)   → LM head (and P2's bridge)
h_ptr = Final(u_ptr)  → DualCopyDoc q, k, v, head_ctrl and the gate's h input
init: β_p = 0.6, μ = 0  ⇒  h_ptr ≡ h_lm at step 0 (G3 starts at λ = 0, β = 0.6)
```

`Final` shares its gains. `c0..c9` are the existing checkpoint tensor (`checkpoints[..., 0:4, :]`), and `μ` is signed, so the pointer may *add* back the mid-depth content the LM head removes.

**Why it should work.** The champion's backout (`λ = 0.055 / 0.026 / 0.098`) is tuned for the LM head, yet it is also applied to the pointer's keys and queries. Matching wants "current context identity" features, which live in mid depth: induction starts at L5 and `c0` carries token identity. Next-token prediction wants them removed.

- The G3 frozen-fit experiment shows directly that the optimal backout flips with the objective: base-NLL λ `(0.013, −0.015, 0.057)` vs mixture λ `(0.031, −0.014, −0.008)`.
- The token-varying anchor `c_j(t)` cannot be projected out of `h(t)` by any fixed linear map, so `W_q`/`W_k` cannot emulate this. That point corrects `S2`'s argument, while agreeing with `S2` that in-trunk subtraction overlaps G3.
- The frozen F0 probe is null (`−0.00001`). F0 has no backout to undo, and its pointer is frozen. Like G3 itself (frozen `−0.0002` vs trained `−0.008` Wiki), this can only be screened trained.

### 7.2 Ledger

| | Arena | Production |
|---|---|---|
| Parameters | `+5` scalars (`β_p`, 4 `μ`) | `+6` (`β_p`, `μ` over `c0, c3, c6, c9, c12`) |
| Compensation | L11 post `+5` folds | `+6` folds |
| Matrix FLOPs / KV | `0` (one extra RMSNorm, 4 axpys) / `0` (keys are computed from `h_ptr` and cached as before) | `0` / `0` |
| **Net** | **`0 / 0 / 0 / 0 B`** | **`0 / 0 / 0 / 0 B`** |

### 7.3 Zero-leakage proof

`u_ptr(t)` is a per-position combination of `x0(t)`, `x1(t)` and `c_j(t)`, which are trunk states at `t` and functions of `A(t)`, with a per-position RMS. The pointer's existing masking then applies unchanged. At init, the subtraction of exact `0.0` leaves bits identical.

### 7.4 Hardware compatibility

- **RX 7900 XTX:** extend the G3 patch of `_bridge_features` to return `(h_lm, h_ptr)`. No HIP change. About `−0.1% … −0.2%` (one `[B, T, 512]` activation).
- **Blackwell:** the pointer projections read `h_ptr`, and FlashDualCopyDoc receives Q/K/V as before. About `−0.1%`.
- **KoraFlash:** no checkpoint is appended. The taps are read, not modified.
- **Optimizer:** `β_p` and `μ` join G3's nodecay group (mult 1, wd 0).

### 7.5 Rejected variants

- **Per-channel or token-adaptive pointer backout:** the LM analogues overfit in frozen probes.
- **Separate final-norm gains for the pointer:** +512 params, absorbed by `W_q`/`W_k`/`W_v`.
- **Backout inside SemBank queries:** in-trunk, `S2`-adjacent.

### 7.6 Diagnostics

- `β_p`, `μ` against `λ`. Expect `μ_6`, `μ_9 < λ_6`, `λ_9`, and `μ_0 < 0`.
- Pointer hit rate.
- `λ` on E and CM tokens.

---

## 8. Stacking: Disjoint Exact Ledger (Arena)

| Item | Δ stored | Δ active | Δ matrix FLOPs | Δ KV |
|---|---:|---:|---:|---:|
| P1 key changes | 0 | 0 | 0 | 0 |
| P2 `W_b` 512×64 | +32,768 | +32,768 | +65,536 | 0 |
| P2 compensation: L7 shared `1152 → 1120` | −32,768 | −32,768 | −65,536 | 0 |
| P3 site move L10 → L5 | 0 | 0 | 0 | 0 |
| P4 `β3`, `β4` | +4 | +4 | 0 | 0 |
| P5 `β_p`, `μ` | +5 | +5 | 0 | 0 |
| P4+P5 compensation: L11 post `FoldedNorm(512, 9)` | −9 | −9 | 0 | 0 |
| **Net** | **0** | **0** | **0** | **0** |
| **Totals** | **103,823,888** | **56,637,968** | **119,826,562** (119,924,866 with Canon) | **12,582,912 + 262,144 B** |

The final shared FFN widths are L2–L6 `1152`, L7 `1120`, L8 `1104`, L9 `1054`. The FoldedNorm folds are L10 `19` and L11 `9`.

**Interactions:**

- P1 and P3 compose: P1 decides *what* the memory says, P3 *where* it is re-read.
- P2, P4 and P5 touch three different points of the pointer: the LM-head input, the score, and the pointer input.
- P5 changes the representation P2's values are taken from. P2 is still zero-init and P5 still starts identical, so there is no init conflict.
- P4 depends on P1's `κ` table, which is shared code with no shared parameters.

---

## 9. Reserve R1_RouteRelay (needs explicit sign-off: it revives the self-killed `S8`)

```text
ℓ_l(t) = W_r,l z_l(t) + b_l + w1(t) · R_l[i1_{l−1}(t)] + w2(t) · R_l[i2_{l−1}(t)],  l = 3..9
```

- `(i1, i2)` and `(w1, w2)` are layer `l−1`'s top-2 ids and normalised weights.
- `R_l ∈ R^{12×12}` is zero-init.
- It is a sparse embedding-bag: `0` matrix FLOPs and `+1,008` params.
- It is compensated by trimming 63 rows from one Engram slot (per-slot modulus `65,473`): `−1,008` params, `0` FLOPs.
- It is causal and BOS-safe because it is the same position at an earlier layer, and it is compatible with the dispatch hook (only `ids`/weights change).

**For** reviving it:

- `S8`'s kill reason ("dominated by N1") is void now that N1 died.
- Routers read the MoE-free bus `x1`, so the next router has no direct view of which experts ran.
- The CMI excess is `0.35–0.47` bits.
- The layerwise recurrent router (RMoE) is published prior art.

**Against:**

- N1's failure is evidence that routers did not need MoE-stream information.
- The CMI can be explained by shared context on `x1`.
- K7 and F3 show that routing is easy to perturb and hard to improve.

R1 is parked rather than promoted. Run it only after P1–P5, and only with an explicit go-ahead.

---

## 10. Global KILL List (analysed and rejected)

| Idea (origin) | Decisive reason |
|---|---|
| Context-conditioned Engram gate (dir. 1) | `C3_ContextEngram` lost `+0.00260`; F0's L1 gate is `0.9999`, so there is no gating headroom |
| Wider prefix / 4-gram hashing (dir. 1) | `40.1M` keys, `612`/bucket, coverage `23.6%` en / `13.1%` wiki |
| Engram value residual into attention V (dir. 1) | Breaks the fused V0 lerp in `_QKVPost` (`S6`'s reason); `mem` already reaches other positions through the residual after L1 |
| Engram readout tap / n-gram logit prior | Frozen probe negative (fit `−0.014`, test `+0.0007`) |
| Engram bucket rebalance (bigram → trigram rows) | Proxy worse than P1 (in-domain `−0.020` vs `−0.086`) |
| Signed DepthRoute / in-trunk backout (dir. 2) | `S2` family; overlaps G3 at the readout; late layers already stop reading (identity `4.29 / 5.44`) |
| Backout inside SemBank queries (dir. 2) | In-trunk (`S2`-adjacent); no evidence; P5 covers the post-trunk consumer that has an objective conflict |
| Multi-lag Witness (dir. 3) | Redundant with `β2·two` plus Witness continuation; needs extra diagonal state in Flash SRAM |
| SemBank-to-CopyDoc query/gate conditioning (dir. 3) | The gate already reads final `h`, which contains all three SemBank reads |
| Position-adaptive sharpness (dir. 3) | Already present: `r_m(t)·log(1+dist)` and `head_ctrl` are token-adaptive |
| LM/pointer agreement feature in the copy gate | Frozen probe: `≤ +0.00003` beyond a bias refit |
| Cross-layer router residual / logit momentum (dir. 4) | `S8` (self-killed); kept only as reserve R1 |
| Shared-vs-routed dynamic gate (dir. 4) | `F2_SharedExpertGate` lost `+0.00132` |
| Expert input residual / Canon-before-router (dir. 4) | Router already reads the Canon-filtered branch input (C1); `F4_CanonKV` lost `+0.00281` |
| Top-2 gate temperature / router normalisation (dir. 4) | `K7` (absorbed by the EMA bias), `F3` sigmoid router `+0.00527` |
| Capacity-free router refinement (dir. 4) | v2.5 is already dropless and balanced (counts within ±0.3%, `0` dead) |
| Adaptive top-k / null experts | Breaks exact FLOP parity and the `(12, 576, 512)` dispatch contract |
| Canon on Q/K/V or post-attention (dir. 5) | `F4_CanonKV` lost; post-attention mixing is already covered by Canon on the FFN branch input |
| Head-wise mHC2 (dir. 5) | `N1`/`S3` family; rewrites 6 hc HIP kernels |
| Layer-adaptive pRoPE ratio (dir. 5) | `_QKVPost` hard-codes `rotated = 16` and 8 Q heads; no evidence at the 1K arena context |
| Value shift / causal conv on V (dir. 5) | `F4` lost; `K9` (RoPE-dim key shift) killed; `G2` neutral |
| LogN / scalable-softmax attention temperature | Adjacent to `K10`/`S9` (static temperature not drift-limited); length effect lies beyond the 1K arena |
| Pointer-lookup drafting | Already part of KoraFlash copy hints |
| Per-channel / token-adaptive backout | Frozen probes overfit (`+0.0117` / `+0.0067`) |
| Bridge or memory fed back into the trunk | `K14` (second pass) |
| Untied LM adapter | `S7` |
| Data-derived Engram initialisation | Uncounted compute on training data |
| Frozen high-dimensional probes as a decision tool | They overfit, and their Wiki gains vanish without wiki in the fit set |

---

## 11. Ranked Local Test Plan (RX 7900 XTX, Pass 2, Kora v2.5 = baseline)

The GPU belongs to Team #3 right now. This plan assumes the next free slot.

### Stage 0: CPU qualification (0 GPU, about 10 min per arm)

1. **Census:** stored `103,823,888` and active `56,637,968` exactly. FlopCounterMode gives `119,826,562` (`119,924,866` with Canon). KV is `12,582,912 + 262,144 B` at 1K.
2. **Step-0 identity:** P2, P4 and P5 must reproduce v2.5 step-0 logits and losses bitwise. P1 and P3 need finite forward/backward and identical rows for unchanged slots or sites.
3. **Leakage:** `future_max_abs == 0.0` and `cross_bos_max_abs == 0.0` on packed batches (perturb tokens after `t` and in other documents), on the PyTorch path and the Pass 2 path. Incremental-decode parity with the full forward. For P1, specifically test `pos = 0, 1, 2, 3` chunk starts (the `ℓ3` edge).
4. **Optimizer ownership:**
   - `W_b` → AdamW matrix;
   - `β3`, `β4` → the group of `pointer.beta1/2`;
   - `β_p`, `μ` → nodecay with G3.
   - The NorMuon tensor count stays `87`.
5. **`κ` audit:** a deterministic class-table hash, `11,742` classes, BOS and MISSING fixed points, and slot index ranges.
6. **Optional:** if the champion checkpoint is available, run the L10-site ablation (Section 5.6).

### Stage 1: 64 MiB single-arm screen (about 1,350 steps, B6×A2, seed 4829)

- **Baseline:** v2.5 rerun at seeds 4829 and 9059. This measures the v2.5 noise floor; F0's was `0.0007`.
- **Order** (expected value per implementation hour):
  1. `P1a` (data-backed, config-level);
  2. `P3a` (config-level);
  3. `P2a` (two code paths);
  4. `P4` (PyTorch predicates);
  5. `P5` (readout patch).
  Then the sub-arms `P1b`, `P1c`, `P3b` and `P4b`, but only for arms in the grey zone.
- **Gates:**
  - **PROMOTE:** ΔMix `≤ −0.0010` with paired-bootstrap 95% CI upper `< 0`.
  - **GREY:** `−0.0010 < ΔMix ≤ −0.0004`. Replicate at seed 9059 and promote if the 2-seed mean is `≤ −0.0006` with both seeds negative.
  - **KILL:** otherwise, or if any domain regresses by more than `+0.0030`, any dead expert or dropped token appears, or throughput drops by more than 1.5% without a fused path.
- **Cost:** about 8 min of training per arm at about 50K tok/s, plus evaluation. Stage 1 totals about 2 h including baselines.

### Stage 2: 64 MiB stack

Stack all promoted arms in the Section 8 order with one run plus one replicate. Require the stack ΔMix to reach at least 70% of the sum of single-arm gains.

### Stage 3: 256 MiB confirmation

- **Runs:** the v2.5 champion rerun locally (for a paired local reference to `0.99129`), the best single arm, and the stack. About 25–30 min of training each at about 50K tok/s.
- **Gate:** stack ΔMix `≤ −0.0015` with CI `< 0`. Report Wiki and rare-token BPB, decode tok/s, and the per-arm diagnostics listed in Sections 3–7.
- **Horizon:** expect P2 and P5 to grow with training length, as G3 did. Do not kill a P2/P5 arm that is GREY at 64 MiB without a 256 MiB run.

---

## 12. Production 510M-A160M Notes

- **P1:** rebuild `κ` for the 32,768-token tokenizer. A larger vocabulary has more case and space variants, so expect compression above 28%. Gap-3 needs no change at 4K.
- **P2 and P4:** copy coverage grows with context length, so the 1K→2K→4K schedule should *increase* their value. P2's Flash backward path already exists. P4 adds two predicate terms to FlashDualCopyDoc.
- **P3:** include `(1, 6)` in the planned static-site sweep for 14 layers.
- **P5:** taps `c0, c3, c6, c9, c12` (the KoraFlash tap set). The set is read, not changed.
- **Compensation:**
  - P2: `−32` shared units at L11 (`1440 → 1408`).
  - P4 and P5: `10` folds on the last dense post-norm.
  - Everything else: `0`.
- **Throughput relative to Global 4K + No-MTP (`109,887` tok/s):** P1 and P3 `0%`, P2 `−0.2% … −0.5%`, P4 `≈ −0.1%`, P5 `≈ −0.1%`.

---

## Appendix A: Probe Methods and Raw Numbers

All probes ran on CPU at below-normal priority with 4 threads, with GPU devices hidden. Nothing in the repository was modified. The scratch features (about 1.4 GB) live outside the repository.

**A.1 Captured windows.**

- 24 validation documents per domain (en, cosmo, code, wiki), first ≤1024 tokens each: 96 windows and 77,374 tokens.
- Input `[BOS] + doc[:T−1]`, target `doc[:T]`, single-document isolation.
- Saved: streams `x0`/`x1`, anchors `c0/c3/c6/c9/c10/c11`, `mem`, pointer `ctx`, mass, gate, guard inputs, MoE ids, losses and byte lengths.
- Recomputed mixture NLL matched the captured value within `2.6e-6` nats.
- Mix = `0.45·en + 0.30·cosmo + 0.25·code` BPB.
- Reference test BPB (odd windows): en `1.18203`, cosmo `0.95731`, code `0.67729`, wiki `1.41809`, Mix `0.98843`.

**A.2 Engram site ablation.** The injection at one site was replaced by the identity on all 96 windows (numbers in Section 1.3).

**A.3 Readout probes.**

- Fit on even windows, test on odd windows, using the exact arena mixture NLL (tied head, CopyDoc mixture, ConfidenceGuard with detached peak). Pointer quantities are frozen unless stated.
- L-BFGS (strong Wolfe) or Adam; ridge as stated.
- The "no-wiki" fits drop wiki from the fit set only. Numbers are in Section 1.4.

**A.4 Pointer re-runs.**

- AgreementGuard and PtrBackout re-run the frozen F0 pointer on saved final states. Re-run mixture NLL matches capture within `1.9e-6`.
- Agreement features: `log p_LM(ŷ) − peak`, where `ŷ` is the source token at the alignment peak and its expectation is taken under `α`.

**A.5 Routing information.**

- Top-1 and unordered top-2 sets per site.
- Plug-in MI and token-conditional MI on tokens seen at least 40 times, with a within-token permutation control subtracted.

**A.6 Canonical classes and copy categories.**

- `κ` as in Appendix B.
- Categories were computed per window (and per validation document, first 1024 tokens) by checking first occurrence of the pair codes `(x_t, y_t)`, `(κx_t, y_t)`, `(x_t, κy_t)` and `(κx_t, κy_t)`.
- F0 losses, mass and the guard-inclusive weight `λ = σ(pre_gate + guard)` are averaged per category.

**A.7 Memory decay.** A ridge regression (λ = `1e-2·n`) from each standardised depth state to the centred 128-d `mem`, fit on even windows; test R² is reported. Effective rank is computed from centred singular values: participation ratio `(Σσ²)² / Σσ⁴`.

| Vector | Dims | Participation ratio | Top-1 share |
|---|---:|---:|---:|
| `ctx` | 64 | 2.3 | 65.6% |
| `mem` | 128 | 101.6 | 2.8% |
| `c9` | 512 | 176.8 | 3.5% |
| `W_v` | 64×512 | 6.0 | 40.1% |

**A.8 n-gram key proxy.**

- Training: all 65.8M en/cosmo/code tokens. Keys never cross a document start (MISSING).
- Validation: every document of each domain.
- Per head: a 65,536-bucket multiplicative hash of the exact key code; per-bucket Dirichlet smoothing toward the training unigram (α ∈ {4, 16, 128, 1024}).
- Head sets are scored as uniform mixtures (+unigram) in held-out bits/token. Unigram: en `10.915`, cosmo `11.306`, code `10.632`, wiki `11.394`.

---

## Appendix B: Exact `κ` Rule and Reference Sketches

```python
def canonical_key(token_bytes: bytes):
    try:
        s = token_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return ("raw", token_bytes)          # partial multi-byte piece: its own class
    if s.strip() == "":
        return ("ws", s)                     # whitespace-only tokens keep their identity
    if s.startswith(" "):
        s = s[1:]                            # strip exactly one leading space
    return ("txt", unicodedata.normalize("NFKC", s).casefold())

# classes are numbered in first-appearance order over token ids 0..V-1 (deterministic)
kappa = torch.empty(V + 2, dtype=torch.int32)
classes = {}
for v in range(V):
    kappa[v] = classes.setdefault(canonical_key(token_bytes(v)), len(classes))
kappa[BOS], kappa[MISSING] = BOS, MISSING  # class ids < 11,742 never collide with them
```

```python
# P1: three keys change inside SkipHashStatic.forward (salts per slot unchanged)
k = self.kappa.long()
keys0 = (stack(b, z), stack(b, z), stack(k[b], k[z]), stack(a, z))            # table 0
keys1 = (stack(a, b, z), stack(a, b, z), stack(k[a], k[b], k[z]), stack(c, z))  # table 1, c = l3

# P2: end of DualCopyDoc.forward, after pointer dropout has updated `present`
detail["bridge"] = self.bridge((ctx * present[..., None]).to(h.dtype))  # Linear(64, d), zero-init
# model: h_lm = h_lm + info["pointer"]["bridge"] before the tied-head CE

# P3: Config(static_layers=(1, 5))

# P4: inside the per-head-group loop, before Witness
same_k = (k[x][:, :, None] == k[p1][:, None, :]) & valid_p1[:, None, :] & ~same
two_k = (same | same_k) & (k[prev][:, :, None] == k[p2][:, None, :]) \
        & (p2 != MISSING)[:, None, :] & ~two
sc = sc + self.beta3[m] * same_k + self.beta4[m] * two_k                  # beta3, beta4 zero-init

# P5: model features
u = self.ptr_beta * x0 + (1.0 - self.ptr_beta) * x1
rho = u.float().square().mean(-1, keepdim=True).add(1e-5).sqrt()
u = (u.float() - rho * (self.ptr_mu.view(1, 1, 4, 1) * checkpoints[..., 0:4, :].float()).sum(-2)).to(u.dtype)
info["pointer"] = self.pointer(self.final(u), ids, a, b, allowed, cache, draw)
```
