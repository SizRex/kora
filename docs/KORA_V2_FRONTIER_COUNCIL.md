# `Kora v2` Architecture Council — Frontier Theory Review & Selection

- **Date:** December 2026
- **Related Document:** [KORA_V2_MOBIUS_MEMORY.md](KORA_V2_MOBIUS_MEMORY.md)
- **Objective:** Evaluate mathematical mechanisms outside mainstream transformer recipes, filter out hype/hardware-hostile proposals, design iso-parameter ablations for `Kora v2`, and record honest empirical verdicts.

---

## Core Thesis

`Kora-150M` already combines three complementary memory mechanisms (`Static Engram`, `SharedSemBank`, and `CopyDoc + Witness + ConfidenceGuard`) plus `DepthRoute`, `MTP k=1`, and `Muon`. Rather than piling on redundant memory banks, the highest-leverage improvements target three concrete bottlenecks:

1. **Trust Calibration:** How can a frozen decoder detect within a single document when `CopyDoc` is systematically miscalibrated or encountering overwritten facts?
2. **Addressing Expressivity:** How can we break the rank-1 additive addressing bottleneck of Product-Key `SharedSemBank` without enlarging the value table?
3. **Dynamic State Tracking & Memory Compression:** How can we track mutable state across long contexts (`StateBench`) or compress layer weights and KV caches by ~50%?

---

## Top-3 Selected Candidates (Pre-Arena Ranking)

| Rank | Mechanism | Target Module | Extra Params (150M) | Extra State | Empirical Verdict |
|---:|---|---|---:|---|---|
| **1** | **Online Bayesian `ConfidenceGuard`** (Universal Coding) | `CopyDoc` | **0** | 16 bytes | **VERIFIED** — theorems hold (`+0.91 ≤ +1.0 / +5.0 bits`) on live `Kora-150M`; learned Guard already near-oracle on clean WikiText-103 |
| **2** | **Latin-Square `XOR` 3rd Coordinate** (Combinatorial Coding) | `SharedSemBank` | **+8,192** (`+4,096` at 60M) | 0 | **CLEAR WINNER** — `−0.00259` Mix BPB (`95% CI [−0.00327, −0.00193]`), `−0.00578` Wiki BPB, `0 ms` overhead |
| **3** | **Signed Möbius Delta Memory** (`4×32×32`, `z ∈ [-1, 1]`) | Layer `L9` (`L7` at 60M) | **0** (FFN-compensated) | 16 KiB | **DEFERRED** — ties positive delta (`V2`), hurts synergy with `XOR` (`V4`), −7–10% throughput |

---

## Part I. Critical Review of Rejected / Reserve Candidates

### 1. Braid Groups & Burau Representation — *Rejected*
Adjacent braid generators satisfy $\sigma_i \sigma_{i+1} \sigma_i = \sigma_{i+1} \sigma_i \sigma_{i+1}$ with $\sigma_i^2 \neq I$. However, the unreduced Burau block $B(t) = \begin{pmatrix} 1-t & t \\ 1 & 0 \end{pmatrix}$ has eigenvalues $\{1, -t\}$: $|t| \neq 1$ causes exponential decay/explosion, $t = -1$ produces a Jordan block with linear growth, and $t = 1$ collapses to ordinary permutations already covered by reflections. Moreover, Burau is unfaithful for $n \ge 5$ (Bigelow, 1999) and does not provide true `PUSH/POP` stack semantics.

### 2. Grid Cells & Chinese Remainder Theorem (CRT) — *Rejected for RoPE Replacement*
Encoding position via coprime moduli $r(t) = (t \bmod m_1, \dots, t \bmod m_k)$ gives unique integer codes up to $\prod m_i$ (e.g., $127 \times 129 = 16,383$), but continuous cosine embeddings collapse near-aliased shifts: at $\Delta = 128$, $128 \equiv 1 \pmod{127}$ and $128 \equiv -1 \pmod{129}$, yielding cosine similarity $\frac{1}{2}[\cos(2\pi/127) + \cos(2\pi/129)] \approx 0.9988$. CRT guarantees exact discrete uniqueness, not continuous metric separation. We kept standard RoPE (`θ=50,000`) and moved combinatorial coordinates into `SharedSemBank`.

### 3. Tropical (Max-Plus) Algebra — *Rejected for MLP Replacement*
Coordinate-wise $\max_j (W_{ij} + x_j)$ mixes incompatible coordinates of stored facts ($\max((10,0),(0,10)) = (10,10)$, a hallucinated composite fact) and forfeits BF16 Tensor Core GEMM throughput. Only the scalar margin idea ($\Delta = s_{(1)} - s_{(2)}$) is worth keeping as a diagnostic.

### 4. Kuramoto Oscillators / AKOrN — *Rejected*
Iterative phase-synchronization loops incur severe sequential GPU compute overhead relative to dense BF16 attention/FFN layers, making them uncompetitive at fixed wall-clock budgets.

### 5. Symplectic / Hamiltonian Dynamics $(q, p)$ — *Deferred*
Exact volume preservation requires symplectic integrators (leapfrog/Störmer-Verlet) and splits hidden dimension in half for momentum $p$; standard residual networks already approximate smooth flows more flexibly without halving representational capacity.

### 6. Ultrametric ($p$-adic) Scope Addressing — *Reserve*
Tree-structured scope masks (e.g., nested Python functions/branches) naturally follow an ultrametric distance $d_p(x, z) \le \max(d_p(x, y), d_p(y, z))$. Worth exploring in future code-focused ablations once long-context scope leakage is measured.

### 7. Deferred MTP Copy-Source Loss — *Reserve*
`0` parameters: resolves ambiguous copy-source matches inside `CopyDoc` using the `t+2` token via the existing MTP head. Kept in reserve after Top-3.

### 8. Folded Möbius Layers (`0..N-1 | twist | N-1..0`) — *Tested as `V5_FoldedMobius`*
Compresses dense layer weights by **44.8%** and main KV cache by **50.0%**. Tested directly in the 6-model arena (see below).

---

## Part II. Mathematics of the Top-2 Winners

### 1. Online Bayesian `ConfidenceGuard` (Zero-Parameter Universal Coding)

Partition `CopyDoc`'s gate $g_t \in [0, 1]$ into 4 fixed confidence bins with edges `(0.05, 0.15, 0.35)`. For each bin $j \in \{0, 1, 2, 3\}$, maintain a single causal per-document FP32 log-likelihood ratio accumulator (`16 bytes` total):

$$d_j^{(t)} = \sum_{\tau < t,\; b(\tau)=j} \log \frac{p_{\text{Kora}}(x_\tau)}{p_{\text{base}}(x_\tau)}$$

Before observing token $x_t$, compute the protected mixture weight $\rho_t = \sigma\!\left(\sum_{j=0}^3 \log\big(2\sigma(d_j^{(t)})\big)\right)$ and the modulated gate:

$$g'_t = g_t \Big[\rho_t + (1 - \rho_t)\,\sigma\!\big(d_{b(t)}^{(t)}\big)\Big].$$

**Worst-Case Regret Theorems (Universal Coding):** On **every** individual document $X$ of arbitrary length:
1. $L_{B3}(X) \le L_{\text{Kora}}(X) + 1\text{ bit}$ (never hurts a well-calibrated model by more than 1 bit per document).
2. $L_{B3}(X) \le \min_{\pi \in \{0,1\}^4} L_\pi(X) + 5\text{ bits}$ (tracks the best of all 16 per-bin on/off experts within 5 bits).

**Live Verification on Frozen `Kora-150M` (50 WikiText-103 documents, 991,478 bytes):**
- `base` (no CopyDoc): `1.06822 BPB` → `B0` (trained `ConfidenceGuard`): **`1.03309 BPB`** (`−0.03513 BPB`).
- `B1` (`cal_mult = 1.0000`) & `G_oracle = 0.00 bits`: Kora-150M's trained Guard is already oracle-calibrated on clean WikiText-103.
- `B3` (0-param Bayesian Guard): `1.03314 BPB`, with `max(B3 − Kora) = +0.9125 bits ≤ +1.0` and `max(B3 − min16) = +0.9125 bits ≤ +5.0`. Implemented natively in both Python (`kora_v2/v6_bayes_guard.py`) and Rust/CUDA (`kora_rs/src/guard.rs`, `--bayes-guard`).

### 2. Latin-Square `XOR` Addressing in `SharedSemBank`

Standard 2D Product-Key attention scores grid slot $(i, j) \in \{0, \dots, S-1\}^2$ additively:

$$s_{ij}(q) = a_i(q) + b_j(q) \implies s_{ij} + s_{kl} - s_{il} - s_{kj} = 0.$$

This rank-1 algebraic identity forces every rectangle in the $S \times S$ grid to have zero interaction: if $(i, j)$ and $(k, l)$ score high, the cross-terms $(i, l)$ and $(k, j)$ are automatically elevated, causing false-positive slot collisions.

For any power-of-two grid side $S = 2^m$ (`S = 64` at 60M, `S = 128` at 150M), the bitwise XOR map $c(i, j) = i \oplus j$ forms a **Latin square** (every row and column is a bijection over $\{0, \dots, S-1\}$). Adding a tiny 3rd key table $d_c(q)$ (`+4,096` params at 60M / `+8,192` params at 150M, centered across $c$):

$$s'_{ij}(q) = a_i(q) + b_j(q) + \lambda \, \tilde{d}_{i \oplus j}(q), \qquad \lambda = 0.5$$

breaks every rank-1 rectangle identity while remaining GPU-friendly: select the exact top-$2K$ additive candidates $(i, j)$ with EMA bias, gather $\tilde{d}_{i \oplus j}(q)$ for only those $2K$ pairs, and re-rank to top-$K$ (`K = 4`).

**Empirical Arena Victory (`V1_LatinXOR` vs `V0_KoraBase`, 65.8M tokens, A100-80GB):**
- **Mix BPB:** `1.07588 → 1.07329` (**−0.00259**, `95% CI [−0.00327, −0.00193]`).
- **Wiki BPB:** `1.54234 → 1.53656` (**−0.00578**, `95% CI [−0.00715, −0.00442]`).
- **Repeat-Rare BPB:** `0.77028 → 0.76667` (**−0.00361**, `95% CI [−0.00624, −0.00122]`).
- **Overwrite-Fact BPB:** `0.99589 → 0.98511` (**−0.01078**).
- **Cost:** `+4,096` params (`+8 KiB` BF16), `0.00%` dead slots, **`0 ms` wall-clock overhead** (`554.6s` vs `558.3s`).

---

## Part III. Summary of Arena Decisions (`V0–V5`)

- **Promote to `Kora v2` trunk:** `V1_LatinXOR` (`SharedSemBank`) + optional zero-param `--bayes-guard` for OOD / distribution-shift protection.
- **Hold / Do Not Ship to Main Trunk:** `V3_MobiusDelta` & `V4_KoraV2` (no win over positive delta `V2`, negative interaction with `LatinXOR` under FFN compensation, ~10% training slowdown).
- **Keep as Edge / Memory-Constrained Variant:** `V5_FoldedMobius` (`−44.8%` dense layer weights, `−50%` main KV cache for `+1.24%` Mix BPB).
