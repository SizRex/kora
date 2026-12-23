# Möbius Topology in Neural Memory — Analysis for `Kora v2`

- **Date:** December 2026
- **Origin:** Architecture exploration on applying non-orientable (Möbius-strip) geometry to neural memory and transformer state tracking
- **Status:** Empirically tested on the 6-model `Kora v2` A100 Arena (`V0–V5`); see Empirical Verdict below

---

## Executive Summary

A Möbius strip glues a strip with an orientation reversal:

$$(0, u) \sim (L, -u), \qquad f(t + L) = -f(t), \qquad f(t + 2L) = f(t).$$

Three genuine mathematical primitives arise from this topology:
1. **Norm-preserving involutions** ($J^2 = I$, $J^\top J = I$, $\|Jx\|_2 = \|x\|_2$) — state updates that flip orientation without decaying amplitude.
2. **Signed eigenvalues / Householder-like reflections** ($z_t \in [-1, +1]$) in recurrent matrix memory — enabling parity tracking, toggle flags, and variable swaps ($a, b = b, a$) impossible for strictly positive scalar decay ($0 \le a_t \le 1$).
3. **Anti-periodic harmonics** ($\omega_n = \frac{(2n+1)\pi}{L}$, $R(p + L) = -R(p)$) for hybrid positional encodings.

Conversely, four common **mathematical traps** must be avoided:
- **Trap 1 (Fixed twist absorbed by weights):** Inserting a static involution $J$ before a learned projection yields $W J x = W' x$.
- **Trap 2 (Double-loop capacity illusion):** Flipping the sign of a circular buffer on wrap-around does not double its Shannon capacity ($2^{Db}$ states remain $2^{Db}$).
- **Trap 3 (Causality):** Autoregressive text has a directed time axis; gluing the end of a document to its start violates causality.
- **Trap 4 (Unconstrained looped depth):** For commuting $F_\theta J = J F_\theta$, $h_{n+2} = F_\theta^2(h_n)$ cancels the twist after two steps.

---

## 1. Signed Reflection Memory (`MobiusDelta`)

### Motivation: Why Positive Decay Limits State Tracking

A linear recurrence with nonnegative transition $h_t = a_t h_{t-1} + b_t$ ($0 \le a_t \le 1$) cannot sustain alternating parity toggles over arbitrary sequences without losing amplitude. Allowing negative eigenvalues:

$$h_0 = 1, \qquad h_t = (1 - 2x_t) h_{t-1}, \qquad x_t \in \{0, 1\} \implies h_t = (-1)^{\sum_{i=1}^t x_i}$$

solves parity in a single scalar register (see Grazzi et al., *Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues*, ICLR 2025; Merrill et al., *The Illusion of State in State-Space Models*, ICML 2024).

### Matrix Form & Stability Invariant

In `Kora v2`, we generalize this to a 4-head matrix state $S \in \mathbb{R}^{B \times 4 \times 32 \times 32}$ (`16 KiB` FP32 per document, `0.05%` of the main `C=2048` KV cache), placed at a single middle layer (`L7` at 60M / `L9` at 150M) and compensated by trimming that layer's FFN width (`1536 → 1360` at 60M; `2560 → 2384` at 150M) for **exact 0 net parameter overhead**:

$$B_t = \alpha_t S_{t-1}, \qquad S_t = B_t + \big[(s_t - 1) B_t k_t + (1 - |z_t|) \eta_t v_t\big] k_t^\top, \qquad o_t = g_t S_t q_t$$

where $\|k_t\|_2 = 1$, $\alpha_t \in (0, 1]$, $\eta_t \in [0, 1]$, and:
- **`V2_PosDelta` (control):** $s_t = |z_t| \in [0, 1]$ (positive-only decay/overwrite).
- **`V3_MobiusDelta` (signed):** $s_t = z_t \in [-1, 1]$ (Householder-like reflections).

Five continuous operating regimes emerge along $z_t$:
1. **Hold** ($z_t = +1$): $S_t = \alpha_t S_{t-1}$.
2. **Write** ($z_t = 0, \eta_t = 1$): orthogonal erase along $k_t$ and write $v_t k_t^\top$.
3. **Erase** ($z_t = 0, \eta_t = 0$): project out the $k_t$ component.
4. **Invert** ($z_t = -1, \alpha_t = 1$): pure reflection $S_t = S_{t-1}(I - 2 k_t k_t^\top)$ with $\|I - 2 k_t k_t^\top\|_2 = 1$.
5. **Swap two registers** ($z_t = -1, k_t = (e_i - e_j)/\sqrt{2}$): exchanges columns $i \leftrightarrow j$ exactly in one step!

**GPU-friendly WY Chunked Scan:** For `chunk = 64`, we compute prefix decay products via 6 doubling stages and solve a single batched unit-triangular system (`torch.linalg.solve_triangular`) to produce two coefficient blocks, propagating only an affine matrix update between chunks — zero Python token loops, `torch.compile(fullgraph=True)` clean, `4.17e-7` forward / `8.46e-6` backward parity against serial execution.

**Synergy with `CopyDoc`:** While `CopyDoc` excels at retrieving verbatim spans inside the active context window, a persistent state matrix $S$ can track variable rebindings and pointer permutations across segment boundaries even when the mutations happened before the active context window.

---

## 2. Folded Möbius Layers (`V5_FoldedMobius`)

A second structural idea maps $2N$ logical layers onto $N$ physical transformer blocks folded around an orientation-reversing seam:

$$\text{Pass 1 (front): } B_0 \to B_1 \to \dots \to B_{N-1} \;\xrightarrow{\;\text{half-swap involution } J + \text{delta } S\;}\; \text{Pass 2 (back): } B_{N-1} \to \dots \to B_1 \to B_0$$

- **Weight Sharing:** Dense Q/KV/Out/SwiGLU blocks are reused in reverse order; the reverse pass receives dedicated lightweight query projections, RMSNorm, per-channel orientation scales, mirror-skip bridges, and rank-16 adapters.
- **KV Sharing:** Pass 2 reads K/V tensors by pointer directly from the corresponding front-pass block under the exact same document-causal mask.
- **Resource Reduction (60M Arena):**
  - Dense layer weights: `37.77M → 20.84M` (**−44.82%**).
  - Total parameters: `60.31M → 43.38M` (**−28.07%**).
  - Main KV cache: `12.0 MiB → 6.0 MiB` (**−50.0%**).

---

## 3. Secondary Concepts (Deferred)

- **Reversible Fact Delta Edits:** $D_t = D_{t-1} + (v_{\text{new}} - v_{\text{old}}) k^\top$ enables telescoping edits, but suffers from non-orthogonal key interference and requires reliable lookup of $v_{\text{old}}$.
- **Hybrid Anti-Periodic Möbius RoPE:** Applying $\omega_n = \frac{(2n+1)\pi}{L}$ on 1 of 4 KV groups (`0` params, `0` FLOPs) reduces variance on fixed-window retrieval, though it does not extrapolate past $L$.

---

## 4. Known Failure Modes & Risks (Pre-Registered)

Before launching GPU experiments, we explicitly predicted five reasons reflection memory could underperform on standard language modeling:
1. Negative eigenvalues do not solve finite-capacity forgetting.
2. Preserving state norm does not preserve semantic separability.
3. A compact `4 × 32 × 32` matrix saturates quickly under dense natural-language writes.
4. Overwriting a fact and inverting a sign are distinct operations.
5. Standard next-token BPB on natural prose rarely stresses deep non-commuting state tracking.

---

## 5. Empirical Verdict (`Kora v2` Arena, `256 MiB`, A100-80GB)

All predictions were tested cleanly across `V0–V5` (`65.8M` tokens/model, `5,000`-draw paired bootstrap):

| Model | Params | Main KV | Mix BPB ↓ | Δ Mix vs `V0` (95% CI) | Wiki BPB ↓ | Repeat-Rare ↓ | Train tok/s |
|---|---:|---:|---:|---|---:|---:|---:|
| `V0_KoraBase` | 60.31M | 12 MiB | 1.07588 | baseline | 1.54234 | 0.77028 | 161.3K |
| `V2_PosDelta` | 60.31M | 12 MiB | 1.07454 | **−0.00133** `[−0.00214, −0.00054]` | 1.53811 | **0.76427** | 151.4K |
| `V3_MobiusDelta` | 60.31M | 12 MiB | 1.07460 | **−0.00127** `[−0.00200, −0.00057]` | **1.53672** | 0.76503 | 150.8K |
| `V4_KoraV2` (`XOR+Mobius`) | 60.31M | 12 MiB | 1.07660 | +0.00073 `[−0.00005, +0.00150]` | 1.54505 | 0.76716 | 146.5K |
| `V5_FoldedMobius` | **43.38M** | **6 MiB** | 1.08925 | +0.01338 `[+0.01234, +0.01445]` | 1.54661 | 0.78150 | 156.8K |

**Honest conclusions:**
- Heads 0 and 1 in `V3_MobiusDelta` genuinely used negative reflections (`33.2%` and `21.9%` of tokens), and standalone `V3` beat `V0` significantly on Mix (`−0.00127`), Wiki (`−0.00562`), and Repeat-Rare (`−0.00525`) with 0 net extra params.
- **However**, `V3_MobiusDelta` tied `V2_PosDelta` on Mix BPB (`Δ = +0.00006`, CI crosses 0), did not unlock zero-shot `both_correct_and_switched` on `StateBench-Mini` at 65M tokens, and regressed when combined with `LatinXOR` in `V4` while reducing throughput by ~10%. We therefore **kept `MobiusDelta` out of the production trunk**.
- **`V5_FoldedMobius`** verified **−44.8% dense layer weights** and **−50% main KV** for a `+1.24%` Mix BPB trade-off (`+0.00427` on Wiki, beating `V0` on PIQA `55.77%` vs `55.22%`, and scoring highest on `StateBench-Mini` multi-flag `50.0%` & pointer `22.9%`) — making it a viable memory-constrained deployment variant rather than a quality upgrade.
