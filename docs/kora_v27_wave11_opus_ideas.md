# Kora v2.7 / v3, Wave 11: Five Iso-Cost Challengers (W1-W5) from a CPU Forensic Probe of the 256 MiB Checkpoints

> Historical design notes. The checkpoint diagnostics here come from separate probes, and their full raw traces and checkpoint hashes are unavailable. Use the [Wave 11 research log](RESEARCH_LOG.md) for measured contrasts and selection limits. The [runner guide](../kora_v27/README.md) describes the implemented schedules and tests.

**Status:** design document. Compute used: 0% GPU, 0 cloud CU. Every probe ran on the CPU-only virtual environment (torch 2.8.0+cpu, CUDA and HIP disabled, 2 intra-op threads, 1 inter-op thread, Windows IDLE priority class) while Stage 2B kept the RX 7900 XTX.
**Date:** 2026-12-25
**Inputs (read-only):** `kora_v26_local/run_w10_s2_256m/V25_Base.pt`, `kora_v26_local/run_w10_s2_256m/V26_P1_P2_P4_Q4.pt`, snapshots of `run_w10_s1_64m/results.json` and `run_w10_s2_256m/results.json`. The 256M snapshot already contains the Stage 2B control arms `V26_P1_P2_P4`, `V26_J2`, `V26_J3`, `V26_J2_J3` and `V26_J2_J3_P1_P2_P4`.
**Baseline:** Kora v2.5 champion `CUSTOM:c1+h2+h3+h5+n2+n4+g3`: 103,823,888 stored, 56,637,968 active, 119,826,562 matrix FLOPs/token (119,924,866 with Canon), KV 12,582,912 + 262,144 B at 1K.

---

## 0. Summary

### 0.1 Forensic findings

1. **Q4 is not the main cause of the Wave 10 flip.** The Stage 2B control arm `V26_P1_P2_P4` (no Q4) loses **+0.00457** Mix at 256 MiB (CI [+0.00348, +0.00568]). The full stack loses +0.00567, so Q4 adds only about +0.0011, but it costs 47% of throughput (35.1K vs 66.2K tok/s).
   - About 80% of the regression sits in P1/P2/P4, and it lives in the LM-only term (en base +0.0080, code base +0.0166).
   - In-situ, the V26 model leans on the P2 bridge (+0.0031 when removed) and on P4 (+0.0009).
   - **P2 is the prime suspect:**
     - it is the only P-arm that writes into `h_lm` (21% relative norm);
     - its weight decay is 0;
     - of P1/P2/P4 it was the only arm whose 64M rare-token BPB was significantly worse (code rare +0.0114).
   - Single-arm 256M runs are needed to confirm (Section 14, Stage A0).
   - Under J2+J3 the P1/P2/P4 set still costs about +0.0011: `V26_J2_J3_P1_P2_P4` +0.00103 vs `V26_J2_J3` −0.00004.
   - **The only Wave 10 survivor at 256M is the optimizer-side J3:** −0.00406 [−0.00449, −0.00351], negative in every domain. J2 flips on its own (+0.00222) and cancels J3 when combined.
2. **Three V25 components are dead or nearly dead at 256 MiB.** Together they hold **6.1M always-active parameters (10.8% of active)**:
   - **SharedSemBank:** gates 0.000/0.000/0.004; removing all 3 readers costs +0.00002.
   - **Trigram half of SkipHashEngram:** 4.19M parameters; zeroing all 3 trigram copies costs +0.00095, against +0.01296 for the 3 bigram copies.
   - **L10 Engram site:** +0.00041.
3. **The memory is noisy, and the gate knows it.** Forcing the L1 Engram gate open costs **+0.01355**, the same as deleting the whole site (+0.01357). In V25, 83% of tokens see a gate below 0.5.
4. **Capacity is load-bearing only deep in the network:**
   - routed experts: +0.0015 at L3 vs +0.0269 at L9;
   - dense FFN: +0.0040 at L1 vs +0.0382 at L11;
   - attention: L8/L9/L11 are worth +0.052 to +0.087.
5. **The deep attention write is pinned at its ceiling.** The mHC2 attention write `w0 = 2σ(·)` sits at exactly **2.000** at L9 and L10, and at 1.86 to 1.96 at L3, L8 and L11.
6. **Where the loss sits.** Novel word-initial tokens (word-initial and not in context) carry **56% of en bits and 72% of cosmo bits**, at 8.3 and 6.3 bits/token. Copy-able tokens contribute little to en/cosmo; code is the exception.

### 0.2 Challengers

| Rank | Arm | Mechanism (one line) | Δ stored / active | Δ FLOPs | ΔKV | Kernel work | Why it should not flip | Prior on ΔMix @256M |
|---|---|---|---|---|---|---|---|---|
| 1 | **W1_SemRecycle** | Delete the dead SharedSemBank. Its FLOPs become 830 FFN units at L10/L11; its parameters become bigram-table rows (modulus 65,536 → 81,320) | 0 / 0 | **−512** | 0 | `engram` modulus argument (3 lines); SemBank calls removed | Removes a module that is closed with σ′ ≈ 0. Adds pure capacity to the most load-bearing layers. No new scalars | −0.001 … −0.003 |
| 2 | **W3_BigramDensity** | Re-key the 4 nearly dead table-1 slots (3 trigram + duplicate skip) as 4 more independent bigram hash copies | 0 / 0 | 0 | 0 | 4 address lines in `engram` | Keys only. Collision noise grows with distinct bigrams seen, so the benefit grows with tokens | −0.001 … −0.004 |
| 3 | **W2_WriteCeiling** | Attention-branch mHC2 write ceiling 2 → 4, value- and slope-matched at z = 0 | 0 / 0 | 0 | 0 | Per-launch constants in the HC kernel (fwd + bwd) and Triton mHC2 | First-order identical to V25 until a write saturates. The deviation grows only as V25's ceiling binds. Bounded at 4 | −0.001 … −0.003 |
| 4 | **W4_MoEDepthShift** | MoE sites L2-L9 → L4-L11 (dense L0-L3). Same 8 sites, same (12, 576, 512) contract; production already has no dense tail | 0 / 0 | 0 | 0 | Site list only | Placement only. Moves stored capacity from the least-relied routers (margin 0.31-0.35) to the most-relied layers | −0.001 … −0.004 (high variance) |
| 5 | **W5_DenseTilt** | Move 512 dense units from each of L0/L1 to each of L10/L11 | 0 / 0 | 0 | 0 | Widths only | Placement only. Deep units carry 5-10× more in-situ load per unit | −0.0005 … −0.003 |

The ledgers are disjoint: the full stack W1+W2+W3+W4+W5 is exactly 0 / 0 params, −512 FLOPs, 0 B KV (Section 12). None of the arms adds a learned control scalar, writes copy information into the LM state, subtracts inside the trunk, or replaces a HIP path with PyTorch code.

---

## 1. Probe Setup and Validation

- **Isolation:**
  - CUDA, HIP and ROCR device lists empty; `torch.set_num_threads(2)`; `torch.set_num_interop_threads(1)`; the IDLE priority class was verified (64).
  - No `.pyc` files were written (`-B`, `PYTHONDONTWRITEBYTECODE=1`).
  - Checkpoints were memory-mapped with `weights_only=True`.
- **Model reconstruction:**
  - `build_v26_model(arm)` plus `load_state_dict(strict=False)`; both checkpoints load with no missing or unexpected keys.
  - V25 has exactly 103,823,888 parameters.
- **Instrumented forward:** a batch-1, isolated-window replica of `_v26_model_features` (including DualCopyDocV26 with P4 and the P2 bridge) matches `Model.nll` bit-exactly (max diff 0.0) on both checkpoints.
- **CPU vs GPU parity** (full validation windows, `score_documents` windowing with a 1-token carry):

| Domain | V25 CPU | V25 GPU | V26 CPU | V26 GPU |
|---|---|---|---|---|
| en | 1.23081 | 1.23084 | 1.23590 | 1.23593 |
| cosmo | 0.85107 | 0.85107 | 0.85437 | 0.85436 |
| code | 0.72501 | 0.72506 | 0.73458 | 0.73462 |
| Mix (0.45/0.30/0.25) | 0.99044 | 0.99046 | 0.99611 | 0.99613 (base + bootstrap Δ) |

- **Natural pass (telemetry):**
  - all en/cosmo/code validation windows; wiki subsampled to 2 windows per document;
  - attention statistics on about 16 documents per domain; logit lens on about 24 documents.
- **In-situ ablations:**
  - Subset: 96 windows (40 en, 40 cosmo and 16 code documents, first 1,024-token window each), 69,337 tokens, paired per-token.
  - CIs: 95%, from 1,000 per-document bootstrap draws.
  - Subset baselines: V25 Mix 1.01686, V26 Mix 1.02406. First windows carry less context than the full evaluation, so absolute values are higher; deltas are paired.
- **Caveat that governs everything below:** an in-situ ablation measures how much the *trained* network relies on a component. It is not the counterfactual value of training without it.
  - It identifies dead weight reliably (reliance ≈ 0).
  - It ranks load-bearing parts.
  - It cannot prove that a relied-upon part is harmful. Attribution of the Wave 10 flip uses the Stage 2B control arms for that.

---

## 2. Where the Loss Sits (V25_Base, natural pass)

Shares are fractions of total bits in the domain; copy gain is the base → mixture change in bits.

| en (1.23081; base 1.27498) | tokens | bits share | bits/token | λ (copy) |
|---|---|---|---|---|
| word-initial | 61.2% | 76.3% | 6.25 | 0.119 |
| **word-initial and novel** | 33.9% | **56.3%** | **8.33** | — |
| novel (not in context) | 46.9% | 67.1% | 7.18 | 0.075 |
| in context, not induction | 34.4% | 27.3% | 3.99 | 0.103 |
| in context and induction | 18.7% | 5.5% | 1.48 | 0.368 |
| rank ≥ 4K | 17.1% | 26.9% | 7.86 | 0.159 |
| p_max < 0.1 | 16.5% | 27.0% | 8.20 | — |

- **cosmo** (0.85107; base 0.87324):
  - word-initial tokens hold 85.0% of bits;
  - word-initial and novel tokens are 46.4% of tokens and **72.4% of bits**, at 6.29 bits/token;
  - in context but not induction: 17.5% of bits, λ 0.052.
- **code** (0.72501; base 0.81210; copy gain −0.087 bpb):
  - induction tokens are 47.6% of tokens but 12.2% of bits (λ 0.601);
  - in context but not induction: 28.8% of bits (λ 0.198);
  - novel tokens: 59.1% of bits.
- **Per-token oracle switch** between base and pure copy: en 1.1444, cosmo 0.8124, code 0.6400.

**Reading.** 75% of the Mix (en + cosmo) is dominated by first tokens of words that have not appeared in the window. That is LM capacity (knowledge and syntax), not copying. Wave 11 therefore spends its budget on capacity placement and on denoising the n-gram memory. Code keeps its copy machinery untouched.

---

## 3. Component-by-Component (telemetry + in-situ reliance, V25_Base)

### 3.1 mHC2 bus geometry and the write ceiling

| L | cos(x0,x1) | rms x0 | rms x1 | HC0 (attn) a / w0 / w1 | HC1 (FFN) a / w0 / w1 | attn_rel | ffn_rel |
|---|---|---|---|---|---|---|---|
| 0 | 0.995 | 0.08 | 0.08 | 0.677 / 0.712 / 0.954 | 0.531 / 0.128 / 0.012 | 17.9 | 220 |
| 1 | 0.678 | 3.82 | 0.33 | 0.480 / 0.433 / 0.003 | 0.098 / 0.044 / 0.004 | 1.18 | 18.8 |
| 2 | 0.581 | 4.15 | 1.08 | 0.338 / 0.334 / 0.117 | 0.146 / 0.032 / 0.001 | 0.90 | 39.7 |
| 3 | 0.457 | 5.66 | 1.48 | 0.889 / **1.862** / 0.021 | 0.014 / 0.045 / 0.003 | 1.16 | 27.1 |
| 4 | 0.554 | 12.1 | 1.79 | 0.385 / 0.551 / 0.303 | 0.038 / 0.072 / 0.001 | 0.37 | 14.5 |
| 5 | 0.277 | 15.4 | 2.73 | 0.482 / 0.870 / 0.407 | 0.067 / 0.118 / 0.002 | 0.28 | 8.9 |
| 6 | 0.280 | 21.1 | 3.37 | 0.896 / 1.217 / 0.463 | 0.081 / 0.169 / 0.007 | 0.24 | 6.0 |
| 7 | 0.372 | 28.9 | 4.24 | 0.886 / 1.690 / 0.497 | 0.072 / 0.233 / 0.000 | 0.21 | 4.2 |
| 8 | 0.386 | 39.0 | 5.38 | 0.614 / **1.963** / 1.133 | 0.055 / 0.319 / 0.000 | 0.16 | 3.2 |
| 9 | 0.384 | 52.2 | 7.85 | 0.738 / **2.000** / 1.413 | 0.054 / 0.264 / 0.003 | 0.14 | 2.9 |
| 10 | 0.347 | 65.8 | 11.5 | 0.753 / **2.000** / 1.017 | 0.055 / 0.514 / 0.070 | 0.10 | 0.95 |
| 11 | 0.498 | 77.0 | 15.0 | 0.818 / **1.867** / 1.250 | 0.117 / 0.644 / 0.140 | 0.14 | 0.66 |

- **Roles:**
  - The FFN reads x1 (a ≤ 0.15) and writes x0 only (w1 ≤ 0.007 up to L9).
  - From L6 on, attention reads mostly x0 (a 0.61 to 0.90) and writes both streams.
  - Mixing is near identity from L2 on (p 0.92 to 0.998), except at the first and last FFN (p 0.45 and 0.62).
- **Two opposite saturations:**
  - Early FFN outputs are 18 to 220 times the stream and get squashed by w0 ≈ 0.03 to 0.13. That is the lower end, which σ can reach without a bound.
  - Deep attention writes hit the hard ceiling of 2. `hc.proj` sits in AdamW `matrix` (wd 0.03), not in the control group, so the pin is a persistent gradient pushing against weight decay, not drift. Attention output matrices are NorMuon-normalised (equilibrium norm), so the HC write is the only volume knob the deep attention has.
- **V26 contrast:**
  - Streams collapse toward each other (cos 0.63 to 0.93 at L2-L9, 0.932 at L3).
  - rms x0 becomes non-monotonic: 27.7 at L3 → 22.1 at L4, and 55.5 at L6 → 36.8 at L7. This is Q4's in-trunk subtraction.
  - Intermediate logit lens is worse at every layer: en L10 1.863 vs 1.445.

### 3.2 SkipHashEngram: sites and slots

| Ablation (V25) | ΔMix | CI95 | Ablation (V26) | ΔMix |
|---|---|---|---|---|
| all memory off | +0.01620 | [+0.01461, +0.01773] | all memory off | +0.01780 |
| L1 site off | +0.01357 | [+0.01228, +0.01497] | L1 site off | +0.01290 |
| **L10 site off** | **+0.00041** | [+0.00022, +0.00062] | L10 site off | +0.00175 |
| table 0 slot 0/1/2 (exact bigram copies) | +0.00246 / +0.00254 / +0.00267 | | slot 0/1 (exact bigram) | +0.00203 / +0.00207 |
| table 0 slot 3 (skip a,z) | +0.00033 | | **slot 2 (κ-bigram, P1)** | **+0.00493** |
| table 1 slots 0/1/2 (trigram copies) | +0.00017 / +0.00014 / +0.00024 | | table 1 trigram copies | +0.00023 / +0.00017 |
| table 1 slot 3 (duplicate skip) | +0.00013 | | κ-trigram / gap-3 skip (P1) | +0.00052 / +0.00011 |
| **3 bigram copies jointly** | **+0.01296** | [+0.01177, +0.01424] | | |
| **3 trigram copies jointly** | **+0.00095** | [+0.00050, +0.00144] | | |
| both skip slots | +0.00060 | | | |
| **L1 gate forced to 1** | **+0.01355** | [+0.01235, +0.01481] | | |
| L10 gate forced to 1 | +0.00000 | (already pinned) | | |

- **Gates:**
  - L1: mean 0.289, and 82.7% of tokens are below 0.5.
  - L10: 1.000 for every token.
  - In V26 the L1 gate is open (0.992): P1's κ-bigram slot makes the memory trusted.
- **Relative update:** 0.270 at L1, 0.032 at L10.
- **Rows:** all trained, per-slot row RMS 0.60 to 0.69.
- **The bigram half is the Engram.**
  - The trigram half (table 1: 4 × 65,536 × 16 = 4,194,304 parameters) is nearly inert in both independently trained models.
  - The three bigram copies are super-additive: +0.0077 as single slots vs +0.0130 jointly. Multi-hash redundancy is doing real denoising.
  - Opening the gate everywhere is as bad as removing the site. For most tokens the summed hashed vector is noise that the gate must suppress.

### 3.3 SharedSemBank (L3/L6/L9)

- Gates are 0.0000 / 0.0001 / 0.0040; relative updates are 0.0000 / 0.0000 / 0.0004.
- In-situ: reader L3 +0.00000, L6 −0.00000, L9 +0.00002, all three +0.00002 [+0.00000, +0.00005]. V26 is identical (+0.00000).
- The bank itself is healthy:
  - slot-usage perplexity is 1,786 to 2,697 of 4,096 per head;
  - 96% to 100% of slots are used;
  - the query/out norms (60 to 77) sit at the NorMuon equilibrium.
- The gates learned to close. Gate bias is −0.55, but |w_z| of 2.2 to 3.4 drives the logits far negative, and at σ ≈ 0 they receive no gradient. They cannot reopen at any horizon.
- F0 (pre-H2/H5) still had L6 0.114 and L9 0.411 at 256 MiB. The H2/H5 champion closed them, and the champion won anyway.
- **Cost:** 1,860,111 parameters (bank 1,069,056 + 3 × 263,685 readers) and 1,700,352 FLOPs/token, plus the PyTorch-side `Product`/`Select`/`WeightedRead` autograd functions of `semantic_pass3.py` on the Pass 3 path.

### 3.4 DepthRoute, value residual, G3

- **DepthRoute** null weights by layer: 0.686, 0.755, 0.329 (reads c3 0.645, relative change only 0.028), 0.772, 0.955, 0.815, 0.933, 0.951, 0.910, 0.997, 1.000.
  - It does work only at L1/L2 (reads c0 with 0.31/0.25; relative change 0.42/0.30) and at L4 (0.20).
  - Identity logits grow with training: L11 is 3.16 at 64M and 5.34 at 256M (control group ×8, wd 0).
  - All DepthRoute reads off: +0.910. The trunk cannot run without its early reads.
- **Value residual off** (`value_logits = −30`): +0.0862.
- **G3** in-situ off: **+0.01138** [+0.01050, +0.01224]. λ grew from [0.025, 0.012, 0.006] at 64M to [0.064, 0.019, 0.080] at 256M, and β from 0.612 to 0.686. G3 is the one v2.5 component that visibly gains with training length.
- **Frozen late-tap probe:** I fitted extra G3 taps c10/c11 on even documents and tested on odd ones.
  - LM-only Mix improves by −0.0006 to −0.0007.
  - The full mixture is +0.00006 to +0.00115, because the pointer's queries/keys read the same state.
  - Extending G3 is therefore not promoted (Section 13).

### 3.5 CanonConv lag spectrum

- Attention-branch Canon is lag-0 dominated (energy 0.89 to 0.97; L8 lag-1 0.216). The FFN branch uses lag 1 (0.10 to 0.26 at L0-L9), and lags 2/3 are ≤ 0.05.
- This lag-0 dominance is not dead weight. Zeroing lags 1-3:
  - attention branch only: **+0.162**;
  - FFN branch only: +0.090;
  - both: +0.482.
- The small lag energies are load-bearing, so Canon is not a recycling source.

### 3.6 GQA 8/4 heads and per-layer attention

- **L0:** all 8 heads are broad bag-of-words heads (entropy 5.14 to 5.34 nats, far-256 mass 0.39 to 0.43, near-8 mass 0.06 to 0.08). Yet L0 attention off costs **+0.168**: it is the context summary.
- **Previous-token heads:** L4h0 0.61 (near-8 0.87), L7h3 0.44 (0.88), L7h2 0.34, L6h7 0.30 (0.85), L5h7 0.27.
- **Sinks:** ≤ 0.08 everywhere.
- **Per-layer attention off:**

| L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| +0.168 | **+0.0024** | **+0.0048** | +0.041 | +0.0085 | +0.021 | +0.020 | +0.021 | +0.056 | +0.052 | +0.028 | +0.087 |

- L1/L2 attention is nearly unused, but its KV cannot be recycled under ΔKV = 0.
- The deep layers L8, L9 and L11 are among the most load-bearing parts of the network, and their writes are the ones pinned at the ceiling (Section 3.1).

### 3.7 ReLU² MoE: shared vs routed (12 × 576 top-2)

| L | routed off | shared off | router top-1 / margin | load CV | shared_ms / routed_ms |
|---|---|---|---|---|---|
| 2 | +0.0032 | +0.0015 | 0.705 / 0.350 | 0.135 | 1,686 / 5,663 |
| 3 | **+0.0015** | +0.0007 | 0.690 / **0.311** | 0.194 | 1,691 / 5,177 |
| 4 | +0.0069 | +0.0011 | 0.749 / 0.473 | 0.098 | 1,473 / 7,851 |
| 5 | +0.0115 | +0.0012 | 0.758 / 0.436 | 0.140 | 627 / 4,981 |
| 6 | +0.0137 | +0.0017 | 0.780 / 0.497 | 0.123 | 693 / 4,310 |
| 7 | +0.0150 | +0.0016 | 0.759 / 0.482 | 0.140 | 637 / 3,933 |
| 8 | +0.0198 | +0.0035 | 0.753 / 0.483 | 0.175 | 1,092 / 3,862 |
| 9 | **+0.0269** | +0.0026 | 0.780 / 0.500 | 0.160 | 1,218 / 6,693 |

- All routed off: +0.396 (super-additive). All shared off: +0.034.
- **Dense FFN off:** L0 +0.0071, L1 +0.0040, **L10 +0.0192, L11 +0.0382**.
- No dead units anywhere (ReLU² active fraction 0.30 to 0.42; 0 of 6,912 expert units dead per layer).
- **Per unit of width**, in-situ reliance per 1,000 units:

| Layer type | Layers | Reliance per 1,000 units |
|---|---|---|
| Dense head | L0 / L1 | 3.1 / 1.7 |
| Shared | L2-L9 | 0.6 to 3.2 |
| Dense tail | L10 / L11 | 8.5 / 16.9 |

  Routed experts show the same depth gradient: it rises from L3 to L9 at every step (×18), and only L2 sits above L3.

### 3.8 DualCopyDoc: Head 0 vs Head 1

| Ablation | V25 ΔMix | V26 ΔMix | Where the loss lands (V25 en) |
|---|---|---|---|
| pointer off | +0.0539 (code +0.105) | +0.0647 | induction +0.033, in-context-only +0.028 |
| remove head 1 (π0 = 1) | **+0.0143** | +0.0134 | in-context-only **+0.0118**, novel +0.0085 |
| remove head 0 (π0 = 0) | **+0.0112** | +0.0074 | induction **+0.0142** |

- Head 0 is the induction head (β1 1.71 → 1.37 from 64M to 256M).
- Head 1 abandoned the match predicates (β1 0.28 → 0.08, β2 0.43 → −0.04) and became the semantic-recall head for in-context but not induction tokens.
- Both heads are load-bearing, so merging them is self-killed (Section 13).

---

## 4. What Caused +0.00567 at 256 MiB

### 4.1 Attribution by the Stage 2B control arms

| Arm (256 MiB, 5,368 steps) | ΔMix | CI95 | en | cosmo | code | wiki | tok/s |
|---|---|---|---|---|---|---|---|
| V26_P1_P2_P4_Q4 | +0.00567 | [+0.00457, +0.00673] | +0.0051 | +0.0033 | +0.0096 | +0.0033 | 35,055 |
| **V26_P1_P2_P4** | **+0.00457** | [+0.00348, +0.00568] | +0.0047 | +0.0022 | +0.0072 | **+0.0088** | 52,440 |
| V26_J2 | +0.00222 | [+0.0012, +0.0033] | +0.0023 | −0.0002 | +0.0049 | +0.0012 | 58,636 |
| V26_J1_J2_J3 | +0.0008 | [−0.0003, +0.0020] | +0.0007 | −0.0006 | +0.0027 | +0.0023 | 65,788 |
| V26_J1_J2_J3_P1_P2_P4_Q4 | −0.00018 | [−0.0015, +0.0012] | −0.0003 | −0.0028 | +0.0032 | +0.0002 | 34,921 |
| **V26_J3** | **−0.00406** | [−0.00449, −0.00351] | −0.0045 | −0.0040 | −0.0035 | −0.0057 | 65,374 |
| V26_J2_J3 | −0.00004 | [−0.0012, +0.0012] | −0.0005 | −0.0023 | +0.0034 | −0.0006 | 64,763 |
| V26_J2_J3_P1_P2_P4 | +0.00103 | [−0.0002, +0.0022] | +0.0007 | −0.0017 | +0.0049 | +0.0055 | 61,503 |

- Q4 accounts for about +0.0011 of the flip.
- P1/P2/P4 together account for +0.0046 on the V25 base, and for +0.0011 on the J2+J3 base. Code and wiki stay positive in both.
- J2 flips on its own and cancels J3.
- J3 (tail polish with gated SWA) is the one Wave 10 arm that holds at 256M, although it kept only 35% of its 64M gain (−0.01176 → −0.00406).

### 4.2 In-situ reliance inside V26_P1_P2_P4_Q4

| Removal | ΔMix | CI95 | Comment |
|---|---|---|---|
| P2 bridge (`h_delta`) | +0.00307 | [+0.00257, +0.00363] | code +0.0065. Relied upon |
| P4 predicates (β3 = β4 = 0) | +0.00086 | [+0.00058, +0.00118] | small |
| Q4 readout → classic G3 (trained λ) | +0.01029 | [+0.00913, +0.01138] | the readout is co-adapted with the GS trunk |
| Q4 readout off + P4 off + no bridge | +0.01416 | | |
| Q4 in-trunk GS off | +0.950 | | the trunk cannot run without it |
| P1 κ-bigram slot | +0.00493 | | the most used Engram slot in V26 |
| P1 κ-trigram / gap-3 slots | +0.00052 / +0.00011 | | inert |

### 4.3 Mechanism and suspects

- **The deficit is in the LM, not in the copy mixture.**
  - en: dBase +0.0080 vs dMix +0.0051;
  - code: dBase +0.0166 vs dMix +0.0096;
  - λ falls (en −0.0099, code −0.0156).
- **Code induction suffers most in the LM-only term:** in-context and induction tokens lose +0.0091 LM-only.
- **Q4's footprint (+0.0011, plus 47% throughput):**
  - stream collapse;
  - worse logit lens at every layer;
  - DepthRoute L3 null weight 0.000 (it reads c3 with weight 1.0, relative change 0.617);
  - depth GS scalars still growing (max 0.19 → 0.35, β_cos 0.58 → 0.985);
  - identity logits at L1-L2 of 2.63 / 2.91 vs V25's 1.45 / 1.53.

  This is the S2 failure mode the kill list predicted.
- **P2 is the prime suspect among P1/P2/P4:**
  - (a) It is the only P-arm with a write into `h_lm` (|h_delta| / |h_lm| = 0.213, v_pr 46-48 vs 16.7), which displaces trunk features.
  - (b) Its weight sits in AdamW with wd = 0.
  - (c) At 64M it was already the only one of P1/P2/P4 with significantly worse rare-token BPB: code rare +0.0114 [+0.0070, +0.0158], Mix rare +0.0025. P1 (−0.0025) and P4 (−0.0041) improved rare BPB.
  - (d) The P1P2P4 loss is largest on wiki (+0.0088) and code (+0.0072), the two domains where the pointer fires most (λ 0.27 / 0.37).
  - (e) G3's late tap flips sign with the bridge present: λ9 = −0.020 vs +0.080.
- **P1 is half inert.** Its gap-3 and κ-trigram slots are dead; its κ-bigram slot is valuable in-situ.
- **P4 is cheap in reliance.** The P1P2P4 arm runs at 52.4K tok/s (−21%) on its PyTorch-side paths.
- **Verdict:** Q4 is confirmed harmful (small loss, large speed cost); P2 is the leading suspect; P1 and P4 are unresolved. Section 14, Stage A0 resolves them with three single-arm 256M runs.

### 4.4 Why the 64M screen failed

Probe-curve gaps (arm − base, Mix probe):

| Steps (64M run) | 274 | 412 | 549 | 686 | 823 | 960 | 1,098 | 1,235 | 1,372 |
|---|---|---|---|---|---|---|---|---|---|
| P1P2P4Q4 @64M | −0.0117 | −0.0130 | −0.0064 | −0.0059 | −0.0070 | −0.0062 | −0.0052 | −0.0047 | −0.0041 |

| Steps (256M run) | 537 | 1,074 | 1,610 | 2,147 | 2,684 | 3,221 | 3,758 | 4,294 | 4,831 | 5,368 |
|---|---|---|---|---|---|---|---|---|---|---|
| P1P2P4Q4 @256M | −0.0068 | −0.0071 | +0.0020 | +0.0049 | +0.0073 | +0.0091 | +0.0066 | +0.0065 | +0.0075 | +0.0086 |
| P1P2P4 @256M | −0.0088 | −0.0041 | +0.0045 | +0.0087 | +0.0073 | +0.0085 | +0.0074 | +0.0075 | +0.0067 | +0.0061 |

- The advantage was already eroding inside the 64M run: the mean gap over the last 30% (−0.0047) is 0.0017 worse than over 40-70% (−0.0064).
- At 256M it crossed zero near 30% of training.
- Of all Wave 10 arms measured at 256M, only the optimizer-side J3 survives. Every architecture arm and every stack containing one flipped or went null.
- The 64M budget (1,372 steps, 16.6M tokens) mostly measures early-training acceleration.
- Section 14 therefore turns 64M into a safety screen and makes 256M the decision stage, with an explicit erosion test.

---

## 5. Design Rules for Wave 11 (from the flips)

1. **No new learned control scalars** (×8 LR, wd 0). H5, J4, P4 and Q4 scalars drift with steps: identity logits 3.2 → 5.3, P4 β3 2.07 → 3.10, Q4 GS 0.19 → 0.35.
2. **Recycle what is dead at 256M; relax what is saturated at 256M.** The effect of such a change is gated by a constraint that tightens with training, which is the opposite of an accelerator.
3. **No copy-to-LM paths and no in-trunk subtraction** (P2, K14, S2, Q4).
4. **Placement over mechanism.** Where evidence is a depth gradient, move existing units; do not add machinery.
5. **Step-0 discipline:**
   - W2 matches V25's write values and slopes at z = 0, so it is identical to first order.
   - The other arms differ only by capacity placement or hash keys.
   - Every arm reports both trajectories (64M and 256M).
6. **Speed:**
   - ≥ 60K tok/s on Pass 3; V25 measures 66.2K.
   - No PyTorch path may replace HIP Depth, Entry, Attention, SquaredExperts or FlashDualCopyDoc.
   - 0 graph breaks on Blackwell sm_120.

---

## 6. Conventions

- **FLOPs:** 2 FLOPs per MAC, matrix products only, dense attention square at T = 1024 (math-SDPA convention). Lookups and pointwise ops count 0.
- **Shared/dense FFN unit:** ±1,024 params, ±2,048 FLOPs. Engram row: 16 params, 0 FLOPs. FoldedNorm fold: −1 param, 0 FLOPs.
- **Census:** active = stored − routed expert weights × 10/12. Routers are active. Engram and SemBank are active, so no transfer between experts and memory can be iso; transfers among always-active modules can.
- **Baseline FLOPs:** 119,826,562 measured (FlopCounterMode). The analytical `v11_costs.analytical` omits N4's 4,096-FLOP `head_ctrl` and reports 119,822,466. All deltas below are exact under both.
- **V25 widths:** (2304, 2304, 1152, 1152, 1152, 1152, 1152, 1152, 1104, 1054, 2256, 2256). MoE sites L2-L9. Per-site experts: 7,084,032 params (up and down 12 × 576 × 512 each, router 12 × 512). FoldedNorm folds: L10 post 19, all others 0. Engram tables: 2 × (4 × 65,536 × 16).

---

## 7. W1_SemRecycle: Delete the Dead Bank, Rebuild Capacity Where the Load Is

### 7.1 Mechanism

- **Delete:** `SharedSemBank` and its readers at L3/L6/L9 (`c.readers = ()`). In `features`, the semantic branch is skipped. The pre-block delta at L3/L6/L9 is then the DepthRoute delta only, which is what the trained V25 effectively computes (reader gates 0.000; reliance +0.00002).
- **FLOPs → FFN:** 830 dense units go into the two most load-bearing FFNs: L10 2256 → **2672** (+416) and L11 2256 → **2670** (+414). New rows of `up` and columns of `down` use FrontierBlock's init rule for the new width.
- **Parameters → bigram rows:** table 0 (3 exact bigram copies + skip) grows from 4 × 65,536 to **4 × 81,320** rows (+63,136 rows). The modulus is per table (`c.bi`), which the PyTorch path already supports (`hash_ngram_seeded(..., self.c.bi, ...) + slot * self.c.bi`). Table 1 stays at 65,536.
- **Exact parity:** the L10 post FoldedNorm goes from 19 folds to 4 (+15 gains).

### 7.2 Why it should work

- The bank is worth +0.00002 in-situ in both 256M models, and its gates sit at σ ≈ 0 with no gradient. Nothing in V25 can make it useful later.
- L10/L11 dense units carry 8.5 / 16.9 reliance per 1,000 units, against 0.6 to 3.2 for everything at L0-L9. The recycled compute lands where the network already routes its knowledge-heavy predictions: novel word-initial tokens are 56-72% of en/cosmo bits.
- The Engram's value is in the bigram half, and its main limitation is noise (gate forced open: +0.01355). Rows reduce bigram collisions by about 19% per subtable and should let the L1 gate open for more tokens.

### 7.3 Ledger (exact)

| Item | Stored | Active | FLOPs/token | KV |
|---|---|---|---|---|
| − SharedSemBank (bank 1,069,056 + readers 791,055) | −1,860,111 | −1,860,111 | −1,700,352 | 0 |
| + 830 FFN units (L10 +416, L11 +414) | +849,920 | +849,920 | +1,699,840 | 0 |
| + 63,136 table-0 rows (4 × 15,784; modulus 81,320) | +1,010,176 | +1,010,176 | 0 | 0 |
| + 15 unfolded L10 post gains (19 → 4 folds) | +15 | +15 | 0 | 0 |
| **Net** | **0** | **0** | **−512** | **0** |

### 7.4 Leakage

- Nothing cross-position is added. FFN units are per position.
- Engram addresses still depend only on (x_{t−2}, x_{t−1}, x_t), with BOS and MISSING handled as in v2.5.
- The modulus does not touch positions. Future and cross-BOS leakage stay 0.0.

### 7.5 Hardware

- **RX 7900 XTX (Pass 3):**
  - `rocm_ops_pass3.hip`: `address(...)` returns `(h^(h>>13)) % mod` instead of `& 65535`.
  - `engram(...)` takes `bi`/`tri`, and slot offsets become `k*bi` / `k*tri`.
  - `rocm_copy_pass3.static_memory` checks `self.c.tri == 65536 and self.c.bi in (65536, 81320)` (or a bound).
  - The bank's PyTorch-side autograd functions disappear from the step.
  - Expected throughput is ≥ V25. 1.4% of FLOPs move from the bank into two dense GEMMs, and the bank's top-k, gathers and three custom autograd functions disappear.
- **Blackwell sm_120:** static shapes, no graph breaks (fewer ops than V25).
- **KoraFlash:**
  - The semantic stage is dropped from the decode graph.
  - The Engram modulus is a model constant.
  - The L10/L11 FFN widths are per-layer constants.
  - KV is unchanged.

### 7.6 Scale argument

- The bank cannot come back to life at 5,368 steps or at 343K: σ′ ≈ 0, and the gate sits in the ×8/wd-0 control group.
- W1 adds no scalar. Its two sinks (deep FFN units and bigram rows) are pure capacity, and capacity value grows with tokens.
- **Flip risk:** the bank might have helped early, before its gates closed, so W1 can look neutral at 64M. That is why Stage 1 only screens for safety.

### 7.7 Sub-arms and diagnostics

- **W1b (dead sweep):** also delete the L10 Engram site (in-situ +0.00041; P3 showed it has no better home).
  - Removes 66,177 params and 132,352 FLOPs.
  - Adds +64 units at L10 (+65,536 / +131,072), +40 table-0 rows (+640), and 1 more unfold.
  - Net with W1: table-0 modulus 81,330, L10 folds 3, FLOPs −1,792.
- **W1u (placement control):** the 830 units are spread instead over L2-L9 shared (restore 1104/1054 to 1152, then +86 at L4-L9 and +84 at L2/L3 to reach 830). Run it only if W1 is grey.
- **Diagnostics:**
  - L1 gate mean (expect it to rise above 0.29);
  - bigram slot reliance at the end of training;
  - L10/L11 FFN active fraction;
  - tok/s.

### 7.8 Sketch

```python
# W1_SemRecycle (arena). Applied after build_v25_model / build_v26_model on V25 flags.
W1_FFN = {10: 416, 11: 414}            # 830 units = 1,699,840 FLOPs
W1_BI = 81_320                          # table-0 modulus (was 65,536); table 1 unchanged

def apply_w1(m):
    # 1. remove the semantic plane
    m.c = dataclasses.replace(m.c, readers=())
    m.semantic = nn.ModuleDict()
    del m.bank
    # 2. widen the two dense tails (new rows of up / columns of down, FrontierBlock init rule)
    for i, extra in W1_FFN.items():
        grow_ffn(m.layers[i], extra)
    # 3. resize table 0 (fresh N(0, 0.02) rows, as v2.5 initialises all rows)
    m.c = dataclasses.replace(m.c, bi=W1_BI)
    m.memory.c = m.c
    m.memory.tables[0] = nn.Embedding(4 * W1_BI, m.c.mem // 4)
    nn.init.normal_(m.memory.tables[0].weight, std=0.02)
    # 4. exact parity: unfold 15 gains of the L10 post norm (19 -> 4 folded channels)
    _apply_exact_folded_norm(m.layers[10], 4)
```

```cpp
// rocm_ops_pass3.hip, engram kernel: modulus becomes an argument
DEVICE unsigned address(unsigned x, unsigned y, unsigned z, unsigned salt,
                        unsigned mult, unsigned mix, bool tri, unsigned mod) {
    ... // unchanged mixing
    return (h^(h>>13)) % mod;          // was & 65535; identical when mod == 65536
}
// left[4*i+k]  = k*bi  + address(..., bi);    right[4*i+k] = k*tri + address(..., tri);
```

---

## 8. W2_WriteCeiling: Give the Deep Attention a Volume Knob

### 8.1 Mechanism

V25 attention writes use `w0 = 2σ(z0 + 0.2)` and `w1 = 2σ(z1 − 0.2)`, where z0 and z1 are the per-token outputs of `hc[0].proj`. W2 changes **only the attention-branch HyperConnection `hc[0]`** to

```text
w0 = C σ(k0 z0 + b0),   w1 = C σ(k1 z1 + b1),   C = 4
σ(b) = 2σ(c)/C  and  k = (1 − σ(c)) / (1 − 2σ(c)/C)  for c = +0.2 (w0), −0.2 (w1)
b0 = −0.969817, k0 = 0.620848;   b1 = −1.236287, k1 = 0.709539
```

- These constants were verified numerically. At z = 0 both the value (1.099668 / 0.900332) and the slope (0.495033) equal V25's exactly.
- At initialisation the write logits are small (`proj` std 0.003 on a unit-RMS 1,024-vector gives |z| ≈ 0.1). Writes therefore differ from V25 only at second order (< 0.1%), and first-order training dynamics are identical. With C = 2 the code path reduces to V25 bitwise.
- At z = 6, V25 gives 1.996; W2 gives 3.76.
- The FFN branch `hc[1]` keeps (C, k, b) = (2, 1, ±0.2): it is not saturated, and its early writes live at the lower end.

### 8.2 Why it should work

- `w0` is 2.000 for every token at L9 and L10, and 1.86 to 1.96 at L3, L8 and L11.
- Those layers' attention is among the most load-bearing in the network. Removing it costs L9 +0.052, L10 +0.028, L3 +0.041, L8 +0.056 and L11 +0.087.
- Attention output matrices are NorMuon-normalised, and the per-head output gate is a selector (means 0.40 to 0.68, not saturated). The HC write is therefore the only free gain on the deep attention path, and it sits at a hard bound. The x0 stream grows 1.35× per layer (rms 3.8 → 77), so deep writes are increasingly diluted (attn_rel 0.10 to 0.14).
- With C = 4 the slope at w = 2 is 0.62 (w0) and 0.71 (w1) instead of about 0. The gradient that is currently wasted against the ceiling becomes usable.

### 8.3 Ledger

| | Stored | Active | FLOPs | KV |
|---|---|---|---|---|
| constants only | 0 | 0 | 0 (pointwise) | 0 |

### 8.4 Leakage

Per-token controls from a per-token projection, exactly as in V25. Nothing cross-position changes.

### 8.5 Hardware

- **Pass 3, `rocm_ops_pass3.hip`:**
  - **Forward** (lines 983-984):

    ```cpp
    ctrl[2*rows+i] = cap*sigmoid(k0*rnd(logits[2]) + b0);
    ctrl[3*rows+i] = cap*sigmoid(k1*rnd(logits[3]) + b1);
    ```

  - **Backward** (the `prob` / `dv` loop near line 1049):

    ```cpp
    prob = ctrl[k*rows+i]*(k<2 ? 1.f : 1.f/cap);
    dv   = ... dc[k*rows+i]*(k<2 ? 1.f : cap*(k==2 ? k0 : k1));
    ```

  - The attention and FFN branches are separate launches (Canon 0 vs Canon 1), so (cap, k0, b0, k1, b1) are passed per launch.
  - Cost: 0%.
- **Blackwell:** the same constants as `tl.constexpr` in the Triton mHC2 kernels; 0 graph breaks.
- **KoraFlash:** constants of the HC control stage.

### 8.6 Scale argument

- **Gated by saturation.** W2 differs from V25 only after a write logit leaves the linear range. V25 reaches that range by long training, so the arm's deviation grows exactly as the baseline's constraint binds. It cannot buy an early gain that later turns into a loss.
- **Bounded.** The worst case is w = 4 everywhere: one bounded doubling of deep attention gain, with pre-norm reads and the final norm downstream. No exponential parametrisation, no control-group scalar; `hc.proj` stays in AdamW with wd 0.03.
- **Open risk:** a faster x0 growth in deep layers. Stage 0 checks BF16 range (rms x0 at L11 < 256), and Stage 2 tracks the distribution of `w0`.

### 8.7 Sub-arms and diagnostics

- **W2b:** C = 3 (dose response).
- **W2c:** C = 4 on both branches (only if W2 is promoted).
- **Diagnostics:**
  - per-layer `w0` / `w1` means and the fraction of tokens with w0 > 1.9 (V25 at 64M vs 256M establishes how fast the ceiling binds);
  - rms x0 / x1;
  - attn_rel.

### 8.8 Sketch

```python
class HyperConnection(nn.Module):
    def __init__(self, d, cap=2.0):
        super().__init__()
        self.proj = Linear(2 * d, 4, bias=False)
        nn.init.normal_(self.proj.weight, std=0.003)
        s = [1.0 / (1.0 + math.exp(-c)) for c in (0.2, -0.2)]
        sb = [2.0 * si / cap for si in s]
        self.cap = cap
        self.k = [(1.0 - si) / (1.0 - bi) for si, bi in zip(s, sb)]   # (1, 1) when cap == 2
        self.b = [math.log(bi / (1.0 - bi)) for bi in sb]             # (0.2, -0.2) when cap == 2

    def forward(self, streams):
        z = streams.flatten(-2)
        logits = self.proj(F.rms_norm(z, (z.size(-1),), eps=1e-5)).float()
        mixing, read, write0, write1 = logits.split(1, -1)
        p = gate_sigmoid(self, mixing + 3.0)
        a = gate_sigmoid(self, read)
        w0 = self.cap * gate_sigmoid(self, self.k[0] * write0 + self.b[0])
        w1 = self.cap * gate_sigmoid(self, self.k[1] * write1 + self.b[1])
        x0, x1 = streams.unbind(-2)
        return a * x0 + (1.0 - a) * x1, (p, w0, w1)

# W2: for blk in m.layers: blk.hc[0] = HyperConnection(d, cap=4.0) with proj weights copied from init
```

---

## 9. W3_BigramDensity: Re-Key the Dead Trigram Table as More Bigram Hashes

### 9.1 Mechanism

Table 1's four 16-dimensional slots currently hash three trigram copies (a, b, z) and a duplicate skip-bigram (a, z). W3 keeps the table, the rows, the salts, the multipliers, the mixers, the 128-d `mem` layout, both gates and both output projections. It changes only the key of all four table-1 slots to the exact bigram (b, z):

```text
table 0: bigram ×3 (salts 7639 / 29717 / 53411), skip (a, z) (79193)        [unchanged]
table 1: bigram ×4 (salts 9157 / 41611 / 67801 / 95203; own mult/mix)       [was trigram ×3 + skip]
```

The L1 output projection then reads seven independent hashes of the one memory key that carries the Engram's value.

### 9.2 Why it should work

- **The trigram table is inert** in both trained models (V25 joint +0.00095; V26 per-slot ≤ +0.00052). Plausibly, Canon's lag taps on the FFN input (load-bearing, +0.090) give the trunk the local trigram features directly.
- **The bigram copies denoise one another:** single slots +0.0025 each, joint +0.0130.
- **The gate shows noise is the binding problem:** forcing it open costs as much as deleting the site.
- With 7 copies, the coherent bigram component grows roughly with the copy count, and independent collision noise with its square root. The gate should open for more tokens (diagnostic: mean above 0.29).
- **Direction of the killed rebalance:** the killed "bucket rebalance" moved rows *toward* trigrams and lost on a proxy. W3 is the opposite move, backed by in-situ evidence at 256M.

### 9.3 Ledger

| | Stored | Active | FLOPs | KV |
|---|---|---|---|---|
| keys only | 0 | 0 | 0 | 0 |

### 9.4 Leakage

The keys use (x_{t−1}, x_t) only, a subset of the old (x_{t−2}, x_{t−1}, x_t). BOS and MISSING handling is unchanged. Leakage stays 0.0.

### 9.5 Hardware

- **Pass 3:** in `engram(...)`, the four `right[4*i+k]` lines call `address(t, z, 0, salt_k, mult_k, mix_k, false)`. The PyTorch path uses `bi_in` for all `_HASH_SPEC_1` slots. Cost: 0%. The address kernel does the same work.
- **Blackwell:** same.
- **KoraFlash:** the hash specification is part of the model contract; bump its version.

### 9.6 Scale argument

- No new parameters or scalars.
- At larger token counts more distinct bigrams hit each row, so collision noise increases and redundancy is worth more.
- At V = 32,768 the bigram key space is 4× larger, so the effect should be stronger in production.
- **Risk:** trigram memory may matter early, before the trunk learns local features, so the 64M screen can underrate W3.

### 9.7 Sub-arms and diagnostics

- **W3b:** two exact bigram copies plus two κ-bigram copies (V26's most used slot, +0.0049). It is parked until Stage A0 clears P1 at 256M.
- **Diagnostics:**
  - per-slot reliance at the end of training;
  - L1 gate mean and the fraction of tokens below 0.5;
  - eg1-open delta (expect it to shrink).

### 9.8 Sketch

```python
# v25_arms.SkipHashStatic.forward, table 1 only
mem1 = torch.cat(
    [self.tables[1](hash_ngram_seeded(bi_in, self.c.tri, s, m, mx) + slot * self.c.tri)
     for s, m, mx, slot in _HASH_SPEC_1],      # salts unchanged, key (b, z) for every slot
    dim=-1,
)
```

```cpp
// rocm_ops_pass3.hip, engram kernel (dual layout), table 1
right[4*i]   =            address(t,z,0, 9157,1000003,2000000089u,false);
right[4*i+1] =   65536u + address(t,z,0,41611,1000033,2000000099u,false);
right[4*i+2] =  131072u + address(t,z,0,67801,1000037,2000000137u,false);
right[4*i+3] =  196608u + address(t,z,0,95203,1000081,2000000141u,false);
```

---

## 10. W4_MoEDepthShift: Put Routed Capacity Where the Routers Can Use It

### 10.1 Mechanism

- MoE sites move from (2, ..., 9) to **(4, ..., 11)**. Every site keeps the same (12, 576, 512) top-2 dropless contract, the same router, and the same bias balancing.
- Active compute per layer is preserved:
  - L2/L3 become dense **2304** (shared 1152 + 2 × 576 routed-active);
  - L10/L11 become MoE layers with shared **1104** (2256 − 1152).
- Widths: (2304, 2304, 2304, 2304, 1152, 1152, 1152, 1152, 1104, 1054, 1104, 1104).

### 10.2 Why it should work

- **Routed reliance rises with depth:** L2 +0.0032, L3 +0.0015, then strictly rising from L4 +0.0069 to L8 +0.0198 and L9 +0.0269. The L2/L3 routers are the least decisive (margin 0.350 / 0.311 vs 0.47-0.50 at L6-L9; load CV up to 0.194).
- **The deep dense FFNs carry the most load per unit** (+0.0192 / +0.0382), so the knowledge-heavy end of the network should get stored capacity, not only active width.
- **Production alignment.** The production 510M-A160M runs MoE through the last layer (dense L0-L1, MoE L2-L13). The arena's dense tail is an arena-only artefact. W4 also makes every other arena test more representative of production.

### 10.3 Ledger (exact)

| Item | Stored | Active | FLOPs |
|---|---|---|---|
| L2, L3: shared 1152 → dense 2304 (+2 × 1,152 units) | +2,359,296 | +2,359,296 | +4,718,592 |
| L10, L11: dense 2256 → shared 1104 (−2 × 1,152 units) | −2,359,296 | −2,359,296 | −4,718,592 |
| experts + routers: 2 sites move (7,084,032 each) | 0 | 0 | 0 |
| **Net** | **0** | **0** | **0** |

KV is unchanged.

### 10.4 Leakage

Routing is per token, as before. Leakage stays 0.0.

### 10.5 Hardware

- **Pass 3:** configuration only (site list, per-site bias buffers, dispatch plan). SquaredExperts runs per site, so 0%.
- **Blackwell:** static site list.
- **KoraFlash:** per-layer expert tables. Decode cost is unchanged (same 8 sites).

### 10.6 Scale argument

- Placement only, with no scalars.
- Early routers have the least separable inputs at any horizon.
- **Risk:** early MoE may help early training. Stage 2 is decisive.

### 10.7 Sub-arms and diagnostics

- **W4b:** sites (3, ..., 10) (shift by one).
- **Diagnostics:**
  - per-site router margin and load CV;
  - per-layer routed reliance at the end of training;
  - dense L2/L3 active fraction.

### 10.8 Sketch

```python
W4_SITES = (4, 5, 6, 7, 8, 9, 10, 11)
W4_WIDTHS = (2304, 2304, 2304, 2304, 1152, 1152, 1152, 1152, 1104, 1054, 1104, 1104)
# v11_models.Model.__init__: self.sites = W4_SITES; widths(self.name) -> W4_WIDTHS;
# FrontierBlock(c, base, W4_WIDTHS[i], self.routed_width if i in W4_SITES else 0, ...)
# Pass 3 / Blackwell runners read m.sites for dispatch, bias buffers and MoE diagnostics.
```

---

## 11. W5_DenseTilt: Move Dense Width from the Head of the Network to Its Tail

### 11.1 Mechanism

L0 and L1 go from 2304 to **1792** (−512 each); L10 and L11 go from 2256 to **2768** (+512 each). Nothing else changes.

### 11.2 Why it should work

- Removing the whole L0 or L1 FFN costs only +0.0071 / +0.0040 (3.1 / 1.7 per 1,000 units). Their huge outputs are squashed by w0 = 0.128 / 0.044, and DepthRoute re-injects c0 at L1/L2 anyway.
- Removing L10 or L11 costs +0.0192 / +0.0382 (8.5 / 16.9 per 1,000 units).
- L0/L1 keep 1792 units (3.5 d) for the embedding expansion.

### 11.3 Ledger

| Item | Stored | Active | FLOPs | KV |
|---|---|---|---|---|
| −512 units at each of L0 and L1; +512 units at each of L10 and L11 | 0 | 0 | 0 | 0 |

### 11.4 Hardware and leakage

- Widths only: 0% on Pass 3, Blackwell and KoraFlash.
- Per-position FFNs, so no leakage.

### 11.5 Scale argument

- Placement only.
- The deep layers carry the knowledge-heavy novel-word predictions, whose share of the loss rises as easy tokens saturate.
- **Risk:** the early expansion matters more early in training.

### 11.6 Sub-arms and diagnostics

- **W5b:** ±768.
- **Diagnostics:**
  - L0/L1 active fraction;
  - ffn_rel at L0-L2;
  - per-layer FFN reliance at the end of training.

---

## 12. Stacking Ledger (Disjoint)

| Arm | Touches | Stored | Active | FLOPs | KV |
|---|---|---|---|---|---|
| W1 | bank and readers, L10/L11 widths (+416 / +414), table-0 modulus, L10 folds 19 → 4 | 0 | 0 | −512 | 0 |
| W2 | `hc[0]` constants | 0 | 0 | 0 | 0 |
| W3 | table-1 keys | 0 | 0 | 0 | 0 |
| W4 | site list, widths of L2/L3/L10/L11 (±1,152) | 0 | 0 | 0 | 0 |
| W5 | widths of L0/L1/L10/L11 (±512) | 0 | 0 | 0 | 0 |
| **Stack** | | **0** | **0** | **−512** | **0** |

- **Stack widths:** (1792, 1792, 2304, 2304, 1152, 1152, 1152, 1152, 1104, 1054, 2032, 2030).
  - MoE sites L4-L11; readers none; table-0 modulus 81,320; table-1 keys bigram ×4; L10 folds 4; `hc[0]` ceiling 4.
  - Unit total 19,020 = 18,190 + 830.
- **Stack order for Stage 3:** W1 → W3 → W2 → W4 → W5 (by prior × confidence). Require the stack to reach at least 60% of the sum of single-arm gains.

---

## 13. Self-Killed Ideas (analysed this wave and rejected)

| Idea | Decisive reason |
|---|---|
| Extend G3 with late taps c10/c11 | Frozen probe: LM-only −0.0006 to −0.0007, full mixture +0.00006 to +0.00115 (the pointer reads the same state). The v2.5 family already holds the scale-growing backout |
| SoloCopy (merge DualCopyDoc into one 64-d head) | Head 1 is the in-context-only recall head: removing it costs +0.0143 |
| Recycle attention-branch Canon (lag-0 dominated) | Its lags are load-bearing: +0.162 |
| Recycle L1/L2 attention (+0.0024 / +0.0048) | ΔKV must be 0 |
| SemBank repair (gate floor, optimizer regrouping) | Q1/N5/G4/J4 territory; F0 → V25 shows the bank loses to H2/H5 dynamics, and deletion is cleaner |
| Top-1 of 11 experts plus a wider shared expert (exactly iso) | Breaks the (12, 576, 512) dispatch contract; G1-adjacent; no evidence |
| Output-logit soft-cap | Objective-side regulariser of the accelerator type (z-loss/J2 flipped at 256M); 53% of code tokens have p_max ≥ 0.6 |
| Constant input-embedding multiplier | x0/K6-adjacent; DepthRoute already re-reads c0; an inductive bias that training can absorb (flip risk) |
| Median-of-3 collision rejection on bigram copies | Q3-adjacent (collision rejection killed); halves the gradient paths |
| Frequency-ranked exact rows for top bigrams | Data-derived memory index (kill: uncounted training-data compute); needs a hash map in HIP and KoraFlash |
| Move the L1 Engram site to L0 | P3 family (site moves null); the gate would lose L0's context, and gate selectivity is worth +0.0136 |
| Per-subtable Engram gates | Q3-adjacent |
| Write-ceiling on the FFN branch, or an unbounded exp-gain write | The FFN branch is not saturated; unbounded gains drift (control-scalar lesson) |
| Sliding-window heads to free FLOPs | The math-SDPA convention bills the dense square, and the local-layer KV census changes |
| Any κ-class extension (table 1, pointer) | P1/P4 are in the flipped set; wait for Stage A0 |
| Any copy-to-LM path, any in-trunk subtraction | P2 (prime suspect), K14, S2, Q4 |

---

## 14. Verification Protocol (64M → 256M, with an erosion test)

**Stage A0 (before Wave 11, GPU, about 20 min each at 256M):**

- Runs: `P1` alone, `P2` alone and `P4` alone at 256 MiB, seed 4829.
- Purpose: finish the Wave 10 attribution.
- Expected: P2 positive. Any of the three that reaches ΔMix ≤ −0.0010 with CI < 0 joins the Wave 11 base. W3b becomes eligible only if P1 is ≤ 0.
- **Base for Wave 11:** V25, plus J3 if it is adopted on its 256M evidence (−0.00406). J3 is optimizer-side, so every W ledger is unchanged. Each W arm and its control must run on the same base.

**Stage 0 (CPU):**

1. **Census per arm:** exactly 103,823,888 stored and 56,637,968 active; FlopCounterMode FLOPs ≤ 119,826,562 (W1: −512); KV 12,582,912 + 262,144 B.
2. **Step-0 identity:**
   - W2 with C = 2 must reproduce V25 bitwise (a regression test of the reparametrisation).
   - W2 with C = 4 must match V25's step-0 loss to < 1e-3 relative.
   - W1, W3, W4 and W5 must give finite forward and backward passes, with unchanged modules bitwise identical.
3. **Leakage:** `future_max_abs == 0.0` and `cross_bos_max_abs == 0.0` on packed batches, on the PyTorch path and on Pass 3. Check incremental-decode parity.
4. **Kernel parity:**
   - HIP `engram` addresses equal the PyTorch hashes for mod 65,536 and 81,320 (W1) and for the table-1 bigram keys (W3).
   - The HC control forward and backward with W2 constants match PyTorch to < 1e-6 (FP32).
5. **Optimizer ownership:** V25 has 87 NorMuon tensors. W1 removes the 6 semantic `query`/`out` tensors (81); W2-W5 keep 87 (W4 moves stacked expert tensors without changing their count). The memory tables stay in the Sinkhorn group. `hc.proj` stays in AdamW `matrix`.
6. **Throughput smoke:** ≥ 60K tok/s on Pass 3, B6×A2.

**Stage 1 (64 MiB, 1,372 steps, seed 4829): safety only.**

- Kill only on:
  - ΔMix > +0.0030;
  - any domain > +0.0050;
  - NaN or instability;
  - dead experts or dropped tokens;
  - throughput < 60K tok/s.
- Record the probe-gap trajectory.
- Do **not** promote or kill on a small ΔMix. In Wave 10 the 64M winners did not survive, and W1, W3, W4 and W5 can plausibly look neutral early.

**Stage 2 (256 MiB, 5,368 steps, seed 4829): the decision stage for every arm that passed Stage 1.**

- **PROMOTE** if all of the following hold:
  - ΔMix ≤ −0.0010 with paired-bootstrap CI upper < 0;
  - **no erosion:** the mean probe gap over the last 30% of steps is ≤ the mean gap over 40-70% + 0.0005;
  - no domain regresses by more than +0.0020;
  - tok/s ≥ 60K.
- **GREY:** −0.0010 < ΔMix ≤ −0.0004 with no erosion. Replicate at seed 9059; promote if the 2-seed mean is ≤ −0.0006 and both seeds are negative.
- **Probe set:** double the probe-set tokens for Wave 11 runs, or average three adjacent probes. The 64M probe gaps were noisier than the final evaluation (P1: +0.0025 mid-run vs −0.0015 final).

**Stage 3 (stack and horizon):**

- Stack all promoted arms at 256M (with one replicate).
- Then run one **1 GiB** run (about 21.5K steps, 4× the 256M horizon) of the stack against V25 to check that the trajectory keeps its sign beyond the Wave 10 crossover point. Cost: about 70 to 75 minutes each.
- Report wiki, rare-token BPB, decode tok/s, and the per-arm diagnostics of Sections 7-11.

**The erosion test on Wave 10 data:**

- P1P2P4Q4 at 64M: last-30% mean −0.0047 vs 40-70% mean −0.0064. That is +0.0017 > +0.0005, so it is flagged before the 256M run.
- At 256M the test is moot: the gap is positive.

---

## 15. Production 510M-A160M Mapping

Production: 14 layers, d = 768, V = 32,768, 4K context, dense L0-L1 (3,168), MoE L2-L13 (24 × 864 top-2, shared 1,440), SharedSemBank values 65,536 × 128, Static Engram tables [262,144, 64] and [131,072, 64].

- **W1:**
  - At the first production probe (about 5% of WSD), read the semantic gates. If they are below 0.01 (the arena's 256M state), delete the bank (about 8.4M value parameters plus readers; under 1.2% of FLOPs).
  - Reinvest its FLOPs into shared FFN units at L12-L13 (1,536 params and 3,072 FLOPs per unit at d = 768) and its remaining parameters into bigram-table rows (64 params per row).
  - Rebuild the ledger with the production FLOP census.
- **W2:** the same constants (C = 4, k0 = 0.620848, b0 = −0.969817, k1 = 0.709539, b1 = −1.236287) on the attention branch of the Triton mHC2 kernels. The ceiling binds harder at 343K steps than at 5,368.
- **W3:** run the table-1 (trigram) ablation on the first production checkpoint. If it is inert (≤ +0.001), switch table 1 to an independent bigram hash. At V = 32,768, bigram collisions are 4× denser, so the expected value is higher than in the arena.
- **W4:** production already has no dense tail; W4 is the arena check of that choice. If W4 wins, keep the production layout. If it loses, the dense-tail question must be reopened in production before 45B.
- **W5:** tilt the same fraction (22%) from L0-L1 (3,168 → 2,464) into the shared FFN of L12-L13 (1,440 → 2,144).
- **Speed:** W1 removes the product-key shortlist from the decode graph. W2 to W5 are free.
- **Blackwell:** all five are static-shape changes with 0 graph breaks.

---

## Appendix A. Raw In-Situ Ablation Tables

Subset: 69,337 tokens. ΔMix is paired; CI95 is from a 1,000-draw per-document bootstrap. Columns 5-7 are ΔBPB per domain.

### A.1 V25_Base (subset Mix 1.01686)

| Ablation | ΔMix | CI95 | en | cosmo | code |
|---|---|---|---|---|---|
| pointer off | +0.05389 | [+0.04666, +0.06304] | +0.04605 | +0.02320 | +0.10483 |
| head 0 only (remove head 1) | +0.01434 | [+0.01248, +0.01638] | +0.01447 | +0.00378 | +0.02680 |
| head 1 only (remove head 0) | +0.01118 | [+0.00873, +0.01470] | +0.00843 | +0.00405 | +0.02466 |
| G3 off | +0.01138 | [+0.01050, +0.01224] | +0.01305 | +0.00931 | +0.01084 |
| memory off | +0.01620 | [+0.01461, +0.01773] | +0.01812 | +0.01407 | +0.01530 |
| L1 site off | +0.01357 | [+0.01228, +0.01497] | +0.01553 | +0.01158 | +0.01241 |
| L10 site off | +0.00041 | [+0.00022, +0.00062] | +0.00012 | +0.00049 | +0.00085 |
| 3 bigram copies | +0.01296 | [+0.01177, +0.01424] | +0.01532 | +0.01167 | +0.01026 |
| 3 trigram copies | +0.00095 | [+0.00050, +0.00144] | +0.00077 | +0.00077 | +0.00151 |
| both skip slots | +0.00060 | [+0.00032, +0.00088] | +0.00048 | +0.00038 | +0.00106 |
| L1 gate forced to 1 | +0.01355 | [+0.01235, +0.01481] | +0.01446 | +0.01147 | +0.01441 |
| SemBank readers L3/L6/L9 | +0.00002 | [+0.00000, +0.00005] | −0.00000 | −0.00000 | +0.00009 |
| DepthRoute reads off | +0.91042 | [+0.88268, +0.93907] | | | |
| value residual off | +0.08623 | [+0.08061, +0.09213] | | | |
| Canon lags off (all / attention / FFN) | +0.48208 / +0.16171 / +0.09003 | | | | |
| routed off (all) | +0.39628 | [+0.37600, +0.41914] | | | |
| routed off L2 … L9 | +0.00320, +0.00149, +0.00690, +0.01150, +0.01372, +0.01501, +0.01984, +0.02686 | | | | |
| shared off (all) | +0.03411 | [+0.03206, +0.03636] | | | |
| shared off L2 … L9 | +0.00151, +0.00066, +0.00112, +0.00122, +0.00174, +0.00159, +0.00350, +0.00261 | | | | |
| dense FFN off L0 / L1 / L10 / L11 | +0.00713 / +0.00403 / +0.01922 / +0.03818 | | | | |
| attention off L0 … L11 | +0.16787, +0.00244, +0.00477, +0.04117, +0.00852, +0.02059, +0.02002, +0.02119, +0.05559, +0.05205, +0.02771, +0.08716 | | | | |

### A.2 V26_P1_P2_P4_Q4 (subset Mix 1.02406)

| Ablation | ΔMix | CI95 |
|---|---|---|
| no P2 bridge | +0.00307 | [+0.00257, +0.00363] |
| P4 off | +0.00086 | [+0.00058, +0.00118] |
| Q4 readout → classic G3 | +0.01029 | [+0.00913, +0.01138] |
| Q4 readout off + P4 off + no bridge | +0.01416 | [+0.01265, +0.01567] |
| pointer off / head 0 only / head 1 only | +0.06472 / +0.01337 / +0.00743 | |
| G3 off (plain β-readout) | +0.00669 | [+0.00588, +0.00749] |
| Q4 depth GS off | +0.94974 | [+0.91469, +0.98569] |
| memory off / L1 site / L10 site | +0.01780 / +0.01290 / +0.00175 | |
| slots t0s0 … t0s3 | +0.00203, +0.00207, +0.00493, +0.00045 | |
| slots t1s0 … t1s3 | +0.00023, +0.00017, +0.00052, +0.00011 | |
| SemBank readers | +0.00000 | |
| DepthRoute reads off / routed off (all) | +1.25945 / +0.34860 | |

### A.3 Frozen late-tap G3 probe (V25; fit on even documents, test on odd documents)

| Taps (μ10, μ11) | Test LM-only Mix | Test full Mix |
|---|---|---|
| (0, 0) | 1.05449 | 1.00069 |
| (+0.04, 0) | 1.05387 | 1.00093 |
| (0, +0.04) | 1.05380 | 1.00075 |
| (+0.04, +0.04) | 1.05397 | 1.00184 |
