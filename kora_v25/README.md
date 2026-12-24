# Kora v2.5 Unified Dream Portfolio (`G1–G5` + `C1` + `H1–H5` + `N1–N5`)

Self-contained, Stage-0 CPU-verified experimental arena and Colab G4 Blackwell (`RTX PRO 6000 Blackwell`, `sm_120`) tournament package combining all three independent design tracks on top of the frozen **`F0_KoraV2_Freeze`** (`E4_MoE_NoMTP`) baseline:

- **Track G (Probe-Backed Architecture):** `G1_FineMoE18x384`, `G2_NoPEKeyShift`, `G3_DepthBackout`, `G4_LateSemReader`, `G5_Stack`, plus `C1_CanonFast` (`kora_v25_challengers_design.md`).
- **Track H (Zero-Inference-Cost Optimization, Schedule & Dynamics):** `H1_CleanSinkhorn`, `H2_TriMemNorMuon`, `H3_RegAnneal`, `H4_ZeroFloorTailEMA`, `H5_ControlWake`, `H_Stack` (`kora_v25_hydrogen_ideas.md`) — **+0 inference params, +0 inference FLOPs, +0 KV bytes, 0 `kora-rs` runtime changes**.
- **Track N (Original Kora-Native Architecture):** `N1_CrossBus`, `N2_SkipHashEngram`, `N3_OddsRoute`, `N4_DualCopyDoc`, `N5_SemModMOLS`, `N_Stack` (`kora_v25_neon_ideas.md`).
- **Synergy Pairs, Grand Stacks & Dynamic Custom Stacks:** `G1_N3_FineOddsMoE`, `G4_N5_LateSemMOLS`, `G5_H_Stack`, `GN_GrandStack`, `GHN_DreamStack`, plus arbitrary CLI composition via `CUSTOM:<flag1>+<flag2>+...` (for example `CUSTOM:g1+g3+n2+n3+h1+h2+h3+h4`).

---

## 1. Exact Zero-Delta Iso-Cost Contract

Every arm, pair, and stack in this package preserves the exact frozen **`F0_KoraV2_Freeze`** resource budget:

| Resource | Exact Value (All 24 Named Arms & All `CUSTOM:...` Stacks) | Delta vs `F0` |
|---|---:|---:|
| Stored parameters | `103,823,888` | `0` |
| Active parameters | `56,637,968` | `0` |
| Matrix FLOPs / token (`1×16` `FlopCounterMode`) | `1,510,443,040` (`119,826,562` / tok @ 1K) | `+0` |
| Main BF16 KV cache (1K context) | `12,582,912 B` (`12.00 MiB`) | `0 B` |
| CopyDoc BF16 KV cache (1K context) | `262,144 B` (`0.25 MiB`) | `0 B` |
| Causal future / cross-BOS / mid-doc col-0 leakage | `0.0 / 0.0 / 0.0` | exact `0.0` |

### Disjoint Composable Compensation Ledger

| Flag | Added Cost | Disjoint Exact Compensation |
|---|---|---|
| `g1` (`18×384 top-3`) | `+24,576` router params/MACs (expert weights `Δ = 0`) | `L9` shared FFN `−24` units (`−24,576`) |
| `g2` (`NoPE KeyShift`) | `+48` `kshift_theta` scalars | `L11 post` `FoldedNorm(512, 48)` |
| `g3` (`DepthBackout`) | `+4` scalars (`backout_lam[3]`, `backout_beta`) | `L10 post` `FoldedNorm(512, 4)` |
| `g4` (`LateSemReader`) | Moves readers `(3,6,9) → (6,9,11)` | `0` |
| `c1`, `h1`–`h5` | Optimizer / schedule / init / buffers only | `0` |
| `n1` (`CrossBus`) | `+20,480` matrix params/MACs, `+55` scalars | `L8` shared `−20` + `L0 post` `FoldedNorm(512, 55)` |
| `n2` (`SkipHashEngram`) | `2 × [262144, 16]` = `8,388,608` (`Δ = 0`) | `0` |
| `n3` (`OddsRoute`) | `+8` `odds_theta` scalars | `L1 post` `FoldedNorm(512, 8)` |
| `n4` (`DualCopyDoc`) | `+2,048` matrix params/MACs, `+15` scalars | `L9` shared `−2` + `L10 post` `FoldedNorm(512, 15)` |
| `n5` (`SemModMOLS`) | `+153,600` matrix params/MACs, `+48` scalars | `L2–L7` shared `−24` each, `L8 −6` + `L1 post` `FoldedNorm(512, 48)` |

---

## 2. Stage 0 CPU Qualification (`check_v25_cpu.py`, 0% GPU, 0 CU)

Run locally on CPU to reproduce the complete audit (`audit_v25_dream_cpu.json`):

```powershell
python -B -u check_v25_cpu.py
```

Verified invariants:
- **25/25 arms** (all 24 named arms + `CUSTOM:g1+g3+n2+n3+h1+h2+h3+h4`): exact `103,823,888` stored / `56,637,968` active / `dFLOP16 = +0` / `0.0/0.0/0.0` leakage / exhaustive 1-to-1 optimizer ownership / nonzero step-1..2 gradients on every newly introduced parameter (`109/109` on `GHN_DreamStack`).
- **Proof A (`H1_CleanSinkhorn` 12-step replay):** eliminates sparse Engram ghost rows (`7.89× → 1.00×` updated/nonzero-grad ratio) and brings steady-state `tied_vocab` RMS ratio vs AdamW down (`1.37× → 1.05×`).
- **Proof B (`H3_RegAnneal` 0-D buffers):** verifies exact in-place cosine cooldown (`anchor 0.08→0.01`, `static_drop 0.15→0.0`, `ptr_drop 0.10→0.0`) with invariant tensor `data_ptr()`.
- **Proof C (`H4_ZeroFloorTailEMA` + mini `GHN_DreamStack` loop):** verifies exact `0.005` terminal LR floor, FP32 `TailEMA` updates, final 5% bias freeze, and `0` dropped MoE assignments on `18×384 top-3`.
- **Proof D (`N2_SkipHashEngram`):** verifies `8,388,608` params and exact `1.000` active-row `Sinkhorn` RMS on `[262144, 16]` vs `[65536, 64]`.
- **Proof E (`N3_OddsRoute`):** verifies `18/18` router rows receive nonzero zero-sum contrastive gradients (`max_err < 1e-6`) with bounded `scale ∈ (0, 2)`.
- **Proof F (`V25Cache` Parity + `BayesianCopyGuard B3`):** verifies prefill vs token-by-token cache parity (`1.91e-6`) on `G2`, `N4`, and `GHN_DreamStack`, plus exact `B3` regret bounds (`<= 1.0` bit vs Kora, `<= 5.0` bits vs min-16).
- **Proof G (`N5_SemModMOLS` `GF(2^k)` MOLS-2):** exhaustively proves exact bijections on `GF(64)` (`4,096/4,096`, `0x43`) and `GF(128)` (`16,384/16,384`, `0x83`).
- **Proof H (`grouped_mm` ABI + Offline Driver):** qualifies `F.grouped_mm` packing/backward/zero-empty-grad ABI for both `(12, 576, 2)` and `(18, 384, 3)` (`uneven`, `collapsed`, `balanced`) and validates the 20-file remote payload bundle.
- **Proof I (`N1`/`N5` Functional Zero-Init):** proves zero-init identity on matched FFN weights (`1.49e-6` for `N1`, `2.38e-7` with identical slots for `N5`).
- **Proof J (`torch.compile(fullgraph=True, dynamic=False)` on `GHN_DreamStack`):** proves **0 graph breaks** and **exactly 1 compilation** across 4 mutating `H3_RegAnneal` cooldown steps.

---

## 3. Baseline Reference Anchors (`F0_KoraV2_Freeze` / `E4_MoE_NoMTP`)

| Scale | Tokens | Mix BPB | Code BPB | Held-Out Wiki BPB | Repeat-Rare BPB |
|---|---:|---:|---:|---:|---:|
| `64 MiB` (`1,350` steps) | `16.58M` | `1.16410` | `0.90340` | `1.68219` | `0.86885` |
| `256 MiB` (`5,368` steps) | `65.83M` | `0.99609` | `0.73482` | `1.47064` | `0.70766` |
| `512 MiB` (`10,736` steps) | `131.8M` | `0.9350` | `0.6769` | `1.3988` | `0.6512` |

---

## 4. Colab G4 Blackwell Tournament Commands (`run_v25_dream.py`)

`run_v25_dream.py` is **offline by default** (prints the verified bundle SHA-256 and `argv` without touching any network). To execute on an explicitly assigned **idle G4 RTX PRO 6000 Blackwell** runtime (`--reuse-data-from /content/shared_cache_v7`):

### Offline Dry-Run Verification (0 CU)

```powershell
python -B -u run_v25_dream.py --mib 64 --models F0 F0r G1 G2 G3 G4 C1 H1 H2 H3 H4 H5 H_Stack G5
```

### Stage 1A — `64 MiB` Screen: Baseline + Track G + Track H (~6 CU, ~30 min)

```powershell
$ConfigPath = Read-Host "Existing colab CLI config path"
$SessionId  = Read-Host "Existing idle G4 session ID"

$G4 = @(
    "--execute", "--keep-forever",
    "--config", $ConfigPath, "--session", $SessionId,
    "--reuse-data-from", "/content/shared_cache_v7",
    "--batch", "12", "--compile", "--dispatch", "auto"
)

python -B -u run_v25_dream.py @G4 --mib 64 --no-benchmarks --tag dream_s1a_gh_64m `
    --models F0 F0r G1 G2 G3 G4 C1 H1 H2 H3 H4 H5 H_Stack G5
```

### Stage 1B — `64 MiB` Screen: Track N + High-Synergy Pairs & Stacks (~5 CU, ~25 min)

```powershell
python -B -u run_v25_dream.py @G4 --mib 64 --no-benchmarks --tag dream_s1b_n_64m `
    --models F0 N1 N2 N3 N4 N5 G1_N3 G4_N5 N_Stack G5_H GN GHN
```

### Stage 2 — `512 MiB` Grand Finale + All 6 Benchmarks (~15–18 CU)

Assemble the exact winning combination strictly from individually passing arms using `CUSTOM:...` (example below), and confirm against `F0` at full `512 MiB` (`131.8M` tokens) with `ARC-Easy`, `HellaSwag`, `PIQA`, `LAMBADA`, `HumanEval`, and `MBPP`:

```powershell
python -B -u run_v25_dream.py @G4 --mib 512 --benchmarks --tag dream_s2_finale_512m `
    --models F0 H_Stack G5_H GHN CUSTOM:g1+g3+g4+h1+h2+h3+h4+n2+n3
```

### Promotion Gates

- **Stage 1 (`64 MiB`):** `ΔMix <= −0.0020` vs `F0`, paired bootstrap 95% CI upper bound `< 0`, no single domain regression `> +0.0030`, `0` dead experts after warmup, `0` dropped tokens, and `>= 0.95×` `F0` Blackwell throughput (`>= 0.995×` for `H1–H5`).
- **Stage 2 (`512 MiB`):** Confirmed widening or preserved lead `ΔMix <= −0.0040` vs `F0`, equal-wall-clock lead on fixed validation probes, and neutral-or-better accuracy across the 6 downstream benchmarks.
