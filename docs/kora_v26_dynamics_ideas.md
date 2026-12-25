# Kora v2.6 / v3 Zero-Inference-Cost Training Dynamics Breakthroughs (`J1–J5`)

**Status:** Design & forensic mathematical vetting only (0% GPU used, 0 CU spent, zero existing files modified).  
**Date:** 2026-12-25  
**New Baseline (`F0_v25`):** `Kora v2.5` (`CUSTOM:c1+h2+h3+h5+n2+n4+g3`) — `0.99129 Mix BPB` at `256 MiB` (`−0.00551` vs `F0_KoraV2_Freeze` `0.99680`, `p = 1.000`, `CI95 = [−0.00651, −0.00452]`, sweeping 5/5 domains and lifting `LAMBADA +1.06 pp`, `PIQA +0.16 pp`).  
**Target Runtimes:** Local AMD Radeon RX 7900 XTX (`gfx1100`, Pass 2 ROCm, `B6×A2`, `64 MiB` / `256 MiB`) and `510M-A160M` `45B`-token WSD pretraining (`131,072` tokens/step, `~343K`–`361K` steps).  
**Hard Inference Contract:** **+0 stored params (`103,823,888` arena / `502,027,802` 510M No-MTP), +0 active params (`56,637,968` / `151,672,346`), +0 inference FLOPs, +0 KV bytes, 0 `kora-rs` / `KORA2` changes.**

---

## 0. Executive Summary & Wave 9 Empirical Post-Mortem

Wave 9 (`64 MiB` across 24 arms + `256 MiB` across 6 arms in `run_dream_s2a_256m_finale` and `run_dream_s2b_256m_apex_pass2`) proved that zero-inference-cost optimization and regularization dynamics can rival or exceed architectural gains (`H3_RegAnneal` alone delivered **`−0.00330 Mix BPB`** at `256 MiB`: `0.99459 → 0.99129`), while simultaneously exposing **two costly short-horizon traps** (`H1`, `H4`) and **four latent inefficiencies** inside `Kora v2.5`:

1. **The `step 3758` Mystery (`H4_ZeroFloorTailEMA`: `−0.00408` @ `64 MiB` → `+0.00410` regression @ `256 MiB`):** At step `3758` (`70%`), `Apex+H4` (`c1+h2+h3+h4+h5+n2+n4+g3`) hit `1.04590` probe BPB — a full **`−0.00995 BPB`** ahead of `Kora v2.5` (`1.05585`) and **`−0.01890 BPB`** ahead of `F0` (`1.06480`). Yet from step `3758 → 5368`, `Apex+H4` lost that entire lead because `zero_floor=True` slashed final-30% LR integral by **`52.5%`**, `TailEMA` added **`+0.00078..+0.00088 BPB`** of stale-weight lag on **8/8 runs**, and uncoupled `experts.commit()` (`0.025/step`) while router LR collapsed `20×`, exploding `L3` MoE `bias_range` (`[-0.224, +0.289] → [-0.873, +0.485]`) and `cv` (`2.6×`).
2. **Why `H1_CleanSinkhorn` Died (`+0.02814` @ `64 MiB`):** `CleanBalancedNesterov` (`v25_optim.py`) cut `tied_vocab` (`emb.weight`) LR by `23.5%` (`gamma=0.75`), added `wd=0.03` CWD, and applied `grad_norm > 1e-3 * mean` masking to dense softmax gradients on `emb.weight` (`+0.033 BPB` behind already at step `137`), while leaving `N2_SkipHashEngram`'s four distinct `[65536, 16]` subtables coupled in `dim=0` Sinkhorn and erasing rare-ngram momentum (`0.90^k → 0`).
3. **Unfinished `H3` Cooldown (`Kora v2.5` still ends with `0.2489` router churn & constant `mu=0.95`):** `H3` only annealed `dropout` (`0.15/0.10 → 0` finishing at step `T`) and `base_anchor` (`0.08 → 0.01`), leaving `NorMuon` momentum fixed at `0.95` (`20`-step stale lookahead), `z_loss = 1e-4`, and `experts.commit()` / `Semantic.commit()` running at full `0.025` gain against `10×`-decayed router LR.
4. **Incomplete `N2`/`N4`/`G3` Optimizer Ownership (`v25_optim.py`):** `pointer.q.weight` and `pointer.k.weight` (`[64, 512]`) sit unsplit in `NorMuon` despite `N4_DualCopyDoc`'s `(2, 32, 512)` dual-specialist split; `pointer.head_ctrl.weight` (`[4, 512]`) is penalized in `adamw["matrix"]` (`mult=1, wd=0.03`); `pointer.{w_sharp, u_cmp, self_bias_1, qn_w, kn_w}` and `G3` `backout_{lam, beta}` sit at `mult=1` (keeping `n4_w_sharp` stuck near `[-0.011, -0.009]`); and `N2`'s 4 `[65536, 16]` subtables share one coupled Sinkhorn threshold.
5. **Tail-Batch Spike Contamination & `base_anchor` Distortion (`v25_pilot.py`, `v25_arms.py`):** `PackedSchedule` tail batches amplify per-token gradients (`grad_norm` spikes `0.38 → 2.13`), static `clip=1.0` fails to block `2×–3×` spikes from entering `NorMuon`/`AdamW` buffers, and flat `base_anchor` forces `13×` excess softmax gradient onto tokens already copied at `lam ≈ 0.90`.

### Ranked Summary Table (`J1–J5` on Top of `Kora v2.5 = 0.99129 @ 256M`)

All `ΔMix` estimates are conservative design priors relative to **`Kora v2.5` (`0.99129` @ `256 MiB`)**, negative is better. RX 7900 XTX Pass 2 `B6×A2` baseline is `~51.8K–52.5K tok/s` (`~234 ms/step`); `510M-A160M` `45B` WSD runs `~343,323` steps at `131,072 tok/step`.

| ID & Name | Core Mechanism | Prior ΔMix @ `64 MiB` | Prior ΔMix @ `256 MiB` | Train Overhead (`7900 XTX` / `510M`) | Extra Train VRAM (`103M` / `510M`) | `510M` `45B` WSD Verdict |
|---|---|---:|---:|---|---|---|
| **`J1_WakeTaperPhaseLR`** | `25%`-hold Phase-Cosine (`0.25 @ 70% → 0.08`) + decoupled `C1/H5` wakeup taper (`10→2.0`, `8→2.0`) | `−0.0005 … −0.0020` | **`−0.0020 … −0.0045`** | `0.00%` | `0 B` / `0 B` | **CRITICAL** (stops `300K`-step `10×` `canon`/`control` cooking) |
| **`J2_FullCooldownAnneal`** | `H3+`: `dropout → 0` by `95%`, `NorMuon` `mu 0.95→0.85`, LR-coupled MoE/Sem `bias_rate`, `z_loss 1e-4→2e-5` | `−0.0005 … −0.0018` | **`−0.0015 … −0.0038`** | `0.00%` | `0 B` / `0 B` | **ALL-GREEN** (eliminates `bias` explosion & cuts churn) |
| **`J3_TailPolishGatedSWA`** | `85%→100%` tail polish to `0.045` (or WSD `60/40`→`85/15`) + gated `2.5%` CPU-offload SWA (`probe` rollback) | `−0.0005 … −0.0020` | **`−0.0015 … −0.0035`** | `< 0.02%` (`10` async CPU copies) | `0 B` GPU (`+0.39`/`+1.87 GiB` CPU) | **PROVABLY SAFE** (hard `probe(swa) < probe(raw)` gate) |
| **`J4_SubtableDualPtrOpt`** | `N2` `[4,N,16]` isolated lazy-hit Sinkhorn (`tied_vocab` untouched!) + `N4` `(2,32,512)` `NorMuon` + `N4/G3` `control` rescue | `−0.0012 … −0.0035` | **`−0.0018 … −0.0045`** | `< 0.05%` (joins existing `[32,512]` batch) | `0 B` / `0 B` | **STRENGTHENS** (`4×` sparser `510M` `N2` tables need lazy hit-masking) |
| **`J5_AntiSpikeCopyAnchor`** | `ZClip` (`mu + 2.5*sigma` spike filter) + valid-token tail scaling + copy-detached anchor `(1 − 0.75*sg(lam))` | `−0.0003 … −0.0015` | **`−0.0010 … −0.0028`** | `< 0.02%` (scalar EMA) | `0 B` / `0 B` | **HIGH** (stabilizes `1K→2K→4K` & FP8 transitions) |
| **`J_Stack` (`J1–J5`)** | Complete zero-inference-cost `Kora v2.6` dynamics stack | `−0.0025 … −0.0080` | **`−0.0055 … −0.0130`** | **`< 0.1%` net** | **`0 B` GPU** | **ALL-GREEN** (`~0.978–0.986` @ `256M`, `~−0.011..-0.018` vs `F0`) |

---

## 1. Exact Mathematical Post-Mortem of the `step 3758` Mystery

### 1.1 Exact Schedule & Trajectory Comparison (`256 MiB`, `steps = 5368`, `warm = 161`)

In `v25_pilot.py`, `schedule_factor_v25(step, steps, zero_floor)` computes post-warmup progress $u = \frac{t - W}{T - W}$ ($W = 161 = 3.00\%$ at `T = 5368`) and applies:
$$\eta_{\text{F0}}(u) = 0.55 + 0.45\cos(\pi u) \;\in [0.10, 1.00], \qquad \eta_{\text{H4}}(u) = 0.5025 + 0.4975\cos(\pi u) \;\in [0.005, 1.00].$$
The exact deficit between the two curves is $\eta_{\text{H4}}(u) - \eta_{\text{F0}}(u) = -0.095\sin^2(\pi u / 2)$. Comparing the observed `ValidationProbe` trajectories from `run_dream_s2a_256m_finale` (`F0`, `Apex+H4_noArch = c1+h2+h3+h4+h5`, `Apex+H4 = c1+h2+h3+h4+h5+n2+n4+g3`) and `run_dream_s2b_256m_apex_pass2` (`Apex-No34 = c1+h2+h5+n2+n4+g3`, `Kora v2.5 = c1+h2+h3+h5+n2+n4+g3`) reveals the exact mechanics:

| Step (`%`) | `eta_F0` | `eta_H4` | `H4/F0` | `F0` Probe (`dBPB`) | `Apex+H4_noArch` (`dBPB`) | `Apex+H4` (`dBPB`) | `Apex-No34` (`dBPB`) | `Kora v2.5` (`dBPB`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` (`0%`) | `0.00000` | `0.00000` | `—` | `2.71871` | `2.72765` | `2.74594` | `2.74594` | `2.74594` |
| `537` (`10%`) | `0.98847` | `0.98725` | `0.9988` | `1.41386` (`−1.30485`) | `1.40088` (`−1.32677`) | `1.39598` (`−1.34996`) | `1.39586` (`−1.35008`) | `1.39540` (`−1.35055`) |
| `1074` (`20%`) | `0.93344` | `0.92641` | `0.9925` | `1.28675` (`−0.12711`) | `1.27814` (`−0.12274`) | `1.27208` (`−0.12390`) | `1.27325` (`−0.12261`) | `1.27021` (`−0.12518`) |
| `1610` (`30%`) | `0.83871` | `0.82169` | `0.9797` | `1.21243` (`−0.07433`) | `1.20340` (`−0.07474`) | `1.19876` (`−0.07332`) | `1.20206` (`−0.07119`) | `1.20416` (`−0.06605`) |
| `2147` (`40%`) | `0.71380` | `0.68359` | `0.9577` | `1.17159` (`−0.04084`) | `1.15883` (`−0.04457`) | `1.15594` (`−0.04283`) | `1.16394` (`−0.03812`) | `1.16183` (`−0.04234`) |
| `2684` (`50%`) | `0.57185` | `0.52665` | `0.9210` | `1.13198` (`−0.03961`) | `1.12371` (`−0.03512`) | `1.11521` (`−0.04073`) | `1.12296` (`−0.04098`) | `1.12428` (`−0.03754`) |
| `3221` (`60%`) | `0.42762` | `0.36720` | `0.8587` | `1.09704` (`−0.03494`) | `1.08547` (`−0.03825`) | `1.08155` (`−0.03367`) | `1.08966` (`−0.03330`) | `1.08701` (`−0.03727`) |
| **`3758` (`70%`)** | **`0.29613`** | **`0.22183`** | **`0.7491`** | **`1.06480`** (`−0.03224`) | **`1.05055`** (`−0.03492`) | **`1.04590`** (`−0.03565`) | **`1.05777`** (`−0.03189`) | **`1.05585`** (`−0.03116`) |
| `4294` (`80%`) | `0.19121` | `0.10584` | `0.5535` | `1.03992` (`−0.02488`) | `1.03022` (`−0.02034`) | `1.02657` (`−0.01933`) | `1.03678` (`−0.02099`) | `1.03354` (`−0.02232`) |
| `4831` (`90%`) | `0.12341` | `0.03088` | `0.2503` | `1.02350` (`−0.01642`) | `1.01628` (`−0.01393`) | `1.01267` (`−0.01390`) | `1.02076` (`−0.01602`) | `1.01536` (`−0.01818`) |
| `5368` (`100%` raw) | `0.10000` | `0.00500` | `0.0500` | `1.01375` (`−0.00976`) | `1.01220` (`−0.00409`) | `1.00873` (`−0.00394`) | `1.01099` (`−0.00977`) | **`1.00554`** (`−0.00981`) |
| `5368` (`TailEMA`) | `—` | `—` | `—` | `—` | `1.01307` (`+0.00088`) | `1.00950` (`+0.00078`) | `—` | `—` |
| **Natural Mix BPB** | `—` | `—` | `—` | **`0.99680`** | **`0.99995`** (`+0.00315`) | **`0.99539`** (`−0.00140`) | **`0.99459`** (`−0.00220`) | **`0.99129`** (`−0.00551`) |

### 1.2 Four Coupled Physical Causes Behind the Collapse (`3758 → 5368`)

1. **Why `H4` Looked Like a Genius at Step `3758` (`1.04590` vs `1.05585`):**
   Because `NorMuon` (`polar5`) and `BalancedNesterov` force constant unit update norms regardless of gradient SNR, the instantaneous validation loss obeys $\mathcal{L}(t) \approx \mathcal{L}_{\text{bias}}(t) + c\,\eta(t)$ (valley bias plus LR-noise ball proportional to $\eta(t)$). Up to step `3758`, `H4` spent `96.0%` as much cumulative LR as `F0` (`2568.9` vs `2674.8`), while its instantaneous LR at step `3758` had already dropped **`25.1%` lower (`0.22183` vs `0.29613`, matching `F0`'s step `4117`)**, shrinking the constant-norm noise ball and cutting `C1`/`H5` over-excitation (`10×`/`8×` control multipliers) earlier. Both `H4` arms (`Apex+H4_noArch` `1.05055` vs `F0` `1.06480`; `Apex+H4` `1.04590` vs `Kora v2.5` `1.05585`) realized an immediate `−0.010` to `−0.014 BPB` mid-run preview.
2. **Why `H4` Stalled After Step `3758` (`−52.5%` / `−70.2%` LR Integral Starvation):**
   A single cosine decaying to `0.005` has no inflection control: reaching `0.222` at `70%` forces `eta` to crash to `0.106` at `80%`, `0.031` at `90%`, and `0.005` at `100%`. Over `3758 → 5368` (`30%` of training), `F0`/`Kora v2.5` integrated `269.6` effective LR steps (`140.5` in `80%→100%`), whereas `H4` integrated only **`128.1`** (`41.9` in `80%→100%` — **`70.2%` starved!**). Notice that in `4831 → 5368`, `F0` (`−0.00976`), `Apex-No34` (`−0.00977`), and `Kora v2.5` (`−0.00981`) were all still descending steeply at `eta = 0.10`, whereas `H4` stalled at `−0.00394` / `−0.00409` — forfeiting **`0.0139 BPB`** (`−0.03640` vs `−0.05031`) in the final 30%!
   - *Why `64 MiB` (`1,372` steps) Was a Trap:* At `64 MiB`, `1235 → 1372` saw `F0` (`+0.00064`) and `H5` (`+0.00157`) bounce slightly upward from `0.10 * peak` noise on small terminal batches, while `H4` dropped `−0.00335`. At `5,368+` steps (`256M` / `512M` / `45B`), `0.10` noise is tiny compared to the `~140` units of remaining optimization descent.
3. **Why `TailEMA` Regressed on `8/8` Runs (`+0.00046 .. +0.00088 BPB`):**
   At `256M`, `TailEMA` started at step `4562` (`85%`) with `alpha = 8 / (0.04 * 5368) = 0.03726` (`102` updates -> exponential lag $\tau \approx 215$ steps!). Because `Kora` is still descending smoothly at `4562..5368`, averaging weights back toward step `~5150` adds pure optimization bias (`+0.00078..+0.00088` probe penalty across all 3 `256M` runs and `+0.00046..+0.00077` across all 5 `64M` runs) while leaving discrete `experts.bias` and `semantic.b1/b2` matched to step `5368`.
4. **Why `L3/L4` MoE `bias_range` Blew Up Under `H4` (`[-0.224, +0.289] → [-0.873, +0.485]`):**
   In `v25_pilot.py`, `experts.commit()` stepped `bias` at constant `0.025 * tanh(2 * ema)` until `95%` (`step 5099`). When `H4` crushed router LR by `8×–20×` (`80%→95%`), the router froze while `H3_RegAnneal` shifted `L1` Engram dropout (`0.15 → 0`) into `L2/L3`, forcing `L3` `bias_range` to `[-0.873, +0.485]` (`cv` jumped `2.6×`: `0.00064 → 0.00169..0.00191`, `max_mean` `1.00150 → 1.00363..1.00401`). Meanwhile `C1/H5` (`mult=10/8`) kept high relative gain against the decaying trunk (`canon_lag_energy_max` climbed to `0.37554` in `c1+h2+h3+h4+h5`, hurting `cosmo` `+0.00608`). Notice the telling split: **`Apex+H4` still achieved `rare_bpb = 0.69803` vs `Kora v2.5` `0.70370`** (`−0.00567`), proving that a quiet terminal LR (`~0.045`) *is* valuable for `CopyDoc` and `Engram` rare-token precision — **provided** we reach it *without* starving `50%–90%` trunk LR!

---

## 2. Scale-Invariant Schedule Synthesis (`64M → 256M → 512M → 45B WSD`)

Comparing cumulative integrals and 10% milestones at `256 MiB` (`T = 5368`, scaling identically to `1372`, `10736`, and `343323`):

| Schedule Variant (`T = 5368`) | Total Integral | `70%–100%` Integral | `80%–100%` Integral | `50%` | `60%` | `70%` | `80%` | `90%` | `100%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F0` / `Kora v2.5` (`cos → 0.10`) | `2944.4` (`1.000×`) | `269.6` | `140.5` | `0.572` | `0.428` | `0.296` | `0.191` | `0.123` | `0.100` |
| `H4` (`cos → 0.005`) | `2697.0` (`0.916×`) | `128.1` (`−52%`) | `41.9` (`−70%`) | `0.527` | `0.367` | **`0.222`** | `0.106` | `0.031` | `0.005` |
| **`J1` (`25%` hold `→ 0.25@70% → 0.08`)** | **`3037.0` (`1.031×`)** | `265.5` (`98.5%`) | `139.4` (`99.2%`) | `0.560` | `0.338` | **`0.250`** | **`0.208`** | **`0.123`** | `0.080` |
| **`J3a` (`F0` + `85%→100%` polish `→ 0.045`)** | `2929.1` (`0.995×`) | `254.3` (`94.3%`) | `125.2` (`89.1%`) | `0.572` | `0.428` | `0.296` | `0.191` | `0.125` | **`0.045`** |
| **`J1 + J3a` (`J1` + `85%→100%` polish `→ 0.045`)** | **`3032.2` (`1.030×`)** | `260.8` (`96.7%`) | `134.7` (`95.9%`) | `0.560` | `0.338` | **`0.250`** | **`0.208`** | **`0.135`** | **`0.045`** |
| **`J3b` WSD-60/40 (`1.0@60% → 0.045`)** | **`4262.2` (`1.448×`)** | `609.9` (`2.26×`) | `234.6` (`1.67×`) | `1.000` | `1.000` | `0.860` | `0.523` | `0.185` | **`0.045`** |

**Key Property:** `J1 + J3a` hits `0.250` at step `3758` (`70%`, capturing the `1.0459` noise-reduced valley!), stays **above `F0` at step `4294` (`0.208` vs `0.191`) and `4831` (`0.135` vs `0.123`)**, delivers **`+3.0%` higher total LR integral**, and lands cleanly at **`0.045`** (never `0.005`!). In `45B` WSD (`343K` steps), `J1` preserves the `85%` `1.0` plateau while tapering `C1/H5` early, and `J3` shapes the `85%→100%` decay to `0.045` + gated `2.5%` SWA (`~8,583` steps = `1.12B` tokens).

---

## 3. Detailed Specification of `J1–J5` (`Kora v2.6` Dynamics Portfolio)

### 3.1 `J1_WakeTaperPhaseLR` — Two-Phase Mid-Valley LR + Decoupled `C1/H5` Wake-Taper

#### Diagnostic Evidence & Mathematical Formulation
1. **Why `C1` & `H5` Need Decoupling:** In `Kora v2.5`, `C1` (`canon`, `mult=10, wd=0`, `49,152` params) raised `canon_lag_energy_mean` from `0.00278` (`F0`) to `0.13274` (`max = 0.31762`), and `H5` (`control`, `mult=8, wd=0`, `8,595` params) moved `depth_id_logits` from `3.5` to `1.47..1.85` (`L1–L4`) and `4.29..5.44` (`L10–L11`). Both are **wakeup multipliers**. Keeping `mult=10/8` all the way through `256M` (`canon_lag_energy_max = 0.37554` under `c1+h2+h3+h4+h5`) or `300,000` plateau steps in `45B` WSD keeps 4-tap depthwise stencils and 1-row scalar gates running `8×–10×` hotter than AdamW long after initialization inertia is overcome.
2. **Exact Equations:**
   Let $p = t / T \in [0, 1]$ and $w = \max(1, \min(\lfloor T/3 \rfloor, \max(50, \operatorname{round}(0.03\,T)))) / T$.
   - **Global Trunk/Base Envelope (Cosine Arena Mode):**
     $$\eta_{J1}(p) = \begin{cases} t / (wT), & t \le wT, \\ 1.0, & w < p \le 0.25, \\ 0.25 + 0.75\cdot\tfrac{1}{2}\bigl(1 + \cos(\pi\tfrac{p - 0.25}{0.45})\bigr), & 0.25 < p \le 0.70, \\ 0.08 + 0.17\cdot\tfrac{1}{2}\bigl(1 + \cos(\pi\tfrac{p - 0.70}{0.30})\bigr), & 0.70 < p \le 1.00. \end{cases}$$
   - **Global Trunk/Base Envelope (`45B` WSD Mode, `decay_start = 0.85`):** Keep `1.0` plateau for $p \in [w, 0.85]$, then apply a concave-early two-stage decay ($0.85 \to 0.94$: $1.0 \to 0.25$; $0.94 \to 1.00$: $0.25 \to 0.08$, or `0.045` with `J3`) so the network enters the low-noise valley well before final polish.
   - **Decoupled Control Wake-Taper (`canon` & `control` groups):** Define token-scale-invariant taper progress $q = \min(1, \text{tokens} / B_{\text{wake}})$ where $B_{\text{wake}} = 0.65\,B_{\text{total}}$ in arena (`64M/256M/512M`) and $B_{\text{wake}} = \min(6.0\times 10^9, 0.20\,B_{\text{total}})$ in `45B` WSD, with start $q_0 = 0.25 / 0.65$:
     $$m_{\text{ctrl}}(p) = m_{\text{end}} + (m_{\text{start}} - m_{\text{end}})\cdot\frac{1}{2}\Bigl(1 + \cos\bigl(\pi \operatorname{clip}(\tfrac{p - 0.25}{0.45}, 0, 1)\bigr)\Bigr),$$
     with $(m_{\text{start}}, m_{\text{end}}) = (10.0, 2.0)$ for `canon` (`C1`) and $(8.0, 2.0)$ for `control` (`H5` + `J4` additions).

```python
def schedule_factor_j1(step: int, steps: int, *, wsd_plateau: float | None = None) -> float:
    warm = max(1, min(steps // 3, max(50, round(0.03 * steps))))
    if step <= warm:
        return step / warm
    p = step / steps
    if wsd_plateau is not None:
        if p <= wsd_plateau:
            return 1.0
        mid_p = wsd_plateau + 0.60 * (1.0 - wsd_plateau)
        if p <= mid_p:
            u = (p - wsd_plateau) / max(1e-9, mid_p - wsd_plateau)
            return 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * u))
        u = (p - mid_p) / max(1e-9, 1.0 - mid_p)
        return 0.08 + 0.17 * 0.5 * (1.0 + math.cos(math.pi * u))
    if p <= 0.25:
        return 1.0
    if p <= 0.70:
        u = (p - 0.25) / 0.45
        return 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * u))
    u = (p - 0.70) / 0.30
    return 0.08 + 0.17 * 0.5 * (1.0 + math.cos(math.pi * u))

def group_mult_j1(group: dict, step: int, steps: int, tokens_per_step: int) -> float:
    base = float(group["mult"])
    gname = group.get("group")
    if gname not in ("canon", "control"):
        return base
    # In arena (<= 2B tok), taper p in [0.25, 0.70]; in 45B WSD, finish taper by 6B tokens
    wake_tokens = min(6_000_000_000.0, 0.70 * steps * tokens_per_step)
    start_tokens = (0.25 / 0.70) * wake_tokens
    cur_tokens = step * tokens_per_step
    if cur_tokens <= start_tokens:
        return base
    if cur_tokens >= wake_tokens:
        return 2.0
    u = (cur_tokens - start_tokens) / max(1.0, wake_tokens - start_tokens)
    return 2.0 + (base - 2.0) * 0.5 * (1.0 + math.cos(math.pi * u))
```

#### Anti-Fragility, Expected Gain & Overhead
- **Why it will NOT regress at `256M`/`512M`/`45B`:** Total LR integral is `+3.15%` above `F0`/`Kora v2.5` (`3037.0` vs `2944.4`), `70%–100%` integral is `98.5%` of `F0` (`265.5` vs `269.6` — `2.07×` `H4`), and `canon`/`control` still keep `2.0×` AdamW LR after wakeup rather than freezing. At `45B` WSD, capping `wake_tokens` at `6B` tokens protects `canon`/`control` from drifting over `~285K` remaining plateau steps.
- **Expected `ΔMix BPB` vs `Kora v2.5`:** `−0.0005 … −0.0020` @ `64 MiB`; **`−0.0020 … −0.0045` @ `256 MiB`**.
- **Training Overhead:** `0.00%` (`0` extra FLOPs, `0 B` VRAM, `0` kernel edits on Pass 2 ROCm or Blackwell).

---

### 3.2 `J2_FullCooldownAnneal` (`H3+`) — Momentum, Bias-Rate, `z_loss`, and Early-Finish Dropout Annealing

#### Diagnostic Evidence & Mathematical Formulation
In `Kora v2.5`, `H3` annealed only `Static.dropout`, `pointer_dropout`, and `base_anchor` (`0.80 → 1.00`). Four diagnostics show unfinished cooldown work:
1. **Unscaled `Static.dropout` Shift:** `Static.forward` drops `15%` of batches with **no `1/(1-p)` scaling**, so ramping `dropout → 0` only at step `T` leaves the model adapting to the `+17.6%` higher mean Engram magnitude right up to the final step.
2. **Stale `NorMuon` Momentum (`mu = 0.95`):** `20`-step Nesterov momentum overshoots narrow cooldown valleys as LR drops `5×–12×`.
3. **Constant `0.025` MoE / `SemBank` Bias Controller vs Decaying Router LR:** Caused `router_churn = 0.2489` at step `5368` in `Kora v2.5` and `L3` `bias_range = [−0.873, +0.485]` when LR dropped in `Apex+H4`.
4. **Terminal `z_loss = 1e-4` Bias:** Eval runs with `z_loss = 0`, yet `1e-4 * logsumexp^2` remains at 100% strength through step `T`.

**Exact `J2` Schedules** (using `cooldown_ramp(p, start, end)` = smooth half-cosine from `0` at `start` to `1` at `end`, aligned to `[0.75, 1.00]` in arena and `[0.85, 1.00]` in `45B` WSD):
1. **Early-Finish Unscaled Dropout (`p ∈ [0.70, 0.95]` arena; `[0.82, 0.96]` 45B WSD):**
   $$\text{static\_drop}(p) = 0.15\bigl(1 - c(p; 0.70, 0.95)\bigr), \qquad \text{ptr\_drop}(p) = 0.10\bigl(1 - c(p; 0.70, 0.95)\bigr).$$
   Guarantees the final `5%` of steps train on exact `0.0` eval-matched dropout.
2. **`NorMuon` Nesterov Momentum Cooldown (`0.95 → 0.85`):**
   $$\mu_{\text{muon}}(p) = 0.95 - 0.10\,c(p; 0.75, 1.00)$$
   *(Cuts momentum horizon `20 → 6.67` steps; `CWD = 0.03` is intentionally **preserved** on trunk `NorMuon` so CWD remains proportional to `lr(t)` without losing `512M` generalization).*
3. **LR-Coupled MoE & `SemBank` Bias-Rate Annealing (`0.025 → 0.0025 → 0`):**
   Replace fixed `0.025` inside `V25RoutedExperts.commit()` and `ModMOLSSemantic.commit()` with a scalar attribute/multiplier `bias_gain(t)`:
   $$\text{bias\_gain}(t) = \begin{cases} 0.025 \cdot \max\!\bigl(0.10,\; \eta(t)\bigr), & p \le 0.98, \\ 0.0, & p > 0.98. \end{cases}$$
   Because `router.lr(t) ∝ η(t)`, loop gain `bias_gain / router_lr` remains bounded (`O(1)`), eliminating late-step `bias` oscillation and cutting terminal `router_churn` while keeping `effective_experts ≈ 12.000`.
4. **`base_anchor` & `z_loss` Cooldown (Stored in 0-D GPU Buffers for `0` Compile Breaks):**
   $$\text{base\_anchor}(p) = 0.08 - 0.075\,c(p; 0.75, 1.00) \;\;(0.08 \to 0.005), \qquad z_{\text{loss}}(p) = 10^{-4} - 8\times 10^{-5}\,c(p; 0.75, 1.00) \;\;(10^{-4} \to 2\times 10^{-5}).$$

```python
# Zero-compile-break 0-D GPU buffers + optimizer momentum scalar update:
def ramp(p: float, start: float, end: float) -> float:
    if p <= start: return 0.0
    if p >= end: return 1.0
    return 0.5 * (1.0 - math.cos(math.pi * (p - start) / (end - start)))

@torch.no_grad()
def apply_j2_cooldown(model, opt, p: float, lr_factor: float, *, wsd_start: float = 0.75):
    c_drop = ramp(p, max(0.0, wsd_start - 0.05), 0.95)
    c_tail = ramp(p, wsd_start, 1.00)
    model.memory.drop_buf.fill_(0.15 * (1.0 - c_drop))
    model.pointer.drop_buf.fill_(0.10 * (1.0 - c_drop))
    model.anchor_buf.fill_(0.08 - 0.075 * c_tail)
    model.z_loss_buf.fill_(1e-4 - 8e-5 * c_tail)
    mu = 0.95 - 0.10 * c_tail
    for g in opt.muon.param_groups:
        g["momentum"] = mu
    bias_rate = 0.0 if p > 0.98 else 0.025 * max(0.10, lr_factor)
    for i in model.sites:
        model.layers[i].experts.bias_rate = bias_rate
    for r in model.semantic.values():
        r.bias_rate = bias_rate
```
*(ROCm Pass 2 note: `rocm_fast._MuonPlan.step()` reads `group["momentum"]` dynamically each step and checks `group["momentum"] >= 0.5`; `0.85 >= 0.5` passes cleanly with zero HIP edits!)*

#### Anti-Fragility, Expected Gain & Overhead
- **Why it will NOT regress at `256M`/`512M`/`45B`:** `z_loss >= 2e-5` prevents FP32 logsumexp overflow; `dropout` still runs over `95%` of tokens (`42.8B` tokens in `45B` run); `CWD = 0.03` stays intact; and `bias_rate` coupling directly cures the `2.6×` MoE `cv` regression observed in Wave 9.
- **Expected `ΔMix BPB` vs `Kora v2.5`:** `−0.0005 … −0.0018` @ `64 MiB`; **`−0.0015 … −0.0038` @ `256 MiB`**.
- **Training Overhead:** `0.00%` (`0` extra FLOPs, `0 B` VRAM, `0` graph breaks).

---

### 3.3 `J3_TailPolishGatedSWA` — Tail-Calibrated Polish / WSD + Gated `2.5%` CPU-Offload SWA

#### Diagnostic Evidence & Mathematical Formulation
Wave 9 proved two facts simultaneously:
1. `H4`'s `0.005` floor gave `Apex+H4` the best `rare_bpb` (`0.69803` vs `Kora v2.5` `0.70370`), showing terminal noise reduction helps rare-token & CopyDoc calibration, **while** its early mid-run drop starved `en`/`cosmo`.
2. `H4`'s `TailEMA` (`0.85*T` start, `alpha=0.037`, `215`-step lag) regressed `+0.00078..+0.00088 BPB` on every single run and burned `+0.39 GiB` (`103M`) / `+1.87 GiB` (`510M`) of persistent GPU VRAM.

**Two Strictly Non-Regressing Mechanisms in `J3`:**
1. **Late-Only Tail Polish (`J3a` default, iso-integral `0.995×` vs `F0` / `1.030×` w/ `J1`) & Scale-Invariant WSD (`J3b` for `45B` transfer testing):**
   - **`J3a` (Tail Polish):** Keep the `0..85%` schedule completely unchanged (zero mid-run starvation!), and ONLY for $p > 0.85$ smoothly cosine-taper from $\eta(0.85)$ down to **`floor = 0.045`** (matching `kora_train.py` WSD's proven `0.05` band — `9×` higher step capacity than `H4`'s dead `0.005` and `2.2×` lower noise variance than `F0`'s `0.10`!).
   - **`J3b` (Arena-to-`45B` WSD Bridge):** Hold `1.0` plateau up to `60%` (`64M`/`256M`/`512M`) or `85%` (`45B`), then cosine-decay to `0.045`.
2. **Gated Short-Window CPU-Offload SWA (`[0.975 T, T]`, `0 B` Extra GPU VRAM, Provably Non-Regressing):**
   - Instead of `0.85 T` exponential EMA (`215`-step lag), collect **$M = 10$ uniform snapshots** strictly across the **final `2.5%` of training** ($t \ge 0.975\,T$, stride $S = \max(1, \lfloor 0.0025\,T \rfloor)$: last `134` steps at `256M`, `~8,583` steps = `1.12B` tokens at `45B`, where LR is already flat at `~0.045–0.050`).
   - Accumulate the running FP32 average $\bar{\theta}_{\text{SWA}} = \frac{1}{M}\sum_{m=1}^M \theta_{t_m}$ in **pinned CPU FP32 memory** (updating asynchronously `10` times total during the last `2.5%` -> **`0 B` GPU VRAM**!).
   - **Also snapshot** non-trainable routing biases (`experts.bias`, `semantic.*.b1/b2`) along with weights (frozen at `98%` under `J2`, so exact match!).
   - **Mandatory Rollback Gate:** At step $T$, run `raw_probe = probe(model)`. Swap in $\bar{\theta}_{\text{SWA}}$ and evaluate `swa_probe = probe(swa_model)` (`< 0.5 s`). **Commit $\bar{\theta}_{\text{SWA}}$ ONLY IF `swa_probe["mix_bpb"] < raw_probe["mix_bpb"]`; otherwise restore `raw_model` (or evaluate `0.5 * (raw + swa)`)!**

```python
# Final 2.5% CPU-Offload Gated SWA (0 B extra GPU VRAM):
swa_start = int(0.975 * steps)
swa_stride = max(1, round(0.0025 * steps))
swa_cpu = None
swa_n = 0

# Inside training loop after opt.step():
if (i + 1) >= swa_start and (((i + 1) - swa_start) % swa_stride == 0 or (i + 1) == steps):
    cur = [p.detach().float().cpu() for p in model.parameters()]
    if swa_cpu is None:
        swa_cpu = cur
        swa_n = 1
    else:
        swa_n += 1
        inv_n = 1.0 / swa_n
        for acc, c in zip(swa_cpu, cur, strict=True):
            acc.lerp_(c, inv_n)

# Post-loop deterministic non-regression gate:
raw_state = [p.detach().clone() for p in model.parameters()]
raw_probe = validation[-1]["mix_bpb"]
with torch.no_grad():
    for p, avg in zip(model.parameters(), swa_cpu, strict=True):
        p.copy_(avg.to(device=p.device, dtype=p.dtype))
swa_probe = observe(steps, tag="swa_2p5")["mix_bpb"]
if swa_probe >= raw_probe:  # Strict non-regression rollback
    with torch.no_grad():
        for p, orig in zip(model.parameters(), raw_state, strict=True):
            p.copy_(orig)
```

#### Anti-Fragility, Expected Gain & Overhead
- **Why it will NOT regress at `256M`/`512M`/`45B`:** `0..85%` LR is untouched; terminal floor `0.045` preserves gradient mobility; `2.5%` uniform SWA cuts bias lag `15×` (`~15` steps vs `215` steps in `H4`) while slashing variance `~10×`; and the explicit `swa_probe < raw_probe` check makes SWA regression provably impossible.
- **Expected `ΔMix BPB` vs `Kora v2.5`:** `−0.0005 … −0.0020` @ `64 MiB`; **`−0.0015 … −0.0035` @ `256 MiB`** (capturing `rare_bpb` & `wiki` gains without hurting `en`/`cosmo`).
- **Training Overhead:** `< 0.02%` wall-clock (`10` CPU transfers of `~415 MB` in arena / `~2.0 GB` at `510M`, totaling `< 0.8 s` across `~20+` hours); **`0 B` extra GPU VRAM**.

---

### 3.4 `J4_SubtableDualPtrOpt` — Specialized Optimizer Geometry for `N2`, `N4`, and `G3`

#### Diagnostic Evidence (Direct Audit of `Kora v2.5` Parameter Ownership)
Running `summarize_optimizer` and full parameter inspection on `CUSTOM:c1+h2+h3+h5+n2+n4+g3` uncovered **three structural mismatches** left behind by `v25_optim.py`:

1. **`N2_SkipHashEngram` Subtable Coupling & Ghost Rows (`[262144, 16]` tables):**
   - `H1_CleanSinkhorn` died (`+0.02814`) because it slashed `tied_vocab` (`emb.weight`) `gamma` from `0.98 → 0.75` (`−23.5%` LM-head LR), added `wd=0.03` CWD, and applied `grad_norm > 1e-3 * mean` masking to dense `emb.weight` (`+0.033 BPB` at step `137`), AND erased rare n-gram momentum (`0.90^k → 0`) on `static_engram`!
   - Meanwhile in `Kora v2.5`, `N2` stacks 4 distinct `[65536, 16]` tables (`3` bigram/trigram + `1` denser skip-bigram `(a, z)`) into one `[262144, 16]` parameter. `BalancedNesterov` runs `dim=0` Sinkhorn across all 4 subtables coupled together AND pushes unvisited ghost rows at full `lr * gamma` for `~135` steps!
2. **`N4_DualCopyDoc` Unsplit `NorMuon` & Starved `head_ctrl`:**
   - `pointer.q.weight` and `pointer.k.weight` (`[64, 512]`) are in `NorMuon` with `split = ()`, orthogonalizing Head 0 (Verbatim/Local) and Head 1 (Semantic/Global) as one combined `[64, 512]` subspace instead of `(2, 32, 512)`.
   - `pointer.head_ctrl.weight` (`[4, 512]`, `2,048` params — the adaptive recency & head-mixer MLP) landed in `adamw["matrix"]` (`mult=1.0`, **`wd=0.03`**!), while `pointer.{w_sharp, u_cmp, self_bias_1, qn_w, kn_w}` landed in `nodecay` (`mult=1.0`). Consequently, in trained `256M` `Kora v2.5`, `n4_w_sharp` barely moved (`[−0.0109, −0.0090]`) and `n4_u_cmp[2]` stayed at `0.0136`.
3. **`G3_DepthBackout` (`backout_lam`, `backout_beta`)** sat at `mult=1.0` (`[0.055, 0.026, 0.098]`).

#### Exact `J4` Formulation
1. **Leave `tied_vocab` (`emb.weight`) 100% untouched** (`gamma = 0.98, beta = 0.95, wd = 0.0`, zero `grad_norm` masking)!
2. **Subtable-Isolated Lazy Sparse Sinkhorn on `static_engram` (`[4, N, 16]`):**
   Reshape `p` and `g` to `[4, N, D]` (`4` independent hash subtables; `N = 65536` arena, `262144 / 131072` prod). Let `g_norm = ||g||_{2, row}` and `hit = g_norm > 0` (`exact` bitwise lookup indicator — zero false masking of rare hits!):
   - **Lazy Hit-Preserving Momentum:** Update `mom = beta * mom + (1 - beta) * g` on hit rows (`beta = 0.95`), and decay unhit rows gently at `beta_lazy = 0.99` (half-life `69` steps vs `13` under `0.95` or `6.5` under `0.90`, keeping rare n-gram momentum alive across encounters!):
     $$M_t = \mathbf{1}_{\text{hit}}\cdot\bigl(\beta M_{t-1} + (1-\beta) G_t\bigr) + (1 - \mathbf{1}_{\text{hit}})\cdot 0.99\,M_{t-1}.$$
   - **Subtable-Isolated Sinkhorn (`dim=-1` and `dim=-2` inside `[4, N, 16]`):** Mask `lookahead` strictly to `hit` (`1.00×` updated/grad ratio, **zero ghost drift!**), run 11 alternating Sinkhorn steps independently per subtable `[4, N, 16]`, and apply tiny `wd = 0.005` cautious decay ONLY on active hit rows (`0` drift on unvisited rows).
3. **Head-Wise `N4` `NorMuon` (`(2, 32, 512)`) + `N4/G3` Control Rescue:**
   - In `_logical_shapes_v25`: return `[(2, 32, 512)]` for `pointer.q.weight` and `pointer.k.weight` when `n4` is active (`r = 32` -> `32 % 32 == 0` -> joins the exact existing `[24, 32, 512]` batch in ROCm `_MuonPlan` and Blackwell `ConsolidatedFastMuon`!).
   - Move `pointer.head_ctrl.weight` (removing `wd=0.03`!), `pointer.head_ctrl.bias`, `pointer.{w_sharp, u_cmp, self_bias_1, qn_w, kn_w}`, and `backout_{lam, beta}` (`2,190` params total) into `control` (`wd = 0.0`, `mult = 8.0` -> tapered to `2.0` under `J1`).

```python
# Subtable-Isolated Lazy Sparse Sinkhorn (static_engram ONLY; tied_vocab unchanged!):
def subtable_sparse_sinkhorn(p_data, grad, mom, lr_g, beta=0.95, beta_lazy=0.99, wd=0.005, n_sub=4):
    w = p_data.float().view(n_sub, -1, p_data.size(-1))       # [4, N, D]
    g = grad.float().view_as(w)
    m = mom.view_as(w)
    g_norm = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
    hit = g_norm > 0.0                                       # exact batch-lookup mask
    m_hit = m * beta + g * (1.0 - beta)
    m.copy_(torch.where(hit, m_hit, m * beta_lazy))
    look = torch.lerp(g, m, beta)
    u = look.masked_fill(~hit, 0.0)
    for i in range(11):
        dim = -1 if (i % 2 == 0) else -2                     # row then column PER subtable
        u = u / (torch.linalg.vector_norm(u, dim=dim, keepdim=True) + 1e-20)
    direction = u * math.sqrt(u.size(-1))                    # unit RMS per active row
    if wd:
        src = torch.where((w * direction) > 0.0, w, 0.0)
        w.add_(src, alpha=-(lr_g * wd))
    w.add_(direction, alpha=-lr_g)
    p_data.copy_(w.view_as(p_data).to(p_data.dtype))
```

#### Anti-Fragility, Expected Gain & Overhead
- **Why it will NOT regress at `256M`/`512M`/`45B`:** Keeps `tied_vocab` untouched (`0` risk of `H1`'s LM-head starvation); `hit = g_norm > 0` never masks a visited Engram row; lazy `0.99` decay retains momentum across sparse `510M` (`1.05M`-row) subtables while eliminating `3.3×–8×` ghost drift; `(2, 32, 512)` `r=32` fits ROCm & Blackwell natively.
- **Expected `ΔMix BPB` vs `Kora v2.5`:** `−0.0012 … −0.0035` @ `64 MiB`; **`−0.0018 … −0.0045` @ `256 MiB`**.
- **Training Overhead:** `< 0.05%` (`[4, N, 16]` Sinkhorn is tiny `< 0.2 ms`; `(2, 32, 512)` joins existing `[24, 32, 512]` `NorMuon` batch; `0 B` extra VRAM).

---

### 3.5 `J5_AntiSpikeCopyAnchor` — Adaptive `ZClip`, Tail-Token Scaling & Copy-Detached Anchor

#### Diagnostic Evidence & Mathematical Formulation
1. **Unfiltered `2×–5×` Gradient Spikes:** Normal `grad_norm` stays in `0.36–0.50` (`0.645` at step `1000` in `apex_p2n`), spiking to `0.91 → 2.13` on `PackedSchedule` tail batches (`F0` summary). Static `clip_grad_norm_(1.0)` lets `2×–2.5×` spikes pollute `AdamW` (`router`, `values`, `keys`, `control`) and `NorMuon` momentum buffers, while at `510M` `1K → 2K → 4K` transitions or FP8 steps, a single fixed threshold cannot fit all regimes.
2. **Small-`n` Tail-Batch Amplification:** `main = (mix + penalty).sum() / n` divides by `n = valid.sum()`. Partially filled tail steps amplify remaining token gradients by `n_nominal / n`.
3. **`13×` `base_anchor` Distortion on Copied Tokens:** For tokens with `lam = 0.90, p_copy = 0.90`, `mix_nll` places weight `0.0061` on `base` logits while `anchor_w = 0.08` forces `13×` excess gradient onto the softmax head (`v25_arms.py`).

**Exact `J5` Formulation (Preserves `PackedSchedule` `schedule_sha` 100% for Exact Paired Evaluation):**
1. **Adaptive Spike `ZClip` (Zero Extra Backward Pass):**
   Compute `raw_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))`. After `warmup` steps (`min(50, steps // 10)`), maintain scalar EMA mean $\mu_g$ and variance $s_g^2$ (`beta = 0.98`). Clip at:
   $$c_t = \min\!\bigl(1.0,\; \mu_{g, t-1} + 2.5\sqrt{s_{g, t-1}^2 + 10^{-8}}\bigr).$$
   If `raw_norm > c_t`, rescale parameter gradients in-place by `c_t / raw_norm`. **Crucially, skip updating $(\mu_g, s_g^2)$ whenever `raw_norm > mu + 3.5 * sigma`** so outlier spikes never inflate future thresholds! On `510M` `1K→2K→4K` phase transitions, reset $(\mu_g, s_g^2)$ over `50` steps alongside a `1%` LR micro-ramp.
2. **Tail-Token Gradient Normalization:**
   Scale step loss by $w_{\text{tok}} = \min\bigl(1.0,\; n_{\text{valid}} / n_{\text{nominal}}\bigr)$ (`n_nominal = B * T`, e.g. `12,288` arena / `131,072` `510M`), reporting exact unweighted `main` / `anchor` telemetry separately. Eliminates small-batch `grad_norm` explosions on tail steps (`2.13 → ~0.42`).
3. **Copy-Detached Base Anchor (`gamma_copy = 0.75`):**
   Using detached copy probability $\lambda_i^{\text{sg}} = \operatorname{sg}(\text{pointer}[\text{"lam"}]) \in [0, 1]$:
   $$\mathcal{L}_{\text{anchor}} = \alpha(t)\,\frac{\sum_{i \in \text{valid}} \bigl(1 - 0.75\,\lambda_i^{\text{sg}}\bigr)\,\text{base\_nll}_i}{\max(1, |\text{valid}|)}.$$
   - When `CopyDoc` abstains ($\lambda_i \approx 0$), the base LM head gets **100% full anchor** (preserving `ConfidenceGuard` and `BayesianCopyGuard B3` calibration!).
   - When `CopyDoc` is confident ($\lambda_i \approx 0.90$), base distortion drops `67.5%`, freeing `h_final` for non-copied semantic prediction (`en`, `cosmo`, `wiki`) while preserving a `0.25 * alpha(t)` tether. Zero gradient leaks into `CopyDoc.gate`!

```python
# In _v25_model_objective (zero graph breaks, B3-safe):
lam_sg = info["pointer"]["lam"].detach()
anchor_mask = (1.0 - 0.75 * lam_sg) * (y >= 0)
anchor = (base * anchor_mask).sum() / n
tok_scale = min(1.0, float(n.detach()) / float(x.numel()))  # or precomputed n / n_nominal
return tok_scale * (main + anchor_w * anchor), info
```

#### Anti-Fragility, Expected Gain & Overhead
- **Why it will NOT regress at `256M`/`512M`/`45B`:** `PackedSchedule` `schedule_sha` is untouched (`100%` paired bootstrap compatibility); `ZClip` only activates on spikes (`~1–3%` of steps) and never reduces normal gradient magnitude; `CopyDetachedAnchor` leaves non-copied tokens at 100% calibration, preserving `BayesianCopyGuard B3` (`<= 1.0` bit regret). In `45B` WSD, combine with FFD bin packing (`< 0.1%` padding) and `ZClip` boundary re-estimation at `1K→2K→4K`.
- **Expected `ΔMix BPB` vs `Kora v2.5`:** `−0.0003 … −0.0015` @ `64 MiB`; **`−0.0010 … −0.0028` @ `256 MiB`**.
- **Training Overhead:** `< 0.02%` wall-clock (`1` `foreach_mul_` on clipped steps only; `0 B` extra VRAM).

---

## 4. Ideas Considered & Self-Killed

| Rejected Idea | Why Tempting | Decisive Reason Self-Killed |
|---|---|---|
| **Retrying `H1`-style `tied_vocab` masking / `gamma_vocab < 0.98`** | Reduce `1.44×` steady-state RMS overshoot on `emb.weight` | Empirically crushed `64M` (`+0.02814` total, `+0.033` already at step `137`). `emb.weight` is the dense tied LM head; masking tail vocab rows and cutting LR starves vocabulary softmax calibration immediately. |
| **Zero-floor (`0.005`) or `0.85`-start `TailEMA`** | Beat `Kora v2.5` at step `3758` (`1.04590`) and `64M` (`−0.00408`) | Starved `70%→100%` LR integral by `52.5%` (`+0.00410` regression at `256M`) and `TailEMA` regressed `+0.00046..+0.00088` on `8/8` runs while burning `+1.87 GiB` VRAM at `510M`. |
| **Dropping `NorMuon` `CWD` (`0.03 → 0`) during cooldown** | Reduce late weight shrinkage alongside `H3` | `C5_NorMuon_CWD` gained `−0.01885` at `512 MiB` specifically via `CWD = 0.03`, and `lr(t) * wd` already scales down `12×–22×` automatically with `lr(t)`. |
| **Using `100%` flat `WSD` (`85/15`) as the `64 MiB` fast-filter default** | Matches `45B` production schedule directly | At `1,372` steps (`64M`), holding `1.0` for `1,166` steps alters total LR budget (`+67%` integral) and risks confounding optimizer quality with effective step count (`J3b` isolates WSD explicitly at `256M`). |
| **Reordering `PackedSchedule` documents in `64M/256M` arena** | FFD bin packing improves long-doc continuity | Changing `PackedSchedule` invalidates `schedule_sha` pairing against `F0` / `Kora v2.5` (`v25_pilot.py`). Keep `FFD` bin packing strictly for `510M` `2K/4K` pretraining and keep `schedule_sha` invariant in arena. |
| **Moving `experts.router` / `hc.proj` / `output_gate` into `NorMuon`** | Orthogonalize remaining `adamw["matrix"]` weights | Rows `{4, 8, 12}` violate ROCm `_MuonPlan`'s `r % 32 == 0` alignment (`rocm_fast.py`) and distort 4-output doubly-stochastic `mHC2` scalar semantics (`hc.proj` already specialized cleanly at `mult=1`). |

---

## 5. Local RX 7900 XTX (`64M → 256M`) & `510M` Verification Protocol

**New Frozen Baseline (`F0_v25`):** `CUSTOM:c1+h2+h3+h5+n2+n4+g3` (`0.99129 Mix BPB` @ `256 MiB`, `B6×A2`, `12,288` tok/step, Pass 2 ROCm `~52K tok/s`, `~6.35 GiB` reserved out of `24 GiB`).

### Stage 0 — CPU-Only Qualification (`0% GPU`, `CUDA_VISIBLE_DEVICES=""`, ~5 min)
1. **Exact Iso-Cost & `r % 32 == 0` Audit:** Verify `stored = 103,823,888`, `active = 56,637,968`, `dFLOP16 = +0`, `0.0/0.0/0.0` leakage, 1-to-1 parameter ownership, and **`r % 32 == 0`** for all `NorMuon` slices (confirming `(2, 32, 512)` on `pointer.{q,k}` joins `[24, 32, 512]` cleanly in `rocm_fast._MuonPlan`).
2. **Graph & Buffer Invariance:** Verify `0` `torch.compile(fullgraph=True)` recompilations as `J2` `drop_buf`, `anchor_buf`, `z_loss_buf` mutate, and verify `J4` 12-step synthetic replay achieves **`1.00×` `updated/nonzero_grad` on `N2`** while keeping `tied_vocab` RMS ratio unchanged.
3. **SWA Rollback Unit Proof:** Assert `J3` restores exact bit-identical `raw_state` when synthetic `swa_probe >= raw_probe`.

### Stage 1 — Local RX 7900 XTX `64 MiB` Anti-Trap Filter (`1,372` steps, `B6×A2`, ~5.3 min/arm)
Run single-arm ablations sequentially against **`F0_v25` (`Kora v2.5`)**: `F0_v25` → `J4` → `J1` → `J2` → `J3a` → `J5` → `J_Stack`.
- **Crucial Anti-Trap Rule (Lesson from `H4`):** Because `J1`, `J2`, and `J3` are designed for `5,368`–`343K`-step horizon stability rather than `1,372`-step terminal noise, **promote to `256 MiB` whenever `ΔMix(64M) ≤ +0.0005`** *provided* diagnostics improve (`N2` ghost ratio `= 1.00`, `N4` `|w_sharp| > 0.03`, `L3` `bias_range` tightened, `canon_lag_energy_max < 0.25`, `router_churn` reduced, `swa_probe <= raw_probe`, `tok/s >= 0.995 × F0_v25`). Hard-kill only if `ΔMix(64M) > +0.0010` or any MoE/runtime anomaly occurs.

### Stage 2 — Local RX 7900 XTX `256 MiB` Confirmation (`5,368` steps, `B6×A2`, ~21 min/arm)
Run `F0_v25`, top single-arm winners (especially `J1`, `J4`, `J2+J3a`), `J_Stack` (`J1–J5`), and `J_Stack + J3b (WSD-60/40)` with full 6 downstream benchmarks + `BayesianCopyGuard B3`.
- **Promotion Gate to `512 MiB` / `510M 45B` WSD:**
  1. `ΔMix ≤ −0.0025` vs `F0_v25` (`≤ 0.9888 Mix BPB`, i.e., **`≤ −0.0080` vs original `F0`**), paired bootstrap `p_better >= 0.99` (`CI95` upper bound `< 0`).
  2. **Zero step-`3758`-to-`5368` stall:** Final-30% probe drop must match or exceed `F0_v25`'s `−0.0503 BPB`, and `swa_probe` must strictly improve or safely skip (`0.0` regression).
  3. **All-domain & benchmark safety:** No domain (`en`, `cosmo`, `code`, `wiki`, `rare`) regresses `> +0.0015`; `L3` MoE `bias_range` stays within `[−0.35, +0.35]`; `effective_experts >= 11.999/12`; `B3` regret `<= 1.0` bit; steady `tok/s >= 0.995 × F0_v25`.
