# Kora v2.7 Wave 11 Optimizer, Schedule, and Training-Dynamics Blueprint (`D1-D5`)

> Historical design notes. The checkpoint diagnostics here come from separate probes, and their full raw traces and checkpoint hashes are unavailable. Use the [Wave 11 research log](RESEARCH_LOG.md) for measured contrasts and selection limits. The [runner guide](../kora_v27/README.md) describes the implemented schedules and tests.

**Author:** Hydrogen (Optimizer, Learning-Rate Schedule, and Training-Dynamics Specialist)  
**Target Baseline:** `V26_J3` (`0.98640 Mix BPB` @ `256 MiB`, `65.4K tok/s` Pass-3 ROCm)  
**Hard Runtime Contract:** `0` extra inference parameters, `0` inference FLOPs, `0 B` KV cache, `0` FFN width trims, `0` HIP/Triton kernel rewrites, `>= 65,000 tok/s` on RX 7900 XTX (`Pass 3`), `0` host `.item()` syncs / `0` CUDA-Graph breaks on Blackwell `sm_120`, and strict `r % 32 == 0` alignment across every `NorMuon` slice.

---

## 1. Executive Summary & Wave 10 Reality Check (`64 MiB` vs `256 MiB`)

Wave 10 proved two decisive truths across its `64 MiB` (`16,576,137` tokens, `1,372` steps) and `256 MiB` (`65,830,590` tokens, `5,368` steps) tournaments:

1. **Late Tail Polishing Is Real and Scales Cleanly (`V26_J3`):** Extending the final `15%` (`85% -> 100%`) learning-rate floor from `0.100` to `0.045` (`J3_TailPolishGatedSWA`) delivered **`-0.00406 Mix BPB`** at `256 MiB` (`0.99046 -> 0.98640`, `CI95 = [-0.00449, -0.00351]`, `p = 1.000`), sweeping **all 5 evaluation domains** (`en -0.00445`, `cosmo -0.00397`, `code -0.00346`, `wiki -0.00566`, `rare -0.00219`) with `65.4K tok/s` throughput and zero inference cost.
2. **Short-Horizon Proxy Traps Flip at `256 MiB` (`J2`) and Break at `45B` (`SWA`, `H5`):**
   - `J2_FullCooldownAnneal` scored `-0.00393 Mix BPB` at `64 MiB` (`1.15287` vs `1.15680`), then **flipped to `+0.00222`** at `256 MiB` (`0.99268`, `p = 0.000`), and in `V26_J2_J3` **erased 99% of `J3`'s `-0.00406` victory** (`0.98640 -> 0.99042`, `Δ = -0.00004` vs `V25_Base`).
   - `GatedCPUSWA` (`2.5%` uniform window) succeeded at `64 MiB` (`34` steps, `1.17684 -> 1.17472`, accepted) but **failed at `256 MiB`** (`134` steps, `0.99955 -> 0.99972`, `+0.00017` rejected), and would span **`8,575` steps** (`4,287`-step mean lag) at `45B` tokens (`~343K` steps).
   - Meanwhile, `H5` unregularized `control` parameters (`mult=8.0, wd=0.0`) drove `SharedSemBank` gates to **99.8%–100.0% death** (`logit = -19.20 / -14.31 / -16.34`) and pushed `DepthRoute` layer 11 `identity_logit` from `3.158` (`64 MiB`) to `5.342` (`256 MiB`, `99.98%` null bypass).

| Arm (`256 MiB`, `5,368` steps) | `tok/s` (`ms`) | `Mix BPB` | `ΔMix vs Base` (`p`) | `en` | `cosmo` | `code` | `wiki` | `rare` | SWA (`raw -> swa`) | `min_exp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `V25_Base` | `66.2K` (`184.9`) | `0.99046` | baseline | `1.23084` | `0.85107` | `0.72506` | `1.45594` | `0.69742` | n/a | `2` |
| `V26_J3` | `65.4K` (`187.3`) | **`0.98640`** | **`-0.00406` (`1.000`)** | **`1.22638`** | **`0.84710`** | **`0.72160`** | **`1.45028`** | **`0.69522`** | Rejected (`0.99955 -> 0.99972`) | `1` |
| `V26_J2` | `58.6K` (`218.2`) | `0.99268` | `+0.00222` (`0.000`) | `1.23317` | `0.85088` | `0.72995` | `1.45709` | `0.70218` | n/a | `0` |
| `V26_J2_J3` | `64.8K` (`189.2`) | `0.99042` | `-0.00004` (`0.524`) | `1.23036` | `0.84879` | `0.72850` | `1.45539` | `0.69990` | Accepted (`1.00365 -> 1.00357`) | `0` |
| `V26_J1_J2_J3` | `65.8K` (`186.2`) | `0.99126` | `+0.00080` (`0.087`) | `1.23150` | `0.85049` | `0.72777` | `1.45822` | `0.70148` | Rejected (`1.00537 -> 1.00548`) | `0` |

| Arm (`64 MiB`, `1,372` steps) | `tok/s` (`ms`) | `Mix BPB` | `ΔMix vs Base` (`p`) | `rare` | Notes (`results.json`) |
|---|---:|---:|---:|---:|---|
| `V25_Base` | `65.8K` (`183.4`) | `1.15680` | baseline | `0.87240` | `en=1.38508 cosmo=1.03385 code=0.89344 wiki=1.65980` |
| `J1_WakeTaperPhaseLR` | `65.4K` | `1.15279` | `-0.00401` (`1.000`) | `0.85455` | Tapered `control`/`canon` + phased `0.25@70% -> 0.08` |
| `J2_FullCooldownAnneal` | `64.8K` | `1.15287` | `-0.00393` (`1.000`) | `0.86208` | Flipped `+0.00222` at `256 MiB`! |
| `J3_TailPolishGatedSWA` | `65.2K` | **`1.14504`** | **`-0.01176` (`1.000`)** | n/r | SWA accepted (`1.17684 -> 1.17472`, `13` snaps) |
| `J4_SubtableDualPtrOpt` | `64.2K` | `1.15893` | `+0.00213` (`0.000`) | n/r | Killed: hard `g_norm > 0` mask stalled momentum from step `137` |
| `J5_AntiSpikeCopyAnchor` | `54.7K` (`220.7`) | `1.15659` | `-0.00021` (`0.676`) | n/r | Slowed `-16.9%` (`zclip`: `78` clips, `13` outliers) via `.item()` sync |
| `V26_J1_J2_J3` | `65.0K` | `1.14576` | `-0.01104` (`1.000`) | n/r | SWA accepted (`1.17746 -> 1.17587`) |

Downstream `256 MiB` benchmark readouts (`V25_Base` -> `V26_J3`): `lambada exact` `0.1537 -> 0.1543`, `humaneval bpb` `0.8464 -> 0.8450`, `mbpp bpb` `1.2115 -> 1.2090`, `arc_c/e` `0.3447/0.3472 -> 0.3384/0.3455`, `hella` `0.2689/0.2785 -> 0.2681/0.2775`, `piqa` `0.5647/0.5550 -> 0.5637/0.5555`.

---

## 2. Forensic Checkpoint & Trajectory Autopsy (`256 MiB`, CPU `float32`)

All checkpoint numbers below were measured directly in `float32` on CPU (`map_location="cpu"`, `weights_only=True`) from `kora_v26_local/run_w10_s2_256m/{V25_Base,V26_J3,V26_J2,V26_J2_J3,V26_J1_J2_J3}.pt`, combined with single-batch CPU forward/backward passes on packed validation/training sequences (`12 x 1024`).

### 2.1 Global Weight Basin Geometry & Group L2 Norms

Pairwise relative L2 distances `||W_A - W_B|| / ||W_B||` reveal an immediate geometric partition into **two nearly orthogonal training basins**:

| Checkpoint Pair | `ALL_PARAMS` Rel L2 | `trunk_attn` Rel L2 | `moe_ffn` Rel L2 | `sem_proj` Rel L2 | Diagnosis |
|---|---:|---:|---:|---:|---|
| `V25_Base <-> V26_J3` | `0.0230` | — | — | — | Same basin; `J3` only refines final `15%` (`p=0.85..1.00`) |
| `V26_J2 <-> V26_J2_J3` | `0.0223` | — | — | — | Same `J2` basin; `J3` refines `J2`'s distorted trajectory |
| `V25_Base <-> V26_J2` | **`1.1954`** | **`1.3864`** | **`1.4053`** | **`1.3878`** | Orthogonal bifurcation (`~sqrt(2)` angular separation) |
| `V26_J3 <-> V26_J2_J3` | **`1.1965`** | — | — | — | Same bifurcation induced before step `537` |

Wait: `dW / W ~ 1.414 = sqrt(2)` means `V26_J2` and `V25_Base` are nearly **perpendicular** (`cos ~ 0`) in trunk weight space! That bifurcation happened **before `10%` of training (`step 537`)** because `J2`'s warmup `bias_rate` throttled early `MoE` routing (`Section 2.4`).

| Parameter Group | `V25_Base` L2 | `V26_J3` L2 | `V26_J2` L2 | `V26_J2_J3` L2 | `V26_J1_J2_J3` L2 | Key Shift Driver |
|---|---:|---:|---:|---:|---:|---|
| `trunk_attn` | `411.914` | `413.211` (`+0.31%`) | `409.741` (`-0.53%`) | `411.842` | `429.392` | `J3` grows; `J2` (`mu=0.85`+CWD) shrinks; `J1` swells |
| `trunk_ffn` | `424.988` | `426.851` (`+0.44%`) | `421.191` (`-0.89%`) | `424.252` | `439.703` | Same CWD-variance trade-off |
| `moe_ffn` | `977.666` | `980.740` (`+0.31%`) | `972.972` (`-0.48%`) | `977.956` | `1017.864` | Same CWD shrinkage under `J2` |
| `engram_out` | `66.581` | `67.191` (`+0.92%`) | `66.374` (`-0.31%`) | `67.179` | `68.609` | **#1 `NorMuon` mover under `J3`** (`d/B = 0.0462`) |
| `sem_proj` (`L3/6/9`) | `165.326` | `166.015` (`+0.42%`) | `159.441` (`-3.56%`) | `160.418` | `175.240` | `J2` `sem.out` L6/L9 collapses (`-15.1% / -16.5%`) |
| `bank.values` (`PR`) | `44.368` (`56.79`) | `44.341` (`56.82`) | `40.598` (`58.80`) | `40.595` (`58.80`) | `42.221` (`59.25`) | `J2` shrinks `bank.values` norm `-8.5%` |
| `engram_tables` | `~1855.2` | `1855.21` | — | — | `1957.7` (`+5.5%`) | `J1`'s `25%` flat plateau inflates hash table norms |
| `moe.bias` / `ema` | `1.410` / `5.328` | `1.412` / `5.337` | `1.636` / `0.521` | `1.633` / `0.491` | `1.754` / `0.515` | **`J2` breaks `ema` by `10.9x` (`min_exp=0`)** |

### 2.2 Why `V26_J3` Delivered `-0.00406` Across All 5 Domains — and Why `GatedCPUSWA` Lost by `+0.00017`

Examining `schedule_factor_v26` and exact validation probe checkpoints exposes both `J3`'s mechanism and its untapped headroom:

| Metric / Step | `p=0.80` (`4294`) | `p=0.85` (`4563`) | `p=0.875` (`4697`) | `p=0.90` (`4831`) | `p=0.95` (`5100`) | `p=0.975` (`5234`) | `p=1.00` (`5368`) | `total_int` | `tail15_int` (`tail15_l2`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eta_Base` | `0.19121` | `0.15204` | `0.13638` | `0.12341` | `0.10587` | `0.10147` | `0.10000` | `2944.40` | `94.55` (`11.299`) |
| `eta_J3` | `0.19121` | `0.15207` | **`0.14489`** | **`0.12534`** | `0.07169` | `0.05215` | `0.04500` | `2929.11` | `79.25` (`8.956`) |
| `V25_Base` Probe BPB | `1.03194` | — | — | `1.01503` | — | — | `1.00391` | — | Last `10%`: `-0.01112` |
| `V26_J3` Probe BPB | `1.03194` | — | — | **`1.01552`** (`+0.00049`) | — | — | **`0.99955`** (`-0.00436`) | — | Last `10%`: **`-0.01597`** |

Two critical findings emerge:

1. **Why `J3` Won in the Final `10%` (`-0.00485` Probe Swing):**
   - `NorMuon` updates weights along unit-spectral-norm matrices (`||O||_2 = 1`) and `BalancedNesterov` updates `emb.weight` & `static_engram` at constant per-column/row RMS (`~1.0`), so late-stage SGD/gradient-noise variance scales as $\propto \eta(t)^2 \|g_{\text{noise}}\|^2$, not gradient magnitude. Dropping $\eta(1.0)$ from `0.10 -> 0.045` cut terminal update variance (`tail15_l2`: `11.299 -> 8.956`, end-step noise variance `4.94x` lower), letting all `NorMuon` matrices (`engram_out`, `sem_proj`, `trunk_ffn`) and `emb.weight` settle cleanly into narrower basins:
     * `emb.weight` cone contracted slightly (`s1: 132.572 -> 131.816`, `||mean||: 0.9728 -> 0.9669`, `PR: 14.32 -> 14.60`).
     * Every subsystem improved (`engram_out +0.92%` L2, `trunk_ffn +0.44%` L2, `base_nll 3.18277 -> 3.16252`, `mix_nll 2.96983 -> 2.95916` on CPU `val` probe), winning **5/5 domains** (`wiki -0.00566`, `en -0.00445`, `cosmo -0.00397`, `code -0.00346`, `rare -0.00219`).
2. **Why `J3` Temporarily Lagged at `90%` (`+0.00049`) AND Why `GatedCPUSWA` Was Rejected (`+0.00017`):**
   - Look at `p=0.875`: `J3` used an unweighted cosine interpolation starting from `eta(0.85) = 0.15207` down to `0.045`. Because a cosine curve has zero slope at $u=0$, `eta_J3(0.875) = 0.14489` **actually rose `+0.00852` above `eta_Base(0.875) = 0.13638`**, keeping `eta_J3 > eta_Base` until `p ~ 0.903`! That noise bump put `V26_J3` `+0.00049` behind `V25_Base` at step `4,831` (`1.01552` vs `1.01503`) before descending steeply (`-0.01597` in `537` steps) across the finish line.
   - Because `V26_J3` was still descending rapidly at **`-2.97e-5 BPB/step`** right up to step `5,368` (since `eta(1.0) = 0.045` is still relatively warm for constant-RMS `NorMuon`), uniform `2.5%` SWA (`W = 134` steps, `12` snapshots over `5,234..5,368`) incurred a mean lag bias of $\bar{\tau} = (W-1)/2 = 66.5\text{ steps} \implies \Delta_{\text{bias}} \approx |\dot{L}|\cdot \bar{\tau} \sim 0.0008\text{–}0.0015\text{ BPB}$ (moderated slightly by late concavity), exceeding variance reduction and yielding `0.99972` vs `0.99955` (`+0.00017`, rejected).
   - At `45B` tokens (`343K` steps), `2.5%` SWA would average across `8,575` steps (`4,287`-step mean lag), guaranteeing permanent SWA rejection unless window duration is horizon-capped and linearly weighted.

### 2.3 Spectral, Sinkhorn Cone, and Frequency-Stratified Audit of `emb.weight` & `static_engram`

Measuring `emb.weight[:16384]` (`V = 16,384`, `d = 512`, `65,830,590` train tokens, `74` zero-hit tokens, median freq `996`, max `2,490,198`) and running a single CPU backward pass on `V26_J3` exposes the **dominant optimizer defect left in `V26_J3`**:

| Metric on `emb.weight[:V]` | `V25_Base` | `V26_J3` | `V26_J2` | `V26_J2_J3` | `V26_J1_J2_J3` | Root Cause |
|---|---:|---:|---:|---:|---:|---|
| Frobenius `L2` (`rms`) | `259.301` (`0.08955`) | `259.104` (`0.08948`) | `261.396` (`0.09027`) | `261.237` (`0.09022`) | `270.016` (`0.09325`) | `J2` (`z_loss=2e-5`) inflates norm; `J3` shrinks |
| Top SV `s1` (`smed`) | `132.572` (`8.829`) | `131.816` (`8.835`) | **`137.221`** (`8.811`) | `136.468` (`8.819`) | `131.847` (`9.303`) | `sqrt(16384)*0.9669 = 123.76` is rank-1 mean vector! |
| Top-1 Energy (`PR`) | `0.2613` (`14.32`) | `0.2587` (`14.60`) | **`0.2754`** (`12.93`) | `0.2728` (`13.17`) | `0.2383` (`17.11`) | `25.9%` of total embedding energy collapses into 1 mode |
| `\|\|mean\|\|` (`cos_to_mean`) | `0.9728` (`+0.475`) | `0.9669` (`+0.472`) | `1.0053` (`+0.486`) | `0.9995` (`+0.484`) | `0.9689` (`+0.455`) | Uniform Sinkhorn push along `+u_mean` |
| `top_100` `norm (cos)` | `1.8117 (-0.043)` | `1.8106 (-0.045)` | `1.8153 (-0.053)` | `1.8141 (-0.055)` | `1.9075 (-0.037)` | High-freq tokens resist radial cone drift |
| `bot_20pct_rare` (`n=3277`) | `2.2336 (+0.606)` | `2.2308 (+0.603)` | `2.2631 (+0.620)` | `2.2605 (+0.618)` | `2.3095 (+0.580)` | Rare tokens inflate & align `+0.60` with `u_mean` |
| `zero_hit` (`n=74`) | `2.2870 (+0.896)` | `2.2798 (+0.895)` | `2.3398 (+0.900)` | `2.3337 (+0.899)` | `2.2760 (+0.900)` | **Unseen tokens drift out to `cos = +0.90`!** |

**Single-Batch Step-5368 Gradient Mechanism (`V26_J3`):**
On a real `12 x 1024` batch (`3,239` in-batch token types vs `13,145` absent token types), raw cross-entropy softmax gradients satisfy $\sum_{v} g_v \approx 0$ (`||mean(g_emb)|| = 0.000016`). Yet **`v11_optim.balance_direction(g_emb)` produces `||mean(dir)|| = 7.0066` (`7.0199` on full `[V]`, vs `rms(dir) = 0.9865`) — a `438,000x` rank-1 mean amplification!** Why?
- `in_batch (n=3239)`: `||g|| = 0.00227`, `cos(g, u_mean) = +0.067` -> `balance_direction` yields `||dir|| = 22.63`, `cos(dir, u_mean) = +0.035`.
- `not_in_batch (n=13145)`: `||g|| = 0.00014` (`med = 0.00006` — `30x` smaller, purely negative softmax push $p_v \bar{h}$), `cos(g, u_mean) = -0.364`. Because Sinkhorn normalizes rows on step 0 without SNR damping, it boosts every un-sampled token to **`||dir|| = 21.86` with `cos(dir, u_mean) = -0.220`**. Updating `w -= lr_g * dir` pushes all `13,145` rare/absent rows **along `+u_mean` (`cos = +0.220`) at full Sinkhorn amplitude every single step**!
- Testing `static_engram` (`tables.{0,1}.weight`, shape `[262144, 16]` = `[4, 65536, 16]`): `table.0` subtable `rnorm_mean` = `[2.6980, 2.7049, 2.7033, 2.4386]`; `table.1` = `[2.3568, 2.3556, 2.3594, 2.4367]` (skip-bigram subtable `3` differs mildly, while hits per subtable are balanced `[7688, 7685, 7700, 8490]` / `[9228, 9189, 9221, 8510]`). Crucially, **global `[262144, 16]` Sinkhorn and subtable-isolated `4 x [65536, 16]` Sinkhorn match to cosine `0.9994–0.9998`** (`sub_l2 = [350.72, 350.66, 351.00, 368.56]` to 4 digits). Therefore, `J4` failed at `64 MiB` (`+0.00213`) purely because `hit = g_norm > 0` hard sparse masking shattered multi-step momentum (`~20 -> 1` step), NOT because `p3_optim.balanced_matrix` needed subtable isolation.

### 2.4 Complete Autopsy of All 4 `J2` Sub-Mechanisms (`+0.00222` Solo, `-0.00402` Cancellation of `J3`)

Comparing `V25_Base` vs `V26_J2` and `V26_J3` vs `V26_J2_J3` isolates the exact failure of each `J2` mechanism:

1. **LR-Coupled `bias_rate` (`max(0.10, lr_factor)` during `1..161` Warmup) -> `Base<->J2 = 1.1954` Bifurcation & `min_exp = 0`:**
   - At step `1`, `lr_factor = 1/161 = 0.00621`, so `max(0.10, lr_factor)` throttled `experts.commit` bias balancing by **`10x`** throughout warmup (`steps 1..16`). Unbalanced routers locked onto a subset of experts (`min_exp = 2 -> 0`), collapsing `MoE` `ema_l2` by `10.9x` (`5.337 -> 0.491` in `J2_J3`), forcing an orthogonal `1.386x–1.405x` basin jump before step `537`, shifting `G3` backout (`backout_beta 0.686 -> 0.668`, `backout_lam[2] 0.0794 -> 0.1046`, `+32%`), and leaving `J2` permanently behind (`probe 4294: 1.03367 vs 1.03194`).
2. **`NorMuon mu: 0.95 -> 0.85` -> `3.16x` Noise Variance into `polar5` + `CWD` Norm Shrinkage:**
   - Lowering `mu` shrinks the effective EMA horizon $H_{\text{eff}} = (1+\mu)/(1-\mu)$ from `39.0` to `12.3` steps ($3.16\times$ larger gradient noise variance into unit-spectral `polar5`). Because Cautious Weight Decay (`CWD`, `wd=0.03`) only decays weights aligned with `sign(update)`, noisy orthogonal directions trigger widespread shrinkage: `trunk_ffn` (`426.85 -> 421.19`), `moe_ffn` (`980.74 -> 972.97`), `bank.values` (`44.34 -> 40.60`, `-8.4%`), and especially low-signal `semantic.6/9.out` (`64.80/77.11 -> 55.03/64.39`, **`-15.1% / -16.5%`**!). And `last_gnorm` rose `1.437 -> 1.794` (`J2`) while throughput dropped `66.2K -> 58.6K tok/s` (`-11.5%` in `V26_J2` due to higher host/dispatch stalls alongside router collapse).
3. **`z_loss_buf: 1e-4 -> 2e-5` -> Embedding Logit-Norm Blowup:**
   - Cutting `z_loss` by `5x` at `p >= 0.70` removes softmax log-$Z^2$ regularization while `CWD` shrinks trunk representations, forcing logits to amplify via `emb.weight`. Measured impact: `V26_J2` & `V26_J2_J3` inflated `emb.weight` `s1` (`131.82 -> 136.47/137.22`), `||mean||` (`0.967 -> 1.005`), collapsed `PR` (`14.60 -> 12.93`), and inflated `zero_hit` norm (`2.280 -> 2.340`), hurting `rare` by **`+0.00468` vs `V26_J3`** (`0.69990` vs `0.69522`) and `+0.00476` solo!
4. **Early `dropout -> 0` (`p=0.70..0.95`) + Tail `anchor` -> Severe `code` Regression (`+0.00690`) & Copy Calibration Drift:**
   - Zeroing `memory`/`pointer` dropout at `70%..95%` removed structural regularization on deterministic syntactic patterns: `code` regressed **`+0.00690`** in `V26_J2_J3` vs `V26_J3` (`0.72850` vs `0.72160`) and `+0.00489` in `V26_J2`. Simultaneously, `DualCopyDoc` parameters drifted (`beta1[0]: 1.377 -> 1.340`, `beta2[0]: 1.363 -> 1.412`, `w_sharp: -0.0035 -> -0.0204`, `w0.credit: 0.5018 -> 0.4681`, `lam_mean: 0.1672 -> 0.1748`).

### 2.5 Subsystem Spectra, `H5 Control` Drift (`64M -> 256M -> 45B`), and Routing Dominance

Direct CPU validation activation (`12 x 1024`) and SVD audits of `V26_J3` uncover **4 structural failures that escalate between `256M` and `45B` tokens (`~343K` steps)**:

1. **99.8%–100.0% `SharedSemBank` Gate Death (`mult=8.0, wd=0.0` vs Healthy `wd=0.03` Gates):**
   - Look at `_is_h5_control`: `semantic.{3,6,9}.gate.{weight,bias}` get `mult=8.0, wd=0.0`. Unregularized `gate.weight` (`||w|| = 2.53 / 2.34 / 3.59`) diverges so `z·gw_h` locks at **`-18.79±2.28` (`L3`), `-14.39±2.29` (`L6`), `-16.63±3.13` (`L9`)**, driving `gate_mean` to **`0.00000 / 0.00004 / 0.00068`** (`frac<0.05 = 1.000 / 1.000 / 0.998`), killing gradient flow (`||g_sem3|| = 0.000000`, `||g_sem6.out|| = 0.000035`), while `NorMuon` keeps rotating dead `(256, 512)`/`(512, 256)` weights on `1e-5` residual noise (`mult=50..70.71, wd=0.03`).
   - By contrast, `memory.gates.{0,1}.weight` (`0.697 / 0.723`, `gate=0.304 / 1.000`) and `pointer.gate.weight` (`1.387`, `lam=0.1672`) live in `matrix` (`mult=1.0, wd=0.03`) and stayed **100% alive**!
2. **`DepthRoute` `identity_logit` Runaway (`3.158 @ 64M -> 5.342 @ 256M -> Dead @ 45B`):**
   - Initialized at `2.20` (`sig=0.900`), `control` (`mult=8.0, wd=0.0`) drove `depth.{1..11}.identity_logit` at `64 MiB` to `{1: 1.803, ..., 10: 2.841, 11: 3.158}` and at `256 MiB` (`V26_J3`) to `{1: 1.454, 2: 1.535, 3: 1.947, 4: 1.721, 5: 2.381, 6: 2.355, 7: 2.616, 8: 2.969, 9: 3.085, 10: 4.181, 11: 5.342}`. Measured `val` null weights `w_null_mean` hit **`0.9967` (L10) and `0.9998` (L11)** (`||g|| = 1.6e-5 / 8e-6` — permanently frozen!). Over `64x` more training to `45B`, upper depth routing dies irreversibly (`~338K` wasted steps).
   - Meanwhile `J1` (`25%` plateau + late `control/canon` taper `8/10 -> 2` finishing at `70%`) started tapering *after* `semantic.gate` & `depth.11` had already saturated, while hurting `256 MiB` (`V26_J1_J2_J3 = 0.99126` vs `V26_J2_J3 = 0.99042`, `engram_tables +102.5` L2 bloat).
3. **`DualCopyDoc` `pointer.v` Head-1 Collapse (`(64, 512)` Unsplit `NorMuon` + `wd=0.03`):**
   - Per-head `(2, 32, 512)` SVD audit of `V26_J3`:
     * `pointer.q.weight`: `h0_PR = 30.44 / 32`, `h1_PR = 26.18 / 32`, `l2 = 21.64 / 20.13` (`total = 29.55`).
     * `pointer.k.weight`: `h0_PR = 30.47 / 32`, `h1_PR = 26.71 / 32`, `l2 = 21.36 / 19.90` (`total = 29.19`).
     * **`pointer.v.weight`**: **`h0_PR = 16.54 / 32`, `h1_PR = 7.52 / 32`, `l2 = 4.80 / 5.39` (`total = 7.22` — `4.1x` smaller L2, `4x` larger relative gradient `||g||/||w|| = 0.001348` vs `q/k 0.00035`)!**
   - Because `q/k` go through `F.rms_norm` while `v` feeds directly into the residual copy stream (`h1` has `beta1=0.085, beta2=-0.043` vs `h0` `1.377, 1.363`), unsplit `(64, 512)` `NorMuon` + `CWD=0.03` couples both heads in `polar5` and decays Head 1 down to `PR=7.52`. (`v26_optim` `J4` noticed `q,k` should be split `(2, 32, d)` and missed `pointer.v`!).
4. **Routing Dominates `clip_grad_norm_(1.0)` (>90% of `||g||^2`) + `J5` `.item()` Bottleneck:**
   - On step `5,368` CPU batch: `||g_matrix|| = 0.4208` (`g_rms = 0.000941`, dominated by `pointer.head_ctrl = 0.1641`, `layers.*.hc.{0,1}.proj = 0.03..0.17`, `memory.gates.0 = 0.0539`, `pointer.gate = 0.0474`, `router = 0.0275`), while ALL 18 `NorMuon` trunk/FFN matrices (`||w|| > 1,100`) sum to `~0.11` (`||g||_matrix^2 = 0.177` vs `~0.015` trunk!). Whenever routing/HC spikes trigger `clip_grad_norm_(1.0)` (`last_gnorm = 1.44..1.80`), global scalar shrinkage dampens `NorMuon` & `BalancedNesterov` EMA momentum intake across the entire transformer trunk. Furthermore, `bank.values` (`g_rms = 1e-6`) and `keys` (`g_rms = 2e-6`) run with `AdamW beta2 = 0.95, wd = 0.0`, amplifying rare-hit update steps (`1/sqrt(v_t)`) across zero-gradient stretches.

---

## 3. Five Zero-Inference-Cost Scale-Invariant Breakthroughs (`D1–D5`) on Top of `V26_J3`

Each breakthrough below targets an audited failure mode directly on top of `V26_J3` (`0.98640`), preserves all `v27_optim` / `V27MuonPlan` invariants (`r % 32 == 0`, 1-to-1 ownership, 0 new parameters in `control`/`muon`), requires **0 HIP kernel edits** and **0 `.item()` host syncs**, and transfers cleanly from `256 MiB` (`5.4K` steps) to `45B` (`~343K` steps, `510M-A160M` WSD).

### `D1` — `SoftCenterVocabSinkhorn`: Smooth SNR-Weighted + Zero-Drift Centered `tied_vocab` Sinkhorn

- **Target Mechanism:** `emb.weight[:V]` (`tied_vocab`, `Sinkhorn BalancedNesterov`), leaving `static_engram` untouched on native Pass-3 `p3_optim.balanced_matrix` (`cos = 0.9997` verified!).
- **Mathematical Derivation:**
  On step $t$, let $G = \nabla_{E[:V]} \mathcal{L} \in \mathbb{R}^{V \times d}$ with row L2 norms $r_v = \|G_{v,:}\|_2$ and mean row norm $\bar{r} = \frac{1}{V}\sum_v r_v$. Instead of `J4`'s discontinuous mask `hit = r_v > 0` (which destroyed momentum continuity), apply a smooth rational SNR gate prior to momentum accumulation:
  $$\tilde{G}_{v,:} = \frac{r_v}{r_v + \tau} G_{v,:}, \qquad \tau = 0.25\,\bar{r}$$
  Active tokens ($r_v \gg \bar{r}$) retain $>95\%$ of gradient signal; the $\sim 13{,}145$ un-sampled negative-only rows ($r_v \approx 0.06\,\bar{r}$) enter the EMA buffer `mom` ($\beta = 0.95$) softly attenuated (`~0.19x`), preserving smooth 20-step frequency weighting with zero branch divergence.  
  Then snapshot the row-mean vector $\mu_{\text{pre}} = \frac{1}{V}\sum_{v=0}^{V-1} E_{v,:}$, invoke `p3_optim.balanced_matrix(E, E.grad, mom, beta, rate)` natively (zero HIP edits!), and subtract ONLY the step-induced rank-1 mean drift plus LR-coupled origin relaxation:
  $$\Delta\mu = \bar{E}_{\text{post}} - \mu_{\text{pre}}, \qquad E_{:V} \leftarrow E_{:V} - \Delta\mu - c_{\mu}\,\text{rate}\,\bar{E}_{\text{post}}, \quad c_\mu = 0.10$$
  Because $\text{softmax}(h^T E^T)$ is **exact invariant** to any uniform column vector shift across all $V$ rows ($\text{softmax}(z + c\mathbf{1}) = \text{softmax}(z)$), removing $\Delta\mu$ introduces zero logit bias while destroying the `+u_mean` negative-softmax cone pump (`||mean(dir)||: 7.0199 -> 0.0000`, absent-row `cos(dir, u): -0.221 -> +0.004`, active-row `in_batch` anti-cone pull `+0.167`).
- **Why Scale-Invariant (`64M -> 256M -> 45B` WSD):**
  $\tau = 0.25\,\bar{r}$ normalizes identically regardless of batch token count ($12\text{K}$ vs $131\text{K}$ tok/step); $\Delta\mu$ subtraction cancels exact per-step drift independent of $T$, and $c_\mu \cdot \text{rate}$ decays with $\eta(t)$ through WSD stable/decay phases (`45B`, `343K` steps), preventing long-run `s1` runaway (`135.7+ -> 94.7` / `PR 12.77 -> 37.55` in our 40-step CPU test).
- **Drop-In Python (`v27_optim.py` / `run_v27_rocm.py` Pass-3 Hook):**

```python
@torch.no_grad()
def d1_sinkhorn_step_gpu(opt_sink, p3_optim, *, vocab_rows: int = 16384, snr_k: float = 0.25, mean_relax: float = 0.10) -> None:
    """Drop-in wrapper around p3_optim.balanced_matrix: D1 only modifies tied_vocab; static_engram stays native."""
    if opt_sink is None:
        return
    for group in opt_sink.param_groups:
        grp_name = group.get("group", "")
        beta = float(group["momentum"])
        wd = float(group["weight_decay"])
        rate = float(group["lr"]) * float(group["gamma"])
        for p in group["params"]:
            if p.grad is None:
                continue
            state = opt_sink.state[p]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
            mom = state["momentum_buffer"]
            is_tied_vocab = grp_name == "tied_vocab" and p.size(0) >= vocab_rows
            if is_tied_vocab:
                g_v = p.grad[:vocab_rows]
                rn = torch.linalg.vector_norm(g_v.float(), dim=-1, keepdim=True)
                tau = snr_k * rn.mean().clamp_min(1e-8)
                g_v.mul_((rn / (rn + tau)).to(g_v.dtype))
                mu_pre = p.data[:vocab_rows].float().mean(dim=0, keepdim=True)

            if p3_optim is not None and p.is_cuda and wd == 0.0 and p.size(0) <= 262144 and p.numel() <= 16385 * 512:
                p3_optim.balanced_matrix(p, p.grad, mom, beta, rate)
            else:
                # CPU / fallback path matching v11_optim.BalancedNesterov
                g = p.grad.float()
                mom.lerp_(g, 1.0 - beta)
                look = torch.lerp(g, mom, beta)
                d = v11_optim.balance_direction(look)
                if wd:
                    p.add_(v11_optim.cautious_source(p.data.float(), d), alpha=-(rate * wd))
                p.add_(d, alpha=-rate)

            if is_tied_vocab:
                w_v = p.data[:vocab_rows].float()
                mu_post = w_v.mean(dim=0, keepdim=True)
                drift = mu_post - mu_pre
                w_v.sub_(drift)
                if mean_relax > 0.0:
                    w_v.add_(mu_post - drift, alpha=-(mean_relax * rate))
                p.data[:vocab_rows].copy_(w_v.to(p.dtype))
```

- **Overhead & Graph Safety:** Only `1` tensor `(16385, 512)`, `0` `.item()` syncs, `0` dynamic control flow (`< 0.05 ms / step`, `< 0.03%` vs `187 ms`).
- **Falsification Criteria:** Reject `D1` if at `64M` / `256M` (i) `rare` BPB degrades `> +0.0005` vs `V26_J3` (sign that Layer-0 `rms_norm` relied on initial `mu` offset -> set `mean_relax = 0.0`), or (ii) `||mean(emb[:V])||` drops below `0.15` prematurely at constant `Mix BPB` worse than `0.98640`.

---

### `D2` — `BoundedControlTaper`: Decoupled Gate-Vector Weight Decay + Early Token-Horizon Control/Canon Taper & Logit Prior Anchor

- **Target Mechanism:** `_is_v26_control` / `_is_v27_control` + `canon` (`adamw` groups ONLY; leaves global `0..85%` trunk LR completely untouched!).
- **Mathematical Derivation:**
  Autopsy showed two distinct species bundled under `mult=8.0, wd=0.0` in `control`:
  1. **Vector linear gates (`*.gate.weight`, `*.gate_ctx.weight`, `depth.*.query`):** Inner product $z = w^T [h;\dots]$ grows unboundedly as $\|w\|_2$ inflates ($\|h\|_2 \propto \sqrt{d} = 22.63$), saturating $\sigma(z) \to 10^{-5}$ (`SharedSemBank` `L3/L6/L9` dead `100%` at `z·gw_h = -19..-14`). Moving vector gates into `control_vec` (`initial mult = 4.0`, **`wd = 0.015`**) mirrors `memory.gates` (`wd=0.03, ||w||=0.70`) and `pointer.gate` (`wd=0.03, ||w||=1.39`), imposing a stationary norm equilibrium $\mathbb{E}[\|w\|^2]$ that prevents $\sigma(z)$ from ever hitting numerical saturation.
  2. **Scalar/logit gates (`depth.*.identity_logit`, `semantic.*.gate.bias`, `log_scale`, `log_tau`, `value_logits`):** Because $\sigma(\ell)$ has vanishing derivative $\sigma'(\ell) = \sigma(\ell)(1-\sigma(\ell)) \sim e^{-|\ell|}$, once `depth.11.identity_logit` crosses `3.5 -> 5.34`, zero decay traps it forever (`||g|| = 8e-6`). Applying a **token-horizon taper** (finishing by $T_{\text{ctrl}} = \min(4\text{B tokens}, 0.70\,D)$ for `control: 8 -> 1.5`, `control_vec: 4 -> 1.5`, `canon: 10 -> 2.5`) plus a tiny decoupled **LR-scaled logit soft-anchor** on `depth.*.identity_logit` toward healthy maximum `2.5` (activated only when $\ell > 2.5$: $\ell \leftarrow \ell - 0.004\,\eta_{\text{ctrl}}\,(\ell - 2.5)_+$) and on `semantic.*.gate.bias` (`wd = 0.01` toward `0.0`) guarantees continuous gradient recoverability.
- **Why Scale-Invariant (`64M -> 256M -> 45B` WSD):**
  Capping control/canon wakeup at `min(4B tokens, 0.70 * D_tokens)` prevents `J1`'s premature plateau lag at `64M`/`256M` while ensuring `45B` (`343K` steps) spends its remaining `39B` tokens (`91%` of compute!) with settled routing (`mult = 1.5/2.5`), `SharedSemBank` alive (`gate_mean > 0.05` instead of `0.00004`), and `DepthRoute` upper layers active (`identity_logit <= 3.0` instead of `5.34 -> 15+`). Crucially, `0%..85%` trunk LR stays `100%` identical to `V26_J3`.
- **Drop-In Python (`v27_optim.py`):**

```python
_CTRL_VEC_SUFFIXES = (".gate.weight", ".gate_ctx.weight", ".query")

def apply_d2_control_partition_and_step(opt, named_params: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Split H5 control into regularized vector gates (wd=0.015, mult=4) vs scalars (mult=8), preserving v27 ownership."""
    id_logits, sem_biases = [], []
    ctrl_vec_ps, ctrl_scalar_ps = [], []
    new_groups = []
    for g in opt.adamw.param_groups:
        if g.get("group") != "control":
            new_groups.append(g)
            continue
        for p in g["params"]:
            nm = next((k for k, v in named_params.items() if v is p), "")
            if nm.endswith(".identity_logit"):
                id_logits.append(p)
            elif nm.startswith("semantic.") and nm.endswith((".gate.bias", ".gate_ctx.bias")):
                sem_biases.append(p)
            if nm.endswith(_CTRL_VEC_SUFFIXES) and p.numel() >= 64:
                ctrl_vec_ps.append(p)
            else:
                ctrl_scalar_ps.append(p)
        if ctrl_scalar_ps:
            g["params"] = ctrl_scalar_ps
            new_groups.append(g)
        if ctrl_vec_ps:
            new_groups.append(
                {
                    **g,
                    "group": "control_vec",
                    "params": ctrl_vec_ps,
                    "lr": v11_optim.ADAM_PEAK * 4.0,
                    "mult": 4.0,
                    "weight_decay": 0.015,
                }
            )
    opt.adamw.param_groups = new_groups
    opt.refresh()
    return id_logits, sem_biases


def group_mult_d2(group: dict, step: int, steps: int, tokens_per_step: int) -> float:
    base = float(group["mult"])
    gname = group.get("group")
    if gname not in ("canon", "control", "control_vec"):
        return base
    # Token-horizon wake taper (independent of trunk schedule, finishes by min(4B tok, 70% of run))
    wake_tokens = min(4_000_000_000.0, 0.70 * steps * tokens_per_step)
    start_tokens = 0.15 * wake_tokens
    cur_tokens = step * tokens_per_step
    if cur_tokens <= start_tokens:
        return base
    u = min(1.0, (cur_tokens - start_tokens) / max(1.0, wake_tokens - start_tokens))
    s = 0.5 * (1.0 - math.cos(math.pi * u))
    end_mult = 2.5 if gname == "canon" else 1.5
    return base + (end_mult - base) * s


@torch.no_grad()
def d2_anchor_control_logits_(id_logits: list[torch.Tensor], sem_biases: list[torch.Tensor], ctrl_lr: float) -> None:
    """Zero-sync decoupled soft prior anchor preventing sigmoid death in DepthRoute & SemBank."""
    if id_logits:
        # Soft one-sided pull above 2.5 (sig(2.5)=0.924) so useful upper depth routing never hits 5.34 (99.98% null)
        alpha_id = 0.004 * ctrl_lr
        for p in id_logits:
            excess = (p.data.float() - 2.5).clamp_min(0.0)
            p.data.sub_((alpha_id * excess).to(p.dtype))
    if sem_biases:
        alpha_sb = 0.01 * ctrl_lr
        torch._foreach_mul_(sem_biases, 1.0 - alpha_sb)
```

- **Overhead & Graph Safety:** Runs on at most `14` `0-D` scalars (`_foreach_mul_` + `11` tensor subtracts = `< 0.01 ms`), zero `.item()` calls, zero new `NorMuon` constraints, and zero violations of `v27_optim.py` `not _is_v27_new_param(nm)` assertions on `"control"`/`"muon"`.
- **Falsification Criteria:** Reject if `D2` hurts `V26_J3` (`+0.0004` Mix BPB) OR if `SharedSemBank` `gate_mean` stays `< 0.01` at `256M` (`semantic.3/6/9` still failing to beat direct residual even when un-saturated — which would falsify `SemBank` usefulness rather than gate optimization).

---

### `D3` — `MonotonicDeepPolishCapSWA`: Strictly Monotonic `C^1` Polish (`0.045 -> 0.020`) + Horizon-Capped Triangular CPU SWA

- **Target Mechanism:** Final `15%` global LR tail (`schedule_factor_v27`) + late residual regularization (`apply_v27_cooldown`) + `GatedCPUSWA`.
- **Mathematical Derivation:**
  1. **Monotone tail polish.** J3 remains monotone after warmup. Its excess above the v2.5 cosine reaches 0.00852 of peak at step 4,700 (87.6%). The proposed smooth taper multiplies the baseline for $p > 0.85$ by the following factor.
     $$f_{D3}(p) = \eta_{\text{Base}}(p)\cdot \left[1 - \left(1 - \frac{\eta_{\text{end}}}{0.10}\right)\cdot \frac{1 - \cos(\pi u^{\gamma})}{2}\right], \quad u = \frac{p - 0.85}{0.15}, \quad \gamma = 1.8,\; \eta_{\text{end}} = 0.020$$
     - **$C^1$ smooth at $p=0.85$** ($f'_{D3}(0.85^+) = \eta'_{\text{Base}}(0.85)$ since $(u^\gamma)'|_{u=0} = 0$ for $\gamma > 1$).
     - The D3 tail is bounded above by the v2.5 cosine. The reported +0.00049 probe difference at step 4,831 is an observation about validation BPB. It does not show a rise in the J3 learning rate.
  2. **Pure Tail-Only Cooldown (All `4` `J2` Bugs Eliminated):** Keep `NorMuon mu = 0.95` constant, `z_loss = 1e-4` constant, and `experts.commit` unthrottled throughout warmup & training. Taper `memory`/`pointer` `drop_buf` gently **ONLY in the final `8%` (`p = 0.92..1.00`) from `0.10 -> 0.03`** (never `0.0` at `p=0.70`, preserving `code`/`rare` generalization!).
  3. **Triangular CPU SWA.** The implemented window spans $W = \max(16, \min(128, \mathrm{round}(0.015 T)))$ steps. The setting of 16 controls the stride, with 22, 18 and 17 snapshots at 1,372, 5,368 and 343,323 steps respectively. Snapshots preserve state tensor dtypes. Compare the raw probe to two weighted candidates.
     - `Tri-Full` ($w_k \propto k$, mean lag $(W-1)/3$: `6.7` steps @ `64M`, `26.7` @ `256M`, **`42.3` @ `45B` vs `J3` `4,287` (`101x` less bias)**!).
     - `Tri-Sharp` ($w_k \propto k^2$, mean lag $(W-1)/4$: `20.0` steps @ `256M`), selecting whichever minimizes single-pass `val` Mix BPB.
- **Why Scale-Invariant (`64M -> 256M -> 45B` WSD):**
  Using $\eta_{\text{Base}}(p)$ (the WSD cosine cooldown curve) times $s(u)$ works identically over any cooldown fraction (e.g. final `10%–15%` decay phase of `45B` `510M-A160M` WSD), while $W_{\max} = 128$ decouples SWA lag from $T = 343{,}000$ so bias $\le |\dot{L}|\cdot 42$ stays smaller than step-noise variance at every scale.
- **Drop-In Python (`v27_optim.py` / `v26_optim.py`):**

```python
def schedule_factor_d3(step: int, steps: int, *, tail_start: float = 0.85, eta_end: float = 0.020, power: float = 1.8) -> float:
    """Monotonic C1 polish: 0..85% bit-identical to V25_Base, 85..100% strictly <= Base down to 0.020."""
    warm = max(1, min(steps // 3, max(50, round(0.03 * steps))))
    if step <= warm:
        return step / warm
    cos_val = math.cos(math.pi * max(0, step - warm) / max(1, steps - warm))
    base = 0.55 + 0.45 * cos_val
    p = step / steps
    if p <= tail_start:
        return base
    u = min(1.0, (p - tail_start) / (1.0 - tail_start))
    s_u = 0.5 * (1.0 - math.cos(math.pi * (u ** power)))
    scale = 1.0 - (1.0 - eta_end / 0.10) * s_u
    return base * scale


def apply_d3_tail_cooldown(model, p: float, *, base_drop: float = 0.10, min_drop: float = 0.03) -> None:
    """Tail-only gentle dropout floor (never J2's dropout->0, mu->0.85, z_loss->2e-5, or warmup bias throttling)."""
    d = base_drop if p <= 0.92 else min_drop + (base_drop - min_drop) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (p - 0.92) / 0.08)))
    if hasattr(model, "memory") and hasattr(model.memory, "drop_buf"):
        model.memory.drop_buf.fill_(d)
    if hasattr(model, "pointer") and hasattr(model.pointer, "drop_buf"):
        model.pointer.drop_buf.fill_(d)


class HorizonCappedTriangularCPUSWA:
    """Zero-GPU-overhead CPU SWA: capped window W<=128, linear (w~k) & quadratic (w~k^2) candidates vs raw."""
    def __init__(self, steps: int, *, frac: float = 0.015, max_steps: int = 128, max_snaps: int = 16):
        self.steps = int(steps)
        win = max(16, min(max_steps, round(frac * steps)))
        self.start = max(1, steps - win)
        self.stride = max(1, round(win / max(1, max_snaps)))
        self.snaps: list[tuple[int, dict[str, torch.Tensor]]] = []

    def maybe_record(self, model, step_1based: int) -> bool:
        if step_1based < self.start or ((step_1based - self.start) % self.stride != 0 and step_1based != self.steps):
            return False
        cpu_sd = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        self.snaps.append((len(self.snaps) + 1, cpu_sd))
        return True

    def evaluate_and_gate(self, model, raw_mix_bpb: float, probe_fn) -> dict:
        if len(self.snaps) < 2:
            return dict(accepted=False, candidate="raw", snapshots=len(self.snaps), raw_bpb=raw_mix_bpb, swa_bpb=raw_mix_bpb)
        raw_sd = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        best_name, best_bpb, best_sd = "raw", raw_mix_bpb, raw_sd
        for cname, p_exp in (("tri_linear", 1.0), ("tri_quad", 2.0)):
            ws = [float(k) ** p_exp for k, _ in self.snaps]
            wsum = sum(ws)
            avg = {k: torch.zeros_like(t, dtype=torch.float32) for k, t in raw_sd.items()}
            for w_k, (_, snap) in zip(ws, self.snaps, strict=True):
                for k in avg:
                    avg[k].add_(snap[k].float(), alpha=w_k / wsum)
            cand_sd = {k: avg[k].to(dtype=raw_sd[k].dtype) for k in raw_sd}
            model.load_state_dict({k: v.to(device=next(model.parameters()).device) for k, v in cand_sd.items()}, strict=True)
            bpb = float(probe_fn(model))
            if bpb < best_bpb:
                best_name, best_bpb, best_sd = cname, bpb, cand_sd
        model.load_state_dict({k: v.to(device=next(model.parameters()).device) for k, v in best_sd.items()}, strict=True)
        return dict(accepted=(best_name != "raw"), candidate=best_name, snapshots=len(self.snaps), raw_bpb=raw_mix_bpb, swa_bpb=best_bpb)
```

- **Overhead & Graph Safety:** Zero change to Pass-3 step loop (`65.4K+ tok/s`), `<= 16` CPU snapshots (`~0.5 GB` host RAM each, `< 2 ms` async offload once per `5..8` steps).
- **Falsification Criteria:** Reject if at `256M` `D3` regresses vs `V26_J3` (`> 0.98640`) or if neither `tri_linear` nor `tri_quad` matches/beats `raw` at `eta_end = 0.020` (if `raw` is still better, test lowering `eta_end -> 0.015` before discarding SWA).

---

### `D4` — `ZeroSyncDeviceZClip`: Host-Sync-Free Disjoint ZClip (`_foreach_norm`) Isolating Routing Spikes from `NorMuon` Trunk

- **Target Mechanism:** Global `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` + host-synced `ZClipFilter` (`J5`).
- **Mathematical Derivation:**
  Autopsy proved two bugs in global `clip_grad_norm_` + `J5 ZClip`:
  1. Calling `.item()` every step stalls the async HIP/CUDA stream, dropping RX 7900 XTX Pass-3 throughput by `-16.9%` (`65.8K -> 54.7K tok/s`).
  2. In `V26_J3` (`||g||_matrix = 0.4208` vs `||g||_muon ~ 0.11`), **$>90\%$ of global `||g||^2` comes from `matrix + control` (`hc.proj`, `pointer.head_ctrl`, `router`, `gates`)**. A single-batch routing/HC spike scales global gradients by `1 / ||g||`, unnecessarily throttling `NorMuon` & `BalancedNesterov` trunk momentum!
  Partition parameters once at optimizer init into **2 disjoint gradient-clip domains**:
  - `routing_plane` (`matrix + control + control_vec + canon + bridge`): winsorized **device-only ZClip** with conservative hard ceiling `max_clip_route = 0.55` (filtering `head_ctrl` / `hc.proj` micro-spikes locally!).
  - `trunk_and_embed` (`muon + tied_vocab + static_engram + nodecay + keys + values`): winsorized **device-only ZClip** with ceiling `max_clip_trunk = 0.85` (never starved by routing spikes!).
  On-device EMA mean $\mu_t$ and variance $m_{2,t}$ live in scalar `0-D` device buffers updated via winsorized norms $\hat{g}_t = \min(g_t, \mu_{t-1} + 2.5\sigma_{t-1})$ (`torch._foreach_norm` -> `sum` -> `sqrt` -> `torch._foreach_mul_` — zero host syncs!). Verified numerically in CPU PyTorch: a `3.500` outlier after steady `0.60` steps is suppressed cleanly to `0.6255` without corrupting $\mu_t = 0.6009$.
- **Why Scale-Invariant (`64M -> 256M -> 45B` WSD):**
  $\alpha = 0.97$ corresponds to a stationary ~33-step window regardless of run length, while disjoint routing vs trunk clipping protects `45B` MoE/HC stability even when `MoE` routing transitions cause localized gradient spikes across `343K` steps. Also avoids `J5`'s early anchor conflict; if copy-anchor (`B3`) is enabled, keep detached `copy_anchor <= 0.005` strictly on `p >= 0.90`.
- **Drop-In Python (`v27_optim.py` / `run_v27_rocm.py`):**

```python
class DisjointDeviceZClip:
    """Zero-host-sync, CUDA-Graph-safe, two-domain ZClip replacing global clip_grad_norm_(1.0)."""
    def __init__(self, device: torch.device, *, alpha: float = 0.97, z_thresh: float = 2.5, max_clip: float = 0.85, eps: float = 1e-6):
        self.alpha = float(alpha)
        self.z_thresh = float(z_thresh)
        self.max_clip = float(max_clip)
        self.eps = float(eps)
        self.step_count = torch.zeros((), device=device, dtype=torch.int64)
        self.mu = torch.zeros((), device=device, dtype=torch.float32)
        self.m2 = torch.zeros((), device=device, dtype=torch.float32)

    @torch.no_grad()
    def step_clip_(self, params: list[torch.Tensor]) -> torch.Tensor:
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return torch.zeros((), device=self.mu.device, dtype=torch.float32)
        norms = torch._foreach_norm(grads)
        # Single scalar reduction over small norm tensors, zero CPU sync
        gnorm = torch.linalg.vector_norm(torch.stack([n.float() for n in norms]))
        self.step_count.add_(1)
        active = self.step_count >= 20
        is_first = self.step_count == 1
        thresh = self.mu + self.z_thresh * self.m2.clamp_min(1e-12).sqrt()
        dyn_max = torch.where(active & (gnorm > thresh), thresh.clamp_max(self.max_clip), gnorm.new_full((), self.max_clip))
        scale = (dyn_max / gnorm.clamp_min(self.eps)).clamp_max(1.0)
        torch._foreach_mul_(grads, scale)
        winsor = torch.minimum(gnorm, torch.where(active, thresh, gnorm))
        new_mu = torch.where(is_first, winsor, self.alpha * self.mu + (1.0 - self.alpha) * winsor)
        diff = winsor - new_mu
        new_m2 = torch.where(is_first, torch.zeros_like(winsor), self.alpha * self.m2 + (1.0 - self.alpha) * diff * diff)
        self.mu.copy_(new_mu)
        self.m2.copy_(new_m2)
        return gnorm
```

- **Overhead & Graph Safety:** Replaces `clip_grad_norm_(model.parameters(), 1.0)` with two disjoint calls (`route_clip(0.55)` on tiny routing tensors, `trunk_clip(0.85)` on trunk) using the exact same `torch._foreach_norm` + `torch._foreach_mul_` ops, `0` `.item()` calls, `~0 ms` delta (`>= 66.0K tok/s` Pass-3 target!), and `100%` Blackwell `sm_120` CUDA-Graph capturable.
- **Falsification Criteria:** Reject if Pass-3 throughput drops below `65,000 tok/s` OR if `route_clip = 0.55` under-trains `hc.proj` / `router` (`eff_experts` or `Mix BPB` degrades `> +0.0003` vs unclipped routing -> raise `max_clip_route` to `0.85`).

---

### `D5` — `PrecondSubspaceBalance`: Copy-Head `(2, 32, d)` `pointer.v` `NorMuon` + Calibrated `CWD` (`wd=0.01`) & Sparse-Hit `AdamW` (`beta2=0.99`)

- **Target Mechanism:** `_logical_shapes_v26` (`pointer.{q,k,v}.weight`), `pointer.v` `wd`, and `values`/`keys` `AdamW` second-moment conditioning (`bank.values`, `bank.{k1,k2,u}`).
- **Mathematical Derivation:**
  1. **Head-Split `(2, 32, d)` Across ALL `pointer.{q,k,v}.weight` + `wd=0.01` on `pointer.v`:**
     In `V26_J3`, `pointer.q` (`l2=29.55, PR=30.44/26.18`) and `pointer.k` (`l2=29.19, PR=30.47/26.71`) use internal `F.rms_norm`, whereas `pointer.v` (`l2=7.22, h0_PR=16.54, h1_PR=7.52/32`) feeds directly into the copy residual (`||g||/||w|| = 4x` higher!). Coupling `(64, 512)` in a single `polar5` + `wd=0.03` lets dominant Head 0 (`beta1=1.377`) collapse Head 1 (`beta1=0.085`). Reshaping ALL three `pointer.{q,k,v}.weight` cleanly as **`split=((2, 32, d),)`** (preserving exact **`r = 32`, `r % 32 == 0`, `ld = 512 % 32 == 0`** verified inside `V27MuonPlan` on both `J3` and `Z_Stack`!) orthogonalizes each copy head independently, while placing `pointer.v` in its own `(64, d)` `muon` group with **`weight_decay = 0.01`** (vs `0.03`) arrests `3x` excess `CWD` collapse so Head 1 recovers balanced expressivity (`PR -> 20+`) without tuning model architecture.
  2. **Sparse-Retrieval `AdamW` Second-Moment Calibration (`values` & `keys`):**
     Both `bank.values.weight` (`g_rms = 1e-6`) and `bank.{k1,k2,u}` (`g_rms = 2e-6`) are sparsely addressed per batch (`~95%+` rows receive tiny/zero gradient on any single batch, while `AdamW beta2 = 0.95` decays $v_t$ by `0.95^k` across inactive steps, causing `~4.4x` step-size overshoot whenever a key/value is next retrieved!). Setting **`betas=(0.90, 0.99), eps=1e-6`** on `values` and `keys` (per-group `betas/eps` verified cleanly in PyTorch `AdamW.step`) matches EMA second-moment horizon (`100` steps) to semantic sparse addressing, plus micro-decay **`wd = 0.005` on `bank.values`** stabilizes bank norm across `343K` steps without `J2`'s `-8.5%` collapse.
- **Why Scale-Invariant (`64M -> 256M -> 45B` WSD):**
  `(2, 32, d)` head orthogonality depends solely on model dimension (`d=512` or `510M` head dims `r % 32 == 0`), never token horizon; `(0.90, 0.99)` stabilizes sparse memory updates over both `5.4K` and `343K` steps as semantic specialization sharpens.
- **Drop-In Python (`v27_optim.py`):**

```python
def apply_d5_preconditioning(model, opt, v26: frozenset[str], *, peak: float = v11_optim.MUON_PEAK) -> None:
    """Apply D5 on top of build_v27_optimizer: (2,32,d) pointer.{q,k,v} split, pointer.v wd=0.01, sparse beta2=0.99."""
    if not getattr(model, "balanced", False):
        return
    pv = model.pointer.v.weight
    # 1. Isolate pointer.v from (64, d) muon group with (2, 32, d) split & wd=0.01; split pointer.{q,k} as (2, 32, d)
    split_2x32 = ((2, 32, model.c.d),)
    if min(split_2x32[0][-2], split_2x32[0][-1]) % 32 != 0:
        raise RuntimeError(f"D5 pointer split violates r % 32 == 0: {split_2x32}")
    new_muon = []
    pv_group = None
    for g in opt.muon.param_groups:
        ps = g["params"]
        if g.get("shape") == tuple(pv.shape):
            qk = [p for p in ps if p is not pv]
            if qk:
                g["params"] = qk
                g["split"] = split_2x32
                new_muon.append(g)
            if any(p is pv for p in ps):
                pv_group = {
                    **g,
                    "split": split_2x32,
                    "params": [pv],
                    "weight_decay": 0.01,
                }
        else:
            new_muon.append(g)
    if pv_group is not None:
        new_muon.append(pv_group)
    opt.muon.param_groups = new_muon

    # 2. Sparse semantic keys/values second-moment stability
    for g in opt.adamw.param_groups:
        if g.get("group") == "values":
            g["betas"] = (0.90, 0.99)
            g["eps"] = 1e-6
            g["weight_decay"] = 0.005
        elif g.get("group") == "keys":
            g["betas"] = (0.90, 0.99)
            g["eps"] = 1e-6
    opt.refresh()
```

- **Overhead & Graph Safety:** `+1` small `(2, 32, 512)` `V27MuonPlan` group (`~5 us` kernel launch), `0` extra `AdamW` groups (`0` kernel launches added), verified `r = 32 % 32 == 0` and `V27MuonPlan` compatible on both `V26_J3` and `Z_Stack` (`Q1–Q5 + P1–P5`).
- **Falsification Criteria:** Reject if `pointer.v` norm inflates `> 30` with `DualCopyDoc` `lam_mean` collapsing, OR if `code`/`lambada` regress `> +0.0005` vs `V26_J3` (`beta2=0.99` too sluggish for `bank.values` -> revert `values` `betas` to `(0.90, 0.97)` while keeping `(2, 32, d)` `pointer.v` split).

---

## 4. Self-Killed Ideas (Audited & Rejected Before Wave 11 GPU Runs)

1. **`[4, 65536, 16]` Subtable-Isolated `static_engram` Sinkhorn Kernel Rewrite — SELF-KILLED:** Measured on `V26_J3` step-`5,368` backward pass: `[262144, 16]` global Sinkhorn and `[4, 65536, 16]` per-subtable Sinkhorn match to **`cos = 0.9994–0.9998`** with identical L2 norms (`[350.72, 350.66, 351.00, 368.56]` to 4 digits). Native Pass-3 `p3_optim.balanced_matrix` is already near-exact.
2. **Symmetric `0.85 -> 1.00` Aggressive Polish (`scale` dropping to `0.020` with linear $u$ or $\gamma \le 1$) — SELF-KILLED:** Computed exact integral: cutting `tail15_int` by `-36.5%` (`94.55 -> 60.08`) risks `H4`-style mid-tail LR starvation. Replaced by $\gamma = 1.8$ keeping `tail15_int = 71.88` (`99.23%` of total LR integral) while hitting `0.020`.
3. **Hard Sparse Masking on `emb.weight` (`g_norm > tau`, `J4`-style) — SELF-KILLED:** Hard thresholding truncates multi-step momentum carryover (`~20 -> 1` step on rare tokens), risking `J4`'s `+0.00213` lag. Replaced by smooth rational weighting $r_v / (r_v + 0.25\bar{r})$.
4. **Resurrecting Any `J2` Early Cooldown Sub-Component (`mu=0.85`, `z_loss=2e-5`, warmup `bias_rate` throttling, `dropout -> 0`) — SELF-KILLED:** Directly convicted of flipping `+0.00222` and erasing `J3`'s `-0.00406` gain (`-15%` `sem.out`, `10.9x` `MoE` EMA collapse, `+0.00690` `code` loss).
5. **Host-Synced `ZClip` or Extra Pass over Parameters — SELF-KILLED:** Convicted by `J5`'s `-16.9%` throughput penalty (`65.8K -> 54.7K tok/s`). Replaced by zero-sync `DisjointDeviceZClip`.
6. **Naive Dim-0 Head Splitting on `memory.out.{0,1}` (`(512, 128)`) — SELF-KILLED:** `memory.out.{0,1}` already maintain high isotropy (`PR = 73.2 / 84.3` out of `128`), and `4 x 32 = 128` sits along `in_features` (`dim=1`), not `dim=0`, so dim-0 slicing without transpose cannot isolate attention sub-heads.

---

## 5. Recommended Wave 11 Ablation Ladder & Transfer Projections

Run single-arm ablations at `64 MiB` (fast speed + sanity check) and confirm on full `256 MiB` (`5,368` steps) on top of `V26_J3` (`0.98640`, `65.4K tok/s`), plus a combined `D_Stack` (`D1+D2+D3+D4+D5`) arm and compatibility run atop the winning Wave 11 architecture stack:

| Arm | Target Mechanism | Key Forensic Justification | Expected `ΔMix @ 256M` vs `V26_J3` (`0.98640`) | `45B` (`510M-A160M` WSD) Transfer | Expected Pass-3 `tok/s` (`>= 65K`) |
|---|---|---|---:|---|---:|
| **`D1`** | `tied_vocab` Sinkhorn (`SoftSNR` + zero-drift center) | Cures `438,000x` `\|\|mean(dir)\|\|=7.02` cone pump (`s1=131.8, PR=14.6, zero_hit cos=+0.90`) | `-0.0008 .. -0.0018` | **Stronger (`+++`)**: stops `343K`-step embedding cone saturation | `65.3K – 65.4K` (`-0.03 ms`) |
| **`D2`** | `control` `wd=0.015` vectors + token taper + logit prior | Cures `SemBank` `100%` gate death (`-19..-14`) & `depth.11=5.34` (`99.98%` null) | `-0.0010 .. -0.0025` (when `SemBank` alive; higher on `Z_Stack`) | **Critical (`++++`)**: keeps `SemBank` & `DepthRoute` alive for `45B` | `65.4K` (`~0 ms`) |
| **`D3`** | `C^1` tail polish (`0.020`) + capped Tri-SWA (`W<=128`) | Removes J3 excess over the v2.5 cosine near 87.6% (`+0.0085`), lowers noise `7.86`, cuts SWA lag `2.5x..101x` | `-0.0012 .. -0.0022` | **High (`+++`)**: WSD decay phase reaches `0.020` & bounded SWA lag `<= 42` st | `65.4K` (`~0 ms`) |
| **`D4`** | `DisjointDeviceZClip` (`route 0.55` vs `trunk 0.85`, 0 `.item()`) | Removes `>90%` routing variance from trunk clip; eliminates `J5` `-16.9%` sync tax | `-0.0002 .. -0.0006` (+ `+0.8K tok/s` recovery) | **High (`++`)**: stabilizes long-run `MoE`/`HC` spikes cleanly | **`65.8K – 66.2K`** (`0` sync) |
| **`D5`** | `pointer.{q,k,v}` `(2,32,d)` split + `v wd=0.01` + `beta2=0.99` | Rescues `pointer.v` Head-1 collapse (`h1_PR=7.52`, `4x` L2 drop) & sparse `SemBank` step blowup | `-0.0004 .. -0.0010` | **High (`+++`)**: preserves CopyDoc Head 1 & `SemBank` precision over `343K` steps | `65.3K – 65.4K` (`~0.01 ms`) |
| **`D_Stack`** | **`D1 + D2 + D3 + D4 + D5`** (all additive & orthogonal) | Full-stack dynamics without `H1`/`J4`/`H4`/`J1`/`J2` failure modes | **`-0.0030 .. -0.0055`** (`~0.981–0.983 BPB`) | **Essential WSD Foundation (`++++`)** | **`>= 65.3K tok/s`** |

### Strict Verification & Gate Protocol

1. **Stage 0 (CPU, `0%` GPU):** Assert `1-to-1` parameter ownership, `r % 32 == 0` across every `V27MuonPlan` slice, zero `.item()` calls inside step, and exact zero-inference checkpoint shape equivalence vs `V26_J3`.
2. **Stage 1 (`64 MiB`, `1,372` steps):** Pass gate: every `D1–D5` beats or matches `V26_J3` (`1.14504`) with `tok/s >= 65,000` (`D4 >= 65,500`) and `min_exp >= 1`.
3. **Stage 2 (`256 MiB`, `5,368` steps):** Verify `5/5` domain breadth (especially `code` and `rare`), confirm `SemBank` `gate_mean > 0.05` (`D2`), `depth.11.identity_logit <= 3.0` (`D2`), `emb.weight` `PR > 20` (`D1`), `pointer.v` `h1_PR > 15` (`D5`), `Tri-SWA accepted = True` (`D3`), and full `tok/s >= 65,000`.
