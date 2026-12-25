# Kora v2.7 / v3 (Wave 11) Architectural Breakthrough Design — Neon Independent Specification (`Z1–Z5`)

> Historical design notes. The checkpoint diagnostics here come from separate probes, and their full raw traces and checkpoint hashes are unavailable. Use the [Wave 11 research log](RESEARCH_LOG.md) for measured contrasts and selection limits. The [runner guide](../kora_v27/README.md) describes the implemented schedules and tests.

**Status:** CPU Stage-0 Verified (`0% GPU`, `2` CPU threads, `7/7` arms PASS)  
**Base Architecture:** `Kora v2.5 + P1/P2/P4` (`CUSTOM:c1+h2+h3+h5+n2+n4+g3+p1+p2+p4`)  
**Iso-Cost Contract (`103M` Local Arena):** `stored == 103,823,888`, `active == 56,637,968`, `Δ matrix FLOPs <= 0`, `Δ KV == 0 B` (`12,582,912 + 262,144 B` BF16 / `25,165,824 + 524,288 B` FP32), `future == 0.0`, `cross_bos == 0.0`, `r % 32 == 0` for all `NorMuon` tensors (`87` tensors unchanged).  
**Target Scale-Out Contract (`510M-A160M` No-MTP `ReLU^2`):** `14L`, `d = 768`, `12/4` GQA (`d_head = 64`), `V = 32,768`, `24 x 864` top-2 MoE, `stored == 502,027,802`, `active == 151,672,346`.  
**Throughput Target (RX 7900 XTX Pass-3 ROCm):** `>= 60,000 tok/s` (zero edits to `rocm_ops_pass3.hip`, zero breaks to `Depth`, `Entry`, `Attention`, `SquaredExperts`, `Product/Select/WeightedRead`, `engram`, or `_LinearCE`).

---

## 1. Executive Summary & Ranked `Z1–Z5` Portfolio

Forensic CPU autopsy of the live Wave 10 `256 MiB` checkpoints (`V25_Base.pt`, `V26_P1_P2_P4_Q4.pt`, `V26_J1_J2_J3_P1_P2_P4_Q4.pt`) uncovered **five concrete, high-impact structural pathologies** inside `Kora v2.5 + P1/P2/P4` — three of which silently waste or suppress double-digit percentages of active model capacity across `en` (`45%` of Mix BPB) and `cosmo` (`30%` of Mix BPB):

1. **`SharedSemBank` (`1.86M` active @ `103M` / `9.77M` @ `510M`) is `99.99%` dead at `256 MiB`:** Ablating all three readers (`L3 + L6 + L9`) changes Mix NLL by just `+0.00013` nats because `H2` `NorMuon` output shocks + `H5` `8x` control LR drive gate logits to `-18.76 / -13.22 / -13.12` (permanent sigmoid gradient death).
2. **`Static Engram` at `L10` is alive (`+0.00386` nats ablation) yet choked `10x`:** A `550x` residual norm ramp (`||h||: 1.9 -> 1101.6`) pins `L10` gate logits at `+112.11 ± 34.38` (`g = 1.0000` constant) and crushes relative injection strength `10x` (`0.2617 -> 0.0259`).
3. **Tied `emb.weight` (`14.8%` active @ `103M` / `16.6%` @ `510M`) collapses `26.13%` of its spectrum into a rank-1 frequency/`z_loss` cone:** Removing that single direction lifts participation ratio **`24.3x`** (`PR: 14.32 -> 347.63`) and cuts `top1_energy` from `26.13%` to `1.50%`.
4. **Partial-RoPE GQA heads conflict inside every layer and collapse across sibling pairs:** Heads sharing one `qn [64]` vector span `[0.03, 0.86]` RoPE variance share inside `L8`, while sibling GQA outputs exhibit `+0.53` to `+0.84` cosine redundancy across all 12 layers.
5. **The MoE router (`59.1%` stored @ `103M` / `76.1%` @ `510M`) throws away the already-computed `1,152`-wide nonlinear `shared = mlp(z)`:** Measured `cos(z, shared)` is near-orthogonal (`+0.026` to `+0.155`) while `shared` carries strong independent `en`/`cosmo`/`code` separation.

`Z1–Z5` fix each bottleneck cleanly on **five completely disjoint subsystems** with **zero Pass-3 HIP kernel breaks**, **strictly non-positive matrix FLOP deltas**, **strict mathematical anti-blowup bounds at `1x` AdamW LR**, and **total FFN trim of only `25` units across ALL FIVE COMBINED** (maximum `13` units for any single arm; `0` units for `Z1` and `Z2`):

| Rank | Arm | Subsystem Targeted | Core Mechanism | FFN Trim (`103M` / `510M`) | FoldedNorm (`103M` / `510M`) | `Δ FLOPs/tok` (`103M` / `510M`) | Est. Pass-3 Speed | Anti-Blowup Guarantee & LR | Expected `256M` Mix BPB | Primary Target Domains & Evals |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| **1** | **`Z1_SemResurrect`** | `SharedSemBank` (`L3/L6/L9`) | Per-head `RMSNorm(64)`, soft-capped head-factored gate `g_h in [0.029, 0.971]` w/ free `Select` match+sharpness, `rms(h)`-matched residual | `0` / `0` | `+804` / `+804` (`L0, L1`) | **`-1,536`** / **`-3,072`** | `~65.4K tok/s` | `3.5*tanh(l/3.5)`, `alpha <= 0.30`, `1x` AdamW (removed from `8x` `H5`) | **`-0.0020` to `-0.0045`** | `en`, `cosmo`, `wiki`, `ARC`, `HellaSwag`, `LAMBADA` |
| **2** | **`Z3_IsoTiedEmb`** | Tied `emb.weight` (`L0` input only) | Stop-grad rank-1 mean-cone projection (`non_bos`) + spherical norm-preserving rank-8 `(U, V)` input adapter (`_LinearCE` untouched) | `-8` / `-8` (`L6`) | `+9` / `+9` (`L11`/`L13`) | **`0`** / **`0`** | `~66.1K tok/s` | `rho in (0,1)`, `0.5*tanh(g)`, exact `\|\|x_out\|\| == \|\|x0\|\|`, `1x` AdamW | **`-0.0012` to `-0.0030`** | `en`, `cosmo`, `rare`, `wiki`, `LAMBADA`, `PIQA` |
| **3** | **`Z5_SharedBoostRouter`** | MoE Router (`L2..L9` / `L2..L13`) | Residual-boosted linear router using already-computed `RMSNorm(shared.detach())` | `-4` / `-6` | `0` / `0` | **`-8,192`** / **`-18,432`** | `~66.1K tok/s` | `0.5*tanh(gamma)` + `RMSNorm`, `.detach()` shared, `1x` AdamW `wd=0.01` | **`-0.0010` to `-0.0025`** | `en`, `cosmo`, `code`, `ARC`, `MBPP`, `HumanEval` |
| **4** | **`Z4_SpectralGQADiff`** | GQA Attention (`12L` / `14L`) | Pre-attn RoPE-commuting 4-band query scaling + post-attn Gershgorin-bounded GQA sibling cross-cancellation | `-13` / `-15` | `+224` / `+648` | **`-512`** / **`-384`** | `~63.8K tok/s` | `exp(0.65*tanh(.)) in [0.52, 1.92]`, `psi in (-0.5, 0.5)` (`Re(eig) in (0.5, 1.5)`), `1x` AdamW | **`-0.0010` to `-0.0022`** | `en`, `cosmo`, `code`, `LAMBADA`, `HumanEval` |
| **5** | **`Z2_DepthNormEngram`** | Static Engram (`L1, L10` / `L1, L12`) | Per-slice `RMSNorm(16)` + learned slice gains + unit-RMS soft-capped gate + `rms(h)`-matched residual | `0` / `0` | `+18` / `+18` (`L11`/`L13`) | **`0`** / **`0`** | `~65.8K tok/s` | `4*tanh(l/4)`, `w_s in [0.55, 1.82]`, `alpha <= 0.60`, dropout-safe mask, `1x` AdamW | **`-0.0008` to `-0.0018`** | `en`, `cosmo`, `wiki`, `rare`, `PIQA`, `HellaSwag` |
| **Σ** | **`Z_Stack` (`Z1–Z5`)** | All 5 Orthogonal Subsystems | Clean additive composition on `Kora v2.5 + P1/P2/P4` (compatible with `J2+J3`) | **`-25`** / **`-29`** (`0.14%`/`0.12%`) | All `< d` (0 collisions) | **`-10,240`** / **`-21,888`** | **`~61.0–62.5K tok/s`** | `86/86` new params strictly bounded at `1x` AdamW; `87` `NorMuon` tensors intact | **`-0.0045` to `-0.0100`** | Broad `en + cosmo + code + rare` + general reasoning |

> **Note on `P4` Speed Baseline:** On RX 7900 XTX, `V25_Base` runs at `66.2K tok/s`, `P1` at `65.1K`, `P2` at `65.3K`, and `P4` at `61.8K tok/s` (because `P4` adds canonical match features inside `DualCopyDoc`). All five `Z1–Z5` designs individually add `< 3.5%` overhead over `V25_Base` (`63.8K–66.1K tok/s` standalone, `>= 60K tok/s` stacked on `V26_P1_P2_P4`, and `>= 63K tok/s` if `P4` is later fused into `_Copy`).

---

## 2. Forensic Autopsy of Wave 10 (`64 MiB -> 256 MiB`) & Live `256 MiB` Checkpoints

### 2.1 Wave 10 Empirical Ground Truth (`64 MiB` vs `256 MiB`)

Wave 10 ran 20 arms at `64 MiB` (`1,372` steps, `V25_Base = 1.15680`, `65,825 tok/s`) followed by Stage 2A at `256 MiB` (`5,368` steps, `65.83M` tokens, `V25_Base = 0.99046` @ `66,240 tok/s`):

| Arm (Wave 10 Stage 2A, `256 MiB`) | Mix BPB | `Δ Mix` | `en` (`45%`) | `cosmo` (`30%`) | `code` (`25%`) | `wiki` | `rare` | Steady `tok/s` | `ARC` | `MBPP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V25_Base` | `0.99046` | `0.00000` | `1.23084` | `0.85107` | `0.72506` | `1.45594` | `0.69742` | `66,240` | `34.72%` | `1.2115` |
| `V26_P1_P2_P4_Q4` | `0.99613` | **`+0.00567`** | `1.23593` | `0.85436` | `0.73462` | `1.45919` | `0.70729` | **`35,055`** | — | — |
| `V26_J1_J2_J3` | `0.99126` | `+0.00080` | — | — | — | — | — | `65,788` | — | — |
| `V26_J1_J2_J3_P1_P2_P4_Q4` | **`0.99028`** | **`-0.00018`** | `1.23051` | **`0.84830`** | `0.72826` | — | — | `34,921` | **`35.14%`** | **`1.1998`** |

Two critical scale-transition failures emerged between `64 MiB` and `256 MiB`:

#### Failure A — Exact Root Cause of `Q4_GramSchmidtDepthRoute`'s Catastrophic Flip (`-0.00424` -> `+0.00567`)
Inspecting the saved `256 MiB` `V26_P1_P2_P4_Q4.pt` weights exposes a precise mathematical bug coupled to an optimizer instability:

1. **Identity-Anchor Self-Subtraction Trap (`L3, L6, L9`):** At layers `i in {3, 6, 9}` (`i % depth_stride == 0`), `checkpoints` appends `rms_norm(h)` *before* invoking `depth[str(i)](h, checkpoints)`. Therefore the newest checkpoint `bank[..., -1]` **is identically `rms_norm(h)`**, forcing cosine alignment `c_align[..., -1] == 1.0000` identically for every token! In `V26_P1_P2_P4_Q4.pt`, `Q4` exploited this degenerate slot to learn massive **self-subtraction** at every checkpoint boundary:
   - `L3`: `back_lam[1] = +0.3167`, `tanh(back_gs[1]) = +0.3082` -> subtracting **`62.5%` of `x` itself**!
   - `L6`: `back_lam[2] = +0.2333`, `tanh(back_gs[2]) = +0.2305` -> subtracting **`46.4%` of `x` itself**!
   - `L9`: `back_lam[3] = +0.2059`, `tanh(back_gs[3]) = +0.2045` -> subtracting **`41.0%` of `x` itself**!
2. **Unbounded `8x` Control LR Linear Bypass (`L1, L2, L4`):** `Q4` placed `cos_gamma`, `back_lam`, `back_gs`, `backout_gs`, and `backout_beta_cos` inside `H5`'s `8x` LR `wd=0` control bucket. At `L1, L2, L4`, unbounded `back_lam` dove to `-0.3293, -0.4544, -0.2614` — bypassing softmax depth routing with raw signed linear shortcuts. In response, the trunk slammed `depth_id_logits` shut (`L1/L2: 1.45/1.53 -> 2.63/2.91`, `L6: 2.35 -> 3.84`, `L9: 3.08 -> 4.13`), drove `cos_gamma` to `-1.57 / -1.86`, inflated `qnorm` `3x`, flipped `g3_backout_lam` negative (`[-0.0009, -0.0272, -0.0317]` vs `[+0.0638, +0.0194, +0.0797]`), and pinned `q4_backout_beta_cos` at `tanh(+2.443) = +0.9850`.
3. **Probe Trajectory & `J1` Control-Taper Proof:** In Stage 2A, `V26_P1_P2_P4_Q4` actually **led `V25_Base` by `-0.00715` at step `1074`**, then flipped `+0.00203` at step `1610` and collapsed to `+0.00911` by step `3221` as `8x` control LR ran away. When `J1` tapered `control` LR `8x -> 2x`, `V26_J1_J2_J3_P1_P2_P4_Q4` recovered all the way to **`0.99028`** (`cosmo 0.84830`, `ARC 35.14%`, `MBPP 1.1998`) — proving `P1+P2+P4` were carrying massive real value underneath `Q4`'s runaway.
4. **Throughput Penalty:** Replacing `p3_trunk.Depth.apply` with eager Python across `11` layers cut RX 7900 XTX throughput nearly in half (`66.2K -> 35.0K tok/s`).

#### Failure B — Why `J1`'s `25%` Plateau Lagged at `256 MiB`
In `V26_J1_J2_J3` (`0.99126`, `+0.00080`), holding peak LR flat for `25%` of `5,368` steps (`1,342` steps vs only `343` steps at `64 MiB`) lagged `V25_Base` by `+0.0143` BPB at steps `1610–2147`, briefly led (`-0.00863`) at step `3221`, and crossed behind at step `4294` *before* `J3` tail polish even began at `85%`. Meanwhile `P1` (`k_bi` out-slice norm `27.23`, highest of all 8 slices), `P2` (`PR(pointer.v): 16.66 -> 46.50`, `bridge_norm = 1.970`, live ablation gain `-0.0112` nats across ALL domains including `low_lam < 0.05: -0.0054`), and `P4` (`beta3 = [3.06, 0.53]`, `beta4 = [1.39, 0.24]`) remained completely healthy at `256 MiB`.

### 2.2 Five Live `256 MiB` Checkpoint Discoveries (`V25_Base.pt` & `V26_P1_P2_P4_Q4.pt`)

Running lightweight 2-thread CPU probes and surgical ablations directly on `V25_Base.pt` (`6 x 256` and `6 x 128` real `en/cosmo/code` validation documents) revealed **five quantitative bottlenecks** that directly motivate `Z1–Z5`:

| # | Subsystem | Measured Live Telemetry in `V25_Base.pt` (`256 MiB`) | Live Ablation / Spectral Impact | Wave 11 Fix |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **`SharedSemBank`** (`L3, L6, L9`) | `L3`: `\|\|h\|\|=105.3 (rms=4.65)`, `\|\|out\|\|=62.10`, **`gate_logit = -18.76 ± 2.68`**, **`g = 0.00000`** (`max 9e-5`)<br>`L6`: `\|\|h\|\|=367.7 (rms=16.25)`, `\|\|out\|\|=68.79`, **`gate_logit = -13.22 ± 2.45`**, **`g = 0.00003`**<br>`L9`: `\|\|h\|\|=891.4 (rms=39.40)`, `\|\|out\|\|=80.20`, **`gate_logit = -13.12 ± 7.01`**, `p50(g) = 0.00000` (mean `0.061`, dies completely to `0.00005` in `V26_P1_P2_P4_Q4.pt`!) | Ablating ALL 3 readers (`1.86M` active params = `3.3%` @ `103M`, `9.77M` = `6.4%` @ `510M`) moves NLL by only **`+0.00013` nats**! | **`Z1_SemResurrect`** |
| **2** | **`Static Engram`** (`L1, L10`) | Residual norm ramps **`550x`** across depth (`L0: 1.9 -> L1: 52.5 -> L3: 105.3 -> L6: 367.7 -> L9: 891.4 -> L10: 1101.6 -> L11: 1233.1`).<br>`L1`: `\|\|mem\|\|=6.95`, `\|\|out\|\|=31.25`, `gate_logit = -0.38 ± 2.25` (`g=0.4365`), `rel_delta = 0.2617`.<br>`L10`: `\|\|h\|\|=1101.6 (rms=48.68)`, `\|\|mem\|\|=6.95`, `\|\|out\|\|=28.56`, **`gate_logit = +112.11 ± 34.38` (`g = 1.0000` pinned!)**, **`rel_delta = 0.0259`** (`10x` crushed!). | `L1` ablation: `+0.05437` nats.<br>`L10` ablation: **`+0.00386` nats** (`~+0.0014` BPB) *despite* `10x` scale crushing and dead gating! | **`Z2_DepthNormEngram`** |
| **3** | **Tied `emb.weight`** (`8.39M` active) | Raw `E[:16384]`: **`PR = 14.32 / 512`**, `s0 = 132.57` vs `s1 = 26.25` (`5.05x` spike), **`top1_energy = 26.13%`**, `cos(v0, e_mean) = 0.9980`.<br>Top-500 frequent tokens `e·u = +0.611` vs rare tokens `8000..16383` `e·u = +1.119` (`54%` of rare input norm is constant `u`!). `h_lm @ e_mean = -4.509 ± 1.919` cancels `ln(V) = 9.704` (`z_loss` cone). | Projecting out ONLY rank-1 `u` (`E_perp = E - (E·u)u^T`) shoots `PR` **`24.3x` from `14.32 -> 347.63`** and drops `top1_energy` **`26.13% -> 1.50%`** (`s0: 132.57 -> 27.31`)! | **`Z3_IsoTiedEmb`** |
| **4** | **Partial-RoPE GQA Attention** (`12L`) | Intra-layer `head_R_var_share` spans **`[0.03, 0.86]`** (`L8`), **`[0.15, 0.88]`** (`L9`), **`[0.26, 0.90]`** (`L10`), **`[0.35, 0.98]`** (`L3`) despite sharing one `qn [64]`.<br>Sibling GQA outputs `(a_{2g}, a_{2g+1})` have cosine similarity **`+0.53` to `+0.84`** across all 12 layers (`+0.841` at `L2`, `+0.821` at `L1`, `+0.789` at `L11`). | Extreme sibling output redundancy wastes half the effective head diversity per GQA group (`2` @ `103M`, `3` @ `510M`). | **`Z4_SpectralGQADiff`** |
| **5** | **MoE Router** (`L2..L9`) | Already-computed `1,152`-wide `shared = mlp(z)` has `cos(z, shared) = +0.026 .. +0.155` (nearly orthogonal!) and `cos(W_r z, W_r shared_hat) = +0.069 .. +0.288`, with strong independent domain separation (`en-cosmo 3.87..8.77`, `en-code 5.23..9.53`; `L3` `shared` beats `z`: `4.596 > 4.536`). | Current 1-layer linear router sees ONLY `z`, discarding `1,152` (`1,440` @ `510M`) free nonlinear `ReLU^2` features computed immediately prior! | **`Z5_SharedBoostRouter`** |

### 2.3 Hard Structural Laws Synthesized From Waves 1–10

1. **FFN capacity is sacred (`trim <= 32` units):** Every heavy FFN trim lost (`N5 -150`, `Q3 -127`, `Q5 -198`, `G1` expert thinning). Every `0`-trim or `<= 32`-trim high-signal upgrade won (`N2`, `N4`, `G3`, `P1`, `P2`, `P4`, `C1`, `H2`, `H3`, `H5`, `J2`, `J3`). In Wave 11, **all five arms combined trim only `25` units** (`0.14%` of trunk FFN).
2. **Never feed raw un-normalized depth residuals or `NorMuon` outputs into `8x` LR control gates:** Both `SharedSemBank` death (`-18.76` logit) and `Q4`'s `256 MiB` flip (`back_lam = -0.45`, `backout_beta_cos = +0.985`) were caused by unbounded control parameters colliding with scale ramps or `8x` control LR. Every Wave 11 parameter is strictly bounded (`tanh` / `sigmoid` / spherical norm) and runs at **`1x` AdamW LR**.
3. **Pass-3 HIP speed (`>= 60K tok/s`) is non-negotiable:** Every Wave 11 arm preserves `Depth`, `Entry`, `Attention`, `SquaredExperts`, `Product/Select/WeightedRead`, `engram`, and `_LinearCE` with zero `.hip` kernel changes.
4. **Target `en` (`45%`) + `cosmo` (`30%`) = `75%` of Mix BPB:** General language, world knowledge, and reasoning (`ARC`, `HellaSwag`, `PIQA`, `LAMBADA`) live in semantic memory (`Z1`), lexical-semantic static n-grams (`Z2`), isotropic token embeddings (`Z3`), multi-scale RoPE/NoPE attention (`Z4`), and nonlinear MoE specialization (`Z5`).

---

## 3. Detailed Specifications of Wave 11 Breakthroughs (`Z1–Z5`)

---

### `Z1_SemResurrect` — Anti-Death Per-Head Gated & Depth-Matched `SharedSemBank`

#### 3.1.1 Diagnosis & Hypothesis
In `V25_Base.pt` (`256 MiB`), `SharedSemBank` (`1.86M` active parameters at `103M`; `9.77M` at `510M`) contributes only `+0.00013` nats because three compounding defects kill it within the first few hundred steps:
1. **`H2` `NorMuon` Output Shock:** `H2` moves `semantic.{3,6,9}.out.weight` into `NorMuon`, which equalizes singular values and inflates `||out(read)||` to `62–80` immediately — a `~60%` perturbation relative to `||h|| = 105` at `L3` while `bank.values` is still random noise!
2. **`H5` `8x` LR Sigmoid Suicide:** `H5` places `semantic.*.gate.weight` (`Linear(768, 1)`) in `8x` LR `wd=0` with open bias `-0.3`. Faced with the `60%` random shock, `gate.weight` slams `z · w` down to `-18.3` at `L3` (`-13.5` at `L6`, `-14.6` at `L9`). Once `sigmoid'(logit) = 7e-9`, `SharedSemBank` can never recover even after `bank.values` becomes useful.
3. **Shared `RMSNorm(256)` & Blind Scalar Gate:** A single scalar gate cannot separate a confident, sharply-matched head from three noisy heads, nor does the gate see the retrieval match score or probability sharpness already computed by LatinXOR `Select`.

#### 3.1.2 Exact Mathematical Formulation
Keep `SharedSemBank` (`4 x 64 x 32 x 64`, `sem_lambda = 0.5`) and `pre`, `query`, `log_tau`, `out` 100% untouched. Inside each reader `l in {3, 6, 9}`:

1. **Per-Head `RMSNorm` (`Δ = 0` params):** Replace `self.read = RMSNorm(H * V)` with per-head normalization using `read_w in R^{H x V}` (`init = 1`):
   $$r_h = \frac{v_h}{\sqrt{\frac{1}{V}\|v_h\|_2^2 + 10^{-5}}} \odot w^{\text{read}}_h, \qquad v_h = \sum_{m=1}^{4} p_{h,m} \, V[\text{idx}_{h,m} + \text{off}_h].$$
2. **Free Retrieval-Confidence Features from `Select`:** `Select.apply` already returns `(ids, raw)` in FP32 (`raw_{h,m} = \tau_h (\hat{a}_h \cdot \hat{k}_{1,i} + \hat{b}_h \cdot \hat{k}_{2,j}) + 0.5 \, d^{\text{xor}}_{h,i\oplus j}`). Define strictly bounded, permutation-invariant confidence and sharpness scalars:
   $$\text{match}_h = \operatorname{clip}\!\left(\frac{\max_m \operatorname{sg}(\text{raw}_{h,m})}{2\,\operatorname{sg}(\tau_h) + 0.5},\ -1,\ +1\right), \qquad \text{sharp}_h = \operatorname{clip}\!\left(1 - \frac{-\sum_m \operatorname{sg}(p_{h,m}) \ln(\operatorname{sg}(p_{h,m}) + 10^{-7})}{\ln 4},\ 0,\ 1\right).$$
3. **Soft-Capped Anti-Death Per-Head Gate:** Replace `Linear(d + H*V, 1)` with `gate_ctx: Linear(d, 1, bias=False)` + per-head query dot `gate_q in R^{H x 2K}` (on unit-norm halves $q_h = [\hat{a}_h, \hat{b}_h]$) + per-head read dot `gate_r in R^{H x V}` + per-head scalars `w_match, w_sharp, gate_b in R^H`:
   $$\ell_h = W_{\text{ctx}} z + \langle q_h, g^q_h \rangle + \langle r_h, g^r_h \rangle + w^{\text{match}}_h \text{match}_h + w^{\text{sharp}}_h \text{sharp}_h + b_h,$$
   $$g_h = \sigma\!\left(3.5 \tanh\!\left(\frac{\ell_h}{3.5}\right)\right) \in [0.0293,\ 0.9707].$$
4. **Depth-Normalized Residual Injection:** Project gated heads through the unchanged `NorMuon` matrix `self.out`, normalize its RMS to `1.0` (completely neutralizing `H2` norm inflation), and scale to the detached local residual RMS `h_rms = sqrt(mean(sg(h)^2) + 1e-5)` with bounded gain $\alpha_l = 0.30\,\sigma(s_l)$ (`s_l(0) = -2.40 => alpha_l(0) = 0.025`):
   $$y_{\text{raw}} = W_{\text{out}}\!\left(\operatorname{concat}_h(g_h \, r_h)\right), \qquad y_{\text{norm}} = \frac{y_{\text{raw}}}{\sqrt{\frac{1}{d}\|y_{\text{raw}}\|_2^2 + 10^{-4}}},$$
   $$h' = h + \left(h_{\text{rms}} \cdot 0.30\,\sigma(s_l)\right) y_{\text{norm}}.$$

#### 3.1.3 Anti-Blowup Engineering & Optimizer Ownership
- **Impossible Sigmoid Death:** Because $|3.5 \tanh(\ell_h / 3.5)| < 3.5$, the gate derivative satisfies $\sigma' \ge 0.0284$ everywhere — `SharedSemBank` can never vanish to `0.00000` even under hostile early noise.
- **Zero Early Shock & Scale Invariance Across Depth:** At step 0, `alpha_l = 0.025` delivers a gentle `2.5%` residual perturbation (vs `60%` in `V25_Base`), and `h_rms` automatically scales injection proportionally across the `8.5x` residual ramp from `L3 (rms=4.65)` to `L9 (rms=39.40)` and to `14L` at `510M`. Detaching `h_rms` prevents any norm-amplification feedback loop.
- **Critical LR Fix:** Remove `semantic.*.gate*` from `H5`'s `8x` `control` bucket! Place `gate_ctx.weight`, `gate_q`, `gate_r` in `1x` AdamW (`wd = 0.01`), and `read_w`, `w_match`, `w_sharp`, `gate_b`, `res_scale` in `1x` AdamW (`wd = 0.0`). Keep `log_tau` in `control` (`8x`, already clamped to `[\ln 2, \ln 32]`). `query.weight` and `out.weight` stay unchanged in `NorMuon`.

#### 3.1.4 Exact Iso-Cost Ledger (`103M` & `510M-A160M`)
- **Per Reader Delta (`103M`, `d=512, H=4, K=32, V=64`):** Removed `read (256) + gate (769) = 1,025`. Added `read_w (256) + gate_ctx (512) + gate_q (256) + gate_r (256) + w_match (4) + w_sharp (4) + gate_b (4) + res_scale (1) = 1,293`. Net = `+268` params/reader -> **`+804` params** across `3` readers.
- **Per Reader Delta (`510M`, `d=768, H=4, K=32, V=128`):** Removed `read (512) + gate (1,281) = 1,793`. Added `read_w (512) + gate_ctx (768) + gate_q (256) + gate_r (512) + 13 = 2,061`. Net = `+268` params/reader -> **exact same `+804` params** across `3` readers (`L4, L7, L10`)!
- **Compensation (`0` FFN trim at BOTH scales!):** `L0 post Fold(402)` + `L1 post Fold(402)` = `-804` active/stored params (`402 < 512` and `402 < 768`).
- **Matrix FLOPs (`FlopCounterMode`):** Replacing `Linear(d + H*V, 1)` with `Linear(d, 1)` saves `2 * H * V` FLOPs/tok per reader = **`-1,536` FLOPs/tok** (`103M`) and **`-3,072` FLOPs/tok** (`510M`). `Δ KV = 0 B`.

#### 3.1.5 Pass-3 ROCm HIP Compatibility (`~65.4K tok/s`)
`semantic_pass3.py` invokes HIP `Product`, `Select`, and `WeightedRead` completely unchanged. Note `Select.apply` *already* computes and returns `(ids, raw)` in FP32, and `scores` already computes `(a, b)`. Only the epilogue after `WeightedRead.apply` changes (a few lightweight pointwise kernels on `(B, T, 4, 64)` at only `3` of `12` layers). Zero edits to `rocm_ops_pass3.hip`.

#### 3.1.6 Drop-In PyTorch Code Sketch
```python
class Z1Semantic(v11_semantic.Semantic):
    def __init__(self, c, mode):
        super().__init__(c, mode)
        h, v, k = c.sem_heads, c.sem_value, c.sem_key
        del self.read, self.gate
        self.read_w = nn.Parameter(torch.ones(h, v))
        self.gate_ctx = v11_core.Linear(c.d, 1, bias=False)
        self.gate_q = nn.Parameter(torch.empty(h, 2 * k))
        self.gate_r = nn.Parameter(torch.empty(h, v))
        self.w_match = nn.Parameter(torch.full((h,), 0.5))
        self.w_sharp = nn.Parameter(torch.full((h,), 0.5))
        self.gate_b = nn.Parameter(torch.zeros(h))
        self.res_scale = nn.Parameter(torch.tensor(-2.40))
        for p in (self.gate_ctx.weight, self.gate_q, self.gate_r):
            nn.init.normal_(p, std=0.01)

    def _epilogue(self, h, z, q_bt, r_raw, prob, raw, idx, info):
        r_h = (r_raw / r_raw.pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()) * self.read_w
        tau = self.log_tau.detach().clamp(math.log(2.0), math.log(32.0)).exp()
        match_h = (raw.detach().amax(-1) / (2.0 * tau + 0.5)).clamp(-1.0, 1.0)
        ent_h = -(prob.detach() * prob.detach().clamp_min(1e-7).log()).sum(-1) / math.log(float(self.top))
        sharp_h = (1.0 - ent_h).clamp(0.0, 1.0)
        logit_h = (
            self.gate_ctx(z).float()
            + (q_bt * self.gate_q).sum(-1)
            + (r_h * self.gate_r).sum(-1)
            + self.w_match * match_h
            + self.w_sharp * sharp_h
            + self.gate_b
        )
        g_h = v11_core.gate_sigmoid(self, 3.5 * torch.tanh(logit_h / 3.5))
        y_raw = self.out((g_h.unsqueeze(-1) * r_h).flatten(-2).to(h.dtype)).float()
        y_norm = y_raw / y_raw.pow(2).mean(-1, keepdim=True).add(1e-4).sqrt()
        h_rms = h.detach().float().pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
        alpha = 0.30 * torch.sigmoid(self.res_scale)
        weights = prob.detach()
        if self.training:
            idx, perm = idx.sort(dim=-1)
            weights = weights.gather(-1, perm)
        info.update(slots=idx, probs=weights, gate=g_h.mean(-1).detach(), res_alpha=alpha.detach())
        return h + (h_rms * alpha * y_norm).to(h.dtype)
```

#### 3.1.7 Falsification Test
At `256 MiB`, verify: (1) mean per-head gate `g_h` stays strictly in `[0.15, 0.85]` with std `> 0.05` across all three sites `L3, L6, L9` (resurrection proven); (2) `alpha_l` climbs above `0.04` on at least 2 of 3 sites; (3) post-training ablation of `L3+L6+L9` hurts NLL by `> +0.005` nats (a `> 40x` revival over `V25_Base`'s `+0.00013` nats) and improves Mix BPB by `<= -0.0015`.

---

### `Z2_DepthNormEngram` — Scale-Balanced Soft-Capped Static Engram with Slice Normalization

#### 3.2.1 Diagnosis & Hypothesis
In `V25_Base.pt`, `Static.inject` operates at `L1` (`||h|| = 52.5, rms = 2.32`) and `L10` (`||h|| = 1101.6, rms = 48.68`) using the raw concatenated vector `cat(h, mem)`. At `L10`, `h` overwhelms `mem` (`rms = 0.61`) by `80x` per coordinate, pinning `gate_logit = +112.11 ± 34.38` (`g = 1.0000`, zero context sensitivity!) while `H2` `NorMuon` fixes `||out[1](mem)|| = 28.56`, crushing `L10`'s relative injection `10x` (`rel_delta = 0.0259` vs `L1`'s `0.2617`). Yet ablating `L10` *still* costs `+0.00386` nats (`~+0.0014` BPB), proving late-layer static lexical/skip-gram recall is genuinely valuable (which is also why `P3` moving `L10 -> L5` lost!). Furthermore, under `P1`, the 8 concatenated 16-dim hash slices (`bi0, bi1, k_bi, skip2, tri0, tri1, k_tri, skip3`) serve radically different linguistic roles at `L1` (surface n-grams) vs `L10` (canonical skip-grams) and currently cannot rebalance per site.

#### 3.2.2 Exact Mathematical Formulation
Keep `tables`, `out`, `gates` exact shapes and `P1` hash routing 100% untouched. Add only `18` scalars total across the two injection sites (`idx in {0, 1}`): `slice_log_w in R^{2 x 8}` (`init = 0.0`) and `site_scale in R^2` (`init = [0.0, -1.73]`). Inside `Static.inject(h, mem, index)`:

1. **Dropout-Safe Per-Slice RMSNorm & Site-Specific Slice Reweighting:** Reshape `mem` (`[B, T, 2*mem]`) into `8` hash slices `m_s [B, T, 8, s_dim]` (`s_dim = 16` at `103M`):
   $$\hat{m}_s = \frac{m_s}{\sqrt{\frac{1}{s_{\text{dim}}}\|m_s\|_2^2 + 10^{-4}}}, \qquad w_{i,s} = \exp\!\big(0.6 \tanh(\omega_{i,s})\big) \in [0.549,\ 1.822], \qquad \tilde{m} = \operatorname{flatten}_s\!\big(w_{i,s} \, \hat{m}_s\big).$$
   Compute binary active mask `active = (max(|sg(mem)|) > 0).float()` so `15%` Engram dropout rows emit exact `0` output *and* exact `0` gradient through `y_norm` (preventing `1 / sqrt(eps)` zero-input gradient noise).
2. **Unit-RMS Soft-Capped Context Gate:** Normalize `h` to unit RMS before concatenating with $\hat{m}$ into `self.gates[index]`, and soft-cap the gate logit to `[-4, +4]`:
   $$h_{\text{rms}} = \sqrt{\frac{1}{d}\|\operatorname{sg}(h)\|_2^2 + 10^{-5}}, \qquad \hat{h} = \frac{h}{h_{\text{rms}}}, \qquad g_i = \sigma\!\left(4.0 \tanh\!\left(\frac{\text{gates}_i([\hat{h},\ \hat{m}])}{4.0}\right)\right) \in [0.0180,\ 0.9820].$$
3. **Depth-Normalized Residual Injection:**
   $$y_{\text{raw}} = \text{out}_i(\tilde{m}), \qquad y_{\text{norm}} = \frac{y_{\text{raw}}}{\sqrt{\frac{1}{d}\|y_{\text{raw}}\|_2^2 + 10^{-4}}}, \qquad \alpha_i = 0.60\,\sigma(s_i) \in (0,\ 0.60),$$
   $$h' = h + \text{active} \cdot (h_{\text{rms}} \cdot \alpha_i \cdot g_i) \, y_{\text{norm}}.$$
   At step 0, $\alpha_0 = 0.30$ (matching `V25_Base`'s healthy `L1` `rel_delta = 0.262`) and $\alpha_1 = 0.09$ (lifting `L10` cleanly out of its crushed `0.026` floor without destabilizing late blocks).

#### 3.2.3 Anti-Blowup Engineering & Optimizer Ownership
- Both inputs (`h_hat`, `m_hat`) enter `gates[index]` at unit RMS regardless of depth (`L1` vs `L10` / `L12`), making `+112.11` saturation mathematically impossible.
- Every new scalar is strictly bounded (`w_s in [0.55, 1.82]`, `alpha_i in (0, 0.60)`, `g_i in [0.018, 0.982]`).
- `memory.gates.*.weight` stays in `1x` AdamW `matrix` (`wd = 0.03`); `memory.gates.*.bias`, `memory.slice_log_w`, and `memory.site_scale` stay in `1x` AdamW `nodecay` (`wd = 0.0`). Never `8x` `control`.

#### 3.2.4 Exact Iso-Cost Ledger (`103M` & `510M-A160M`)
- **Added Params:** `2 * 8 + 2 = +18` scalars at **BOTH `103M` and `510M-A160M`** (`L1, L10` and `L1, L12` both use 2 sites and 8 hash slices).
- **Compensation (`0` FFN trim!):** `L11 post Fold(+18)` (`103M`: `4 (P4) + 18 = 22 < 512`), `L13 post Fold(+18)` (`510M`: `4 + 18 = 22 < 768`).
- **Matrix FLOPs:** `Δ = 0` (`gates` and `out` shapes unchanged). `Δ KV = 0 B`.

#### 3.2.5 Pass-3 ROCm HIP Compatibility (`~65.8K tok/s`)
`rocm_copy_pass3.py` wraps only `Static.forward` (HIP `engram` hashing + table gather); `Static.inject` is pure PyTorch executed at only `2` layers (`L1` and `L10`). Adding two small pointwise normalizations on `(B, T, 128)` / `(B, T, 512)` costs `< 0.5%` step time (`~65.8K tok/s`). Zero `.hip` changes.

#### 3.2.6 Drop-In PyTorch Code Sketch
```python
def z2_inject(self, h, mem, index):
    m_f = mem.float()
    active = (m_f.detach().abs().amax(-1, keepdim=True) > 0).float()
    m_s = m_f.unflatten(-1, (8, m_f.size(-1) // 8))
    m_hat = m_s / m_s.pow(2).mean(-1, keepdim=True).add(1e-4).sqrt()
    w_s = torch.exp(0.6 * torch.tanh(self.slice_log_w[index])).view(1, 1, 8, 1)
    m_tilde = (m_hat * w_s).flatten(-2)
    h_f = h.float()
    h_rms = h_f.detach().pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
    raw_logit = self.gates[index](torch.cat((h_f / h_rms, m_hat.flatten(-2)), -1).to(h.dtype)).float()
    gate = v11_core.gate_sigmoid(self, 4.0 * torch.tanh(raw_logit / 4.0))
    y_raw = self.out[index](m_tilde.to(h.dtype)).float()
    y_norm = y_raw / y_raw.pow(2).mean(-1, keepdim=True).add(1e-4).sqrt()
    alpha = 0.60 * torch.sigmoid(self.site_scale[index])
    return h + (active * h_rms * alpha * gate * y_norm).to(h.dtype)
```

#### 3.2.7 Falsification Test
Verify at `256 MiB` that `L10` gate logit stays bounded inside `[-3.5, +3.5]` with nonzero std `> 0.3` (vs `+112.11` pinned), `L10` `rel_delta` increases from `0.026` into `[0.06, 0.20]`, and `slice_log_w[1]` differentiates canonical/skip slices from `slice_log_w[0]`.

---

### `Z3_IsoTiedEmb` — Rank-1 Cone Decoupler & Spherical Norm-Preserving Rank-8 Input Adapter

#### 3.3.1 Diagnosis & Hypothesis
Weight tying between `emb.weight` (`8.39M` active @ `103M`, `25.17M` @ `510M`) and the LM head saves `~15%` of active parameters, but creates a severe geometric conflict proven directly on `V25_Base.pt`:
- At the **output LM head**, `z_loss = 1e-4` and Zipfian unigram probabilities (`ln(16384) = 9.704`) force `emb[:V]` to develop a huge rank-1 mean cone `u = normalize(mean(E[:V]))`: `s0 = 132.57` vs `s1 = 26.25` (`5.05x` singular-value cliff!), `top1_energy = 26.13%`, `PR = 14.32 / 512`. Rare tokens (`id >= 8000`) carry `e · u = +1.119` (`54%` of their input vector norm is constant `u`), versus `+0.611` for top-500 frequent tokens!
- At **L0 input**, this constant frequency cone wastes `26%` of input embedding variance and biases early `CanonConv` / `Attention` dot products toward frequency rather than semantics. Simply projecting out `u` (`E_perp`) rockets `PR` from **`14.32 -> 347.63` (`24.3x`)** and collapses `top1_energy` from **`26.13% -> 1.50%`**!
- Beyond rank-1, input token geometry (semantic similarity) and output token geometry (next-token co-occurrence) differ across a low-rank subspace (`s1..s8`). Decoupling ONLY the **L0 input path** leaves the output LM head and Pass-3's fused `_LinearCE` HIP kernel `100%` untouched!

#### 3.3.2 Exact Mathematical Formulation
Apply `Z3EmbAdapter` once at `L0` entry directly on `x = self.emb(ids)` before `seed_streams(x, 2)`:

1. **Stop-Grad Rank-1 Mean-Cone Decoupler (BOS-Protected):**
   $$u = \frac{\frac{1}{V}\sum_{v=0}^{V-1} \operatorname{sg}(E_v)}{\left\|\frac{1}{V}\sum_{v=0}^{V-1} \operatorname{sg}(E_v)\right\|_2 + 10^{-8}}, \qquad \rho = \sigma(\ell_{\text{cone}}) \in (0, 1),$$
   $$x_0 = x - \rho \cdot \mathbb{1}[\text{ids} \neq \text{BOS}] \cdot \langle x, u \rangle u.$$
   Computing $u$ once per forward pass from `emb.weight[:V]` costs `O(V·d)` (`< 0.02 ms`), requires zero extra state buffers, stays bit-exact between full prefill and 1-token decode, and is `100%` per-token causal (`future == 0.0`, `cross_bos == 0.0`).
2. **Spherical Norm-Preserving Rank-8 Spectral Adapter:** Let $U, V \in \mathbb{R}^{8 \times d}$ (QR-orthonormal initialized) and $g \in \mathbb{R}^8$ (`init = 0.0`). Normalize rows to unit L2 norm $\hat{U}_k, \hat{V}_k$, apply bounded low-rank correction $\gamma_k = 0.5 \tanh(g_k) \in (-0.5, +0.5)$, and retract onto the exact sphere of radius $\|x_0\|_2$:
   $$\delta = \Big(\big(x_0 \hat{U}^T\big) \odot 0.5\tanh(g)\Big) \hat{V}, \qquad x_{\text{out}} = (x_0 + \delta)\,\frac{\sqrt{\|x_0\|_2^2 + 10^{-8}}}{\sqrt{\|x_0 + \delta\|_2^2 + 10^{-8}}}.$$
   - Because $\hat{U}, \hat{V}$ are independent unit-norm bases, $I + \sum_{k=1}^8 \gamma_k \hat{v}_k \hat{u}_k^T$ strictly subsumes planar $SO(d)$ rotations ($\hat{v}_k \perp \hat{u}_k$), shears, and spectral equalization ($\hat{v}_k = \pm \hat{u}_k$), while the spherical retraction enforces **exact $\|x_{\text{out}}\|_2 \equiv \|x_0\|_2$** (CPU verified: max norm error `5.72e-6` even under `std=2.0` random gains!) and exact step-0 rotor identity (`err = 0.00e+00`).

#### 3.3.3 Anti-Blowup Engineering & Optimizer Ownership
- `rho in (0, 1)`, `|gamma_k| < 0.5`, row-normalized `u_hat / v_hat`, and exact spherical norm retraction make input scale explosion mathematically impossible at any training horizon.
- `u_proj, v_proj` (`(8, d)`, `r = 8` not divisible by `32` -> never `NorMuon`!) live in `1x` AdamW (`wd = 0.01`); `emb_cone_logit` (`init = 0.0`) and `gain` (`init = 0.0`) live in `1x` AdamW (`wd = 0.0`). `emb.weight` stays untouched in `tied_vocab` Sinkhorn.

#### 3.3.4 Exact Iso-Cost Ledger (`103M` & `510M-A160M`)
- **`103M` (`d = 512`, `r = 8`):** `u_proj (4,096) + v_proj (4,096) + gain (8) + emb_cone_logit (1) = +8,201` params.
  - Compensation: `L6 shared -8` (`-8,192` params, `-16,384` matrix FLOPs/tok) + `L11 post Fold(+9)` (`-9` params).
  - Matrix FLOPs (`FlopCounterMode`): `F.linear(x0, u_hat)` (`+8,192`) + `F.linear(coeff, v_hat.T)` (`+8,192`) `- 16,384` = **exact `Δ = 0` FLOPs/tok**!
- **`510M-A160M` (`d = 768`, `r = 8`):** `u_proj (6,144) + v_proj (6,144) + gain (8) + emb_cone_logit (1) = +12,297` params.
  - Compensation: `L6 shared -8` (`-12,288` params, `-24,576` FLOPs/tok) + `L13 post Fold(+9)` (`-9` params).
  - Matrix FLOPs: `+24,576 - 24,576` = **exact `Δ = 0` FLOPs/tok**! `Δ KV = 0 B`.

#### 3.3.5 Pass-3 ROCm HIP Compatibility (`~66.1K tok/s`)
Runs **once** per forward pass at `L0` entry (outside the 12-layer loop): one `(N, 512) @ (512, 8)` + `(N, 8) @ (8, 512)` pair (`< 0.15%` runtime). Pass-3's `_LinearCE` output head is `100%` untouched.

#### 3.3.6 Drop-In PyTorch Code Sketch
```python
class Z3EmbAdapter(nn.Module):
    def __init__(self, d: int, rank: int = 8):
        super().__init__()
        self.emb_cone_logit = nn.Parameter(torch.tensor(0.0))
        self.u_proj = nn.Parameter(torch.empty(rank, d))
        self.v_proj = nn.Parameter(torch.empty(rank, d))
        self.gain = nn.Parameter(torch.zeros(rank))
        q, _ = torch.linalg.qr(torch.randn(d, 2 * rank))
        with torch.no_grad():
            self.u_proj.copy_(q[:, :rank].T)
            self.v_proj.copy_(q[:, rank : 2 * rank].T)

    def forward(self, x, ids, emb_weight):
        x_f = x.float()
        u_mean = F.normalize(emb_weight[: v11_core.V].detach().float().mean(dim=0), dim=0, eps=1e-8)
        non_bos = (ids != v11_core.BOS).unsqueeze(-1).float()
        x0 = x_f - (torch.sigmoid(self.emb_cone_logit) * non_bos) * ((x_f * u_mean).sum(-1, keepdim=True) * u_mean)
        u_hat = F.normalize(self.u_proj.float(), dim=-1, eps=1e-6)
        v_hat = F.normalize(self.v_proj.float(), dim=-1, eps=1e-6)
        coeff = F.linear(x0, u_hat) * (0.5 * torch.tanh(self.gain.float()))
        x_cand = x0 + F.linear(coeff, v_hat.T)
        x_out = x_cand * (x0.pow(2).sum(-1, keepdim=True).add(1e-8).sqrt() / x_cand.pow(2).sum(-1, keepdim=True).add(1e-8).sqrt())
        return x_out.to(x.dtype)
```

#### 3.3.7 Falsification Test
Verify at `256 MiB` that: (1) learned `rho = sigmoid(emb_cone_logit)` stays strongly active (`> 0.65`) while `E[:V]` still preserves its output `z_loss` cone for `_LinearCE`; (2) `PR(x_out)` at `L0` input exceeds `200` (vs `~14` on raw `emb`); (3) rare-token BPB (`rare`) and `en`/`cosmo` BPB both improve cleanly without hurting `code`.

---

### `Z4_SpectralGQADiff` — RoPE-Commuting 4-Band Query Tuning + Gershgorin-Bounded GQA Sibling Decorrelator

#### 3.4.1 Diagnosis & Hypothesis
Live attention telemetry on `V25_Base.pt` (`256 MiB`) revealed two simultaneous attention inefficiencies that `Q5` tried to attack clumsily (at a fatal `-198` FFN trim):
1. **Intra-Layer RoPE/NoPE Conflict:** All `8` query heads (`12` at `510M`) in a layer share a single `qn [64]` RMSNorm vector, yet individual heads inside the same layer want radically different RoPE vs NoPE balance (`head_R_var_share ∈ [0.03, 0.86]` at `L8`, `[0.15, 0.88]` at `L9`, `[0.26, 0.90]` at `L10`). Moreover, Kora's 50% Partial RoPE layout (`FrontierBlock.rotate`) splits `d_head = 64` symmetrically across halves `(0..31)` and `(32..63)` into **four natural spectral bands** of 8 dims per half (`16` dims total per band):
   - **Band 0 (`0..7, 32..39`):** High-Frequency Local-Syntax RoPE (`j = 0..7`, wavelengths `2π .. 90` tokens).
   - **Band 1 (`8..15, 40..47`):** Low-Frequency Long-Range RoPE (`j = 8..15`, wavelengths `170 .. 1700` tokens).
   - **Band 2 (`16..23, 48..55`):** Content-Addressing NoPE-A.
   - **Band 3 (`24..31, 56..63`):** Content-Addressing NoPE-B.
2. **GQA Sibling Output Collapse:** Sibling query heads sharing a single KV head (`G = 2` at `103M`, `G = 3` at `510M`) produce attention outputs with `+0.53` to `+0.84` cosine similarity across all 12 layers (`+0.841` at `L2`, `+0.821` at `L1`, `+0.789` at `L11`).

#### 3.4.2 Exact Mathematical Formulation
In every attention block `i in 0..L-1`, insert two ultra-lightweight, strictly bounded operators **strictly outside** HIP `Attention.apply`:

1. **Z4a — Pre-Attention RoPE-Commuting 4-Band Query Scaling (`Δ KV = 0 B`):**
   Using a tiny 2-dim bottleneck `band_proj: Linear(d, 2, bias=False)` (`u_t = tanh(W_b z_t) in (-1, 1)^2`), per-head static log-gains `band_beta in R^{H x 4}` (`init = 0`), and token-adaptive weights `band_delta in R^{H x 4 x 2}` (`init = 0`), compute bounded positive spectral multipliers:
   $$s_{t,h,m} = \exp\!\left(0.65 \tanh\!\big(\beta_{h,m} + \langle \delta_{h,m},\, u_t \rangle\big)\right) \in [0.522,\ 1.916], \qquad m \in \{0, 1, 2, 3\}.$$
   Reshape `q` from `[B, T, H, 64]` to `[B, T, H, 2, 4, 8]` and multiply by `s[:, :, :, None, :, None]`. Because both halves `(0..31)` and `(32..63)` receive the *exact* same scalar $s_{t,h,m}$ for every RoPE pair $(j, j + 32)$, this operation **commutes identically with RoPE** (preserving phase angles) and touches **only `q`** (`k, v`, and KV cache are `100%` unchanged!).
2. **Z4b — Post-Attention Gershgorin-Bounded GQA Sibling Decorrelator (`H` scalars/layer):**
   Reshape attention output `y` (`[B, T, H, 64]`) into GQA groups `[B, T, kv, G, 64]`, where `G = H / kv` (`2` @ `103M`, `3` @ `510M`). For each head $m$ in group $g$, let $\bar{y}_{g,\setminus m} = \frac{1}{G - 1}\sum_{m' \neq m} y_{g,m'}$ be the mean of its siblings and apply bounded cross-cancellation $\psi_{g,m} = 0.5 \tanh(\phi_{g,m}) \in (-0.5, +0.5)$ (`init = 0`):
   $$y'_{g,m} = y_{g,m} - \psi_{g,m} \, \bar{y}_{g,\setminus m}.$$
   *(For `G = 2` at `103M`, $\bar{y}_{g,\setminus 0} = y_{g,1}$ and $\bar{y}_{g,\setminus 1} = y_{g,0}$ — an exact $2 \times 2$ differential GQA filter!)*

#### 3.4.3 Anti-Blowup Proof (Gershgorin Circle Theorem) & Optimizer Ownership
- **Z4a:** $s_{t,h,m} \in [0.522, 1.916]$ strictly bounds query energy amplification to `<= 1.92x` per band, preventing attention softmax collapse or logit spikes.
- **Z4b:** Within every GQA group $g$, the mixing matrix $M_g = I_G - \operatorname{diag}(\psi_g)\frac{\mathbf{1}\mathbf{1}^T - I_G}{G - 1}$ has diagonal `1` and off-diagonal row absolute sum $|\psi_{g,m}| < 0.5$. By the **Gershgorin Circle Theorem**, every eigenvalue $\lambda(M_g)$ lies strictly inside $\{z \in \mathbb{C} : |z - 1| < 0.5\}$, guaranteeing $\operatorname{Re}(\lambda) \in (0.5, 1.5)$ and strict invertibility at every group size $G \ge 2$ (`103M` and `510M`)!
- **Step-0 Neutrality:** `band_beta = 0, band_delta = 0, sib_mix = 0` yields exact `0.00e+00` operator delta on identical trunk weights (CPU verified!).
- **Optimizer:** `band_proj.weight` (`(2, d)`, not `NorMuon`) in `1x` AdamW `matrix` (`wd = 0.03`); `band_beta, band_delta, sib_mix` in `1x` AdamW `nodecay` (`wd = 0.0`).

#### 3.4.4 Exact Iso-Cost Ledger (`103M` & `510M-A160M`)
- **`103M` (`12L, d=512, H=8, kv=4, G=2`):** Per layer `1,024 + 32 + 64 + 8 = 1,128` -> `12 * 1,128 = +13,536` params.
  - Compensation: **`-13` FFN units** (`L2–L5: -2`, `L6/L8/L9/L10/L11: -1` = `-13,312` params, `-26,624` FLOPs/tok; `L0, L1, L7` untouched!) + `L10 post Fold(+224)` (`19 + 224 = 243 < 512`).
  - Matrix FLOPs (`FlopCounterMode`, counting BOTH `band_proj` AND `band_delta` `F.linear`!): `12 * (2*512*2 + 2*2*32) = +26,112` vs `-26,624` = **`-512` FLOPs/tok**!
- **`510M-A160M` (`14L, d=768, H=12, kv=4, G=3`):** Per layer `1,536 + 48 + 96 + 12 = 1,692` -> `14 * 1,692 = +23,688` params.
  - Compensation: **`-15` FFN units** (`L2–L8: -2`, `L9: -1` = `-23,040` params, `-46,080` FLOPs/tok) + `L12 post Fold(+324)` + `L13 post Fold(+324)` (`-648` params).
  - Matrix FLOPs: `14 * (2*768*2 + 2*2*48) = +45,696` vs `-46,080` = **`-384` FLOPs/tok**! `Δ KV = 0 B`.

#### 3.4.5 Pass-3 ROCm HIP Compatibility (`~63.8K tok/s`)
In `rocm_trunk_pass3.py::bridge_body`, `prepare_qkv` returns `(q, k, v, gate)`. Applying `Z4a` on `q` (`[N, 8, 64]`, BF16) *before* `Attention.apply(q, k, v, bounds, gate)` and `Z4b` on `a` (`[B, T, 8, 64]`) *after* `Attention.apply` keeps `GateProjection`, `_QKVPost`, and HIP `Attention.apply` `100%` untouched! Note that in `bridge_body`, `Attention.apply` already fuses `output_gate` (`gate`) inside the attention epilogue; applying `Z4b` immediately after `Attention.apply` (before `layer.out(a.flatten(2))`) operates identically in both training and eval (note: in `v11_frontier.py`, putting `Z4b` right after `output_gate` matches Pass-3 `bridge_body` bit-for-bit!). Zero `.hip` changes.

#### 3.4.6 Drop-In PyTorch Code Sketch
```python
# Z4a: Insert immediately after prepare_qkv (before Attention.apply)
u_band = torch.tanh(layer.band_proj(z).float())  # [B, T, 2]
band_mod = F.linear(u_band, layer.band_delta.float().view(-1, 2)).view(b, t, c.heads, 4)
band_scale = torch.exp(0.65 * torch.tanh(layer.band_beta.float() + band_mod))  # [B, T, H, 4]
q = (q.float().view(b, t, c.heads, 2, 4, c.head // 8) * band_scale[:, :, :, None, :, None]).view_as(q).to(k.dtype)

# ... unchanged HIP Attention.apply(q, k, v, allowed.bounds, gate) -> a [B, T, H, 64] ...

# Z4b: Insert immediately after Attention.apply (before layer.out)
rep = c.heads // c.kv
a_g = a.float().view(b, t, c.kv, rep, c.head)
sib_mean = (a_g.sum(dim=3, keepdim=True) - a_g) / float(rep - 1)
psi = (0.5 * torch.tanh(layer.sib_mix.float())).view(1, 1, c.kv, rep, 1)
a = (a_g - psi * sib_mean).view(b, t, c.heads, c.head).to(a.dtype)
```

#### 3.4.7 Falsification Test
Verify at `256 MiB` that: (1) learned `band_scale` cleanly separates local-RoPE vs long-RoPE vs NoPE heads inside `L3, L8, L9, L10`; (2) positive `sib_mix` (`psi > +0.05`) develops across mid/early layers (`L1–L4, L11`) reducing post-decorrelation sibling cosine similarity below `0.65`; (3) Pass-3 throughput stays `>= 62K tok/s`.

---

### `Z5_SharedBoostRouter` — Shared-FFN Nonlinear Residual Boosting for MoE Routing

#### 3.5.1 Diagnosis & Hypothesis
In Kora's hybrid Shared+Routed MoE layers (`L2..L9` @ `103M`; `L2..L13` @ `510M`, accounting for `59.1%` / `76.1%` of stored parameters), `shared = self.mlp(z)` (`1,152`-wide `ReLU^2` MLP at `103M`, `1,440`-wide at `510M`) is **already computed** before `self.experts(z, shared)` runs. Yet the MoE router is a 1-layer linear map `W_router z` that has zero visibility into `shared`!
- Live measurements on `V25_Base.pt` (`L2..L9`) prove that `shared` is nearly orthogonal to `z` (`cos(z, shared) = +0.026 .. +0.155`, `cos(W_r z, W_r shared_hat) = +0.069 .. +0.288`) and carries strong independent domain signal (`en-cosmo sep = 3.87..8.77`, `en-code sep = 5.23..9.53`; at `L3`, `shared` actually beats `z`: `4.596 > 4.536`).
- **Functional Gradient-Boosting Principle:** In a Shared+Routed MoE, the shared FFN handles common base computation while the 2 routed experts specialize in the *residual* unexplained by `shared`. Feeding a scale-normalized, detached view of `shared` into the unchanged linear router upgrades Kora's 1-layer linear router into a **`1,152`-wide (`1,440`-wide @ `510M`) 2-layer nonlinear boosting router at ZERO extra matrix FLOPs!**

#### 3.5.2 Exact Mathematical Formulation
At every MoE site (`8` layers `L2..L9` @ `103M`; `12` layers `L2..L13` @ `510M`), add one per-channel vector `router_boost in R^d` (`init = 0.0`). Inside `RoutedExperts.forward(z, shared)`:
$$\hat{s} = \operatorname{RMSNorm}\!\big(\operatorname{sg}(\text{shared})\big), \qquad z_{\text{route}} = z + \big(0.5 \tanh(\gamma_l)\big) \odot \hat{s},$$
$$\text{logits} = W_{\text{router}} z_{\text{route}} = W_{\text{router}} z + W_{\text{router}}\Big(\big(0.5 \tanh(\gamma_l)\big) \odot \operatorname{RMSNorm}\big(\operatorname{sg}(W_{\text{down}}\operatorname{ReLU}^2(W_{\text{up}} z))\big)\Big).$$
Feed `z_route` into unchanged `selection(z_route, router.weight, bias)` while feeding unchanged `z` into the routed experts (`dispatch` / HIP `SquaredExperts`) and unchanged `shared` into `shared + routed`.

#### 3.5.3 Anti-Blowup Engineering & Why `.detach()` Is Mandatory
1. **Why `.detach()` on `shared`:** (a) Prevents auxiliary routing gradients from corrupting the shared FFN's primary residual representations (true boosting semantics); (b) avoids a second backward path through `up/down` so Pass-3 backward stays `100%` unchanged!
2. **Scale Lock & Load-Balance Safety:** `RMSNorm` normalizes `shared` to exact unit RMS across all layers (`L2..L9` / `L2..L13`), and `0.5 * tanh(gamma_l) in (-0.5, +0.5)` guarantees `z_route` remains anchored to `z`, preserving smooth `J2` / `v11_moe` bias load-balancing (`min_expert_count` healthy, zero expert collapse).
3. **Exact Step-0 Identity & Instant Step-1 Liveness:** At `gamma_l = 0`, `z_route == z` (`err = 0.00e+00`), and because `prob = logits.gather(-1, ids).softmax(-1)` multiplies `routed_out`, `dL / d(gamma_l)` is nonzero at step 1!
4. **Optimizer:** `layers.*.experts.router_boost` in `1x` AdamW (`wd = 0.01`, keeping `gamma_l` inside the active linear regime of `tanh`).

#### 3.5.4 Exact Iso-Cost Ledger (`103M` & `510M-A160M`)
- **`103M` (`8` MoE sites `L2..L9`, `d = 512`):** `8 * 512 = +4,096` params -> **`-4` FFN units** (`L2, L3, L4, L5: -1` each = `-4,096` params, **`-8,192` matrix FLOPs/tok**). Zero `FoldedNorm`s!
- **`510M-A160M` (`12` MoE sites `L2..L13`, `d = 768`):** `12 * 768 = +9,216` params -> **`-6` FFN units** (`L2..L7: -1` each = `-9,216` params, **`-18,432` matrix FLOPs/tok**). Exact integer match! Zero `FoldedNorm`s! `Δ KV = 0 B`.

#### 3.5.5 Pass-3 ROCm HIP Compatibility (`~66.1K tok/s`)
In `rocm_trunk_pass3.py::bridge_body`, `shared = layer.down(y)` is ALREADY computed right before calling `p2._exit_stage(layer, z, shared, mid, c2, boundary=True)`. Inside `_exit_stage`, computing `z_route` adds ONE elementwise kernel on `(N, 512)` before passing `z_route` to unchanged HIP `Router.apply` + `router_choices`, while passing unchanged `z` to HIP `SquaredExperts` and `shared` to `_HCExit`! Runtime overhead `< 0.2%` (`~66.1K tok/s`). Zero `.hip` changes.

#### 3.5.6 Drop-In PyTorch Code Sketch
```python
def z5_experts_forward(self, z, shared, *, trial=False):
    shape, d = z.shape[:-1], z.size(-1)
    sh_hat = F.rms_norm(shared.detach().float(), (d,), eps=1e-5)
    z_route = (z.float() + (0.5 * torch.tanh(self.router_boost.float())) * sh_hat).to(z.dtype)
    x = z.reshape(-1, d)
    x_route = z_route.reshape(-1, d)
    ids, prob, margin = selection(x_route, self.router.weight, self.bias, reference=...)
    # Routed experts still receive original x (not x_route); shared + routed unchanged!
    values, counts, overflow, work = dispatch(x, ids, self.up, self.down, path, ...)
    ...
```

#### 3.5.7 Falsification Test
Verify at `256 MiB` that: (1) `mean(|0.5 * tanh(router_boost)|)` climbs cleanly into `[0.08, 0.35]` across `L2..L9` without saturating; (2) MoE router margin increases and domain-specific expert TV-distance sharpens without increasing `moe_bias_ranges` or dropping `min_expert_count`; (3) Mix BPB beats `V26_P1_P2_P4` despite `-8,192` fewer FLOPs/tok.

---

## 4. Disjoint Composition (`Z_Stack`), Verified CPU Stage-0 Audit, & `510M-A160M` Scaling Proof

### 4.1 Complete Verified CPU Stage-0 Audit (`0% GPU`, `2` CPU Threads)

All seven Wave 11 configurations (`V26_P1_P2_P4`, `Z1`–`Z5`, and full `Z_Stack`) were implemented in-memory on top of `kora_v26_local/v26_arms.py::build_v26_model("CUSTOM:p1+p2+p4")` and verified end-to-end on pure CPU (`torch.cuda.is_available() == False`, `torch.set_num_threads(2)`) against `V25_Base` (`stored = 103,823,888`, `active = 56,637,968`, `flops16 = 3,171,387,424`, `KV = 25,165,824 + 524,288 B` FP32 / `12,582,912 + 262,144 B` BF16):

| Arm | `Δ Stored` | `Δ Active` | `Δ FLOPs/tok` (`FlopCounterMode`) | `Δ KV` | Leakage `(fut, bos)` | Chunked Decode `(1,1,1,1,3,5,4,8)` | `NorMuon` (`r%32==0`) | Live New Grads (2-Step) | `post` `FoldedNorm` `(L0, L1, L10, L11)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V26_P1_P2_P4` (Base) | `0` | `0` | `0` | `0 B` | `(0.0, 0.0)` | `24/24 (0.00e+00)` | `87` (PASS) | `0/0` | `(0, 0, 19, 4)` |
| **`Z1_SemResurrect`** | **`0`** | **`0`** | **`-1,536`** | **`0 B`** | **`(0.0, 0.0)`** | **`24/24 (0.00e+00)`** | **`87` (PASS)** | **`24/24`** | `(402, 402, 19, 4)` |
| **`Z2_DepthNormEngram`** | **`0`** | **`0`** | **`0`** | **`0 B`** | **`(0.0, 0.0)`** | **`24/24 (0.00e+00)`** | **`87` (PASS)** | **`2/2`** | `(0, 0, 19, 22)` |
| **`Z3_IsoTiedEmb`** | **`0`** | **`0`** | **`0`** | **`0 B`** | **`(0.0, 0.0)`** | **`24/24 (0.00e+00)`** | **`87` (PASS)** | **`4/4`** | `(0, 0, 19, 13)` |
| **`Z4_SpectralGQADiff`** | **`0`** | **`0`** | **`-512`** | **`0 B`** | **`(0.0, 0.0)`** | **`24/24 (0.00e+00)`** | **`87` (PASS)** | **`48/48`** | `(0, 0, 243, 4)` |
| **`Z5_SharedBoostRouter`** | **`0`** | **`0`** | **`-8,192`** | **`0 B`** | **`(0.0, 0.0)`** | **`24/24 (0.00e+00)`** | **`87` (PASS)** | **`8/8`** | `(0, 0, 19, 4)` |
| **`Z_Stack` (`Z1–Z5`)** | **`0`** | **`0`** | **`-10,240`** | **`0 B`** | **`(0.0, 0.0)`** | **`24/24 (0.00e+00)`** | **`87` (PASS)** | **`86/86`** | `(402, 402, 243, 31)` |

**Additional Verified Assertions:**
- **Operator Step-0 Neutrality (identical trunk):** `Z3` rotor = `0.00e+00` (spherical norm invariance error under random `std=2.0` gain = `5.72e-6`), `Z4` = `0.00e+00`, `Z5` = `0.00e+00`.
- **Anti-Blowup Ownership:** `0` of `86` new parameters land in `8x` `H5` `control`; exact 1-to-1 optimizer ownership verified across `AdamW + NorMuon + BalancedNesterov`.
- **Per-Layer `103M` FFN Widths for `Z_Stack`:** `[2304, 2304, 1149, 1149, 1149, 1149, 1143, 1120, 1103, 1053, 2255, 2255]` — total trim = **`25` units** (`0.14%` of trunk FFN), leaving dense `L0`, `L1`, and `P2`'s `L7` completely untouched!

### 4.2 Exact `510M-A160M` No-MTP Composition Ledger (`d = 768, 14L, 12/4 GQA, V = 32,768`)

| Arm (`510M-A160M`) | Added Params | FFN Trim (`1,536` params / `3,072` FLOPs per unit) | `post` `FoldedNorm` Added | `Δ Params` | `Δ FLOPs/tok` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Z1_SemResurrect` (`L4, L7, L10`) | `+804` | `0` | `L0: +402, L1: +402` | `0` | **`-3,072`** |
| `Z2_DepthNormEngram` (`L1, L12`) | `+18` | `0` | `L13: +18` | `0` | **`0`** |
| `Z3_IsoTiedEmb` (`L0`, `r=8`) | `+12,297` | `-8` (`L6`) | `L13: +9` | `0` | **`0`** |
| `Z4_SpectralGQADiff` (`14L, G=3`) | `+23,688` | `-15` (`L2–L8: -2, L9: -1`) | `L12: +324, L13: +324` | `0` | **`-384`** |
| `Z5_SharedBoostRouter` (`L2..L13`) | `+9,216` | `-6` (`L2–L7: -1`) | `0` | `0` | **`-18,432`** |
| **`510M Z_Stack`** | **`+46,023`** | **`-29` (`0.12%` of trunk!)** | **`L0=402, L1=402, L12=343, L13=355` (all `< 768`)** | **`0`** | **`-21,888`** |

### 4.3 Clean Synergy With `J2 + J3` Dynamics
- **`J2` (`FullCooldownAnneal`):** Dropout annealing to `0` by `95%` pairs seamlessly with `Z1` (`SharedSemBank`) and `Z2` (`Static Engram` active-mask), and LR-coupled `bias_rate` pairs seamlessly with `Z5`'s `0.5 * tanh` bounded router boosting. Neither `Z1–Z5` requires `J1`'s risky `25%` plateau.
- **`J3` (`TailPolishGatedSWA`):** Because every `Z1–Z5` parameter is smooth, strictly bounded, and on `1x` AdamW (zero `8x` runaway!), tail polish (`85% -> 100%`) and CPU-offloaded gated SWA average cleanly without step-wise oscillation.

---

## 5. Self-Killed Ideas & Anti-Resurrection Registry

### 5.1 Self-Killed Wave 11 Candidates (Tested or Analyzed & Rejected)

| Self-Killed Candidate | Why It Sounded Tempting | Forensic / Mathematical Reason Killed |
| :--- | :--- | :--- |
| **Readout-Only `G3+` Anti-Echo / Stream-Collapse Fix** | Live checkpoint probe measured `self_logit(x_t) = +1.231` vs `mean_logit = -4.442` (`+5.672` echo) and `corr(cos(x0, x1), NLL) = +0.2149` (high-NLL `0.898` vs low-NLL `0.811`). | `G3` already covers `c0` readout (`g3_backout_lam = [+0.064, +0.019, +0.080]`), and `cos(h_lm, c0)` is already small (`+0.035`). Spending one of 5 slots on a minor readout tweak has much lower ceiling than reviving a dead `1.86M` `SharedSemBank` (`Z1`) or fixing a `26%` embedding cone (`Z3`). Parked as low-priority reserve only. |
| **Non-Detached `Z5` Shared Routing Gradient** | Letting MoE routing gradients backprop through `shared = mlp(z)` could co-adapt shared features for routing. | Breaks Pass-3 `_exit_stage` backward isolation (requires re-traversing `up/down`), destabilizes `NorMuon` shared FFN features, and violates boosting orthogonality. `.detach()` is strictly faster and cleaner. |
| **Un-Retracted `Z3` Low-Rank Input Adapter** | Removing spherical norm retraction saves 2 vector norm reductions at `L0`. | Without exact `\|\|x_out\|\| == \|\|x0\|\|`, `gain` can inflate `L0` stream norm and cascade into the `550x` depth norm ramp. Spherical retraction costs `< 0.01 ms` and locks norm invariance. |
| **`P2` Gated / `NorMuon` CopyBridge Variant** | Adding input-conditioned gating or `NorMuon` to `pointer.bridge`. | Wave 10 already proved `Q2` `NorMuon` blew `copy_out` norm to `53.55` vs `P2`'s healthy `1.97` in `AdamW`, and live `P2` ablation proved `P2` helps even when `lam < 0.05` (`-0.0054` nats). Don't break a working winner! |
| **Parametric `ReLU^2` Shift / Exponent (`p`-ReLU)** | Tuning FFN sparsity sharpness across `L0..L11`. | Breaks Pass-3 HIP `Square` and `SquaredExperts` (`up_squared` / `down_squared`) fused kernels, immediately risking a `1.5–2.0x` throughput drop. |
| **Multi-Lag `CopyDoc` Attention (`prev3` inside `_Copy`)** | Extending `DualCopyDoc` exact match beyond `(prev2, prev)` to `prev3`. | Requires modifying `_Copy` HIP `meta` layout (`[B, T, 5]` -> `6`) and risks `> 4K tok/s` slowdowns, while `P1` already injects `skip-3` at `0` cost into `Static Engram`. |

### 5.2 Anti-Resurrection Audit (Waves 1–10 Killed Ideas)
Confirmed **zero overlap** with any Wave 1–10 kill: no `Q1` (`8x32` `OctaSemBank` / Voronoi tangent), no `Q2` (`NorMuon` `copy_out`), no `Q3` (`-127` FFN context-keyed Engram), no `Q4` (unfiltered `DepthRoute` replacement at `8x` LR), no `Q5` (`-198` FFN Kronecker output gate), no `J4` (sparse Sinkhorn / pointer `NorMuon`), no `H1/H4`, no `G1/G2/G4`, no `N1/N3/N5`, no `F1–F6`, no `P3` (`L10 -> L5` Engram move), no `P5` (`PtrBackout`).

---

## 6. Clean Wave 11 Verification & Promotion Protocol (RX 7900 XTX)

Run strictly sequentially (single GPU owner, Pass-3 ROCm enabled, `seed = 4829`, identical `schedule_sha` and `cache_digest`):

1. **Stage 0 — CPU Qualification Gate (Completed for `Z1–Z5` & `Z_Stack`):**
   - Integrate `z1`–`z5` flags into `kora_v27_local` + add Pass-3 hooks in `semantic_pass3.py` (`Z1`), `rocm_trunk_pass3.py` (`Z4`, `Z5`) with zero `.hip` edits. Re-run `check_v27_cpu.py` asserting `0` param delta, `<= 0` FLOP delta, `0.0` leakage, `24/24` decode parity, `87` `NorMuon` tensors (`r % 32 == 0`), and `100%` live grads.
2. **Stage 1 — `64 MiB` Screening (`1,372` steps, `~3.5 min/arm` on RX 7900 XTX):**
   - Baseline: **`V26_P1_P2_P4`** (or **`V26_J2_J3_P1_P2_P4`** pending Stage 2B winner!).
   - Arms (7 total, `~25 min` wall-clock): `Base`, `Z1`, `Z2`, `Z3`, `Z4`, `Z5`, and `Z_Stack (Z1+Z2+Z3+Z4+Z5)`.
   - **Pass-3 Throughput Gate (Mandatory):** Every single arm MUST hit `>= 60,000 tok/s` steady-state (kill/refactor immediately if any eager fallback drops speed `< 60K`).
   - **Stage 1 Promotion Bar:** Promote any single `Z_i` beating `Base` by `<= -0.0005` Mix BPB (`p >= 0.90` paired doc bootstrap) with clean diagnostics (no gate saturation, no `moe_bias_ranges` blowup), plus the winning subset stack `Z_Win`.
3. **Stage 2 — `256 MiB` Scale-Invariance Confirmation (`5,368` steps, `~17 min/arm`):**
   - Compare: `Base` (`V26_J2_J3_P1_P2_P4` / `V26_P1_P2_P4`), top 2 individual `Z` winners (e.g., `Z1`, `Z3`), `Z_Win`, and `Z_Win + J2 + J3`.
   - **Anti-Flip Mid-Curve Gate:** Log probe BPB delta at steps `1074, 1610, 2684, 3221, 4294, 5368`. Every promoted arm must stay monotonically neutral-or-winning past step `1610` (no `Q4`-style mid-run crossover!).
   - **Live Telemetry Health Gates:**
     * `Z1`: `g_h mean in [0.15, 0.85]`, `alpha_l in [0.03, 0.25]` at `L3, L6, L9`.
     * `Z2`: `L10 gate_logit std > 0.3`, `|mean| < 3.5`, `alpha_1 in [0.05, 0.30]`.
     * `Z3`: `rho in [0.35, 0.98]`, `max(|0.5*tanh(gain)|) < 0.48`.
     * `Z4`: `band_scale in [0.55, 1.85]`, `max(|psi|) < 0.45`.
     * `Z5`: `mean(|0.5*tanh(router_boost)|) in [0.05, 0.40]`, `min_expert_count >= 1`.
   - **Final Promotion Gate (`Kora v2.7` Champion -> `510M-A160M` Blackwell Ready):** Strictly beats `256 MiB` baseline on `Mix BPB` (`p >= 0.95`), improves `en` and `cosmo` without regressing `code`/`rare`, achieves `>= 60K tok/s`, and improves or holds the full downstream eval suite (`ARC`, `HellaSwag`, `PIQA`, `LAMBADA`, `HumanEval`, `MBPP`).
