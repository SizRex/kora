# Kora v3.0 (Wave 14) Scientific Final Report: Geometry-Matched Regularization, Bilinear Copy Verification, and Cross-Seed Scaling Validation

**Program:** Kora Language Model Architecture & Optimization Research (`ByteJEPA` / Wave 14)  
**Primary Archive Sources:** `kora_v30_local/run_w14_256m_s4829/results.json`, `kora_v30_local/run_w14_256m_s9059/results.json`  
**Evaluation Harness:** `kora_scale_arena/scale_verdict.py` (5,000-draw paired document bootstrap, 4-axis trajectory & structural scorecard)  
**Hardware:** Single AMD Radeon RX 7900 XTX (`gfx1100`, ROCm 7.2.1 / HIP, PyTorch `2.9.1+rocm7.2.1`), Stage-0 CPU audit & Rust AVX-512 verification

---

## 1. Executive Summary & Two-Seed Breakthrough

Wave 14 (`Kora v3.0`) evaluated ten candidate stabilization, representation-health, and value-routing interventions (`E1`–`E5` training/regularization interventions and `V1`–`V5` architectural modifications) against the hardened `Kora v2.7` baseline (`V27_Base`: `103,823,888` total stored parameters, `56,637,968` active parameters per token, `12,845,056 B` KV cache at `C=1024`) across **16 full `256 MiB` paired arms on `seed 4829`** (`65,830,590` tokens, `5,368` steps) and **3 complete independent replication arms on `seed 9059`** (`65,830,590` tokens, `5,362` steps).

Wave 14 establishes **two distinct multi-seed winners**, led by a zero-inference-cost regularization quartet that simultaneously solves `Kora v2.7`'s semantic-reader collapse, projection saturation, late-training erosion, and cross-seed instability:

1. **Primary Universal Champion — `Kora v3.0-E` (`V30_E2_E3_E4_E5`, Zero Inference Overhead):**
   - Combines **`E2` (Headwise `SemBank` SIGReg)**, **`E3` (`pointer.v` HeadMuon + `ZClip-4`)**, **`E4` (`HashGuard` Engram Norm Regularization)**, and **`E5` (KV-RMS + Soft `mHC2` `0.50` Balance)**. All four mechanisms vanish completely at export and inference (`Δ = 0` inference parameters, FLOPs, and KV cache), preserving drop-in compatibility with the `kora_rs_v27` Rust AVX-512 `Q4_0` engine.
   - **Beats `V27_Base` on 2/2 independent seeds:** `-0.000642 BPB` (`0.977979` vs `0.978621`, `p_beat = 0.9380`, `SCALE-WATCH`) on `seed 4829` and `-0.006399 BPB` (`0.976530` vs `0.982929`, `95% CI [-0.007324, -0.005442]`, `p_beat = 1.0000`, strict `PROMOTE`, `3/3` structural/generalization signals) on `seed 9059`.
   - **Pooled 2-seed validation advantage (`n = 2` seeds):** Two-seed mean Mix BPB drops from `0.980775` (`V27_Base`) to **`0.977255`** (**`-0.003520 BPB`**, pooled paired document bootstrap `95% CI [-0.004151, -0.002870]`, `p_beat = 1.0000`). Gains span every domain: English `-0.003843` (`p = 1.0000`), Cosmopedia `-0.002248` (`p = 1.0000`), Code `-0.004466` (`p = 1.0000`), out-of-distribution Wikipedia **`-0.008065 BPB`** (`[-0.009055, -0.007083]`, `p = 1.0000`, winning **`114 / 124` (`91.9%`)** held-out Wiki documents across both seeds), and Rare-token mix **`-0.004989 BPB`** (`[-0.006818, -0.003164]`, `p = 1.0000`).
   - **Zero erosion & negative scaling slope:** Paired validation erosion (`late_70_100_gap - mid_40_70_gap`) is essentially zero on both seeds (`+0.000038` on `4829`, `-0.000010` on `9059`), with steep negative `20% -> 80%` scaling slopes (`-0.008518` on `4829`, `-0.004556 BPB / ln(tok)` on `9059`).
   - **Structural cure & cross-seed stabilization:** `SharedSemBank` head collapse is completely cured across all probed layers (`uniq_top1 = 63.2–64.0 / 64`, `top1_agree = 70.0–75.6%`, `L9 agree = 75.0–75.6%`, `head_pr = 21.3–25.3`, `sr = 0.009–0.013` vs `V27_Base_s9059`'s collapsed `uniq = 19.0–25.0`, `agree = 9.0–17.2%`, `head_pr = 1.80–1.89`). Simultaneously, cross-seed variance collapses by **`2.97x`**: `V27_Base` spanned `0.004308 BPB` (`0.978621` to `0.982929`), whereas `V30_E2_E3_E4_E5` spans **`0.001449 BPB`** (`0.977979` to `0.976530`).
   - **Downstream benchmarks (2-seed mean deltas & pooled exact McNemar):** `ARC.acc` **`+0.61 pp`** (`+0.505` / `+0.715 pp`), `ARC.acc_norm` `-0.36 pp`, `HellaSwag.acc_norm` **`+0.25 pp`** (`+0.169` / `+0.339 pp`), `PIQA.acc` `0.00 pp`, **`LAMBADA.exact` `+0.65 pp`** (`+1.126` / `+0.175 pp`, pooled two-sided exact McNemar **`p_exact = 0.009304`**, mid-`p` **`0.008337`**), `HumanEval` `-0.01126 BPB` (`+0.00432` / `-0.02684`), and `MBPP` `-0.00030 BPB` (`+0.02054` / `-0.02114`).

2. **Secondary Architectural Winner — `V5_BilinearCopyVerify` (`Δ = 0` Params / FLOPs / KV Cache):**
   - Replaces linear copy-value verification with bilinear content-agreement verification (`v_gate`, `v_mix`, `v_agr_gate`) on `pointer.v` with virtually unchanged steady training throughput (`68,894.3–69,048.4 tok/s`, faster than `V27_Base` on `seed 4829`).
   - Achieves **strict `scale_verdict.py` `PROMOTE` on BOTH individual seeds**: `-0.000903 BPB` (`0.977718` vs `0.978621`, `95% CI [-0.001783, -0.000000]`, `p_beat = 0.9750`) on `seed 4829`, and `-0.002234 BPB` (`0.980695` vs `0.982929`, `95% CI [-0.003115, -0.001342]`, `p_beat = 1.0000`, `3/3` signals) on `seed 9059`.
   - **Pooled 2-seed delta vs `V27_Base`:** **`-0.001569 BPB`** (`95% CI [-0.002191, -0.000930]`, `p_beat = 1.0000`; `en -0.001736`, `cosmo -0.001391`, `code -0.001481`, `rare -0.001817`), with a modest **OOD Wikipedia trade-off (`+0.001916 BPB` pooled**, `+0.001581` / `+0.002250`, `44 / 124` Wiki doc wins) and persistently collapsed `SemBank` heads (`uniq = 21.5–30.8 / 64`, `agree = 13.6–23.5%`). Crucially, `V5` failed when combined directly with `E3`'s HeadMuon on `pointer.v`, isolating an actionable conflict that defines the immediate Wave 15 follow-up (`E2 + E4 + E5 + V5`).

### Table 1A: Historical Kora Architecture Ladder (`256 MiB`, `seed 4829` Benchmark Progression)

| Wave / Archive | Model / Arm | Mix BPB | en BPB | cosmo BPB | code BPB | Wiki OOD BPB | Rare BPB | `ΔMix` vs Prev | Key Verified Result |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Pass 2 (`run_pass2_256m_b6a2`) | `T0_VanillaTransformer` | `1.106572` | `1.344405` | `0.969229` | `0.843285` | `1.619357` | `0.932912` | — | Matched vanilla Transformer reference |
| Pass 2 (`run_pass2_256m_b6a2`) | `F0_KoraV2_Freeze` (Kora v2) | `0.996094` | `1.236889` | `0.852631` | `0.734820` | `1.470641` | `0.707664` | `-0.110478` | Kora v2 sparse-memory foundation |
| Wave 10 (`run_w10_s2_256m`) | `V25_Base` (Kora v2.5) | `0.990463` | `1.230837` | `0.851073` | `0.725060` | `1.455942` | `0.697417` | `-0.005631` | Hybrid pointer-attention + Engram |
| Wave 10 (`run_w10_s2_256m`) | `V26_J3` (Kora v2.6) | `0.986403` | `1.226385` | `0.847102` | `0.721595` | `1.450284` | `0.695223` | `-0.004060` | `J3` routing/init refinement |
| Wave 11 (`run_w11_256m`) | `V27_J3_D1_D2_D3_D4` (Kora v2.7) | `0.978621` | `1.220250` | `0.839947` | `0.710097` | `1.435901` | `0.677792` | `-0.007782` | `D1`–`D4` Sinkhorn + taper + ZClip |
| Wave 12 (`run_w12_256m`) | `SR1_Sem` (global SIGReg) | `0.979506` | `1.220313` | `0.841038` | `0.712216` | `1.433450` | `0.678460` | `+0.000885` | `SCALE-WATCH`: Wiki `-0.002451`, `slope=-0.002036`, `SemBank` cured (`uniq 64.0`) |
| Wave 12 (`run_w12_256m`) | `SR2_Depth` / `SR2b_DepthL36` | `0.982753` / `0.981151` | `1.224108` / `1.222920` | `0.843354` / `0.843077` | `0.715594` / `0.711655` | `1.444124` / `1.438080` | `0.681772` / `0.680203` | `+0.004132` / `+0.002530` | Both `KILL` (`p_beat = 0.0000`) |
| **Wave 14 (2-Seed Mean vs V27)** | **`Kora v3.0-E` (`V30_E2_E3_E4_E5`)** | **`0.977255`** | **`1.218330`** | **`0.839352`** | **`0.708803`** | **`1.431142`** | **`0.675754`** | **`-0.003520`** *(vs 2-seed V27)* | **`0.977979` (4829) / `0.976530` (9059); `PROMOTE` s9059, `p=1.0000` pooled** |
| **Wave 14 (2-Seed Mean vs V27)** | **`V5_BilinearCopyVerify`** | **`0.979206`** | **`1.220437`** | **`0.840208`** | **`0.711788`** | **`1.441124`** | **`0.678927`** | **`-0.001569`** *(vs 2-seed V27)* | **`PROMOTE` on BOTH individual seeds (`p=0.9750` / `p=1.0000`)** |

### Table 1B: Two-Seed Breakthrough Comparison (`seed 4829`, `seed 9059`, Pooled 2-Seed Bootstrap & Seed Spread)

| Metric | `V27_Base` (`s4829` / `s9059` / Mean) | `Kora v3.0-E` (`V30_E2_E3_E4_E5`) | `Δ` (`V30_E2_E3_E4_E5` − `V27_Base`) | Pooled 95% CI & `p_beat` | `V5_BilinearCopyVerify` | `Δ` (`V5` − `V27_Base`) | Pooled 95% CI & `p_beat` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mix BPB** | `0.978621` / `0.982929` / `0.980775` | **`0.977979` / `0.976530` / `0.977255`** | `-0.000642` / `-0.006399` / **`-0.003520`** | `[-0.004151, -0.002870]`, **`p=1.0000`** | `0.977718` / `0.980695` / `0.979206` | `-0.000903` / `-0.002234` / **`-0.001569`** | `[-0.002191, -0.000930]`, **`p=1.0000`** |
| **English BPB** | `1.220250` / `1.224095` / `1.222173` | **`1.218724` / `1.217935` / `1.218330`** | `-0.001526` / `-0.006160` / **`-0.003843`** | `[-0.004868, -0.002837]`, **`p=1.0000`** | `1.218930` / `1.221944` / `1.220437` | `-0.001320` / `-0.002151` / `-0.001736` | `[-0.002813, -0.000617]`, `p=0.9992` |
| **Cosmopedia BPB** | `0.839947` / `0.843252` / `0.841600` | **`0.839324` / `0.839379` / `0.839352`** | `-0.000622` / `-0.003873` / **`-0.002248`** | `[-0.003165, -0.001294]`, **`p=1.0000`** | `0.838624` / `0.841793` / `0.840208` | `-0.001323` / `-0.001459` / `-0.001391` | `[-0.002356, -0.000445]`, `p=0.9978` |
| **Code BPB** | `0.710097` / `0.716441` / `0.713269` | **`0.711023` / `0.706582` / `0.708803`** | `+0.000926` / `-0.009859` / **`-0.004466`** | `[-0.005887, -0.003071]`, **`p=1.0000`** | `0.710448` / `0.713128` / `0.711788` | `+0.000351` / `-0.003314` / `-0.001481` | `[-0.002592, -0.000393]`, `p=0.9966` |
| **Wiki OOD BPB** | `1.435901` / `1.442514` / `1.439208` | **`1.427379` / `1.434905` / `1.431142`** | `-0.008522` / `-0.007609` / **`-0.008065`** | `[-0.009055, -0.007083]`, **`p=1.0000`** | `1.437482` / `1.444765` / `1.441124` | `+0.001581` / `+0.002250` / `+0.001916` | `[+0.000977, +0.002821]`, `p=0.0000` |
| **Rare Mix BPB** | `0.677792` / `0.683694` / `0.680743` | **`0.676102` / `0.675407` / `0.675754`** | `-0.001690` / `-0.008287` / **`-0.004989`** | `[-0.006818, -0.003164]`, **`p=1.0000`** | `0.678103` / `0.679751` / `0.678927` | `+0.000311` / `-0.003944` / `-0.001817` | `[-0.003592, -0.000013]`, `p=0.9762` |
| **Seed Spread `\|s9059 - s4829\|`** | `0.004308` BPB | **`0.001449` BPB (`2.97x` tighter)** | `-0.002859` BPB | — | `0.002977` BPB | `-0.001331` BPB | — |
| **Erosion (`er`)** | Reference | **`+0.00004` / `-0.00001`** | Pass (`<= 0.0005` on 2/2 seeds) | — | `+0.00071` / `-0.00074` | Pass on s9059 only | — |
| **Slope (`20_80`)** | Reference | **`-0.008518` / `-0.004556`** | Steep negative scaling | — | `-0.000256` / `-0.001171` | Negative on 2/2 seeds | — |
| **`SemBank` Mean (`uniq / agree / PR`)** | `—` / `22.4 / 13.9% / 1.86` *(s9059)* | **`63.7 / 73.1% / 22.94`** *(s4829)* / **`63.8 / 71.8% / 22.58`** *(s9059)* | Fully Cured (`64/64` target) | — | `24.3 / 17.6% / 1.84` / `29.1 / 18.6% / 2.54` | Still Collapsed | — |
| **`ARC` (`acc` / `acc_norm` %)** | `36.15 / 34.39` / `36.62 / 35.35` / `36.38 / 34.87` | **`36.66 / 34.22` / `37.33 / 34.81` / `36.99 / 34.51`** | **`+0.61 pp`** / `-0.36 pp` | — | `35.98 / 33.88` / `36.91 / 35.61` / `36.45 / 34.74` | `+0.06 pp` / `-0.13 pp` | — |
| **`HellaSwag` (`acc` / `acc_norm` %)** | `26.81 / 27.86` / `26.88 / 27.70` / `26.84 / 27.78` | `26.77 / 28.03` / `26.99 / 28.04` / **`26.88 / 28.04`** | `+0.03 pp` / **`+0.25 pp`** | — | `26.82 / 27.90` / `26.97 / 27.66` / `26.89 / 27.78` | `+0.05 pp` / `0.00 pp` | — |
| **`PIQA` (`acc` / `acc_norm` %)** | `56.64 / 55.06` / `56.31 / 56.53` / `56.47 / 55.79` | `56.86 / 55.71` / `56.09 / 55.71` / `56.47 / 55.71` | `0.00 pp` / `-0.08 pp` | — | `55.88 / 56.69` / `57.67 / 54.73` / `56.77 / 55.71` | `+0.30 pp` / `-0.08 pp` | — |
| **`LAMBADA` (`exact` %)** | `15.87 / 15.87 / 15.87` | **`17.00 / 16.05 / 16.52`** | **`+0.65 pp`** (`+1.13 / +0.17`) | Pooled McNemar **`p=0.009304`** | `16.79 / 15.35 / 16.07` | `+0.19 pp` (`+0.91 / -0.52`) | Pooled McNemar `p=0.4476` |
| **`HumanEval` / `MBPP` (BPB)** | `0.82326 / 1.15916` & `0.85083 / 1.19223` (`0.83705 / 1.17569`) | `0.82758 / 1.17970` & `0.82400 / 1.17109` (**`0.82579 / 1.17539`**) | **`-0.01126`** / `-0.00030` | — | `0.82505 / 1.17367` & `0.85184 / 1.18692` (`0.83845 / 1.18030`) | `+0.00140` / `+0.00460` | — |
| **`scale_verdict.py` Verdict** | Reference | `SCALE-WATCH` (`s4829`) / **`PROMOTE` (`s9059`)** | `2/2` negative Mix & Wiki | — | **`PROMOTE` (`s4829`) / `PROMOTE` (`s9059`)** | **`2/2` individual PROMOTE** | — |

---

## 2. Complete Wave 14 Leaderboards (`seed 4829` & `seed 9059`)

All evaluations below were computed deterministically by `kora_scale_arena/scale_verdict.py` (`seed=4829`, `draws=5000`, `MIX = 0.45 en + 0.30 cosmo + 0.25 code`, `pass_no_erosion: erosion <= 0.0005`) directly from the raw archived JSON files (`kora_v30_local/run_w14_256m_s4829/results.json` and `kora_v30_local/run_w14_256m_s9059/results.json`).

### 2.1 Primary `seed 4829` Natural Validation & Statistical Leaderboard (All 16 Arms)

Ordered by final Mix BPB (lowest first):

| Rank | Arm (`flags`) | Mix BPB | `ΔMix` (`95% CI`) | `p_beat` | `en` (`Δen`) | `cosmo` (`Δcos`) | `code` (`Δcode`) | `Wiki` (`ΔWiki`, win) | `Rare` (`ΔRare`) | Short `<4K` / Long `>=4K` | Verdict (`Signals`) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | **`V5_BilinearCopyVerify`** (`v5`) | `0.977718` | **`-0.000903`** `[-0.001783, -0.000000]` | **`0.9750`** | `1.218930` (`-0.001320`) | `0.838624` (`-0.001323`) | `0.710448` (`+0.000351`) | `1.437482` (`+0.001581`, `28/62`) | `0.678103` (`+0.000311`) | `-0.001529` / `-0.000657` | **`PROMOTE`** (`1/3`) |
| 2 | **`V30_E2_E3_E4_E5`** (`e2,e3,e4,e5`) | `0.977979` | **`-0.000642`** `[-0.001484, +0.000188]` | `0.9380` | `1.218724` (`-0.001526`) | `0.839324` (`-0.000622`) | `0.711023` (`+0.000926`) | **`1.427379`** (**`-0.008522`**, **`57/62`**) | **`0.676102`** (**`-0.001690`**) | `-0.001125` / `-0.000522` | **`SCALE-WATCH`** (`2/3`) |
| 3 | `E_Stack` (`e1..e5`) | `0.978204` | `-0.000417` `[-0.001248, +0.000398]` | `0.8368` | `1.219442` (`-0.000808`) | `0.839679` (`-0.000268`) | `0.710205` (`+0.000108`) | `1.427460` (`-0.008441`, `55/62`) | `0.679600` (`+0.001808`) | `-0.001836` / `+0.000180` | `SCALE-WATCH` (`2/3`) |
| — | `V27_Base` (`d1..d4,j3`) | `0.978621` | `0.000000` (Ref) | — | `1.220250` | `0.839947` | `0.710097` | `1.435901` | `0.677792` | Reference | Reference |
| 4 | `EV_GrandStack` (`e1..e5,v1..v5`) | `0.978677` | `+0.000056` `[-0.000727, +0.000823]` | `0.4484` | `1.219993` (`-0.000257`) | `0.839925` (`-0.000022`) | `0.710812` (`+0.000715`) | `1.433710` (`-0.002191`, `40/62`) | `0.680803` (`+0.003011`) | `-0.001177` / `+0.000659` | `SCALE-WATCH` (`2/3`) |
| 5 | `V30_E2_E3_E4_E5_V2_V5` (`e2..e5,v2,v5`) | `0.978809` | `+0.000188` `[-0.000652, +0.001081]` | `0.3286` | `1.220286` (`+0.000036`) | `0.840412` (`+0.000465`) | `0.710227` (`+0.000130`) | `1.436625` (`+0.000724`, `30/62`) | `0.678974` (`+0.001182`) | `-0.000634` / `+0.000701` | `SCALE-WATCH` (`2/3`) |
| 6 | `E1_SIZ_D1` (`e1`) | `0.978971` | `+0.000350` `[-0.000471, +0.001190]` | `0.2046` | `1.220430` (`+0.000180`) | `0.840595` (`+0.000648`) | `0.710396` (`+0.000299`) | `1.433975` (`-0.001926`, `35/62`) | `0.680614` (`+0.002822`) | `+0.000867` / `+0.000151` | **`KILL`** (`1/3`) |
| 7 | `V30_E2_E4` (`e2,e4`) | `0.979171` | `+0.000550` `[-0.000223, +0.001361]` | `0.0768` | `1.220551` (`+0.000300`) | `0.840104` (`+0.000157`) | `0.711567` (`+0.001470`) | `1.430566` (`-0.005335`, `52/62`) | `0.680198` (`+0.002406`) | `+0.000647` / `+0.000563` | `SCALE-WATCH` (`2/3`) |
| 8 | `V30_E2_E3_E4_E5_V5` (`e2..e5,v5`) | `0.979443` | `+0.000822` `[+0.000042, +0.001627]` | `0.0184` | `1.220999` (`+0.000749`) | `0.840635` (`+0.000688`) | `0.711211` (`+0.001114`) | `1.430677` (`-0.005224`, `51/62`) | `0.678137` (`+0.000345`) | `+0.000257` / `+0.001138` | `SCALE-WATCH` (`2/3`) |
| 9 | `E3_HeadMuon_ZClip4` (`e3`) | `0.979461` | `+0.000840` `[-0.000045, +0.001761]` | `0.0330` | `1.220408` (`+0.000158`) | `0.840501` (`+0.000554`) | `0.712508` (`+0.002411`) | `1.435430` (`-0.000471`, `31/62`) | `0.679751` (`+0.001959`) | `-0.000027` / `+0.001201` | **`KILL`** (`1/3`) |
| 10 | `V_Stack` (`v1..v5`) | `0.980026` | `+0.001405` `[+0.000577, +0.002218]` | `0.0004` | `1.221086` (`+0.000836`) | `0.841298` (`+0.001351`) | `0.712590` (`+0.002493`) | `1.432722` (`-0.003179`, `50/62`) | `0.678973` (`+0.001181`) | `-0.000388` / `+0.001905` | **`KILL`** (`1/3`) |
| 11 | `E5_HeadKV_StreamBalance` (`e5`) | `0.980030` | `+0.001409` `[+0.000539, +0.002252]` | `0.0010` | `1.221558` (`+0.001307`) | `0.842008` (`+0.002062`) | `0.710906` (`+0.000809`) | `1.438232` (`+0.002331`, `21/62`) | `0.681295` (`+0.003503`) | `+0.000928` / `+0.001928` | **`KILL`** (`0/3`) |
| 12 | `V30_E2_E3_E4_E5_V1_V2` (`e2..e5,v1,v2`) | `0.980484` | `+0.001864` `[+0.001000, +0.002740]` | `0.0002` | `1.222143` (`+0.001893`) | `0.840969` (`+0.001022`) | `0.712917` (`+0.002820`) | `1.437486` (`+0.001585`, `24/62`) | `0.681038` (`+0.003246`) | `+0.000246` / `+0.002521` | **`KILL`** (`1/3`) |
| 13 | `V30_E2_E3_E4_E5_V2` (`e2..e5,v2`) | `0.980631` | `+0.002010` `[+0.001090, +0.002954]` | `0.0000` | `1.222099` (`+0.001849`) | `0.841081` (`+0.001135`) | `0.713449` (`+0.003352`) | `1.439018` (`+0.003117`, `15/62`) | `0.681629` (`+0.003837`) | `+0.000390` / `+0.002731` | **`KILL`** (`1/3`) |
| 14 | `V30_E2_E3_E4_E5_V1_V5` (`e2..e5,v1,v5`) | `0.980781` | `+0.002160` `[+0.001308, +0.003014]` | `0.0000` | `1.221775` (`+0.001525`) | `0.842192` (`+0.002245`) | `0.713299` (`+0.003202`) | `1.435465` (`-0.000436`, `36/62`) | `0.682222` (`+0.004430`) | `+0.002443` / `+0.002053` | **`KILL`** (`1/3`) |
| 15 | `V2_StreamMatchedSem` (`v2`) | `0.982336` | `+0.003715` `[+0.002872, +0.004546]` | `0.0000` | `1.223299` (`+0.003049`) | `0.843029` (`+0.003082`) | `0.715769` (`+0.005672`) | `1.443673` (`+0.007772`, `5/62`) | `0.685042` (`+0.007250`) | `+0.002687` / `+0.004252` | **`KILL`** (`1/3`) |

*Document win counts (`en` out of 140, `cosmo` out of 143, `code` out of 54) for top arms vs `V27_Base` on `s4829`: `V5_BilinearCopyVerify` (`82/140`, `76/143`, `26/54`), `V30_E2_E3_E4_E5` (`83/140`, `79/143`, `25/54`), `E_Stack` (`73/140`, `79/143`, `25/54`), `EV_GrandStack` (`77/140`, `72/143`, `25/54`).*

### 2.2 Secondary `seed 4829` Trajectory, Compute, SWA & Downstream Benchmarks (All 16 Arms)

| Arm | `slope_20_80` | `slope_50_100` | Erosion (`er`) | SWA (`acc / cand`: `raw -> final`) | Steady `tok/s` | Med `ms` | Peak Res (`GiB`) | `min_exp` | `ARC` (`acc / norm`) | `Hella` (`acc / norm`) | `PIQA` (`acc / norm`) | `LAMB` | `HE` / `MBPP` |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `V27_Base` | — | — | Ref | `True` / `tri_lin` (`0.990267 -> 0.990070`) | `66,308.4` | `184.73` | `5.037` | `4` | `36.15 / 34.39` | `26.81 / 27.86` | `56.64 / 55.06` | `15.87` | `0.82326 / 1.15916` |
| **`V5_BilinearCopyVerify`** | `-0.000256` | `+0.001594` | `+0.00071` | `True` / `tri_quad` (`0.989994 -> 0.989933`) | `68,894.3` | `177.70` | `5.025` | `5` | `35.98 / 33.88` | `26.82 / 27.90` | `55.88 / 56.69` | `16.79` | `0.82505 / 1.17367` |
| **`V30_E2_E3_E4_E5`** | **`-0.008518`** | `+0.000599` | **`+0.00004`** | `False` / `raw` (`0.988755`, `scale_safe=True`) | `67,858.9` | `180.56` | `5.010` | `13` | `36.66 / 34.22` | `26.77 / 28.03` | `56.86 / 55.71` | **`17.00`** | `0.82758 / 1.17970` |
| `E_Stack` | `-0.003409` | `+0.005350` | `+0.00219` | `True` / `tri_quad` (`0.988948 -> 0.988857`) | `61,642.1` | `198.74` | `5.225` | `1` | `36.03 / 34.05` | `27.11 / 28.05` | `56.53 / 56.26` | `16.44` | `0.82625 / 1.15346` |
| `EV_GrandStack` | `-0.003529` | `+0.003809` | `+0.00160` | `False` / `raw` (`0.991426`) | `57,150.2` | `214.24` | `5.498` | `12` | `37.75 / 35.44` | `26.84 / 27.76` | `56.80 / 55.55` | `15.60` | `0.83044 / 1.17769` |
| `V30_E2_E3_E4_E5_V2_V5` | `-0.003467` | `-0.002868` | `-0.00057` | `False` / `raw` (`0.989757`) | `64,708.9` | `189.35` | `5.113` | `12` | `37.50 / 34.93` | `26.93 / 28.17` | `56.53 / 56.80` | `16.03` | `0.83810 / 1.17794` |
| `E1_SIZ_D1` | `+0.000149` | `+0.008361` | `+0.00362` | `True` / `tri_lin` (`0.992846 -> 0.992080`) | `62,700.4` | `195.03` | `5.203` | `8` | `36.07 / 34.85` | `26.85 / 28.01` | `55.77 / 55.50` | `15.39` | `0.82845 / 1.17559` |
| `V30_E2_E4` | `-0.004243` | `+0.003994` | `+0.00144` | `True` / `tri_quad` (`0.991553 -> 0.991234`) | `66,901.5` | `183.15` | `5.025` | `7` | `35.14 / 33.80` | `26.85 / 28.04` | `56.53 / 55.50` | `16.11` | `0.82497 / 1.17389` |
| `V30_E2_E3_E4_E5_V5` | `-0.001658` | `+0.001495` | `+0.00051` | `True` / `tri_quad` (`0.993505 -> 0.993171`) | `67,359.5` | `182.02` | `5.016` | `11` | `36.36 / 35.94` | `27.03 / 27.99` | `57.62 / 56.09` | `16.07` | `0.83295 / 1.19133` |
| `E3_HeadMuon_ZClip4` | `-0.003143` | `+0.004518` | `+0.00190` | `True` / `tri_quad` (`0.991417 -> 0.991113`) | `69,969.7` | `174.81` | `5.020` | `10` | `35.06 / 34.18` | `26.93 / 28.16` | `56.80 / 55.22` | `16.18` | `0.83480 / 1.18585` |
| `V_Stack` | `+0.001577` | `+0.002620` | `+0.00125` | `False` / `raw` (`0.994334`) | `63,889.5` | `191.57` | `5.186` | `1` | `36.87 / 35.27` | `27.21 / 28.20` | `56.86 / 55.93` | `16.36` | `0.85534 / 1.16400` |
| `E5_HeadKV_StreamBalance` | `+0.000518` | `+0.006082` | `+0.00323` | `True` / `tri_quad` (`0.993309 -> 0.992879`) | `69,007.5` | `177.32` | `5.020` | `7` | `37.37 / 35.35` | `26.95 / 27.99` | `56.80 / 55.82` | `14.94` | `0.82803 / 1.18272` |
| `V30_E2_E3_E4_E5_V1_V2` | `-0.004686` | `+0.002314` | `+0.00117` | `True` / `tri_quad` (`0.994113 -> 0.993944`) | `64,156.9` | `190.98` | `5.092` | `1` | `35.44 / 34.30` | `26.92 / 27.93` | `56.91 / 56.47` | `15.45` | `0.82103 / 1.17468` |
| `V30_E2_E3_E4_E5_V2` | `-0.001700` | `+0.003733` | `+0.00124` | `True` / `tri_quad` (`0.994943 -> 0.994772`) | `65,141.5` | `188.20` | `5.174` | `7` | `36.49 / 34.85` | `26.63 / 27.81` | `57.24 / 56.09` | `15.25` | `0.83868 / 1.16946` |
| `V30_E2_E3_E4_E5_V1_V5` | `-0.002253` | `+0.002502` | `+0.00080` | `True` / `tri_quad` (`0.995177 -> 0.994920`) | `66,355.9` | `184.72` | `5.010` | `8` | `35.35 / 34.18` | `26.98 / 27.88` | `56.58 / 55.88` | `15.04` | `0.83686 / 1.17251` |
| `V2_StreamMatchedSem` | `-0.004209` | `-0.000333` | `+0.00020` | `True` / `tri_lin` (`0.991019 -> 0.990827`) | `66,579.9` | `183.88` | `5.125` | `3` | `36.07 / 33.54` | `26.89 / 27.93` | `56.86 / 55.06` | `15.84` | `0.83694 / 1.17816` |

### 2.3 Independent Replication Table (`seed 9059`, All 3 Arms, `5,362` Steps, `65,830,590` Tokens)

| Metric | `V27_Base_s9059` | `V5_BilinearCopyVerify_s9059` | `V30_E2_E3_E4_E5_s9059` |
| :--- | :---: | :---: | :---: |
| **Mix BPB (`Δ`, `95% CI`, `p_beat`)** | `0.982929` (Ref) | `0.980695` (`-0.002234`, `[-0.003115, -0.001342]`, `p=1.0000`) | **`0.976530`** (**`-0.006399`**, `[-0.007324, -0.005442]`, **`p=1.0000`**) |
| **`en` / `cosmo` / `code` BPB** | `1.224095` / `0.843252` / `0.716441` | `1.221944` / `0.841793` / `0.713128` | **`1.217935` / `0.839379` / `0.706582`** |
| **`Δen` / `Δcosmo` / `Δcode` (wins)** | — | `-0.002151` (`76/140`) / `-0.001459` (`79/143`) / `-0.003314` (`38/54`) | **`-0.006160` (`107/140`) / `-0.003873` (`92/143`) / `-0.009859` (`50/54`)** |
| **Wiki OOD BPB (`Δ`, `95% CI`, win)** | `1.442514` | `1.444765` (`+0.002250`, `16/62 = 25.8%`) | **`1.434905`** (**`-0.007609`**, `[-0.008997, -0.006411]`, **`57/62 = 91.9%`**) |
| **Rare Mix BPB (`Δ`, `95% CI`)** | `0.683694` | `0.679751` (`-0.003944`) | **`0.675407`** (**`-0.008287`**, `[-0.010999, -0.005787]`, `p=1.0000`) |
| **Short `<4K` / Long `>=4K` ΔMix** | — | `-0.002768` / `-0.002082` | **`-0.006262` / `-0.006703`** |
| **`slope_20_80` / `slope_50_100` / Erosion (`er`)** | — | `-0.001171` / `-0.002105` / `-0.000745` (`pass=True`) | **`-0.004556`** / `+0.002045` / **`-0.000010`** (`pass=True`) |
| **SWA (`accepted / cand / raw -> final`)** | `False` / `raw` (`0.993192`) | `False` / `raw` (`0.990719`) | `False` / `raw` (`0.989789`, `scale_safe=True`) |
| **Compute (`tok/s` / Med `ms` / Res `GiB` / `min_exp`)** | `69,433.4` / `176.54` / `5.008` / `2` | `69,048.4` / `177.51` / `5.025` / `9` | `67,348.0` / `182.07` / `5.021` / `1` |
| **`ARC` / `Hella` / `PIQA` (`acc / norm` %)** | `36.62/35.35` / `26.88/27.70` / `56.31/56.53` | `36.91/35.61` / `26.97/27.66` / `57.67/54.73` | **`37.33`/34.81** / **`26.99/28.04`** / `56.09/55.71` |
| **`LAMB` (%) / `HE` / `MBPP` (BPB)** | `15.87` / `0.85083` / `1.19223` | `15.35` / `0.85184` / `1.18692` | **`16.05` / `0.82400` / `1.17109`** |
| **Scorecard Verdict (`signals`)** | Reference | **`PROMOTE`** (`3/3`) | **`PROMOTE`** (`3/3`) |

---

## 3. Exact Paired McNemar Tests on Downstream Benchmarks

Per-item binary correctness bitstrings (`paired_correct`) were extracted directly from `results.json` for `ARC` (`n = 2,376` items/seed), `HellaSwag` (`n = 10,042`), `PIQA` (`n = 1,838`), and `LAMBADA` (`n = 5,153`). Discordant counts denote `n01` (baseline wrong, candidate right) and `n10` (baseline right, candidate wrong), alongside concordant counts `(n11, n00)`, two-sided exact binomial McNemar `p_exact`, Lancaster `p_mid`, and uncorrected McNemar `chi2 = (n01 - n10)^2 / (n01 + n10)`.

### Table 3: Per-Seed and Pooled 2-Seed Paired McNemar Results (`s4829`, `s9059`, Pooled `s4829 + s9059`)

| Comparison & Benchmark | Scope (`N`) | Base % -> Cand % (`Δ pp`) | `n01` (Win) | `n10` (Loss) | Net | `n11` | `n00` | `chi2` | `p_exact` | `p_mid` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`V30_E2_E3_E4_E5` vs `V27_Base`** | | | | | | | | | | |
| `arc.acc` | `s4829` (`2,376`) | `36.153% -> 36.658%` (`+0.505`) | `179` | `167` | `+12` | `692` | `1,338` | `0.4162` | `0.554339` | `0.519509` |
| `arc.acc` | `s9059` (`2,376`) | `36.616% -> 37.332%` (`+0.715`) | `166` | `149` | `+17` | `721` | `1,340` | `0.9175` | `0.367348` | `0.338920` |
| **`arc.acc` (Pooled)** | **`2N = 4,752`** | `36.385% -> 36.995%` (**`+0.610`**) | `345` | `316` | `+29` | `1,413` | `2,678` | `1.2723` | `0.276110` | `0.259677` |
| `arc.acc_norm` (Pooled) | `2N = 4,752` | `34.870% -> 34.512%` (`-0.358`) | `242` | `259` | `-17` | — | — | `0.5768` | `0.474752` | `0.448036` |
| `hella.acc` (Pooled) | `2N = 20,084` | `26.842% -> 26.877%` (`+0.035`) | `353` | `346` | `+7` | — | — | `0.0701` | `0.820490` | `0.791359` |
| `hella.acc_norm` | `s4829` (`10,042`) | `27.863% -> 28.032%` (`+0.169`) | `325` | `308` | `+17` | `2,490` | `6,919` | `0.4566` | `0.524846` | `0.499607` |
| `hella.acc_norm` | `s9059` (`10,042`) | `27.704% -> 28.042%` (`+0.339`) | `332` | `298` | `+34` | `2,484` | `6,928` | `1.8349` | `0.188551` | `0.175843` |
| **`hella.acc_norm` (Pooled)** | **`2N = 20,084`** | `27.783% -> 28.037%` (**`+0.254`**) | `657` | `606` | `+51` | `4,974` | `13,847` | `2.0594` | `0.159425` | `0.151405` |
| `piqa.acc` (Pooled) | `2N = 3,676` | `56.474% -> 56.474%` (`+0.000`) | `179` | `179` | `0` | — | — | `0.0000` | `1.000000` | `1.000000` |
| `piqa.acc_norm` (Pooled) | `2N = 3,676` | `55.794% -> 55.713%` (`-0.082`) | `178` | `181` | `-3` | — | — | `0.0251` | `0.915954` | `0.874395` |
| `lambada.exact` | `s4829` (`5,153`) | `15.874% -> 17.000%` (**`+1.126`**) | `182` | `124` | `+58` | `694` | `4,153` | `10.9935` | **`0.001086`** | **`0.000902`** |
| `lambada.exact` | `s9059` (`5,153`) | `15.874% -> 16.049%` (`+0.175`) | `174` | `165` | `+9` | `653` | `4,161` | `0.2389` | `0.663988` | `0.625549` |
| **`lambada.exact` (Pooled)** | **`2N = 10,306`** | `15.874% -> 16.524%` (**`+0.650`**) | `356` | `289` | **`+67`** | `1,347` | `8,314` | **`6.9597`** | **`0.009304`** | **`0.008337`** |
| **`V5_BilinearCopyVerify` vs `V27_Base`** | | | | | | | | | | |
| `arc.acc` | `s4829` (`2,376`) | `36.153% -> 35.985%` (`-0.168`) | `165` | `169` | `-4` | `690` | `1,352` | `0.0479` | `0.869642` | `0.827046` |
| `arc.acc` | `s9059` (`2,376`) | `36.616% -> 36.911%` (`+0.295`) | `175` | `168` | `+7` | `702` | `1,331` | `0.1429` | `0.746015` | `0.705924` |
| `arc.acc` (Pooled) | `2N = 4,752` | `36.385% -> 36.448%` (`+0.063`) | `340` | `337` | `+3` | `1,392` | `2,683` | `0.0133` | `0.938737` | `0.908286` |
| `arc.acc_norm` (Pooled) | `2N = 4,752` | `34.870% -> 34.743%` (`-0.126`) | `266` | `272` | `-6` | — | — | `0.0669` | `0.829351` | `0.796098` |
| `hella.acc` (Pooled) | `2N = 20,084` | `26.842% -> 26.892%` (`+0.050`) | `348` | `338` | `+10` | — | — | `0.1458` | `0.731159` | `0.702844` |
| `hella.acc_norm` (Pooled) | `2N = 20,084` | `27.783% -> 27.783%` (`+0.000`) | `607` | `607` | `0` | — | — | `0.0000` | `1.000000` | `1.000000` |
| `piqa.acc` (Pooled) | `2N = 3,676` | `56.474% -> 56.774%` (`+0.299`) | `187` | `176` | `+11` | — | — | `0.3333` | `0.599739` | `0.564299` |
| `piqa.acc_norm` | `s4829` (`1,838`) | `55.060% -> 56.692%` (`+1.632`) | `108` | `78` | `+30` | `934` | `718` | `4.8387` | `0.033191` | `0.027979` |
| `piqa.acc_norm` | `s9059` (`1,838`) | `56.529% -> 54.733%` (`-1.795`) | `70` | `103` | `-33` | `936` | `729` | `6.2948` | `0.014738` | `0.012138` |
| `piqa.acc_norm` (Pooled) | `2N = 3,676` | `55.794% -> 55.713%` (`-0.082`) | `178` | `181` | `-3` | — | — | `0.0251` | `0.915954` | `0.874395` |
| `lambada.exact` | `s4829` (`5,153`) | `15.874% -> 16.786%` (`+0.912`) | `183` | `136` | `+47` | `682` | `4,152` | `6.9248` | **`0.009899`** | **`0.008502`** |
| `lambada.exact` | `s9059` (`5,153`) | `15.874% -> 15.350%` (`-0.524`) | `140` | `167` | `-27` | `651` | `4,195` | `2.3746` | `0.137708` | `0.123795` |
| `lambada.exact` (Pooled) | `2N = 10,306` | `15.874% -> 16.068%` (`+0.194`) | `323` | `303` | `+20` | — | — | `0.6390` | `0.447643` | `0.424473` |

*Single-seed `s4829` highlights among non-winning stacks:* `EV_GrandStack` reached `+1.599 pp` on `arc.acc` (`200 vs 162`, net `+38`, `p_exact = 0.051664`, `p_mid = 0.045950`), and `V_Stack` reached `+0.398 pp` on `hella.acc` (`200 vs 160`, net `+40`, `p_exact = 0.039684`, `p_mid = 0.035123`), though both lost in Mix/Rare BPB and compute efficiency.

**Statistical takeaway:** `Kora v3.0-E`'s `+0.650 pp` gain on `LAMBADA` is statistically robust across both pooled seeds (`356 vs 289`, `p_exact = 0.009304`), aligning with its cured `SharedSemBank` semantic routing and lower long-context loss (`-0.000522` on `s4829`, `-0.006703` on `s9059`). Conversely, `V5_BilinearCopyVerify` shows how misleading single-seed multiple-choice `p`-values can be: `piqa.acc_norm` flipped from `+1.632 pp` (`p = 0.0332`) on `s4829` to `-1.795 pp` (`p = 0.0147`) on `s9059`, canceling to `-0.082 pp` (`p = 0.9160`) when pooled.

---

## 4. Factorial Dissection of the `-0.003441 BPB` Super-Additive Synergy (`E2 + E3 + E4 + E5`)

On `seed 4829`, every constituent component or partial subset of the `E2..E5` quartet loses when run in isolation, yet their joint combination achieves a **super-additive `-0.003441 BPB` interaction**:

| Arm (`seed 4829`) | Mix BPB | `ΔMix` vs `V27_Base` | `ΔWiki` vs `V27_Base` | Erosion (`er`) | `p_beat` vs `V27_Base` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `E3_HeadMuon_ZClip4` (`e3` solo) | `0.979461` | `+0.000840` | `-0.000471` | `+0.00190` | `0.0330` (`KILL`) |
| `E5_HeadKV_StreamBalance` (`e5` solo) | `0.980030` | `+0.001409` | `+0.002331` | `+0.00323` | `0.0010` (`KILL`) |
| `V30_E2_E4` (`e2 + e4` pair) | `0.979171` | `+0.000550` | `-0.005335` | `+0.00144` | `0.0768` (`SCALE-WATCH`) |
| **Linear Additive Expectation (`E3 + E5 + E2E4`)** | `0.981420` | **`+0.002799`** | `-0.003475` | `+0.00657` | — |
| **Observed `V30_E2_E3_E4_E5` (`e2 + e3 + e4 + e5`)** | **`0.977979`** | **`-0.000642`** | **`-0.008522`** | **`+0.00004`** | `0.9380` (`SCALE-WATCH`) |
| **Super-Additive Synergy (`Observed - Additive`)** | — | **`-0.003441`** | **`-0.005047`** | **`-0.00653`** | — |
| **Head-to-Head: `V30_E2_E3_E4_E5` vs `V30_E2_E4`** | — | **`-0.001192`** | **`-0.003187`** | `-0.00140` | **`0.9970` (`PROMOTE`)** |

### Why the Four Interventions Couple Mechanistically

Checkpoint and runtime telemetry explain why none of `E2+E4`, `E3`, or `E5` works cleanly alone, while together they form a closed stabilizing loop:

1. **`E3` (`ZClip-4`) unlocks `E2`-cured `SharedSemBank` at Layer 9 (`3.40x` gate lift):**
   - `V27_Base` inherits `D4` global scalar ZClip over `All` parameters; because `D4` clips global step spikes indiscriminately, small-gradient gating projections in deep layers get suppressed whenever attention/pointer spikes occur. `E2` alone (`V30_E2_E4`) cures all 12 `SemBank` heads (`uniq = 64.0 / 64.0 / 64.0`, `agree = 73.9% / 71.4% / 72.9%`, `head_pr = 21.7–25.7`, `sr_sem = 0.0088–0.0107`), **yet L9 `gate_mean` stays timid at `0.02514` (`p99 = 0.3325`)**.
   - Adding `E3` (decoupled `ZClip-4` + `pointer.v` NorMuon) raises L9 `SemBank` `gate_mean` by **`3.40x` (`0.02514 -> 0.08549`, `p99 = 0.7412`)** on `seed 4829` and to **`0.05833` (`p99 = 0.6610`)** on `seed 9059` (`3.99x` above `V27_Base_s9059`'s `0.01463`). Conversely, running `E3` without `E2` (`E3_HeadMuon_ZClip4`) opens up `pointer.v`, **but injects into collapsed `SemBank` subspaces (`uniq = 22.5 / 23.5 / 29.8`, `agree = 11.0% / 13.2% / 16.9%`, `sr = 0.503–0.546`)**, degrading Mix by `+0.000840` (`KILL`).

2. **`E5` (`KV-RMS` + soft `mHC2` `0.50` stream balance) breaks `L10` `hc[0].w0` write ceiling saturation:**
   - In `HyperConnection`, write multiplier `w0 = 2.0 * sigmoid(write0 + 0.2)` saturates cleanly at `2.0`. In `V27_Base` (`s4829`), Layer 10's stream-0 write weights are **`100.0%` pegged against the ceiling (`w0 >= 1.99`, `w0_mean = 1.9999`)**.
   - Applying `E5` solo reduces `L10 w0 >= 1.99` to `22.9%`, yet `SemBank` remains collapsed (`uniq = 13.2–25.0`, `agree = 6.4–16.6%`) and `L6` depth isotropy degrades, costing `+0.001409 BPB` (`KILL`). Inside `V30_E2_E3_E4_E5`, `E5` brings `L10 hc[0].w0 >= 1.99` saturation all the way down to **`0.0%` (`w0_mean = 1.5976`)** (`1.1%` in `E_Stack`), allowing residual streams to stay dynamically balanced without sacrificing stability.

3. **`E4` (`HashGuard` adaptive Engram weight decay) eliminates `~10x` Engram hash-table norm inflation:**
   - Unbounded Engram hash tables accumulate high-norm stale slots (`T0_med = 2.586`, `T1_med = 2.338`, `T1_p99 = 3.559` in `V27_Base`). `E4` cuts median table row norms by **`~10x`** (`T0_med = 0.240`, `T1_med = 0.261`, `T1_p99 = 0.687`), removing late-stage overfitting pressure on sparse `n`-gram slots.

4. **`E3` (`pointer.v` HeadMuon) doubles `pointer.v` second-head effective dimensionality:**
   - With AdamW alone (`V27_Base`), `pointer.v` exhibits skewed two-head participation (`pv_pr = 11.507`, `pv_hpr = [10.67, 4.64]` with `smin = [0.374, 0.309]` on `s4829`; `pv_pr = 9.301`, `pv_hpr = [10.614, 3.704]` on `s9059`). Running `E2+E4` without `E3` leaves Head 1 under-utilized (`pv_pr = 11.125`, `pv_hpr = [11.165, 4.435]`). Adding `E3` lifts `pv_pr` to **`22.167`** (`s4829`, `pv_hpr = [14.389, 11.831]`, `smin = [0.614, 0.708]`) and **`23.505`** (`s9059`, `pv_hpr = [14.784, 12.948]`).

5. **Characteristic "Pay-Early, Harvest-Late" Trajectory:**
   - Because `E2` SIGReg (`lam_sem` ramping to `0.006`), `E4`, and `E5` initially constrain representation variance, `V30_E2_E3_E4_E5` trails `V27_Base` early on the 4-domain probe (`+0.00746` at step `537`, `+0.01118` at step `1,074` on `s4829`; `+0.00514` at step `536` on `s9059`), crosses below baseline by `40–50%` of training (`-0.00045` at `2,684` and `-0.00444` at `3,221` on `s4829`; already `-0.00076` by `1,072` and `-0.00822` at `3,217` on `s9059`), and holds its lead cleanly to the final checkpoint (`slope_20_80 = -0.008518` on `s4829`, `-0.004556` on `s9059`).

---

## 5. Failure Autopsies: What Got Killed & Reproducible Mechanistic Evidence

### 5.1 `E1_SIZ_D1` — Centered Vocab Homeostasis & Hinge Z-Loss Failure (`3221 -> 3758` Instability)

- **Outcome:** `E1_SIZ_D1` (`e1` solo) scored `0.978971` (`+0.000350 BPB`, `p_beat = 0.2046`, **`KILL`**), suffered heavy late erosion (`er = +0.00362`, `slope_50_100 = +0.008361`), slowed throughput by `-3,608 tok/s` (`62,700.4` vs `66,308.4`), and significantly degraded **rare tokens (`+0.002822 BPB`, `95% CI [+0.000276, +0.005260]`, `p_beat = 0.0152`)**.
- **Mechanism 1 (`wd_c = 0.006` too weak vs Sinkhorn step scale & `e1_rms_cap = 0.095`):** `E1` centers logits/embeddings and aims to cap `emb_centered_rms` at `0.095`. In final checkpoints, however, `emb_centered_rms` remained at `0.13232` (`E1_SIZ_D1`) vs `0.13188` (`V27_Base`), and the corrective centered pull (`wd_eff * e_hat ~ 0.00022`) was drowned out by unit-norm Sinkhorn updates (`~1.0`), leaving rare-token embeddings noisy while slowing step time (`+10.3 ms/step`).
- **Mechanism 2 (Hinge Z-loss at `14.203` shifted mean `lse` *up*):** On held-out evaluation batches, disabling unconditional Z-loss below the `14.203` hinge threshold removed low-`lse` anchoring: `lse_mean` rose from `15.912` (`V27_Base`, `frac>14.2 = 0.875`) to `16.129` (`E1_SIZ_D1`, `frac>14.2 = 0.918`) and `16.168` (`E_Stack`, `frac>14.2 = 0.923`), whereas `V30_E2_E3_E4_E5` (`V27` Z-loss intact) reduced `lse_mean` to `15.860` (`frac>14.2 = 0.868`).
- **Mechanism 3 (The Step `3221 -> 3758` Collapse):** On the live probe curve (`s4829`), `E1_SIZ_D1` led `V27_Base` cleanly through step `3,221` (**`-0.00433 BPB`**: `en -0.00802`, `cos -0.00210`, `code -0.00034`), then suffered an abrupt **`+0.00580 BPB` single-interval reversal** at step `3,758` (**`+0.00147 BPB`**: `en -0.00062`, `cos +0.00351`, `code +0.00276`), never recovering (`+0.00313` at `4,294`, `+0.00258` at `5,368`). `E_Stack` (`e1..e5`) mirrored this exact kink (`-0.00630` at `3,221` -> `-0.00088` at `3,758`, a `+0.00542` jump).
- **Decisive Proof by Ablation (`E_Stack` -> `V30_E2_E3_E4_E5`):** Dropping `E1` from `E_Stack` improved **Mix `-0.000225` (`en -0.000718`, `cosmo -0.000355`, `wiki -0.000080`)**, improved **Rare `-0.003498` (`0.679600 -> 0.676102`)**, eliminated erosion (**`-0.00215`**, from `+0.00219` down to `+0.00004`), and recovered **`+6,216.8 tok/s`** (`61,642.1 -> 67,858.9 tok/s`).

### 5.2 `V2_StreamMatchedSem` — Forced Gate Bandwidth & The In-Situ Co-Adaptation Trap

- **Outcome:** `V2_StreamMatchedSem` (`v2` solo) was the worst arm of Wave 14 (`0.982336`, **`+0.003715 BPB`**, `95% CI [+0.002872, +0.004546]`, `p_beat = 0.0000`, `Wiki +0.007772`, `5/62` Wiki wins, `Rare +0.007250`, **`KILL`**). Adding `V2` on top of `Kora v3.0-E` (`V30_E2_E3_E4_E5_V2`) similarly regressed **`+0.002652 BPB`** (`+0.002010` vs `V27_Base`, `dWiki +0.011639`, `dRare +0.003837` vs `V27` / `+0.005527` vs `E2..E5`, `p_beat = 0.0000`, **`KILL`**).
- **Mechanism:** `V2` forces `SemBank` residual injection gates (`gate_b` initialized near `-1.0`, stream-matched amplification) to aggressively push semantic writes regardless of token confidence. On `s4829`:
  - In `V30_E2_E3_E4_E5_V2`, mean `SemBank` gates surged to **`L3 = 0.29694`, `L6 = 0.16179`, `L9 = 0.25709` (`25.7%` at L9, `p99 = 0.7086`)** — `3.0x` to `724x` larger than `V30_E2_E3_E4_E5`'s organic gates (`0.00041 / 0.00905 / 0.08549`), lifting Layer 9's semantic residual ratio to `dx_sem/dblk = 6.08%` (`dx0/x0 = 2.78%`).
  - **The Co-Adaptation Diagnostic Lesson:** On a `2 x 512`-token held-out CPU panel, post-hoc in-situ zeroing of `SemBank` outputs inside `V30_E2_E3_E4_E5_V2` degraded natural Mix by `+0.00103` (`en +0.00125, cos +0.00128, code +0.00033`, though `wiki -0.00226`), and inside `V2_StreamMatchedSem` degraded Mix by `+0.00042` (`wiki -0.00162`) — an apparent local utility (`+0.0010` to `+0.0035` depending on batch/layers) that **masks `+0.00265` to `+0.00372` end-to-end training harm**. Downstream blocks co-adapt to rely on the forced `25.7%` noisy residual channel during training, so post-hoc ablation breaks their learned expectation even though removing the forced-gate bias produces a strictly superior model end to end.

### 5.3 `V3_DualBandEngram`, `V4_MultiAnchorValRoute` & `V1_DeepPyramidFFN`

- **Outcome:** `V_Stack` (`v1..v5`) finished at `0.980026` (`+0.001405`, `p = 0.0004`, `KILL`), while `EV_GrandStack` (`e1..e5,v1..v5`) finished at `0.978677` (`+0.000056` vs `V27_Base`, `57,150.2 tok/s`, and **`KILL`** head-to-head vs `E_Stack` at `+0.000473`, `dWiki +0.006251`, `p = 0.1334`).
- **Mechanism (`V3_DualBandEngram` attenuating L1 and shifting load to L10):** `V3`'s stream-RMS `inject_streams` attenuated Layer 1 Engram write amplitude by **`4.1x`** (`dx_rms = 0.4590` in `V27_Base` -> `0.1120` in `EV_GrandStack`, `0.0902` in `V_Stack`) while inflating Layer 10 gates (`g_bi = 0.3062 / 0.2250`, `g_tri = 0.2065 / 0.1680`). Controlled `2 x 512` held-out CPU ablations show that muting `L1` Engram cost `+0.01863 BPB` in `V27_Base`, falling to `+0.01010 BPB` in `V_Stack` and just **`+0.00419 BPB`** (`code +0.00047`) in `EV_GrandStack`, while `L10` ablation dependence jumped from `+0.00074 BPB` (`V27_Base`) to `+0.00895` (`V_Stack`) / `+0.00667 BPB` (`EV_GrandStack`). Stripping early `n`-gram lexical features out of Layer 1 degraded fast early-layer conditioning without paying back the cost at Layer 10.
- **Mechanism (`V4_MultiAnchorValRoute` & `V1_DeepPyramidFFN` dead complexity):** In both `V_Stack` and `EV_GrandStack`, `V4` learned softmax anchor weights stayed **`88.4–96.2%` anchored on `V0`** across Layers 4–11 (`<= 5.9%` on `V3`/`V6`). Post-hoc ablation forcing `V0`-only value routing yielded essentially zero or slightly favorable change on the `2 x 512` CPU panel (`-0.00008` Mix / `-0.00173` Wiki in `V_Stack`; `+0.00007` Mix / `-0.00031` Wiki in `EV_GrandStack`). Similarly, `V1_DeepPyramidFFN` reallocates FFN/MoE expert widths toward deeper layers (`[2304, 1792, 896, 896, 896, 896, 1024, 1536, 1664, 1678, 2304, 2304]` vs `V27_Base`'s `[2304, 2304, 1152, 1152, 1152, 1152, 1152, 1152, 1104, 1054, 2256, 2256]`), yet adding `V1` onto `E2..E5 + V5` (`V30_E2_E3_E4_E5_V1_V5`) worsened Mix by **`+0.001338 BPB`** (`0.980781` vs `0.979443`, `KILL`), and adding `V1` onto `E2..E5 + V2` (`V30_E2_E3_E4_E5_V1_V2`) yielded only `-0.000147 BPB` within a `KILL` arm (`0.980484`).

### 5.4 The `V5 + E3` Collision on `pointer.v` (And the Clean `E2 + E4 + E5 + V5` Hypothesis)

- **The Puzzle:** Individually, both `V5_BilinearCopyVerify` (`-0.000903` s4829 / `-0.002234` s9059, **`2/2` `PROMOTE`**) and `V30_E2_E3_E4_E5` (`-0.000642` s4829 / `-0.006399` s9059, **`PROMOTE` on s9059**) outperform `V27_Base`. Yet combining them (`V30_E2_E3_E4_E5_V5`) dropped Mix to `0.979443` (**`+0.000822` vs `V27_Base`**, **`+0.001464` (`p = 0.0004`, `KILL`)** vs `V30_E2_E3_E4_E5`, and **`+0.001725` (`p = 0.0000`, `KILL`)** vs `V5` solo) — a **`+0.002367 BPB` negative interaction**!
- **Exact Root Cause (Head 0 Sign Inversion via Optimizer Collision):** `E3` applies `NorMuon` orthogonalization (`cwd = 0.01`) specifically to `pointer.v` reshaped as `(2, 32, 512)`, while `V5` learns signed bilinear verification weights (`v_gate`, `v_mix`, `v_agr_gate`) directly coupled to `pointer.v` Head 0 & Head 1 outputs. Comparing checkpoint weights directly across all five `V5`-containing arms proves exact pathology in `V30_E2_E3_E4_E5_V5`:

| Arm (`seed 4829` unless noted) | `pv_norm` `[H0, H1]` | `pv_hpr` `[H0, H1]` | `pv_smin` `[H0, H1]` | `v_gate` `[H0, H1]` | `v_mix` `[H0, H1]` | `v_agr_gate` | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `V5_BilinearCopyVerify` (`s4829`) | `[19.29, 20.89]` | `[19.25, 21.11]` | `[1.970, 2.269]` | `[+0.10973, +0.07830]` | `[+0.46454, +0.31270]` | `0.29564` | **`PROMOTE`** (`-0.000903`) |
| `V5_BilinearCopyVerify_s9059` | — | `[18.70, 20.57]` | — | `[+0.13421, +0.09294]` | `[+0.48520, +0.30425]` | `0.31282` | **`PROMOTE`** (`-0.002234`) |
| `V_Stack` | — | `[19.54, 20.08]` | — | `[+0.10894, +0.09054]` | `[+0.44121, +0.29062]` | `0.30617` | `KILL` (`V1..V4` drag) |
| `EV_GrandStack` | — | `[19.84, 19.64]` | — | `[+0.11978, +0.09720]` | `[+0.45350, +0.27072]` | `0.29861` | `SCALE-WATCH` (`V1..V4` drag) |
| `V30_E2_E3_E4_E5_V1_V5` | — | `[18.68, 19.86]` | — | `[+0.13639, +0.08749]` | `[+0.46533, +0.26625]` | `0.30033` | `KILL` |
| **`V30_E2_E3_E4_E5_V5`** | **`[25.64, 27.90]`** | `[19.02, 20.00]` | **`[2.574, 2.867]`** | **`[-0.09180, +0.05947]`** | **`[-0.45982, +0.27750]`** | `0.31808` | **`KILL` vs E2..E5 & V5** |

Notice that **every healthy `V5` run keeps `v_gate[0] > +0.10` and `v_mix[0] > +0.44`**, whereas in `V30_E2_E3_E4_E5_V5`, `pv_norm` ballooned by `+33%` (`[25.64, 27.90]`, `smin = [2.574, 2.867]`) and **Head 0 flipped polarity (`v_gate[0] = -0.09180`, `v_mix[0] = -0.45982`)**, creating destructive bilinear subtraction on the copy head! Because `V5` (`AdamW`) already achieves `pv_pr = 32.02` (`pv_hpr = [19.25, 21.11]`) *without* `E3`'s `pointer.v` HeadMuon, **the immediate clean follow-up test is `E2 + E4 + E5 + V5` retaining `ZClip-4` (`E3` clipping) while disabling `HeadMuon` on `pointer.v`**.

---

## 6. Stage-0 CPU Verification & Drop-In Rust `Q4_0` CPU Deployment (`kora_rs_v27`)

### 6.1 Stage-0 CPU Structural Audit (`kora_v30_local/audit_v30_cpu.json`)

Prior to any GPU launch, all 15 named Wave 14 configurations plus custom combination `e1+v2+v5` passed automated CPU verification (`all_pass = true`, `gpu_used = false`):
- Zero causal leakage and zero cross-BOS attention leakage (`0.0` max diff).
- Exact greedy/prefill vs cached KV decode parity (`24 / 24` verified).
- Static AST verification confirmed zero GPU-CPU host synchronization calls in training step paths.
- Autograd & finite-difference gradient integrity: `37 / 37` new module gradients live, `E1` hinge grad error `5.40e-8`, `E2` SIGReg grad error `5.00e-12`.

### 6.2 Verified `V30_E2_E3_E4_E5` Q4_0 Drop-In Export (`kora_rs_v27`)

Because `E2`, `E3`, `E4`, and `E5` act solely through training-time regularization and optimizer dynamics, `kora_rs_v27/export_kora_v27.py` exports `V30_E2_E3_E4_E5` (`seed 4829` checkpoint) directly into the exact `kora-v2.7-relu2` binary schema (`103,823,888` stored / `56,637,968` active params, `296` quantized/FP32 tensors, zero inference overhead):

- **Artifact:** `kora_rs_v27/artifacts/v30-e2345-q4_0.kora2`
  - **File size:** `65,578,368` bytes (`65.58 MB` decimal / `62.54 MiB`)
  - **SHA-256:** `88b9c8ad0b661426198810fcca921a3748ee6024f2c998b7ec1fdd528a1608bd`
- **Direct Rust-vs-PyTorch CPU Parity (`64`-position 4-domain check, `OMP_NUM_THREADS=2`):**
  - `AVX-512` Rust vs PyTorch `Q4_0` oracle (same weights): `max_logit_diff = 9.78e-06`, `max_probability_diff = 8.05e-06`, `64 / 64` greedy token match (`cached PyTorch: 9.54e-06`, `AVX2: 8.94e-06`).
  - `prefill_decode_max_diff = 0.0`, `last_only_max_diff = 0.0`, `cross_bos_max_diff = 0.0`.
  - **Held-out `1,024`-token `Q4_0` quantization delta (`seed 4829` checkpoint):** FP32 `NLL = 2.898412` (`PPL = 18.1453`) -> `Q4_0 NLL = 2.917216` (`PPL = 18.4897`), `ΔNLL = +0.018804`.
- **CPU Inference Footprint & Qualified AVX-512 Throughput:**
  - From the qualified idle-CPU preflight baseline for this exact `103M Q4_0` layout (`kora_rs_v27/audit_kora_rs_v27_phase2.json`): **`4,248.1 tok/s`** B1 greedy decode (`4,067.0 tok/s` fixed), **`9,042.5 tok/s`** prompt prefill, **`69.95 MiB`** peak RSS, batched decode **`4,703.9` / `5,482.4` / `5,378.4 tok/s`** (`B8 / B16 / B32`), and **`0`** Rust heap allocations inside decode loops. (Under concurrent background GPU training load at ~12.5–15.6% CPU contention, `v30-e2345-q4_0.kora2` itself ran live B1 decode at `3,960 tok/s` median / `3,984 tok/s` peak with `69.52 MiB` peak RSS and `7,738–8,481 tok/s` prefill.)

---

## 7. Honest Limitations & Next Verification Steps

1. **Small Seed Sample (`n = 2` seeds: `4829` and `9059`):**
   - Document-level paired bootstraps (`n = 399` validation documents per seed; `798` paired document evaluations pooled) yield overwhelming certainty (`p_beat = 1.0000`) on `V30_E2_E3_E4_E5` (`-0.003520 BPB`) and `V5_BilinearCopyVerify` (`-0.001569 BPB`), and `V30_E2_E3_E4_E5` halved `V27_Base`'s seed spread (`0.001449` vs `0.004308`). Nevertheless, two seeds only provide an initial range rather than a tight inter-seed standard error, and downstream multiple-choice suites (`ARC`, `HellaSwag`, `PIQA`) remain statistically underpowered at `n = 2` outside `LAMBADA` (`p_exact = 0.009304`). Adding a third independent seed (e.g., `seed 104729`) should precede full-scale commitment.

2. **Undertrained / Compute-Limited `256 MiB` Regime (`1.16 tok/active_param`):**
   - Each Wave 14 `256 MiB` run consumes `65,830,590` tokens over `56,637,968` active parameters (`1.1623 tok/active_param`). Improvements observed here — particularly regularization penalties (`E2` SIGReg, `E4` HashGuard, `E5` mHC balance) that carry an early-step tax (`+0.007` to `+0.011 BPB` at steps `537–1,074`) before paying off — **must be tested in an overtrained unique-token regime**. This directly motivates the active `1 GiB` unique overtrain arena in `kora_scale_arena` (`25.43M` stored / `13.63M` active params on `263,396,058` unique target tokens = **`19.3239 tok/active_param`**, `16.6x` higher tokens-per-active-parameter intensity).

3. **SWA Probe-Overlap Discipline:**
   - `StreamingTriSWA` selects its smoothing candidate (`raw`, `tri_linear`, or `tri_quad`) using periodic 4-domain probe batches (`v30_geometry_probe`). Because SWA selection consumes information from probe evaluations during training, trajectory slopes and final promotion verdicts must treat the untouched full paired validation set (`en / cosmo / code / wiki`) as ground truth rather than probe gains. Notably, `V30_E2_E3_E4_E5` rejected SWA cleanly on both seeds (`accepted = False`, raw checkpoint superior) while maintaining `scale_safe = True`.

4. **Priority Follow-Up Experiment (`E2 + E4 + E5 + ZClip-4 + V5` without `E3` HeadMuon on `pointer.v`):**
   - Resolving the `pointer.v` optimizer collision identified in Section 5.4 — keeping `V5_BilinearCopyVerify`'s `Δ=0` architectural gain under AdamW while retaining `V30_E2_E3_E4_E5`'s full stabilization stack (`E2 + E4 + E5 + ZClip-4` only) — is the highest-leverage next candidate to test first in `256 MiB` paired validation and then in `kora_scale_arena`'s `19.32 tok/active_param` tournament.
