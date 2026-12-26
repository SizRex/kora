# Kora v3.0 (Wave 14) — Full-Scale `103.8M / A56.6M` Arena Suite

Full-scale Wave 14 `Kora v3.0` implementation built strictly on top of the verified `103,823,888` stored / `56,637,968` active `Kora v2.7` baseline (`CUSTOM:j3+d1+d2+d3+d4`), combining Hydrogen zero-inference-cost dynamics (`E1–E5`, `E_Stack`) and Neon strictly iso-budget architecture breakthroughs (`V1–V5`, `V_Stack`) into `EV_GrandStack` (plus arbitrary `CUSTOM:e1+e2+v1+...` subsets).

## Files

- `v30_arms.py` — Full-scale `103.8M / A56.6M` model suite (`V27_Base`, `E1–E5`, `E1_E2`, `E_Stack`, `V1–V5`, `V_Stack`, `EV_GrandStack`, `CUSTOM:...`), E1 excess hinge CE (`e1_likelihood` & single-pass analytic `e1_linear_ce_fast`), E2 `AdaFastSIGRegFn` + `commit_e2_readers`, geometry probe, and diagnostics.
- `v30_optim.py` — Anti-blowup Wave 14 optimizer (`w14_wd01` `1x` AdamW `wd=0.015` + `nodecay` `1x` AdamW `wd=0.0`, `betas=(0.9, 0.95)`, zero new Wave 14 tensors in `8x control` / `4x control_vec` / `NorMuon`), E1 + E4 Sinkhorn, E3 per-head `pointer.v` `(2, 32, 512)` NorMuon + 4-bucket spike-only `ZClip-4`, E5 `K/V` `2x(256, 512)` & `Q` `8x(64, 512)` polar5 split + soft `mHC2` `0.50` ceiling + scale-safe `3%` `[128, 4096]` streaming `Tri-SWA`.
- `run_v30_rocm.py` — ROCm Pass 3 / Eager arena runner (`64 / 256 / 512 MiB`, `seed 4829` & `9059`, `--import-base-from`, zero host syncs inside `step()`, strict resume contract on `mib/steps/total_steps/seed/arm/flags/engine/schedule_sha`, `Tri-SWA`, natural 4-domain eval, live geometry probe, and all 6 benchmarks `ARC / Hella / PIQA / LAMBADA / HumanEval / MBPP`).
- `check_v30_cpu.py` — Pure-CPU (`0% GPU`) Stage-0 verification harness generating `audit_v30_cpu.json`.

## Stage-0 Pure-CPU Audit Scorecard (`audit_v30_cpu.json`, `0% GPU`)

All 15 arms + `CUSTOM:e1+v2+v5` passed `ALL_PASS=True` (`103,823,888` stored, `56,637,968` active, `12,845,056 B` BF16 KV cache, `0.0` future causal leak, `0.0` cross-BOS leak, exact 1-to-1 optimizer bijection, zero host syncs in `step()` AST):

| Arm | `dStored / dActive` | `FLOPs/tok (dFLOPs)` | `dKV` | `Leak (fut, bos)` | `24/24` Decode `max_err` | Live New Grads / 2-Step CPU Train |
|:--|:--|--:|--:|--:|--:|:--|
| `V27_Base` | `0 / 0` | `119,826,562 (+0)` | `0 B` | `(0.0, 0.0)` | `24/24 (0.00e+00)` | control |
| `E1_SIZ_D1` .. `E5_HeadKV_StreamBalance` | `0 / 0` | `119,826,562 (+0)` | `0 B` | `(0.0, 0.0)` | — | `E1` hinge grad err `5.40e-08`; `E2` SIGReg grad err `5.00e-12` |
| `E_Stack` | `0 / 0` | `119,826,562 (+0)` | `0 B` | `(0.0, 0.0)` | — | `0/0` (`10.7428 -> 10.7266`), live `reader_gate_ema` |
| `V1_DeepPyramidFFN` | `0 / 0` | `119,826,562 (+0)` | `0 B` | `(0.0, 0.0)` | `24/24 (0.00e+00)` | pure FFN pyramid (`<= 2304`) |
| `V2_StreamMatchedSem` | `0 / 0` | `119,826,050 (-512)` | `0 B` | `(0.0, 0.0)` | `24/24 (0.00e+00)` | `18` new tensors (`w14_wd01`/`nodecay`) |
| `V3_DualBandEngram` | `0 / 0` | `119,826,050 (-512)` | `0 B` | `(0.0, 0.0)` | `24/24 (0.00e+00)` | `6` new tensors (`w14_wd01`/`nodecay`) |
| `V4_MultiAnchorValRoute` | `0 / 0` | `119,820,418 (-6,144)` | `0 B` | `(0.0, 0.0)` | `24/24 (0.00e+00)` | `8` new tensors (`nodecay`) |
| `V5_BilinearCopyVerify` | `0 / 0` | `119,826,562 (+0)` | `0 B` | `(0.0, 0.0)` | `24/24 (0.00e+00)` | `5` new tensors (`w14_wd01`/`nodecay`) |
| `V_Stack` | `0 / 0` | `119,819,394 (-7,168)` | `0 B` | `(0.0, 0.0)` | `24/24 (0.00e+00)` | `37/37` live (`min_gn=3.50e-07`, `10.6865 -> 10.8007`) |
| `EV_GrandStack` | `0 / 0` | `119,819,394 (-7,168)` | `0 B` | `(0.0, 0.0)` | `24/24 (0.00e+00)` | `37/37` live (`min_gn=1.40e-05`, `0.0` reload & resume diff) |

## Pass 3 & Pass 4 Engine Compatibility

- **ROCm Pass 3 (`--engine pass3`):** Ready out-of-the-box for ALL 15 arms and any `CUSTOM:...` subset. Preserves Pass 3 HIP fast paths for `MoE` (`SquaredExperts + router + hc_combine`), `GQA` (`prepare_qkv + Attention`), `SemProduct` (`Product + Select + WeightedRead`), `DualCopyDoc` (`_Copy + dual_witness`), `HC + Canon` (`Entry + _HCExit`), `DepthRoute` (`Depth`), `LinearCE` (`copy_ce` or single-pass analytic `e1_linear_ce_fast`), and `NorMuon` (`V30MuonPlan`).
- **ROCm Pass 4 (`--engine pass4` / `--plan-only`):** `V1_DeepPyramidFFN` and the `E3/E5` NorMuon splits are already Pass-4 ABI-legal (`r % 32 == 0`, `(m*n) % 4 == 0`, `widths <= 2304`, `betas == (0.9, 0.95)`). Remaining Wave 14 features require localized Pass 4 kernel/graph hooks (`copy_ce_p4` & `balance_sweep_p4` for `E1/E4`; static 16-proj `SIGRegHook` + `sem_commit_p4` for `E2`; 4-bucket `clip_scale_p4` for `E3`; `adamw_p4 kind=3` for `E5`; `Micro.block` stream-RMS hooks for `V2/V3`, `Boundary` ephemeral `v_anchors` for `V4`, and 6-line `pointer_p4` epilogue for `V5`) while leaving `gqa_fwd_p4`, `moe_up_relu2_p4`, `sem_product_fwd_p4`, and `dual_copy_fwd_p4` untouched.

## Launch Commands

Run from inside `kora_v30/` (one GPU process at a time when RX 7900 XTX is free):

### Pure-CPU Stage-0 Audit (`0% GPU`)

```powershell
$env:HIP_VISIBLE_DEVICES=''; $env:ROCR_VISIBLE_DEVICES=''; $env:CUDA_VISIBLE_DEVICES=''; $env:OMP_NUM_THREADS='2'; python -B -u check_v30_cpu.py
```

### `103.8M` `256 MiB` Wave 14 Tournament — Seed `4829` (ROCm Pass 3)

```powershell
$env:HIP_VISIBLE_DEVICES='0'; $env:ROCR_VISIBLE_DEVICES='0'; $env:KORA_CACHE_ONLY='1'; $env:OMP_NUM_THREADS='2'; python -B -u run_v30_rocm.py --engine pass3 --mib 256 --seed 4829 --arms E1_SIZ_D1 E1_E2 E_Stack V1_DeepPyramidFFN V2_StreamMatchedSem V3_DualBandEngram V4_MultiAnchorValRoute V5_BilinearCopyVerify V_Stack EV_GrandStack --import-base-from ../benchmarks/kora_v27_wave10_11/wave11_256m_17arms_results.json --benchmarks --save-ckpts --resume --out run_w14_256m_s4829
```

### `103.8M` `256 MiB` Wave 14 Confirmation — Seed `9059` (ROCm Pass 3)

```powershell
$env:HIP_VISIBLE_DEVICES='0'; $env:ROCR_VISIBLE_DEVICES='0'; $env:KORA_CACHE_ONLY='1'; $env:OMP_NUM_THREADS='2'; python -B -u run_v30_rocm.py --engine pass3 --mib 256 --seed 9059 --arms V27_Base E_Stack V_Stack EV_GrandStack --benchmarks --save-ckpts --resume --out run_w14_256m_s9059
```
