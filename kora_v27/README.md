# Kora v2.7 (`Wave 10–11` Package & ROCm Pass 3 Suite)

**Kora v2.7 reached 0.97862 Mix BPB on validation.** The 12-layer RX 7900 XTX tournament used one training seed (4829), 65,830,590 valid targets and 5,368 updates. The winning `V27_J3_D1_D2_D3_D4` row uses the v2.5 inference architecture. All numbers below refer to that small arena.

| Comparison | Result |
|---|---|
| D1–D4 vs Wave 10 J3 (0.98640) | −0.00778 Mix BPB, 95% document interval [−0.00881, −0.00677], 5,000/5,000 bootstrap wins |
| D1–D4 vs Wave 10 RX v2.5 rerun (0.99046) | −0.01184 Mix BPB |
| BPB of reference solutions | MBPP 1.1592 (−0.0499 vs J3, −0.0523 vs v2.5), HumanEval 0.8233 (−0.0217 vs J3, −0.0232 vs v2.5) |
| Steady updates / whole training loop | D1–D4 66,308 / 66,031 tok/s, J3 65,374 / 65,052 tok/s. D1–D4 peak reserved 5.037 GiB. |

The historical `p_better` field is the bootstrap win fraction `Pr*(Δ < 0)`. It measures document resampling uncertainty conditional on these weights. Training-seed variability is unknown. The Wave 11 archive contains 16 comparisons and the **same J3 row** as Wave 10. The full evaluation includes prefixes used to choose SWA. Excluding the 32 probe documents leaves a −0.00766524 Mix advantage [−0.00872806, −0.00659422]. The [research log](../docs/RESEARCH_LOG.md) gives selection, overlap and transfer limitations.

## Package File Map

### Wave 10 (`Kora v2.6`) Harness
- [`v26_arms.py`](v26_arms.py) — Wave 10 model/schedule arm registry (`V25_Base`, `J1–J5`, `P1–P5`, `Q1–Q5`, and stacked combinations).
- [`v26_optim.py`](v26_optim.py) — Wave 10 hybrid optimizer (`V26HybridOptimizer`), `J1` wake taper, `J2` full cooldown anneal, `J3` tail polish + `GatedCPUSWA`, and `J4` subtable sparse engram update.
- [`check_v26_cpu.py`](check_v26_cpu.py) — Pure-CPU Stage-0 verification harness for Wave 10 arms (`0% GPU`).
- [`run_v26_rocm.py`](run_v26_rocm.py) — Local RX 7900 XTX (`gfx1100`, ROCm Pass 3) Wave 10 arena runner, paired bootstrap evaluator, and downstream benchmark harness.

### Wave 11 (`Kora v2.7`) Harness
- [`v27_arms.py`](v27_arms.py) — Wave 11 challenger & dynamics registry (`Z1–Z5`, `W1–W5`, `D1–D5`, `D_Stack`, `Kora v2.7` / `V27_J3_D1_D2_D3_D4`, and replacement tests such as `W1_SemRecycle`).
- [`v27_optim.py`](v27_optim.py) — Strict 1-to-1 parameter-ownership optimizer builder (`build_v27_optimizer`) implementing `D1–D5` and guaranteeing zero Wave 11 parameters enter `H5`'s `8x` control bucket.
- [`check_v27_cpu.py`](check_v27_cpu.py) checks the 24 named arms plus the five custom tournament combinations. The [historical run](../benchmarks/kora_v27_wave10_11/audit_v27_cpu.json) passed 24/24 named arms. Matrix FLOPs did not increase (14 equal, 10 lower). The current check requires exact equality for the winner, checks hidden states, logits and final pointer-mixture probabilities across 24 chunked positions, tests future and cross-BOS perturbations and runs two gradient steps per arm.
- [`run_v27_rocm.py`](run_v27_rocm.py) — Local RX 7900 XTX (`gfx1100`, ROCm Pass 3) Wave 11 arena runner with generalized `V27MuonPlan` (`ld % 32 == 0`), WDDM TDR phase barriers, erosion telemetry (`40→70%` vs `70→100%`), `5,000`-draw paired bootstrap, and 6 downstream benchmarks (`ARC`, `HellaSwag`, `PIQA`, `LAMBADA`, `HumanEval`, `MBPP`).

### Local Training Engine (`rocm_pass3/`)
- [`rocm_pass3/README_ROCM_PASS3.md`](rocm_pass3/README_ROCM_PASS3.md) — Documentation and audit summary for the 25 new HIP kernels (6 WMMA + 19 vector/dispatch), reaching `68,068 tok/s` on `F0` (`+28.61%`) and `67,129 tok/s` on `Kora v2.5 Champion` (`+33.32%`), cutting reserved VRAM from `6.43 GiB` to `5.04 GiB`, with zero resets observed in the archived monitoring window.

---

## What the budget check covers

D1–D4 add no inference parameters, counted matrix FLOPs or nominal BF16 KV versus v2.5 in the 12-layer arena. The reference has 103,823,888 stored parameters and 56,637,968 active after subtracting inactive experts. It counts all sparse table rows. At context 1,024 the main and CopyDoc KV formulas give 12,582,912 and 262,144 bytes. These counts exclude allocator overhead, carry buffers, host SWA storage and inference latency. A separate [cache test](test_reproduction.py) filled 1,024 positions with two synthetic documents, retained the second at overflow and compared the next 15 tokens against a clean prefix. CPU FP32 and BF16 KV both reproduced hidden states, logits, mixed probabilities and greedy IDs. The tested perturbations do not establish isolation on arbitrary trained weights or streams.

The v2.7 PyTorch `FlopCounterMode` measures `features` with the default dispatch, a single 1×16 input and no LM head. Its 2,902,951,968 FLOPs are for **one sequence**. The v2.5 CPU test forces exact dispatch and includes the head (1,510,443,040 FLOPs per sequence). The counts use different boundaries.

The 14-layer Blackwell throughput fixture (510,417,178 stored / 160,061,722 active) used gated 576-wide experts, two 262,144-row tables, F0 and ordinary CopyDoc. The [freeze proposal](../docs/kora_v2_architecture_freeze.md) specifies ReLU² width 864 and 262,144 / 131,072 rows. A proposed v2.7 transfer still needs a new census and parity run with SkipHash, DualCopyDoc, DepthBackout and `vocab_rows=32768` instead of the default 16,384. The transfer rules below are hypotheses.

## The Four Promoted `Kora v2.7` Upgrades (`D1–D4`)

| Upgrade | Target Mechanism | Mathematical Formulation (`v27_optim.py`) | `510M-A160M` (`45B` WSD) Transfer Rule |
| :--- | :--- | :--- | :--- |
| **`D1`** `SoftCenterVocabSinkhorn` | `tied_vocab` (`BalancedNesterov`) on `E[:V]` only (`static_engram` untouched) | Given vocabulary gradient $G = \nabla_{E[:V]}\mathcal{L}$ with row norms $r_v = \lVert G_{v,:}\rVert_2$, mean $\bar{r}$, and $\tau = k_{\text{snr}}\bar{r}$ (`snr_k = 0.25`): shrink rows $G_{v,:} \leftarrow \frac{r_v}{r_v + \tau} G_{v,:}$ before `balance_direction`. Post-step, cancel exact drift $\Delta\mu = \mu_{\text{post}} - \mu_{\text{pre}}$ and relax residual mean: $W_v \leftarrow W_v - \Delta\mu - \lambda_\mu \eta_{\text{eff}}(\mu_{\text{post}} - \Delta\mu)$ (`mean_relax = 0.10`). | Apply identically on `vocab_rows = V = 32,768` (`snr_k = 0.25`, `mean_relax = 0.10`). Independent of batch size ($12\text{K}$ vs $131\text{K}$ tok/step) because $\tau$ scales with $\bar{r}$. |
| **`D2`** `BoundedControlTaper` | `H5` `control`, `control_vec`, `canon`, depth & `SharedSemBank` logits | Splits `.gate.weight`, `.gate_ctx.weight`, `.query` (`numel >= 64`) into `control_vec` (`mult = 4.0`, `wd = 0.015`). Across `[start_tokens, wake_tokens]` where `wake_tokens = min(4e9, 0.70 * steps * tokens_per_step)` and `start_tokens = 0.15 * wake_tokens`, cosine-tapers `canon` `10.0→2.5` and `control` / `control_vec` (`8.0` / `4.0`) `→1.5`. Applies soft priors $\Delta\ell_{\text{id}} = -0.004\,\eta_{\text{ctrl}}\max(\ell_{\text{id}} - 2.5, 0)$ and $\ell_{\text{sem}} \leftarrow \ell_{\text{sem}}(1 - 0.01\,\eta_{\text{ctrl}})$. | **Token-horizon bounded:** `wake_tokens` caps at `4.0B` tokens (`start = 0.6B` tokens, completing by `~8.9%` of the `45B`-token run), then holds bounded `1.5x` / `2.5x` multipliers cleanly through WSD plateau & decay. |
| **`D3`** MonotonicPolishSWA | Learning-rate tail and CPU averaging | The cosine joins a smooth taper after 85% of training and ends at 0.020 of peak. J3 decreases monotonically too, briefly exceeding the v2.5 cosine by up to 0.00852 of peak at step 4,700 (87.6%). | Test transfer to WSD decay separately. The averaging window spans at most 128 steps. |
| **`D4`** DisjointDeviceZClip | Route vs trunk | Two device-resident estimators clip the two groups at 0.55 and 0.85 after warmup. Clipping adds no explicit host readback. | Recheck thresholds and graph capture on the target hardware. |

D3 records **18 snapshots** on this schedule, from 5,287 through 5,367 every five steps plus 5,368. `max_snaps=16` determines stride. Three of five custom composite D3 arms selected an average. The separately named D_Stack also averaged. D1+D2+D3+D5 and W1+D1–D5 retained raw weights. The winner selected the triangular linear average (raw probe 0.99026695 → selected 0.99006991). New results include the loop rate, actual snapshot steps, recording and selection times, and retained CPU tensor bytes. The latter exclude temporary candidates and allocator overhead. The B6×A2 training loop retains nine explicit synchronizations per update, metric reads and counter transfers.

Adding D5 to D1+D2+D3 increased Mix BPB by **+0.00111**. Relative to D1–D4 the change was only +0.000008. D4 after D1–D3 gave −0.00066 [−0.00155, +0.00026]. The overlapping erosion windows share step 3,758. Erosion fell from +0.00815 to +0.00438 and still exceeded the 0.0005 threshold. W1 with D1–D5 held fixed raised Mix by +0.00356355 and lowered Wiki by 0.00663867. This replacement also reallocates capacity. There is no W1 isolation result for D1–D4.

## Reproducing audits and runs

### CPU checks in a fresh clone

From `kora_v27/`, use CPython 3.12, NumPy 2.2.6 and PyTorch 2.8.0+cpu. The synthetic route needs no dataset. Use `--out -` on Stage-0 checks for JSON on stdout and progress on stderr. Ordinary invocations write ignored JSON reports in the current directory.

```powershell
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu numpy==2.2.6
python -B check_v26_cpu.py --synthetic-kappa
python -B check_v27_cpu.py
python -B test_reproduction.py
python -B rocm_pass3/qualify_pass3.py --cpu-only
```

Synthetic kappa tests the canonical-match mechanism and deliberately skips tokenizer identity. To verify the real 16,384-entry vocabulary, pass `--tokenizer FILE` or `--cache-root ../local_cache_v7` to `check_v26_cpu.py`. The pinned tokenizer SHA-256 is `ef2a71410598e0c363a5753f0e9a1699112c7d16ec752482e9b59baa7a948859`. The resulting 11,742 classes must hash to `c02775c957957ac37803c90a10c47783e09190a295fde0ea35817206910bbfbc`.

### Offline statistical replay

```powershell
python -B ../benchmarks/replay.py
```

This uses NumPy and published arrays only. It also recomputes the D4 and W1 contrasts, the exclusion of probe documents and both erosion windows. See the [ordered validation IDs](../benchmarks/kora_v27_wave10_11/validation_ids.json).

### Local hardware replication

Complete [data import, offline compilation and device qualification](rocm_pass3/README_ROCM_PASS3.md#running-locally) first. Use Windows, a free RX 7900 XTX, PyTorch `2.9.1+rocm7.2.1`, HIP `7.2.53211-158bd99533` and the pinned SDK. Both runners accept `--cache-root` and default to `../local_cache_v7` from this directory. Add `--preflight` to check inputs, baseline and output compatibility on CPU without training. Only [the F0/Champion trainer](rocm_pass3/train_rocm_pass3.py) supports `--strict` and optimizer checkpoint resume.

```powershell
# Short smoke in a separate directory
python -B run_v27_rocm.py --mib 64 --steps 25 --arms V26_J3 CUSTOM:j3+d1+d2+d3+d4 --out runs/v27_smoke

# Fresh pair with a newly trained J3
python -B run_v27_rocm.py --mib 256 --seed 4829 --arms V26_J3 CUSTOM:j3+d1+d2+d3+d4 --benchmarks --paired --save-ckpts --out runs/v27_full

# Historical comparison using the archived Wave 10 J3
python -B run_v27_rocm.py --mib 256 --seed 4829 --arms CUSTOM:j3+d1+d2+d3+d4 --import-base-from ../benchmarks/kora_v27_wave10_11/wave10_256m_12arms_results.json --benchmarks --save-ckpts --out runs/v27_import
```

Canonical result keys work directly as `--arms` tokens. In particular `V27_J3_D1_D2_D3_D4` is equivalent to `CUSTOM:j3+d1+d2+d3+d4`. Use `V26_J3` for the base because `CUSTOM:j3` is local to the runner version. Seed suffixes are assigned automatically. `--paired`, `--base-key` and `--import-base-from` require an actual comparison. An unpaired run prints `N/A`. The [archive contract](arena_run.py) verifies code, engine, data, validation order, counts, seed, flags, steps and benchmarks before skipping completed arms. A short run cannot resume a full experiment. `--save-ckpts` saves new weights for evaluation with SHA-256, without optimizer or RNG state. Imported results supply no weights.

To replay the precise arm inventory of each archive in PowerShell, use its ordered result keys. The first three commands train fresh arms. The fourth explicitly reuses the historical J3 to match Wave 11.

```powershell
$Archive = "../benchmarks/kora_v27_wave10_11"
function Get-ArenaKeys($Name) {
    (Get-Content -Raw "$Archive/$Name.json" | ConvertFrom-Json).arms.PSObject.Properties.Name
}
$Screen = @(Get-ArenaKeys "wave10_64m_20arms_results")
$Scale = @(Get-ArenaKeys "wave10_256m_12arms_results")
$Smoke = @(Get-ArenaKeys "wave11_smoke_19arms")
$Final = @(Get-ArenaKeys "wave11_256m_17arms_results" | Where-Object { $_ -ne "V26_J3" })
python -B run_v26_rocm.py --mib 64 --seed 4829 --arms @Screen --paired --out runs/w10_screen
python -B run_v26_rocm.py --mib 256 --seed 4829 --arms @Scale --paired --benchmarks --save-ckpts --out runs/w10_scale
python -B run_v27_rocm.py --mib 64 --seed 4829 --steps 25 --arms @Smoke --out runs/w11_smoke
python -B run_v27_rocm.py --mib 256 --seed 4829 --arms @Final --benchmarks --save-ckpts --import-base-from "$Archive/wave10_256m_12arms_results.json" --out runs/w11_final
```

The historical archives omit the exact runner build, tokenizers version and checkpoint hashes. Only checksum-pinned legacy Wave 10 exports may enter through the import route. A future result records the runner version, arguments, source and engine digests, build ID and package versions. Hardware replication still requires an independently authorized data export and a live qualification run.

## Benchmarks & Wave 10–11 Design Documentation

### Raw Audit & Tournament Artifacts ([`../benchmarks/kora_v27_wave10_11/`](../benchmarks/kora_v27_wave10_11/))
- [`audit_rocm_pass3.json`](../benchmarks/kora_v27_wave10_11/audit_rocm_pass3.json) — RX 7900 XTX ROCm Pass 3 qualification, strict bit-exactness, 200-step held-out quality, 5-seed stability, and kernel-timing telemetry.
- [`audit_v27_cpu.json`](../benchmarks/kora_v27_wave10_11/audit_v27_cpu.json) — `24/24` pure-CPU Stage-0 verification report.
- [`wave10_64m_20arms_results.json`](../benchmarks/kora_v27_wave10_11/wave10_64m_20arms_results.json) — Wave 10 (`Kora v2.6`) `64 MiB` (`16.58M` tokens) 20-arm screen.
- [`wave10_256m_12arms_results.json`](../benchmarks/kora_v27_wave10_11/wave10_256m_12arms_results.json) — Wave 10 (`Kora v2.6`) `256 MiB` (`65.83M` tokens) 12-arm scale-flip validation (`V26_J3` wins at `0.98640`).
- [`wave11_smoke_19arms.json`](../benchmarks/kora_v27_wave10_11/wave11_smoke_19arms.json) — Wave 11 (`Kora v2.7`) 19-arm 25-step ROCm Pass 3 smoke qualification (`52.9K–71.9K tok/s`).
- [`wave11_256m_17arms_results.json`](../benchmarks/kora_v27_wave10_11/wave11_256m_17arms_results.json) — Wave 11 (`Kora v2.7`) full 17-arm `256 MiB` tournament with paired bootstraps, erosion telemetry, and downstream benchmarks.

### Design & Checkpoint Autopsy Notes ([`../docs/`](../docs/))
- [`kora_v26_dynamics_ideas.md`](../docs/kora_v26_dynamics_ideas.md) — Wave 10 optimization & schedule challengers (`J1–J5`).
- [`kora_v26_architecture_ideas.md`](../docs/kora_v26_architecture_ideas.md) — Wave 10 architecture challengers (`P1–P5`).
- [`kora_v26_neon_ideas.md`](../docs/kora_v26_neon_ideas.md) — Wave 10 geometric & memory challengers (`Q1–Q5`).
- [`kora_v27_wave11_hydrogen_ideas.md`](../docs/kora_v27_wave11_hydrogen_ideas.md) — Wave 11 checkpoint autopsy & `D1–D5` optimization dynamics design.
- [`kora_v27_wave11_neon_ideas.md`](../docs/kora_v27_wave11_neon_ideas.md) — Wave 11 live checkpoint forensics & `Z1–Z5` challengers.
- [`kora_v27_wave11_opus_ideas.md`](../docs/kora_v27_wave11_opus_ideas.md) — Wave 11 weight-structure forensic analysis, `W1–W5` challengers, and a proposed `SharedSemBank` replacement test.
