# Kora v2.7 (`Wave 10–11` Package & ROCm Pass 3 Suite)

**Kora v2.7** is a strictly zero-inference-cost training dynamics upgrade built directly on top of the **Kora v2.5** architecture (`+0` stored parameters, `+0` active parameters, `+0` FLOPs/token, `+0` KV-cache bytes). Trained locally on a single AMD Radeon RX 7900 XTX (`gfx1100`, ROCm Pass 3) over the immutable `256 MiB` (`65.83M` tokens, `seed 4829`) benchmark cache, **Kora v2.7** (`V27_J3_D1_D2_D3_D4`) reaches **`0.97862 Mix BPB`**:

- **`-0.00778 Mix BPB`** vs. Wave 10's `V26_J3` (`0.98640`, `p = 1.000`, `95% CI [-0.00881, -0.00677]`, **5/5 domains**)
- **`-0.01184 Mix BPB`** vs. Wave 10's `V25_Base` anchor (`0.99046`)
- **`1.1592 MBPP BPB`** (`-0.0498` vs. `V26_J3`; `-0.0523` vs. `V25_Base`) and **`0.8233 HumanEval BPB`** (`-0.0217` vs. `V26_J3`)
- **`66,308 tok/s`** steady training throughput at `5.04 GiB` peak reserved VRAM (faster than `V26_J3`'s `65,374 tok/s`)

Full empirical logs, negative results, checkpoint autopsies, and paired bootstrap tables live in [`../docs/RESEARCH_LOG.md`](../docs/RESEARCH_LOG.md).

---

## Package File Map

### Wave 10 (`Kora v2.6`) Harness
- [`v26_arms.py`](v26_arms.py) — Wave 10 model/schedule arm registry (`V25_Base`, `J1–J5`, `P1–P5`, `Q1–Q5`, and stacked combinations).
- [`v26_optim.py`](v26_optim.py) — Wave 10 hybrid optimizer (`V26HybridOptimizer`), `J1` wake taper, `J2` full cooldown anneal, `J3` tail polish + `GatedCPUSWA`, and `J4` subtable sparse engram update.
- [`check_v26_cpu.py`](check_v26_cpu.py) — Pure-CPU Stage-0 verification harness for Wave 10 arms (`0% GPU`).
- [`run_v26_rocm.py`](run_v26_rocm.py) — Local RX 7900 XTX (`gfx1100`, ROCm Pass 3) Wave 10 arena runner, paired bootstrap evaluator, and downstream benchmark harness.

### Wave 11 (`Kora v2.7`) Harness
- [`v27_arms.py`](v27_arms.py) — Wave 11 challenger & dynamics registry (`Z1–Z5`, `W1–W5`, `D1–D5`, `D_Stack`, `Kora v2.7` / `V27_J3_D1_D2_D3_D4`, and causal ablations such as `W1_SemRecycle`).
- [`v27_optim.py`](v27_optim.py) — Strict 1-to-1 parameter-ownership optimizer builder (`build_v27_optimizer`) implementing `D1–D5` and guaranteeing zero Wave 11 parameters enter `H5`'s `8x` control bucket.
- [`check_v27_cpu.py`](check_v27_cpu.py) — Pure-CPU Stage-0 verification harness (`24/24 PASS`, `0% GPU`): verifies exact `dS=0 / dA=0 / dFL=0 / dKV=0` invariance, `24/24` chunked decode parity, `0` future/cross-BOS leakage, NorMuon `r % 32 == 0` alignment, and live 2-step gradients across all new tensors.
- [`run_v27_rocm.py`](run_v27_rocm.py) — Local RX 7900 XTX (`gfx1100`, ROCm Pass 3) Wave 11 arena runner with generalized `V27MuonPlan` (`ld % 32 == 0`), WDDM TDR phase barriers, erosion telemetry (`40→70%` vs `70→100%`), `5,000`-draw paired bootstrap, and 6 downstream benchmarks (`ARC`, `HellaSwag`, `PIQA`, `LAMBADA`, `HumanEval`, `MBPP`).

### Local Training Engine (`rocm_pass3/`)
- [`rocm_pass3/README_ROCM_PASS3.md`](rocm_pass3/README_ROCM_PASS3.md) — Documentation and audit summary for the 25 new HIP kernels (6 WMMA + 19 vector/dispatch), reaching `68,068 tok/s` on `F0` (`+28.61%`) and `67,129 tok/s` on `Kora v2.5 Champion` (`+33.32%`), cutting reserved VRAM from `6.43 GiB` to `5.04 GiB`, and maintaining `0` TDR resets.

---

## Architecture Budget Invariance

Both research-arena and production topologies are strictly unchanged at inference time (`D1–D4` modify only optimization, LR/taper schedules, gradient clipping, and tail SWA):

| Scale | Context | Stored Params | Active Params / Tok | Inference Delta (`D1–D4`) |
| :--- | :--- | :--- | :--- | :--- |
| **Research Arena (`12L × d=512`, `GQA 8/4`, `V=16,384`)** | `1,024` | `103,823,888` (`103.8M`) | `56,637,968` (`56.6M`) | `+0` params, `+0` FLOPs (`T=16`: `2,902,951,968`), `+0` KV |
| **Production Target (`14L × d=768`, `GQA 12/4`, `V=32,768`)** | `4,096` (`50/30/20` `1K→2K→4K` WSD) | `510.4M` | `160.1M` | `+0` params, `+0` FLOPs, `+0` KV (`~45B–47B` tokens @ `1,000 CU`) |

---

## The Four Promoted `Kora v2.7` Upgrades (`D1–D4`)

| Upgrade | Target Mechanism | Mathematical Formulation (`v27_optim.py`) | `510M-A160M` (`45B` WSD) Transfer Rule |
| :--- | :--- | :--- | :--- |
| **`D1`** `SoftCenterVocabSinkhorn` | `tied_vocab` (`BalancedNesterov`) on `E[:V]` only (`static_engram` untouched) | Given vocabulary gradient $G = \nabla_{E[:V]}\mathcal{L}$ with row norms $r_v = \lVert G_{v,:}\rVert_2$, mean $\bar{r}$, and $\tau = k_{\text{snr}}\bar{r}$ (`snr_k = 0.25`): shrink rows $G_{v,:} \leftarrow \frac{r_v}{r_v + \tau} G_{v,:}$ before `balance_direction`. Post-step, cancel exact drift $\Delta\mu = \mu_{\text{post}} - \mu_{\text{pre}}$ and relax residual mean: $W_v \leftarrow W_v - \Delta\mu - \lambda_\mu \eta_{\text{eff}}(\mu_{\text{post}} - \Delta\mu)$ (`mean_relax = 0.10`). | Apply identically on `vocab_rows = V = 32,768` (`snr_k = 0.25`, `mean_relax = 0.10`). Independent of batch size ($12\text{K}$ vs $131\text{K}$ tok/step) because $\tau$ scales with $\bar{r}$. |
| **`D2`** `BoundedControlTaper` | `H5` `control`, `control_vec`, `canon`, depth & `SharedSemBank` logits | Splits `.gate.weight`, `.gate_ctx.weight`, `.query` (`numel >= 64`) into `control_vec` (`mult = 4.0`, `wd = 0.015`). Across `[start_tokens, wake_tokens]` where `wake_tokens = min(4e9, 0.70 * steps * tokens_per_step)` and `start_tokens = 0.15 * wake_tokens`, cosine-tapers `canon` `10.0→2.5` and `control` / `control_vec` (`8.0` / `4.0`) `→1.5`. Applies soft priors $\Delta\ell_{\text{id}} = -0.004\,\eta_{\text{ctrl}}\max(\ell_{\text{id}} - 2.5, 0)$ and $\ell_{\text{sem}} \leftarrow \ell_{\text{sem}}(1 - 0.01\,\eta_{\text{ctrl}})$. | **Token-horizon bounded:** `wake_tokens` caps at `4.0B` tokens (`start = 0.6B` tokens, completing by `~8.9%` of the `45B`-token run), then holds bounded `1.5x` / `2.5x` multipliers cleanly through WSD plateau & decay. |
| **`D3`** `MonotonicPolishSWA` | LR schedule tail (`p > 0.85`) + `HorizonCappedTriangularCPUSWA` | Cosine schedule `0.55 + 0.45 cos(...)` through `p = 0.85`; for `p > 0.85`, multiplies monotonically by $1 - (1 - 0.020/0.10)\cdot\frac{1}{2}(1 - \cos(\pi u^{1.8}))$ (`u = (p - 0.85)/0.15`, `power = 1.8`, `eta_end = 0.020`) — removing `J3`'s `87.5%` upward LR kink. Records `<= 16` CPU state snapshots over `W = max(16, min(128, round(0.015 * steps)))` and selects best of `raw`, `tri_linear` ($w_k \propto k$), `tri_quad` ($w_k \propto k^2$) on probe validation. | Map `p > 0.85` polish directly onto the `15%–20%` WSD final decay tail down to `0.020` relative floor (`eta_end`); keep CPU SWA window strictly capped at `W <= 128` steps (`max_snaps = 16`) so `45B` weights never average stale plateau checkpoints. |
| **`D4`** `DisjointDeviceZClip` | Route (`0.55`) vs. Trunk (`0.85`) gradient norms | Two device-resident winsorized ZClip estimators (`alpha = 0.97`, `z_thresh = 2.5`, active `step >= 20`, zero `.item()` syncs): clips routing/control groups (`matrix, control, control_vec, canon, bridge, w11_wd01`) at `max_clip = 0.55` and trunk groups (`muon, nodecay, values, keys, tied_vocab, static_engram`) at `max_clip = 0.85`. | Enable identically on Blackwell/ROCm (`0` host syncs, graph-safe). At `131K` tok/step (`4K` context), `route = 0.55` vs `trunk = 0.85` isolates router/gate spikes from dense trunk gradients without distorting Muon updates. |

*(Candidate `D5_SubspaceBalance` was evaluated and killed after regressing Mix BPB `+0.00473` solo and `+0.00111` inside the stack. Caveats: Wave 11 results currently reflect a single seed (`4829`) and `Kora v2.7` fails the strict `0.0005` late-erosion gate (`er = +0.00438`, after `D4` cuts erosion by `−46%` from `+0.00815`), warranting multi-seed and longer-horizon WSD validation.)*

---

## Reproducing Audits & Runs

### 1. Pure-CPU Stage-0 Verification (`0% GPU`, 2 CPU threads)

From inside `kora_v27/`:

```bash
python -B check_v27_cpu.py
```

Audits all `24` Wave 11 arms (`V25_Base`, `V26_J3`, `Z1–Z5`, `W1–W5`, `D1–D5`, and stacks) on parameter counts, `FlopCounterMode` FLOPs, KV bytes, future/cross-BOS leakage, `24/24` chunked decode parity, NorMuon `r % 32 == 0` checks, and 2-step gradient flow (`24/24 PASS`, results archived in [`../benchmarks/kora_v27_wave10_11/audit_v27_cpu.json`](../benchmarks/kora_v27_wave10_11/audit_v27_cpu.json)).

### 2. Local RX 7900 XTX (`gfx1100`, ROCm Pass 3) Smoke & Arena Runs

```bash
# Quick 25-step throughput/VRAM smoke verification on 64 MiB cache
python -B run_v27_rocm.py --mib 64 --steps 25 --arms V26_J3 CUSTOM:j3+d1+d2+d3+d4 --out runs/v27_smoke

# Full 256 MiB (65.83M tokens, 5,368 steps) run + 6 real downstream benchmarks + paired bootstrap
python -B run_v27_rocm.py --mib 256 --seed 4829 --arms CUSTOM:j3+d1+d2+d3+d4 --benchmarks --out runs/v27_full
```

---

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
- [`kora_v27_wave11_opus_ideas.md`](../docs/kora_v27_wave11_opus_ideas.md) — Wave 11 weight-structure forensic analysis, `W1–W5` challengers, and causal `SharedSemBank` proof plan.
