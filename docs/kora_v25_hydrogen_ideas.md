# Kora v2.5 Zero-Inference-Cost Breakthroughs (`H1–H5`): Optimization, Initialization, Regularization & Objective Design

**Status:** Design & mathematical vetting only. Zero GPU runs, zero code modifications.
**Date:** 2026-12-25
**Frozen Baseline:** `F0_KoraV2_Freeze` (`E4_MoE_NoMTP`)
**Hardware / Compute Spent:** 0 GPU-seconds, 0 CU.
**Hard Inference Constraint:** **+0 active/stored inference parameters, +0 inference FLOPs, +0 KV-cache bytes, 0 changes to `kora-rs` / `KORA2` runtime.**

---

## 0. Executive Summary & Orthogonality to `G1–G5`

In Wave 8 (`256 MiB`, `65.83M` tokens), upgrading the optimizer alone (`T0_D2_Control` vs `T0_VanillaTransformer`) delivered **`−0.05456 Mix BPB`** (**49.4%** of the total `−0.11048 BPB` gain over standard Transformer, 95% CI `[−0.05655, −0.05259]`) with zero inference cost. Yet direct inspection of `v11_optim.py`, `v11_models.py`, `v11_core.py`, `v11_semantic.py`, `pilot_v11_kora_v3_moe_freeze.py`, the Step 15 optimizer audit (`audit.json`), the local 256 MiB telemetry (`summary.json`), and the CPU weight probe (`kora_v25_challengers_design.md`, Section 2) reveals five severe, unaddressed training-dynamics inefficiencies inside `F0`:

1. **Ghost-row explosion & missing CWD in `BalancedNesterov` (`H1`):** `Static` Engram rows keep stepping at full `lr * gamma` for up to ~135 zero-gradient steps after a single hit (`29,136` updated vs `8,813` nonzero gradients at step 12 -> `2.69×` drift), while `tied_vocab` (`emb.weight`) drifts to `1.44×` steady-state AdamW RMS with `weight_decay = 0.0`.
2. **80.25% of `adamw["matrix"]` is excluded from `NorMuon + CWD` (`H2`):** Eleven 2D tri-memory and pointer projections (`1,015,808` params: `memory.out`, `semantic.*.query`, `semantic.*.out`, `pointer.{q,k,v}`) are trapped at `lr = 4e-4` AdamW (`50×` slower than trunk `NorMuon`) solely because the `HIDDEN` regex only matches `layers.\d+`.
3. **Training-time regularizers & auxiliary anchor never anneal (`H3`):** `Static.dropout = 0.15` (which drops 15% of sequences' `L1+L10` Engram injection without `1/(1-p)` rescaling), `pointer_dropout = 0.10`, and `base_anchor = 0.08` (`13×` gradient distortion on copied tokens) remain at 100% strength through the final optimization step.
4. **Constant-norm optimizers hit a `10%` (`5%` WSD) terminal LR floor (`H4`):** Because `polar5` and `balance_direction` normalize every update to unit spectral/row scale regardless of gradient norm, ending cosine decay at `0.10 * peak` (`0.05` in WSD) forces full-amplitude noisy oscillations at the basin floor (observed directly as a `+0.00191` probe BPB regression in the final 8 steps of `F0`).
5. **Control-plane starvation (`H5`):** Low-dimensional gating and routing parameters (`DepthRoute` `query`/`identity_logit`/`value_logits`, `Semantic` `gate`/`log_tau`/`out` init, `CopyDoc` `gate`) suffer `17×–136×` initial attenuation and `wd = 0.03` decay on 1-row sigmoid gates, freezing `L10–L11` `DepthRoute` (`w_null = 0.995`) and killing `L3` `SemBank` (`gate = 0.0052`).

Every `H1–H5` proposal is **100% orthogonal** to the architectural challengers `G1–G5` and `C1_CanonFast` (which modifies only `canon.*.weight`), requires **zero** HIP kernel edits in `rocm_ops.hip`, keeps Pass 2 RX 7900 XTX wall-clock within `±0.1%`, and scales monotonically or *strengthens* from `64 MiB → 256 MiB → 510M-A160M 23.5B–26B` WSD pretraining.

---

## 1. Ranked Summary Table (`H1–H5`)

All `ΔMix` estimates are conservative design priors relative to `F0_KoraV2_Freeze` (`1.16410` @ `64 MiB`, `0.99609` @ `256 MiB`), negative is better. Pass 2 RX 7900 XTX baseline is `52,477 tok/s` (`234.16 ms/step`, `31.09 ms` optimizer); G4 Blackwell `510M-A160M` `Global 4K + No-MTP` baseline is `109,887 tok/s` (`1,192.8 ms/step`, `100.3 ms` optimizer).

| Rank & ID | Mechanism | Prior ΔMix @ `64 MiB` | Prior ΔMix @ `256 MiB` | Train Wall Overhead (Pass 2 / G4) | Extra Train VRAM (`64M` / `510M`) | `23.5B` WSD Transfer Verdict |
|---|---|---:|---:|---|---|---|
| **`H1_CleanSinkhorn`** | Active-gradient masking (`g_norm` gated) + `beta=0.90` + steady-state `gamma_vocab=0.75` + `CWD(0.03)` in `BalancedNesterov` | `−0.0020 … −0.0060` | `−0.0030 … −0.0080` | `~0.0%` (`+0.05 ms` / `+0.1 ms`) | `0 B` / `0 B` | **STRENGTHENS** (`262K` Engram is `4×` sparser; `180K` steps magnify `emb` norm drift) |
| **`H2_TriMemNorMuon`** | Move all 11 tri-memory & pointer 2D projections (`memory.out`, head-wise `semantic.*.query`, `semantic.*.out`, `pointer.{q,k,v}`) into `NorMuon + CWD` | `−0.0015 … −0.0045` | `−0.0020 … −0.0060` | `~0.0%` (`+0.29%` polar FLOPs, `< 0.1 ms`) | `−3.9 MiB` / `−14 MiB` (saves Adam `v`) | **STRENGTHENS** (fixes `50×` LR starvation of `SemBank`/`Engram`/`CopyDoc` at `d=768`) |
| **`H3_RegAnneal`** | Smooth cooldown annealing (final 20% arena / WSD decay stage): `Static.dropout 0.15→0`, `pointer_dropout 0.10→0`, `base_anchor 0.08→0.01` | `−0.0015 … −0.0040` | `−0.0020 … −0.0045` | `~0.0%` (`0` FLOPs, `0` recompiles via 0-D buffers) | `0 B` / `0 B` | **EXACT MATCH** (aligns directly with WSD `stage=='B'` annealing; removes `15%` Engram & `10%` CopyDoc eval gap) |
| **`H4_ZeroFloorTailEMA`** | Terminal cosine/WSD floor `0.10 → 0.005` + FP32 `TailEMA` over final 15% cooldown window | `−0.0015 … −0.0035` | `−0.0020 … −0.0045` | `< 0.05%` (`~0.1 ms` amortized / `+0.2 ms`) | `+0.39 GiB` (or `0` CPU offload) / `+1.87 GiB` (`96 GiB` has `41 GiB` free) | **STRENGTHENS** (suppresses constant-norm Muon/Sinkhorn noise over `~20K` WSD decay steps) |
| **`H5_ControlWake`** | `DepthRoute` init (`identity_logit 3.5→2.2`, `value_logits -2.0→-1.5`) + `Semantic.out` init (`0.02/sqrt(2L)`) & `gate.bias -1.0→-0.3` + `control` group (`mult=8, wd=0`) | `−0.0008 … −0.0025` | `−0.0010 … −0.0030` | `0.00%` | `0 B` / `0 B` | **HIGH** (prevents irreversible step-1000 `sigmoid` gate death on `L3 SemBank` & `L10-11 DepthRoute`) |
| **`H_Stack` (`H1–H5`)** | Full zero-inference-cost optimization stack | **`−0.006 … −0.016`** | **`−0.008 … −0.020`** | **`< 0.1%` net** | **`+0.39 GiB` / `+1.85 GiB`** | **ALL-GREEN** (compatible with both `F0` and `G1–G5`) |

---

## 2. Detailed Vetting of `H1–H5`

### 2.1 `H1_CleanSinkhorn` — Active-Row & Cautious Sinkhorn (`BalancedNesterov` Drift Fix)

#### Code Evidence & Mathematical Diagnosis
In `v11_optim.py`, `BalancedNesterov` (`gamma = 0.98`, `momentum = 0.95`, `BALANCE_K = 11`, `BALANCE_TAU = 1e-3`, `weight_decay = 0.0`) owns `tied_vocab` (`emb.weight`, `mult = 1.0`) and `static_engram` (`memory.tables`, `mult = 5.0`). Step 15 calibrated `SINK_GAMMA = 0.98` exclusively at **step 1** against `AdamW(lr=mult*4e-4, betas=(0.9, 0.95), eps=1e-8)`, where AdamW bias correction forces step-1 active RMS to `1.00 * lr`.

By step 12 in the Step 15 packed-trajectory audit (`audit.json`), **two distinct mathematical failures** emerged:

1. **Ghost-Row Explosion in `static_engram` (`1.01× → 2.69×`, heading toward `~10×`):**
   Look at the measured active-gradient vs updated-row counts in `audit.json`:
   - Step 1 (`bigram`): `7,400` nonzero gradient rows, `7,400` updated rows (`ratio = 1.009×`).
   - Step 12 (`bigram`): `8,813` nonzero gradient rows, **`29,136` updated rows** (`3.31×` updated/grad rows, RMS drift ratio = `2.691×`); `trigram`: `8,857` nonzero gradient rows, **`29,499` updated rows** (RMS drift ratio = `2.695×`).

   Why? Under `m_t = 0.95 m_{t-1} + 0.05 g_t`, a sparse hash bucket hit once at step `t_0` and unvisited thereafter (`g_t[r] = 0`) retains `||lookahead_t[r]||_2 = 0.95^{t - t_0} ||lookahead_{t_0}[r]||_2`. Because `balance_direction` only masks rows with `rho <= 1e-3 * rho.mean()`, a single hit stays unmasked for:
   $$k_{\max} \approx \frac{\ln(1 / \tau)}{\ln(1 / \beta)} = \frac{\ln(1000)}{\ln(1 / 0.95)} \approx 134.7 \text{ steps.}$$
   Because `balance_direction` divides every unmasked row by its own `L_2` norm and scales by `sqrt(d)`, it erases the `0.95^k` decay factor and pushes every unvisited ghost row by a **full `lr * gamma = 1.96e-3` RMS step** for up to ~135 consecutive steps!
   - In standard SGD+momentum, total displacement per single hit sums to `1.0 * lr * g_0`.
   - In `AdamW(0.9, 0.95)`, a single sparse hit decays as `(0.9 / sqrt(0.95))^k = 0.9234^k` with initial factor `0.1 / sqrt(0.05) = 0.447`, giving total effective displacement `~5.8` steps.
   - In current `BalancedNesterov`, a single noisy rare-ngram hit receives **`~135` full-size steps** (`~23×` AdamW), whereas a frequent n-gram hit every step receives `1` step per hit (`1/freq` inversion!). Worse, odd Sinkhorn steps (`dim=0`) normalize columns over 70%–95% stale ghost rows, distorting column conditioning for the live rows.

2. **Steady-State RMS Overshoot (`1.44×`) & Zero Weight Decay on `tied_vocab` (`emb.weight`):**
   - At steady state (`t >= 12`), AdamW's second moment `v_t` warms up (`beta2 = 0.95`), reducing AdamW's real-gradient update RMS on `emb.weight` to `~0.68 * lr` (`2.714e-5` vs `4e-5` at step 12), while `BalancedNesterov` keeps `tied_vocab` at `0.98 * lr` (`3.920e-5`, **`1.444×`**, peaking at `1.592×` at step 7).
   - Moreover, `emb.weight` receives `-p_v h` softmax gradients on all `V` rows every step; rare tokens absent from the batch have tiny `||g[v]|| ≈ 1e-4` while still coasting at `0.98 * lr` on stale `0.95^k` momentum, and `weight_decay = 0.0` leaves `~16%` of active `510M` parameters (`25.2M` params in `32768×768`) completely unregularized against embedding norm growth (`z_loss` only weakly fights logit norm scaling via `logsumexp`).

#### Exact Mathematical Formulation & Code Diff Sketch

For parameter matrix $P \in \mathbb{R}^{R \times C}$ with current gradient $G_t$, update momentum with $\beta = 0.90$ (halving stale memory lifetime to match AdamW's $\beta_1 = 0.90$):
$$M_t = \beta M_{t-1} + (1 - \beta) G_t, \qquad L_t = (1 - \beta) G_t + \beta M_t.$$
Compute both row norms $\rho_L = \|L_t\|_{2,\text{row}}$ and $\rho_G = \|G_t\|_{2,\text{row}}$, and apply **active-gradient gating BEFORE Sinkhorn**:
$$\text{active}_r = \bigl(\rho_{L,r} > \tau \bar{\rho}_L\bigr) \;\wedge\; \bigl(\rho_{G,r} > \tau_g \bar{\rho}_G\bigr), \qquad \tau = 10^{-3}, \quad \tau_g = \begin{cases} 0 & \text{if } \text{sparse\_only (strict } \rho_{G,r} > 0\text{),} \\ 10^{-3} & \text{if } \text{tied\_vocab.} \end{cases}$$
*(Equivalently, a single uniform threshold $\tau_g = 10^{-3}$ handles both: on `static_engram`, unhit rows have $\rho_{G,r} = 0 \le 10^{-3}\bar{\rho}_G$ and hit rows have $\rho_{G,r} \gg 10^{-3}\bar{\rho}_G$; on `tied_vocab`, absent rare tokens with tiny $-p_v h$ background gradients are masked out from ghost-coasting while all active/frequent tokens pass!)*

Run the 11-step alternating Sinkhorn normalization on $U^{(0)} = L_t \odot \mathbf{1}_{\text{active}}$, yielding $D_t = \sqrt{C}\, U^{(11)}$ (where active rows have unit RMS and masked rows have exact zero). Finally, apply **Cautious Weight Decay (`wd = 0.03`)** masked strictly to active coordinates aligned with $D_t$ (so unvisited rows suffer zero shrinkage!), using steady-state calibrated $\gamma_{\text{vocab}} = 0.75$ and $\gamma_{\text{engram}} = 0.98$:
$$P_{t+1} = P_t - \eta_t \gamma \Bigl(D_t + \lambda_{\text{wd}}\, P_t \odot \mathbf{1}[P_t \odot D_t > 0]\Bigr).$$

```python
# In v11_optim.py (BalancedNesterov & balance_direction)
def balance_direction(lookahead, grad_norm, *, steps=BALANCE_K, tau_g=1e-3):
    rho = torch.linalg.vector_norm(lookahead, dim=1, keepdim=True)
    active = (rho > BALANCE_TAU * rho.mean()) & (grad_norm > tau_g * grad_norm.mean())
    u = lookahead.masked_fill(~active, 0.0)
    for i in range(steps):
        length = torch.linalg.vector_norm(u, dim=1 - i % 2, keepdim=True)
        u = u / (length + BALANCE_EPS)
    return u * math.sqrt(u.size(1))

# Inside BalancedNesterov.step():
g = p.grad.float()
g_norm = torch.linalg.vector_norm(g, dim=1, keepdim=True)
momentum = state["momentum_buffer"].lerp_(g, 1.0 - beta)   # beta = 0.90
lookahead = torch.lerp(g, momentum, beta)
direction = balance_direction(lookahead, g_norm)
wd = group["weight_decay"]  # 0.03 cautious decay
if wd:
    source = cautious_source(p.data.float(), direction)
    p.add_(source, alpha=-(group["lr"] * group["gamma"] * wd))
p.add_(direction, alpha=-(group["lr"] * group["gamma"]))
```
*(Implementation note: `BalancedNesterov.__init__` and `sink_groups` relax the `weight_decay == 0.0` assertion for cautious decay; `group["gamma"] = 0.75` for `tied_vocab` and `0.98` for `static_engram`.)*

#### Overhead, `23.5B` Transferability & Verification Diagnostic
- **Training overhead:** `~0%`. `BalancedNesterov.step()` runs over only 3 tensors (`16.78M` params in arena, `~50M` in prod) in `< 0.5 ms`; computing `g_norm` and `cautious_source` adds `~0.05 ms` (`+0.02%` step time) and **0 bytes** of extra optimizer state.
- **`64M → 256M → 510M 23.5B` transferability:** Strictly improves with scale. At `510M-A160M`, the bigram table expands `4×` (`65K → 262K` rows), making ghost-row pollution worse under `F0`, while `emb.weight` (`32K×768`) runs for `~180,000` steps where `CWD` prevents embedding norm drift (matching `C5_NorMuon_CWD`'s `−0.00271 → −0.00991` horizon scaling).
- **Key diagnostic metrics:** (1) `updated_rows / nonzero_grad_rows` ratio per step in `static_engram` (should drop from `3.31×` at step 12 and `~8×` steady state to `1.00×`); (2) steady-state `balanced_rms / adamw_rms` ratio on `tied_vocab` (should settle near `1.00×–1.10×` instead of `1.44×–1.59×`); (3) `||emb.weight||_F` stability across steps.

---

### 2.2 `H2_TriMemNorMuon` — Unified `NorMuon + CWD` for All 11 Tri-Memory & Pointer 2D Projections

#### Code Evidence & Mathematical Diagnosis
In `v11_optim.py`:
```python
HIDDEN = re.compile(r"layers\.\d+\.(q|kv|out|up|down)\.weight")
```
Because `HIDDEN` only matches trunk `Block` projections, **every 2D projection matrix in the Tri-Memory stack** (`1,015,808` params = **80.25% of all `adamw["matrix"]` params** in `audit_v25_stage0_cpu.json`) is left in `AdamW` at `lr = 4e-4` (`50×–100×` lower than `NorMuon`):

| Parameter(s) | Shape | Count | Logical `NorMuon` Split | `muon_mult` (`lr`) | Why Currently Starved / Unconditioned |
|---|---|---:|---|---:|---|
| `memory.out.{0,1}.weight` | `[512, 128]` | `131,072` | `(1, 512, 128)` | `100.0` (`0.040`) | `Engram` `tables` run at `5×` (`2e-3`), while `memory.out` runs at `4e-4`; `L10` relative `h` change reached only `1.4%` |
| `semantic.{3,6,9}.query.weight` | `[256, 512]` | `393,216` | `(8, 32, 512)` | `50.0` (`0.020`) | 8 independent sub-keys (`2 * sem_heads`) normalized by `F.normalize` downstream (`v11_semantic.py`), identical geometry to `q.weight` `(8, 64, 512)` |
| `semantic.{3,6,9}.out.weight` | `[512, 256]` | `393,216` | `(1, 512, 256)` | `70.71` (`0.0283`) | Init `std = 0.02/sqrt(72) = 0.00236`; starved at `4e-4` while `L3` trunk `NorMuon` rushes ahead at `0.02`, causing `L3` gate collapse (`0.0052`) |
| `pointer.{q,k,v}.weight` | `[64, 512]` | `98,304` | `(1, 64, 512)` | `50.0` (`0.020`) | `q, k` feed `RMSNorm(64)` (`qn`, `kn`) before dot-product (`v11_core.py`), identical to attention `q, k` heads |

Just as `D2_DS41_Optim` split `q.weight` into `(8, 64, 512)` and `kv.weight` into `(4, 64, 512) + (1, 256, 512)`, splitting `semantic.*.query.weight` into **`(2 * c.sem_heads, c.sem_key, c.d)` = `(8, 32, 512)`** orthogonalizes each `32`-dim product-key subspace independently so high-frequency semantic keys cannot collapse the row space of other heads before `F.normalize`.

Crucially, check **Pass 2 ROCm `_MuonPlan` (`rocm_fast.py`) and `rocm_ops.hip` hardware compatibility**:
- `_MuonPlan.__init__` requires `r % 32 == 0` and `rows * cols % 4 == 0` (`r = min(rows, cols)`).
- The four shapes have `r ∈ {32, 64, 128, 256}` — **all exact multiples of 32**, with `ld = 512` (`512 % 32 == 0`)!
- `semantic.*.out.weight` (`[512, 256]`) merges directly into the existing `[12, 256, 512]` V-head batch; `pointer.{q,k,v}.weight` (`[64, 512]`) merges directly into the existing `[144, 64, 512]` Q/K-head batch; only `memory.out` (`2 × [512, 128]`) and `semantic.*.query` (`24 × [32, 512]`) form two tiny new batches.
- Extra `polar5` work per update: `0.38 + 0.26 + 2.52 + 0.13 = 3.29 GFLOPs` out of `1,125.29 GFLOPs` (`+0.29%` polar FLOPs: `2.52 GFLOPs` joins the existing `(256,512)` V-head batch, `0.13 GFLOPs` joins the `(64,512)` Q/K-head batch, and only `0.64 GFLOPs` adds new `(128,512)` and `(32,512)` batches).

#### Exact Code Diff Sketch

```python
# In v11_optim.py:
HIDDEN = re.compile(
    r"(?:layers\.\d+\.(?:q|kv|out|up|down)|memory\.out\.\d+|semantic\.\d+\.(?:query|out)|pointer\.[qkv])\.weight"
)

def logical_shapes(m, name, p):
    if STACKED.fullmatch(name):
        return [tuple(p.shape)]
    if m.balanced:
        if name.endswith(".q.weight") and name.startswith("layers."):
            return [(m.c.heads, m.c.head, m.c.d)]
        if name.endswith(".kv.weight"):
            return [(m.c.kv, m.c.head, m.c.d), (1, m.c.kv * m.c.head, m.c.d)]
        if name.startswith("semantic.") and name.endswith(".query.weight"):
            return [(2 * m.c.sem_heads, m.c.sem_key, m.c.d)]
    return [(1, *p.shape)]
```
*(In `partition()`, `shape[-2:]` already supplies the logical slice dimensions `(rows, cols)` when computing `mult` — e.g. `semantic.query` `(8, 32, 512)` gives `50.0`, identical to `(256, 512)`, since `2 * c.sem_heads * c.sem_key = 8 * 32 = 256`.)*

#### Overhead, `23.5B` Transferability & Verification Diagnostic
- **Training overhead:** `< 0.05%` wall-clock (`~0.1 ms` out of `234 ms`, zero HIP kernel edits), while **saving `~3.9 MiB` optimizer VRAM** in arena (`~14 MiB` at `510M`) by dropping AdamW `exp_avg_sq` on 1.02M params (minus `0.02 MiB` `row_ema`).
- **`64M → 256M → 510M 23.5B` transferability:** At `510M-A160M` (`d=768`, `sem_key=32`, `sem_value=64/128`, `mem=64`, `pointer=64`), all four matrix shapes remain `32`-aligned and identical in relative scale. Directly cures the `50×` learning-speed gap between trunk and tri-memory at any horizon.
- **Key diagnostic metrics:** (1) `SemBank` gate means at L3, L6, L9 (L3/L6 should stay alive and specialize instead of dying to `0.0052`); (2) `Engram` L10 relative `h` change (`> 1.4%`); (3) `CopyDoc` `target_mass` and `Code` / `Repeat-Rare` BPB.

---

### 2.3 `H3_RegAnneal` — Cooldown Annealing of `Static.dropout`, `pointer_dropout`, and `base_anchor`

#### Code Evidence & Mathematical Diagnosis
In `v11_models.py` and `v11_core.py`, three training-only regularizers stay locked at 100% intensity until the very last optimizer step:
1. **`Static.dropout = 0.15` (`v11_core.py`, lines 270–272):**
   ```python
   mem = mem * (draw >= self.c.dropout)   # NO 1 / (1 - dropout) inverted scaling!
   ```
   On **15% of every training batch**, both `L1` and `L10` Engram injections (`9.8%` of `L1` hidden-state RMS in the CPU probe!) are zeroed out right through step `N`. This forces downstream layers (`L1..L11`) to hedge against missing Engram and injects massive gradient variance on 15% of sequences during final LR cooldown, even though `dropout = 0.0` at evaluation.
2. **`CopyDoc.dropout = 0.10` (`v11_core.py`, lines 546–548):**
   On **10% of tokens**, `CopyDoc` is forcibly masked (`present = False`, `lam = 0`) right through step `N`, creating a systematic `90%` vs `100%` train-eval availability mismatch for `CopyDoc.gate`, `ConfidenceGuard`, and `self.final`.
3. **`Model.anchor = 0.08` (`v11_models.py`, line 387):**
   The training objective is $\mathcal{L} = \mathcal{L}_{\text{mix}} + 0.08\,\mathcal{L}_{\text{base}}$. On a copyable token where `CopyDoc` already assigns $p_{\text{copy}}(y) = 0.90$, $\lambda = 0.90$, and $p_{\text{base}}(y) = 0.05$, the mixture gradient weight on the base head is:
   $$w_{\text{mix}} = \frac{(1 - \lambda)\, p_{\text{base}}(y)}{p_{\text{mix}}(y)} \approx \frac{0.10 \times 0.05}{0.815} \approx 0.0061.$$
   Yet `anchor = 0.08` adds **$13\times$ more gradient weight** to forcing `base_nll` down on already-copied tokens than `mix_nll` places on them! Keeping `anchor = 0.08` until step `N` pulls the shared final hidden state $h_{\text{final}}$ away from the optimal `Mix NLL` solution. (Notably, `kora_train.py` already had `--anneal-base-anchor` stubbed for WSD phase `'B'`, confirming the design intent, though `v11` never implemented it.)

#### Exact Mathematical Formulation & Code Diff Sketch

Let $p = \text{step} / \text{steps} \in [0, 1]$ (or $\text{tokens} / \text{target}$ in WSD). Define a smooth cosine cooldown ramp $c(p) \in [0, 1]$ over the final $1 - p_{\text{cool}}$ fraction ($p_{\text{cool}} = 0.80$ in arena cosine; $p_{\text{cool}} = 1 - \text{decay} = 0.85$ in WSD):
$$c(p) = \begin{cases} 0, & p \le p_{\text{cool}}, \\ \frac{1}{2}\Bigl(1 - \cos\!\bigl(\pi \tfrac{p - p_{\text{cool}}}{1 - p_{\text{cool}}}\bigr)\Bigr), & p > p_{\text{cool}}. \end{cases}$$
Set:
$$\begin{aligned}
\text{static\_dropout}(p) &= 0.15\,(1 - c(p)) \quad (0.15 \to 0.00), \\
\text{pointer\_dropout}(p) &= 0.10\,(1 - c(p)) \quad (0.10 \to 0.00), \\
\text{base\_anchor}(p) &= 0.08 - 0.07\,c(p) \quad (0.08 \to 0.01).
\end{aligned}$$
Keeping `base_anchor` at `0.01` (rather than `0.00`) preserves a gentle tether on `base` logits for `ConfidenceGuard` (`log_p_max`) and `BayesianCopyGuard` (`B3`) while removing 87.5% of the gradient distortion.

**Critical `torch.compile(fullgraph=True)` Guard:** In `pilot_v11_kora_v3_moe_freeze.py` (Blackwell CUDA), mutating Python float attributes per step triggers Dynamo recompilation every step. Store all three schedules in **0-D FP32 GPU buffers** updated via `.fill_()` outside the compiled graph:

```python
# On Model / Static / CopyDoc initialization:
self.register_buffer("anchor_buf", torch.tensor(c.base_anchor, dtype=torch.float32), persistent=False)
self.memory.register_buffer("drop_buf", torch.tensor(c.dropout, dtype=torch.float32), persistent=False)
self.pointer.register_buffer("drop_buf", torch.tensor(c.pointer_dropout, dtype=torch.float32), persistent=False)

# In Static.forward (v11_core.py):
if self.training and self.c.dropout:
    draw = torch.rand(len(z), 1, 1, device=z.device) if draw is None else draw
    mem = mem * (draw >= self.drop_buf)

# In CopyDoc.forward (v11_core.py):
if self.training and self.dropout:
    draw = torch.rand(gate.shape, device=x.device) if draw is None else draw
    present = present & (draw >= self.drop_buf)

# In Model.objective (v11_models.py):
return main + self.anchor_buf * anchor, info

# Outside step_graph before attempt() (per step):
c = cooldown_ramp((i + 1) / steps, start=0.80)
model.anchor_buf.fill_(0.08 - 0.07 * c)
model.memory.drop_buf.fill_(0.15 * (1.0 - c))
model.pointer.drop_buf.fill_(0.10 * (1.0 - c))
```

#### Overhead, `23.5B` Transferability & Verification Diagnostic
- **Training overhead:** `0.00%`. Zero extra matrix FLOPs, zero extra memory, zero `torch.compile` graph breaks.
- **`64M → 256M → 510M 23.5B` transferability:** Exact match. First 80%–85% of training keeps full regularization (`0.15` Engram dropout, `0.10` pointer dropout, `0.08` anchor), so zero short-horizon overfitting risk; cooldown aligns directly with WSD's `stage == 'B'` annealing window (`2.4B–3.5B` tokens).
- **Key diagnostic metrics:** (1) `probe` `Mix BPB` and `Code` / `Repeat-Rare BPB` divergence between `p = 0.80` and `p = 1.00` vs `F0`; (2) `CopyDoc` mean `lam` and `base_nll` on `val` (confirming `base_nll` does not regress while `Mix NLL` drops); (3) `BayesianCopyGuard` `B3` excess bits (`must stay within ≤ 1.0 bit`).

---

### 2.4 `H4_ZeroFloorTailEMA` — Near-Zero Cooldown Floor (`0.10 → 0.005`) + FP32 Tail Weight Averaging

#### Code Evidence & Mathematical Diagnosis
Look at `schedule_factor` (`pilot_v11_kora_v3_moe_freeze.py`, line 48) and `wsd` (`kora_train.py`, line 40):
- Arena cosine decays only to **`0.10 * peak`** (`0.55 + 0.45 * cos(...)`).
- Production WSD decays only to **`0.05 * peak`** (`0.05 + 0.95 * (1+cos)/2`).
- In `summary.json` (`F0_KoraV2_Freeze`, `256 MiB`), `probe mix_bpb` was `0.99078` at step `5360` and **regressed by `+0.00191 BPB` to `0.99269`** at final step `5368`, while `grad_norm_before_clip` spiked from `0.378` to `0.909 → 2.127` on the smaller tail batches of `PackedSchedule`.

**Why `0.10` / `0.05` floors uniquely penalize `NorMuon` and `BalancedNesterov`:**
In AdamW, as the optimizer approaches a minimum with gradient SNR $\ll 1$, $\mathbb{E}[m_t] / \sqrt{\mathbb{E}[v_t]} \propto \text{SNR}$, naturally damping step sizes. In contrast, **`polar5` forces $\|O\|_2 = 1.0$** and **`balance_direction` forces $\|u\|_{\text{RMS}} = 1.0$** irrespective of gradient magnitude or SNR! Even at the final step (`0.10 * 0.02 = 0.002` in arena; `0.05 * 0.02 = 0.001` in WSD), `NorMuon` and `BalancedNesterov` execute full-radius orthogonalized random-walk perturbations around the optimum — and on any noisy low-token tail batch, they still take a full `0.10 * peak` step!

#### Exact Mathematical Formulation & Code Diff Sketch

Combine two strictly complementary cooldown mechanisms:
1. **Near-Zero Terminal LR (`eta_min = 0.005`):**
   $$\text{schedule\_factor}(t, T) = \min\!\left(1.0, \frac{t}{W}\right)\cdot\Bigl(0.5025 + 0.4975\cos\!\Bigl(\pi \frac{\max(0, t - W)}{\max(1, T - W)}\Bigr)\Bigr)$$
   (In `23.5B` WSD: replace `0.05 + 0.95 * ...` with `0.005 + 0.995 * ...`.) This cuts terminal spectral step noise by `20×` in arena (`10×` in WSD) without changing warmup or mid-training LR trajectory.
2. **FP32 Tail Weight Averaging (`TailEMA`):**
   Activate ONLY for the final 15% of steps ($t \ge 0.85\,T$). Every $K = 8$ steps (so only ~25–100 updates per arena run, or every $K = 32$ steps in 23.5B WSD), update an **FP32** shadow dictionary $\theta_{\text{ema}}$ over trainable parameters:
   $$\theta_{\text{ema}} \leftarrow (1 - \alpha_{\text{ema}})\,\theta_{\text{ema}} + \alpha_{\text{ema}}\,\theta_t, \qquad \alpha_{\text{ema}} = \frac{K}{0.04\,T}.$$
   - At $T = 1350, K = 8$: $\alpha_{\text{ema}} \approx 0.15$ (effective averaging window $\approx 54$ steps).
   - At $T = 5368, K = 8$: $\alpha_{\text{ema}} \approx 0.037$ (effective window $\approx 215$ steps).
   - At $T = 180000, K = 32$: $\alpha_{\text{ema}} \approx 0.0044$ (effective window $\approx 7200$ steps).
   - **Critical FP32 Precision Requirement:** Accumulating EMA in BF16 ($\epsilon \approx 2^{-8} \approx 3.9\times 10^{-3}$) completely loses updates smaller than $0.004\,|\theta|$ during late decay (`lr <= 0.001`). Storing $\theta_{\text{ema}}$ in **FP32** (`0.39 GiB` in arena vs `18 GiB` free on RX 7900 XTX; `1.87 GiB` at `510M` vs `41 GiB` free on G4 Blackwell — or CPU FP32 pinned offload for `0 B` GPU VRAM!) guarantees exact small-step integration.
   - Keep non-parameter integral buffers (`experts.bias`, `experts.ema`, `semantic.*.b1/b2`) at their final state (and freeze `bias`/`b1`/`b2` updates during the final 5% of steps, matching `kora_train.py`'s `freeze_sem_bias_frac = 0.05`).

```python
# In train loop (activated only for step >= int(0.85 * steps)):
if ema_params is None and (i + 1) >= int(0.85 * steps):
    ema_params = [p.detach().float().clone() for p in model.parameters()]
elif ema_params is not None and ((i + 1) % 8 == 0 or i + 1 == steps):
    alpha_ema = min(1.0, 8.0 / max(8.0, 0.04 * steps))
    torch._foreach_lerp_(ema_params, [p.detach().float() for p in model.parameters()], alpha_ema)

# Before final eval / export:
with torch.no_grad():
    for p, avg in zip(model.parameters(), ema_params, strict=True):
        p.copy_(avg.to(p.dtype))
```

#### Overhead, `23.5B` Transferability & Verification Diagnostic
- **Training overhead:** `< 0.02%` wall-clock. `torch._foreach_lerp_` on `103.8M` FP32 tensors moves `1.25 GB` at `960 GB/s` = `~1.3 ms` once every `8` steps (`0.16 ms/step` ONLY during the final `15%` of steps -> **`~0.024 ms/step` amortized = `0.01%`**).
- **`64M → 256M → 510M 23.5B` transferability:** **EXCELLENT.** Both `0.005` cooldown and Polyak/EMA weight averaging over the final decay window are standard large-scale LLM practices (Llama 3, DeepSeek-V3, OLMo 2) that prevent late-step noisy divergence (`PackedSchedule` tail spikes in arena; multi-billion-token WSD polishing at `510M`).
- **Key diagnostic metrics:** (1) `probe` `Mix BPB` at final step (`ema_model` vs raw `model` at step `T`, verifying elimination of late-step regression); (2) MoE `effective_experts` & `max_over_mean` on EMA weights during final validation (confirming `11.999+/12` load balance holds under EMA).

---

### 2.5 `H5_ControlWake` — Control-Plane Init & Optimizer Rescue (`DepthRoute` + `Semantic` Gate + `CopyDoc` Gate)

#### Code Evidence & Mathematical Diagnosis
Opus's CPU probe of trained `256 MiB F0` (`kora_v25_challengers_design.md`, Section 2.4) uncovered systematic stagnation across low-dimensional control planes (strictly distinct from `CanonConv` tested by `C1_CanonFast`):
1. **`DepthRoute` (`v11_core.py`, lines 350–353):**
   - `identity_logit` starts at **`3.5`**, with `null = identity_logit + math.log(k)` (`4.89` at `L10–L11`!), while `query` starts at $\|q\|_2 = 0.1$ (`std = 0.1 / sqrt(512) = 0.00442`).
   - Thus each anchor weight starts at $w_j = \frac{1}{k(1 + e^{3.5})} = \frac{0.0293}{k}$ (**$0.0073$ at `L9–L11`** — a $136\times$ gradient attenuation!).
   - Compounded by `AdamW lr = 4e-4`, trained `F0` finished with `identity_logit = 3.39–3.70` and `L10–L11` null weight at **`0.995`** (`≈ 0%` routed!), while `value_logits.sigmoid()` moved from `-2.0` (`σ = 0.119`) to only `0.11–0.21`.
2. **`SharedSemBank` Reader Gates & Output Scale (`v11_semantic.py`, lines 38–56):**
   - `semantic.*.out.weight` is initialized with `std = 0.02 / sqrt(6 * 12) = 0.00236` (`1.7×` smaller than trunk `Block.out`/`down`, and `22×` smaller than `Static.out`!), while `gate.bias = -1.0` (`σ = 0.269`) reduces the initial residual contribution to `~0.01` (`0.045%` of `h`).
   - Meanwhile, `semantic.*.gate.weight` (`[1, 768]`) sits in `adamw["matrix"]` with **`weight_decay = 0.03`** at `lr = 4e-4`! Decay pulls `gate.weight` toward zero before `SemBank` wakes up, collapsing `L3` `gate` to **`0.0052`** and holding `L6` at `0.114`.
3. **`CopyDoc` Gate & Scalar Controls (`v11_core.py`, lines 460–478):**
   - `pointer.gate.weight` (`[1, 577]`) likewise sits in `adamw["matrix"]` with `wd = 0.03` at `lr = 4e-4`, damping content-dependent copy gating.

*(Note: `mHC2` `hc.proj` already specialized cleanly (`a ∈ [0.0003, 0.90]`, `w1 ∈ [0.0002, 0.009]`) and `Static.gates` already opened to `0.9999 / 0.984`, so neither is altered!)*

#### Exact Mathematical Formulation & Code Diff Sketch

1. **`DepthRoute` Init + `control` Group (`5,687` params):**
   - `identity_logit`: `3.5 → 2.2` ($w_{\text{null}}(0) = \sigma(2.2) = 0.900$, matching `F0` `L2`'s converged `0.886` while boosting initial anchor weights and `query` gradients by **$3.4\times$**).
   - `value_logits`: `-2.0 → -1.5` ($\sigma(-1.5) = 0.182$, centered inside `F0`'s trained $\sigma(\text{value\_logits})$ band `[0.11, 0.21]`).
   - Assign `depth.*.{query, identity_logit, value_logits}` to `control` (`mult = 8`, `lr = 3.2e-3`, `wd = 0.0`).
2. **`Semantic` & `CopyDoc` Init + `control` Group (`2,319 + 584 = 2,903` params):**
   - `out.weight` init `std`: `0.02 / sqrt(6 * c.layers) → 0.02 / sqrt(2 * c.layers)` (matches `Block.out`/`down`, since `self.read = RMSNorm(h*v)` already normalizes `read` to unit RMS).
   - `gate.bias`: `-1.0 → -0.3` ($\sigma(-0.3) = 0.426$, preventing sub-threshold sigmoid gradient death at `L3`/`L6`).
   - Assign `semantic.*.{gate.weight, gate.bias, log_tau}` (`2,319` params) and `pointer.{gate.weight, gate.bias, confidence, log_scale, beta1, beta2, witness.credit, witness.trust}` (`584` params) to `control` (`mult = 8`, **`wd = 0.0`** — removing the `0.03` decay on 1-row gate projections!).

```python
# In v11_core.py (DepthRoute.__init__):
self.value_logits = nn.Parameter(torch.full((c.kv,), -1.5))
self.query = nn.Parameter(torch.randn(c.d) * (0.1 / math.sqrt(c.d)))
self.identity_logit = nn.Parameter(torch.tensor(2.2))

# In v11_semantic.py (Semantic.__init__):
nn.init.normal_(self.out.weight, std=0.02 / math.sqrt(2 * c.layers))
nn.init.constant_(self.gate.bias, -0.3)

# In v11_optim.py (param_groups / partition):
# Add "control" group (mult = 8, weight_decay = 0.0) for:
#   depth.*.{query, identity_logit, value_logits},
#   semantic.*.{gate.weight, gate.bias, log_tau},
#   pointer.{gate.weight, gate.bias, confidence, log_scale, beta1, beta2, witness.credit, witness.trust}
```

#### Overhead, `23.5B` Transferability & Verification Diagnostic
- **Training overhead:** `0.00%` (same parameter counts, same Pass 2 kernels, `0` graph changes).
- **`64M → 256M → 510M 23.5B` transferability:** **HIGH.** Crucially, in `23.5B` WSD pretraining, once a sigmoid gate dies in the first ~1,000 steps (`gate -> 0.005`), 180,000 subsequent steps cannot revive a vanished sigmoid derivative. Raising `out` init, `gate.bias`, and `control` LR prevents early gate collapse at *every* scale, and `DepthRoute` checkpoints (`L0, L3, L6, L9, L12`) retain their exact read-only `KoraFlash` contract.
- **Key diagnostic metrics:** (1) `DepthRoute` null weights at `L6–L11` (should move freely away from `0.995` when layers benefit from earlier anchors); (2) `SemBank` `L3` and `L6` gate means (`> 0.05` at `L3`, `> 0.15` at `L6`); (3) `value_logits` spread across layers.

---

## 3. Ideas Considered & Self-Killed

| Rejected Idea | Why It Looked Tempting | Decisive Reason Self-Killed |
|---|---|---|
| **Lightweight linear `t+2` / mid-layer `MTP` auxiliary CE head** | Dense supervision at zero inference cost | Even a single linear vocabulary head (`h @ E[:V].T`) adds `+2*d*V` fwd + `+4*d*V` recomputed bwd = `+50.33M` FLOPs/tok (`+13.4%` arena, `~+9%` @ 4K 510M) and `+25–30 ms/step` in `hip_ce`. Violates wall-clock neutrality, and Wave 7 (`E4`) already beat `E1` at equal wall-clock by dropping MTP |
| **Hidden-state latent `JEPA` predictive loss (`1 - cos(P(h_t), sg(h_{t+1}))`)** | Zero softmax cost (`~0.1%` FLOPs), leverages repo's latent-prediction intuition | Without a separate target-encoder EMA (which adds +33–50% FLOPs), predicting `sg(h_{t+1})` pulls `h_t` away from sharp token-logit separation toward smooth contextual representations and risks mode blurring / hurting exact NLL (`Mix BPB`) |
| **Auxiliary MoE load-balance or router-entropy loss** | Classical MoE regularization | `F0` already achieves `11.99999/12` effective experts, `0/96` dead, and `max/mean = 1.001` via loss-free EMA bias (`v11_moe.py`). Auxiliary losses compete directly with true NLL gradients on `router.weight` (verified harmful in DeepSeek-V3 and Wave 8 `F3`) |
| **Label smoothing (`eps = 0.05`) or focal / uncertainty token reweighting** | Standard classification regularizers | Cross-entropy is the unique strictly proper scoring rule for BPB. Label smoothing raises NLL by miscalibrating high-confidence tokens; focal weighting distorts probability calibration (`ConfidenceGuard` and `B3`) |
| **Moving `experts.router`, `hc.proj`, or `output_gate` into `NorMuon` / `10×` LR** | Unify *every* multi-element weight tensor | `hc.proj` (`4×1024`), `output_gate` (`8×512`), and `router` (`12×512`) fail Pass 2 `_MuonPlan` `r % 32 == 0` alignment, and orthogonalizing 4 distinct `mHC2` scalar controls distorts their independent semantics. `hc.proj` already specialized cleanly at `mult=1`, while `10×` router LR risks outpacing the `0.025/step` EMA bias controller |
| **Moving `SharedSemBank.values` (`[16384, 64]`) into `BalancedNesterov`** | Treat both SemBank and Engram tables identically | Unlike `Static` Engram (`65K–262K` sparse hash buckets), `bank.values` has only `4,096` slots/head sampled 4× per token (~9–25 hits/slot/step), so every row is dense every step and intentionally carries variable norms weighted by `prob.softmax(-1)` before `RMSNorm` |
| **Increasing global weight decay (`0.03 → 0.10`) or changing `64 MiB` cosine to flat `WSD`** | Can boost short `64 MiB` validation scores | Classic short-horizon hack: aggressive global WD over-regularizes at `23.5B` tokens (`180K` steps), and altering cosine-vs-WSD curves at `1,350` steps changes effective LR budget rather than optimization quality (`23.5B` already uses WSD) |
| **Tightening grad clip (`1.0 → 0.5`) or retuning `polar5` quintic constants** | Tweaks existing Muon constants | Logged `grad_norm_before_clip` in `F0` stays at `0.36–0.50` across normal training (`steps 536–4824`), so clipping rarely activates; changing `polar5` constants breaks Pass 2's hardcoded `mu_coeff` HIP kernel for negligible upside over the current energy-adaptive quintic |

---

## 4. Zero-Cost Verification & Promotion Protocol

### Stage 0 — CPU Qualification (0 GPU, ~5 min)
1. **Bitwise Parameter & FLOP Parity:** All `H1–H5` arms must match `F0`'s exact `103,823,888` total / `56,637,968` active / `119,924,866` FLOPs/tok census and `FlopCounterMode` count.
2. **Neutrality & Causality:** `H1`, `H2`, `H3`, `H4` must match `F0`'s step-0 logits to `0.0` (exact bitwise identity at init!). `H5` verifies finite step-1 forward/backward and exact `future_max_abs == 0.0`, `cross_bos_max_abs == 0.0` isolation.
3. **Optimizer Ownership Audit:** Every parameter must appear in exactly one group; verify `BalancedNesterov` owns `emb.weight` (`gamma=0.75, wd=0.03` CWD) + `memory.tables` (`gamma=0.98, wd=0.03` CWD); verify `NorMuon` owns `87` tensors (`76` trunk + `11` tri-memory/pointer) and `r % 32 == 0` for all `Muon` shapes; verify `torch.compile(fullgraph=True)` performs **0 recompilations** across 5 steps when `H3` `anchor_buf` / `drop_buf` mutate.
4. **Step-12 Drift Replay:** Run the synthetic 12-step shadow AdamW calibration (`audit_optim.py` protocol) on `H1`: confirm `updated_rows / nonzero_grad_rows == 1.00` on `bigram`/`trigram` and steady-state `tied_vocab` ratio drops from `1.44×` toward `~1.05×–1.15×`.

### Stage 1 — `64 MiB` Screen (`16.58M` tokens, ~1,350 steps, B6×A2, Seed `4829`, Pass 2 ROCm)
Run single-arm ablations in priority order: `H1` → `H2` → `H3` → `H4` → `H5` → `H_Stack` (rebuilt from individually passing arms).
- **Throughput gate:** Steady `tok/s` must be `>= 0.995 × F0` (`>= 52,200 tok/s`).
- **Quality gate:** Same bar as `G`-wave (`ΔMix ≤ −0.0020`, paired bootstrap 95% CI upper bound `< 0`, no domain regression `> +0.0030`, `0` dead experts, `0` dropped tokens). Grey-zone (`−0.0020 < ΔMix ≤ −0.0008`) requires seed `9059` replication.

### Stage 2 & 3 — `256 MiB` (`65.83M` tokens) → `512 MiB` (`131.8M` tokens) → `510M-A160M` Cross-Stack
1. Confirm `H_Stack` at `256 MiB` (full 6 downstream benchmarks + McNemar test + `BayesianCopyGuard` `B3` calibration check + equal-wall-clock probe interpolation) and `512 MiB` (requiring widening or preserved lead `ΔMix ≤ −0.0030` over `F0`).
2. Verify orthogonality by combining `H_Stack` with the winning architectural stack from `G1–G5` (`G5 + H_Stack`) at `256 MiB`, then preflight at `510M-A160M` (`Global 4K`, `B16×A2`, G4 Blackwell) requiring `>= 109,000 tok/s` and peak VRAM `<= 57 GiB`.
