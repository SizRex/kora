# Kora on AMD Radeon RX 7900 XTX · ROCm Pass 3

[Full audit JSON](../../benchmarks/kora_v27_wave10_11/audit_rocm_pass3.json) · [Trainer](train_rocm_pass3.py) · [Checks](check_rocm_pass3.py) · [Benchmark](bench_rocm_pass3.py) · [HIP Kernels](rocm_ops_pass3.hip)

**Recommended setting: `B6×A2` for both models.** In fast mode, frozen Kora v2 (`F0`) reaches **68,068 tok/s** and Kora v2.5 (`Champion`) reaches **67,129 tok/s** on a single consumer AMD Radeon RX 7900 XTX (`gfx1100`). For bit-exact parity with PyTorch eager, pass `--strict`. Throughput numbers below correspond to fast mode.

## Paired Benchmarks

Windows, PyTorch `2.9.1+rocm7.2.1`, RDNA 3 (`gfx1100`). BF16 autocast with FP32 master weights and optimizer states. Three separate processes per configuration in interleaved order, each running 20 optimizer updates of 12,288 tokens (`B6×1024, A2`). Matching Pass 2, steps 5–20 are timed end-to-end including batch fetch, gradient clipping, optimizer step, and metric logging. Throughput and step latency are medians; memory is peak.

| `B6×1024, A2` | Throughput `P2 → P3` (tok/s) | Speedup | ms / step | Optimizer (ms) | Alloc / Reserved (GiB) |
|---|---:|---:|---:|---:|---:|
| Kora v2 (`F0`, E4) | `52,923.82 → 68,067.66` | **+28.61%** | `232.18 → 180.53` | `30.81 → 27.84` | `5.944 / 6.121 → 4.288 / 4.871` |
| Kora v2.5 (`Champion`) | `50,350.91 → 67,129.05` | **+33.32%** | `244.05 → 183.05` | `31.53 → 28.04` | `6.250 / 6.428 → 4.416 / 5.045` |

Pass 3 repeat ranges are `67,686–68,752 tok/s` (`F0`) and `62,496–67,319 tok/s` (`Champion`); all repeats are included and speedup is computed from medians. All three repeats per cell matched identically across all 20 logged steps, weight hashes, and optimizer state hashes, with `3,932,160` expert assignments verified and zero dropped tokens.

| Model | Pass | Loss `1 → 20` | Pre-clip grad norm `1 → 20` |
|---|---|---:|---:|
| `F0` | P2 | `8.452456 → 6.750237` | `13.568342 → 2.151789` |
| `F0` | P3 | `8.453234 → 6.749923` | `13.600479 → 2.683331` |
| `Champion` | P2 | `8.558257 → 6.729019` | `11.689485 → 2.266273` |
| `Champion` | P3 | `8.558636 → 6.731560` | `11.710230 → 2.299837` |

Both passes use the same 64 MiB prefix and seed `4829`. Pass 2 source files were kept unmodified, reproducing the original `F0` trajectory hash-for-hash. Because `Champion` did not exist during the original Pass 2 run, both P2 and P3 use the exact Kora v2.5 configuration (`CUSTOM:c1+h2+h3+h5+n2+n4+g3`) and official v2.5 optimizer, preserving `DepthBackout` (`G3`) and `DualCopyDoc` `lift` gradients (`N4`).

## Numerical Parity & Leak Checks

**Strict mode (`--strict`)** matches PyTorch eager bit-for-bit on loss, gradient norms, and MoE routing across all 20 steps for both models. At steps 1 and 20, full logits, all `103,823,888` parameter gradients, weights, and optimizer states match identically (`max_diff = 0`, `grad_cosine = 1.0`). In a standalone 20-step timing run, strict mode reached `22,167 tok/s` on `F0` and `21,610 tok/s` on `Champion`.

**Fast mode** changes BF16 rounding order and a small fraction of discrete MoE / semantic-memory ties. Absolute deviations with unconstrained routing are shown below; shared-state step 20 loads eager weights, optimizer state, and RNG state after step 19:

| Pass 3 vs Eager | Model | `Δloss` | `max Δlogit` | `max Δgrad` | Grad Cosine |
|---|---|---:|---:|---:|---:|
| Step 1 | `F0` | `0.000795` | `2.0000` | `0.005550` | `0.996908` |
| Step 1 | `Champion` | `0.000383` | `1.9023` | `0.006592` | `0.995610` |
| Step 20, shared state | `F0` | `0.000372` | `0.7109` | `0.000586` | `0.998881` |
| Step 20, shared state | `Champion` | `0.000207` | `0.8405` | `0.001099` | `0.998796` |
| Step 20, independent trajectories | `F0` | `0.000076` | `2.5938` | `0.530762` | `-0.224272` |
| Step 20, independent trajectories | `Champion` | `0.000957` | `1.7734` | `0.014910` | `0.897052` |

On independent trajectories, `F0` gradient directions diverge by step 20 (largest diff on `pointer.gate.weight`); maximum `Δloss` over 20 steps is `0.027916` (`F0`) and `0.008632` (`Champion`). In the [reverse replay check](replay_pass3.py) from a shared Pass 3 state, gradient cosine is `0.999527` (`F0`) and `0.998879` (`Champion`). On identical hidden states, loss and gate bias gradients match with head gradient cosine `> 0.999999`.

Future-token leakage and cross-BOS document leakage are exactly **`0.0`** on both models across CPU, BF16/FP32 GPU evaluation, and active training paths (`B2×64` and `B6×1024`).

## `B12×1024, A1` Single-Graph Path

| Pass 3 (`B12×A1`) | Throughput (tok/s) | ms / step | Optimizer (ms) | Alloc / Reserved (GiB) | vs `B6×A2` |
|---|---:|---:|---:|---:|---:|
| `F0` | `68,109.80` | `180.41` | `27.81` | `6.706 / 7.064` | `+0.06%` |
| `Champion` | `66,714.14` | `184.19` | `27.89` | `6.865 / 7.326` | `-0.62%` |

The [single-graph `B12` path](batch_pass3.py) runs one backward pass per step: hyper-connections, core attention, large MLP projections, and expert matmuls process all 12 sequences together, while QKV, semantic memory, LM head, and parameter reductions preserve 6-sequence chunk boundaries and exact dropout draw order. Every gradient, logit, weight, and optimizer hash matches `B6×A2` identically at steps 1 and 20 across all three repeats.

## 200-Step Quality Check

Each P2/P3 pair uses the exact same 64 MiB prefix ordering and evaluates all 399 held-out documents (912 windows) in the shared RMSNorm evaluation harness (`Mix = 0.45 En + 0.30 Cosmo + 0.25 Code`; lower is better):

| Seed `4829` (200 steps) | Mix BPB `P2 → P3` | `P3 − P2` | 95% Doc Bootstrap CI | Repeat-Rare BPB `P2 → P3` |
|---|---:|---:|---:|---:|
| `F0` | `1.529875 → 1.530701` | `+0.000826` | `[-0.000233, +0.001848]` | `1.069668 → 1.070089` |
| `Champion` | `1.502777 → 1.503929` | `+0.001152` | `[+0.000272, +0.002020]` | `1.055249 → 1.058556` |

In the [5-seed Champion stability check](stability_pass3.py) (`seeds 4829–4833`, varying initialization and dropout), `P3 − P2` Mix BPB deltas were **`+0.001152, +0.001021, -0.000029, -0.000901, -0.000365`** (mean `+0.000176`, median `-0.000029`). All 96 experts received assignments without dropped tokens; on full `256 MiB` (`5,368` steps) training runs documented in [`benchmarks/kora_v27_wave10_11/`](../../benchmarks/kora_v27_wave10_11/), Kora v2.5 (`0.99046 Mix BPB`) matched the Colab G4 Blackwell reference (`0.99129`) within normal cross-hardware/BF16 variance.

## Architecture & Driver Safety

- **[CopyDoc and Cross-Entropy](rocm_copy_pass3.py):** Tiled `512`-query FlashDualCopyDoc + `3,072`-position chunked LM-head CE with overlapping tiles for `Witness` and in-place `d_logits` overwrite. Eliminates full `[B, T, T]` copy matrices and `[B, T, V]` logit allocations at `T=1024`.
- **[Attention](attention_pass3.py), [Trunk](rocm_trunk_pass3.py), and [Semantic Memory](semantic_pass3.py):** `wave32` 8Q/4KV WMMA GQA attention; fused `mHC2` write + next projection + RMSNorm + CanonConv; fused `ReLU²` inside expert WMMA epilogue; tie-order-preserving `SharedSemBank` lookup.
- **[Adapter](rocm_fast_pass3.py) and [Optimizer](rocm_optim_pass3.py):** Full support for 8-subtable `SkipHashEngram`, dual-head `DualCopyDoc`, `DepthBackout`, `10×` CanonConv LR, memory-dropout annealing, and 5-bucket consolidated `NorMuon` covering all 11 Tri-Memory projections (`5` polar iterations, `11` Sinkhorn normalizations).
- **[Kernel Safety & TDR Margin](rocm_kernels_pass3.py):** ELF signatures, WMMA layouts, and bounds verified across all 70 Pass 2 kernels and 25 new Pass 3 kernels. Across `B2×64`, `B6×1024`, and `B12×1024`, the longest new HIP kernel ran in **`1.405 ms`** (overall custom kernel max `1.519 ms`, max ATen sync `12.512 ms`). Phase barriers and a `13.5 GiB` VRAM ceiling are enforced; zero Windows GPU driver resets (TDR) occurred with default OS TDR and stock power settings.

## Running Locally

From the `kora_v27/rocm_pass3` directory with PyTorch ROCm (`gfx1100`) and a prepared local dataset cache:

```powershell
$env:HIP_VISIBLE_DEVICES = '0'
$env:ROCR_VISIBLE_DEVICES = '0'
$env:KORA_CACHE_ONLY = '1'
python -B -X utf8 -u ./train_rocm_pass3.py --model Champion --micro-b 6 --mib 64 --steps 20 --out work_pass3/short.json
```

Pass `--model F0` for frozen Kora v2, `--strict` for bit-exact eager parity on `B6`, or `--mib 256` for the full 256 MiB (`65.83M` tokens) local cache. Re-run `qualify_pass3.py` after any HIP kernel edit.

<details>
<summary>Full Verification Sequence</summary>

```powershell
python -B -X utf8 -u ./qualify_pass3.py
python -B -X utf8 -u ./bench_rocm_pass3.py --presets p2 p3 --repeat 3 --steps 20 --warmup 4 --out work_pass3/paired.json
python -B -X utf8 -u ./bench_rocm_pass3.py --presets p3 --micro-b 12 --repeat 3 --steps 20 --warmup 4 --out work_pass3/paired_b12.json
python -B -X utf8 -u ./verify_pass3.py --trajectory --b12
python -B -X utf8 -u ./verify_pass3.py --leak
python -B -X utf8 -u ./smoke_pass3.py --mib 256
python -B -X utf8 -u ./replay_pass3.py
python -B -X utf8 -u ./quality_pass3.py --steps 200
python -B -X utf8 -u ./stability_pass3.py --model Champion
python -B -X utf8 -u ./bench_rocm_pass3.py --presets strict --repeat 1 --steps 20 --warmup 4 --out work_pass3/strict_timing.json
python -B -X utf8 -u ./audit_pass3.py
```

</details>
