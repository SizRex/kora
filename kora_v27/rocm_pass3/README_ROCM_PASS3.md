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

Both passes use the same 64 MiB prefix and seed `4829`. The lab run used the original Pass 2 sources and reproduced the `F0` trajectory hash-for-hash. The [public port](README_ROCM.md) distinguishes those files from its relocated loaders and separately pinned binaries. Because `Champion` did not exist during the original Pass 2 run, both P2 and P3 use the exact Kora v2.5 configuration (`CUSTOM:c1+h2+h3+h5+n2+n4+g3`) and official v2.5 optimizer, preserving `DepthBackout` (`G3`) and `DualCopyDoc` `lift` gradients (`N4`).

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

## 200-step stability under fixed data order

Each P2/P3 pair uses the exact same 64 MiB prefix ordering and evaluates all 399 held-out documents (912 windows) in the shared RMSNorm evaluation harness (`Mix = 0.45 En + 0.30 Cosmo + 0.25 Code`; lower is better):

| Seed `4829` (200 steps) | Mix BPB `P2 → P3` | `P3 − P2` | 95% Doc Bootstrap CI | Repeat-Rare BPB `P2 → P3` |
|---|---:|---:|---:|---:|
| `F0` | `1.529875 → 1.530701` | `+0.000826` | `[-0.000233, +0.001848]` | `1.069668 → 1.070089` |
| `Champion` | `1.502777 → 1.503929` | `+0.001152` | `[+0.000272, +0.002020]` | `1.055249 → 1.058556` |

In the [5-seed Champion stability check](stability_pass3.py) (`seeds 4829–4833`, varying initialization and dropout), `P3 − P2` Mix BPB deltas were **`+0.001152, +0.001021, -0.000029, -0.000901, -0.000365`** (mean `+0.000176`, median `-0.000029`). All 96 experts received assignments without dropped tokens. For these five fixed-order comparisons the sample SD was 0.00088897. An illustrative two-sided t interval on the mean (4 df) is [−0.00092811, +0.00127950]. No equivalence margin was specified. Seed 4829 regressed on Champion, with a positive document interval, and the independent F0 gradient cosine was −0.224272 at step 20. The five short runs cannot establish long-run equivalence. The full RX v2.5 result (0.99046) and G4 result (0.99129) are separate measurements, insufficient to estimate cross-hardware variance.

## Architecture & Driver Safety

- **[CopyDoc and Cross-Entropy](rocm_copy_pass3.py):** Tiled `512`-query FlashDualCopyDoc + `3,072`-position chunked LM-head CE with overlapping tiles for `Witness` and in-place `d_logits` overwrite. Eliminates full `[B, T, T]` copy matrices and `[B, T, V]` logit allocations at `T=1024`.
- **[Attention](attention_pass3.py), [Trunk](rocm_trunk_pass3.py), and [Semantic Memory](semantic_pass3.py):** `wave32` 8Q/4KV WMMA GQA attention; fused `mHC2` write + next projection + RMSNorm + CanonConv; fused `ReLU²` inside expert WMMA epilogue; tie-order-preserving `SharedSemBank` lookup.
- **[Adapter](rocm_fast_pass3.py) and [Optimizer](rocm_optim_pass3.py):** Full support for 8-subtable `SkipHashEngram`, dual-head `DualCopyDoc`, `DepthBackout`, `10×` CanonConv LR, memory-dropout annealing, and 5-bucket consolidated `NorMuon` covering all 11 Tri-Memory projections (`5` polar iterations, `11` Sinkhorn normalizations).
- **[Kernel Safety & TDR Margin](rocm_kernels_pass3.py):** ELF signatures, WMMA layouts, and bounds verified across all 70 Pass 2 kernels and 25 new Pass 3 kernels. Across `B2×64`, `B6×1024`, and `B12×1024`, the longest new HIP kernel ran in **`1.405 ms`** (overall custom kernel max `1.519 ms`, max ATen sync `12.512 ms`). Phase barriers and a `13.5 GiB` VRAM ceiling are enforced; the archived log recorded zero Windows GPU driver resets (TDR) from 2026-12-24 23:50:29 to 2026-12-25 01:42:13 UTC.

## Running Locally

Run the commands below from `kora_v27/rocm_pass3`. Keep local measurements in a new working directory and preserve archived reports. [Wave 8 instructions](README_ROCM.md) cover the earlier Transformer controls.

### 1. Source checks without data or a device

Use CPython 3.12, CPU PyTorch 2.8.0 and NumPy 2.2.6. This checks 10 Pass 2 source identities, 17 v11 dependencies, the two model contracts, ABI declarations and bounds. It never writes a hardware qualification receipt.

```powershell
python -B qualify_pass3.py --cpu-only
```

### 2. Import an authorized cache

A public clone has no training corpus. Obtain a permitted export of the original `bytejepa-frontier-1` 256 MiB generation. The [v7 builder](../../kora_v21/v7_data.py) publishes generations under `/content/shared_cache_v7` on its assigned runtime. A new build from floating upstream content may have a different digest. This replication path accepts the pinned generation only. No automatic download is attempted.

Supply the parent containing `current_256.json` and `v1_<digest>/`, or that generation directory with `index.json` and `index.sha256`. The index covers `tokenizer.json`, `benchmarks.json.gz`, and seven pairs of `.u16` token and `.u64` offset streams (train en/cosmo/code, val en/cosmo/code/wiki). The importer verifies the payloads, counts and schedule before publishing a new directory. For an existing folder skip the import command. Use `--cache-root` on training or qualification commands to select another path. The default is the repository's `local_cache_v7/`. Child processes inherit the selected absolute root through `KORA_CACHE_ROOT`.

```powershell
python -m pip install tokenizers==0.22.2 msgpack
$Export = Read-Host "Existing authorized cache export"
python -B arena_cache.py --import-from "$Export" --cache-root ../../local_cache_v7
python -B arena_cache.py --cache-root ../../local_cache_v7
```

Expected `cache_digest=66b98126c881d579a0c65f21091cff7f440967038c64c8603a2264b7ca6b3178`. The prefix retains complete documents through each domain budget.

| Seed 4829 | Steps | Valid targets | schedule_sha |
|---|---:|---:|---|
| 64 MiB | 1,372 | 16,576,137 | `065ca990fe19ae602c793e9de6993dc4ac9f8fcf880daf8eb3a6dbe3c02ff3a3` |
| 256 MiB | 5,368 | 65,830,590 | `cd745aacb685325a8d8710717b39168d374fdcbdf8d89dfa989897bd4e16f94f` |

### 3. Offline CPU build

Install the Windows x64 `rocm-sdk-core` 7.2.1 wheel with `hipcc.exe`, device bitcode and LLVM tools. The default SDK directory is `Lib/site-packages/_rocm_sdk_core` in the active environment. Alternatively point `KORA_ROCM_SDK` at that directory in a separate SDK installation. Both code objects are compiled for explicit `gfx1100` without initializing a GPU. The builder checks the full public object hashes and ELF signatures. It refuses to overwrite a conflicting image. Preserve old caches and use a clean checkout after any toolchain change.

```powershell
python -B qualify_pass3.py --cpu-only --rebuild --cache-root ../../local_cache_v7
```

### 4. Device qualification and short training

Only this stage and the following benchmarks need hardware. Use the Windows AMD stack above with tokenizers 0.22.2, NumPy 2.2.6 and msgpack. Select one idle RX 7900 XTX, more than 14.5 GiB free and less than 2 GiB dedicated use by any observed process. Keep the 13.5 GiB cap. The qualification runs component checks, B2/B6/B12 guards, batch parity, then the 20-step Pass 2 F0 trajectory and state hashes. A missing or stale receipt blocks training. Rebuild and requalify after changes. Kernel or compiler changes that alter binary hashes require a new reviewed manifest.

```powershell
$env:HIP_VISIBLE_DEVICES = '0'
$env:ROCR_VISIBLE_DEVICES = '0'
$env:KORA_CACHE_ONLY = '1'
python -B -X utf8 -u qualify_pass3.py --cache-root ../../local_cache_v7
python -B -X utf8 -u train_rocm_pass3.py --model Champion --micro-b 6 --mib 64 --steps 20 --out work_pass3/short.json
```

Use `--model F0` for frozen v2. The standalone F0/Champion trainer accepts `--strict` with B6 and `--save work_pass3/training.pt`, then `--resume work_pass3/training.pt` for compatible model, optimizer and RNG state. Wave runners have a separate [weights-only and archive contract](../README.md#local-hardware-replication). For the full engine audit run the following sequence after the short training example.

<details>
<summary>Full Verification Sequence</summary>

```powershell
python -B -X utf8 -u ./bench_rocm_pass3.py --presets p2 p3 --repeat 3 --steps 20 --warmup 4 --out work_pass3/paired.json
python -B -X utf8 -u ./bench_rocm_pass3.py --presets p3 --micro-b 12 --repeat 1 --steps 5 --warmup 1 --out work_pass3/b12_ramp.json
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
