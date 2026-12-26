# Kora v3.0-E (v2.7+ Architecture) 510M-A160M

This directory contains a single-device BF16 pretrainer for 80–192 GiB Hopper/Blackwell GPUs (`sm_90`, `sm_100`, `sm_120`). FP32 master parameters and optimizer state are retained alongside persistent non-parameter BF16 inference shadows (`BF16Shadow`). By default (`--v30-dynamics`), pretraining enables the saturated-horizon verified Kora v3.0 zero-inference-cost training dynamics (`E2_AdaSemReg + ZClip4 + E4_HashGuard + E5_HeadKV_StreamBalance`, keeping `pointer.v` monolithic after the `1 GiB unique` Chinchilla saturation tournament showed `pointer.v` HeadMuon splitting regresses at `19.32 tok/active_param`) while maintaining 100% architecture, parameter-count, KV-cache and KORA2 export parity with `kora-v2.7plus-relu2`. Pass `--no-v30-dynamics` to cleanly restore legacy v2.7 dynamics. Live Pass 5c hardware qualification verified CUDA Graph capture, strict resume, and lossless BF16 parity on NVIDIA H100 (`199.0K / 185.0K / 178.7K tok/s` at `1K / 2K / 4K`, `190.5K` WSD average, `56.8 GiB` peak VRAM at `accum=2`) and NVIDIA B200 (`346.2K / 312.5K / 299.7K tok/s`, `326.8K` WSD average, `108.0 GiB` peak VRAM at `accum=1`).

## Model contract

The default has **510,419,501 stored and 160,064,045 route-adjusted active parameters**. Active counts include the full tied vocabulary and lookup tables. Only the 22 unselected experts per routed layer are subtracted.

- 14 global attention layers, width 768, GQA 12/4, head width 64, document-relative 50% split-half RoPE with base 500,000 and context up to 4,096.
- Layers 0 and 1 use width 3,168. Layers 2 through 13 use a shared width of 1,440 plus two of 24 width-864 experts. Two ReLU-squared matrices at 864 match three SwiGLU matrices at 576. Routing drops no assignments.
- Each block has two mHC2 branches, two four-tap Canon filters and an attention output gate. Static N2 uses 3 bigram, 3 trigram and 2 skip-bigram slices at layers 1 and 10. The shared LatinXOR bank has readers at 3, 7 and 10. Depth anchors are 0, 3, 6, 9 and 12. G3 backs out 3, 6 and 9.
- The 502,027,802-parameter historical estimate gains 8,388,608 lookup values from the equal Pass 2 tables, 3,087 parameters from N4 DualCopyDoc and 4 from G3. The 4K BF16 KV allocation per lane is 58,720,256 trunk bytes plus 1,048,576 CopyDoc bytes, totaling 57 MiB. Stencil history and scratch are separate.

| Layout | Stored | Active | 4K BF16 KV |
| --- | ---: | ---: | ---: |
| Default | 510,419,501 | 160,064,045 | 57 MiB |
| Default with joint MTP | 518,042,029 | 167,686,573 | 61 MiB |
| `--engram-layout historical --enable-mtp` | 509,653,421 | 159,297,965 | 61 MiB |

The historical option halves the second table's slice size to 131,072. Set the layout explicitly when starting a run. Adding MTP never silently resizes an existing target.

## CPU qualification and budget

Use Python 3.11+ with NumPy and PyTorch. The CPU scorecard was produced with PyTorch 2.8.0+cpu. On G4 use a CUDA-enabled PyTorch build for sm_120 with its matching Triton and FlexAttention. The package imports no sibling project and needs no credentials.

```bash
python -B check_510m_cpu.py
python -B train_510m_blackwell.py --dry-run-budget --total-tokens 30000000000
python -B train_510m_blackwell.py --dry-run-budget --total-tokens 45000000000 --budget-json
```

The audit writes `audit_510m_cpu.json`. Its real optimization steps, leakage tests and synthetic probes use a small CPU model. The real model is counted on meta. The CPU tile interpreter checks the bundled kernel equations and memory bounds.

| Goal | Full updates | Scheduled positions | 1K / 2K / 4K updates | Warmup / stable end | Estimated CU |
| --- | ---: | ---: | --- | --- | ---: |
| 30B | 228,882 | 30,000,021,504 | 114,441 / 68,665 / 45,776 | 6,866 / 194,550 | 662.59 |
| 45B | 343,323 | 45,000,032,256 | 171,662 / 102,996 / 68,665 | 10,300 / 291,825 | 993.89 |

Every update processes 131,072 positions. With `--accum 2` the microbatches are 64, 32 and 16 rows. The target rounds up to a complete update. The 50/30/20 curriculum is configurable via `--phase-shares 0.50,0.30,0.20`. WSD uses 3% warmup and a flat plateau through 85%, then 15% cosine decay to `--floor 0.020` or `0.045`. Context changes never reset LR.

The cost assumptions are 180,789 / 167,504 / 146,367 positions/s, 92% duty and 12.35 CU/h. A separate gated-expert Pass 2 prototype measured only about 72,761 positions/s at 4K. Reprice with `--rates 100000,90000,72761` or your actual three rates. The VRAM proxy combines exact FP32 matrix storage, an empirical activation fit and one BF16 CE tile. It excludes allocator reserve, optimizer temporaries and graph pools. MFU uses logical matrix work and an assumed 480 dense BF16 TFLOP/s. The JSON budget lists per-component MACs and attention costs.

## Inputs

Stage immutable training shards under `/content/data/train/`. Each `.bin` is a headerless little-endian uint16 concatenation of complete documents `[0, text IDs..., 1]`. IDs 0 and 1 are BOS and EOS. Bit 15 masks a target. Supply the matching 32,768-row Kora ByteLevel BPE JSON. Use separate held-out files `en.bin`, `cosmo.bin`, `code.bin` and `wiki.bin` under `/content/data/val/` with the same framing.

Each document contributes all adjacent input/target pairs, including the final EOS target. There is no EOS-to-BOS transition or training padding. FFD packs windows of 8,192 documents and spills incomplete bins. A continuation can start a row and keeps its precomputed next-token label. Context resets at every row start and BOS. Training stops at exhaustion unless `--repeat` was explicitly selected. Stage enough data for the requested horizon.

## Colab launch and resume

Mount Drive and unpack the uploaded archive in a G4 notebook. The following cells assume the data and tokenizer have been staged locally.

```python
from google.colab import drive
drive.mount("/content/drive")
!unzip -qo /content/kora_510m_prod.zip -d /content
%cd /content/kora_510m_prod
```

Use the same argument list across sessions. A short first run can confirm that graphs replay, memory fits, loss stays finite and an optimizer checkpoint can be restored. Choose the 30B or 45B horizon before the first update.

```python
import subprocess, sys
train = [sys.executable, "-B", "train_510m_blackwell.py",
         "--device", "cuda", "--blackwell-triton", "--accum", "2",
         "--data", "/content/data/train", "--tokenizer", "/content/data/tokenizer.json",
         "--eval-dir", "/content/data/val", "--total-tokens", "30000000000",
         "--run-dir", "/content/drive/MyDrive/kora-510m/base",
         "--save-seconds", "900", "--keep", "3", "--session-seconds", "39600"]
subprocess.run(train + ["--resume", "never", "--stop-after", "8"], check=True)
```

Run this cell for both continuation and restart. In a new runtime remount Drive, restage the same shards and recreate the argument list first. Omit the first-run subprocess call.

```python
subprocess.run(train + ["--resume", "auto"], check=True)
```

- The Blackwell flag selects the device-side grouped GEMMs, mHC2, Canon, consolidated NorMuon, Triton Sinkhorn and CUDA Graphs. FlashDualCopyDoc with Witness and fused guarded linear CE use Triton on CUDA. Graph startup runs three side-stream warmup iterations, reuses pre-allocated pinned host buffers per `(micro, T)` shape, and checks a changed BOS boundary against eager losses, loads and sampled gradients. Context transitions (`1K -> 2K -> 4K`) explicitly log recapture and retry transient capture errors on each new shape instead of silently disabling graphs for the entire run. Pass `--strict-cuda-graph` to fail loudly on capture failure or `--no-cuda-graph` to opt out. For more memory headroom start a new run with `--accum 4` or `--checkpoint-blocks`.
- Checkpoints include FP32 weights, all optimizer, ZClip and E2 `reader_gate_ema` buffers, two streaming CPU Tri-SWA means (excluding optimizer-only load EMAs), routing state, RNG and the FFD lookahead queue. Temporary writes are flushed and synced before replacement. SHA-256 is part of each committed filename. Auto-resume checks newest first and rejects corrupt generations. Explicit `--resume FILE` checks only that file. Keep one writer and enough Drive space for roughly 4.1 GB per raw checkpoint, 8.2 GB with both tail means, plus temporary files, milestones and exports. Drive replication and a hard disconnect can still cost unsaved updates.
- Rolling retention leaves the 1B, 5B, 10B, 20B, 30B and 45B milestones and phase boundaries intact. The source cursor, prefetched spans and shuffle RNG restore the next input exactly. CPU FP32 parity is tested. GPU floating-point atomics can change low bits.
- **Kora v3.0 zero-inference-cost training dynamics (default `--v30-dynamics`):**
  - **E2 (`AdaSemReg`)**: Smooth softplus-hinged Epps-Pulley SIGReg (`floor=0.020`, `beta=0.005`, `16` slices, `chunk=2048`, `stride=1`) on detached semantic query spheres with active-gate EMA reader weights clamped to `[0.20, 1.50]`, piecewise WSD schedule (`5%` delay, `5%->15%` `sin^2` ramp to `0.006`, flat plateau, cosine anneal over Stage C decay), and gentler semantic `b1/b2` bias updates (`0.012/0.025` ratio when `b_std < 0.8`) while respecting WSD load-bias decay and Tri-SWA freeze.
  - **ZClip-4 (`E3` clipping without `pointer.v` split)**: 4-bucket zero-sync spike-only gradient clipping (`vocab=0.85`, `trunk_adam=0.65`, `ptr_vec=0.90`, `hc_route=0.55`) with ceiling `min(max(cap, mu + 2*sigma), 1.35*cap)`, excluding scale-invariant NorMuon matrices from the 4 buckets while still checking all parameters under the single pre-step finite guard. `pointer.v.weight` remains monolithic (`(1, 64, d)`, `wd=0.03`) after the `1 GiB unique` Chinchilla saturation tournament (`19.32 tok/active_param`) demonstrated that splitting `pointer.v` hurts long-horizon quality.
  - **E4 (`HashGuard` + BOS-safe `D1`)**: Per-slice hit-normalized SNR and SNR-gated collision decay (`0.004` / `0.015`) on `SkipHashEngram` tables inside `BalancedNesterov` while preserving `D1` soft-SNR centering on non-BOS vocabulary rows (`1..vocab-1`), leaving row 0 (`<|bos|>`) unshifted by vocabulary mean drift.
  - **E5 (`HeadKV` + `StreamBalance` + `ScaleSafeTriSWA`)**: Per-head `Q` (`(12, 64, 768)`) and symmetric 2-way `K/V` (`(2, 256, 768)`) `polar5` splits in NorMuon, soft `0.50` row-norm ceiling guard on `mHC2` projection weights, and scale-safe `3%` `[128, 4096]` Tri-SWA window (at most 16 observations; load-bias updates freeze across the entire Tri-SWA window).
- **Legacy v2.7 toggle (`--no-v30-dynamics`)**: Restores exact v2.7 dynamics: `D1` all-row vocab centering, native `BalancedNesterov` on `N2` tables, asymmetric `K/V` NorMuon splits, 3-bucket `DisjointZClip` (`trunk=0.85`, `control=0.55`, `canon=0.55`), `D3` 128-step Tri-SWA window, and `SIGReg` off by default.
- `telemetry.jsonl` contains training, evaluation, checkpoint and selection records. BPB excludes special and masked targets and weights domains by scored bytes. Training geometry uses a token subsample. `--probe-dir` reads optional `arc.jsonl`, `lambada.jsonl` and `mbpp.jsonl` records with a BOS-prefixed `prefix` ID list. ARC adds `choices` and a zero-based `answer`. The others add `target` IDs. Metrics are length-normalized accuracy, greedy exact match and reference NLL respectively. For MBPP pass@1 use a trusted external sandbox via `--probe-hook probe.py` defining `run(*, model, step, tasks)`. Built-in probes execute no generated code.

## Optional training and export

Under `--v30-dynamics` (default), `--enable-sigreg` defaults to `e2` (`AdaSemReg`). Pass `--enable-sigreg off` to disable SIGReg, or `e2_depth`, `sem`, `depth`, or `both` to customize. Under `--no-v30-dynamics`, SIGReg defaults to `off`. `--enable-mtp` adds a tied causal one-proposal head throughout training. It fuses the previous hidden state with the known current token. The multi-slot masked KoraFlash sidecar and speculative verifier are separate downstream components.

For a separate frozen-target stage use a new directory and rollout shards. The 30 CU limit is a checkpointed wall-clock estimate. It cannot track charges incurred outside the trainer or during an unsaved interruption.

```bash
python -B train_510m_blackwell.py --device cuda --blackwell-triton --enable-mtp \
  --mtp-only-from /content/drive/MyDrive/kora-510m/base/export.pt \
  --data /content/data/rollouts --tokenizer /content/data/tokenizer.json \
  --eval-dir /content/data/val --run-dir /content/drive/MyDrive/kora-510m/mtp \
  --phase-shares 0,0,1 --total-tokens 33554432 --cu-limit 30 --resume auto
```

`export.pt` contains the selected FP32 masters with dotted names and routing biases. `export.json` records the checksum, shapes, KORA2 features, tap order, tokenizer digest and BF16/Q8/Q4_0 conversion hints. A downstream KORA2 writer must quantize experts by output row. The legacy KORA1 loader cannot directly consume this artifact. The resumable checkpoint always preserves the raw trajectory.
