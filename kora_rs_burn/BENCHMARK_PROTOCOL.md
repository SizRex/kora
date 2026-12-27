# RX 7900 XTX benchmark protocol

This runbook qualifies one configuration at a time on a Radeon RX 7900 XTX
(gfx1100, 24 GiB VRAM). It targets Vulkan F16 WMMA and follows
[Section 8 of the Vulkan report](VULKAN_OPTIMIZATION_REPORT.md#8-verification-and-single-process-profiling-protocol)
and the [CubeCL roadmap](MULTI_BACKEND_AND_CUBECL_ROADMAP.md). The commands
describe planned measurements. CPU parity alone establishes neither Vulkan
throughput nor a 4K memory fit.

**One approval covers one GPU process and one configuration.** Run each
command below individually. After it exits, report the result, release the
card and wait for explicit approval before the next GPU launch. This applies
to probes, repeats, diagnostics, profile-free measurements and each decode
configuration. Never queue a sweep. Stop immediately if the card is needed.

## Preflight

1. From the crate root, record the source revision, release binary hash,
   driver, OS, power plan and adapter. Record `CUBECL_ENVIRONMENT`,
   `CUBECL_AUTOTUNE_LEVEL` and whether the cache is cold or warm. Keep these
   fixed for comparisons. Record first-use compilation separately. Use the
   trainer's seed `4829` and a fresh `--log-dir` for each run.
2. Run the [CPU checks](README.md#cpu-quick-start) for this build. Require
   passing library and integration tests and a warning-free release build.
   Check all five KBIN files named in the [CPU verification results](README.md#cpu-verification).
   The fixture smoke test can skip absent archives. Run the following Flex
   checks explicitly, stopping at the first failure.

   ```powershell
   $exe = Join-Path (Get-Location) 'target/release/kora-rs-burn.exe'
   Get-FileHash -Algorithm SHA256 -LiteralPath $exe
   & $exe audit
   & $exe parity
   & $exe optim-parity
   & $exe vstack-parity
   & $exe koraflash-parity
   ```

3. Before **every** GPU launch, inspect process ownership in PowerShell.

   ```powershell
   Get-CimInstance Win32_Process |
       Select-Object ProcessId, Name |
       Sort-Object Name
   ```

   Confirm **zero competing GPU workloads** in the OS GPU engine and dedicated
   memory views. Check that the RX 7900 XTX is discrete adapter zero, record
   idle dedicated and shared memory, and verify the available budget. If a
   game, training process, other GPU client or profiler is active, or ownership
   is uncertain, defer the launch. Keep private paths and command lines out of logs.
4. Read the stop rules below before launch. If the footprint is unknown,
   qualify a smaller shape first. Use a separately approved batch-one
   diagnostic before increasing the microbatch. Profile and optimize the
   limiting phase before committing to a long run.

## Pass and abort rules

These are operator checks. Monitor dedicated memory live throughout the
process, including initialization, warmup and validation. The trainer prints
allocator maxima after the timed loop.

| Signal | Decision |
|---|---|
| Device and runtime | Abort on a wrong adapter, missing F16 support, device loss, driver instability, paging or reservations that keep growing without a plateau. |
| Loss and AMP | Abort on any observed non-finite loss, non-finite logged metric or F16 scale reaching `1.0`. Start at `256`. A retried batch disqualifies a clean throughput comparison even if it eventually succeeds. |
| VRAM | Abort if dedicated VRAM exceeds **22 GiB** (22,528 MiB) or reaches a lower OS budget. Reject a result with sampled live or reserved memory above 22 GiB. Keep at least 2 GiB free on the 24 GiB card. Apply the stricter initial and Flagship limits below where relevant. |
| Completion | Require exit success, the expected census, all scheduled updates, finite losses, positive steady wall time, `overflow_retries = 0` and matching attempted and effective token counts. Treat missing evidence as incomplete. |
| Throughput | Hold further scaling if effective tok/s drops more than **5%** below a matched warm reference. Inspect the phase breakdown and cache state. With no matched reference, record a baseline. Compare only like-for-like shapes, data, precision, snapshots, profiling and logging. |
| Promotion | Require all correctness checks, stable memory and a reproducible median gain **above 5%** across at least three separately approved warm runs per finalist. Differences within 5% are inconclusive. |

The report recommends an initial **18 GiB reserved-memory** stop for
unqualified shapes. Use this earlier limit for first capacity diagnostics.
The 22 GiB guard is a hard outer limit. Keep allocator reservations, OS
dedicated usage and shared memory separate. They overlap and must never be
added together.

## Arm 0 - Vulkan capabilities and GEMM ceiling

**Probe.** This command selects Vulkan `DiscreteGpu(0)` directly.

```powershell
& $exe probe
```

Record identity, settings, support for F32, Flex32, F16, BF16, I32 and I64,
and any pool counters. Require the intended GPU and F16 support. Report the
probe and wait for separate approval for the GEMM benchmark.

**GEMM.** Repeat the idle-card check before running this command.

```powershell
& $exe bench
```

[bench.rs](src/bench.rs) repeats the probe, skips unsupported dtypes and
times five `(M, K, N)` cases for each supported floating-point dtype.
Each case uses four warmup iterations followed by a synchronized timed block.

| M | K | N | Timed iterations |
|---:|---:|---:|---:|
| 2,048 | 2,048 | 2,048 | 30 |
| 4,096 | 4,096 | 4,096 | 30 |
| 16,384 | 256 | 768 | 30 |
| 16,384 | 256 | 16,384 | 10 |
| 8,192 | 768 | 2,304 | 30 |

Record warmup ms, ms/op and TFLOP/s by shape and dtype. Require finite,
positive F16 timings. The largest observed F16 rate is the GEMM ceiling for
this run. The report's **45.38 TFLOP/s** is a historical cooperative-matrix
reference. F16 dtype support alone cannot establish WMMA dispatch. Claim
WMMA only with evidence of a compatible cooperative-matrix configuration
and the selected kernel. Record acceleration as unverified otherwise.

## Arm 1 - Arena25M Base

Use the full model with synthetic data, Kora optimizer, Arena cosine
schedule, CE chunks of 512 and a fixed submission limit of 32. Keep
curriculum, SWA, validation and checkpoint I/O off. The remaining training
examples use the same release binary.

```powershell
& $exe train --device vulkan --preset arena25m --arch full --optim kora `
    --precision f16 --schedule cosine --data synthetic --loss-scale 256 `
    --batch 8 --accum 4 --seq 1024 --ce-chunk 512 --tasks-max 32 `
    --steps 12 --warmup 3 --val-batches 0 --profile `
    --log-dir runs/arm1-base --run-name arm1-base
```

Check **25,427,085 stored / 13,630,605 active** and `vstack=false`.
Each step covers `8 * 4 * 1024 = 32,768` tokens. Timing covers steps 4-12,
or **294,912 effective tokens** across nine updates. Timing warmup and
learning-rate warmup are independent. In this cosine schedule step 4 still
belongs to the optimizer warmup.

### Reading the training profile

[train.rs](src/train.rs) synchronizes at the end of warmup and again at the
end of training. Use the single elapsed `wall_s` between those boundaries.
Record both `attempted_tokens / wall_s` and **`effective_tokens / wall_s`**.
The latter is the steady sync-to-sync rate. F16 overflow halves the scale
and retries the same batch. A retry increases attempted tokens in the
measured window. The final `overflow_retries` counter also covers warmup.

Record the four printed means in ms per update and their shares.

| Stage | Included work |
|---|---|
| `Data+Layout` | Batch fetch, target counts and document layouts across the microbatches |
| `Fwd+CopyCE` | Model forward, DualCopyDoc, Witness, chunked cross-entropy and regularization |
| `Bwd+Accum` | Loss weighting, backward, gradient accumulation and usage totals |
| `Optim+Commit` | Unscale and finite checks, clipping, optimizer updates, load and gate updates, optional SWA recording |

Stage percentages use the sum of the four timed regions. Logging and other
work can make that sum differ from wall time. `--profile` serializes phases.
For a sustained rate, request a separate run of the same configuration
without `--profile`, with `--steps 40 --warmup 10` and a new log directory.
Report its six synchronized five-step windows, median and range separately
from the short profile. Exclude runs with tuning in the steady window.

With profiling enabled, `PoolStats` samples after initialization, layout,
forward, backward, optimizer and final synchronization when the backend
exposes counters. Save `Memory pool sampled peaks` with `bytes_in_use`,
`bytes_reserved`, `number_allocs` and `samples`. The maxima are independent
and can miss transient allocations. Record missing counters as unavailable.
Use the OS high-water mark to assess physical VRAM, including any later
candidate evaluation.

## Arm 2 - Arena25M V_Stack

Keep the Base settings and add `--vstack`. This isolates the cost of the
Wave 14/15 stack. Use a distinct run directory.

```powershell
& $exe train --device vulkan --preset arena25m --arch full --optim kora --vstack `
    --precision f16 --schedule cosine --data synthetic --loss-scale 256 `
    --batch 8 --accum 4 --seq 1024 --ce-chunk 512 --tasks-max 32 `
    --steps 12 --warmup 3 --val-batches 0 --profile `
    --log-dir runs/arm2-vstack --run-name arm2-vstack
```

Require `vstack=true`, the same census as Base and 294,912 steady effective
tokens. Report `100 * (vstack_ms / base_ms - 1)` for step-time overhead,
the change in each phase, `vstack_tok_s / base_tok_s` and peak memory deltas.
Use each model's own baseline for subsequent regression checks.

### Separate Tri-SWA verification

After reporting the isolated result, obtain fresh approval for this check.
It uses synthetic training with a fixed held-out probe from the Arena cache.
Confirm `KORA_CACHE_DIR` resolves to the matching tokenizer and validation
shards before launch.

```powershell
& $exe train --device vulkan --preset arena25m --arch full --optim kora --vstack `
    --precision f16 --schedule cosine --data synthetic --loss-scale 256 `
    --batch 8 --accum 4 --seq 1024 --ce-chunk 512 --tasks-max 32 `
    --steps 12 --warmup 3 --val-batches 0 --profile --tri-swa `
    --eval-4domain --eval-mode probe --eval-windows 4 --eval-batch 2 `
    --log-dir runs/arm2-tri-swa --run-name arm2-tri-swa
```

Require a `tri_swa` selection line. Check `eval.jsonl` for the initial
`raw` evaluation at step 0 and three finite step-12 scores for `raw`,
`tri_linear` and `tri_quad`. At step 12 the candidate with the lowest
`mix_bpb` must match `summary.json`'s `final_bpb`. Ties keep the earlier
candidate in the order shown. Use the JSON values for close decisions.
Snapshot recording affects `Optim+Commit`. Candidate scoring occurs after
the measured loop. Exclude this run from the Base overhead comparison.
Synthetic training only tests the selection mechanism.

## Arm 3 - Flagship 510M-A160M at 4K

**Capacity check only.** Check evidence from smaller, separately approved
1K and 2K profiles before attempting 4K. Require headroom through backward,
accumulation and the first optimizer state allocation. `--grad-ckpt` now
activates exact layer-wise activation checkpointing ([src/remat.rs](src/remat.rs),
replaying 1 of 14 blocks at a time) paired with analytical `O(ce_chunk)`
Copy-CE ([src/copy.rs](src/copy.rs)).

`estimate-vram` models **14.48 GiB** for `accum=1` and **16.67 GiB** for
`accum=4` or `accum=8` with `ce-chunk=1024` (compared to `41.02 GiB` without
`--grad-ckpt`), including a 15% allocator reserve. Actual Vulkan allocator
fragmentation and driver peaks still require direct measurement. Stop scaling
at the lower of the OS budget and the roadmap's 20,000,000,000-byte
dedicated-memory limit (18.63 GiB).

```powershell
& $exe train --device vulkan --preset flagship510m --arch full --optim kora `
    --precision f16 --schedule wsd --loss-scale 256 --grad-ckpt `
    --batch 1 --accum 4 --seq 4096 --ce-chunk 1024 --data synthetic `
    --steps 6 --warmup 2 --val-batches 0 --tasks-max 32 --profile `
    --log-dir runs/arm3-flagship-4k --run-name arm3-flagship-4k
```

Require **510,419,501 stored / 160,064,045 active**. The four measured
updates cover `4 * 16,384 = 65,536` effective tokens. Report the first
update and steady peaks separately when observable. Report physical
headroom as `24 GiB - peak OS dedicated GiB`, plus the sampled live and
reserved peaks. A completed run with paging, retries or exhausted headroom
fails qualification. Investigate memory retention before any larger run.

## Arm 4 - Cached and full-prefix decoding

Compare [KoraKvCache](src/kv_cache.rs) via `KvCachedGenerator` with
[uncached KoraGenerator](src/generate.rs). Use one frozen Arena25M Base
checkpoint, its matching tokenizer, batch one, F16, greedy decoding and
seed 4829. Set `--seq 2048` for all cases. Here `T` counts **prompt tokens
including BOS**, independent of the context limit. Use a single document
without internal BOS. Leave space for 33 generated tokens so that eviction
cannot trigger a fresh prefill.

| T | Cached configuration | Full-prefix configuration | Record for each pair |
|---:|---|---|---|
| 64 | `--kv-cache` | `--no-kv-cache` | Output agreement, tok/s and speedup |
| 256 | `--kv-cache` | `--no-kv-cache` | Output agreement, tok/s and speedup |
| 1024 | `--kv-cache` | `--no-kv-cache` | Output agreement, tok/s and speedup |

Each of the six cells needs a separate approval and a fresh server process.
Replace the example checkpoint and tokenizer with matching inputs. Launch
only the approved cell. For the uncached cell replace `--kv-cache` with
`--no-kv-cache`.

```powershell
& $exe serve --device vulkan --preset arena25m --precision f16 --seq 2048 `
    --ckpt models/arena25m.kbin --tokenizer models/tokenizer.json `
    --kv-cache --bind 127.0.0.1:8080
```

From a CPU client, send one non-streaming request at a time for that cell.
Use a pre-tokenized length check on the prompt text and verify
`usage.prompt_tokens` in every response. The example uses the 64-token
prompt. Preserve whitespace and use the same text in both modes.

```powershell
$promptText = Get-Content -Raw -Encoding UTF8 -LiteralPath 'prompts/t64.txt'
$body = @{
    prompt = $promptText
    temperature = 0
    seed = 4829
    max_tokens = 33
    stream = $false
} | ConvertTo-Json -Compress
$reply = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/v1/completions' `
    -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$reply | ConvertTo-Json -Depth 6
```

Warm the approved shape separately from timing. Check `usage.completion_tokens`,
`choices[0].finish_reason`, generated text and `kora.mean_copy_weight`. Reject
early stops and divergent greedy outputs. Stop the server after this cell
and confirm it has exited before reporting and requesting the next cell.

**Separate prefill from decode.** The server's `kora.tok_per_sec` includes
prompt processing, and the server retains its KV cache across requests with
shared prefixes. For a CLI estimate, restart the server (or use distinct
prompts that do not share a cached prefix) between the one-token and 33-token
requests so the 33-token call cannot reuse the 1-token prompt state.
Let `s(N) = N / kora.tok_per_sec` for each response. Report the observed
33-token rate and the estimated decode rate `32 / (s(33) - s(1))` separately.
Discard nonpositive differences or reused prompt state. The estimate can
be noisy for long prompts.

For a direct decode measurement, use the library with fixed token IDs.
Precompute the same 32 continuation IDs for both paths. Warm each shape
outside the timer, reset the cache and prefill the T-token prompt. On the
uncached path score the initial prefix once. Synchronize before timing.
For each continuation ID, time `decode_step` on the cached path or append
the ID and call `KoraGenerator::next_token_probs` with `amp_f16=true` on
the uncached path. Both return the next-token distribution and copy weight
to the host. Synchronize after all 32 calls. Report `32 / elapsed_seconds`
and `cached_tok_s / uncached_tok_s` at each T. Keep identical inputs,
check finite probabilities and matching greedy IDs, and report any numeric
drift. Ordinary cached attention and copy scoring grow as `O(T)` per step.
Measure the speedup at each length before drawing a scaling conclusion.

## Telemetry and reporting

With `train --log-dir runs/arm1-base --run-name arm1-base` the trainer
writes directly into the specified directory. JSONL files append, so use
a new directory even for a repeat. The run name labels the data and charts.

```text
runs/arm1-base/
  config.json
  metrics.jsonl
  eval.jsonl
  summary.json
  bpb_curve_dark.svg
  bpb_curve_light.svg
```

| Artifact | Interpretation |
|---|---|
| `config.json` | Run name, preset, architecture, schedule, resolved precision, seed, shapes, timing and evaluation settings |
| `metrics.jsonl` | Step, phase, tokens seen, mixture and base NLL, BPB, regularizer, step ms, tok/s, learning rate, AMP scale and four ZClip norms |
| `eval.jsonl` | Four-domain BPB, copy gains and candidate names. Empty without four-domain evaluation, including ordinary `--val-batches` runs. |
| `summary.json` | Final step and cumulative tokens, steady `elapsed_secs` and `avg_tok_per_sec`, `final_bpb` and `best_eval`. Without validation, final BPB comes from the last training metric. |
| `bpb_curve_dark.svg` and `bpb_curve_light.svg` | Training BPB in both themes. `plot-run` can render an EMA version in a separate directory. |

Keep stdout and stderr separately with the run record. Include the exact
flags, binary and driver identity, cache state, warmup cost, measured wall
time, attempted and effective rates, retries, phase timings, sampled pool
peaks and OS memory readings. Capture the probe, GEMM table or decode
responses separately for non-training arms. Record the decision and any
abort reason. **Stop after reporting each result.**
