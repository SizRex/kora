# Kora-MoE Arena | Track B, Step 14

This package tests whether extra routed capacity improves a B3 decoder at equal tokens **and** equal elapsed time. The primary comparison is M1 minus M0. M2 tests the same stored capacity with less active work. M3 tests the same total capacity as M1 with every FFN unit active. Lower bits per byte (BPB) is better.

**Scope of the evidence.** The release is an offline CPU systems audit using generated examples. No training corpus, model checkpoint, credentials or measured GPU results are included. A dense 250M versus sparse 500M-A160M decision requires paired G4 runs. Synthetic BPB and CPU timings cannot establish that decision.

## Exact budgets

| Contender | Stored parameters | Active parameters | Main matrix + Canon FLOPs/token | Training matrix FLOPs/token | BF16 KV |
|---|---:|---:|---:|---:|---:|
| M0_Dense_60M | 60,310,672 | 60,310,672 | 119,924,866 | 471,677,318 | 13.25 MiB |
| M1_MoE_107M_A60M | 107,496,592 | 60,310,672 | 119,924,866 | 471,677,318 | 13.25 MiB |
| M2_MoE_60M_A48M | 60,310,672 | 48,514,192 | 96,331,906 | 400,898,438 | 13.25 MiB |
| M3_Dense_107M | 107,496,592 | 107,496,592 | 214,296,706 | 754,792,838 | 13.25 MiB |

All models share 12 layers of width 512, GQA 8/4 with head size 64, per-head Q/K RMSNorm, full RoPE base 50,000, two mHC streams, 24 BOS-aware Canon filters, gated attention and ReLU2 FFNs. Static Engram reads are at L1/L10, and LatinXOR product keys read one shared semantic bank at L3/L6/L9. Each model retains DepthRoute, CopyDoc with Witness and detached ConfidenceGuard, one tied SwiGLU MTP draft and a 16,384-token output vocabulary. The extra embedding row is input-only BOS. Layer indices start at zero.

| Arm | Dense or shared FFN widths | Routed FFN widths |
|---|---|---|
| M0 | 2,304 at L0..7 and 2,256 at L8..11 | None |
| M1 | M0 outside L2..9. Shared 1,152 at L2..7, 1,104 at L8, 1,056 at L9 | 12 x 576 at each of eight sites, top 2 |
| M2 | M0 outside L2..9. Shared 576 at L2..7, 528 at L8, 480 at L9 | 12 x 144 at each of eight sites, top 2 |
| M3 | 6,144 at L0..7 and 6,096 at L8..11 | None |

M3 distributes 47,185,920 extra parameters evenly as 3,840 extra units in every layer. Each sparse arm pays for eight bias-free 512-to-12 routers with 48 ReLU2 units at L9. M1 and M2 leave respectively 47,185,920 and 11,796,480 routed weights inactive per token. Active count includes the complete static and semantic tables plus the 3,672,704 draft parameters. It is an accounting convention and overstates physical weight traffic.

[The cost ledger](costs.csv) includes independent PyTorch `FlopCounterMode` measurements at batch one and T=1,024 for the selected paths and a separate all-expert census. Two operations per MAC, dense square QK and AV, and the tied output head are counted. The four-tap Canon stencil contributes 98,304 equivalent FLOPs separately. M2 saves 19.67% main matrix-plus-Canon work. Training matrices include backward, the 26,214,400-FLOP draft forward and both tiled CE replays. Routing comparisons, nonlinearities, optimizer work and physical padding are outside these matrix counts. The ledger reports Muon work per update. The runtime logs padding and discarded attempts separately.

Actual BF16 allocations total 13,893,632 bytes at 1,024 positions. This comprises 12 MiB of trunk KV, 1 MiB of draft KV and 0.25 MiB of pointer KV. The 144 KiB FP32 Canon ring, token IDs, transaction scratch and stream snapshot are separate. No unrounded KV shadow is kept.

## Run the assigned G4 experiment

Only `--execute` enables transport. The local driver checks the CPU audit and package hashes. Set the two variables for an existing idle G4 session. Its verified `bytejepa-frontier-1` generation for the requested byte budget must already exist in `/content/shared_cache_v7`. The pilot has no corpus download fallback. The remote supervisor can install missing NumPy, tokenizers and Matplotlib packages.

```powershell
$ConfigPath = Read-Host "Existing session configuration path"
$SessionId = Read-Host "Existing idle G4 session ID"
$Driver = ".\run_v10_kora_moe.py"
$Common = @("--execute", "--keep-forever", "--config", $ConfigPath, "--session", $SessionId,
            "--batch", "12", "--compile", "--dispatch", "auto",
            "--reuse-data-from", "/content/shared_cache_v7")
python -B -u $Driver @Common --tag arena_v10_256_s4829 --models M0 M1 M2 M3 --mib 256 --seed 4829
```

Run the second seed only after the first job finishes. Reverse the order to expose timing and warm-cache effects. Analyze downloaded archives locally.

```powershell
python -B -u $Driver @Common --tag arena_v10_256_s9059 --models M3 M2 M1 M0 --mib 256 --seed 9059
python -B .\v10_compare.py .\run_arena_v10_256_s4829 .\run_arena_v10_256_s9059 --output .\paired_256.json
```

For a larger confirmatory pair, keep the 512 MiB runs separate from the 256 MiB analysis.

```powershell
python -B -u $Driver @Common --tag arena_v10_512_s4829 --models M0 M1 --mib 512 --seed 4829
python -B -u $Driver @Common --tag arena_v10_512_s9059 --models M1 M0 --mib 512 --seed 9059
python -B .\v10_compare.py .\run_arena_v10_512_s4829 .\run_arena_v10_512_s9059 --output .\paired_512.json
```

Reattach to an existing job by tag after a disconnect.

```powershell
python -B -u $Driver @Common --resume arena_v10_256_s4829
```

**The assigned session remains billable after completion.** The driver resolves `colab` on PATH and permits only status, upload, exec and download. A fresh launch requires one RTX PRO 6000 Blackwell device, activity from 0 to 5 percent, 0 to 2,500 MiB allocated and no foreign compute PID. The idle notebook's own PID is exempt. The guard runs before upload and again under a lock before the atomic directory claim. The driver waits three seconds after upload and retries lost read-only probes four times. Heartbeats run every 300 seconds. A lost launch acknowledgement triggers an existence check. Launch is never replayed. Resume polls and downloads without uploading or relaunching. It cannot restore a destroyed runtime.

### Read the results

Each `run_<tag>` directory receives event logs, atomic progress snapshots and a checked `compact.zip`. It contains state, manifest, costs, results, bootstrap and six pairs of English PNGs. The plot families are `v10_learning_curve`, `v10_bpb`, `v10_efficiency`, `v10_moe_health`, `v10_draft` and `v10_benchmarks`. Each has a light and a GitHub dark `_dark.png` version.

* Use full held-out Mix BPB at the matched token count. Mix is 45% English, 30% Cosmo and 25% code. Wiki remains separate. Repeat-rare targets repeat within a document outside the most frequent fifth of the training vocabulary. The bootstrap uses 5,000 paired within-domain document resamples. It estimates document variability at one training seed.
* `train.validation` stores the untrained baseline and 20 evenly spaced update checkpoints. Both axes use the same SHA-256-identified held-out prefixes, up to eight documents per domain and 512 tokens each. `train.history` records every update, cumulative valid targets, loss, gradient norm and synchronized elapsed seconds. The wall clock starts before preflight and includes compilation, retries, updates, callbacks and fixed probes. It excludes shared data loading, model construction and final evaluation. `tok_s` excludes warmup and probes. `all_tok_s` uses elapsed time. Long runs store the first three complete 100-update windows after 20 warmup steps in `train.timing_windows`, with median and p95 step time, optimizer share, retries and valid throughput.
* `v10_compare.py` reports all available paired contrasts, including M1 minus M3. It rejects duplicate seeds, mismatched data, model sets, schedules within a seed, hardware, precision, dispatch, token budgets, source hashes and probes. The default time is the last common observed second for each pair across seeds. Use `--seconds` for a prespecified common time. It keeps both interpolation brackets and the last observed score, with no extrapolation. For a common fixed billing rate, supply `--cu-per-hour` with the actual rate, optionally with `--cu` instead of `--seconds`. CU estimates cover the defined training clock. The driver does not query usage or assume a price.
* A negative delta favors the first arm. Inspect per-seed deltas, mean and sample SD, the last-observation sensitivity check, rare and domain scores, health flags and draft acceptance. `replicated_both_axes` requires at least two seeds, negative full Mix and time-matched probe deltas on every seed, and no health flags. This is a screening rule. Recheck at 512 MiB before a flagship allocation. ARC, HellaSwag, PIQA and LAMBADA measure accuracy. HumanEval and MBPP report reference continuation BPB.

## Routing and reliability

The exact post-Canon FFN input drives one shared expert and a FP32 router. Two successive first-maximum selections on detached logits plus the load bias give distinct IDs with lower-index tie breaking. Differentiable weights use a softmax of the two original logits. Add twice the weighted sum to the shared output. The small nonzero router uses standard deviation 0.001. The shared input uses the B3 prefix. Routed input matrices use independent fan-in initialization. Scale the B3 down-projection standard deviation by `sqrt(B3_width / active_FFN_width)` across changed FFNs. The audit measures initial RMS on common normalized inputs.

For each layer, count only the two assignments per valid non-BOS target. With `D=sum(c)`, update once after Muon and AdamW succeed.

```text
r   = clip(12*c/D - 1, -1, 4)
ema = 0.85*ema + 0.15*r
b1  = bias - 0.025*tanh(2*ema)
bias = clip(b1 - mean(b1), -6, 6)
```

Empty, skipped, failed, evaluation and speculative passes leave the controller unchanged. Both buffers are persistent. There is no auxiliary balance loss. The loss is main plus 0.08 base-head anchor plus 0.30 draft. Training uses the B3 z-loss, global clipping at 1, warmup and cosine decay to a 10% floor. Muon applies five polar iterations and tall-matrix scaling separately to each physical matrix. Zero-hit experts receive dense zero gradients, momentum and decay. Routers use AdamW. The full optimizer and model state-dict round trip is tested independently of driver reattachment.

`--dispatch auto` uses [PyTorch grouped_mm](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.grouped_mm.html) only after a CUDA BF16 qualification for the real expert shape. It tests independent per-expert linears against grouped forward, input gradients and both weight gradients on balanced, collapsed and uneven loads. Compiled jobs must also pass Inductor backward. The limit is 2% relative L2 with finite values and exactly zero empty-expert gradients. Inputs are row-major, weights transposed and cumulative int32 group ends aligned to 16. Empty experts receive zero dummy rows. A masked unused tail keeps the final offset strictly inside the operand.

If qualification fails on a healthy device, auto uses padded BMM. Explicit `--dispatch grouped` fails closed. `--dispatch padded` forces BMM. `--dispatch exact --no-compile` uses sorted ragged linears. At 12 x 1,024, the initial BMM bucket is 2,560 rows per expert. Overflow invalidates the entire candidate before backward. Replay uses exact linears with the same dropout draws, RNG state and controller snapshot. Two overflows within 32 updates switch subsequent BMM steps to fixed tiles. At 12 x 1,024 this uses 59 blocks of 512 rows for 24,576 assignments, at most 22.92% padding on accepted tiled steps even under complete collapse. An expert can own several blocks. Their weight gradients accumulate at the original expert. The extra weight gathers and any recompile still count toward elapsed time. All accepted updates retain every assignment. Inspect `train.dispatch` and `train.moe_health` for qualification, backend, capacity, physical rows, retries, per-layer counts, max/mean load, CV, entropy-effective experts, dead experts, score margins, RMS, final bias, EMA and per-domain probe loads. Churn measures the fraction of selected experts replaced at the same probe positions. A dead expert after warmup or 20 consecutive post-warmup steps over 2x mean load flags the arm for review.

## Reproduce the offline audit

Use two Python 3.12 environments in the same project directory. A fresh clone needs the separate grouped matrix multiplication report before the pinned 2.8 environment can package the CPU evidence. On Windows, native_cpu.cmd needs the x64 MSVC C++ tools. A complete extracted CPU package already includes both reports.

```powershell
py -3.12 -m venv .cpu214
$Grouped = ".\.cpu214\Scripts\python.exe"
& $Grouped -m pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.14.1+cpu" "numpy==2.2.6" "matplotlib==3.10.0" "tokenizers==0.22.2" "pillow==11.1.0"
& $Grouped -B -u .\check_v10_torch214.py
if ($LASTEXITCODE -ne 0) { throw "Grouped CPU checks failed" }

py -3.12 -m venv .cpu28
$CPU = ".\.cpu28\Scripts\python.exe"
& $CPU -m pip install -r .\requirements-cpu.txt
.\native_cpu.cmd $CPU
if ($LASTEXITCODE -ne 0) { throw "Native checks failed" }
& $CPU -B -u .\check_v10_cpu.py --threads 5 --require-native --require-torch214 --package
& $CPU -B .\run_v10_kora_moe.py --models M0 M1 M2 M3 --mib 256 --seed 4829 --compile
```

The last command is a local dry run. The main CPU audit blocks sockets and child processes. Native Inductor runs separately with the local compiler. `audit.json` records full-context FLOP and storage checks, isolation, cache transactions, optimizer coverage, oracle errors, dispatch faults, data and driver tests. [b3_manifest.json](b3_manifest.json) pins the archived B3 CPU ZIP and two independent single-thread seeds by hashes of all state entries, raw logits, hidden states, draft logits, log probabilities, semantic addresses and training loss. Exact fingerprints depend on the pinned CPU build and numerical backend. The old release is never loaded at runtime.

The public API report (`torch214.json`) uses the real PyTorch 2.14.1+cpu `F.grouped_mm` with both expert widths, BF16 and FP32 master parameters, and up to 24,576 assignments per site. The second release environment runs [check_v10_torch214.py](check_v10_torch214.py) with that CPU wheel and the same other dependencies. It compares forward, dX and both weight gradients on balanced, collapsed and uneven layouts, then checks routing and router gradients in eager FP32, eager BF16 and compiled BF16. The report also compares full sparse models with all-expert evaluation in FP32, measures compiled grouped versus tiled gradients in BF16 and includes a dense eager-versus-compiled BF16 control. Mixed-precision training gradients can differ by rounding. The full-model BF16 limit is 2% relative L2. The FP32 and cache tests use absolute tolerances. To refresh it, run `python -B -u check_v10_torch214.py` there and return to the pinned 2.8 CPU environment before packaging.

The tests cover actual two-row dispatch and gradients as well as deterministic CPU inference. CPU reference scoring uses consistent per-row BLAS shapes, higher-precision reductions for sparse and BF16 cache references, and stable address handling. The BF16 test compares matching per-write rounding across partitions. The primary FP32 and rounded BF16 caches are audited separately. [check_v10_grouped.py](check_v10_grouped.py) uses a strict CPU ABI stand-in with a poisoned ignored tail. Only the assigned G4 can qualify the actual CUDA kernel.

The 80 full-size 1,024-position optimizer steps and 12 additional two-seed M0/M1 updates use synthetic data. See the generated learning curves (`synthetic/v10_learning_curve.png`), routing health (`synthetic/v10_moe_health_dark.png`), per-arm results (`synthetic/results.json`) and paired replication (`synthetic/replication.json`). These fixtures demonstrate the reporting protocol only. Synthetic rows cannot trigger the replicated screening flag.

The ZIP is flat except for `synthetic/`. `SHA256SUMS.txt` covers all archive members except itself. The adjacent `.zip.sha256` file covers the ZIP. Verify the extracted payload in PowerShell.

```powershell
Get-Content .\SHA256SUMS.txt | ForEach-Object {
    $Expected, $File = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash -ne $Expected) {
        throw "Checksum mismatch for $File"
    }
}
```
