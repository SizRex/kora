# Step 17 | Kora v3-MoE Grand Unified Freeze Arena (E0-E4)

This CPU release packages five controlled ablations for one existing G4 session. The central comparisons are E1 minus E0 for the optimizer and positional encoding, then E2, E3 and E4 against E1 for the online memory, sliding windows and joint draft. Lower bits per byte (BPB) is better.

**Scope of the evidence.** The generated CPU audit (`audit.json`) uses generated documents, fixed synthetic examples and offline fault injection. It consumed 0 CU. The package contains no corpus, credentials, weights or measured G4 results. G4 throughput, quality and draft acceptance must be measured on the assigned device. Synthetic timings include CPU diagnostics and can overlap other local CPU work.

## Fresh clone

From this directory follow [Reproduce the offline release](#reproduce-the-offline-release) first. The build uses two CPU environments and creates native.json, flex28.json, training.json, synthetic fixtures, audit.json, SHA256SUMS.txt and ByteJEPA-Kora-v3-MoE-Freeze-CPU.zip. The Git tree and v0.1.0 assets do not include this generated CPU package.

## Extracted CPU ZIP or completed build

Extract the full generated ZIP in its own directory, or stay in the completed build directory. Run the offline verifier and preview below before considering an assigned G4. For an unopened archive, pass its path to verify_v11.py with --reproducible.

## Run on an existing G4

Use Python 3.12 from the extracted directory. The local driver and verifier use only the standard library. The assigned, idle RTX PRO 6000 Blackwell session must already have the requested immutable `bytejepa-frontier-1` generation in `/content/shared_cache_v7`. A missing, changed or wrong-budget cache stops the pilot. The pilot has no corpus download path.

Check the release and the two launch configurations offline first. These commands do not call the cloud CLI.

```powershell
python -B .\verify_v11.py
$Driver = ".\run_v11_kora_v3_moe_freeze.py"
$Arena = @("--models", "E0", "E1", "E2", "E3", "E4", "--batch", "12",
           "--compile", "--dispatch", "auto", "--seed", "4829",
           "--reuse-data-from", "/content/shared_cache_v7", "--keep-forever")
python -B -u $Driver @Arena --mib 256 --tag freeze_e0e4_256_s4829
python -B -u $Driver @Arena --mib 512 --tag freeze_e0e4_512_s4829
```

### Paid 256 MiB run

The following commands require the configured `colab` executable on PATH. Only `--execute` enables transport. Use an existing session for which you have the configuration file and session ID.

```powershell
$ConfigPath = Read-Host "Existing session configuration file"
$SessionId = Read-Host "Existing idle G4 session ID"
$Driver = ".\run_v11_kora_v3_moe_freeze.py"
$G4 = @("--execute", "--config", $ConfigPath, "--session", $SessionId,
        "--keep-forever", "--reuse-data-from", "/content/shared_cache_v7",
        "--batch", "12", "--compile", "--dispatch", "auto")
python -B -u $Driver @G4 --models E0 E1 E2 E3 E4 --mib 256 --seed 4829 --tag freeze_e0e4_256_s4829
```

### Paid 512 MiB confirmation

Run sequentially, after the previous run finishes. Keep the same PowerShell variables and use a unique tag.

```powershell
python -B -u $Driver @G4 --models E0 E1 E2 E3 E4 --mib 512 --seed 4829 --tag freeze_e0e4_512_s4829
```

**The existing session stays allocated and may keep incurring charges after completion.** The driver never creates or stops a session. The supervisor can install missing NumPy, tokenizers and Matplotlib packages. It uses the runtime's existing PyTorch. The GPU guard checks exactly one expected device, utilization from 0 to 5 percent, total allocation from 0 to 2,500 MiB, and no foreign compute PID. The current notebook kernel PID alone is exempt. It checks before upload and again under a process lock before claiming the remote directory.

If connectivity drops, reattach by the original tag. The driver polls the existing worker. It never uploads or replays training on resume. A destroyed runtime cannot be restored by reattachment.

```powershell
python -B -u $Driver @G4 --resume freeze_e0e4_256_s4829
```

The local `run_<tag>` directory receives `events.jsonl`, state, validated progress archives and `compact.zip`. The driver allows only status, upload, exec and download. Read-only connection probes retry up to four times. Heartbeats run every 300 seconds. A missing launch acknowledgement triggers a read-only directory check. Each download is checked before replacing a prior good snapshot.

### Compare runs

```powershell
python -B .\v11_compare.py .\run_freeze_e0e4_256_s4829 --output .\paired_256_s4829.json
python -B .\v11_compare.py .\run_freeze_e0e4_512_s4829 --output .\paired_512_s4829.json
```

A second seed in reverse order can reveal order and warm-cache effects. Keep byte budgets separate. The comparator refuses to overwrite an existing report.

```powershell
python -B -u $Driver @G4 --models E4 E3 E2 E1 E0 --mib 256 --seed 9059 --tag freeze_e0e4_256_s9059
python -B .\v11_compare.py .\run_freeze_e0e4_256_s4829 .\run_freeze_e0e4_256_s9059 --output .\paired_256_two_seeds.json
```

## Architecture and measured costs

All five use the archived M1 trunk. There are 12 layers of width 512 with 8 query and 4 KV heads of dimension 64, two mHC streams, 24 BOS-aware CanonConv filters, gated attention and ReLU2 FFNs. L2 through L9 use one shared expert and top-2 of 12 routed experts of width 576. Dense or shared widths are `2304 2304 1152 1152 1152 1152 1152 1152 1104 1056 2256 2256`. DepthRoute, two Static Engram tables, the shared LatinXOR semantic readers at L3/L6/L9 and full-document CopyDoc with Witness and detached ConfidenceGuard stay active. The 16,384 output classes share the embedding matrix. A separate input row represents BOS.

| Arm | Stored | Active | Main matrix + Canon FLOPs/t | Training matrix FLOPs/t | BF16 KV MiB | BF16 online KiB |
|---|---:|---:|---:|---:|---:|---:|
| E0_MoE_Control | 107,496,592 | 60,310,672 | 119,924,866 | 471,677,318 | 13.25 | 0 |
| E1_MoE_DS41_pRoPE | 107,496,592 | 60,310,672 | 119,924,866 | 471,677,318 | 13.25 | 0 |
| E2_MoE_FastWeight | 107,496,592 | 60,310,672 | 120,039,554 | 472,068,998 | 13.25 | 16 |
| E3_MoE_SWA3to1 | 107,496,592 | 60,310,672 | 105,769,090 | 429,209,990 | 6.50 | 0 |
| E4_MoE_NoMTP | 103,823,888 | 56,637,968 | 119,924,866 | 376,256,902 | 12.25 | 0 |

**How to read [costs.csv](costs.csv).** The table uses `window_matrix_plus_conv_token` and `window_train_matrix_token`, two operations per multiply-add, T=1,024 and a T by W rectangle for each local attention layer. The archived `matrix_plus_conv_token` and `train_total_matrix_token` convention bills the full square even when the math-SDPA mask is sparse. The CPU `FlopCounterMode` checks those square products with both selected and all experts. E3's measured dense-reference values are 119,924,866 and 471,677,318. Its local budget saves 14,155,776 main and 42,467,328 training FLOPs per token. The separate `causal_gqa_*` columns count exactly 524,800 legal global and 229,504 legal local edges per layer in a single document. Real FlexAttention tile occupancy depends on document cuts and kernel alignment.

Canonical convolution adds 98,304 equivalent FLOPs to the main column. Training matrices count both gradients and the extra tied-head projection per checkpointed CE backward. The matrix totals exclude nonlinearities, optimizer work, physical padding, comparisons and triangular substitution. E2 adds 114,688 forward and 391,680 training matrix FLOPs, plus 24,192 forward or 48,384 training unit-triangular solve operations. The ledger reports those separately. Active parameters count the whole vocabulary, memory tables, routers and any draft, then exclude 47,185,920 unselected expert weights. Physical traffic varies by routing and batch.

**E0** uses M1's full RoPE, full causal GQA, plain Muon and joint one-token MTP. The archived model sources in `reference/` are byte-preserved for the independent oracle. Their provenance is recorded in [archive.json](reference/archive.json). Two seeds check raw initial state, logits, draft logits, mixture probabilities, semantic addresses, expert routing and every gradient. The 1,024-token case also compares the first optimizer and controller update.

**E1** keeps the original frequency grid and rotates pairs `(j, j+32)` for `j=0..15` in the 12 trunk layers. The remaining 32 channels pass through. The MTP block retains the archive's full rotation. Each expert matrix has an independent polar5 and FP32 row-energy EMA of shape `[12, rows, 1]`. Row normalization preserves each polar norm, then sign-masked CWD shrinks aligned weights exactly once. Q is split into eight 64 by 512 matrices, K into four inside packed KV, and V stays one 256 by 512 matrix. Output and dense/shared FFN matrices use ordinary NorMuon with CWD. The learning-rate peaks are 0.02 for Muon before the tall-matrix correction and 0.0004 for AdamW. The tied vocabulary and two Static Engram tables use balanced Nesterov with beta 0.95, K 11, tau 0.001, epsilon 1e-20, gamma 0.98 and zero decay. Static Engram gets five times the base rate. There is one physical update for the tied input and output. Routers remain on AdamW and bias and normalization vectors have no decay.

**E2** adds D4's pre-write read at L9, using the existing semantic query and output projection. A hard BOS reset clears the carry and prevents that position from writing. The online matrix is `4 x 32 x 64`, or 16,384 bytes in BF16. Training uses segmented 64-token WY tiles. BF16 inference rounds after each serial write. Two staged versions may be needed during verification. The twelve trainable controls replace six redundant FFN input normalization gains at each of L10 and L11, absorbed by the depthwise Canon taps. This reduces the trainable gain width from 512 to 506 at those two FFNs. Each whole ReLU2 hidden unit costs 1,024 weights, so changing the integer hidden width would miss the budget. The main FFN projection shapes remain intact. The 64/64 recall check uses controlled contextual vectors, 16 entities, four heads and 61 orthogonal distractors. It measures the memory mechanism in isolation.

**E3** uses full GQA at zero-based L3, L7 and L11. Nine local layers use `0 <= query - key < 256` intersected with the current document. Two shared FlexAttention BlockMasks cover the packed batch. The joint draft uses the global mask. CopyDoc retains every legal source in the document. The cache holds three 1,024-slot and nine 256-slot K/V views in one slab. Chronological readout materializes at most 255 previous rows per local layer plus the new tile. Staged verifier writes commit only the confirmed prefix, even when a rejected BOS would overwrite a ring boundary. Trunk storage falls from 12 to 5.25 MiB. The global draft adds 1 MiB and CopyDoc adds 0.25 MiB. Total KV savings are 6.75 MiB, or 50.94 percent. Canon's 144 KiB FP32 history, token IDs, diagnostic streams, temporary workspaces and E2's fast state are accounted separately.

**E4** omits the entire 3,672,704-parameter draft, draft CE and draft cache. Its main and anchor objectives remain identical. E4 saves `3 * 26,214,400 + 16,777,216 = 95,420,416` training matrix FLOPs per token, or 20.23 percent. Its draft result is `{"applicable": false, "k": 0}`. Draft plots show unavailable entries. Training work saved does not predict a wall-clock gain.

## Timing, quality and routing

* The clock starts before dispatch qualification and includes compilation, retries, updates, callbacks and fixed validation probes. It excludes shared corpus preparation, model construction and final evaluation. `train.history` stores synchronized elapsed time and valid-target counts at every completed step. Steady `tok_s` excludes warmup and validation. End-to-end `all_tok_s` divides by the full training clock.
* `wall_clock.json` is a synthetic example of the automatically exported E4/E1 comparison. At equal targets, `wall_speedup` is E1 seconds divided by E4 seconds. At the earlier final probe time, `completed_target_ratio` uses the actual number of committed E4 targets divided by committed E1 targets. Fractional updates are never counted. Both bracketing timestamps are retained. The separate BPB estimate interpolates the 21 fixed validation probes only inside observed support and reports the last observed score too. The all-arm time plot uses the earliest finish of the displayed arms, so its cutoff can be earlier than the E4/E1 pair.
* Full held-out Mix is 45 percent English, 30 percent Cosmo and 25 percent code. Wiki remains separate. Rare BPB counts repeated document-local targets outside the most frequent fifth of the vocabulary. The six downstream tasks cover ARC-Easy, HellaSwag, PIQA, LAMBADA, HumanEval and MBPP. The two code tasks use reference continuation BPB without running code.
* The comparator pairs all ten contrasts, checks schedule, source, cache, precision and hardware identity, and rejects duplicate seeds. Use `--seconds` for a common time in range, or specify an actual fixed `--cu-per-hour` with `--cu`. A negative BPB delta favors the candidate. The 5,000 within-domain paired bootstrap draws describe document variability. Check separate training seeds, their sample SD and the health flags before making a freeze decision.
* `--dispatch auto` first qualifies CUDA BF16 grouped GEMM on the real expert shape for uneven, balanced and collapsed loads. Both linear projections, input and weight gradients, zero-hit experts, alignment and the ignored tail are checked. Compiled jobs must pass Inductor backward. The relative L2 limit is 2 percent. A healthy device falls back to fixed dropless tiled BMM if qualification fails. `--dispatch grouped` fails closed. `--dispatch tiled` forces tiles, `--dispatch padded` enables the bounded replay experiment, and `--dispatch exact` requires `--no-compile`. CUDA qualification never derives from CPU results.
* The unbiased FP32 top-two probabilities exclude the load bias. Persistent EMA and bias buffers commit once after a successful optimizer step. Training telemetry includes 96 expert loads, dead experts after warmup, CV, peak load, churn, padding, retries, discarded attempts and dropped assignments. At batch 12, 24,576 assignments fit in 59 fixed 512-row tiles even under complete collapse. Warnings on intentionally repetitive synthetic examples are diagnostics. They cannot establish G4 utilization.

### Offline timing example

For the retained 48-step synthetic fixture, E4 took 243.01 seconds and E1 took 280.03 seconds at 49,152 targets, a 1.15234x wall speedup. At the common 243.01-second probe cutoff E4 had completed 48 updates and E1 had completed 42, or 49,152 versus 43,008 targets. These CPU values illustrate the difference between the two estimators. Only a paired G4 run can measure production outcomes.

The first E0 and E1 runs overlapped CPU compilation. Both 48-step runs were repeated after compilation. The retained timings come from the repeats. Every non-timing field and post-training check matched. The audit records 96 repeated updates separately from the 300 core and 12 paired updates. To compare two local timing passes, keep the earlier synthetic results file and pass its location via `--prior-results` to `check_v11_cpu.py`.

## Numerical evidence

The primary audit (`audit.json`) contains 104 numerical cases plus release, training and driver checks. The archived fingerprints cover 314 state entries and 286 gradient tensors in each M1/E0 case. The largest errors below are absolute unless labeled otherwise.

| CPU check | Observed result |
|---|---:|
| M1/E0 initialization, logits, gradients and first update | Bit-exact |
| E1 main-only vs E4 initial probabilities, loss and all 273 gradients | Bit-exact |
| Independent expert update, maximum weight difference | 3.73e-9 |
| Independent Q/K/V oracle, maximum weight difference | 5.89e-9 |
| Balanced direction vs FP64 Algorithm 1 | 8.38e-7 |
| WY vs serial, exactly representable forward, state and adjoints | 0.0 |
| WY vs serial, randomized FP32 forward, state and adjoints | 3.70e-6 |
| WY vs serial, complete model loss components and gradients | 9.54e-7 |
| E3 prefill vs 1,024 single-token calls | 1.91e-6 |
| E3 prefix transactions across ring boundaries, FP32 and BF16 | 84 of 84, maximum 0.0 |
| Compiled 2.14.1 CPU FlexAttention probability difference | 1.94e-7 |
| Compiled 2.8 CPU FlexAttention training gradient difference | 1.23e-7 |

The native E3 trace swapped two rank positions at L6. All 49,152 address memberships and all expert IDs agreed. Matching each probability to its slot instead of its rank gave a maximum difference of 1.37e-6 for E3. The future and cross-BOS edits still require exact equality of the raw ranks. At query 700 in the long-document adjoint check, the local layer reached keys 445 through 700 and the global layer reached keys 127 through 700. All excluded gradients were zero.

The E2 gate intervention reproduced E1's full output exactly when the read gate was zero. In a 393-position single document, E3 first differed from E1 at zero-based position 256. Inserting a BOS that split the same input into two shorter documents restored exact equality. After training, all five arms retained zero leakage. All twelve E2 control scalars had nonzero gradients at every audited update.

Each 48-step tiled synthetic run flagged a layer that exceeded twice the mean load for 20 or more consecutive steps. The five runs had zero dead experts after warmup and zero drops. Repeated motifs and batch size one make these useful stress cases. Inspect the new G4 health report independently before choosing an architecture.

The public 2.14.1 CPU grouped operator also ran under native Inductor on the pilot's 12,288-token shape. Eager and compiled BF16 forward, input gradients and both projection gradients matched independent linears on uneven, balanced and collapsed loads. Native tiled and padded BMM backward were checked separately. Router and semantic state never commit on a rejected trial.

## Reproduce the offline release

The extracted package is self-contained apart from standard Python dependencies and a local compiler. The provided reports can be verified without compiling. Use the pinned CPU wheel for the main run. On Windows, `native_cpu.cmd` discovers x64 MSVC via vswhere. Build the supplementary 2.8 environment separately. Install dependencies before going offline if required.

```powershell
py -3.12 -m venv .cpu214
$CPU = ".\.cpu214\Scripts\python.exe"
& $CPU -m pip install -r .\requirements-cpu.txt
py -3.12 -m venv .cpu28
$Flex = ".\.cpu28\Scripts\python.exe"
& $Flex -m pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.8.0+cpu" "numpy==2.5.3" "matplotlib==3.10.0" "tokenizers==0.22.2" "pillow==11.1.0"
.\native_cpu.cmd $CPU
& $Flex -B -u .\check_v11_flex28.py
& $CPU -B -u .\audit_training.py --threads 5
& $CPU -B -u .\check_v11_cpu.py --threads 5 --package
& $CPU -B .\verify_v11.py .\ByteJEPA-Kora-v3-MoE-Freeze-CPU.zip --reproducible
```

* `native.json` records full-width, 1,024-token native Inductor inference on every arm with PyTorch 2.14.1 CPU, real FlexAttention and tiled BMM. It checks future and cross-BOS leakage, expert IDs, semantic address membership, aligned slot probabilities and the main and draft outputs. Raw semantic rank permutations are reported separately.
* PyTorch 2.14.1's public CPU FlexAttention API rejects gradients. The main numerical suite therefore checks full-graph AOTAutograd SDPA training plus eager and compiled grouped CPU operators. `flex28.json` separately records full-graph FlexAttention training and backward on PyTorch 2.8.0 CPU. Native CPU inference and this supplementary backward run exercise all five models. Neither certifies a GPU kernel.
* `training.json` binds the synthetic run to the training sources and fixture hashes. Each arm has two independent runs with the production optimizer at B=1, T=1,024. The grouped run (`synthetic/grouped.json`) takes 12 steps and the tiled run (`synthetic/results.json`) takes 48. Each training pack has an uninterrupted span of at least 588 positions. Two reversed E1/E4 seeds add 12 paired steps. The 300 core steps plus 12 extra steps exclude small fault fixtures, compiler probes and the archived parity replay.
* The audit uses local in-process mocks for CLI, GPU status and heartbeat faults. CPU scripts block network use. Native compilation is the only audit phase that allows the local compiler. Reattach to a local interrupted training or numerical run with `--resume` on the corresponding audit script. Reuse requires matching source and fixture identities. No private work directories, environment, compiler caches or source ZIPs are in the release.
* Seven pairs of light and dark 2,160 by 1,215 plots cover validation (`synthetic/v11_bpb.png`), efficiency (`synthetic/v11_efficiency_dark.png`), routing (`synthetic/v11_moe_health.png`), drafting (`synthetic/v11_draft_dark.png`), benchmarks (`synthetic/v11_benchmarks.png`), learning curves (`synthetic/v11_learning_curve_dark.png`) and wall-clock exposure (`synthetic/v11_wall_clock.png`). Every plot declares its evidence type.
* `SHA256SUMS.txt` covers every member except itself. The adjacent `.zip.sha256` covers the release archive. The verifier checks the inventory and hashes, including archived reference modules. To rebuild with identical measured files, run `python -B .\verify_v11.py --repack .\copy.zip` using the same Python and zlib build. A fresh audit records fresh clocks, so its JSON and release digest can change.
