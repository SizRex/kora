# RX 7900 XTX qualification and experiment playbook

**Arena25M Base and V_Stack | Flagship 510M-A160M | Kora v3.1 and v4.0**

Run from the `kora_rs_burn` crate root in a foreground PowerShell session. Use an existing release build. All GPU commands below are **plans requiring individual approval**. Memory estimates, timing projections and proposed promotion thresholds are analytical or prospective. Record actual measurements separately.

| Decision | Required evidence |
|---|---|
| Can this build run on this adapter? | CPU gates, device probe and synchronized GEMMs |
| Can it hold a training step? | Short profiles through backward, first optimizer allocation, steady state and validation |
| Is the training budget justified? | A measured bottleneck, short parity and optimization checks, then sustained performance |
| Does the model improve? | Matched unique targets, raw and selected scores, out-of-domain checks and confirmation |
| Can the result ship? | Separate Flagship post-training, verified image, native CPU target agreement and HTTP streaming |

The [benchmark protocol](../../BENCHMARK_PROTOCOL.md) defines the hardware gates. The [crate guide](../../README.md) lists the prerequisites. Command contracts come from [main.rs](../../src/main.rs), [posttrain_cli.rs](../../src/posttrain_cli.rs) and the delegated [generate parser](../../src/generate.rs). The external native executable has its own [v27 parser](../../../kora_rs_v27/src/main.rs).

## 1. Single-GPU operating rules

### 1.1 Resolve inputs and lock the build

Use a fresh shell. These settings are process-local. Substitute the three input locations here if your layout differs. The Arena cache may point at the parent or the generation itself. Use the generation's tokenizer for Arena. Keep the 32,768-row Flagship tokenizer separate.

```powershell
$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath 'target/release/kora-rs-burn.exe').Path
$env:KORA_CACHE_DIR = (Resolve-Path -LiteralPath '../local_cache_v7').Path
$env:KORA_UNIQUE_MANIFEST = (Resolve-Path -LiteralPath '../kora_data_pipeline/cache_1gib_unique/manifest_1gib_unique.json').Path
Remove-Item -LiteralPath Env:KORA_V27_EXE -ErrorAction SilentlyContinue
$native = '../kora_rs_v27/target/release/kora-rs-v27.exe'
if (Test-Path -LiteralPath $native -PathType Leaf) {
    $env:KORA_V27_EXE = (Resolve-Path -LiteralPath $native).Path
}
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$manifest = Get-Content -Raw -Encoding UTF8 -LiteralPath $env:KORA_UNIQUE_MANIFEST | ConvertFrom-Json
$cache = $env:KORA_CACHE_DIR
$generation = Join-Path $cache ('v1_' + $manifest.base.sha256)
if (Test-Path -LiteralPath $generation -PathType Container) { $cache = $generation }
$env:KORA_CACHE_DIR = $cache
$arenaTok = Join-Path $cache 'tokenizer.json'
$tok510 = '../kora_data_pipeline/tokenizer_510m.json'
function Assert-KoraFiles([string[]]$Paths) {
    foreach ($path in $Paths) {
        if (!(Test-Path -LiteralPath $path -PathType Leaf) -or (Get-Item -LiteralPath $path).Length -eq 0) {
            throw "Missing or empty input $path"
        }
    }
}
function Assert-KoraExit {
    if ($LASTEXITCODE -ne 0) { throw "Native process exited with code $LASTEXITCODE" }
}
Assert-KoraFiles @($exe, $arenaTok, $env:KORA_UNIQUE_MANIFEST)
Get-FileHash -Algorithm SHA256 -LiteralPath @($exe, $arenaTok, $env:KORA_UNIQUE_MANIFEST) |
    Select-Object Hash
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber
Get-Item Env:CUBECL_ENVIRONMENT, Env:CUBECL_AUTOTUNE_LEVEL -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path 'runs' -Force | Out-Null
```

## 5. Phase 3 - Promote, hold or reject v3.1 and v4.0 ablations

The [research index](README.md) describes hypotheses. The names below identify proposed code changes and experiments. None is a new switch in the commands above. Freeze a control, implement one change in a separate build, check parity and requalify it before spending an epoch. Record the decision even for a rejected branch.

### 5.1 Route the measured bottleneck

Paper 11 is the companion implementation blueprint. If it is absent from a checkout, use Section 4 of [Paper 10](10_hardware_aware_rust_cubecl_kora_v4.md) and the [CubeCL roadmap](../../MULTI_BACKEND_AND_CUBECL_ROADMAP.md) for the kernel contracts. Verify each implementation against the current backend before measuring it.

1. **Stop for correctness first.** Any safety failure, nonfinite value, retry, wrong census, cross-document effect, lost assignment, corrupt image or replay divergence blocks promotion. Reproduce on a small deterministic case before changing topology.
2. **Check the measurement.** Compare like shapes, warm caches, identical logs, data, precision, optimizer and snapshot policy. Inspect wall time outside the four synchronized stages. A high `Data+Layout` share or checkpoint stall warrants a loader, layout or I/O investigation before a model change.
3. **Attribute the phase.** The trainer reports aggregate stage times. Confirm kernel attribution with a controlled microbenchmark or additional instrumentation in an independent build. A long forward phase alone cannot distinguish attention, CopyDoc and MoE. Any GPU diagnostic needs its own approval.
4. **Select the smallest relevant experiment.** Let `f` be the phase's fraction of measured wall time and `s` its hypothesized speedup. The ideal overall speedup is `1 / (1 - f + f / s)`. For example, halving a 20% phase yields at most 1.11x before extra overhead. Reject a speed-only plan that cannot clear the time gate.
5. **Confirm without profiling.** Repeat the sustained test in the same regime. Recheck memory, quality and recovery. If no bottleneck is established, retain the control.

| Observed trigger | First experiment and exact paper | Go / no-go evidence |
|---|---|---|
| `Optim+Commit > 20%` after excluding SWA and save effects, expert polar GEMMs dominate | [07 - Polar-Express and optimizer scaling](07_optim_v4_second_order_and_scaling_laws.md). Test the expert polynomial first. Hold averaging fixed. Test Power-EMA separately against Tri-SWA. | Require faster optimization and a sustained gain above 5%. Upper paired 95% delta at most +0.0005 Mix and +0.0010 Wiki or rare. Reject unstable update norms or broken resume. |
| `Fwd+CopyCE` grows sharply with T and QK/PV dominates | [11 - CubeCL kernel blueprints](11_cubecl_011_exact_kernel_blueprints.md), kernel 1 for exact document-causal FlashAttention. Separately test [05 - Windowed-512 with global anchors](05_attention_hybrid_linear_and_rope_v4.md) as a changed receptive field. | Exact path must preserve masks, RoPE, probabilities and gradients. Windowed path needs a measured memory win, upper 95% delta at most +0.001 Mix at 4K and +0.003 each on rare and code, repeated-identifier exact-match lower bound at least -1 percentage point. Reject BOS leakage. |
| Pointer scores and Witness planes dominate forward memory or backward reads | [11 - kernel 4](11_cubecl_011_exact_kernel_blueprints.md) for fused DualCopyDoc and Witness, [10 - hardware design](10_hardware_aware_rust_cubecl_kora_v4.md) for the CE working set, [03 - retrieval and gate calibration](03_copydoc_witness_and_retrieval_head.md) for model changes | Match the dense oracle on ties, previous-row gradients, repeated targets, empty copy mass and document starts. For a gate change require a base-only gain on high-responsibility examples, supported Wiki or code improvement and a Mix upper bound below +0.001. |
| `Bwd+Accum` is Engram-bound, repeated hash IDs serialize scatter | [11 - kernel 3](11_cubecl_011_exact_kernel_blueprints.md) for segmented Engram reduction. [04 - hierarchical lexicon](04_engram_ngrams_and_hierarchical_lexicon.md) for frequency-tiered rows and N3 as separate ablations. | Match FP32 sums on hot rows, untouched rows and collisions. Require a shorter backward and lower total time. Advance tiering only on lower Mix and Wiki at matched lookups and bytes, with rare tokens protected. |
| Expert packing, weight copies or gather/scatter dominate | [11 - kernel 2](11_cubecl_011_exact_kernel_blueprints.md) for compact descriptors. [06 - dropless fine-grained MoE](06_moe_routing_zero_drop_and_granularity.md) for clone diagnostics, 24 x 144 top-4 versus 12 x 288 top-2, then Dynamic-K. | Preserve every assignment, both gate gradients and overloaded-expert behavior. For topology require Mix improvement at least 0.001, paired interval excluding zero, no mean Code or Wiki regression above 0.002 and nonnegative benefit at equal wall time. |
| F16 overflow, inefficient odd-width tiles or poor Q4_0 quality | [10 - RDNA3, Burn and CubeCL](10_hardware_aware_rust_cubecl_kora_v4.md). First isolate casting and squared-activation range. Separately test bounded activation, mod-64 shapes and calibrated rotation. | Hold on any retry. Verify actual stored and active budgets and speed. Require Q4_0 degradation below 0.005 BPB relative to the same FP32 target and validate routing and copy drift. A bounded activation changes the function. |
| Side keys are busy but joint semantic addresses concentrate | [02 - LatinXOR v2 and spectral E2](02_next_gen_sem_bank_and_e2_geometry.md). Measure joint entropy and effective addresses, then test E2 alone before Walsh packing. | Require an upper 95% Mix delta below zero, mean rare and OOD regressions at most +0.002 and training slowdown at most 3%. Entropy improvement alone is insufficient. |
| Stream contrast decays or anchor reads collapse with depth | [01 - mHC topology and depth routing](01_mhc_stream_topology_and_routing.md). Compare three-stream Cayley with current mHC2 and a three-stream stochastic control. Isolate routing in a separate arm. | Require both seeds to improve, mean Mix gain at least 0.0005, favorable paired interval and improvement over the immediate parent control. Reject instability or a cost mismatch. |
| Cached decode still spends most time in serial target calls | [08 - KoraFlash v2 and speculative trees](08_koraflash_speculative_and_mtp_v2.md). Test parameter-free Witness proposals before native MTP-4 or tree verification. | Require identical target IDs, route and cache state on rejection, acceptance, BOS, stop and eviction cases. Seek a paired lower speed bound above 1.05x with p95 latency regression at most 5%. Report acceptance and target calls per emitted token. |
| Stage 4 has few active groups, repeated scratchpad errors or weak multi-step success | [09 - reasoning and Dr.GRPO v2](09_reasoning_rlvr_and_posttrain_architecture.md). Check replay first, then isolate sampling, provenance gates and optional recurrent depth. | Reject any route flip or replay error at least 1e-4. Require a positive lower bound on strict success at matched cost or lower cost with strict success noninferior within 0.5 percentage points. Preserve hard-family coverage. |

### 5.2 Promotion ladder

- **Engineering screen.** For an exact kernel, compare forward, backward, one update and state resume with the unfused reference. Start with maximum absolute error below `1e-5` in FP32 and `2e-3` in F16 on small fixtures, then check the stricter operator-specific contract. Require exact discrete masking and routing decisions. Include ragged lengths, adjacent BOS, tied scores, empty rows and repeated IDs. Report high-water memory through optimizer allocation. Use at least three separately approved warm sustained runs per finalist. Require a median effective throughput gain **above 5%** for a speed claim. Within 5% is inconclusive.
- **Quality screen.** Use the frozen Phase 1 V_Stack run as the research control and Base as the historical comparison. Keep raw-to-raw and identically selected-to-selected results. Record parameters, active work, bytes, valid targets, wall time and peak memory. Include the immediate parent control for a stacked change. Qualify semantic changes against their own declared hypotheses.
- **Independent confirmation.** Screen on seed 4829 and confirm a frozen finalist with a fresh paired control on seed 9059. Recompute the packed epoch length for every new seed before fixing its horizon. The 8,045-step assertion is specific to the pinned geometry and seed. Resample whole paired documents within domains, recompute byte ratios and report the 95% interval, raw per-seed effects and worst domain. Use locked evaluation data after development selection. Resolve multiple comparisons before making a claim.
- **Evidence boundary.** `compare-runs` provides aggregate logged scores and curves. Per-document intervals, rare slices, joint-address entropy, expert similarity, per-kernel attribution and request latency distributions require separate evidence. Missing required evidence means **hold**. A short synthetic pass can authorize the next proposed test only after approval.
- **v3.1 decision.** Advance compatible execution changes first, then individually validated schedule, readout, drafting or post-training changes. Verify old checkpoint loading, export and deployment where applicable. Keep context-changing or optimizer-changing experiments explicitly labeled even when tensor shapes match.
- **v4.0 decision.** Open a separate topology and format track only after matched Arena wins. Recount all stored and active parameters, include added draft costs, retest loader compatibility, rerun the Flagship 1K to 4K ladder and repeat Phase 2 on actual Flagship weights. Hold scale transfer until the trained target meets its own quality and deployment gates.

### 5.3 Report one result and release the card

```text
Arm / approval / build and input hashes / driver / cache state
Exact command and seed / context / microbatch x accumulation / census
Exit and completed step / valid targets / attempted and effective tokens / retries
Warmup and steady wall time / effective tok/s / window median and range
Data+Layout / Fwd+CopyCE / Bwd+Accum / Optim+Commit in ms and percent
Dedicated peak / shared peak / sampled live and reserved / remaining headroom
Raw and selected Mix / EN / Cosmo / Code / Wiki / copy gains / selected candidate
State pointer and log directory / image integrity / replay or decode evidence
Decision and reason / missing evidence / process exited and card released
```

Report unavailable fields explicitly. Stop after the result. A promotion decision never launches the next arm.

Record the source revision, hashes in the order printed, driver, OS, power plan, CubeCL settings including unset values, tuning cache state and idle memory. Hold them fixed across a comparison. Keep absolute paths and process command lines out of shared logs. `KORA_V27_EXE` is optional until the native gate. An empty value can still enable an optional interop test, so remove a stale variable. Vulkan uses `DiscreteGpu(0)` directly. HIP, ROCm and CUDA visibility variables cannot isolate it.

Require a warning-free release build and passing library and integration results for that revision. Verify all five fixtures, since missing fixtures can skip integration coverage. Run the following CPU checks before any Vulkan launch.

```powershell
Assert-KoraFiles @(
    'artifacts/mini_510m_ref.kbin', 'artifacts/mini_510m_optim2_ref.kbin',
    'artifacts/mini_510m_step1_debug.kbin', 'artifacts/mini_vstack_ref.kbin',
    'artifacts/mini_koraflash_ref.kbin'
)
& $exe audit
Assert-KoraExit
& $exe parity
Assert-KoraExit
& $exe optim-parity
Assert-KoraExit
& $exe vstack-parity
Assert-KoraExit
& $exe koraflash-parity
Assert-KoraExit
```

### 1.2 Enforce one approval per process

Define this guard once. Each GPU block calls it just before launch. The process list identifies owners. Independently inspect the GPU engine and dedicated/shared memory columns in Task Manager. Confirm the RX 7900 XTX is discrete adapter zero, the card is idle, no game, compute job or profiler competes, and the OS budget is adequate. Defer on uncertainty. Only enter the displayed tag after **explicit approval for this exact configuration**. A local confirmation records that decision. It cannot grant permission.

```powershell
function Invoke-KoraArm([string]$Tag, [scriptblock]$Launch) {
    if ($Tag -notmatch '^[a-z0-9-]+$') { throw 'Invalid run tag' }
    $dir = Join-Path 'runs' $Tag
    if (Test-Path -LiteralPath $dir) { throw "Use a fresh tag and matching output paths for $Tag" }
    $processes = Get-CimInstance Win32_Process
    $processes | Select-Object ProcessId, Name | Sort-Object Name | Format-Table -AutoSize | Out-Host
    if ($processes.Name -contains 'kora-rs-burn.exe') { throw 'Another Burn process is present' }
    $answer = Read-Host "After explicit approval and an idle GPU check, type $Tag to launch once"
    if ($answer -cne $Tag) { throw 'Launch cancelled' }
    New-Item -ItemType Directory -Path $dir | Out-Null
    & $Launch
    Assert-KoraExit
}
```

Paste **one GPU block only**. Never queue blocks, parallelize them or auto-restart. Keep the job in the foreground and watch memory throughout initialization, tuning, training, saving and evaluation. Preserve stdout and stderr separately, including warnings. After exit, confirm the PID is gone and memory has returned to idle. Report the result and wait for fresh approval before any repeat, changed shape, recovery or server. Stop immediately with Ctrl+C if the user needs the card. Leave failed run directories intact.

### 1.3 Abort and acceptance card

| Signal | Operator action |
|---|---|
| Wrong adapter, missing F16, failed checksum, device loss, driver reset, paging, unbounded growth or a competing workload | Stop immediately. Record the last completed step and the cause. Release the card. |
| First capacity diagnostic | Apply the earlier **18 GiB reserved** stop on unqualified shapes. Begin at microbatch one. Review first-update and steady peaks before increasing it. |
| Physical memory on the 24 GiB board | Stop at the lower of the OS budget and **22 GiB** (22,528 MiB). Keep at least 2 GiB free. Reject a live or reserved peak above the limit. |
| Flagship | Apply a stricter ceiling of **20,000,000,000 bytes** dedicated (about **18.63 GiB**) or the lower OS budget. Obey the earlier diagnostic stop too. |
| F16 pretraining | Start at scale 256. Stop on any nonfinite value, overflow warning, scale reaching 1 or **`overflow_retries != 0`**. Require **`overflow_retries == 0`**, including warmup. The trainer can retry internally. A retried run fails qualification. |
| Timing and output | Require successful exit, exact census, all intended updates, finite losses, positive steady wall time and valid token accounting. Hold scaling for a drop over 5% against a matched warm reference. |

These are manual limits. `estimate-vram` has no runtime enforcement. Record OS peak dedicated and shared bytes separately from allocator `bytes_in_use`, `bytes_reserved`, `number_allocs` and `samples`. The printed pool maxima are sampled independently and can miss transients. Do not sum overlapping counters. Missing counters mean unavailable. Use the stricter observable OS limit if allocator evidence is missing and defer scaling until headroom is established.

## 2. Phase 0 - Hardware bring-up and baselines

### Arm 0a - Identify the Vulkan device

```powershell
Invoke-KoraArm 'p0-probe' {
    & $exe probe
}
```

Record adapter identity, compile target, device settings, F32, Flex32, F16, BF16, I32 and I64 support and memory pools. Require the intended GPU and F16. Report and release it.

### Arm 0b - Establish the GEMM ceiling

```powershell
Invoke-KoraArm 'p0-bench' {
    & $exe bench
}
```

[bench.rs](../../src/bench.rs) probes again. For each supported floating dtype, record warmup ms, ms/op and TFLOP/s for `(M,K,N)` of `(2048,2048,2048)`, `(4096,4096,4096)`, `(16384,256,768)`, `(16384,256,16384)` and `(8192,768,2304)`. Four warmups precede 30 synchronized-block iterations per shape, except 10 for the large vocabulary projection. Require finite positive F16 results and successful checksum readback. Use the best F16 result as a local ceiling. Claim WMMA acceleration only with kernel dispatch evidence.

### Arm 1 - Arena25M Base

First run the CPU planner. For an unknown footprint use the separate batch-one diagnostic below. Recheck intermediate batch sizes individually if headroom is marginal. These diagnostics do not enter the matched comparison.

```powershell
& $exe estimate-vram --preset arena25m --arch full --optim kora --precision f16 `
    --batch 8 --accum 4 --seq 1024 --ce-chunk 512 --vram-gib 18
Assert-KoraExit
```

```powershell
Invoke-KoraArm 'p0-base-b1' {
    & $exe train --device vulkan --preset arena25m --arch full --optim kora `
        --precision f16 --data synthetic --schedule cosine --loss-scale 256 --seed 4829 `
        --batch 1 --accum 4 --seq 1024 --ce-chunk 512 --tasks-max 32 `
        --steps 4 --warmup 1 --val-batches 0 --profile `
        --log-dir runs/p0-base-b1/log --run-name p0-base-b1
}
```

**Short profile.** Keep validation, snapshots, curriculum and checkpoint I/O off. Use the same binary and settings for the corresponding V_Stack profile.

```powershell
Invoke-KoraArm 'p0-base-profile' {
    & $exe train --device vulkan --preset arena25m --arch full --optim kora `
        --precision f16 --data synthetic --schedule cosine --loss-scale 256 --seed 4829 `
        --batch 8 --accum 4 --seq 1024 --ce-chunk 512 --tasks-max 32 `
        --steps 12 --warmup 3 --val-batches 0 --profile `
        --log-dir runs/p0-base-profile/log --run-name p0-base-profile
}
```

Require `vstack=false` and **25,427,085 stored / 13,630,605 active**. At 32,768 tokens per update, steps 4-12 give **294,912** attempted and effective tokens. Timing warmup is separate from the LR schedule. Divide effective tokens by synchronized `wall_s`. Reconcile the four stage means with their sum, allowing for logging outside those regions.

| Profile region | What its time can include |
|---|---|
| `Data+Layout` | Batch fetch, target counts, masks and document layout |
| `Fwd+CopyCE` | Trunk, memory, routing, pointer, Witness, analytical CE and regularization |
| `Bwd+Accum` | Backward, any rematerialization, gradient accumulation and usage totals |
| `Optim+Commit` | Unscaling, finite checks, clipping, optimization, usage and gate updates, optional snapshots |

Investigate the largest avoidable cost using Phase 3. Check dtype, microbatch, submissions and tuning first. Requalify short-run parity and reprofile after any fix. Freeze the resulting binary before committing to sustained timing.

**Sustained Base.** Remove synchronization from profiling. Obtain separate approval.

```powershell
Invoke-KoraArm 'p0-base-steady' {
    & $exe train --device vulkan --preset arena25m --arch full --optim kora `
        --precision f16 --data synthetic --schedule cosine --loss-scale 256 --seed 4829 `
        --batch 8 --accum 4 --seq 1024 --ce-chunk 512 --tasks-max 32 `
        --steps 40 --warmup 10 --val-batches 0 `
        --log-dir runs/p0-base-steady/log --run-name p0-base-steady
}
```

Require 30 measured updates and **983,040** effective tokens. Discard timing if compilation or tuning enters the steady interval. The summary gives the whole interval. Use these six five-step windows to check drift.

```powershell
$windows = @(Get-Content -LiteralPath 'runs/p0-base-steady/log/metrics.jsonl' |
    ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.step -gt 10 })
if (($windows.step -join ',') -ne '15,20,25,30,35,40') { throw 'Incomplete timing windows' }
$rates = @($windows.tok_per_sec | Sort-Object)
[pscustomobject]@{Minimum=$rates[0]; Median=($rates[2]+$rates[3])/2; Maximum=$rates[5]}
```

### Arm 2 - Arena25M V_Stack and Tri-SWA

Qualify an unknown shape with the Arm 1 batch-one diagnostic, adding `--vstack` and using a fresh tag and paths. Compare the next profile only to the 12-step Base profile.

```powershell
Invoke-KoraArm 'p0-stack-profile' {
    & $exe train --device vulkan --preset arena25m --arch full --optim kora --vstack `
        --precision f16 --data synthetic --schedule cosine --loss-scale 256 --seed 4829 `
        --batch 8 --accum 4 --seq 1024 --ce-chunk 512 --tasks-max 32 `
        --steps 12 --warmup 3 --val-batches 0 --profile `
        --log-dir runs/p0-stack-profile/log --run-name p0-stack-profile
}
```

Expect `vstack=true`, the same census and 294,912 effective tokens. Report `100 * (stack_ms / base_ms - 1)`, the effective rate ratio, peak memory difference and each phase delta. If a sustained comparison is needed, use the same 40/10 settings as Base in a separately approved run.

**Tri-SWA probe.** Verify the cache and all validation files first. The training stream is synthetic. Validation uses real held-out document prefixes.

```powershell
Invoke-KoraArm 'p0-stack-tri' {
    & $exe train --device vulkan --preset arena25m --arch full --optim kora --vstack `
        --precision f16 --data synthetic --schedule cosine --loss-scale 256 --seed 4829 `
        --batch 8 --accum 4 --seq 1024 --ce-chunk 512 --tasks-max 32 `
        --steps 12 --warmup 3 --val-batches 0 --profile --tri-swa `
        --eval-4domain --eval-mode probe --eval-windows 4 --eval-batch 2 `
        --log-dir runs/p0-stack-tri/log --run-name p0-stack-tri
}
```

Require a `tri_swa` selection line, step-0 `raw` and step-12 `raw`, `tri_linear` and `tri_quad` in `eval.jsonl`. Match `summary.json`'s `final_bpb` to the smallest unrounded `mix_bpb` at step 12. Ties keep the earlier candidate in the listed order. Snapshot work affects optimizer timing and candidate scoring follows the timed loop. This probe qualifies selection only.

### Arm 3 - Flagship 510M-A160M memory ladder

Capacity only. The local Arena corpus and four-domain evaluator are specific to Arena. Use synthetic data for this ladder. Wave 8 [remat.rs](../../src/remat.rs) replays one of the 14 blocks at a time under `--grad-ckpt`. [copy.rs](../../src/copy.rs) supplies the chunked analytical Copy-CE gradients in both training paths. `--ce-chunk` bounds the CE working set. Attention and pointer storage still depend on context.

Run these **CPU estimates** first. The [planner](../../src/planner.rs) includes a 15% allocator allowance. The protocol's 4K estimates at microbatch one and CE chunk 1,024 are 14.48 GiB at accumulation one and 16.67 GiB at accumulation four or eight with rematerialization. The full-graph reference reaches 41.02 GiB. Never launch that reference on this board.

```powershell
& $exe estimate-vram --preset flagship510m --arch full --optim kora --precision f16 `
    --batch 1 --accum 4 --seq 1024 --ce-chunk 1024 --grad-ckpt --vram-gib 18
Assert-KoraExit
& $exe estimate-vram --preset flagship510m --arch full --optim kora --precision f16 `
    --batch 1 --accum 4 --seq 2048 --ce-chunk 1024 --grad-ckpt --vram-gib 18
Assert-KoraExit
& $exe estimate-vram --preset flagship510m --arch full --optim kora --precision f16 `
    --batch 1 --accum 4 --seq 4096 --ce-chunk 1024 --grad-ckpt --vram-gib 18
Assert-KoraExit
```

**3a, 1K.** Require the correct census, stable reservations through the first optimizer update and four steady updates before reporting.

```powershell
Invoke-KoraArm 'p0-510-1k' {
    & $exe train --device vulkan --preset flagship510m --arch full --optim kora `
        --precision f16 --data synthetic --schedule wsd --loss-scale 256 --seed 4829 `
        --batch 1 --accum 4 --seq 1024 --grad-ckpt --ce-chunk 1024 --tasks-max 32 `
        --steps 6 --warmup 2 --val-batches 0 --profile `
        --log-dir runs/p0-510-1k/log --run-name p0-510-1k
}
```

**3b, 2K.** Only after 1K passes and approval is renewed.

```powershell
Invoke-KoraArm 'p0-510-2k' {
    & $exe train --device vulkan --preset flagship510m --arch full --optim kora `
        --precision f16 --data synthetic --schedule wsd --loss-scale 256 --seed 4829 `
        --batch 1 --accum 4 --seq 2048 --grad-ckpt --ce-chunk 1024 --tasks-max 32 `
        --steps 6 --warmup 2 --val-batches 0 --profile `
        --log-dir runs/p0-510-2k/log --run-name p0-510-2k
}
```

**3c, 4K.** Only after 2K passes and the projected peak still leaves headroom. Obtain fresh approval.

```powershell
Invoke-KoraArm 'p0-510-4k' {
    & $exe train --device vulkan --preset flagship510m --arch full --optim kora `
        --precision f16 --data synthetic --schedule wsd --loss-scale 256 --seed 4829 `
        --batch 1 --accum 4 --seq 4096 --grad-ckpt --ce-chunk 1024 --tasks-max 32 `
        --steps 6 --warmup 2 --val-batches 0 --profile `
        --log-dir runs/p0-510-4k/log --run-name p0-510-4k
}
```

All rungs require **510,419,501 stored / 160,064,045 active**, `grad_ckpt=true` and zero retries. Measured totals are **16,384 / 32,768 / 65,536** tokens at 1K / 2K / 4K. Record initial, first-update, steady and OS peaks where observable. Physical headroom is `24 GiB - peak dedicated GiB`. On a failure, hold the ladder, diagnose allocator retention and replan a smaller shape. An accumulation-one pass cannot clear accumulation four.

### Arm 4 - Cached and full-prefix decode

Use one frozen full Arena Base checkpoint at `models/arena25m.kbin`. If none exists, defer this arm until the Phase 1 Base checkpoint is available, then set `$arenaModel` to that file. Pin the model and tokenizer hashes for all cells. Compare [KoraKvCache](../../src/kv_cache.rs) with [KoraGenerator](../../src/generate.rs) at batch one, F16, greedy, seed 4829, context limit 2,048. `T` counts **prompt tokens including BOS**. Even the longest prompt leaves room for 33 outputs without eviction.

| T | Fresh cached server | Fresh uncached server | Record for each pair |
|---:|---|---|---|
| 64 | `p0-kv-64` | `p0-full-64` | Text agreement, both rates, speedup |
| 256 | `p0-kv-256` | `p0-full-256` | Text agreement, both rates, speedup |
| 1,024 | `p0-kv-1024` | `p0-full-1024` | Text agreement, both rates, speedup |

In terminal A select exactly one cell. Each of the six combinations needs a new approval and server. The first example values select the 64-token cached cell. Change only the two selectors between cells.

```powershell
$arenaModel = 'models/arena25m.kbin'
Assert-KoraFiles @($arenaModel, $arenaTok)
Get-FileHash -LiteralPath @($arenaModel, $arenaTok) -Algorithm SHA256 | Select-Object Hash
$T = 64
$mode = 'kv'
if ($T -notin 64,256,1024 -or $mode -notin 'kv','full') { throw 'Unknown decode cell' }
$cacheFlag = if ($mode -eq 'kv') { '--kv-cache' } else { '--no-kv-cache' }
Invoke-KoraArm "p0-$mode-$T" {
    & $exe serve --device vulkan --preset arena25m --arch full --precision f16 --seq 2048 `
        --ckpt $arenaModel --tokenizer $arenaTok $cacheFlag --bind 127.0.0.1:8080
}
```

In terminal B, from the same directory, set the same `$T` and `$mode`. The pinned v7 tokenizer isolates each digit before ByteLevel BPE. A string of `T - 1` digits plus the server's input-only BOS gives exactly T tokens. Verify every response. Within this **one** approved process, warm the shape, measure one token, replace the cache with a different prompt and measure 33 tokens on the original prompt. This prevents a one-token prefill from contaminating the longer measurement.

```powershell
$ErrorActionPreference = 'Stop'
$T = 64
$mode = 'kv'
$cell = "runs/p0-$mode-$T"
if (!(Test-Path -LiteralPath $cell -PathType Container)) { throw 'Check the server tag' }
if (Test-Path -LiteralPath "$cell/decode.json") { throw 'This decode cell already has a result' }
function Request-KoraDecode([string]$Digit, [int]$Count) {
    $request = @{
        prompt = ($Digit * ($T - 1))
        temperature = 0
        seed = 4829
        max_tokens = $Count
        stream = $false
    } | ConvertTo-Json -Compress
    $reply = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8080/v1/completions' `
        -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($request))
    if ($reply.usage.prompt_tokens -ne $T -or $reply.usage.completion_tokens -ne $Count -or
        $reply.choices[0].finish_reason -ne 'length' -or $reply.kora.tok_per_sec -le 0) {
        throw 'Invalid decode cell or early stop'
    }
    return $reply
}
$null = Request-KoraDecode '8' 33
$one = Request-KoraDecode '7' 1
$null = Request-KoraDecode '9' 1
$many = Request-KoraDecode '7' 33
$deltaSeconds = 33.0 / $many.kora.tok_per_sec - 1.0 / $one.kora.tok_per_sec
if ($deltaSeconds -le 0) { throw 'Unresolved decode interval' }
$result = [pscustomobject]@{
    T = $T
    mode = $mode
    one = $one
    many = $many
    estimated_decode_tps = 32.0 / $deltaSeconds
}
$result | ConvertTo-Json -Depth 10 | Set-Content -Encoding UTF8 -LiteralPath "$cell/decode.json"
$result | Select-Object T, mode, estimated_decode_tps
```

Stop terminal A with Ctrl+C after the cell. An intentional server interrupt is expected. Confirm process exit and report before requesting another cell. After both modes for a given T have exited, compare offline in terminal B.

```powershell
$kv = Get-Content -Raw -Encoding UTF8 -LiteralPath "runs/p0-kv-$T/decode.json" | ConvertFrom-Json
$full = Get-Content -Raw -Encoding UTF8 -LiteralPath "runs/p0-full-$T/decode.json" | ConvertFrom-Json
if ($kv.one.choices[0].text -cne $full.one.choices[0].text -or
    $kv.many.choices[0].text -cne $full.many.choices[0].text) { throw 'Greedy text diverged' }
[pscustomobject]@{
    T = $T
    cached_tps = $kv.many.kora.tok_per_sec
    full_tps = $full.many.kora.tok_per_sec
    estimated_decode_speedup = $kv.estimated_decode_tps / $full.estimated_decode_tps
    copy_weight_delta = $kv.many.kora.mean_copy_weight - $full.many.kora.mean_copy_weight
}
```

`kora.tok_per_sec` includes prefill. The difference estimate `32 / (s33 - s1)` is noisy and includes host work. Discard reused-prefix, tuning or nonpositive intervals. Inspect copy-weight drift. Text equality alone cannot establish token-level parity. Before a kernel claim, replay identical continuation IDs with a reset cache and synchronized timers around 32 calls to `decode_step` versus full-prefix `next_token_probs`. Require finite distributions and matching greedy IDs. Treat that direct library test as separate instrumentation.

## 3. Phase 1 - Full 1 GiB unique Chinchilla comparison

### 3.1 Freeze the corpus, geometry and evaluation

For seed **4829**, the normalized view in [eval.rs](../../src/eval.rs) contains **1,073,741,824 bytes and 263,395,946 valid targets** (about 19.32 per active parameter). The unnormalized view contains 263,396,058. **Include `--normalized-1gib`** on every launch and recovery. The [inventory audit](../../src/tools.rs) skips the level-zero replacement. Check its files separately, including the row index. Verify the pinned manifest and cache hashes against the trusted experiment record.

```powershell
$inventory = & $exe audit-corpus 1024
Assert-KoraExit
$inventory
if ($inventory[0] -notmatch '1024 MiB\s+101 shards\s+0 missing\s+0 invalid') {
    throw 'Unexpected base and extension inventory'
}
foreach ($domain in 'en','cosmo','code','wiki') {
    Assert-KoraFiles @((Join-Path $cache "val_$domain.u16"), (Join-Path $cache "val_$domain.u64"))
}
$repair = @($manifest.shards | Where-Object { $_.level -eq 0 })
if ($repair.Count -ne 1 -or $repair[0].name -ne '0025_0_code') { throw 'Unexpected repair view' }
foreach ($suffix in 'u16','u64','rows.u64') {
    $file = Join-Path (Split-Path -Parent $env:KORA_UNIQUE_MANIFEST) ($repair[0].name + '.' + $suffix)
    $hash = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash
    if ($hash -ne $repair[0].sha256.$suffix) { throw "Repair hash mismatch $suffix" }
}
```

Require the build's real-cache test `normalized_1gib_curriculum_consumes_every_target` to have run with the inputs present. The normalized EN / Cosmo / Code counts are 118,104,057 / 67,931,274 / 77,360,615. The audit's 101 shards become 102 in the normalized view. Preserve the seed, manifest, tokenizer, shard order and data bytes on recovery.

Use a conservative initial **microbatch cap 4**, **accumulation 8** and rematerialization on both sides. This is a proposed starting geometry for a 24 GiB board. The Phase 0 batch-eight measurement covers only 1K. Qualify the exact 4K working set before a long run. [train.rs](../../src/train.rs) fixes `4 * 8 * 1024 = 32,768` nominal positions per update, then chooses the largest divisor of the current global batch at or below the cap.

| Inclusive steps | Context | Updates | Global sequences | Microbatch x accumulation |
|---|---:|---:|---:|---:|
| 1-4,022 | 1,024 | 4,022 | 32 | 4 x 8 |
| 4,023-6,436 | 2,048 | 2,414 | 16 | 4 x 4 |
| 6,437-8,045 | 4,096 | 1,609 | 8 | 4 x 2 |

Run both CPU plans. Require all three phase estimates below the applicable limit with margin for driver and validation peaks. A fit prediction cannot qualify a launch.

```powershell
& $exe estimate-vram --preset arena25m --arch full --optim kora --precision f16 `
    --batch 4 --accum 8 --seq 1024 --ce-chunk 512 --grad-ckpt --curriculum --vram-gib 18
Assert-KoraExit
& $exe estimate-vram --preset arena25m --arch full --optim kora --vstack --precision f16 `
    --batch 4 --accum 8 --seq 1024 --ce-chunk 512 --grad-ckpt --curriculum --vram-gib 18
Assert-KoraExit
```

**Qualify one shape per approval.** Use this short diagnostic for each variant at 1K, then 2K, then 4K. Edit the selectors only. Start each unknown shape at one, then qualify four after reviewing headroom. The fixed-context probe preserves 32,768 positions per update. It exercises data loading, checkpoint publication and selection on a short schedule. Exclude its quality scores from the full comparison.

```powershell
$variant = 'base'
$length = 1024
$micro = 1
if ($variant -notin 'base','stack' -or $length -notin 1024,2048,4096 -or $micro -notin 1,4) {
    throw 'Unknown qualification shape'
}
$extra = @()
if ($variant -eq 'stack') { $extra = @('--vstack') }
$accum = [int](32768 / ($length * $micro))
$tag = "p1-check-$variant-$length-b$micro"
Invoke-KoraArm $tag {
    & $exe train --device vulkan --preset arena25m --arch full --optim kora @extra `
        --precision f16 --data 1gib --normalized-1gib --schedule cosine --seed 4829 `
        --batch $micro --accum $accum --seq $length --grad-ckpt --ce-chunk 512 `
        --loss-scale 256 --tasks-max 32 --steps 6 --warmup 2 --val-batches 0 --profile `
        --eval-4domain --eval-mode natural --eval-windows 4 --eval-batch 1 --tri-swa `
        --save-state "runs/$tag/state" --log-dir "runs/$tag/log" --run-name $tag
}
```

Resolve bottlenecks before approving either full arm. If the cap changes, recompute accumulation to preserve 32,768 positions, rerun the planners and short checks, and lock the same new geometry for both arms. Reserve disk space for eight periodic generations plus the final one per arm, staging, host SWA state and the selected checkpoint. Measure generation size during the short check. Never overwrite an earlier run.

Use `--eval-mode natural --eval-windows 0` for every isolated held-out segment, with evaluation batch one. The training evaluator uses the configured `--seq 1024` even after curriculum transitions. `--eval-mode probe` with zero windows would sample eight prefixes. Report Mix BPB as `0.45 * EN + 0.30 * Cosmo + 0.25 * Code`, Wiki separately, and copy gains for both Mix and Wiki. Lower BPB is better. Keep the raw comparison separate from the Tri-SWA-selected comparison.

### 3.2 Full Base

```powershell
Invoke-KoraArm 'p1-base' {
    & $exe train --device vulkan --preset arena25m --arch full --optim kora `
        --precision f16 --seed 4829 --loss-scale 256 --tasks-max 32 `
        --data 1gib --curriculum --schedule cosine --schedule-steps 8045 --normalized-1gib `
        --batch 4 --accum 8 --seq 1024 --grad-ckpt --ce-chunk 512 `
        --steps 8045 --warmup 10 --val-batches 0 `
        --save-every 1000 --save-state runs/p1-base/state --save-ckpt runs/p1-base/selected.kbin `
        --eval-4domain --eval-mode natural --eval-windows 0 --eval-batch 1 --tri-swa `
        --log-dir runs/p1-base/log --run-name p1-base
}
```

Check the startup line `curriculum epoch: 8045 optimizer steps (schedule horizon 8045)` and the Base census. Abort on a mismatch. Report the completed arm and release the card.

### 3.3 Full V_Stack

Launch only after a new approval. The sole architectural change is `--vstack`. Both use the default ZClip-4 behavior and the same Kora cosine schedule.

```powershell
Invoke-KoraArm 'p1-stack' {
    & $exe train --device vulkan --preset arena25m --arch full --optim kora --vstack `
        --precision f16 --seed 4829 --loss-scale 256 --tasks-max 32 `
        --data 1gib --curriculum --schedule cosine --schedule-steps 8045 --normalized-1gib `
        --batch 4 --accum 8 --seq 1024 --grad-ckpt --ce-chunk 512 `
        --steps 8045 --warmup 10 --val-batches 0 `
        --save-every 1000 --save-state runs/p1-stack/state --save-ckpt runs/p1-stack/selected.kbin `
        --eval-4domain --eval-mode natural --eval-windows 0 --eval-batch 1 --tri-swa `
        --log-dir runs/p1-stack/log --run-name p1-stack
}
```

Both arms must finish at step 8,045 and `tokens_seen = 263395946`. There are 263,618,560 nominal positions, including 222,614 masked positions. The last update has 514 valid targets. For a fresh run, steady attempted positions equal `(8045 - 10) * 32768` when retry-free. Steady effective targets equal `263395946 - tokens_seen_at_step_10`. Equality between attempted and effective counts applies to fully populated synthetic tests. The packed epoch needs this separate padding reconciliation.

### 3.4 Recover from a crash without overwriting the source

1. Confirm the original process has exited. Preserve the logs, pointer and generation directories. Resolve the cause and obtain fresh approval. If there is no valid published generation, restart from scratch in a fresh directory.
2. Inspect `current_state.json` in the interrupted arm's **state root**. Use only its published generation. A newer directory or a temporary pointer can be incomplete. Never edit a cursor or combine generations.
3. Keep all model, optimizer, seed, data, precision, SWA, geometry, chunk, schedule and evaluation settings. `--steps` is an **absolute final step**. At step 4,000 the next update is 4,001 and 4,045 remain. Pass 8,045 to both step arguments.
4. Use new sibling roots for state, log and selected weights. This avoids alias collisions and orphan log entries after a crash. Never point `--resume-state` and `--save-state` at the same path or write inside a generation. `--resume-ckpt` restores weights and routing state only.

Inspect one arm offline. Use `'stack'` for the V_Stack example or `'base'` for Base.

```powershell
$interrupted = 'stack'
if ($interrupted -notin 'base','stack') { throw 'Unknown arm' }
$source = "runs/p1-$interrupted/state"
$pointer = Get-Content -Raw -LiteralPath "$source/current_state.json" | ConvertFrom-Json
if ($pointer.generation -notmatch '^gen_[0-9]{8}_[0-9]+$') { throw 'Invalid generation' }
$published = Join-Path $source $pointer.generation
Assert-KoraFiles @("$published/weights.kbin", "$published/optim.kbin",
    "$published/cursor.json", "$published/state_manifest.json")
$state = Get-Content -Raw -LiteralPath "$published/state_manifest.json" | ConvertFrom-Json
$cursor = Get-Content -Raw -LiteralPath "$published/cursor.json" | ConvertFrom-Json
if ($state.completed_step -ne $pointer.completed_step -or $state.schedule_steps -ne 8045 -or
    $state.completed_step -lt 1 -or $state.completed_step -ge 8045 -or
    $state.vstack -ne ($interrupted -eq 'stack') -or !$state.normalized_1gib -or
    !$state.has_optim -or !$state.tri_swa -or $state.seed -ne 4829) { throw 'Review state before recovery' }
$state
$cursor
```

**V_Stack continuation** after inspecting the stack state.

```powershell
if ($interrupted -ne 'stack') { throw 'Inspect the stack state first' }
Invoke-KoraArm 'p1-stack-r1' {
    & $exe train --device vulkan --preset arena25m --arch full --optim kora --vstack `
        --precision f16 --seed 4829 --loss-scale 256 --tasks-max 32 `
        --data 1gib --curriculum --schedule cosine --schedule-steps 8045 --normalized-1gib `
        --batch 4 --accum 8 --seq 1024 --grad-ckpt --ce-chunk 512 `
        --steps 8045 --warmup 10 --val-batches 0 --resume-state runs/p1-stack/state `
        --save-every 1000 --save-state runs/p1-stack-r1/state --save-ckpt runs/p1-stack-r1/selected.kbin `
        --eval-4domain --eval-mode natural --eval-windows 0 --eval-batch 1 --tri-swa `
        --log-dir runs/p1-stack-r1/log --run-name p1-stack-r1
}
```

**Base continuation** after inspecting the Base state. This is an independent alternative for an interrupted Base arm.

```powershell
if ($interrupted -ne 'base') { throw 'Inspect the base state first' }
Invoke-KoraArm 'p1-base-r1' {
    & $exe train --device vulkan --preset arena25m --arch full --optim kora `
        --precision f16 --seed 4829 --loss-scale 256 --tasks-max 32 `
        --data 1gib --curriculum --schedule cosine --schedule-steps 8045 --normalized-1gib `
        --batch 4 --accum 8 --seq 1024 --grad-ckpt --ce-chunk 512 `
        --steps 8045 --warmup 10 --val-batches 0 --resume-state runs/p1-base/state `
        --save-every 1000 --save-state runs/p1-base-r1/state --save-ckpt runs/p1-base-r1/selected.kbin `
        --eval-4domain --eval-mode natural --eval-windows 0 --eval-batch 1 --tri-swa `
        --log-dir runs/p1-base-r1/log --run-name p1-base-r1
}
```

Verify `next_step = completed_step + 1` and the unchanged horizon. The raw state holds weights, loads, optimizer, scaler, SWA accumulators and cursor before candidate selection. `selected.kbin` holds inference weights after selection. For a later interruption, read the newest valid continuation root and choose entirely fresh output paths. If step 8,045 was already published, only finalization may remain. A same-horizon resume to a new destination can rescore candidates with zero updates. Keep the original training metrics for timing.

### 3.5 Validate and compare offline

Point these two variables at the successful log directories. For a recovered run choose its `-r1/log` suffix. Check both raw and selected scores at the actual endpoint. This check also requires all three candidates and a valid final summary.

```powershell
$baseLog = 'runs/p1-base/log'
$stackLog = 'runs/p1-stack/log'
foreach ($log in $baseLog,$stackLog) {
    $summary = Get-Content -Raw -LiteralPath "$log/summary.json" | ConvertFrom-Json
    $final = @(Get-Content -LiteralPath "$log/eval.jsonl" |
        ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.step -eq 8045 })
    if ($summary.steps -ne 8045 -or $summary.tokens_seen -ne 263395946 -or
        ($final.candidate -join ',') -ne 'raw,tri_linear,tri_quad') { throw "Incomplete run $log" }
    $best = $final[0]
    foreach ($row in $final) {
        if ($row.tokens_seen -ne 263395946 -or $row.seq_len -ne 1024) { throw 'Evaluation mismatch' }
        if ($row.mix_bpb -lt $best.mix_bpb) { $best = $row }
    }
    if ($summary.final_bpb -ne $best.mix_bpb) { throw 'Tri-SWA selection mismatch' }
    $final | Format-Table candidate,mix_bpb,en_bpb,cosmo_bpb,code_bpb,wiki_bpb,copy_gain_mix_bpb,copy_gain_wiki_bpb
}
& $exe compare-runs --out runs/p1-comparison --run "Base=$baseLog" --run "V_Stack=$stackLog"
Assert-KoraExit
Get-ChildItem -LiteralPath 'runs/p1-comparison' | Select-Object Name, Length
```

Expect `comparison.md` and six SVGs, `bpb_comparison_{dark,light}.svg`, `throughput_comparison_{dark,light}.svg` and `eval4_comparison_{dark,light}.svg`. The first run sets the baseline. Negative BPB delta favors the candidate. The report's best Mix can come from any logged evaluation, including the initial or resumed raw evaluation. Use step 8,045 for the endpoint decision. A fresh continuation log covers only its suffix, while counters remain cumulative. Never interpret its throughput as whole-epoch speed. Keep each original segment and sum disjoint valid work and elapsed times, excluding replayed steps, or mark full-run speed unavailable.

For a separate 4K generalization check after the 1K selection, run **one** approved variant at a time. Keep the original checkpoint and evaluation rules. This standalone command prints its own report.

```powershell
$variant = 'base'
if ($variant -notin 'base','stack') { throw 'Unknown variant' }
$extra = @()
if ($variant -eq 'stack') { $extra = @('--vstack') }
$selected = "runs/p1-$variant/selected.kbin"
Assert-KoraFiles @($selected)
Invoke-KoraArm "p1-eval4k-$variant" {
    & $exe eval-4domain --device vulkan --preset arena25m --arch full @extra --precision f16 `
        --ckpt $selected --seq 4096 --eval-mode natural --windows 0 --batch 1 --ce-chunk 512
}
```

### 3.6 Analytical wall-clock projections

Hypothetical **effective** rates only. Compute `263395946 / rate` and round to the nearest second after multiplying by the number of arms. Budget additional time for tuning, validation, checkpoint I/O, restarts and approval gaps unless those costs are already included in the observed rate.

| Assumed tok/s | Nominal ms per full update | One arm (h:mm:ss) | Two serial arms (h:mm:ss) |
|---:|---:|---:|---:|
| 20,000 | 1,638.4 | 3:39:30 | 7:19:00 |
| 40,000 | 819.2 | 1:49:45 | 3:39:30 |
| 60,000 | 546.1 | 1:13:10 | 2:26:20 |
| 80,000 | 409.6 | 0:54:52 | 1:49:45 |

Refine the estimate with separate measured rates at 1K, 2K and 4K. The trainer's synchronized wall time includes periodic saves inside the loop. Initial evaluation, the final state publication and candidate scoring fall outside it. Measure process wall time separately.

## 4. Phase 2 - Post-training and native deployment qualification

### 4.1 Choose a compatible target

Arena has four depth taps and an input-only BOS. KoraFlash requires five taps and BOS 0. The post-training CLI accepts Mini and Flagship. KORA2 v2 export here requires a standard full target with V_Stack disabled. Keep the two experiment tracks separate.

Run the reference path on **Flex CPU**. The post-training dispatcher accepts `--device` through the parent binary and has no training precision, profiling or rematerialization switches. The F16 pretraining memory model does not cover full-policy post-training. Budget ample host RAM and disk for FP32 weights, gradients, optimizer sidecars and several images before the 510M check.

```powershell
& $exe audit-posttrain
Assert-KoraExit
& $exe audit-posttrain-cli
Assert-KoraExit
```

Choose **one** initialization block. The same subsequent commands use `$preset`, `$codec`, `$target` and `$post`. Each initialization creates a new directory and fails on reuse.

**Flagship qualification.** Supply the actual pretrained 510M target and its exact tokenizer with control IDs 0 through 7. The synthetic capacity ladder produces no trained model.

```powershell
$preset = 'flagship510m'
$target = 'models/flagship510m.kbin'
$codec = @('--tokenizer', $tok510)
$post = 'runs/p2-510'
Assert-KoraFiles @($target, $tok510)
Get-FileHash -LiteralPath @($target, $tok510) -Algorithm SHA256 | Select-Object Hash
New-Item -ItemType Directory -Path $post | Out-Null
```

**Self-contained Mini rehearsal.** This qualifies the file flow and protocol when a trained Flagship is unavailable. It uses the embedded ASCII tokenizer and cannot establish Flagship quality, capacity or speed.

```powershell
$preset = 'mini'
$codec = @()
$post = 'runs/p2-mini'
New-Item -ItemType Directory -Path $post | Out-Null
$target = "$post/base.kbin"
& $exe train --device flex --preset mini --arch full --optim kora --data synthetic `
    --batch 1 --accum 1 --seq 16 --steps 2 --warmup 1 --seed 4829 --val-batches 0 `
    --save-ckpt $target --log-dir "$post/pretrain" --run-name mini-rehearsal
Assert-KoraExit
```

Prepare tiny ASCII-only UTF-8 JSONL fixtures inside the new run directory. Keep all data files unchanged throughout the rehearsal. Use real policy-sampled responses and independent evaluation data for any quality decision.

```powershell
'{"text":"The answer is four. The answer is four."}' |
    Set-Content -Encoding ASCII -LiteralPath "$post/draft.jsonl"
@(
    '{"messages":[{"role":"user","content":"What is two plus two?"},{"role":"assistant","content":"Four."}]}'
    '{"messages":[{"role":"user","content":"What is three plus two?"},{"role":"assistant","content":"Five."}]}'
) | Set-Content -Encoding ASCII -LiteralPath "$post/sft.jsonl"
@(
    '{"prompt":"2+2","answer":4,"responses":["4","6"]}'
    '{"prompt":"2+2","answer":4,"responses":["3","5"]}'
    '{"prompt":"3+2","answer":5,"responses":["5","7"]}'
) | Set-Content -Encoding ASCII -LiteralPath "$post/replay.jsonl"
Get-FileHash -LiteralPath "$post/sft.jsonl" -Algorithm SHA256 | Select-Object Hash
```

### 4.2 Stage 2 - Fit a draft and exercise direct Q4_0 export

```powershell
& $exe train-koraflash --device flex --preset $preset @codec --checkpoint $target `
    --data "$post/draft.jsonl" --output "$post/flash.kbin" --log-dir "$post/stage2" `
    --steps 2 --seed 4829 --ce-chunk 64 --sampler sample --distill 0.25 --max-anchors 4 `
    --export-kora2 "$post/stage2-q4.kora2" --export-kora2-mode q4_0
Assert-KoraExit
& $exe inspect-kora2 "$post/stage2-q4.kora2"
Assert-KoraExit
Get-Content -LiteralPath "$post/stage2/objectives.jsonl"
```

The base stays frozen. `flash.kbin` contains the draft alone. The image contains the target and trained draft. Require positive anchor counts, finite `loss` and `draft_loss`, the requested distillation weight and successful image checks. Greedy windows suppress distillation. A draft can initialize a fresh optimizer through `--flash-checkpoint`.

### 4.3 Stage 3 - Assistant-only SFT and a real resume

Train the original full target. Keep the Stage 2 draft separate. Record the data hash and context before resuming.

```powershell
& $exe train-sft --device flex --preset $preset @codec --checkpoint $target `
    --context 128 --data "$post/sft.jsonl" --output "$post/sft-a.kbin" `
    --steps 1 --lr 0.00005 --seed 4829 --ce-chunk 64 --log-dir "$post/stage3-a"
Assert-KoraExit
Assert-KoraFiles @("$post/sft-a.kbin", "$post/sft-a.kbin.optim.kbin")
```

```powershell
& $exe train-sft --device flex --preset $preset @codec --checkpoint "$post/sft-a.kbin" --resume `
    --context 128 --data "$post/sft.jsonl" --output "$post/sft-b.kbin" `
    --steps 1 --lr 0.00005 --seed 4829 --ce-chunk 64 --log-dir "$post/stage3-b"
Assert-KoraExit
Assert-KoraFiles @("$post/sft-b.kbin", "$post/sft-b.kbin.optim.kbin")
Get-Content -LiteralPath "$post/stage3-b/objectives.jsonl"
& $exe diff-kbin "$post/sft-a.kbin" "$post/sft-b.kbin" 10
Assert-KoraExit
```

SFT `--steps 1` adds one update after the restored step. Require step 2 in the new log, finite loss and matching tensor names and shapes with nonzero finite changes. The sidecar appends `.optim.kbin` to the entire checkpoint name. It stores optimizer state, byte cursor, input size and context. A same-size edit can evade the size check, so compare hashes. Keep the LR and router policy fixed. The resume extends the schedule horizon. This smoke test makes no claim of equivalence to a differently scheduled uninterrupted run.

### 4.4 Stage 4 - Dr.GRPO and replay integrity

```powershell
& $exe train-rlvr --device flex --preset $preset @codec --checkpoint "$post/sft-b.kbin" `
    --context 128 --data "$post/replay.jsonl" --output "$post/rlvr.kbin" `
    --steps 2 --seed 4829 --ce-chunk 64 --group-size 2 --max-tokens 12 `
    --clip-low 0.2 --clip-high 0.2 --kl-beta 0.01 --log-dir "$post/stage4"
Assert-KoraExit
Get-Content -LiteralPath "$post/stage4/objectives.jsonl"
& $exe diff-kbin "$post/sft-b.kbin" "$post/rlvr.kbin" 10
Assert-KoraExit
```

Expect three attempts, two updates and a skipped middle group. Its reward is constant, `active_samples=0` and `updates` stays at 1. Active rows must have finite loss, mean reward, KL and clip fraction. Count successful updates from `objectives.jsonl`. Summary steps include skipped attempts. Stored responses use the initial policy for behavior scores. These contrived responses exercise bookkeeping only.

**Online replay gate for a trained Flagship.** Skip to Section 4.5 for the Mini rehearsal. Supply a vetted UTF-8 JSONL file with math prompts and numeric answers, for example `{"prompt":"2+2","answer":4}`, omitting `responses`. Keep each encoded prompt including controls within 96 tokens here. Expect the current policy to generate groups. Uniform rewards can exhaust the bounded attempt budget. Treat that outcome as incomplete and review the prompt distribution.

```powershell
if ($preset -ne 'flagship510m') { throw 'Select the trained Flagship track first' }
$online = 'data/rlvr-online.jsonl'
Assert-KoraFiles @($online)
& $exe train-rlvr --device flex --preset $preset @codec --checkpoint "$post/sft-b.kbin" `
    --context 128 --data $online --output "$post/online.kbin" --steps 1 --seed 4829 `
    --ce-chunk 64 --group-size 4 --max-tokens 32 --kl-beta 0.01 --log-dir "$post/stage4-online"
Assert-KoraExit
Get-Content -LiteralPath "$post/stage4-online/objectives.jsonl"
```

Require an active update with `route_flips = 0` and `max_logp_err < 1e-4`. The stored-response path cannot certify these fields. A replay mismatch blocks promotion. The following export defaults to the deterministic fixture for repeatability. To qualify the online output instead, set `$policy` to `"$post/online.kbin"` before the refresh and use fresh output paths. Neither short fixture is a release checkpoint.

### 4.5 Rebind the draft, package and inspect

The target changed during Stages 3 and 4. Refresh the draft against the chosen policy and remeasure acceptance. For real deployment use a representative draft corpus. Keep all input checkpoints immutable.

```powershell
$policy = "$post/rlvr.kbin"
$image = "$post/final-q4.kora2"
& $exe train-koraflash --device flex --preset $preset @codec --checkpoint $policy `
    --flash-checkpoint "$post/flash.kbin" --data "$post/draft.jsonl" `
    --output "$post/flash-final.kbin" --steps 1 --seed 4829 --max-anchors 4 `
    --sampler sample --distill 0.25 --log-dir "$post/stage2-refresh"
Assert-KoraExit
& $exe export-kora2-posttrain --preset $preset --ckpt $policy `
    --flash-ckpt "$post/flash-final.kbin" --mode q4_0 --out $image
Assert-KoraExit
& $exe inspect-kora2 $image
Assert-KoraExit
Get-FileHash -LiteralPath @($policy, "$post/flash-final.kbin", $image) -Algorithm SHA256 |
    Select-Object Hash
```

Expect `flash=true` in export output, `Q4_0`, `SHA-256 OK` and CRC32 success for every tensor. A separate compatible MTP checkpoint can be included with `--mtp-ckpt`. Stage 2 here produces only KoraFlash. The standalone exporter uses the preset context (128 for Mini, 4,096 for Flagship). The 128-token SFT smoke setting does not qualify long-context behavior. The [image writer](../../src/kora2_posttrain_export.rs) leaves `tokenizer_sha256` null. Retain the tokenizer hash alongside the image hash and verify it before deployment.

`diff-kbin` is a structural and numerical report. Inspect unmatched names, shape mismatches and maximum errors even on exit success. For a known identical reference require zero differences. For a real trained update require plausible changes. File integrity alone says nothing about quantization loss.

### 4.6 Native v27 load and speculative verification

Use [kora_rs_v27](../../../kora_rs_v27/README.md) on CPU. The native `generate` command takes a KORA2 image through `--model`. Pin raw IDs, one thread and the scalar kernel for this functional test. Token IDs are passed verbatim, including BOS. Check ordinary and speculative generation against the same quantized target.

```powershell
if (!$env:KORA_V27_EXE) { throw 'Set KORA_V27_EXE to the native v27 release executable' }
Assert-KoraFiles @($env:KORA_V27_EXE, $image)
Get-FileHash -LiteralPath $env:KORA_V27_EXE -Algorithm SHA256 | Select-Object Hash
$plainJson = & $env:KORA_V27_EXE generate --model $image --threads 1 --simd scalar `
    --ids '0,11,25' --tokens 16 --temperature 0 --seed 4829
Assert-KoraExit
$specJson = & $env:KORA_V27_EXE generate --model $image --threads 1 --simd scalar `
    --ids '0,11,25' --tokens 16 --temperature 0 --seed 4829 --spec
Assert-KoraExit
$plain = $plainJson | ConvertFrom-Json
$spec = $specJson | ConvertFrom-Json
if ($plain.tokens.Count -ne 16 -or ($plain.tokens -join ',') -ne ($spec.tokens -join ',') -or
    $spec.proposals -lt 1 -or $spec.accepted -gt $spec.proposals -or !$spec.engine.spec) {
    throw 'Native target verification failed'
}
$plain,$spec | Select-Object generation_tps, proposals, accepted, acceptance, target_calls
```

Require identical greedy IDs and successful verification even when acceptance is low. Record proposals, accepted tokens, target calls and elapsed generation time. Make speed claims only after separate representative warm measurements with the intended production SIMD setting. Compare Q4_0 quality with the same FP32 target on held-out examples before shipping.

### 4.7 Burn generation, interactive chat and OpenAI SSE

Burn reads full `.kbin` weights. `generate` takes `--checkpoint`. The REPL and HTTP server take `--ckpt`. Both Mini and Flagship support the eight ChatML controls. The following CPU checks use the same policy and tokenizer as the export.

```powershell
& $exe generate --device flex --preset $preset @codec --checkpoint $policy --precision f32 `
    --seq 128 --chat --prompt 'What is two plus two?' --greedy --seed 4829 --max-tokens 16 --kv-cache
Assert-KoraExit
```

```powershell
& $exe chat --device flex --preset $preset @codec --ckpt $policy --precision f32 `
    --seq 128 --system 'Answer briefly.' --temp 0 --seed 4829 --max-tokens 16 --kv-cache
Assert-KoraExit
```

Enter a short question, follow up, then use `/stats`, `/reset` and `/quit`. Confirm the next request can start with a clean history. Start one loopback server in terminal A.

```powershell
& $exe serve --device flex --preset $preset @codec --ckpt $policy --precision f32 `
    --seq 128 --kv-cache --bind 127.0.0.1:8080
```

In terminal B, check readiness and discovery and consume the stream line by line. This client also accepts the native server's separate usage event.

```powershell
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Net.Http
$root = 'http://127.0.0.1:8080'
$health = Invoke-RestMethod -Uri "$root/health"
$modelId = (Invoke-RestMethod -Uri "$root/v1/models").data[0].id
if ($health.status -ne 'ok' -or !$modelId -or $health.model -ne $modelId) { throw 'Readiness failed' }
$body = @{
    model = $modelId
    messages = @(@{role='user'; content='What is two plus two?'})
    stream = $true
    stream_options = @{include_usage=$true}
    temperature = 0
    seed = 4829
    max_tokens = 16
} | ConvertTo-Json -Compress -Depth 6
$client = [System.Net.Http.HttpClient]::new()
$request = [System.Net.Http.HttpRequestMessage]::new([System.Net.Http.HttpMethod]::Post, "$root/v1/chat/completions")
$request.Content = [System.Net.Http.StringContent]::new($body, [Text.Encoding]::UTF8, 'application/json')
$response = $null
$reader = $null
try {
    $streamMode = [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead
    $response = $client.SendAsync($request, $streamMode).GetAwaiter().GetResult()
    if ([int]$response.StatusCode -ne 200 -or $response.Content.Headers.ContentType.MediaType -ne 'text/event-stream') {
        throw 'Expected an HTTP 200 event stream'
    }
    $reader = [IO.StreamReader]::new($response.Content.ReadAsStreamAsync().GetAwaiter().GetResult())
    $done = $false
    $role = $null
    $finish = $null
    $usage = $null
    $streamId = $null
    $visible = ''
    while ($null -ne ($line = $reader.ReadLine())) {
        if ($line -eq '') { continue }
        if ($line -eq 'data: [DONE]') { $done = $true; break }
        if (!$line.StartsWith('data: ')) { throw 'Unexpected SSE framing' }
        $eventData = $line.Substring(6) | ConvertFrom-Json
        if (!$streamId) { $streamId = $eventData.id }
        if ($eventData.error -or !$streamId -or $eventData.id -ne $streamId -or
            $eventData.model -ne $modelId -or $eventData.object -ne 'chat.completion.chunk') {
            throw "Invalid SSE event $line"
        }
        if ($eventData.usage) { $usage = $eventData.usage }
        if ($eventData.choices.Count -gt 0) {
            $choice = $eventData.choices[0]
            if ($choice.delta.role) { $role = $choice.delta.role }
            if ($choice.delta.content) {
                $visible += $choice.delta.content
                Write-Host -NoNewline $choice.delta.content
            }
            if ($choice.finish_reason) { $finish = $choice.finish_reason }
        }
    }
    if (!$done -or $role -ne 'assistant' -or $finish -notin 'length','stop' -or
        !$usage -or $usage.completion_tokens -lt 1 -or $usage.completion_tokens -gt 16) {
        throw 'Missing role, finish, usage or DONE'
    }
    Write-Host
    $usage
    if (!$visible) { Write-Warning 'No visible text. Repeat with a known nonempty prompt before release.' }
} finally {
    if ($reader) { $reader.Dispose() }
    if ($response) { $response.Dispose() }
    $request.Dispose()
    $client.Dispose()
}
```

Check the ordered assistant role, visible deltas, finish reason, usage and final `data: [DONE]`. Burn sends usage on the finish event. Any in-stream error fails the check even after HTTP 200. Stop the server with Ctrl+C and confirm the port is free.

**Native Flagship HTTP check.** Once Burn has exited, run the real image with its matching 510M tokenizer in terminal A. Repeat terminal B's client unchanged. The native server emits usage separately when requested. Stop it after the check. Keep both services local.

```powershell
if ($preset -ne 'flagship510m') { throw 'Use the Flagship image and matching tokenizer' }
& $env:KORA_V27_EXE serve --model $image --tokenizer $tok510 --host 127.0.0.1 `
    --port 8080 --threads 2 --model-id kora-v27 --spec
```
