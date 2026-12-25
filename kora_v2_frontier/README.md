# Step 15 | Kora v3 Unified Frontier Arena (D0-D4)

A standalone CPU-verified experiment for five parameter-matched decoder models. The release includes the runner, the G4 payload, an executable C5 reference, generated English fixtures, paired intervals, and CPU evidence. No corpus, trained checkpoint, credentials, or G4 results are included. Building and auditing this package used **0 CU**.

## Start here

### Fresh clone

Run the [CPU build](#reproducing-the-cpu-audit) from this directory first. It installs the pinned dependencies, runs the native checks, and generates the synthetic evidence, audit.json, native.json, cpu_speed.json, SHA256SUMS.txt and ByteJEPA-Kora-v3-Arena-CPU.zip. The Git tree contains source and cost tables. The CPU ZIP is not part of v0.1.0.

### Extracted CPU ZIP or completed build

Extract the complete generated ZIP into a separate directory and run these commands there, or stay in the completed build directory. Python 3.12 and the standard library suffice for verification and the offline driver preview.

```powershell
python -B .\verify_v10.py
python -B .\run_v10_kora_v3.py --models D0 D1 D2 D3 D4 --mib 256 --batch 12 --seed 4829 --compile --keep-forever --reuse-data-from /content/shared_cache_v7
```

See `audit.json` for the numerical checks, [costs.csv](costs.csv) for the matched budget and `cpu_speed.json` for paired native training times. The control is D0. The main optimizer contrast is D2 minus D1. D3 and D4 each compare to D2 independently. All ten contrasts are reported.

## G4 Blackwell runbook

These explicit launch commands consume compute. Use an existing assigned, idle RTX PRO 6000 Blackwell session with its immutable 256 MiB and 512 MiB cache generations already present. Run the jobs sequentially. The driver requires the local CLI on PATH and never creates, stops, or deletes a runtime. **The session remains billable after the job ends.**

```powershell
$ConfigPath = Read-Host "Existing session configuration path"
$SessionId = Read-Host "Existing idle G4 session ID"
$Driver = ".\run_v10_kora_v3.py"
$Common = @("--execute", "--keep-forever", "--config", $ConfigPath, "--session", $SessionId,
            "--batch", "12", "--compile", "--reuse-data-from", "/content/shared_cache_v7")
python -B -u $Driver @Common --tag arena_v10_256_s4829 --models D0 D1 D2 D3 D4 --mib 256 --seed 4829
if ($LASTEXITCODE -ne 0) { throw "The 256 MiB job needs attention" }
python -B -u $Driver @Common --tag arena_v10_512_s4829 --models D0 D1 D2 D3 D4 --mib 512 --seed 4829
```

To reconnect to the 256 MiB job, use its existing tag. Resume reads the remote state and never replays launch. It cannot restore a destroyed runtime.

```powershell
python -B -u $Driver @Common --resume arena_v10_256_s4829
```

The dry run accepts short or full arm names. The driver resolves `shutil.which("colab")` only during explicit execution. Its operation allowlist contains status, upload, exec and download. A fresh launch checks the physical GPU before upload and again under a lock before the directory claim. It accepts a single G4 device at 0-5% utilization, 0-2,500 MiB allocated, and no compute PID except the current notebook kernel. An unknown device, malformed response or foreign PID fails closed. It waits three seconds after upload and retries lost read-only probes up to four times. Heartbeats run every 300 seconds. A missing launch acknowledgement triggers a read-only claim probe. State and CRC-checked snapshots are published atomically.

The pilot verifies the ordered payload digest, launch arguments and device capability. It checks the immutable `bytejepa-frontier-1` index, SHA-256 of every cache file, domain budgets, tokenizer, document offsets and frequency counts. Input arrays are read-only. Missing or corrupt data abort the job. The supervisor can install missing NumPy, tokenizers and Matplotlib on the assigned runtime. There is no dataset download path. A completed job creates `run_<tag>/compact.zip` with the manifest, state, costs, metrics, bootstrap intervals and twelve English plots.

## Analysis after a run

Use one byte horizon per comparison. In addition to equal-token Mix BPB, inspect the validation probes at common elapsed time and the D4/D2 throughput gate. The primary quality result is full held-out BPB. The smaller probes are for learning curves. A D4 speed pass requires at least 0.90 of D2 steady tokens/s on **each** paired run.

```powershell
python -B .\v10_compare.py .\run_arena_v10_256_s4829 --output .\analysis_256_s4829.json
python -B .\v10_compare.py .\run_arena_v10_512_s4829 --output .\analysis_512_s4829.json
```

Optional independent replication reverses the order. The comparator refuses mixed payloads, duplicate seeds, mismatched data, model sets, budgets, hardware, precision, or probes. It reports per-seed deltas, means, sample SD and interpolation brackets. It refuses to extrapolate.

```powershell
python -B -u $Driver @Common --tag arena_v10_256_s9059 --models D4 D3 D2 D1 D0 --mib 256 --seed 9059
python -B .\v10_compare.py .\run_arena_v10_256_s4829 .\run_arena_v10_256_s9059 --output .\paired_256.json
```

The shared schedule warms up and decays to a 10% cosine floor. Every model sees the same targets, shuffled document lanes, initialization seed and 1,024-position window. Training uses global norm clipping at one, a main loss plus 0.08 base-head anchor, one 0.30 draft and a 1e-4 training z-loss. The pilot measures elapsed time from model-specific setup through compilation and the fixed validation probes. Steady throughput excludes five warmup steps and probes. The 21 synchronized observations use at most eight documents per domain and the first 512 tokens of each.

Mix BPB weights English, Cosmo and code at 45%, 30% and 25%. Wiki is separate. Rare targets repeat inside a document and fall outside the most frequent fifth of the vocabulary. The 95% CIs use 5,000 paired, within-domain document resamples with byte denominators. They describe document sampling variation at one training seed. HumanEval and MBPP measure reference continuation BPB. The evaluator does not execute generated code.

## Architecture and budgets

All arms have **56,637,968 main + 3,672,704 draft = 60,310,672 trainable parameters**, including a single shared input/output matrix. The 12-layer trunk uses width 512, eight query heads, four KV heads, head size 64, Q/K RMSNorm, RoPE base 50,000, two four-tap Canon filters per layer, static bigram and trigram memory, LatinXOR product keys at L3/6/9, DepthRoute and CopyDoc with Witness and ConfidenceGuard. Layer numbers start at zero. BOS is input-only ID 16,384. The one-step MTP block keeps full RoPE and SwiGLU.

| Arm | Change | Main matrix FLOPs/token | Training matrix FLOPs/token | BF16 KV | Extra BF16 fast state |
|---|---|---:|---:|---:|---:|
| D0_C5_Control | Archived C5 | 119,826,562 | 471,677,318 | 13.25 MiB | 0 |
| D1_B3_pRoPE_C5 | B3, 50% RoPE, C5 optimizer | 119,826,562 | 471,677,318 | 13.25 MiB | 0 |
| D2_DS41_Optim | D1 with head-wise Q/K and balanced momentum | 119,826,562 | 471,677,318 | 13.25 MiB | 0 |
| D3_SinglePass_mHC4 | D2 with shifted four-stream mHC | 119,826,562 | 471,677,318 | 13.25 MiB | 0 |
| D4_FastWeight_SemBank | D2 with one online delta at L9 | 119,941,250 | 472,068,998 | 13.25 MiB | 16 KiB |

Two FLOPs per MAC and dense square QK and AV at B=1, T=1,024 match the v2.3 convention. PyTorch FlopCounterMode independently checks forward, backward and the two CE projection replays. The draft adds 26,214,400 forward matrix FLOPs per token. Canon adds 98,304 equivalent FLOPs outside the matrix counter. D4's unit-diagonal triangular solve adds 24,192 forward FLOPs and 48,384 in training, reported separately. Matrix plus Canon plus triangular solve costs 119,924,866 for D0-D3 and 120,063,746 for D4, an increase of 0.116%. Softmax, normalization, gates, top-k, stream arithmetic and optimizer work are outside the matrix convention. The CSV separates stream MAC equivalents, optimizer matrix work and bytes.

The **13,893,632 bytes** of BF16 KV consist of 12 MiB of trunk, 0.25 MiB of CopyDoc and 1 MiB of draft KV. Separate costs include the 144 KiB FP32 Canon ring, token IDs, alignment history, diagnostic stream snapshot and transaction scratch. Select `model.cache_dtype = torch.bfloat16` before allocating a cache to enable the rounding-matched mode. The CPU reference uses higher precision for sensitive reductions to stabilize discrete routing decisions across tile widths.

**D0.** The executable C5 modules in [reference](reference/) are byte-for-byte copies. The archived ordered digest is `be153540b21b7d759cff27274cb13a38c93d303583c83451517dc26be420f695`. The sealed inventory records the six unused payload hashes and verifies the eight modules needed for the comparison. The audit checks initialized tensors, main and draft logits, distributions, every gradient, load counters and one complete post-clipping optimizer step.

**D1 and D2.** Restore 56 pre-Canon gains, remove mirrored skips and token-dependent V0 slopes, retain 44 V0 intercepts, and apply `sigmoid(W_gate z)` per attention head before the output projection. The 49,152 gate weights exchange exactly for 48 L10 ReLU2 units. Widths are 2,304 at L0-7 and 2,256 at L8-11. Only pairs `(j,j+32)` for `j=0..15` rotate on the original frequency grid. D1 and D2 have identical inference graphs and initial tensors. Their complete seed-4829 state matches the archived B3 fingerprint `5e77bf32407d0f326da562a6297fbe019b6fc21047603c8613711c8a4cd38042`. The positional table is deterministic and nonpersistent.

**D3.** Index the 24 attention and FFN branches separately. At branch l, predict `(A_l,B_l,C_l)` from `X_l`, then use `X_next = B_l X_l + C_l F_l(A_prev X_l)`. The initial weights are (0.4, 0.3, 0.2, 0.1). The last prediction drives the terminal read. The predictor uses 24 channels per branch and the extra 1,081,344 weights exchange for 1,056 ReLU2 units. Widths are 2,208 except 2,176 at L8, L9 and L11. The positive kernel `exp(1.5 I + 0.45 tanh(logits))` undergoes 20 Sinkhorn-Knopp row/column rounds. The audit includes all 65,536 sign corners, perturbations of current predictors and the previous-state Jacobian. This is the shifted training equation from Section 2.4.1 of the DeepSeek-V4.1-Flash technical report. Deployment kernel fusion and reduced GPU memory traffic have not been measured here.

## Optimizer and LR calibration

Every arm uses C5 Nesterov Muon with momentum 0.95, polar5, a 0.95 row-energy EMA, per-matrix Frobenius restoration and cautious decay 0.03. Decay applies only where the pre-update weight and direction have the same nonzero sign. The base Muon peak is 0.02 times the tall-matrix correction. Remaining AdamW groups use betas (0.9, 0.95), epsilon 1e-8 and base peak 0.0004. Semantic keys keep 2x and semantic values keep 5x.

D2-D4 split each Q into eight 64x512 matrices, the K half of packed KV into four 64x512 matrices, and keep V as one 256x512 matrix. W_o and both FFN matrices remain whole. Orthogonalization and row rescaling operate independently per logical matrix. The 60 physical trunk tensors correspond to 192 polar operations. The optimizer stores state in physical order.

The tied 16,385x512 vocabulary and the two 65,536x64 static tables use Algorithm 1 from Section 2.5. Compute `M = 0.95 M_prev + 0.05 G`, then `Ghat = 0.95 M + 0.05 G`. Zero rows whose L2 norm is at most 0.001 times the mean row norm. Apply 11 alternating L2 normalizations with epsilon 1e-20, starting and ending on rows. Multiply by `sqrt(columns)` and subtract `gamma * scheduled_lr * direction`, with zero decay. Nonzero rows have unit RMS. Column RMS is approximate after a fixed eleven rounds and is evaluated on active rows. Masked rows stay zero.

**Calibration decision.** Use `gamma = 0.98` with the **AdamW** peak, giving 0.000392 on vocabulary and 0.00196 on static Engram. The rate multiplier is exactly 5. The report's 0.18 uses a different shared-rate convention. On a real clipped gradient from the 1,024-token synthetic objective, the new optimizer with `0.18 * 0.0004` would give 0.18546 of AdamW's tied first step. With `0.18 * 0.02` it would give 9.27311 times that step. For each matrix the matching factor is `RMS(actual AdamW change) / (LR * RMS(balanced direction))`. The common minimax factor across the three physical tensors is 0.97956877, rounded to 0.98.

| Gradient | Active rows | Balanced / AdamW first-step RMS |
|---|---:|---:|
| Lookup only, diagnostic | 274 | 0.980467 |
| Output head only, diagnostic | 16,384 | 1.009750 |
| Shared vocabulary, actual | 16,385 | 1.009738 |
| Bigram, actual | 438 | 0.991142 |
| Trigram, actual | 563 | 0.991645 |

The diagnostic unties the lookup leaf for one backward replay and verifies that the two gradients recombine. Production updates the physical tensor once. The calibration matches cold-start peak magnitude. AdamW's moments evolve differently, especially on sparse tables where momentum continues to update previously hit rows. The separate 12-step same-gradient replay in `audit.json -> trajectory` reports that drift even on whole-row dropout steps. No constant factor guarantees trajectory equality.

**How far the updates diverge.** At step 12, global balanced/AdamW RMS is about 1.44x on the tied vocabulary and 3.72-3.73x on the static tables in the single-window replay. Both final steps have static dropout. A second replay averages 12 independent 1,024-token lane objectives from a synthetic BPE schedule, clips once, and measures 147,456 targets. Its first-step ratios are about 0.986, 1.009 and 1.010. At step 12 they are about 1.44, 2.69 and 2.69. See the two trajectories (`synthetic/v10_calibration.png`). This is an optimizer change with a cold-start magnitude match. Treat the larger later updates as a training risk when interpreting G4 loss and gradient norms.

The three physical tensors contain 16,777,728 parameters, or 27.82% of this tied model. Replacing two FP32 AdamW moments with one momentum buffer saves **67,110,912 bytes**. Full persistent moment storage falls from 332,484,992 bytes in D1 to 265,374,080 in D2, a 20.18% reduction. The audited head split also reduces polar matrix work from 465,064,427,520 to 384,911,278,080 FLOPs per optimizer step. These counts exclude scalar step counters, gradients, master weights and temporary workspaces.

## D4 online memory

At the last shared semantic reader, reuse its first normalized query as key and query, a bounded `tanh` slice of the normalized contextual input as value, and the existing output projection. Each head learns decay, write strength and a small bounded gate. Twelve pre-Canon gains at L9 fold into channelwise taps, preserving the represented function. The initial residual multiplier is `0.5 tanh(0.04)` so all controls can learn on the first step. Zeroing it reproduces D2 exactly at initialization.

For each non-BOS token, read the decayed previous state **before** the current write.

```text
P_t = alpha S_(t-1)
r_t = k_t^T P_t
S_t = P_t + beta k_t (v_t - r_t)^T
semantic_read = base_read + gate * r_t
```

BOS sets both read and state to zero, including the current write. The base bank never changes during an inference request. The [WY implementation](v10_fast.py) solves both right-hand sides together in 64-token tiles and carries only an affine state across tiles. Training uses FP32 recurrence under autocast. FP32 prefill uses WY. Single-token decode uses the literal recurrence. BF16 cache mode rounds every write in the same order during prefill and decode, using serial writes to preserve that nonlinear rounding. There is no hidden FP32 state copy. One `[4,32,64]` carry takes 16 KiB in BF16 or 32 KiB in FP32. During two-token verification the live BF16 carry and two staged alternatives total 48 KiB. Commit keeps exactly 0, 1 or 2 tokens. A rejected BOS cannot erase committed memory.

With key norm at most one, bounded values, `alpha <= 0.995` and `beta <= 0.90`, completing the square gives `||S_t||_F^2 <= alpha^2 ||S_prev||_F^2 + beta * 64 / (2-beta)` per head. The resulting FP32 mathematical bound is 72.46 per head from zero. Even the conservative BF16 rounding factor `1+2^-8` leaves contraction below one. The audit runs 16,385 consecutive writes, differentiates through incoming and outgoing state, and exercises packed BOS layouts. A separate test substitutes a serial implementation in the entire language-model objective and compares all parameter gradients at 137 and 1,024 tokens. A controlled repeat-entity test uses the real frozen query projection, 16 arbitrary value codes, 61 distractors and blank values at retrieval. It tests the memory mechanism. It cannot establish language-model quality.

## Reproducing the CPU audit

Use the pinned Python 3.12 environment in [requirements-cpu.txt](requirements-cpu.txt). Install dependencies separately before going offline if needed. The Windows native script locates MSVC x64 with vswhere. Use a clean extracted copy for a rerun because evidence and timing files are regenerated.

```powershell
python -m pip install -r .\requirements-cpu.txt
.\native_cpu.cmd
if ($LASTEXITCODE -ne 0) { throw "Native checks failed" }
python -B -u .\check_v10_cpu.py --threads 5 --require-native --package
python -B .\verify_v10.py
```

The native check compiles full-model FlexAttention inference for all five arms. The PyTorch 2.8 CPU Inductor Flex kernel only supports inference. The differentiable fullgraph runs use AOTAutograd with FlexAttention at 137 and 1,024 tokens and compare to dense SDPA, including every gradient. The paired native training benchmark uses CPU Inductor with SDPA, complete loss, backward, clipping, optimizer and reader updates. It alternates arm order with three warmups and ten timed steps each. On the release machine D2 measured 389.60 and D4 measured 385.20 tokens/s, a 0.98870 ratio. Timings depend on the machine. The 0.90 threshold here applies to this CPU fixture. The G4 ratio is unknown until real compiled BF16 FlexAttention runs are measured. On Linux, run `python -B check_v10_native.py` and `python -B bench_v10_cpu.py` in place of the Windows script, with a working C++ compiler.

The core audit runs 12 full-size updates per arm, 60 in total, on identical packed synthetic examples. Separate loops add 12 paired D0/D1 updates across two seeds in reversed order, 12 single-window calibration updates, 12 packed calibration updates and 26 compiled benchmark updates. That makes 122 full-size updates across the training loops. Isolated optimizer unit tests and the C5 one-step comparison are separate. The audit forbids network access and command execution. The native phase permits local compilation. Driver tests use an in-process fake transport, synthetic GPU reports, interrupted transfers, stale state, dropped acknowledgements and recovery. No CLI is invoked.

The light (`synthetic/v10_learning_curve.png`) and dark (`synthetic/v10_learning_curve_dark.png`) charts label all synthetic evidence. Five more pairs cover BPB, efficiency, CopyDoc calibration, speculative drafting and downstream scoring. A seventh local pair shows optimizer RMS in light (`synthetic/v10_calibration.png`) and dark (`synthetic/v10_calibration_dark.png`) modes. These small fixtures validate the pipeline. Draw quality conclusions only from held-out data across seeds.

The source SHA is computed over ordered filenames and binary SHA-256 digests in `PAYLOAD`. The manifest covers every ZIP member except itself. The adjacent ZIP sidecar covers the completed archive. Identical input files produce a deterministic archive. A new measured run changes timings and plots.
