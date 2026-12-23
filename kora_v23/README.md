# Kora v2.3 | Matched Transformer arena

Step 13 tests the full Kora stack against a dense language model of exactly the same trainable size. It also isolates the contribution of four architectural or optimizer changes and one incremental decay change. The release contains generated English fixtures and CPU measurements. It contains no training corpus, model checkpoint, credentials or measured G4 result.

## What is matched

Each arm has 12 decoder layers, hidden width 512, eight query heads, four KV heads, head size 64, per-head Q/K RMSNorm, a 1,024-position window, RoPE base 50,000, and one plain SwiGLU draft block. A 16,385-row input embedding supplies the first 16,384 rows of the output head. Input-only BOS is 16,384. Every model has **56,637,968 main + 3,672,704 draft = 60,310,672 trainable parameters**.

| Arm | Change | Main matrix FLOPs/token | With Canon | BF16 KV |
|---|---|---:|---:|---:|
| T0_VanillaTransformer | Dense pre-norm SwiGLU control | 138,413,056 | 138,413,056 | 13.00 MiB |
| C0_FastUltra | Two streams, no output gate, ReLU2, mirrored skips and V0 | 119,826,562 | 119,924,866 | 13.25 MiB |
| C1_SinkAttn | C0 plus learned zero-value attention sinks | 119,826,562 | 119,924,866 | 13.25 MiB |
| C2_pRoPE | C0 with half the original frequency pairs rotated | 119,826,562 | 119,924,866 | 13.25 MiB |
| C3_ContextEngram | C0 with tied context matching at two memory reads | 119,826,562 | 119,924,866 | 13.25 MiB |
| C4_NorMuon | C0 with row normalization after polar5 | 119,826,562 | 119,924,866 | 13.25 MiB |
| C5_NorMuon_CWD | C4 with sign-gated Muon decay | 119,826,562 | 119,924,866 | 13.25 MiB |

**T0 allocation.** Embedding, final norm, GQA projections and ordinary RMSNorm gains leave 38,797,328 weights for FFNs. Each bias-free SwiGLU unit costs 3 x 512 = 1,536 parameters. The remainder is 1,040. Round up to 25,259 units and absorb the excess 496 gains of the final pre-FFN RMSNorm into the columns of both SwiGLU input projections. These channels have fixed unit gain at initialization. This preserves the represented function but changes the parameterization. Eleven layers use width 2,112 and the last uses 2,027. Every element participates in inference. The FFNs have 38,797,824 weights, 10,633,728 more than Kora. T0 has no hash tables, semantic readers, copy path, depth router, hyperconnections, Canon, skips, value residual or learned sinks. Its Bayesian report is explicitly marked `applicable=false` and `mode=base_only`.

**C0 allocation.** Layer numbers start at zero. Each of the 24 branch inputs has a four-tap BOS-aware Canon filter and a two-stream connection. The mixing matrix has diagonal p and off-diagonal 1-p. Attention has no output gate. Layers 8, 9 and 11 use width 2,256 and the others use 2,304, exactly 1.5 times the corresponding 1,504 and 1,536 SwiGLU widths. Six paired skips connect 0 to 11 through 5 to 6. The 12 skip scalars and 44 token-dependent V0 slopes replace 56 pre-Canon gains, with per-layer counts `2 6 6 6 6 6 4 4 4 4 4 4`. Static bigram and trigram tables, a shared LatinXOR product-key bank at 3/6/9, DepthRoute and CopyDoc with Witness and detached ConfidenceGuard remain active. C1 folds eight more gains at each layer for 96 FP32 sink logits, bringing the total to 152. A gain commutes with all four taps in its channel. The audit checks non-unit gains and the C1 shadow with sinks disabled.

**Cost convention.** Two operations per MAC, dense square QK and AV at batch one and T=1,024. The main matrix count includes the tied vocabulary head. The four-tap stencil adds 98,304 equivalent FLOPs outside PyTorch's matrix counter. The draft adds 26,214,400 matrix FLOPs per token. Full training with backward and both CE replays costs 527,436,800 matrix FLOPs/token for T0 and 471,677,318 for each C arm. T0 has 15.42% more main matrix-plus-Canon work. Normalization, top-k, gating, softmax, stream arithmetic and optimizer work are outside that convention. See [costs.csv](costs.csv) for the separate estimates, actual storage and independent PyTorch counts.

KV includes 12 MiB of trunk state and 1 MiB for MTP. Only Kora adds 0.25 MiB of pointer KV. The 144 KiB FP32 Canon ring, token IDs, alignment, stream snapshot and transaction scratch are separate. The primary parity test uses FP32. An additional CPU test sets `model.cache_dtype = torch.bfloat16` before cache allocation. It compares a full pass with matching per-write rounding to differently partitioned cached passes. Sensitive CPU reductions use higher precision in both reference modes to stabilize hard memory choices and BF16 rounding. Both modes also run a full-window seed-9059 check with eight uneven chunks ending in a single-token decode. The test requires bit-identical stored trunk and pointer KV and checks draft and rollback errors separately. Quantized and unquantized outputs need not be identical. No FP32 shadow KV is retained.

## Mechanics and controls

- C1 multiplies each real attention output by `sigmoid(logsumexp(real_scores) - sink)`. A two-element FP32 softmax computes this sigmoid using the real-key LSE and the sink logit. Its backward uses the small sink probability directly. Both Flex outputs remain differentiable. The implementation selects [return_aux in PyTorch 2.14](https://docs.pytorch.org/docs/2.14/nn.attention.flex_attention.html) or [return_lse in 2.8](https://docs.pytorch.org/docs/2.8/nn.attention.flex_attention.html) before compilation. Its CPU oracle appends a physical zero-value slot in FP64. The CUDA pilot requires a fullgraph BF16 gradient preflight before C1, even for an eager training request. It checks outputs, natural-log LSE, dQ, dK, dV and dSink at lengths 137 and 1,024 with two packed layouts and one single-document layout. A missing gradient, nonfinite value, zero sink gradient or relative L2 error above 2% aborts the arm. No CUDA check has been claimed from the CPU release.
- C2 rotates (j, j+32) for j=0..15 using the original 64-channel grid. The other pairs pass through intact. The draft keeps full RoPE.
- C3 computes v = Wv(e) once. A scalar sigmoid gate reads the concatenation of `RMS(h) * RMS(v) / sqrt(512)` and e in FP32 at L1 and L10. The first 512 gate coefficients start at one. A shared row dropout draw blanks both reads and returns the input exactly.
- C4 tracks a 0.95 EMA of each physical output row's mean squared polar update. It divides by the row RMS plus 1e-8, then rescales each matrix to its original Frobenius norm. The extra 52,080 FP32 state values take 208,320 bytes. C5 decays only pre-step coordinates for which `weight * direction > 0`. The update itself always applies. Both arms have the C0 inference graph.
- All arms optimize the same 60 trunk matrices with Nesterov Muon, momentum 0.95, adaptive polar5, peak LR `0.02 * sqrt(max(1, rows/cols))` and decay 0.03. AdamW uses betas 0.9/0.95 and peak 0.0004, with 5x for memory values and 2x for keys. Embeddings and scalar controls have no decay. Global clipping is 1. Training load counters use slot IDs in ascending order with the matching probabilities. The actual weighted read retains its original ranking and summation order. The shared schedule warms up and decays to a 10% cosine floor.
- The one-step draft fuses the previous hidden state and current known embedding. BOS invalidates that path. T0 minimizes main + 0.30 draft. Kora also retains its 0.08 base-head anchor. Both main and draft include the same 1e-4 training z-loss. The learning curves compare held-out BPB to avoid the difference in training objectives.

## Offline verification

Use Python 3.12 from the extracted package directory. Install [requirements-cpu.txt](requirements-cpu.txt) in an isolated environment before going offline if the wheels are missing. The CPU audit itself forbids network access and child processes. Native Inductor runs separately and permits the local compiler. On Windows, use an x64 MSVC installation with the C++ build tools.

```powershell
python -m pip install -r .\requirements-cpu.txt
.\native_cpu.cmd
python -B -u .\check_v9_cpu.py --threads 5 --require-native --package
python -B .\run_v9_kora_v23.py --models T0 C0 C1 --mib 256 --seed 4829 --compile
```

The last command is a local dry run. The native script also accepts a Python executable as its first argument. CPU Inductor 2.8 uses the dense factorization for C1 and FlexAttention for other arms. Fullgraph AOTAutograd exercises actual FlexAttention, including C1 LSE and backward. Without a local compiler, a previously verified native report can be reused only when its input digest matches. A full rerun writes fresh timings and archives.

[The separate AuxRequest check](aux_api.json) uses the actual PyTorch 2.14.1 CPU wheel. In that build CPU FlexAttention rejects gradient-bearing Q/K/V. The test compares Flex output, LSE and the subsequent sink gradient against FP64 at both lengths and precisions. It also checks a compiled dense C1 backward across all parameters. The 2.8 release check independently verifies all four Flex gradients. To regenerate the modern evidence, use a second environment with the same dependencies and `torch==2.14.1+cpu`, run `python -B check_v9_aux.py` there and return to the 2.8 environment for `python -B check_v9_cpu.py --require-aux --require-native --package`.

[Audit evidence](audit.json) covers all 84 full-size 1,024-token updates, optimizer group norms, per-tensor gradient coverage, 256 Canon layouts, future and cross-BOS isolation, every verification commit length, forced draft acceptance and rejection, context reclamation, BF16 autocast, paired bootstrap and driver fault injection. [Native evidence](native.json) records per-arm inference errors. [Synthetic results](synthetic/results.json) and [plots](synthetic/v9_learning_curve.png) use generated inputs. A [second CPU experiment](synthetic/replication.json) executes 12 additional full-size updates across T0 and C0 with two real shuffles and initializations, seeds 4829 and 9059, opposite model order and 3,072 synthetic targets per arm per seed. The 96 total updates are a systems check. They cannot measure architectural superiority on the real distribution.

The ZIP contains a flat runnable package and a synthetic subdirectory. [SHA256SUMS.txt](SHA256SUMS.txt) covers the contents other than the manifest itself. The adjacent `ByteJEPA-Kora-v23-CPU.zip.sha256` records the archive digest. To verify the extracted files in PowerShell, run

```powershell
Get-Content .\SHA256SUMS.txt | ForEach-Object {
    $Expected, $File = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash -ne $Expected) {
        throw "Checksum mismatch for $File"
    }
}
```

## G4 runbook

Use the extracted package unchanged. The driver validates the CPU audit against the local payload and sources before execution. Set `$ConfigPath` and `$SessionId` to an existing session's configuration and identifier. The commands below consume compute only when you choose to run them. The assigned runtime must already have an immutable, verified `bytejepa-frontier-1` generation at `/content/shared_cache_v7` for the requested byte budget. The pilot has no corpus download fallback. The supervisor may install missing NumPy, tokenizers or Matplotlib packages on that runtime.

To run all seven contenders at 256 MiB with the first seed, use

```powershell
$ConfigPath = Read-Host "Existing session configuration path"
$SessionId = Read-Host "Existing idle G4 session ID"
$Driver = ".\run_v9_kora_v23.py"
$Common = @("--execute", "--keep-forever", "--config", $ConfigPath, "--session", $SessionId,
            "--batch", "12", "--compile", "--reuse-data-from", "/content/shared_cache_v7")
python -B -u $Driver @Common --tag arena_v9_256_s4829 --models T0 C0 C1 C2 C3 C4 C5 --mib 256 --seed 4829
```

For a paired replication, run the second seed after the first job finishes. Reverse model order to help detect timing and warm-cache effects. Analyze the verified results locally.

```powershell
python -B -u $Driver @Common --tag arena_v9_256_s9059 --models C5 C4 C3 C2 C1 C0 T0 --mib 256 --seed 9059
python -B .\v9_compare.py .\run_arena_v9_256_s4829 .\run_arena_v9_256_s9059 --output .\paired_256.json
```

To test just the primary comparison at a larger budget, run a separate pair. Keep the two byte budgets in separate analyses.

```powershell
python -B -u $Driver @Common --tag arena_v9_512_s4829 --models T0 C0 --mib 512 --seed 4829
python -B -u $Driver @Common --tag arena_v9_512_s9059 --models C0 T0 --mib 512 --seed 9059
python -B .\v9_compare.py .\run_arena_v9_512_s4829 .\run_arena_v9_512_s9059 --output .\paired_512.json
```

To reattach to an existing job after a disconnect, use its tag. Resume reads the remote state without uploading or relaunching. It does not restore lost model weights after runtime destruction.

```powershell
python -B -u $Driver @Common --resume arena_v9_256_s4829
```

The driver resolves the CLI on PATH. Only status, upload, exec and download are allowed. The explicit keep flag is mandatory for execution and resume. The driver never creates or stops a runtime. **The session remains billable after completion.** A new launch checks the assigned G4 twice, including immediately before claiming the directory under a lock. It requires one RTX PRO 6000 Blackwell, 0 to 5 percent activity, 0 to 2,500 MiB allocated and zero compute PIDs except the notebook kernel itself. Malformed device output fails closed. Upload is followed by a three-second wait. Read-only probes retry a lost connection up to four times. The kernel heartbeat interval is 300 seconds. A lost launch acknowledgement triggers a read-only claim check. Launch is never replayed.

## Interpreting the results

The same shuffled document lanes, BPE vocabulary, valid targets, initialization seed, batch, optimizer schedule and context are used within a run. English, Cosmo and code contribute 45%, 30% and 25% of Mix BPB. Wiki is held out separately. Rare targets repeat within a document and fall outside the most frequent fifth of the training vocabulary. Scores include per-document numerators and byte denominators. The bootstrap uses 5,000 paired within-domain document resamples. These intervals describe document variation at one training seed.

Each local `run_<tag>` directory receives state and event logs, atomic progress snapshots and a checked `compact.zip`. The archive contains the manifest, state, costs, results, bootstrap and six light/dark PNG pairs. The plot families are `v9_bpb`, `v9_efficiency`, `v9_bayes_guard`, `v9_draft`, `v9_benchmarks` and `v9_learning_curve`. C0 is the delta reference. The primary callout uses C0 minus T0. HumanEval and MBPP report reference continuation BPB. They do not measure pass rates.

- `results.json -> model -> train.history` records every update, cumulative valid targets, objective, main loss, pre-clipping gradient norm, active training seconds and synchronized elapsed seconds. Time begins before model-specific setup and includes preflight, compilation, the optimizer, logging and interim probes. It excludes shared data loading, model construction and final evaluation. Throughput excludes five warmup steps and the probes. Equal elapsed time approximates equal cost only at the same billing rate.
- `train.validation` measures a fixed SHA-256-identified sample before training and at 20 evenly spaced step boundaries. It uses up to eight documents per domain and the first 512 tokens of each. The two learning-curve panels use these same validation points. Full validation remains the primary equal-token score.
- `v9_compare.py` rejects duplicate seeds, mismatched model sets, budgets, hardware, payloads, probes and cache fingerprints. It reports C0 minus T0 and every included C arm minus C0. Default wall time is the latest common observed time across runs for that pair. An optional `--seconds` selects a predeclared common time. The report retains interpolation brackets, last-observed scores, individual seed differences, their mean and sample SD. It refuses extrapolation. Two seeds are an initial replication. A claim of general superiority requires consistent evidence across seeds, domains and time budgets.
