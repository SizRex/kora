# Kora v2.1 Frontier Architecture Arena

Step 9 compares six 12-layer decoders at a fixed 60,310,672 trainable parameters. This directory is standalone. The CPU audit uses only generated examples and makes no service calls. No G4 training, quality result or speedup is implied by a synthetic score.

## Run locally

Use Python 3.12 with the CPU wheels listed in `requirements-cpu.txt`. From this folder in PowerShell, the release commands on the reference Windows host are

```powershell
$python = 'D:\ByteJEPA\.venv\Scripts\python.exe'
.\native_cpu.cmd $python
& $python -B -u .\check_v7_cpu.py --threads 5 --require-native --package
& $python -B .\run_v7_kora_v21.py --mib 256
```

The last command is a local dry run. The native check requires an x64 C++ compiler. The Windows wrapper locates the Visual Studio build tools and links c10 for PyTorch 2.8. On a supported Linux CPU, use `python -B check_v7_native.py` instead. The standard `python -B check_v7_cpu.py` runs the offline training and functional audit with no subprocesses. It also checks native evidence if present. The release includes the separate native inference report. The main audit hides CUDA and denies socket access, cloud calls and child processes.

- `audit.json` records every assertion group, measured gradients, numerical differences, cost rows and driver histories.
- `native.json` binds native CPU Inductor inference results to the tested model sources.
- `costs.csv` records full-context matrix work, draft costs, parameter groups and storage.
- `synthetic/` contains clearly labeled CPU fixtures, five light figures and five GitHub dark figures. These test the reporting path. They do not rank trained architectures.
- `SHA256SUMS.txt` and `ByteJEPA-Kora-v21-CPU.zip` cover the release. The cloud upload is a smaller allowlisted source bundle.

## Architecture and controls

The archived Step 6 implementation record supplies the V1 constructor, lookup, optimizer, data and evaluation protocol. No protected predecessor directory is needed at run time. The seeded V1 state-dictionary digest and packed reference scores are pinned by the audit. Layer indices are zero-based.

| Model | Change from V1 | FFN widths reduced from 1536 to 1504 | Draft depth |
|---|---|---|---:|
| A0_LatinXOR | Champion reference | None | 1 |
| A1_CanonConv | Two four-tap depthwise filters per layer | 11 | 1 |
| A2_GatedAttn_QKNorm | Headwise sigmoid output gates | 10 | 1 |
| A3_mHC | Two dynamic residual streams | 8, 9 | 1 |
| A4_MTP2 | Reuse the same MTP block twice | None | 2 |
| A5_KoraV21_Combo | Canon, head gates and two streams | 8, 9, 10, 11 | 1 |

Every model uses GQA with eight queries and four KV heads, width 512, head width 64, context 1024, RoPE base 50000, SwiGLU, BPE-16384, shared token/output weights and a separate BOS input. Static Engram at layers 1 and 10 hashes two- and three-token histories with a missing-history sentinel. Layers 3, 6 and 9 read a shared four-head, 64 by 64 semantic bank. The top eight additive pairs receive an XOR-indexed correction, then the best four are read. DepthRoute uses per-token depth checkpoints and first-layer value mixing. CopyDoc uses a single source, Witness confirmation and detached ConfidenceGuard. No recurrent delta branch is present.

**Canon.** Each branch applies a grouped causal convolution to the normalized residual input before the attention projections or the SwiGLU projection. An explicit four-tap stencil fuses the relative-position mask with the lag reads. A lag is legal only within its document. Initial lag weights are [1, 0, 0, 0]. The independent reference uses actual grouped Conv1d on separated documents. The decoder stages three normalized inputs per branch in a three-cell circular buffer and commits only the verified prefix.

**Attention.** V1 already applies per-head RMS normalization to Q and K before RoPE. A2 and A5 retain it and multiply each attention head by a sigmoid of a learned scalar before the output projection. A full elementwise gate costs 3,145,728 weights and would remove 2,048 FFN units in total. Headwise gating costs 49,152 weights and removes only 32 units. This keeps the test focused on gating while preserving nearly all MLP capacity.

**Hyper-connections.** Each branch reads two streams using a convex mixture, writes with positive gates, and mixes residuals through [[p, 1-p], [1-p, p]]. The sigmoid parameterization is the exact two-stream Sinkhorn solution. Its singular values are 1 and abs(2p-1). The bound applies to the residual mixer alone. Two streams avoid iterative normalization and halve the activation width of a four-stream alternative. The streams start with opposite small offsets. A 60/40 readout feeds DepthRoute, semantic and static reads, and the final normalization. Memory corrections are added to both streams. No residual state travels between tokens. The cache keeps the last pair solely for parity diagnostics.

**Drafting.** At column s, draft 1 combines the hidden state at s-1 with the known token at s and predicts s+1. Draft 2 uses draft 1 at s-1 and predicts s+1 from an origin at s-2. The corresponding relative positions must be at least one and two. BOS clears inherited states and resets attention for both passes. A4 averages both losses under the original 0.30 coefficient. The main base-loss anchor is 0.08 and the z-loss coefficient is 0.0001. No extra copy loss was introduced. Independent draft KV histories support full, partial and rejected prefixes. The main CopyDoc distribution is always the verifier.

## Cost conventions

| Model | Parameters | Main matrix FLOPs/token | Training forward | Training forward + backward | All BF16 KV MiB |
|---|---:|---:|---:|---:|---:|
| A0 | 60,310,672 | 119,924,866 | 146,139,266 | 471,972,230 | 13.25 |
| A1 | 60,310,672 | 119,826,562 | 146,040,962 | 471,677,318 | 13.25 |
| A2 | 60,310,672 | 119,924,866 | 146,139,266 | 471,972,230 | 13.25 |
| A3 | 60,310,672 | 119,924,866 | 146,139,266 | 471,972,230 | 13.25 |
| A4 | 60,310,672 | 119,924,866 | 172,353,666 | 567,392,646 | 14.25 |
| A5 | 60,310,672 | 119,826,562 | 146,040,962 | 471,677,318 | 13.25 |

The 60,310,672 total follows the V1 convention and includes 3,672,704 draft-only parameters. The main path uses 56,637,968 parameters. Main KV is 12 MiB at context 1024, CopyDoc KV is 0.25 MiB, and each draft adds 1 MiB. Canon adds 147,456 FP32 history bytes. The two-stream diagnostic pair is 4,096 bytes. The Bayesian adapter has 16 bytes of persistent state.

The CPU counter uses math SDPA, one full 1024-token sequence, dense QK and AV products and two FLOPs per MAC. It verifies inference, training forward and backward including checkpointed vocabulary projection recomputation. Pointwise operations, gathers, softmax, routing sorts and optimizer work are outside that convention. A1 and A5 move 98,304 FLOPs from matrices into the explicit depthwise stencil under the two-FLOP MAC convention. All six have exactly 119,924,866 main matrix plus convolution FLOPs per token. One draft adds 26,214,400 forward matrix FLOPs and 95,420,416 training matrix FLOPs per token. The training difference in A4 is intentional. The iso-FLOP comparison applies to main inference. Muon work is listed separately per update.

## Evaluation and audit

The v6 immutable cache schema is `bytejepa-frontier-1`. The pilot checks the index hash, payload hashes, byte totals, source identity, vocabulary, document boundaries and frequencies. It reads a matching v6 generation in place. A fresh generation is published only on the assigned GPU runtime under `/content/shared_cache_v7`. Exact 256 and 512 MiB budgets use largest-remainder apportionment. One shuffled document-to-lane schedule and one tokenizer are shared across contenders. The reference batch is 12 and the seed is 4829. The same 60 hidden matrices use the five-step adaptive Muon rule. AdamW updates all other trainables. Both share the warmup and cosine schedule.

Mix BPB weights English 45%, Cosmo 30% and code 25%. Wiki is separate. Repeat-Rare excludes the most common 20% of token IDs and counts subsequent occurrences in a document. The paired stratified bootstrap uses 5,000 document draws, identical byte denominators, all pair contrasts and percentile 95% intervals. The frozen Bayesian Guard holds out the first eighth of each domain for B1 calibration, evaluates B0 through B3 and also tests synthetic overwrite records. B3 is checked against the one-bit Kora and five-bit best-of-16 bounds. Downstream likelihoods cover ARC-Easy, HellaSwag, PIQA, LAMBADA, HumanEval and MBPP. Code metrics score canonical continuations in BPB without executing code.

Draft diagnostics report teacher-forced t+2 accuracy and A4 t+3 accuracy. Up to 128 fixed 64-token prefixes per domain also measure first acceptance, joint acceptance, second acceptance given the first, and mean tokens per greedy verification. Throughput gains require a separate timing measurement. The audit checks the batched estimator against actual cached verification.

Full-size CPU checks use 12 updates per contender at batch one and context 1024. The compiler tests run the production training closure with CPU FlexAttention and AOTAutograd (`aot_eager`, fullgraph, length 137, two masks), plus native Inductor inference (length 128). An additional BF16 autocast smoke test captures the complete training graph and checks all gradients. PyTorch 2.8 CPU Inductor supports FlexAttention inference only. On CPU the attention inputs are materialized contiguously to avoid a fused V-view offset issue. CPU inference orders nearly tied semantic candidates by slot within the existing 2^-15 decode tolerance. A second seed exercises uneven cache partitions at lengths 64, 128, 255 and 513. Batch-one CPU inference uses a 16-row minimum for small projections and double accumulation for SDPA to reduce shape-dependent drift. KV remains FP32 for the parity checks. GPU scoring and the V1 training equations retain the original shortlist. No GPU backend or throughput is certified by these tests.

## Assigned G4 run

Run only after the offline audit passes and the assigned G4 session is idle. The following PowerShell commands are alternatives. They use the existing session alias and leave billing active. No cloud command was executed by the CPU audit.

```powershell
Set-Location 'kora_v21'
python -B -u .\run_v7_kora_v21.py --execute --keep-forever --config $ConfigPath --session $SessionId --tag arena_v7_256 --models A0 A1 A2 A3 A4 A5 --mib 256 --batch 12 --seed 4829 --compile
python -B -u .\run_v7_kora_v21.py --execute --keep-forever --config $ConfigPath --session $SessionId --tag arena_v7_512 --models A0 A1 A2 A3 A4 A5 --mib 512 --batch 12 --seed 4829 --compile
```

For a lost local connection, use the same session and `--resume arena_v7_256` or `--resume arena_v7_512` in place of `--tag`. Resume reattaches to the running job without uploading or relaunching it. It does not restart an interrupted optimizer. A fresh launch requires a fresh tag.

The allowlist contains only status, upload, exec and download. The driver requires a G4 status, an absent run directory and an explicit existing session. It waits three seconds after upload and retries a failed launch at most four times, only after an unambiguous absent-directory probe. The worker claims the directory atomically. An uncertain claim permits status polling only. A 300-second kernel heartbeat runs independently from progress downloads. CRC-checked snapshots are published after every contender. The final compact ZIP contains only the report inventory. No runtime creation or termination operation exists.

### G4 planning range

| Budget per model | Tokens across six | Estimated time | Estimated usage |
|---|---:|---:|---:|
| 256 MiB | 394.8M | 42 to 64 min | 8.65 to 13.17 CU |
| 512 MiB | 789.6M | 72 to 104 min | 14.82 to 21.41 CU |

This is a planning model. The observed 60M A100 reference was about 161k tokens/s. Applying the reported 1.45x G4 gain from the larger model gives an optimistic reference near 233k. The estimates use 165k to 220k effective training tokens/s across variants, plus 12 to 24 minutes total for startup, compilation and evaluation, at the supplied 12.35 CU/hour. Actual corpus preparation, compiler behavior, benchmark duration and throughput may differ. The estimate excludes idle billing after the run. The driver always retains the runtime.
