# Kora v2.2 Ultra Architecture Arena

Step 11 compares six 12-layer byte-pair decoders at **60,310,672 trainable parameters**, **119,826,562 main matrix FLOPs per token** and **13.25 MiB of BF16 KV** each. The 1.05939 Mix BPB figure belongs to the supplied 256 MiB A5 run. This package contains synthetic CPU tests. It makes no claim about trained B-series BPB, GPU speed or a winning model.

## Reproduce the offline audit

Use Python 3.12 and the packages in `requirements-cpu.txt`. On the reference Windows host the CPU-only virtual environment supplies PyTorch and NumPy. The audit can also load the existing system wheels for plotting and tokenizers. From PowerShell run

```powershell
$python = 'python'
.\native_cpu.cmd $python
& $python -B -u .\check_v8_cpu.py --threads 5 --require-native --package
& $python -B .\run_v8_kora_v22.py --mib 256
```

The last line is an offline dry run. The native wrapper locates the x64 Visual Studio C++ tools and pins OpenMP, MKL and PyTorch to five threads. This avoids a Windows CPU FlexAttention workspace mismatch seen with an unconstrained OpenMP pool. A Linux CPU with a supported C++ compiler can run `python -B check_v8_native.py` instead. Native inference uses Inductor and FlexAttention with live skip and value gates. The standard `python -B check_v8_cpu.py` needs no compiler and checks native evidence when present. Its process hides CUDA, denies network and subprocess calls, and uses temporary generated data under this directory. The native pass permits local C++ compilation and blocks the cloud CLI and sockets.

- `audit.json` contains per-test evidence, per-step losses, gradient minima by family, numeric parity, driver fault histories and file hashes.
- `native.json` binds CPU Inductor evidence to source hashes. PyTorch 2.8 CPU Inductor supports FlexAttention inference. Training parity uses fullgraph AOTAutograd with the aot_eager backend at lengths 137 and 1,024, plus a separate BF16 fullgraph capture. Blackwell compilation, memory use, quality and latency require a future GPU run.
- `costs.csv` contains independently counted inference, training forward and backward work. `synthetic/` contains the resulting fixture scores, 5,000-draw intervals and ten English PNGs. Every fixture chart is labeled. The dark canvas is GitHub #0d1117.
- `ByteJEPA-Kora-v22-CPU.zip` is the standalone release. Its `.sha256` sidecar covers the archive. `SHA256SUMS.txt` covers individual files. The G4 upload contains only the 13 production modules.

## Controlled architecture changes

All widths and layer indexes below refer to the main decoder. Every contender retains the same single MTP block, static two- and three-token memory at L1 and L10, LatinXOR bank reads at L3, L6 and L9, DepthRoute checkpoints, CopyDoc with Witness and ConfidenceGuard, BOS-aware four-tap Canon filters, and per-head Q/K RMSNorm before RoPE. The base settings are width 512, eight query heads, four KV heads, head size 64, BPE vocabulary 16,384 plus a separate BOS input, context 1,024 and RoPE base 50,000. All models share the seed, token order and optimizer schedule.

| Contender | Streams | Main FFN widths by layer | Changes relative to B0 |
|---|---:|---|---|
| B0_KoraV21 | 2 | 1536 x 8, 1504 x 4 | Archived A5 reference |
| B1_mHC2_CanonNoGate | 2 | 1536 x 8, 1504 x 2, 1536, 1504 | Remove only the output gates and restore 32 L10 units |
| B2_mHC4_Sinkhorn | 4 | 1472 x 10, 1440 x 2 | Four-stream router |
| B3_ReLU2_FFN | 2 | 2304 x 8, 2256 x 4 | Squared ReLU |
| B4_UNet_ValRes | 2 | 1536 x 8, 1504 x 4 | Mirrored skips and token-dependent value routing |
| B5_KoraV22_Ultra | 4 | 2208 x 10, 2160 x 2 | All three upgrades |

**Reference integrity.** The preserved Step 9 implementation record reproduces the deployment digest in `a5_manifest.json`. The offline oracle checks the original hashes of the constructor, residual block, shared primitives and semantic bank after reversing local import changes and the optional value hook. It compares all state tensors by SHA-256, full packed log probabilities, hidden states, MTP outputs, routing choices, the training objective and every parameter gradient at seed 4829. B4 is also checked against the same initialization. The 12th-step CPU objective is compared with the recorded Step 9 value of 11.707704544067383. Neither audit nor training depends on another project folder.

**Residual routing.** Each sublayer has its own token-local router. The exact two-stream residual matrix has rows [p, 1-p] and [1-p, p]. Four streams use a 2048 by 24 projection for 16 matrix logits, four softmax read weights and four bounded positive write weights. A diagonal prior favors retaining the streams. Six unrolled FP32 row/column normalizations operate on a positive kernel with logits clipped to [-12, 12]. Six iterations alone can leave a substantial row error for adversarial inputs. The last column-normalized matrix receives a row-mean correction, followed by the smallest uniform lift and rescaling needed for nonnegativity. This preserves both marginals up to FP32 roundoff. The audit compares to a separate double-precision log-space calculation, enumerates all 65,536 signed support patterns and checks singular values. The spectral bound is for the residual mixer alone.

Four-stream projection weights total 1,179,648 versus 98,304 for two streams. Reducing the total SwiGLU width by 704 units saves exactly 1,081,344 weights. B1 spends its 49,152 removed gate weights on the L10 MLP. Squared ReLU applies down(relu(up(x)) ** 2), with 2*d*(3*w/2) weights versus 3*d*w for SwiGLU. The GEMM counts use the same equality. The draft MLP remains unchanged.

**Mirrored skips and value gates.** The outputs of encoder layers 0 through 5 feed the inputs to layers 11 through 6 at the same token. Zero-initialized gates are independent per stream. A5 already has 44 learned value logits, one per KV head in layers 1 through 11. B4 and B5 retain these intercepts and add 44 zero-initialized slopes. With H the head width, the mixing coefficient is

```text
signal = tanh(sum(V_l - V_0, over head features) / sqrt(H))
alpha  = sigmoid(intercept_lh + slope_lh * signal)
V_out  = (1 - alpha) * V_l + alpha * V_0
```

The first layer supplies the current chunk's reference values. Only the mixed result is stored as KV. The gate budget is 56 scalars for B4 and 68 for B5. An equal number of redundant pre-attention RMSNorm channel gains are fixed to one. Each gain can be folded exactly into its channel's four trainable Canon taps. This preserves step-zero behavior and avoids dead padding parameters. Early streams, skip inputs and reference values never persist across tokens. The audit reads actual decoder inputs and cache contents with all enhancements active. These checks cover six skip paths and 44 mixed KV heads per upgraded model.

## Cost and correctness conventions

The release counter uses `torch.utils.flop_counter.FlopCounterMode`, batch one, the full 1,024-token context, math SDPA and two FLOPs per MAC. It checks an independent formula for main, training-forward and total matrix work. The original matrix convention excludes pointwise work, route sorting, softmax, reductions and optimizer updates. Canon adds 98,304 MAC-equivalent FLOPs per token, making 119,924,866 with convolution. Training forward including MTP costs 146,040,962 matrix FLOPs per token. Forward plus backward and rematerialized vocabulary projections cost 471,677,318. The CSV also exposes stream read, write, mixing and skip MAC equivalents. Including these estimates gives 120,121,474 for B0, B1 and B3, 120,514,690 for B2, 120,133,762 for B4 and 120,539,266 for B5. Even the largest difference is below 0.35%. These estimates do not count every scalar operation or predict elapsed time.

BF16 KV comprises 12 MiB main, 0.25 MiB CopyDoc and 1 MiB MTP. The FP32 Canon history adds 147,456 bytes outside KV. The diagnostic last-stream snapshot adds 4,096 or 8,192 bytes. CPU parity uses FP32 caches, double accumulation for batch-one SDPA and small four-stream control projections, and a stable semantic tie policy. These CPU inference safeguards leave training and CUDA unchanged.

Each contender receives 12 full-size 1,024-token CPU updates with adaptive five-step Muon for all 60 trunk matrices and AdamW elsewhere. The audit exercises all 256 internal BOS layouts of a nine-token Canon input, future and prefix edits, embedding gradients, a second seed with uneven prefill partitions, committed and rejected BOS tiles, natural and forced MTP decisions, overflow reclamation and fullgraph FlexAttention versus SDPA with two changing masks.

## Evaluation and interpretation

The immutable `bytejepa-frontier-1` reader defaults to `/content/shared_cache_v7` and resolves `current_256.json` or `current_512.json`. It validates the content-addressed index, all 16 file hashes, tokenizer, source identity, per-domain budgets, document boundaries, frequency and token counts. Missing or corrupt generations fail closed. There is no corpus download, refit or cache write in the pilot. The offline checks generate separate, clearly synthetic examples for both byte budgets. The fixture tokenizer and cache writer live in the local test suite and are excluded from the G4 payload.

The shared schedule assigns each training target to exactly one document lane and keeps its BOS boundary. Mix BPB uses 45% English, 30% Cosmo and 25% code. Wiki remains separate. Repeat-Rare excludes the most common 20% of token IDs and counts subsequent occurrences in each document. Paired stratified bootstrap resamples whole documents with identical byte denominators and reports percentile 95% intervals over 5,000 draws for all 15 pair differences, including B5 minus B2. Document intervals condition on one training seed.

B1 minus B0 measures removal of the attention gate conditional on Canon and two streams. A complete three-way interaction would also need a matching two-stream gated model without Canon. B5 minus B2 bundles squared ReLU and the two skip mechanisms. Interpret these contrasts within their actual controls.

The frozen Bayesian Guard calibrates on the first eighth of each domain, tests overwrite examples and checks one-bit and five-bit regret bounds. Its internal B0 through B3 policy names are independent of contender IDs. ARC-Easy, HellaSwag and PIQA report raw and length-normalized accuracy. LAMBADA uses full-word exact match. HumanEval and MBPP score canonical code continuations in BPB. No benchmark code runs. Draft diagnostics include teacher-forced t+2 accuracy and greedy acceptance on up to 128 fixed 64-token prefixes per domain. One accepted proposal adds one token to the guaranteed main token per verification.

## Future runs on an assigned G4

Use one command at a time after the previous run has finished. Both commands select the existing session and leave it running with billing active. Use a fresh tag for a new job.

```powershell
& python -B -u .\run_v8_kora_v22.py --execute --keep-forever --config $ConfigPath --session $SessionId --tag arena_v8_256 --models B0 B1 B2 B3 B4 B5 --mib 256 --batch 12 --seed 4829 --compile --reuse-data-from /content/shared_cache_v7
& python -B -u .\run_v8_kora_v22.py --execute --keep-forever --config $ConfigPath --session $SessionId --tag arena_v8_512 --models B0 B1 B2 B3 B4 B5 --mib 512 --batch 12 --seed 4829 --compile --reuse-data-from /content/shared_cache_v7
```

The driver resolves the CLI using `shutil.which("colab")` only with explicit execution. Its operation allowlist is status, upload, exec and download. A fresh launch requires a unique tag, an idle G4 status, an independent Blackwell check, no compute processes, utilization at most 5% and at most 1,024 MiB in use. The launch rechecks the GPU and holds an exclusive supervisor lock. The pilot requires compute capability 12.0 and rejects a FlexAttention fallback when compilation was requested.

The driver waits three seconds after upload. Only read-only status, existence and heartbeat probes receive up to four additional attempts at three-second intervals on "Connection was lost". Upload and launch are never replayed. A failed acknowledgement triggers a read-only claim probe. Use `--resume arena_v8_256` or `--resume arena_v8_512` in place of the tag to reattach. Reattachment polls an existing job without restarting its optimizer. A 300-second kernel heartbeat is independent of progress downloads. Atomic CRC-checked progress snapshots and the final compact archive are saved in the corresponding local run folder.
