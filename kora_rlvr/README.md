# Kora-150M-RLVR

Step 8 trains the 189,108,388-parameter Kora-150M-Instruct policy on executable Python tasks and checkable math. The SFT model is the fixed reference. The repository includes CPU audit scripts, an existing-session launcher, two rollout engines and an [aggregate comparison](../benchmarks/kora_150m_rlvr_comparison.json).

The local layout uses this directory beside `kora_150m/` and `kora/kora_rs/`. A sibling `kora_rs/` also works. The launcher bundles only the required source files. It never uploads local weights or a training corpus.

## Offline verification

Run the following in PowerShell from the `kora_rlvr` directory. The available CPU environment supplies Python 3.12, PyTorch 2.8, NumPy, tokenizers, requests and PyArrow. The native tests need Rust 1.89 or later, the locked crates already in the Cargo cache, and a C++17 compiler.

```powershell
$Python = 'python'
& $Python -B .\check_rlvr_cpu.py
& $Python -B .\run_kora_rlvr.py --keep-forever --dry-run --run-id preview
```

The CPU report (`audit.json`) covers the exact source inventory, full-size synthetic policy gradients, future and BOS isolation, score parity, independent loss calculations, source exclusions, verifiers, fault injection, checkpoint recovery and synthetic native generation. The separate native report (`audit_kora_rs.json`) covers the original full-size BF16 and Q8 suite, speculative rollback, configuration variants and memory checks. CPU audit mode hides CUDA, selects offline Cargo and blocks Python network attempts.

The audit also unpacks the source bundle into a temporary directory, imports modules in isolation, runs the native simulator tests there and compares microbatch gradients with a whole-batch NLL oracle.

The small end-to-end fixture first fits a synthetic policy to two competing answers. Native generation draws the actual responses. The math verifier grades them, the trainer runs an update, and the exported checkpoint is read by PyTorch and both native CPU paths. Its pass rate is a software check. It conveys no information about trained-model accuracy.

## Reconstructing the RLVR inputs

From this directory, download the **Instruct BF16** image from [v0.1.0](https://github.com/SizRex/kora/releases/tag/v0.1.0). Run the [CPU extractor](../kora_150m/restore_instruct.py) with a new destination. It checks the complete image, the payload and tokenizer digests, loads all model entries strictly, then requires a byte-identical KORA1 round-trip.

```powershell
python -B ../kora_150m/restore_instruct.py kora-150m-instruct-bf16.bin --out runs/recovered/sft
```

The resulting `model_bf16.pt` and `tokenizer.json` are inputs for a **new** run. Make them available at the worker's SFT directory under the mounted Drive before a live launch. The tokenizer SHA-256 is `e23b53f061b4ddd92e730108df0cd8ad8f5af23b307e90e67c87decd109d9833`. Re-serialization changes the PyTorch container hash. The original SFT export digest in the RLVR header was `b0642477cc09b34d6797f8a52f3655a61ac81dd1cede8f47477d252cc468ce2f`. A reconstructed export cannot authenticate an old optimizer checkpoint.

## Released RLVR settings

This **offline plan** matches all 34 settings in the [training summary](../benchmarks/kora_150m_rlvr_summary.json). The historical source bundle was `e3c856e7f59ac189a9b452b1e6256d0748d2af6b2f68267a7debc14545c2831c`. The public bundle has a separate fingerprint. A matching plan does not reproduce the original sampled rollouts.

```powershell
python -B run_kora_rlvr.py --run-id rlvr_repro --keep-forever --dry-run --cuda-arch 120 --rollout-engine kora-rs --batch 64 --steps 120 --prompts 8 --group-size 8 --max-tokens 320 --micro-batch 8 --epochs 1 --code-fraction 0.6 --lr 5e-6 --beta 0.08 --sft-anchor 0.02 --mtp-anchor 0.02 --workers 8 --gsm8k-eval 0
```

The generic G4 example below differs in ten fields. The release used 120 steps, 320 response tokens, microbatch 8, one epoch, 60% code, learning rate 5e−6, beta 0.08, SFT anchor 0.02, eight workers and all 1,319 GSM8K items. The example uses 200, 256, 4, two, 50%, 1e−5, 0.015, 0, four and a sample of 256 respectively. See [the release model card](../MODEL_CARD.md) for the noncommercial training-source notice.

## Existing-session commands

Before any future live run, select an existing idle G4 or A100, mount Google Drive at `/content/drive`, and make sure the SFT export and tokenizer are available in `/content/drive/MyDrive/Kora-150M/sft_01/sft/`. The training worker checks their identity and architecture. The commands below use the local configuration path and the existing session identifier, without provisioning or deleting an assignment.

```powershell
$Python = 'python'
$ConfigPath = Read-Host 'Path to your existing Colab CLI config'
$SessionId = Read-Host 'Existing idle GPU session ID'
$Lab = @('--config', $ConfigPath, '--session', $SessionId, '--keep-forever', '--execute')
```

### Probe data and isolation

```powershell
& $Python -B .\run_kora_rlvr.py @Lab --run-id rlvr_sources_01 --probe-rlvr-sources
```

This live preflight verifies anonymous access, complete viewer metadata, the exact revision and shard inventory, Parquet signatures, every pinned footer and column set, and all held-out counts. It exercises sandboxed reference verification and collects up to two usable records per training split. It does not start training. A training run repeats these checks and reports actual filtering counts for its own pool.

### Train and compare

Choose the command for the assigned device. Each invocation needs a fresh run ID. The G4 example uses a larger generation batch. Either command can use `--cuda-arch auto`.

```powershell
# G4, NVIDIA RTX PRO 6000 Blackwell, 96 GB
& $Python -B .\run_kora_rlvr.py @Lab --run-id rlvr_g4_01 --cuda-arch 120 --rollout-engine kora-rs --batch 64 --steps 200 --prompts 8 --group-size 8 --max-tokens 256 --mtp-anchor 0.02

# A100, 80 GB
& $Python -B .\run_kora_rlvr.py @Lab --run-id rlvr_a100_01 --cuda-arch 80 --rollout-engine kora-rs --batch 32 --steps 200 --prompts 8 --group-size 8 --max-tokens 256 --mtp-anchor 0.02
```

Use `--rollout-engine torch` for batched cached PyTorch generation. The native evaluator is used when available. `--gsm8k-eval 0` evaluates all 1,319 GSM8K test problems. The default uses the same seeded 256 problems for both checkpoints. `--no-evaluate` omits both evaluation passes. `--no-use-kodcode` excludes the noncommercial KodCode source.

The driver defaults to planning. Every invocation requires `--keep-forever`. Only `--execute` can enable transport. The operation allowlist contains `status`, `upload`, `exec` and `download`. Uploads settle for three seconds before launch. The driver requires confirmed directory absence before each attempt. A lost acknowledgement triggers inspection, and an existing directory prevents another launch. The remote launcher verifies the archive and source hashes before atomically claiming its directory. A random launch identifier distinguishes competing jobs.

A detached supervisor publishes state every ten seconds. The client polls that file and issues a read-only kernel heartbeat every 300 seconds. A failed heartbeat retries after 30 seconds. Interruption and `--monitor-timeout` detach the client. The assignment remains allocated and can continue consuming compute units after completion or failure.

### Reconnect or recover

```powershell
# Reconnect to an existing job without uploading or relaunching it
& $Python -B .\run_kora_rlvr.py @Lab --resume rlvr_g4_01

# Resume from a saved, unfinished checkpoint into a new directory
& $Python -B .\run_kora_rlvr.py @Lab --run-id rlvr_g4_02 --resume-from rlvr_g4_01 --cuda-arch 120 --rollout-engine kora-rs --batch 64 --steps 200 --prompts 8 --group-size 8 --max-tokens 256 --mtp-anchor 0.02
```

Recovery checks the reference digest, tokenizer, exact accepted task pool, exclusion digest, architecture and optimizer settings. It restores the FP32 policy, AdamW state, RNG and rollout cycle. A different accepted pool fails the resume check. No local checkpoint is sent to the VM.

The worker uses installed Python packages and Rust when available. On a fresh runtime it may install missing Python dependencies, `libseccomp2`, and a checksum-checked minimal Rust toolchain under the job directory. The CUDA toolkit and a BF16-capable PyTorch installation must already be present. The source probe skips the native build.

## Data contract

[The pinned manifest](rlvr_manifest.json) records anonymous Hub and dataset viewer metadata checked on 2026-12-23. All four sources returned public access, ungated repositories and non-partial size and Parquet inventories. These are counts of source rows before validation, deduplication and decontamination.

| Source | Admitted split | Rows | Files | License |
|---|---|---:|---:|---|
| [MBPP full](https://huggingface.co/datasets/google-research-datasets/mbpp) | train | 374 | 1 | CC BY 4.0 |
| MBPP full | validation | 90 | 1 | CC BY 4.0 |
| [KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1) | train | 484,097 | 15 | CC BY-NC 4.0 |
| [GSM8K main](https://huggingface.co/datasets/openai/gsm8k) | train | 7,473 | 1 | MIT |
| [NuminaMath-CoT](https://huggingface.co/datasets/project-numina/NuminaMath-CoT) | train | 859,494 | 5 | Apache 2.0 |

The training inventory totals 1,351,528 rows. The released RLVR policy enabled KodCode-V1, revision `97d81f0695ddd7c5c02bfe16436db9a17a4a21e5`, by Zhangchen Xu, Yang Liu, Yueqin Yin, Mingyuan Zhou and Radha Poovendran, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The adapter filters and reformats tasks. At least 267 of the 731 code pool items came from KodCode because the two MBPP splits contain at most 464 items. Per-source rollout counts are unavailable. The `use_with_caution` split, MBPP prompt and test splits, GSM8K test, and NuminaMath test are outside the training allowlist.

The bounded cloud pool defaults to at most 512 accepted tasks per split and at most 20,000 inspected rows per split. It streams selected Parquet columns through Kora's range reader. The exact accepted count can only be measured on the data. The split report separates duplicates, unsupported inputs, contamination, reference failures and accepted tasks. Prompt sampling balances code and math by default.

### Exclusion set

[The data adapter](rlvr_data.py) uses the upstream `kora_data.grams`, `blocked_strings` and `contaminated` functions. Its reference inventory narrows MBPP to the official 500-row test split, making the requested train and validation splits usable. GSM8K test questions and worked solutions extend the original inventory.

| Held-out split | Required rows |
|---|---:|
| HumanEval test | 164 |
| MBPP full test | 500 |
| GSM8K main test | 1,319 |
| ARC-Easy test | 2,376 |
| ARC-Challenge test | 1,172 |
| HellaSwag validation | 10,042 |
| PIQA validation | 1,838 |
| BoolQ validation | 3,270 |
| LAMBADA English test | 5,153 |

The worker rejects incomplete reference sets. It matches normalized 13-token sequences in the prompt, original solution, tests, transformed suite and rendered instruction. Exact normalized question matches also catch questions shorter than 13 tokens. MBPP test IDs are excluded independently. The report includes a digest of the exclusion inputs. Lexical filtering cannot rule out every paraphrase.

### Verification

Python solutions must expose the required functions. The data adapter extracts simple assertion suites, removes supported solution imports, and calls accepted zero-argument test functions explicitly. Complex fixtures and unsupported imports are skipped. The reference must pass, and an implementation that always returns `None` must fail. Gold solutions and hidden test bodies are excluded from training prompts.

[The verifier](rlvr_verify.py) dispatches isolated, one-shot Python children through the original Kora sandbox. Production requires disposable Linux under `/content`, `libseccomp.so.2`, restricted imports, a 384 MiB address-space cap, a four-second CPU cap and a wall timeout of 2.5 seconds by default, configurable up to three seconds. The production preflight requires pass, fail and timeout on the fixed fixtures with the Linux backend. Windows tests execute only the three built-in fixtures. No generated Python runs on Windows.

Math uses balanced `\boxed{...}` extraction or a complete final numeric field. Integers and fractions use exact rational arithmetic. Decimal comparisons use absolute tolerance of 1e-6. Commas, common unit suffixes, percentages, nested fractions, simple square roots and rational multiples of pi are supported. Ambiguous boxes and unsupported expressions fail closed. There is no model judge or expression evaluation.

Rewards are binary. A valid response ends with EOS or Kora's assistant END token. Repetition and incomplete responses receive zero even when they contain an answer. Evaluation preserves the original code benchmark parser and stopping protocol, separately from training reward rules.

## Policy and rollout semantics

- Defaults use eight prompts and eight completions each, temperature 0.8, top-p 0.95 and seed 42. Every response position has a deterministic SplitMix64 draw. Rows are isolated across batch boundaries and MTP rollback.
- Native generation writes a BF16 KORA1 image from FP32 masters through a reusable slab. Routing buffers stay in FP32. The bridge prefers `/dev/shm` with sufficient space and falls back to local temporary storage. A checksum is verified when Rust opens the image. No intermediate PyTorch checkpoint is required per cycle.
- CUDA samples the final CopyDoc mixture inside the graph. The PyTorch fallback shares Kora's layers, KV writes, pointer and BOS-aware masks. GPU KV storage is BF16. The reference and optimizer retain FP32 masters. A live startup check compares greedy CPU, CUDA graph and MTP output and repeats a seeded sampling batch before training.
- The policy stays in evaluation mode with autograd enabled for updates. Memory dropout and pointer dropout are disabled. The semantic EMA and routing biases remain frozen and are checked after each update.
- [The trainer](rlvr_train.py) projects only response positions. The last prompt state predicts the first supervised token. Padding, prompt labels, BOS and any suffix after generated BOS are masked. The target probability includes every matching pointer occurrence through the confidence-adjusted gate.
- The advantage is the reward minus the group mean. Uniform all-pass and all-fail groups contribute no loss. One replacement round is enabled by default. An entirely empty cycle leaves optimizer state untouched. Eight consecutive empty cycles raise a diagnostic error.
- The default denominator is the number of retained responses times the configured response budget. `--normalization tokens` switches to the actual total response-token count. Both use a shared denominator across all microbatches. PPO clips ratios to [0.80, 1.28] and uses the pessimistic surrogate for each advantage sign.
- With `d = log p_ref - log p_policy`, the KL penalty is `0.015 * (expm1(d) - d)`. The first live forward supplies detached old scores. Both epochs use the same old and reference scores. K3 has the exact forward-KL expectation under on-policy sampling. Temperature and nucleus truncation change the behavior distribution, so sampled KL is a diagnostic under the default rollout settings. For full-support policy sampling use `--temperature 1 --top-p 1`. Native FP32 reductions and PyTorch BF16 autocast can also differ near ties.
- One step is one rollout update with two PPO epochs by default. AdamW uses a 1e-5 peak, 5% warmup, cosine decay and gradient clipping at 1.0. Optional `--mtp-anchor` and `--sft-anchor` apply supervised losses to verified positive trajectories. MTP acceptance and benchmark retention must be measured after training.

Each metrics row includes `pass_rate`, `zero_var_groups_frac`, `mean_resp_len`, `eos_rate`, `distinct_4`, `echo_4`, `kl_div`, `clip_frac`, `copy_lambda`, `grad_norm`, verdict counts, domain counts, image timing and rollout throughput. Rollout metrics include rejected groups. Loss and gradient statistics describe the last optimizer epoch on retained groups.

## Outputs and time planning

The worker mirrors to `/content/drive/MyDrive/Kora-150M/<run_id>/rlvr/` every 50 updates and at completion. The folder contains standard `kora-150m-v1` inference weights, `latest.pt`, tokenizer, config, verified snapshot index, metrics and reports. The local client retrieves only compact reports under `run_<run_id>/`.

The paired report compares HumanEval and MBPP Pass@1, GSM8K exact answer accuracy, ARC-Easy and PIQA raw and normalized accuracy, and WikiText-103 perplexity. Each pair must have identical input digests. The final evaluation reloads the BF16 export, and the comparison flags observed regressions.

A 200-step planning example with 8 prompts, 8 completions, 160 tokens per response and 65% replacement groups generates about 3.38 million training tokens. Four full checkpoints write roughly 10.6 GB before readback. Allow about 30 to 65 minutes on G4 or 35 to 80 minutes on A100 including startup, verification, repeated native loads, both evaluations and Drive synchronization. These are unmeasured scenarios. Actual CU usage equals billed hours times the assignment's hourly rate, including retained idle time. At an illustrative 10 CU per hour the active window would cost roughly 5.0 to 10.8 CU on G4 or 5.8 to 13.3 CU on A100. No live sampling throughput, model-quality gain or current billing rate is asserted by this CPU release.
