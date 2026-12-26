# Kora v2.7+ post-training

Keep this directory beside `kora_510m_prod/`. Use Python 3.11+, PyTorch 2.8, NumPy and `tokenizers`. Linux code grading requires `libseccomp.so.2`. SymPy is optional for bounded square-root and pi expressions. All inputs are local. Nothing launches a cloud session or downloads a dataset.

## Offline qualification

```sh
python -B check_posttrain_cpu.py
```

The CPU-only check writes `audit_posttrain_cpu.json`. It uses the production mini proxy, two threads, a real ByteLevel tokenizer fixture and synthetic tasks. The resume test uses two legal one-token answers per task. A separate mini policy learns competing character sequences during 60 fixture warmup steps. It then generates math answers and multiline Python without answer constraints for two real rollout, verification and update cycles. These fixtures measure software correctness only.

## Data

Use the original checkpoint-matched ByteLevel BPE JSON. All eight reserved IDs are checked. Conversation bodies may contain the think delimiters. BOS, EOS, role and end markers are inserted by the formatter.

Run `python -B dataset_manifest.py` to print the pinned recipe. Every training JSONL row needs `source`, `license` and `split`. Upstream rows also need the exact `revision`. Allowed sources include [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MBPP full](https://huggingface.co/datasets/google-research-datasets/mbpp) and [NuminaMath-CoT](https://huggingface.co/datasets/project-numina/NuminaMath-CoT). Keep attribution and upstream notices with your data. Use `owned-MIT` or another declared first-party hook only for material with those actual rights. No KodCode or unlicensed training source is admitted.

Examples for Stage 2, SFT, math RLVR and Python RLVR follow in that order. Use a separate first-party Stage 2 validation file with `"split":"validation"` and disjoint prompts.

```jsonl
{"source":"owned-MIT","license":"MIT","split":"train","prompt":"Describe a square.","response":"A square has four equal sides.","sampler":"sampled"}
{"source":"owned-MIT","license":"MIT","split":"train","messages":[{"role":"system","content":"Answer briefly."},{"role":"user","content":"Name a prime."},{"role":"assistant","content":"Seven."}]}
{"source":"owned-MIT","license":"MIT","split":"train","kind":"math","prompt":"Add 21 and 15.","answer":"36"}
{"source":"owned-MIT","license":"MIT","split":"train","kind":"python","prompt":"Define inc(x) to add one.","entry_point":"inc","solution":"def inc(x): return x + 1","tests":["assert inc(4) == 5","assert inc(-2) == -1"]}
```

Stage 2 accepts `messages`, `prompt` + `response`, or `text` prose documents (and rejects prompt-only RLVR tasks without responses). Official permissive `validation` splits of pinned upstream datasets (`gsm8k`, `mbpp`, `numina`) are accepted alongside first-party splits, while non-permissive licenses and test splits remain blocked. SFT accepts `prompt` or `question` with `response`, `solution`, `answer` or `code`. RLVR validates gold answers and checks Python reference and null implementations before sampling. Source rows repeat in file order. Prepare a balanced, deduplicated order before training. Split long examples at complete boundaries.

Place the following test files under `data/heldout/`. Keep them unchanged throughout the run.

| JSONL file | Rows | Required content |
| --- | ---: | --- |
| `humaneval.jsonl` | 164 | Original prompt, entry_point, test, task_id |
| `mbpp.jsonl` | 500 | Full test text, task_id, test_list, optional test_setup_code |
| `gsm8k.jsonl` | 1,319 | Main test question and answer |
| `arc_easy.jsonl` | 2,376 | Question, ID and choices |
| `arc_challenge.jsonl` | 1,172 | Question, ID and choices |
| `natural.jsonl` | One or more | Independent documents with text, license and optional ID |

[HumanEval](https://github.com/openai/human-eval/blob/master/LICENSE) is evaluated under its original task IDs. [ARC](https://huggingface.co/datasets/allenai/ai2_arc) is used only for exclusions. All stages reject exact NFKC/case-folded prompt hashes, normalized 13-word-gram overlaps (`r"\w+"`) and held-out MBPP IDs. Scans cover messages, solutions and tests when present. The guard cannot certify pretraining history or semantic paraphrases. Small split counts and constrained actions require `--mini-fixtures` on the CPU mini model.

## Stage 2 through evaluation

Run from this directory. The examples explicitly select CPU. The input may be a production `export.pt` with the matching `export.json`, a verified production resume checkpoint or a post-training checkpoint. Choose a separate output directory per stage.

```sh
python -B stage2_koraflash_mtp.py --device cpu --init data/base/export.pt --tokenizer data/tokenizer.json --train data/draft.jsonl --validation data/draft_val.jsonl --holdout data/heldout --out runs/flash --freeze-base --windows 4 --steps 2048 --resume auto
python -B stage3_sft.py --device cpu --init runs/flash --tokenizer data/tokenizer.json --train data/sft.jsonl --holdout data/heldout --out runs/sft --context 4096 --batch 1 --accumulate 8 --steps 4096 --neftune 1 --freeze-router-bias --resume auto
python -B stage4_rlvr_drgrpo.py --device cpu --init runs/sft --tokenizer data/tokenizer.json --train data/rlvr.jsonl --holdout data/heldout --out runs/rlvr --group-size 8 --prompts 4 --max-tokens 256 --steps 200 --beta-kl 0.02 --resume auto
python -B eval_posttrain.py --device cpu --checkpoint runs/rlvr --baseline runs/sft --tokenizer data/tokenizer.json --holdout data/heldout --train data/sft.jsonl --train data/rlvr.jsonl --output runs/paired.json --bootstrap 10000 --max-bpb-rise 0.03
```

- **Runtime precision and kernels:** On `--device cuda`, `--blackwell-triton` and `--checkpoint-blocks` default to `True`. Under `--precision auto`, Stage 2 (KoraFlash MTP) and Stage 3 (SFT) use BF16 autocast with TF32 enabled (keeping `PointerRows`, KL, log-ratios and router logits in FP32), whereas Stage 4 (Dr.GRPO RLVR) defaults to exact IEEE FP32 (`allow_tf32=False`) so incremental `KVCache` rollouts and full-sequence teacher replay match with `0` discrete MoE/SemBank route flips (`5.25e-6` max logp diff and `13.46 GiB` peak VRAM verified live on NVIDIA H100; `--precision bf16` remains explicitly selectable). On `--device cpu`, everything runs in deterministic FP32 with Triton and checkpointing disabled.
- **Stage 2** uses one no-hint masked proposal. Pending token `x[t]` and 256 prior projected five-tap rows predict `x[t+1]`. The adapter uses the real pre-route RMS anchors 0, 3, 6, 9 and 12 on the flagship. Both uses of the tied vocabulary and the taps are detached. Existing native causal MTP weights are preserved separately. KORA2 exports set `has_mtp` and preserve the original `koraflash.target_sha256` binding; if downstream SFT or RLVR mutates base weights while KoraFlash is frozen, `koraflash.stale_vs_target` is marked `true` instead of re-stamping the digest. The scheduling head is uncalibrated. For `--joint` the trunk receives base NLL and full-mixture KL to the fixed input model. The total is `L_base + lambda_mtp * L_mtp + beta_kl * KL(p_base || p_ref)`. Sampled draft labels default to 75% hard NLL plus 25% teacher KL. Greedy labels use hard NLL.
- **SFT** shifts labels per document and scores assistant content plus its end marker. A new BOS resets every conversation. Bounded head-wise NorMuon and AdamW use a cosine floor of 0.05. NEFTune scales per document. Usage commits happen after successful updates unless frozen.
- **RLVR** filters constant-reward groups before backward. Dr.GRPO divides by active sample count times the fixed horizon. `--norm-std` adds group population scaling. `--classic-grpo` also averages by response length. PPO clips at 0.80 and 1.28. `--epochs` reuses a fixed collection. `--speculative` enables exact one-proposal rejection sampling. The target law always supplies behavior scores. Replay checks ordered experts throughout the prompt and all live response rows. Any mismatch or FP32 log-probability error of at least 0.0001 aborts the update. With zero KL penalty, telemetry labels the sampled old-to-current KL separately from exact policy-to-reference KL. Trainer `pass@1` uses the mean of all draws and `pass@1_first` reports the first draw per group.
- **Evaluation** draws one greedy response per task, uses HumanEval completion and one public MBPP assertion by default, and reports strict and flexible numeric matches separately. It resamples paired task IDs or documents for 95% intervals. Natural BPB uses total UTF-8 bytes and the original DualCopyDoc mixture. Exceeding the relative BPB ceiling writes the report and exits unsuccessfully. Draft acceptance reports greedy equality and the sum of pointwise probability minima at temperature one.
- **Containment** uses an isolated working directory, restricted Python syntax and imports, separate assertion globals, process memory limits and per-test plus aggregate wall deadlines. The [Windows job](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects) permits one process. Linux adds a [seccomp allowlist](https://docs.kernel.org/userspace-api/seccomp_filter.html) and a process group. Unsupported Python features can fail grading. For hostile submissions use an unprivileged disposable host with no secrets or network access.

## Recovery and budget

Repeat the same command after interruption. `--resume required` refuses a fresh start. Same-directory atomic snapshots include model, draft, optimizer, RNG, data cursor, history and the hashed run contract. Recovery ignores corrupt generations and refuses changes to the stage implementation, inputs or schedule. Runtime limits can be extended on resume. An incomplete stage exits unsuccessfully and keeps a resumable snapshot. Keep the original initialization checkpoint available for the frozen reference. A completed stage publishes `export.pt`, `export.json` and `metrics.json`.

| Blackwell G4 allocation at 12.35 CU/h | CU | Billed hours |
| --- | ---: | ---: |
| KoraFlash | 30.0 | 2.43 |
| SFT | 24.7 | 2.00 |
| RLVR | 49.4 | 4.00 |
| Total | 104.1 | 8.43 |

These are planning limits. CPU qualification uses zero CU. A future explicitly selected `--device cuda` run checks elapsed time between updates and reserves 120 seconds. `--max-seconds` can shorten the run. The timer cannot enforce account billing, external idle time, unsaved work or overlong updates. Benchmark the eager FP32 path before budgeting full-scale runs. No G4 throughput or speedup has been measured here.
