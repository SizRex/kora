# Kora-150M

`Kora-150M` is an autoregressive English + Python + Math decoder with a `2,048`-token context window, using the `kora-150m-v1` checkpoint format. Trained from scratch on **10B tokens** on a **single Google Colab A100-80GB GPU** (reported durations of ~41.5 hours pretraining and 35 minutes SFT, raw timing logs unavailable).

See [`costs.csv`](costs.csv) for exact parameter and FLOP counts across presets, and [`hf_manifest.json`](hf_manifest.json) for all 18 training datasets and 9 evaluation sets.

---

## Architecture & Parameter Budget

| Metric (Standard `Kora-150M` Preset) | Value |
|---|---:|
| Total parameters (with MTP `k=1`) | 189,108,388 |
| Core inference parameters (without MTP) | 180,453,668 |
| Dense budget parameters (with MTP) | 155,553,956 |
| Static Engram tables (L2, L12; 0-indexed) | 25,165,824 |
| SharedSemBank values (`4 × 128 × 128 × 128`, L4/L8/L12) | 8,388,608 |
| MTP `k=1` draft block | 8,654,720 |
| Forward matrix FLOPs / token (main model) | 395,150,978 |
| Forward matrix FLOPs / token (with MTP) | 469,075,586 |
| Muon orthogonalization FLOPs / optimizer step | 2,115,271,393,280 |
| Full BF16 KV cache (main + CopyDoc + MTP, `B=1, T=2048`) | 34.5 MiB |
| Exported `model_bf16.pt` tensor payload | 378,503,496 bytes |

Standard preset flags:

```text
--static-engram --semantic shared --copydoc single --witness --confidence-guard
--base-anchor 0.08 --depth-route --mtp --mtp-weight 0.30 --optimizer muon
```

- **Backbone:** 16 layers, `d=768`, GQA `12 Q / 4 KV` heads (`head_dim=64`), SwiGLU `ff=2560`, RoPE `θ=50,000`, tied byte-level `BPE-32,768` tokenizer with isolated digits and 8 control tokens.
- **Static Engram:** a `262,144 × 64` bigram table and a `131,072 × 64` trigram table, both reused at layers 2 and 12 (0-indexed), cleanly reset on document BOS boundaries.
- **SharedSemBank:** `4` Product-Key heads (`128 × 128` grid, `128`-dim values) shared across layers 4, 8, and 12. Top-4 normalized cosine addresses per head; EMA load-balancing bias affects routing selection only (75% local reader load + 25% shared bank load), never distorting read weights.
- **DepthRoute:** cross-layer residual value shortcut (`V0`) and periodic RMS-normalized depth aggregation every 4 layers.
- **Single CopyDoc + Witness + ConfidenceGuard:** causal in-document pointer using key `h_{s-1}` for observed token `x_s` (`s ≤ t`), Witness alignment boost on consecutive matches, and `ConfidenceGuard` conditioned on detached `log p_max` of the base LM head. Trained with exact chunked mixture loss `(1 - λ) P_LM(y) + λ Σ_s α_s 1[x_s = y]` without materializing full `[B, T, V]` tensors in autograd.
- **MTP (`k=1`):** lightweight 1-step draft block predicting `x_{t+2}` from `h_t` and `x_{t+1}` with full transactional KV/CopyDoc/Witness rollback on rejected proposals (`86.6%–90.3%` bit-exact acceptance on trained checkpoints).

---

## Optimizer & WSD Schedule

| Hyperparameter | Phase A (Plateau, 85%) | Phase B (Annealing Decay, 15%) | Phase C (SFT, 100M) |
|---|---:|---:|---:|
| AdamW Peak LR | `5.6e-4` | WSD cosine → 5% | `1.0e-4` |
| Muon Base Peak LR (before `sqrt(rows/cols)`) | `0.02` | WSD cosine → 5% | `0.00357` |
| Base LM Anchor Weight | `0.08` | `0.08` | `0.12` |
| Pointer Dropout | `0.10` | `0.10` | `0.10` |
| MTP Loss Weight | `0.30` | linear `0.30 → 0.10` | `0.10` |
| Semantic EMA Bias | active | frozen on final 5% of decay | frozen |

- **Adaptive Muon + AdamW:** 5-step Newton-Schulz Muon (`momentum=0.95`, `wd=0.03`, aspect-ratio LR scaling `sqrt(max(1, rows/cols))`) on all 80 2D hidden matrices (`q, kv, out, up, down`) of the main decoder; AdamW (`β=(0.9, 0.95)`) on embeddings, norms, keys (`2×` LR, `wd=0`), memory values (`5×` LR, `wd=0`), gates, and MTP. Global grad norm clip `1.0`, `z-loss = 1e-4`.
- **FlexAttention + `torch.compile`:** `--attn auto` verifies forward/backward `FlexAttention` block masks on CUDA with document-boundary isolation (falling back to mathematically identical causal SDPA if unavailable). Peak throughput on A100-80GB: **90.5K tok/s** (`micro_batch=32, ce_chunk=2048, compile=True`).

---

## Training Data & Contamination Control

All 18 training datasets in [`hf_manifest.json`](hf_manifest.json) are public ungated Hugging Face Parquet / JSONL streams (`partial=true` viewer endpoints are rejected).

### Pretraining Curriculum (Phase A: 8.5B → Phase B: 1.5B)

| Dataset | Phase A | Phase B | Notes |
|---|---:|---:|---|
| SmolLM FineWeb-Edu Dedup | 40% | 25% | Phase B filtered to `score ≥ 4` |
| DCLM-Edu | 15% | 10% | Full Parquet tree |
| SmolLM Cosmopedia-v2 | 10% | 10% | English synthetic educational text |
| Wikipedia (`20231101.en`) | 3% | 5% | Encyclopedia articles |
| Dolmino-Mix-1124 | 2% | 5% | `pes2o` (A), `stackexchange` (B) |
| Python-Edu Cleaned | 13% | 15% | `code_ok` syntax/quality filter, `≥ 4` on B |
| OpenCoder FineWeb Code | 5% | 0% | Filtered code corpus |
| OpenCoder Annealing Corpus | 0% | 10% | 5% algorithmic + 5% synthetic snippets |
| FineMath | 12% | 15% | `3+` excl. `4+` (A), `4+` (B) |
| Smol-SmolTalk | 0% | 5% | Clean chat formatting |

### Instruction Tuning (Phase C SFT, 100M Packed Tokens)

- 40% `Smol-SmolTalk`, 15% `OpenCoder SFT Stage 2`, 10% `Self-OSS-Instruct`, 15% `OpenMathInstruct-2`, 10% `NuminaMath-CoT`, 10% `MetaMathQA`. Loss is computed strictly on assistant turns and end markers; concise reasoning chains (`≤ 256` tokens) are formatted inside `<think>...</think>`.

### Decontamination & Validation

- Before fitting BPE or starting any training phase, a normalized **13-gram blocklist** is built over `HumanEval`, all 4 splits of `MBPP` (974 items), `ARC-Easy`, `ARC-Challenge`, `HellaSwag`, `PIQA`, `BoolQ`, and `LAMBADA`, plus 32 held-out validation documents across FineWeb, Python-Edu, FineMath, and DCLM.
- Exact 128-bit content deduplication is shared across Phase A and Phase B; files are scanned from opposite ends in Phase B with independent cursors and masked BOS boundaries.

---

## Usage

### Offline CPU Verification Audit (0 CU, No Network)

```bash
python -B -u check_kora_cpu.py
```

Runs 38 verification groups covering causality (`0.0` future/BOS leakage), FlexAttention vs SDPA (`max diff 4.77e-7`), KV/MTP cache parity (`≤ 7.63e-6`), chunked mixture gradients (`≤ 2.91e-7`), 450 bit-exact speculative rollback checks, checkpoint resume parity, and supervisor/monitor fault injection.

The 13-gram list above does not cover GSM8K or WikiText. The pretraining blends include 3% and 5% Wikipedia. RLVR adds GSM8K exclusions later. Shared content hashes and a zero group-overlap count cannot rule out cross-source repetition, short questions or paraphrases. The [manifest](hf_manifest.json) pins 18 training revisions. Nine evaluation listings are unversioned, and MetaMathQA has no tree in the manifest, so its Parquet listing is resolved live. A future data release needs the exact shard inventory, hashes, ordering, retained/rejected counts and cross-stage overlap checks.

### Pretraining, SFT, Evaluation & Local Chat

The following launch recipe reflects the released Base and Instruct headers, including compilation and B32×A2 for both stages. Use an existing assigned runtime and set `CFG` and `SID`. Set `BASE_EXPORT` and `SFT_EXPORT` to the full remote paths of the respective `model_bf16.pt` files under `/content/`. Exact data replay remains subject to the manifest limitations above. For an existing release file see [reconstructing the RLVR inputs](../kora_rlvr/README.md#reconstructing-the-rlvr-inputs).

```bash
# 1. Verify all 27 HF streams
python -B run_kora_150m.py --config "$CFG" --session "$SID" --keep-forever --execute --probe-sources

# 2. Benchmark micro-batch / CE-chunk / compile throughput
python -B run_kora_150m.py --config "$CFG" --session "$SID" --keep-forever --execute --probe-speed

# 3. 10B WSD pretraining with Drive mirroring and immutable plateau snapshots
python -B run_kora_150m.py --config "$CFG" --session "$SID" --keep-forever --execute \
  --stage pretrain --target-tokens 10003415040 --compile --micro-batch 32 --grad-accum 2 \
  --ce-chunk 2048 --attn auto --tok-mib 256 \
  --plateau-snapshots 2976907264 8502902784 --sync-dir /content/drive/MyDrive/Kora-150M

# 4. Phase C SFT
python -B run_kora_150m.py --config "$CFG" --session "$SID" --keep-forever --execute \
  --stage sft --init "$BASE_EXPORT" --compile --micro-batch 32 --grad-accum 2 --ce-chunk 2048 \
  --sft-target-tokens 100663296 --optimizer muon --lr 0.0001 --base-anchor 0.12 --mtp-weight 0.10

# 5. Full 10-benchmark evaluation (Linux libseccomp2 sandbox for HumanEval / MBPP)
python -B run_kora_150m.py --config "$CFG" --session "$SID" --keep-forever --execute \
  --stage eval --weights "$SFT_EXPORT" --eval-chat \
  --tasks arc_easy arc_challenge hella piqa boolq lambada wiki human mbpp speed --spec

# 6. Local Python chat (or use ../kora_rs for 6x–18x faster native Rust/CUDA inference)
python -B kora_chat.py --weights model_bf16.pt --tokenizer tokenizer.json --max-user-copy-run 24 --hide-think --stats
```
