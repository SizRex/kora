# Kora v5.0 Colab Ultra / Single-GPU Cloud Runbook

This runbook covers end-to-end execution of **Kora v5.0 Iso-Param Lean-A** (`Flagship 510M-A157M` and `Kora-150M-A51M` @ 4K context) on single-GPU NVIDIA CUDA instances (Google Colab Ultra `B200 180 GiB` / `H100 80 GiB` / `A100 80/40 GiB` / `G4 96 GiB`) using the zero-dependency Rust engine [`kora_rs_hip`](../kora_rs_hip/README.md) and post-training/evaluation suite [`kora_rs_burn`](../kora_rs_burn/README.md).

## 1. Verified Data Bundle (`~14.3 GiB` total)

Stage the cleaned, decontaminated dataset bundle on persistent cloud storage (Google Drive, Hugging Face private dataset, or cloud bucket) and copy it onto fast local NVMe (`/content/kora_data`) at session start:

| Artifact | Footprint | Contents | Role |
|---|---:|---|---|
| `corpus_v2_32k/` (`464` shards + `corpus_v2_manifest_clean.json`) | `14.01 GiB` | `7.494B` tokens (`7.33M` docs, `6.717B` zero-wrap WSD horizon) | Stage 1 Pretrain (`kora-rs-hip train`) |
| `val_510m/` (`code`, `cosmo`, `en`, `wiki`) | `1.30 MiB` | `399` held-out documents (`32K` BPE) | Packed 4-domain BPB eval (`~1–2s`) |
| `stage3_sft_train.ksft` + `stage3_sft_val.ksft` | `184.0 MiB` | `113,159` train / `512` val ChatML + tool-calling dialogues (`63.7M` tok) | Native CUDA Stage 3 SFT (`kora-rs-hip train-sft`) |
| `stage4_rlvr_train_{math,python,tools}.jsonl` | `58.0 MiB` | `22,450` math + `7,450` Python + `1,773` tool-call RLVR prompts | Stage 4 Dr.GRPO RLVR (`kora-rs-burn train-rlvr`) |
| `eval_bench_150.jsonl` | `0.25 MiB` | `50` math + `50` Python + `50` tool-call (`0` train overlap) | Native benchmark (`kora-rs-burn eval-bench`) |
| `tokenizer_510m.json` | `0.98 MiB` | `32,768` byte-level BPE with ChatML controls `0..7` | Shared across Stages 1–5 |

Regenerate or audit the staged bundle offline at any time with the data pipeline packager (`prepare_colab_pack.py`).

## 2. GPU Tier Auto-Sizing Matrix (`65,536` tokens / optimizer step)

[`colab_train.sh`](../kora_rs_hip/colab_train.sh) automatically queries `nvidia-smi` and picks the highest-throughput configuration that fits comfortably inside device VRAM:

| GPU Tier | VRAM | `Flagship 510M` (`B × T × A`) | `--grad-ckpt` | `ce-chunk` | Est. VRAM |
|---|---:|---|---:|---:|---:|
| B200 / H200 | `>= 140 GiB` | `16 × 4096 × 1` | Off | `2048` | `~114 GiB` |
| H100 / A100-80 / G4 | `72–139 GiB` | `8 × 4096 × 2` | Off | `2048` | `~56 GiB` |
| A100-40 / L40S | `36–71 GiB` | `4 × 4096 × 4` | Off | `2048` | `~32 GiB` |
| 24 GiB (RX 7900 XTX / RTX 4090) | `< 36 GiB` | `4 × 4096 × 4` | On | `1024` | `12.4 GiB` |

## 3. Session Workflow (4 Cells)

### Cell 1 — Clone, Bootstrap & Hardware Audit (`~2 min`)

```bash
git clone https://github.com/SizRex/kora.git /content/kora
cd /content/kora/kora_rs_hip
bash colab_bootstrap.sh all
```

`colab_bootstrap.sh all` verifies `rustc >= 1.88` and the CUDA Toolkit (`libcuda`, `libnvrtc`, `libcublas`), builds `kora-rs-hip` in release mode, runs live JIT/driver `probe`, `bench-m1` BF16 Tensor Core sweep, and full numerical `audit-all`.

### Cell 2 — Calibrate Live Throughput & 2,000 CU Token Budget (`~1 min`)

```bash
cd /content/kora/kora_rs_hip
bash colab_train.sh \
  --stage bench --compare --skip-bootstrap \
  --preset flagship510m \
  --corpus /content/kora_data/corpus_v2_32k/corpus_v2_manifest_clean.json \
  --cu-per-hour 18.05
```

This times 12 steps (`2` warmup + `10` steady) on real `corpus_v2_32k` data, compares `B=8 A=2` vs `B=4 A=4` on 80 GiB tiers, and prints the exact token horizon affordable within `2,000 CU` (reserving `153.5 CU` for post-training and assuming `85%` duty cycle).

### Cell 3 — Pretrain on Fast Local NVMe with Crash-Safe Drive Mirror

Always write active checkpoints to fast local NVMe (`/content/kora_runs/...`) rather than directly over Google Drive FUSE, and mirror committed SHA-256 generations using [`sync_drive_ckpt.sh`](../kora_rs_hip/sync_drive_ckpt.sh):

```bash
DRIVE_RUN=/content/drive/MyDrive/kora_runs/flagship510m
LOCAL_RUN=/content/kora_runs/flagship510m
cd /content/kora/kora_rs_hip

# On resumed sessions, restore the newest SHA-256-verified generation from Drive:
if [[ -d "$DRIVE_RUN/checkpoints" ]]; then
  bash sync_drive_ckpt.sh restore "$DRIVE_RUN" "$LOCAL_RUN"
fi

# Mirror committed generations every 2 minutes in the background (keep newest 2):
bash sync_drive_ckpt.sh watch "$LOCAL_RUN" "$DRIVE_RUN" --interval 120 --keep 2 &
WATCH_PID=$!

# Launch segmented pretraining (keep --steps fixed at total WSD horizon, advance --stop-at-step per session):
bash colab_train.sh --skip-bootstrap \
  --preset flagship510m \
  --corpus /content/kora_data/corpus_v2_32k/corpus_v2_manifest_clean.json \
  --val-510m /content/kora_data/val_510m \
  --out-dir "$LOCAL_RUN" \
  --steps 152588 --stop-at-step 30000 \
  --save-every-mins 15 --save-every 1000 --eval-every 500

# Final synchronous mirror before shutting down the runtime:
kill "$WATCH_PID" 2>/dev/null || true
bash sync_drive_ckpt.sh backup "$LOCAL_RUN" "$DRIVE_RUN" --keep 2
```

> Add `--adaptive-loop` to enable Ouro adaptive-depth recurrence: in a full `235.93M`-token (`3,600`-step WSD) + `500`-step Stage 3 SFT `Flagship 510M @ 4K` A/B test (identical seed and schedule), `--adaptive-loop` (`tau=0.5`, `mean_depth = 1.34`, ~66% Pass-1 early exits) beat fixed `Loop2` on OOD Wiki at all 15/15 checkpoints (`1.1636 vs 1.1674`), won independent `Burn eval-4domain` (`mix 0.8457 vs 0.8472`, `prod 0.7927 vs 0.7936`, `wiki 1.1815 vs 1.1848`), and won all 6/6 held-out Stage 3 SFT `val_ksft` evaluations (`1.8169 → 1.5418` vs `1.8240 → 1.5426`). At inference, `--adaptive-exit-threshold 0.50` gives `1.35×` faster decoding, while `>= 0.75` preserves full Pass-2 precision for structured JSON tool-calling and reasoning. Keep `--steps`, `--batch`, `--accum`, `--ce-chunk`, and `--grad-ckpt` constant across `--resume-if-exists` segments.

### Cell 4 — Native CUDA Stage 3 SFT, Stage 4 RLVR, Eval & KoraSwarm

#### Stage 3 SFT (Native CUDA, `~15 min` on H100/B200)

```bash
cd /content/kora/kora_rs_hip
bash colab_train.sh --skip-bootstrap \
  --stage sft --preset flagship510m \
  --ksft /content/kora_data/stage3_sft_train.ksft \
  --val-ksft /content/kora_data/stage3_sft_val.ksft \
  --load-ckpt "$LOCAL_RUN/model_best.kbin" \
  --out-dir "$LOCAL_RUN" \
  --steps 2000 --save-every 500 --eval-every 250

bash sync_drive_ckpt.sh backup "$LOCAL_RUN/sft" "$DRIVE_RUN/sft" --keep 2
```

#### Stage 4 RLVR, `eval-bench` & Stage 5 `KoraSwarm` (`kora-rs-burn`)

Because `model.kbin` is only `2.04 GB`, Stage 4 Dr.GRPO RLVR, `eval-bench`, and Stage 5 `KoraSwarm` can run either on a Vulkan-capable GPU or locally on an RX 7900 XTX (`0 CU`):

```bash
# Multi-skill held-out benchmark (Math + libseccomp2/JobObject Python + Tool-Calling):
kora-rs-burn eval-bench --device vulkan --preset flagship510m --seq 4096 --precision f16 \
  --lean-v5-isoparam --vstack --deltanet-kda --shared-global-kv --zero-centered-rms --loop-passes 2 \
  --ckpt model_sft.kbin --tokenizer tokenizer_510m.json \
  --data eval_bench_150.jsonl --reward auto \
  --sandbox-script kora_510m_posttrain/verifier_sandbox.py \
  --out-json eval_sft.json

# Stage 4 Dr.GRPO RLVR with KoraKvCache rollouts & transactional --resume:
kora-rs-burn train-rlvr --device vulkan --preset flagship510m --seq 4096 \
  --lean-v5-isoparam --vstack --deltanet-kda --shared-global-kv --zero-centered-rms --loop-passes 2 \
  --checkpoint model_sft.kbin --tokenizer tokenizer_510m.json \
  --data stage4_rlvr_train_math.jsonl --data stage4_rlvr_train_python.jsonl --data stage4_rlvr_train_tools.jsonl \
  --reward auto --sandbox-script kora_510m_posttrain/verifier_sandbox.py \
  --steps 400 --save-every 50 --output model_rlvr.kbin

# Stage 5 KoraSwarm 4-agent solver & verified SFT self-distillation export:
kora-rs-burn swarm --device vulkan --preset flagship510m --seq 4096 --precision f16 \
  --lean-v5-isoparam --vstack --deltanet-kda --shared-global-kv --zero-centered-rms --loop-passes 2 \
  --ckpt model_rlvr.kbin --tokenizer tokenizer_510m.json \
  --tasks-jsonl eval_bench_150.jsonl --reward auto \
  --sandbox-script kora_510m_posttrain/verifier_sandbox.py \
  --export-sft swarm_verified_sft.jsonl --out-json swarm_eval.json
```
