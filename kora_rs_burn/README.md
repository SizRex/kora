# Kora v3.0 / v4.0 / v5.0 on Burn

Pure-Rust pretraining, post-training (SFT + Dr.GRPO RLVR for math and tool calling),
evaluation, bounded-RAM sharded `CorpusV2` streaming, and OpenAI-compatible HTTP/SSE
inference (including `tools` / `tool_calls`) for Kora v3.0 through **Kora v5.0 Lean-A**
(3:1 channel-wise Kimi KDA DeltaNet + two Shared Global KV banks + Zero-Centered
RMSNorm + iso-parameter FFN reinvestment + opt-in Ouro adaptive early-exit + `Kora-150M`
v1-tier preset). **Burn 0.22.1** is the only direct
dependency (`features = ["cubecl", "extension", "template"]`). Cargo locks its
transitive **CubeCL 0.11.4** dependency. Flex provides the CPU reference path;
Vulkan runs **16 fused CubeCL SPIR-V kernel families** (zero ROCm, zero PyTorch,
zero C++). Python and PyTorch are optional tools for producing reference
fixtures.

See the [CPU verification results](#cpu-verification) and the
[RX 7900 XTX benchmark protocol](BENCHMARK_PROTOCOL.md).

## CPU quick start

Use stable Rust with edition 2024 support. Run these commands from the crate
root. The Mini example uses synthetic data and the built-in ASCII tokenizer.

```sh
cargo build --release
cargo test --release --lib -- --test-threads=1
cargo test --release --test integration_parity -- --test-threads=1
cargo run --release -- audit
cargo run --release -- train --device flex --preset mini --data synthetic --optim kora --batch 1 --seq 16 --steps 2 --warmup 1 --val-batches 0 --save-ckpt mini.kbin
cargo run --release -- generate --device flex --preset mini --checkpoint mini.kbin --prompt "Hello" --max-tokens 8 --greedy
cargo run --release -- export-kora2 mini.kbin mini.kora2 mini q4_0
cargo run --release -- inspect-kora2 mini.kora2
```

Two steps exercise the pipeline. Use a trained checkpoint and its matching
tokenizer for meaningful completions. A model `.kbin` checkpoint stores FP32
weights and routing state. A `.kora2` file is a deployment image for `kora_rs_v27`.

## Architecture and parameter census

The `full` model uses a tied embedding, two mHC2 residual streams, causal
Canon4, gated grouped-query attention with QK RMSNorm and partial RoPE,
DepthRoute and DepthBackout. SkipHashEngram and the LatinXOR SharedSemBank
feed the streams. Routed blocks combine a shared ReLU-squared FFN with two
selected experts. DualCopyDoc and Witness mix document-local copy mass with
the language model distribution.

| Full preset | Layers x width | Query / KV heads | MoE layers, experts x width | Input / output rows | Stored | Active |
|---|---:|---:|---|---:|---:|---:|
| Mini 305.8K | 5 x 64 | 2 / 1 | 2-4, 4 x 64 | 128 / 128 | 305,838 | 256,686 |
| Arena25M Base | 12 x 256 | 4 / 2 | 2-9, 12 x 288 | 16,385 / 16,384 | 25,427,085 | 13,630,605 |
| Arena25M Wave 14/15 `V_Stack` | 12 x 256 | 4 / 2 | 2-9, 12 x 288 (Top-2) | 16,385 / 16,384 | 25,427,085 | 13,630,605 |
| Arena25M `V_Stack` Fine Top-4 (`--fine-moe-top4`) | 12 x 256 | 4 / 2 | 2-9, 24 x 144 (Top-4) | 16,385 / 16,384 | 25,451,661 | 13,655,181 |
| Arena25M v4.0 Hybrid-Loop (`--hybrid-deltanet --loop-passes 2`) | 12 stored (18 eff.) x 256 | 4 / 2 (3 GQA + 9 DeltaNet) | 2-9, 12 x 288 (Top-2) | 16,385 / 16,384 | 25,436,575 | 13,640,095 |
| Arena25M v4.5 Full (`--deltanet-kda --shared-global-kv --zero-centered-rms --loop-passes 2`) | 12 stored (18 eff.) x 256 | 4 / 2 (2 shared GQA + 9 KDA) | 2-9, 12 x 288 (Top-2) | 16,385 / 16,384 | 25,543,693 | 13,747,213 |
| Arena25M v5.0 Iso-Lean-A (`+ --lean-v5-isoparam`) | 12 stored (18 eff.) x 256 | 4 / 2 (2 shared GQA + 9 KDA) | 2-9, 12 x 288 (Top-2) | 16,385 / 16,384 | 25,485,795 | 13,689,315 |
| Kora-150M v4.5 Full (`--preset kora150m`, mod-64) | 12 stored (18 eff.) x 512 | 8 / 2 (2 shared GQA + 9 KDA) | 2-11, 16 x 640 (Top-2) | 32,768 / 32,768 | 143,363,517 | 51,613,117 |
| Arena25M v4 Mod-64 (`arena25m-v4`) | 12 x 256 | 4 / 2 | 3-8, 64 x 64 (Top-2) | 16,385 / 16,384 | 25,370,027 | 13,180,331 |
| Flagship 510M-A160M | 14 x 768 | 12 / 4 | 2-13, 24 x 864 (Top-2) | 32,768 / 32,768 | 510,419,501 | 160,064,045 |
| Flagship 510M v4.5 Full (`--deltanet-kda --shared-global-kv --zero-centered-rms --loop-passes 2`) | 14 stored (22 eff.) x 768 | 12 / 4 (2 shared GQA + 10 KDA) | 2-13, 24 x 864 (Top-2) | 32,768 / 32,768 | 510,789,919 | 160,434,463 |
| Flagship 510M Fine Top-4 (`--fine-moe-top4`) | 14 x 768 | 12 / 4 | 2-13, 48 x 432 (Top-4) | 32,768 / 32,768 | 510,640,685 | 160,285,229 |

Layer indices start at zero. Both counts exclude Stage 2 adapters. Active
counts subtract the unselected expert matrices. Arena's BOS ID `16384` is
input-only. Mini and Flagship use BOS ID `0`. Mini has a 128-token context.

| Preset | Dense / shared FFN widths | Engram layers | Semantic readers | Depth anchors |
|---|---|---|---|---|
| Mini | 192 / 64 | 1, 3 | 1, 2, 3 | 0, 1, 2, 3, 4 |
| Arena25M Base | 576 / 288 | 1, 10 | 3, 6, 9 | 0, 3, 6, 9 |
| Arena25M `V_Stack` | 576, 443, 608, 608 / 224, 224, 224, 224, 256, 384, 416, 416 | 1, 10 | 3, 6, 9 | 0, 3, 6, 9 |
| Flagship | 3,168 / 1,440 | 1, 10 | 3, 7, 10 | 0, 3, 6, 9, 12 |

Both Arena variants use **25.43M / 13.63M** stored / active parameters.
`--vstack` combines a pyramidal FFN, stream-matched semantic reads,
dual-band Engram, multi-anchor value routing and bilinear copy verification.
Arena reallocates FFN widths and folds normalization gains to preserve the
budget. The Flagship census is **510.42M / 160.06M**. The `trunk` and `dense`
ablations have separate counts.

## CPU verification

Current verified status on Burn Flex CPU (`0% GPU`):
- **`351 / 351` CPU tests PASS** (`340` library unit tests + `11` end-to-end integration tests in [tests/integration_parity.rs](tests/integration_parity.rs), plus `1` explicit Vulkan packed-remat parity test verified `6/6` on RX 7900 XTX), verified on both full working trees and clean checkouts without local `artifacts/` fixtures.
- **`cargo fmt --all -- --check`** — **PASS**.
- **`cargo clippy --release --all-targets -- -D warnings`** — **0 warnings**.
- **`cargo build --release`** — **0 compiler warnings**.
- **`audit-kernels` (RX 7900 XTX Vulkan <-> Flex)** — **16 / 16 fused CubeCL kernel families PASS** (including cached-forward channel-wise `kda_deltanet` at `<= 14.72 KiB` LDS, `worst_out=1.49e-7`, `worst_grad=5.96e-7`, `0.00e0` cross-BOS isolation; segmented zero-atomic MoE `dW` + F16 `moe_combine` with fused `x16`; zero-centered `rms_norm`; and 12-kernel `gated_deltanet`).
- **Full 1 GiB Curriculum (`1K -> 2K -> 4K`)** — all `8,045` steps and all `263,395,946` unique targets verified with exact SHA-256 parity against Python.
- **Fused CubeCL 0.11.4 GPU kernels (`15` families)** — `canon4`, `mhc2` / `mhc2_ortho` / single-node packed `[B, T, 2, D]` `mhc2_packed` + `depth_route_streams`, `rms_norm` (3D/4D), `prope` / `prope_bshd`, direct-F16 `relu2_amp`, direct-F16 online-softmax `copy_ce`, zero-atomic generic `top_k in 1..=8` `moe_route_and_pack` + `moe_select_weight` + `moe_gather_cast` + `moe_combine`, register-only `latin_xor` SemBank + opt-in 2D joint-address balancing + fused `sem_weighted_gather` + GPU `engram_hash`, factored 11-step Sinkhorn + fused scaled `adamw` + zero-transpose `cautious_muon` + `nesterov_lookahead` + `unscale_and_sq_norm`, 1-pass `e2_epps_pulley`, Wave64/Wave32 F16 CMMA `flash_gqa` (BHSD & BSHD, 2 barriers/tile, register-resident `dK`/`dV`/`dQ`), streaming tiled `DualCopyDoc + Witness` (`914x` VRAM reduction at 4K), and 12-kernel chunked WY `gated_deltanet` (`CHUNK=32`, zero atomics, division-free exact multi-BOS resets).
- **Memory, decode & v3.1/v3.2/v4.0 engineering modules** — exact layer-wise activation checkpointing ([src/remat.rs](src/remat.rs), 1 live block graph at a time, `< 4e-6` gradient parity), exact analytical `O(ce_chunk)` Copy-CE ([src/copy.rs](src/copy.rs), `<= 9.54e-7` vs autograd in FP32), power-of-2 static-shape pre-allocated KV cache with O(1) DeltaNet recurrent state (`-74.4%` KV at 4K for 12L Hybrid, `-57.5%` for 18L Hybrid-Loop) and `Kora-Loop` pass caches ([src/kv_cache.rs](src/kv_cache.rs), `68.0 tok/s` Vulkan decode), native pretrain `MTP-1` ([src/mtp_pretrain.rs](src/mtp_pretrain.rs)), Polar-Express / Power-EMA / Spectral muP ([src/optim_v31.rs](src/optim_v31.rs)), structural collapse diagnostics ([src/diagnostics.rs](src/diagnostics.rs)), lossless Witness speculative verifier ([src/speculative.rs](src/speculative.rs)), and mod-64 v4 blueprint + Hadamard Q4_0 simulator ([src/v4_blueprint.rs](src/v4_blueprint.rs)).

The four recorded comparisons use PyTorch CPU and Burn Flex on Mini in FP32.
Values are maximum absolute errors for tensors and absolute differences for
scalars. The optimizer comparison covers two full `Optim510M` steps.

| Command | Reference fixture | Comparison | Observed error |
|---|---|---|---|
| `parity` | `mini_510m_ref.kbin` | Base model | `h_final = 2.921e-6`, `pre_gate = 3.576e-7`, `target_mass = 2.384e-7`, `mix_nll = 2.384e-7`, `base_nll = 0.000e0`, `train_loss = 0.000e0` |
| `optim-parity` | `mini_510m_optim2_ref.kbin` | Two `Optim510M` updates | `grad1 (148 tensors) <= 1.442e-6`, `after1 (166 tensors) <= 7.981e-7`, `after2 (166 tensors) <= 8.009e-7`, `after2 mix_nll = 0.000e0` |
| `vstack-parity` | `mini_vstack_ref.kbin` | Wave 14/15 `V_Stack` (V1-V5) | `h_final = 2.146e-6`, `V4 taps = 2.861e-6`, `V2 gate sums = 1.907e-6`, `train_loss = 0.000e0` |
| `koraflash-parity` | `mini_koraflash_ref.kbin` | Stage 2 `KoraFlash` and `MtpHead` | `history K/V = 1.85e-6 / 1.19e-6`, `KoraFlash logits/CE = 3.28e-7 / 4.77e-7`, `MTP hidden/CE = 7.15e-7 / 4.77e-7` |

The parity commands look in `artifacts/` by default. Generate the base
fixture with `python check_burn_parity_cpu.py --export`, then the Stage 2
KoraFlash/MTP fixture (and optional V_Stack fixture when `kora_scale_arena` is
available) with `python check_vstack_posttrain_parity_cpu.py --export` (or
`--export --only koraflash` on standalone clones).
For optimizer parity, supply the base fixture and place
`mini_510m_step1_debug.kbin` beside `mini_510m_optim2_ref.kbin`. The
unit and integration tests skip optional fixture comparisons when `artifacts/`
is absent, so a clean checkout passes 100% of CPU tests out of the box. Run
all four parity commands explicitly to verify a complete set.

Separate CPU checks cover KORA2 v2 image layout and quantization for FP32,
BF16, Q8_0 and Q4_0. The 1 GiB unique corpus checks compare `PackedSchedule`
and `ValidationProbe` SHA-256 digests with the Python references.

## Command reference

The [binary](src/main.rs) exposes 29 commands. Run `kora-rs-burn COMMAND ...`
or `cargo run --release -- COMMAND ...`. Commands with a `--device` option
default to `flex`. `probe`, `bench` and `audit-kernels` select Vulkan directly.
Follow the [benchmark protocol](BENCHMARK_PROTOCOL.md) before any Vulkan command.
The model presets are `mini`, `arena25m`, `arena25m-v4`, `flagship510m` and
`flagship510m-v4`.

| Command and arguments | Purpose |
|---|---|
| `audit` | Default command. Check CPU census, causality, gradients, optimization and resume. |
| `audit-kernels` | Verify all 15 fused CubeCL SPIR-V kernel families (including Gated DeltaNet) on Vulkan against exact Flex CPU (`fwd` + `bwd`). |
| `audit-posttrain` | Exercise KoraFlash, MTP, SFT and policy objectives on CPU. |
| `audit-posttrain-cli` | Run the file-backed post-training smoke tests on CPU. |
| `parity [base.kbin]` | Compare against `mini_510m_ref.kbin`. |
| `optim-parity [base.kbin] [optim2.kbin]` | Compare gradients, two optimizer steps and post-update losses. |
| `vstack-parity [ref.kbin]` | Compare the Wave 14/15 stack against `mini_vstack_ref.kbin`. |
| `koraflash-parity [ref.kbin]` | Compare both draft heads against `mini_koraflash_ref.kbin`. |
| `train [--preset P] [--data SOURCE] [options]` | Pretrain with `--arch full`, `trunk` or `dense` and `--optim kora`, `muon` or `adamw`. |
| `eval-4domain [--ckpt MODEL] [--seq T] [--windows N] [--batch B]` | Score Arena25M on EN, Cosmo, Code and held-out Wiki. Use `--vstack` for a matching checkpoint. |
| `export-kora2 IN.kbin OUT.kora2 [preset] [mode]` | Export a standard full model. Defaults to Mini and FP32. Modes are `fp32`, `bf16`, `q8_0` and `q4_0`. |
| `export-kora2-posttrain --ckpt BASE.kbin --out OUT.kora2 [--flash-ckpt FLASH.kbin] [--mtp-ckpt MTP.kbin] [--preset P] [--mode MODE]` | Package a base model with either or both draft heads. Defaults to Flagship and FP32. |
| `generate --checkpoint MODEL [--prompt TEXT] [--max-tokens N]` | Sample with `--temperature`, `--top-k`, `--top-p`, `--seed` or `--greedy`. `--chat` formats a single user turn. |
| `chat [--ckpt MODEL] [--system TEXT] [--raw] [--max-tokens N] [--temp F]` | Start an interactive streaming ChatML session (`--raw` shows `<think>` blocks). |
| `serve [--ckpt MODEL] [--bind HOST:PORT]` | Serve HTTP/1.1 JSON and OpenAI SSE (`"stream": true`) completions on `127.0.0.1:8080` by default. |
| `train-koraflash STAGE_ARGS` | Stage 2 trains a separate draft head on text, prompt/response pairs or messages. Set `--distill` and `--max-anchors` as needed. |
| `train-sft STAGE_ARGS` | Stage 3 trains on assistant turns in ChatML `messages`. `--resume` restores optimizer state and JSONL position. |
| `train-rlvr STAGE_ARGS` | Stage 4 runs Dr.GRPO with math rewards on prompt/answer groups. Options include `--group-size`, `--max-tokens` and `--kl-beta`. |
| `inspect-kora2 MODEL.kora2` | Inspect storage, file alignment, SHA-256 and per-tensor CRC32. |
| `diff-kbin A.kbin B.kbin [top_k]` | Compare names, shapes, maximum absolute errors, RMSE and cosine similarity. Default limit is 20. |
| `audit-corpus [target_mib]` | Check the cache and shard manifest. The default target is 1024 MiB. |
| `plot-run METRICS.jsonl OUT_DIR [title]` | Write `bpb_curve_dark.svg` and `bpb_curve_light.svg` with an EMA trace. |
| `estimate-vram [--preset P] [--precision f16] [--batch B] [--seq T] [--grad-ckpt] [--curriculum] [--vram-gib 24.0]` | Estimate training VRAM under full autograd or layer-wise `remat` checkpointing + analytical `O(ce_chunk)` Copy-CE (single shape or all curriculum phases), FLOPs/step, and safe config recommendations. |
| `compare-runs --out DIR --run NAME=DIR [--run NAME2=DIR2 ...]` | Compare multiple logged runs and emit `comparison.md` plus dual-theme BPB, throughput, and (when evaluation logs are present) 4-domain SVGs. |
| `diagnose --ckpt MODEL.kbin [--preset P] [--vstack] [--json]` | Run structural health audit (mHC2 contrast retention, SemBank 2D joint-address entropy, MoE pairwise clone cosines, Engram row RMS, CopyDoc calibration). |
| `v4-blueprint [--preset arena\|flagship\|scale] [--q4-sim]` | Print mod-64 aligned v4.0 parameter census, WMMA/Q4 alignment audit, and optional Hadamard Q4_0 SQNR simulation. |
| `mup-plan [--preset arena\|flagship] [--steps N] [--batch-tokens B]` | Compute Spectral muP / CompleteP learning-rate transfer ratios and Polar-Express GEMM budgets. |
| `probe` | Report Vulkan adapter identity, supported dtypes and memory pool counters. |
| `bench` | Probe Vulkan and time synchronized GEMMs after warmup. |

### Precision and decoding

`train`, `eval-4domain`, `generate`, `chat` and `serve` accept
`--precision auto|f32|f16|bf16`. Explicit `auto` selects FP32 on Flex.
On other devices it checks BF16 support first, then F16, with FP32 as the
fallback. Only F16 pretraining uses dynamic loss scaling. Pin `--precision f16`
for the Vulkan protocol.

`generate`, `chat` and `serve` default to `--kv-cache`. The cached generator prefills
the current document and scores one new token at a time. BOS clears the
document history. Evicting a token from the live document triggers a fresh
prefill to preserve sliding-window semantics. Use `--no-kv-cache` for
full-prefix `KoraGenerator` decoding. The library also exposes
`KvCachedGenerator::generate_with_cache` for callers that retain a cache
between turns. Reset it before changing weights, load state or precision.

Match `--preset`, `--vstack`, `--hybrid-deltanet`, `--loop-passes`,
`--fine-moe-top4`, `--mhc-ortho`, `--bounded-relu2` and `--tokenizer` to the
checkpoint (`eval-4domain`, `generate`, `chat`, `serve`, `diagnose` and
`estimate-vram` accept all v4.0 architecture flags, and strict `.kbin` loading
rejects mismatched `Hybrid` or `Loop` weights). Supply
`--ckpt` to `chat`, `serve` and `eval-4domain` to load trained weights.
The HTTP endpoints are `GET /health`, `GET /v1/models`,
`POST /v1/chat/completions` and `POST /v1/completions` (both supporting `"stream": true` SSE chunks and `Expect: 100-continue`). JSON completion responses
include `usage`, `kora.mean_copy_weight` and `kora.tok_per_sec`. `KoraBurnEngine` reuses the cached KV prefix across multi-turn chats with a single LM-head readback for prompt continuation plus one readback per generated token.

### Pretraining and evaluation

`train` defaults to Arena25M, `--arch full --optim kora --data 256m`.
Arena also accepts `512m` and `1gib`. Use `--data synthetic` for Mini or
Flagship and for cache-free Arena runs.

- Each update covers `--batch` times `--accum` times `--seq` tokens.
  `--steps` is the absolute final step for this invocation; `--schedule-steps`
  sets the shared LR/SWA/curriculum horizon across resumed invocations.
  `--warmup` sets steps excluded from steady timing; `--seed` controls deterministic
  per-`(step, micro)` RNG seeding; `--save-every N` (requires `--save-state DIR`)
  writes periodic immutable generation checkpoints with an atomic `current_state.json` pointer.
  `--schedule wsd|cosine` selects the Kora optimizer's learning-rate schedule
  independently of timing warmup. WSD is the default.
- `--ce-chunk` sets the analytical `O(ce_chunk)` Copy-CE chunk size. `--grad-ckpt`
  enables exact layer-wise activation checkpointing ([src/remat.rs](src/remat.rs),
  1 live block graph during backward). `--profile` adds synchronized phase timings
  and samples allocator usage. `--log-dir DIR` stores telemetry in that directory.
  `--run-name NAME` labels the run and its charts.
- `--save-ckpt` and `--resume-ckpt` operate on model weights and load states.
  With `--optim kora`, `--save-state DIR` writes raw `weights.kbin`,
  `optim.kbin`, a dataset cursor and config-fingerprinted `state_manifest.json`
  into an immutable generation directory before atomically flipping `current_state.json`.
  `--resume-state DIR` validates all state components and full config
  compatibility (including `hybrid_deltanet`, `loop_core`, `loop_passes`,
  `mtp_weight` and `sem_2d_balance`) and guards against path collisions before
  training starts.
- `--tri-swa` requires `--optim kora` and either positive `--val-batches`
  or `--eval-4domain`. With at least two snapshots the trainer scores
  `raw`, `tri_linear` and `tri_quad` and keeps the lowest BPB for inference.
  `--save-ckpt` and `--export-kora2` run after this selection.

Arena's `eval-4domain` command and `train --eval-4domain` accept
`--eval-mode contiguous|natural|probe`. The default uses contiguous windows.
`natural` scores length-sorted, isolated document segments. `probe` samples
evenly spaced document prefixes. Use `--windows` and `--batch` for
standalone evaluation or `--eval-windows` and `--eval-batch` during training.

Mix BPB is `0.45 * en + 0.30 * cosmo + 0.25 * code`.
Production byte-weighted BPB divides the summed in-domain NLL by the summed
UTF-8 bytes and `ln(2)`. Wiki remains a separate out-of-domain score.

### Post-training and export

`STAGE_ARGS` requires `--checkpoint IN.kbin --data DATA.jsonl --output OUT.kbin`.
All three stages accept `--steps N` and `--log-dir DIR`. Use `--preset mini`
or `--preset 510m` and provide `--tokenizer FILE.json` for 510M.

Stage 2 freezes the base model and writes the draft head to `--output`.
Use `--log-dir DIR` to record step metrics and Stage 2 objectives in
`metrics.jsonl` and `objectives.jsonl`.
`--flash-checkpoint DRAFT.kbin` initializes its weights with a fresh optimizer.
`--export-kora2 IMAGE.kora2` writes the base and trained KoraFlash head to a
separate image. Choose `--export-kora2-mode fp32|bf16|q8_0|q4_0` for this
export. To include a separate MTP head, use `export-kora2-posttrain` with
`--mtp-ckpt` and optionally `--flash-ckpt`. KORA2 v2 export requires the
standard full architecture with `vstack=false`.

## Source map

The crate includes 43 public modules plus the library and binary roots.

| Source | Responsibilities |
|---|---|
| [src/lib.rs](src/lib.rs) | Library root and public module declarations |
| [src/main.rs](src/main.rs) | Command dispatch, device selection and inference engine adapter |
| [src/config.rs](src/config.rs) | Presets (`mini`, `arena25m`, `arena25m-v4`, `kora150m`, `flagship510m`, `flagship510m-v4`), v4.5/v5.0 flags (`--deltanet-kda`, `--shared-global-kv`, `--zero-centered-rms`, `--lean-v5`, `--lean-v5-isoparam`, `--adaptive-loop`), parameter counts and `AmpPrecision` |
| [src/kernels_kda.rs](src/kernels_kda.rs) | Channel-wise Kimi KDA DeltaNet CubeCL kernels (`CHUNK=32`, directional WY factorization, forward-cache reuse in backward, `<= 14.72 KiB` LDS, zero FP32 atomics, exact multi-BOS resets) |
| [src/loop_adaptive.rs](src/loop_adaptive.rs) | Paper 14 Ouro adaptive early-exit (`OuroHaltHead`, differentiable exit distribution + KL prior, hard `A-carry` decode exit policy) |
| [src/distill_ktdl.rs](src/distill_ktdl.rs) | Paper 17 `KTDL0001` offline Top-K Q8 distillation container + analytical decoupled Top-K KL gradients |
| [src/corpus_v2.rs](src/corpus_v2.rs) | Bounded-RAM streaming `ShardedCorpusV2` (1 shard/domain in RAM, WSD smoothstep curriculum, atomic cursor resume) and `HeldoutEval32K` (`val_510m`) |
| [src/tool_calling.rs](src/tool_calling.rs) | OpenAI `tools`/`tool_calls` JSON & SSE formatting/parsing, ChatML tool response rendering, and Stage 4 RLVR `ToolCallReward` (`--reward math|tool-call|auto`) |
| [src/kernels.rs](src/kernels.rs) | Fused CubeCL `canon4`, `mhc2`/`mhc2_ortho`, single-node packed `mhc2_packed`, `depth_route` / `depth_route_streams`, `streams_blend`/`streams_add_both`, `rms_norm` (3D/4D), `prope`/`prope_bshd`, and direct-F16 `relu2_amp` |
| [src/kernels_ce.rs](src/kernels_ce.rs) | Fused online-softmax + DualCopyDoc mixture CE with direct-F16 logits and direct-F16 `d_logits` |
| [src/kernels_copy.rs](src/kernels_copy.rs) | Streaming tiled `DualCopyDoc + Witness` forward + exact 9-input analytic backward (`O(B*T)` VRAM) |
| [src/kernels_deltanet.rs](src/kernels_deltanet.rs) | 12-kernel chunked WY Grouped Gated DeltaNet (`CHUNK=32`, `<= 15.38 KiB` LDS, zero atomics, division-free exact multi-BOS resets, forward + 5-input analytic backward + O(1) recurrent step) |
| [src/kernels_e2.rs](src/kernels_e2.rs) | Single-pass fused Epps-Pulley E2 `AdaSemReg` forward + analytic backward |
| [src/kernels_flash.rs](src/kernels_flash.rs) | Wave64/Wave32 F16 CMMA (`16x16x16`) + FP32 document-causal GQA FlashAttention (BHSD & native BSHD, 2 barriers/tile, register-resident `dK`/`dV`/`dQ`, interior single-doc fast path) |
| [src/kernels_moe.rs](src/kernels_moe.rs) | Deterministic zero-atomic generic-`top_k` (`1..=8`) MoE routing, tile packing, and direct-F16 weight selection |
| [src/kernels_moe_dispatch.rs](src/kernels_moe_dispatch.rs) | Zero-atomic generic-`top_k` `moe_gather_cast_cube` and `moe_combine_cube` forward + FP32 backward |
| [src/kernels_optim.rs](src/kernels_optim.rs) | Factored 11-step Sinkhorn, fused scaled `adamw`, zero-transpose `cautious_muon`, `nesterov_lookahead`, and `unscale_and_sq_norm` |
| [src/kernels_sem.rs](src/kernels_sem.rs) | Zero-LDS register LatinXOR shortlist, opt-in 2D joint-address balancing, fused `sem_weighted_gather`, and pure-`u32` GPU `engram_hash` |
| [src/mtp_pretrain.rs](src/mtp_pretrain.rs) | Native pretrain-time `MTP-1` (`t+2`) auxiliary head (`--mtp-weight`, 0 inference params, analytical direct-F16 CE) |
| [src/model.rs](src/model.rs) | Grouped-query attention, residual blocks, feature taps, loss and live parameter counts |
| [src/layers.rs](src/layers.rs) | `AmpLinear`, document layout, partial RoPE, mHC2, `CanonConv` and `DepthRoute` |
| [src/moe.rs](src/moe.rs) | Top-2 routing, expert dispatch, weighted combination and usage counts |
| [src/memory.rs](src/memory.rs) | `SkipHashEngram`, LatinXOR `SharedSemBank` and semantic readers |
| [src/copy.rs](src/copy.rs) | `DualCopyDoc`, Witness correction, V5 verification, autograd CE and analytical `O(ce_chunk)` Copy-CE (`copy_ce_loss_and_grads_chunked`) |
| [src/data.rs](src/data.rs) | Synthetic and cached token streams, batching and cursor restoration |
| [src/eval.rs](src/eval.rs) | Unique corpus, packed schedules, context curriculum and four-domain evaluation |
| [src/dynamics.rs](src/dynamics.rs) | AdaSemReg, load balancing, reader gate EMA and ZClip-4 |
| [src/optim_kora.rs](src/optim_kora.rs) | `Optim510M`, NorMuon, BalancedNesterov, AdamW, ZClip-4, Tri-SWA, AMP scaler, `ScheduleKind::Wsd510M` and `ScheduleKind::CosineArena`. Transactional `save_state_full`, `load_state_full` and `load_state_from_archive`. |
| [src/planner.rs](src/planner.rs) | Pre-flight VRAM & FLOPs estimator (`estimate_vram_budget`) and multi-run Markdown/SVG comparator (`compare_run_dirs`) |
| [src/remat.rs](src/remat.rs) | Exact layer-wise activation checkpointing (`forward_backward_remat`, `forward_backward_remat_with_ce`) replaying 1 transformer block at a time |
| [src/train.rs](src/train.rs) | Training, accumulation, AMP retries, validation, split-horizon atomic resume, per-microbatch deterministic seeding, profiling and CPU audit |
| [src/bench.rs](src/bench.rs) | Adapter and dtype probes, synchronized GEMMs and `PoolStats` |
| [src/posttrain.rs](src/posttrain.rs) | `KoraFlash`, `MtpHead`, SFT and Dr.GRPO objectives |
| [src/posttrain_cli.rs](src/posttrain_cli.rs) | JSONL runners for Stages 2-4, draft initialization, SFT resume and logging |
| [src/generate.rs](src/generate.rs) | Byte-level BPE, sampling and full-prefix `KoraGenerator` |
| [src/kv_cache.rs](src/kv_cache.rs) | Pre-allocated geometric-growth `KoraKvCache` and `KvCachedGenerator` (`O(T)` per token with zero `Tensor::cat` reallocations, 3-slot `CanonConv` ring buffer, and `DualCopyDoc` Witness history). |
| [src/server.rs](src/server.rs) | ChatML, interactive chat and HTTP/1.1 request handling |
| [src/telemetry.rs](src/telemetry.rs) | JSONL metrics, run summaries and dark and light SVG charts |
| [src/kbin.rs](src/kbin.rs) | KBIN archives, model and gradient snapshots, PyTorch parity checks |
| [src/kora2_export.rs](src/kora2_export.rs) | KORA2 v2 layout, quantization and checksums |
| [src/kora2_posttrain_export.rs](src/kora2_posttrain_export.rs) | Draft checkpoint I/O and KORA2 export with optional MTP and KoraFlash heads |
| [src/tools.rs](src/tools.rs) | Tensor diffs, KORA2 inspection and corpus audits |
| [src/optim_v31.rs](src/optim_v31.rs) | Polar-Express minimax orthogonalization, streaming 3-profile `PowerEma`, and Spectral muP / CompleteP transfer planner |
| [src/diagnostics.rs](src/diagnostics.rs) | Structural collapse diagnostics (`mHC2`, `SharedSemBank` 2D joint entropy, MoE functional clones, Engram row RMS, CopyDoc calibration) |
| [src/speculative.rs](src/speculative.rs) | Parameter-free Witness copy drafter, lossless greedy/stochastic speculative verifier, and `KoraTree` cost optimizer |
| [src/v4_blueprint.rs](src/v4_blueprint.rs) | Hardware-aligned mod-64 Kora v4.0 presets, bounded `ReLU^2`, real orthonormal FWHT, and calibrated Hadamard `Q4_0` simulator |

## Environment

| Variable | Use |
|---|---|
| `KORA_CACHE_DIR` | Path to a cache generation or its `local_cache_v7` parent, including `tokenizer.json` and validation shards. |
| `KORA_UNIQUE_MANIFEST` | Path to `manifest_1gib_unique.json` for the unique corpus extension. |
| `KORA_V27_EXE` | Optional path to the native v27 executable for export tests that load the image and generate on CPU. |
| `_LINK_` | Optional MSVC linker flags. In PowerShell, `$env:_LINK_='/NOIMPLIB /NOEXP'` suppresses import-library and export-file output. |

## RX 7900 XTX Vulkan qualification & Opt 12/13 + Kora v4.0 records

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/diagrams/kora_v40_hybrid_loop_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../docs/diagrams/kora_v40_hybrid_loop_architecture_light.svg">
  <img alt="Kora v4.0 Hybrid-Loop Architecture: 3:1 Grouped Gated DeltaNet with Householder reflection beta in (0, 2), iso-stored 2x recurrent core (12 to 18 layers), and verified O(1) 4K KV cache savings (-57.5% to -74.4%)" src="../docs/diagrams/kora_v40_hybrid_loop_architecture_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/diagrams/kora_v40_burn_benchmarks_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../docs/diagrams/kora_v40_burn_benchmarks_light.svg">
  <img alt="Kora v4.0 Hybrid-Loop two-seed 1 GiB probe results (12/12 wins, -0.0105 OOD Wiki) and pure-Rust Burn/CubeCL Vulkan optimization ladder on RX 7900 XTX (6.72x speedup to 97.6K tok/s, +43% vs PyTorch ROCm, and Flagship 510M at 20.5K local Vulkan)" src="../docs/diagrams/kora_v40_burn_benchmarks_light.svg">
</picture>

All protocol arms (`Arm 0-4`), all **15 / 15 fused CubeCL kernel families**, and
a **multi-seed real-data `1 GiB unique` architectural ablation suite** (from
Standard Dense Transformer through Kora v3.0 to **Kora v4.0 Hybrid-Loop**) were
verified sequentially (strictly one GPU process at a time, `overflow_retries=0`,
zero non-finite losses) on an **AMD Radeon RX 7900 XTX** (`gfx1100`, 24 GiB
VRAM, Vulkan `spirv_4098_29772`, Burn `0.22.1` + CubeCL `0.11.4`, zero ROCm and
zero PyTorch).

### Arm 0: Vulkan capabilities and F16 WMMA ceiling

`probe` confirms `F32=true`, `F16=true`, `I32=true`, `I64=true`, `plane=32-64`,
`smem=32768`, `cmma_f16_16x16x16=true` (`BF16=false`, `Flex32=false`).
Synchronized GEMM peak reaches **`49.08 TFLOP/s` F16** (`4.13x` over FP32
`11.88 TFLOP/s` on `4096^3`).

### Arena25M & Flagship 510M optimization progression (Baseline -> Opt 12)

| Stage | Key optimization | Arena25M Full (`b=8,a=4,T=1K`, pre-E2 / E2-active) | Arena25M Real `1 GiB` (`Full` / `V_Stack`) | Flagship 510M @ 4K (`a=4` / `a=8`, VRAM) | Speedup vs Baseline |
|---|---|---:|---:|---:|---:|
| Baseline | Initial Burn Vulkan port | 14,522 / 15,930 tok/s | — | 3,677 tok/s (`--grad-ckpt`, 7.97 GiB) | 1.00x / 1.00x |
| Opt 4 | Tight 64-aligned MoE tiles + F16 Copy-CE/attn | 33,344 / 40,507 tok/s | — | 4,773 tok/s (`--grad-ckpt`, 7.97 GiB) | 2.54x / 1.30x |
| Opt 8 | First 10 fused CubeCL kernels (FP32 FlashGQA, tiled CopyDoc) | 72,374 / 69,075 tok/s | — | 12,114 tok/s (**NO `--grad-ckpt`**, 14.95 GiB) | 4.54x / 3.29x |
| Opt 9 | 12 kernels + Wave64 F16 CMMA FlashGQA + Optim + Zero-Atomic MoE | 84,410 / 80,900 tok/s | — / 58,715 tok/s | 14,038 tok/s (**NO `--grad-ckpt`**, 15.05 GiB) | 5.30x / 3.82x |
| Opt 10 | Wave64 64-lane FlashGQA staging + 4-step Polar-Express | 88,255 / 78,719 tok/s | — / 59,904 tok/s | 15,828 / 15,372 tok/s (`a=4`, 15.40 GiB) | 5.54x / 4.30x |
| Opt 11 | Fused E2 + F16 Polar-Express + zero-transpose Muon + direct-F16 `relu2_amp` & `Copy-CE` | 92,752 / 85,112 tok/s | 72,898 / 67,820 tok/s | 17,319 (`a=4`) / 19,142 (`a=8`, 14.08 GiB) | 5.82x / 5.21x |
| **Opt 12** | **Single-node packed `mHC2` + `depth_route_streams` + zero-atomic `e2_inputs` + 2-barrier FlashGQA Turbo** | **97,613 / 89,099 tok/s** (`86,275` avg) | **83,604 (`76,469` E2) / 76,712 (`73,307` E2)** | **17,497 (`a=4` profiled) / 20,494 peak (`19,785` E2, `a=8`, 14.22 GiB)** | **6.72x / 5.57x** |
| **Opt 13** | **Native BSHD FlashGQA (`+4.05%` vs BHSD A/B) + fused `sem_weighted_gather` (`-430 MiB` VRAM) + GPU `engram_hash` + V3/V2 F16** | **92,776 peak / 86,124 avg** (E2 active) | **72,410 peak / 71,421 avg (`V_Stack`)** (`+43%` over PyTorch ROCm 49.8K) | **16,447 (`a=4`) / 19,150 (`a=8`, `13.80 GiB` in-use, `-430 MiB`)** | **6.39x / 5.21x** |

- **Arena25M `Dense` (`10.10M`):** `196,991` peak (`195,621` avg) synthetic; **`160,102` peak (`154,208` avg)** on real `1 GiB unique` long documents (`FlashGQA` Turbo cut real-doc attention overhead `2.43x`, from `+90.4 ms` down to `+37.2 ms`).
- **Arena25M `Trunk` (`10.19M`):** `132,849` peak (`131,476` avg) synthetic.
- **Flagship 510M @ 4K (`a=4`, profiled, Opt 12, NO `--grad-ckpt`):** `Data+Layout 2.99 ms (0.3%) | Fwd+CopyCE 253.58 ms (26.4%) | Bwd+Accum 466.06 ms (48.6%) | Optim+Commit 236.88 ms (24.7%)` (`960.05 ms/step`, `14.22 GiB` in-use / `16.64 GiB` reserved out of `24 GiB`).

### Real-data `1 GiB unique` 2-seed architectural breakthrough (Dense -> v3.0 -> Kora v4.0 Hybrid-Loop)

All arms use matched normalized `1 GiB unique` shards (`600` steps = `19.66M`
unique tokens, cosine schedule, `batch=8, accum=4, seq=1024`, `precision=f16`,
`overflow_retries=0`, `amp_scale=2048.0`, 64-window 4-domain probe evaluation;
full dual-theme report and SVGs in [../benchmarks/kora_rs_burn_v40_report/comparison.md](../benchmarks/kora_rs_burn_v40_report/comparison.md)):

| Model | Seed | 4K Trunk KV | Stored / Active | Throughput | Mix BPB | Prod BPB | EN | Cosmo | Code | OOD Wiki BPB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard Dense Transformer (`12L`) | `4829` | 48.00 MiB | 10.10M / 10.10M | 150,956 tok/s | 1.5195 | 1.4714 | 1.6910 | 1.3487 | 1.4158 | 2.0866 |
| `Kora v3.0 V_Stack` Control (`12L`) | `4829` | 48.00 MiB | 25.43M / 13.63M | 58,715 tok/s | 1.2639 | 1.2112 | 1.4750 | 1.1494 | 1.0213 | 1.6488 |
| `Kora v3.0 V_Stack` Control (`12L`) | `9059` | 48.00 MiB | 25.43M / 13.63M | 68,092 tok/s | 1.2635 | 1.2111 | 1.4734 | 1.1494 | 1.0228 | 1.6423 |
| **`Kora v3.0` 2-Seed Mean** | **2-seed** | **48.00 MiB** | **25.43M / 13.63M** | **63,403 tok/s** | **1.2637** | **1.2112** | **1.4742** | **1.1494** | **1.0221** | **1.6456** |
| `Kora v4.0 Hybrid` (`12L`, `3:1 DeltaNet+SiLU`) | `4829` | **12.28 MiB (-74.4%)** | 25.44M / 13.64M | 65,204 tok/s | 1.2619 | 1.2095 | 1.4725 | 1.1502 | 1.0170 | 1.6480 |
| `Kora v4.0 Hybrid` (`12L`, `3:1 DeltaNet+SiLU`) | `9059` | **12.28 MiB (-74.4%)** | 25.44M / 13.64M | 65,321 tok/s | 1.2643 | 1.2120 | 1.4732 | 1.1504 | 1.0248 | 1.6479 |
| `Kora v4.0 Hybrid-Loop3-V4A` (`24L` eff.) | `4829` | 28.53 MiB (-40.6%) | 25.44M / 13.64M | 34,292 tok/s | **1.2589** | **1.2060** | 1.4706 | **1.1443** | **1.0154** | 1.6450 |
| `Kora v4.0 Hybrid-Loop3-V4A` (`24L` eff.) | `9059` | 28.53 MiB (-40.6%) | 25.44M / 13.64M | 34,372 tok/s | 1.2609 | 1.2088 | 1.4691 | 1.1471 | 1.0227 | 1.6343 |
| **`Kora v4.0 Hybrid-Loop2-V4A` (`18L` eff.)** | **`4829`** | **20.41 MiB (-57.5%)** | **25.44M / 13.64M** | **45,513 tok/s** | **1.2597** | **1.2069** | **1.4711** | **1.1450** | **1.0169** | **1.6367** |
| **`Kora v4.0 Hybrid-Loop2-V4A` (`18L` eff.)** | **`9059`** | **20.41 MiB (-57.5%)** | **25.44M / 13.64M** | **44,824 tok/s** | **1.2594** | **1.2073** | **1.4674** | **1.1451** | **1.0221** | **1.6334** |
| **Kora v4.0 Hybrid-Loop2-V4A 2-Seed Mean** | **2-seed** | **20.41 MiB (-57.5%)** | **25.44M / 13.64M** | **45,169 tok/s** | **1.25955 (-0.00415)** | **1.2071 (-0.00405)** | **1.46925 (-0.00495)** | **1.14505 (-0.00435)** | **1.0195 (-0.00255)** | **1.63505 (-0.01050)** |
| `Kora v4.5 Full` (`KDA+SharedKV+ZC`, `18L`) | `4829` | **8.41 MiB (-82.5%)** | 25.54M / 13.75M | 39,881 tok/s | 1.2578 | 1.2051 | 1.4691 | 1.1433 | 1.0149 | 1.6412 |
| `Kora v4.5 Full` (`KDA+SharedKV+ZC`, `18L`) | `9059` | **8.41 MiB (-82.5%)** | 25.54M / 13.75M | 39,746 tok/s | 1.2577 | 1.2054 | 1.4670 | 1.1433 | 1.0183 | 1.6370 |
| `Kora v4.5 Full` 2-Seed Mean | 2-seed | **8.41 MiB (-82.5%)** | 25.54M / 13.75M | 39,814 tok/s | 1.25778 (-0.00593) | 1.2053 | 1.46808 | 1.14330 | 1.01661 | 1.63912 |
| `Kora v4.5 Lean` (`--lean-v5`, no FFN boost) | `4829` | **8.41 MiB (-82.5%)** | 24.70M / 12.90M | 43,890 tok/s | 1.2592 | 1.2067 | 1.4698 | 1.1459 | 1.0161 | 1.6352 |
| **`Kora v5.0 Iso-Param Lean-A`** (`--lean-v5-isoparam`) | **`4829`** | **8.41 MiB (-82.5%)** | **25.49M / 13.69M** | **44,925 tok/s** | **1.2564** | **1.2035** | **1.4684** | **1.1416** | **1.0126** | **1.6363** |
| **`Kora v5.0 Iso-Param Lean-A`** (`--lean-v5-isoparam`) | **`9059`** | **8.41 MiB (-82.5%)** | **25.49M / 13.69M** | **44,664 tok/s** | **1.2579** | **1.2057** | **1.4670** | **1.1452** | **1.0167** | **1.6245** |
| **Kora v5.0 Iso-Param Lean-A 2-Seed Mean** | **2-seed** | **8.41 MiB (-82.5%)** | **25.49M / 13.69M** | **44,794 tok/s** | **1.25716 (-0.00656)** | **1.2046** | **1.46771 (-0.00648)** | **1.14339 (-0.00601)** | **1.01468 (-0.00735)** | **1.63038 (-0.01519)** |
| `Kora v5.0 Ouro Adaptive Lean-A` (`mean_depth=1.352`) | `4829` | **8.41 MiB (-82.5%)** | 25.49M / 13.69M | 44.7K steady | 1.2574 | 1.2043 | 1.4701 | 1.1430 | **1.0116** | 1.6343 |

Key empirical findings:
- **Kora v5.0 Ouro Adaptive Early-Exit (`--adaptive-loop --adaptive-prior-tau 0.5`):** with only `+513` halt-head parameters, converges smoothly to `mean_depth = 1.352` (~65% early exits after Pass 1), beating both `v4.5 Full` and `v4.0 Hybrid-Loop` (`1.2574` Mix, `1.6343` OOD Wiki) while setting a new single-seed best **Code BPB (`1.0116`)**.
- **Kora v5.0 Iso-Param Lean-A (`--deltanet-kda --shared-global-kv --zero-centered-rms --lean-v5-isoparam --loop-passes 2`):** new overall 2-seed champion (`1.25716` Mix BPB, `−0.00656` vs v3.0, `−0.00237` vs v4.0, `−0.00062` vs v4.5 Full; OOD Wiki `1.63038`, `−0.01519` vs v3.0 and `−0.00874` vs v4.5 Full) while running **`+12.5%` faster** than v4.5 Full (`44.8K` vs `39.8K tok/s`), cutting 4K live KV cache by **`−82.5%`** (`8.41 MiB` vs `48.00 MiB`), and eliminating `SharedSemBank` and `E2`.
- **Opt 14 + Kora-150M / Flagship 510M @ 4K on RX 7900 XTX (`corpus_v2_32k` + `val_510m`):** segmented zero-atomic MoE `dW` + F16 `moe_combine` + KDA forward-cache reuse + packed BSHD `remat.rs` lifted Flagship 510M v4.5 Full Loop2 (`--grad-ckpt`, `B=4, accum=2, --polar-express`) from `5,689` to **`8,714 tok/s` steady (peak `8,991 tok/s`, `+53.2%`, `14.47 GiB` reserved)**, Flagship 510M v4.5 Lean fits **without `--grad-ckpt`** (`9,128 tok/s` steady / `9,386` peak), and the new v1-tier **Kora-150M** (`143.36M / 51.61M`) trains at **`21,853 tok/s` steady (peak `22,451 tok/s`)** @ 4K without `--grad-ckpt` (`12.51 GiB` in-use).
- **Kora v3.0 vs Standard Dense Transformer:** `-0.2556 BPB` (`-16.82%` Mix, `-27.86%` Code, `-20.98%` OOD Wiki).
- **Kora v4.0 Hybrid (`--hybrid-deltanet`, 3:1 Grouped Gated DeltaNet + SiLU + Householder `beta in (0, 2)`):** replaces 75% of attention layers with O(1) recurrent delta-rule state (`-74.4%` trunk KV at 4K on Arena, `-70.9%` on Flagship) while beating 100%-softmax `v3.0` on 2-seed mean (`1.2631` vs `1.2637`).
- **Kora v4.0 Hybrid-Loop2-V4A (`--hybrid-deltanet --loop-passes 2`):** achieves a unanimous **12 / 12 strict win across every domain on both independent seeds** (`-0.00415 BPB` Mix, `-0.01050 BPB` OOD Wiki, `-0.00495` EN, `-0.00435` Cosmo, `-0.00255` Code) at identical `25.44M` stored weights while STILL cutting 4K live KV cache by **`-57.5%`** (`20.41 MiB` vs `48.00 MiB`).
- **Flagship 510M @ 4K (`--hybrid-deltanet`, NO `--grad-ckpt`, `a=4`):** runs cleanly at `14,202 tok/s`, `14.19 GiB` VRAM in-use, `overflow_retries=0`, and cuts 4K inference KV cache from `112.00 MiB` down to **`32.63 MiB` (`-70.9%`)**.
- **Single-seed negative / neutral ablations (600 steps, `seed=4829`, preserved as opt-in flags):** `--fine-moe-top4` (`1.2644` / `s9059 1.2656`), `--sem-2d-balance` (`1.2645`, new best single-layer Code `1.0210`), `--polar-express` (`1.2652`), `--bounded-relu2` (`1.2658`), `--mtp-weight 0.20` (`1.2680` at narrow `d=256`), `--mhc-ortho` (`1.2688`, OOD Wiki `1.6426`), `arena25m-v4` `64x64 Top-2` (`1.2831`, starved width).
- **Power-EMA** beat or tied Tri-SWA on every evaluated run (`pema_short` / `pema_medium`).

### Arm 4b: Static-shape Vulkan KV-cache decode (`Arena25M`, F16 greedy, 33 tokens)

Padding decode attention in `KoraKvCache` to pre-allocated power-of-2 capacity
eliminated per-token SPIR-V specialization (`3.45x–5.45x` over dynamic KV,
`4.98x–29.20x` over uncached, 100% SHA-256 identical greedy output):

| Prompt `T` | Static-shape `--kv-cache` | Dynamic `--kv-cache` | Uncached `--no-kv-cache` | Speedup vs Uncached | Greedy SHA-256 & `copy` |
|---:|---:|---:|---:|---:|:---:|
| 64 | **68.04 tok/s** | 19.70 tok/s | 2.33 tok/s | **29.20x** | Exact match (`2eca6bcd3a5e`, `0.2805`) |
| 256 | **67.32 tok/s** | 12.36 tok/s | 4.15 tok/s | **16.22x** | Exact match (`432f38428354`, `0.2881`) |
| 1024 | **65.14 tok/s** | 15.08 tok/s | 10.30 tok/s | **6.32x** | Exact match (`5e1a94592149`, `0.2913`) |

Follow the [benchmark protocol](BENCHMARK_PROTOCOL.md) for CPU gates, Vulkan
commands, memory limits and telemetry. Run **one explicitly approved GPU
process at a time**. The [Vulkan optimization report](VULKAN_OPTIMIZATION_REPORT.md)
explains the timing methodology and memory risks. The
[multi-backend and CubeCL roadmap](MULTI_BACKEND_AND_CUBECL_ROADMAP.md) covers
proposed kernels, memory budgets and numerical acceptance criteria. The
18-paper theory and CubeCL kernel engineering suite lives in
[docs/architecture_proposals/README.md](docs/architecture_proposals/README.md).
