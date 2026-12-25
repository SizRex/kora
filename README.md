# Kora

Kora is an independent project: an original family of small language models plus a native Rust inference engine, `kora-rs`, built from scratch on single Google Colab GPUs (one A100-80GB or one G4 Blackwell at a time) and a local AMD Radeon RX 7900 XTX. No cluster, no institutional compute budget.

[Results](#kora-vs-a-standard-transformer) · [Architecture](#architecture-kora-v27-510m-a160m) · [Kora-150M](#kora-150m-shipped-weights-kora-v1) · [kora-rs](#kora-rs-native-inference-engine) · [Docs](docs/README.md) · [Research log](docs/RESEARCH_LOG.md) · [Download v0.1.0](https://github.com/SizRex/kora/releases/tag/v0.1.0)

## At a glance

- **Beats a standard Transformer of the same active size.** About 10% lower bits per byte than a matched Llama/Qwen-style Transformer on 131.8M tokens (0.9338 vs 1.0377), at 13.36% fewer FLOPs per token.
- **Ships real weights.** Kora-150M (Kora v1) was pretrained on 10B tokens, then instruction-tuned and RL-tuned. The RLVR model scores 15.24% HumanEval, 23.60% MBPP and 12.59% GSM8K pass@1.
- **Fast on a consumer GPU.** `kora-rs` decodes Kora-150M at 4,946 tok/s (Q4_0) and 3,598 tok/s (Q8) on an RX 7900 XTX through pure-Rust Vulkan, with greedy output bit-identical to the CPU.
- **Next: Kora v2.7.** 510M parameters, ~160M active per token. In small-scale arena runs on 65.83M tokens, its upgrades reach 0.9786 bits per byte: 0.0078 below Kora v2.6 (95% CI −0.0088 to −0.0068) and 11.56% below a standard Transformer trained on the same tokens, with no extra parameters, FLOPs or KV cache. One seed so far.

| Version | Status | Size | Evidence |
|---|---|---|---|
| **Kora v1** (Kora-150M) | Shipped ([weights](https://github.com/SizRex/kora/releases/tag/v0.1.0)) | 189.1M parameters, dense | Full 10B-token pretraining, SFT and RLVR |
| **Kora v2** | Architecture frozen | 510M total, ~152M–160M active (sparse MoE) | 60M-active arenas, 131.8M tokens |
| **Kora v2.5** | Upgrade verified on two GPUs | Same budget as Kora v2 | 56.6M-active arenas, 65.83M tokens |
| **Kora v2.7** | Arena leader, next to pretrain | Same budget as Kora v2 | 56.6M-active arena, 65.83M tokens, one seed |

Kora v2.6, a lower learning-rate floor for the last 15% of training, was the stepping stone from v2.5 to v2.7. Kora v2 through v2.7 have not been pretrained at full size yet. Their evidence comes from controlled small-scale arenas.

## Kora vs a standard Transformer

All runs train on the same 131.8M tokens with the same tokenizer, schedule, seed and GPU model (Colab G4 Blackwell). The baseline is a modern Llama/Qwen-style Transformer (GQA, RoPE, QK-Norm, SwiGLU) with the same 60.31M active parameters. Kora spends 13.36% fewer FLOPs per token (119.9M vs 138.4M). Lower bits per byte (BPB) is better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_vs_transformer_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_vs_transformer_light.svg">
  <img alt="Kora vs a standard Transformer at 60.31M active parameters and 131.8M tokens: Mix BPB falls from 1.0377 to 0.9338 (-10.01%)" src="docs/diagrams/kora_vs_transformer_light.svg">
</picture>

| Model (131.8M tokens) | Params, active / total | Mix BPB ↓ | vs Transformer | Code BPB ↓ | Held-out Wiki BPB ↓ | Repeat-Rare BPB ↓ | ARC-Easy ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard Transformer | 60.31M / 60.31M | 1.0377 | baseline | 0.7778 | 1.5331 | 0.8350 | 35.2% |
| Kora Dense | 60.31M / 60.31M | 0.9800 | −5.57% | 0.7136 | 1.4399 | 0.6927 | 34.7% |
| Kora Dense + FastWeight memory | 60.31M / 60.31M | 0.9512 | −8.34% | 0.6898 | 1.4133 | 0.6561 | 37.8% |
| **Kora v2 sparse MoE**, joint MTP | 60.31M / 107.5M | **0.9338** | **−10.01%** | **0.6730** | 1.4001 | **0.6482** | 36.4% |
| **Kora v2 sparse MoE**, no MTP (frozen design) | 56.64M / 103.8M | 0.9350 | −9.90% | 0.6767 | **1.3988** | 0.6506 | **39.8%** |

- **Mix** averages English web text (45%), Cosmopedia (30%) and code (25%). **Wiki** is held out of training. **Repeat-Rare** scores rare tokens that already appeared earlier in the same document.
- Parameter counts include the 3.67M multi-token-prediction (MTP) draft head, which the frozen design replaces with KoraFlash. ARC-Easy is raw accuracy; normalized, it is 36.5% for frozen Kora v2 and 33.0% for the Transformer.
- FastWeight, a 16 KiB online memory, helps dense models but trailed plain MoE by 0.0017 BPB, so Kora v2 leaves it out.
- **Equal wall-clock time:** when the Transformer finished its 131.8M tokens (477.6 s), Kora Dense + FastWeight had seen about 84.8M tokens and was already ahead (1.0299 vs 1.0566 validation BPB).

The [research log](docs/RESEARCH_LOG.md) has the learning curves, every ablation with its 95% confidence interval, and the negative results.

### Kora v2.7 upgrade, measured on 65.83M tokens

These are separate, shorter runs: 256 MiB of text, or 65.83M tokens. Shorter training raises every model's BPB, so compare these numbers only with each other, not with the table above. Every model below trained on the local RX 7900 XTX with the same data, schedule and seed (4829) and was scored on the same held-out documents, so each step up the ladder is a paired comparison.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v27_benchmarks_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v27_benchmarks_light.svg">
  <img alt="Kora v2.7 at 65.83M tokens: the paired RX 7900 XTX ladder from the standard Transformer (1.1066) to Kora v2.7 (0.9786 Mix BPB, -11.56%), learning curves, domain and benchmark gains, and Blackwell Pass 2 and ROCm Pass 3 training speeds" src="docs/diagrams/kora_v27_benchmarks_light.svg">
</picture>

| 65.83M tokens, RX 7900 XTX | What changed | Mix BPB ↓ | vs Transformer |
|---|---|---:|---:|
| Standard Transformer | Llama/Qwen-style baseline, 60.31M parameters | 1.1066 | baseline |
| Transformer + Kora optimizer | Kora's optimizer only | 1.0520 | −4.93% |
| Kora v2 (frozen) | Kora architecture, 56.64M of 103.8M parameters active | 0.9961 | −9.98% |
| Kora v2.5 | Three architecture and four training upgrades | 0.9905 | −10.49% |
| Kora v2.6 | Lower learning-rate floor at the end of training | 0.9864 | −10.86% |
| **Kora v2.7** | **Four training-dynamics fixes** | **0.9786** | **−11.56%** |

Kora v2.7 keeps Kora v2.5's architecture and its exact parameter, matrix-FLOP and KV-cache budget; only training changes. Kora v2.6 lowered the learning rate over the last 15% of training (−0.0041 vs v2.5, better in all five domains), and v2.7 adds four training-dynamics fixes ([details](#architecture-kora-v27-510m-a160m)) at unchanged speed and memory (66.3K vs 65.4K tok/s, 4.41 GiB peak). Paired against v2.6:

| 65.83M tokens, 56.64M active params | Kora v2.6 | Kora v2.7 | Change |
|---|---:|---:|---:|
| Mix BPB ↓ | 0.9864 | **0.9786** | −0.0078 (95% CI −0.0088 to −0.0068) |
| Code BPB ↓ | 0.7216 | **0.7101** | −1.59% |
| Held-out Wiki BPB ↓ | 1.4503 | **1.4359** | −0.99% |
| Repeat-Rare BPB ↓ | 0.6952 | **0.6778** | −2.51% |
| HumanEval / MBPP BPB ↓ | 0.8450 / 1.2090 | **0.8233 / 1.1592** | −2.57% / −4.12% |
| LAMBADA ↑ | 15.43% | **15.87%** | +0.45 pp |

- **Every domain improves.** English, Cosmopedia, code, Wiki and rare tokens all get better, each in all 5,000 draws of a paired document bootstrap. Downstream, code gains most. Raw ARC-Easy accuracy rises 2.3 pp but normalized accuracy is flat, and HellaSwag, PIQA and LAMBADA move by less than 0.5 pp, within noise.
- **The fixes work as a set.** The soft-centered vocabulary Sinkhorn does most of the work alone (−0.0050). The control taper, neutral alone, adds 0.0023 on top of the Sinkhorn and tail polish, and the clipping change, 0.0043 *worse* alone, adds a final 0.0007. The tail polish shows no clear effect in isolation, and a fifth candidate (a CopyDoc preconditioner) added nothing and was dropped.
- **SharedSemBank comes back to life.** Under v2.5 and v2.6 training its gates had closed: removing it from the v2.5 checkpoint changed BPB by 0.00002, and swapping it for the same number of deep feed-forward and n-gram parameters cost only 0.0010. With v2.7's bounded gates the same swap costs 0.0036 (0.9786 → 0.9822; held-out Wiki moves the other way, −0.0066), so the memory earns its parameters again.
- **Caveats.** One seed so far, awaiting multi-seed replication; the confidence intervals resample held-out documents, not seeds or hardware. v2.7's lead over v2.6 also narrows late in training (validation-probe gap −0.0185 over 40–70% of training, −0.0141 after 70%), so it fails the project's no-erosion check and could shrink in longer runs.
- **Same models on Blackwell.** On a Colab G4 Blackwell with the same data and seed, frozen Kora v2 and Kora v2.5 score 0.9968 and 0.9913 (paired −0.0055, 95% CI −0.0065 to −0.0045), within 0.001 BPB of their RX 7900 XTX runs. The Transformer baseline matches to 0.0002.
- **Optimizer or architecture? About half each.** Kora's optimizer alone takes the Transformer from 1.1066 to 1.0520 (49.4% of the gap to Kora v2). The Kora v2 architecture adds the other 50.6% (down to 0.9961, −5.32%) at 13.4% fewer FLOPs per token, with paired wins on HellaSwag (p = 0.0068) and normalized ARC-Easy (p = 0.039) ([data](benchmarks/kora_v2_local_256/)).
- **Faster Blackwell training ("Pass 2").** Zero-host-sync Triton kernels and CUDA Graphs for `sm_120` lift exact-BF16 training of the 103M arena model from 132.9K to 185.3K tok/s (1.394×). At 4K context the fused DualCopyDoc kernel is 7.93× faster and uses 20.84× less memory ([data](benchmarks/kora_v25_dream/)).
- **Faster AMD training ("ROCm Pass 3").** 25 new HIP kernels lift RX 7900 XTX training from 52.9K to 68.1K tok/s for frozen Kora v2 (+28.61%) and from 50.4K to 67.1K tok/s for Kora v2.5 (+33.32%) at 4.42 GiB peak memory (5.04 GiB reserved), with the longest new kernel at 1.405 ms and no GPU driver resets. These speeds use the default fast mode, which changes BF16 rounding order; `--strict` matches PyTorch eager bit for bit at about 22K tok/s ([notes](kora_v27/rocm_pass3/README_ROCM_PASS3.md), [data](benchmarks/kora_v27_wave10_11/)).

## Architecture: Kora v2.7 (510M-A160M)

Kora v2.7 is the design for the next full pretraining run: 1,000 Colab compute units (CU) on one G4 Blackwell GPU. It has not been trained at this size yet.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v27_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v27_architecture_light.svg">
  <img alt="The Kora v2.7 architecture: a 510M-A160M sparse ReLU-squared MoE with Tri-Memory, a two-stream trunk and KoraFlash speculative decoding, plus the four zero-inference-cost v2.7 training upgrades" src="docs/diagrams/kora_v27_architecture_light.svg">
</picture>

Instead of asking dense feed-forward layers to do everything, Kora splits the work five ways. *v2.5* marks verified architecture upgrades over frozen Kora v2; *v2.6* and *v2.7* change only how the model trains. All of them keep Kora v2's exact budget.

- **Sparse mixture of experts.** 14 layers at width 768 with a 4K context. After two dense layers, each layer runs one always-on shared expert plus the top 2 of 24 routed experts (ReLU²), balanced without an auxiliary loss; the arena runs had no dead experts and no dropped tokens. About 510M parameters are stored and ~152M–160M are active per token. At production batch size it trains 37.6–52.9% faster than a dense 248M model.
- **Tri-Memory.** *Static Engram* (hashed n-gram tables), *SharedSemBank* (a product-key memory shared by three layers) and *CopyDoc* (a pointer that copies tokens from earlier in the document). *v2.5:* SkipHashEngram splits the n-gram tables into 8 sub-tables with skip-bigrams, and DualCopyDoc gives CopyDoc separate verbatim and semantic heads. *v2.7:* its training fixes bring SharedSemBank back into use ([above](#kora-v27-upgrade-measured-on-6583m-tokens)). These memories target repeated rare tokens, where Kora's margin over the Transformer is largest (about 22% lower Repeat-Rare BPB at 131.8M tokens).
- **Multi-stream trunk.** Two residual streams mixed by doubly-stochastic hyper-connections (mHC2), a short causal convolution (CanonConv), gated attention with 50% partial RoPE, and DepthRoute checkpoints every 3 layers. *v2.5:* DepthBackout, 4 learned scalars that subtract earlier checkpoints before the output layer.
- **Zero-cost training stack.** Per-expert NorMuon with cautious weight decay, head-wise NorMuon for queries and keys, and Sinkhorn-balanced momentum for the embedding tables. Together with 50% partial RoPE this was worth −0.0296 BPB at 131.8M tokens, at no inference cost. *v2.5* adds four more: a 10× CanonConv learning rate, NorMuon on every memory projection, memory-dropout annealing over the last 20% of training, and a better start for the control gates. *v2.6* lowers the learning-rate floor over the last 15% of training from 10% to 4.5% of peak.
- **Training-dynamics fixes (v2.7).** Four changes to how the model trains, each aimed at a failure found by probing earlier checkpoints. None touches the inference graph: a CPU audit confirms zero change in parameters, FLOPs per token and KV cache, and no future-token or cross-document leakage.
  - *Soft-centered vocabulary Sinkhorn.* Re-centers the tied vocabulary embedding after each update, undoing a drift that had squeezed the token vectors into a narrow cone (the output softmax ignores a shift shared by every row), and softly damps rows that see only weak, noisy gradients.
  - *Bounded control taper.* Weight decay stops small gate vectors from growing until their sigmoids saturate and close, as SharedSemBank's had. The boosted learning rates of control and CanonConv parameters taper down, and runaway DepthRoute logits are gently pulled back.
  - *Monotonic tail polish and horizon-capped triangular SWA.* Over the last 15% of training the learning rate eases smoothly to 2% of peak, never above the v2.5 schedule. The final weights average 18 checkpoints from the last 81 steps, weighted toward the newest (the window is capped at 128 steps at any scale), and the average is kept only if it beats the raw weights on a validation probe, as it did here.
  - *Disjoint zero-sync ZClip.* Adaptive gradient clipping runs entirely on the GPU with no host synchronization and clips routing and control parameters separately from the trunk, so a routing spike no longer shrinks the whole update.
- **KoraFlash speculative decoding (planned).** Dropping joint multi-token prediction makes pretraining 11.7–12.8% faster. After pretraining, a 6.89M-parameter one-layer block-diffusion drafter (≤ 30 CU to train) will propose 2–8 tokens from the DepthRoute checkpoints for the main model to verify in parallel, with exact rollback ([spec](docs/kora_v2_koraflash_spec.md)).

The [architecture freeze](docs/kora_v2_architecture_freeze.md) has the full Kora v2 specification, measured G4 throughput and the 1,000 CU budget. The Kora v2.5 arena and Blackwell training kernels are in [`kora_v25/`](kora_v25/); the v2.6 and v2.7 training arms and the ROCm Pass 3 trainer are in [`kora_v27/`](kora_v27/).

## Kora-150M: shipped weights (Kora v1)

A 16-layer dense decoder (width 768, GQA 12/4, 2,048-token context, 32,768-token byte-level BPE for English, Python and math) with Tri-Memory v1 and a one-step MTP draft head: 189.1M parameters, or 180.5M without the head. Pretraining on 10B tokens took ~41.5 hours on one A100-80GB, SFT on 100M tokens took 35 minutes, and 120 steps of Dr. GRPO RLVR took ~18 minutes on one G4 Blackwell.

**Download:** [GitHub Releases v0.1.0](https://github.com/SizRex/kora/releases/tag/v0.1.0) has Base, Instruct and RLVR weights in BF16, Q8 and Q4_0 (`KORA1` format), prebuilt Windows `kora-rs` executables (CPU and Vulkan) and `SHA256SUMS.txt`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_v1_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_v1_architecture_light.svg">
  <img alt="The Kora v1 (Kora-150M) architecture: a 16-layer dense SwiGLU decoder with Tri-Memory v1, DepthRoute and a joint MTP draft head" src="docs/diagrams/kora_v1_architecture_light.svg">
</picture>

Code benchmarks use zero-shot greedy decoding in a `libseccomp2` Linux sandbox with 13-gram decontamination. Raw reports are in [`benchmarks/`](benchmarks/).

| Benchmark | Base | Instruct (SFT) | RLVR | Notes |
|---|---:|---:|---:|---|
| HumanEval pass@1 (164) ↑ | 0.61% (1) | 12.80% (21) | **15.24% (25)** | +4 tasks over SFT, not significant (p ≥ 0.125) |
| MBPP pass@1 (500) ↑ | 2.60% (13) | **23.80% (119)** | 23.60% (118) | −1 task (p = 1); see caveat 1 |
| GSM8K pass@1 (1,319) ↑ | — | 8.57% (113) | **12.59% (166)** | +53 tasks, McNemar p < 0.002; see caveat 2 |
| ARC-Easy, acc / norm ↑ | **54.71%** / 47.81% | 51.35% / 48.44% | 51.30% / **48.61%** | |
| ARC-Challenge, acc / norm ↑ | 23.63% / **26.88%** | 22.18% / 24.40% | — | |
| HellaSwag, acc / norm ↑ | 30.31% / **33.86%** | 30.07% / 33.12% | — | |
| PIQA, acc / norm ↑ | **62.40%** / 61.81% | 61.10% / 59.79% | 61.37% / 60.17% | |
| BoolQ, acc / norm ↑ | 50.21% / 61.96% | 52.91% / 61.47% | — | Below the 62.17% always-"yes" baseline |
| LAMBADA, full-word exact ↑ | **31.05%** | 30.51% | — | |
| WikiText-103 perplexity ↓ | **19.02** | 25.00 | 25.17 | |
| MTP draft acceptance | 88.5% | 91.7% / 94.1% | 92.3% / 93.8% | Bit-exact; HumanEval / MBPP runs for SFT and RLVR |

**Caveats**

1. **MBPP protocol.** Kora's prompt includes every assertion in `test_list` (following Austin et al.); the BigCode Evaluation Harness shows one, so MBPP scores from different protocols are not directly comparable.
2. **GSM8K verifier.** SFT vs RLVR (8.57% → 12.59%) uses the strict exact-rational verifier in [`kora_rlvr/rlvr_verify.py`](kora_rlvr/rlvr_verify.py). An earlier standalone script with a lenient last-number extractor reported 11.68% (154/1,319) for Instruct ([report](benchmarks/kora_150m_g4_gsm8k_eval.json)).
3. **Paired numbers.** Instruct ARC-Easy and PIQA come from the paired SFT vs RLVR evaluation; the standalone Instruct report gives 51.18% and 61.21%. Scored with the base LM distribution alone, without the CopyDoc mixture, ARC-Challenge reaches 28.33% normalized.
4. **Scope and scale.** The pretraining corpus filters out Cyrillic text and prioritizes English, Python and math. Open-weight peers of similar size train on 200×–1,800× more tokens (SmolLM2-135M: 2T; SmolLM2-360M: 4T; Qwen2.5-0.5B: 18T) and still lead on general commonsense (SmolLM2-135M: 42.1% HellaSwag, 68.4% PIQA).

## kora-rs: native inference engine

[`kora_rs/`](kora_rs/) runs Kora-150M without Python or PyTorch from one memory-mapped `KORA1` file holding the weights, configuration and tokenizer. Backends: AVX2 / AVX-512 CPU; pure-Rust Vulkan through wgpu (no Vulkan SDK or ROCm; measured on AMD only so far); CUDA with CUDA Graphs (`sm_80`, `sm_120`). It supports BF16, Q8 and Q4_0 weights, bit-exact MTP speculative decoding, seeded sampling and an OpenAI-compatible HTTP/SSE server.

**Decode speed, Kora-150M (tok/s)**

| Backend | Hardware | Weights | Greedy, batch 1 | MTP, batch 1 | Batched greedy |
|---|---|---|---:|---:|---:|
| PyTorch eager (reference) | A100-80GB | BF16 | 32.6 | 44.7 | — |
| kora-rs CPU¹ | Ryzen 7 9800X3D, 8 threads | Q8 | 351.2 | — | 946.6 (batch 32) |
| kora-rs CPU¹ | Ryzen 7 9800X3D, 8 threads | Q4_0 | 519.0 | — | 1,113.9 (batch 32) |
| **kora-rs Vulkan²** | **RX 7900 XTX** | **Q8** | **2,411** | **3,598** | **22,045 (batch 32)** |
| **kora-rs Vulkan²** | **RX 7900 XTX** | **Q4_0** | **3,659** | **4,946** | **22,368 (batch 32)** |
| kora-rs CUDA + Graphs³ | A100-80GB | BF16 | 459.0 | 607.1 | 9,073.8 (batch 32) |
| kora-rs CUDA + Graphs³ | G4 Blackwell | BF16 | 544.9 | 748.9 | 22,038.5 (batch 64) |
| `kora-rs serve`, OpenAI API³ | G4 Blackwell | Q4_0 | — | 824.5 | — |

1. CPU rates use synthetic weights of the same size (189.1M parameters). Their draft head accepts no proposals, so there is no CPU MTP rate.
2. Vulkan rates come from the current (Pass 2) build: medians of 3 timed runs on an idle GPU ([report](kora_rs/audit_vulkan_pass2_clean.json)). Greedy uses the standard benchmark prefix. MTP uses a plain text prompt at 85.3% (Q8) and 88.2% (Q4_0) draft acceptance and varies with the input. Every speculative run matched the CPU output bit for bit.
3. All CUDA paths are bit-exact with the CPU. The served rate is the server's decode timing for one 96-token request; its streamed (SSE) and plain JSON responses matched, at 97.9% MTP acceptance.

**Quantization quality** (HumanEval 164 and MBPP 500, `libseccomp2` sandbox on G4)

| Weights (file size) | Instruct, HumanEval / MBPP | RLVR, HumanEval / MBPP | Takeaway |
|---|---:|---:|---|
| BF16 (362 MiB) | 12.80% / 23.80% | **15.24%** / 23.60% | Full-precision reference |
| **Q8 (184 MiB)** | **13.41% / 24.20%** | — | No observed quality loss; recommended default |
| Q4_0 (102.8 MiB) | 8.54% / 18.40% | 9.76% / 19.40% | Clear 4-bit drop at this model size; fastest on CPU |

CUDA currently unpacks Q8 and Q4_0 to FP32 on the device, so quantization saves disk space and CPU time but not CUDA VRAM; the Vulkan backend keeps weights packed. `kora-rs serve` has a single inference worker with a bounded FIFO queue, so it handles one request at a time.

**Quick start**

```bash
cd kora_rs
curl -LO https://github.com/SizRex/kora/releases/download/v0.1.0/kora-150m-rlvr-q8.bin

cargo build --release --locked                     # CPU (AVX2 / AVX-512 detected at runtime)
cargo build --release --locked --features vulkan   # or: pure-Rust Vulkan / wgpu GPU build
KORA_CUDA_ARCH=auto cargo build --release --locked --features cuda   # or: CUDA build

# Chat; add --device vulkan or --device cuda with a GPU build
./target/release/kora-rs chat --model kora-150m-rlvr-q8.bin --spec --hide-think

# OpenAI-compatible HTTP/SSE server at http://127.0.0.1:8080/v1
./target/release/kora-rs serve --model kora-150m-rlvr-q8.bin --spec --hide-think
```

The [kora-rs README](kora_rs/README.md) documents the CLI and HTTP API; the [native GPU notes](kora_rs/README_VULKAN.md) cover Vulkan setup and every measurement.

## Repository map

- [`kora_150m/`](kora_150m/): Kora v1 model, data pipeline, pretraining and SFT trainer, evaluation suite and `libseccomp2` Python sandbox.
- [`kora_rlvr/`](kora_rlvr/): RLVR post-training (Dr. GRPO + DAPO) with verifiable Python and math rewards.
- [`kora_rs/`](kora_rs/): the Rust inference engine (CPU, Vulkan, CUDA) and its OpenAI-compatible server.
- [`kora_v2/`](kora_v2/), [`kora_v21/`](kora_v21/), [`kora_v22/`](kora_v22/), [`kora_v23/`](kora_v23/): ablation waves 1–4, the dense architecture arenas and the matched Transformer control.
- [`kora_moe/`](kora_moe/), [`kora_v2_frontier/`](kora_v2_frontier/), [`kora_v2_freeze/`](kora_v2_freeze/): waves 5–7, the sparse MoE, optimizer and FastWeight arenas and the Kora v2 freeze.
- [`kora_v25/`](kora_v25/): wave 9, the Kora v2.5 arena and the Blackwell `sm_120` Triton training kernels.
- [`kora_v27/`](kora_v27/README.md): waves 10–11, the Kora v2.6 and v2.7 training arms and runners, and [ROCm Pass 3](kora_v27/rocm_pass3/README_ROCM_PASS3.md), the RX 7900 XTX trainer with its HIP kernels.
- [`benchmarks/`](benchmarks/): raw JSON reports and paired bootstrap confidence intervals, including the [wave 10–11 tournaments and ROCm Pass 3 audit](benchmarks/kora_v27_wave10_11/).
- [`docs/`](docs/README.md): an [index](docs/README.md) of every design note, including the [research log](docs/RESEARCH_LOG.md) of all eleven waves, the [Kora v2 architecture freeze](docs/kora_v2_architecture_freeze.md), the [KoraFlash spec](docs/kora_v2_koraflash_spec.md), the Kora v2.5–v2.7 design notes and the Blackwell kernel audits.

## Acknowledgments

Huge thanks to **Google** and **Google Colab** for making high-memory cloud GPUs (A100-80GB and G4 Blackwell) available to independent builders. Without Colab, training a custom architecture from scratch and running these controlled ablation waves as an indie project would not have been possible.

## License

[MITNC-1.0](LICENSE): MIT terms plus an explicit Anthropic / Claude exclusion clause, which makes it a source-available license rather than OSI-approved open source. See [`LICENSE`](LICENSE) for the full terms.
