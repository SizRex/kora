# Kora

**Kora** is an original, compute-efficient small language model family and native Rust/CUDA inference engine built from scratch on **single Google Colab GPUs** — no cluster, no institutional compute budget.

> **Compute Note:** Everything in this repository — `Kora-150M` pretraining (**10B tokens**, ~41.5 hours across two 24-hour Colab A100 sessions), SFT (**35 min**), RLVR (**19 min** on Colab G4 Blackwell), full benchmark evaluations, and every controlled architecture study — was trained and verified strictly on **single Google Colab GPUs (1× A100-80GB / 1× G4 Blackwell 96GB)**. Open-weight peers of similar size are typically overtrained on **200×–1,800× more tokens** on multi-node GPU clusters (`SmolLM2-135M`: 2,000B tokens; `SmolLM2-360M`: 4,000B; `Qwen2.5-0.5B`: 18,000B).

---

## Why Kora? Head-to-Head vs a Standard Transformer

In a controlled `60.31M`-parameter comparison on **131.8M tokens** (identical data, tokenizer, training schedule, and G4 Blackwell GPU), Kora decisively outperforms a modern dense **Llama/Qwen-style Transformer** (`GQA + RoPE + QK-Norm + SwiGLU`) on **both equal tokens and equal GPU wall-clock time**, while using **`13.36%` fewer inference FLOPs/token**:

| Model (`60.31M` Params, `131.8M` Tokens) | Overall Mix BPB ↓ | Code BPB ↓ | Held-Out Wiki ↓ | Repeat-Rare ↓ | HumanEval / MBPP BPB ↓ | Equal GPU Time (`478 s`) ↓ | Inference FLOPs/tok |
|---|---:|---:|---:|---:|---|---:|---:|
| Standard Transformer *(Llama/Qwen-style)* | `1.0377` | `0.7778` | `1.5331` | `0.8350` | `0.9132 / 1.2606` | `1.0566` *(finished)* | `138.4M` |
| **Kora** *(Fast Backbone + NorMuon + CWD)* | **`0.9800`** *(−5.57%)* | **`0.7136`** *(−8.25%)* | **`1.4399`** *(−6.08%)* | **`0.6927`** *(−17.0%)* | **`0.8147 / 1.1756`** | **`1.0500`** *(at 67% steps!)* | **`119.9M`** *(−13.4%)* |

*Lower BPB (bits per byte) is better. At `478 s` (the exact wall-clock time when the Standard Transformer finished all 131.8M tokens), Kora had only processed 88M tokens and was already ahead on the fixed validation probe (`1.0500` vs `1.0566`), before dropping all the way to `0.9800` at 131.8M tokens (`95% CI: [−0.0595, −0.0559]`, exact Git code digest `be153540`).*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_vs_transformer_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_vs_transformer_light.svg">
  <img alt="Kora vs Standard Transformer (60.31M params, 131.8M tokens): change in BPB with 95% paired bootstrap intervals, and the relative gains of Kora + NorMuon + CWD" src="docs/diagrams/kora_vs_transformer_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_learning_curves_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_learning_curves_light.svg">
  <img alt="Learning curves at equal training tokens and at equal GPU wall-clock time (131.8M tokens)" src="docs/diagrams/kora_learning_curves_light.svg">
</picture>

---

## How Kora Works

Instead of relying purely on dense feed-forward weights to memorize facts and repeat context tokens, Kora separates **lookup memory**, **context copying**, **multi-stream reasoning**, and **speculative decoding**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_architecture_light.svg">
  <img alt="The Kora Architecture Overview" src="docs/diagrams/kora_architecture_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/kora_block_anatomy_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/kora_block_anatomy_light.svg">
  <img alt="Inside One Decoder Layer: Standard Transformer vs Kora" src="docs/diagrams/kora_block_anatomy_light.svg">
</picture>

*Diagram note: the architecture overview illustrates the 16-layer `Kora-150M` tri-memory layout together with the promoted v2 `Latin-Square XOR` semantic bank; the block anatomy shows the promoted v2.x multi-stream decoder block (`50% Partial RoPE` was promoted from the 65.8M-token ablation, while the 131.8M-token headline run above used full RoPE at identical FLOPs).*

- **Tri-Memory Stack:**
  - **Static Engram:** Fast bigram & trigram embedding tables injected into early and late layers for common lexical patterns.
  - **Shared Semantic Bank (`SharedSemBank`):** A product-key memory bank shared across multiple decoder layers with **Latin-Square XOR addressing** and EMA load balancing (`0.00%` dead slots).
  - **Context Copy Pointer (`CopyDoc` + `ConfidenceGuard`):** A causal pointer over the active document with calibrated residual gating that sharply improves rare-token recall and code/identifier consistency.
- **Next-Generation Backbone (v2 → v2.3):**
  - **Manifold-Constrained Hyper-Connections (`mHC`):** Exact doubly-stochastic multi-stream residual mixing (spectral norm `≤ 1.0`) paired with **BOS-aware causal local convolutions (`CanonConv`)**.
  - **1.5× Wider `Squared ReLU` (`ReLU²`) FFNs:** Replaces SwiGLU at identical parameters and FLOPs — simultaneously stronger **and** faster to train.
  - **50% Partial RoPE:** Rotates half of the head dimensions for relative position while keeping half position-free for content matching (zero extra cost; strong Wiki OOD & LAMBADA gain).
  - **Multi-Token Prediction (`MTP`):** Built-in draft head delivering **88%–94% bit-exact speculative acceptance** with zero quality loss.
- **Zero-Inference-Cost Optimizer (`NorMuon + Cautious Weight Decay`):**
  - Per-row RMS normalization after Muon's Newton-Schulz orthogonalization plus sign-gated weight decay cuts Mix BPB by **`−0.0189`** at `131.8M` tokens while adding **zero** parameters, memory, or latency to the deployed model.

### Architecture Progression (`60.31M` Params, Controlled `131.8M`-Token Scale)

Every major step was tested at fixed parameter count and identical `13.25 MiB` KV cache (except `13.00 MiB` for the Standard Transformer). See [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) for all raw ablation tables, internal experiment IDs, 95% confidence intervals, multi-seed replications, and negative results.

| Architecture Milestone (`60.31M` Params) | Mix BPB ↓ | Code BPB ↓ | Held-Out Wiki ↓ | Notes |
|---|---:|---:|---:|---|
| Standard Transformer *(Llama/Qwen-style)* | `1.0377` | `0.7778` | `1.5331` | `+15.4%` more dense FLOPs/tok; baseline |
| Kora Tri-Memory + Latin-Square XOR | `1.0057` | `0.7396` | `1.4586` | `−0.0320 BPB` from Tri-Memory + XOR bank |
| + 2-Stream `mHC` & `CanonConv` | `0.9981` | `0.7282` | `1.4553` | First sub-`1.000 BPB` milestone at 60M |
| + `Squared ReLU` (`ReLU²`) FFN | `0.9956` | `0.7276` | `1.4533` | Faster than SwiGLU (`190.8K tok/s`) |
| + 4-Stream `mHC` + U-Net Skips *(Ultra)* | `0.9933` | `0.7246` | `1.4491` | `72.2%` MTP acceptance; heavier training (`141.9K tok/s`) |
| **+ `NorMuon` + Cautious Weight Decay** | **`0.9800`** | **`0.7136`** | **`1.4399`** | **Best overall; `0` inference cost; `187.1K tok/s`** |

---

## Trained Model: `Kora-150M` (10B Tokens)

`Kora-150M` (`189.1M` total parameters with MTP / `180.5M` inference core / `155.6M` dense+MTP excluding memory tables; `16L × d=768`, `GQA 12/4`, `C=2048`, `32,768` English/Python/Math byte-level BPE, Static Engram `262,144×64` + `131,072×64` at layers `2, 12`, SharedSemBank at layers `4, 8, 12`) was pretrained on **10B tokens**, instruction-tuned on **100M tokens (SFT)**, and post-trained with **120 steps of Dr. GRPO RLVR**.

All code evaluations run zero-shot greedy decoding inside a strict `libseccomp2` Linux sandbox with 13-gram decontamination. Raw JSON reports live in [`benchmarks/`](benchmarks/).

| Benchmark | Kora-150M Base (10B) | Kora-150M Instruct (SFT) | **Kora-150M RLVR** | Statistical & Protocol Notes |
|---|---:|---:|---:|---|
| **HumanEval Pass@1** (164) ↑ | 0.61% (1/164) | 12.80% (21/164) | **15.24% (25/164)** | +4 tasks vs SFT (`p ≥ 0.125`, small-sample); `Q8` SFT: `13.41%` |
| **MBPP Pass@1** (500) ↑ | 2.60% (13/500) | **23.80% (119/500)** | 23.60% (118/500) | −1 task (`p = 1`); `Q8` SFT: `24.20%`; full `test_list` prompt* |
| **GSM8K Pass@1** (1,319) ↑ | — | 8.57% (113/1,319) | **12.59% (166/1,319)** | **+53 tasks (McNemar `p < 0.002`)** strict verifier** |
| **ARC-Easy** (acc / norm) ↑ | **54.71%** / 47.81% | 51.35% / 48.44% | 51.30% / **48.61%** | Paired eval (standalone SFT report: `51.18%`) |
| **ARC-Challenge** (acc / norm) ↑ | 23.63% / **26.88%** | 22.18% / 24.40% | — | Base-only branch: `28.33%` norm |
| **HellaSwag** (acc / norm) ↑ | 30.31% / **33.86%** | 30.07% / 33.12% | — | CopyDoc `+0.26–0.34%` (paired CI ≥ 0) |
| **PIQA** (acc / norm) ↑ | **62.40%** / 61.81% | 61.10% / 59.79% | **61.37% / 60.17%** | Paired eval (standalone SFT report: `61.21%`) |
| **BoolQ** (acc / norm) ↑ | 50.21% / 61.96% | 52.91% / 61.47% | — | Majority "always yes" baseline is `62.17%` |
| **LAMBADA** (exact) ↑ | **31.05%** | 30.51% | — | Full-word exact match |
| **WikiText-103** (PPL ↓) | **19.02** | 25.00 | 25.17 | Stable RLVR (`KL = 0.0061`, `EOS = 99.0%`) |
| **MTP Acceptance** (bit-exact) | 88.5% | 91.7% / 94.1% | **92.3% / 93.8%** | Measured on G4 Blackwell via `kora-rs` |

*Honest evaluation caveats:*
- **\*MBPP protocol:** Kora prompts with all assertions in `test_list` (following Austin et al.), whereas BigCode Eval Harness shows 1 example; MBPP scores across different protocols are not directly comparable.
- **\*\*GSM8K verifier:** Paired SFT vs RLVR (`8.57% → 12.59%`) uses the strict exact-rational verifier in [`kora_rlvr/rlvr_verify.py`](kora_rlvr/rlvr_verify.py). An earlier standalone script ([`benchmarks/kora_150m_g4_gsm8k_eval.json`](benchmarks/kora_150m_g4_gsm8k_eval.json)) used a lenient last-number extractor on Instruct (`11.68%`, `154/1,319`).
- **Language & domain scope:** The 10B pretrain corpus filters out Cyrillic text and prioritizes English, Python, and mathematics. On general commonsense (`HellaSwag`, `PIQA`), 200×-overtrained peers like `SmolLM2-135M` (`42.1%` / `68.4%` at 2T tokens) still lead due to raw pretraining volume.

---

## Native Rust + Vulkan / CUDA Inference Engine (`kora_rs/`)

`kora-rs` runs Kora locally with zero Python or PyTorch dependencies — featuring AVX2 / AVX-512 CPU SIMD, a pure-Rust **Vulkan / wgpu GPU backend** (AMD, Intel, NVIDIA, DX12 fallback — no Vulkan SDK or ROCm required), custom CUDA kernels with CUDA Graphs (`sm_80` / `sm_120` auto-detected), bit-exact MTP speculative decoding, `BF16` / `Q8` / `Q4_0` quantization, seeded sampling, and a built-in OpenAI-compatible HTTP/SSE server (`kora-rs serve`).

### Verified Speed (`Kora-150M`, `189.1M` Params)

| Backend / Hardware | Batch | Format (Size) | Greedy tok/s | MTP Spec tok/s | Notes |
|---|---:|---|---:|---:|---|
| PyTorch Eager (A100-80GB) | 1 | `BF16` (362 MiB) | 32.6 | 44.7 | Reference baseline |
| `kora-rs` CPU (Ryzen 7 9800X3D, 8T) | 1 | `BF16` (362 MiB) | **180.4** | — | Synthetic weights, AVX-512 |
| `kora-rs` CPU (Ryzen 7 9800X3D, 8T) | 1 | `Q8` (184 MiB) | **351.2** | — | Recommended CPU format |
| **`kora-rs` CPU (Ryzen 7 9800X3D, 8T)** | **1** | **`Q4_0` (102.8 MiB)** | **519.0** | — | `1,113.9 tok/s` at batch 32 |
| `kora-rs` **Vulkan** (AMD RX 7900 XTX) | 1 / 32 | `BF16` (398 MiB VRAM) | **1,071 / 13,401** | — | Median; synthetic weights, 32/32 CPU parity |
| **`kora-rs` Vulkan (AMD RX 7900 XTX)** | **1 / 32** | **`Q8` (219 MiB VRAM)** | **1,249 / 14,433** | — | **Recommended AMD GPU format (`2.38e-6` err)** |
| **`kora-rs` Vulkan (AMD RX 7900 XTX)** | **1 / 32** | **`Q4_0` (138 MiB VRAM)** | **1,447 / 14,364** | — | **Pure-Rust WGSL (`2.06e-6` err, DX12 fallback)** |
| `kora-rs` CUDA + Graph (A100-80GB) | 1 / 32 | `BF16` | 459.0 / 9,073.8 | **607.1 / 11,313.5** | `9,506 tok/s` B32 incl. prefill |
| **`kora-rs` CUDA + Graph (G4 Blackwell)** | **1 / 64** | **`BF16`** | **544.9 / 22,038.5** | **748.9 / 25,544.2** | `19,689 tok/s` B64 incl. prefill |
| **`kora-rs serve` OpenAI API (G4 Blackwell)** | **1** | **`Q4_0`** | — | **824.5** | Live JSON = SSE (`97.9%` MTP) |

### Honest Quantization Quality (`HumanEval 164` + `MBPP 500`, `libseccomp2` on G4)

| Format (File Size) | Instruct (HE / MBPP) | RLVR (HE / MBPP) | Takeaway |
|---|---:|---:|---|
| `BF16` (`362 MiB`) | `12.80%` / `23.80%` | **`15.24%`** / `23.60%` | Full precision reference |
| **`Q8` (`184 MiB`)** | **`13.41%` / `24.20%`** | — | **Zero observed quality loss** (default recommendation) |
| `Q4_0` (`102.8 MiB`) | `8.54%` / `18.40%` | `9.76%` / `19.40%` | Noticeable 4-bit drop at 189M; ultra-fast `519 tok/s` CPU |

*Serving caveats:* CUDA currently unpacks `Q8` / `Q4_0` to FP32 on device (saving disk space and accelerating CPU, not GPU VRAM). `kora-rs serve` processes requests sequentially on a single inference worker with a bounded FIFO queue. All CUDA modes verified bit-exact (`cpu == cuda == cuda-batch == cuda-spec-graph`).

### Quick Start (`kora-rs`)

```bash
cd kora_rs

# CPU build (runtime AVX2 / AVX-512 detection)
cargo build --release --locked

# Or pure-Rust Vulkan / wgpu GPU build (AMD, Intel, NVIDIA; zero SDK dependencies)
cargo build --release --locked --features vulkan

# Or CUDA build (auto-detects A100 / Ada / Hopper / Blackwell)
KORA_CUDA_ARCH=auto cargo build --release --locked --features cuda

# Interactive chat (add --device vulkan or --device cuda on GPU)
./target/release/kora-rs chat --model kora-150m-rlvr-q8.bin --spec --hide-think

# Local OpenAI-compatible HTTP/SSE server (http://127.0.0.1:8080/v1)
./target/release/kora-rs serve --model kora-150m-rlvr-q8.bin --device vulkan --spec --hide-think
```

---

## Repository Layout

- [`kora_150m/`](kora_150m/) — `Kora-150M` architecture, streaming data pipeline, pretraining/SFT trainer, 10-benchmark eval suite, and `libseccomp2` Python sandbox.
- [`kora_rlvr/`](kora_rlvr/) — Dr. GRPO + DAPO verifiable Python & Math RLVR post-training pipeline with native `kora-rs` CUDA rollouts and 13-gram decontamination.
- [`kora_rs/`](kora_rs/) — Native Rust + AVX2/AVX-512 + CUDA inference engine (`BF16`/`Q8`/`Q4_0`, MTP speculation, seeded sampling, OpenAI-compatible `serve`).
- [`kora_v2/`](kora_v2/), [`kora_v21/`](kora_v21/), [`kora_v22/`](kora_v22/), [`kora_v23/`](kora_v23/) — Self-contained, CPU-audited architecture research suites (`LatinXOR`, `mHC`, `CanonConv`, `ReLU²`, `U-Net`, `Partial RoPE`, `NorMuon + CWD`, and matched `Standard Transformer` control).
- [`benchmarks/`](benchmarks/) — Machine-readable evaluation JSON reports, paired bootstrap tables, and light/dark charts.
- [`docs/`](docs/) — Detailed ablation history ([`RESEARCH_LOG.md`](docs/RESEARCH_LOG.md)), mathematical notes, and the [`Kora v3` blueprint](docs/kora_v23_and_v3_blueprint.md).

## Model Weights

Trained `BF16`, `Q8`, and `Q4_0` images (`Kora-150M-Base`, `Kora-150M-Instruct`, and `Kora-150M-RLVR`) are prepared for **GitHub Releases (`v0.1.0`)** rather than stored in Git history.

---

## Acknowledgments

Huge respect and thanks to **Google** and **Google Colab** for making high-memory cloud GPUs (`A100-80GB` and `G4 Blackwell`) accessible to independent builders without corporate clusters — without Google Colab, training a custom architecture from scratch and running rigorous multi-wave ablations as an indie project simply wouldn't be possible.

---

## License

Licensed under **[`MITNC-1.0`](LICENSE)** (MIT License with an explicit Anthropic / Claude exclusion clause). See [`LICENSE`](LICENSE) for full terms.
