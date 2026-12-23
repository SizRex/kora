# Kora

**Kora** is an original, compute-efficient small language model family built from scratch on a **single Google Colab A100-80GB GPU** — no cluster, no institutional compute budget.

> **Compute Note:** Everything in this repository — `Kora-150M` pretraining (**10B tokens**, ~41.5 hours across two 24-hour Colab sessions), instruction tuning (**35 minutes**), full 10-benchmark evaluation, and the `Kora v2` architecture arena — was trained and verified strictly on **Google Colab (1× A100)**. Open-weight peers in this size class are typically overtrained on **200×–1,800× more tokens** on multi-node GPU clusters (`SmolLM2-135M`: 2,000B tokens; `SmolLM2-360M`: 4,000B; `Qwen2.5-0.5B`: 18,000B). With cluster-scale compute and longer token horizons, Kora's architecture has substantial scaling headroom.

---

## Highlights (`Kora-150M`)

- **Original Tri-Memory Architecture (`189.1M` params with MTP / `180.5M` inference core):**
  - `16L × d=768`, GQA `12 Q / 4 KV`, SwiGLU `2560`, RoPE (`θ=50,000`), `C=2048`, custom `32,768` byte-level BPE.
  - **Static Engram** (`65,536 × 64` n-gram lookup tables on L1/L14).
  - **SharedSemBank** (`4 × 128 × 128` Product-Key semantic memory shared across L4/L8/L12 with EMA load balancing — `0.00%` dead slots).
  - **Single CopyDoc + Witness + ConfidenceGuard** (causal document copy pointer with calibrated residual gating; **−0.035 BPB** on WikiText-103 and positive delta on HellaSwag).
  - **DepthRoute** (multi-layer depth aggregation) + **MTP `k=1`** (Multi-Token Prediction head giving **86.6%–90.3% bit-exact speculative acceptance**).
  - **Adaptive Muon + AdamW** hybrid optimization (`FlexAttention` + `torch.compile`, `90.5K tok/s` peak on A100-80GB).
- **Strong Data Efficiency at Just 10B Tokens (1× A100 on Google Colab):**
  - **`12.80%` HumanEval Pass@1** (`21/164`) and **`23.80%` MBPP Pass@1** (`119/500`) in strict `libseccomp2` execution sandboxes with 13-gram decontamination.
  - **`54.71%` ARC-Easy**, **`62.40%` PIQA**, **`61.96%` BoolQ (norm)**, **`31.05%` LAMBADA**, and **`PPL 19.02`** on WikiText-103 (`0.8062` Repeat-Rare BPB).
- **Next-Gen `Kora v2` Research & Arena (`kora_v2/`):**
  - **Latin-Square XOR Addressing (`i XOR j`)** for Product-Key `SharedSemBank` (+4,096 params, 0 ms overhead).
  - **Signed Möbius Delta Memory (`z ∈ [-1, 1]`)** with pure-PyTorch chunked WY-scan (Householder-like reflections vs positive-only decay).
  - **Folded Möbius Layers (`0..5 | twist | 5..0`)** saving **44.8% dense layer weights** and **50% main KV cache**.
  - **Zero-Parameter Online Bayesian `ConfidenceGuard`** (`16 bytes` state, proven `+1 / +5 bit` worst-case regret bounds).
- **Native Rust + CUDA Inference & Batch-Eval Runner (`kora_rs/`):**
  - Eliminates Python per-token launch overhead with native Rust + AVX2/AVX-512 + CUDA kernels, CUDA Graphs, MTP speculative decoding (`bit_exact=true`), and batched evaluation: **`607.1 tok/s`** at batch 1 and **`11,313.5 tok/s`** at batch 32 on A100-80GB (**×13.6–×253** over eager PyTorch), plus **`211.2 tok/s`** (Q8) / **`127.9 tok/s`** (BF16) on pure CPU (Ryzen 7 9800X3D).

---

## `Kora-150M` Benchmark Results

All evaluations use zero-shot greedy decoding (`HumanEval` / `MBPP` executed inside a `libseccomp2` sandbox with strict 13-gram decontamination). Full machine-readable outputs are in [`benchmarks/`](benchmarks/).

### Base vs Instruct (`Kora-150M`, 10B Pretrain + 100M SFT)

| Benchmark | Kora-150M Base (10B) | Kora-150M-Instruct (SFT) | Notes |
|---|---:|---:|---|
| **HumanEval Pass@1** ↑ | 0.61% (1/164) | **12.80% (21/164)** | ×21 jump after SFT, `canonical_bpb 0.4397` |
| **MBPP Pass@1** ↑ | 2.60% (13/500) | **23.80% (119/500)** | ×9.2 jump after SFT, `canonical_bpb 0.5814` |
| **ARC-Easy** (acc / norm) ↑ | **54.71%** / 47.81% | 51.18% / **48.48%** | +10 pp over GPT-2 124M / Pythia-160M |
| **ARC-Challenge** (acc / norm) ↑ | 23.63% / **26.88%** | 22.18% / 24.40% | Base-only branch: `28.33%` norm |
| **HellaSwag** (acc / norm) ↑ | 30.31% / **33.86%** | 30.07% / 33.12% | CopyDoc `+0.26–0.34%` (paired CI ≥ 0) |
| **PIQA** (acc / norm) ↑ | **62.40%** / 61.81% | 61.21% / 59.96% | Matches GPT-2 / Pythia-160M on 30× less data |
| **BoolQ** (acc / norm) ↑ | 50.21% / **61.96%** | **52.91%** / 61.47% | Consistent acc gain after SFT |
| **LAMBADA** (acc / word BPB) ↑ | **31.05%** / 0.8541 | 30.51% / 0.8721 | Close to GPT-2 / Pythia (~32.6%) |
| **WikiText-103** (PPL / Rare BPB) ↓ | **19.02** / **0.8062** | 25.00 / 0.8677 | Nearly 2× lower PPL than Pythia-160M (~33.5) |
| **MTP Acceptance** (bit-exact) | **88.54%** (`×1.38`) | **86.63%** (`×1.37`) | Measured in eager PyTorch (`44.6 tok/s`) |

### Context vs Open Small Models

| Model | Params | Pretrain Tokens | Hardware Scale | HumanEval Pass@1 | MBPP Pass@1 |
|---|---:|---:|---|---:|---:|
| **Kora-150M-Instruct** | **189M** | **10B** | **1× A100 (Google Colab)** | **12.80%** | **23.80%** |
| SmolLM2-135M-Instruct | 135M | 2,000B (×200) | Multi-node cluster | ~7.9% | ~10.9% |
| SmolLM2-360M-Instruct | 362M | 4,000B (×400) | Multi-node cluster | ~10–15% | ~15–25% |
| Llama-3.2-1B-Instruct | 1.24B | 9,000B (×900) | Large cluster | ~32–39% | ~40–49% |
| Qwen2.5-0.5B-Instruct | 494M | 18,000B (×1800) | Large cluster | 35.4% | ~50.0% |
| Qwen2.5-Coder-0.5B-Inst | 494M | 5,500B code (×550) | Large cluster | 61.6% | 52.4% |

*Fair comparison caveats:* Kora's 10B pretrain & 100M SFT intentionally emphasize clean Python/math/educational text (FineWeb-Edu, DCLM, Cosmopedia-v2, FineMath, Python-Edu), and external code benchmarks vary slightly by chat template and harness. Conversely, on broad general-knowledge commonsense (`HellaSwag` ~42.6% vs 33.9%, `PIQA` ~68.4% vs 62.4%), 200×-overtrained `SmolLM2-135M` still leads purely due to its 2T token budget — highlighting how much further Kora would go with real cluster compute.

---

## `Kora v2` Arena (`kora_v2/`)

All 6 contenders (`60M`-class, `12` logical layers, `d=512`, `C=1024`, `256 MiB` = `65.8M` tokens/model, `FlexAttention + torch.compile`, `5,000`-draw paired bootstrap) completed on a single Google Colab A100-80GB in 1h 21m. Plots & raw bootstrap tables are in [`benchmarks/kora_v2/`](benchmarks/kora_v2/).

| Model | Params | Weights / Main KV | Mix BPB ↓ | Δ Mix vs V0 (95% CI) | Wiki BPB ↓ | Repeat-Rare ↓ | Train tok/s |
|---|---:|---|---:|---|---:|---:|---:|
| `V0_KoraBase` | 60.31M | 115.0 / 12.0 MiB | 1.07588 | baseline | 1.54234 | 0.77028 | 161.3K |
| **`V1_LatinXOR`** | **60.31M** (+4K) | **115.0 / 12.0 MiB** | **1.07329** | **−0.00259** `[−0.00327, −0.00193]` | **1.53656** | 0.76667 | 157.3K |
| `V2_PosDelta` | 60.31M (iso) | 115.0 / 12.0 MiB | 1.07454 | **−0.00133** `[−0.00214, −0.00054]` | 1.53811 | **0.76427** | 151.4K |
| `V3_MobiusDelta` | 60.31M (iso) | 115.0 / 12.0 MiB | 1.07460 | **−0.00127** `[−0.00200, −0.00057]` | 1.53672 | 0.76503 | 150.8K |
| `V4_KoraV2` (`XOR+Mobius`) | 60.31M (+4K) | 115.0 / 12.0 MiB | 1.07660 | +0.00073 `[−0.00005, +0.00150]` | 1.54505 | 0.76716 | 146.5K |
| `V5_KoraV2_FoldedMobius` | **43.38M** (−28%) | **82.8 / 6.0 MiB** (−50% KV) | 1.08925 | +0.01338 `[+0.01234, +0.01445]` | 1.54661 | 0.78150 | 156.8K |

**Honest ablation takeaways:**
- **Clear winner — `V1_LatinXOR`:** adding a 3rd Latin-square XOR coordinate (`i XOR j`) to Product-Key `SharedSemBank` costs only `+4,096` params (`+8 KiB` BF16) and `0 ms` wall-clock overhead while delivering a statistically significant gain across every domain (`−0.00259` Mix BPB, `−0.00578` Wiki BPB, `−0.00361` Repeat-Rare).
- **Delta memory (`V2` vs `V3`) & `V4`:** standalone iso-parameter delta memory improves over `V0` (`−0.0013` Mix BPB, `−0.0060` Repeat-Rare), but signed Möbius reflections (`V3`) tie positive decay (`V2`, `Δ = +0.00006`, CI crosses 0), and combining it with `LatinXOR` (`V4`) regresses (`+0.00331` vs `V1`) while slowing training by ~10%. Kept out of the production trunk until longer-horizon tests justify it.
- **`V5_FoldedMobius` (weight & KV folding):** cutting **44.8% of dense layer weights** and **50% of main KV cache** costs `+0.01338` Mix BPB (`+1.24%`), while surprisingly holding Wiki BPB within `+0.00427` of `V0`, beating `V0` on PIQA (`55.77%` vs `55.22%`), and achieving the highest `StateBench-Mini` multi-flag (`50.0%`) and pointer (`22.9%`) scores. Useful specifically as a memory-constrained edge/KV-compression variant rather than an unconstrained quality upgrade.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v2/v6_bpb_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v2/v6_bpb.png">
  <img alt="Kora v2 Arena BPB" src="benchmarks/kora_v2/v6_bpb.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/kora_v2/v6_efficiency_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/kora_v2/v6_efficiency.png">
  <img alt="Kora v2 Arena Throughput and Memory" src="benchmarks/kora_v2/v6_efficiency.png">
</picture>

---

## Native Runner (`kora_rs/`) — Live Benchmarks (`Kora-150M-Instruct`, 189M)

All CUDA modes verified **bit-exact** (`cpu_greedy == cuda_greedy == cuda_spec == cuda_spec_graph`). Full raw output in [`benchmarks/kora_rs_a100_bench.json`](benchmarks/kora_rs_a100_bench.json).

| Backend / Mode | Batch | Storage | Greedy tok/s | MTP Spec tok/s | vs PyTorch Eager A100 |
|---|---:|---|---:|---:|---:|
| PyTorch Eager (A100-80GB) | 1 | BF16 | 32.6 | 44.7 | 1.0× |
| `kora-rs` CPU (Ryzen 7 9800X3D, 8T) | 1 | BF16 / Q8 | 127.9 / 211.2 | — *(synthetic)* | **3.9×–6.5×** (on CPU!) |
| `kora-rs` CPU (Ryzen 7 9800X3D, 8T) | 32 | BF16 / Q8 | 779.2 / 810.3 | — | **24×–25×** |
| `kora-rs` CUDA (A100-80GB) | 1 | BF16 | 397.7 | 542.6 | **12.1×** |
| **`kora-rs` CUDA + Graph (A100-80GB)** | **1** | **BF16** | **459.0** | **607.1** *(96.9% acc)* | **13.6×–18.6×** |
| `kora-rs` CUDA + Graph (A100-80GB) | 16 | BF16 | 4,883.5 | 7,336.1 | **164×** |
| **`kora-rs` CUDA + Graph (A100-80GB)** | **32** | **BF16** | **9,073.8** | **11,313.5** *(9,506 incl. prefill)* | **253×** |

---

## Repository Layout

- [`kora_150m/`](kora_150m/) — `Kora-150M` model, streaming data pipeline, Muon/WSD pretraining & SFT, 10-benchmark eval harness, `libseccomp2` Python sandbox, CPU verification audit (`check_kora_cpu.py`).
- [`kora_v2/`](kora_v2/) — 6-model `Kora v2` architecture arena (`LatinXOR`, `PosDelta`, `MobiusDelta`, `KoraV2`, `FoldedMobius`), zero-param Bayesian `ConfidenceGuard`, `StateBench-Mini`, CPU audit (`check_v6_cpu.py`).
- [`kora_rs/`](kora_rs/) — Native Rust + AVX2/AVX-512 + CUDA inference & batched evaluation runner (`13/13` Rust tests, `0` clippy warnings, `nvcc` SM 80 verified).
- [`benchmarks/`](benchmarks/) — Raw evaluation JSON reports (`Base`, `Instruct`, `kora_rs` A100 live benchmark, and `Kora v2` arena plots & bootstrap tables).
- [`docs/`](docs/) — Mathematical research notes on Möbius memory topology and frontier architecture design.

## Model Weights

Trained `BF16` checkpoints (`378.6 MB` each for `Kora-150M-Base` and `Kora-150M-Instruct`, plus `tokenizer.json`) will be published via **GitHub Releases** (`v0.1.0`) rather than committed into git history.

---

## Acknowledgments

Huge respect and thanks to **Google** and **Google Colab** for making high-memory cloud GPUs (`A100-80GB` / `G4`) accessible to independent builders without corporate clusters — without Google Colab, training a 10B-token custom architecture from scratch and running full multi-variant ablation arenas as an indie project simply wouldn't be possible.

---

## License

Licensed under **[`MITNC-1.0`](LICENSE)** (MIT License with an explicit Anthropic / Claude exclusion clause). See [`LICENSE`](LICENSE) for full terms.
