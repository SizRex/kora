# kora-rs

Native Rust + AVX2/AVX-512 + CUDA inference and batched evaluation engine for `kora-150m-v1`. A single self-contained `KORA1` binary image bundles weights, model config, and the byte-level BPE tokenizer — zero Python or PyTorch runtime dependencies for CPU or CUDA inference.

---

## Verified Performance (`Kora-150M`, 189,108,388 Parameters)

### Live NVIDIA A100-80GB (`Kora-150M-Instruct`, Real Trained Weights, BF16)

Compiled via `nvcc` (SM 80) in `18.3s`. **100% bit-exact parity** across all paths (`cpu_greedy == cuda_greedy == cuda_spec == cuda_spec_graph`). Full raw report: [`../benchmarks/kora_rs_a100_bench.json`](../benchmarks/kora_rs_a100_bench.json).

| Mode (A100-80GB, `BF16`) | Batch | Greedy (tok/s) | MTP Spec (`96.9%` acc) | Speedup vs PyTorch Eager |
|---|---:|---:|---:|---:|
| PyTorch Eager Baseline | 1 | 32.6 | 44.7 | 1.0× |
| `kora-rs` CUDA | 1 | 397.7 | 542.6 | **12.1×** |
| **`kora-rs` CUDA + CUDA Graph** | **1** | **459.0** | **607.1** *(595.3 incl. prefill)* | **13.6× – 18.6×** |
| `kora-rs` CUDA + CUDA Graph | 16 | 4,883.5 | 7,336.1 *(6,528.5 incl. prefill)* | **164×** |
| **`kora-rs` CUDA + CUDA Graph** | **32** | **9,073.8** | **11,313.5** *(9,505.6 incl. prefill)* | **253×** |

### Pure CPU (AMD Ryzen 7 9800X3D, 8 Threads, AVX-512, Synthetic 189M Weights)

| Storage | Greedy, Batch 1 | Greedy, Batch 32 | Batch 32×384 Wall Time |
|---|---:|---:|---:|
| BF16 | **127.9 tok/s** | **779.2 tok/s** | 15.97 s |
| **Q8** | **211.2 tok/s** | **810.3 tok/s** | 15.37 s |

- **PyTorch CPU parity:** `32/32` generated token IDs match PyTorch; max logit error `1.19e-6` (FP32) and `≤ 3.82e-6` (full-size 189M BF16 / dequantized Q8).
- **MTP rollback:** 21/21 alternating accept/reject (including rejected BOS) state checks are bit-identical to sequential Rust and `≤ 2.51e-6` vs PyTorch.
- **Online Bayesian `ConfidenceGuard`:** `≤ 2.28e-13` bits error in FP64 evaluation (`0` bits with 16-byte state) and `≤ 5.97e-8` max streaming FP32 gate diff.
- **Test coverage:** `13/13` Rust unit tests (`0` `clippy -D warnings`), Linux musl cross-verification in QEMU TCG (byte-identical JSONL vs Windows), 25 CUDA kernels + 6 ABI functions compiled via `nvcc` SM 80 + 444 AddressSanitizer CPU-sim checks.

---

## Building

Requires Rust `1.89+` (tested with `rustc 1.98.1` and `1.100.1`). Dependencies are locked in [`Cargo.lock`](Cargo.lock).

```bash
# CPU build (auto-detects AVX-512F/BW/DQ and AVX2/FMA at runtime; scalar fallback included)
cargo build --release --locked
cargo test --release --locked
cargo clippy --release --locked --all-targets -- -D warnings

# CUDA build (NVIDIA SM 80 / A100)
KORA_CUDA_ARCH=80 cargo build --release --locked --features cuda
```

Runtime environment flags: `KORA_SCALAR=1` or `KORA_DISABLE_AVX512=1` force lower SIMD paths for verification; `--threads N` sets the Rayon pool size (default `8`).

---

## Exporting Weights (`KORA1` Format)

```bash
python -B export_kora_bin.py --weights model_bf16.pt --tokenizer tokenizer.json --out kora.bin
python -B export_kora_bin.py --weights model_bf16.pt --tokenizer tokenizer.json --out kora-q8.bin --q8
```

### `KORA1` Binary Layout (Little-Endian, Memory-Mapped)

| Bytes | Field |
|---|---|
| `0..8` | Magic `KORA1\0\0\0` |
| `8..12` | `u32` format version (`1`) |
| `12..16` | `u32` UTF-8 JSON metadata length |
| `16..24` | `u64` total file size |
| `24..32` | `u64` raw `tokenizer.json` byte length |
| `32..64` | SHA-256 digest of all bytes from offset `64` to EOF |
| `64..` | 64-byte aligned JSON catalog, tokenizer bytes, and lexicographically ordered tensors |

In `--q8` mode, every 2D weight matrix stores row-wise symmetric int8 (`[-127, 127]`, 64-byte padded) with FP32 per-row scales (`max(|row|) / 127`); semantic reader biases (`b1, b2, ema1, ema2`) remain FP32.

---

## CLI Commands

### `chat`

```bash
kora-rs chat --model kora-q8.bin --hide-think --max-user-copy-run 24
kora-rs chat --model kora.bin --device cuda --cuda-graph --spec --prompt "Explain Euclid's algorithm." --stats
```

Interactive commands: `/reset`, `/quit`. Supports `--system`, `--base` (raw completion without chat markers), `--spec` (bit-exact MTP `k=1` speculative decoding), `--bayes-guard` (16-byte online Bayesian CopyDoc guard), `--hide-think`, and `--max-user-copy-run N` (echo guard outside fenced code blocks).

### `batch-gen`

```bash
kora-rs batch-gen --model kora.bin --device cuda --cuda-graph --spec \
  --in prompts.jsonl --out answers.jsonl --batch 32 --max-tokens 384
```

Accepts JSONL rows with `"prompt"` (or pre-tokenized `"ids"`/`"prompt_ids"`), optional `"chat": true`, `"max_tokens"`, and `"stops"` (defaults to control IDs `0..5`). Matrices are batched jointly (`batch 1..64`) while KV, CopyDoc history, Witness alignments, and guards remain strictly isolated per sequence.

### `bench`

```bash
kora-rs bench --model kora.bin --device cuda --cuda-graph --batch 32 --max-tokens 128 --repeat 3 --spec
```

Outputs structured JSON with steady-state decode `tok_s`, `including_prefill_tok_s`, MTP acceptance rate, and mandatory `bit_exact` verification against greedy decoding.

### `verify` & Offline CPU Audit

```bash
kora-rs verify --model kora.bin --ref ref.json
python -B check_kora_rs_cpu.py --threads 8 --tokens 64 --repeat 3
```

### Cloud Evaluation Script (`run_kora_rs_colab.py`)

Runs inside a Linux `/content` CUDA environment (`--keep-forever` required), builds `kora-rs --features cuda`, asserts bit-exact CPU/CUDA/Graph/MTP parity before scoring, benchmarks batch 1 & 32, and scores full `HumanEval` (164) + `MBPP` (500) using [`../kora_150m/kora_sandbox.py`](../kora_150m/kora_sandbox.py).
