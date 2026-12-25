# kora-rs

Run `kora-150m-v1` locally through the Rust CLI or an OpenAI-compatible HTTP server. A single memory-mapped `KORA1` image bundles the weights, model configuration and byte-level BPE tokenizer. CPU, CUDA and native GPU inference run without Python or PyTorch.

For AMD, Intel, NVIDIA and Apple GPUs, see [Native GPU inference](README_VULKAN.md) for setup, RX 7900 XTX results and [the measured audit](audit_vulkan.json).

---

## Verified Performance (`Kora-150M`, 189,108,388 Parameters)

### Earlier live NVIDIA A100-80GB run (`Kora-150M-Instruct`, Real Trained Weights, BF16)

Compiled via `nvcc` (SM 80) in `18.3s`. The archived checks reported matching output IDs for the tested inputs (`cpu_greedy == cuda_greedy == cuda_spec == cuda_spec_graph`). See the [original benchmark report](../benchmarks/kora_rs_a100_bench.json).

| Mode (A100-80GB, `BF16`) | Batch | Greedy (tok/s) | MTP Spec (`96.9%` acc) | Speedup vs PyTorch Eager |
|---|---:|---:|---:|---:|
| PyTorch Eager Baseline | 1 | 32.6 | 44.7 | 1.0× |
| `kora-rs` CUDA | 1 | 397.7 | 542.6 | **12.1×** |
| **`kora-rs` CUDA + CUDA Graph** | **1** | **459.0** | **607.1** *(595.3 incl. prefill)* | **13.6× – 18.6×** |
| `kora-rs` CUDA + CUDA Graph | 16 | 4,883.5 | 7,336.1 *(6,528.5 incl. prefill)* | **164×** |
| **`kora-rs` CUDA + CUDA Graph** | **32** | **9,073.8** | **11,313.5** *(9,505.6 incl. prefill)* | **253×** |

### CPU on AMD Ryzen 7 9800X3D

The [Step 10 CPU report](../benchmarks/kora_rs_step10_cpu.json) used eight threads, AVX-512, Windows x86-64 and **synthetic** Kora-150M weights with 189,108,388 parameters. Rates are aggregate decode tokens per second over three measured runs after warmup. Each lane started with eight prompt tokens. Batch 1 generated 64 tokens per run. Batch 32 generated 384 per lane, for 36,864 output tokens per format across the three runs.

| Storage | KORA1 bytes | MiB | Greedy, batch 1 | MTP, batch 1 | Greedy, batch 32 | Mean time, batch 32 incl. prefill |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 379,289,408 | 361.72 | 180.44 | 136.09 | 867.99 | 14.35 s |
| Q8 | 192,788,736 | 183.86 | 351.19 | 228.18 | 946.58 | 13.17 s |
| **Q4_0** | **107,560,576** | **102.58** | **518.99** | **297.50** | **1,113.92** | **11.19 s** |

The synthetic draft head accepted no proposals in these speed runs. Greedy and speculative outputs matched on the tested sequences. The [Vulkan measurements](README_VULKAN.md#clean-uncontended-results-idle-rx-7900-xtx) on trained RLVR weights use distinct prefixes. For three B1 repetitions of 64 tokens, standard greedy/MTP medians are 2,410.9/3,557.5 Q8 and 3,659.0/4,318.9 Q4_0. Text-prompt pairs are 2,386.3/3,598.0 and 3,559.6/4,946.3 tok/s respectively. B32 used 384 tokens per lane. The benchmark's `bit_exact` flag compares speculative to ordinary decoding on its selected backend.

#### Numerical checks

For each format, PyTorch computed in FP32 on the weights independently decoded from the image. The verifier compared every vocabulary score at 20 prompt positions, then compared 32 greedy output IDs.

| Storage | Max absolute LM logit error | Max absolute mixed log-probability error | Matching IDs |
|---|---:|---:|---:|
| BF16 | 3.37e-6 | 3.81e-6 | 32/32 |
| Q8 | 3.11e-6 | 3.81e-6 | 32/32 |
| Q4_0 | 3.11e-6 | 2.86e-6 | 32/32 |

**Quantization changes the model.** Comparing Q4_0 directly with the original BF16 weights in PyTorch gave a maximum absolute LM logit difference of **1.19003** and a maximum mixed log-probability difference of **1.19490**. On this single synthetic prompt, the repeating sequence shifted at the first token and **0/32** positions matched BF16. Q8 gave 0.17980, 0.18596 and 32/32 respectively. This experiment measures numerical fidelity on synthetic data. Quality on trained weights needs a separate evaluation.

The release passed 27 CPU tests on Windows and Linux musl, 31 Windows `cuda-sim` tests, Clippy with warnings denied, and 444 batch plus 28 streaming AddressSanitizer checks. An isolated Linux QEMU TCG run matched Windows batch JSONL byte for byte for all three formats. CUDA 12.8 compiled and linked all 25 kernels for SM 80 and SM 120 with PTX. Step 10 used CPU simulation for CUDA execution. Separate [A100](../benchmarks/kora_rs_a100_bench.json), [G4](../benchmarks/kora_rs_g4_bench.json) and [RX tests](audit_vulkan_pass2_clean.json) cover live hardware.

---

## Building

Requires Rust `1.89+`. The Step 10 CPU builds used `rustc 1.98.1`. Dependencies are locked in [`Cargo.lock`](Cargo.lock).

Choose one build per executable. All three builds write the same output name. See [release provenance](README_VULKAN.md#release-provenance) and [third-party notices](THIRD_PARTY_NOTICES.md) before redistribution.

```bash
# CPU build with runtime SIMD detection and a scalar fallback
cargo build --release --locked
cargo test --release --locked
cargo test --release --locked --features cuda-sim
cargo clippy --release --locked --all-targets -- -D warnings
```

Optional native GPU build for `--device vulkan` or `--device gpu`

```bash
# Native WGSL compute with Vulkan, DX12 or Metal
cargo build --release --locked --features vulkan
cargo test --locked --features vulkan
```

Optional CUDA build for `--device cuda`

```bash
# A100, Ada, Hopper or Blackwell
KORA_CUDA_ARCH=auto cargo build --release --locked --features cuda
```

The CUDA build queries GPU compute capabilities with `nvidia-smi` and portable targets with `nvcc --list-gpu-code`. It selects the lowest detected GPU capability on mixed hosts, then the highest supported SM at or below it. A toolkit that predates the GPU emits forward-compatible PTX alongside the older cubin. With no GPU query it uses the highest listed portable architecture. Without either probe it defaults to SM 80. Override with `KORA_CUDA_ARCH=80`, `89`, `90` or `120` (or `--cuda-arch` in the cloud runner). Set an explicit target when reusing the Cargo build cache on a different GPU. CPU and cuda-sim builds never query a GPU.

Set `KORA_SCALAR=1` to use the scalar path or `KORA_DISABLE_AVX512=1` to test narrower SIMD. The `--threads N` option sets the Rayon pool size. The default is the number of available processors capped at eight.

---

## Exporting Weights (`KORA1` Format)

```bash
python -B export_kora_bin.py --weights model_bf16.pt --tokenizer tokenizer.json --out kora.bin
python -B export_kora_bin.py --weights model_bf16.pt --tokenizer tokenizer.json --out kora-q8.bin --q8
python -B export_kora_bin.py --weights model_bf16.pt --tokenizer tokenizer.json --out kora-q4.bin --q4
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

In `--q8` mode, every 2D weight matrix stores row-wise symmetric int8 (`[-127, 127]`, 64-byte padded) with FP32 per-row scales (`max(|row|) / 127`). Semantic reader biases (`b1, b2, ema1, ema2`) remain FP32.

In `--q4` mode, the catalog reports `mode: "q4_0"`. Every 2D matrix except the FP32 routing buffers uses `dtype: "q4_0"`. The version, prefix, hashes and BF16/Q8 layouts are unchanged. Other floating tensors use BF16, and the optional frequency vector uses int64.

Each row starts a fresh group of 32 columns. Zero-pad only the last partial group. For each group, take the signed value of greatest magnitude, preferring the negative value on ties. Store that value divided by `-8` as an IEEE FP16 scale. Round each weight divided by the stored scale to the nearest integer, breaking ties toward even. Clamp to `[-8, 7]`, then add 8. Zero scales encode an all-zero group.

For `G = rows * ceil(cols / 32)`, the data plane holds `16 * G` bytes. Within each block, byte `i` carries column `i` in the low nibble and column `i + 16` in the high nibble. The FP16 scale plane starts at the next 64-byte boundary and contains `G` little-endian scales in the same order. Total tensor bytes are `align64(16 * G) + 2 * G`. Reconstruction uses `(nibble - 8) * scale`.

CPU kernels unpack in registers and accumulate in FP32. Q4 uses AVX2/FMA with F16C, or AVX-512F/BW/DQ/VL, with scalar handling for tails and unsupported processors. CUDA expands each matrix to FP32 during upload. The wgpu backend keeps BF16, Q8 and Q4_0 matrices packed in GPU memory and unpacks values in shader registers.

---

## CLI Commands

The default device is CPU. In a GPU build, use `--device vulkan` to require Vulkan or `--device gpu` for hardware selection with DX12 and Metal fallback. `--device auto` tries the compiled GPU backends and falls back to CPU. `generate` is the single-prompt form of `chat` and requires `--prompt`.

### `serve` — local OpenAI-compatible API

```bash
kora-rs serve --model kora-q4.bin --threads 8 --spec --hide-think \
  --host 127.0.0.1 --port 8080 --model-name kora-150m --max-user-copy-run 24
```

The example shows the default address, model name and chat copy limit. Omit `--spec` for checkpoints without MTP. Use `--device cuda --cuda-graph` with a CUDA build. `--bayes-guard` requires CopyDoc and greedy decoding. A port of `0` selects a free port and prints its URL on stdout.

| Method | Path | Response |
|---|---|---|
| GET | `/health` | Readiness, model, device and storage |
| GET | `/v1/models` | OpenAI model list containing the loaded model |
| POST | `/v1/chat/completions` | Assistant message or streamed chat deltas |
| POST | `/v1/completions` | Text continuation or streamed text chunks |
| OPTIONS | Any path | CORS preflight |

```bash
curl -s http://127.0.0.1:8080/health

curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kora-150m","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"What is a prime number?"}],"max_tokens":64}'

curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kora-150m","messages":[{"role":"user","content":"Write a haiku."}],"temperature":0.8,"top_p":0.95,"seed":42,"stream":true,"stream_options":{"include_usage":true}}'

curl -N http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kora-150m","prompt":"def square(x):\n","max_tokens":32,"stop":["\n\n","\ndef "],"stream":true}'
```

For an OpenAI client, use `http://127.0.0.1:8080/v1` as the base URL. A local check with OpenAI Python 2.8.1 verified the model list and both completion endpoints. For each endpoint, the streamed and non-streamed responses matched in text, token counts and finish reason. Clients that require an API key can use a placeholder. The server has no authentication or TLS and allows cross-origin requests. Keep the listener on loopback or use a trusted gateway with access controls.

- Send a nonempty array of text messages with roles `system`, `user` and `assistant`. The tokenizer adds BOS, each role, its content and END, followed by ASSISTANT. Raw requests prepend only BOS to a single string prompt. Client text cannot contain reserved markers, including thought tags.
- The API returns one choice. `max_tokens` defaults to 160 and is capped at the remaining context. A prompt that fills the context returns HTTP 400. `temperature` defaults to 0, `top_p` to 1 and `seed` to 0. Positive temperatures use the same seeded sampler as `batch-gen`.
- `stop` accepts a string or up to four nonempty strings. A matched string is excluded, even across token boundaries. `--hide-think` suppresses tagged thought spans. The server preserves other whitespace and buffers incomplete UTF-8 characters.
- With `stream: true`, each committed text fragment is sent as an SSE `data: {...}` event followed by a blank line. The final choice has `finish_reason` set to `stop` or `length`, followed by `data: [DONE]`. Set `stream_options.include_usage` to true for a separate final usage event with empty choices. Otherwise the final choice event carries usage.
- `usage` counts the actual prompt and committed output IDs, including hidden text and the token that triggered a stop. Rejected drafts and any second token discarded after an earlier stop are excluded. `timings` includes `tok_s`, `prefill_ms`, `decode_ms` and `mtp_acceptance`. Streaming decode time includes writes to the client. Set `timings: false` to omit the metrics.

The HTTP/1.1 listener uses the Rust standard library, four socket readers and a mutex-protected FIFO with eight waiting slots. One inference thread reuses the loaded model and KV allocations, resetting all sequence state between requests. A full queue returns HTTP 503. Each connection handles one request. POST requires a decimal `Content-Length`. Headers are limited to 16 KiB, bodies to 1 MiB and request reads to 15 seconds. Chunked request bodies are unsupported.

### `chat`

```bash
kora-rs chat --model kora-q8.bin --hide-think --max-user-copy-run 24
kora-rs chat --model kora.bin --device cuda --cuda-graph --spec --prompt "Explain Euclid's algorithm." --stats
```

Use `/reset` to clear the conversation and `/quit` to exit. Chat supports `--system`, `--base` (raw completion without chat markers), `--spec` (bit-exact MTP `k=1` speculative decoding), `--bayes-guard` (16-byte online Bayesian CopyDoc guard), `--hide-think`, and `--max-user-copy-run N` (echo guard outside fenced code blocks).

### `batch-gen`

```bash
kora-rs batch-gen --model kora.bin --device cuda --cuda-graph --spec \
  --in prompts.jsonl --out answers.jsonl --batch 32 --max-tokens 384
```

Accepts JSONL rows with `"prompt"` (or pre-tokenized `"ids"`/`"prompt_ids"`), optional `"chat": true`, `"max_tokens"`, and `"stops"` (defaults to control IDs `0..5`). Matrices are batched jointly (`batch 1..64`) while KV, CopyDoc history, Witness alignments, and guards remain strictly isolated per sequence.

#### Seeded sampling

```bash
kora-rs batch-gen --model kora.bin --device cuda --cuda-graph --batch 32 \
  --in prompts.jsonl --out answers.jsonl --max-tokens 256 \
  --temperature 0.8 --top-p 0.95 --seed 42 --n-samples 8
```

Temperature defaults to zero and uses the original greedy path, including with `--spec`. Positive values rescale the final LM/CopyDoc mixture before nucleus truncation. Rows can override `seed`, `temperature` and `top_p`. The output is prompt-major with a zero-based `sample` for repeated rows and the effective `seed` for replay. Row seeds override line-number derivation. Set them explicitly for stability across input reorderings. The sampler uses one SplitMix64 draw per response position. A rejected draft consumes no draw. Bayesian adaptation is greedy-only.

CUDA runs weighted radix selection in the graph and keeps all vocabulary scores on device. Nucleus selection includes the crossing token, breaks equal weights by smaller token ID and samples the retained mass in ascending ID order. Weights below 2^-46 relative to the maximum round down to zero. CPU and cuda-sim use the same RNG and integer sums. Different floating-point reductions, semantic routing near ties, or draws near a CDF boundary can change a token across hardware. Live sampling throughput needs a separate benchmark.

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

The offline audit needs CPU PyTorch, NumPy, the tokenizer dependencies and the adjacent `kora_150m` and `kora_v2` Python sources. It creates synthetic checkpoints, validates tensor placement, scales and nibbles, and tests scalar, AVX2 and AVX-512 dispatch where supported. It checks MTP rollback, Bayesian and echo guards, seeded generation, the CUDA-source simulator and the loopback HTTP endpoints. The server tests compare JSON and SSE with `batch-gen`, exercise cancellation and concurrent requests, and check errors and context limits.

Set `CARGO_TARGET_DIR` to an external build directory to keep the checkout clean. The default report is `audit_step10.json` in the parent of that directory. Use `--report PATH` to override it, or `--quick` for the small suite. With a local CUDA toolkit the audit builds supported SM 80 and SM 120 targets without launching the CUDA binary. `--require-nvcc` makes compilation mandatory. A previously verified musl report can be attached with `--linux-report PATH` after the binary hash is checked.

### Cloud Evaluation Script (`run_kora_rs_colab.py`)

Runs inside a Linux `/content` CUDA environment (`--keep-forever` required), builds `kora-rs --features cuda`, asserts bit-exact CPU/CUDA/Graph/MTP parity before scoring, benchmarks batch 1 & 32, and scores full `HumanEval` (164) + `MBPP` (500) using [`../kora_150m/kora_sandbox.py`](../kora_150m/kora_sandbox.py).
