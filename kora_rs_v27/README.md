# kora-rs-v27

A CPU-only Rust engine for Kora v2.7 sparse mixture-of-experts checkpoints. It includes a native ByteLevel BPE tokenizer, HTTP/1.1 and SSE transport, independent batched KV decoding and one-proposal KoraFlash verification. The executable needs no Python, BLAS, external C inference library or GPU runtime. Python and CPU PyTorch are used for conversion and verification.

| Model | Stored / active parameters | Layers | Q / KV heads | Routed layers | Active experts | BOS | Context |
|---|---:|---:|---:|---|---|---:|---:|
| Wave 11 trained pilot | 103,823,888 / 56,637,968 | 12 | 8 / 4 | 2–9 | 2 of 12 × 576 | 16384 | 1024 |
| Production topology | 510,419,501 / 160,064,045 | 14 | 12 / 4 | 2–13 | 2 of 24 × 864 | 0 | 4096 |

Counts follow the training convention of subtracting inactive experts only and exclude optional draft heads. All 510M performance measurements use deterministic synthetic weights. They do not measure language quality.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/diagrams/kora_rs_decoder_speculative_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../docs/diagrams/kora_rs_decoder_speculative_light.svg">
  <img alt="Native Rust CPU decoder kora-rs-v27 zero-allocation AVX-512 sparse MoE decode pipeline and KoraFlash lossless 2-slot masked verification with 4th temporary Canon lag slot rollback" src="../docs/diagrams/kora_rs_decoder_speculative_light.svg">
</picture>

## Quick start

Use a little-endian 64-bit machine and Rust 1.89 or later. The Windows build links the MSVC runtime statically. The audit remaps source paths before compiling the distributable binary. Commands below use the Windows executable. Omit the `.exe` extension on Linux.

```text
cargo build --release --locked
cargo test --locked
cargo clippy --all-targets --all-features -- -D warnings
cargo fmt -- --check

target/release/kora-rs-v27.exe generate --model artifacts/pilot-q8_0.kora2 --tokenizer artifacts/tokenizer.json --text "A small discovery" --tokens 64 --temperature 0.7 --top-p 0.9 --seed 42
target/release/kora-rs-v27.exe parity --model artifacts/pilot-q4_0.kora2 --ids 16384,33,317,322,16384,33 --mode decode --summary
target/release/kora-rs-v27.exe bench --model artifacts/pilot-q4_0.kora2 --threads 6 --batch 16 --prompt 64 --tokens 128 --warmup 16 --runs 3 --verify-batch
```

- `generate` accepts `--ids`, `--text` or `--messages @messages.json`. Text and chat require a matching `--tokenizer`. ID inputs are used verbatim. Temperature zero is greedy. Positive temperature and top-p operate on the final mixed distribution. `--runs N` times repeated full generations excluding model loading.
- `tokenize` accepts the same inputs and returns the model-ready IDs, including BOS for text. `--texts @strings.json` returns raw BPE IDs and decoded strings for a JSON array of strings.
- `parity` reports tied logits, final probabilities, top token, copy weight and NLL. Supply comma-separated token IDs, a JSON array or `@file.json`. With no `--targets`, the next input is the label. BOS and unavailable targets are skipped. `--mode prefill` scores every tiled row, `decode` steps through the KV cache and `last` scores only the final prompt position. `--dump FILE` writes consecutive little-endian FP32 vectors of vocabulary length in the order logits, probabilities, optional draft logits. `--digest` hashes this stream and its last row without writing a dump.
- `bench --batch N` supports 1–32 lanes. Each lane has its own document boundaries and history. Output includes aggregate and per-lane throughput, peak working set and per-subsystem timings. `--continuation @ids.json` forces the same input sequence across formats while still computing all logits, probabilities and argmax. `--verify-batch` compares the batch with independent B1 sessions outside the timing interval.
- `--simd auto` detects AVX-512F/BW, AVX2/FMA or scalar. Explicit choices are `avx512`, `avx2` and `scalar`. The count in `--threads` includes the caller.

## HTTP and SSE

```text
target/release/kora-rs-v27.exe serve --model artifacts/pilot-q8_0.kora2 --tokenizer artifacts/tokenizer.json --host 127.0.0.1 --port 8080 --threads 6 --model-id kora-v27
```

The server is unauthenticated and defaults to loopback. Keep it behind an authenticated reverse proxy if exposing it to a network. Port zero requests an ephemeral port. The first stdout line is a JSON readiness event. For supervised usage, add `--shutdown-stdin` and write `shutdown` followed by a newline to stdin. A bounded socket queue and four HTTP readers share one serialized model session. Each request resets all histories. One request is served per TCP connection.

| Endpoint | Behavior |
|---|---|
| `GET /health` | Readiness, model, context, CPU backend and speculative mode |
| `GET /v1/models` | OpenAI-style model list |
| `POST /v1/completions` | One text prompt or one integer token array |
| `POST /v1/chat/completions` | Optional system message followed by alternating user and assistant messages ending in a user turn |

```json
{"model":"kora-v27","messages":[{"role":"user","content":"Explain gravity in one sentence."}],"max_tokens":32,"temperature":0.73,"top_p":0.88,"seed":98274,"stream":true,"stream_options":{"include_usage":true}}
```

Both POST endpoints support JSON or streaming, one choice, up to four stop strings and `max_completion_tokens` as an alternative token limit. SSE buffers incomplete UTF-8 bytes and possible stop prefixes, emits an optional usage event and ends with `[DONE]`. Set `return_token_ids` to true for an optional ID trace in the final choice event. The API does not provide tool calling, logprobs, multiplexed prompts or chunked request bodies. Request bodies are limited to 1 MiB.

The pilot vocabulary has no atomic chat controls. It renders role names as text and appends the assistant label. Production uses the eight Kora control IDs and prevents role or boundary injection through message content. Both paths validate the tokenizer hash when present. The pilot is a pretrained language model, so chat formatting alone does not provide instruction tuning.

## Export and disk budget

Use Python 3.11 or later with NumPy and CPU-only PyTorch. The exporter accepts the original Wave 11 state dictionary, production exports and resume snapshots, plus Stage 2 exports and checksummed update snapshots. The standalone synthetic path needs no training source tree.

```text
python export_kora_v27.py --weights path/to/V27_J3_D1_D2_D3_D4.pt --tokenizer artifacts/tokenizer.json --mode Q8_0 --out artifacts/pilot-q8_0.kora2
python export_kora_v27.py --weights stage2/export.pt --mode FP32 --out flash.kora2
target/release/kora-rs-v27.exe generate --model flash.kora2 --ids 0,71,90,64,71,90 --tokens 64 --spec
```

Regenerate **all three synthetic production images** with one command.

```text
python export_kora_v27.py --synthetic-510m --seed 4829 --all-modes --out artifacts
```

Use `--mode BF16`, `FP32`, `Q8_0` or `Q4_0` for one image. `--engram BF16` and `--engram Q8_0` override storage of the two hash tables. Synthetic `--mtp` creates the original joint draft. Real checkpoints specify their own head layouts.

## Execution and interop

The trunk uses two-stream mHC2, three lagged normalized rows per CanonConv branch, split-half partial RoPE, QK RMS normalization, GQA value interpolation, output gates, normalized depth anchors and G3 backout. The pilot retains its folded post-norm gains in layer 10. N2 has three bigrams, three trigrams and two skip-bigrams. LatinXOR reranks eight additive candidates and reads four values. DualCopyDoc combines both Witness alignments with a detached confidence guard. BOS rewinds all live ranges.

B1 fuses the shared FFN and both selected experts into two parallel projections. Batched dispatch groups actual assignments by expert and shares completion barriers across groups. Route bias affects selection only. In B1, routed timing includes the shared projection in the fused layer. In batched execution the shared branch is timed with dense work.

The original joint MTP consumes the preceding hidden state and the known token. Stage 2 adds an independently bound `koraflash_masked_block_v1` head. The converter verifies target, sidecar and tokenizer digests and keeps both heads if both exist. `--mtp` exposes the available draft in parity mode. `--spec` requires the Stage 2 sidecar and works in generation and serving. It uses five pre-route anchors, at most 256 committed history rows and a two-position masked attention island. The target evaluates the pending and proposed rows together. An accepted proposal provides the next distribution immediately. A fourth temporary Canon slot protects the three old lags on a rejection. Witness and the history ring commit only verified rows. Sampling always uses the target draw for its output index, preserving seeded results.

## KORA2 v2

The 64-byte little-endian prefix `<8sIIQQ32s` holds `KORA2\0\0\0`, version 2, JSON length, aligned payload base, total file length and SHA-256 over all subsequent bytes. The UTF-8 header describes topology, RoPE, memory, routing, optional heads, token conventions and every tensor. Relative offsets and scale planes start on 64-byte boundaries. CRC32 covers each tensor including internal padding. The exporter checks its temporary image before atomic replacement. Keep mapped files immutable.

- Controls, norms, router weights, pointer parameters and selection biases remain FP32. BF16 values expand to FP32 for arithmetic. The tied embedding is stored once.
- Q8_0 uses signed int8 rows followed by aligned FP32 row scales. Q4_0 uses 32 values per signed FP16 scale. The first 16 values occupy the low nibbles and the next 16 the high nibbles. Subtract eight before scaling. Each expert output row has independent blocks.
- On AVX-512, eligible Q4 matrices are transposed in private copy-on-write pages into groups of 16 output channels after checksum verification. One vector of scales serves 16 rows. The packed file on disk does not change. AVX2 uses F16C when available and handles partial blocks. The fast paths preserve FP32 activations.

## Verified results

Run from the crate root with the v2.5–v2.7 training sources, production and post-training modules, validation cache and trained pilot in their sibling directories. The tests use CPU PyTorch, NumPy and Hugging Face's Python tokenizer as independent references. The Rust executable and server never invoke Python.

```text
python check_kora_rs_v27.py --phase2 --threads 6
```

The report is [audit_kora_rs_v27_phase2.json](audit_kora_rs_v27_phase2.json). Use `--resume-phase2` after an interrupted run with unchanged sources. The default Phase 2 audit deletes verified large images only after recording the complete results. `--keep-large` defers cleanup and `--cleanup-phase2` performs it later. The previous [Phase 1 report](audit_kora_rs_v27.json) is retained for comparison.

Release size 1,515,008 bytes. Rust tests 18/18, formatting and Clippy with warnings denied passed. The executable SHA-256 is `c3169d9d0ba21b94a7233bbe27ece38f5d4b37598dee7b013aa92769e6fbc61b`.

### Trained pilot parity

The Wave 11 snapshot is V27_J3_D1_D2_D3_D4 after 256 MiB. J3 and D1–D4 add no inference state. The independent same-weight PyTorch reference uses decoded storage with FP32 arithmetic and KV. Four document prefixes from English, code, Cosmopedia and WikiText supply 64 scored positions. NLL and perplexity use 256 targets per document, totaling 1,024 held-out tokens and 4,040 original bytes.

| Storage | Max logit error | Greedy positions | 64-step rollout vs full / cached PyTorch | NLL | Delta vs PyTorch FP32 | Delta vs Rust BF16 | Perplexity |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 8.58e-06 | 64/64 | 64 / 64 | 2.887874 | +0.000002 | +0.000095 | 17.9551 |
| BF16 | 9.54e-06 | 64/64 | 64 / 64 | 2.887780 | -0.000093 | +0.000000 | 17.9534 |
| Q8_0 | 1.14e-05 | 64/64 | 64 / 64 | 2.887368 | -0.000505 | -0.000412 | 17.9460 |
| Q4_0 | 1.05e-05 | 64/64 | 64 / 61 | 2.903072 | +0.015199 | +0.015292 | 18.2301 |

Independent document resets and incremental versus prefill differences were zero for all formats. Full 1,024-position pilot BF16 and 4,096-position production Q4_0 output streams matched bit for bit. Both implementations rejected live-context overflow and reset at the following BOS. Against the original unrounded FP32 checkpoint, the compressed formats changed the maximum logit by 0.05041 (BF16, 63/64 greedy), 0.15140 (Q8_0, 63/64 greedy), 1.87235 (Q4_0, 59/64 greedy).

The Q4_0 PyTorch full-prefix and cached greedy rollouts themselves disagree at steps 22, 41, 60. The audit includes both reference sequences.

### KoraFlash and server

The production writer and official Stage 2 CPU training entry point were exercised on the five-layer, 64-channel proxy. Its target was frozen for 32 optimizer steps. The test spans 299 positions, including repeated tokens, a history longer than 256 and multiple BOS boundaries. Target and draft logits are compared before sampling. The target probabilities include the full guarded DualCopyDoc mixture.

| Input | Max target logit error | Max draft logit error | Max probability error | KV difference | BOS leak |
|---|---:|---:|---:|---:|---:|
| production | 6.56e-07 | — | 5.59e-08 | 0 | 0 |
| stage2 | 6.56e-07 | 3.58e-07 | 5.59e-08 | 0 | 0 |
| snapshot | 6.56e-07 | 3.58e-07 | 5.59e-08 | 0 | 0 |

The sidecar was also exported in BF16, Q8_0 and Q4_0. Maximum compressed draft error was 2.98e-07. A modified sidecar was rejected. Each comparison below uses the median of nine warm native generations including prompt prefill. The speed ratio is speculative throughput divided by ordinary throughput. These measurements describe the tiny proxy only.

| Fixture | Matches | Accepted / proposed | Acceptance | Target calls | Greedy tok/s | Spec tok/s | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | 64/64 | 0 / 63 | 0.0% | 63 | 29179.8 | 18078.6 | 0.620× |
| repeated | 64/64 | 21 / 43 | 48.8% | 43 | 35772.2 | 26172.7 | 0.732× |
| ordinary | 64/64 | 0 / 63 | 0.0% | 63 | 29448.3 | 17675.7 | 0.600× |
| 128-step memorized phrase | 64/64 | 32 / 32 | 100.0% | 32 | 30980.7 | 31952.1 | 1.031× |

The deliberately memorized phrase is a favorable control. Held-out greedy agreement after 32 training updates was 3/25. At low acceptance the verification work can outweigh any saved target calls. Seeded sampling and an extended history crossing the 256-position ring also matched ordinary decoding 64/64.

Hugging Face 0.22.2 and native Rust agreed on token IDs and UTF-8 bytes for 510 strings. Both real pilot formats and the speculative fixture passed both POST endpoints in JSON and SSE modes with byte-identical CLI output and token IDs. Health, model discovery, fragmented requests, concurrent isolation, malformed inputs, terminal events, clean process exit and closed ports were checked.

### CPU throughput

AMD Ryzen 7 9800X3D, Windows, AVX-512, six Rust threads, two PyTorch reference threads. Each measured process warms up with a 64-token prompt and 16 output tokens. Rates are medians of three timed intervals with 128 decode steps per lane. Loading, checksum verification and the private Q4 transpose are outside the timed interval. Peak working set includes them. All 24 instrumented loops reported zero Rust heap allocations. All batched lanes matched independent B1 logits and probabilities exactly on the reset test.

| Model | Storage | Phase 1 B1 | Phase 2 B1 | Ratio | Fixed input B1 | B1 prefill | Peak MiB | Image bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 103M trained | BF16 | 1304.1 | 851.4 | 0.65× | 870.6 | 4937.8 | 211.92 | 208,478,592 |
| 103M trained | Q8_0 | 2318.4 | 1929.2 | 0.83× | 1879.8 | 5931.0 | 116.04 | 107,878,336 |
| 103M trained | Q4_0 | 1823.2 | 4248.1 | 2.33× | 4067.0 | 9042.5 | 69.95 | 65,578,368 |
| 510M synthetic | BF16 | 290.4 | 309.7 | 1.07× | 314.0 | 1790.1 | 990.61 | 1,022,585,472 |
| 510M synthetic | Q8_0 | 712.7 | 759.7 | 1.07× | 724.9 | 2249.4 | 515.05 | 523,942,656 |
| 510M synthetic | Q4_0 | 892.0 | 2024.3 | 2.27× | 1635.2 | 3907.8 | 303.68 | 313,139,584 |

| Model | Storage | Serial 8 | B8 | Serial 16 | B16 | Serial 32 | B32 |
|---|---|---:|---:|---:|---:|---:|---:|
| 103M trained | BF16 | 700.8 | 2488.0 | 796.4 | 2717.2 | 869.5 | 2945.5 |
| 103M trained | Q8_0 | 1935.3 | 3739.9 | 1908.6 | 3921.1 | 2017.7 | 4029.9 |
| 103M trained | Q4_0 | 1595.7 | 4703.9 | 1304.5 | 5482.4 | 1288.5 | 5378.4 |
| 510M synthetic | BF16 | 258.8 | 656.8 | 260.6 | 872.0 | 264.0 | 830.4 |
| 510M synthetic | Q8_0 | 458.2 | 855.2 | 469.3 | 1410.8 | 482.1 | 1565.4 |
| 510M synthetic | Q4_0 | 585.0 | 1732.6 | 671.9 | 1477.8 | 650.4 | 2075.4 |

All rates are aggregate tokens per second. Phase 1 did not support native batching. The serial columns sum the timed intervals of independent original B1 processes for the same prompts, excluding process startup. The first 8, 16 and 32 lanes are used for their respective rows. The new implementation has one KV cache per lane and runs grouped matrix projections. The audit includes raw times, trace hashes, memory, expert counts, per-lane rates and subsystem profiles.

The pilot prompt and fixed continuation come from the English validation stream. Synthetic input uses a deterministic ID sequence. The fixed continuation is important because a random target can repeat a single token in greedy mode.

Each Phase 2 launch used a low-load preflight on six separate cores. B1 uses the first complete triplet with every measured background CPU percentage at or below 25%. Median machine-wide background load was 10.4% for B1 and 24.8% for native batches. The machine was shared. Serial and native batch runs can experience different background activity. All attempts and timing boundaries are recorded in the JSON.

### Same-core B1 cross-check

The first table compares the original audit with the Phase 2 audit. Background load, cache residency and memory traffic changed between those runs. A second experiment alternated the original and updated executables on the same six logical processors for each pair. The table gives the median of the first three qualifying pairs, with background CPU at most 25% for each member. It does not replace the first table.

| Model | Storage | Original tok/s | Updated tok/s | Ratio | Matching output traces |
|---|---|---:|---:|---:|---|
| 103M trained | BF16 | 876.6 | 991.6 | 1.13× | Yes |
| 103M trained | Q8_0 | 1503.5 | 1858.4 | 1.24× | Yes |
| 103M trained | Q4_0 | 1561.3 | 3339.2 | 2.14× | Yes |

The original executable is retained in `target/phase1` for reproducibility. To replay the serial baseline, restore the benchmark images first, then run `python phase2_serial.py --binary target/phase1/kora-rs-v27.exe` before the main Phase 2 audit. For the paired check, run the main audit with `--keep-large`, then `python compare_b1_windows.py`, then `python check_kora_rs_v27.py --cleanup-phase2`. Original and supplemental results use distinct JSON sections.

The optional same-core experiment completed the pilot cases. It did not obtain three 510M pairs within the load limit, so the 510M comparison uses the independently qualified main runs. Rejected pair measurements are retained in the audit and have no effect on the table.

The five large reproducible images were removed after verification. The three synthetic images accounted for 1,859,667,712 bytes. The two compressed pilot images and matching tokenizer occupy 173,945,394 bytes in total.
