# Kora v2 Arena (`V0–V5`)

Self-contained 6-model architecture ablation harness (`60M`-class, `12` logical layers, `d=512`, `C=1024`, `BPE-16,384`) evaluating next-generation Kora hypotheses under controlled iso-parameter / iso-data protocols on a single Google Colab A100-80GB.

All final arena results (`256 MiB` = `65.8M` tokens/model, `5,000`-draw paired bootstrap, `StateBench-Mini`, and Bayesian `ConfidenceGuard` evaluations) are archived in [`../benchmarks/kora_v2/`](../benchmarks/kora_v2/).

---

## Contenders & Exact Cost Table

Shared backbone: `d=512`, 12 logical layers, GQA `8 Q / 4 KV` (`head_dim=64`), SwiGLU `1536`, RoPE `θ=50,000`, `C=1024`, Static Engram (`65,536 × 64` on L1/L10), SharedSemBank (`4 × 64 × 64 × 64` on L3/L6/L9), DepthRoute, Single CopyDoc + Witness + ConfidenceGuard, and MTP `k=1`.

| Variant | Parameters | Forward FLOPs / tok | With MTP | BF16 Weights (MiB) | Main KV (MiB) |
|---|---:|---:|---:|---:|---:|
| `V0_KoraBase` | 60,306,576 | 119,900,290 | 146,114,690 | 115.03 | 12.00 |
| `V1_LatinXOR` | 60,310,672 | 119,924,866 | 146,139,266 | 115.03 | 12.00 |
| `V2_PosDelta` | 60,306,576 | 120,010,626 | 146,225,026 | 115.03 | 12.00 |
| `V3_MobiusDelta` | 60,306,576 | 120,010,626 | 146,225,026 | 115.03 | 12.00 |
| `V4_KoraV2` | 60,310,672 | 120,035,202 | 146,249,602 | 115.03 | 12.00 |
| `V5_KoraV2_FoldedMobius` | **43,383,544** | 117,626,754 | 143,841,154 | **82.75** | **6.00** |

See [`costs.csv`](costs.csv) for exact breakdowns. `V5_KoraV2_FoldedMobius` saves **44.82%** of dense layer parameters (`20.84M` vs `37.77M`) and **50.0%** of main KV cache (`6 MiB` vs `12 MiB`; `45.28%` including CopyDoc and MTP caches).

---

## Mechanisms Under Test

1. **`V1_LatinXOR` (`v6_semantic.py`):** Adds a 3rd combinatorial Product-Key coordinate `c(i, j) = i XOR j` (`+4 × 64 × 16 = +4,096` params) using centered FP32 cosine corrections (`λ = 0.5`) on the top-`2K` additive candidates before final top-`K` (`K=4`) selection. Breaks the rank-1 additive Product-Key barrier with zero wall-clock overhead. Also supports `--sem-mode bilinear|top2k|base` controls.
2. **`V2_PosDelta` vs `V3_MobiusDelta` (`v6_delta.py`):** Iso-parameter recurrent matrix memory `S ∈ R^{B × 4 × 32 × 32}` (`16 KiB` FP32/doc) at L7, exactly compensated by shrinking L7 FFN (`1536 → 1360`, `270,336` params).
   - Recurrence: `B = α S_{t-1}`, `S_t = B + [(s - 1) B k_t + (1 - |z_t|) η_t v_t] k_t^T`, `o_t = g_t S_t q_t`.
   - `V2_PosDelta` restricts `s = |z_t| ∈ [0, 1]`; `V3_MobiusDelta` enables signed Householder-like reflections `s = z_t ∈ [-1, 1]`.
   - Implemented via a zero-loop pure-PyTorch chunked WY-scan (`chunk=64`, `torch.compile(fullgraph=True)` compatible, `4.17e-7` forward / `8.46e-6` backward parity vs serial recurrence).
3. **`V5_KoraV2_FoldedMobius` (`v6_models.py`):** Folds 12 logical layers into 6 physical blocks (`0 1 2 3 4 5 | twist + L6 delta | 5 4 3 2 1 0`) with an orthogonal half-swap involution at the seam, mirrored reverse-pass `Q` / `RMSNorm` / rank-16 adapters, and shared K/V storage pointers with the front pass.
4. **Online Bayesian `ConfidenceGuard` (`v6_bayes_guard.py`):** Zero-parameter, `16-byte` per-document online posterior across 4 `CopyDoc` confidence bins (`[0.05, 0.15, 0.35]`) with mathematical worst-case log-loss regret bounds (`≤ +1.0 bit` vs trained Guard, `≤ +5.0 bits` vs best of 16 static experts).
5. **`StateBench-Mini` (`v6_state_bench.py`):** Evaluates parity, multi-flag tracking, `S_3`, `S_5`, Python variable swaps, and identical-tail 1,024-token pointer chasing with causal state-matrix (`S`) swaps between paired documents.

---

## Reproduction

### Offline CPU Audit (12/12 Checks, 0 CU)

```bash
python -B -u check_v6_cpu.py
```

Verifies strict `0.0` causality/BOS leakage, WY-scan forward/backward parity, KV & MTP accept/rollback parity (`≤ 5.25e-6`), exact XOR top-`2K` candidate recall (`99.22%` global top-`K`), `0%` synthetic dead slots, Bayesian Guard (`≤ 1.97e-12` bit vs 16-expert brute force), `torch.compile` + `FlexAttention`, and 7 supervisor/retry fault scenarios.

### Running the GPU Arena

```bash
# Dry-run argument validation (offline)
python -B run_v6_kora_v2.py --models V0 V1 V2 V3 V4 V5 --mib 256 --batch 12 --compile --state-probe

# Cloud execution on an already provisioned GPU runtime
python -B -u run_v6_kora_v2.py --execute --keep-forever \
  --config $CONFIG --session $SESSION --tag arena_v6_256 \
  --models V0 V1 V2 V3 V4 V5 --mib 256 --batch 12 --seed 4829 --compile --state-probe
```
