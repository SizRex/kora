# Kora v4.0 | Hardware-aware design for Rust, Burn and CubeCL

**Architecture proposal 10 · Kora v3.1 and v4.0 · Design study, 27 December 2026**

## Abstract

A 443-channel projection wastes five columns in a 448-column tile. At Flagship scale, the planner charges 12,096 MiB for attention history and 2,141 MiB for selected expert weights in one 4K training microbatch. The two problems require different release decisions. **v3.1 can replace the execution schedule while keeping the checkpoint. v4.0 can change what the checkpoint represents.**

This paper derives a family with 25,425,611, 510,462,015 and 1,499,950,501 trainable parameters. Every learned matrix has two axes divisible by 64. The design keeps two live routes, exposes the cost of the new expert granularity, and budgets the entire backward pass. A bounded squared activation puts a finite ceiling on the down-projection input. A local orthogonal change of basis then gives a quantizer a second way to reduce error without changing the full-precision network function.

For 4,096 tokens on one RX 7900 XTX, the current Flagship planner charges **36.61 GiB**. The proposed Flagship allocation contract charges **17.16 GiB**, including a 4 GiB contingency. These figures compare two designs. Neither is a measured peak. The speed estimates below compare schedules on identical v4 weights. The quality objective of less than 0.005 extra bits per byte (BPB) remains an empirical question for each encoding.

**Evidence convention.** Source facts refer to the linked checkout. Counts and byte sums follow from the displayed shapes. Rates, occupancy choices, clipping thresholds and release gates are proposals. This study includes no compilation, execution, profiling, training or device measurements.

## 1. What the port actually spends

### 1.1 Resolve the source snapshots first

The [Vulkan audit](../../VULKAN_OPTIMIZATION_REPORT.md) identifies costly host sorts, serial indexed updates, dense masks, optimizer dispatch and an F16 cooperative-matrix reference of 45.38 TFLOP/s. The [multi-backend roadmap](../../MULTI_BACKEND_AND_CUBECL_ROADMAP.md) gives a useful extension boundary and an earlier allocation proposal. Both describe an older Arena with ten routed blocks and a capacity limit. The current [configuration](../../src/config.rs), [execution graph](../../src/model.rs), [routing code](../../src/moe.rs) and [planner](../../src/planner.rs) take precedence for the numbers here.

| Full preset | Width, layers, Q/KV heads | Routed sites, experts per site | Input/output rows | Stored | Active |
|---|---|---|---|---:|---:|
| Arena Base | 256, 12, 4/2 | 2-9, 12 x 288 | 16,385 / 16,384 | 25,427,085 | 13,630,605 |
| Arena `V_Stack` | 256, 12, 4/2 | 2-9, 12 x 288 | 16,385 / 16,384 | 25,427,085 | 13,630,605 |
| Flagship Base | 768, 14, 12/4 | 2-13, 24 x 864 | 32,768 / 32,768 | 510,419,501 | 160,064,045 |

All indices are zero-based. Active always subtracts **only** the unselected expert matrices. It includes whole lookup tables and the tied vocabulary. A token touches only a few table rows. Multiplying the active count by six therefore misprices both lookup work and the optimizer.

The [current stack](../../src/layers.rs) seeds two streams from the embedding and a signed 5% half-width roll. A block reads jointly normalized streams with mHC2, applies pre-norm and document-relative Canon4, runs gated grouped-query attention (GQA), and writes back. A second mHC2 read, post-norm and Canon4 feed both the fixed FFN and the experts. Their sum enters one stream write. Depth routing, static memory and semantic reads precede the block. The final stream blend subtracts three anchor contributions before RMS normalization, the tied head and DualCopyDoc.

Three audit findings have changed materially.

- `RoutedExperts::forward` now takes two distinct argmaxes, ranks with detached logits plus load bias, and dispatches **all** assignments. `SemanticReader` uses native index selection and re-gathers live scores. The earlier 32 host sorts and dropped excess routes cannot be charged to this source.
- GQA groups consecutive Q heads over a common KV head and chunks queries over prefixes. QK and PV use FP32. Device comparisons build masks from linear host data. Device pair arrays and their adjoints still exist.
- [CopyDoc and CE](../../src/copy.rs) now use uniform gradients over **legal ties**, FP32 tied logits and a vocabulary that can omit the input-only BOS. Keeping a single winning index or including BOS in the Arena softmax would silently change training.

### 1.2 Six reasons to co-design the shape and the schedule

| Friction | Derivation from the port | Architectural consequence |
|---|---|---|
| Odd pyramid | Base uses four dense widths of 576 and eight shared widths of 288. The stack uses `[576,443,224,224,224,224,256,384,416,416,608,608]`. Its sum falls from 4,608 to 4,603. | Five channels release `2 x 256 x 5 = 2,560` parameters. FoldedNorm fixes another `42+142+141+6+101 = 432` gains to one. The resulting 2,992 pay for V2 readers (2,331), V3 gates (518), V4 logits (42) and V5 verification (101). v4 buys these features directly. |
| Attention and CE tape | Burn 0.22.1 BalancedCheckpointing saves a QK backup and the input to exp per attention block. Every CE chunk also leaves an FP32 exp input. | Reducing a chunk changes scratch. Removing retained maps needs a new differentiation boundary. |
| Expert selection | `pack_rows` sorts stably by expert, pads to shape-derived tiles, and selects a bank for every tile owner. An owner may occur repeatedly. | Use descriptors into canonical banks. Keep the compact inverse permutation and avoid per-tile weight tensors. |
| Engram gradients | [SkipHashEngram](../../src/memory.rs) performs two embedding lookups, each with four salted IDs per token. The audited Cube `select_assign` path iterates indexed updates serially per non-indexed coordinate. | With 8 or 16 channels per salt, a table can expose only 8 or 16 independent channel accumulators scanning `4M` IDs. Parallelize over row segments and channels. Repeated keys require a reduction. |
| Squared activations | `Relu2Ffn` and the expert path allow reduced-precision up operands, then square and project down in FP32. `256^2 = 65,536` exceeds binary16's largest finite value, 65,504. | Clip **before** squaring and before any narrowing store of the up result. Preserve wide accumulation for dot products. |
| CPU quantization | The [Rust exporter](../../../kora_rs_v27/export_kora_v27.py) assigns one signed half scale to 32 weights. One extreme weight sets the step for its neighbors. An extreme hidden coordinate amplifies the corresponding weight error. | Address weight range and activation direction together. Check expert choice, four-key retrieval and copy mass as well as mean logit error. |

For a 16-wide tile the useful fraction at L1 is `443/448 = 98.884%`. A row of 443 binary16 values strides 886 bytes, shifting a vector load's alignment each row. Q4 likewise needs 14 blocks with five spare entries for a down row. Width 288 already tiles by 16 and 32, yet spans 4.5 groups of 64. Conversely, [NorMuon eligibility](../../src/optim_kora.rs) tests the **shorter** split dimension. A 443 by 256 matrix passes that test. There is no basis for attributing an optimizer fallback to L1 alone.

### 1.3 Reconstructing the Burn 0.22.1 budget

Let `M=BT` be tokens per microbatch, `A` accumulation, `C` requested CE chunk, `H` query heads, `L` layers, `V` output rows and `Q=BT^2`. Let `q=256` through 1,024 positions and 512 thereafter. For `T<=256` set `p(T)=T^2`. Otherwise set `u=q floor(T/q)` and

$$
p(T)=u(u+q)/2+(T-u)T.
$$

This counts rectangular query blocks against their prefixes, including the masked upper part of each diagonal block. It is larger than the mathematical causal triangle. At 1K and 4K the fractions are 5/8 and 9/16. The retained attention charge is `4 B H L p(T)` times two with Balanced and three without. The separate reusable planes cost `4Q(2H+1)`. CE costs `4(M+C)V`. CopyDoc contributes `8Q` for two scores, `80Q` for six masks and fourteen saved head intermediates, and `8T^2` for shared positional terms.

For expert count `E>8` and `M>256` write `ceil32(x)=32 ceil(x/32)`. With operand size `s` bytes, hidden width `d` and expert width `w` the planner charges, per routed layer,

```text
b = ceil32(2M/E)
z = ceil(2M/b) + E - 1
rows = z b
expert_bytes = rows [s d + 4(2w+d)] + z d w (s+4)
```

Small problems use `rows=ME, z=0`. At Arena `M=8192` this gives 23 tiles of 1,376 rows, 31,648 physical rows for 16,384 live assignments. At Flagship `M=4096` it gives 47 tiles of 352 rows, 16,544 for 8,192. The bank charge models selected compute operands across chunks. The planner is a conservative ledger, so those bytes need not all be live simultaneously.

The table evaluates `parameter_ledger`, `linear_activations` and `budget` with Kora optimizer, two-byte AMP operands, Balanced and 32,768 tokens per update. Arena uses `(B,A,T,C)=(8,4,1024,1024)`. Flagship uses `(1,8,4096,128)`. Values above the last two rows are MiB, rounded independently.

| Planner component | Arena Base | Arena stack | Flagship Base |
|---|---:|---:|---:|
| FP32 master | 96.997 | 96.997 | 1,947.096 |
| Compute copy | 48.498 | 48.498 | 973.548 |
| FP32 gradient plus incoming set when `A>1` | 193.993 | 193.993 | 3,894.192 |
| Optimizer state | 99.827 | 99.837 | 1,983.806 |
| Non-expert linear graph | 2,152.188 | 2,159.875 | 3,720.594 |
| Padded expert rows | 927.188 | 927.188 | 2,181.094 |
| Selected expert banks | 77.625 | 77.625 | 2,141.438 |
| Two retained attention maps | 1,920 | 1,920 | 12,096 |
| Attention backward and document bias | 288 | 288 | 1,600 |
| CopyDoc masks, intermediates and positions | 648 | 648 | 1,408 |
| CopyDoc score planes | 64 | 64 | 128 |
| CE graph and chunk | 576 | 576 | 528 |
| Reserve, `ceil(0.15 x subtotal)` bytes | 1,063.847 | 1,065.002 | 4,890.265 |
| **Total bytes** | **8,552,356,246** | **8,561,638,066** | **39,313,244,480** |
| **GiB with / without Balanced** | **7.965 / 9.043** | **7.974 / 9.052** | **36.613 / 43.405** |

A useful bound follows immediately. Removing all 12,096 MiB of Flagship attention history alone saves 13,910.4 MiB including the reserve. The remaining estimate is still **23.03 GiB**. Halving `C` to 64 saves just 8 MiB before reserve. A robust 24 GiB plan must address more than GQA.

## 2. Proposal A | A family built on 64-channel matrices

### 2.1 The alignment contract

All learned two-dimensional linear maps and lookup tables have `K mod 64 = N mod 64 = 0`. Each expert and semantic head indexes a separate matrix. Leading container axes count matrices. No trainable padding rows or frozen norm tails are needed. All true GEMMs, including transposed weight gradients, present physical `M,N,K` multiples of 64 to the matrix backend. These decisions make the claim precise.

1. Keep head width 64. Use Q and output `d x d`, combined KV `d x 2g` with `g=64Hkv`, router `d x E`, FFN `d x f_i` and `f_i x d`, expert `d x w_i` and `w_i x d`. Every router has 64 or 128 **live** outputs. The two selected rows are indices.
2. Keep the 16,384-row tied Arena matrix and a separate trainable BOS vector of length 256. Gather the vector on input ID 16,384 and never score it. Give it a vector optimizer state. Flagship and Scale use a single tied 32,768-row matrix with BOS zero. Invalid targets stay masked.
3. Express scalar controls as independent vector reductions. In particular use four length-`2d` vectors per mHC read, `H` length-`d` vectors for head gates, four length-`d` taps per Canon, and one length-`d` vector per scalar context gate. Split the copy gate into a hidden dot, a context dot, a peak coefficient and a bias. Preserve priors and scaling. These are native Burn elementwise reductions with vector parameters. Rebuilding a `d x 4` GEMM in a lowering pass would violate the contract. Their separate bandwidth and launch cost needs profiling.
4. Use a 64-wide interaction code in LatinXOR, concatenating the first 32 entries of each normalized 64-key sphere and normalizing again. Keep three full score grids, center the XOR term, form `8 x 8` additive candidates, rerank eight and read four. The candidate sets are index lists. Keep E2's stochastic projection count by computing its 16 directional dots as vector reductions, or store the 16 active columns in a zero-padded 64-column temporary and average just the original 16. Preserve the detached query input and replay the same basis.
5. Give each Engram salt 64 channels. Each of the two tables is `[4b,64]`, so `m=256` and concatenation yields 512. The 5/2/1 bigram, trigram and skip-two partition gives V3 bands of 320 and 192. Two independent 512-to-`d` projections receive the gated rows. Double each CopyDoc head from 32 to 64 and use three `d x 128` projections. V5 verification and attention scales now use `1/sqrt(64)`.
6. Let `pad64(x)=64 ceil(x/64)`. Pad physical training rows and sequence panels, mask virtual rows before ranking, normalization, loss and all state updates. For ragged expert segments synthesize zeros in the final 64-row panel without allocating a padded bank. For batch-one decode use a matrix-vector path over the same weights. A single genuine token cannot occupy 64 token lanes.

A 64 group contains four 16-wide matrix fragments, four AVX-512 FP32 vectors and two Q4_0 blocks. A 64 x 64 x 64 contraction contains 64 logical 16 x 16 x 16 products. Every static matrix axis aligns for this RDNA3 WMMA shape, equivalent CubeCL cooperative matrix (CMMA) tiling, AVX-512 and Q4_0. The backend still has to advertise and select a compatible instruction. **This is 100% divisibility, with no promise of 100% occupancy.** In particular, if `n_e` is the load of expert `e`, useful row utilization is

$$
\eta_{\rm rows}=\frac{2M}{64\sum_e\lceil n_e/64\rceil}.
$$

With 4,096 tokens, balanced load is 128 or 64 rows for 64 or 128 experts. Moving a single route between two experts in the latter case adds an entire panel and gives `128/129` utilization. A 128-row B200 specialization should pair full panels from the **same** expert and switch to 64 for the tail. Group boundaries must survive the optimization.

### 2.2 Width allocation and the cost of sparsity

The following sequences define the models completely at the level of [`KoraConfig`](../../src/config.rs). An entry `c x f` repeats the width `f` for `c` consecutive layers. The FFN is always evaluated. It acts as the shared branch wherever a route exists. Each routed tuple is `(first..last inclusive, E, w)`. Per-site expert shapes and the BOS vector require a versioned configuration.

| Quantity | Arena 25M | Flagship 510M-A160M | Scale 1.5B-A350M |
|---|---|---|---|
| `d, L, H, Hkv, g` | 256, 12, 4, 2, 128 | 768, 14, 12, 4, 256 | 1,024, 20, 16, 4, 256 |
| Context, RoPE base | 1,024, 50,000 | 4,096, 500,000 | 4,096, 500,000 |
| V1 widths, layer order | 576, 448, 512, 320, 320, 384, 512, 576, 640, 640, 768, 768 | 3,200, 3,072, 4 x 2,048, 4 x 2,560, 4 x 3,264 | 4,608, 4,224, 6 x 2,944, 6 x 3,520, 6 x 4,160 |
| Top-2 expert sites | (3..8, 64, 64) | (2..10, 64, 192), (11..13, 128, 320) | (2..4, 64, 448), (5..15, 64, 512), (16..19, 128, 256) |
| Engram `b=bi=tri` per salt | 3,072 | 65,536 | 131,072 |
| Static injection sites | 1, 10 | 1, 10 | 1, 15 |
| SemBank `a,n,k,v` | 2, 64, 64, 64 | 4, 128, 64, 128 | 4, 128, 64, 128 |
| Semantic readers | 3, 6, 9 | 3, 7, 10 | 4, 10, 16 |
| Hidden anchors, stride 3 | 0, 3, 6, 9 | 0, 3, 6, 9, 12 | 0, 3, 6, 9, 12, 15, 18 |

Keep the V4 non-self route before appending each hidden anchor, the first three value anchors, and DepthBackout on anchors 3, 6 and 9. Preserve partial RoPE, two streams, learned full-length pre/post gains, V2 stream matching, detached V3 scales, V5 verification, E2, HashGuard, E5 and four-bucket ZClip. Retain the source loss defaults `anchor=0.08` and `z_loss=0.0001` and dropout probabilities 0.15 for static lookup and 0.10 for the pointer. The proposed pointer optimizer operates on one 128-row block per projection. No per-head split is assumed.

**Why six routed Arena layers?** An aligned `64 x 64` bank at `d=256` adds `62 x 2 x 256 x 64 = 2,031,616` inactive weights per site. Six such sites cost 12,189,696 inactive parameters. Eight already cost 16,252,928. Under this constraint the design prioritizes the historical stored budget, within 1,474 weights, while conceding 394,690 active weights. A training comparison should report both tokens per active parameter and useful FLOPs. The stack cannot claim its predecessor's quality.

For Flagship the target inactive budget divided by `2 x 768 x 64` is 3,564. Taking 27 width units at 64 experts and 15 at 128 gives `62 x 27 + 126 x 15 = 3,564` exactly. The resulting active delta is only +42,514. Scale uses 109 and 16 units in the same equation. Moving width to the shared branch keeps the total budget while changing how much computation is conditional.

The second trade is Engram coverage. For `s` independent distinct n-grams hashed into `b` bins, the expected number of occupied bins divided by the request count is `b[1-(1-1/b)^s]/s` when counting one unique row per occupied bin. With `s=4096` that ratio falls from about 0.906 at 20,480 bins to 0.552 at 3,072. Real requests repeat, and salts disagree on collisions. Track occupancy per salt, rare-string loss and cross-band gradient concentration. A width-only control can keep the old hash moduli by packing eight 8-channel Arena subrows or four 16-channel Flagship subrows into one 64-channel physical row with part-select addressing. That variant separates collision loss from storage alignment and changes the gradient layout.

For initialization let `f_i` be the shared or dense width and `p_1,p_2` the two softmax probabilities. Under independent zero-mean down weights with comparable activation second moments, the conditional variance multiplier is `f_i + 4w_i(p_1^2+p_2^2)`, ranging from `f_i+2w_i` to `f_i+4w_i`. Start from the stack's `0.02/sqrt(2L)` down scale times the square root of the reference-to-new multiplier ratio using equal routes and matched activation second moments. Use reference widths 576/864 for Arena dense/routed, 3,168 for Flagship, and `4d` for Scale. Monitor router concentration before adjusting gain. A clip changes the second moment and must be included in any later calibration.

### 2.3 Exact census

Let `I=sum E_i`, `W=sum w_i`, `Z=sum E_i w_i` over routed layers only, `U=sum f_i` over all layers, `r` the number routed, `c=128` the combined pointer width, and `delta` one for the separate Arena BOS and zero otherwise. Let `t_i=min(3,ceil(i/3))` and `Y=sum t_i` over `1<=i<L` where `t_i>=2`. Width 64 is fixed for GQA heads, pointer heads and the semantic interaction. The following is the Full census with V2-V5 enabled, two static sites, three readers, no draft heads and no learned rotation left in the checkpoint.

```text
embedding   = (V + delta)d
attention   = L [2d(d+g) + 2d + 128 + dH]
mHC2        = 16Ld
Canon4      = 8Ld
FFN         = 2dU
routers     = dI
experts     = 2dZ
Engram      = 2bm
injections  = 2 [2d + 2m + 4 + 2md]
bank        = a [n^2 v + 2nk + 64n]
readers     = 3 [d + 2akd + a + avd + 2av + da + 2a + 2]
depth       = (L-1)(d+1+Hkv) + Hkv Y
final       = d + 4
pointer     = 3cd + 2c + 6 + 4 + (d+c+1) + 1 + 1 + 4d + 4 + 2 + 3 + 1
              + c + c/2 + 2 + 2 + 1
            = 389d + 604
P           = sum of all component rows
P_inactive  = 2d(Z-2W)
P_active    = P - P_inactive
```

| Component | Arena | Flagship | Scale |
|---|---:|---:|---:|
| `U, r, I, W, Z, Y` | 6,464 / 6 / 384 / 384 / 24,576 / 21 | 37,760 / 12 / 960 / 2,688 / 233,472 / 27 | 72,576 / 18 / 1,408 / 8,000 / 577,536 / 45 |
| Tied embedding and BOS | 4,194,560 | 25,165,824 | 33,554,432 |
| GQA, norms and gates | 2,379,264 | 22,172,416 | 52,800,000 |
| mHC2 | 49,152 | 172,032 | 327,680 |
| Canon4 | 24,576 | 86,016 | 163,840 |
| Dense and shared FFN | 3,309,568 | 57,999,360 | 148,635,648 |
| Routers | 98,304 | 737,280 | 1,441,792 |
| Expert banks | 12,582,912 | 358,612,992 | 1,182,793,728 |
| Engram tables | 1,572,864 | 33,554,432 | 67,108,864 |
| Injections and gates | 264,200 | 790,536 | 1,053,704 |
| SharedSemBank | 548,864 | 8,486,912 | 8,486,912 |
| Three readers | 298,008 | 2,373,930 | 3,164,202 |
| DepthRoute | 2,891 | 10,157 | 19,731 |
| Final norm and backout | 260 | 772 | 1,028 |
| DualCopyDoc, Witness, V5 and guard | 100,188 | 299,356 | 398,940 |
| **Stored** | **25,425,611** | **510,462,015** | **1,499,950,501** |
| Inactive | 12,189,696 | 350,355,456 | 1,150,025,728 |
| **Active** | **13,235,915** | **160,106,559** | **349,924,773** |

These counts describe the two-projection activation below. A gated three-projection alternative has a different ledger. Format metadata, routing state, EMA statistics and quantization scales are accounted for separately from trainable parameters.

## 3. Proposal B | Bound the square, then rotate the quantization basis

### 3.1 A local range proof

For a row vector `x`, begin with `u=x W_up`. The primary activation is clamped ReLU squared,

$$
a(u)=\min(\max(u,0),16)^2,\qquad
a'(u)=2u\,{\bf 1}_{0<u<16}.
$$

Choose zero subgradients at the two endpoints. For finite inputs, `0<=a<=256` and `abs(a')<=32`. Clamp in the up-product epilogue **before** storing the preactivation as half. Save the clamped value and a strict-interior bit or regenerate the derivative from the accumulator. A value just below 16 can round to 16. Using the stored value alone to infer the clipping mask would give the wrong derivative. The two-projection parameter counts remain unchanged.

A gated ablation, here defined explicitly as **SwiGLU-Squared**, is `min(abs(SiLU(u)),8)^2 x clamp(x W_gate,-4,4)`. Its magnitude is at most 256. Evaluate SiLU with a stable sigmoid and apply both bounds before the product. This variant loses the sign of the SiLU branch and keeps the sign of the value branch. It is an architectural experiment. With unchanged widths it adds `d(U+Z)` stored and `d(U+2W)` active weights, respectively 7,946,240 / 1,851,392 in Arena, 208,306,176 / 33,128,448 in Flagship and 665,714,688 / 90,701,824 in Scale. An equal-budget comparison must re-solve the width lattice near two thirds of the original widths.

[FP8 formats](https://arxiv.org/abs/2209.05433) and the [NVIDIA scaling guide](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html) distinguish E4M3 with finite limit 448 from E5M2 with limit 57,344. The following contract keeps the expensive up **and** down GEMMs on low-precision matrix instructions without a separate FP32 down GEMM.

| Boundary | RX 7900 XTX | B200 SM100 |
|---|---|---|
| Up operands | F16 with finite checks and loss scaling | BF16 reference, scaled E4M3 candidate |
| Accumulator and epilogue | FP32 accumulation, clamp before conversion, square in F16 | FP32 accumulation, clamp then encode squared result once |
| Down operands | F16 x F16 | Scaled E4M3 x E4M3 or BF16 x BF16 |
| Backward products | Scaled F16 inputs, FP32 reductions and master gradients | Scaled E5M2 or BF16 inputs, FP32 reductions and masters |
| Ranking, normalization, mixture and optimizer | FP32 | FP32, with strict replay kept separate |

For a finite nonzero block with maximum `b` and format limit `F`, a conservative encode multiplier is `s=2^floor(log2(0.875 F / b))`. Encode `s x`, decode by dividing by `s`, use `s=1` on zero blocks and reject invalid scales. For mixed scales along the reduction dimension, rescale each partial dot before summing it. Use only a block layout supported by the selected backend. Delayed estimates need an overflow counter and protection against a sudden high maximum. Never clamp NaNs into apparently valid training data.

There is a limit to the proof. A bounded activation does not bound an arbitrary down weight, residual or loss-scaled gradient. In the unrotated branch a sufficient real-arithmetic bound for channel `j` is `256 sum_i abs(W_down[i,j])`. For a finite half output one needs this below 65,504 with rounding margin, or an output scale or wide store. A routed sum can contribute twice the largest expert bound. Keep accumulation and residual addition wide, check finiteness before committing loads or optimizer state, and re-scale on failure. The claim covers **operand eligibility and the square**, never unconditional all-half training. RDNA3 receives no native FP8 assumption.

### 3.2 A rotation that respects Kora's nonlinearities

[QuaRot](https://arxiv.org/abs/2404.00456) provides the orthogonal change-of-basis motivation. [SpinQuant](https://arxiv.org/abs/2405.16406) shows why the choice of rotation merits calibration. For Kora, confine the online transform to the interval **after the nonlinearity and before the down projection**, independently for the shared branch and each selected expert.

Let `H64` be a Walsh-Hadamard matrix divided by eight. Use a block diagonal `R` whose blocks are `D H64 P` for sign diagonal `D` and permutation `P`. For row-oriented Burn weights,

$$
\tilde a=aR,\qquad \tilde W=R^\top W_{\rm down},\qquad
\tilde a\tilde W=aW_{\rm down}.
$$

The exporter stores the transpose in output-row order. For this convention export `W_down^T R`. A decoder must transform the input once and must never rotate a dequantized row again. Six butterfly stages take 384 additions/subtractions per 64 values, plus sign, order and normalization. A single spike of magnitude `z` spreads to magnitude `abs(z)/8`. Conversely, an aligned dense vector can concentrate into a spike. The rigorous bound is `||aR||_infinity <= ||a||_2 <= 2048` **per block**. The all-positive, unsigned Hadamard case can produce a large DC component. Choose signs on calibration data and compare with identity.

The unnormalized butterfly sum is bounded by 16,384, finite in F16. Divide by eight before normal storage. If exporting rotated values to E4M3, a further fixed factor of `1/8` bounds the encoded magnitude by 256. Undo that factor in the down-product scale, or use actual per-block maxima. This second scale is essential. The original 256 bound does not survive rotation. During ordinary pretraining omit the transform. Insert it in export calibration or quantization-aware fine-tuning, where the backward transform is `R^T`. Version every sign seed, permutation and normalization convention.

A practical SpinQuant-inspired search minimizes the following objective over a calibration set, with the original model frozen. Here `Q` decodes the candidate **stored** format, `Y` is the floating-point branch output and `p` is the final vocabulary distribution.

$$
\mathcal L(R)=
\sum_{\rm branches}\frac{\|Y-aR Q(R^\top W)\|_F^2}{\|Y\|_F^2+\epsilon}
+\lambda\,{\rm KL}(p_{\rm ref}\|p_{\rm quant})
+\mu\,\Pr[\text{top-2 or four-key set changes}].
$$

Use a shortlist of sign/permutation seeds for the discrete term. For a learned alternative optimize orthogonal 64-blocks with a skew-symmetric Cayley update on the smooth terms using simulated rounding, then select the nearest deployable butterfly candidate by actual reconstruction error. A dense learned rotation costs a dense online multiply unless absorbed by an adjacent linear map. Re-evaluate the constrained result. Random sign selection alone is a restricted baseline.

A useful identity for diagnosing failure is `E||aR DeltaW||^2 = tr(DeltaW^T R^T E[a^T a] R DeltaW)`. Pure orthogonal rotation conserves energy. It helps only when the quantizer changes its error in an advantageous direction. Keep the router input and IDs in the original basis. Moving a rotation across ReLU, channelwise RMS gains, Canon taps, V5 products, the hash lookup, or the two-stream seed generally breaks equivalence. If every router-logit perturbation is at most `epsilon`, a rank-2 to rank-3 margin greater than `2 epsilon` preserves the selected set. Apply the same reasoning at **every** semantic shortlist boundary. A safe final top-four margin cannot recover a discarded candidate.

### 3.3 AVX-512 deployment and a falsifiable BPB target

The [native CPU engine](../../../kora_rs_v27/README.md) keeps FP32 activations. It transposes eligible Q4 weights into groups of 16 output channels for AVX-512F/BW. Rotating activations in this engine helps through the **rotated weight quantization error**. It does not remove any pre-existing activation int8 rounding. Retain the current signed scale convention, using the signed extremum divided by -8, rounded to binary16 before code assignment. Low and high nibbles encode the first and second 16 values. Controls, pointer and routers stay FP32.

The current [format reader](../../../kora_rs_v27/src/format.rs) and [exporter](../../../kora_rs_v27/export_kora_v27.py) do not implement Q2_K or this topology. A new schema must record layer-specific widths, the BOS vector, 64-wide pointer heads and interaction code, salt layout, rotation IDs, quantizer and original row extent. Reject unsupported metadata. For [GGML-style Q2_K](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h), 256 weights need 64 code bytes, 16 scale/minimum bytes and two half scales, or 84 bytes. A 64-multiple **does not** ensure a full Q2_K superblock. Use a separately padded row stride and zero input tail, or label a Q4 tail as mixed precision. A 64-value row in a full Q2_K block would take 84 bytes versus 36 in Q4_0.

Consider a batch-one cold stream of the Q/K/V and attention output matrices, shared and selected FFNs, semantic query/output, static outputs and tied head. Denote its weight count by `Dq`. Assume one full read of a 16-bit GQA cache of `4LTg` bytes. The pointer cache, control vectors, table rows, metadata, decoding arithmetic and prefetch misses are extra. The table gives a **conditional bandwidth ceiling** at 80 GB/s for this stream, with no reuse across tokens. The existing engine can use a different KV dtype.

```text
Dq = 2Ld(d+g) + 2d(U+2W) + 4md + 3(2akd+avd) + Vd
Q4 bytes = 18 Dq / 32
gap(x) = 256 ceil(x/256) - x
Q2 bytes = 84 [Dq + d(sum_i gap(f_i) + 2 sum_r gap(w_i) + 3 gap(av))] / 256
bandwidth ceiling = 80,000,000,000 / (weight bytes + 4LTg)
```

| B1 decode at stated context | Q4 bytes | Q2 bytes with row tails | KV bytes | Q4 / Q2 tok/s ceiling | Online butterfly additions |
|---|---:|---:|---:|---:|---:|
| Arena 1K | 6,082,560 | 3,876,096 | 6,291,456 | 6,465 / 7,868 | 43,392 |
| Flagship 4K | 65,581,056 | 38,932,992 | 58,720,256 | 644 / 819 | 258,816 |
| Scale 4K | 152,764,416 | 90,058,752 | 83,886,080 | 338 / 460 | 531,456 |

The additions equal `6(U+2W)`. The CPU roof is the smaller of this byte ceiling and sustained unpack-plus-dot throughput divided by per-token work. Cache length matters. At Flagship 4K the ideal byte gain is only 1.27x even before Q2 unpacking. Apply Q2 first to large expert banks with adequate block utilization. Keep a second, explicitly mixed profile for sensitive projections and rare experts.

The [pilot audit](../../../kora_rs_v27/README.md#trained-pilot-parity) reports Q4_0 at +0.015199 nats/token relative to the original PyTorch FP32 checkpoint over 1,024 targets and 4,040 bytes. This implies **+0.005558 BPB** on that small pilot. The target would allow about +0.013673 nats/token on the same bytes. The pilot provides a scale check. Its result cannot predict v4 quality.

For each format separately, compare the **same v4 checkpoint** and byte stream under teacher forcing, document resets, full guarded copy probabilities, identical target validity and no sampling. Compute

$$
\Delta {\rm BPB}=\frac{\sum_t \log p_{\rm ref}(y_t)-\sum_t\log p_{\rm quant}(y_t)}
{\ln(2)\sum_{\rm docs}{\rm scored\ bytes}}.
$$

Freeze calibration documents before evaluation. Include English, educational prose, code, Wikipedia and a rare-string slice. Bootstrap paired documents within domains, recomputing the ratio of sums for each draw. Require the upper one-sided 95% bound on the prespecified mixture to fall below **+0.005 BPB**. Publish per-domain estimates, routing flips, copy mass drift, clipping frequency, effective bits per weight and B1/B16 timings. Compare floating-point rotation, Q4 without rotation, Q4 with rotation, full designated Q2 matrices and mixed Q2/Q4 separately. If only a mixed profile passes, report only that profile as passing. A second comparison against an unclipped model is needed to price the activation change itself.

## 4. Proposal C | Four CubeCL entry points for the training graph

### 4.1 Integration and physical tiles

Use exactly four custom `#[cube]` entry points. Give each a compile-time phase selecting the work below. The phases compile into distinct dispatch variants. A dispatch boundary is the global barrier for scans, the second Witness pass and adjoints. **Four source entry points require multiple launches.** Burn supplies ordinary projections, pointwise controls, optimizer products, reductions and allocation. This division avoids a fifth custom norm, router, sort or optimizer kernel.

The [manifest](../../Cargo.toml) currently lists Flex, Vulkan, fusion, autotune, autodiff and persistence. The [roadmap's extension design](../../MULTI_BACKEND_AND_CUBECL_ROADMAP.md#2-kernel-integration-in-this-release) targets Burn 0.22.1 and CubeCL 0.11.4. A future build must expose the extension and CubeCL facade explicitly and enable the desired runtime. Route through `#[backend_extension(Cube, Fusion, Autodiff)]` with fixed output metadata, an explicit inner CubeBackend operation, and a stateful backward node. Keep a Flex tensor oracle. Save discrete IDs as state and register all differentiable parents, including shared parameters. Pack differentiable side outputs or provide their joint vector-Jacobian product (VJP). Resolving a fused tensor on the host per layer defeats deferred execution.

Use 32-lane planes on the qualified paths. [AMD's WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) describes RDNA3's 16 x 16 x 16 fragments and wave32 operand replication. The [hardware table](https://rocm.docs.amd.com/en/docs-7.1.1/reference/gpu-arch-specs.html) lists 128 KiB LDS for the RDNA grouping. Budget **64 KiB per workgroup** at most and respect any smaller Vulkan limit. [NVIDIA's Blackwell guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) gives B200 SM100 a 228 KiB shared-memory carveout per SM and 227 KiB maximum per block. A large tile requires dynamic shared memory and opt-in above 48 KiB. SM120 has a different limit. A CUDA warp has 32 lanes. No claim is made that a particular CubeCL lowering emits the fastest native instruction.

**Per-workgroup storage contract.** Figures count bytes explicitly staged, excluding registers, driver reservations and compiler spills. Round allocations to the backend's required alignment. Use a bank-aware permutation inside each rectangular panel, with no extra pitch in these totals. Query rows, accumulators and row-local normalization stay in registers unless listed. Each phase reuses the same scratch after a uniform barrier.

| Entry and phase | RX wave32, 128 threads unless indicated | B200 warp32, 256 threads unless indicated |
|---|---|---|
| `FlashDocAttn` | 64 resident rows, 64 streamed rows, one stage. **25,600 B** | 128 resident rows, 64 streamed rows, two stages. **51,200 B** |
| `FusedGroupedMoE` products | `64 x 64 x 64`, one stage, 64 descriptors. **16,896 B** | `128 x 64 x 64`, two stages, 128 descriptors. **50,176 B** |
| `ParallelEngramGrad` radix pass | 256 records, four planes, radix 16. **4,416 B** | 512 records, eight planes, radix 16. **8,768 B** |
| `ParallelEngramGrad` segment pass | 128 positions, four planes, 64 channels. **1,536 B** | 256 positions, eight planes, 64 channels. **3,072 B** |
| `FusedCopyDocCE` Witness | 16 queries x 64 sources per head, two halo records. **42,240 B** | 32 queries x 128 sources per head, two halo records. **83,200 B** |
| `FusedCopyDocCE` CE reduction | 64 rows x 64 columns. **17,408 B** | 128 rows x 64 columns. **34,816 B** |

The byte formulas use `R` resident rows, `S` pipeline stages, `G` planes, `N` records or segment positions and `K` streamed sources.

```text
attention = S(2 x 64 x 64 x 2) + 2 x R x 16 x 4 + 4 x R x 4
MoE       = S(R x 64 + 64 x 64) x 2 + 8R
radix     = 2N x 8 + (G+1) x 16 x 4
segment   = 4N + G x 64 x 4
Witness   = (K+2) x (2 x 64 x 4 + 32 x 4)
CE        = R x 64 x 4 + 4 x R x 4
```

Attention has two 16-column FP32 strips for scores and derivatives. MoE reuses the same operand panels for up, down and transposed products. A Witness record carries either a lagged key and value or a query and context gradient, plus 32 words for IDs, counts, statistics and adjoints. The latter sets the maximum. A CUDA implementation lacking dynamic opt-in uses the RX-sized variants. On a 32 KiB Vulkan limit, reduce Witness to 32 sources (21,760 bytes). The 32-source step is a subpanel of a physical 64-source block. If the subgroup, dtype or cooperative shape is unsupported, select a compatible reduction or the reference path. Shared-memory fit alone cannot establish residency.

### 4.2 FlashDocAttn

**Inputs.** Relative-position pRoPE acts on the first and third head quarters after learned Q/K RMS normalization. The input V has already passed through multi-anchor value mixing. Let `start_i` be the start of the current document. Map query head `h` to KV head `floor(h/(H/Hkv))`. The closed interval `start_i <= j <= i` defines GQA eligibility, including the BOS diagonal. Copy rules are stricter.

**Forward.** The grid is `(ceil(T/R),B,H)`. Skip key panels wholly outside every row's interval. Stream K and V in 64-row panels. For each nonempty score strip `s=QK^T/8`, update the row maximum `m`, denominator `l` and numerator `o`.

```text
m' = max(m, max_legal(s))
a  = exp(m - m')                       # zero for the first live strip
w  = exp(s - m') on legal positions, zero elsewhere
l' = a l + sum(w)
o' = a o + w V
O  = o / l
LSE = m + log(l)
```

Empty strips leave state untouched. Fully padded rows emit zero. Save one FP32 LSE per head and token with the ungated output and references to Q/K/V. Return the value-anchor branch to its existing parent. Apply the per-head sigmoid gate before the output projection. The normalizer follows [FlashAttention](https://arxiv.org/abs/2205.14135). The grouped head mapping, anchor parent and mask are specific to Kora.

**Backward.** For upstream `dO`, recover `P=exp(s-LSE)` on legal positions and form `dS=P*(dO V^T-row_dot(dO,O))`. Query-owned blocks compute `dQ=dS K/8`. KV-owned blocks stream Q and dO and compute `dK=dS^T Q/8` and `dV=P^T dO` across all associated heads in a fixed order. No full score, probability, bias or gradient plane survives a tile. The two backward scans buy deterministic ownership at the price of extra products.

The proposed fast path uses half or BF16 panels and FP32 softmax state. The reference bias uses a finite negative sentinel. The tile predicate gives an exact exclusion, so the two formulations agree only where the masked exponentials underflow. Reject nonfinite or extreme scores explicitly. A strict v3.1 reference keeps FP32 contractions, potentially with narrower subpanels. Converting a probability operand or changing the reduction tree can alter outputs and routing. A v3 checkpoint warrants the same-precision comparison before accepting that change.

### 4.3 FusedGroupedMoE

**Queue construction.** Produce FP32 logits `z`. Each plane takes two argmaxes of `stopgrad(z)+bias`, excluding the first ID on the second pass and choosing the smaller ID on ties. For 128 experts each lane examines four candidates. Save `p=softmax(z_selected)`. Emit records in ordinal order `2m+k`, including real tokens whose target is ignored. Only the valid-target histogram updates the balancing state. Dummy matrix rows never enter either histogram.

Use a 128-token chunk histogram, an exclusive per-expert scan and a stable within-chunk rank. A chunk's `G x E` local counters occupy at most 4,096 bytes at eight planes and 128 experts. Prefix counts and the compact queue are device buffers. For 64-row panels the descriptor grid needs at most `ceil(2M/64)+E-1` entries per site. This follows by summing per-expert ceilings. The bound reserves only **descriptors**. Each descriptor points into the original GEMM operands. Skip unused descriptors uniformly. Store token, rank and inverse indices. Recover the expert by descriptor ownership.

**Products and combine.** Assign a workgroup to an expert, a live panel and a 64-wide output stripe. Load canonical bank addresses directly. Compute the clamped up result, record a compact preactivation per real route, and store the squared result in a layer-local temporary only if needed. The down phase reads this compact array or regenerates from saved preactivations. Write the two values `v_1,v_2` in ordinal order, then combine `y=2 sum_k p_k v_k`. The shared FFN is added separately. Expert widths can exceed a workgroup's local memory by an arbitrary factor. Tiling the reduction avoids both bank copies and redundant recomputation of the full up GEMM for every output stripe.

**Backward.** For upstream `g`, let `b_k=dot(g,v_k)`. The two contributions are `dv_k=2p_k g` and `dz_k=2p_k(b_k-sum_j p_j b_j)`. The latter reaches the two unbiased logits only. Differentiate both projections and the clamped square. Use an expert/output-stripe owner to traverse token panels for `dW` or merge bounded partials in increasing panel order. Recover `dx` by rank-order gathering plus the router and shared branches. Freeze the balancing bias during replay and commit it once after a successful update. No capacity clipping, no probability renormalization and no floating-point atomics are required.

### 4.4 ParallelEngramGrad

The forward lookup fetches eight salted rows once for both injection sites and applies the saved per-sequence keep mask. Its custom backward receives the sum of both upstream contributions. Detached table, stream and output scales remain detached. Pack `8M` records of two 32-bit words, a global row key and an ordinal. For salt `s` in `0..7` use `key=s b+hash_s` and `ordinal=8m+s`. This matches the physical two-table offset and excludes collisions between salts.

1. Stable radix partition by four key bits per pass. Use `ceil(log2(8b)/4)` passes, hence four, five and five for Arena, Flagship and Scale. Within each digit use plane-local counts, chunk prefixes and a stable scatter. For a table with exactly `2^20` rows the largest legal key has 20 bits. Two global record buffers cost `128M` bytes together.
2. Mark segment starts, scan flags and split long runs into at most `N` entries per partial with the segment sizes above. Each plane owns two FP32 channels per lane. Its positions advance by `G`. Reduce the `G` partial vectors in a fixed tree, then merge long-run partials in ascending order. Emit one 64-vector per touched row. Zero the complete destination or maintain an explicit touched-row protocol compatible with dense optimizer decay.
3. Reuse the same phases for repeated SemBank value rows with a disjoint key namespace and 64-channel stripes. Handle 128-channel values with two stripes. For `4aM` semantic requests, size temporary buffers by that request count and process one reader at a time. Sum contributions into the shared table in reader order.

The uniform-key case can spend more on sorting than on addition. At the opposite extreme a repeated hot row yields many independent partials. For `N_r` records and `p` digit passes, ping-pong traffic alone is at least `16pN_r` bytes ignoring histogram reads. One FP32 gradient vector adds 256 read bytes per request. At Flagship `M=4096`, the radix transfers alone are 2.5 MiB for Engram. A deterministic tree gives reproducible ordering within an implementation. Matching the old serial sum bitwise may require an ordered per-row reference reduction.

### 4.5 FusedCopyDocCE

One family owns two different grids. Pointer phases stream document-local source positions. CE phases stream vocabulary columns and share only token records with the pointer. Neither grid crosses positions with vocabulary columns in one tensor.

**Pointer forward.** Let `x_i,y_i` be input and target. A legal source `j` lies in the GQA interval, has a predecessor, has a non-BOS, nonmissing input, and belongs to a non-BOS query. The key is **lagged** by one. Define `same` when `x_i=prev_j` with a valid non-BOS predecessor, `two` when also `prev_i=prev2_j` with a valid second predecessor, and `Cij` for legal `same` with a valid second predecessor. For each of the two heads the base score is

$$
s_{ij}=\alpha Q_i K_{j-1}^{\top}+\beta_1{\bf1}_{same}
+\beta_2{\bf1}_{two}+r_i\log(1+i-j)+b_i{\bf1}_{i=j}.
$$

Use the source's learned scale clamps with head denominator eight. The first scan saves `L0_i=logsumexp_j s_ij` and legal count `n_i`. A second scan uses a one-position predecessor halo. Write `p0_ij=exp(s_ij-L0_i)` on eligible entries and zero otherwise.

```text
r_ij  = Cij n_(i-1) p0_(i-1,j-1)
u_ij  = Cij min(3, log1p(r_ij) - log(2))
z_ij  = s_ij + credit u_ij
p_ij  = softmax_legal(z_i)_j
R_i   = sum_j r_ij
lift  = clamp(log1p(R_i) - log1p(sum_j Cij), -3, 3)
ctx   = sum_j p_ij V_j
mass  = sum_j p_ij [x_j=y_i and y_i is not BOS]
peak  = clamp(max_legal(z_i), -10000, 10000)
sharp = log(max(max_legal(p_i), 1e-6))
```

The shifted row is the preceding **physical** row in the same sequence. Respect its saved count, and zero invalid predecessors and out-of-bounds halos. The shifted key is `K[j-2]`. Save both LSEs, lift sum, legal maxima and tie counts. Recount probability ties in a bounded rescan if rounding makes this necessary. Empty rows return zero statistics and disable copying. Leave V5 normalized query-context products, cross-head agreement, head mixing, learned trust, gate and per-token dropout connected in Burn.

**Pointer backward.** Let `a_j=dot(dctx,V_j)+dmass hit_j` and use `I_z,I_p` as the indicators of legal maximum ties divided by their respective counts. Apply clamp/floor derivatives to incoming scalar gradients. The derivative through the first alignment is indispensable.

```text
dz_j = p_j (a_j - sum_k p_k a_k) + dpeak I_zj + dsharp (I_pj - p_j)
dr_j = Cij [dz_j credit I_local/(1+r_ij) + dlift I_lift/(1+R_i)]
g0_(i-1,j-1) = n_(i-1) dr_j
D0_i = sum_j p0_ij g0_ij
ds_ij = dz_ij + p0_ij (g0_ij - D0_i)
```

Here `I_local` and `I_lift` are the active clamp derivatives. The first query-owned pass computes `D0` for the preceding row and `dcredit=sum dz u`. A second query pass reconstructs the successor contribution with a trailing halo and accumulates dQ and score-control gradients. A source-owned pass accumulates dK at `j-1` and dV at `j`. The last row has zero successor. Lift can send a gradient to `p0` even when credit is zero.

**CE and gate.** Use the exact output extent. For tied logits `l` let `L=logsumexp(l)`, `q=exp(l_y-L)`, `c` the mixed copy mass and `lambda=sigmoid(g)` with

```text
g = pre_gate + guard_weight stopgrad((clamp(max(l)-L,-12,0)+3)/3)
p = (1-lambda) q + lambda c
loss = -log(p) - anchor log(q) + z_loss L^2
```

Use stable log-sigmoids and logaddexp. For enabled copying with zero mass keep only the base log term including `log(1-lambda)` and suppress the mass derivative. Reproduce the positive-mass floor `1e-30` and its derivative. Disabled copying uses `p=q` and no gate derivative. Multiply by target validity and divide by `max(1,sum valid)`. For a positive, unclamped mass define posterior copy responsibility `rho=lambda c/p` and base posterior `1-rho`. Before normalization,

$$
\frac{\partial \ell}{\partial l_j}=(1-\rho+\mathrm{anchor})
(\mathrm{softmax}(l)_j-{\bf1}_{j=y})+
2\,\mathrm{z\_loss}\,L\,\mathrm{softmax}(l)_j,\quad
\frac{\partial \ell}{\partial g}=\lambda-\rho,\quad
\frac{\partial \ell}{\partial c}=-\rho/c.
$$

Compute the two posteriors from log terms when close to saturation. For disabled rows set both copy derivatives to zero. The guard feature has no logit gradient. Its scalar weight remains trainable. Use Burn GEMMs to produce bounded logits, dHidden and dEmbedding. The custom reduction/adjoint phases save row statistics and regenerate a chunk at a time, with two reusable FP32 `[C,V]` slots. Merge dEmbedding with the input-lookup gradient once. No attached graph of previous chunks may survive a VJP. The initial schedule keeps CE in FP32, with an optional low-precision product only after an output-range review.

## 5. From local tiles to a whole-update memory budget

### 5.1 Persistent state

Adapt [the optimizer split](../../src/optim_kora.rs) and [the planner ledger](../../src/planner.rs) to Proposal A. All eligible projection tiles pass the shorter-axis test. Let `N` be NorMuon matrix elements, `R` logical output rows after the optimizer's transposition, `S` Sinkhorn elements, and `D_A` AdamW elements. Give the separate BOS vector AdamW state and keep it outside vocabulary centering. The bank's learned values and keys remain in AdamW. Every expert owns its own momentum and row statistics.

```text
N   = 2Ld(d+g) + 2d(U+Z) + 4md + 3(2akd+avd) + 3 x 128d
R   = L(3d+2g) + U + Z + Id + 2d + 3(2ak+d) + 3 x 128
S   = Vd + 2bm
D_A = P-N-S
O   = 4(N+R+S+2D_A) bytes
G   = 1 if A=1, otherwise 2
fixed = (6+4G)P + O + 1 MiB
```

The six bytes per weight cover one FP32 master and at most one two-byte compute copy. `G` pays for a live gradient plus an old accumulator when needed. The 1 MiB is an allowance for counters, static load state, optimizer bookkeeping and basis seeds. Larger cached arrays belong in workspace. A second full transpose or a second set of cast weights violates this budget.

| Optimizer quantity | Arena | Flagship | Scale |
|---|---:|---:|---:|
| `N` | 18,907,136 | 442,073,088 | 1,388,445,696 |
| `R` | 144,064 | 1,053,696 | 2,170,624 |
| `S` | 5,767,168 | 58,720,256 | 100,663,296 |
| `D_A` | 751,307 | 9,668,671 | 10,841,509 |
| **`O` bytes** | **105,283,928** | **2,084,737,528** | **6,051,850,536** |

### 5.2 A bounded saved-state layout

This layout specifies allocated slots for a future implementation. It retains a broad linear tape for ordinary Burn operations. It assumes the custom adjoints in Section 4, explicit release of temporary expert arrays, and bounded recomputation of semantic and E2 work. Selecting Balanced alone does not provide these lifetimes.

Let `J=ceil(L/3)`. The following terms count bytes per physical token. In the proposed geometries the token counts already align.

```text
common = 4 [64 + 8 + 2m + 4d + Jd + 3g + 2(3d+2m+4) + 1024]
reader = 4 x 3 [4d + 8 + a(6k + 2v + 3n + 4(3+v) + 4)]
core   = 4 [L(12d+3g+12+3H) + 2U] + 6dL
route  = 4(I+8r) + 8rd + 4W
b_tok  = common + reader + core + route
budget = fixed + M b_tok + 8CV + workspace
```

- **Common.** Reserve 64 words for layout, masks and rotary data, eight hash IDs, two memory bands, terminal streams and hidden rows, hidden and value anchors, two injection records and a 1,024-word pointer/loss record. Three 128-word projected pointer rows, 256 normalized Q/K words and 136 head output words leave 248 words for statistics, masks and controls.
- **Reader.** Store streams, normalized and auxiliary queries, reads, three score grids, the four selected value records per head, gates and small statistics. E2 uses the same fixed random basis on replay. Its trigonometric phase tensor is chunk-local. A detached replay graph that accidentally loses the reader-query gradient is invalid.
- **Core.** Reserve the planner's two-stream linear slots, increasing the per-head count to include LSE. There are two FP32 FFN-width slots and three two-byte projection inputs per layer. Use views or reconstruct transformed operands from saved rows. A separate per-layer copy of every low-precision transpose would require another term.
- **Route.** Save FP32 logits, eight words per site for IDs, probabilities and positions, two FP32 expert outputs and two half preactivations. Encode saturation in the sign bit of the nonnegative saved half value or charge a separate mask. Use the sign only as tagged storage and restore the magnitude before arithmetic. Rebuild the stable queue for backward. The compact squared temporary belongs to the current layer's workspace.

| Bytes per token | Arena | Flagship | Scale |
|---|---:|---:|---:|
| Common | 26,432 | 59,712 | 83,264 |
| Readers | 35,808 | 111,456 | 123,744 |
| Core | 237,184 | 928,384 | 1,752,768 |
| Routed | 15,552 | 88,704 | 185,664 |
| **Total** | **314,976** | **1,188,256** | **2,145,440** |

Use a 4 GiB RX contingency comprising 2 GiB reused backward/optimizer scratch, 1 GiB allocator slack and 1 GiB runtime and tuning. The B200 assumption is 16 GiB split 8/4/4. These replace the old 15% reserve. Actual allocator demand can exceed either allowance. Limit polar batches by bytes, reuse the three matrix work buffers across iterations and release a microbatch graph before the next forward. A single `128 x 768 x 320` FP32 up bank is 120 MiB. A separate copy of that entire bank per split would consume the RX allowance quickly.

| Device, model | `B,A,T,C` | Fixed bytes | Saved bytes | CE MiB | Workspace GiB | **Target peak GiB** |
|---|---|---:|---:|---:|---:|---:|
| RX Arena | 8, 4, 1024, 512 | 462,291,058 | 2,580,283,392 | 64 | 4 | **6.90** |
| RX Flagship | 1, 8, 4096, 128 | 9,232,254,314 | 4,867,096,576 | 32 | 4 | **17.16** |
| B200 Arena | 32, 1, 1024, 512 | 360,588,614 | 10,321,133,568 | 64 | 16 | **26.01** |
| B200 Flagship | 8, 1, 4096, 512 | 7,190,406,254 | 38,936,772,608 | 128 | 16 | **59.08** |
| B200 Scale | 8, 1, 4096, 512 | 21,052,404,122 | 70,301,777,920 | 128 | 16 | **101.21** |
| B200 Scale, reduced microbatch | 4, 2, 4096, 512 | 27,052,206,126 | 35,150,888,960 | 128 | 16 | **74.06** |

The RX Flagship sum is **18,427,872,618 bytes**, leaving 1,572,127,382 bytes below the roadmap's decimal 20 GB planning limit. Half the CE chunk buys only 16 MiB here. Before claiming a fit, track live allocations during the first lazy optimizer-state creation, late accumulation, active E2, a snapshot and the warm steady update. Scale's fixed state with accumulation alone exceeds 24 GiB. Keep Scale on a larger device or redesign its state placement.

## 6. A roofline with explicit counterfactuals

### 6.1 Work per token

Use two FLOPs per multiply-add. The reference schedule applies the **current materialization strategy to the new v4 shapes**, including physical `pack_rows`, FP32 down products, FP32 attention and FP32 CE. The proposed schedule uses compact expert dispatch, half/BF16 attention panels and low-precision FFN products with FP32 accumulators. It initially retains FP32 CE. Both use the same optimizer and 32,768 tokens per update. A reference schedule can be too large for a device. In that case the ratio is a computational comparison only.

Set `Jc=(T+1)/2` for one uninterrupted document, `Jb=p(T)/T` and `D=Dq+dI+LdH+3 x 128d`. For each routed layer, let `rows_i` and `z_i` be the physical row and tile counts from Section 1 evaluated with its new `E_i`. Define the excess projection coefficients `X` and excess traffic proxy `E_b`.

```text
X   = sum_r (rows_i/M - 2) 2d w_i
E_b = sum_r [(rows_i/M - 2)(6d+8w_i) + 6 z_i d w_i/M]

F_ref = 6(D+X) + 12Ld Jb
F_new = 6D + 2Vd + 18Ld Jc
F_ctl = 6 [LdH + dI + 3(2akd+avd) + 4md]
F32_ref = F_ctl + 12Ld Jb + 6 [Vd + dU + 2dW + X/2]
F32_new = F_ctl + 8Vd
```

The 18 FLOPs per pair-channel cover four forward FLOPs, six for query backward and eight for KV backward. A conventional materialized adjoint uses 12. Regenerating logits adds `2Vd`. This is why a substantial memory saving can be accompanied by **more** matrix work. The model prices ideal active expert rows in the new schedule. Replace `2M` by `64 sum_e ceil(n_e/64)` in a physical-work sensitivity study. Tiled causal edges also add work beyond the ideal triangle.

NorMuon uses five polar iterations. For each independent matrix with short dimension `s` and long dimension `l`, count `5(4s^2 l + 2s^3)` FLOPs for Gram, correction and square products. Sum over `LH` Q blocks `64 x d`, `2L` K/V blocks `g x d`, `L` attention outputs, two matrices per `f_i`, `2E_i` matrices per `w_i`, two `2m x d` injections, `6a` semantic query blocks `k x d`, three `av x d` outputs and three `128 x d` pointer projections. Denote the sum by `F_pol`.

| Matrix model | Arena 1K | Flagship 4K | Scale 4K |
|---|---:|---:|---:|
| `D` | 11,022,336 | 117,749,760 | 273,743,872 |
| `X` | 387,072 | 8,151,552 | 32,288,768 |
| Reference FLOP/token | 92,049,408 | 1,052,679,168 | 2,402,426,880 |
| Proposed FLOP/token | 102,861,824 | 1,153,288,704 | 2,464,731,136 |
| `F_pol` FLOP/update | 51,369,738,240 | 3,474,540,462,080 | 17,161,372,303,360 |

The older Flagship's polar estimate was 9.415 TFLOP per update. The new Flagship's 3.475 TFLOP follows from changing the short axis of hundreds of expert matrices. Total weights barely move. The optimizer's row statistics nearly double, and too many small products can still erase the arithmetic saving. Group equal shapes while keeping each matrix's original Frobenius normalization.

### 6.2 What an aligned tile buys

For a single two-byte GEMM tile with FP32 accumulators held in registers, operand-only intensity is `2MNK / [2K(M+N)] = MN/(M+N)` FLOP/byte. The 64 x 64 MoE tile therefore has 32 FLOP/byte, the 128 x 64 tile 42.67. Both numbers exclude output writes and any operand reuse beyond one tile. For attention, a 64-wide QK plus PV scan costs 256 FLOPs per query-source pair. Each 16-bit KV record costs 256 bytes shared over the resident queries. Ideal forward source intensity is thus 64 or 128 FLOP/byte. Causal edges lower it. A segmented Engram reduction performs approximately one addition per four input bytes before counting indices. The primary optimization there is parallel ownership and coalescing.

At the assumed rates below the low-precision compute-to-bandwidth ratios are 36 FLOP/byte on RX and 100 on B200. On the first-order model, grouped MoE needs cache reuse on both devices while long, full attention panels can reach the compute side of the roof. More shared storage can lower occupancy. A wider tile is useful only if the saved traffic pays for its register and residency cost.

### 6.3 Bytes, rates and interpretation

The traffic model below is a transparent scenario. It does not infer DRAM transactions from allocated memory. Let `R_a` and `R_c` be the resident attention and pointer query counts from Section 4. Use eight aggregate traversals of the linear saved-state ledger, eight bytes per NorMuon element per microbatch, one round trip over legacy maps, and explicit reads of streamed panels. Count five versus seven four-byte CE word transfers per logit. The copy estimate uses five scans of a 640-byte source record. This overcharges some forward fields and ignores halo and cache effects. Vary these coefficients in a trace-based revision.

```text
B0    = 8 b_tok + 8N/M
B_ref = B0 + 20V + 2 [8LH Jb + (88+8/B)T + E_b]
B_new = B0 + 28V + 3 x 256 LH Jc/R_a + 5 x 640 x 2 Jc/R_c
B_opt = 160N + 88S + 28D_A                         # per update
t_math = (F-F32)/P_low + F32/P_32
t_opt  = max(F_pol/P_32, B_opt/BW) / 32768
tok/s  = eta / [max(t_math, B_path/BW) + t_opt]
```

Here `B_path` is bytes per token. The optimizer proxy assigns 32 bytes per matrix element per polar iteration, 11 read/write passes to Sinkhorn and 28 bytes to an AdamW element. The two precision classes execute serially in the estimate. An empirical residual factor `eta` would include non-GEMM reductions, pointer scoring, semantic selection and E2, queue construction, spills, launch overhead, fences, extra copies and input preparation. The following values are assumptions for a sensitivity analysis. They apply equally to both paths on the same device.

| Device | Assumed sustained low / FP32 TFLOP/s | Assumed BW | `eta` | `R_a / R_c` |
|---|---:|---:|---:|---:|
| RX 7900 XTX | 18 / 8 | 500 GB/s | 0.45 | 64 / 16 |
| B200 SM100 | 400 / 40 | 4,000 GB/s | 0.65 | 128 / 32 |

The RX low-precision assumption is about 40% of the Vulkan audit's single GEMM reference. The byte rates are below the [RX product bandwidth](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html) of 960 GB/s and the [HGX B200 aggregate](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components) of 64 TB/s across eight GPUs. No vendor peak is used as a sustained training rate.

**Projected training throughput.** Use the main geometries in Section 5. Times are microseconds per token before applying `eta`. The last column also moves CE products to reduced-precision operands with FP32 accumulation and output, setting `F32_new=F_ctl`. It is an additional numerical experiment.

| Device and preset | New math / traffic / optimizer, us | Reference tok/s | Proposed tok/s | Ratio | With AMP CE, tok/s |
|---|---:|---:|---:|---:|---:|
| RX Arena | 8.323 / 6.994 / 0.217 | 45,699 | 52,694 | 1.15x | 62,402 |
| RX Flagship | 79.724 / 32.472 / 13.254 | 3,749 | 4,840 | 1.29x | 5,696 |
| B200 Arena | 1.102 / 0.808 / 0.039 | 375,162 | 569,449 | 1.52x | 766,952 |
| B200 Flagship | 7.955 / 3.252 / 2.651 | 31,052 | 61,289 | 1.97x | 106,983 |
| B200 Scale | 13.007 / 5.691 / 13.093 | 12,597 | 24,904 | 1.98x | 32,403 |

For example, B200 Flagship streams an estimated 13,006,068 bytes per token. Its 225,398,784 FP32 FLOPs per token include regenerated CE. That term plus low-precision work takes 7.955 us, exceeding the bandwidth estimate of 3.252 us. Adding 2.651 us of optimizer service and applying 0.65 yields roughly 61.3K tok/s. At the same rates, changing `eta` from 0.45 to 0.80 spans about 42.4K to 75.4K. A reference/proposed difference in residual efficiency multiplies the listed speedup by `eta_new/eta_ref`. RX Arena's 1.15x advantage disappears with about a 13% relative efficiency loss.

These projections are deliberately separate from historical Python ROCm and Pass 5c figures in the audits. The latter have different optimizers, operand policies and graphs. No current Burn timing establishes the denominator. The most useful conclusion is that Scale's polar service alone takes roughly as long as all modeled network products. Even infinitely fast network products would leave that update cost.

## 7. Unified Kora v4.0 master architecture

| Subsystem | Arena | Flagship | Scale | Shared decision |
|---|---|---|---|---|
| Stored / active, millions | 25.426 / 13.236 | 510.462 / 160.107 | 1,499.951 / 349.925 | Count unselected expert matrices once |
| GQA and depth | 12 x 256, 4/2 | 14 x 768, 12/4 | 20 x 1,024, 16/4 | Head 64, V4 anchors, full-length gains, `FlashDocAttn` |
| V1 plus conditional width | `U=6464`, six sites | `U=37760`, twelve sites | `U=72576`, eighteen sites | Two live routes, width-64 panels, `FusedGroupedMoE` |
| V2 semantic memory | 2 x 64², value 64 | 4 x 128², value 128 | 4 x 128², value 128 | Key and interaction 64, four selected values per head |
| V3 static memory | 24,576 rows | 524,288 rows | 1,048,576 rows | Eight salts, 64 channels per row, `ParallelEngramGrad` |
| V5 and tied head | 16,384 plus input BOS | 32,768 | 32,768 | Two 64-channel pointer heads, both Witness paths, `FusedCopyDocCE` |
| Training operands | F16 or BF16 | F16 or BF16 | BF16 first | Clamp at 16, FP32 reductions, optional scaled FP8 on qualified hardware |
| AVX-512 | Q4 first | Q4 then mixed Q2 | Large expert banks first | Local signed H64, measured fallbacks, separate BPB decisions |
| RX / B200 peak targets | 6.90 / 26.01 GiB | 17.16 / 59.08 GiB | B200 101.21 GiB | 32,768 tokens per update with the specified microbatches |

### Release decisions

**v3.1, preserve the checkpoint.** Introduce the four execution boundaries against the current shapes, with old head widths, salt widths, masks, unconstrained activation and original precision. Keep compact document metadata, uniform legal tie gradients, stable dropless routing and the exact ConfidenceGuard. Treat 443 as a masked tail or a temporary 448-wide operand. Restore logical shape before normalization and optimizer registration. Use the padded image of the old model only as a migration control.

**v4, isolate the architectural cost.** Start with the aligned Arena and price each change separately. Distinguish narrower experts from fewer routed sites, fewer hash bins from wider rows, and activation clipping from weight quantization. Compare the original and new interaction codes with the same four-key selection algorithm. Report active FLOPs, useful routes per panel, near-tie rates, semantic coverage, rare-string loss and the final copy contribution. The most informative early rejection would be a material quality loss on the floating-point Arena before any quantizer enters the comparison.

**Evidence needed for promotion.** A future implementation should establish forward and backward agreement on short ragged documents, adjacent BOS markers, repeated targets, tied legal maxima, empty copy mass, hot experts, repeated hash IDs and overflowed updates. It should verify gradients through both value anchors and the shifted Witness alignment, one update plus resume, the absence of quadratic saved tensors and the live memory high-water mark. Profile the limiting phase before longer training. Use matched token budgets and separate cold-start, snapshot and steady timing. Evaluate both CPU encodings against their own frozen reference and report failed gates.

The architectural recommendation is to prioritize the four backward boundaries for v3.1 and to treat the aligned Flagship as the central v4 hypothesis. Its inactive budget is exactly preserved, its projected optimizer work is substantially lower, and its largest risks are explicit. The new distribution of expert capacity, reduced hash coverage and the low-bit quality target all require evidence before deployment.
