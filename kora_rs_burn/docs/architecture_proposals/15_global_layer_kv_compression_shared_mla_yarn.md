# Paper 15 - Compressing global attention and copy retrieval in Kora Hybrid

**Engineering proposal for v4.5 and v5.0 | Arena25M and Flagship 510M | 4K to 256K**

**Decision.** First remove the dense mask from inference prefill. Then evaluate two shared global KV banks, written by L3 and L7 on their first visits. Preserve every query, every recurrent update and the existing 50% partial rotation in v4.5. For v5.0, give all global queries and both copy heads one causal shortlist, with at most 32 blocks of 64 tokens beyond 4K. Evaluate positional changes independently. Keep latent attention as a separate capacity experiment.

At 256K, this two-bank schedule changes **Loop2 global KV alone** from 1,280 to 512 MiB on Arena and from 3,072 to 1,024 MiB on Flagship in today's FP32 storage. The pointer still needs 128 MiB of K/V and 2 MiB of raw Witness probabilities plus 260 bytes. Sharing leaves the number of attention scans unchanged. The shortlist addresses that second cost.

All figures below are shape arithmetic or explicit design budgets. Quality, latency, throughput and usable context length require evaluation. No training, GPU measurements or executable changes accompany this proposal.

## 1. Which layers actually own history?

The source of truth is [KoraConfig](../../src/config.rs) together with the [training preset selection](../../src/train.rs), [KoraModel::forward_features](../../src/model.rs) and [the cached trunk](../../src/kv_cache.rs). Use `ArchMode::Full`, `with_hybrid_deltanet(true)` and one or two passes. The nominal 25M and 510M presets below are `arena_25m` and `flagship_510m`. Their separate `_v4` mod-64 presets have different FFNs and parameter counts but identical attention geometry, theta, stride and traversal. Selecting a preset alone leaves hybrid mode off.

| Preset | Stored L | d | H queries | G KV | H/G | h = d/H | g = Gh | theta | BOS | Hidden taps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Arena | 12 | 256 | 4 | 2 | 2 | 64 | 128 | 50,000 | 16,384 | 0,3,6,9 |
| Flagship | 14 | 768 | 12 | 4 | 3 | 64 | 256 | 500,000 | 0 | 0,3,6,9,12 |

Indices start at zero. `is_deltanet_layer(i)` selects DeltaNet when hybrid is enabled, `(i+1) % 4 != 0` and `i+1 < L`. Thus the last layer is always global. The global fraction is exactly 3/12 on Arena and **4/14 = 2/7** on Flagship. The repeated interval is `[floor(L/4), L-floor(L/4))`. Letters a and b denote the original and repeated visit. P counts global attention visits, R counts independent recurrent states and U counts KV banks.

| Preset and mode | Repeated layers | Ordered global visits | Effective blocks | P = U today | R |
|---|---|---|---:|---:|---:|
| Arena Hybrid | none | 3a, 7a, 11 | 12 | 3 | 9 |
| Arena Hybrid-Loop2 | 3 through 8 | 3a, 7a, 3b, 7b, 11 | 18 | 5 | 13 |
| Flagship Hybrid | none | 3a, 7a, 11, 13 | 14 | 4 | 10 |
| Flagship Hybrid-Loop2 | 3 through 10 | 3a, 7a, 3b, 7b, 11, 13 | 22 | 6 | 16 |

Arena's DeltaNet indices are 0,1,2,4,5,6,8,9,10. Flagship adds 12. Replay adds 4,5,6,8 on Arena and also 9,10 on Flagship. `loop_embed` adds a pass cue to both streams. The replay visits the core blocks directly with saved MoE slots and value-anchor prefix lengths. First-pass outer injections and publication are not repeated. The final pointer runs once after the trunk. Shared block weights currently have independent `loop_layers` histories.

### 1.1 Control checkpoints and census

The [repository run report](../../README.md) calls the ordinary Arena with `with_vstack(true)` the V_Stack control. Flagship defaults to `vstack=false`. Run an explicit V4-enabled Flagship control when testing multi-anchor routing. `expected_full_counts` charges each **stored** recurrent layer `2dG + G` for the two gates and alpha bias, plus one d-vector for Loop2. This adds 9,234 and 61,480 weights respectively before the cue. Active counts subtract the unselected expert matrices once, independent of visit count.

| Full configuration | Hybrid stored | Hybrid active | Loop2 stored | Loop2 active |
|---|---:|---:|---:|---:|
| Arena V_Stack | 25,436,319 | 13,639,839 | 25,436,575 | 13,640,095 |
| Flagship default | 510,480,981 | 160,125,525 | 510,481,749 | 160,126,293 |
| Flagship V_Stack | 510,489,671 | 160,134,215 | 510,490,439 | 160,134,983 |

Arena starts at 25,427,085 / 13,630,605 with or without the parameter-neutral pyramid. Flagship starts at 510,419,501 / 160,064,045. Its V_Stack increment is `2(768+3) + 3(3*768+2*4+1) + 4(3*2+7*3) + 101 = 8,690` from static gates, semantic readers, multi-anchor logits and V5. Cache sizes below are identical across these V_Stack choices for ordinary GQA.

## 2. Memory ledger for one live document

### 2.1 Exactly what the cache retains

Follow [KvAppendBuf, LayerKvState and PointerKvState](../../src/kv_cache.rs). Assume one sequence, one live document of T tokens including any initial BOS, a fresh cache, `context = T`, no eviction, and T a power of two. Here 1K = 1,024 tokens and 1 MiB = 1,048,576 bytes. These are retained logical payloads after scoring. Allocator padding, alias retention by tensor views, old buffers during growth, model weights and temporary workspaces require separate measurements.

- Each global visit appends `k_rot` and `v_mixed`, each `[1,G,C,64]`. The decoder groups query heads without physically repeating K/V. Each DeltaNet visit retains one FP32 `[1,G,64,64]` matrix. Its K/V append buffers stay empty.
- `PointerKvState::mixture` appends shifted keys and unshifted values, each `[1,2,C,32]`. It retains `prev_p0 [1,2,W]` in FP32 before Witness correction, `prev_key [2,1,32]` in FP32 and one host `prev_n_legal: f32`. There is one pointer per stream, irrespective of depth.
- On growth, `C = max(needed, min(context, max(64, next_power_of_two(needed))))`. Reuse an existing larger capacity until reset. `clear_document` clears lengths while retaining the backing buffers. `reset` rebuilds them. The CubeCL one-token path can score the masked capacity, including padded `prev_p0` width W. Prefill or a narrow view normally has W equal to the live length. Here `C = W = T`. At a window overflow that evicts a live token, `append_window` triggers a fresh prefill.
- [AmpLinear::forward_2d/3d](../../src/layers.rs) casts AMP products back to FP32. `append_full` creates default floating zeros and writes detached rows. **Current FP32 storage applies even under F16 or BF16 AMP.** The 16-bit column is a proposed cast of the two global and two pointer history buffers only. Keep the matrix state, Witness row, pending key, score reductions and count in FP32. A cache precision flag would need explicit typed allocation, append and read conversion.

For b bytes per K/V element, the requested total is

```text
global KV        = 2 G 64 U C b
DeltaNet         = 4 G 64^2 R
pointer K/V      = 2 * 2 * 32 C b
pointer extras   = 8 W + 256 + 4
total bytes      = (128 G U + 128) T b + 16384 G R + 8 T + 260  when C = W = T
```

The tables use **e = 260 / 1,048,576 = 0.000247955322265625 MiB**. Each total cell displays its exact MiB value **before adding e**. Add e once per stream. For device tensors alone the corresponding constant is 256 bytes. For a hypothetical all-half tensor budget, subtract half the listed DeltaNet size, `4T` bytes of Witness and 128 bytes of pending key from the 16-bit total. That policy would also change recurrent precision.

| Preset | One bank bytes/token, 16 / 32 | FP32 state bytes/visit | Hybrid state MiB | Loop2 state MiB |
|---|---:|---:|---:|---:|
| Arena | 512 / 1,024 | 32,768 | 0.28125 | 0.40625 |
| Flagship | 1,024 / 2,048 | 65,536 | 0.625 | 1 |

### 2.2 Components and totals

Each paired cell reads **FP16 or BF16 / FP32**. Pointer K/V excludes Witness. Global KV excludes matrix state. The last two columns include global KV, pointer K/V, matrix state and Witness. Add the common offset e above for the full total.

**Arena (MiB)**

| T | Hybrid global | Loop2 global | Pointer K/V | FP32 Witness | Hybrid total minus e | Loop2 total minus e |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 6 / 12 | 10 / 20 | 1 / 2 | 0.03125 | 7.3125 / 14.3125 | 11.4375 / 22.4375 |
| 16K | 24 / 48 | 40 / 80 | 4 / 8 | 0.125 | 28.40625 / 56.40625 | 44.53125 / 88.53125 |
| 32K | 48 / 96 | 80 / 160 | 8 / 16 | 0.25 | 56.53125 / 112.53125 | 88.65625 / 176.65625 |
| 64K | 96 / 192 | 160 / 320 | 16 / 32 | 0.5 | 112.78125 / 224.78125 | 176.90625 / 352.90625 |
| 128K | 192 / 384 | 320 / 640 | 32 / 64 | 1 | 225.28125 / 449.28125 | 353.40625 / 705.40625 |
| 256K | 384 / 768 | 640 / 1280 | 64 / 128 | 2 | 450.28125 / 898.28125 | 706.40625 / 1410.40625 |

**Flagship (MiB)**

| T | Hybrid global | Loop2 global | Pointer K/V | FP32 Witness | Hybrid total minus e | Loop2 total minus e |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 16 / 32 | 24 / 48 | 1 / 2 | 0.03125 | 17.65625 / 34.65625 | 26.03125 / 51.03125 |
| 16K | 64 / 128 | 96 / 192 | 4 / 8 | 0.125 | 68.75 / 136.75 | 101.125 / 201.125 |
| 32K | 128 / 256 | 192 / 384 | 8 / 16 | 0.25 | 136.875 / 272.875 | 201.25 / 401.25 |
| 64K | 256 / 512 | 384 / 768 | 16 / 32 | 0.5 | 273.125 / 545.125 | 401.5 / 801.5 |
| 128K | 512 / 1024 | 768 / 1536 | 32 / 64 | 1 | 545.625 / 1089.625 | 802 / 1602 |
| 256K | 1024 / 2048 | 1536 / 3072 | 64 / 128 | 2 | 1090.625 / 2178.625 | 1603 / 3203 |

For example, the Arena Loop2 4K FP32 trunk alone is `20 + 0.40625 = 20.40625` MiB. Including the pointer gives `22.4375 MiB + 260 B`. The Flagship Hybrid 4K trunk is `32 + 0.625 = 32.625` MiB. These round to the 20.41 and 32.63 in the run report. [The independent blueprint](../../src/v4_blueprint.rs) uses FP16 global banks only in `kv_bytes_per_token_fp16`.

**Other retained data.** If the definition of recurrent state includes both Canon4 tap histories, add `2 * 3 * d * (P+R) * 4` bytes at all six lengths. This adds exactly 0.0703125 / 0.10546875 MiB for Arena Hybrid / Loop2 and 0.24609375 / 0.38671875 MiB for Flagship. The above totals isolate attention, DeltaNet and the complete pointer payload. For a wider allocation audit, account separately for the following.

| Other logical payload | Bytes for a filled stream |
|---|---:|
| Host `window` and `log_dist` | `8 * context` |
| Host `last_out` probabilities and scalar | `4 * (output_vocab + 1)` |
| External host `RopeTable`, sine and cosine | `2 * 16 * 4 * context` |
| [Normalized semantic keys](../../src/memory.rs) | `4 * sem_heads * sem_side * (2 * sem_key + 16)` |
| Cached `zero` and `one` plus optional V3 scale | `8 + 4 * I(vstack)` |

Logical tensor sizes omit container capacity slack, tensor handles and Rust bookkeeping. A detached narrow view can keep a larger allocation alive. Measure unique backing allocations after prefill and again after the three Canon taps have been overwritten. Do not count the external table again per stream if shared.

### 2.3 Where a bottleneck can actually move

With equal K/V precision the ratio of global to pointer K/V is `G * U` at every T. That gives 6 and 10 on Arena, 16 and 24 on Flagship. Even two shared banks give 4 and 8. **There is no crossover driven by T between the two linear histories.** The fixed DeltaNet matrices are already smaller than the pointer history in all tabulated cases.

A representation with x global elements per token across all banks makes the pointer larger when `b_global * x < 128 * b_pointer + 8`, ignoring the 260-byte constant. One ordinary Arena bank stored at 16 bits costs 512 B/token against 520 B/token for a still-FP32 pointer plus Witness. A single tied 128-wide Arena vector at equal precision ties the pointer K/V before Witness. A single 96-wide latent would cross the threshold only if extra anchor histories are absent. Flagship's two-bank plan stays global-memory dominated. Capacity and time can diverge. Sparsifying only GQA leaves the entire pointer scan and host feature construction on the critical path at long T.

### 2.4 Peak memory and execution are separate problems

[DocumentLayout::build](../../src/layers.rs) skips `attn_bias` only for CubeCL autodiff with `half_rope == 16`. The current fresh non-autodiff cached prefill calls it for the complete live suffix. `LayerKvState::causal_context` slices the resulting bias into query chunks of 512 above 1,024 tokens. The full FP32 allocation is still `4T^2` bytes **before** Boolean masks, score chunks or activations.

| T | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| Bias alone, GiB | 0.0625 | 1 | 4 | 16 | 64 | 256 |
| One full causal GQA traversal, legal pairs per query head | 8,390,656 | 134,225,920 | 536,887,296 | 2,147,516,416 | 8,590,000,128 | 34,359,869,440 |

Counts use `T(T+1)/2` for one document. The cache tables are capacity projections, including lengths where this prefill cannot fit. Benchmark A at long context only after removing this full bias. A single `[1,T,768]` FP32 activation at 256K is 768 MiB. Audit binding-size limits, index products and peak live activations separately. Reuse 64-token pages, split dispatches and tile the trunk when necessary. The current cached DeltaNet prefill also iterates recurrent steps per token. Profile it separately and require any batched replacement to return the same terminal state.

[DualCopyDoc::forward](../../src/copy.rs) builds a lagged key and calls [copy_doc_core_cube](../../src/kernels_copy.rs) on CubeCL. Its two 32-wide heads use four-query by 32-source workgroups. Pass 1 streams raw scores. Pass 2 revisits sources for Witness correction, statistics, value context and target mass. Backward has ties, correction, query and KV sweeps. For M = BT rows, the forward allocations in `copy_doc_core_raw` give this useful subtotal.

| Tensor | Elements per token | Bytes per token |
|---|---:|---:|
| Packed meta and row auxiliary | 6 I32 + 2 F32 | 32 |
| Row configuration and pass 1 | 2 x (4 + 2) F32 | 48 |
| Output and saved statistics | 2 x (36 + 6) F32 | 336 |
| Subtotal excluding inputs, backward and allocator effects | 104 | 416 |

There are also eight packed FP32 parameters (32 bytes). This subtotal is 104 MiB + 32 B at B=1, T=256K. Streaming removes dense pair storage. It still visits a triangular set of `T(T-1)/2` legal source pairs per head in a single document with a missing predecessor at its start, plus tile padding and recomputation. At 256K that is 34,359,607,296 legal pairs per head.

Cached inference follows a different path. `PointerKvState::mixture` projects every new row but only scores `m=min(chunk,2)` queries and forms a corrected context for the last. A single fresh prefill thus has linear pointer scoring work. Repeated one-token decode has a linear scan per step, including `5*m*W` FP32 host features, W confirmation floats and a padded scatter. At 256K these two feature arrays alone total 6 MiB for m=1. A long generation or full-sequence training run restores the quadratic total. A new sparse kernel must cover both paths.

## 3. Option A - Share complete global KV banks

Google's [Gemma 4 E2B configuration](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json) specifies cross-layer KV sharing. The [31B configuration](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json) enables equal key and value projections with zero shared layers. Evaluate these two changes separately in Kora. A bank here stores **normalized, position-encoded K and depth-mixed V**.

### 3.1 Acyclic schedules

Each list below is a source bank ID in the global visit order of Section 1. Remove entries for 3b and 7b to get the corresponding single-pass plan. Each source writes once per new row. All its readers keep distinct queries, gates and output projections.

| Schedule | Arena Loop2 sources | Flagship Loop2 sources | U Hybrid / Loop2 |
|---|---|---|---:|
| Identity | 3a,7a,3b,7b,11 | 3a,7a,3b,7b,11,13 | 3 / 5 or 4 / 6 |
| Replay reuse only | 3a,7a,3a,7a,11 | 3a,7a,3a,7a,11,13 | 3 / 3 or 4 / 4 |
| Upper reuse only | 3a,7a,3b,7b,7a | 3a,7a,3b,7b,7a,7a | 2 / 4 |
| **A2, both** | **3a,7a,3a,7a,7a** | **3a,7a,3a,7a,7a,7a** | **2 / 2** |
| Split at L11 | 3a,3a,3a,3a,11 | 3a,3a,3a,3a,11,11 | 2 / 2 |
| A1, stress only | 3a,3a,3a,3a,3a | 3a,3a,3a,3a,3a,3a | 1 / 1 |

A2 keeps L3 independent and gives L7, L11 and, on Flagship, L13 a single upper bank. The split variant implements L3 to L7 and L11 to L13. Sharing from a later visit back into an earlier one would require unavailable current-token features. Reject such a schedule. A2 removes 1/3 and 1/2 of Hybrid global KV and 3/5 and 2/3 of Loop2 global KV respectively. It saves the same fractions of global K/V projection work.

### 3.2 Value anchors and position invariants

[DepthRoute::mix_values_multi and its BSHD counterpart](../../src/layers.rs) compute, per KV group g and token s,

```text
m_lg = sigmoid(value_logits_lg)
a_lg = softmax(value_anchor_logits_lg) over earlier producers, or [1] for a singleton
M_lg(s) = V_lg(s) + m_lg * (sum_j a_lgj M_jg(s) - V_lg(s))
M_0g(s) = V_0g(s)
```

V4 publishes at 0,3,6 only. L0 and L6 publish their same-token values before the recurrent readout. L3 receives L0 alone, L6 receives L0 and L3, and L7, L11 and L13 receive all three. L3 has no `value_anchor_logits`. Each upper global has `[G,3]` logits. Without V_Stack only L0 is visible. The hidden-depth bank uses separate anchors and a separate query. Keep the existing hidden routing path and its original placement.

For owner o define `K_o(s) = R_s RMS_kn(W_Ko z_o(s))` and `V_o*(s) = M_o(s)`. Every reader l computes `Q_l(t) = R_t RMS_qn(W_Ql z_l(t))` and reads those same two arrays. The score is `q_l(t)^T R_t^T R_s k_o(s) / 8` with normalized pre-rotation q and k. Because both rotations use identical document-relative positions, pair selection and frequencies, the phase is `R_(s-t)`. Never rotate cached keys again. A NoPE owner requires NoPE readers. Freeze theta, scale, position policy and bank mapping throughout a stream.

An A2 reader consumes the owner's **already mixed** value. Reapplying its own linear interpolation would introduce a second coefficient and generally yield a different value. In particular L11 loses its private value logits on that path. L3a still publishes exactly one M3 for L6 and L7. L3b uses L3a's bank and never overwrites that publication. The existing `va_len_at_layer` prefix stays valid for each repeated DeltaNet block. The independent `delta_state` and both Canon histories remain per visit. If retaining distinct upper value logits is essential, test K-only sharing with P independent mixed V banks. Its global width is `(U+P)g`. A shared key alone gives no basis for recovering arbitrary private values.

**Correctness target.** At the first position of a document, all bank lengths and recurrent states are empty. Given matching prefixes, each owner appends exactly the new positions before any consumer runs. Each reader sees the same legal rows as an explicit reference that copies the owner's arrays. The recurrence, position and publication rules then propagate equality through visits and tokens by induction. This proves equivalence to the deliberately shared model. An independently trained unshared layer can have different K, V and attention probabilities even with the same weights on replay because its input streams have changed.

### 3.3 Zero additional trainable weights

1. **Configuration and model.** Compile an immutable mapping `(layer, pass) -> bank_id, writer` with topology and position validation. Split [KoraAttention](../../src/model.rs) into query projection, owner projection/mix and shared attention/readout. Pass a forward-local bank array through both packed and ordinary `forward_features` loops. Retain the graph on K and V clones. Sum reader gradients into the owner including the anchor publication path. Bypass the reader's KV projection, key norm and value lerp.
2. **Dense kernel.** Keep [flash_gqa_bshd_cube](../../src/kernels_flash.rs) unchanged. Call once per visit with contiguous FP32 `Q[B,T,H,64]` and owner `K,V[B,T,G,64]`, monotonic I32 `doc_id[B*T]` and the existing AMP dispatch. H is divisible by G. The scale remains 1/8. This is fully compatible with the equal-length BSHD interface, including backward. Check accumulation across calls. The wrapper's reference fallback can allocate dense scores, so enforce a bounded alternative at long T.
3. **Decode.** Move only the two append buffers into a bank pool in [kv_cache.rs](../../src/kv_cache.rs). Leave recurrence and Canon taps in visit-local slots. Borrow the pool separately from layers. Mutate once in the writer, release the mutable borrow and give readers temporary BHSD views with the owner's valid length and padded mask. Drop views before the next append to permit in-place reuse. Reset each bank once on BOS and invalidate all banks on policy, model, precision or live-window rebuild. One-token queries against longer histories still use `LayerKvState::attend` or a dedicated streaming decode kernel. The equal-T Flash wrapper cannot serve that shape.
4. **Prefill.** Choose a layout policy explicitly before allocating `attn_bias`. For fresh equal-length CubeCL prefill use document-causal BSHD Flash with the owner rows, then append once in cache layout. For tiled prefill with a prefix, implement offset-aware online softmax over legal K tiles with an absolute query offset and document starts. Bound the fallback bias to the current tile. Retain the existing exact rebuild rule. A dummy scalar bias is safe only when every consumer ignores it.
5. **Compatibility.** Keep existing parameter shapes for an opt-in checkpoint migration. A2 adds zero weights. Each never-writing upper block has `2dg + 64 + G + 3G` dormant parameters with V4, namely KV, key gain, value logits and anchor logits. This is 65,608 for Arena L11 and 393,296 each for Flagship L11 and L13. Without V4 subtract `3G` per block. Replay reuses existing parameters and adds no further dormant tensors. Freeze unused optimizer slots and report executed projections separately from the stored census. If deleting these weights, version [checkpoint metadata](../../src/kbin.rs) and update the census and [optimizer groups](../../src/optim_kora.rs). Record sharing even when tensor shapes match.
6. **Replay during training.** [The rematerialization sweep](../../src/remat.rs) traverses stored layers and carries ordinary anchor reads. Start with standard autodiff. Before enabling rematerialization, tape effective visits and owner dependencies, replay the identical sparse lists if used and sum every reader's dK/dV before owner backward. Reject unsupported combinations explicitly.

### 3.4 Tying K and V is a second intervention

For a writer use one bias-free `d -> g` projection X for both raw K and raw V. This saves `dg` weights if physically packed, or 32,768 / 196,608 per writer on Arena / Flagship. With two writers that is 65,536 / 393,216. The checkpoint-compatible ablation can consume just the K half of the existing projection. Keep `R RMS_kn(X)` and `mix(X, anchors)` as distinct outputs. The ordinary two-buffer footprint is unchanged.

A genuine single-vector cache requires a new representation. For an isolated experiment store unrotated X, make V = X at the consuming attention and derive normalized rotated K inside each decode tile. This halves the two-bank widths to 256 / 512 elements per token. It changes the V4 rule. Keep L3's same-token mixed publication separately for downstream recurrent blocks, and measure the resulting mismatch in value semantics. Preserving arbitrary historical V4 corrections instead requires additional histories. Never equate rotated K with mixed V by pointer aliasing. Expanded prefill can still pass two ordinary tensors to Flash. A direct one-buffer read needs a custom decode path.

## 4. Option B - Latent attention only on the global visits

[DeepSeek-V2](https://arxiv.org/html/2405.04434v5) motivates projection absorption and a decoupled rotary key. [Kimi Linear](https://arxiv.org/html/2510.26692v1) combines recurrence with full MLA and uses NoPE on those global layers. Here the first trial keeps 32 rotary dimensions. Unlike the all-layer design in [Paper 05](05_attention_hybrid_linear_and_rope_v4.md), the recurrent L0 and L6 have no latent history. This changes both the memory calculation and the value reconstruction.

### 4.1 Trainable geometry

Use column vectors below. Burn stores transposed `[in,out]` matrices. Take `c = d_c = d/4`, hence 64 or 192, with 256 as a Flagship capacity control. Keep the existing d-wide Q and O, head gate and both 64-element norm gains. Let C denote the 32 content coordinates and R the 32 rotary coordinates. For global layer l, group g and input z define

```text
u_l = unit_rms(D_l z)                    D_l  [c,d]
r_l = unit_rms(F_l z)                    F_l  [32,d]
k_C = diag(kn_C) U_Klg u_l               U_K  [32,c] per group
k_R = R_s diag(kn_R) r_l                 one shared [32] key across groups
v_raw_lg = U_Vlg u_l                     U_V  [64,c] per group
q_C, q_R = split(RMS_qn(W_Ql z))         apply R_t only to q_R
```

Here `unit_rms` has no trainable gain and uses the existing epsilon. The key gain is reused after moving normalization to the latent and rotary inputs. This is a declared change to key normalization. A full `RMS_kn([U_K u,r])` would introduce a source- and group-dependent inverse RMS. Keeping it would require computing or caching those G scalars per row and applying them to both score terms. They cannot be folded into one constant matrix.

[RopeTable::new](../../src/layers.rs) uses 16 pairs `(j,j+32)`, `0 <= j < 16` and `omega_j = theta^(-2j/64)`. Pack the two halves of the rotary branch into lanes 0..15 and 32..47, and content into 16..31 and 48..63. Expand k_R across G in prefill and use the existing split-half helper on the assembled unrotated 64-vector. For compact decode rotate the 16 pairs directly with the same table. Calling [prope_bshd_cube](../../src/kernels.rs) on a bare 32-vector would rotate only eight pairs. Store `[u_l, k_R]` exactly once per visit.

### 4.2 Absorbed score and exact V4 value read

For query head i let `g = floor(i / (H/G))`. Write `W_UQ,i` for its 32 content rows with query gains folded in, `W_UK,g = diag(kn_C) U_Klg` and `rho_i(t)` for the query inverse RMS over all 64 projected coordinates before gain. Then

```text
score_i(t,s) = (rho_i(t) z_t^T [W_UQ,i^T W_UK,g] u_l(s)
                + (R_t q_R,i)^T k_R(s)) / 8
q_abs,i      = W_UK,g^T q_C,i
score_i(t,s) = (q_abs,i^T u_l(s) + (R_t q_R,i)^T k_R(s)) / 8
```

The bracketed product has shape `[d,c]`. It is constant after training. The second form computes the 32-to-c transform per query and avoids materializing H large fused matrices. Preserve the query RMS factor exactly once. Rotation stays outside absorption because it depends on s and t. Normalize over the same legal rows as expanded attention.

For any source array X let `E_i[X] = sum_s alpha_i(t,s) X(s)` under the **current head's** probabilities. In the V4-compatible B design, retain two extra histories `A0 = M0` and `A6 = M6` of width G times 64 each, shared by all visits. They come from the original DeltaNet blocks, which remain unchanged. The L3a latent is already resident. The following evaluation is exact in real arithmetic.

```text
A3_bar = (1-m_3g) U_V3g E_i[u_3a] + m_3g E_i[A0_g]
L3a or L3b output before gate =
    (1-m_3g) U_V3g E_i[u_current] + m_3g E_i[A0_g]
upper global output before gate =
    (1-m_lg) U_Vlg E_i[u_current]
    + m_lg (a_lg0 E_i[A0_g] + a_lg3 A3_bar + a_lg6 E_i[A6_g])
```

Linearity moves the shared linear value map and source-independent depth coefficients through the sum. A3_bar uses first-pass L3a even in a replayed higher block. Only L3a publishes the explicit current-token M3 needed by L6. Apply the original sigmoid gate and O afterward. No latent is required from either recurrent producer. Without V_Stack retain only A0 and apply the L3-style formula with the local layer's m and U_V in every global visit.

| Variant | Resident elements per token across global attention and anchor side histories |
|---|---:|
| Bare joint latent and rotary keys | `P(c+32)` |
| B with the default single L0 value route | `P(c+32) + 64G` |
| **B with exact V4 value routing** | `P(c+32) + 128G` |

A bare latent is a useful lower bound. Testing it requires changing the route, for example disabling the global anchor contribution to the attended values while retaining the same-token L3 publication for recurrent blocks. Label that ablation separately. At 256K and 16 bits, the bare Hybrid latents alone cost 144 / 448 MiB for Arena / Flagship. With V4 they cost 272 / 704 MiB. A2 uses 256 / 512 MiB. On these small grouped models the V4 correction reverses the apparent advantage of B over A2.

### 4.3 Parameter and implementation budget

Replace only the original bias-free `d -> 2g` matrix. The new count is `d(c+32) + G*c*(32+64)`. There are P visits but only 3 or 4 distinct global weight sets. All other gains, gates, anchors, output maps and DeltaNet weights retain their counts.

| Preset and c | Old per layer | New per layer | Delta per layer | Delta across stored layers | FFN units to add |
|---|---:|---:|---:|---:|---:|
| Arena 64 | 65,536 | 36,864 | -28,672 | -86,016 | 168 |
| Flagship 192 | 393,216 | 245,760 | -147,456 | -589,824 | 384 |
| Flagship 256 | 393,216 | 319,488 | -73,728 | -294,912 | 192 |

Each always-active ReLU-squared FFN unit costs `2d`. For Arena V_Stack change L11 from 608 to 776. For the ordinary Flagship change dense L1 from 3,168 to 3,552 or 3,360. Use `layer_ff_widths` initialized from `block_ff_width` after choosing the stack. These sites are outside replay. They restore both stored and active counts in Section 1.1. Record the changed alignment and measure a separate uncompensated arm. The mod-64 presets would require their own starting widths.

**Kernel boundary.** Expanded training/prefill builds G content keys and values per row, performs the original V4 lerp, and calls the existing HD=64 Flash path. Discard expanded K/V after use. Decode uses a new CubeCL GEMV with a tiled online maximum, normalizer and rescaled vector sums for the arrays above. A c-wide or `c+32`-wide head cannot be passed directly to that Flash interface. For wide accumulators stage disjoint stripes and reduce partial results deterministically. Compare against expanded B at identical precision, then with rounded caches. Measure extra loads, register spills and the second value projection in upper blocks before considering B for deployment.

## 5. Option C - Position policy and shared sparse retrieval

### 5.1 Position is an independent axis

[SmolLM3](https://huggingface.co/blog/smollm3) combines NoPE with staged context extension and YaRN beyond the trained length. Its validation does not establish a Kora context length. Kora's causal Canon taps and gated, ordered DeltaNet updates already distinguish token order. Their ability to retain exact long offsets is a hypothesis. Test reversed-order keys, repeated names and near-identical passages before removing explicit phase information.

Use `rel_cpu` or `rel_i32`, reset at BOS, and keep the original bases of 50,000 and 500,000. Select one policy per bank for both query and key in training, score-only evaluation, fresh prefill and continuation. All variants keep h=64. NoPE removes a rotation and saves no GQA cache bytes.

| Arm | L3 family | L7 and later family | Purpose |
|---|---|---|---|
| P0 | Current p=0.5 | Current p=0.5 | Identity with current positions |
| P1 | Proportional p=0.25 | Proportional p=0.25 | Fewer active pairs |
| P2 | p=0.25 | NoPE | Early explicit location, later content retrieval |
| P3 | NoPE | NoPE | Recurrence and Canon alone |
| P4 | Wide frequency coverage at p=0.25 with YaRN | NoPE | Candidate for extrapolation after a matched control without scaling |

Under A2 the L3 family is 3a and 3b. The L7 family contains 7a, 7b and the tail. With a different sharing map derive every reader's policy from its actual owner. For P1 use the [proportional frequency convention](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py) with eight active pairs j=0..7, exponent denominator 64 and fixed `cos=1, sin=0` for pairs 8..15. This keeps `half_rope=16` and all current shape checks. NoPE skips both rotations while keeping QK norms. P4 is a Kora-specific alternative with eight frequencies indexed by `j=4i`, i=0..7, mapped into the same first eight physical pair slots.

For a [YaRN](https://arxiv.org/html/2309.00071v2) ramp define a validated training length L0, a fixed requested horizon L1, and

```text
f = max(1, L1 / L0)
omega_j = theta^(-2j/64)
turns_j = L0 omega_j / (2 pi)
w_j = clamp((turns_j - 1) / (32 - 1), 0, 1)
omega'_j = omega_j * (w_j + (1-w_j)/f)
```

Keep the score scale unchanged in the first frequency ablation. Separately test multiplying full rotated-layer logits by `(1 + 0.1 ln f)^2` by scaling Q once after normalization and rotation. Disable the temperature change on NoPE. With L0=4,096 the slowest P1 pair j=7 already makes about 61.13 / 36.94 turns on Arena / Flagship. Hence **all eight weights are one** and this frequency ramp is inert. P4's j=28 makes about 0.0504 / 0.00672 turns at 4K. It supplies slow modes for interpolation. This is a new spectral choice and needs a trained control.

Validate 4K first, then extend with real long examples through 16K, 32K and 64K. From a genuinely trained 64K checkpoint, f=2 and f=4 correspond to 128K and 256K. Never infer L0 from a buffer capacity. Freeze f before prefill. Changing it mid-stream would invalidate existing keys and deeper states. Rebuild on any change. Prefer an explicit per-bank table selector over shrinking `half_rope` in `DocumentLayout` or `token_layout`. For these presets both code paths expect 16 pairs in a 64-wide split-half carrier.

### 5.2 One causal index for both readers

[DeepSeek-V3.2, Section 2](https://arxiv.org/html/2512.02556v1) uses a lightning indexer and top-k token selection. A flat scan over every historical token, or even every 64-token block for every query, remains quadratic over a full sequence. Use a bounded hierarchical search instead. This changes which candidates can be reached. The resulting top-k is exact only within the candidates visited.

**Placement.** Use the normalized, Canon-filtered attention input z of L3a, available before the first global query and before any final pointer score. Learn two bias-free projections `d -> 32`, one query and one key, shared across every global visit and both pointer heads. Unit-normalize keys and queries, then rank by a scaled dot product with a 32-coordinate block mean. This costs `64d` weights, 16,384 / 49,152. For an iso-count C control remove 32 always-active FFN units, L11 608 to 576 on Arena or L1 3,168 to 3,136 on Flagship. The index never depends on a future hidden state, final-layer pointer query, training target or selected answer.

**Directory.** Partition each document into consecutive 64-token blocks starting at relative position zero. At level zero keep one 32-coordinate FP32 sum per block. Divide by 64 at closure. Every group of eight closed siblings yields a parent mean, recursively. Store the open sum in its own slot. A partial node has no searchable mean. Infer closed ranges from the document length. Keep positions as local block IDs plus a document base. Build independent directories for packed documents, even when BOS splits a physical tile.

**Selection for query t.**

1. Use dense support through relative prefix length 4,096. Maintain the directory from the start when the configured horizon is longer. At t beyond that prefix let b be the zero-based current block. Reserve block 0, b-1 and b, omitting invalid IDs and duplicates. Include only rows `s <= t` in b.
2. Descend an eight-way tree over closed blocks `[0,b)`. Start at a virtual root. At each level expand at most 32 retained full nodes plus the single node crossing the prefix boundary. Score only wholly closed children. Expand the partial child separately, never using a key built from its unseen suffix. Discard empty children. Retain the best 32 full nodes across the frontier with ties by increasing block ID. At leaves exclude reserved blocks from the remote ranking and take up to 29 remaining blocks. Use spare slots if reservations overlap.
3. Sort the deduplicated IDs by position, pad unused slots with -1 and reuse this list for every GQA visit, including replay, and for both copy heads. Keep per-head scores, masks and normalizers independent. Never form a union of 32 blocks **per reader**. With 32 blocks total, each head visits at most 2,048 token positions. Two 32-source panels cover one selected block.
4. Save the list for each query in training and use it unchanged on backward. A causal parallel prefill can precompute complete nodes, but every query may access only nodes ending strictly before its current block. A streaming implementation closes the block after the last row. This gives identical valid node sets in both paths. At capacity expansion, extra unary levels must leave ranks unchanged.

Let `N = ceil(context/64)` and `D = ceil(log_8 N)`. A level with n possible nonroot nodes scores at most `min(n,8*(32+1))` candidates. Directory storage is `128 * sum_{j=0..D} ceil(N/8^j)` bytes including the root. A level needs at most 264 dot products. The following limits apply to one document. The directory is disabled when the configured context fits the dense cutoff.

| T | Leaves | Allocated nodes | Directory bytes | Score dot products/query at most | Maximum attended fraction at last row |
|---|---:|---:|---:|---:|---:|
| 4K | 64 | 0 | 0 | 0 | 100% |
| 16K | 256 | 293 | 37,504 | 292 | 12.5% |
| 32K | 512 | 585 | 74,880 | 336 | 6.25% |
| 64K | 1,024 | 1,171 | 149,888 | 410 | 3.125% |
| 128K | 2,048 | 2,341 | 299,648 | 556 | 1.5625% |
| 256K | 4,096 | 4,681 | 599,168 | 600 | 0.78125% |

For 256K the bound is `8 + 64 + 264 + 264 = 600` dots. Node construction is amortized linear. Search costs `O(32 * 8 * 32 * log_8 N)` dot-product work per query, plus bounded top-k comparisons per level. Attention and pointer scans each cost `O(T * 2048)` after the fixed dense prefix. Overall search is `O(T log T)` for a growing document with horizon proportional to T. This bound excludes repeated whole-window rebuilds after a live-token eviction. Reserve a generation margin when sizing context or report rebuild time separately. Prefill at T=256K needs at most `T * 32 * 4 = 32 MiB` for one shared forward list tensor if every row is allocated. Stream or tile it for inference. Persisting a reverse list for training also costs memory proportional to the selected edges.

### 5.3 Preserve the copy contract on restricted support

The directory selects **source positions** s. Global attention may use the document start. Copy obeys [is_legal_pair](../../src/kernels_copy.rs) and [the shifted-key preparation](../../src/copy.rs). Keys represent s-1 and values and scattered IDs represent s. Reject a BOS query, BOS or missing source, missing predecessor, a different document and any future row. A first real token immediately following BOS can be copied. Source zero of a fresh window cannot. Compute recency from the original distance, self bias from actual equality of indices and the two lexical tests from true previous IDs. A selected block boundary is never a synthetic BOS.

Use the same shortlist in training and decode. The sparse model changes the following operations.

- Let S_t be the **legal** copy subset. Compute raw `p0_t` by normalizing over S_t. For confirmed s, gather `p0_(t-1)(s-1)` by absolute position and document generation from the previous list. A missing predecessor contributes zero probability. Multiply by `|S_(t-1)|`, the count used in the sparse previous normalization. Apply the existing local log-lift, credit, corrected normalization, trust and V5 verification formulas. Keep the confirmation mask itself unchanged even on a missing sparse hit. Do not shift compact array offsets or store corrected alpha in place of p0.
- Retain two FP32 raw probabilities per selected position and 32 previous I32 block IDs. Use fixed 64-position slots, zero illegal entries, derive offsets from block IDs and preserve the pending key and count. The sparse previous row costs `2 * 2048 * 4 + 32 * 4 = 16,512 B`. Retain the same additional 260 bytes for the pending key and count. At the transition consume the last dense Witness row before replacing it. On a fresh prefill score the penultimate query with **its own** list. At BOS clear previous support. If S_t is empty, force zero copy weight and return the base distribution. Accumulate repeated IDs by addition and exclude the input-only Arena BOS.
- Replace the dense host features, scatter-index preparation and `prev_p0` shift in `PointerKvState::mixture`. Generate features inside the selected panels using document-relative metadata. Retain all original K/V pages for arbitrary retrieval. The 2,048-token limit bounds reads only. Eviction or page offload would require a separate policy and latency budget.
- In [kernels_flash.rs](../../src/kernels_flash.rs) add selected-block iterators to forward and dQ, keeping online softmax across blocks and enforcing the original masks within a tile. In [kernels_copy.rs](../../src/kernels_copy.rs) use the same IDs in both forward passes and all backward sweeps. Intersect the previous list for raw Witness reads and the successor list for `eval_next_g0_global`. Preserve legal ties, empty rows and scatter mass. Route dK/dV with a stable reverse adjacency list built from selected edges, grouped by source block and ordered by query. A dense reverse loop over every query would reintroduce quadratic work. Partition queries into bounded tiles on high-fan-in sink blocks and reduce partials deterministically.
- A per-query list requires per-row mask handling. Avoid taking an unbounded union over a query tile. Group identical lists where convenient or schedule independent rows with a single persistent softmax state per row. Full short contexts continue through the existing equal-length kernel. Long contexts need new sparse kernels and a small explicit masked CPU oracle.

**Training the index.** Freeze the backbone for warm-up. On paired short windows, supervise each node with the sum of dense probability mass in its subtree, using a 50/50 mixture of head-and-visit-averaged global attention and head-averaged corrected copy mass when present. Renormalize over eligible children and fall back to global-only targets on empty copy rows. For long documents cap dense teacher queries at 32 fixed sampled rows per document, streaming their legal prefixes and any needed predecessor rows. Train with conditional KL divergence on visited siblings and teacher paths. Detach z for the index loss, stop gradients through top-k, then adapt the backbone on sparse support. Keep the teacher out of serving. Track missing correct blocks separately for the global and pointer distributions. A shared early query can miss a late copy match even if mean global recall is high.

## 6. Head-to-head comparison

### 6.1 Resident global KV and decode arithmetic

Use the V4-enabled comparison for both presets. A means A2. B uses c=64 / 192 with both recurrent anchor histories. C uses the same global banks as the control, P4 as the positional candidate, and the shared index. A+C combines the A2 banks with C. At 4K the dense support rule applies even in C. Risk is a design judgment before training.

Each footprint cell is **16-bit / FP32 MiB for global history only**, including B's two extra histories. The two precision choices differ by exactly a factor of two for these arrays. The final column counts scan FLOPs per generated token, including the pointer and B's latent accumulations. Index and projection costs follow the tables.

**Arena**

| Mode | Option | 4K | 32K | 128K | 256K | Scan FLOPs/token |
|---|---|---:|---:|---:|---:|---:|
| Hybrid | Control | 6 / 12 | 48 / 96 | 192 / 384 | 384 / 768 | 3328 T |
| Hybrid | A | 4 / 8 | 32 / 64 | 128 / 256 | 256 / 512 | 3328 T |
| Hybrid | B | 4.25 / 8.5 | 34 / 68 | 136 / 272 | 272 / 544 | 7680 T |
| Hybrid | C | 6 / 12 | 48 / 96 | 192 / 384 | 384 / 768 | 3328 S |
| Hybrid | A+C | 4 / 8 | 32 / 64 | 128 / 256 | 256 / 512 | 3328 S |
| Loop2 | Control | 10 / 20 | 80 / 160 | 320 / 640 | 640 / 1280 | 5376 T |
| Loop2 | A | 4 / 8 | 32 / 64 | 128 / 256 | 256 / 512 | 5376 T |
| Loop2 | B | 5.75 / 11.5 | 46 / 92 | 184 / 368 | 368 / 736 | 12288 T |
| Loop2 | C | 10 / 20 | 80 / 160 | 320 / 640 | 640 / 1280 | 5376 S |
| Loop2 | A+C | 4 / 8 | 32 / 64 | 128 / 256 | 256 / 512 | 5376 S |

**Flagship**

| Mode | Option | 4K | 32K | 128K | 256K | Scan FLOPs/token |
|---|---|---:|---:|---:|---:|---:|
| Hybrid | Control | 16 / 32 | 128 / 256 | 512 / 1024 | 1024 / 2048 | 12544 T |
| Hybrid | A | 8 / 16 | 64 / 128 | 256 / 512 | 512 / 1024 | 12544 T |
| Hybrid | B | 11 / 22 | 88 / 176 | 352 / 704 | 704 / 1408 | 64768 T |
| Hybrid | C | 16 / 32 | 128 / 256 | 512 / 1024 | 1024 / 2048 | 12544 S |
| Hybrid | A+C | 8 / 16 | 64 / 128 | 256 / 512 | 512 / 1024 | 12544 S |
| Loop2 | Control | 24 / 48 | 192 / 384 | 768 / 1536 | 1536 / 3072 | 18688 T |
| Loop2 | A | 8 / 16 | 64 / 128 | 256 / 512 | 512 / 1024 | 18688 T |
| Loop2 | B | 14.5 / 29 | 116 / 232 | 464 / 928 | 928 / 1856 | 93952 T |
| Loop2 | C | 24 / 48 | 192 / 384 | 768 / 1536 | 1536 / 3072 | 18688 S |
| Loop2 | A+C | 8 / 16 | 64 / 128 | 256 / 512 | 512 / 1024 | 18688 S |

**FLOP convention.** Count two FLOPs per multiply-add for one generated row at the tabulated capacity. S is T in the dense prefix and at most 2,048 thereafter. Count padded lanes when the kernel uses them. Exclude softmax, normalization, gates' nonlinearities, elementwise value blends, comparisons, reductions outside the dot products, token scatter, memory traffic, shared pointer projections, FFNs, recurrence and the vocabulary head. The comparison isolates the changed contractions. Measure full-model throughput separately.

- GQA uses `2d` for QK and `2d` for AV per visit per position. The pointer adds `2 heads * 2 products * 2 FLOPs * 32 = 256` per position. Thus dense cost is `(4dP+256)T`. If only GQA were sparse, the pointer alone would exceed the global scan once `T > dP*S/64`. At S=2,048 this is 24K / 40K for Arena Hybrid / Loop2 and 96K / 144K for Flagship. This is a genuine compute crossover.
- For B, let J be the number of L3 visits (1 or 2). Each L3 query head scores `c+32` lanes and accumulates `c+64` lanes. Each upper head scores `c+32` and accumulates `2c+128` for its own latent, L3a latent, A0 and A6. Hence `[H(J(4c+192)+(P-J)(6c+320))+256]T`. For V0 only, replace the upper coefficient by `4c+192`. The 256-wide Flagship alternative has Hybrid and Loop2 V4 global widths 1,664 and 2,240 values/token, or 832 and 1,120 MiB at 256K in 16 bits.
- Add `F_G(U) = 2P(2d^2+dH) + 4dgU` for global Q, O, gate and KV projections, using U=P for control/C and U=2 for A/A+C. B instead adds `F_B = 2P(2d^2+dH+d(c+32)+32Hc+64Hc) + 128(P-J)Hc + 128Gc`. The last two terms reconstruct A3_bar for each upper head and publish the current A3 once. Fold static key gains into up-projections. Iso-parameter FFN compensation would separately add `4d` FLOPs for each extra always-active unit.
- Add `128d + 64n` per indexed token for two 32-wide projections and n scored nodes in C and A+C. Include tree maintenance and top-k sorting separately in profiling. At the endpoint S=2,048 and n at its bound, the following contraction budgets include scan, changed projections and index. No speedup follows directly from FLOP ratios.

| At 256K, FLOPs per generated token | Control | A | B | C upper bound | A+C upper bound |
|---|---:|---:|---:|---:|---:|
| Arena Hybrid | 873,601,024 | 873,469,952 | 2,014,435,328 | 8,072,704 | 7,941,632 |
| Arena Loop2 | 1,411,262,464 | 1,410,869,248 | 3,223,152,640 | 13,057,536 | 12,664,320 |
| Flagship Hybrid | 3,300,990,976 | 3,299,418,112 | 16,992,182,272 | 38,483,456 | 36,910,592 |
| Flagship Loop2 | 4,917,932,032 | 4,914,786,304 | 24,649,216,000 | 57,394,688 | 54,248,960 |

### 6.2 Full A+C serving budget

For any row in Section 6.1 add the appropriate state from Section 2.1 and `128bT` pointer K/V bytes. For dense A, B and baseline add `8T + 260` bytes. For sparse C and A+C beyond 4K add the directory from Section 5.2 and `16,512 + 260` bytes instead. The table shows the resulting **A+C total minus e** in MiB, 16-bit / FP32, using the same scope as Section 2.2. The current row's shortlist is temporary. At an exact-T snapshot in this table the stream was filled to the listed capacity. For a shorter document in a larger cache use the allocated bank and directory capacities. At 4K there is no directory and the Witness row is dense.

| T | Arena Hybrid | Arena Loop2 | Flagship Hybrid | Flagship Loop2 |
|---|---:|---:|---:|---:|
| 4K | 5.3125 / 10.3125 | 5.4375 / 10.4375 | 9.65625 / 18.65625 | 10.03125 / 19.03125 |
| 16K | 20.332763671875 / 40.332763671875 | 20.457763671875 / 40.457763671875 | 36.676513671875 / 72.676513671875 | 37.051513671875 / 73.051513671875 |
| 32K | 40.368408203125 / 80.368408203125 | 40.493408203125 / 80.493408203125 | 72.712158203125 / 144.712158203125 | 73.087158203125 / 145.087158203125 |
| 64K | 80.43994140625 / 160.43994140625 | 80.56494140625 / 160.56494140625 | 144.78369140625 / 288.78369140625 | 145.15869140625 / 289.15869140625 |
| 128K | 160.582763671875 / 320.582763671875 | 160.707763671875 / 320.707763671875 | 288.926513671875 / 576.926513671875 | 289.301513671875 / 577.301513671875 |
| 256K | 320.868408203125 / 640.868408203125 | 320.993408203125 / 640.993408203125 | 577.212158203125 / 1153.212158203125 | 577.587158203125 / 1153.587158203125 |

### 6.3 Implementation trade-offs

| Option | Rust and CubeCL work | 4K BPB risk before measurement | Loop2 contract | Principal limit |
|---|---|---|---|---|
| A2 | Moderate ownership and graph changes, unchanged dense Flash | Moderate, upper layers lose private values | Two writers, replay query-only for global KV | Same number of full scans |
| B | High, new projections, packed prefill and absorbed GEMV | High, rank and normalization change | Separate latent per visit, first-pass anchors shared | Extra value histories and wider reductions |
| C | High, directory, sparse Flash and copy forward/backward | Dense cutoff protects support, phase changes and adaptation still carry risk | Reuse one list, retain separate global banks | Linear resident history and retrieval misses |
| A2+C | Highest integration cost, compose validated A2 and C | Combined sharing and position risk | Two writers, one list, all visits and states preserved | Early index must serve multiple depths and copy |
| Tied K=V | Low for projection tying, high for real one-buffer decode | High when the value route changes | Apply only at owners | Projection tying alone leaves two arrays |

## 7. Release sequence and rejection gates

These are proposed acceptance thresholds. No proposed option has measured BPB or serving performance here. Follow [Paper 12](12_arena25m_v31_v40_experiment_playbook.md) for paired evaluation and [Paper 03](03_copydoc_witness_and_retrieval_head.md) for copy diagnostics. All runs below are future, individually authorized experiments. Profile and optimize before a long run. Use one local GPU process at a time after a process check, report each arm before requesting the next and require a verified budget and approval for paid compute.

### 7.1 Prerequisites for both sizes

1. **Freeze the baseline.** Pin the ordinary presets, stack setting, tokenizer, corpus hashes, document boundaries, context, precision, seeds, optimizer, averaging and endpoint. Exercise Hybrid and Loop2 independently. Record nominal stored and active counts and which projections execute. Keep MTP, adaptive exit and other architecture changes off. Verify save/load and rejection of incompatible cache fingerprints.
2. **Remove quadratic allocation first.** Trace layout, prefill, terminal DeltaNet state, global score/value kernels, pointer features, host transfers and vocabulary readout separately. Reject any long path that allocates a full sequence-square tensor or silently selects the dense reference. Require exact valid lengths and bank counts. Check sizes 1, 63, 64, 65, 127, 128, 129, 4,095, 4,096 and 4,097, non-power-of-two limits, multi-BOS, a BOS at a page edge, a window starting without BOS, repeated IDs, all-illegal rows, ties and eviction/rebuild.
3. **Prove implementation parity.** Compare an identity owner map to the existing model, A2 to explicit owner copies, B to expanded B, and sparse execution to a dense oracle masked by the exact same IDs. Include q/k/v and owner gradients, anchor logits, the previous-row Witness gradient, replay and final probabilities. On small FP32 fixtures require `max_abs_error / max(1,max_abs_reference) <= 2e-5` for outputs and `<= 1e-4` for gradients. Demand exact masks, zero leakage when perturbing a previous document or future suffix, identical sorted IDs and deterministic tie handling. Recheck full, tiled and one-token execution. A topology change is evaluated by quality, never by requiring equality with the old model.
4. **Separate storage precision.** Compare each approved topology at FP32 storage first. Then test F16 and BF16 caches independently with FP32 states. Require finite values, no overflow retries, no stale rows after resets, paired 4K Mix penalty at most 0.0005 BPB versus the same weights in FP32 storage and at most one percentage point loss in retrieval exact match. Verify backing-buffer dtypes and byte counters directly.

### 7.2 Arena25M screen

- Reproduce the [reported Arena protocol](../../README.md) with `arena_25m(Full)`, V_Stack, 12 stored layers, normalized 1 GiB unique stream, FP16 operands, cosine schedule, seeds 4829 then 9059, and 600 updates at `8 * 4 * 1024 = 32,768` input slots per update. That is 19,660,800 slots, with valid targets reported separately. The historical 1K probe cannot establish 4K BPB. Run a separately matched 4K control and candidate at `2 * 4 * 4096` slots per update for the same 600 updates. Keep the same order within each pair. Use the same frozen held-out natural documents and a separate long-context set.
- Screen replay-only, upper-only, A2 and then the split map against their matched parent. Stop A1 and one-buffer K=V unless the capacity target still requires them. Test B64 independently with and without FFN compensation. For C, compare P0 through P4 with dense support first. Next compare sparse GQA alone, sparse pointer alone and the unified list. Only then combine the winning position and retrieval controls with A2.
- Compute candidate minus control BPB. Use `Mix = 0.45 EN + 0.30 Cosmo + 0.25 Code` with Wiki reported separately. Resample paired whole documents within each domain for 95% intervals, report each seed and repeat the decision at equal wall time as well as equal valid tokens. Require the upper bound at most +0.001 Mix, +0.002 Wiki and +0.003 each for Code and rare-token slices at 4K, with neither seed worse than +0.002 Mix. Report raw and averaged weights separately.
- At B=1 use a fixed prompt length of T-128 and 128 generated steps to avoid eviction, plus a separate exact-T cache snapshot. Record time to first token, median and p95 inter-token latency, peak live and reserved memory, bytes read and true throughput. A2 must reach U=2 and its predicted payload, with no more than 5% regression in 4K training time per effective token or 32K median decode latency. Require B to beat A2 on measured capacity or matched quality at comparable latency before further scaling.

### 7.3 Flagship transfer and sparse release

- First validate the ordinary `flagship_510m(Full)` with V0, then an explicitly matched V_Stack control and candidate. Use P=4 and P=6 separately. Screen only the Arena finalist against fresh controls, with seeds 4829 and 9059, 600 paired updates of `1 * 4 * 4096 = 16,384` input slots each, or 9,830,400 per arm and seed. Use an approved Flagship-tokenized stream and identical starting checkpoints within the pair. For changed shapes such as B, use a separately matched initialization or a declared conversion and adaptation budget. Reject an unpaired checkpoint comparison. Use this short transfer screen to decide whether to fund a full training comparison.
- Apply the same 4K quality gates. Require the upper paired Mix bound at most +0.002 at 32K and +0.003 at 64K against an equal-position dense control. Evaluate 128K and 256K separately with trained or explicitly extrapolated horizons. Compare against bounded reference scoring on the same examples and label any missing dense comparison as unresolved. Record order sensitivity, identifier copying, passkeys, multi-needle retrieval, cross-block continuations and adversarially similar decoys.
- Use 100 held-out prompts per task in each of four source-depth quartiles at each long length. Require at least 95% answer-block recall overall, at least 90% in every quartile, at least 95% retained dense correct-source copy mass on positive rows, and a paired 95% lower bound of at least -1 percentage point on repeated-identifier exact match. Report global attention mass recall and corrected pointer mass recall separately. Require zero cross-document hits. If global recall passes and copy misses, revise the index supervision before increasing the common budget.
- At 128K and 256K require an instrumented maximum of 32 distinct blocks per query after the dense prefix, the directory bounds above, no dense host scan for copy and no quadratic backward sweep. Require A+C median decode time at most half that of A2 at each length, no p95 regression, and no more than 25% growth in median per-token scan-plus-index time from 128K to 256K. Compare on identical hardware, dtype, prompt windows and query counts. If the dense reference cannot run, report that constraint and withhold the speed claim.

**v4.5.** Ship the mask-free prefill and cache accounting behind an identity-compatible path first. Offer A2 as a separately identified trained configuration after its gates, with P0, ordinary two-buffer values, full pointer support and per-visit DeltaNet state. Enable a reduced storage dtype only after its own qualification. Target 32K, then validate 64K.

**v5.0.** Target A2 plus the bounded shared index and sparse DualCopyDoc for 128K and 256K. Adopt the mixed NoPE and scaled rotary policy only after the positional ablation passes. Keep P0 or the best validated alternative if it fails. Preserve a dense short-prefix path. Revisit B only if measured quality or a different memory constraint justifies its extra state and decode work.
