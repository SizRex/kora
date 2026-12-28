# Paper 17 | Kora v5.0 on the edge

**PLE, hashed memory, teacher targets and native decode against Qwen3.5, Gemma 4, LFM2 and Ouro**

Engineering proposal for Kora v4.5 / v5.0, 27 December 2026. All indices are zero-based. Sections 1 and 2 reconstruct existing configurations. Sections 3 through 6 specify candidate changes. The only local throughput observations in this paper come from the earlier native v2 audit. No models were run for this study.

## Executive decision

Start with offline distillation on an unchanged student. It adds no weights or state at inference. Then test a three-site lexical memory substitution independently. At Flagship scale that substitution saves **1,661,732 stored parameters** and **1,841,296 modeled Q4_0 read bytes per token**. The second number is small because the current semantic bank already reads sparse values. The interesting question is whether predictable addresses and fewer dependent operations save time without losing context-sensitive retrieval.

A two-pass v5 with full-width channel decay in FP32 could actually read **more** than v4. At 4,096 positions, Q4_0 costs 132,315,340 B for v4 Hybrid-Loop, 97,717,024 B for a proposed v5 first-pass exit and 142,215,040 B for v5 at both passes. Under the explicit scan model below, fewer than 77.75% of tokens can take the second pass before the read advantage disappears. A shared KV cache saves capacity even if every consumer still scans it. The rank-32 option in section 6.6 brings even the two-pass read count just below v4.

## 1. What runs for one token

### 1.1 Resolve the Kora name first

[The preset constructors and parameter census](../../src/config.rs) and [training configuration](../../src/train.rs) separate the mod-64 presets, the hybrid switch and the pass count. Here **HL2** means `ArchMode::Full`, `*_v4`, `with_hybrid_deltanet(true)` and `with_loop_passes(2)`. The v4 constructors already enable V_Stack, orthogonal mHC and bounded ReLU squared. Their defaults leave recurrence and looping off.

| Preset and switches | Stored | Active by `expected_full_counts` | Inactive experts |
|---|---:|---:|---:|
| Arena v3 with V_Stack | 25,427,085 | 13,630,605 | 11,796,480 |
| Arena25M v4 | 25,370,027 | 13,180,331 | 12,189,696 |
| Arena25M v4 HL2 | 25,379,517 | 13,189,821 | 12,189,696 |
| Flagship v3, the original 510M-A160M | 510,419,501 | 160,064,045 | 350,355,456 |
| Flagship510M v4 | 529,016,607 | 163,325,727 | 365,690,880 |
| Flagship510M v4 HL2 | 529,078,855 | 163,387,975 | 365,690,880 |

The census subtracts only `J (E - k) 2 d w` for J routed layers, E experts, k selected and width w. It charges every table row once and each shared block once. Repeating a routed layer can select different experts on its second visit. The count is neither a unique working set nor a count of executed multiplies.

| Quantity | Arena v4 | Flagship v4 |
|---|---|---|
| Width d, layers L, query heads H, KV groups G, head size | 256, 12, 4, 2, 64 | 768, 14, 12, 4, 64 |
| Input rows, output rows, BOS | 16,385 / 16,384 / 16,384 | 32,768 / 32,768 / 0 |
| MoE layers, E, k, w | 3 through 8, 64, 2, 64 | 2 through 13, 64, 2, 320 |
| Global physical layers | 3, 7, 11 | 3, 7, 11, 13 |
| Repeat interval, end excluded | [3,9) | [3,11) |
| Physical recurrent / global | 9 / 3 | 10 / 4 |
| Executed recurrent / global at two passes | 13 / 5 | 16 / 6 |
| Added gates and pass cue | `9(2*256*2+2)+256 = 9,490` | `10(2*768*4+4)+768 = 62,248` |

[The forward path](../../src/model.rs) and [incremental path](../../src/kv_cache.rs) use `start=floor(L/4)` and `end=L-start`. The first traversal applies hidden depth routing, static injections and semantic reads. Extra passes add the learned cue times the zero-based pass index to both streams and repeat just the blocks. They reuse the original prefix of value anchors and the same router load slots. Each visit owns its own Canon history and recurrent state or KV. Treating Flagship as 21 effective layers or counting four global scans in HL2 would miss real work.

### 1.2 Architecture comparison

The comparison uses text generation at batch one. Advertised sizes cover different components. In particular E2B exceeds two billion effective parameters. A family name alone does not determine the size of the decoder or the number of bytes it reads.

| Model | Decoder and token mixing | Static capacity and control | Consequence at decode |
|---|---|---|---|
| Kora 510M-A160M family, v4 HL2 | 14 physical blocks, 22 visits. Grouped Gated DeltaNet between global GQA layers. The forced global final block breaks a strict 3:1 ratio. | 64-way top-2 MoE, shared FFN, two Canon4 branches, mHC2, hashed N-grams, LatinXOR, two-head DualCopyDoc | 16 FP32 matrix states, six full KV scans and a pointer scan. The current loop has fixed depth. |
| [Qwen3.5-0.8B config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) and [operators](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) | 24 layers, d=1,024, FF=3,584. 18 gated delta mixers with 16 groups of 128 by 128 and a four-tap QKV convolution. Six gated GQA layers, 8/2 heads of 256. | Tied 248,320-row vocabulary, zero-centered residual RMSNorm, one configured MTP layer | The large tied output projection is read every step. MTP is disabled in this comparison. |
| [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B) and [E2B-IT config](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json) | 35 layers, d=1,536. Four local layers per global. 28 windows of 512, seven full scans. Eight queries, one KV head, widths 256 local and 512 global. Global proportional RoPE fraction 0.25. | About 5B stored, 5.1B on the card, 2.3B effective. PLE width 256. Twenty final layers reuse KV and double the FF width from 6,144 to 12,288. | Only 12 local and three global layers produce caches. K and V are distinct in E2B. See the [technical report, section 2](https://arxiv.org/html/2607.02770v1) and [decoder](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py). |
| [LFM2-350M](https://huggingface.co/LiquidAI/LFM2-350M/blob/main/config.json) | 16 layers, d=1,024, FF=4,608. Ten double-gated short convolutions, six GQA layers at 2, 5, 8, 10, 12, 14. | Kernel 3, 16/8 heads of 64, tied 65,536-row vocabulary | Two prior gated rows per convolution. Six KV scans. |
| [LFM2-700M](https://huggingface.co/LiquidAI/LFM2-700M/blob/main/config.json) | Same schedule, d=1,536, FF=6,912, 24/8 heads of 64 | Same convolution span, vocabulary and KV width as 350M | More projection traffic with the same KV slope. [Liquid reports](https://arxiv.org/html/2511.23404v1) up to about 2x CPU speedups against selected baselines. This is a whole-system result. |
| [ByteDance Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B/blob/main/config.json) | 24 blocks, d=2,048, FF=5,632, 16/16 heads of 128. Four passes over the full stack. | Untied 49,152-row input and output, adaptive exit gate. Default threshold 1.0. | The [reference implementation](https://huggingface.co/ByteDance/Ouro-1.4B/blob/main/modeling_ouro.py) builds all step states before output selection and keys cache by step and layer. Charge 96 scans and one selected head. A weighted four-head read costs more. |

LFM2 widths follow [the MLP adjustment](https://github.com/huggingface/transformers/blob/main/src/transformers/models/lfm2/modeling_lfm2.py), rounding two thirds of 6,656 or 10,240 up to a multiple of 256. All models use their own tokenization. A fair application benchmark reports original UTF-8 bytes/s alongside token/s and compares BPB on identical text with identical boundary conventions.

## 2. A reproducible memory-bandwidth roofline

### 2.1 Contract and limits

These are **exact logical read counts under the following schedule**. Physical DRAM traffic depends on packing, cache hits, writes, fused kernels, decoding policy and device. An exact hardware throughput claim would require measurements.

* One generated text token, one lane, one final vocabulary projection, no vision, audio, speculative drafts, prefill or sampling. T is the number of live positions including the appended position. Charge even the new row as a read. Use 1,024, 4,096 and 32,768. A configured context limit still applies. The 32K Kora case is an extrapolation of storage and traffic.
* Charge large linear weights M once per executed visit, the selected experts only, one embedding row plus the full output, and no reuse between visits. Use `b=18/32` bytes per scalar for Q4_0 or `b=2` for F16. All modeled rows in M have widths divisible by 32. Charge small controls F at FP32, including norms, depthwise taps, router, pointer and separate decay/write projections. Charge sparse lookup elements U at two bytes, including semantic values. The named modes apply to M. They describe a harmonized deployment policy, distinct from [v2 storage_dtype](../../src/kora2_export.rs), which uses Q8_0 hash tables in Q4 mode and supports BF16. General F16 weight storage is a proposed extension.
* Count one FP16 K and one FP16 V per head and position per consumer, independent of query grouping. Charge recurrent matrix reads and short histories at FP32. Every consumer streams its cache, even when two consumers share one allocation. No K/V expansion to query count. Use minimum live history, no capacity padding. Burn's current [KV implementation](../../src/kv_cache.rs) can read padded buffers and the earlier native reference uses FP32 KV.
* Exclude internal activation traffic, writes and writebacks, generated constants, auxiliary load-balancing biases, alignment gaps, allocator slack and temporary buffers. Assume invariant table/output RMS factors and normalized keys can be prepared once. Include the pointer's source metadata explicitly. A scan here counts one logical use of a tensor even if a kernel reloads it. Compute limits, KV write traffic, dequantization, indirect access latency and synchronization can reduce throughput. Cache hits or retained weights can beat this particular cold-stream model.

For each row below, X contains all fixed state reads and saturated local windows in bytes, c is the number of bytes per extra position. All three contexts exceed 512.

```text
A(b)    = b M + 4 F + 2 U + X
R(T,b)  = A(b) + c T
rate    <= BW / R(T,b)      if each charged byte crosses that interface
joint   <= min(BW / R, sustained_ops_per_second / operations_per_token)
```

The first bound follows by summing N token reads over elapsed time, `N R <= BW * seconds`. It is conditional on the specified memory interface and schedule. The CPU column assumes an AVX-512 implementation on a [Ryzen 7 9800X3D](https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-7-9800x3d.html) with two 64-bit DDR5-5600 channels, `2*8*5.6e9 = 89.6e9 B/s`. The GPU column uses [AMD's RX 7900 XTX specification](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html) of `960e9 B/s`. Both use nominal decimal bandwidth at 100% utilization. An instruction set does not establish a bandwidth figure. Replace either numerator with sustained bandwidth for the intended machine.

### 2.2 The ledger

The final two columns give the intercept A in bytes. Kora rows use Flagship unless marked Arena. P1 and P2 are endpoints of the proposed v5 in section 6. The swap row changes only the memory module in v4 HL2.

| Decoder | M | F | U | X bytes | c | A Q4_0 | A F16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Kora v4 HL2 | 170,754,816 | 2,129,607 | 6,656 | 1,454,080 | 6,416 | 106,035,404 | 351,495,452 |
| Qwen3.5 | 751,305,728 | 1,088,320 | 0 | 20,201,472 | 12,288 | 447,164,224 | 1,527,166,208 |
| Gemma 4 | 2,279,474,688 | 285,952 | 8,960 | 14,680,064 | 14,336 | 1,298,046,304 | 4,574,791,168 |
| LFM2-350M | 354,419,712 | 65,280 | 0 | 81,920 | 12,288 | 199,704,128 | 709,182,464 |
| LFM2-700M | 742,393,344 | 97,536 | 0 | 122,880 | 12,288 | 418,109,280 | 1,485,299,712 |
| Ouro x4 | 5,033,166,848 | 802,820 | 0 | 0 | 786,432 | 2,834,367,632 | 10,069,544,976 |
| Kora v5 P1 | 117,768,960 | 3,166,300 | 1,024 | 913,408 | 4,368 | 79,825,696 | 249,118,576 |
| Kora v5 P2 | 168,002,304 | 4,994,420 | 1,024 | 1,454,080 | 6,416 | 115,935,104 | 357,438,416 |
| Kora v4 HL2 Arena | 13,795,584 | 465,129 | 2,048 | 536,576 | 2,832 | 10,161,204 | 29,992,356 |
| Kora swap | 169,181,952 | 1,893,283 | 1,024 | 1,454,080 | 6,416 | 104,194,108 | 347,393,164 |

**Kora derivation.** Let `g=64G`, `w_i=block_ff_width(i)`, `r_i` indicate a routed layer and `e_i` a recurrent layer. Per visit, charge the following.

```text
M_i = 2*d*(d+g) + 2*d*(w_i + r_i*2*expert_width)
F_i = 26*d + 128 + d*H + r_i*64*d + e_i*(2*d*G+G)
```

The 26d covers two residual norms, 16d for both mHC controls and 8d for both Canon filters. The 128 covers Q/K gains. The repeat also rereads `G` value mixing logits per block and `G*a_i` more if `a_i=min(3,ceil(i/3)) >= 2`. The repeat does not reapply the d-dimensional hidden route query. For Flagship, the FF widths are `[3200,3072,2048,2048,2048,2048,2560,2560,2560,2560,3264,3264,3264,3264]`.

* Flagship first-pass M includes the full tied matrix, input row, all `M_i`, two static projections `2*512*d` and three semantic query/output pairs `3*d*(2*4*64+4*128)`. Total 120,128,256. The repeated core adds 50,626,560.
* The remaining first-pass controls follow by subtraction. Start with 163,387,975 census-active, subtract `120,128,256-768` matrix elements, 33,554,432 hash elements and 8,388,608 semantic values. Add `2*73,728` for scanning the shared key bank three times in total. The result is 1,464,903. Add 664,704 on repeat, including 104 value-routing elements. The pass cue is charged once in this accounting. Arena's corresponding M split is 10,813,696 + 2,981,888 and F split is 315,837 + 149,292. The input-only BOS row at Arena occupies the same width as the charged input lookup, so the first subtraction there uses the entire first M.
* U is `512 + 3*4*sem_heads*sem_value`. The first term is a single shared eight-slice lookup. The second is four returned vectors per semantic head per reader.
* X is `4*(16*4*64*64 + 22*2*3*768) = 1,454,080` on Flagship. Matrix state alone is 1 MiB. Arena uses `4*(13*2*64*64 + 18*2*3*256)`. Current-row arithmetic stays local.
* c is `6*4*256 + 272` on Flagship and `5*4*128 + 272` on Arena. Per pointer slot, charge two heads of 32 K and V components each at two bytes, two FP32 raw Witness probabilities, one u32 ID and one FP32 log distance. This is a fixed-width padded logical slot even at the boundaries. One previous key held in registers is excluded. FP32 KV instead adds `6*4*256 + 256 = 6,400 B` per position on Flagship. The recurrent trunk alone cannot make the pointer or the remaining global layers constant-space.

**Peer derivations.** Numbers below follow the linked configs and operators. F includes learned gains and excludes non-parameter buffers such as the Gemma layer multiplier. Multiplication by d on the input side of a projection always uses the model width, even when the query width differs.

```text
Qwen3.5    d = 1024
M = d*(248320+1) + 24*3*d*3584 + 18*d*(6144+2048+2048)
    + 6*d*(4096+2*512+2048)
F = 49*d + 18*(2*d*16 + 32 + 128 + 6144*4) + 6*512
X = 4*18*(16*128*128 + 3*6144)          c = 4*6*512

Gemma 4    d = 1536
M = d*(262144+1) + 3*d*6144*(15+2*20) + 2*d*8*(28*256+7*512)
    + 2*d*(12*256+3*512) + 3*d*35*256
F = (35*5+1)*d + (28*256+7*512) + (12*256+3*512) + 256
U = 35*256
X = 4*28*256*512                           c = 4*7*512

LFM2       (d,f) = (1024,4608) or (1536,6912)
M = d*(65536+1) + 16*3*d*f + 10*4*d*d + 6*(2*d*d+2*d*512)
F = 33*d + 10*3*d + 6*2*64
X = 4*10*2*d                              c = 4*6*512

Ouro       d = 2048, P = 4
M = d*(49152+1) + P*24*(4*d*d+3*d*5632)
F = P*(24*4*d + 2*d + 1)
X = 0                                     c = 4*P*24*2048
```

Qwen's joint query/output-gate projection emits 4,096 channels. Its two separate recurrent controls are in F. Gemma's PLE path contributes three matrices per site when the joint input projection is distributed across sites. The 20 reused layers omit K/V projections and K gains. The other models have U=0. Ouro uses four model-width residual gains per block, plus a final norm and biased stop projection each pass.

### 2.3 Exact read bytes and conditional token/s ceilings

Each rate pair is **CPU / RX 7900 XTX**, rounded to one decimal. At 32K both Ouro GPU entries are mathematical bandwidth quotients only. See the capacity constraint below.

| Decoder | M format | 1K B/token | 1K tok/s | 4K B/token | 4K tok/s | 32K B/token | 32K tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Kora v4 HL2 | Q4_0 | 112,605,388 | 795.7 / 8525.3 | 132,315,340 | 677.2 / 7255.4 | 316,274,892 | 283.3 / 3035.3 |
| Kora v4 HL2 | F16 | 358,065,436 | 250.2 / 2681.1 | 377,775,388 | 237.2 / 2541.2 | 561,734,940 | 159.5 / 1709.0 |
| Qwen3.5 | Q4_0 | 459,747,136 | 194.9 / 2088.1 | 497,495,872 | 180.1 / 1929.7 | 849,817,408 | 105.4 / 1129.7 |
| Qwen3.5 | F16 | 1,539,749,120 | 58.2 / 623.5 | 1,577,497,856 | 56.8 / 608.6 | 1,929,819,392 | 46.4 / 497.5 |
| Gemma 4 | Q4_0 | 1,312,726,368 | 68.3 / 731.3 | 1,356,766,560 | 66.0 / 707.6 | 1,767,808,352 | 50.7 / 543.0 |
| Gemma 4 | F16 | 4,589,471,232 | 19.5 / 209.2 | 4,633,511,424 | 19.3 / 207.2 | 5,044,553,216 | 17.8 / 190.3 |
| LFM2-350M | Q4_0 | 212,287,040 | 422.1 / 4522.2 | 250,035,776 | 358.3 / 3839.5 | 602,357,312 | 148.7 / 1593.7 |
| LFM2-350M | F16 | 721,765,376 | 124.1 / 1330.1 | 759,514,112 | 118.0 / 1264.0 | 1,111,835,648 | 80.6 / 863.4 |
| LFM2-700M | Q4_0 | 430,692,192 | 208.0 / 2229.0 | 468,440,928 | 191.3 / 2049.4 | 820,762,464 | 109.2 / 1169.6 |
| LFM2-700M | F16 | 1,497,882,624 | 59.8 / 640.9 | 1,535,631,360 | 58.3 / 625.2 | 1,887,952,896 | 47.5 / 508.5 |
| Ouro x4 | Q4_0 | 3,639,674,000 | 24.6 / 263.8 | 6,055,593,104 | 14.8 / 158.5 | 28,604,171,408 | 3.1 / 33.6 |
| Ouro x4 | F16 | 10,874,851,344 | 8.2 / 88.3 | 13,290,770,448 | 6.7 / 72.2 | 35,839,348,752 | 2.5 / 26.8 |
| Kora v5 P1 | Q4_0 | 84,298,528 | 1062.9 / 11388.1 | 97,717,024 | 916.9 / 9824.3 | 222,956,320 | 401.9 / 4305.8 |
| Kora v5 P1 | F16 | 253,591,408 | 353.3 / 3785.6 | 267,009,904 | 335.6 / 3595.4 | 392,249,200 | 228.4 / 2447.4 |
| Kora v5 P2 | Q4_0 | 122,505,088 | 731.4 / 7836.4 | 142,215,040 | 630.0 / 6750.3 | 326,174,592 | 274.7 / 2943.2 |
| Kora v5 P2 | F16 | 364,008,400 | 246.1 / 2637.3 | 383,718,352 | 233.5 / 2501.8 | 567,677,904 | 157.8 / 1691.1 |
| Kora v4 HL2 Arena | Q4_0 | 13,061,172 | 6860.0 / 73500.3 | 21,761,076 | 4117.4 / 44115.5 | 102,960,180 | 870.2 / 9324.0 |
| Kora v4 HL2 Arena | F16 | 32,892,324 | 2724.0 / 29186.1 | 41,592,228 | 2154.2 / 23081.2 | 122,791,332 | 729.7 / 7818.1 |
| Kora swap | Q4_0 | 110,764,092 | 808.9 / 8667.1 | 130,474,044 | 686.7 / 7357.8 | 314,433,596 | 285.0 / 3053.1 |
| Kora swap | F16 | 353,963,148 | 253.1 / 2712.1 | 373,673,100 | 239.8 / 2569.1 | 557,632,652 | 160.7 / 1721.6 |

**Capacity matters.** At 32K, Ouro's four independent sets of FP16 KV already use `786432*32768 = 25,769,803,776 B`, exactly 24 GiB before weights. Neither mode fits the 24 GiB card with this layout. A new offload or cache policy needs a different roofline. Gemma at 4K allocates `12*4*256*512 + 3*4*512*4096 = 31,457,280 B` of KV while consumers read 73,400,320 B. Replacing the read term with allocated capacity would credit reuse without a cache-residency argument.

**Measured reference.** [The native Phase 2 audit](../../../kora_rs_v27/README.md) reports **4,248.1 tok/s** for the trained 103M and **2,024.3 tok/s** for a **synthetic** 510M in Q4_0 at B1. The [underlying record](../../../kora_rs_v27/audit_kora_rs_v27_phase2.json) covers the earlier v2 topology. Six Rust threads used AVX-512 on a 9800X3D. A 64-token prompt and 16 output tokens warmed the process, followed by three intervals of 128 decode steps per lane. Their medians exclude loading and Q4 repacking. Fixed-input B1 was 4,067.0 and 1,635.2 tok/s respectively. These short-context numbers can exceed cold-stream estimates. The 65,578,368-byte pilot image is smaller than the processor's 96 MiB L3, and a 313,139,584-byte sparse image does not stream every expert per step. Neither measurement establishes v4/v5 speed or long-context quality.

## 3. PLE and Engram solve different lookup problems

### 3.1 Where information enters

The [Gemma 4 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py) packs a token's per-layer inputs together. Conceptually each layer has a table `[V,p]`, physically one row spans `L*p`. E2B stores `262144*35*256 = 2,348,810,240` PLE elements, or **4.375 GiB** at two bytes. A token fetches **17,920 B**. A projection of the input embedding, reshaping and normalization supplement this lookup. At each layer a learned gate from the hidden state modulates the slice, a projection returns it to model width and a normalized residual is added. Direct indexing has no address collisions among distinct vocabulary IDs. Address computation is O(1) per layer, the slice read is O(p) and the dense gate and return path cost O(dp). Equal token IDs still retrieve the same lexical row in different senses.

[SkipHashEngram in memory.rs](../../src/memory.rs) allocates `[4*bi,mem/4]` and `[4*tri,mem/4]`. It gathers eight salted rows once and concatenates them before the two injection sites at L1 and L10. Let a, b and x denote tokens at t-2, t-1 and t with the document-local missing-history sentinel from [DocumentLayout](../../src/layers.rs).

| Implementation | Table 0 slots 0 to 3 | Table 1 slots 0 to 3 | Write |
|---|---|---|---|
| Plain N2 | bx, bx, bx, ax | abx, abx, abx, ax | One scalar context/memory gate per site |
| V_Stack | bx, bx, bx, bx | bx, abx, abx, ax | Separate gates for the first five and last three slices |

The Python name `V3DualBandStatic` corresponds to `V3EngramParams`, `SkipHashEngram::lookup` and `inject_streams_v3_cached_amp` in Rust. Table 1's first slice is a bigram despite using the tri modulus. Current gate biases are -1.5 and -2.5. Table RMS and projection RMS are detached, and each stream receives a write scaled by its own RMS and `0.60*sigmoid(stream_scale)`. On a new document invalidate both lag IDs. Missing context is distinct from an in-document BOS token.

For two distinct tuples with uniform hashes into n buckets per slice, the pairwise collision probability is `1/n`. For N distinct tuples the expected number of occupied rows is `n*(1-(1-1/n)^N)`. At N=n it is about 1,942 of 3,072 on Arena or 41,427 of 65,536 on Flagship. Five independent bigram salts would reduce complete five-way aliasing to `n^-5` when both moduli equal n. Partial sharing and gradient interference remain, and the actual deterministic salts need empirical occupancy and frequency-weighted conflict counts. Shrinking the slice width at fixed n changes capacity per bucket while leaving the address function intact.

[SharedSemBank and SemanticReader](../../src/memory.rs) instead project the hidden state into two queries per head. The normalized axes `k1,k2` and 16-wide XOR code `u` score candidates. Shortlists of up to eight per axis produce up to 64 pairs. Reranking leaves four weighted values per head. V2 gates use per-head normalized reads, context and sharpness before a stream-scaled write. Its values can vary for the same token and N-gram. PLE cannot reproduce this conditional search merely by increasing the number of rows.

### 3.2 A budgeted three-site replacement

Keep the two dual-band sites and the original bucket counts. Halve mem from 256 to 128, so each slice has width 32. Drop both the semantic bank and its three readers. At their former physical indices use separate unigram slices of width p=32 on Arena and p=256 on Flagship. Pack as `E[input_rows,3,p]`. The trailing Arena BOS has a row. It remains absent from the output head. Limiting PLE to three sites keeps the lookup and projection budget near the original allocation. A 32-wide slice is one Q4 block or one 64-byte FP16 cache line. It relaxes the v4 preference for 64-wide operands. Measure the narrower projection on Vulkan.

For site j, let `h=0.6*s0+0.4*s1` after hidden routing and any same-layer static injection. Use the existing parameter-free RMS normalization `unit` with epsilon 1e-5. A proposed write is

```text
z   = unit(h)
u   = sigmoid(G_j z) * E[x,j,:]              G_j [p,d]
y   = O_j u / rho(O_j)                      O_j [d,p]
s_r = s_r + 0.60*sigmoid(a_jr)*rms(s_r)*y   r in {0,1}
rho(O) = sqrt(sum(O^2)/d + 1e-6)
```

Use no projection biases or learned norm gains. Initialize the table to unit row RMS, gate near zero logits, and stream logits at -2.5 for a small first write. The RMS factors are stop-gradient, mirroring V3. Execute once per physical site in the outer traversal. Positions are [3,6,9] on Arena and [3,7,10] on Flagship. For L10 use the post-Engram streams. The two projections are trainable while their addresses are known from the original token. Retain the pointer, value anchors, FFN, and expert schedule. Remove semantic load state and E2 loss with the last semantic reader. Keep HashGuard on hashed slices only. Give a direct table a sparse row optimizer without collision decay. A control arm with E2 disabled but the semantic path intact separates loss removal from lookup removal.

For the exact ledger, let A, n, k and v be semantic heads, side, key width and value width. Their tuples are (2,64,64,64) and (4,128,64,128). V is input rows. The terms follow `expected_full_counts` with the same two sites, two stream scales and three readers.

```text
hash(m)     = (bi+tri)*m
inject(m)   = 2*(2*d*m + 2*d + 2 + 2*m + 2)
bank        = A*(n*n*v + 2*n*k + 16*n)
readers     = 3*(d + 2*A*k*d + A + A*v*d + 2*A*v + d*A + 2*A + 2)
direct      = 3*V*p
direct_ctrl = 3*(2*d*p + 2)
```

| Parameter component | Arena25M | Flagship510M |
|---|---:|---:|
| Old hash(256) | 1,572,864 | 33,554,432 |
| Old inject(256) | 264,200 | 790,536 |
| Old bank | 542,720 | 8,462,336 |
| Old readers | 298,008 | 2,373,930 |
| **Old subtotal** | **2,677,792** | **45,181,234** |
| New hash(128) | 786,432 | 16,777,216 |
| New inject(128) | 132,616 | 396,808 |
| New direct | 1,572,960 | 25,165,824 |
| New direct_ctrl | 49,158 | 1,179,654 |
| **New subtotal** | **2,541,166** | **43,519,502** |
| **Change to both stored and census-active** | **-136,626** | **-1,661,732** |

| Same HL2 trunk | Arena stored | Arena active | Flagship stored | Flagship active |
|---|---:|---:|---:|---:|
| Current v4 | 25,379,517 | 13,189,821 | 529,078,855 | 163,387,975 |
| Proposed memory only | 25,242,891 | 13,053,195 | 527,417,123 | 161,726,243 |

At Flagship the replacement subtracts 2,359,296 semantic matrix elements and 393,216 static projection elements per token, and adds 1,179,648 direct projection elements. FP32 controls fall by 236,324, including repeated key reads. Sparse elements fall from 6,656 to 1,024. Hence the Q4 savings are `1,572,864*9/16 + 236,324*4 + 5,632*2 = 1,841,296 B`. A smaller host table does not imply a proportional decrease in decode time.

### 3.3 Storage and host transfers

Use FP16 rows on the host for both new tables. Keep projections on the compute device. The layout below excludes headers, page tables, allocator overhead and training state.

| Payload | Arena | Flagship |
|---|---:|---:|
| Unigram table, B | 3,145,920 | 50,331,648 |
| Two hash tables combined, B | 1,572,864 | 33,554,432 |
| Total resident host bytes | 4,718,784 | 83,886,080 |
| Total host MiB | 4.500183 | 80 |
| One token, direct + eight slices, B | 192 + 512 = 704 | 1,536 + 512 = 2,048 |
| One 1,024-token gather, B before deduplication | 720,896 | 2,097,152 |
| Two such staging buffers, B per side | 1,441,792 | 4,194,304 |
| FP32 weight, gradient and two FP32 moments if dense, B | 37,750,272 | 671,088,640 |

With 64-byte alignment, a CPU needs three or 24 lines for the direct row and eight lines for eight independent slices. At a hypothetical 2,000 tokens/s Flagship payload needs 4,096,000 B/s. On a GPU, synchronization latency for nine separate lookups could dominate. Compute all eight addresses at token admission, gather on the CPU, and transfer one contiguous packet with a completion event before L1. Only known input IDs can be prefetched without speculation. Double-buffer prompt tiles, and keep a small hot set device-resident if timing shows a stall. Maintain coherent versions if updates occur during training.

[DeepSeek Engram](https://arxiv.org/abs/2601.07372) provides a precedent for deterministic host prefetch. NVMe is a separate proposal for cold backing. With 4 KiB pages a cold Flagship row can span two pages and each of the eight slices can hit a different page. Ten page reads cost up to 40,960 B before filesystem read-ahead, 20 times the useful data. Keep these small tables resident in RAM on a CPU. For GPU deployment, try fully resident tables first and measure offload only where the saved capacity is needed. A memory map alone gives no latency guarantee.

## 4. Two low-level changes with different cost profiles

### 4.1 Zero-centered RMSNorm

[Qwen3.5](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) and [Gemma 3](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma3/modeling_gemma3.py) provide examples of residual gains stored around zero. Check the actual layer class. Qwen's gated recurrent norm is separate, and the [Gemma 4 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py) initializes scaled RMSNorm weights at one.

For a width n and FP32 master residual w, use

```text
r = (sum(x_i^2)/n + 1e-5)^(-1/2)
gamma_i = 1 + w_i,     w_i(initial) = 0
y_i = gamma_i * x_i * r
dw_i = sum_rows(dy_i * x_i * r)
dx_i = r * gamma_i * dy_i - x_i * r^3/n * sum_j(dy_j * gamma_j * x_j)
```

An AdamW update of size eta, decay lambda and normalized gradient u gives `gamma' = (1-eta*lambda)*gamma - eta*u` in ordinary coordinates. With w as the parameter the equivalent update is `gamma' = 1 + (1-eta*lambda)*(gamma-1) - eta*u`. At zero gradients and positive decay, repeated updates pull gamma toward zero or one respectively. For example, with eta=0.001 and lambda=0.01 a unit ordinary gain becomes 0.99999 in one decay-only step, whereas w=0 remains zero.

**The existing optimizer already disables decay here.** [Optim510M](../../src/optim_kora.rs) assigns pre, post, qn, kn, final and semantic RMSNorm gains to the AdamW `scalar` group with multiplier 1.0 and `wd=0.0`. With the same moments both parameterizations have identical exact-arithmetic updates at this setting. The isolated experiment keeps that policy, then optionally tests a separate norm-only decay group. Changing all scalar controls would confound the result.

Near one, the next larger BF16 number is `1+2^-7`. A residual of `2^-10` vanishes if folded into a BF16 gain first, while storing w itself preserves this power of two. Form `1+w` and multiply in FP32 before casting the result. Kora already retains FP32 masters and sensitive reductions, so any improvement from the change needs evidence. Cancellation near w=-1 and rounding of converted checkpoints still deserve parity coverage.

**Implementation plan.** In [layers.rs](../../src/layers.rs), preserve the 3D/4D dispatch and implement the same effective gain on Flex. Use a compile-time mode in [kernels.rs](../../src/kernels.rs) at `rms_norm_fwd_kernel` and both gamma reads in `rms_norm_bwd_x_kernel`. Keep `rms_norm_bwd_g_stage1_kernel` unchanged. Pass the mode through the backward checkpoint. No extra launch, tensor, or parameter is needed. Training still pays a register add where it cannot be folded. For inference fold the gain once at export or load, which removes even that add. Translate `w=gamma-1` exactly once on import, keep Adam moments and version the convention. Leave unit RMS, fixed folded-norm tails, V2 read scales, pointer gains and mHC controls alone unless migrated separately.

### 4.2 Canon4 versus the LFM2 mixer

In [CanonConv](../../src/layers.rs) the four tap vectors start at `[1,0,0,0]` per channel. A lag is legal only if `rel >= lag`. Each of the two branches reads the two streams via mHC2, applies its norm and Canon4, and writes the attention or FFN result using mHC2. The two `[2d,4]` control maps operate in FP32. Orthogonal mode rotates the streams by `(pi/2)*tanh(m_raw/2)` before adding the weighted delta. A prefilter and an entire mixer occupy different positions.

The [LFM2 short convolution](https://github.com/huggingface/transformers/blob/main/src/transformers/models/lfm2/modeling_lfm2.py) computes `(B,C,x)=in_proj(h)` then `out_proj(C * DWConv3(B * x))`. The two factors are multiplicative, with no mandatory sigmoid in that implementation. The temporal ring holds the prior two products B*x. Reset it on BOS. A full-width block has `4d^2+3d` parameters without biases, compared with `4d` per Canon branch.

| Per branch | Arena d=256 | Flagship d=768 |
|---|---:|---:|
| Canon4 taps / FP32 history bytes | 1,024 / 3,072 | 3,072 / 9,216 |
| Full double-gated mixer / FP32 history bytes | 262,912 / 2,048 | 2,361,600 / 6,144 |
| Parameters added if replacing only Canon0 | 261,888 | 2,358,528 |
| Q4 read bytes added per visit including shorter history | 145,408 | 1,320,960 |
| F16 read bytes added per visit | 522,240 | 4,712,448 |

Dropping that mixer onto every attention prefilter saves no KV scans. A cheaper ablation keeps the four taps and defines `B=1+b*h` and `C=1+c*h` with channel-wise zero-initialized vectors. It adds 2d FP32 scalars and stores the gated history at unchanged size. It starts as exactly the original filter. A Vulkan implementation should compute the lagged products from masked source rows in the existing tile and use an ordered reduction in backward. A CPU implementation stores each product once. Test register pressure and numerical parity before a long run.

**Alternative that can save traffic.** Replace the first global mixer at L3 together with Canon0. Preserve mHC, pre-norm, the second branch and a d-to-g value projection for the L3 value anchor. Compute that anchor from the normalized input with the original value interpolation. Repeating the block uses the same tied parameters without replacing the first-pass anchor. This changes the input to the value projection, so retraining is essential. Retain the same projection on repeat in the following conservative model. Remove Q/K gains and the original output gate. For a single visit the extra fixed bytes before eliminating a scan are

```text
delta_M = 4*d*d + d*g - 2*d*(d+g)
delta_F = 3*d - (4*d + 128 + d*H)
delta_X = -4*d
delta_R(T) = b*delta_M + 4*delta_F + delta_X - 4*g*T
```

| L3 substitution | More stored and active parameters | Fixed Q4 / F16 bytes | Saved bytes per position | First integer T giving lower reads, Q4 / F16 |
|---|---:|---:|---:|---:|
| Arena | 96,896 | 48,640 / 189,952 | 512 | 96 / 372 |
| Flagship | 972,928 | 509,440 / 1,922,560 | 1,024 | 498 / 1,878 |

L3 occurs twice in HL2, so the traffic change doubles while parameters stay tied. With 4K Flagship Q4 this saves `2*(4194304-509440) = 7,369,728 B`. Removing a recurrent layer instead saves a fixed matrix-state read, with no linear T benefit. The L3 trial conflicts with the L3 KV producer in section 6. Run it independently or redesign the sharing map. For each trial record median and p95 decode latency, TTFT, process memory, original bytes/s, Mix and long-range retrieval BPB. Prefer the least latency at a fixed BPB tolerance. A byte crossover alone cannot prove speed or retention of long-context quality.

## 5. KTDL0001 and decoupled Top-K distillation

### 5.1 What transfers across models

The [LFM2 report, section 3.3 and Appendix A](https://arxiv.org/html/2511.23404v1) describes pretraining with an internal LFM1-7B teacher, K=32, matching the probability of the teacher set and tempering the conditional distribution inside that set. A label supplies one next token. A teacher also supplies relative preferences among plausible identifiers, words and syntactic continuations, plus evidence that the preferred set is incomplete. This can improve sample efficiency without adding a decoder layer.

[Gemma 3](https://arxiv.org/html/2503.19786v1) documents distillation. The [Gemma 4 report](https://arxiv.org/html/2607.02770v1) does not establish that E2B used the same LFM2 loss. A claim of quality equivalent to a model two or three times larger is task-dependent. Architecture, token budget, curation, tokenizer and post-training all affect it. Do not assign a multiplier to distillation alone. Measure the effect on Kora against a CE-only student at equal tokens and separately at equal wall time, including target production when appropriate.

**Compatibility is an input contract.** The teacher must assign logits on exactly the student's output events given exactly the same input IDs, document starts, prefix truncation and causal positions. Use a stronger frozen teacher with the same tokenizer and output mapping, or train an explicitly validated teacher head on that mapping. A Qwen, Gemma or LFM token ID cannot simply be cast to a Kora ID. A 32,768-row Flagship cannot directly teach the 16,384-way Arena head either. Equal token strings do not solve differing segmentations. Reject cross-tokenizer shards. Independent text generation and retokenization would be a different supervision method.

The teacher runs once offline or in a separate upstream service. Student processes never load teacher weights and consume only verified chunks. This gives **zero teacher-model VRAM on the student**. Teacher production still costs compute. Persist its identity, training-data provenance, generation settings and actual cost. Generate only for training splits and exclude held-out text.

### 5.2 Binary wire contract

This is a proposed immutable little-endian shard. It uses no implicit padding, no native Rust struct layout, and no global compression framing. Header size is 256 bytes. All hashes are raw 32-byte SHA-256 digests. The version is in the ASCII magic. Unsupported fields fail closed.

| Byte range, end excluded | Type | Meaning |
|---|---|---|
| 0..8 | bytes[8] | `KTDL0001` |
| 8..10 | u16 | Header bytes, 256 |
| 10..12 | u16 | K, exactly 32 or 64 |
| 12..13 | u8 | Codec 1 for unsigned Q8 logit gaps, 2 for IEEE binary16 gaps |
| 13..14 | u8 | Flags, zero in this version |
| 14..16 | u16 | Record stride R, `4+3*K` or `4+4*K` |
| 16..32 | 4 u32 | Input rows, output rows, BOS ID, teacher/student causal window |
| 32..48 | 2 u64 | First global valid-target ordinal and count N |
| 48..52 | f32 | Positive gap step for Q8, e.g. 0.125. Exactly 0 for F16 |
| 52..56 | u32 | Order code 1, canonical packed rows and then increasing column |
| 56..64 | u64 | Payload size N*R, checked arithmetic |
| 64..96 | bytes[32] | Digest of the agreed tokenizer bundle including specials and output mapping |
| 96..128 | bytes[32] | Digest of immutable teacher manifest including checkpoint, head and inference settings |
| 128..160 | bytes[32] | Digest of the causal layout stream defined below |
| 160..192 | bytes[32] | Digest of the pinned dataset and split manifest |
| 192..224 | bytes[32] | Digest of exactly the N*R payload bytes |
| 224..256 | bytes[32] | Digest of header bytes [0,224) |
| 256..EOF | N records | Exact file length `256 + N*R` |

Hash the exact pinned manifest/bundle bytes. For the layout hash, serialize each owned packed row as little-endian `row_id:u64, length:u32` then one `input:u32, target:u32, rel:u32, valid:u8` for **every** column including masks. Use complete packed rows per shard. Require causal reset at each row start, the same history sentinel and the same BOS rule as `DocumentLayout`. The valid byte encodes `layout.valid_f && 0 <= target < output_rows`. It masks a BOS **target**. A BOS input predicting the first real token is valid. For the Flagship head BOS is still one of the model's output logits. Keep exactly the same support for the teacher partition. For Arena the trailing BOS row is input only.

Consume one record per valid target in row-major order. Find the offset as `256 + (ordinal-first)*R` via row prefix counts built from the same layout. Shuffle packed row references together with their valid ordinals. Checkpoint the shard digest and sampler position. Retries reuse their original records. No record is consumed for padding. Reject gaps, overlapping ordinal ranges, changed packing, invalid lengths or stale digests before using a shard. For a live stream, buffer and authenticate bounded complete shards ahead of use against a trusted manifest. A digest alone does not authenticate a publisher.

For each valid position the teacher selects the K largest finite logits in the full output distribution, breaking ties by smaller ID. Denote the selected set by S, the raw logits by t and the maximum by m. Write records in rank order before quantization.

| Relative bytes | Type | Field |
|---|---|---|
| 0..4 | f32 | `r = LSE(t outside S) - LSE(t in S)` at temperature 1, computed before quantization |
| 4..4+2K | u16[K] | Distinct output token IDs with `id < output_rows <= 65536` |
| 4+2K..R | u8[K] or f16[K] | Gaps `m-t_i` for those IDs in identical order |

The residual is the tail versus head log partition ratio. It preserves the binary mass without storing the absolute maximum. Compute both partitions stably, preferably in a higher-precision offline reduction. This avoids subtracting two nearly equal linear-space probabilities. Allow `r=-infinity` only for exact zero tail, reject NaN and positive infinity. Require at least K finite teacher entries and `K < output_rows`. Reject bad IDs, repeats, nonmonotone gaps, nonzero first gap, nonfinite gaps or malformed support. Encode Q8 with `round_ties_even(gap/step)` and a file-wide step. A 0.125 step covers 0 through 31.875 and has absolute error at most 0.0625 in range. Reject overflow and regenerate that shard with a wider step or F16. Never silently clip. The decoder uses `t_hat_i = -decoded_gap_i`. The missing additive constant cancels. The binary mass remains accurate to the stored residual even if conditional gaps round.

### 5.3 Disk math and streaming cost

[The normalized 1 GiB view](../../src/eval.rs) contains exactly **263,395,946 valid targets** for the selected Arena stream. [Paper 12](12_arena25m_v31_v40_experiment_playbook.md) distinguishes these from 263,618,560 attempted positions. Sizes here include one header, no index or outer compressor. For S shards add `256*(S-1)` to the byte totals.

| K and codec | R B | 1,000,000,000 targets, B | GiB | 263,395,946 targets, B | GiB |
|---|---:|---:|---:|---:|---:|
| 32 Q8 | 100 | 100,000,000,256 | 93.132 | 26,339,594,856 | 24.531 |
| 32 F16 | 132 | 132,000,000,256 | 122.935 | 34,768,265,128 | 32.380 |
| 64 Q8 | 196 | 196,000,000,256 | 182.539 | 51,625,605,672 | 48.080 |
| 64 F16 | 260 | 260,000,000,256 | 242.144 | 68,482,946,216 | 63.780 |

The smallest fixed record already needs 64 B for IDs and 32 B for gaps before the residual. Only 32 Q8 meets a 25 GiB target on this full stream. Reaching 10 GiB requires about 2.45x further compression or lower coverage. An external independently indexed compressor may help, but its ratio depends on the corpus. Report measured compressed bytes, decompression time and index cost if tried. At an illustrative 50,000 valid targets/s the 32 Q8 stream needs 5 MB/s. A 1,024-target chunk needs 102,400 B, or 204,800 B for two raw staging slots. Initial experiments should compare Q8 and F16 on identical teacher outputs before scaling up.

### 5.4 Loss and exact gradients

Use natural logs. For a valid row let z be the student's tied-head **base** logits, `p=softmax(z)`, `Z=LSE(z)`. S always comes from the teacher. Compute

```text
A = sigmoid(-r)                         teacher set mass
u = LSE(z on S), v = LSE(z outside S)
B = sigmoid(u-v)                        student set mass
q = softmax(t_hat on S / tau)
s = softmax(z on S / tau)
D = KL(Bern(A) || Bern(B)) + A * tau^2 * KL(q || s)
```

Here tau is finite and positive. The binary term uses temperature one. At tau=1 the chain rule for the unquantized distributions writes the full forward KL as D plus `(1-A)*KL(teacher_tail_conditional || student_tail_conditional)`. The missing term is nonnegative, so the exact untempered coarsening is a lower bound. Quantization perturbs the conditional target. At other temperatures this is the decoupled surrogate from LFM2. A single residual cannot reconstruct a newly tempered full tail. Renormalizing the teacher to mass one on S would remove the tail calibration signal.

For a stable binary KL use log-sigmoids of `u-v` and `-r`, with `0 log 0 = 0`. Avoid `log(1-B)` and division by a tiny complement. Compute the complement LSE directly using a membership mask. Differentiating the binary term with respect to `u-v` yields `B-A`. Differentiating the conditional term cancels one factor of tau. Thus

```text
dD/dz_i = (B-A)*exp(z_i-u) + A*tau*(s_i-q_i)    for i in S
dD/dz_i = (A-B)*exp(z_i-v)                       otherwise
```

Both contributions sum to zero over V. The unobserved tail receives a mass correction distributed according to the student's own tail. Even when the true label is outside S, supervised CE still teaches its identity. Reject nonfinite valid student logits and select a stable fallback if the complement has no finite student entry.

**Couple to DualCopyDoc only through the base logits and shared trunk.** In [copy.rs](../../src/copy.rs) and [the fused CE kernel](../../src/kernels_ce.rs) let e be the pointer enabled flag, m the target copy mass and a the configured base anchor, zero if the pointer is absent. Write

```text
guard = stopgrad((clamp(max(z)-Z,-12,0)+3)/3)
g     = pre_gate + guard_weight*guard
l     = sigmoid(g)
m_eff = 0 if m <= 0 else max(m,1e-30)
P_y   = (1-l)*p_y + l*m_eff
Lmix  = (1-e)*(-log p_y) + e*(-log P_y)
Lrow  = Lmix + a*(-log p_y) + z_loss*Z^2 + lambda_kd*D
L     = sum(valid*Lrow) / max(1,sum(valid))
```

Use stable log-add-exp for the enabled mixture. The v4 defaults are `a=0.08` and `z_loss=1e-4`. Other model losses, including E2 when present, stay on their original paths. Choose a nonnegative KD weight and retain the original absolute supervised coefficients. The additive objective avoids implicitly shrinking the copy gradients.

Define `b=(1-l)*p_y/P_y` and `c=l*m_eff/P_y` as the enabled posterior responsibilities. Use `b=1,c=0` for zero mass. Before masking and reduction the gradients are

```text
w         = 1-e + e*b + a
dz_i      = (w+2*z_loss*Z)*p_i - w*I[i=y] + lambda_kd*dD/dz_i
dpre_gate = e*(b*l - c*(1-l))
dguard_w  = dpre_gate*guard
dm        = -e*c/m if m >= 1e-30 else 0
```

The pointer-disabled path uses `e=0`. With an attached but disabled pointer the anchor still applies. There is no gradient through the guard statistic and no direct KD derivative for m, g, Witness or the V5 verifier. The trunk can still shift their inputs. Track base and mixture BPB separately, mean gate by repeat distance, gate calibration against posterior copy responsibility, copy precision on exact repeats, and false-copy mass on nonrepeats. A base gain accompanied by worse mixture BPB or unstable confidence is a failed integration.

### 5.5 Integrate without a teacher vocabulary tensor

1. **Data and replay.** Thread one immutable shard reference and the packed row map through [train.rs](../../src/train.rs), including both analytical CE call sites and the closure passed to [rematerialization](../../src/remat.rs). Resolve valid ordinals on the host. Keep compressed chunks in a bounded queue. Never advance on a backward recomputation. In strict mode require a valid record for every valid training label. Keep the existing no-teacher path for evaluation, disabled KD and genuine CE controls.
2. **Reference path.** Extend `copy_ce_loss_and_grads_chunked` with optional chunk access and separate KD metrics. Mirror the formula in the differentiable `chunked_copy_ce` reference. Slice the tied head to `output_vocab` first. Mask ignored hidden rows before the projection. For C=ce_chunk, compute only student `[C,V]` logits. Decode the current `[C,K]` packet and construct a local selected-ID mask. Accumulate binary and conditional sums in FP32. Keep `mix_nll` and `base_nll` comparable to existing reports.
3. **Fused path.** Specialize `fused_copy_ce_chunk_scaled_cube` and its base-only and pointer kernels for K=32/64. A workgroup owns a row. The existing pointer kernel uses ten storage bindings, so pack per-row metadata and teacher bytes in a single typed word buffer or dispatch a separate preparation kernel when binding limits require it. A convenient device layout uses one u32 per ID/gap pair, with the low 16 bits for the ID and the upper 16 bits for the gap, plus one f32 residual per row. Convert the compact disk layout during staging.
4. **Pass 1.** Build a shared bitset of `ceil(V/32)` u32 words, 2,048 B for Arena or 4,096 B for Flagship. Clear, synchronize, and set with integer atomic OR or unique word owners. Distinct IDs can share a word. Gather K selected student logits, recover teacher gaps and compute u, conditional log normalizers and D's conditional part. In the 256-lane full scan keep the original all-class online max/sum and a second max/sum for the complement. Use a neutral empty reduction and uniform barriers. Lane zero computes untempered mass, the original guard and mixture scalars, and the extra row metric. A second 256-lane FP32 max/sum pair adds 2,048 B to the original 2,080 B shared reduction before membership and K scratch.
5. **Pass 2.** Stage selected IDs and their FP32 gradient corrections in shared memory sorted by ID. Each lane handles its normal vocabulary columns. For a set bit, recover its index by a binary search among the K sorted IDs or a bitset word prefix plus popcount. For a clear bit use the stable tail formula. Add the KD correction to the original derivative **before** the final output scaling and cast. This avoids an extra full-vocabulary scatter, teacher tensor or floating-point atomic. Zero masked outputs and metrics without touching uninitialized packets.
6. **Backward.** Preserve `logit_scale=16` on the path using `h/16`, use true unscaled z in both KL terms, and apply `loss_scale/denom` once. FP32 uses the existing `out_scale` inside the kernel. Half precision keeps unit-scale derivatives for GEMMs, multiplies the embedding update by 16 to undo the hidden prescale, then scales accumulated `dh` and `demb_lm` in FP32. Preserve the existing pointer scaling. KD changes the previous CE derivative range assumption. Check saturation, underflow, finite reductions and fallback to FP32 for sensitive rows or runs. Merge the head gradient with the tied input embedding gradient as before.

The original shorthand O(ce_chunk) fixes V. More explicitly the student vocabulary workspace is O(CV), KD staging O(CK), and the workgroup membership scratch O(V/32) words. Model gradients and the retained hidden/row gradients have separate O(Vd) and O(BTd) terms. For C=1,024, V=32,768 one half-precision student logit buffer alone costs 64 MiB. A packed K=32 device packet is 135,168 B. There is **no [B,T,V] teacher tensor** and no second vocabulary-scale KD gradient buffer. Profile decompression, gathers, mask construction and the extra reduction before tuning C. Do not infer end-to-end throughput from disk bandwidth alone.

## 6. KORA2 v3 and a native execution contract

### 6.1 Preserve the container, change the graph version

The existing [Burn exporter](../../src/kora2_export.rs) emits KORA2 v2 and explicitly rejects V_Stack. The [native reader](../../../kora_rs_v27/src/format.rs) accepts version 2 with `kora-v2.7-relu2` or `kora-v2.7plus-relu2` and a tied `emb.weight`. The [native weight plan](../../../kora_rs_v27/src/weights.rs) expects a K/V projection in every layer and a mandatory bank. None of those checks constitutes v4 support. Add a distinct v3 parser and exporter. Leave v2 validation and output unchanged, with explicit rejection of graphs that cannot be represented.

Retain the little-endian 64-byte `<8sIIQQ32s` prefix. The following offsets are absolute.

| Offset | Type | v3 value |
|---:|---|---|
| 0 | 8 bytes | `4b 4f 52 41 32 00 00 00`, unchanged KORA2 magic |
| 8 | u32 | 3 |
| 12 | u32 | H, exact UTF-8 JSON byte length, no terminator |
| 16 | u64 | `base=align64(64+H)` |
| 24 | u64 | Exact total image bytes, multiple of 64 |
| 32 | 32 bytes | SHA-256 of every byte from offset 64 to EOF, including gaps |

Place JSON at offset 64. Use deterministic key ordering, no duplicate keys, finite numbers, zero-filled alignment gaps and no hidden data trailers. Keep the 4 MiB header and 8 GiB image limits for this profile. Use the existing `tensors` map with `dtype`, `shape`, `offset` relative to base, `nbytes` and eight hex digits of `crc32` over the tensor including its internal padding. Place tensors in ascending name order, align starts to 64 bytes, and reject overlapping, missing, unused or out-of-range intervals with checked arithmetic. Preserve transposed on-disk linear order [out,in] and expert order [expert,out,in]. A shared tensor has one descriptor. The graph references an owner, never a duplicate offset.

For a tensor with r flattened output rows and n columns, `B=r*ceil(n/32)`. Preserve v2 Q4_0 exactly.

1. Zero-pad only the last partial block of each row. Select the signed extremum e of largest magnitude, choosing the minimum on ties. Encode `s=round_binary16(-e/8)`. Reject nonfinite input or scale. Use the **stored** scale expanded to FP32 as denominator, substituting 1 only when it is zero.
2. Encode `q_i=clamp(round_ties_even(x_i/denom),-8,7)+8`. The first 16 values occupy low nibbles and the next 16 high nibbles of the same 16 bytes. Decode as `s*(q_i-8)`.
3. Put B packed blocks first. Start the little-endian FP16 scale plane at `align64(16*B)` within the tensor. Exact descriptor size is `align64(16*B)+2*B` bytes. The next tensor's alignment is outside this CRC. For `[768,768]` this gives 18,432 blocks and 331,776 B. A 33-column row needs two blocks even when the next row is adjacent.
4. Retain the FP32, BF16 and Q8_0 definitions. Add `F16` as raw row-major binary16, exactly `2*product(shape)` bytes with round-to-nearest-even conversion. The proposed edge profile puts large projections in the selected mode, lookups in F16, and controls and decay in FP32 as in section 2. A reference image can instead carry all tensors in FP32.

### 6.2 Explicit graph and tensor inventory

Keep `format="KORA2"`, `version=3`, `architecture="kora-edge-v3"`, `source`, `mode`, `tied_output="emb.weight"`, `counts`, mandatory tokenizer digest, token conventions, `topology`, RoPE, expert, depth, mHC, pointer and hash metadata. Retain the v2 topology fields for widths, context, sites and special IDs. `vocab_size` means output rows and `embedding_rows` means input rows. Set `missing_history=embedding_rows`. Reject draft heads in the first v3 profile, `has_mtp=false`, `has_flash=false`, `mtp_width=0` and `koraflash=null`. No KTDL file is required for inference.

Add this required `graph` object. This example specifies the Flagship v5 model in the tables. The JSON is the new object only.

```json
{
  "profile": "edge1",
  "mixers": ["kda","kda","kda","gqa","kda","kda","kda","gqa","kda","kda","kda","gqa","kda","gqa"],
  "kv_owner": [-1,-1,-1,3,-1,-1,-1,3,-1,-1,-1,11,-1,11],
  "kv_dtype": "F16",
  "state_dtype": "FP32",
  "state_order": "group_value_key",
  "loop": {"start":3,"end":11,"passes":2,"halt":"cdf","threshold":0.9,"skip":"freeze_mask_zero"},
  "norm": "effective_gain",
  "mhc": "so2",
  "relu2_cap": 16,
  "depth": "past_only_v4",
  "value_anchors": [0,3,6],
  "static": "dual_band_5_2_1",
  "semantic": "none",
  "ple": {"sites":[3,7,10],"width":256},
  "pointer": "dual_witness_v5"
}
```

Use JSON integers for dimensions and IDs, arrays in layer or site order, booleans for switches and finite numbers parsed to FP32 for thresholds. Reject unknown required modes, incorrect array lengths or contradictory legacy fields. Derive block order from `depth_route, static, ple, attention, feed_forward` for this variant. When PLE is null, use `semantic` in that slot if present. A v4 HL2 reference uses `delta` for recurrent entries, each GQA as its own owner, `halt="fixed"`, no threshold, `skip="none"`, `semantic="latin_xor_v2"` and `ple=null`. A one-pass graph omits cue and halt tensors. Allow a v4.5 graph to change one feature at a time. This profile defines no joint PLE and semantic read. The scalar and channel gate forms use one explicit mixer tag per layer. Section 6.6 defines an additional rank-32 form. Encode norm weights as effective gains on disk and fold any centered weights once in the exporter.

Write `engram.types` in exact order `[bi,bi,bi,bi,bi,tri,tri,skip2]` with all eight existing salt/multiplier/mix triples and both original moduli. Retain the split-half 50% global pRoPE, document-relative positions, `theta` from the preset, RMS epsilon 1e-5, original backout anchors, raw top-2 mixing and selection-only expert bias. Preserve both Canon branches at all sites. Set `sem_sites=[]` and all semantic-only dimensions and coefficients to zero if the bank is absent. Make validation conditional before any dimension products. Use `engram_slice=32` for the compressed path or 64 for HL2.

Keep the unchanged v2 names for the tied head, Q/output and FFN matrices, expert weights and selection biases, mHC projections, norm gains, Canon taps, depth query/identity, output gate, backout and original pointer terms. The following is the **delta to the tensor dictionary**. Here i is a physical layer, j a zero-based site ordinal, `a_i` is the prior value-anchor count and m is the per-table feature width. New controls are FP32 unless explicitly stated.

| Tensor key or family | Required shape and condition |
|---|---|
| `layers.i.delta_alpha.weight`, `layers.i.delta_alpha_bias` | [D,d], [D] for a single dense gate map. D=G for `delta` or 64G for `kda`, row `64*group+key` for the latter. |
| `layers.i.delta_beta.weight` | [G,d] on recurrent layers. The subtraction of log 3 is fixed. No serialized beta bias. |
| `layers.i.kv.weight`, `layers.i.kn.weight` | [2g,d] in matrix mode, [64] FP32 on recurrent layers and GQA owners. Both absent on shared consumers. Keep `qn.weight` on all layers. |
| `depth.i.value_logits`, `depth.i.value_anchor_logits` | [G] for i>0 with local V, plus [G,a_i] when `a_i>=2`. Both absent on consumers. Hidden depth routing remains. |
| `loop_embed`, `loop.halt.weight`, `loop.halt.bias` | [d] when passes>1. [1,d] and [1] only for CDF halting, shared across eligible passes. |
| `memory.tables.0.weight`, `memory.tables.1.weight` | [4*bi,m/4] and [4*tri,m/4], lookup dtype. Keep `memory.out.j.weight` [d,2m] in matrix mode. |
| `memory.v3.band_gates.j.weight` and `.bias` | [2,d], [2]. Replace the old `memory.gates.j` family. |
| `memory.v3.gate_m`, `memory.v3.stream_scale` | [site_count,2m], [site_count,2]. Cache the two-table RMS and one output RMS per site from the decoded image at load. |
| `ple.table` | [embedding_rows,3,p] in F16 or reference FP32. The three contiguous slices are ordered by `ple.sites`. Absent when PLE is null. |
| `ple.j.gate.weight`, `ple.j.out.weight`, `ple.j.stream_scale` | [p,d], [d,p] in matrix mode, [2] FP32. Apply section 3 and cache the projection RMS. |
| `bank.*` and `semantic.i.*` | Absent with `semantic="none"`. With LatinXOR retain k1, k2, u, values, pre, query, log_tau, b1, b2 and out. Replace base read/gate with `semantic.i.v2.` fields `read_w[A,v]`, `gate_ctx.weight[A,d]`, `gate_r[A,v]`, `w_sharp[A]`, `gate_b[A]` and `stream_scale[2]`. No joint b2d bias in this profile. |
| `pointer.v5.` fields | `w_ver[2,32]`, `w_agr[32]`, `v_gate[2]`, `v_mix[2]` and `v_agr_gate[1]`, totaling 101 parameters. Keep both Witness paths and the detached-confidence convention. |

Optional serialized runtime state would need its own version and binding to the model digest, tokenizer, exact document prefix and exit policy. This proposal stores **weights only**. Never restore stale KV, recurrent matrices or table caches from an unrelated image.

### 6.3 State semantics for KDA, sharing and real exits

**Recurrence.** [The existing DeltaNet equations](../../src/kernels_deltanet.rs) store `S[dv,dk]`. Keep the [cached attention](../../src/kv_cache.rs) ordering of Q/K RMS, SiLU, L2 normalization with a 1e-6 floor and mixed values before update. No rotary phase is applied to the delta path. Use the following channel-wise variant inspired by [Kimi Delta Attention](https://arxiv.org/abs/2510.26692). This defines Kora's exact operator for v3 interoperability.

```text
alpha = sigmoid(W_alpha z + b_alpha)        broadcast over value rows
beta  = 2*sigmoid(W_beta z - log(3))        one scalar per group
R     = zero on BOS or first row, else S * diag(alpha)
u     = beta * (v - R k)
S     = R + outer(u,k)
o_h   = S q_h                               queries belonging to the group
```

For scalar decay substitute one repeated alpha per group. Multiplying on the right decays key columns. Broadcast a v4 scalar projection and bias into 64 identical rows to initialize a channel model with the same operator. Reset by clearing state before prediction, still write the current token, and share the new state across that group's query heads. A group costs `64*64*4 = 16,384 B` independent of context. Updated state must also be written, even though the read-only table omits writes.

**KV ownership.** A recurrent layer has owner -1. A global producer points to itself. A consumer points directly to an earlier producer of matching shape, phase, window, precision and execution scope. Reject chains, cycles and forward references. L7 reads L3 within the same pass, L13 reads L11 outside the repeated core. Each producer appends rotated K and already mixed V once. Consumers compute Q, normalize, rotate at the current document position, attend and apply their own output gate and projection. They neither append nor remix V. The first-pass value-anchor sources remain L0, L3 and L6. Do not silently convert a trained independent KV path by discarding projections. Train or adapt the sharing topology and re-evaluate.

**Halting.** Use `h=unit(0.6*s0+0.4*s1)` after each nonfinal core pass. Compute `p_j=sigmoid(w*h+b)`, `survival_0=1` and `survival_j=survival_(j-1)*(1-p_j)`. For thresholds below one, exit when `1-survival_j >= threshold` or at the pass cap. Accumulate FP32 log survival using `-softplus(gate_logit)` and compare with `log1p(-threshold)`. Reserve threshold one for forced full depth to avoid premature stops on rounded probabilities. For dense gate training, weight the per-pass candidate losses by `survival_(j-1)*p_j` and give remaining mass to the last pass. Use the same outer tail and pointer definition for each candidate and commit one selected state. Untested soft routing and sparse hard routing can disagree. Include a hard-schedule adaptation and replay phase before accepting latency claims.

`freeze_mask_zero` gives a skipped deeper pass defined behavior when a later token re-enters it. Keep the skipped recurrent matrix unchanged, append no KV and preserve the true document-relative positions of retained keys. Advance each skipped Canon ring by one **zero** with its validity flag clear. Mask holes by compact per-pass indices or an explicit validity map. Inactive ticks contribute no cue or block update. On re-entry compute with the current absolute within-document position and the actual available history. The primary pass, outer tail and pointer advance once per input token. On BOS clear every pass, including dormant passes, both N-gram lags, all live lengths, previous pointer key and Witness rows. Multi-token prefill must replay the same decisions in causal order. A skipped pass cannot be reconstructed by reading pass-one state. Disable speculative execution until rollback includes all these objects.

### 6.4 What the v5 numbers buy

Start with the Flagship memory-only swap in section 3. Dense channel decay adds `10*(256-4)*(768+1) = 1,937,880` parameters. One biased halt projection adds 769. Removing the two consumer KV maps, K gains and value logits removes `2*(2*256*768+64+4+12) = 786,592`. This gives **528,569,180 stored and 162,878,300 census-active**. Experts, the pass cue and weight tying stay unchanged. These design counts describe the candidate before training.

From the swap ledger at two passes, remove three KV matrix **visits** at 393,216 elements each, and 80 FP32 gains/logits per visit. Add `16*252*769` FP32 channel controls and 769 halt elements. For a first-pass exit also omit the cue and the revised repeated core. Thus `M_P2-M_P1=50,233,344` and `F_P2-F_P1=1,828,120`. The P1 row charges one halt decision. Both endpoints retain the same on-disk weights. A full P2 visit still scans all six global histories. KV allocation alone drops from six independent caches to three. At 4K that is 24 MiB down to 12 MiB. Including the pointer slot model and fixed state gives `3,344*4,096+1,454,080 = 15,151,104 B` before masks, scratch and allocator slack.

For a stationary fraction f of tokens taking pass two, a conservative schedule with full-length masked scans costs

```text
E[R_Q4] = 79,825,696 + 4,368*T + f*(36,109,408 + 2,048*T)
f_break = (26,209,708 + 2,048*T)/(36,109,408 + 2,048*T)
```

For full-width channel decay, the v4 HL2 read budget is lower once f exceeds 74.09%, 77.75% or 90.41% at 1K, 4K or 32K respectively. Compact skipped histories can improve this model. Use actual surviving prefix counts for each producer when available. At an **illustrative** f=0.4 and 4K, the model gives 115,516,230.4 B/token on average and **775.6 CPU / 8,310.5 GPU tok/s** as nominal bandwidth limits. The ratio uses average bytes, never the average of endpoint rates. Add a device compute ceiling and replace nominal bandwidth with measured traffic before forecasting latency. A low-rank decay projection or a validated lower-precision alpha matrix is worth testing if f is high.

### 6.5 Native implementation sequence

1. **Parser and reference.** In [kora2_export.rs](../../src/kora2_export.rs) add a v3 plan builder, shape validation, deterministic header sizing and exact byte-count checks before the existing streaming write, validation and atomic replacement. In [format.rs](../../../kora_rs_v27/src/format.rs) dispatch on version before deserialization. In [weights.rs](../../../kora_rs_v27/src/weights.rs) make K/V, bank and PLE conditional and verify every descriptor is consumed exactly once. Permit every supported per-layer width from the config. Require positive bounded dimensions and pass counts, legal anchors, a finite threshold in (0,1] and a bounded state allocation before mapping live buffers.
2. **Scalar parity.** Extend [memory.rs](../../../kora_rs_v27/src/memory.rs), [transformer.rs](../../../kora_rs_v27/src/transformer.rs), [copy.rs](../../../kora_rs_v27/src/copy.rs) and [engine.rs](../../../kora_rs_v27/src/engine.rs) together. The present native hash branch hardcodes the plain N2 slot pattern. Dispatch using the verified type vector. Implement SO(2), bounded ReLU squared, past-only V4 routing, V2/V3/V5 writes, then scalar recurrence, fixed repeat, channel decay, sharing, PLE and hard exits in that order. Compare against a reference that uses the same decoded weights and KV precision before comparing with the original checkpoint.
3. **SIMD.** Keep [math.rs](../../../kora_rs_v27/src/math.rs) scalar and AVX2 fallbacks. Reuse its AVX-512 Q4 path with private groups of 16 output rows after verification. Keep file bytes portable. Fuse decay, the predicted value reduction, rank-one correction and query dots in row tiles, using four 16-lane vectors per 64-wide row on AVX-512. Reuse k, alpha and all local q vectors across rows. Add a separate AArch64 NEON backend with four FP32 lanes, nibble unpack, signed offset, widening, scale conversion, and tail-safe dot loops. Gate optional FP16 instructions by capability. NEON is proposed work. There is no NEON measurement here.
4. **Scheduling.** Allocate rings, scratch, K/V owner buffers, one matrix per group and visit, and compact index storage before decode. Parallelize disjoint value rows or groups with deterministic reductions. Avoid per-token heap activity. Give batched lanes independent halt decisions and document resets in [batch.rs](../../../kora_rs_v27/src/batch.rs). Keep draft/rollback disabled until a rejection leaves every cache bit-identical to the ordinary path. Profile the output head, chosen experts, recurrent updates, copying and memory gathers separately before adding threads or changing precision.

### 6.6 Compatibility with the parallel proposals

The table endpoints isolate one explicitly serialized policy. Three related designs in this dossier change the cost or the causal graph.

* [Paper 13](13_kimi_kda_channelwise_deltanet_cubecl.md) recommends a linear rank-32 channel projection. This is the first cost reduction to try. Reserve mixer tag `kda32` with FP32 `layers.i.delta_alpha_in.weight[32,d]` and `layers.i.delta_alpha_out.weight[64G,32]`, no inner bias or activation, the same outer bias and beta, and no dense alpha descriptor. On Flagship this reduces alpha from 196,864 to 33,024 elements per recurrent layer, including bias. The corresponding v5 becomes **526,930,780 stored / 161,239,900 active**. The P2 read reduction is `16*4*163840 = 10,485,760 B`. Q4_0 at 4K then costs **131,729,280 B/token** at P2, or **680.2 / 7,287.7 tok/s** under the same bandwidth assumptions. Its 586,060 B advantage over v4 is small enough for a second projection launch to erase. P1 costs 91,163,424 B at 4K. Recompute the break-even fraction for this variant.
* [Paper 14](14_ouro_adaptive_early_exit_loop_core.md) recommends carrying forward writes, with a learned gate norm. The P1 estimate in this paper uses an explicitly different skip rule to quantify an aggressive lower-traffic endpoint. A carry-compatible extension would require `skip="carry_writes"`, an explicit `loop.halt_norm.weight[d]`, saved K/V or delta write inputs and both Canon inputs from the last executed visit. Reapply the cached write to each dormant pass's own state. For Flagship one skipped repeat still reads six FP32 matrices, **393,216 B** before writeback or transient input loads. With the learned norm add 768 parameters and 3,072 read bytes per decision. Never apply the freeze endpoint unchanged to a carry-trained checkpoint.
* [Paper 15](15_global_layer_kv_compression_shared_mla_yarn.md) proposes two first-visit banks at L3 and L7. Under the FP16 ledger those two Flagship banks would occupy 8 MiB at 4K versus 12 MiB for this paper's three pass-scoped banks. That design needs an owner **visit** map and a separately versioned attention plan. A physical layer map alone cannot distinguish the two visits. Retain all six scan charges unless an implemented shortlist or measured residency supports a reduction.

Reject carry or first-visit sharing under the example `edge1` schema until their extra fields and state transitions have explicit support. Record the exact projection, owner and skip policies with every timing.

## 7. Evidence required before promotion

This is a future validation plan. None of the following experiments is reported as complete.

| Stage | Decisive checks | Reject or revise if |
|---|---|---|
| File and operator correctness | V2 unchanged, v3 FP32 scalar before Q4, exact decoded row and scale fixtures, odd last blocks, corrupt/truncated images, invalid owner maps, centered import/export, disabled features | A malformed graph loads, a v2 path changes, or an owner writes twice |
| Cache equivalence | Compare prefill and token stepping on identical schedules, multi-BOS, long inactive runs then re-entry, context limit and reset. Capture per-pass state, legal KV indices, pointer lambda and logits. | Skips leak future data, stale positions survive reset, or a full-depth schedule diverges from its reference |
| KD correctness | Finite differences on a tiny vocabulary, full KL decomposition at tau=1, arbitrary tau, y outside S, zero copy mass, nearly unit set mass, ignored rows, split/resumed shards, ties and codec overflow. Compare KD-off results and fixed-logit pointer gradients. | A disabled loss changes CE, valid gradient sums violate the derived identities, or packed records drift |
| Optimize first | Profile student projection, reductions, teacher staging, memory gates, cold/hot Q4, time to first token and per-token latency by T. Keep identical inputs, clock policy, threads and context occupancy. | Queue stalls or reduction costs explain away the projected improvement |
| Arena quality | Seeds 4829 and 9059, identical normalized data, fixed token and independent equal-time comparisons. Isolate KD, hash compression, semantic removal, PLE, centered gain, cheap gates and L3 substitution. | Paired held-out BPB or copy calibration regresses beyond the predeclared tolerance, especially on rare strings, code, Wiki and cross-document probes |
| Flagship and deployment | Promote isolated winners first. Measure halting histograms, actual bytes crossing memory interfaces, p50/p95, original bytes/s, power, peak resident memory, quantization drift and shared-KV quality. Compare base and mixture distributions. | A gain depends on one seed, a synthetic route pattern or an unreported difference in precision, context, tokenizer or batch |

For paired quality measurements aggregate total negative log likelihood over identical original bytes and divide by `ln(2)*bytes`. Bootstrap paired documents and report per-domain changes. Hold teacher cost apart from student-only training speed and also report the combined cost. Follow [Paper 12](12_arena25m_v31_v40_experiment_playbook.md) for the packed stream and [Paper 08](08_koraflash_speculative_and_mtp_v2.md) for future speculative-state validation. The first deployment decision is whether the unmodified model gains quality from verified KTDL targets. The next is whether predictable memory improves latency at that quality. Only then is it useful to budget extra depth and adaptive state.
