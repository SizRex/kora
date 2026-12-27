# Kora training on RDNA3 with Burn and Vulkan

Static engineering audit | 2026-12-27 | Windows 11 | Radeon RX 7900 XTX, 24 GiB class

## Decision

**Make the training loop measurable first.** Suppress unused CPU snapshots, move structural masks off the host, and inspect the autodiff top-k path before tuning matrix tiles. For Full, the source predicts **32 synchronous sorts per Arena microbatch**. At the default 20 steps, up to 16 successful updates also copy model state back to the CPU. These two effects can dominate a short run.

**Treat Flagship 4K as a memory redesign.** At batch one the current 14-layer model has 10.5 GiB per full-stack FP32 attention map. The ordinary backward graph has uses for two such maps plus a half-precision map in AMP. The optimizer also executes about 9.42 TFLOP of FP32 polar products per successful update. Increasing the submission batch cannot solve either problem.

**Use Burn first.** The current build exposes the extension API through Cargo feature unification. The CubeCL procedural macro needs an additional feature or dependency. The first custom kernel worth prototyping is compact routing or a histogram, followed by tiled attention with a backward implementation.

This report uses the supplied `spirv_4098_29772` device identification, F16 cooperative matrix result of **45.38 TFLOP/s**, supported F16/F32/I32/I64 and unavailable BF16. No device initialization, GPU command, compilation, training, or benchmark was performed for this report. All times, dispatch counts and gains below are models or targets. Exact numbers refer to source expressions, tensor payloads and matrix arithmetic. Actual peak allocations, driver submissions and elapsed times require a trace.

[Ranked costs](#1-ranked-bottlenecks) | [Backend evidence](#2-what-the-installed-execution-stack-actually-does) | [Memory and math](#3-capacity-and-compute-model) | [Tier 1](#5-tier-1---pure-burn-designed-to-preserve-existing-results) | [Profiling](#8-verification-and-single-process-profiling-protocol)

### Scope and source identity

Source locations without a crate prefix are relative to `src/`. Registry locations use the crate name and its `src/` directory unless marked otherwise. `Cargo.toml:8-9` and `Cargo.lock:595-596,704-705,1649-1650,2229-2230,7535-7536` resolve Burn 0.22.1, CubeCL 0.11.4, **cubek-matmul 0.3.1** and wgpu 30.0.2. The matrix package in this installation is named `cubek-matmul`. The installed 0.23 prerelease was excluded.

The local package was being edited during the audit. Line numbers refer to a captured source snapshot. The following SHA-256 prefixes identify the snapshot. `config.rs` 92540D2073CE, `layers.rs` E6E7BBE7BE9A, `model.rs` 6F316C750828, `copy.rs` 9FA51FFE90D6, `memory.rs` 7A6C91A3195E, `moe.rs` 8598A5F146E8, `optim_kora.rs` 7464CA21E698, `train.rs` 72FAE9C17399, `main.rs` 5921B567E980, `kbin.rs` DF78F49DAC75, `dynamics.rs` 5FAFBFBAE3FF. For later revisions, use the function names and recheck the line ranges before applying a change.

| Question | Finding in this checkout |
|---|---|
| Which attention? | `KoraAttention::forward`, `model.rs:55-129`. `layers.rs:123-229` builds one layout per microbatch, reused by every layer. |
| Which Arena? | `config.rs:113-151`, `data.rs:8-9`. Full, no V-Stack, has **29,955,213 stored / 15,209,613 active**. The preset name is historical. Check the printed census before comparing other experiments. |
| Which Flagship? | `config.rs:153-191` sets **14** layers, 12 routed, 12 query heads and 4 KV heads. A 24-layer sensitivity calculation is included separately. There is no 24-layer CLI preset here. |
| Which experts? | `moe.rs:100-133` already packs all experts and uses two rank-3 products, including F16 in AMP. The expensive loop is inside selection and indexed updates. |
| Which loss? | `copy.rs:463-464,488-502` already reuses one F16 embedding transpose and one log normalizer. `copy.rs:290-295` passes gradients through the first Witness alignment. Preserve both facts. |
| What executes? | `model.rs:360-391,408-555,696-735`. Dense exits early. Trunk adds two streams, Canon, gates and depth routing. Full adds hash lookup, readers, experts, pointer and optional E2. `forward_taps` is a separate path. |

## 1. Ranked bottlenecks

Ranking is for warm Arena Full training, with short-run distortions called out. Let `M=B*T`, `Q=B*T*T`, `H` be query heads, `J=L-2` routed layers, `A` accumulation steps and `C` the CE chunk. The worked case is `B=8,T=1024,M=8192,A=1,C=2048`, AMP and Kora optimizer. One `Q` FP32 tensor is 32 MiB. One `M*d` FP32 tensor is 8 MiB. Multiply forward and backward counts by `A`, optimizer counts by one.

Counts below are source calls, or rough candidate dispatches before fusion. A GEMM can also relayout or split. An indexed view can cost zero launches. A host transfer is not a shader launch. The final column gives **local engineering targets**, not measured speedups or additive percentages. Use `1 / (1 - f + f / r)` for a measured time fraction `f` and local gain `r`. For example, speeding a 30% phase up by 3x gives 1.25x overall.

| Rank | Site and mechanism | Work per Arena microbatch unless marked | First intervention and local target |
|---:|---|---|---|
| 1 | AD top-k falls through to CPU sorting. `moe.rs:79-84,114`, `memory.rs:493-514` | 20 MoE + 12 semantic sorts, 32 blocking reads, about 82.5 MiB D2H + 165 MiB H2D with I32. Each sort also selects two prefixes. | Route the 22 small-k sites to native reductions after tie tests. Replace large-k dispatch separately. Target 3-10x on ranking. |
| 2 | CPU Tri-SWA in the measured interval. `optim_kora.rs:553-588,1843`, `train.rs:399-405,739`, `kbin.rs:460-480,493-550,676` | Up to 16 snapshots per short run, hundreds of tensor reads each, about 114.27 MiB of parameters per Full snapshot plus loads and CPU transpose/averaging. | Skip recording when unused. Eliminate 100% of this path on ordinary runs, zero benefit outside snapshot steps. On the stock 20-step run investigate this first. |
| 3 | Serial indexed accumulation. `moe.rs:86-98,115-116,130-133`, `memory.rs:173-178,528-530,581-595`, `model.rs:380` | 16 count kernels with one useful work item each. Ten routed output kernels with 256 lanes looping over 20,736 rows, plus mirrored select backward and six embedding backpropagations. | I32 scatter or reductions for counts. Ordered segmented updates for vectors. Target 5-30x on histograms, 1.5-4x on vector updates. |
| 4 | Per-parameter NorMuon and Sinkhorn. `optim_kora.rs:232-328,1695-1843,1847-2004` | Per update, 91 polar calls, **1,365 FP32 GEMM calls**, about 162.26 GFLOP plus 91 eye uploads. Three tables each run 11 alternating norm passes. | Cache eyes first. Batch identical tiles across layers. Target 1.5-3x on the optimizer if launch-bound. Flagship makes this a top priority. |
| 5 | CopyDoc host masks and two dense Witness passes. `copy.rs:157-238,266-347` | Ten uploads, **200.0625 MiB**, CPU `O(Q)`. Four FP32 batched GEMMs, two LSE-based alignments and two final softmaxes. At least eight logical normalization reductions plus per-head statistics, shifts and pointwise work. | `O(M+T)` host inputs, shared masks, one diagonal shift. Target 4-15x on CPU preparation, 1.2-2x on pointer elapsed time. |
| 6 | Explicit GQA. `layers.rs:188-207`, `model.rs:90-128` | One 32 MiB bias upload, 24 repeated K/V tensors, 24 score/context products, 24 softmax reductions and 72 explicit AMP cast sites across 12 layers. One full-map FP32 read + write costs 3 GiB across layers. | Device bias, then grouped layout and tiled training attention. Target 1.3-2.5x on attention. At 4K this is the capacity limit. |
| 7 | Per-gradient unscale and ZClip. `optim_kora.rs:433-533,679-724,841-861`, `train.rs:623-646` | Up to 288 unscale norms, 197 non-Muon norms, one AMP scalar read per update. A standalone full FP32 read costs 114.27 MiB. Scalar accumulation also forms long dependency chains. | Reuse the individual squared sums in original order and disable unnecessary gradient tracking. Target 1.2-1.6x on checking and clipping. |
| 8 | Canon, pRoPE, mHC2 and depth stacks. `layers.rs:234-249,271-300,323-342,393-432`, `model.rs:210-233,426-451` | 72 lag cats + 72 zero fills, 24 rotary cats + 96 slices, 24 stream cats + 96 control slices, 11 anchor stacks. Canon lag outputs alone total 576 MiB if materialized. | One padded tensor per Canon, cache stacks per anchor change, then fuse rotation and control epilogues. Target 1.2-1.8x on this subgraph. |
| 9 | CE, casts and small GEMMs. `layers.rs:41-60`, `copy.rs:463-502,529-547`, `moe.rs:118-128`, `model.rs:68-69,125,149-152` | Four CE GEMMs, four max/sum pairs and four gathers. FP32 logits total 512.03125 MiB. Casting all AMP weight elements once costs about 159 MiB read + write. Tiny output gates have width 4. | Sweep chunks, avoid unnecessary AD branches, assess alias-safe reuse. Target 1.1-1.4x on CE and projection overhead. |
| 10 | Queue drains, telemetry, shape churn and cold tuning. `main.rs:19-30,157-163`, `train.rs:541-620,666-735` | With profiling, three explicit fences per micro plus one per step, extra warmup fence, three scalar reads per logged step, plus AMP and other implicit reads. Default 20 steps log every step. | Separate profiling from throughput, fix shape and cache policy, sweep submission depth. Target 0-15% warm throughput improvement after removing stalls. |

**Additional Full costs.** `memory.rs:139-185` computes eight salted hashes per token using 64-bit modular arithmetic, uploads two `[M,4]` I32 arrays (0.25 MiB total), and does two embedding reads once for both injection sites. Retain the host hash until measured. `memory.rs:471-489,503-531` computes three full score tensors per reader, nine gathers per reader and one XOR lookup. Each `[4,M,64]` score is 8 MiB. The four selected FP32 value vectors occupy 16 MiB per reader. `memory.rs:597-609`, `model.rs:547-553` and `dynamics.rs:86-110` repeat the detached-input query projection to isolate E2 gradients, then perform eight basis GEMMs and 16 trigonometric reductions. A `[24,9,1024,16]` FP32 phase tensor is 13.5 MiB per chunk. Keep E2 enabled when comparing like schedules.

## 2. What the installed execution stack actually does

### 2.1. The top-k path changes with autodiff

The distinction between retaining a graph and carrying the AD backend matters here. The following call chain applies to a floating-point training tensor.

1. `burn-tensor/tensor/api/orderable.rs:259-268` calls `K::topk_with_indices`. `burn-tensor/bridge/ops/float.rs:864-879` calls `Dispatch::float_topk_with_indices`. `burn-dispatch/ops/tensor.rs:11-12,453-460` forwards to the active backend. `burn-dispatch/macros.rs:23-44` selects the checkpoint strategy.
2. `train.rs:302-308` enables autodiff in either case. `burn-autodiff/ops/tensor.rs:2544-2559` creates a fresh AD tensor on detach. The operation retains backend association and can retain gradient requirements. `burn-tensor/tensor/api/autodiff.rs:187-204` documents the distinct `without_autodiff()` operation.
3. `burn-autodiff/ops/tensor.rs:3065-3089` overrides `float_argtopk` and `float_topk`, but **does not implement** `fn float_topk_with_indices`. The reference at line 3084 is an inner call for the value-only operation. The inherited implementation in `burn-backend/backend/ops/tensor.rs:1518-1533` sorts descending, then selects the first k values and indices. The AD sort at `burn-autodiff/ops/tensor.rs:4576-4603` delegates to the inner backend even if untracked.
4. Fusion and Cube have no float sort-with-indices override here. `burn-backend/backend/ops/tensor.rs:1841-1861` uses `try_read_sync`. `burn-backend/backend/ops/sort.rs:152-174,218-229,357-368` sorts on the host using an unstable comparison, then recreates both full tensors. `burn-fusion/ops/tensor.rs:237-238` resolves the read. These are implicit barriers inside forward.
5. On non-AD inputs, `burn-fusion/ops/tensor.rs:2258-2305` explicitly forwards the pair operation to `burn-cubecl/ops/tensor.rs:741-756`. This calls the joint value/index reduction. For indices alone, `argtopk(k, dim)` has a native path through AD, Fusion and Cube (`burn-fusion/ops/tensor.rs:2214-2220`, `burn-cubecl/ops/tensor.rs:714-727`).

The FP32 sort input volume is `4 * (2*J*M*E + 3*4*M*(2*N + 64 + 8))` bytes, with semantic side `N=64`. MoE accounts for 7.5 MiB and semantic selection 75 MiB. Returning full values and I32 indices doubles the transfer in the other direction. Cube defaults to F32/I32, with device-dependent bool storage (`burn-backend/lib.rs:94-119`). This estimate excludes prefix indices, allocator copies and staging. Validate the predicted path by sampling CPU stacks at the sort function and counting readbacks in an isolated, later profile. Behavioral tests on Flex alone cannot confirm the Vulkan route.

**Tie and size hazards.** `cubek-reduce/components/instructions/topk.rs:46-92` breaks ties by lower coordinate. An unstable CPU sort does not promise that ordering. Keep native top-k changes out of the unconditional parity tier. In particular, `moe.rs:107-116` has `cap=1728` from `ceil64(floor(2*M*5/(4*E)))` for the example. Native selection keeps k candidates, can walk k slots per insertion, and drops to scalar when the slot or unroll budget is exceeded (`cubek-reduce/launch/base.rs:115-138`, `routines/cube.rs:128`). A single conceptual FP32/U32 candidate list at k=1728 is 13.5 KiB per lane before other state. **Do not blindly switch the cap sort to a native large-k reduction.** This invites severe spilling or an unavailable strategy. No such failure was observed or tested here.

Capacity is part of the current numerical contract. The 12 experts execute 20,736 slots for 16,384 nominal routes, 26.56% overhead even in balance. A hot expert retains only the strongest `cap` weights. Counts are taken before truncation and exclude invalid targets, while capacity selection still considers those rows. Dropping, reordering or renormalizing these routes changes training. Log the number of positive routes rejected and their total discarded weight separately from the valid load counters.

### 2.2. Fusion, indexing and layout

`burn-fusion` queues IR operations, searches for compatible plans and executes fallbacks. `burn-cubecl/fusion/registry.rs:88-143` supplies five concrete providers: elementwise, matmul, reduce, broadcasted reduce and NHWC relayout. The last has little relevance here. A break in an optimization plan can still leave multiple kernels in one GPU submission. A synchronized host read is a stronger boundary.

| Operation | Verified behavior and consequence |
|---|---|
| Arithmetic, casts, masks, view transforms | `burn-cubecl-fusion/engine/fuser.rs:306-347,450-490,587-592` accepts compatible casts, swap/reshape transforms, masks and integer XOR. Output layout, live inputs, bindings and supported shapes constrain the trace. `clone()` alone usually shares a handle. Extra consumers can keep storage live or block in-place reuse. |
| GEMM | `burn-cubecl-fusion/optim/matmul/fuser.rs:30-45,66-113` starts at matmul and tests subsequent operations against both optimized and fallback traces. A compatible output cast, bias or activation may fuse. Input casts must be provided by separate work or an earlier producer. Two matmuls still require separate products. |
| RMS and softmax | `burn-nn/modules/norm/rms.rs:76-84` uses F32 square/mean, epsilon, sqrt, conversion, division and gamma. `burn-backend/backend/ops/activation.rs:250-255,271-275` implements stable softmax/log-softmax with a detached max and a sum. `burn-cubecl-fusion/optim/reduce/fuser.rs:218-284` handles selected reductions and adjacent operations. A tracked max can request indices (`burn-autodiff/ops/tensor.rs:4227-4241`). Budget two reduction stages per softmax. No automatic FlashAttention rewrite follows from these providers. |
| Gather, select, cat | `burn-cubecl-fusion/engine/fuser.rs:387-449` accepts compatible gather, and requires reference-shaped output for select and cat. Fallback gather and select use indexed kernels (`burn-cubecl/ops/tensor.rs:169-174,216-222`). Fallback cat allocates and uses slice assignments (`burn-backend/backend/ops/tensor.rs:1425-1436`). Fusing every cat is unsafe to assume. |
| Slice and repeat | `burn-cubecl/ops/tensor.rs:250-266,819-821`, `kernel/index/slice.rs:17-55`. After untile, a unit-step slice can share a strided handle if both byte offsets meet allocator alignment. Otherwise it copies. Four FP32 controls or 16-channel pRoPE quarters often have small offsets. Slice backward can still allocate a full zero gradient and insert a slice (`burn-autodiff/ops/tensor.rs:2242-2260`). Repeat has its own kernel. |
| Select-assign versus scatter | `burn-cubecl/ops/tensor.rs:224-237`, `kernel/index/select_assign.rs:23-80`. One working unit per combination of **non-indexed** axes, serial loop over every update on the indexed axis. Mutable nonoverlapping buffers can be reused. `kernel/index/scatter.rs:72-84,160-169,210-221` separately supports per-value atomic add when reported by the runtime. Never infer FP32 atomics from cooperative matrices. |
| Embedding and backward | `burn-backend/backend/ops/modules/base.rs:274-281,295-310` uses flattened select and zero + select-assign for gradients. `burn-autodiff/ops/tensor.rs:1016-1037,1719-1755` distinguishes gather backward (scatter) and select backward (select-assign). A semantic value gradient has just 32 useful lanes looping over 131,072 entries. Each hash table has eight lanes over 32,768 entries. |
| Fences and fallback | Plain top-k reductions, select-assign, slice assignments and nonmatching reductions are separate plan boundaries here. `burn-fusion/backend.rs:56-62,198-204` drains pending work for both sync and flush. `burn-cubecl/backend.rs:121,369-372` and `cubecl-wgpu/compute/stream.rs:661,850-874` distinguish completion waits from submission. Flush can still wait on the host service or queue pressure. |

### 2.3. Precision, launch shape and cache policy

- `main.rs:19-30` explicitly requests Vulkan and discrete GPU zero. `cubecl-wgpu/backend/vulkan.rs:485-489,705-750` queries KHR tuples and filters by subgroup scope, compatible C/result types and nonsaturating accumulation. Match the device-advertised tile configuration and subgroup size when designing kernels. Do not hard-code a CUDA warp assumption or rely on NVIDIA-only extensions.
- `burn-cubecl/ops/tensor.rs:148-150` uses the left dtype as output. `kernel/matmul/base.rs:26-34,60-90,196-209` initializes the result, optionally folds a broadcast RHS and passes global types to CubeK. `cubek-matmul/definition/elems.rs:29-48` starts half outputs with FP32 stage/register accumulators and a half global result. `multi_level/definition/blueprint.rs:89-114` handles TF32/Flex32 promotions under specific support conditions. Standard F32 does not silently opt into the Flex32-to-F16 path. `burn-cubecl/kernel/matmul/tune/base.rs:42-68,92-116` checks compatible tile types and considers several strategies. F16 storage alone proves no specific instruction was selected.
- `AmpLinear` uses FP32 master parameters and F16 operand casts, then returns FP32. AMP experts keep ReLU and its square in F16 between GEMMs. Common FFN squares the up result in FP32. QK and PV return to FP32 around softmax. Router, mHC controls, semantic query/scores, pointer score/context and optimizer remain FP32. `burn-autodiff/ops/tensor.rs:4679-4709` casts gradients to the input dtype. A shared forward cast can move where gradient sums round. A detached persistent half shadow can sever parameter gradients entirely.
- Arena widths 256, 288, 448 and 1024 align to 16. The true vocabulary 16,385 has a one-column tail, unlike the 16,384 case at `bench.rs:71-76`. Measure actual forward, dX and dW shapes. An extra live vocabulary class would change the normalizer. Width-four gates and thin control projections warrant separate timing.
- The CLI's `--tasks-max` overrides `CUBECL_WGPU_MAX_TASKS`. Absent both, the default is **32**, and zero is invalid (`burn-tensor/wgpu.rs:48-53,118-120`, `cubecl-wgpu/runtime.rs:356-385`). This controls pending tasks per submission, independent of the fusion search. `burn-tensor/tensor/api/graph.rs:5-12,35-42` describes closure replay on backends without hardware capture. Do not budget HIP graph replay savings on Vulkan.
- Persistence is enabled here. `cubecl-runtime/config/base.rs:140,192-200`, `config/autotune.rs:26-30,161-168` and `tune/tune_cache.rs:151-194,205-240` show the in-memory cache, optional persistent store under `autotune/<device_id>/<name>`, and checksum validation. Keep `CUBECL_AUTOTUNE_CACHE` enabled and the same environment, binary, driver and level across arms. Record cache hits and first-use times independently. A persisted algorithm choice does not guarantee a warm driver pipeline. Do not erase the user's cache.

## 3. Capacity and compute model

### Parameter and state ledger

No V-Stack, all relevant gradients present and lazy state initialized. Let `P` be stored elements, `U` all NorMuon weight elements, `S` Sinkhorn elements, `D=P-U-S` Adam elements and `R` NorMuon output rows including copies. The optimizer stores `U+S+2D+R = P+D+R` FP32 elements. Model + one complete gradient + this state costs `4*(3P+D+R)` bytes. This counts neither scalar bookkeeping nor routing, activation, workspace or pool memory. It is an accounting scenario, not a simultaneous peak guarantee. Microbatch accumulation can overlap another set of gradients. CPU SWA consumes separate host memory.

| Preset | Stored / active | U / S / D / R | FP32 weights MiB | State MiB | Weights + grad + state MiB | One copy of AMP weights MiB |
|---|---:|---:|---:|---:|---:|---:|
| Arena Dense | 12,853,248 / 12,853,248 | 8,650,752 / 4,194,560 / 7,936 / 24,576 | 49.03 | 49.16 | 147.22 | 24.50 |
| Arena Trunk | 12,942,117 / 12,942,117 | 8,650,752 / 4,194,560 / 96,805 / 24,576 | 49.37 | 49.83 | 148.57 | 24.52 |
| Arena Full | 29,955,213 / 15,209,613 | 23,773,184 / 5,505,280 / 676,749 / 86,336 | 114.27 | 117.18 | 345.72 | 52.99 |
| Flagship Full | 510,419,501 / 160,064,045 | 442,613,760 / 58,720,256 / 9,085,485 / 537,856 | 1,947.10 | 1,983.81 | 5,878.00 | 891.34 |

The ledger follows `config.rs:245-250,265-317`, `model.rs:169-184,276-347,750-773`, `optim_kora.rs:396-410,869-901,946-1035,1102-1143,1205-1263,1396-1414,1523-1535`. For Full, inactive parameters are `J*(E-2)*2*d*w`. The active count includes large tables that are read sparsely. It omits padding in routed compute. A `6*active` estimate is inaccurate here. Only the embedding transpose, AMP projections and both routed weight tensors are in the last column. They are transient casts, not a separate stored parameter set.

### Tensor payloads

All values below are MiB. The Flagship assumptions are **B=1** and the stock 14 layers. Scale linear and quadratic batch-dependent terms by B at fixed T. The two shared positional matrices stay independent of B. Expert capacity rounds discontinuously. Counts are for training, not KV-cached generation.

| Case | One hidden FP32 | One Q FP32 | One H*Q FP32 | L*H*Q FP32 | Layout + Copy masks | FP32 CE chunk / all logits | AMP expert hidden per site |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arena Full 8 x 1024 | 8 | 32 | 128 | 1,536 | 232.0625 | 128.0078 / 512.0313 | 11.3906 |
| Flagship 1 x 1024 | 3 | 4 | 48 | 672 | 36.0078 | 128 / 128 | 5.0625 |
| Flagship 1 x 2048 | 6 | 16 | 192 | 2,688 | 144.0156 | 256 / 256 | 10.125 |
| Flagship 1 x 4096 | 12 | 64 | 768 | 10,752 | 576.0313 | 256 / 512 | 17.7188 |

- `copy.rs:157-238` creates **six** `[B,T,T]` arrays (legal bias, legal, same, two, confirmed, target match), **two** `[1,T,T]` arrays (log distance, self) and **two** length-M arrays (present, previous count). Payload `4*(6Q+2T^2+2M)` bytes. Add one `4Q` layout bias. For Arena the two CPU triangles perform 4,198,400 candidate checks each plus 524,800 distance evaluations. A hypothetical 24 GiB/s sustained copy link needs about 9.44 ms just to move the combined 232.0625 MiB if serialized. This is a sensitivity estimate. Staging and overlap determine elapsed cost.
- `layers.rs:144-151,204-213` also uploads paired RoPE tables (1 MiB at Arena), three lag masks and the valid mask (0.125 MiB together). These are linear. The pointer's own two score streams, shifted probabilities, maxima, contexts and temporary gradients are additional to the mask column.
- Dense and Trunk share the Arena attention and logit dimensions, use only the 32 MiB quadratic layout bias, and skip the pointer, readers and experts. In Arena Full the baseline depth stack builds 29 anchor copies across the 11 routed depths, 232 MiB of logical FP32 output if materialized. Two repeated K/V results per layer add 192 MiB of logical output across 12 layers.
- For default AD, `burn-autodiff/checkpoint/strategy.rs:36-75` treats all operations as compute-bound. The exp input, division numerator and PV left operand have backward uses (`burn-autodiff/ops/tensor.rs:480-485,665-670,3118-3129`). Budget `2.5 * L*H*Q*4` bytes for these three map families in AMP, or `3 * L*H*Q*4` in F32. The graph can also retain a full set of shifted CE logits across chunks. Smaller `C` limits individual tensors and scratch, without guaranteeing that saved activations fall to `O(C*V)`. Balanced checkpointing can recompute eligible memory-bound operations, while matmul remains compute-bound.
- As a **pressure scenario**, add the state ledger, AMP weights if used, the three map families, all FP32 shifted CE logits, and the structural mask payloads. This gives AMP/F32 in GiB of **4.87/5.56** for Arena, **8.41/7.87**, **13.56/14.01**, **33.92/38.30** for Flagship 1K, 2K, 4K. These sums omit many activations and scratch buffers and combine lifetimes that can differ. They are neither lower bounds nor measured peaks. In particular, 4K alone has 26.25 GiB of AMP attention backward uses under this model. Start Flagship with 1K, measure 2K conditionally, and defer 4K until memory behavior changes. For a 24 GiB desktop card use a conservative initial 18 GiB reserved-memory stop threshold and the lower available OS budget when applicable.

**Requested 24-layer scenario.** Holding the other Flagship fields, first two dense layers, three readers and two memory sites fixed gives 22 routed layers and **867,256,671 stored / 224,938,335 active**. The weight + gradient + state ledger becomes 9,965.18 MiB. For B=1 at 1K / 2K / 4K the single stack of FP32 maps is 1,152 / 4,608 / 18,432 MiB, and the same AMP pressure scenario is 14.24 / 22.91 / 57.33 GiB. This extrapolation cannot be obtained by passing `--preset flagship510m`.

### GEMM arithmetic

Count 2 FLOP per multiply-add. The table counts logical forward GEMMs including padded routes and, for Full, active E2. It excludes bias, elementwise, hashing, sorting, reductions, softmax, transfers, compilation, replay and recomputation. Let `g=64*kv`, `w` be expert width, `s` shared width, `f` dense width, `m` memory width, `a=4` semantic heads, `n` side length, `k=32` key width and `v` semantic value width.

```text
Full forward
  2M * [L*(2d^2 + 2dg + dH + 16d) + 2d*(2f + J*s) + V*d]
+ 4L*B*T^2*d
+ 2J*M*d*E + 4J*E*cap*d*w
+ 2M * [2*(d + 2m + 2md) + 3*(2akd + an*(2k+16) + avd + d + av)]
+ 2M * [3*64d + (d+65) + 4d] + 4B*T^2*64
+ 2M * [3*2akd + 24*32*16]                (only while E2 is active)
```

Trunk keeps the first two lines and uses `L*f` in place of `2f+J*s`. Dense also removes `dH+16d`. For a polar tile `[copies,r,c]`, define `p=min(r,c), q=max(r,c)`. Its five iterations cost `5*copies*(4*p^2*q + 2*p^3)` FLOP. Each iteration computes Gram, Gram squared and correction times X. The optimizer pays this cost once per successful global update irrespective of accumulation.

| Case | cap / expert | Forward GFLOP | Of which attention QK+PV | Approx. 3x forward TFLOP | Polar TFLOP / update | 3x forward at 45.38 TFLOP/s |
|---|---:|---:|---:|---:|---:|---:|
| Arena Dense 8 x 1024 | - | 313.54 | 103.08 | 0.941 | 0.045 | 20.73 ms |
| Arena Trunk 8 x 1024 | - | 314.54 | 103.08 | 0.944 | 0.045 | 20.79 ms |
| Arena Full 8 x 1024 | 1,728 | 340.68 | 103.08 | 1.022 | 0.162 | 22.52 ms |
| Flagship 1 x 1024 | 128 | 321.04 | 45.10 | 0.963 | 9.415 | 21.22 ms |
| Flagship 1 x 2048 | 256 | 732.81 | 180.39 | 2.198 | 9.415 | 48.44 ms |
| Flagship 1 x 4096 | 448 | 1,779.62 | 721.55 | 5.339 | 9.415 | 117.65 ms |
| Hypothetical 24 layers, 1 x 1024 / 2048 / 4096 | 128 / 256 / 448 | 513.12 / 1181.39 / 2893.71 | 77.31 / 309.24 / 1236.95 | 1.539 / 3.544 / 8.681 | 17.079 | 33.92 / 78.10 / 191.30 ms |

The last column is a common F16-equivalent yardstick. Some products use FP32, not every operand needs a gradient, and optimizer arithmetic is excluded. It predicts neither training throughput nor an achievable FP32 time. Even at that optimistic rate the Flagship polar products alone would take about 207 ms. Accumulation amortizes optimizer cost per token but changes schedule and route capacity unless global tokens and semantics are controlled.

## 4. Can a `#[cube]` kernel be used here?

**Yes, through an extension. With this manifest's default build the extension bridge is available, but the full CubeCL macro/prelude is not exposed.** A new backend and a separate extension crate are optional.

| Configuration | What is accessible |
|---|---|
| Unchanged default build | `burn::tensor::{Tensor, Device}`, `burn::backend::{Dispatch, Wgpu, backend_extension}`, `burn::backend::wgpu::{CubeBackend, CubeTensor}`, Fusion types and the bridge APIs below. All Tier 1 work uses ordinary Burn. A local extension may compose existing backend operations. |
| No file change, additional Cargo features for a future build | Cargo can explicitly request `burn/extension` and `burn/cubecl` on the dependency. The latter exposes `burn::cubecl`. This is a different feature selection from the existing executable. Import the facade as `cubecl` in the kernel module and test macro expansion before relying on it. |
| Maintainable extension build | Declare the two Burn features explicitly. If a standalone `cubecl` crate path is desired for generated code, add a direct dependency matching the lock (`=0.11.4`, default features disabled, existing runtime features unified). A direct `burn-cubecl = "=0.22.1"` dependency is useful for its internal kernel helpers, CubeCL re-export or custom fusion provider. Keep only the dependencies actually needed. |

**Why the distinction matters.** `burn/Cargo.toml:75,83-93,108,143-146,220-239` separates the optional `cubecl` feature from Vulkan. `burn/lib.rs:182,197-198,304-307` re-exports core and gates the CubeCL facade. The default `optim` dependency activates `burn-core/extension` through `burn-optim/Cargo.toml:75-81`. `burn-core/Cargo.toml:99-104` enables `burn-tensor/extension`. Existing release fingerprints confirm `extension` on core and tensor and no top-level `burn/cubecl`. Relying on this indirect configuration will be fragile if defaults change. `burn::backend::cubecl` is a backend utility module, not the CubeCL programming prelude.

**Public integration points.**

1. `burn-core/lib.rs:56-58`, `burn-core/backend.rs:1-28` and `burn-tensor/tensor/api/mod.rs:34-37` expose the extension machinery. `burn-tensor/tensor/api/extension.rs:18-68,71-124` provides `into_bridge/from_bridge`, `into_dispatch/from_dispatch`, `try_into_primitive::<B>()` and `from_primitive::<B>()`. A mismatched AD/backend association returns a conversion error. `Device::wgpu_options()` chooses a runtime, not a raw kernel entry point.
2. `burn-wgpu/lib.rs:29-49,56-60,107` aliases `Wgpu` to `Fusion<CubeBackend>` here. `Tensor::try_into_primitive::<Wgpu>()` on a non-AD WGPU float returns a **FusionTensor**. Resolving one manually via `ft.client.clone().resolve_tensor_float::<CubeBackend>(ft)` drains the stream and blocks the host service (`burn-fusion/client.rs:475-489`). It need not copy bytes to the host. This diagnostic escape hatch is a poor inner loop. `burn-cubecl/tensor/base.rs:19-32` exposes the raw client's handle, metadata, device and dtype once inside the concrete backend. Validate runtime, offset, strides, tiling and ownership.
3. Prefer `#[backend_extension(Cube, Fusion)]` for metadata-only operations, with `#[fusion(dtype = x, shape = x)]` or `#[fusion(meta = ...)]`. Declare the trait locally, implement it for `CubeBackend`, and wrap `<Dispatch as MyOps>::op(x.into_dispatch())` with `Tensor::from_dispatch`. Route CPU callers explicitly to a Flex fallback. The macro selector is `Cube`, not `Wgpu`. See `burn-core/tests/backend_extension_fusion.rs:97-145`, `burn/tests/backend_extension_runtime.rs:28-37,55-64` and `burn-backend-extension/lib.rs:71-100`.
4. For training, add `Autodiff` routing and implement the AD trait using differentiable primitives or a real backward with saved state. Selecting routing **indices** can be outside AD. Selected weights, value reads, Q/K/V, learned biases and Witness probabilities must remain connected. Wrapping a detached output in `require_grad()` cannot reconnect the input graph. `#[fusion]` describes deferred execution and output metadata. Cross-operation code generation requires additional work. `burn-cubecl/fusion.rs:11-15` and `fusion/registry.rs:183-211` expose provider registration before the service starts.
5. `burn-cubecl/lib.rs:50-51` re-exports CubeCL. `cubecl-macros/generate/kernel.rs:366-372` emits `cubecl::` paths. The optional WGPU `template` feature is for hand-written shader templates and is absent here. Prefer an isolated I32 no-gradient kernel with a known CPU oracle as the first compile/dispatch test once authorized.

## 5. Tier 1 - pure Burn, designed to preserve existing results

These are source-level replacements, not applied changes. The snippets use the installed signatures and existing imports unless specified. They have not been compiled. Require exact structural parity and run the numerical gates below before merging. Changes to ranking, reduction order of floating gradients, precision, or route capacity are deliberately separate.

### 5.1. Remove unwanted CPU snapshots and optimizer graph tracking

Use this replacement for `Some(Optim510M::new(...))` inside the Kora branch at `train.rs:405`.

```rust
let mut opt = Optim510M::new(&model, &cfg, sched, &device);
if !args.tri_swa {
    opt.swa.indices.clear();
}
Some(opt)
```

This works because `TriSwa::should_record` short-circuits on `count < indices.len()`. Both CPU averages and candidate evaluation remain intact when requested. This change affects only the trainer. Users of the standalone optimizer retain their current behavior. A later API can express the recording flag directly. With recording enabled, check skip/resume handling: missing an exact index can strand the cursor at an earlier step. Never manufacture a snapshot from a skipped update.

At `optim_kora.rs:1716-1717`, prevent a detached leaf from causing needless graph construction for the optimizer. Preserve the final new leaf and its `ParamId` at lines 1822-1826.

```rust
let w_raw = param.val().detach().set_require_grad(false);
let g_raw = grad.detach().set_require_grad(false);
```

This is appropriate for the first-order trainer only. Keep the device AD context so that checkpoint settings and rewrapping continue to work. Do not apply it to the forward model. `burn-tensor/tensor/api/float.rs:326-334,367-375` and `burn-autodiff/ops/tensor.rs:2544-2568` explain the difference. Similarly, a maximum used only as a stop-gradient shift at `copy.rs:498` can use `logits.clone().detach().set_require_grad(false).max_dim(1)`. Gate the latter separately because it may select a different max kernel.

### 5.2. Build the exact layout bias with linear host inputs

Add `Int` to the tensor imports in `layers.rs`. Delete the triangle at lines 188-202. Replace the old `attn_bias` upload at lines 206-207 with the following. Keep the relative positions, CPU document IDs, hash helpers, RoPE tables and lag masks.

```rust
let starts: Vec<i32> = rel_cpu.iter().enumerate()
    .map(|(i, &rel)| (i % seq_len - rel) as i32)
    .collect();
let first = Tensor::<3, Int>::from_data(
    TensorData::new(starts, [batch, seq_len, 1]), device,
);
let col = Tensor::<1, Int>::arange(0..seq_len as i64, device)
    .reshape([1, 1, seq_len]);
let row = col.clone().swap_dims(1, 2);
let legal = col.clone().greater_equal(first).bool_and(col.lower_equal(row));
let attn_bias = Tensor::<3>::zeros([batch, seq_len, seq_len], device)
    .mask_fill(legal.bool_not(), -1.0e9f32)
    .unsqueeze_dim::<4>(1);
```

Every row has a contiguous legal interval `[q-rel[q],q]`, including the BOS diagonal and the initial fragment of a document. This reduces 32 MiB to 32 KiB of starts and a length-T position operand. It still creates a dense bias on the device. Cache an immutable position tensor by device and length if needed. The backend default for `arange` can itself upload a small host vector (`burn-backend/backend/ops/int_tensor.rs:1252-1280`).

### 5.3. Replace all ten CopyDoc uploads with compact data

In `DualCopyDoc::forward`, replace `copy.rs:157-238` through construction of `prev_n_legal_t`. Use the existing `Int`, `TensorData`, `layout`, `dev`, `b`, `t` and `targets_cpu`. This version works with the original or replacement layout bias. It retains CPU `ln_1p` rounding, signed I32 equality and exact missing-token tests. It computes previous counts in linear time, including the previous physical row on a BOS boundary.

```rust
let to_col = |xs: &[u32]| {
    let v: Vec<i32> = xs.iter().map(|&x| x as i32).collect();
    Tensor::<3, Int>::from_data(TensorData::new(v, [b, 1, t]), &dev)
};
let xk = to_col(&layout.ids_cpu);
let p1 = to_col(&layout.prev_cpu);
let p2 = to_col(&layout.prev2_cpu);
let xq = xk.clone().swap_dims(1, 2);
let pq = p1.clone().swap_dims(1, 2);
let yq = to_col(targets_cpu).swap_dims(1, 2);
let bos = self.bos_id as i32;
let missing = self.missing_id as i32;

let col = Tensor::<1, Int>::arange(0..t as i64, &dev).reshape([1, 1, t]);
let dist = col.clone().swap_dims(1, 2) - col;
let causal = dist.clone().greater_equal_scalar(0i32);
let is_self_t = dist.clone().equal_scalar(0i32).float();
let lut: Vec<f32> = (0..t).map(|i| (i as f32).ln_1p()).collect();
let log_dist_t = Tensor::<1>::from_data(TensorData::new(lut, [t]), &dev)
    .select(0, dist.clamp_min(0i32).reshape([t * t]))
    .reshape([1, t, t]);

let source_ok = xk.clone().not_equal_scalar(bos)
    .bool_and(xk.clone().not_equal_scalar(missing))
    .bool_and(p1.clone().not_equal_scalar(missing));
let legal = layout.attn_bias.clone().squeeze_dim::<3>(1)
    .equal_scalar(0.0f32)
    .bool_and(xq.clone().not_equal_scalar(bos))
    .bool_and(source_ok);
let legal_bias_t = Tensor::<3>::zeros([b, t, t], &dev)
    .mask_fill(legal.clone().bool_not(), -1.0e9f32);
let legal_f_t = legal.clone().float();
let target_match_t = xk.equal(yq.clone())
    .bool_and(yq.not_equal_scalar(bos)).bool_and(legal).float();

let same = xq.equal(p1.clone())
    .bool_and(p1.clone().not_equal_scalar(bos))
    .bool_and(p1.not_equal_scalar(missing))
    .bool_and(causal);
let confirmed = same.clone().bool_and(p2.clone().not_equal_scalar(missing));
let same_t = same.float();
let two_t = confirmed.clone().bool_and(pq.equal(p2)).float();
let confirmed_t = confirmed.float();

let mut present = vec![0.0f32; b * t];
let mut prev_count = vec![0.0f32; b * t];
for bi in 0..b {
    let mut count = 0usize;
    for q in 0..t {
        let i = bi * t + q;
        prev_count[i] = count as f32;
        if layout.rel_cpu[i] == 0 {
            count = 0;
        }
        let x = layout.ids_cpu[i];
        if x != self.bos_id && x != self.missing_id
            && layout.prev_cpu[i] != self.missing_id
        {
            count += 1;
        }
        if x != self.bos_id && count != 0 {
            present[i] = 1.0;
        }
    }
}
let present_t = Tensor::<2>::from_data(TensorData::new(present, [b, t]), &dev);
let prev_n_legal_t = Tensor::<3>::from_data(
    TensorData::new(prev_count, [b, t, 1]), &dev,
);
```

The example transfers `4*(6M+2T)` logical bytes including positions (200 KiB at Arena), before reusing batch IDs and targets. Combined with the bias example, about **236 KiB** replaces **232.0625 MiB** of structural inputs. The GPU still performs `O(Q)` work and may materialize bool temporaries. Compare peak pool usage and end-to-end time. `same`, `confirmed` and `two` are causal but **not** prefiltered by document legality in the original loop. Only the later Witness term combines confirmation with legality. Keep the multiplicative legal mask after softmax for empty rows.

At `copy.rs:296-313` collapse the two diagonal shifts into one differentiable slice assignment. Hoist `conf_legal` and the reduction `hits_sum` out of the head loop (`copy.rs:315,324`). Clone their handles inside the loop where consumed.

```rust
let blank = Tensor::<3>::zeros([b, t, t], &dev);
let p_prev = if t > 1 {
    blank.slice_assign(
        [0..b, 1..t, 1..t],
        p0.slice([0..b, 0..(t - 1), 0..(t - 1)]),
    )
} else {
    blank
};
```

`burn-autodiff/ops/tensor.rs:2304-2325` slices the gradient for the assigned value. Never detach `p0`. Test `T=1` and the first legal token after consecutive BOS explicitly.

### 5.4. Remove serial count loops and the LatinXOR table read

Replace `moe.rs:86-105`. Count directly from the same binary membership tensor before capacity selection. Each summand is zero or one and these sums are exact in FP32 below `2^24`. This preserves current counts even on invalid rows and avoids the replicated validity vector.

```rust
let e_ids = Tensor::<1, Int>::arange(0..e as i64, &dev).reshape([1, 1, e]);
let match_mask = top_ids.unsqueeze_dim::<3>(2).equal(e_ids).float();
let counts = (match_mask.clone() * layout.valid_f.clone().reshape([m, 1, 1]))
    .sum_dim(1).sum_dim(0).reshape([e]);
let sparse_w = (match_mask * probs.unsqueeze_dim::<3>(2))
    .sum_dim(1).squeeze_dim::<2>(1);
```

At `memory.rs:506-511` replace the flat address and select. Keep the existing load-state fields initially to avoid touching other consumers. This eliminates three 1 MiB index lookups at Arena size. The XOR table itself is initialized once per reader, only 16 KiB per Arena reader.

```rust
let xor8 = i8.clone().bitwise_xor(j8.clone());
```

At `memory.rs:590-595` keep the existing `valid_rep`, `bin_i` and `bin_j` and replace only the two count operations. `burn-tensor/tensor/api/base.rs:1970-1992` has the rank-preserving scatter API. `burn-cubecl/ops/int_tensor.rs:125-140` calls the atomic-capable scatter kernel. Counts are exact for the current shapes. If the device reports no I32 add atomics this can fall back to a serial loop. Check the resulting trace. Do not copy this change to floating routed outputs or embedding gradients without a deterministic reduction design.

```rust
let valid_i = valid_rep.int();
let histogram = |bins: Tensor<1, Int>| {
    Tensor::<1, Int>::zeros([sh * n], &dev)
        .scatter(0, bins, valid_i.clone(), IndexingUpdateOp::Add)
        .reshape([sh, n]).float()
};
let counts_i = histogram(bin_i);
let counts_j = histogram(bin_j);
```

### 5.5. Cache optimizer identity masks per optimizer/device

The norm and trace formulas should stay unchanged. Add `polar_eyes: HashMap<usize, Tensor<3>>,` to `Optim510M` and `polar_eyes: HashMap::new(),` to its initializer. The optimizer is tied to one device. Clear this map if migrating it or changing dtype/context. Do not serialize derived masks. Replace only the function declaration at `optim_kora.rs:232` with the following lines. The original body starting at line 233 continues inside the new function.

```rust
pub fn polar5_3d(g: Tensor<3>) -> Tensor<3> {
    polar5_cached(g, &mut HashMap::new())
}

fn polar5_cached(g: Tensor<3>, eyes: &mut HashMap<usize, Tensor<3>>) -> Tensor<3> {
```

Use this block in place of `optim_kora.rs:250-255`.

```rust
let eye = eyes.entry(short).or_insert_with(|| {
    let mut v = vec![0.0f32; short * short];
    for i in 0..short {
        v[i * short + i] = 1.0;
    }
    Tensor::<3>::from_data(TensorData::new(v, [1, short, short]), &dev)
}).clone();
```

Replace the three optimizer calls at `optim_kora.rs:1870,1887,1924` on `look`, `tile` and `look` in `step_normuon_2d` and `step_normuon_3d` with `polar5_cached(look, &mut self.polar_eyes)` or `polar5_cached(tile, &mut self.polar_eyes)` respectively. The mutable borrows are disjoint from the state maps. This reduces 15.215 MiB of uploads per Arena Full update to 0.332 MiB once, and 155.402 MiB per Flagship update to 3.582 MiB once. It does not change the trace reduction order. Replacing `gram * eye` with a diagonal extraction is a separate numerical experiment.

### 5.6. Reduce lag concatenations and scalar readbacks

Replace the lag loop at `layers.rs:330-341`. Keep the initial `x * w0` and the existing return. The extra three rows replace three full-width concatenations. Aligned lag slices can share the padded storage. Confirm the backward allocated bytes as well as forward traffic.

```rust
if t > 1 {
    let pad = 3usize.min(t - 1);
    let history = Tensor::cat(vec![Tensor::<3>::zeros([b, pad, d], &dev), x], 1);
    for lag in 1..=pad {
        let wl = w.clone().slice([lag..lag + 1, 0..d]).unsqueeze_dim::<3>(0);
        let start = pad - lag;
        let prev = history.clone().slice([0..b, start..start + t, 0..d]);
        out = out + (prev * layout.canon_masks[lag - 1].clone()) * wl;
    }
}
```

At `train.rs:692-694` combine the three log reads. Reuse the same `should_log` policy when comparing. The already synchronized compute interval ends before this code, so measure wall time as well.

```rust
let metrics: Vec<f32> = Tensor::cat(vec![mix_acc, base_acc, reg_acc], 0)
    .into_data().try_to_vec().expect("three FP32 training metrics");
let [mix_v, base_v, reg_v]: [f32; 3] = metrics.try_into().expect("metric count");
```

## 6. Tier 2 - high-return changes with explicit numerical gates

### Selection, packing and memory

1. **Small k first.** Replace only `moe.rs:80` by `let top_ids = ranked.argtopk(k, 1);`. Keep `logits.gather` and the unbiased selected softmax. For the semantic shortlist define the helper below. Replace each of the two first pair-returning calls and the pair-score call with `shortlist(scores, k)`. Use `rerank.argtopk(4, 2)` for the final index-only call. Leave the differentiable raw-score gathers untouched. This removes up to 22 AD host-sort paths per Arena microbatch and 78.75 MiB of sort inputs. It does not remove the ten capacity sorts.
2. **Do not assume equivalent tie order.** Compare all selected IDs for repeated tokens, zero logits, equal scores, close neighbors and overfull experts. Keep a reference path for mismatches. `without_autodiff()` on the entire detached ranking expression also enables direct pair reduction, but removing AD before adding an AD bias can reintroduce the wrapper. The helper uses native argtopk and gathers, keeping the original context.
3. **Capacity.** Build `2M` records of expert, token, route and FP32 selected probability. Histogram by expert, prefix-scan, then stable partition. Sort within segments by descending probability using a defined tie policy, keep the same cap, preserve expert-major order and zero-pad the remainder. Gather live weights from the original differentiable tensor. Save inverse positions and recombine in expert order. Do not switch to first-come capacity or a second per-expert softmax. Retain the existing two batched GEMMs until profiling justifies grouped kernels. If large ties require matching the current unstable sort exactly, keep that reference arm.
4. **Shared bank.** Normalize bank keys once per forward and share the differentiable result among three readers. Preserve normalization epsilons and the current position of score centering. This can change the accumulation order of shared gradients. Compare bank gradients before adopting. Similarly, cache a depth stack only until anchors change. The append order differs for V-Stack at `model.rs:432-449`.

```rust
fn shortlist(x: Tensor<3>, k: usize) -> (Tensor<3>, Tensor<3, Int>) {
    let ids = x.clone().argtopk(k, 2);
    (x.gather(2, ids.clone()), ids)
}
```

### Shape-grouped optimizer

The local PyTorch reference in `../kora_510m_prod/_optim_math.py:110-173` batches independent matrices and keeps states in physical order. Apply the same decomposition without changing the state dictionary.

- Walk parameters once to form a deterministic work list, skipping absent gradients. For each `ParamId` take the existing momentum and row EMA in PyTorch orientation. Keep the two interpolation operations in `nesterov_lookahead` exactly as written. Group after E5 splitting by ordered `(rows,cols,dtype,device)`. Maintain a reverse map `(id,offset,copies,orientation,lr,wd)`. Never merge rows of separate matrices into one Frobenius normalization.
- Full uses one Q tile family `[H,64,d]`, one KV family `[2,g,d]`, and one output, up and down family per layer shape. Keep 3D expert batches independent, semantic query tiles `[8,32,d]`, and each pointer projection monolithic `[1,64,d]`. Dense/Trunk use the alternate KV split when v30 is off. Do not accidentally enable pointer HeadMuon.
- Concatenate along the matrix-batch axis. Run polar and row normalization once per shape, split back and apply cautious decay using the original weights and each rate. Scatter updated weights via a second mapper that preserves IDs. Arena Full has 12 distinct ordered tile shapes before workspace limits, a theoretical reduction from **91 to 12** polar calls or **1,365 to 180** GEMM dispatch opportunities. Flagship goes from 105 to 12 calls, 1,575 to 180. Arithmetic stays fixed. Bucket by memory as well as shape: a single `[288,864,768]` FP32 expert group is 729 MiB before Gram, square and correction. Start Flagship with one layer of expert matrices per group.
- Keep the 11 Sinkhorn passes alternating row then column. The three Arena tables total 21.001 MiB per FP32 sweep. Eleven standalone reads and writes already imply about 462 MiB, before separate norm reads. Do not merge per-slice HashGuard or BOS-safe centering across tables. `bos_safe` is false for Arena BOS 16384 and true for Flagship BOS zero under v30.
- During AMP unscale, retain each non-Muon squared sum by `ParamId` and reuse it for ZClip in the original visit order. The global finite test must still include Muon. Preserve the FP32 sum-of-squares overflow criterion, four bucket thresholds, activation at update 20, EMA updates and all skip semantics. A pure finite-element predicate would miss a finite gradient whose square overflows. Do not delete the single read at `acc.into_scalar()` unless all state changes can be conditionally committed. A skipped step currently advances `completed` but leaves updates and load commits untouched (`train.rs:626-664`).

### Dense path and attention

- Try Q as `[B,KV,H/KV,T,64]`, K/V as `[B,KV,1,T,64]` and bias as `[B,1,1,T,T]`. Compare the broadcast GEMM to explicit repeats. The contiguous head groups must match `repeat_dim`. Review the gradient sum over the broadcast dimension, layout conversion and F16 rounding. Removing repeats alone leaves all quadratic probabilities.
- `burn-tensor/tensor/module.rs:815-843` exposes attention, but `burn-autodiff/ops/module.rs:2023-2031` explicitly calls the fallback. `burn-cubecl/ops/module.rs:323-345` also falls back for additive bias, custom scale or softcap. A boolean causal mask in inference is a separate experiment. Swapping the current expression for a module call is insufficient for training.
- Test `--grad-ckpt` separately with numerical checks. If CE still dominates memory, use a custom rematerializing backward: save hidden rows, linked tied weights, per-row normalizer, targets, validity and mixture derivatives, then regenerate chunks for dH/dW. Preserve the guard stop-gradient, base anchor, z-loss, mask denominator and zero-mass cases. Never detach the tied weight or keep a training graph across microbatches to reuse a cast.
- Assess Q/KV/gate input-cast sharing by comparing gradients and overflow rate. A cast shared by branches may sum in half precision before casting back. Keep the FP32 scoring path for semantic routing. For pRoPE rotate only the first and third quarters, retaining the passing quarters. Do not combine the two stream normalizations in a way that changes mHC's single length-2d normalization.

## 7. Tier 3 - custom kernels in measured order

| Candidate | Mapping and state | Acceptance condition |
|---|---|---|
| Compact routing and histograms | Stage local I32 bins per workgroup, merge with a second pass, scan partitions and store inverse route offsets. Use tile-local partial selection or segmented radix operations instead of a 1,728-entry register list. | Same selected keys, capacity rejects, counts and bias commit. No host read in the hot path. |
| Embedding and routed reductions | Group row IDs, maintain original source order, tile across row and channel. For forward top-2 output, gather the at-most-two retained slots for each token, accumulate in original expert order and mask discarded routes. | Repeated and absent keys, two streams, padding and gradients match. Avoid nondeterministic FP32 atomics where strict replay matters. |
| Tiled GQA | Start with head width 64, query tiles of 32 or 64 and key tiles of 32 or 64. Use device-advertised cooperative shapes for QK/PV, FP32 online max/sum and explicit row starts. Restrict key blocks to the ordered document interval. Save row LSE and rematerialize tiles for dQ/dK/dV with grouped KV reduction. | Measure register pressure, workgroup memory, wave occupancy and spill traffic. Require 1K and 2K backward parity before 4K. Online reduction and changed intermediate rounding need a separate tolerance gate. |
| Streaming Witness and CE | Process two 32-channel heads, save base row normalizers and reconstruct the diagonal predecessor including a one-row halo across tile boundaries. A second pass computes credit, lift, peak, sharpness, target mass and context. Stream CE tiles with exact valid vocabulary range. | Preserve derivatives through both pointer passes, empty-row behavior, learned statistics and full tied head gradients. |
| Canon / rotary / stream controls | Launch over token and contiguous channel blocks. Load four causal taps with relative-position predicates. For pRoPE pair channels separated by half a head. For mHC keep scalar reductions local before vector writes. | Only proceed if the remaining dispatch and memory profile warrants another training backward implementation. |

Use the physical device's reported subgroup and LDS limits. Start with one or two subgroups per workgroup and compare occupancy against register pressure. Tune the important rectangular and batched products with their actual strides. A square cooperative GEMM ceiling cannot certify these shapes.

## 8. Verification and single-process profiling protocol

### Before any GPU access

1. Preserve a matching baseline and candidate build identity. With an approved CPU-only binary from the same source, use the existing Flex-only `audit`, `parity` and `optim-parity` subcommands (`main.rs:179-198`). Check both mini archives are present. `kbin.rs:710-839,871-889,973` checks exact counts and enabled flags, Engram error below 1e-6 and the existing 1e-4 reference tolerances. Include the two-step optimizer comparison, parameter IDs, state save/resume, EMA and skipped-step behavior. No such binary was run here.
2. Require bitwise equality of starts, causal bias, all six batched Copy arrays, both positional arrays, present and previous counts. Exercise T=1,2,3,4,17, irregular final CE chunks, all BOS, no initial BOS, adjacent BOS, sentinel IDs, missing predecessor, first valid source, repeated tokens and no legal sources. Keep missing targets out of a raw vocabulary gather unless sanitized by the caller. Compare gradients through the diagonal shift, `pointer.credit`, trust, embedding, selector logits, both FFNs and all three semantic readers. A synthetic arithmetic check during this audit enumerated 2,728 sequences of length 1-5 over four IDs with two BOS choices, including the missing sentinel. All 242,720 query/key/target comparisons and row counts agreed. This checks mask logic only, independent of Rust and backend execution.
3. Add a routing fixture at `M>256`. The mini path sets `cap=M` and cannot reveal the production truncation behavior. Include exactly full, overflowing, empty and tied experts. Verify membership, selected weights, counts before cap and accumulated updates. Test scaler overflow, scale growth, ZClip step 19 to 20 and a no-snapshot run with `swa.count==0`. Keep the existing CPU tolerance. Require exact before/after discrete choices for a parity claim.
4. Freeze one release binary, precise flags, driver, runtime cache state, GPU identity, CPU power plan and seed 4829. Avoid unrecorded environment-controlled experimental branches. Use native Vulkan, never BF16 on this machine. Do not mix a background game, other GPU workloads or a second profiler process with a training arm.

### When the card is available and the user approves one arm

The following is a **future runbook**. There is deliberately no sweep script. Each configuration, repeat and diagnostic is its own separately approved process. Stop after one result, report it and obtain explicit confirmation before the next arm. Do not start any GPU process while the user is gaming.

First inspect active processes in PowerShell. A process listing is a preflight check, not proof of available VRAM. Verify the card is idle and the intended discrete adapter is still index zero. Stop if uncertain. Inspect command lines privately if needed and redact them from results.

```powershell
Get-CimInstance Win32_Process |
    Select-Object ProcessId, Name, ExecutablePath |
    Sort-Object Name
```

After CPU gates and the unused-SWA fix, the following is one diagnostic arm from the package root, using an already prepared release binary. The CLI is verified against `main.rs:61-170,292-295`. Use the same binary for every comparable arm.

```powershell
$exe = Join-Path (Get-Location) 'target\release\kora-rs-burn.exe'
& $exe train --device vulkan --preset arena25m --arch dense --optim kora --data synthetic --f32 --batch 1 --accum 1 --seq 1024 --ce-chunk 1024 --tasks-max 32 --steps 6 --warmup 3 --val-batches 0 --profile
```

This first arm checks execution and memory. It is too short to establish throughput. On the stock Kora optimizer, short runs can record the entire model at nearly every step. If the SWA fix is unavailable, label the result as snapshot-inclusive. An AdamW control can isolate trunk cost but must be reported as a different optimizer.

### Benchmark matrix, one row and one cell at a time

All standardized runs keep `--preset arena25m --device vulkan --optim kora --data synthetic --seq 1024 --val-batches 0`. Leave `--vstack`, curriculum, `--tri-swa`, validation, export and checkpoint I/O off. Use `--loss-scale 256` for AMP initially. Do not assume `--no-zclip4` disables the Kora optimizer's own clip at `optim_kora.rs:1695`. Keep the initial memory diagnostic small and require observed headroom before increasing B.

| Phase | Independent configurations | Controls and interpretation |
|---|---|---|
| A. Phase attribution | Dense, then Trunk, then Full. For each, F32 (`--f32`) and AMP-F16 (`--amp`). | Start B=1 as above for unknown footprints. After clearance use B=8, A=1, C=2048, tasks=32, `--steps 12 --warmup 4 --profile`. If B=8 is unsafe, use the largest common feasible B and note it. These six profiles separate trunk, memory/routing and precision costs. |
| B. Steady baseline | Same six cells, single approved cell per process. | B=8, A=1, C=2048, tasks=32, `--steps 40 --warmup 10`, **omit** `--profile`. With a 40-step schedule, report the common steady portion separately from the end taper. |
| C. Microbatch | Full, selected precision. `(B,A) = (1,8), (2,4), (4,2), (8,1)`. | Hold 8,192 tokens per update and `C=1024` so every micro can use that chunk. If memory permits, compare `(8,2)` and `(16,1)` in a separate 16,384-token block. Changing B changes route packing, E2 samples and per-micro normalization. These are throughput experiments. |
| D. Submission | `--tasks-max 16, 32, 64, 128` individually. | Keep one winning B, A, precision and C. Start at 32. Compare throughput, tails and reserved memory. Consider 8 only for latency or queue-pressure diagnosis. Do not raise the Windows timeout. |
| E. CE | `--ce-chunk 512, 1024, 2048, 4096, 8192` individually. | Only distinct effective values `min(C,M)`. At B=8, F32 score payloads are approximately 32, 64, 128, 256, 512 MiB per chunk. Keep B, A, tasks and precision fixed. |
| F. Retention and real data | Full winner with and without `--grad-ckpt`, then one separate `--data 1gib` confirmation where available. | Re-evaluate the highest-ranked change against the same source/flags without that change. Match real tokenization, data split, architecture and optimizer before a ROCm comparison. Run Flagship 1K B=1 only as a separate capacity investigation. `train.rs:338-344` forces synthetic data for non-Arena presets. |

### Timing, attribution and stop rules

- `train.rs:541-620,623-675` measures data/layout, forward plus CE, backward plus accumulation, and optimizer plus commit. CopyDoc CPU masks are **inside forward**. Unscale, finite read, ZClip, parameter updates, load commit and any snapshot are **inside optimizer**. `--profile` inserts fences. Treat its percentages as attribution under serialization. In a separate diagnostic build, split layout, blocks, semantic rank, cap selection, expert compute, pointer, CE, backward, finite check, clip, polar, Sinkhorn and SWA with synchronized boundaries around one region at a time. Instrument calls to the sort fallback or use CPU stack samples before investing in native selection.
- For throughput, sync once after warmup and at the final measured boundary. Keep production flushes and logging policy consistent. Use a single wall clock spanning all measured steps, including scalar reads, and count attempted and successful tokens separately. `train.rs:666-726` currently sums per-step durations ending before three log reads and includes skipped tokens. After a flush an individual step time is submission latency. At 40 steps and 10 warmup, use six five-step sync-to-sync windows for throughput and report their median and range. Only quote a p95 from enough independent completed observations. Keep the built-in average as a secondary metric. Report the first-use cost, cache state and phases separately.
- If counters are added, sample after initialization, layout, forward, backward and optimizer **in the diagnostic arm only**. `device.memory_pool_usage()` returns optional `bytes_in_use`, `bytes_padding`, `bytes_reserved` and `number_allocs` (`burn-tensor/device.rs:778-785`, `burn-backend/backend/memory_pools.rs:28-39`). Record the maximum observed samples separately from OS dedicated/shared memory and process RSS. Samples can miss transient peaks. Avoid per-step cleanup, which destroys reuse.
- Stop on driver instability, device loss, unexpected paging, rising reservation without a plateau, nonfinite loss or a request for the card. Reject any speed comparison with skipped updates, mismatched data or cold tuning in the steady window. For promotion use at least three separately confirmed warm runs per finalist, a reproducible median gain over 5%, stable memory and all parity checks. Report smaller differences as inconclusive.

```text
Record per arm
source and binary ID | driver and device | cache state | seed | mode and flags
B,T,A,C,tasks | actual census | cap | active E2 steps | optimizer | snapshot count
attempts / successful updates | scale / skips | valid tokens | mix/base/reg
warmup seconds | measured wall seconds | submitted vs completed window times
attempted tok/s = sum(B*T*A) / measured wall seconds
effective tok/s = sum(B*T*A for successful updates) / measured wall seconds
peak sampled live / reserved / OS dedicated MiB | host RSS | anomalies
```

### Targets against local ROCm results

The workspace reference `../MEMORY.md:145-152` records Pass 4 Turbo graph4 at **84,963 tok/s** for v3.0-E and **95,298 tok/s** for V27. The separate scale arena achieved **50.9-52.7K tok/s** at micro 16 and **44.7K** at micro 32. These results differ in architecture, precision, graphs, data and optimizer. Use them as context until aligned. The 45.38 TFLOP/s ceiling is a GEMM reference only.

| Proposed Arena Full milestone | Time for 8,192 tokens | Fraction of 84,963 / 95,298 |
|---|---:|---:|
| 20K tok/s, first sustained target | 409.60 ms | 23.5% / 21.0% |
| 35K tok/s, after sorting and optimizer work | 234.06 ms | 41.2% / 36.7% |
| 50K tok/s, comparable arena target | 163.84 ms | 58.8% / 52.5% |
| 85K tok/s, stretch reference | 96.38 ms | 100.0% / 89.2% |

These are decision thresholds, not forecasts. Prioritize a correct, repeatable Full measurement. If the profiler still shows host sorting, fix selection before tile tuning. If steady time moves to optimizer or attention, use the measured fraction to choose between shape grouping and the tiled training kernel.
