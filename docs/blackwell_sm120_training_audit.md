# Kora v2.5 on sm_120 Blackwell (G4): training and inference audit

Date: 2026-12-25.

Scope: a CPU-only, read-only inspection of the repository code and the archived G4 benchmark JSON. No GPU, cloud or CUDA/ROCm process was run for this audit.

Every number below is tagged as one of three kinds:

- **Measured**: from an archived G4 run; the file is cited.
- **Derived**: closed-form from the code's shapes; the formula or inputs are given.
- **Projected**: a model-based estimate with a stated range.

Confirm the projections with the probes in section 7 before they drive spend.

Target hardware: G4, the NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB GDDR7). Software as measured: PyTorch 2.14.1+cu130, Triton 3.8.0, torchao 0.10.0.

Files referenced (repository-relative):

- `kora_v25_dream/`: `v11_core.py`, `v11_frontier.py`, `v11_semantic.py`, `v11_dispatch.py`, `v11_models.py`, `v11_optim.py`, `v11_moe.py`, `v25_pilot.py`, `v25_arms.py`, `v25_optim.py`, `kora_blackwell_turbo.py`, `bench_blackwell_turbo.py`, `blackwell_turbo_bench.json`.
- `kora_v3_preflight/`: `bench_v3_shapes.py`, `tune_v3_throughput.py`, `g4_v2_matrix_results.json`, `g4_v3_tune_results.json`.
- `kora/kora_rs/cuda/kora_cuda.cu` and the `kora/benchmarks/kora_rs_g4_*.json` archives.

---

## 0. Executive summary

### 0.1 Findings

1. **CUDA Graph capture almost certainly fails inside the MoE GEMM, not in the Python loop.**
   - **Cause.** On sm_120, `F.grouped_mm` runs ATen's fallback. The fallback is a host loop that first copies the group offsets to a pageable host tensor (`offs.cpu()`).
   - **Why it fails only at capture.** Dynamo cannot see that copy, so `fullgraph=True` compiles. The copy is fatal during capture and produces exactly the recorded error in modes 3 and 4. Mode 4 changes only dense linears, so the shared failure point is the expert path.
   - **Cost.** At 103M: 48 host syncs and 576 per-expert cuBLAS launches per step. At the 510M proxy: 144 and 3,456.
   - **Fixes.** The zero-code workaround is dispatch path `tiled`. The proper fix is a capture-safe Triton grouped GEMM registered through `torch.library.triton_op`.
2. **FP8 rowwise fails because of autocast, not because of a kernel.**
   - **Cause.** torchao 0.10 `Float8Linear` lets CUDA autocast cast the weight `Float8Tensor` to BF16 through `aten._to_copy`; the weight presents as FP32. torchao implements that op for tensorwise scales only.
   - **Fix.** Run each converted linear in an autocast-free island with an explicit BF16 input. This is a class swap that keeps FQNs and Parameters.
   - **Still open.** Rowwise `_scaled_mm` support on sm_120 is a separate gate that still needs a probe.
3. **Both scales are bound by software, not hardware.**
   - **103M T2:** 10.4% BF16 MFU, about 3.1x the serial roofline of its own op set.
   - **510M proxy:** 23.5% MFU, 2.6x its serial roofline.
   - **Largest costs:** unfused FP32 elementwise traffic (the two mHC2 streams), MoE dispatch copies, optimizer packing, launch and sync bubbles. At 4K, attention also runs at about 27% of the BF16 peak.
4. **FP8 is a fusion problem.**
   - **Without producer-fused quantization:** 0 to 2% at 510M, and neutral or negative at 103M.
   - **With fused quantization, after the BF16 fusions, at 510M:** +5% (forward and dgrad), or +8 to 9% if wgrad is FP8 as well.
   - **At 103M:** about +4%. That does not justify the numerics risk for ablations.

### 0.2 Corrections to the brief's premises

- **Bandwidth.** G4 memory bandwidth is **1,597 GB/s** (Server Edition); 1,792 GB/s is the Workstation Edition figure. Every byte floor here uses 1,597 GB/s.
- **The 510M number is a proxy.** The "510M-A160M" number is the proxy run `Global4K_NoMTP_B16xA2` in `g4_v2_matrix_results.json`, not the v2.5 graph. What the proxy is:
  - 14 layers, d=768, with 24x864 top-2 experts plus a shared FFN of 1440, not 24x576. The census gives 501,776,040 stored and 151,420,584 active parameters.
  - The whole model is cast to BF16, with no FP32 masters.
  - Pure causal mask, CopyDoc proxy `(cq*ck).mean()`, and an eager per-parameter NorMuonCWD.
- **v2.5 cannot build 510M/4K today.** `v11_models.Config.__post_init__` rejects `layers != 12` and `vocab != 16384`, and sizes RoPE from `context` (1,024). Section 1.4 projects the real graph separately.
- **Version pairing.** torchao 0.10.0 against torch 2.14 is an unsupported pairing. Either pin a torchao build matched to 2.14 or vendor the island fix from section 3.2, and qualify it either way.

### 0.3 Top five levers

Ranked by step time saved per unit of engineering risk:

| # | Lever | 103M | 510M proxy | 510M real v2.5 | Risk |
|---|---|---|---|---|---|
| 1 | Capture-safe grouped GEMM + CUDA graphs + device-side guards and async stats | -10 ms (+15%) | -30 ms (+2.6%) | -30 ms | low |
| 2 | Consolidated NorMuon: flat buffers, symmetric-Gram polar5, one-pass Sinkhorn, captured | 12.86 -> 5.5 ms | 100.3 -> 30 ms | about 55 -> 30 ms | low to medium |
| 3 | Layer-boundary fusion: mHC2 + CanonConv + RMSNorm + DepthRoute (+ residual) | -9 ms | -130 ms | -505 ms; -22 GiB per microbatch | medium |
| 4 | MoE dispatch gather/scatter fusion + fused LM-head CE (mix_nll, z_loss, guard) | -6.5 ms | -115 ms | -145 ms | medium |
| 5 | 4K attention work: FlashCopyDoc/Witness tiles, document BlockMasks, sm_120 Flex tuning | -1 ms | Flex tuning -60 to -140 ms (upside, not in tiers) | CopyDoc -55 ms; document masks -140 ms | high (CopyDoc), low (Flex tuning) |

FP8 comes after all five. It is worth +5 to 9% at 510M only once its quantization is fused (section 3.5).

### 0.4 Ceilings (central projections)

| Scale | Measured | Tier A | Tier B | Tier B + FP8 |
|---|---|---|---|---|
| 103M, B12x1024 | 159,868 tok/s (76.71 ms) | 206.6k (59.35 ms) | 304k (40.35 ms; range 277k to 347k) | 316k (38.85 ms), not recommended |
| 510M proxy, 4K B16x4096 x2 | 109,887 tok/s (1,192.8 ms) | 120.0k (1,092.5 ms) | 158.0k (829.5 ms; range 149k to 168k) | 166.4k (fwd+dgrad) to 170.3k (full) |
| 510M real v2.5 graph | not buildable today (about 80.5k unfused, projected) | n/a | 154.6k (847.8 ms) | 166.4k (787.8 ms) |

Tier definitions:

- **Tier A, plumbing.** Exact numerics. Capture-safe grouped GEMM, CUDA graphs, device-side guards, async stats and the consolidated optimizer.
- **Tier B.** Tier A plus the BF16 fusions of section 4, exact within reduction-order tolerance.
- **FP8.** Fused-quantization FP8 on the eligible GEMMs. The LM head stays BF16.

Section 5 converts every row to billions of tokens per 1,000 CU.

---

## 1. Step reconstruction: FLOPs, bytes, floors and gaps

### 1.1 Hardware constants used

| Quantity | Value | Note |
|---|---|---|
| SMs, CUDA cores | 188, 24,064 | |
| FP32 (CUDA cores) | about 120 TFLOPS | about 2.49 GHz boost |
| BF16 Tensor Core, dense | 480 to 500 TFLOPS | the datasheet's 1 PFLOPS is the sparse figure |
| FP8 Tensor Core, dense | 960 to 1,000 TFLOPS | datasheet 2 PFLOPS sparse |
| FP4 Tensor Core, dense | about 1,920 to 2,000 TFLOPS | datasheet 4 PFLOPS sparse |
| DRAM | 96 GB GDDR7 with ECC, **1,597 GB/s** | Server Edition |
| L2 | 128 MiB | |
| Shared memory per block | about 99 KB | sm_100 has about 227 KB |
| MMA path | warp-level `mma.sync`, including block-scaled FP8/FP6/FP4 forms | no `wgmma` (sm_90a only), no `tcgen05`/TMEM (sm_100a only) |
| Board | PCIe 5.0, passive, up to 600 W | sustained clocks under the power cap can sit below boost |
| Cost | 12.35 CU per hour | 1,000 CU = 291,498 s; planning uses a 92% duty factor |

Floors below use 480 TFLOPS BF16 dense and 1,597 GB/s.

### 1.2 103M (F0 = E4_MoE_NoMTP) at B12x1024

**Configuration.**

- Shape: d=512, 12 layers, GQA 8/4, head 64, vocabulary 16,384, context 1,024.
- Shared ReLU-squared widths: [2304, 2304, 1152 x6, 1104, 1056, 2256, 2256].
- Experts: 12x576 top-2 at layers 2 to 9.
- Parameters: 103,823,888 stored and 56,637,968 active (the E4 contract in `v11_contract.py`).

**Bench.**

- Seed 4829.
- Each row holds two 512-token documents, with BOS at 0 and 512.
- `tok_s` counts 12 x 1,022 = 12,264 tokens per step; the step computes 12,288 positions.

**Forward FLOPs per token (derived).** The repository reference counts dense TxT attention.

| Term | MAC per token | Share |
|---|---|---|
| Attention projections q, kv, out (3 x 512 x 512 x 12) | 9.44M | 15.8% |
| Dense TxT attention (2 x 1024 x 512 x 12, reference) | 12.58M | 21.0% |
| Shared ReLU-squared FFN (2 x 512 x 18,192) | 18.63M | 31.1% |
| Experts 12x576 top-2 at 8 sites (2 x 2 x 512 x 576 x 8) | 9.44M | 15.8% |
| LM head (512 x 16,384) | 8.39M | 14.0% |
| Other: HyperConnection, DepthRoute, Engram, SemBank, CopyDoc | about 1.4M | 2.3% |
| **Total** (= `REFERENCE_FLOPS` / 2 = 119,826,562 / 2) | **59,913,281** | 100% |

**Executed work.** FlexAttention with the document BlockMask computes 20 of the 64 128x128 blocks, which is 320 keys per query. Attention therefore executes 3.93M MAC per token instead of 12.58M.

**Training cost.**

- Per token: 311.5 MFLOP with T2 (logits kept). Chunked-CE recompute adds the head GEMM again (+16.8 MFLOP, 2dV), giving 328.3 MFLOP.
- Per step: 3.828 TFLOP (T2).
- Polar5 adds 1.125 TFLOP per step at 5 iterations of 4r^2s + 2r^3; that is 0.767 TFLOP with a symmetric Gram. Expert matrices are 74.4% of the polar5 work.

**Compute floor:** 3.828 / 480 = 7.97 ms for the model, plus 2.34 ms for polar5, = **10.3 ms**.

**MFU (T2):** 3.828 TFLOP / 76.71 ms = 49.9 TFLOP/s = **10.4%** of 480.

**Byte floor for the current op set: about 23 to 26 GB per step, or 14.4 to 16.3 ms.**

| Component | Traffic per step |
|---|---|
| Saved activations (about 750 KB per token), written forward and read back | about 9.2 GB each way |
| FP32 masters, BF16 casts and FP32 gradients | about 2 GB |
| Logits: 805 MB FP32, written once and read twice | about 2.4 GB |
| Optimizer, if consolidated | about 3.2 GB |

The ideal-fusion floor is about 9 to 10 GB (about 6 ms). It assumes only BF16 GEMM inputs are saved and the logits never reach HBM.

**Rooflines.**

- Serial (current op set): 10.3 + 14.4 = **24.7 ms, which is about 497k tok/s**.
- Perfect overlap: 14.4 ms, about 852k tok/s.
- Measured T2 is 3.1x the serial roofline.

**Attribution of the measured T2 step, 76.71 ms (projected; each bucket is +-30%):**

| Bucket | ms | Basis |
|---|---|---|
| GEMMs: dense, experts and head, 3.49 TFLOP | 13.0 | about 268 TFLOP/s, 56% of peak for K=512 shapes |
| FlexAttention forward + backward, 0.34 TFLOP | 2.5 | about 135 TFLOP/s, the same efficiency as measured at 4K |
| LM-head CE elementwise: log_softmax, nll, z_loss, guard, backward | 4.5 | about 5 passes over 0.4 to 0.8 GB of logits |
| CopyDoc + Witness, dense [12, 1024, 1024] FP32 tensors | 1.5 | about 12 tensors of 50 MB, forward and backward |
| MoE dispatch: sort, gather, zeros + index_copy, mask, index_select, restore, fallback loop | 4.0 | |
| Trunk FP32 elementwise (see list after the table) | 24.35 | residual; 25 to 50 MB tensors that sit in L2, so launch-bound |
| SharedSemBank FP32 routes (top-k chains, gathers), 3 readers | 2.0 | |
| Eager code outside the graph: BlockMask, draws, hit scatter_add, clip, commit_counts, zero_grad | 2.0 | |
| Launch and sync bubbles: 48 grouped-mm host syncs, about 8 loop syncs, Python gaps | 10.0 | |
| Optimizer (**measured**) | 12.86 | `blackwell_turbo_bench.json` |
| **Total** | **76.71** | |

The trunk FP32 elementwise bucket covers:

- the two mHC2 streams and the HyperConnection N=4 projection;
- CanonConv, RMSNorm and DepthRoute;
- RoPE, gates, ReLU-squared and dtype casts.

**Conclusion at 103M.** The hardware floors explain about 25 ms. The remaining about 52 ms is software: Python, launches, Inductor fusion boundaries and packing copies.

### 1.3 510M proxy at Global 4K, B16x4096, two microbatches

**Configuration** (`bench_v3_shapes.py`, `tune_v3_throughput.py`):

- Shape: 14 layers, d=768, GQA 12/4, head 64, vocabulary 32,768, partial RoPE with base 5e5.
- FFN: layers 0 and 1 are dense with width 3,168. Layers 2 to 13 have a shared width of 1,440 plus 24x864 top-2 experts.
- Engram tables 262,144x64 and 131,072x64, a semantic proxy and a CopyDoc proxy.
- BF16 parameters with TF32 enabled; eager NorMuonCWD with a per-parameter loop.
- CE in 1,024-token tiles without checkpointing.
- `torch.compile(m.forward_loss)`; FlexAttention with a pure causal mask.

**FLOPs (derived).**

- Forward non-attention: 117.84M MAC per token.
- Attention: 44.05M MAC per token exactly causal, or 45.42M as executed in 128-blocks (528 of 1,024 blocks, 2,112 keys per query).
- Training: 707.0 MFLOP per token in GEMMs plus 317.9 MFLOP in attention (3.5x the forward work) = 1,024.9 MFLOP per token.
- Per 131,072-token step: **134.34 TFLOP**, of which GEMMs are 92.67 and attention 41.67.
- GEMM split: trunk 2D 49.5%, experts 27.0%, LM head 21.4%.
- Polar5: 9.62 TFLOP. A symmetric Gram makes it 6.49; the 36x576 variant needs 7.19. Muon covers 440,500,224 parameters.

**Floors and rooflines.**

- Compute: (134.34 + 9.62) / 480 = **300 ms**.
- Bytes: about 245 GB, which is 153 ms. Most of it is one microbatch's saved activations (about 50 GiB), written and read for each of the two microbatches, plus the un-checkpointed CE tiles.
- Serial roofline: 453 ms, about 289k tok/s. Perfect overlap: 300 ms, about 437k tok/s.
- **Measured MFU: 23.5%.**

**Attribution of the measured 1,192.8 ms (projected, +-30% per bucket):**

| Bucket | ms | Basis |
|---|---|---|
| GEMMs, 92.67 TFLOP | 275 | about 70% of peak (336 TFLOP/s) |
| FlexAttention, 41.67 TFLOP | 319 | from the measured SWA 3:1 differential (see the note after the table); 130 TFLOP/s, **27% of peak** |
| CE elementwise, 1,024-row tiles without checkpoint | 40 | |
| MoE dispatch copies + fallback loop | 130 | about 10 GB per layer per microbatch, forward and backward |
| Trunk elementwise: norms, residual, RoPE, ReLU-squared, Engram and semantic proxies, router | 300 | residual |
| Gaps and syncs | 25 | |
| Miscellaneous (CopyDoc proxy and others) | 3.5 | |
| Optimizer (**measured**, eager per-parameter loop) | 100.3 | `g4_v2_matrix_results.json` |
| **Total** | **1,192.8** | |

The FlexAttention figure comes from `SWA3to1_NoMTP_B16xA2` (measured). SWA saved 119.1 ms over 10 windowed layers, with a 52.3% block reduction. That gives 22.8 ms per full-attention layer, and 14 layers make 319 ms.

Attention at 27% of peak is the largest single gap at 4K. FlashAttention-class kernels with `mma.sync` usually reach 40 to 50% on this class of part, which suggests -60 to -140 ms from Flex `kernel_options` tuning alone. Measure it with the sweep in section 7; it is not included in the tiers.

### 1.4 The real v2.5 graph at 510M/4K (projection)

This graph is not buildable today (see 0.2). Built at d=768, 14 layers and 4K with the v2.5 modules, it would cost, relative to the proxy:

| Change relative to the proxy | ms |
|---|---|
| FP32 two-stream elementwise (mHC2, Canon, DepthRoute) | +490 |
| Dense T^2 CopyDoc + Witness | +75 |
| SemBank FP32 routes | +25 |
| CE recompute + mix_nll | +30 |
| Document BlockMask: packed real documents keep 49.16% of causal blocks | -140 |
| FastMuon instead of the eager optimizer | -45 |

**Result: about 1,628 ms per step, about 80.5k tok/s.**

Activation memory would be about 1.38 MB per token. That is about 84 GiB per B16x4096 microbatch plus about 6 GiB static, which is **out of memory on 96 GB**. Run B8 x A4 until the boundary fusion of section 4 lands; it frees about 22 GiB per microbatch.

---

## 2. CUDA Graphs on sm_120

### 2.1 Root cause

**Call chain.**

1. `v11_dispatch.grouped_rows` calls `F.grouped_mm(packed, up.mT, offs=ends)` and `F.grouped_mm(hidden, down.mT, offs=ends)`.
2. Without max-autotune, Inductor lowers `_grouped_mm` to the extern `at::_grouped_mm`. The Triton grouped template in `torch/_inductor/kernel/mm_grouped.py` is only a max-autotune choice. It is gated on `use_triton_template` and on compute capability >= 9.0, and it excludes HIP.
3. ATen's CUDA `_grouped_mm` takes its CUTLASS fast path only on compute capability 9.x and 10.x. The check reuses `_scaled_mm_allowed_device(sm90_only, sm100_only)`.
4. Everywhere else, including sm_120, it runs `_grouped_mm_fallback`. That function does `offs->cpu()`, a pageable device-to-host copy and implicit sync, then loops over groups with `at::mm_out`.

**Why this fits every observation.**

- `fullgraph=True` compiles, because the copy happens inside one opaque ATen op.
- Capture fails with "Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned". The fallback's host tensor is unpinned.
- Mode 4 (tensorwise FP8, which converts only dense `q/kv/out/up/down`) fails with the identical message.
- No other op inside the compiled step graph performs a host copy; the inventory in 2.2 confirms this.

Probe 1 in section 2.5 settles the question for the 2.14 build in one call.

**Counts.** Each forward grouped GEMM adds two backward grouped GEMMs:

- dA, a 2D x 3D product;
- dB, a 2D x 2D product that also reads `offs` on the host.

That gives 6 host syncs and 6 x E per-expert GEMMs per MoE layer per microbatch.

| Scale | Host syncs per step | Per-expert GEMMs per step |
|---|---|---|
| 103M (8 MoE layers) | 48 | 576 |
| 510M proxy (12 MoE layers x 2 microbatches) | 144 | 3,456 |

**Qualification gap.** `qualify_grouped_v25` and the `v11_dispatch` qualification check numerics only, so a host-loop fallback passes them. Add the capture probe to qualification (2.3a).

### 2.2 Inventory of syncs and copies

| # | Location | Construct | Inside the captured region? | Effect | Fix |
|---|---|---|---|---|---|
| 1 | `v11_dispatch.grouped_rows` through `F.grouped_mm` (2 forward + 4 backward calls per MoE layer) | ATen fallback `offs.cpu()` + per-group loop | yes | capture error; 48 syncs per step at 103M | capture-safe grouped GEMM (2.3b, 2.3c) |
| 2 | `v11_dispatch.padded_rows` | `bool(overflow)` when `trial=False`; `counts.new_tensor(experts * cap)` | yes, on the padded path | sync; a fresh host-to-device scalar under eager capture | graph mode only with `trial=True`; `counts.new_full((), experts * cap)` |
| 3 | `v11_dispatch.tiled_rows`, `dispatch(path="all")` | `counts.new_tensor(...)` | yes | an Inductor constant (safe); unsafe under eager capture | `new_full` |
| 4 | `v11_dispatch.exact_rows` | `counts.tolist()` | yes, on the exact path | sync and data-dependent shapes | reference path only; never captured |
| 5 | `v25_pilot.attempt_v25`, padded path only | `bool(result[3][:, e].any())`, `int(...sum())`, RNG get/set, replay | no | sync per step | not on the grouped or tiled paths; keep padded out of graph mode |
| 6 | `v25_pilot.update_v25` | `bool(valid.any())`; the routing-transaction `bool(...)`; `bool(isfinite(grad_norm) & isfinite(loss))` | no | 3 syncs per step; the first drains the whole forward before backward is enqueued | device-side transactional gate (2.3d) |
| 7 | `v25_pilot.train_v25` | `int(valid.sum())`; `health.record` -> `rows.cpu()`; `sync(dev)`; `float(loss)`, `float(counters[0])`, `float(grad_norm)`; event `elapsed_time` | no | about 6 syncs per step | async stats ring in pinned memory, read every N steps (2.3e) |
| 8 | `v25_pilot.train_v25` | `schedule.get(i, dev)` pageable batch upload; `v11_core.masks(...)` builds a BlockMask every step | no | the pageable copy blocks the host; the mask build launches serial kernels | double-buffered pinned batches on a side stream; build the next BlockMask during the current step or cache it by layout |
| 9 | `kora_blackwell_turbo.FastMuon` | `_lr_tensor` built with `torch.tensor(lr, device)`, then `fill_(lr)` | no (the optimizer runs outside `step_graph`) | fine eagerly; a captured `fill_` would freeze the scalar | compute the LR on the device from a step tensor (2.3f) |
| 10 | `v25_optim.V25HybridOptimizer` AdamW | `fused=True` without `capturable=True` | no | blocks optimizer capture | `capturable=True` with a tensor LR, or fold AdamW into the consolidated optimizer |
| 11 | `v25_arms` diagnostics (`.cpu().tolist()`, `.item()`); `V25Cache.make_room` (`.item()`) | | no (logging, inference cache) | | move diagnostics into the N-step window; the inference cache is unaffected |

### 2.3 Fixes

#### (a) Probe and qualification gate

Run each probe in a fresh process. A failed capture can leave the CUDA context unusable.

```python
import torch
import torch.nn.functional as F

def probe_grouped_mm_sync(e=12, k=512, n=576, rows=2048):
    dev = torch.device("cuda")
    a = torch.randn(e * rows, k, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(e, n, k, device=dev, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.arange(1, e + 1, device=dev, dtype=torch.int32) * rows
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = F.grouped_mm(a, w.mT, offs=offs)   # forward, 2D x 3D
        out.float().sum().backward()             # dgrad 2D x 3D, wgrad 2D x 2D
        return "fast path: no host sync"
    except RuntimeError as exc:
        return f"host sync inside grouped_mm: {exc}"
    finally:
        torch.cuda.set_sync_debug_mode("default")

def probe_grouped_mm_capture(e=12, k=512, n=576, rows=2048):
    dev = torch.device("cuda")
    a = torch.randn(e * rows, k, device=dev, dtype=torch.bfloat16)
    w = torch.randn(e, n, k, device=dev, dtype=torch.bfloat16)
    offs = torch.arange(1, e + 1, device=dev, dtype=torch.int32) * rows
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        F.grouped_mm(a, w.mT, offs=offs)       # warm-up outside capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = F.grouped_mm(a, w.mT, offs=offs)
    graph.replay()
    torch.cuda.synchronize()
    return out
```

Qualification rule: if `TurboConfig.cudagraphs` is set and the capture probe fails in a subprocess, the plan must not select `grouped`. Select `tiled` (b) or the custom kernel (c) instead, and record the reason in the manifest.

#### (b) Zero-code fallback: dispatch path `tiled`

`tiled_rows` uses static-shape BMMs, which capture cleanly. Its cost:

| | 103M | 510M proxy |
|---|---|---|
| Rows padded by `tile_geometry` | 59 tiles x 512 = 30,208 rows for 24,576 assignments | 119 x 1,376 = 163,744 rows for 131,072 |
| Extra expert GEMM work | +22.9%, about +0.4 ms | +24.9%, about +18 ms |
| FP32 weight gathers (`up/down.index_select(0, owner)`), forward and backward | about 1.1 GB, about +1.5 to 3 ms | about 30 GB, about +19 ms |
| Net | acceptable for ablations | about +35 to 40 ms per step; not acceptable |

#### (c) Capture-safe grouped GEMM: `kora::grouped_mm`

Register the kernels through `torch.library.triton_op` and launch them with `wrap_triton`, so Inductor inlines them into the graph. There are three kernels:

- forward, 2D x 3D;
- dgrad, 2D x 3D with the transposed weight;
- wgrad, 2D x 2D with a jagged K dimension.

Design rules:

- **Static grid.** Size the persistent grid from static shapes: `NUM_SMS` programs, or `ceil(extent/BM) * ceil(N/BN)` tiles. Each program finds its group by scanning `offs` on the device; E is at most 36, so the scan stays in registers. Programs exit early beyond `offs[-1]`. No host ever reads `offs`.
- **Numerics.** FP32 accumulation. No atomics, so results are deterministic and bit-stable across replays. The wgrad grid is E x ceil(K/BK) x ceil(N/BN), and each program loops over its group's rows with a trip count read on the device. Empty groups write exact zeros, matching the `exact_rows` contract ("empty slices ... receive dense zero gradients").
- **Tail rows.** Rows past `offs[-1]` are written as zeros, which keeps `grouped_rows`'s `torch.where(mask, ...)` semantics. The mask can then be dropped.
- **sm_120 tiling.** Shared memory is about 99 KB per block, so use either BM=128, BN=128, BK=32 with 4 stages (64 KB), or BM=128, BN=64, BK=64 with 3 stages (72 KB). Use 8 warps and BF16 `mma.sync`. sm_100 configurations do not fit.
- **Cheapest alternative to try first.** Use Inductor's own Triton grouped template under `max_autotune`; its capability gate (>= 9.0) passes on 12.0. It autotunes every GEMM in the graph, which costs compile time and can change kernel choices between runs. Pin the chosen configurations after one sweep.

Sketch:

```python
import torch
from torch.library import triton_op, wrap_triton

@triton_op("kora::grouped_mm", mutates_args=())
def kora_grouped_mm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    # a: [M, K] bf16 row-major; b: [E, K, N] bf16 (column-major view ok); offs: [E] int32 on device
    m, k = a.shape
    e, _, n = b.shape
    out = a.new_empty(m, n)
    grid = (NUM_SMS,)                          # static: no host read of offs
    wrap_triton(_grouped_fwd_kernel)[grid](
        a, b, out, offs, m, n, k, e,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), b.stride(2),
        out.stride(0), out.stride(1),
        BM=128, BN=128, BK=32, NUM_SMS=NUM_SMS, num_warps=8, num_stages=4,
    )
    return out

def _setup(ctx, inputs, output):
    a, b, offs = inputs
    ctx.save_for_backward(a, b, offs)

def _backward(ctx, grad):
    a, b, offs = ctx.saved_tensors
    da = kora_grouped_mm(grad, b.mT, offs)      # dgrad, same kernel
    db = kora_grouped_wgrad(a, grad, offs)      # [E, K, N], jagged-K kernel, zeros for empty groups
    return da, db, None

kora_grouped_mm.register_autograd(_backward, setup_context=_setup)
```

#### (d) Device-side transactional guards in place of host `bool()` checks

```python
def update_v25_async(model, opt, loss, routes, valid_tokens_host, e, k, gate):
    # valid_tokens_host: a Python int counted on the CPU batch before upload; no device read
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
    counts = routes[:, :e].sum(1)
    ok = (counts == valid_tokens_host * k).all() & (routes[:, e] == 0).all()
    ok = ok & torch.isfinite(routes).all() & torch.isfinite(grad_norm) & torch.isfinite(loss.detach())
    opt.step_gated(ok)              # every state write is torch.where(ok, new, old)
    model.commit_counts_gated(ok)   # router bias EMA too
    gate.bad |= ~ok
    return grad_norm, ok
```

Rules for the gate:

- **Gate every write.** The consolidated optimizer kernels gate every write: parameters, momentum, `row_ema`, the Sinkhorn state, AdamW moments and step counts, the router bias and the parameter EMA. A rejected step therefore commits nothing.
- **Same fail-closed outcome as today.** The host raises within at most two stats windows, because `gate.bad` is read with the stats ring in (e). No bad update is ever applied.
- **Static checks stay on the host.** `len(routes) == len(model.sites)` is a shape check; keep it there.

#### (e) Async stats ring

```python
class StatsRing:
    def __init__(self, dev, window=50, width=4):
        self.dev_buf = torch.zeros(window, width, device=dev)
        self.host_buf = torch.zeros(window, width, pin_memory=True)
        self.event = torch.cuda.Event()
        self.pending = False

    def put(self, step, *values):                  # values are 0-d device tensors
        i = step % self.dev_buf.size(0)
        self.dev_buf[i] = torch.stack([v.float() for v in values])
        if i == self.dev_buf.size(0) - 1:
            if self.pending:
                self.event.synchronize()           # previous window, long finished
                self.consume(self.host_buf.clone())
            self.host_buf.copy_(self.dev_buf, non_blocking=True)
            self.event.record()
            self.pending = True
```

Use the same ring for `health.record`, the semantic hit counters and `gate.bad`. Time steps with CUDA events that are read one window late, in place of `sync(dev)` plus `perf_counter`.

#### (f) LR on the device and optimizer capture

Keep a device step counter and compute `schedule_factor_v25` on the device. That uses only cosine and min arithmetic, so the captured optimizer graph never bakes in a Python float. Once the optimizer is consolidated (section 4, item 2), capture the whole optimizer step as one CUDA graph over its static flat buffers.

### 2.4 Expected gains

| Change | 103M | 510M proxy |
|---|---|---|
| Capture-safe grouped GEMM: GPU time versus the fallback loop | -1 ms | -10 ms |
| CUDA graphs on forward and backward + device guards + async stats + prefetch | -9 ms | -20 ms |
| **Result** | **66.71 ms, 183.8k tok/s (+15.0%)** | **1,162.8 ms, 112.7k tok/s (+2.6%)** |
| Plus the optimizer consolidated and captured (section 4, item 2) | 59.35 ms, 206.6k tok/s (+29%) | 1,092.5 ms, 120.0k tok/s (+9.2%) |

The gains differ because the kernel sizes differ:

- **At 103M,** most kernels move 25 to 50 MB tensors that sit in L2. They take 5 to 15 us, which is less than their launch cost, so the GPU waits on the CPU.
- **At 4K,** the same kernels move 100 to 400 MB and take 60 to 250 us. Launches hide behind the queue except after a sync.

### 2.5 Probes that settle the root cause

Run these in the next GPU session.

1. `probe_grouped_mm_sync()`. It raises when the fallback runs. Cross-check with `TORCH_CPP_LOG_LEVEL=INFO`, which logs "fallback path for `torch._grouped_mm`".
2. `probe_grouped_mm_capture()`, in a subprocess.
3. Bench mode 3 with the dispatch path forced to `tiled`. It must capture and report about 66 to 70 ms.
4. If probe 1 shows no sync, run one eager step under `torch.cuda.set_sync_debug_mode("warn")`. The warning stack traces then list every synchronizing op.

---

## 3. FP8 architecture

### 3.1 Root cause of the rowwise failure

1. `apply_blackwell_fp8` calls `convert_to_float8_training(..., Float8LinearConfig.from_recipe_name("rowwise"))`. That converts the modules matching `layers.N.{q,kv,out,up,down}` (promoted to `nn.Linear` with shared Parameters) to `Float8Linear`.
2. Under autocast, `Float8Linear.forward` first casts the input to BF16. It then calls `matmul_with_hp_or_float8_args.apply(input, weight.t(), ...)`, which quantizes both operands:
   - the input becomes a `Float8Tensor` presenting BF16;
   - the FP32 master weight becomes a `Float8Tensor` presenting FP32, with an axiswise scale of shape [1, N].
3. Inside that autograd Function, `torch.mm(input_fp8, weight_fp8_t)` runs with autocast still active. `mm` is on autocast's lower-precision list, so autocast casts every FP32-presenting argument to BF16. The weight's `Float8Tensor` therefore receives `aten._to_copy(dtype=torch.bfloat16)`.
4. torchao's `autocast_to_copy` (in `float8_ops.py`) begins with `_assert_tensorwise_scale`, which accepts only a 0-d or [1] scale. The result is "AssertionError: aten._to_copy.default with axiswise scaling is not supported yet", raised at the first converted call, `self.q(z)`.
5. A tensorwise scale is 0-d. The same `_to_copy` simply rewraps the FP8 data with a BF16 presentation, which is why tensorwise traced and compiled. It then failed at capture for the reason in section 2.

### 3.2 Clean fix: an autocast-free island

```python
import torch
from torchao.float8.float8_linear import Float8Linear

class Bf16IslandFloat8Linear(Float8Linear):
    """Float8Linear with autocast off and an explicit BF16 input.

    torchao 0.10 relies on autocast casting the FP32-presenting weight Float8Tensor
    through aten._to_copy, which only accepts tensorwise scales. With autocast off,
    torch.mm sees FP8 operands directly; float8_mm emits input._orig_dtype (BF16).
    """

    def forward(self, x):
        if torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        with torch.autocast("cuda", enabled=False):
            return super().forward(x)

def to_bf16_islands(model):
    for module in model.modules():
        if type(module) is Float8Linear:
            module.__class__ = Bf16IslandFloat8Linear   # same FQN, same Parameter objects
```

What the fix keeps and what it leaves open:

- **Output and gradient dtypes.** The output is BF16 because `float8_mm` uses `a._orig_dtype`. The weight gradient leaves the Function as BF16, and autograd casts it to the FP32 master's dtype, exactly as autocast's BF16 path does today.
- **Nothing else changes.** FQNs and Parameter objects are unchanged, so optimizer partitions, Muon shape groups and checkpoints stay valid. `torch.compile` traces the nested `autocast(enabled=False)`.
- **N1 bypasses FP8 for kv.** N1 computes K and V with `_linear_slice(self, z, self.kv.weight[:kv_half])`, which bypasses the module's forward. Under any FP8 recipe, N1 therefore runs `kv` in BF16 without warning. Route it through the module, or quantize the slices explicitly.
- **Second gate still open.** Rowwise `_scaled_mm` itself must run on sm_120. Probe it at [12288, 512] x [512, 1536] and [65536, 768] x [768, 2304] (section 7).

### 3.3 Tensorwise, rowwise and MXFP8 compared

| Recipe | Scales | Accuracy | sm_120 status | Overheads | Use |
|---|---|---|---|---|---|
| tensorwise | 1 FP32 per tensor (dynamic amax) | lowest; outliers set the scale | compiles today; tensorwise `_scaled_mm` runs on sm_89 and later | the global amax costs an extra full read per tensor unless fused | baseline only |
| rowwise | per activation row, per weight output channel | good | needs the island fix plus a rowwise `_scaled_mm` probe | the row amax fuses into producer epilogues; RMSNorm already has row statistics | recommended dense recipe |
| rowwise_with_gw_hp | rowwise for forward and dgrad; BF16 wgrad | better (wgrad stays BF16) | same as rowwise | avoids quantizing transposed activations column-wise | **start here** |
| MXFP8 (1x32 blocks along K, e8m0) | per block | best; close to BF16 in published sm_100 runs | needs a probe of block-scaled `_scaled_mm` and `_scaled_grouped_mm` on sm_120 | swizzled scale layouts (K/32 rounded up to 4, N rounded up to 128) and more scale traffic; quantization must be fused | follow-up once the probe passes |

### 3.4 FP8 MoE recipe through `F.scaled_grouped_mm`

**Operand contract.** This is the meta registration of `_scaled_grouped_mm` as read in torch 2.9.1; re-check it against 2.14, whose public `F.scaled_grouped_mm` wraps it with explicit scale-recipe arguments.

- A is e4m3, 2D [M, K] and row-major. B is e4m3, 3D [E, K, N] and column-major, that is `w8.mT` of a contiguous [E, N, K]. All strides are 16-byte aligned.
- Scales are FP32 for rowwise, or e8m0 for MXFP8 with blocked layouts. A 2D A takes a 1D contiguous `scale_a` [M]; a 3D B takes `scale_b` [E, N]. Scales are dequantization factors (amax / 448).
- `offs` is required, int32, for any 2D operand. No bias is allowed, and the output is BF16.
- 2D x 2D (wgrad) needs per-group scales along the jagged dimension.

**sm_120 status.** In the 2.9 lineage, `_scaled_grouped_mm` accepted only compute capability 9.0 and 10.0. The same SM_120 CUTLASS FP8 grouped GEMM gap is tracked in vLLM. Probe it first. If it is missing, two fallbacks remain:

- FlashInfer's SM120 groupwise FP8 MoE GEMM, with 1x128 activation scales and 128x128 weight scales;
- a Triton FP8 grouped kernel built on 2.3(c), using `tl.dot` on e4m3 with `mma.sync`.

**Recipe.**

1. **Quantize token rows once, before the gather.** The rowwise scale is per token, so all k copies of a token share it. Gather the FP8 rows together with their scales into the packed layout. This halves the BF16 gather bytes, and top-3 routing adds no quantization work.
2. **Forward up and down.** Call `scaled_grouped_mm(a8, w8.mT, scale_a, scale_w, offs=ends)` with BF16 output. Quantize the ReLU-squared hidden rowwise inside the up-GEMM epilogue.
3. **Dgrad.** Keep a second expert-weight copy quantized along the other axis (per input channel), and quantize dY rowwise in e4m3.
4. **Wgrad.** Start with BF16 `grouped_mm` 2D x 2D, using the capture-safe kernel from 2.3(c). Move to FP8 wgrad with jagged column-wise scales later.
5. **Weight quantization cost.** Quantizing expert weights every step is cheap: 7.1M parameters per MoE layer at 103M and 15.9M at 510M.
6. **Qualification, failing closed to BF16:**
   - uneven, empty, collapsed and max-load groups (`preflight_cases`);
   - output relative Frobenius error at most 0.06 against BF16;
   - dA cosine at least 0.995;
   - exactly zero gradients for empty groups;
   - the capture probe;
   - a 2k-step loss-parity run before any long run.

**Alignment.** 384, 512, 576, 768 and 864 are all multiples of 16. `ALIGN=16` in `group_plan` meets the 16-byte stride rule for FP8 (16 elements) and for BF16.

**Per-shape view** (rows per expert are means; at 510M they are per microbatch):

| Experts | d | Rows per expert | Up GEMM per expert | Expert GEMM FLOP per step | BF16 time | FP8 fwd+dgrad, net, fused quantization | Verdict |
|---|---|---|---|---|---|---|---|
| 12x576 top-2 (F0) | 512 | 2,048 | 2048x512x576 (1.21 GFLOP) | 0.696 TFLOP | about 2.6 ms | -0.3 to +0.3 ms | no |
| 18x384 top-3 (G1) | 512 | 2,048 | 2048x512x384 (0.81 GFLOP) | 0.696 TFLOP | about 2.8 ms | about 0; requires quantize-before-gather | no |
| 24x576 top-2 | 768 | 5,461 | 5461x768x576 (4.83 GFLOP) | 16.7 TFLOP | about 56 ms | -9 to -12 ms | yes, after fusion |
| 24x864 top-2 (the proxy) | 768 | 5,461 | 5461x768x864 (7.25 GFLOP) | 25.1 TFLOP | about 74 ms | -15 to -17 ms | yes, after fusion |
| 36x576 top-3 | 768 | 5,461 | 5461x768x576 (4.83 GFLOP) | 25.1 TFLOP | about 78 ms | -13 to -16 ms (-10 to -13 without quantize-before-gather) | yes, below 24x864 |

At 103M each expert GEMM has K=512 and about 2k rows. The FP8 pipeline barely starts before the tile is done, so quantization eats the gain.

### 3.5 Honest ROI

**103M.**

- GEMMs are 13 ms of the 76.7 ms step (17%). The eligible dense and expert GEMMs take 10.6 ms.
- At best, FP8 runs 1.3x faster on K=512 shapes, a gross saving of -2.4 ms. Quantization still costs about 0.9 ms even when fused, leaving **-1.5 ms net**: Tier B goes from 40.35 to 38.85 ms, 304k to 316k tok/s (+4%).
- With unfused quantization the gain is zero or negative.
- **Verdict:** stay on exact BF16 at 103M. Ablation integrity is worth more than +4%.

**510M proxy, after Tier B.**

- Eligible time: trunk 2D GEMMs 136 ms plus experts 74 ms = 210 ms. The LM head stays BF16.
- FP8 for forward and dgrad: -42 ms, giving 787.5 ms and 166.4k tok/s (+5.3%).
- Full FP8 including wgrad: -60 ms, giving 769.5 ms and 170.3k tok/s (+7.8%). At best -70 ms and 172.6k tok/s.
- Before the BF16 fusions (unfused quantization): -10 to -20 ms (+1 to 2%).
- **Verdict:** FP8 is the last lever, applied after section 4 items 1 to 4, and only with fused quantization. Recheck loss parity at every recipe step.

---

## 4. Ranked fusion bottlenecks

Ranking is by step time saved at the scale that dominates spend (510M), weighted by risk. Values are central projections with ranges. "Inductor today" says what the current `torch.compile` already fuses.

| Rank | Item | 103M (ms) | 510M proxy (ms) | 510M real (ms) | VRAM delta | Risk | Inductor today |
|---|---|---|---|---|---|---|---|
| 1 | Layer-boundary fusion: mHC2 + CanonConv + RMSNorm + DepthRoute + residual | -9 (-7 to -11) | -130 (-110 to -150) | -505 (-420 to -560) | -2.4 GB at 103M; -22 GiB per B16x4096 microbatch (real) | medium | partial (see note 1) |
| 2 | Consolidated NorMuon with symmetric-Gram polar5 | 12.86 -> 5.5 (-7.4) | 100.3 -> 30 (-70) | about 55 -> 30 | -1.4 GB of concatenation workspaces at 103M; more at 510M | low to medium | partial (see note 2) |
| 3 | MoE dispatch gather/scatter fusion (not in the brief's list) | -2.5 | -85 (-65 to -100) | -85 | -0.3 GB at 103M; -6 GiB per microbatch at 510M | medium | partial (see note 3) |
| 4 | Liger-style fused LM head + mix_nll + z_loss + ConfidenceGuard | -4.0 (-3.5 to -4.5) | -30 (-25 to -35) | -60 (-55 to -65) | -0.8 to -1.2 GiB at 103M; at 510M -1 to -2 GiB versus chunked CE, -8 to -16 GiB versus un-checkpointed tiles | medium | no |
| 5 | Tiled FlashCopyDoc + FlashWitness | -1.0 (-0.8 to -1.5) | n/a (the proxy has no T^2 CopyDoc) | -55 (-40 to -75) single head; -80 to -150 for N4 dual | -6 to -9 GiB per microbatch (dual: -13 to -19) | high | no (materializes [B,T,T]) |
| 6 | SharedSemBank shortlist + gather fusion | -1.5 (-1.2 to -2.5) | -15 (-10 to -20) | -20 | small (-0.1 to -0.5 GiB) | medium (tie-breaking) | partial (see note 6) |
| 7 | Cliffs to avoid: G1, N1, N4 | costs, not savings | | | | | |

Notes on the "Inductor today" column:

1. Inductor fuses the pointwise chains. It splits at the N=4 HyperConnection projection, which lowers to an extern mm, and around the Canon shift and the DepthRoute bmm. Both FP32 streams are materialized at every split.
2. Each shape group is compiled, but there is no batching across groups, no symmetric Gram, and the concatenate and copy traffic stays outside the graph.
3. The `index_copy` and `index_select` around the extern GEMM are fusion barriers.
6. `topk` is an extern barrier.

### Item 1: layer-boundary fusion (mHC2 + CanonConv + RMSNorm + DepthRoute)

**Forward: one kernel per layer boundary, per (row tile, T tile).** It:

- reads the two FP32 streams once;
- computes `rms_norm` over 2d and the four HyperConnection controls, as N=4 dot products in registers, with their sigmoids;
- applies the stream mix (`write`, and `read_streams` at 0.6/0.4);
- runs CanonConv's 4-tap causal filter with the `rel` mask, tiling over T with a 3-row halo;
- applies the block RMSNorm and the DepthRoute bank read (stride-3 banks, K small, held in registers);
- writes the BF16 GEMM input, plus optional FP8 and its rowwise scale for section 3.

It saves only the two streams and the per-row statistics.

**Backward.** A matching kernel recomputes the elementwise intermediates.

**Gains.**

- At 103M it removes most of the 24.35 ms trunk elementwise bucket's round trips.
- On the real 510M graph, unfused trunk elementwise is about 790 ms, and fusion takes it to about 285 ms. That is the single largest lever on the real graph.
- **It is also what lets the real graph fit B16x4096 on 96 GB.**

**Exactness.** FP32 arithmetic is identical up to reduction order. Verify maximum absolute error and per-row statistics against the eager module.

### Item 2: consolidated NorMuon (12.86 -> 5.5 ms at 103M, 100.3 -> 30 ms at 510M)

**Today.** `FastMuon` concatenates parameters, gradients, buffers and EMA for each of its 15 shape groups (76 tensors, 84,688,896 numel). It runs `_polar5_and_norm_impl` per group and copies three tensors back. About 7 to 8 GB moves per step, around a 1.125 TFLOP polar5 that already runs in BF16 (`v11_optim.polar5`).

**Design.**

- **Persistent buffers.** Keep flat FP32 buffers per shape class. Parameters, momentum and `row_ema` live there permanently, so there is no concatenation or copy-back. Gradients are gathered once by a fused multi-tensor kernel.
- **Symmetric polar5.**
  - Compute A = X X^T with a Triton kernel that computes only the upper-triangle tiles and mirrors them; do the same for A^2. Then compute X <- aX + (bA + cA^2)X as one GEMM with a fused epilogue.
  - Batch each shape class with zero padding. Zero rows leave the polar factor of the real block unchanged, so padding is exact, provided the adaptive branch's `energy = gram.diagonal().mean()` divides by the true short side `r_true`. That line is `v11_optim.py`, line 83.
  - Without `r_true`, padding silently changes the expansion schedule.
- **Row normalization, CWD and update in one pass.** Run NorMuon row normalization, cautious weight decay and the parameter update as one pointwise kernel over the flat buffer. It reads polar, `row_ema` and parameters, and writes parameters, `row_ema` and momentum.
- **Sinkhorn.** For BalancedNesterov's 11 alternating normalizations, keep the matrix fixed and iterate on row and column scale vectors: 11 reads of the matrix plus 1 write, instead of 11 reads and 11 writes.
- **AdamW and capture.** Fold AdamW in as a gated foreach kernel. Capture the whole step as one graph (2.3f).

**Projection.**

| Component | 103M | 510M |
|---|---|---|
| Symmetric polar5 compute | 0.767 TFLOP at about 300 TFLOP/s = 2.6 ms | 6.49 TFLOP at about 400 TFLOP/s = 16.2 ms |
| Update traffic | 2.4 GB = 1.5 ms | 12.3 GB = 7.7 ms |
| Sinkhorn | 0.5 ms | 1.5 ms |
| AdamW, miscellaneous and launches | 0.6 ms | about 2 to 4 ms |
| **Total** | **about 5.2 to 5.5 ms** | **about 27 to 30 ms** |

At 103M every polar5 X matrix fits in L2, so polar5 runs close to its compute floor.

### Item 3: MoE dispatch gather/scatter fusion

The changes:

- Gather rows by `order // k` inside the grouped GEMM's A loader, using `cp.async` per row; sm_120 has no TMA gather.
- Fuse ReLU-squared and the tail mask into the up-GEMM epilogue.
- Fuse the router-weight scaling into the down-GEMM epilogue, which writes [N, k, d] in token order, so no `restore` step is needed.
- Fold the k-combine into the next boundary kernel (item 1).

Together these remove the packed `zeros` + `index_copy`, the `index_select` and `restore`, and their saved buffers. The result is deterministic without atomics.

At 510M the dispatch bucket moves about 10 GB per layer per microbatch; fusion cuts that by about 3x.

### Item 4: fused LM head + mix_nll + z_loss + ConfidenceGuard

Use a two-pass chunked kernel.

**Forward, per chunk.** Chunk sizes: 2,048 rows at V=16,384 (67 MB of BF16 logits) or 1,024 rows at V=32,768 (64 MiB). Either way the chunk stays in L2. For each chunk:

1. Run the GEMM.
2. Compute per-row log-sum-exp, the target logit, the row max (peak) and the z term.
3. Mix with the CopyDoc mass in log space, as `mix_nll` does.
4. Apply the ConfidenceGuard gate, computed from the detached peak and `guard_weight`.
5. Save only the per-row scalars.

**Backward, per chunk.**

1. Recompute the logits GEMM.
2. Form dlogits = coefficient_row x (softmax - onehot), plus the z-loss term.
3. Immediately compute dX = dlogits W and dW += dlogits^T X.

This adds one extra head GEMM per step, already counted in the 328.3 MFLOP per token, and keeps logits out of HBM entirely. Computing the gradient inside the forward, as Liger does, would also work, but it couples the kernel to the loss weights; the two-pass form keeps autograd semantics.

**Why not use the freed memory for B32 at 4K.** B32x4096 at 510M needs about 50 GiB more than fused CE frees on the proxy. After CUDA graphs, B32 buys only 1 to 2% over B16. Spend the freed VRAM on fitting the real v2.5 graph at B16, not on B32.

### Item 5: tiled FlashCopyDoc + FlashWitness at 4K

**Today.** CopyDoc and Witness materialize dense [B,T,T] FP32 tensors: `document_mask`, `legal`, `same`, `two`, score, raw, previous, diagonal, ratio, local, att and high, plus `target_mass = alpha * (src == y)`. At B16 and T=4096 each such tensor is 1 GiB.

**Design.**

- **Forward.** Tile 128 queries x 64 keys with an online softmax, computing the document and legal masks in-kernel from document ids. Accumulate the copy target mass, the sum of att x [src_j == y_i], as an extra output channel, along with the peak and sharpness statistics.
- **Witness.** It needs the previous-row (diagonal) alignment. That takes a second forward pass over a saved per-row L0 vector.
- **Backward.** Three kernels: dQ, dK, and the witness terms.

**Why FlexAttention is not enough.** Its `score_mod` and `mask_mod` cannot return the per-row peak and witness statistics. The main copy mass alone could come from two Flex calls with `return_lse`: the LSE under a match mask minus the full LSE. That is a cheaper partial step, worth a probe if torch 2.14 supports LSE gradients.

### Item 6: SharedSemBank shortlist + gather fusion

- Keep the FP32 side-score GEMMs (k1/k2) in cuBLAS.
- Fuse the rest into one kernel per (token, head): `topk(8)` on each side, 8x8 pair scores, `topk(8)`, the bonus, `topk(4)`, the value gather from `Embedding(h*n*n, v)` and the weighted sum.
- Add deterministic tie-breaking (lowest index) to both the reference and the kernel.
- Qualify for 100% route agreement, including adversarial tied inputs.

### Item 7: cliffs (iso-FLOP is not iso-time)

- **G1, 18x384 top-3 at 103M.**
  - Measured -0.74% in Stage 1A (129,373 versus 130,343 tok/s).
  - That matches the model: 1.5x dispatch rows cost about +1.0 ms; expert polar FLOPs drop 28.6% (0.838 -> 0.598 TFLOP), saving about -0.7 ms.
  - The 510M analogue, 36x576 top-3, costs +60 ms (+5%) on today's dispatch, or +20 ms (+2.4%) with fused dispatch and quantize-before-gather.
- **N1, CrossBus: +8 to 15% step time at 103M at the same FLOPs.** Causes:
  - four extra FP32 norms per layer over [B,T,d] (`z_k`, `z_v`, `z_shared`, `z_router`);
  - K and V as two N=256 GEMMs through `_linear_slice`, which also defeats FP8 on `kv`;
  - Canon applied only to `z_q`;
  - `z_shared` differs from the expert input, so there is no shared prologue.
- **N4, DualCopyDoc.**
  - 2 x 32 heads, with dense `log_dist` and `is_self` [1,T,T], plus per-head score, witness, att, peak, sharpness and the alpha mix.
  - At 4K: +45 to 90 ms per step and +7 to 10 GiB per microbatch, an out-of-memory risk at B16. At 1K: +1 to 2 ms.
  - Viable only after item 5.
- **N2, N3, N5:** under 2% each at both scales. N5 adds `mod_a` and `mod_b` and a u2 term on the SemBank path. N3 reuses the routed-expert dispatch.

---

## 5. Projected ceilings

1,000 CU on G4 = 291,498 s. "At 92%" applies the planning duty factor. Tokens are counted as the benches count them: 12,264 per step at 103M and 131,072 per step at 510M.

| Configuration | ms per step | tok/s | B tokens per 1,000 CU | At 92% |
|---|---|---|---|---|
| 103M baseline BF16 (**measured**) | 93.77 | 130,784 | 38.12 | 35.07 |
| 103M T1+T2 (**measured**) | 76.71 | 159,868 | 46.60 | 42.87 |
| 103M + capture-safe grouped GEMM + graphs + guards | 66.71 | 183.8k | 53.59 | 49.30 |
| 103M Tier A (+ consolidated NorMuon) | 59.35 | 206.6k | 60.23 | 55.42 |
| 103M Tier B central | 40.35 | 303.9k | 88.60 | 81.51 |
| 103M Tier B range | 44.35 to 35.35 | 276.5k to 346.9k | 80.6 to 101.1 | 74.2 to 93.0 |
| 103M Tier B + FP8 (not recommended) | 38.85 | 315.7k | 92.02 | 84.66 |
| 103M serial roofline, current op set | 24.7 | 496.5k | 144.7 | 133.2 |
| 510M proxy, Global 4K B16x4096 x2 (**measured**) | 1,192.8 | 109,887 | 32.03 | 29.47 |
| 510M proxy + grouped GEMM + graphs | 1,162.8 | 112.7k | 32.86 | 30.23 |
| 510M proxy Tier A | 1,092.5 | 120.0k | 34.97 | 32.17 |
| 510M proxy Tier B central | 829.5 | 158.0k | 46.06 | 42.38 |
| 510M proxy Tier B range | 882.5 to 782.5 | 148.5k to 167.5k | 43.3 to 48.8 | 39.8 to 44.9 |
| 510M proxy Tier B + FP8 (forward + dgrad) | 787.5 | 166.4k | 48.52 | 44.64 |
| 510M proxy Tier B + FP8 (full) | 769.5 | 170.3k | 49.65 | 45.68 |
| 510M real v2.5 graph, unfused (projected; needs B8 x A4) | about 1,628 | about 80.5k | 23.47 | 21.59 |
| 510M real v2.5 graph, Tier B | 847.8 | 154.6k | 45.07 | 41.46 |
| 510M real v2.5 graph, Tier B + FP8 | 787.8 | 166.4k | 48.50 | 44.62 |
| 510M serial roofline (proxy op set) | 453 | 289.3k | 84.34 | 77.60 |
| Reference: 510M SWA 3:1 (**measured**; an architecture change) | 1,073.6 | 122,088 | 35.59 | 32.74 |

How the tiers decompose:

- **103M Tier A** = T2 - 9 (bubbles) - 1 (grouped GEMM) - 7.36 (optimizer).
- **103M Tier B** additionally subtracts:

  | Item | Central | Range |
  |---|---|---|
  | Boundary fusion | -9 | -7 to -11 |
  | Fused CE | -4 | -3.5 to -4.5 |
  | Dispatch | -2.5 | -2 to -3 |
  | SemBank | -1.5 | -1.2 to -2.5 |
  | CopyDoc | -1 | -0.8 to -1.5 |
  | Eager cleanup | -1 | -0.5 to -1.5 |

- **510M proxy Tier A** = measured - 30 (grouped GEMM + graphs) - 70.3 (optimizer).
- **510M proxy Tier B** additionally subtracts:

  | Item | Central | Range |
  |---|---|---|
  | Fused CE | -30 | -25 to -35 |
  | Boundary fusion | -130 | -110 to -150 |
  | Dispatch | -85 | -65 to -100 |
  | SemBank | -15 | -10 to -20 |
  | Miscellaneous | -3 | 0 to -5 |

**Upside outside the tiers at 510M:** sm_120 Flex tuning, -60 to -140 ms. Attention is still 38% of the Tier B step. On real packed documents, document BlockMasks give about -140 ms; this is already counted in the real-graph rows.

---

## 6. kora-rs CUDA inference on G4

**Today** (`kora/kora_rs/cuda/kora_cuda.cu`; archives `kora_rs_g4_step10_q4_eval.json` and `kora_rs_g4_bench.json`).

The decode path:

- The Q4_0 checkpoint is expanded to FP32 at upload (`add_tensor`).
- cuBLAS runs with `CUBLAS_PEDANTIC_MATH` and `CUBLAS_COMPUTE_32F_PEDANTIC` (Sgemv for MTP at n=1).
- The decode step is captured into a graph of about 200 nodes. Several kernels run as a single block: `rmsnorm`, `confidence_guard`, `copydoc` per row.
- `gqa_decode_attn` launches n x h = 12 blocks at B1, with `THREADS=128` and `MAX_T=4096`.

Archived B1 and B64 throughput:

| Mode | tok/s |
|---|---|
| B1 greedy, with graph | 569.5 (the brief quotes 545) |
| B1 greedy, without graph | 441 |
| B1 speculative (acceptance 0.969) | 777.1 |
| B64 greedy | 23,375 |
| Serve SSE | 824.5 |

**Why it is slow.** Kora-150M (16 layers, d=768, GQA 12/4, SwiGLU 2560, V=32,768) reads about 146M dense parameters per token:

| Weights | Bytes per token | DRAM floor | Ceiling at B1 | Fits the 128 MiB L2 |
|---|---|---|---|---|
| FP32 (today) | 585 MB | 366 us | 2.7k tok/s | no |
| BF16 | 292 MB | 183 us | 5.5k tok/s | no |
| Q8_0 | 155 MB | 97 us | 10.3k tok/s | no |
| Q4_0 | 82 MB | 51 us from DRAM | latency-bound when L2-resident | yes |

Today's 1.76 to 1.83 ms per token is 4.8x off even the FP32 DRAM floor. B1 decode is bound by latency, not bandwidth: graph-node dependency gaps, single-block kernels and serial GEMVs.

**Plan to reach 10,000+ tok/s at B1.**

| Stage | Change | Time per token | B1 greedy tok/s |
|---|---|---|---|
| S0 (today) | as above | 1.76 to 1.83 ms | 545 to 570 |
| S1 | resident BF16, Q8_0 or Q4_0 weights with fused-dequant GEMV across all 188 SMs (128-bit loads, a warp per row tile); single-block kernels widened | about 0.5 ms | 1.8k to 2.2k |
| S2 | about 4 fused kernels per layer (norm + QKV + RoPE; split-context flash-decoding with at least 188 CTAs; out-projection + residual + norm + gate/up + activation; down + residual); a parallel vocabulary head with a two-stage argmax; programmatic dependent launch | about 0.22 to 0.25 ms | 4k to 4.5k |
| S3 | persistent megakernel, one launch per token, grid barriers between stages; Q4_0 weights (82 MB) pinned in L2 through the persisting-L2 access policy window (check `persistingL2CacheMaxSize`; if the window is smaller, set `hitRatio` = window/size) | 70 to 100 us | **10k to 14k** |
| S3 + MTP | the MTP head drafts 1 token and 2 are verified per step, with the measured 0.969 acceptance | | 17k to 24k effective |

**Scaling to 510M at Q4_0.**

- The active read is about 66 MB per token: a 48 MB trunk, which can be pinned in L2, plus about 18 MB of routed experts streamed from DRAM (about 11 us).
- The full 263 MB does not fit in L2.
- The same megakernel design reaches about 8k to 12k tok/s at B1.

**Batched serving (B64).**

- Move to Tensor Core GEMMs: cublasLt with BF16 inputs and FP32 accumulation, or FP8, in place of pedantic FP32. Use a BF16 (or FP8) KV cache and flash-decoding.
- Per step: weights take about 0.18 ms (BF16), KV at a 2K context about 0.33 ms, and compute about 0.05 ms. That projects 23k -> 80k to 105k tok/s.
- At long contexts B64 is bound by KV bandwidth; FP8 KV halves that term.

**Parity contract.**

- Keep pedantic FP32 as the exact reference mode and oracle.
- Add a fast mode that must meet greedy token agreement of at least 99.5% against the reference on the fixed eval set, plus a bounded maximum absolute logit difference.
- Gate releases on both.

---

## 7. Verification checklist for the next GPU session

Run one process per probe and record each result in the manifest.

1. **Grouped GEMM host sync** (`probe_grouped_mm_sync`, plus `TORCH_CPP_LOG_LEVEL=INFO`). Pass: the fast path. Fail: the fallback, which confirms 2.1.
2. **Grouped GEMM capture** (`probe_grouped_mm_capture`), in a subprocess.
3. **`F.scaled_grouped_mm` and `torch._scaled_grouped_mm` on sm_120** at the F0 and 510M expert shapes: supported, or the capability error?
4. **Rowwise and MXFP8 `_scaled_mm` on sm_120** at [12288, 512] x [512, 1536] and [65536, 768] x [768, 2304]: run, match BF16 within 0.06 relative error, and time it.
5. **Bench mode 3 with the dispatch path `tiled`**: capture must succeed, at about 66 to 70 ms per step.
6. **The `Bf16IslandFloat8Linear` swap** in mode `fp8_gw_hp`: it compiles, and loss parity holds over 2k steps against BF16.
7. **A `torch.profiler` trace** of 5 steps at 103M and 2 at the 510M proxy, to replace the +-30% bucket attributions in 1.2 and 1.3 with measurements.
8. **A FlexAttention `kernel_options` sweep at 4K on sm_120** (shared memory about 99 KB per block): forward BLOCK_M/BLOCK_N in {64, 128} x {32, 64}, `num_stages` in {2, 3}, and the backward block sizes. Report TFLOP/s against the 130 TFLOP/s baseline.

---

## Sources

- [NVIDIA RTX PRO 6000 Blackwell Server Edition (product page, en-us)](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition.md)
- [NVIDIA RTX PRO 6000 Blackwell Server Edition (product page, en-in)](https://www.nvidia.com/en-in/data-center/rtx-pro-6000-blackwell-server-edition/)
- [NVIDIA RTX PRO 6000 Blackwell Server Edition datasheet (PDF)](https://www.akamai.com/site/en/documents/corporate/nvidia-rtx-pro-6000-blackwell-server-edition-datasheet.pdf)
- [vLLM issue 43507: SM_120 CUTLASS FP8 grouped GEMM gap](https://github.com/vllm-project/vllm/issues/43507)
- [FlashInfer `moe_gemm_fp8_nt_groupwise` (SM120 groupwise FP8 MoE GEMM)](https://docs.flashinfer.ai/generated/flashinfer.grouped_mm.moe_gemm_fp8_nt_groupwise.html)
