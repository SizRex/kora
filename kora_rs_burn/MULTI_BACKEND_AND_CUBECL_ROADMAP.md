# Kora v3.0 on Burn 0.22.1 and CubeCL 0.11.4

**Engineering roadmap | 2026-12-27 | Design and static audit**

The first target is a full training step at **B=1, T=4096 on a 24 GiB RX 7900 XTX**, including backward, accumulation and a warmed Optim510M update. Aim below **20,000,000,000 bytes** (18.626 GiB). The proposed checkpointed allocation plan charges **15.58 GiB**, including a 4 GiB contingency. This is a design budget. The current dense attention path cannot inherit that claim.

**Decisions**

1. Keep one runtime-dispatched model with FP32 masters. Resolve precision after selecting the device. Use F16 and dynamic loss scaling on Windows Vulkan, native BF16 operands with FP32 accumulators on qualified HIP/CUDA devices, and FP32 on Flex.
2. Remove quadratic storage from **both** attention paths and bound the CE backward workspace before tuning block fusions. A single saved 16-bit GQA probability operand per layer already totals **5.25 GiB** at flagship B=1, T=4096.
3. Preserve gradients through both Witness paths. Make MoE capacity semantics explicit. The current Rust implementation can discard assignments. The production Python model is dropless.
4. Distinguish exact tensor sizes from allocation peaks. All arithmetic below is reproducible from shapes. No build, test, hardware probe, kernel compilation, timing or device-memory measurement was performed for this document. Code blocks describe future changes.

## 1. Baseline and backend selection

### 1.1 What the installed versions actually expose

The source references below are relative to the installed Cargo registry source directory. The project lockfile resolves `burn` and its components to `0.22.1`, `cubecl` and its components to `0.11.4`, and `cubek` to `0.3.1`. A package appearing in the lockfile does not establish that its feature is enabled. The current [manifest](Cargo.toml) enables Flex, Vulkan, fusion, autotune, autodiff and persistence on Burn with default features. [main.rs](src/main.rs) selects Flex or Vulkan. [train.rs](src/train.rs) already uses autodiff, conditional Balanced checkpointing and an optional F16 scaler.

| Decision | Installed evidence and implication |
|---|---|
| Rust and feature forwarding | `burn-0.22.1/Cargo.toml` specifies edition 2024 and Rust 1.95. `std` and `optim` are defaults. `optim` implies `autodiff`. `extension` exposes `burn::backend` and the tensor dispatch bridge. `cubecl` alone exposes a re-export. |
| Runtime choice | `burn-tensor-0.22.1/src/device.rs` defines `Device::flex()`, `Device::vulkan(DeviceKind::DiscreteGpu(i))`, `Device::rocm(i)` and `Device::cuda(i)` under feature gates. The current `wgpu_options()` path additionally supports `tasks_max` and fallible initialization. |
| GPU stack | `burn-{wgpu,rocm,cuda}-0.22.1/src/lib.rs`, `burn-dispatch-0.22.1/Cargo.toml` and `burn-cubecl-0.22.1/src/{lib,backend}.rs` use a common `CubeBackend` and `CubeTensor`. `Cube` becomes `Fusion<CubeBackend>` with fusion. All three share the same operation implementations. Flex is separate from the CubeCL `cpu` feature. |
| Feature names | `burn/vulkan` includes `wgpu`. `burn-wgpu/vulkan` reaches `cubecl/vulkan` then `wgpu-spirv`. `burn/rocm` reaches `burn-cubecl/hip` and `cubecl/hip`. CubeCL also accepts `rocm` as an alias. `burn/cuda` reaches `cubecl/cuda`. See all four facade manifests and `cubecl-0.11.4/Cargo.toml`. |
| Autotuning | `burn-core-0.22.1/Cargo.toml` forwards `autotune`, `fusion` and `persistence` to enabled backends. `burn-rocm` by itself has different defaults from `burn-cuda`. Enable the required behavior explicitly. `autotune-checks` is a separate diagnostic feature. |

### 1.2 Proposed manifest

Use an optional kernel layer so backend bring-up can be compared with the tensor implementation in the same checkout. The fragment replaces the existing Burn dependency and preserves unrelated dependencies and profiles.

```toml
[features]
default = ["flex", "vulkan"]
flex = ["burn/flex"]
vulkan = ["burn/vulkan", "gpu"]
rocm = ["burn/rocm", "gpu"]
cuda = ["burn/cuda", "gpu"]
gpu = ["burn/fusion", "burn/autotune", "burn/persistence"]
kernels = ["burn/extension", "dep:burn-cubecl", "dep:cubecl"]

[dependencies]
burn = { version = "=0.22.1", default-features = false, features = ["std", "optim", "autodiff"] }
burn-cubecl = { version = "=0.22.1", optional = true, default-features = false, features = ["std"] }
cubecl = { version = "=0.11.4", optional = true, default-features = false, features = ["std", "stdlib"] }
```

Cargo feature unification carries the device runtime and fusion into the same `burn-cubecl` and `cubecl` packages. Use one version of each in the resolved graph. Reject `gpu` or `kernels` without at least one of `vulkan`, `rocm`, `cuda`. Reject an empty backend set. Keep the low-level extension module behind `#[cfg(feature = "kernels")]`. In Flex-only builds route directly to the existing tensor functions.

| Build profile | Project features with defaults disabled | Device and prerequisites |
|---|---|---|
| CPU parity | `flex` | Native Rust toolchain and linker. No GPU runtime. Use this profile for fixture generation, serialization and gradient oracles. |
| Windows RX | `flex,vulkan` (same as default), optionally `kernels` | x64 MSVC toolchain, Windows SDK, current AMD Vulkan driver and loader. Keep `Device::wgpu_options().device_kind(DeviceKind::DiscreteGpu(0)).graphics_api(WgpuBackend::Vulkan)`. Set any task limit before `init()`. Confirm the adapter and shader capabilities. |
| Linux RX | `flex,rocm,kernels` | Linux Rust target, C++ build tools, compatible Radeon ROCm runtime and device libraries. Ensure GPU access on the host. Select `Device::rocm(0)`. |
| WSL2 RX | `flex,rocm,kernels` built in the Linux distribution | Match the Windows host driver, WSL kernel, Ubuntu and Radeon package versions using [AMD's WSL matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html). Use the guest's Linux toolchain and libraries. Validate independently of native Linux. A working Windows PyTorch wheel is insufficient evidence for this runtime. |
| Linux H100 / B200 | `flex,cuda,kernels` | Linux Rust and C++ tools, a compatible NVIDIA driver, toolkit math bitcode and a working driver PTX JIT for the target. Select `Device::cuda(0)`. |

For a GPU-only artifact, omit `flex` after gating Flex-only CLI commands, fixtures and tests. Audit `Device::flex()` in `main.rs`, `train.rs`, `kbin.rs`, `posttrain.rs` and tests. Gate `wgpu::WgpuBackend`, both Vulkan-specific benchmark entry points, device selection, defaults and help text. Avoid compiling references to unavailable constructors even inside unreachable match arms. Preserve the existing CPU default where Flex is present. For GPU-only builds choose the sole enabled runtime or require an explicit device if several exist. Keep `--device gpu` as a Vulkan alias only where unambiguous. Never initialize other runtimes just to choose precision.

**Build versus runtime.** The Burn CUDA and ROCm facades load vendor libraries dynamically. Both CubeCL runtime manifests depend on `cubecl-llvm` even when the optional C++ compiler is selected. Its `build.rs` builds native C++ shims, links LLVM, and links LLD components for AMDGPU. The locked `tracel-llvm-bundler 23.1.0-5` obtains prebuilt LLVM. Plan a supported build host, a writable toolchain cache and network access or a pre-provisioned bundle. Keep Windows and Linux build outputs separate.

- `cubecl-{hip,cuda}-0.11.4/src/compiler.rs` select LLVM by default. `cubecl/hip-cpp` and `cubecl/cuda-cpp` change the default to HIP RTC and NVRTC respectively. These alternatives need compatible RTC libraries and headers. `hip-rocwmma` and `cuda-ptx-wmma` are separate options. None are required in the initial manifest.
- `cubecl-hip-sys-7.14.6085002/src/dynamic.rs` opens **both** `libamdhip64` and `libhiprtc`. It searches `ROCM_PATH` and `HIP_PATH` roots and their `lib` directories, then the loader path. Supply the development symlinks if only a different versioned soname is installed. `cubecl-llvm-0.11.4/src/amdgpu/device_libs.rs` also resolves AMD bitcode including `ocml.bc`.
- `cubecl-llvm-0.11.4/src/nvptx/libdevice.rs` resolves `nvvm/libdevice/libdevice.10.bc` via `CUDA_PATH` or conventional locations when a math operation requires it. A driver-only container may initialize successfully and later fail on math kernels. Include transcendental functions in qualification.

### 1.3 One precision contract

Replace `amp_f16: bool` throughout the call chain. Parse `--precision auto|f32|f16|bf16` separately from device choice. Preserve `--amp` as auto and `--f32` as explicit FP32. Resolve once on the selected base device, before model allocation. Use an always-defined logical runtime enum for policy and feature-gated constructors for device creation.

```rust
use burn::tensor::{Device, FloatDType};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AmpPrecision { F32, F16, Bf16 }

impl AmpPrecision {
    fn operand(self) -> FloatDType {
        match self {
            Self::F32 => FloatDType::F32,
            Self::F16 => FloatDType::F16,
            Self::Bf16 => FloatDType::BF16,
        }
    }

    fn needs_scaler(self) -> bool { self == Self::F16 }
}

enum RuntimeKind { Flex, Vulkan, Rocm, Cuda }

fn auto_precision(kind: RuntimeKind, device: &Device, native_bf16: bool) -> AmpPrecision {
    match kind {
        RuntimeKind::Rocm | RuntimeKind::Cuda
            if native_bf16 && device.supports_dtype(FloatDType::BF16) => AmpPrecision::Bf16,
        RuntimeKind::Vulkan
            if device.supports_dtype(FloatDType::F16) => AmpPrecision::F16,
        _ => AmpPrecision::F32,
    }
}
```

`native_bf16` is a qualification result for the adapter, driver, runtime, compiler and kernel revision. Require a supported BF16 x BF16 to FP32 matrix configuration and a successful forward/backward sentinel with finite, accurate results. Check `client.properties().features.matmul.{cmma,mma}` for the operand/accumulator triple in the raw Cube adapter. `Backend::dtype_usage` can report `DTypeUsage::Accelerated` even for a match on just one operand. Confirm the chosen GEMM implementation in the launch trace. Cache the qualification result with that identity. Do the analogous arithmetic and correctness check for Vulkan F16. If auto falls back, report the reason and recalculate memory before allocating. Reject unsupported explicit requests. Never silently reroute to another device.

| Runtime | Why this policy is justified |
|---|---|
| Vulkan | `cubecl-wgpu-0.11.4/src/backend/vulkan.rs` registers F16 depending on `shader_float16` and 16-bit storage. BF16 can expose conversion, buffer and dot-product usage without general arithmetic. `burn-cubecl/src/backend.rs::supports_dtype` requires all four usage classes including arithmetic. Do not select BF16 on a buffer flag. F16 arithmetic alone does not guarantee cooperative matrix acceleration. |
| HIP | `cubecl-cpp-0.11.4/src/shared/base.rs::register_supported_types` includes BF16. `hip/mma/wmma_intrinsics_compiler.rs` registers 16x16x16 BF16/BF16/F32 on WMMA-capable targets. `cubecl-hip/src/runtime.rs` applies the device probe and compiler restrictions. Qualify gfx1100 on each installation. |
| CUDA | `burn-cuda-0.22.1/src/lib.rs` includes a BF16 support test. `cubecl-cuda/src/runtime.rs` and `cubecl-llvm/src/shared/lowered_features.rs` determine usable matrix instructions. LLVM keeps BF16 with FP32 accumulation and filters cube MMA, TMA, clusters, async copy and BF16 atomics. Avoid depending on those filtered features. |
| Flex | FP32 is the correctness policy regardless of what other storage types the device can represent. |

**Migration boundaries**

- Use `AmpLinear::forward_2d/3d` for eligible projections. Cast both matmul operands to `precision.operand()` and return FP32 before bias or residual addition. Audit explicit casts in [model.rs](src/model.rs), [moe.rs](src/moe.rs), [copy.rs](src/copy.rs), [posttrain.rs](src/posttrain.rs) and generation. Thread the policy through memory readers, training and evaluation. Replace deliberate `false` arguments on control paths with `AmpPrecision::F32`. Do not change global parameter defaults.
- Keep RMS sums, exponentials, router logits, semantic shortlist and reranking, pointer controls, Witness, CE normalizers, regularizers, master gradients and optimizer state in FP32. Preserve the existing ReLU-square rounding points in parity mode. In particular the routed branch currently squares a reduced-precision tensor. A widened square is a separate numerical change. Enforce strict FP32 without TF32 for discrete-route replay where required.
- Initialize `let mut scaler = precision.needs_scaler().then(|| DynamicGradScaler::new(args.loss_scale));`. Compute `loss * (scale_or_one / step_accum)` per microbatch, accumulate FP32 gradients, unscale and check **once** before ZClip and Optim510M. Existing defaults are 256 initial, x2 after 200 good steps, x0.5 on overflow, bounds [1,65536]. On overflow discard gradients and usage totals. Current `train.rs` advances `kopt.completed` on a skip. Preserve this schedule convention unless resume semantics change together. Save scaler state, precision and skip counters for exact resume. BF16 and FP32 have no scaler. Add a finite check for them because the current unscaled branch assumes success.
- Keep tied embedding and head under one `ParamId`. Cache casts only with a defined gradient path and update generation. Detached shadows need a manual FP32 gradient to the master. Never retain a consumed autodiff graph across microbatches.

### 1.4 Caches and measurement hygiene

`cubecl-runtime-0.11.4/src/config/{base,environment}.rs` and `cubecl-environment-0.11.4/src/{environment,persistence/root}.rs` place the native default environment at `target/environment/default.db` under the outermost ancestor Cargo manifest of the working directory. Outside a Cargo tree the fallback is the user cache directory under `cubecl`. A custom root can override this. Log `cubecl::environment::path()` on native persistent builds.

Set `CUBECL_ENVIRONMENT` before initialization, for example `kora-gfx1100-hip-bf16-llvm-r1`. Use distinct names for Vulkan, Linux HIP, WSL HIP, SM90, SM100 and SM120, and rotate names on driver/compiler/kernel changes. `CUBECL_AUTOTUNE_LEVEL` accepts `minimal|balanced|extensive|full` or `0..3`. `CUBECL_AUTOTUNE_CACHE` and `CUBECL_THROUGHPUT_CACHE` control different caches. A new named environment is the clean cold-start control. Measure a separate warm process. Never commit cache databases.

Autotune does not invent variants of a handwritten kernel. Register candidates with a key including architecture, compiler, dtype, layout, head width, sequence bucket, tile tails and forward/backward mode. For MoE include load skew. Exclude first-use compilation, autotuning and host snapshots from steady-state measurements and report their cost separately.

## 2. Kernel integration in this release

Use [the existing tensor paths](src/model.rs) as the oracle. Add a private extension module with one public wrapper per operation and a reference fallback outside the extension for Flex. These are source-matched design excerpts, uncompiled. Registry examples worth keeping open are `burn-core-0.22.1/tests/backend_extension_fusion.rs`, `burn-0.22.1/tests/backend_extension_runtime.rs::autodiff_gradients`, `burn-backend-extension-0.22.1/src/lib.rs`, `burn-cubecl-0.22.1/src/kernel/ctc.rs` and `cubecl-core-0.11.4/src/runtime_tests/{plane,launch}.rs`.

### 2.1 The dispatch boundary

```rust
use burn::backend::{Backend, Dispatch, backend_extension, tensor::FloatTensor};
use burn::tensor::Tensor;

#[backend_extension(Cube, Fusion, Autodiff)]
pub trait KoraOps: Backend {
    #[fusion(dtype = x, shape = x)]
    fn kora_relu2(x: FloatTensor<Self>) -> FloatTensor<Self>;
}

fn relu2(x: Tensor<2>) -> Tensor<2> {
    Tensor::<2>::from_dispatch(<Dispatch as KoraOps>::kora_relu2(x.into_dispatch()))
}
```

This illustrates a single-output signature. Call the wrapper only for a supported Cube device. Alternatively add `Flex: cfg(feature = "flex")` and a Flex implementation. The macro expects the shared `Cube` selector for these runtimes. Implement the primitive on `burn_cubecl::CubeBackend`. The generated Fusion implementation defers the operation, so do not extract a raw handle from the fused alias. For multiple outputs use `#[fusion(meta = metadata_fn)]` returning the appropriate tuple of `burn::backend::fusion::custom::TensorSpec` values. Shapes and dtypes must be available before execution. Use fixed-size outputs with GPU counts for ragged routing. For structured inputs derive `ExtensionType`, opt into `#[extension_type(fusion)]` and mark the argument `#[extension_type]`.

**Autodiff is a separate implementation.** Implement the trait for `Autodiff<B,C>` with `B: Backend + KoraOps` and `C: CheckpointStrategy`. Put raw backward kernels behind an inner backend trait with Fusion metadata too, so `B` may be fused. Import `Autodiff`, `checkpoint::{base::Checkpointer, strategy::CheckpointStrategy}`, `grads::Gradients`, and `ops::{Backward, Ops, OpsKind}` from `burn::backend::autodiff`.

1. Define `Backward<B,N>` with `type State` and `backward(self, ops: Ops<Self::State,N>, grads: &mut Gradients, checkpointer: &mut Checkpointer)`. Count only differentiable parents. Save masks, indices and immutable RNG results as non-gradient state.
2. Follow `Op.prepare::<C>([x.node(), ...]).compute_bound().stateful()`. For `OpsKind::Tracked(mut prep)` use `prep.checkpoint(&x)` for replayable parents, call the inner forward using `x.primitive().clone()`, then `prep.finish(state, output)`. For `OpsKind::UnTracked(prep)` consume inputs with `into_primitive()` and use `prep.finish(output)`.
3. Recover saved parents with `checkpointer.retrieve_node_output(id)`, take `grads.consume::<B>(&ops.node)` once and `grads.register::<B>(parent.id, dx)` for each present parent. Accumulate shared/tied parents correctly. For multiple differentiable outputs pack one FP32 result and use differentiable slices, e.g. `[M,2,36]` for pointer heads. Keep the two mHC streams and controls packed or implement a shared multi-output adjoint. A detached side output must never carry a required gradient.
4. Only deterministic, inexpensive subgraphs can use `.memory_bound().retro_forward(...).parents([...]).stateful()`. See `burn-autodiff/src/ops/tensor.rs::{float_exp,float_matmul,float_cast}` and `checkpoint/strategy.rs`. Balanced can keep a value when parents are untracked. An input cloned into custom state stays live whatever the flag. Keep route IDs, dropout draws and E2 basis stable on replay. Never replay a load-state commit.

### 2.2 Launch syntax and layout

The following complete FP32 combine leaf illustrates the launch ABI. Its inputs are contiguous `Y[M,2,d]` and `p[M,2]` in original route-slot order. The grouped implementation can write directly into that order. Keep the host wrapper and CubeCL functions in a module separate from the Burn `Tensor<D>` import.

```rust
use burn::backend::TensorMetadata;
use burn::tensor::{DType, Shape};
use burn_cubecl::{kernel::into_contiguous, ops::numeric::empty_device_contiguous_dtype,
                  tensor::CubeTensor};
use cubecl::prelude::*;

#[cube]
fn combine_pair(a: f32, b: f32, pa: f32, pb: f32) -> f32 {
    pa * a + pb * b
}

#[cube(launch)]
fn combine_slots(y: &Tensor<f32>, p: &Tensor<f32>, out: &mut Tensor<f32>,
                 #[comptime] width: u32) {
    let m = CUBE_POS_X as usize;
    let d = width as usize;
    let mut c = UNIT_POS_X as usize;
    while c < d {
        let i = (2 * m) * d + c;
        out[m * d + c] = combine_pair(y[i], y[i + d], p[2 * m], p[2 * m + 1]);
        c += CUBE_DIM_X as usize;
    }
}

fn launch_combine(y: CubeTensor, p: CubeTensor) -> CubeTensor {
    let y = into_contiguous(y);
    let p = into_contiguous(p);
    y.assert_is_on_same_device(&p);
    let [m, two, d] = y.shape().dims::<3>();
    assert_eq!(two, 2);
    assert_eq!(p.shape().dims::<2>(), [m, 2]);
    assert_eq!((y.dtype, p.dtype), (DType::F32, DType::F32));
    assert!(m > 0 && m <= 65535 && d > 0 && 2 * m * d <= u32::MAX as usize);
    let client = y.client.clone();
    let out = empty_device_contiguous_dtype(
        client.clone(), y.device.clone(), Shape::new([m, d]), DType::F32);
    combine_slots::launch(&client, CubeCount::Static(m as u32, 1, 1),
        CubeDim::new_1d(128), y.into_tensor_arg(), p.into_tensor_arg(),
        out.clone().into_tensor_arg(), d as u32);
    out
}
```

For runtime-specialized operands follow `ctc_loss_kernel<F: Float, I: Numeric>` with the last argument `#[define(F, I)] _dtypes: [ElemType; 2]` and pass the two storage types at launch. `#[comptime]` arguments specialize code, so keep changing counts in device buffers. Use `Shared::new_slice(size)` with a compile-time size, `sync_cube()` around each shared-stage reuse and `plane_sum` / `plane_max` only on a verified plane. A barrier cannot synchronize different cubes. Never return individual tail lanes before a barrier. Zero-fill invalid inputs and predicate stores. Validate dimensions, integer widths, binding count, alignment and byte limits before launch. Use strides for pitched tensors or force row-contiguous storage. `into_tensor_arg()` rejects storage-tiled inputs. Avoid hidden materializations in timed regions.

### 2.3 Hardware envelope

- RX 7900 XTX is gfx1100, RDNA3, wave32 on HIP. [AMD's architecture table](https://rocm.docs.amd.com/en/docs-6.3.3/reference/gpu-arch-specs.html) lists 128 KiB LDS for the RDNA grouping. Plan for **at most 64 KiB per workgroup** and cap at the smaller reported limit. Start at 16-32 KiB. Vulkan subgroup size and workgroup storage come from the adapter. Use a shared reduction variant if a 32-lane plane cannot be guaranteed.
- [NVIDIA's capability table](https://developer.nvidia.com/cuda/gpus) places H100 at **SM90**, B200 at **SM100**, and RTX Blackwell such as RTX 5090 at **SM120**. Tune them independently. [The Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) lists 227 KiB per block on SM100 and 99 KiB on SM120. Stay below the 48 KiB static threshold for the portable CUDA variants. Treat 80-192 GB as provisioning classes. Check visible memory on each instance, especially B200 where the guide lists up to 180 GB.
- Check `client.properties().hardware` for `max_shared_memory_size`, `max_cube_dim`, `plane_size_min` and `plane_size_max`. Track spills and resident cubes, then autotune. All byte counts below are logical payload or idealized tile traffic before cache reuse, padding, register spills or driver overhead.

## 3. FlashDualCopyDoc and FlashWitness

**Contract.** Read [copy.rs](src/copy.rs) and [DocumentLayout](src/layers.rs). The local reference for pass structure is [blackwell_flash_copydoc_ce.py](../kora_510m_prod/blackwell_flash_copydoc_ce.py), especially the two forward kernels, the two query-backward kernels and the fused key/value backward. Keep the Rust masking, head control and optional V5 contract. Let `M=B*T`, `i` be a query, `j` a source, and suppress batch and head. There are two 32-channel heads. Keep FP32 pointer dot products after the AMP projections and learned Q/K RMS scales for the first parity version.

### 3.1 Regenerate pair facts

Upload one linear row of token ID `x`, target `y`, document ID, relative position, `prev`, `prev2`, valid flag and prefix count per token. In the existing host layout builder increment the prefix for an eligible source, reset on document change, then zero the count for a BOS query. Do not copy any pair matrix. The following leaf handles eligibility after the caller validates row and batch bounds.

```rust
#[cube]
fn legal_source(i: usize, j: usize, xi: u32, xj: u32, prev_j: u32,
                di: i32, dj: i32, bos: u32, missing: u32) -> bool {
    j <= i && di == dj && xi != bos && xj != bos && xj != missing && prev_j != missing
}

#[cube]
fn witness_credit(r: f32) -> f32 {
    let u = (1.0f32 + r).ln() - 0.69314718056f32;
    if u > 3.0f32 { 3.0f32 } else { u }
}
```

The source value is `V[j]`. Its key is `K[j-1]`, zero at the sequence edge. A predecessor equal to BOS is permitted by the **legal** predicate. It is disallowed by **same**. Guard before subtracting unsigned indices. With `missing=cfg.vocab`, define on legal pairs

```text
same = (x[i] == prev[j]) && prev[j] != BOS && prev[j] != missing
C    = same && prev2[j] != missing
two  = C && prev[i] == prev2[j]
hit  = x[j] == y[i] && y[i] != BOS
s    = scale * dot(Q[i], K[j-1]) + beta1*same + beta2*two
       + rec[i]*log(1+i-j) + self_bias[i]*(i==j)
scale = exp(clamp(log_scale, log(0.125), log(4))) / sqrt(32)
```

Use `2*tanh` for the two recency controls and for self controls (head 0 per token, head 1 learned scalar). Preserve the mix-base column. Source positions are inclusive of self. Tail lanes and illegal pairs never enter an exponential sum.

**Bring-up kernel for F0.** Before adding multi-row reuse, validate this one-plane-per-query specialization with grid `(T,B,2)` and `CubeDim::new_1d(32)`. Require a 32-lane plane. Use FP32 `q,key[M,2,32]`, interleaved I32/U32-compatible nonnegative token fields `ids[M,3]` (x,prev,prev2), `docs[M]`, `ctrl[M,2,2]` (rec,self) and `theta[2,3]` (scale,beta1,beta2). Pass actual U32 storage for `ids` in this excerpt or specialize to I32 and cast nonnegative IDs consistently. Use the same scoring leaf for F1 and both backward traversals. This scalar reference launch prioritizes correctness over K reuse.

```rust
#[cube(launch)]
fn base_lse(q: &Tensor<f32>, key: &Tensor<f32>, ids: &Tensor<u32>,
            docs: &Tensor<i32>, ctrl: &Tensor<f32>, theta: &Tensor<f32>,
            out: &mut Tensor<f32>, t: u32, bos: u32, missing: u32) {
    let i = CUBE_POS_X as usize;
    let base = CUBE_POS_Y as usize * t as usize;
    let h = CUBE_POS_Z as usize;
    let c = UNIT_POS_X as usize;
    let row = base + i;
    let qi = 2 * row + h;
    let x = ids[3 * row];
    let mut mx = 0.0f32;
    let mut den = 0.0f32;
    for j in 0..(i + 1) {
        let src = base + j;
        let p1 = ids[3 * src + 1];
        let p2 = ids[3 * src + 2];
        if legal_source(i, j, x, ids[3 * src], p1, docs[row], docs[src], bos, missing) {
            let mut k = 0.0f32;
            if j > 0 {
                k = key[(2 * (src - 1) + h) * 32 + c];
            }
            let mut z = plane_sum(q[qi * 32 + c] * k) * theta[3 * h];
            if x == p1 && p1 != bos && p1 != missing {
                z += theta[3 * h + 1];
                if p2 != missing && ids[3 * row + 1] == p2 {
                    z += theta[3 * h + 2];
                }
            }
            z += ctrl[2 * qi] * (1.0f32 + f32::cast_from((i - j) as u32)).ln();
            if i == j { z += ctrl[2 * qi + 1]; }
            if den == 0.0f32 {
                mx = z;
                den = 1.0f32;
            } else if z > mx {
                den = den * (mx - z).exp() + 1.0f32;
                mx = z;
            } else {
                den += (z - mx).exp();
            }
        }
    }
    if c == 0 {
        out[qi] = if den > 0.0f32 { mx + den.ln() } else { 0.0f32 };
    }
}
```

### 3.2 Two ordered forward launches

1. **F0** computes `L0[i]=logsumexp_j(s[i,j])` and establishes `n[i]`, the legal count. Share counts across heads. Use a stable running maximum and denominator. For an empty row store a finite sentinel and `n=0`. Never subtract two infinities.
2. **F1** recomputes `s` and the shifted **base** probability `p0[i-1,j-1]=exp(s[i-1,j-1]-L0[i-1])` only for a legal predecessor. The shifted key is `K[j-2]`. Set probability zero at either boundary or on an empty row. Use `r=C*n[i-1]*p0[i-1,j-1]`, `u=C*witness_credit(r)`, `z=s+credit*u`. Accumulate `R=sum r`, `Hc=sum C` outside the softmax. Stream the normalized context and target mass together.

```text
new_max = max(old_max, tile_max)
alpha   = exp(old_max - new_max)         # zero for the first nonempty tile
w       = exp(z - new_max)               # legal elements only
den     = alpha*den + sum(w)
vec     = alpha*vec + sum(w*V[j])
num     = alpha*num + sum(w*hit)
L1      = new_max + log(den)             # after the final tile
ctx     = vec/den
mass    = num/den
peak    = clamp(new_max,-10000,10000)
sharp   = log(max(exp(new_max-L1),1e-6))
lift    = clamp(log(1+R)-log(1+Hc),-3,3)
```

Skip an empty tile. Emit zeros for every statistic on an empty row, disable copying and leave the base NLL active. Save `L0,L1,R` and the winning indices for score and probability maxima. Burn's `float_max_dim` stores a single index. Validate equal scores and rounded probability ties independently. Where a rounded tie changes the winner, perform a row-local rescan for the matching index. Keep head comparison, trust, sharpness, V5 bilinear terms, gate, per-token dropout and detached ConfidenceGuard in the outer graph until parity is established. A nonempty row with zero target mass still pays the base-branch gate penalty.

**Tile plan.** Use grid `(ceil(T/Q), B, 2)`, contiguous source tiles of `Ktile` keys, one channel per lane. A plane owns several queries and reduces each 32-way dot with `plane_sum`. Cache query channels, previous-query channels and weighted sums in registers. Stage FP32 keys, values and four 32-bit source metadata fields (ID, prev, prev2, doc), with one leading shifted-source halo. Skip complete earlier documents using the minimum document start across the query tile. Use uniform barriers even when some queries are inactive.

| Target | Q x Ktile | Units | Queries per plane | F1 shared bytes, `(Ktile+1)*(2*32*4+16)` |
|---|---:|---:|---:|---:|
| RX HIP / wave32 Vulkan | 16 x 64 | 128 | 4 | 17,680 |
| Lower-limit Vulkan | 8 x 32 | 128 | 2 | 8,976 |
| SM120 | 32 x 64 | 256 | 4 | 17,680 |
| SM90 / SM100 | 32 x 128 | 256 | 4 | 35,088 |

F0 can omit V. Per interior RX tile F0 reads `65*144=9,360` bytes and F1 reads `65*272=17,680` bytes of staged sources, plus per-query traffic. A 16x64 FP32 pair matrix would cost 4,096 bytes per write or read. Do not spill a score tile to global memory. The two FP32 LSE arrays across both heads take `16*M` bytes, 64 KiB at B=1, T=4096. Packed FP32 head outputs cost `288*M` bytes. Saved state is **O(B*T)**. Pair evaluation and worst-case tile rereads remain **O(B*T^2)**.

### 3.3 Backward without atomic races

For upstream gradients to `ctx,mass,peak,sharp,lift`, set `p=exp(z-L1)` and `a=dot(dctx,V[j])+dmass*hit`. Let `Ipeak,Isharp` select the saved winners. Apply the actual clamp derivatives to the upstream terms (including the floor on sharpness). In the interior,

```text
dz[i,j] = p*(a - dot(dctx,ctx) - dmass*mass)
          + dpeak*Ipeak + dsharp*(Isharp-p)
dV[j]  += p*dctx
dcredit += dz*u
dr      = C * (dz*credit*I_local/(1+r) + dlift*I_lift/(1+R))
g0[i-1,j-1] = n[i-1]*dr                  # shifted back, valid predecessor only
D0[i]   = sum_j p0[i,j]*g0[i,j]
ds[i,j] = dz[i,j] + p0[i,j]*(g0[i,j]-D0[i])
```

The lift term is independent of credit. Its derivative remains when credit is zero. `I_local` masks the upper clip at 3 and `I_lift` the clip at both ends. Test exact boundaries against the reference. Never detach `p0`.

- **B0, query owned** uses the forward grid. Compute the direct `dz` contributions, `dcredit`, and `D0[i-1]` from current row `i`. Exactly one row writes each predecessor reduction. Initialize the last row to zero. Save only row scalars.
- **B1, query owned** reconstructs `g0[i,j]` from row `i+1,j+1` with a trailing halo and adds the softmax correction. Accumulate `dQ=scale*sum(ds*K[j-1])`, `dscale=sum(ds*dot(Q,K))`, `dbeta1,dbeta2,drec,dself` by multiplying `ds` by their score features. Reduce shared head scalars in a fixed second pass and let outer autodiff handle parameter transforms.
- **B2, source owned** uses `(ceil(T/Q),B,2)` with source and query roles reversed. Stream query tiles to accumulate `dK[j-1]=scale*sum_i(ds*Q[i])` and `dV[j]`. Drop the zero-key gradient and explicitly zero untouched tail keys. Compute successor and predecessor facts on demand. No pair-sized workspace or unordered floating-point scatter is required.

### 3.4 Two other requirements for 4K

**GQA.** [KoraAttention::forward](src/model.rs) repeats K/V and constructs FP32 scores and probabilities. [DocumentLayout::build](src/layers.rs) separately allocates `attn_bias`. Make dense bias optional and use compact document boundaries on the optimized path. `burn-autodiff-0.22.1/src/ops/module.rs::attention` calls `attention_fallback::<Self>`. Replacing the explicit matmuls with that convenience API alone does not establish a bounded training path.

Use head map `kv_head=h/(H/kv)` with integer division. Keep learned Q/K normalization, relative split-half RoPE, V-anchor mixing and output gate in order. Tile `32x64` on RX and `64x64` on CUDA with 128/256 threads, head width 64. One 16-bit K/V stage is `2*64*64*2=16,384` bytes. Use online FP32 softmax and per-head LSE with the causal same-document predicate. Recompute probabilities in backward with query-owned dQ and KV-owned dK/dV summing over the grouped heads. Test differences from the existing rounded QK output and probability cast. Add a two-scan parity mode if exact rounded probabilities are required. Preserve the V-anchor gradient.

**Tied CE.** [chunked_copy_ce](src/copy.rs) limits one logits tile but chains every chunk into a single graph. A retained FP32 tensor per chunk totals `4*M*V` bytes even for tiny chunks. Implement a custom VJP that saves per-row scalar statistics, then regenerates one chunk at a time in backward. Reserve two FP32 `[C,V]` buffers, reuse them for logits and dlogits, and accumulate dEmbedding across chunks plus input lookup. Do not allocate a vocabulary gradient per chunk. Keep the detached max-log-probability guard, logaddexp, zero-mass branch, validity denominator, base anchor and z-loss. Compare [the Python fused CE](../kora_510m_prod/blackwell_flash_copydoc_ce.py) and the existing Rust gradient fixture. Pad or mask the last vocabulary column correctly for V=16,385.

## 4. Two fused mHC2 / RMSNorm / Canon4 boundaries

The authoritative order is [KoraBlock::forward_kora](src/model.rs) with [Mhc2 and CanonConv](src/layers.rs). The expensive pattern is repeated concatenation, slicing, broadcast arithmetic, norm and lagged copies. Count actual launches after Burn fusion before claiming a saving. The attention and FFN delta producers separate the two reads from their corresponding writes.

### 4.1 Forward schedule

For each token let `x=[s0,s1]`, `W[2d,4]`, and `r(x)=rsqrt(mean(x*x)+1e-5)`. Compute the four dot products and the squared norm together without materializing `cat`. For strict parity normalize each input before multiplying by W. The cheaper `r(x)*(x W)` changes rounding and needs a comparison.

```text
l = (r(x)*x) W
p = sigmoid(l0+3)     a = sigmoid(l1)
w0 = 2*sigmoid(l2+0.2)     w1 = 2*sigmoid(l3-0.2)
h = a*s0 + (1-a)*s1
u = gamma * h * r(h)
z[t,c] = sum_lag=0..3 (rel[t]>=lag) * canon[lag,c] * u[t-lag,c]
s0' = p*s0 + (1-p)*s1 + w0*delta
s1' = (1-p)*s0 + p*s1 + w1*delta
```

```rust
#[cube]
fn stream_write(s: f32, other: f32, p: f32, w: f32, delta: f32) -> f32 {
    s * p + other * (1.0f32 - p) + delta * w
}

#[cube]
fn canon_tap(rel: u32, lag: u32, value: f32, weight: f32) -> f32 {
    if rel >= lag { value * weight } else { 0.0f32 }
}
```

Do bounds checks **before** fetching `value`. Both stream writes use old values. Preserve FP32 streams, controls, gamma and taps. Store `z` in operand precision only for projections that accept it. For the FP32 router and control branches consume the FP32 result in the producing kernel or recompute it before rounding.

- **Boundary A** reads stage 0 after DepthRoute, SkipHash and Semantic injection, computes controls, RMSNorm and Canon0, and feeds attention. It may absorb a preceding write only if no intervening consumer requires the streams.
- **Boundary B** applies write 0 to the attention delta, then read 1, RMSNorm and Canon1. Emit both intermediate streams, new controls and FFN input. Absorb **write 1** in the shared-plus-routed combine epilogue or dense FFN epilogue. This gives two heavy boundary passes per block. Use a standalone terminal write if the producer cannot absorb it. Do not commute the write through the next block's anchor and memory logic.

**Geometry.** Grid `(ceil(T/Q), B, 1)`. Each plane owns one row, loops over channels in steps of 32 and reduces the four logits and norm with FP32 `plane_sum`. Repeat a row round for the three left halos. Store normalized `u` in a shared `[Q+3,d]` tile, then synchronize before the tap sum. Halo rows reconstruct the prior write locally and never store a duplicate stream or control. Partial tiles remain in the barrier. A scalar shared-reduction fallback must include its reduction scratch in the launch check.

| Target | Q | Units | Shared FP32 row tile at d=256 / 768 |
|---|---:|---:|---:|
| RX wave32 | 4 | 128 | 7,168 / 21,504 B |
| Vulkan with 16 KiB limit | 1 | 128 | 4,096 / 12,288 B |
| SM120, SM90, SM100 | 8 | 256 | 11,264 / 33,792 B |

For a combined write/read tile charge `12*d*(Q+3)` bytes reading two FP32 streams and delta, plus `10*d*Q` writing two FP32 streams and one AMP input. At Q=4, d=768 this is **95,232 B per tile**, excluding control scalars and cached parameter traffic. The FP32 W, gamma and four taps together are `52*d` bytes per parameter set. Every eliminated FP32 intermediate with one store and one reload saves `8*M*d` logical bytes, **24 MiB** at M=4096, d=768. Profile halo overhead against a split implementation. Compare with [the production fused operations](../kora_510m_prod/blackwell_triton_ops.py).

**CubeCL stencil specialization.** With normalized FP32 `u[B,T,d]` supplied separately, this is a standalone parity target for the halo and barrier logic. Grid `(ceil(T/Q),B,1)`. The fused implementation replaces the load from `u` with the plane-owned stream calculation above, retains the shared layout and removes the global `u` allocation.

```rust
#[cube(launch)]
fn canon_stage(u: &Tensor<f32>, rel: &Tensor<u32>, w: &Tensor<f32>,
               z: &mut Tensor<f32>, t: u32,
               #[comptime] rows: u32, #[comptime] width: u32) {
    let q = rows as usize;
    let d = width as usize;
    let start = CUBE_POS_X as usize * q;
    let base = CUBE_POS_Y as usize * t as usize;
    let mut tile = Shared::new_slice((q + 3) * d);
    let mut v = UNIT_POS_X as usize;
    while v < (q + 3) * d {
        let pos = start + v / d;
        let mut x = 0.0f32;
        if pos >= 3 && pos < t as usize + 3 {
            x = u[(base + pos - 3) * d + v % d];
        }
        tile[v] = x;
        v += CUBE_DIM_X as usize;
    }
    sync_cube();
    let mut i = UNIT_POS_X as usize;
    while i < q * d {
        let row = start + i / d;
        if row < t as usize {
            let mut y = 0.0f32;
            for l in 0..4usize {
                y += canon_tap(rel[base + row], l as u32,
                               tile[i + (3 - l) * d], w[l * d + i % d]);
            }
            z[(base + row) * d + i % d] = y;
        }
        i += CUBE_DIM_X as usize;
    }
}
```

### 4.2 Backward schedule

Gather the transpose stencil with no scatter. For input row `t`, sum `dz[t+l,c]*canon[l,c]` only when `t+l<T` and `rel[t+l]>=l`. Accumulate `dcanon[l,c]` from matching `dz[t,c]*u[t-l,c]`. Reduce partials by channel in a fixed order. With `N` channels and forward inverse RMS `r`, the RMS adjoint for incoming `g` is `r*g - x*r^3*mean(g*x)`. Apply gamma to the incoming gradient first and reduce `dgamma=sum(du*h*r(h))`.

For adjoints `g0,g1` of the written streams and `gh` of the mixed read,

```text
ddelta = w0*g0 + w1*g1
dp = dot(g0-g1,s0-s1)     da = dot(gh,s0-s1)
dw0 = dot(g0,delta)       dw1 = dot(g1,delta)
ds0 = p*g0 + (1-p)*g1 + a*gh
ds1 = (1-p)*g0 + p*g1 + (1-a)*gh
dl = [dp*p*(1-p), da*a*(1-a), dw0*w0*(1-w0/2), dw1*w1*(1-w1/2)]
```

Add the two halves of the concatenated RMS adjoint of `dl W^T` to `ds0,ds1`. Reduce `dW=(r(x)*x)^T dl`. Backpropagate `ddelta` through the delta producer before completing the earlier read's `gh`. Save the two inverse norms and four controls per stage or deterministically replay them. Validate impulse responses at the first four positions after every BOS and compare gradients of all four tap rows.

## 5. GroupedMoE Top-2 dispatch, ReLU squared and combine

### 5.1 Decide which reference is being optimized

[RoutedExperts::forward](src/moe.rs) **already uses batched rank-3 matmuls**. Its costs are `[M,2,E]` matching, `[M,E]` sparse weights, a second top-k over tokens, padded gathers and scatter-add. Its capacity is `M` for `M<=256`, otherwise `min(M,round_up_64(max(64,floor(10*M/(4*E)))))` per expert. At M=4096 and E=24 it processes 10,752 slots for 8,192 assignments and can still lose routes if one expert receives more than 448. [Production routed_values](../kora_510m_prod/model_510m.py) keeps every assignment. These semantics need separate acceptance tests.

- **Rust compatibility** ranks assignments per expert by selected weight, keeps the same top cap with the reference tie policy and treats discarded slots as zero without renormalization. Preserve raw valid counts before clipping. At M<=256 no clipping occurs.
- **Dropless production target** keeps exactly `2*M` assignments. Adopt this only as an explicit model semantics change. Use a brute-force selected-expert oracle or the dropless Python implementation under skew. The capacity plan reserves all assignments.

Both paths compute `logits=z Wrouter` in FP32, rank `detach(logits)+load.bias`, take two **distinct** indices, then compute `p=2*softmax(raw_selected_logits)`. Count only `valid_f` assignments for load updates. Dispatch invalid-target tokens too, since later rows may attend to them. Never include load bias in probabilities or derivatives.

### 5.2 Queue construction and grouped execution

1. **Select and histogram.** One 32-lane plane per token, 128 units per cube, grid `(ceil(M/4),1,1)`. Mask lanes `>=E`, find the two winners with `plane_max` and an index reduction matching the reference tie rule. Store two IDs and two FP32 weights. Make block histograms or use integer increments for counts. Keep dispatch counts and valid counts distinct. The stable version can histogram larger 128-token chunks in a separate pass.
2. **Prefix and pack.** Exclusive-scan per-expert counts and block histograms on device, e.g. one 128-unit cube per expert over chunk counts, then a single cube over E. Stable local rank plus per-chunk prefix gives a unique compact position for slot `s=2*m+k`. Store `slot_of_row` with route IDs/weights. Build tile descriptors `(expert,first,length)` from offsets. A static grid of `ceil(2*M/R)+E-1` cubes covers the exact sum of per-expert tile ceilings. Uniformly skip excess cubes. No host readback or per-expert launch loop. For compatibility mode perform a segmented weight selection before packing.
3. **One grouped expert launch.** Each cube owns R=16 sorted rows of one expert. Gather `z[slot/2]` as the A tile. Compute `U=X Wup[e]`, apply ReLU squared in the epilogue, retain a `[16,W]` 16-bit intermediate in shared memory, then loop over output tiles of `Wdown[e]`. Scatter each result to its unique original slot. Use FP32 accumulators with the reference output casts. Save the rounded preactivation for backward. In training, save the squared operand only when the chosen memory plan calls for it.
4. **Combine.** Use the Section 2 kernel over M tokens. Read two slots and form `p0*Y0+p1*Y1` in FP32, add the shared FFN delta once and optionally apply mHC write 1. When slots are dropped initialize them to zero or predicate them with a sentinel. No floating-point atomics.

```rust
#[cube]
fn squared_relu(x: f32) -> f32 {
    let a = if x > 0.0f32 { x } else { 0.0f32 };
    a * a
}

#[cube]
fn packed_slot(row: usize, k: usize) -> usize {
    2 * row + k
}
```

Use the helper on FP32 reference values. Emulate the original cast points on AMP inputs and products. With `Ntile=64, Ktile=32` one 16-bit A/B stage costs `2*32*(16+64)=5,120` bytes. The table excludes small descriptor and reduction scratch.

| Target | Units | Stages | Shared H plus stages, W=288 / 864 |
|---|---:|---:|---:|
| RX wave32 | 128 | 1 | 14,336 / 32,768 B |
| SM120 | 128 | 2 | 19,456 / 37,888 B |
| SM90 / SM100 | 128 or 256 | 2 | 19,456 / 37,888 B |

Use 16x16x16 WMMA on qualified gfx1100 or supported CUDA MMA fragments. Mask the final 32 columns of both W choices for 64-wide tiles. A low shared-memory limit or poor occupancy calls for **two** grouped GEMMs with packed global H and a fused first epilogue. Compare this with the one-cube-per-row-tile approach, whose small M tile limits weight reuse. Avoid unverified grid-wide barriers.

**Single dispatch including combine.** If the extra combine is material, histogram **ordered expert pairs** (`E*(E-1)` buckets) instead of individual experts. After selection and prefix, launch `ceil(M/16)+E*(E-1)-1` candidate cubes. Each descriptor holds rows sharing the same two experts. One cube computes the two complete expert branches sequentially, reuses H, keeps the weighted first output in registers, adds the second, and writes each token once. At d=768 the first FP32 output alone costs `16*768/128=96` registers per thread before MMA state. Try 256 threads or smaller row tiles and check spills. For backward either save both slot outputs or regenerate them. At M=4096, E=24 the uniform mean is only 7.42 tokens per ordered pair. Benchmark tail waste. Keep the per-expert queue as the initial throughput candidate. A single ordinary grid cannot produce a global prefix and safely consume it across cubes without a synchronization mechanism.

**Payload arithmetic.** With FP32 matching, sparse weights cost `4*M*E` bytes and their matching tensor `8*M*E`. At M=4096, E=24 these are 384 KiB and 768 KiB. IDs, probabilities and one permutation cost `24*M=96 KiB` plus histograms. Padding alone wastes 2,560 expert rows in this example. Removing one 16-bit H store/reload avoids `8*M*W=27 MiB` at W=864 when backward can replay it. The two FP32 slots write and reread `16*M*d=48 MiB` at d=768. Two grouped projections cost `8*M*d*W` useful forward FLOPs, excluding shared FFN and padding.

### 5.3 Backward

For each selected route compute `dYk=pk*dout` and `dpk=dot(dout,Yk)` before dropping the slot buffer. A clipped slot has zero direct derivatives, but its logit can still affect the other weight. With `s=p/2`, `dlogit_k=p_k*(dp_k-sum_j(s_j*dp_j))`. Scatter only these two values into the router gradient and propagate through its FP32 projection. IDs, sorting, counts and load bias have no derivative.

Use the same descriptors for `dWdown=H^T dY`, `dH=dY Wdown^T`, `dU=2*max(U,0)*dH`, `dWup=X^T dU` and `dX=dU Wup^T`. Assign weight-gradient tiles to a unique cube iterating the segment, or reduce bounded split-K partials deterministically. Explicitly zero gradients for empty experts. Restore the two dX slots to token order and sum them with shared-FFN and router gradients. Commit balancing counts once per successful accumulated step. Check balanced batches, all rows choosing the same two experts, empty experts, equal ranks, cap+1, invalid targets and M=256/257.

## 6. Memory and throughput capacity

All tables use [KoraConfig](src/config.rs), [the actual module constructors](src/model.rs), [data constants](src/data.rs) and [Optim510M](src/optim_kora.rs). Scope is single-device full pretraining, `vstack=false`, `v30_dynamics=true`, tied vocabulary, two dense layers, three readers, two static sites, no MTP, no sharding. One MiB is 2^20 bytes and one GiB is 2^30 bytes. Decimal GB is used only for the hard admission limit.

### 6.1 Exact FP32 parameter and optimizer ledger

| Symbol | Arena25M | Flagship510M |
|---|---:|---:|
| d, layers L, heads H, KV heads | 256, 12, 4, 2 | 768, 14, 12, 4 |
| head size, KV width g, vocab V | 64, 128, 16,385 | 64, 256, 32,768 |
| routed layers r, experts E, selected, expert width W | 10, 12, 2, 288 | 12, 24, 2, 864 |
| dense F, shared S, U = 2F + rS | 1,024, 448, 6,528 | 3,168, 1,440, 23,616 |
| bi = tri, memory width m | 20,480, 32 | 262,144, 64 |
| semantic heads a, side n, key k, value v | 4, 64, 32, 32 | 4, 128, 32, 128 |
| depth anchors J = ceil(L/3) | 4 | 5 |
| Stored P / route-adjusted active | 29,955,213 / 15,209,613 | 510,419,501 / 160,064,045 |

**Arena25M is a preset name.** The current Rust preset routes layers 2 through 11. The Python direct arena (`scale_model.py`) uses `SITES=range(2,10)` and different FFN widths. Do not copy the historical 25.43M/A13.63M counts into this ledger. Enabling VStack changes shapes and registrations. Repeat the census for that model.

All relevant 2D NorMuon blocks pass the `min>=32` and `min%32==0` checks. Sum the following element counts in integers. `R` counts logical **output rows**, including experts, after transposing Burn layout. Splitting Q and KV does not change their total output rows.

```text
N = L*(2*d*d + 2*d*g) + 2*d*U + r*E*2*d*W
    + 2*(2*m*d) + 3*(2*a*k*d + a*v*d) + 3*64*d
R = L*(3*d + 2*g) + U + r*E*(W+d) + 2*d + 3*(2*a*k+d) + 3*64
Sinks = V*d + (bi+tri)*m
A = P - N - Sinks
active = P - r*(E-2)*2*d*W
optimizer_bytes = 4*(N + R + 2*A + Sinks)
```

NorMuon covers Q/KV/out, dense and shared up/down, all expert up/down, memory outs, reader query/out and pointer Q/K/V. The tied embedding and both Engram tables use Sinkhorn. AdamW covers the bank including its values, controls, norms, router, gates, Canon and remaining parameters. The map is initialized lazily on the first update with a gradient. The table counts a fully populated map.

| FP32 tensor | Arena elements | Arena bytes | Flagship elements | Flagship bytes |
|---|---:|---:|---:|---:|
| Master weights P | 29,955,213 | 119,820,852 | 510,419,501 | 2,041,678,004 |
| NorMuon momentum N | 23,773,184 | 95,092,736 | 442,613,760 | 1,770,455,040 |
| NorMuon row EMA R | 86,336 | 345,344 | 537,856 | 2,151,424 |
| AdamW first moment A | 676,749 | 2,706,996 | 9,085,485 | 36,341,940 |
| AdamW second moment A | 676,749 | 2,706,996 | 9,085,485 | 36,341,940 |
| Sinkhorn momentum | 5,505,280 | 22,021,120 | 58,720,256 | 234,881,024 |
| **Optimizer subtotal** | | **122,873,192** | | **2,080,171,368** |
| **Weights + optimizer** | | **242,694,044** | | **4,121,849,372** |
| Above + one full FP32 gradient set | | 362,514,896 | | 6,163,527,376 |
| Above with two gradient sets total | | 482,335,748 | | 8,205,205,380 |

The two-set charge covers an old accumulator plus incoming microbatch gradients in `accumulate_grads`. Accumulation never multiplies activations by the number of microbatches when each graph is released after backward. Charge `2P` further bytes for at most one full 16-bit weight representation (59,910,426 / 1,020,839,002 bytes). This deliberately over-reserves the subset of weights that is cast. Eliminate redundant casts and transposes or charge them separately.

Additional persistent **logical** bytes with FP32/I32 state are `small = 4*(12 + 24 + 2*r*E + 3*(4*a*n + n*n + 2*a + 1))`, or 62,652 / 223,740. This includes the 12 ZClip scalars, 3x8 E2 knot values, MoE bias/EMA, per-reader semantic bias/EMA, XOR table, two offsets and gate EMA. See [dynamics.rs](src/dynamics.rs) and [memory.rs](src/memory.rs). I64 indices change the ledger. `DynamicGradScaler` holds host scalars. `TriSwa` holds two host FP32 maps plus transient snapshots. Count their RAM and synchronization separately. The optimizer calls `swa.record` on scheduled steps, so measure snapshot steps even when final candidate evaluation is disabled.

### 6.2 Current graph sizes before optimization

These are exact logical sizes for B=1 in MiB. Columns describe different buffers and lifetimes. They **cannot be added to obtain a measured peak**. The first four apply to both AMP dtypes. Attention operands remain a risk with Balanced enabled.

| Model / T | Layout bias + eight pointer matrices | One FP32 GQA score tensor | All layers' 16-bit probability operands | One FP32 full-token CE plane |
|---|---:|---:|---:|---:|
| Arena / 1,024 | 36 | 16 | 96 | 64.00390625 |
| Flagship / 1,024 | 36 | 48 | 336 | 128 |
| Flagship / 2,048 | 144 | 192 | 1,344 | 256 |
| Flagship / 4,096 | 576 | 768 | 5,376 | 512 |

- Structural tensors cost `4*(7*B+2)*T*T` bytes. One attention bias and six CopyDoc masks scale with B. Distance and self are shared across the batch. At 4K the pointer alone builds 512 MiB of FP32 pair arrays on the host for B=1 before device transfer. Additional per-head probability tensors are separate.
- Current GQA forms `4*B*H*T*T` score bytes per layer. Its value matmul needs the cast probability operand when V is tracked, `2*B*H*L*T*T` bytes in aggregate. The cast and matmul are compute-bound under Burn 0.22.1. Exact graph residency still depends on the backend, aliases and fusion. No blanket percentage saving follows from `gradient_checkpointing()`.
- Current CE allocates `4*min(C,M)*V` bytes per FP32 logits tile. A full-token equivalent is shown to expose the cost if a chunk-sized intermediate is retained for every chunk. For a memory-safe claim verify retention across backward.

### 6.3 Exact allocation contract for the proposed path

This is an **explicit target buffer layout**. It assumes the custom adjoints in Sections 3-5, compact layout, no GQA expansion, bounded CE, and a compact semantic/E2 backward. It defines exact allocated payloads for that design. Burn's current eager/fused graph is not known to implement this layout. A larger state in any operation invalidates the corresponding budget until the measured excess is added.

Set `M=B*T`, `C=min(ce_chunk,M)`. Count four bytes for FP32 and I32, two for either AMP dtype. Reserve the following bytes **per token**. Global counts, parameter reductions, replay and tile scratch come from the separate workspace.

```text
common = 4*(8+32+8+2*m+1 + 4*d + J*d+g + 2*(2*d+1) + 512)
sem    = 4*3*(3*d + 6*a*k + 2*a*v + 4*a*(3+v) + 1)
core   = 4*L*(10*d+g+12+2*H) + 4*U + r*(4*W+8*d+24)
extra  = 2*L*(4*d+2*g) + 2*U + 4*r*W
on     = common + sem + core
off    = on + extra
```

| Component | Arena B/token | Flagship B/token | Contents and lifetime |
|---|---:|---:|---|
| common | 15,308 | 43,724 | Eight layout fields, 32 RoPE floats, eight hash IDs, static memory and a broadcast mask slot, terminal streams and pre/post-final-norm hidden, J anchors and V0, two static sites with input/delta/gate, 512-word pointer and loss record. |
| sem | 28,236 | 74,316 | Per reader store input, normalized input and delta, raw/normalized/auxiliary paired queries, raw and normalized reads, four selected (i,j,prob,value) records per head, one gate. |
| core | 188,336 | 656,384 | Per layer store three pairs of streams, two deltas, raw Q/K and ungated context, 12 controls/inverse RMS values, LSE and gate per head. Store dense/shared FP32 preactivations and two AMP expert preactivations, two FP32 expert outputs and six route words per routed layer. |
| extra | 55,296 | 189,056 | Two AMP branch inputs, rotated Q/K, mixed V, gated context, dense/shared squared activations and two routed squared activations. |
| **off** | **287,176** | **963,480** | All declared buffers retained. |
| **on** | **231,880** | **774,424** | Retain core and regenerate extra one layer at a time. |

The pointer/loss record can hold raw Q/K/V (192 words), normalized Q/K (128), head outputs (72), two sets of five backward statistics (10), and 110 words of controls, masks, mixture/CE statistics and padding. Depth routing replays from stream pairs and saved anchors. Recompute semantic scores and centered terms from stored queries and IDs. Regenerate E2 phases in 1,024-token chunks with the **original** basis, detached query input and fixed masks. Its largest single FP32 phase tile is `24*8*1024*16*4=12 MiB`. An unbounded semantic/E2 tape needs a separate charge.

**Checkpoint condition.** `base_device.autodiff().gradient_checkpointing()` selects Balanced. To earn the on column, explicitly implement replay of `extra` via custom saved-state policy or valid retro-forwards. Derive the policy from the actual device strategy at the training boundary. Keep recomputation order, AMP casts and random masks identical. Until this is verified use the off column even with the flag enabled. Whole-block checkpointing is a separate engineering project.

```text
G = 1 if accum == 1 else 2
fixed = 4*P + optimizer_bytes + small + 4*P*G + 2*P
saved = M * (on or off)
CE = 8*C*V
charged_bytes = fixed + saved + CE + workspace
```

`fixed` is 542,308,826 / 9,226,268,122 bytes with accumulation and 422,487,974 / 7,184,590,118 bytes without. The workspace is a proposed allowance of 4 GiB on RX, 10 GiB on H100 and 20 GiB on B200. On RX budget 2 GiB for reusable backward/optimizer scratch, 1 GiB for runtime and pooling slack, and 1 GiB for compilation, tuning and other transients. Verify each allowance with allocation traces. Do not keep full forward, backward and optimizer workspaces resident independently. On flagship, one `[24,768,864]` FP32 expert bank is 60.75 MiB and one `[24,768,768]` Gram batch is 54 MiB. Reuse Gram, square and correction buffers across five polar iterations. Cache the static identity by short dimension or eliminate its upload in `polar5_3d`. Bound the outstanding parameter update queue before reusing scratch.

### 6.4 Recommended first configurations after the memory gates

Every row uses 32,768 tokens per optimizer update to keep work comparable. Disable automatic curriculum for this comparison. In the current CLI map B to `--batch`, K to `--accum`, T to `--seq`, C to `--ce-chunk` and on to `--grad-ckpt`. `--amp` currently selects F16. BF16 requires Section 1. The existing trainer forces synthetic data for non-Arena presets. A flagship capacity result with that path is a synthetic qualification only.

| Target and mode | Preset | (B, K, T, C, recommended grad_ckpt) | Saved MiB off / on | CE MiB | Charged GiB off / on |
|---|---|---|---:|---:|---:|
| RX Windows Vulkan F16 | Arena | (8, 4, 1024, 512, off) | 2,243.56 / 1,811.56 | 64.004 | 6.76 / 6.34 |
| RX Windows Vulkan F16 | Flagship | (2, 16, 1024, 256, on) | 1,881.80 / 1,512.55 | 64 | 14.49 / 14.13 |
| RX Windows Vulkan F16 | Flagship | (1, 16, 2048, 256, on) | 1,881.80 / 1,512.55 | 64 | 14.49 / 14.13 |
| RX Windows Vulkan F16 | Flagship | (1, 8, 4096, 128, on) | 3,763.59 / 3,025.09 | 32 | 16.30 / 15.58 |
| RX Linux / WSL2 HIP BF16 | Arena | (8, 4, 1024, 512, off) | 2,243.56 / 1,811.56 | 64.004 | 6.76 / 6.34 |
| RX Linux / WSL2 HIP BF16 | Flagship | (2, 16, 1024, 256, on) | 1,881.80 / 1,512.55 | 64 | 14.49 / 14.13 |
| RX Linux / WSL2 HIP BF16 | Flagship | (1, 16, 2048, 256, on) | 1,881.80 / 1,512.55 | 64 | 14.49 / 14.13 |
| RX Linux / WSL2 HIP BF16 | Flagship | (1, 8, 4096, 128, on) | 3,763.59 / 3,025.09 | 32 | 16.30 / 15.58 |
| H100 80 GB CUDA BF16 | Arena | (16, 2, 1024, 1024, off) | 4,487.13 / 3,623.13 | 128.008 | 15.01 / 14.17 |
| H100 80 GB CUDA BF16 | Flagship | (16, 2, 1024, 1024, off) | 15,054.38 / 12,100.38 | 256 | 33.54 / 30.66 |
| H100 80 GB CUDA BF16 | Flagship | (8, 2, 2048, 1024, off) | 15,054.38 / 12,100.38 | 256 | 33.54 / 30.66 |
| H100 80 GB CUDA BF16 | Flagship | (4, 2, 4096, 1024, off) | 15,054.38 / 12,100.38 | 256 | 33.54 / 30.66 |
| B200 CUDA BF16 | Arena | (32, 1, 1024, 2048, off) | 8,974.25 / 7,246.25 | 256.016 | 29.41 / 27.72 |
| B200 CUDA BF16 | Flagship | (32, 1, 1024, 2048, off) | 30,108.75 / 24,200.75 | 512 | 56.59 / 50.82 |
| B200 CUDA BF16 | Flagship | (16, 1, 2048, 2048, off) | 30,108.75 / 24,200.75 | 512 | 56.59 / 50.82 |
| B200 CUDA BF16 | Flagship | (8, 1, 4096, 2048, off) | 30,108.75 / 24,200.75 | 512 | 56.59 / 50.82 |

For RX 4K with replay, the allocation plan charges `9,226,268,122 + 4096*774,424 + 8*128*32,768 + 4*2^30 = 16,726,830,554` bytes. F16 and BF16 use the same two bytes per operand. Driver allocations, allocator fragmentation, unfused operations and WSL overhead may differ substantially. Verify both logical live and physical high-water marks. **Do not present any row as a verified fit for the current executable.** Stop scaling if measured total dedicated memory reaches the lower of the decimal limit and the actual available budget, or if paging begins. If B>1, reduce B and increase K proportionally. At B=1, lowering C from 128 to 64 saves just 16 MiB on flagship. Fix retention, replay or workspace before attempting 4K again.

### 6.5 Throughput model and external baselines

Use useful matrix FLOPs, two per multiply-add. The following normalized rates let the implementer translate an observed sustained effective rate into tokens/s without guessing a hardware efficiency. Count the dense/shared/routed projections, gates on attention, router, tied CE, pointer QKV, semantic query/out, static outs and a causal triangle. Exclude lookup parameters from dense work. Count two selected experts and one uninterrupted document per sequence. Include the five-step FP32 NorMuon matrix work amortized over 32,768 tokens.

```text
D = L*(2*d*d+2*d*g+d*H) + 2*d*U + r*(4*d*W+d*E)
    + V*d + 3*64*d + 3*(2*a*k*d+a*v*d) + 2*2*m*d
model_F_per_token = 6*D + 6*L*d*(T+1)
polar(s,l) = 5*(4*s*s*l + 2*s*s*s)             # s=min(rows,cols), l=max
F_per_token = model_F_per_token + sum(polar)/32768
tokens_per_second = effective_TF_per_second * 1e12 / F_per_token
```

Sum polar over `L*H` Q matrices of shape `64xd`, `2L` KV matrices `gxd`, L output matrices `dxd`, four dense `Fxd`, `2r` shared `Sxd`, `2rE` routed `Wxd`, two static `2mxd`, `6a` semantic `kxd`, three semantic `avxd` and three pointer `64xd` matrices. This yields 162,256,650,240 / 9,415,263,518,720 FLOPs per update. It highlights why an FP32 optimizer can dominate small microbatches. `6*active` alone misprices lookup tables and the optimizer.

| Preset / T | Model matrix FLOPs/token | With polar FLOPs/token | tok/s at 10 effective TF/s | at 50 | at 100 |
|---|---:|---:|---:|---:|---:|
| Arena / 1,024 | 98,483,712 | 103,435,392 | 96,679 | 483,394 | 966,787 |
| Flagship / 1,024 | 772,770,816 | 1,060,101,856 | 9,433 | 47,165 | 94,331 |
| Flagship / 2,048 | 838,831,104 | 1,126,162,144 | 8,880 | 44,399 | 88,797 |
| Flagship / 4,096 | 970,951,680 | 1,258,282,720 | 7,947 | 39,737 | 79,473 |

The three rate columns are **sensitivity examples**, independent of device. Effective rates incorporate the time lost to Witness scans, CE recomputation, packing, other elementwise work, checkpoint replay, launch and memory stalls. Do not substitute theoretical tensor-core peak. For each device and checkpoint mode report `B*K*T / synchronized_step_seconds`, valid tokens/s, median and p95 step time, actual peak bytes and skip count. For a phase estimate use `K*(layout+forward+backward+accumulate) + unscale/check + optimizer + commit` in seconds. Time cold compilation and snapshots separately.

| Historical implementation, separate from Burn | Arena | Flagship 1K / 2K / 4K tok/s | Interpretation |
|---|---:|---:|---|
| RX Vulkan F16 | unknown | unknown | No applicable measured Burn baseline. |
| RX ROCm fast graph4 | 49,760 steady tok/s | unknown | Python VStack ROCm record (`run_u1024m_rocm_s4829_vstack`), micro 16, accumulation 2. Different network and engine. No Linux/WSL2 equivalence assumed. |
| H100 BF16 Pass 5c | unknown | 199,000 / 185,000 / 178,700 | [Production report](../kora_510m_prod/README_510M.md), 56.8 GiB reported peak, accumulation 2. |
| B200 BF16 Pass 5c | unknown | 346,200 / 312,500 / 299,700 | [Production report](../kora_510m_prod/README_510M.md), 108.0 GiB reported peak, accumulation 1. |

These reference runs use different kernels, scheduling and memory management. Their peaks are not predictions for the proposed buffers. Exact Burn throughput and device peak require instrumented runs.

## 7. Implementation order and release gates

| Order | Change | Evidence required to advance |
|---|---|---|
| 0 | Freeze the current Flex oracle. Record both parameter censuses, optimizer role counts and tensor shapes. | Compare the mini model, saved gradients, two updates and resume against [the CPU parity harness](check_burn_parity_cpu.py). Verify counts sum to P and every parameter has one role. |
| 1 | Isolate feature-gated constructors and replace every AMP boolean. Implement one extension leaf end to end. | Resolve the default, Flex-only, each GPU-only and Flex+GPU configurations. Exercise Fusion, autodiff and both checkpoint strategies. Prove an F16 overflow skips weight and load updates, and BF16 uses scale one. Verify the sentinel result by reading it back. |
| 2 | Profile a short baseline before scaling. Split layout, GQA, pointer, CE, MoE, semantic/E2, backward, unscale, polar and snapshots. | Extend [bench.rs](src/bench.rs) beyond synthetic square GEMMs. Include V=16,385 and 32,768, d=256/768, W=288/864, odd tails and backward layouts. Log the selected compiler, dtype, device, memory pool and cache identity. |
| 3 | Compact document data, tiled GQA and CopyDoc/Witness forward/backward, bounded CE. | Test T=1,2,3,4,31,32,33,63,64,65 and ragged batches. Include BOS at every boundary, consecutive BOS, zero legal rows, one legal row, repeated targets, empty copy mass, saturation and equal maxima. Compare each statistic and gradients including credit=0 with nonzero lift. No quadratic allocation on host or device in the optimized training graph. |
| 4 | mHC boundaries, then grouped MoE. | Check stream and anchor gradients, clipping compatibility and dropless oracle separately. Require exact masks, routing IDs on non-tied identical logits and per-expert counts. Pin tie semantics before changing the default. Keep the simpler variant if the fused one loses end-to-end. |
| 5 | Verify the memory contract and replay. | Track real buffer handles and lifetimes through multiple microbatches, the first optimizer state allocation, steady updates, nonzero E2, evaluation, snapshot and resume. Compare both checkpoint modes at equal M. Check that the retained bytes scale linearly at fixed B, and inspect any unexplained difference from Section 6. |
| 6 | Admit an individual capacity candidate. | Validate available VRAM, cold and warm high-water marks, loss and gradient parity, finite updates, and synchronized tokens/s for that one shape. Record actuals separately from the design table. No long training until the limiting phase is optimized. |

For numerical triage start with FP32 `atol=1e-5, rtol=1e-4` on small forward fixtures and `atol=1e-4, rtol=1e-3` on gradients. Calibrate per-output AMP tolerances against the same rounded reference, including relative gradient norms and discrete route changes. Use finite differences away from max, clamp and top-k discontinuities. Explicitly test those discontinuities against the reference subgradient. Treat thresholds as proposals pending fixture evidence.

On a future authorized local test, inspect process ownership first with `Get-CimInstance Win32_Process`, keep exactly one GPU process active, and wait for explicit approval before a subsequent arm. Do not queue this table as a sweep. Cloud work requires a current budget check and explicit authorization. All stages above are future implementation or qualification work.
