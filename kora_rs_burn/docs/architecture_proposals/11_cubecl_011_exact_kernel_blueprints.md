# 11. Exact kernel blueprints for Burn 0.22.1 and CubeCL 0.11.4

**Target** | Kora training on RX 7900 XTX through WGPU/Vulkan, with the existing Flex graph as the CPU oracle.

**Verification scope** | The Rust fences form one module in reading order. They were checked together by the Rust 2024 compiler front end against the prebuilt dependencies matching [the lockfile](../../Cargo.lock), including procedural macro expansion and type checking. No Cargo build, device initialization, shader compilation, kernel execution or timing was performed. The Engram example includes the entire host bridge. The other three families supply device bodies, typed launch shims and differentiation boundaries. Their model adapters and allocation schedules remain implementation work.

| Family | What disappears | What crosses the backward boundary |
|---|---|---|
| 1. [Document attention](#1-document-attention) | Retained score maps, softmax intermediates and eventually the dense layout bias | Five float parents, document IDs, rotation table, ungated output and LSE |
| 2. [Grouped experts](#2-grouped-experts) | Replicated expert banks and padded route values | Stable permutation, segment descriptors, route probabilities, raw preactivations and slot values or replay inputs |
| 3. [Engram](#3-engram) | A serial reduction down the entire index axis per channel | One immutable integer plan per physical table and the table height |
| 4. [DualCopyDoc and Witness](#4-dualcopydoc-and-witness) | Quadratic alignment, mask, feature and target planes | Two base statistics, four final statistics and 36 differentiable outputs per head per row |

Use `M=B*T` for tokens, `H` for query heads, `J` for KV heads and `D` for the attention head width. All size calculations use binary units. Figures are logical payloads or planner estimates. They exclude driver allocations, rounding and unrelated live model state.

## Extension boundary

The design follows [the roadmap](../../MULTI_BACKEND_AND_CUBECL_ROADMAP.md) and [proposal 10](10_hardware_aware_rust_cubecl_kora_v4.md) where they agree with the current source. Four `#[cube(launch_unchecked)]` functions cover the four families. A compile-time phase produces multiple ordered dispatches. A workgroup barrier cannot order two workgroups.

### Version corrections

| Question | Installed API and source relative to the named crate |
|---|---|
| What is the primitive? | `burn-cubecl-0.22.1/src/backend.rs` declares `pub struct CubeBackend;` with `FloatTensorPrimitive = CubeTensor` and the same concrete integer primitive. `CubeBackend<WgpuRuntime, ...>` is invalid here. `burn-wgpu-0.22.1/src/lib.rs` re-exports `WgpuRuntime` and aliases `Wgpu` to `Fusion<CubeBackend>` with fusion enabled, otherwise `CubeBackend`. `burn_cubecl::Cube` follows the same feature choice. |
| How does a high-level input enter? | `burn-tensor-0.22.1/src/tensor/api/{base,extension}.rs` exposes `Tensor<const D: usize, K = Float>`, `into_dispatch(self) -> DispatchTensor` and `from_dispatch(DispatchTensor) -> Self`. `burn-dispatch-0.22.1/src/{device,lib}.rs` defines `DispatchDevice::Cube`, `Flex` and `Autodiff`. Inspect the unwrapped **device**. Pass the original tensor to Dispatch so its tape survives. |
| What does the macro provide? | `burn-backend-extension-0.22.1/src/{lib,routing,fusion}.rs` generates routing to `Cube`, lazy Fusion and routing to a handwritten Autodiff implementation. An unlisted backend panics. Route Flex to ordinary tensor code before the call. Keep inner VJPs callable on Fusion. Use `#[fusion(meta = function)]` for tuples of tensor outputs. Each input tensor contributes a borrowed `burn::backend::fusion::custom::TensorSpec` and the function returns output specs. Content-dependent counts belong in buffers unless already known on the host. |
| What is a launch? | `cubecl-macros-0.11.4/src/{parse/kernel,generate/launch}.rs` generates `unsafe fn launch_unchecked(&Client, CubeCount, CubeDim, ...)` returning `()`. Default addressing is U32. `#[cube(launch_unchecked, address_type = "dynamic")]` adds an `AddressType` immediately after the dimension. `#[cube]` alone makes a device helper. `#[cube(launch)]` generates a checked `launch`. |
| What are the arguments? | `cubecl-runtime-0.11.4/src/server/base.rs` defines `CubeCount::Static(u32,u32,u32)` and `CubeDim::new_1d(x: u32)`, `new_2d(x,y)` and `new_3d(x,y,z)`. `cubecl-core-0.11.4/src/frontend/container/tensor/launch.rs` defines an owned `TensorArg`, variants `Handle { handle: TensorBinding }` and `Alias { input_pos: usize, strides: Strides, shape: Shape }`. Use `CubeTensor::into_tensor_arg(self) -> TensorArg`. A raw slice uses `BufferArg`. |
| Which element and storage APIs apply? | In `cubecl-core-0.11.4/src/frontend` see `element/float.rs`, `container/vector/base.rs`, `container/shared_memory.rs` and `operation/unary.rs`. Use `F: Float`, `Vector<F, N>` with `N: Size`, e.g. `Const<4>`, and `Shared::<[f32]>::new_slice(128usize)`. The older `Line<F>` and `SharedMemory` spellings do not provide these frontend types. The scalar methods are `.exp()`, `.ln()`, `.log1p()` and `.sqrt()`. |
| How are types specialized? | `cubecl-std-0.11.4/src/tensor/identity.rs` uses `Tensor<Vector<C, N>>`, `#[define(C)] _elem: ElemType` and a launch-time vector width before tensor arguments. `burn-cubecl-0.22.1/src/kernel/ctc.rs` shows `#[define(F, I)] _dtypes: [ElemType; 2]`. Scalar specializations below omit both extras. For vectors, `len()` counts vectors, offsets must respect line width and the last stride must permit the access. |

### RDNA3 capability contract

[AMD's device table](https://rocm.docs.amd.com/en/docs-6.1.1/reference/gpu-arch-specs.html) lists gfx1100, 96 CUs, 24 GiB, wave size 32 and 128 KiB LDS for the RX 7900 XTX. The [RDNA organization](https://gpuopen.com/download/RDNA_Architecture_public.pdf#page=19) gives 128 KiB per two-CU workgroup processor and up to 64 KiB per workgroup. **64 KiB per CU** is the arithmetic share. Occupancy and the usable storage of a Vulkan workgroup must be determined separately. Use at most `min(32768, hardware.max_shared_memory_size)` bytes for these kernels.

[AMD WMMA](https://gpuopen.com/learn/wmma_on_rdna3/) supports 16x16x16 operations. [VK_KHR_cooperative_matrix](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html) exposes device-dependent configurations. In `cubecl-wgpu-0.11.4/src/backend/vulkan/features.rs` the extension is negotiated. In `backend/vulkan.rs::register_cmma` CubeCL queries the driver, keeps subgroup scope, non-saturating accumulation and equal result/C types, converts the types and inserts `MmaConfig` records. Require the exact F16/F16/F32 record. A device name, shader F16 or a minimum matrix dimension alone is insufficient.

`cubecl-wgpu-0.11.4/src/runtime.rs` uses reported subgroup bounds on this platform, sets `max_bindings` to the storage-buffer limit minus one with saturation, and uses the reported workgroup storage limit. `src/compiler/base.rs::check_shared_memory` checks the compiled requirement. `cubecl-ir-0.11.4/src/properties.rs` explicitly warns that AMD WGPU can expose a range. This first schedule requires fixed 32 for `flash` and `copy_doc`. Use an LDS reduction with explicit logical lanes or the oracle on a variable-width adapter. `grouped` and `engram` work without subgroup instructions.

```rust
use burn::backend::{Backend, Dispatch, DispatchDevice, TensorMetadata,
    backend_extension, tensor::{FloatTensor, IntTensor}};
use burn::backend::autodiff::{Autodiff, NodeId,
    checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
    grads::Gradients, ops::{Backward, Ops, OpsKind}};
use burn::tensor::{Tensor as BT, Int, DType, Shape, TensorData, module::embedding};
use burn_cubecl::{CubeBackend, tensor::CubeTensor, kernel::into_contiguous,
    ops::numeric::empty_device_contiguous_dtype};
use cubecl::{prelude::*, features::{MmaConfig, Plane, TypeUsage}, ir::FloatKind};
use half::f16;

fn vulkan_client(x: &BT<2>) -> Option<Client> {
    let dev = x.device().without_autodiff();
    match dev.as_dispatch() {
        DispatchDevice::Cube(d @ cubecl::Device::Wgpu(w))
            if w.backend == cubecl::wgpu::WgpuBackend::Vulkan => Some(d.client()),
        _ => None,
    }
}

fn wave32(client: &Client) -> bool {
    let h = &client.properties().hardware;
    h.plane_size_min == 32 && h.plane_size_max == 32
        && client.features().plane.contains(Plane::Ops)
}

fn matrix16(client: &Client) -> bool {
    let f = client.features();
    let a = ElemType::Float(FloatKind::F16);
    wave32(client) && f.types.elem.get(&a).is_some_and(|u|
        u.contains(TypeUsage::Buffer) && u.contains(TypeUsage::Conversion)
        && u.contains(TypeUsage::Arithmetic))
        && f.matmul.cmma.contains(&MmaConfig {
            a_type: a, b_type: a, cd_type: ElemType::Float(FloatKind::F32),
            m: 16, n: 16, k: 16,
        })
}

#[cube]
fn fragment(a: &[f16], bt: &[f16], out: &mut [f32]) {
    let x = cmma::Matrix::<f16>::from_slice(cmma::MatrixIdent::A,
        16usize, 16usize, 16usize, cmma::MatrixLayout::RowMajor, a, 16);
    let y = cmma::Matrix::<f16>::from_slice(cmma::MatrixIdent::B,
        16usize, 16usize, 16usize, cmma::MatrixLayout::ColMajor, bt, 16);
    let z = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator,
        16usize, 16usize, 16usize, cmma::MatrixLayout::Undefined, 0.0f32);
    cmma::execute(&x, &y, &z, &z);
    cmma::store(out, &z, 16, cmma::MatrixLayout::RowMajor);
}

#[cube]
fn widen<F: Float, N: Size>(v: Vector<F, N>) -> Vector<f32, N> {
    Vector::cast_from(v)
}
```

The `fragment` helper is an optional single-plane product of two full 256-element half panels, with the second stored transposed. Its 256 outputs are FP32. Every participating lane executes both loads, the multiply and the store. A GEMM must carry the accumulator across K panels before the final store. Pad tails with zeros, use disjoint destinations per plane and honor backend alignment. This follows `cubecl-core-0.11.4/src/{frontend/cmma,runtime_tests/cmma}.rs`. The four reference bodies use scalar FP32 storage and accumulation. Enabling CMMA changes operand rounding and needs a separate parity result.

**Before every unsafe launch**

1. Validate shapes, ranks, dtype, device and Autodiff context before consuming inputs. Normalize layouts with `burn_cubecl::kernel::into_contiguous`. It untiles and handles views. `into_tensor_arg` rejects storage-tiled bindings. Avoid per-tile conversion of a bank.
2. Bound all products, offsets, loop increments, metadata and padded grids in checked host arithmetic before narrowing. Reject empty dimensions or handle them on the host. Check `max_cube_count` on every axis, `max_cube_dim`, `max_units_per_cube`, `max_bindings` including metadata, and `memory.max_page_size` for each allocation. Validate all indirect indices by construction. A safe model API must keep launchers accepting trusted plans private.
3. Bind a fresh contiguous tensor per write target. For a compile-time unused parameter bind a valid small tensor of its declared dtype, with distinct dummy outputs. Count the complete signature when choosing a variant. Split a phase signature or use the oracle if binding limits are tight. Allocate uninitialized storage only for fully overwritten ranges. Initialize holes and every sentinel explicitly.
4. Keep producers and consumers on the same ordered execution stream, with explicit dependencies in the Fusion operation. Every lane of a cube must reach every `sync_cube()` in the same order. No lane may leave a subgroup reduction early. The `#[comptime]` phase is a host specialization constant. Changing input data belongs in tensors or ordinary scalar arguments.

### A complete Dispatch and Autodiff example

Read the following block together with [the builder, wrapper and device code](#3-engram). `lookup4` takes the same IDs that the existing host hash loop supplies. It tests the backend before invoking `<Dispatch as Lookup>::read_rows`. The generated Fusion operation records metadata and defers the raw `CubeBackend` call. A second trait carries the VJP on the inner backend, including `Fusion<CubeBackend>`.

```rust
fn row_shape(x: &Shape, len: &usize) -> Shape { Shape::new([*len, x[1]]) }

#[backend_extension(Cube, Fusion, Autodiff)]
trait Lookup: Backend {
    #[fusion(dtype = w, shape = row_shape(w, n))]
    fn read_rows(w: FloatTensor<Self>, plan: IntTensor<Self>,
                 n: usize, parts: usize, runs: usize) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait ReduceRows: Backend {
    #[fusion(dtype = dy, shape = row_shape(dy, rows))]
    fn row_vjp(dy: FloatTensor<Self>, plan: IntTensor<Self>,
               rows: usize, parts: usize, runs: usize) -> FloatTensor<Self>;
}

#[derive(Debug)]
struct RowGrad;

impl<B: ReduceRows> Backward<B, 1> for RowGrad {
    type State = (IntTensor<B>, usize, usize, usize);
    fn backward(self, ops: Ops<Self::State, 1>, g: &mut Gradients, _: &mut Checkpointer) {
        let dy = g.consume::<B>(&ops.node);
        let (plan, rows, parts, runs) = ops.state;
        if let Some(parent) = &ops.parents[0] {
            g.register::<B>(parent.id, B::row_vjp(dy, plan, rows, parts, runs));
        }
    }
}

impl<B: Lookup + ReduceRows, C: CheckpointStrategy> Lookup for Autodiff<B, C> {
    fn read_rows(w: FloatTensor<Self>, plan: IntTensor<Self>,
                 n: usize, parts: usize, runs: usize) -> FloatTensor<Self> {
        let rows = w.primitive().shape().dims::<2>()[0];
        let op = <RowGrad as Backward<B, 1>>::prepare::<C>(RowGrad, [w.node()])
            .compute_bound().stateful();
        match op {
            OpsKind::Tracked(prep) => {
                let state = (plan.clone(), rows, parts, runs);
                let y = B::read_rows(w.into_primitive(), plan, n, parts, runs);
                prep.finish(state, y)
            }
            OpsKind::UnTracked(prep) => prep.finish(
                B::read_rows(w.into_primitive(), plan, n, parts, runs)),
        }
    }
}

impl Lookup for CubeBackend {
    fn read_rows(w: CubeTensor, plan: CubeTensor, n: usize,
                 parts: usize, runs: usize) -> CubeTensor {
        let out = allocate(&w, n);
        submit(&into_contiguous(w), &into_contiguous(plan), &out, n, parts, runs, 0);
        out
    }
}

impl ReduceRows for CubeBackend {
    fn row_vjp(dy: CubeTensor, plan: CubeTensor, rows: usize,
               parts: usize, runs: usize) -> CubeTensor {
        let dy = into_contiguous(dy);
        let plan = into_contiguous(plan);
        let n = dy.shape().dims::<2>()[0];
        let dst = allocate(&dy, rows);
        submit(&dy, &plan, &dst, n, parts, runs, 3);
        if parts == runs {
            submit(&dy, &plan, &dst, n, parts, runs, 4);
        } else {
            let tmp = allocate(&dy, parts);
            submit(&dy, &plan, &tmp, n, parts, runs, 1);
            submit(&tmp, &plan, &dst, n, parts, runs, 2);
        }
        dst
    }
}

fn allocate(x: &CubeTensor, rows: usize) -> CubeTensor {
    let c = x.shape().dims::<2>()[1];
    empty_device_contiguous_dtype(x.client.clone(), x.device.clone(),
        Shape::new([rows, c]), DType::F32)
}

fn submit(x: &CubeTensor, plan: &CubeTensor, y: &CubeTensor,
          n: usize, parts: usize, runs: usize, phase: u32) {
    x.assert_is_on_same_device(plan);
    x.assert_is_on_same_device(y);
    assert_eq!((x.dtype, plan.dtype, y.dtype), (DType::F32, DType::I32, DType::F32));
    let [rows, c] = y.shape().dims::<2>();
    assert!(matches!(c, 4 | 8 | 16) && x.shape().dims::<2>()[1] == c);
    assert_eq!(plan.shape().dims::<1>(), [2*n + parts + 2*runs + 2]);
    let jobs = match phase {
        0 | 3 => (rows*c).div_ceil(128),
        1 => parts,
        2 => runs,
        4 => (runs*c).div_ceil(128),
        _ => unreachable!(),
    };
    let gx = jobs.min(65535);
    let gy = jobs.div_ceil(gx);
    let count = CubeCount::Static(gx as u32, gy as u32, 1);
    // SAFETY: the private builder supplies bounded indices, disjoint runs and
    // complete segments. The wrapper bounds all products and checks the grid.
    unsafe {
        engram::launch_unchecked(&x.client, count, CubeDim::new_1d(128),
            x.clone().into_tensor_arg(), plan.clone().into_tensor_arg(),
            y.clone().into_tensor_arg(), n, parts, runs, phase);
    }
}
```

**Tape API.** In `burn-autodiff-0.22.1/src/ops/backward.rs`, `Backward<B, const N: usize>: Send + Debug` requires `B: Backend` and `Self: Sized + 'static`. Its `State: Clone + Send + Debug + 'static`. `prepare<C: CheckpointStrategy>(self, nodes: [NodeGuard; N]) -> OpsPrep<Self, B, Self::State, C, N>` takes guards while inputs are still live. The source has **no `prepare_state` method**. The state preparation sequence is `prepare::<C>(...).compute_bound().stateful()` followed by `OpsKind::Tracked(mut op)` or `OpsKind::UnTracked(op)` and the appropriate `finish` overload.

- `ops/base.rs` defines `Ops<S,N>` with `parents: [Option<NodeRef>; N]`, `node: NodeRef` and `state: S`. Count all differentiable input positions, including any currently frozen ones. Only present parents receive gradients. The integer primitive of `Autodiff<B,C>` is already the inner integer primitive.
- `checkpoint/strategy.rs` requires `CheckpointStrategy: Clone + Copy + Debug + Default + Send + Sync + 'static` and defines `NoCheckpointing` and `BalancedCheckpointing`. Preserve the strategy carried by Dispatch. `op.checkpoint(&x) -> NodeId` and `cp.retrieve_node_output::<FloatTensor<B>>(id)` form a pair. The Engram VJP needs no weight values. Attention needs all five inputs.
- `grads.rs` consumes the output gradient once and adds repeated registrations for shared parent IDs. The tracked call is `finish(state, output)`, the untracked call `finish(output)`. Save auxiliary statistics as inner tensors. Pack jointly differentiable outputs into one float tensor and split with Burn operations. See `burn-0.22.1/tests/backend_extension_runtime.rs::autodiff_gradients` and `burn-core-0.22.1/tests/backend_extension_fusion.rs`.

The following generic adapter demonstrates checkpointed parents. `FlashRaw` is a local interface. Implement its two methods by delegating to an inner `#[backend_extension(Cube, Fusion)]` trait with five individual float arguments and tuple results. The fixed arrays here live inside Rust, outside the extension macro's argument grammar. `eval5` returns a contiguous 64-channel result and the packed 65-channel saved tensor, or a view plus its backing tensor. `vjp5` returns gradients in the same order as the inputs.

```rust
trait FlashRaw: Backend {
    fn eval5(x: [FloatTensor<Self>; 5], doc: IntTensor<Self>, cs: FloatTensor<Self>)
        -> (FloatTensor<Self>, FloatTensor<Self>);
    fn vjp5(x: [FloatTensor<Self>; 5], doc: IntTensor<Self>, cs: FloatTensor<Self>,
            saved: FloatTensor<Self>, dy: FloatTensor<Self>) -> [FloatTensor<Self>; 5];
}

#[derive(Debug)]
struct FlashGrad;

impl<B: FlashRaw> Backward<B, 5> for FlashGrad {
    type State = ([NodeId; 5], IntTensor<B>, FloatTensor<B>, FloatTensor<B>);
    fn backward(self, ops: Ops<Self::State, 5>, g: &mut Gradients, cp: &mut Checkpointer) {
        let dy = g.consume::<B>(&ops.node);
        let (ids, doc, cs, saved) = ops.state;
        let x = ids.map(|id| cp.retrieve_node_output::<FloatTensor<B>>(id));
        let dx = B::vjp5(x, doc, cs, saved, dy);
        for (parent, grad) in ops.parents.into_iter().zip(dx) {
            if let Some(node) = parent { g.register::<B>(node.id, grad); }
        }
    }
}

fn attach_flash<B: FlashRaw, C: CheckpointStrategy>(
    x: [FloatTensor<Autodiff<B, C>>; 5], doc: IntTensor<B>, cs: FloatTensor<B>,
) -> FloatTensor<Autodiff<B, C>> {
    let nodes = x.each_ref().map(|t| t.node());
    let prep = <FlashGrad as Backward<B, 5>>::prepare::<C>(FlashGrad, nodes)
        .compute_bound().stateful();
    match prep {
        OpsKind::Tracked(mut op) => {
            let ids = x.each_ref().map(|t| op.checkpoint(t));
            let (y, saved) = B::eval5(x.map(|t| t.into_primitive()), doc.clone(), cs.clone());
            op.finish((ids, doc, cs, saved), y)
        }
        OpsKind::UnTracked(op) => {
            let (y, _) = B::eval5(x.map(|t| t.into_primitive()), doc, cs);
            op.finish(y)
        }
    }
}
```

## 1. Document attention

**Replacement site.** In [KoraAttention::forward_with_chunk](../../src/model.rs) keep the projections, routed V mix, `v_for_anchor` branch, output sigmoid gate and final projection in Burn. Feed raw FP32 Q, raw FP32 K, mixed V, and the two learned `RmsNorm.gamma` vectors to `attach_flash`. Shapes are `[B,H,T,64]`, `[B,J,T,64]`, `[B,J,T,64]`, `[64]` and `[64]`. Transpose the projection results and make the slices contiguous once. The channel specialization is exact for Arena and Flagship. Use the existing graph for Mini's width 32 or provide the corresponding one-element-per-lane specialization.

**Metadata.** [DocumentLayout::build](../../src/layers.rs) resets the running ID and start at each batch row. Increment the ID **before** assigning each BOS, including adjacent BOS tokens. Use `doc = docs_cpu[B,T]` as I32. Pack `cs[B,T,32]` as the existing 16 relative-position cosines followed by 16 sines. Use `rel=t-doc_start` and frequency `theta^(-2*j/64)`. The first and third quarters rotate together. The second and fourth pass through. Include the BOS diagonal. For `[a,BOS,BOS,b,c]` the legal intervals are `[0,0], [1,1], [2,2], [2,3], [2,4]`.

**Planner delta.** [causal_pairs and retained_attention_bytes](../../src/planner.rs) charge `sum(block_len * block_end)` pairs per head. At T=4096, eight 512-row blocks give 9,437,184 pairs. The current three-map accounting gives `3*4*12*9,437,184 = 1,358,954,496` bytes per live layer at B=1. This is **1.265625 GiB** with one replayed layer and **17.71875 GiB** across 14 layers with full autograd. The two-map scenario in proposal 10 predates this planner. The new saved tensor costs `4*B*H*T*65`, or 12.1875 MiB per live layer, including 192 KiB of LSE. There is no global score, probability, dScore or expanded KV tensor.

The old additive mask is finite (`-1e9`). The kernel excludes disallowed pairs exactly. Compare against the old path in its finite, masked-underflow regime, and against an explicit Boolean oracle for adversarial scores. Make `attn_bias` lazy in the eventual adapter, including `plain_layout` in [remat.rs](../../src/remat.rs). Only remove the shared 64 MiB 4K bias allocation when no remaining consumer needs it.

### Launch and ownership

Use `CubeDim::new_1d(128)` and `CubeCount::Static(ceil(T/4), heads_owned, B)` after narrowing to u32. Four Wave32 planes own up to four rows. Each lane holds channels `l` and `l+32`. Invalid tail planes load a clamped row and suppress stores. The streamed panel has 32 rows, each with a 64-wide transformed vector and a 64-wide payload. One stage uses `32*2*64*4 = 16,384` LDS bytes. Reuse it only after the second barrier. A 16-row variant halves the LDS. The same schedule runs on mixed-length documents because the predicate is per pair.

| Phase | Resident `a,ga` / streamed `b,gb` | Extra input | Destination |
|---|---|---|---|
| 0, H heads | Q, gammaQ / K, gammaK | V | `out=Saved[B,H,T,65]`, columns 0..63 are O, column 64 is LSE |
| 1, H heads | Q, gammaQ / K, gammaK | V, Saved, `dy=dO` | `out=dQraw`, `dg` per-row gammaQ contributions, `side=Delta[B,H,T]` |
| 2, J heads | K, gammaK / Q, gammaQ | V, Saved, dO, Delta | `out=dKraw`, `dg` per-row gammaK contributions, `side=dV` |

Each `dg` has its resident input shape. Sum over batch, head and sequence in FP32 before registration. A second deterministic per-channel reduction can consume bounded chunks of `dg`. Keep the two gamma gradients separate. In phase 2 the KV owner visits every associated query head `h=kv*(H/J)+g`. Require `H%J=0`. No floating-point atomics are needed.

```rust
#[cube]
fn rms_pair(x: &Tensor<f32>, g: &Tensor<f32>, cs: &Tensor<f32>,
            row: usize, token: usize, l: usize) -> (f32, f32, f32) {
    let a = x[64*row+l];
    let b = x[64*row+l+32];
    let inv = 1.0f32 / (plane_sum(a*a + b*b) / 64.0f32 + 1.0e-5f32).sqrt();
    let u = a * inv * g[l];
    let v = b * inv * g[l+32];
    let mut s = 0.0f32;
    let mut c = 1.0f32;
    if l < 16 {
        c = cs[token*32+l];
        s = cs[token*32+l+16];
    }
    (u*c - v*s, v*c + u*s, inv)
}

#[cube(launch_unchecked)]
fn flash(a: &Tensor<f32>, b: &Tensor<f32>, ga: &Tensor<f32>, gb: &Tensor<f32>,
         v: &Tensor<f32>, doc: &Tensor<i32>, cs: &Tensor<f32>,
         saved: &Tensor<f32>, dy: &Tensor<f32>, delta: &Tensor<f32>,
         out: &mut Tensor<f32>, dg: &mut Tensor<f32>, side: &mut Tensor<f32>,
         #[comptime] phase: u32) {
    let l = UNIT_POS_PLANE as usize;
    let wave = PLANE_POS as usize;
    let batch = CUBE_POS_Z as usize;
    let h = CUBE_POS_Y as usize;
    let t = a.shape(2);
    let pos = 4 * CUBE_POS_X as usize + wave;
    let i = if pos < t { pos } else { t-1 };
    let token = batch*t+i;
    let r = (batch*a.shape(1)+h)*t+i;
    let (a0,a1,inv) = rms_pair(a,ga,cs,r,token,l);
    let mut m = 0.0f32;
    let mut den = 0.0f32;
    let mut o0 = 0.0f32;
    let mut o1 = 0.0f32;
    let mut dv0 = 0.0f32;
    let mut dv1 = 0.0f32;
    let mut d = 0.0f32;
    if comptime![phase == 1] {
        d = plane_sum(dy[64*r+l]*saved[65*r+l] + dy[64*r+l+32]*saved[65*r+l+32]);
    }
    let mut tile = Shared::new_slice(4096usize);
    let mut loops = 1usize;
    if comptime![phase == 2] { loops = b.shape(1)/a.shape(1); }
    let mut g = 0usize;
    while g < loops {
        let bh = if comptime![phase == 2] { h*loops+g } else { h/(a.shape(1)/b.shape(1)) };
        let mut start = 0usize;
        let mut stop = t;
        if comptime![phase == 2] {
            start = (4 * CUBE_POS_X as usize / 32) * 32;
        } else {
            let end = 4 * CUBE_POS_X as usize + 4;
            if end < t { stop = end; }
        }
        while start < stop {
            let mut k = wave;
            while k < 32 {
                let j = if start+k < t { start+k } else { t-1 };
                let z = (batch*b.shape(1)+bh)*t+j;
                let (b0,b1,_) = rms_pair(b,gb,cs,z,batch*t+j,l);
                let u = k*64+l;
                tile[u] = b0;
                tile[u+32] = b1;
                if comptime![phase == 2] {
                    tile[u+2048] = dy[z*64+l];
                    tile[u+2080] = dy[z*64+l+32];
                } else {
                    tile[u+2048] = v[z*64+l];
                    tile[u+2080] = v[z*64+l+32];
                }
                k += 4;
            }
            sync_cube();
            let mut j = start;
            while j < start+32 && j < stop {
                let u = (j-start)*64+l;
                let b0 = tile[u];
                let b1 = tile[u+32];
                let f0 = tile[u+2048];
                let f1 = tile[u+2080];
                let score = plane_sum(a0*b0+a1*b1) * 0.125f32;
                let causal = if comptime![phase == 2] { i <= j } else { j <= i };
                let legal = causal && doc[token] == doc[batch*t+j];
                if comptime![phase == 0] {
                    if legal {
                        let top = if den == 0.0f32 || score > m { score } else { m };
                        let alpha = if den == 0.0f32 { 0.0f32 } else { (m-top).exp() };
                        let w = (score-top).exp();
                        den = alpha*den + w;
                        o0 = alpha*o0 + w*f0;
                        o1 = alpha*o1 + w*f1;
                        m = top;
                    }
                } else {
                    let mut qr = r;
                    let dp = if comptime![phase == 2] {
                        qr = (batch*b.shape(1)+bh)*t+j;
                        d = delta[qr];
                        plane_sum(f0*v[64*r+l] + f1*v[64*r+l+32])
                    } else {
                        plane_sum(f0*dy[64*r+l] + f1*dy[64*r+l+32])
                    };
                    if legal {
                        let p = (score-saved[65*qr+64]).exp();
                        let ds = p * (dp-d) * 0.125f32;
                        o0 += ds*b0;
                        o1 += ds*b1;
                        if comptime![phase == 2] {
                            dv0 += p*f0;
                            dv1 += p*f1;
                        }
                    }
                }
                j += 1;
            }
            sync_cube();
            start += 32;
        }
        g += 1;
    }
    if comptime![phase == 0] {
        if pos < t {
            out[65*r+l] = o0/den;
            out[65*r+l+32] = o1/den;
            if l == 0 { out[65*r+64] = m+den.ln(); }
        }
    } else {
        let mut c = 1.0f32;
        let mut s = 0.0f32;
        if l < 16 {
            c = cs[token*32+l];
            s = cs[token*32+l+16];
        }
        let u = o0*c+o1*s;
        let w = o1*c-o0*s;
        let x0 = a[64*r+l]*inv;
        let x1 = a[64*r+l+32]*inv;
        let v0 = u*ga[l];
        let v1 = w*ga[l+32];
        let corr = plane_sum(v0*x0+v1*x1)/64.0f32;
        if pos < t {
            out[64*r+l] = inv*(v0-x0*corr);
            out[64*r+l+32] = inv*(v1-x1*corr);
            dg[64*r+l] = u*x0;
            dg[64*r+l+32] = w*x1;
            if comptime![phase == 2] {
                side[64*r+l] = dv0;
                side[64*r+l+32] = dv1;
            } else {
                if l == 0 { side[r] = d; }
            }
        }
    }
}
```

For each legal score `s`, `m' = max(m,s)`, `alpha = exp(m-m')`, `w = exp(s-m')`, `l' = alpha*l+w` and `o' = alpha*o+w*V`. Use `alpha=0` on the first legal key. Masked panels leave the state untouched. Every valid attention row contains its diagonal. The forward output is `o/l` with `LSE=m+ln(l)`.

Backward reconstructs `P=exp(s-LSE)`. Compute `Delta=dO dot O`, `dS=P*(dO dot V-Delta)`, then `dQrot=sum(dS*Krot)/8`, `dKrot=sum(dS*Qrot)/8` and `dV=sum(P*dO)`. Apply the transpose rotation before differentiating the learned RMS. For normalized `xhat=x*inv` and the unrotated gradient `u`, `dgamma=u*xhat` and `dx=inv*(u*gamma-xhat*mean(xhat*u*gamma))`. The epsilon is `1e-5`, consistent with [config.rs](../../src/config.rs) and `burn-nn-0.22.1/src/modules/norm/rms.rs`. Register the V gradient on the mixed value parent so later anchor contributions join it.

## 2. Grouped experts

[The current router](../../src/moe.rs) already preserves every assignment. Its dense branch runs for `E<=8` or `M<=256`. Keep that branch as a small-shape oracle. The packed path calls `select(0, experts)` on both banks for each chunk. With `M=4096, E=24, d=768, W=864` its width is 352 and its shape bound is 47 tiles. The two selected FP32 banks account for `2*47*d*W*4 = 237.9375 MiB` of logical payload across the chunks of one layer. Actual simultaneous liveness depends on the tape.

Keep the FP32 router in Burn initially. Rank `detach(logits)+load.bias`, break ties by lower ID, mask the first winner to negative infinity, then rank again. Set `p=softmax(gather(logits, ids))` **before** the factor of two. Use raw logits for the probability path. The detached bias only affects IDs. Preserve the existing `valid_f`-filtered histogram for balancing, including its exclusion of ignored targets. Both routes of **every** real token still enter the compute queue. Freeze the load state during replay.

### Descriptor ABI and dispatches

Let `n=2*M`, ordinal `s=2*m+rank`, `e=E<=128`, `w=W`, `L=ceil(n/128)` and `A=ceil(n/16)+E-1`. Summing per-expert tile ceilings proves A covers the most skewed legal loads. Use row-major I32 `ids[n]` and `perm[n]`, FP32 `X[M,d]`, `Up[E,d,w]` and `Down[E,w,d]`. The plan contains `E+1` segment boundaries, `L*E` chunk offsets, then `A` triples `(owner, first, len)`. Zero the complete plan before phase 1. The unused tail has `len=0`. Each live descriptor uses 12 bytes. The entire plan at the example shape costs 12,664 bytes.

All grids use 128 units per cube. `linear(k)` means `ceil(k/128)` cubes and a final bounds guard, using a factored 2D grid if necessary. Rows marked `(x,y)` have z=1. Parameter names refer to the entry point below. All transitions are ordered launches.

| Phase | Grid | Read bindings | Write bindings |
|---|---|---|---|
| 0 | linear(LE) | ids | `index=hist[L,E]` |
| 1 | (1,1) | `info=hist` | `index=plan`, pre-zeroed |
| 2 | linear(n) | ids, `info=plan` | `index=perm`, sorted position to original ordinal |
| 3 | (A,ceil(w/128)) | `info=plan, perm, a=X, b=Up` | `z=U[n,w], aux=H2[n,w]` |
| 4 | (A,ceil(d/128)) | `info=plan, perm, a=H2, b=Down` | `z=Y[n,d]` |
| 5 | linear(Md) | `a=Y, b=p` | `z=output[M,d]` |
| 6 | (n,1) | `a=dOutput, b=Y, c=p` | `z=dY[n,d], aux=dp[n]` |
| 7 | linear(nw) | `ids, a=dY, b=Down, c=U` | `z=dU[n,w]` |
| 8 | (ceil(dw/128),E) | `info=plan, perm, a=X, b=H2, c=dY, du=dU` | `z=dUp, aux=dDown` |
| 9 | linear(Md) | `ids, b=Up, du=dU` | `z=dX[M,d]` |

The simple ranking pass scans at most 127 previous ordinals in its chunk. Replace it with a block prefix only after establishing parity. The projection bodies show the exact bank indexing and single-writer rules. They prioritize correctness over throughput. Stage 16x32 rows and 32x64 weight panels for a faster tiled specialization. One FP32 stage is `(16+64)*32*4 = 10,240` bytes. The half version uses 5,120 bytes and four 16x16 output fragments with two K steps. Keep the first square and down path wide for the v3 baseline. Never stage all 864 channels for all rows in LDS.

```rust
#[cube]
fn positive(u: f32, #[comptime] bounded: bool) -> f32 {
    let mut x = u;
    if u < 0.0f32 { x = 0.0f32; }
    if comptime![bounded] {
        if u > 16.0f32 { x = 16.0f32; }
    }
    x
}

#[cube(launch_unchecked)]
fn grouped(ids: &Tensor<i32>, info: &Tensor<i32>, perm: &Tensor<i32>,
           a: &Tensor<f32>, b: &Tensor<f32>, c: &Tensor<f32>, du: &Tensor<f32>,
           index: &mut Tensor<i32>, z: &mut Tensor<f32>, aux: &mut Tensor<f32>,
           n: usize, e: usize, d: usize, w: usize,
           #[comptime] phase: u32, #[comptime] bounded: bool) {
    let i = ABSOLUTE_POS;
    let lane = UNIT_POS_X as usize;
    let blocks = (n+127)/128;
    let desc = e+1+blocks*e;
    if comptime![phase == 0] {
        if i < blocks*e {
            let expert = i%e;
            let lo = (i/e)*128;
            let mut k = lo;
            let mut count = 0i32;
            while k < lo+128 && k < n {
                if ids[k] as usize == expert { count += 1; }
                k += 1;
            }
            index[i] = count;
        }
    }
    if comptime![phase == 1] {
        let mut totals = Shared::new_slice(128usize);
        let mut count = 0i32;
        if lane < e {
            for j in 0..blocks { count += info[j*e+lane]; }
        }
        totals[lane] = count;
        sync_cube();
        if lane < e {
            let mut begin = 0i32;
            let mut tile = 0usize;
            for k in 0..lane {
                begin += totals[k];
                tile += (totals[k] as usize + 15)/16;
            }
            index[lane] = begin;
            if lane+1 == e { index[e] = begin+count; }
            let mut cursor = begin;
            for j in 0..blocks {
                index[e+1+j*e+lane] = cursor;
                cursor += info[j*e+lane];
            }
            let mut k = 0i32;
            while k < count {
                let ptr = desc+3*tile;
                index[ptr] = lane as i32;
                index[ptr+1] = begin+k;
                index[ptr+2] = if count-k < 16 { count-k } else { 16i32 };
                k += 16;
                tile += 1;
            }
        }
    }
    if comptime![phase == 2] {
        if i < n {
            let expert = ids[i] as usize;
            let mut dst = info[e+1+(i/128)*e+expert] as usize;
            for j in (i/128)*128..i {
                if ids[j] as usize == expert { dst += 1; }
            }
            index[dst] = i as i32;
        }
    }
    if comptime![phase == 3 || phase == 4] {
        let ptr = desc+3*CUBE_POS_X as usize;
        let col = CUBE_POS_Y as usize * 128 + lane;
        let width = if comptime![phase == 3] { w } else { d };
        let red = if comptime![phase == 3] { d } else { w };
        let len = info[ptr+2] as usize;
        if col < width && len > 0 {
            let owner = info[ptr] as usize;
            let start = info[ptr+1] as usize;
            for j in 0..len {
                let slot = perm[start+j] as usize;
                let row = if comptime![phase == 3] { slot/2 } else { slot };
                let mut sum = 0.0f32;
                for k in 0..red {
                    sum += a[row*red+k]*b[(owner*red+k)*width+col];
                }
                let dst = slot*width+col;
                if comptime![phase == 3] {
                    z[dst] = sum;
                    let h = positive(sum, bounded);
                    aux[dst] = h*h;
                } else {
                    z[dst] = sum;
                }
            }
        }
    }
    if comptime![phase == 5] {
        if i < n/2*d {
            let s = 2*(i/d);
            let j = s*d+i%d;
            z[i] = 2.0f32*(b[s]*a[j]+b[s+1]*a[j+d]);
        }
    }
    if comptime![phase == 6] {
        let s = CUBE_POS_X as usize;
        let mut tmp = Shared::new_slice(128usize);
        let mut sum = 0.0f32;
        let mut j = lane;
        while j < d {
            let g = a[(s/2)*d+j];
            z[s*d+j] = 2.0f32*c[s]*g;
            sum += g*b[s*d+j];
            j += 128;
        }
        tmp[lane] = sum;
        sync_cube();
        let mut step = CUBE_DIM_X as usize / 2;
        while step > 0 {
            if lane < step {
                let t = tmp[lane]+tmp[lane+step];
                tmp[lane] = t;
            }
            sync_cube();
            step /= 2;
        }
        if lane == 0 { aux[s] = 2.0f32*tmp[0]; }
    }
    if comptime![phase == 7] {
        if i < n*w {
            let s = i/w;
            let owner = ids[s] as usize;
            let u = c[i];
            let mut live = u > 0.0f32;
            if comptime![bounded] { live = live && u < 16.0f32; }
            let mut sum = 0.0f32;
            if live {
                for j in 0..d { sum += a[s*d+j]*b[(owner*w+i%w)*d+j]; }
                sum = sum*(2.0f32*u);
            }
            z[i] = sum;
        }
    }
    if comptime![phase == 8] {
        let expert = CUBE_POS_Y as usize;
        let pair = CUBE_POS_X as usize * 128 + lane;
        if pair < d*w {
            let j = pair/w;
            let k = pair%w;
            let mut up = 0.0f32;
            let mut down = 0.0f32;
            let lo = info[expert] as usize;
            let hi = info[expert+1] as usize;
            for p in lo..hi {
                let s = perm[p] as usize;
                up += a[(s/2)*d+j]*du[s*w+k];
                down += b[s*w+k]*c[s*d+j];
            }
            z[(expert*d+j)*w+k] = up;
            aux[(expert*w+k)*d+j] = down;
        }
    }
    if comptime![phase == 9] {
        if i < n/2*d {
            let mut sum = 0.0f32;
            for rank in 0..2usize {
                let s = 2*(i/d)+rank;
                let owner = ids[s] as usize;
                for j in 0..w { sum += du[s*w+j]*b[(owner*d+i%d)*w+j]; }
            }
            z[i] = sum;
        }
    }
}
```

### Activation and derivatives

- **Checkpoint-compatible mode** uses `bounded=false`. The existing model squares the positive part in FP32 without a cap. Only the up product uses AMP when requested. A strict AMP variant must match the operand and output casts of that product before the FP32 square. Until qualified, dispatch AMP to its existing path.
- **Proposal 10 mode** uses `bounded=true`. For finite U compute `min(max(U,0),16)^2` in FP32. Its range is [0,256]. Use `2U` strictly inside (0,16) and zero at both endpoints. Keep raw FP32 U or a strict-interior bit and enough precision for the derivative. A rounded half value can cross the boundary. Reject nonfinite forward intermediates and gradients before any optimizer or load-state commit. This cap changes model behavior and needs a separate model setting and reference.
- **Four differentiable parents** are X, Up, Down and p. The custom result is `2*sum(p_s*Y_s)` per token. For upstream G, `dY_s=2*p_s*G` and `dp_s=2*dot(G,Y_s)`. Let the existing softmax and gather handle `dlogit_s=p_s*(dp_s-sum(p*dp))` on the two selected raw logits. Do not apply this Jacobian inside the kernel as well.
- **Segmented backward** computes `dDown=H2^T*dY`, `dU=(dY*Down^T)*activation'(U)`, `dUp=X^T*dU` and `dX=sum_rank(dU*Up^T)`. Each phase 8 owner writes one pair of parameter entries, including zero for an empty expert. Heavy segments may use bounded split-K partials followed by an ordered merge. Tie and collision handling never requires floating atomics. Add the router input gradient and shared FFN through the existing graph.

At 4K, `U` and `H2` cost 27 MiB each and Y costs 24 MiB. Regenerate H2 from U or replay the selected products to trade arithmetic for tape size. None of these buffers scales as `A*d*w`. Useful forward projection work is `8*M*d*w` FLOPs when a multiply-add counts as two.

## 3. Engram

**What is serial.** [SkipHashEngram::lookup](../../src/memory.rs) builds two `[M,4]` ID arrays on the host. For one physical table let `R=4*bi` or `4*tri`, `N=4*M` requests and `C=mem/4` channels. The table gradient has shape `[R,C]`. `4M` means four times the token count. At 4K and batch one it is **16,384 IDs per table**. A literal 4,194,304 requests would require M=1,048,576.

`burn-autodiff-0.22.1/src/ops/module.rs` sends the embedding VJP to the inner backend. `burn-backend-0.22.1/src/backend/ops/modules/base.rs::embedding_backward` flattens indices, zeros the destination and calls `float_select_assign` with `IndexingUpdateOp::Add`. `burn-cubecl-0.22.1/src/ops/tensor.rs` routes this to `kernel/index/select_assign.rs`. The kernel sets `working_units=num_elements/shape[dim]` and loops over `value.shape(axis)`. For axis zero that gives **C independent units each traversing N IDs**. Arena has C=8, Flagship C=16 and Mini C=4.

### Stable row plan and LDS reduction

Replace each embedding call with `lookup4(table.val(), id_vec)` before its original reshape. Reuse the current salted IDs including the per-slice offsets. Keep the two physical tables separate, including when their heights differ. Preserve the existing missing-history tokens, V3 bigram/trigram/skip selection, concatenation order and per-sequence `[B,1,1]` dropout mask. Keep detached RMS branches detached. In [Sweep::replay](../../src/remat.rs) the two site gradients meet at the shared feature edge before one recreated lookup. Apply the saved or identically seeded mask exactly once.

The private host builder stably sorts ordinals by row using eight-bit LSD radix passes. This location exploits IDs already resident on the host. It introduces no device readback. With U touched rows, split each run into pieces of at most 128 requests. Let `P=sum_r ceil(count_r/128)`. The I32 plan contains `IDs[N] | ordinals[N] | piece_start[P+1] | row[U] | first_piece[U+1]`. Both end sentinels are required. The forward gather stays in original ordinal order.

| Phase | Jobs | Operation |
|---|---:|---|
| 0 | ceil(NC/128) | Gather from the immutable table using original IDs |
| 3 | ceil(RC/128) | Zero the dense gradient for untouched rows and optimizer compatibility |
| 4 if P=U | ceil(UC/128) | One lane per row/channel, bounded serial sum of at most 128 requests |
| 1 if P>U | P | One 128-unit cube per piece, 512 bytes LDS, fixed tree per channel |
| 2 after 1 | U | Same reduction over piece vectors, one writer per row/channel |

```rust
fn build_plan(ids: Vec<i32>, rows: usize) -> (Vec<i32>, usize, usize) {
    let n = ids.len();
    assert!(n > 0 && n <= 1 << 22 && rows > 0 && rows <= 1 << 22);
    assert!(ids.iter().all(|&id| (id as usize) < rows));
    let mut ord: Vec<i32> = (0..n as i32).collect();
    let mut tmp = vec![0i32; n];
    let bits = usize::BITS - (rows - 1).leading_zeros();
    for shift in (0..bits).step_by(8) {
        let digit = |j: i32| ((ids[j as usize] >> shift) & 255) as usize;
        let mut next = [0usize; 256];
        for &j in &ord { next[digit(j)] += 1; }
        let mut prefix = 0;
        for v in &mut next { let k = *v; *v = prefix; prefix += k; }
        for &j in &ord {
            let k = digit(j);
            tmp[next[k]] = j;
            next[k] += 1;
        }
        std::mem::swap(&mut ord, &mut tmp);
    }
    let (mut start, mut row, mut first) = (Vec::new(), Vec::new(), Vec::new());
    let mut i = 0;
    while i < n {
        let key = ids[ord[i] as usize];
        row.push(key);
        first.push(start.len() as i32);
        let mut j = i + 1;
        while j < n && ids[ord[j] as usize] == key { j += 1; }
        start.extend((i..j).step_by(128).map(|p| p as i32));
        i = j;
    }
    let (p, u) = (start.len(), row.len());
    start.push(n as i32);
    first.push(p as i32);
    let mut plan = ids;
    plan.extend(ord);
    plan.extend(start);
    plan.extend(row);
    plan.extend(first);
    (plan, p, u)
}

fn lookup4(w: BT<2>, ids: Vec<i32>) -> BT<3> {
    let [rows, c] = w.dims();
    let dev = w.device();
    let n = ids.len();
    assert!(n > 0 && n % 4 == 0);
    let reference = |w: BT<2>, ids: Vec<i32>| {
        let index = BT::<2, Int>::from_data(TensorData::new(ids, [n/4, 4]), &dev);
        embedding(w, index)
    };
    let Some(client) = vulkan_client(&w) else { return reference(w, ids) };
    let hw = &client.properties().hardware;
    let limit = client.properties().memory.max_page_size;
    if w.dtype() != DType::F32 || !matches!(c, 4 | 8 | 16)
        || rows == 0 || rows > 1 << 22 || n > 1 << 22
        || hw.max_cube_dim.0 < 128 || hw.max_units_per_cube < 128
        || hw.max_cube_count.0 < 65535 || hw.max_cube_count.1 < 128
        || hw.max_shared_memory_size < 512 || hw.max_bindings < 5
        || (4 * (rows.max(n)*c).max(5*n+2)) as u64 > limit {
        return reference(w, ids);
    }
    let (p, parts, runs) = build_plan(ids, rows);
    let len = p.len();
    let plan = BT::<1, Int>::from_data(TensorData::new(p, [len]), (&dev, DType::I32));
    assert_eq!(plan.dtype(), DType::I32);
    let raw = <Dispatch as Lookup>::read_rows(
        w.into_dispatch(), plan.into_dispatch(), n, parts, runs);
    BT::<2>::from_dispatch(raw).reshape([n/4, 4, c])
}

#[cube(launch_unchecked)]
fn engram(x: &Tensor<f32>, plan: &Tensor<i32>, y: &mut Tensor<f32>,
          n: usize, parts: usize, runs: usize, #[comptime] phase: u32) {
    let job = CUBE_POS_X as usize + CUBE_COUNT_X as usize * CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let c = y.shape(1);
    if comptime![phase == 4] {
        let k = 128*job + lane;
        if k < runs*c {
            let run = k/c;
            let lo = plan[2*n+run] as usize;
            let hi = plan[2*n+run+1] as usize;
            let row = plan[2*n+parts+1+run] as usize;
            let mut acc = 0.0f32;
            for j in lo..hi { acc += x[(plan[n+j] as usize)*c + k%c]; }
            y[row*c+k%c] = acc;
        }
    } else if comptime![phase == 0 || phase == 3] {
        let k = 128 * job + lane;
        if k < y.len() {
            if comptime![phase == 0] {
                let row = plan[k/c] as usize;
                y[k] = x[row*c + k%c];
            } else {
                y[k] = 0.0f32;
            }
        }
    } else {
        let base = 2*n;
        let keys = base + parts + 1;
        let heads = keys + runs;
        let count = if comptime![phase == 1] { parts } else { runs };
        if job < count {
            let off = if comptime![phase == 1] { base } else { heads };
            let lo = plan[off + job] as usize;
            let hi = plan[off + job + 1] as usize;
            let mut j = lo + lane/c;
            let mut acc = 0.0f32;
            while j < hi {
                let src = if comptime![phase == 1] { plan[n+j] as usize } else { j };
                acc += x[src*c + lane%c];
                j += 128/c;
            }
            let mut sums = Shared::new_slice(128usize);
            sums[lane] = acc;
            sync_cube();
            let mut stride = CUBE_DIM_X as usize / 2;
            while stride >= c {
                if lane < stride {
                    let t = sums[lane] + sums[lane + stride];
                    sums[lane] = t;
                }
                sync_cube();
                stride /= 2;
            }
            if lane < c {
                let dst = if comptime![phase == 1] { job } else { plan[keys+job] as usize };
                y[dst*c + lane] = sums[lane];
            }
        }
    }
}
```

**Cost and bandwidth.** Let `p=ceil(bit_length(R-1)/8)`. Host work is `O(p*(N+256)+N)`. The radix loops issue `20*p*N` logical bytes for ordinal and ID reads plus ordinal writes, excluding histograms and run discovery. Use two N-word ordinal lists. Transferring the packed plan costs exactly `4*(2N+P+2U+2)` bytes before alignment. The baseline already transfers `4N` ID bytes. Cache the plan across deterministic replay if its lifetime permits. Measure host preparation and upload separately.

| Single-table backward | FP32 data bytes, including zero fill | Logical I32 reads in these bodies | FP32 additions |
|---|---:|---:|---:|
| Original read/add/write model | `4C*(R+3N)` | `4CN` | `CN` |
| Direct, P=U | `4C*(R+N+U)` | `4C*(N+3U)` | `CN` |
| Split, P>U | `4C*(R+N+2P+U)` | `4*(CN+256*(P+U)+CU)` | `C*(N+P)+(128-C)*(P+U)` |

The split path reads and writes `P*C` FP32 partials, adding `4PC` scratch bytes. Each reduction reads two bounds in each of 128 lanes. The last C lanes of work in the reduction correspond to C result channels, written by lanes 0 through C-1. The table counts lane requests, excluding LDS, cache hits, compiler hoisting and transaction coalescing. For a sustained payload bandwidth `b` bytes/s, `bytes/b` gives an ideal transfer time for a stated traffic model. Actual DRAM traffic requires counters. A runtime speedup cannot be inferred from these formulas.

At Flagship 4K, R=1,048,576 and C=16. The dense clear alone writes 64 MiB per table. All-unique requests give U=P=N=16,384, a 327,688-byte plan and 66 MiB of FP32 traffic. With one hot row per salt, U=4 and P=128, the plan is 131,624 bytes and the FP32 payload is 68,174,080 bytes. Both cases read one MiB of upstream values. The worst-case merge span for a single hot row is `ceil(ceil(N/128)/(128/C))` lane iterations plus a fixed tree. For much longer runs, recursively reduce pieces in groups of 128 until the last merge is bounded. Keep the ordered direct path as a sum-order oracle.

If hashing moves to the device later, use stable device radix partitioning. For each digit, compute a block histogram, scan counts over blocks and digits, then scatter ordinal j to `digit_base[d]+block_prefix[block,d]+local_rank(j,d)`. Flag new keys, scan flags, and produce the same piece and run offsets. Bound the number of descriptors by N, store live counts on device and mask unused jobs. Each key/ordinal ping-pong pass moves at least `16N` bytes before histogram work. The current host plan avoids a second sorting implementation.

## 4. DualCopyDoc and Witness

**Keep the current width.** [DualCopyDoc::forward](../../src/copy.rs) has **two 32-channel heads**. Proposal 10 also considers a future width of 64. Use `sqrt(32)` in this implementation. Keep the learned Q/K RMS, V projection, outer mixture, optional V5, trust, dropout, ConfidenceGuard and analytical chunked CE in Burn. The custom operation has four float parents, Q, K, V and packed transformed controls. Return one `[B,2,T,36]` differentiable result. Reconstruct the existing `CopyDocOutput` in the surrounding graph.

### Pair definitions

- Q, **unshifted** K and V are contiguous `[B,2,T,32]`. Each row of `meta[B,T,5]` stores I32 `[x,prev,prev2,doc_id,y]`. Use the same bit-preserving u32-to-i32 label conversion as the reference. Reuse the FP32 `lut[d]=ln_1p(d)` computed on the host. The score uses `K[j-1]` and the context uses `V[j]`.
- `ctrl[B,2,T,6]` stores `[scale,beta1,beta2,rec,self_bias,credit]`. In Burn compute `scale=exp(clamp(log_scale,ln(0.125),ln(4)))/sqrt(32)`, `rec=2*tanh(ctrl_head[1+h])`, `self0=2*tanh(ctrl_head[3])` and `self1=2*tanh(self_bias_1)`. Expand shared scalars differentiably. Preserve `ctrl_head[0]` for the outer mixture.
- A legal pair satisfies `j<=i`, equal document IDs, non-BOS query, non-BOS/nonmissing source and a nonmissing predecessor. Column zero always lacks a predecessor. The first non-BOS source after BOS may be legal. For a legal pair set `a_qs=[x_i=prev_j and prev_j is neither BOS nor missing]`, `Cij=a_qs*[prev2_j != missing]` and `b_qs=Cij*[prev_i=prev2_j]`. Confirmation does not require the two-token match. Earlier documents contribute nothing.
- Base score `s=scale*dot(Q_i,K_(j-1))+beta1*a_qs+beta2*b_qs+rec_i*lut[i-j]+self_i*[i=j]`. The first pass computes its LSE and legal count. The previous alignment is the **base** probability at the preceding physical pair `(i-1,j-1)` using key `K[j-2]`. Check bounds and that pair's own legality before reading it. Never wrap across sequences. At a reset the previous count can be nonzero but the current query has no legal edges.
- `ratio=Cij*n_(i-1)*p0_(i-1,j-1)`, `u=Cij*min(3,log1p(ratio)-ln(2))`, `z=s+credit*u`. Let `R=sum(ratio)` and `F=sum(Cij)`. Lift is `clamp(log1p(R)-log1p(F),-3,3)`. An empty row has finite sentinel LSE zero, count zero, zero output statistics and no source gradients.

### Pair helpers and joint derivative

```rust
#[cube]
fn legal_src(meta: &Tensor<i32>, base: usize, i: usize, j: usize,
             bos: i32, missing: i32) -> bool {
    let a = 5*(base+i);
    let b = 5*(base+j);
    j > 0 && j <= i && meta[a+3] == meta[b+3] && meta[a] != bos
        && meta[b] != bos && meta[b] != missing && meta[b+1] != missing
}

#[cube]
fn hit(meta: &Tensor<i32>, base: usize, i: usize, j: usize, bos: i32) -> f32 {
    let y = meta[5*(base+i)+4];
    if y != bos && y == meta[5*(base+j)] { 1.0f32 } else { 0.0f32 }
}

#[cube]
fn score0(q: &Tensor<f32>, k: &Tensor<f32>, meta: &Tensor<i32>,
          ctrl: &Tensor<f32>, lut: &Tensor<f32>, base: usize, head: usize,
          i: usize, j: usize, bos: i32, missing: i32) -> (f32,f32,f32,f32,f32) {
    let l = UNIT_POS_PLANE as usize;
    let a = 5*(base+i);
    let b = 5*(base+j);
    let prev = meta[b+1];
    let same = meta[a] == prev && prev != bos && prev != missing;
    let confirm = same && meta[b+2] != missing;
    let f = if same { 1.0f32 } else { 0.0f32 };
    let g = if confirm && meta[a+1] == meta[b+2] { 1.0f32 } else { 0.0f32 };
    let h = if confirm { 1.0f32 } else { 0.0f32 };
    let dot = plane_sum(q[(head+i)*32+l]*k[(head+j-1)*32+l]);
    let u = (head+i)*6;
    let mut s = dot*ctrl[u]+f*ctrl[u+1]+g*ctrl[u+2]+ctrl[u+3]*lut[i-j];
    if i == j { s += ctrl[u+4]; }
    (s,dot,f,g,h)
}

#[cube]
fn lifted(q: &Tensor<f32>, k: &Tensor<f32>, meta: &Tensor<i32>,
          ctrl: &Tensor<f32>, lut: &Tensor<f32>, base0: &Tensor<f32>,
          base: usize, head: usize, i: usize, j: usize, bos: i32, missing: i32)
          -> (f32,f32,f32,f32,f32,f32,f32) {
    let (s,dot,f,g,h) = score0(q,k,meta,ctrl,lut,base,head,i,j,bos,missing);
    let r = head+i;
    let mut ratio = 0.0f32;
    if h > 0.0f32 && i > 0 && j > 0 {
        if legal_src(meta,base,i-1,j-1,bos,missing) {
            let (old,_,_,_,_) = score0(q,k,meta,ctrl,lut,base,head,i-1,j-1,bos,missing);
            ratio = (old-base0[2*(r-1)]).exp()*base0[2*(r-1)+1];
        }
    }
    let raw = ratio.log1p()-0.6931471805599453f32;
    let u = h * (if raw > 3.0f32 { 3.0f32 } else { raw });
    (s+ctrl[r*6+5]*u,ratio,u,h,dot,f,g)
}

#[cube]
fn edge_vjp(q: &Tensor<f32>, k: &Tensor<f32>, v: &Tensor<f32>,
            meta: &Tensor<i32>, ctrl: &Tensor<f32>, lut: &Tensor<f32>,
            base0: &Tensor<f32>, stats: &Tensor<f32>, dy: &Tensor<f32>,
            ties: &Tensor<f32>, base: usize, head: usize, i: usize, j: usize,
            bos: i32, missing: i32) -> (f32,f32,f32,f32,f32,f32,f32,f32) {
    let (z,ratio,u,h,dot,f,g) = lifted(q,k,meta,ctrl,lut,base0,base,head,i,j,bos,missing);
    let l = UNIT_POS_PLANE as usize;
    let r = head+i;
    let top = stats[4*r];
    let den = stats[4*r+1];
    let sum = stats[4*r+2];
    let hits = stats[4*r+3];
    let p = (z-top).exp()/den;
    let pmax = 1.0f32/den;
    let a = plane_sum(dy[36*r+l]*v[32*(head+j)+l])
        + dy[36*r+32]*hit(meta,base,i,j,bos);
    let mut dz = p*(a-ties[3*r+2]);
    if z == top && top >= -10000.0f32 && top <= 10000.0f32 {
        dz += dy[36*r+33]/ties[3*r];
    }
    if pmax >= 1.0e-6f32 {
        let winner = if p == pmax { 1.0f32/ties[3*r+1] } else { 0.0f32 };
        dz += dy[36*r+34]*(winner-p);
    }
    let mut dr = 0.0f32;
    if h > 0.0f32 {
        if ratio.log1p()-0.6931471805599453f32 <= 3.0f32 {
            dr += dz*ctrl[6*r+5]/(1.0f32+ratio);
        }
        let lift = sum.log1p()-hits.log1p();
        if lift >= -3.0f32 && lift <= 3.0f32 {
            dr += dy[36*r+35]/(1.0f32+sum);
        }
    }
    (dz,dr,p,ratio,u,dot,f,g)
}
```

For each legal edge the direct score derivative is

```text
A_j   = dot(dctx,V_j) + dmass*hit_j
D1    = dot(dctx,ctx) + dmass*mass
dz_j  = p_j*(A_j-D1) + dpeak*I_score_j + dsharp*(I_prob_j-p_j)
dr_j  = Cij*(dz_j*credit*I_local/(1+ratio_j) + dlift*I_lift/(1+R))
dcredit = sum_j dz_j*u_j
```

`I_score` and `I_prob` each divide one unit equally over their **own legal ties**. Recompute the rounded probability before comparing. The sharpness derivative follows from `log(max(p))`. Keep the derivatives of the peak clamp, probability floor, local upper clip and lift clip active at equality. `burn-backend-0.22.1/src/backend/ops/tensor.rs::float_clamp_min/max` uses strict lower/greater masks and `burn-autodiff-0.22.1/src/ops/tensor.rs::float_mask_fill` zeros just those masked gradients. The bounded expert activation deliberately defines its own endpoint convention.

The edge leading to the next physical row adds a second softmax derivative. Define `g0_ij=n_i*dr_(i+1,j+1)` for a legal successor and zero otherwise. Then

```text
D0_i  = sum_j p0_ij*g0_ij = sum_k ratio_(i+1,k)*dr_(i+1,k)
ds_ij = dz_ij + p0_ij*(g0_ij-D0_i)
```

Store `D0_i` in the **successor's** correction record. The final row has zero correction. Even when one edge lacks a successor, the row-wide subtraction is still required. With credit zero the lift component can still train the previous alignment. Preserve the original value gradients `dV_j=sum_i p_ij*dctx_i`. Only `ds` feeds Q, K and the five base-score controls.

**Independent algebra check.** A double-precision scalar model with tokens `[BOS,1,2,1,2,1,2,3]` and distinct synthetic scores tested all 28 legal score derivatives plus credit at `credit=0` and `0.6`. The objective combined a weighted probability sum, peak, sharpness and lift. Centered differences with step `1e-5` gave maximum absolute discrepancies below `1.2e-11` over these 58 comparisons. This checks the successor and lift equations away from ties and clips. Device arithmetic and autograd registration still require the release tests.

### Streaming schedule

Use `CubeDim::new_1d(32)` and `CubeCount::Static(T,2,B)` for every phase. A whole plane owns one row or source, one channel per lane. All score reductions are plane-uniform. The reference bodies stream from global memory and use zero explicit LDS. A four-plane optimization can stage 32 sources plus two halo records. Even a record with two 32-channel FP32 vectors and 32 metadata words costs only `34*(64+32)*4 = 13,056` bytes per panel. Preserve uniform barriers when staging, including empty and tail rows.

| Phase | Inputs in addition to the projections, controls and metadata | Outputs per head/row |
|---|---|---|
| 0, base | No earlier statistics | `out=base0[L0,n]` |
| 1, final | base0 | `out=heads[ctx(32),mass,peak,sharp,lift]` and `aux=stats[top,den,R,F]` |
| 2, ties | base0, stats, heads, dy | `out=ties[score_count,prob_count,D1]` |
| 3, backward to predecessor | base0, stats, dy, ties | `out=corr[previous_D0,dcredit]` |
| 4, query owner | base0, stats, dy, ties, corr | `out=dQ` and `aux=dctrl` |
| 5, source owner | same as phase 4 | `out=dK` at j-1 and `aux=dV` at j. Owner zero initializes the unused final key gradient |

Here `dy` is the gradient of all 36 outputs. The base LSE follows the existing `exp(s-L0)` formula. Use shifted exponentials divided by the saved denominator for the final probabilities. Phase 1 accumulates the target column in registers. All occurrences of the target contribute to one scalar, equivalent to scattering into a vocabulary distribution and selecting the target. No vocabulary or pair histogram is needed. A BOS target cannot match. A disabled or ignored CE row can still participate in the predecessor derivative of a later row.

```rust
#[cube(launch_unchecked)]
fn copy_doc(q: &Tensor<f32>, k: &Tensor<f32>, v: &Tensor<f32>,
            meta: &Tensor<i32>, ctrl: &Tensor<f32>, lut: &Tensor<f32>,
            base0: &Tensor<f32>, stats: &Tensor<f32>, heads: &Tensor<f32>,
            dy: &Tensor<f32>, ties: &Tensor<f32>, corr: &Tensor<f32>,
            out: &mut Tensor<f32>, aux: &mut Tensor<f32>,
            bos: i32, missing: i32, #[comptime] phase: u32) {
    let t = q.shape(2);
    let pos = CUBE_POS_X as usize;
    let base = CUBE_POS_Z as usize*t;
    let head = 2*base+CUBE_POS_Y as usize*t;
    let r = head+pos;
    let l = UNIT_POS_PLANE as usize;
    if comptime![phase <= 1] {
        let mut top = 0.0f32;
        let mut den = 0.0f32;
        let mut vec = 0.0f32;
        let mut mass = 0.0f32;
        let mut sum = 0.0f32;
        let mut hits = 0.0f32;
        let mut count = 0.0f32;
        for j in 0..pos+1 {
            if legal_src(meta,base,pos,j,bos,missing) {
                let score = if comptime![phase == 0] {
                    let (s,_,_,_,_) = score0(q,k,meta,ctrl,lut,base,head,pos,j,bos,missing);
                    s
                } else {
                    let (z,ratio,_,h,_,_,_) =
                        lifted(q,k,meta,ctrl,lut,base0,base,head,pos,j,bos,missing);
                    sum += ratio;
                    hits += h;
                    z
                };
                let m = if count == 0.0f32 || score > top { score } else { top };
                let alpha = if count == 0.0f32 { 0.0f32 } else { (top-m).exp() };
                let w = (score-m).exp();
                den = alpha*den + w;
                if comptime![phase == 1] {
                    vec = alpha*vec + w*v[(head+j)*32+l];
                    mass = alpha*mass + w*hit(meta,base,pos,j,bos);
                }
                top = m;
                count += 1.0f32;
            }
        }
        let live = count > 0.0f32;
        let safe = if live { den } else { 1.0f32 };
        if comptime![phase == 0] {
            if l == 0 {
                out[2*r] = top+safe.ln();
                out[2*r+1] = count;
            }
        } else {
            out[36*r+l] = vec/safe;
            if l == 0 {
                let peak = clip(top,10000.0f32);
                let prob = 1.0f32/safe;
                let sharp = (if prob < 1.0e-6f32 { 1.0e-6f32 } else { prob }).ln();
                out[36*r+32] = mass/safe;
                out[36*r+33] = peak;
                out[36*r+34] = sharp;
                out[36*r+35] = clip(sum.log1p()-hits.log1p(),3.0f32);
                aux[4*r] = top;
                aux[4*r+1] = safe;
                aux[4*r+2] = sum;
                aux[4*r+3] = hits;
            }
        }
    }
    if comptime![phase == 2] {
        let top = stats[4*r];
        let den = stats[4*r+1];
        let mut nz = 0.0f32;
        let mut np = 0.0f32;
        for j in 0..pos+1 {
            if legal_src(meta,base,pos,j,bos,missing) {
                let (z,_,_,_,_,_,_) = lifted(q,k,meta,ctrl,lut,base0,base,head,pos,j,bos,missing);
                if z == top { nz += 1.0f32; }
                if (z-top).exp()/den == 1.0f32/den { np += 1.0f32; }
            }
        }
        let d = plane_sum(dy[36*r+l]*heads[36*r+l])+dy[36*r+32]*heads[36*r+32];
        if l == 0 {
            out[3*r] = nz;
            out[3*r+1] = np;
            out[3*r+2] = d;
        }
    }
    if comptime![phase == 3] {
        let mut prev_dot = 0.0f32;
        let mut dc = 0.0f32;
        for j in 0..pos+1 {
            if legal_src(meta,base,pos,j,bos,missing) {
                let (dz,dr,_,ratio,u,_,_,_) = edge_vjp(q,k,v,meta,ctrl,lut,
                    base0,stats,dy,ties,base,head,pos,j,bos,missing);
                prev_dot += ratio*dr;
                dc += dz*u;
            }
        }
        if l == 0 {
            out[2*r] = prev_dot;
            out[2*r+1] = dc;
        }
    }
    if comptime![phase == 4 || phase == 5] {
        let mut grad = 0.0f32;
        let mut dv = 0.0f32;
        let mut scale = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut rec = 0.0f32;
        let mut bias = 0.0f32;
        let mut p = 0usize;
        let mut stop = pos+1;
        if comptime![phase == 5] { p = pos; stop = t; }
        while p < stop {
            let i = if comptime![phase == 4] { pos } else { p };
            let j = if comptime![phase == 4] { p } else { pos };
            if legal_src(meta,base,i,j,bos,missing) {
                let row = head+i;
                let (dz,_,prob,_,_,dot,f,g) = edge_vjp(q,k,v,meta,ctrl,lut,
                    base0,stats,dy,ties,base,head,i,j,bos,missing);
                let mut ds = dz;
                if i+1 < t {
                    let mut g0 = 0.0f32;
                    if legal_src(meta,base,i+1,j+1,bos,missing) {
                        let (_,dr,_,_,_,_,_,_) = edge_vjp(q,k,v,meta,ctrl,lut,
                            base0,stats,dy,ties,base,head,i+1,j+1,bos,missing);
                        g0 = base0[2*row+1]*dr;
                    }
                    let (s,_,_,_,_) = score0(q,k,meta,ctrl,lut,base,head,i,j,bos,missing);
                    let p0 = (s-base0[2*row]).exp();
                    ds += p0*(g0-corr[2*(row+1)]);
                }
                if comptime![phase == 4] {
                    grad += ds*ctrl[6*row]*k[32*(head+j-1)+l];
                    scale += ds*dot;
                    b1 += ds*f;
                    b2 += ds*g;
                    rec += ds*lut[i-j];
                    if i == j { bias += ds; }
                } else {
                    grad += ds*ctrl[6*row]*q[32*row+l];
                    dv += prob*dy[36*row+l];
                }
            }
            p += 1;
        }
        if comptime![phase == 4] {
            out[32*r+l] = grad;
            if l == 0 {
                aux[6*r] = scale;
                aux[6*r+1] = b1;
                aux[6*r+2] = b2;
                aux[6*r+3] = rec;
                aux[6*r+4] = bias;
                aux[6*r+5] = corr[2*r+1];
            }
        } else {
            let dst = if pos == 0 { head+t-1 } else { r-1 };
            out[32*dst+l] = grad;
            aux[32*r+l] = dv;
        }
    }
}

#[cube]
fn clip(x: f32, bound: f32) -> f32 {
    let y = if x < -bound { -bound } else { x };
    if y > bound { bound } else { y }
}
```

**Outer graph.** Let `pi=sigmoid(mix_base+u_cmp dot (stats0-stats1)+V5_mix)` where these three comparison statistics are peak, sharp and lift. Combine mass and peak with `pi` and `1-pi`. Feed both unweighted contexts and the mixed peak alongside h to the gate. Retain the two weighted trust/lift terms, both sharpness terms, V5 verification and agreement. Set `enabled=present*keep` using the original pointer RNG draw. Use the existing host `present` or the saved legal count. A nonempty row with zero target mass still pays the base-branch gate penalty. Pass through the FP32 `copy_ce_loss_and_grads_chunked` proxy, including the detached confidence factor, positive mass floor, tied output embedding, validity denominator, anchor and z-loss. Apply loss scaling once.

**4K memory gate.** With `Q=B*T*T` the planner charges `8Q + 4Q*(6+2*7) + 8T*T` bytes. At B=1, T=4096 this is 24 plane equivalents, **1.50 GiB**. A conservative simultaneous allocation of the explicit pointer buffers above gives the following bound.

| Buffer set | 32-bit words |
|---|---:|
| Q, K, V and their three gradients | `2M*192` |
| Transformed controls and their gradients | `2M*12` |
| Packed heads and dy | `2M*72` |
| base0, stats, ties and corr | `2M*(2+4+3+2)` |
| Five ID fields and recency LUT | `5M+T` |
| **Total** | **`2M*287+5M+T`** |

This is **9,502,720 bytes = 9.0625 MiB** at batch one, below the **32 MiB** target for the pointer kernel boundary. This excludes the surrounding projections, hidden states, AD graph, CE, scratch for layout conversions, allocator overhead and any surviving dense layout bias. Check peak allocation separately. The bound scales linearly with B and T. Worst-case pair work is still quadratic.

### Typed launch shims

These wrappers spell out the generated signatures for the remaining three entry points. Form each argument array in binding order with `tensor.clone().into_tensor_arg()` after the host checks above. The array length covers tensor arguments only. Keep the original result handles alive and forward their clones to the next phase. The `grid` helper checks dimensions. It relies on its caller for arithmetic bounds, binding budgets, metadata validation and device compatibility.

```rust
// Safety for all three shims: the caller enforces the layout, capacity,
// device, index, aliasing and initialization contracts of the phase tables.
fn grid(client: &Client, x: usize, y: usize, z: usize, units: u32) -> CubeCount {
    let hw = &client.properties().hardware;
    let (mx,my,mz) = hw.max_cube_count;
    assert!(x > 0 && y > 0 && z > 0);
    assert!(x <= mx as usize && y <= my as usize && z <= mz as usize);
    assert!(units <= hw.max_units_per_cube && units <= hw.max_cube_dim.0);
    CubeCount::Static(x as u32, y as u32, z as u32)
}

unsafe fn launch_flash(client: &Client, args: [TensorArg; 13], phase: u32,
                       batch: usize, t: usize, h: usize, kv: usize) {
    assert!(phase <= 2 && kv > 0 && h % kv == 0 && wave32(client));
    assert!(client.properties().hardware.max_shared_memory_size >= 16384);
    let count = grid(client, t.div_ceil(4), if phase == 2 { kv } else { h }, batch, 128);
    let [a,b,ga,gb,v,doc,cs,saved,dy,delta,out,dg,side] = args;
    unsafe {
        flash::launch_unchecked(client, count, CubeDim::new_1d(128),
            a,b,ga,gb,v,doc,cs,saved,dy,delta,out,dg,side,phase);
    }
}

unsafe fn launch_grouped(client: &Client, args: [TensorArg; 10], phase: u32,
                         dims: [usize; 4], bounded: bool) {
    let [n,e,d,w] = dims;
    assert!(n > 0 && n % 2 == 0 && e >= 2 && e <= 128 && d > 0 && w > 0);
    let tiles = n.div_ceil(16)+e-1;
    let linear = |k: usize| {
        let jobs = k.div_ceil(128);
        let x = jobs.min(65535);
        (x, jobs.div_ceil(x))
    };
    let (x,y) = match phase {
        0 => linear(n.div_ceil(128)*e),
        1 => (1,1),
        2 => linear(n),
        3 => (tiles,w.div_ceil(128)),
        4 => (tiles,d.div_ceil(128)),
        5 | 9 => linear(n/2*d),
        6 => (n,1),
        7 => linear(n*w),
        8 => ((d*w).div_ceil(128),e),
        _ => unreachable!(),
    };
    let count = grid(client,x,y,1,128);
    let [ids,info,perm,a,b,c,du,index,z,aux] = args;
    unsafe {
        grouped::launch_unchecked(client, count, CubeDim::new_1d(128),
            ids,info,perm,a,b,c,du,index,z,aux,n,e,d,w,phase,bounded);
    }
}

unsafe fn launch_copy(client: &Client, args: [TensorArg; 14], phase: u32,
                      batch: usize, t: usize, bos: i32, missing: i32) {
    assert!(phase <= 5 && wave32(client));
    let count = grid(client,t,2,batch,32);
    let [q,k,v,meta,ctrl,lut,base0,stats,heads,dy,ties,corr,out,aux] = args;
    unsafe {
        copy_doc::launch_unchecked(client, count, CubeDim::new_1d(32),
            q,k,v,meta,ctrl,lut,base0,stats,heads,dy,ties,corr,out,aux,
            bos,missing,phase);
    }
}
```

## 5. Implementation and parity gates

### Opt-in build

This is a proposed merge into [the manifest](../../Cargo.toml). Keep its existing package, Burn features and profiles. The explicit extension feature avoids depending on incidental feature unification. Direct dependencies make `cubecl` available to the generated code and expose the raw Burn allocator. `half` supplies the optional fragment helper.

```toml
[features]
default = []
cubecl-kernels = ["burn/extension", "dep:burn-cubecl", "dep:cubecl", "dep:half"]

[dependencies]
burn = { version = "=0.22.1", features = ["flex", "vulkan", "fusion", "autotune", "autodiff", "persistence"] }
burn-cubecl = { version = "=0.22.1", optional = true, default-features = false, features = ["std", "fusion", "vulkan"] }
cubecl = { version = "=0.11.4", optional = true, default-features = false, features = ["std", "stdlib", "vulkan"] }
half = { version = "=2.7.1", optional = true }
```

1. Gate the entire private module and every call into it with `#[cfg(feature = "cubecl-kernels")]`. A runtime `cfg!` alone still type-checks references to optional dependencies. Preserve the existing high-level branch whenever the feature is absent. Leave [device selection](../../src/main.rs) unchanged.
2. With the feature present, test the unwrapped device and shape, precision and resource contracts **before** dispatching the original tensor. Flex and Flex Autodiff must stay on the identical old path without initializing WGPU. For unsupported Vulkan shapes retain the tensor oracle if it fits. Fail the memory preflight for an oversized fallback. The kernel feature alone must never change activation semantics.
3. Build the public boundary with one Autodiff step per differentiable result. Keep internal buffers private to an inner operation or expose them through fixed Fusion metadata. For MoE return the routed activation and keep counts outside the custom step. For CopyDoc pack all 36 values before the differentiable slices. The outer graph reduces broadcast controls and accumulates the separate V5 query gradient. Carry matched Autodiff contexts for all inputs, including integer metadata.
4. Preserve `Sweep::checkpoints` and `Sweep::replay`. Inner checkpoints must be rewrapped with the model's checkpoint strategy on replay. Reproduce the Engram, E2 and pointer RNG sequence. Never resample a mask, advance load balancing or mutate optimizer state inside a VJP. Keep route IDs fixed within each forward/backward pair. Test both full autograd and layer replay.

### RX 7900 XTX implementation order

| Priority | Deliverable | Acceptance evidence |
|---|---|---|
| 0 | Build the feature-off/feature-on Flex matrix and the Dispatch bridge. Qualify WGPU storage, subgroup and matrix capabilities. | Identical CPU outputs, gradients, RNG sequence and parameter census. Record the actual compiler path and rejected variants. |
| 1 | Engram as the first end-to-end operation. | No generic table select-add in the optimized backward trace. Separate host sort, plan upload, dense clear and segmented timings. |
| 2 | FP32 Flash attention with both VJPs and optional dense bias. | Validate multi-BOS isolation and all five gradients. Remove the retained maps from the measured tape. Count the bias until the pointer migrates. |
| 3 | DualCopyDoc and Witness, then eliminate the last dense bias consumer. | Cross-row derivatives, tie handling and analytical CE match. Peak explicit pointer storage below 32 MiB at B=1, T=4096. |
| 4 | Grouped expert products and deterministic parameter gradients. | Exactly `2M` unique routes, no selected bank allocations and correct empty experts. Qualify the bounded activation separately. |
| 5 | Tune panel sizes, vector loads, recomputation and then F16 CMMA where supported. | Lower synchronized update time at the same numerical gate and useful token count. Inspect spills, allocations, occupancy and dispatch count. |

For a run limited by selected-bank memory, move priority 4 ahead of 3 after the isolated allocation trace. The code above establishes the arithmetic and ownership baseline. No performance claim follows from a narrower working set.

### Release checklist

- [ ] **Build and dispatch.** Check the pinned graph with the feature off and on. Exercise untracked inference, tracked leaves, a frozen parent, a repeated parent, Fusion and both checkpoint strategies. Ensure disabled variants route to the reference without probing the GPU on Flex. Exercise checked launches on adversarial indices and tails before enabling unchecked production calls.
- [ ] **Numerical rule.** Use the same frozen inputs, masks, routes, upstream cotangents and precision-specific oracle. Check all outputs, saved statistics, scalar loss, input gradients and parameter gradients individually, after undoing loss scaling. Require finite values and maximum absolute error **< 1e-5 for FP32** and **< 2e-3 for F16**. Log max relative error and worst coordinate as diagnostics. Any failure blocks that variant. IDs, masks, tie counts, counts of valid routes and all structurally zero entries must agree exactly. Compare bounded mode with a bounded oracle. Use independent central differences away from ties and clip boundaries.
- [ ] **Attention.** Extend `causal_blocks_match_full_gqa_and_gradients_across_documents` and `gqa_broadcast_preserves_head_order_and_sums_gradients`. Test T=1, 3, 4, 31, 32, 33, 255, 256, 257, 1024, 1025 and 4096. Include adjacent BOS, a mid-document window start, unequal batch layouts, GQA ratios 1/2/3 and a live value-anchor adjoint. Perturb an earlier document and verify exact isolation of later outputs and gradients.
- [ ] **MoE.** Reuse `skewed_routes_keep_stable_unique_slots_at_training_sizes`, `packed_routes_match_dense_outputs_counts_and_gradients` and `repeated_tiles_accumulate_up_gradients_in_fp32`. Exercise all ties, all tokens selecting one pair, ignored labels, 15/16/17-row segments, a crossing of the 128-ordinal boundary, unused descriptors and 288/864 tails. Test raw U just below, at and above 0 and 16, and U=256 in FP32.
- [ ] **Engram.** Exercise distinct IDs, repeated rows, disjoint salts, unequal table heights, the last legal ID, 127/128/129 repeats and multiple hot pieces. Verify both table gradients, zero untouched rows and `v3_scale_is_constant_but_both_table_lookups_accumulate_gradients`. Confirm identical dropout and two-site accumulation.
- [ ] **Copy.** Extend `peak_splits_only_legal_ties_and_empty_rows_have_zero_gradient`, `copy_sources_reset_at_consecutive_bos_and_window_start`, `witness_lift_backpropagates_through_previous_alignment` and the analytical CE tests. Include ties after probability rounding, missing history, repeated target hits, zero credit with nonzero lift gradient, a disabled predecessor, final-row correction zero, all ignored targets, V5 and Arena's input-only BOS.
- [ ] **Whole update.** Reuse `mini_full_scaled`, `mini_full_vstack`, `mini_dropout` and `analytical_ce_hook` with feature routing counters so a fallback cannot silently pass as kernel coverage. Add a D=64 miniature fixture for the attention specialization. Compare the tied embedding, gradient norms, load-state update and one optimizer step. Inspect allocation lifetimes before reducing planner reserves.
- [ ] **Measurement discipline.** Profile one short isolated case first, separate compilation from warm execution and count synchronization and host preparation. Check local GPU availability before any future device run. Use one GPU process and one authorized run at a time. Stop for review between runs. Keep CPU validation independent of GPU measurements.
