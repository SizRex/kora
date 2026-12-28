//! Fused zero-atomic CubeCL 0.11.4 GPU kernels for Kora MoE token dispatch (`1 <= top_k <= 8`)
//! and output combination:
//! 1. `moe_gather_cast_cube`: Fused token gather + dtype cast (`[M, D] F32 -> [tiles, width, D]`
//!    in `F32` / `F16` / `BF16`) directly from raw `[M, D]` rows without dummy padding rows,
//!    with a coalesced zero-atomic FP32 backward pass driven by the bijective `inverse [top_k * M]`
//!    route map (never reads padding slots in `dy`).
//! 2. `moe_combine_cube`: Fused generic top-k inverse gather, probability weighting, reduction, and
//!    FP32 scaling of F16, BF16 or F32 tiles (`([total_slots, D], [top_k * M], [M, top_k], scale) -> [M, D] F32`) with a
//!    zero-atomic race-free backward pass for both `d_packed_vals` (zero fill + injective
//!    scatter) and `d_probs` (512 B LDS 128-lane coalesced dot-product reduction per route).
//!
//! All operations dispatch automatically on CubeCL GPU backends (Vulkan / WGPU / CUDA / ROCm)
//! across both plain and `Autodiff` devices through Burn's `#[backend_extension(Cube, Fusion,
//! Autodiff)]` boundary, keep workgroup shared memory at most 512 B, and use zero floating-point
//! atomics.

use burn::backend::autodiff::{
    Autodiff, NodeId,
    checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn::backend::fusion::custom::TensorSpec;
use burn::backend::ops::FloatTensorOps;
use burn::backend::wgpu::{CubeBackend, CubeTensor, into_contiguous};
use burn::backend::{
    Backend, Dispatch, DispatchDevice, TensorMetadata, backend_extension,
    tensor::{FloatTensor, IntTensor},
};
use burn::cubecl;
use burn::cubecl::ir::FloatKind;
use burn::cubecl::prelude::*;
use burn::tensor::{DType, Device, FloatDType, Int, Shape, Tensor as BT, TensorData};

const THREADS: u32 = 256;
const COMBINE_PROBS_THREADS: u32 = 128;

#[inline]
fn is_cube_device(device: &Device) -> bool {
    matches!(
        device.clone().without_autodiff().as_dispatch(),
        DispatchDevice::Cube(_)
    )
}

#[inline]
fn grid_1d(jobs: usize) -> CubeCount {
    let jobs = jobs.max(1);
    let gx = jobs.min(65_535);
    let gy = jobs.div_ceil(gx);
    CubeCount::Static(gx as u32, gy as u32, 1)
}

#[inline]
fn alloc_f32(proto: &CubeTensor, shape: Shape) -> CubeTensor {
    CubeBackend::float_empty(shape, &proto.device, FloatDType::F32)
}

#[inline]
fn alloc_float(proto: &CubeTensor, shape: Shape, dtype: FloatDType) -> CubeTensor {
    CubeBackend::float_empty(shape, &proto.device, dtype)
}

#[inline]
fn float_elem_type(dtype: DType) -> ElemType {
    match dtype {
        DType::F32 | DType::Flex32 => ElemType::Float(FloatKind::F32),
        DType::F16 => ElemType::Float(FloatKind::F16),
        DType::BF16 => ElemType::Float(FloatKind::BF16),
        DType::F64 => ElemType::Float(FloatKind::F64),
        other => panic!("MoE dispatch: unsupported float dtype {other:?}"),
    }
}

// ============================================================================
// 1. Fused Token Gather + Cast (`moe_gather_cast_cube`)
// ============================================================================

/// Forward token gather + dtype cast:
/// `out[slot, c] = cast<F>(rows[packed[slot], c])` if `0 <= packed[slot] < M`, else `cast<F>(0.0)`.
///
/// 100% coalesced along `D`, zero shared memory, and uses only buffer access + conversion on `F`
/// so `F32`, `F16`, and `BF16` all compile cleanly to Vulkan SPIR-V.
#[cube(launch_unchecked)]
fn moe_gather_cast_fwd_kernel<F: Float>(
    rows: &Tensor<f32>,
    packed: &Tensor<i32>,
    out: &mut Tensor<F>,
    m: usize,
    total_slots: usize,
    d: usize,
    #[define(F)] _out_dtype: ElemType,
) {
    let total = total_slots * d;
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < total {
        let slot = idx / d;
        let c = idx - slot * d;
        let tok_i = packed[slot];
        let m_i = m as i32;
        if tok_i >= 0i32 && tok_i < m_i {
            let tok = tok_i as usize;
            out[idx] = F::cast_from(rows[tok * d + c]);
        } else {
            out[idx] = F::cast_from(0.0f32);
        }
    }
}

/// Zero-atomic FP32 backward for `moe_gather_cast_cube` exploiting the exact top-k route
/// bijection `inverse [top_k * M]`:
/// `d_rows[m, c] = sum_{r=0..top_k} f32(dy[inverse[top_k * m + r], c])`.
///
/// Padding slots in `dy` are never read, guaranteeing total isolation even if upstream padding
/// slots hold `NaN` or `Inf`, and accumulation occurs strictly in FP32 to prevent half overflow.
#[cube(launch_unchecked)]
fn moe_gather_cast_bwd_kernel<F: Float>(
    dy: &Tensor<F>,
    inverse: &Tensor<i32>,
    d_rows: &mut Tensor<f32>,
    m: usize,
    d: usize,
    top_k: usize,
    #[define(F)] _dy_dtype: ElemType,
) {
    let total = m * d;
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < total {
        let m_idx = idx / d;
        let c = idx - m_idx * d;
        let p_off = top_k * m_idx;
        let mut acc = f32::new(0.0f32);
        let mut r = 0usize;
        while r < top_k {
            let slot = inverse[p_off + r] as usize;
            acc += f32::cast_from(dy[slot * d + c]);
            r += 1usize;
        }
        d_rows[idx] = acc;
    }
}

fn moe_gather_cast_fwd_meta(
    rows: &TensorSpec,
    packed: &TensorSpec,
    _inverse: &TensorSpec,
    out_dtype: &FloatDType,
) -> TensorSpec {
    TensorSpec::new(
        Shape::new([packed.shape[0], packed.shape[1], rows.shape[1]]),
        DType::from(*out_dtype),
    )
}

fn moe_gather_cast_bwd_meta(dy: &TensorSpec, _inverse: &TensorSpec, m: &usize) -> TensorSpec {
    TensorSpec::new(Shape::new([*m, dy.shape[2]]), DType::F32)
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraMoeGatherExt: Backend {
    #[fusion(meta = moe_gather_cast_fwd_meta)]
    fn moe_gather_cast_fwd(
        rows: FloatTensor<Self>,
        packed: IntTensor<Self>,
        inverse: IntTensor<Self>,
        out_dtype: FloatDType,
    ) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraMoeGatherBwdExt: Backend {
    #[fusion(meta = moe_gather_cast_bwd_meta)]
    fn moe_gather_cast_bwd(
        dy: FloatTensor<Self>,
        inverse: IntTensor<Self>,
        m: usize,
    ) -> FloatTensor<Self>;
}

#[derive(Debug)]
struct MoeGatherCastGrad;

impl<B: KoraMoeGatherBwdExt> Backward<B, 1> for MoeGatherCastGrad {
    type State = (IntTensor<B>, usize);

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let dy = grads.consume::<B>(&ops.node);
        let (inverse, m) = ops.state;
        let [p_rows] = ops.parents;
        if let Some(node) = p_rows {
            let d_rows = B::moe_gather_cast_bwd(dy, inverse, m);
            grads.register::<B>(node.id, d_rows);
        }
    }
}

impl<B: KoraMoeGatherExt + KoraMoeGatherBwdExt, C: CheckpointStrategy> KoraMoeGatherExt
    for Autodiff<B, C>
{
    fn moe_gather_cast_fwd(
        rows: FloatTensor<Self>,
        packed: IntTensor<Self>,
        inverse: IntTensor<Self>,
        out_dtype: FloatDType,
    ) -> FloatTensor<Self> {
        let m = rows.shape()[0];
        let prep =
            <MoeGatherCastGrad as Backward<B, 1>>::prepare::<C>(MoeGatherCastGrad, [rows.node()])
                .compute_bound()
                .stateful();
        match prep {
            OpsKind::Tracked(op) => {
                let out = B::moe_gather_cast_fwd(
                    rows.into_primitive(),
                    packed,
                    inverse.clone(),
                    out_dtype,
                );
                op.finish((inverse, m), out)
            }
            OpsKind::UnTracked(op) => op.finish(B::moe_gather_cast_fwd(
                rows.into_primitive(),
                packed,
                inverse,
                out_dtype,
            )),
        }
    }
}

impl KoraMoeGatherExt for CubeBackend {
    fn moe_gather_cast_fwd(
        rows: CubeTensor,
        packed: CubeTensor,
        inverse: CubeTensor,
        out_dtype: FloatDType,
    ) -> CubeTensor {
        let rows = into_contiguous(rows);
        let packed = into_contiguous(packed);
        let [m, d] = rows.meta.shape.dims::<2>();
        let [tiles, width] = packed.meta.shape.dims::<2>();
        let [inv_len] = inverse.meta.shape.dims::<1>();
        let total_slots = tiles * width;
        assert!(
            m <= i32::MAX as usize,
            "moe_gather_cast_cube: token count M={m} exceeds i32::MAX"
        );
        if m == 0 {
            assert_eq!(
                inv_len, 0,
                "moe_gather_cast_cube: inverse must be empty when M=0"
            );
        } else {
            assert!(
                inv_len.is_multiple_of(m),
                "moe_gather_cast_cube: inverse len {inv_len} must be a multiple of M={m}"
            );
            let top_k = inv_len / m;
            assert!(
                (1..=crate::kernels_moe::MAX_MOE_TOP_K).contains(&top_k),
                "moe_gather_cast_cube: inferred top_k={top_k} outside 1..={}",
                crate::kernels_moe::MAX_MOE_TOP_K
            );
        }
        assert!(
            total_slots >= inv_len,
            "moe_gather_cast_cube: packed slots {total_slots} < top_k * M ({inv_len})"
        );
        assert_eq!(
            (rows.dtype, packed.dtype, inverse.dtype),
            (DType::F32, DType::I32, DType::I32),
            "moe_gather_cast_cube: expected (F32, I32, I32) inputs"
        );
        let total = total_slots
            .checked_mul(d)
            .expect("moe_gather_cast_cube: output size overflow");
        assert!(
            total <= u32::MAX as usize,
            "moe_gather_cast_cube: output element count exceeds 32-bit addressing"
        );

        let out = alloc_float(&rows, Shape::new([tiles, width, d]), out_dtype);
        if total > 0 {
            // SAFETY: rows, packed, and out are contiguous with exact validated shapes and dtypes;
            // kernel bounds-checks `0 <= tok_i < m` before reading `rows` and zeros padding slots.
            unsafe {
                moe_gather_cast_fwd_kernel::launch_unchecked(
                    &rows.client,
                    grid_1d(total.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    rows.clone().into_tensor_arg(),
                    packed.clone().into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    m,
                    total_slots,
                    d,
                    float_elem_type(out.dtype),
                );
            }
        }
        out
    }
}

impl KoraMoeGatherBwdExt for CubeBackend {
    fn moe_gather_cast_bwd(dy: CubeTensor, inverse: CubeTensor, m: usize) -> CubeTensor {
        let dy = into_contiguous(dy);
        let inverse = into_contiguous(inverse);
        let [tiles, width, d] = dy.meta.shape.dims::<3>();
        let [inv_len] = inverse.meta.shape.dims::<1>();
        let total_slots = tiles * width;
        let top_k = if m == 0 {
            assert_eq!(
                inv_len, 0,
                "moe_gather_cast_bwd: inverse must be empty when M=0"
            );
            0usize
        } else {
            assert!(
                inv_len.is_multiple_of(m),
                "moe_gather_cast_bwd: inverse len {inv_len} must be a multiple of M={m}"
            );
            let k = inv_len / m;
            assert!(
                (1..=crate::kernels_moe::MAX_MOE_TOP_K).contains(&k),
                "moe_gather_cast_bwd: inferred top_k={k} outside 1..={}",
                crate::kernels_moe::MAX_MOE_TOP_K
            );
            k
        };
        assert!(
            total_slots >= inv_len,
            "moe_gather_cast_bwd: packed slots {total_slots} < top_k * M ({inv_len})"
        );
        assert_eq!(
            inverse.dtype,
            DType::I32,
            "moe_gather_cast_bwd: inverse must be I32"
        );
        let total = m
            .checked_mul(d)
            .expect("moe_gather_cast_bwd: output size overflow");
        assert!(
            total_slots
                .checked_mul(d)
                .is_some_and(|n| n <= u32::MAX as usize),
            "moe_gather_cast_bwd: dy element count exceeds 32-bit addressing"
        );

        let d_rows = alloc_f32(&dy, Shape::new([m, d]));
        if total > 0 {
            // SAFETY: dy and inverse are contiguous with validated shapes; inverse maps every
            // route in 0..top_k*M into 0..total_slots; d_rows is uniquely written at each (m, c).
            unsafe {
                moe_gather_cast_bwd_kernel::launch_unchecked(
                    &dy.client,
                    grid_1d(total.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    dy.clone().into_tensor_arg(),
                    inverse.clone().into_tensor_arg(),
                    d_rows.clone().into_tensor_arg(),
                    m,
                    d,
                    top_k,
                    float_elem_type(dy.dtype),
                );
            }
        }
        d_rows
    }
}

/// Fused differentiable token gather + dtype cast for top-k MoE packed tiles on CubeCL GPU
/// backends (`1 <= top_k <= MAX_MOE_TOP_K`, inferred from `inverse.dims()[0] / rows.dims()[0]`).
///
/// Maps raw `[M, D]` `F32` token activations directly into `[tiles, width, D]` in `out_dtype`
/// (`F32`, `F16`, or `BF16`) without appending dummy zero rows, and runs a zero-atomic FP32
/// backward pass using the bijective `inverse [top_k * M]` route map.
pub fn moe_gather_cast_cube(
    rows: BT<2>,
    packed: BT<2, Int>,
    inverse: BT<1, Int>,
    out_dtype: FloatDType,
) -> BT<3> {
    let out = <Dispatch as KoraMoeGatherExt>::moe_gather_cast_fwd(
        rows.into_dispatch(),
        packed.into_dispatch(),
        inverse.into_dispatch(),
        out_dtype,
    );
    BT::from_dispatch(out)
}

// ============================================================================
// 2. Fused Top-K Expert Output Combination (`moe_combine_cube`)
// ============================================================================

/// Forward fused top-k inverse gather + probability weighting + reduction + scaling:
/// `out[m, c] = scale * sum_{r=0..top_k} probs[m, r] * packed_vals[inv[top_k * m + r], c]`.
#[cube(launch_unchecked)]
fn moe_combine_fwd_kernel<F: Float>(
    packed_vals: &Tensor<F>,
    inverse: &Tensor<i32>,
    probs: &Tensor<f32>,
    out: &mut Tensor<f32>,
    m: usize,
    d: usize,
    top_k: usize,
    scale: f32,
    #[define(F)] _packed_dtype: ElemType,
) {
    let total = m * d;
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < total {
        let m_idx = idx / d;
        let c = idx - m_idx * d;
        let p_off = top_k * m_idx;
        let mut acc = f32::new(0.0f32);
        let mut r = 0usize;
        while r < top_k {
            let slot = inverse[p_off + r] as usize;
            acc += probs[p_off + r] * f32::cast_from(packed_vals[slot * d + c]);
            r += 1usize;
        }
        out[idx] = scale * acc;
    }
}

/// Backward kernel B1 (scatter into zero-initialized `d_packed`):
/// writes `d_packed[inv[top_k * m + r], c] = scale * dy[m, c] * probs[m, r]` for `r in 0..top_k`.
///
/// Because `inverse [top_k * M]` is injective, every write targets a unique `(slot, c)` address
/// with zero atomics and zero races, while all padding slots remain exact `0.0`.
#[cube(launch_unchecked)]
fn moe_combine_bwd_packed_scatter_kernel<F: Float>(
    dy: &Tensor<f32>,
    inverse: &Tensor<i32>,
    probs: &Tensor<f32>,
    d_packed: &mut Tensor<F>,
    m: usize,
    d: usize,
    top_k: usize,
    scale: f32,
    #[define(F)] _packed_dtype: ElemType,
) {
    let total = m * d;
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < total {
        let m_idx = idx / d;
        let c = idx - m_idx * d;
        let p_off = top_k * m_idx;
        let g = dy[idx] * scale;
        let mut r = 0usize;
        while r < top_k {
            let slot = inverse[p_off + r] as usize;
            d_packed[slot * d + c] = F::cast_from(g * probs[p_off + r]);
            r += 1usize;
        }
    }
}

/// Backward kernel B2 (coalesced 128-lane per-route reduction for `d_probs [M, top_k]`):
/// computes `d_probs[route] = scale * sum_c dy[route / top_k, c] * packed_vals[inv[route], c]`
/// with 512 B LDS and zero atomics.
#[cube(launch_unchecked)]
fn moe_combine_bwd_probs_kernel<F: Float>(
    dy: &Tensor<f32>,
    packed_vals: &Tensor<F>,
    inverse: &Tensor<i32>,
    d_probs: &mut Tensor<f32>,
    n_routes: usize,
    top_k: usize,
    d: usize,
    scale: f32,
    #[define(F)] _packed_dtype: ElemType,
) {
    let route = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if route >= n_routes {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let mut sh = Shared::<[f32]>::new_slice(128usize);

    let m_idx = route / top_k;
    let slot = inverse[route] as usize;
    let dy_base = m_idx * d;
    let v_base = slot * d;

    let mut acc = f32::new(0.0f32);
    let mut c = lane;
    while c < d {
        acc += dy[dy_base + c] * f32::cast_from(packed_vals[v_base + c]);
        c += stride;
    }
    sh[lane] = acc;
    sync_cube();

    let mut step = 64usize;
    while step > 0usize {
        if lane < step {
            let v = sh[lane] + sh[lane + step];
            sh[lane] = v;
        }
        sync_cube();
        step /= 2usize;
    }

    if lane == 0usize {
        d_probs[route] = scale * sh[0usize];
    }
}

fn moe_combine_fwd_meta(
    packed_vals: &TensorSpec,
    _inverse: &TensorSpec,
    probs: &TensorSpec,
    _scale: &f32,
) -> TensorSpec {
    TensorSpec::new(
        Shape::new([probs.shape[0], packed_vals.shape[1]]),
        DType::F32,
    )
}

fn moe_combine_bwd_meta(
    _dy: &TensorSpec,
    packed_vals: &TensorSpec,
    _inverse: &TensorSpec,
    probs: &TensorSpec,
    _scale: &f32,
) -> (TensorSpec, TensorSpec) {
    (packed_vals.clone(), probs.clone())
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraMoeCombineExt: Backend {
    #[fusion(meta = moe_combine_fwd_meta)]
    fn moe_combine_fwd(
        packed_vals: FloatTensor<Self>,
        inverse: IntTensor<Self>,
        probs: FloatTensor<Self>,
        scale: f32,
    ) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraMoeCombineBwdExt: Backend {
    #[fusion(meta = moe_combine_bwd_meta)]
    fn moe_combine_bwd(
        dy: FloatTensor<Self>,
        packed_vals: FloatTensor<Self>,
        inverse: IntTensor<Self>,
        probs: FloatTensor<Self>,
        scale: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

#[derive(Debug)]
struct MoeCombineGrad;

impl<B: KoraMoeCombineBwdExt> Backward<B, 2> for MoeCombineGrad {
    type State = (NodeId, NodeId, IntTensor<B>, f32);

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let dy = grads.consume::<B>(&ops.node);
        let (packed_id, probs_id, inverse, scale) = ops.state;
        let packed_vals = checkpointer.retrieve_node_output::<FloatTensor<B>>(packed_id);
        let probs = checkpointer.retrieve_node_output::<FloatTensor<B>>(probs_id);
        let (d_packed, d_probs) = B::moe_combine_bwd(dy, packed_vals, inverse, probs, scale);
        let [p_packed, p_probs] = ops.parents;
        if let Some(node) = p_packed {
            grads.register::<B>(node.id, d_packed);
        }
        if let Some(node) = p_probs {
            grads.register::<B>(node.id, d_probs);
        }
    }
}

impl<B: KoraMoeCombineExt + KoraMoeCombineBwdExt, C: CheckpointStrategy> KoraMoeCombineExt
    for Autodiff<B, C>
{
    fn moe_combine_fwd(
        packed_vals: FloatTensor<Self>,
        inverse: IntTensor<Self>,
        probs: FloatTensor<Self>,
        scale: f32,
    ) -> FloatTensor<Self> {
        let prep = <MoeCombineGrad as Backward<B, 2>>::prepare::<C>(
            MoeCombineGrad,
            [packed_vals.node(), probs.node()],
        )
        .compute_bound()
        .stateful();
        match prep {
            OpsKind::Tracked(mut op) => {
                let packed_id = op.checkpoint(&packed_vals);
                let probs_id = op.checkpoint(&probs);
                let out = B::moe_combine_fwd(
                    packed_vals.into_primitive(),
                    inverse.clone(),
                    probs.into_primitive(),
                    scale,
                );
                op.finish((packed_id, probs_id, inverse, scale), out)
            }
            OpsKind::UnTracked(op) => op.finish(B::moe_combine_fwd(
                packed_vals.into_primitive(),
                inverse,
                probs.into_primitive(),
                scale,
            )),
        }
    }
}

impl KoraMoeCombineExt for CubeBackend {
    fn moe_combine_fwd(
        packed_vals: CubeTensor,
        inverse: CubeTensor,
        probs: CubeTensor,
        scale: f32,
    ) -> CubeTensor {
        let packed_vals = into_contiguous(packed_vals);
        let inverse = into_contiguous(inverse);
        let probs = into_contiguous(probs);
        let [total_slots, d] = packed_vals.meta.shape.dims::<2>();
        let [m, top_k] = probs.meta.shape.dims::<2>();
        assert!(
            (1..=crate::kernels_moe::MAX_MOE_TOP_K).contains(&top_k),
            "moe_combine_cube requires 1 <= top_k <= {}, got [{m}, {top_k}]",
            crate::kernels_moe::MAX_MOE_TOP_K
        );
        let n_routes = m
            .checked_mul(top_k)
            .expect("moe_combine_cube: route count overflow");
        assert_eq!(
            inverse.meta.shape.dims::<1>(),
            [n_routes],
            "moe_combine_cube: inverse shape must be [top_k * M]"
        );
        assert!(
            total_slots >= n_routes,
            "moe_combine_cube: packed_vals rows {total_slots} < top_k * M ({n_routes})"
        );
        assert!(matches!(
            packed_vals.dtype,
            DType::F16 | DType::BF16 | DType::F32
        ));
        assert_eq!((inverse.dtype, probs.dtype), (DType::I32, DType::F32));
        let total = m
            .checked_mul(d)
            .expect("moe_combine_cube: output size overflow");
        assert!(
            total_slots
                .checked_mul(d)
                .is_some_and(|n| n <= u32::MAX as usize),
            "moe_combine_cube: packed_vals element count exceeds 32-bit addressing"
        );

        let out = alloc_f32(&packed_vals, Shape::new([m, d]));
        if total > 0 {
            // SAFETY: all buffers are contiguous with exact validated shapes and dtypes;
            // inverse maps every route in 0..top_k*M into 0..total_slots.
            unsafe {
                moe_combine_fwd_kernel::launch_unchecked(
                    &packed_vals.client,
                    grid_1d(total.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    packed_vals.clone().into_tensor_arg(),
                    inverse.clone().into_tensor_arg(),
                    probs.clone().into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    m,
                    d,
                    top_k,
                    scale,
                    float_elem_type(packed_vals.dtype),
                );
            }
        }
        out
    }
}

impl KoraMoeCombineBwdExt for CubeBackend {
    fn moe_combine_bwd(
        dy: CubeTensor,
        packed_vals: CubeTensor,
        inverse: CubeTensor,
        probs: CubeTensor,
        scale: f32,
    ) -> (CubeTensor, CubeTensor) {
        let dy = into_contiguous(dy);
        let packed_vals = into_contiguous(packed_vals);
        let inverse = into_contiguous(inverse);
        let probs = into_contiguous(probs);
        let [total_slots, d] = packed_vals.meta.shape.dims::<2>();
        let [m, dy_d] = dy.meta.shape.dims::<2>();
        let [pm, top_k] = probs.meta.shape.dims::<2>();
        assert_eq!(dy_d, d, "moe_combine_bwd: dy channel dim mismatch");
        assert_eq!(pm, m, "moe_combine_bwd: probs row dim mismatch");
        assert!(
            (1..=crate::kernels_moe::MAX_MOE_TOP_K).contains(&top_k),
            "moe_combine_bwd requires 1 <= top_k <= {}, got [{pm}, {top_k}]",
            crate::kernels_moe::MAX_MOE_TOP_K
        );
        let n_routes = m
            .checked_mul(top_k)
            .expect("moe_combine_bwd: route count overflow");
        assert_eq!(
            inverse.meta.shape.dims::<1>(),
            [n_routes],
            "moe_combine_bwd: inverse shape must be [top_k * M]"
        );
        assert!(
            total_slots >= n_routes,
            "moe_combine_bwd: packed_vals rows {total_slots} < top_k * M ({n_routes})"
        );
        assert!(matches!(
            packed_vals.dtype,
            DType::F16 | DType::BF16 | DType::F32
        ));
        assert_eq!(
            (dy.dtype, inverse.dtype, probs.dtype),
            (DType::F32, DType::I32, DType::F32)
        );
        let total = m
            .checked_mul(d)
            .expect("moe_combine_bwd: gradient size overflow");
        assert!(
            total_slots
                .checked_mul(d)
                .is_some_and(|n| n <= u32::MAX as usize),
            "moe_combine_bwd: packed_vals element count exceeds 32-bit addressing"
        );

        let d_packed = into_contiguous(CubeBackend::float_zeros(
            Shape::new([total_slots, d]),
            &dy.device,
            packed_vals.dtype.into(),
        ));
        let d_probs = alloc_f32(&probs, Shape::new([m, top_k]));

        // SAFETY: packed values and gradients share the validated storage type. d_packed is freshly
        // zero-initialized on the same stream; inverse is injective into 0..total_slots so every
        // scatter write in kernel B1 is race-free; kernel B2 uses uniform workgroup termination
        // and 512 B LDS with 128 lanes.
        unsafe {
            if total > 0 {
                moe_combine_bwd_packed_scatter_kernel::launch_unchecked(
                    &dy.client,
                    grid_1d(total.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    dy.clone().into_tensor_arg(),
                    inverse.clone().into_tensor_arg(),
                    probs.clone().into_tensor_arg(),
                    d_packed.clone().into_tensor_arg(),
                    m,
                    d,
                    top_k,
                    scale,
                    float_elem_type(packed_vals.dtype),
                );
            }
            if n_routes > 0 {
                moe_combine_bwd_probs_kernel::launch_unchecked(
                    &dy.client,
                    grid_1d(n_routes),
                    CubeDim::new_1d(COMBINE_PROBS_THREADS),
                    dy.clone().into_tensor_arg(),
                    packed_vals.clone().into_tensor_arg(),
                    inverse.clone().into_tensor_arg(),
                    d_probs.clone().into_tensor_arg(),
                    n_routes,
                    top_k,
                    d,
                    scale,
                    float_elem_type(packed_vals.dtype),
                );
            }
        }
        (d_packed, d_probs)
    }
}

/// Fused differentiable top-k MoE inverse gather, probability weighting, reduction, and scaling
/// on CubeCL GPU backends (`1 <= top_k <= MAX_MOE_TOP_K`, inferred from `probs.dims()[1]`).
///
/// Computes `out[m, c] = scale * sum_{r=0..top_k} probs[m, r] * packed_vals[inverse[top_k * m + r], c]`
/// with zero-atomic race-free gradients for both `packed_vals` and `probs`.
pub fn moe_combine_cube(
    packed_vals: BT<2>,
    inverse: BT<1, Int>,
    probs: BT<2>,
    scale: f32,
) -> BT<2> {
    moe_combine_scaled_topk_cube(packed_vals, inverse, probs, scale, 1.0)
}

/// Explicit top-k alias for [`moe_combine_cube`]. The probability width determines k.
pub fn moe_combine_topk_cube(
    packed_vals: BT<2>,
    inverse: BT<1, Int>,
    probs: BT<2>,
    route_scale: f32,
) -> BT<2> {
    moe_combine_scaled_topk_cube(packed_vals, inverse, probs, route_scale, 1.0)
}

/// Combine reduced-precision expert outputs without materializing FP32 tiles.
/// Fold the activation compensation (16 for unbounded F16 ReLU squared) into
/// the route multiplier once. The result and gate gradients stay in FP32.
pub fn moe_combine_scaled_topk_cube(
    packed_vals: BT<2>,
    inverse: BT<1, Int>,
    probs: BT<2>,
    route_scale: f32,
    scale: f32,
) -> BT<2> {
    let out = <Dispatch as KoraMoeCombineExt>::moe_combine_fwd(
        packed_vals.into_dispatch(),
        inverse.into_dispatch(),
        probs.into_dispatch(),
        route_scale * scale,
    );
    BT::from_dispatch(out)
}

// ============================================================================
// 3. Live GPU vs Flex-CPU Autodiff Parity Verification
// ============================================================================

/// Build a deterministic skewed top-k tile packing matching `RoutedExperts` tile geometry
/// (`(tiles, width, packed_flat, inverse)`), including partial tiles and unused tail tiles.
fn build_test_pack_topk(
    m: usize,
    e: usize,
    top_k: usize,
    pad_rows: usize,
) -> (usize, usize, Vec<i32>, Vec<i32>) {
    let n = top_k * m;
    let (tiles, width) = crate::kernels_moe::moe_tile_geometry_topk(m, e, top_k);
    let total_slots = tiles * width;

    let mut routes = Vec::with_capacity(n);
    let mut loads = vec![0usize; e];
    let active_e = (e - 1).max(top_k);
    for tok in 0..m {
        // Skew traffic toward lower expert IDs and leave expert `e - 1` empty (when `e > top_k`)
        // so tail tiles are populated with pure padding slots.
        let mut chosen = Vec::with_capacity(top_k);
        for r in 0..top_k {
            let mut ex = (tok
                .wrapping_mul(7 + 4 * r)
                .wrapping_add(tok / (13 + r) + 3 * r))
                % active_e;
            while chosen.contains(&ex) {
                ex = (ex + 1) % active_e;
            }
            chosen.push(ex);
            routes.push(ex);
            loads[ex] += 1;
        }
    }

    let mut cursor = vec![0usize; e];
    let mut tile_cursor = 0usize;
    for ex in 0..e {
        cursor[ex] = tile_cursor * width;
        tile_cursor += loads[ex].div_ceil(width);
    }
    debug_assert!(tile_cursor <= tiles);

    let mut packed: Vec<i32> = (0..total_slots)
        .map(|s| (m + (s % pad_rows)) as i32)
        .collect();
    let mut inverse = vec![0i32; n];
    for (route, &ex) in routes.iter().enumerate() {
        let slot = cursor[ex];
        cursor[ex] += 1;
        packed[slot] = (route / top_k) as i32;
        inverse[route] = slot as i32;
    }

    (tiles, width, packed, inverse)
}

/// Live Vulkan GPU vs exact Flex-CPU Autodiff parity verifier for both fused dispatch kernels:
/// 1. `moe_gather_cast_cube` in `F32` (`< 1e-6`), `F16` (`< 1e-3`, plus FP32-accumulation
///    half-overflow safety), optional `BF16`, and `top_k == 4` (`E=24, D=256`, `F32` + `F16`),
///    injecting `f32::INFINITY` / `f32::NEG_INFINITY` / `f32::NAN` into every padding slot of
///    `dy` to prove 100% padding isolation.
/// 2. `moe_combine_cube` forward plus both `d_packed_vals` and `d_probs` gradients (`< 1e-5`)
///    across `D = 256` (Arena), `D = 768` (Flagship), non-power-of-2 `D = 96`, `top_k == 4`
///    (`E = 24, D = 256, scale = 4.0`), `packed_vals` padding poison isolation, and
///    `gradient_checkpointing()` rematerialization.
pub fn verify_moe_dispatch_cube_parity(device: &Device) -> Result<String, String> {
    if !is_cube_device(device) {
        return Err(
            "verify_moe_dispatch_cube_parity requires a CubeCL GPU device (e.g. vulkan)".into(),
        );
    }
    let cpu_ad = Device::flex().autodiff();
    let gpu_no_ad = device.clone().without_autodiff();
    let gpu_ad = gpu_no_ad.clone().autodiff();
    let gpu_ckpt = gpu_ad.clone().gradient_checkpointing();

    let make = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (((i.wrapping_mul(37).wrapping_add(seed * 131)) % 199) as f32 - 99.0) * scale)
            .collect()
    };

    let max_abs_diff = |label: &str, a: &[f32], r: &[f32], tol: f32| -> Result<f32, String> {
        if a.len() != r.len() {
            return Err(format!("{label}: len {} vs {}", a.len(), r.len()));
        }
        let mut mx = 0.0f32;
        for (idx, (&va, &vr)) in a.iter().zip(r.iter()).enumerate() {
            if !va.is_finite() || !vr.is_finite() {
                return Err(format!("{label}[{idx}] non-finite: gpu={va} cpu={vr}"));
            }
            let diff = (va - vr).abs();
            mx = mx.max(diff);
            let limit = tol + tol * vr.abs();
            if diff > limit {
                return Err(format!(
                    "{label}[{idx}] max_abs={diff:e} > {limit:e} (gpu={va} cpu={vr})"
                ));
            }
        }
        Ok(mx)
    };

    // ------------------------------------------------------------------------
    // Part 1: moe_gather_cast_cube (F32, F16, non-pow2 D, top_k=4, padding NaN/Inf poison)
    // ------------------------------------------------------------------------
    #[allow(clippy::too_many_arguments)]
    let check_gather_case = |label: &str,
                             m: usize,
                             e: usize,
                             d: usize,
                             top_k: usize,
                             out_dtype: FloatDType,
                             tol_fwd: f32,
                             tol_bwd: f32,
                             gpu_dev: &Device|
     -> Result<(f32, f32), String> {
        let pad_rows = 256usize;
        let (tiles, width, packed_v, inv_v) = build_test_pack_topk(m, e, top_k, pad_rows);
        let total_slots = tiles * width;
        let rows_v = make(m * d, 17 + d + top_k, 0.004);
        let mut g_clean = make(total_slots * d, 29 + d + top_k, 0.004);
        let mut g_poisoned = g_clean.clone();

        // Zero padding slots in clean CPU reference; poison every padding slot on GPU with
        // +Inf, -Inf, and NaN to verify moe_gather_cast_bwd never reads padding slots.
        let mut pad_count = 0usize;
        for (slot, &tok) in packed_v.iter().enumerate() {
            if tok >= m as i32 {
                let base = slot * d;
                for c in 0..d {
                    g_clean[base + c] = 0.0;
                    g_poisoned[base + c] = match (pad_count + c) % 3 {
                        0 => f32::INFINITY,
                        1 => f32::NEG_INFINITY,
                        _ => f32::NAN,
                    };
                }
                pad_count += 1;
            }
        }
        if pad_count == 0 {
            return Err(format!("{label}: test setup produced zero padding slots"));
        }

        // Flex CPU reference: cat(rows, zeros(pad_rows)) -> gather -> cast(out_dtype)
        let rows_cpu =
            BT::<2>::from_data(TensorData::new(rows_v.clone(), [m, d]), &cpu_ad).require_grad();
        let packed_cpu =
            BT::<1, Int>::from_data(TensorData::new(packed_v.clone(), [total_slots]), &cpu_ad);
        let g_cpu = BT::<3>::from_data(TensorData::new(g_clean, [tiles, width, d]), &cpu_ad);
        let rows_padded = BT::cat(vec![rows_cpu.clone(), BT::zeros([pad_rows, d], &cpu_ad)], 0);
        let y_cpu = rows_padded
            .gather(0, packed_cpu.unsqueeze_dim::<2>(1).expand([total_slots, d]))
            .reshape([tiles, width, d])
            .cast(out_dtype);
        let grads_cpu = (y_cpu.clone().cast(FloatDType::F32) * g_cpu)
            .sum()
            .backward();
        let d_rows_cpu = rows_cpu
            .grad(&grads_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let y_cpu_v = y_cpu
            .cast(FloatDType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();

        // CubeCL GPU fused gather + cast + zero-atomic FP32 backward with poisoned padding dy
        let rows_gpu = BT::<2>::from_data(TensorData::new(rows_v, [m, d]), gpu_dev).require_grad();
        let packed_gpu =
            BT::<2, Int>::from_data(TensorData::new(packed_v, [tiles, width]), gpu_dev);
        let inv_gpu = BT::<1, Int>::from_data(TensorData::new(inv_v, [top_k * m]), gpu_dev);
        let g_gpu = BT::<3>::from_data(TensorData::new(g_poisoned, [tiles, width, d]), gpu_dev);
        let y_gpu = moe_gather_cast_cube(rows_gpu.clone(), packed_gpu, inv_gpu, out_dtype);
        let y_gpu_v = y_gpu
            .clone()
            .cast(FloatDType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let grads_gpu = (y_gpu.cast(FloatDType::F32) * g_gpu).sum().backward();
        let d_rows_gpu = rows_gpu
            .grad(&grads_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();

        let err_fwd = max_abs_diff(&format!("{label}.fwd"), &y_gpu_v, &y_cpu_v, tol_fwd)?;
        let err_bwd = max_abs_diff(
            &format!("{label}.d_rows"),
            &d_rows_gpu,
            &d_rows_cpu,
            tol_bwd,
        )?;
        Ok((err_fwd, err_bwd))
    };

    // Non-autodiff forward smoke check for moe_gather_cast_cube
    {
        let (m, e, d) = (192usize, 12usize, 256usize);
        let (tiles, width, packed_v, inv_v) = build_test_pack_topk(m, e, 2, 256);
        let rows_v = make(m * d, 5, 0.004);
        let rows_gpu = BT::<2>::from_data(TensorData::new(rows_v.clone(), [m, d]), &gpu_no_ad);
        let packed_gpu = BT::<2, Int>::from_data(
            TensorData::new(packed_v.clone(), [tiles, width]),
            &gpu_no_ad,
        );
        let inv_gpu = BT::<1, Int>::from_data(TensorData::new(inv_v, [2 * m]), &gpu_no_ad);
        let y_gpu = moe_gather_cast_cube(rows_gpu, packed_gpu, inv_gpu, FloatDType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let mut expected = vec![0.0f32; tiles * width * d];
        for (slot, &tok) in packed_v.iter().enumerate() {
            if tok >= 0 && (tok as usize) < m {
                let src = (tok as usize) * d;
                let dst = slot * d;
                expected[dst..dst + d].copy_from_slice(&rows_v[src..src + d]);
            }
        }
        max_abs_diff("gather_f32_no_ad.fwd", &y_gpu, &expected, 1e-6)?;
    }

    let (g_f32_fwd, g_f32_bwd) = check_gather_case(
        "gather_f32_d256",
        320,
        12,
        256,
        2,
        FloatDType::F32,
        1e-6,
        1e-6,
        &gpu_ad,
    )?;
    let (g_f16_fwd, g_f16_bwd) = check_gather_case(
        "gather_f16_d768",
        258,
        16,
        768,
        2,
        FloatDType::F16,
        1e-3,
        1e-3,
        &gpu_ad,
    )?;
    let (g_d96_fwd, g_d96_bwd) = check_gather_case(
        "gather_f32_d96",
        192,
        12,
        96,
        2,
        FloatDType::F32,
        1e-6,
        1e-6,
        &gpu_ad,
    )?;
    let (g_k4_f32_fwd, g_k4_f32_bwd) = check_gather_case(
        "gather_top4_f32_e24_d256",
        128,
        24,
        256,
        4,
        FloatDType::F32,
        1e-5,
        1e-5,
        &gpu_ad,
    )?;
    let (g_k4_f16_fwd, g_k4_f16_bwd) = check_gather_case(
        "gather_top4_f16_e24_d256",
        128,
        24,
        256,
        4,
        FloatDType::F16,
        1e-3,
        1e-3,
        &gpu_ad,
    )?;

    // F16 FP32-accumulation overflow safety: 40000.0 (1250*32) and 24576.0 (3*8192)
    // are exact in IEEE-754 F16; sums 80000.0 (top-2) and 98304.0 (top-4) exceed
    // F16 max (65504.0) and must accumulate exactly in FP32.
    for (top_k, per_route, expected_sum) in
        [(2usize, 40_000.0f32, 80_000.0f32), (4, 24_576.0, 98_304.0)]
    {
        let (m, e, d) = (130usize, 24usize, 16usize);
        let (tiles, width, packed_v, inv_v) = build_test_pack_topk(m, e, top_k, 256);
        let total_slots = tiles * width;
        let mut g_v = vec![f32::NAN; total_slots * d];
        for &slot in &inv_v {
            let base = (slot as usize) * d;
            for c in 0..d {
                g_v[base + c] = per_route;
            }
        }
        let rows_gpu = BT::<2>::ones([m, d], &gpu_ad).require_grad();
        let packed_gpu =
            BT::<2, Int>::from_data(TensorData::new(packed_v, [tiles, width]), &gpu_ad);
        let inv_gpu = BT::<1, Int>::from_data(TensorData::new(inv_v, [top_k * m]), &gpu_ad);
        let g_gpu = BT::<3>::from_data(TensorData::new(g_v, [tiles, width, d]), &gpu_ad);
        let y_gpu = moe_gather_cast_cube(rows_gpu.clone(), packed_gpu, inv_gpu, FloatDType::F16);
        let grads = (y_gpu.cast(FloatDType::F32) * g_gpu).sum().backward();
        let d_rows = rows_gpu
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        for (idx, &v) in d_rows.iter().enumerate() {
            if v != expected_sum {
                return Err(format!(
                    "gather_top{top_k}_f16_fp32_overflow.d_rows[{idx}] expected exact {expected_sum}, got {v}"
                ));
            }
        }
    }

    let bf16_note = if device.supports_dtype(FloatDType::BF16) {
        let (bf_fwd, bf_bwd) = check_gather_case(
            "gather_bf16_d128",
            192,
            12,
            128,
            2,
            FloatDType::BF16,
            1e-3,
            1e-2,
            &gpu_ad,
        )?;
        format!(" bf16(fwd={bf_fwd:.2e},d_rows={bf_bwd:.2e})")
    } else {
        " bf16(skipped)".into()
    };

    // ------------------------------------------------------------------------
    // Part 2: moe_combine_cube (D=256 Arena, D=768 Flagship, D=96 non-pow2,
    //         top_k=4 E=24 D=256, padding NaN/Inf isolation, and checkpointing)
    // ------------------------------------------------------------------------
    #[allow(clippy::too_many_arguments)]
    let check_combine_case = |label: &str,
                              m: usize,
                              e: usize,
                              d: usize,
                              top_k: usize,
                              route_scale: f32,
                              dtype: FloatDType,
                              scale: f32,
                              poison_padding: bool,
                              gpu_dev: &Device|
     -> Result<(f32, f32, f32), String> {
        let (tiles, width, packed_v, inv_v) = build_test_pack_topk(m, e, top_k, 256);
        let total_slots = tiles * width;
        // Dyadic fixtures keep the scaled dot products exactly representable
        // in FP32, even with 768 channels and different reduction orders.
        let step = if dtype == FloatDType::F32 {
            0.004
        } else {
            1.0 / 1024.0
        };
        let mut packed_vals_clean = make(total_slots * d, 41 + d + top_k, step);
        let mut packed_vals_gpu = packed_vals_clean.clone();
        let mut is_pad_slot = vec![false; total_slots];

        for (slot, &tok) in packed_v.iter().enumerate() {
            if tok >= m as i32 {
                is_pad_slot[slot] = true;
                if poison_padding {
                    let base = slot * d;
                    for c in 0..d {
                        packed_vals_clean[base + c] = 0.0;
                        packed_vals_gpu[base + c] = match (slot + c) % 3 {
                            0 => f32::INFINITY,
                            1 => f32::NEG_INFINITY,
                            _ => f32::NAN,
                        };
                    }
                }
            }
        }

        // Build softmax-like positive top-k probabilities summing to 1.0 per token.
        let mut probs_v = Vec::with_capacity(top_k * m);
        for i in 0..m {
            if top_k == 2 {
                let p0 =
                    0.15 + 0.70 * (((i.wrapping_mul(53).wrapping_add(7)) % 101) as f32 / 100.0);
                probs_v.push(p0);
                probs_v.push(1.0 - p0);
            } else {
                let mut raw = Vec::with_capacity(top_k);
                let mut sum = 0.0f32;
                for r in 0..top_k {
                    let w = 0.1
                        + (((i.wrapping_mul(53 + 17 * r).wrapping_add(7 + 13 * r)) % 101) as f32
                            / 100.0);
                    raw.push(w);
                    sum += w;
                }
                for w in raw {
                    probs_v.push(w / sum);
                }
            }
        }
        let dy_v = make(m * d, 67 + d + top_k, step);

        // Flex FP32 oracle mirrors the unfused prescale before weighting.
        let pv_cpu = BT::<2>::from_data(
            TensorData::new(packed_vals_clean, [total_slots, d]),
            &cpu_ad,
        )
        .require_grad();
        let inv_cpu = BT::<1, Int>::from_data(TensorData::new(inv_v.clone(), [top_k * m]), &cpu_ad);
        let probs_cpu = BT::<2>::from_data(TensorData::new(probs_v.clone(), [m, top_k]), &cpu_ad)
            .require_grad();
        let dy_cpu = BT::<2>::from_data(TensorData::new(dy_v.clone(), [m, d]), &cpu_ad);

        let gathered_cpu = pv_cpu
            .clone()
            .gather(0, inv_cpu.unsqueeze_dim::<2>(1).expand([top_k * m, d]))
            .reshape([m, top_k, d])
            * scale;
        let out_cpu = (gathered_cpu * probs_cpu.clone().unsqueeze_dim::<3>(2))
            .sum_dim(1)
            .squeeze_dim::<2>(1)
            * route_scale;
        let grads_cpu = (out_cpu.clone() * dy_cpu).sum().backward();
        let out_cpu_v = out_cpu.into_data().try_into_vec::<f32>().unwrap();
        let d_pv_cpu = pv_cpu
            .grad(&grads_cpu)
            .unwrap()
            .cast(dtype)
            .cast(FloatDType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let d_probs_cpu = probs_cpu
            .grad(&grads_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();

        // CubeCL GPU fused combine + zero-atomic backward for d_packed and d_probs
        let pv_gpu =
            BT::<2>::from_data(TensorData::new(packed_vals_gpu, [total_slots, d]), gpu_dev)
                .cast(dtype)
                .require_grad();
        let inv_gpu = BT::<1, Int>::from_data(TensorData::new(inv_v, [top_k * m]), gpu_dev);
        let probs_gpu =
            BT::<2>::from_data(TensorData::new(probs_v, [m, top_k]), gpu_dev).require_grad();
        let dy_gpu = BT::<2>::from_data(TensorData::new(dy_v, [m, d]), gpu_dev);

        let out_gpu = if scale == 1.0 {
            moe_combine_topk_cube(pv_gpu.clone(), inv_gpu, probs_gpu.clone(), route_scale)
        } else {
            moe_combine_scaled_topk_cube(
                pv_gpu.clone(),
                inv_gpu,
                probs_gpu.clone(),
                route_scale,
                scale,
            )
        };
        let out_gpu_v = out_gpu.clone().into_data().try_into_vec::<f32>().unwrap();
        let grads_gpu = (out_gpu * dy_gpu).sum().backward();
        let d_pv_gpu = pv_gpu.grad(&grads_gpu).unwrap();
        if d_pv_gpu.dtype() != DType::from(dtype) {
            return Err(format!(
                "{label}.d_packed: expected {dtype:?}, got {:?}",
                d_pv_gpu.dtype()
            ));
        }
        let d_pv_gpu = d_pv_gpu
            .cast(FloatDType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let d_probs_gpu = probs_gpu
            .grad(&grads_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();

        // Verify every padding slot in d_packed_vals is exact 0.0.
        for (slot, &is_pad) in is_pad_slot.iter().enumerate() {
            if is_pad {
                let base = slot * d;
                for c in 0..d {
                    let v = d_pv_gpu[base + c];
                    if v != 0.0f32 {
                        return Err(format!(
                            "{label}.d_packed_pad[{slot},{c}] expected exact 0.0, got {v}"
                        ));
                    }
                }
            }
        }

        let err_fwd = max_abs_diff(&format!("{label}.fwd"), &out_gpu_v, &out_cpu_v, 1e-5)?;
        let err_dpv = max_abs_diff(&format!("{label}.d_packed"), &d_pv_gpu, &d_pv_cpu, 1e-5)?;
        let err_dpr = max_abs_diff(
            &format!("{label}.d_probs"),
            &d_probs_gpu,
            &d_probs_cpu,
            1e-5,
        )?;
        Ok((err_fwd, err_dpv, err_dpr))
    };

    // Non-autodiff forward smoke check for moe_combine_cube
    {
        let (m, e, d, scale) = (192usize, 12usize, 256usize, 2.0f32);
        let (tiles, width, _packed_v, inv_v) = build_test_pack_topk(m, e, 2, 256);
        let total_slots = tiles * width;
        let pv_v = make(total_slots * d, 81, 0.004);
        let mut probs_v = Vec::with_capacity(2 * m);
        for i in 0..m {
            let p0 = 0.25 + 0.5 * ((i % 17) as f32 / 16.0);
            probs_v.push(p0);
            probs_v.push(1.0 - p0);
        }
        let pv_gpu =
            BT::<2>::from_data(TensorData::new(pv_v.clone(), [total_slots, d]), &gpu_no_ad);
        let inv_gpu = BT::<1, Int>::from_data(TensorData::new(inv_v.clone(), [2 * m]), &gpu_no_ad);
        let probs_gpu = BT::<2>::from_data(TensorData::new(probs_v.clone(), [m, 2]), &gpu_no_ad);
        let out_gpu = moe_combine_cube(pv_gpu, inv_gpu, probs_gpu, scale)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let mut expected = vec![0.0f32; m * d];
        for i in 0..m {
            let s0 = inv_v[2 * i] as usize;
            let s1 = inv_v[2 * i + 1] as usize;
            let w0 = probs_v[2 * i];
            let w1 = probs_v[2 * i + 1];
            for c in 0..d {
                expected[i * d + c] = scale * (w0 * pv_v[s0 * d + c] + w1 * pv_v[s1 * d + c]);
            }
        }
        max_abs_diff("combine_d256_no_ad.fwd", &out_gpu, &expected, 1e-5)?;
    }

    let (c256_fwd, c256_dpv, c256_dpr) = check_combine_case(
        "combine_d256",
        320,
        12,
        256,
        2,
        2.0,
        FloatDType::F32,
        1.0,
        false,
        &gpu_ad,
    )?;
    let (c768_fwd, c768_dpv, c768_dpr) = check_combine_case(
        "combine_d768",
        258,
        16,
        768,
        2,
        2.0,
        FloatDType::F32,
        1.0,
        false,
        &gpu_ad,
    )?;
    let (c96_fwd, c96_dpv, c96_dpr) = check_combine_case(
        "combine_d96",
        192,
        12,
        96,
        2,
        1.5,
        FloatDType::F32,
        1.0,
        false,
        &gpu_ad,
    )?;
    let (cpad_fwd, cpad_dpv, cpad_dpr) = check_combine_case(
        "combine_d256_pad_poison",
        257,
        12,
        256,
        2,
        2.0,
        FloatDType::F32,
        1.0,
        true,
        &gpu_ad,
    )?;
    let (cckpt_fwd, cckpt_dpv, cckpt_dpr) = check_combine_case(
        "combine_d256_ckpt",
        192,
        12,
        256,
        2,
        2.0,
        FloatDType::F32,
        1.0,
        true,
        &gpu_ckpt,
    )?;
    let (ck4_fwd, ck4_dpv, ck4_dpr) = check_combine_case(
        "combine_top4_e24_d256",
        128,
        24,
        256,
        4,
        4.0,
        FloatDType::F32,
        1.0,
        true,
        &gpu_ad,
    )?;

    let mut reduced_note = String::new();
    for dtype in [FloatDType::F16, FloatDType::BF16] {
        if dtype == FloatDType::BF16 && !device.supports_dtype(dtype) {
            reduced_note.push_str(" BF16(skipped)");
            continue;
        }
        for (k, d, scale, dev) in [
            (2, 768, 16.0, &gpu_ad),
            (4, 256, 16.0, &gpu_ckpt),
            (2, 96, 1.0, &gpu_ad),
        ] {
            let label = format!("combine_{dtype:?}_e24_k{k}_d{d}_x{scale}");
            let (fwd, dpv, dpr) =
                check_combine_case(&label, 131, 24, d, k, k as f32, dtype, scale, true, dev)?;
            reduced_note.push_str(&format!(
                " {label}(fwd={fwd:.2e},d_pv={dpv:.2e},d_p={dpr:.2e})"
            ));
        }
    }

    Ok(format!(
        "PASS moe_gather_cast_cube(f32_d256 fwd={g_f32_fwd:.2e} d_rows={g_f32_bwd:.2e}, f16_d768 fwd={g_f16_fwd:.2e} d_rows={g_f16_bwd:.2e}, f32_d96 fwd={g_d96_fwd:.2e} d_rows={g_d96_bwd:.2e}, top4_f32 fwd={g_k4_f32_fwd:.2e} d_rows={g_k4_f32_bwd:.2e}, top4_f16 fwd={g_k4_f16_fwd:.2e} d_rows={g_k4_f16_bwd:.2e}, pad_poison=isolated, f16_fp32_overflow=exact 80000/98304{bf16_note}) + moe_combine_cube(d256 fwd={c256_fwd:.2e} d_pv={c256_dpv:.2e} d_p={c256_dpr:.2e}, d768 fwd={c768_fwd:.2e} d_pv={c768_dpv:.2e} d_p={c768_dpr:.2e}, d96 fwd={c96_fwd:.2e} d_pv={c96_dpv:.2e} d_p={c96_dpr:.2e}, pad_poison fwd={cpad_fwd:.2e} d_pv={cpad_dpv:.2e} d_p={cpad_dpr:.2e}, ckpt fwd={cckpt_fwd:.2e} d_pv={cckpt_dpv:.2e} d_p={cckpt_dpr:.2e}, top4_e24_d256 fwd={ck4_fwd:.2e} d_pv={ck4_dpv:.2e} d_p={ck4_dpr:.2e}{reduced_note})"
    ))
}
