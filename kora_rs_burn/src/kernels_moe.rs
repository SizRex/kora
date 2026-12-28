//! Fused CubeCL 0.11.4 GPU kernels for Kora MoE dispatch (`1 <= top_k <= 8`):
//! 1. `moe_route_and_pack_topk_cube` / `moe_route_and_pack_cube`: Zero-atomic deterministic
//!    top-k routing, valid-token expert histogram, and stable counting-sort tile packing
//!    (replaces ~26 Burn ops, 3 serial `cumsum` scans, a `[M, top_k, E]` mask, and atomic
//!    `scatter(Add)`).
//! 2. `moe_select_weight_cube`: Fused 3D expert weight gather + dtype cast
//!    (`[E, r, c] -> [tiles, r, c]` directly in `F16` / `BF16` / `F32`) with a
//!    coalesced, zero-atomic FP32 backward pass that accumulates repeated tiles
//!    strictly in FP32 without overflowing half precision.
//!
//! All kernels dispatch automatically on any CubeCL backend (Vulkan / WGPU / CUDA / ROCm)
//! through Burn's `#[backend_extension(Cube, Fusion, Autodiff)]` boundary and keep
//! workgroup shared memory at most 2.5 KiB with zero floating-point atomics.

use burn::backend::autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn::backend::fusion::custom::TensorSpec;
use burn::backend::ops::{FloatTensorOps, IntTensorOps};
use burn::backend::wgpu::{CubeBackend, CubeTensor, into_contiguous};
use burn::backend::{
    AutodiffBackend, Backend, Dispatch, TensorMetadata, backend_extension,
    tensor::{FloatTensor, IntTensor},
};
use burn::cubecl;
use burn::cubecl::ir::FloatKind;
use burn::cubecl::prelude::*;
use burn::tensor::{
    DType, Device, FloatDType, IndexingUpdateOp, Int, IntDType, Shape, Tensor as BT, TensorData,
};

const THREADS: u32 = 256;
const ROUTE_BLOCK_M: usize = 64;

/// Maximum number of routed experts supported by `moe_route_and_pack_topk_cube`.
/// Callers with `E > MAX_MOE_EXPERTS` should fall back to the generic Burn path.
pub const MAX_MOE_EXPERTS: usize = 64;

/// Maximum `top_k` supported by fused zero-atomic MoE routing and dispatch kernels.
pub const MAX_MOE_TOP_K: usize = 8;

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
fn alloc_i32(proto: &CubeTensor, shape: Shape) -> CubeTensor {
    CubeBackend::int_empty(shape, &proto.device, IntDType::I32)
}

#[inline]
fn float_elem_type(dtype: DType) -> ElemType {
    match dtype {
        DType::F32 | DType::Flex32 => ElemType::Float(FloatKind::F32),
        DType::F16 => ElemType::Float(FloatKind::F16),
        DType::BF16 => ElemType::Float(FloatKind::BF16),
        DType::F64 => ElemType::Float(FloatKind::F64),
        other => panic!("moe_select_weight_cube: unsupported float dtype {other:?}"),
    }
}

/// Tile geometry matching `RoutedExperts` packed dispatch (`(tiles, width)`)
/// for generic `1 <= top_k <= MAX_MOE_TOP_K`.
#[inline]
pub fn moe_tile_geometry_topk(m: usize, e: usize, top_k: usize) -> (usize, usize) {
    assert!(
        (1..=MAX_MOE_TOP_K).contains(&top_k),
        "moe_tile_geometry_topk supports 1..={MAX_MOE_TOP_K}, got {top_k}"
    );
    let n = top_k * m;
    let width = n.div_ceil(4 * e).max(64).next_multiple_of(64);
    let tiles = n.div_ceil(width) + e - 1;
    (tiles, width)
}

/// Tile geometry matching `RoutedExperts` packed dispatch (`(tiles, width)`) for `top_k == 2`.
#[inline]
pub fn moe_tile_geometry(m: usize, e: usize) -> (usize, usize) {
    moe_tile_geometry_topk(m, e, 2)
}

// ============================================================================
// 1. Fused Top-K Routing, Valid Histogram, and Stable Tile Packing
// ============================================================================

/// Outputs of [`moe_route_and_pack_topk_cube`] / [`moe_route_and_pack_cube`]: discrete
/// top-k routes, valid-token histogram, and stable single-expert tile packing tables.
#[derive(Clone, Debug)]
pub struct MoePackedRoutes {
    /// Selected top-k expert indices per token, shape `[M, top_k]`, dtype `I32`.
    pub top_ids: BT<2, Int>,
    /// Valid-target route histogram per expert, shape `[E]`, dtype `F32`.
    pub counts: BT<1>,
    /// Token indices packed into single-expert tiles, shape `[tiles, width]`, dtype `I32`.
    pub packed: BT<2, Int>,
    /// Owning expert index per tile (unused tail clamped to `E - 1`), shape `[tiles]`, dtype `I32`.
    pub owners: BT<1, Int>,
    /// Scatter-back slot for every route `r in 0..top_k*M` (`tok * top_k + rank`), shape `[top_k * M]`, dtype `I32`.
    pub inverse: BT<1, Int>,
}

/// Stage 1: per-block deterministic top-k argmax (`1 <= top_k <= 8`, smallest-ID tie break,
/// immune to `-1e35` / `-inf`) plus per-block expert route counts and valid-token histograms.
/// Workgroup: 64 threads (1 token per thread, up to 64 experts). Shared memory: 2.5 KiB.
#[cube(launch_unchecked)]
fn moe_route_block_kernel(
    logits: &Tensor<f32>,
    bias: &Tensor<f32>,
    valid_f: &Tensor<f32>,
    top_ids: &mut Tensor<i32>,
    blk_counts: &mut Tensor<i32>,
    blk_valid: &mut Tensor<f32>,
    m: usize,
    e: usize,
    top_k: usize,
    num_blocks: usize,
) {
    let blk = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if blk >= num_blocks {
        terminate!();
    }
    let tx = UNIT_POS_X as usize;
    let mut sh_bias = Shared::<[f32]>::new_slice(64usize);
    let mut sh_ids = Shared::<[i32]>::new_slice(512usize);
    let mut sh_valid = Shared::<[f32]>::new_slice(64usize);

    if tx < e {
        sh_bias[tx] = bias[tx];
    }
    sync_cube();

    let tok = blk * 64usize + tx;
    let sh_base = tx * top_k;
    if tok < m {
        let row_base = tok * e;
        let out_base = tok * top_k;
        let mut r = 0usize;
        while r < top_k {
            let mut has_best = 0i32;
            let mut best_idx = 0usize;
            let mut best_val = f32::new(0.0f32);
            let mut e_idx = 0usize;
            while e_idx < e {
                let mut used = 0i32;
                let e_i32 = e_idx as i32;
                let mut prev = 0usize;
                while prev < r {
                    if sh_ids[sh_base + prev] == e_i32 {
                        used = 1i32;
                    }
                    prev += 1usize;
                }
                if used == 0i32 {
                    let val = logits[row_base + e_idx] + sh_bias[e_idx];
                    if has_best == 0i32 || val > best_val {
                        has_best = 1i32;
                        best_idx = e_idx;
                        best_val = val;
                    }
                }
                e_idx += 1usize;
            }
            let picked = best_idx as i32;
            sh_ids[sh_base + r] = picked;
            top_ids[out_base + r] = picked;
            r += 1usize;
        }
        sh_valid[tx] = valid_f[tok];
    } else {
        let sentinel = e as i32;
        let mut r = 0usize;
        while r < top_k {
            sh_ids[sh_base + r] = sentinel;
            r += 1usize;
        }
        sh_valid[tx] = 0.0f32;
    }
    sync_cube();

    if tx < e {
        let target = tx as i32;
        let mut c_all = 0i32;
        let mut c_val = f32::new(0.0f32);
        let mut j = 0usize;
        while j < 64usize {
            let v = sh_valid[j];
            let j_base = j * top_k;
            let mut r = 0usize;
            while r < top_k {
                if sh_ids[j_base + r] == target {
                    c_all += 1i32;
                    c_val += v;
                }
                r += 1usize;
            }
            j += 1usize;
        }
        let out_off = blk * e + tx;
        blk_counts[out_off] = c_all;
        blk_valid[out_off] = c_val;
    }
}

/// Stage 2: single-workgroup exclusive prefix scan over blocks per expert,
/// total valid route histogram, per-expert tile base slots, and tile owners.
/// Workgroup: 64 threads (1 expert per thread). Shared memory: 256 B.
#[cube(launch_unchecked)]
fn moe_prefix_plan_kernel(
    blk_counts: &Tensor<i32>,
    blk_valid: &Tensor<f32>,
    blk_offs: &mut Tensor<i32>,
    counts: &mut Tensor<f32>,
    expert_base: &mut Tensor<i32>,
    owners: &mut Tensor<i32>,
    num_blocks: usize,
    e: usize,
    width: usize,
    tiles: usize,
) {
    let tx = UNIT_POS_X as usize;
    let mut sh_loads = Shared::<[i32]>::new_slice(64usize);

    if tx < e {
        let mut run_c = 0i32;
        let mut run_v = 0.0f32;
        for blk in 0..num_blocks {
            let off = blk * e + tx;
            blk_offs[off] = run_c;
            run_c += blk_counts[off];
            run_v += blk_valid[off];
        }
        counts[tx] = run_v;
        sh_loads[tx] = run_c;
    }
    sync_cube();

    if tx == 0usize {
        let width_i = width as i32;
        let mut tile_cursor = 0usize;
        for ex in 0..e {
            let load = sh_loads[ex];
            let t_sz = ((load + width_i - 1i32) / width_i) as usize;
            expert_base[ex] = (tile_cursor * width) as i32;
            let ex_i = ex as i32;
            let mut k = 0usize;
            while k < t_sz {
                owners[tile_cursor + k] = ex_i;
                k += 1usize;
            }
            tile_cursor += t_sz;
        }
        let last_ex = (e - 1usize) as i32;
        while tile_cursor < tiles {
            owners[tile_cursor] = last_ex;
            tile_cursor += 1usize;
        }
    }
}

/// Stage 3a: initialize all packed slots to cyclic zero-pad rows `m + (s % pad_rows)`
/// so unpopulated slots spread across distinct dummy rows and never alias token 0.
#[cube(launch_unchecked)]
fn moe_init_pad_kernel(packed: &mut Tensor<i32>, total_slots: usize, m: usize, pad_rows: usize) {
    let s = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if s < total_slots {
        packed[s] = (m + (s % pad_rows)) as i32;
    }
}

/// Stage 3b: deterministic zero-atomic stable scatter into disjoint `(block, expert)`
/// slot intervals, populating `packed[slot] = tok` and `inverse[tok * top_k + r] = slot`.
/// Workgroup: 64 threads. Shared memory: 2 KiB.
#[cube(launch_unchecked)]
fn moe_scatter_pack_kernel(
    top_ids: &Tensor<i32>,
    expert_base: &Tensor<i32>,
    blk_offs: &Tensor<i32>,
    packed: &mut Tensor<i32>,
    inverse: &mut Tensor<i32>,
    m: usize,
    e: usize,
    top_k: usize,
    num_blocks: usize,
) {
    let blk = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if blk >= num_blocks {
        terminate!();
    }
    let tx = UNIT_POS_X as usize;
    let mut sh_ids = Shared::<[i32]>::new_slice(512usize);

    let tok = blk * 64usize + tx;
    let sh_base = tx * top_k;
    if tok < m {
        let in_base = tok * top_k;
        let mut r = 0usize;
        while r < top_k {
            sh_ids[sh_base + r] = top_ids[in_base + r];
            r += 1usize;
        }
    } else {
        let sentinel = e as i32;
        let mut r = 0usize;
        while r < top_k {
            sh_ids[sh_base + r] = sentinel;
            r += 1usize;
        }
    }
    sync_cube();

    if tx < e {
        let target = tx as i32;
        let mut slot = (expert_base[tx] + blk_offs[blk * e + tx]) as usize;
        let tok_base = blk * 64usize;
        let mut j = 0usize;
        while j < 64usize {
            let cur_tok = tok_base + j;
            let j_base = j * top_k;
            let route_base = cur_tok * top_k;
            let mut r = 0usize;
            while r < top_k {
                if sh_ids[j_base + r] == target {
                    inverse[route_base + r] = slot as i32;
                    packed[slot] = cur_tok as i32;
                    slot += 1usize;
                }
                r += 1usize;
            }
            j += 1usize;
        }
    }
}

fn moe_route_and_pack_meta(
    logits: &TensorSpec,
    _bias: &TensorSpec,
    _valid_f: &TensorSpec,
    _pad_rows: &usize,
    top_k: &usize,
) -> (TensorSpec, TensorSpec, TensorSpec, TensorSpec, TensorSpec) {
    let m = logits.shape[0];
    let e = logits.shape[1];
    let k = *top_k;
    let (tiles, width) = moe_tile_geometry_topk(m, e, k);
    (
        TensorSpec::new(Shape::new([m, k]), DType::I32),
        TensorSpec::new(Shape::new([e]), DType::F32),
        TensorSpec::new(Shape::new([tiles, width]), DType::I32),
        TensorSpec::new(Shape::new([tiles]), DType::I32),
        TensorSpec::new(Shape::new([k * m]), DType::I32),
    )
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraMoeRouteExt: Backend {
    #[allow(clippy::type_complexity)]
    #[fusion(meta = moe_route_and_pack_meta)]
    fn moe_route_and_pack(
        logits: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        valid_f: FloatTensor<Self>,
        pad_rows: usize,
        top_k: usize,
    ) -> (
        IntTensor<Self>,
        FloatTensor<Self>,
        IntTensor<Self>,
        IntTensor<Self>,
        IntTensor<Self>,
    );
}

impl<B: KoraMoeRouteExt, C: CheckpointStrategy> KoraMoeRouteExt for Autodiff<B, C> {
    fn moe_route_and_pack(
        logits: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        valid_f: FloatTensor<Self>,
        pad_rows: usize,
        top_k: usize,
    ) -> (
        IntTensor<Self>,
        FloatTensor<Self>,
        IntTensor<Self>,
        IntTensor<Self>,
        IntTensor<Self>,
    ) {
        let (top_ids, counts, packed, owners, inverse) = B::moe_route_and_pack(
            logits.into_primitive(),
            bias.into_primitive(),
            valid_f.into_primitive(),
            pad_rows,
            top_k,
        );
        (
            top_ids,
            <Self as AutodiffBackend>::from_inner(counts),
            packed,
            owners,
            inverse,
        )
    }
}

impl KoraMoeRouteExt for CubeBackend {
    fn moe_route_and_pack(
        logits: CubeTensor,
        bias: CubeTensor,
        valid_f: CubeTensor,
        pad_rows: usize,
        top_k: usize,
    ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        let logits = into_contiguous(logits);
        let bias = into_contiguous(bias);
        let valid_f = into_contiguous(valid_f);
        let [m, e] = logits.meta.shape.dims::<2>();
        let [vb, vt] = valid_f.meta.shape.dims::<2>();
        assert!(m >= 1, "moe_route_and_pack_topk_cube requires M >= 1");
        assert!(
            (1..=MAX_MOE_TOP_K).contains(&top_k),
            "moe_route_and_pack_topk_cube supports 1..={MAX_MOE_TOP_K} top_k, got {top_k}"
        );
        assert!(
            (top_k..=MAX_MOE_EXPERTS).contains(&e),
            "moe_route_and_pack_topk_cube supports {top_k}..={MAX_MOE_EXPERTS} experts, got {e}"
        );
        assert_eq!(bias.meta.shape.dims::<1>(), [e]);
        assert_eq!(vb * vt, m);
        assert!(
            pad_rows >= 1,
            "moe_route_and_pack_topk_cube requires pad_rows >= 1"
        );
        assert_eq!(
            (logits.dtype, bias.dtype, valid_f.dtype),
            (DType::F32, DType::F32, DType::F32)
        );
        let n_routes = top_k
            .checked_mul(m)
            .expect("moe_route_and_pack_topk_cube: route count overflow");
        assert!(
            m <= i32::MAX as usize && n_routes <= i32::MAX as usize,
            "moe_route_and_pack_topk_cube: M={m} top_k={top_k} exceeds i32::MAX"
        );

        let (tiles, width) = moe_tile_geometry_topk(m, e, top_k);
        let total_slots = tiles * width;
        let num_blocks = m.div_ceil(ROUTE_BLOCK_M);

        let top_ids = alloc_i32(&logits, Shape::new([m, top_k]));
        let counts = alloc_f32(&logits, Shape::new([e]));
        let packed = alloc_i32(&logits, Shape::new([tiles, width]));
        let owners = alloc_i32(&logits, Shape::new([tiles]));
        let inverse = alloc_i32(&logits, Shape::new([n_routes]));

        let blk_counts = alloc_i32(&logits, Shape::new([num_blocks, e]));
        let blk_valid = alloc_f32(&logits, Shape::new([num_blocks, e]));
        let blk_offs = alloc_i32(&logits, Shape::new([num_blocks, e]));
        let expert_base = alloc_i32(&logits, Shape::new([e]));

        // SAFETY: all buffers are contiguous with exact validated shapes and dtypes;
        // 1 <= top_k <= 8, top_k <= E <= 64, M >= 1, pad_rows >= 1; ordered launches on the
        // same stream ensure every stage observes completed outputs of the previous stage;
        // stage 3b writes disjoint `(block, expert)` intervals without races.
        unsafe {
            moe_route_block_kernel::launch_unchecked(
                &logits.client,
                grid_1d(num_blocks),
                CubeDim::new_1d(ROUTE_BLOCK_M as u32),
                logits.clone().into_tensor_arg(),
                bias.clone().into_tensor_arg(),
                valid_f.clone().into_tensor_arg(),
                top_ids.clone().into_tensor_arg(),
                blk_counts.clone().into_tensor_arg(),
                blk_valid.clone().into_tensor_arg(),
                m,
                e,
                top_k,
                num_blocks,
            );
            moe_prefix_plan_kernel::launch_unchecked(
                &logits.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(ROUTE_BLOCK_M as u32),
                blk_counts.clone().into_tensor_arg(),
                blk_valid.clone().into_tensor_arg(),
                blk_offs.clone().into_tensor_arg(),
                counts.clone().into_tensor_arg(),
                expert_base.clone().into_tensor_arg(),
                owners.clone().into_tensor_arg(),
                num_blocks,
                e,
                width,
                tiles,
            );
            moe_init_pad_kernel::launch_unchecked(
                &logits.client,
                grid_1d(total_slots.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                packed.clone().into_tensor_arg(),
                total_slots,
                m,
                pad_rows,
            );
            moe_scatter_pack_kernel::launch_unchecked(
                &logits.client,
                grid_1d(num_blocks),
                CubeDim::new_1d(ROUTE_BLOCK_M as u32),
                top_ids.clone().into_tensor_arg(),
                expert_base.clone().into_tensor_arg(),
                blk_offs.clone().into_tensor_arg(),
                packed.clone().into_tensor_arg(),
                inverse.clone().into_tensor_arg(),
                m,
                e,
                top_k,
                num_blocks,
            );
        }

        (top_ids, counts, packed, owners, inverse)
    }
}

/// Fused non-differentiable top-k routing, valid-target histogram, and stable tile packing
/// on CubeCL GPU backends. Requires `1 <= top_k <= MAX_MOE_TOP_K` (`8`),
/// `top_k <= E <= MAX_MOE_EXPERTS` (`64`), `M >= 1`, and
/// `valid_f.dims()[0] * valid_f.dims()[1] == M`.
pub fn moe_route_and_pack_topk_cube(
    logits: BT<2>,
    bias: BT<1>,
    valid_f: BT<2>,
    pad_rows: usize,
    top_k: usize,
) -> MoePackedRoutes {
    let (top_ids, counts, packed, owners, inverse) =
        <Dispatch as KoraMoeRouteExt>::moe_route_and_pack(
            logits.into_dispatch(),
            bias.into_dispatch(),
            valid_f.into_dispatch(),
            pad_rows,
            top_k,
        );
    MoePackedRoutes {
        top_ids: BT::from_dispatch(top_ids),
        counts: BT::from_dispatch(counts),
        packed: BT::from_dispatch(packed),
        owners: BT::from_dispatch(owners),
        inverse: BT::from_dispatch(inverse),
    }
}

/// Fused non-differentiable top-2 routing, valid-target histogram, and stable tile packing
/// on CubeCL GPU backends. Requires `2 <= E <= MAX_MOE_EXPERTS` (`64`), `M >= 1`, and
/// `valid_f.dims()[0] * valid_f.dims()[1] == M`.
pub fn moe_route_and_pack_cube(
    logits: BT<2>,
    bias: BT<1>,
    valid_f: BT<2>,
    pad_rows: usize,
) -> MoePackedRoutes {
    moe_route_and_pack_topk_cube(logits, bias, valid_f, pad_rows, 2)
}

// ============================================================================
// 2. Fused Differentiable 3D Expert Weight Gather + Cast (`moe_select_weight`)
// ============================================================================

/// Forward gather + cast: `out[tile, r, c] = cast<F>(weight[owners[tile], r, c])`.
/// Uses only buffer access and dtype conversion on `F` (compatible with Vulkan `BF16` & `F16`).
#[cube(launch_unchecked)]
fn select_cast_3d_fwd_kernel<F: Float>(
    weight: &Tensor<f32>,
    owners: &Tensor<i32>,
    out: &mut Tensor<F>,
    tiles: usize,
    inner: usize,
    #[define(F)] _out_dtype: ElemType,
) {
    let total = tiles * inner;
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < total {
        let tile = idx / inner;
        let rem = idx - tile * inner;
        let expert = owners[tile] as usize;
        out[idx] = F::cast_from(weight[expert * inner + rem]);
    }
}

/// One lane per expert (one workgroup for all supported routing geometries).
/// Build exclusive boundaries once per owner slice, independent of weight size.
/// Packed owners are sorted, so positions are already physical tile indices.
/// Arbitrary public gather inputs use a stable permutation after the boundaries.
#[cube(launch_unchecked)]
fn select_segments_kernel(
    owners: &Tensor<i32>,
    plan: &mut Tensor<i32>,
    experts: usize,
    tiles: usize,
) {
    let e = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if e >= experts {
        terminate!();
    }
    let mut start = 0usize;
    let mut previous = 0i32;
    let mut sorted = 1i32;
    for t in 0..tiles {
        let owner = owners[t];
        if owner < previous {
            sorted = 0i32;
        }
        if owner < e as i32 {
            start += 1usize;
        }
        previous = owner;
    }
    plan[e] = start as i32;
    if e == 0usize {
        plan[experts] = tiles as i32;
        plan[experts + 1usize] = sorted;
    }
    if sorted == 0i32 {
        let mut dst = experts + 2usize + start;
        for t in 0..tiles {
            if owners[t] == e as i32 {
                plan[dst] = t as i32;
                dst += 1usize;
            }
        }
    }
}

/// Each workgroup owns a contiguous strip of one expert. Empty segments
/// leave the FP32 accumulator untouched. Preserve tile order and add each
/// chunk's sum once, just as separate gradient registrations would do.
#[cube(launch_unchecked)]
fn select_cast_3d_bwd_kernel<F: Float>(
    dy: &Tensor<F>,
    plan: &Tensor<i32>,
    d_weight: &mut Tensor<f32>,
    experts: usize,
    strips: usize,
    inner: usize,
    #[define(F)] _dy_dtype: ElemType,
) {
    let group = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let e = group / strips;
    if e >= experts {
        terminate!();
    }
    let start = plan[e] as usize;
    let end = plan[e + 1usize] as usize;
    if start == end {
        terminate!();
    }
    let rem = (group - e * strips) * CUBE_DIM_X as usize + UNIT_POS_X as usize;
    if rem < inner {
        let mut acc = 0.0f32;
        if plan[experts + 1usize] != 0i32 {
            for tile in start..end {
                acc += f32::cast_from(dy[tile * inner + rem]);
            }
        } else {
            for pos in start..end {
                let tile = plan[experts + 2usize + pos] as usize;
                acc += f32::cast_from(dy[tile * inner + rem]);
            }
        }
        let idx = e * inner + rem;
        d_weight[idx] += acc;
    }
}

fn select_cast_3d_fwd_meta(
    weight: &TensorSpec,
    owners: &TensorSpec,
    out_dtype: &FloatDType,
) -> TensorSpec {
    TensorSpec::new(
        Shape::new([owners.shape[0], weight.shape[1], weight.shape[2]]),
        DType::from(*out_dtype),
    )
}

fn select_cast_3d_bwd_meta(
    _dy: &TensorSpec,
    _owners: &TensorSpec,
    accumulator: &TensorSpec,
) -> TensorSpec {
    accumulator.clone()
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraMoeSelectExt: Backend {
    #[fusion(meta = select_cast_3d_fwd_meta)]
    fn select_cast_3d_fwd(
        weight: FloatTensor<Self>,
        owners: IntTensor<Self>,
        out_dtype: FloatDType,
    ) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraMoeSelectBwdExt: Backend {
    #[fusion(meta = select_cast_3d_bwd_meta)]
    fn select_cast_3d_bwd(
        dy: FloatTensor<Self>,
        owners: IntTensor<Self>,
        accumulator: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

#[derive(Debug)]
struct SelectCast3dGrad;

impl<B: KoraMoeSelectBwdExt> Backward<B, 1> for SelectCast3dGrad {
    // Keep a handle to the master parameter so all slices sharing its node
    // can take and return the same gradient via Burn's public Gradients API.
    type State = (IntTensor<B>, FloatTensor<Autodiff<B>>);

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let dy = grads.consume::<B>(&ops.node);
        let (owners, weight) = ops.state;
        let [pw] = ops.parents;
        if let Some(node) = pw {
            let accumulator = grads.remove::<B>(&weight).unwrap_or_else(|| {
                B::float_zeros(weight.shape(), &weight.device(), FloatDType::F32)
            });
            let d_weight = B::select_cast_3d_bwd(dy, owners, accumulator);
            grads.register::<B>(node.id, d_weight);
        }
    }
}

impl<B: KoraMoeSelectExt + KoraMoeSelectBwdExt, C: CheckpointStrategy> KoraMoeSelectExt
    for Autodiff<B, C>
{
    fn select_cast_3d_fwd(
        weight: FloatTensor<Self>,
        owners: IntTensor<Self>,
        out_dtype: FloatDType,
    ) -> FloatTensor<Self> {
        let prep =
            <SelectCast3dGrad as Backward<B, 1>>::prepare::<C>(SelectCast3dGrad, [weight.node()])
                .compute_bound()
                .stateful();
        match prep {
            OpsKind::Tracked(op) => {
                let out =
                    B::select_cast_3d_fwd(weight.primitive().clone(), owners.clone(), out_dtype);
                op.finish((owners, weight), out)
            }
            OpsKind::UnTracked(op) => op.finish(B::select_cast_3d_fwd(
                weight.into_primitive(),
                owners,
                out_dtype,
            )),
        }
    }
}

impl KoraMoeSelectExt for CubeBackend {
    fn select_cast_3d_fwd(
        weight: CubeTensor,
        owners: CubeTensor,
        out_dtype: FloatDType,
    ) -> CubeTensor {
        let weight = into_contiguous(weight);
        let owners = into_contiguous(owners);
        let [_e, d, w] = weight.meta.shape.dims::<3>();
        let [tiles] = owners.meta.shape.dims::<1>();
        assert_eq!((weight.dtype, owners.dtype), (DType::F32, DType::I32));
        let out = alloc_float(&weight, Shape::new([tiles, d, w]), out_dtype);
        let inner = d * w;
        let total = tiles * inner;
        if total > 0 {
            // SAFETY: contiguous F32 weight, I32 owners in 0..E, and output matching out_dtype.
            unsafe {
                select_cast_3d_fwd_kernel::launch_unchecked(
                    &weight.client,
                    grid_1d(total.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    weight.clone().into_tensor_arg(),
                    owners.clone().into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    tiles,
                    inner,
                    float_elem_type(out.dtype),
                );
            }
        }
        out
    }
}

impl KoraMoeSelectBwdExt for CubeBackend {
    fn select_cast_3d_bwd(
        dy: CubeTensor,
        owners: CubeTensor,
        accumulator: CubeTensor,
    ) -> CubeTensor {
        let dy = into_contiguous(dy);
        let owners = into_contiguous(owners);
        let accumulator = into_contiguous(accumulator);
        let [tiles, d, w] = dy.meta.shape.dims::<3>();
        let [experts, rows, cols] = accumulator.meta.shape.dims::<3>();
        assert_eq!([rows, cols], [d, w]);
        assert_eq!(owners.meta.shape.dims::<1>(), [tiles]);
        assert_eq!((owners.dtype, accumulator.dtype), (DType::I32, DType::F32));
        assert!(tiles <= i32::MAX as usize);
        let inner = d * w;
        if tiles == 0 || experts == 0 || inner == 0 {
            return accumulator;
        }
        // A gradient from another use of the parameter can still be aliased.
        let d_weight = if accumulator.can_mut() {
            accumulator
        } else {
            accumulator.copy()
        };
        let plan = alloc_i32(&dy, Shape::new([experts + 2 + tiles]));
        let strips = inner.div_ceil(THREADS as usize);
        // SAFETY: owners are valid IDs from forward. The planner writes disjoint
        // segments, and each reduction lane exclusively updates one FP32 element.
        unsafe {
            select_segments_kernel::launch_unchecked(
                &dy.client,
                grid_1d(experts.div_ceil(64)),
                CubeDim::new_1d(64),
                owners.into_tensor_arg(),
                plan.clone().into_tensor_arg(),
                experts,
                tiles,
            );
            select_cast_3d_bwd_kernel::launch_unchecked(
                &dy.client,
                grid_1d(experts * strips),
                CubeDim::new_1d(THREADS),
                dy.clone().into_tensor_arg(),
                plan.into_tensor_arg(),
                d_weight.clone().into_tensor_arg(),
                experts,
                strips,
                inner,
                float_elem_type(dy.dtype),
            );
        }
        d_weight
    }
}

/// Fused 3D expert weight gather + cast (`[E, r, c] -> [tiles, r, c]` in `out_dtype`)
/// on CubeCL GPU backends, with zero-atomic FP32 backward accumulation across repeated tiles.
pub fn moe_select_weight_cube(weight: BT<3>, owners: BT<1, Int>, out_dtype: FloatDType) -> BT<3> {
    let out = <Dispatch as KoraMoeSelectExt>::select_cast_3d_fwd(
        weight.into_dispatch(),
        owners.into_dispatch(),
        out_dtype,
    );
    BT::from_dispatch(out)
}

/// Alias for [`moe_select_weight_cube`].
#[inline]
pub fn select_cast_3d_cube(weight: BT<3>, owners: BT<1, Int>, out_dtype: FloatDType) -> BT<3> {
    moe_select_weight_cube(weight, owners, out_dtype)
}

// ============================================================================
// 3. Live GPU vs Flex-CPU Parity Verification
// ============================================================================

/// Self-contained Flex-CPU reference mirroring `RoutedExperts` routing and `pack_rows`.
fn ref_route_and_pack_flex(
    logits: BT<2>,
    bias: BT<1>,
    valid_f: BT<2>,
    pad_rows: usize,
    top_k: usize,
) -> MoePackedRoutes {
    let [m, e] = logits.dims();
    let dev = logits.device();
    let mut ranked = logits.detach() + bias.reshape([1, e]);
    let e_ids = BT::<1, Int>::arange(0..e as i64, &dev).reshape([1, e]);
    let mut picked = Vec::with_capacity(top_k);
    for r in 0..top_k {
        let best = ranked.clone().argmax(1);
        if r + 1 < top_k {
            let mask = e_ids.clone().equal(best.clone());
            ranked = ranked.mask_fill(mask, f32::NEG_INFINITY);
        }
        picked.push(best);
    }
    let top_ids = if top_k == 1 {
        picked.pop().unwrap()
    } else {
        BT::cat(picked, 1)
    };

    let match_mask = top_ids
        .clone()
        .unsqueeze_dim::<3>(2)
        .equal(e_ids.reshape([1, 1, e]))
        .float();
    let counts = (match_mask.clone() * valid_f.reshape([m, 1, 1]))
        .sum_dim(1)
        .sum_dim(0)
        .reshape([e]);

    let n = top_k * m;
    let (tiles, width) = moe_tile_geometry_topk(m, e, top_k);
    const BLOCK: usize = 128;
    let blocks = n.div_ceil(BLOCK);
    let mut hits = match_mask.int().reshape([n, e]);
    if blocks * BLOCK > n {
        let pad = BT::<2, Int>::zeros([blocks * BLOCK - n, e], &dev);
        hits = BT::cat(vec![hits, pad], 0);
    }
    let hits = hits.reshape([blocks, BLOCK, e]);
    let totals = hits.clone().sum_dim(1);
    let ends = totals.clone().cumsum(0);
    let loads = ends
        .clone()
        .slice([blocks - 1..blocks, 0..1, 0..e])
        .reshape([1, e]);
    let sizes = (loads + (width - 1) as i64).div_scalar(width as i64);
    let tile_ends = sizes.clone().cumsum(1);
    let starts = (tile_ends.clone() - sizes).mul_scalar(width as i64);
    let ranks = (hits.cumsum(1) + (ends - totals))
        .reshape([blocks * BLOCK, e])
        .slice([0..n, 0..e]);
    let inverse = (ranks + starts)
        .gather(1, top_ids.clone().reshape([n, 1]))
        .reshape([n])
        - 1;

    let range = |len: usize| BT::<1, Int>::arange(0..len as i64, &dev);
    let tokens = (range(blocks).reshape([blocks, 1]).mul_scalar(BLOCK as i64)
        + range(BLOCK).reshape([1, BLOCK]))
    .reshape([blocks * BLOCK])
    .slice(0..n)
    .div_scalar(top_k as i64);
    let total_slots = tiles * width;
    let pad_idx = range(total_slots)
        .remainder_scalar(pad_rows as i64)
        .add_scalar(m as i64);
    let base_at_inv = pad_idx.clone().gather(0, inverse.clone());
    let packed = pad_idx
        .scatter(
            0,
            inverse.clone(),
            tokens - base_at_inv,
            IndexingUpdateOp::Add,
        )
        .reshape([tiles, width]);
    let owners = range(tiles)
        .reshape([tiles, 1])
        .greater_equal(tile_ends)
        .int()
        .sum_dim(1)
        .reshape([tiles])
        .clamp_max((e - 1) as i64);

    MoePackedRoutes {
        top_ids,
        counts,
        packed,
        owners,
        inverse,
    }
}

/// Live GPU vs Flex-CPU parity verifier for both fused MoE kernel families:
/// 1. `moe_route_and_pack_cube` / `moe_route_and_pack_topk_cube` bit-for-bit match on
///    `(M=320, E=12, k=2)`, `(M=512, E=16, k=2)`, skewed routes, multi-way tie-breaking,
///    extreme `-1e35` bias, `E=64`, Arena Top-4 (`E=24, M=128, k=4`), Flagship Top-4
///    (`E=48, M=96, k=4`), and Top-4 multi-way ties / extreme bias.
/// 2. `moe_select_weight_cube` forward and FP32 backward gradient parity across `F32`,
///    `F16` (including an F16 overflow-safety test mirroring
///    `repeated_tiles_accumulate_up_gradients_in_fp32`), chunked E=24 top-2/top-4 routes, unsorted owners,
///    and `BF16` when supported by the device.
pub fn verify_moe_cube_parity(device: &Device) -> Result<String, String> {
    if !crate::kernels::is_cube_device(device) {
        return Err("verify_moe_cube_parity requires a CubeCL GPU device (e.g. vulkan)".into());
    }
    let cpu = Device::flex();
    let cpu_ad = Device::flex().autodiff();
    let gpu_no_ad = device.clone().without_autodiff();
    let gpu_ad = gpu_no_ad.clone().autodiff();

    let make = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (((i.wrapping_mul(37).wrapping_add(seed * 131)) % 199) as f32 - 99.0) * scale)
            .collect()
    };

    #[allow(clippy::too_many_arguments)]
    let check_route_case = |label: &str,
                            b: usize,
                            t: usize,
                            e: usize,
                            top_k: usize,
                            logits_v: Vec<f32>,
                            bias_v: Vec<f32>,
                            valid_v: Vec<f32>,
                            pad_rows: usize,
                            gpu_dev: &Device|
     -> Result<(), String> {
        let m = b * t;
        let l_cpu = BT::<2>::from_data(TensorData::new(logits_v.clone(), [m, e]), &cpu);
        let b_cpu = BT::<1>::from_data(TensorData::new(bias_v.clone(), [e]), &cpu);
        let v_cpu = BT::<2>::from_data(TensorData::new(valid_v.clone(), [b, t]), &cpu);
        let r_ref = ref_route_and_pack_flex(l_cpu, b_cpu, v_cpu, pad_rows, top_k);

        let l_gpu = BT::<2>::from_data(TensorData::new(logits_v, [m, e]), gpu_dev);
        let b_gpu = BT::<1>::from_data(TensorData::new(bias_v, [e]), gpu_dev);
        let v_gpu = BT::<2>::from_data(TensorData::new(valid_v, [b, t]), gpu_dev);
        let r_gpu = if top_k == 2 {
            moe_route_and_pack_cube(l_gpu, b_gpu, v_gpu, pad_rows)
        } else {
            moe_route_and_pack_topk_cube(l_gpu, b_gpu, v_gpu, pad_rows, top_k)
        };

        let cmp_i32 = |field: &str, a: Vec<i32>, r: Vec<i32>| -> Result<(), String> {
            if a != r {
                let first = a
                    .iter()
                    .zip(r.iter())
                    .enumerate()
                    .find(|(_, (x, y))| x != y)
                    .map(|(idx, (x, y))| format!("first diff at [{idx}]: gpu={x} vs cpu={y}"))
                    .unwrap_or_else(|| format!("len {} vs {}", a.len(), r.len()));
                return Err(format!("{label}.{field} mismatch: {first}"));
            }
            Ok(())
        };
        let cmp_f32_exact = |field: &str, a: Vec<f32>, r: Vec<f32>| -> Result<(), String> {
            if a != r {
                let first = a
                    .iter()
                    .zip(r.iter())
                    .enumerate()
                    .find(|(_, (x, y))| x.to_bits() != y.to_bits())
                    .map(|(idx, (x, y))| format!("first diff at [{idx}]: gpu={x} vs cpu={y}"))
                    .unwrap_or_else(|| format!("len {} vs {}", a.len(), r.len()));
                return Err(format!("{label}.{field} mismatch: {first}"));
            }
            Ok(())
        };

        cmp_i32(
            "top_ids",
            r_gpu.top_ids.into_data().try_into_vec_as::<i32>().unwrap(),
            r_ref.top_ids.into_data().try_into_vec_as::<i32>().unwrap(),
        )?;
        cmp_f32_exact(
            "counts",
            r_gpu.counts.into_data().try_into_vec::<f32>().unwrap(),
            r_ref.counts.into_data().try_into_vec::<f32>().unwrap(),
        )?;
        cmp_i32(
            "packed",
            r_gpu.packed.into_data().try_into_vec_as::<i32>().unwrap(),
            r_ref.packed.into_data().try_into_vec_as::<i32>().unwrap(),
        )?;
        cmp_i32(
            "owners",
            r_gpu.owners.into_data().try_into_vec_as::<i32>().unwrap(),
            r_ref.owners.into_data().try_into_vec_as::<i32>().unwrap(),
        )?;
        cmp_i32(
            "inverse",
            r_gpu.inverse.into_data().try_into_vec_as::<i32>().unwrap(),
            r_ref.inverse.into_data().try_into_vec_as::<i32>().unwrap(),
        )?;
        Ok(())
    };

    // Part 1a: (M=320, E=12, top_k=2) on both non-autodiff and autodiff GPU devices
    let valid_320: Vec<f32> = (0..320)
        .map(|i| if i % 17 == 0 { 0.0 } else { 1.0 })
        .collect();
    check_route_case(
        "route_320x12_no_ad",
        2,
        160,
        12,
        2,
        make(320 * 12, 1, 0.02),
        make(12, 2, 0.005),
        valid_320.clone(),
        256,
        &gpu_no_ad,
    )?;
    check_route_case(
        "route_320x12_ad",
        2,
        160,
        12,
        2,
        make(320 * 12, 1, 0.02),
        make(12, 2, 0.005),
        valid_320,
        256,
        &gpu_ad,
    )?;

    // Part 1b: (M=512, E=16, top_k=2)
    let valid_512: Vec<f32> = (0..512)
        .map(|i| if i % 19 == 0 { 0.0 } else { 1.0 })
        .collect();
    check_route_case(
        "route_512x16",
        2,
        256,
        16,
        2,
        make(512 * 16, 3, 0.02),
        make(16, 4, 0.005),
        valid_512,
        256,
        &gpu_ad,
    )?;

    // Part 1c: Skewed routes (M=1024, E=16, top_k=2): expert 1 on every token, even experts empty
    {
        let (m, e) = (1024usize, 16usize);
        let mut logits = vec![-10.0f32; m * e];
        for i in 0..m {
            let other = 3 + 2 * (i % (e / 2 - 1));
            if i % 2 == 0 {
                logits[i * e + 1] = 10.0;
                logits[i * e + other] = 5.0;
            } else {
                logits[i * e + other] = 10.0;
                logits[i * e + 1] = 5.0;
            }
        }
        let valid: Vec<f32> = (0..m)
            .map(|i| if i % 13 == 0 { 0.0 } else { 1.0 })
            .collect();
        check_route_case(
            "route_skewed_1024x16",
            4,
            256,
            e,
            2,
            logits,
            vec![0.0; e],
            valid,
            256,
            &gpu_ad,
        )?;
    }

    // Part 1d: Tie-breaking + partial final block (M=258 = 4*64 + 2, E=12, top_k=2)
    {
        let (m, e) = (258usize, 12usize);
        let mut logits = vec![0.0f32; m * e];
        for i in 0..m {
            let base = i * e;
            if i < 64 {
                // All 12 scores tie at 0.0 -> must pick (0, 1).
            } else if i < 128 {
                // Expert 5 uniquely highest; experts 0, 2, 4, 7 tie for 2nd -> (5, 0).
                logits[base + 5] = 1.0;
                for idx in [0usize, 2, 4, 7] {
                    logits[base + idx] = 0.5;
                }
            } else if i < 192 {
                // Experts 3, 6, 9 tie for highest -> (3, 6).
                for idx in [3usize, 6, 9] {
                    logits[base + idx] = 2.0;
                }
            } else {
                // Expert 11 highest, all others tied at -3.0 -> (11, 0).
                for ex in 0..e {
                    logits[base + ex] = -3.0;
                }
                logits[base + 11] = 5.0;
            }
        }
        let valid: Vec<f32> = (0..m)
            .map(|i| if i % 11 == 0 { 0.0 } else { 1.0 })
            .collect();
        check_route_case(
            "route_ties_258x12",
            1,
            m,
            e,
            2,
            logits,
            vec![0.0; e],
            valid,
            256,
            &gpu_ad,
        )?;
    }

    // Part 1e: Extreme -1e35 bias (M=257, E=12, top_k=2)
    check_route_case(
        "route_extreme_bias_257x12",
        1,
        257,
        12,
        2,
        vec![0.0f32; 257 * 12],
        vec![-1e35f32; 12],
        vec![1.0f32; 257],
        256,
        &gpu_ad,
    )?;

    // Part 1f: Max supported expert count boundary (M=130, E=64, top_k=2)
    check_route_case(
        "route_max_experts_130x64",
        2,
        65,
        MAX_MOE_EXPERTS,
        2,
        make(130 * MAX_MOE_EXPERTS, 5, 0.02),
        make(MAX_MOE_EXPERTS, 6, 0.005),
        vec![1.0f32; 130],
        256,
        &gpu_ad,
    )?;

    // Part 1g: Arena Top-4 (E=24, M=128, top_k=4)
    {
        let valid_128: Vec<f32> = (0..128)
            .map(|i| if i % 13 == 0 { 0.0 } else { 1.0 })
            .collect();
        check_route_case(
            "route_arena_top4_128x24",
            2,
            64,
            24,
            4,
            make(128 * 24, 7, 0.02),
            make(24, 8, 0.005),
            valid_128,
            256,
            &gpu_ad,
        )?;
    }

    // Part 1h: Flagship Top-4 (E=48, M=96, top_k=4, partial second block)
    {
        let valid_96: Vec<f32> = (0..96)
            .map(|i| if i % 11 == 0 { 0.0 } else { 1.0 })
            .collect();
        check_route_case(
            "route_flagship_top4_96x48",
            3,
            32,
            48,
            4,
            make(96 * 48, 9, 0.02),
            make(48, 10, 0.005),
            valid_96,
            256,
            &gpu_ad,
        )?;
    }

    // Part 1i: Top-4 multi-way ties + extreme -1e35 bias + partial final block (M=130, E=24, top_k=4)
    {
        let (m, e) = (130usize, 24usize);
        let mut logits = vec![0.0f32; m * e];
        for i in 0..m {
            let base = i * e;
            if i < 64 {
                // All 24 scores tie at 0.0 (plus -1e35 bias) -> must pick (0, 1, 2, 3).
            } else {
                // Experts 7, 13, 19 tie for top; 2, 5, 11 tie next -> (7, 13, 19, 2).
                for idx in [7usize, 13, 19] {
                    logits[base + idx] = 2.0;
                }
                for idx in [2usize, 5, 11] {
                    logits[base + idx] = 1.0;
                }
            }
        }
        let valid: Vec<f32> = (0..m).map(|i| if i % 9 == 0 { 0.0 } else { 1.0 }).collect();
        check_route_case(
            "route_top4_ties_130x24",
            1,
            m,
            e,
            4,
            logits,
            vec![0.0; e],
            valid.clone(),
            256,
            &gpu_ad,
        )?;
        check_route_case(
            "route_top4_extreme_bias_130x24",
            1,
            m,
            e,
            4,
            vec![0.0f32; m * e],
            vec![-1e35f32; e],
            valid,
            256,
            &gpu_ad,
        )?;
    }

    // Part 2: moe_select_weight_cube forward + FP32 backward parity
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
            if diff > tol {
                return Err(format!(
                    "{label}[{idx}] max_abs={diff:e} > {tol:e} (gpu={va} cpu={vr})"
                ));
            }
        }
        Ok(mx)
    };

    let check_select_case = |label: &str,
                             e: usize,
                             d: usize,
                             w: usize,
                             owners_v: Vec<i32>,
                             out_dtype: FloatDType,
                             tol_fwd: f32,
                             tol_bwd: f32|
     -> Result<(f32, f32), String> {
        let tiles = owners_v.len();
        let rows_per_tile = 8usize;
        let w_vals = make(e * d * w, 11, 0.01);
        let x_vals = make(tiles * rows_per_tile * d, 12, 0.01);
        let g_vals = make(tiles * rows_per_tile * w, 13, 0.01);

        // Flex CPU reference: weight.select(0, owners).cast(out_dtype) + matmul backward
        let w_cpu =
            BT::<3>::from_data(TensorData::new(w_vals.clone(), [e, d, w]), &cpu_ad).require_grad();
        let o_cpu = BT::<1, Int>::from_data(TensorData::new(owners_v.clone(), [tiles]), &cpu_ad);
        let x_cpu = BT::<3>::from_data(
            TensorData::new(x_vals.clone(), [tiles, rows_per_tile, d]),
            &cpu_ad,
        );
        let g_cpu_t = BT::<3>::from_data(
            TensorData::new(g_vals.clone(), [tiles, rows_per_tile, w]),
            &cpu_ad,
        );
        let sel_cpu = w_cpu.clone().select(0, o_cpu).cast(out_dtype);
        let y_cpu = x_cpu
            .cast(out_dtype)
            .matmul(sel_cpu.clone())
            .cast(FloatDType::F32);
        let grads_cpu = (y_cpu * g_cpu_t).sum().backward();
        let dw_cpu = w_cpu
            .grad(&grads_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let sel_cpu_v = sel_cpu
            .cast(FloatDType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();

        // CubeCL GPU fused select + cast + zero-atomic FP32 backward
        let w_gpu = BT::<3>::from_data(TensorData::new(w_vals, [e, d, w]), &gpu_ad).require_grad();
        let o_gpu = BT::<1, Int>::from_data(TensorData::new(owners_v, [tiles]), &gpu_ad);
        let x_gpu = BT::<3>::from_data(TensorData::new(x_vals, [tiles, rows_per_tile, d]), &gpu_ad);
        let g_gpu_t =
            BT::<3>::from_data(TensorData::new(g_vals, [tiles, rows_per_tile, w]), &gpu_ad);
        let sel_gpu = moe_select_weight_cube(w_gpu.clone(), o_gpu, out_dtype);
        let y_gpu = x_gpu
            .cast(out_dtype)
            .matmul(sel_gpu.clone())
            .cast(FloatDType::F32);
        let grads_gpu = (y_gpu * g_gpu_t).sum().backward();
        let dw_gpu = w_gpu
            .grad(&grads_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let sel_gpu_v = sel_gpu
            .cast(FloatDType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();

        let err_fwd = max_abs_diff(&format!("{label}.fwd"), &sel_gpu_v, &sel_cpu_v, tol_fwd)?;
        let err_bwd = max_abs_diff(&format!("{label}.dw"), &dw_gpu, &dw_cpu, tol_bwd)?;
        Ok((err_fwd, err_bwd))
    };

    // Repeated owners + empty experts (1, 4, 8) + tail clamped to E - 1 = 11
    let owners_21 = vec![
        0i32, 0, 0, 2, 2, 3, 5, 5, 5, 5, 6, 7, 9, 9, 10, 11, 11, 11, 11, 11, 11,
    ];
    let (f32_fwd, f32_bwd) = check_select_case(
        "select_f32_21",
        12,
        32,
        48,
        owners_21.clone(),
        FloatDType::F32,
        1e-5,
        1e-5,
    )?;
    let (f16_fwd, f16_bwd) = check_select_case(
        "select_f16_21",
        12,
        32,
        48,
        owners_21,
        FloatDType::F16,
        1e-3,
        1e-3,
    )?;

    // Unsorted public gather inputs must still accumulate in stable tile order.
    let owners_300: Vec<i32> = (0..300).map(|i| (i * 5) % 12).collect();
    let (chunk_fwd, chunk_bwd) = check_select_case(
        "select_f32_300tiles",
        12,
        8,
        8,
        owners_300,
        FloatDType::F32,
        1e-5,
        1e-5,
    )?;

    // Actual Flagship packing and slice boundaries, with a small non-aligned
    // weight plane to exercise both full and partial strips. Every active
    // expert crosses a chunk boundary, and most experts are absent entirely.
    for top_k in [2usize, 4] {
        let (m, e, d, w) = (16_384usize, 24usize, 17usize, 19usize);
        let (tiles, width) = moe_tile_geometry_topk(m, e, top_k);
        let batch = m / width;
        let active = &[1usize, 7, 13, 19][..top_k];
        let mut bias = vec![0.0f32; e];
        let mut expected = Vec::with_capacity(tiles);
        for &expert in active {
            bias[expert] = 1.0;
            expected.extend(std::iter::repeat_n(expert as i32, m.div_ceil(width)));
        }
        expected.resize(tiles, (e - 1) as i32);
        let owners = moe_route_and_pack_topk_cube(
            BT::zeros([m, e], &gpu_ad),
            BT::from_data(TensorData::new(bias, [e]), &gpu_ad),
            BT::ones([4, m / 4], &gpu_ad),
            256,
            top_k,
        )
        .owners;
        if owners.clone().into_data().try_into_vec_as::<i32>().unwrap() != expected {
            return Err(format!("select_e24_k{top_k}: incorrect packed owners"));
        }
        let weights = TensorData::new(make(e * d * w, 51, 1.0 / 128.0), [e, d, w]);
        // All contributions are representable even in BF16. Sums exceed
        // F16 range, and vary per tile so a wrong slice offset is visible.
        let seed = TensorData::new(
            make(tiles * d * w, 52, 32.0)
                .into_iter()
                .map(|v| v + 4096.0)
                .collect::<Vec<_>>(),
            [tiles, d, w],
        );
        let master_cpu = BT::<3>::from_data(weights.clone(), &cpu_ad).require_grad();
        let indices = BT::from_data(TensorData::new(expected, [tiles]), &cpu_ad);
        let sel = master_cpu.clone().select(0, indices);
        let grads = (sel.clone() * BT::<3>::from_data(seed.clone(), &cpu_ad))
            .sum()
            .backward();
        let ref_dw = master_cpu
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let ref_sel = sel.into_data().try_into_vec::<f32>().unwrap();
        for dtype in [FloatDType::F32, FloatDType::F16, FloatDType::BF16] {
            if dtype == FloatDType::BF16 && !device.supports_dtype(dtype) {
                continue;
            }
            let master = BT::<3>::from_data(weights.clone(), &gpu_ad).require_grad();
            let chunks = (0..tiles)
                .step_by(batch)
                .map(|start| {
                    let slice = owners.clone().slice(start..(start + batch).min(tiles));
                    moe_select_weight_cube(master.clone(), slice, dtype)
                })
                .collect();
            let sel = BT::cat(chunks, 0).cast(FloatDType::F32);
            let grads = (sel.clone() * BT::<3>::from_data(seed.clone(), &gpu_ad))
                .sum()
                .backward();
            let dw = master
                .grad(&grads)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            let label = format!("select_e24_k{top_k}_{dtype:?}");
            max_abs_diff(&format!("{label}.dw"), &dw, &ref_dw, 0.0)?;
            max_abs_diff(
                &format!("{label}.fwd"),
                &sel.into_data().try_into_vec::<f32>().unwrap(),
                &ref_sel,
                0.0,
            )?;
        }
    }

    // F16 overflow-safety check mirroring `repeated_tiles_accumulate_up_gradients_in_fp32`:
    // 9 tiles owned by expert 0 each contribute 64 * 160 = 10240.0 (exact in F16);
    // total 9 * 10240 = 92160.0 exceeds F16 max (65504) and must accumulate exactly in FP32.
    {
        let (e, d, w, tiles, rows_per_tile) = (12usize, 4usize, 1usize, 10usize, 64usize);
        let owners_ovf = vec![0i32, 0, 0, 0, 0, 0, 0, 0, 0, 11];
        let mut g_vals = vec![160.0f32; tiles * rows_per_tile * w];
        for v in &mut g_vals[(tiles - 1) * rows_per_tile * w..] {
            *v = 0.0;
        }
        let w_gpu = BT::<3>::full([e, d, w], 0.25f32, &gpu_ad).require_grad();
        let o_gpu = BT::<1, Int>::from_data(TensorData::new(owners_ovf, [tiles]), &gpu_ad);
        let x_gpu = BT::<3>::ones([tiles, rows_per_tile, d], &gpu_ad);
        let g_gpu = BT::<3>::from_data(TensorData::new(g_vals, [tiles, rows_per_tile, w]), &gpu_ad);
        let sel_gpu = moe_select_weight_cube(w_gpu.clone(), o_gpu, FloatDType::F16);
        let y_gpu = x_gpu
            .cast(FloatDType::F16)
            .matmul(sel_gpu)
            .cast(FloatDType::F32);
        let grads = (y_gpu * g_gpu).sum().backward();
        let du = w_gpu
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let expected_e0 = 9.0f32 * (rows_per_tile as f32) * 160.0f32;
        for (idx, &v) in du[..d].iter().enumerate() {
            if v != expected_e0 {
                return Err(format!(
                    "select_f16_overflow.dw[0,{idx},0] expected exact {expected_e0}, got {v}"
                ));
            }
        }
        for (idx, &v) in du[d..].iter().enumerate() {
            if v != 0.0 {
                return Err(format!(
                    "select_f16_overflow.dw[{}] expected 0.0, got {v}",
                    d + idx
                ));
            }
        }
    }

    let bf16_note = if device.supports_dtype(FloatDType::BF16) {
        let owners_bf16 = vec![0i32, 0, 1, 3, 3, 3, 7, 11, 11];
        let (bf_fwd, bf_bwd) = check_select_case(
            "select_bf16_9",
            12,
            16,
            16,
            owners_bf16,
            FloatDType::BF16,
            1e-3,
            1e-2,
        )?;
        format!(" bf16(fwd={bf_fwd:.2e},dw={bf_bwd:.2e})")
    } else {
        " bf16(skipped)".into()
    };

    Ok(format!(
        "PASS moe_route_and_pack_topk_cube(6 top2 + 4 top4 cases bit-exact) + moe_select_weight_cube(f32 fwd={f32_fwd:.2e} dw={f32_bwd:.2e}, f16 fwd={f16_fwd:.2e} dw={f16_bwd:.2e}, chunked_e24_top2_top4=exact, unsorted300 fwd={chunk_fwd:.2e} dw={chunk_bwd:.2e}, f16_fp32_overflow=exact 92160.0{bf16_note})"
    ))
}
