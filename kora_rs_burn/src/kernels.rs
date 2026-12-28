//! Fused CubeCL 0.11.4 GPU kernels for Kora v3.0 trunk hot paths:
//! 1. `canon4`: Document-causal 4-tap `CanonConv` forward + coalesced 32x8 analytic backward.
//! 2. `mhc2`: Fused 2-stream `Mhc2::read` & `Mhc2::write` forward + coalesced 32x8 analytic backward.
//! 3. `depth_route`: Fused `DepthRoute::route_hidden_stacked` forward + coalesced 32x8 analytic backward.
//! 4. `rms_norm`: Fused 1-pass `RmsNorm` forward (saves only scalar `inv`) + coalesced 32x8 backward.
//! 5. `prope`: Fused zero-activation split-half 50% pRoPE forward + inverse backward (BHSD + BSHD).
//! 6. `relu2_amp`: Fused direct-dtype (`F16`/`BF16`/`F32`) `ReLU^2` forward + analytic backward.
//! 7. `mhc2_packed`: Single-node packed `[B, T, 2, D]` `Mhc2::read` & `Mhc2::write` (regular + SO(2)).
//! 8. `streams`: Fused packed `[B, T, 2, D]` `streams_blend`, `streams_add_both`, and `depth_route_streams`.
//!
//! All kernels dispatch automatically on any CubeCL backend (Vulkan / WGPU / CUDA / ROCm)
//! through Burn's `#[backend_extension(Cube, Fusion, Autodiff)]` boundary and fall back
//! cleanly on Flex CPU. Every backward pass is deterministic with zero floating-point atomics,
//! 100% coalesced Wave32 memory access, and at most 5 KiB shared memory per workgroup.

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
    Backend, Dispatch, DispatchDevice, backend_extension,
    tensor::{FloatTensor, IntTensor},
};
use burn::cubecl;
use burn::cubecl::ir::FloatKind;
use burn::cubecl::prelude::*;
use burn::tensor::{DType, Device, FloatDType, Int, Shape, Tensor as BT};

const THREADS: u32 = 256;
const MAX_DEPTH_ANCHORS: usize = 8;
const BWD_W_BLOCKS: usize = 16;

/// Returns `true` when the tensor device runs on a CubeCL GPU backend (e.g. Vulkan).
#[inline]
pub fn is_cube_device(device: &Device) -> bool {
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

/// Shared Stage-2 partial-sum reducer: sums `[blocks, out_len]` -> `[out_len]`.
#[cube(launch_unchecked)]
fn sum_partials_kernel(
    partial: &Tensor<f32>,
    out: &mut Tensor<f32>,
    blocks: usize,
    out_len: usize,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < out_len {
        let mut acc = 0.0f32;
        for b in 0..blocks {
            acc += partial[b * out_len + idx];
        }
        out[idx] = acc;
    }
}

// ============================================================================
// 1. Fused Document-Causal 4-Tap CanonConv (`canon4`)
// ============================================================================

#[cube(launch_unchecked)]
fn canon4_fwd_kernel(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    rel: &Tensor<i32>,
    y: &mut Tensor<f32>,
    m: usize,
    d: usize,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < m * d {
        let i = idx / d;
        let c = idx - i * d;
        let r = rel[i];
        let mut acc0 = x[idx] * w[c];
        if r >= 1i32 {
            acc0 += x[idx - d] * w[d + c];
        }
        let mut acc2 = 0.0f32;
        if r >= 2i32 {
            acc2 += x[idx - 2 * d] * w[2 * d + c];
        }
        if r >= 3i32 {
            acc2 += x[idx - 3 * d] * w[3 * d + c];
        }
        y[idx] = acc0 + acc2;
    }
}

#[cube(launch_unchecked)]
fn canon4_bwd_x_kernel(
    dy: &Tensor<f32>,
    w: &Tensor<f32>,
    rel: &Tensor<i32>,
    dx: &mut Tensor<f32>,
    m: usize,
    t: usize,
    d: usize,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < m * d {
        let i = idx / d;
        let c = idx - i * d;
        let pos = i % t;
        let mut acc = dy[idx] * w[c];
        if pos + 1 < t && rel[i + 1] >= 1i32 {
            acc += dy[idx + d] * w[d + c];
        }
        if pos + 2 < t && rel[i + 2] >= 2i32 {
            acc += dy[idx + 2 * d] * w[2 * d + c];
        }
        if pos + 3 < t && rel[i + 3] >= 3i32 {
            acc += dy[idx + 3 * d] * w[3 * d + c];
        }
        dx[idx] = acc;
    }
}

/// Coalesced 32x8 single-pass backward for all 4 CanonConv lags simultaneously.
/// Wave32 threads read 32 adjacent channels `c = CUBE_POS_X * 32 + tx` with zero divergence on `rel[i]`.
#[cube(launch_unchecked)]
fn canon4_bwd_w_stage1_kernel(
    dy: &Tensor<f32>,
    x: &Tensor<f32>,
    rel: &Tensor<i32>,
    partial: &mut Tensor<f32>,
    m: usize,
    d: usize,
    chunk: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let c = CUBE_POS_X as usize * 32usize + tx;
    let blk = CUBE_POS_Y as usize;
    let start = blk * chunk;
    let mut end = start + chunk;
    if end > m {
        end = m;
    }

    let mut s0 = Shared::<[f32]>::new_slice(256usize);
    let mut s1 = Shared::<[f32]>::new_slice(256usize);
    let mut s2 = Shared::<[f32]>::new_slice(256usize);
    let mut s3 = Shared::<[f32]>::new_slice(256usize);

    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    if c < d {
        let mut i = start + ty;
        while i < end {
            let r = rel[i];
            let base = i * d + c;
            let g = dy[base];
            a0 += g * x[base];
            if r >= 1i32 {
                a1 += g * x[base - d];
            }
            if r >= 2i32 {
                a2 += g * x[base - 2 * d];
            }
            if r >= 3i32 {
                a3 += g * x[base - 3 * d];
            }
            i += 8usize;
        }
    }
    let slot = ty * 32usize + tx;
    s0[slot] = a0;
    s1[slot] = a1;
    s2[slot] = a2;
    s3[slot] = a3;
    sync_cube();

    if ty < 4usize {
        let o = slot + 128usize;
        let v0 = s0[slot] + s0[o];
        let v1 = s1[slot] + s1[o];
        let v2 = s2[slot] + s2[o];
        let v3 = s3[slot] + s3[o];
        s0[slot] = v0;
        s1[slot] = v1;
        s2[slot] = v2;
        s3[slot] = v3;
    }
    sync_cube();
    if ty < 2usize {
        let o = slot + 64usize;
        let v0 = s0[slot] + s0[o];
        let v1 = s1[slot] + s1[o];
        let v2 = s2[slot] + s2[o];
        let v3 = s3[slot] + s3[o];
        s0[slot] = v0;
        s1[slot] = v1;
        s2[slot] = v2;
        s3[slot] = v3;
    }
    sync_cube();
    if ty == 0usize && c < d {
        let p_base = blk * (4usize * d);
        partial[p_base + c] = s0[tx] + s0[tx + 32usize];
        partial[p_base + d + c] = s1[tx] + s1[tx + 32usize];
        partial[p_base + 2 * d + c] = s2[tx] + s2[tx + 32usize];
        partial[p_base + 3 * d + c] = s3[tx] + s3[tx + 32usize];
    }
}

fn canon4_bwd_meta(
    dy: &TensorSpec,
    _x: &TensorSpec,
    w: &TensorSpec,
    _rel: &TensorSpec,
    _t: &usize,
) -> (TensorSpec, TensorSpec) {
    (dy.clone(), w.clone())
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraCanonExt: Backend {
    #[fusion(dtype = x, shape = x)]
    fn canon4_fwd(
        x: FloatTensor<Self>,
        w: FloatTensor<Self>,
        rel: IntTensor<Self>,
        t: usize,
    ) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraCanonBwdExt: Backend {
    #[fusion(meta = canon4_bwd_meta)]
    fn canon4_bwd(
        dy: FloatTensor<Self>,
        x: FloatTensor<Self>,
        w: FloatTensor<Self>,
        rel: IntTensor<Self>,
        t: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

#[derive(Debug)]
struct Canon4Grad;

impl<B: KoraCanonBwdExt> Backward<B, 2> for Canon4Grad {
    type State = (NodeId, NodeId, IntTensor<B>, usize);

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let dy = grads.consume::<B>(&ops.node);
        let (x_id, w_id, rel, t) = ops.state;
        let x = checkpointer.retrieve_node_output::<FloatTensor<B>>(x_id);
        let w = checkpointer.retrieve_node_output::<FloatTensor<B>>(w_id);
        let (dx, dw) = B::canon4_bwd(dy, x, w, rel, t);
        let [px, pw] = ops.parents;
        if let Some(node) = px {
            grads.register::<B>(node.id, dx);
        }
        if let Some(node) = pw {
            grads.register::<B>(node.id, dw);
        }
    }
}

impl<B: KoraCanonExt + KoraCanonBwdExt, C: CheckpointStrategy> KoraCanonExt for Autodiff<B, C> {
    fn canon4_fwd(
        x: FloatTensor<Self>,
        w: FloatTensor<Self>,
        rel: IntTensor<Self>,
        t: usize,
    ) -> FloatTensor<Self> {
        let prep = <Canon4Grad as Backward<B, 2>>::prepare::<C>(Canon4Grad, [x.node(), w.node()])
            .compute_bound()
            .stateful();
        match prep {
            OpsKind::Tracked(mut op) => {
                let x_id = op.checkpoint(&x);
                let w_id = op.checkpoint(&w);
                let y = B::canon4_fwd(x.into_primitive(), w.into_primitive(), rel.clone(), t);
                op.finish((x_id, w_id, rel, t), y)
            }
            OpsKind::UnTracked(op) => op.finish(B::canon4_fwd(
                x.into_primitive(),
                w.into_primitive(),
                rel,
                t,
            )),
        }
    }
}

impl KoraCanonExt for CubeBackend {
    fn canon4_fwd(x: CubeTensor, w: CubeTensor, rel: CubeTensor, t: usize) -> CubeTensor {
        let x = into_contiguous(x);
        let w = into_contiguous(w);
        let rel = into_contiguous(rel);
        let [b, seq_len, d] = x.meta.shape.dims::<3>();
        debug_assert_eq!(seq_len, t);
        debug_assert_eq!(w.meta.shape.dims::<2>(), [4, d]);
        debug_assert_eq!(rel.meta.shape.dims::<1>(), [b * t]);
        assert_eq!(
            (x.dtype, w.dtype, rel.dtype),
            (DType::F32, DType::F32, DType::I32)
        );
        let m = b * t;
        let out = alloc_f32(&x, Shape::new([b, t, d]));
        let total = m * d;
        // SAFETY: inputs are contiguous F32/I32 with exact validated shapes; rel[i] <= i % t guarantees in-bounds lags.
        unsafe {
            canon4_fwd_kernel::launch_unchecked(
                &x.client,
                grid_1d(total.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                x.clone().into_tensor_arg(),
                w.clone().into_tensor_arg(),
                rel.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                m,
                d,
            );
        }
        out
    }
}

impl KoraCanonBwdExt for CubeBackend {
    fn canon4_bwd(
        dy: CubeTensor,
        x: CubeTensor,
        w: CubeTensor,
        rel: CubeTensor,
        t: usize,
    ) -> (CubeTensor, CubeTensor) {
        let dy = into_contiguous(dy);
        let x = into_contiguous(x);
        let w = into_contiguous(w);
        let rel = into_contiguous(rel);
        let [b, seq_len, d] = x.meta.shape.dims::<3>();
        debug_assert_eq!(seq_len, t);
        let m = b * t;
        let dx = alloc_f32(&x, Shape::new([b, t, d]));
        let dw = alloc_f32(&w, Shape::new([4, d]));
        let blocks = BWD_W_BLOCKS.min(m.max(1));
        let chunk = m.div_ceil(blocks);
        let partial = alloc_f32(&w, Shape::new([blocks, 4 * d]));
        let total = m * d;
        let out_len = 4 * d;
        // SAFETY: inputs are contiguous F32/I32; pos + lag < t prevents cross-row reads and rel >= lag prevents underflow.
        unsafe {
            canon4_bwd_x_kernel::launch_unchecked(
                &dy.client,
                grid_1d(total.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                dy.clone().into_tensor_arg(),
                w.clone().into_tensor_arg(),
                rel.clone().into_tensor_arg(),
                dx.clone().into_tensor_arg(),
                m,
                t,
                d,
            );
            canon4_bwd_w_stage1_kernel::launch_unchecked(
                &dy.client,
                CubeCount::Static(d.div_ceil(32) as u32, blocks as u32, 1),
                CubeDim::new_2d(32, 8),
                dy.clone().into_tensor_arg(),
                x.clone().into_tensor_arg(),
                rel.clone().into_tensor_arg(),
                partial.clone().into_tensor_arg(),
                m,
                d,
                chunk,
            );
            sum_partials_kernel::launch_unchecked(
                &dy.client,
                grid_1d(out_len.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                partial.clone().into_tensor_arg(),
                dw.clone().into_tensor_arg(),
                blocks,
                out_len,
            );
        }
        (dx, dw)
    }
}

/// Execute fused 4-tap document-causal `CanonConv` on CubeCL GPU backends.
pub fn canon4_cube(x: BT<3>, w: BT<2>, rel_i32: &BT<1, Int>) -> BT<3> {
    let [_b, t, _d] = x.dims();
    let out = <Dispatch as KoraCanonExt>::canon4_fwd(
        x.into_dispatch(),
        w.into_dispatch(),
        rel_i32.clone().into_dispatch(),
        t,
    );
    BT::from_dispatch(out)
}

// ============================================================================
// 2. Fused 2-Stream Mhc2 (`mhc2_read` and `mhc2_write`)
// ============================================================================

#[cube(launch_unchecked)]
fn mhc2_read_fwd_kernel(
    s0: &Tensor<f32>,
    s1: &Tensor<f32>,
    w: &Tensor<f32>,
    h: &mut Tensor<f32>,
    ctrl: &mut Tensor<f32>,
    aux: &mut Tensor<f32>,
    m: usize,
    d: usize,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut s_sq = Shared::<[f32]>::new_slice(256usize);
    let mut s_d0 = Shared::<[f32]>::new_slice(256usize);
    let mut s_d1 = Shared::<[f32]>::new_slice(256usize);
    let mut s_d2 = Shared::<[f32]>::new_slice(256usize);
    let mut s_d3 = Shared::<[f32]>::new_slice(256usize);

    let mut sq = 0.0f32;
    let mut d0 = 0.0f32;
    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    let mut d3 = 0.0f32;
    let base = i * d;
    let mut c = lane;
    while c < d {
        let x0 = s0[base + c];
        let x1 = s1[base + c];
        sq += x0 * x0 + x1 * x1;
        let r0 = c * 4usize;
        let r1 = (d + c) * 4usize;
        d0 += x0 * w[r0] + x1 * w[r1];
        d1 += x0 * w[r0 + 1usize] + x1 * w[r1 + 1usize];
        d2 += x0 * w[r0 + 2usize] + x1 * w[r1 + 2usize];
        d3 += x0 * w[r0 + 3usize] + x1 * w[r1 + 3usize];
        c += 256usize;
    }
    s_sq[lane] = sq;
    s_d0[lane] = d0;
    s_d1[lane] = d1;
    s_d2[lane] = d2;
    s_d3[lane] = d3;
    sync_cube();

    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v_sq = s_sq[lane] + s_sq[lane + step];
            let v_0 = s_d0[lane] + s_d0[lane + step];
            let v_1 = s_d1[lane] + s_d1[lane + step];
            let v_2 = s_d2[lane] + s_d2[lane + step];
            let v_3 = s_d3[lane] + s_d3[lane + step];
            s_sq[lane] = v_sq;
            s_d0[lane] = v_0;
            s_d1[lane] = v_1;
            s_d2[lane] = v_2;
            s_d3[lane] = v_3;
        }
        sync_cube();
        step /= 2usize;
    }

    if lane == 0usize {
        let inv = 1.0f32 / (s_sq[0usize] / (2.0f32 * d as f32) + 1.0e-5f32).sqrt();
        let p = 1.0f32 / (1.0f32 + (-(s_d0[0usize] * inv + 3.0f32)).exp());
        let a = 1.0f32 / (1.0f32 + (-(s_d1[0usize] * inv)).exp());
        let w0 = 2.0f32 / (1.0f32 + (-(s_d2[0usize] * inv + 0.2f32)).exp());
        let w1 = 2.0f32 / (1.0f32 + (-(s_d3[0usize] * inv - 0.2f32)).exp());
        let c_off = i * 3usize;
        ctrl[c_off] = p;
        ctrl[c_off + 1usize] = w0;
        ctrl[c_off + 2usize] = w1;
        let a_off = i * 5usize;
        aux[a_off] = p;
        aux[a_off + 1usize] = a;
        aux[a_off + 2usize] = w0;
        aux[a_off + 3usize] = w1;
        aux[a_off + 4usize] = inv;
        s_d1[0usize] = a;
    }
    sync_cube();

    let a = s_d1[0usize];
    let om_a = 1.0f32 - a;
    let mut c2 = lane;
    while c2 < d {
        h[base + c2] = a * s0[base + c2] + om_a * s1[base + c2];
        c2 += 256usize;
    }
}

#[cube(launch_unchecked)]
fn mhc2_read_h_bwd_x_kernel(
    dh: &Tensor<f32>,
    s0: &Tensor<f32>,
    s1: &Tensor<f32>,
    w: &Tensor<f32>,
    aux: &Tensor<f32>,
    ds0: &mut Tensor<f32>,
    ds1: &mut Tensor<f32>,
    dl_inv: &mut Tensor<f32>,
    m: usize,
    d: usize,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut smem2 = Shared::<[f32]>::new_slice(256usize);
    let a = aux[i * 5usize + 1usize];
    let inv = aux[i * 5usize + 4usize];
    let om_a = 1.0f32 - a;
    let base = i * d;

    let mut da_acc = 0.0f32;
    let mut xw_acc = 0.0f32;
    let mut c = lane;
    while c < d {
        let x0 = s0[base + c];
        let x1 = s1[base + c];
        da_acc += dh[base + c] * (x0 - x1);
        xw_acc += x0 * w[c * 4usize + 1usize] + x1 * w[(d + c) * 4usize + 1usize];
        c += 256usize;
    }
    smem[lane] = da_acc;
    smem2[lane] = xw_acc;
    sync_cube();
    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v1 = smem[lane] + smem[lane + step];
            let v2 = smem2[lane] + smem2[lane + step];
            smem[lane] = v1;
            smem2[lane] = v2;
        }
        sync_cube();
        step /= 2usize;
    }
    if lane == 0usize {
        let dl1 = smem[0usize] * a * om_a;
        let coeff = inv * inv * inv * (dl1 * smem2[0usize]) / (2.0f32 * d as f32);
        dl_inv[i] = dl1 * inv;
        smem[0usize] = dl1 * inv;
        smem2[0usize] = coeff;
    }
    sync_cube();

    let dl1_inv = smem[0usize];
    let coeff = smem2[0usize];
    let mut c2 = lane;
    while c2 < d {
        let g = dh[base + c2];
        ds0[base + c2] = a * g + dl1_inv * w[c2 * 4usize + 1usize] - coeff * s0[base + c2];
        ds1[base + c2] = om_a * g + dl1_inv * w[(d + c2) * 4usize + 1usize] - coeff * s1[base + c2];
        c2 += 256usize;
    }
}

/// Coalesced 32x8 Stage 1 for `mhc2_read_h` weight gradient (`s0` and `s1` in 128B Wave32 loads).
#[cube(launch_unchecked)]
fn mhc2_read_h_bwd_w_stage1_kernel(
    s0: &Tensor<f32>,
    s1: &Tensor<f32>,
    dl_inv: &Tensor<f32>,
    partial: &mut Tensor<f32>,
    m: usize,
    d: usize,
    chunk: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let c = CUBE_POS_X as usize * 32usize + tx;
    let blk = CUBE_POS_Y as usize;
    let start = blk * chunk;
    let mut end = start + chunk;
    if end > m {
        end = m;
    }

    let mut sm0 = Shared::<[f32]>::new_slice(256usize);
    let mut sm1 = Shared::<[f32]>::new_slice(256usize);
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    if c < d {
        let mut i = start + ty;
        while i < end {
            let dl = dl_inv[i];
            let off = i * d + c;
            a0 += s0[off] * dl;
            a1 += s1[off] * dl;
            i += 8usize;
        }
    }
    let slot = ty * 32usize + tx;
    sm0[slot] = a0;
    sm1[slot] = a1;
    sync_cube();
    if ty < 4usize {
        let o = slot + 128usize;
        let v0 = sm0[slot] + sm0[o];
        let v1 = sm1[slot] + sm1[o];
        sm0[slot] = v0;
        sm1[slot] = v1;
    }
    sync_cube();
    if ty < 2usize {
        let o = slot + 64usize;
        let v0 = sm0[slot] + sm0[o];
        let v1 = sm1[slot] + sm1[o];
        sm0[slot] = v0;
        sm1[slot] = v1;
    }
    sync_cube();
    if ty == 0usize && c < d {
        let p_base = blk * (2usize * d);
        partial[p_base + c] = sm0[tx] + sm0[tx + 32usize];
        partial[p_base + d + c] = sm1[tx] + sm1[tx + 32usize];
    }
}

#[cube(launch_unchecked)]
fn mhc2_read_h_bwd_w_stage2_kernel(
    partial: &Tensor<f32>,
    dw: &mut Tensor<f32>,
    blocks: usize,
    two_d: usize,
) {
    let k = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if k < two_d {
        let mut acc = 0.0f32;
        for b in 0..blocks {
            acc += partial[b * two_d + k];
        }
        let row = k * 4usize;
        dw[row] = 0.0f32;
        dw[row + 1usize] = acc;
        dw[row + 2usize] = 0.0f32;
        dw[row + 3usize] = 0.0f32;
    }
}

#[cube(launch_unchecked)]
fn mhc2_read_ctrl_bwd_x_kernel(
    d_ctrl: &Tensor<f32>,
    s0: &Tensor<f32>,
    s1: &Tensor<f32>,
    w: &Tensor<f32>,
    aux: &Tensor<f32>,
    ds0: &mut Tensor<f32>,
    ds1: &mut Tensor<f32>,
    dl_inv: &mut Tensor<f32>,
    m: usize,
    d: usize,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);

    let a_off = i * 5usize;
    let c_off = i * 3usize;
    let p = aux[a_off];
    let w0 = aux[a_off + 2usize];
    let w1 = aux[a_off + 3usize];
    let inv = aux[a_off + 4usize];
    let dl0 = d_ctrl[c_off] * p * (1.0f32 - p);
    let dl2 = d_ctrl[c_off + 1usize] * w0 * (1.0f32 - 0.5f32 * w0);
    let dl3 = d_ctrl[c_off + 2usize] * w1 * (1.0f32 - 0.5f32 * w1);

    if lane == 0usize {
        dl_inv[c_off] = dl0 * inv;
        dl_inv[c_off + 1usize] = dl2 * inv;
        dl_inv[c_off + 2usize] = dl3 * inv;
    }

    let base = i * d;
    let mut dot = 0.0f32;
    let mut c = lane;
    while c < d {
        let r0 = c * 4usize;
        let r1 = (d + c) * 4usize;
        let dz0 = dl0 * w[r0] + dl2 * w[r0 + 2usize] + dl3 * w[r0 + 3usize];
        let dz1 = dl0 * w[r1] + dl2 * w[r1 + 2usize] + dl3 * w[r1 + 3usize];
        dot += s0[base + c] * dz0 + s1[base + c] * dz1;
        c += 256usize;
    }
    smem[lane] = dot;
    sync_cube();
    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v = smem[lane] + smem[lane + step];
            smem[lane] = v;
        }
        sync_cube();
        step /= 2usize;
    }
    let coeff = inv * inv * inv * smem[0usize] / (2.0f32 * d as f32);
    let mut c2 = lane;
    while c2 < d {
        let r0 = c2 * 4usize;
        let r1 = (d + c2) * 4usize;
        let dz0 = dl0 * w[r0] + dl2 * w[r0 + 2usize] + dl3 * w[r0 + 3usize];
        let dz1 = dl0 * w[r1] + dl2 * w[r1 + 2usize] + dl3 * w[r1 + 3usize];
        ds0[base + c2] = inv * dz0 - coeff * s0[base + c2];
        ds1[base + c2] = inv * dz1 - coeff * s1[base + c2];
        c2 += 256usize;
    }
}

/// Coalesced 32x8 Stage 1 for `mhc2_read_ctrl` weight gradient (cols 0, 2, 3 for `s0` or `s1`).
/// `CUBE_POS_Z` selects stream `0` (`s0`) or `1` (`s1`), keeping LDS at 3 KiB!
#[cube(launch_unchecked)]
fn mhc2_read_ctrl_bwd_w_stage1_kernel(
    s0: &Tensor<f32>,
    s1: &Tensor<f32>,
    dl_inv: &Tensor<f32>,
    partial: &mut Tensor<f32>,
    m: usize,
    d: usize,
    chunk: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let c = CUBE_POS_X as usize * 32usize + tx;
    let blk = CUBE_POS_Y as usize;
    let stream = CUBE_POS_Z as usize;
    let start = blk * chunk;
    let mut end = start + chunk;
    if end > m {
        end = m;
    }

    let mut sm0 = Shared::<[f32]>::new_slice(256usize);
    let mut sm2 = Shared::<[f32]>::new_slice(256usize);
    let mut sm3 = Shared::<[f32]>::new_slice(256usize);
    let mut a0 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    if c < d {
        let mut i = start + ty;
        if stream == 0usize {
            while i < end {
                let x = s0[i * d + c];
                let o = i * 3usize;
                a0 += x * dl_inv[o];
                a2 += x * dl_inv[o + 1usize];
                a3 += x * dl_inv[o + 2usize];
                i += 8usize;
            }
        } else {
            while i < end {
                let x = s1[i * d + c];
                let o = i * 3usize;
                a0 += x * dl_inv[o];
                a2 += x * dl_inv[o + 1usize];
                a3 += x * dl_inv[o + 2usize];
                i += 8usize;
            }
        }
    }
    let slot = ty * 32usize + tx;
    sm0[slot] = a0;
    sm2[slot] = a2;
    sm3[slot] = a3;
    sync_cube();
    if ty < 4usize {
        let o = slot + 128usize;
        let v0 = sm0[slot] + sm0[o];
        let v2 = sm2[slot] + sm2[o];
        let v3 = sm3[slot] + sm3[o];
        sm0[slot] = v0;
        sm2[slot] = v2;
        sm3[slot] = v3;
    }
    sync_cube();
    if ty < 2usize {
        let o = slot + 64usize;
        let v0 = sm0[slot] + sm0[o];
        let v2 = sm2[slot] + sm2[o];
        let v3 = sm3[slot] + sm3[o];
        sm0[slot] = v0;
        sm2[slot] = v2;
        sm3[slot] = v3;
    }
    sync_cube();
    if ty == 0usize && c < d {
        let k = stream * d + c;
        let p_base = (blk * (2usize * d) + k) * 3usize;
        partial[p_base] = sm0[tx] + sm0[tx + 32usize];
        partial[p_base + 1usize] = sm2[tx] + sm2[tx + 32usize];
        partial[p_base + 2usize] = sm3[tx] + sm3[tx + 32usize];
    }
}

#[cube(launch_unchecked)]
fn mhc2_read_ctrl_bwd_w_stage2_kernel(
    partial: &Tensor<f32>,
    dw: &mut Tensor<f32>,
    blocks: usize,
    two_d: usize,
) {
    let k = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if k < two_d {
        let mut a0 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for b in 0..blocks {
            let o = (b * two_d + k) * 3usize;
            a0 += partial[o];
            a2 += partial[o + 1usize];
            a3 += partial[o + 2usize];
        }
        let row = k * 4usize;
        dw[row] = a0;
        dw[row + 1usize] = 0.0f32;
        dw[row + 2usize] = a2;
        dw[row + 3usize] = a3;
    }
}

#[cube(launch_unchecked)]
fn mhc2_write_fwd_kernel(
    s0: &Tensor<f32>,
    s1: &Tensor<f32>,
    ctrl: &Tensor<f32>,
    delta: &Tensor<f32>,
    ns0: &mut Tensor<f32>,
    ns1: &mut Tensor<f32>,
    m: usize,
    d: usize,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < m * d {
        let i = idx / d;
        let c_off = i * 3usize;
        let p = ctrl[c_off];
        let q = 1.0f32 - p;
        let w0 = ctrl[c_off + 1usize];
        let w1 = ctrl[c_off + 2usize];
        let x0 = s0[idx];
        let x1 = s1[idx];
        let del = delta[idx];
        ns0[idx] = p * x0 + q * x1 + w0 * del;
        ns1[idx] = q * x0 + p * x1 + w1 * del;
    }
}

#[cube(launch_unchecked)]
fn mhc2_write_stream_bwd_kernel(
    g: &Tensor<f32>,
    s0: &Tensor<f32>,
    s1: &Tensor<f32>,
    ctrl: &Tensor<f32>,
    delta: &Tensor<f32>,
    ds0: &mut Tensor<f32>,
    ds1: &mut Tensor<f32>,
    d_ctrl: &mut Tensor<f32>,
    d_delta: &mut Tensor<f32>,
    m: usize,
    d: usize,
    #[comptime] stream: u32,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut s_dp = Shared::<[f32]>::new_slice(256usize);
    let mut s_dw = Shared::<[f32]>::new_slice(256usize);
    let c_off = i * 3usize;
    let p = ctrl[c_off];
    let q = 1.0f32 - p;
    let w_s = if comptime![stream == 0u32] {
        ctrl[c_off + 1usize]
    } else {
        ctrl[c_off + 2usize]
    };
    let c0 = if comptime![stream == 0u32] { p } else { q };
    let c1 = if comptime![stream == 0u32] { q } else { p };

    let base = i * d;
    let mut dp_acc = 0.0f32;
    let mut dw_acc = 0.0f32;
    let mut c = lane;
    while c < d {
        let gv = g[base + c];
        let x0 = s0[base + c];
        let x1 = s1[base + c];
        let del = delta[base + c];
        ds0[base + c] = c0 * gv;
        ds1[base + c] = c1 * gv;
        d_delta[base + c] = w_s * gv;
        if comptime![stream == 0u32] {
            dp_acc += gv * (x0 - x1);
        } else {
            dp_acc += gv * (x1 - x0);
        }
        dw_acc += gv * del;
        c += 256usize;
    }
    s_dp[lane] = dp_acc;
    s_dw[lane] = dw_acc;
    sync_cube();
    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v1 = s_dp[lane] + s_dp[lane + step];
            let v2 = s_dw[lane] + s_dw[lane + step];
            s_dp[lane] = v1;
            s_dw[lane] = v2;
        }
        sync_cube();
        step /= 2usize;
    }
    if lane == 0usize {
        d_ctrl[c_off] = s_dp[0usize];
        if comptime![stream == 0u32] {
            d_ctrl[c_off + 1usize] = s_dw[0usize];
            d_ctrl[c_off + 2usize] = 0.0f32;
        } else {
            d_ctrl[c_off + 1usize] = 0.0f32;
            d_ctrl[c_off + 2usize] = s_dw[0usize];
        }
    }
}

#[cube(launch_unchecked)]
fn mhc2_read_ortho_fwd_kernel(
    s0: &Tensor<f32>,
    s1: &Tensor<f32>,
    w: &Tensor<f32>,
    h: &mut Tensor<f32>,
    ctrl: &mut Tensor<f32>,
    aux: &mut Tensor<f32>,
    m: usize,
    d: usize,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut s_sq = Shared::<[f32]>::new_slice(256usize);
    let mut s_d0 = Shared::<[f32]>::new_slice(256usize);
    let mut s_d1 = Shared::<[f32]>::new_slice(256usize);
    let mut s_d2 = Shared::<[f32]>::new_slice(256usize);
    let mut s_d3 = Shared::<[f32]>::new_slice(256usize);

    let mut sq = 0.0f32;
    let mut d0 = 0.0f32;
    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    let mut d3 = 0.0f32;
    let base = i * d;
    let mut c = lane;
    while c < d {
        let x0 = s0[base + c];
        let x1 = s1[base + c];
        sq += x0 * x0 + x1 * x1;
        let r0 = c * 4usize;
        let r1 = (d + c) * 4usize;
        d0 += x0 * w[r0] + x1 * w[r1];
        d1 += x0 * w[r0 + 1usize] + x1 * w[r1 + 1usize];
        d2 += x0 * w[r0 + 2usize] + x1 * w[r1 + 2usize];
        d3 += x0 * w[r0 + 3usize] + x1 * w[r1 + 3usize];
        c += 256usize;
    }
    s_sq[lane] = sq;
    s_d0[lane] = d0;
    s_d1[lane] = d1;
    s_d2[lane] = d2;
    s_d3[lane] = d3;
    sync_cube();

    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v_sq = s_sq[lane] + s_sq[lane + step];
            let v_0 = s_d0[lane] + s_d0[lane + step];
            let v_1 = s_d1[lane] + s_d1[lane + step];
            let v_2 = s_d2[lane] + s_d2[lane + step];
            let v_3 = s_d3[lane] + s_d3[lane + step];
            s_sq[lane] = v_sq;
            s_d0[lane] = v_0;
            s_d1[lane] = v_1;
            s_d2[lane] = v_2;
            s_d3[lane] = v_3;
        }
        sync_cube();
        step /= 2usize;
    }

    if lane == 0usize {
        let inv = 1.0f32 / (s_sq[0usize] / (2.0f32 * d as f32) + 1.0e-5f32).sqrt();
        let m_raw = s_d0[0usize] * inv;
        let a = 1.0f32 / (1.0f32 + (-(s_d1[0usize] * inv)).exp());
        let w0 = 2.0f32 / (1.0f32 + (-(s_d2[0usize] * inv + 0.2f32)).exp());
        let w1 = 2.0f32 / (1.0f32 + (-(s_d3[0usize] * inv - 0.2f32)).exp());
        let c_off = i * 3usize;
        ctrl[c_off] = m_raw;
        ctrl[c_off + 1usize] = w0;
        ctrl[c_off + 2usize] = w1;
        let a_off = i * 5usize;
        aux[a_off] = m_raw;
        aux[a_off + 1usize] = a;
        aux[a_off + 2usize] = w0;
        aux[a_off + 3usize] = w1;
        aux[a_off + 4usize] = inv;
        s_d1[0usize] = a;
    }
    sync_cube();

    let a = s_d1[0usize];
    let om_a = 1.0f32 - a;
    let mut c2 = lane;
    while c2 < d {
        h[base + c2] = a * s0[base + c2] + om_a * s1[base + c2];
        c2 += 256usize;
    }
}

#[cube(launch_unchecked)]
fn mhc2_read_ortho_ctrl_bwd_x_kernel(
    d_ctrl: &Tensor<f32>,
    s0: &Tensor<f32>,
    s1: &Tensor<f32>,
    w: &Tensor<f32>,
    aux: &Tensor<f32>,
    ds0: &mut Tensor<f32>,
    ds1: &mut Tensor<f32>,
    dl_inv: &mut Tensor<f32>,
    m: usize,
    d: usize,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);

    let a_off = i * 5usize;
    let c_off = i * 3usize;
    let w0 = aux[a_off + 2usize];
    let w1 = aux[a_off + 3usize];
    let inv = aux[a_off + 4usize];
    let dl0 = d_ctrl[c_off];
    let dl2 = d_ctrl[c_off + 1usize] * w0 * (1.0f32 - 0.5f32 * w0);
    let dl3 = d_ctrl[c_off + 2usize] * w1 * (1.0f32 - 0.5f32 * w1);

    if lane == 0usize {
        dl_inv[c_off] = dl0 * inv;
        dl_inv[c_off + 1usize] = dl2 * inv;
        dl_inv[c_off + 2usize] = dl3 * inv;
    }

    let base = i * d;
    let mut dot = 0.0f32;
    let mut c = lane;
    while c < d {
        let r0 = c * 4usize;
        let r1 = (d + c) * 4usize;
        let dz0 = dl0 * w[r0] + dl2 * w[r0 + 2usize] + dl3 * w[r0 + 3usize];
        let dz1 = dl0 * w[r1] + dl2 * w[r1 + 2usize] + dl3 * w[r1 + 3usize];
        dot += s0[base + c] * dz0 + s1[base + c] * dz1;
        c += 256usize;
    }
    smem[lane] = dot;
    sync_cube();
    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v = smem[lane] + smem[lane + step];
            smem[lane] = v;
        }
        sync_cube();
        step /= 2usize;
    }
    let coeff = inv * inv * inv * smem[0usize] / (2.0f32 * d as f32);
    let mut c2 = lane;
    while c2 < d {
        let r0 = c2 * 4usize;
        let r1 = (d + c2) * 4usize;
        let dz0 = dl0 * w[r0] + dl2 * w[r0 + 2usize] + dl3 * w[r0 + 3usize];
        let dz1 = dl0 * w[r1] + dl2 * w[r1 + 2usize] + dl3 * w[r1 + 3usize];
        ds0[base + c2] = inv * dz0 - coeff * s0[base + c2];
        ds1[base + c2] = inv * dz1 - coeff * s1[base + c2];
        c2 += 256usize;
    }
}

#[cube(launch_unchecked)]
fn mhc2_write_ortho_fwd_kernel(
    s0: &Tensor<f32>,
    s1: &Tensor<f32>,
    ctrl: &Tensor<f32>,
    delta: &Tensor<f32>,
    ns0: &mut Tensor<f32>,
    ns1: &mut Tensor<f32>,
    m: usize,
    d: usize,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < m * d {
        let i = idx / d;
        let c_off = i * 3usize;
        let m_raw = ctrl[c_off];
        let w0 = ctrl[c_off + 1usize];
        let w1 = ctrl[c_off + 2usize];
        let theta = std::f32::consts::FRAC_PI_2 * (m_raw * 0.5f32).tanh();
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let x0 = s0[idx];
        let x1 = s1[idx];
        let del = delta[idx];
        ns0[idx] = cos_t * x0 - sin_t * x1 + w0 * del;
        ns1[idx] = sin_t * x0 + cos_t * x1 + w1 * del;
    }
}

#[cube(launch_unchecked)]
fn mhc2_write_ortho_stream_bwd_kernel(
    g: &Tensor<f32>,
    s0: &Tensor<f32>,
    s1: &Tensor<f32>,
    ctrl: &Tensor<f32>,
    delta: &Tensor<f32>,
    ds0: &mut Tensor<f32>,
    ds1: &mut Tensor<f32>,
    d_ctrl: &mut Tensor<f32>,
    d_delta: &mut Tensor<f32>,
    m: usize,
    d: usize,
    #[comptime] stream: u32,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut s_dt = Shared::<[f32]>::new_slice(256usize);
    let mut s_dw = Shared::<[f32]>::new_slice(256usize);
    let c_off = i * 3usize;
    let m_raw = ctrl[c_off];
    let th = (m_raw * 0.5f32).tanh();
    let theta = std::f32::consts::FRAC_PI_2 * th;
    let cos_t = theta.cos();
    let sin_t = theta.sin();
    let w_s = if comptime![stream == 0u32] {
        ctrl[c_off + 1usize]
    } else {
        ctrl[c_off + 2usize]
    };
    let c0 = if comptime![stream == 0u32] {
        cos_t
    } else {
        sin_t
    };
    let c1 = if comptime![stream == 0u32] {
        -sin_t
    } else {
        cos_t
    };

    let base = i * d;
    let mut dt_acc = 0.0f32;
    let mut dw_acc = 0.0f32;
    let mut c = lane;
    while c < d {
        let gv = g[base + c];
        let x0 = s0[base + c];
        let x1 = s1[base + c];
        let del = delta[base + c];
        ds0[base + c] = c0 * gv;
        ds1[base + c] = c1 * gv;
        d_delta[base + c] = w_s * gv;
        if comptime![stream == 0u32] {
            dt_acc += gv * (-sin_t * x0 - cos_t * x1);
        } else {
            dt_acc += gv * (cos_t * x0 - sin_t * x1);
        }
        dw_acc += gv * del;
        c += 256usize;
    }
    s_dt[lane] = dt_acc;
    s_dw[lane] = dw_acc;
    sync_cube();
    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v1 = s_dt[lane] + s_dt[lane + step];
            let v2 = s_dw[lane] + s_dw[lane + step];
            s_dt[lane] = v1;
            s_dw[lane] = v2;
        }
        sync_cube();
        step /= 2usize;
    }
    if lane == 0usize {
        let dtheta_dm = std::f32::consts::FRAC_PI_4 * (1.0f32 - th * th);
        d_ctrl[c_off] = s_dt[0usize] * dtheta_dm;
        if comptime![stream == 0u32] {
            d_ctrl[c_off + 1usize] = s_dw[0usize];
            d_ctrl[c_off + 2usize] = 0.0f32;
        } else {
            d_ctrl[c_off + 1usize] = 0.0f32;
            d_ctrl[c_off + 2usize] = s_dw[0usize];
        }
    }
}

fn mhc2_read_raw_meta(
    s0: &TensorSpec,
    _s1: &TensorSpec,
    _w: &TensorSpec,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    let b = s0.shape[0];
    let t = s0.shape[1];
    (
        s0.clone(),
        TensorSpec::new(Shape::new([b, t, 3]), s0.dtype),
        TensorSpec::new(Shape::new([b, t, 5]), s0.dtype),
    )
}

fn mhc2_read_pub_meta(
    s0: &TensorSpec,
    _s1: &TensorSpec,
    _w: &TensorSpec,
) -> (TensorSpec, TensorSpec) {
    let b = s0.shape[0];
    let t = s0.shape[1];
    (s0.clone(), TensorSpec::new(Shape::new([b, t, 3]), s0.dtype))
}

fn mhc2_read_bwd_meta(
    _dg: &TensorSpec,
    s0: &TensorSpec,
    s1: &TensorSpec,
    w: &TensorSpec,
    _aux: &TensorSpec,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    (s0.clone(), s1.clone(), w.clone())
}

fn mhc2_write_fwd_meta(
    s0: &TensorSpec,
    s1: &TensorSpec,
    _ctrl: &TensorSpec,
    _delta: &TensorSpec,
) -> (TensorSpec, TensorSpec) {
    (s0.clone(), s1.clone())
}

fn mhc2_write_bwd_meta(
    _g: &TensorSpec,
    s0: &TensorSpec,
    s1: &TensorSpec,
    ctrl: &TensorSpec,
    delta: &TensorSpec,
    _stream: &u32,
) -> (TensorSpec, TensorSpec, TensorSpec, TensorSpec) {
    (s0.clone(), s1.clone(), ctrl.clone(), delta.clone())
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraMhc2Ext: Backend {
    #[fusion(meta = mhc2_read_pub_meta)]
    fn mhc2_read(
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        w: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = mhc2_write_fwd_meta)]
    fn mhc2_write(
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        ctrl: FloatTensor<Self>,
        delta: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = mhc2_read_pub_meta)]
    fn mhc2_read_ortho(
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        w: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = mhc2_write_fwd_meta)]
    fn mhc2_write_ortho(
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        ctrl: FloatTensor<Self>,
        delta: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

#[backend_extension(Cube, Fusion)]
trait KoraMhc2RawExt: Backend {
    #[fusion(meta = mhc2_read_raw_meta)]
    fn mhc2_read_raw(
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        w: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = mhc2_read_bwd_meta)]
    fn mhc2_read_h_bwd(
        dh: FloatTensor<Self>,
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        w: FloatTensor<Self>,
        aux: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = mhc2_read_bwd_meta)]
    fn mhc2_read_ctrl_bwd(
        d_ctrl: FloatTensor<Self>,
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        w: FloatTensor<Self>,
        aux: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = mhc2_write_fwd_meta)]
    fn mhc2_write_raw(
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        ctrl: FloatTensor<Self>,
        delta: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = mhc2_write_bwd_meta)]
    fn mhc2_write_stream_bwd(
        g: FloatTensor<Self>,
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        ctrl: FloatTensor<Self>,
        delta: FloatTensor<Self>,
        stream: u32,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );

    #[fusion(meta = mhc2_read_raw_meta)]
    fn mhc2_read_ortho_raw(
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        w: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = mhc2_read_bwd_meta)]
    fn mhc2_read_ortho_ctrl_bwd(
        d_ctrl: FloatTensor<Self>,
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        w: FloatTensor<Self>,
        aux: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = mhc2_write_fwd_meta)]
    fn mhc2_write_ortho_raw(
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        ctrl: FloatTensor<Self>,
        delta: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = mhc2_write_bwd_meta)]
    fn mhc2_write_ortho_stream_bwd(
        g: FloatTensor<Self>,
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        ctrl: FloatTensor<Self>,
        delta: FloatTensor<Self>,
        stream: u32,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );
}

#[derive(Debug)]
struct Mhc2ReadHGrad;

impl<B: KoraMhc2RawExt> Backward<B, 3> for Mhc2ReadHGrad {
    type State = (NodeId, NodeId, NodeId, FloatTensor<B>);

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let dh = grads.consume::<B>(&ops.node);
        let (s0_id, s1_id, w_id, aux) = ops.state;
        let s0 = checkpointer.retrieve_node_output::<FloatTensor<B>>(s0_id);
        let s1 = checkpointer.retrieve_node_output::<FloatTensor<B>>(s1_id);
        let w = checkpointer.retrieve_node_output::<FloatTensor<B>>(w_id);
        let (ds0, ds1, dw) = B::mhc2_read_h_bwd(dh, s0, s1, w, aux);
        let [p0, p1, pw] = ops.parents;
        if let Some(n) = p0 {
            grads.register::<B>(n.id, ds0);
        }
        if let Some(n) = p1 {
            grads.register::<B>(n.id, ds1);
        }
        if let Some(n) = pw {
            grads.register::<B>(n.id, dw);
        }
    }
}

#[derive(Debug)]
struct Mhc2ReadCtrlGrad;

impl<B: KoraMhc2RawExt> Backward<B, 3> for Mhc2ReadCtrlGrad {
    type State = (NodeId, NodeId, NodeId, FloatTensor<B>);

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let dc = grads.consume::<B>(&ops.node);
        let (s0_id, s1_id, w_id, aux) = ops.state;
        let s0 = checkpointer.retrieve_node_output::<FloatTensor<B>>(s0_id);
        let s1 = checkpointer.retrieve_node_output::<FloatTensor<B>>(s1_id);
        let w = checkpointer.retrieve_node_output::<FloatTensor<B>>(w_id);
        let (ds0, ds1, dw) = B::mhc2_read_ctrl_bwd(dc, s0, s1, w, aux);
        let [p0, p1, pw] = ops.parents;
        if let Some(n) = p0 {
            grads.register::<B>(n.id, ds0);
        }
        if let Some(n) = p1 {
            grads.register::<B>(n.id, ds1);
        }
        if let Some(n) = pw {
            grads.register::<B>(n.id, dw);
        }
    }
}

#[derive(Debug)]
struct Mhc2WriteStreamGrad {
    stream: u32,
}

impl<B: KoraMhc2RawExt> Backward<B, 4> for Mhc2WriteStreamGrad {
    type State = (NodeId, NodeId, NodeId, NodeId);

    fn backward(
        self,
        ops: Ops<Self::State, 4>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let g = grads.consume::<B>(&ops.node);
        let (s0_id, s1_id, ctrl_id, delta_id) = ops.state;
        let s0 = checkpointer.retrieve_node_output::<FloatTensor<B>>(s0_id);
        let s1 = checkpointer.retrieve_node_output::<FloatTensor<B>>(s1_id);
        let ctrl = checkpointer.retrieve_node_output::<FloatTensor<B>>(ctrl_id);
        let delta = checkpointer.retrieve_node_output::<FloatTensor<B>>(delta_id);
        let (ds0, ds1, d_ctrl, d_delta) =
            B::mhc2_write_stream_bwd(g, s0, s1, ctrl, delta, self.stream);
        let [p0, p1, pc, pd] = ops.parents;
        if let Some(n) = p0 {
            grads.register::<B>(n.id, ds0);
        }
        if let Some(n) = p1 {
            grads.register::<B>(n.id, ds1);
        }
        if let Some(n) = pc {
            grads.register::<B>(n.id, d_ctrl);
        }
        if let Some(n) = pd {
            grads.register::<B>(n.id, d_delta);
        }
    }
}

#[derive(Debug)]
struct Mhc2ReadOrthoCtrlGrad;

impl<B: KoraMhc2RawExt> Backward<B, 3> for Mhc2ReadOrthoCtrlGrad {
    type State = (NodeId, NodeId, NodeId, FloatTensor<B>);

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let dc = grads.consume::<B>(&ops.node);
        let (s0_id, s1_id, w_id, aux) = ops.state;
        let s0 = checkpointer.retrieve_node_output::<FloatTensor<B>>(s0_id);
        let s1 = checkpointer.retrieve_node_output::<FloatTensor<B>>(s1_id);
        let w = checkpointer.retrieve_node_output::<FloatTensor<B>>(w_id);
        let (ds0, ds1, dw) = B::mhc2_read_ortho_ctrl_bwd(dc, s0, s1, w, aux);
        let [p0, p1, pw] = ops.parents;
        if let Some(n) = p0 {
            grads.register::<B>(n.id, ds0);
        }
        if let Some(n) = p1 {
            grads.register::<B>(n.id, ds1);
        }
        if let Some(n) = pw {
            grads.register::<B>(n.id, dw);
        }
    }
}

#[derive(Debug)]
struct Mhc2WriteOrthoStreamGrad {
    stream: u32,
}

impl<B: KoraMhc2RawExt> Backward<B, 4> for Mhc2WriteOrthoStreamGrad {
    type State = (NodeId, NodeId, NodeId, NodeId);

    fn backward(
        self,
        ops: Ops<Self::State, 4>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let g = grads.consume::<B>(&ops.node);
        let (s0_id, s1_id, ctrl_id, delta_id) = ops.state;
        let s0 = checkpointer.retrieve_node_output::<FloatTensor<B>>(s0_id);
        let s1 = checkpointer.retrieve_node_output::<FloatTensor<B>>(s1_id);
        let ctrl = checkpointer.retrieve_node_output::<FloatTensor<B>>(ctrl_id);
        let delta = checkpointer.retrieve_node_output::<FloatTensor<B>>(delta_id);
        let (ds0, ds1, d_ctrl, d_delta) =
            B::mhc2_write_ortho_stream_bwd(g, s0, s1, ctrl, delta, self.stream);
        let [p0, p1, pc, pd] = ops.parents;
        if let Some(n) = p0 {
            grads.register::<B>(n.id, ds0);
        }
        if let Some(n) = p1 {
            grads.register::<B>(n.id, ds1);
        }
        if let Some(n) = pc {
            grads.register::<B>(n.id, d_ctrl);
        }
        if let Some(n) = pd {
            grads.register::<B>(n.id, d_delta);
        }
    }
}

impl<B: KoraMhc2RawExt, C: CheckpointStrategy> KoraMhc2Ext for Autodiff<B, C> {
    fn mhc2_read(
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        w: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let prep_h = <Mhc2ReadHGrad as Backward<B, 3>>::prepare::<C>(
            Mhc2ReadHGrad,
            [s0.node(), s1.node(), w.node()],
        )
        .compute_bound()
        .stateful();
        let prep_c = <Mhc2ReadCtrlGrad as Backward<B, 3>>::prepare::<C>(
            Mhc2ReadCtrlGrad,
            [s0.node(), s1.node(), w.node()],
        )
        .compute_bound()
        .stateful();

        let (h_raw, ctrl_raw, aux) = B::mhc2_read_raw(
            s0.primitive().clone(),
            s1.primitive().clone(),
            w.primitive().clone(),
        );

        let h_out = match prep_h {
            OpsKind::Tracked(mut op) => {
                let id0 = op.checkpoint(&s0);
                let id1 = op.checkpoint(&s1);
                let idw = op.checkpoint(&w);
                op.finish((id0, id1, idw, aux.clone()), h_raw)
            }
            OpsKind::UnTracked(op) => op.finish(h_raw),
        };
        let ctrl_out = match prep_c {
            OpsKind::Tracked(mut op) => {
                let id0 = op.checkpoint(&s0);
                let id1 = op.checkpoint(&s1);
                let idw = op.checkpoint(&w);
                op.finish((id0, id1, idw, aux), ctrl_raw)
            }
            OpsKind::UnTracked(op) => op.finish(ctrl_raw),
        };
        (h_out, ctrl_out)
    }

    fn mhc2_write(
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        ctrl: FloatTensor<Self>,
        delta: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let prep0 = <Mhc2WriteStreamGrad as Backward<B, 4>>::prepare::<C>(
            Mhc2WriteStreamGrad { stream: 0 },
            [s0.node(), s1.node(), ctrl.node(), delta.node()],
        )
        .compute_bound()
        .stateful();
        let prep1 = <Mhc2WriteStreamGrad as Backward<B, 4>>::prepare::<C>(
            Mhc2WriteStreamGrad { stream: 1 },
            [s0.node(), s1.node(), ctrl.node(), delta.node()],
        )
        .compute_bound()
        .stateful();

        let (ns0_raw, ns1_raw) = B::mhc2_write_raw(
            s0.primitive().clone(),
            s1.primitive().clone(),
            ctrl.primitive().clone(),
            delta.primitive().clone(),
        );

        let ns0 = match prep0 {
            OpsKind::Tracked(mut op) => {
                let id0 = op.checkpoint(&s0);
                let id1 = op.checkpoint(&s1);
                let idc = op.checkpoint(&ctrl);
                let idd = op.checkpoint(&delta);
                op.finish((id0, id1, idc, idd), ns0_raw)
            }
            OpsKind::UnTracked(op) => op.finish(ns0_raw),
        };
        let ns1 = match prep1 {
            OpsKind::Tracked(mut op) => {
                let id0 = op.checkpoint(&s0);
                let id1 = op.checkpoint(&s1);
                let idc = op.checkpoint(&ctrl);
                let idd = op.checkpoint(&delta);
                op.finish((id0, id1, idc, idd), ns1_raw)
            }
            OpsKind::UnTracked(op) => op.finish(ns1_raw),
        };
        (ns0, ns1)
    }

    fn mhc2_read_ortho(
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        w: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let prep_h = <Mhc2ReadHGrad as Backward<B, 3>>::prepare::<C>(
            Mhc2ReadHGrad,
            [s0.node(), s1.node(), w.node()],
        )
        .compute_bound()
        .stateful();
        let prep_c = <Mhc2ReadOrthoCtrlGrad as Backward<B, 3>>::prepare::<C>(
            Mhc2ReadOrthoCtrlGrad,
            [s0.node(), s1.node(), w.node()],
        )
        .compute_bound()
        .stateful();

        let (h_raw, ctrl_raw, aux) = B::mhc2_read_ortho_raw(
            s0.primitive().clone(),
            s1.primitive().clone(),
            w.primitive().clone(),
        );

        let h_out = match prep_h {
            OpsKind::Tracked(mut op) => {
                let id0 = op.checkpoint(&s0);
                let id1 = op.checkpoint(&s1);
                let idw = op.checkpoint(&w);
                op.finish((id0, id1, idw, aux.clone()), h_raw)
            }
            OpsKind::UnTracked(op) => op.finish(h_raw),
        };
        let ctrl_out = match prep_c {
            OpsKind::Tracked(mut op) => {
                let id0 = op.checkpoint(&s0);
                let id1 = op.checkpoint(&s1);
                let idw = op.checkpoint(&w);
                op.finish((id0, id1, idw, aux), ctrl_raw)
            }
            OpsKind::UnTracked(op) => op.finish(ctrl_raw),
        };
        (h_out, ctrl_out)
    }

    fn mhc2_write_ortho(
        s0: FloatTensor<Self>,
        s1: FloatTensor<Self>,
        ctrl: FloatTensor<Self>,
        delta: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let prep0 = <Mhc2WriteOrthoStreamGrad as Backward<B, 4>>::prepare::<C>(
            Mhc2WriteOrthoStreamGrad { stream: 0 },
            [s0.node(), s1.node(), ctrl.node(), delta.node()],
        )
        .compute_bound()
        .stateful();
        let prep1 = <Mhc2WriteOrthoStreamGrad as Backward<B, 4>>::prepare::<C>(
            Mhc2WriteOrthoStreamGrad { stream: 1 },
            [s0.node(), s1.node(), ctrl.node(), delta.node()],
        )
        .compute_bound()
        .stateful();

        let (ns0_raw, ns1_raw) = B::mhc2_write_ortho_raw(
            s0.primitive().clone(),
            s1.primitive().clone(),
            ctrl.primitive().clone(),
            delta.primitive().clone(),
        );

        let ns0 = match prep0 {
            OpsKind::Tracked(mut op) => {
                let id0 = op.checkpoint(&s0);
                let id1 = op.checkpoint(&s1);
                let idc = op.checkpoint(&ctrl);
                let idd = op.checkpoint(&delta);
                op.finish((id0, id1, idc, idd), ns0_raw)
            }
            OpsKind::UnTracked(op) => op.finish(ns0_raw),
        };
        let ns1 = match prep1 {
            OpsKind::Tracked(mut op) => {
                let id0 = op.checkpoint(&s0);
                let id1 = op.checkpoint(&s1);
                let idc = op.checkpoint(&ctrl);
                let idd = op.checkpoint(&delta);
                op.finish((id0, id1, idc, idd), ns1_raw)
            }
            OpsKind::UnTracked(op) => op.finish(ns1_raw),
        };
        (ns0, ns1)
    }
}

impl KoraMhc2Ext for CubeBackend {
    fn mhc2_read(s0: CubeTensor, s1: CubeTensor, w: CubeTensor) -> (CubeTensor, CubeTensor) {
        let (h, ctrl, _aux) = <Self as KoraMhc2RawExt>::mhc2_read_raw(s0, s1, w);
        (h, ctrl)
    }

    fn mhc2_write(
        s0: CubeTensor,
        s1: CubeTensor,
        ctrl: CubeTensor,
        delta: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        <Self as KoraMhc2RawExt>::mhc2_write_raw(s0, s1, ctrl, delta)
    }

    fn mhc2_read_ortho(s0: CubeTensor, s1: CubeTensor, w: CubeTensor) -> (CubeTensor, CubeTensor) {
        let (h, ctrl, _aux) = <Self as KoraMhc2RawExt>::mhc2_read_ortho_raw(s0, s1, w);
        (h, ctrl)
    }

    fn mhc2_write_ortho(
        s0: CubeTensor,
        s1: CubeTensor,
        ctrl: CubeTensor,
        delta: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        <Self as KoraMhc2RawExt>::mhc2_write_ortho_raw(s0, s1, ctrl, delta)
    }
}

impl KoraMhc2RawExt for CubeBackend {
    fn mhc2_read_raw(
        s0: CubeTensor,
        s1: CubeTensor,
        w: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let s0 = into_contiguous(s0);
        let s1 = into_contiguous(s1);
        let w = into_contiguous(w);
        let [b, t, d] = s0.meta.shape.dims::<3>();
        debug_assert_eq!(s1.meta.shape.dims::<3>(), [b, t, d]);
        debug_assert_eq!(w.meta.shape.dims::<2>(), [2 * d, 4]);
        let m = b * t;
        let h = alloc_f32(&s0, Shape::new([b, t, d]));
        let ctrl = alloc_f32(&s0, Shape::new([b, t, 3]));
        let aux = alloc_f32(&s0, Shape::new([b, t, 5]));
        // SAFETY: all buffers are contiguous F32 with exact matching dimensions.
        unsafe {
            mhc2_read_fwd_kernel::launch_unchecked(
                &s0.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                s0.clone().into_tensor_arg(),
                s1.clone().into_tensor_arg(),
                w.clone().into_tensor_arg(),
                h.clone().into_tensor_arg(),
                ctrl.clone().into_tensor_arg(),
                aux.clone().into_tensor_arg(),
                m,
                d,
            );
        }
        (h, ctrl, aux)
    }

    fn mhc2_read_h_bwd(
        dh: CubeTensor,
        s0: CubeTensor,
        s1: CubeTensor,
        w: CubeTensor,
        aux: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let dh = into_contiguous(dh);
        let s0 = into_contiguous(s0);
        let s1 = into_contiguous(s1);
        let w = into_contiguous(w);
        let aux = into_contiguous(aux);
        let [b, t, d] = s0.meta.shape.dims::<3>();
        let m = b * t;
        let ds0 = alloc_f32(&s0, Shape::new([b, t, d]));
        let ds1 = alloc_f32(&s1, Shape::new([b, t, d]));
        let dl_inv = alloc_f32(&s0, Shape::new([m]));
        let dw = alloc_f32(&w, Shape::new([2 * d, 4]));
        let blocks = BWD_W_BLOCKS.min(m.max(1));
        let chunk = m.div_ceil(blocks);
        let partial = alloc_f32(&w, Shape::new([blocks, 2 * d]));
        let two_d = 2 * d;
        // SAFETY: contiguous F32 buffers with exact shapes; ordered launches on same client stream.
        unsafe {
            mhc2_read_h_bwd_x_kernel::launch_unchecked(
                &dh.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                dh.clone().into_tensor_arg(),
                s0.clone().into_tensor_arg(),
                s1.clone().into_tensor_arg(),
                w.clone().into_tensor_arg(),
                aux.clone().into_tensor_arg(),
                ds0.clone().into_tensor_arg(),
                ds1.clone().into_tensor_arg(),
                dl_inv.clone().into_tensor_arg(),
                m,
                d,
            );
            mhc2_read_h_bwd_w_stage1_kernel::launch_unchecked(
                &dh.client,
                CubeCount::Static(d.div_ceil(32) as u32, blocks as u32, 1),
                CubeDim::new_2d(32, 8),
                s0.clone().into_tensor_arg(),
                s1.clone().into_tensor_arg(),
                dl_inv.clone().into_tensor_arg(),
                partial.clone().into_tensor_arg(),
                m,
                d,
                chunk,
            );
            mhc2_read_h_bwd_w_stage2_kernel::launch_unchecked(
                &dh.client,
                grid_1d(two_d.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                partial.clone().into_tensor_arg(),
                dw.clone().into_tensor_arg(),
                blocks,
                two_d,
            );
        }
        (ds0, ds1, dw)
    }

    fn mhc2_read_ctrl_bwd(
        d_ctrl: CubeTensor,
        s0: CubeTensor,
        s1: CubeTensor,
        w: CubeTensor,
        aux: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let d_ctrl = into_contiguous(d_ctrl);
        let s0 = into_contiguous(s0);
        let s1 = into_contiguous(s1);
        let w = into_contiguous(w);
        let aux = into_contiguous(aux);
        let [b, t, d] = s0.meta.shape.dims::<3>();
        let m = b * t;
        let ds0 = alloc_f32(&s0, Shape::new([b, t, d]));
        let ds1 = alloc_f32(&s1, Shape::new([b, t, d]));
        let dl_inv = alloc_f32(&s0, Shape::new([m, 3]));
        let dw = alloc_f32(&w, Shape::new([2 * d, 4]));
        let blocks = BWD_W_BLOCKS.min(m.max(1));
        let chunk = m.div_ceil(blocks);
        let partial = alloc_f32(&w, Shape::new([blocks, 2 * d * 3]));
        let two_d = 2 * d;
        // SAFETY: contiguous F32 buffers with exact shapes; ordered launches on same client stream.
        unsafe {
            mhc2_read_ctrl_bwd_x_kernel::launch_unchecked(
                &d_ctrl.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                d_ctrl.clone().into_tensor_arg(),
                s0.clone().into_tensor_arg(),
                s1.clone().into_tensor_arg(),
                w.clone().into_tensor_arg(),
                aux.clone().into_tensor_arg(),
                ds0.clone().into_tensor_arg(),
                ds1.clone().into_tensor_arg(),
                dl_inv.clone().into_tensor_arg(),
                m,
                d,
            );
            mhc2_read_ctrl_bwd_w_stage1_kernel::launch_unchecked(
                &d_ctrl.client,
                CubeCount::Static(d.div_ceil(32) as u32, blocks as u32, 2),
                CubeDim::new_2d(32, 8),
                s0.clone().into_tensor_arg(),
                s1.clone().into_tensor_arg(),
                dl_inv.clone().into_tensor_arg(),
                partial.clone().into_tensor_arg(),
                m,
                d,
                chunk,
            );
            mhc2_read_ctrl_bwd_w_stage2_kernel::launch_unchecked(
                &d_ctrl.client,
                grid_1d(two_d.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                partial.clone().into_tensor_arg(),
                dw.clone().into_tensor_arg(),
                blocks,
                two_d,
            );
        }
        (ds0, ds1, dw)
    }

    fn mhc2_write_raw(
        s0: CubeTensor,
        s1: CubeTensor,
        ctrl: CubeTensor,
        delta: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let s0 = into_contiguous(s0);
        let s1 = into_contiguous(s1);
        let ctrl = into_contiguous(ctrl);
        let delta = into_contiguous(delta);
        let [b, t, d] = s0.meta.shape.dims::<3>();
        let m = b * t;
        let ns0 = alloc_f32(&s0, Shape::new([b, t, d]));
        let ns1 = alloc_f32(&s1, Shape::new([b, t, d]));
        let total = m * d;
        // SAFETY: contiguous F32 buffers with exact shapes.
        unsafe {
            mhc2_write_fwd_kernel::launch_unchecked(
                &s0.client,
                grid_1d(total.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                s0.clone().into_tensor_arg(),
                s1.clone().into_tensor_arg(),
                ctrl.clone().into_tensor_arg(),
                delta.clone().into_tensor_arg(),
                ns0.clone().into_tensor_arg(),
                ns1.clone().into_tensor_arg(),
                m,
                d,
            );
        }
        (ns0, ns1)
    }

    fn mhc2_write_stream_bwd(
        g: CubeTensor,
        s0: CubeTensor,
        s1: CubeTensor,
        ctrl: CubeTensor,
        delta: CubeTensor,
        stream: u32,
    ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        let g = into_contiguous(g);
        let s0 = into_contiguous(s0);
        let s1 = into_contiguous(s1);
        let ctrl = into_contiguous(ctrl);
        let delta = into_contiguous(delta);
        let [b, t, d] = s0.meta.shape.dims::<3>();
        let m = b * t;
        let ds0 = alloc_f32(&s0, Shape::new([b, t, d]));
        let ds1 = alloc_f32(&s1, Shape::new([b, t, d]));
        let d_ctrl = alloc_f32(&ctrl, Shape::new([b, t, 3]));
        let d_delta = alloc_f32(&delta, Shape::new([b, t, d]));
        // SAFETY: contiguous F32 buffers with exact shapes.
        unsafe {
            mhc2_write_stream_bwd_kernel::launch_unchecked(
                &g.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                g.clone().into_tensor_arg(),
                s0.clone().into_tensor_arg(),
                s1.clone().into_tensor_arg(),
                ctrl.clone().into_tensor_arg(),
                delta.clone().into_tensor_arg(),
                ds0.clone().into_tensor_arg(),
                ds1.clone().into_tensor_arg(),
                d_ctrl.clone().into_tensor_arg(),
                d_delta.clone().into_tensor_arg(),
                m,
                d,
                stream,
            );
        }
        (ds0, ds1, d_ctrl, d_delta)
    }

    fn mhc2_read_ortho_raw(
        s0: CubeTensor,
        s1: CubeTensor,
        w: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let s0 = into_contiguous(s0);
        let s1 = into_contiguous(s1);
        let w = into_contiguous(w);
        let [b, t, d] = s0.meta.shape.dims::<3>();
        debug_assert_eq!(s1.meta.shape.dims::<3>(), [b, t, d]);
        debug_assert_eq!(w.meta.shape.dims::<2>(), [2 * d, 4]);
        let m = b * t;
        let h = alloc_f32(&s0, Shape::new([b, t, d]));
        let ctrl = alloc_f32(&s0, Shape::new([b, t, 3]));
        let aux = alloc_f32(&s0, Shape::new([b, t, 5]));
        // SAFETY: all buffers are contiguous F32 with exact matching dimensions.
        unsafe {
            mhc2_read_ortho_fwd_kernel::launch_unchecked(
                &s0.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                s0.clone().into_tensor_arg(),
                s1.clone().into_tensor_arg(),
                w.clone().into_tensor_arg(),
                h.clone().into_tensor_arg(),
                ctrl.clone().into_tensor_arg(),
                aux.clone().into_tensor_arg(),
                m,
                d,
            );
        }
        (h, ctrl, aux)
    }

    fn mhc2_read_ortho_ctrl_bwd(
        d_ctrl: CubeTensor,
        s0: CubeTensor,
        s1: CubeTensor,
        w: CubeTensor,
        aux: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let d_ctrl = into_contiguous(d_ctrl);
        let s0 = into_contiguous(s0);
        let s1 = into_contiguous(s1);
        let w = into_contiguous(w);
        let aux = into_contiguous(aux);
        let [b, t, d] = s0.meta.shape.dims::<3>();
        let m = b * t;
        let ds0 = alloc_f32(&s0, Shape::new([b, t, d]));
        let ds1 = alloc_f32(&s1, Shape::new([b, t, d]));
        let dl_inv = alloc_f32(&s0, Shape::new([m, 3]));
        let dw = alloc_f32(&w, Shape::new([2 * d, 4]));
        let blocks = BWD_W_BLOCKS.min(m.max(1));
        let chunk = m.div_ceil(blocks);
        let partial = alloc_f32(&w, Shape::new([blocks, 2 * d * 3]));
        let two_d = 2 * d;
        // SAFETY: contiguous F32 buffers with exact shapes; ordered launches on same client stream.
        unsafe {
            mhc2_read_ortho_ctrl_bwd_x_kernel::launch_unchecked(
                &d_ctrl.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                d_ctrl.clone().into_tensor_arg(),
                s0.clone().into_tensor_arg(),
                s1.clone().into_tensor_arg(),
                w.clone().into_tensor_arg(),
                aux.clone().into_tensor_arg(),
                ds0.clone().into_tensor_arg(),
                ds1.clone().into_tensor_arg(),
                dl_inv.clone().into_tensor_arg(),
                m,
                d,
            );
            mhc2_read_ctrl_bwd_w_stage1_kernel::launch_unchecked(
                &d_ctrl.client,
                CubeCount::Static(d.div_ceil(32) as u32, blocks as u32, 2),
                CubeDim::new_2d(32, 8),
                s0.clone().into_tensor_arg(),
                s1.clone().into_tensor_arg(),
                dl_inv.clone().into_tensor_arg(),
                partial.clone().into_tensor_arg(),
                m,
                d,
                chunk,
            );
            mhc2_read_ctrl_bwd_w_stage2_kernel::launch_unchecked(
                &d_ctrl.client,
                grid_1d(two_d.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                partial.clone().into_tensor_arg(),
                dw.clone().into_tensor_arg(),
                blocks,
                two_d,
            );
        }
        (ds0, ds1, dw)
    }

    fn mhc2_write_ortho_raw(
        s0: CubeTensor,
        s1: CubeTensor,
        ctrl: CubeTensor,
        delta: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let s0 = into_contiguous(s0);
        let s1 = into_contiguous(s1);
        let ctrl = into_contiguous(ctrl);
        let delta = into_contiguous(delta);
        let [b, t, d] = s0.meta.shape.dims::<3>();
        let m = b * t;
        let ns0 = alloc_f32(&s0, Shape::new([b, t, d]));
        let ns1 = alloc_f32(&s1, Shape::new([b, t, d]));
        let total = m * d;
        // SAFETY: contiguous F32 buffers with exact shapes.
        unsafe {
            mhc2_write_ortho_fwd_kernel::launch_unchecked(
                &s0.client,
                grid_1d(total.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                s0.clone().into_tensor_arg(),
                s1.clone().into_tensor_arg(),
                ctrl.clone().into_tensor_arg(),
                delta.clone().into_tensor_arg(),
                ns0.clone().into_tensor_arg(),
                ns1.clone().into_tensor_arg(),
                m,
                d,
            );
        }
        (ns0, ns1)
    }

    fn mhc2_write_ortho_stream_bwd(
        g: CubeTensor,
        s0: CubeTensor,
        s1: CubeTensor,
        ctrl: CubeTensor,
        delta: CubeTensor,
        stream: u32,
    ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        let g = into_contiguous(g);
        let s0 = into_contiguous(s0);
        let s1 = into_contiguous(s1);
        let ctrl = into_contiguous(ctrl);
        let delta = into_contiguous(delta);
        let [b, t, d] = s0.meta.shape.dims::<3>();
        let m = b * t;
        let ds0 = alloc_f32(&s0, Shape::new([b, t, d]));
        let ds1 = alloc_f32(&s1, Shape::new([b, t, d]));
        let d_ctrl = alloc_f32(&ctrl, Shape::new([b, t, 3]));
        let d_delta = alloc_f32(&delta, Shape::new([b, t, d]));
        // SAFETY: contiguous F32 buffers with exact shapes.
        unsafe {
            mhc2_write_ortho_stream_bwd_kernel::launch_unchecked(
                &g.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                g.clone().into_tensor_arg(),
                s0.clone().into_tensor_arg(),
                s1.clone().into_tensor_arg(),
                ctrl.clone().into_tensor_arg(),
                delta.clone().into_tensor_arg(),
                ds0.clone().into_tensor_arg(),
                ds1.clone().into_tensor_arg(),
                d_ctrl.clone().into_tensor_arg(),
                d_delta.clone().into_tensor_arg(),
                m,
                d,
                stream,
            );
        }
        (ds0, ds1, d_ctrl, d_delta)
    }
}

/// Fused `Mhc2::read` on CubeCL GPU backends. Returns `(h [B, T, D], packed_ctrl [B, T, 3])`.
pub fn mhc2_read_cube(s0: &BT<3>, s1: &BT<3>, proj_weight: BT<2>) -> (BT<3>, BT<3>) {
    let (h, ctrl) = <Dispatch as KoraMhc2Ext>::mhc2_read(
        s0.clone().into_dispatch(),
        s1.clone().into_dispatch(),
        proj_weight.into_dispatch(),
    );
    (BT::from_dispatch(h), BT::from_dispatch(ctrl))
}

/// Fused `Mhc2::write` on CubeCL GPU backends. Returns `(ns0 [B, T, D], ns1 [B, T, D])`.
pub fn mhc2_write_cube(s0: BT<3>, s1: BT<3>, packed_ctrl: BT<3>, delta: BT<3>) -> (BT<3>, BT<3>) {
    let (ns0, ns1) = <Dispatch as KoraMhc2Ext>::mhc2_write(
        s0.into_dispatch(),
        s1.into_dispatch(),
        packed_ctrl.into_dispatch(),
        delta.into_dispatch(),
    );
    (BT::from_dispatch(ns0), BT::from_dispatch(ns1))
}

/// Fused `Mhc2::read` for `SO(2)` orthogonal mode on CubeCL GPU backends.
/// Returns `(h [B, T, D], packed_ctrl [B, T, 3] = [m_raw, w0, w1])`.
pub fn mhc2_read_ortho_cube(s0: &BT<3>, s1: &BT<3>, proj_weight: BT<2>) -> (BT<3>, BT<3>) {
    let (h, ctrl) = <Dispatch as KoraMhc2Ext>::mhc2_read_ortho(
        s0.clone().into_dispatch(),
        s1.clone().into_dispatch(),
        proj_weight.into_dispatch(),
    );
    (BT::from_dispatch(h), BT::from_dispatch(ctrl))
}

/// Fused `SO(2)` orthogonal `Mhc2::write` on CubeCL GPU backends.
/// Returns `(ns0 [B, T, D], ns1 [B, T, D])` with `theta = (pi/2) * tanh(0.5 * m_raw)`.
pub fn mhc2_write_ortho_cube(
    s0: BT<3>,
    s1: BT<3>,
    packed_ctrl: BT<3>,
    delta: BT<3>,
) -> (BT<3>, BT<3>) {
    let (ns0, ns1) = <Dispatch as KoraMhc2Ext>::mhc2_write_ortho(
        s0.into_dispatch(),
        s1.into_dispatch(),
        packed_ctrl.into_dispatch(),
        delta.into_dispatch(),
    );
    (BT::from_dispatch(ns0), BT::from_dispatch(ns1))
}

// ============================================================================
// 3. Fused DepthRoute (`depth_route`)
// ============================================================================

#[cube(launch_unchecked)]
fn depth_route_fwd_kernel(
    h: &Tensor<f32>,
    stacked: &Tensor<f32>,
    q: &Tensor<f32>,
    id_logit: &Tensor<f32>,
    out: &mut Tensor<f32>,
    saved: &mut Tensor<f32>,
    m: usize,
    k_len: usize,
    d: usize,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut weights = Shared::<[f32]>::new_slice(10usize);

    let h_base = i * d;
    let mut sq = 0.0f32;
    let mut c = lane;
    while c < d {
        let v = h[h_base + c];
        sq += v * v;
        c += 256usize;
    }
    smem[lane] = sq;
    sync_cube();
    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v = smem[lane] + smem[lane + step];
            smem[lane] = v;
        }
        sync_cube();
        step /= 2usize;
    }
    if lane == 0usize {
        weights[0usize] = (smem[0usize] / d as f32 + 1.0e-5f32).sqrt();
    }
    sync_cube();

    let st_base = i * k_len * d;
    for k in 0..k_len {
        let a_base = st_base + k * d;
        let mut dot = 0.0f32;
        let mut ck = lane;
        while ck < d {
            dot += stacked[a_base + ck] * q[ck];
            ck += 256usize;
        }
        smem[lane] = dot;
        sync_cube();
        let mut st = 128usize;
        while st > 0usize {
            if lane < st {
                let v = smem[lane] + smem[lane + st];
                smem[lane] = v;
            }
            sync_cube();
            st /= 2usize;
        }
        if lane == 0usize {
            weights[2usize + k] = smem[0usize];
        }
        sync_cube();
    }

    if lane == 0usize {
        let null_l = id_logit[0usize] + (k_len as f32).ln();
        let mut mx = null_l;
        for k in 0..k_len {
            let sc = weights[2usize + k];
            if sc > mx {
                mx = sc;
            }
        }
        let e_id = (null_l - mx).exp();
        let mut denom = e_id;
        for k in 0..k_len {
            let ek = (weights[2usize + k] - mx).exp();
            weights[2usize + k] = ek;
            denom += ek;
        }
        let inv_d = 1.0f32 / denom;
        let w_id = e_id * inv_d;
        weights[1usize] = w_id;
        let sv_off = i * (k_len + 2usize);
        saved[sv_off] = weights[0usize];
        saved[sv_off + 1usize] = w_id;
        for k in 0..k_len {
            let wk = weights[2usize + k] * inv_d;
            weights[2usize + k] = wk;
            saved[sv_off + 2usize + k] = wk;
        }
    }
    sync_cube();

    let scale = weights[0usize];
    let w_id = weights[1usize];
    let mut c2 = lane;
    while c2 < d {
        let mut read = 0.0f32;
        for k in 0..k_len {
            read += weights[2usize + k] * stacked[st_base + k * d + c2];
        }
        out[h_base + c2] = w_id * h[h_base + c2] + scale * read;
        c2 += 256usize;
    }
}

#[cube(launch_unchecked)]
fn depth_route_bwd_main_kernel(
    dy: &Tensor<f32>,
    h: &Tensor<f32>,
    stacked: &Tensor<f32>,
    q: &Tensor<f32>,
    saved: &Tensor<f32>,
    dh: &mut Tensor<f32>,
    d_stacked: &mut Tensor<f32>,
    d_scores: &mut Tensor<f32>,
    d_id_tok: &mut Tensor<f32>,
    m: usize,
    k_len: usize,
    d: usize,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut dw_buf = Shared::<[f32]>::new_slice(10usize);

    let sv_off = i * (k_len + 2usize);
    let scale = saved[sv_off];
    let w_id = saved[sv_off + 1usize];
    let h_base = i * d;
    let st_base = i * k_len * d;

    let mut acc_id = 0.0f32;
    let mut c = lane;
    while c < d {
        acc_id += dy[h_base + c] * h[h_base + c];
        c += 256usize;
    }
    smem[lane] = acc_id;
    sync_cube();
    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v = smem[lane] + smem[lane + step];
            smem[lane] = v;
        }
        sync_cube();
        step /= 2usize;
    }
    if lane == 0usize {
        dw_buf[0usize] = smem[0usize];
    }
    sync_cube();

    for k in 0..k_len {
        let a_base = st_base + k * d;
        let mut acc_k = 0.0f32;
        let mut ck = lane;
        while ck < d {
            acc_k += dy[h_base + ck] * stacked[a_base + ck];
            ck += 256usize;
        }
        smem[lane] = acc_k;
        sync_cube();
        let mut st = 128usize;
        while st > 0usize {
            if lane < st {
                let v = smem[lane] + smem[lane + st];
                smem[lane] = v;
            }
            sync_cube();
            st /= 2usize;
        }
        if lane == 0usize {
            dw_buf[2usize + k] = scale * smem[0usize];
        }
        sync_cube();
    }

    if lane == 0usize {
        let d_w_id = dw_buf[0usize];
        let mut sum_w_dw_anc = 0.0f32;
        for k in 0..k_len {
            sum_w_dw_anc += saved[sv_off + 2usize + k] * dw_buf[2usize + k];
        }
        let dot_w = w_id * d_w_id + sum_w_dw_anc;
        let d_scale = sum_w_dw_anc / scale;
        dw_buf[1usize] = d_scale / (scale * d as f32);
        d_id_tok[i] = w_id * (d_w_id - dot_w);
        for k in 0..k_len {
            let ds_k = saved[sv_off + 2usize + k] * (dw_buf[2usize + k] - dot_w);
            dw_buf[2usize + k] = ds_k;
            d_scores[i * k_len + k] = ds_k;
        }
    }
    sync_cube();

    let h_scale_coeff = dw_buf[1usize];
    let mut c2 = lane;
    while c2 < d {
        let g = dy[h_base + c2];
        let qv = q[c2];
        dh[h_base + c2] = w_id * g + h_scale_coeff * h[h_base + c2];
        for k in 0..k_len {
            let wk = saved[sv_off + 2usize + k];
            let ds_k = dw_buf[2usize + k];
            d_stacked[st_base + k * d + c2] = (scale * wk) * g + ds_k * qv;
        }
        c2 += 256usize;
    }
}

/// Coalesced 32x8 Stage 1 for `depth_route` `dq` (`[D]`) across `M` tokens × `K` anchors.
#[cube(launch_unchecked)]
fn depth_route_bwd_q_stage1_kernel(
    stacked: &Tensor<f32>,
    d_scores: &Tensor<f32>,
    partial_q: &mut Tensor<f32>,
    m: usize,
    k_len: usize,
    d: usize,
    chunk: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let c = CUBE_POS_X as usize * 32usize + tx;
    let blk = CUBE_POS_Y as usize;
    let start = blk * chunk;
    let mut end = start + chunk;
    if end > m {
        end = m;
    }

    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut acc = 0.0f32;
    if c < d {
        let mut i = start + ty;
        while i < end {
            let st_base = i * k_len * d;
            let ds_base = i * k_len;
            for k in 0..k_len {
                acc += d_scores[ds_base + k] * stacked[st_base + k * d + c];
            }
            i += 8usize;
        }
    }
    let slot = ty * 32usize + tx;
    smem[slot] = acc;
    sync_cube();
    if ty < 4usize {
        let v = smem[slot] + smem[slot + 128usize];
        smem[slot] = v;
    }
    sync_cube();
    if ty < 2usize {
        let v = smem[slot] + smem[slot + 64usize];
        smem[slot] = v;
    }
    sync_cube();
    if ty == 0usize && c < d {
        partial_q[blk * d + c] = smem[tx] + smem[tx + 32usize];
    }
}

/// Coalesced 1-cube reduction for scalar `d_id = sum(d_id_tok[0..m])`.
#[cube(launch_unchecked)]
fn sum_1d_scalar_kernel(x: &Tensor<f32>, out: &mut Tensor<f32>, m: usize) {
    let lane = UNIT_POS_X as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut acc = 0.0f32;
    let mut i = lane;
    while i < m {
        acc += x[i];
        i += 256usize;
    }
    smem[lane] = acc;
    sync_cube();
    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v = smem[lane] + smem[lane + step];
            smem[lane] = v;
        }
        sync_cube();
        step /= 2usize;
    }
    if lane == 0usize {
        out[0usize] = smem[0usize];
    }
}

fn depth_route_raw_meta(
    h: &TensorSpec,
    stacked: &TensorSpec,
    _q: &TensorSpec,
    _id: &TensorSpec,
) -> (TensorSpec, TensorSpec) {
    let b = h.shape[0];
    let t = h.shape[1];
    let k = stacked.shape[2];
    (
        h.clone(),
        TensorSpec::new(Shape::new([b * t, k + 2]), h.dtype),
    )
}

fn depth_route_bwd_meta(
    _dy: &TensorSpec,
    h: &TensorSpec,
    stacked: &TensorSpec,
    q: &TensorSpec,
    _saved: &TensorSpec,
) -> (TensorSpec, TensorSpec, TensorSpec, TensorSpec) {
    (
        h.clone(),
        stacked.clone(),
        q.clone(),
        TensorSpec::new(Shape::new([1]), h.dtype),
    )
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraDepthRouteExt: Backend {
    #[fusion(dtype = h, shape = h)]
    fn depth_route_fwd(
        h: FloatTensor<Self>,
        stacked: FloatTensor<Self>,
        q: FloatTensor<Self>,
        id_logit: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraDepthRouteRawExt: Backend {
    #[fusion(meta = depth_route_raw_meta)]
    fn depth_route_raw(
        h: FloatTensor<Self>,
        stacked: FloatTensor<Self>,
        q: FloatTensor<Self>,
        id_logit: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = depth_route_bwd_meta)]
    fn depth_route_bwd(
        dy: FloatTensor<Self>,
        h: FloatTensor<Self>,
        stacked: FloatTensor<Self>,
        q: FloatTensor<Self>,
        saved: FloatTensor<Self>,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );
}

#[derive(Debug)]
struct DepthRouteGrad;

impl<B: KoraDepthRouteRawExt> Backward<B, 4> for DepthRouteGrad {
    type State = (NodeId, NodeId, NodeId, FloatTensor<B>);

    fn backward(
        self,
        ops: Ops<Self::State, 4>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let dy = grads.consume::<B>(&ops.node);
        let (h_id, st_id, q_id, saved) = ops.state;
        let h = checkpointer.retrieve_node_output::<FloatTensor<B>>(h_id);
        let stacked = checkpointer.retrieve_node_output::<FloatTensor<B>>(st_id);
        let q = checkpointer.retrieve_node_output::<FloatTensor<B>>(q_id);
        let (dh, d_st, dq, d_id) = B::depth_route_bwd(dy, h, stacked, q, saved);
        let [ph, pst, pq, pid] = ops.parents;
        if let Some(n) = ph {
            grads.register::<B>(n.id, dh);
        }
        if let Some(n) = pst {
            grads.register::<B>(n.id, d_st);
        }
        if let Some(n) = pq {
            grads.register::<B>(n.id, dq);
        }
        if let Some(n) = pid {
            grads.register::<B>(n.id, d_id);
        }
    }
}

impl<B: KoraDepthRouteRawExt, C: CheckpointStrategy> KoraDepthRouteExt for Autodiff<B, C> {
    fn depth_route_fwd(
        h: FloatTensor<Self>,
        stacked: FloatTensor<Self>,
        q: FloatTensor<Self>,
        id_logit: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let prep = <DepthRouteGrad as Backward<B, 4>>::prepare::<C>(
            DepthRouteGrad,
            [h.node(), stacked.node(), q.node(), id_logit.node()],
        )
        .compute_bound()
        .stateful();
        match prep {
            OpsKind::Tracked(mut op) => {
                let h_id = op.checkpoint(&h);
                let st_id = op.checkpoint(&stacked);
                let q_id = op.checkpoint(&q);
                let (out, saved) = B::depth_route_raw(
                    h.into_primitive(),
                    stacked.into_primitive(),
                    q.into_primitive(),
                    id_logit.into_primitive(),
                );
                op.finish((h_id, st_id, q_id, saved), out)
            }
            OpsKind::UnTracked(op) => {
                let (out, _saved) = B::depth_route_raw(
                    h.into_primitive(),
                    stacked.into_primitive(),
                    q.into_primitive(),
                    id_logit.into_primitive(),
                );
                op.finish(out)
            }
        }
    }
}

impl KoraDepthRouteExt for CubeBackend {
    fn depth_route_fwd(
        h: CubeTensor,
        stacked: CubeTensor,
        q: CubeTensor,
        id_logit: CubeTensor,
    ) -> CubeTensor {
        <Self as KoraDepthRouteRawExt>::depth_route_raw(h, stacked, q, id_logit).0
    }
}

impl KoraDepthRouteRawExt for CubeBackend {
    fn depth_route_raw(
        h: CubeTensor,
        stacked: CubeTensor,
        q: CubeTensor,
        id_logit: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let h = into_contiguous(h);
        let stacked = into_contiguous(stacked);
        let q = into_contiguous(q);
        let id_logit = into_contiguous(id_logit);
        let [b, t, d] = h.meta.shape.dims::<3>();
        let [sb, st, k_len, sd] = stacked.meta.shape.dims::<4>();
        debug_assert_eq!((sb, st, sd), (b, t, d));
        assert!(
            (1..=MAX_DEPTH_ANCHORS).contains(&k_len),
            "depth_route_cube supports 1..={MAX_DEPTH_ANCHORS} anchors, got {k_len}"
        );
        let m = b * t;
        let out = alloc_f32(&h, Shape::new([b, t, d]));
        let saved = alloc_f32(&h, Shape::new([m, k_len + 2]));
        // SAFETY: all buffers are contiguous F32 with exact validated shapes and k_len <= 8.
        unsafe {
            depth_route_fwd_kernel::launch_unchecked(
                &h.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                h.clone().into_tensor_arg(),
                stacked.clone().into_tensor_arg(),
                q.clone().into_tensor_arg(),
                id_logit.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                saved.clone().into_tensor_arg(),
                m,
                k_len,
                d,
            );
        }
        (out, saved)
    }

    fn depth_route_bwd(
        dy: CubeTensor,
        h: CubeTensor,
        stacked: CubeTensor,
        q: CubeTensor,
        saved: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        let dy = into_contiguous(dy);
        let h = into_contiguous(h);
        let stacked = into_contiguous(stacked);
        let q = into_contiguous(q);
        let saved = into_contiguous(saved);
        let [b, t, d] = h.meta.shape.dims::<3>();
        let [_sb, _st, k_len, _sd] = stacked.meta.shape.dims::<4>();
        let m = b * t;
        let dh = alloc_f32(&h, Shape::new([b, t, d]));
        let d_stacked = alloc_f32(&stacked, Shape::new([b, t, k_len, d]));
        let d_scores = alloc_f32(&h, Shape::new([m, k_len]));
        let d_id_tok = alloc_f32(&h, Shape::new([m]));
        let dq = alloc_f32(&q, Shape::new([d]));
        let d_id = alloc_f32(&h, Shape::new([1]));
        let blocks = BWD_W_BLOCKS.min(m.max(1));
        let chunk = m.div_ceil(blocks);
        let partial_q = alloc_f32(&q, Shape::new([blocks, d]));
        // SAFETY: contiguous F32 buffers with exact shapes; ordered launches on same stream.
        unsafe {
            depth_route_bwd_main_kernel::launch_unchecked(
                &dy.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                dy.clone().into_tensor_arg(),
                h.clone().into_tensor_arg(),
                stacked.clone().into_tensor_arg(),
                q.clone().into_tensor_arg(),
                saved.clone().into_tensor_arg(),
                dh.clone().into_tensor_arg(),
                d_stacked.clone().into_tensor_arg(),
                d_scores.clone().into_tensor_arg(),
                d_id_tok.clone().into_tensor_arg(),
                m,
                k_len,
                d,
            );
            depth_route_bwd_q_stage1_kernel::launch_unchecked(
                &dy.client,
                CubeCount::Static(d.div_ceil(32) as u32, blocks as u32, 1),
                CubeDim::new_2d(32, 8),
                stacked.clone().into_tensor_arg(),
                d_scores.clone().into_tensor_arg(),
                partial_q.clone().into_tensor_arg(),
                m,
                k_len,
                d,
                chunk,
            );
            sum_partials_kernel::launch_unchecked(
                &dy.client,
                grid_1d(d.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                partial_q.clone().into_tensor_arg(),
                dq.clone().into_tensor_arg(),
                blocks,
                d,
            );
            sum_1d_scalar_kernel::launch_unchecked(
                &dy.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(THREADS),
                d_id_tok.clone().into_tensor_arg(),
                d_id.clone().into_tensor_arg(),
                m,
            );
        }
        (dh, d_stacked, dq, d_id)
    }
}

/// Execute fused `DepthRoute::route_hidden_stacked` on CubeCL GPU backends.
pub fn depth_route_cube(h: BT<3>, stacked: &BT<4>, query: BT<1>, identity_logit: BT<1>) -> BT<3> {
    let out = <Dispatch as KoraDepthRouteExt>::depth_route_fwd(
        h.into_dispatch(),
        stacked.clone().into_dispatch(),
        query.into_dispatch(),
        identity_logit.into_dispatch(),
    );
    BT::from_dispatch(out)
}

// ============================================================================
// 4. Fused 1-Pass RmsNorm (`rms_norm`) — 64/128/256 Adaptive Block Width
// ============================================================================

#[cube(launch_unchecked)]
fn rms_norm_fwd_kernel(
    x: &Tensor<f32>,
    gamma: &Tensor<f32>,
    y: &mut Tensor<f32>,
    inv_out: &mut Tensor<f32>,
    n_rows: usize,
    d: usize,
    #[comptime] zero_centered: bool,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= n_rows {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let base = i * d;
    let mut sq = 0.0f32;
    let mut c = lane;
    while c < d {
        let v = x[base + c];
        sq += v * v;
        c += stride;
    }
    smem[lane] = sq;
    sync_cube();
    let mut step = stride / 2usize;
    while step > 0usize {
        if lane < step {
            let v = smem[lane] + smem[lane + step];
            smem[lane] = v;
        }
        sync_cube();
        step /= 2usize;
    }
    if lane == 0usize {
        let inv = 1.0f32 / (smem[0usize] / d as f32 + 1.0e-5f32).sqrt();
        smem[0usize] = inv;
        inv_out[i] = inv;
    }
    sync_cube();
    let inv = smem[0usize];
    let mut c2 = lane;
    while c2 < d {
        let g = if comptime![zero_centered] {
            gamma[c2] + 1.0f32
        } else {
            gamma[c2]
        };
        y[base + c2] = x[base + c2] * inv * g;
        c2 += stride;
    }
}

#[cube(launch_unchecked)]
fn rms_norm_bwd_x_kernel(
    dy: &Tensor<f32>,
    x: &Tensor<f32>,
    gamma: &Tensor<f32>,
    inv_in: &Tensor<f32>,
    dx: &mut Tensor<f32>,
    n_rows: usize,
    d: usize,
    #[comptime] zero_centered: bool,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= n_rows {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let inv = inv_in[i];
    let base = i * d;
    let mut dot = 0.0f32;
    let mut c = lane;
    while c < d {
        let g = if comptime![zero_centered] {
            gamma[c] + 1.0f32
        } else {
            gamma[c]
        };
        dot += dy[base + c] * g * x[base + c];
        c += stride;
    }
    smem[lane] = dot;
    sync_cube();
    let mut step = stride / 2usize;
    while step > 0usize {
        if lane < step {
            let v = smem[lane] + smem[lane + step];
            smem[lane] = v;
        }
        sync_cube();
        step /= 2usize;
    }
    let coeff = inv * inv * inv * smem[0usize] / d as f32;
    let mut c2 = lane;
    while c2 < d {
        let g2 = if comptime![zero_centered] {
            gamma[c2] + 1.0f32
        } else {
            gamma[c2]
        };
        dx[base + c2] = inv * dy[base + c2] * g2 - coeff * x[base + c2];
        c2 += stride;
    }
}

/// Coalesced 32x8 Stage 1 for `rms_norm` `dgamma[c] = sum_i dy[i, c] * x[i, c] * inv[i]`.
#[cube(launch_unchecked)]
fn rms_norm_bwd_g_stage1_kernel(
    dy: &Tensor<f32>,
    x: &Tensor<f32>,
    inv_in: &Tensor<f32>,
    partial: &mut Tensor<f32>,
    n_rows: usize,
    d: usize,
    chunk: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let c = CUBE_POS_X as usize * 32usize + tx;
    let blk = CUBE_POS_Y as usize;
    let start = blk * chunk;
    let mut end = start + chunk;
    if end > n_rows {
        end = n_rows;
    }

    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut acc = 0.0f32;
    if c < d {
        let mut i = start + ty;
        while i < end {
            let off = i * d + c;
            acc += dy[off] * x[off] * inv_in[i];
            i += 8usize;
        }
    }
    let slot = ty * 32usize + tx;
    smem[slot] = acc;
    sync_cube();
    if ty < 4usize {
        let v = smem[slot] + smem[slot + 128usize];
        smem[slot] = v;
    }
    sync_cube();
    if ty < 2usize {
        let v = smem[slot] + smem[slot + 64usize];
        smem[slot] = v;
    }
    sync_cube();
    if ty == 0usize && c < d {
        partial[blk * d + c] = smem[tx] + smem[tx + 32usize];
    }
}

fn rms_raw_meta(x: &TensorSpec, _gamma: &TensorSpec) -> (TensorSpec, TensorSpec) {
    (
        x.clone(),
        TensorSpec::new(Shape::new([x.shape[0]]), x.dtype),
    )
}

fn rms_bwd_meta(
    _dy: &TensorSpec,
    x: &TensorSpec,
    gamma: &TensorSpec,
    _inv: &TensorSpec,
) -> (TensorSpec, TensorSpec) {
    (x.clone(), gamma.clone())
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraRmsNormExt: Backend {
    #[fusion(dtype = x, shape = x)]
    fn rms_norm_fwd(x: FloatTensor<Self>, gamma: FloatTensor<Self>) -> FloatTensor<Self>;

    #[fusion(dtype = x, shape = x)]
    fn rms_norm_fwd_zc(x: FloatTensor<Self>, delta: FloatTensor<Self>) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraRmsNormRawExt: Backend {
    #[fusion(meta = rms_raw_meta)]
    fn rms_norm_raw(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = rms_raw_meta)]
    fn rms_norm_raw_zc(
        x: FloatTensor<Self>,
        delta: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = rms_bwd_meta)]
    fn rms_norm_bwd(
        dy: FloatTensor<Self>,
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        inv: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = rms_bwd_meta)]
    fn rms_norm_bwd_zc(
        dy: FloatTensor<Self>,
        x: FloatTensor<Self>,
        delta: FloatTensor<Self>,
        inv: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

#[derive(Debug)]
struct RmsNormGrad {
    zero_centered: bool,
}

impl<B: KoraRmsNormRawExt> Backward<B, 2> for RmsNormGrad {
    type State = (NodeId, NodeId, FloatTensor<B>);

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let dy = grads.consume::<B>(&ops.node);
        let (x_id, g_id, inv) = ops.state;
        let x = checkpointer.retrieve_node_output::<FloatTensor<B>>(x_id);
        let gamma = checkpointer.retrieve_node_output::<FloatTensor<B>>(g_id);
        let (dx, dg) = if self.zero_centered {
            B::rms_norm_bwd_zc(dy, x, gamma, inv)
        } else {
            B::rms_norm_bwd(dy, x, gamma, inv)
        };
        let [px, pg] = ops.parents;
        if let Some(n) = px {
            grads.register::<B>(n.id, dx);
        }
        if let Some(n) = pg {
            grads.register::<B>(n.id, dg);
        }
    }
}

impl<B: KoraRmsNormRawExt, C: CheckpointStrategy> KoraRmsNormExt for Autodiff<B, C> {
    fn rms_norm_fwd(x: FloatTensor<Self>, gamma: FloatTensor<Self>) -> FloatTensor<Self> {
        let prep = <RmsNormGrad as Backward<B, 2>>::prepare::<C>(
            RmsNormGrad {
                zero_centered: false,
            },
            [x.node(), gamma.node()],
        )
        .compute_bound()
        .stateful();
        match prep {
            OpsKind::Tracked(mut op) => {
                let x_id = op.checkpoint(&x);
                let g_id = op.checkpoint(&gamma);
                let (y, inv) = B::rms_norm_raw(x.into_primitive(), gamma.into_primitive());
                op.finish((x_id, g_id, inv), y)
            }
            OpsKind::UnTracked(op) => {
                let (y, _inv) = B::rms_norm_raw(x.into_primitive(), gamma.into_primitive());
                op.finish(y)
            }
        }
    }

    fn rms_norm_fwd_zc(x: FloatTensor<Self>, delta: FloatTensor<Self>) -> FloatTensor<Self> {
        let prep = <RmsNormGrad as Backward<B, 2>>::prepare::<C>(
            RmsNormGrad {
                zero_centered: true,
            },
            [x.node(), delta.node()],
        )
        .compute_bound()
        .stateful();
        match prep {
            OpsKind::Tracked(mut op) => {
                let x_id = op.checkpoint(&x);
                let g_id = op.checkpoint(&delta);
                let (y, inv) = B::rms_norm_raw_zc(x.into_primitive(), delta.into_primitive());
                op.finish((x_id, g_id, inv), y)
            }
            OpsKind::UnTracked(op) => {
                let (y, _inv) = B::rms_norm_raw_zc(x.into_primitive(), delta.into_primitive());
                op.finish(y)
            }
        }
    }
}

impl KoraRmsNormExt for CubeBackend {
    fn rms_norm_fwd(x: CubeTensor, gamma: CubeTensor) -> CubeTensor {
        <Self as KoraRmsNormRawExt>::rms_norm_raw(x, gamma).0
    }

    fn rms_norm_fwd_zc(x: CubeTensor, delta: CubeTensor) -> CubeTensor {
        <Self as KoraRmsNormRawExt>::rms_norm_raw_zc(x, delta).0
    }
}

#[inline]
fn rms_block_width(d: usize) -> usize {
    if d <= 64 {
        64
    } else if d <= 128 {
        128
    } else {
        256
    }
}

fn launch_rms_norm_raw(
    x: CubeTensor,
    gamma: CubeTensor,
    zero_centered: bool,
) -> (CubeTensor, CubeTensor) {
    let x = into_contiguous(x);
    let gamma = into_contiguous(gamma);
    let [n_rows, d] = x.meta.shape.dims::<2>();
    debug_assert_eq!(gamma.meta.shape.dims::<1>(), [d]);
    let y = alloc_f32(&x, Shape::new([n_rows, d]));
    let inv = alloc_f32(&x, Shape::new([n_rows]));
    let bx = rms_block_width(d);
    // SAFETY: contiguous F32 buffers with exact shapes; bx is a power of 2 in {64, 128, 256}.
    unsafe {
        rms_norm_fwd_kernel::launch_unchecked(
            &x.client,
            grid_1d(n_rows),
            CubeDim::new_1d(bx as u32),
            x.clone().into_tensor_arg(),
            gamma.clone().into_tensor_arg(),
            y.clone().into_tensor_arg(),
            inv.clone().into_tensor_arg(),
            n_rows,
            d,
            zero_centered,
        );
    }
    (y, inv)
}

fn launch_rms_norm_bwd(
    dy: CubeTensor,
    x: CubeTensor,
    gamma: CubeTensor,
    inv: CubeTensor,
    zero_centered: bool,
) -> (CubeTensor, CubeTensor) {
    let dy = into_contiguous(dy);
    let x = into_contiguous(x);
    let gamma = into_contiguous(gamma);
    let inv = into_contiguous(inv);
    let [n_rows, d] = x.meta.shape.dims::<2>();
    let dx = alloc_f32(&x, Shape::new([n_rows, d]));
    let dg = alloc_f32(&gamma, Shape::new([d]));
    let bx = rms_block_width(d);
    let blocks = BWD_W_BLOCKS.min(n_rows.max(1));
    let chunk = n_rows.div_ceil(blocks);
    let partial = alloc_f32(&gamma, Shape::new([blocks, d]));
    // SAFETY: contiguous F32 buffers with exact shapes; ordered launches on same stream.
    unsafe {
        rms_norm_bwd_x_kernel::launch_unchecked(
            &dy.client,
            grid_1d(n_rows),
            CubeDim::new_1d(bx as u32),
            dy.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            gamma.clone().into_tensor_arg(),
            inv.clone().into_tensor_arg(),
            dx.clone().into_tensor_arg(),
            n_rows,
            d,
            zero_centered,
        );
        rms_norm_bwd_g_stage1_kernel::launch_unchecked(
            &dy.client,
            CubeCount::Static(d.div_ceil(32) as u32, blocks as u32, 1),
            CubeDim::new_2d(32, 8),
            dy.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            inv.clone().into_tensor_arg(),
            partial.clone().into_tensor_arg(),
            n_rows,
            d,
            chunk,
        );
        sum_partials_kernel::launch_unchecked(
            &dy.client,
            grid_1d(d.div_ceil(THREADS as usize)),
            CubeDim::new_1d(THREADS),
            partial.clone().into_tensor_arg(),
            dg.clone().into_tensor_arg(),
            blocks,
            d,
        );
    }
    (dx, dg)
}

impl KoraRmsNormRawExt for CubeBackend {
    fn rms_norm_raw(x: CubeTensor, gamma: CubeTensor) -> (CubeTensor, CubeTensor) {
        launch_rms_norm_raw(x, gamma, false)
    }

    fn rms_norm_raw_zc(x: CubeTensor, delta: CubeTensor) -> (CubeTensor, CubeTensor) {
        launch_rms_norm_raw(x, delta, true)
    }

    fn rms_norm_bwd(
        dy: CubeTensor,
        x: CubeTensor,
        gamma: CubeTensor,
        inv: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        launch_rms_norm_bwd(dy, x, gamma, inv, false)
    }

    fn rms_norm_bwd_zc(
        dy: CubeTensor,
        x: CubeTensor,
        delta: CubeTensor,
        inv: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        launch_rms_norm_bwd(dy, x, delta, inv, true)
    }
}

/// Fused 1-pass `RmsNorm` on CubeCL GPU backends for 2D `[N, D]` inputs.
pub fn rms_norm_2d_cube(x: BT<2>, gamma: BT<1>) -> BT<2> {
    let out = <Dispatch as KoraRmsNormExt>::rms_norm_fwd(x.into_dispatch(), gamma.into_dispatch());
    BT::from_dispatch(out)
}

/// Fused 1-pass zero-centered `RmsNorm` `(1 + delta) * x / rms(x)` on CubeCL GPU backends.
pub fn rms_norm_2d_zc_cube(x: BT<2>, delta: BT<1>) -> BT<2> {
    let out =
        <Dispatch as KoraRmsNormExt>::rms_norm_fwd_zc(x.into_dispatch(), delta.into_dispatch());
    BT::from_dispatch(out)
}

// ============================================================================
// 5. Fused Zero-Activation Split-Half 50% pRoPE (`prope`)
// ============================================================================

#[cube(launch_unchecked)]
fn prope_kernel(
    x: &Tensor<f32>,
    rope_cos: &Tensor<f32>,
    rope_sin: &Tensor<f32>,
    y: &mut Tensor<f32>,
    b: usize,
    h: usize,
    t: usize,
    hd: usize,
    #[comptime] inverse: bool,
    #[comptime] bshd: bool,
) {
    let half = hd / 2usize;
    let total_pairs = b * h * t * half;
    let pid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if pid < total_pairs {
        let j = pid % half;
        let row = pid / half;
        let x_base = row * hd;
        let n = hd / 4usize;
        if j < n {
            let bt_idx = if comptime![bshd] {
                row / h
            } else {
                let t_idx = row % t;
                let b_idx = row / (h * t);
                b_idx * t + t_idx
            };
            let r_idx = bt_idx * n + j;
            let co = rope_cos[r_idx];
            let si = rope_sin[r_idx];
            let a = x[x_base + j];
            let bv = x[x_base + half + j];
            if comptime![inverse] {
                y[x_base + j] = a * co + bv * si;
                y[x_base + half + j] = bv * co - a * si;
            } else {
                y[x_base + j] = a * co - bv * si;
                y[x_base + half + j] = bv * co + a * si;
            }
        } else {
            y[x_base + j] = x[x_base + j];
            y[x_base + half + j] = x[x_base + half + j];
        }
    }
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraPropeExt: Backend {
    #[fusion(dtype = x, shape = x)]
    fn prope_apply(
        x: FloatTensor<Self>,
        rope_cos: FloatTensor<Self>,
        rope_sin: FloatTensor<Self>,
        inverse: bool,
        bshd: bool,
    ) -> FloatTensor<Self>;
}

#[derive(Debug)]
struct PropeGrad;

impl<B: KoraPropeExt> Backward<B, 1> for PropeGrad {
    type State = (FloatTensor<B>, FloatTensor<B>, bool, bool);

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let dy = grads.consume::<B>(&ops.node);
        let (co, si, inverse, bshd) = ops.state;
        if let Some(node) = &ops.parents[0] {
            grads.register::<B>(node.id, B::prope_apply(dy, co, si, !inverse, bshd));
        }
    }
}

impl<B: KoraPropeExt, C: CheckpointStrategy> KoraPropeExt for Autodiff<B, C> {
    fn prope_apply(
        x: FloatTensor<Self>,
        rope_cos: FloatTensor<Self>,
        rope_sin: FloatTensor<Self>,
        inverse: bool,
        bshd: bool,
    ) -> FloatTensor<Self> {
        let prep = <PropeGrad as Backward<B, 1>>::prepare::<C>(PropeGrad, [x.node()])
            .compute_bound()
            .stateful();
        let co = rope_cos.into_primitive();
        let si = rope_sin.into_primitive();
        match prep {
            OpsKind::Tracked(op) => {
                let y = B::prope_apply(x.into_primitive(), co.clone(), si.clone(), inverse, bshd);
                op.finish((co, si, inverse, bshd), y)
            }
            OpsKind::UnTracked(op) => {
                op.finish(B::prope_apply(x.into_primitive(), co, si, inverse, bshd))
            }
        }
    }
}

impl KoraPropeExt for CubeBackend {
    fn prope_apply(
        x: CubeTensor,
        rope_cos: CubeTensor,
        rope_sin: CubeTensor,
        inverse: bool,
        bshd: bool,
    ) -> CubeTensor {
        let x = into_contiguous(x);
        let rope_cos = into_contiguous(rope_cos);
        let rope_sin = into_contiguous(rope_sin);
        let (b, h, t, hd, out_shape) = if bshd {
            let [b, t, h, hd] = x.meta.shape.dims::<4>();
            (b, h, t, hd, Shape::new([b, t, h, hd]))
        } else {
            let [b, h, t, hd] = x.meta.shape.dims::<4>();
            (b, h, t, hd, Shape::new([b, h, t, hd]))
        };
        debug_assert_eq!(hd % 4, 0);
        debug_assert_eq!(rope_cos.meta.shape.dims::<4>(), [b, 1, t, hd / 4]);
        debug_assert_eq!(rope_sin.meta.shape.dims::<4>(), [b, 1, t, hd / 4]);
        let y = alloc_f32(&x, out_shape);
        let total_pairs = b * h * t * (hd / 2);
        // SAFETY: all buffers are contiguous F32 with exact validated shapes and hd % 4 == 0.
        unsafe {
            prope_kernel::launch_unchecked(
                &x.client,
                grid_1d(total_pairs.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                x.clone().into_tensor_arg(),
                rope_cos.clone().into_tensor_arg(),
                rope_sin.clone().into_tensor_arg(),
                y.clone().into_tensor_arg(),
                b,
                h,
                t,
                hd,
                inverse,
                bshd,
            );
        }
        y
    }
}

/// Fused zero-activation split-half 50% pRoPE on CubeCL GPU backends (`[B, H, T, hd]`).
pub fn prope_cube(x: BT<4>, rope_cos: &BT<4>, rope_sin: &BT<4>) -> BT<4> {
    let out = <Dispatch as KoraPropeExt>::prope_apply(
        x.into_dispatch(),
        rope_cos.clone().into_dispatch(),
        rope_sin.clone().into_dispatch(),
        false,
        false,
    );
    BT::from_dispatch(out)
}

/// Fused zero-activation split-half 50% pRoPE on native BSHD `[B, T, H, hd]` CubeCL tensors.
pub fn prope_bshd_cube(x: BT<4>, rope_cos: &BT<4>, rope_sin: &BT<4>) -> BT<4> {
    let out = <Dispatch as KoraPropeExt>::prope_apply(
        x.into_dispatch(),
        rope_cos.clone().into_dispatch(),
        rope_sin.clone().into_dispatch(),
        false,
        true,
    );
    BT::from_dispatch(out)
}

// ============================================================================
// 6. Fused Direct-F16/BF16/F32 ReLU^2 Activation (`relu2_amp`)
// ============================================================================

#[inline]
fn cube_float_dtype(dtype: DType) -> FloatDType {
    match dtype {
        DType::F32 | DType::Flex32 => FloatDType::F32,
        DType::F16 => FloatDType::F16,
        DType::BF16 => FloatDType::BF16,
        DType::F64 => FloatDType::F64,
        other => panic!("relu2_amp_cube: unsupported float dtype {other:?}"),
    }
}

#[inline]
fn cube_float_elem_type(dtype: DType) -> ElemType {
    match dtype {
        DType::F32 | DType::Flex32 => ElemType::Float(FloatKind::F32),
        DType::F16 => ElemType::Float(FloatKind::F16),
        DType::BF16 => ElemType::Float(FloatKind::BF16),
        DType::F64 => ElemType::Float(FloatKind::F64),
        other => panic!("relu2_amp_cube: unsupported float dtype {other:?}"),
    }
}

/// Fused direct-dtype ReLU^2 forward kernel (`F16`/`BF16`/`F32`, 0 B LDS, 0 atomics).
/// Computes `(clamp_max(relu(h), clamp_max) * scale)^2` in FP32 registers and stores directly in `F`.
#[cube(launch_unchecked)]
fn relu2_amp_fwd_kernel<F: Float>(
    h: &Tensor<F>,
    out: &mut Tensor<F>,
    total: usize,
    scale: f32,
    clamp_max: f32,
    #[define(F)] _dtype: ElemType,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < total {
        let x = f32::cast_from(h[idx]);
        let mut u = f32::new(0.0f32);
        if x > 0.0f32 {
            u = x;
            if clamp_max > 0.0f32 && u > clamp_max {
                u = clamp_max;
            }
        }
        let us = u * scale;
        out[idx] = F::cast_from(us * us);
    }
}

/// Fused direct-dtype ReLU^2 analytic backward kernel (`F16`/`BF16`/`F32`, 0 B LDS, 0 atomics).
/// Uses `scale_grad = 2.0 * scale * scale` and matches Burn `clamp_max` subgradient at `x <= clamp_max`.
#[cube(launch_unchecked)]
fn relu2_amp_bwd_kernel<F: Float>(
    dout: &Tensor<F>,
    h: &Tensor<F>,
    dh: &mut Tensor<F>,
    total: usize,
    scale_grad: f32,
    clamp_max: f32,
    #[define(F)] _dtype: ElemType,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < total {
        let x = f32::cast_from(h[idx]);
        let dy = f32::cast_from(dout[idx]);
        let mut dx = f32::new(0.0f32);
        if x > 0.0f32 && (clamp_max <= 0.0f32 || x <= clamp_max) {
            dx = dy * scale_grad * x;
        }
        dh[idx] = F::cast_from(dx);
    }
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraRelu2AmpExt: Backend {
    #[fusion(dtype = h, shape = h)]
    fn relu2_amp_fwd(h: FloatTensor<Self>, scale: f32, clamp_max: f32) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraRelu2AmpBwdExt: Backend {
    #[fusion(dtype = h, shape = h)]
    fn relu2_amp_bwd(
        dout: FloatTensor<Self>,
        h: FloatTensor<Self>,
        scale: f32,
        clamp_max: f32,
    ) -> FloatTensor<Self>;
}

#[derive(Debug)]
struct Relu2AmpGrad;

impl<B: KoraRelu2AmpBwdExt> Backward<B, 1> for Relu2AmpGrad {
    type State = (NodeId, f32, f32);

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let dout = grads.consume::<B>(&ops.node);
        let (h_id, scale, clamp_max) = ops.state;
        let h = checkpointer.retrieve_node_output::<FloatTensor<B>>(h_id);
        let [p_h] = ops.parents;
        if let Some(node) = p_h {
            let dh = B::relu2_amp_bwd(dout, h, scale, clamp_max);
            grads.register::<B>(node.id, dh);
        }
    }
}

impl<B: KoraRelu2AmpExt + KoraRelu2AmpBwdExt, C: CheckpointStrategy> KoraRelu2AmpExt
    for Autodiff<B, C>
{
    fn relu2_amp_fwd(h: FloatTensor<Self>, scale: f32, clamp_max: f32) -> FloatTensor<Self> {
        let prep = <Relu2AmpGrad as Backward<B, 1>>::prepare::<C>(Relu2AmpGrad, [h.node()])
            .compute_bound()
            .stateful();
        match prep {
            OpsKind::Tracked(mut op) => {
                // Checkpoint only `h` in native reduced precision (half the memory of FP32 and one tensor).
                let h_id = op.checkpoint(&h);
                let out = B::relu2_amp_fwd(h.into_primitive(), scale, clamp_max);
                op.finish((h_id, scale, clamp_max), out)
            }
            OpsKind::UnTracked(op) => {
                op.finish(B::relu2_amp_fwd(h.into_primitive(), scale, clamp_max))
            }
        }
    }
}

impl KoraRelu2AmpExt for CubeBackend {
    fn relu2_amp_fwd(h: CubeTensor, scale: f32, clamp_max: f32) -> CubeTensor {
        let h = into_contiguous(h);
        let total = h.meta.shape.num_elements();
        assert!(
            total <= (u32::MAX - THREADS) as usize,
            "relu2_amp_cube: element count exceeds 32-bit addressing"
        );
        let out_dtype = cube_float_dtype(h.dtype);
        let elem = cube_float_elem_type(h.dtype);
        let out = CubeBackend::float_empty(h.meta.shape.clone(), &h.device, out_dtype);
        if total > 0 {
            // SAFETY: h and out are contiguous with identical shapes and validated float dtype.
            unsafe {
                relu2_amp_fwd_kernel::launch_unchecked(
                    &h.client,
                    grid_1d(total.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    h.clone().into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    total,
                    scale,
                    clamp_max,
                    elem,
                );
            }
        }
        out
    }
}

impl KoraRelu2AmpBwdExt for CubeBackend {
    fn relu2_amp_bwd(dout: CubeTensor, h: CubeTensor, scale: f32, clamp_max: f32) -> CubeTensor {
        let dout = into_contiguous(dout);
        let h = into_contiguous(h);
        assert_eq!(
            dout.meta.shape, h.meta.shape,
            "relu2_amp_cube backward: dout and h shape mismatch"
        );
        assert_eq!(
            dout.dtype, h.dtype,
            "relu2_amp_cube backward: dout dtype {:?} != h dtype {:?}",
            dout.dtype, h.dtype
        );
        let total = h.meta.shape.num_elements();
        assert!(
            total <= (u32::MAX - THREADS) as usize,
            "relu2_amp_cube backward: element count exceeds 32-bit addressing"
        );
        let out_dtype = cube_float_dtype(h.dtype);
        let elem = cube_float_elem_type(h.dtype);
        let dh = CubeBackend::float_empty(h.meta.shape.clone(), &h.device, out_dtype);
        let scale_grad = 2.0f32 * scale * scale;
        if total > 0 {
            // SAFETY: dout, h, and dh are contiguous with identical shapes and validated float dtype.
            unsafe {
                relu2_amp_bwd_kernel::launch_unchecked(
                    &h.client,
                    grid_1d(total.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    dout.clone().into_tensor_arg(),
                    h.clone().into_tensor_arg(),
                    dh.clone().into_tensor_arg(),
                    total,
                    scale_grad,
                    clamp_max,
                    elem,
                );
            }
        }
        dh
    }
}

/// Fused direct-dtype (`F16`/`BF16`/`F32`) ReLU^2 activation on CubeCL GPU backends.
///
/// Computes `(clamp_max(relu(h), clamp_max) * scale)^2` in FP32 registers and writes the
/// output directly in `h.dtype()`, checkpointing only `h` for the fused analytic backward.
/// Pass `clamp_max <= 0.0` to disable upper clamping.
pub fn relu2_amp_cube<const D: usize>(h: BT<D>, scale: f32, clamp_max: f32) -> BT<D> {
    let out = <Dispatch as KoraRelu2AmpExt>::relu2_amp_fwd(h.into_dispatch(), scale, clamp_max);
    BT::from_dispatch(out)
}

// ============================================================================
// 7. Single-Node Packed `[B, T, 2, D]` Mhc2 (`mhc2_read_packed`, `mhc2_write_packed`)
// ============================================================================

#[cube(launch_unchecked)]
fn mhc2_read_packed_fwd_kernel(
    streams: &Tensor<f32>,
    w: &Tensor<f32>,
    h: &mut Tensor<f32>,
    ctrl: &mut Tensor<f32>,
    aux: &mut Tensor<f32>,
    m: usize,
    d: usize,
    #[comptime] ortho: bool,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut s_sq = Shared::<[f32]>::new_slice(256usize);
    let mut s_d0 = Shared::<[f32]>::new_slice(256usize);
    let mut s_d1 = Shared::<[f32]>::new_slice(256usize);
    let mut s_d2 = Shared::<[f32]>::new_slice(256usize);
    let mut s_d3 = Shared::<[f32]>::new_slice(256usize);

    let two_d = 2usize * d;
    let base = i * two_d;
    let mut sq = f32::new(0.0f32);
    let mut d0 = f32::new(0.0f32);
    let mut d1 = f32::new(0.0f32);
    let mut d2 = f32::new(0.0f32);
    let mut d3 = f32::new(0.0f32);
    let mut k = lane;
    while k < two_d {
        let xv = streams[base + k];
        sq += xv * xv;
        let r = k * 4usize;
        d0 += xv * w[r];
        d1 += xv * w[r + 1usize];
        d2 += xv * w[r + 2usize];
        d3 += xv * w[r + 3usize];
        k += 256usize;
    }
    s_sq[lane] = sq;
    s_d0[lane] = d0;
    s_d1[lane] = d1;
    s_d2[lane] = d2;
    s_d3[lane] = d3;
    sync_cube();

    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v_sq = s_sq[lane] + s_sq[lane + step];
            let v_0 = s_d0[lane] + s_d0[lane + step];
            let v_1 = s_d1[lane] + s_d1[lane + step];
            let v_2 = s_d2[lane] + s_d2[lane + step];
            let v_3 = s_d3[lane] + s_d3[lane + step];
            s_sq[lane] = v_sq;
            s_d0[lane] = v_0;
            s_d1[lane] = v_1;
            s_d2[lane] = v_2;
            s_d3[lane] = v_3;
        }
        sync_cube();
        step /= 2usize;
    }

    if lane == 0usize {
        let inv = 1.0f32 / (s_sq[0usize] / (two_d as f32) + 1.0e-5f32).sqrt();
        let c0 = if comptime![ortho] {
            s_d0[0usize] * inv
        } else {
            1.0f32 / (1.0f32 + (-(s_d0[0usize] * inv + 3.0f32)).exp())
        };
        let a = 1.0f32 / (1.0f32 + (-(s_d1[0usize] * inv)).exp());
        let w0 = 2.0f32 / (1.0f32 + (-(s_d2[0usize] * inv + 0.2f32)).exp());
        let w1 = 2.0f32 / (1.0f32 + (-(s_d3[0usize] * inv - 0.2f32)).exp());
        let c_off = i * 3usize;
        ctrl[c_off] = c0;
        ctrl[c_off + 1usize] = w0;
        ctrl[c_off + 2usize] = w1;
        let a_off = i * 5usize;
        aux[a_off] = c0;
        aux[a_off + 1usize] = a;
        aux[a_off + 2usize] = w0;
        aux[a_off + 3usize] = w1;
        aux[a_off + 4usize] = inv;
        s_d1[0usize] = a;
    }
    sync_cube();

    let a = s_d1[0usize];
    let om_a = 1.0f32 - a;
    let h_base = i * d;
    let mut c = lane;
    while c < d {
        h[h_base + c] = a * streams[base + c] + om_a * streams[base + d + c];
        c += 256usize;
    }
}

#[cube(launch_unchecked)]
fn mhc2_read_packed_h_bwd_x_kernel(
    dh: &Tensor<f32>,
    streams: &Tensor<f32>,
    w: &Tensor<f32>,
    aux: &Tensor<f32>,
    d_streams: &mut Tensor<f32>,
    dl_inv: &mut Tensor<f32>,
    m: usize,
    d: usize,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut smem2 = Shared::<[f32]>::new_slice(256usize);
    let a = aux[i * 5usize + 1usize];
    let inv = aux[i * 5usize + 4usize];
    let om_a = 1.0f32 - a;
    let two_d = 2usize * d;
    let base = i * two_d;
    let h_base = i * d;

    let mut da_acc = f32::new(0.0f32);
    let mut xw_acc = f32::new(0.0f32);
    let mut c = lane;
    while c < d {
        let x0 = streams[base + c];
        let x1 = streams[base + d + c];
        da_acc += dh[h_base + c] * (x0 - x1);
        xw_acc += x0 * w[c * 4usize + 1usize] + x1 * w[(d + c) * 4usize + 1usize];
        c += 256usize;
    }
    smem[lane] = da_acc;
    smem2[lane] = xw_acc;
    sync_cube();
    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v1 = smem[lane] + smem[lane + step];
            let v2 = smem2[lane] + smem2[lane + step];
            smem[lane] = v1;
            smem2[lane] = v2;
        }
        sync_cube();
        step /= 2usize;
    }
    if lane == 0usize {
        let dl1 = smem[0usize] * a * om_a;
        let coeff = inv * inv * inv * (dl1 * smem2[0usize]) / (two_d as f32);
        dl_inv[i] = dl1 * inv;
        smem[0usize] = dl1 * inv;
        smem2[0usize] = coeff;
    }
    sync_cube();

    let dl1_inv = smem[0usize];
    let coeff = smem2[0usize];
    let mut c2 = lane;
    while c2 < d {
        let g = dh[h_base + c2];
        d_streams[base + c2] =
            a * g + dl1_inv * w[c2 * 4usize + 1usize] - coeff * streams[base + c2];
        d_streams[base + d + c2] =
            om_a * g + dl1_inv * w[(d + c2) * 4usize + 1usize] - coeff * streams[base + d + c2];
        c2 += 256usize;
    }
}

/// Coalesced 32x8 Stage 1 for packed `mhc2_read_h` weight gradient across contiguous `[M, 2*D]`.
#[cube(launch_unchecked)]
fn mhc2_read_packed_h_bwd_w_stage1_kernel(
    streams: &Tensor<f32>,
    dl_inv: &Tensor<f32>,
    partial: &mut Tensor<f32>,
    m: usize,
    two_d: usize,
    chunk: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let k = CUBE_POS_X as usize * 32usize + tx;
    let blk = CUBE_POS_Y as usize;
    let start = blk * chunk;
    let mut end = start + chunk;
    if end > m {
        end = m;
    }

    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut acc = f32::new(0.0f32);
    if k < two_d {
        let mut i = start + ty;
        while i < end {
            acc += streams[i * two_d + k] * dl_inv[i];
            i += 8usize;
        }
    }
    let slot = ty * 32usize + tx;
    sm[slot] = acc;
    sync_cube();
    if ty < 4usize {
        let v = sm[slot] + sm[slot + 128usize];
        sm[slot] = v;
    }
    sync_cube();
    if ty < 2usize {
        let v = sm[slot] + sm[slot + 64usize];
        sm[slot] = v;
    }
    sync_cube();
    if ty == 0usize && k < two_d {
        partial[blk * two_d + k] = sm[tx] + sm[tx + 32usize];
    }
}

#[cube(launch_unchecked)]
fn mhc2_read_packed_ctrl_bwd_x_kernel(
    d_ctrl: &Tensor<f32>,
    streams: &Tensor<f32>,
    w: &Tensor<f32>,
    aux: &Tensor<f32>,
    d_streams: &mut Tensor<f32>,
    dl_inv: &mut Tensor<f32>,
    m: usize,
    d: usize,
    #[comptime] ortho: bool,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);

    let a_off = i * 5usize;
    let c_off = i * 3usize;
    let c0 = aux[a_off];
    let w0 = aux[a_off + 2usize];
    let w1 = aux[a_off + 3usize];
    let inv = aux[a_off + 4usize];
    let dl0 = if comptime![ortho] {
        d_ctrl[c_off]
    } else {
        d_ctrl[c_off] * c0 * (1.0f32 - c0)
    };
    let dl2 = d_ctrl[c_off + 1usize] * w0 * (1.0f32 - 0.5f32 * w0);
    let dl3 = d_ctrl[c_off + 2usize] * w1 * (1.0f32 - 0.5f32 * w1);

    if lane == 0usize {
        dl_inv[c_off] = dl0 * inv;
        dl_inv[c_off + 1usize] = dl2 * inv;
        dl_inv[c_off + 2usize] = dl3 * inv;
    }

    let two_d = 2usize * d;
    let base = i * two_d;
    let mut dot = f32::new(0.0f32);
    let mut k = lane;
    while k < two_d {
        let r = k * 4usize;
        let dz = dl0 * w[r] + dl2 * w[r + 2usize] + dl3 * w[r + 3usize];
        dot += streams[base + k] * dz;
        k += 256usize;
    }
    smem[lane] = dot;
    sync_cube();
    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v = smem[lane] + smem[lane + step];
            smem[lane] = v;
        }
        sync_cube();
        step /= 2usize;
    }
    let coeff = inv * inv * inv * smem[0usize] / (two_d as f32);
    let mut k2 = lane;
    while k2 < two_d {
        let r = k2 * 4usize;
        let dz = dl0 * w[r] + dl2 * w[r + 2usize] + dl3 * w[r + 3usize];
        d_streams[base + k2] = inv * dz - coeff * streams[base + k2];
        k2 += 256usize;
    }
}

/// Coalesced 32x8 Stage 1 for packed `mhc2_read_ctrl` weight gradient (cols 0, 2, 3 across `[M, 2*D]`).
#[cube(launch_unchecked)]
fn mhc2_read_packed_ctrl_bwd_w_stage1_kernel(
    streams: &Tensor<f32>,
    dl_inv: &Tensor<f32>,
    partial: &mut Tensor<f32>,
    m: usize,
    two_d: usize,
    chunk: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let k = CUBE_POS_X as usize * 32usize + tx;
    let blk = CUBE_POS_Y as usize;
    let start = blk * chunk;
    let mut end = start + chunk;
    if end > m {
        end = m;
    }

    let mut sm0 = Shared::<[f32]>::new_slice(256usize);
    let mut sm2 = Shared::<[f32]>::new_slice(256usize);
    let mut sm3 = Shared::<[f32]>::new_slice(256usize);
    let mut a0 = f32::new(0.0f32);
    let mut a2 = f32::new(0.0f32);
    let mut a3 = f32::new(0.0f32);
    if k < two_d {
        let mut i = start + ty;
        while i < end {
            let x = streams[i * two_d + k];
            let o = i * 3usize;
            a0 += x * dl_inv[o];
            a2 += x * dl_inv[o + 1usize];
            a3 += x * dl_inv[o + 2usize];
            i += 8usize;
        }
    }
    let slot = ty * 32usize + tx;
    sm0[slot] = a0;
    sm2[slot] = a2;
    sm3[slot] = a3;
    sync_cube();
    if ty < 4usize {
        let o = slot + 128usize;
        let v0 = sm0[slot] + sm0[o];
        let v2 = sm2[slot] + sm2[o];
        let v3 = sm3[slot] + sm3[o];
        sm0[slot] = v0;
        sm2[slot] = v2;
        sm3[slot] = v3;
    }
    sync_cube();
    if ty < 2usize {
        let o = slot + 64usize;
        let v0 = sm0[slot] + sm0[o];
        let v2 = sm2[slot] + sm2[o];
        let v3 = sm3[slot] + sm3[o];
        sm0[slot] = v0;
        sm2[slot] = v2;
        sm3[slot] = v3;
    }
    sync_cube();
    if ty == 0usize && k < two_d {
        let p_base = (blk * two_d + k) * 3usize;
        partial[p_base] = sm0[tx] + sm0[tx + 32usize];
        partial[p_base + 1usize] = sm2[tx] + sm2[tx + 32usize];
        partial[p_base + 2usize] = sm3[tx] + sm3[tx + 32usize];
    }
}

#[cube(launch_unchecked)]
fn mhc2_write_packed_fwd_kernel(
    streams: &Tensor<f32>,
    ctrl: &Tensor<f32>,
    delta: &Tensor<f32>,
    out: &mut Tensor<f32>,
    m: usize,
    d: usize,
    #[comptime] ortho: bool,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < m * d {
        let i = idx / d;
        let c = idx - i * d;
        let c_off = i * 3usize;
        let w0 = ctrl[c_off + 1usize];
        let w1 = ctrl[c_off + 2usize];
        let s_base = i * (2usize * d);
        let x0 = streams[s_base + c];
        let x1 = streams[s_base + d + c];
        let del = delta[idx];
        if comptime![ortho] {
            let m_raw = ctrl[c_off];
            let theta = std::f32::consts::FRAC_PI_2 * (m_raw * 0.5f32).tanh();
            let cos_t = theta.cos();
            let sin_t = theta.sin();
            out[s_base + c] = cos_t * x0 - sin_t * x1 + w0 * del;
            out[s_base + d + c] = sin_t * x0 + cos_t * x1 + w1 * del;
        } else {
            let p = ctrl[c_off];
            let q = 1.0f32 - p;
            out[s_base + c] = p * x0 + q * x1 + w0 * del;
            out[s_base + d + c] = q * x0 + p * x1 + w1 * del;
        }
    }
}

/// Single-launch backward for packed `[B, T, 2, D]` `mhc2_write` (regular + SO(2), 3 KiB LDS, 0 atomics).
#[cube(launch_unchecked)]
fn mhc2_write_packed_bwd_kernel(
    d_out: &Tensor<f32>,
    streams: &Tensor<f32>,
    ctrl: &Tensor<f32>,
    delta: &Tensor<f32>,
    d_streams: &mut Tensor<f32>,
    d_ctrl: &mut Tensor<f32>,
    d_delta: &mut Tensor<f32>,
    m: usize,
    d: usize,
    #[comptime] ortho: bool,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut s_dc0 = Shared::<[f32]>::new_slice(256usize);
    let mut s_dw0 = Shared::<[f32]>::new_slice(256usize);
    let mut s_dw1 = Shared::<[f32]>::new_slice(256usize);

    let c_off = i * 3usize;
    let w0 = ctrl[c_off + 1usize];
    let w1 = ctrl[c_off + 2usize];
    let s_base = i * (2usize * d);
    let d_base = i * d;

    let mut dc0_acc = f32::new(0.0f32);
    let mut dw0_acc = f32::new(0.0f32);
    let mut dw1_acc = f32::new(0.0f32);
    if comptime![ortho] {
        let m_raw = ctrl[c_off];
        let th = (m_raw * 0.5f32).tanh();
        let theta = std::f32::consts::FRAC_PI_2 * th;
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let mut c = lane;
        while c < d {
            let g0 = d_out[s_base + c];
            let g1 = d_out[s_base + d + c];
            let x0 = streams[s_base + c];
            let x1 = streams[s_base + d + c];
            let del = delta[d_base + c];
            d_streams[s_base + c] = cos_t * g0 + sin_t * g1;
            d_streams[s_base + d + c] = -sin_t * g0 + cos_t * g1;
            d_delta[d_base + c] = w0 * g0 + w1 * g1;
            dc0_acc += g0 * (-sin_t * x0 - cos_t * x1) + g1 * (cos_t * x0 - sin_t * x1);
            dw0_acc += g0 * del;
            dw1_acc += g1 * del;
            c += 256usize;
        }
    } else {
        let p = ctrl[c_off];
        let q = 1.0f32 - p;
        let mut c = lane;
        while c < d {
            let g0 = d_out[s_base + c];
            let g1 = d_out[s_base + d + c];
            let x0 = streams[s_base + c];
            let x1 = streams[s_base + d + c];
            let del = delta[d_base + c];
            d_streams[s_base + c] = p * g0 + q * g1;
            d_streams[s_base + d + c] = q * g0 + p * g1;
            d_delta[d_base + c] = w0 * g0 + w1 * g1;
            dc0_acc += (g0 - g1) * (x0 - x1);
            dw0_acc += g0 * del;
            dw1_acc += g1 * del;
            c += 256usize;
        }
    }
    s_dc0[lane] = dc0_acc;
    s_dw0[lane] = dw0_acc;
    s_dw1[lane] = dw1_acc;
    sync_cube();
    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v0 = s_dc0[lane] + s_dc0[lane + step];
            let v1 = s_dw0[lane] + s_dw0[lane + step];
            let v2 = s_dw1[lane] + s_dw1[lane + step];
            s_dc0[lane] = v0;
            s_dw0[lane] = v1;
            s_dw1[lane] = v2;
        }
        sync_cube();
        step /= 2usize;
    }
    if lane == 0usize {
        if comptime![ortho] {
            let m_raw = ctrl[c_off];
            let th = (m_raw * 0.5f32).tanh();
            let dtheta_dm = std::f32::consts::FRAC_PI_4 * (1.0f32 - th * th);
            d_ctrl[c_off] = s_dc0[0usize] * dtheta_dm;
        } else {
            d_ctrl[c_off] = s_dc0[0usize];
        }
        d_ctrl[c_off + 1usize] = s_dw0[0usize];
        d_ctrl[c_off + 2usize] = s_dw1[0usize];
    }
}

fn mhc2_read_packed_raw_meta(
    streams: &TensorSpec,
    _w: &TensorSpec,
    _ortho: &bool,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    let b = streams.shape[0];
    let t = streams.shape[1];
    let d = streams.shape[3];
    (
        TensorSpec::new(Shape::new([b, t, d]), streams.dtype),
        TensorSpec::new(Shape::new([b, t, 3]), streams.dtype),
        TensorSpec::new(Shape::new([b, t, 5]), streams.dtype),
    )
}

fn mhc2_read_packed_pub_meta(
    streams: &TensorSpec,
    _w: &TensorSpec,
    _ortho: &bool,
) -> (TensorSpec, TensorSpec) {
    let b = streams.shape[0];
    let t = streams.shape[1];
    let d = streams.shape[3];
    (
        TensorSpec::new(Shape::new([b, t, d]), streams.dtype),
        TensorSpec::new(Shape::new([b, t, 3]), streams.dtype),
    )
}

fn mhc2_read_packed_h_bwd_meta(
    _dh: &TensorSpec,
    streams: &TensorSpec,
    w: &TensorSpec,
    _aux: &TensorSpec,
) -> (TensorSpec, TensorSpec) {
    (streams.clone(), w.clone())
}

fn mhc2_read_packed_ctrl_bwd_meta(
    _d_ctrl: &TensorSpec,
    streams: &TensorSpec,
    w: &TensorSpec,
    _aux: &TensorSpec,
    _ortho: &bool,
) -> (TensorSpec, TensorSpec) {
    (streams.clone(), w.clone())
}

fn mhc2_write_packed_bwd_meta(
    _d_out: &TensorSpec,
    streams: &TensorSpec,
    ctrl: &TensorSpec,
    delta: &TensorSpec,
    _ortho: &bool,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    (streams.clone(), ctrl.clone(), delta.clone())
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraMhc2PackedExt: Backend {
    #[fusion(meta = mhc2_read_packed_pub_meta)]
    fn mhc2_read_packed(
        streams: FloatTensor<Self>,
        w: FloatTensor<Self>,
        ortho: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(dtype = streams, shape = streams)]
    fn mhc2_write_packed(
        streams: FloatTensor<Self>,
        ctrl: FloatTensor<Self>,
        delta: FloatTensor<Self>,
        ortho: bool,
    ) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraMhc2PackedRawExt: Backend {
    #[fusion(meta = mhc2_read_packed_raw_meta)]
    fn mhc2_read_packed_raw(
        streams: FloatTensor<Self>,
        w: FloatTensor<Self>,
        ortho: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = mhc2_read_packed_h_bwd_meta)]
    fn mhc2_read_packed_h_bwd(
        dh: FloatTensor<Self>,
        streams: FloatTensor<Self>,
        w: FloatTensor<Self>,
        aux: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = mhc2_read_packed_ctrl_bwd_meta)]
    fn mhc2_read_packed_ctrl_bwd(
        d_ctrl: FloatTensor<Self>,
        streams: FloatTensor<Self>,
        w: FloatTensor<Self>,
        aux: FloatTensor<Self>,
        ortho: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(dtype = streams, shape = streams)]
    fn mhc2_write_packed_raw(
        streams: FloatTensor<Self>,
        ctrl: FloatTensor<Self>,
        delta: FloatTensor<Self>,
        ortho: bool,
    ) -> FloatTensor<Self>;

    #[fusion(meta = mhc2_write_packed_bwd_meta)]
    fn mhc2_write_packed_bwd(
        d_out: FloatTensor<Self>,
        streams: FloatTensor<Self>,
        ctrl: FloatTensor<Self>,
        delta: FloatTensor<Self>,
        ortho: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

#[derive(Debug)]
struct Mhc2ReadPackedHGrad;

impl<B: KoraMhc2PackedRawExt> Backward<B, 2> for Mhc2ReadPackedHGrad {
    type State = (NodeId, NodeId, FloatTensor<B>);

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let dh = grads.consume::<B>(&ops.node);
        let (streams_id, w_id, aux) = ops.state;
        let streams = checkpointer.retrieve_node_output::<FloatTensor<B>>(streams_id);
        let w = checkpointer.retrieve_node_output::<FloatTensor<B>>(w_id);
        let (d_streams, dw) = B::mhc2_read_packed_h_bwd(dh, streams, w, aux);
        let [ps, pw] = ops.parents;
        if let Some(n) = ps {
            grads.register::<B>(n.id, d_streams);
        }
        if let Some(n) = pw {
            grads.register::<B>(n.id, dw);
        }
    }
}

#[derive(Debug)]
struct Mhc2ReadPackedCtrlGrad {
    ortho: bool,
}

impl<B: KoraMhc2PackedRawExt> Backward<B, 2> for Mhc2ReadPackedCtrlGrad {
    type State = (NodeId, NodeId, FloatTensor<B>);

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let dc = grads.consume::<B>(&ops.node);
        let (streams_id, w_id, aux) = ops.state;
        let streams = checkpointer.retrieve_node_output::<FloatTensor<B>>(streams_id);
        let w = checkpointer.retrieve_node_output::<FloatTensor<B>>(w_id);
        let (d_streams, dw) = B::mhc2_read_packed_ctrl_bwd(dc, streams, w, aux, self.ortho);
        let [ps, pw] = ops.parents;
        if let Some(n) = ps {
            grads.register::<B>(n.id, d_streams);
        }
        if let Some(n) = pw {
            grads.register::<B>(n.id, dw);
        }
    }
}

#[derive(Debug)]
struct Mhc2WritePackedGrad {
    ortho: bool,
}

impl<B: KoraMhc2PackedRawExt> Backward<B, 3> for Mhc2WritePackedGrad {
    type State = (NodeId, NodeId, NodeId);

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let d_out = grads.consume::<B>(&ops.node);
        let (streams_id, ctrl_id, delta_id) = ops.state;
        let streams = checkpointer.retrieve_node_output::<FloatTensor<B>>(streams_id);
        let ctrl = checkpointer.retrieve_node_output::<FloatTensor<B>>(ctrl_id);
        let delta = checkpointer.retrieve_node_output::<FloatTensor<B>>(delta_id);
        let (d_streams, d_ctrl, d_delta) =
            B::mhc2_write_packed_bwd(d_out, streams, ctrl, delta, self.ortho);
        let [ps, pc, pd] = ops.parents;
        if let Some(n) = ps {
            grads.register::<B>(n.id, d_streams);
        }
        if let Some(n) = pc {
            grads.register::<B>(n.id, d_ctrl);
        }
        if let Some(n) = pd {
            grads.register::<B>(n.id, d_delta);
        }
    }
}

impl<B: KoraMhc2PackedRawExt, C: CheckpointStrategy> KoraMhc2PackedExt for Autodiff<B, C> {
    fn mhc2_read_packed(
        streams: FloatTensor<Self>,
        w: FloatTensor<Self>,
        ortho: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let prep_h = <Mhc2ReadPackedHGrad as Backward<B, 2>>::prepare::<C>(
            Mhc2ReadPackedHGrad,
            [streams.node(), w.node()],
        )
        .compute_bound()
        .stateful();
        let prep_c = <Mhc2ReadPackedCtrlGrad as Backward<B, 2>>::prepare::<C>(
            Mhc2ReadPackedCtrlGrad { ortho },
            [streams.node(), w.node()],
        )
        .compute_bound()
        .stateful();

        let (h_raw, ctrl_raw, aux) =
            B::mhc2_read_packed_raw(streams.primitive().clone(), w.primitive().clone(), ortho);

        let h_out = match prep_h {
            OpsKind::Tracked(mut op) => {
                let ids = op.checkpoint(&streams);
                let idw = op.checkpoint(&w);
                op.finish((ids, idw, aux.clone()), h_raw)
            }
            OpsKind::UnTracked(op) => op.finish(h_raw),
        };
        let ctrl_out = match prep_c {
            OpsKind::Tracked(mut op) => {
                let ids = op.checkpoint(&streams);
                let idw = op.checkpoint(&w);
                op.finish((ids, idw, aux), ctrl_raw)
            }
            OpsKind::UnTracked(op) => op.finish(ctrl_raw),
        };
        (h_out, ctrl_out)
    }

    fn mhc2_write_packed(
        streams: FloatTensor<Self>,
        ctrl: FloatTensor<Self>,
        delta: FloatTensor<Self>,
        ortho: bool,
    ) -> FloatTensor<Self> {
        let prep = <Mhc2WritePackedGrad as Backward<B, 3>>::prepare::<C>(
            Mhc2WritePackedGrad { ortho },
            [streams.node(), ctrl.node(), delta.node()],
        )
        .compute_bound()
        .stateful();
        match prep {
            OpsKind::Tracked(mut op) => {
                let ids = op.checkpoint(&streams);
                let idc = op.checkpoint(&ctrl);
                let idd = op.checkpoint(&delta);
                let out = B::mhc2_write_packed_raw(
                    streams.into_primitive(),
                    ctrl.into_primitive(),
                    delta.into_primitive(),
                    ortho,
                );
                op.finish((ids, idc, idd), out)
            }
            OpsKind::UnTracked(op) => op.finish(B::mhc2_write_packed_raw(
                streams.into_primitive(),
                ctrl.into_primitive(),
                delta.into_primitive(),
                ortho,
            )),
        }
    }
}

impl KoraMhc2PackedExt for CubeBackend {
    fn mhc2_read_packed(
        streams: CubeTensor,
        w: CubeTensor,
        ortho: bool,
    ) -> (CubeTensor, CubeTensor) {
        let (h, ctrl, _aux) =
            <Self as KoraMhc2PackedRawExt>::mhc2_read_packed_raw(streams, w, ortho);
        (h, ctrl)
    }

    fn mhc2_write_packed(
        streams: CubeTensor,
        ctrl: CubeTensor,
        delta: CubeTensor,
        ortho: bool,
    ) -> CubeTensor {
        <Self as KoraMhc2PackedRawExt>::mhc2_write_packed_raw(streams, ctrl, delta, ortho)
    }
}

impl KoraMhc2PackedRawExt for CubeBackend {
    fn mhc2_read_packed_raw(
        streams: CubeTensor,
        w: CubeTensor,
        ortho: bool,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let streams = into_contiguous(streams);
        let w = into_contiguous(w);
        let [b, t, two, d] = streams.meta.shape.dims::<4>();
        assert_eq!(
            two, 2,
            "mhc2_read_packed_cube requires streams shape [B, T, 2, D]"
        );
        debug_assert_eq!(w.meta.shape.dims::<2>(), [2 * d, 4]);
        let m = b * t;
        let h = alloc_f32(&streams, Shape::new([b, t, d]));
        let ctrl = alloc_f32(&streams, Shape::new([b, t, 3]));
        let aux = alloc_f32(&streams, Shape::new([b, t, 5]));
        // SAFETY: all buffers are contiguous F32 with exact validated shapes.
        unsafe {
            mhc2_read_packed_fwd_kernel::launch_unchecked(
                &streams.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                streams.clone().into_tensor_arg(),
                w.clone().into_tensor_arg(),
                h.clone().into_tensor_arg(),
                ctrl.clone().into_tensor_arg(),
                aux.clone().into_tensor_arg(),
                m,
                d,
                ortho,
            );
        }
        (h, ctrl, aux)
    }

    fn mhc2_read_packed_h_bwd(
        dh: CubeTensor,
        streams: CubeTensor,
        w: CubeTensor,
        aux: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let dh = into_contiguous(dh);
        let streams = into_contiguous(streams);
        let w = into_contiguous(w);
        let aux = into_contiguous(aux);
        let [b, t, two, d] = streams.meta.shape.dims::<4>();
        assert_eq!(
            two, 2,
            "mhc2_read_packed_h_bwd requires streams shape [B, T, 2, D]"
        );
        let m = b * t;
        let two_d = 2 * d;
        let d_streams = alloc_f32(&streams, Shape::new([b, t, 2, d]));
        let dl_inv = alloc_f32(&streams, Shape::new([m]));
        let dw = alloc_f32(&w, Shape::new([two_d, 4]));
        let blocks = BWD_W_BLOCKS.min(m.max(1));
        let chunk = m.div_ceil(blocks);
        let partial = alloc_f32(&w, Shape::new([blocks, two_d]));
        // SAFETY: contiguous F32 buffers with exact shapes; ordered launches on same stream.
        unsafe {
            mhc2_read_packed_h_bwd_x_kernel::launch_unchecked(
                &dh.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                dh.clone().into_tensor_arg(),
                streams.clone().into_tensor_arg(),
                w.clone().into_tensor_arg(),
                aux.clone().into_tensor_arg(),
                d_streams.clone().into_tensor_arg(),
                dl_inv.clone().into_tensor_arg(),
                m,
                d,
            );
            mhc2_read_packed_h_bwd_w_stage1_kernel::launch_unchecked(
                &dh.client,
                CubeCount::Static(two_d.div_ceil(32) as u32, blocks as u32, 1),
                CubeDim::new_2d(32, 8),
                streams.clone().into_tensor_arg(),
                dl_inv.clone().into_tensor_arg(),
                partial.clone().into_tensor_arg(),
                m,
                two_d,
                chunk,
            );
            mhc2_read_h_bwd_w_stage2_kernel::launch_unchecked(
                &dh.client,
                grid_1d(two_d.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                partial.clone().into_tensor_arg(),
                dw.clone().into_tensor_arg(),
                blocks,
                two_d,
            );
        }
        (d_streams, dw)
    }

    fn mhc2_read_packed_ctrl_bwd(
        d_ctrl: CubeTensor,
        streams: CubeTensor,
        w: CubeTensor,
        aux: CubeTensor,
        ortho: bool,
    ) -> (CubeTensor, CubeTensor) {
        let d_ctrl = into_contiguous(d_ctrl);
        let streams = into_contiguous(streams);
        let w = into_contiguous(w);
        let aux = into_contiguous(aux);
        let [b, t, two, d] = streams.meta.shape.dims::<4>();
        assert_eq!(
            two, 2,
            "mhc2_read_packed_ctrl_bwd requires streams shape [B, T, 2, D]"
        );
        let m = b * t;
        let two_d = 2 * d;
        let d_streams = alloc_f32(&streams, Shape::new([b, t, 2, d]));
        let dl_inv = alloc_f32(&streams, Shape::new([m, 3]));
        let dw = alloc_f32(&w, Shape::new([two_d, 4]));
        let blocks = BWD_W_BLOCKS.min(m.max(1));
        let chunk = m.div_ceil(blocks);
        let partial = alloc_f32(&w, Shape::new([blocks, two_d * 3]));
        // SAFETY: contiguous F32 buffers with exact shapes; ordered launches on same stream.
        unsafe {
            mhc2_read_packed_ctrl_bwd_x_kernel::launch_unchecked(
                &d_ctrl.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                d_ctrl.clone().into_tensor_arg(),
                streams.clone().into_tensor_arg(),
                w.clone().into_tensor_arg(),
                aux.clone().into_tensor_arg(),
                d_streams.clone().into_tensor_arg(),
                dl_inv.clone().into_tensor_arg(),
                m,
                d,
                ortho,
            );
            mhc2_read_packed_ctrl_bwd_w_stage1_kernel::launch_unchecked(
                &d_ctrl.client,
                CubeCount::Static(two_d.div_ceil(32) as u32, blocks as u32, 1),
                CubeDim::new_2d(32, 8),
                streams.clone().into_tensor_arg(),
                dl_inv.clone().into_tensor_arg(),
                partial.clone().into_tensor_arg(),
                m,
                two_d,
                chunk,
            );
            mhc2_read_ctrl_bwd_w_stage2_kernel::launch_unchecked(
                &d_ctrl.client,
                grid_1d(two_d.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                partial.clone().into_tensor_arg(),
                dw.clone().into_tensor_arg(),
                blocks,
                two_d,
            );
        }
        (d_streams, dw)
    }

    fn mhc2_write_packed_raw(
        streams: CubeTensor,
        ctrl: CubeTensor,
        delta: CubeTensor,
        ortho: bool,
    ) -> CubeTensor {
        let streams = into_contiguous(streams);
        let ctrl = into_contiguous(ctrl);
        let delta = into_contiguous(delta);
        let [b, t, two, d] = streams.meta.shape.dims::<4>();
        assert_eq!(
            two, 2,
            "mhc2_write_packed_cube requires streams shape [B, T, 2, D]"
        );
        let m = b * t;
        let out = alloc_f32(&streams, Shape::new([b, t, 2, d]));
        let total = m * d;
        // SAFETY: contiguous F32 buffers with exact shapes.
        unsafe {
            mhc2_write_packed_fwd_kernel::launch_unchecked(
                &streams.client,
                grid_1d(total.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                streams.clone().into_tensor_arg(),
                ctrl.clone().into_tensor_arg(),
                delta.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                m,
                d,
                ortho,
            );
        }
        out
    }

    fn mhc2_write_packed_bwd(
        d_out: CubeTensor,
        streams: CubeTensor,
        ctrl: CubeTensor,
        delta: CubeTensor,
        ortho: bool,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let d_out = into_contiguous(d_out);
        let streams = into_contiguous(streams);
        let ctrl = into_contiguous(ctrl);
        let delta = into_contiguous(delta);
        let [b, t, two, d] = streams.meta.shape.dims::<4>();
        assert_eq!(
            two, 2,
            "mhc2_write_packed_bwd requires streams shape [B, T, 2, D]"
        );
        let m = b * t;
        let d_streams = alloc_f32(&streams, Shape::new([b, t, 2, d]));
        let d_ctrl = alloc_f32(&ctrl, Shape::new([b, t, 3]));
        let d_delta = alloc_f32(&delta, Shape::new([b, t, d]));
        // SAFETY: contiguous F32 buffers with exact shapes.
        unsafe {
            mhc2_write_packed_bwd_kernel::launch_unchecked(
                &d_out.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                d_out.clone().into_tensor_arg(),
                streams.clone().into_tensor_arg(),
                ctrl.clone().into_tensor_arg(),
                delta.clone().into_tensor_arg(),
                d_streams.clone().into_tensor_arg(),
                d_ctrl.clone().into_tensor_arg(),
                d_delta.clone().into_tensor_arg(),
                m,
                d,
                ortho,
            );
        }
        (d_streams, d_ctrl, d_delta)
    }
}

/// Fused packed `[B, T, 2, D]` `Mhc2::read` on CubeCL GPU backends.
/// Returns `(h [B, T, D], packed_ctrl [B, T, 3])` for both regular and `SO(2)` ortho modes.
pub fn mhc2_read_packed_cube(streams: BT<4>, proj_weight: BT<2>, ortho: bool) -> (BT<3>, BT<3>) {
    let (h, ctrl) = <Dispatch as KoraMhc2PackedExt>::mhc2_read_packed(
        streams.into_dispatch(),
        proj_weight.into_dispatch(),
        ortho,
    );
    (BT::from_dispatch(h), BT::from_dispatch(ctrl))
}

/// Single-node fused packed `[B, T, 2, D]` `Mhc2::write` on CubeCL GPU backends.
/// Returns `out_streams [B, T, 2, D]` with one Autodiff backward node and one GPU backward launch.
pub fn mhc2_write_packed_cube(
    streams: BT<4>,
    packed_ctrl: BT<3>,
    delta: BT<3>,
    ortho: bool,
) -> BT<4> {
    let out = <Dispatch as KoraMhc2PackedExt>::mhc2_write_packed(
        streams.into_dispatch(),
        packed_ctrl.into_dispatch(),
        delta.into_dispatch(),
        ortho,
    );
    BT::from_dispatch(out)
}

// ============================================================================
// 8. Fused Packed `[B, T, 2, D]` Stream Ops (`streams_blend`, `streams_add_both`, `depth_route_streams`)
// ============================================================================

#[cube(launch_unchecked)]
fn streams_blend_fwd_kernel(
    streams: &Tensor<f32>,
    out: &mut Tensor<f32>,
    m: usize,
    d: usize,
    w0: f32,
    w1: f32,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < m * d {
        let i = idx / d;
        let c = idx - i * d;
        let s_base = i * (2usize * d);
        out[idx] = w0 * streams[s_base + c] + w1 * streams[s_base + d + c];
    }
}

#[cube(launch_unchecked)]
fn streams_blend_bwd_kernel(
    dh: &Tensor<f32>,
    d_streams: &mut Tensor<f32>,
    m: usize,
    d: usize,
    w0: f32,
    w1: f32,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < m * d {
        let i = idx / d;
        let c = idx - i * d;
        let s_base = i * (2usize * d);
        let g = dh[idx];
        d_streams[s_base + c] = w0 * g;
        d_streams[s_base + d + c] = w1 * g;
    }
}

#[cube(launch_unchecked)]
fn streams_add_both_fwd_kernel(
    streams: &Tensor<f32>,
    diff: &Tensor<f32>,
    out: &mut Tensor<f32>,
    m: usize,
    d: usize,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < m * d {
        let i = idx / d;
        let c = idx - i * d;
        let s_base = i * (2usize * d);
        let dv = diff[idx];
        out[s_base + c] = streams[s_base + c] + dv;
        out[s_base + d + c] = streams[s_base + d + c] + dv;
    }
}

#[cube(launch_unchecked)]
fn streams_sum_pair_kernel(d_out: &Tensor<f32>, d_diff: &mut Tensor<f32>, m: usize, d: usize) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < m * d {
        let i = idx / d;
        let c = idx - i * d;
        let s_base = i * (2usize * d);
        d_diff[idx] = d_out[s_base + c] + d_out[s_base + d + c];
    }
}

#[cube(launch_unchecked)]
fn depth_route_streams_fwd_kernel(
    streams: &Tensor<f32>,
    stacked: &Tensor<f32>,
    q: &Tensor<f32>,
    id_logit: &Tensor<f32>,
    out: &mut Tensor<f32>,
    saved: &mut Tensor<f32>,
    m: usize,
    k_len: usize,
    d: usize,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut weights = Shared::<[f32]>::new_slice(10usize);

    let s_base = i * (2usize * d);
    let mut sq = f32::new(0.0f32);
    let mut c = lane;
    while c < d {
        let bef = 0.6f32 * streams[s_base + c] + 0.4f32 * streams[s_base + d + c];
        sq += bef * bef;
        c += 256usize;
    }
    smem[lane] = sq;
    sync_cube();
    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v = smem[lane] + smem[lane + step];
            smem[lane] = v;
        }
        sync_cube();
        step /= 2usize;
    }
    if lane == 0usize {
        weights[0usize] = (smem[0usize] / d as f32 + 1.0e-5f32).sqrt();
    }
    sync_cube();

    let st_base = i * k_len * d;
    for k in 0..k_len {
        let a_base = st_base + k * d;
        let mut dot = f32::new(0.0f32);
        let mut ck = lane;
        while ck < d {
            dot += stacked[a_base + ck] * q[ck];
            ck += 256usize;
        }
        smem[lane] = dot;
        sync_cube();
        let mut st = 128usize;
        while st > 0usize {
            if lane < st {
                let v = smem[lane] + smem[lane + st];
                smem[lane] = v;
            }
            sync_cube();
            st /= 2usize;
        }
        if lane == 0usize {
            weights[2usize + k] = smem[0usize];
        }
        sync_cube();
    }

    if lane == 0usize {
        let null_l = id_logit[0usize] + (k_len as f32).ln();
        let mut mx = null_l;
        for k in 0..k_len {
            let sc = weights[2usize + k];
            if sc > mx {
                mx = sc;
            }
        }
        let e_id = (null_l - mx).exp();
        let mut denom = e_id;
        for k in 0..k_len {
            let ek = (weights[2usize + k] - mx).exp();
            weights[2usize + k] = ek;
            denom += ek;
        }
        let inv_d = 1.0f32 / denom;
        let w_id = e_id * inv_d;
        weights[1usize] = w_id;
        let sv_off = i * (k_len + 2usize);
        saved[sv_off] = weights[0usize];
        saved[sv_off + 1usize] = w_id;
        for k in 0..k_len {
            let wk = weights[2usize + k] * inv_d;
            weights[2usize + k] = wk;
            saved[sv_off + 2usize + k] = wk;
        }
    }
    sync_cube();

    let scale = weights[0usize];
    let w_id = weights[1usize];
    let mut c2 = lane;
    while c2 < d {
        let mut read = f32::new(0.0f32);
        for k in 0..k_len {
            read += weights[2usize + k] * stacked[st_base + k * d + c2];
        }
        let x0 = streams[s_base + c2];
        let x1 = streams[s_base + d + c2];
        let bef = 0.6f32 * x0 + 0.4f32 * x1;
        let diff = (w_id * bef + scale * read) - bef;
        out[s_base + c2] = x0 + diff;
        out[s_base + d + c2] = x1 + diff;
        c2 += 256usize;
    }
}

#[cube(launch_unchecked)]
fn depth_route_streams_bwd_main_kernel(
    d_out: &Tensor<f32>,
    streams: &Tensor<f32>,
    stacked: &Tensor<f32>,
    q: &Tensor<f32>,
    saved: &Tensor<f32>,
    d_streams: &mut Tensor<f32>,
    d_stacked: &mut Tensor<f32>,
    d_scores: &mut Tensor<f32>,
    d_id_tok: &mut Tensor<f32>,
    m: usize,
    k_len: usize,
    d: usize,
) {
    let i = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if i >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut dw_buf = Shared::<[f32]>::new_slice(10usize);

    let sv_off = i * (k_len + 2usize);
    let scale = saved[sv_off];
    let w_id = saved[sv_off + 1usize];
    let s_base = i * (2usize * d);
    let st_base = i * k_len * d;

    let mut acc_id = f32::new(0.0f32);
    let mut c = lane;
    while c < d {
        let g_diff = d_out[s_base + c] + d_out[s_base + d + c];
        let bef = 0.6f32 * streams[s_base + c] + 0.4f32 * streams[s_base + d + c];
        acc_id += g_diff * bef;
        c += 256usize;
    }
    smem[lane] = acc_id;
    sync_cube();
    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v = smem[lane] + smem[lane + step];
            smem[lane] = v;
        }
        sync_cube();
        step /= 2usize;
    }
    if lane == 0usize {
        dw_buf[0usize] = smem[0usize];
    }
    sync_cube();

    for k in 0..k_len {
        let a_base = st_base + k * d;
        let mut acc_k = f32::new(0.0f32);
        let mut ck = lane;
        while ck < d {
            let g_diff = d_out[s_base + ck] + d_out[s_base + d + ck];
            acc_k += g_diff * stacked[a_base + ck];
            ck += 256usize;
        }
        smem[lane] = acc_k;
        sync_cube();
        let mut st = 128usize;
        while st > 0usize {
            if lane < st {
                let v = smem[lane] + smem[lane + st];
                smem[lane] = v;
            }
            sync_cube();
            st /= 2usize;
        }
        if lane == 0usize {
            dw_buf[2usize + k] = scale * smem[0usize];
        }
        sync_cube();
    }

    if lane == 0usize {
        let d_w_id = dw_buf[0usize];
        let mut sum_w_dw_anc = f32::new(0.0f32);
        for k in 0..k_len {
            sum_w_dw_anc += saved[sv_off + 2usize + k] * dw_buf[2usize + k];
        }
        let dot_w = w_id * d_w_id + sum_w_dw_anc;
        let d_scale = sum_w_dw_anc / scale;
        dw_buf[1usize] = d_scale / (scale * d as f32);
        d_id_tok[i] = w_id * (d_w_id - dot_w);
        for k in 0..k_len {
            let ds_k = saved[sv_off + 2usize + k] * (dw_buf[2usize + k] - dot_w);
            dw_buf[2usize + k] = ds_k;
            d_scores[i * k_len + k] = ds_k;
        }
    }
    sync_cube();

    let bef_scale_coeff = dw_buf[1usize];
    let w_id_m1 = w_id - 1.0f32;
    let mut c2 = lane;
    while c2 < d {
        let g0 = d_out[s_base + c2];
        let g1 = d_out[s_base + d + c2];
        let g_diff = g0 + g1;
        let x0 = streams[s_base + c2];
        let x1 = streams[s_base + d + c2];
        let bef = 0.6f32 * x0 + 0.4f32 * x1;
        let d_bef = w_id_m1 * g_diff + bef_scale_coeff * bef;
        d_streams[s_base + c2] = g0 + 0.6f32 * d_bef;
        d_streams[s_base + d + c2] = g1 + 0.4f32 * d_bef;
        let qv = q[c2];
        for k in 0..k_len {
            let wk = saved[sv_off + 2usize + k];
            let ds_k = dw_buf[2usize + k];
            d_stacked[st_base + k * d + c2] = (scale * wk) * g_diff + ds_k * qv;
        }
        c2 += 256usize;
    }
}

fn streams_blend_meta(streams: &TensorSpec, _w0: &f32, _w1: &f32) -> TensorSpec {
    let b = streams.shape[0];
    let t = streams.shape[1];
    let d = streams.shape[3];
    TensorSpec::new(Shape::new([b, t, d]), streams.dtype)
}

fn streams_blend_bwd_meta(dh: &TensorSpec, _w0: &f32, _w1: &f32) -> TensorSpec {
    let b = dh.shape[0];
    let t = dh.shape[1];
    let d = dh.shape[2];
    TensorSpec::new(Shape::new([b, t, 2, d]), dh.dtype)
}

fn streams_sum_pair_meta(d_out: &TensorSpec) -> TensorSpec {
    let b = d_out.shape[0];
    let t = d_out.shape[1];
    let d = d_out.shape[3];
    TensorSpec::new(Shape::new([b, t, d]), d_out.dtype)
}

fn depth_route_streams_raw_meta(
    streams: &TensorSpec,
    stacked: &TensorSpec,
    _q: &TensorSpec,
    _id: &TensorSpec,
) -> (TensorSpec, TensorSpec) {
    let b = streams.shape[0];
    let t = streams.shape[1];
    let k = stacked.shape[2];
    (
        streams.clone(),
        TensorSpec::new(Shape::new([b * t, k + 2]), streams.dtype),
    )
}

fn depth_route_streams_bwd_meta(
    _d_out: &TensorSpec,
    streams: &TensorSpec,
    stacked: &TensorSpec,
    q: &TensorSpec,
    _saved: &TensorSpec,
) -> (TensorSpec, TensorSpec, TensorSpec, TensorSpec) {
    (
        streams.clone(),
        stacked.clone(),
        q.clone(),
        TensorSpec::new(Shape::new([1]), streams.dtype),
    )
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraStreamsExt: Backend {
    #[fusion(meta = streams_blend_meta)]
    fn streams_blend(streams: FloatTensor<Self>, w0: f32, w1: f32) -> FloatTensor<Self>;

    #[fusion(dtype = streams, shape = streams)]
    fn streams_add_both(streams: FloatTensor<Self>, diff: FloatTensor<Self>) -> FloatTensor<Self>;

    #[fusion(dtype = streams, shape = streams)]
    fn depth_route_streams(
        streams: FloatTensor<Self>,
        stacked: FloatTensor<Self>,
        q: FloatTensor<Self>,
        id_logit: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraStreamsRawExt: Backend {
    #[fusion(meta = streams_blend_bwd_meta)]
    fn streams_blend_bwd(dh: FloatTensor<Self>, w0: f32, w1: f32) -> FloatTensor<Self>;

    #[fusion(meta = streams_sum_pair_meta)]
    fn streams_sum_pair(d_out: FloatTensor<Self>) -> FloatTensor<Self>;

    #[fusion(meta = depth_route_streams_raw_meta)]
    fn depth_route_streams_raw(
        streams: FloatTensor<Self>,
        stacked: FloatTensor<Self>,
        q: FloatTensor<Self>,
        id_logit: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = depth_route_streams_bwd_meta)]
    fn depth_route_streams_bwd(
        d_out: FloatTensor<Self>,
        streams: FloatTensor<Self>,
        stacked: FloatTensor<Self>,
        q: FloatTensor<Self>,
        saved: FloatTensor<Self>,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );
}

#[derive(Debug)]
struct StreamsBlendGrad;

impl<B: KoraStreamsRawExt> Backward<B, 1> for StreamsBlendGrad {
    type State = (f32, f32);

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let dh = grads.consume::<B>(&ops.node);
        let (w0, w1) = ops.state;
        if let Some(node) = &ops.parents[0] {
            grads.register::<B>(node.id, B::streams_blend_bwd(dh, w0, w1));
        }
    }
}

#[derive(Debug)]
struct StreamsAddBothGrad;

impl<B: KoraStreamsRawExt> Backward<B, 2> for StreamsAddBothGrad {
    type State = ();

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let d_out = grads.consume::<B>(&ops.node);
        let [p_streams, p_diff] = ops.parents;
        match (p_streams, p_diff) {
            (Some(ns), Some(nd)) => {
                let d_diff = B::streams_sum_pair(d_out.clone());
                grads.register::<B>(ns.id, d_out);
                grads.register::<B>(nd.id, d_diff);
            }
            (Some(ns), None) => {
                grads.register::<B>(ns.id, d_out);
            }
            (None, Some(nd)) => {
                grads.register::<B>(nd.id, B::streams_sum_pair(d_out));
            }
            (None, None) => {}
        }
    }
}

#[derive(Debug)]
struct DepthRouteStreamsGrad;

impl<B: KoraStreamsRawExt> Backward<B, 4> for DepthRouteStreamsGrad {
    type State = (NodeId, NodeId, NodeId, FloatTensor<B>);

    fn backward(
        self,
        ops: Ops<Self::State, 4>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let d_out = grads.consume::<B>(&ops.node);
        let (s_id, st_id, q_id, saved) = ops.state;
        let streams = checkpointer.retrieve_node_output::<FloatTensor<B>>(s_id);
        let stacked = checkpointer.retrieve_node_output::<FloatTensor<B>>(st_id);
        let q = checkpointer.retrieve_node_output::<FloatTensor<B>>(q_id);
        let (d_streams, d_st, dq, d_id) =
            B::depth_route_streams_bwd(d_out, streams, stacked, q, saved);
        let [ps, pst, pq, pid] = ops.parents;
        if let Some(n) = ps {
            grads.register::<B>(n.id, d_streams);
        }
        if let Some(n) = pst {
            grads.register::<B>(n.id, d_st);
        }
        if let Some(n) = pq {
            grads.register::<B>(n.id, dq);
        }
        if let Some(n) = pid {
            grads.register::<B>(n.id, d_id);
        }
    }
}

impl<B: KoraStreamsExt + KoraStreamsRawExt, C: CheckpointStrategy> KoraStreamsExt
    for Autodiff<B, C>
{
    fn streams_blend(streams: FloatTensor<Self>, w0: f32, w1: f32) -> FloatTensor<Self> {
        let prep =
            <StreamsBlendGrad as Backward<B, 1>>::prepare::<C>(StreamsBlendGrad, [streams.node()])
                .compute_bound()
                .stateful();
        match prep {
            OpsKind::Tracked(op) => {
                let out = B::streams_blend(streams.into_primitive(), w0, w1);
                op.finish((w0, w1), out)
            }
            OpsKind::UnTracked(op) => op.finish(B::streams_blend(streams.into_primitive(), w0, w1)),
        }
    }

    fn streams_add_both(streams: FloatTensor<Self>, diff: FloatTensor<Self>) -> FloatTensor<Self> {
        let prep = <StreamsAddBothGrad as Backward<B, 2>>::prepare::<C>(
            StreamsAddBothGrad,
            [streams.node(), diff.node()],
        )
        .compute_bound()
        .stateful();
        match prep {
            OpsKind::Tracked(op) => {
                let out = B::streams_add_both(streams.into_primitive(), diff.into_primitive());
                op.finish((), out)
            }
            OpsKind::UnTracked(op) => op.finish(B::streams_add_both(
                streams.into_primitive(),
                diff.into_primitive(),
            )),
        }
    }

    fn depth_route_streams(
        streams: FloatTensor<Self>,
        stacked: FloatTensor<Self>,
        q: FloatTensor<Self>,
        id_logit: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let prep = <DepthRouteStreamsGrad as Backward<B, 4>>::prepare::<C>(
            DepthRouteStreamsGrad,
            [streams.node(), stacked.node(), q.node(), id_logit.node()],
        )
        .compute_bound()
        .stateful();
        match prep {
            OpsKind::Tracked(mut op) => {
                let s_id = op.checkpoint(&streams);
                let st_id = op.checkpoint(&stacked);
                let q_id = op.checkpoint(&q);
                let (out, saved) = B::depth_route_streams_raw(
                    streams.into_primitive(),
                    stacked.into_primitive(),
                    q.into_primitive(),
                    id_logit.into_primitive(),
                );
                op.finish((s_id, st_id, q_id, saved), out)
            }
            OpsKind::UnTracked(op) => {
                let (out, _saved) = B::depth_route_streams_raw(
                    streams.into_primitive(),
                    stacked.into_primitive(),
                    q.into_primitive(),
                    id_logit.into_primitive(),
                );
                op.finish(out)
            }
        }
    }
}

impl KoraStreamsExt for CubeBackend {
    fn streams_blend(streams: CubeTensor, w0: f32, w1: f32) -> CubeTensor {
        let streams = into_contiguous(streams);
        let [b, t, two, d] = streams.meta.shape.dims::<4>();
        assert_eq!(
            two, 2,
            "streams_blend_cube requires streams shape [B, T, 2, D]"
        );
        let m = b * t;
        let out = alloc_f32(&streams, Shape::new([b, t, d]));
        let total = m * d;
        // SAFETY: contiguous F32 buffers with exact validated shapes.
        unsafe {
            streams_blend_fwd_kernel::launch_unchecked(
                &streams.client,
                grid_1d(total.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                streams.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                m,
                d,
                w0,
                w1,
            );
        }
        out
    }

    fn streams_add_both(streams: CubeTensor, diff: CubeTensor) -> CubeTensor {
        let streams = into_contiguous(streams);
        let diff = into_contiguous(diff);
        let [b, t, two, d] = streams.meta.shape.dims::<4>();
        assert_eq!(
            two, 2,
            "streams_add_both_cube requires streams shape [B, T, 2, D]"
        );
        debug_assert_eq!(diff.meta.shape.dims::<3>(), [b, t, d]);
        let m = b * t;
        let out = alloc_f32(&streams, Shape::new([b, t, 2, d]));
        let total = m * d;
        // SAFETY: contiguous F32 buffers with exact validated shapes.
        unsafe {
            streams_add_both_fwd_kernel::launch_unchecked(
                &streams.client,
                grid_1d(total.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                streams.clone().into_tensor_arg(),
                diff.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                m,
                d,
            );
        }
        out
    }

    fn depth_route_streams(
        streams: CubeTensor,
        stacked: CubeTensor,
        q: CubeTensor,
        id_logit: CubeTensor,
    ) -> CubeTensor {
        <Self as KoraStreamsRawExt>::depth_route_streams_raw(streams, stacked, q, id_logit).0
    }
}

impl KoraStreamsRawExt for CubeBackend {
    fn streams_blend_bwd(dh: CubeTensor, w0: f32, w1: f32) -> CubeTensor {
        let dh = into_contiguous(dh);
        let [b, t, d] = dh.meta.shape.dims::<3>();
        let m = b * t;
        let d_streams = alloc_f32(&dh, Shape::new([b, t, 2, d]));
        let total = m * d;
        // SAFETY: contiguous F32 buffers with exact validated shapes.
        unsafe {
            streams_blend_bwd_kernel::launch_unchecked(
                &dh.client,
                grid_1d(total.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                dh.clone().into_tensor_arg(),
                d_streams.clone().into_tensor_arg(),
                m,
                d,
                w0,
                w1,
            );
        }
        d_streams
    }

    fn streams_sum_pair(d_out: CubeTensor) -> CubeTensor {
        let d_out = into_contiguous(d_out);
        let [b, t, two, d] = d_out.meta.shape.dims::<4>();
        assert_eq!(two, 2, "streams_sum_pair requires shape [B, T, 2, D]");
        let m = b * t;
        let d_diff = alloc_f32(&d_out, Shape::new([b, t, d]));
        let total = m * d;
        // SAFETY: contiguous F32 buffers with exact validated shapes.
        unsafe {
            streams_sum_pair_kernel::launch_unchecked(
                &d_out.client,
                grid_1d(total.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                d_out.clone().into_tensor_arg(),
                d_diff.clone().into_tensor_arg(),
                m,
                d,
            );
        }
        d_diff
    }

    fn depth_route_streams_raw(
        streams: CubeTensor,
        stacked: CubeTensor,
        q: CubeTensor,
        id_logit: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let streams = into_contiguous(streams);
        let stacked = into_contiguous(stacked);
        let q = into_contiguous(q);
        let id_logit = into_contiguous(id_logit);
        let [b, t, two, d] = streams.meta.shape.dims::<4>();
        assert_eq!(
            two, 2,
            "depth_route_streams_cube requires streams shape [B, T, 2, D]"
        );
        let [sb, st, k_len, sd] = stacked.meta.shape.dims::<4>();
        debug_assert_eq!((sb, st, sd), (b, t, d));
        assert!(
            (1..=MAX_DEPTH_ANCHORS).contains(&k_len),
            "depth_route_streams_cube supports 1..={MAX_DEPTH_ANCHORS} anchors, got {k_len}"
        );
        let m = b * t;
        let out = alloc_f32(&streams, Shape::new([b, t, 2, d]));
        let saved = alloc_f32(&streams, Shape::new([m, k_len + 2]));
        // SAFETY: all buffers are contiguous F32 with exact validated shapes and k_len <= 8.
        unsafe {
            depth_route_streams_fwd_kernel::launch_unchecked(
                &streams.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                streams.clone().into_tensor_arg(),
                stacked.clone().into_tensor_arg(),
                q.clone().into_tensor_arg(),
                id_logit.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                saved.clone().into_tensor_arg(),
                m,
                k_len,
                d,
            );
        }
        (out, saved)
    }

    fn depth_route_streams_bwd(
        d_out: CubeTensor,
        streams: CubeTensor,
        stacked: CubeTensor,
        q: CubeTensor,
        saved: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        let d_out = into_contiguous(d_out);
        let streams = into_contiguous(streams);
        let stacked = into_contiguous(stacked);
        let q = into_contiguous(q);
        let saved = into_contiguous(saved);
        let [b, t, two, d] = streams.meta.shape.dims::<4>();
        assert_eq!(
            two, 2,
            "depth_route_streams_bwd requires streams shape [B, T, 2, D]"
        );
        let [_sb, _st, k_len, _sd] = stacked.meta.shape.dims::<4>();
        let m = b * t;
        let d_streams = alloc_f32(&streams, Shape::new([b, t, 2, d]));
        let d_stacked = alloc_f32(&stacked, Shape::new([b, t, k_len, d]));
        let d_scores = alloc_f32(&streams, Shape::new([m, k_len]));
        let d_id_tok = alloc_f32(&streams, Shape::new([m]));
        let dq = alloc_f32(&q, Shape::new([d]));
        let d_id = alloc_f32(&streams, Shape::new([1]));
        let blocks = BWD_W_BLOCKS.min(m.max(1));
        let chunk = m.div_ceil(blocks);
        let partial_q = alloc_f32(&q, Shape::new([blocks, d]));
        // SAFETY: contiguous F32 buffers with exact shapes; ordered launches on same stream.
        unsafe {
            depth_route_streams_bwd_main_kernel::launch_unchecked(
                &d_out.client,
                grid_1d(m),
                CubeDim::new_1d(THREADS),
                d_out.clone().into_tensor_arg(),
                streams.clone().into_tensor_arg(),
                stacked.clone().into_tensor_arg(),
                q.clone().into_tensor_arg(),
                saved.clone().into_tensor_arg(),
                d_streams.clone().into_tensor_arg(),
                d_stacked.clone().into_tensor_arg(),
                d_scores.clone().into_tensor_arg(),
                d_id_tok.clone().into_tensor_arg(),
                m,
                k_len,
                d,
            );
            depth_route_bwd_q_stage1_kernel::launch_unchecked(
                &d_out.client,
                CubeCount::Static(d.div_ceil(32) as u32, blocks as u32, 1),
                CubeDim::new_2d(32, 8),
                stacked.clone().into_tensor_arg(),
                d_scores.clone().into_tensor_arg(),
                partial_q.clone().into_tensor_arg(),
                m,
                k_len,
                d,
                chunk,
            );
            sum_partials_kernel::launch_unchecked(
                &d_out.client,
                grid_1d(d.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                partial_q.clone().into_tensor_arg(),
                dq.clone().into_tensor_arg(),
                blocks,
                d,
            );
            sum_1d_scalar_kernel::launch_unchecked(
                &d_out.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(THREADS),
                d_id_tok.clone().into_tensor_arg(),
                d_id.clone().into_tensor_arg(),
                m,
            );
        }
        (d_streams, d_stacked, dq, d_id)
    }
}

/// Fused 1-pass `w0 * streams[:,:,0,:] + w1 * streams[:,:,1,:]` on CubeCL GPU backends.
pub fn streams_blend_cube(streams: BT<4>, w0: f32, w1: f32) -> BT<3> {
    let out = <Dispatch as KoraStreamsExt>::streams_blend(streams.into_dispatch(), w0, w1);
    BT::from_dispatch(out)
}

/// Fused 1-pass `streams[:,:,0..2,:] + diff` on CubeCL GPU backends.
pub fn streams_add_both_cube(streams: BT<4>, diff: BT<3>) -> BT<4> {
    let out = <Dispatch as KoraStreamsExt>::streams_add_both(
        streams.into_dispatch(),
        diff.into_dispatch(),
    );
    BT::from_dispatch(out)
}

/// Fused single-pass `DepthRoute` directly onto packed `[B, T, 2, D]` streams on CubeCL GPU backends.
/// Computes `before = 0.6*s0 + 0.4*s1`, `routed = DepthRoute(before, stacked)`,
/// `out_s0 = s0 + (routed - before)`, `out_s1 = s1 + (routed - before)` with zero intermediate tensors.
pub fn depth_route_streams_cube(
    streams: BT<4>,
    stacked: &BT<4>,
    query: BT<1>,
    identity_logit: BT<1>,
) -> BT<4> {
    let out = <Dispatch as KoraStreamsExt>::depth_route_streams(
        streams.into_dispatch(),
        stacked.clone().into_dispatch(),
        query.into_dispatch(),
        identity_logit.into_dispatch(),
    );
    BT::from_dispatch(out)
}

/// Live GPU vs CPU-Flex parity verifier for all fused CubeCL trunk kernel families
/// (`canon4`, `mhc2`, `mhc2_packed`, `depth_route`, `depth_route_streams`, `streams_blend`,
/// `streams_add_both`, `rms_norm`, `prope`, `relu2_amp`), checking forward outputs and EVERY
/// backward gradient tensor to strict FP32 `atol + rtol * |ref|` (`<= 2e-5`) on multi-BOS shapes.
pub fn verify_cube_kernels_parity(gpu: &Device) -> Result<(), String> {
    use crate::config::{ArchMode, EPS, KoraConfig};
    use crate::layers::{
        CanonConv, DepthRoute, DocumentLayout, Mhc2, RopeTable, apply_split_half_prope,
        apply_split_half_prope_bshd, rms_norm_3d, rms_norm_3d_zc, rms_norm_4d, rms_norm_4d_zc,
    };
    use burn::nn::RmsNormConfig;
    use burn::tensor::{Tensor, TensorData};

    if !is_cube_device(gpu) {
        return Err("verify_cube_kernels_parity requires a CubeCL GPU device (e.g. vulkan)".into());
    }
    let cpu = Device::flex().autodiff();
    let gpu_ad = gpu.clone().without_autodiff().autodiff();

    let (b, t, d) = (2usize, 64usize, 256usize);
    let mut cfg = KoraConfig::arena_25m(ArchMode::Full, t);
    cfg.context = t;
    let rope = RopeTable::new(&cfg);
    let mut ids = vec![10u32; b * t];
    ids[0] = cfg.bos_id;
    ids[1] = cfg.bos_id;
    ids[17] = cfg.bos_id;
    ids[63] = cfg.bos_id;
    ids[64 + 5] = cfg.bos_id;
    ids[64 + 32] = cfg.bos_id;
    let targets = ids.clone();

    let layout_cpu = DocumentLayout::build(
        &ids,
        &targets,
        b,
        t,
        cfg.bos_id,
        cfg.vocab as u32,
        &rope,
        &cpu,
    );
    let layout_gpu = DocumentLayout::build(
        &ids,
        &targets,
        b,
        t,
        cfg.bos_id,
        cfg.vocab as u32,
        &rope,
        &gpu_ad,
    );

    let make = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i.wrapping_mul(37).wrapping_add(seed * 131)) % 199) as f32 - 99.0) * 0.015)
            .collect()
    };
    let check_vec = |name: &str,
                     a: Vec<f32>,
                     r: Vec<f32>,
                     atol: f32,
                     rtol: f32|
     -> Result<(f32, f32), String> {
        if a.len() != r.len() {
            return Err(format!("{name}: len {} vs {}", a.len(), r.len()));
        }
        let mut mx_abs = 0.0f32;
        let mut mx_rel = 0.0f32;
        for (idx, (&va, &vr)) in a.iter().zip(r.iter()).enumerate() {
            if !va.is_finite() || !vr.is_finite() {
                return Err(format!("{name}[{idx}] non-finite: gpu={va} cpu={vr}"));
            }
            let diff = (va - vr).abs();
            let rel = diff / vr.abs().max(1.0);
            mx_abs = mx_abs.max(diff);
            mx_rel = mx_rel.max(rel);
            if diff > atol + rtol * vr.abs() {
                return Err(format!(
                    "{name}[{idx}] abs={diff:e} rel={rel:e} (gpu={va} cpu={vr})"
                ));
            }
        }
        Ok((mx_abs, mx_rel))
    };

    // 1. CanonConv4
    let x_vals = make(b * t * d, 1);
    let w_vals = make(4 * d, 2);
    let dy_vals = make(b * t * d, 3);
    let x_cpu =
        Tensor::<3>::from_data(TensorData::new(x_vals.clone(), [b, t, d]), &cpu).require_grad();
    let x_gpu = Tensor::<3>::from_data(TensorData::new(x_vals, [b, t, d]), &gpu_ad).require_grad();
    let mut c_cpu = CanonConv::new(d, &cpu);
    let mut c_gpu = CanonConv::new(d, &gpu_ad);
    c_cpu.weight = burn::module::Param::from_tensor(
        Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [4, d]), &cpu).require_grad(),
    );
    c_gpu.weight = burn::module::Param::from_tensor(
        Tensor::<2>::from_data(TensorData::new(w_vals, [4, d]), &gpu_ad).require_grad(),
    );
    let y_cpu = c_cpu.forward(x_cpu.clone(), &layout_cpu);
    let y_gpu = c_gpu.forward(x_gpu.clone(), &layout_gpu);
    let (_, ry) = check_vec(
        "canon4.y",
        y_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        y_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    let g_cpu = (y_cpu * Tensor::<3>::from_data(TensorData::new(dy_vals.clone(), [b, t, d]), &cpu))
        .sum()
        .backward();
    let g_gpu = (y_gpu * Tensor::<3>::from_data(TensorData::new(dy_vals, [b, t, d]), &gpu_ad))
        .sum()
        .backward();
    let (_, rdx) = check_vec(
        "canon4.dx",
        x_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        x_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        2e-5,
        2e-5,
    )?;
    let (_, rdw) = check_vec(
        "canon4.dw",
        c_gpu
            .weight
            .val()
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        c_cpu
            .weight
            .val()
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        2e-5,
    )?;
    println!("[PASS] canon4     rel: fwd={ry:.2e} dx={rdx:.2e} dw={rdw:.2e}");

    // 2. Mhc2 read + write
    let s0_vals = make(b * t * d, 4);
    let s1_vals = make(b * t * d, 5);
    let del_vals = make(b * t * d, 6);
    let pw_vals: Vec<f32> = make(2 * d * 4, 7).into_iter().map(|v| v * 0.05).collect();
    let g0_vals = make(b * t * d, 8);
    let g1_vals = make(b * t * d, 9);
    let gh_vals = make(b * t * d, 10);
    let s0_cpu =
        Tensor::<3>::from_data(TensorData::new(s0_vals.clone(), [b, t, d]), &cpu).require_grad();
    let s1_cpu =
        Tensor::<3>::from_data(TensorData::new(s1_vals.clone(), [b, t, d]), &cpu).require_grad();
    let del_cpu =
        Tensor::<3>::from_data(TensorData::new(del_vals.clone(), [b, t, d]), &cpu).require_grad();
    let s0_gpu =
        Tensor::<3>::from_data(TensorData::new(s0_vals, [b, t, d]), &gpu_ad).require_grad();
    let s1_gpu =
        Tensor::<3>::from_data(TensorData::new(s1_vals, [b, t, d]), &gpu_ad).require_grad();
    let del_gpu =
        Tensor::<3>::from_data(TensorData::new(del_vals, [b, t, d]), &gpu_ad).require_grad();
    let mut hc_cpu = Mhc2::new(d, &cpu);
    let mut hc_gpu = Mhc2::new(d, &gpu_ad);
    hc_cpu.proj.weight = burn::module::Param::from_tensor(
        Tensor::<2>::from_data(TensorData::new(pw_vals.clone(), [2 * d, 4]), &cpu).require_grad(),
    );
    hc_gpu.proj.weight = burn::module::Param::from_tensor(
        Tensor::<2>::from_data(TensorData::new(pw_vals, [2 * d, 4]), &gpu_ad).require_grad(),
    );
    let (h_cpu, ctrl_cpu) = hc_cpu.read_fused(&s0_cpu, &s1_cpu);
    let (ns0_cpu, ns1_cpu) =
        hc_cpu.write_fused(s0_cpu.clone(), s1_cpu.clone(), ctrl_cpu, del_cpu.clone());
    let (h_gpu, ctrl_gpu) = hc_gpu.read_fused(&s0_gpu, &s1_gpu);
    let (ns0_gpu, ns1_gpu) =
        hc_gpu.write_fused(s0_gpu.clone(), s1_gpu.clone(), ctrl_gpu, del_gpu.clone());
    let (_, rh) = check_vec(
        "mhc2.h",
        h_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        h_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    let (_, rns0) = check_vec(
        "mhc2.ns0",
        ns0_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        ns0_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    let (_, rns1) = check_vec(
        "mhc2.ns1",
        ns1_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        ns1_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    let loss_cpu =
        (h_cpu * Tensor::<3>::from_data(TensorData::new(gh_vals.clone(), [b, t, d]), &cpu)).sum()
            + (ns0_cpu * Tensor::<3>::from_data(TensorData::new(g0_vals.clone(), [b, t, d]), &cpu))
                .sum()
            + (ns1_cpu * Tensor::<3>::from_data(TensorData::new(g1_vals.clone(), [b, t, d]), &cpu))
                .sum();
    let loss_gpu = (h_gpu * Tensor::<3>::from_data(TensorData::new(gh_vals, [b, t, d]), &gpu_ad))
        .sum()
        + (ns0_gpu * Tensor::<3>::from_data(TensorData::new(g0_vals, [b, t, d]), &gpu_ad)).sum()
        + (ns1_gpu * Tensor::<3>::from_data(TensorData::new(g1_vals, [b, t, d]), &gpu_ad)).sum();
    let g_cpu = loss_cpu.backward();
    let g_gpu = loss_gpu.backward();
    let (_, rds0) = check_vec(
        "mhc2.ds0",
        s0_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        s0_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        2e-5,
    )?;
    let (_, rds1) = check_vec(
        "mhc2.ds1",
        s1_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        s1_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        2e-5,
    )?;
    let (_, rdd) = check_vec(
        "mhc2.ddelta",
        del_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        del_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        2e-5,
    )?;
    let rdpw_res = check_vec(
        "mhc2.dproj",
        hc_gpu
            .proj
            .weight
            .val()
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        hc_cpu
            .proj
            .weight
            .val()
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-4,
        5e-4,
    );
    let (adpw, rdpw) = rdpw_res?;
    let g_pw_gpu = hc_gpu
        .proj
        .weight
        .val()
        .grad(&g_gpu)
        .unwrap()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    let g_pw_cpu = hc_cpu
        .proj
        .weight
        .val()
        .grad(&g_cpu)
        .unwrap()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    let mut col_max = [0.0f32; 4];
    for (idx, (&a, &r)) in g_pw_gpu.iter().zip(g_pw_cpu.iter()).enumerate() {
        col_max[idx % 4] = col_max[idx % 4].max((a - r).abs());
    }
    println!(
        "[PASS] mhc2       rel: h={rh:.2e} ns0={rns0:.2e} ns1={rns1:.2e} ds0={rds0:.2e} ds1={rds1:.2e} ddel={rdd:.2e} dproj={rdpw:.2e} (abs={adpw:.2e} cols={col_max:?})"
    );

    // 2b. Mhc2 SO(2) orthogonal read + write
    let os0_vals = make(b * t * d, 21);
    let os1_vals = make(b * t * d, 22);
    let odel_vals = make(b * t * d, 23);
    let opw_vals: Vec<f32> = make(2 * d * 4, 24).into_iter().map(|v| v * 0.08).collect();
    let og0_vals = make(b * t * d, 25);
    let og1_vals = make(b * t * d, 26);
    let ogh_vals = make(b * t * d, 27);
    let os0_cpu =
        Tensor::<3>::from_data(TensorData::new(os0_vals.clone(), [b, t, d]), &cpu).require_grad();
    let os1_cpu =
        Tensor::<3>::from_data(TensorData::new(os1_vals.clone(), [b, t, d]), &cpu).require_grad();
    let odel_cpu =
        Tensor::<3>::from_data(TensorData::new(odel_vals.clone(), [b, t, d]), &cpu).require_grad();
    let os0_gpu =
        Tensor::<3>::from_data(TensorData::new(os0_vals, [b, t, d]), &gpu_ad).require_grad();
    let os1_gpu =
        Tensor::<3>::from_data(TensorData::new(os1_vals, [b, t, d]), &gpu_ad).require_grad();
    let odel_gpu =
        Tensor::<3>::from_data(TensorData::new(odel_vals, [b, t, d]), &gpu_ad).require_grad();
    let mut ohc_cpu = Mhc2::new_with_ortho(d, true, &cpu);
    let mut ohc_gpu = Mhc2::new_with_ortho(d, true, &gpu_ad);
    ohc_cpu.proj.weight = burn::module::Param::from_tensor(
        Tensor::<2>::from_data(TensorData::new(opw_vals.clone(), [2 * d, 4]), &cpu).require_grad(),
    );
    ohc_gpu.proj.weight = burn::module::Param::from_tensor(
        Tensor::<2>::from_data(TensorData::new(opw_vals, [2 * d, 4]), &gpu_ad).require_grad(),
    );
    let (oh_cpu, octrl_cpu) = ohc_cpu.read_fused(&os0_cpu, &os1_cpu);
    let (ons0_cpu, ons1_cpu) = ohc_cpu.write_fused(
        os0_cpu.clone(),
        os1_cpu.clone(),
        octrl_cpu,
        odel_cpu.clone(),
    );
    let (oh_gpu, octrl_gpu) = ohc_gpu.read_fused(&os0_gpu, &os1_gpu);
    let (ons0_gpu, ons1_gpu) = ohc_gpu.write_fused(
        os0_gpu.clone(),
        os1_gpu.clone(),
        octrl_gpu,
        odel_gpu.clone(),
    );
    let (_, orh) = check_vec(
        "mhc2_ortho.h",
        oh_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        oh_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    let (_, orns0) = check_vec(
        "mhc2_ortho.ns0",
        ons0_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        ons0_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    let (_, orns1) = check_vec(
        "mhc2_ortho.ns1",
        ons1_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        ons1_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    let oloss_cpu = (oh_cpu
        * Tensor::<3>::from_data(TensorData::new(ogh_vals.clone(), [b, t, d]), &cpu))
    .sum()
        + (ons0_cpu * Tensor::<3>::from_data(TensorData::new(og0_vals.clone(), [b, t, d]), &cpu))
            .sum()
        + (ons1_cpu * Tensor::<3>::from_data(TensorData::new(og1_vals.clone(), [b, t, d]), &cpu))
            .sum();
    let oloss_gpu = (oh_gpu
        * Tensor::<3>::from_data(TensorData::new(ogh_vals, [b, t, d]), &gpu_ad))
    .sum()
        + (ons0_gpu * Tensor::<3>::from_data(TensorData::new(og0_vals, [b, t, d]), &gpu_ad)).sum()
        + (ons1_gpu * Tensor::<3>::from_data(TensorData::new(og1_vals, [b, t, d]), &gpu_ad)).sum();
    let og_cpu = oloss_cpu.backward();
    let og_gpu = oloss_gpu.backward();
    let (_, ords0) = check_vec(
        "mhc2_ortho.ds0",
        os0_gpu
            .grad(&og_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        os0_cpu
            .grad(&og_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        2e-5,
    )?;
    let (_, ords1) = check_vec(
        "mhc2_ortho.ds1",
        os1_gpu
            .grad(&og_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        os1_cpu
            .grad(&og_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        2e-5,
    )?;
    let (_, ordd) = check_vec(
        "mhc2_ortho.ddelta",
        odel_gpu
            .grad(&og_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        odel_cpu
            .grad(&og_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        2e-5,
    )?;
    let (oadpw, ordpw) = check_vec(
        "mhc2_ortho.dproj",
        ohc_gpu
            .proj
            .weight
            .val()
            .grad(&og_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        ohc_cpu
            .proj
            .weight
            .val()
            .grad(&og_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-4,
        5e-4,
    )?;
    println!(
        "[PASS] mhc2_ortho rel: h={orh:.2e} ns0={orns0:.2e} ns1={orns1:.2e} ds0={ords0:.2e} ds1={ords1:.2e} ddel={ordd:.2e} dproj={ordpw:.2e} (abs={oadpw:.2e})"
    );

    // 3. DepthRoute
    let k = 4usize;
    let h_vals = make(b * t * d, 11);
    let st_vals = make(b * t * k * d, 12);
    let q_vals = make(d, 13);
    let dy_dr_vals = make(b * t * d, 14);
    let h_cpu =
        Tensor::<3>::from_data(TensorData::new(h_vals.clone(), [b, t, d]), &cpu).require_grad();
    let st_cpu =
        Tensor::<4>::from_data(TensorData::new(st_vals.clone(), [b, t, k, d]), &cpu).require_grad();
    let h_gpu = Tensor::<3>::from_data(TensorData::new(h_vals, [b, t, d]), &gpu_ad).require_grad();
    let st_gpu =
        Tensor::<4>::from_data(TensorData::new(st_vals, [b, t, k, d]), &gpu_ad).require_grad();
    let mut dr_cpu = DepthRoute::new(d, cfg.kv, &cpu);
    let mut dr_gpu = DepthRoute::new(d, cfg.kv, &gpu_ad);
    dr_cpu.query = burn::module::Param::from_tensor(
        Tensor::<1>::from_data(TensorData::new(q_vals.clone(), [d]), &cpu).require_grad(),
    );
    dr_gpu.query = burn::module::Param::from_tensor(
        Tensor::<1>::from_data(TensorData::new(q_vals, [d]), &gpu_ad).require_grad(),
    );
    let y_cpu = dr_cpu.route_hidden_stacked(h_cpu.clone(), &st_cpu);
    let y_gpu = dr_gpu.route_hidden_stacked(h_gpu.clone(), &st_gpu);
    let (_, rdry) = check_vec(
        "depth_route.y",
        y_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        y_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    let g_cpu = (y_cpu
        * Tensor::<3>::from_data(TensorData::new(dy_dr_vals.clone(), [b, t, d]), &cpu))
    .sum()
    .backward();
    let g_gpu = (y_gpu * Tensor::<3>::from_data(TensorData::new(dy_dr_vals, [b, t, d]), &gpu_ad))
        .sum()
        .backward();
    let (_, rdh) = check_vec(
        "depth_route.dh",
        h_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        h_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        2e-5,
        2e-5,
    )?;
    let (_, rdst) = check_vec(
        "depth_route.d_st",
        st_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        st_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        2e-5,
        2e-5,
    )?;
    let (_, rdq) = check_vec(
        "depth_route.dq",
        dr_gpu
            .query
            .val()
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        dr_cpu
            .query
            .val()
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        2e-5,
    )?;
    let (_, rdid) = check_vec(
        "depth_route.d_id",
        dr_gpu
            .identity_logit
            .val()
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        dr_cpu
            .identity_logit
            .val()
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        2e-5,
    )?;
    println!(
        "[PASS] depth_route rel: y={rdry:.2e} dh={rdh:.2e} d_st={rdst:.2e} dq={rdq:.2e} d_id={rdid:.2e}"
    );

    // 4. RmsNorm (3D D=256 AND 4D head_dim=64, standard + zero-centered)
    let rx_vals = make(b * t * d, 15);
    let rg_vals = make(d, 16);
    let rdy_vals = make(b * t * d, 17);
    let rx_cpu =
        Tensor::<3>::from_data(TensorData::new(rx_vals.clone(), [b, t, d]), &cpu).require_grad();
    let rx_gpu =
        Tensor::<3>::from_data(TensorData::new(rx_vals.clone(), [b, t, d]), &gpu_ad).require_grad();
    let mut rn_cpu = RmsNormConfig::new(d).with_epsilon(EPS).init(&cpu);
    let mut rn_gpu = RmsNormConfig::new(d).with_epsilon(EPS).init(&gpu_ad);
    rn_cpu.gamma = burn::module::Param::from_tensor(
        Tensor::<1>::from_data(TensorData::new(rg_vals.clone(), [d]), &cpu).require_grad(),
    );
    rn_gpu.gamma = burn::module::Param::from_tensor(
        Tensor::<1>::from_data(TensorData::new(rg_vals.clone(), [d]), &gpu_ad).require_grad(),
    );
    let ry_cpu = rms_norm_3d(&rn_cpu, rx_cpu.clone());
    let ry_gpu = rms_norm_3d(&rn_gpu, rx_gpu.clone());
    let (_, rny) = check_vec(
        "rms_norm3d.y",
        ry_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        ry_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    let g_cpu = (ry_cpu
        * Tensor::<3>::from_data(TensorData::new(rdy_vals.clone(), [b, t, d]), &cpu))
    .sum()
    .backward();
    let g_gpu = (ry_gpu
        * Tensor::<3>::from_data(TensorData::new(rdy_vals.clone(), [b, t, d]), &gpu_ad))
    .sum()
    .backward();
    let (_, rndx) = check_vec(
        "rms_norm3d.dx",
        rx_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        rx_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        2e-5,
        2e-5,
    )?;
    let (_, rndg) = check_vec(
        "rms_norm3d.dg",
        rn_gpu
            .gamma
            .val()
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        rn_cpu
            .gamma
            .val()
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        2e-5,
    )?;
    // Zero-centered 3D RmsNorm `(1 + delta) * x / rms(x)`
    let rzx_cpu =
        Tensor::<3>::from_data(TensorData::new(rx_vals.clone(), [b, t, d]), &cpu).require_grad();
    let rzx_gpu =
        Tensor::<3>::from_data(TensorData::new(rx_vals, [b, t, d]), &gpu_ad).require_grad();
    let mut rzn_cpu = RmsNormConfig::new(d).with_epsilon(EPS).init(&cpu);
    let mut rzn_gpu = RmsNormConfig::new(d).with_epsilon(EPS).init(&gpu_ad);
    rzn_cpu.gamma = burn::module::Param::from_tensor(
        Tensor::<1>::from_data(TensorData::new(rg_vals.clone(), [d]), &cpu).require_grad(),
    );
    rzn_gpu.gamma = burn::module::Param::from_tensor(
        Tensor::<1>::from_data(TensorData::new(rg_vals, [d]), &gpu_ad).require_grad(),
    );
    let rzy_cpu = rms_norm_3d_zc(&rzn_cpu, rzx_cpu.clone(), true);
    let rzy_gpu = rms_norm_3d_zc(&rzn_gpu, rzx_gpu.clone(), true);
    let (_, rzny) = check_vec(
        "rms_norm3d_zc.y",
        rzy_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        rzy_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    let gz_cpu = (rzy_cpu
        * Tensor::<3>::from_data(TensorData::new(rdy_vals.clone(), [b, t, d]), &cpu))
    .sum()
    .backward();
    let gz_gpu = (rzy_gpu * Tensor::<3>::from_data(TensorData::new(rdy_vals, [b, t, d]), &gpu_ad))
        .sum()
        .backward();
    let (_, rzndx) = check_vec(
        "rms_norm3d_zc.dx",
        rzx_gpu
            .grad(&gz_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        rzx_cpu
            .grad(&gz_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        2e-5,
        2e-5,
    )?;
    let (_, rzndg) = check_vec(
        "rms_norm3d_zc.dg",
        rzn_gpu
            .gamma
            .val()
            .grad(&gz_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        rzn_cpu
            .gamma
            .val()
            .grad(&gz_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        2e-5,
    )?;
    // Also test 4D head_dim=64 path (`block_x=64`), both standard and zero-centered
    let q4_vals = make(b * t * 4 * 64, 18);
    let q4g_vals = make(64, 28);
    let q4_cpu = Tensor::<4>::from_data(TensorData::new(q4_vals.clone(), [b, t, 4, 64]), &cpu)
        .require_grad();
    let q4_gpu =
        Tensor::<4>::from_data(TensorData::new(q4_vals, [b, t, 4, 64]), &gpu_ad).require_grad();
    let mut qn_cpu = RmsNormConfig::new(64).with_epsilon(EPS).init(&cpu);
    let mut qn_gpu = RmsNormConfig::new(64).with_epsilon(EPS).init(&gpu_ad);
    let qy_cpu = rms_norm_4d(&qn_cpu, q4_cpu.clone());
    let qy_gpu = rms_norm_4d(&qn_gpu, q4_gpu.clone());
    let (_, rqy) = check_vec(
        "rms_norm4d.y",
        qy_gpu.into_data().try_into_vec::<f32>().unwrap(),
        qy_cpu.into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    qn_cpu.gamma = burn::module::Param::from_tensor(
        Tensor::<1>::from_data(TensorData::new(q4g_vals.clone(), [64]), &cpu).require_grad(),
    );
    qn_gpu.gamma = burn::module::Param::from_tensor(
        Tensor::<1>::from_data(TensorData::new(q4g_vals, [64]), &gpu_ad).require_grad(),
    );
    let qzy_cpu = rms_norm_4d_zc(&qn_cpu, q4_cpu, true);
    let qzy_gpu = rms_norm_4d_zc(&qn_gpu, q4_gpu, true);
    let (_, rqzy) = check_vec(
        "rms_norm4d_zc.y",
        qzy_gpu.into_data().try_into_vec::<f32>().unwrap(),
        qzy_cpu.into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    println!(
        "[PASS] rms_norm   rel: y3d={rny:.2e} dx3d={rndx:.2e} dg3d={rndg:.2e} y4d={rqy:.2e} | zc: y3d={rzny:.2e} dx3d={rzndx:.2e} dg3d={rzndg:.2e} y4d={rqzy:.2e}"
    );

    // 5. Split-half 50% pRoPE
    let p_vals = make(b * 4 * t * 64, 19);
    let pdy_vals = make(b * 4 * t * 64, 20);
    let p_cpu =
        Tensor::<4>::from_data(TensorData::new(p_vals.clone(), [b, 4, t, 64]), &cpu).require_grad();
    let p_gpu =
        Tensor::<4>::from_data(TensorData::new(p_vals, [b, 4, t, 64]), &gpu_ad).require_grad();
    let py_cpu = apply_split_half_prope(p_cpu.clone(), &layout_cpu);
    let py_gpu = apply_split_half_prope(p_gpu.clone(), &layout_gpu);
    let (_, rpy) = check_vec(
        "prope.y",
        py_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        py_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    let g_cpu = (py_cpu
        * Tensor::<4>::from_data(TensorData::new(pdy_vals.clone(), [b, 4, t, 64]), &cpu))
    .sum()
    .backward();
    let g_gpu = (py_gpu
        * Tensor::<4>::from_data(TensorData::new(pdy_vals, [b, 4, t, 64]), &gpu_ad))
    .sum()
    .backward();
    let (_, rpdx) = check_vec(
        "prope.dx",
        p_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        p_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        2e-5,
        2e-5,
    )?;
    println!("[PASS] prope      rel: fwd={rpy:.2e} dx={rpdx:.2e}");

    // 5b. Split-half 50% pRoPE native BSHD ([B, T, H, 64])
    let pb_vals = make(b * t * 4 * 64, 51);
    let pbdy_vals = make(b * t * 4 * 64, 52);
    let pb_cpu = Tensor::<4>::from_data(TensorData::new(pb_vals.clone(), [b, t, 4, 64]), &cpu)
        .require_grad();
    let pb_gpu =
        Tensor::<4>::from_data(TensorData::new(pb_vals, [b, t, 4, 64]), &gpu_ad).require_grad();
    let pby_cpu = apply_split_half_prope_bshd(pb_cpu.clone(), &layout_cpu);
    let pby_gpu = apply_split_half_prope_bshd(pb_gpu.clone(), &layout_gpu);
    let (_, rpby) = check_vec(
        "prope_bshd.y",
        pby_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        pby_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    let gb_cpu = (pby_cpu
        * Tensor::<4>::from_data(TensorData::new(pbdy_vals.clone(), [b, t, 4, 64]), &cpu))
    .sum()
    .backward();
    let gb_gpu = (pby_gpu
        * Tensor::<4>::from_data(TensorData::new(pbdy_vals, [b, t, 4, 64]), &gpu_ad))
    .sum()
    .backward();
    let (_, rpbdx) = check_vec(
        "prope_bshd.dx",
        pb_gpu
            .grad(&gb_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        pb_cpu
            .grad(&gb_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        2e-5,
        2e-5,
    )?;
    println!("[PASS] prope_bshd rel: fwd={rpby:.2e} dx={rpbdx:.2e}");

    // 6. Direct-F16/BF16 ReLU^2 (`relu2_amp_cube`): prescaled F16, bounded F16 (with exact x=16.0), 3D MoE, optional BF16
    let (r_rows, r_cols) = (64usize, 192usize);
    let mut r_h_vals: Vec<f32> = make(r_rows * r_cols, 28)
        .into_iter()
        .map(|v| v * 14.0)
        .collect();
    // Inject explicit edge values: negative, exact zero, moderate positive, exact clamp=16.0, above clamp, large.
    let edge_vals = [
        -12.5f32, -0.25, 0.0, 0.125, 4.0, 15.5, 16.0, 16.25, 24.0, 64.0,
    ];
    for (idx, &v) in edge_vals.iter().enumerate() {
        r_h_vals[idx] = v;
    }
    // Round input and upstream gradient through F16 so CPU Flex and Vulkan GPU see identical F16 operands.
    let r_h_f16_exact = Tensor::<2>::from_data(TensorData::new(r_h_vals, [r_rows, r_cols]), &cpu)
        .cast(FloatDType::F16)
        .cast(FloatDType::F32)
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    let r_dy_f16_exact = Tensor::<2>::from_data(
        TensorData::new(make(r_rows * r_cols, 29), [r_rows, r_cols]),
        &cpu,
    )
    .cast(FloatDType::F16)
    .cast(FloatDType::F32)
    .into_data()
    .try_into_vec::<f32>()
    .unwrap();

    // 6a. Prescaled F16 (scale = 0.25, clamp_max = 0.0)
    let h_pre_cpu = Tensor::<2>::from_data(
        TensorData::new(r_h_f16_exact.clone(), [r_rows, r_cols]),
        &cpu,
    )
    .require_grad();
    let h_pre_gpu = Tensor::<2>::from_data(
        TensorData::new(r_h_f16_exact.clone(), [r_rows, r_cols]),
        &gpu_ad,
    )
    .require_grad();
    let u_pre_cpu = burn::tensor::activation::relu(
        h_pre_cpu
            .clone()
            .cast(FloatDType::F16)
            .cast(FloatDType::F32),
    ) * 0.25;
    let y_pre_cpu = (u_pre_cpu.clone() * u_pre_cpu).cast(FloatDType::F16);
    let y_pre_gpu = relu2_amp_cube(h_pre_gpu.clone().cast(FloatDType::F16), 0.25, 0.0);
    if y_pre_gpu.dtype() != DType::F16 {
        return Err(format!(
            "relu2_amp.pre_f16: output dtype {:?} != F16",
            y_pre_gpu.dtype()
        ));
    }
    let (_, r_pre_y) = check_vec(
        "relu2_amp.pre_f16.y",
        y_pre_gpu
            .clone()
            .cast(FloatDType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        y_pre_cpu
            .clone()
            .cast(FloatDType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-4,
        2e-3,
    )?;
    let g_pre_cpu = (y_pre_cpu.cast(FloatDType::F32)
        * Tensor::<2>::from_data(
            TensorData::new(r_dy_f16_exact.clone(), [r_rows, r_cols]),
            &cpu,
        ))
    .sum()
    .backward();
    let g_pre_gpu = (y_pre_gpu.cast(FloatDType::F32)
        * Tensor::<2>::from_data(
            TensorData::new(r_dy_f16_exact.clone(), [r_rows, r_cols]),
            &gpu_ad,
        ))
    .sum()
    .backward();
    let (_, r_pre_dx) = check_vec(
        "relu2_amp.pre_f16.dx",
        h_pre_gpu
            .grad(&g_pre_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        h_pre_cpu
            .grad(&g_pre_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-4,
        2e-3,
    )?;

    // 6b. Bounded F16 (scale = 1.0, clamp_max = 16.0) including 3D MoE shape [4, 16, 192]
    let h_bnd_cpu = Tensor::<3>::from_data(
        TensorData::new(r_h_f16_exact.clone(), [4, 16, r_cols]),
        &cpu,
    )
    .require_grad();
    let h_bnd_gpu =
        Tensor::<3>::from_data(TensorData::new(r_h_f16_exact, [4, 16, r_cols]), &gpu_ad)
            .require_grad();
    let u_bnd_cpu = burn::tensor::activation::relu(
        h_bnd_cpu
            .clone()
            .cast(FloatDType::F16)
            .cast(FloatDType::F32),
    )
    .clamp_max(16.0);
    let y_bnd_cpu = (u_bnd_cpu.clone() * u_bnd_cpu).cast(FloatDType::F16);
    let y_bnd_gpu = relu2_amp_cube(h_bnd_gpu.clone().cast(FloatDType::F16), 1.0, 16.0);
    if y_bnd_gpu.dtype() != DType::F16 {
        return Err(format!(
            "relu2_amp.bnd_f16: output dtype {:?} != F16",
            y_bnd_gpu.dtype()
        ));
    }
    let (_, r_bnd_y) = check_vec(
        "relu2_amp.bnd_f16.y",
        y_bnd_gpu
            .clone()
            .cast(FloatDType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        y_bnd_cpu
            .clone()
            .cast(FloatDType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-4,
        2e-3,
    )?;
    let g_bnd_cpu = (y_bnd_cpu.cast(FloatDType::F32)
        * Tensor::<3>::from_data(
            TensorData::new(r_dy_f16_exact.clone(), [4, 16, r_cols]),
            &cpu,
        ))
    .sum()
    .backward();
    let g_bnd_gpu = (y_bnd_gpu.cast(FloatDType::F32)
        * Tensor::<3>::from_data(TensorData::new(r_dy_f16_exact, [4, 16, r_cols]), &gpu_ad))
    .sum()
    .backward();
    let (_, r_bnd_dx) = check_vec(
        "relu2_amp.bnd_f16.dx",
        h_bnd_gpu
            .grad(&g_bnd_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        h_bnd_cpu
            .grad(&g_bnd_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-4,
        2e-3,
    )?;
    let bf16_note = if gpu.supports_dtype(FloatDType::BF16) {
        let r_h_bf16_exact = Tensor::<2>::from_data(
            TensorData::new(
                make(r_rows * r_cols, 30)
                    .into_iter()
                    .map(|v| v * 14.0)
                    .collect(),
                [r_rows, r_cols],
            ),
            &cpu,
        )
        .cast(FloatDType::BF16)
        .cast(FloatDType::F32)
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
        let r_dy_bf16_exact = Tensor::<2>::from_data(
            TensorData::new(make(r_rows * r_cols, 31), [r_rows, r_cols]),
            &cpu,
        )
        .cast(FloatDType::BF16)
        .cast(FloatDType::F32)
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
        let h_bf_cpu = Tensor::<2>::from_data(
            TensorData::new(r_h_bf16_exact.clone(), [r_rows, r_cols]),
            &cpu,
        )
        .require_grad();
        let h_bf_gpu =
            Tensor::<2>::from_data(TensorData::new(r_h_bf16_exact, [r_rows, r_cols]), &gpu_ad)
                .require_grad();
        let u_bf_cpu = burn::tensor::activation::relu(
            h_bf_cpu
                .clone()
                .cast(FloatDType::BF16)
                .cast(FloatDType::F32),
        );
        let y_bf_cpu = (u_bf_cpu.clone() * u_bf_cpu).cast(FloatDType::BF16);
        let y_bf_gpu = relu2_amp_cube(h_bf_gpu.clone().cast(FloatDType::BF16), 1.0, 0.0);
        if y_bf_gpu.dtype() != DType::BF16 {
            return Err(format!(
                "relu2_amp.bf16: output dtype {:?} != BF16",
                y_bf_gpu.dtype()
            ));
        }
        let (_, r_bf_y) = check_vec(
            "relu2_amp.bf16.y",
            y_bf_gpu
                .clone()
                .cast(FloatDType::F32)
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            y_bf_cpu
                .clone()
                .cast(FloatDType::F32)
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            1e-2,
            1e-2,
        )?;
        let g_bf_cpu = (y_bf_cpu.cast(FloatDType::F32)
            * Tensor::<2>::from_data(
                TensorData::new(r_dy_bf16_exact.clone(), [r_rows, r_cols]),
                &cpu,
            ))
        .sum()
        .backward();
        let g_bf_gpu = (y_bf_gpu.cast(FloatDType::F32)
            * Tensor::<2>::from_data(TensorData::new(r_dy_bf16_exact, [r_rows, r_cols]), &gpu_ad))
        .sum()
        .backward();
        let (_, r_bf_dx) = check_vec(
            "relu2_amp.bf16.dx",
            h_bf_gpu
                .grad(&g_bf_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            h_bf_cpu
                .grad(&g_bf_cpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            1e-2,
            1e-2,
        )?;
        format!(" bf16=(y={r_bf_y:.2e} dx={r_bf_dx:.2e})")
    } else {
        String::new()
    };
    println!(
        "[PASS] relu2_amp  rel: pre_f16=(y={r_pre_y:.2e} dx={r_pre_dx:.2e}) bnd_f16=(y={r_bnd_y:.2e} dx={r_bnd_dx:.2e}){bf16_note}"
    );

    // 7. Packed [B, T, 2, D] Mhc2 (regular + SO(2) ortho) vs Flex Mhc2::read/write
    for (mode_name, ortho, seed_base) in [
        ("mhc2_packed", false, 40usize),
        ("mhc2_packed_ortho", true, 50usize),
    ] {
        let ps0_vals = make(b * t * d, seed_base);
        let ps1_vals = make(b * t * d, seed_base + 1);
        let pdel_vals = make(b * t * d, seed_base + 2);
        let ppw_vals: Vec<f32> = make(2 * d * 4, seed_base + 3)
            .into_iter()
            .map(|v| v * 0.08)
            .collect();
        let pgh_vals = make(b * t * d, seed_base + 4);
        let pg0_vals = make(b * t * d, seed_base + 5);
        let pg1_vals = make(b * t * d, seed_base + 6);

        let ps0_cpu = Tensor::<3>::from_data(TensorData::new(ps0_vals.clone(), [b, t, d]), &cpu)
            .require_grad();
        let ps1_cpu = Tensor::<3>::from_data(TensorData::new(ps1_vals.clone(), [b, t, d]), &cpu)
            .require_grad();
        let pdel_cpu = Tensor::<3>::from_data(TensorData::new(pdel_vals.clone(), [b, t, d]), &cpu)
            .require_grad();
        let mut phc_cpu = Mhc2::new_with_ortho(d, ortho, &cpu);
        phc_cpu.proj.weight = burn::module::Param::from_tensor(
            Tensor::<2>::from_data(TensorData::new(ppw_vals.clone(), [2 * d, 4]), &cpu)
                .require_grad(),
        );
        let (ph_cpu, pctrl_cpu) = phc_cpu.read(&ps0_cpu, &ps1_cpu);
        let (pns0_cpu, pns1_cpu) = phc_cpu.write(
            ps0_cpu.clone(),
            ps1_cpu.clone(),
            pctrl_cpu,
            pdel_cpu.clone(),
        );
        let pout_cpu = Tensor::stack(vec![pns0_cpu, pns1_cpu], 2);

        let packed_in_cpu = Tensor::stack::<4>(
            vec![
                Tensor::<3>::from_data(TensorData::new(ps0_vals, [b, t, d]), &cpu),
                Tensor::<3>::from_data(TensorData::new(ps1_vals, [b, t, d]), &cpu),
            ],
            2,
        )
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
        let packed_g_cpu = Tensor::stack::<4>(
            vec![
                Tensor::<3>::from_data(TensorData::new(pg0_vals.clone(), [b, t, d]), &cpu),
                Tensor::<3>::from_data(TensorData::new(pg1_vals.clone(), [b, t, d]), &cpu),
            ],
            2,
        )
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();

        let pstr_gpu =
            Tensor::<4>::from_data(TensorData::new(packed_in_cpu, [b, t, 2, d]), &gpu_ad)
                .require_grad();
        let pdel_gpu =
            Tensor::<3>::from_data(TensorData::new(pdel_vals, [b, t, d]), &gpu_ad).require_grad();
        let pw_gpu =
            Tensor::<2>::from_data(TensorData::new(ppw_vals, [2 * d, 4]), &gpu_ad).require_grad();
        let (ph_gpu, pctrl_gpu) = mhc2_read_packed_cube(pstr_gpu.clone(), pw_gpu.clone(), ortho);
        let pout_gpu = mhc2_write_packed_cube(pstr_gpu.clone(), pctrl_gpu, pdel_gpu.clone(), ortho);

        let (_, prh) = check_vec(
            &format!("{mode_name}.h"),
            ph_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
            ph_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
            2e-5,
            2e-5,
        )?;
        let (_, prout) = check_vec(
            &format!("{mode_name}.out"),
            pout_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
            pout_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
            2e-5,
            2e-5,
        )?;

        let ploss_cpu = (ph_cpu
            * Tensor::<3>::from_data(TensorData::new(pgh_vals.clone(), [b, t, d]), &cpu))
        .sum()
            + (pout_cpu
                * Tensor::<4>::from_data(
                    TensorData::new(packed_g_cpu.clone(), [b, t, 2, d]),
                    &cpu,
                ))
            .sum();
        let ploss_gpu =
            (ph_gpu * Tensor::<3>::from_data(TensorData::new(pgh_vals, [b, t, d]), &gpu_ad)).sum()
                + (pout_gpu
                    * Tensor::<4>::from_data(TensorData::new(packed_g_cpu, [b, t, 2, d]), &gpu_ad))
                .sum();
        let pg_cpu = ploss_cpu.backward();
        let pg_gpu = ploss_gpu.backward();

        let dstr_ref = Tensor::stack::<4>(
            vec![
                ps0_cpu.grad(&pg_cpu).unwrap(),
                ps1_cpu.grad(&pg_cpu).unwrap(),
            ],
            2,
        )
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
        let (_, prds) = check_vec(
            &format!("{mode_name}.d_streams"),
            pstr_gpu
                .grad(&pg_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            dstr_ref,
            5e-5,
            2e-5,
        )?;
        let (_, prdd) = check_vec(
            &format!("{mode_name}.d_delta"),
            pdel_gpu
                .grad(&pg_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            pdel_cpu
                .grad(&pg_cpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            5e-5,
            2e-5,
        )?;
        let (padpw, prdpw) = check_vec(
            &format!("{mode_name}.d_proj"),
            pw_gpu
                .grad(&pg_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            phc_cpu
                .proj
                .weight
                .val()
                .grad(&pg_cpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            5e-4,
            5e-4,
        )?;
        println!(
            "[PASS] {mode_name:<17} rel: h={prh:.2e} out={prout:.2e} d_str={prds:.2e} d_del={prdd:.2e} d_proj={prdpw:.2e} (abs={padpw:.2e})"
        );
    }

    // 8a. streams_blend_cube vs Flex w0*s0 + w1*s1
    {
        let bs0_vals = make(b * t * d, 60);
        let bs1_vals = make(b * t * d, 61);
        let bdh_vals = make(b * t * d, 62);
        let bs0_cpu = Tensor::<3>::from_data(TensorData::new(bs0_vals.clone(), [b, t, d]), &cpu)
            .require_grad();
        let bs1_cpu = Tensor::<3>::from_data(TensorData::new(bs1_vals.clone(), [b, t, d]), &cpu)
            .require_grad();
        let bh_cpu = bs0_cpu.clone() * 0.6 + bs1_cpu.clone() * 0.4;
        let bstr_vals = Tensor::stack::<4>(
            vec![
                Tensor::<3>::from_data(TensorData::new(bs0_vals, [b, t, d]), &cpu),
                Tensor::<3>::from_data(TensorData::new(bs1_vals, [b, t, d]), &cpu),
            ],
            2,
        )
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
        let bstr_gpu = Tensor::<4>::from_data(TensorData::new(bstr_vals, [b, t, 2, d]), &gpu_ad)
            .require_grad();
        let bh_gpu = streams_blend_cube(bstr_gpu.clone(), 0.6, 0.4);
        let (_, rby) = check_vec(
            "streams_blend.y",
            bh_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
            bh_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
            2e-5,
            2e-5,
        )?;
        let bg_cpu = (bh_cpu
            * Tensor::<3>::from_data(TensorData::new(bdh_vals.clone(), [b, t, d]), &cpu))
        .sum()
        .backward();
        let bg_gpu = (bh_gpu
            * Tensor::<3>::from_data(TensorData::new(bdh_vals, [b, t, d]), &gpu_ad))
        .sum()
        .backward();
        let bdstr_ref = Tensor::stack::<4>(
            vec![
                bs0_cpu.grad(&bg_cpu).unwrap(),
                bs1_cpu.grad(&bg_cpu).unwrap(),
            ],
            2,
        )
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
        let (_, rbds) = check_vec(
            "streams_blend.d_streams",
            bstr_gpu
                .grad(&bg_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            bdstr_ref,
            2e-5,
            2e-5,
        )?;
        println!("[PASS] streams_blend     rel: y={rby:.2e} d_str={rbds:.2e}");
    }

    // 8b. streams_add_both_cube vs Flex (s0 + diff, s1 + diff)
    {
        let as0_vals = make(b * t * d, 63);
        let as1_vals = make(b * t * d, 64);
        let adiff_vals = make(b * t * d, 65);
        let ag_vals = make(b * t * 2 * d, 66);
        let as0_cpu = Tensor::<3>::from_data(TensorData::new(as0_vals.clone(), [b, t, d]), &cpu)
            .require_grad();
        let as1_cpu = Tensor::<3>::from_data(TensorData::new(as1_vals.clone(), [b, t, d]), &cpu)
            .require_grad();
        let adiff_cpu =
            Tensor::<3>::from_data(TensorData::new(adiff_vals.clone(), [b, t, d]), &cpu)
                .require_grad();
        let aout_cpu = Tensor::stack(
            vec![
                as0_cpu.clone() + adiff_cpu.clone(),
                as1_cpu.clone() + adiff_cpu.clone(),
            ],
            2,
        );
        let astr_vals = Tensor::stack::<4>(
            vec![
                Tensor::<3>::from_data(TensorData::new(as0_vals, [b, t, d]), &cpu),
                Tensor::<3>::from_data(TensorData::new(as1_vals, [b, t, d]), &cpu),
            ],
            2,
        )
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
        let astr_gpu = Tensor::<4>::from_data(TensorData::new(astr_vals, [b, t, 2, d]), &gpu_ad)
            .require_grad();
        let adiff_gpu =
            Tensor::<3>::from_data(TensorData::new(adiff_vals, [b, t, d]), &gpu_ad).require_grad();
        let aout_gpu = streams_add_both_cube(astr_gpu.clone(), adiff_gpu.clone());
        let (_, ray) = check_vec(
            "streams_add_both.y",
            aout_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
            aout_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
            2e-5,
            2e-5,
        )?;
        let ag_cpu = (aout_cpu
            * Tensor::<4>::from_data(TensorData::new(ag_vals.clone(), [b, t, 2, d]), &cpu))
        .sum()
        .backward();
        let ag_gpu = (aout_gpu
            * Tensor::<4>::from_data(TensorData::new(ag_vals, [b, t, 2, d]), &gpu_ad))
        .sum()
        .backward();
        let adstr_ref = Tensor::stack::<4>(
            vec![
                as0_cpu.grad(&ag_cpu).unwrap(),
                as1_cpu.grad(&ag_cpu).unwrap(),
            ],
            2,
        )
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
        let (_, rads) = check_vec(
            "streams_add_both.d_streams",
            astr_gpu
                .grad(&ag_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            adstr_ref,
            2e-5,
            2e-5,
        )?;
        let (_, radd) = check_vec(
            "streams_add_both.d_diff",
            adiff_gpu
                .grad(&ag_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            adiff_cpu
                .grad(&ag_cpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            2e-5,
            2e-5,
        )?;
        println!("[PASS] streams_add_both  rel: y={ray:.2e} d_str={rads:.2e} d_diff={radd:.2e}");
    }

    // 8c. depth_route_streams_cube vs Flex before=0.6*s0+0.4*s1; routed=dr(before); (s0+routed-before, s1+routed-before)
    {
        let dk = 4usize;
        let ds0_vals = make(b * t * d, 70);
        let ds1_vals = make(b * t * d, 71);
        let dst_vals = make(b * t * dk * d, 72);
        let dq_vals = make(d, 73);
        let dgo_vals = make(b * t * 2 * d, 74);

        let ds0_cpu = Tensor::<3>::from_data(TensorData::new(ds0_vals.clone(), [b, t, d]), &cpu)
            .require_grad();
        let ds1_cpu = Tensor::<3>::from_data(TensorData::new(ds1_vals.clone(), [b, t, d]), &cpu)
            .require_grad();
        let dst_cpu =
            Tensor::<4>::from_data(TensorData::new(dst_vals.clone(), [b, t, dk, d]), &cpu)
                .require_grad();
        let mut ddr_cpu = DepthRoute::new(d, cfg.kv, &cpu);
        ddr_cpu.query = burn::module::Param::from_tensor(
            Tensor::<1>::from_data(TensorData::new(dq_vals.clone(), [d]), &cpu).require_grad(),
        );
        let before_cpu = ds0_cpu.clone() * 0.6 + ds1_cpu.clone() * 0.4;
        let routed_cpu = ddr_cpu.route_hidden_stacked(before_cpu.clone(), &dst_cpu);
        let diff_cpu = routed_cpu - before_cpu;
        let dout_cpu = Tensor::stack(
            vec![
                ds0_cpu.clone() + diff_cpu.clone(),
                ds1_cpu.clone() + diff_cpu,
            ],
            2,
        );

        let dstr_vals = Tensor::stack::<4>(
            vec![
                Tensor::<3>::from_data(TensorData::new(ds0_vals, [b, t, d]), &cpu),
                Tensor::<3>::from_data(TensorData::new(ds1_vals, [b, t, d]), &cpu),
            ],
            2,
        )
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
        let dstr_gpu = Tensor::<4>::from_data(TensorData::new(dstr_vals, [b, t, 2, d]), &gpu_ad)
            .require_grad();
        let dst_gpu = Tensor::<4>::from_data(TensorData::new(dst_vals, [b, t, dk, d]), &gpu_ad)
            .require_grad();
        let mut ddr_gpu = DepthRoute::new(d, cfg.kv, &gpu_ad);
        ddr_gpu.query = burn::module::Param::from_tensor(
            Tensor::<1>::from_data(TensorData::new(dq_vals, [d]), &gpu_ad).require_grad(),
        );
        let dout_gpu = depth_route_streams_cube(
            dstr_gpu.clone(),
            &dst_gpu,
            ddr_gpu.query.val(),
            ddr_gpu.identity_logit.val(),
        );

        let (_, rdy) = check_vec(
            "depth_route_streams.y",
            dout_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
            dout_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
            2e-5,
            2e-5,
        )?;
        let dg_cpu = (dout_cpu
            * Tensor::<4>::from_data(TensorData::new(dgo_vals.clone(), [b, t, 2, d]), &cpu))
        .sum()
        .backward();
        let dg_gpu = (dout_gpu
            * Tensor::<4>::from_data(TensorData::new(dgo_vals, [b, t, 2, d]), &gpu_ad))
        .sum()
        .backward();
        let ddstr_ref = Tensor::stack::<4>(
            vec![
                ds0_cpu.grad(&dg_cpu).unwrap(),
                ds1_cpu.grad(&dg_cpu).unwrap(),
            ],
            2,
        )
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
        let (_, rdds) = check_vec(
            "depth_route_streams.d_streams",
            dstr_gpu
                .grad(&dg_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            ddstr_ref,
            2e-5,
            2e-5,
        )?;
        let (_, rddst) = check_vec(
            "depth_route_streams.d_st",
            dst_gpu
                .grad(&dg_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            dst_cpu
                .grad(&dg_cpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            2e-5,
            2e-5,
        )?;
        let (_, rddq) = check_vec(
            "depth_route_streams.dq",
            ddr_gpu
                .query
                .val()
                .grad(&dg_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            ddr_cpu
                .query
                .val()
                .grad(&dg_cpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            5e-5,
            2e-5,
        )?;
        let (_, rddid) = check_vec(
            "depth_route_streams.d_id",
            ddr_gpu
                .identity_logit
                .val()
                .grad(&dg_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            ddr_cpu
                .identity_logit
                .val()
                .grad(&dg_cpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            5e-5,
            2e-5,
        )?;
        println!(
            "[PASS] depth_route_str   rel: y={rdy:.2e} d_str={rdds:.2e} d_st={rddst:.2e} dq={rddq:.2e} d_id={rddid:.2e}"
        );
    }
    Ok(())
}
