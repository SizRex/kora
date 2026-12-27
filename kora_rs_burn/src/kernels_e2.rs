//! Fused CubeCL 0.11.4 GPU kernels for E2 AdaSemReg (Epps-Pulley SIGReg), eliminating the
//! 4D `[G, K, C, M]` autograd loop in `AdaSemReg::forward`.
//!
//! Architecture (AMD Radeon RX 7900 XTX / gfx1100, Vulkan SPIR-V, Wave32, <= 8 KiB LDS):
//! 1. `e2_ecf_reduce_kernel`: 1 workgroup of `128` threads per `(g, m)` accumulates empirical
//!    characteristic function sums across `n in 0..N` in register `Array<f32>` (8-knot chunks,
//!    strictly ONE global read of `p[g, n, m]` for `K <= 8`) and reduces via 1.0 KiB LDS.
//!    Workgroup `0` additionally reduces `denom = max(sum_n valid_mask[n], 1.0)`.
//! 2. `e2_finalize_per_g_kernel`: 1 workgroup of `64` threads per `g` normalizes `ecf_r`/`ecf_i`,
//!    emits `per_g[g]` (0.25 KiB LDS), and writes compact `[G, M, K]` backward auxiliaries
//!    `dr_wt` and `di_wt` (`12 * 16 * 8 * 4 = 6 KiB` each on Arena/Flagship).
//! 3. `e2_bwd_dp_kernel`: 1 thread per `(g, n, m)` (`256` threads/workgroup, 0 B LDS, zero
//!    atomics, 100% coalesced reads of `p` and writes of `dp`) computes exact analytic `dp`.
//!
//! Dispatches automatically across plain and `Autodiff` CubeCL devices via Burn's
//! `#[backend_extension(Cube, Fusion, Autodiff)]` and `Backward<B, 1>` (differentiable
//! with respect to `p` only; `valid_mask`, `t_knots`, `target`, and `wt` are non-differentiable).

use burn::backend::autodiff::{
    Autodiff, NodeId,
    checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn::backend::fusion::custom::TensorSpec;
use burn::backend::ops::FloatTensorOps;
use burn::backend::wgpu::{CubeBackend, CubeTensor, into_contiguous};
use burn::backend::{Backend, Dispatch, DispatchDevice, backend_extension, tensor::FloatTensor};
use burn::cubecl;
use burn::cubecl::prelude::*;
use burn::tensor::{DType, Device, FloatDType, Shape, Tensor as BT, TensorData};

/// Maximum number of Epps-Pulley positive frequency knots supported by [`e2_epps_pulley_cube`].
pub const MAX_E2_KNOTS: usize = 16;

const ECF_REDUCE_THREADS: u32 = 128;
const FINALIZE_THREADS: u32 = 64;
const BWD_THREADS: u32 = 256;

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

// ============================================================================
// 1. Forward Kernel 1: Empirical Characteristic Function Reduction
// ============================================================================

/// Single-pass (for `K <= 8`, 2-pass for `9 <= K <= 16`) reduction of
/// `sum_r[g, m, k] = sum_n valid_mask[n] * cos(t_knots[k] * p[g, n, m])` and
/// `sum_i[g, m, k] = sum_n valid_mask[n] * sin(t_knots[k] * p[g, n, m])`.
///
/// Workgroup `(g, m)` uses `128` threads, register-resident `Array<f32>` accumulators
/// (constant-indexed for full SPIR-V SROA), and `1,024 B` (`1.0 KiB`) LDS.
/// Workgroup `0` also emits `denom_out[0] = max(sum_n valid_mask[n], 1.0)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn e2_ecf_reduce_kernel(
    p: &Tensor<f32>,
    valid_mask: &Tensor<f32>,
    t_knots: &Tensor<f32>,
    sum_r: &mut Tensor<f32>,
    sum_i: &mut Tensor<f32>,
    denom_out: &mut Tensor<f32>,
    g_len: usize,
    n_len: usize,
    m_len: usize,
    k_len: usize,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= g_len * m_len {
        terminate!();
    }
    let g = job / m_len;
    let m = job - g * m_len;
    let tx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let p_base = g * n_len * m_len + m;

    let mut sh_r = Shared::<[f32]>::new_slice(128usize);
    let mut sh_i = Shared::<[f32]>::new_slice(128usize);
    let mut tk = Array::<f32>::new(8usize);
    let mut acc_r = Array::<f32>::new(8usize);
    let mut acc_i = Array::<f32>::new(8usize);

    let mut k_base = 0usize;
    while k_base < k_len {
        #[unroll]
        for j in 0..8usize {
            let kk = k_base + j;
            let mut tv = f32::new(0.0f32);
            if kk < k_len {
                tv = t_knots[kk];
            }
            tk[j] = tv;
            acc_r[j] = f32::new(0.0f32);
            acc_i[j] = f32::new(0.0f32);
        }

        let mut denom_acc = f32::new(0.0f32);
        let mut n = tx;
        while n < n_len {
            let vm = valid_mask[n];
            if vm != f32::new(0.0f32) {
                denom_acc += vm;
                let pv = p[p_base + n * m_len];
                #[unroll]
                for j in 0..8usize {
                    if k_base + j < k_len {
                        let th = tk[j] * pv;
                        let nr = acc_r[j] + vm * th.cos();
                        let ni = acc_i[j] + vm * th.sin();
                        acc_r[j] = nr;
                        acc_i[j] = ni;
                    }
                }
            }
            n += stride;
        }

        if job == 0usize && k_base == 0usize {
            sh_r[tx] = denom_acc;
            sync_cube();
            let mut step = stride / 2usize;
            while step > 0usize {
                if tx < step {
                    let vd = sh_r[tx] + sh_r[tx + step];
                    sh_r[tx] = vd;
                }
                sync_cube();
                step /= 2usize;
            }
            if tx == 0usize {
                let mut denom = sh_r[0usize];
                if denom < f32::new(1.0f32) {
                    denom = f32::new(1.0f32);
                }
                denom_out[0usize] = denom;
            }
            sync_cube();
        }

        #[unroll]
        for j in 0..8usize {
            let kk = k_base + j;
            if kk < k_len {
                sh_r[tx] = acc_r[j];
                sh_i[tx] = acc_i[j];
                sync_cube();
                let mut step = stride / 2usize;
                while step > 0usize {
                    if tx < step {
                        let vr = sh_r[tx] + sh_r[tx + step];
                        let vi = sh_i[tx] + sh_i[tx + step];
                        sh_r[tx] = vr;
                        sh_i[tx] = vi;
                    }
                    sync_cube();
                    step /= 2usize;
                }
                if tx == 0usize {
                    let out_off = job * k_len + kk;
                    sum_r[out_off] = sh_r[0usize];
                    sum_i[out_off] = sh_i[0usize];
                }
                sync_cube();
            }
        }

        k_base += 8usize;
    }
}

// ============================================================================
// 2. Forward Kernel 2: Finalize `per_g[G]` and Backward Auxiliaries `[G, M, K]`
// ============================================================================

/// Finalizes per-group Epps-Pulley statistic `per_g[g]` and saves compact `[G, M, K]`
/// backward weights `dr_wt` and `di_wt`.
///
/// Workgroup `g` uses `64` threads and `256 B` (`0.25 KiB`) LDS. When `n_len == 0`,
/// `sum_r`, `sum_i`, and `denom_buf` are not read (`ecf = 0`, `inv_denom = 1`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn e2_finalize_per_g_kernel(
    sum_r: &Tensor<f32>,
    sum_i: &Tensor<f32>,
    denom_buf: &Tensor<f32>,
    target: &Tensor<f32>,
    wt: &Tensor<f32>,
    per_g: &mut Tensor<f32>,
    dr_wt: &mut Tensor<f32>,
    di_wt: &mut Tensor<f32>,
    g_len: usize,
    m_len: usize,
    k_len: usize,
    n_len: usize,
) {
    let g = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if g >= g_len {
        terminate!();
    }
    let tx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let mut sh_acc = Shared::<[f32]>::new_slice(64usize);

    let mut inv_denom = f32::new(1.0f32);
    if n_len > 0usize {
        inv_denom = f32::new(1.0f32) / denom_buf[0usize];
    }
    let inv_m = f32::new(1.0f32) / (m_len as f32);
    let bwd_scale = f32::new(2.0f32) * inv_denom * inv_m;
    let mk = m_len * k_len;
    let g_base = g * mk;

    let mut local_sum = f32::new(0.0f32);
    let mut idx = tx;
    while idx < mk {
        let k = idx % k_len;
        let off = g_base + idx;
        let mut er = f32::new(0.0f32);
        let mut ei = f32::new(0.0f32);
        if n_len > 0usize {
            er = sum_r[off] * inv_denom;
            ei = sum_i[off] * inv_denom;
        }
        let dr = er - target[k];
        let di = ei;
        let wk = wt[k];
        local_sum += (dr * dr + di * di) * wk;
        dr_wt[off] = dr * wk * bwd_scale;
        di_wt[off] = di * wk * bwd_scale;
        idx += stride;
    }

    sh_acc[tx] = local_sum;
    sync_cube();

    let mut step = stride / 2usize;
    while step > 0usize {
        if tx < step {
            let v = sh_acc[tx] + sh_acc[tx + step];
            sh_acc[tx] = v;
        }
        sync_cube();
        step /= 2usize;
    }

    if tx == 0usize {
        per_g[g] = sh_acc[0usize] * inv_m;
    }
}

// ============================================================================
// 3. Backward Kernel 3: Coalesced Exact Analytic `dp[G, N, M]`
// ============================================================================

/// Computes exact analytic gradient
/// `dp[g, n, m] = d_per_g[g] * valid_mask[n] * sum_k t_k * (cos(t_k * p) * di_wt - sin(t_k * p) * dr_wt)`.
///
/// 1 thread per `(g, n, m)`, `256` threads/workgroup, `0 B` LDS, zero atomics,
/// 100% coalesced reads of `p` and writes of `dp`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn e2_bwd_dp_kernel(
    d_per_g: &Tensor<f32>,
    p: &Tensor<f32>,
    valid_mask: &Tensor<f32>,
    t_knots: &Tensor<f32>,
    dr_wt: &Tensor<f32>,
    di_wt: &Tensor<f32>,
    dp: &mut Tensor<f32>,
    total: usize,
    n_len: usize,
    m_len: usize,
    k_len: usize,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < total {
        let gn = idx / m_len;
        let m = idx - gn * m_len;
        let g = gn / n_len;
        let n = gn - g * n_len;
        let vm = valid_mask[n];
        let dpg = d_per_g[g];
        if vm == f32::new(0.0f32) || dpg == f32::new(0.0f32) {
            dp[idx] = f32::new(0.0f32);
        } else {
            let scale = dpg * vm;
            let pv = p[idx];
            let gmk_base = (g * m_len + m) * k_len;
            let mut acc = f32::new(0.0f32);
            for k in 0..k_len {
                let tk = t_knots[k];
                let th = tk * pv;
                let term = th.cos() * di_wt[gmk_base + k] - th.sin() * dr_wt[gmk_base + k];
                acc += tk * term;
            }
            dp[idx] = scale * acc;
        }
    }
}

// ============================================================================
// 4. Burn Backend Extension & Autodiff Wiring (`Cube`, `Fusion`, `Autodiff`)
// ============================================================================

fn e2_fwd_meta(
    p: &TensorSpec,
    _valid_mask: &TensorSpec,
    _t_knots: &TensorSpec,
    _target: &TensorSpec,
    _wt: &TensorSpec,
) -> TensorSpec {
    TensorSpec::new(Shape::new([p.shape[0]]), p.dtype)
}

fn e2_raw_meta(
    p: &TensorSpec,
    _valid_mask: &TensorSpec,
    t_knots: &TensorSpec,
    _target: &TensorSpec,
    _wt: &TensorSpec,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    let g = p.shape[0];
    let m = p.shape[2];
    let k = t_knots.shape[0];
    let per_g = TensorSpec::new(Shape::new([g]), p.dtype);
    let aux = TensorSpec::new(Shape::new([g, m, k]), p.dtype);
    (per_g, aux.clone(), aux)
}

fn e2_bwd_meta(
    _d_per_g: &TensorSpec,
    p: &TensorSpec,
    _valid_mask: &TensorSpec,
    _t_knots: &TensorSpec,
    _dr_wt: &TensorSpec,
    _di_wt: &TensorSpec,
) -> TensorSpec {
    p.clone()
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraE2Ext: Backend {
    #[fusion(meta = e2_fwd_meta)]
    fn e2_epps_pulley_fwd(
        p: FloatTensor<Self>,
        valid_mask: FloatTensor<Self>,
        t_knots: FloatTensor<Self>,
        target: FloatTensor<Self>,
        wt: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraE2RawExt: Backend {
    #[fusion(meta = e2_raw_meta)]
    fn e2_epps_pulley_raw(
        p: FloatTensor<Self>,
        valid_mask: FloatTensor<Self>,
        t_knots: FloatTensor<Self>,
        target: FloatTensor<Self>,
        wt: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = e2_bwd_meta)]
    fn e2_epps_pulley_bwd(
        d_per_g: FloatTensor<Self>,
        p: FloatTensor<Self>,
        valid_mask: FloatTensor<Self>,
        t_knots: FloatTensor<Self>,
        dr_wt: FloatTensor<Self>,
        di_wt: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

#[derive(Debug)]
struct E2EppsPulleyGrad;

impl<B: KoraE2RawExt> Backward<B, 1> for E2EppsPulleyGrad {
    type State = (
        NodeId,
        FloatTensor<B>,
        FloatTensor<B>,
        FloatTensor<B>,
        FloatTensor<B>,
    );

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let d_per_g = grads.consume::<B>(&ops.node);
        let (p_id, valid_mask, t_knots, dr_wt, di_wt) = ops.state;
        let p = checkpointer.retrieve_node_output::<FloatTensor<B>>(p_id);
        let [parent_p] = ops.parents;
        if let Some(node) = parent_p {
            let dp = B::e2_epps_pulley_bwd(d_per_g, p, valid_mask, t_knots, dr_wt, di_wt);
            grads.register::<B>(node.id, dp);
        }
    }
}

impl<B: KoraE2RawExt, C: CheckpointStrategy> KoraE2Ext for Autodiff<B, C> {
    fn e2_epps_pulley_fwd(
        p: FloatTensor<Self>,
        valid_mask: FloatTensor<Self>,
        t_knots: FloatTensor<Self>,
        target: FloatTensor<Self>,
        wt: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let prep = <E2EppsPulleyGrad as Backward<B, 1>>::prepare::<C>(E2EppsPulleyGrad, [p.node()])
            .compute_bound()
            .stateful();
        let vm = valid_mask.into_primitive();
        let tk = t_knots.into_primitive();
        let tgt = target.into_primitive();
        let w = wt.into_primitive();
        match prep {
            OpsKind::Tracked(mut op) => {
                let p_id = op.checkpoint(&p);
                let (per_g, dr_wt, di_wt) =
                    B::e2_epps_pulley_raw(p.into_primitive(), vm.clone(), tk.clone(), tgt, w);
                op.finish((p_id, vm, tk, dr_wt, di_wt), per_g)
            }
            OpsKind::UnTracked(op) => {
                let (per_g, _dr_wt, _di_wt) =
                    B::e2_epps_pulley_raw(p.into_primitive(), vm, tk, tgt, w);
                op.finish(per_g)
            }
        }
    }
}

impl KoraE2Ext for CubeBackend {
    fn e2_epps_pulley_fwd(
        p: CubeTensor,
        valid_mask: CubeTensor,
        t_knots: CubeTensor,
        target: CubeTensor,
        wt: CubeTensor,
    ) -> CubeTensor {
        <Self as KoraE2RawExt>::e2_epps_pulley_raw(p, valid_mask, t_knots, target, wt).0
    }
}

impl KoraE2RawExt for CubeBackend {
    fn e2_epps_pulley_raw(
        p: CubeTensor,
        valid_mask: CubeTensor,
        t_knots: CubeTensor,
        target: CubeTensor,
        wt: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let [g, n, m] = p.meta.shape.dims::<3>();
        let [vn] = valid_mask.meta.shape.dims::<1>();
        let [k] = t_knots.meta.shape.dims::<1>();
        let [tk_len] = target.meta.shape.dims::<1>();
        let [wk_len] = wt.meta.shape.dims::<1>();

        assert!(
            g > 0 && m > 0,
            "e2_epps_pulley_cube requires G >= 1 and M >= 1, got G={g} M={m}"
        );
        assert_eq!(
            vn, n,
            "e2_epps_pulley_cube: valid_mask len {vn} must match N={n}"
        );
        assert!(
            (1..=MAX_E2_KNOTS).contains(&k),
            "e2_epps_pulley_cube requires 1 <= K <= {MAX_E2_KNOTS}, got K={k}"
        );
        assert_eq!(
            (tk_len, wk_len),
            (k, k),
            "e2_epps_pulley_cube: target/wt len ({tk_len}, {wk_len}) must match K={k}"
        );
        assert_eq!(
            (
                p.dtype,
                valid_mask.dtype,
                t_knots.dtype,
                target.dtype,
                wt.dtype
            ),
            (DType::F32, DType::F32, DType::F32, DType::F32, DType::F32),
            "e2_epps_pulley_cube requires F32 inputs"
        );
        assert!(
            g.checked_mul(m)
                .and_then(|gm| gm.checked_mul(k))
                .is_some_and(|n_aux| n_aux <= u32::MAX as usize),
            "e2_epps_pulley_cube: G * M * K exceeds 32-bit addressing"
        );
        assert!(
            g.checked_mul(n)
                .and_then(|gn| gn.checked_mul(m))
                .is_some_and(|total| total <= u32::MAX as usize),
            "e2_epps_pulley_cube: G * N * M exceeds 32-bit addressing"
        );

        let target = into_contiguous(target);
        let wt = into_contiguous(wt);

        let sum_r = alloc_f32(&target, Shape::new([g, m, k]));
        let sum_i = alloc_f32(&target, Shape::new([g, m, k]));
        let denom_buf = alloc_f32(&target, Shape::new([1]));
        let per_g = alloc_f32(&target, Shape::new([g]));
        let dr_wt = alloc_f32(&target, Shape::new([g, m, k]));
        let di_wt = alloc_f32(&target, Shape::new([g, m, k]));

        if n > 0 {
            let p = into_contiguous(p);
            let valid_mask = into_contiguous(valid_mask);
            let t_knots = into_contiguous(t_knots);

            // SAFETY: all input/output buffers are contiguous F32 with exact validated shapes,
            // 1 <= K <= MAX_E2_KNOTS, N > 0, and both kernels execute in order on the same stream.
            unsafe {
                e2_ecf_reduce_kernel::launch_unchecked(
                    &target.client,
                    grid_1d(g * m),
                    CubeDim::new_1d(ECF_REDUCE_THREADS),
                    p.clone().into_tensor_arg(),
                    valid_mask.clone().into_tensor_arg(),
                    t_knots.clone().into_tensor_arg(),
                    sum_r.clone().into_tensor_arg(),
                    sum_i.clone().into_tensor_arg(),
                    denom_buf.clone().into_tensor_arg(),
                    g,
                    n,
                    m,
                    k,
                );
            }
        }

        // SAFETY: all buffers are contiguous non-empty F32 with validated shapes; when n == 0,
        // `e2_finalize_per_g_kernel` skips reading `sum_r`, `sum_i`, and `denom_buf`.
        unsafe {
            e2_finalize_per_g_kernel::launch_unchecked(
                &target.client,
                grid_1d(g),
                CubeDim::new_1d(FINALIZE_THREADS),
                sum_r.clone().into_tensor_arg(),
                sum_i.clone().into_tensor_arg(),
                denom_buf.clone().into_tensor_arg(),
                target.clone().into_tensor_arg(),
                wt.clone().into_tensor_arg(),
                per_g.clone().into_tensor_arg(),
                dr_wt.clone().into_tensor_arg(),
                di_wt.clone().into_tensor_arg(),
                g,
                m,
                k,
                n,
            );
        }

        (per_g, dr_wt, di_wt)
    }

    fn e2_epps_pulley_bwd(
        d_per_g: CubeTensor,
        p: CubeTensor,
        valid_mask: CubeTensor,
        t_knots: CubeTensor,
        dr_wt: CubeTensor,
        di_wt: CubeTensor,
    ) -> CubeTensor {
        let [g, n, m] = p.meta.shape.dims::<3>();
        let [dg] = d_per_g.meta.shape.dims::<1>();
        let [vn] = valid_mask.meta.shape.dims::<1>();
        let [k] = t_knots.meta.shape.dims::<1>();
        let [drg, drm, drk] = dr_wt.meta.shape.dims::<3>();
        let [dig, dim, dik] = di_wt.meta.shape.dims::<3>();

        assert_eq!(dg, g, "e2_epps_pulley_bwd: d_per_g len {dg} != G={g}");
        assert_eq!(vn, n, "e2_epps_pulley_bwd: valid_mask len {vn} != N={n}");
        assert_eq!(
            (drg, drm, drk),
            (g, m, k),
            "e2_epps_pulley_bwd: dr_wt shape mismatch"
        );
        assert_eq!(
            (dig, dim, dik),
            (g, m, k),
            "e2_epps_pulley_bwd: di_wt shape mismatch"
        );
        assert_eq!(
            (
                d_per_g.dtype,
                p.dtype,
                valid_mask.dtype,
                t_knots.dtype,
                dr_wt.dtype,
                di_wt.dtype,
            ),
            (
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
            ),
            "e2_epps_pulley_bwd requires F32 tensors"
        );

        let dp = alloc_f32(&d_per_g, Shape::new([g, n, m]));
        if n == 0 {
            return dp;
        }

        let d_per_g = into_contiguous(d_per_g);
        let p = into_contiguous(p);
        let valid_mask = into_contiguous(valid_mask);
        let t_knots = into_contiguous(t_knots);
        let dr_wt = into_contiguous(dr_wt);
        let di_wt = into_contiguous(di_wt);

        let total = g * n * m;
        // SAFETY: all input/output buffers are contiguous F32 with exact validated shapes and total > 0.
        unsafe {
            e2_bwd_dp_kernel::launch_unchecked(
                &d_per_g.client,
                grid_1d(total.div_ceil(BWD_THREADS as usize)),
                CubeDim::new_1d(BWD_THREADS),
                d_per_g.clone().into_tensor_arg(),
                p.clone().into_tensor_arg(),
                valid_mask.clone().into_tensor_arg(),
                t_knots.clone().into_tensor_arg(),
                dr_wt.clone().into_tensor_arg(),
                di_wt.clone().into_tensor_arg(),
                dp.clone().into_tensor_arg(),
                total,
                n,
                m,
                k,
            );
        }
        dp
    }
}

// ============================================================================
// 5. Public API
// ============================================================================

/// Execute fused Epps-Pulley SIGReg (`per_g [G]`) on CubeCL GPU backends with exact
/// analytic `Backward<B, 1>` with respect to `p`.
///
/// Shapes (all FP32):
/// - `p`: `[G, N, M]` (`G >= 1`, `M >= 1`, arbitrary `N >= 0`, arbitrary stride)
/// - `valid_mask`: `[N]` (`0.0` or `1.0`)
/// - `t_knots`, `target`, `wt`: `[K]` (`1 <= K <= MAX_E2_KNOTS`)
/// - Returns `per_g`: `[G]`
pub fn e2_epps_pulley_cube(
    p: BT<3>,
    valid_mask: BT<1>,
    t_knots: BT<1>,
    target: BT<1>,
    wt: BT<1>,
) -> BT<1> {
    let out = <Dispatch as KoraE2Ext>::e2_epps_pulley_fwd(
        p.into_dispatch(),
        valid_mask.into_dispatch(),
        t_knots.into_dispatch(),
        target.into_dispatch(),
        wt.into_dispatch(),
    );
    BT::from_dispatch(out)
}

// ============================================================================
// 6. Live GPU vs Flex-CPU Parity Verifier
// ============================================================================

fn splitmix_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let unit = ((z >> 40) as f32) * (1.0 / 16_777_216.0);
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

fn make_epps_pulley_knots(k_pos: usize, t_max: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let knots = k_pos + 1;
    let dt = t_max / (knots - 1) as f32;
    let mut t_knots = Vec::with_capacity(k_pos);
    let mut target = Vec::with_capacity(k_pos);
    let mut wt = Vec::with_capacity(k_pos);
    for k in 1..knots {
        let tk = (k as f32) * dt;
        let w_trap = if k == knots - 1 { dt } else { 2.0 * dt };
        let tgt = (-0.5 * tk * tk).exp();
        t_knots.push(tk);
        target.push(tgt);
        wt.push(w_trap * tgt);
    }
    (t_knots, target, wt)
}

/// Exact Flex CPU reference matching `AdaSemReg::forward` (`per_g [G]`).
fn ref_e2_epps_pulley_flex(
    p: BT<3>,
    valid_mask: BT<1>,
    t_knots: BT<1>,
    target: BT<1>,
    wt: BT<1>,
) -> BT<1> {
    let [g, n, m] = p.dims();
    let dev = p.device();
    let k = t_knots.dims()[0];

    let denom = valid_mask.clone().sum().clamp_min(1.0);
    let t_view = t_knots.reshape([1, k, 1, 1]);
    let target_view = target.reshape([1, k, 1]);
    let wt_view = wt.reshape([1, k, 1]);

    let mut ecf_r = BT::<3>::zeros([g, k, m], &dev);
    let mut ecf_i = BT::<3>::zeros([g, k, m], &dev);

    let ch = 512usize.min(n.max(1));
    let mut s = 0usize;
    while s < n {
        let e = (s + ch).min(n);
        let pc = p.clone().slice([0..g, s..e, 0..m]);
        let mc = valid_mask.clone().slice(s..e).reshape([1, 1, e - s, 1]);
        let th = pc.unsqueeze_dim::<4>(1) * t_view.clone();
        ecf_r = ecf_r
            + (th.clone().cos() * mc.clone())
                .sum_dim(2)
                .squeeze_dim::<3>(2);
        ecf_i = ecf_i + (th.sin() * mc).sum_dim(2).squeeze_dim::<3>(2);
        s = e;
    }

    let inv_denom = denom.recip().reshape([1, 1, 1]);
    ecf_r = ecf_r * inv_denom.clone();
    ecf_i = ecf_i * inv_denom;

    let dr = ecf_r - target_view;
    ((dr.powf_scalar(2.0) + ecf_i.powf_scalar(2.0)) * wt_view)
        .sum_dim(1)
        .squeeze_dim::<2>(1)
        .mean_dim(1)
        .squeeze_dim::<1>(1)
}

fn check_close(
    label: &str,
    got: &[f32],
    want: &[f32],
    atol: f32,
    rtol: f32,
) -> Result<(f32, f32), String> {
    if got.len() != want.len() {
        return Err(format!("{label}: len {} vs {}", got.len(), want.len()));
    }
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            return Err(format!("{label}[{idx}] non-finite: gpu={g} ref={w}"));
        }
        let diff = (g - w).abs();
        let rel = diff / w.abs().max(1.0);
        max_abs = max_abs.max(diff);
        max_rel = max_rel.max(rel);
        if diff > atol + rtol * w.abs() {
            return Err(format!(
                "{label}[{idx}]: abs={diff:e} rel={rel:e} (gpu={g} ref={w})"
            ));
        }
    }
    Ok((max_abs, max_rel))
}

/// Live GPU vs Flex-CPU forward and backward parity verifier for [`e2_epps_pulley_cube`].
///
/// Validates:
/// 1. Arena-like (`G=12, N=1366, M=16, K=8`, mixed 0/1 mask)
/// 2. Flagship-like (`G=12, N=4096, M=16, K=8`, mixed 0/1 mask)
/// 3. Small odd (`G=3, N=37, M=7, K=5`, odd dimensions)
/// 4. All-zero mask (`G=4, N=64, M=16, K=8`, finite `per_g` parity and exact `dp == 0.0`)
/// 5. Wide multi-chunk knots (`G=5, N=193, M=11, K=13`, plus plain non-autodiff & untracked paths)
/// 6. Non-contiguous transposed `p` (`G=4, N=95, M=9, K=8`)
///
/// Tolerance: `abs <= 2e-5` / `rel <= 2e-5` on both `per_g` and `dp`.
pub fn verify_e2_cube_parity(gpu: &Device) -> Result<String, String> {
    if !is_cube_device(gpu) {
        return Err("verify_e2_cube_parity requires a CubeCL GPU device (e.g. vulkan)".into());
    }
    let cpu = Device::flex().autodiff();
    let gpu_plain = gpu.clone().without_autodiff();
    let gpu_ad = gpu_plain.clone().autodiff();

    const TOL: f32 = 2e-5;

    #[allow(clippy::too_many_arguments)]
    let run_case = |name: &str,
                    g: usize,
                    n: usize,
                    m: usize,
                    k: usize,
                    seed: u64,
                    valid_mask_vals: Vec<f32>,
                    expect_exact_zero_dp: bool,
                    non_contiguous_p: bool,
                    check_plain_and_untracked: bool|
     -> Result<String, String> {
        let p_vals = splitmix_f32(seed, g * n * m, 2.2);
        let d_per_g_vals = splitmix_f32(seed + 1, g, 1.5);
        let (t_vals, tgt_vals, wt_vals) = make_epps_pulley_knots(k, 3.0);

        let build_p = |vals: Vec<f32>, dev: &Device| -> BT<3> {
            if non_contiguous_p {
                // Build [G, M, N] then swap dims 1 and 2 to obtain a non-contiguous [G, N, M] view.
                let mut transposed = vec![0.0f32; g * m * n];
                for gi in 0..g {
                    for ni in 0..n {
                        for mi in 0..m {
                            transposed[(gi * m + mi) * n + ni] = vals[(gi * n + ni) * m + mi];
                        }
                    }
                }
                BT::<3>::from_data(TensorData::new(transposed, [g, m, n]), dev).swap_dims(1, 2)
            } else {
                BT::<3>::from_data(TensorData::new(vals, [g, n, m]), dev)
            }
        };

        // Flex CPU reference (forward + backward).
        let p_cpu_leaf = if non_contiguous_p {
            BT::<3>::from_data(TensorData::new(p_vals.clone(), [g, n, m]), &cpu).require_grad()
        } else {
            build_p(p_vals.clone(), &cpu).require_grad()
        };
        let vm_cpu = BT::<1>::from_data(TensorData::new(valid_mask_vals.clone(), [n]), &cpu);
        let tk_cpu = BT::<1>::from_data(TensorData::new(t_vals.clone(), [k]), &cpu);
        let tgt_cpu = BT::<1>::from_data(TensorData::new(tgt_vals.clone(), [k]), &cpu);
        let wt_cpu = BT::<1>::from_data(TensorData::new(wt_vals.clone(), [k]), &cpu);
        let dpg_cpu = BT::<1>::from_data(TensorData::new(d_per_g_vals.clone(), [g]), &cpu);

        let per_g_cpu =
            ref_e2_epps_pulley_flex(p_cpu_leaf.clone(), vm_cpu, tk_cpu, tgt_cpu, wt_cpu);
        let per_g_cpu_vec = per_g_cpu.clone().into_data().try_into_vec::<f32>().unwrap();
        let grads_cpu = (per_g_cpu * dpg_cpu).sum().backward();
        let dp_cpu_vec = p_cpu_leaf
            .grad(&grads_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();

        // CubeCL GPU (autodiff forward + backward).
        let p_gpu_base = if non_contiguous_p {
            let mut transposed = vec![0.0f32; g * m * n];
            for gi in 0..g {
                for ni in 0..n {
                    for mi in 0..m {
                        transposed[(gi * m + mi) * n + ni] = p_vals[(gi * n + ni) * m + mi];
                    }
                }
            }
            BT::<3>::from_data(TensorData::new(transposed, [g, m, n]), &gpu_ad).require_grad()
        } else {
            BT::<3>::from_data(TensorData::new(p_vals.clone(), [g, n, m]), &gpu_ad).require_grad()
        };
        let p_gpu_in = if non_contiguous_p {
            p_gpu_base.clone().swap_dims(1, 2)
        } else {
            p_gpu_base.clone()
        };

        let vm_gpu = BT::<1>::from_data(TensorData::new(valid_mask_vals.clone(), [n]), &gpu_ad);
        let tk_gpu = BT::<1>::from_data(TensorData::new(t_vals.clone(), [k]), &gpu_ad);
        let tgt_gpu = BT::<1>::from_data(TensorData::new(tgt_vals.clone(), [k]), &gpu_ad);
        let wt_gpu = BT::<1>::from_data(TensorData::new(wt_vals.clone(), [k]), &gpu_ad);
        let dpg_gpu = BT::<1>::from_data(TensorData::new(d_per_g_vals, [g]), &gpu_ad);

        let per_g_gpu = e2_epps_pulley_cube(
            p_gpu_in,
            vm_gpu.clone(),
            tk_gpu.clone(),
            tgt_gpu.clone(),
            wt_gpu.clone(),
        );
        let per_g_gpu_vec = per_g_gpu.clone().into_data().try_into_vec::<f32>().unwrap();
        let grads_gpu = (per_g_gpu * dpg_gpu).sum().backward();
        let dp_gpu_tensor = p_gpu_base.grad(&grads_gpu).unwrap();
        let dp_gpu_vec = if non_contiguous_p {
            dp_gpu_tensor
                .swap_dims(1, 2)
                .into_data()
                .try_into_vec::<f32>()
                .unwrap()
        } else {
            dp_gpu_tensor.into_data().try_into_vec::<f32>().unwrap()
        };

        let (pg_abs, pg_rel) = check_close(
            &format!("{name}.per_g"),
            &per_g_gpu_vec,
            &per_g_cpu_vec,
            TOL,
            TOL,
        )?;
        let (dp_abs, dp_rel) =
            check_close(&format!("{name}.dp"), &dp_gpu_vec, &dp_cpu_vec, TOL, TOL)?;

        if expect_exact_zero_dp {
            for (idx, &v) in dp_gpu_vec.iter().enumerate() {
                if !v.is_finite() || v != 0.0f32 {
                    return Err(format!("{name}.dp[{idx}] expected exact 0.0, got {v}"));
                }
            }
        }

        if check_plain_and_untracked {
            // Untracked path on Autodiff device.
            let p_untracked = build_p(p_vals.clone(), &gpu_ad);
            let pg_untracked = e2_epps_pulley_cube(p_untracked, vm_gpu, tk_gpu, tgt_gpu, wt_gpu)
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            check_close(
                &format!("{name}.per_g(untracked)"),
                &pg_untracked,
                &per_g_cpu_vec,
                TOL,
                TOL,
            )?;

            // Plain non-autodiff CubeCL device.
            let p_plain = build_p(p_vals, &gpu_plain);
            let vm_plain = BT::<1>::from_data(TensorData::new(valid_mask_vals, [n]), &gpu_plain);
            let tk_plain = BT::<1>::from_data(TensorData::new(t_vals, [k]), &gpu_plain);
            let tgt_plain = BT::<1>::from_data(TensorData::new(tgt_vals, [k]), &gpu_plain);
            let wt_plain = BT::<1>::from_data(TensorData::new(wt_vals, [k]), &gpu_plain);
            let pg_plain = e2_epps_pulley_cube(p_plain, vm_plain, tk_plain, tgt_plain, wt_plain)
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            check_close(
                &format!("{name}.per_g(plain)"),
                &pg_plain,
                &per_g_cpu_vec,
                TOL,
                TOL,
            )?;
        }

        Ok(format!(
            "{name}({g}x{n}x{m},K={k}): per_g=({pg_abs:.1e}/{pg_rel:.1e}) dp=({dp_abs:.1e}/{dp_rel:.1e})"
        ))
    };

    let mut summary = Vec::new();

    // 1. Arena-like (G=12, N=1366, M=16, K=8, mixed 0/1 mask).
    let mask_arena: Vec<f32> = (0..1366)
        .map(|i| if i % 13 == 0 || i % 97 == 0 { 0.0 } else { 1.0 })
        .collect();
    summary.push(run_case(
        "arena", 12, 1366, 16, 8, 101, mask_arena, false, false, false,
    )?);

    // 2. Flagship-like (G=12, N=4096, M=16, K=8, mixed 0/1 mask).
    let mask_flagship: Vec<f32> = (0..4096)
        .map(|i| {
            if i < 5 || i % 29 == 0 || (2040..2060).contains(&i) {
                0.0
            } else {
                1.0
            }
        })
        .collect();
    summary.push(run_case(
        "flagship",
        12,
        4096,
        16,
        8,
        202,
        mask_flagship,
        false,
        false,
        false,
    )?);

    // 3. Small odd (G=3, N=37, M=7, K=5, odd dims + mixed mask).
    let mask_odd: Vec<f32> = (0..37)
        .map(|i| if i % 4 == 0 { 0.0 } else { 1.0 })
        .collect();
    summary.push(run_case(
        "odd", 3, 37, 7, 5, 303, mask_odd, false, false, false,
    )?);

    // 4. All-zero mask (G=4, N=64, M=16, K=8, exact dp == 0.0 and finite per_g).
    let mask_zero = vec![0.0f32; 64];
    summary.push(run_case(
        "zero_mask",
        4,
        64,
        16,
        8,
        404,
        mask_zero,
        true,
        false,
        false,
    )?);

    // 5. Multi-chunk K > 8 (G=5, N=193, M=11, K=13, also verifies untracked & plain paths).
    let mask_k13: Vec<f32> = (0..193)
        .map(|i| if i % 7 == 0 { 0.0 } else { 1.0 })
        .collect();
    summary.push(run_case(
        "wide_k13", 5, 193, 11, 13, 505, mask_k13, false, false, true,
    )?);

    // 6. Non-contiguous transposed p (G=4, N=95, M=9, K=8).
    let mask_nc: Vec<f32> = (0..95)
        .map(|i| if i % 5 == 0 { 0.0 } else { 1.0 })
        .collect();
    summary.push(run_case(
        "noncontig",
        4,
        95,
        9,
        8,
        606,
        mask_nc,
        false,
        true,
        false,
    )?);

    Ok(summary.join(" | "))
}
