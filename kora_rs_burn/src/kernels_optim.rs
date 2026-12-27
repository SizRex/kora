//! Fused CubeCL 0.11.4 GPU kernels for Kora v3.0 `Optim510M` hot paths:
//! 1. `balance_direction_2d_cube`: exact factored 11-step alternating row/col L2 Sinkhorn
//!    matching `optim_kora::balance_direction_2d` using only two 1D scale vectors `a: [R]` and
//!    `b: [C]` (eliminating 11 full `[R, C]` materializations) with exact power-of-2 scale
//!    stabilization, specialized coalesced kernels for narrow (`C <= 32`) and wide (`C > 32`)
//!    tables, zero floating-point atomics, and <= 2.2 KiB shared memory per workgroup.
//! 2. `adamw_step_cube` & `adamw_step_scaled_cube`: single-pass coalesced AdamW update returning
//!    `(w_new, m_new, v_new)` matching `Optim510M::adam_update_generic`, with optional on-device
//!    scalar `grad_scale[0]` fusion to fold ZClip-4 scaling directly into the AdamW step.
//! 3. `cautious_muon_update_cube` & `cautious_muon_update_transposed_cube`: single-pass coalesced
//!    Cautious Weight Decay + Muon step `w - (if w * u > 0 { w } else { 0 }) * (lr * wd) - u * lr`,
//!    with 32x32 shared-memory tiled on-the-fly transpose (`4.125 KiB` LDS) to eliminate every
//!    `into_contiguous(u)` copy on 2D and 3D Muon weights.
//! 4. `nesterov_lookahead_cube` & `nesterov_lookahead_transposed_cube`: single-pass coalesced
//!    Nesterov EMA + lookahead matching `optim_kora::nesterov_lookahead` bit-for-bit, with a
//!    32x32 tiled transpose variant eliminating gradient transpose copies on Muon inputs.
//! 5. `unscale_and_sq_norm_cube`: single-pass coalesced gradient unscaling + squared L2 norm
//!    reduction (`1 KiB` LDS, zero FP atomics, IEEE NaN/Inf-preserving) for `DynamicGradScaler`.
//!
//! All operations are non-differentiable optimizer primitives that dispatch automatically on
//! CubeCL GPU backends (Vulkan / WGPU / CUDA / ROCm) across both plain and `Autodiff` devices
//! through Burn's `#[backend_extension(Cube, Fusion, Autodiff)]` boundary.

use burn::backend::autodiff::{Autodiff, checkpoint::strategy::CheckpointStrategy};
use burn::backend::fusion::custom::TensorSpec;
use burn::backend::ops::FloatTensorOps;
use burn::backend::wgpu::{CubeBackend, CubeTensor, into_contiguous};
use burn::backend::{
    AutodiffBackend, Backend, Dispatch, DispatchDevice, backend_extension, tensor::FloatTensor,
};
use burn::cubecl;
use burn::cubecl::prelude::*;
use burn::tensor::{DType, Device, FloatDType, Shape, Tensor as BT, TensorData};

const THREADS: u32 = 256;
const NARROW_COL_MAX: usize = 32;
const ROW_SUM_BLOCKS: usize = 32;
const COL_REDUCE_BLOCKS_NARROW: usize = 512;
const COL_REDUCE_BLOCKS_WIDE: usize = 64;
const UNSCALE_ELEMS_PER_BLOCK: usize = 2048;
const UNSCALE_MAX_BLOCKS: usize = 512;

const BALANCE_K: usize = 11;
const BALANCE_TAU: f32 = 1e-3;
const BALANCE_EPS: f32 = 1e-20;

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
// 1. Factored 11-Step Alternating Row/Col L2 Sinkhorn (`balance_direction_2d`)
// ============================================================================

/// Coalesced row L2 norm kernel for narrow tables (`1 <= C <= 32`):
/// reads `rows_per_tile = 256 / C` contiguous rows per workgroup (1 KiB LDS).
#[cube(launch_unchecked)]
fn balance_rho_narrow_kernel(
    u0: &Tensor<f32>,
    rho: &mut Tensor<f32>,
    rows: usize,
    cols: usize,
    rows_per_tile: usize,
) {
    let tile = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let r_base = tile * rows_per_tile;
    if r_base >= rows {
        terminate!();
    }
    let tx = UNIT_POS_X as usize;
    let tile_elems = rows_per_tile * cols;
    let mut sh_sq = Shared::<[f32]>::new_slice(256usize);

    let mut sq = 0.0f32;
    if tx < tile_elems {
        let local_r = tx / cols;
        if r_base + local_r < rows {
            let v = u0[r_base * cols + tx];
            sq = v * v;
        }
    }
    sh_sq[tx] = sq;
    sync_cube();

    if tx < rows_per_tile {
        let r = r_base + tx;
        if r < rows {
            let mut row_sq = 0.0f32;
            let off = tx * cols;
            for c in 0..cols {
                row_sq += sh_sq[off + c];
            }
            rho[r] = row_sq.sqrt();
        }
    }
}

/// Coalesced row L2 norm kernel for wide tables (`C > 32`):
/// 1 workgroup of 256 threads per row with binary tree reduction in 1 KiB LDS.
#[cube(launch_unchecked)]
fn balance_rho_wide_kernel(u0: &Tensor<f32>, rho: &mut Tensor<f32>, rows: usize, cols: usize) {
    let r = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if r >= rows {
        terminate!();
    }
    let tx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let row_base = r * cols;

    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut acc = 0.0f32;
    let mut c = tx;
    while c < cols {
        let v = u0[row_base + c];
        acc += v * v;
        c += stride;
    }
    smem[tx] = acc;
    sync_cube();

    let mut step = 128usize;
    while step > 0usize {
        if tx < step {
            let v = smem[tx] + smem[tx + step];
            smem[tx] = v;
        }
        sync_cube();
        step /= 2usize;
    }

    if tx == 0usize {
        rho[r] = smem[0usize].sqrt();
    }
}

/// Deterministic Stage-1 1D sum reduction (`[n]` -> `[blocks]`, 1 KiB LDS).
#[cube(launch_unchecked)]
fn reduce_sum_stage1_kernel(x: &Tensor<f32>, partial: &mut Tensor<f32>, n: usize, chunk: usize) {
    let blk = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let tx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let start = blk * chunk;
    let mut end = start + chunk;
    if end > n {
        end = n;
    }

    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut acc = 0.0f32;
    let mut i = start + tx;
    while i < end {
        acc += x[i];
        i += stride;
    }
    smem[tx] = acc;
    sync_cube();

    let mut step = 128usize;
    while step > 0usize {
        if tx < step {
            let v = smem[tx] + smem[tx + step];
            smem[tx] = v;
        }
        sync_cube();
        step /= 2usize;
    }

    if tx == 0usize {
        partial[blk] = smem[0usize];
    }
}

/// Deterministic Stage-2 threshold computation (`thresh = mean(rho) * BALANCE_TAU`)
/// fused with `b[0..cols] = 1.0`.
#[cube(launch_unchecked)]
fn reduce_thresh_and_init_b_kernel(
    partial: &Tensor<f32>,
    thresh_out: &mut Tensor<f32>,
    b: &mut Tensor<f32>,
    blocks: usize,
    rows: usize,
    cols: usize,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < cols {
        b[idx] = 1.0f32;
    }
    if idx == 0usize {
        let mut acc = 0.0f32;
        for blk in 0..blocks {
            acc += partial[blk];
        }
        thresh_out[0usize] = (acc / (rows as f32)) * 1.0e-3f32;
    }
}

/// Fused active-row mask + Sinkhorn step `i = 0` row normalization in place on `a` (holding `rho`).
#[cube(launch_unchecked)]
fn balance_init_a_inplace_kernel(a: &mut Tensor<f32>, thresh: &Tensor<f32>, rows: usize) {
    let r = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if r < rows {
        let rv = a[r];
        if rv > thresh[0usize] {
            a[r] = 1.0f32 / (rv + 1.0e-20f32);
        } else {
            a[r] = 0.0f32;
        }
    }
}

/// Coalesced Stage-1 column L2-squared reduction for narrow tables (`1 <= C <= 32`, 1 KiB LDS).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn balance_col_sq_narrow_stage1_kernel(
    u0: &Tensor<f32>,
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    partial: &mut Tensor<f32>,
    rows: usize,
    cols: usize,
    rows_per_tile: usize,
    total_tiles: usize,
    chunk_tiles: usize,
) {
    let blk = CUBE_POS_X as usize;
    let tx = UNIT_POS_X as usize;
    let tile_elems = rows_per_tile * cols;
    let local_r = tx / cols;
    let local_c = tx - local_r * cols;

    let t_start = blk * chunk_tiles;
    let mut t_end = t_start + chunk_tiles;
    if t_end > total_tiles {
        t_end = total_tiles;
    }

    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut acc = 0.0f32;
    if tx < tile_elems {
        let bc = b[local_c];
        if bc != 0.0f32 {
            let mut t = t_start;
            while t < t_end {
                let r_base = t * rows_per_tile;
                let r = r_base + local_r;
                if r < rows {
                    let ar = a[r];
                    if ar != 0.0f32 {
                        let v = (u0[r_base * cols + tx] * ar) * bc;
                        acc += v * v;
                    }
                }
                t += 1usize;
            }
        }
    }
    smem[tx] = acc;
    sync_cube();

    if tx < cols {
        let mut col_sum = 0.0f32;
        for k in 0..rows_per_tile {
            col_sum += smem[k * cols + tx];
        }
        partial[blk * cols + tx] = col_sum;
    }
}

/// Coalesced 32x8 Stage-1 column L2-squared reduction for wide tables (`C > 32`, 1 KiB LDS).
#[cube(launch_unchecked)]
fn balance_col_sq_wide_stage1_kernel(
    u0: &Tensor<f32>,
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    partial: &mut Tensor<f32>,
    rows: usize,
    cols: usize,
    chunk: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let c = CUBE_POS_X as usize * 32usize + tx;
    let blk = CUBE_POS_Y as usize;
    let start = blk * chunk;
    let mut end = start + chunk;
    if end > rows {
        end = rows;
    }

    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut acc = 0.0f32;
    if c < cols {
        let bc = b[c];
        if bc != 0.0f32 {
            let mut r = start + ty;
            while r < end {
                let ar = a[r];
                if ar != 0.0f32 {
                    let v = (u0[r * cols + c] * ar) * bc;
                    acc += v * v;
                }
                r += 8usize;
            }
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
    if ty == 0usize && c < cols {
        partial[blk * cols + c] = smem[tx] + smem[tx + 32usize];
    }
}

/// Shared Stage-2 column reduction + in-place update of `b[c]` with exact power-of-2 `gamma`.
#[cube(launch_unchecked)]
fn balance_col_update_b_stage2_kernel(
    partial: &Tensor<f32>,
    b: &mut Tensor<f32>,
    blocks: usize,
    cols: usize,
    gamma: f32,
) {
    let c = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if c < cols {
        let mut col_sq = 0.0f32;
        for blk in 0..blocks {
            col_sq += partial[blk * cols + c];
        }
        if col_sq > 0.0f32 {
            b[c] = (b[c] / (col_sq.sqrt() + 1.0e-20f32)) * gamma;
        } else {
            b[c] = 0.0f32;
        }
    }
}

/// Coalesced even-step row L2 norm + in-place `a[r]` update for narrow tables (`1 <= C <= 32`,
/// 2,176 bytes LDS).
#[cube(launch_unchecked)]
fn balance_row_norm_narrow_kernel(
    u0: &Tensor<f32>,
    a: &mut Tensor<f32>,
    b: &Tensor<f32>,
    rows: usize,
    cols: usize,
    rows_per_tile: usize,
    inv_gamma: f32,
) {
    let tile = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let r_base = tile * rows_per_tile;
    if r_base >= rows {
        terminate!();
    }
    let tx = UNIT_POS_X as usize;
    let tile_elems = rows_per_tile * cols;

    let mut sh_sq = Shared::<[f32]>::new_slice(256usize);
    let mut sh_a = Shared::<[f32]>::new_slice(256usize);
    let mut sh_b = Shared::<[f32]>::new_slice(32usize);

    if tx < cols {
        sh_b[tx] = b[tx] * inv_gamma;
    }
    if tx < rows_per_tile {
        let r = r_base + tx;
        if r < rows {
            sh_a[tx] = a[r];
        } else {
            sh_a[tx] = 0.0f32;
        }
    }
    sync_cube();

    let mut sq = 0.0f32;
    if tx < tile_elems {
        let local_r = tx / cols;
        let local_c = tx - local_r * cols;
        if r_base + local_r < rows {
            let ar = sh_a[local_r];
            if ar != 0.0f32 {
                let v = (u0[r_base * cols + tx] * ar) * sh_b[local_c];
                sq = v * v;
            }
        }
    }
    sh_sq[tx] = sq;
    sync_cube();

    if tx < rows_per_tile {
        let r = r_base + tx;
        if r < rows {
            let ar = sh_a[tx];
            if ar != 0.0f32 {
                let mut row_sq = 0.0f32;
                let off = tx * cols;
                for c in 0..cols {
                    row_sq += sh_sq[off + c];
                }
                if row_sq > 0.0f32 {
                    a[r] = (ar * inv_gamma) / (row_sq.sqrt() + 1.0e-20f32);
                } else {
                    a[r] = 0.0f32;
                }
            }
        }
    }
}

/// Coalesced even-step row L2 norm + in-place `a[r]` update for wide tables (`C > 32`, 1 KiB LDS).
#[cube(launch_unchecked)]
fn balance_row_norm_wide_kernel(
    u0: &Tensor<f32>,
    a: &mut Tensor<f32>,
    b: &Tensor<f32>,
    rows: usize,
    cols: usize,
    inv_gamma: f32,
) {
    let r = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if r >= rows {
        terminate!();
    }
    let tx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let row_base = r * cols;
    let ar = a[r];

    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut acc = 0.0f32;
    if ar != 0.0f32 {
        let mut c = tx;
        while c < cols {
            let v = (u0[row_base + c] * ar) * (b[c] * inv_gamma);
            acc += v * v;
            c += stride;
        }
    }
    smem[tx] = acc;
    sync_cube();

    let mut step = 128usize;
    while step > 0usize {
        if tx < step {
            let v = smem[tx] + smem[tx + step];
            smem[tx] = v;
        }
        sync_cube();
        step /= 2usize;
    }

    if tx == 0usize {
        let row_sq = smem[0usize];
        if row_sq > 0.0f32 {
            a[r] = (ar * inv_gamma) / (row_sq.sqrt() + 1.0e-20f32);
        } else {
            a[r] = 0.0f32;
        }
    }
}

/// Single coalesced finalization pass: `out[r, c] = (u0[r, c] * a[r]) * (b[c] * sqrt(C))`.
#[cube(launch_unchecked)]
fn balance_finalize_kernel(
    u0: &Tensor<f32>,
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    out: &mut Tensor<f32>,
    total: usize,
    cols: usize,
    sqrt_c: f32,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < total {
        let r = idx / cols;
        let c = idx - r * cols;
        out[idx] = (u0[idx] * a[r]) * (b[c] * sqrt_c);
    }
}

// ============================================================================
// 2. Single-Pass Coalesced AdamW Kernel (`adamw_step`)
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn adamw_step_kernel(
    w: &Tensor<f32>,
    g: &Tensor<f32>,
    m: &Tensor<f32>,
    v: &Tensor<f32>,
    w_out: &mut Tensor<f32>,
    m_out: &mut Tensor<f32>,
    v_out: &mut Tensor<f32>,
    n: usize,
    lr: f32,
    wd: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < n {
        let wi = w[idx];
        let gi = g[idx];
        let mn = m[idx] * b1 + gi * (1.0f32 - b1);
        let vn = v[idx] * b2 + gi * gi * (1.0f32 - b2);
        let m_hat = mn / bc1;
        let mut v_hat = vn / bc2;
        if v_hat < 0.0f32 {
            v_hat = 0.0f32;
        }
        let w_dec = if wd > 0.0f32 {
            wi * (1.0f32 - lr * wd)
        } else {
            wi
        };
        w_out[idx] = w_dec - (m_hat / (v_hat.sqrt() + eps)) * lr;
        m_out[idx] = mn;
        v_out[idx] = vn;
    }
}

/// Single-pass coalesced AdamW kernel with inline on-device scalar `grad_scale[0]` (ZClip-4).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn adamw_step_scaled_kernel(
    w: &Tensor<f32>,
    g: &Tensor<f32>,
    m: &Tensor<f32>,
    v: &Tensor<f32>,
    grad_scale: &Tensor<f32>,
    w_out: &mut Tensor<f32>,
    m_out: &mut Tensor<f32>,
    v_out: &mut Tensor<f32>,
    n: usize,
    lr: f32,
    wd: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < n {
        let sc = grad_scale[0usize];
        let wi = w[idx];
        let gi = g[idx] * sc;
        let mn = m[idx] * b1 + gi * (1.0f32 - b1);
        let vn = v[idx] * b2 + gi * gi * (1.0f32 - b2);
        let m_hat = mn / bc1;
        let mut v_hat = vn / bc2;
        if v_hat < 0.0f32 {
            v_hat = 0.0f32;
        }
        let w_dec = if wd > 0.0f32 {
            wi * (1.0f32 - lr * wd)
        } else {
            wi
        };
        w_out[idx] = w_dec - (m_hat / (v_hat.sqrt() + eps)) * lr;
        m_out[idx] = mn;
        v_out[idx] = vn;
    }
}

// ============================================================================
// 3. Single-Pass Coalesced Cautious Muon Update (`cautious_muon_update`)
// ============================================================================

#[cube(launch_unchecked)]
fn cautious_muon_update_kernel(
    w: &Tensor<f32>,
    u: &Tensor<f32>,
    out: &mut Tensor<f32>,
    n: usize,
    lr: f32,
    lr_wd: f32,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < n {
        let wi = w[idx];
        let ui = u[idx];
        let src = select(wi * ui > 0.0f32, wi, 0.0f32);
        out[idx] = wi - src * lr_wd - ui * lr;
    }
}

/// Coalesced 32x32 tiled transpose + Cautious Weight Decay Muon update (`4.125 KiB` LDS,
/// zero shared bank conflicts): reads `u: [E, out_dim, in_dim]` coalesced along `in_dim`,
/// transposes in LDS, reads `w: [E, in_dim, out_dim]` coalesced along `out_dim`, and writes
/// `out` coalesced in `[E, in_dim, out_dim]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn cautious_muon_update_transposed_kernel(
    w: &Tensor<f32>,
    u: &Tensor<f32>,
    out: &mut Tensor<f32>,
    in_dim: usize,
    out_dim: usize,
    lr: f32,
    lr_wd: f32,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let in_base = CUBE_POS_X as usize * 32usize;
    let out_base = CUBE_POS_Y as usize * 32usize;
    let e = CUBE_POS_Z as usize;
    let mat_elems = in_dim * out_dim;
    let batch_off = e * mat_elems;

    // 32 x 33 padded tile = 1056 f32s = 4,224 bytes LDS (zero bank conflicts).
    let mut tile = Shared::<[f32]>::new_slice(1056usize);

    let i_in = in_base + tx;
    let mut k = 0usize;
    while k < 4usize {
        let dr = ty + k * 8usize;
        let o_in = out_base + dr;
        if o_in < out_dim && i_in < in_dim {
            tile[dr * 33usize + tx] = u[batch_off + o_in * in_dim + i_in];
        }
        k += 1usize;
    }
    sync_cube();

    let o_out = out_base + tx;
    let mut k2 = 0usize;
    while k2 < 4usize {
        let dc = ty + k2 * 8usize;
        let i_out = in_base + dc;
        if i_out < in_dim && o_out < out_dim {
            let ui = tile[tx * 33usize + dc];
            let dst_idx = batch_off + i_out * out_dim + o_out;
            let wi = w[dst_idx];
            let src = select(wi * ui > 0.0f32, wi, 0.0f32);
            out[dst_idx] = wi - src * lr_wd - ui * lr;
        }
        k2 += 1usize;
    }
}

// ============================================================================
// 4. Single-Pass Nesterov Lookahead (`nesterov_lookahead` + tiled transpose)
// ============================================================================

/// Flat 1D single-pass Nesterov EMA + lookahead matching `optim_kora::nesterov_lookahead`:
/// `m_new = m + (g - m) * ema_weight`, `look = m_new + (g - m_new) * look_weight`.
#[cube(launch_unchecked)]
fn nesterov_lookahead_kernel(
    mom: &Tensor<f32>,
    g: &Tensor<f32>,
    mom_out: &mut Tensor<f32>,
    look_out: &mut Tensor<f32>,
    n: usize,
    ema_weight: f32,
    look_weight: f32,
) {
    let idx = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < n {
        let mi = mom[idx];
        let gi = g[idx];
        let mn = mi + (gi - mi) * ema_weight;
        let lk = mn + (gi - mn) * look_weight;
        mom_out[idx] = mn;
        look_out[idx] = lk;
    }
}

/// Coalesced 32x32 tiled transpose + Nesterov lookahead (`4.125 KiB` LDS, zero bank conflicts):
/// reads `g: [E, in_dim, out_dim]` coalesced along `out_dim`, transposes in LDS, reads
/// `mom: [E, out_dim, in_dim]` coalesced along `in_dim`, and writes `mom_out` & `look_out`
/// coalesced in `[E, out_dim, in_dim]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn nesterov_lookahead_transposed_kernel(
    mom: &Tensor<f32>,
    g: &Tensor<f32>,
    mom_out: &mut Tensor<f32>,
    look_out: &mut Tensor<f32>,
    in_dim: usize,
    out_dim: usize,
    ema_weight: f32,
    look_weight: f32,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let out_base = CUBE_POS_X as usize * 32usize;
    let in_base = CUBE_POS_Y as usize * 32usize;
    let e = CUBE_POS_Z as usize;
    let mat_elems = in_dim * out_dim;
    let batch_off = e * mat_elems;

    // 32 x 33 padded tile = 1056 f32s = 4,224 bytes LDS (zero bank conflicts).
    let mut tile = Shared::<[f32]>::new_slice(1056usize);

    let o_in = out_base + tx;
    let mut k = 0usize;
    while k < 4usize {
        let dr = ty + k * 8usize;
        let i_in = in_base + dr;
        if i_in < in_dim && o_in < out_dim {
            tile[dr * 33usize + tx] = g[batch_off + i_in * out_dim + o_in];
        }
        k += 1usize;
    }
    sync_cube();

    let i_out = in_base + tx;
    let mut k2 = 0usize;
    while k2 < 4usize {
        let dc = ty + k2 * 8usize;
        let o_out = out_base + dc;
        if o_out < out_dim && i_out < in_dim {
            let gi = tile[tx * 33usize + dc];
            let dst_idx = batch_off + o_out * in_dim + i_out;
            let mi = mom[dst_idx];
            let mn = mi + (gi - mi) * ema_weight;
            let lk = mn + (gi - mn) * look_weight;
            mom_out[dst_idx] = mn;
            look_out[dst_idx] = lk;
        }
        k2 += 1usize;
    }
}

// ============================================================================
// 5. Fused Unscale + Squared L2 Norm (`unscale_and_sq_norm`)
// ============================================================================

/// Single-pass coalesced unscale + per-block squared L2 norm reduction (`1 KiB` LDS, zero FP
/// atomics): writes `ug[i] = g[i] * inv_scale` and reduces `sum(ug[i]^2)` into `partial[blk]`.
/// IEEE `+` preserves NaN and Inf across the binary tree reduction.
#[cube(launch_unchecked)]
fn unscale_and_sq_norm_stage1_kernel(
    g: &Tensor<f32>,
    ug: &mut Tensor<f32>,
    partial: &mut Tensor<f32>,
    n: usize,
    inv_scale: f32,
) {
    let blk = CUBE_POS_X as usize;
    let tx = UNIT_POS_X as usize;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut acc = 0.0f32;
    let mut i = blk * (CUBE_DIM_X as usize) + tx;
    while i < n {
        let u = g[i] * inv_scale;
        ug[i] = u;
        acc += u * u;
        i += stride;
    }
    smem[tx] = acc;
    sync_cube();

    let mut step = 128usize;
    while step > 0usize {
        if tx < step {
            let v = smem[tx] + smem[tx + step];
            smem[tx] = v;
        }
        sync_cube();
        step /= 2usize;
    }

    if tx == 0usize {
        partial[blk] = smem[0usize];
    }
}

/// Single-workgroup Stage-2 sum reduction (`[blocks]` -> `[1]`, `1 KiB` LDS, zero FP atomics).
#[cube(launch_unchecked)]
fn reduce_sum_1d_final_kernel(partial: &Tensor<f32>, out: &mut Tensor<f32>, blocks: usize) {
    let tx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let mut acc = 0.0f32;
    let mut i = tx;
    while i < blocks {
        acc += partial[i];
        i += stride;
    }
    smem[tx] = acc;
    sync_cube();

    let mut step = 128usize;
    while step > 0usize {
        if tx < step {
            let v = smem[tx] + smem[tx + step];
            smem[tx] = v;
        }
        sync_cube();
        step /= 2usize;
    }

    if tx == 0usize {
        out[0usize] = smem[0usize];
    }
}

// ============================================================================
// 6. Burn Backend Extension Wiring (`Cube`, `Fusion`, `Autodiff`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn adamw_step_meta(
    w: &TensorSpec,
    _g: &TensorSpec,
    _m: &TensorSpec,
    _v: &TensorSpec,
    _lr: &f32,
    _wd: &f32,
    _b1: &f32,
    _b2: &f32,
    _eps: &f32,
    _bc1: &f32,
    _bc2: &f32,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    (w.clone(), w.clone(), w.clone())
}

#[allow(clippy::too_many_arguments)]
fn adamw_step_scaled_meta(
    w: &TensorSpec,
    _g: &TensorSpec,
    _m: &TensorSpec,
    _v: &TensorSpec,
    _grad_scale: &TensorSpec,
    _lr: &f32,
    _wd: &f32,
    _b1: &f32,
    _b2: &f32,
    _eps: &f32,
    _bc1: &f32,
    _bc2: &f32,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    (w.clone(), w.clone(), w.clone())
}

fn nesterov_lookahead_meta(
    mom: &TensorSpec,
    _g: &TensorSpec,
    _ema_weight: &f32,
    _look_weight: &f32,
) -> (TensorSpec, TensorSpec) {
    (mom.clone(), mom.clone())
}

fn unscale_and_sq_norm_meta(g: &TensorSpec, _inv_scale: &f32) -> (TensorSpec, TensorSpec) {
    (g.clone(), TensorSpec::new(Shape::new([1]), DType::F32))
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraOptimExt: Backend {
    #[fusion(dtype = lookahead, shape = lookahead)]
    fn balance_direction_2d(lookahead: FloatTensor<Self>) -> FloatTensor<Self>;

    #[allow(clippy::too_many_arguments)]
    #[fusion(meta = adamw_step_meta)]
    fn adamw_step(
        w: FloatTensor<Self>,
        g: FloatTensor<Self>,
        m: FloatTensor<Self>,
        v: FloatTensor<Self>,
        lr: f32,
        wd: f32,
        b1: f32,
        b2: f32,
        eps: f32,
        bc1: f32,
        bc2: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[allow(clippy::too_many_arguments)]
    #[fusion(meta = adamw_step_scaled_meta)]
    fn adamw_step_scaled(
        w: FloatTensor<Self>,
        g: FloatTensor<Self>,
        m: FloatTensor<Self>,
        v: FloatTensor<Self>,
        grad_scale: FloatTensor<Self>,
        lr: f32,
        wd: f32,
        b1: f32,
        b2: f32,
        eps: f32,
        bc1: f32,
        bc2: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(dtype = w, shape = w)]
    fn cautious_muon_update(
        w: FloatTensor<Self>,
        u: FloatTensor<Self>,
        lr: f32,
        wd: f32,
    ) -> FloatTensor<Self>;

    #[fusion(dtype = w, shape = w)]
    fn cautious_muon_update_transposed(
        w: FloatTensor<Self>,
        u: FloatTensor<Self>,
        lr: f32,
        wd: f32,
    ) -> FloatTensor<Self>;

    #[fusion(meta = nesterov_lookahead_meta)]
    fn nesterov_lookahead(
        mom: FloatTensor<Self>,
        g: FloatTensor<Self>,
        ema_weight: f32,
        look_weight: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = nesterov_lookahead_meta)]
    fn nesterov_lookahead_transposed(
        mom: FloatTensor<Self>,
        g: FloatTensor<Self>,
        ema_weight: f32,
        look_weight: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = unscale_and_sq_norm_meta)]
    fn unscale_and_sq_norm(
        g: FloatTensor<Self>,
        inv_scale: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

impl<B: KoraOptimExt, C: CheckpointStrategy> KoraOptimExt for Autodiff<B, C> {
    fn balance_direction_2d(lookahead: FloatTensor<Self>) -> FloatTensor<Self> {
        let out = B::balance_direction_2d(lookahead.into_primitive());
        <Self as AutodiffBackend>::from_inner(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn adamw_step(
        w: FloatTensor<Self>,
        g: FloatTensor<Self>,
        m: FloatTensor<Self>,
        v: FloatTensor<Self>,
        lr: f32,
        wd: f32,
        b1: f32,
        b2: f32,
        eps: f32,
        bc1: f32,
        bc2: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (wn, mn, vn) = B::adamw_step(
            w.into_primitive(),
            g.into_primitive(),
            m.into_primitive(),
            v.into_primitive(),
            lr,
            wd,
            b1,
            b2,
            eps,
            bc1,
            bc2,
        );
        (
            <Self as AutodiffBackend>::from_inner(wn),
            <Self as AutodiffBackend>::from_inner(mn),
            <Self as AutodiffBackend>::from_inner(vn),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn adamw_step_scaled(
        w: FloatTensor<Self>,
        g: FloatTensor<Self>,
        m: FloatTensor<Self>,
        v: FloatTensor<Self>,
        grad_scale: FloatTensor<Self>,
        lr: f32,
        wd: f32,
        b1: f32,
        b2: f32,
        eps: f32,
        bc1: f32,
        bc2: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let (wn, mn, vn) = B::adamw_step_scaled(
            w.into_primitive(),
            g.into_primitive(),
            m.into_primitive(),
            v.into_primitive(),
            grad_scale.into_primitive(),
            lr,
            wd,
            b1,
            b2,
            eps,
            bc1,
            bc2,
        );
        (
            <Self as AutodiffBackend>::from_inner(wn),
            <Self as AutodiffBackend>::from_inner(mn),
            <Self as AutodiffBackend>::from_inner(vn),
        )
    }

    fn cautious_muon_update(
        w: FloatTensor<Self>,
        u: FloatTensor<Self>,
        lr: f32,
        wd: f32,
    ) -> FloatTensor<Self> {
        let out = B::cautious_muon_update(w.into_primitive(), u.into_primitive(), lr, wd);
        <Self as AutodiffBackend>::from_inner(out)
    }

    fn cautious_muon_update_transposed(
        w: FloatTensor<Self>,
        u: FloatTensor<Self>,
        lr: f32,
        wd: f32,
    ) -> FloatTensor<Self> {
        let out =
            B::cautious_muon_update_transposed(w.into_primitive(), u.into_primitive(), lr, wd);
        <Self as AutodiffBackend>::from_inner(out)
    }

    fn nesterov_lookahead(
        mom: FloatTensor<Self>,
        g: FloatTensor<Self>,
        ema_weight: f32,
        look_weight: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let (mn, lk) = B::nesterov_lookahead(
            mom.into_primitive(),
            g.into_primitive(),
            ema_weight,
            look_weight,
        );
        (
            <Self as AutodiffBackend>::from_inner(mn),
            <Self as AutodiffBackend>::from_inner(lk),
        )
    }

    fn nesterov_lookahead_transposed(
        mom: FloatTensor<Self>,
        g: FloatTensor<Self>,
        ema_weight: f32,
        look_weight: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let (mn, lk) = B::nesterov_lookahead_transposed(
            mom.into_primitive(),
            g.into_primitive(),
            ema_weight,
            look_weight,
        );
        (
            <Self as AutodiffBackend>::from_inner(mn),
            <Self as AutodiffBackend>::from_inner(lk),
        )
    }

    fn unscale_and_sq_norm(
        g: FloatTensor<Self>,
        inv_scale: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let (ug, sq) = B::unscale_and_sq_norm(g.into_primitive(), inv_scale);
        (
            <Self as AutodiffBackend>::from_inner(ug),
            <Self as AutodiffBackend>::from_inner(sq),
        )
    }
}

impl KoraOptimExt for CubeBackend {
    fn balance_direction_2d(lookahead: CubeTensor) -> CubeTensor {
        let u0 = into_contiguous(lookahead);
        let [rows, cols] = u0.meta.shape.dims::<2>();
        assert!(
            rows > 0 && cols > 0,
            "balance_direction_2d_cube: lookahead must be non-empty, got [{rows}, {cols}]"
        );
        assert_eq!(
            u0.dtype,
            DType::F32,
            "balance_direction_2d_cube: lookahead must be F32, got {:?}",
            u0.dtype
        );
        let total = rows
            .checked_mul(cols)
            .expect("balance_direction_2d_cube: element count overflow");
        assert!(
            total <= u32::MAX as usize,
            "balance_direction_2d_cube: element count {total} exceeds 32-bit addressing"
        );
        assert!(
            cols.div_ceil(32) <= 65_535,
            "balance_direction_2d_cube: column count {cols} exceeds 2D grid X limit"
        );

        let narrow = cols <= NARROW_COL_MAX;
        let rows_per_tile = if narrow {
            (THREADS as usize) / cols
        } else {
            1usize
        };
        let total_tiles = rows.div_ceil(rows_per_tile);

        // Exact power-of-2 rebalance factor near `sqrt(R / C)` prevents opposite drift of `a`
        // and `b` across alternating steps with zero mantissa rounding error.
        let ratio_sqrt = ((rows as f64) / (cols as f64)).sqrt();
        let exp = ratio_sqrt.log2().round().clamp(-30.0, 30.0) as i32;
        let gamma = 2.0f32.powi(exp);
        let inv_gamma = 2.0f32.powi(-exp);
        let sqrt_c = (cols as f32).sqrt();

        let sum_max_blocks = ROW_SUM_BLOCKS.min(rows);
        let sum_chunk = rows.div_ceil(sum_max_blocks);
        let sum_blocks = rows.div_ceil(sum_chunk);

        let (col_blocks, col_chunk) = if narrow {
            let max_b = COL_REDUCE_BLOCKS_NARROW.min(total_tiles);
            let ch = total_tiles.div_ceil(max_b);
            (total_tiles.div_ceil(ch), ch)
        } else {
            let max_b = COL_REDUCE_BLOCKS_WIDE.min(rows);
            let ch = rows.div_ceil(max_b);
            (rows.div_ceil(ch), ch)
        };

        let a = alloc_f32(&u0, Shape::new([rows]));
        let b = alloc_f32(&u0, Shape::new([cols]));
        let sum_partial = alloc_f32(&u0, Shape::new([sum_blocks]));
        let thresh = alloc_f32(&u0, Shape::new([1]));
        let col_partial = alloc_f32(&u0, Shape::new([col_blocks * cols]));
        let out = alloc_f32(&u0, Shape::new([rows, cols]));

        // SAFETY: all buffers are contiguous F32 with validated non-empty shapes; every kernel
        // enforces exact bounds checks and executes sequentially on `&u0.client`.
        unsafe {
            // Step 0a: compute row L2 norms `rho[r]` into `a`.
            if narrow {
                balance_rho_narrow_kernel::launch_unchecked(
                    &u0.client,
                    grid_1d(total_tiles),
                    CubeDim::new_1d(THREADS),
                    u0.clone().into_tensor_arg(),
                    a.clone().into_tensor_arg(),
                    rows,
                    cols,
                    rows_per_tile,
                );
            } else {
                balance_rho_wide_kernel::launch_unchecked(
                    &u0.client,
                    grid_1d(rows),
                    CubeDim::new_1d(THREADS),
                    u0.clone().into_tensor_arg(),
                    a.clone().into_tensor_arg(),
                    rows,
                    cols,
                );
            }

            // Step 0b: deterministic 2-stage `thresh = mean(rho) * BALANCE_TAU` + `b = 1.0`.
            reduce_sum_stage1_kernel::launch_unchecked(
                &u0.client,
                CubeCount::Static(sum_blocks as u32, 1, 1),
                CubeDim::new_1d(THREADS),
                a.clone().into_tensor_arg(),
                sum_partial.clone().into_tensor_arg(),
                rows,
                sum_chunk,
            );
            reduce_thresh_and_init_b_kernel::launch_unchecked(
                &u0.client,
                grid_1d(cols.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                sum_partial.clone().into_tensor_arg(),
                thresh.clone().into_tensor_arg(),
                b.clone().into_tensor_arg(),
                sum_blocks,
                rows,
                cols,
            );

            // Step 0c: fused active mask + Sinkhorn step `i = 0` row norm in place on `a`.
            balance_init_a_inplace_kernel::launch_unchecked(
                &u0.client,
                grid_1d(rows.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                a.clone().into_tensor_arg(),
                thresh.clone().into_tensor_arg(),
                rows,
            );

            // Steps `i = 1..BALANCE_K` (odd = column norm updating `b`, even = row norm updating `a`).
            for i in 1..BALANCE_K {
                if i % 2 == 1 {
                    if narrow {
                        balance_col_sq_narrow_stage1_kernel::launch_unchecked(
                            &u0.client,
                            CubeCount::Static(col_blocks as u32, 1, 1),
                            CubeDim::new_1d(THREADS),
                            u0.clone().into_tensor_arg(),
                            a.clone().into_tensor_arg(),
                            b.clone().into_tensor_arg(),
                            col_partial.clone().into_tensor_arg(),
                            rows,
                            cols,
                            rows_per_tile,
                            total_tiles,
                            col_chunk,
                        );
                    } else {
                        balance_col_sq_wide_stage1_kernel::launch_unchecked(
                            &u0.client,
                            CubeCount::Static(cols.div_ceil(32) as u32, col_blocks as u32, 1),
                            CubeDim::new_2d(32, 8),
                            u0.clone().into_tensor_arg(),
                            a.clone().into_tensor_arg(),
                            b.clone().into_tensor_arg(),
                            col_partial.clone().into_tensor_arg(),
                            rows,
                            cols,
                            col_chunk,
                        );
                    }
                    balance_col_update_b_stage2_kernel::launch_unchecked(
                        &u0.client,
                        grid_1d(cols.div_ceil(THREADS as usize)),
                        CubeDim::new_1d(THREADS),
                        col_partial.clone().into_tensor_arg(),
                        b.clone().into_tensor_arg(),
                        col_blocks,
                        cols,
                        gamma,
                    );
                } else if narrow {
                    balance_row_norm_narrow_kernel::launch_unchecked(
                        &u0.client,
                        grid_1d(total_tiles),
                        CubeDim::new_1d(THREADS),
                        u0.clone().into_tensor_arg(),
                        a.clone().into_tensor_arg(),
                        b.clone().into_tensor_arg(),
                        rows,
                        cols,
                        rows_per_tile,
                        inv_gamma,
                    );
                } else {
                    balance_row_norm_wide_kernel::launch_unchecked(
                        &u0.client,
                        grid_1d(rows),
                        CubeDim::new_1d(THREADS),
                        u0.clone().into_tensor_arg(),
                        a.clone().into_tensor_arg(),
                        b.clone().into_tensor_arg(),
                        rows,
                        cols,
                        inv_gamma,
                    );
                }
            }

            // Final coalesced pass applying `(u0[r, c] * a[r]) * (b[c] * sqrt(C))`.
            balance_finalize_kernel::launch_unchecked(
                &u0.client,
                grid_1d(total.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                u0.clone().into_tensor_arg(),
                a.clone().into_tensor_arg(),
                b.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                total,
                cols,
                sqrt_c,
            );
        }

        out
    }

    #[allow(clippy::too_many_arguments)]
    fn adamw_step(
        w: CubeTensor,
        g: CubeTensor,
        m: CubeTensor,
        v: CubeTensor,
        lr: f32,
        wd: f32,
        b1: f32,
        b2: f32,
        eps: f32,
        bc1: f32,
        bc2: f32,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let w = into_contiguous(w);
        let g = into_contiguous(g);
        let m = into_contiguous(m);
        let v = into_contiguous(v);

        let [n] = w.meta.shape.dims::<1>();
        debug_assert_eq!(g.meta.shape.dims::<1>(), [n]);
        debug_assert_eq!(m.meta.shape.dims::<1>(), [n]);
        debug_assert_eq!(v.meta.shape.dims::<1>(), [n]);
        assert_eq!(
            (w.dtype, g.dtype, m.dtype, v.dtype),
            (DType::F32, DType::F32, DType::F32, DType::F32),
            "adamw_step_cube: w, g, m, v must all be F32"
        );
        assert!(
            n <= u32::MAX as usize,
            "adamw_step_cube: element count {n} exceeds 32-bit addressing"
        );

        let w_out = alloc_f32(&w, Shape::new([n]));
        let m_out = alloc_f32(&w, Shape::new([n]));
        let v_out = alloc_f32(&w, Shape::new([n]));

        if n > 0 {
            // SAFETY: all input/output buffers are contiguous F32 with exact validated length `n`.
            unsafe {
                adamw_step_kernel::launch_unchecked(
                    &w.client,
                    grid_1d(n.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    w.clone().into_tensor_arg(),
                    g.clone().into_tensor_arg(),
                    m.clone().into_tensor_arg(),
                    v.clone().into_tensor_arg(),
                    w_out.clone().into_tensor_arg(),
                    m_out.clone().into_tensor_arg(),
                    v_out.clone().into_tensor_arg(),
                    n,
                    lr,
                    wd,
                    b1,
                    b2,
                    eps,
                    bc1,
                    bc2,
                );
            }
        }

        (w_out, m_out, v_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn adamw_step_scaled(
        w: CubeTensor,
        g: CubeTensor,
        m: CubeTensor,
        v: CubeTensor,
        grad_scale: CubeTensor,
        lr: f32,
        wd: f32,
        b1: f32,
        b2: f32,
        eps: f32,
        bc1: f32,
        bc2: f32,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let w = into_contiguous(w);
        let g = into_contiguous(g);
        let m = into_contiguous(m);
        let v = into_contiguous(v);
        let grad_scale = into_contiguous(grad_scale);

        let [n] = w.meta.shape.dims::<1>();
        debug_assert_eq!(g.meta.shape.dims::<1>(), [n]);
        debug_assert_eq!(m.meta.shape.dims::<1>(), [n]);
        debug_assert_eq!(v.meta.shape.dims::<1>(), [n]);
        assert_eq!(
            grad_scale.meta.shape.dims::<1>(),
            [1],
            "adamw_step_scaled_cube: grad_scale must have shape [1]"
        );
        assert_eq!(
            (w.dtype, g.dtype, m.dtype, v.dtype, grad_scale.dtype),
            (DType::F32, DType::F32, DType::F32, DType::F32, DType::F32),
            "adamw_step_scaled_cube: w, g, m, v, grad_scale must all be F32"
        );
        assert!(
            n <= u32::MAX as usize,
            "adamw_step_scaled_cube: element count {n} exceeds 32-bit addressing"
        );

        let w_out = alloc_f32(&w, Shape::new([n]));
        let m_out = alloc_f32(&w, Shape::new([n]));
        let v_out = alloc_f32(&w, Shape::new([n]));

        if n > 0 {
            // SAFETY: all input/output buffers are contiguous F32 with validated shapes (`n` and `[1]`).
            unsafe {
                adamw_step_scaled_kernel::launch_unchecked(
                    &w.client,
                    grid_1d(n.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    w.clone().into_tensor_arg(),
                    g.clone().into_tensor_arg(),
                    m.clone().into_tensor_arg(),
                    v.clone().into_tensor_arg(),
                    grad_scale.clone().into_tensor_arg(),
                    w_out.clone().into_tensor_arg(),
                    m_out.clone().into_tensor_arg(),
                    v_out.clone().into_tensor_arg(),
                    n,
                    lr,
                    wd,
                    b1,
                    b2,
                    eps,
                    bc1,
                    bc2,
                );
            }
        }

        (w_out, m_out, v_out)
    }

    fn cautious_muon_update(w: CubeTensor, u: CubeTensor, lr: f32, wd: f32) -> CubeTensor {
        let w = into_contiguous(w);
        let u = into_contiguous(u);

        let [n] = w.meta.shape.dims::<1>();
        debug_assert_eq!(u.meta.shape.dims::<1>(), [n]);
        assert_eq!(
            (w.dtype, u.dtype),
            (DType::F32, DType::F32),
            "cautious_muon_update_cube: w and u must both be F32"
        );
        assert!(
            n <= u32::MAX as usize,
            "cautious_muon_update_cube: element count {n} exceeds 32-bit addressing"
        );

        let out = alloc_f32(&w, Shape::new([n]));
        let lr_wd = lr * wd;

        if n > 0 {
            // SAFETY: all input/output buffers are contiguous F32 with exact validated length `n`.
            unsafe {
                cautious_muon_update_kernel::launch_unchecked(
                    &w.client,
                    grid_1d(n.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    w.clone().into_tensor_arg(),
                    u.clone().into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    n,
                    lr,
                    lr_wd,
                );
            }
        }

        out
    }

    fn cautious_muon_update_transposed(
        w: CubeTensor,
        u: CubeTensor,
        lr: f32,
        wd: f32,
    ) -> CubeTensor {
        let w = into_contiguous(w);
        let u = into_contiguous(u);

        let [e, in_dim, out_dim] = w.meta.shape.dims::<3>();
        assert_eq!(
            u.meta.shape.dims::<3>(),
            [e, out_dim, in_dim],
            "cautious_muon_update_transposed_cube: expected u shape [{e}, {out_dim}, {in_dim}], got {:?}",
            u.meta.shape.dims::<3>()
        );
        assert_eq!(
            (w.dtype, u.dtype),
            (DType::F32, DType::F32),
            "cautious_muon_update_transposed_cube: w and u must both be F32"
        );
        let total = e
            .checked_mul(in_dim)
            .and_then(|v| v.checked_mul(out_dim))
            .expect("cautious_muon_update_transposed_cube: element count overflow");
        assert!(
            total <= u32::MAX as usize,
            "cautious_muon_update_transposed_cube: element count {total} exceeds 32-bit addressing"
        );
        let tiles_in = in_dim.div_ceil(32);
        let tiles_out = out_dim.div_ceil(32);
        assert!(
            e <= 65_535 && tiles_in <= 65_535 && tiles_out <= 65_535,
            "cautious_muon_update_transposed_cube: grid [{tiles_in}, {tiles_out}, {e}] exceeds limits"
        );

        let out = alloc_f32(&w, Shape::new([e, in_dim, out_dim]));
        let lr_wd = lr * wd;

        if total > 0 {
            // SAFETY: all buffers are contiguous F32 with validated matching transposed shapes.
            unsafe {
                cautious_muon_update_transposed_kernel::launch_unchecked(
                    &w.client,
                    CubeCount::Static(tiles_in as u32, tiles_out as u32, e as u32),
                    CubeDim::new_2d(32, 8),
                    w.clone().into_tensor_arg(),
                    u.clone().into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    in_dim,
                    out_dim,
                    lr,
                    lr_wd,
                );
            }
        }

        out
    }

    fn nesterov_lookahead(
        mom: CubeTensor,
        g: CubeTensor,
        ema_weight: f32,
        look_weight: f32,
    ) -> (CubeTensor, CubeTensor) {
        let mom = into_contiguous(mom);
        let g = into_contiguous(g);

        let [n] = mom.meta.shape.dims::<1>();
        debug_assert_eq!(g.meta.shape.dims::<1>(), [n]);
        assert_eq!(
            (mom.dtype, g.dtype),
            (DType::F32, DType::F32),
            "nesterov_lookahead_cube: mom and g must both be F32"
        );
        assert!(
            n <= u32::MAX as usize,
            "nesterov_lookahead_cube: element count {n} exceeds 32-bit addressing"
        );

        let mom_out = alloc_f32(&mom, Shape::new([n]));
        let look_out = alloc_f32(&mom, Shape::new([n]));

        if n > 0 {
            // SAFETY: all buffers are contiguous F32 with exact validated length `n`.
            unsafe {
                nesterov_lookahead_kernel::launch_unchecked(
                    &mom.client,
                    grid_1d(n.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    mom.clone().into_tensor_arg(),
                    g.clone().into_tensor_arg(),
                    mom_out.clone().into_tensor_arg(),
                    look_out.clone().into_tensor_arg(),
                    n,
                    ema_weight,
                    look_weight,
                );
            }
        }

        (mom_out, look_out)
    }

    fn nesterov_lookahead_transposed(
        mom: CubeTensor,
        g: CubeTensor,
        ema_weight: f32,
        look_weight: f32,
    ) -> (CubeTensor, CubeTensor) {
        let mom = into_contiguous(mom);
        let g = into_contiguous(g);

        let [e, out_dim, in_dim] = mom.meta.shape.dims::<3>();
        assert_eq!(
            g.meta.shape.dims::<3>(),
            [e, in_dim, out_dim],
            "nesterov_lookahead_transposed_cube: expected g shape [{e}, {in_dim}, {out_dim}], got {:?}",
            g.meta.shape.dims::<3>()
        );
        assert_eq!(
            (mom.dtype, g.dtype),
            (DType::F32, DType::F32),
            "nesterov_lookahead_transposed_cube: mom and g must both be F32"
        );
        let total = e
            .checked_mul(out_dim)
            .and_then(|v| v.checked_mul(in_dim))
            .expect("nesterov_lookahead_transposed_cube: element count overflow");
        assert!(
            total <= u32::MAX as usize,
            "nesterov_lookahead_transposed_cube: element count {total} exceeds 32-bit addressing"
        );
        let tiles_out = out_dim.div_ceil(32);
        let tiles_in = in_dim.div_ceil(32);
        assert!(
            e <= 65_535 && tiles_out <= 65_535 && tiles_in <= 65_535,
            "nesterov_lookahead_transposed_cube: grid [{tiles_out}, {tiles_in}, {e}] exceeds limits"
        );

        let mom_out = alloc_f32(&mom, Shape::new([e, out_dim, in_dim]));
        let look_out = alloc_f32(&mom, Shape::new([e, out_dim, in_dim]));

        if total > 0 {
            // SAFETY: all buffers are contiguous F32 with validated matching transposed shapes.
            unsafe {
                nesterov_lookahead_transposed_kernel::launch_unchecked(
                    &mom.client,
                    CubeCount::Static(tiles_out as u32, tiles_in as u32, e as u32),
                    CubeDim::new_2d(32, 8),
                    mom.clone().into_tensor_arg(),
                    g.clone().into_tensor_arg(),
                    mom_out.clone().into_tensor_arg(),
                    look_out.clone().into_tensor_arg(),
                    in_dim,
                    out_dim,
                    ema_weight,
                    look_weight,
                );
            }
        }

        (mom_out, look_out)
    }

    fn unscale_and_sq_norm(g: CubeTensor, inv_scale: f32) -> (CubeTensor, CubeTensor) {
        let g = into_contiguous(g);
        let [n] = g.meta.shape.dims::<1>();
        assert_eq!(
            g.dtype,
            DType::F32,
            "unscale_and_sq_norm_cube: g must be F32, got {:?}",
            g.dtype
        );
        assert!(
            n <= u32::MAX as usize,
            "unscale_and_sq_norm_cube: element count {n} exceeds 32-bit addressing"
        );

        if n == 0 {
            let ug = alloc_f32(&g, Shape::new([0]));
            let sq = CubeBackend::float_zeros(Shape::new([1]), &g.device, FloatDType::F32);
            return (ug, sq);
        }

        let ug = alloc_f32(&g, Shape::new([n]));
        let sq = alloc_f32(&g, Shape::new([1]));
        let blocks = n.div_ceil(UNSCALE_ELEMS_PER_BLOCK).min(UNSCALE_MAX_BLOCKS);

        if blocks == 1 {
            // Single workgroup reduces directly into `sq[0]` with zero Stage-2 launch.
            // SAFETY: buffers are contiguous F32 with validated shapes `[n]` and `[1]`.
            unsafe {
                unscale_and_sq_norm_stage1_kernel::launch_unchecked(
                    &g.client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(THREADS),
                    g.clone().into_tensor_arg(),
                    ug.clone().into_tensor_arg(),
                    sq.clone().into_tensor_arg(),
                    n,
                    inv_scale,
                );
            }
        } else {
            let partial = alloc_f32(&g, Shape::new([blocks]));
            // SAFETY: buffers are contiguous F32 with validated shapes `[n]`, `[blocks]`, `[1]`.
            unsafe {
                unscale_and_sq_norm_stage1_kernel::launch_unchecked(
                    &g.client,
                    CubeCount::Static(blocks as u32, 1, 1),
                    CubeDim::new_1d(THREADS),
                    g.clone().into_tensor_arg(),
                    ug.clone().into_tensor_arg(),
                    partial.clone().into_tensor_arg(),
                    n,
                    inv_scale,
                );
                reduce_sum_1d_final_kernel::launch_unchecked(
                    &g.client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(THREADS),
                    partial.clone().into_tensor_arg(),
                    sq.clone().into_tensor_arg(),
                    blocks,
                );
            }
        }

        (ug, sq)
    }
}

// ============================================================================
// 7. Public API
// ============================================================================

/// Execute exact factored 11-step alternating row/col L2 Sinkhorn on CubeCL GPU backends.
///
/// Matches `optim_kora::balance_direction_2d` on `[R, C]` FP32 tensors without allocating
/// intermediate `[R, C]` buffers across the 11 iterations. Works seamlessly on both plain and
/// `Autodiff` CubeCL devices (returning an untracked tensor).
pub fn balance_direction_2d_cube(lookahead: BT<2>) -> BT<2> {
    let out = <Dispatch as KoraOptimExt>::balance_direction_2d(lookahead.into_dispatch());
    BT::from_dispatch(out)
}

/// Execute a single-pass coalesced AdamW step on CubeCL GPU backends.
///
/// Matches `Optim510M::adam_update_generic` on flattened 1D FP32 tensors (`[N]`) and returns
/// `(w_new, m_new, v_new)`. Works seamlessly on both plain and `Autodiff` CubeCL devices.
#[allow(clippy::too_many_arguments)]
pub fn adamw_step_cube(
    w: BT<1>,
    g: BT<1>,
    m: BT<1>,
    v: BT<1>,
    lr: f32,
    wd: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
) -> (BT<1>, BT<1>, BT<1>) {
    let (wn, mn, vn) = <Dispatch as KoraOptimExt>::adamw_step(
        w.into_dispatch(),
        g.into_dispatch(),
        m.into_dispatch(),
        v.into_dispatch(),
        lr,
        wd,
        b1,
        b2,
        eps,
        bc1,
        bc2,
    );
    (
        BT::from_dispatch(wn),
        BT::from_dispatch(mn),
        BT::from_dispatch(vn),
    )
}

/// Execute a single-pass coalesced AdamW step with inline scalar `grad_scale[0]` (ZClip-4) on
/// CubeCL GPU backends.
///
/// Matches `adamw_step_cube(w, g * grad_scale, m, v, ...)` without a separate gradient scaling
/// pass. Works seamlessly on both plain and `Autodiff` CubeCL devices.
#[allow(clippy::too_many_arguments)]
pub fn adamw_step_scaled_cube(
    w: BT<1>,
    g: BT<1>,
    m: BT<1>,
    v: BT<1>,
    grad_scale: BT<1>,
    lr: f32,
    wd: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
) -> (BT<1>, BT<1>, BT<1>) {
    let (wn, mn, vn) = <Dispatch as KoraOptimExt>::adamw_step_scaled(
        w.into_dispatch(),
        g.into_dispatch(),
        m.into_dispatch(),
        v.into_dispatch(),
        grad_scale.into_dispatch(),
        lr,
        wd,
        b1,
        b2,
        eps,
        bc1,
        bc2,
    );
    (
        BT::from_dispatch(wn),
        BT::from_dispatch(mn),
        BT::from_dispatch(vn),
    )
}

/// Execute a single-pass coalesced Cautious Weight Decay + Muon parameter update on CubeCL GPU
/// backends: `out[i] = w[i] - (if w[i] * u[i] > 0 { w[i] } else { 0 }) * (lr * wd) - u[i] * lr`.
///
/// Works directly on flattened 1D FP32 views of 2D or 3D Muon weights without transposing.
pub fn cautious_muon_update_cube(w: BT<1>, u: BT<1>, lr: f32, wd: f32) -> BT<1> {
    let out = <Dispatch as KoraOptimExt>::cautious_muon_update(
        w.into_dispatch(),
        u.into_dispatch(),
        lr,
        wd,
    );
    BT::from_dispatch(out)
}

/// Execute a single-pass coalesced 32x32 tiled Cautious Weight Decay + Muon update on CubeCL GPU
/// backends where `w` is stored in Burn `[E, in_dim, out_dim]` layout and `u_pt` is stored in
/// contiguous PyTorch `[E, out_dim, in_dim]` layout (zero transpose buffer copy).
pub fn cautious_muon_update_transposed_cube(w: BT<3>, u_pt: BT<3>, lr: f32, wd: f32) -> BT<3> {
    let out = <Dispatch as KoraOptimExt>::cautious_muon_update_transposed(
        w.into_dispatch(),
        u_pt.into_dispatch(),
        lr,
        wd,
    );
    BT::from_dispatch(out)
}

/// Execute a single-pass coalesced Nesterov EMA + lookahead on CubeCL GPU backends:
/// `m_new = m + (g - m) * ema_weight`, `look = m_new + (g - m_new) * look_weight`.
///
/// Matches `optim_kora::nesterov_lookahead` bit-for-bit on contiguous tensors of arbitrary rank.
pub fn nesterov_lookahead_cube<const D: usize>(
    mom: BT<D>,
    g: BT<D>,
    ema_weight: f32,
    look_weight: f32,
) -> (BT<D>, BT<D>) {
    let shape = mom.dims();
    debug_assert_eq!(g.dims(), shape);
    let n: usize = shape.iter().product();
    let (mn, lk) = <Dispatch as KoraOptimExt>::nesterov_lookahead(
        mom.reshape([n]).into_dispatch(),
        g.reshape([n]).into_dispatch(),
        ema_weight,
        look_weight,
    );
    (
        BT::<1>::from_dispatch(mn).reshape(shape),
        BT::<1>::from_dispatch(lk).reshape(shape),
    )
}

/// Execute a single-pass coalesced 32x32 tiled transpose + Nesterov EMA + lookahead on CubeCL GPU
/// backends where `mom_pt` is in PyTorch `[E, out_dim, in_dim]` layout and `g` is in contiguous
/// Burn `[E, in_dim, out_dim]` layout (zero gradient transpose copy).
pub fn nesterov_lookahead_transposed_cube(
    mom_pt: BT<3>,
    g: BT<3>,
    ema_weight: f32,
    look_weight: f32,
) -> (BT<3>, BT<3>) {
    let (mn, lk) = <Dispatch as KoraOptimExt>::nesterov_lookahead_transposed(
        mom_pt.into_dispatch(),
        g.into_dispatch(),
        ema_weight,
        look_weight,
    );
    (BT::from_dispatch(mn), BT::from_dispatch(lk))
}

/// Execute a single-pass coalesced unscale + squared L2 norm reduction on CubeCL GPU backends:
/// returns `(ug, sq_norm)` where `ug[i] = g[i] * inv_scale` and `sq_norm = [sum(ug[i]^2)]`.
pub fn unscale_and_sq_norm_cube(g: BT<1>, inv_scale: f32) -> (BT<1>, BT<1>) {
    let (ug, sq) = <Dispatch as KoraOptimExt>::unscale_and_sq_norm(g.into_dispatch(), inv_scale);
    (BT::from_dispatch(ug), BT::from_dispatch(sq))
}

// ============================================================================
// 8. Live GPU vs Flex-CPU Parity Verifier
// ============================================================================

fn ref_balance_direction_2d_flex(lookahead: BT<2>) -> BT<2> {
    let [_r, c] = lookahead.dims();
    let rho = lookahead.clone().powf_scalar(2.0).sum_dim(1).sqrt();
    let thresh = rho.clone().mean().reshape([1, 1]) * BALANCE_TAU;
    let active = rho.greater(thresh).float();
    let mut u = lookahead * active;
    for i in 0..BALANCE_K {
        let dim = 1 - (i % 2);
        let len = u.clone().powf_scalar(2.0).sum_dim(dim).sqrt();
        u = u / (len + BALANCE_EPS);
    }
    u * (c as f32).sqrt()
}

#[allow(clippy::too_many_arguments)]
fn ref_adamw_step_flex(
    w: BT<1>,
    g: BT<1>,
    m: BT<1>,
    v: BT<1>,
    lr: f32,
    wd: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
) -> (BT<1>, BT<1>, BT<1>) {
    let m_new = m * b1 + g.clone() * (1.0 - b1);
    let v_new = v * b2 + g.powf_scalar(2.0) * (1.0 - b2);
    let m_hat = m_new.clone() / bc1;
    let v_hat = v_new.clone() / bc2;
    let w_decayed = if wd > 0.0 { w * (1.0 - lr * wd) } else { w };
    let w_new = w_decayed - (m_hat / (v_hat.clamp_min(0.0).sqrt() + eps)) * lr;
    (w_new, m_new, v_new)
}

fn ref_cautious_muon_flex(w: BT<1>, u: BT<1>, lr: f32, wd: f32) -> BT<1> {
    let aligned = (w.clone() * u.clone()).greater_elem(0.0).float();
    let src = w.clone() * aligned;
    w - src * (lr * wd) - u * lr
}

fn ref_nesterov_lookahead_flex<const D: usize>(
    mom: BT<D>,
    g: BT<D>,
    ema_weight: f32,
    look_weight: f32,
) -> (BT<D>, BT<D>) {
    let m_new = mom.clone() + (g.clone() - mom) * ema_weight;
    let look = m_new.clone() + (g - m_new.clone()) * look_weight;
    (m_new, look)
}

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

fn check_max_abs(label: &str, got: &[f32], want: &[f32], tol: f32) -> Result<f32, String> {
    if got.len() != want.len() {
        return Err(format!("{label}: len {} vs {}", got.len(), want.len()));
    }
    let mut max_abs = 0.0f32;
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            return Err(format!("{label}[{idx}] non-finite: gpu={g} ref={w}"));
        }
        let diff = (g - w).abs();
        let rel = diff / w.abs().max(1.0);
        max_abs = max_abs.max(rel);
        if diff >= tol + tol * w.abs() {
            return Err(format!(
                "{label}[{idx}]: gpu={g} vs ref={w} (abs={diff:e}, rel={rel:e} >= tol={tol:e})"
            ));
        }
    }
    Ok(max_abs)
}

/// Live Vulkan/CubeCL GPU vs exact Flex-CPU parity verifier for all fused optimizer kernels:
/// - `balance_direction_2d_cube` on narrow tables (`[4096, 8]`, `[4096, 16]` with zero rows +
///   below-threshold rows, `[257, 7]` with zero column, `[128, 16]` at `1e-12` scale, `[64, 16]`
///   all-zeros) and wide tables (`[512, 256]`, `[256, 768]`) -> `max_abs < 1e-5`.
/// - `adamw_step_cube` & `adamw_step_scaled_cube` (`grad_scale in {0.37, 1.0}`) with
///   `wd in {0.0, 0.03}` and `step in {1, 50}` -> `max_abs < 1e-6`.
/// - `cautious_muon_update_cube` & `cautious_muon_update_transposed_cube` with mixed
///   positive/negative/zero `w * u` and non-multiple-of-32 3D banks -> `max_abs < 1e-6`.
/// - `nesterov_lookahead_cube` & `nesterov_lookahead_transposed_cube` -> `max_abs < 1e-6`.
/// - `unscale_and_sq_norm_cube` on empty, small, large multi-block, odd sizes, and NaN/Inf/MAX
///   propagation -> `ug < 1e-6`, `sq_norm < 1e-5` rel.
///
/// Exercises both plain and `Autodiff` CubeCL devices and asserts all outputs remain untracked.
pub fn verify_optim_cube_parity(device: &Device) -> Result<String, String> {
    if !is_cube_device(device) {
        return Err("verify_optim_cube_parity requires a CubeCL GPU device (e.g. vulkan)".into());
    }
    let gpu_plain = device.clone().without_autodiff();
    let gpu_ad = gpu_plain.clone().autodiff();
    let cpu = Device::flex();

    let mut summary = Vec::new();

    // 1. `balance_direction_2d_cube`: narrow and wide tables with edge cases.
    let run_balance = |label: &str,
                       dev: &Device,
                       expect_ad: bool,
                       rows: usize,
                       cols: usize,
                       data: Vec<f32>,
                       tol: f32|
     -> Result<String, String> {
        let g_in = BT::<2>::from_data(TensorData::new(data.clone(), [rows, cols]), dev);
        let g_out = balance_direction_2d_cube(g_in);
        if expect_ad && g_out.is_tracked() {
            return Err(format!("{label}: output must be untracked"));
        }
        let c_in = BT::<2>::from_data(TensorData::new(data, [rows, cols]), &cpu);
        let c_out = ref_balance_direction_2d_flex(c_in);

        let got = g_out.into_data().try_into_vec::<f32>().unwrap();
        let want = c_out.into_data().try_into_vec::<f32>().unwrap();
        let mx = check_max_abs(label, &got, &want, tol)?;
        Ok(format!("{label}({rows}x{cols})={mx:.2e}"))
    };

    // 1a. Narrow [4096, 8] with zero rows + below-threshold rows (plain device).
    {
        let (rows, cols) = (4096usize, 8usize);
        let mut data = splitmix_f32(1001, rows * cols, 0.5);
        for &r in &[0usize, 7, 17, 511, 1024, 2047, 4095] {
            for c in 0..cols {
                data[r * cols + c] = 0.0;
            }
        }
        for &r in &[1usize, 13, 255, 1025, 3333, 4094] {
            for c in 0..cols {
                data[r * cols + c] *= 1e-4;
            }
        }
        for &r in &[5usize, 1000] {
            for c in 0..cols {
                data[r * cols + c] *= 8.0;
            }
        }
        summary.push(run_balance(
            "bal_narrow8",
            &gpu_plain,
            false,
            rows,
            cols,
            data,
            1e-5,
        )?);
    }

    // 1b. Narrow [4096, 16] with zero rows + below-threshold rows (Autodiff device).
    {
        let (rows, cols) = (4096usize, 16usize);
        let mut data = splitmix_f32(1002, rows * cols, 0.4);
        for r in (0..rows).step_by(29) {
            for c in 0..cols {
                data[r * cols + c] = 0.0;
            }
        }
        for r in (3..rows).step_by(37) {
            for c in 0..cols {
                data[r * cols + c] *= 2e-4;
            }
        }
        summary.push(run_balance(
            "bal_narrow16_ad",
            &gpu_ad,
            true,
            rows,
            cols,
            data,
            1e-5,
        )?);
    }

    // 1c. Narrow non-power-of-2 [257, 7] with exact zero column + zero rows + below-threshold rows.
    {
        let (rows, cols) = (257usize, 7usize);
        let mut data = splitmix_f32(1003, rows * cols, 0.6);
        for r in 0..rows {
            data[r * cols + 3] = 0.0;
        }
        for &r in &[0usize, 128, 256] {
            for c in 0..cols {
                data[r * cols + c] = 0.0;
            }
        }
        for &r in &[2usize, 129, 255] {
            for c in 0..cols {
                data[r * cols + c] *= 1e-4;
            }
        }
        summary.push(run_balance(
            "bal_narrow7_zcol",
            &gpu_plain,
            false,
            rows,
            cols,
            data,
            1e-5,
        )?);
    }

    // 1d. Narrow tiny-scale [128, 16] (1e-12 magnitude) + all-zeros [64, 16].
    {
        let (rows, cols) = (128usize, 16usize);
        let data = splitmix_f32(1004, rows * cols, 1e-12);
        summary.push(run_balance(
            "bal_tiny1e12",
            &gpu_plain,
            false,
            rows,
            cols,
            data,
            1e-5,
        )?);
        summary.push(run_balance(
            "bal_zeros",
            &gpu_plain,
            false,
            64,
            16,
            vec![0.0f32; 64 * 16],
            1e-6,
        )?);
    }

    // 1e. Wide [512, 256] with zero rows + below-threshold rows + zero column (Autodiff device).
    {
        let (rows, cols) = (512usize, 256usize);
        let mut data = splitmix_f32(1005, rows * cols, 0.35);
        for &r in &[0usize, 19, 255, 511] {
            for c in 0..cols {
                data[r * cols + c] = 0.0;
            }
        }
        for &r in &[1usize, 127, 510] {
            for c in 0..cols {
                data[r * cols + c] *= 1e-4;
            }
        }
        for r in 0..rows {
            data[r * cols + 77] = 0.0;
        }
        summary.push(run_balance(
            "bal_wide256_ad",
            &gpu_ad,
            true,
            rows,
            cols,
            data,
            1e-5,
        )?);
    }

    // 1f. Wide [256, 768] with zero rows + below-threshold rows (plain device).
    {
        let (rows, cols) = (256usize, 768usize);
        let mut data = splitmix_f32(1006, rows * cols, 0.3);
        for &r in &[0usize, 63, 128, 255] {
            for c in 0..cols {
                data[r * cols + c] = 0.0;
            }
        }
        for &r in &[2usize, 64, 254] {
            for c in 0..cols {
                data[r * cols + c] *= 1e-4;
            }
        }
        summary.push(run_balance(
            "bal_wide768",
            &gpu_plain,
            false,
            rows,
            cols,
            data,
            1e-5,
        )?);
    }

    // 2. `adamw_step_cube`: wd in {0.0, 0.03} and step in {1, 50}.
    let run_adamw = |label: &str,
                     dev: &Device,
                     expect_ad: bool,
                     n: usize,
                     wd: f32,
                     step: i32,
                     seed: u64|
     -> Result<String, String> {
        let b1 = 0.9f32;
        let b2 = 0.95f32;
        let eps = 1e-8f32;
        let lr = 4e-4f32;
        let bc1 = 1.0f32 - b1.powi(step);
        let bc2 = 1.0f32 - b2.powi(step);

        let w_vec = splitmix_f32(seed, n, 1.5);
        let mut g_vec = splitmix_f32(seed + 1, n, 0.8);
        let m_vec = splitmix_f32(seed + 2, n, 0.25);
        let mut v_vec: Vec<f32> = splitmix_f32(seed + 3, n, 0.2)
            .into_iter()
            .map(|x| x.abs())
            .collect();
        // Exercise `max(v_hat, 0.0)` clamp edge case on element 0.
        g_vec[0] = 0.0;
        v_vec[0] = -1e-12;

        let (gw, gm, gv) = adamw_step_cube(
            BT::<1>::from_data(TensorData::new(w_vec.clone(), [n]), dev),
            BT::<1>::from_data(TensorData::new(g_vec.clone(), [n]), dev),
            BT::<1>::from_data(TensorData::new(m_vec.clone(), [n]), dev),
            BT::<1>::from_data(TensorData::new(v_vec.clone(), [n]), dev),
            lr,
            wd,
            b1,
            b2,
            eps,
            bc1,
            bc2,
        );
        if expect_ad && (gw.is_tracked() || gm.is_tracked() || gv.is_tracked()) {
            return Err(format!("{label}: outputs must be untracked"));
        }

        let (rw, rm, rv) = ref_adamw_step_flex(
            BT::<1>::from_data(TensorData::new(w_vec, [n]), &cpu),
            BT::<1>::from_data(TensorData::new(g_vec, [n]), &cpu),
            BT::<1>::from_data(TensorData::new(m_vec, [n]), &cpu),
            BT::<1>::from_data(TensorData::new(v_vec, [n]), &cpu),
            lr,
            wd,
            b1,
            b2,
            eps,
            bc1,
            bc2,
        );

        let dw = check_max_abs(
            &format!("{label}.w"),
            &gw.into_data().try_into_vec::<f32>().unwrap(),
            &rw.into_data().try_into_vec::<f32>().unwrap(),
            1e-6,
        )?;
        let dm = check_max_abs(
            &format!("{label}.m"),
            &gm.into_data().try_into_vec::<f32>().unwrap(),
            &rm.into_data().try_into_vec::<f32>().unwrap(),
            1e-6,
        )?;
        let dv = check_max_abs(
            &format!("{label}.v"),
            &gv.into_data().try_into_vec::<f32>().unwrap(),
            &rv.into_data().try_into_vec::<f32>().unwrap(),
            1e-6,
        )?;
        Ok(format!("{label}=({dw:.1e},{dm:.1e},{dv:.1e})"))
    };

    summary.push(run_adamw(
        "adamw_wd0_s1",
        &gpu_plain,
        false,
        8197,
        0.0,
        1,
        2001,
    )?);
    summary.push(run_adamw(
        "adamw_wd03_s1",
        &gpu_ad,
        true,
        8197,
        0.03,
        1,
        2011,
    )?);
    summary.push(run_adamw(
        "adamw_wd0_s50",
        &gpu_plain,
        false,
        8197,
        0.0,
        50,
        2021,
    )?);
    summary.push(run_adamw(
        "adamw_wd03_s50_ad",
        &gpu_ad,
        true,
        8197,
        0.03,
        50,
        2031,
    )?);

    // 3. `cautious_muon_update_cube`: mixed positive/negative/zero `w * u`.
    let run_cautious = |label: &str,
                        dev: &Device,
                        expect_ad: bool,
                        lr: f32,
                        wd: f32,
                        seed: u64|
     -> Result<String, String> {
        let n = 8197usize;
        let mut w_vec = splitmix_f32(seed, n, 1.2);
        let mut u_vec = splitmix_f32(seed + 1, n, 0.9);
        // Explicit sign/zero coverage for every branch of `w * u > 0.0`.
        let cases: [(f32, f32); 9] = [
            (1.5, 0.4),
            (-1.5, -0.4),
            (1.5, -0.4),
            (-1.5, 0.4),
            (0.0, 0.4),
            (0.0, -0.4),
            (1.5, 0.0),
            (-1.5, 0.0),
            (0.0, 0.0),
        ];
        for (i, &(wv, uv)) in cases.iter().enumerate() {
            w_vec[i] = wv;
            u_vec[i] = uv;
        }

        let g_out = cautious_muon_update_cube(
            BT::<1>::from_data(TensorData::new(w_vec.clone(), [n]), dev),
            BT::<1>::from_data(TensorData::new(u_vec.clone(), [n]), dev),
            lr,
            wd,
        );
        if expect_ad && g_out.is_tracked() {
            return Err(format!("{label}: output must be untracked"));
        }

        let c_out = ref_cautious_muon_flex(
            BT::<1>::from_data(TensorData::new(w_vec, [n]), &cpu),
            BT::<1>::from_data(TensorData::new(u_vec, [n]), &cpu),
            lr,
            wd,
        );

        let mx = check_max_abs(
            label,
            &g_out.into_data().try_into_vec::<f32>().unwrap(),
            &c_out.into_data().try_into_vec::<f32>().unwrap(),
            1e-6,
        )?;
        Ok(format!("{label}={mx:.1e}"))
    };

    summary.push(run_cautious(
        "muon_wd03",
        &gpu_plain,
        false,
        0.02,
        0.03,
        3001,
    )?);
    summary.push(run_cautious(
        "muon_wd03_ad",
        &gpu_ad,
        true,
        0.02,
        0.03,
        3011,
    )?);
    summary.push(run_cautious(
        "muon_wd0", &gpu_plain, false, 0.02, 0.0, 3021,
    )?);

    // 4. `adamw_step_scaled_cube`: grad_scale in {0.37, 1.0}, wd in {0.0, 0.03}, step in {1, 50}.
    let run_adamw_scaled = |label: &str,
                            dev: &Device,
                            expect_ad: bool,
                            n: usize,
                            grad_scale: f32,
                            wd: f32,
                            step: i32,
                            seed: u64|
     -> Result<String, String> {
        let b1 = 0.9f32;
        let b2 = 0.95f32;
        let eps = 1e-8f32;
        let lr = 4e-4f32;
        let bc1 = 1.0f32 - b1.powi(step);
        let bc2 = 1.0f32 - b2.powi(step);

        let w_vec = splitmix_f32(seed, n, 1.5);
        let mut g_vec = splitmix_f32(seed + 1, n, 0.8);
        let m_vec = splitmix_f32(seed + 2, n, 0.25);
        let mut v_vec: Vec<f32> = splitmix_f32(seed + 3, n, 0.2)
            .into_iter()
            .map(|x| x.abs())
            .collect();
        g_vec[0] = 0.0;
        v_vec[0] = -1e-12;

        let (gw, gm, gv) = adamw_step_scaled_cube(
            BT::<1>::from_data(TensorData::new(w_vec.clone(), [n]), dev),
            BT::<1>::from_data(TensorData::new(g_vec.clone(), [n]), dev),
            BT::<1>::from_data(TensorData::new(m_vec.clone(), [n]), dev),
            BT::<1>::from_data(TensorData::new(v_vec.clone(), [n]), dev),
            BT::<1>::from_data(TensorData::new(vec![grad_scale], [1]), dev),
            lr,
            wd,
            b1,
            b2,
            eps,
            bc1,
            bc2,
        );
        if expect_ad && (gw.is_tracked() || gm.is_tracked() || gv.is_tracked()) {
            return Err(format!("{label}: outputs must be untracked"));
        }

        let g_scaled_cpu =
            BT::<1>::from_data(TensorData::new(g_vec, [n]), &cpu).mul_scalar(grad_scale);
        let (rw, rm, rv) = ref_adamw_step_flex(
            BT::<1>::from_data(TensorData::new(w_vec, [n]), &cpu),
            g_scaled_cpu,
            BT::<1>::from_data(TensorData::new(m_vec, [n]), &cpu),
            BT::<1>::from_data(TensorData::new(v_vec, [n]), &cpu),
            lr,
            wd,
            b1,
            b2,
            eps,
            bc1,
            bc2,
        );

        let dw = check_max_abs(
            &format!("{label}.w"),
            &gw.into_data().try_into_vec::<f32>().unwrap(),
            &rw.into_data().try_into_vec::<f32>().unwrap(),
            1e-6,
        )?;
        let dm = check_max_abs(
            &format!("{label}.m"),
            &gm.into_data().try_into_vec::<f32>().unwrap(),
            &rm.into_data().try_into_vec::<f32>().unwrap(),
            1e-6,
        )?;
        let dv = check_max_abs(
            &format!("{label}.v"),
            &gv.into_data().try_into_vec::<f32>().unwrap(),
            &rv.into_data().try_into_vec::<f32>().unwrap(),
            1e-6,
        )?;
        Ok(format!("{label}=({dw:.1e},{dm:.1e},{dv:.1e})"))
    };

    summary.push(run_adamw_scaled(
        "adamw_sc037_wd03",
        &gpu_plain,
        false,
        8197,
        0.37,
        0.03,
        1,
        4001,
    )?);
    summary.push(run_adamw_scaled(
        "adamw_sc037_wd0_ad",
        &gpu_ad,
        true,
        8197,
        0.37,
        0.0,
        50,
        4011,
    )?);
    summary.push(run_adamw_scaled(
        "adamw_sc100_wd03_ad",
        &gpu_ad,
        true,
        8197,
        1.0,
        0.03,
        50,
        4021,
    )?);

    // 5. `cautious_muon_update_transposed_cube`: tiled 32x32 transpose + CWD on 3D banks.
    let run_cautious_t = |label: &str,
                          dev: &Device,
                          expect_ad: bool,
                          e: usize,
                          in_dim: usize,
                          out_dim: usize,
                          wd: f32,
                          seed: u64|
     -> Result<String, String> {
        let lr = 0.02f32;
        let total = e * in_dim * out_dim;
        let mut w_vec = splitmix_f32(seed, total, 1.2);
        let mut u_pt_vec = splitmix_f32(seed + 1, total, 0.9);
        // Plant all 9 sign/zero combinations of `w * u > 0.0` at transposed coordinates.
        let cases: [(f32, f32); 9] = [
            (1.5, 0.4),
            (-1.5, -0.4),
            (1.5, -0.4),
            (-1.5, 0.4),
            (0.0, 0.4),
            (0.0, -0.4),
            (1.5, 0.0),
            (-1.5, 0.0),
            (0.0, 0.0),
        ];
        for (idx, &(wv, uv)) in cases.iter().enumerate() {
            if idx < in_dim && idx < out_dim {
                w_vec[idx * out_dim + idx] = wv;
                u_pt_vec[idx * in_dim + idx] = uv;
            }
        }

        let g_out = cautious_muon_update_transposed_cube(
            BT::<3>::from_data(TensorData::new(w_vec.clone(), [e, in_dim, out_dim]), dev),
            BT::<3>::from_data(TensorData::new(u_pt_vec.clone(), [e, out_dim, in_dim]), dev),
            lr,
            wd,
        );
        if expect_ad && g_out.is_tracked() {
            return Err(format!("{label}: output must be untracked"));
        }

        let c_w = BT::<3>::from_data(TensorData::new(w_vec, [e, in_dim, out_dim]), &cpu);
        let c_u = BT::<3>::from_data(TensorData::new(u_pt_vec, [e, out_dim, in_dim]), &cpu)
            .swap_dims(1, 2);
        let c_out = ref_cautious_muon_flex(c_w.reshape([total]), c_u.reshape([total]), lr, wd);

        let mx = check_max_abs(
            label,
            &g_out.into_data().try_into_vec::<f32>().unwrap(),
            &c_out.into_data().try_into_vec::<f32>().unwrap(),
            1e-6,
        )?;
        Ok(format!("{label}({e}x{in_dim}x{out_dim})={mx:.1e}"))
    };

    summary.push(run_cautious_t(
        "muon_t_odd",
        &gpu_plain,
        false,
        3,
        41,
        73,
        0.03,
        5001,
    )?);
    summary.push(run_cautious_t(
        "muon_t_wide_ad",
        &gpu_ad,
        true,
        4,
        96,
        64,
        0.03,
        5011,
    )?);
    summary.push(run_cautious_t(
        "muon_t_tall_wd0",
        &gpu_plain,
        false,
        2,
        64,
        96,
        0.0,
        5021,
    )?);

    // 6. `nesterov_lookahead_cube` & `nesterov_lookahead_transposed_cube`.
    let ema_w = 0.05f32;
    let look_w = 1.0f32 - (1.0f32 - ema_w);
    let run_nesterov = |label: &str,
                        dev: &Device,
                        expect_ad: bool,
                        n: usize,
                        seed: u64|
     -> Result<String, String> {
        let mut m_vec = splitmix_f32(seed, n, 0.7);
        let mut g_vec = splitmix_f32(seed + 1, n, 1.1);
        m_vec[0] = 0.0;
        g_vec[0] = 1.0;
        m_vec[1] = 0.05;
        g_vec[1] = -0.5;

        let (gm, gl) = nesterov_lookahead_cube(
            BT::<1>::from_data(TensorData::new(m_vec.clone(), [n]), dev),
            BT::<1>::from_data(TensorData::new(g_vec.clone(), [n]), dev),
            ema_w,
            look_w,
        );
        if expect_ad && (gm.is_tracked() || gl.is_tracked()) {
            return Err(format!("{label}: outputs must be untracked"));
        }
        let (rm, rl) = ref_nesterov_lookahead_flex(
            BT::<1>::from_data(TensorData::new(m_vec, [n]), &cpu),
            BT::<1>::from_data(TensorData::new(g_vec, [n]), &cpu),
            ema_w,
            look_w,
        );
        let dm = check_max_abs(
            &format!("{label}.m"),
            &gm.into_data().try_into_vec::<f32>().unwrap(),
            &rm.into_data().try_into_vec::<f32>().unwrap(),
            1e-6,
        )?;
        let dl = check_max_abs(
            &format!("{label}.look"),
            &gl.into_data().try_into_vec::<f32>().unwrap(),
            &rl.into_data().try_into_vec::<f32>().unwrap(),
            1e-6,
        )?;
        Ok(format!("{label}=({dm:.1e},{dl:.1e})"))
    };

    summary.push(run_nesterov("nesterov_1d", &gpu_plain, false, 8197, 6001)?);
    summary.push(run_nesterov("nesterov_1d_ad", &gpu_ad, true, 8197, 6011)?);

    let run_nesterov_t = |label: &str,
                          dev: &Device,
                          expect_ad: bool,
                          e: usize,
                          in_dim: usize,
                          out_dim: usize,
                          seed: u64|
     -> Result<String, String> {
        let total = e * in_dim * out_dim;
        let m_vec = splitmix_f32(seed, total, 0.7);
        let g_vec = splitmix_f32(seed + 1, total, 1.1);

        let (gm, gl) = nesterov_lookahead_transposed_cube(
            BT::<3>::from_data(TensorData::new(m_vec.clone(), [e, out_dim, in_dim]), dev),
            BT::<3>::from_data(TensorData::new(g_vec.clone(), [e, in_dim, out_dim]), dev),
            ema_w,
            look_w,
        );
        if expect_ad && (gm.is_tracked() || gl.is_tracked()) {
            return Err(format!("{label}: outputs must be untracked"));
        }
        let c_m = BT::<3>::from_data(TensorData::new(m_vec, [e, out_dim, in_dim]), &cpu);
        let c_g =
            BT::<3>::from_data(TensorData::new(g_vec, [e, in_dim, out_dim]), &cpu).swap_dims(1, 2);
        let (rm, rl) = ref_nesterov_lookahead_flex(c_m, c_g, ema_w, look_w);
        let dm = check_max_abs(
            &format!("{label}.m"),
            &gm.into_data().try_into_vec::<f32>().unwrap(),
            &rm.into_data().try_into_vec::<f32>().unwrap(),
            1e-6,
        )?;
        let dl = check_max_abs(
            &format!("{label}.look"),
            &gl.into_data().try_into_vec::<f32>().unwrap(),
            &rl.into_data().try_into_vec::<f32>().unwrap(),
            1e-6,
        )?;
        Ok(format!(
            "{label}({e}x{out_dim}x{in_dim})=({dm:.1e},{dl:.1e})"
        ))
    };

    summary.push(run_nesterov_t(
        "nesterov_t_odd",
        &gpu_plain,
        false,
        3,
        41,
        73,
        6101,
    )?);
    summary.push(run_nesterov_t(
        "nesterov_t_ad",
        &gpu_ad,
        true,
        4,
        64,
        96,
        6111,
    )?);

    // 7. `unscale_and_sq_norm_cube`: small, multi-block, odd sizes, and NaN/Inf/MAX propagation.
    let run_unscale = |label: &str,
                       dev: &Device,
                       expect_ad: bool,
                       n: usize,
                       inv_scale: f32,
                       seed: u64|
     -> Result<String, String> {
        let g_vec = splitmix_f32(seed, n, 3.5);
        let (g_ug, g_sq) = unscale_and_sq_norm_cube(
            BT::<1>::from_data(TensorData::new(g_vec.clone(), [n]), dev),
            inv_scale,
        );
        if expect_ad && (g_ug.is_tracked() || g_sq.is_tracked()) {
            return Err(format!("{label}: outputs must be untracked"));
        }
        let c_ug = BT::<1>::from_data(TensorData::new(g_vec, [n]), &cpu).mul_scalar(inv_scale);
        let c_sq = c_ug.clone().powf_scalar(2.0).sum();
        let dug = check_max_abs(
            &format!("{label}.ug"),
            &g_ug.into_data().try_into_vec::<f32>().unwrap(),
            &c_ug.into_data().try_into_vec::<f32>().unwrap(),
            1e-6,
        )?;
        let dsq = check_max_abs(
            &format!("{label}.sq"),
            &g_sq.into_data().try_into_vec::<f32>().unwrap(),
            &c_sq.into_data().try_into_vec::<f32>().unwrap(),
            1e-5,
        )?;
        Ok(format!("{label}({n})=({dug:.1e},{dsq:.1e})"))
    };

    summary.push(run_unscale(
        "unscale_1",
        &gpu_plain,
        false,
        1,
        1.0 / 64.0,
        7001,
    )?);
    summary.push(run_unscale(
        "unscale_small_odd",
        &gpu_plain,
        false,
        17,
        1.0 / 32.0,
        7002,
    )?);
    summary.push(run_unscale(
        "unscale_block_edge",
        &gpu_ad,
        true,
        UNSCALE_ELEMS_PER_BLOCK,
        1.0 / 128.0,
        7003,
    )?);
    summary.push(run_unscale(
        "unscale_multiblock_odd",
        &gpu_ad,
        true,
        200_003,
        1.0 / 256.0,
        7004,
    )?);

    // Non-finite propagation checks on both single-block and multi-block reductions.
    for (tag, n, pos, bad) in [
        ("nan_small", 17usize, 13usize, f32::NAN),
        ("inf_small", 17, 7, f32::INFINITY),
        ("nan_multi", 50_003, 37_129, f32::NAN),
        ("pinf_multi", 50_003, 49_999, f32::INFINITY),
        ("ninf_multi", 50_003, 2_049, f32::NEG_INFINITY),
        ("max_overflow_multi", 50_003, 19_001, f32::MAX),
    ] {
        let mut g_vec = splitmix_f32(7100, n, 0.5);
        g_vec[pos] = bad;
        let (_ug, sq) = unscale_and_sq_norm_cube(
            BT::<1>::from_data(TensorData::new(g_vec, [n]), &gpu_plain),
            1.0 / 16.0,
        );
        let v = sq.into_scalar::<f32>();
        if v.is_finite() {
            return Err(format!(
                "unscale_{tag}: expected non-finite sq_norm, got {v}"
            ));
        }
    }
    summary.push("unscale_nonfinite=ok".into());

    Ok(format!("PASS optim_cube_parity: {}", summary.join(" | ")))
}
