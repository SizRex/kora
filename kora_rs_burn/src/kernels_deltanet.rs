//! Fused Chunked Parallel WY Grouped Gated DeltaNet (Forward + Exact Analytic Backward with
//! Exact Document-Causal Multi-BOS Resets) in native BSHD (`[B, T, H, 64]`) layout for
//! CubeCL 0.11.4 + Burn 0.22.1.
//!
//! Implements Paper 05 Section 3 (Kora-Hybrid Grouped Gated DeltaNet) for AMD Radeon RX 7900 XTX
//! (gfx1100, Vulkan SPIR-V, Wave32/Wave64, 32 KiB max LDS per workgroup) while remaining portable
//! across CubeCL GPU backends and falling back cleanly to the exact Burn sequential recurrence on
//! Flex CPU or non-64 head dimensions.
//!
//! Mathematical contract per batch row `b`, KV group `g`, head dimension `D = 64` (`H % G == 0`):
//! - State `S` has shape `[64, 64]` (`S[dv, dk]`), initialized to `0`.
//! - For `t = 0..T`:
//!   - `is_reset = (t == 0) || (doc_id[b * T + t] != doc_id[b * T + t - 1])`
//!   - `S_prev = if is_reset { 0 } else { alpha[b, t, g] * S_{t-1} }`
//!     (exact zero state and exact zero gradient to both `S_{t-1}` and `alpha[b, t, g]` on reset)
//!   - `pred_v = S_prev @ k[b, t, g]`
//!   - `u_t = beta[b, t, g] * (v[b, t, g] - pred_v)`
//!   - `S_t = S_prev + outer(u_t, k[b, t, g])`
//!   - For each query head `h` in `g * (H / G)..(g + 1) * (H / G)`:
//!     `out[b, t, h] = S_t @ q[b, t, h]`
//!
//! Chunked Parallel WY GPU Pipeline (`CHUNK = 32`, `HD = 64`, all state/decay/WY math in FP32):
//! - **Forward (3 kernels, 0 atomics, 0 host syncs, peak LDS 14.50 KiB, max 7 bindings):**
//!   1. `deltanet_fwd_wy_prep_kernel` (`B * G * n_chunks`, 14.50 KiB LDS, 7 bindings):
//!      Computes division-free intra-chunk decays `D`, strictly lower-triangular `L`, and solves
//!      `(I + L) W = diag(beta * d_in) K` and `(I + L) U0 = diag(beta) V` in parallel per chunk.
//!   2. `deltanet_fwd_state_scan_kernel` (`B * G * 8`, 10.38 KiB LDS, 7 bindings):
//!      Parallelizes the inter-chunk state scan across 8 independent `dv` tiles (`DV_TILE = 8`),
//!      holding state rows in 2 FP32 registers/thread, saving `S_in [B, G, n_chunks, 64, 64]`
//!      and final innovation `U [B, G, n_chunks, 32, 64]`.
//!   3. `deltanet_fwd_out_kernel` (`B * H * n_chunks`, 14.38 KiB LDS, 7 bindings):
//!      Computes `O = diag(d_in) * (Q @ S_in^T) + (D * (Q @ K^T)) @ U` directly into BSHD `out`.
//! - **Exact Analytic Backward (9 kernels, 0 atomics, 0 host syncs, peak LDS 15.38 KiB, max 10 bindings):**
//!   1. `deltanet_bwd_dq_kernel` (`B * H * n_chunks`, 15.38 KiB LDS, 9 bindings): final `dq` + `ddin_h`.
//!   2. `deltanet_bwd_readout_grp_kernel` (`B * G * n_chunks`, 14.38 KiB LDS, 9 bindings):
//!      `du_read`, `dk` readout term, and `dd_read` using packed lower/upper triangular `s_pack[32 * 33]`.
//!   3. `deltanet_bwd_ds_read_kernel` (`B * G * n_chunks * 2`, 12.38 KiB LDS, 5 bindings): `ds_read`.
//!   4. `deltanet_bwd_wy_prep_kernel` (`B * G * n_chunks`, 14.50 KiB LDS, 7 bindings):
//!      Solves `(I + L^T) Z0 = du_read` and `(I + L^T) Y = diag(D_{end,.}) K`.
//!   5. `deltanet_bwd_state_scan_kernel` (`B * G * 8`, 10.51 KiB LDS, 9 bindings):
//!      Reverse state adjoint scan saving `dS_out` and `Z = Z0 + Y @ dS_out^T` with exact reset barriers.
//!   6. `deltanet_bwd_dsout_terms_kernel` (`B * G * n_chunks`, 11.38 KiB LDS, 8 bindings):
//!      Exit-state `dk`, `dD_{end,.}`, and `<dS_out, S_in>` contributions.
//!   7. `deltanet_bwd_sin_z_kernel` (`B * G * n_chunks`, 11.50 KiB LDS, 9 bindings):
//!      Incoming-state `S_in^T @ Z` contributions to `dk`, `d_beta`, and `d_din`.
//!   8. `deltanet_bwd_l_terms_kernel` (`B * G * n_chunks`, 14.50 KiB LDS, 9 bindings):
//!      Triangular-matrix `L` adjoint contributions to `dk`, `d_beta`, and `dD`.
//!   9. `deltanet_bwd_alpha_dv_kernel` (`B * G * n_chunks`, 9.63 KiB LDS, 10 bindings):
//!      Final `dv = beta * Z`, `d_beta += dot(Z, V)`, and exact division-free `d_alpha`.

#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]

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
use burn::cubecl::features::Plane;
use burn::cubecl::prelude::*;
use burn::tensor::{DType, Device, FloatDType, Int, Shape, Tensor as BT, TensorData};

use crate::config::AmpPrecision;

const HD: usize = 64;
const CHUNK: usize = 32;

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
fn supports_plane_reduce32(client: &Client) -> bool {
    let hw = &client.properties().hardware;
    hw.plane_size_min >= 32
        && (hw.plane_size_max == 32 || hw.plane_size_max == 64)
        && client.features().plane.contains(Plane::Ops)
}

#[inline]
fn supports_deltanet_cube(device: &Device) -> bool {
    let dev = device.clone().without_autodiff();
    match dev.as_dispatch() {
        DispatchDevice::Cube(cube_dev) => {
            let client = cube_dev.client();
            let hw = &client.properties().hardware;
            hw.max_bindings >= 10
                && hw.max_shared_memory_size >= 16_384
                && hw.max_units_per_cube >= 256
                && hw.max_cube_dim.0 >= 32
                && hw.max_cube_dim.1 >= 8
                && hw.max_cube_count.0 >= 65_535
        }
        _ => false,
    }
}

// ============================================================================
// Device Helpers: Wave32/64 Reduction & Chunk Segment/Decay Builders
// ============================================================================

/// Sum a scalar `f32` across the 32 lanes (`tx = 0..32`) of row `ty`.
/// Uses `plane_sum` on Wave32, a zero-LDS 5-step XOR butterfly within each 32-lane half on
/// Wave64, or a portable LDS tree reduction when plane ops are unavailable.
/// Must be called uniformly by all threads in the workgroup.
#[cube]
fn reduce_wave32(
    val: f32,
    s_red: &mut [f32],
    ty: usize,
    tx: usize,
    #[comptime] use_plane_ops: bool,
) -> f32 {
    if comptime![use_plane_ops] {
        if PLANE_DIM == 32u32 {
            plane_sum(val)
        } else {
            let s1 = val + plane_shuffle_xor(val, 16u32);
            let s2 = s1 + plane_shuffle_xor(s1, 8u32);
            let s3 = s2 + plane_shuffle_xor(s2, 4u32);
            let s4 = s3 + plane_shuffle_xor(s3, 2u32);
            s4 + plane_shuffle_xor(s4, 1u32)
        }
    } else {
        let base = ty * 32usize;
        let slot = base + tx;
        s_red[slot] = val;
        sync_cube();
        if tx < 16usize {
            let v = s_red[slot] + s_red[slot + 16usize];
            s_red[slot] = v;
        }
        sync_cube();
        if tx < 8usize {
            let v = s_red[slot] + s_red[slot + 8usize];
            s_red[slot] = v;
        }
        sync_cube();
        if tx < 4usize {
            let v = s_red[slot] + s_red[slot + 4usize];
            s_red[slot] = v;
        }
        sync_cube();
        if tx < 2usize {
            let v = s_red[slot] + s_red[slot + 2usize];
            s_red[slot] = v;
        }
        sync_cube();
        if tx == 0usize {
            let v = s_red[base] + s_red[base + 1usize];
            s_red[base] = v;
        }
        sync_cube();
        let res = s_red[base];
        sync_cube();
        res
    }
}

/// Populate `s_alpha[32]`, `s_seg[32]`, and `s_din[32]` on lane `(0, 0)` for chunk `[t0..t0+len)`.
/// `s_seg[i] == 0` iff no reset occurs at any `0 <= r <= i` (connected to incoming chunk state).
/// Out-of-bounds slots `i >= len` receive `s_seg[i] = -1`, `s_alpha[i] = 0`, `s_din[i] = 0`.
#[cube]
fn load_chunk_alpha_seg_din(
    alpha: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    s_alpha: &mut [f32],
    s_seg: &mut [i32],
    s_din: &mut [f32],
    doc_base: usize,
    alpha_base: usize,
    g_len: usize,
    g_idx: usize,
    t0: usize,
    len: usize,
) {
    let mut prev_doc = doc_id[doc_base];
    if t0 > 0usize {
        prev_doc = doc_id[doc_base + t0 - 1usize];
    }
    let mut cur_seg = 0i32;
    let mut cur_din = 1.0f32;
    for i in 0..32usize {
        if i < len {
            let pos = t0 + i;
            let a_i = alpha[alpha_base + pos * g_len + g_idx];
            let cur_doc = doc_id[doc_base + pos];
            let is_rst = pos == 0usize || cur_doc != prev_doc;
            if is_rst {
                cur_seg += 1i32;
                cur_din = 0.0f32;
            } else if cur_seg == 0i32 {
                cur_din *= a_i;
            }
            s_alpha[i] = a_i;
            s_seg[i] = cur_seg;
            s_din[i] = cur_din;
            prev_doc = cur_doc;
        } else {
            s_alpha[i] = 0.0f32;
            s_seg[i] = -1i32;
            s_din[i] = 0.0f32;
        }
    }
}

/// Populate `s_d[32 * 32]` with division-free intra-chunk decays `D[i, j] = prod_{a=j+1..=i} alpha[a]`
/// for `same_seg(i, j)` and `0 <= j < i < len` (plus diagonal `1.0` when `include_diag` is true).
/// Executed in parallel by 32 threads (`ty == 0`, `tx = 0..32`).
#[cube]
fn fill_chunk_d_lower(
    s_alpha: &[f32],
    s_seg: &[i32],
    s_d: &mut [f32],
    len: usize,
    ty: usize,
    tx: usize,
    #[comptime] include_diag: bool,
) {
    if ty == 0usize {
        let i = tx;
        let row_off = i * 32usize;
        if i < len {
            let seg_i = s_seg[i];
            if comptime![include_diag] {
                s_d[row_off + i] = 1.0f32;
            } else {
                s_d[row_off + i] = 0.0f32;
            }
            let mut p = 1.0f32;
            let mut active = true;
            for step in 0..i {
                let j = i - 1usize - step;
                if active && s_seg[j] == seg_i {
                    p *= s_alpha[j + 1usize];
                    s_d[row_off + j] = p;
                } else {
                    active = false;
                    s_d[row_off + j] = 0.0f32;
                }
            }
            for j in (i + 1usize)..32usize {
                s_d[row_off + j] = 0.0f32;
            }
        } else {
            for j in 0..32usize {
                s_d[row_off + j] = 0.0f32;
            }
        }
    }
}

/// Populate `s_dend[32]` with `D[len - 1, j]` for `0 <= j < len` on lane `(0, 0)`.
#[cube]
fn fill_chunk_dend(s_alpha: &[f32], s_seg: &[i32], s_dend: &mut [f32], len: usize) {
    let last = len - 1usize;
    let seg_last = s_seg[last];
    s_dend[last] = 1.0f32;
    let mut p = 1.0f32;
    let mut active = true;
    for step in 0..last {
        let j = last - 1usize - step;
        if active && s_seg[j] == seg_last {
            p *= s_alpha[j + 1usize];
            s_dend[j] = p;
        } else {
            active = false;
            s_dend[j] = 0.0f32;
        }
    }
    for j in len..32usize {
        s_dend[j] = 0.0f32;
    }
}

// ============================================================================
// Forward Kernel F1: Chunk-Parallel WY Factor Preparation (`W` and `U0`)
// ============================================================================

/// Solves `(I + L) W = diag(beta * d_in) K` and `(I + L) U0 = diag(beta) V` independently per
/// `(b, g, c)` chunk (`CubeDim::new_2d(32, 8)`, 14.50 KiB LDS, 7 bindings, 0 atomics).
#[cube(launch_unchecked)]
fn deltanet_fwd_wy_prep_kernel(
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    alpha: &Tensor<f32>,
    beta: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    w_out: &mut Tensor<f32>,
    u0_out: &mut Tensor<f32>,
    b_len: usize,
    t_len: usize,
    g_len: usize,
    n_chunks: usize,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let total_jobs = b_len * g_len * n_chunks;
    if job >= total_jobs {
        terminate!();
    }

    let c = job % n_chunks;
    let bg = job / n_chunks;
    let b_idx = bg / g_len;
    let g_idx = bg % g_len;
    let t0 = c * 32usize;
    let rem = t_len - t0;
    let len = if rem < 32usize { rem } else { 32usize };

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;

    let mut s_buf = Shared::<[f32]>::new_slice(2048usize);
    let mut s_l = Shared::<[f32]>::new_slice(1024usize);
    let mut s_kt = Shared::<[f32]>::new_slice(512usize);
    let mut s_alpha = Shared::<[f32]>::new_slice(32usize);
    let mut s_beta = Shared::<[f32]>::new_slice(32usize);
    let mut s_din = Shared::<[f32]>::new_slice(32usize);
    let mut s_seg = Shared::<[i32]>::new_slice(32usize);

    let doc_base = b_idx * t_len;
    let gate_base = b_idx * t_len * g_len;
    let kv_base = (b_idx * t_len * g_len + g_idx) * 64usize;
    let kv_stride = g_len * 64usize;

    if tid == 0usize {
        load_chunk_alpha_seg_din(
            alpha,
            doc_id,
            s_alpha.as_mut_slice(),
            s_seg.as_mut_slice(),
            s_din.as_mut_slice(),
            doc_base,
            gate_base,
            g_len,
            g_idx,
            t0,
            len,
        );
        for i in 0..32usize {
            if i < len {
                s_beta[i] = beta[gate_base + (t0 + i) * g_len + g_idx];
            } else {
                s_beta[i] = 0.0f32;
            }
        }
    }

    // Load K[0..len, 0..64] into s_buf (256 threads x 8 floats = 2048).
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        let row = idx / 64usize;
        let col = idx % 64usize;
        s_buf[idx] = if row < len {
            k[kv_base + (t0 + row) * kv_stride + col]
        } else {
            0.0f32
        };
    }
    sync_cube();

    // Precompute strictly lower-triangular D[i, j] into s_l.
    fill_chunk_d_lower(
        s_alpha.as_slice(),
        s_seg.as_slice(),
        s_l.as_mut_slice(),
        len,
        ty,
        tx,
        false,
    );
    sync_cube();

    // Compute strict lower dot(K[i], K[j]) via 4 passes of 16-wide XOR-swizzled s_kt.
    let mut dots = Array::<f32>::new(4usize);
    #[unroll]
    for i_blk in 0usize..4usize {
        dots[i_blk] = 0.0f32;
    }

    let r0 = tid / 16usize;
    let c0 = tid % 16usize;
    let r1 = r0 + 16usize;
    let sw0 = c0 * 32usize + (r0 ^ c0);
    let sw1 = c0 * 32usize + (r1 ^ c0);

    #[unroll]
    for dk_blk in 0usize..4usize {
        let dk_base = dk_blk * 16usize;
        s_kt[sw0] = s_buf[r0 * 64usize + dk_base + c0];
        s_kt[sw1] = s_buf[r1 * 64usize + dk_base + c0];
        sync_cube();

        #[unroll]
        for i_blk in 0usize..4usize {
            let i = i_blk * 8usize + ty;
            if i < len && tx < i && s_seg[i] == s_seg[tx] {
                let mut acc = dots[i_blk];
                let row_off = i * 64usize + dk_base;
                #[unroll]
                for cc in 0usize..16usize {
                    acc += s_buf[row_off + cc] * s_kt[cc * 32usize + (tx ^ cc)];
                }
                dots[i_blk] = acc;
            }
        }
        sync_cube();
    }

    // Finalize strictly lower-triangular L[i, j] = beta[i] * D[i, j] * dot(K[i], K[j]).
    #[unroll]
    for i_blk in 0usize..4usize {
        let i = i_blk * 8usize + ty;
        let slot = i * 32usize + tx;
        if i < len && tx < i && s_seg[i] == s_seg[tx] {
            let d_ij = s_l[slot];
            s_l[slot] = s_beta[i] * d_ij * dots[i_blk];
        } else {
            s_l[slot] = 0.0f32;
        }
    }
    sync_cube();

    // Scale s_buf (K) -> R_K = diag(beta * d_in) K, then solve (I + L) W = R_K in place.
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        let row = idx / 64usize;
        let v_scaled = s_buf[idx] * s_beta[row] * s_din[row];
        s_buf[idx] = v_scaled;
    }
    sync_cube();

    if s_seg[0usize] == 0i32 {
        if ty < 2usize {
            let d = ty * 32usize + tx;
            for i in 1..len {
                let mut acc = s_buf[i * 64usize + d];
                let l_row = i * 32usize;
                for j in 0..i {
                    acc -= s_l[l_row + j] * s_buf[j * 64usize + d];
                }
                s_buf[i * 64usize + d] = acc;
            }
        }
        sync_cube();
    }

    let chunk_out_base = job * 2048usize;
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        w_out[chunk_out_base + idx] = s_buf[idx];
    }
    sync_cube();

    // Load R_V = diag(beta) V into s_buf, then solve (I + L) U0 = R_V in place.
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        let row = idx / 64usize;
        let col = idx % 64usize;
        s_buf[idx] = if row < len {
            s_beta[row] * v[kv_base + (t0 + row) * kv_stride + col]
        } else {
            0.0f32
        };
    }
    sync_cube();

    if ty < 2usize {
        let d = ty * 32usize + tx;
        for i in 1..len {
            let mut acc = s_buf[i * 64usize + d];
            let l_row = i * 32usize;
            for j in 0..i {
                acc -= s_l[l_row + j] * s_buf[j * 64usize + d];
            }
            s_buf[i * 64usize + d] = acc;
        }
    }
    sync_cube();

    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        u0_out[chunk_out_base + idx] = s_buf[idx];
    }
}

// ============================================================================
// Forward Kernel F2: Parallelized-Over-`dv` Inter-Chunk State Scan
// ============================================================================

/// Scans recurrent state `S[dv, dk]` across chunks `c = 0..n_chunks` with 8 independent
/// `DV_TILE = 8` workgroups per `(b, g)` (`CubeDim::new_2d(32, 8)`, 10.38 KiB LDS, 7 bindings).
/// Saves incoming chunk states `s_in_out` and final innovations `u_out = U0 - W @ S_in^T`.
#[cube(launch_unchecked)]
fn deltanet_fwd_state_scan_kernel(
    k: &Tensor<f32>,
    alpha: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    w_in: &Tensor<f32>,
    u0_in: &Tensor<f32>,
    s_in_out: &mut Tensor<f32>,
    u_out: &mut Tensor<f32>,
    b_len: usize,
    t_len: usize,
    g_len: usize,
    n_chunks: usize,
    #[comptime] use_plane_ops: bool,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let total_jobs = b_len * g_len * 8usize;
    if job >= total_jobs {
        terminate!();
    }

    let dv_tile = job % 8usize;
    let bg = job / 8usize;
    let b_idx = bg / g_len;
    let g_idx = bg % g_len;
    let dv_base = dv_tile * 8usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;
    let dv = dv_base + ty;

    let mut s_wk = Shared::<[f32]>::new_slice(2048usize);
    let mut s_u = Shared::<[f32]>::new_slice(256usize);
    let mut s_red = Shared::<[f32]>::new_slice(256usize);
    let mut s_dend = Shared::<[f32]>::new_slice(32usize);
    let mut s_alpha = Shared::<[f32]>::new_slice(32usize);
    let mut s_din = Shared::<[f32]>::new_slice(32usize);
    let mut s_seg = Shared::<[i32]>::new_slice(32usize);

    let doc_base = b_idx * t_len;
    let gate_base = b_idx * t_len * g_len;
    let kv_base = (b_idx * t_len * g_len + g_idx) * 64usize;
    let kv_stride = g_len * 64usize;

    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;

    for c in 0..n_chunks {
        let t0 = c * 32usize;
        let rem = t_len - t0;
        let len = if rem < 32usize { rem } else { 32usize };
        let bgc = bg * n_chunks + c;

        // 1. Save incoming chunk state S_in[b, g, c, dv, 0..64].
        let s_row_off = bgc * 4096usize + dv * 64usize;
        s_in_out[s_row_off + tx] = s0;
        s_in_out[s_row_off + tx + 32usize] = s1;

        // 2. Load W[bgc, 0..32, 0..64] into s_wk and build segment/decay metadata.
        let chunk_off = bgc * 2048usize;
        #[unroll]
        for pass in 0usize..8usize {
            let idx = pass * 256usize + tid;
            s_wk[idx] = w_in[chunk_off + idx];
        }
        if tid == 0usize {
            load_chunk_alpha_seg_din(
                alpha,
                doc_id,
                s_alpha.as_mut_slice(),
                s_seg.as_mut_slice(),
                s_din.as_mut_slice(),
                doc_base,
                gate_base,
                g_len,
                g_idx,
                t0,
                len,
            );
            fill_chunk_dend(
                s_alpha.as_slice(),
                s_seg.as_slice(),
                s_dend.as_mut_slice(),
                len,
            );
        }
        sync_cube();

        // 3. Compute U[c, i, dv] = U0[c, i, dv] - dot(W[c, i, :], S_in[dv, :]).
        let in_init_start = s_seg[0usize] == 0i32;
        if in_init_start {
            for i in 0..len {
                let part = if s_seg[i] == 0i32 {
                    s_wk[i * 64usize + tx] * s0 + s_wk[i * 64usize + tx + 32usize] * s1
                } else {
                    0.0f32
                };
                let pred = reduce_wave32(part, s_red.as_mut_slice(), ty, tx, use_plane_ops);
                if tx == 0usize {
                    let u_val = u0_in[chunk_off + i * 64usize + dv] - pred;
                    s_u[ty * 32usize + i] = u_val;
                }
            }
        } else if tx == 0usize {
            for i in 0..len {
                s_u[ty * 32usize + i] = u0_in[chunk_off + i * 64usize + dv];
            }
        }
        sync_cube();

        // 4. Write U[bgc, 0..32, dv_base..dv_base+8] coalesced (256 = 32 * 8).
        let row_i = tid / 8usize;
        let col_dv = tid % 8usize;
        u_out[chunk_off + row_i * 64usize + dv_base + col_dv] = if row_i < len {
            s_u[col_dv * 32usize + row_i]
        } else {
            0.0f32
        };

        // 5. Load K[b, t0..t0+len, g, 0..64] into s_wk and update (s0, s1) -> S_out.
        #[unroll]
        for pass in 0usize..8usize {
            let idx = pass * 256usize + tid;
            let row = idx / 64usize;
            let col = idx % 64usize;
            s_wk[idx] = if row < len {
                k[kv_base + (t0 + row) * kv_stride + col]
            } else {
                0.0f32
            };
        }
        sync_cube();

        let last = len - 1usize;
        if s_seg[last] != 0i32 {
            s0 = 0.0f32;
            s1 = 0.0f32;
        } else {
            let d_end_in = s_din[last];
            s0 *= d_end_in;
            s1 *= d_end_in;
        }
        let seg_last = s_seg[last];
        for j in 0..len {
            if s_seg[j] == seg_last {
                let w = s_dend[j] * s_u[ty * 32usize + j];
                s0 += w * s_wk[j * 64usize + tx];
                s1 += w * s_wk[j * 64usize + tx + 32usize];
            }
        }
        sync_cube();
    }
}

// ============================================================================
// Forward Kernel F3: Chunk-Parallel BSHD Output Readout
// ============================================================================

/// Computes `out[b, t0+i, h, dv] = d_in[i] * (S_in @ q[h, i]) + sum_{j<=i} D[i,j] (k[j].q[h,i]) U[j]`
/// in parallel across all `(b, h, c)` (`CubeDim::new_2d(32, 8)`, 14.38 KiB LDS, 7 bindings).
#[cube(launch_unchecked)]
fn deltanet_fwd_out_kernel(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    alpha: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    s_in: &Tensor<f32>,
    u_in: &Tensor<f32>,
    out: &mut Tensor<f32>,
    b_len: usize,
    t_len: usize,
    h_len: usize,
    g_len: usize,
    groups: usize,
    n_chunks: usize,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let total_jobs = b_len * h_len * n_chunks;
    if job >= total_jobs {
        terminate!();
    }

    let c = job % n_chunks;
    let bh = job / n_chunks;
    let b_idx = bh / h_len;
    let h_idx = bh % h_len;
    let g_idx = h_idx / groups;
    let bgc = (b_idx * g_len + g_idx) * n_chunks + c;

    let t0 = c * 32usize;
    let rem = t_len - t0;
    let len = if rem < 32usize { rem } else { 32usize };

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;

    let mut s_buf = Shared::<[f32]>::new_slice(2048usize);
    let mut s_a = Shared::<[f32]>::new_slice(1024usize);
    let mut s_tile = Shared::<[f32]>::new_slice(512usize);
    let mut s_alpha = Shared::<[f32]>::new_slice(32usize);
    let mut s_din = Shared::<[f32]>::new_slice(32usize);
    let mut s_seg = Shared::<[i32]>::new_slice(32usize);

    let doc_base = b_idx * t_len;
    let gate_base = b_idx * t_len * g_len;
    let q_base = (b_idx * t_len * h_len + h_idx) * 64usize;
    let q_stride = h_len * 64usize;
    let kv_base = (b_idx * t_len * g_len + g_idx) * 64usize;
    let kv_stride = g_len * 64usize;

    if tid == 0usize {
        load_chunk_alpha_seg_din(
            alpha,
            doc_id,
            s_alpha.as_mut_slice(),
            s_seg.as_mut_slice(),
            s_din.as_mut_slice(),
            doc_base,
            gate_base,
            g_len,
            g_idx,
            t0,
            len,
        );
    }

    // Load Q[b, t0..t0+len, h, 0..64] into s_buf.
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        let row = idx / 64usize;
        let col = idx % 64usize;
        s_buf[idx] = if row < len {
            q[q_base + (t0 + row) * q_stride + col]
        } else {
            0.0f32
        };
    }
    sync_cube();

    // Precompute D[i, j] (including diagonal 1.0) into s_a.
    fill_chunk_d_lower(
        s_alpha.as_slice(),
        s_seg.as_slice(),
        s_a.as_mut_slice(),
        len,
        ty,
        tx,
        true,
    );
    sync_cube();

    // Compute Q @ K^T via 4 passes of 16-wide XOR-swizzled K^T in s_tile.
    let mut dots = Array::<f32>::new(4usize);
    #[unroll]
    for i_blk in 0usize..4usize {
        dots[i_blk] = 0.0f32;
    }

    let r0 = tid / 16usize;
    let c0 = tid % 16usize;
    let r1 = r0 + 16usize;
    let sw0 = c0 * 32usize + (r0 ^ c0);
    let sw1 = c0 * 32usize + (r1 ^ c0);

    #[unroll]
    for dk_blk in 0usize..4usize {
        let dk_base = dk_blk * 16usize;
        s_tile[sw0] = if r0 < len {
            k[kv_base + (t0 + r0) * kv_stride + dk_base + c0]
        } else {
            0.0f32
        };
        s_tile[sw1] = if r1 < len {
            k[kv_base + (t0 + r1) * kv_stride + dk_base + c0]
        } else {
            0.0f32
        };
        sync_cube();

        #[unroll]
        for i_blk in 0usize..4usize {
            let i = i_blk * 8usize + ty;
            if i < len && tx <= i && s_seg[i] == s_seg[tx] {
                let mut acc = dots[i_blk];
                let row_off = i * 64usize + dk_base;
                #[unroll]
                for cc in 0usize..16usize {
                    acc += s_buf[row_off + cc] * s_tile[cc * 32usize + (tx ^ cc)];
                }
                dots[i_blk] = acc;
            }
        }
        sync_cube();
    }

    // Write A[i, j] = D[i, j] * dot(Q[i], K[j]) into s_a.
    #[unroll]
    for i_blk in 0usize..4usize {
        let i = i_blk * 8usize + ty;
        let slot = i * 32usize + tx;
        if i < len && tx <= i && s_seg[i] == s_seg[tx] {
            let d_ij = s_a[slot];
            s_a[slot] = d_ij * dots[i_blk];
        } else {
            s_a[slot] = 0.0f32;
        }
    }

    // Accumulate inter-chunk contribution d_in[i] * (Q[i] @ S_in^T) in register accumulators.
    let mut acc_lo = Array::<f32>::new(4usize);
    let mut acc_hi = Array::<f32>::new(4usize);
    #[unroll]
    for i_blk in 0usize..4usize {
        acc_lo[i_blk] = 0.0f32;
        acc_hi[i_blk] = 0.0f32;
    }

    if s_seg[0usize] == 0i32 {
        let s_in_base = bgc * 4096usize;
        #[unroll]
        for dv_half in 0usize..2usize {
            let dv_base = dv_half * 32usize;
            #[unroll]
            for dk_blk in 0usize..4usize {
                let dk_base = dk_blk * 16usize;
                s_tile[sw0] = s_in[s_in_base + (dv_base + r0) * 64usize + dk_base + c0];
                s_tile[sw1] = s_in[s_in_base + (dv_base + r1) * 64usize + dk_base + c0];
                sync_cube();

                #[unroll]
                for i_blk in 0usize..4usize {
                    let i = i_blk * 8usize + ty;
                    if i < len && s_seg[i] == 0i32 {
                        let mut sum = 0.0f32;
                        let row_off = i * 64usize + dk_base;
                        #[unroll]
                        for cc in 0usize..16usize {
                            sum += s_buf[row_off + cc] * s_tile[cc * 32usize + (tx ^ cc)];
                        }
                        if comptime![dv_half == 0usize] {
                            acc_lo[i_blk] += sum;
                        } else {
                            acc_hi[i_blk] += sum;
                        }
                    }
                }
                sync_cube();
            }
        }
        #[unroll]
        for i_blk in 0usize..4usize {
            let i = i_blk * 8usize + ty;
            let di = if i < len && s_seg[i] == 0i32 {
                s_din[i]
            } else {
                0.0f32
            };
            let v0 = acc_lo[i_blk] * di;
            let v1 = acc_hi[i_blk] * di;
            acc_lo[i_blk] = v0;
            acc_hi[i_blk] = v1;
        }
    }
    sync_cube();

    // Load U[bgc, 0..32, 0..64] into s_buf and accumulate intra-chunk A @ U.
    let u_base = bgc * 2048usize;
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        s_buf[idx] = u_in[u_base + idx];
    }
    sync_cube();

    #[unroll]
    for i_blk in 0usize..4usize {
        let i = i_blk * 8usize + ty;
        if i < len {
            let mut o0 = acc_lo[i_blk];
            let mut o1 = acc_hi[i_blk];
            let a_row = i * 32usize;
            for j in 0..(i + 1usize) {
                let a_ij = s_a[a_row + j];
                o0 += a_ij * s_buf[j * 64usize + tx];
                o1 += a_ij * s_buf[j * 64usize + tx + 32usize];
            }
            let out_off = q_base + (t0 + i) * q_stride;
            out[out_off + tx] = o0;
            out[out_off + tx + 32usize] = o1;
        }
    }
}

// ============================================================================
// Backward Kernel B1: Per-Head `dq` and Inter-Chunk `ddin_h`
// ============================================================================

/// Computes final `dq[b, t, h, 64]` and per-head incoming-decay adjoint
/// `ddin_h[b, h, c, i] = dot(S_in^T @ dO[h, i], Q[h, i])` (`CubeDim::new_2d(32, 8)`,
/// 15.38 KiB LDS, 9 bindings, 0 atomics).
#[cube(launch_unchecked)]
fn deltanet_bwd_dq_kernel(
    do_: &Tensor<f32>,
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    alpha: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    s_in: &Tensor<f32>,
    u_in: &Tensor<f32>,
    dq: &mut Tensor<f32>,
    ddin_h: &mut Tensor<f32>,
    b_len: usize,
    t_len: usize,
    h_len: usize,
    g_len: usize,
    groups: usize,
    n_chunks: usize,
    #[comptime] use_plane_ops: bool,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let total_jobs = b_len * h_len * n_chunks;
    if job >= total_jobs {
        terminate!();
    }

    let c = job % n_chunks;
    let bh = job / n_chunks;
    let b_idx = bh / h_len;
    let h_idx = bh % h_len;
    let g_idx = h_idx / groups;
    let bgc = (b_idx * g_len + g_idx) * n_chunks + c;

    let t0 = c * 32usize;
    let rem = t_len - t0;
    let len = if rem < 32usize { rem } else { 32usize };

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;

    let mut s_buf = Shared::<[f32]>::new_slice(2048usize);
    let mut s_da = Shared::<[f32]>::new_slice(1024usize);
    let mut s_tile = Shared::<[f32]>::new_slice(512usize);
    let mut s_red = Shared::<[f32]>::new_slice(256usize);
    let mut s_alpha = Shared::<[f32]>::new_slice(32usize);
    let mut s_din = Shared::<[f32]>::new_slice(32usize);
    let mut s_seg = Shared::<[i32]>::new_slice(32usize);

    let doc_base = b_idx * t_len;
    let gate_base = b_idx * t_len * g_len;
    let q_base = (b_idx * t_len * h_len + h_idx) * 64usize;
    let q_stride = h_len * 64usize;
    let kv_base = (b_idx * t_len * g_len + g_idx) * 64usize;
    let kv_stride = g_len * 64usize;

    if tid == 0usize {
        load_chunk_alpha_seg_din(
            alpha,
            doc_id,
            s_alpha.as_mut_slice(),
            s_seg.as_mut_slice(),
            s_din.as_mut_slice(),
            doc_base,
            gate_base,
            g_len,
            g_idx,
            t0,
            len,
        );
    }

    // Load dO[b, t0..t0+len, h, 0..64] into s_buf.
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        let row = idx / 64usize;
        let col = idx % 64usize;
        s_buf[idx] = if row < len {
            do_[q_base + (t0 + row) * q_stride + col]
        } else {
            0.0f32
        };
    }
    sync_cube();

    // Fill D[i, j] (with diagonal 1.0) into s_da.
    fill_chunk_d_lower(
        s_alpha.as_slice(),
        s_seg.as_slice(),
        s_da.as_mut_slice(),
        len,
        ty,
        tx,
        true,
    );
    sync_cube();

    // Compute dA[i, j] = D[i, j] * dot(dO[h, i], U[j]) via 4 passes of XOR-swizzled U^T.
    let mut dots = Array::<f32>::new(4usize);
    #[unroll]
    for i_blk in 0usize..4usize {
        dots[i_blk] = 0.0f32;
    }

    let u_base = bgc * 2048usize;
    let r0 = tid / 16usize;
    let c0 = tid % 16usize;
    let r1 = r0 + 16usize;
    let sw0 = c0 * 32usize + (r0 ^ c0);
    let sw1 = c0 * 32usize + (r1 ^ c0);

    #[unroll]
    for dv_blk in 0usize..4usize {
        let dv_base = dv_blk * 16usize;
        s_tile[sw0] = u_in[u_base + r0 * 64usize + dv_base + c0];
        s_tile[sw1] = u_in[u_base + r1 * 64usize + dv_base + c0];
        sync_cube();

        #[unroll]
        for i_blk in 0usize..4usize {
            let i = i_blk * 8usize + ty;
            if i < len && tx <= i && s_seg[i] == s_seg[tx] {
                let mut acc = dots[i_blk];
                let row_off = i * 64usize + dv_base;
                #[unroll]
                for cc in 0usize..16usize {
                    acc += s_buf[row_off + cc] * s_tile[cc * 32usize + (tx ^ cc)];
                }
                dots[i_blk] = acc;
            }
        }
        sync_cube();
    }

    #[unroll]
    for i_blk in 0usize..4usize {
        let i = i_blk * 8usize + ty;
        let slot = i * 32usize + tx;
        if i < len && tx <= i && s_seg[i] == s_seg[tx] {
            let d_ij = s_da[slot];
            s_da[slot] = d_ij * dots[i_blk];
        } else {
            s_da[slot] = 0.0f32;
        }
    }

    // Compute p_{h, i} = S_in^T @ dO[h, i] in register accumulators (only if s_seg[0] == 0).
    let mut p_lo = Array::<f32>::new(4usize);
    let mut p_hi = Array::<f32>::new(4usize);
    #[unroll]
    for i_blk in 0usize..4usize {
        p_lo[i_blk] = 0.0f32;
        p_hi[i_blk] = 0.0f32;
    }

    let ddin_base = job * 32usize;
    if s_seg[0usize] == 0i32 {
        let s_in_base = bgc * 4096usize;
        // Load 16x32 strips of S_in[dv, dk] directly into s_tile[r * 32 + c] (coalesced, 0 conflicts).
        #[unroll]
        for dk_half in 0usize..2usize {
            let dk_base = dk_half * 32usize;
            #[unroll]
            for dv_blk in 0usize..4usize {
                let dv_base = dv_blk * 16usize;
                // 256 threads load 16 * 32 = 512 elements (2 per thread, 32-float coalesced).
                let row_a = ty;
                let row_b = ty + 8usize;
                s_tile[row_a * 32usize + tx] =
                    s_in[s_in_base + (dv_base + row_a) * 64usize + dk_base + tx];
                s_tile[row_b * 32usize + tx] =
                    s_in[s_in_base + (dv_base + row_b) * 64usize + dk_base + tx];
                sync_cube();

                #[unroll]
                for i_blk in 0usize..4usize {
                    let i = i_blk * 8usize + ty;
                    if i < len && s_seg[i] == 0i32 {
                        let mut sum = 0.0f32;
                        let row_off = i * 64usize + dv_base;
                        #[unroll]
                        for rr in 0usize..16usize {
                            sum += s_buf[row_off + rr] * s_tile[rr * 32usize + tx];
                        }
                        if comptime![dk_half == 0usize] {
                            p_lo[i_blk] += sum;
                        } else {
                            p_hi[i_blk] += sum;
                        }
                    }
                }
                sync_cube();
            }
        }

        // Compute ddin_h[job, i] = dot(p_{h, i}, Q[h, i]) unconditionally across lanes, then scale p by d_in[i].
        #[unroll]
        for i_blk in 0usize..4usize {
            let i = i_blk * 8usize + ty;
            let active = i < len && s_seg[i] == 0i32;
            let part = if active {
                let q_off = q_base + (t0 + i) * q_stride;
                p_lo[i_blk] * q[q_off + tx] + p_hi[i_blk] * q[q_off + tx + 32usize]
            } else {
                0.0f32
            };
            let dot = reduce_wave32(part, s_red.as_mut_slice(), ty, tx, use_plane_ops);
            if tx == 0usize {
                ddin_h[ddin_base + i] = if active { dot } else { 0.0f32 };
            }
            let di = if active { s_din[i] } else { 0.0f32 };
            let v0 = p_lo[i_blk] * di;
            let v1 = p_hi[i_blk] * di;
            p_lo[i_blk] = v0;
            p_hi[i_blk] = v1;
        }
    } else if ty == 0usize {
        ddin_h[ddin_base + tx] = 0.0f32;
    }
    sync_cube();

    // Load K[b, t0..t0+len, g, 0..64] into s_buf and add intra-chunk sum_{j<=i} s_da[i, j] * K[j].
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        let row = idx / 64usize;
        let col = idx % 64usize;
        s_buf[idx] = if row < len {
            k[kv_base + (t0 + row) * kv_stride + col]
        } else {
            0.0f32
        };
    }
    sync_cube();

    #[unroll]
    for i_blk in 0usize..4usize {
        let i = i_blk * 8usize + ty;
        if i < len {
            let mut q0 = p_lo[i_blk];
            let mut q1 = p_hi[i_blk];
            let da_row = i * 32usize;
            for j in 0..(i + 1usize) {
                let w = s_da[da_row + j];
                q0 += w * s_buf[j * 64usize + tx];
                q1 += w * s_buf[j * 64usize + tx + 32usize];
            }
            let out_off = q_base + (t0 + i) * q_stride;
            dq[out_off + tx] = q0;
            dq[out_off + tx + 32usize] = q1;
        }
    }
}

// ============================================================================
// Backward Kernel B2: Group-Accumulated Readout `du_read`, `dk_read`, `dd_read`
// ============================================================================

/// Loops over query heads `h` belonging to KV group `g` with zero atomics and packed
/// lower/upper triangular `s_pack[32 * 33]` (`CubeDim::new_2d(32, 8)`, 14.38 KiB LDS, 9 bindings).
#[cube(launch_unchecked)]
fn deltanet_bwd_readout_grp_kernel(
    do_: &Tensor<f32>,
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    alpha: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    u_in: &Tensor<f32>,
    du_read: &mut Tensor<f32>,
    dk: &mut Tensor<f32>,
    dd_read: &mut Tensor<f32>,
    b_len: usize,
    t_len: usize,
    h_len: usize,
    g_len: usize,
    groups: usize,
    n_chunks: usize,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let total_jobs = b_len * g_len * n_chunks;
    if job >= total_jobs {
        terminate!();
    }

    let c = job % n_chunks;
    let bg = job / n_chunks;
    let b_idx = bg / g_len;
    let g_idx = bg % g_len;
    let t0 = c * 32usize;
    let rem = t_len - t0;
    let len = if rem < 32usize { rem } else { 32usize };

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;

    let mut s_buf = Shared::<[f32]>::new_slice(2048usize);
    let mut s_pack = Shared::<[f32]>::new_slice(1056usize);
    let mut s_tile = Shared::<[f32]>::new_slice(512usize);
    let mut s_alpha = Shared::<[f32]>::new_slice(32usize);
    let mut s_din = Shared::<[f32]>::new_slice(32usize);
    let mut s_seg = Shared::<[i32]>::new_slice(32usize);

    let doc_base = b_idx * t_len;
    let gate_base = b_idx * t_len * g_len;
    let kv_base = (b_idx * t_len * g_len + g_idx) * 64usize;
    let kv_stride = g_len * 64usize;
    let q_stride = h_len * 64usize;
    let u_base = job * 2048usize;

    if tid == 0usize {
        load_chunk_alpha_seg_din(
            alpha,
            doc_id,
            s_alpha.as_mut_slice(),
            s_seg.as_mut_slice(),
            s_din.as_mut_slice(),
            doc_base,
            gate_base,
            g_len,
            g_idx,
            t0,
            len,
        );
    }
    sync_cube();

    let mut dk_lo = Array::<f32>::new(4usize);
    let mut dk_hi = Array::<f32>::new(4usize);
    let mut du_lo = Array::<f32>::new(4usize);
    let mut du_hi = Array::<f32>::new(4usize);
    let mut dd_acc = Array::<f32>::new(4usize);
    #[unroll]
    for blk in 0usize..4usize {
        dk_lo[blk] = 0.0f32;
        dk_hi[blk] = 0.0f32;
        du_lo[blk] = 0.0f32;
        du_hi[blk] = 0.0f32;
        dd_acc[blk] = 0.0f32;
    }

    let r0 = tid / 16usize;
    let c0 = tid % 16usize;
    let r1 = r0 + 16usize;
    let sw0 = c0 * 32usize + (r0 ^ c0);
    let sw1 = c0 * 32usize + (r1 ^ c0);

    for gh in 0..groups {
        let h_idx = g_idx * groups + gh;
        let q_base = (b_idx * t_len * h_len + h_idx) * 64usize;

        // 1. Load dO_h into s_buf and compute dA_h[i, j] = dot(dO_h[i], U[j]) into lower s_pack[i * 33 + j].
        #[unroll]
        for pass in 0usize..8usize {
            let idx = pass * 256usize + tid;
            let row = idx / 64usize;
            let col = idx % 64usize;
            s_buf[idx] = if row < len {
                do_[q_base + (t0 + row) * q_stride + col]
            } else {
                0.0f32
            };
        }
        sync_cube();

        let mut dots = Array::<f32>::new(4usize);
        #[unroll]
        for i_blk in 0usize..4usize {
            dots[i_blk] = 0.0f32;
        }
        #[unroll]
        for dv_blk in 0usize..4usize {
            let dv_base = dv_blk * 16usize;
            s_tile[sw0] = u_in[u_base + r0 * 64usize + dv_base + c0];
            s_tile[sw1] = u_in[u_base + r1 * 64usize + dv_base + c0];
            sync_cube();

            #[unroll]
            for i_blk in 0usize..4usize {
                let i = i_blk * 8usize + ty;
                if i < len && tx <= i && s_seg[i] == s_seg[tx] {
                    let mut acc = dots[i_blk];
                    let row_off = i * 64usize + dv_base;
                    #[unroll]
                    for cc in 0usize..16usize {
                        acc += s_buf[row_off + cc] * s_tile[cc * 32usize + (tx ^ cc)];
                    }
                    dots[i_blk] = acc;
                }
            }
            sync_cube();
        }
        #[unroll]
        for i_blk in 0usize..4usize {
            let i = i_blk * 8usize + ty;
            if tx <= i {
                s_pack[i * 33usize + tx] = if i < len && s_seg[i] == s_seg[tx] {
                    dots[i_blk]
                } else {
                    0.0f32
                };
            }
        }
        sync_cube();

        // 2. Load Q_h into s_buf and compute QK_h[i, j] = dot(Q_h[i], K[j]) into strict upper s_pack[j * 33 + i + 1].
        #[unroll]
        for pass in 0usize..8usize {
            let idx = pass * 256usize + tid;
            let row = idx / 64usize;
            let col = idx % 64usize;
            s_buf[idx] = if row < len {
                q[q_base + (t0 + row) * q_stride + col]
            } else {
                0.0f32
            };
        }
        sync_cube();

        #[unroll]
        for i_blk in 0usize..4usize {
            dots[i_blk] = 0.0f32;
        }
        #[unroll]
        for dk_blk in 0usize..4usize {
            let dk_base = dk_blk * 16usize;
            s_tile[sw0] = if r0 < len {
                k[kv_base + (t0 + r0) * kv_stride + dk_base + c0]
            } else {
                0.0f32
            };
            s_tile[sw1] = if r1 < len {
                k[kv_base + (t0 + r1) * kv_stride + dk_base + c0]
            } else {
                0.0f32
            };
            sync_cube();

            #[unroll]
            for i_blk in 0usize..4usize {
                let i = i_blk * 8usize + ty;
                if i < len && tx <= i && s_seg[i] == s_seg[tx] {
                    let mut acc = dots[i_blk];
                    let row_off = i * 64usize + dk_base;
                    #[unroll]
                    for cc in 0usize..16usize {
                        acc += s_buf[row_off + cc] * s_tile[cc * 32usize + (tx ^ cc)];
                    }
                    dots[i_blk] = acc;
                }
            }
            sync_cube();
        }
        #[unroll]
        for i_blk in 0usize..4usize {
            let i = i_blk * 8usize + ty;
            if tx <= i {
                s_pack[tx * 33usize + (i + 1usize)] = if i < len && s_seg[i] == s_seg[tx] {
                    dots[i_blk]
                } else {
                    0.0f32
                };
            }
        }
        sync_cube();

        // 3. Accumulate dd_read (strictly lower j < i) and dk_read (using Q_h currently in s_buf).
        #[unroll]
        for i_blk in 0usize..4usize {
            let i = i_blk * 8usize + ty;
            if i < len && tx < i && s_seg[i] == s_seg[tx] {
                dd_acc[i_blk] += s_pack[tx * 33usize + (i + 1usize)] * s_pack[i * 33usize + tx];
            }
        }
        #[unroll]
        for j_blk in 0usize..4usize {
            let j = j_blk * 8usize + ty;
            if j < len {
                let seg_j = s_seg[j];
                let mut p = 1.0f32;
                let mut active = true;
                let mut k0 = dk_lo[j_blk];
                let mut k1 = dk_hi[j_blk];
                for i in j..len {
                    if i > j {
                        if active && s_seg[i] == seg_j {
                            p *= s_alpha[i];
                        } else {
                            active = false;
                        }
                    }
                    if active {
                        let w = p * s_pack[i * 33usize + j];
                        k0 += w * s_buf[i * 64usize + tx];
                        k1 += w * s_buf[i * 64usize + tx + 32usize];
                    }
                }
                dk_lo[j_blk] = k0;
                dk_hi[j_blk] = k1;
            }
        }
        sync_cube();

        // 4. Reload dO_h into s_buf and accumulate du_read using QK_h in upper s_pack.
        #[unroll]
        for pass in 0usize..8usize {
            let idx = pass * 256usize + tid;
            let row = idx / 64usize;
            let col = idx % 64usize;
            s_buf[idx] = if row < len {
                do_[q_base + (t0 + row) * q_stride + col]
            } else {
                0.0f32
            };
        }
        sync_cube();

        #[unroll]
        for j_blk in 0usize..4usize {
            let j = j_blk * 8usize + ty;
            if j < len {
                let seg_j = s_seg[j];
                let mut p = 1.0f32;
                let mut active = true;
                let mut u0 = du_lo[j_blk];
                let mut u1 = du_hi[j_blk];
                for i in j..len {
                    if i > j {
                        if active && s_seg[i] == seg_j {
                            p *= s_alpha[i];
                        } else {
                            active = false;
                        }
                    }
                    if active {
                        let w = p * s_pack[j * 33usize + (i + 1usize)];
                        u0 += w * s_buf[i * 64usize + tx];
                        u1 += w * s_buf[i * 64usize + tx + 32usize];
                    }
                }
                du_lo[j_blk] = u0;
                du_hi[j_blk] = u1;
            }
        }
        sync_cube();
    }

    // Write final readout outputs (`dd_read` zero-initialized everywhere outside strict lower).
    let dd_base = job * 1024usize;
    #[unroll]
    for blk in 0usize..4usize {
        let row = blk * 8usize + ty;
        if row < len {
            let kv_off = kv_base + (t0 + row) * kv_stride;
            dk[kv_off + tx] = dk_lo[blk];
            dk[kv_off + tx + 32usize] = dk_hi[blk];
            du_read[u_base + row * 64usize + tx] = du_lo[blk];
            du_read[u_base + row * 64usize + tx + 32usize] = du_hi[blk];
        } else {
            du_read[u_base + row * 64usize + tx] = 0.0f32;
            du_read[u_base + row * 64usize + tx + 32usize] = 0.0f32;
        }
        dd_read[dd_base + row * 32usize + tx] = if row < len && tx < row && s_seg[row] == s_seg[tx]
        {
            dd_acc[blk]
        } else {
            0.0f32
        };
    }
}

// ============================================================================
// Backward Kernel B2b: Readout Contribution to Incoming State Adjoint `ds_read`
// ============================================================================

/// Computes `ds_read[b, g, c, dv, dk] = sum_{h in g} sum_{i: seg[i]==0} d_in[i] * dO[h,i,dv] * Q[h,i,dk]`
/// parallelized over two 32-row `dv` halves (`CubeDim::new_2d(32, 8)`, 12.38 KiB LDS, 5 bindings).
#[cube(launch_unchecked)]
fn deltanet_bwd_ds_read_kernel(
    do_: &Tensor<f32>,
    q: &Tensor<f32>,
    alpha: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    ds_read: &mut Tensor<f32>,
    b_len: usize,
    t_len: usize,
    h_len: usize,
    g_len: usize,
    groups: usize,
    n_chunks: usize,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let total_jobs = b_len * g_len * n_chunks * 2usize;
    if job >= total_jobs {
        terminate!();
    }

    let dv_half = job % 2usize;
    let bgc = job / 2usize;
    let c = bgc % n_chunks;
    let bg = bgc / n_chunks;
    let b_idx = bg / g_len;
    let g_idx = bg % g_len;
    let dv_base = dv_half * 32usize;

    let t0 = c * 32usize;
    let rem = t_len - t0;
    let len = if rem < 32usize { rem } else { 32usize };

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;

    let mut s_q = Shared::<[f32]>::new_slice(2048usize);
    let mut s_do = Shared::<[f32]>::new_slice(1024usize);
    let mut s_alpha = Shared::<[f32]>::new_slice(32usize);
    let mut s_din = Shared::<[f32]>::new_slice(32usize);
    let mut s_seg = Shared::<[i32]>::new_slice(32usize);

    let doc_base = b_idx * t_len;
    let gate_base = b_idx * t_len * g_len;
    let q_stride = h_len * 64usize;
    let ds_base = bgc * 4096usize;

    if tid == 0usize {
        load_chunk_alpha_seg_din(
            alpha,
            doc_id,
            s_alpha.as_mut_slice(),
            s_seg.as_mut_slice(),
            s_din.as_mut_slice(),
            doc_base,
            gate_base,
            g_len,
            g_idx,
            t0,
            len,
        );
    }
    sync_cube();

    if s_seg[0usize] != 0i32 {
        #[unroll]
        for r_blk in 0usize..4usize {
            let dv = dv_base + r_blk * 8usize + ty;
            ds_read[ds_base + dv * 64usize + tx] = 0.0f32;
            ds_read[ds_base + dv * 64usize + tx + 32usize] = 0.0f32;
        }
        terminate!();
    }

    let mut acc_lo = Array::<f32>::new(4usize);
    let mut acc_hi = Array::<f32>::new(4usize);
    #[unroll]
    for r_blk in 0usize..4usize {
        acc_lo[r_blk] = 0.0f32;
        acc_hi[r_blk] = 0.0f32;
    }

    for gh in 0..groups {
        let h_idx = g_idx * groups + gh;
        let q_base = (b_idx * t_len * h_len + h_idx) * 64usize;

        #[unroll]
        for pass in 0usize..8usize {
            let idx = pass * 256usize + tid;
            let row = idx / 64usize;
            let col = idx % 64usize;
            s_q[idx] = if row < len && s_seg[row] == 0i32 {
                q[q_base + (t0 + row) * q_stride + col]
            } else {
                0.0f32
            };
        }
        #[unroll]
        for pass in 0usize..4usize {
            let idx = pass * 256usize + tid;
            let row = idx / 32usize;
            let col = idx % 32usize;
            s_do[idx] = if row < len && s_seg[row] == 0i32 {
                s_din[row] * do_[q_base + (t0 + row) * q_stride + dv_base + col]
            } else {
                0.0f32
            };
        }
        sync_cube();

        for i in 0..len {
            if s_seg[i] == 0i32 {
                let q0 = s_q[i * 64usize + tx];
                let q1 = s_q[i * 64usize + tx + 32usize];
                let do_row = i * 32usize;
                #[unroll]
                for r_blk in 0usize..4usize {
                    let dv_loc = r_blk * 8usize + ty;
                    let d_val = s_do[do_row + dv_loc];
                    acc_lo[r_blk] += d_val * q0;
                    acc_hi[r_blk] += d_val * q1;
                }
            }
        }
        sync_cube();
    }

    #[unroll]
    for r_blk in 0usize..4usize {
        let dv = dv_base + r_blk * 8usize + ty;
        ds_read[ds_base + dv * 64usize + tx] = acc_lo[r_blk];
        ds_read[ds_base + dv * 64usize + tx + 32usize] = acc_hi[r_blk];
    }
}

// ============================================================================
// Backward Kernel B3: Chunk-Parallel Transposed WY Preparation (`Y` and `Z0`)
// ============================================================================

/// Solves `(I + L^T) Y = diag(D_{len-1,.}) K` and `(I + L^T) Z0 = du_read` per `(b, g, c)`
/// (`CubeDim::new_2d(32, 8)`, 14.50 KiB LDS, 7 bindings, 0 atomics).
#[cube(launch_unchecked)]
fn deltanet_bwd_wy_prep_kernel(
    k: &Tensor<f32>,
    alpha: &Tensor<f32>,
    beta: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    du_read: &Tensor<f32>,
    z0_out: &mut Tensor<f32>,
    y_out: &mut Tensor<f32>,
    b_len: usize,
    t_len: usize,
    g_len: usize,
    n_chunks: usize,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let total_jobs = b_len * g_len * n_chunks;
    if job >= total_jobs {
        terminate!();
    }

    let c = job % n_chunks;
    let bg = job / n_chunks;
    let b_idx = bg / g_len;
    let g_idx = bg % g_len;
    let t0 = c * 32usize;
    let rem = t_len - t0;
    let len = if rem < 32usize { rem } else { 32usize };

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;

    let mut s_buf = Shared::<[f32]>::new_slice(2048usize);
    let mut s_l = Shared::<[f32]>::new_slice(1024usize);
    let mut s_kt = Shared::<[f32]>::new_slice(512usize);
    let mut s_alpha = Shared::<[f32]>::new_slice(32usize);
    let mut s_beta = Shared::<[f32]>::new_slice(32usize);
    let mut s_dend = Shared::<[f32]>::new_slice(32usize);
    let mut s_seg = Shared::<[i32]>::new_slice(32usize);

    let doc_base = b_idx * t_len;
    let gate_base = b_idx * t_len * g_len;
    let kv_base = (b_idx * t_len * g_len + g_idx) * 64usize;
    let kv_stride = g_len * 64usize;

    if tid == 0usize {
        load_chunk_alpha_seg_din(
            alpha,
            doc_id,
            s_alpha.as_mut_slice(),
            s_seg.as_mut_slice(),
            s_dend.as_mut_slice(),
            doc_base,
            gate_base,
            g_len,
            g_idx,
            t0,
            len,
        );
        fill_chunk_dend(
            s_alpha.as_slice(),
            s_seg.as_slice(),
            s_dend.as_mut_slice(),
            len,
        );
        for i in 0..32usize {
            if i < len {
                s_beta[i] = beta[gate_base + (t0 + i) * g_len + g_idx];
            } else {
                s_beta[i] = 0.0f32;
            }
        }
    }

    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        let row = idx / 64usize;
        let col = idx % 64usize;
        s_buf[idx] = if row < len {
            k[kv_base + (t0 + row) * kv_stride + col]
        } else {
            0.0f32
        };
    }
    sync_cube();

    fill_chunk_d_lower(
        s_alpha.as_slice(),
        s_seg.as_slice(),
        s_l.as_mut_slice(),
        len,
        ty,
        tx,
        false,
    );
    sync_cube();

    // Build L[i, j] = beta[i] * D[i, j] * dot(K[i], K[j]) for 0 <= j < i < len.
    let mut dots = Array::<f32>::new(4usize);
    #[unroll]
    for i_blk in 0usize..4usize {
        dots[i_blk] = 0.0f32;
    }

    let r0 = tid / 16usize;
    let c0 = tid % 16usize;
    let r1 = r0 + 16usize;
    let sw0 = c0 * 32usize + (r0 ^ c0);
    let sw1 = c0 * 32usize + (r1 ^ c0);

    #[unroll]
    for dk_blk in 0usize..4usize {
        let dk_base = dk_blk * 16usize;
        s_kt[sw0] = s_buf[r0 * 64usize + dk_base + c0];
        s_kt[sw1] = s_buf[r1 * 64usize + dk_base + c0];
        sync_cube();

        #[unroll]
        for i_blk in 0usize..4usize {
            let i = i_blk * 8usize + ty;
            if i < len && tx < i && s_seg[i] == s_seg[tx] {
                let mut acc = dots[i_blk];
                let row_off = i * 64usize + dk_base;
                #[unroll]
                for cc in 0usize..16usize {
                    acc += s_buf[row_off + cc] * s_kt[cc * 32usize + (tx ^ cc)];
                }
                dots[i_blk] = acc;
            }
        }
        sync_cube();
    }

    #[unroll]
    for i_blk in 0usize..4usize {
        let i = i_blk * 8usize + ty;
        let slot = i * 32usize + tx;
        if i < len && tx < i && s_seg[i] == s_seg[tx] {
            let d_ij = s_l[slot];
            s_l[slot] = s_beta[i] * d_ij * dots[i_blk];
        } else {
            s_l[slot] = 0.0f32;
        }
    }
    sync_cube();

    // Scale s_buf (K) -> diag(D_{len-1, .}) K, solve (I + L^T) Y = RHS in place.
    let seg_last = s_seg[len - 1usize];
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        let row = idx / 64usize;
        let w = if row < len && s_seg[row] == seg_last {
            s_dend[row]
        } else {
            0.0f32
        };
        let scaled = s_buf[idx] * w;
        s_buf[idx] = scaled;
    }
    sync_cube();

    if ty < 2usize && len > 1usize {
        let d = ty * 32usize + tx;
        for step in 1..len {
            let i = len - 1usize - step;
            let mut acc = s_buf[i * 64usize + d];
            for m in (i + 1usize)..len {
                acc -= s_l[m * 32usize + i] * s_buf[m * 64usize + d];
            }
            s_buf[i * 64usize + d] = acc;
        }
    }
    sync_cube();

    let chunk_off = job * 2048usize;
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        y_out[chunk_off + idx] = s_buf[idx];
    }
    sync_cube();

    // Load du_read into s_buf, solve (I + L^T) Z0 = du_read in place.
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        s_buf[idx] = du_read[chunk_off + idx];
    }
    sync_cube();

    if ty < 2usize && len > 1usize {
        let d = ty * 32usize + tx;
        for step in 1..len {
            let i = len - 1usize - step;
            let mut acc = s_buf[i * 64usize + d];
            for m in (i + 1usize)..len {
                acc -= s_l[m * 32usize + i] * s_buf[m * 64usize + d];
            }
            s_buf[i * 64usize + d] = acc;
        }
    }
    sync_cube();

    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        z0_out[chunk_off + idx] = s_buf[idx];
    }
}

// ============================================================================
// Backward Kernel B4: Parallelized-Over-`dv` Reverse State Adjoint Scan
// ============================================================================

/// Reverse-scans exit-state adjoint `dS_out[dv, dk]` from `c = n_chunks - 1` down to `0` across
/// 8 independent `DV_TILE = 8` workgroups per `(b, g)` (`CubeDim::new_2d(32, 8)`, 10.51 KiB LDS,
/// 9 bindings, 0 atomics). Saves `ds_out_save` and final `z_out = Z0 + Y @ dS_out^T`.
#[cube(launch_unchecked)]
fn deltanet_bwd_state_scan_kernel(
    k: &Tensor<f32>,
    alpha: &Tensor<f32>,
    beta: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    z0_in: &Tensor<f32>,
    y_in: &Tensor<f32>,
    ds_read: &Tensor<f32>,
    ds_out_save: &mut Tensor<f32>,
    z_out: &mut Tensor<f32>,
    b_len: usize,
    t_len: usize,
    g_len: usize,
    n_chunks: usize,
    #[comptime] use_plane_ops: bool,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let total_jobs = b_len * g_len * 8usize;
    if job >= total_jobs {
        terminate!();
    }

    let dv_tile = job % 8usize;
    let bg = job / 8usize;
    let b_idx = bg / g_len;
    let g_idx = bg % g_len;
    let dv_base = dv_tile * 8usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;
    let dv = dv_base + ty;

    let mut s_yk = Shared::<[f32]>::new_slice(2048usize);
    let mut s_z = Shared::<[f32]>::new_slice(256usize);
    let mut s_red = Shared::<[f32]>::new_slice(256usize);
    let mut s_alpha = Shared::<[f32]>::new_slice(32usize);
    let mut s_beta = Shared::<[f32]>::new_slice(32usize);
    let mut s_din = Shared::<[f32]>::new_slice(32usize);
    let mut s_seg = Shared::<[i32]>::new_slice(32usize);

    let doc_base = b_idx * t_len;
    let gate_base = b_idx * t_len * g_len;
    let kv_base = (b_idx * t_len * g_len + g_idx) * 64usize;
    let kv_stride = g_len * 64usize;

    let mut ds0 = 0.0f32;
    let mut ds1 = 0.0f32;

    for step in 0..n_chunks {
        let c = n_chunks - 1usize - step;
        let t0 = c * 32usize;
        let rem = t_len - t0;
        let len = if rem < 32usize { rem } else { 32usize };
        let bgc = bg * n_chunks + c;

        // 1. Save exit-state adjoint dS_out[b, g, c, dv, 0..64].
        let ds_row_off = bgc * 4096usize + dv * 64usize;
        ds_out_save[ds_row_off + tx] = ds0;
        ds_out_save[ds_row_off + tx + 32usize] = ds1;

        // 2. Load Y[bgc, 0..32, 0..64] into s_yk and build segment/decay/beta metadata.
        let chunk_off = bgc * 2048usize;
        #[unroll]
        for pass in 0usize..8usize {
            let idx = pass * 256usize + tid;
            s_yk[idx] = y_in[chunk_off + idx];
        }
        if tid == 0usize {
            load_chunk_alpha_seg_din(
                alpha,
                doc_id,
                s_alpha.as_mut_slice(),
                s_seg.as_mut_slice(),
                s_din.as_mut_slice(),
                doc_base,
                gate_base,
                g_len,
                g_idx,
                t0,
                len,
            );
            for i in 0..32usize {
                if i < len {
                    s_beta[i] = beta[gate_base + (t0 + i) * g_len + g_idx];
                } else {
                    s_beta[i] = 0.0f32;
                }
            }
        }
        sync_cube();

        // 3. Compute Z[c, i, dv] = Z0[c, i, dv] + dot(Y[c, i, :], dS_out[dv, :]).
        if step > 0usize {
            let seg_last = s_seg[len - 1usize];
            for i in 0..len {
                let part = if s_seg[i] == seg_last {
                    s_yk[i * 64usize + tx] * ds0 + s_yk[i * 64usize + tx + 32usize] * ds1
                } else {
                    0.0f32
                };
                let st = reduce_wave32(part, s_red.as_mut_slice(), ty, tx, use_plane_ops);
                if tx == 0usize {
                    s_z[ty * 32usize + i] = z0_in[chunk_off + i * 64usize + dv] + st;
                }
            }
        } else if tx == 0usize {
            for i in 0..len {
                s_z[ty * 32usize + i] = z0_in[chunk_off + i * 64usize + dv];
            }
        }
        sync_cube();

        // 4. Write Z[bgc, 0..32, dv_base..dv_base+8].
        let row_i = tid / 8usize;
        let col_dv = tid % 8usize;
        z_out[chunk_off + row_i * 64usize + dv_base + col_dv] = if row_i < len {
            s_z[col_dv * 32usize + row_i]
        } else {
            0.0f32
        };

        // 5. Propagate (ds0, ds1) -> dS_in[c] (exact zero across any reset).
        let last = len - 1usize;
        if s_seg[0usize] != 0i32 {
            ds0 = 0.0f32;
            ds1 = 0.0f32;
            sync_cube();
        } else {
            #[unroll]
            for pass in 0usize..8usize {
                let idx = pass * 256usize + tid;
                let row = idx / 64usize;
                let col = idx % 64usize;
                s_yk[idx] = if row < len {
                    k[kv_base + (t0 + row) * kv_stride + col]
                } else {
                    0.0f32
                };
            }
            sync_cube();

            if s_seg[last] != 0i32 {
                ds0 = 0.0f32;
                ds1 = 0.0f32;
            } else {
                let d_end_in = s_din[last];
                ds0 *= d_end_in;
                ds1 *= d_end_in;
            }
            ds0 += ds_read[ds_row_off + tx];
            ds1 += ds_read[ds_row_off + tx + 32usize];
            for i in 0..len {
                if s_seg[i] == 0i32 {
                    let w = s_beta[i] * s_din[i] * s_z[ty * 32usize + i];
                    ds0 -= w * s_yk[i * 64usize + tx];
                    ds1 -= w * s_yk[i * 64usize + tx + 32usize];
                }
            }
            sync_cube();
        }
    }
}

// ============================================================================
// Backward Kernel B5a: Exit-State `dS_out` Contributions to `dk`, `dD`, `d_din`
// ============================================================================

/// Adds exit-state contributions:
/// - `dk[t0 + i] += D[len - 1, i] * (dS_out^T @ U[i])`
/// - `dd_read[len - 1, j] += dot(dS_out^T @ U[j], K[j])` (`j < len - 1`, same seg as `len - 1`)
/// - `dd_read[0, 1] = <dS_out, S_in>` (when `seg[len - 1] == 0`; unused upper-triangle slot)
/// (`CubeDim::new_2d(32, 8)`, 11.38 KiB LDS, 8 bindings, 0 atomics).
#[cube(launch_unchecked)]
fn deltanet_bwd_dsout_terms_kernel(
    k: &Tensor<f32>,
    alpha: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    u_in: &Tensor<f32>,
    ds_out: &Tensor<f32>,
    s_in: &Tensor<f32>,
    dk: &mut Tensor<f32>,
    dd_read: &mut Tensor<f32>,
    b_len: usize,
    t_len: usize,
    g_len: usize,
    n_chunks: usize,
    #[comptime] use_plane_ops: bool,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let total_jobs = b_len * g_len * n_chunks;
    if job >= total_jobs {
        terminate!();
    }

    let c = job % n_chunks;
    if c + 1usize >= n_chunks {
        // Exit state of the last chunk has zero adjoint (dd_read[0, 1] already zeroed by B2).
        terminate!();
    }

    let bg = job / n_chunks;
    let b_idx = bg / g_len;
    let g_idx = bg % g_len;
    let t0 = c * 32usize;
    let rem = t_len - t0;
    let len = if rem < 32usize { rem } else { 32usize };

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;

    let mut s_u = Shared::<[f32]>::new_slice(2048usize);
    let mut s_tile = Shared::<[f32]>::new_slice(512usize);
    let mut s_red = Shared::<[f32]>::new_slice(256usize);
    let mut s_dend = Shared::<[f32]>::new_slice(32usize);
    let mut s_alpha = Shared::<[f32]>::new_slice(32usize);
    let mut s_din = Shared::<[f32]>::new_slice(32usize);
    let mut s_seg = Shared::<[i32]>::new_slice(32usize);

    let doc_base = b_idx * t_len;
    let gate_base = b_idx * t_len * g_len;
    let kv_base = (b_idx * t_len * g_len + g_idx) * 64usize;
    let kv_stride = g_len * 64usize;
    let u_base = job * 2048usize;
    let ds_base = job * 4096usize;
    let dd_base = job * 1024usize;

    if tid == 0usize {
        load_chunk_alpha_seg_din(
            alpha,
            doc_id,
            s_alpha.as_mut_slice(),
            s_seg.as_mut_slice(),
            s_din.as_mut_slice(),
            doc_base,
            gate_base,
            g_len,
            g_idx,
            t0,
            len,
        );
        fill_chunk_dend(
            s_alpha.as_slice(),
            s_seg.as_slice(),
            s_dend.as_mut_slice(),
            len,
        );
    }
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        s_u[idx] = u_in[u_base + idx];
    }
    sync_cube();

    let last = len - 1usize;
    let seg_last = s_seg[last];

    let mut p_lo = Array::<f32>::new(4usize);
    let mut p_hi = Array::<f32>::new(4usize);
    #[unroll]
    for i_blk in 0usize..4usize {
        p_lo[i_blk] = 0.0f32;
        p_hi[i_blk] = 0.0f32;
    }

    // Compute p_su[i, dk] = (dS_out^T @ U[i])[dk] for rows in seg_last.
    #[unroll]
    for dk_half in 0usize..2usize {
        let dk_base = dk_half * 32usize;
        #[unroll]
        for dv_blk in 0usize..4usize {
            let dv_base = dv_blk * 16usize;
            let row_a = ty;
            let row_b = ty + 8usize;
            s_tile[row_a * 32usize + tx] =
                ds_out[ds_base + (dv_base + row_a) * 64usize + dk_base + tx];
            s_tile[row_b * 32usize + tx] =
                ds_out[ds_base + (dv_base + row_b) * 64usize + dk_base + tx];
            sync_cube();

            #[unroll]
            for i_blk in 0usize..4usize {
                let i = i_blk * 8usize + ty;
                if i < len && s_seg[i] == seg_last {
                    let mut sum = 0.0f32;
                    let row_off = i * 64usize + dv_base;
                    #[unroll]
                    for rr in 0usize..16usize {
                        sum += s_u[row_off + rr] * s_tile[rr * 32usize + tx];
                    }
                    if comptime![dk_half == 0usize] {
                        p_lo[i_blk] += sum;
                    } else {
                        p_hi[i_blk] += sum;
                    }
                }
            }
            sync_cube();
        }
    }

    // Add D[len-1, i] * p_su[i] to dk and dot(p_su[i], K[i]) to dd_read[len-1, i].
    #[unroll]
    for i_blk in 0usize..4usize {
        let i = i_blk * 8usize + ty;
        let in_last_seg = i < len && s_seg[i] == seg_last;
        if in_last_seg {
            let w = s_dend[i];
            let kv_off = kv_base + (t0 + i) * kv_stride;
            let k0 = dk[kv_off + tx] + w * p_lo[i_blk];
            let k1 = dk[kv_off + tx + 32usize] + w * p_hi[i_blk];
            dk[kv_off + tx] = k0;
            dk[kv_off + tx + 32usize] = k1;
        }
        let need_dd = in_last_seg && i < last;
        let part = if need_dd {
            let kv_off = kv_base + (t0 + i) * kv_stride;
            p_lo[i_blk] * k[kv_off + tx] + p_hi[i_blk] * k[kv_off + tx + 32usize]
        } else {
            0.0f32
        };
        let dot = reduce_wave32(part, s_red.as_mut_slice(), ty, tx, use_plane_ops);
        if tx == 0usize && need_dd {
            let slot = dd_base + last * 32usize + i;
            let cur = dd_read[slot] + dot;
            dd_read[slot] = cur;
        }
    }

    // Compute <dS_out, S_in> into unused upper-triangle slot dd_read[0, 1] when seg_last == 0.
    if seg_last == 0i32 {
        let mut s_acc = 0.0f32;
        #[unroll]
        for step in 0usize..16usize {
            let idx = step * 256usize + tid;
            s_acc += ds_out[ds_base + idx] * s_in[ds_base + idx];
        }
        s_red[tid] = s_acc;
        sync_cube();
        if tid < 128usize {
            let v = s_red[tid] + s_red[tid + 128usize];
            s_red[tid] = v;
        }
        sync_cube();
        if tid < 64usize {
            let v = s_red[tid] + s_red[tid + 64usize];
            s_red[tid] = v;
        }
        sync_cube();
        if tid < 32usize {
            let v = s_red[tid] + s_red[tid + 32usize];
            s_red[tid] = v;
        }
        sync_cube();
        if tid < 16usize {
            let v = s_red[tid] + s_red[tid + 16usize];
            s_red[tid] = v;
        }
        sync_cube();
        if tid < 8usize {
            let v = s_red[tid] + s_red[tid + 8usize];
            s_red[tid] = v;
        }
        sync_cube();
        if tid < 4usize {
            let v = s_red[tid] + s_red[tid + 4usize];
            s_red[tid] = v;
        }
        sync_cube();
        if tid < 2usize {
            let v = s_red[tid] + s_red[tid + 2usize];
            s_red[tid] = v;
        }
        sync_cube();
        if tid == 0usize {
            dd_read[dd_base + 1usize] = s_red[0usize] + s_red[1usize];
        }
    }
}

// ============================================================================
// Backward Kernel B5b: Incoming-State `S_in^T @ Z` Terms (`dk`, `d_beta`, `d_din`)
// ============================================================================

/// Computes `p_sz[i] = S_in^T @ Z[i]` for `seg[i] == 0`, adds `-beta[i] * d_in[i] * p_sz[i]` to
/// `dk`, initializes `d_beta[b, t0+i, g] = -d_in[i] * dot(p_sz[i], K[i])`, and stores
/// `-beta[i] * dot(p_sz[i], K[i])` in the unused diagonal slot `dd_read[bgc, i, i]`
/// (`CubeDim::new_2d(32, 8)`, 11.50 KiB LDS, 9 bindings, 0 atomics).
#[cube(launch_unchecked)]
fn deltanet_bwd_sin_z_kernel(
    k: &Tensor<f32>,
    alpha: &Tensor<f32>,
    beta: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    s_in: &Tensor<f32>,
    z_in: &Tensor<f32>,
    dk: &mut Tensor<f32>,
    d_beta: &mut Tensor<f32>,
    dd_read: &mut Tensor<f32>,
    b_len: usize,
    t_len: usize,
    g_len: usize,
    n_chunks: usize,
    #[comptime] use_plane_ops: bool,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let total_jobs = b_len * g_len * n_chunks;
    if job >= total_jobs {
        terminate!();
    }

    let c = job % n_chunks;
    let bg = job / n_chunks;
    let b_idx = bg / g_len;
    let g_idx = bg % g_len;
    let t0 = c * 32usize;
    let rem = t_len - t0;
    let len = if rem < 32usize { rem } else { 32usize };

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;

    let mut s_z = Shared::<[f32]>::new_slice(2048usize);
    let mut s_tile = Shared::<[f32]>::new_slice(512usize);
    let mut s_red = Shared::<[f32]>::new_slice(256usize);
    let mut s_alpha = Shared::<[f32]>::new_slice(32usize);
    let mut s_beta = Shared::<[f32]>::new_slice(32usize);
    let mut s_din = Shared::<[f32]>::new_slice(32usize);
    let mut s_seg = Shared::<[i32]>::new_slice(32usize);

    let doc_base = b_idx * t_len;
    let gate_base = b_idx * t_len * g_len;
    let kv_base = (b_idx * t_len * g_len + g_idx) * 64usize;
    let kv_stride = g_len * 64usize;
    let z_base = job * 2048usize;
    let s_base = job * 4096usize;
    let dd_base = job * 1024usize;

    if tid == 0usize {
        load_chunk_alpha_seg_din(
            alpha,
            doc_id,
            s_alpha.as_mut_slice(),
            s_seg.as_mut_slice(),
            s_din.as_mut_slice(),
            doc_base,
            gate_base,
            g_len,
            g_idx,
            t0,
            len,
        );
        for i in 0..32usize {
            if i < len {
                s_beta[i] = beta[gate_base + (t0 + i) * g_len + g_idx];
            } else {
                s_beta[i] = 0.0f32;
            }
        }
    }
    sync_cube();

    if s_seg[0usize] != 0i32 {
        if ty == 0usize && tx < len {
            d_beta[gate_base + (t0 + tx) * g_len + g_idx] = 0.0f32;
            dd_read[dd_base + tx * 32usize + tx] = 0.0f32;
        }
        terminate!();
    }

    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        s_z[idx] = z_in[z_base + idx];
    }
    sync_cube();

    let mut p_lo = Array::<f32>::new(4usize);
    let mut p_hi = Array::<f32>::new(4usize);
    #[unroll]
    for i_blk in 0usize..4usize {
        p_lo[i_blk] = 0.0f32;
        p_hi[i_blk] = 0.0f32;
    }

    #[unroll]
    for dk_half in 0usize..2usize {
        let dk_base = dk_half * 32usize;
        #[unroll]
        for dv_blk in 0usize..4usize {
            let dv_base = dv_blk * 16usize;
            let row_a = ty;
            let row_b = ty + 8usize;
            s_tile[row_a * 32usize + tx] =
                s_in[s_base + (dv_base + row_a) * 64usize + dk_base + tx];
            s_tile[row_b * 32usize + tx] =
                s_in[s_base + (dv_base + row_b) * 64usize + dk_base + tx];
            sync_cube();

            #[unroll]
            for i_blk in 0usize..4usize {
                let i = i_blk * 8usize + ty;
                if i < len && s_seg[i] == 0i32 {
                    let mut sum = 0.0f32;
                    let row_off = i * 64usize + dv_base;
                    #[unroll]
                    for rr in 0usize..16usize {
                        sum += s_z[row_off + rr] * s_tile[rr * 32usize + tx];
                    }
                    if comptime![dk_half == 0usize] {
                        p_lo[i_blk] += sum;
                    } else {
                        p_hi[i_blk] += sum;
                    }
                }
            }
            sync_cube();
        }
    }

    #[unroll]
    for i_blk in 0usize..4usize {
        let i = i_blk * 8usize + ty;
        let active = i < len && s_seg[i] == 0i32;
        if active {
            let scale = -s_beta[i] * s_din[i];
            let kv_off = kv_base + (t0 + i) * kv_stride;
            let k0 = dk[kv_off + tx] + scale * p_lo[i_blk];
            let k1 = dk[kv_off + tx + 32usize] + scale * p_hi[i_blk];
            dk[kv_off + tx] = k0;
            dk[kv_off + tx + 32usize] = k1;
        }
        let part = if active {
            let kv_off = kv_base + (t0 + i) * kv_stride;
            p_lo[i_blk] * k[kv_off + tx] + p_hi[i_blk] * k[kv_off + tx + 32usize]
        } else {
            0.0f32
        };
        let dot = reduce_wave32(part, s_red.as_mut_slice(), ty, tx, use_plane_ops);
        if tx == 0usize && i < len {
            let gate_off = gate_base + (t0 + i) * g_len + g_idx;
            if active {
                d_beta[gate_off] = -s_din[i] * dot;
                dd_read[dd_base + i * 32usize + i] = -s_beta[i] * dot;
            } else {
                d_beta[gate_off] = 0.0f32;
                dd_read[dd_base + i * 32usize + i] = 0.0f32;
            }
        }
    }
}

// ============================================================================
// Backward Kernel B5c: Triangular Matrix `L` Adjoint Terms (`dk`, `d_beta`, `dD`)
// ============================================================================

/// Computes `Lbar[i, j] = -dot(Z[i], U[j])` and `KK[i, j] = dot(K[i], K[j])` in packed
/// `s_pack[32 * 33]`, adds `L`-induced terms to `dk`, `d_beta`, and `dd_read`
/// (`CubeDim::new_2d(32, 8)`, 14.50 KiB LDS, 9 bindings, 0 atomics).
#[cube(launch_unchecked)]
fn deltanet_bwd_l_terms_kernel(
    k: &Tensor<f32>,
    alpha: &Tensor<f32>,
    beta: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    u_in: &Tensor<f32>,
    z_in: &Tensor<f32>,
    dk: &mut Tensor<f32>,
    d_beta: &mut Tensor<f32>,
    dd_read: &mut Tensor<f32>,
    b_len: usize,
    t_len: usize,
    g_len: usize,
    n_chunks: usize,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let total_jobs = b_len * g_len * n_chunks;
    if job >= total_jobs {
        terminate!();
    }

    let c = job % n_chunks;
    let bg = job / n_chunks;
    let b_idx = bg / g_len;
    let g_idx = bg % g_len;
    let t0 = c * 32usize;
    let rem = t_len - t0;
    let len = if rem < 32usize { rem } else { 32usize };
    if len <= 1usize {
        // Strictly lower triangle L is empty for length-1 chunks.
        terminate!();
    }

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;

    let mut s_buf = Shared::<[f32]>::new_slice(2048usize);
    let mut s_pack = Shared::<[f32]>::new_slice(1056usize);
    let mut s_tile = Shared::<[f32]>::new_slice(512usize);
    let mut s_alpha = Shared::<[f32]>::new_slice(32usize);
    let mut s_beta = Shared::<[f32]>::new_slice(32usize);
    let mut s_din = Shared::<[f32]>::new_slice(32usize);
    let mut s_seg = Shared::<[i32]>::new_slice(32usize);

    let doc_base = b_idx * t_len;
    let gate_base = b_idx * t_len * g_len;
    let kv_base = (b_idx * t_len * g_len + g_idx) * 64usize;
    let kv_stride = g_len * 64usize;
    let chunk_off = job * 2048usize;
    let dd_base = job * 1024usize;

    if tid == 0usize {
        load_chunk_alpha_seg_din(
            alpha,
            doc_id,
            s_alpha.as_mut_slice(),
            s_seg.as_mut_slice(),
            s_din.as_mut_slice(),
            doc_base,
            gate_base,
            g_len,
            g_idx,
            t0,
            len,
        );
        for i in 0..32usize {
            if i < len {
                s_beta[i] = beta[gate_base + (t0 + i) * g_len + g_idx];
            } else {
                s_beta[i] = 0.0f32;
            }
        }
    }

    // 1. Load Z into s_buf and compute Lbar[i, j] = -dot(Z[i], U[j]) into strict lower s_pack[i * 33 + j].
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        s_buf[idx] = z_in[chunk_off + idx];
    }
    sync_cube();

    let mut dots = Array::<f32>::new(4usize);
    #[unroll]
    for i_blk in 0usize..4usize {
        dots[i_blk] = 0.0f32;
    }

    let r0 = tid / 16usize;
    let c0 = tid % 16usize;
    let r1 = r0 + 16usize;
    let sw0 = c0 * 32usize + (r0 ^ c0);
    let sw1 = c0 * 32usize + (r1 ^ c0);

    #[unroll]
    for dv_blk in 0usize..4usize {
        let dv_base = dv_blk * 16usize;
        s_tile[sw0] = u_in[chunk_off + r0 * 64usize + dv_base + c0];
        s_tile[sw1] = u_in[chunk_off + r1 * 64usize + dv_base + c0];
        sync_cube();

        #[unroll]
        for i_blk in 0usize..4usize {
            let i = i_blk * 8usize + ty;
            if i < len && tx < i && s_seg[i] == s_seg[tx] {
                let mut acc = dots[i_blk];
                let row_off = i * 64usize + dv_base;
                #[unroll]
                for cc in 0usize..16usize {
                    acc += s_buf[row_off + cc] * s_tile[cc * 32usize + (tx ^ cc)];
                }
                dots[i_blk] = acc;
            }
        }
        sync_cube();
    }

    #[unroll]
    for i_blk in 0usize..4usize {
        let i = i_blk * 8usize + ty;
        if tx < i {
            s_pack[i * 33usize + tx] = if i < len && s_seg[i] == s_seg[tx] {
                -dots[i_blk]
            } else {
                0.0f32
            };
        }
    }
    sync_cube();

    // 2. Load K into s_buf and compute KK[i, j] = dot(K[i], K[j]) into strict upper s_pack[j * 33 + i + 1].
    #[unroll]
    for pass in 0usize..8usize {
        let idx = pass * 256usize + tid;
        let row = idx / 64usize;
        let col = idx % 64usize;
        s_buf[idx] = if row < len {
            k[kv_base + (t0 + row) * kv_stride + col]
        } else {
            0.0f32
        };
    }
    sync_cube();

    #[unroll]
    for i_blk in 0usize..4usize {
        dots[i_blk] = 0.0f32;
    }
    #[unroll]
    for dk_blk in 0usize..4usize {
        let dk_base = dk_blk * 16usize;
        s_tile[sw0] = s_buf[r0 * 64usize + dk_base + c0];
        s_tile[sw1] = s_buf[r1 * 64usize + dk_base + c0];
        sync_cube();

        #[unroll]
        for i_blk in 0usize..4usize {
            let i = i_blk * 8usize + ty;
            if i < len && tx < i && s_seg[i] == s_seg[tx] {
                let mut acc = dots[i_blk];
                let row_off = i * 64usize + dk_base;
                #[unroll]
                for cc in 0usize..16usize {
                    acc += s_buf[row_off + cc] * s_tile[cc * 32usize + (tx ^ cc)];
                }
                dots[i_blk] = acc;
            }
        }
        sync_cube();
    }
    #[unroll]
    for i_blk in 0usize..4usize {
        let i = i_blk * 8usize + ty;
        if tx < i {
            s_pack[tx * 33usize + (i + 1usize)] = if i < len && s_seg[i] == s_seg[tx] {
                dots[i_blk]
            } else {
                0.0f32
            };
        }
    }
    sync_cube();

    // 3. Per row `i` (32 threads `ty == 0`), update d_beta[i], dd_read[i, j], and replace
    //    lower s_pack[i * 33 + j] with G[i, j] = Lbar[i, j] * beta[i] * D[i, j].
    if ty == 0usize && tx < len {
        let i = tx;
        let seg_i = s_seg[i];
        let beta_i = s_beta[i];
        let mut p = 1.0f32;
        let mut active = true;
        let mut dbeta_acc = 0.0f32;
        for step in 0..i {
            let j = i - 1usize - step;
            if active && s_seg[j] == seg_i {
                p *= s_alpha[j + 1usize];
                let lbar = s_pack[i * 33usize + j];
                let kk = s_pack[j * 33usize + (i + 1usize)];
                dbeta_acc += lbar * p * kk;
                let dd_slot = dd_base + i * 32usize + j;
                let dd_new = dd_read[dd_slot] + lbar * beta_i * kk;
                dd_read[dd_slot] = dd_new;
                s_pack[i * 33usize + j] = lbar * beta_i * p;
            } else {
                active = false;
                s_pack[i * 33usize + j] = 0.0f32;
            }
        }
        let b_slot = gate_base + (t0 + i) * g_len + g_idx;
        let b_new = d_beta[b_slot] + dbeta_acc;
        d_beta[b_slot] = b_new;
    }
    sync_cube();

    // 4. Add dk^{(4)+(5)}[i, d] = sum_{j<i} G[i, j] * K[j, d] + sum_{m>i} G[m, i] * K[m, d].
    #[unroll]
    for i_blk in 0usize..4usize {
        let i = i_blk * 8usize + ty;
        if i < len {
            let mut k0 = 0.0f32;
            let mut k1 = 0.0f32;
            for j in 0..i {
                let g_ij = s_pack[i * 33usize + j];
                k0 += g_ij * s_buf[j * 64usize + tx];
                k1 += g_ij * s_buf[j * 64usize + tx + 32usize];
            }
            for m in (i + 1usize)..len {
                let g_mi = s_pack[m * 33usize + i];
                k0 += g_mi * s_buf[m * 64usize + tx];
                k1 += g_mi * s_buf[m * 64usize + tx + 32usize];
            }
            let kv_off = kv_base + (t0 + i) * kv_stride;
            let nk0 = dk[kv_off + tx] + k0;
            let nk1 = dk[kv_off + tx + 32usize] + k1;
            dk[kv_off + tx] = nk0;
            dk[kv_off + tx + 32usize] = nk1;
        }
    }
}

// ============================================================================
// Backward Kernel B5d: Final `dv`, `d_beta` Completion, and Division-Free `d_alpha`
// ============================================================================

/// Finalizes:
/// - `dv[b, t0 + i, g, d] = beta[i] * Z[bgc, i, d]`
/// - `d_beta[b, t0 + i, g] += dot(Z[bgc, i], V[b, t0 + i, g])`
/// - Exact division-free `d_alpha[b, t0 + r, g]` from total `dD` and total `d_din`
/// (`CubeDim::new_2d(32, 8)`, 9.63 KiB LDS, 10 bindings, 0 atomics).
#[cube(launch_unchecked)]
fn deltanet_bwd_alpha_dv_kernel(
    v: &Tensor<f32>,
    alpha: &Tensor<f32>,
    beta: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    z_in: &Tensor<f32>,
    dd_read: &Tensor<f32>,
    ddin_h: &Tensor<f32>,
    dv: &mut Tensor<f32>,
    d_beta: &mut Tensor<f32>,
    d_alpha: &mut Tensor<f32>,
    b_len: usize,
    t_len: usize,
    h_len: usize,
    g_len: usize,
    groups: usize,
    n_chunks: usize,
    #[comptime] use_plane_ops: bool,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let total_jobs = b_len * g_len * n_chunks;
    if job >= total_jobs {
        terminate!();
    }

    let c = job % n_chunks;
    let bg = job / n_chunks;
    let b_idx = bg / g_len;
    let g_idx = bg % g_len;
    let t0 = c * 32usize;
    let rem = t_len - t0;
    let len = if rem < 32usize { rem } else { 32usize };

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;

    let mut s_d = Shared::<[f32]>::new_slice(1024usize);
    let mut s_dd = Shared::<[f32]>::new_slice(1024usize);
    let mut s_red = Shared::<[f32]>::new_slice(256usize);
    let mut s_alpha = Shared::<[f32]>::new_slice(32usize);
    let mut s_beta = Shared::<[f32]>::new_slice(32usize);
    let mut s_din = Shared::<[f32]>::new_slice(32usize);
    let mut s_ddin = Shared::<[f32]>::new_slice(32usize);
    let mut s_seg = Shared::<[i32]>::new_slice(32usize);
    let mut s_rst = Shared::<[i32]>::new_slice(32usize);

    let doc_base = b_idx * t_len;
    let gate_base = b_idx * t_len * g_len;
    let kv_base = (b_idx * t_len * g_len + g_idx) * 64usize;
    let kv_stride = g_len * 64usize;
    let z_base = job * 2048usize;
    let dd_base = job * 1024usize;

    if tid == 0usize {
        let mut prev_doc = doc_id[doc_base];
        if t0 > 0usize {
            prev_doc = doc_id[doc_base + t0 - 1usize];
        }
        let mut cur_seg = 0i32;
        let mut cur_din = 1.0f32;
        for i in 0..32usize {
            if i < len {
                let pos = t0 + i;
                let a_i = alpha[gate_base + pos * g_len + g_idx];
                let b_i = beta[gate_base + pos * g_len + g_idx];
                let cur_doc = doc_id[doc_base + pos];
                let is_rst = pos == 0usize || cur_doc != prev_doc;
                if is_rst {
                    cur_seg += 1i32;
                    cur_din = 0.0f32;
                } else if cur_seg == 0i32 {
                    cur_din *= a_i;
                }
                s_alpha[i] = a_i;
                s_beta[i] = b_i;
                s_seg[i] = cur_seg;
                s_din[i] = cur_din;
                s_rst[i] = if is_rst { 1i32 } else { 0i32 };
                prev_doc = cur_doc;
            } else {
                s_alpha[i] = 0.0f32;
                s_beta[i] = 0.0f32;
                s_seg[i] = -1i32;
                s_din[i] = 0.0f32;
                s_rst[i] = 1i32;
            }
        }
    }

    // Load total dd_read (strict lower = dD, diag = ddin_z, [0, 1] = <dS_out, S_in>).
    #[unroll]
    for pass in 0usize..4usize {
        let idx = pass * 256usize + tid;
        s_dd[idx] = dd_read[dd_base + idx];
    }
    sync_cube();

    // 1. Write final dv = beta * Z and add dot(Z[i], V[i]) to d_beta[i].
    #[unroll]
    for i_blk in 0usize..4usize {
        let i = i_blk * 8usize + ty;
        let part = if i < len {
            let z0 = z_in[z_base + i * 64usize + tx];
            let z1 = z_in[z_base + i * 64usize + tx + 32usize];
            let bi = s_beta[i];
            let kv_off = kv_base + (t0 + i) * kv_stride;
            dv[kv_off + tx] = bi * z0;
            dv[kv_off + tx + 32usize] = bi * z1;
            z0 * v[kv_off + tx] + z1 * v[kv_off + tx + 32usize]
        } else {
            0.0f32
        };
        let dot = reduce_wave32(part, s_red.as_mut_slice(), ty, tx, use_plane_ops);
        if tx == 0usize && i < len {
            let b_slot = gate_base + (t0 + i) * g_len + g_idx;
            let b_new = d_beta[b_slot] + dot;
            d_beta[b_slot] = b_new;
        }
    }

    // 2. Build full D[i, j] (including diagonal 1.0) in s_d and total s_ddin[0..len].
    fill_chunk_d_lower(
        s_alpha.as_slice(),
        s_seg.as_slice(),
        s_d.as_mut_slice(),
        len,
        ty,
        tx,
        true,
    );
    if ty == 1usize {
        let i = tx;
        if i < len && s_seg[i] == 0i32 {
            let mut tot = s_dd[i * 32usize + i];
            for gh in 0..groups {
                let h_idx = g_idx * groups + gh;
                let bhc = (b_idx * h_len + h_idx) * n_chunks + c;
                tot += ddin_h[bhc * 32usize + i];
            }
            if i + 1usize == len {
                tot += s_dd[1usize];
            }
            s_ddin[i] = tot;
        } else {
            s_ddin[i] = 0.0f32;
        }
    }
    sync_cube();

    // 3. Exact division-free d_alpha[b, t0 + r, g] (32 threads in parallel, ty == 0).
    if ty == 0usize && tx < len {
        let r = tx;
        let out_slot = gate_base + (t0 + r) * g_len + g_idx;
        if s_rst[r] != 0i32 {
            d_alpha[out_slot] = 0.0f32;
        } else {
            let seg_r = s_seg[r];
            let mut acc = 0.0f32;
            if seg_r == 0i32 {
                let p_in = if r == 0usize {
                    1.0f32
                } else {
                    s_din[r - 1usize]
                };
                let mut s1 = 0.0f32;
                for i in r..len {
                    if s_seg[i] == 0i32 {
                        s1 += s_ddin[i] * s_d[i * 32usize + r];
                    }
                }
                acc += p_in * s1;
            }
            if r > 0usize {
                let mut s2 = 0.0f32;
                let rm1_row = (r - 1usize) * 32usize;
                for i in r..len {
                    if s_seg[i] == seg_r {
                        let d_ir = s_d[i * 32usize + r];
                        let dd_row = i * 32usize;
                        let mut inner = 0.0f32;
                        for j in 0..r {
                            if s_seg[j] == seg_r {
                                inner += s_dd[dd_row + j] * s_d[rm1_row + j];
                            }
                        }
                        s2 += d_ir * inner;
                    }
                }
                acc += s2;
            }
            d_alpha[out_slot] = acc;
        }
    }
}

// ============================================================================
// Burn 0.22.1 Backend Extension, Fusion Metadata & Autodiff (`Backward<B, 5>`)
// ============================================================================

fn deltanet_fwd_raw_meta(
    q: &TensorSpec,
    k: &TensorSpec,
    _v: &TensorSpec,
    _alpha: &TensorSpec,
    _beta: &TensorSpec,
    _doc_id: &TensorSpec,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    let b = q.shape[0];
    let t = q.shape[1];
    let g = k.shape[2];
    let n_chunks = t.div_ceil(CHUNK);
    let s_in = TensorSpec::new(Shape::new([b, g, n_chunks, HD, HD]), q.dtype);
    let u = TensorSpec::new(Shape::new([b, g, n_chunks, CHUNK, HD]), q.dtype);
    (q.clone(), s_in, u)
}

fn deltanet_bwd_meta(
    _do_: &TensorSpec,
    q: &TensorSpec,
    k: &TensorSpec,
    v: &TensorSpec,
    alpha: &TensorSpec,
    beta: &TensorSpec,
    _s_in: &TensorSpec,
    _u: &TensorSpec,
    _doc_id: &TensorSpec,
) -> (TensorSpec, TensorSpec, TensorSpec, TensorSpec, TensorSpec) {
    (q.clone(), k.clone(), v.clone(), alpha.clone(), beta.clone())
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraDeltaNetExt: Backend {
    #[fusion(dtype = q, shape = q)]
    fn deltanet_bshd_fwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        doc_id: IntTensor<Self>,
    ) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraDeltaNetRawExt: Backend {
    #[fusion(meta = deltanet_fwd_raw_meta)]
    fn deltanet_bshd_fwd_raw(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        doc_id: IntTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = deltanet_bwd_meta)]
    fn deltanet_bshd_bwd(
        do_: FloatTensor<Self>,
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        s_in: FloatTensor<Self>,
        u: FloatTensor<Self>,
        doc_id: IntTensor<Self>,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );
}

#[derive(Debug)]
struct DeltaNetGrad;

impl<B: KoraDeltaNetRawExt> Backward<B, 5> for DeltaNetGrad {
    type State = ([NodeId; 5], FloatTensor<B>, FloatTensor<B>, IntTensor<B>);

    fn backward(
        self,
        ops: Ops<Self::State, 5>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let do_ = grads.consume::<B>(&ops.node);
        let (ids, s_in, u, doc_id) = ops.state;
        let q = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[0]);
        let k = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[1]);
        let v = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[2]);
        let alpha = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[3]);
        let beta = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[4]);

        let (dq, dk, dv, d_alpha, d_beta) =
            B::deltanet_bshd_bwd(do_, q, k, v, alpha, beta, s_in, u, doc_id);
        let d_all = [dq, dk, dv, d_alpha, d_beta];
        for (parent, grad) in ops.parents.into_iter().zip(d_all) {
            if let Some(node) = parent {
                grads.register::<B>(node.id, grad);
            }
        }
    }
}

impl<B: KoraDeltaNetRawExt, C: CheckpointStrategy> KoraDeltaNetExt for Autodiff<B, C> {
    fn deltanet_bshd_fwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        alpha: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        doc_id: IntTensor<Self>,
    ) -> FloatTensor<Self> {
        let prep = <DeltaNetGrad as Backward<B, 5>>::prepare::<C>(
            DeltaNetGrad,
            [q.node(), k.node(), v.node(), alpha.node(), beta.node()],
        )
        .compute_bound()
        .stateful();
        match prep {
            OpsKind::Tracked(mut op) => {
                let ids = [
                    op.checkpoint(&q),
                    op.checkpoint(&k),
                    op.checkpoint(&v),
                    op.checkpoint(&alpha),
                    op.checkpoint(&beta),
                ];
                let (out, s_in, u) = B::deltanet_bshd_fwd_raw(
                    q.into_primitive(),
                    k.into_primitive(),
                    v.into_primitive(),
                    alpha.into_primitive(),
                    beta.into_primitive(),
                    doc_id.clone(),
                );
                op.finish((ids, s_in, u, doc_id), out)
            }
            OpsKind::UnTracked(op) => {
                let (out, _s_in, _u) = B::deltanet_bshd_fwd_raw(
                    q.into_primitive(),
                    k.into_primitive(),
                    v.into_primitive(),
                    alpha.into_primitive(),
                    beta.into_primitive(),
                    doc_id,
                );
                op.finish(out)
            }
        }
    }
}

impl KoraDeltaNetExt for CubeBackend {
    fn deltanet_bshd_fwd(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        alpha: CubeTensor,
        beta: CubeTensor,
        doc_id: CubeTensor,
    ) -> CubeTensor {
        <Self as KoraDeltaNetRawExt>::deltanet_bshd_fwd_raw(q, k, v, alpha, beta, doc_id).0
    }
}

impl KoraDeltaNetRawExt for CubeBackend {
    fn deltanet_bshd_fwd_raw(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        alpha: CubeTensor,
        beta: CubeTensor,
        doc_id: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let q = into_contiguous(q);
        let k = into_contiguous(k);
        let v = into_contiguous(v);
        let alpha = into_contiguous(alpha);
        let beta = into_contiguous(beta);
        let doc_id = into_contiguous(doc_id);

        let [b, t, h, hd] = q.meta.shape.dims::<4>();
        let [bk, tk, g, hdk] = k.meta.shape.dims::<4>();
        let [bv, tv, gv, hdv] = v.meta.shape.dims::<4>();
        assert_eq!(hd, HD, "deltanet_bshd_fwd_raw requires head_dim == 64");
        assert_eq!((bk, tk, hdk), (b, t, hd));
        assert_eq!((bv, tv, gv, hdv), (b, t, g, hd));
        assert_eq!(alpha.meta.shape.dims::<3>(), [b, t, g]);
        assert_eq!(beta.meta.shape.dims::<3>(), [b, t, g]);
        assert_eq!(doc_id.meta.shape.dims::<1>(), [b * t]);
        assert!(b >= 1 && t >= 1 && g >= 1 && h >= g && h.is_multiple_of(g));
        assert_eq!(
            (
                q.dtype,
                k.dtype,
                v.dtype,
                alpha.dtype,
                beta.dtype,
                doc_id.dtype
            ),
            (
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::I32
            )
        );

        let groups = h / g;
        let n_chunks = t.div_ceil(CHUNK);
        assert!(
            b.checked_mul(g)
                .and_then(|bg| bg.checked_mul(n_chunks))
                .and_then(|bgc| bgc.checked_mul(HD * HD))
                .is_some_and(|n| n <= u32::MAX as usize),
            "deltanet_bshd_fwd_raw: state buffer exceeds 32-bit addressing"
        );
        assert!(
            b.checked_mul(t)
                .and_then(|bt| bt.checked_mul(h))
                .and_then(|bth| bth.checked_mul(HD))
                .is_some_and(|n| n <= u32::MAX as usize),
            "deltanet_bshd_fwd_raw: output buffer exceeds 32-bit addressing"
        );

        let w_buf = alloc_f32(&q, Shape::new([b, g, n_chunks, CHUNK, HD]));
        let u0_buf = alloc_f32(&q, Shape::new([b, g, n_chunks, CHUNK, HD]));
        let s_in = alloc_f32(&q, Shape::new([b, g, n_chunks, HD, HD]));
        let u_buf = alloc_f32(&q, Shape::new([b, g, n_chunks, CHUNK, HD]));
        let out = alloc_f32(&q, Shape::new([b, t, h, HD]));

        let use_plane_ops = supports_plane_reduce32(&q.client);
        let wg_dim = CubeDim::new_2d(32, 8);

        // SAFETY: all input/output buffers are contiguous F32/I32 with exact validated shapes,
        // HD == 64, and all three kernels execute sequentially on the same client stream.
        unsafe {
            deltanet_fwd_wy_prep_kernel::launch_unchecked(
                &q.client,
                grid_1d(b * g * n_chunks),
                wg_dim,
                k.clone().into_tensor_arg(),
                v.into_tensor_arg(),
                alpha.clone().into_tensor_arg(),
                beta.into_tensor_arg(),
                doc_id.clone().into_tensor_arg(),
                w_buf.clone().into_tensor_arg(),
                u0_buf.clone().into_tensor_arg(),
                b,
                t,
                g,
                n_chunks,
            );
            deltanet_fwd_state_scan_kernel::launch_unchecked(
                &q.client,
                grid_1d(b * g * 8),
                wg_dim,
                k.clone().into_tensor_arg(),
                alpha.clone().into_tensor_arg(),
                doc_id.clone().into_tensor_arg(),
                w_buf.into_tensor_arg(),
                u0_buf.into_tensor_arg(),
                s_in.clone().into_tensor_arg(),
                u_buf.clone().into_tensor_arg(),
                b,
                t,
                g,
                n_chunks,
                use_plane_ops,
            );
            deltanet_fwd_out_kernel::launch_unchecked(
                &q.client,
                grid_1d(b * h * n_chunks),
                wg_dim,
                q.clone().into_tensor_arg(),
                k.into_tensor_arg(),
                alpha.into_tensor_arg(),
                doc_id.into_tensor_arg(),
                s_in.clone().into_tensor_arg(),
                u_buf.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                b,
                t,
                h,
                g,
                groups,
                n_chunks,
            );
        }

        (out, s_in, u_buf)
    }

    fn deltanet_bshd_bwd(
        do_: CubeTensor,
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        alpha: CubeTensor,
        beta: CubeTensor,
        s_in: CubeTensor,
        u: CubeTensor,
        doc_id: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        let do_ = into_contiguous(do_);
        let q = into_contiguous(q);
        let k = into_contiguous(k);
        let v = into_contiguous(v);
        let alpha = into_contiguous(alpha);
        let beta = into_contiguous(beta);
        let s_in = into_contiguous(s_in);
        let u = into_contiguous(u);
        let doc_id = into_contiguous(doc_id);

        let [b, t, h, hd] = q.meta.shape.dims::<4>();
        let [bk, tk, g, hdk] = k.meta.shape.dims::<4>();
        let [bv, tv, gv, hdv] = v.meta.shape.dims::<4>();
        assert_eq!(hd, HD, "deltanet_bshd_bwd requires head_dim == 64");
        assert_eq!(do_.meta.shape.dims::<4>(), [b, t, h, hd]);
        assert_eq!((bk, tk, hdk), (b, t, hd));
        assert_eq!((bv, tv, gv, hdv), (b, t, g, hd));
        assert_eq!(alpha.meta.shape.dims::<3>(), [b, t, g]);
        assert_eq!(beta.meta.shape.dims::<3>(), [b, t, g]);
        assert_eq!(doc_id.meta.shape.dims::<1>(), [b * t]);
        assert!(b >= 1 && t >= 1 && g >= 1 && h >= g && h.is_multiple_of(g));

        let groups = h / g;
        let n_chunks = t.div_ceil(CHUNK);
        assert_eq!(s_in.meta.shape.dims::<5>(), [b, g, n_chunks, HD, HD]);
        assert_eq!(u.meta.shape.dims::<5>(), [b, g, n_chunks, CHUNK, HD]);
        assert_eq!(
            (
                do_.dtype,
                q.dtype,
                k.dtype,
                v.dtype,
                alpha.dtype,
                beta.dtype,
                s_in.dtype,
                u.dtype,
                doc_id.dtype
            ),
            (
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::I32
            )
        );

        let dq = alloc_f32(&q, Shape::new([b, t, h, HD]));
        let dk = alloc_f32(&k, Shape::new([b, t, g, HD]));
        let dv = alloc_f32(&v, Shape::new([b, t, g, HD]));
        let d_alpha = alloc_f32(&alpha, Shape::new([b, t, g]));
        let d_beta = alloc_f32(&beta, Shape::new([b, t, g]));

        let ddin_h = alloc_f32(&q, Shape::new([b, h, n_chunks, CHUNK]));
        let du_read = alloc_f32(&q, Shape::new([b, g, n_chunks, CHUNK, HD]));
        let dd_read = alloc_f32(&q, Shape::new([b, g, n_chunks, CHUNK, CHUNK]));
        let ds_read = alloc_f32(&q, Shape::new([b, g, n_chunks, HD, HD]));
        let z0_buf = alloc_f32(&q, Shape::new([b, g, n_chunks, CHUNK, HD]));
        let y_buf = alloc_f32(&q, Shape::new([b, g, n_chunks, CHUNK, HD]));
        let ds_out = alloc_f32(&q, Shape::new([b, g, n_chunks, HD, HD]));
        let z_buf = alloc_f32(&q, Shape::new([b, g, n_chunks, CHUNK, HD]));

        let use_plane_ops = supports_plane_reduce32(&q.client);
        let wg_dim = CubeDim::new_2d(32, 8);

        // SAFETY: all input/workspace/output buffers are contiguous F32/I32 with exact shapes,
        // HD == 64, <= 10 storage bindings per dispatch, and ordered launches on one stream.
        unsafe {
            deltanet_bwd_dq_kernel::launch_unchecked(
                &q.client,
                grid_1d(b * h * n_chunks),
                wg_dim,
                do_.clone().into_tensor_arg(),
                q.clone().into_tensor_arg(),
                k.clone().into_tensor_arg(),
                alpha.clone().into_tensor_arg(),
                doc_id.clone().into_tensor_arg(),
                s_in.clone().into_tensor_arg(),
                u.clone().into_tensor_arg(),
                dq.clone().into_tensor_arg(),
                ddin_h.clone().into_tensor_arg(),
                b,
                t,
                h,
                g,
                groups,
                n_chunks,
                use_plane_ops,
            );
            deltanet_bwd_readout_grp_kernel::launch_unchecked(
                &q.client,
                grid_1d(b * g * n_chunks),
                wg_dim,
                do_.clone().into_tensor_arg(),
                q.clone().into_tensor_arg(),
                k.clone().into_tensor_arg(),
                alpha.clone().into_tensor_arg(),
                doc_id.clone().into_tensor_arg(),
                u.clone().into_tensor_arg(),
                du_read.clone().into_tensor_arg(),
                dk.clone().into_tensor_arg(),
                dd_read.clone().into_tensor_arg(),
                b,
                t,
                h,
                g,
                groups,
                n_chunks,
            );
            deltanet_bwd_ds_read_kernel::launch_unchecked(
                &q.client,
                grid_1d(b * g * n_chunks * 2),
                wg_dim,
                do_.into_tensor_arg(),
                q.clone().into_tensor_arg(),
                alpha.clone().into_tensor_arg(),
                doc_id.clone().into_tensor_arg(),
                ds_read.clone().into_tensor_arg(),
                b,
                t,
                h,
                g,
                groups,
                n_chunks,
            );
            deltanet_bwd_wy_prep_kernel::launch_unchecked(
                &q.client,
                grid_1d(b * g * n_chunks),
                wg_dim,
                k.clone().into_tensor_arg(),
                alpha.clone().into_tensor_arg(),
                beta.clone().into_tensor_arg(),
                doc_id.clone().into_tensor_arg(),
                du_read.into_tensor_arg(),
                z0_buf.clone().into_tensor_arg(),
                y_buf.clone().into_tensor_arg(),
                b,
                t,
                g,
                n_chunks,
            );
            deltanet_bwd_state_scan_kernel::launch_unchecked(
                &q.client,
                grid_1d(b * g * 8),
                wg_dim,
                k.clone().into_tensor_arg(),
                alpha.clone().into_tensor_arg(),
                beta.clone().into_tensor_arg(),
                doc_id.clone().into_tensor_arg(),
                z0_buf.into_tensor_arg(),
                y_buf.into_tensor_arg(),
                ds_read.into_tensor_arg(),
                ds_out.clone().into_tensor_arg(),
                z_buf.clone().into_tensor_arg(),
                b,
                t,
                g,
                n_chunks,
                use_plane_ops,
            );
            deltanet_bwd_dsout_terms_kernel::launch_unchecked(
                &q.client,
                grid_1d(b * g * n_chunks),
                wg_dim,
                k.clone().into_tensor_arg(),
                alpha.clone().into_tensor_arg(),
                doc_id.clone().into_tensor_arg(),
                u.clone().into_tensor_arg(),
                ds_out.into_tensor_arg(),
                s_in.clone().into_tensor_arg(),
                dk.clone().into_tensor_arg(),
                dd_read.clone().into_tensor_arg(),
                b,
                t,
                g,
                n_chunks,
                use_plane_ops,
            );
            deltanet_bwd_sin_z_kernel::launch_unchecked(
                &q.client,
                grid_1d(b * g * n_chunks),
                wg_dim,
                k.clone().into_tensor_arg(),
                alpha.clone().into_tensor_arg(),
                beta.clone().into_tensor_arg(),
                doc_id.clone().into_tensor_arg(),
                s_in.into_tensor_arg(),
                z_buf.clone().into_tensor_arg(),
                dk.clone().into_tensor_arg(),
                d_beta.clone().into_tensor_arg(),
                dd_read.clone().into_tensor_arg(),
                b,
                t,
                g,
                n_chunks,
                use_plane_ops,
            );
            deltanet_bwd_l_terms_kernel::launch_unchecked(
                &q.client,
                grid_1d(b * g * n_chunks),
                wg_dim,
                k.into_tensor_arg(),
                alpha.clone().into_tensor_arg(),
                beta.clone().into_tensor_arg(),
                doc_id.clone().into_tensor_arg(),
                u.into_tensor_arg(),
                z_buf.clone().into_tensor_arg(),
                dk.clone().into_tensor_arg(),
                d_beta.clone().into_tensor_arg(),
                dd_read.clone().into_tensor_arg(),
                b,
                t,
                g,
                n_chunks,
            );
            deltanet_bwd_alpha_dv_kernel::launch_unchecked(
                &q.client,
                grid_1d(b * g * n_chunks),
                wg_dim,
                v.into_tensor_arg(),
                alpha.into_tensor_arg(),
                beta.into_tensor_arg(),
                doc_id.into_tensor_arg(),
                z_buf.into_tensor_arg(),
                dd_read.into_tensor_arg(),
                ddin_h.into_tensor_arg(),
                dv.clone().into_tensor_arg(),
                d_beta.clone().into_tensor_arg(),
                d_alpha.clone().into_tensor_arg(),
                b,
                t,
                h,
                g,
                groups,
                n_chunks,
                use_plane_ops,
            );
        }

        (dq, dk, dv, d_alpha, d_beta)
    }
}

// ============================================================================
// Public API: Single-Step Decode Helper, Exact Sequential Reference & GPU Entry
// ============================================================================

/// Exact single-token recurrent Grouped Gated DeltaNet step for KV-cache decoding and
/// step-by-step reference evaluation.
///
/// Shapes (all FP32, `H % G == 0`):
/// - `state`: `[B, G, D, D]` (`S[b, g, dv, dk]`, pre-reset by caller on BOS)
/// - `q`: `[B, H, D]` (already L2-normalized per query head)
/// - `k`: `[B, G, D]` (already L2-normalized per KV group)
/// - `v`: `[B, G, D]` (V4-mixed value vectors)
/// - `alpha`: `[B, G]` (decay gate; caller zeros on reset)
/// - `beta`: `[B, G]` (write strength)
/// - Returns `(out [B, H, D], next_state [B, G, D, D])`
pub fn gated_deltanet_recurrent_step(
    state: BT<4>,
    q: BT<3>,
    k: BT<3>,
    v: BT<3>,
    alpha: BT<2>,
    beta: BT<2>,
) -> (BT<3>, BT<4>) {
    let [b, g, hd, hd2] = state.dims();
    let [bq, h, hdq] = q.dims();
    assert_eq!(
        hd, hd2,
        "gated_deltanet_recurrent_step: state must be square"
    );
    assert_eq!((bq, hdq), (b, hd));
    assert_eq!(k.dims(), [b, g, hd]);
    assert_eq!(v.dims(), [b, g, hd]);
    assert_eq!(alpha.dims(), [b, g]);
    assert_eq!(beta.dims(), [b, g]);
    assert!(b >= 1 && g >= 1 && h >= g && h.is_multiple_of(g));
    let groups = h / g;

    let s_prev = state * alpha.reshape([b, g, 1, 1]);
    let k_col = k.clone().unsqueeze_dim::<4>(3);
    let pred_v = s_prev.clone().matmul(k_col).squeeze_dim::<3>(3);
    let u_t = (v - pred_v) * beta.unsqueeze_dim::<3>(2);
    let next_state = s_prev + u_t.unsqueeze_dim::<4>(3).matmul(k.unsqueeze_dim::<4>(2));

    let q_t = q.reshape([b, g, groups, hd]).swap_dims(2, 3);
    let out = next_state
        .clone()
        .matmul(q_t)
        .swap_dims(2, 3)
        .reshape([b, h, hd]);
    (out, next_state)
}

/// Exact sequential Burn reference for Grouped Gated DeltaNet in native BSHD `[B, T, H, D]`
/// layout with exact document-causal multi-BOS resets.
///
/// Works on any Burn device (including Flex CPU and Autodiff) and serves both as the non-Cube
/// fallback for [`gated_deltanet_bshd_cube`] and as the independent autodiff oracle in
/// [`verify_deltanet_cube_parity`].
pub fn gated_deltanet_step_ref(
    q: BT<4>,
    k: BT<4>,
    v: BT<4>,
    alpha: BT<3>,
    beta: BT<3>,
    doc_id: &BT<1, Int>,
) -> BT<4> {
    let [b, t, h, hd] = q.dims();
    let [bk, tk, g, hdk] = k.dims();
    let [bv, tv, gv, hdv] = v.dims();
    assert_eq!((bk, tk, hdk), (b, t, hd));
    assert_eq!((bv, tv, gv, hdv), (b, t, g, hd));
    assert_eq!(alpha.dims(), [b, t, g]);
    assert_eq!(beta.dims(), [b, t, g]);
    assert!(b >= 1 && t >= 1 && g >= 1 && h >= g && h.is_multiple_of(g));
    assert_eq!(doc_id.dims(), [b * t]);

    let dev = q.device();
    let doc_2d = doc_id.clone().reshape([b, t]);
    let mut state = BT::<4>::zeros([b, g, hd, hd], &dev);
    let mut outs = Vec::with_capacity(t);

    for pos in 0..t {
        let q_t = q
            .clone()
            .slice([0..b, pos..pos + 1, 0..h, 0..hd])
            .squeeze_dim::<3>(1);
        let k_t = k
            .clone()
            .slice([0..b, pos..pos + 1, 0..g, 0..hd])
            .squeeze_dim::<3>(1);
        let v_t = v
            .clone()
            .slice([0..b, pos..pos + 1, 0..g, 0..hd])
            .squeeze_dim::<3>(1);
        let a_t = alpha
            .clone()
            .slice([0..b, pos..pos + 1, 0..g])
            .squeeze_dim::<2>(1);
        let b_t = beta
            .clone()
            .slice([0..b, pos..pos + 1, 0..g])
            .squeeze_dim::<2>(1);

        let cur_doc = doc_2d.clone().slice([0..b, pos..pos + 1]);
        let is_reset = if pos == 0 {
            // Always reset at pos == 0 while keeping `alpha` attached with exact zero gradient.
            cur_doc.clone().equal(cur_doc)
        } else {
            let prev_doc = doc_2d.clone().slice([0..b, pos - 1..pos]);
            cur_doc.not_equal(prev_doc)
        };
        let reset_4d = is_reset
            .clone()
            .reshape([b, 1, 1, 1])
            .expand([b, g, hd, hd]);
        let reset_2d = is_reset.reshape([b, 1]).expand([b, g]);
        let state_clean = state.mask_fill(reset_4d, 0.0f32);
        let alpha_clean = a_t.mask_fill(reset_2d, 0.0f32);

        let (out_t, next_state) =
            gated_deltanet_recurrent_step(state_clean, q_t, k_t, v_t, alpha_clean, b_t);
        state = next_state;
        outs.push(out_t.unsqueeze_dim::<4>(1));
    }

    BT::cat(outs, 1)
}

/// Fused Chunked Parallel WY Grouped Gated DeltaNet in native BSHD `[B, T, H, 64]` layout on
/// CubeCL GPU backends with exact analytic `Backward<B, 5>` (`dq, dk, dv, d_alpha, d_beta`).
///
/// Shapes (all FP32 except `doc_id` which is `I32`, `head_dim == 64`, `H % G == 0`):
/// - `q`: `[B, T, H, 64]` (already L2-normalized per query head by caller)
/// - `k`: `[B, T, G, 64]` (already L2-normalized per KV group by caller)
/// - `v`: `[B, T, G, 64]` (V4-mixed value vectors)
/// - `alpha`: `[B, T, G]` (decay gate in `(0, 1)`)
/// - `beta`: `[B, T, G]` (write strength in `(0, 1)`)
/// - `doc_id`: `[B * T]` (`I32`, monotonically non-decreasing per batch row)
/// - `amp`: retained for API symmetry with `flash_gqa_bshd_cube`; all state, decay, WY triangular
///   solves, and backward state adjoints run strictly in FP32 for exact numerical stability.
///
/// Falls back to [`gated_deltanet_step_ref`] on Flex CPU or when `head_dim != 64`.
pub fn gated_deltanet_bshd_cube(
    q: BT<4>,
    k: BT<4>,
    v: BT<4>,
    alpha: BT<3>,
    beta: BT<3>,
    doc_id: &BT<1, Int>,
    amp: AmpPrecision,
) -> BT<4> {
    let _ = amp;
    let [b, t, h, hd] = q.dims();
    let [bk, tk, g, hdk] = k.dims();
    let [bv, tv, gv, hdv] = v.dims();
    assert_eq!((bk, tk, hdk), (b, t, hd));
    assert_eq!((bv, tv, gv, hdv), (b, t, g, hd));
    assert_eq!(alpha.dims(), [b, t, g]);
    assert_eq!(beta.dims(), [b, t, g]);
    assert!(b >= 1 && t >= 1 && g >= 1 && h >= g && h.is_multiple_of(g));
    assert_eq!(doc_id.dims(), [b * t]);

    let can_cube = hd == HD
        && q.dtype() == DType::F32
        && k.dtype() == DType::F32
        && v.dtype() == DType::F32
        && alpha.dtype() == DType::F32
        && beta.dtype() == DType::F32
        && doc_id.dtype() == DType::I32
        && supports_deltanet_cube(&q.device());

    if !can_cube {
        return gated_deltanet_step_ref(q, k, v, alpha, beta, doc_id);
    }

    let out = <Dispatch as KoraDeltaNetExt>::deltanet_bshd_fwd(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        alpha.into_dispatch(),
        beta.into_dispatch(),
        doc_id.clone().into_dispatch(),
    );
    BT::from_dispatch(out)
}

// ============================================================================
// Live GPU vs Flex-CPU Parity & Cross-BOS Isolation Verifier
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

fn l2_normalize_rows(data: &mut [f32], row_dim: usize) {
    for chunk in data.chunks_exact_mut(row_dim) {
        let norm_sq: f32 = chunk.iter().map(|&x| x * x).sum();
        let inv = 1.0 / norm_sq.sqrt().max(1.0e-6);
        for x in chunk.iter_mut() {
            *x *= inv;
        }
    }
}

fn make_gate_vec(seed: u64, len: usize, lo: f32, hi: f32) -> Vec<f32> {
    splitmix_f32(seed, len, 1.0)
        .into_iter()
        .map(|u| lo + (u * 0.5 + 0.5) * (hi - lo))
        .collect()
}

fn build_docs(b: usize, t: usize, bos_positions: &[&[usize]]) -> Vec<i32> {
    let mut docs = vec![0i32; b * t];
    for batch in 0..b {
        let mut cur = 0i32;
        let bos_list = bos_positions[batch];
        for pos in 0..t {
            if bos_list.contains(&pos) {
                cur += 1;
            }
            docs[batch * t + pos] = cur;
        }
    }
    docs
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

/// Live Vulkan GPU vs Flex-CPU parity verifier for [`gated_deltanet_bshd_cube`].
///
/// Validates forward output and all 5 analytic gradients (`dq, dk, dv, d_alpha, d_beta`) on:
/// 1. `arena_137`: `B=2, T=137, H=4, G=2, D=64` (mid-chunk, chunk-boundary, consecutive BOS)
/// 2. `flagship_192`: `B=1, T=192, H=12, G=4, D=64` (multi-BOS)
/// 3. `single_tok_1`: `B=2, T=1, H=4, G=2, D=64`
/// 4. `long_doc_512`: `B=1, T=512, H=4, G=2, D=64` (1 long doc + 1 reset)
/// 5. Cross-BOS isolation check (`0.00e0` diff in outputs and all 5 gradients when prefix
///    before BOS is perturbed).
pub fn verify_deltanet_cube_parity(gpu: &Device) -> Result<String, String> {
    if !supports_deltanet_cube(gpu) {
        return Err(
            "verify_deltanet_cube_parity requires a CubeCL GPU device (e.g. vulkan)".into(),
        );
    }

    let cpu = Device::flex().autodiff();
    let gpu_ad = gpu.clone().without_autodiff().autodiff();

    let arena_b0: &[usize] = &[0, 1, 19, 31, 32, 63, 64, 65, 97, 128, 136];
    let arena_b1: &[usize] = &[0, 5, 50, 51, 100];
    let flagship_b0: &[usize] = &[0, 17, 32, 33, 64, 111, 160, 191];
    let single_b0: &[usize] = &[0];
    let single_b1: &[usize] = &[0];
    let long_b0: &[usize] = &[0, 317];

    type ParityCase<'a> = (&'a str, usize, usize, usize, usize, &'a [&'a [usize]]);
    let cases: [ParityCase<'_>; 4] = [
        ("arena_137", 2, 137, 4, 2, &[arena_b0, arena_b1]),
        ("flagship_192", 1, 192, 12, 4, &[flagship_b0]),
        ("single_tok_1", 2, 1, 4, 2, &[single_b0, single_b1]),
        ("long_doc_512", 1, 512, 4, 2, &[long_b0]),
    ];

    let mut worst_out = 0.0f32;
    let mut worst_grad = 0.0f32;

    for (case_idx, &(label, b, t, h, g, bos_lists)) in cases.iter().enumerate() {
        let seed = (case_idx as u64 + 1) * 1009;
        let docs = build_docs(b, t, bos_lists);
        let mut q_vals = splitmix_f32(seed + 1, b * t * h * HD, 1.0);
        let mut k_vals = splitmix_f32(seed + 2, b * t * g * HD, 1.0);
        l2_normalize_rows(&mut q_vals, HD);
        l2_normalize_rows(&mut k_vals, HD);
        let v_vals = splitmix_f32(seed + 3, b * t * g * HD, 0.5);
        let mut a_vals = make_gate_vec(seed + 4, b * t * g, 0.15, 0.98);
        if t >= 3 {
            a_vals[g] = 0.0; // Exercise exact alpha == 0.0 division-free derivative.
            a_vals[2 * g] = 1.0;
        }
        let b_vals = make_gate_vec(seed + 5, b * t * g, 0.05, 0.90);
        let do_vals = splitmix_f32(seed + 6, b * t * h * HD, 0.5);

        // Flex CPU sequential Burn autograd oracle.
        let doc_cpu = BT::<1, Int>::from_data(TensorData::new(docs.clone(), [b * t]), &cpu);
        let q_cpu =
            BT::<4>::from_data(TensorData::new(q_vals.clone(), [b, t, h, HD]), &cpu).require_grad();
        let k_cpu =
            BT::<4>::from_data(TensorData::new(k_vals.clone(), [b, t, g, HD]), &cpu).require_grad();
        let v_cpu =
            BT::<4>::from_data(TensorData::new(v_vals.clone(), [b, t, g, HD]), &cpu).require_grad();
        let a_cpu =
            BT::<3>::from_data(TensorData::new(a_vals.clone(), [b, t, g]), &cpu).require_grad();
        let b_cpu =
            BT::<3>::from_data(TensorData::new(b_vals.clone(), [b, t, g]), &cpu).require_grad();
        let do_cpu = BT::<4>::from_data(TensorData::new(do_vals.clone(), [b, t, h, HD]), &cpu);

        let out_cpu = gated_deltanet_step_ref(
            q_cpu.clone(),
            k_cpu.clone(),
            v_cpu.clone(),
            a_cpu.clone(),
            b_cpu.clone(),
            &doc_cpu,
        );
        let out_ref = out_cpu.clone().into_data().try_into_vec::<f32>().unwrap();
        let g_cpu = (out_cpu * do_cpu).sum().backward();
        let dq_ref = q_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let dk_ref = k_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let dv_ref = v_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let da_ref = a_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let db_ref = b_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();

        // Vulkan CubeCL fused chunked WY path.
        let doc_gpu = BT::<1, Int>::from_data(TensorData::new(docs, [b * t]), &gpu_ad);
        let q_gpu =
            BT::<4>::from_data(TensorData::new(q_vals, [b, t, h, HD]), &gpu_ad).require_grad();
        let k_gpu =
            BT::<4>::from_data(TensorData::new(k_vals, [b, t, g, HD]), &gpu_ad).require_grad();
        let v_gpu =
            BT::<4>::from_data(TensorData::new(v_vals, [b, t, g, HD]), &gpu_ad).require_grad();
        let a_gpu = BT::<3>::from_data(TensorData::new(a_vals, [b, t, g]), &gpu_ad).require_grad();
        let b_gpu = BT::<3>::from_data(TensorData::new(b_vals, [b, t, g]), &gpu_ad).require_grad();
        let do_gpu = BT::<4>::from_data(TensorData::new(do_vals, [b, t, h, HD]), &gpu_ad);

        let out_gpu = gated_deltanet_bshd_cube(
            q_gpu.clone(),
            k_gpu.clone(),
            v_gpu.clone(),
            a_gpu.clone(),
            b_gpu.clone(),
            &doc_gpu,
            AmpPrecision::F32,
        );
        let out_got = out_gpu.clone().into_data().try_into_vec::<f32>().unwrap();
        let g_gpu = (out_gpu * do_gpu).sum().backward();
        let dq_got = q_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let dk_got = k_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let dv_got = v_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let da_got = a_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let db_got = b_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();

        let (a_out, _) = check_close(&format!("{label}.out"), &out_got, &out_ref, 5e-5, 5e-5)?;
        let (a_dq, _) = check_close(&format!("{label}.dq"), &dq_got, &dq_ref, 2e-4, 2e-4)?;
        let (a_dk, _) = check_close(&format!("{label}.dk"), &dk_got, &dk_ref, 2e-4, 2e-4)?;
        let (a_dv, _) = check_close(&format!("{label}.dv"), &dv_got, &dv_ref, 2e-4, 2e-4)?;
        let (a_da, _) = check_close(&format!("{label}.d_alpha"), &da_got, &da_ref, 2e-4, 2e-4)?;
        let (a_db, _) = check_close(&format!("{label}.d_beta"), &db_got, &db_ref, 2e-4, 2e-4)?;

        worst_out = worst_out.max(a_out);
        worst_grad = worst_grad.max(a_dq).max(a_dk).max(a_dv).max(a_da).max(a_db);
        println!(
            "[PASS] deltanet {label:<14} max_abs: out={a_out:.2e} dq={a_dq:.2e} dk={a_dk:.2e} dv={a_dv:.2e} da={a_da:.2e} db={a_db:.2e}"
        );
    }

    // Cross-BOS isolation check on GPU (`0.00e0` diff in suffix outputs and all 5 grads).
    let (b, t, h, g) = (1usize, 96usize, 4usize, 2usize);
    let split_pos = 45usize; // Mid-chunk BOS inside chunk 1.
    let docs = build_docs(b, t, &[&[0, split_pos]]);
    let mut q_a = splitmix_f32(7001, b * t * h * HD, 1.0);
    let mut k_a = splitmix_f32(7002, b * t * g * HD, 1.0);
    l2_normalize_rows(&mut q_a, HD);
    l2_normalize_rows(&mut k_a, HD);
    let v_a = splitmix_f32(7003, b * t * g * HD, 0.5);
    let a_a = make_gate_vec(7004, b * t * g, 0.2, 0.95);
    let b_a = make_gate_vec(7005, b * t * g, 0.1, 0.9);
    let do_vals = splitmix_f32(7006, b * t * h * HD, 0.5);

    let mut q_b = q_a.clone();
    let mut k_b = k_a.clone();
    let mut v_b = v_a.clone();
    let mut a_b = a_a.clone();
    let mut b_b = b_a.clone();
    let mut q_pref = splitmix_f32(9001, split_pos * h * HD, 1.0);
    let mut k_pref = splitmix_f32(9002, split_pos * g * HD, 1.0);
    l2_normalize_rows(&mut q_pref, HD);
    l2_normalize_rows(&mut k_pref, HD);
    q_b[..split_pos * h * HD].copy_from_slice(&q_pref);
    k_b[..split_pos * g * HD].copy_from_slice(&k_pref);
    v_b[..split_pos * g * HD].copy_from_slice(&splitmix_f32(9003, split_pos * g * HD, 0.8));
    a_b[..split_pos * g].copy_from_slice(&make_gate_vec(9004, split_pos * g, 0.1, 0.99));
    b_b[..split_pos * g].copy_from_slice(&make_gate_vec(9005, split_pos * g, 0.1, 0.95));

    let run_gpu = |qv: Vec<f32>,
                   kv: Vec<f32>,
                   vv: Vec<f32>,
                   av: Vec<f32>,
                   bv: Vec<f32>|
     -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let doc_t = BT::<1, Int>::from_data(TensorData::new(docs.clone(), [b * t]), &gpu_ad);
        let q_t = BT::<4>::from_data(TensorData::new(qv, [b, t, h, HD]), &gpu_ad).require_grad();
        let k_t = BT::<4>::from_data(TensorData::new(kv, [b, t, g, HD]), &gpu_ad).require_grad();
        let v_t = BT::<4>::from_data(TensorData::new(vv, [b, t, g, HD]), &gpu_ad).require_grad();
        let a_t = BT::<3>::from_data(TensorData::new(av, [b, t, g]), &gpu_ad).require_grad();
        let b_t = BT::<3>::from_data(TensorData::new(bv, [b, t, g]), &gpu_ad).require_grad();
        let do_t = BT::<4>::from_data(TensorData::new(do_vals.clone(), [b, t, h, HD]), &gpu_ad);
        let out_t = gated_deltanet_bshd_cube(
            q_t.clone(),
            k_t.clone(),
            v_t.clone(),
            a_t.clone(),
            b_t.clone(),
            &doc_t,
            AmpPrecision::F32,
        );
        let out_v = out_t.clone().into_data().try_into_vec::<f32>().unwrap();
        let gr = (out_t * do_t).sum().backward();
        (
            out_v,
            q_t.grad(&gr)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            k_t.grad(&gr)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            v_t.grad(&gr)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            a_t.grad(&gr)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            b_t.grad(&gr)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
        )
    };

    let (o1, dq1, dk1, dv1, da1, db1) = run_gpu(q_a, k_a, v_a, a_a, b_a);
    let (o2, dq2, dk2, dv2, da2, db2) = run_gpu(q_b, k_b, v_b, a_b, b_b);

    let max_diff_slice = |x: &[f32], y: &[f32]| -> f32 {
        x.iter()
            .zip(y.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    };
    let iso_out = max_diff_slice(&o1[split_pos * h * HD..], &o2[split_pos * h * HD..]);
    let iso_dq = max_diff_slice(&dq1[split_pos * h * HD..], &dq2[split_pos * h * HD..]);
    let iso_dk = max_diff_slice(&dk1[split_pos * g * HD..], &dk2[split_pos * g * HD..]);
    let iso_dv = max_diff_slice(&dv1[split_pos * g * HD..], &dv2[split_pos * g * HD..]);
    let iso_da = max_diff_slice(&da1[split_pos * g..], &da2[split_pos * g..]);
    let iso_db = max_diff_slice(&db1[split_pos * g..], &db2[split_pos * g..]);
    let iso_max = iso_out
        .max(iso_dq)
        .max(iso_dk)
        .max(iso_dv)
        .max(iso_da)
        .max(iso_db);
    if iso_max != 0.0f32 {
        return Err(format!(
            "cross-BOS isolation failed: out={iso_out:e} dq={iso_dq:e} dk={iso_dk:e} dv={iso_dv:e} da={iso_da:e} db={iso_db:e}"
        ));
    }
    // Verify exact 0.0 gradient to alpha at reset positions.
    for gg in 0..g {
        let g0 = da1[gg];
        let gs = da1[split_pos * g + gg];
        if g0 != 0.0f32 || gs != 0.0f32 {
            return Err(format!(
                "non-zero d_alpha at BOS reset (g={gg}): pos0={g0:e} pos{split_pos}={gs:e}"
            ));
        }
    }

    Ok(format!(
        "PASS (4 shapes + cross-BOS isolation=0.00e0; worst_out={worst_out:.2e}, worst_grad={worst_grad:.2e})"
    ))
}

// ============================================================================
// Offline Pure-CPU Unit Tests (Chunked-WY Mirror, Autograd, Finite Diff, Isolation)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact pure-Rust CPU mirror of the 3-stage Chunked Parallel WY forward GPU kernels
    /// (`CHUNK = 32`, `HD = 64`), returning `(out, s_in, u)` with identical layouts.
    fn chunked_wy_cpu_forward(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        alpha: &[f32],
        beta: &[f32],
        doc_id: &[i32],
        b: usize,
        t: usize,
        h: usize,
        g: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let groups = h / g;
        let n_chunks = t.div_ceil(CHUNK);
        let mut w_all = vec![0.0f32; b * g * n_chunks * CHUNK * HD];
        let mut u0_all = vec![0.0f32; b * g * n_chunks * CHUNK * HD];
        let mut s_in_all = vec![0.0f32; b * g * n_chunks * HD * HD];
        let mut u_all = vec![0.0f32; b * g * n_chunks * CHUNK * HD];
        let mut out = vec![0.0f32; b * t * h * HD];

        let build_meta = |b_idx: usize, g_idx: usize, t0: usize, len: usize| {
            let mut s_alpha = [0.0f32; CHUNK];
            let mut s_beta = [0.0f32; CHUNK];
            let mut s_din = [0.0f32; CHUNK];
            let mut s_seg = [-1i32; CHUNK];
            let mut s_rst = [true; CHUNK];
            let mut prev_doc = if t0 > 0 {
                doc_id[b_idx * t + t0 - 1]
            } else {
                doc_id[b_idx * t]
            };
            let mut cur_seg = 0i32;
            let mut cur_din = 1.0f32;
            for i in 0..len {
                let pos = t0 + i;
                let a_i = alpha[(b_idx * t + pos) * g + g_idx];
                let b_i = beta[(b_idx * t + pos) * g + g_idx];
                let cur_doc = doc_id[b_idx * t + pos];
                let is_rst = pos == 0 || cur_doc != prev_doc;
                if is_rst {
                    cur_seg += 1;
                    cur_din = 0.0;
                } else if cur_seg == 0 {
                    cur_din *= a_i;
                }
                s_alpha[i] = a_i;
                s_beta[i] = b_i;
                s_seg[i] = cur_seg;
                s_din[i] = cur_din;
                s_rst[i] = is_rst;
                prev_doc = cur_doc;
            }
            (s_alpha, s_beta, s_din, s_seg, s_rst)
        };

        let build_d = |s_alpha: &[f32; CHUNK], s_seg: &[i32; CHUNK], len: usize| {
            let mut d = [[0.0f32; CHUNK]; CHUNK];
            for i in 0..len {
                d[i][i] = 1.0;
                let mut p = 1.0f32;
                for j in (0..i).rev() {
                    if s_seg[j] == s_seg[i] {
                        p *= s_alpha[j + 1];
                        d[i][j] = p;
                    } else {
                        break;
                    }
                }
            }
            d
        };

        // F1: Chunk-parallel WY prep
        for b_idx in 0..b {
            for g_idx in 0..g {
                for c in 0..n_chunks {
                    let t0 = c * CHUNK;
                    let len = (t - t0).min(CHUNK);
                    let (s_alpha, s_beta, s_din, s_seg, _) = build_meta(b_idx, g_idx, t0, len);
                    let d_mat = build_d(&s_alpha, &s_seg, len);
                    let mut l_mat = [[0.0f32; CHUNK]; CHUNK];
                    for i in 0..len {
                        let ki = &k[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                        for j in 0..i {
                            if s_seg[i] == s_seg[j] {
                                let kj = &k[((b_idx * t + t0 + j) * g + g_idx) * HD..][..HD];
                                let dot: f32 = ki.iter().zip(kj.iter()).map(|(&a, &b)| a * b).sum();
                                l_mat[i][j] = s_beta[i] * d_mat[i][j] * dot;
                            }
                        }
                    }

                    let mut w_c = [[0.0f32; HD]; CHUNK];
                    let mut u0_c = [[0.0f32; HD]; CHUNK];
                    for i in 0..len {
                        let ki = &k[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                        let vi = &v[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                        for d in 0..HD {
                            w_c[i][d] = s_beta[i] * s_din[i] * ki[d];
                            u0_c[i][d] = s_beta[i] * vi[d];
                        }
                    }
                    for i in 1..len {
                        for j in 0..i {
                            let lij = l_mat[i][j];
                            if lij != 0.0 {
                                for d in 0..HD {
                                    w_c[i][d] -= lij * w_c[j][d];
                                    u0_c[i][d] -= lij * u0_c[j][d];
                                }
                            }
                        }
                    }
                    let bgc = (b_idx * g + g_idx) * n_chunks + c;
                    for i in 0..len {
                        w_all[bgc * CHUNK * HD + i * HD..][..HD].copy_from_slice(&w_c[i]);
                        u0_all[bgc * CHUNK * HD + i * HD..][..HD].copy_from_slice(&u0_c[i]);
                    }
                }
            }
        }

        // F2: Inter-chunk state scan
        for b_idx in 0..b {
            for g_idx in 0..g {
                let mut s = [0.0f32; HD * HD];
                for c in 0..n_chunks {
                    let t0 = c * CHUNK;
                    let len = (t - t0).min(CHUNK);
                    let bgc = (b_idx * g + g_idx) * n_chunks + c;
                    let (s_alpha, _, s_din, s_seg, _) = build_meta(b_idx, g_idx, t0, len);
                    let d_mat = build_d(&s_alpha, &s_seg, len);

                    s_in_all[bgc * HD * HD..][..HD * HD].copy_from_slice(&s);

                    for i in 0..len {
                        let w_i = &w_all[bgc * CHUNK * HD + i * HD..][..HD];
                        let u0_i = &u0_all[bgc * CHUNK * HD + i * HD..][..HD];
                        for dv in 0..HD {
                            let mut pred = 0.0f32;
                            if s_seg[i] == 0 {
                                for dk in 0..HD {
                                    pred += w_i[dk] * s[dv * HD + dk];
                                }
                            }
                            u_all[bgc * CHUNK * HD + i * HD + dv] = u0_i[dv] - pred;
                        }
                    }

                    let last = len - 1;
                    if s_seg[last] != 0 {
                        s.fill(0.0);
                    } else {
                        let de = s_din[last];
                        for x in s.iter_mut() {
                            *x *= de;
                        }
                    }
                    for j in 0..len {
                        if s_seg[j] == s_seg[last] {
                            let dj = d_mat[last][j];
                            let uj = &u_all[bgc * CHUNK * HD + j * HD..][..HD];
                            let kj = &k[((b_idx * t + t0 + j) * g + g_idx) * HD..][..HD];
                            for dv in 0..HD {
                                let w = dj * uj[dv];
                                for dk in 0..HD {
                                    s[dv * HD + dk] += w * kj[dk];
                                }
                            }
                        }
                    }
                }
            }
        }

        // F3: Readout
        for b_idx in 0..b {
            for h_idx in 0..h {
                let g_idx = h_idx / groups;
                for c in 0..n_chunks {
                    let t0 = c * CHUNK;
                    let len = (t - t0).min(CHUNK);
                    let bgc = (b_idx * g + g_idx) * n_chunks + c;
                    let (s_alpha, _, s_din, s_seg, _) = build_meta(b_idx, g_idx, t0, len);
                    let d_mat = build_d(&s_alpha, &s_seg, len);
                    let s_in = &s_in_all[bgc * HD * HD..][..HD * HD];

                    for i in 0..len {
                        let qi = &q[((b_idx * t + t0 + i) * h + h_idx) * HD..][..HD];
                        let out_i = &mut out[((b_idx * t + t0 + i) * h + h_idx) * HD..][..HD];
                        if s_seg[i] == 0 {
                            let di = s_din[i];
                            for dv in 0..HD {
                                let mut acc = 0.0f32;
                                for dk in 0..HD {
                                    acc += s_in[dv * HD + dk] * qi[dk];
                                }
                                out_i[dv] = di * acc;
                            }
                        }
                        for j in 0..=i {
                            if s_seg[i] == s_seg[j] {
                                let kj = &k[((b_idx * t + t0 + j) * g + g_idx) * HD..][..HD];
                                let dot: f32 = qi.iter().zip(kj.iter()).map(|(&a, &b)| a * b).sum();
                                let a_ij = d_mat[i][j] * dot;
                                let uj = &u_all[bgc * CHUNK * HD + j * HD..][..HD];
                                for dv in 0..HD {
                                    out_i[dv] += a_ij * uj[dv];
                                }
                            }
                        }
                    }
                }
            }
        }

        (out, s_in_all, u_all)
    }

    /// Exact pure-Rust CPU mirror of the 9-kernel Chunked Parallel WY analytic backward pass.
    fn chunked_wy_cpu_backward(
        do_: &[f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        alpha: &[f32],
        beta: &[f32],
        s_in_all: &[f32],
        u_all: &[f32],
        doc_id: &[i32],
        b: usize,
        t: usize,
        h: usize,
        g: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let groups = h / g;
        let n_chunks = t.div_ceil(CHUNK);

        let mut dq = vec![0.0f32; b * t * h * HD];
        let mut dk = vec![0.0f32; b * t * g * HD];
        let mut dv = vec![0.0f32; b * t * g * HD];
        let mut d_alpha = vec![0.0f32; b * t * g];
        let mut d_beta = vec![0.0f32; b * t * g];

        let mut ddin_h = vec![0.0f32; b * h * n_chunks * CHUNK];
        let mut du_read = vec![0.0f32; b * g * n_chunks * CHUNK * HD];
        let mut dd_read = vec![0.0f32; b * g * n_chunks * CHUNK * CHUNK];
        let mut ds_read = vec![0.0f32; b * g * n_chunks * HD * HD];
        let mut z0_all = vec![0.0f32; b * g * n_chunks * CHUNK * HD];
        let mut y_all = vec![0.0f32; b * g * n_chunks * CHUNK * HD];
        let mut ds_out_all = vec![0.0f32; b * g * n_chunks * HD * HD];
        let mut z_all = vec![0.0f32; b * g * n_chunks * CHUNK * HD];

        let build_meta = |b_idx: usize, g_idx: usize, t0: usize, len: usize| {
            let mut s_alpha = [0.0f32; CHUNK];
            let mut s_beta = [0.0f32; CHUNK];
            let mut s_din = [0.0f32; CHUNK];
            let mut s_seg = [-1i32; CHUNK];
            let mut s_rst = [true; CHUNK];
            let mut prev_doc = if t0 > 0 {
                doc_id[b_idx * t + t0 - 1]
            } else {
                doc_id[b_idx * t]
            };
            let mut cur_seg = 0i32;
            let mut cur_din = 1.0f32;
            for i in 0..len {
                let pos = t0 + i;
                let a_i = alpha[(b_idx * t + pos) * g + g_idx];
                let b_i = beta[(b_idx * t + pos) * g + g_idx];
                let cur_doc = doc_id[b_idx * t + pos];
                let is_rst = pos == 0 || cur_doc != prev_doc;
                if is_rst {
                    cur_seg += 1;
                    cur_din = 0.0;
                } else if cur_seg == 0 {
                    cur_din *= a_i;
                }
                s_alpha[i] = a_i;
                s_beta[i] = b_i;
                s_seg[i] = cur_seg;
                s_din[i] = cur_din;
                s_rst[i] = is_rst;
                prev_doc = cur_doc;
            }
            (s_alpha, s_beta, s_din, s_seg, s_rst)
        };

        let build_d = |s_alpha: &[f32; CHUNK], s_seg: &[i32; CHUNK], len: usize| {
            let mut d = [[0.0f32; CHUNK]; CHUNK];
            for i in 0..len {
                d[i][i] = 1.0;
                let mut p = 1.0f32;
                for j in (0..i).rev() {
                    if s_seg[j] == s_seg[i] {
                        p *= s_alpha[j + 1];
                        d[i][j] = p;
                    } else {
                        break;
                    }
                }
            }
            d
        };

        // B1: dQ + ddin_h
        for b_idx in 0..b {
            for h_idx in 0..h {
                let g_idx = h_idx / groups;
                for c in 0..n_chunks {
                    let t0 = c * CHUNK;
                    let len = (t - t0).min(CHUNK);
                    let bgc = (b_idx * g + g_idx) * n_chunks + c;
                    let bhc = (b_idx * h + h_idx) * n_chunks + c;
                    let (s_alpha, _, s_din, s_seg, _) = build_meta(b_idx, g_idx, t0, len);
                    let d_mat = build_d(&s_alpha, &s_seg, len);
                    let s_in = &s_in_all[bgc * HD * HD..][..HD * HD];

                    for i in 0..len {
                        let doi = &do_[((b_idx * t + t0 + i) * h + h_idx) * HD..][..HD];
                        let qi = &q[((b_idx * t + t0 + i) * h + h_idx) * HD..][..HD];
                        let dqi = &mut dq[((b_idx * t + t0 + i) * h + h_idx) * HD..][..HD];
                        if s_seg[i] == 0 {
                            let mut p_vec = [0.0f32; HD];
                            for dk_i in 0..HD {
                                let mut acc = 0.0f32;
                                for dv_i in 0..HD {
                                    acc += s_in[dv_i * HD + dk_i] * doi[dv_i];
                                }
                                p_vec[dk_i] = acc;
                            }
                            let dot_pq: f32 =
                                p_vec.iter().zip(qi.iter()).map(|(&a, &b)| a * b).sum();
                            ddin_h[bhc * CHUNK + i] = dot_pq;
                            let di = s_din[i];
                            for dk_i in 0..HD {
                                dqi[dk_i] = di * p_vec[dk_i];
                            }
                        }
                        for j in 0..=i {
                            if s_seg[i] == s_seg[j] {
                                let uj = &u_all[bgc * CHUNK * HD + j * HD..][..HD];
                                let da: f32 = doi.iter().zip(uj.iter()).map(|(&a, &b)| a * b).sum();
                                let w = d_mat[i][j] * da;
                                let kj = &k[((b_idx * t + t0 + j) * g + g_idx) * HD..][..HD];
                                for dk_i in 0..HD {
                                    dqi[dk_i] += w * kj[dk_i];
                                }
                            }
                        }
                    }
                }
            }
        }

        // B2 + B2b: du_read, dk_read, dd_read, ds_read
        for b_idx in 0..b {
            for g_idx in 0..g {
                for c in 0..n_chunks {
                    let t0 = c * CHUNK;
                    let len = (t - t0).min(CHUNK);
                    let bgc = (b_idx * g + g_idx) * n_chunks + c;
                    let (s_alpha, _, s_din, s_seg, _) = build_meta(b_idx, g_idx, t0, len);
                    let d_mat = build_d(&s_alpha, &s_seg, len);

                    for gh in 0..groups {
                        let h_idx = g_idx * groups + gh;
                        let mut da_h = [[0.0f32; CHUNK]; CHUNK];
                        let mut qk_h = [[0.0f32; CHUNK]; CHUNK];
                        for i in 0..len {
                            let doi = &do_[((b_idx * t + t0 + i) * h + h_idx) * HD..][..HD];
                            let qi = &q[((b_idx * t + t0 + i) * h + h_idx) * HD..][..HD];
                            for j in 0..=i {
                                if s_seg[i] == s_seg[j] {
                                    let uj = &u_all[bgc * CHUNK * HD + j * HD..][..HD];
                                    let kj = &k[((b_idx * t + t0 + j) * g + g_idx) * HD..][..HD];
                                    da_h[i][j] =
                                        doi.iter().zip(uj.iter()).map(|(&a, &b)| a * b).sum();
                                    qk_h[i][j] =
                                        qi.iter().zip(kj.iter()).map(|(&a, &b)| a * b).sum();
                                    if j < i {
                                        dd_read[bgc * CHUNK * CHUNK + i * CHUNK + j] +=
                                            qk_h[i][j] * da_h[i][j];
                                    }
                                }
                            }
                            if s_seg[i] == 0 {
                                let di = s_din[i];
                                for dv_i in 0..HD {
                                    let w = di * doi[dv_i];
                                    for dk_i in 0..HD {
                                        ds_read[bgc * HD * HD + dv_i * HD + dk_i] += w * qi[dk_i];
                                    }
                                }
                            }
                        }
                        for j in 0..len {
                            for i in j..len {
                                if s_seg[i] == s_seg[j] {
                                    let w_k = d_mat[i][j] * da_h[i][j];
                                    let w_u = d_mat[i][j] * qk_h[i][j];
                                    let qi = &q[((b_idx * t + t0 + i) * h + h_idx) * HD..][..HD];
                                    let doi = &do_[((b_idx * t + t0 + i) * h + h_idx) * HD..][..HD];
                                    let dkj =
                                        &mut dk[((b_idx * t + t0 + j) * g + g_idx) * HD..][..HD];
                                    let duj = &mut du_read[bgc * CHUNK * HD + j * HD..][..HD];
                                    for d in 0..HD {
                                        dkj[d] += w_k * qi[d];
                                        duj[d] += w_u * doi[d];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // B3: Transposed WY prep (I + L^T) Y = diag(D_{end,.}) K, (I + L^T) Z0 = du_read
        for b_idx in 0..b {
            for g_idx in 0..g {
                for c in 0..n_chunks {
                    let t0 = c * CHUNK;
                    let len = (t - t0).min(CHUNK);
                    let bgc = (b_idx * g + g_idx) * n_chunks + c;
                    let (s_alpha, s_beta, _, s_seg, _) = build_meta(b_idx, g_idx, t0, len);
                    let d_mat = build_d(&s_alpha, &s_seg, len);
                    let mut l_mat = [[0.0f32; CHUNK]; CHUNK];
                    for i in 0..len {
                        let ki = &k[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                        for j in 0..i {
                            if s_seg[i] == s_seg[j] {
                                let kj = &k[((b_idx * t + t0 + j) * g + g_idx) * HD..][..HD];
                                let dot: f32 = ki.iter().zip(kj.iter()).map(|(&a, &b)| a * b).sum();
                                l_mat[i][j] = s_beta[i] * d_mat[i][j] * dot;
                            }
                        }
                    }
                    let last = len - 1;
                    let mut y_c = [[0.0f32; HD]; CHUNK];
                    let mut z0_c = [[0.0f32; HD]; CHUNK];
                    for i in 0..len {
                        let ki = &k[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                        let w = if s_seg[i] == s_seg[last] {
                            d_mat[last][i]
                        } else {
                            0.0
                        };
                        let dui = &du_read[bgc * CHUNK * HD + i * HD..][..HD];
                        for d in 0..HD {
                            y_c[i][d] = w * ki[d];
                            z0_c[i][d] = dui[d];
                        }
                    }
                    for i in (0..len.saturating_sub(1)).rev() {
                        for m in (i + 1)..len {
                            let lmi = l_mat[m][i];
                            if lmi != 0.0 {
                                for d in 0..HD {
                                    y_c[i][d] -= lmi * y_c[m][d];
                                    z0_c[i][d] -= lmi * z0_c[m][d];
                                }
                            }
                        }
                    }
                    for i in 0..len {
                        y_all[bgc * CHUNK * HD + i * HD..][..HD].copy_from_slice(&y_c[i]);
                        z0_all[bgc * CHUNK * HD + i * HD..][..HD].copy_from_slice(&z0_c[i]);
                    }
                }
            }
        }

        // B4: Reverse state adjoint scan
        for b_idx in 0..b {
            for g_idx in 0..g {
                let mut ds = [0.0f32; HD * HD];
                for c in (0..n_chunks).rev() {
                    let t0 = c * CHUNK;
                    let len = (t - t0).min(CHUNK);
                    let bgc = (b_idx * g + g_idx) * n_chunks + c;
                    let (_, s_beta, s_din, s_seg, _) = build_meta(b_idx, g_idx, t0, len);
                    let last = len - 1;

                    ds_out_all[bgc * HD * HD..][..HD * HD].copy_from_slice(&ds);

                    for i in 0..len {
                        let yi = &y_all[bgc * CHUNK * HD + i * HD..][..HD];
                        let z0i = &z0_all[bgc * CHUNK * HD + i * HD..][..HD];
                        let zi = &mut z_all[bgc * CHUNK * HD + i * HD..][..HD];
                        for dv_i in 0..HD {
                            let mut st = 0.0f32;
                            if s_seg[i] == s_seg[last] {
                                for dk_i in 0..HD {
                                    st += yi[dk_i] * ds[dv_i * HD + dk_i];
                                }
                            }
                            zi[dv_i] = z0i[dv_i] + st;
                        }
                    }

                    if s_seg[0] != 0 {
                        ds.fill(0.0);
                    } else {
                        if s_seg[last] != 0 {
                            ds.fill(0.0);
                        } else {
                            let de = s_din[last];
                            for x in ds.iter_mut() {
                                *x *= de;
                            }
                        }
                        let dsr = &ds_read[bgc * HD * HD..][..HD * HD];
                        for idx in 0..HD * HD {
                            ds[idx] += dsr[idx];
                        }
                        for i in 0..len {
                            if s_seg[i] == 0 {
                                let zi = &z_all[bgc * CHUNK * HD + i * HD..][..HD];
                                let ki = &k[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                                let sc = s_beta[i] * s_din[i];
                                for dv_i in 0..HD {
                                    let w = sc * zi[dv_i];
                                    for dk_i in 0..HD {
                                        ds[dv_i * HD + dk_i] -= w * ki[dk_i];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // B5a + B5b + B5c + B5d: Final dk, dv, d_beta, d_alpha
        for b_idx in 0..b {
            for g_idx in 0..g {
                for c in 0..n_chunks {
                    let t0 = c * CHUNK;
                    let len = (t - t0).min(CHUNK);
                    let bgc = (b_idx * g + g_idx) * n_chunks + c;
                    let (s_alpha, s_beta, s_din, s_seg, s_rst) = build_meta(b_idx, g_idx, t0, len);
                    let d_mat = build_d(&s_alpha, &s_seg, len);
                    let last = len - 1;
                    let s_in = &s_in_all[bgc * HD * HD..][..HD * HD];
                    let ds_out = &ds_out_all[bgc * HD * HD..][..HD * HD];

                    // B5a: dS_out terms
                    if c + 1 < n_chunks {
                        for i in 0..len {
                            if s_seg[i] == s_seg[last] {
                                let ui = &u_all[bgc * CHUNK * HD + i * HD..][..HD];
                                let mut p_su = [0.0f32; HD];
                                for dk_i in 0..HD {
                                    let mut acc = 0.0f32;
                                    for dv_i in 0..HD {
                                        acc += ds_out[dv_i * HD + dk_i] * ui[dv_i];
                                    }
                                    p_su[dk_i] = acc;
                                }
                                let dki = &mut dk[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                                let w = d_mat[last][i];
                                for dk_i in 0..HD {
                                    dki[dk_i] += w * p_su[dk_i];
                                }
                                if i < last {
                                    let ki = &k[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                                    let dot: f32 =
                                        p_su.iter().zip(ki.iter()).map(|(&a, &b)| a * b).sum();
                                    dd_read[bgc * CHUNK * CHUNK + last * CHUNK + i] += dot;
                                }
                            }
                        }
                        if s_seg[last] == 0 {
                            let inner: f32 =
                                ds_out.iter().zip(s_in.iter()).map(|(&a, &b)| a * b).sum();
                            dd_read[bgc * CHUNK * CHUNK + 1] = inner;
                        }
                    }

                    // B5b: S_in^T @ Z terms
                    if s_seg[0] == 0 {
                        for i in 0..len {
                            if s_seg[i] == 0 {
                                let zi = &z_all[bgc * CHUNK * HD + i * HD..][..HD];
                                let mut p_sz = [0.0f32; HD];
                                for dk_i in 0..HD {
                                    let mut acc = 0.0f32;
                                    for dv_i in 0..HD {
                                        acc += s_in[dv_i * HD + dk_i] * zi[dv_i];
                                    }
                                    p_sz[dk_i] = acc;
                                }
                                let sc = -s_beta[i] * s_din[i];
                                let dki = &mut dk[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                                for dk_i in 0..HD {
                                    dki[dk_i] += sc * p_sz[dk_i];
                                }
                                let ki = &k[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                                let dot: f32 =
                                    p_sz.iter().zip(ki.iter()).map(|(&a, &b)| a * b).sum();
                                d_beta[(b_idx * t + t0 + i) * g + g_idx] = -s_din[i] * dot;
                                dd_read[bgc * CHUNK * CHUNK + i * CHUNK + i] = -s_beta[i] * dot;
                            }
                        }
                    }

                    // B5c: L terms
                    if len > 1 {
                        let mut g_mat = [[0.0f32; CHUNK]; CHUNK];
                        for i in 1..len {
                            let zi = &z_all[bgc * CHUNK * HD + i * HD..][..HD];
                            let ki = &k[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                            let mut db_acc = 0.0f32;
                            for j in 0..i {
                                if s_seg[i] == s_seg[j] {
                                    let uj = &u_all[bgc * CHUNK * HD + j * HD..][..HD];
                                    let kj = &k[((b_idx * t + t0 + j) * g + g_idx) * HD..][..HD];
                                    let lbar: f32 = -zi
                                        .iter()
                                        .zip(uj.iter())
                                        .map(|(&a, &b)| a * b)
                                        .sum::<f32>();
                                    let kk: f32 =
                                        ki.iter().zip(kj.iter()).map(|(&a, &b)| a * b).sum();
                                    db_acc += lbar * d_mat[i][j] * kk;
                                    dd_read[bgc * CHUNK * CHUNK + i * CHUNK + j] +=
                                        lbar * s_beta[i] * kk;
                                    g_mat[i][j] = lbar * s_beta[i] * d_mat[i][j];
                                }
                            }
                            d_beta[(b_idx * t + t0 + i) * g + g_idx] += db_acc;
                        }
                        for i in 0..len {
                            let dki = &mut dk[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                            for j in 0..i {
                                let gij = g_mat[i][j];
                                if gij != 0.0 {
                                    let kj = &k[((b_idx * t + t0 + j) * g + g_idx) * HD..][..HD];
                                    for d in 0..HD {
                                        dki[d] += gij * kj[d];
                                    }
                                }
                            }
                            for m in (i + 1)..len {
                                let gmi = g_mat[m][i];
                                if gmi != 0.0 {
                                    let km = &k[((b_idx * t + t0 + m) * g + g_idx) * HD..][..HD];
                                    for d in 0..HD {
                                        dki[d] += gmi * km[d];
                                    }
                                }
                            }
                        }
                    }

                    // B5d: dv, d_beta += dot(Z, V), division-free d_alpha
                    let mut ddin_tot = [0.0f32; CHUNK];
                    for i in 0..len {
                        let zi = &z_all[bgc * CHUNK * HD + i * HD..][..HD];
                        let vi = &v[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                        let dvi = &mut dv[((b_idx * t + t0 + i) * g + g_idx) * HD..][..HD];
                        let mut zv = 0.0f32;
                        for d in 0..HD {
                            dvi[d] = s_beta[i] * zi[d];
                            zv += zi[d] * vi[d];
                        }
                        d_beta[(b_idx * t + t0 + i) * g + g_idx] += zv;

                        if s_seg[i] == 0 {
                            let mut tot = dd_read[bgc * CHUNK * CHUNK + i * CHUNK + i];
                            for gh in 0..groups {
                                let h_idx = g_idx * groups + gh;
                                let bhc = (b_idx * h + h_idx) * n_chunks + c;
                                tot += ddin_h[bhc * CHUNK + i];
                            }
                            if i == last {
                                tot += dd_read[bgc * CHUNK * CHUNK + 1];
                            }
                            ddin_tot[i] = tot;
                        }
                    }
                    for r in 0..len {
                        let out_slot = (b_idx * t + t0 + r) * g + g_idx;
                        if s_rst[r] {
                            d_alpha[out_slot] = 0.0;
                        } else {
                            let seg_r = s_seg[r];
                            let mut acc = 0.0f32;
                            if seg_r == 0 {
                                let p_in = if r == 0 { 1.0 } else { s_din[r - 1] };
                                let mut s1 = 0.0f32;
                                for i in r..len {
                                    if s_seg[i] == 0 {
                                        s1 += ddin_tot[i] * d_mat[i][r];
                                    }
                                }
                                acc += p_in * s1;
                            }
                            if r > 0 {
                                let mut s2 = 0.0f32;
                                for i in r..len {
                                    if s_seg[i] == seg_r {
                                        let mut inner = 0.0f32;
                                        for j in 0..r {
                                            if s_seg[j] == seg_r {
                                                inner += dd_read
                                                    [bgc * CHUNK * CHUNK + i * CHUNK + j]
                                                    * d_mat[r - 1][j];
                                            }
                                        }
                                        s2 += d_mat[i][r] * inner;
                                    }
                                }
                                acc += s2;
                            }
                            d_alpha[out_slot] = acc;
                        }
                    }
                }
            }
        }

        (dq, dk, dv, d_alpha, d_beta)
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                assert!(
                    x.is_finite() && y.is_finite(),
                    "non-finite value: {x} vs {y}"
                );
                (x - y).abs()
            })
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn chunked_wy_matches_burn_sequential_autograd_across_lengths_and_bos_patterns() {
        let dev = Device::flex().autodiff();

        let b0_1: &[usize] = &[0];
        let b1_1: &[usize] = &[0];
        let b0_17: &[usize] = &[0, 5, 6, 16];
        let b1_17: &[usize] = &[0, 11];
        let b0_32: &[usize] = &[0, 15, 31];
        let b1_32: &[usize] = &[0];
        let b0_33: &[usize] = &[0, 32];
        let b1_33: &[usize] = &[0, 19, 20];
        let b0_64: &[usize] = &[0, 31, 32, 33, 63];
        let b1_64: &[usize] = &[0, 22, 47];
        let b0_137: &[usize] = &[0, 1, 19, 31, 32, 63, 64, 65, 97, 128, 136];
        let b1_137: &[usize] = &[0, 5, 50, 51, 100];

        type Case<'a> = (&'a str, usize, usize, usize, usize, &'a [&'a [usize]]);
        let cases: [Case<'_>; 6] = [
            ("t1_mha", 2, 1, 2, 2, &[b0_1, b1_1]),
            ("t17_arena", 2, 17, 4, 2, &[b0_17, b1_17]),
            ("t32_flagship", 2, 32, 6, 2, &[b0_32, b1_32]),
            ("t33_boundary", 2, 33, 4, 2, &[b0_33, b1_33]),
            ("t64_multi_bos", 2, 64, 4, 2, &[b0_64, b1_64]),
            ("t137_full", 2, 137, 4, 2, &[b0_137, b1_137]),
        ];

        for (idx, &(name, b, t, h, g, bos)) in cases.iter().enumerate() {
            let seed = (idx as u64 + 1) * 3571;
            let docs = build_docs(b, t, bos);
            let mut q_vals = splitmix_f32(seed + 1, b * t * h * HD, 1.0);
            let mut k_vals = splitmix_f32(seed + 2, b * t * g * HD, 1.0);
            l2_normalize_rows(&mut q_vals, HD);
            l2_normalize_rows(&mut k_vals, HD);
            let v_vals = splitmix_f32(seed + 3, b * t * g * HD, 0.5);
            let mut a_vals = make_gate_vec(seed + 4, b * t * g, 0.05, 0.99);
            let mut b_vals = make_gate_vec(seed + 5, b * t * g, 0.05, 0.95);
            // Inject extreme alpha/beta values (0.0, 1e-4, 0.9999, 1.0) at non-reset & reset spots.
            if t >= 4 {
                a_vals[g] = 0.0;
                a_vals[2 * g] = 1.0e-4;
                a_vals[3 * g] = 1.0;
                b_vals[g] = 0.0;
                b_vals[2 * g] = 1.0;
            }
            if t > 35 {
                a_vals[33 * g] = 0.0;
                a_vals[34 * g] = 0.9999;
            }
            let do_vals = splitmix_f32(seed + 6, b * t * h * HD, 0.5);

            // Chunked-WY exact CPU mirror
            let (out_wy, s_in, u) = chunked_wy_cpu_forward(
                &q_vals, &k_vals, &v_vals, &a_vals, &b_vals, &docs, b, t, h, g,
            );
            let (dq_wy, dk_wy, dv_wy, da_wy, db_wy) = chunked_wy_cpu_backward(
                &do_vals, &q_vals, &k_vals, &v_vals, &a_vals, &b_vals, &s_in, &u, &docs, b, t, h, g,
            );

            // Sequential Burn Flex Autodiff ground truth
            let doc_t = BT::<1, Int>::from_data(TensorData::new(docs.clone(), [b * t]), &dev);
            let q_t =
                BT::<4>::from_data(TensorData::new(q_vals, [b, t, h, HD]), &dev).require_grad();
            let k_t =
                BT::<4>::from_data(TensorData::new(k_vals, [b, t, g, HD]), &dev).require_grad();
            let v_t =
                BT::<4>::from_data(TensorData::new(v_vals, [b, t, g, HD]), &dev).require_grad();
            let a_t = BT::<3>::from_data(TensorData::new(a_vals, [b, t, g]), &dev).require_grad();
            let b_t = BT::<3>::from_data(TensorData::new(b_vals, [b, t, g]), &dev).require_grad();
            let do_t = BT::<4>::from_data(TensorData::new(do_vals, [b, t, h, HD]), &dev);

            let out_t = gated_deltanet_step_ref(
                q_t.clone(),
                k_t.clone(),
                v_t.clone(),
                a_t.clone(),
                b_t.clone(),
                &doc_t,
            );
            let out_ref = out_t.clone().into_data().try_into_vec::<f32>().unwrap();
            let grads = (out_t * do_t).sum().backward();
            let dq_ref = q_t
                .grad(&grads)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            let dk_ref = k_t
                .grad(&grads)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            let dv_ref = v_t
                .grad(&grads)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            let da_ref = a_t
                .grad(&grads)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            let db_ref = b_t
                .grad(&grads)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();

            let e_out = max_abs(&out_wy, &out_ref);
            let e_dq = max_abs(&dq_wy, &dq_ref);
            let e_dk = max_abs(&dk_wy, &dk_ref);
            let e_dv = max_abs(&dv_wy, &dv_ref);
            let e_da = max_abs(&da_wy, &da_ref);
            let e_db = max_abs(&db_wy, &db_ref);
            eprintln!(
                "[TEST {name:<14}] max_abs: out={e_out:.2e} dq={e_dq:.2e} dk={e_dk:.2e} dv={e_dv:.2e} da={e_da:.2e} db={e_db:.2e}"
            );
            assert!(e_out < 1e-5, "{name} out diff {e_out:e}");
            assert!(e_dq < 1e-4, "{name} dq diff {e_dq:e}");
            assert!(e_dk < 1e-4, "{name} dk diff {e_dk:e}");
            assert!(e_dv < 1e-4, "{name} dv diff {e_dv:e}");
            assert!(e_da < 1e-4, "{name} d_alpha diff {e_da:e}");
            assert!(e_db < 1e-4, "{name} d_beta diff {e_db:e}");

            // Verify exact 0.0 d_alpha at every reset position.
            for batch in 0..b {
                for pos in 0..t {
                    let is_rst = pos == 0 || docs[batch * t + pos] != docs[batch * t + pos - 1];
                    if is_rst {
                        for gg in 0..g {
                            let slot = (batch * t + pos) * g + gg;
                            assert_eq!(
                                da_wy[slot], 0.0,
                                "{name}: non-zero chunked d_alpha at reset b={batch} pos={pos} g={gg}"
                            );
                            assert_eq!(
                                da_ref[slot], 0.0,
                                "{name}: non-zero ref d_alpha at reset b={batch} pos={pos} g={gg}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn finite_difference_verifies_all_five_analytic_gradients_including_alpha_zero_and_bos() {
        // B=1, T=40 (spans 2 chunks: 32 + 8), H=4, G=2, with mid-chunk BOS (17),
        // chunk-boundary BOS (32), consecutive BOS (17, 18), and alpha == 0.0 at pos 3.
        let (b, t, h, g) = (1usize, 40usize, 4usize, 2usize);
        let docs = build_docs(b, t, &[&[0, 17, 18, 32]]);
        let mut q = splitmix_f32(8101, b * t * h * HD, 1.0);
        let mut k = splitmix_f32(8102, b * t * g * HD, 1.0);
        l2_normalize_rows(&mut q, HD);
        l2_normalize_rows(&mut k, HD);
        let v = splitmix_f32(8103, b * t * g * HD, 0.5);
        let mut alpha = make_gate_vec(8104, b * t * g, 0.25, 0.92);
        alpha[3 * g] = 0.0; // Non-reset exact zero alpha!
        alpha[35 * g + 1] = 0.0; // Second chunk non-reset exact zero alpha!
        let beta = make_gate_vec(8105, b * t * g, 0.15, 0.85);
        let do_ = splitmix_f32(8106, b * t * h * HD, 0.5);

        let loss_fn = |qv: &[f32], kv: &[f32], vv: &[f32], av: &[f32], bv: &[f32]| -> f64 {
            // Exact FP64 sequential recurrence for high-precision central finite differences.
            let groups = h / g;
            let mut total = 0.0f64;
            for gg in 0..g {
                let mut s = [0.0f64; HD * HD];
                for pos in 0..t {
                    let is_rst = pos == 0 || docs[pos] != docs[pos - 1];
                    let a_t = if is_rst {
                        0.0f64
                    } else {
                        av[pos * g + gg] as f64
                    };
                    let b_t = bv[pos * g + gg] as f64;
                    if is_rst {
                        s.fill(0.0);
                    } else {
                        for x in s.iter_mut() {
                            *x *= a_t;
                        }
                    }
                    let k_t = &kv[(pos * g + gg) * HD..][..HD];
                    let v_t = &vv[(pos * g + gg) * HD..][..HD];
                    let mut u_t = [0.0f64; HD];
                    for dv_i in 0..HD {
                        let mut pred = 0.0f64;
                        for dk_i in 0..HD {
                            pred += s[dv_i * HD + dk_i] * (k_t[dk_i] as f64);
                        }
                        u_t[dv_i] = b_t * ((v_t[dv_i] as f64) - pred);
                    }
                    for dv_i in 0..HD {
                        for dk_i in 0..HD {
                            s[dv_i * HD + dk_i] += u_t[dv_i] * (k_t[dk_i] as f64);
                        }
                    }
                    for gh in 0..groups {
                        let hh = gg * groups + gh;
                        let q_t = &qv[(pos * h + hh) * HD..][..HD];
                        let do_t = &do_[(pos * h + hh) * HD..][..HD];
                        for dv_i in 0..HD {
                            let mut o_val = 0.0f64;
                            for dk_i in 0..HD {
                                o_val += s[dv_i * HD + dk_i] * (q_t[dk_i] as f64);
                            }
                            total += o_val * (do_t[dv_i] as f64);
                        }
                    }
                }
            }
            total
        };

        let (_, s_in, u) = chunked_wy_cpu_forward(&q, &k, &v, &alpha, &beta, &docs, b, t, h, g);
        let (dq, dk, dv, d_alpha, d_beta) = chunked_wy_cpu_backward(
            &do_, &q, &k, &v, &alpha, &beta, &s_in, &u, &docs, b, t, h, g,
        );

        let eps = 1.0e-3f32;
        let mut max_err_q = 0.0f32;
        let mut max_err_k = 0.0f32;
        let mut max_err_v = 0.0f32;
        let mut max_err_a = 0.0f32;
        let mut max_err_b = 0.0f32;

        // Check EVERY alpha and beta entry (80 each)!
        for idx in 0..alpha.len() {
            let mut ap = alpha.clone();
            let mut am = alpha.clone();
            ap[idx] += eps;
            am[idx] -= eps;
            let num = ((loss_fn(&q, &k, &v, &ap, &beta) - loss_fn(&q, &k, &v, &am, &beta))
                / (2.0 * eps as f64)) as f32;
            max_err_a = max_err_a.max((d_alpha[idx] - num).abs());

            let mut bp = beta.clone();
            let mut bm = beta.clone();
            bp[idx] += eps;
            bm[idx] -= eps;
            let num_b = ((loss_fn(&q, &k, &v, &alpha, &bp) - loss_fn(&q, &k, &v, &alpha, &bm))
                / (2.0 * eps as f64)) as f32;
            max_err_b = max_err_b.max((d_beta[idx] - num_b).abs());
        }

        // Sample 64 coordinates across all chunks/segments/resets for q, k, v.
        let sample_positions = [0usize, 1, 3, 16, 17, 18, 19, 31, 32, 33, 35, 39];
        for &pos in &sample_positions {
            for &d in &[0usize, 13, 31, 32, 47, 63] {
                let qi = (pos * h + (pos % h)) * HD + d;
                let mut qp = q.clone();
                let mut qm = q.clone();
                qp[qi] += eps;
                qm[qi] -= eps;
                let num_q = ((loss_fn(&qp, &k, &v, &alpha, &beta)
                    - loss_fn(&qm, &k, &v, &alpha, &beta))
                    / (2.0 * eps as f64)) as f32;
                max_err_q = max_err_q.max((dq[qi] - num_q).abs());

                let ki = (pos * g + (pos % g)) * HD + d;
                let mut kp = k.clone();
                let mut km = k.clone();
                kp[ki] += eps;
                km[ki] -= eps;
                let num_k = ((loss_fn(&q, &kp, &v, &alpha, &beta)
                    - loss_fn(&q, &km, &v, &alpha, &beta))
                    / (2.0 * eps as f64)) as f32;
                max_err_k = max_err_k.max((dk[ki] - num_k).abs());

                let mut vp = v.clone();
                let mut vm = v.clone();
                vp[ki] += eps;
                vm[ki] -= eps;
                let num_v = ((loss_fn(&q, &k, &vp, &alpha, &beta)
                    - loss_fn(&q, &k, &vm, &alpha, &beta))
                    / (2.0 * eps as f64)) as f32;
                max_err_v = max_err_v.max((dv[ki] - num_v).abs());
            }
        }

        eprintln!(
            "[TEST finite_diff   ] max_abs: dq={max_err_q:.2e} dk={max_err_k:.2e} dv={max_err_v:.2e} da={max_err_a:.2e} db={max_err_b:.2e}"
        );
        assert!(max_err_q < 5e-4, "fd dq err {max_err_q:e}");
        assert!(max_err_k < 5e-4, "fd dk err {max_err_k:e}");
        assert!(max_err_v < 5e-4, "fd dv err {max_err_v:e}");
        assert!(max_err_a < 5e-4, "fd da err {max_err_a:e}");
        assert!(max_err_b < 5e-4, "fd db err {max_err_b:e}");
    }

    #[test]
    fn cross_bos_isolation_is_exact_zero_in_fwd_and_all_five_grads() {
        // Test BOTH mid-chunk BOS (pos 45 inside chunk 1) AND chunk-boundary BOS (pos 64).
        for &split_pos in &[45usize, 64usize] {
            let (b, t, h, g) = (1usize, 96usize, 4usize, 2usize);
            let docs = build_docs(b, t, &[&[0, split_pos]]);
            let mut q1 = splitmix_f32(5001 + split_pos as u64, b * t * h * HD, 1.0);
            let mut k1 = splitmix_f32(5002 + split_pos as u64, b * t * g * HD, 1.0);
            l2_normalize_rows(&mut q1, HD);
            l2_normalize_rows(&mut k1, HD);
            let v1 = splitmix_f32(5003 + split_pos as u64, b * t * g * HD, 0.5);
            let a1 = make_gate_vec(5004 + split_pos as u64, b * t * g, 0.2, 0.95);
            let b1 = make_gate_vec(5005 + split_pos as u64, b * t * g, 0.1, 0.9);
            let do_ = splitmix_f32(5006 + split_pos as u64, b * t * h * HD, 0.5);

            // Perturb everything strictly before split_pos.
            let mut q2 = q1.clone();
            let mut k2 = k1.clone();
            let mut v2 = v1.clone();
            let mut a2 = a1.clone();
            let mut b2 = b1.clone();
            let mut qp = splitmix_f32(6001, split_pos * h * HD, 1.0);
            let mut kp = splitmix_f32(6002, split_pos * g * HD, 1.0);
            l2_normalize_rows(&mut qp, HD);
            l2_normalize_rows(&mut kp, HD);
            q2[..split_pos * h * HD].copy_from_slice(&qp);
            k2[..split_pos * g * HD].copy_from_slice(&kp);
            v2[..split_pos * g * HD].copy_from_slice(&splitmix_f32(6003, split_pos * g * HD, 0.9));
            a2[..split_pos * g].copy_from_slice(&make_gate_vec(6004, split_pos * g, 0.05, 0.99));
            b2[..split_pos * g].copy_from_slice(&make_gate_vec(6005, split_pos * g, 0.05, 0.95));

            let (o1, s1, u1) = chunked_wy_cpu_forward(&q1, &k1, &v1, &a1, &b1, &docs, b, t, h, g);
            let (dq1, dk1, dv1, da1, db1) =
                chunked_wy_cpu_backward(&do_, &q1, &k1, &v1, &a1, &b1, &s1, &u1, &docs, b, t, h, g);
            let (o2, s2, u2) = chunked_wy_cpu_forward(&q2, &k2, &v2, &a2, &b2, &docs, b, t, h, g);
            let (dq2, dk2, dv2, da2, db2) =
                chunked_wy_cpu_backward(&do_, &q2, &k2, &v2, &a2, &b2, &s2, &u2, &docs, b, t, h, g);

            assert_eq!(
                max_abs(&o1[split_pos * h * HD..], &o2[split_pos * h * HD..]),
                0.0
            );
            assert_eq!(
                max_abs(&dq1[split_pos * h * HD..], &dq2[split_pos * h * HD..]),
                0.0
            );
            assert_eq!(
                max_abs(&dk1[split_pos * g * HD..], &dk2[split_pos * g * HD..]),
                0.0
            );
            assert_eq!(
                max_abs(&dv1[split_pos * g * HD..], &dv2[split_pos * g * HD..]),
                0.0
            );
            assert_eq!(max_abs(&da1[split_pos * g..], &da2[split_pos * g..]), 0.0);
            assert_eq!(max_abs(&db1[split_pos * g..], &db2[split_pos * g..]), 0.0);

            // Also test reverse isolation: perturbing dO AFTER split_pos must have 0.0 effect
            // on gradients strictly BEFORE split_pos.
            let mut do_2 = do_.clone();
            do_2[split_pos * h * HD..].copy_from_slice(&splitmix_f32(
                6100,
                (t - split_pos) * h * HD,
                0.7,
            ));
            let (dq3, dk3, dv3, da3, db3) = chunked_wy_cpu_backward(
                &do_2, &q1, &k1, &v1, &a1, &b1, &s1, &u1, &docs, b, t, h, g,
            );
            assert_eq!(
                max_abs(&dq1[..split_pos * h * HD], &dq3[..split_pos * h * HD]),
                0.0
            );
            assert_eq!(
                max_abs(&dk1[..split_pos * g * HD], &dk3[..split_pos * g * HD]),
                0.0
            );
            assert_eq!(
                max_abs(&dv1[..split_pos * g * HD], &dv3[..split_pos * g * HD]),
                0.0
            );
            assert_eq!(max_abs(&da1[..split_pos * g], &da3[..split_pos * g]), 0.0);
            assert_eq!(max_abs(&db1[..split_pos * g], &db3[..split_pos * g]), 0.0);
        }
    }

    #[test]
    fn burn_autodiff_end_to_end_on_flex_and_recurrent_step_consistency() {
        let dev = Device::flex().autodiff();
        let (b, t, h, g) = (2usize, 37usize, 4usize, 2usize);
        let docs = build_docs(b, t, &[&[0, 13, 32], &[0, 20]]);
        let mut q_vals = splitmix_f32(4101, b * t * h * HD, 1.0);
        let mut k_vals = splitmix_f32(4102, b * t * g * HD, 1.0);
        l2_normalize_rows(&mut q_vals, HD);
        l2_normalize_rows(&mut k_vals, HD);
        let v_vals = splitmix_f32(4103, b * t * g * HD, 0.5);
        let a_vals = make_gate_vec(4104, b * t * g, 0.2, 0.95);
        let b_vals = make_gate_vec(4105, b * t * g, 0.1, 0.9);
        let do_vals = splitmix_f32(4106, b * t * h * HD, 0.5);

        let doc_t = BT::<1, Int>::from_data(TensorData::new(docs.clone(), [b * t]), &dev);
        let q_t =
            BT::<4>::from_data(TensorData::new(q_vals.clone(), [b, t, h, HD]), &dev).require_grad();
        let k_t =
            BT::<4>::from_data(TensorData::new(k_vals.clone(), [b, t, g, HD]), &dev).require_grad();
        let v_t =
            BT::<4>::from_data(TensorData::new(v_vals.clone(), [b, t, g, HD]), &dev).require_grad();
        let a_t =
            BT::<3>::from_data(TensorData::new(a_vals.clone(), [b, t, g]), &dev).require_grad();
        let b_t =
            BT::<3>::from_data(TensorData::new(b_vals.clone(), [b, t, g]), &dev).require_grad();
        let do_t = BT::<4>::from_data(TensorData::new(do_vals.clone(), [b, t, h, HD]), &dev);

        let out_t = gated_deltanet_bshd_cube(
            q_t.clone(),
            k_t.clone(),
            v_t.clone(),
            a_t.clone(),
            b_t.clone(),
            &doc_t,
            AmpPrecision::F16,
        );
        let out_v = out_t.clone().into_data().try_into_vec::<f32>().unwrap();
        let grads = (out_t * do_t).sum().backward();
        let dq_v = q_t
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let dk_v = k_t
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let dv_v = v_t
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let da_v = a_t
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let db_v = b_t
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();

        let (out_wy, s_in, u) = chunked_wy_cpu_forward(
            &q_vals, &k_vals, &v_vals, &a_vals, &b_vals, &docs, b, t, h, g,
        );
        let (dq_wy, dk_wy, dv_wy, da_wy, db_wy) = chunked_wy_cpu_backward(
            &do_vals, &q_vals, &k_vals, &v_vals, &a_vals, &b_vals, &s_in, &u, &docs, b, t, h, g,
        );

        assert!(max_abs(&out_v, &out_wy) < 1e-5);
        assert!(max_abs(&dq_v, &dq_wy) < 1e-4);
        assert!(max_abs(&dk_v, &dk_wy) < 1e-4);
        assert!(max_abs(&dv_v, &dv_wy) < 1e-4);
        assert!(max_abs(&da_v, &da_wy) < 1e-4);
        assert!(max_abs(&db_v, &db_wy) < 1e-4);

        // Also test single-token decode step consistency across a 10-token single document.
        let dev_plain = Device::flex();
        let (bs, ts) = (1usize, 10usize);
        let doc_single = BT::<1, Int>::from_data(TensorData::new(vec![1i32; ts], [ts]), &dev_plain);
        let q_s = BT::<4>::from_data(
            TensorData::new(q_vals[..ts * h * HD].to_vec(), [bs, ts, h, HD]),
            &dev_plain,
        );
        let k_s = BT::<4>::from_data(
            TensorData::new(k_vals[..ts * g * HD].to_vec(), [bs, ts, g, HD]),
            &dev_plain,
        );
        let v_s = BT::<4>::from_data(
            TensorData::new(v_vals[..ts * g * HD].to_vec(), [bs, ts, g, HD]),
            &dev_plain,
        );
        let a_s = BT::<3>::from_data(
            TensorData::new(a_vals[..ts * g].to_vec(), [bs, ts, g]),
            &dev_plain,
        );
        let b_s = BT::<3>::from_data(
            TensorData::new(b_vals[..ts * g].to_vec(), [bs, ts, g]),
            &dev_plain,
        );
        let full_out = gated_deltanet_bshd_cube(
            q_s.clone(),
            k_s.clone(),
            v_s.clone(),
            a_s.clone(),
            b_s.clone(),
            &doc_single,
            AmpPrecision::F32,
        )
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();

        let mut st = BT::<4>::zeros([bs, g, HD, HD], &dev_plain);
        let mut step_outs = Vec::with_capacity(ts * h * HD);
        for pos in 0..ts {
            let qt = q_s
                .clone()
                .slice([0..1, pos..pos + 1, 0..h, 0..HD])
                .squeeze_dim::<3>(1);
            let kt = k_s
                .clone()
                .slice([0..1, pos..pos + 1, 0..g, 0..HD])
                .squeeze_dim::<3>(1);
            let vt = v_s
                .clone()
                .slice([0..1, pos..pos + 1, 0..g, 0..HD])
                .squeeze_dim::<3>(1);
            let at = if pos == 0 {
                BT::<2>::zeros([1, g], &dev_plain)
            } else {
                a_s.clone()
                    .slice([0..1, pos..pos + 1, 0..g])
                    .squeeze_dim::<2>(1)
            };
            let bt = b_s
                .clone()
                .slice([0..1, pos..pos + 1, 0..g])
                .squeeze_dim::<2>(1);
            let (ot, next_st) = gated_deltanet_recurrent_step(st, qt, kt, vt, at, bt);
            st = next_st;
            step_outs.extend(ot.into_data().try_into_vec::<f32>().unwrap());
        }
        assert!(max_abs(&full_out, &step_outs) < 1e-6);
    }
}
