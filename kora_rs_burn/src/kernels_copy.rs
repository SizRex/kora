//! Fused Streaming Tiled `DualCopyDoc + Witness` CubeCL 0.11.4 GPU kernels (Forward + Exact
//! Analytic Backward) for Kora v3.0.
//!
//! Eliminates all quadratic `[B, T, T]` score, mask, probability, and feature materialization
//! across both pointer heads (`H = 2`, `D = 32`), reducing device working memory from `O(B * T^2)`
//! to `O(B * T)` while matching the exact FP32 Burn reference to `< 2e-5` relative error.
//!
//! Hardware contract (AMD Radeon RX 7900 XTX / gfx1100, Vulkan SPIR-V, Wave32, 32 KiB max LDS):
//! - Tiled `4 x 32` (`128` threads) workgroups stream `32`-source LDS panels padded to stride `33`
//!   to eliminate 32-way LDS bank conflicts and provide 4x global memory reuse on `k_h`, `v`, `q`,
//!   and `d_out`.
//! - Peak LDS per workgroup is `12,864` bytes (`12.56 KiB`, `< 40%` of the `32 KiB` limit).
//! - Maximum storage buffer bindings per kernel dispatch is `10` (zero read/write aliasing).
//! - Deterministic exact analytic backward across all 9 differentiable inputs with zero
//!   floating-point atomics and explicit LDS tree reductions (no fixed-subgroup-width assumptions).

#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::manual_range_contains,
    clippy::manual_div_ceil,
    clippy::collapsible_if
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
    Backend, Dispatch, backend_extension,
    tensor::{FloatTensor, IntTensor},
};
use burn::cubecl;
use burn::cubecl::prelude::*;
use burn::tensor::{DType, Device, FloatDType, Int, Shape, Tensor as BT, TensorData};

use crate::kernels::is_cube_device;

const PACK_THREADS: u32 = 256;
const SCALAR_REDUCE_BLOCKS: usize = 16;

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

/// Build the per-token document start array `[B * T]` from `DocumentLayout::rel_cpu`.
pub fn build_doc_start_cpu(rel_cpu: &[usize], batch: usize, seq_len: usize) -> Vec<i32> {
    assert_eq!(rel_cpu.len(), batch * seq_len);
    let mut doc_start = Vec::with_capacity(batch * seq_len);
    for bi in 0..batch {
        let base = bi * seq_len;
        for q in 0..seq_len {
            let rel = rel_cpu[base + q];
            assert!(
                rel <= q,
                "invalid relative position {rel} at query {q} in batch {bi}"
            );
            doc_start.push((q - rel) as i32);
        }
    }
    doc_start
}

/// Pack host metadata `[ids, prev1, prev2, targets, doc_start, doc_end]` into flat `[B * T, 6]`
/// I32 and validate all document bounds before kernel dispatch.
fn pack_meta_host(
    ids_cpu: &[u32],
    prev1_cpu: &[u32],
    prev2_cpu: &[u32],
    targets_cpu: &[u32],
    doc_start_cpu: &[i32],
    batch: usize,
    seq_len: usize,
) -> Vec<i32> {
    let m = batch * seq_len;
    assert_eq!(ids_cpu.len(), m, "ids_cpu length mismatch");
    assert_eq!(prev1_cpu.len(), m, "prev1_cpu length mismatch");
    assert_eq!(prev2_cpu.len(), m, "prev2_cpu length mismatch");
    assert_eq!(targets_cpu.len(), m, "targets_cpu length mismatch");
    assert_eq!(doc_start_cpu.len(), m, "doc_start_cpu length mismatch");

    let mut doc_end = vec![0i32; m];
    for bi in 0..batch {
        let base = bi * seq_len;
        let mut monotonic = true;
        for q in 0..seq_len {
            let ds = doc_start_cpu[base + q];
            assert!(
                ds >= 0 && (ds as usize) <= q,
                "doc_start[{bi}, {q}] = {ds} out of range 0..={q}"
            );
            if q > 0 && ds < doc_start_cpu[base + q - 1] {
                monotonic = false;
            }
        }
        if monotonic {
            for s in (0..seq_len).rev() {
                if s + 1 < seq_len && (doc_start_cpu[base + s + 1] as usize) <= s {
                    doc_end[base + s] = doc_end[base + s + 1];
                } else {
                    doc_end[base + s] = s as i32;
                }
            }
        } else {
            let last = (seq_len - 1) as i32;
            for s in 0..seq_len {
                doc_end[base + s] = last;
            }
        }
    }

    let mut meta = Vec::with_capacity(m * 6);
    for i in 0..m {
        meta.push(ids_cpu[i] as i32);
        meta.push(prev1_cpu[i] as i32);
        meta.push(prev2_cpu[i] as i32);
        meta.push(targets_cpu[i] as i32);
        meta.push(doc_start_cpu[i]);
        meta.push(doc_end[i]);
    }
    meta
}

// ============================================================================
// Device Helpers
// ============================================================================

#[cube]
fn clamp_sym(x: f32, bound: f32) -> f32 {
    let mut y = x;
    if y < -bound {
        y = -bound;
    }
    if y > bound {
        y = bound;
    }
    y
}

#[cube]
fn is_legal_pair(
    meta: &Tensor<i32>,
    b_base: usize,
    qi: usize,
    si: usize,
    bos: i32,
    missing: i32,
) -> bool {
    let qt = (b_base + qi) * 6usize;
    let st = (b_base + si) * 6usize;
    let q_id = meta[qt];
    let q_ds = meta[qt + 4usize] as usize;
    let s_id = meta[st];
    let s_p1 = meta[st + 1usize];
    si <= qi && si >= q_ds && q_id != bos && s_id != bos && s_id != missing && s_p1 != missing
}

#[cube]
fn eval_sc0_global(
    q: &Tensor<f32>,
    k_h: &Tensor<f32>,
    row_cfg: &Tensor<f32>,
    params: &Tensor<f32>,
    meta: &Tensor<i32>,
    b_base: usize,
    h: usize,
    qi: usize,
    si: usize,
    bos: i32,
    missing: i32,
) -> f32 {
    let q_tok = b_base + qi;
    let s_tok = b_base + si;
    let q_row = q_tok * 2usize + h;
    let s_row = s_tok * 2usize + h;
    let q_off = q_row * 32usize;
    let s_off = s_row * 32usize;
    let mut dot = 0.0f32;
    for c in 0..32usize {
        dot += q[q_off + c] * k_h[s_off + c];
    }
    let qt = q_tok * 6usize;
    let st = s_tok * 6usize;
    let q_id = meta[qt];
    let q_p1 = meta[qt + 1usize];
    let s_p1 = meta[st + 1usize];
    let s_p2 = meta[st + 2usize];
    let same = q_id == s_p1 && s_p1 != bos && s_p1 != missing;
    let conf = same && s_p2 != missing;
    let two = conf && q_p1 == s_p2;
    let rc = q_row * 4usize;
    let mut sc0 = dot * params[h] + row_cfg[rc] * ((qi - si) as f32).log1p();
    if same {
        sc0 += params[2usize + h];
    }
    if two {
        sc0 += params[4usize + h];
    }
    if qi == si {
        sc0 += row_cfg[rc + 1usize];
    }
    sc0
}

/// Evaluate sparse Witness successor gradient `g0(r, s) = prev_n_legal[r + 1] * d_ratio(r + 1, s + 1)`
/// for a verified legal+confirmed successor pair `(qn, sn) = (r + 1, s + 1)` given `p0_prev = p0(r, s)`.
#[cube]
fn eval_next_g0_global(
    q: &Tensor<f32>,
    k_h: &Tensor<f32>,
    v: &Tensor<f32>,
    row_cfg: &Tensor<f32>,
    params: &Tensor<f32>,
    meta: &Tensor<i32>,
    d_out: &Tensor<f32>,
    bwd_state: &Tensor<f32>,
    b_base: usize,
    h: usize,
    qn: usize,
    sn: usize,
    p0_prev: f32,
    bos: i32,
    missing: i32,
) -> f32 {
    let qn_tok = b_base + qn;
    let sn_tok = b_base + sn;
    let qn_row = qn_tok * 2usize + h;
    let sn_row = sn_tok * 2usize + h;
    let rc = qn_row * 4usize;
    let prev_n = row_cfg[rc + 2usize];
    let pres = row_cfg[rc + 3usize];

    let ratio = p0_prev * prev_n;
    let raw_local = ratio.log1p() - std::f32::consts::LN_2;
    let local = if raw_local > 3.0f32 {
        3.0f32
    } else {
        raw_local
    };
    let sc0 = eval_sc0_global(
        q, k_h, row_cfg, params, meta, b_base, h, qn, sn, bos, missing,
    );
    let credit = params[6usize + h];
    let sc = sc0 + local * credit;

    let bs = qn_row * 12usize;
    let hits = bwd_state[bs + 1usize];
    let peak_raw = bwd_state[bs + 2usize];
    let den1 = bwd_state[bs + 3usize];
    let mass_sum = bwd_state[bs + 4usize];
    let peak_ties = bwd_state[bs + 6usize];
    let att_ties = bwd_state[bs + 7usize];
    let d1 = bwd_state[bs + 8usize];

    let p = (sc - peak_raw).exp() / den1;
    let max_att = 1.0f32 / den1;

    let do_off = qn_row * 36usize;
    let v_off = sn_row * 32usize;
    let mut a_val = 0.0f32;
    for c in 0..32usize {
        a_val += d_out[do_off + c] * v[v_off + c];
    }
    let qn_tgt = meta[qn_tok * 6usize + 3usize];
    let sn_id = meta[sn_tok * 6usize];
    if qn_tgt != bos && sn_id == qn_tgt {
        a_val += d_out[do_off + 35usize];
    }

    let mut d_sc = p * (a_val - d1);
    let peak_tol = 2.0e-7f32 * (1.0f32 + peak_raw.abs());
    let is_peak = (peak_raw - sc).abs() <= peak_tol;
    if is_peak && peak_raw >= -1.0e4f32 && peak_raw <= 1.0e4f32 {
        d_sc += d_out[do_off + 32usize] * pres / peak_ties;
    }
    if max_att >= 1.0e-6f32 {
        let w_att = if is_peak { 1.0f32 / att_ties } else { 0.0f32 };
        d_sc += d_out[do_off + 33usize] * pres * (w_att - p);
    }

    let mut d_ratio = 0.0f32;
    if raw_local <= 3.0f32 {
        d_ratio += (d_sc * credit) / (1.0f32 + ratio);
    }
    let lift_raw = mass_sum.log1p() - hits.log1p();
    if lift_raw >= -3.0f32 && lift_raw <= 3.0f32 {
        d_ratio += d_out[do_off + 34usize] / (1.0f32 + mass_sum);
    }
    prev_n * d_ratio
}

// ============================================================================
// Packing / Reduction Utility Kernels
// ============================================================================

/// Pack `[rec, self_bias, prev_n_legal, present]` into `row_cfg[B*T*2, 4]` and
/// `[scale, beta1, beta2, credit]` into `params[8]` (9 bindings, 0 B LDS).
#[cube(launch_unchecked)]
fn pack_fwd_cfg_kernel(
    rec: &Tensor<f32>,
    self_bias: &Tensor<f32>,
    row_aux: &Tensor<f32>,
    scale: &Tensor<f32>,
    beta1: &Tensor<f32>,
    beta2: &Tensor<f32>,
    credit: &Tensor<f32>,
    row_cfg: &mut Tensor<f32>,
    params: &mut Tensor<f32>,
    n_rows: usize,
) {
    let row = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if row < n_rows {
        let tok = row / 2usize;
        let off = row * 4usize;
        row_cfg[off] = rec[row];
        row_cfg[off + 1usize] = self_bias[row];
        row_cfg[off + 2usize] = row_aux[tok * 2usize];
        row_cfg[off + 3usize] = row_aux[tok * 2usize + 1usize];
        if row == 0usize {
            params[0usize] = scale[0usize];
            params[1usize] = scale[1usize];
            params[2usize] = beta1[0usize];
            params[3usize] = beta1[1usize];
            params[4usize] = beta2[0usize];
            params[5usize] = beta2[1usize];
            params[6usize] = credit[0usize];
            params[7usize] = credit[1usize];
        }
    }
}

/// Unpack `d_rec[B, T, 2]` and `d_self_bias[B, T, 2]` from `d_row_ctrl[B*T*2, 6]` (3 bindings).
#[cube(launch_unchecked)]
fn unpack_d_rec_self_kernel(
    d_row_ctrl: &Tensor<f32>,
    d_rec: &mut Tensor<f32>,
    d_self_bias: &mut Tensor<f32>,
    n_rows: usize,
) {
    let row = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if row < n_rows {
        let off = row * 6usize;
        d_rec[row] = d_row_ctrl[off];
        d_self_bias[row] = d_row_ctrl[off + 1usize];
    }
}

/// Deterministic Stage-1 reducer for `[d_scale, d_beta1, d_beta2, d_credit]` per head
/// (2 bindings, 4 KiB LDS, zero atomics).
#[cube(launch_unchecked)]
fn reduce_d_scalars_stage1_kernel(
    d_row_ctrl: &Tensor<f32>,
    partial: &mut Tensor<f32>,
    m: usize,
    chunk: usize,
) {
    let blk = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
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
    let mut tok = start + lane;
    while tok < end {
        let off = (tok * 2usize + h) * 6usize;
        a0 += d_row_ctrl[off + 2usize];
        a1 += d_row_ctrl[off + 3usize];
        a2 += d_row_ctrl[off + 4usize];
        a3 += d_row_ctrl[off + 5usize];
        tok += 256usize;
    }
    s0[lane] = a0;
    s1[lane] = a1;
    s2[lane] = a2;
    s3[lane] = a3;
    sync_cube();

    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let v0 = s0[lane] + s0[lane + step];
            let v1 = s1[lane] + s1[lane + step];
            let v2 = s2[lane] + s2[lane + step];
            let v3 = s3[lane] + s3[lane + step];
            s0[lane] = v0;
            s1[lane] = v1;
            s2[lane] = v2;
            s3[lane] = v3;
        }
        sync_cube();
        step /= 2usize;
    }
    if lane == 0usize {
        let p_off = (blk * 2usize + h) * 4usize;
        partial[p_off] = s0[0usize];
        partial[p_off + 1usize] = s1[0usize];
        partial[p_off + 2usize] = s2[0usize];
        partial[p_off + 3usize] = s3[0usize];
    }
}

/// Deterministic Stage-2 reducer writing `[d_scale, d_beta1, d_beta2, d_credit]` (5 bindings).
#[cube(launch_unchecked)]
fn reduce_d_scalars_stage2_kernel(
    partial: &Tensor<f32>,
    d_scale: &mut Tensor<f32>,
    d_beta1: &mut Tensor<f32>,
    d_beta2: &mut Tensor<f32>,
    d_credit: &mut Tensor<f32>,
    blocks: usize,
) {
    let h = UNIT_POS_X as usize;
    if h < 2usize {
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for blk in 0..blocks {
            let p_off = (blk * 2usize + h) * 4usize;
            a0 += partial[p_off];
            a1 += partial[p_off + 1usize];
            a2 += partial[p_off + 2usize];
            a3 += partial[p_off + 3usize];
        }
        d_scale[h] = a0;
        d_beta1[h] = a1;
        d_beta2[h] = a2;
        d_credit[h] = a3;
    }
}

// ============================================================================
// Forward Pass 1: Tiled Base Alignment `l0` and Confirmed Hit Count `hits`
// ============================================================================

/// Streaming tiled `4 x 32` Pass 1: computes `pass1[row_q] = [l0, hits]` with zero `[B, T, T]`
/// allocations (6 storage bindings, 6,656 B LDS).
#[cube(launch_unchecked)]
fn copy_doc_fwd_pass1_kernel(
    q: &Tensor<f32>,
    k_h: &Tensor<f32>,
    row_cfg: &Tensor<f32>,
    params: &Tensor<f32>,
    meta: &Tensor<i32>,
    pass1: &mut Tensor<f32>,
    b: usize,
    t: usize,
    bos: i32,
    missing: i32,
) {
    let q_blocks = (t + 3usize) / 4usize;
    let total_jobs = b * 2usize * q_blocks;
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= total_jobs {
        terminate!();
    }

    let q_blk = job % q_blocks;
    let bh = job / q_blocks;
    let h = bh % 2usize;
    let b_idx = bh / 2usize;
    let b_base = b_idx * t;
    let q_base = q_blk * 4usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let ty_base = ty * 32usize;
    let slot = ty_base + tx;
    let qi = q_base + ty;
    let q_valid = qi < t;

    let mut s_q = Shared::<[f32]>::new_slice(128usize);
    let mut s_k = Shared::<[f32]>::new_slice(1056usize);
    let mut s_ids = Shared::<[i32]>::new_slice(32usize);
    let mut s_p1 = Shared::<[i32]>::new_slice(32usize);
    let mut s_p2 = Shared::<[i32]>::new_slice(32usize);
    let mut s_red = Shared::<[f32]>::new_slice(128usize);
    let mut s_leg = Shared::<[f32]>::new_slice(128usize);
    let mut s_hits = Shared::<[f32]>::new_slice(128usize);

    if q_valid {
        let q_row = (b_base + qi) * 2usize + h;
        s_q[slot] = q[q_row * 32usize + tx];
    } else {
        s_q[slot] = 0.0f32;
    }
    sync_cube();

    let mut q_id = bos;
    let mut q_p1 = missing;
    let mut q_ds = 0usize;
    let mut rec_q = 0.0f32;
    let mut self_q = 0.0f32;
    if q_valid {
        let qt = (b_base + qi) * 6usize;
        q_id = meta[qt];
        q_p1 = meta[qt + 1usize];
        q_ds = meta[qt + 4usize] as usize;
        let rc = ((b_base + qi) * 2usize + h) * 4usize;
        rec_q = row_cfg[rc];
        self_q = row_cfg[rc + 1usize];
    }
    let sc_scale = params[h];
    let sc_b1 = params[2usize + h];
    let sc_b2 = params[4usize + h];

    let max_q = if q_base + 3usize < t {
        q_base + 3usize
    } else {
        t - 1usize
    };
    let mut min_ds = max_q;
    for k in 0..4usize {
        let qk = q_base + k;
        if qk < t {
            let dsk = meta[(b_base + qk) * 6usize + 4usize] as usize;
            if dsk < min_ds {
                min_ds = dsk;
            }
        }
    }

    let mut m0 = 0.0f32;
    let mut den0 = 0.0f32;
    let mut count0 = 0.0f32;
    let mut hits0 = 0.0f32;

    let mut s_tile = min_ds;
    while s_tile <= max_q {
        let mut r = ty;
        while r < 32usize {
            let si_load = s_tile + r;
            if si_load <= max_q {
                let s_row = (b_base + si_load) * 2usize + h;
                s_k[r * 33usize + tx] = k_h[s_row * 32usize + tx];
            } else {
                s_k[r * 33usize + tx] = 0.0f32;
            }
            r += 4usize;
        }
        let si_meta = s_tile + tx;
        if ty == 0usize {
            s_ids[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize]
            } else {
                missing
            };
        }
        if ty == 1usize {
            s_p1[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize + 1usize]
            } else {
                missing
            };
        }
        if ty == 2usize {
            s_p2[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize + 2usize]
            } else {
                missing
            };
        }
        sync_cube();

        let si = s_tile + tx;
        let s_id = s_ids[tx];
        let s_p1_val = s_p1[tx];
        let s_p2_val = s_p2[tx];
        let is_leg = q_valid
            && si <= qi
            && si >= q_ds
            && q_id != bos
            && s_id != bos
            && s_id != missing
            && s_p1_val != missing;

        let mut sc0 = 0.0f32;
        let mut conf_f = 0.0f32;
        if is_leg {
            let mut dot = 0.0f32;
            let k_off = tx * 33usize;
            for c in 0..32usize {
                dot += s_q[ty_base + c] * s_k[k_off + c];
            }
            let same = q_id == s_p1_val && s_p1_val != bos && s_p1_val != missing;
            let conf = same && s_p2_val != missing;
            let two = conf && q_p1 == s_p2_val;
            let mut sv = dot * sc_scale + rec_q * ((qi - si) as f32).log1p();
            if same {
                sv += sc_b1;
            }
            if two {
                sv += sc_b2;
            }
            if qi == si {
                sv += self_q;
            }
            sc0 = sv;
            if conf {
                conf_f = 1.0f32;
            }
        }
        s_red[slot] = sc0;
        s_leg[slot] = if is_leg { 1.0f32 } else { 0.0f32 };
        s_hits[slot] = conf_f;
        sync_cube();

        let mut step = 16usize;
        while step > 0usize {
            if tx < step {
                let la = s_leg[slot];
                let lb = s_leg[slot + step];
                let a = s_red[slot];
                let bv = s_red[slot + step];
                let mx = if la > 0.0f32 && lb > 0.0f32 {
                    if bv > a { bv } else { a }
                } else if lb > 0.0f32 {
                    bv
                } else {
                    a
                };
                s_red[slot] = mx;
                s_leg[slot] = la + lb;
                let hc = s_hits[slot] + s_hits[slot + step];
                s_hits[slot] = hc;
            }
            sync_cube();
            step /= 2usize;
        }
        let tile_m = s_red[ty_base];
        let tile_c = s_leg[ty_base];
        let tile_h = s_hits[ty_base];
        sync_cube();

        s_red[slot] = if is_leg { (sc0 - tile_m).exp() } else { 0.0f32 };
        sync_cube();

        let mut step2 = 16usize;
        while step2 > 0usize {
            if tx < step2 {
                let vs = s_red[slot] + s_red[slot + step2];
                s_red[slot] = vs;
            }
            sync_cube();
            step2 /= 2usize;
        }
        if tx == 0usize && tile_c > 0.0f32 {
            let td = s_red[ty_base];
            if count0 == 0.0f32 {
                m0 = tile_m;
                den0 = td;
            } else if tile_m > m0 {
                den0 = den0 * (m0 - tile_m).exp() + td;
                m0 = tile_m;
            } else {
                den0 += td * (tile_m - m0).exp();
            }
            count0 += tile_c;
            hits0 += tile_h;
        }
        sync_cube();
        s_tile += 32usize;
    }

    if tx == 0usize && q_valid {
        let row_q = (b_base + qi) * 2usize + h;
        pass1[row_q * 2usize] = if count0 > 0.0f32 {
            m0 + den0.ln()
        } else {
            0.0f32
        };
        pass1[row_q * 2usize + 1usize] = hits0;
    }
}

// ============================================================================
// Forward Pass 2: Tiled Witness-Lifted Softmax + Packed Outputs `[ctx(32), peak, sharp, lift, mass]`
// ============================================================================

/// Streaming tiled `4 x 32` Pass 2: computes packed `out[B, T, 2, 36]` and compact
/// `saved[B*T*2, 6]` (`[l0, hits, peak_raw, den1, mass_sum, has_legal]`)
/// (9 storage bindings, 12,864 B LDS).
#[cube(launch_unchecked)]
fn copy_doc_fwd_pass2_kernel(
    q: &Tensor<f32>,
    k_h: &Tensor<f32>,
    v: &Tensor<f32>,
    row_cfg: &Tensor<f32>,
    params: &Tensor<f32>,
    meta: &Tensor<i32>,
    pass1: &Tensor<f32>,
    out: &mut Tensor<f32>,
    saved: &mut Tensor<f32>,
    b: usize,
    t: usize,
    bos: i32,
    missing: i32,
) {
    let q_blocks = (t + 3usize) / 4usize;
    let total_jobs = b * 2usize * q_blocks;
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= total_jobs {
        terminate!();
    }

    let q_blk = job % q_blocks;
    let bh = job / q_blocks;
    let h = bh % 2usize;
    let b_idx = bh / 2usize;
    let b_base = b_idx * t;
    let q_base = q_blk * 4usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let ty_base = ty * 32usize;
    let slot = ty_base + tx;
    let qi = q_base + ty;
    let q_valid = qi < t;

    let mut s_q = Shared::<[f32]>::new_slice(128usize);
    let mut s_q_prev = Shared::<[f32]>::new_slice(128usize);
    let mut s_k = Shared::<[f32]>::new_slice(1056usize);
    let mut s_v = Shared::<[f32]>::new_slice(1056usize);
    let mut s_ids = Shared::<[i32]>::new_slice(32usize);
    let mut s_p1 = Shared::<[i32]>::new_slice(32usize);
    let mut s_p2 = Shared::<[i32]>::new_slice(32usize);
    let mut s_w = Shared::<[f32]>::new_slice(128usize);
    let mut s_red = Shared::<[f32]>::new_slice(128usize);
    let mut s_leg = Shared::<[f32]>::new_slice(128usize);
    let mut s_ratio = Shared::<[f32]>::new_slice(128usize);
    let mut s_mass = Shared::<[f32]>::new_slice(128usize);
    let mut s_bcast = Shared::<[f32]>::new_slice(16usize);

    if q_valid {
        let q_row = (b_base + qi) * 2usize + h;
        s_q[slot] = q[q_row * 32usize + tx];
        if qi > 0usize {
            s_q_prev[slot] = q[(q_row - 2usize) * 32usize + tx];
        } else {
            s_q_prev[slot] = 0.0f32;
        }
    } else {
        s_q[slot] = 0.0f32;
        s_q_prev[slot] = 0.0f32;
    }
    sync_cube();

    let mut q_id = bos;
    let mut q_p1 = missing;
    let mut q_tgt = bos;
    let mut q_ds = 0usize;
    let mut rec_q = 0.0f32;
    let mut self_q = 0.0f32;
    let mut prev_n_q = 0.0f32;
    let mut pres_q = 0.0f32;
    let mut rec_q_prev = 0.0f32;
    let mut self_q_prev = 0.0f32;
    let mut l0_prev = 0.0f32;
    if q_valid {
        let qt = (b_base + qi) * 6usize;
        q_id = meta[qt];
        q_p1 = meta[qt + 1usize];
        q_tgt = meta[qt + 3usize];
        q_ds = meta[qt + 4usize] as usize;
        let q_row = (b_base + qi) * 2usize + h;
        let rc = q_row * 4usize;
        rec_q = row_cfg[rc];
        self_q = row_cfg[rc + 1usize];
        prev_n_q = row_cfg[rc + 2usize];
        pres_q = row_cfg[rc + 3usize];
        if qi > 0usize {
            let p_row = q_row - 2usize;
            let prc = p_row * 4usize;
            rec_q_prev = row_cfg[prc];
            self_q_prev = row_cfg[prc + 1usize];
            l0_prev = pass1[p_row * 2usize];
        }
    }
    let sc_scale = params[h];
    let sc_b1 = params[2usize + h];
    let sc_b2 = params[4usize + h];
    let sc_credit = params[6usize + h];

    let max_q = if q_base + 3usize < t {
        q_base + 3usize
    } else {
        t - 1usize
    };
    let mut min_ds = max_q;
    for k in 0..4usize {
        let qk = q_base + k;
        if qk < t {
            let dsk = meta[(b_base + qk) * 6usize + 4usize] as usize;
            if dsk < min_ds {
                min_ds = dsk;
            }
        }
    }

    let mut m1 = 0.0f32;
    let mut den1 = 0.0f32;
    let mut mass_num1 = 0.0f32;
    let mut mass_sum1 = 0.0f32;
    let mut count1 = 0.0f32;
    let mut acc_ctx = 0.0f32;

    let mut s_tile = min_ds;
    while s_tile <= max_q {
        let mut r = ty;
        while r < 32usize {
            let si_load = s_tile + r;
            let dst_off = r * 33usize + tx;
            if si_load <= max_q {
                let s_off = ((b_base + si_load) * 2usize + h) * 32usize + tx;
                s_k[dst_off] = k_h[s_off];
                s_v[dst_off] = v[s_off];
            } else {
                s_k[dst_off] = 0.0f32;
                s_v[dst_off] = 0.0f32;
            }
            r += 4usize;
        }
        let si_meta = s_tile + tx;
        if ty == 0usize {
            s_ids[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize]
            } else {
                missing
            };
        }
        if ty == 1usize {
            s_p1[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize + 1usize]
            } else {
                missing
            };
        }
        if ty == 2usize {
            s_p2[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize + 2usize]
            } else {
                missing
            };
        }
        sync_cube();

        let si = s_tile + tx;
        let s_id = s_ids[tx];
        let s_p1_val = s_p1[tx];
        let s_p2_val = s_p2[tx];
        let is_leg = q_valid
            && si <= qi
            && si >= q_ds
            && q_id != bos
            && s_id != bos
            && s_id != missing
            && s_p1_val != missing;

        let mut sc = 0.0f32;
        let mut ratio = 0.0f32;
        if is_leg {
            let mut dot = 0.0f32;
            let k_off = tx * 33usize;
            for c in 0..32usize {
                dot += s_q[ty_base + c] * s_k[k_off + c];
            }
            let same = q_id == s_p1_val && s_p1_val != bos && s_p1_val != missing;
            let conf = same && s_p2_val != missing;
            let two = conf && q_p1 == s_p2_val;
            let mut sc0 = dot * sc_scale + rec_q * ((qi - si) as f32).log1p();
            if same {
                sc0 += sc_b1;
            }
            if two {
                sc0 += sc_b2;
            }
            if qi == si {
                sc0 += self_q;
            }
            sc = sc0;
            if conf {
                if qi > 0usize && si > 0usize {
                    if is_legal_pair(meta, b_base, qi - 1usize, si - 1usize, bos, missing) {
                        let mut pdot = 0.0f32;
                        if tx > 0usize {
                            let pk_off = (tx - 1usize) * 33usize;
                            for c in 0..32usize {
                                pdot += s_q_prev[ty_base + c] * s_k[pk_off + c];
                            }
                        } else {
                            let ps_off = ((b_base + si - 1usize) * 2usize + h) * 32usize;
                            for c in 0..32usize {
                                pdot += s_q_prev[ty_base + c] * k_h[ps_off + c];
                            }
                        }
                        let pqt = (b_base + qi - 1usize) * 6usize;
                        let pst = (b_base + si - 1usize) * 6usize;
                        let pq_id = meta[pqt];
                        let pq_p1 = meta[pqt + 1usize];
                        let ps_p1 = meta[pst + 1usize];
                        let ps_p2 = meta[pst + 2usize];
                        let psame = pq_id == ps_p1 && ps_p1 != bos && ps_p1 != missing;
                        let pconf = psame && ps_p2 != missing;
                        let ptwo = pconf && pq_p1 == ps_p2;
                        let mut psc = pdot * sc_scale + rec_q_prev * ((qi - si) as f32).log1p();
                        if psame {
                            psc += sc_b1;
                        }
                        if ptwo {
                            psc += sc_b2;
                        }
                        if qi == si {
                            psc += self_q_prev;
                        }
                        ratio = (psc - l0_prev).exp() * prev_n_q;
                    }
                }
                let raw_local = ratio.log1p() - std::f32::consts::LN_2;
                let local = if raw_local > 3.0f32 {
                    3.0f32
                } else {
                    raw_local
                };
                sc = sc0 + local * sc_credit;
            }
        }
        s_red[slot] = sc;
        s_leg[slot] = if is_leg { 1.0f32 } else { 0.0f32 };
        s_ratio[slot] = ratio;
        sync_cube();

        let mut step = 16usize;
        while step > 0usize {
            if tx < step {
                let la = s_leg[slot];
                let lb = s_leg[slot + step];
                let a = s_red[slot];
                let bv = s_red[slot + step];
                let mx = if la > 0.0f32 && lb > 0.0f32 {
                    if bv > a { bv } else { a }
                } else if lb > 0.0f32 {
                    bv
                } else {
                    a
                };
                s_red[slot] = mx;
                s_leg[slot] = la + lb;
                let rs = s_ratio[slot] + s_ratio[slot + step];
                s_ratio[slot] = rs;
            }
            sync_cube();
            step /= 2usize;
        }

        if tx == 0usize {
            let tc = s_leg[ty_base];
            let bc = ty * 4usize;
            if tc > 0.0f32 {
                let tm = s_red[ty_base];
                let mut m_new = m1;
                let mut alpha_old = 1.0f32;
                if count1 == 0.0f32 {
                    m_new = tm;
                    alpha_old = 0.0f32;
                } else if tm > m1 {
                    m_new = tm;
                    alpha_old = (m1 - tm).exp();
                }
                s_bcast[bc] = m_new;
                s_bcast[bc + 1usize] = alpha_old;
                s_bcast[bc + 2usize] = 1.0f32;
                s_bcast[bc + 3usize] = tc;
                mass_sum1 += s_ratio[ty_base];
            } else {
                s_bcast[bc] = m1;
                s_bcast[bc + 1usize] = 1.0f32;
                s_bcast[bc + 2usize] = 0.0f32;
                s_bcast[bc + 3usize] = 0.0f32;
            }
        }
        sync_cube();

        let bc = ty * 4usize;
        let m_new = s_bcast[bc];
        let alpha_old = s_bcast[bc + 1usize];
        let has_tile = s_bcast[bc + 2usize];
        let w = if is_leg && has_tile > 0.0f32 {
            (sc - m_new).exp()
        } else {
            0.0f32
        };
        let tm_val = if is_leg && has_tile > 0.0f32 && q_tgt != bos && s_id == q_tgt {
            w
        } else {
            0.0f32
        };
        s_w[slot] = w;
        s_red[slot] = w;
        s_mass[slot] = tm_val;
        sync_cube();

        if has_tile > 0.0f32 {
            acc_ctx *= alpha_old;
            for j in 0..32usize {
                acc_ctx += s_w[ty_base + j] * s_v[j * 33usize + tx];
            }
        }

        let mut step2 = 16usize;
        while step2 > 0usize {
            if tx < step2 {
                let vs = s_red[slot] + s_red[slot + step2];
                s_red[slot] = vs;
                let ms = s_mass[slot] + s_mass[slot + step2];
                s_mass[slot] = ms;
            }
            sync_cube();
            step2 /= 2usize;
        }
        if tx == 0usize && has_tile > 0.0f32 {
            den1 = den1 * alpha_old + s_red[ty_base];
            mass_num1 = mass_num1 * alpha_old + s_mass[ty_base];
            m1 = m_new;
            count1 += s_bcast[bc + 3usize];
        }
        sync_cube();
        s_tile += 32usize;
    }

    if tx == 0usize {
        s_bcast[ty * 4usize] = if count1 > 0.0f32 { den1 } else { 1.0f32 };
    }
    sync_cube();

    if q_valid {
        let row_q = (b_base + qi) * 2usize + h;
        let safe_den = s_bcast[ty * 4usize];
        let out_off = row_q * 36usize;
        out[out_off + tx] = acc_ctx / safe_den;
        if tx == 0usize {
            let live = count1 > 0.0f32;
            let peak_out = if live {
                clamp_sym(m1, 1.0e4f32) * pres_q
            } else {
                0.0f32
            };
            let max_att = if live { 1.0f32 / den1 } else { 0.0f32 };
            let att_floor = if max_att < 1.0e-6f32 {
                1.0e-6f32
            } else {
                max_att
            };
            let sharp_out = if live {
                att_floor.ln() * pres_q
            } else {
                0.0f32
            };
            let l0_q = pass1[row_q * 2usize];
            let hits_q = pass1[row_q * 2usize + 1usize];
            let lift_out = clamp_sym(mass_sum1.log1p() - hits_q.log1p(), 3.0f32);
            let mass_out = if live { mass_num1 / den1 } else { 0.0f32 };

            out[out_off + 32usize] = peak_out;
            out[out_off + 33usize] = sharp_out;
            out[out_off + 34usize] = lift_out;
            out[out_off + 35usize] = mass_out;

            let sv = row_q * 6usize;
            saved[sv] = l0_q;
            saved[sv + 1usize] = hits_q;
            saved[sv + 2usize] = m1;
            saved[sv + 3usize] = safe_den;
            saved[sv + 4usize] = mass_sum1;
            saved[sv + 5usize] = if live { 1.0f32 } else { 0.0f32 };
        }
    }
}

// ============================================================================
// Backward Step 1: Legal Tie Counts (`peak_ties`, `att_ties`) and `D1`
// ============================================================================

/// Streaming tiled `4 x 32` Backward Step 1: copies `saved[0..6]` and computes
/// `[peak_ties, att_ties, d1]` into `ties_out[B*T*2, 9]` (9 bindings, 6,656 B LDS).
#[cube(launch_unchecked)]
fn copy_doc_bwd_ties_kernel(
    q: &Tensor<f32>,
    k_h: &Tensor<f32>,
    row_cfg: &Tensor<f32>,
    params: &Tensor<f32>,
    meta: &Tensor<i32>,
    out: &Tensor<f32>,
    d_out: &Tensor<f32>,
    saved: &Tensor<f32>,
    ties_out: &mut Tensor<f32>,
    b: usize,
    t: usize,
    bos: i32,
    missing: i32,
) {
    let q_blocks = (t + 3usize) / 4usize;
    let total_jobs = b * 2usize * q_blocks;
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= total_jobs {
        terminate!();
    }

    let q_blk = job % q_blocks;
    let bh = job / q_blocks;
    let h = bh % 2usize;
    let b_idx = bh / 2usize;
    let b_base = b_idx * t;
    let q_base = q_blk * 4usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let ty_base = ty * 32usize;
    let slot = ty_base + tx;
    let qi = q_base + ty;
    let q_valid = qi < t;

    let mut s_q = Shared::<[f32]>::new_slice(128usize);
    let mut s_q_prev = Shared::<[f32]>::new_slice(128usize);
    let mut s_k = Shared::<[f32]>::new_slice(1056usize);
    let mut s_ids = Shared::<[i32]>::new_slice(32usize);
    let mut s_p1 = Shared::<[i32]>::new_slice(32usize);
    let mut s_p2 = Shared::<[i32]>::new_slice(32usize);
    let mut s_red1 = Shared::<[f32]>::new_slice(128usize);
    let mut s_red2 = Shared::<[f32]>::new_slice(128usize);

    if q_valid {
        let q_row = (b_base + qi) * 2usize + h;
        s_q[slot] = q[q_row * 32usize + tx];
        if qi > 0usize {
            s_q_prev[slot] = q[(q_row - 2usize) * 32usize + tx];
        } else {
            s_q_prev[slot] = 0.0f32;
        }
    } else {
        s_q[slot] = 0.0f32;
        s_q_prev[slot] = 0.0f32;
    }
    sync_cube();

    let mut q_id = bos;
    let mut q_p1 = missing;
    let mut q_ds = 0usize;
    let mut rec_q = 0.0f32;
    let mut self_q = 0.0f32;
    let mut prev_n_q = 0.0f32;
    let mut rec_q_prev = 0.0f32;
    let mut self_q_prev = 0.0f32;
    let mut l0_prev = 0.0f32;
    let mut peak_raw = 0.0f32;
    let mut has_legal = 0.0f32;
    if q_valid {
        let qt = (b_base + qi) * 6usize;
        q_id = meta[qt];
        q_p1 = meta[qt + 1usize];
        q_ds = meta[qt + 4usize] as usize;
        let q_row = (b_base + qi) * 2usize + h;
        let rc = q_row * 4usize;
        rec_q = row_cfg[rc];
        self_q = row_cfg[rc + 1usize];
        prev_n_q = row_cfg[rc + 2usize];
        let sv = q_row * 6usize;
        peak_raw = saved[sv + 2usize];
        has_legal = saved[sv + 5usize];
        if qi > 0usize {
            let p_row = q_row - 2usize;
            let prc = p_row * 4usize;
            rec_q_prev = row_cfg[prc];
            self_q_prev = row_cfg[prc + 1usize];
            l0_prev = saved[p_row * 6usize];
        }
    }
    let sc_scale = params[h];
    let sc_b1 = params[2usize + h];
    let sc_b2 = params[4usize + h];
    let sc_credit = params[6usize + h];

    let max_q = if q_base + 3usize < t {
        q_base + 3usize
    } else {
        t - 1usize
    };
    let mut min_ds = max_q;
    for k in 0..4usize {
        let qk = q_base + k;
        if qk < t {
            let dsk = meta[(b_base + qk) * 6usize + 4usize] as usize;
            if dsk < min_ds {
                min_ds = dsk;
            }
        }
    }

    let mut acc_pties = 0.0f32;
    let mut acc_aties = 0.0f32;

    let mut s_tile = min_ds;
    while s_tile <= max_q {
        let mut r = ty;
        while r < 32usize {
            let si_load = s_tile + r;
            if si_load <= max_q {
                let s_off = ((b_base + si_load) * 2usize + h) * 32usize + tx;
                s_k[r * 33usize + tx] = k_h[s_off];
            } else {
                s_k[r * 33usize + tx] = 0.0f32;
            }
            r += 4usize;
        }
        let si_meta = s_tile + tx;
        if ty == 0usize {
            s_ids[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize]
            } else {
                missing
            };
        }
        if ty == 1usize {
            s_p1[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize + 1usize]
            } else {
                missing
            };
        }
        if ty == 2usize {
            s_p2[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize + 2usize]
            } else {
                missing
            };
        }
        sync_cube();

        let si = s_tile + tx;
        let s_id = s_ids[tx];
        let s_p1_val = s_p1[tx];
        let s_p2_val = s_p2[tx];
        let is_leg = q_valid
            && has_legal > 0.0f32
            && si <= qi
            && si >= q_ds
            && q_id != bos
            && s_id != bos
            && s_id != missing
            && s_p1_val != missing;

        if is_leg {
            let mut dot = 0.0f32;
            let k_off = tx * 33usize;
            for c in 0..32usize {
                dot += s_q[ty_base + c] * s_k[k_off + c];
            }
            let same = q_id == s_p1_val && s_p1_val != bos && s_p1_val != missing;
            let conf = same && s_p2_val != missing;
            let two = conf && q_p1 == s_p2_val;
            let mut sc = dot * sc_scale + rec_q * ((qi - si) as f32).log1p();
            if same {
                sc += sc_b1;
            }
            if two {
                sc += sc_b2;
            }
            if qi == si {
                sc += self_q;
            }
            if conf {
                let mut ratio = 0.0f32;
                if qi > 0usize && si > 0usize {
                    if is_legal_pair(meta, b_base, qi - 1usize, si - 1usize, bos, missing) {
                        let mut pdot = 0.0f32;
                        if tx > 0usize {
                            let pk_off = (tx - 1usize) * 33usize;
                            for c in 0..32usize {
                                pdot += s_q_prev[ty_base + c] * s_k[pk_off + c];
                            }
                        } else {
                            let ps_off = ((b_base + si - 1usize) * 2usize + h) * 32usize;
                            for c in 0..32usize {
                                pdot += s_q_prev[ty_base + c] * k_h[ps_off + c];
                            }
                        }
                        let pqt = (b_base + qi - 1usize) * 6usize;
                        let pst = (b_base + si - 1usize) * 6usize;
                        let pq_id = meta[pqt];
                        let pq_p1 = meta[pqt + 1usize];
                        let ps_p1 = meta[pst + 1usize];
                        let ps_p2 = meta[pst + 2usize];
                        let psame = pq_id == ps_p1 && ps_p1 != bos && ps_p1 != missing;
                        let pconf = psame && ps_p2 != missing;
                        let ptwo = pconf && pq_p1 == ps_p2;
                        let mut psc = pdot * sc_scale + rec_q_prev * ((qi - si) as f32).log1p();
                        if psame {
                            psc += sc_b1;
                        }
                        if ptwo {
                            psc += sc_b2;
                        }
                        if qi == si {
                            psc += self_q_prev;
                        }
                        ratio = (psc - l0_prev).exp() * prev_n_q;
                    }
                }
                let raw_local = ratio.log1p() - std::f32::consts::LN_2;
                let local = if raw_local > 3.0f32 {
                    3.0f32
                } else {
                    raw_local
                };
                sc += local * sc_credit;
            }
            let peak_tol = 2.0e-7f32 * (1.0f32 + peak_raw.abs());
            let is_peak = (peak_raw - sc).abs() <= peak_tol;
            if is_peak {
                acc_pties += 1.0f32;
                acc_aties += 1.0f32;
            }
        }
        sync_cube();
        s_tile += 32usize;
    }

    s_red1[slot] = acc_pties;
    s_red2[slot] = acc_aties;
    sync_cube();
    let mut step = 16usize;
    while step > 0usize {
        if tx < step {
            let v1 = s_red1[slot] + s_red1[slot + step];
            let v2 = s_red2[slot] + s_red2[slot + step];
            s_red1[slot] = v1;
            s_red2[slot] = v2;
        }
        sync_cube();
        step /= 2usize;
    }
    let pties_sum = s_red1[ty_base];
    let aties_sum = s_red2[ty_base];
    sync_cube();

    let mut d1_lane = 0.0f32;
    if q_valid {
        let out_off = ((b_base + qi) * 2usize + h) * 36usize;
        d1_lane = d_out[out_off + tx] * out[out_off + tx];
        if tx == 0usize {
            d1_lane += d_out[out_off + 35usize] * out[out_off + 35usize];
        }
    }
    s_red1[slot] = d1_lane;
    sync_cube();
    let mut step2 = 16usize;
    while step2 > 0usize {
        if tx < step2 {
            let v1 = s_red1[slot] + s_red1[slot + step2];
            s_red1[slot] = v1;
        }
        sync_cube();
        step2 /= 2usize;
    }

    if tx == 0usize && q_valid {
        let row_q = (b_base + qi) * 2usize + h;
        let sv = row_q * 6usize;
        let dst = row_q * 9usize;
        ties_out[dst] = saved[sv];
        ties_out[dst + 1usize] = saved[sv + 1usize];
        ties_out[dst + 2usize] = saved[sv + 2usize];
        ties_out[dst + 3usize] = saved[sv + 3usize];
        ties_out[dst + 4usize] = saved[sv + 4usize];
        ties_out[dst + 5usize] = saved[sv + 5usize];
        ties_out[dst + 6usize] = if pties_sum < 1.0f32 {
            1.0f32
        } else {
            pties_sum
        };
        ties_out[dst + 7usize] = if aties_sum < 1.0f32 {
            1.0f32
        } else {
            aties_sum
        };
        ties_out[dst + 8usize] = s_red1[ty_base];
    }
}

// ============================================================================
// Backward Step 2: Predecessor Softmax Correction `dot_p0` and `d_credit_row`
// ============================================================================

/// Streaming tiled `4 x 32` Backward Step 2: copies `ties_in[0..9]` and computes
/// `[dot_p0_for_prev, d_credit_row]` into `bwd_state[B*T*2, 12]` (9 bindings, 11,392 B LDS).
#[cube(launch_unchecked)]
fn copy_doc_bwd_corr_kernel(
    q: &Tensor<f32>,
    k_h: &Tensor<f32>,
    v: &Tensor<f32>,
    row_cfg: &Tensor<f32>,
    params: &Tensor<f32>,
    meta: &Tensor<i32>,
    d_out: &Tensor<f32>,
    ties_in: &Tensor<f32>,
    bwd_state: &mut Tensor<f32>,
    b: usize,
    t: usize,
    bos: i32,
    missing: i32,
) {
    let q_blocks = (t + 3usize) / 4usize;
    let total_jobs = b * 2usize * q_blocks;
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= total_jobs {
        terminate!();
    }

    let q_blk = job % q_blocks;
    let bh = job / q_blocks;
    let h = bh % 2usize;
    let b_idx = bh / 2usize;
    let b_base = b_idx * t;
    let q_base = q_blk * 4usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let ty_base = ty * 32usize;
    let slot = ty_base + tx;
    let qi = q_base + ty;
    let q_valid = qi < t;

    let mut s_q = Shared::<[f32]>::new_slice(128usize);
    let mut s_q_prev = Shared::<[f32]>::new_slice(128usize);
    let mut s_dctx = Shared::<[f32]>::new_slice(128usize);
    let mut s_k = Shared::<[f32]>::new_slice(1056usize);
    let mut s_v = Shared::<[f32]>::new_slice(1056usize);
    let mut s_ids = Shared::<[i32]>::new_slice(32usize);
    let mut s_p1 = Shared::<[i32]>::new_slice(32usize);
    let mut s_p2 = Shared::<[i32]>::new_slice(32usize);
    let mut s_red1 = Shared::<[f32]>::new_slice(128usize);
    let mut s_red2 = Shared::<[f32]>::new_slice(128usize);

    if q_valid {
        let q_row = (b_base + qi) * 2usize + h;
        s_q[slot] = q[q_row * 32usize + tx];
        s_dctx[slot] = d_out[q_row * 36usize + tx];
        if qi > 0usize {
            s_q_prev[slot] = q[(q_row - 2usize) * 32usize + tx];
        } else {
            s_q_prev[slot] = 0.0f32;
        }
    } else {
        s_q[slot] = 0.0f32;
        s_q_prev[slot] = 0.0f32;
        s_dctx[slot] = 0.0f32;
    }
    sync_cube();

    let mut q_id = bos;
    let mut q_p1 = missing;
    let mut q_tgt = bos;
    let mut q_ds = 0usize;
    let mut rec_q = 0.0f32;
    let mut self_q = 0.0f32;
    let mut prev_n_q = 0.0f32;
    let mut pres_q = 0.0f32;
    let mut rec_q_prev = 0.0f32;
    let mut self_q_prev = 0.0f32;
    let mut l0_prev = 0.0f32;
    let mut hits_q = 0.0f32;
    let mut peak_raw = 0.0f32;
    let mut den1 = 1.0f32;
    let mut mass_sum = 0.0f32;
    let mut has_legal = 0.0f32;
    let mut peak_ties = 1.0f32;
    let mut att_ties = 1.0f32;
    let mut d1 = 0.0f32;
    let mut d_peak = 0.0f32;
    let mut d_sharp = 0.0f32;
    let mut d_lift = 0.0f32;
    let mut d_mass = 0.0f32;
    if q_valid {
        let qt = (b_base + qi) * 6usize;
        q_id = meta[qt];
        q_p1 = meta[qt + 1usize];
        q_tgt = meta[qt + 3usize];
        q_ds = meta[qt + 4usize] as usize;
        let q_row = (b_base + qi) * 2usize + h;
        let rc = q_row * 4usize;
        rec_q = row_cfg[rc];
        self_q = row_cfg[rc + 1usize];
        prev_n_q = row_cfg[rc + 2usize];
        pres_q = row_cfg[rc + 3usize];
        let ts = q_row * 9usize;
        hits_q = ties_in[ts + 1usize];
        peak_raw = ties_in[ts + 2usize];
        den1 = ties_in[ts + 3usize];
        mass_sum = ties_in[ts + 4usize];
        has_legal = ties_in[ts + 5usize];
        peak_ties = ties_in[ts + 6usize];
        att_ties = ties_in[ts + 7usize];
        d1 = ties_in[ts + 8usize];
        let do_off = q_row * 36usize;
        d_peak = d_out[do_off + 32usize];
        d_sharp = d_out[do_off + 33usize];
        d_lift = d_out[do_off + 34usize];
        d_mass = d_out[do_off + 35usize];
        if qi > 0usize {
            let p_row = q_row - 2usize;
            let prc = p_row * 4usize;
            rec_q_prev = row_cfg[prc];
            self_q_prev = row_cfg[prc + 1usize];
            l0_prev = ties_in[p_row * 9usize];
        }
    }
    let sc_scale = params[h];
    let sc_b1 = params[2usize + h];
    let sc_b2 = params[4usize + h];
    let sc_credit = params[6usize + h];
    let max_att = 1.0f32 / den1;
    let lift_raw = mass_sum.log1p() - hits_q.log1p();
    let d_lift_ratio = if lift_raw >= -3.0f32 && lift_raw <= 3.0f32 {
        d_lift / (1.0f32 + mass_sum)
    } else {
        0.0f32
    };

    let max_q = if q_base + 3usize < t {
        q_base + 3usize
    } else {
        t - 1usize
    };
    let mut min_ds = max_q;
    for k in 0..4usize {
        let qk = q_base + k;
        if qk < t {
            let dsk = meta[(b_base + qk) * 6usize + 4usize] as usize;
            if dsk < min_ds {
                min_ds = dsk;
            }
        }
    }

    let mut acc_dot_p0 = 0.0f32;
    let mut acc_dcredit = 0.0f32;

    let mut s_tile = min_ds;
    while s_tile <= max_q {
        let mut r = ty;
        while r < 32usize {
            let si_load = s_tile + r;
            let dst_off = r * 33usize + tx;
            if si_load <= max_q {
                let s_off = ((b_base + si_load) * 2usize + h) * 32usize + tx;
                s_k[dst_off] = k_h[s_off];
                s_v[dst_off] = v[s_off];
            } else {
                s_k[dst_off] = 0.0f32;
                s_v[dst_off] = 0.0f32;
            }
            r += 4usize;
        }
        let si_meta = s_tile + tx;
        if ty == 0usize {
            s_ids[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize]
            } else {
                missing
            };
        }
        if ty == 1usize {
            s_p1[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize + 1usize]
            } else {
                missing
            };
        }
        if ty == 2usize {
            s_p2[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize + 2usize]
            } else {
                missing
            };
        }
        sync_cube();

        let si = s_tile + tx;
        let s_id = s_ids[tx];
        let s_p1_val = s_p1[tx];
        let s_p2_val = s_p2[tx];
        let is_leg = q_valid
            && has_legal > 0.0f32
            && si <= qi
            && si >= q_ds
            && q_id != bos
            && s_id != bos
            && s_id != missing
            && s_p1_val != missing;

        if is_leg {
            let same = q_id == s_p1_val && s_p1_val != bos && s_p1_val != missing;
            let conf = same && s_p2_val != missing;
            if conf {
                let mut dot = 0.0f32;
                let mut a_val = 0.0f32;
                let kv_off = tx * 33usize;
                for c in 0..32usize {
                    dot += s_q[ty_base + c] * s_k[kv_off + c];
                    a_val += s_dctx[ty_base + c] * s_v[kv_off + c];
                }
                if q_tgt != bos && s_id == q_tgt {
                    a_val += d_mass;
                }
                let two = q_p1 == s_p2_val;
                let mut sc0 = dot * sc_scale + rec_q * ((qi - si) as f32).log1p();
                sc0 += sc_b1;
                if two {
                    sc0 += sc_b2;
                }
                if qi == si {
                    sc0 += self_q;
                }

                let mut ratio = 0.0f32;
                if qi > 0usize && si > 0usize {
                    if is_legal_pair(meta, b_base, qi - 1usize, si - 1usize, bos, missing) {
                        let mut pdot = 0.0f32;
                        if tx > 0usize {
                            let pk_off = (tx - 1usize) * 33usize;
                            for c in 0..32usize {
                                pdot += s_q_prev[ty_base + c] * s_k[pk_off + c];
                            }
                        } else {
                            let ps_off = ((b_base + si - 1usize) * 2usize + h) * 32usize;
                            for c in 0..32usize {
                                pdot += s_q_prev[ty_base + c] * k_h[ps_off + c];
                            }
                        }
                        let pqt = (b_base + qi - 1usize) * 6usize;
                        let pst = (b_base + si - 1usize) * 6usize;
                        let pq_id = meta[pqt];
                        let pq_p1 = meta[pqt + 1usize];
                        let ps_p1 = meta[pst + 1usize];
                        let ps_p2 = meta[pst + 2usize];
                        let psame = pq_id == ps_p1 && ps_p1 != bos && ps_p1 != missing;
                        let pconf = psame && ps_p2 != missing;
                        let ptwo = pconf && pq_p1 == ps_p2;
                        let mut psc = pdot * sc_scale + rec_q_prev * ((qi - si) as f32).log1p();
                        if psame {
                            psc += sc_b1;
                        }
                        if ptwo {
                            psc += sc_b2;
                        }
                        if qi == si {
                            psc += self_q_prev;
                        }
                        ratio = (psc - l0_prev).exp() * prev_n_q;
                    }
                }
                let raw_local = ratio.log1p() - std::f32::consts::LN_2;
                let local = if raw_local > 3.0f32 {
                    3.0f32
                } else {
                    raw_local
                };
                let sc = sc0 + local * sc_credit;
                let p = (sc - peak_raw).exp() / den1;
                let peak_tol = 2.0e-7f32 * (1.0f32 + peak_raw.abs());
                let is_peak = (peak_raw - sc).abs() <= peak_tol;
                let mut d_sc = p * (a_val - d1);
                if is_peak && peak_raw >= -1.0e4f32 && peak_raw <= 1.0e4f32 {
                    d_sc += d_peak * pres_q / peak_ties;
                }
                if max_att >= 1.0e-6f32 {
                    let w_att = if is_peak { 1.0f32 / att_ties } else { 0.0f32 };
                    d_sc += d_sharp * pres_q * (w_att - p);
                }

                let mut d_ratio = d_lift_ratio;
                if raw_local <= 3.0f32 {
                    d_ratio += (d_sc * sc_credit) / (1.0f32 + ratio);
                }
                acc_dot_p0 += ratio * d_ratio;
                acc_dcredit += d_sc * local;
            }
        }
        sync_cube();
        s_tile += 32usize;
    }

    s_red1[slot] = acc_dot_p0;
    s_red2[slot] = acc_dcredit;
    sync_cube();
    let mut step = 16usize;
    while step > 0usize {
        if tx < step {
            let v1 = s_red1[slot] + s_red1[slot + step];
            let v2 = s_red2[slot] + s_red2[slot + step];
            s_red1[slot] = v1;
            s_red2[slot] = v2;
        }
        sync_cube();
        step /= 2usize;
    }

    if tx == 0usize && q_valid {
        let row_q = (b_base + qi) * 2usize + h;
        let ts = row_q * 9usize;
        let bs = row_q * 12usize;
        bwd_state[bs] = ties_in[ts];
        bwd_state[bs + 1usize] = ties_in[ts + 1usize];
        bwd_state[bs + 2usize] = ties_in[ts + 2usize];
        bwd_state[bs + 3usize] = ties_in[ts + 3usize];
        bwd_state[bs + 4usize] = ties_in[ts + 4usize];
        bwd_state[bs + 5usize] = ties_in[ts + 5usize];
        bwd_state[bs + 6usize] = ties_in[ts + 6usize];
        bwd_state[bs + 7usize] = ties_in[ts + 7usize];
        bwd_state[bs + 8usize] = ties_in[ts + 8usize];
        bwd_state[bs + 9usize] = s_red1[ty_base];
        bwd_state[bs + 10usize] = s_red2[ty_base];
        bwd_state[bs + 11usize] = 0.0f32;
    }
}

// ============================================================================
// Backward Step 3 (Pass A): Query-Owner Gradients (`dq`, `d_row_ctrl`)
// ============================================================================

/// Streaming tiled `4 x 32` Backward Pass A: computes `dq[B, T, 2, 32]` and packed per-row
/// gradients `d_row_ctrl[B*T*2, 6] = [d_rec, d_self_bias, d_scale_r, d_b1_r, d_b2_r, d_credit_r]`
/// with zero atomics (10 storage bindings, 10,880 B LDS).
#[cube(launch_unchecked)]
fn copy_doc_bwd_query_kernel(
    q: &Tensor<f32>,
    k_h: &Tensor<f32>,
    v: &Tensor<f32>,
    row_cfg: &Tensor<f32>,
    params: &Tensor<f32>,
    meta: &Tensor<i32>,
    d_out: &Tensor<f32>,
    bwd_state: &Tensor<f32>,
    dq: &mut Tensor<f32>,
    d_row_ctrl: &mut Tensor<f32>,
    b: usize,
    t: usize,
    bos: i32,
    missing: i32,
) {
    let q_blocks = (t + 3usize) / 4usize;
    let total_jobs = b * 2usize * q_blocks;
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= total_jobs {
        terminate!();
    }

    let q_blk = job % q_blocks;
    let bh = job / q_blocks;
    let h = bh % 2usize;
    let b_idx = bh / 2usize;
    let b_base = b_idx * t;
    let q_base = q_blk * 4usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let ty_base = ty * 32usize;
    let slot = ty_base + tx;
    let qi = q_base + ty;
    let q_valid = qi < t;

    let mut s_q = Shared::<[f32]>::new_slice(128usize);
    let mut s_q_prev = Shared::<[f32]>::new_slice(128usize);
    let mut s_dctx = Shared::<[f32]>::new_slice(128usize);
    let mut s_k = Shared::<[f32]>::new_slice(1056usize);
    let mut s_v = Shared::<[f32]>::new_slice(1056usize);
    let mut s_ids = Shared::<[i32]>::new_slice(32usize);
    let mut s_p1 = Shared::<[i32]>::new_slice(32usize);
    let mut s_p2 = Shared::<[i32]>::new_slice(32usize);
    let mut s_dsc0 = Shared::<[f32]>::new_slice(128usize);

    if q_valid {
        let q_row = (b_base + qi) * 2usize + h;
        s_q[slot] = q[q_row * 32usize + tx];
        s_dctx[slot] = d_out[q_row * 36usize + tx];
        if qi > 0usize {
            s_q_prev[slot] = q[(q_row - 2usize) * 32usize + tx];
        } else {
            s_q_prev[slot] = 0.0f32;
        }
    } else {
        s_q[slot] = 0.0f32;
        s_q_prev[slot] = 0.0f32;
        s_dctx[slot] = 0.0f32;
    }
    sync_cube();

    let mut q_id = bos;
    let mut q_p1 = missing;
    let mut q_tgt = bos;
    let mut q_ds = 0usize;
    let mut rec_q = 0.0f32;
    let mut self_q = 0.0f32;
    let mut prev_n_q = 0.0f32;
    let mut pres_q = 0.0f32;
    let mut rec_q_prev = 0.0f32;
    let mut self_q_prev = 0.0f32;
    let mut l0_prev = 0.0f32;
    let mut l0_q = 0.0f32;
    let mut peak_raw = 0.0f32;
    let mut den1 = 1.0f32;
    let mut has_legal = 0.0f32;
    let mut peak_ties = 1.0f32;
    let mut att_ties = 1.0f32;
    let mut d1 = 0.0f32;
    let mut dot0_q = 0.0f32;
    let mut d_credit_row = 0.0f32;
    let mut d_peak = 0.0f32;
    let mut d_sharp = 0.0f32;
    let mut d_mass = 0.0f32;
    if q_valid {
        let qt = (b_base + qi) * 6usize;
        q_id = meta[qt];
        q_p1 = meta[qt + 1usize];
        q_tgt = meta[qt + 3usize];
        q_ds = meta[qt + 4usize] as usize;
        let q_row = (b_base + qi) * 2usize + h;
        let rc = q_row * 4usize;
        rec_q = row_cfg[rc];
        self_q = row_cfg[rc + 1usize];
        prev_n_q = row_cfg[rc + 2usize];
        pres_q = row_cfg[rc + 3usize];
        let bs = q_row * 12usize;
        l0_q = bwd_state[bs];
        peak_raw = bwd_state[bs + 2usize];
        den1 = bwd_state[bs + 3usize];
        has_legal = bwd_state[bs + 5usize];
        peak_ties = bwd_state[bs + 6usize];
        att_ties = bwd_state[bs + 7usize];
        d1 = bwd_state[bs + 8usize];
        d_credit_row = bwd_state[bs + 10usize];
        if qi + 1usize < t {
            dot0_q = bwd_state[(q_row + 2usize) * 12usize + 9usize];
        }
        let do_off = q_row * 36usize;
        d_peak = d_out[do_off + 32usize];
        d_sharp = d_out[do_off + 33usize];
        d_mass = d_out[do_off + 35usize];
        if qi > 0usize {
            let p_row = q_row - 2usize;
            let prc = p_row * 4usize;
            rec_q_prev = row_cfg[prc];
            self_q_prev = row_cfg[prc + 1usize];
            l0_prev = bwd_state[p_row * 12usize];
        }
    }
    let sc_scale = params[h];
    let sc_b1 = params[2usize + h];
    let sc_b2 = params[4usize + h];
    let sc_credit = params[6usize + h];
    let max_att = 1.0f32 / den1;

    let max_q = if q_base + 3usize < t {
        q_base + 3usize
    } else {
        t - 1usize
    };
    let mut min_ds = max_q;
    for k in 0..4usize {
        let qk = q_base + k;
        if qk < t {
            let dsk = meta[(b_base + qk) * 6usize + 4usize] as usize;
            if dsk < min_ds {
                min_ds = dsk;
            }
        }
    }

    let mut acc_dq = 0.0f32;
    let mut acc_drec = 0.0f32;
    let mut acc_dself = 0.0f32;
    let mut acc_dscale = 0.0f32;
    let mut acc_db1 = 0.0f32;
    let mut acc_db2 = 0.0f32;

    let mut s_tile = min_ds;
    while s_tile <= max_q {
        let mut r = ty;
        while r < 32usize {
            let si_load = s_tile + r;
            let dst_off = r * 33usize + tx;
            if si_load <= max_q {
                let s_off = ((b_base + si_load) * 2usize + h) * 32usize + tx;
                s_k[dst_off] = k_h[s_off];
                s_v[dst_off] = v[s_off];
            } else {
                s_k[dst_off] = 0.0f32;
                s_v[dst_off] = 0.0f32;
            }
            r += 4usize;
        }
        let si_meta = s_tile + tx;
        if ty == 0usize {
            s_ids[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize]
            } else {
                missing
            };
        }
        if ty == 1usize {
            s_p1[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize + 1usize]
            } else {
                missing
            };
        }
        if ty == 2usize {
            s_p2[tx] = if si_meta <= max_q {
                meta[(b_base + si_meta) * 6usize + 2usize]
            } else {
                missing
            };
        }
        sync_cube();

        let si = s_tile + tx;
        let s_id = s_ids[tx];
        let s_p1_val = s_p1[tx];
        let s_p2_val = s_p2[tx];
        let is_leg = q_valid
            && has_legal > 0.0f32
            && si <= qi
            && si >= q_ds
            && q_id != bos
            && s_id != bos
            && s_id != missing
            && s_p1_val != missing;

        let mut d_sc0_out = 0.0f32;
        if is_leg {
            let mut dot = 0.0f32;
            let mut a_val = 0.0f32;
            let kv_off = tx * 33usize;
            for c in 0..32usize {
                dot += s_q[ty_base + c] * s_k[kv_off + c];
                a_val += s_dctx[ty_base + c] * s_v[kv_off + c];
            }
            if q_tgt != bos && s_id == q_tgt {
                a_val += d_mass;
            }
            let same = q_id == s_p1_val && s_p1_val != bos && s_p1_val != missing;
            let conf = same && s_p2_val != missing;
            let two = conf && q_p1 == s_p2_val;
            let log_dist = ((qi - si) as f32).log1p();
            let mut sc0 = dot * sc_scale + rec_q * log_dist;
            if same {
                sc0 += sc_b1;
            }
            if two {
                sc0 += sc_b2;
            }
            if qi == si {
                sc0 += self_q;
            }

            let mut sc = sc0;
            if conf {
                let mut ratio = 0.0f32;
                if qi > 0usize && si > 0usize {
                    if is_legal_pair(meta, b_base, qi - 1usize, si - 1usize, bos, missing) {
                        let mut pdot = 0.0f32;
                        if tx > 0usize {
                            let pk_off = (tx - 1usize) * 33usize;
                            for c in 0..32usize {
                                pdot += s_q_prev[ty_base + c] * s_k[pk_off + c];
                            }
                        } else {
                            let ps_off = ((b_base + si - 1usize) * 2usize + h) * 32usize;
                            for c in 0..32usize {
                                pdot += s_q_prev[ty_base + c] * k_h[ps_off + c];
                            }
                        }
                        let pqt = (b_base + qi - 1usize) * 6usize;
                        let pst = (b_base + si - 1usize) * 6usize;
                        let pq_id = meta[pqt];
                        let pq_p1 = meta[pqt + 1usize];
                        let ps_p1 = meta[pst + 1usize];
                        let ps_p2 = meta[pst + 2usize];
                        let psame = pq_id == ps_p1 && ps_p1 != bos && ps_p1 != missing;
                        let pconf = psame && ps_p2 != missing;
                        let ptwo = pconf && pq_p1 == ps_p2;
                        let mut psc = pdot * sc_scale + rec_q_prev * log_dist;
                        if psame {
                            psc += sc_b1;
                        }
                        if ptwo {
                            psc += sc_b2;
                        }
                        if qi == si {
                            psc += self_q_prev;
                        }
                        ratio = (psc - l0_prev).exp() * prev_n_q;
                    }
                }
                let raw_local = ratio.log1p() - std::f32::consts::LN_2;
                let local = if raw_local > 3.0f32 {
                    3.0f32
                } else {
                    raw_local
                };
                sc = sc0 + local * sc_credit;
            }

            let p = (sc - peak_raw).exp() / den1;
            let peak_tol = 2.0e-7f32 * (1.0f32 + peak_raw.abs());
            let is_peak = (peak_raw - sc).abs() <= peak_tol;
            let mut d_sc = p * (a_val - d1);
            if is_peak && peak_raw >= -1.0e4f32 && peak_raw <= 1.0e4f32 {
                d_sc += d_peak * pres_q / peak_ties;
            }
            if max_att >= 1.0e-6f32 {
                let w_att = if is_peak { 1.0f32 / att_ties } else { 0.0f32 };
                d_sc += d_sharp * pres_q * (w_att - p);
            }

            let mut d_sc0 = d_sc;
            if qi + 1usize < t {
                let qn = qi + 1usize;
                let sn = si + 1usize;
                let mut next_conf = false;
                if sn < t {
                    let qnt = (b_base + qn) * 6usize;
                    let snt = (b_base + sn) * 6usize;
                    let qn_id = meta[qnt];
                    let qn_ds = meta[qnt + 4usize] as usize;
                    let sn_id = meta[snt];
                    let sn_p1 = meta[snt + 1usize];
                    let sn_p2 = meta[snt + 2usize];
                    if sn >= qn_ds
                        && qn_id != bos
                        && sn_id != bos
                        && sn_id != missing
                        && sn_p1 != missing
                        && qn_id == sn_p1
                        && sn_p1 != bos
                        && sn_p2 != missing
                    {
                        next_conf = true;
                    }
                }
                if next_conf || dot0_q != 0.0f32 {
                    let p0 = (sc0 - l0_q).exp();
                    let g0 = if next_conf {
                        eval_next_g0_global(
                            q, k_h, v, row_cfg, params, meta, d_out, bwd_state, b_base, h, qn, sn,
                            p0, bos, missing,
                        )
                    } else {
                        0.0f32
                    };
                    d_sc0 += p0 * (g0 - dot0_q);
                }
            }

            d_sc0_out = d_sc0;
            acc_drec += d_sc0 * log_dist;
            if qi == si {
                acc_dself += d_sc0;
            }
            acc_dscale += d_sc0 * dot;
            if same {
                acc_db1 += d_sc0;
            }
            if two {
                acc_db2 += d_sc0;
            }
        }
        s_dsc0[slot] = d_sc0_out;
        sync_cube();

        for j in 0..32usize {
            acc_dq += s_dsc0[ty_base + j] * s_k[j * 33usize + tx];
        }
        sync_cube();
        s_tile += 32usize;
    }

    if q_valid {
        let row_q = (b_base + qi) * 2usize + h;
        dq[row_q * 32usize + tx] = acc_dq * sc_scale;
    }

    // Reuse s_dsc0[128] to reduce the 5 per-row scalar accumulators once after the tile loop.
    s_dsc0[slot] = acc_drec;
    sync_cube();
    let mut step = 16usize;
    while step > 0usize {
        if tx < step {
            let v_sum = s_dsc0[slot] + s_dsc0[slot + step];
            s_dsc0[slot] = v_sum;
        }
        sync_cube();
        step /= 2usize;
    }
    let sum_drec = s_dsc0[ty_base];
    sync_cube();

    s_dsc0[slot] = acc_dself;
    sync_cube();
    let mut step2 = 16usize;
    while step2 > 0usize {
        if tx < step2 {
            let v_sum = s_dsc0[slot] + s_dsc0[slot + step2];
            s_dsc0[slot] = v_sum;
        }
        sync_cube();
        step2 /= 2usize;
    }
    let sum_dself = s_dsc0[ty_base];
    sync_cube();

    s_dsc0[slot] = acc_dscale;
    sync_cube();
    let mut step3 = 16usize;
    while step3 > 0usize {
        if tx < step3 {
            let v_sum = s_dsc0[slot] + s_dsc0[slot + step3];
            s_dsc0[slot] = v_sum;
        }
        sync_cube();
        step3 /= 2usize;
    }
    let sum_dscale = s_dsc0[ty_base];
    sync_cube();

    s_dsc0[slot] = acc_db1;
    sync_cube();
    let mut step4 = 16usize;
    while step4 > 0usize {
        if tx < step4 {
            let v_sum = s_dsc0[slot] + s_dsc0[slot + step4];
            s_dsc0[slot] = v_sum;
        }
        sync_cube();
        step4 /= 2usize;
    }
    let sum_db1 = s_dsc0[ty_base];
    sync_cube();

    s_dsc0[slot] = acc_db2;
    sync_cube();
    let mut step5 = 16usize;
    while step5 > 0usize {
        if tx < step5 {
            let v_sum = s_dsc0[slot] + s_dsc0[slot + step5];
            s_dsc0[slot] = v_sum;
        }
        sync_cube();
        step5 /= 2usize;
    }
    let sum_db2 = s_dsc0[ty_base];

    if tx == 0usize && q_valid {
        let row_q = (b_base + qi) * 2usize + h;
        let off = row_q * 6usize;
        d_row_ctrl[off] = sum_drec;
        d_row_ctrl[off + 1usize] = sum_dself;
        d_row_ctrl[off + 2usize] = sum_dscale;
        d_row_ctrl[off + 3usize] = sum_db1;
        d_row_ctrl[off + 4usize] = sum_db2;
        d_row_ctrl[off + 5usize] = d_credit_row;
    }
}

// ============================================================================
// Backward Step 4 (Pass B): Source-Owner Gradients (`dk_h`, `dv`)
// ============================================================================

/// Streaming tiled `4 x 32` Backward Pass B: iterates causal same-document queries `q in s..=doc_end[s]`
/// to accumulate `dk_h[B, T, 2, 32]` and `dv[B, T, 2, 32]` with zero atomics
/// (10 storage bindings, 11,008 B LDS).
#[cube(launch_unchecked)]
fn copy_doc_bwd_kv_kernel(
    q: &Tensor<f32>,
    k_h: &Tensor<f32>,
    v: &Tensor<f32>,
    row_cfg: &Tensor<f32>,
    params: &Tensor<f32>,
    meta: &Tensor<i32>,
    d_out: &Tensor<f32>,
    bwd_state: &Tensor<f32>,
    dk_h: &mut Tensor<f32>,
    dv: &mut Tensor<f32>,
    b: usize,
    t: usize,
    bos: i32,
    missing: i32,
) {
    let s_blocks = (t + 3usize) / 4usize;
    let total_jobs = b * 2usize * s_blocks;
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= total_jobs {
        terminate!();
    }

    let s_blk = job % s_blocks;
    let bh = job / s_blocks;
    let h = bh % 2usize;
    let b_idx = bh / 2usize;
    let b_base = b_idx * t;
    let s_base = s_blk * 4usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let ty_base = ty * 32usize;
    let slot = ty_base + tx;
    let si = s_base + ty;
    let s_valid = si < t;

    let mut s_k_own = Shared::<[f32]>::new_slice(128usize);
    let mut s_v_own = Shared::<[f32]>::new_slice(128usize);
    let mut s_q_tile = Shared::<[f32]>::new_slice(1056usize);
    let mut s_dctx_tile = Shared::<[f32]>::new_slice(1056usize);
    let mut s_q_ids = Shared::<[i32]>::new_slice(32usize);
    let mut s_q_p1 = Shared::<[i32]>::new_slice(32usize);
    let mut s_q_tgt = Shared::<[i32]>::new_slice(32usize);
    let mut s_q_ds = Shared::<[i32]>::new_slice(32usize);
    let mut s_dsc0 = Shared::<[f32]>::new_slice(128usize);
    let mut s_p = Shared::<[f32]>::new_slice(128usize);

    if s_valid {
        let s_off = ((b_base + si) * 2usize + h) * 32usize + tx;
        s_k_own[slot] = k_h[s_off];
        s_v_own[slot] = v[s_off];
    } else {
        s_k_own[slot] = 0.0f32;
        s_v_own[slot] = 0.0f32;
    }
    sync_cube();

    let mut s_id = missing;
    let mut s_p1 = missing;
    let mut s_p2 = missing;
    if s_valid {
        let st = (b_base + si) * 6usize;
        s_id = meta[st];
        s_p1 = meta[st + 1usize];
        s_p2 = meta[st + 2usize];
    }
    let s_ok = s_valid && s_id != bos && s_id != missing && s_p1 != missing;

    let sc_scale = params[h];
    let sc_b1 = params[2usize + h];
    let sc_b2 = params[4usize + h];
    let sc_credit = params[6usize + h];

    let min_q = s_base;
    let mut max_q = s_base;
    for k in 0..4usize {
        let sk = s_base + k;
        if sk < t {
            let dek = meta[(b_base + sk) * 6usize + 5usize] as usize;
            if dek > max_q {
                max_q = dek;
            }
        }
    }

    let mut acc_dk = 0.0f32;
    let mut acc_dv = 0.0f32;

    let mut q_tile = min_q;
    while q_tile <= max_q {
        let mut r = ty;
        while r < 32usize {
            let qi_load = q_tile + r;
            let dst_off = r * 33usize + tx;
            if qi_load <= max_q {
                let q_row = (b_base + qi_load) * 2usize + h;
                s_q_tile[dst_off] = q[q_row * 32usize + tx];
                s_dctx_tile[dst_off] = d_out[q_row * 36usize + tx];
            } else {
                s_q_tile[dst_off] = 0.0f32;
                s_dctx_tile[dst_off] = 0.0f32;
            }
            r += 4usize;
        }
        let qi_meta = q_tile + tx;
        if ty == 0usize {
            s_q_ids[tx] = if qi_meta <= max_q {
                meta[(b_base + qi_meta) * 6usize]
            } else {
                bos
            };
        }
        if ty == 1usize {
            s_q_p1[tx] = if qi_meta <= max_q {
                meta[(b_base + qi_meta) * 6usize + 1usize]
            } else {
                missing
            };
        }
        if ty == 2usize {
            s_q_tgt[tx] = if qi_meta <= max_q {
                meta[(b_base + qi_meta) * 6usize + 3usize]
            } else {
                bos
            };
        }
        if ty == 3usize {
            s_q_ds[tx] = if qi_meta <= max_q {
                meta[(b_base + qi_meta) * 6usize + 4usize]
            } else {
                0i32
            };
        }
        sync_cube();

        let qi = q_tile + tx;
        let q_id = s_q_ids[tx];
        let q_p1 = s_q_p1[tx];
        let q_tgt = s_q_tgt[tx];
        let q_ds = s_q_ds[tx] as usize;
        let is_leg = s_ok && qi <= max_q && si <= qi && si >= q_ds && q_id != bos;

        let mut d_sc0_val = 0.0f32;
        let mut p_val = 0.0f32;
        if is_leg {
            let q_row = (b_base + qi) * 2usize + h;
            let bs = q_row * 12usize;
            let has_legal = bwd_state[bs + 5usize];
            if has_legal > 0.0f32 {
                let mut dot = 0.0f32;
                let mut a_val = 0.0f32;
                let qt_off = tx * 33usize;
                for c in 0..32usize {
                    dot += s_q_tile[qt_off + c] * s_k_own[ty_base + c];
                    a_val += s_dctx_tile[qt_off + c] * s_v_own[ty_base + c];
                }
                let do_off = q_row * 36usize;
                if q_tgt != bos && s_id == q_tgt {
                    a_val += d_out[do_off + 35usize];
                }

                let rc = q_row * 4usize;
                let rec_q = row_cfg[rc];
                let self_q = row_cfg[rc + 1usize];
                let prev_n_q = row_cfg[rc + 2usize];
                let pres_q = row_cfg[rc + 3usize];

                let same = q_id == s_p1 && s_p1 != bos && s_p1 != missing;
                let conf = same && s_p2 != missing;
                let two = conf && q_p1 == s_p2;
                let mut sc0 = dot * sc_scale + rec_q * ((qi - si) as f32).log1p();
                if same {
                    sc0 += sc_b1;
                }
                if two {
                    sc0 += sc_b2;
                }
                if qi == si {
                    sc0 += self_q;
                }

                let mut sc = sc0;
                if conf {
                    let mut ratio = 0.0f32;
                    if qi > 0usize && si > 0usize {
                        if is_legal_pair(meta, b_base, qi - 1usize, si - 1usize, bos, missing) {
                            let psc = eval_sc0_global(
                                q,
                                k_h,
                                row_cfg,
                                params,
                                meta,
                                b_base,
                                h,
                                qi - 1usize,
                                si - 1usize,
                                bos,
                                missing,
                            );
                            let l0_prev = bwd_state[(q_row - 2usize) * 12usize];
                            ratio = (psc - l0_prev).exp() * prev_n_q;
                        }
                    }
                    let raw_local = ratio.log1p() - std::f32::consts::LN_2;
                    let local = if raw_local > 3.0f32 {
                        3.0f32
                    } else {
                        raw_local
                    };
                    sc = sc0 + local * sc_credit;
                }

                let l0_q = bwd_state[bs];
                let peak_raw = bwd_state[bs + 2usize];
                let den1 = bwd_state[bs + 3usize];
                let peak_ties = bwd_state[bs + 6usize];
                let att_ties = bwd_state[bs + 7usize];
                let d1 = bwd_state[bs + 8usize];

                let p = (sc - peak_raw).exp() / den1;
                let max_att = 1.0f32 / den1;
                let peak_tol = 2.0e-7f32 * (1.0f32 + peak_raw.abs());
                let is_peak = (peak_raw - sc).abs() <= peak_tol;
                let mut d_sc = p * (a_val - d1);
                if is_peak && peak_raw >= -1.0e4f32 && peak_raw <= 1.0e4f32 {
                    d_sc += d_out[do_off + 32usize] * pres_q / peak_ties;
                }
                if max_att >= 1.0e-6f32 {
                    let w_att = if is_peak { 1.0f32 / att_ties } else { 0.0f32 };
                    d_sc += d_out[do_off + 33usize] * pres_q * (w_att - p);
                }

                let mut d_sc0 = d_sc;
                if qi + 1usize < t {
                    let qn = qi + 1usize;
                    let sn = si + 1usize;
                    let dot0_q = bwd_state[(q_row + 2usize) * 12usize + 9usize];
                    let mut next_conf = false;
                    if sn < t {
                        let qnt = (b_base + qn) * 6usize;
                        let snt = (b_base + sn) * 6usize;
                        let qn_id = meta[qnt];
                        let qn_ds = meta[qnt + 4usize] as usize;
                        let sn_id = meta[snt];
                        let sn_p1 = meta[snt + 1usize];
                        let sn_p2 = meta[snt + 2usize];
                        if sn >= qn_ds
                            && qn_id != bos
                            && sn_id != bos
                            && sn_id != missing
                            && sn_p1 != missing
                            && qn_id == sn_p1
                            && sn_p1 != bos
                            && sn_p2 != missing
                        {
                            next_conf = true;
                        }
                    }
                    if next_conf || dot0_q != 0.0f32 {
                        let p0 = (sc0 - l0_q).exp();
                        let g0 = if next_conf {
                            eval_next_g0_global(
                                q, k_h, v, row_cfg, params, meta, d_out, bwd_state, b_base, h, qn,
                                sn, p0, bos, missing,
                            )
                        } else {
                            0.0f32
                        };
                        d_sc0 += p0 * (g0 - dot0_q);
                    }
                }
                d_sc0_val = d_sc0;
                p_val = p;
            }
        }
        s_dsc0[slot] = d_sc0_val;
        s_p[slot] = p_val;
        sync_cube();

        for j in 0..32usize {
            let qt_off = j * 33usize + tx;
            acc_dk += s_dsc0[ty_base + j] * s_q_tile[qt_off];
            acc_dv += s_p[ty_base + j] * s_dctx_tile[qt_off];
        }
        sync_cube();
        q_tile += 32usize;
    }

    if s_valid {
        let s_off = ((b_base + si) * 2usize + h) * 32usize + tx;
        dk_h[s_off] = acc_dk * sc_scale;
        dv[s_off] = acc_dv;
    }
}

// ============================================================================
// Burn Backend Extension + Fusion + Autodiff Boundary
// ============================================================================

fn copy_doc_out_shape(q: &Shape) -> Shape {
    Shape::new([q[0], q[1], 2, 36])
}

fn copy_doc_raw_meta(
    q: &TensorSpec,
    _k_h: &TensorSpec,
    _v: &TensorSpec,
    _rec: &TensorSpec,
    _self_bias: &TensorSpec,
    _scale: &TensorSpec,
    _beta1: &TensorSpec,
    _beta2: &TensorSpec,
    _credit: &TensorSpec,
    _meta: &TensorSpec,
    _row_aux: &TensorSpec,
    _bos_id: &i32,
    _missing_id: &i32,
) -> (TensorSpec, TensorSpec) {
    let b = q.shape[0];
    let t = q.shape[1];
    (
        TensorSpec::new(Shape::new([b, t, 2, 36]), q.dtype),
        TensorSpec::new(Shape::new([b * t * 2, 6]), q.dtype),
    )
}

fn copy_doc_bwd_meta(
    _d_out: &TensorSpec,
    q: &TensorSpec,
    k_h: &TensorSpec,
    v: &TensorSpec,
    rec: &TensorSpec,
    self_bias: &TensorSpec,
    scale: &TensorSpec,
    beta1: &TensorSpec,
    beta2: &TensorSpec,
    credit: &TensorSpec,
    _meta: &TensorSpec,
    _row_aux: &TensorSpec,
    _out: &TensorSpec,
    _saved: &TensorSpec,
    _bos_id: &i32,
    _missing_id: &i32,
) -> (
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
) {
    (
        q.clone(),
        k_h.clone(),
        v.clone(),
        rec.clone(),
        self_bias.clone(),
        scale.clone(),
        beta1.clone(),
        beta2.clone(),
        credit.clone(),
    )
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraCopyDocExt: Backend {
    #[fusion(dtype = q, shape = copy_doc_out_shape(q))]
    fn copy_doc_core_fwd(
        q: FloatTensor<Self>,
        k_h: FloatTensor<Self>,
        v: FloatTensor<Self>,
        rec: FloatTensor<Self>,
        self_bias: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        beta1: FloatTensor<Self>,
        beta2: FloatTensor<Self>,
        credit: FloatTensor<Self>,
        meta: IntTensor<Self>,
        row_aux: FloatTensor<Self>,
        bos_id: i32,
        missing_id: i32,
    ) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraCopyDocRawExt: Backend {
    #[fusion(meta = copy_doc_raw_meta)]
    fn copy_doc_core_raw(
        q: FloatTensor<Self>,
        k_h: FloatTensor<Self>,
        v: FloatTensor<Self>,
        rec: FloatTensor<Self>,
        self_bias: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        beta1: FloatTensor<Self>,
        beta2: FloatTensor<Self>,
        credit: FloatTensor<Self>,
        meta: IntTensor<Self>,
        row_aux: FloatTensor<Self>,
        bos_id: i32,
        missing_id: i32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = copy_doc_bwd_meta)]
    fn copy_doc_core_bwd(
        d_out: FloatTensor<Self>,
        q: FloatTensor<Self>,
        k_h: FloatTensor<Self>,
        v: FloatTensor<Self>,
        rec: FloatTensor<Self>,
        self_bias: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        beta1: FloatTensor<Self>,
        beta2: FloatTensor<Self>,
        credit: FloatTensor<Self>,
        meta: IntTensor<Self>,
        row_aux: FloatTensor<Self>,
        out: FloatTensor<Self>,
        saved: FloatTensor<Self>,
        bos_id: i32,
        missing_id: i32,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );
}

#[derive(Debug)]
struct CopyDocCoreGrad;

impl<B: KoraCopyDocRawExt> Backward<B, 9> for CopyDocCoreGrad {
    type State = (
        [NodeId; 9],
        IntTensor<B>,
        FloatTensor<B>,
        FloatTensor<B>,
        FloatTensor<B>,
        i32,
        i32,
    );

    fn backward(
        self,
        ops: Ops<Self::State, 9>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let d_out = grads.consume::<B>(&ops.node);
        let (ids, meta, row_aux, out, saved, bos_id, missing_id) = ops.state;
        let q = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[0]);
        let k_h = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[1]);
        let v = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[2]);
        let rec = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[3]);
        let self_bias = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[4]);
        let scale = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[5]);
        let beta1 = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[6]);
        let beta2 = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[7]);
        let credit = checkpointer.retrieve_node_output::<FloatTensor<B>>(ids[8]);

        let (dq, dk_h, dv, d_rec, d_self, d_scale, d_beta1, d_beta2, d_credit) =
            B::copy_doc_core_bwd(
                d_out, q, k_h, v, rec, self_bias, scale, beta1, beta2, credit, meta, row_aux, out,
                saved, bos_id, missing_id,
            );
        let d_all = [
            dq, dk_h, dv, d_rec, d_self, d_scale, d_beta1, d_beta2, d_credit,
        ];
        for (parent, grad) in ops.parents.into_iter().zip(d_all) {
            if let Some(node) = parent {
                grads.register::<B>(node.id, grad);
            }
        }
    }
}

impl<B: KoraCopyDocRawExt, C: CheckpointStrategy> KoraCopyDocExt for Autodiff<B, C> {
    fn copy_doc_core_fwd(
        q: FloatTensor<Self>,
        k_h: FloatTensor<Self>,
        v: FloatTensor<Self>,
        rec: FloatTensor<Self>,
        self_bias: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        beta1: FloatTensor<Self>,
        beta2: FloatTensor<Self>,
        credit: FloatTensor<Self>,
        meta: IntTensor<Self>,
        row_aux: FloatTensor<Self>,
        bos_id: i32,
        missing_id: i32,
    ) -> FloatTensor<Self> {
        let prep = <CopyDocCoreGrad as Backward<B, 9>>::prepare::<C>(
            CopyDocCoreGrad,
            [
                q.node(),
                k_h.node(),
                v.node(),
                rec.node(),
                self_bias.node(),
                scale.node(),
                beta1.node(),
                beta2.node(),
                credit.node(),
            ],
        )
        .compute_bound()
        .stateful();
        let row_aux_prim = row_aux.into_primitive();
        match prep {
            OpsKind::Tracked(mut op) => {
                let ids = [
                    op.checkpoint(&q),
                    op.checkpoint(&k_h),
                    op.checkpoint(&v),
                    op.checkpoint(&rec),
                    op.checkpoint(&self_bias),
                    op.checkpoint(&scale),
                    op.checkpoint(&beta1),
                    op.checkpoint(&beta2),
                    op.checkpoint(&credit),
                ];
                let (out, saved) = B::copy_doc_core_raw(
                    q.into_primitive(),
                    k_h.into_primitive(),
                    v.into_primitive(),
                    rec.into_primitive(),
                    self_bias.into_primitive(),
                    scale.into_primitive(),
                    beta1.into_primitive(),
                    beta2.into_primitive(),
                    credit.into_primitive(),
                    meta.clone(),
                    row_aux_prim.clone(),
                    bos_id,
                    missing_id,
                );
                op.finish(
                    (
                        ids,
                        meta,
                        row_aux_prim,
                        out.clone(),
                        saved,
                        bos_id,
                        missing_id,
                    ),
                    out,
                )
            }
            OpsKind::UnTracked(op) => {
                let (out, _saved) = B::copy_doc_core_raw(
                    q.into_primitive(),
                    k_h.into_primitive(),
                    v.into_primitive(),
                    rec.into_primitive(),
                    self_bias.into_primitive(),
                    scale.into_primitive(),
                    beta1.into_primitive(),
                    beta2.into_primitive(),
                    credit.into_primitive(),
                    meta,
                    row_aux_prim,
                    bos_id,
                    missing_id,
                );
                op.finish(out)
            }
        }
    }
}

impl KoraCopyDocExt for CubeBackend {
    fn copy_doc_core_fwd(
        q: CubeTensor,
        k_h: CubeTensor,
        v: CubeTensor,
        rec: CubeTensor,
        self_bias: CubeTensor,
        scale: CubeTensor,
        beta1: CubeTensor,
        beta2: CubeTensor,
        credit: CubeTensor,
        meta: CubeTensor,
        row_aux: CubeTensor,
        bos_id: i32,
        missing_id: i32,
    ) -> CubeTensor {
        <Self as KoraCopyDocRawExt>::copy_doc_core_raw(
            q, k_h, v, rec, self_bias, scale, beta1, beta2, credit, meta, row_aux, bos_id,
            missing_id,
        )
        .0
    }
}

impl KoraCopyDocRawExt for CubeBackend {
    fn copy_doc_core_raw(
        q: CubeTensor,
        k_h: CubeTensor,
        v: CubeTensor,
        rec: CubeTensor,
        self_bias: CubeTensor,
        scale: CubeTensor,
        beta1: CubeTensor,
        beta2: CubeTensor,
        credit: CubeTensor,
        meta: CubeTensor,
        row_aux: CubeTensor,
        bos_id: i32,
        missing_id: i32,
    ) -> (CubeTensor, CubeTensor) {
        let q = into_contiguous(q);
        let k_h = into_contiguous(k_h);
        let v = into_contiguous(v);
        let rec = into_contiguous(rec);
        let self_bias = into_contiguous(self_bias);
        let scale = into_contiguous(scale);
        let beta1 = into_contiguous(beta1);
        let beta2 = into_contiguous(beta2);
        let credit = into_contiguous(credit);
        let meta = into_contiguous(meta);
        let row_aux = into_contiguous(row_aux);

        let [b, t, h, d] = q.meta.shape.dims::<4>();
        assert!(b >= 1 && t >= 1, "copy_doc_core requires B >= 1 and T >= 1");
        assert_eq!((h, d), (2, 32), "copy_doc_core requires [B, T, 2, 32]");
        debug_assert_eq!(k_h.meta.shape.dims::<4>(), [b, t, 2, 32]);
        debug_assert_eq!(v.meta.shape.dims::<4>(), [b, t, 2, 32]);
        debug_assert_eq!(rec.meta.shape.dims::<3>(), [b, t, 2]);
        debug_assert_eq!(self_bias.meta.shape.dims::<3>(), [b, t, 2]);
        debug_assert_eq!(scale.meta.shape.dims::<1>(), [2]);
        debug_assert_eq!(beta1.meta.shape.dims::<1>(), [2]);
        debug_assert_eq!(beta2.meta.shape.dims::<1>(), [2]);
        debug_assert_eq!(credit.meta.shape.dims::<1>(), [2]);
        debug_assert_eq!(meta.meta.shape.dims::<2>(), [b * t, 6]);
        debug_assert_eq!(row_aux.meta.shape.dims::<2>(), [b * t, 2]);
        assert_eq!(
            (
                q.dtype,
                k_h.dtype,
                v.dtype,
                rec.dtype,
                self_bias.dtype,
                scale.dtype,
                beta1.dtype,
                beta2.dtype,
                credit.dtype,
                meta.dtype,
                row_aux.dtype,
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
                DType::F32,
                DType::I32,
                DType::F32,
            )
        );

        let n_rows = b * t * 2;
        let q_jobs = b * 2 * t.div_ceil(4);
        let row_cfg = alloc_f32(&q, Shape::new([n_rows, 4]));
        let params = alloc_f32(&q, Shape::new([8]));
        let pass1 = alloc_f32(&q, Shape::new([n_rows, 2]));
        let out = alloc_f32(&q, Shape::new([b, t, 2, 36]));
        let saved = alloc_f32(&q, Shape::new([n_rows, 6]));

        // SAFETY: all buffers are contiguous F32/I32 with validated shapes; host validation
        // enforces 0 <= doc_start <= q and doc_end < T; ordered launches share `&q.client`.
        unsafe {
            pack_fwd_cfg_kernel::launch_unchecked(
                &q.client,
                grid_1d(n_rows.div_ceil(PACK_THREADS as usize)),
                CubeDim::new_1d(PACK_THREADS),
                rec.clone().into_tensor_arg(),
                self_bias.clone().into_tensor_arg(),
                row_aux.clone().into_tensor_arg(),
                scale.clone().into_tensor_arg(),
                beta1.clone().into_tensor_arg(),
                beta2.clone().into_tensor_arg(),
                credit.clone().into_tensor_arg(),
                row_cfg.clone().into_tensor_arg(),
                params.clone().into_tensor_arg(),
                n_rows,
            );
            copy_doc_fwd_pass1_kernel::launch_unchecked(
                &q.client,
                grid_1d(q_jobs),
                CubeDim::new_2d(32, 4),
                q.clone().into_tensor_arg(),
                k_h.clone().into_tensor_arg(),
                row_cfg.clone().into_tensor_arg(),
                params.clone().into_tensor_arg(),
                meta.clone().into_tensor_arg(),
                pass1.clone().into_tensor_arg(),
                b,
                t,
                bos_id,
                missing_id,
            );
            copy_doc_fwd_pass2_kernel::launch_unchecked(
                &q.client,
                grid_1d(q_jobs),
                CubeDim::new_2d(32, 4),
                q.clone().into_tensor_arg(),
                k_h.clone().into_tensor_arg(),
                v.clone().into_tensor_arg(),
                row_cfg.clone().into_tensor_arg(),
                params.clone().into_tensor_arg(),
                meta.clone().into_tensor_arg(),
                pass1.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                saved.clone().into_tensor_arg(),
                b,
                t,
                bos_id,
                missing_id,
            );
        }
        (out, saved)
    }

    fn copy_doc_core_bwd(
        d_out: CubeTensor,
        q: CubeTensor,
        k_h: CubeTensor,
        v: CubeTensor,
        rec: CubeTensor,
        self_bias: CubeTensor,
        scale: CubeTensor,
        beta1: CubeTensor,
        beta2: CubeTensor,
        credit: CubeTensor,
        meta: CubeTensor,
        row_aux: CubeTensor,
        out: CubeTensor,
        saved: CubeTensor,
        bos_id: i32,
        missing_id: i32,
    ) -> (
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
    ) {
        let d_out = into_contiguous(d_out);
        let q = into_contiguous(q);
        let k_h = into_contiguous(k_h);
        let v = into_contiguous(v);
        let rec = into_contiguous(rec);
        let self_bias = into_contiguous(self_bias);
        let scale = into_contiguous(scale);
        let beta1 = into_contiguous(beta1);
        let beta2 = into_contiguous(beta2);
        let credit = into_contiguous(credit);
        let meta = into_contiguous(meta);
        let row_aux = into_contiguous(row_aux);
        let out = into_contiguous(out);
        let saved = into_contiguous(saved);

        let [b, t, h, d] = q.meta.shape.dims::<4>();
        assert!(b >= 1 && t >= 1);
        assert_eq!((h, d), (2, 32));
        let m = b * t;
        let n_rows = m * 2;
        let tile_jobs = b * 2 * t.div_ceil(4);

        let row_cfg = alloc_f32(&q, Shape::new([n_rows, 4]));
        let params = alloc_f32(&q, Shape::new([8]));
        let ties_buf = alloc_f32(&q, Shape::new([n_rows, 9]));
        let bwd_state = alloc_f32(&q, Shape::new([n_rows, 12]));
        let d_row_ctrl = alloc_f32(&q, Shape::new([n_rows, 6]));

        let dq = alloc_f32(&q, Shape::new([b, t, 2, 32]));
        let dk_h = alloc_f32(&k_h, Shape::new([b, t, 2, 32]));
        let dv = alloc_f32(&v, Shape::new([b, t, 2, 32]));
        let d_rec = alloc_f32(&rec, Shape::new([b, t, 2]));
        let d_self = alloc_f32(&self_bias, Shape::new([b, t, 2]));
        let d_scale = alloc_f32(&scale, Shape::new([2]));
        let d_beta1 = alloc_f32(&beta1, Shape::new([2]));
        let d_beta2 = alloc_f32(&beta2, Shape::new([2]));
        let d_credit = alloc_f32(&credit, Shape::new([2]));

        let blocks = SCALAR_REDUCE_BLOCKS.min(m.max(1));
        let chunk = m.div_ceil(blocks);
        let partial_scalars = alloc_f32(&scale, Shape::new([blocks * 2, 4]));

        // SAFETY: contiguous F32/I32 buffers with exact shapes; zero read/write aliasing;
        // strictly ordered launches on `&q.client`; every output tensor is fully written.
        unsafe {
            pack_fwd_cfg_kernel::launch_unchecked(
                &q.client,
                grid_1d(n_rows.div_ceil(PACK_THREADS as usize)),
                CubeDim::new_1d(PACK_THREADS),
                rec.clone().into_tensor_arg(),
                self_bias.clone().into_tensor_arg(),
                row_aux.clone().into_tensor_arg(),
                scale.clone().into_tensor_arg(),
                beta1.clone().into_tensor_arg(),
                beta2.clone().into_tensor_arg(),
                credit.clone().into_tensor_arg(),
                row_cfg.clone().into_tensor_arg(),
                params.clone().into_tensor_arg(),
                n_rows,
            );
            copy_doc_bwd_ties_kernel::launch_unchecked(
                &q.client,
                grid_1d(tile_jobs),
                CubeDim::new_2d(32, 4),
                q.clone().into_tensor_arg(),
                k_h.clone().into_tensor_arg(),
                row_cfg.clone().into_tensor_arg(),
                params.clone().into_tensor_arg(),
                meta.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                d_out.clone().into_tensor_arg(),
                saved.clone().into_tensor_arg(),
                ties_buf.clone().into_tensor_arg(),
                b,
                t,
                bos_id,
                missing_id,
            );
            copy_doc_bwd_corr_kernel::launch_unchecked(
                &q.client,
                grid_1d(tile_jobs),
                CubeDim::new_2d(32, 4),
                q.clone().into_tensor_arg(),
                k_h.clone().into_tensor_arg(),
                v.clone().into_tensor_arg(),
                row_cfg.clone().into_tensor_arg(),
                params.clone().into_tensor_arg(),
                meta.clone().into_tensor_arg(),
                d_out.clone().into_tensor_arg(),
                ties_buf.clone().into_tensor_arg(),
                bwd_state.clone().into_tensor_arg(),
                b,
                t,
                bos_id,
                missing_id,
            );
            copy_doc_bwd_query_kernel::launch_unchecked(
                &q.client,
                grid_1d(tile_jobs),
                CubeDim::new_2d(32, 4),
                q.clone().into_tensor_arg(),
                k_h.clone().into_tensor_arg(),
                v.clone().into_tensor_arg(),
                row_cfg.clone().into_tensor_arg(),
                params.clone().into_tensor_arg(),
                meta.clone().into_tensor_arg(),
                d_out.clone().into_tensor_arg(),
                bwd_state.clone().into_tensor_arg(),
                dq.clone().into_tensor_arg(),
                d_row_ctrl.clone().into_tensor_arg(),
                b,
                t,
                bos_id,
                missing_id,
            );
            copy_doc_bwd_kv_kernel::launch_unchecked(
                &q.client,
                grid_1d(tile_jobs),
                CubeDim::new_2d(32, 4),
                q.clone().into_tensor_arg(),
                k_h.clone().into_tensor_arg(),
                v.clone().into_tensor_arg(),
                row_cfg.clone().into_tensor_arg(),
                params.clone().into_tensor_arg(),
                meta.clone().into_tensor_arg(),
                d_out.clone().into_tensor_arg(),
                bwd_state.clone().into_tensor_arg(),
                dk_h.clone().into_tensor_arg(),
                dv.clone().into_tensor_arg(),
                b,
                t,
                bos_id,
                missing_id,
            );
            unpack_d_rec_self_kernel::launch_unchecked(
                &q.client,
                grid_1d(n_rows.div_ceil(PACK_THREADS as usize)),
                CubeDim::new_1d(PACK_THREADS),
                d_row_ctrl.clone().into_tensor_arg(),
                d_rec.clone().into_tensor_arg(),
                d_self.clone().into_tensor_arg(),
                n_rows,
            );
            reduce_d_scalars_stage1_kernel::launch_unchecked(
                &q.client,
                CubeCount::Static(blocks as u32, 2, 1),
                CubeDim::new_1d(PACK_THREADS),
                d_row_ctrl.clone().into_tensor_arg(),
                partial_scalars.clone().into_tensor_arg(),
                m,
                chunk,
            );
            reduce_d_scalars_stage2_kernel::launch_unchecked(
                &q.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                partial_scalars.clone().into_tensor_arg(),
                d_scale.clone().into_tensor_arg(),
                d_beta1.clone().into_tensor_arg(),
                d_beta2.clone().into_tensor_arg(),
                d_credit.clone().into_tensor_arg(),
                blocks,
            );
        }

        (
            dq, dk_h, dv, d_rec, d_self, d_scale, d_beta1, d_beta2, d_credit,
        )
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Execute the fused `O(B * T)`-memory DualCopyDoc + Witness quadratic core on CubeCL GPU backends.
///
/// Inputs (all FP32 unless noted):
/// - `q`: `[B, T, 2, 32]` RMS-normalized queries per head
/// - `k_h`: `[B, T, 2, 32]` lag-1 shifted RMS-normalized keys per head (`k_h[:, 0] = 0`)
/// - `v`: `[B, T, 2, 32]` values per head
/// - `rec`: `[B, T, 2]` recency slopes (`[rec0, rec1]`)
/// - `self_bias`: `[B, T, 2]` self-copy biases (`[self0, self1_expanded]`)
/// - `scale`, `beta1`, `beta2`, `credit`: `[2]` per-head scalar controls
/// - Host linear metadata (`[B * T]`): `ids_cpu`, `prev1_cpu`, `prev2_cpu`, `targets_cpu`,
///   `doc_start_cpu`, `prev_n_legal_cpu`, `present_cpu`, plus `bos_id` and `missing_id`.
///
/// Output:
/// - Packed `[B, T, 2, 36]` FP32 tensor with exact `Backward<B, 9>` across all 9 differentiable
///   inputs:
///   - `[.., 0..32]` = `ctx`
///   - `[.., 32]` = `peak`
///   - `[.., 33]` = `sharp`
///   - `[.., 34]` = `lift`
///   - `[.., 35]` = `mass`
pub fn copy_doc_core_cube(
    q: BT<4>,
    k_h: BT<4>,
    v: BT<4>,
    rec: BT<3>,
    self_bias: BT<3>,
    scale: BT<1>,
    beta1: BT<1>,
    beta2: BT<1>,
    credit: BT<1>,
    ids_cpu: &[u32],
    prev1_cpu: &[u32],
    prev2_cpu: &[u32],
    targets_cpu: &[u32],
    doc_start_cpu: &[i32],
    prev_n_legal_cpu: &[f32],
    present_cpu: &[f32],
    bos_id: i32,
    missing_id: i32,
) -> BT<4> {
    let [b, t, h, d] = q.dims();
    assert!(
        b >= 1 && t >= 1,
        "copy_doc_core_cube requires B >= 1, T >= 1"
    );
    assert_eq!((h, d), (2, 32), "copy_doc_core_cube requires [B, T, 2, 32]");
    assert_eq!(k_h.dims(), [b, t, 2, 32]);
    assert_eq!(v.dims(), [b, t, 2, 32]);
    assert_eq!(rec.dims(), [b, t, 2]);
    assert_eq!(self_bias.dims(), [b, t, 2]);
    assert_eq!(scale.dims(), [2]);
    assert_eq!(beta1.dims(), [2]);
    assert_eq!(beta2.dims(), [2]);
    assert_eq!(credit.dims(), [2]);

    let m = b * t;
    assert_eq!(
        prev_n_legal_cpu.len(),
        m,
        "prev_n_legal_cpu length mismatch"
    );
    assert_eq!(present_cpu.len(), m, "present_cpu length mismatch");

    let dev = q.device();
    assert!(
        is_cube_device(&dev),
        "copy_doc_core_cube requires a CubeCL GPU backend device"
    );

    let meta_vec = pack_meta_host(
        ids_cpu,
        prev1_cpu,
        prev2_cpu,
        targets_cpu,
        doc_start_cpu,
        b,
        t,
    );
    let mut row_aux_vec = Vec::with_capacity(m * 2);
    for i in 0..m {
        row_aux_vec.push(prev_n_legal_cpu[i]);
        row_aux_vec.push(present_cpu[i]);
    }
    let meta = BT::<2, Int>::from_data(TensorData::new(meta_vec, [m, 6]), &dev);
    let row_aux = BT::<2>::from_data(TensorData::new(row_aux_vec, [m, 2]), &dev);

    let out = <Dispatch as KoraCopyDocExt>::copy_doc_core_fwd(
        q.into_dispatch(),
        k_h.into_dispatch(),
        v.into_dispatch(),
        rec.into_dispatch(),
        self_bias.into_dispatch(),
        scale.into_dispatch(),
        beta1.into_dispatch(),
        beta2.into_dispatch(),
        credit.into_dispatch(),
        meta.into_dispatch(),
        row_aux.into_dispatch(),
        bos_id,
        missing_id,
    );
    BT::from_dispatch(out)
}

// ============================================================================
// Live GPU vs Exact CPU-Flex Parity Verifier
// ============================================================================

/// Live GPU vs CPU-Flex parity verifier for `copy_doc_core_cube` covering:
/// 1. Direct packed core forward `[B, T, 2, 36]` and all 9 analytic backward gradients
///    (`dq`, `dk_h`, `dv`, `d_rec`, `d_self_bias`, `d_scale`, `d_beta1`, `d_beta2`, `d_credit`)
///    on a realistic multi-BOS batch (`B = 2, T = 64`) with repeated n-grams, Witness hits,
///    consecutive BOS resets, mid-document starts, and target matches.
/// 2. Explicit legal score/probability ties, zero-credit nonzero-lift Witness backpropagation,
///    and single-token (`T = 1`) edge cases.
/// 3. Full end-to-end `DualCopyDoc::forward` parity (including V5 verification & agreement)
///    against the live reference implementation in `crate::copy::DualCopyDoc::forward`.
pub fn verify_copy_doc_cube_parity(gpu: &Device) -> Result<(), String> {
    use crate::config::{self, AmpPrecision, ArchMode, KoraConfig};
    use crate::copy::{CopyDocOutput, DualCopyDoc};
    use crate::layers::{DocumentLayout, RopeTable, rms_norm_unit_3d};
    use burn::module::Param;
    use burn::tensor::Bool;
    use burn::tensor::activation::{sigmoid, softmax};

    if !is_cube_device(gpu) {
        return Err(
            "verify_copy_doc_cube_parity requires a CubeCL GPU device (e.g. vulkan)".into(),
        );
    }
    let cpu = Device::flex().autodiff();
    let gpu_ad = gpu.clone().without_autodiff().autodiff();

    let make = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let raw =
                    ((i.wrapping_mul(37).wrapping_add(seed.wrapping_mul(131))) % 199) as f32 - 99.0;
                raw * scale
            })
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

    let legal_max_ref = |values: BT<3>, legal: &BT<3, Bool>| -> BT<2> {
        let frozen = values.clone().detach().set_require_grad(false);
        let peak = frozen.clone().max_dim(2);
        let ties = frozen.clone().equal(peak.clone()).bool_and(legal.clone());
        let count = ties.clone().float().sum_dim(2).clamp_min(1.0);
        let centered = (frozen - values).mask_fill(ties.bool_not(), 0.0);
        (peak - centered.sum_dim(2) / count).squeeze_dim(2)
    };

    let copy_doc_core_ref = |q: BT<4>,
                             k_h: BT<4>,
                             v: BT<4>,
                             rec: BT<3>,
                             self_bias: BT<3>,
                             scale: BT<1>,
                             beta1: BT<1>,
                             beta2: BT<1>,
                             credit: BT<1>,
                             targets_cpu: &[u32],
                             layout: &DocumentLayout,
                             bos_id: u32,
                             missing_id: u32|
     -> BT<4> {
        let [b, t, _, _] = q.dims();
        let dev = q.device();
        let to_col = |xs: &[u32]| {
            let vals: Vec<i32> = xs.iter().map(|&x| x as i32).collect();
            BT::<3, Int>::from_data(TensorData::new(vals, [b, 1, t]), &dev)
        };
        let xk = to_col(&layout.ids_cpu);
        let p1 = to_col(&layout.prev_cpu);
        let p2 = to_col(&layout.prev2_cpu);
        let xq = xk.clone().swap_dims(1, 2);
        let pq = p1.clone().swap_dims(1, 2);
        let yq = to_col(targets_cpu).swap_dims(1, 2);
        let bos = bos_id as i32;
        let missing = missing_id as i32;

        let col = BT::<1, Int>::arange(0..t as i64, &dev).reshape([1, 1, t]);
        let dist = col.clone().swap_dims(1, 2) - col;
        let causal = dist.clone().greater_equal_scalar(0i32);
        let is_self_t = dist.clone().equal_scalar(0i32).float();
        let lut: Vec<f32> = (0..t).map(|i| (i as f32).ln_1p()).collect();
        let log_dist_t = BT::<1>::from_data(TensorData::new(lut, [t]), &dev)
            .select(0, dist.clamp_min(0i32).reshape([t * t]))
            .reshape([1, t, t]);

        let source_ok = xk
            .clone()
            .not_equal_scalar(bos)
            .bool_and(xk.clone().not_equal_scalar(missing))
            .bool_and(p1.clone().not_equal_scalar(missing));
        let legal = layout
            .attn_bias
            .clone()
            .squeeze_dim::<3>(1)
            .equal_scalar(0.0f32)
            .bool_and(xq.clone().not_equal_scalar(bos))
            .bool_and(source_ok);
        let legal_bias_t =
            BT::<3>::zeros([b, t, t], &dev).mask_fill(legal.clone().bool_not(), -1.0e9f32);
        let legal_f_t = legal.clone().float();
        let target_match_t = xk
            .equal(yq.clone())
            .bool_and(yq.not_equal_scalar(bos))
            .bool_and(legal.clone())
            .float();

        let same = xq
            .equal(p1.clone())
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
            for qi in 0..t {
                let i = bi * t + qi;
                prev_count[i] = count as f32;
                if layout.rel_cpu[i] == 0 {
                    count = 0;
                }
                let x = layout.ids_cpu[i];
                if x != bos_id && x != missing_id && layout.prev_cpu[i] != missing_id {
                    count += 1;
                }
                if x != bos_id && count != 0 {
                    present[i] = 1.0;
                }
            }
        }
        let present_t = BT::<2>::from_data(TensorData::new(present, [b, t]), &dev);
        let prev_n_legal_t = BT::<3>::from_data(TensorData::new(prev_count, [b, t, 1]), &dev);
        let conf_legal = confirmed_t * legal_f_t.clone();
        let log_hits = conf_legal.clone().sum_dim(2).squeeze_dim::<2>(2).log1p();

        let mut heads = Vec::with_capacity(2);
        for m_head in 0..2usize {
            let q_m = q
                .clone()
                .slice([0..b, 0..t, m_head..(m_head + 1), 0..32])
                .squeeze_dim::<3>(2);
            let k_m = k_h
                .clone()
                .slice([0..b, 0..t, m_head..(m_head + 1), 0..32])
                .squeeze_dim::<3>(2);
            let v_m = v
                .clone()
                .slice([0..b, 0..t, m_head..(m_head + 1), 0..32])
                .squeeze_dim::<3>(2);
            let rec_m = rec.clone().slice([0..b, 0..t, m_head..(m_head + 1)]);
            let self_m = self_bias.clone().slice([0..b, 0..t, m_head..(m_head + 1)]);
            let sc_scale = scale.clone().slice(m_head..m_head + 1).reshape([1, 1, 1]);
            let sc_b1 = beta1.clone().slice(m_head..m_head + 1).reshape([1, 1, 1]);
            let sc_b2 = beta2.clone().slice(m_head..m_head + 1).reshape([1, 1, 1]);
            let sc_credit = credit.clone().slice(m_head..m_head + 1).reshape([1, 1, 1]);

            let mut sc = q_m.matmul(k_m.swap_dims(1, 2)) * sc_scale
                + same_t.clone() * sc_b1
                + two_t.clone() * sc_b2
                + rec_m * log_dist_t.clone()
                + self_m * is_self_t.clone();

            let s0 = sc.clone() + legal_bias_t.clone();
            let shift = s0.clone().detach().max_dim(2);
            let l0 = (s0.clone() - shift.clone()).exp().sum_dim(2).log() + shift;
            let p0 = (s0 - l0).exp() * legal_f_t.clone();
            let blank = BT::<3>::zeros([b, t, t], &dev);
            let p_prev = if t > 1 {
                blank.slice_assign([0..b, 1..t, 1..t], p0.slice([0..b, 0..(t - 1), 0..(t - 1)]))
            } else {
                blank
            };
            let ratio = (p_prev * prev_n_legal_t.clone()) * conf_legal.clone();
            let local = (ratio.clone().log1p() - std::f32::consts::LN_2).clamp_max(3.0)
                * conf_legal.clone();
            sc = sc + local * sc_credit;

            let mass_sum = ratio.sum_dim(2).squeeze_dim::<2>(2);
            let lift_m = (mass_sum.log1p() - log_hits.clone()).clamp(-3.0, 3.0);

            let sc_masked = sc + legal_bias_t.clone();
            let peak_m =
                legal_max_ref(sc_masked.clone(), &legal).clamp(-1e4, 1e4) * present_t.clone();
            let att_m = softmax(sc_masked, 2) * legal_f_t.clone();
            let sharp_m =
                legal_max_ref(att_m.clone(), &legal).clamp_min(1e-6).log() * present_t.clone();
            let ctx_m = att_m.clone().matmul(v_m);
            let mass_m = (att_m * target_match_t.clone())
                .sum_dim(2)
                .squeeze_dim::<2>(2);

            let packed_h = BT::cat(
                vec![
                    ctx_m,
                    peak_m.unsqueeze_dim::<3>(2),
                    sharp_m.unsqueeze_dim::<3>(2),
                    lift_m.unsqueeze_dim::<3>(2),
                    mass_m.unsqueeze_dim::<3>(2),
                ],
                2,
            )
            .unsqueeze_dim::<4>(2);
            heads.push(packed_h);
        }
        BT::cat(heads, 2)
    };

    let build_present_and_prev =
        |layout: &DocumentLayout, bos_id: u32, missing_id: u32| -> (Vec<f32>, Vec<f32>) {
            let b = layout.batch;
            let t = layout.seq_len;
            let mut present = vec![0.0f32; b * t];
            let mut prev_count = vec![0.0f32; b * t];
            for bi in 0..b {
                let mut count = 0usize;
                for qi in 0..t {
                    let i = bi * t + qi;
                    prev_count[i] = count as f32;
                    if layout.rel_cpu[i] == 0 {
                        count = 0;
                    }
                    let x = layout.ids_cpu[i];
                    if x != bos_id && x != missing_id && layout.prev_cpu[i] != missing_id {
                        count += 1;
                    }
                    if x != bos_id && count != 0 {
                        present[i] = 1.0;
                    }
                }
            }
            (present, prev_count)
        };

    // Build realistic multi-BOS batch (B = 2, T = 64) with repeated n-grams, Witness hits,
    // consecutive BOS resets, mid-document start, and mixed target matches / BOS targets.
    let (b, t) = (2usize, 64usize);
    let mut cfg = KoraConfig::mini(ArchMode::Full);
    cfg.context = t;
    let bos_id = cfg.bos_id;
    let missing_id = cfg.vocab as u32;
    let rope = RopeTable::new(&cfg);

    let mut ids = vec![0u32; b * t];
    // Batch 0: consecutive BOS at 0..2, repeated trigrams/bigrams, resets at 20, 45, trailing BOS at 63
    let pat0: [u32; 18] = [5, 7, 9, 5, 7, 9, 5, 7, 9, 11, 5, 7, 9, 11, 5, 7, 9, 11];
    ids[0] = bos_id;
    ids[1] = bos_id;
    ids[2..20].copy_from_slice(&pat0);
    ids[20] = bos_id;
    for i in 21..45 {
        ids[i] = if i < 27 {
            4
        } else {
            [8, 9, 8, 9, 10][(i - 27) % 5]
        };
    }
    ids[45] = bos_id;
    for i in 46..63 {
        ids[i] = [12, 13, 14, 12, 13][(i - 46) % 5];
    }
    ids[63] = bos_id;

    // Batch 1: starts mid-document (no leading BOS), consecutive BOS at 15..17, resets at 37, 58
    for i in 0..64 {
        ids[64 + i] = [3, 6, 3, 6, 15, 3, 6, 15][i % 8];
    }
    ids[64 + 15] = bos_id;
    ids[64 + 16] = bos_id;
    ids[64 + 37] = bos_id;
    ids[64 + 58] = bos_id;

    let mut targets = vec![0u32; b * t];
    for bi in 0..b {
        for qi in 0..t {
            let idx = bi * t + qi;
            targets[idx] = if qi + 1 < t { ids[idx + 1] } else { 5 };
        }
    }
    // Inject explicit BOS targets and unmatchable targets as well
    targets[10] = bos_id;
    targets[64 + 22] = bos_id;
    targets[33] = 29;

    let layout_cpu = DocumentLayout::build(&ids, &targets, b, t, bos_id, missing_id, &rope, &cpu);
    let layout_gpu =
        DocumentLayout::build(&ids, &targets, b, t, bos_id, missing_id, &rope, &gpu_ad);
    let doc_start = build_doc_start_cpu(&layout_cpu.rel_cpu, b, t);
    let (present_cpu, prev_n_legal_cpu) = build_present_and_prev(&layout_cpu, bos_id, missing_id);

    // ------------------------------------------------------------------------
    // Case 1: Full non-degenerate core forward + all 9 analytic gradients
    // ------------------------------------------------------------------------
    let q_vals = make(b * t * 2 * 32, 1, 0.012);
    let k_vals = make(b * t * 2 * 32, 2, 0.012);
    let v_vals = make(b * t * 2 * 32, 3, 0.012);
    let rec_vals = make(b * t * 2, 4, 0.015);
    let self_vals = make(b * t * 2, 5, 0.015);
    let scale_vals = vec![0.21f32, 0.16f32];
    let b1_vals = vec![1.5f32, 0.25f32];
    let b2_vals = vec![2.0f32, 0.25f32];
    let credit_vals = vec![0.6f32, 0.2f32];
    let dout_vals = make(b * t * 2 * 36, 6, 0.010);

    let q_cpu =
        BT::<4>::from_data(TensorData::new(q_vals.clone(), [b, t, 2, 32]), &cpu).require_grad();
    let k_cpu =
        BT::<4>::from_data(TensorData::new(k_vals.clone(), [b, t, 2, 32]), &cpu).require_grad();
    let v_cpu =
        BT::<4>::from_data(TensorData::new(v_vals.clone(), [b, t, 2, 32]), &cpu).require_grad();
    let rec_cpu =
        BT::<3>::from_data(TensorData::new(rec_vals.clone(), [b, t, 2]), &cpu).require_grad();
    let self_cpu =
        BT::<3>::from_data(TensorData::new(self_vals.clone(), [b, t, 2]), &cpu).require_grad();
    let sc_cpu = BT::<1>::from_data(TensorData::new(scale_vals.clone(), [2]), &cpu).require_grad();
    let b1_cpu = BT::<1>::from_data(TensorData::new(b1_vals.clone(), [2]), &cpu).require_grad();
    let b2_cpu = BT::<1>::from_data(TensorData::new(b2_vals.clone(), [2]), &cpu).require_grad();
    let cr_cpu = BT::<1>::from_data(TensorData::new(credit_vals.clone(), [2]), &cpu).require_grad();

    let q_gpu = BT::<4>::from_data(TensorData::new(q_vals, [b, t, 2, 32]), &gpu_ad).require_grad();
    let k_gpu = BT::<4>::from_data(TensorData::new(k_vals, [b, t, 2, 32]), &gpu_ad).require_grad();
    let v_gpu = BT::<4>::from_data(TensorData::new(v_vals, [b, t, 2, 32]), &gpu_ad).require_grad();
    let rec_gpu = BT::<3>::from_data(TensorData::new(rec_vals, [b, t, 2]), &gpu_ad).require_grad();
    let self_gpu =
        BT::<3>::from_data(TensorData::new(self_vals, [b, t, 2]), &gpu_ad).require_grad();
    let sc_gpu = BT::<1>::from_data(TensorData::new(scale_vals, [2]), &gpu_ad).require_grad();
    let b1_gpu = BT::<1>::from_data(TensorData::new(b1_vals, [2]), &gpu_ad).require_grad();
    let b2_gpu = BT::<1>::from_data(TensorData::new(b2_vals, [2]), &gpu_ad).require_grad();
    let cr_gpu = BT::<1>::from_data(TensorData::new(credit_vals, [2]), &gpu_ad).require_grad();

    let out_cpu = copy_doc_core_ref(
        q_cpu.clone(),
        k_cpu.clone(),
        v_cpu.clone(),
        rec_cpu.clone(),
        self_cpu.clone(),
        sc_cpu.clone(),
        b1_cpu.clone(),
        b2_cpu.clone(),
        cr_cpu.clone(),
        &targets,
        &layout_cpu,
        bos_id,
        missing_id,
    );
    let out_gpu = copy_doc_core_cube(
        q_gpu.clone(),
        k_gpu.clone(),
        v_gpu.clone(),
        rec_gpu.clone(),
        self_gpu.clone(),
        sc_gpu.clone(),
        b1_gpu.clone(),
        b2_gpu.clone(),
        cr_gpu.clone(),
        &layout_gpu.ids_cpu,
        &layout_gpu.prev_cpu,
        &layout_gpu.prev2_cpu,
        &targets,
        &doc_start,
        &prev_n_legal_cpu,
        &present_cpu,
        bos_id as i32,
        missing_id as i32,
    );

    let (_, r_fwd) = check_vec(
        "copy_core.out",
        out_gpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        out_cpu.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;

    let g_cpu = (out_cpu
        * BT::<4>::from_data(TensorData::new(dout_vals.clone(), [b, t, 2, 36]), &cpu))
    .sum()
    .backward();
    let g_gpu = (out_gpu * BT::<4>::from_data(TensorData::new(dout_vals, [b, t, 2, 36]), &gpu_ad))
        .sum()
        .backward();

    let (_, r_dq) = check_vec(
        "copy_core.dq",
        q_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        q_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_dk) = check_vec(
        "copy_core.dk_h",
        k_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        k_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_dv) = check_vec(
        "copy_core.dv",
        v_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        v_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_drec) = check_vec(
        "copy_core.d_rec",
        rec_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        rec_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_dself) = check_vec(
        "copy_core.d_self_bias",
        self_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        self_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_dsc) = check_vec(
        "copy_core.d_scale",
        sc_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        sc_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_db1) = check_vec(
        "copy_core.d_beta1",
        b1_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        b1_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_db2) = check_vec(
        "copy_core.d_beta2",
        b2_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        b2_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_dcr) = check_vec(
        "copy_core.d_credit",
        cr_gpu
            .grad(&g_gpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        cr_cpu
            .grad(&g_cpu)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    println!(
        "[PASS] copy_core  rel: fwd={r_fwd:.2e} dq={r_dq:.2e} dk={r_dk:.2e} dv={r_dv:.2e} drec={r_drec:.2e} dself={r_dself:.2e} dsc={r_dsc:.2e} db1={r_db1:.2e} db2={r_db2:.2e} dcr={r_dcr:.2e}"
    );

    // ------------------------------------------------------------------------
    // Case 2: Exact legal ties + zero-credit Witness lift gradient + T=1
    // ------------------------------------------------------------------------
    let zero_qkv = vec![0.0f32; b * t * 2 * 32];
    let v_tie = make(b * t * 2 * 32, 11, 0.02);
    let zero_ctrl = vec![0.0f32; b * t * 2];
    let tie_sc = vec![0.25f32, 0.25f32];
    let tie_b1 = vec![0.0f32, 0.25f32]; // Head 0: exact all-column tie; Head 1: exact multi-column confirmed tie
    let tie_b2 = vec![0.0f32, 0.0f32];
    let tie_cr = vec![0.0f32, 0.5f32]; // Head 0 tests credit=0 with live lift gradient
    let dout_tie = make(b * t * 2 * 36, 12, 0.015);

    let tq_c =
        BT::<4>::from_data(TensorData::new(zero_qkv.clone(), [b, t, 2, 32]), &cpu).require_grad();
    let tk_c =
        BT::<4>::from_data(TensorData::new(zero_qkv.clone(), [b, t, 2, 32]), &cpu).require_grad();
    let tv_c =
        BT::<4>::from_data(TensorData::new(v_tie.clone(), [b, t, 2, 32]), &cpu).require_grad();
    let tr_c =
        BT::<3>::from_data(TensorData::new(zero_ctrl.clone(), [b, t, 2]), &cpu).require_grad();
    let ts_c =
        BT::<3>::from_data(TensorData::new(zero_ctrl.clone(), [b, t, 2]), &cpu).require_grad();
    let tsc_c = BT::<1>::from_data(TensorData::new(tie_sc.clone(), [2]), &cpu).require_grad();
    let tb1_c = BT::<1>::from_data(TensorData::new(tie_b1.clone(), [2]), &cpu).require_grad();
    let tb2_c = BT::<1>::from_data(TensorData::new(tie_b2.clone(), [2]), &cpu).require_grad();
    let tcr_c = BT::<1>::from_data(TensorData::new(tie_cr.clone(), [2]), &cpu).require_grad();

    let tq_g = BT::<4>::from_data(TensorData::new(zero_qkv.clone(), [b, t, 2, 32]), &gpu_ad)
        .require_grad();
    let tk_g = BT::<4>::from_data(TensorData::new(zero_qkv, [b, t, 2, 32]), &gpu_ad).require_grad();
    let tv_g = BT::<4>::from_data(TensorData::new(v_tie, [b, t, 2, 32]), &gpu_ad).require_grad();
    let tr_g =
        BT::<3>::from_data(TensorData::new(zero_ctrl.clone(), [b, t, 2]), &gpu_ad).require_grad();
    let ts_g = BT::<3>::from_data(TensorData::new(zero_ctrl, [b, t, 2]), &gpu_ad).require_grad();
    let tsc_g = BT::<1>::from_data(TensorData::new(tie_sc, [2]), &gpu_ad).require_grad();
    let tb1_g = BT::<1>::from_data(TensorData::new(tie_b1, [2]), &gpu_ad).require_grad();
    let tb2_g = BT::<1>::from_data(TensorData::new(tie_b2, [2]), &gpu_ad).require_grad();
    let tcr_g = BT::<1>::from_data(TensorData::new(tie_cr, [2]), &gpu_ad).require_grad();

    let tout_c = copy_doc_core_ref(
        tq_c.clone(),
        tk_c.clone(),
        tv_c.clone(),
        tr_c.clone(),
        ts_c.clone(),
        tsc_c.clone(),
        tb1_c.clone(),
        tb2_c.clone(),
        tcr_c.clone(),
        &targets,
        &layout_cpu,
        bos_id,
        missing_id,
    );
    let tout_g = copy_doc_core_cube(
        tq_g.clone(),
        tk_g.clone(),
        tv_g.clone(),
        tr_g.clone(),
        ts_g.clone(),
        tsc_g.clone(),
        tb1_g.clone(),
        tb2_g.clone(),
        tcr_g.clone(),
        &layout_gpu.ids_cpu,
        &layout_gpu.prev_cpu,
        &layout_gpu.prev2_cpu,
        &targets,
        &doc_start,
        &prev_n_legal_cpu,
        &present_cpu,
        bos_id as i32,
        missing_id as i32,
    );
    let (_, r_tfwd) = check_vec(
        "copy_ties.out",
        tout_g.clone().into_data().try_into_vec::<f32>().unwrap(),
        tout_c.clone().into_data().try_into_vec::<f32>().unwrap(),
        2e-5,
        2e-5,
    )?;
    let tg_c = (tout_c
        * BT::<4>::from_data(TensorData::new(dout_tie.clone(), [b, t, 2, 36]), &cpu))
    .sum()
    .backward();
    let tg_g = (tout_g * BT::<4>::from_data(TensorData::new(dout_tie, [b, t, 2, 36]), &gpu_ad))
        .sum()
        .backward();
    let (_, r_tdq) = check_vec(
        "copy_ties.dq",
        tq_g.grad(&tg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        tq_c.grad(&tg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_tdk) = check_vec(
        "copy_ties.dk_h",
        tk_g.grad(&tg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        tk_c.grad(&tg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_tdv) = check_vec(
        "copy_ties.dv",
        tv_g.grad(&tg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        tv_c.grad(&tg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_tdr) = check_vec(
        "copy_ties.d_rec",
        tr_g.grad(&tg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        tr_c.grad(&tg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_tds) = check_vec(
        "copy_ties.d_self",
        ts_g.grad(&tg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        ts_c.grad(&tg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_tdsc) = check_vec(
        "copy_ties.d_scale",
        tsc_g
            .grad(&tg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        tsc_c
            .grad(&tg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_tdb1) = check_vec(
        "copy_ties.d_beta1",
        tb1_g
            .grad(&tg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        tb1_c
            .grad(&tg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_tdb2) = check_vec(
        "copy_ties.d_beta2",
        tb2_g
            .grad(&tg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        tb2_c
            .grad(&tg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_tdc) = check_vec(
        "copy_ties.d_credit",
        tcr_g
            .grad(&tg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        tcr_c
            .grad(&tg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    println!(
        "[PASS] copy_ties  rel: fwd={r_tfwd:.2e} dq={r_tdq:.2e} dk={r_tdk:.2e} dv={r_tdv:.2e} drec={r_tdr:.2e} dself={r_tds:.2e} dsc={r_tdsc:.2e} db1={r_tdb1:.2e} db2={r_tdb2:.2e} dcr={r_tdc:.2e}"
    );

    // T = 1 edge case
    {
        let ids1 = [7u32, bos_id];
        let tgt1 = [7u32, 5u32];
        let lay1_c = DocumentLayout::build(&ids1, &tgt1, 2, 1, bos_id, missing_id, &rope, &cpu);
        let lay1_g = DocumentLayout::build(&ids1, &tgt1, 2, 1, bos_id, missing_id, &rope, &gpu_ad);
        let ds1 = build_doc_start_cpu(&lay1_c.rel_cpu, 2, 1);
        let (pr1, pn1) = build_present_and_prev(&lay1_c, bos_id, missing_id);
        let q1 = BT::<4>::ones([2, 1, 2, 32], &gpu_ad).require_grad();
        let k1 = BT::<4>::zeros([2, 1, 2, 32], &gpu_ad).require_grad();
        let v1 = BT::<4>::ones([2, 1, 2, 32], &gpu_ad).require_grad();
        let r1 = BT::<3>::ones([2, 1, 2], &gpu_ad).require_grad();
        let s1 = BT::<3>::ones([2, 1, 2], &gpu_ad).require_grad();
        let sc1 = BT::<1>::ones([2], &gpu_ad).require_grad();
        let b11 = BT::<1>::ones([2], &gpu_ad).require_grad();
        let b21 = BT::<1>::ones([2], &gpu_ad).require_grad();
        let c1 = BT::<1>::ones([2], &gpu_ad).require_grad();
        let o1 = copy_doc_core_cube(
            q1.clone(),
            k1.clone(),
            v1.clone(),
            r1.clone(),
            s1.clone(),
            sc1.clone(),
            b11.clone(),
            b21.clone(),
            c1.clone(),
            &lay1_g.ids_cpu,
            &lay1_g.prev_cpu,
            &lay1_g.prev2_cpu,
            &tgt1,
            &ds1,
            &pn1,
            &pr1,
            bos_id as i32,
            missing_id as i32,
        );
        check_vec(
            "copy_t1.out",
            o1.clone().into_data().try_into_vec::<f32>().unwrap(),
            vec![0.0f32; 2 * 2 * 36],
            1e-6,
            1e-6,
        )?;
        let g1 = o1.sum().backward();
        check_vec(
            "copy_t1.dq",
            q1.grad(&g1)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            vec![0.0f32; 2 * 2 * 32],
            1e-6,
            1e-6,
        )?;
        check_vec(
            "copy_t1.dk_h",
            k1.grad(&g1)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            vec![0.0f32; 2 * 2 * 32],
            1e-6,
            1e-6,
        )?;
    }

    // ------------------------------------------------------------------------
    // Case 3: End-to-end DualCopyDoc::forward parity (including V5) vs src/copy.rs
    // ------------------------------------------------------------------------
    let d_model = cfg.d;
    let mut cfg_v5 = cfg.clone();
    cfg_v5.vstack = true;
    let mut ptr_cpu = DualCopyDoc::new(&cfg_v5, &cpu);
    let mut ptr_gpu = DualCopyDoc::new(&cfg_v5, &gpu_ad);

    let set_2d = |vals: Vec<f32>, dims: [usize; 2], dev: &Device| -> Param<BT<2>> {
        Param::from_tensor(BT::<2>::from_data(TensorData::new(vals, dims), dev).require_grad())
    };
    let set_1d = |vals: Vec<f32>, len: usize, dev: &Device| -> Param<BT<1>> {
        Param::from_tensor(BT::<1>::from_data(TensorData::new(vals, [len]), dev).require_grad())
    };

    let qw = make(d_model * 64, 21, 0.015);
    let kw = make(d_model * 64, 22, 0.015);
    let vw = make(d_model * 64, 23, 0.015);
    let qnw = make(64, 24, 0.01)
        .into_iter()
        .map(|x| 1.0 + x)
        .collect::<Vec<_>>();
    let knw = make(64, 25, 0.01)
        .into_iter()
        .map(|x| 1.0 + x)
        .collect::<Vec<_>>();
    let lsc = vec![0.15f32, -0.10f32];
    let gw = make(d_model + 65, 26, 0.012);
    let gb = vec![-1.7f32];
    let hcw = make(d_model * 4, 27, 0.015);
    let hcb = vec![0.1f32, -0.2f32, 0.15f32, 0.25f32];
    let wsh = vec![0.3f32, -0.25f32];
    let ucm = vec![0.2f32, -0.15f32, 0.35f32];
    let sb1 = vec![0.18f32];

    for (p, dev) in [(&mut ptr_cpu, &cpu), (&mut ptr_gpu, &gpu_ad)] {
        p.q.weight = set_2d(qw.clone(), [d_model, 64], dev);
        p.k.weight = set_2d(kw.clone(), [d_model, 64], dev);
        p.v.weight = set_2d(vw.clone(), [d_model, 64], dev);
        p.qn_w = set_2d(qnw.clone(), [2, 32], dev);
        p.kn_w = set_2d(knw.clone(), [2, 32], dev);
        p.log_scale = set_1d(lsc.clone(), 2, dev);
        p.gate.weight = set_2d(gw.clone(), [d_model + 65, 1], dev);
        p.gate.bias = Some(set_1d(gb.clone(), 1, dev));
        p.head_ctrl.weight = set_2d(hcw.clone(), [d_model, 4], dev);
        p.head_ctrl.bias = Some(set_1d(hcb.clone(), 4, dev));
        p.w_sharp = set_1d(wsh.clone(), 2, dev);
        p.u_cmp = set_1d(ucm.clone(), 3, dev);
        p.self_bias_1 = set_1d(sb1.clone(), 1, dev);
    }

    let h_vals = make(b * t * d_model, 30, 0.02);
    let dpg_vals = make(b * t, 31, 0.02);
    let dtm_vals = make(b * t, 32, 0.02);
    let h_cpu =
        BT::<3>::from_data(TensorData::new(h_vals.clone(), [b, t, d_model]), &cpu).require_grad();
    let h_gpu =
        BT::<3>::from_data(TensorData::new(h_vals, [b, t, d_model]), &gpu_ad).require_grad();

    let ref_out = ptr_cpu.forward(h_cpu.clone(), &targets, &layout_cpu, false, false);

    // Exact outer DualCopyDoc::forward graph wired to copy_doc_core_cube
    let gpu_out: CopyDocOutput = {
        let rms4 = |x: BT<4>, weight: BT<2>| -> BT<4> {
            let mean_sq = x.clone().powf_scalar(2.0).mean_dim(3);
            let normed = x / (mean_sq + config::EPS_F32).sqrt();
            normed * weight.reshape([1, 1, 2, 32])
        };
        let q = rms4(
            ptr_gpu
                .q
                .forward_3d(h_gpu.clone(), AmpPrecision::F32)
                .reshape([b, t, 2, 32]),
            ptr_gpu.qn_w.val(),
        );
        let key = rms4(
            ptr_gpu
                .k
                .forward_3d(h_gpu.clone(), AmpPrecision::F32)
                .reshape([b, t, 2, 32]),
            ptr_gpu.kn_w.val(),
        );
        let v = ptr_gpu
            .v
            .forward_3d(h_gpu.clone(), AmpPrecision::F32)
            .reshape([b, t, 2, 32]);
        let key_flat = key.reshape([b, t, 64]);
        let k_flat = if t > 1 {
            BT::cat(
                vec![
                    BT::<3>::zeros([b, 1, 64], &gpu_ad),
                    key_flat.slice([0..b, 0..(t - 1), 0..64]),
                ],
                1,
            )
        } else {
            BT::<3>::zeros([b, 1, 64], &gpu_ad)
        };
        let k_h = k_flat.reshape([b, t, 2, 32]);

        let ctrl = ptr_gpu
            .head_ctrl
            .forward_3d(h_gpu.clone(), AmpPrecision::F32);
        let mix_base = ctrl.clone().slice([0..b, 0..t, 0..1]).squeeze_dim::<2>(2);
        let rec0 = ctrl.clone().slice([0..b, 0..t, 1..2]).tanh() * 2.0;
        let rec1 = ctrl.clone().slice([0..b, 0..t, 2..3]).tanh() * 2.0;
        let self0 = ctrl.slice([0..b, 0..t, 3..4]).tanh() * 2.0;
        let self1 = ptr_gpu.self_bias_1.val().tanh().reshape([1, 1, 1]) * 2.0;

        let rec = BT::cat(vec![rec0, rec1], 2);
        let self_bias = BT::cat(vec![self0, self1.expand([b, t, 1])], 2);
        let scale = ptr_gpu
            .log_scale
            .val()
            .clamp(0.125f32.ln(), 4.0f32.ln())
            .exp()
            / 32.0f32.sqrt();
        let credit = BT::cat(
            vec![ptr_gpu.witness0.credit.val(), ptr_gpu.witness1.credit.val()],
            0,
        );

        let packed = copy_doc_core_cube(
            q.clone(),
            k_h,
            v,
            rec,
            self_bias,
            scale,
            ptr_gpu.beta1.val(),
            ptr_gpu.beta2.val(),
            credit,
            &layout_gpu.ids_cpu,
            &layout_gpu.prev_cpu,
            &layout_gpu.prev2_cpu,
            &targets,
            &doc_start,
            &prev_n_legal_cpu,
            &present_cpu,
            bos_id as i32,
            missing_id as i32,
        );

        let present_t = BT::<2>::from_data(TensorData::new(present_cpu.clone(), [b, t]), &gpu_ad);
        let ctx0 = packed
            .clone()
            .slice([0..b, 0..t, 0..1, 0..32])
            .squeeze_dim::<3>(2);
        let ctx1 = packed
            .clone()
            .slice([0..b, 0..t, 1..2, 0..32])
            .squeeze_dim::<3>(2);
        let peak0 = packed
            .clone()
            .slice([0..b, 0..t, 0..1, 32..33])
            .reshape([b, t]);
        let peak1 = packed
            .clone()
            .slice([0..b, 0..t, 1..2, 32..33])
            .reshape([b, t]);
        let sharp0 = packed
            .clone()
            .slice([0..b, 0..t, 0..1, 33..34])
            .reshape([b, t]);
        let sharp1 = packed
            .clone()
            .slice([0..b, 0..t, 1..2, 33..34])
            .reshape([b, t]);
        let lift0 = packed
            .clone()
            .slice([0..b, 0..t, 0..1, 34..35])
            .reshape([b, t]);
        let lift1 = packed
            .clone()
            .slice([0..b, 0..t, 1..2, 34..35])
            .reshape([b, t]);
        let mass0 = packed
            .clone()
            .slice([0..b, 0..t, 0..1, 35..36])
            .reshape([b, t]);
        let mass1 = packed.slice([0..b, 0..t, 1..2, 35..36]).reshape([b, t]);

        let u0 = ptr_gpu.u_cmp.val().slice(0..1).reshape([1, 1]);
        let u1 = ptr_gpu.u_cmp.val().slice(1..2).reshape([1, 1]);
        let u2 = ptr_gpu.u_cmp.val().slice(2..3).reshape([1, 1]);
        let mut mix_logit = mix_base
            + (peak0.clone() - peak1.clone()) * u0
            + (sharp0.clone() - sharp1.clone()) * u1
            + (lift0.clone() - lift1.clone()) * u2;

        let v5_terms = ptr_gpu.v5.as_ref().map(|v5| {
            let inv_sqrt_d = 1.0f32 / 32.0f32.sqrt();
            let c0_hat = rms_norm_unit_3d(ctx0.clone());
            let c1_hat = rms_norm_unit_3d(ctx1.clone());
            let q0 = q
                .clone()
                .slice([0..b, 0..t, 0..1, 0..32])
                .squeeze_dim::<3>(2);
            let q1 = q.slice([0..b, 0..t, 1..2, 0..32]).squeeze_dim::<3>(2);
            let wv0 = v5.w_ver.val().slice([0..1, 0..32]).reshape([1, 1, 32]);
            let wv1 = v5.w_ver.val().slice([1..2, 0..32]).reshape([1, 1, 32]);
            let wa = v5.w_agr.val().reshape([1, 1, 32]);

            let phi0 = (q0 * c0_hat.clone() * wv0).sum_dim(2).squeeze_dim::<2>(2)
                * present_t.clone()
                * inv_sqrt_d;
            let phi1 = (q1 * c1_hat.clone() * wv1).sum_dim(2).squeeze_dim::<2>(2)
                * present_t.clone()
                * inv_sqrt_d;
            let psi = (c0_hat * c1_hat * wa).sum_dim(2).squeeze_dim::<2>(2)
                * present_t.clone()
                * inv_sqrt_d;
            let vm0 = v5.v_mix.val().slice(0..1).reshape([1, 1]);
            let vm1 = v5.v_mix.val().slice(1..2).reshape([1, 1]);
            mix_logit = mix_logit.clone() + phi0.clone() * vm0 - phi1.clone() * vm1;
            (phi0, phi1, psi, v5)
        });

        let pi0 = sigmoid(mix_logit);
        let pi1 = pi0.clone().neg() + 1.0;
        let mass_mix = pi0.clone() * mass0 + pi1.clone() * mass1;
        let peak_mix = (pi0.clone() * peak0 + pi1.clone() * peak1).unsqueeze_dim::<3>(2);
        let ctx_cat = BT::cat(vec![ctx0, ctx1], 2);
        let tr0 = ptr_gpu.witness0.trust.val().reshape([1, 1]);
        let tr1 = ptr_gpu.witness1.trust.val().reshape([1, 1]);
        let ws0 = ptr_gpu.w_sharp.val().slice(0..1).reshape([1, 1]);
        let ws1 = ptr_gpu.w_sharp.val().slice(1..2).reshape([1, 1]);
        let mut pre_gate = ptr_gpu
            .gate
            .forward_3d(
                BT::cat(vec![h_gpu.clone(), ctx_cat, peak_mix], 2),
                AmpPrecision::F32,
            )
            .squeeze_dim::<2>(2)
            + pi0.clone() * (lift0 * tr0)
            + pi1.clone() * (lift1 * tr1)
            + sharp0 * ws0
            + sharp1 * ws1;
        if let Some((phi0, phi1, psi, v5)) = v5_terms {
            let vg0 = v5.v_gate.val().slice(0..1).reshape([1, 1]);
            let vg1 = v5.v_gate.val().slice(1..2).reshape([1, 1]);
            let vag = v5.v_agr_gate.val().reshape([1, 1]);
            pre_gate = pre_gate + pi0 * (phi0 * vg0) + pi1 * (phi1 * vg1) + psi * vag;
        }
        CopyDocOutput {
            pre_gate,
            target_mass: mass_mix,
            enabled: present_t,
            guard_weight: ptr_gpu.confidence.val(),
        }
    };

    let (_, r_pg) = check_vec(
        "dual_copy.pre_gate",
        gpu_out
            .pre_gate
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        ref_out
            .pre_gate
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        2e-5,
        2e-5,
    )?;
    let (_, r_tm) = check_vec(
        "dual_copy.target_mass",
        gpu_out
            .target_mass
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        ref_out
            .target_mass
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        2e-5,
        2e-5,
    )?;
    check_vec(
        "dual_copy.enabled",
        gpu_out.enabled.into_data().try_into_vec::<f32>().unwrap(),
        ref_out.enabled.into_data().try_into_vec::<f32>().unwrap(),
        1e-6,
        1e-6,
    )?;

    let e2e_loss_c = (ref_out.pre_gate
        * BT::<2>::from_data(TensorData::new(dpg_vals.clone(), [b, t]), &cpu))
    .sum()
        + (ref_out.target_mass
            * BT::<2>::from_data(TensorData::new(dtm_vals.clone(), [b, t]), &cpu))
        .sum();
    let e2e_loss_g = (gpu_out.pre_gate
        * BT::<2>::from_data(TensorData::new(dpg_vals, [b, t]), &gpu_ad))
    .sum()
        + (gpu_out.target_mass * BT::<2>::from_data(TensorData::new(dtm_vals, [b, t]), &gpu_ad))
            .sum();
    let eg_c = e2e_loss_c.backward();
    let eg_g = e2e_loss_g.backward();

    let (_, r_dh) = check_vec(
        "dual_copy.dh",
        h_gpu
            .grad(&eg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        h_cpu
            .grad(&eg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_dqw) = check_vec(
        "dual_copy.dq_w",
        ptr_gpu
            .q
            .weight
            .val()
            .grad(&eg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        ptr_cpu
            .q
            .weight
            .val()
            .grad(&eg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_dkw) = check_vec(
        "dual_copy.dk_w",
        ptr_gpu
            .k
            .weight
            .val()
            .grad(&eg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        ptr_cpu
            .k
            .weight
            .val()
            .grad(&eg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_dvw) = check_vec(
        "dual_copy.dv_w",
        ptr_gpu
            .v
            .weight
            .val()
            .grad(&eg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        ptr_cpu
            .v
            .weight
            .val()
            .grad(&eg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_dlsc) = check_vec(
        "dual_copy.d_log_scale",
        ptr_gpu
            .log_scale
            .val()
            .grad(&eg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        ptr_cpu
            .log_scale
            .val()
            .grad(&eg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_dw0) = check_vec(
        "dual_copy.d_witness0_credit",
        ptr_gpu
            .witness0
            .credit
            .val()
            .grad(&eg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        ptr_cpu
            .witness0
            .credit
            .val()
            .grad(&eg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_dsb1) = check_vec(
        "dual_copy.d_self_bias_1",
        ptr_gpu
            .self_bias_1
            .val()
            .grad(&eg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        ptr_cpu
            .self_bias_1
            .val()
            .grad(&eg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    let (_, r_dhcb) = check_vec(
        "dual_copy.d_head_ctrl_bias",
        ptr_gpu
            .head_ctrl
            .bias
            .as_ref()
            .unwrap()
            .val()
            .grad(&eg_g)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        ptr_cpu
            .head_ctrl
            .bias
            .as_ref()
            .unwrap()
            .val()
            .grad(&eg_c)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        5e-5,
        5e-5,
    )?;
    println!(
        "[PASS] dual_copy  rel: pg={r_pg:.2e} tm={r_tm:.2e} dh={r_dh:.2e} dqw={r_dqw:.2e} dkw={r_dkw:.2e} dvw={r_dvw:.2e} dlsc={r_dlsc:.2e} dw0={r_dw0:.2e} dsb1={r_dsb1:.2e} dhcb={r_dhcb:.2e}"
    );
    Ok(())
}
