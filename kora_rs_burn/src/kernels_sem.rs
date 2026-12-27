//! Fused CubeCL 0.11.4 GPU kernels for Kora v3.0 `SemanticReader` LatinXOR candidate
//! selection, deterministic zero-atomic load histogramming, fused weighted SemBank gather,
//! pure-`u32` GPU Engram n-gram hashing, and Paper 02 2D joint-address balancing:
//! 1. `latin_xor_select_kernel` / `latin_xor_select_2d_kernel`: fuses left/right top-`min(N, 8)`
//!    shortlists (keeping natural `0..N` order when `N <= 8`), `count * count` pair score top-8
//!    (optionally adding `b2d[h, iv, jv]` for Paper 02 2D anti-collapse), bitwise XOR index
//!    computation, `term[h, m, i ^ j] * sem_lambda` reranking, and final top-4 selection
//!    into a single launch with zero shared memory and register-resident `Array` storage.
//! 2. `latin_xor_hist_kernel`: computes `[H, N]` `counts_i` and `counts_j` in one deterministic
//!    256-thread-per-`(h, bin)` shared-memory reduction with zero atomics and zero intermediate
//!    `repeat_dim` / `scatter` allocations.
//! 3. `sem_weighted_gather_cube`: differentiable weighted 4-slot SemBank value gather
//!    `read[h, m, v] = sum_k prob[h, m, k] * values[h, idx[h, m, k], v]` that never materializes
//!    or saves the `[H, M, 4, V]` intermediate tensor.
//! 4. `engram_hash_cube`: pure-`u32` Mersenne (`2^31 - 1`) GPU hashing for `SkipHashEngram`
//!    (`v3.0` and `V3_DualBandEngram`), replacing the per-microbatch CPU hash loop and 2x H2D uploads.
//!
//! All operations dispatch automatically on CubeCL GPU backends (Vulkan / WGPU / CUDA / ROCm)
//! across both plain and `Autodiff` devices through Burn's
//! `#[backend_extension(Cube, Fusion, Autodiff)]` boundary.

use burn::backend::autodiff::{
    Autodiff, NodeId,
    checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn::backend::fusion::custom::TensorSpec;
use burn::backend::ops::{FloatTensorOps, IntTensorOps};
use burn::backend::wgpu::{CubeBackend, CubeTensor, into_contiguous};
use burn::backend::{
    AutodiffBackend, Backend, Dispatch, DispatchDevice, TensorMetadata, backend_extension,
    tensor::{FloatTensor, IntTensor},
};
use burn::cubecl;
use burn::cubecl::prelude::*;
use burn::tensor::{
    DType, Device, FloatDType, IndexingUpdateOp, Int, IntDType, Shape, Tensor as BT, TensorData,
};

const THREADS: u32 = 256;
const GATHER_BWD_PROB_THREADS: u32 = 64;
const MERSENNE_P: u32 = 0x7FFF_FFFFu32;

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
fn alloc_i32(proto: &CubeTensor, shape: Shape) -> CubeTensor {
    CubeBackend::int_empty(shape, &proto.device, IntDType::I32)
}

// ============================================================================
// 1. Register-Resident Top-K Helpers (Constant-Indexed for Full SPIR-V SROA)
// ============================================================================

/// Read element `idx` from an 8-element register `Array<f32>` using constant indices only.
#[cube]
fn get8_f32(arr: &Array<f32>, idx: usize) -> f32 {
    let mut out = arr[0usize];
    #[unroll]
    for s in 1..8usize {
        out = select(idx == s, arr[s], out);
    }
    out
}

/// Read element `idx` from an 8-element register `Array<u32>` using constant indices only.
#[cube]
fn get8_u32(arr: &Array<u32>, idx: usize) -> u32 {
    let mut out = arr[0usize];
    #[unroll]
    for s in 1..8usize {
        out = select(idx == s, arr[s], out);
    }
    out
}

/// Branchless descending top-8 insertion with smaller-index tie-breaking.
///
/// Candidates must arrive in strictly increasing `cand_idx` order; once all 8 slots are filled,
/// any candidate with `cand_val <= vals[7]` cannot beat an earlier slot and is skipped in O(1).
#[cube]
fn topk_insert_8(vals: &mut Array<f32>, idxs: &mut Array<u32>, cand_val: f32, cand_idx: u32) {
    if idxs[7usize] == 0xFFFF_FFFFu32 || cand_val > vals[7usize] {
        let mut v = cand_val;
        let mut idx = cand_idx;
        #[unroll]
        for s in 0..8usize {
            let cur_v = vals[s];
            let cur_i = idxs[s];
            let tie_or_gt = select(cur_v == v, cur_i < idx, cur_v > v);
            let not_cur_empty = select(cur_i == 0xFFFF_FFFFu32, false, tie_or_gt);
            let keep = select(idx == 0xFFFF_FFFFu32, true, not_cur_empty);
            vals[s] = select(keep, cur_v, v);
            idxs[s] = select(keep, cur_i, idx);
            v = select(keep, v, cur_v);
            idx = select(keep, idx, cur_i);
        }
    }
}

/// Branchless descending top-4 rerank insertion carrying `(ti, tj, tx)` with smaller-`cand_ord`
/// tie-breaking.
#[cube]
fn topk_insert_4(
    vals: &mut Array<f32>,
    ords: &mut Array<u32>,
    tis: &mut Array<u32>,
    tjs: &mut Array<u32>,
    txs: &mut Array<u32>,
    cand_val: f32,
    cand_ord: u32,
    cand_i: u32,
    cand_j: u32,
    cand_x: u32,
) {
    if ords[3usize] == 0xFFFF_FFFFu32 || cand_val > vals[3usize] {
        let mut v = cand_val;
        let mut o = cand_ord;
        let mut ci = cand_i;
        let mut cj = cand_j;
        let mut cx = cand_x;
        #[unroll]
        for s in 0..4usize {
            let cur_v = vals[s];
            let cur_o = ords[s];
            let cur_i = tis[s];
            let cur_j = tjs[s];
            let cur_x = txs[s];
            let tie_or_gt = select(cur_v == v, cur_o < o, cur_v > v);
            let not_cur_empty = select(cur_o == 0xFFFF_FFFFu32, false, tie_or_gt);
            let keep = select(o == 0xFFFF_FFFFu32, true, not_cur_empty);
            vals[s] = select(keep, cur_v, v);
            ords[s] = select(keep, cur_o, o);
            tis[s] = select(keep, cur_i, ci);
            tjs[s] = select(keep, cur_j, cj);
            txs[s] = select(keep, cur_x, cx);
            v = select(keep, v, cur_v);
            o = select(keep, o, cur_o);
            ci = select(keep, ci, cur_i);
            cj = select(keep, cj, cur_j);
            cx = select(keep, cx, cur_x);
        }
    }
}

// ============================================================================
// 2. Fused LatinXOR Candidate Selection Kernel (`latin_xor_select_kernel`)
// ============================================================================

/// Single-launch fused LatinXOR discrete selection:
/// 1 thread per `(h, m)` row computes left/right top-`min(N, 8)` shortlists, forms all
/// `count * count` pairs for top-8, evaluates `term[h, m, i ^ j] * sem_lambda`, and emits
/// exact top-4 `(ti, tj, tx)` indices (`[H, M, 4]` `i32`).
#[cube(launch_unchecked)]
fn latin_xor_select_kernel(
    left: &Tensor<f32>,
    right: &Tensor<f32>,
    term: &Tensor<f32>,
    b1: &Tensor<f32>,
    b2: &Tensor<f32>,
    ti: &mut Tensor<i32>,
    tj: &mut Tensor<i32>,
    tx: &mut Tensor<i32>,
    hm: usize,
    m: usize,
    n: usize,
    sem_lambda: f32,
) {
    let row = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if row >= hm {
        terminate!();
    }
    let h_idx = row / m;
    let row_base = row * n;
    let bias_base = h_idx * n;

    let mut av = Array::<f32>::new(8usize);
    let mut ai = Array::<u32>::new(8usize);
    let mut bv = Array::<f32>::new(8usize);
    let mut bi = Array::<u32>::new(8usize);
    #[unroll]
    for s in 0..8usize {
        av[s] = -3.4028234e38f32;
        ai[s] = 0xFFFF_FFFFu32;
        bv[s] = -3.4028234e38f32;
        bi[s] = 0xFFFF_FFFFu32;
    }

    let count = select(n < 8usize, n, 8usize);

    if n <= 8usize {
        // Match `shortlist` when `count >= N`: keep natural `0..N` order without sorting.
        #[unroll]
        for k in 0..8usize {
            if k < n {
                av[k] = left[row_base + k] + b1[bias_base + k];
                ai[k] = k as u32;
                bv[k] = right[row_base + k] + b2[bias_base + k];
                bi[k] = k as u32;
            }
        }
    } else {
        for k in 0..n {
            let lv = left[row_base + k] + b1[bias_base + k];
            topk_insert_8(&mut av, &mut ai, lv, k as u32);
        }
        for k in 0..n {
            let rv = right[row_base + k] + b2[bias_base + k];
            topk_insert_8(&mut bv, &mut bi, rv, k as u32);
        }
    }

    // Top-8 over row-major `pair_id = p * count + q` (`count >= 4` => `count * count >= 16 >= 8`).
    let mut score8 = Array::<f32>::new(8usize);
    let mut pair8 = Array::<u32>::new(8usize);
    #[unroll]
    for s in 0..8usize {
        score8[s] = -3.4028234e38f32;
        pair8[s] = 0xFFFF_FFFFu32;
    }

    for p in 0..count {
        let ap = get8_f32(&av, p);
        let p_off = p * count;
        for q in 0..count {
            let s = ap + get8_f32(&bv, q);
            let pid = (p_off + q) as u32;
            topk_insert_8(&mut score8, &mut pair8, s, pid);
        }
    }

    // Rerank top-8 candidates with `term[h, m, i ^ j] * sem_lambda` and keep top-4.
    let mut rr4 = Array::<f32>::new(4usize);
    let mut ord4 = Array::<u32>::new(4usize);
    let mut ti4 = Array::<u32>::new(4usize);
    let mut tj4 = Array::<u32>::new(4usize);
    let mut tx4 = Array::<u32>::new(4usize);
    #[unroll]
    for s in 0..4usize {
        rr4[s] = -3.4028234e38f32;
        ord4[s] = 0xFFFF_FFFFu32;
        ti4[s] = 0u32;
        tj4[s] = 0u32;
        tx4[s] = 0u32;
    }

    for r in 0..8usize {
        let pid = get8_u32(&pair8, r) as usize;
        let ip = pid / count;
        let jp = pid - ip * count;
        let iv = get8_u32(&ai, ip);
        let jv = get8_u32(&bi, jp);
        let xv = iv ^ jv;
        let x_usize = xv as usize;
        let mut t_val = 0.0f32;
        if x_usize < n {
            t_val = term[row_base + x_usize];
        }
        let rr = get8_f32(&score8, r) + t_val * sem_lambda;
        topk_insert_4(
            &mut rr4, &mut ord4, &mut ti4, &mut tj4, &mut tx4, rr, r as u32, iv, jv, xv,
        );
    }

    let out_base = row * 4usize;
    #[unroll]
    for s in 0..4usize {
        ti[out_base + s] = ti4[s] as i32;
        tj[out_base + s] = tj4[s] as i32;
        tx[out_base + s] = tx4[s] as i32;
    }
}

/// Single-launch fused LatinXOR discrete selection with Paper 02 2D joint-address bias `b2d[H, N, N]`.
///
/// Adds `b2d[h, iv, jv]` directly to the `count * count` pair shortlist score `(av[p] + bv[q]) + b2d`
/// before top-8 selection (9 storage bindings, 0 B LDS, zero atomics). `b2d` affects discrete cell
/// membership only and never enters the downstream read-probability softmax (loss-free invariant).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn latin_xor_select_2d_kernel(
    left: &Tensor<f32>,
    right: &Tensor<f32>,
    term: &Tensor<f32>,
    b1: &Tensor<f32>,
    b2: &Tensor<f32>,
    b2d: &Tensor<f32>,
    ti: &mut Tensor<i32>,
    tj: &mut Tensor<i32>,
    tx: &mut Tensor<i32>,
    hm: usize,
    m: usize,
    n: usize,
    sem_lambda: f32,
) {
    let row = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if row >= hm {
        terminate!();
    }
    let h_idx = row / m;
    let row_base = row * n;
    let bias_base = h_idx * n;

    let mut av = Array::<f32>::new(8usize);
    let mut ai = Array::<u32>::new(8usize);
    let mut bv = Array::<f32>::new(8usize);
    let mut bi = Array::<u32>::new(8usize);
    #[unroll]
    for s in 0..8usize {
        av[s] = -3.4028234e38f32;
        ai[s] = 0xFFFF_FFFFu32;
        bv[s] = -3.4028234e38f32;
        bi[s] = 0xFFFF_FFFFu32;
    }

    let count = select(n < 8usize, n, 8usize);

    if n <= 8usize {
        #[unroll]
        for k in 0..8usize {
            if k < n {
                av[k] = left[row_base + k] + b1[bias_base + k];
                ai[k] = k as u32;
                bv[k] = right[row_base + k] + b2[bias_base + k];
                bi[k] = k as u32;
            }
        }
    } else {
        for k in 0..n {
            let lv = left[row_base + k] + b1[bias_base + k];
            topk_insert_8(&mut av, &mut ai, lv, k as u32);
        }
        for k in 0..n {
            let rv = right[row_base + k] + b2[bias_base + k];
            topk_insert_8(&mut bv, &mut bi, rv, k as u32);
        }
    }

    let mut score8 = Array::<f32>::new(8usize);
    let mut pair8 = Array::<u32>::new(8usize);
    #[unroll]
    for s in 0..8usize {
        score8[s] = -3.4028234e38f32;
        pair8[s] = 0xFFFF_FFFFu32;
    }

    let b2d_head_base = h_idx * n * n;
    for p in 0..count {
        let ap = get8_f32(&av, p);
        let iv_row = b2d_head_base + (get8_u32(&ai, p) as usize) * n;
        let p_off = p * count;
        for q in 0..count {
            let jv = get8_u32(&bi, q) as usize;
            let s = ap + get8_f32(&bv, q) + b2d[iv_row + jv];
            let pid = (p_off + q) as u32;
            topk_insert_8(&mut score8, &mut pair8, s, pid);
        }
    }

    let mut rr4 = Array::<f32>::new(4usize);
    let mut ord4 = Array::<u32>::new(4usize);
    let mut ti4 = Array::<u32>::new(4usize);
    let mut tj4 = Array::<u32>::new(4usize);
    let mut tx4 = Array::<u32>::new(4usize);
    #[unroll]
    for s in 0..4usize {
        rr4[s] = -3.4028234e38f32;
        ord4[s] = 0xFFFF_FFFFu32;
        ti4[s] = 0u32;
        tj4[s] = 0u32;
        tx4[s] = 0u32;
    }

    for r in 0..8usize {
        let pid = get8_u32(&pair8, r) as usize;
        let ip = pid / count;
        let jp = pid - ip * count;
        let iv = get8_u32(&ai, ip);
        let jv = get8_u32(&bi, jp);
        let xv = iv ^ jv;
        let x_usize = xv as usize;
        let mut t_val = f32::new(0.0f32);
        if x_usize < n {
            t_val = term[row_base + x_usize];
        }
        let rr = get8_f32(&score8, r) + t_val * sem_lambda;
        topk_insert_4(
            &mut rr4, &mut ord4, &mut ti4, &mut tj4, &mut tx4, rr, r as u32, iv, jv, xv,
        );
    }

    let out_base = row * 4usize;
    #[unroll]
    for s in 0..4usize {
        ti[out_base + s] = ti4[s] as i32;
        tj[out_base + s] = tj4[s] as i32;
        tx[out_base + s] = tx4[s] as i32;
    }
}

/// Packs flat per-head cell indices `ti * N + tj` and repeated `valid_f` weights into `[H, M * 4]`
/// for 2D cell histogramming via Burn's native `float_scatter` (5 bindings, 0 B LDS, 0 atomics).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn latin_xor_cell_prep_kernel(
    ti: &Tensor<i32>,
    tj: &Tensor<i32>,
    valid_f: &Tensor<f32>,
    cell_idx: &mut Tensor<i32>,
    cell_w: &mut Tensor<f32>,
    hm: usize,
    m: usize,
    n: usize,
) {
    let row = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if row >= hm {
        terminate!();
    }
    let mi = row % m;
    let vf = valid_f[mi];
    let n_i32 = n as i32;
    let base = row * 4usize;
    #[unroll]
    for s in 0..4usize {
        cell_idx[base + s] = ti[base + s] * n_i32 + tj[base + s];
        cell_w[base + s] = vf;
    }
}

// ============================================================================
// 3. Zero-Atomic Deterministic Load Histogram (`latin_xor_hist_kernel`)
// ============================================================================

/// 1 workgroup of 256 threads per `(h, bin)` reduces all `M` tokens across both `ti` and `tj`
/// into `counts_i[h, bin]` and `counts_j[h, bin]` in a single pass with zero atomics and 2 KiB LDS.
#[cube(launch_unchecked)]
fn latin_xor_hist_kernel(
    ti: &Tensor<i32>,
    tj: &Tensor<i32>,
    valid_f: &Tensor<f32>,
    counts_i: &mut Tensor<f32>,
    counts_j: &mut Tensor<f32>,
    h: usize,
    m: usize,
    n: usize,
) {
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= h * n {
        terminate!();
    }
    let h_idx = job / n;
    let bin = (job - h_idx * n) as i32;
    let lane = UNIT_POS_X as usize;

    let mut sm_i = Shared::<[f32]>::new_slice(256usize);
    let mut sm_j = Shared::<[f32]>::new_slice(256usize);

    let head_base = h_idx * m * 4usize;
    let mut acc_i = 0.0f32;
    let mut acc_j = 0.0f32;
    let mut mi = lane;
    while mi < m {
        let vf = valid_f[mi];
        let off = head_base + mi * 4usize;
        let mut hit_i = 0.0f32;
        let mut hit_j = 0.0f32;
        #[unroll]
        for k in 0..4usize {
            hit_i += select(ti[off + k] == bin, 1.0f32, 0.0f32);
            hit_j += select(tj[off + k] == bin, 1.0f32, 0.0f32);
        }
        acc_i += vf * hit_i;
        acc_j += vf * hit_j;
        mi += 256usize;
    }

    sm_i[lane] = acc_i;
    sm_j[lane] = acc_j;
    sync_cube();

    let mut step = 128usize;
    while step > 0usize {
        if lane < step {
            let vi = sm_i[lane] + sm_i[lane + step];
            let vj = sm_j[lane] + sm_j[lane + step];
            sm_i[lane] = vi;
            sm_j[lane] = vj;
        }
        sync_cube();
        step /= 2usize;
    }

    if lane == 0usize {
        counts_i[job] = sm_i[0usize];
        counts_j[job] = sm_j[0usize];
    }
}

// ============================================================================
// 3b. Fused Weighted SemBank Gather Forward & Backward Kernels (Opt 13B-1)
// ============================================================================

/// Fused 4-slot weighted SemBank value gather (`[H, N2, V]`, `[H, M, 4]`, `[H, M, 4]` -> `[H, M, V]`).
///
/// 1 workgroup per `(h, m)` row reads the 4 indices and probabilities once into uniform registers
/// and accumulates `sum_{k=0..4} prob[h, m, k] * values[h, idx[h, m, k], v]` across coalesced `v`
/// lanes without materializing `[H, M, 4, V]` (4 bindings, 0 B LDS, 0 atomics).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sem_weighted_gather_fwd_kernel(
    values: &Tensor<f32>,
    idx: &Tensor<i32>,
    prob: &Tensor<f32>,
    read: &mut Tensor<f32>,
    hm: usize,
    m: usize,
    n2: usize,
    v_dim: usize,
) {
    let row = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if row >= hm {
        terminate!();
    }
    let h_idx = row / m;
    let slot_base = row * 4usize;
    let head_val_base = h_idx * n2 * v_dim;

    let b0 = head_val_base + (idx[slot_base] as usize) * v_dim;
    let b1 = head_val_base + (idx[slot_base + 1usize] as usize) * v_dim;
    let b2 = head_val_base + (idx[slot_base + 2usize] as usize) * v_dim;
    let b3 = head_val_base + (idx[slot_base + 3usize] as usize) * v_dim;
    let p0 = prob[slot_base];
    let p1 = prob[slot_base + 1usize];
    let p2 = prob[slot_base + 2usize];
    let p3 = prob[slot_base + 3usize];
    let out_base = row * v_dim;

    let stride = CUBE_DIM_X as usize;
    let mut v = UNIT_POS_X as usize;
    while v < v_dim {
        let acc =
            p0 * values[b0 + v] + p1 * values[b1 + v] + p2 * values[b2 + v] + p3 * values[b3 + v];
        read[out_base + v] = acc;
        v += stride;
    }
}

/// Fused zero-atomic `d_prob[H, M, 4]` backward kernel for [`sem_weighted_gather_cube`].
///
/// 1 workgroup of 64 threads per `(h, m)` reads `d_read[h, m, v]` once and computes all four
/// dot products `sum_v d_read[h, m, v] * values[h, idx[h, m, k], v]` using 1 KiB LDS and 0 atomics.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sem_weighted_gather_bwd_prob_kernel(
    d_read: &Tensor<f32>,
    values: &Tensor<f32>,
    idx: &Tensor<i32>,
    d_prob: &mut Tensor<f32>,
    hm: usize,
    m: usize,
    n2: usize,
    v_dim: usize,
) {
    let row = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if row >= hm {
        terminate!();
    }
    let h_idx = row / m;
    let lane = UNIT_POS_X as usize;
    let slot_base = row * 4usize;
    let head_val_base = h_idx * n2 * v_dim;

    let b0 = head_val_base + (idx[slot_base] as usize) * v_dim;
    let b1 = head_val_base + (idx[slot_base + 1usize] as usize) * v_dim;
    let b2 = head_val_base + (idx[slot_base + 2usize] as usize) * v_dim;
    let b3 = head_val_base + (idx[slot_base + 3usize] as usize) * v_dim;
    let dr_base = row * v_dim;

    let mut acc0 = f32::new(0.0f32);
    let mut acc1 = f32::new(0.0f32);
    let mut acc2 = f32::new(0.0f32);
    let mut acc3 = f32::new(0.0f32);

    let mut v = lane;
    while v < v_dim {
        let dr = d_read[dr_base + v];
        acc0 += dr * values[b0 + v];
        acc1 += dr * values[b1 + v];
        acc2 += dr * values[b2 + v];
        acc3 += dr * values[b3 + v];
        v += 64usize;
    }

    let mut sh0 = Shared::<[f32]>::new_slice(64usize);
    let mut sh1 = Shared::<[f32]>::new_slice(64usize);
    let mut sh2 = Shared::<[f32]>::new_slice(64usize);
    let mut sh3 = Shared::<[f32]>::new_slice(64usize);
    sh0[lane] = acc0;
    sh1[lane] = acc1;
    sh2[lane] = acc2;
    sh3[lane] = acc3;
    sync_cube();

    let mut step = 32usize;
    while step > 0usize {
        if lane < step {
            let v0 = sh0[lane] + sh0[lane + step];
            let v1 = sh1[lane] + sh1[lane + step];
            let v2 = sh2[lane] + sh2[lane + step];
            let v3 = sh3[lane] + sh3[lane + step];
            sh0[lane] = v0;
            sh1[lane] = v1;
            sh2[lane] = v2;
            sh3[lane] = v3;
        }
        sync_cube();
        step /= 2usize;
    }

    if lane == 0usize {
        d_prob[slot_base] = sh0[0usize];
        d_prob[slot_base + 1usize] = sh1[0usize];
        d_prob[slot_base + 2usize] = sh2[0usize];
        d_prob[slot_base + 3usize] = sh3[0usize];
    }
}

/// Scales `d_read[H, M, V]` by `prob[H, M, 4]` into contiguous `scaled_dr[H, M * 4, V]` in one
/// pass so Burn's native `float_scatter(..., Add)` accumulates `d_values[H, N2, V]` without saving
/// `[H, M, 4, V]` across forward -> backward (3 bindings, 0 B LDS, 0 atomics).
#[cube(launch_unchecked)]
fn sem_weighted_gather_scale_dr_kernel(
    d_read: &Tensor<f32>,
    prob: &Tensor<f32>,
    scaled_dr: &mut Tensor<f32>,
    hm: usize,
    v_dim: usize,
) {
    let row = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if row >= hm {
        terminate!();
    }
    let slot_base = row * 4usize;
    let p0 = prob[slot_base];
    let p1 = prob[slot_base + 1usize];
    let p2 = prob[slot_base + 2usize];
    let p3 = prob[slot_base + 3usize];

    let dr_base = row * v_dim;
    let out0 = slot_base * v_dim;
    let out1 = out0 + v_dim;
    let out2 = out1 + v_dim;
    let out3 = out2 + v_dim;

    let stride = CUBE_DIM_X as usize;
    let mut v = UNIT_POS_X as usize;
    while v < v_dim {
        let dr = d_read[dr_base + v];
        scaled_dr[out0 + v] = dr * p0;
        scaled_dr[out1 + v] = dr * p1;
        scaled_dr[out2 + v] = dr * p2;
        scaled_dr[out3 + v] = dr * p3;
        v += stride;
    }
}

// ============================================================================
// 3c. Pure-u32 GPU SkipHashEngram Hashing Kernel (Opt 13B-1b)
// ============================================================================

/// Exact reduction `x mod (2^31 - 1)` for any `u32` without 64-bit arithmetic.
#[cube]
fn mod_mersenne_u32(x: u32) -> u32 {
    let r = (x & MERSENNE_P) + (x >> 31u32);
    select(r >= MERSENNE_P, r - MERSENNE_P, r)
}

/// Exact `(a + b) mod (2^31 - 1)` for `a, b < 2^31 - 1`.
#[cube]
fn add_mod_p(a: u32, b: u32) -> u32 {
    mod_mersenne_u32(a + b)
}

/// Exact `(a * b) mod (2^31 - 1)` for `a, b < 2^31 - 1` using pure 32-bit `u32` limb arithmetic
/// (zero `u64`/`i64` in SPIR-V; exact because `2^31 == 1 (mod P)` and every partial product `< 2^32`).
#[cube]
fn mul_mod_p(a: u32, b: u32) -> u32 {
    let a0 = a & 0xFFFFu32;
    let a1 = a >> 16u32;
    let b0 = b & 0xFFFFu32;
    let b1 = b >> 16u32;

    let p0 = a0 * b0;
    let p1 = a0 * b1 + a1 * b0;
    let p2 = a1 * b1;

    let t0 = mod_mersenne_u32(p0);
    let t1 = mod_mersenne_u32((p1 >> 15u32) + ((p1 & 0x7FFFu32) << 16u32));
    let t2 = mod_mersenne_u32(p2 << 1u32);
    add_mod_p(add_mod_p(t0, t1), t2)
}

#[cube]
fn engram_hash2(t0: u32, t1: u32, modulus: u32, salt: u32, mult: u32, mix: u32) -> i32 {
    let h0 = mod_mersenne_u32(t0 ^ salt);
    let h1 = add_mod_p(
        mul_mod_p(h0, mult),
        add_mod_p(mod_mersenne_u32(t1), 9176u32),
    );
    let hx = mod_mersenne_u32(h1 ^ (h1 >> 16u32));
    let hm = mul_mod_p(hx, mix);
    ((hm ^ (hm >> 13u32)) % modulus) as i32
}

#[cube]
fn engram_hash3(t0: u32, t1: u32, t2: u32, modulus: u32, salt: u32, mult: u32, mix: u32) -> i32 {
    let h0 = mod_mersenne_u32(t0 ^ salt);
    let h1 = add_mod_p(
        mul_mod_p(h0, mult),
        add_mod_p(mod_mersenne_u32(t1), 9176u32),
    );
    let h2 = add_mod_p(
        mul_mod_p(h1, mult),
        add_mod_p(mod_mersenne_u32(t2), 18352u32),
    );
    let hx = mod_mersenne_u32(h2 ^ (h2 >> 16u32));
    let hm = mul_mod_p(hx, mix);
    ((hm ^ (hm >> 13u32)) % modulus) as i32
}

/// Computes exact `SkipHashEngram` table indices `id0[N, 4]` and `id1[N, 4]` on GPU using pure
/// 32-bit Mersenne arithmetic (4 bindings, 0 B LDS, 0 atomics).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn engram_hash_kernel(
    ids: &Tensor<i32>,
    rel: &Tensor<i32>,
    id0: &mut Tensor<i32>,
    id1: &mut Tensor<i32>,
    n: usize,
    missing_id: u32,
    bi: u32,
    tri: u32,
    is_v3: u32,
) {
    let pos = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if pos >= n {
        terminate!();
    }
    let r = rel[pos];
    let x = ids[pos] as u32;
    let mut prev = missing_id;
    if r >= 1i32 {
        prev = ids[pos - 1usize] as u32;
    }
    let mut a = missing_id;
    if r >= 2i32 {
        a = ids[pos - 2usize] as u32;
    }

    let bi_i32 = bi as i32;
    let tri_i32 = tri as i32;
    let out_base = pos * 4usize;

    // Table 0: 4 slices (v3.0: 3x bigram + 1x skip2; V3: 4x bigram)
    id0[out_base] = engram_hash2(prev, x, bi, 7639u32, 1_000_003u32, 2_000_000_011u32);
    id0[out_base + 1usize] =
        engram_hash2(prev, x, bi, 29717u32, 1_000_033u32, 2_000_000_033u32) + bi_i32;
    id0[out_base + 2usize] =
        engram_hash2(prev, x, bi, 53411u32, 1_000_037u32, 2_000_000_063u32) + 2i32 * bi_i32;
    let t0_j3_first = select(is_v3 != 0u32, prev, a);
    id0[out_base + 3usize] =
        engram_hash2(t0_j3_first, x, bi, 79193u32, 1_000_039u32, 2_000_000_087u32) + 3i32 * bi_i32;

    // Table 1: 4 slices (v3.0: 3x trigram + 1x skip2; V3: 1x bigram + 2x trigram + 1x skip2)
    let t1_j0 = select(
        is_v3 != 0u32,
        engram_hash2(prev, x, tri, 9157u32, 1_000_003u32, 2_000_000_089u32),
        engram_hash3(a, prev, x, tri, 9157u32, 1_000_003u32, 2_000_000_089u32),
    );
    id1[out_base] = t1_j0;
    id1[out_base + 1usize] =
        engram_hash3(a, prev, x, tri, 41611u32, 1_000_033u32, 2_000_000_099u32) + tri_i32;
    id1[out_base + 2usize] =
        engram_hash3(a, prev, x, tri, 67801u32, 1_000_037u32, 2_000_000_137u32) + 2i32 * tri_i32;
    id1[out_base + 3usize] =
        engram_hash2(a, x, tri, 95203u32, 1_000_081u32, 2_000_000_141u32) + 3i32 * tri_i32;
}

// ============================================================================
// 4. Burn Backend Extension Wiring (`Cube`, `Fusion`, `Autodiff`)
// ============================================================================

fn latin_xor_select_meta(
    left: &TensorSpec,
    _right: &TensorSpec,
    _term: &TensorSpec,
    _b1: &TensorSpec,
    _b2: &TensorSpec,
    _valid_f: &TensorSpec,
    _sem_lambda: &f32,
) -> (TensorSpec, TensorSpec, TensorSpec, TensorSpec, TensorSpec) {
    let h = left.shape[0];
    let m = left.shape[1];
    let n = left.shape[2];
    let idx_spec = TensorSpec::new(Shape::new([h, m, 4]), DType::I32);
    let cnt_spec = TensorSpec::new(Shape::new([h, n]), left.dtype);
    (
        idx_spec.clone(),
        idx_spec.clone(),
        idx_spec,
        cnt_spec.clone(),
        cnt_spec,
    )
}

fn latin_xor_hist_meta(
    _ti: &TensorSpec,
    _tj: &TensorSpec,
    valid_f: &TensorSpec,
    heads: &usize,
    side: &usize,
) -> (TensorSpec, TensorSpec) {
    let cnt_spec = TensorSpec::new(Shape::new([*heads, *side]), valid_f.dtype);
    (cnt_spec.clone(), cnt_spec)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn latin_xor_select_2d_meta(
    left: &TensorSpec,
    _right: &TensorSpec,
    _term: &TensorSpec,
    _b1: &TensorSpec,
    _b2: &TensorSpec,
    _b2d: &TensorSpec,
    _valid_f: &TensorSpec,
    _sem_lambda: &f32,
) -> (
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
) {
    let h = left.shape[0];
    let m = left.shape[1];
    let n = left.shape[2];
    let idx_spec = TensorSpec::new(Shape::new([h, m, 4]), DType::I32);
    let cnt_spec = TensorSpec::new(Shape::new([h, n]), left.dtype);
    let c2d_spec = TensorSpec::new(Shape::new([h, n, n]), left.dtype);
    (
        idx_spec.clone(),
        idx_spec.clone(),
        idx_spec,
        cnt_spec.clone(),
        cnt_spec,
        c2d_spec,
    )
}

fn engram_hash_meta(
    ids: &TensorSpec,
    _rel: &TensorSpec,
    _missing_id: &u32,
    _bi: &usize,
    _tri: &usize,
    _is_v3: &bool,
) -> (TensorSpec, TensorSpec) {
    let n = ids.shape[0];
    let spec = TensorSpec::new(Shape::new([n, 4]), DType::I32);
    (spec.clone(), spec)
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraLatinXorExt: Backend {
    #[fusion(meta = latin_xor_select_meta)]
    fn latin_xor_select_and_hist(
        left: FloatTensor<Self>,
        right: FloatTensor<Self>,
        term: FloatTensor<Self>,
        b1: FloatTensor<Self>,
        b2: FloatTensor<Self>,
        valid_f: FloatTensor<Self>,
        sem_lambda: f32,
    ) -> (
        IntTensor<Self>,
        IntTensor<Self>,
        IntTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );

    #[fusion(meta = latin_xor_select_2d_meta)]
    fn latin_xor_select_and_hist_2d(
        left: FloatTensor<Self>,
        right: FloatTensor<Self>,
        term: FloatTensor<Self>,
        b1: FloatTensor<Self>,
        b2: FloatTensor<Self>,
        b2d: FloatTensor<Self>,
        valid_f: FloatTensor<Self>,
        sem_lambda: f32,
    ) -> (
        IntTensor<Self>,
        IntTensor<Self>,
        IntTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );

    #[fusion(meta = latin_xor_hist_meta)]
    fn latin_xor_hist(
        ti: IntTensor<Self>,
        tj: IntTensor<Self>,
        valid_f: FloatTensor<Self>,
        heads: usize,
        side: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = engram_hash_meta)]
    fn engram_hash(
        ids: IntTensor<Self>,
        rel: IntTensor<Self>,
        missing_id: u32,
        bi: usize,
        tri: usize,
        is_v3: bool,
    ) -> (IntTensor<Self>, IntTensor<Self>);
}

impl<B: KoraLatinXorExt, C: CheckpointStrategy> KoraLatinXorExt for Autodiff<B, C> {
    fn latin_xor_select_and_hist(
        left: FloatTensor<Self>,
        right: FloatTensor<Self>,
        term: FloatTensor<Self>,
        b1: FloatTensor<Self>,
        b2: FloatTensor<Self>,
        valid_f: FloatTensor<Self>,
        sem_lambda: f32,
    ) -> (
        IntTensor<Self>,
        IntTensor<Self>,
        IntTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        let (ti, tj, tx, counts_i, counts_j) = B::latin_xor_select_and_hist(
            left.into_primitive(),
            right.into_primitive(),
            term.into_primitive(),
            b1.into_primitive(),
            b2.into_primitive(),
            valid_f.into_primitive(),
            sem_lambda,
        );
        (
            ti,
            tj,
            tx,
            <Self as AutodiffBackend>::from_inner(counts_i),
            <Self as AutodiffBackend>::from_inner(counts_j),
        )
    }

    fn latin_xor_select_and_hist_2d(
        left: FloatTensor<Self>,
        right: FloatTensor<Self>,
        term: FloatTensor<Self>,
        b1: FloatTensor<Self>,
        b2: FloatTensor<Self>,
        b2d: FloatTensor<Self>,
        valid_f: FloatTensor<Self>,
        sem_lambda: f32,
    ) -> (
        IntTensor<Self>,
        IntTensor<Self>,
        IntTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        let (ti, tj, tx, counts_i, counts_j, counts_2d) = B::latin_xor_select_and_hist_2d(
            left.into_primitive(),
            right.into_primitive(),
            term.into_primitive(),
            b1.into_primitive(),
            b2.into_primitive(),
            b2d.into_primitive(),
            valid_f.into_primitive(),
            sem_lambda,
        );
        (
            ti,
            tj,
            tx,
            <Self as AutodiffBackend>::from_inner(counts_i),
            <Self as AutodiffBackend>::from_inner(counts_j),
            <Self as AutodiffBackend>::from_inner(counts_2d),
        )
    }

    fn latin_xor_hist(
        ti: IntTensor<Self>,
        tj: IntTensor<Self>,
        valid_f: FloatTensor<Self>,
        heads: usize,
        side: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let (counts_i, counts_j) = B::latin_xor_hist(ti, tj, valid_f.into_primitive(), heads, side);
        (
            <Self as AutodiffBackend>::from_inner(counts_i),
            <Self as AutodiffBackend>::from_inner(counts_j),
        )
    }

    fn engram_hash(
        ids: IntTensor<Self>,
        rel: IntTensor<Self>,
        missing_id: u32,
        bi: usize,
        tri: usize,
        is_v3: bool,
    ) -> (IntTensor<Self>, IntTensor<Self>) {
        B::engram_hash(ids, rel, missing_id, bi, tri, is_v3)
    }
}

impl KoraLatinXorExt for CubeBackend {
    fn latin_xor_select_and_hist(
        left: CubeTensor,
        right: CubeTensor,
        term: CubeTensor,
        b1: CubeTensor,
        b2: CubeTensor,
        valid_f: CubeTensor,
        sem_lambda: f32,
    ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        let left = into_contiguous(left);
        let right = into_contiguous(right);
        let term = into_contiguous(term);
        let b1 = into_contiguous(b1);
        let b2 = into_contiguous(b2);
        let valid_f = into_contiguous(valid_f);

        let [h, m, n] = left.meta.shape.dims::<3>();
        debug_assert_eq!(right.meta.shape.dims::<3>(), [h, m, n]);
        debug_assert_eq!(term.meta.shape.dims::<3>(), [h, m, n]);
        debug_assert_eq!(b1.meta.shape.dims::<2>(), [h, n]);
        debug_assert_eq!(b2.meta.shape.dims::<2>(), [h, n]);
        let [vb, vt] = valid_f.meta.shape.dims::<2>();
        debug_assert_eq!(vb * vt, m);
        assert!(
            h > 0 && n >= 4,
            "latin_xor_select_cube requires H > 0 and side N >= 4, got H={h} N={n}"
        );
        assert_eq!(
            (
                left.dtype,
                right.dtype,
                term.dtype,
                b1.dtype,
                b2.dtype,
                valid_f.dtype
            ),
            (
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32
            )
        );

        let ti = alloc_i32(&left, Shape::new([h, m, 4]));
        let tj = alloc_i32(&left, Shape::new([h, m, 4]));
        let tx = alloc_i32(&left, Shape::new([h, m, 4]));
        let counts_i = alloc_f32(&left, Shape::new([h, n]));
        let counts_j = alloc_f32(&left, Shape::new([h, n]));
        let hm = h * m;

        // SAFETY: all inputs and outputs are contiguous F32/I32 with exact validated shapes,
        // `n >= 4` guarantees `count * count >= 16 >= 8`, and both kernels execute in order on
        // the same client stream.
        unsafe {
            latin_xor_select_kernel::launch_unchecked(
                &left.client,
                grid_1d(hm.div_ceil(THREADS as usize)),
                CubeDim::new_1d(THREADS),
                left.clone().into_tensor_arg(),
                right.clone().into_tensor_arg(),
                term.clone().into_tensor_arg(),
                b1.clone().into_tensor_arg(),
                b2.clone().into_tensor_arg(),
                ti.clone().into_tensor_arg(),
                tj.clone().into_tensor_arg(),
                tx.clone().into_tensor_arg(),
                hm,
                m,
                n,
                sem_lambda,
            );
            latin_xor_hist_kernel::launch_unchecked(
                &left.client,
                grid_1d(h * n),
                CubeDim::new_1d(THREADS),
                ti.clone().into_tensor_arg(),
                tj.clone().into_tensor_arg(),
                valid_f.clone().into_tensor_arg(),
                counts_i.clone().into_tensor_arg(),
                counts_j.clone().into_tensor_arg(),
                h,
                m,
                n,
            );
        }
        (ti, tj, tx, counts_i, counts_j)
    }

    fn latin_xor_hist(
        ti: CubeTensor,
        tj: CubeTensor,
        valid_f: CubeTensor,
        heads: usize,
        side: usize,
    ) -> (CubeTensor, CubeTensor) {
        let ti = into_contiguous(ti);
        let tj = into_contiguous(tj);
        let valid_f = into_contiguous(valid_f);

        let [h, m, k] = ti.meta.shape.dims::<3>();
        debug_assert_eq!(h, heads);
        debug_assert_eq!(k, 4);
        debug_assert_eq!(tj.meta.shape.dims::<3>(), [h, m, 4]);
        let [vb, vt] = valid_f.meta.shape.dims::<2>();
        debug_assert_eq!(vb * vt, m);
        assert!(
            h > 0 && side >= 4,
            "latin_xor_hist_cube requires H > 0 and side N >= 4, got H={h} N={side}"
        );
        assert_eq!(
            (ti.dtype, tj.dtype, valid_f.dtype),
            (DType::I32, DType::I32, DType::F32)
        );

        let counts_i = alloc_f32(&valid_f, Shape::new([h, side]));
        let counts_j = alloc_f32(&valid_f, Shape::new([h, side]));

        // SAFETY: inputs and outputs are contiguous I32/F32 with exact validated shapes.
        unsafe {
            latin_xor_hist_kernel::launch_unchecked(
                &valid_f.client,
                grid_1d(h * side),
                CubeDim::new_1d(THREADS),
                ti.clone().into_tensor_arg(),
                tj.clone().into_tensor_arg(),
                valid_f.clone().into_tensor_arg(),
                counts_i.clone().into_tensor_arg(),
                counts_j.clone().into_tensor_arg(),
                h,
                m,
                side,
            );
        }
        (counts_i, counts_j)
    }

    fn latin_xor_select_and_hist_2d(
        left: CubeTensor,
        right: CubeTensor,
        term: CubeTensor,
        b1: CubeTensor,
        b2: CubeTensor,
        b2d: CubeTensor,
        valid_f: CubeTensor,
        sem_lambda: f32,
    ) -> (
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
    ) {
        let left = into_contiguous(left);
        let right = into_contiguous(right);
        let term = into_contiguous(term);
        let b1 = into_contiguous(b1);
        let b2 = into_contiguous(b2);
        let b2d = into_contiguous(b2d);
        let valid_f = into_contiguous(valid_f);

        let [h, m, n] = left.meta.shape.dims::<3>();
        debug_assert_eq!(right.meta.shape.dims::<3>(), [h, m, n]);
        debug_assert_eq!(term.meta.shape.dims::<3>(), [h, m, n]);
        debug_assert_eq!(b1.meta.shape.dims::<2>(), [h, n]);
        debug_assert_eq!(b2.meta.shape.dims::<2>(), [h, n]);
        debug_assert_eq!(b2d.meta.shape.dims::<3>(), [h, n, n]);
        let [vb, vt] = valid_f.meta.shape.dims::<2>();
        debug_assert_eq!(vb * vt, m);
        assert!(
            h > 0 && n >= 4,
            "latin_xor_select_and_hist_2d_cube requires H > 0 and side N >= 4, got H={h} N={n}"
        );
        assert_eq!(
            (
                left.dtype,
                right.dtype,
                term.dtype,
                b1.dtype,
                b2.dtype,
                b2d.dtype,
                valid_f.dtype
            ),
            (
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32
            )
        );

        let ti = alloc_i32(&left, Shape::new([h, m, 4]));
        let tj = alloc_i32(&left, Shape::new([h, m, 4]));
        let tx = alloc_i32(&left, Shape::new([h, m, 4]));
        let counts_i = alloc_f32(&left, Shape::new([h, n]));
        let counts_j = alloc_f32(&left, Shape::new([h, n]));
        let cell_idx = alloc_i32(&left, Shape::new([h, m * 4]));
        let cell_w = alloc_f32(&left, Shape::new([h, m * 4]));
        let hm = h * m;

        // SAFETY: all inputs and outputs are contiguous F32/I32 with validated shapes,
        // `n >= 4` guarantees `count * count >= 16 >= 8`, and kernels run in stream order.
        unsafe {
            if hm > 0 {
                latin_xor_select_2d_kernel::launch_unchecked(
                    &left.client,
                    grid_1d(hm.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    left.clone().into_tensor_arg(),
                    right.clone().into_tensor_arg(),
                    term.clone().into_tensor_arg(),
                    b1.clone().into_tensor_arg(),
                    b2.clone().into_tensor_arg(),
                    b2d.clone().into_tensor_arg(),
                    ti.clone().into_tensor_arg(),
                    tj.clone().into_tensor_arg(),
                    tx.clone().into_tensor_arg(),
                    hm,
                    m,
                    n,
                    sem_lambda,
                );
                latin_xor_cell_prep_kernel::launch_unchecked(
                    &left.client,
                    grid_1d(hm.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    ti.clone().into_tensor_arg(),
                    tj.clone().into_tensor_arg(),
                    valid_f.clone().into_tensor_arg(),
                    cell_idx.clone().into_tensor_arg(),
                    cell_w.clone().into_tensor_arg(),
                    hm,
                    m,
                    n,
                );
            }
            latin_xor_hist_kernel::launch_unchecked(
                &left.client,
                grid_1d(h * n),
                CubeDim::new_1d(THREADS),
                ti.clone().into_tensor_arg(),
                tj.clone().into_tensor_arg(),
                valid_f.clone().into_tensor_arg(),
                counts_i.clone().into_tensor_arg(),
                counts_j.clone().into_tensor_arg(),
                h,
                m,
                n,
            );
        }

        let zeros_2d =
            CubeBackend::float_zeros(Shape::new([h, n * n]), &left.device, FloatDType::F32);
        let c2d_flat = if hm > 0 {
            CubeBackend::float_scatter(1, zeros_2d, cell_idx, cell_w, IndexingUpdateOp::Add)
        } else {
            zeros_2d
        };
        let counts_2d = CubeBackend::float_reshape(c2d_flat, Shape::new([h, n, n]));
        (ti, tj, tx, counts_i, counts_j, counts_2d)
    }

    fn engram_hash(
        ids: CubeTensor,
        rel: CubeTensor,
        missing_id: u32,
        bi: usize,
        tri: usize,
        is_v3: bool,
    ) -> (CubeTensor, CubeTensor) {
        let ids = into_contiguous(ids);
        let rel = into_contiguous(rel);
        let [n] = ids.meta.shape.dims::<1>();
        debug_assert_eq!(rel.meta.shape.dims::<1>(), [n]);
        assert!(
            bi > 0 && tri > 0 && bi <= i32::MAX as usize / 4 && tri <= i32::MAX as usize / 4,
            "engram_hash_cube: invalid table sizes bi={bi} tri={tri}"
        );
        assert_eq!(
            (ids.dtype, rel.dtype),
            (DType::I32, DType::I32),
            "engram_hash_cube requires I32 ids and rel"
        );

        let id0 = alloc_i32(&ids, Shape::new([n, 4]));
        let id1 = alloc_i32(&ids, Shape::new([n, 4]));
        if n > 0 {
            // SAFETY: ids, rel, id0, id1 are contiguous I32 with validated shapes and
            // `rel[pos] <= pos` ensures `pos - 1` / `pos - 2` are strictly in bounds.
            unsafe {
                engram_hash_kernel::launch_unchecked(
                    &ids.client,
                    grid_1d(n.div_ceil(THREADS as usize)),
                    CubeDim::new_1d(THREADS),
                    ids.clone().into_tensor_arg(),
                    rel.clone().into_tensor_arg(),
                    id0.clone().into_tensor_arg(),
                    id1.clone().into_tensor_arg(),
                    n,
                    missing_id,
                    bi as u32,
                    tri as u32,
                    u32::from(is_v3),
                );
            }
        }
        (id0, id1)
    }
}

// ----------------------------------------------------------------------------
// Differentiable Fused Weighted SemBank Gather Extension (`Backward<B, 2>`)
// ----------------------------------------------------------------------------

fn sem_weighted_gather_fwd_meta(
    values: &TensorSpec,
    idx: &TensorSpec,
    _prob: &TensorSpec,
) -> TensorSpec {
    TensorSpec::new(
        Shape::new([values.shape[0], idx.shape[1], values.shape[2]]),
        values.dtype,
    )
}

fn sem_weighted_gather_bwd_prob_meta(
    _d_read: &TensorSpec,
    values: &TensorSpec,
    idx: &TensorSpec,
) -> TensorSpec {
    TensorSpec::new(idx.shape.clone(), values.dtype)
}

fn sem_weighted_gather_bwd_values_meta(
    d_read: &TensorSpec,
    _idx: &TensorSpec,
    _prob: &TensorSpec,
    n2: &usize,
) -> TensorSpec {
    TensorSpec::new(
        Shape::new([d_read.shape[0], *n2, d_read.shape[2]]),
        d_read.dtype,
    )
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraSemGatherExt: Backend {
    #[fusion(meta = sem_weighted_gather_fwd_meta)]
    fn sem_weighted_gather_fwd(
        values: FloatTensor<Self>,
        idx: IntTensor<Self>,
        prob: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraSemGatherRawExt: Backend {
    #[fusion(meta = sem_weighted_gather_fwd_meta)]
    fn sem_weighted_gather_raw_fwd(
        values: FloatTensor<Self>,
        idx: IntTensor<Self>,
        prob: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta = sem_weighted_gather_bwd_prob_meta)]
    fn sem_weighted_gather_bwd_prob(
        d_read: FloatTensor<Self>,
        values: FloatTensor<Self>,
        idx: IntTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta = sem_weighted_gather_bwd_values_meta)]
    fn sem_weighted_gather_bwd_values(
        d_read: FloatTensor<Self>,
        idx: IntTensor<Self>,
        prob: FloatTensor<Self>,
        n2: usize,
    ) -> FloatTensor<Self>;
}

#[derive(Debug)]
struct SemWeightedGatherGrad;

impl<B: KoraSemGatherRawExt> Backward<B, 2> for SemWeightedGatherGrad {
    type State = (NodeId, NodeId, IntTensor<B>, usize);

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let d_read = grads.consume::<B>(&ops.node);
        let (values_id, prob_id, idx, n2) = ops.state;
        let values = checkpointer.retrieve_node_output::<FloatTensor<B>>(values_id);
        let prob = checkpointer.retrieve_node_output::<FloatTensor<B>>(prob_id);
        let [p_values, p_prob] = ops.parents;
        if let Some(node) = p_values {
            let dv = B::sem_weighted_gather_bwd_values(d_read.clone(), idx.clone(), prob, n2);
            grads.register::<B>(node.id, dv);
        }
        if let Some(node) = p_prob {
            let dp = B::sem_weighted_gather_bwd_prob(d_read, values, idx);
            grads.register::<B>(node.id, dp);
        }
    }
}

impl<B: KoraSemGatherRawExt, C: CheckpointStrategy> KoraSemGatherExt for Autodiff<B, C> {
    fn sem_weighted_gather_fwd(
        values: FloatTensor<Self>,
        idx: IntTensor<Self>,
        prob: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let n2 = values.primitive().shape()[1];
        let prep = <SemWeightedGatherGrad as Backward<B, 2>>::prepare::<C>(
            SemWeightedGatherGrad,
            [values.node(), prob.node()],
        )
        .compute_bound()
        .stateful();
        match prep {
            OpsKind::Tracked(mut op) => {
                let values_id = op.checkpoint(&values);
                let prob_id = op.checkpoint(&prob);
                let read = B::sem_weighted_gather_raw_fwd(
                    values.into_primitive(),
                    idx.clone(),
                    prob.into_primitive(),
                );
                op.finish((values_id, prob_id, idx, n2), read)
            }
            OpsKind::UnTracked(op) => op.finish(B::sem_weighted_gather_raw_fwd(
                values.into_primitive(),
                idx,
                prob.into_primitive(),
            )),
        }
    }
}

impl KoraSemGatherExt for CubeBackend {
    fn sem_weighted_gather_fwd(
        values: CubeTensor,
        idx: CubeTensor,
        prob: CubeTensor,
    ) -> CubeTensor {
        <Self as KoraSemGatherRawExt>::sem_weighted_gather_raw_fwd(values, idx, prob)
    }
}

impl KoraSemGatherRawExt for CubeBackend {
    fn sem_weighted_gather_raw_fwd(
        values: CubeTensor,
        idx: CubeTensor,
        prob: CubeTensor,
    ) -> CubeTensor {
        let values = into_contiguous(values);
        let idx = into_contiguous(idx);
        let prob = into_contiguous(prob);

        let [h, n2, v_dim] = values.meta.shape.dims::<3>();
        let [ih, m, ik] = idx.meta.shape.dims::<3>();
        let [ph, pm, pk] = prob.meta.shape.dims::<3>();
        assert_eq!(
            (ih, ik, ph, pm, pk),
            (h, 4, h, m, 4),
            "sem_weighted_gather_cube shape mismatch: values=[{h},{n2},{v_dim}] idx=[{ih},{m},{ik}] prob=[{ph},{pm},{pk}]"
        );
        assert!(
            h > 0 && n2 > 0,
            "sem_weighted_gather_cube requires H > 0 and N2 > 0, got H={h} N2={n2}"
        );
        assert_eq!(
            (values.dtype, idx.dtype, prob.dtype),
            (DType::F32, DType::I32, DType::F32),
            "sem_weighted_gather_cube requires F32 values/prob and I32 idx"
        );

        let read = alloc_f32(&values, Shape::new([h, m, v_dim]));
        let hm = h * m;
        if hm > 0 && v_dim > 0 {
            let threads = if v_dim <= 64 { 64 } else { 128 };
            // SAFETY: all tensors are contiguous F32/I32 with validated shapes.
            unsafe {
                sem_weighted_gather_fwd_kernel::launch_unchecked(
                    &values.client,
                    grid_1d(hm),
                    CubeDim::new_1d(threads),
                    values.clone().into_tensor_arg(),
                    idx.clone().into_tensor_arg(),
                    prob.clone().into_tensor_arg(),
                    read.clone().into_tensor_arg(),
                    hm,
                    m,
                    n2,
                    v_dim,
                );
            }
        }
        read
    }

    fn sem_weighted_gather_bwd_prob(
        d_read: CubeTensor,
        values: CubeTensor,
        idx: CubeTensor,
    ) -> CubeTensor {
        let d_read = into_contiguous(d_read);
        let values = into_contiguous(values);
        let idx = into_contiguous(idx);

        let [h, n2, v_dim] = values.meta.shape.dims::<3>();
        let [dh, m, dv] = d_read.meta.shape.dims::<3>();
        let [ih, im, ik] = idx.meta.shape.dims::<3>();
        assert_eq!(
            (dh, dv, ih, im, ik),
            (h, v_dim, h, m, 4),
            "sem_weighted_gather_bwd_prob shape mismatch"
        );
        assert_eq!(
            (d_read.dtype, values.dtype, idx.dtype),
            (DType::F32, DType::F32, DType::I32)
        );

        let hm = h * m;
        if hm == 0 || v_dim == 0 {
            return CubeBackend::float_zeros(
                Shape::new([h, m, 4]),
                &values.device,
                FloatDType::F32,
            );
        }
        let d_prob = alloc_f32(&values, Shape::new([h, m, 4]));
        // SAFETY: all tensors are contiguous F32/I32 with validated shapes, 1 KiB LDS.
        unsafe {
            sem_weighted_gather_bwd_prob_kernel::launch_unchecked(
                &values.client,
                grid_1d(hm),
                CubeDim::new_1d(GATHER_BWD_PROB_THREADS),
                d_read.clone().into_tensor_arg(),
                values.clone().into_tensor_arg(),
                idx.clone().into_tensor_arg(),
                d_prob.clone().into_tensor_arg(),
                hm,
                m,
                n2,
                v_dim,
            );
        }
        d_prob
    }

    fn sem_weighted_gather_bwd_values(
        d_read: CubeTensor,
        idx: CubeTensor,
        prob: CubeTensor,
        n2: usize,
    ) -> CubeTensor {
        let d_read = into_contiguous(d_read);
        let idx = into_contiguous(idx);
        let prob = into_contiguous(prob);

        let [h, m, v_dim] = d_read.meta.shape.dims::<3>();
        let [ih, im, ik] = idx.meta.shape.dims::<3>();
        let [ph, pm, pk] = prob.meta.shape.dims::<3>();
        assert_eq!(
            (ih, im, ik, ph, pm, pk),
            (h, m, 4, h, m, 4),
            "sem_weighted_gather_bwd_values shape mismatch"
        );
        assert_eq!(
            (d_read.dtype, idx.dtype, prob.dtype),
            (DType::F32, DType::I32, DType::F32)
        );

        let zeros =
            CubeBackend::float_zeros(Shape::new([h, n2, v_dim]), &d_read.device, FloatDType::F32);
        let hm = h * m;
        if hm == 0 || v_dim == 0 {
            return zeros;
        }
        let scaled_dr = alloc_f32(&d_read, Shape::new([h, m * 4, v_dim]));
        let threads = if v_dim <= 64 { 64 } else { 128 };
        // SAFETY: d_read, prob, scaled_dr are contiguous F32 with validated shapes.
        unsafe {
            sem_weighted_gather_scale_dr_kernel::launch_unchecked(
                &d_read.client,
                grid_1d(hm),
                CubeDim::new_1d(threads),
                d_read.clone().into_tensor_arg(),
                prob.clone().into_tensor_arg(),
                scaled_dr.clone().into_tensor_arg(),
                hm,
                v_dim,
            );
        }
        let idx_exp = CubeBackend::int_expand(
            CubeBackend::int_reshape(idx, Shape::new([h, m * 4, 1])),
            Shape::new([h, m * 4, v_dim]),
        );
        CubeBackend::float_scatter(1, zeros, idx_exp, scaled_dr, IndexingUpdateOp::Add)
    }
}

// ============================================================================
// 5. Public API
// ============================================================================

/// Selected top-4 LatinXOR key indices and per-head load histograms.
#[derive(Clone, Debug)]
pub struct LatinXorSelected {
    pub ti: BT<3, Int>,  // [H, M, 4]
    pub tj: BT<3, Int>,  // [H, M, 4]
    pub tx: BT<3, Int>,  // [H, M, 4]
    pub counts_i: BT<2>, // [H, N] F32
    pub counts_j: BT<2>, // [H, N] F32
}

/// Execute fused non-differentiable LatinXOR candidate selection and zero-atomic load
/// histogramming on CubeCL GPU backends.
///
/// Shapes:
/// - `left`, `right`, `term`: `[H, M, N]` F32 (`term` already centered along dim 2; `N >= 4`)
/// - `b1`, `b2`: `[H, N]` F32
/// - `valid_f`: `[B, T]` F32 with `B * T == M`
pub fn latin_xor_select_cube(
    left: BT<3>,
    right: BT<3>,
    term: BT<3>,
    b1: BT<2>,
    b2: BT<2>,
    valid_f: BT<2>,
    sem_lambda: f32,
) -> LatinXorSelected {
    let (ti, tj, tx, counts_i, counts_j) = <Dispatch as KoraLatinXorExt>::latin_xor_select_and_hist(
        left.into_dispatch(),
        right.into_dispatch(),
        term.into_dispatch(),
        b1.into_dispatch(),
        b2.into_dispatch(),
        valid_f.into_dispatch(),
        sem_lambda,
    );
    LatinXorSelected {
        ti: BT::from_dispatch(ti),
        tj: BT::from_dispatch(tj),
        tx: BT::from_dispatch(tx),
        counts_i: BT::from_dispatch(counts_i),
        counts_j: BT::from_dispatch(counts_j),
    }
}

/// Compute deterministic zero-atomic `[H, N]` load histograms `counts_i` and `counts_j` from
/// `[H, M, 4]` `i32` indices and `[B, T]` F32 validity mask (`B * T == M`).
pub fn latin_xor_hist_cube(
    ti: BT<3, Int>,
    tj: BT<3, Int>,
    valid_f: BT<2>,
    heads: usize,
    side: usize,
) -> (BT<2>, BT<2>) {
    let (counts_i, counts_j) = <Dispatch as KoraLatinXorExt>::latin_xor_hist(
        ti.into_dispatch(),
        tj.into_dispatch(),
        valid_f.into_dispatch(),
        heads,
        side,
    );
    (BT::from_dispatch(counts_i), BT::from_dispatch(counts_j))
}

/// Execute fused LatinXOR candidate selection and histogramming with optional Paper 02 2D
/// joint-address balance bias `b2d: Option<[H, N, N]>`.
///
/// When `b2d` is `None`, delegates directly to [`latin_xor_select_cube`] and returns `None` for
/// the 2D count tensor (bit-identical to v3.0). When `b2d` is `Some`, adds `b2d[h, iv, jv]` to
/// the 64-pair shortlist score only (loss-free) and also returns `Some(c2d [H, N, N])`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn latin_xor_select_and_hist_2d_cube(
    left: BT<3>,
    right: BT<3>,
    term: BT<3>,
    b1: BT<2>,
    b2: BT<2>,
    b2d: Option<BT<3>>,
    valid_f: BT<2>,
    sem_lambda: f32,
) -> (
    BT<3, Int>,
    BT<3, Int>,
    BT<3, Int>,
    BT<2>,
    BT<2>,
    Option<BT<3>>,
) {
    let Some(b2d_t) = b2d else {
        let sel = latin_xor_select_cube(left, right, term, b1, b2, valid_f, sem_lambda);
        return (sel.ti, sel.tj, sel.tx, sel.counts_i, sel.counts_j, None);
    };
    let (ti, tj, tx, counts_i, counts_j, counts_2d) =
        <Dispatch as KoraLatinXorExt>::latin_xor_select_and_hist_2d(
            left.into_dispatch(),
            right.into_dispatch(),
            term.into_dispatch(),
            b1.into_dispatch(),
            b2.into_dispatch(),
            b2d_t.into_dispatch(),
            valid_f.into_dispatch(),
            sem_lambda,
        );
    (
        BT::from_dispatch(ti),
        BT::from_dispatch(tj),
        BT::from_dispatch(tx),
        BT::from_dispatch(counts_i),
        BT::from_dispatch(counts_j),
        Some(BT::from_dispatch(counts_2d)),
    )
}

/// Differentiable fused 4-slot weighted SemBank value gather on CubeCL GPU backends.
///
/// Computes `read[h, m, v] = sum_{k=0..4} prob[h, m, k] * values[h, idx[h, m, k], v]` without
/// materializing or saving the `[H, M, 4, V]` intermediate tensor across forward -> backward.
///
/// Shapes:
/// - `values`: `[H, N2, V]` F32 (differentiable)
/// - `idx`: `[H, M, 4]` I32 in `0..N2` (non-differentiable)
/// - `prob`: `[H, M, 4]` F32 (differentiable)
/// - Returns: `[H, M, V]` F32
pub fn sem_weighted_gather_cube(values: BT<3>, idx: BT<3, Int>, prob: BT<3>) -> BT<3> {
    let read = <Dispatch as KoraSemGatherExt>::sem_weighted_gather_fwd(
        values.into_dispatch(),
        idx.into_dispatch(),
        prob.into_dispatch(),
    );
    BT::from_dispatch(read)
}

/// Compute exact `SkipHashEngram` table indices `(id0[N, 4], id1[N, 4])` on CubeCL GPU backends
/// using pure 32-bit Mersenne arithmetic (`MOD_PRIME = 2^31 - 1`).
pub fn engram_hash_cube(
    ids: BT<1, Int>,
    rel: BT<1, Int>,
    missing_id: u32,
    bi: usize,
    tri: usize,
    is_v3: bool,
) -> (BT<2, Int>, BT<2, Int>) {
    let (id0, id1) = <Dispatch as KoraLatinXorExt>::engram_hash(
        ids.into_dispatch(),
        rel.into_dispatch(),
        missing_id,
        bi,
        tri,
        is_v3,
    );
    (BT::from_dispatch(id0), BT::from_dispatch(id1))
}

// ============================================================================
// 6. Live GPU vs Flex-CPU & Exact Tie-Breaking Parity Verifier
// ============================================================================

struct RefOutput {
    ti: Vec<i32>,
    tj: Vec<i32>,
    tx: Vec<i32>,
    counts_i: Vec<f32>,
    counts_j: Vec<f32>,
}

fn ref_shortlist_flex(x: BT<3>, k: usize) -> (BT<3>, BT<3, Int>) {
    let [sh, m, width] = x.dims();
    if k >= width {
        let dev = x.device();
        let ids = BT::<1, Int>::arange(0..width as i64, &dev)
            .reshape([1, 1, width])
            .repeat_dim(0, sh)
            .repeat_dim(1, m);
        return (x, ids);
    }
    let ids = x.clone().argtopk(k, 2);
    (x.gather(2, ids.clone()), ids)
}

#[allow(clippy::too_many_arguments)]
fn ref_latin_xor_flex(
    left: &[f32],
    right: &[f32],
    term: &[f32],
    b1: &[f32],
    b2: &[f32],
    valid_f: &[f32],
    h: usize,
    b: usize,
    t: usize,
    n: usize,
    sem_lambda: f32,
) -> RefOutput {
    let dev = Device::flex();
    let m = b * t;
    let t_left = BT::<3>::from_data(TensorData::new(left.to_vec(), [h, m, n]), &dev);
    let t_right = BT::<3>::from_data(TensorData::new(right.to_vec(), [h, m, n]), &dev);
    let t_term = BT::<3>::from_data(TensorData::new(term.to_vec(), [h, m, n]), &dev);
    let t_b1 = BT::<2>::from_data(TensorData::new(b1.to_vec(), [h, n]), &dev);
    let t_b2 = BT::<2>::from_data(TensorData::new(b2.to_vec(), [h, n]), &dev);
    let t_valid = BT::<2>::from_data(TensorData::new(valid_f.to_vec(), [b, t]), &dev);

    let count = n.min(8);
    let (av, ai) = ref_shortlist_flex(t_left + t_b1.unsqueeze_dim::<3>(1), count);
    let (bv, bi) = ref_shortlist_flex(t_right + t_b2.unsqueeze_dim::<3>(1), count);

    let pair_scores =
        (av.unsqueeze_dim::<4>(3) + bv.unsqueeze_dim::<4>(2)).reshape([h, m, count * count]);
    let (score8, pair8) = ref_shortlist_flex(pair_scores, 8);
    let i_pos = pair8.clone().div_scalar(count as i64);
    let j_pos = pair8 - i_pos.clone().mul_scalar(count as i64);
    let i8 = ai.gather(2, i_pos);
    let j8 = bi.gather(2, j_pos);

    let xor8 = i8.clone().bitwise_xor(j8.clone());
    let rerank = score8 + t_term.gather(2, xor8.clone()) * sem_lambda;
    let order4 = rerank.argtopk(4, 2);
    let ti = i8.gather(2, order4.clone());
    let tj = j8.gather(2, order4.clone());
    let tx = xor8.gather(2, order4);

    let bin_off_vals: Vec<i32> = (0..h).map(|head| (head * n) as i32).collect();
    let head_bin_off = BT::<3, Int>::from_data(TensorData::new(bin_off_vals, [h, 1, 1]), &dev);
    let valid_rep = t_valid
        .reshape([1, m, 1])
        .repeat_dim(0, h)
        .repeat_dim(2, 4)
        .reshape([h * m * 4]);
    let valid_i = valid_rep.int();
    let bin_i = (ti.clone() + head_bin_off.clone()).reshape([h * m * 4]);
    let bin_j = (tj.clone() + head_bin_off).reshape([h * m * 4]);
    let histogram = |bins: BT<1, Int>| {
        BT::<1, Int>::zeros([h * n], &dev)
            .scatter(0, bins, valid_i.clone(), IndexingUpdateOp::Add)
            .reshape([h, n])
            .float()
    };
    let counts_i = histogram(bin_i);
    let counts_j = histogram(bin_j);

    RefOutput {
        ti: ti.into_data().try_into_vec_as::<i32>().unwrap(),
        tj: tj.into_data().try_into_vec_as::<i32>().unwrap(),
        tx: tx.into_data().try_into_vec_as::<i32>().unwrap(),
        counts_i: counts_i.into_data().try_into_vec_as::<f32>().unwrap(),
        counts_j: counts_j.into_data().try_into_vec_as::<f32>().unwrap(),
    }
}

#[allow(clippy::too_many_arguments)]
fn ref_latin_xor_scalar(
    left: &[f32],
    right: &[f32],
    term: &[f32],
    b1: &[f32],
    b2: &[f32],
    valid_f: &[f32],
    h: usize,
    m: usize,
    n: usize,
    sem_lambda: f32,
) -> RefOutput {
    let count = n.min(8);
    let mut ti = vec![0i32; h * m * 4];
    let mut tj = vec![0i32; h * m * 4];
    let mut tx = vec![0i32; h * m * 4];
    let mut counts_i = vec![0.0f32; h * n];
    let mut counts_j = vec![0.0f32; h * n];

    let cmp_desc_stable =
        |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1));

    for head in 0..h {
        let bias_base = head * n;
        for (tok, &vf) in valid_f.iter().enumerate().take(m) {
            let row = head * m + tok;
            let row_base = row * n;

            let mut l_items: Vec<(f32, usize)> = (0..n)
                .map(|k| (left[row_base + k] + b1[bias_base + k], k))
                .collect();
            let mut r_items: Vec<(f32, usize)> = (0..n)
                .map(|k| (right[row_base + k] + b2[bias_base + k], k))
                .collect();
            if n > 8 {
                l_items.sort_by(cmp_desc_stable);
                r_items.sort_by(cmp_desc_stable);
            }
            l_items.truncate(count);
            r_items.truncate(count);

            let mut pairs: Vec<(f32, usize)> = Vec::with_capacity(count * count);
            for (p, &(ls, _)) in l_items.iter().enumerate().take(count) {
                for (q, &(rs, _)) in r_items.iter().enumerate().take(count) {
                    pairs.push((ls + rs, p * count + q));
                }
            }
            pairs.sort_by(cmp_desc_stable);
            pairs.truncate(8);

            let mut rr_items: Vec<(f32, usize)> = Vec::with_capacity(8);
            let mut i8 = [0usize; 8];
            let mut j8 = [0usize; 8];
            let mut x8 = [0usize; 8];
            for (r, &(s, pid)) in pairs.iter().enumerate() {
                let ip = pid / count;
                let jp = pid % count;
                let iv = l_items[ip].1;
                let jv = r_items[jp].1;
                let xv = iv ^ jv;
                let t_val = if xv < n { term[row_base + xv] } else { 0.0f32 };
                i8[r] = iv;
                j8[r] = jv;
                x8[r] = xv;
                rr_items.push((s + t_val * sem_lambda, r));
            }
            rr_items.sort_by(cmp_desc_stable);
            rr_items.truncate(4);

            let out_base = row * 4;
            for (slot, &(_score, r)) in rr_items.iter().enumerate() {
                let iv = i8[r];
                let jv = j8[r];
                let xv = x8[r];
                ti[out_base + slot] = iv as i32;
                tj[out_base + slot] = jv as i32;
                tx[out_base + slot] = xv as i32;
                counts_i[bias_base + iv] += vf;
                counts_j[bias_base + jv] += vf;
            }
        }
    }

    RefOutput {
        ti,
        tj,
        tx,
        counts_i,
        counts_j,
    }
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

fn check_i32_exact(label: &str, got: &[i32], want: &[i32]) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{label}: len {} vs {}", got.len(), want.len()));
    }
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if g != w {
            return Err(format!("{label}[{idx}]: gpu={g} vs ref={w}"));
        }
    }
    Ok(())
}

fn check_f32_zero(label: &str, got: &[f32], want: &[f32]) -> Result<f32, String> {
    if got.len() != want.len() {
        return Err(format!("{label}: len {} vs {}", got.len(), want.len()));
    }
    let mut max_abs = 0.0f32;
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            return Err(format!("{label}[{idx}] non-finite: gpu={g} ref={w}"));
        }
        let diff = (g - w).abs();
        max_abs = max_abs.max(diff);
        if diff != 0.0 {
            return Err(format!(
                "{label}[{idx}]: gpu={g} vs ref={w} (diff={diff:e})"
            ));
        }
    }
    Ok(max_abs)
}

/// Live GPU vs Flex-CPU & deterministic tie-breaking parity verifier for `latin_xor_select_cube`
/// and `latin_xor_hist_cube`.
///
/// Tests `N=8` (mini natural-order edge case), `N=64` (Arena25M), `N=128` (Flagship510M),
/// `N=4` (minimum side + all-zero mask), and explicit tie-breaking across all 4 stages on both
/// autodiff and non-autodiff CubeCL devices. Requires exact bit-for-bit integer match on
/// `ti`/`tj`/`tx` and `max_abs == 0.0` on `counts_i`/`counts_j`.
pub fn verify_latin_xor_cube_parity(device: &Device) -> Result<String, String> {
    if !is_cube_device(device) {
        return Err(
            "verify_latin_xor_cube_parity requires a CubeCL GPU device (e.g. vulkan)".into(),
        );
    }
    let gpu_plain = device.clone().without_autodiff();
    let gpu_ad = gpu_plain.clone().autodiff();

    #[allow(clippy::too_many_arguments)]
    let run_case = |name: &str,
                    dev: &Device,
                    expect_autodiff: bool,
                    check_flex: bool,
                    left: Vec<f32>,
                    right: Vec<f32>,
                    term: Vec<f32>,
                    b1: Vec<f32>,
                    b2: Vec<f32>,
                    valid_f: Vec<f32>,
                    h: usize,
                    b: usize,
                    t: usize,
                    n: usize,
                    sem_lambda: f32|
     -> Result<String, String> {
        let m = b * t;
        let ref_scalar = ref_latin_xor_scalar(
            &left, &right, &term, &b1, &b2, &valid_f, h, m, n, sem_lambda,
        );
        let ref_flex = check_flex.then(|| {
            ref_latin_xor_flex(
                &left, &right, &term, &b1, &b2, &valid_f, h, b, t, n, sem_lambda,
            )
        });

        let g_left = BT::<3>::from_data(TensorData::new(left, [h, m, n]), dev);
        let g_right = BT::<3>::from_data(TensorData::new(right, [h, m, n]), dev);
        let g_term = BT::<3>::from_data(TensorData::new(term, [h, m, n]), dev);
        let g_b1 = BT::<2>::from_data(TensorData::new(b1, [h, n]), dev);
        let g_b2 = BT::<2>::from_data(TensorData::new(b2, [h, n]), dev);
        let g_valid = BT::<2>::from_data(TensorData::new(valid_f, [b, t]), dev);

        let sel = latin_xor_select_cube(
            g_left,
            g_right,
            g_term,
            g_b1,
            g_b2,
            g_valid.clone(),
            sem_lambda,
        );
        if expect_autodiff && (sel.counts_i.is_tracked() || sel.counts_j.is_tracked()) {
            return Err(format!("{name}: counts_i/counts_j must be untracked"));
        }

        let (hist_i, hist_j) = latin_xor_hist_cube(sel.ti.clone(), sel.tj.clone(), g_valid, h, n);

        let got_ti = sel.ti.into_data().try_into_vec_as::<i32>().unwrap();
        let got_tj = sel.tj.into_data().try_into_vec_as::<i32>().unwrap();
        let got_tx = sel.tx.into_data().try_into_vec_as::<i32>().unwrap();
        let got_ci = sel.counts_i.into_data().try_into_vec_as::<f32>().unwrap();
        let got_cj = sel.counts_j.into_data().try_into_vec_as::<f32>().unwrap();
        let got_hi = hist_i.into_data().try_into_vec_as::<f32>().unwrap();
        let got_hj = hist_j.into_data().try_into_vec_as::<f32>().unwrap();

        check_i32_exact(&format!("{name}.ti(scalar)"), &got_ti, &ref_scalar.ti)?;
        check_i32_exact(&format!("{name}.tj(scalar)"), &got_tj, &ref_scalar.tj)?;
        check_i32_exact(&format!("{name}.tx(scalar)"), &got_tx, &ref_scalar.tx)?;
        let di = check_f32_zero(
            &format!("{name}.counts_i(scalar)"),
            &got_ci,
            &ref_scalar.counts_i,
        )?;
        let dj = check_f32_zero(
            &format!("{name}.counts_j(scalar)"),
            &got_cj,
            &ref_scalar.counts_j,
        )?;
        check_f32_zero(&format!("{name}.hist_i"), &got_hi, &ref_scalar.counts_i)?;
        check_f32_zero(&format!("{name}.hist_j"), &got_hj, &ref_scalar.counts_j)?;

        if let Some(rf) = ref_flex {
            check_i32_exact(&format!("{name}.ti(flex)"), &got_ti, &rf.ti)?;
            check_i32_exact(&format!("{name}.tj(flex)"), &got_tj, &rf.tj)?;
            check_i32_exact(&format!("{name}.tx(flex)"), &got_tx, &rf.tx)?;
            check_f32_zero(&format!("{name}.counts_i(flex)"), &got_ci, &rf.counts_i)?;
            check_f32_zero(&format!("{name}.counts_j(flex)"), &got_cj, &rf.counts_j)?;
        }

        Ok(format!(
            "{name}(H={h},M={m},N={n}): exact_int=OK max_abs_counts=({di:.1e},{dj:.1e})"
        ))
    };

    let mut summary = Vec::new();

    // 1. Mini edge case (N=8 <= 8 natural shortlist + masked valid_f=0, Autodiff device).
    {
        let (h, b, t, n) = (2usize, 2usize, 16usize, 8usize);
        let m = b * t;
        let left = splitmix_f32(101, h * m * n, 2.5);
        let right = splitmix_f32(102, h * m * n, 1.732_050_8);
        let term = splitmix_f32(103, h * m * n, std::f32::consts::SQRT_2);
        let b1 = splitmix_f32(104, h * n, 0.35);
        let b2 = splitmix_f32(105, h * n, 0.27);
        let valid_f: Vec<f32> = (0..m)
            .map(|i| {
                if i == 0 || i == 1 || i == 7 || i == 16 || i == 17 || i == 31 {
                    0.0
                } else {
                    1.0
                }
            })
            .collect();
        summary.push(run_case(
            "mini_n8_ad",
            &gpu_ad,
            true,
            true,
            left,
            right,
            term,
            b1,
            b2,
            valid_f,
            h,
            b,
            t,
            n,
            0.35,
        )?);
    }

    // 2. Arena25M shape (N=64, Autodiff device, masked valid_f=0 tokens).
    {
        let (h, b, t, n) = (2usize, 2usize, 128usize, 64usize);
        let m = b * t;
        let left = splitmix_f32(201, h * m * n, 3.0);
        let right = splitmix_f32(202, h * m * n, 2.121_320_3);
        let term = splitmix_f32(203, h * m * n, 1.618_034);
        let b1 = splitmix_f32(204, h * n, 0.45);
        let b2 = splitmix_f32(205, h * n, 0.31);
        let valid_f: Vec<f32> = (0..m)
            .map(|i| if i % 11 == 0 || i % 37 == 0 { 0.0 } else { 1.0 })
            .collect();
        summary.push(run_case(
            "arena_n64_ad",
            &gpu_ad,
            true,
            true,
            left,
            right,
            term,
            b1,
            b2,
            valid_f,
            h,
            b,
            t,
            n,
            0.25,
        )?);
    }

    // 3. Flagship510M shape (N=128, plain non-autodiff device, masked valid_f=0 tokens).
    {
        let (h, b, t, n) = (2usize, 2usize, 128usize, 128usize);
        let m = b * t;
        let left = splitmix_f32(301, h * m * n, 3.2);
        let right = splitmix_f32(302, h * m * n, 2.236_068);
        let term = splitmix_f32(303, h * m * n, 1.732_050_8);
        let b1 = splitmix_f32(304, h * n, 0.40);
        let b2 = splitmix_f32(305, h * n, 0.29);
        let valid_f: Vec<f32> = (0..m)
            .map(|i| {
                if i < 4 || (60..72).contains(&i) || i == m - 1 {
                    0.0
                } else {
                    1.0
                }
            })
            .collect();
        summary.push(run_case(
            "flagship_n128",
            &gpu_plain,
            false,
            true,
            left,
            right,
            term,
            b1,
            b2,
            valid_f,
            h,
            b,
            t,
            n,
            0.40,
        )?);
    }

    // 4. Explicit tie-breaking across all 4 stages (`left`, `right`, `pairs`, `rerank`) +
    //    displacement ties + extreme negative values (`f32::MIN`) + masked tokens (`N=16`).
    {
        let (h, b, t, n) = (2usize, 2usize, 8usize, 16usize);
        let m = b * t;
        let mut left = vec![0.0f32; h * m * n];
        let mut right = vec![0.0f32; h * m * n];
        let mut term = vec![0.0f32; h * m * n];
        let b1 = vec![0.0f32; h * n];
        let b2 = vec![0.0f32; h * n];

        for head in 0..h {
            // Row 0: all equal -> smaller index must win at every stage.
            let base0 = (head * m) * n;
            for k in 0..n {
                left[base0 + k] = 1.0;
                right[base0 + k] = 2.0;
                term[base0 + k] = 0.0;
            }
            // Row 1: displacement ties across top-8 boundary (ties at 3.0 displaced by 5.0).
            let base1 = (head * m + 1) * n;
            for k in 0..n {
                left[base1 + k] = if k % 4 == 3 { 5.0 } else { 3.0 };
                right[base1 + k] = if k % 3 == 2 { 4.0 } else { 2.0 };
                term[base1 + k] = if k % 2 == 0 { 0.5 } else { -0.5 };
            }
            // Row 2: exact ties in pair_scores (av[p] + bv[q] constant on anti-diagonals).
            let base2 = (head * m + 2) * n;
            for k in 0..n {
                left[base2 + k] = (k as f32) * 0.5;
                right[base2 + k] = ((n - 1 - k) as f32) * 0.5;
                term[base2 + k] = 0.0;
            }
            // Row 3: exact ties in rerank (score8[r] + term[x] * sem_lambda all tied at 10.0).
            let base3 = (head * m + 3) * n;
            for k in 0..n {
                left[base3 + k] = if k < 8 { 5.0 - (k as f32) * 0.25 } else { -1.0 };
                right[base3 + k] = if k < 8 { 5.0 } else { -1.0 };
                term[base3 + k] = (k as f32) * 0.25;
            }
            // Row 4: extreme negative values down to `f32::MIN` testing empty-slot sentinels.
            let base4 = (head * m + 4) * n;
            for k in 0..n {
                left[base4 + k] = if k < 4 {
                    f32::MIN
                } else {
                    -1.0e35 + (k as f32) * 1.0e33
                };
                right[base4 + k] = -1.0e30;
                term[base4 + k] = 0.0;
            }
            // Remaining rows: dense quantized ties.
            for tok in 5..m {
                let base = (head * m + tok) * n;
                for k in 0..n {
                    left[base + k] = (((tok * 7 + k * 3 + head) % 5) as f32) * 0.5;
                    right[base + k] = (((tok * 5 + k * 11 + head) % 4) as f32) * 0.5;
                    term[base + k] = (((tok + k * 13) % 3) as f32 - 1.0) * 0.25;
                }
            }
        }
        let valid_f: Vec<f32> = (0..m).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
        summary.push(run_case(
            "ties_n16_ad",
            &gpu_ad,
            true,
            false,
            left,
            right,
            term,
            b1,
            b2,
            valid_f,
            h,
            b,
            t,
            n,
            1.0,
        )?);
    }

    // 5. Minimum side `N=4` + all-masked `valid_f = 0.0` (verifies `count=4`, `4*4=16 >= 8`).
    {
        let (h, b, t, n) = (2usize, 1usize, 8usize, 4usize);
        let m = b * t;
        let left = splitmix_f32(501, h * m * n, 2.0);
        let right = splitmix_f32(502, h * m * n, std::f32::consts::SQRT_2);
        let term = splitmix_f32(503, h * m * n, 1.0);
        let b1 = splitmix_f32(504, h * n, 0.25);
        let b2 = splitmix_f32(505, h * n, 0.25);
        let valid_f = vec![0.0f32; m];
        summary.push(run_case(
            "min_n4_zero_mask",
            &gpu_plain,
            false,
            true,
            left,
            right,
            term,
            b1,
            b2,
            valid_f,
            h,
            b,
            t,
            n,
            0.30,
        )?);
    }

    // 6. Paper 02 2D joint-address `b2d` parity (Arena N=64 autodiff + Flagship N=128 plain).
    for &(label, use_ad, h, b, t, n, seed) in &[
        (
            "b2d_arena_n64_ad",
            true,
            2usize,
            2usize,
            64usize,
            64usize,
            601u64,
        ),
        (
            "b2d_flagship_n128",
            false,
            2usize,
            2usize,
            64usize,
            128usize,
            701u64,
        ),
    ] {
        let dev = if use_ad { &gpu_ad } else { &gpu_plain };
        let m = b * t;
        let left = splitmix_f32(seed, h * m * n, 2.8);
        let right = splitmix_f32(seed + 1, h * m * n, 2.2);
        let term = splitmix_f32(seed + 2, h * m * n, 1.5);
        let b1 = splitmix_f32(seed + 3, h * n, 0.35);
        let b2 = splitmix_f32(seed + 4, h * n, 0.30);
        let b2d = splitmix_f32(seed + 5, h * n * n, 1.75);
        let valid_f: Vec<f32> = (0..m)
            .map(|i| if i % 9 == 0 || i == m - 1 { 0.0 } else { 1.0 })
            .collect();

        let (ref_ti, ref_tj, ref_tx, ref_ci, ref_cj, ref_c2d) = ref_latin_xor_2d_flex(
            &left, &right, &term, &b1, &b2, &b2d, &valid_f, h, b, t, n, 0.30,
        );

        let g_left = BT::<3>::from_data(TensorData::new(left, [h, m, n]), dev);
        let g_right = BT::<3>::from_data(TensorData::new(right, [h, m, n]), dev);
        let g_term = BT::<3>::from_data(TensorData::new(term, [h, m, n]), dev);
        let g_b1 = BT::<2>::from_data(TensorData::new(b1, [h, n]), dev);
        let g_b2 = BT::<2>::from_data(TensorData::new(b2, [h, n]), dev);
        let g_b2d = BT::<3>::from_data(TensorData::new(b2d, [h, n, n]), dev);
        let g_valid = BT::<2>::from_data(TensorData::new(valid_f, [b, t]), dev);

        let (ti, tj, tx, ci, cj, c2d_opt) = latin_xor_select_and_hist_2d_cube(
            g_left,
            g_right,
            g_term,
            g_b1,
            g_b2,
            Some(g_b2d),
            g_valid,
            0.30,
        );
        let c2d = c2d_opt.ok_or_else(|| format!("{label}: missing c2d output"))?;
        if use_ad && (ci.is_tracked() || cj.is_tracked() || c2d.is_tracked()) {
            return Err(format!("{label}: counts_i/counts_j/c2d must be untracked"));
        }

        let got_ti = ti.into_data().try_into_vec_as::<i32>().unwrap();
        let got_tj = tj.into_data().try_into_vec_as::<i32>().unwrap();
        let got_tx = tx.into_data().try_into_vec_as::<i32>().unwrap();
        let got_ci = ci.into_data().try_into_vec_as::<f32>().unwrap();
        let got_cj = cj.into_data().try_into_vec_as::<f32>().unwrap();
        let got_c2d = c2d.into_data().try_into_vec_as::<f32>().unwrap();

        check_i32_exact(&format!("{label}.ti"), &got_ti, &ref_ti)?;
        check_i32_exact(&format!("{label}.tj"), &got_tj, &ref_tj)?;
        check_i32_exact(&format!("{label}.tx"), &got_tx, &ref_tx)?;
        check_f32_zero(&format!("{label}.ci"), &got_ci, &ref_ci)?;
        check_f32_zero(&format!("{label}.cj"), &got_cj, &ref_cj)?;
        let d2 = check_f32_zero(&format!("{label}.c2d"), &got_c2d, &ref_c2d)?;
        summary.push(format!(
            "{label}(H={h},M={m},N={n}): exact_int=OK max_abs_c2d={d2:.1e}"
        ));
    }

    // 7. Fused `sem_weighted_gather_cube` fwd + bwd (`d_values`, `d_prob`) Vulkan vs Flex parity.
    for &(label, h, n2, v, m, seed, duplicate_slots) in &[
        (
            "gather_arena",
            2usize,
            4096usize,
            64usize,
            128usize,
            801u64,
            false,
        ),
        (
            "gather_flagship",
            4usize,
            16384usize,
            128usize,
            128usize,
            901u64,
            false,
        ),
        (
            "gather_dup_slots",
            2usize,
            64usize,
            96usize,
            32usize,
            1001u64,
            true,
        ),
    ] {
        let vals = splitmix_f32(seed, h * n2 * v, 0.5);
        let prob = splitmix_f32(seed + 1, h * m * 4, 1.0);
        let d_read = splitmix_f32(seed + 2, h * m * v, 0.75);
        let idx: Vec<i32> = (0..(h * m * 4))
            .map(|k| {
                if duplicate_slots {
                    ((k / 4) % 7) as i32
                } else {
                    (((k.wrapping_mul(2654435761) ^ (seed as usize)) >> 7) % n2) as i32
                }
            })
            .collect();

        let (max_fwd, max_dv, max_dp) =
            check_sem_weighted_gather_parity(&gpu_ad, &vals, &idx, &prob, &d_read, h, n2, v, m)?;
        summary.push(format!(
            "{label}(H={h},N2={n2},V={v},M={m}): fwd={max_fwd:.2e} dv={max_dv:.2e} dp={max_dp:.2e}"
        ));
    }

    // 8. Pure-u32 GPU `engram_hash_cube` exact parity (v3.0 + V3, Arena + Flagship).
    for &(label, is_v3, bi, tri, n, missing_id) in &[
        (
            "engram_v30_arena",
            false,
            8192usize,
            16384usize,
            256usize,
            16384u32,
        ),
        (
            "engram_v3_flagship",
            true,
            32768usize,
            65536usize,
            512usize,
            32768u32,
        ),
    ] {
        let mut ids = Vec::with_capacity(n);
        let mut rel = Vec::with_capacity(n);
        let mut cur_rel = 0i32;
        for pos in 0..n {
            if pos == 0 || pos % 37 == 0 || pos % 53 == 0 {
                cur_rel = 0;
            } else {
                cur_rel += 1;
            }
            rel.push(cur_rel);
            ids.push(((pos.wrapping_mul(1315423911) ^ (bi * 17)) % (missing_id as usize)) as i32);
        }
        let (ref_id0, ref_id1) = ref_engram_hash_i64(&ids, &rel, missing_id, bi, tri, is_v3);
        let g_ids = BT::<1, Int>::from_data(TensorData::new(ids, [n]), &gpu_ad);
        let g_rel = BT::<1, Int>::from_data(TensorData::new(rel, [n]), &gpu_ad);
        let (t0, t1) = engram_hash_cube(g_ids, g_rel, missing_id, bi, tri, is_v3);
        let got0 = t0.into_data().try_into_vec_as::<i32>().unwrap();
        let got1 = t1.into_data().try_into_vec_as::<i32>().unwrap();
        check_i32_exact(&format!("{label}.id0"), &got0, &ref_id0)?;
        check_i32_exact(&format!("{label}.id1"), &got1, &ref_id1)?;
        summary.push(format!("{label}(N={n}): exact_int=OK"));
    }

    Ok(summary.join(" | "))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn ref_latin_xor_2d_flex(
    left: &[f32],
    right: &[f32],
    term: &[f32],
    b1: &[f32],
    b2: &[f32],
    b2d: &[f32],
    valid_f: &[f32],
    h: usize,
    b: usize,
    t: usize,
    n: usize,
    sem_lambda: f32,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let dev = Device::flex();
    let m = b * t;
    let t_left = BT::<3>::from_data(TensorData::new(left.to_vec(), [h, m, n]), &dev);
    let t_right = BT::<3>::from_data(TensorData::new(right.to_vec(), [h, m, n]), &dev);
    let t_term = BT::<3>::from_data(TensorData::new(term.to_vec(), [h, m, n]), &dev);
    let t_b1 = BT::<2>::from_data(TensorData::new(b1.to_vec(), [h, n]), &dev);
    let t_b2 = BT::<2>::from_data(TensorData::new(b2.to_vec(), [h, n]), &dev);
    let t_b2d = BT::<3>::from_data(TensorData::new(b2d.to_vec(), [h, n, n]), &dev);
    let t_valid = BT::<2>::from_data(TensorData::new(valid_f.to_vec(), [b, t]), &dev);

    let count = n.min(8);
    let (av, ai) = ref_shortlist_flex(t_left + t_b1.unsqueeze_dim::<3>(1), count);
    let (bv, bi) = ref_shortlist_flex(t_right + t_b2.unsqueeze_dim::<3>(1), count);

    let pair_cells = (ai.clone().mul_scalar(n as i64).unsqueeze_dim::<4>(3)
        + bi.clone().unsqueeze_dim::<4>(2))
    .reshape([h, m * count * count]);
    let b2d_vals = t_b2d
        .reshape([h, n * n])
        .gather(1, pair_cells)
        .reshape([h, m, count * count]);
    let pair_scores =
        (av.unsqueeze_dim::<4>(3) + bv.unsqueeze_dim::<4>(2)).reshape([h, m, count * count])
            + b2d_vals;

    let (score8, pair8) = ref_shortlist_flex(pair_scores, 8);
    let i_pos = pair8.clone().div_scalar(count as i64);
    let j_pos = pair8 - i_pos.clone().mul_scalar(count as i64);
    let i8 = ai.gather(2, i_pos);
    let j8 = bi.gather(2, j_pos);

    let xor8 = i8.clone().bitwise_xor(j8.clone());
    let rerank = score8 + t_term.gather(2, xor8.clone()) * sem_lambda;
    let order4 = rerank.argtopk(4, 2);
    let ti = i8.gather(2, order4.clone());
    let tj = j8.gather(2, order4.clone());
    let tx = xor8.gather(2, order4);

    let bin_off_vals: Vec<i32> = (0..h).map(|head| (head * n) as i32).collect();
    let val_off_vals: Vec<i32> = (0..h).map(|head| (head * n * n) as i32).collect();
    let head_bin_off = BT::<3, Int>::from_data(TensorData::new(bin_off_vals, [h, 1, 1]), &dev);
    let head_val_off = BT::<3, Int>::from_data(TensorData::new(val_off_vals, [h, 1, 1]), &dev);
    let valid_rep = t_valid
        .reshape([1, m, 1])
        .repeat_dim(0, h)
        .repeat_dim(2, 4)
        .reshape([h * m * 4]);
    let bin_i = (ti.clone() + head_bin_off.clone()).reshape([h * m * 4]);
    let bin_j = (tj.clone() + head_bin_off).reshape([h * m * 4]);
    let bin_2d = (ti.clone().mul_scalar(n as i64) + tj.clone() + head_val_off).reshape([h * m * 4]);
    let counts_i = BT::<1>::zeros([h * n], &dev)
        .scatter(0, bin_i, valid_rep.clone(), IndexingUpdateOp::Add)
        .reshape([h, n]);
    let counts_j = BT::<1>::zeros([h * n], &dev)
        .scatter(0, bin_j, valid_rep.clone(), IndexingUpdateOp::Add)
        .reshape([h, n]);
    let counts_2d = BT::<1>::zeros([h * n * n], &dev)
        .scatter(0, bin_2d, valid_rep, IndexingUpdateOp::Add)
        .reshape([h, n, n]);

    (
        ti.into_data().try_into_vec_as::<i32>().unwrap(),
        tj.into_data().try_into_vec_as::<i32>().unwrap(),
        tx.into_data().try_into_vec_as::<i32>().unwrap(),
        counts_i.into_data().try_into_vec_as::<f32>().unwrap(),
        counts_j.into_data().try_into_vec_as::<f32>().unwrap(),
        counts_2d.into_data().try_into_vec_as::<f32>().unwrap(),
    )
}

#[allow(clippy::too_many_arguments)]
fn check_sem_weighted_gather_parity(
    gpu_ad: &Device,
    vals: &[f32],
    idx: &[i32],
    prob: &[f32],
    d_read: &[f32],
    h: usize,
    n2: usize,
    v: usize,
    m: usize,
) -> Result<(f32, f32, f32), String> {
    let cpu_ad = Device::flex().autodiff();
    let c_vals =
        BT::<3>::from_data(TensorData::new(vals.to_vec(), [h, n2, v]), &cpu_ad).require_grad();
    let c_idx = BT::<3, Int>::from_data(TensorData::new(idx.to_vec(), [h, m, 4]), &cpu_ad);
    let c_prob =
        BT::<3>::from_data(TensorData::new(prob.to_vec(), [h, m, 4]), &cpu_ad).require_grad();
    let c_dr = BT::<3>::from_data(TensorData::new(d_read.to_vec(), [h, m, v]), &cpu_ad);

    let idx_exp = c_idx.reshape([h, m * 4, 1]).expand([h, m * 4, v]);
    let c_gathered = c_vals.clone().gather(1, idx_exp).reshape([h, m, 4, v]);
    let c_read = (c_gathered * c_prob.clone().unsqueeze_dim::<4>(3))
        .sum_dim(2)
        .squeeze_dim::<3>(2);
    let c_grads = (c_read.clone() * c_dr).sum().backward();
    let ref_fwd = c_read.into_data().try_into_vec_as::<f32>().unwrap();
    let ref_dv = c_vals
        .grad(&c_grads)
        .unwrap()
        .into_data()
        .try_into_vec_as::<f32>()
        .unwrap();
    let ref_dp = c_prob
        .grad(&c_grads)
        .unwrap()
        .into_data()
        .try_into_vec_as::<f32>()
        .unwrap();

    let g_vals =
        BT::<3>::from_data(TensorData::new(vals.to_vec(), [h, n2, v]), gpu_ad).require_grad();
    let g_idx = BT::<3, Int>::from_data(TensorData::new(idx.to_vec(), [h, m, 4]), gpu_ad);
    let g_prob =
        BT::<3>::from_data(TensorData::new(prob.to_vec(), [h, m, 4]), gpu_ad).require_grad();
    let g_dr = BT::<3>::from_data(TensorData::new(d_read.to_vec(), [h, m, v]), gpu_ad);

    let g_read = sem_weighted_gather_cube(g_vals.clone(), g_idx, g_prob.clone());
    let g_grads = (g_read.clone() * g_dr).sum().backward();
    let got_fwd = g_read.into_data().try_into_vec_as::<f32>().unwrap();
    let got_dv = g_vals
        .grad(&g_grads)
        .unwrap()
        .into_data()
        .try_into_vec_as::<f32>()
        .unwrap();
    let got_dp = g_prob
        .grad(&g_grads)
        .unwrap()
        .into_data()
        .try_into_vec_as::<f32>()
        .unwrap();

    let max_diff = |tag: &str, got: &[f32], want: &[f32], tol: f32| -> Result<f32, String> {
        let mut mx = 0.0f32;
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if !g.is_finite() || !w.is_finite() {
                return Err(format!("{tag}[{i}] non-finite: gpu={g} ref={w}"));
            }
            mx = mx.max((g - w).abs());
        }
        if mx > tol {
            return Err(format!("{tag}: max_abs={mx:e} > tol={tol:e}"));
        }
        Ok(mx)
    };

    let mf = max_diff("sem_gather.fwd", &got_fwd, &ref_fwd, 1e-5)?;
    let mdv = max_diff("sem_gather.d_values", &got_dv, &ref_dv, 2e-5)?;
    let mdp = max_diff("sem_gather.d_prob", &got_dp, &ref_dp, 2e-5)?;
    Ok((mf, mdv, mdp))
}

fn ref_engram_hash_i64(
    ids: &[i32],
    rel: &[i32],
    missing_id: u32,
    bi: usize,
    tri: usize,
    is_v3: bool,
) -> (Vec<i32>, Vec<i32>) {
    const HASHES: [[(i64, i64, i64); 4]; 2] = [
        [
            (7639, 1_000_003, 2_000_000_011),
            (29717, 1_000_033, 2_000_000_033),
            (53411, 1_000_037, 2_000_000_063),
            (79193, 1_000_039, 2_000_000_087),
        ],
        [
            (9157, 1_000_003, 2_000_000_089),
            (41611, 1_000_033, 2_000_000_099),
            (67801, 1_000_037, 2_000_000_137),
            (95203, 1_000_081, 2_000_000_141),
        ],
    ];
    const MOD_PRIME: i64 = 2_147_483_647;
    let hash_ng = |tokens: &[i64], modulus: i64, salt: i64, mult: i64, mix: i64| -> i32 {
        let mut h = tokens[0] ^ salt;
        for (idx, &tok) in tokens[1..].iter().enumerate() {
            let j = (idx + 1) as i64;
            h = (h * mult + tok + 9176 * j).rem_euclid(MOD_PRIME);
        }
        h = ((h ^ (h >> 16)) * mix).rem_euclid(MOD_PRIME);
        ((h ^ (h >> 13)).rem_euclid(modulus)) as i32
    };
    let n = ids.len();
    let mut id0 = Vec::with_capacity(n * 4);
    let mut id1 = Vec::with_capacity(n * 4);
    for pos in 0..n {
        let r = rel[pos];
        let x = (ids[pos] as u32) as i64;
        let prev = if r >= 1 {
            (ids[pos - 1] as u32) as i64
        } else {
            missing_id as i64
        };
        let a = if r >= 2 {
            (ids[pos - 2] as u32) as i64
        } else {
            missing_id as i64
        };
        for (j, &(salt, mult, mix)) in HASHES[0].iter().enumerate() {
            let h = if is_v3 || j != 3 {
                hash_ng(&[prev, x], bi as i64, salt, mult, mix)
            } else {
                hash_ng(&[a, x], bi as i64, salt, mult, mix)
            };
            id0.push(h + (j as i32) * (bi as i32));
        }
        for (j, &(salt, mult, mix)) in HASHES[1].iter().enumerate() {
            let h = if is_v3 && j == 0 {
                hash_ng(&[prev, x], tri as i64, salt, mult, mix)
            } else if j == 3 {
                hash_ng(&[a, x], tri as i64, salt, mult, mix)
            } else {
                hash_ng(&[a, prev, x], tri as i64, salt, mult, mix)
            };
            id1.push(h + (j as i32) * (tri as i32));
        }
    }
    (id0, id1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu_mod_mersenne_u32(x: u32) -> u32 {
        let r = (x & MERSENNE_P) + (x >> 31);
        if r >= MERSENNE_P { r - MERSENNE_P } else { r }
    }

    fn cpu_mul_mod_p(a: u32, b: u32) -> u32 {
        let a0 = a & 0xFFFF;
        let a1 = a >> 16;
        let b0 = b & 0xFFFF;
        let b1 = b >> 16;
        let p0 = a0 * b0;
        let p1 = a0 * b1 + a1 * b0;
        let p2 = a1 * b1;
        let t0 = cpu_mod_mersenne_u32(p0);
        let t1 = cpu_mod_mersenne_u32((p1 >> 15) + ((p1 & 0x7FFF) << 16));
        let t2 = cpu_mod_mersenne_u32(p2 << 1);
        cpu_mod_mersenne_u32(cpu_mod_mersenne_u32(t0 + t1) + t2)
    }

    fn cpu_engram_hash_u32(tokens: &[u32], modulus: u32, salt: u32, mult: u32, mix: u32) -> i32 {
        let mut h = cpu_mod_mersenne_u32(tokens[0] ^ salt);
        for (idx, &tok) in tokens[1..].iter().enumerate() {
            let off = 9176u32 * ((idx + 1) as u32);
            let rhs = cpu_mod_mersenne_u32(cpu_mod_mersenne_u32(tok) + off);
            h = cpu_mod_mersenne_u32(cpu_mul_mod_p(h, mult) + rhs);
        }
        let hx = cpu_mod_mersenne_u32(h ^ (h >> 16));
        let hm = cpu_mul_mod_p(hx, mix);
        ((hm ^ (hm >> 13)) % modulus) as i32
    }

    #[test]
    fn pure_u32_mersenne_engram_hash_matches_i64_exactly() {
        let edge_vals = [
            0u32,
            1,
            2,
            7639,
            16384,
            32768,
            65535,
            65536,
            0x7FFF_FFFE,
            0x7FFF_FFFF ^ 7639,
            0x7FFF_FFFF ^ 95203,
        ];
        for &a in &edge_vals {
            for &b in &edge_vals {
                let got = cpu_mul_mod_p(cpu_mod_mersenne_u32(a), cpu_mod_mersenne_u32(b));
                let want = ((a as u64 * b as u64) % (MERSENNE_P as u64)) as u32;
                assert_eq!(got, want, "mul_mod_p mismatch for a={a} b={b}");
            }
        }

        let mut ids = vec![0i32; 128];
        let mut rel = vec![0i32; 128];
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for i in 0..ids.len() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ids[i] = ((state >> 33) as u32 & 0x0003_FFFF) as i32;
            rel[i] = if i % 19 == 0 { 0 } else { rel[i - 1] + 1 };
        }
        ids[0] = 0;
        ids[1] = 32767;
        ids[2] = 0x7FFF_FFFF ^ 7639;

        for is_v3 in [false, true] {
            let (ref0, ref1) = ref_engram_hash_i64(&ids, &rel, 32768, 8192, 16384, is_v3);
            let hashes: [[(u32, u32, u32); 4]; 2] = [
                [
                    (7639, 1_000_003, 2_000_000_011),
                    (29717, 1_000_033, 2_000_000_033),
                    (53411, 1_000_037, 2_000_000_063),
                    (79193, 1_000_039, 2_000_000_087),
                ],
                [
                    (9157, 1_000_003, 2_000_000_089),
                    (41611, 1_000_033, 2_000_000_099),
                    (67801, 1_000_037, 2_000_000_137),
                    (95203, 1_000_081, 2_000_000_141),
                ],
            ];
            for pos in 0..ids.len() {
                let r = rel[pos];
                let x = ids[pos] as u32;
                let prev = if r >= 1 { ids[pos - 1] as u32 } else { 32768 };
                let a = if r >= 2 { ids[pos - 2] as u32 } else { 32768 };
                for (j, &(salt, mult, mix)) in hashes[0].iter().enumerate() {
                    let h = if is_v3 || j != 3 {
                        cpu_engram_hash_u32(&[prev, x], 8192, salt, mult, mix)
                    } else {
                        cpu_engram_hash_u32(&[a, x], 8192, salt, mult, mix)
                    };
                    assert_eq!(h + (j as i32) * 8192, ref0[pos * 4 + j]);
                }
                for (j, &(salt, mult, mix)) in hashes[1].iter().enumerate() {
                    let h = if is_v3 && j == 0 {
                        cpu_engram_hash_u32(&[prev, x], 16384, salt, mult, mix)
                    } else if j == 3 {
                        cpu_engram_hash_u32(&[a, x], 16384, salt, mult, mix)
                    } else {
                        cpu_engram_hash_u32(&[a, prev, x], 16384, salt, mult, mix)
                    };
                    assert_eq!(h + (j as i32) * 16384, ref1[pos * 4 + j]);
                }
            }
        }
    }
}
