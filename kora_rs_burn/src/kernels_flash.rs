//! Fused Document-Causal GQA FlashAttention (Forward + Exact Analytic Backward)
//! for Kora v3.0 on CubeCL 0.11.4 + Burn 0.22.1.
//!
//! Designed for AMD Radeon RX 7900 XTX (gfx1100, Vulkan SPIR-V, Wave32/Wave64, 32 KiB max LDS
//! per workgroup) while remaining portable across CubeCL GPU backends and falling back
//! cleanly to the exact Burn GQA oracle on Flex CPU or non-64 head dimensions.
//!
//! Two GPU execution paths are dispatched automatically from `AmpPrecision` and device
//! capabilities:
//! 1. **Exact FP32 Tiled Path** (`AmpPrecision::F32` or fallback without CMMA):
//!    - Subgroup-accelerated 32-lane reductions on both Wave32 (`plane_sum`) and Wave64
//!      (5-step XOR butterfly within each 32-lane half, zero LDS barriers).
//!    - Forward (`BQ=32, BK=32, HD=64`, `CubeDim::new_2d(32, 8)`): 16.1 KiB LDS.
//!    - Backward `dQ` (`BQ=32, BK=32, HD=64`, `CubeDim::new_2d(32, 8)`): 16.1 KiB LDS.
//!    - Backward `dK+dV` (`BK_OWN=16, BQ_TILE=32, HD=64`, `CubeDim::new_2d(32, 8)`): 16.4 KiB LDS.
//! 2. **F16 Cooperative-Matrix (WMMA 16x16x16 -> FP32) Path** (`AmpPrecision::F16 | Bf16`
//!    when `VK_KHR_cooperative_matrix` 16x16x16 F16/F16/F32 + Wave32/Wave64 are advertised):
//!    - Full 64-lane utilization in Wave64 (8 elements/lane) with transparent Wave32 fallback
//!      (16 elements/lane) when `PLANE_DIM == 32`.
//!    - Register-resident CMMA FP32 accumulators (`dq_acc0..3` in `bwd_dq`; `dk_acc0..3` and
//!      `dv_acc0..3` in `bwd_dkdv`) held live across the entire tile loop and stored once via
//!      coalesced 128-byte epilogue writes.
//!    - Precomputed per-head `|dO|` max from backward prep eliminates second-pass HBM reads of
//!      `dO` and keeps `dO` and `dS` scaled in the optimal F16 dynamic range with zero atomics.
//!    - Workgroup-uniform interior causal fast path skips per-element `doc_id` loads and causal
//!      branches on strictly lower-triangular single-document tiles (~90-95% of 1K-4K doc tiles).
//!    - Subgroup-scoped `sync_plane()` barriers for per-wave LDS scratch cut workgroup
//!      `sync_cube()` barriers to only 2 per tile across forward, `bwd_dq`, and `bwd_dkdv`.
//!    - Forward (`BQ=64, BK=32, HD=64`, `CubeDim::new_2d(plane_x, 4)`): 20.0 KiB LDS.
//!    - Backward `dQ` (`BQ=64, BK=32, HD=64`, `CubeDim::new_2d(plane_x, 4)`): 20.0 KiB LDS.
//!    - Backward `dK+dV` (`BK_OWN=32, BQ_TILE=32, HD=64`, `CubeDim::new_2d(plane_x, 2)`):
//!      16.0 KiB LDS (exact 16,384 B for 4 WGs/CU, 8 WGs/WGP on RDNA3).
//!
//! Both paths:
//! - Support both standard `[B, H, T, 64]` and native `BSHD` `[B, T, H, 64]` contiguous layouts
//!   (`flash_gqa_cube` and `flash_gqa_bshd_cube`) with unit-stride coalesced 256-byte head-dim
//!   access and zero transposes.
//! - Materialize ZERO `[B, H, T, T]` score, probability, or bias tensors (saving only
//!   `out` and `lse [B, H, T]` across the autodiff boundary).
//! - Use ZERO floating-point or integer atomics (fully deterministic reductions and gradients).
//! - Exploit monotonic `doc_id` with workgroup-uniform document-causal block skipping
//!   (and early loop exit in `dK+dV`) for automatic speedups on packed multi-BOS documents.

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
use burn::cubecl::features::{MmaConfig, Plane, TypeUsage};
use burn::cubecl::ir::FloatKind;
use burn::cubecl::prelude::*;
use burn::tensor::activation::softmax;
use burn::tensor::{DType, Device, FloatDType, Int, Shape, Tensor as BT, f16};

use crate::config::AmpPrecision;

const HD: usize = 64;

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
fn supports_fast_prep_64(client: &Client) -> bool {
    let hw = &client.properties().hardware;
    hw.max_cube_dim.0 >= 64
        && hw.max_units_per_cube >= 256
        && hw.plane_size_min >= 32
        && (hw.plane_size_max == 32 || hw.plane_size_max == 64)
        && client.features().plane.contains(Plane::Ops)
}

#[inline]
fn cmma_plane_dim(client: &Client) -> u32 {
    client.properties().hardware.plane_size_max
}

#[inline]
fn supports_cmma_f16_f32(client: &Client) -> bool {
    let hw = &client.properties().hardware;
    let valid_plane = (hw.plane_size_min == 32 || hw.plane_size_min == 64)
        && (hw.plane_size_max == 32 || hw.plane_size_max == 64)
        && client.features().plane.contains(Plane::Ops);
    if !valid_plane
        || hw.max_shared_memory_size < 24_576
        || hw.max_cube_dim.0 < hw.plane_size_max
        || hw.max_units_per_cube < hw.plane_size_max * 4
    {
        return false;
    }
    let feats = client.features();
    let f16_ty = ElemType::Float(FloatKind::F16);
    let f32_ty = ElemType::Float(FloatKind::F32);
    let has_f16 = feats.types.elem.get(&f16_ty).is_some_and(|u| {
        u.contains(TypeUsage::Buffer)
            && u.contains(TypeUsage::Conversion)
            && u.contains(TypeUsage::Arithmetic)
    });
    has_f16
        && feats.matmul.cmma.contains(&MmaConfig {
            a_type: f16_ty,
            b_type: f16_ty,
            cd_type: f32_ty,
            m: 16,
            n: 16,
            k: 16,
        })
}

#[inline]
fn supports_flash_cube(device: &Device) -> bool {
    let dev = device.clone().without_autodiff();
    match dev.as_dispatch() {
        DispatchDevice::Cube(cube_dev) => {
            let client = cube_dev.client();
            let hw = &client.properties().hardware;
            hw.max_bindings >= 8
                && hw.max_shared_memory_size >= 18_432
                && hw.max_units_per_cube >= 256
                && hw.max_cube_dim.0 >= 32
                && hw.max_cube_dim.1 >= 8
                && hw.max_cube_count.0 >= 65_535
        }
        _ => false,
    }
}

// ============================================================================
// Device Helpers: Plane Sync, Wave32/64 Reduction & CMMA 16x16x16 Micro-Tiles
// ============================================================================

/// Lift a compile-time `usize` literal to a CubeCL runtime `usize` value so `if comptime![...]`
/// branches returning runtime stride expressions and constant strides share one IR type.
#[cube]
fn rt_usize(v: usize) -> usize {
    v
}

/// Synchronize lanes within one wave for wave-private LDS scratch (`s_s`, `s_p`, `s_ds`).
/// Emits a zero-cross-wave-stall subgroup barrier when `Plane::Sync` is supported, or falls
/// back cleanly to a workgroup barrier otherwise. Must be called uniformly by all lanes.
#[cube]
fn sync_wave(#[comptime] use_plane_sync: bool) {
    if comptime![use_plane_sync] {
        sync_plane();
    } else {
        sync_cube();
    }
}

/// Sum a scalar `f32` across the 32 lanes (`tx = 0..32`) of row `ty`.
/// Uses `plane_sum` on Wave32, a zero-LDS 5-step XOR butterfly within each 32-lane half on
/// Wave64, or a portable LDS tree reduction when plane ops are unavailable.
/// Must be called uniformly by all lanes.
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
            // Wave64 packs two 32-lane rows (`ty` even/odd) into one 64-lane plane;
            // XOR masks 16..1 stay strictly inside each 32-lane half with zero LDS/barriers.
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

/// Accumulate `A[16, 64] @ B^T[64, 32]` into `(acc0, acc1)` (`16x16` left/right halves)
/// using eight interleaved 16x16x16 F16->F32 CMMA operations to avoid accumulator RAW stalls.
/// `s_b` holds row-major `B[32, 64]` at `b_base` with stride 64 (`ColMajor` B-loads transpose).
#[allow(clippy::too_many_arguments)]
#[cube]
fn cmma_abt_16x32_hd64_acc(
    af0: &cmma::Matrix<f16>,
    af1: &cmma::Matrix<f16>,
    af2: &cmma::Matrix<f16>,
    af3: &cmma::Matrix<f16>,
    s_b: &[f16],
    b_base: usize,
    b_len: usize,
    acc0: &cmma::Matrix<f32>,
    acc1: &cmma::Matrix<f32>,
) {
    // k = 0..16
    let b00 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::ColMajor,
        s_b.slice(b_base, b_len),
        64u32,
    );
    cmma::execute(af0, &b00, acc0, acc0);
    let b10 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::ColMajor,
        s_b.slice(b_base + 1024usize, b_len),
        64u32,
    );
    cmma::execute(af0, &b10, acc1, acc1);

    // k = 16..32
    let b01 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::ColMajor,
        s_b.slice(b_base + 16usize, b_len),
        64u32,
    );
    cmma::execute(af1, &b01, acc0, acc0);
    let b11 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::ColMajor,
        s_b.slice(b_base + 1040usize, b_len),
        64u32,
    );
    cmma::execute(af1, &b11, acc1, acc1);

    // k = 32..48
    let b02 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::ColMajor,
        s_b.slice(b_base + 32usize, b_len),
        64u32,
    );
    cmma::execute(af2, &b02, acc0, acc0);
    let b12 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::ColMajor,
        s_b.slice(b_base + 1056usize, b_len),
        64u32,
    );
    cmma::execute(af2, &b12, acc1, acc1);

    // k = 48..64
    let b03 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::ColMajor,
        s_b.slice(b_base + 48usize, b_len),
        64u32,
    );
    cmma::execute(af3, &b03, acc0, acc0);
    let b13 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::ColMajor,
        s_b.slice(b_base + 1072usize, b_len),
        64u32,
    );
    cmma::execute(af3, &b13, acc1, acc1);
}

/// Store a pair of `16x16` FP32 CMMA accumulators side-by-side into a `[16, 32]` row-major
/// LDS tile at `wave_s_off` with stride 32.
#[cube]
fn cmma_store_16x32(
    acc0: &cmma::Matrix<f32>,
    acc1: &cmma::Matrix<f32>,
    s_out: &mut [f32],
    wave_s_off: usize,
    out_len: usize,
) {
    cmma::store(
        s_out.slice_mut(wave_s_off, out_len),
        acc0,
        32u32,
        cmma::MatrixLayout::RowMajor,
    );
    cmma::store(
        s_out.slice_mut(wave_s_off + 16usize, out_len),
        acc1,
        32u32,
        cmma::MatrixLayout::RowMajor,
    );
}

/// Accumulate a `[16, 32]` FP32 slice `A[16, 32] @ B[32, 32]` (columns `col_base..col_base+32`
/// of row-major `B[32, 64]`) into `(acc0, acc1)` using four interleaved 16x16x16 CMMA ops.
#[allow(clippy::too_many_arguments)]
#[cube]
fn cmma_ab_16x32_cols32_acc(
    af0: &cmma::Matrix<f16>,
    af1: &cmma::Matrix<f16>,
    s_b: &[f16],
    b_base: usize,
    col_base: usize,
    b_len: usize,
    acc0: &cmma::Matrix<f32>,
    acc1: &cmma::Matrix<f32>,
) {
    // k = 0..16 across both 16-column halves
    let b00 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_b.slice(b_base + col_base, b_len),
        64u32,
    );
    cmma::execute(af0, &b00, acc0, acc0);
    let b01 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_b.slice(b_base + col_base + 16usize, b_len),
        64u32,
    );
    cmma::execute(af0, &b01, acc1, acc1);

    // k = 16..32 across both 16-column halves
    let b10 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_b.slice(b_base + 1024usize + col_base, b_len),
        64u32,
    );
    cmma::execute(af1, &b10, acc0, acc0);
    let b11 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_b.slice(b_base + 1024usize + col_base + 16usize, b_len),
        64u32,
    );
    cmma::execute(af1, &b11, acc1, acc1);
}

/// Accumulate `A[16, 32] @ B[32, 64]` directly into four persistent register-resident 16x16
/// FP32 CMMA accumulators (`acc0..acc3`, columns `0..16, 16..32, 32..48, 48..64`).
/// Interleaves across all four accumulators for zero RAW stalls, zero LDS stores, and zero
/// barriers.
#[allow(clippy::too_many_arguments)]
#[cube]
fn cmma_ab_16x64_k32_acc(
    af0: &cmma::Matrix<f16>,
    af1: &cmma::Matrix<f16>,
    s_b: &[f16],
    b_base: usize,
    b_len: usize,
    acc0: &cmma::Matrix<f32>,
    acc1: &cmma::Matrix<f32>,
    acc2: &cmma::Matrix<f32>,
    acc3: &cmma::Matrix<f32>,
) {
    // k = 0..16 across all 4 column blocks
    let b00 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_b.slice(b_base, b_len),
        64u32,
    );
    cmma::execute(af0, &b00, acc0, acc0);

    let b01 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_b.slice(b_base + 16usize, b_len),
        64u32,
    );
    cmma::execute(af0, &b01, acc1, acc1);

    let b02 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_b.slice(b_base + 32usize, b_len),
        64u32,
    );
    cmma::execute(af0, &b02, acc2, acc2);

    let b03 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_b.slice(b_base + 48usize, b_len),
        64u32,
    );
    cmma::execute(af0, &b03, acc3, acc3);

    // k = 16..32 across all 4 column blocks
    let b10 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_b.slice(b_base + 1024usize, b_len),
        64u32,
    );
    cmma::execute(af1, &b10, acc0, acc0);

    let b11 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_b.slice(b_base + 1040usize, b_len),
        64u32,
    );
    cmma::execute(af1, &b11, acc1, acc1);

    let b12 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_b.slice(b_base + 1056usize, b_len),
        64u32,
    );
    cmma::execute(af1, &b12, acc2, acc2);

    let b13 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::B,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_b.slice(b_base + 1072usize, b_len),
        64u32,
    );
    cmma::execute(af1, &b13, acc3, acc3);
}

/// Epilogue helper: store one `[16, 32]` pair of CMMA FP32 accumulators through wave-private
/// `s_s` and write scaled results to `dst[row_base..row_base+16, col_base..col_base+32]`
/// using fully coalesced 128-byte (32-float) global stores.
#[allow(clippy::too_many_arguments)]
#[cube]
fn epilogue_store_16x32_scaled(
    acc0: &cmma::Matrix<f32>,
    acc1: &cmma::Matrix<f32>,
    s_s: &mut [f32],
    wave_s_off: usize,
    s_len: usize,
    dst: &mut Tensor<f32>,
    head_base: usize,
    tok_stride: usize,
    row_base: usize,
    col_base: usize,
    t: usize,
    scale: f32,
    tx: usize,
    #[comptime] is_wave64: bool,
    #[comptime] use_plane_sync: bool,
) {
    if comptime![is_wave64] {
        cmma_store_16x32(acc0, acc1, s_s, wave_s_off, s_len);
        sync_wave(use_plane_sync);
        let r_half = tx / 32usize;
        let c_loc = tx % 32usize;
        #[unroll]
        for step in 0usize..8usize {
            let r = step * 2usize + r_half;
            let pos = row_base + r;
            if pos < t {
                let g_off = head_base + pos * tok_stride + col_base + c_loc;
                dst[g_off] = s_s[wave_s_off + r * 32usize + c_loc] * scale;
            }
        }
    } else {
        let active_lane = tx < 32usize;
        if active_lane {
            cmma_store_16x32(acc0, acc1, s_s, wave_s_off, s_len);
        }
        sync_wave(use_plane_sync);
        if active_lane {
            #[unroll]
            for r in 0usize..16usize {
                let pos = row_base + r;
                if pos < t {
                    let g_off = head_base + pos * tok_stride + col_base + tx;
                    dst[g_off] = s_s[wave_s_off + r * 32usize + tx] * scale;
                }
            }
        }
    }
}

// ============================================================================
// Shared Backward Prep Kernels: `(lse, delta)` + Per-Head `|dO|` Max (Zero Atomics)
// ============================================================================

/// Stage 1 of backward prep: packs `(lse, delta = sum_c dO * O)` into `[B, H, T, 2]` and
/// records the blockwise `max(|dO|)` across 16 consecutive tokens of head `(b, h)` into
/// `blk_do_amax[b * h * num_t_blks]`.
///
/// Fast plane path (`CubeDim::new_2d(64, 4)`):
/// - Wave64 (`PLANE_DIM >= 64`): single `plane_sum` per row, 0 row barriers, 1 final `sync_cube`
///   per 16 rows (32 B LDS).
/// - Wave32 (`PLANE_DIM == 32`): single `plane_sum` per 32-lane half, 1 single `sync_cube`
///   combining all 16 rows + block `|dO|` max (96 B LDS).
#[allow(clippy::manual_div_ceil, clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn flash_gqa_bwd_prep_kernel(
    out: &Tensor<f32>,
    do_: &Tensor<f32>,
    lse: &Tensor<f32>,
    lse_delta: &mut Tensor<f32>,
    blk_do_amax: &mut Tensor<f32>,
    b: usize,
    h: usize,
    t: usize,
    #[comptime] fast_plane_64: bool,
    #[comptime] bshd: bool,
) {
    let num_t_blks = (t + 15usize) / 16usize;
    let total_jobs = b * h * num_t_blks;
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= total_jobs {
        terminate!();
    }

    let t_blk = job % num_t_blks;
    let bh = job / num_t_blks;
    let t_lo = t_blk * 16usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let head_base = if comptime![bshd] {
        let b_idx = bh / h;
        let h_idx = bh % h;
        (b_idx * t * h + h_idx) * 64usize
    } else {
        bh * t * 64usize
    };
    let tok_stride = if comptime![bshd] {
        h * 64usize
    } else {
        rt_usize(64usize)
    };

    if comptime![fast_plane_64] {
        let mut s_half = Shared::<[f32]>::new_slice(16usize);
        let mut s_wmax = Shared::<[f32]>::new_slice(8usize);
        let mut local_amax = f32::new(0.0_f32);

        if PLANE_DIM >= 64u32 {
            #[unroll]
            for step in 0usize..4usize {
                let pos = t_lo + step * 4usize + ty;
                let part = if pos < t {
                    let off = head_base + pos * tok_stride;
                    let dv = do_[off + tx];
                    let a = dv.abs();
                    if a > local_amax {
                        local_amax = a;
                    }
                    dv * out[off + tx]
                } else {
                    0.0f32
                };
                let delta = plane_sum(part);
                if pos < t && tx == 0usize {
                    let row = bh * t + pos;
                    let dst = row * 2usize;
                    lse_delta[dst] = lse[row];
                    lse_delta[dst + 1usize] = delta;
                }
            }
            let wmax = plane_max(local_amax);
            if tx == 0usize {
                s_wmax[ty] = wmax;
            }
            sync_cube();
            if ty == 0usize && tx == 0usize {
                let m01 = if s_wmax[0usize] > s_wmax[1usize] {
                    s_wmax[0usize]
                } else {
                    s_wmax[1usize]
                };
                let m23 = if s_wmax[2usize] > s_wmax[3usize] {
                    s_wmax[2usize]
                } else {
                    s_wmax[3usize]
                };
                blk_do_amax[job] = if m01 > m23 { m01 } else { m23 };
            }
        } else {
            let mut row_psum = Array::<f32>::new(4usize);
            #[unroll]
            for step in 0usize..4usize {
                let pos = t_lo + step * 4usize + ty;
                let part = if pos < t {
                    let off = head_base + pos * tok_stride;
                    let dv = do_[off + tx];
                    let a = dv.abs();
                    if a > local_amax {
                        local_amax = a;
                    }
                    dv * out[off + tx]
                } else {
                    0.0f32
                };
                let psum = plane_sum(part);
                row_psum[step] = psum;
                if tx == 32usize {
                    s_half[step * 4usize + ty] = psum;
                }
            }
            let wmax = plane_max(local_amax);
            if tx == 0usize {
                s_wmax[ty * 2usize] = wmax;
            }
            if tx == 32usize {
                s_wmax[ty * 2usize + 1usize] = wmax;
            }
            sync_cube();
            if tx == 0usize {
                #[unroll]
                for step in 0usize..4usize {
                    let pos = t_lo + step * 4usize + ty;
                    if pos < t {
                        let row = bh * t + pos;
                        let dst = row * 2usize;
                        lse_delta[dst] = lse[row];
                        lse_delta[dst + 1usize] = row_psum[step] + s_half[step * 4usize + ty];
                    }
                }
            }
            if ty == 0usize && tx == 0usize {
                let mut bmax = f32::new(0.0_f32);
                #[unroll]
                for i in 0usize..8usize {
                    let v = s_wmax[i];
                    if v > bmax {
                        bmax = v;
                    }
                }
                blk_do_amax[job] = bmax;
            }
        }
    } else {
        // Portable fallback without fast plane ops (`CubeDim::new_2d(32, 8)`).
        let mut s_red = Shared::<[f32]>::new_slice(256usize);
        let mut local_amax = f32::new(0.0_f32);
        #[unroll]
        for step in 0usize..2usize {
            let pos = t_lo + step * 8usize + ty;
            let part = if pos < t {
                let off = head_base + pos * tok_stride;
                let d0 = do_[off + tx];
                let d1 = do_[off + tx + 32usize];
                let a0 = d0.abs();
                let a1 = d1.abs();
                if a0 > local_amax {
                    local_amax = a0;
                }
                if a1 > local_amax {
                    local_amax = a1;
                }
                d0 * out[off + tx] + d1 * out[off + tx + 32usize]
            } else {
                0.0f32
            };
            let delta = reduce_wave32(part, s_red.as_mut_slice(), ty, tx, false);
            if pos < t && tx == 0usize {
                let row = bh * t + pos;
                let dst = row * 2usize;
                lse_delta[dst] = lse[row];
                lse_delta[dst + 1usize] = delta;
            }
        }
        let slot = ty * 32usize + tx;
        s_red[slot] = local_amax;
        sync_cube();
        if slot < 128usize {
            let other = s_red[slot + 128usize];
            if other > s_red[slot] {
                s_red[slot] = other;
            }
        }
        sync_cube();
        if slot < 64usize {
            let other = s_red[slot + 64usize];
            if other > s_red[slot] {
                s_red[slot] = other;
            }
        }
        sync_cube();
        if slot < 32usize {
            let other = s_red[slot + 32usize];
            if other > s_red[slot] {
                s_red[slot] = other;
            }
        }
        sync_cube();
        if slot < 16usize {
            let other = s_red[slot + 16usize];
            if other > s_red[slot] {
                s_red[slot] = other;
            }
        }
        sync_cube();
        if slot < 8usize {
            let other = s_red[slot + 8usize];
            if other > s_red[slot] {
                s_red[slot] = other;
            }
        }
        sync_cube();
        if slot < 4usize {
            let other = s_red[slot + 4usize];
            if other > s_red[slot] {
                s_red[slot] = other;
            }
        }
        sync_cube();
        if slot < 2usize {
            let other = s_red[slot + 2usize];
            if other > s_red[slot] {
                s_red[slot] = other;
            }
        }
        sync_cube();
        if slot == 0usize {
            let a = s_red[0usize];
            let b_val = s_red[1usize];
            blk_do_amax[job] = if a > b_val { a } else { b_val };
        }
    }
}

/// Stage 2 of backward prep (CMMA path when `num_t_blks > 1`): reduces `blk_do_amax[b*h, num_t_blks]`
/// into `head_do_amax[b*h]` with one wave per head and zero atomics.
#[cube(launch_unchecked)]
fn flash_gqa_bwd_prep_reduce_kernel(
    blk_do_amax: &Tensor<f32>,
    head_do_amax: &mut Tensor<f32>,
    total_heads: usize,
    num_t_blks: usize,
) {
    let bh = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bh >= total_heads {
        terminate!();
    }
    let tx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let base = bh * num_t_blks;

    let mut local_max = f32::new(0.0_f32);
    let mut idx = tx;
    while idx < num_t_blks {
        let v = blk_do_amax[base + idx];
        if v > local_max {
            local_max = v;
        }
        idx += stride;
    }

    let pmax = plane_max(local_max);
    let mut s_half = Shared::<[f32]>::new_slice(1usize);
    if PLANE_DIM >= CUBE_DIM_X {
        if tx == 0usize {
            head_do_amax[bh] = pmax;
        }
    } else {
        if tx == 32usize {
            s_half[0usize] = pmax;
        }
        sync_cube();
        if tx == 0usize {
            let hi = s_half[0usize];
            head_do_amax[bh] = if pmax > hi { pmax } else { hi };
        }
    }
}

// ============================================================================
// Family A: Pure FP32 Tiled FlashAttention (`BQ=32, BK=32`, `BK_OWN=16`)
// ============================================================================

/// Pure FP32 document-causal GQA FlashAttention forward (`HD = 64`).
/// Launch: `CubeDim::new_2d(32, 8)` (256 threads), `BQ = 32`, `BK = 32`.
/// Shared memory: `s_k[2048]` + `s_v[2048]` + `s_doc[32]` = 16,512 B (16.1 KiB) on plane ops.
#[allow(clippy::manual_div_ceil, clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn flash_gqa_fwd_fp32_kernel(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    out: &mut Tensor<f32>,
    lse: &mut Tensor<f32>,
    b: usize,
    h: usize,
    kv: usize,
    t: usize,
    groups: usize,
    #[comptime] use_plane_ops: bool,
    #[comptime] bshd: bool,
) {
    let num_q_blocks = (t + 31usize) / 32usize;
    let total_jobs = b * h * num_q_blocks;
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= total_jobs {
        terminate!();
    }

    let q_blk = job % num_q_blocks;
    let bh = job / num_q_blocks;
    let h_idx = bh % h;
    let b_idx = bh / h;
    let kv_idx = h_idx / groups;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let q_lo = q_blk * 32usize;
    let mut q_hi = q_lo + 31usize;
    if q_hi >= t {
        q_hi = t - 1usize;
    }

    let doc_base = b_idx * t;
    let q_doc_min = doc_id[doc_base + q_lo];
    let q_doc_max = doc_id[doc_base + q_hi];
    let q_single_doc = q_doc_min == q_doc_max;
    let q_head_base = if comptime![bshd] {
        (b_idx * t * h + h_idx) * 64usize
    } else {
        bh * t * 64usize
    };
    let kv_head_base = if comptime![bshd] {
        (b_idx * t * kv + kv_idx) * 64usize
    } else {
        (b_idx * kv + kv_idx) * t * 64usize
    };
    let q_tok_stride = if comptime![bshd] {
        h * 64usize
    } else {
        rt_usize(64usize)
    };
    let kv_tok_stride = if comptime![bshd] {
        kv * 64usize
    } else {
        rt_usize(64usize)
    };

    let mut q0 = Array::<f32>::new(4usize);
    let mut q1 = Array::<f32>::new(4usize);
    let mut o0 = Array::<f32>::new(4usize);
    let mut o1 = Array::<f32>::new(4usize);
    let mut m_val = Array::<f32>::new(4usize);
    let mut l_val = Array::<f32>::new(4usize);
    let mut q_pos = Array::<usize>::new(4usize);
    let mut q_doc = Array::<i32>::new(4usize);

    #[unroll]
    for r in 0usize..4usize {
        let pos = q_lo + r * 8usize + ty;
        let pos_c = if pos < t { pos } else { t - 1usize };
        let q_off = q_head_base + pos_c * q_tok_stride;
        q0[r] = q[q_off + tx] * 0.125f32;
        q1[r] = q[q_off + tx + 32usize] * 0.125f32;
        o0[r] = 0.0f32;
        o1[r] = 0.0f32;
        m_val[r] = -1.0e30f32;
        l_val[r] = 0.0f32;
        q_pos[r] = pos;
        q_doc[r] = doc_id[doc_base + pos_c];
    }

    let mut s_k = Shared::<[f32]>::new_slice(2048usize);
    let mut s_v = Shared::<[f32]>::new_slice(2048usize);
    let mut s_doc = Shared::<[i32]>::new_slice(32usize);
    let mut s_red = Shared::<[f32]>::new_slice(256usize);

    let mut k_lo = 0usize;
    while k_lo <= q_hi {
        let mut k_hi = k_lo + 31usize;
        if k_hi >= t {
            k_hi = t - 1usize;
        }
        let k_doc_min = doc_id[doc_base + k_lo];
        let k_doc_max = doc_id[doc_base + k_hi];
        if k_doc_max >= q_doc_min && k_doc_min <= q_doc_max {
            let is_interior = k_hi <= q_lo
                && q_lo + 31usize < t
                && q_single_doc
                && k_doc_min == q_doc_min
                && k_doc_max == q_doc_min;

            #[unroll]
            for step in 0usize..4usize {
                let kk = step * 8usize + ty;
                let k_pos = k_lo + kk;
                let k_c = if k_pos < t { k_pos } else { t - 1usize };
                let kv_off = kv_head_base + k_c * kv_tok_stride;
                let s_off = kk * 64usize;
                s_k[s_off + tx] = k[kv_off + tx];
                s_k[s_off + tx + 32usize] = k[kv_off + tx + 32usize];
                s_v[s_off + tx] = v[kv_off + tx];
                s_v[s_off + tx + 32usize] = v[kv_off + tx + 32usize];
            }
            if !is_interior && ty == 0usize {
                let k_pos = k_lo + tx;
                let k_c = if k_pos < t { k_pos } else { t - 1usize };
                s_doc[tx] = doc_id[doc_base + k_c];
            }
            sync_cube();

            let k_len = k_hi - k_lo + 1usize;
            if is_interior {
                let mut kk = 0usize;
                while kk < k_len {
                    let s_off = kk * 64usize;
                    let kv0 = s_k[s_off + tx];
                    let kv1 = s_k[s_off + tx + 32usize];
                    let vv0 = s_v[s_off + tx];
                    let vv1 = s_v[s_off + tx + 32usize];

                    #[unroll]
                    for r in 0usize..4usize {
                        let part = q0[r] * kv0 + q1[r] * kv1;
                        let score =
                            reduce_wave32(part, s_red.as_mut_slice(), ty, tx, use_plane_ops);
                        let old_l = l_val[r];
                        let old_m = m_val[r];
                        let new_m = if old_l == 0.0f32 || score > old_m {
                            score
                        } else {
                            old_m
                        };
                        let alpha = if old_l == 0.0f32 {
                            0.0f32
                        } else {
                            (old_m - new_m).exp()
                        };
                        let w = (score - new_m).exp();
                        l_val[r] = alpha * old_l + w;
                        o0[r] = alpha * o0[r] + w * vv0;
                        o1[r] = alpha * o1[r] + w * vv1;
                        m_val[r] = new_m;
                    }
                    kk += 1usize;
                }
            } else {
                let mut kk = 0usize;
                while kk < k_len {
                    let k_pos = k_lo + kk;
                    let k_doc = s_doc[kk];
                    let s_off = kk * 64usize;
                    let kv0 = s_k[s_off + tx];
                    let kv1 = s_k[s_off + tx + 32usize];
                    let vv0 = s_v[s_off + tx];
                    let vv1 = s_v[s_off + tx + 32usize];

                    #[unroll]
                    for r in 0usize..4usize {
                        let part = q0[r] * kv0 + q1[r] * kv1;
                        let score =
                            reduce_wave32(part, s_red.as_mut_slice(), ty, tx, use_plane_ops);
                        let pos = q_pos[r];
                        let qd = q_doc[r];
                        if k_pos <= pos && k_doc == qd {
                            let old_l = l_val[r];
                            let old_m = m_val[r];
                            let new_m = if old_l == 0.0f32 || score > old_m {
                                score
                            } else {
                                old_m
                            };
                            let alpha = if old_l == 0.0f32 {
                                0.0f32
                            } else {
                                (old_m - new_m).exp()
                            };
                            let w = (score - new_m).exp();
                            l_val[r] = alpha * old_l + w;
                            o0[r] = alpha * o0[r] + w * vv0;
                            o1[r] = alpha * o1[r] + w * vv1;
                            m_val[r] = new_m;
                        }
                    }
                    kk += 1usize;
                }
            }
            sync_cube();
        }
        k_lo += 32usize;
    }

    #[unroll]
    for r in 0usize..4usize {
        let pos = q_pos[r];
        if pos < t {
            let lv = l_val[r];
            let mv = m_val[r];
            let inv_l = 1.0f32 / lv;
            let o_off = q_head_base + pos * q_tok_stride;
            out[o_off + tx] = o0[r] * inv_l;
            out[o_off + tx + 32usize] = o1[r] * inv_l;
            if tx == 0usize {
                lse[bh * t + pos] = mv + lv.ln();
            }
        }
    }
}

/// Pure FP32 document-causal GQA backward for `dQ` (`HD = 64`, zero atomics).
/// Launch: `CubeDim::new_2d(32, 8)` (256 threads), `BQ = 32`, `BK = 32`.
/// Shared memory: `s_k[2048]` + `s_v[2048]` + `s_doc[32]` = 16,512 B (16.1 KiB) on plane ops.
#[allow(clippy::manual_div_ceil, clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn flash_gqa_bwd_dq_fp32_kernel(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    do_: &Tensor<f32>,
    lse_delta: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    dq: &mut Tensor<f32>,
    b: usize,
    h: usize,
    kv: usize,
    t: usize,
    groups: usize,
    #[comptime] use_plane_ops: bool,
    #[comptime] bshd: bool,
) {
    let num_q_blocks = (t + 31usize) / 32usize;
    let total_jobs = b * h * num_q_blocks;
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= total_jobs {
        terminate!();
    }

    let q_blk = job % num_q_blocks;
    let bh = job / num_q_blocks;
    let h_idx = bh % h;
    let b_idx = bh / h;
    let kv_idx = h_idx / groups;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let q_lo = q_blk * 32usize;
    let mut q_hi = q_lo + 31usize;
    if q_hi >= t {
        q_hi = t - 1usize;
    }

    let doc_base = b_idx * t;
    let q_doc_min = doc_id[doc_base + q_lo];
    let q_doc_max = doc_id[doc_base + q_hi];
    let q_single_doc = q_doc_min == q_doc_max;
    let q_head_base = if comptime![bshd] {
        (b_idx * t * h + h_idx) * 64usize
    } else {
        bh * t * 64usize
    };
    let kv_head_base = if comptime![bshd] {
        (b_idx * t * kv + kv_idx) * 64usize
    } else {
        (b_idx * kv + kv_idx) * t * 64usize
    };
    let q_tok_stride = if comptime![bshd] {
        h * 64usize
    } else {
        rt_usize(64usize)
    };
    let kv_tok_stride = if comptime![bshd] {
        kv * 64usize
    } else {
        rt_usize(64usize)
    };

    let mut q0 = Array::<f32>::new(4usize);
    let mut q1 = Array::<f32>::new(4usize);
    let mut do0 = Array::<f32>::new(4usize);
    let mut do1 = Array::<f32>::new(4usize);
    let mut dq0 = Array::<f32>::new(4usize);
    let mut dq1 = Array::<f32>::new(4usize);
    let mut lse_r = Array::<f32>::new(4usize);
    let mut del_r = Array::<f32>::new(4usize);
    let mut q_pos = Array::<usize>::new(4usize);
    let mut q_doc = Array::<i32>::new(4usize);

    #[unroll]
    for r in 0usize..4usize {
        let pos = q_lo + r * 8usize + ty;
        let pos_c = if pos < t { pos } else { t - 1usize };
        let q_off = q_head_base + pos_c * q_tok_stride;
        let ld_off = (bh * t + pos_c) * 2usize;
        q0[r] = q[q_off + tx] * 0.125f32;
        q1[r] = q[q_off + tx + 32usize] * 0.125f32;
        do0[r] = do_[q_off + tx];
        do1[r] = do_[q_off + tx + 32usize];
        dq0[r] = 0.0f32;
        dq1[r] = 0.0f32;
        lse_r[r] = lse_delta[ld_off];
        del_r[r] = lse_delta[ld_off + 1usize];
        q_pos[r] = pos;
        q_doc[r] = doc_id[doc_base + pos_c];
    }

    let mut s_k = Shared::<[f32]>::new_slice(2048usize);
    let mut s_v = Shared::<[f32]>::new_slice(2048usize);
    let mut s_doc = Shared::<[i32]>::new_slice(32usize);
    let mut s_red = Shared::<[f32]>::new_slice(256usize);

    let mut k_lo = 0usize;
    while k_lo <= q_hi {
        let mut k_hi = k_lo + 31usize;
        if k_hi >= t {
            k_hi = t - 1usize;
        }
        let k_doc_min = doc_id[doc_base + k_lo];
        let k_doc_max = doc_id[doc_base + k_hi];
        if k_doc_max >= q_doc_min && k_doc_min <= q_doc_max {
            let is_interior = k_hi <= q_lo
                && q_lo + 31usize < t
                && q_single_doc
                && k_doc_min == q_doc_min
                && k_doc_max == q_doc_min;

            #[unroll]
            for step in 0usize..4usize {
                let kk = step * 8usize + ty;
                let k_pos = k_lo + kk;
                let k_c = if k_pos < t { k_pos } else { t - 1usize };
                let kv_off = kv_head_base + k_c * kv_tok_stride;
                let s_off = kk * 64usize;
                s_k[s_off + tx] = k[kv_off + tx];
                s_k[s_off + tx + 32usize] = k[kv_off + tx + 32usize];
                s_v[s_off + tx] = v[kv_off + tx];
                s_v[s_off + tx + 32usize] = v[kv_off + tx + 32usize];
            }
            if !is_interior && ty == 0usize {
                let k_pos = k_lo + tx;
                let k_c = if k_pos < t { k_pos } else { t - 1usize };
                s_doc[tx] = doc_id[doc_base + k_c];
            }
            sync_cube();

            let k_len = k_hi - k_lo + 1usize;
            if is_interior {
                let mut kk = 0usize;
                while kk < k_len {
                    let s_off = kk * 64usize;
                    let kv0 = s_k[s_off + tx];
                    let kv1 = s_k[s_off + tx + 32usize];
                    let vv0 = s_v[s_off + tx];
                    let vv1 = s_v[s_off + tx + 32usize];

                    #[unroll]
                    for r in 0usize..4usize {
                        let score = reduce_wave32(
                            q0[r] * kv0 + q1[r] * kv1,
                            s_red.as_mut_slice(),
                            ty,
                            tx,
                            use_plane_ops,
                        );
                        let dp = reduce_wave32(
                            do0[r] * vv0 + do1[r] * vv1,
                            s_red.as_mut_slice(),
                            ty,
                            tx,
                            use_plane_ops,
                        );
                        let p = (score - lse_r[r]).exp();
                        let ds = p * (dp - del_r[r]) * 0.125f32;
                        dq0[r] += ds * kv0;
                        dq1[r] += ds * kv1;
                    }
                    kk += 1usize;
                }
            } else {
                let mut kk = 0usize;
                while kk < k_len {
                    let k_pos = k_lo + kk;
                    let k_doc = s_doc[kk];
                    let s_off = kk * 64usize;
                    let kv0 = s_k[s_off + tx];
                    let kv1 = s_k[s_off + tx + 32usize];
                    let vv0 = s_v[s_off + tx];
                    let vv1 = s_v[s_off + tx + 32usize];

                    #[unroll]
                    for r in 0usize..4usize {
                        let score = reduce_wave32(
                            q0[r] * kv0 + q1[r] * kv1,
                            s_red.as_mut_slice(),
                            ty,
                            tx,
                            use_plane_ops,
                        );
                        let dp = reduce_wave32(
                            do0[r] * vv0 + do1[r] * vv1,
                            s_red.as_mut_slice(),
                            ty,
                            tx,
                            use_plane_ops,
                        );
                        let pos = q_pos[r];
                        let qd = q_doc[r];
                        if k_pos <= pos && k_doc == qd {
                            let p = (score - lse_r[r]).exp();
                            let ds = p * (dp - del_r[r]) * 0.125f32;
                            dq0[r] += ds * kv0;
                            dq1[r] += ds * kv1;
                        }
                    }
                    kk += 1usize;
                }
            }
            sync_cube();
        }
        k_lo += 32usize;
    }

    #[unroll]
    for r in 0usize..4usize {
        let pos = q_pos[r];
        if pos < t {
            let o_off = q_head_base + pos * q_tok_stride;
            dq[o_off + tx] = dq0[r];
            dq[o_off + tx + 32usize] = dq1[r];
        }
    }
}

/// Pure FP32 document-causal GQA backward for `dK` and `dV` (`HD = 64`, zero atomics).
/// Natively accumulates across all `groups = H / KV` query heads per KV head in registers,
/// and terminates early as soon as `doc_id[q_lo] > k_doc_max`.
/// Launch: `CubeDim::new_2d(32, 8)` (256 threads), `BK_OWN = 16`, `BQ_TILE = 32`.
/// Shared memory: `s_q[2048]` + `s_do[2048]` + `s_lse[32]` + `s_del[32]` + `s_doc[32]`
/// = 16,768 B (16.4 KiB) on plane ops.
#[allow(clippy::manual_div_ceil, clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn flash_gqa_bwd_dkdv_fp32_kernel(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    do_: &Tensor<f32>,
    lse_delta: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    dk: &mut Tensor<f32>,
    dv: &mut Tensor<f32>,
    b: usize,
    h: usize,
    kv: usize,
    t: usize,
    groups: usize,
    #[comptime] use_plane_ops: bool,
    #[comptime] bshd: bool,
) {
    let num_k_blocks = (t + 15usize) / 16usize;
    let total_jobs = b * kv * num_k_blocks;
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= total_jobs {
        terminate!();
    }

    let k_blk = job % num_k_blocks;
    let bkv = job / num_k_blocks;
    let kv_idx = bkv % kv;
    let b_idx = bkv / kv;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let k_lo = k_blk * 16usize;
    let mut k_hi = k_lo + 15usize;
    if k_hi >= t {
        k_hi = t - 1usize;
    }

    let doc_base = b_idx * t;
    let k_doc_min = doc_id[doc_base + k_lo];
    let k_doc_max = doc_id[doc_base + k_hi];
    let k_single_doc = k_doc_min == k_doc_max;
    let kv_head_base = if comptime![bshd] {
        (b_idx * t * kv + kv_idx) * 64usize
    } else {
        bkv * t * 64usize
    };
    let q_tok_stride = if comptime![bshd] {
        h * 64usize
    } else {
        rt_usize(64usize)
    };
    let kv_tok_stride = if comptime![bshd] {
        kv * 64usize
    } else {
        rt_usize(64usize)
    };

    let mut ks0 = Array::<f32>::new(2usize);
    let mut ks1 = Array::<f32>::new(2usize);
    let mut v0 = Array::<f32>::new(2usize);
    let mut v1 = Array::<f32>::new(2usize);
    let mut dk0 = Array::<f32>::new(2usize);
    let mut dk1 = Array::<f32>::new(2usize);
    let mut dv0 = Array::<f32>::new(2usize);
    let mut dv1 = Array::<f32>::new(2usize);
    let mut k_pos = Array::<usize>::new(2usize);
    let mut k_doc = Array::<i32>::new(2usize);

    #[unroll]
    for r in 0usize..2usize {
        let pos = k_lo + r * 8usize + ty;
        let pos_c = if pos < t { pos } else { t - 1usize };
        let kv_off = kv_head_base + pos_c * kv_tok_stride;
        ks0[r] = k[kv_off + tx] * 0.125f32;
        ks1[r] = k[kv_off + tx + 32usize] * 0.125f32;
        v0[r] = v[kv_off + tx];
        v1[r] = v[kv_off + tx + 32usize];
        dk0[r] = 0.0f32;
        dk1[r] = 0.0f32;
        dv0[r] = 0.0f32;
        dv1[r] = 0.0f32;
        k_pos[r] = pos;
        k_doc[r] = doc_id[doc_base + pos_c];
    }

    let mut s_q = Shared::<[f32]>::new_slice(2048usize);
    let mut s_do = Shared::<[f32]>::new_slice(2048usize);
    let mut s_lse = Shared::<[f32]>::new_slice(32usize);
    let mut s_del = Shared::<[f32]>::new_slice(32usize);
    let mut s_doc = Shared::<[i32]>::new_slice(32usize);
    let mut s_red = Shared::<[f32]>::new_slice(256usize);

    let mut q_lo = k_lo;
    let mut keep_going = true;
    while q_lo < t && keep_going {
        let q_doc_min = doc_id[doc_base + q_lo];
        if q_doc_min > k_doc_max {
            keep_going = false;
        } else {
            let mut q_hi = q_lo + 31usize;
            if q_hi >= t {
                q_hi = t - 1usize;
            }
            let q_len = q_hi - q_lo + 1usize;
            let q_doc_max = doc_id[doc_base + q_hi];
            let is_interior = k_hi <= q_lo
                && q_lo + 31usize < t
                && k_single_doc
                && q_doc_min == k_doc_min
                && q_doc_max == k_doc_min;

            let mut g = 0usize;
            while g < groups {
                let h_idx = kv_idx * groups + g;
                let bh = b_idx * h + h_idx;
                let q_head_base = if comptime![bshd] {
                    (b_idx * t * h + h_idx) * 64usize
                } else {
                    bh * t * 64usize
                };

                #[unroll]
                for step in 0usize..4usize {
                    let qq = step * 8usize + ty;
                    let q_pos = q_lo + qq;
                    let q_c = if q_pos < t { q_pos } else { t - 1usize };
                    let q_off = q_head_base + q_c * q_tok_stride;
                    let s_off = qq * 64usize;
                    s_q[s_off + tx] = q[q_off + tx];
                    s_q[s_off + tx + 32usize] = q[q_off + tx + 32usize];
                    s_do[s_off + tx] = do_[q_off + tx];
                    s_do[s_off + tx + 32usize] = do_[q_off + tx + 32usize];
                }
                if ty == 0usize {
                    let q_pos = q_lo + tx;
                    let q_c = if q_pos < t { q_pos } else { t - 1usize };
                    let ld_off = (bh * t + q_c) * 2usize;
                    s_lse[tx] = lse_delta[ld_off];
                    s_del[tx] = lse_delta[ld_off + 1usize];
                    if !is_interior {
                        s_doc[tx] = doc_id[doc_base + q_c];
                    }
                }
                sync_cube();

                if is_interior {
                    let mut qq = 0usize;
                    while qq < q_len {
                        let lse_q = s_lse[qq];
                        let del_q = s_del[qq];
                        let s_off = qq * 64usize;
                        let qv0 = s_q[s_off + tx];
                        let qv1 = s_q[s_off + tx + 32usize];
                        let dov0 = s_do[s_off + tx];
                        let dov1 = s_do[s_off + tx + 32usize];

                        #[unroll]
                        for r in 0usize..2usize {
                            let score = reduce_wave32(
                                qv0 * ks0[r] + qv1 * ks1[r],
                                s_red.as_mut_slice(),
                                ty,
                                tx,
                                use_plane_ops,
                            );
                            let dp = reduce_wave32(
                                dov0 * v0[r] + dov1 * v1[r],
                                s_red.as_mut_slice(),
                                ty,
                                tx,
                                use_plane_ops,
                            );
                            let p = (score - lse_q).exp();
                            let ds = p * (dp - del_q) * 0.125f32;
                            dv0[r] += p * dov0;
                            dv1[r] += p * dov1;
                            dk0[r] += ds * qv0;
                            dk1[r] += ds * qv1;
                        }
                        qq += 1usize;
                    }
                } else {
                    let mut qq = 0usize;
                    while qq < q_len {
                        let q_pos = q_lo + qq;
                        let q_doc = s_doc[qq];
                        let lse_q = s_lse[qq];
                        let del_q = s_del[qq];
                        let s_off = qq * 64usize;
                        let qv0 = s_q[s_off + tx];
                        let qv1 = s_q[s_off + tx + 32usize];
                        let dov0 = s_do[s_off + tx];
                        let dov1 = s_do[s_off + tx + 32usize];

                        #[unroll]
                        for r in 0usize..2usize {
                            let score = reduce_wave32(
                                qv0 * ks0[r] + qv1 * ks1[r],
                                s_red.as_mut_slice(),
                                ty,
                                tx,
                                use_plane_ops,
                            );
                            let dp = reduce_wave32(
                                dov0 * v0[r] + dov1 * v1[r],
                                s_red.as_mut_slice(),
                                ty,
                                tx,
                                use_plane_ops,
                            );
                            let kp = k_pos[r];
                            let kd = k_doc[r];
                            if kp <= q_pos && kd == q_doc {
                                let p = (score - lse_q).exp();
                                let ds = p * (dp - del_q) * 0.125f32;
                                dv0[r] += p * dov0;
                                dv1[r] += p * dov1;
                                dk0[r] += ds * qv0;
                                dk1[r] += ds * qv1;
                            }
                        }
                        qq += 1usize;
                    }
                }
                sync_cube();
                g += 1usize;
            }
            q_lo += 32usize;
        }
    }

    #[unroll]
    for r in 0usize..2usize {
        let pos = k_pos[r];
        if pos < t {
            let kv_off = kv_head_base + pos * kv_tok_stride;
            dk[kv_off + tx] = dk0[r];
            dk[kv_off + tx + 32usize] = dk1[r];
            dv[kv_off + tx] = dv0[r];
            dv[kv_off + tx + 32usize] = dv1[r];
        }
    }
}

// ============================================================================
// Family B: F16 WMMA (`cmma` 16x16x16 -> FP32) FlashAttention (Wave32 + Wave64)
// ============================================================================

/// Inner body for `flash_gqa_fwd_cmma_kernel`, specialized at comptime for full 64-lane
/// Wave64 (8 elems/lane) vs 32-lane Wave32 (16 elems/lane).
/// Workgroup barriers per KV tile: 2 `sync_cube()` (+ 5 zero-cross-wave-stall `sync_plane()`).
#[allow(clippy::too_many_arguments)]
#[cube]
fn flash_gqa_fwd_cmma_body(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    out: &mut Tensor<f32>,
    lse: &mut Tensor<f32>,
    s_kv: &mut [f16],
    s_p: &mut [f16],
    s_s: &mut [f32],
    bh: usize,
    t: usize,
    q_lo: usize,
    q_hi: usize,
    doc_base: usize,
    q_doc_min: i32,
    q_doc_max: i32,
    q_head_base: usize,
    kv_head_base: usize,
    q_tok_stride: usize,
    kv_tok_stride: usize,
    tx: usize,
    ty: usize,
    #[comptime] is_wave64: bool,
    #[comptime] use_plane_sync: bool,
) {
    let active_lane = if comptime![is_wave64] {
        tx < 64usize
    } else {
        tx < 32usize
    };
    let tx_eff = if comptime![is_wave64] {
        tx
    } else {
        tx % 32usize
    };
    let r_loc = tx_eff % 16usize;
    let c_chunk = tx_eff / 16usize;
    let k_col_off = if comptime![is_wave64] {
        c_chunk * 8usize
    } else {
        c_chunk * 16usize
    };
    let wave_s_off = ty * 512usize;
    let row_s_base = wave_s_off + r_loc * 32usize + k_col_off;

    let q_single_doc = q_doc_min == q_doc_max;
    let q_row = q_lo + ty * 16usize + r_loc;
    let q_row_c = if q_row < t { q_row } else { t - 1usize };
    let q_doc = doc_id[doc_base + q_row_c];
    let zero_h = f16::cast_from(0.0f32);

    // Stage scaled Q[64, 64] as F16 once and load 4 persistent CMMA A-fragments per wave.
    if comptime![is_wave64] {
        #[unroll]
        for step in 0usize..16usize {
            let rr = step * 4usize + ty;
            let pos = q_lo + rr;
            let pos_c = if pos < t { pos } else { t - 1usize };
            let g_off = q_head_base + pos_c * q_tok_stride;
            s_kv[rr * 64usize + tx] = f16::cast_from(q[g_off + tx] * 0.125f32);
        }
    } else if active_lane {
        #[unroll]
        for step in 0usize..16usize {
            let rr = step * 4usize + ty;
            let pos = q_lo + rr;
            let pos_c = if pos < t { pos } else { t - 1usize };
            let g_off = q_head_base + pos_c * q_tok_stride;
            let s_off = rr * 64usize;
            s_kv[s_off + tx_eff] = f16::cast_from(q[g_off + tx_eff] * 0.125f32);
            s_kv[s_off + tx_eff + 32usize] = f16::cast_from(q[g_off + tx_eff + 32usize] * 0.125f32);
        }
    }
    sync_cube();

    let q_wave_off = ty * 1024usize;
    let qf0 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_kv.slice(q_wave_off, 4096usize),
        64u32,
    );
    let qf1 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_kv.slice(q_wave_off + 16usize, 4096usize),
        64u32,
    );
    let qf2 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_kv.slice(q_wave_off + 32usize, 4096usize),
        64u32,
    );
    let qf3 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_kv.slice(q_wave_off + 48usize, 4096usize),
        64u32,
    );
    sync_cube();

    let mut m_val = f32::new(-1.0e30_f32);
    let mut l_val = f32::new(0.0_f32);
    let mut o_lo = if comptime![is_wave64] {
        Array::<f32>::new(8usize)
    } else {
        Array::<f32>::new(16usize)
    };
    let mut o_hi = if comptime![is_wave64] {
        Array::<f32>::new(8usize)
    } else {
        Array::<f32>::new(16usize)
    };
    let mut s_reg = if comptime![is_wave64] {
        Array::<f32>::new(8usize)
    } else {
        Array::<f32>::new(16usize)
    };
    let mut leg_reg = if comptime![is_wave64] {
        Array::<i32>::new(8usize)
    } else {
        Array::<i32>::new(16usize)
    };

    if comptime![is_wave64] {
        #[unroll]
        for jj in 0usize..8usize {
            o_lo[jj] = 0.0f32;
            o_hi[jj] = 0.0f32;
        }
    } else {
        #[unroll]
        for jj in 0usize..16usize {
            o_lo[jj] = 0.0f32;
            o_hi[jj] = 0.0f32;
        }
    }

    let mut k_lo = 0usize;
    while k_lo <= q_hi {
        let mut k_hi = k_lo + 31usize;
        if k_hi >= t {
            k_hi = t - 1usize;
        }
        let k_doc_min = doc_id[doc_base + k_lo];
        let k_doc_max = doc_id[doc_base + k_hi];
        if k_doc_max >= q_doc_min && k_doc_min <= q_doc_max {
            let full_k = k_lo + 31usize < t;
            let is_interior = k_hi <= q_lo
                && q_lo + 63usize < t
                && q_single_doc
                && k_doc_min == q_doc_min
                && k_doc_max == q_doc_min;

            // Cooperatively stage K[32, 64] -> s_kv[0..2048] and V[32, 64] -> s_kv[2048..4096].
            if comptime![is_wave64] {
                if full_k {
                    #[unroll]
                    for step in 0usize..8usize {
                        let kk = step * 4usize + ty;
                        let kv_off = kv_head_base + (k_lo + kk) * kv_tok_stride;
                        let s_off = kk * 64usize;
                        s_kv[s_off + tx] = f16::cast_from(k[kv_off + tx]);
                        s_kv[2048usize + s_off + tx] = f16::cast_from(v[kv_off + tx]);
                    }
                } else {
                    #[unroll]
                    for step in 0usize..8usize {
                        let kk = step * 4usize + ty;
                        let k_pos = k_lo + kk;
                        let s_off = kk * 64usize;
                        if k_pos < t {
                            let kv_off = kv_head_base + k_pos * kv_tok_stride;
                            s_kv[s_off + tx] = f16::cast_from(k[kv_off + tx]);
                            s_kv[2048usize + s_off + tx] = f16::cast_from(v[kv_off + tx]);
                        } else {
                            s_kv[s_off + tx] = zero_h;
                            s_kv[2048usize + s_off + tx] = zero_h;
                        }
                    }
                }
            } else if active_lane {
                if full_k {
                    #[unroll]
                    for step in 0usize..8usize {
                        let kk = step * 4usize + ty;
                        let kv_off = kv_head_base + (k_lo + kk) * kv_tok_stride;
                        let s_off = kk * 64usize;
                        s_kv[s_off + tx_eff] = f16::cast_from(k[kv_off + tx_eff]);
                        s_kv[s_off + tx_eff + 32usize] =
                            f16::cast_from(k[kv_off + tx_eff + 32usize]);
                        s_kv[2048usize + s_off + tx_eff] = f16::cast_from(v[kv_off + tx_eff]);
                        s_kv[2048usize + s_off + tx_eff + 32usize] =
                            f16::cast_from(v[kv_off + tx_eff + 32usize]);
                    }
                } else {
                    #[unroll]
                    for step in 0usize..8usize {
                        let kk = step * 4usize + ty;
                        let k_pos = k_lo + kk;
                        let s_off = kk * 64usize;
                        if k_pos < t {
                            let kv_off = kv_head_base + k_pos * kv_tok_stride;
                            s_kv[s_off + tx_eff] = f16::cast_from(k[kv_off + tx_eff]);
                            s_kv[s_off + tx_eff + 32usize] =
                                f16::cast_from(k[kv_off + tx_eff + 32usize]);
                            s_kv[2048usize + s_off + tx_eff] = f16::cast_from(v[kv_off + tx_eff]);
                            s_kv[2048usize + s_off + tx_eff + 32usize] =
                                f16::cast_from(v[kv_off + tx_eff + 32usize]);
                        } else {
                            s_kv[s_off + tx_eff] = zero_h;
                            s_kv[s_off + tx_eff + 32usize] = zero_h;
                            s_kv[2048usize + s_off + tx_eff] = zero_h;
                            s_kv[2048usize + s_off + tx_eff + 32usize] = zero_h;
                        }
                    }
                }
            }
            // Workgroup barrier #1: K and V visible across all 4 waves.
            sync_cube();

            // S[16, 32] = Q_scaled[16, 64] @ K^T[64, 32] via 8 interleaved CMMA ops.
            if active_lane {
                let s_acc0 = cmma::Matrix::<f32>::from_value(
                    cmma::MatrixIdent::Accumulator,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::Undefined,
                    0.0f32,
                );
                let s_acc1 = cmma::Matrix::<f32>::from_value(
                    cmma::MatrixIdent::Accumulator,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::Undefined,
                    0.0f32,
                );
                cmma_abt_16x32_hd64_acc(
                    &qf0, &qf1, &qf2, &qf3, &*s_kv, 0usize, 4096usize, &s_acc0, &s_acc1,
                );
                cmma_store_16x32(&s_acc0, &s_acc1, s_s, wave_s_off, 2048usize);
            }
            // Subgroup barrier #1: wave-private S[16, 32] ready for softmax.
            sync_wave(use_plane_sync);

            let alpha = if is_interior {
                // Strictly interior single-document causal tile: 100% entries legal,
                // zero doc_id loads, zero causal comparisons, zero validity shuffles.
                let mut local_max = f32::new(-1.0e30_f32);
                if comptime![is_wave64] {
                    let s0 = s_s[row_s_base];
                    s_reg[0usize] = s0;
                    local_max = s0;
                    #[unroll]
                    for jj in 1usize..8usize {
                        let sv = s_s[row_s_base + jj];
                        s_reg[jj] = sv;
                        if sv > local_max {
                            local_max = sv;
                        }
                    }
                } else if active_lane {
                    let s0 = s_s[row_s_base];
                    s_reg[0usize] = s0;
                    local_max = s0;
                    #[unroll]
                    for jj in 1usize..16usize {
                        let sv = s_s[row_s_base + jj];
                        s_reg[jj] = sv;
                        if sv > local_max {
                            local_max = sv;
                        }
                    }
                }

                let m_xor16 = plane_shuffle_xor(local_max, 16u32);
                let m1 = if local_max > m_xor16 {
                    local_max
                } else {
                    m_xor16
                };
                let tile_max = if comptime![is_wave64] {
                    let m_xor32 = plane_shuffle_xor(m1, 32u32);
                    if m1 > m_xor32 { m1 } else { m_xor32 }
                } else {
                    m1
                };

                let new_m = if l_val == 0.0f32 || tile_max > m_val {
                    tile_max
                } else {
                    m_val
                };
                let row_alpha = if l_val == 0.0f32 {
                    0.0f32
                } else {
                    (m_val - new_m).exp()
                };

                let mut local_sum = f32::new(0.0_f32);
                if comptime![is_wave64] {
                    #[unroll]
                    for jj in 0usize..8usize {
                        let p_val = (s_reg[jj] - new_m).exp();
                        local_sum += p_val;
                        s_p[row_s_base + jj] = f16::cast_from(p_val);
                    }
                } else if active_lane {
                    #[unroll]
                    for jj in 0usize..16usize {
                        let p_val = (s_reg[jj] - new_m).exp();
                        local_sum += p_val;
                        s_p[row_s_base + jj] = f16::cast_from(p_val);
                    }
                }

                let sum1 = local_sum + plane_shuffle_xor(local_sum, 16u32);
                let tile_sum = if comptime![is_wave64] {
                    sum1 + plane_shuffle_xor(sum1, 32u32)
                } else {
                    sum1
                };
                if active_lane {
                    l_val = row_alpha * l_val + tile_sum;
                    m_val = new_m;
                }
                row_alpha
            } else {
                // Boundary / diagonal / multi-document tile: exact causal + doc mask.
                let mut local_max = f32::new(-1.0e30_f32);
                let mut local_has = 0i32;
                if comptime![is_wave64] {
                    #[unroll]
                    for jj in 0usize..8usize {
                        let k_pos = k_lo + k_col_off + jj;
                        let k_pos_c = if k_pos < t { k_pos } else { t - 1usize };
                        let legal =
                            k_pos < t && k_pos <= q_row && doc_id[doc_base + k_pos_c] == q_doc;
                        if legal {
                            let sv = s_s[row_s_base + jj];
                            s_reg[jj] = sv;
                            leg_reg[jj] = 1i32;
                            if local_has == 0i32 || sv > local_max {
                                local_max = sv;
                            }
                            local_has = 1i32;
                        } else {
                            s_reg[jj] = -1.0e30f32;
                            leg_reg[jj] = 0i32;
                        }
                    }
                } else if active_lane {
                    #[unroll]
                    for jj in 0usize..16usize {
                        let k_pos = k_lo + k_col_off + jj;
                        let k_pos_c = if k_pos < t { k_pos } else { t - 1usize };
                        let legal =
                            k_pos < t && k_pos <= q_row && doc_id[doc_base + k_pos_c] == q_doc;
                        if legal {
                            let sv = s_s[row_s_base + jj];
                            s_reg[jj] = sv;
                            leg_reg[jj] = 1i32;
                            if local_has == 0i32 || sv > local_max {
                                local_max = sv;
                            }
                            local_has = 1i32;
                        } else {
                            s_reg[jj] = -1.0e30f32;
                            leg_reg[jj] = 0i32;
                        }
                    }
                }

                let o_max1 = plane_shuffle_xor(local_max, 16u32);
                let o_has1 = plane_shuffle_xor(local_has, 16u32);
                let has1 = local_has + o_has1;
                let max1 = if local_has == 0i32 {
                    o_max1
                } else if o_has1 == 0i32 || local_max > o_max1 {
                    local_max
                } else {
                    o_max1
                };

                let (tile_has, tile_max) = if comptime![is_wave64] {
                    let o_max2 = plane_shuffle_xor(max1, 32u32);
                    let o_has2 = plane_shuffle_xor(has1, 32u32);
                    let th = has1 + o_has2;
                    let tm = if has1 == 0i32 {
                        o_max2
                    } else if o_has2 == 0i32 || max1 > o_max2 {
                        max1
                    } else {
                        o_max2
                    };
                    (th, tm)
                } else {
                    (has1, max1)
                };

                let new_m = if tile_has > 0i32 {
                    if l_val == 0.0f32 || tile_max > m_val {
                        tile_max
                    } else {
                        m_val
                    }
                } else {
                    m_val
                };
                let row_alpha = if tile_has > 0i32 {
                    if l_val == 0.0f32 {
                        0.0f32
                    } else {
                        (m_val - new_m).exp()
                    }
                } else {
                    1.0f32
                };

                let mut local_sum = f32::new(0.0_f32);
                if comptime![is_wave64] {
                    #[unroll]
                    for jj in 0usize..8usize {
                        let p_val = if tile_has > 0i32 && leg_reg[jj] != 0i32 {
                            (s_reg[jj] - new_m).exp()
                        } else {
                            0.0f32
                        };
                        local_sum += p_val;
                        s_p[row_s_base + jj] = f16::cast_from(p_val);
                    }
                } else if active_lane {
                    #[unroll]
                    for jj in 0usize..16usize {
                        let p_val = if tile_has > 0i32 && leg_reg[jj] != 0i32 {
                            (s_reg[jj] - new_m).exp()
                        } else {
                            0.0f32
                        };
                        local_sum += p_val;
                        s_p[row_s_base + jj] = f16::cast_from(p_val);
                    }
                }

                let sum1 = local_sum + plane_shuffle_xor(local_sum, 16u32);
                let tile_sum = if comptime![is_wave64] {
                    sum1 + plane_shuffle_xor(sum1, 32u32)
                } else {
                    sum1
                };
                if active_lane && tile_has > 0i32 {
                    l_val = row_alpha * l_val + tile_sum;
                    m_val = new_m;
                }
                row_alpha
            };
            // Subgroup barrier #2: s_p ready for CMMA load and s_s reads finished.
            sync_wave(use_plane_sync);

            // PV[16, 64] = P[16, 32] @ V[32, 64] via 8 interleaved CMMA ops.
            let pf0 = cmma::Matrix::<f16>::from_slice(
                cmma::MatrixIdent::A,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::RowMajor,
                s_p.slice(wave_s_off, 2048usize),
                32u32,
            );
            let pf1 = cmma::Matrix::<f16>::from_slice(
                cmma::MatrixIdent::A,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::RowMajor,
                s_p.slice(wave_s_off + 16usize, 2048usize),
                32u32,
            );

            // Columns 0..32 -> store into s_s
            if active_lane {
                let pv0 = cmma::Matrix::<f32>::from_value(
                    cmma::MatrixIdent::Accumulator,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::Undefined,
                    0.0f32,
                );
                let pv1 = cmma::Matrix::<f32>::from_value(
                    cmma::MatrixIdent::Accumulator,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::Undefined,
                    0.0f32,
                );
                cmma_ab_16x32_cols32_acc(
                    &pf0, &pf1, &*s_kv, 2048usize, 0usize, 4096usize, &pv0, &pv1,
                );
                cmma_store_16x32(&pv0, &pv1, s_s, wave_s_off, 2048usize);
            }
            // Subgroup barrier #3: PV cols 0..32 visible in s_s.
            sync_wave(use_plane_sync);

            if comptime![is_wave64] {
                #[unroll]
                for jj in 0usize..8usize {
                    let nv = alpha * o_lo[jj] + s_s[row_s_base + jj];
                    o_lo[jj] = nv;
                }
            } else if active_lane {
                #[unroll]
                for jj in 0usize..16usize {
                    let nv = alpha * o_lo[jj] + s_s[row_s_base + jj];
                    o_lo[jj] = nv;
                }
            }

            // Compute columns 32..64 in registers before syncing s_s to hide o_lo LDS reads.
            let pv2 = cmma::Matrix::<f32>::from_value(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
                0.0f32,
            );
            let pv3 = cmma::Matrix::<f32>::from_value(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
                0.0f32,
            );
            if active_lane {
                cmma_ab_16x32_cols32_acc(
                    &pf0, &pf1, &*s_kv, 2048usize, 32usize, 4096usize, &pv2, &pv3,
                );
            }
            // Subgroup barrier #4: o_lo reads of s_s complete before pv2/pv3 store.
            sync_wave(use_plane_sync);
            if active_lane {
                cmma_store_16x32(&pv2, &pv3, s_s, wave_s_off, 2048usize);
            }
            // Subgroup barrier #5: PV cols 32..64 visible in s_s.
            sync_wave(use_plane_sync);

            if comptime![is_wave64] {
                #[unroll]
                for jj in 0usize..8usize {
                    let nv = alpha * o_hi[jj] + s_s[row_s_base + jj];
                    o_hi[jj] = nv;
                }
            } else if active_lane {
                #[unroll]
                for jj in 0usize..16usize {
                    let nv = alpha * o_hi[jj] + s_s[row_s_base + jj];
                    o_hi[jj] = nv;
                }
            }
            // Workgroup barrier #2: all waves finished reading s_kv before next KV tile.
            sync_cube();
        }
        k_lo += 32usize;
    }

    if active_lane && q_row < t {
        let inv_l = 1.0f32 / l_val;
        let o_off = q_head_base + q_row * q_tok_stride;
        let c0 = k_col_off;
        let c1 = 32usize + c0;
        if comptime![is_wave64] {
            #[unroll]
            for jj in 0usize..8usize {
                out[o_off + c0 + jj] = o_lo[jj] * inv_l;
                out[o_off + c1 + jj] = o_hi[jj] * inv_l;
            }
        } else {
            #[unroll]
            for jj in 0usize..16usize {
                out[o_off + c0 + jj] = o_lo[jj] * inv_l;
                out[o_off + c1 + jj] = o_hi[jj] * inv_l;
            }
        }
        if c_chunk == 0usize {
            lse[bh * t + q_row] = m_val + l_val.ln();
        }
    }
}

/// F16 WMMA (`cmma` 16x16x16 -> FP32) document-causal GQA FlashAttention forward (`HD = 64`).
/// Launch: `CubeDim::new_2d(plane_x, 4)` (4 waves, portable across Wave32 and Wave64),
/// `BQ = 64`, `BK = 32`.
/// Shared memory: `s_kv[4096]` (8 KiB) + `s_p[2048]` (4 KiB) + `s_s[2048]` (8 KiB)
/// = 20,480 B (20.0 KiB).
#[allow(clippy::manual_div_ceil, clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn flash_gqa_fwd_cmma_kernel(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    out: &mut Tensor<f32>,
    lse: &mut Tensor<f32>,
    b: usize,
    h: usize,
    kv: usize,
    t: usize,
    groups: usize,
    #[comptime] use_plane_sync: bool,
    #[comptime] bshd: bool,
) {
    let num_q_blocks = (t + 63usize) / 64usize;
    let total_jobs = b * h * num_q_blocks;
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= total_jobs {
        terminate!();
    }

    let q_blk = job % num_q_blocks;
    let bh = job / num_q_blocks;
    let h_idx = bh % h;
    let b_idx = bh / h;
    let kv_idx = h_idx / groups;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let q_lo = q_blk * 64usize;
    let mut q_hi = q_lo + 63usize;
    if q_hi >= t {
        q_hi = t - 1usize;
    }

    let doc_base = b_idx * t;
    let q_doc_min = doc_id[doc_base + q_lo];
    let q_doc_max = doc_id[doc_base + q_hi];
    let q_head_base = if comptime![bshd] {
        (b_idx * t * h + h_idx) * 64usize
    } else {
        bh * t * 64usize
    };
    let kv_head_base = if comptime![bshd] {
        (b_idx * t * kv + kv_idx) * 64usize
    } else {
        (b_idx * kv + kv_idx) * t * 64usize
    };
    let q_tok_stride = if comptime![bshd] {
        h * 64usize
    } else {
        rt_usize(64usize)
    };
    let kv_tok_stride = if comptime![bshd] {
        kv * 64usize
    } else {
        rt_usize(64usize)
    };

    let mut s_kv = Shared::<[f16]>::new_slice(4096usize);
    let mut s_p = Shared::<[f16]>::new_slice(2048usize);
    let mut s_s = Shared::<[f32]>::new_slice(2048usize);

    // Device-uniform dispatch between full 64-lane Wave64 and 32-lane Wave32 bodies.
    let wave64 = PLANE_DIM >= 64u32 && CUBE_DIM_X == 64u32;
    if wave64 {
        flash_gqa_fwd_cmma_body(
            q,
            k,
            v,
            doc_id,
            out,
            lse,
            s_kv.as_mut_slice(),
            s_p.as_mut_slice(),
            s_s.as_mut_slice(),
            bh,
            t,
            q_lo,
            q_hi,
            doc_base,
            q_doc_min,
            q_doc_max,
            q_head_base,
            kv_head_base,
            q_tok_stride,
            kv_tok_stride,
            tx,
            ty,
            true,
            use_plane_sync,
        );
    } else {
        flash_gqa_fwd_cmma_body(
            q,
            k,
            v,
            doc_id,
            out,
            lse,
            s_kv.as_mut_slice(),
            s_p.as_mut_slice(),
            s_s.as_mut_slice(),
            bh,
            t,
            q_lo,
            q_hi,
            doc_base,
            q_doc_min,
            q_doc_max,
            q_head_base,
            kv_head_base,
            q_tok_stride,
            kv_tok_stride,
            tx,
            ty,
            false,
            use_plane_sync,
        );
    }
}

/// Inner body for `flash_gqa_bwd_dq_cmma_kernel`.
/// Keeps all four `16x16` FP32 `dQ` CMMA accumulators live in registers across the entire
/// KV-tile loop (zero per-tile `dQ` LDS roundtrips), reads `dO` from HBM once using
/// `head_do_amax`, and requires only 2 `sync_cube()` barriers per KV tile.
#[allow(clippy::too_many_arguments)]
#[cube]
fn flash_gqa_bwd_dq_cmma_body(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    do_: &Tensor<f32>,
    lse_delta: &Tensor<f32>,
    head_do_amax: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    dq: &mut Tensor<f32>,
    s_kv: &mut [f16],
    s_ds: &mut [f16],
    s_s: &mut [f32],
    bh: usize,
    t: usize,
    q_lo: usize,
    q_hi: usize,
    doc_base: usize,
    q_doc_min: i32,
    q_doc_max: i32,
    q_head_base: usize,
    kv_head_base: usize,
    q_tok_stride: usize,
    kv_tok_stride: usize,
    tx: usize,
    ty: usize,
    #[comptime] is_wave64: bool,
    #[comptime] use_plane_sync: bool,
) {
    let active_lane = if comptime![is_wave64] {
        tx < 64usize
    } else {
        tx < 32usize
    };
    let tx_eff = if comptime![is_wave64] {
        tx
    } else {
        tx % 32usize
    };
    let r_loc = tx_eff % 16usize;
    let c_chunk = tx_eff / 16usize;
    let k_col_off = if comptime![is_wave64] {
        c_chunk * 8usize
    } else {
        c_chunk * 16usize
    };
    let wave_s_off = ty * 512usize;
    let row_s_base = wave_s_off + r_loc * 32usize + k_col_off;

    let q_single_doc = q_doc_min == q_doc_max;
    let q_row = q_lo + ty * 16usize + r_loc;
    let q_row_c = if q_row < t { q_row } else { t - 1usize };
    let q_doc = doc_id[doc_base + q_row_c];
    let ld_off = (bh * t + q_row_c) * 2usize;
    let lse_r = lse_delta[ld_off];

    // Uniform head-level scaling maps max(|dO|) -> 16.0 so both dO and dS*0.125 stay in the
    // F16 normal sweet spot across arbitrary loss scales while allowing register-resident dQ.
    let do_amax = head_do_amax[bh];
    let do_scale = if do_amax > 0.0f32 {
        16.0f32 / do_amax
    } else {
        0.0f32
    };
    let inv_do_scale = if do_amax > 0.0f32 {
        do_amax * 0.0625f32
    } else {
        0.0f32
    };
    let del_scaled = lse_delta[ld_off + 1usize] * do_scale;
    let zero_h = f16::cast_from(0.0f32);

    // 1. Stage scaled Q[64, 64] -> persistent CMMA A-fragments qf0..qf3.
    if comptime![is_wave64] {
        #[unroll]
        for step in 0usize..16usize {
            let rr = step * 4usize + ty;
            let pos = q_lo + rr;
            let pos_c = if pos < t { pos } else { t - 1usize };
            let g_off = q_head_base + pos_c * q_tok_stride;
            s_kv[rr * 64usize + tx] = f16::cast_from(q[g_off + tx] * 0.125f32);
        }
    } else if active_lane {
        #[unroll]
        for step in 0usize..16usize {
            let rr = step * 4usize + ty;
            let pos = q_lo + rr;
            let pos_c = if pos < t { pos } else { t - 1usize };
            let g_off = q_head_base + pos_c * q_tok_stride;
            let s_off = rr * 64usize;
            s_kv[s_off + tx_eff] = f16::cast_from(q[g_off + tx_eff] * 0.125f32);
            s_kv[s_off + tx_eff + 32usize] = f16::cast_from(q[g_off + tx_eff + 32usize] * 0.125f32);
        }
    }
    sync_cube();

    let q_wave_off = ty * 1024usize;
    let qf0 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_kv.slice(q_wave_off, 4096usize),
        64u32,
    );
    let qf1 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_kv.slice(q_wave_off + 16usize, 4096usize),
        64u32,
    );
    let qf2 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_kv.slice(q_wave_off + 32usize, 4096usize),
        64u32,
    );
    let qf3 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_kv.slice(q_wave_off + 48usize, 4096usize),
        64u32,
    );
    sync_cube();

    // 2. Single-pass HBM stage of scaled dO[64, 64] -> persistent dof0..dof3.
    if comptime![is_wave64] {
        #[unroll]
        for step in 0usize..16usize {
            let rr = step * 4usize + ty;
            let pos = q_lo + rr;
            let s_off = rr * 64usize;
            if pos < t {
                let g_off = q_head_base + pos * q_tok_stride;
                s_kv[s_off + tx] = f16::cast_from(do_[g_off + tx] * do_scale);
            } else {
                s_kv[s_off + tx] = zero_h;
            }
        }
    } else if active_lane {
        #[unroll]
        for step in 0usize..16usize {
            let rr = step * 4usize + ty;
            let pos = q_lo + rr;
            let s_off = rr * 64usize;
            if pos < t {
                let g_off = q_head_base + pos * q_tok_stride;
                s_kv[s_off + tx_eff] = f16::cast_from(do_[g_off + tx_eff] * do_scale);
                s_kv[s_off + tx_eff + 32usize] =
                    f16::cast_from(do_[g_off + tx_eff + 32usize] * do_scale);
            } else {
                s_kv[s_off + tx_eff] = zero_h;
                s_kv[s_off + tx_eff + 32usize] = zero_h;
            }
        }
    }
    sync_cube();

    let dof0 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_kv.slice(q_wave_off, 4096usize),
        64u32,
    );
    let dof1 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_kv.slice(q_wave_off + 16usize, 4096usize),
        64u32,
    );
    let dof2 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_kv.slice(q_wave_off + 32usize, 4096usize),
        64u32,
    );
    let dof3 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_kv.slice(q_wave_off + 48usize, 4096usize),
        64u32,
    );
    sync_cube();

    // Persistent register-resident dQ[16, 64] CMMA accumulators across all KV tiles.
    let dq_acc0 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let dq_acc1 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let dq_acc2 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let dq_acc3 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );

    let mut s_reg = if comptime![is_wave64] {
        Array::<f32>::new(8usize)
    } else {
        Array::<f32>::new(16usize)
    };

    let mut k_lo = 0usize;
    while k_lo <= q_hi {
        let mut k_hi = k_lo + 31usize;
        if k_hi >= t {
            k_hi = t - 1usize;
        }
        let k_doc_min = doc_id[doc_base + k_lo];
        let k_doc_max = doc_id[doc_base + k_hi];
        if k_doc_max >= q_doc_min && k_doc_min <= q_doc_max {
            let full_k = k_lo + 31usize < t;
            let is_interior = k_hi <= q_lo
                && q_lo + 63usize < t
                && q_single_doc
                && k_doc_min == q_doc_min
                && k_doc_max == q_doc_min;

            // Cooperatively stage K[32, 64] -> s_kv[0..2048] and V[32, 64] -> s_kv[2048..4096].
            if comptime![is_wave64] {
                if full_k {
                    #[unroll]
                    for step in 0usize..8usize {
                        let kk = step * 4usize + ty;
                        let kv_off = kv_head_base + (k_lo + kk) * kv_tok_stride;
                        let s_off = kk * 64usize;
                        s_kv[s_off + tx] = f16::cast_from(k[kv_off + tx]);
                        s_kv[2048usize + s_off + tx] = f16::cast_from(v[kv_off + tx]);
                    }
                } else {
                    #[unroll]
                    for step in 0usize..8usize {
                        let kk = step * 4usize + ty;
                        let k_pos = k_lo + kk;
                        let s_off = kk * 64usize;
                        if k_pos < t {
                            let kv_off = kv_head_base + k_pos * kv_tok_stride;
                            s_kv[s_off + tx] = f16::cast_from(k[kv_off + tx]);
                            s_kv[2048usize + s_off + tx] = f16::cast_from(v[kv_off + tx]);
                        } else {
                            s_kv[s_off + tx] = zero_h;
                            s_kv[2048usize + s_off + tx] = zero_h;
                        }
                    }
                }
            } else if active_lane {
                if full_k {
                    #[unroll]
                    for step in 0usize..8usize {
                        let kk = step * 4usize + ty;
                        let kv_off = kv_head_base + (k_lo + kk) * kv_tok_stride;
                        let s_off = kk * 64usize;
                        s_kv[s_off + tx_eff] = f16::cast_from(k[kv_off + tx_eff]);
                        s_kv[s_off + tx_eff + 32usize] =
                            f16::cast_from(k[kv_off + tx_eff + 32usize]);
                        s_kv[2048usize + s_off + tx_eff] = f16::cast_from(v[kv_off + tx_eff]);
                        s_kv[2048usize + s_off + tx_eff + 32usize] =
                            f16::cast_from(v[kv_off + tx_eff + 32usize]);
                    }
                } else {
                    #[unroll]
                    for step in 0usize..8usize {
                        let kk = step * 4usize + ty;
                        let k_pos = k_lo + kk;
                        let s_off = kk * 64usize;
                        if k_pos < t {
                            let kv_off = kv_head_base + k_pos * kv_tok_stride;
                            s_kv[s_off + tx_eff] = f16::cast_from(k[kv_off + tx_eff]);
                            s_kv[s_off + tx_eff + 32usize] =
                                f16::cast_from(k[kv_off + tx_eff + 32usize]);
                            s_kv[2048usize + s_off + tx_eff] = f16::cast_from(v[kv_off + tx_eff]);
                            s_kv[2048usize + s_off + tx_eff + 32usize] =
                                f16::cast_from(v[kv_off + tx_eff + 32usize]);
                        } else {
                            s_kv[s_off + tx_eff] = zero_h;
                            s_kv[s_off + tx_eff + 32usize] = zero_h;
                            s_kv[2048usize + s_off + tx_eff] = zero_h;
                            s_kv[2048usize + s_off + tx_eff + 32usize] = zero_h;
                        }
                    }
                }
            }
            // Workgroup barrier #1: K and V visible across all 4 waves.
            sync_cube();

            // S[16, 32] = Q_scaled @ K^T -> store into wave-private s_s.
            if active_lane {
                let s_acc0 = cmma::Matrix::<f32>::from_value(
                    cmma::MatrixIdent::Accumulator,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::Undefined,
                    0.0f32,
                );
                let s_acc1 = cmma::Matrix::<f32>::from_value(
                    cmma::MatrixIdent::Accumulator,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::Undefined,
                    0.0f32,
                );
                cmma_abt_16x32_hd64_acc(
                    &qf0, &qf1, &qf2, &qf3, &*s_kv, 0usize, 4096usize, &s_acc0, &s_acc1,
                );
                cmma_store_16x32(&s_acc0, &s_acc1, s_s, wave_s_off, 2048usize);
            }
            // Subgroup barrier #1: S visible in s_s.
            sync_wave(use_plane_sync);

            if comptime![is_wave64] {
                #[unroll]
                for jj in 0usize..8usize {
                    s_reg[jj] = s_s[row_s_base + jj];
                }
            } else if active_lane {
                #[unroll]
                for jj in 0usize..16usize {
                    s_reg[jj] = s_s[row_s_base + jj];
                }
            }

            // Compute dP_scaled[16, 32] = dO_scaled @ V^T in registers before syncing s_s
            // so all 8 WMMAs overlap with the s_reg LDS reads above.
            let dp_acc0 = cmma::Matrix::<f32>::from_value(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
                0.0f32,
            );
            let dp_acc1 = cmma::Matrix::<f32>::from_value(
                cmma::MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::Undefined,
                0.0f32,
            );
            if active_lane {
                cmma_abt_16x32_hd64_acc(
                    &dof0, &dof1, &dof2, &dof3, &*s_kv, 2048usize, 4096usize, &dp_acc0, &dp_acc1,
                );
            }
            // Subgroup barrier #2: s_reg reads complete before dP overwrites s_s.
            sync_wave(use_plane_sync);
            if active_lane {
                cmma_store_16x32(&dp_acc0, &dp_acc1, s_s, wave_s_off, 2048usize);
            }
            // Subgroup barrier #3: dP visible in s_s.
            sync_wave(use_plane_sync);

            // Compute dS_scaled * 0.125 directly into s_ds (zero ds_reg, zero plane_max).
            if is_interior {
                if comptime![is_wave64] {
                    #[unroll]
                    for jj in 0usize..8usize {
                        let p = (s_reg[jj] - lse_r).exp();
                        let dp = s_s[row_s_base + jj];
                        let ds = p * (dp - del_scaled) * 0.125f32;
                        s_ds[row_s_base + jj] = f16::cast_from(ds);
                    }
                } else if active_lane {
                    #[unroll]
                    for jj in 0usize..16usize {
                        let p = (s_reg[jj] - lse_r).exp();
                        let dp = s_s[row_s_base + jj];
                        let ds = p * (dp - del_scaled) * 0.125f32;
                        s_ds[row_s_base + jj] = f16::cast_from(ds);
                    }
                }
            } else if comptime![is_wave64] {
                #[unroll]
                for jj in 0usize..8usize {
                    let k_pos = k_lo + k_col_off + jj;
                    let k_pos_c = if k_pos < t { k_pos } else { t - 1usize };
                    let legal = k_pos < t
                        && q_row < t
                        && k_pos <= q_row
                        && doc_id[doc_base + k_pos_c] == q_doc;
                    if legal {
                        let p = (s_reg[jj] - lse_r).exp();
                        let dp = s_s[row_s_base + jj];
                        let ds = p * (dp - del_scaled) * 0.125f32;
                        s_ds[row_s_base + jj] = f16::cast_from(ds);
                    } else {
                        s_ds[row_s_base + jj] = zero_h;
                    }
                }
            } else if active_lane {
                #[unroll]
                for jj in 0usize..16usize {
                    let k_pos = k_lo + k_col_off + jj;
                    let k_pos_c = if k_pos < t { k_pos } else { t - 1usize };
                    let legal = k_pos < t
                        && q_row < t
                        && k_pos <= q_row
                        && doc_id[doc_base + k_pos_c] == q_doc;
                    if legal {
                        let p = (s_reg[jj] - lse_r).exp();
                        let dp = s_s[row_s_base + jj];
                        let ds = p * (dp - del_scaled) * 0.125f32;
                        s_ds[row_s_base + jj] = f16::cast_from(ds);
                    } else {
                        s_ds[row_s_base + jj] = zero_h;
                    }
                }
            }
            // Subgroup barrier #4: s_ds ready for CMMA load.
            sync_wave(use_plane_sync);

            // Accumulate dQ[16, 64] += (dS_scaled * 0.125)[16, 32] @ K[32, 64] directly in
            // persistent CMMA registers (zero LDS store, zero barriers).
            let dsf0 = cmma::Matrix::<f16>::from_slice(
                cmma::MatrixIdent::A,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::RowMajor,
                s_ds.slice(wave_s_off, 2048usize),
                32u32,
            );
            let dsf1 = cmma::Matrix::<f16>::from_slice(
                cmma::MatrixIdent::A,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::RowMajor,
                s_ds.slice(wave_s_off + 16usize, 2048usize),
                32u32,
            );
            if active_lane {
                cmma_ab_16x64_k32_acc(
                    &dsf0, &dsf1, &*s_kv, 0usize, 4096usize, &dq_acc0, &dq_acc1, &dq_acc2, &dq_acc3,
                );
            }
            // Workgroup barrier #2: all waves finished reading s_kv before next KV tile.
            sync_cube();
        }
        k_lo += 32usize;
    }

    // Coalesced epilogue: store register-resident dQ accumulators once with final unscaling.
    let wave_row_base = q_lo + ty * 16usize;
    epilogue_store_16x32_scaled(
        &dq_acc0,
        &dq_acc1,
        s_s,
        wave_s_off,
        2048usize,
        dq,
        q_head_base,
        q_tok_stride,
        wave_row_base,
        0usize,
        t,
        inv_do_scale,
        tx,
        is_wave64,
        use_plane_sync,
    );
    sync_wave(use_plane_sync);
    epilogue_store_16x32_scaled(
        &dq_acc2,
        &dq_acc3,
        s_s,
        wave_s_off,
        2048usize,
        dq,
        q_head_base,
        q_tok_stride,
        wave_row_base,
        32usize,
        t,
        inv_do_scale,
        tx,
        is_wave64,
        use_plane_sync,
    );
}

/// F16 WMMA (`cmma` 16x16x16 -> FP32) document-causal GQA backward for `dQ` (`HD = 64`).
/// Launch: `CubeDim::new_2d(plane_x, 4)` (4 waves, portable across Wave32 and Wave64),
/// `BQ = 64`, `BK = 32`.
/// Shared memory: `s_kv[4096]` (8 KiB) + `s_ds[2048]` (4 KiB) + `s_s[2048]` (8 KiB)
/// = 20,480 B (20.0 KiB).
#[allow(clippy::manual_div_ceil, clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn flash_gqa_bwd_dq_cmma_kernel(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    do_: &Tensor<f32>,
    lse_delta: &Tensor<f32>,
    head_do_amax: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    dq: &mut Tensor<f32>,
    b: usize,
    h: usize,
    kv: usize,
    t: usize,
    groups: usize,
    #[comptime] use_plane_sync: bool,
    #[comptime] bshd: bool,
) {
    let num_q_blocks = (t + 63usize) / 64usize;
    let total_jobs = b * h * num_q_blocks;
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= total_jobs {
        terminate!();
    }

    let q_blk = job % num_q_blocks;
    let bh = job / num_q_blocks;
    let h_idx = bh % h;
    let b_idx = bh / h;
    let kv_idx = h_idx / groups;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let q_lo = q_blk * 64usize;
    let mut q_hi = q_lo + 63usize;
    if q_hi >= t {
        q_hi = t - 1usize;
    }

    let doc_base = b_idx * t;
    let q_doc_min = doc_id[doc_base + q_lo];
    let q_doc_max = doc_id[doc_base + q_hi];
    let q_head_base = if comptime![bshd] {
        (b_idx * t * h + h_idx) * 64usize
    } else {
        bh * t * 64usize
    };
    let kv_head_base = if comptime![bshd] {
        (b_idx * t * kv + kv_idx) * 64usize
    } else {
        (b_idx * kv + kv_idx) * t * 64usize
    };
    let q_tok_stride = if comptime![bshd] {
        h * 64usize
    } else {
        rt_usize(64usize)
    };
    let kv_tok_stride = if comptime![bshd] {
        kv * 64usize
    } else {
        rt_usize(64usize)
    };

    let mut s_kv = Shared::<[f16]>::new_slice(4096usize);
    let mut s_ds = Shared::<[f16]>::new_slice(2048usize);
    let mut s_s = Shared::<[f32]>::new_slice(2048usize);

    let wave64 = PLANE_DIM >= 64u32 && CUBE_DIM_X == 64u32;
    if wave64 {
        flash_gqa_bwd_dq_cmma_body(
            q,
            k,
            v,
            do_,
            lse_delta,
            head_do_amax,
            doc_id,
            dq,
            s_kv.as_mut_slice(),
            s_ds.as_mut_slice(),
            s_s.as_mut_slice(),
            bh,
            t,
            q_lo,
            q_hi,
            doc_base,
            q_doc_min,
            q_doc_max,
            q_head_base,
            kv_head_base,
            q_tok_stride,
            kv_tok_stride,
            tx,
            ty,
            true,
            use_plane_sync,
        );
    } else {
        flash_gqa_bwd_dq_cmma_body(
            q,
            k,
            v,
            do_,
            lse_delta,
            head_do_amax,
            doc_id,
            dq,
            s_kv.as_mut_slice(),
            s_ds.as_mut_slice(),
            s_s.as_mut_slice(),
            bh,
            t,
            q_lo,
            q_hi,
            doc_base,
            q_doc_min,
            q_doc_max,
            q_head_base,
            kv_head_base,
            q_tok_stride,
            kv_tok_stride,
            tx,
            ty,
            false,
            use_plane_sync,
        );
    }
}

/// Inner body for `flash_gqa_bwd_dkdv_cmma_kernel`.
/// Keeps all eight `16x16` FP32 CMMA accumulators (`dv_acc0..3`, `dk_acc0..3`) live in
/// registers across every `(q_tile, g)` iteration, stages `Q` and `dO` in a single HBM pass,
/// exits early when `doc_id[q_lo] > k_doc_max`, and uses only 2 `sync_cube()` barriers per
/// `(q_tile, g)` (down from 14).
#[allow(clippy::too_many_arguments)]
#[cube]
fn flash_gqa_bwd_dkdv_cmma_body(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    do_: &Tensor<f32>,
    lse_delta: &Tensor<f32>,
    head_do_amax: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    dk: &mut Tensor<f32>,
    dv: &mut Tensor<f32>,
    s_qd: &mut [f16],
    s_p: &mut [f16],
    s_ds: &mut [f16],
    s_s: &mut [f32],
    b_idx: usize,
    h: usize,
    kv_idx: usize,
    t: usize,
    groups: usize,
    k_lo: usize,
    k_hi: usize,
    doc_base: usize,
    k_doc_min: i32,
    k_doc_max: i32,
    kv_head_base: usize,
    q_tok_stride: usize,
    kv_tok_stride: usize,
    tx: usize,
    ty: usize,
    #[comptime] is_wave64: bool,
    #[comptime] use_plane_sync: bool,
    #[comptime] bshd: bool,
) {
    let active_lane = if comptime![is_wave64] {
        tx < 64usize
    } else {
        tx < 32usize
    };
    let tx_eff = if comptime![is_wave64] {
        tx
    } else {
        tx % 32usize
    };
    let r_loc = tx_eff % 16usize;
    let c_chunk = tx_eff / 16usize;
    let q_col_off = if comptime![is_wave64] {
        c_chunk * 8usize
    } else {
        c_chunk * 16usize
    };
    let wave_s_off = ty * 512usize;
    let row_s_base = wave_s_off + r_loc * 32usize + q_col_off;

    let k_single_doc = k_doc_min == k_doc_max;
    let k_row = k_lo + ty * 16usize + r_loc;
    let k_row_c = if k_row < t { k_row } else { t - 1usize };
    let k_doc = doc_id[doc_base + k_row_c];
    let zero_h = f16::cast_from(0.0f32);

    // Uniform KV-group scaling across all `groups` query heads sharing this KV head.
    let mut do_amax = f32::new(0.0_f32);
    let mut g_scan = 0usize;
    while g_scan < groups {
        let a = head_do_amax[b_idx * h + kv_idx * groups + g_scan];
        if a > do_amax {
            do_amax = a;
        }
        g_scan += 1usize;
    }
    let do_scale = if do_amax > 0.0f32 {
        16.0f32 / do_amax
    } else {
        0.0f32
    };
    let inv_do_scale = if do_amax > 0.0f32 {
        do_amax * 0.0625f32
    } else {
        0.0f32
    };

    // Stage owned K_scaled[32, 64] -> s_qd[0..2048] and V[32, 64] -> s_qd[2048..4096].
    if comptime![is_wave64] {
        #[unroll]
        for step in 0usize..16usize {
            let kk = step * 2usize + ty;
            let pos = k_lo + kk;
            let s_off = kk * 64usize;
            if pos < t {
                let g_off = kv_head_base + pos * kv_tok_stride;
                s_qd[s_off + tx] = f16::cast_from(k[g_off + tx] * 0.125f32);
                s_qd[2048usize + s_off + tx] = f16::cast_from(v[g_off + tx]);
            } else {
                s_qd[s_off + tx] = zero_h;
                s_qd[2048usize + s_off + tx] = zero_h;
            }
        }
    } else if active_lane {
        #[unroll]
        for step in 0usize..16usize {
            let kk = step * 2usize + ty;
            let pos = k_lo + kk;
            let s_off = kk * 64usize;
            if pos < t {
                let g_off = kv_head_base + pos * kv_tok_stride;
                s_qd[s_off + tx_eff] = f16::cast_from(k[g_off + tx_eff] * 0.125f32);
                s_qd[s_off + tx_eff + 32usize] =
                    f16::cast_from(k[g_off + tx_eff + 32usize] * 0.125f32);
                s_qd[2048usize + s_off + tx_eff] = f16::cast_from(v[g_off + tx_eff]);
                s_qd[2048usize + s_off + tx_eff + 32usize] =
                    f16::cast_from(v[g_off + tx_eff + 32usize]);
            } else {
                s_qd[s_off + tx_eff] = zero_h;
                s_qd[s_off + tx_eff + 32usize] = zero_h;
                s_qd[2048usize + s_off + tx_eff] = zero_h;
                s_qd[2048usize + s_off + tx_eff + 32usize] = zero_h;
            }
        }
    }
    sync_cube();

    let k_wave_off = ty * 1024usize;
    let kf0 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_qd.slice(k_wave_off, 4096usize),
        64u32,
    );
    let kf1 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_qd.slice(k_wave_off + 16usize, 4096usize),
        64u32,
    );
    let kf2 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_qd.slice(k_wave_off + 32usize, 4096usize),
        64u32,
    );
    let kf3 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_qd.slice(k_wave_off + 48usize, 4096usize),
        64u32,
    );

    let v_wave_off = 2048usize + k_wave_off;
    let vf0 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_qd.slice(v_wave_off, 4096usize),
        64u32,
    );
    let vf1 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_qd.slice(v_wave_off + 16usize, 4096usize),
        64u32,
    );
    let vf2 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_qd.slice(v_wave_off + 32usize, 4096usize),
        64u32,
    );
    let vf3 = cmma::Matrix::<f16>::from_slice(
        cmma::MatrixIdent::A,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::RowMajor,
        s_qd.slice(v_wave_off + 48usize, 4096usize),
        64u32,
    );
    sync_cube();

    // Persistent register-resident dV[16, 64] and dK[16, 64] CMMA accumulators.
    let dv_acc0 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let dv_acc1 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let dv_acc2 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let dv_acc3 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let dk_acc0 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let dk_acc1 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let dk_acc2 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let dk_acc3 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );

    let mut st_reg = if comptime![is_wave64] {
        Array::<f32>::new(8usize)
    } else {
        Array::<f32>::new(16usize)
    };

    let mut q_lo = k_lo;
    let mut keep_going = true;
    while q_lo < t && keep_going {
        let q_doc_min = doc_id[doc_base + q_lo];
        if q_doc_min > k_doc_max {
            keep_going = false;
        } else {
            let mut q_hi = q_lo + 31usize;
            if q_hi >= t {
                q_hi = t - 1usize;
            }
            let full_q = q_lo + 31usize < t;
            let q_doc_max = doc_id[doc_base + q_hi];
            let is_interior = k_hi <= q_lo
                && full_q
                && k_single_doc
                && q_doc_min == k_doc_min
                && q_doc_max == k_doc_min;

            let mut g = 0usize;
            while g < groups {
                let h_idx = kv_idx * groups + g;
                let bh = b_idx * h + h_idx;
                let q_head_base = if comptime![bshd] {
                    (b_idx * t * h + h_idx) * 64usize
                } else {
                    bh * t * 64usize
                };

                // Single-pass HBM stage of Q[32, 64] -> s_qd[0..2048] and
                // dO_scaled[32, 64] -> s_qd[2048..4096].
                if comptime![is_wave64] {
                    if full_q {
                        #[unroll]
                        for step in 0usize..16usize {
                            let qq = step * 2usize + ty;
                            let q_off = q_head_base + (q_lo + qq) * q_tok_stride;
                            let s_off = qq * 64usize;
                            s_qd[s_off + tx] = f16::cast_from(q[q_off + tx]);
                            s_qd[2048usize + s_off + tx] =
                                f16::cast_from(do_[q_off + tx] * do_scale);
                        }
                    } else {
                        #[unroll]
                        for step in 0usize..16usize {
                            let qq = step * 2usize + ty;
                            let q_pos = q_lo + qq;
                            let s_off = qq * 64usize;
                            if q_pos < t {
                                let q_off = q_head_base + q_pos * q_tok_stride;
                                s_qd[s_off + tx] = f16::cast_from(q[q_off + tx]);
                                s_qd[2048usize + s_off + tx] =
                                    f16::cast_from(do_[q_off + tx] * do_scale);
                            } else {
                                s_qd[s_off + tx] = zero_h;
                                s_qd[2048usize + s_off + tx] = zero_h;
                            }
                        }
                    }
                } else if active_lane {
                    if full_q {
                        #[unroll]
                        for step in 0usize..16usize {
                            let qq = step * 2usize + ty;
                            let q_off = q_head_base + (q_lo + qq) * q_tok_stride;
                            let s_off = qq * 64usize;
                            s_qd[s_off + tx_eff] = f16::cast_from(q[q_off + tx_eff]);
                            s_qd[s_off + tx_eff + 32usize] =
                                f16::cast_from(q[q_off + tx_eff + 32usize]);
                            s_qd[2048usize + s_off + tx_eff] =
                                f16::cast_from(do_[q_off + tx_eff] * do_scale);
                            s_qd[2048usize + s_off + tx_eff + 32usize] =
                                f16::cast_from(do_[q_off + tx_eff + 32usize] * do_scale);
                        }
                    } else {
                        #[unroll]
                        for step in 0usize..16usize {
                            let qq = step * 2usize + ty;
                            let q_pos = q_lo + qq;
                            let s_off = qq * 64usize;
                            if q_pos < t {
                                let q_off = q_head_base + q_pos * q_tok_stride;
                                s_qd[s_off + tx_eff] = f16::cast_from(q[q_off + tx_eff]);
                                s_qd[s_off + tx_eff + 32usize] =
                                    f16::cast_from(q[q_off + tx_eff + 32usize]);
                                s_qd[2048usize + s_off + tx_eff] =
                                    f16::cast_from(do_[q_off + tx_eff] * do_scale);
                                s_qd[2048usize + s_off + tx_eff + 32usize] =
                                    f16::cast_from(do_[q_off + tx_eff + 32usize] * do_scale);
                            } else {
                                s_qd[s_off + tx_eff] = zero_h;
                                s_qd[s_off + tx_eff + 32usize] = zero_h;
                                s_qd[2048usize + s_off + tx_eff] = zero_h;
                                s_qd[2048usize + s_off + tx_eff + 32usize] = zero_h;
                            }
                        }
                    }
                }
                // Workgroup barrier #1: Q and dO_scaled visible across both waves.
                sync_cube();

                // S^T[16, 32] = K_scaled[16, 64] @ Q^T[64, 32] -> wave-private s_s.
                if active_lane {
                    let st_acc0 = cmma::Matrix::<f32>::from_value(
                        cmma::MatrixIdent::Accumulator,
                        16usize,
                        16usize,
                        16usize,
                        cmma::MatrixLayout::Undefined,
                        0.0f32,
                    );
                    let st_acc1 = cmma::Matrix::<f32>::from_value(
                        cmma::MatrixIdent::Accumulator,
                        16usize,
                        16usize,
                        16usize,
                        cmma::MatrixLayout::Undefined,
                        0.0f32,
                    );
                    cmma_abt_16x32_hd64_acc(
                        &kf0, &kf1, &kf2, &kf3, &*s_qd, 0usize, 4096usize, &st_acc0, &st_acc1,
                    );
                    cmma_store_16x32(&st_acc0, &st_acc1, s_s, wave_s_off, 1024usize);
                }
                // Subgroup barrier #1: S^T visible in s_s.
                sync_wave(use_plane_sync);

                if comptime![is_wave64] {
                    #[unroll]
                    for jj in 0usize..8usize {
                        st_reg[jj] = s_s[row_s_base + jj];
                    }
                } else if active_lane {
                    #[unroll]
                    for jj in 0usize..16usize {
                        st_reg[jj] = s_s[row_s_base + jj];
                    }
                }

                // Compute dP^T_scaled = V[16, 64] @ dO_scaled^T[64, 32] in registers before
                // syncing s_s so all 8 WMMAs overlap with the st_reg LDS reads above.
                let dp_acc0 = cmma::Matrix::<f32>::from_value(
                    cmma::MatrixIdent::Accumulator,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::Undefined,
                    0.0f32,
                );
                let dp_acc1 = cmma::Matrix::<f32>::from_value(
                    cmma::MatrixIdent::Accumulator,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::Undefined,
                    0.0f32,
                );
                if active_lane {
                    cmma_abt_16x32_hd64_acc(
                        &vf0, &vf1, &vf2, &vf3, &*s_qd, 2048usize, 4096usize, &dp_acc0, &dp_acc1,
                    );
                }
                // Subgroup barrier #2: st_reg reads complete before dP^T overwrites s_s.
                sync_wave(use_plane_sync);
                if active_lane {
                    cmma_store_16x32(&dp_acc0, &dp_acc1, s_s, wave_s_off, 1024usize);
                }
                // Subgroup barrier #3: dP^T visible in s_s.
                sync_wave(use_plane_sync);

                // Compute P^T into s_p and (dS^T_scaled * 0.125) into s_ds in one pass.
                if is_interior {
                    if comptime![is_wave64] {
                        #[unroll]
                        for jj in 0usize..8usize {
                            let q_pos = q_lo + q_col_off + jj;
                            let ld_off = (bh * t + q_pos) * 2usize;
                            let lse_q = lse_delta[ld_off];
                            let del_q = lse_delta[ld_off + 1usize] * do_scale;
                            let p = (st_reg[jj] - lse_q).exp();
                            let dp = s_s[row_s_base + jj];
                            let ds = p * (dp - del_q) * 0.125f32;
                            s_p[row_s_base + jj] = f16::cast_from(p);
                            s_ds[row_s_base + jj] = f16::cast_from(ds);
                        }
                    } else if active_lane {
                        #[unroll]
                        for jj in 0usize..16usize {
                            let q_pos = q_lo + q_col_off + jj;
                            let ld_off = (bh * t + q_pos) * 2usize;
                            let lse_q = lse_delta[ld_off];
                            let del_q = lse_delta[ld_off + 1usize] * do_scale;
                            let p = (st_reg[jj] - lse_q).exp();
                            let dp = s_s[row_s_base + jj];
                            let ds = p * (dp - del_q) * 0.125f32;
                            s_p[row_s_base + jj] = f16::cast_from(p);
                            s_ds[row_s_base + jj] = f16::cast_from(ds);
                        }
                    }
                } else if comptime![is_wave64] {
                    #[unroll]
                    for jj in 0usize..8usize {
                        let q_pos = q_lo + q_col_off + jj;
                        let q_pos_c = if q_pos < t { q_pos } else { t - 1usize };
                        let legal = q_pos < t
                            && k_row < t
                            && k_row <= q_pos
                            && doc_id[doc_base + q_pos_c] == k_doc;
                        if legal {
                            let ld_off = (bh * t + q_pos_c) * 2usize;
                            let lse_q = lse_delta[ld_off];
                            let del_q = lse_delta[ld_off + 1usize] * do_scale;
                            let p = (st_reg[jj] - lse_q).exp();
                            let dp = s_s[row_s_base + jj];
                            let ds = p * (dp - del_q) * 0.125f32;
                            s_p[row_s_base + jj] = f16::cast_from(p);
                            s_ds[row_s_base + jj] = f16::cast_from(ds);
                        } else {
                            s_p[row_s_base + jj] = zero_h;
                            s_ds[row_s_base + jj] = zero_h;
                        }
                    }
                } else if active_lane {
                    #[unroll]
                    for jj in 0usize..16usize {
                        let q_pos = q_lo + q_col_off + jj;
                        let q_pos_c = if q_pos < t { q_pos } else { t - 1usize };
                        let legal = q_pos < t
                            && k_row < t
                            && k_row <= q_pos
                            && doc_id[doc_base + q_pos_c] == k_doc;
                        if legal {
                            let ld_off = (bh * t + q_pos_c) * 2usize;
                            let lse_q = lse_delta[ld_off];
                            let del_q = lse_delta[ld_off + 1usize] * do_scale;
                            let p = (st_reg[jj] - lse_q).exp();
                            let dp = s_s[row_s_base + jj];
                            let ds = p * (dp - del_q) * 0.125f32;
                            s_p[row_s_base + jj] = f16::cast_from(p);
                            s_ds[row_s_base + jj] = f16::cast_from(ds);
                        } else {
                            s_p[row_s_base + jj] = zero_h;
                            s_ds[row_s_base + jj] = zero_h;
                        }
                    }
                }
                // Subgroup barrier #4: s_p and s_ds ready for CMMA load.
                sync_wave(use_plane_sync);

                // Accumulate dV += P^T[16, 32] @ dO_scaled[32, 64] directly in CMMA registers
                // (zero LDS store, zero barriers).
                let pf0 = cmma::Matrix::<f16>::from_slice(
                    cmma::MatrixIdent::A,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                    s_p.slice(wave_s_off, 1024usize),
                    32u32,
                );
                let pf1 = cmma::Matrix::<f16>::from_slice(
                    cmma::MatrixIdent::A,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                    s_p.slice(wave_s_off + 16usize, 1024usize),
                    32u32,
                );
                if active_lane {
                    cmma_ab_16x64_k32_acc(
                        &pf0, &pf1, &*s_qd, 2048usize, 4096usize, &dv_acc0, &dv_acc1, &dv_acc2,
                        &dv_acc3,
                    );
                }

                // Accumulate dK += (dS^T_scaled * 0.125)[16, 32] @ Q[32, 64] directly in CMMA
                // registers (zero LDS store, zero barriers).
                let dsf0 = cmma::Matrix::<f16>::from_slice(
                    cmma::MatrixIdent::A,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                    s_ds.slice(wave_s_off, 1024usize),
                    32u32,
                );
                let dsf1 = cmma::Matrix::<f16>::from_slice(
                    cmma::MatrixIdent::A,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                    s_ds.slice(wave_s_off + 16usize, 1024usize),
                    32u32,
                );
                if active_lane {
                    cmma_ab_16x64_k32_acc(
                        &dsf0, &dsf1, &*s_qd, 0usize, 4096usize, &dk_acc0, &dk_acc1, &dk_acc2,
                        &dk_acc3,
                    );
                }
                // Workgroup barrier #2: both waves finished reading s_qd before next (q_tile, g).
                sync_cube();

                g += 1usize;
            }
            q_lo += 32usize;
        }
    }

    // Coalesced epilogue: store register-resident dV and dK accumulators once with unscaling.
    let wave_row_base = k_lo + ty * 16usize;
    epilogue_store_16x32_scaled(
        &dv_acc0,
        &dv_acc1,
        s_s,
        wave_s_off,
        1024usize,
        dv,
        kv_head_base,
        kv_tok_stride,
        wave_row_base,
        0usize,
        t,
        inv_do_scale,
        tx,
        is_wave64,
        use_plane_sync,
    );
    sync_wave(use_plane_sync);
    epilogue_store_16x32_scaled(
        &dv_acc2,
        &dv_acc3,
        s_s,
        wave_s_off,
        1024usize,
        dv,
        kv_head_base,
        kv_tok_stride,
        wave_row_base,
        32usize,
        t,
        inv_do_scale,
        tx,
        is_wave64,
        use_plane_sync,
    );
    sync_wave(use_plane_sync);
    epilogue_store_16x32_scaled(
        &dk_acc0,
        &dk_acc1,
        s_s,
        wave_s_off,
        1024usize,
        dk,
        kv_head_base,
        kv_tok_stride,
        wave_row_base,
        0usize,
        t,
        inv_do_scale,
        tx,
        is_wave64,
        use_plane_sync,
    );
    sync_wave(use_plane_sync);
    epilogue_store_16x32_scaled(
        &dk_acc2,
        &dk_acc3,
        s_s,
        wave_s_off,
        1024usize,
        dk,
        kv_head_base,
        kv_tok_stride,
        wave_row_base,
        32usize,
        t,
        inv_do_scale,
        tx,
        is_wave64,
        use_plane_sync,
    );
}

/// F16 WMMA (`cmma` 16x16x16 -> FP32) document-causal GQA backward for `dK` and `dV` (`HD = 64`).
/// Natively accumulates across all `groups = H / KV` query heads per KV head in persistent
/// CMMA FP32 registers with zero atomics and early loop exit once `doc_id[q_lo] > k_doc_max`.
/// Launch: `CubeDim::new_2d(plane_x, 2)` (2 waves, portable across Wave32 and Wave64),
/// `BK_OWN = 32`, `BQ_TILE = 32`.
/// Shared memory: `s_qd[4096]` (8 KiB) + `s_p[1024]` (2 KiB) + `s_ds[1024]` (2 KiB)
/// + `s_s[1024]` (4 KiB) = 16,384 B (exact 16.0 KiB -> 4 WGs/CU, 8 WGs/WGP on RDNA3).
#[allow(clippy::manual_div_ceil, clippy::too_many_arguments)]
#[cube(launch_unchecked)]
fn flash_gqa_bwd_dkdv_cmma_kernel(
    q: &Tensor<f32>,
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    do_: &Tensor<f32>,
    lse_delta: &Tensor<f32>,
    head_do_amax: &Tensor<f32>,
    doc_id: &Tensor<i32>,
    dk: &mut Tensor<f32>,
    dv: &mut Tensor<f32>,
    b: usize,
    h: usize,
    kv: usize,
    t: usize,
    groups: usize,
    #[comptime] use_plane_sync: bool,
    #[comptime] bshd: bool,
) {
    let num_k_blocks = (t + 31usize) / 32usize;
    let total_jobs = b * kv * num_k_blocks;
    let job = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if job >= total_jobs {
        terminate!();
    }

    let k_blk = job % num_k_blocks;
    let bkv = job / num_k_blocks;
    let kv_idx = bkv % kv;
    let b_idx = bkv / kv;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let k_lo = k_blk * 32usize;
    let mut k_hi = k_lo + 31usize;
    if k_hi >= t {
        k_hi = t - 1usize;
    }

    let doc_base = b_idx * t;
    let k_doc_min = doc_id[doc_base + k_lo];
    let k_doc_max = doc_id[doc_base + k_hi];
    let kv_head_base = if comptime![bshd] {
        (b_idx * t * kv + kv_idx) * 64usize
    } else {
        bkv * t * 64usize
    };
    let q_tok_stride = if comptime![bshd] {
        h * 64usize
    } else {
        rt_usize(64usize)
    };
    let kv_tok_stride = if comptime![bshd] {
        kv * 64usize
    } else {
        rt_usize(64usize)
    };

    let mut s_qd = Shared::<[f16]>::new_slice(4096usize);
    let mut s_p = Shared::<[f16]>::new_slice(1024usize);
    let mut s_ds = Shared::<[f16]>::new_slice(1024usize);
    let mut s_s = Shared::<[f32]>::new_slice(1024usize);

    let wave64 = PLANE_DIM >= 64u32 && CUBE_DIM_X == 64u32;
    if wave64 {
        flash_gqa_bwd_dkdv_cmma_body(
            q,
            k,
            v,
            do_,
            lse_delta,
            head_do_amax,
            doc_id,
            dk,
            dv,
            s_qd.as_mut_slice(),
            s_p.as_mut_slice(),
            s_ds.as_mut_slice(),
            s_s.as_mut_slice(),
            b_idx,
            h,
            kv_idx,
            t,
            groups,
            k_lo,
            k_hi,
            doc_base,
            k_doc_min,
            k_doc_max,
            kv_head_base,
            q_tok_stride,
            kv_tok_stride,
            tx,
            ty,
            true,
            use_plane_sync,
            bshd,
        );
    } else {
        flash_gqa_bwd_dkdv_cmma_body(
            q,
            k,
            v,
            do_,
            lse_delta,
            head_do_amax,
            doc_id,
            dk,
            dv,
            s_qd.as_mut_slice(),
            s_p.as_mut_slice(),
            s_ds.as_mut_slice(),
            s_s.as_mut_slice(),
            b_idx,
            h,
            kv_idx,
            t,
            groups,
            k_lo,
            k_hi,
            doc_base,
            k_doc_min,
            k_doc_max,
            kv_head_base,
            q_tok_stride,
            kv_tok_stride,
            tx,
            ty,
            false,
            use_plane_sync,
            bshd,
        );
    }
}

// ============================================================================
// Burn 0.22.1 Backend Extension, Fusion Metadata & Autodiff Boundary
// ============================================================================

fn flash_fwd_raw_meta(
    q: &TensorSpec,
    _k: &TensorSpec,
    _v: &TensorSpec,
    _doc_id: &TensorSpec,
    _use_f16: &bool,
    bshd: &bool,
) -> (TensorSpec, TensorSpec) {
    let b = q.shape[0];
    let (h, t) = if *bshd {
        (q.shape[2], q.shape[1])
    } else {
        (q.shape[1], q.shape[2])
    };
    (q.clone(), TensorSpec::new(Shape::new([b, h, t]), q.dtype))
}

#[allow(clippy::too_many_arguments)]
fn flash_bwd_meta(
    _do_: &TensorSpec,
    q: &TensorSpec,
    k: &TensorSpec,
    v: &TensorSpec,
    _out: &TensorSpec,
    _lse: &TensorSpec,
    _doc_id: &TensorSpec,
    _use_f16: &bool,
    _bshd: &bool,
) -> (TensorSpec, TensorSpec, TensorSpec) {
    (q.clone(), k.clone(), v.clone())
}

#[backend_extension(Cube, Fusion, Autodiff)]
trait KoraFlashGqaExt: Backend {
    #[fusion(dtype = q, shape = q)]
    fn flash_gqa_fwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        doc_id: IntTensor<Self>,
        use_f16: bool,
        bshd: bool,
    ) -> FloatTensor<Self>;
}

#[backend_extension(Cube, Fusion)]
trait KoraFlashGqaRawExt: Backend {
    #[fusion(meta = flash_fwd_raw_meta)]
    fn flash_gqa_fwd_raw(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        doc_id: IntTensor<Self>,
        use_f16: bool,
        bshd: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[allow(clippy::too_many_arguments)]
    #[fusion(meta = flash_bwd_meta)]
    fn flash_gqa_bwd(
        do_: FloatTensor<Self>,
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        out: FloatTensor<Self>,
        lse: FloatTensor<Self>,
        doc_id: IntTensor<Self>,
        use_f16: bool,
        bshd: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

#[derive(Debug)]
struct FlashGqaGrad;

impl<B: KoraFlashGqaRawExt> Backward<B, 3> for FlashGqaGrad {
    type State = (
        NodeId,
        NodeId,
        NodeId,
        FloatTensor<B>,
        FloatTensor<B>,
        IntTensor<B>,
        bool,
        bool,
    );

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        checkpointer: &mut Checkpointer,
    ) {
        let do_ = grads.consume::<B>(&ops.node);
        let (q_id, k_id, v_id, out, lse, doc_id, use_f16, bshd) = ops.state;
        let q = checkpointer.retrieve_node_output::<FloatTensor<B>>(q_id);
        let k = checkpointer.retrieve_node_output::<FloatTensor<B>>(k_id);
        let v = checkpointer.retrieve_node_output::<FloatTensor<B>>(v_id);
        let (dq, dk, dv) = B::flash_gqa_bwd(do_, q, k, v, out, lse, doc_id, use_f16, bshd);
        let [pq, pk, pv] = ops.parents;
        if let Some(node) = pq {
            grads.register::<B>(node.id, dq);
        }
        if let Some(node) = pk {
            grads.register::<B>(node.id, dk);
        }
        if let Some(node) = pv {
            grads.register::<B>(node.id, dv);
        }
    }
}

impl<B: KoraFlashGqaRawExt, C: CheckpointStrategy> KoraFlashGqaExt for Autodiff<B, C> {
    fn flash_gqa_fwd(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        doc_id: IntTensor<Self>,
        use_f16: bool,
        bshd: bool,
    ) -> FloatTensor<Self> {
        let prep = <FlashGqaGrad as Backward<B, 3>>::prepare::<C>(
            FlashGqaGrad,
            [q.node(), k.node(), v.node()],
        )
        .compute_bound()
        .stateful();
        match prep {
            OpsKind::Tracked(mut op) => {
                let q_id = op.checkpoint(&q);
                let k_id = op.checkpoint(&k);
                let v_id = op.checkpoint(&v);
                let (out, lse) = B::flash_gqa_fwd_raw(
                    q.into_primitive(),
                    k.into_primitive(),
                    v.into_primitive(),
                    doc_id.clone(),
                    use_f16,
                    bshd,
                );
                op.finish(
                    (q_id, k_id, v_id, out.clone(), lse, doc_id, use_f16, bshd),
                    out,
                )
            }
            OpsKind::UnTracked(op) => {
                let (out, _lse) = B::flash_gqa_fwd_raw(
                    q.into_primitive(),
                    k.into_primitive(),
                    v.into_primitive(),
                    doc_id,
                    use_f16,
                    bshd,
                );
                op.finish(out)
            }
        }
    }
}

impl KoraFlashGqaExt for CubeBackend {
    fn flash_gqa_fwd(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        doc_id: CubeTensor,
        use_f16: bool,
        bshd: bool,
    ) -> CubeTensor {
        <Self as KoraFlashGqaRawExt>::flash_gqa_fwd_raw(q, k, v, doc_id, use_f16, bshd).0
    }
}

impl KoraFlashGqaRawExt for CubeBackend {
    fn flash_gqa_fwd_raw(
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        doc_id: CubeTensor,
        use_f16: bool,
        bshd: bool,
    ) -> (CubeTensor, CubeTensor) {
        let q = into_contiguous(q);
        let k = into_contiguous(k);
        let v = into_contiguous(v);
        let doc_id = into_contiguous(doc_id);

        let (b, h, t, hd, kv, out_shape) = if bshd {
            let [b, t, h, hd] = q.meta.shape.dims::<4>();
            let [bk, tk, kv, hdk] = k.meta.shape.dims::<4>();
            let [bv, tv, kvv, hdv] = v.meta.shape.dims::<4>();
            assert_eq!(hd, HD, "flash_gqa_fwd_raw requires head_dim == 64");
            assert_eq!((bk, tk, hdk), (b, t, hd));
            assert_eq!((bv, tv, kvv, hdv), (b, t, kv, hd));
            (b, h, t, hd, kv, Shape::new([b, t, h, hd]))
        } else {
            let [b, h, t, hd] = q.meta.shape.dims::<4>();
            let [bk, kv, tk, hdk] = k.meta.shape.dims::<4>();
            let [bv, kvv, tv, hdv] = v.meta.shape.dims::<4>();
            assert_eq!(hd, HD, "flash_gqa_fwd_raw requires head_dim == 64");
            assert_eq!((bk, tk, hdk), (b, t, hd));
            assert_eq!((bv, kvv, tv, hdv), (b, kv, t, hd));
            (b, h, t, hd, kv, Shape::new([b, h, t, hd]))
        };
        let _ = hd;
        assert!(b >= 1 && t >= 1 && kv >= 1 && h >= kv && h.is_multiple_of(kv));
        assert_eq!(doc_id.meta.shape.dims::<1>(), [b * t]);
        assert_eq!(
            (q.dtype, k.dtype, v.dtype, doc_id.dtype),
            (DType::F32, DType::F32, DType::F32, DType::I32)
        );

        let groups = h / kv;
        let out = alloc_f32(&q, out_shape);
        let lse = alloc_f32(&q, Shape::new([b, h, t]));

        if use_f16 && supports_cmma_f16_f32(&q.client) {
            let plane_x = cmma_plane_dim(&q.client);
            let use_plane_sync = q.client.features().plane.contains(Plane::Sync);
            let jobs = b * h * t.div_ceil(64);
            // SAFETY: all buffers are contiguous F32/I32 with validated shapes, HD == 64,
            // Wave32/Wave64 plane support and 16x16x16 F16/F16/F32 CMMA verified via
            // `supports_cmma_f16_f32`.
            unsafe {
                flash_gqa_fwd_cmma_kernel::launch_unchecked(
                    &q.client,
                    grid_1d(jobs),
                    CubeDim::new_2d(plane_x, 4),
                    q.clone().into_tensor_arg(),
                    k.clone().into_tensor_arg(),
                    v.clone().into_tensor_arg(),
                    doc_id.clone().into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    lse.clone().into_tensor_arg(),
                    b,
                    h,
                    kv,
                    t,
                    groups,
                    use_plane_sync,
                    bshd,
                );
            }
        } else {
            let use_plane_ops = supports_plane_reduce32(&q.client);
            let jobs = b * h * t.div_ceil(32);
            // SAFETY: all buffers are contiguous F32/I32 with validated shapes and HD == 64.
            unsafe {
                flash_gqa_fwd_fp32_kernel::launch_unchecked(
                    &q.client,
                    grid_1d(jobs),
                    CubeDim::new_2d(32, 8),
                    q.clone().into_tensor_arg(),
                    k.clone().into_tensor_arg(),
                    v.clone().into_tensor_arg(),
                    doc_id.clone().into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    lse.clone().into_tensor_arg(),
                    b,
                    h,
                    kv,
                    t,
                    groups,
                    use_plane_ops,
                    bshd,
                );
            }
        }

        (out, lse)
    }

    fn flash_gqa_bwd(
        do_: CubeTensor,
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        out: CubeTensor,
        lse: CubeTensor,
        doc_id: CubeTensor,
        use_f16: bool,
        bshd: bool,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let do_ = into_contiguous(do_);
        let q = into_contiguous(q);
        let k = into_contiguous(k);
        let v = into_contiguous(v);
        let out = into_contiguous(out);
        let lse = into_contiguous(lse);
        let doc_id = into_contiguous(doc_id);

        let (b, h, t, kv, dq_shape, kv_shape) = if bshd {
            let [b, t, h, hd] = q.meta.shape.dims::<4>();
            let [bk, tk, kv, hdk] = k.meta.shape.dims::<4>();
            let [bv, tv, kvv, hdv] = v.meta.shape.dims::<4>();
            assert_eq!(hd, HD, "flash_gqa_bwd requires head_dim == 64");
            assert_eq!(do_.meta.shape.dims::<4>(), [b, t, h, hd]);
            assert_eq!(out.meta.shape.dims::<4>(), [b, t, h, hd]);
            assert_eq!((bk, tk, hdk), (b, t, hd));
            assert_eq!((bv, tv, kvv, hdv), (b, t, kv, hd));
            (
                b,
                h,
                t,
                kv,
                Shape::new([b, t, h, hd]),
                Shape::new([b, t, kv, hd]),
            )
        } else {
            let [b, h, t, hd] = q.meta.shape.dims::<4>();
            let [bk, kv, tk, hdk] = k.meta.shape.dims::<4>();
            let [bv, kvv, tv, hdv] = v.meta.shape.dims::<4>();
            assert_eq!(hd, HD, "flash_gqa_bwd requires head_dim == 64");
            assert_eq!(do_.meta.shape.dims::<4>(), [b, h, t, hd]);
            assert_eq!(out.meta.shape.dims::<4>(), [b, h, t, hd]);
            assert_eq!((bk, tk, hdk), (b, t, hd));
            assert_eq!((bv, kvv, tv, hdv), (b, kv, t, hd));
            (
                b,
                h,
                t,
                kv,
                Shape::new([b, h, t, hd]),
                Shape::new([b, kv, t, hd]),
            )
        };
        assert_eq!(lse.meta.shape.dims::<3>(), [b, h, t]);
        assert!(b >= 1 && t >= 1 && kv >= 1 && h >= kv && h.is_multiple_of(kv));
        assert_eq!(doc_id.meta.shape.dims::<1>(), [b * t]);
        assert_eq!(
            (
                do_.dtype,
                q.dtype,
                k.dtype,
                v.dtype,
                out.dtype,
                lse.dtype,
                doc_id.dtype
            ),
            (
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::F32,
                DType::I32
            )
        );

        let groups = h / kv;
        let num_t_blks = t.div_ceil(16);
        let total_heads = b * h;
        let prep_jobs = total_heads * num_t_blks;
        let lse_delta = alloc_f32(&q, Shape::new([b, h, t, 2]));
        let blk_do_amax = alloc_f32(&q, Shape::new([prep_jobs]));
        let dq = alloc_f32(&q, dq_shape);
        let dk = alloc_f32(&k, kv_shape.clone());
        let dv = alloc_f32(&v, kv_shape);

        let fast_prep_64 = supports_fast_prep_64(&q.client);
        let prep_dim = if fast_prep_64 {
            CubeDim::new_2d(64, 4)
        } else {
            CubeDim::new_2d(32, 8)
        };
        // SAFETY: contiguous F32 buffers with exact shapes; ordered launches on same client stream.
        unsafe {
            flash_gqa_bwd_prep_kernel::launch_unchecked(
                &q.client,
                grid_1d(prep_jobs),
                prep_dim,
                out.clone().into_tensor_arg(),
                do_.clone().into_tensor_arg(),
                lse.clone().into_tensor_arg(),
                lse_delta.clone().into_tensor_arg(),
                blk_do_amax.clone().into_tensor_arg(),
                b,
                h,
                t,
                fast_prep_64,
                bshd,
            );
        }

        if use_f16 && supports_cmma_f16_f32(&q.client) {
            let plane_x = cmma_plane_dim(&q.client);
            let use_plane_sync = q.client.features().plane.contains(Plane::Sync);
            let head_do_amax = if num_t_blks == 1 {
                blk_do_amax
            } else {
                let hmax = alloc_f32(&q, Shape::new([total_heads]));
                // SAFETY: contiguous F32 buffers with validated `[total_heads * num_t_blks]` and
                // `[total_heads]` shapes; `plane_x` validated by `supports_cmma_f16_f32`.
                unsafe {
                    flash_gqa_bwd_prep_reduce_kernel::launch_unchecked(
                        &q.client,
                        grid_1d(total_heads),
                        CubeDim::new_1d(plane_x),
                        blk_do_amax.into_tensor_arg(),
                        hmax.clone().into_tensor_arg(),
                        total_heads,
                        num_t_blks,
                    );
                }
                hmax
            };

            let dq_jobs = b * h * t.div_ceil(64);
            let dkdv_jobs = b * kv * t.div_ceil(32);
            // SAFETY: all buffers are contiguous F32/I32 with validated shapes, HD == 64,
            // Wave32/Wave64 plane support and 16x16x16 F16/F16/F32 CMMA verified via
            // `supports_cmma_f16_f32`.
            unsafe {
                flash_gqa_bwd_dq_cmma_kernel::launch_unchecked(
                    &q.client,
                    grid_1d(dq_jobs),
                    CubeDim::new_2d(plane_x, 4),
                    q.clone().into_tensor_arg(),
                    k.clone().into_tensor_arg(),
                    v.clone().into_tensor_arg(),
                    do_.clone().into_tensor_arg(),
                    lse_delta.clone().into_tensor_arg(),
                    head_do_amax.clone().into_tensor_arg(),
                    doc_id.clone().into_tensor_arg(),
                    dq.clone().into_tensor_arg(),
                    b,
                    h,
                    kv,
                    t,
                    groups,
                    use_plane_sync,
                    bshd,
                );
                flash_gqa_bwd_dkdv_cmma_kernel::launch_unchecked(
                    &q.client,
                    grid_1d(dkdv_jobs),
                    CubeDim::new_2d(plane_x, 2),
                    q.clone().into_tensor_arg(),
                    k.clone().into_tensor_arg(),
                    v.clone().into_tensor_arg(),
                    do_.clone().into_tensor_arg(),
                    lse_delta.clone().into_tensor_arg(),
                    head_do_amax.into_tensor_arg(),
                    doc_id.clone().into_tensor_arg(),
                    dk.clone().into_tensor_arg(),
                    dv.clone().into_tensor_arg(),
                    b,
                    h,
                    kv,
                    t,
                    groups,
                    use_plane_sync,
                    bshd,
                );
            }
        } else {
            let use_plane_ops = supports_plane_reduce32(&q.client);
            let dq_jobs = b * h * t.div_ceil(32);
            let dkdv_jobs = b * kv * t.div_ceil(16);
            // SAFETY: all buffers are contiguous F32/I32 with validated shapes and HD == 64.
            unsafe {
                flash_gqa_bwd_dq_fp32_kernel::launch_unchecked(
                    &q.client,
                    grid_1d(dq_jobs),
                    CubeDim::new_2d(32, 8),
                    q.clone().into_tensor_arg(),
                    k.clone().into_tensor_arg(),
                    v.clone().into_tensor_arg(),
                    do_.clone().into_tensor_arg(),
                    lse_delta.clone().into_tensor_arg(),
                    doc_id.clone().into_tensor_arg(),
                    dq.clone().into_tensor_arg(),
                    b,
                    h,
                    kv,
                    t,
                    groups,
                    use_plane_ops,
                    bshd,
                );
                flash_gqa_bwd_dkdv_fp32_kernel::launch_unchecked(
                    &q.client,
                    grid_1d(dkdv_jobs),
                    CubeDim::new_2d(32, 8),
                    q.clone().into_tensor_arg(),
                    k.clone().into_tensor_arg(),
                    v.clone().into_tensor_arg(),
                    do_.clone().into_tensor_arg(),
                    lse_delta.clone().into_tensor_arg(),
                    doc_id.clone().into_tensor_arg(),
                    dk.clone().into_tensor_arg(),
                    dv.clone().into_tensor_arg(),
                    b,
                    h,
                    kv,
                    t,
                    groups,
                    use_plane_ops,
                    bshd,
                );
            }
        }

        (dq, dk, dv)
    }
}

// ============================================================================
// Exact Reference Oracle & Public API
// ============================================================================

/// Exact Burn document-causal GQA attention oracle built directly from `doc_id [B * T]`.
/// Used both as the CPU/Flex reference in `verify_flash_gqa_parity` and as the fallback
/// when `head_dim != 64` or the active device is not a CubeCL GPU.
fn flash_gqa_reference(q: BT<4>, k: BT<4>, v: BT<4>, doc_id: &BT<1, Int>) -> BT<4> {
    let [b, h, t, hd] = q.dims();
    let [_, kv, _, _] = k.dims();
    let groups = h / kv;
    let scale = (hd as f32).powf(-0.5);
    let dev = q.device();

    let doc = doc_id.clone().reshape([b, t]);
    let doc_q = doc.clone().unsqueeze_dim::<3>(2); // [B, T, 1]
    let doc_k = doc.unsqueeze_dim::<3>(1); // [B, 1, T]
    let same_doc = doc_q.equal(doc_k); // [B, T, T]
    let pos = BT::<1, Int>::arange(0..t as i64, &dev);
    let causal = pos
        .clone()
        .reshape([1, 1, t])
        .lower_equal(pos.reshape([1, t, 1])); // [1, T, T]
    let legal = same_doc.bool_and(causal);
    let bias = BT::<3>::zeros([b, t, t], &dev)
        .mask_fill(legal.bool_not(), -1.0e9f32)
        .reshape([b, 1, 1, t, t]);

    let q_g = q.reshape([b, kv, groups, t, hd]);
    let k_g = k.unsqueeze_dim::<5>(2);
    let v_g = v.unsqueeze_dim::<5>(2);
    let scores = q_g.matmul(k_g.swap_dims(3, 4)) * scale;
    let probs = softmax(scores + bias, 4);
    probs.matmul(v_g).reshape([b, h, t, hd])
}

/// Fused document-causal GQA FlashAttention on CubeCL GPU backends.
///
/// - `q`: `[B, H, T, 64]` FP32 (already QK-RMSNormed and pRoPE-rotated)
/// - `k`: `[B, KV, T, 64]` FP32 (already QK-RMSNormed and pRoPE-rotated)
/// - `v`: `[B, KV, T, 64]` FP32 (already depth-value-mixed)
/// - `doc_id`: `[B * T]` `I32` monotonically non-decreasing per-batch document IDs
/// - `amp`: `AmpPrecision::F32` runs exact FP32 tiled FlashAttention;
///   `AmpPrecision::F16 | AmpPrecision::Bf16` dispatches the F16 WMMA (`cmma` 16x16x16 -> FP32)
///   path when supported by the GPU, falling back cleanly to the FP32 tiled kernel otherwise.
///
/// Falls back to exact Burn GQA attention on Flex CPU or when `head_dim != 64`.
pub fn flash_gqa_cube(
    q: BT<4>,
    k: BT<4>,
    v: BT<4>,
    doc_id: &BT<1, Int>,
    amp: AmpPrecision,
) -> BT<4> {
    let [b, h, t, hd] = q.dims();
    let [bk, kv, tk, hdk] = k.dims();
    let [bv, kvv, tv, hdv] = v.dims();
    assert_eq!((bk, tk, hdk), (b, t, hd));
    assert_eq!((bv, kvv, tv, hdv), (b, kv, t, hd));
    assert!(b >= 1 && t >= 1 && kv >= 1 && h >= kv && h.is_multiple_of(kv));
    assert_eq!(doc_id.dims(), [b * t]);

    let can_cube = hd == HD
        && q.dtype() == DType::F32
        && k.dtype() == DType::F32
        && v.dtype() == DType::F32
        && doc_id.dtype() == DType::I32
        && supports_flash_cube(&q.device());

    if !can_cube {
        return flash_gqa_reference(q, k, v, doc_id);
    }

    let use_f16 = amp != AmpPrecision::F32;
    let out = <Dispatch as KoraFlashGqaExt>::flash_gqa_fwd(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        doc_id.clone().into_dispatch(),
        use_f16,
        false,
    );
    BT::from_dispatch(out)
}

/// Fused document-causal GQA FlashAttention directly on native BSHD `[B, T, H, 64]` tensors.
///
/// - `q`: `[B, T, H, 64]` FP32 (contiguous, QK-RMSNormed and pRoPE-rotated)
/// - `k`: `[B, T, KV, 64]` FP32 (contiguous, QK-RMSNormed and pRoPE-rotated)
/// - `v`: `[B, T, KV, 64]` FP32 (contiguous, depth-value-mixed)
/// - `doc_id`: `[B * T]` `I32` monotonically non-decreasing per-batch document IDs
/// - `amp`: dispatches FP32 tiled or F16 WMMA (`cmma` 16x16x16 -> FP32) identically to
///   `flash_gqa_cube` with zero `swap_dims` transposes or `into_contiguous` copies.
///
/// Falls back to exact Burn GQA attention on Flex CPU or when `head_dim != 64`.
pub fn flash_gqa_bshd_cube(
    q: BT<4>,
    k: BT<4>,
    v: BT<4>,
    doc_id: &BT<1, Int>,
    amp: AmpPrecision,
) -> BT<4> {
    let [b, t, h, hd] = q.dims();
    let [bk, tk, kv, hdk] = k.dims();
    let [bv, tv, kvv, hdv] = v.dims();
    assert_eq!((bk, tk, hdk), (b, t, hd));
    assert_eq!((bv, tv, kvv, hdv), (b, t, kv, hd));
    assert!(b >= 1 && t >= 1 && kv >= 1 && h >= kv && h.is_multiple_of(kv));
    assert_eq!(doc_id.dims(), [b * t]);

    let can_cube = hd == HD
        && q.dtype() == DType::F32
        && k.dtype() == DType::F32
        && v.dtype() == DType::F32
        && doc_id.dtype() == DType::I32
        && supports_flash_cube(&q.device());

    if !can_cube {
        return flash_gqa_reference(
            q.swap_dims(1, 2),
            k.swap_dims(1, 2),
            v.swap_dims(1, 2),
            doc_id,
        )
        .swap_dims(1, 2);
    }

    let use_f16 = amp != AmpPrecision::F32;
    let out = <Dispatch as KoraFlashGqaExt>::flash_gqa_fwd(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        doc_id.clone().into_dispatch(),
        use_f16,
        true,
    );
    BT::from_dispatch(out)
}

/// Live GPU vs CPU-Flex parity verifier for `flash_gqa_cube` across both FP32 and F16 modes.
///
/// Checks forward `out` and backward `dq`, `dk`, `dv` on:
/// 1. Arena GQA (`B=2, H=4, KV=2, T=137, HD=64` -- non-multiple of tile size, multi-BOS),
/// 2. Flagship GQA (`B=1, H=12, KV=4, T=96, HD=64`, multi-BOS),
/// 3. Single-token diagonal edge case (`B=1, H=4, KV=2, T=1, HD=64`),
/// 4. Long-document interior fast-path + multi-doc (`B=2, H=4, KV=2, T=512, HD=64`:
///    batch 0 is a single 512-token document; batch 1 has packed multi-document boundaries).
pub fn verify_flash_gqa_parity(gpu: &Device) -> Result<(), String> {
    use burn::tensor::TensorData;

    if !supports_flash_cube(gpu) {
        return Err("verify_flash_gqa_parity requires a CubeCL GPU device (e.g. vulkan)".into());
    }
    let cpu = Device::flex().autodiff();
    let gpu_ad = gpu.clone().without_autodiff().autodiff();

    let make = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i.wrapping_mul(37).wrapping_add(seed * 131)) % 199) as f32 - 99.0) * 0.015)
            .collect()
    };

    let build_docs = |b: usize, t: usize, bos_positions: &[&[usize]]| -> Vec<i32> {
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
    };

    let check_vec = |name: &str,
                     actual: Vec<f32>,
                     reference: Vec<f32>,
                     atol: f32,
                     rtol: f32|
     -> Result<(f32, f32), String> {
        if actual.len() != reference.len() {
            return Err(format!(
                "{name}: len {} vs {}",
                actual.len(),
                reference.len()
            ));
        }
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        for (idx, (&va, &vr)) in actual.iter().zip(reference.iter()).enumerate() {
            if !va.is_finite() || !vr.is_finite() {
                return Err(format!("{name}[{idx}] non-finite: gpu={va} cpu={vr}"));
            }
            let diff = (va - vr).abs();
            let rel = diff / vr.abs().max(1.0);
            max_abs = max_abs.max(diff);
            max_rel = max_rel.max(rel);
            if diff > atol + rtol * vr.abs() {
                return Err(format!(
                    "{name}[{idx}] abs={diff:e} rel={rel:e} (gpu={va} cpu={vr})"
                ));
            }
        }
        Ok((max_abs, max_rel))
    };

    let arena_b0: &[usize] = &[0, 1, 19, 31, 32, 63, 64, 97, 128, 136];
    let arena_b1: &[usize] = &[0, 5, 50, 51, 100];
    let flagship_b0: &[usize] = &[0, 17, 33, 34, 65, 95];
    let single_b0: &[usize] = &[0];
    let long_single_b0: &[usize] = &[0];
    let long_multi_b1: &[usize] = &[0, 64, 193, 320, 447];

    type ParityCase<'a> = (&'a str, usize, usize, usize, usize, &'a [&'a [usize]]);
    let cases: [ParityCase<'_>; 4] = [
        ("arena_gqa_137", 2, 4, 2, 137, &[arena_b0, arena_b1]),
        ("flagship_gqa_96", 1, 12, 4, 96, &[flagship_b0]),
        ("single_tok_1", 1, 4, 2, 1, &[single_b0]),
        (
            "long_doc_512",
            2,
            4,
            2,
            512,
            &[long_single_b0, long_multi_b1],
        ),
    ];

    for (case_idx, &(label, b, h, kv, t, bos_lists)) in cases.iter().enumerate() {
        let docs = build_docs(b, t, bos_lists);
        let q_vals = make(b * h * t * HD, 10 + case_idx * 7);
        let k_vals = make(b * kv * t * HD, 11 + case_idx * 7);
        let v_vals = make(b * kv * t * HD, 12 + case_idx * 7);
        let do_vals = make(b * h * t * HD, 13 + case_idx * 7);

        // Exact Flex CPU FP32 oracle
        let doc_cpu = BT::<1, Int>::from_data(TensorData::new(docs.clone(), [b * t]), &cpu);
        let q_cpu =
            BT::<4>::from_data(TensorData::new(q_vals.clone(), [b, h, t, HD]), &cpu).require_grad();
        let k_cpu = BT::<4>::from_data(TensorData::new(k_vals.clone(), [b, kv, t, HD]), &cpu)
            .require_grad();
        let v_cpu = BT::<4>::from_data(TensorData::new(v_vals.clone(), [b, kv, t, HD]), &cpu)
            .require_grad();
        let out_cpu = flash_gqa_reference(q_cpu.clone(), k_cpu.clone(), v_cpu.clone(), &doc_cpu);
        let out_ref = out_cpu.clone().into_data().try_into_vec::<f32>().unwrap();
        let do_cpu = BT::<4>::from_data(TensorData::new(do_vals.clone(), [b, h, t, HD]), &cpu);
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

        let doc_gpu = BT::<1, Int>::from_data(TensorData::new(docs, [b * t]), &gpu_ad);
        let do_gpu = BT::<4>::from_data(TensorData::new(do_vals, [b, h, t, HD]), &gpu_ad);

        for (amp, atol_out, atol_kv, rtol) in [
            (AmpPrecision::F32, 2.0e-5f32, 5.0e-5f32, 2.0e-5f32),
            (AmpPrecision::F16, 3.0e-3f32, 3.0e-3f32, 3.0e-3f32),
        ] {
            let q_gpu = BT::<4>::from_data(TensorData::new(q_vals.clone(), [b, h, t, HD]), &gpu_ad)
                .require_grad();
            let k_gpu =
                BT::<4>::from_data(TensorData::new(k_vals.clone(), [b, kv, t, HD]), &gpu_ad)
                    .require_grad();
            let v_gpu =
                BT::<4>::from_data(TensorData::new(v_vals.clone(), [b, kv, t, HD]), &gpu_ad)
                    .require_grad();

            let out_gpu =
                flash_gqa_cube(q_gpu.clone(), k_gpu.clone(), v_gpu.clone(), &doc_gpu, amp);
            let out_actual = out_gpu.clone().into_data().try_into_vec::<f32>().unwrap();
            let g_gpu = (out_gpu * do_gpu.clone()).sum().backward();
            let dq_actual = q_gpu
                .grad(&g_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            let dk_actual = k_gpu
                .grad(&g_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            let dv_actual = v_gpu
                .grad(&g_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();

            let tag = format!("{label}.{}", amp.as_str());
            let (_, r_out) = check_vec(
                &format!("{tag}.out"),
                out_actual,
                out_ref.clone(),
                atol_out,
                rtol,
            )?;
            let (_, r_dq) = check_vec(
                &format!("{tag}.dq"),
                dq_actual,
                dq_ref.clone(),
                atol_out,
                rtol,
            )?;
            let (_, r_dk) = check_vec(
                &format!("{tag}.dk"),
                dk_actual,
                dk_ref.clone(),
                atol_kv,
                rtol,
            )?;
            let (_, r_dv) = check_vec(
                &format!("{tag}.dv"),
                dv_actual,
                dv_ref.clone(),
                atol_kv,
                rtol,
            )?;
            println!(
                "[PASS] flash_gqa {tag:<20} rel: out={r_out:.2e} dq={r_dq:.2e} dk={r_dk:.2e} dv={r_dv:.2e}"
            );
        }
    }

    // Native BSHD (`[B, T, H, 64]`) Vulkan <-> Flex parity checks
    type BshdParityCase<'a> = (
        &'a str,
        usize,
        usize,
        usize,
        usize,
        &'a [&'a [usize]],
        &'a [(AmpPrecision, f32, f32, f32)],
    );
    let bshd_f32_f16: &[(AmpPrecision, f32, f32, f32)] = &[
        (AmpPrecision::F32, 2.0e-5f32, 5.0e-5f32, 2.0e-5f32),
        (AmpPrecision::F16, 3.0e-3f32, 3.0e-3f32, 3.0e-3f32),
    ];
    let bshd_f16_only: &[(AmpPrecision, f32, f32, f32)] =
        &[(AmpPrecision::F16, 3.0e-3f32, 3.0e-3f32, 3.0e-3f32)];
    let bshd_cases: [BshdParityCase<'_>; 2] = [
        (
            "arena_bshd_137",
            2,
            4,
            2,
            137,
            &[arena_b0, arena_b1],
            bshd_f32_f16,
        ),
        (
            "long_doc_bshd_512",
            2,
            4,
            2,
            512,
            &[long_single_b0, long_multi_b1],
            bshd_f16_only,
        ),
    ];

    for (case_idx, &(label, b, h, kv, t, bos_lists, amp_specs)) in bshd_cases.iter().enumerate() {
        let docs = build_docs(b, t, bos_lists);
        let q_vals = make(b * t * h * HD, 50 + case_idx * 7);
        let k_vals = make(b * t * kv * HD, 51 + case_idx * 7);
        let v_vals = make(b * t * kv * HD, 52 + case_idx * 7);
        let do_vals = make(b * t * h * HD, 53 + case_idx * 7);

        let doc_cpu = BT::<1, Int>::from_data(TensorData::new(docs.clone(), [b * t]), &cpu);
        let q_cpu =
            BT::<4>::from_data(TensorData::new(q_vals.clone(), [b, t, h, HD]), &cpu).require_grad();
        let k_cpu = BT::<4>::from_data(TensorData::new(k_vals.clone(), [b, t, kv, HD]), &cpu)
            .require_grad();
        let v_cpu = BT::<4>::from_data(TensorData::new(v_vals.clone(), [b, t, kv, HD]), &cpu)
            .require_grad();
        let out_cpu = flash_gqa_bshd_cube(
            q_cpu.clone(),
            k_cpu.clone(),
            v_cpu.clone(),
            &doc_cpu,
            AmpPrecision::F32,
        );
        let out_ref = out_cpu.clone().into_data().try_into_vec::<f32>().unwrap();
        let do_cpu = BT::<4>::from_data(TensorData::new(do_vals.clone(), [b, t, h, HD]), &cpu);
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

        let doc_gpu = BT::<1, Int>::from_data(TensorData::new(docs, [b * t]), &gpu_ad);
        let do_gpu = BT::<4>::from_data(TensorData::new(do_vals, [b, t, h, HD]), &gpu_ad);

        for &(amp, atol_out, atol_kv, rtol) in amp_specs {
            let q_gpu = BT::<4>::from_data(TensorData::new(q_vals.clone(), [b, t, h, HD]), &gpu_ad)
                .require_grad();
            let k_gpu =
                BT::<4>::from_data(TensorData::new(k_vals.clone(), [b, t, kv, HD]), &gpu_ad)
                    .require_grad();
            let v_gpu =
                BT::<4>::from_data(TensorData::new(v_vals.clone(), [b, t, kv, HD]), &gpu_ad)
                    .require_grad();

            let out_gpu =
                flash_gqa_bshd_cube(q_gpu.clone(), k_gpu.clone(), v_gpu.clone(), &doc_gpu, amp);
            let out_actual = out_gpu.clone().into_data().try_into_vec::<f32>().unwrap();
            let g_gpu = (out_gpu * do_gpu.clone()).sum().backward();
            let dq_actual = q_gpu
                .grad(&g_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            let dk_actual = k_gpu
                .grad(&g_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            let dv_actual = v_gpu
                .grad(&g_gpu)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();

            let tag = format!("{label}.{}", amp.as_str());
            let (_, r_out) = check_vec(
                &format!("{tag}.out"),
                out_actual,
                out_ref.clone(),
                atol_out,
                rtol,
            )?;
            let (_, r_dq) = check_vec(
                &format!("{tag}.dq"),
                dq_actual,
                dq_ref.clone(),
                atol_out,
                rtol,
            )?;
            let (_, r_dk) = check_vec(
                &format!("{tag}.dk"),
                dk_actual,
                dk_ref.clone(),
                atol_kv,
                rtol,
            )?;
            let (_, r_dv) = check_vec(
                &format!("{tag}.dv"),
                dv_actual,
                dv_ref.clone(),
                atol_kv,
                rtol,
            )?;
            println!(
                "[PASS] flash_gqa {tag:<20} rel: out={r_out:.2e} dq={r_dq:.2e} dk={r_dk:.2e} dv={r_dv:.2e}"
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn flash_gqa_bshd_flex_fallback_matches_bhsd_forward_and_backward() {
        let dev = Device::flex().autodiff();
        let (b, h, kv, t) = (2usize, 4usize, 2usize, 37usize);
        let make = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 29 + seed * 97) % 173) as f32 - 86.0) * 0.015)
                .collect()
        };
        let mut docs = vec![0i32; b * t];
        for batch in 0..b {
            let mut cur = 0i32;
            for pos in 0..t {
                if pos == 0 || pos == 13 || pos == 29 {
                    cur += 1;
                }
                docs[batch * t + pos] = cur;
            }
        }
        let doc = BT::<1, Int>::from_data(TensorData::new(docs, [b * t]), &dev);
        let q_raw = BT::<4>::from_data(
            TensorData::new(make(b * t * h * HD, 1), [b, t, h, HD]),
            &dev,
        );
        let k_raw = BT::<4>::from_data(
            TensorData::new(make(b * t * kv * HD, 2), [b, t, kv, HD]),
            &dev,
        );
        let v_raw = BT::<4>::from_data(
            TensorData::new(make(b * t * kv * HD, 3), [b, t, kv, HD]),
            &dev,
        );
        let do_bshd = BT::<4>::from_data(
            TensorData::new(make(b * t * h * HD, 4), [b, t, h, HD]),
            &dev,
        );

        let q_bshd = q_raw.clone().require_grad();
        let k_bshd = k_raw.clone().require_grad();
        let v_bshd = v_raw.clone().require_grad();

        let q_bhsd = q_raw
            .without_autodiff()
            .swap_dims(1, 2)
            .autodiff()
            .require_grad();
        let k_bhsd = k_raw
            .without_autodiff()
            .swap_dims(1, 2)
            .autodiff()
            .require_grad();
        let v_bhsd = v_raw
            .without_autodiff()
            .swap_dims(1, 2)
            .autodiff()
            .require_grad();
        let do_bhsd = do_bshd.clone().swap_dims(1, 2);

        let out_bshd = flash_gqa_bshd_cube(
            q_bshd.clone(),
            k_bshd.clone(),
            v_bshd.clone(),
            &doc,
            AmpPrecision::F32,
        );
        let out_bhsd = flash_gqa_cube(
            q_bhsd.clone(),
            k_bhsd.clone(),
            v_bhsd.clone(),
            &doc,
            AmpPrecision::F32,
        );

        let g_bshd = (out_bshd.clone() * do_bshd).sum().backward();
        let g_bhsd = (out_bhsd.clone() * do_bhsd).sum().backward();

        let check = |name: &str, a: BT<4>, r: BT<4>| {
            let err = (a - r).abs().max().into_scalar::<f32>();
            assert!(err < 1e-6, "{name}: max err {err}");
        };
        check("out", out_bshd, out_bhsd.swap_dims(1, 2));
        check(
            "dq",
            q_bshd.grad(&g_bshd).unwrap(),
            q_bhsd.grad(&g_bhsd).unwrap().swap_dims(1, 2),
        );
        check(
            "dk",
            k_bshd.grad(&g_bshd).unwrap(),
            k_bhsd.grad(&g_bhsd).unwrap().swap_dims(1, 2),
        );
        check(
            "dv",
            v_bshd.grad(&g_bshd).unwrap(),
            v_bhsd.grad(&g_bhsd).unwrap().swap_dims(1, 2),
        );
    }
}
