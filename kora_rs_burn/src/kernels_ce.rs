//! Fused CubeCL 0.11.4 GPU kernel for chunked DualCopyDoc + ConfidenceGuard + Z-loss Copy-CE.
//!
//! Replaces ~35 intermediate Burn ops per vocabulary chunk (`gather`, `max_dim`, `sub`, `exp`,
//! `sum_dim`, `log`, `mul`, `scatter`, `cast`) with a single two-pass coalesced GPU kernel launch:
//! - Pass 1: 256-lane coalesced online `(max, sum_exp)` scan directly over `F32`/`F16`/`BF16`
//!   logits (with in-register `logit_scale` unscaling) + binary tree merge in shared memory.
//! - Scalar phase (lane 0): exact FP32 ConfidenceGuard, DualCopyDoc mixture NLL/gradients, base
//!   anchor, and z-loss, broadcasting Pass 2 coefficients through shared memory.
//! - Pass 2: coalesced `d_logits` write directly in target `FloatDType` (`F32`, `F16`, or `BF16`)
//!   with optional device-side `out_scale` fusion (zero host synchronization).
//!
//! Shared memory footprint is 2,080 bytes per workgroup (< 8 KiB) with zero floating-point
//! atomics and statically uniform `sync_cube()` barriers.

use burn::backend::fusion::custom::TensorSpec;
use burn::backend::ops::FloatTensorOps;
use burn::backend::wgpu::{CubeBackend, CubeTensor, into_contiguous};
use burn::backend::{
    Backend, Dispatch, DispatchDevice, backend_extension,
    tensor::{FloatTensor, IntTensor},
};
use burn::cubecl;
use burn::cubecl::ir::{FloatKind, IntKind, UIntKind};
use burn::cubecl::prelude::*;
use burn::tensor::{DType, Device, FloatDType, Int, Shape, Slice, Tensor as BT};

const CE_THREADS: u32 = 256;

/// Output bundle of [`fused_copy_ce_chunk_cube`] for a single `[C, V]` logits chunk.
pub struct FusedCopyCeChunkOut {
    /// `[C, V]` logit gradients written directly in `d_logits_dtype` (`F32`, `F16`, or `BF16`),
    /// scaled in-register by `out_scale[0]`.
    pub d_logits: BT<2>,
    /// `[C]` FP32 per-row `mix_nll * valid` (equals `base_row` when pointer is absent).
    pub mix_row: BT<1>,
    /// `[C]` FP32 per-row `base_nll * valid`.
    pub base_row: BT<1>,
    /// `[C]` FP32 per-row `lse^2 * z_loss * valid` (zero when `z_loss == 0.0`).
    pub z_row: BT<1>,
    /// `[C]` FP32 per-row unscaled `d_pre_gate` (zero when pointer is absent).
    pub d_gate: BT<1>,
    /// `[C]` FP32 per-row unscaled `d_target_mass` (zero when pointer is absent).
    pub d_mass: BT<1>,
    /// `[C]` FP32 per-row unscaled `d_pre_gate * guard` (zero when pointer is absent).
    pub d_guard_row: BT<1>,
}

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
fn float_dtype_to_elem_type(dtype: FloatDType) -> ElemType {
    match dtype {
        FloatDType::F64 => ElemType::Float(FloatKind::F64),
        FloatDType::F32 | FloatDType::Flex32 => ElemType::Float(FloatKind::F32),
        FloatDType::F16 => ElemType::Float(FloatKind::F16),
        FloatDType::BF16 => ElemType::Float(FloatKind::BF16),
    }
}

#[inline]
fn logits_dtype_to_elem_type(dtype: DType) -> ElemType {
    match dtype {
        DType::F32 | DType::Flex32 => ElemType::Float(FloatKind::F32),
        DType::F16 => ElemType::Float(FloatKind::F16),
        DType::BF16 => ElemType::Float(FloatKind::BF16),
        other => panic!(
            "fused_copy_ce_chunk_cube: unsupported logits dtype {other:?} (expected F32, F16, or BF16)"
        ),
    }
}

#[inline]
fn int_dtype_to_elem_type(dtype: DType) -> ElemType {
    match dtype {
        DType::I32 => ElemType::Int(IntKind::I32),
        DType::I64 => ElemType::Int(IntKind::I64),
        DType::I16 => ElemType::Int(IntKind::I16),
        DType::I8 => ElemType::Int(IntKind::I8),
        DType::U32 => ElemType::UInt(UIntKind::U32),
        DType::U64 => ElemType::UInt(UIntKind::U64),
        DType::U16 => ElemType::UInt(UIntKind::U16),
        DType::U8 => ElemType::UInt(UIntKind::U8),
        other => panic!("fused_copy_ce_chunk_cube: unsupported target index dtype {other:?}"),
    }
}

#[cube]
fn stable_log_sigmoid(x: f32) -> f32 {
    if x >= 0.0f32 {
        -(1.0f32 + (-x).exp()).ln()
    } else {
        x - (1.0f32 + x.exp()).ln()
    }
}

#[cube]
fn stable_sigmoid(x: f32) -> f32 {
    if x >= 0.0f32 {
        1.0f32 / (1.0f32 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0f32 + e)
    }
}

/// Fused base-only Copy-CE chunk kernel (6 storage buffers: 4 read-only, 2 read-write).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fused_copy_ce_base_kernel<L: Float, O: Float, I: Numeric>(
    logits: &Tensor<L>,
    y_safe: &Tensor<I>,
    valid: &Tensor<f32>,
    out_scale: &Tensor<f32>,
    d_logits: &mut Tensor<O>,
    row_stats: &mut Tensor<f32>,
    rows: usize,
    vocab: usize,
    z_loss: f32,
    logit_scale: f32,
    #[define(L, O, I)] _dtypes: [ElemType; 3],
) {
    let r = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if r >= rows {
        terminate!();
    }
    let tx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let row_base = r * vocab;
    let vc = valid[r];

    let mut sh_max = Shared::<[f32]>::new_slice(256usize);
    let mut sh_sum = Shared::<[f32]>::new_slice(256usize);
    let mut sh_params = Shared::<[f32]>::new_slice(8usize);

    // Pass 1: coalesced online (max, sum_exp) over [0..vocab). Ignored rows skip reads.
    let mut local_max = f32::new(0.0f32);
    let mut local_sum = f32::new(0.0f32);
    if vc != 0.0f32 {
        let mut v = tx;
        while v < vocab {
            let val = f32::cast_from(logits[row_base + v]) * logit_scale;
            if local_sum == 0.0f32 {
                local_max = val;
                local_sum = 1.0f32;
            } else if val > local_max {
                local_sum = local_sum * (local_max - val).exp() + 1.0f32;
                local_max = val;
            } else {
                local_sum += (val - local_max).exp();
            }
            v += stride;
        }
    }
    sh_max[tx] = local_max;
    sh_sum[tx] = local_sum;
    sync_cube();

    // Tree merge over 256 lanes.
    let mut step = 128usize;
    while step > 0usize {
        if tx < step {
            let ma = sh_max[tx];
            let sa = sh_sum[tx];
            let mb = sh_max[tx + step];
            let sb = sh_sum[tx + step];
            if sb != 0.0f32 {
                if sa == 0.0f32 {
                    sh_max[tx] = mb;
                    sh_sum[tx] = sb;
                } else if mb > ma {
                    sh_max[tx] = mb;
                    sh_sum[tx] = sa * (ma - mb).exp() + sb;
                } else {
                    sh_sum[tx] = sa + sb * (mb - ma).exp();
                }
            }
        }
        sync_cube();
        step /= 2usize;
    }

    // Scalar phase on lane 0; broadcast Pass 2 parameters through shared memory.
    if tx == 0usize {
        if vc == 0.0f32 {
            row_stats[r] = 0.0f32;
            row_stats[rows + r] = 0.0f32;
            row_stats[2usize * rows + r] = 0.0f32;
            row_stats[3usize * rows + r] = 0.0f32;
            row_stats[4usize * rows + r] = 0.0f32;
            row_stats[5usize * rows + r] = 0.0f32;
            sh_params[0usize] = 0.0f32;
            sh_params[1usize] = 0.0f32;
            sh_params[2usize] = 0.0f32;
        } else {
            let peak = sh_max[0usize];
            let sum_exp = sh_sum[0usize];
            let t_col = usize::cast_from(y_safe[r]);
            let target_logit = f32::cast_from(logits[row_base + t_col]) * logit_scale;
            let lse = peak + sum_exp.ln();
            let base_nll = lse - target_logit;
            let base_val = base_nll * vc;

            let w = vc;
            let mut z_val = f32::new(0.0f32);
            let mut d_lse = w;
            if z_loss > 0.0f32 {
                z_val = lse * lse * z_loss * vc;
                d_lse = w + vc * z_loss * (lse * 2.0f32);
            }

            row_stats[r] = base_val;
            row_stats[rows + r] = base_val;
            row_stats[2usize * rows + r] = z_val;
            row_stats[3usize * rows + r] = 0.0f32;
            row_stats[4usize * rows + r] = 0.0f32;
            row_stats[5usize * rows + r] = 0.0f32;

            let scale = out_scale[0usize];
            sh_params[0usize] = peak;
            sh_params[1usize] = (d_lse * scale) / sum_exp;
            sh_params[2usize] = w * scale;
        }
    }
    sync_cube();

    // Pass 2: coalesced d_logits write directly in target dtype O.
    if vc == 0.0f32 {
        let zero_out = O::new(0.0f32);
        let mut v0 = tx;
        while v0 < vocab {
            d_logits[row_base + v0] = zero_out;
            v0 += stride;
        }
    } else {
        let t_col = usize::cast_from(y_safe[r]);
        let peak_b = sh_params[0usize];
        let d_lse_inv_sum = sh_params[1usize];
        let w_scaled = sh_params[2usize];
        let mut v2 = tx;
        while v2 < vocab {
            let mut dl = (f32::cast_from(logits[row_base + v2]) * logit_scale - peak_b).exp()
                * d_lse_inv_sum;
            if v2 == t_col {
                dl -= w_scaled;
            }
            d_logits[row_base + v2] = O::cast_from(dl);
            v2 += stride;
        }
    }
}

/// Fused DualCopyDoc + ConfidenceGuard + Anchor + Z-loss Copy-CE chunk kernel (10 storage buffers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::manual_clamp)]
fn fused_copy_ce_ptr_kernel<L: Float, O: Float, I: Numeric>(
    logits: &Tensor<L>,
    y_safe: &Tensor<I>,
    valid: &Tensor<f32>,
    pre_gate: &Tensor<f32>,
    target_mass: &Tensor<f32>,
    enabled: &Tensor<f32>,
    guard_weight: &Tensor<f32>,
    out_scale: &Tensor<f32>,
    d_logits: &mut Tensor<O>,
    row_stats: &mut Tensor<f32>,
    rows: usize,
    vocab: usize,
    z_loss: f32,
    anchor_weight: f32,
    logit_scale: f32,
    #[define(L, O, I)] _dtypes: [ElemType; 3],
) {
    let r = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if r >= rows {
        terminate!();
    }
    let tx = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let row_base = r * vocab;
    let vc = valid[r];

    let mut sh_max = Shared::<[f32]>::new_slice(256usize);
    let mut sh_sum = Shared::<[f32]>::new_slice(256usize);
    let mut sh_params = Shared::<[f32]>::new_slice(8usize);

    // Pass 1: coalesced online (max, sum_exp) over [0..vocab). Ignored rows skip reads.
    let mut local_max = f32::new(0.0f32);
    let mut local_sum = f32::new(0.0f32);
    if vc != 0.0f32 {
        let mut v = tx;
        while v < vocab {
            let val = f32::cast_from(logits[row_base + v]) * logit_scale;
            if local_sum == 0.0f32 {
                local_max = val;
                local_sum = 1.0f32;
            } else if val > local_max {
                local_sum = local_sum * (local_max - val).exp() + 1.0f32;
                local_max = val;
            } else {
                local_sum += (val - local_max).exp();
            }
            v += stride;
        }
    }
    sh_max[tx] = local_max;
    sh_sum[tx] = local_sum;
    sync_cube();

    // Tree merge over 256 lanes.
    let mut step = 128usize;
    while step > 0usize {
        if tx < step {
            let ma = sh_max[tx];
            let sa = sh_sum[tx];
            let mb = sh_max[tx + step];
            let sb = sh_sum[tx + step];
            if sb != 0.0f32 {
                if sa == 0.0f32 {
                    sh_max[tx] = mb;
                    sh_sum[tx] = sb;
                } else if mb > ma {
                    sh_max[tx] = mb;
                    sh_sum[tx] = sa * (ma - mb).exp() + sb;
                } else {
                    sh_sum[tx] = sa + sb * (mb - ma).exp();
                }
            }
        }
        sync_cube();
        step /= 2usize;
    }

    // Scalar phase on lane 0: exact ConfidenceGuard + DualCopyDoc mixture NLL/grads + anchor + z_loss.
    if tx == 0usize {
        if vc == 0.0f32 {
            row_stats[r] = 0.0f32;
            row_stats[rows + r] = 0.0f32;
            row_stats[2usize * rows + r] = 0.0f32;
            row_stats[3usize * rows + r] = 0.0f32;
            row_stats[4usize * rows + r] = 0.0f32;
            row_stats[5usize * rows + r] = 0.0f32;
            sh_params[0usize] = 0.0f32;
            sh_params[1usize] = 0.0f32;
            sh_params[2usize] = 0.0f32;
        } else {
            let peak = sh_max[0usize];
            let sum_exp = sh_sum[0usize];
            let t_col = usize::cast_from(y_safe[r]);
            let target_logit = f32::cast_from(logits[row_base + t_col]) * logit_scale;
            let lse = peak + sum_exp.ln();
            let log_py = target_logit - lse;
            let base_nll = -log_py;

            let mut peak_logp = peak - lse;
            if peak_logp < -12.0f32 {
                peak_logp = -12.0f32;
            }
            if peak_logp > 0.0f32 {
                peak_logp = 0.0f32;
            }
            let guard = (peak_logp + 3.0f32) / 3.0f32;

            let en = enabled[r];
            let mut mix_nll = base_nll;
            let mut dg = f32::new(0.0f32);
            let mut dm = f32::new(0.0f32);
            let mut w = vc;

            if en != 0.0f32 {
                let g = pre_gate[r] + guard * guard_weight[0usize];
                let tm = target_mass[r];
                let off = 1.0f32 - en;
                let enabled_scale = vc * en;
                let log_base = stable_log_sigmoid(-g) + log_py;

                let mut enabled_nll = -log_base;
                let mut wb = enabled_scale;
                let mut wc = f32::new(0.0f32);
                if tm > 0.0f32 {
                    let safe_mass = if tm < 1.0e-30f32 { 1.0e-30f32 } else { tm };
                    let log_copy = stable_log_sigmoid(g) + safe_mass.ln();
                    let shift = if log_base >= log_copy {
                        log_base
                    } else {
                        log_copy
                    };
                    let eb = (log_base - shift).exp();
                    let ec = (log_copy - shift).exp();
                    let sum = eb + ec;
                    let combined = sum.ln() + shift;
                    enabled_nll = -combined;
                    let common = enabled_scale / sum;
                    wb = common * eb;
                    wc = common * ec;
                }

                mix_nll = enabled_nll * en + base_nll * off;
                dg = wb * stable_sigmoid(g) - wc * stable_sigmoid(-g);
                if tm >= 1.0e-30f32 {
                    dm = -wc / tm;
                }
                w = wb + vc * off;
            }

            if anchor_weight > 0.0f32 {
                w += vc * anchor_weight;
            }

            let mut z_val = f32::new(0.0f32);
            let mut d_lse = w;
            if z_loss > 0.0f32 {
                z_val = lse * lse * z_loss * vc;
                d_lse = w + vc * z_loss * (lse * 2.0f32);
            }

            row_stats[r] = mix_nll * vc;
            row_stats[rows + r] = base_nll * vc;
            row_stats[2usize * rows + r] = z_val;
            row_stats[3usize * rows + r] = dg;
            row_stats[4usize * rows + r] = dm;
            row_stats[5usize * rows + r] = dg * guard;

            let scale = out_scale[0usize];
            sh_params[0usize] = peak;
            sh_params[1usize] = (d_lse * scale) / sum_exp;
            sh_params[2usize] = w * scale;
        }
    }
    sync_cube();

    // Pass 2: coalesced d_logits write directly in target dtype O.
    if vc == 0.0f32 {
        let zero_out = O::new(0.0f32);
        let mut v0 = tx;
        while v0 < vocab {
            d_logits[row_base + v0] = zero_out;
            v0 += stride;
        }
    } else {
        let t_col = usize::cast_from(y_safe[r]);
        let peak_b = sh_params[0usize];
        let d_lse_inv_sum = sh_params[1usize];
        let w_scaled = sh_params[2usize];
        let mut v2 = tx;
        while v2 < vocab {
            let mut dl = (f32::cast_from(logits[row_base + v2]) * logit_scale - peak_b).exp()
                * d_lse_inv_sum;
            if v2 == t_col {
                dl -= w_scaled;
            }
            d_logits[row_base + v2] = O::cast_from(dl);
            v2 += stride;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn copy_ce_chunk_meta(
    logits: &TensorSpec,
    _y_safe: &TensorSpec,
    _valid: &TensorSpec,
    _pre_gate: &TensorSpec,
    _target_mass: &TensorSpec,
    _enabled: &TensorSpec,
    _guard_weight: &TensorSpec,
    _out_scale: &TensorSpec,
    _has_ptr: &bool,
    _z_loss: &f32,
    _anchor_weight: &f32,
    d_logits_dtype: &FloatDType,
    _logit_scale: &f32,
) -> (
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
    TensorSpec,
) {
    let rows = logits.shape[0];
    let dl = TensorSpec::new(logits.shape.clone(), DType::from(*d_logits_dtype));
    let row = TensorSpec::new(Shape::new([rows]), DType::F32);
    (
        dl,
        row.clone(),
        row.clone(),
        row.clone(),
        row.clone(),
        row.clone(),
        row,
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[backend_extension(Cube, Fusion)]
trait KoraCopyCeExt: Backend {
    #[fusion(meta = copy_ce_chunk_meta)]
    fn copy_ce_chunk(
        logits: FloatTensor<Self>,
        y_safe: IntTensor<Self>,
        valid: FloatTensor<Self>,
        pre_gate: FloatTensor<Self>,
        target_mass: FloatTensor<Self>,
        enabled: FloatTensor<Self>,
        guard_weight: FloatTensor<Self>,
        out_scale: FloatTensor<Self>,
        has_ptr: bool,
        z_loss: f32,
        anchor_weight: f32,
        d_logits_dtype: FloatDType,
        logit_scale: f32,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );
}

impl KoraCopyCeExt for CubeBackend {
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn copy_ce_chunk(
        logits: CubeTensor,
        y_safe: CubeTensor,
        valid: CubeTensor,
        pre_gate: CubeTensor,
        target_mass: CubeTensor,
        enabled: CubeTensor,
        guard_weight: CubeTensor,
        out_scale: CubeTensor,
        has_ptr: bool,
        z_loss: f32,
        anchor_weight: f32,
        d_logits_dtype: FloatDType,
        logit_scale: f32,
    ) -> (
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
        CubeTensor,
    ) {
        let logits = into_contiguous(logits);
        let y_safe = into_contiguous(y_safe);
        let valid = into_contiguous(valid);
        let out_scale = into_contiguous(out_scale);

        let [rows, vocab] = logits.meta.shape.dims::<2>();
        assert!(
            rows > 0 && vocab > 0,
            "fused_copy_ce_chunk_cube: logits must be non-empty"
        );
        assert!(
            rows.checked_mul(vocab)
                .is_some_and(|n| n <= u32::MAX as usize),
            "fused_copy_ce_chunk_cube: chunk element count exceeds 32-bit addressing"
        );
        debug_assert_eq!(y_safe.meta.shape.dims::<1>(), [rows]);
        debug_assert_eq!(valid.meta.shape.dims::<1>(), [rows]);
        debug_assert_eq!(out_scale.meta.shape.dims::<1>(), [1]);
        assert_eq!(
            (valid.dtype, out_scale.dtype),
            (DType::F32, DType::F32),
            "fused_copy_ce_chunk_cube: valid and out_scale must be F32"
        );

        let in_elem = logits_dtype_to_elem_type(logits.dtype);
        let out_elem = float_dtype_to_elem_type(d_logits_dtype);
        let idx_elem = int_dtype_to_elem_type(y_safe.dtype);

        let d_logits =
            CubeBackend::float_empty(Shape::new([rows, vocab]), &logits.device, d_logits_dtype);
        let row_stats =
            CubeBackend::float_empty(Shape::new([6 * rows]), &logits.device, FloatDType::F32);

        if has_ptr {
            let pre_gate = into_contiguous(pre_gate);
            let target_mass = into_contiguous(target_mass);
            let enabled = into_contiguous(enabled);
            let guard_weight = into_contiguous(guard_weight);
            debug_assert_eq!(pre_gate.meta.shape.dims::<1>(), [rows]);
            debug_assert_eq!(target_mass.meta.shape.dims::<1>(), [rows]);
            debug_assert_eq!(enabled.meta.shape.dims::<1>(), [rows]);
            debug_assert_eq!(guard_weight.meta.shape.dims::<1>(), [1]);
            assert_eq!(
                (
                    pre_gate.dtype,
                    target_mass.dtype,
                    enabled.dtype,
                    guard_weight.dtype,
                ),
                (DType::F32, DType::F32, DType::F32, DType::F32),
                "fused_copy_ce_chunk_cube: pointer inputs must be F32"
            );

            // SAFETY: all input/output buffers are contiguous with validated shapes and dtypes;
            // y_safe[r] is clamped to [0, vocab) on valid rows and never read on ignored rows.
            unsafe {
                fused_copy_ce_ptr_kernel::launch_unchecked(
                    &logits.client,
                    grid_1d(rows),
                    CubeDim::new_1d(CE_THREADS),
                    logits.clone().into_tensor_arg(),
                    y_safe.clone().into_tensor_arg(),
                    valid.clone().into_tensor_arg(),
                    pre_gate.clone().into_tensor_arg(),
                    target_mass.clone().into_tensor_arg(),
                    enabled.clone().into_tensor_arg(),
                    guard_weight.clone().into_tensor_arg(),
                    out_scale.clone().into_tensor_arg(),
                    d_logits.clone().into_tensor_arg(),
                    row_stats.clone().into_tensor_arg(),
                    rows,
                    vocab,
                    z_loss,
                    anchor_weight,
                    logit_scale,
                    [in_elem, out_elem, idx_elem],
                );
            }
        } else {
            // SAFETY: all input/output buffers are contiguous with validated shapes and dtypes;
            // y_safe[r] is clamped to [0, vocab) on valid rows and never read on ignored rows.
            unsafe {
                fused_copy_ce_base_kernel::launch_unchecked(
                    &logits.client,
                    grid_1d(rows),
                    CubeDim::new_1d(CE_THREADS),
                    logits.clone().into_tensor_arg(),
                    y_safe.clone().into_tensor_arg(),
                    valid.clone().into_tensor_arg(),
                    out_scale.clone().into_tensor_arg(),
                    d_logits.clone().into_tensor_arg(),
                    row_stats.clone().into_tensor_arg(),
                    rows,
                    vocab,
                    z_loss,
                    logit_scale,
                    [in_elem, out_elem, idx_elem],
                );
            }
        }

        // Zero-copy handle views whenever `rows * 4` matches device memory alignment (e.g. C=512, 1024).
        let extract_row = |slot: usize| -> CubeTensor {
            let start = (slot * rows) as isize;
            let end = ((slot + 1) * rows) as isize;
            CubeBackend::float_slice(row_stats.clone(), &[Slice::new(start, Some(end), 1)])
        };
        let mix_row = extract_row(0);
        let base_row = extract_row(1);
        let z_row = extract_row(2);
        let d_gate = extract_row(3);
        let d_mass = extract_row(4);
        let d_guard_row = extract_row(5);

        (
            d_logits,
            mix_row,
            base_row,
            z_row,
            d_gate,
            d_mass,
            d_guard_row,
        )
    }
}

/// Execute the fused Copy-CE chunk kernel on CubeCL GPU backends.
///
/// Accepts `logits` in `F32`, `F16`, or `BF16` (unit `logit_scale = 1.0`), computes exact FP32
/// online-softmax reductions, optional DualCopyDoc pointer gradients, and writes `d_logits`
/// directly in `d_logits_dtype` (`F32`, `F16`, or `BF16`) with in-register `out_scale` scaling
/// and zero GPU-to-CPU synchronization.
///
/// Pass `BT::ones([1], dev)` for `out_scale` on half-precision GEMM paths (unit-scale `d_logits`),
/// or the `[1]` FP32 `loss_scale / denom` tensor on the FP32 path.
#[allow(clippy::too_many_arguments)]
pub fn fused_copy_ce_chunk_cube(
    logits: BT<2>,
    y_safe: BT<1, Int>,
    valid: BT<1>,
    pre_gate: Option<BT<1>>,
    target_mass: Option<BT<1>>,
    enabled: Option<BT<1>>,
    guard_weight: Option<BT<1>>,
    z_loss: f32,
    anchor_weight: f32,
    d_logits_dtype: FloatDType,
    out_scale: BT<1>,
) -> FusedCopyCeChunkOut {
    fused_copy_ce_chunk_scaled_cube(
        logits,
        y_safe,
        valid,
        pre_gate,
        target_mass,
        enabled,
        guard_weight,
        z_loss,
        anchor_weight,
        d_logits_dtype,
        out_scale,
        1.0,
    )
}

/// Execute the fused Copy-CE chunk kernel on CubeCL GPU backends with direct `F32`/`F16`/`BF16`
/// input logits scaled in FP32 registers by `logit_scale` (e.g. `16.0` for `1/16`-prescaled
/// half-precision LM-head GEMM outputs, avoiding materializing a full FP32 `[C, V]` buffer).
#[allow(clippy::too_many_arguments)]
pub fn fused_copy_ce_chunk_scaled_cube(
    logits: BT<2>,
    y_safe: BT<1, Int>,
    valid: BT<1>,
    pre_gate: Option<BT<1>>,
    target_mass: Option<BT<1>>,
    enabled: Option<BT<1>>,
    guard_weight: Option<BT<1>>,
    z_loss: f32,
    anchor_weight: f32,
    d_logits_dtype: FloatDType,
    out_scale: BT<1>,
    logit_scale: f32,
) -> FusedCopyCeChunkOut {
    let logits = logits.without_autodiff();
    let y_safe = y_safe.without_autodiff();
    let valid = valid.without_autodiff();
    let out_scale = out_scale.without_autodiff();

    let (has_ptr, pg, tm, en, gw) = match (pre_gate, target_mass, enabled, guard_weight) {
        (Some(pg), Some(tm), Some(en), Some(gw)) => (
            true,
            pg.without_autodiff(),
            tm.without_autodiff(),
            en.without_autodiff(),
            gw.without_autodiff(),
        ),
        (None, None, None, None) => (
            false,
            valid.clone(),
            valid.clone(),
            valid.clone(),
            out_scale.clone(),
        ),
        _ => panic!(
            "fused_copy_ce_chunk_cube: pointer tensors (pre_gate, target_mass, enabled, guard_weight) must either all be Some or all be None"
        ),
    };

    let (d_logits, mix_row, base_row, z_row, d_gate, d_mass, d_guard_row) =
        <Dispatch as KoraCopyCeExt>::copy_ce_chunk(
            logits.into_dispatch(),
            y_safe.into_dispatch(),
            valid.into_dispatch(),
            pg.into_dispatch(),
            tm.into_dispatch(),
            en.into_dispatch(),
            gw.into_dispatch(),
            out_scale.into_dispatch(),
            has_ptr,
            z_loss,
            anchor_weight,
            d_logits_dtype,
            logit_scale,
        );

    FusedCopyCeChunkOut {
        d_logits: BT::from_dispatch(d_logits),
        mix_row: BT::from_dispatch(mix_row),
        base_row: BT::from_dispatch(base_row),
        z_row: BT::from_dispatch(z_row),
        d_gate: BT::from_dispatch(d_gate),
        d_mass: BT::from_dispatch(d_mass),
        d_guard_row: BT::from_dispatch(d_guard_row),
    }
}

#[allow(clippy::too_many_arguments)]
fn reference_copy_ce_chunk_flex(
    logits: BT<2>,
    y_safe: BT<1, Int>,
    valid: BT<1>,
    ptr: Option<(BT<1>, BT<1>, BT<1>, BT<1>)>,
    z_loss: f32,
    anchor_weight: f32,
    d_logits_dtype: FloatDType,
    out_scale: BT<1>,
) -> FusedCopyCeChunkOut {
    use burn::tensor::IndexingUpdateOp;
    use burn::tensor::activation::{log_sigmoid, sigmoid};

    let [rows, _vocab] = logits.dims();
    let dev = logits.device();
    let idx = y_safe.unsqueeze_dim::<2>(1);
    let ignored = valid.clone().equal_elem(0.0);

    let target = logits.clone().gather(1, idx.clone()).squeeze_dim::<1>(1);
    let peak_2d = logits.clone().max_dim(1);
    let exp_shifted = (logits - peak_2d.clone()).exp();
    let sum_exp = exp_shifted.clone().sum_dim(1).squeeze_dim::<1>(1);
    let peak = peak_2d.squeeze_dim::<1>(1);
    let lse = peak.clone() + sum_exp.clone().log();
    let log_py = target - lse.clone();
    let base_nll = log_py.clone().neg();
    let base_row = base_nll.clone() * valid.clone();

    let (mut w, mix_row, d_gate, d_mass, d_guard_row) = if let Some((pg, tm, en, gw)) = &ptr {
        let guard = ((peak - lse.clone()).clamp(-12.0, 0.0) + 3.0) / 3.0;
        let en = en.clone().mask_fill(ignored, 0.0);
        let disabled = en.clone().equal_elem(0.0);
        let g = (pg.clone() + guard.clone() * gw.clone()).mask_fill(disabled.clone(), 0.0);
        let tm = tm.clone().mask_fill(disabled, 0.0);
        let off = en.clone().neg() + 1.0;
        let has_mass = tm.clone().greater_elem(0.0).float();
        let no_mass = has_mass.clone().neg() + 1.0;
        let safe_mass = tm.clone().clamp_min(1e-30);
        let log_base = log_sigmoid(g.clone().neg()) + log_py;
        let log_copy = log_sigmoid(g.clone()) + safe_mass.clone().log();
        let shift = log_base.clone().max_pair(log_copy.clone());
        let eb = (log_base.clone() - shift.clone()).exp();
        let ec = (log_copy - shift.clone()).exp();
        let sum = eb.clone() + ec.clone();
        let combined = sum.clone().log() + shift;
        let enabled_nll = (combined * has_mass.clone() + log_base * no_mass.clone()).neg();
        let mix_nll = enabled_nll * en.clone() + base_nll * off.clone();
        let mix_row = mix_nll * valid.clone();

        let enabled_scale = valid.clone() * en;
        let common = enabled_scale.clone() * has_mass * sum.recip();
        let wb = common.clone() * eb + enabled_scale * no_mass;
        let wc = common * ec;
        let dg = wb.clone() * sigmoid(g.clone()) - wc.clone() * sigmoid(g.neg());
        let inv_mass = safe_mass.recip().mask_fill(tm.lower_elem(1e-30), 0.0);
        let dm = wc.neg() * inv_mass;
        let d_guard_row = dg.clone() * guard;
        let w = wb + valid.clone() * off;
        (w, mix_row, dg, dm, d_guard_row)
    } else {
        let zeros = BT::<1>::zeros([rows], &dev);
        (
            valid.clone(),
            base_row.clone(),
            zeros.clone(),
            zeros.clone(),
            zeros,
        )
    };

    if ptr.is_some() && anchor_weight > 0.0 {
        w = w + valid.clone() * anchor_weight;
    }

    let (z_row, d_lse) = if z_loss > 0.0 {
        let z_row = lse.clone().powf_scalar(2.0) * z_loss * valid.clone();
        let d_lse = w.clone() + valid * z_loss * (lse * 2.0);
        (z_row, d_lse)
    } else {
        (BT::<1>::zeros([rows], &dev), w.clone())
    };

    let d_logits_f32 = (exp_shifted * (d_lse * sum_exp.recip()).unsqueeze_dim::<2>(1)).scatter(
        1,
        idx,
        w.neg().unsqueeze_dim::<2>(1),
        IndexingUpdateOp::Add,
    ) * out_scale.reshape([1, 1]);

    let d_logits = if d_logits_dtype != FloatDType::F32 {
        d_logits_f32.cast(d_logits_dtype)
    } else {
        d_logits_f32
    };

    FusedCopyCeChunkOut {
        d_logits,
        mix_row,
        base_row,
        z_row,
        d_gate,
        d_mass,
        d_guard_row,
    }
}

/// Live GPU vs Flex CPU parity verifier for [`fused_copy_ce_chunk_cube`].
///
/// Validates:
/// 1. Base CE (`has_ptr = false`, `z_loss = 1e-4`, non-unit `out_scale`, ignored + extreme rows, `F32`).
/// 2. DualCopyDoc mixture CE (`has_ptr = true`, ignored/disabled/zero-mass/clamped-mass/tie/extreme-gate,
///    `anchor_weight = 0.12`, `z_loss = 1e-4`, non-unit `out_scale`, `F32`).
/// 3. DualCopyDoc mixture CE writing `d_logits` directly in `FloatDType::F16` (unit `out_scale`).
/// 4. Small-vocab (`V = 2 < 256`) exact equal-logit tie matrix (+ direct `FloatDType::BF16` if supported).
pub fn verify_copy_ce_cube_parity(device: &Device) -> Result<String, String> {
    use burn::tensor::TensorData;

    if !is_cube_device(device) {
        return Err("verify_copy_ce_cube_parity requires a CubeCL GPU device (e.g. vulkan)".into());
    }
    let gpu = device.clone().without_autodiff();
    let cpu = Device::flex();

    let check_vec = |name: &str,
                     got: Vec<f32>,
                     expected: Vec<f32>,
                     atol: f32,
                     rtol: f32|
     -> Result<f32, String> {
        if got.len() != expected.len() {
            return Err(format!("{name}: len {} vs {}", got.len(), expected.len()));
        }
        let mut mx_abs = 0.0f32;
        for (idx, (&a, &r)) in got.iter().zip(expected.iter()).enumerate() {
            if !a.is_finite() || !r.is_finite() {
                return Err(format!("{name}[{idx}] non-finite: gpu={a} cpu={r}"));
            }
            let diff = (a - r).abs();
            mx_abs = mx_abs.max(diff);
            if diff > atol + rtol * r.abs() {
                return Err(format!(
                    "{name}[{idx}] abs={diff:e} (gpu={a} cpu={r}, atol={atol:e}, rtol={rtol:e})"
                ));
            }
        }
        Ok(mx_abs)
    };

    let check_all_tol = |label: &str,
                         got: FusedCopyCeChunkOut,
                         expected: FusedCopyCeChunkOut,
                         expected_dtype: DType,
                         dl_atol: f32,
                         dl_rtol: f32,
                         row_atol: f32,
                         row_rtol: f32|
     -> Result<(f32, f32), String> {
        if got.d_logits.dtype() != expected_dtype {
            return Err(format!(
                "{label}.d_logits: dtype {:?} != expected {:?}",
                got.d_logits.dtype(),
                expected_dtype
            ));
        }
        let dl_got = if expected_dtype == DType::F32 {
            got.d_logits.into_data().try_into_vec::<f32>().unwrap()
        } else {
            got.d_logits
                .cast(FloatDType::F32)
                .into_data()
                .try_into_vec::<f32>()
                .unwrap()
        };
        let dl_ref = if expected_dtype == DType::F32 {
            expected.d_logits.into_data().try_into_vec::<f32>().unwrap()
        } else {
            expected
                .d_logits
                .cast(FloatDType::F32)
                .into_data()
                .try_into_vec::<f32>()
                .unwrap()
        };
        let dl_abs = check_vec(
            &format!("{label}.d_logits"),
            dl_got,
            dl_ref,
            dl_atol,
            dl_rtol,
        )?;

        let mut row_abs = 0.0f32;
        for (name, g, e) in [
            ("mix_row", got.mix_row, expected.mix_row),
            ("base_row", got.base_row, expected.base_row),
            ("z_row", got.z_row, expected.z_row),
            ("d_gate", got.d_gate, expected.d_gate),
            ("d_mass", got.d_mass, expected.d_mass),
            ("d_guard_row", got.d_guard_row, expected.d_guard_row),
        ] {
            let d = check_vec(
                &format!("{label}.{name}"),
                g.into_data().try_into_vec::<f32>().unwrap(),
                e.into_data().try_into_vec::<f32>().unwrap(),
                row_atol,
                row_rtol,
            )?;
            row_abs = row_abs.max(d);
        }
        Ok((dl_abs, row_abs))
    };

    let check_all = |label: &str,
                     got: FusedCopyCeChunkOut,
                     expected: FusedCopyCeChunkOut,
                     expected_dtype: DType,
                     dl_atol: f32,
                     dl_rtol: f32|
     -> Result<(f32, f32), String> {
        check_all_tol(
            label,
            got,
            expected,
            expected_dtype,
            dl_atol,
            dl_rtol,
            1e-5,
            1e-5,
        )
    };

    let make_logits = |rows: usize, vocab: usize, seed: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * vocab);
        for r in 0..rows {
            for v in 0..vocab {
                let h = (r.wrapping_mul(131) ^ v.wrapping_mul(37) ^ seed.wrapping_mul(17)) % 251;
                out.push((h as f32 - 125.0) * 0.04);
            }
        }
        out
    };

    // Case 1: Base CE (has_ptr = false, non-aligned C = 70, non-multiple-of-256 V = 521, F32).
    let (c1, v1) = (70usize, 521usize);
    let mut logits1 = make_logits(c1, v1, 1);
    let y1: Vec<i32> = (0..c1).map(|r| ((r * 29 + 7) % v1) as i32).collect();
    let mut valid1 = vec![1.0f32; c1];
    valid1[0] = 0.0;
    valid1[13] = 0.0;
    valid1[69] = 0.0;
    // Exercise extreme logit row beyond F16 range.
    logits1[5 * v1] = 65_536.0;
    for v in 1..v1 {
        logits1[5 * v1 + v] = 0.0;
    }
    let scale1 = vec![0.125f32];
    let got1 = fused_copy_ce_chunk_cube(
        BT::from_data(TensorData::new(logits1.clone(), [c1, v1]), &gpu),
        BT::<1, Int>::from_data(TensorData::new(y1.clone(), [c1]), &gpu),
        BT::from_data(TensorData::new(valid1.clone(), [c1]), &gpu),
        None,
        None,
        None,
        None,
        1e-4,
        0.12, // Must be ignored when has_ptr = false.
        FloatDType::F32,
        BT::from_data(TensorData::new(scale1.clone(), [1]), &gpu),
    );
    let ref1 = reference_copy_ce_chunk_flex(
        BT::from_data(TensorData::new(logits1, [c1, v1]), &cpu),
        BT::<1, Int>::from_data(TensorData::new(y1, [c1]), &cpu),
        BT::from_data(TensorData::new(valid1, [c1]), &cpu),
        None,
        1e-4,
        0.12,
        FloatDType::F32,
        BT::from_data(TensorData::new(scale1, [1]), &cpu),
    );
    let (base_dl_abs, base_row_abs) = check_all("base_f32", got1, ref1, DType::F32, 1e-5, 1e-5)?;

    // Case 2 & Case 3: DualCopyDoc mixture CE (aligned C = 64, V = 521) in F32 and direct F16.
    let (c2, v2) = (64usize, 521usize);
    let mut logits2 = make_logits(c2, v2, 2);
    let y2: Vec<i32> = (0..c2).map(|r| ((r * 41 + 3) % v2) as i32).collect();
    let mut valid2 = vec![1.0f32; c2];
    let mut pg2: Vec<f32> = (0..c2).map(|r| ((r as f32) - 32.0) * 0.15).collect();
    let mut tm2: Vec<f32> = (0..c2)
        .map(|r| 0.02 + 0.9 * (((r * 19 + 5) % 97) as f32 / 97.0))
        .collect();
    let mut en2 = vec![1.0f32; c2];
    let gw2 = vec![-0.35f32];

    // Explicit edge-case rows:
    valid2[0] = 0.0; // ignored row with active ptr fields
    valid2[31] = 0.0; // ignored row mid-chunk
    en2[1] = 0.0; // disabled pointer row with non-zero mass/gate
    en2[17] = 0.0;
    tm2[2] = 0.0; // enabled row with zero copy mass
    tm2[3] = 1e-31; // sub-threshold clamped mass (inv_mass must be 0.0)
    pg2[3] = 80.0; // large positive pre_gate
    pg2[4] = -80.0; // large negative pre_gate
    // Row 5: equal logits across full vocab to test tie/uniform softmax and peak-lse clamping.
    for v in 0..v2 {
        logits2[5 * v2 + v] = 0.0;
    }
    pg2[5] = 0.0;
    tm2[5] = 1.0 / (v2 as f32);

    let scale2_f32 = vec![2.5f32];
    let got2 = fused_copy_ce_chunk_cube(
        BT::from_data(TensorData::new(logits2.clone(), [c2, v2]), &gpu),
        BT::<1, Int>::from_data(TensorData::new(y2.clone(), [c2]), &gpu),
        BT::from_data(TensorData::new(valid2.clone(), [c2]), &gpu),
        Some(BT::from_data(TensorData::new(pg2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(tm2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(en2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(gw2.clone(), [1]), &gpu)),
        1e-4,
        0.12,
        FloatDType::F32,
        BT::from_data(TensorData::new(scale2_f32.clone(), [1]), &gpu),
    );
    let ref2 = reference_copy_ce_chunk_flex(
        BT::from_data(TensorData::new(logits2.clone(), [c2, v2]), &cpu),
        BT::<1, Int>::from_data(TensorData::new(y2.clone(), [c2]), &cpu),
        BT::from_data(TensorData::new(valid2.clone(), [c2]), &cpu),
        Some((
            BT::from_data(TensorData::new(pg2.clone(), [c2]), &cpu),
            BT::from_data(TensorData::new(tm2.clone(), [c2]), &cpu),
            BT::from_data(TensorData::new(en2.clone(), [c2]), &cpu),
            BT::from_data(TensorData::new(gw2.clone(), [1]), &cpu),
        )),
        1e-4,
        0.12,
        FloatDType::F32,
        BT::from_data(TensorData::new(scale2_f32, [1]), &cpu),
    );
    let (ptr_f32_dl_abs, ptr_f32_row_abs) =
        check_all("ptr_f32", got2, ref2, DType::F32, 1e-5, 1e-5)?;

    let scale2_half = vec![1.0f32];
    let got3 = fused_copy_ce_chunk_cube(
        BT::from_data(TensorData::new(logits2.clone(), [c2, v2]), &gpu),
        BT::<1, Int>::from_data(TensorData::new(y2.clone(), [c2]), &gpu),
        BT::from_data(TensorData::new(valid2.clone(), [c2]), &gpu),
        Some(BT::from_data(TensorData::new(pg2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(tm2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(en2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(gw2.clone(), [1]), &gpu)),
        1e-4,
        0.12,
        FloatDType::F16,
        BT::from_data(TensorData::new(scale2_half.clone(), [1]), &gpu),
    );
    let ref3 = reference_copy_ce_chunk_flex(
        BT::from_data(TensorData::new(logits2.clone(), [c2, v2]), &cpu),
        BT::<1, Int>::from_data(TensorData::new(y2.clone(), [c2]), &cpu),
        BT::from_data(TensorData::new(valid2.clone(), [c2]), &cpu),
        Some((
            BT::from_data(TensorData::new(pg2.clone(), [c2]), &cpu),
            BT::from_data(TensorData::new(tm2.clone(), [c2]), &cpu),
            BT::from_data(TensorData::new(en2.clone(), [c2]), &cpu),
            BT::from_data(TensorData::new(gw2.clone(), [1]), &cpu),
        )),
        1e-4,
        0.12,
        FloatDType::F16,
        BT::from_data(TensorData::new(scale2_half.clone(), [1]), &cpu),
    );
    let (ptr_f16_dl_abs, ptr_f16_row_abs) =
        check_all("ptr_f16", got3, ref3, DType::F16, 1.5e-3, 2e-3)?;

    // Case 4: Exact small-vocab (V = 2 < 256) tie / zero / disabled / clamped-mass matrix.
    let logits4 = vec![0.0f32; 4 * 2];
    let y4 = vec![1i32; 4];
    let valid4 = vec![1.0f32; 4];
    let pg4 = vec![0.0f32, 0.0, 0.0, 80.0];
    let tm4 = vec![0.5f32, 0.0, 0.5, 1e-31];
    let en4 = vec![1.0f32, 1.0, 0.0, 1.0];
    let gw4 = vec![0.0f32];
    let scale4 = vec![1.0f32];
    let got4 = fused_copy_ce_chunk_cube(
        BT::from_data(TensorData::new(logits4.clone(), [4, 2]), &gpu),
        BT::<1, Int>::from_data(TensorData::new(y4.clone(), [4]), &gpu),
        BT::from_data(TensorData::new(valid4.clone(), [4]), &gpu),
        Some(BT::from_data(TensorData::new(pg4.clone(), [4]), &gpu)),
        Some(BT::from_data(TensorData::new(tm4.clone(), [4]), &gpu)),
        Some(BT::from_data(TensorData::new(en4.clone(), [4]), &gpu)),
        Some(BT::from_data(TensorData::new(gw4.clone(), [1]), &gpu)),
        0.0,
        0.0,
        FloatDType::F32,
        BT::from_data(TensorData::new(scale4.clone(), [1]), &gpu),
    );
    let ref4 = reference_copy_ce_chunk_flex(
        BT::from_data(TensorData::new(logits4, [4, 2]), &cpu),
        BT::<1, Int>::from_data(TensorData::new(y4, [4]), &cpu),
        BT::from_data(TensorData::new(valid4, [4]), &cpu),
        Some((
            BT::from_data(TensorData::new(pg4, [4]), &cpu),
            BT::from_data(TensorData::new(tm4, [4]), &cpu),
            BT::from_data(TensorData::new(en4, [4]), &cpu),
            BT::from_data(TensorData::new(gw4, [1]), &cpu),
        )),
        0.0,
        0.0,
        FloatDType::F32,
        BT::from_data(TensorData::new(scale4, [1]), &cpu),
    );
    let (tie_dl_abs, tie_row_abs) = check_all("tie_v2_f32", got4, ref4, DType::F32, 1e-5, 1e-5)?;

    // Case 5: Direct F16-input logits + logit_scale = 16.0 vs F32-casted (logits_f16 * 16.0) (< 1e-6).
    let logits2_scaled: Vec<f32> = logits2.iter().map(|&v| v * 0.0625).collect();
    let logits2_f16_gpu =
        BT::<2>::from_data(TensorData::new(logits2_scaled, [c2, v2]), &gpu).cast(FloatDType::F16);
    let logits2_from_f16_gpu = logits2_f16_gpu.clone().cast(FloatDType::F32) * 16.0;

    let got_f16_in_base = fused_copy_ce_chunk_scaled_cube(
        logits2_f16_gpu.clone(),
        BT::<1, Int>::from_data(TensorData::new(y2.clone(), [c2]), &gpu),
        BT::from_data(TensorData::new(valid2.clone(), [c2]), &gpu),
        None,
        None,
        None,
        None,
        1e-4,
        0.12,
        FloatDType::F16,
        BT::from_data(TensorData::new(scale2_half.clone(), [1]), &gpu),
        16.0,
    );
    let ref_f16_in_base = fused_copy_ce_chunk_cube(
        logits2_from_f16_gpu.clone(),
        BT::<1, Int>::from_data(TensorData::new(y2.clone(), [c2]), &gpu),
        BT::from_data(TensorData::new(valid2.clone(), [c2]), &gpu),
        None,
        None,
        None,
        None,
        1e-4,
        0.12,
        FloatDType::F16,
        BT::from_data(TensorData::new(scale2_half.clone(), [1]), &gpu),
    );
    let (f16_in_base_dl, f16_in_base_row) = check_all_tol(
        "f16_in_base_x16",
        got_f16_in_base,
        ref_f16_in_base,
        DType::F16,
        1e-6,
        0.0,
        1e-6,
        0.0,
    )?;

    let got_f16_in_ptr = fused_copy_ce_chunk_scaled_cube(
        logits2_f16_gpu.clone(),
        BT::<1, Int>::from_data(TensorData::new(y2.clone(), [c2]), &gpu),
        BT::from_data(TensorData::new(valid2.clone(), [c2]), &gpu),
        Some(BT::from_data(TensorData::new(pg2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(tm2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(en2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(gw2.clone(), [1]), &gpu)),
        1e-4,
        0.12,
        FloatDType::F16,
        BT::from_data(TensorData::new(scale2_half.clone(), [1]), &gpu),
        16.0,
    );
    let ref_f16_in_ptr = fused_copy_ce_chunk_cube(
        logits2_from_f16_gpu.clone(),
        BT::<1, Int>::from_data(TensorData::new(y2.clone(), [c2]), &gpu),
        BT::from_data(TensorData::new(valid2.clone(), [c2]), &gpu),
        Some(BT::from_data(TensorData::new(pg2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(tm2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(en2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(gw2.clone(), [1]), &gpu)),
        1e-4,
        0.12,
        FloatDType::F16,
        BT::from_data(TensorData::new(scale2_half.clone(), [1]), &gpu),
    );
    let (f16_in_ptr_dl, f16_in_ptr_row) = check_all_tol(
        "f16_in_ptr_x16",
        got_f16_in_ptr,
        ref_f16_in_ptr,
        DType::F16,
        1e-6,
        0.0,
        1e-6,
        0.0,
    )?;

    let got_f16_in_f32dl = fused_copy_ce_chunk_scaled_cube(
        logits2_f16_gpu,
        BT::<1, Int>::from_data(TensorData::new(y2.clone(), [c2]), &gpu),
        BT::from_data(TensorData::new(valid2.clone(), [c2]), &gpu),
        Some(BT::from_data(TensorData::new(pg2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(tm2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(en2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(gw2.clone(), [1]), &gpu)),
        1e-4,
        0.12,
        FloatDType::F32,
        BT::from_data(TensorData::new(scale2_half.clone(), [1]), &gpu),
        16.0,
    );
    let ref_f16_in_f32dl = fused_copy_ce_chunk_cube(
        logits2_from_f16_gpu,
        BT::<1, Int>::from_data(TensorData::new(y2.clone(), [c2]), &gpu),
        BT::from_data(TensorData::new(valid2.clone(), [c2]), &gpu),
        Some(BT::from_data(TensorData::new(pg2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(tm2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(en2.clone(), [c2]), &gpu)),
        Some(BT::from_data(TensorData::new(gw2.clone(), [1]), &gpu)),
        1e-4,
        0.12,
        FloatDType::F32,
        BT::from_data(TensorData::new(scale2_half.clone(), [1]), &gpu),
    );
    let (f16_in_f32_dl, f16_in_f32_row) = check_all_tol(
        "f16_in_ptr_x16_f32dl",
        got_f16_in_f32dl,
        ref_f16_in_f32dl,
        DType::F32,
        1e-6,
        0.0,
        1e-6,
        0.0,
    )?;

    // Optional BF16 check when supported by the CubeCL device.
    let bf16_note = if gpu.supports_dtype(FloatDType::BF16) {
        let got_bf16 = fused_copy_ce_chunk_cube(
            BT::from_data(TensorData::new(logits2.clone(), [c2, v2]), &gpu),
            BT::<1, Int>::from_data(TensorData::new(y2.clone(), [c2]), &gpu),
            BT::from_data(TensorData::new(valid2.clone(), [c2]), &gpu),
            Some(BT::from_data(TensorData::new(pg2.clone(), [c2]), &gpu)),
            Some(BT::from_data(TensorData::new(tm2.clone(), [c2]), &gpu)),
            Some(BT::from_data(TensorData::new(en2.clone(), [c2]), &gpu)),
            Some(BT::from_data(TensorData::new(gw2.clone(), [1]), &gpu)),
            1e-4,
            0.12,
            FloatDType::BF16,
            BT::from_data(TensorData::new(scale2_half.clone(), [1]), &gpu),
        );
        let ref_bf16 = reference_copy_ce_chunk_flex(
            BT::from_data(TensorData::new(logits2.clone(), [c2, v2]), &cpu),
            BT::<1, Int>::from_data(TensorData::new(y2.clone(), [c2]), &cpu),
            BT::from_data(TensorData::new(valid2.clone(), [c2]), &cpu),
            Some((
                BT::from_data(TensorData::new(pg2.clone(), [c2]), &cpu),
                BT::from_data(TensorData::new(tm2.clone(), [c2]), &cpu),
                BT::from_data(TensorData::new(en2.clone(), [c2]), &cpu),
                BT::from_data(TensorData::new(gw2.clone(), [1]), &cpu),
            )),
            1e-4,
            0.12,
            FloatDType::BF16,
            BT::from_data(TensorData::new(scale2_half.clone(), [1]), &cpu),
        );
        let (bf_dl, bf_row) = check_all("ptr_bf16", got_bf16, ref_bf16, DType::BF16, 1e-2, 1e-2)?;

        let logits2_bf16_gpu = BT::<2>::from_data(
            TensorData::new(logits2.iter().map(|&v| v * 0.0625).collect(), [c2, v2]),
            &gpu,
        )
        .cast(FloatDType::BF16);
        let logits2_from_bf16_gpu = logits2_bf16_gpu.clone().cast(FloatDType::F32) * 16.0;
        let got_bf16_in = fused_copy_ce_chunk_scaled_cube(
            logits2_bf16_gpu,
            BT::<1, Int>::from_data(TensorData::new(y2.clone(), [c2]), &gpu),
            BT::from_data(TensorData::new(valid2.clone(), [c2]), &gpu),
            Some(BT::from_data(TensorData::new(pg2.clone(), [c2]), &gpu)),
            Some(BT::from_data(TensorData::new(tm2.clone(), [c2]), &gpu)),
            Some(BT::from_data(TensorData::new(en2.clone(), [c2]), &gpu)),
            Some(BT::from_data(TensorData::new(gw2.clone(), [1]), &gpu)),
            1e-4,
            0.12,
            FloatDType::BF16,
            BT::from_data(TensorData::new(scale2_half.clone(), [1]), &gpu),
            16.0,
        );
        let ref_bf16_in = fused_copy_ce_chunk_cube(
            logits2_from_bf16_gpu,
            BT::<1, Int>::from_data(TensorData::new(y2, [c2]), &gpu),
            BT::from_data(TensorData::new(valid2, [c2]), &gpu),
            Some(BT::from_data(TensorData::new(pg2, [c2]), &gpu)),
            Some(BT::from_data(TensorData::new(tm2, [c2]), &gpu)),
            Some(BT::from_data(TensorData::new(en2, [c2]), &gpu)),
            Some(BT::from_data(TensorData::new(gw2, [1]), &gpu)),
            1e-4,
            0.12,
            FloatDType::BF16,
            BT::from_data(TensorData::new(scale2_half, [1]), &gpu),
        );
        let (bf_in_dl, bf_in_row) = check_all_tol(
            "bf16_in_ptr_x16",
            got_bf16_in,
            ref_bf16_in,
            DType::BF16,
            1e-6,
            0.0,
            1e-6,
            0.0,
        )?;
        format!(
            ", ptr_bf16=(dl={bf_dl:.2e}, rows={bf_row:.2e}), bf16_in_x16=(dl={bf_in_dl:.2e}, rows={bf_in_row:.2e})"
        )
    } else {
        String::new()
    };

    let f16_in_dl = f16_in_base_dl.max(f16_in_ptr_dl).max(f16_in_f32_dl);
    let f16_in_row = f16_in_base_row.max(f16_in_ptr_row).max(f16_in_f32_row);

    Ok(format!(
        "PASS copy_ce_cube_parity: base_f32=(dl={base_dl_abs:.2e}, rows={base_row_abs:.2e}), ptr_f32=(dl={ptr_f32_dl_abs:.2e}, rows={ptr_f32_row_abs:.2e}), ptr_f16=(dl={ptr_f16_dl_abs:.2e}, rows={ptr_f16_row_abs:.2e}), tie_v2=(dl={tie_dl_abs:.2e}, rows={tie_row_abs:.2e}), f16_in_x16=(dl={f16_in_dl:.2e}, rows={f16_in_row:.2e}){bf16_note}"
    ))
}
