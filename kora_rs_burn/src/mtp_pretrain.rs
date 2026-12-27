//! Paper 08 pretrain-time native Multi-Token Prediction (`MTP-1` auxiliary loss).
//!
//! DeepSeek-V3 / Paper 08 style auxiliary head predicting token `t + 2` from the trunk's
//! final normalized hidden state `h[b, t]` fused with the detached embedding of the exact
//! ground-truth next token `y[b, t]`:
//!
//! ```text
//! h_mtp = norm_out(h + proj([norm_h(h), norm_e(emb_detached[y[t]])]))
//! ```
//!
//! Key properties:
//! - Strict document-boundary and BOS isolation: a position `(b, t)` contributes to `MTP-1`
//!   if and only if `t + 1 < T`, `docs[b, t] == docs[b, t + 1]`, and both `y[b, t]` and
//!   `y[b, t + 1]` are non-BOS tokens within `0..output_vocab`.
//! - Analytical `O(ce_chunk)` cross-entropy reusing `fused_copy_ce_chunk_scaled_cube` on
//!   CubeCL GPUs (direct F16/BF16 prescaled logits, zero `[B*T, V]` autograd graph) and
//!   exact FP32 chunked cross-entropy on Flex CPU.
//! - Zero inference parameters: `PretrainMtp1` and `Mtp1Optimizer` live strictly outside
//!   `KoraModel` and `Optim510M`, and are discarded after pretraining.

use std::collections::HashMap;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::nn::{RmsNorm, RmsNormConfig};
use burn::optim::GradientsParams;
use burn::tensor::{
    DType, Device, FloatDType, Gradients, IndexingUpdateOp, Int, Tensor, TensorData,
};

use crate::config::{AmpPrecision, EPS, KoraConfig};
use crate::layers::{AmpLinear, gather_embed_2d, rms_norm_3d};

/// Default Paper 08 `MTP-1` auxiliary loss weight during pretraining.
pub const DEFAULT_MTP_WEIGHT: f32 = 0.20;

/// Default AdamW first-moment decay for [`Mtp1Optimizer`].
pub const DEFAULT_MTP_BETA1: f32 = 0.9;
/// Default AdamW second-moment decay for [`Mtp1Optimizer`].
pub const DEFAULT_MTP_BETA2: f32 = 0.95;
/// Default AdamW numerical epsilon for [`Mtp1Optimizer`].
pub const DEFAULT_MTP_EPS: f32 = 1e-8;
/// Default AdamW decoupled weight decay for 2D weights in [`Mtp1Optimizer`].
pub const DEFAULT_MTP_WEIGHT_DECAY: f32 = 0.01;

/// Pretrain-only Paper 08 `MTP-1` fusion head (discarded completely after pretraining).
///
/// Parameter count is `2 * d_model^2 + 3 * d_model`:
/// - `131,840` on Arena 25M (`d = 256`)
/// - `1,181,952` on Flagship 510M (`d = 768`)
#[derive(Module, Debug)]
pub struct PretrainMtp1 {
    pub norm_h: RmsNorm,
    pub norm_e: RmsNorm,
    pub proj: AmpLinear,
    pub norm_out: RmsNorm,
    pub d_model: usize,
    pub output_vocab: usize,
}

/// Analytical `O(ce_chunk)` `MTP-1` cross-entropy outputs and scaled gradients.
///
/// All tensors are detached plain FP32 tensors (`!is_autodiff()`, `!is_tracked()`):
/// - `mtp_nll` is the unscaled mean NLL over the `valid_count` valid `t + 2` positions.
/// - `dh_mtp` and `demb_lm` are scaled by `loss_scale_times_weight / valid_count`, ready
///   to be added to a unified trunk autodiff proxy via
///   `(h_mtp * mtp.dh_mtp).sum() + (emb_lm * mtp.demb_lm).sum()`.
pub struct Mtp1LossAndGrads {
    pub mtp_nll: Tensor<1>,
    pub valid_count: usize,
    pub dh_mtp: Tensor<3>,
    pub demb_lm: Tensor<2>,
}

fn plain_fp32<const D: usize>(x: &Tensor<D>) -> Tensor<D> {
    x.clone().without_autodiff().cast(FloatDType::F32)
}

fn wrap_like_device<const D: usize>(x: Tensor<D>, target_device: &Device) -> Tensor<D> {
    if target_device.is_autodiff() {
        match target_device.gradient_checkpointing_strategy() {
            Some(strategy) => x.autodiff().with_gradient_checkpointing_strategy(strategy),
            None => x.autodiff(),
        }
    } else {
        x
    }
}

impl PretrainMtp1 {
    /// Construct a new pretrain-only `MTP-1` head matching `cfg.d` and `cfg.output_vocab`.
    ///
    /// `proj` is initialized with std `0.02 / sqrt(2 * d)` so `h_mtp` starts smoothly near
    /// the trunk representation `h` at step 0 with zero initial perturbation shock.
    pub fn new(cfg: &KoraConfig, device: &Device) -> Self {
        let d = cfg.d;
        assert!(d > 0, "PretrainMtp1 requires d > 0");
        assert!(
            cfg.output_vocab > 0,
            "PretrainMtp1 requires output_vocab > 0"
        );
        let proj_std = 0.02 / ((2 * d) as f64).sqrt();
        Self {
            norm_h: RmsNormConfig::new(d).with_epsilon(EPS).init(device),
            norm_e: RmsNormConfig::new(d).with_epsilon(EPS).init(device),
            proj: AmpLinear::new(2 * d, d, proj_std, false, device),
            norm_out: RmsNormConfig::new(d).with_epsilon(EPS).init(device),
            d_model: d,
            output_vocab: cfg.output_vocab,
        }
    }

    /// Exact pretraining parameter count (`2 * d^2 + 3 * d`, zero at inference).
    pub fn param_count(&self) -> usize {
        2 * self.d_model * self.d_model + 3 * self.d_model
    }

    /// Build strictly document-isolated `t + 2` targets and float validity mask on CPU.
    ///
    /// Returns `(y_next2_safe, valid_next2_f32, valid_count)` of flat length `batch * seq_len`.
    /// Position `(b, t)` is valid if and only if:
    /// - `t + 1 < seq_len`,
    /// - `docs_cpu[b * seq_len + t] == docs_cpu[b * seq_len + t + 1]`,
    /// - `y_cpu[b * seq_len + t] != bos_id && (y_cpu[b * seq_len + t] as usize) < output_vocab`,
    /// - `y_cpu[b * seq_len + t + 1] != bos_id && (y_cpu[b * seq_len + t + 1] as usize) < output_vocab`.
    ///
    /// All masked positions carry `y_next2_safe = 0` and `valid_next2_f32 = 0.0`.
    pub fn build_mtp1_targets(
        y_cpu: &[u32],
        docs_cpu: &[i32],
        batch: usize,
        seq_len: usize,
        bos_id: u32,
        output_vocab: usize,
    ) -> (Vec<u32>, Vec<f32>, usize) {
        let n = batch
            .checked_mul(seq_len)
            .expect("build_mtp1_targets: batch * seq_len overflow");
        assert_eq!(
            y_cpu.len(),
            n,
            "build_mtp1_targets: y_cpu len {} != batch * seq_len ({n})",
            y_cpu.len()
        );
        assert_eq!(
            docs_cpu.len(),
            n,
            "build_mtp1_targets: docs_cpu len {} != batch * seq_len ({n})",
            docs_cpu.len()
        );

        let mut y_next2_safe = vec![0u32; n];
        let mut valid_next2 = vec![0.0f32; n];
        let mut valid_count = 0usize;

        if seq_len < 2 || output_vocab == 0 {
            return (y_next2_safe, valid_next2, 0);
        }

        for b in 0..batch {
            let base = b * seq_len;
            for t in 0..(seq_len - 1) {
                let idx = base + t;
                let next_idx = idx + 1;
                if docs_cpu[idx] != docs_cpu[next_idx] {
                    continue;
                }
                let y0 = y_cpu[idx];
                let y1 = y_cpu[next_idx];
                let y0_ok = y0 != bos_id && (y0 as usize) < output_vocab;
                let y1_ok = y1 != bos_id && (y1 as usize) < output_vocab;
                if y0_ok && y1_ok {
                    y_next2_safe[idx] = y1;
                    valid_next2[idx] = 1.0;
                    valid_count += 1;
                }
            }
        }

        (y_next2_safe, valid_next2, valid_count)
    }

    /// Compute the fused differentiable `MTP-1` hidden state `[B, T, d]`:
    /// `norm_out(h_trunk + proj([norm_h(h_trunk), norm_e(emb_detached[y[t]])]))`.
    ///
    /// The embedding lookup reads `emb_full` detached (zero gradient flow into input token
    /// embeddings), while remaining fully differentiable with respect to `h_trunk` and all
    /// `PretrainMtp1` parameters (`norm_h`, `norm_e`, `proj`, `norm_out`).
    pub fn forward_hidden(
        &self,
        h_trunk: Tensor<3>,
        emb_full: &Tensor<2>,
        y_cpu: &[u32],
        amp: AmpPrecision,
    ) -> Tensor<3> {
        let [batch, seq_len, d] = h_trunk.dims();
        assert_eq!(
            d, self.d_model,
            "PretrainMtp1::forward_hidden: h_trunk dim {d} != d_model {}",
            self.d_model
        );
        let [vocab_in, d_emb] = emb_full.dims();
        assert!(
            vocab_in > 0 && d_emb == self.d_model,
            "PretrainMtp1::forward_hidden: emb_full shape [{vocab_in}, {d_emb}] incompatible with d_model {}",
            self.d_model
        );
        let n = batch * seq_len;
        assert_eq!(
            y_cpu.len(),
            n,
            "PretrainMtp1::forward_hidden: y_cpu len {} != {n}",
            y_cpu.len()
        );

        let dev = h_trunk.device();
        let plain_dev = dev.clone().without_autodiff();
        let y_curr_safe: Vec<i32> = y_cpu
            .iter()
            .map(|&id| {
                if (id as usize) < vocab_in {
                    id as i32
                } else {
                    0
                }
            })
            .collect();
        let y_ids_plain =
            Tensor::<2, Int>::from_data(TensorData::new(y_curr_safe, [batch, seq_len]), &plain_dev);
        // Perform the embedding gather on the plain inner backend so zero autograd node is
        // created for `emb_full`, then rewrap as an untracked constant matching `h_trunk`.
        let emb_plain = plain_fp32(emb_full);
        let e_next_plain = gather_embed_2d(emb_plain, y_ids_plain);
        let e_next = wrap_like_device(e_next_plain, &dev);

        let nh = rms_norm_3d(&self.norm_h, h_trunk.clone());
        let ne = rms_norm_3d(&self.norm_e, e_next);
        let fused = Tensor::cat(vec![nh, ne], 2);
        let delta = self.proj.forward_3d(fused, amp);
        rms_norm_3d(&self.norm_out, h_trunk + delta)
    }

    /// Run `PretrainMtp1` forward and analytical `O(ce_chunk)` cross-entropy backward.
    ///
    /// Returns `None` without launching GPU kernels when `valid_count == 0` (e.g., `seq_len == 1`
    /// or sequences consisting exclusively of BOS / single-token documents).
    ///
    /// Otherwise returns `Some((h_mtp, Mtp1LossAndGrads))` so the caller can append
    /// `(h_mtp * mtp.dh_mtp).sum() + (emb_lm * mtp.demb_lm).sum()` to its unified backward
    /// proxy and backpropagate through `PretrainMtp1`, `emb_lm`, and the entire Kora trunk
    /// in a single `.backward()` pass.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_and_ce_grads(
        &self,
        h_trunk: &Tensor<3>,
        emb_full: &Tensor<2>,
        emb_lm: &Tensor<2>,
        y_cpu: &[u32],
        docs_cpu: &[i32],
        bos_id: u32,
        ce_chunk: usize,
        loss_scale_times_weight: f32,
        amp: AmpPrecision,
    ) -> Option<(Tensor<3>, Mtp1LossAndGrads)> {
        let [batch, seq_len, d] = h_trunk.dims();
        assert_eq!(
            d, self.d_model,
            "PretrainMtp1::forward_and_ce_grads: h_trunk dim {d} != d_model {}",
            self.d_model
        );
        let [vocab_out, d_lm] = emb_lm.dims();
        assert_eq!(
            vocab_out, self.output_vocab,
            "PretrainMtp1::forward_and_ce_grads: emb_lm vocab {vocab_out} != output_vocab {}",
            self.output_vocab
        );
        assert_eq!(
            d_lm, self.d_model,
            "PretrainMtp1::forward_and_ce_grads: emb_lm dim {d_lm} != d_model {}",
            self.d_model
        );

        let (y_next2_safe, valid_next2, valid_count) =
            Self::build_mtp1_targets(y_cpu, docs_cpu, batch, seq_len, bos_id, self.output_vocab);
        if valid_count == 0 {
            return None;
        }

        let h_mtp = self.forward_hidden(h_trunk.clone(), emb_full, y_cpu, amp);
        let (mtp_nll, dh_mtp, demb_lm) = chunked_base_ce_loss_and_grads(
            &h_mtp,
            emb_lm,
            &y_next2_safe,
            &valid_next2,
            valid_count,
            ce_chunk,
            loss_scale_times_weight,
            amp,
        );

        Some((
            h_mtp,
            Mtp1LossAndGrads {
                mtp_nll,
                valid_count,
                dh_mtp,
                demb_lm,
            },
        ))
    }

    /// Extract this head's parameter gradients from a shared `Gradients` container without
    /// consuming `grads`, leaving all `KoraModel` gradients intact for
    /// `GradientsParams::from_grads(grads, &model)`.
    pub fn extract_grads(&self, grads: &mut Gradients) -> GradientsParams {
        struct Extractor<'a> {
            src: &'a mut Gradients,
            dst: GradientsParams,
        }
        impl ModuleVisitor for Extractor<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if let Some(g) = param.val().grad_remove(self.src) {
                    self.dst.register(param.id, g);
                }
            }
        }
        let mut extractor = Extractor {
            src: grads,
            dst: GradientsParams::new(),
        };
        self.visit(&mut extractor);
        extractor.dst
    }
}

/// Analytical `O(ce_chunk)` base-only cross-entropy matching `copy::copy_ce_loss_and_grads_chunked`
/// with `ptr = None`, `z_loss = 0.0`, `anchor_weight = 0.0`.
///
/// Uses `fused_copy_ce_chunk_scaled_cube` with direct F16/BF16 prescaled logits on CubeCL GPUs
/// and exact FP32 chunked cross-entropy on Flex CPU.
#[allow(clippy::too_many_arguments)]
fn chunked_base_ce_loss_and_grads(
    h_mtp: &Tensor<3>,
    emb_lm: &Tensor<2>,
    y_next2_safe: &[u32],
    valid_next2: &[f32],
    valid_count: usize,
    ce_chunk: usize,
    loss_scale_times_weight: f32,
    amp: AmpPrecision,
) -> (Tensor<1>, Tensor<3>, Tensor<2>) {
    let [b, t, d] = h_mtp.dims();
    let m = b * t;
    let [vocab, _] = emb_lm.dims();
    debug_assert!(valid_count > 0 && vocab > 0);
    debug_assert_eq!(y_next2_safe.len(), m);
    debug_assert_eq!(valid_next2.len(), m);

    let use_half = amp != AmpPrecision::F32;
    let h = plain_fp32(h_mtp).reshape([m, d]);
    let plain_dev = h.device();
    let emb = plain_fp32(emb_lm);
    let emb_t = emb.clone().transpose();
    let emb_half = use_half.then(|| emb.clone().cast(amp.operand()));
    let emb_t_half = use_half.then(|| emb_t.clone().cast(amp.operand()));

    let y_i32: Vec<i32> = y_next2_safe.iter().map(|&id| id as i32).collect();
    let y_safe = Tensor::<1, Int>::from_data(TensorData::new(y_i32, [m]), &plain_dev);
    let valid = Tensor::<1>::from_data(TensorData::new(valid_next2.to_vec(), [m]), &plain_dev);

    // Keep unit-scale `d_logits` in [-1, +1] across half-precision GEMMs to prevent F16
    // underflow before multiplying by `loss_scale_times_weight / valid_count` once in FP32.
    let scale_f32 = (loss_scale_times_weight as f64 / valid_count as f64) as f32;
    let use_cube_ce = crate::kernels::is_cube_device(&plain_dev);
    let ce_out_scale = if use_half {
        Tensor::<1>::ones([1], &plain_dev)
    } else {
        Tensor::<1>::full([1], scale_f32, &plain_dev)
    };
    let ce_dl_dtype = if use_half {
        amp.operand()
    } else {
        FloatDType::F32
    };

    let chunk = ce_chunk.max(1);
    let mut base_acc = Tensor::<1>::zeros([1], &plain_dev);
    let mut dh = Vec::with_capacity(m.div_ceil(chunk));
    let mut demb_lm: Option<Tensor<2>> = None;

    for start in (0..m).step_by(chunk) {
        let end = (start + chunk).min(m);
        let chunk_len = end - start;
        if valid_next2[start..end].iter().all(|&v| v == 0.0) {
            dh.push(Tensor::<2>::zeros([chunk_len, d], &plain_dev));
            continue;
        }

        let y_chunk = y_safe.clone().slice(start..end);
        let vc = valid.clone().slice(start..end);
        // Zero masked rows before matmul so an ignored row can never propagate non-finite values.
        let ignored = vc.clone().equal_elem(0.0);
        let hc = h
            .clone()
            .slice([start..end, 0..d])
            .mask_fill(ignored.unsqueeze_dim::<2>(1), 0.0);
        let hc_half = use_half.then(|| (hc.clone() * 0.0625).cast(amp.operand()));

        if use_cube_ce {
            // Keep half-precision chunk logits in F16/BF16 (fits inside GPU L3 cache) and
            // unscale by 16x in FP32 registers inside the fused CE kernel.
            let (logits_ce, logit_scale) = if let (Some(h16), Some(et16)) = (&hc_half, &emb_t_half)
            {
                (h16.clone().matmul(et16.clone()), 16.0f32)
            } else {
                (hc.clone().matmul(emb_t.clone()), 1.0f32)
            };
            let out = crate::kernels_ce::fused_copy_ce_chunk_scaled_cube(
                logits_ce,
                y_chunk,
                vc,
                None,
                None,
                None,
                None,
                0.0,
                0.0,
                ce_dl_dtype,
                ce_out_scale.clone(),
                logit_scale,
            );
            base_acc = base_acc + out.base_row.sum();
            let (dh_chunk, update) = if let (Some(h16), Some(e16)) = (hc_half, &emb_half) {
                (
                    out.d_logits
                        .clone()
                        .matmul(e16.clone())
                        .cast(FloatDType::F32),
                    out.d_logits.transpose().matmul(h16).cast(FloatDType::F32) * 16.0,
                )
            } else {
                (
                    out.d_logits.clone().matmul(emb.clone()),
                    out.d_logits.transpose().matmul(hc),
                )
            };
            dh.push(dh_chunk);
            demb_lm = Some(match demb_lm {
                None => update,
                Some(acc) => acc + update,
            });
            continue;
        }

        let logits = if let (Some(h16), Some(et16)) = (&hc_half, &emb_t_half) {
            h16.clone().matmul(et16.clone()).cast(FloatDType::F32) * 16.0
        } else {
            hc.clone().matmul(emb_t.clone())
        };
        let idx = y_chunk.unsqueeze_dim::<2>(1);
        let target = logits.clone().gather(1, idx.clone()).squeeze_dim::<1>(1);
        let peak = logits.clone().max_dim(1);
        let exp_shifted = (logits - peak.clone()).exp();
        let sum_exp = exp_shifted.clone().sum_dim(1).squeeze_dim::<1>(1);
        let lse = peak.squeeze_dim::<1>(1) + sum_exp.clone().log();
        let base_nll = lse - target;
        base_acc = base_acc + (base_nll * vc.clone()).sum();

        let d_logits = (exp_shifted * (vc.clone() * sum_exp.recip()).unsqueeze_dim::<2>(1))
            .scatter(
                1,
                idx,
                vc.neg().unsqueeze_dim::<2>(1),
                IndexingUpdateOp::Add,
            );
        let (dh_chunk, update) = if let (Some(h16), Some(e16)) = (hc_half, &emb_half) {
            let dl16 = d_logits.cast(amp.operand());
            (
                dl16.clone().matmul(e16.clone()).cast(FloatDType::F32),
                dl16.transpose().matmul(h16).cast(FloatDType::F32) * 16.0,
            )
        } else {
            let d_logits_scaled = d_logits * scale_f32;
            (
                d_logits_scaled.clone().matmul(emb.clone()),
                d_logits_scaled.transpose().matmul(hc),
            )
        };
        dh.push(dh_chunk);
        demb_lm = Some(match demb_lm {
            None => update,
            Some(acc) => acc + update,
        });
    }

    let mtp_nll = base_acc.div_scalar(valid_count as f32);
    let (dh_mtp, demb_lm) = if use_half {
        (
            Tensor::cat(dh, 0).reshape([b, t, d]) * scale_f32,
            demb_lm.unwrap_or_else(|| emb.zeros_like()) * scale_f32,
        )
    } else {
        (
            Tensor::cat(dh, 0).reshape([b, t, d]),
            demb_lm.unwrap_or_else(|| emb.zeros_like()),
        )
    };
    (mtp_nll, dh_mtp, demb_lm)
}

// ============================================================================
// Standalone On-Device AdamW Optimizer for `PretrainMtp1`
// ============================================================================

struct AdamState1D {
    m: Tensor<1>,
    v: Tensor<1>,
    step: usize,
}

/// Lightweight on-device AdamW optimizer dedicated exclusively to [`PretrainMtp1`].
///
/// Updates the four pretrain-only head parameters (`norm_h`, `norm_e`, `proj`, `norm_out`)
/// using `adamw_step_cube` / `adamw_step_scaled_cube` on CubeCL GPUs and exact FP32 Burn
/// ops on Flex CPU, keeping `Optim510M`'s parameter census and checkpoint format untouched.
/// Decoupled weight decay (`wd`) is applied to 2D matrices (`proj.weight`) and omitted on
/// 1D RMSNorm gain vectors.
pub struct Mtp1Optimizer {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step_count: usize,
    states: HashMap<ParamId, AdamState1D>,
}

impl Default for Mtp1Optimizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Mtp1Optimizer {
    /// Construct an AdamW optimizer with default Paper 08 settings:
    /// `betas = (0.9, 0.95)`, `eps = 1e-8`, `wd = 0.01`.
    pub fn new() -> Self {
        Self::with_hyperparams(
            DEFAULT_MTP_BETA1,
            DEFAULT_MTP_BETA2,
            DEFAULT_MTP_EPS,
            DEFAULT_MTP_WEIGHT_DECAY,
        )
    }

    /// Construct an AdamW optimizer with explicit hyperparameters.
    pub fn with_hyperparams(beta1: f32, beta2: f32, eps: f32, weight_decay: f32) -> Self {
        assert!(
            beta1.is_finite() && (0.0..1.0).contains(&beta1),
            "Mtp1Optimizer: beta1 must be in [0, 1), got {beta1}"
        );
        assert!(
            beta2.is_finite() && (0.0..1.0).contains(&beta2),
            "Mtp1Optimizer: beta2 must be in [0, 1), got {beta2}"
        );
        assert!(
            eps.is_finite() && eps > 0.0,
            "Mtp1Optimizer: eps must be positive and finite, got {eps}"
        );
        assert!(
            weight_decay.is_finite() && weight_decay >= 0.0,
            "Mtp1Optimizer: weight_decay must be non-negative and finite, got {weight_decay}"
        );
        Self {
            beta1,
            beta2,
            eps,
            weight_decay,
            step_count: 0,
            states: HashMap::new(),
        }
    }

    /// Compute the plain FP32 sum of squared gradients across all present `PretrainMtp1`
    /// parameters for host-side finiteness verification alongside `KoraModel`.
    pub fn grads_sq_norm(
        head: &PretrainMtp1,
        grads: &GradientsParams,
        device: &Device,
    ) -> Tensor<1> {
        let plain_dev = device.clone().without_autodiff();
        struct Collector<'a> {
            grads: &'a GradientsParams,
            sq_list: Vec<Tensor<1>>,
        }
        impl ModuleVisitor for Collector<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if let Some(g) = self.grads.get::<D>(param.id) {
                    let g_f32 = plain_fp32(&g);
                    self.sq_list.push(g_f32.powf_scalar(2.0).sum());
                }
            }
        }
        let mut collector = Collector {
            grads,
            sq_list: Vec::with_capacity(4),
        };
        head.visit(&mut collector);
        if collector.sq_list.is_empty() {
            Tensor::<1>::zeros([1], &plain_dev)
        } else if collector.sq_list.len() == 1 {
            collector.sq_list.pop().unwrap()
        } else {
            Tensor::cat(collector.sq_list, 0).sum()
        }
    }

    /// Perform one AdamW update step on `head` with unscaled gradients (`inv_grad_scale = 1.0`).
    pub fn step(&mut self, lr: f64, head: PretrainMtp1, grads: GradientsParams) -> PretrainMtp1 {
        self.step_with_grad_scale(lr, 1.0, head, grads)
    }

    /// Perform one AdamW update step on `head`, folding `inv_grad_scale` (e.g., `1.0 / amp_scale`
    /// under dynamic FP16 grad scaling) directly into the on-device update.
    pub fn step_with_grad_scale(
        &mut self,
        lr: f64,
        inv_grad_scale: f32,
        head: PretrainMtp1,
        mut grads: GradientsParams,
    ) -> PretrainMtp1 {
        assert!(
            lr.is_finite() && lr >= 0.0,
            "Mtp1Optimizer::step: lr must be finite and non-negative, got {lr}"
        );
        assert!(
            inv_grad_scale.is_finite() && inv_grad_scale > 0.0,
            "Mtp1Optimizer::step: inv_grad_scale must be positive and finite, got {inv_grad_scale}"
        );
        let lr_f32 = lr as f32;

        struct Updater<'a> {
            opt: &'a mut Mtp1Optimizer,
            grads: &'a mut GradientsParams,
            lr: f32,
            inv_grad_scale: f32,
            updated_any: bool,
        }

        impl ModuleMapper for Updater<'_> {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                let id = param.id;
                let Some(grad) = self.grads.remove::<D>(id) else {
                    return param;
                };
                self.updated_any = true;

                let dev = param.val().device();
                let is_ad = dev.is_autodiff();
                let shape = param.dims();
                let n: usize = shape.iter().product();
                let w_flat = plain_fp32(&param.val()).reshape([n]);
                let g_flat = plain_fp32(&grad).reshape([n]);
                let plain_dev = w_flat.device();
                let wd = if D >= 2 { self.opt.weight_decay } else { 0.0 };

                let st = self.opt.states.entry(id).or_insert_with(|| AdamState1D {
                    m: Tensor::<1>::zeros([n], &plain_dev),
                    v: Tensor::<1>::zeros([n], &plain_dev),
                    step: 0,
                });
                st.step += 1;
                let exp = st.step.min(i32::MAX as usize) as i32;
                let b1 = self.opt.beta1;
                let b2 = self.opt.beta2;
                let eps = self.opt.eps;
                let bc1 = 1.0 - b1.powi(exp);
                let bc2 = 1.0 - b2.powi(exp);

                let (w_new_flat, m_new, v_new) = adam_update_1d(
                    w_flat,
                    g_flat,
                    st.m.clone(),
                    st.v.clone(),
                    self.inv_grad_scale,
                    self.lr,
                    wd,
                    b1,
                    b2,
                    eps,
                    bc1,
                    bc2,
                );
                st.m = m_new;
                st.v = v_new;

                let w_new = w_new_flat.reshape(shape);
                let w_param = if is_ad {
                    wrap_like_device(w_new, &dev).require_grad()
                } else {
                    w_new
                };
                Param::initialized(id, w_param)
            }
        }

        let mut updater = Updater {
            opt: self,
            grads: &mut grads,
            lr: lr_f32,
            inv_grad_scale,
            updated_any: false,
        };
        let next_head = head.map(&mut updater);
        if updater.updated_any {
            self.step_count += 1;
        }
        next_head
    }
}

#[allow(clippy::too_many_arguments)]
fn adam_update_1d(
    w: Tensor<1>,
    g: Tensor<1>,
    m: Tensor<1>,
    v: Tensor<1>,
    inv_grad_scale: f32,
    lr: f32,
    wd: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let dev = w.device();
    let needs_scale = (inv_grad_scale - 1.0).abs() > f32::EPSILON;

    if crate::kernels::is_cube_device(&dev) {
        let g = if g.dtype() == DType::F32 {
            g
        } else {
            g.cast(FloatDType::F32)
        };
        if needs_scale {
            let scale_t = Tensor::<1>::full([1], inv_grad_scale, &dev);
            return crate::kernels_optim::adamw_step_scaled_cube(
                w, g, m, v, scale_t, lr, wd, b1, b2, eps, bc1, bc2,
            );
        }
        return crate::kernels_optim::adamw_step_cube(w, g, m, v, lr, wd, b1, b2, eps, bc1, bc2);
    }

    let g = if needs_scale {
        g.mul_scalar(inv_grad_scale)
    } else {
        g
    };
    let m_new = m * b1 + g.clone() * (1.0 - b1);
    let v_new = v * b2 + g.powf_scalar(2.0) * (1.0 - b2);
    let m_hat = m_new.clone() / bc1;
    let v_hat = v_new.clone() / bc2;
    let w_decayed = if wd > 0.0 { w * (1.0 - lr * wd) } else { w };
    let w_new = w_decayed - (m_hat / (v_hat.clamp_min(0.0).sqrt() + eps)) * lr;
    (w_new, m_new, v_new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchMode;
    use crate::dynamics::KoraLoadStates;
    use crate::layers::{DocumentLayout, RopeTable};
    use crate::model::KoraModel;

    fn patterned<const D: usize>(dims: [usize; D], seed_mul: usize, dev: &Device) -> Tensor<D> {
        let len: usize = dims.iter().product();
        let data: Vec<f32> = (0..len)
            .map(|i| {
                let v = (i.wrapping_mul(seed_mul).wrapping_add(17) % 199) as f32;
                (v - 99.0) / 180.0
            })
            .collect();
        Tensor::from_data(TensorData::new(data, dims), dev)
    }

    fn max_abs_diff<const D: usize>(label: &str, a: &Tensor<D>, b: &Tensor<D>) -> f32 {
        assert_eq!(a.dims(), b.dims(), "{label}: shape mismatch");
        let av = a
            .clone()
            .without_autodiff()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let bv = b
            .clone()
            .without_autodiff()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let mut mx = 0.0f32;
        for (i, (&x, &y)) in av.iter().zip(bv.iter()).enumerate() {
            assert!(
                x.is_finite() && y.is_finite(),
                "{label}[{i}] non-finite: {x} vs {y}"
            );
            mx = mx.max((x - y).abs());
        }
        mx
    }

    fn count_module_params<M: Module>(m: &M) -> usize {
        struct Counter(usize);
        impl ModuleVisitor for Counter {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.0 += param.dims().iter().product::<usize>();
            }
        }
        let mut c = Counter(0);
        m.visit(&mut c);
        c.0
    }

    fn assert_module_finite<M: Module>(m: &M) {
        struct FiniteCheck;
        impl ModuleVisitor for FiniteCheck {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                let vals = param
                    .val()
                    .without_autodiff()
                    .into_data()
                    .try_into_vec::<f32>()
                    .unwrap();
                assert!(
                    vals.iter().all(|v| v.is_finite()),
                    "non-finite value in parameter {:?}",
                    param.id
                );
            }
        }
        m.visit(&mut FiniteCheck);
    }

    #[test]
    fn mtp1_targets_strictly_respect_bos_and_document_boundaries() {
        // Multi-batch with BOS=0, multi-document boundaries, trailing BOS, single-token doc,
        // and out-of-range sentinel labels.
        //
        // Batch 0 (T = 8):
        //   idx 0: y=5,  doc=1; next: y=7,  doc=1 -> VALID (target=7)
        //   idx 1: y=7,  doc=1; next: y=9,  doc=1 -> VALID (target=9)
        //   idx 2: y=9,  doc=1; next: y=0,  doc=1 -> MASKED (y[t+1] is BOS)
        //   idx 3: y=0,  doc=1; next: y=11, doc=2 -> MASKED (doc boundary + y[t] is BOS)
        //   idx 4: y=11, doc=2; next: y=0,  doc=2 -> MASKED (single-token doc, y[t+1] is BOS)
        //   idx 5: y=0,  doc=2; next: y=12, doc=3 -> MASKED (doc boundary + y[t] is BOS)
        //   idx 6: y=12, doc=3; next: y=13, doc=3 -> VALID (target=13)
        //   idx 7: y=13, doc=3; end of sequence   -> MASKED (t == T - 1)
        //
        // Batch 1 (T = 8):
        //   idx 0: y=4,  doc=1; next: y=6,  doc=2 -> MASKED (doc boundary without BOS!)
        //   idx 1: y=6,  doc=2; next: y=8,  doc=2 -> VALID (target=8)
        //   idx 2: y=8,  doc=2; next: y=64, doc=2 -> MASKED (y[t+1] == output_vocab)
        //   idx 3: y=64, doc=2; next: y=10, doc=2 -> MASKED (y[t] >= output_vocab)
        //   idx 4: y=10, doc=2; next: y=14, doc=2 -> VALID (target=14)
        //   idx 5: y=14, doc=2; next: y=15, doc=2 -> VALID (target=15)
        //   idx 6: y=15, doc=2; next: y=0,  doc=2 -> MASKED (trailing BOS)
        //   idx 7: y=0,  doc=2; end of sequence   -> MASKED (t == T - 1)
        let bos_id = 0u32;
        let output_vocab = 64usize;
        let y_cpu = vec![
            5, 7, 9, 0, 11, 0, 12, 13, // batch 0
            4, 6, 8, 64, 10, 14, 15, 0, // batch 1
        ];
        let docs_cpu = vec![
            1, 1, 1, 1, 2, 2, 3, 3, // batch 0
            1, 2, 2, 2, 2, 2, 2, 2, // batch 1
        ];
        let (y_safe, valid, count) =
            PretrainMtp1::build_mtp1_targets(&y_cpu, &docs_cpu, 2, 8, bos_id, output_vocab);

        assert_eq!(count, 6);
        assert_eq!(
            y_safe,
            vec![
                7, 9, 0, 0, 0, 0, 13, 0, // batch 0
                0, 8, 0, 0, 14, 15, 0, 0, // batch 1
            ]
        );
        assert_eq!(
            valid,
            vec![
                1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, // batch 0
                0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, // batch 1
            ]
        );

        // Arena-style trailing input-only BOS (`bos_id == output_vocab == 16384`).
        let arena_bos = 16_384u32;
        let y_arena = vec![3, 16_384, 5, 16_384, 9, 10];
        let docs_arena = vec![1, 1, 2, 2, 3, 3];
        let (ya_safe, va, ca) =
            PretrainMtp1::build_mtp1_targets(&y_arena, &docs_arena, 1, 6, arena_bos, 16_384);
        assert_eq!(ca, 1);
        assert_eq!(ya_safe, vec![0, 0, 0, 0, 10, 0]);
        assert_eq!(va, vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);

        // Single-token sequence and all-BOS sequence both yield zero valid targets.
        let (_, _, c_len1) = PretrainMtp1::build_mtp1_targets(&[5, 6], &[1, 1], 2, 1, 0, 64);
        assert_eq!(c_len1, 0);
        let (_, _, c_all_bos) =
            PretrainMtp1::build_mtp1_targets(&[0, 0, 0, 0], &[1, 2, 3, 4], 1, 4, 0, 64);
        assert_eq!(c_all_bos, 0);
    }

    #[test]
    fn mtp1_analytical_ce_matches_autograd_to_1e_6() {
        let dev = Device::flex().autodiff();
        dev.seed(7);

        // Exercise input-only trailing BOS (`vocab = output_vocab + 1`) so we simultaneously
        // verify zero gradient leakage through `e_next` lookup onto `emb_full` and exact
        // LM-head gradients onto `emb_lm = emb_full[0..output_vocab]`.
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        cfg.vocab = 65;
        cfg.output_vocab = 64;
        cfg.bos_id = 64;

        let head = PretrainMtp1::new(&cfg, &dev);
        assert_eq!(count_module_params(&head), head.param_count());
        assert_eq!(head.param_count(), 2 * cfg.d * cfg.d + 3 * cfg.d);

        let batch = 2usize;
        let seq_len = 8usize;
        let m = batch * seq_len;
        let bos = cfg.bos_id;

        let x_cpu = vec![
            bos, 3, 7, 11, bos, 19, bos, 23, // batch 0
            bos, 2, 4, 6, 8, bos, 12, 14, // batch 1
        ];
        let y_cpu = vec![
            3, 7, 11, bos, 19, bos, 23, 29, // batch 0
            2, 4, 6, 8, bos, 12, 14, 16, // batch 1
        ];
        let layout = DocumentLayout::build(
            &x_cpu,
            &y_cpu,
            batch,
            seq_len,
            bos,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );

        let h_base = patterned([batch, seq_len, cfg.d], 37, &dev);
        let emb_base = patterned([cfg.vocab, cfg.d], 53, &dev);
        let loss_scale_times_weight = 16.0 * DEFAULT_MTP_WEIGHT;

        // First verify the empty-target path returns `None` cleanly.
        let all_bos_y = vec![bos; m];
        let emb_lm_check = emb_base.clone().slice([0..cfg.output_vocab, 0..cfg.d]);
        assert!(
            head.forward_and_ce_grads(
                &h_base,
                &emb_base,
                &emb_lm_check,
                &all_bos_y,
                &layout.docs_cpu,
                bos,
                3,
                loss_scale_times_weight,
                AmpPrecision::F32,
            )
            .is_none()
        );

        // Verify analytical chunked CE across non-dividing and full chunk sizes.
        for chunk in [3usize, 7, 64] {
            let h_ana = h_base.clone().detach().require_grad();
            let emb_ana = emb_base.clone().detach().require_grad();
            let emb_lm_ana = emb_ana.clone().slice([0..cfg.output_vocab, 0..cfg.d]);

            let (h_mtp, mtp) = head
                .forward_and_ce_grads(
                    &h_ana,
                    &emb_ana,
                    &emb_lm_ana,
                    &y_cpu,
                    &layout.docs_cpu,
                    bos,
                    chunk,
                    loss_scale_times_weight,
                    AmpPrecision::F32,
                )
                .expect("expected valid MTP-1 targets");
            assert!(
                !mtp.mtp_nll.is_autodiff()
                    && !mtp.mtp_nll.is_tracked()
                    && !mtp.dh_mtp.is_autodiff()
                    && !mtp.dh_mtp.is_tracked()
                    && !mtp.demb_lm.is_autodiff()
                    && !mtp.demb_lm.is_tracked(),
                "analytical CE outputs must be detached plain tensors"
            );

            let proxy =
                (h_mtp * mtp.dh_mtp.clone()).sum() + (emb_lm_ana * mtp.demb_lm.clone()).sum();
            let mut g_ana = proxy.backward();
            let dh_trunk_ana = h_ana.grad_remove(&mut g_ana).expect("dh_trunk");
            let demb_full_ana = emb_ana.grad_remove(&mut g_ana).expect("demb_full");
            let head_g_ana = head.extract_grads(&mut g_ana);

            // Exact full-vocabulary Burn autograd reference.
            let (y_safe_cpu, valid_cpu, valid_count) = PretrainMtp1::build_mtp1_targets(
                &y_cpu,
                &layout.docs_cpu,
                batch,
                seq_len,
                bos,
                cfg.output_vocab,
            );
            assert_eq!(mtp.valid_count, valid_count);

            let h_ref = h_base.clone().detach().require_grad();
            let emb_ref = emb_base.clone().detach().require_grad();
            let emb_lm_ref = emb_ref.clone().slice([0..cfg.output_vocab, 0..cfg.d]);
            let h_mtp_ref = head.forward_hidden(h_ref.clone(), &emb_ref, &y_cpu, AmpPrecision::F32);
            let logits = h_mtp_ref.reshape([m, cfg.d]).matmul(emb_lm_ref.transpose());
            let max_l = logits.clone().max_dim(1);
            let lse = max_l.clone().squeeze_dim::<1>(1)
                + (logits.clone() - max_l)
                    .exp()
                    .sum_dim(1)
                    .squeeze_dim::<1>(1)
                    .log();
            let y_idx = Tensor::<1, Int>::from_data(
                TensorData::new(y_safe_cpu.iter().map(|&v| v as i32).collect(), [m]),
                &dev,
            );
            let target = logits
                .gather(1, y_idx.unsqueeze_dim::<2>(1))
                .squeeze_dim::<1>(1);
            let valid_t = Tensor::<1>::from_data(TensorData::new(valid_cpu, [m]), &dev);
            let ref_nll = ((lse - target) * valid_t)
                .sum()
                .div_scalar(valid_count as f32);

            let nll_diff = (mtp.mtp_nll.clone().into_scalar::<f32>()
                - ref_nll.clone().into_scalar::<f32>())
            .abs();
            assert!(
                nll_diff < 1e-6,
                "chunk={chunk}: mtp_nll diff={nll_diff:e} >= 1e-6"
            );

            let mut g_ref = (ref_nll * loss_scale_times_weight).backward();
            let dh_trunk_ref = h_ref.grad_remove(&mut g_ref).expect("dh_trunk_ref");
            let demb_full_ref = emb_ref.grad_remove(&mut g_ref).expect("demb_full_ref");
            let head_g_ref = head.extract_grads(&mut g_ref);

            assert!(max_abs_diff("dh_trunk", &dh_trunk_ana, &dh_trunk_ref) < 1e-5);
            assert!(max_abs_diff("demb_full", &demb_full_ana, &demb_full_ref) < 1e-5);
            assert!(
                max_abs_diff(
                    "demb_lm_slice",
                    &mtp.demb_lm,
                    &demb_full_ref.clone().slice([0..cfg.output_vocab, 0..cfg.d])
                ) < 1e-5
            );
            // Input-only BOS row must receive identically zero gradient (detached e_next).
            let bos_row = demb_full_ana
                .slice([cfg.output_vocab..cfg.vocab, 0..cfg.d])
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            assert!(
                bos_row.iter().all(|&v| v == 0.0),
                "BOS embedding row leaked non-zero gradient through e_next"
            );

            let d_norm_h_ana = head_g_ana.get::<1>(head.norm_h.gamma.id).expect("d_norm_h");
            let d_norm_h_ref = head_g_ref
                .get::<1>(head.norm_h.gamma.id)
                .expect("d_norm_h_ref");
            let d_norm_e_ana = head_g_ana.get::<1>(head.norm_e.gamma.id).expect("d_norm_e");
            let d_norm_e_ref = head_g_ref
                .get::<1>(head.norm_e.gamma.id)
                .expect("d_norm_e_ref");
            let d_proj_ana = head_g_ana.get::<2>(head.proj.weight.id).expect("d_proj");
            let d_proj_ref = head_g_ref
                .get::<2>(head.proj.weight.id)
                .expect("d_proj_ref");
            let d_norm_out_ana = head_g_ana
                .get::<1>(head.norm_out.gamma.id)
                .expect("d_norm_out");
            let d_norm_out_ref = head_g_ref
                .get::<1>(head.norm_out.gamma.id)
                .expect("d_norm_out_ref");

            assert!(max_abs_diff("d_norm_h", &d_norm_h_ana, &d_norm_h_ref) < 1e-5);
            assert!(max_abs_diff("d_norm_e", &d_norm_e_ana, &d_norm_e_ref) < 1e-5);
            assert!(max_abs_diff("d_proj", &d_proj_ana, &d_proj_ref) < 1e-5);
            assert!(max_abs_diff("d_norm_out", &d_norm_out_ana, &d_norm_out_ref) < 1e-5);
        }
    }

    #[test]
    fn mtp1_optimizer_reduces_t_plus_2_loss_cleanly() {
        let dev = Device::flex().autodiff();
        dev.seed(123);

        let cfg = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&cfg, &dev);
        // Verify PretrainMtp1 leaves KoraModel's exact census untouched.
        assert_eq!(model.census(), cfg.expected_full_counts());

        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let mut head = PretrainMtp1::new(&cfg, &dev);
        let mut opt = Mtp1Optimizer::new();

        let batch = 2usize;
        let seq_len = 12usize;
        let x_cpu = vec![
            0, 5, 9, 13, 17, 21, 0, 4, 8, 12, 16, 20, // batch 0
            0, 3, 6, 9, 12, 15, 18, 21, 0, 7, 14, 28, // batch 1
        ];
        let y_cpu = vec![
            5, 9, 13, 17, 21, 0, 4, 8, 12, 16, 20, 24, // batch 0
            3, 6, 9, 12, 15, 18, 21, 0, 7, 14, 28, 35, // batch 1
        ];
        let ids = Tensor::<2, Int>::from_data(
            TensorData::new(x_cpu.iter().map(|&v| v as i32).collect(), [batch, seq_len]),
            &dev,
        );
        let layout = DocumentLayout::build(
            &x_cpu,
            &y_cpu,
            batch,
            seq_len,
            cfg.bos_id,
            cfg.vocab as u32,
            &rope,
            &dev,
        );

        let mut losses = Vec::with_capacity(5);
        for step in 0..5usize {
            let amp_scale = if step == 0 { 1.0f32 } else { 8.0f32 };
            let (h_trunk, _, _, _, _) = model.forward_features(
                ids.clone(),
                &layout,
                &loads,
                None,
                0.0,
                false,
                AmpPrecision::F32,
            );
            let emb_full = model.emb.val();
            let emb_lm = emb_full.clone();

            let (h_mtp, mtp) = head
                .forward_and_ce_grads(
                    &h_trunk,
                    &emb_full,
                    &emb_lm,
                    &y_cpu,
                    &layout.docs_cpu,
                    cfg.bos_id,
                    8,
                    amp_scale * DEFAULT_MTP_WEIGHT,
                    AmpPrecision::F32,
                )
                .expect("expected valid MTP-1 targets on Mini batch");
            let nll = mtp.mtp_nll.into_scalar::<f32>();
            assert!(nll.is_finite(), "step {step}: non-finite mtp_nll={nll}");
            losses.push(nll);

            let proxy = (h_mtp * mtp.dh_mtp).sum() + (emb_lm * mtp.demb_lm).sum();
            let mut raw_grads = proxy.backward();
            let mtp_grads = head.extract_grads(&mut raw_grads);
            let model_grads = GradientsParams::from_grads(raw_grads, &model);

            // Confirm gradients flowed cleanly into both KoraModel and PretrainMtp1.
            let g_sq = Mtp1Optimizer::grads_sq_norm(&head, &mtp_grads, &dev).into_scalar::<f32>();
            assert!(
                g_sq.is_finite() && g_sq > 0.0,
                "step {step}: invalid MTP grad sq norm {g_sq}"
            );
            assert!(
                model_grads.get::<2>(model.emb.id).is_some()
                    && model_grads.get::<1>(model.final_norm.gamma.id).is_some(),
                "step {step}: unified backward must populate trunk and emb_lm gradients"
            );

            // Exercise both unscaled (`step`) and scaled (`step_with_grad_scale`) paths.
            head = if step == 0 {
                opt.step(1e-2, head, mtp_grads)
            } else {
                opt.step_with_grad_scale(1e-2, 1.0 / amp_scale, head, mtp_grads)
            };
            assert_module_finite(&head);
        }

        assert_eq!(opt.step_count, 5);
        for w in losses.windows(2) {
            assert!(
                w[1] < w[0],
                "expected strictly decreasing mtp_nll across 5 steps, got {losses:?}"
            );
        }
    }
}
