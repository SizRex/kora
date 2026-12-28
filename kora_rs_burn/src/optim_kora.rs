//! Exact Kora v3.0 `Optim510M` implementation in Burn 0.22.1:
//! - `KoraSchedule`: 510M WSD or Arena D3 cosine, D2 control taper, load balancing and E2.
//! - `NorMuon`: Nesterov EMA + exact `polar5` (step-0 tighter spectral norm bound + step 3-4
//!   adaptive energy interpolation) + `normalize_rows` (`row_ema` 0.05) + E5 `block_polar`
//!   (per-head Q, split K/V, per-head semantic.query) + 3D MoE experts + Cautious Weight Decay.
//! - `BalancedNesterov`: 11-step alternating row/col Sinkhorn (`SINK_GAMMA=0.98`) with
//!   D1 soft-SNR + BOS-safe `emb.weight` centering (`mean_relax=0.10`) and
//!   E4 HashGuard (4-slice hit-normalized SNR + SNR-gated collision decay `0.004/0.015`).
//! - 8-group `AdamW` (`canon x10`, `control x8`, `values x5`, `control_vec x4`, `keys x2`, ...)
//!   + `id_logits` anchor + `sem_biases` decay + E5 `e5_anchor_hc_projs_` (`ceiling=0.50`).
//! - Exact `SpikeOnlyZClip` (ZClip-4 caps: `vocab=0.85`, `trunk_adam=0.65`, `ptr_vec=0.90`, `hc_route=0.55`).
//! - `TriSWA` (scale-safe 3% `[128, 4096]`, streaming CPU `tri_linear` + `tri_quad` averages).
//! - `DynamicGradScaler` for safe FP16 AMP training on Vulkan/CUDA.

use std::collections::{BTreeMap, HashMap};
use std::f32::consts::FRAC_PI_2;
use std::io;
use std::path::Path;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::optim::GradientsParams;
use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData};

use crate::config::{AmpPrecision, ArchMode, KoraConfig};
use crate::dynamics::{E2_LAM_MAX, E2_RAMP_END, E2_START_FRAC, KoraLoadStates};
use crate::kbin::{
    KbinArchive, KbinPayload, KbinTensor, KbinWriter, load_pytorch_weights_strict,
    pytorch_weight_shapes, snapshot_pytorch_weights,
};
use crate::model::KoraModel;
use crate::optim_v31::{PolarExpressConfig, PolarExpressStep};

pub const MUON_PEAK: f64 = 0.02;
pub const ADAM_PEAK: f64 = 4e-4;
const NESTEROV_EMA_WEIGHT: f32 = 0.05;
pub const MUON_MOMENTUM: f32 = 1.0 - NESTEROV_EMA_WEIGHT;
pub const FAST_QUINTIC: (f32, f32, f32) = (3.4445, -4.7750, 2.0315);
pub const REFINE_QUINTIC: (f32, f32, f32) = (15.0 / 8.0, -5.0 / 4.0, 3.0 / 8.0);
pub const BALANCE_K: usize = 11;
pub const BALANCE_TAU: f32 = 1e-3;
pub const BALANCE_EPS: f32 = 1e-20;
pub const SINK_GAMMA: f64 = 0.98;

pub const ZCLIP4_CAPS: [(&str, f32); 4] = [
    ("vocab", 0.85),
    ("trunk_adam", 0.65),
    ("ptr_vec", 0.90),
    ("hc_route", 0.55),
];

pub fn swa_window_size(steps: usize, scale_safe: bool) -> usize {
    if scale_safe {
        let w = ((steps as f64) * 0.03).round_ties_even() as usize;
        steps.min(w.clamp(128, 4096))
    } else {
        let w = ((steps as f64) * 0.015).round_ties_even() as usize;
        steps.min(w.clamp(16, 128).max(1))
    }
}

pub fn muon_multiplier(rows: usize, cols: usize) -> f64 {
    let base = MUON_PEAK / ADAM_PEAK; // 50.0
    base * ((rows as f64 / cols as f64).max(1.0)).sqrt()
}

/// Stable numeric codes are part of the optimizer checkpoint contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ScheduleKind {
    Wsd510M = 0,
    CosineArena = 1,
}

const WSD_SNAPS: usize = 16;
// Legacy selector for the Arena constructor. Its actual count depends on the stride.
const ARENA_SNAPS: usize = 18;
const ARENA_INTERVALS: usize = 16;

/// One-based constant-token schedules for the flagship and Arena trainers.
#[derive(Clone, Debug)]
pub struct KoraSchedule {
    pub kind: ScheduleKind,
    pub steps: usize,
    pub batch_tokens: usize,
    pub floor: f64,
    pub warmup: f64,
    pub decay: f64,
    pub v30_dynamics: bool,
    pub adam_peak: f64,
}

impl KoraSchedule {
    pub fn new(steps: usize, batch_tokens: usize, v30_dynamics: bool) -> Self {
        Self {
            kind: ScheduleKind::Wsd510M,
            steps: steps.max(1),
            batch_tokens: batch_tokens.max(1),
            floor: 0.020,
            warmup: 0.03,
            decay: 0.15,
            v30_dynamics,
            adam_peak: ADAM_PEAK,
        }
    }

    pub fn new_arena_cosine(steps: usize, batch_tokens: usize, v30_dynamics: bool) -> Self {
        Self {
            kind: ScheduleKind::CosineArena,
            decay: 0.20,
            ..Self::new(steps, batch_tokens, v30_dynamics)
        }
    }

    fn tri_swa(&self) -> TriSwa {
        let max_snaps = match self.kind {
            ScheduleKind::Wsd510M => WSD_SNAPS,
            ScheduleKind::CosineArena => ARENA_SNAPS,
        };
        TriSwa::new_with_max_snaps(self.steps, self.v30_dynamics, max_snaps)
    }

    pub fn warm_steps(&self) -> usize {
        let warm = (self.steps as f64 * self.warmup).round_ties_even() as usize;
        match self.kind {
            ScheduleKind::Wsd510M => self.steps.min(warm.max(1)),
            ScheduleKind::CosineArena => (self.steps / 3).min(warm.max(50)).max(1),
        }
    }

    /// Last step before the regularizer cooldown. Arena LR already follows a cosine.
    pub fn stable_end(&self) -> usize {
        if self.kind == ScheduleKind::CosineArena {
            return self.steps - self.steps.div_ceil(5);
        }
        let warm = self.warm_steps();
        let raw = ((self.steps as f64) * (1.0 - self.decay)).round_ties_even() as usize;
        raw.min(self.steps.saturating_sub(1)).max(warm)
    }

    pub fn bias_base(&self) -> f32 {
        if self.kind == ScheduleKind::CosineArena {
            return 0.025;
        }
        let total_tokens = (self.steps as f64) * (self.batch_tokens as f64);
        let scaled = 0.025 * (1_000_000_000.0 / total_tokens.max(1_000_000_000.0)).sqrt();
        scaled.clamp(0.003, 0.025) as f32
    }

    pub fn bias_freeze_start(&self) -> usize {
        if self.kind == ScheduleKind::CosineArena {
            return self.steps + 1;
        }
        let start = self.stable_end();
        let decay_steps = self.steps.saturating_sub(start);
        let swa_win = swa_window_size(self.steps, self.v30_dynamics);
        if decay_steps > swa_win {
            let tail = swa_win.max(((0.03 * decay_steps as f64).round_ties_even()) as usize);
            (start + 1).max(self.steps + 1 - tail)
        } else {
            self.steps + 1
        }
    }

    pub fn at(&self, step: usize) -> StepRates {
        assert!(
            step >= 1 && step <= self.steps,
            "step {step} out of 1..={}",
            self.steps
        );
        if self.kind == ScheduleKind::CosineArena {
            return self.arena_at(step);
        }
        let warm = self.warm_steps();
        let start = self.stable_end();
        let u = ((step as f64 - start as f64) / ((self.steps - start).max(1) as f64)).max(0.0);
        let remaining = 0.5 * (1.0 + (std::f64::consts::PI * u).cos());

        let (phase, factor) = if step <= warm {
            ("warmup", step as f64 / warm as f64)
        } else if step <= start {
            ("stable", 1.0)
        } else {
            ("decay", self.floor + (1.0 - self.floor) * remaining)
        };

        let taper_start = warm.max(((0.15 * start as f64).round_ties_even()) as usize);
        let taper_end = if start > taper_start {
            start
        } else {
            self.steps
        };
        let prog = ((step as f64 - taper_start as f64) / ((taper_end - taper_start).max(1) as f64))
            .clamp(0.0, 1.0);
        let taper = 0.5 * (1.0 - (std::f64::consts::PI * prog).cos());

        let base_rate = self.bias_base();
        let bias_rate = if step <= start {
            base_rate
        } else {
            let freeze_at = self.bias_freeze_start();
            if freeze_at <= self.steps {
                if step >= freeze_at {
                    0.0
                } else {
                    let v = (step - start) as f64 / (freeze_at - start).max(1) as f64;
                    (base_rate as f64 * 0.5 * (1.0 + (std::f64::consts::PI * v).cos())) as f32
                }
            } else {
                (base_rate as f64 * remaining) as f32
            }
        };

        let e2_lambda = if self.v30_dynamics {
            let p = step as f32 / self.steps as f32;
            if p < E2_START_FRAC {
                0.0
            } else if p < E2_RAMP_END {
                let ur = (p - E2_START_FRAC) / (E2_RAMP_END - E2_START_FRAC).max(1e-6);
                E2_LAM_MAX * (FRAC_PI_2 * ur).sin().powi(2) * (remaining as f32)
            } else {
                E2_LAM_MAX * (remaining as f32)
            }
        } else {
            0.0
        };

        StepRates {
            step,
            phase,
            factor,
            taper,
            remaining,
            bias_rate,
            e2_lambda,
            adam_peak: self.adam_peak,
        }
    }

    fn arena_at(&self, step: usize) -> StepRates {
        use std::f64::consts::PI;

        let warm = self.warm_steps();
        let p = step as f64 / self.steps as f64;
        // v27_optim.schedule_factor_v27: cosine from warmup, then D3 tail polish.
        let (phase, factor) = if step <= warm {
            ("warmup", step as f64 / warm as f64)
        } else {
            let angle = PI * (step - warm) as f64 / (self.steps - warm) as f64;
            let base = 0.55 + 0.45 * angle.cos();
            let factor = if p <= 0.85 {
                base
            } else {
                let u = ((p - 0.85) / 0.15).min(1.0);
                let polish = 0.5 * (1.0 - (PI * u.powf(1.8)).cos());
                base * (1.0 - (1.0 - self.floor / 0.10) * polish)
            };
            (if p <= 0.80 { "cosine" } else { "decay" }, factor)
        };

        // D2 uses token counts, including the 4B cap on long runs.
        let wake = (0.70 * self.steps as f64 * self.batch_tokens as f64).min(4e9);
        let start = 0.15 * wake;
        let tokens = step as f64 * self.batch_tokens as f64;
        let u = ((tokens - start) / (wake - start).max(1.0)).clamp(0.0, 1.0);
        let taper = 0.5 * (1.0 - (PI * u).cos());

        // H3 dropout and anchor start cooling at 80%. E2 keeps its own 85% tail.
        let remaining = if p <= 0.80 {
            1.0
        } else {
            1.0 - 0.5 * (1.0 - (PI * (p - 0.80) / self.decay).cos())
        };
        StepRates {
            step,
            phase,
            factor,
            taper,
            remaining,
            bias_rate: self.bias_base(),
            e2_lambda: if self.v30_dynamics {
                crate::dynamics::e2_lambda(step, self.steps)
            } else {
                0.0
            },
            adam_peak: self.adam_peak,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StepRates {
    pub step: usize,
    pub phase: &'static str,
    pub factor: f64,
    pub taper: f64,
    pub remaining: f64,
    pub bias_rate: f32,
    pub e2_lambda: f32,
    pub adam_peak: f64,
}

impl StepRates {
    pub fn group_multiplier(&self, group_name: &str, start_mult: f64) -> f64 {
        match group_name {
            "canon" => start_mult + self.taper * (2.5 - start_mult),
            "control" | "control_vec" => start_mult + self.taper * (1.5 - start_mult),
            _ => start_mult,
        }
    }

    pub fn lr(&self, group_name: &str, start_mult: f64) -> f64 {
        self.adam_peak * self.factor * self.group_multiplier(group_name, start_mult)
    }

    /// Synchronize model dropout and base anchor with the regularizer cooldown.
    pub fn apply_regularizers(&self, model: &mut KoraModel, base_cfg: &KoraConfig) {
        let rem = self.remaining as f32;
        if let Some(ref mut mem) = model.memory {
            mem.dropout = base_cfg.dropout * rem;
        }
        if let Some(ref mut ptr) = model.pointer {
            ptr.pointer_dropout = base_cfg.pointer_dropout * rem;
        }
        model.base_anchor = 0.01 + (base_cfg.base_anchor - 0.01) * rem;
    }
}

// ============================================================================
// Exact FP32 NorMuon (`polar5` + `normalize_rows` + `block_polar` + CWD)
// ============================================================================

/// ReferenceNorMuon and BalancedNesterov both use two torch.lerp operations.
/// Python computes the first coefficient before casting it to FP32. For the
/// lookahead, lerp with weight >= 0.5 interpolates from the updated buffer.
fn nesterov_lookahead<const D: usize>(mom: &mut Tensor<D>, grad: Tensor<D>) -> Tensor<D> {
    if crate::kernels::is_cube_device(&grad.device()) {
        let grad = if grad.dtype() == DType::F32 {
            grad
        } else {
            grad.cast(FloatDType::F32)
        };
        let (m_new, look) = crate::kernels_optim::nesterov_lookahead_cube(
            mom.clone(),
            grad,
            NESTEROV_EMA_WEIGHT,
            1.0 - MUON_MOMENTUM,
        );
        *mom = m_new.detach();
        return look;
    }
    *mom = (mom.clone() + (grad.clone() - mom.clone()) * NESTEROV_EMA_WEIGHT).detach();
    mom.clone() + (grad - mom.clone()) * (1.0 - MUON_MOMENTUM)
}

/// Exact 5-step quintic polar orthogonalization matching `_optim_math.polar5` on `[N, R, C]`.
pub fn polar5_3d(g: Tensor<3>) -> Tensor<3> {
    polar5_cached(g, &mut HashMap::new(), AmpPrecision::F32)
}

fn polar5_cached(
    g: Tensor<3>,
    eyes: &mut HashMap<usize, Tensor<3>>,
    amp: AmpPrecision,
) -> Tensor<3> {
    let [_n, rows, cols] = g.dims();
    let dev = g.device();
    // Per-matrix Frobenius normalization: zero matrix stays zero
    let norm = g
        .clone()
        .powf_scalar(2.0)
        .sum_dim(2)
        .sum_dim(1)
        .sqrt()
        .clamp_min(1e-7); // [N, 1, 1]
    let mut x = g / norm;
    let tall = rows > cols;
    if tall {
        x = x.swap_dims(1, 2);
    }
    let short = rows.min(cols);

    let eye = eyes
        .entry(short)
        .or_insert_with(|| {
            let mut v = vec![0.0f32; short * short];
            for i in 0..short {
                v[i * short + i] = 1.0;
            }
            Tensor::<3>::from_data(TensorData::new(v, [1, short, short]), &dev)
        })
        .clone();

    let mm = |a: Tensor<3>, b: Tensor<3>| -> Tensor<3> {
        if amp != AmpPrecision::F32 {
            let op = amp.operand();
            a.cast(op).matmul(b.cast(op)).cast(FloatDType::F32)
        } else {
            a.matmul(b)
        }
    };

    for i in 0..5usize {
        let (a, b, c) = FAST_QUINTIC;
        if amp != AmpPrecision::F32 {
            let op = amp.operand();
            let x16 = x.clone().cast(op);
            let gram = x16
                .clone()
                .matmul(x16.clone().swap_dims(1, 2))
                .cast(FloatDType::F32);
            let g16 = gram.clone().cast(op);
            let square = g16.clone().matmul(g16).cast(FloatDType::F32);
            if i == 0 {
                let sq_norm = square
                    .clone()
                    .powf_scalar(2.0)
                    .sum_dim(2)
                    .sum_dim(1)
                    .sqrt()
                    .clamp_min(1e-12); // [N, 1, 1]
                let scale = sq_norm.powf_scalar(-0.25) * 0.97;
                let s2 = scale.clone().powf_scalar(2.0);
                let s4 = s2.clone().powf_scalar(2.0);
                x = x * scale;
                let corr = gram * (s2 * b) + square * (s4 * c);
                let xs16 = x.clone().cast(op);
                x = x * a + corr.cast(op).matmul(xs16).cast(FloatDType::F32);
            } else if i >= 3 {
                // energy = mean(diag(gram)) per batch item: [N, 1, 1]
                let energy = (gram.clone() * eye.clone())
                    .sum_dim(2)
                    .sum_dim(1)
                    .div_scalar(short as f32);
                let expansion = ((energy.neg() + 0.80) / 0.30).clamp(0.0, 1.0);
                let a0 = expansion.clone() * (FAST_QUINTIC.0 - REFINE_QUINTIC.0) + REFINE_QUINTIC.0;
                let a1 = expansion.clone() * (FAST_QUINTIC.1 - REFINE_QUINTIC.1) + REFINE_QUINTIC.1;
                let a2 = expansion * (FAST_QUINTIC.2 - REFINE_QUINTIC.2) + REFINE_QUINTIC.2;
                let corr = gram * a1 + square * a2;
                x = x * a0 + corr.cast(op).matmul(x16).cast(FloatDType::F32);
            } else {
                let corr = gram * b + square * c;
                x = x * a + corr.cast(op).matmul(x16).cast(FloatDType::F32);
            }
        } else {
            let gram = mm(x.clone(), x.clone().swap_dims(1, 2)); // [N, short, short]
            if i == 0 {
                let square = mm(gram.clone(), gram.clone());
                let sq_norm = square
                    .clone()
                    .powf_scalar(2.0)
                    .sum_dim(2)
                    .sum_dim(1)
                    .sqrt()
                    .clamp_min(1e-12); // [N, 1, 1]
                let scale = sq_norm.powf_scalar(-0.25) * 0.97;
                let s2 = scale.clone().powf_scalar(2.0);
                let s4 = s2.clone().powf_scalar(2.0);
                x = x * scale;
                let corr = gram * (s2 * b) + square * (s4 * c);
                x = x.clone() * a + mm(corr, x);
            } else if i >= 3 {
                // energy = mean(diag(gram)) per batch item: [N, 1, 1]
                let energy = (gram.clone() * eye.clone())
                    .sum_dim(2)
                    .sum_dim(1)
                    .div_scalar(short as f32);
                let expansion = ((energy.neg() + 0.80) / 0.30).clamp(0.0, 1.0);
                let a0 = expansion.clone() * (FAST_QUINTIC.0 - REFINE_QUINTIC.0) + REFINE_QUINTIC.0;
                let a1 = expansion.clone() * (FAST_QUINTIC.1 - REFINE_QUINTIC.1) + REFINE_QUINTIC.1;
                let a2 = expansion * (FAST_QUINTIC.2 - REFINE_QUINTIC.2) + REFINE_QUINTIC.2;
                let square = mm(gram.clone(), gram.clone());
                let corr = gram * a1 + square * a2;
                x = x.clone() * a0 + mm(corr, x);
            } else {
                let square = mm(gram.clone(), gram.clone());
                let corr = gram * b + square * c;
                x = x.clone() * a + mm(corr, x);
            }
        }
    }

    if tall { x.swap_dims(1, 2) } else { x }
}

/// Fast 4-step minimax Polar-Express orthogonalization on `[N, R, C]` using
/// `PolarExpressConfig::balanced_4step()` (12 batched GEMMs vs 15 for `polar5`, no `eye` mask).
///
/// When `amp` is reduced (`F16`/`BF16`) on CubeCL devices, keeps all 4 iterations resident in
/// reduced precision (1 cast in + 1 cast out instead of 25 casts) by pre-scaling `x_init` in F32
/// so `gram` and `square` stay `O(1)` without F16 subnormal underflow or rank-1 overflow.
fn polar_express4_cached(g: Tensor<3>, amp: AmpPrecision) -> Tensor<3> {
    let cfg = PolarExpressConfig::balanced_4step();
    let [_n, rows, cols] = g.dims();
    let dev = g.device();
    let reduced = amp != AmpPrecision::F32
        && crate::kernels::is_cube_device(&dev)
        && dev.supports_dtype(amp.operand());
    let g = if g.dtype() == DType::F32 {
        g
    } else {
        g.cast(FloatDType::F32)
    };
    let tall = rows > cols;
    // Per-matrix Frobenius normalization: zero matrix stays zero
    let norm = g
        .clone()
        .powf_scalar(2.0)
        .sum_dim(2)
        .sum_dim(1)
        .sqrt()
        .clamp_min(cfg.eps); // [N, 1, 1]

    if reduced {
        let op = amp.operand();
        let short = rows.min(cols);
        // Step 0 divides by ||(X X^T)^2||_F^(1/4) / safety_factor, so pre-scaling by
        // scale_init is mathematically invariant while lifting gram and square to O(1).
        // Cap F16 scale_init at 14.0 so even a worst-case 1-row matrix keeps
        // max(square) <= 14^4 = 38,416 < 65,504 (zero F16 overflow).
        let scale_init = if op == FloatDType::F16 {
            (short as f32).sqrt().min(14.0)
        } else {
            (short as f32).sqrt()
        };
        let mut x_init = g * (norm.recip() * scale_init);
        if tall {
            x_init = x_init.swap_dims(1, 2);
        }
        let mut x = x_init.cast(op);

        for (i, &PolarExpressStep { a, b, c }) in cfg.steps.iter().enumerate() {
            let gram = x.clone().matmul(x.clone().swap_dims(1, 2)); // [N, short, short] in op
            let square = gram.clone().matmul(gram.clone()); // [N, short, short] in op
            if i == 0 {
                // Compute Schatten-8 normalization scalar in F32 on step 0 only.
                let sq_norm = square
                    .clone()
                    .cast(FloatDType::F32)
                    .powf_scalar(2.0)
                    .sum_dim(2)
                    .sum_dim(1)
                    .sqrt()
                    .clamp_min(1e-12); // [N, 1, 1]
                let mut scale = sq_norm.powf_scalar(-0.25) * cfg.safety_factor;
                if op == FloatDType::F16 {
                    // Keep s2*b and s4*c strictly finite in F16 on zero/sub-eps tiles
                    // (7.5^4 * 18.09 < 65,504); all normal tiles have scale <= 2.7.
                    scale = scale.clamp_max(7.5);
                }
                let s2 = scale.clone().powf_scalar(2.0);
                let s4 = s2.clone().powf_scalar(2.0);
                let s2_b = (s2 * b).cast(op);
                let s4_c = (s4 * c).cast(op);
                let scale_op = scale.clone().cast(op);
                let scale_a = (scale * a).cast(op);
                let corr = gram * s2_b + square * s4_c;
                // Fold `scale` into the final step-0 combine to avoid a full-bank x*scale pass.
                x = x.clone() * scale_a + corr.matmul(x) * scale_op;
            } else {
                let corr = gram.mul_scalar(b) + square.mul_scalar(c);
                x = x.clone().mul_scalar(a) + corr.matmul(x);
            }
        }

        let x = if tall { x.swap_dims(1, 2) } else { x };
        return x.cast(FloatDType::F32);
    }

    let mut x = g / norm;
    if tall {
        x = x.swap_dims(1, 2);
    }

    for (i, &PolarExpressStep { a, b, c }) in cfg.steps.iter().enumerate() {
        let gram = x.clone().matmul(x.clone().swap_dims(1, 2)); // [N, short, short]
        let square = gram.clone().matmul(gram.clone());
        let corr = if i == 0 {
            // Reuse both products for Schatten-8 normalization, including zero tiles.
            let sq_norm = square
                .clone()
                .powf_scalar(2.0)
                .sum_dim(2)
                .sum_dim(1)
                .sqrt()
                .clamp_min(1e-12); // [N, 1, 1]
            let scale = sq_norm.powf_scalar(-0.25) * cfg.safety_factor;
            let s2 = scale.clone().powf_scalar(2.0);
            let s4 = s2.clone().powf_scalar(2.0);
            x = x * scale;
            gram * (s2 * b) + square * (s4 * c)
        } else {
            gram * b + square * c
        };
        x = x.clone() * a + corr.matmul(x);
    }

    if tall { x.swap_dims(1, 2) } else { x }
}

/// Exact row-wise RMS normalization with norm preservation matching `_optim_math.normalize_rows`.
/// `polar`: `[N, R, C]`, `ema`: `[N, R, 1]`. Returns `(normalized_polar, updated_ema)`.
pub fn normalize_rows_3d(polar: Tensor<3>, ema: Tensor<3>) -> (Tensor<3>, Tensor<3>) {
    let energy = polar.clone().powf_scalar(2.0).mean_dim(2); // [N, R, 1]
    let new_ema = (ema.clone() + (energy.clone() - ema) * 0.05).detach();
    let inv = (new_ema.clone().clamp_min(0.0).sqrt() + 1e-8).recip(); // [N, R, 1]
    let denom = (energy.clone() * inv.clone().powf_scalar(2.0))
        .sum_dim(1)
        .clamp_min(1e-30); // [N, 1, 1]
    let ratio = (energy.sum_dim(1) / denom).sqrt(); // [N, 1, 1]
    (polar * (inv * ratio), new_ema)
}

/// Exact 11-step alternating row/col Sinkhorn matching `_optim_math.balance_direction` on `[R, C]`.
pub fn balance_direction_2d(lookahead: Tensor<2>) -> Tensor<2> {
    if crate::kernels::is_cube_device(&lookahead.device()) {
        return crate::kernels_optim::balance_direction_2d_cube(lookahead);
    }
    let [_r, c] = lookahead.dims();
    let rho = lookahead.clone().powf_scalar(2.0).sum_dim(1).sqrt(); // [R, 1]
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

/// Cautious weight decay mask: shrink only weights aligned with the update direction (`w * u > 0`).
fn cautious_source_2d(weight: Tensor<2>, direction: Tensor<2>) -> Tensor<2> {
    let aligned = (weight.clone() * direction).greater_elem(0.0).float();
    weight * aligned
}

fn cautious_source_3d(weight: Tensor<3>, direction: Tensor<3>) -> Tensor<3> {
    let aligned = (weight.clone() * direction).greater_elem(0.0).float();
    weight * aligned
}

// ============================================================================
// Parameter Partitioning & Exact `Optim510M` State
// ============================================================================

#[derive(Clone, Debug)]
pub enum ParamRole {
    /// NorMuon 2D weight stored in Burn `[in, out]` (transposed to PyTorch `[out, in]` for polar5).
    /// `split`: logical E5 head-split slices `(copies, rows, cols)` summing to `out`.
    NorMuon2D {
        out_dim: usize,
        in_dim: usize,
        split: Vec<(usize, usize, usize)>,
        mult: f64,
        wd: f32,
    },
    /// NorMuon 3D MoE expert bank stored in Burn `[E, d1, d2]` (transposed last-2 to PyTorch `[E, out, in]`).
    NorMuon3D {
        experts: usize,
        out_dim: usize,
        in_dim: usize,
        mult: f64,
        wd: f32,
    },
    /// BalancedNesterov (Sinkhorn) on `emb.weight` (D1 soft-SNR + BOS-safe centering) or `memory.tables.{0,1}` (E4 HashGuard).
    Sinkhorn {
        is_vocab: bool,
        e4_wd: f32,
        mult: f64,
    },
    /// AdamW with exact Kora group name, multiplier, and weight decay.
    AdamW {
        group: &'static str,
        mult: f64,
        wd: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZClipBucket {
    Vocab = 0,
    TrunkAdam = 1,
    PtrVec = 2,
    HcRoute = 3,
}

#[derive(Clone, Debug)]
struct ParamMeta {
    name: String,
    dims: Vec<usize>,
    role: ParamRole,
    zclip_bucket: Option<ZClipBucket>,
    is_id_logit: bool,
    is_sem_gate_bias: bool,
    is_hc_proj: bool,
}

struct Muon2DState {
    mom: Tensor<2>,     // PyTorch [out, in]
    row_ema: Tensor<3>, // [1, out, 1]
}

struct Muon3DState {
    mom: Tensor<3>,     // PyTorch [E, out, in]
    row_ema: Tensor<3>, // [E, out, 1]
}

#[derive(Default)]
struct MuonDirections {
    u2d: HashMap<ParamId, Tensor<2>>, // contiguous PyTorch [out, in]
    u3d: HashMap<ParamId, Tensor<3>>, // contiguous PyTorch [E, out, in]
}

/// A batch element is always a whole logical matrix, including after E5 splitting.
struct MuonTile {
    id: ParamId,
    offset: usize,
    look: Tensor<3>,
    ema: Tensor<3>,
}

#[derive(Default)]
struct PolarGroup {
    count: usize,
    tiles: Vec<MuonTile>,
}

impl PolarGroup {
    fn flush(
        &mut self,
        eyes: &mut HashMap<usize, Tensor<3>>,
        amp: AmpPrecision,
        polar_express: bool,
        updates: &mut HashMap<ParamId, Vec<MuonTile>>,
    ) {
        if self.tiles.is_empty() {
            return;
        }
        let mut spans = Vec::new();
        let mut looks = Vec::new();
        let mut emas = Vec::new();
        for tile in self.tiles.drain(..) {
            spans.push((tile.id, tile.offset, tile.look.dims()[0]));
            looks.push(tile.look);
            emas.push(tile.ema);
        }
        let cat = |mut ts: Vec<Tensor<3>>| {
            if ts.len() == 1 {
                ts.pop().unwrap()
            } else {
                Tensor::cat(ts, 0)
            }
        };
        let polar = if polar_express {
            polar_express4_cached(cat(looks), amp)
        } else {
            polar5_cached(cat(looks), eyes, amp)
        };
        let (direction, ema) = normalize_rows_3d(polar, cat(emas));
        let [n, rows, cols] = direction.dims();
        let mut start = 0;
        for (id, offset, copies) in spans {
            let end = start + copies;
            let (u, e) = if copies == n {
                (direction.clone(), ema.clone())
            } else {
                (
                    direction.clone().slice([start..end, 0..rows, 0..cols]),
                    ema.clone().slice([start..end, 0..rows, 0..1]),
                )
            };
            updates.entry(id).or_default().push(MuonTile {
                id,
                offset,
                look: u,
                ema: e,
            });
            start = end;
        }
        debug_assert_eq!(start, self.count);
        self.count = 0;
    }
}

struct AdamWState<const D: usize> {
    m: Tensor<D>,
    v: Tensor<D>,
    step: usize,
}

// Extension parameters never participate in the D2 control taper.
const W14_WD01: ParamRole = ParamRole::AdamW {
    group: "w14_wd01",
    mult: 1.0,
    wd: 0.015,
};
const W14_NODECAY: ParamRole = ParamRole::AdamW {
    group: "w14_nodecay",
    mult: 1.0,
    wd: 0.0,
};

/// Exact `SpikeOnlyZClip` (ZClip-4) matching `optim_510m.SpikeOnlyZClip` 100% on-device.
pub struct SpikeOnlyZClip4 {
    pub mu: [Tensor<1>; 4],
    pub m2: [Tensor<1>; 4],
    pub steps: usize,
    pub fires: [Tensor<1>; 4],
}

impl SpikeOnlyZClip4 {
    pub fn new(device: &Device) -> Self {
        let z = || Tensor::<1>::zeros([1], device);
        Self {
            mu: [z(), z(), z(), z()],
            m2: [z(), z(), z(), z()],
            steps: 0,
            fires: [z(), z(), z(), z()],
        }
    }

    /// Compute bucket norms and (when `bucket_steps` is `Some` and at least one bucket is
    /// present) per-bucket clipping scales `[Tensor<1>; 4]` on-device without mutating gradients.
    /// Reduces each non-empty bucket with a single flat `Tensor::cat(v, 0).sum()` dispatch.
    fn compute_scales<M: Module>(
        &mut self,
        module: &M,
        grads: &GradientsParams,
        meta: &HashMap<ParamId, ParamMeta>,
        bucket_steps: Option<&mut [usize; 4]>,
        precomputed: Option<&HashMap<ParamId, Tensor<1>>>,
        device: &Device,
    ) -> ([Tensor<1>; 4], Option<[Tensor<1>; 4]>) {
        struct NormAcc<'a> {
            grads: &'a GradientsParams,
            meta: &'a HashMap<ParamId, ParamMeta>,
            precomputed: Option<&'a HashMap<ParamId, Tensor<1>>>,
            sq_lists: [Vec<Tensor<1>>; 4],
        }
        impl<'a> ModuleVisitor for NormAcc<'a> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if let Some(m) = self.meta.get(&param.id)
                    && let Some(b) = m.zclip_bucket
                    && let Some(g) = self.grads.get::<D>(param.id)
                {
                    // Ignore stale entries for absent gradients. Cached sums retain visitor order.
                    let sq = self
                        .precomputed
                        .and_then(|norms| norms.get(&param.id))
                        .cloned()
                        .unwrap_or_else(|| g.cast(FloatDType::F32).powf_scalar(2.0).sum());
                    self.sq_lists[b as usize].push(sq);
                }
            }
        }
        let z = || Tensor::<1>::zeros([1], device);
        let mut acc = NormAcc {
            grads,
            meta,
            precomputed,
            sq_lists: std::array::from_fn(|_| Vec::new()),
        };
        module.visit(&mut acc);

        let mut present = [false; 4];
        let sq: [Tensor<1>; 4] = std::array::from_fn(|i| {
            let list = &mut acc.sq_lists[i];
            if list.is_empty() {
                z()
            } else {
                present[i] = true;
                if list.len() == 1 {
                    list.pop().unwrap()
                } else {
                    Tensor::cat(std::mem::take(list), 0).sum()
                }
            }
        });

        let Some(bucket_steps) = bucket_steps.filter(|_| present.iter().any(|&p| p)) else {
            return (sq.map(|s| s.clamp_min(0.0).sqrt().detach()), None);
        };

        self.steps += 1;
        let alpha = 0.97f32;
        let z_thresh = 2.0f32;

        let mut norms = [z(), z(), z(), z()];
        let ones = || Tensor::<1>::ones([1], device);
        let mut scales = [ones(), ones(), ones(), ones()];

        for i in 0..4 {
            if !present[i] {
                continue;
            }
            bucket_steps[i] += 1;
            let active = bucket_steps[i] >= 20;
            let is_first = bucket_steps[i] == 1;
            let cap = ZCLIP4_CAPS[i].1;
            let hard = 1.35 * cap;
            let norm = sq[i].clone().clamp_min(0.0).sqrt();
            let sigma = self.m2[i].clone().clamp_min(1e-12).sqrt();
            let thresh = self.mu[i].clone() + sigma * z_thresh;
            let ceil = if active {
                thresh.clone().clamp_min(cap).clamp_max(hard)
            } else {
                Tensor::<1>::from_data(TensorData::new(vec![hard], [1]), device)
            };
            let scale = (ceil / norm.clone().clamp_min(1e-6)).clamp_max(1.0);
            let fired = scale.clone().lower_elem(1.0).float();
            self.fires[i] = (self.fires[i].clone() + fired).detach();

            let winsor = if active {
                norm.clone().min_pair(thresh)
            } else {
                norm.clone()
            };
            if is_first {
                self.mu[i] = winsor.detach();
                self.m2[i] = Tensor::<1>::zeros([1], device);
            } else {
                let new_mu = self.mu[i].clone() * alpha + winsor.clone() * (1.0 - alpha);
                let diff = winsor - new_mu.clone();
                let new_m2 = self.m2[i].clone() * alpha + diff.powf_scalar(2.0) * (1.0 - alpha);
                self.mu[i] = new_mu.detach();
                self.m2[i] = new_m2.detach();
            }

            norms[i] = norm.detach();
            scales[i] = scale.detach();
        }

        (norms, Some(scales))
    }

    /// Compute bucket norms, apply exact `min(max(cap, mu + 2*sigma), 1.35*cap)` scaling in-place,
    /// and update winsorized EMA (`alpha=0.97`). Returns `[Tensor<1>; 4]` bucket norms on-device.
    #[cfg(test)]
    fn clip<M: Module>(
        &mut self,
        module: &M,
        grads: &mut GradientsParams,
        meta: &HashMap<ParamId, ParamMeta>,
        bucket_steps: Option<&mut [usize; 4]>,
        precomputed: Option<&HashMap<ParamId, Tensor<1>>>,
        device: &Device,
    ) -> [Tensor<1>; 4] {
        let (norms, scales) =
            self.compute_scales(module, grads, meta, bucket_steps, precomputed, device);
        let Some(scales) = scales else {
            return norms;
        };

        struct Scaler<'a> {
            grads: &'a mut GradientsParams,
            meta: &'a HashMap<ParamId, ParamMeta>,
            scales: [Tensor<1>; 4],
        }
        impl<'a> ModuleVisitor for Scaler<'a> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if let Some(m) = self.meta.get(&param.id)
                    && let Some(b) = m.zclip_bucket
                    && let Some(g) = self.grads.remove::<D>(param.id)
                {
                    let sc = self.scales[b as usize].clone().reshape([1; D]);
                    self.grads.register(param.id, g * sc);
                }
            }
        }
        let mut sc = Scaler {
            grads,
            meta,
            scales,
        };
        module.visit(&mut sc);
        norms
    }
}

// ============================================================================
// Scale-Safe Tri-SWA (`tri_linear` + `tri_quad`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct TriSwa {
    pub steps: usize,
    pub scale_safe: bool,
    pub window: usize,
    pub indices: Vec<usize>,
    pub count: usize,
    pub tri_linear: HashMap<String, (Vec<usize>, Vec<f32>)>,
    pub tri_quad: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

fn is_swa_weight(name: &str) -> bool {
    name.starts_with("weight:")
        && ![".ema", ".ema1", ".ema2", "_ema"]
            .iter()
            .any(|suffix| name.ends_with(suffix))
}

impl TriSwa {
    pub fn new(steps: usize, scale_safe: bool) -> Self {
        Self::new_with_max_snaps(steps, scale_safe, WSD_SNAPS)
    }

    pub fn new_with_max_snaps(steps: usize, scale_safe: bool, max_snaps: usize) -> Self {
        let window = swa_window_size(steps, scale_safe);
        let n = max_snaps.min(window);
        let mut indices = Vec::with_capacity(n);
        if max_snaps == ARENA_SNAPS && steps > 0 {
            // Both Arena variants use HorizonCappedTriangularCPUSWA.maybe_record.
            let stride =
                ((window as f64 / ARENA_INTERVALS as f64).round_ties_even() as usize).max(1);
            let start = (steps - window).max(1);
            indices.extend((start..steps).step_by(stride));
            indices.push(steps);
        } else {
            // WSD interpolates a fixed number of observations backwards from the last step.
            for i in 0..n {
                let back = (((n - 1 - i) * (window - 1)) as f64 / (n - 1).max(1) as f64)
                    .round_ties_even() as usize;
                indices.push(steps.saturating_sub(back).max(1));
            }
        }
        Self {
            steps,
            scale_safe,
            window,
            indices,
            count: 0,
            tri_linear: HashMap::new(),
            tri_quad: HashMap::new(),
        }
    }

    pub fn should_record(&self, step: usize) -> bool {
        self.count < self.indices.len() && self.indices[self.count] == step
    }

    fn validate_state(&self) -> Result<(), String> {
        if self.count > self.indices.len()
            || self.indices.iter().any(|&i| i == 0 || i > self.steps)
            || self.indices.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("invalid SWA snapshot plan or count".into());
        }
        if (self.count == 0) != self.tri_linear.is_empty()
            || self.tri_linear.len() != self.tri_quad.len()
        {
            return Err("incomplete SWA averages".into());
        }
        for (name, (shape, linear)) in &self.tri_linear {
            let Some((quad_shape, quad)) = self.tri_quad.get(name) else {
                return Err(format!("missing quadratic SWA average for {name}"));
            };
            if shape != quad_shape
                || linear.len() != quad.len()
                || shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) != Some(linear.len())
            {
                return Err(format!("inconsistent SWA shape for {name}"));
            }
        }
        Ok(())
    }

    /// Streaming CPU FP32 update of `tri_linear` (`2/(j+1)`) and `tri_quad` (`6j/((j+1)(2j+1))`).
    pub fn record(&mut self, model: &KoraModel, loads: &KoraLoadStates, step: usize) -> bool {
        // A run resumed with SWA newly enabled can have missed earlier indices.
        // Skip those dates without counting them as samples or changing past weights.
        while self
            .indices
            .get(self.count)
            .is_some_and(|&next| next < step)
        {
            self.indices.remove(self.count);
        }
        if !self.should_record(step) {
            return false;
        }
        self.count += 1;
        let j = self.count as f32;
        let r_lin = 2.0 / (j + 1.0);
        let r_quad = (6.0 * j) / ((j + 1.0) * (2.0 * j + 1.0));

        // Capture full weights + routing biases purely in RAM (zero disk I/O)
        let arch = snapshot_pytorch_weights(model, loads);

        for (name, t) in arch.tensors {
            if !is_swa_weight(&name) {
                continue;
            }
            let KbinPayload::F32(vals_vec) = t.payload else {
                unreachable!("weight snapshots contain only f32 tensors")
            };
            if self.count == 1 {
                self.tri_linear
                    .insert(name.clone(), (t.shape.clone(), vals_vec.clone()));
                self.tri_quad.insert(name, (t.shape, vals_vec));
            } else {
                if let Some((_, avg)) = self.tri_linear.get_mut(&name) {
                    for (a, &v) in avg.iter_mut().zip(vals_vec.iter()) {
                        *a += r_lin * (v - *a);
                    }
                }
                if let Some((_, avg)) = self.tri_quad.get_mut(&name) {
                    for (a, &v) in avg.iter_mut().zip(vals_vec.iter()) {
                        *a += r_quad * (v - *a);
                    }
                }
            }
        }
        true
    }

    /// Install a named Tri-SWA candidate (`"tri_linear"` or `"tri_quad"`) into `model` & `loads`.
    pub fn install_candidate(
        &self,
        candidate: &str,
        model: &mut KoraModel,
        loads: &mut KoraLoadStates,
        dev: &Device,
    ) -> Result<(), String> {
        let map = match candidate {
            "tri_linear" => &self.tri_linear,
            "tri_quad" => &self.tri_quad,
            other => return Err(format!("unknown TriSWA candidate {other}")),
        };
        if map.is_empty() {
            return Err("TriSWA has no recorded snapshots".into());
        }
        // Preserve current EMAs while replacing all weights & routing biases purely in RAM
        let mut base = snapshot_pytorch_weights(model, loads);
        for (k, (sh, v)) in map {
            if let Some(entry) = base.tensors.get_mut(k) {
                entry.shape = sh.clone();
                entry.payload = KbinPayload::F32(v.clone());
            }
        }
        load_pytorch_weights_strict(&base, model, loads, dev)
    }
}

// ============================================================================
// Dynamic AMP-F16 GradScaler
// ============================================================================

#[derive(Clone, Debug)]
pub struct DynamicGradScaler {
    pub scale: f32,
    pub growth_factor: f32,
    pub backoff_factor: f32,
    pub growth_interval: usize,
    pub good_steps: usize,
    pub skipped_steps: usize,
    pub min_scale: f32,
    pub max_scale: f32,
}

impl DynamicGradScaler {
    pub fn new(init_scale: f32) -> Self {
        assert!(
            init_scale.is_finite() && (1.0..=65536.0).contains(&init_scale),
            "AMP init_scale must be finite and in [1.0, 65536.0], got {init_scale}"
        );
        Self {
            scale: init_scale,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 200,
            good_steps: 0,
            skipped_steps: 0,
            min_scale: 1.0,
            max_scale: 65536.0,
        }
    }

    /// Unscale all gradients by `1 / scale`. Returns `true` if finite (or unchecked);
    /// when `check_finite` is true, checks total grad norm for NaN/Inf and backs off on overflow.
    pub fn unscale_and_check<M: Module>(
        &mut self,
        module: &M,
        grads: &mut GradientsParams,
        check_finite: bool,
        device: &Device,
    ) -> bool {
        self.unscale_impl(module, grads, check_finite, device, None, None)
    }

    /// Return FP32 squared norms for all present gradients, including Muon, after
    /// a single finite check. The map is valid only for this unmodified gradient set.
    pub fn unscale_and_collect_norms<M: Module>(
        &mut self,
        module: &M,
        grads: &mut GradientsParams,
        loss: Option<&Tensor<1>>,
        device: &Device,
    ) -> Option<HashMap<ParamId, Tensor<1>>> {
        let mut squared = HashMap::new();
        self.unscale_impl(module, grads, true, device, loss, Some(&mut squared))
            .then_some(squared)
    }

    /// Check loss and the sum of *all* squared gradients with one host read.
    /// Only publish reusable ZClip reductions when the update can proceed.
    pub fn unscale_with_loss<M: Module>(
        &mut self,
        module: &M,
        grads: &mut GradientsParams,
        loss: Tensor<1>,
        mut opt: Option<&mut Optim510M>,
        device: &Device,
    ) -> bool {
        let finite = self.unscale_impl(
            module,
            grads,
            true,
            device,
            Some(&loss),
            opt.as_deref_mut().map(|opt| &mut opt.unscaled_sq),
        );
        if let Some(opt) = opt {
            opt.unscaled_sq_step =
                (finite && !opt.unscaled_sq.is_empty()).then(|| opt.completed + 1);
        }
        finite
    }

    fn unscale_impl<M: Module>(
        &mut self,
        module: &M,
        grads: &mut GradientsParams,
        check_finite: bool,
        device: &Device,
        loss: Option<&Tensor<1>>,
        mut squared: Option<&mut HashMap<ParamId, Tensor<1>>>,
    ) -> bool {
        if let Some(cache) = &mut squared {
            cache.clear();
        }
        let inv = 1.0 / self.scale;
        let use_cube = crate::kernels::is_cube_device(device);
        struct Unscaler<'a> {
            grads: &'a mut GradientsParams,
            inv: f32,
            use_cube: bool,
            check_finite: bool,
            sq_list: Vec<Tensor<1>>,
            squared: Option<&'a mut HashMap<ParamId, Tensor<1>>>,
        }
        impl<'a> ModuleVisitor for Unscaler<'a> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if let Some(g) = self.grads.remove::<D>(param.id) {
                    if self.use_cube && self.check_finite {
                        let shape = g.dims();
                        let n: usize = shape.iter().product();
                        let g_f32 = if g.dtype() == DType::F32 {
                            g
                        } else {
                            g.cast(FloatDType::F32)
                        };
                        let (ug_flat, sq) = crate::kernels_optim::unscale_and_sq_norm_cube(
                            g_f32.reshape([n]),
                            self.inv,
                        );
                        if let Some(cache) = &mut self.squared {
                            cache.insert(param.id, sq.clone());
                        }
                        self.sq_list.push(sq);
                        self.grads.register(param.id, ug_flat.reshape(shape));
                    } else {
                        let ug = g.cast(FloatDType::F32).mul_scalar(self.inv);
                        if self.check_finite {
                            let sq = ug.clone().powf_scalar(2.0).sum();
                            if let Some(cache) = &mut self.squared {
                                cache.insert(param.id, sq.clone());
                            }
                            self.sq_list.push(sq);
                        }
                        self.grads.register(param.id, ug);
                    }
                }
            }
        }
        let grad_count = grads.len();
        let mut u = Unscaler {
            grads,
            inv,
            use_cube,
            check_finite,
            sq_list: if check_finite {
                Vec::with_capacity(grad_count)
            } else {
                Vec::new()
            },
            squared,
        };
        module.visit(&mut u);

        if check_finite {
            let acc = if u.sq_list.is_empty() {
                Tensor::<1>::zeros([1], device)
            } else if u.sq_list.len() == 1 {
                u.sq_list.pop().unwrap()
            } else {
                Tensor::cat(u.sq_list, 0).sum()
            };
            let finite = match loss {
                Some(loss) => Tensor::cat(vec![acc, loss.clone().cast(FloatDType::F32)], 0)
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("AMP finite check")
                    .iter()
                    .all(|v| v.is_finite()),
                None => acc.into_scalar::<f32>().is_finite(),
            };
            if !finite {
                if let Some(cache) = u.squared {
                    cache.clear();
                }
                self.scale = (self.scale * self.backoff_factor).max(self.min_scale);
                self.good_steps = 0;
                self.skipped_steps += 1;
                return false;
            }
            self.good_steps += 1;
            if self.good_steps >= self.growth_interval {
                self.scale = (self.scale * self.growth_factor).min(self.max_scale);
                self.good_steps = 0;
            }
        }
        true
    }
}

/// Check a scalar loss and every present FP32/BF16 gradient with one host read.
/// The returned FP32 sums of squares are valid for this unmodified gradient set.
pub fn check_finite_and_collect_norms<M: Module>(
    module: &M,
    grads: &GradientsParams,
    loss: &Tensor<1>,
    device: &Device,
) -> Option<HashMap<ParamId, Tensor<1>>> {
    struct Norms<'a> {
        grads: &'a GradientsParams,
        squared: HashMap<ParamId, Tensor<1>>,
        sq_list: Vec<Tensor<1>>,
    }
    impl ModuleVisitor for Norms<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(g) = self.grads.get::<D>(param.id) {
                let g_f32 = if g.dtype() == DType::F32 {
                    g
                } else {
                    g.cast(FloatDType::F32)
                };
                let sq = g_f32.powf_scalar(2.0).sum();
                self.sq_list.push(sq.clone());
                self.squared.insert(param.id, sq);
            }
        }
    }
    let mut norms = Norms {
        grads,
        squared: HashMap::with_capacity(grads.len()),
        sq_list: Vec::with_capacity(grads.len()),
    };
    module.visit(&mut norms);
    let total = if norms.sq_list.is_empty() {
        Tensor::zeros([1], device)
    } else if norms.sq_list.len() == 1 {
        norms.sq_list.pop().unwrap()
    } else {
        Tensor::cat(norms.sq_list, 0).sum()
    };
    (loss.clone().cast(FloatDType::F32) + total)
        .into_scalar::<f32>()
        .is_finite()
        .then_some(norms.squared)
}

// ============================================================================
// Gradient Accumulator (multi-microbatch exact sum across `GradientsParams`)
// ============================================================================

pub fn accumulate_grads<M: Module>(
    module: &M,
    acc: &mut Option<GradientsParams>,
    mut micro: GradientsParams,
    scale: f32,
) {
    struct ScaleAndAdd<'a> {
        dst: &'a mut GradientsParams,
        src: &'a mut GradientsParams,
        scale: f32,
    }
    impl<'a> ModuleVisitor for ScaleAndAdd<'a> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(g) = self.src.remove::<D>(param.id) {
                let gs = if (self.scale - 1.0).abs() > 1e-7 {
                    g.mul_scalar(self.scale)
                } else {
                    g
                };
                if let Some(prev) = self.dst.remove::<D>(param.id) {
                    self.dst.register(param.id, prev + gs);
                } else {
                    self.dst.register(param.id, gs);
                }
            }
        }
    }
    if acc.is_none() {
        *acc = Some(GradientsParams::new());
    }
    let dst = acc.as_mut().unwrap();
    let mut adder = ScaleAndAdd {
        dst,
        src: &mut micro,
        scale,
    };
    module.visit(&mut adder);
}

// ============================================================================
// Complete `Optim510M` Engine
// ============================================================================

pub struct Optim510M {
    pub schedule: KoraSchedule,
    pub v30_dynamics: bool,
    pub bos_safe: bool,
    pub bos_id: usize,
    pub enable_zclip4: bool,
    pub enable_swa: bool,
    pub posttrain_mode: bool,
    /// Matrix multiplication precision for polar orthogonalization (`polar5` / `polar_express4`; default F32, set F16/BF16 in AMP).
    pub polar_precision: AmpPrecision,
    /// Opt-in 4-step minimax Polar-Express orthogonalization (`false` keeps legacy 5-step `polar5`).
    pub polar_express: bool,
    arena_policy: bool,
    swa_shapes: HashMap<String, Vec<usize>>,
    polar_eyes: HashMap<usize, Tensor<3>>,
    muon_order: Vec<ParamId>,
    unscaled_sq: HashMap<ParamId, Tensor<1>>,
    unscaled_sq_step: Option<usize>,
    pub completed: usize,
    pub zclip: SpikeOnlyZClip4,
    zclip_bucket_steps: [usize; 4],
    pub swa: TriSwa,
    meta: HashMap<ParamId, ParamMeta>,
    muon2d: HashMap<ParamId, Muon2DState>,
    muon3d: HashMap<ParamId, Muon3DState>,
    sink_mom: HashMap<ParamId, Tensor<2>>,
    adam1d: HashMap<ParamId, AdamWState<1>>,
    adam2d: HashMap<ParamId, AdamWState<2>>,
    adam3d: HashMap<ParamId, AdamWState<3>>,
}

fn adam_group_spec(name: &str, ndim: usize, numel: usize) -> (&'static str, f64, f32) {
    if name.contains(".canon.") {
        return ("canon", 10.0, 0.0);
    }
    if name == "bank.values.weight" {
        return ("values", 5.0, 0.0);
    }
    if name == "bank.k1" || name == "bank.k2" || name == "bank.u" {
        return ("keys", 2.0, 0.0);
    }
    if name.starts_with("depth.")
        || (name.starts_with("semantic.")
            && (name.ends_with(".gate.weight")
                || name.ends_with(".gate.bias")
                || name.ends_with(".log_tau")))
        || name.starts_with("pointer.witness.")
        || matches!(
            name,
            "pointer.gate.weight"
                | "pointer.gate.bias"
                | "pointer.confidence"
                | "pointer.log_scale"
                | "pointer.beta1"
                | "pointer.beta2"
        )
    {
        if (name.ends_with(".gate.weight") || name.ends_with(".query")) && numel >= 64 {
            return ("control_vec", 4.0, 0.015);
        }
        return ("control", 8.0, 0.0);
    }
    if matches!(
        name,
        "pointer.head_ctrl.bias"
            | "pointer.w_sharp"
            | "pointer.u_cmp"
            | "pointer.self_bias_1"
            | "backout_lam"
            | "backout_beta"
    ) || (name.starts_with("memory.gates.") && name.ends_with(".bias"))
    {
        return ("control_scalar", 1.0, 0.0);
    }
    if ndim <= 1 || name == "pointer.qn_w" || name == "pointer.kn_w" {
        ("scalar", 1.0, 0.0)
    } else {
        ("matrix", 1.0, 0.03)
    }
}

fn uses_arena_policy(schedule: &KoraSchedule, cfg: &KoraConfig) -> bool {
    schedule.kind == ScheduleKind::CosineArena || cfg.output_vocab < cfg.vocab
}

fn kv_split(cfg: &KoraConfig, arena: bool, v30: bool) -> Vec<(usize, usize, usize)> {
    let hd = cfg.head();
    if arena {
        // Arena applies the same per-head polar transform to K and V.
        vec![(2 * cfg.kv, hd, cfg.d)]
    } else if v30 {
        vec![(2, cfg.kv * hd, cfg.d)]
    } else {
        vec![(cfg.kv, hd, cfg.d), (1, cfg.kv * hd, cfg.d)]
    }
}

fn zclip_bucket_for(name: &str, role: &ParamRole, arena: bool) -> Option<ZClipBucket> {
    match role {
        ParamRole::NorMuon2D { .. } | ParamRole::NorMuon3D { .. } => None, // Muon excluded!
        ParamRole::Sinkhorn { is_vocab, .. } => {
            if *is_vocab {
                Some(ZClipBucket::Vocab)
            } else {
                Some(ZClipBucket::TrunkAdam)
            }
        }
        ParamRole::AdamW { group, .. } => {
            // v27 groups both scalar classes as nodecay before testing pointer names.
            if *group == "w14_nodecay" || (arena && matches!(*group, "scalar" | "control_scalar")) {
                Some(ZClipBucket::TrunkAdam)
            } else if *group == "canon" || *group == "control_vec" || name.starts_with("pointer.") {
                Some(ZClipBucket::PtrVec)
            } else if matches!(*group, "scalar" | "values" | "keys") {
                Some(ZClipBucket::TrunkAdam)
            } else {
                Some(ZClipBucket::HcRoute)
            }
        }
    }
}

impl Optim510M {
    pub fn new(
        model: &KoraModel,
        cfg: &KoraConfig,
        schedule: KoraSchedule,
        device: &Device,
    ) -> Self {
        let v30 = schedule.v30_dynamics;
        let is_arena_policy = uses_arena_policy(&schedule, cfg);
        let mut muon_order = Vec::new();
        let mut meta = HashMap::new();

        let mut reg =
            |id: ParamId, name: String, role: ParamRole, id_l: bool, sem_b: bool, hc: bool| {
                let bucket = zclip_bucket_for(&name, &role, is_arena_policy);
                if matches!(
                    role,
                    ParamRole::NorMuon2D { .. } | ParamRole::NorMuon3D { .. }
                ) {
                    muon_order.push(id);
                }
                meta.insert(
                    id,
                    ParamMeta {
                        name,
                        dims: Vec::new(),
                        role,
                        zclip_bucket: bucket,
                        is_id_logit: id_l,
                        is_sem_gate_bias: sem_b,
                        is_hc_proj: hc,
                    },
                );
            };

        // 1. Tied vocabulary embedding -> Sinkhorn D1
        reg(
            model.emb.id,
            "emb.weight".into(),
            ParamRole::Sinkhorn {
                is_vocab: true,
                e4_wd: 0.0,
                mult: 1.0,
            },
            false,
            false,
            false,
        );

        // 2. Final norm & DepthBackout
        reg(
            model.final_norm.gamma.id,
            "final.weight".into(),
            ParamRole::AdamW {
                group: "scalar",
                mult: 1.0,
                wd: 0.0,
            },
            false,
            false,
            false,
        );
        if let Some(bl) = &model.backout_lam {
            reg(
                bl.id,
                "backout_lam".into(),
                ParamRole::AdamW {
                    group: "control_scalar",
                    mult: 1.0,
                    wd: 0.0,
                },
                false,
                false,
                false,
            );
        }
        if let Some(bb) = &model.backout_beta {
            reg(
                bb.id,
                "backout_beta".into(),
                ParamRole::AdamW {
                    group: "control_scalar",
                    mult: 1.0,
                    wd: 0.0,
                },
                false,
                false,
                false,
            );
        }
        if let Some(head) = &model.ouro_halt {
            for (id, name) in [
                (head.norm.gamma.id, "ouro_halt.norm.gamma"),
                (head.gate.weight.id, "ouro_halt.gate.weight"),
                (
                    head.gate.bias.as_ref().expect("Ouro bias").id,
                    "ouro_halt.gate.bias",
                ),
            ] {
                reg(
                    id,
                    name.into(),
                    ParamRole::AdamW {
                        group: "control",
                        mult: 1.0,
                        wd: 0.0,
                    },
                    false,
                    false,
                    false,
                );
            }
        }
        if let Some(le) = &model.loop_embed {
            reg(
                le.id,
                "loop_embed".into(),
                ParamRole::AdamW {
                    group: "control",
                    mult: 4.0,
                    wd: 0.0,
                },
                false,
                false,
                false,
            );
        }

        // Helper for 2D NorMuon weight (checks alignment >= 32; falls back to AdamW matrix if smaller)
        let make_muon_2d = |out_dim: usize, in_dim: usize, split: Vec<(usize, usize, usize)>| {
            let aligned = split
                .iter()
                .all(|&(_, r, s)| r.min(s) >= 32 && r.min(s) % 32 == 0);
            if aligned && out_dim.min(in_dim) >= 32 {
                ParamRole::NorMuon2D {
                    out_dim,
                    in_dim,
                    split,
                    mult: muon_multiplier(out_dim, in_dim),
                    wd: 0.03,
                }
            } else {
                ParamRole::AdamW {
                    group: "matrix",
                    mult: 1.0,
                    wd: 0.03,
                }
            }
        };

        // 3. Transformer / Kora blocks
        let hd = cfg.head();
        for (i, blk) in model.layers.iter().enumerate() {
            let p = format!("layers.{i}");
            for (pid, suffix) in [
                (blk.pre.gamma.id, "pre.weight"),
                (blk.post.gamma.id, "post.weight"),
                (blk.attn.qn.gamma.id, "qn.weight"),
                (blk.attn.kn.gamma.id, "kn.weight"),
            ] {
                reg(
                    pid,
                    format!("{p}.{suffix}"),
                    ParamRole::AdamW {
                        group: "scalar",
                        mult: 1.0,
                        wd: 0.0,
                    },
                    false,
                    false,
                    false,
                );
            }

            // Q: E5 per-head split (heads, head, d)
            let [q_in, q_out] = blk.attn.q.weight.dims();
            reg(
                blk.attn.q.weight.id,
                format!("{p}.q.weight"),
                make_muon_2d(q_out, q_in, vec![(cfg.heads, hd, cfg.d)]),
                false,
                false,
                false,
            );
            let [kv_in, kv_out] = blk.attn.kv.weight.dims();
            let kv_split = kv_split(cfg, is_arena_policy, v30);
            reg(
                blk.attn.kv.weight.id,
                format!("{p}.kv.weight"),
                make_muon_2d(kv_out, kv_in, kv_split),
                false,
                false,
                false,
            );
            // Out, Up, Down: single-block NorMuon
            for (lin, suffix) in [
                (&blk.attn.out, "out.weight"),
                (&blk.ffn.up, "up.weight"),
                (&blk.ffn.down, "down.weight"),
            ] {
                let [in_d, out_d] = lin.weight.dims();
                reg(
                    lin.weight.id,
                    format!("{p}.{suffix}"),
                    make_muon_2d(out_d, in_d, vec![(1, out_d, in_d)]),
                    false,
                    false,
                    false,
                );
            }
            if let Some(og) = &blk.attn.output_gate {
                reg(
                    og.weight.id,
                    format!("{p}.output_gate.weight"),
                    ParamRole::AdamW {
                        group: "matrix",
                        mult: 1.0,
                        wd: 0.03,
                    },
                    false,
                    false,
                    false,
                );
            }
            if let Some(da) = &blk.attn.delta_alpha {
                reg(
                    da.weight.id,
                    format!("{p}.delta_alpha.weight"),
                    ParamRole::AdamW {
                        group: "matrix",
                        mult: 1.0,
                        wd: 0.03,
                    },
                    false,
                    false,
                    false,
                );
            }
            if let Some(db) = &blk.attn.delta_beta {
                reg(
                    db.weight.id,
                    format!("{p}.delta_beta.weight"),
                    ParamRole::AdamW {
                        group: "matrix",
                        mult: 1.0,
                        wd: 0.03,
                    },
                    false,
                    false,
                    false,
                );
            }
            if let Some(dab) = &blk.attn.delta_alpha_bias {
                reg(
                    dab.id,
                    format!("{p}.delta_alpha_bias"),
                    ParamRole::AdamW {
                        group: "control",
                        mult: 4.0,
                        wd: 0.0,
                    },
                    false,
                    false,
                    false,
                );
            }
            if let Some(kd) = &blk.attn.delta_kda_down {
                reg(
                    kd.weight.id,
                    format!("{p}.delta_kda_down.weight"),
                    ParamRole::AdamW {
                        group: "matrix",
                        mult: 1.0,
                        wd: 0.03,
                    },
                    false,
                    false,
                    false,
                );
            }
            if let Some(ku) = &blk.attn.delta_kda_up {
                reg(
                    ku.weight.id,
                    format!("{p}.delta_kda_up.weight"),
                    ParamRole::AdamW {
                        group: "matrix",
                        mult: 1.0,
                        wd: 0.03,
                    },
                    false,
                    false,
                    false,
                );
            }
            if let Some(kb) = &blk.attn.delta_kda_bias {
                reg(
                    kb.id,
                    format!("{p}.delta_kda_bias"),
                    ParamRole::AdamW {
                        group: "control",
                        mult: 4.0,
                        wd: 0.0,
                    },
                    false,
                    false,
                    false,
                );
            }
            if let Some(h0) = &blk.hc0 {
                reg(
                    h0.proj.weight.id,
                    format!("{p}.hc.0.proj.weight"),
                    ParamRole::AdamW {
                        group: "matrix",
                        mult: 1.0,
                        wd: 0.03,
                    },
                    false,
                    false,
                    true,
                );
            }
            if let Some(h1) = &blk.hc1 {
                reg(
                    h1.proj.weight.id,
                    format!("{p}.hc.1.proj.weight"),
                    ParamRole::AdamW {
                        group: "matrix",
                        mult: 1.0,
                        wd: 0.03,
                    },
                    false,
                    false,
                    true,
                );
            }
            if let Some(c0) = &blk.canon0 {
                reg(
                    c0.weight.id,
                    format!("{p}.canon.0.weight"),
                    ParamRole::AdamW {
                        group: "canon",
                        mult: 10.0,
                        wd: 0.0,
                    },
                    false,
                    false,
                    false,
                );
            }
            if let Some(c1) = &blk.canon1 {
                reg(
                    c1.weight.id,
                    format!("{p}.canon.1.weight"),
                    ParamRole::AdamW {
                        group: "canon",
                        mult: 10.0,
                        wd: 0.0,
                    },
                    false,
                    false,
                    false,
                );
            }
            if let Some(exp) = &blk.experts {
                reg(
                    exp.router.weight.id,
                    format!("{p}.experts.router.weight"),
                    ParamRole::AdamW {
                        group: "matrix",
                        mult: 1.0,
                        wd: 0.03,
                    },
                    false,
                    false,
                    false,
                );
                let [e, d_in, w_out] = exp.up.dims();
                reg(
                    exp.up.id,
                    format!("{p}.experts.up"),
                    ParamRole::NorMuon3D {
                        experts: e,
                        out_dim: w_out,
                        in_dim: d_in,
                        mult: muon_multiplier(w_out, d_in),
                        wd: 0.03,
                    },
                    false,
                    false,
                    false,
                );
                let [e2, w_in, d_out] = exp.down.dims();
                reg(
                    exp.down.id,
                    format!("{p}.experts.down"),
                    ParamRole::NorMuon3D {
                        experts: e2,
                        out_dim: d_out,
                        in_dim: w_in,
                        mult: muon_multiplier(d_out, w_in),
                        wd: 0.03,
                    },
                    false,
                    false,
                    false,
                );
            }
        }

        // 4. Depth routers
        for (idx, dr) in model.depth.iter().enumerate() {
            let lid = idx + 1;
            let q_name = format!("depth.{lid}.query");
            let (qg, qm, qw) = adam_group_spec(&q_name, 1, dr.query.dims()[0]);
            reg(
                dr.query.id,
                q_name,
                ParamRole::AdamW {
                    group: qg,
                    mult: qm,
                    wd: qw,
                },
                false,
                false,
                false,
            );
            reg(
                dr.identity_logit.id,
                format!("depth.{lid}.identity_logit"),
                ParamRole::AdamW {
                    group: "control",
                    mult: 8.0,
                    wd: 0.0,
                },
                true,
                false,
                false,
            );
            reg(
                dr.value_logits.id,
                format!("depth.{lid}.value_logits"),
                ParamRole::AdamW {
                    group: "control",
                    mult: 8.0,
                    wd: 0.0,
                },
                false,
                false,
                false,
            );
            if let Some(ref val_anc) = dr.value_anchor_logits {
                reg(
                    val_anc.id,
                    format!("depth.{lid}.value_anchor_logits"),
                    W14_NODECAY,
                    false,
                    false,
                    false,
                );
            }
        }

        // 5. SkipHashEngram -> Sinkhorn E4 HashGuard on tables, NorMuon on outs, AdamW on gates
        if let Some(mem) = &model.memory {
            reg(
                mem.table0.id,
                "memory.tables.0.weight".into(),
                ParamRole::Sinkhorn {
                    is_vocab: false,
                    e4_wd: 0.004,
                    mult: 5.0,
                },
                false,
                false,
                false,
            );
            reg(
                mem.table1.id,
                "memory.tables.1.weight".into(),
                ParamRole::Sinkhorn {
                    is_vocab: false,
                    e4_wd: 0.015,
                    mult: 5.0,
                },
                false,
                false,
                false,
            );
            for s in 0..mem.gates.len() {
                reg(
                    mem.gates[s].weight.id,
                    format!("memory.gates.{s}.weight"),
                    ParamRole::AdamW {
                        group: "matrix",
                        mult: 1.0,
                        wd: 0.03,
                    },
                    false,
                    false,
                    false,
                );
                if let Some(b) = &mem.gates[s].bias {
                    reg(
                        b.id,
                        format!("memory.gates.{s}.bias"),
                        ParamRole::AdamW {
                            group: "control_scalar",
                            mult: 1.0,
                            wd: 0.0,
                        },
                        false,
                        false,
                        false,
                    );
                }
            }
            for (s, out) in mem.outs.iter().enumerate() {
                let [in_d, out_d] = out.weight.dims();
                reg(
                    out.weight.id,
                    format!("memory.out.{s}.weight"),
                    make_muon_2d(out_d, in_d, vec![(1, out_d, in_d)]),
                    false,
                    false,
                    false,
                );
            }
            if let Some(ref v3) = mem.v3 {
                for (s, bg) in v3.band_gates.iter().enumerate() {
                    reg(
                        bg.weight.id,
                        format!("memory.v3.gates.{s}.weight"),
                        W14_WD01,
                        false,
                        false,
                        false,
                    );
                    if let Some(ref b) = bg.bias {
                        reg(
                            b.id,
                            format!("memory.v3.gates.{s}.bias"),
                            W14_NODECAY,
                            false,
                            false,
                            false,
                        );
                    }
                }
                reg(
                    v3.gate_m.id,
                    "memory.v3.gate_m".into(),
                    W14_WD01,
                    false,
                    false,
                    false,
                );
                reg(
                    v3.stream_scale.id,
                    "memory.v3.stream_scale".into(),
                    W14_NODECAY,
                    false,
                    false,
                    false,
                );
            }
        }

        // 6. SharedSemBank + SemanticReaders
        if let Some(bank) = &model.bank {
            for (pid, name) in [
                (bank.k1.id, "bank.k1"),
                (bank.k2.id, "bank.k2"),
                (bank.u.id, "bank.u"),
            ] {
                reg(
                    pid,
                    name.into(),
                    ParamRole::AdamW {
                        group: "keys",
                        mult: 2.0,
                        wd: 0.0,
                    },
                    false,
                    false,
                    false,
                );
            }
            reg(
                bank.values.id,
                "bank.values.weight".into(),
                ParamRole::AdamW {
                    group: "values",
                    mult: 5.0,
                    wd: 0.0,
                },
                false,
                false,
                false,
            );
        }
        for (idx, sr) in model.semantic.iter().enumerate() {
            let site = model.readers[idx];
            let p = format!("semantic.{site}");
            reg(
                sr.pre.gamma.id,
                format!("{p}.pre.weight"),
                ParamRole::AdamW {
                    group: "scalar",
                    mult: 1.0,
                    wd: 0.0,
                },
                false,
                false,
                false,
            );
            if let Some(base) = &sr.base {
                reg(
                    base.read.gamma.id,
                    format!("{p}.read.weight"),
                    ParamRole::AdamW {
                        group: "scalar",
                        mult: 1.0,
                        wd: 0.0,
                    },
                    false,
                    false,
                    false,
                );
            }
            reg(
                sr.log_tau.id,
                format!("{p}.log_tau"),
                ParamRole::AdamW {
                    group: "control",
                    mult: 8.0,
                    wd: 0.0,
                },
                false,
                false,
                false,
            );
            let [q_in, q_out] = sr.query.weight.dims();
            reg(
                sr.query.weight.id,
                format!("{p}.query.weight"),
                make_muon_2d(q_out, q_in, vec![(2 * cfg.sem_heads, cfg.sem_key, cfg.d)]),
                false,
                false,
                false,
            );
            let [o_in, o_out] = sr.out.weight.dims();
            reg(
                sr.out.weight.id,
                format!("{p}.out.weight"),
                make_muon_2d(o_out, o_in, vec![(1, o_out, o_in)]),
                false,
                false,
                false,
            );
            if let Some(base) = &sr.base {
                let gw_name = format!("{p}.gate.weight");
                let gw_numel = base.gate.weight.dims().iter().product();
                let (gg, gm, gwd) = adam_group_spec(&gw_name, 2, gw_numel);
                reg(
                    base.gate.weight.id,
                    gw_name,
                    ParamRole::AdamW {
                        group: gg,
                        mult: gm,
                        wd: gwd,
                    },
                    false,
                    false,
                    false,
                );
                if let Some(gb) = &base.gate.bias {
                    reg(
                        gb.id,
                        format!("{p}.gate.bias"),
                        ParamRole::AdamW {
                            group: "control",
                            mult: 8.0,
                            wd: 0.0,
                        },
                        false,
                        true,
                        false,
                    );
                }
            }
            if let Some(ref v2) = sr.v2 {
                reg(
                    v2.read_w.id,
                    format!("{p}.v2.read_w"),
                    W14_NODECAY,
                    false,
                    false,
                    false,
                );
                reg(
                    v2.gate_ctx.weight.id,
                    format!("{p}.v2.gate_ctx.weight"),
                    W14_WD01,
                    false,
                    false,
                    false,
                );
                reg(
                    v2.gate_r.id,
                    format!("{p}.v2.gate_r"),
                    W14_WD01,
                    false,
                    false,
                    false,
                );
                reg(
                    v2.w_sharp.id,
                    format!("{p}.v2.w_sharp"),
                    W14_NODECAY,
                    false,
                    false,
                    false,
                );
                reg(
                    v2.gate_b.id,
                    format!("{p}.v2.gate_b"),
                    W14_NODECAY,
                    false,
                    false,
                    false,
                );
                reg(
                    v2.stream_scale.id,
                    format!("{p}.v2.stream_scale"),
                    W14_NODECAY,
                    false,
                    false,
                    false,
                );
            }
        }

        // 7. DualCopyDoc + Witness (Note: E3 HeadMuon on pointer.v is intentionally disabled -> monolithic (1, 64, d))
        if let Some(ptr) = &model.pointer {
            for (lin, name) in [
                (&ptr.q, "pointer.q.weight"),
                (&ptr.k, "pointer.k.weight"),
                (&ptr.v, "pointer.v.weight"),
            ] {
                let [in_d, out_d] = lin.weight.dims();
                reg(
                    lin.weight.id,
                    name.into(),
                    make_muon_2d(out_d, in_d, vec![(1, out_d, in_d)]),
                    false,
                    false,
                    false,
                );
            }
            for (pid, name, ndim, numel) in [
                (ptr.qn_w.id, "pointer.qn_w", 2, 64),
                (ptr.kn_w.id, "pointer.kn_w", 2, 64),
                (ptr.log_scale.id, "pointer.log_scale", 1, 2),
                (ptr.beta1.id, "pointer.beta1", 1, 2),
                (ptr.beta2.id, "pointer.beta2", 1, 2),
                (ptr.witness0.credit.id, "pointer.witness.0.credit", 1, 1),
                (ptr.witness0.trust.id, "pointer.witness.0.trust", 1, 1),
                (ptr.witness1.credit.id, "pointer.witness.1.credit", 1, 1),
                (ptr.witness1.trust.id, "pointer.witness.1.trust", 1, 1),
                (ptr.confidence.id, "pointer.confidence", 1, 1),
                (ptr.w_sharp.id, "pointer.w_sharp", 1, 2),
                (ptr.u_cmp.id, "pointer.u_cmp", 1, 3),
                (ptr.self_bias_1.id, "pointer.self_bias_1", 1, 1),
                (
                    ptr.gate.weight.id,
                    "pointer.gate.weight",
                    2,
                    ptr.gate.weight.dims().iter().product(),
                ),
                (
                    ptr.head_ctrl.weight.id,
                    "pointer.head_ctrl.weight",
                    2,
                    4 * cfg.d,
                ),
            ] {
                let (g, m, wd) = adam_group_spec(name, ndim, numel);
                reg(
                    pid,
                    name.into(),
                    ParamRole::AdamW {
                        group: g,
                        mult: m,
                        wd,
                    },
                    false,
                    false,
                    false,
                );
            }
            if let Some(gb) = &ptr.gate.bias {
                reg(
                    gb.id,
                    "pointer.gate.bias".into(),
                    ParamRole::AdamW {
                        group: "control",
                        mult: 8.0,
                        wd: 0.0,
                    },
                    false,
                    false,
                    false,
                );
            }
            if let Some(hb) = &ptr.head_ctrl.bias {
                reg(
                    hb.id,
                    "pointer.head_ctrl.bias".into(),
                    ParamRole::AdamW {
                        group: "control_scalar",
                        mult: 1.0,
                        wd: 0.0,
                    },
                    false,
                    false,
                    false,
                );
            }
            if let Some(ref v5) = ptr.v5 {
                for (pid, name, role) in [
                    (v5.w_ver.id, "pointer.v5.w_ver", W14_WD01),
                    (v5.w_agr.id, "pointer.v5.w_agr", W14_WD01),
                    (v5.v_gate.id, "pointer.v5.v_gate", W14_NODECAY),
                    (v5.v_mix.id, "pointer.v5.v_mix", W14_NODECAY),
                    (v5.v_agr_gate.id, "pointer.v5.v_agr_gate", W14_NODECAY),
                ] {
                    reg(pid, name.into(), role, false, false, false);
                }
            }
        }

        // Adam and Sinkhorn moments use the model's native Burn dimensions.
        struct CaptureShapes<'a> {
            meta: &'a mut HashMap<ParamId, ParamMeta>,
            full: bool,
            seen: usize,
        }
        impl ModuleVisitor for CaptureShapes<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if let Some(meta) = self.meta.get_mut(&param.id) {
                    meta.dims = param.dims().to_vec();
                    self.seen += 1;
                } else {
                    assert!(
                        !self.full,
                        "Optim510M bijection failed: unregistered parameter {:?}",
                        param.id
                    );
                }
            }
        }
        let mut shapes = CaptureShapes {
            meta: &mut meta,
            full: cfg.arch == ArchMode::Full,
            seen: 0,
        };
        model.visit(&mut shapes);
        if shapes.full {
            assert_eq!(shapes.seen, meta.len(), "Optim510M param count mismatch");
        }

        let swa = schedule.tri_swa();
        let mut swa_shapes = pytorch_weight_shapes(model);
        swa_shapes.retain(|name, _| is_swa_weight(name));
        Self {
            arena_policy: is_arena_policy,
            swa_shapes,
            schedule,
            v30_dynamics: v30,
            bos_safe: cfg.bos_id == 0 || cfg.bos_id as usize + 1 == cfg.vocab,
            muon_order,
            unscaled_sq: HashMap::new(),
            unscaled_sq_step: None,
            bos_id: cfg.bos_id as usize,
            enable_zclip4: true,
            enable_swa: true,
            posttrain_mode: false,
            polar_precision: AmpPrecision::F32,
            polar_express: false,
            polar_eyes: HashMap::new(),
            completed: 0,
            zclip: SpikeOnlyZClip4::new(device),
            zclip_bucket_steps: [0; 4],
            swa,
            meta,
            muon2d: HashMap::new(),
            muon3d: HashMap::new(),
            sink_mom: HashMap::new(),
            adam1d: HashMap::new(),
            adam2d: HashMap::new(),
            adam3d: HashMap::new(),
        }
    }

    /// Construct a post-training optimizer matching `posttrain_common.py::Update`:
    /// - Bounded head-wise NorMuon (`peak_lr = min(0.003, lr * min(40, mult))`, `wd = weight_decay`).
    /// - Standard AdamW (`betas=(0.9, 0.95), eps=1e-8`) for ALL non-Muon params including
    ///   embeddings and Engram tables (`0.5x` LR for slow control/memory/vocab groups,
    ///   `wd = weight_decay` only for non-Muon 2D `"matrix"` params, `0` otherwise).
    /// - No pretraining Sinkhorn, ZClip-4, TriSWA, E4 HashGuard, E5 StreamBalance, or logit anchors.
    pub fn new_posttrain(
        model: &KoraModel,
        cfg: &KoraConfig,
        schedule: KoraSchedule,
        weight_decay: f32,
        device: &Device,
    ) -> Self {
        assert!(
            schedule.adam_peak.is_finite() && schedule.adam_peak > 0.0,
            "post-training LR must be positive and finite"
        );
        assert!(
            weight_decay.is_finite() && (0.0..=0.1).contains(&weight_decay),
            "post-training weight_decay must be in [0, 0.1]"
        );
        let lr = schedule.adam_peak;
        let mut opt = Self::new(model, cfg, schedule, device);
        opt.enable_swa = false;
        opt.swa.indices.clear();
        opt.enable_zclip4 = false;
        opt.v30_dynamics = false;
        opt.posttrain_mode = true;
        opt.polar_express = false;
        for meta in opt.meta.values_mut() {
            meta.is_id_logit = false;
            meta.is_sem_gate_bias = false;
            meta.is_hc_proj = false;
            match &mut meta.role {
                ParamRole::NorMuon2D { mult, wd, .. } | ParamRole::NorMuon3D { mult, wd, .. } => {
                    let capped_peak = 0.003_f64.min(lr * mult.min(40.0));
                    *mult = capped_peak / lr;
                    *wd = weight_decay;
                }
                ParamRole::Sinkhorn { is_vocab, .. } => {
                    let group = if *is_vocab {
                        "tied_vocab"
                    } else {
                        "static_engram"
                    };
                    meta.role = ParamRole::AdamW {
                        group,
                        mult: 0.5,
                        wd: 0.0,
                    };
                }
                ParamRole::AdamW { group, mult, wd } => {
                    let slow = matches!(
                        *group,
                        "control"
                            | "canon"
                            | "control_vec"
                            | "control_scalar"
                            | "values"
                            | "keys"
                            | "static_engram"
                            | "tied_vocab"
                    );
                    *mult = if slow { 0.5 } else { 1.0 };
                    *wd = if *group == "matrix" {
                        weight_decay
                    } else {
                        0.0
                    };
                }
            }
        }
        opt
    }

    /// Paper 16 (MiniMax-M2 RLVR protection): scale LR multiplier on all DeltaNet / KDA
    /// decay and write gate parameters (`delta_alpha*`, `delta_beta*`, `delta_kda*`).
    /// Returns the number of matched parameters.
    pub fn scale_deltanet_gate_lr(&mut self, scale: f64) -> usize {
        assert!(
            scale.is_finite() && (0.0..=1.0).contains(&scale),
            "deltanet gate LR scale must be in [0, 1], got {scale}"
        );
        let mut matched = 0usize;
        for meta in self.meta.values_mut() {
            let is_delta_gate = meta.name.contains(".delta_alpha")
                || meta.name.contains(".delta_beta")
                || meta.name.contains(".delta_kda_");
            if is_delta_gate && let ParamRole::AdamW { mult, .. } = &mut meta.role {
                *mult *= scale;
                matched += 1;
            }
        }
        matched
    }

    pub fn with_polar_express(mut self, enabled: bool) -> Self {
        self.polar_express = enabled;
        self
    }

    pub fn prepare(&self, step: usize) -> StepRates {
        assert_eq!(step, self.completed + 1, "non-sequential optimizer step");
        self.schedule.at(step)
    }

    /// Discard cached reductions when abandoning or replacing an unscaled gradient set.
    pub fn clear_cached_norms(&mut self) {
        self.unscaled_sq.clear();
        self.unscaled_sq_step = None;
    }

    /// Execute one complete `Optim510M` update:
    /// 1. SpikeOnlyZClip-4 (4 non-Muon buckets)
    /// 2. NorMuon (2D + E5 split + 3D MoE + CWD) / BalancedNesterov (D1 + E4) / 8-group AdamW
    /// 3. Post-step anchors (`id_logits > 2.5`, `sem_biases` decay, E5 `hc_projs` soft row ceiling `0.50`)
    /// 4. Global-step `commit_usage` + `reader_gate_ema` + `TriSWA` snapshot recording.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        rates: StepRates,
        model: KoraModel,
        grads: GradientsParams,
        loads: &mut KoraLoadStates,
        moe_counts: &[Tensor<1>],
        sem_counts: &[(Tensor<2>, Tensor<2>)],
        sem_gate_sums: &[Tensor<1>],
        valid_total: Tensor<1>,
        device: &Device,
    ) -> (KoraModel, [Tensor<1>; 4]) {
        self.step_with_norms(
            rates,
            model,
            grads,
            loads,
            moe_counts,
            sem_counts,
            sem_gate_sums,
            valid_total,
            None,
            device,
        )
    }

    /// Like `step`, with optional squared norms from `unscale_and_collect_norms`.
    /// The explicit map takes precedence over the implicit `unscale_with_loss` cache.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_norms(
        &mut self,
        rates: StepRates,
        model: KoraModel,
        mut grads: GradientsParams,
        loads: &mut KoraLoadStates,
        moe_counts: &[Tensor<1>],
        sem_counts: &[(Tensor<2>, Tensor<2>)],
        sem_gate_sums: &[Tensor<1>],
        valid_total: Tensor<1>,
        precomputed_sq_norms: Option<&HashMap<ParamId, Tensor<1>>>,
        device: &Device,
    ) -> (KoraModel, [Tensor<1>; 4]) {
        assert_eq!(rates.step, self.completed + 1, "unexpected optimizer step");

        // 1. Exact SpikeOnlyZClip-4 (scales are fused inline into AdamW/Sinkhorn below)
        let cached = (self.unscaled_sq_step == Some(rates.step)).then_some(&self.unscaled_sq);
        let (norms, zclip_scales) = self.zclip.compute_scales(
            &model,
            &grads,
            &self.meta,
            self.enable_zclip4.then_some(&mut self.zclip_bucket_steps),
            precomputed_sq_norms.or(cached),
            device,
        );
        self.clear_cached_norms();

        // 2. Compute orthogonalized Muon directions in contiguous PyTorch [out, in] / [E, out, in]
        // orientation without materializing gradient or direction transposes on CubeCL.
        let mut muon_dirs = self.prepare_muon_directions_raw(&mut grads, device);
        let ctrl_lr = rates.lr("control", 8.0) as f32;
        struct Updater<'a> {
            opt: &'a mut Optim510M,
            grads: &'a mut GradientsParams,
            muon_dirs: &'a mut MuonDirections,
            zclip_scales: Option<[Tensor<1>; 4]>,
            rates: StepRates,
            ctrl_lr: f32,
        }
        impl<'a> ModuleMapper for Updater<'a> {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                let id = param.id;
                let Some(meta) = self.opt.meta.get(&id) else {
                    return param;
                };
                let dev = param.val().device();
                let is_ad = dev.is_autodiff();
                let w_raw = param.val().detach().set_require_grad(false);

                let mut w_new = match &meta.role {
                    ParamRole::NorMuon2D { mult, wd, .. } => {
                        debug_assert!(meta.zclip_bucket.is_none());
                        let Some(u_pt) = self.muon_dirs.u2d.remove(&id) else {
                            return param;
                        };
                        let [r, c] = [param.dims()[0], param.dims()[1]];
                        let lr = self.rates.lr("muon", *mult) as f32;
                        let u2 = if crate::kernels::is_cube_device(&dev) {
                            crate::kernels_optim::cautious_muon_update_transposed_cube(
                                w_raw.reshape([1, r, c]),
                                u_pt.reshape([1, c, r]),
                                lr,
                                *wd,
                            )
                            .reshape([r, c])
                        } else {
                            // Match the reference update layout as well as the operation order.
                            let w = w_raw.reshape([r, c]).transpose();
                            let src = cautious_source_2d(w.clone(), u_pt.clone());
                            (w - src * (lr * *wd) - u_pt * lr).transpose()
                        };
                        u2.reshape(param.dims())
                    }
                    ParamRole::NorMuon3D { mult, wd, .. } => {
                        debug_assert!(meta.zclip_bucket.is_none());
                        let Some(u_pt) = self.muon_dirs.u3d.remove(&id) else {
                            return param;
                        };
                        let [d0, d1, d2] = [param.dims()[0], param.dims()[1], param.dims()[2]];
                        let lr = self.rates.lr("muon", *mult) as f32;
                        let u3 = if crate::kernels::is_cube_device(&dev) {
                            crate::kernels_optim::cautious_muon_update_transposed_cube(
                                w_raw.reshape([d0, d1, d2]),
                                u_pt,
                                lr,
                                *wd,
                            )
                        } else {
                            let w = w_raw.reshape([d0, d1, d2]).swap_dims(1, 2);
                            let src = cautious_source_3d(w.clone(), u_pt.clone());
                            (w - src * (lr * *wd) - u_pt * lr).swap_dims(1, 2)
                        };
                        u3.reshape(param.dims())
                    }
                    ParamRole::Sinkhorn {
                        is_vocab,
                        e4_wd,
                        mult,
                    } => {
                        let Some(grad) = self.grads.remove::<D>(id) else {
                            return param;
                        };
                        let is_vocab = *is_vocab;
                        let e4_wd = *e4_wd;
                        let mult = *mult;
                        let zclip_scale = self
                            .zclip_scales
                            .as_ref()
                            .and_then(|s| meta.zclip_bucket.map(|b| s[b as usize].clone()));
                        let [r, c] = [param.dims()[0], param.dims()[1]];
                        let w2 = w_raw.reshape([r, c]);
                        let g2 = grad.detach().set_require_grad(false).reshape([r, c]);
                        let g2 = match zclip_scale {
                            Some(sc) => g2 * sc.reshape([1, 1]),
                            None => g2,
                        };
                        let rate = (self.rates.lr(
                            if is_vocab {
                                "tied_vocab"
                            } else {
                                "static_engram"
                            },
                            mult,
                        ) * SINK_GAMMA) as f32;
                        self.opt
                            .step_sinkhorn_2d(id, w2, g2, is_vocab, e4_wd, rate)
                            .reshape(param.dims())
                    }
                    ParamRole::AdamW { .. } => {
                        let Some(grad) = self.grads.remove::<D>(id) else {
                            return param;
                        };
                        let zclip_scale = self
                            .zclip_scales
                            .as_ref()
                            .and_then(|s| meta.zclip_bucket.map(|b| s[b as usize].clone()));
                        let g_raw = grad.detach().set_require_grad(false);
                        match D {
                            1 => {
                                let w1 = w_raw.reshape([param.dims()[0]]);
                                let g1 = g_raw.reshape([param.dims()[0]]);
                                let u1 = Optim510M::step_adam(
                                    &mut self.opt.adam1d,
                                    id,
                                    w1,
                                    g1,
                                    zclip_scale,
                                    &meta.role,
                                    self.rates,
                                    self.opt.posttrain_mode,
                                );
                                let u1 = if meta.is_id_logit {
                                    u1.clone() - (u1 - 2.5).clamp_min(0.0) * (0.004 * self.ctrl_lr)
                                } else if meta.is_sem_gate_bias {
                                    u1 * (1.0 - 0.01 * self.ctrl_lr)
                                } else {
                                    u1
                                };
                                u1.reshape(param.dims())
                            }
                            2 => {
                                let [r, c] = [param.dims()[0], param.dims()[1]];
                                let w2 = w_raw.reshape([r, c]);
                                let g2 = g_raw.reshape([r, c]);
                                let mut updated = Optim510M::step_adam(
                                    &mut self.opt.adam2d,
                                    id,
                                    w2,
                                    g2,
                                    zclip_scale,
                                    &meta.role,
                                    self.rates,
                                    self.opt.posttrain_mode,
                                );
                                // E5 StreamBalance: gentle soft ceiling on mHC2 projection row norms (> 0.50).
                                // Burn stores hc.proj as [2d, 4] (PyTorch rows = Burn dim 1).
                                if self.opt.v30_dynamics && meta.is_hc_proj && self.ctrl_lr > 0.0 {
                                    let alpha_hc = 0.005 * self.ctrl_lr;
                                    let rn = updated
                                        .clone()
                                        .powf_scalar(2.0)
                                        .sum_dim(0)
                                        .sqrt()
                                        .clamp_min(1e-8); // [1, 4]
                                    let shrink = ((rn.recip() * 0.50).neg() + 1.0).clamp_min(0.0);
                                    updated = updated.clone() - updated * shrink * alpha_hc;
                                }
                                updated.reshape(param.dims())
                            }
                            3 => {
                                let [d0, d1, d2] =
                                    [param.dims()[0], param.dims()[1], param.dims()[2]];
                                let w3 = w_raw.reshape([d0, d1, d2]);
                                let g3 = g_raw.reshape([d0, d1, d2]);
                                Optim510M::step_adam(
                                    &mut self.opt.adam3d,
                                    id,
                                    w3,
                                    g3,
                                    zclip_scale,
                                    &meta.role,
                                    self.rates,
                                    self.opt.posttrain_mode,
                                )
                                .reshape(param.dims())
                            }
                            _ => w_raw,
                        }
                    }
                };

                w_new = w_new.detach();
                if is_ad {
                    w_new = w_new.require_grad();
                }
                Param::initialized(id, w_new)
            }
        }

        let mut upd = Updater {
            opt: self,
            grads: &mut grads,
            muon_dirs: &mut muon_dirs,
            zclip_scales,
            rates,
            ctrl_lr,
        };
        let model = model.map(&mut upd);

        // 3. Global-step routing commit + reader EMA + TriSWA
        loads.commit_usage(moe_counts, sem_counts, rates.bias_rate);
        if !sem_gate_sums.is_empty() {
            loads.update_reader_gate_ema(sem_gate_sums, valid_total);
        }

        self.completed = rates.step;
        if self.enable_swa {
            self.swa.record(&model, loads, rates.step);
        }
        (model, norms)
    }

    /// Single device, FP32 master tensors. Keep checkpoint buffers in physical PyTorch order.
    /// Returns contiguous PyTorch-oriented Muon directions without transposing back to Burn order.
    fn prepare_muon_directions_raw(
        &mut self,
        grads: &mut GradientsParams,
        device: &Device,
    ) -> MuonDirections {
        let use_cube = crate::kernels::is_cube_device(device);
        let mut groups = BTreeMap::<(usize, usize), PolarGroup>::new();
        let mut updates = HashMap::<ParamId, Vec<MuonTile>>::new();
        for &id in &self.muon_order {
            let expert_split;
            let (look, ema, splits) = match &self.meta[&id].role {
                ParamRole::NorMuon2D {
                    out_dim,
                    in_dim,
                    split,
                    ..
                } => {
                    let Some(g) = grads.remove::<2>(id) else {
                        continue;
                    };
                    let g = g.detach().set_require_grad(false);
                    let st = self.muon2d.entry(id).or_insert_with(|| Muon2DState {
                        mom: Tensor::zeros([*out_dim, *in_dim], device),
                        row_ema: Tensor::zeros([1, *out_dim, 1], device),
                    });
                    let look = if use_cube {
                        let g = if g.dtype() == DType::F32 {
                            g
                        } else {
                            g.cast(FloatDType::F32)
                        };
                        let (m_new, lk) = crate::kernels_optim::nesterov_lookahead_transposed_cube(
                            st.mom.clone().reshape([1, *out_dim, *in_dim]),
                            g.reshape([1, *in_dim, *out_dim]),
                            NESTEROV_EMA_WEIGHT,
                            1.0 - MUON_MOMENTUM,
                        );
                        st.mom = m_new.reshape([*out_dim, *in_dim]).detach();
                        lk
                    } else {
                        nesterov_lookahead(&mut st.mom, g.transpose()).unsqueeze_dim::<3>(0)
                    };
                    (look, st.row_ema.clone(), split.as_slice())
                }
                ParamRole::NorMuon3D {
                    experts,
                    out_dim,
                    in_dim,
                    ..
                } => {
                    let Some(g) = grads.remove::<3>(id) else {
                        continue;
                    };
                    let g = g.detach().set_require_grad(false);
                    let st = self.muon3d.entry(id).or_insert_with(|| Muon3DState {
                        mom: Tensor::zeros([*experts, *out_dim, *in_dim], device),
                        row_ema: Tensor::zeros([*experts, *out_dim, 1], device),
                    });
                    expert_split = [(*experts, *out_dim, *in_dim)];
                    let look = if use_cube {
                        let g = if g.dtype() == DType::F32 {
                            g
                        } else {
                            g.cast(FloatDType::F32)
                        };
                        let (m_new, lk) = crate::kernels_optim::nesterov_lookahead_transposed_cube(
                            st.mom.clone(),
                            g,
                            NESTEROV_EMA_WEIGHT,
                            1.0 - MUON_MOMENTUM,
                        );
                        st.mom = m_new.detach();
                        lk
                    } else {
                        nesterov_lookahead(&mut st.mom, g.swap_dims(1, 2))
                    };
                    (look, st.row_ema.clone(), expert_split.as_slice())
                }
                _ => unreachable!(),
            };
            let [banks, out, width] = look.dims();
            let mut offset = 0;
            for &(copies, rows, cols) in splits {
                let end = offset + copies * rows;
                assert_eq!(width, cols);
                let (x, e) = if splits.len() == 1 {
                    (
                        look.clone().reshape([copies, rows, cols]),
                        ema.clone().reshape([copies, rows, 1]),
                    )
                } else {
                    (
                        look.clone()
                            .slice([0..1, offset..end, 0..cols])
                            .reshape([copies, rows, cols]),
                        ema.clone()
                            .slice([0..1, offset..end, 0..1])
                            .reshape([copies, rows, 1]),
                    )
                };
                let group = groups.entry((rows, cols)).or_default();
                // At most 64 MiB per FP32 input stack (one 24-expert Flagship bank).
                // Keep smaller groups bounded as well, including mixed 2D and 3D tiles.
                let cap = (16_777_216 / (rows * cols)).clamp(1, 64).max(copies);
                if group.count + copies > cap {
                    group.flush(
                        &mut self.polar_eyes,
                        self.polar_precision,
                        self.polar_express,
                        &mut updates,
                    );
                }
                group.count += copies;
                group.tiles.push(MuonTile {
                    id,
                    offset,
                    look: x,
                    ema: e,
                });
                if group.count == cap {
                    group.flush(
                        &mut self.polar_eyes,
                        self.polar_precision,
                        self.polar_express,
                        &mut updates,
                    );
                }
                offset = end;
            }
            assert_eq!(offset, banks * out, "incomplete Muon decomposition");
        }
        for group in groups.values_mut() {
            group.flush(
                &mut self.polar_eyes,
                self.polar_precision,
                self.polar_express,
                &mut updates,
            );
        }
        let mut dirs_out = MuonDirections::default();
        for &id in &self.muon_order {
            let Some(mut parts) = updates.remove(&id) else {
                continue;
            };
            if let Some(st) = self.muon3d.get_mut(&id) {
                assert_eq!(parts.len(), 1);
                let tile = parts.pop().unwrap();
                st.row_ema = tile.ema.detach();
                dirs_out.u3d.insert(id, tile.look.detach());
            } else {
                // In the non-E5 KV split, K and V can have different tile shapes.
                parts.sort_unstable_by_key(|p| p.offset);
                let mut dirs = Vec::new();
                let mut emas = Vec::new();
                for tile in parts {
                    let [n, r, c] = tile.look.dims();
                    dirs.push(tile.look.reshape([n * r, c]));
                    emas.push(tile.ema.reshape([1, n * r, 1]));
                }
                let dir = if dirs.len() == 1 {
                    dirs.pop().unwrap()
                } else {
                    Tensor::cat(dirs, 0)
                };
                let ema = if emas.len() == 1 {
                    emas.pop().unwrap()
                } else {
                    Tensor::cat(emas, 1)
                };
                self.muon2d.get_mut(&id).unwrap().row_ema = ema.detach();
                dirs_out.u2d.insert(id, dir.detach());
            }
        }
        dirs_out
    }

    /// Replace present Muon gradients in `grads` with orthogonalized directions in Burn layout.
    #[cfg(test)]
    fn prepare_muon_directions(&mut self, grads: &mut GradientsParams, device: &Device) {
        let dirs = self.prepare_muon_directions_raw(grads, device);
        for (id, dir) in dirs.u2d {
            grads.register(id, dir.transpose());
        }
        for (id, dir) in dirs.u3d {
            grads.register(id, dir.swap_dims(1, 2));
        }
    }

    fn step_sinkhorn_2d(
        &mut self,
        id: ParamId,
        w: Tensor<2>,
        grad: Tensor<2>,
        is_vocab: bool,
        e4_wd: f32,
        rate: f32,
    ) -> Tensor<2> {
        let [rows, cols] = w.dims();
        let dev = w.device();
        let rho_coeff = 0.25f32;
        let mean_relax = 0.10f32;

        let mom = self
            .sink_mom
            .entry(id)
            .or_insert_with(|| Tensor::<2>::zeros([rows, cols], &dev));

        if !is_vocab && self.v30_dynamics {
            // Exact E4 HashGuard on 4 slices of SkipHashEngram table [4*M, slice_w]
            let per_slice = rows / 4;
            let w3 = w.reshape([4, per_slice, cols]);
            let g3 = grad.reshape([4, per_slice, cols]);

            let rho = g3.clone().powf_scalar(2.0).sum_dim(2).sqrt(); // [4, M, 1]
            let hit = rho.clone().greater_elem(0.0).float(); // [4, M, 1]
            let active_mean = rho.clone().sum_dim(1) / hit.clone().sum_dim(1).clamp_min(1.0); // [4, 1, 1]
            let snr = (rho.clone() / (rho + active_mean.clamp_min(1e-8) * rho_coeff)) * hit.clone();
            let g_snr = g3 * snr.clone();
            let look = nesterov_lookahead(mom, g_snr.reshape([rows, cols]));

            let u_bal = balance_direction_2d(look).reshape([4, per_slice, cols]);
            let wd_eff = (snr * (-0.85) + 1.0) * e4_wd;
            let w_next = w3 * ((wd_eff * rate).neg() + 1.0) - (u_bal * hit) * rate;
            w_next.reshape([rows, cols])
        } else if is_vocab {
            // The input-only Arena BOS is last. Mini and Flagship put BOS first.
            // BOS participates in balancing but not in vocabulary SNR or centering.
            let bos = self.bos_id;
            assert!(self.bos_safe && rows > 1 && (bos == 0 || bos + 1 == rows));
            let first = usize::from(bos == 0);
            let end = first + rows - 1;
            let split = |x: Tensor<2>| {
                (
                    x.clone().slice([bos..bos + 1, 0..cols]),
                    x.slice([first..end, 0..cols]),
                )
            };
            let join = |b: Tensor<2>, v: Tensor<2>| {
                Tensor::cat(if bos == 0 { vec![b, v] } else { vec![v, b] }, 0)
            };
            let (gb, gv) = split(grad);
            let rn = gv.clone().powf_scalar(2.0).sum_dim(1).sqrt();
            let tau = rn.clone().mean().reshape([1, 1]).clamp_min(1e-8) * rho_coeff;
            let grad_eff = join(gb, gv * (rn.clone() / (rn + tau)));
            let prev_mean = w.clone().slice([first..end, 0..cols]).mean_dim(0);
            let look = nesterov_lookahead(mom, grad_eff);
            let (wb, wv) = split(w - balance_direction_2d(look) * rate);
            let centered =
                wv.clone() - (wv.mean_dim(0) - prev_mean.clone()) - prev_mean * (mean_relax * rate);
            join(wb, centered)
        } else {
            let look = nesterov_lookahead(mom, grad);
            w - balance_direction_2d(look) * rate
        }
    }

    fn adam_update_generic<const D: usize>(
        st: &mut AdamWState<D>,
        w: Tensor<D>,
        g: Tensor<D>,
        grad_scale: Option<Tensor<1>>,
        lr: f32,
        wd: f32,
    ) -> Tensor<D> {
        let b1 = 0.9f32;
        let b2 = 0.95f32;
        let eps = 1e-8f32;
        st.step += 1;
        let bc1 = 1.0 - b1.powi(st.step as i32);
        let bc2 = 1.0 - b2.powi(st.step as i32);
        if crate::kernels::is_cube_device(&w.device()) {
            let g = if g.dtype() == DType::F32 {
                g
            } else {
                g.cast(FloatDType::F32)
            };
            let shape = w.dims();
            let n: usize = shape.iter().product();
            let (w_new, m_new, v_new) = match grad_scale {
                Some(sc) => crate::kernels_optim::adamw_step_scaled_cube(
                    w.reshape([n]),
                    g.reshape([n]),
                    st.m.clone().reshape([n]),
                    st.v.clone().reshape([n]),
                    sc,
                    lr,
                    wd,
                    b1,
                    b2,
                    eps,
                    bc1,
                    bc2,
                ),
                None => crate::kernels_optim::adamw_step_cube(
                    w.reshape([n]),
                    g.reshape([n]),
                    st.m.clone().reshape([n]),
                    st.v.clone().reshape([n]),
                    lr,
                    wd,
                    b1,
                    b2,
                    eps,
                    bc1,
                    bc2,
                ),
            };
            st.m = m_new.reshape(shape).detach();
            st.v = v_new.reshape(shape).detach();
            return w_new.reshape(shape);
        }
        let g = match grad_scale {
            Some(sc) => g * sc.reshape([1; D]),
            None => g,
        };
        st.m = (st.m.clone() * b1 + g.clone() * (1.0 - b1)).detach();
        st.v = (st.v.clone() * b2 + g.powf_scalar(2.0) * (1.0 - b2)).detach();
        let m_hat = st.m.clone() / bc1;
        let v_hat = st.v.clone() / bc2;
        let w_decayed = if wd > 0.0 { w * (1.0 - lr * wd) } else { w };
        w_decayed - (m_hat / (v_hat.clamp_min(0.0).sqrt() + eps)) * lr
    }

    #[allow(clippy::too_many_arguments)]
    fn step_adam<const D: usize>(
        states: &mut HashMap<ParamId, AdamWState<D>>,
        id: ParamId,
        w: Tensor<D>,
        g: Tensor<D>,
        grad_scale: Option<Tensor<1>>,
        role: &ParamRole,
        rates: StepRates,
        posttrain_mode: bool,
    ) -> Tensor<D> {
        let ParamRole::AdamW { group, mult, wd } = *role else {
            unreachable!()
        };
        let lr = if posttrain_mode {
            (rates.adam_peak * rates.factor * mult) as f32
        } else {
            rates.lr(group, mult) as f32
        };
        let dev = w.device();
        let shape = w.dims();
        let st = states.entry(id).or_insert_with(|| AdamWState {
            m: Tensor::zeros(shape, &dev),
            v: Tensor::zeros(shape, &dev),
            step: 0,
        });
        Self::adam_update_generic(st, w, g, grad_scale, lr, wd)
    }

    /// Save optimizer, ZClip, SWA and dataset cursor without an AMP scaler.
    pub fn save_state(&self, path: &Path, cursor_state: &[i32]) -> Result<usize, String> {
        self.save_state_full(path, cursor_state, None)
    }

    /// Publish a complete optimizer archive only after writing it successfully.
    pub fn save_state_full(
        &self,
        path: &Path,
        cursor_state: &[i32],
        scaler: Option<&DynamicGradScaler>,
    ) -> Result<usize, String> {
        fn encode(v: usize) -> io::Result<i32> {
            i32::try_from(v)
                .map_err(|_| io::Error::other(format!("KBIN counter out of range: {v}")))
        }
        fn tensor<const D: usize>(
            out: &mut KbinWriter,
            key: &str,
            t: &Tensor<D>,
        ) -> io::Result<()> {
            let data = t.clone().into_data();
            let values = data
                .as_slice::<f32>()
                .map_err(|e| io::Error::other(format!("{key}: {e:?}")))?;
            out.f32(key, &t.dims(), values)
        }
        fn adam<const D: usize>(
            out: &mut KbinWriter,
            name: &str,
            st: &AdamWState<D>,
        ) -> io::Result<()> {
            tensor(out, &format!("opt:adam{D}d.m.{name}"), &st.m)?;
            tensor(out, &format!("opt:adam{D}d.v.{name}"), &st.v)?;
            out.i32(
                &format!("opt:adam{D}d.step.{name}"),
                &[1],
                &[encode(st.step)?],
            )
        }
        if scaler.is_some_and(|s| !s.scale.is_finite() || s.scale <= 0.0) {
            return Err("invalid AMP scale".into());
        }
        let count = if self.enable_swa { self.swa.count } else { 0 };
        if count > 0 {
            self.swa.validate_state()?;
        }
        KbinArchive::save_stream(path, |out| {
            out.i32("meta:completed", &[1], &[encode(self.completed)?])?;
            out.i32("meta:zclip_steps", &[1], &[encode(self.zclip.steps)?])?;
            let bucket_steps = self
                .zclip_bucket_steps
                .into_iter()
                .map(encode)
                .collect::<io::Result<Vec<_>>>()?;
            out.i32("meta:zclip_bucket_steps", &[4], &bucket_steps)?;
            out.i32("meta:cursor", &[cursor_state.len()], cursor_state)?;
            out.i32("meta:schedule_steps", &[1], &[encode(self.schedule.steps)?])?;
            out.i32("meta:schedule_kind", &[1], &[self.schedule.kind as i32])?;
            out.i32("meta:v30_dynamics", &[1], &[i32::from(self.v30_dynamics)])?;
            out.i32("meta:arena_policy", &[1], &[i32::from(self.arena_policy)])?;
            out.i32("meta:polar_express", &[1], &[i32::from(self.polar_express)])?;
            if let Some(scaler) = scaler {
                out.i32(
                    "scaler:meta",
                    &[3],
                    &[
                        scaler.scale.to_bits() as i32,
                        encode(scaler.good_steps)?,
                        encode(scaler.skipped_steps)?,
                    ],
                )?;
            }
            out.i32("swa:count", &[1], &[encode(count)?])?;
            let indices = self
                .swa
                .indices
                .iter()
                .copied()
                .map(encode)
                .collect::<io::Result<Vec<_>>>()?;
            out.i32("swa:indices", &[indices.len()], &indices)?;
            if count > 0 {
                for (prefix, averages) in [
                    ("swa:lin.", &self.swa.tri_linear),
                    ("swa:quad.", &self.swa.tri_quad),
                ] {
                    for (name, (shape, values)) in averages {
                        out.f32(&format!("{prefix}{name}"), shape, values)?;
                    }
                }
            }
            for i in 0..4 {
                tensor(out, &format!("zclip:mu.{i}"), &self.zclip.mu[i])?;
                tensor(out, &format!("zclip:m2.{i}"), &self.zclip.m2[i])?;
                tensor(out, &format!("zclip:fires.{i}"), &self.zclip.fires[i])?;
            }
            for (pid, m) in &self.meta {
                let name = &m.name;
                if let Some(st) = self.muon2d.get(pid) {
                    tensor(out, &format!("opt:muon2d.mom.{name}"), &st.mom)?;
                    tensor(out, &format!("opt:muon2d.ema.{name}"), &st.row_ema)?;
                }
                if let Some(st) = self.muon3d.get(pid) {
                    tensor(out, &format!("opt:muon3d.mom.{name}"), &st.mom)?;
                    tensor(out, &format!("opt:muon3d.ema.{name}"), &st.row_ema)?;
                }
                if let Some(mom) = self.sink_mom.get(pid) {
                    tensor(out, &format!("opt:sink.mom.{name}"), mom)?;
                }
                if let Some(st) = self.adam1d.get(pid) {
                    adam(out, name, st)?;
                }
                if let Some(st) = self.adam2d.get(pid) {
                    adam(out, name, st)?;
                }
                if let Some(st) = self.adam3d.get(pid) {
                    adam(out, name, st)?;
                }
            }
            Ok(())
        })
    }

    /// Restore a checkpoint without changing an external AMP scaler.
    pub fn load_state(&mut self, path: &Path, device: &Device) -> Result<Vec<i32>, String> {
        self.load_state_full(path, device, None)
    }

    /// Validate and stage every component before replacing the live optimizer and scaler.
    pub fn load_state_full(
        &mut self,
        path: &Path,
        device: &Device,
        scaler: Option<&mut DynamicGradScaler>,
    ) -> Result<Vec<i32>, String> {
        self.load_state_from_archive(KbinArchive::load(path)?, device, scaler)
    }

    /// Consume an already inspected checkpoint without reading or cloning its payloads again.
    pub fn load_state_from_archive(
        &mut self,
        archive: KbinArchive,
        device: &Device,
        scaler: Option<&mut DynamicGradScaler>,
    ) -> Result<Vec<i32>, String> {
        let mut state = OptimStateReader {
            tensors: archive.tensors,
        };
        let completed = state.count("meta:completed")?;
        if state.tensors.contains_key("meta:schedule_steps")
            || state.tensors.contains_key("meta:schedule_kind")
        {
            let steps = state.count("meta:schedule_steps")?;
            let kind = state.count("meta:schedule_kind")?;
            if steps != self.schedule.steps || kind != self.schedule.kind as usize {
                return Err(format!(
                    "schedule mismatch: saved steps={steps}, kind={kind}, expected steps={}, kind={:?}",
                    self.schedule.steps, self.schedule.kind
                ));
            }
        }
        if completed > self.schedule.steps {
            return Err(format!(
                "completed step {completed} exceeds schedule horizon {}",
                self.schedule.steps
            ));
        }
        for (key, expected) in [
            ("meta:v30_dynamics", self.v30_dynamics),
            ("meta:arena_policy", self.arena_policy),
        ] {
            if state.tensors.contains_key(key) && state.count(key)? != usize::from(expected) {
                return Err(format!("optimizer policy mismatch for {key}"));
            }
        }
        let polar_express = if state.tensors.contains_key("meta:polar_express") {
            match state.count("meta:polar_express")? {
                0 => false,
                1 => true,
                other => {
                    return Err(format!(
                        "invalid meta:polar_express value {other}, expected 0 or 1"
                    ));
                }
            }
        } else {
            false
        };
        let cursor = state.integers("meta:cursor")?;
        let scaler_meta = if state.tensors.contains_key("scaler:meta") {
            let values = state.integers("scaler:meta")?;
            let &[bits, good, skipped] = values.as_slice() else {
                return Err("invalid scaler:meta length".into());
            };
            let scale = f32::from_bits(bits as u32);
            if !scale.is_finite() || !(1.0..=65536.0).contains(&scale) || good < 0 || skipped < 0 {
                return Err("invalid scaler:meta values".into());
            }
            Some((scale, good as usize, skipped as usize))
        } else {
            None
        };

        let mut zclip = SpikeOnlyZClip4::new(device);
        zclip.steps = state.count("meta:zclip_steps")?;
        let mut zclip_bucket_steps = [zclip.steps; 4];
        if state.tensors.contains_key("meta:zclip_bucket_steps") {
            let counts = state.integers("meta:zclip_bucket_steps")?;
            if counts.len() != 4 || counts.iter().any(|&v| v < 0 || v as usize > zclip.steps) {
                return Err("invalid ZClip bucket counters".into());
            }
            zclip_bucket_steps = std::array::from_fn(|i| counts[i] as usize);
        }
        for i in 0..4 {
            zclip.mu[i] = state.tensor(&format!("zclip:mu.{i}"), device)?;
            zclip.m2[i] = state.tensor(&format!("zclip:m2.{i}"), device)?;
            zclip.fires[i] = state.tensor(&format!("zclip:fires.{i}"), device)?;
            if [
                zclip.mu[i].dims(),
                zclip.m2[i].dims(),
                zclip.fires[i].dims(),
            ] != [[1]; 3]
            {
                return Err(format!("invalid ZClip state shape for bucket {i}"));
            }
        }

        // Load into fresh maps: a parameter with no saved gradient history must
        // never inherit moments from an earlier use of this optimizer.
        let mut muon2d = HashMap::new();
        let mut muon3d = HashMap::new();
        let mut sink_mom = HashMap::new();
        let mut adam1d = HashMap::new();
        let mut adam2d = HashMap::new();
        let mut adam3d = HashMap::new();
        for (&pid, meta) in &self.meta {
            let name = &meta.name;
            match &meta.role {
                ParamRole::NorMuon2D {
                    out_dim, in_dim, ..
                } => {
                    let key = format!("opt:muon2d.mom.{name}");
                    if state.tensors.contains_key(&key) {
                        let st = Muon2DState {
                            mom: state.tensor(&key, device)?,
                            row_ema: state.tensor(&format!("opt:muon2d.ema.{name}"), device)?,
                        };
                        if st.mom.dims() != [*out_dim, *in_dim]
                            || st.row_ema.dims() != [1, *out_dim, 1]
                        {
                            return Err(format!("invalid Muon state shape for {name}"));
                        }
                        muon2d.insert(pid, st);
                    }
                }
                ParamRole::NorMuon3D {
                    experts,
                    out_dim,
                    in_dim,
                    ..
                } => {
                    let key = format!("opt:muon3d.mom.{name}");
                    if state.tensors.contains_key(&key) {
                        let st = Muon3DState {
                            mom: state.tensor(&key, device)?,
                            row_ema: state.tensor(&format!("opt:muon3d.ema.{name}"), device)?,
                        };
                        if st.mom.dims() != [*experts, *out_dim, *in_dim]
                            || st.row_ema.dims() != [*experts, *out_dim, 1]
                        {
                            return Err(format!("invalid expert Muon state shape for {name}"));
                        }
                        muon3d.insert(pid, st);
                    }
                }
                ParamRole::Sinkhorn { .. } => {
                    let key = format!("opt:sink.mom.{name}");
                    if state.tensors.contains_key(&key) {
                        let mom = state.tensor::<2>(&key, device)?;
                        if mom.dims() != meta.dims.as_slice() {
                            return Err(format!("invalid Sinkhorn state shape for {name}"));
                        }
                        sink_mom.insert(pid, mom);
                    }
                }
                ParamRole::AdamW { .. } => {
                    state.load_adam(&mut adam1d, pid, meta, device)?;
                    state.load_adam(&mut adam2d, pid, meta, device)?;
                    state.load_adam(&mut adam3d, pid, meta, device)?;
                }
            }
        }
        let swa = state.finish_swa(&self.schedule, completed, &self.swa_shapes)?;

        self.polar_express = polar_express;
        self.completed = completed;
        self.zclip = zclip;
        self.zclip_bucket_steps = zclip_bucket_steps;
        self.swa = swa;
        self.muon2d = muon2d;
        self.muon3d = muon3d;
        self.sink_mom = sink_mom;
        self.adam1d = adam1d;
        self.adam2d = adam2d;
        self.adam3d = adam3d;
        self.polar_eyes.clear();
        self.clear_cached_norms();
        if let (Some(scaler), Some((scale, good, skipped))) = (scaler, scaler_meta) {
            scaler.scale = scale;
            scaler.good_steps = good;
            scaler.skipped_steps = skipped;
        }
        Ok(cursor)
    }
}

/// Consume KBIN payloads by value to avoid duplicating large CPU SWA buffers.
struct OptimStateReader {
    tensors: HashMap<String, KbinTensor>,
}

impl OptimStateReader {
    fn take(&mut self, key: &str) -> Result<KbinTensor, String> {
        self.tensors
            .remove(key)
            .ok_or_else(|| format!("missing optimizer key {key}"))
    }

    fn integers(&mut self, key: &str) -> Result<Vec<i32>, String> {
        let t = self.take(key)?;
        match t.payload {
            KbinPayload::I32(v) if t.shape == [v.len()] => Ok(v),
            _ => Err(format!("expected i32 vector for {key}")),
        }
    }

    fn count(&mut self, key: &str) -> Result<usize, String> {
        match self.integers(key)?.as_slice() {
            &[n] if n >= 0 => Ok(n as usize),
            _ => Err(format!("invalid counter for {key}")),
        }
    }

    fn tensor<const D: usize>(&mut self, key: &str, device: &Device) -> Result<Tensor<D>, String> {
        let t = self.take(key)?;
        let dims: [usize; D] = t
            .shape
            .try_into()
            .map_err(|_| format!("invalid rank for {key}"))?;
        let KbinPayload::F32(data) = t.payload else {
            return Err(format!("expected f32 tensor for {key}"));
        };
        if dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) != Some(data.len()) {
            return Err(format!("invalid tensor size for {key}"));
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(format!("non-finite optimizer state for {key}"));
        }
        Ok(Tensor::from_data(TensorData::new(data, dims), device))
    }

    fn load_adam<const D: usize>(
        &mut self,
        dst: &mut HashMap<ParamId, AdamWState<D>>,
        pid: ParamId,
        meta: &ParamMeta,
        device: &Device,
    ) -> Result<(), String> {
        let name = &meta.name;
        let key = format!("opt:adam{D}d.m.{name}");
        if self.tensors.contains_key(&key) {
            let st = AdamWState::<D> {
                m: self.tensor(&key, device)?,
                v: self.tensor(&format!("opt:adam{D}d.v.{name}"), device)?,
                step: self.count(&format!("opt:adam{D}d.step.{name}"))?,
            };
            if st.m.dims() != meta.dims.as_slice() || st.v.dims() != meta.dims.as_slice() {
                return Err(format!("invalid Adam state shape for {name}"));
            }
            dst.insert(pid, st);
        }
        Ok(())
    }

    fn finish_swa(
        mut self,
        schedule: &KoraSchedule,
        completed: usize,
        shapes: &HashMap<String, Vec<usize>>,
    ) -> Result<TriSwa, String> {
        let mut swa = schedule.tri_swa();
        if self.tensors.contains_key("swa:count") || self.tensors.contains_key("swa:indices") {
            swa.count = self.count("swa:count")?;
            swa.indices = self
                .integers("swa:indices")?
                .into_iter()
                .map(|v| usize::try_from(v).map_err(|_| "negative SWA index".to_string()))
                .collect::<Result<_, _>>()?;
        } else {
            // Legacy archives have no past averages. Keep only reachable snapshots.
            swa.indices.retain(|&step| step > completed);
        }
        for (key, tensor) in self.tensors {
            let (dst, name) = if let Some(name) = key.strip_prefix("swa:lin.") {
                (&mut swa.tri_linear, name)
            } else if let Some(name) = key.strip_prefix("swa:quad.") {
                (&mut swa.tri_quad, name)
            } else if key.starts_with("opt:") {
                return Err(format!("unmatched optimizer state {key}"));
            } else {
                continue;
            };
            let KbinPayload::F32(values) = tensor.payload else {
                return Err(format!("expected f32 SWA tensor for {key}"));
            };
            if shapes.get(name) != Some(&tensor.shape) {
                return Err(format!("unexpected SWA name or shape for {key}"));
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(format!("non-finite SWA state for {key}"));
            }
            dst.insert(name.to_owned(), (tensor.shape, values));
        }
        swa.validate_state()?;
        if swa.count > 0 && swa.tri_linear.len() != shapes.len() {
            return Err("SWA averages do not cover the live model".into());
        }
        Ok(swa)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_schedule_matches_d3_d2_h3_and_vstack_snapshots() {
        let s = KoraSchedule::new_arena_cosine(1000, 32_768, true);
        assert_eq!(s.kind, ScheduleKind::CosineArena);
        assert_eq!(s.warm_steps(), 50);
        assert_eq!(s.at(25).factor, 0.5);
        assert_eq!(s.at(50).phase, "warmup");
        assert_eq!(s.at(51).phase, "cosine");
        assert!((s.at(525).factor - 0.55).abs() < 1e-14);
        assert_eq!(s.stable_end(), 800);
        assert_eq!(s.at(800).remaining, 1.0);
        assert_eq!(s.at(801).phase, "decay");
        assert!(s.at(801).remaining < 1.0);
        assert!((s.at(900).remaining - 0.5).abs() < 1e-14);
        assert_eq!(s.at(1000).remaining, 0.0);
        assert!((s.at(1000).factor - 0.020).abs() < 1e-14);
        assert_eq!(s.at(105).taper, 0.0);
        assert!(s.at(106).taper > 0.0);
        assert_eq!(s.at(700).group_multiplier("control_vec", 4.0), 1.5);
        assert_eq!(s.at(700).group_multiplier("canon", 10.0), 2.5);
        assert_eq!(s.at(50).e2_lambda, 0.0);
        assert!((s.at(100).e2_lambda - 0.003).abs() < 1e-8);
        assert_eq!(s.at(850).e2_lambda, E2_LAM_MAX);
        assert!((s.at(925).e2_lambda - 0.003).abs() < 1e-8);
        assert_eq!(s.at(1000).e2_lambda, 0.0);
        let long = KoraSchedule::new_arena_cosine(10_000, 1_000_000, false);
        assert_eq!(long.at(4000).taper, 1.0);
        assert_eq!(long.at(4000).e2_lambda, 0.0);
        assert_eq!(long.at(10_000).bias_rate, 0.025);
        assert_eq!(long.bias_freeze_start(), 10_001);

        // run_u1024m_rocm_s4829_vstack/results.json
        let arena = KoraSchedule::new_arena_cosine(8045, 32_768, true);
        assert_eq!(arena.warm_steps(), 241);
        for (step, expected) in [
            (670, 0.9933060470286472),
            (4022, 0.5719108256683123),
            (6704, 0.16399302506428054),
            (7375, 0.10439135994865291),
        ] {
            assert!((arena.at(step).factor - expected).abs() < 1e-14);
        }
        let mut indices: Vec<_> = (7804..8045).step_by(15).collect();
        indices.push(8045);
        assert_eq!(indices.len(), 18);
        assert_eq!(arena.tri_swa().indices, indices);
        assert_eq!(
            s.tri_swa().indices,
            (872..=1000).step_by(8).collect::<Vec<_>>()
        );
        let tiny = KoraSchedule::new_arena_cosine(3, 64, true);
        assert_eq!(tiny.tri_swa().indices, [1, 2, 3]);
        let legacy = KoraSchedule::new_arena_cosine(1000, 64, false);
        assert_eq!(legacy.tri_swa().indices, (984..=1000).collect::<Vec<_>>());
        let wsd = KoraSchedule::new(8045, 32_768, true);
        assert_eq!(wsd.kind, ScheduleKind::Wsd510M);
        assert_eq!(wsd.at(4022).factor, 1.0);
        assert_eq!(wsd.at(8045).bias_rate, 0.0);
        assert_eq!(wsd.tri_swa().indices, TriSwa::new(8045, true).indices);
        assert_eq!(
            wsd.tri_swa().indices,
            (7805..=8045).step_by(16).collect::<Vec<_>>()
        );
    }

    // Sparse gradients cover all four buckets, both Muon ranks and all Adam ranks.
    fn sample_grads(m: &KoraModel, dev: &Device) -> GradientsParams {
        fn add<const D: usize>(
            grads: &mut GradientsParams,
            param: &Param<Tensor<D>>,
            dev: &Device,
        ) {
            let shape = param.dims();
            let values = (0..shape.iter().product::<usize>())
                .map(|i| ((i * 97 % 991) as f32 - 495.0) / 11.0)
                .collect::<Vec<_>>();
            grads.register(
                param.id,
                Tensor::<D>::from_data(TensorData::new(values, shape), dev),
            );
        }
        let mut grads = GradientsParams::new();
        add(&mut grads, &m.emb, dev);
        add(&mut grads, &m.final_norm.gamma, dev);
        add(&mut grads, &m.depth[0].query, dev);
        add(&mut grads, &m.depth[0].identity_logit, dev);
        add(&mut grads, &m.bank.as_ref().unwrap().values, dev);
        add(&mut grads, &m.bank.as_ref().unwrap().k1, dev);
        add(&mut grads, &m.layers[0].attn.q.weight, dev);
        add(&mut grads, &m.layers[2].experts.as_ref().unwrap().up, dev);
        grads
    }

    #[test]
    fn cached_amp_norms_and_updated_weights_are_bit_exact() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&cfg, &dev);
        let mut loads = KoraLoadStates::new(&cfg, &dev);
        let mut cached_loads = loads.clone();
        let schedule = KoraSchedule::new(1000, 64, true);
        let mut plain = Optim510M::new(&model, &cfg, schedule.clone(), &dev);
        let mut cached = Optim510M::new(&model, &cfg, schedule, &dev);
        let mut scaler = DynamicGradScaler::new(16.0);
        scaler.growth_interval = 1;
        let mut cached_scaler = scaler.clone();
        let mut a = sample_grads(&model, &dev);
        let mut b = sample_grads(&model, &dev);
        assert!(scaler.unscale_and_check(&model, &mut a, true, &dev));
        let loss = Tensor::from_data([1.0f32], &dev);
        let sq = cached_scaler
            .unscale_and_collect_norms(&model, &mut b, Some(&loss), &dev)
            .unwrap();
        assert_eq!(sq.len(), b.len());
        assert!(sq.contains_key(&model.layers[0].attn.q.weight.id));
        assert_eq!(cached_scaler.scale, scaler.scale);
        assert_eq!(scaler.scale, 32.0);
        let valid = Tensor::ones([1], &dev);
        let (a_model, a_norms) = plain.step(
            plain.prepare(1),
            model.clone(),
            a,
            &mut loads,
            &[],
            &[],
            &[],
            valid.clone(),
            &dev,
        );
        let (b_model, b_norms) = cached.step_with_norms(
            cached.prepare(1),
            model,
            b,
            &mut cached_loads,
            &[],
            &[],
            &[],
            valid,
            Some(&sq),
            &dev,
        );
        for (a, b) in a_norms.into_iter().zip(b_norms) {
            let a = a.into_scalar::<f32>();
            assert!(a > 0.0 && a.is_finite());
            assert_eq!(a.to_bits(), b.into_scalar::<f32>().to_bits());
        }
        let a = snapshot_pytorch_weights(&a_model, &loads);
        let b = snapshot_pytorch_weights(&b_model, &cached_loads);
        assert_eq!(a.tensors.len(), b.tensors.len());
        for (name, tensor) in a.tensors {
            let other = b.get(&name);
            assert_eq!(tensor.shape, other.shape, "{name}");
            assert!(
                tensor
                    .as_f32()
                    .iter()
                    .zip(other.as_f32())
                    .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
                "weight mismatch: {name}"
            );
        }

        let mut overflow = sample_grads(&a_model, &dev);
        let q = &a_model.layers[0].attn.q.weight;
        overflow.register(q.id, Tensor::<2>::full(q.dims(), f32::MAX, &dev));
        assert!(
            scaler
                .unscale_and_collect_norms(&a_model, &mut overflow, None, &dev)
                .is_none()
        );
        let nan = Tensor::from_data([f32::NAN], &dev);
        assert!(
            scaler
                .unscale_and_collect_norms(&a_model, &mut GradientsParams::new(), Some(&nan), &dev)
                .is_none()
        );
        assert_eq!(
            (scaler.scale, scaler.good_steps, scaler.skipped_steps),
            (8.0, 0, 2)
        );
    }

    #[test]
    fn implicit_norms_are_step_scoped_and_explicit_norms_take_precedence() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Dense);
        let mut model = KoraModel::new(&cfg, &dev);
        let mut loads = KoraLoadStates::new(&cfg, &dev);
        let mut opt = Optim510M::new(&model, &cfg, KoraSchedule::new(1000, 64, true), &dev);
        let mut scaler = DynamicGradScaler::new(16.0);
        let id = model.final_norm.gamma.id;
        let explicit = HashMap::from([(id, Tensor::from_data([9.0f32], &dev))]);
        for step in 1..=3 {
            let mut grads = GradientsParams::new();
            grads.register(id, Tensor::<1>::full([cfg.d], scaler.scale, &dev));
            assert!(scaler.unscale_with_loss(
                &model,
                &mut grads,
                Tensor::ones([1], &dev),
                Some(&mut opt),
                &dev,
            ));
            assert_eq!(opt.unscaled_sq_step, Some(step));
            assert_eq!(
                opt.unscaled_sq[&id].clone().into_scalar::<f32>(),
                cfg.d as f32
            );
            // Distinguish the cache from a fresh reduction of the gradient.
            opt.unscaled_sq
                .insert(id, Tensor::from_data([4.0f32], &dev));
            if step == 2 {
                opt.unscaled_sq_step = Some(1);
            }
            let norms;
            (model, norms) = opt.step_with_norms(
                opt.prepare(step),
                model,
                grads,
                &mut loads,
                &[],
                &[],
                &[],
                Tensor::ones([1], &dev),
                (step == 3).then_some(&explicit),
                &dev,
            );
            let expected = [2.0, (cfg.d as f32).sqrt(), 3.0][step - 1];
            assert_eq!(
                norms[ZClipBucket::TrunkAdam as usize]
                    .clone()
                    .into_scalar::<f32>(),
                expected
            );
            assert!(opt.unscaled_sq.is_empty());
            assert_eq!(opt.unscaled_sq_step, None);
        }
    }

    #[test]
    fn finite_check_includes_muon_and_rejects_bad_loss() {
        let dev = Device::flex();
        let model = KoraModel::new(&KoraConfig::mini(ArchMode::Full), &dev);
        let q = &model.layers[0].attn.q.weight;
        let loss = Tensor::from_data([1.0f32], &dev);
        let mut grads = GradientsParams::new();
        for dtype in [FloatDType::F32, FloatDType::BF16] {
            grads.register(q.id, Tensor::<2>::full(q.dims(), 2.0, &dev).cast(dtype));
            let sq = check_finite_and_collect_norms(&model, &grads, &loss, &dev).unwrap();
            assert_eq!(sq.len(), 1);
            assert_eq!(
                sq[&q.id].clone().into_scalar::<f32>(),
                4.0 * q.dims().iter().product::<usize>() as f32
            );
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            grads.register(q.id, Tensor::<2>::full(q.dims(), bad, &dev));
            assert!(check_finite_and_collect_norms(&model, &grads, &loss, &dev).is_none());
            let loss = Tensor::from_data([bad], &dev);
            assert!(
                check_finite_and_collect_norms(&model, &GradientsParams::new(), &loss, &dev)
                    .is_none()
            );
        }
    }

    #[test]
    fn empty_zclip_buckets_keep_history_and_warm_up_independently() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&cfg, &dev);
        let mut opt = Optim510M::new(&model, &cfg, KoraSchedule::new(100, 64, true), &dev);
        let mut steps = [0; 4];
        let mut grads = GradientsParams::new();
        let id = model.final_norm.gamma.id;
        for value in [1.0, 2.0] {
            grads.register(id, Tensor::<1>::full([cfg.d], value, &dev));
            opt.zclip
                .clip(&model, &mut grads, &opt.meta, Some(&mut steps), None, &dev);
        }
        let history = |z: &SpikeOnlyZClip4| {
            [z.mu[1].clone(), z.m2[1].clone(), z.fires[1].clone()].map(|v| v.into_scalar::<f32>())
        };
        let before = history(&opt.zclip);
        assert!(before[0] > 0.0 && before[1] > 0.0);
        let mut grads = GradientsParams::new();
        grads.register(model.emb.id, Tensor::<2>::ones(model.emb.dims(), &dev));
        let stale = HashMap::from([(id, Tensor::ones([1], &dev))]);
        let norms = opt.zclip.clip(
            &model,
            &mut grads,
            &opt.meta,
            Some(&mut steps),
            Some(&stale),
            &dev,
        );
        assert_eq!(norms[1].clone().into_scalar::<f32>(), 0.0);
        assert_eq!(history(&opt.zclip), before);
        assert_eq!(steps, [1, 2, 0, 0]);
        assert_eq!(
            opt.zclip.mu[0].clone().into_scalar::<f32>(),
            norms[0].clone().into_scalar::<f32>()
        );
    }

    #[test]
    fn corrupt_state_is_rejected_before_commit() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        let model = KoraModel::new(&cfg, &dev);
        let schedule = KoraSchedule::new(3, 64, true);
        let mut saved = Optim510M::new(&model, &cfg, schedule.clone(), &dev);
        let grads = sample_grads(&model, &dev);
        let (model, _) = saved.step(
            saved.prepare(1),
            model,
            grads,
            &mut KoraLoadStates::new(&cfg, &dev),
            &[],
            &[],
            &[],
            Tensor::ones([1], &dev),
            &dev,
        );
        let path = std::env::temp_dir().join(format!("kora_bad_state_{}.kbin", std::process::id()));
        saved
            .save_state_full(&path, &[42], Some(&DynamicGradScaler::new(64.0)))
            .unwrap();
        let original = KbinArchive::load(&path).unwrap().tensors;
        std::fs::remove_file(path).unwrap();
        let mut live = Optim510M::new(&model, &cfg, schedule, &dev);
        let mut scaler = DynamicGradScaler::new(8.0);
        let mut reject = |tensors, expected: &str| {
            let err = live
                .load_state_from_archive(KbinArchive { tensors }, &dev, Some(&mut scaler))
                .unwrap_err();
            assert!(err.contains(expected), "{err}");
            assert_eq!(
                (
                    live.completed,
                    live.zclip.steps,
                    live.swa.count,
                    scaler.scale
                ),
                (0, 0, 0, 8.0)
            );
            assert!(live.muon2d.is_empty() && live.adam1d.is_empty() && live.sink_mom.is_empty());
        };
        for key in [
            "opt:muon2d.mom.layers.0.q.weight",
            "opt:muon3d.ema.layers.2.experts.up",
            "opt:sink.mom.emb.weight",
            "opt:adam1d.m.final.weight",
            "opt:adam3d.v.bank.k1",
            "zclip:mu.0",
            "zclip:m2.2",
            "zclip:fires.3",
            "swa:lin.weight:emb.weight",
            "swa:quad.weight:semantic.1.b1",
        ] {
            let mut tensors = original.clone();
            let KbinPayload::F32(values) = &mut tensors.get_mut(key).unwrap().payload else {
                unreachable!()
            };
            values[0] = if key.contains("muon") {
                f32::INFINITY
            } else {
                f32::NAN
            };
            reject(tensors, key);
        }
        for (key, wrong) in [("meta:arena_policy", 1), ("meta:v30_dynamics", 0)] {
            let mut tensors = original.clone();
            tensors.get_mut(key).unwrap().payload = KbinPayload::I32(vec![wrong]);
            reject(tensors, key);
        }
        let mut legacy = original.clone();
        legacy.remove("meta:schedule_steps");
        legacy.remove("meta:schedule_kind");
        legacy.get_mut("meta:completed").unwrap().payload = KbinPayload::I32(vec![4]);
        reject(legacy, "exceeds schedule horizon");
        for corruption in ["omit", "rename", "transpose"] {
            let mut tensors = original.clone();
            for prefix in ["swa:lin.", "swa:quad."] {
                let key = format!("{prefix}weight:emb.weight");
                let mut t = tensors.remove(&key).unwrap();
                match corruption {
                    "omit" => continue,
                    "rename" => tensors.insert(format!("{prefix}weight:unknown"), t),
                    _ => {
                        t.shape.swap(0, 1);
                        tensors.insert(key, t)
                    }
                };
            }
            reject(tensors, "SWA");
        }
        live.load_state_from_archive(KbinArchive { tensors: original }, &dev, Some(&mut scaler))
            .unwrap();
        assert_eq!(live.swa.tri_linear, saved.swa.tri_linear);
        assert_eq!(live.zclip_bucket_steps, saved.zclip_bucket_steps);
    }

    #[test]
    fn wrong_shape_moments_are_rejected_transactionally() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&cfg, &dev);
        let schedule = KoraSchedule::new(1000, 64, true);
        let mut saved = Optim510M::new(&model, &cfg, schedule.clone(), &dev);
        let grads = sample_grads(&model, &dev);
        let (model, _) = saved.step(
            saved.prepare(1),
            model,
            grads,
            &mut KoraLoadStates::new(&cfg, &dev),
            &[],
            &[],
            &[],
            Tensor::ones([1], &dev),
            &dev,
        );
        let path = std::env::temp_dir().join(format!("kora_moments_{}.kbin", std::process::id()));
        saved
            .save_state_full(&path, &[42], Some(&DynamicGradScaler::new(64.0)))
            .unwrap();
        let archive = KbinArchive::load(&path).unwrap();
        std::fs::remove_file(path).unwrap();

        let mut live = Optim510M::new(&model, &cfg, schedule, &dev);
        let mut scaler = DynamicGradScaler::new(8.0);
        live.unscaled_sq
            .insert(model.emb.id, Tensor::ones([1], &dev));
        live.unscaled_sq_step = Some(1);
        for (prefix, name) in [
            ("adam1d", "final.weight"),
            ("adam2d", "bank.values.weight"),
            ("adam3d", "bank.k1"),
            ("sink", "emb.weight"),
        ] {
            let mut tensors = archive.tensors.clone();
            // Keep the rank and both Adam shapes consistent with each other.
            let moments: &[&str] = if prefix == "sink" {
                &["mom"]
            } else {
                &["m", "v"]
            };
            for moment in moments {
                let t = tensors
                    .get_mut(&format!("opt:{prefix}.{moment}.{name}"))
                    .unwrap();
                t.shape[0] += 1;
                t.payload = KbinPayload::F32(vec![0.0; t.shape.iter().product()]);
            }
            let err = live
                .load_state_from_archive(KbinArchive { tensors }, &dev, Some(&mut scaler))
                .unwrap_err();
            assert!(err.contains("state shape") && err.contains(name), "{err}");
            assert_eq!(
                (live.completed, live.zclip.steps, scaler.scale),
                (0, 0, 8.0)
            );
            assert!(live.adam1d.is_empty() && live.adam2d.is_empty() && live.adam3d.is_empty());
            assert!(live.sink_mom.is_empty() && live.muon2d.is_empty());
            assert_eq!(live.unscaled_sq_step, Some(1));
            assert_eq!(live.unscaled_sq.len(), 1);
        }
        assert_eq!(
            live.load_state_from_archive(archive, &dev, Some(&mut scaler))
                .unwrap(),
            [42]
        );
        assert_eq!(
            (live.completed, live.zclip.steps, scaler.scale),
            (1, 1, 64.0)
        );
        assert!(live.unscaled_sq.is_empty());
        assert_eq!(live.unscaled_sq_step, None);
    }

    #[test]
    fn full_checkpoint_restores_swa_scaler_and_rejects_partial_state() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let mut model = KoraModel::new(&cfg, &dev);
        let mut loads = KoraLoadStates::new(&cfg, &dev);
        let schedule = KoraSchedule::new_arena_cosine(4, 64, true);
        let mut opt = Optim510M::new(&model, &cfg, schedule.clone(), &dev);
        for step in 1..=2 {
            let grads = sample_grads(&model, &dev);
            (model, _) = opt.step(
                opt.prepare(step),
                model,
                grads,
                &mut loads,
                &[],
                &[],
                &[],
                Tensor::ones([1], &dev),
                &dev,
            );
        }
        assert_eq!(opt.swa.count, 2);
        assert_ne!(
            opt.swa.tri_linear["weight:emb.weight"],
            opt.swa.tri_quad["weight:emb.weight"]
        );
        let mut scaler = DynamicGradScaler::new(64.25);
        scaler.good_steps = 17;
        scaler.skipped_steps = 16_777_217;
        let path =
            std::env::temp_dir().join(format!("kora_optim_full_{}.kbin", std::process::id()));
        opt.save_state_full(&path, &[-7, 42], Some(&scaler))
            .unwrap();
        let mut restored = Optim510M::new(&model, &cfg, schedule.clone(), &dev);
        let mut amp = DynamicGradScaler::new(1.0);
        let cursor = restored
            .load_state_full(&path, &dev, Some(&mut amp))
            .unwrap();
        assert_eq!(cursor, [-7, 42]);
        assert_eq!(restored.completed, 2);
        assert_eq!(restored.zclip.steps, 2);
        assert_eq!(restored.swa.count, opt.swa.count);
        assert_eq!(restored.swa.indices, opt.swa.indices);
        assert_eq!(restored.swa.tri_linear, opt.swa.tri_linear);
        assert_eq!(restored.swa.tri_quad, opt.swa.tri_quad);
        assert_eq!(
            (amp.scale, amp.good_steps, amp.skipped_steps),
            (64.25, 17, 16_777_217)
        );
        assert!(restored.swa.record(&model, &loads, 3));
        assert!(opt.swa.record(&model, &loads, 3));
        assert_eq!(restored.swa.tri_linear, opt.swa.tri_linear);
        assert_eq!(restored.swa.tri_quad, opt.swa.tri_quad);

        for mismatch in [
            KoraSchedule::new(4, 64, true),
            KoraSchedule::new_arena_cosine(5, 64, true),
        ] {
            let mut other = Optim510M::new(&model, &cfg, mismatch, &dev);
            assert!(
                other
                    .load_state(&path, &dev)
                    .unwrap_err()
                    .contains("schedule mismatch")
            );
            assert_eq!(other.completed, 0);
        }
        let mut items: Vec<_> = KbinArchive::load(&path)
            .unwrap()
            .tensors
            .into_iter()
            .filter(|(k, _)| k != "swa:quad.weight:emb.weight")
            .map(|(k, t)| (k, t.shape, t.payload))
            .collect();
        KbinArchive::save(&path, &items).unwrap();
        let mut fresh = Optim510M::new(&model, &cfg, schedule, &dev);
        let mut untouched = DynamicGradScaler::new(8.0);
        assert!(
            fresh
                .load_state_full(&path, &dev, Some(&mut untouched))
                .is_err()
        );
        assert_eq!(
            (fresh.completed, fresh.zclip.steps, fresh.swa.count),
            (0, 0, 0)
        );
        assert!(fresh.muon2d.is_empty() && fresh.adam1d.is_empty());
        assert_eq!(untouched.scale, 8.0);

        // Legacy raw checkpoints have no contract, scaler or previous candidates.
        items.retain(|(k, _, _)| {
            !k.starts_with("swa:")
                && !k.starts_with("meta:schedule_")
                && !matches!(
                    k.as_str(),
                    "scaler:meta"
                        | "meta:arena_policy"
                        | "meta:v30_dynamics"
                        | "meta:zclip_bucket_steps"
                )
        });
        KbinArchive::save(&path, &items).unwrap();
        assert_eq!(
            fresh
                .load_state_full(&path, &dev, Some(&mut untouched))
                .unwrap(),
            [-7, 42]
        );
        assert_eq!(fresh.swa.indices, [3, 4]);
        assert_eq!(fresh.swa.count, 0);
        assert_eq!(untouched.scale, 8.0);
        fresh.enable_swa = false;
        fresh.swa = fresh.schedule.tri_swa();
        fresh.save_state(&path, &[]).unwrap();
        restored.load_state(&path, &dev).unwrap();
        assert_eq!(restored.swa.count, 0);
        assert!(restored.swa.record(&model, &loads, 3));
        assert_eq!(restored.swa.indices, [3, 4]);
        assert_eq!(restored.swa.count, 1);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arena_and_production_e5_splits_and_zclip_buckets() {
        let dev = Device::flex();
        let wsd = KoraSchedule::new(100, 64, true);
        let cosine = KoraSchedule::new_arena_cosine(100, 64, true);
        for (stack, expected) in [(false, [1, 71, 49, 74]), (true, [1, 92, 48, 78])] {
            let cfg = KoraConfig::arena_25m(ArchMode::Full, 16).with_vstack(stack);
            assert!(uses_arena_policy(&wsd, &cfg));
            let model = KoraModel::new(&cfg, &dev);
            let opt = Optim510M::new(&model, &cfg, cosine.clone(), &dev);
            let mut buckets = [0; 4];
            for bucket in opt.meta.values().filter_map(|m| m.zclip_bucket) {
                buckets[bucket as usize] += 1;
            }
            assert_eq!(buckets, expected, "vstack={stack}");
            for layer in &model.layers {
                let ParamRole::NorMuon2D { split, .. } = &opt.meta[&layer.attn.kv.weight.id].role
                else {
                    panic!("expected KV Muon");
                };
                assert_eq!(split, &[(4, 64, 256)]);
            }
        }

        let mini = KoraConfig::mini(ArchMode::Full);
        let flagship = KoraConfig::flagship_510m(ArchMode::Full, 16);
        assert!(uses_arena_policy(&cosine, &mini));
        for (cfg, expected) in [(&mini, (2, 32, 64)), (&flagship, (2, 256, 768))] {
            let arena = uses_arena_policy(&wsd, cfg);
            assert!(!arena);
            assert_eq!(kv_split(cfg, arena, true), [expected]);
        }
        let model = KoraModel::new(&mini, &dev);
        let opt = Optim510M::new(&model, &mini, wsd, &dev);
        let ptr = model.pointer.as_ref().unwrap();
        assert_eq!(
            opt.meta[&ptr.qn_w.id].zclip_bucket,
            Some(ZClipBucket::PtrVec)
        );
        assert_eq!(
            opt.meta[&ptr.w_sharp.id].zclip_bucket,
            Some(ZClipBucket::PtrVec)
        );
    }

    #[test]
    fn vstack_rates_and_clipping_partition() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        let model = KoraModel::new(&cfg, &dev);
        let opt = Optim510M::new(&model, &cfg, KoraSchedule::new(100, 64, true), &dev);
        let v2 = model.semantic[0].v2.as_ref().unwrap();
        let v3 = model.memory.as_ref().unwrap().v3.as_ref().unwrap();
        let v5 = model.pointer.as_ref().unwrap().v5.as_ref().unwrap();
        for (id, bucket, decay) in [
            (v2.gate_ctx.weight.id, ZClipBucket::HcRoute, true),
            (v2.gate_r.id, ZClipBucket::HcRoute, true),
            (v3.band_gates[0].weight.id, ZClipBucket::HcRoute, true),
            (v3.gate_m.id, ZClipBucket::HcRoute, true),
            (v5.w_ver.id, ZClipBucket::PtrVec, true),
            (v5.w_agr.id, ZClipBucket::PtrVec, true),
            (v2.read_w.id, ZClipBucket::TrunkAdam, false),
            (v3.stream_scale.id, ZClipBucket::TrunkAdam, false),
            (
                model.depth[1].value_anchor_logits.as_ref().unwrap().id,
                ZClipBucket::TrunkAdam,
                false,
            ),
            (v5.v_gate.id, ZClipBucket::TrunkAdam, false),
        ] {
            let meta = &opt.meta[&id];
            let ParamRole::AdamW { group, mult, wd } = meta.role else {
                panic!("expected AdamW")
            };
            assert_eq!(meta.zclip_bucket, Some(bucket));
            assert_eq!(group, if decay { "w14_wd01" } else { "w14_nodecay" });
            assert_eq!(wd, if decay { 0.015 } else { 0.0 });
            assert_eq!(opt.schedule.at(85).group_multiplier(group, mult), 1.0);
        }
    }

    #[test]
    fn amp_rejects_bad_loss_and_gradients_before_commit() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let m = KoraModel::new(&cfg, &dev);
        let mut opt = Optim510M::new(&m, &cfg, KoraSchedule::new(4, 64, true), &dev);
        let mut scaler = DynamicGradScaler::new(16.0);
        for (loss, g) in [(f32::NAN, 1.0f32), (1.0, f32::MAX)] {
            opt.unscaled_sq_step = Some(1);
            opt.unscaled_sq.insert(m.emb.id, Tensor::ones([1], &dev));
            let mut grads = GradientsParams::new();
            grads.register(
                m.layers[0].attn.q.weight.id,
                Tensor::<2>::full([64, 64], g, &dev),
            );
            assert!(!scaler.unscale_with_loss(
                &m,
                &mut grads,
                Tensor::from_data([loss], &dev),
                Some(&mut opt),
                &dev
            ));
            assert_eq!((opt.completed, opt.swa.count, opt.zclip.steps), (0, 0, 0));
            assert!(opt.unscaled_sq.is_empty());
            assert_eq!(opt.unscaled_sq_step, None);
        }
        assert_eq!(scaler.scale, 4.0);
        let mut grads = GradientsParams::new();
        grads.register(m.emb.id, Tensor::<2>::ones([128, 64], &dev));
        let norms = opt.zclip.clip(&m, &mut grads, &opt.meta, None, None, &dev);
        assert!(norms[0].clone().into_scalar::<f32>() > 90.0);
        assert_eq!(
            grads
                .remove::<2>(m.emb.id)
                .unwrap()
                .min()
                .into_scalar::<f32>(),
            1.0
        );
        assert_eq!(opt.zclip.steps, 0);
    }

    #[test]
    fn schedule_matches_python_halfway_cases() {
        assert_eq!(KoraSchedule::new(150, 64, true).warm_steps(), 4);
        assert_eq!(KoraSchedule::new(10, 64, true).stable_end(), 8);
        assert_eq!(swa_window_size(4350, true), 130);
        assert_eq!(swa_window_size(1100, false), 16);
    }

    #[test]
    fn d1_excludes_bos_at_either_edge() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&cfg, &dev);
        let id = model.emb.id;
        for bos in [0, 3] {
            let mut opt = Optim510M::new(&model, &cfg, KoraSchedule::new(2, 64, true), &dev);
            opt.bos_id = bos;
            let mut rows = vec![1.0f32, 2.0, 3.0];
            rows.insert(bos, 10.0);
            let x = Tensor::<2>::from_data(TensorData::new(rows, [4, 1]), &dev);
            let w = opt.step_sinkhorn_2d(id, x.clone(), x, true, 0.0, 0.01);
            let mut w = w.into_data().try_to_vec::<f32>().unwrap();
            let mut m = opt.sink_mom[&id]
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!((m.remove(bos) - 0.5).abs() < 1e-6);
            // The vocabulary mean norm is 2.0, so tau = 0.5.
            assert!((m[0] - 0.05 / 1.5).abs() < 1e-6);
            w.remove(bos);
            assert!((w.iter().sum::<f32>() / 3.0 - 1.998).abs() < 1e-6);
        }
    }

    #[test]
    fn grouped_muon_matches_independent_split_and_expert_updates() {
        let dev = Device::flex();
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        cfg.kv = 2;
        let model = KoraModel::new(&cfg, &dev);
        let mut opt = Optim510M::new(&model, &cfg, KoraSchedule::new(2, 64, false), &dev);
        let kv = model.layers[0].attn.kv.weight.id;
        let bank = model.layers[2].experts.as_ref().unwrap().up.id;
        let mut grads = GradientsParams::new();
        // Non-E5 K/V have different shapes. V and the four experts share one batch.
        let make = |n: usize| {
            (0..n)
                .map(|i| ((i * 3137 % 7919) as f32 - 3959.0) / 4000.0)
                .collect::<Vec<_>>()
        };
        let kg = Tensor::<2>::from_data(TensorData::new(make(64 * 128), [64, 128]), &dev);
        let eg = Tensor::<3>::from_data(TensorData::new(make(4 * 64 * 64), [4, 64, 64]), &dev);
        grads.register(kv, kg.clone());
        grads.register(bank, eg.clone());
        opt.prepare_muon_directions(&mut grads, &dev);
        let independent = |g: Tensor<3>| {
            let [n, r, c] = g.dims();
            let look = nesterov_lookahead(&mut Tensor::zeros([n, r, c], &dev), g);
            normalize_rows_3d(polar5_3d(look), Tensor::zeros([n, r, 1], &dev))
        };
        let kg = kg.transpose();
        let (k, ke) = independent(kg.clone().slice([0..64, 0..64]).reshape([2, 32, 64]));
        let (v, ve) = independent(kg.slice([64..128, 0..64]).reshape([1, 64, 64]));
        let (e, ee) = independent(eg.swap_dims(1, 2));
        let expected = Tensor::cat(vec![k.reshape([64, 64]), v.reshape([64, 64])], 0);
        let ema = Tensor::cat(vec![ke.reshape([1, 64, 1]), ve], 1);
        assert!(
            (grads.remove::<2>(kv).unwrap().transpose() - expected)
                .abs()
                .max()
                .into_scalar::<f32>()
                < 1e-5
        );
        assert!(
            (grads.remove::<3>(bank).unwrap().swap_dims(1, 2) - e)
                .abs()
                .max()
                .into_scalar::<f32>()
                < 1e-5
        );
        assert!(
            (opt.muon2d[&kv].row_ema.clone() - ema)
                .abs()
                .max()
                .into_scalar::<f32>()
                < 1e-6
        );
        assert!(
            (opt.muon3d[&bank].row_ema.clone() - ee)
                .abs()
                .max()
                .into_scalar::<f32>()
                < 1e-6
        );
        assert_eq!(opt.polar_eyes.len(), 2);
        assert_eq!(opt.muon2d.len(), 1);
        assert_eq!(opt.muon3d.len(), 1);
    }

    #[test]
    fn nesterov_matches_pytorch_lerp() {
        let dev = Device::flex();
        let mut mom = Tensor::<1>::zeros([1], &dev);
        // PyTorch FP32: m.lerp_(g, 1 - 0.95), followed by g.lerp(m, 0.95).
        for (g, expected_m, expected_look) in [
            (1.0f32, 0.05f32, 0.09750001f32),
            (-0.5, 0.022499999, -0.0036250055),
        ] {
            let grad = Tensor::<1>::from_data([g], &dev);
            let look: f32 = nesterov_lookahead(&mut mom, grad).into_scalar();
            let m: f32 = mom.clone().into_scalar();
            assert!((m - expected_m).abs() < 5e-9);
            assert!((look - expected_look).abs() < 1e-8);
        }
    }

    #[test]
    fn polar5_is_near_orthogonal() {
        let dev = Device::flex();
        let mut vals = Vec::with_capacity(32 * 32);
        let mut s: u64 = 4829;
        for _ in 0..(32 * 32) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let f = (((s >> 33) as f32) / (u32::MAX as f32)) - 0.5;
            vals.push(f);
        }
        let g = Tensor::<3>::from_data(TensorData::new(vals, [1, 32, 32]), &dev);
        let u = polar5_3d(g);
        let gram = u.clone().matmul(u.swap_dims(1, 2)).squeeze_dim::<2>(0);
        let mut eye = vec![0.0f32; 32 * 32];
        for i in 0..32 {
            eye[i * 32 + i] = 1.0;
        }
        let eye_t = Tensor::<2>::from_data(TensorData::new(eye, [32, 32]), &dev);
        let err: f32 = (gram - eye_t).abs().max().into_scalar();
        assert!(err < 0.25, "polar5 orthogonality error too large: {err}");
    }

    #[test]
    fn sinkhorn_balance_has_unit_rms() {
        let dev = Device::flex();
        let mut vals = Vec::with_capacity(64 * 32);
        let mut s: u64 = 9059;
        for _ in 0..(64 * 32) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let f = (((s >> 33) as f32) / (u32::MAX as f32)) - 0.5;
            vals.push(f);
        }
        let m = Tensor::<2>::from_data(TensorData::new(vals, [64, 32]), &dev);
        let b = balance_direction_2d(m);
        let row_rms: f32 = b.powf_scalar(2.0).mean_dim(1).sqrt().mean().into_scalar();
        assert!(
            (row_rms - 1.0).abs() < 0.05,
            "Sinkhorn unit row RMS failed: {row_rms}"
        );
    }

    #[test]
    fn wsd_schedule_phases_and_e2_ramp() {
        let sched = KoraSchedule::new(1000, 32_768, true);
        let r1 = sched.at(1);
        assert_eq!(r1.phase, "warmup");
        assert_eq!(r1.e2_lambda, 0.0);
        let r500 = sched.at(500);
        assert_eq!(r500.phase, "stable");
        assert!((r500.factor - 1.0).abs() < 1e-9);
        assert!((r500.e2_lambda - E2_LAM_MAX).abs() < 1e-6);
        let r1000 = sched.at(1000);
        assert_eq!(r1000.phase, "decay");
        assert!((r1000.factor - 0.020).abs() < 1e-6);
        assert_eq!(r1000.e2_lambda, 0.0);
        assert_eq!(r1000.bias_rate, 0.0); // frozen in TriSWA tail
    }

    #[test]
    fn polar_express4_matches_v31_and_round_trips_in_optim510m() {
        let dev = Device::flex();
        let pe_cfg = PolarExpressConfig::balanced_4step();
        let make = |n: usize, seed: u64| {
            let mut s = seed;
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (((s >> 32) as u32 as f32) / (u32::MAX as f32)) - 0.5
                })
                .collect::<Vec<_>>()
        };

        // Wide [2, 32, 64] and tall [2, 64, 32] batched matrices must match optim_v31 < 1e-5.
        for ([b, r, c], seed) in [([2, 32, 64], 4829_u64), ([2, 64, 32], 9059_u64)] {
            let g = Tensor::<3>::from_data(TensorData::new(make(b * r * c, seed), [b, r, c]), &dev);
            let fast = polar_express4_cached(g.clone(), AmpPrecision::F32);
            let ref_out = crate::optim_v31::polar_express_3d_batched(g, &pe_cfg, AmpPrecision::F32);
            assert_eq!(fast.dims(), [b, r, c]);
            let diff: f32 = (fast - ref_out).abs().max().into_scalar();
            assert!(
                diff < 1e-5,
                "polar_express4 mismatch on [{b}, {r}, {c}]: max_diff={diff:.3e}"
            );
        }

        // Default is false in both constructors; builder enables opt-in Polar-Express.
        let cfg = KoraConfig::mini(ArchMode::Full);
        let mut model = KoraModel::new(&cfg, &dev);
        let mut loads = KoraLoadStates::new(&cfg, &dev);
        let schedule = KoraSchedule::new(4, 64, true);
        let default_opt = Optim510M::new(&model, &cfg, schedule.clone(), &dev);
        assert!(!default_opt.polar_express);
        let post_opt = Optim510M::new_posttrain(&model, &cfg, schedule.clone(), 0.01, &dev);
        assert!(!post_opt.polar_express);

        let mut opt = default_opt.with_polar_express(true);
        assert!(opt.polar_express);
        let grads = sample_grads(&model, &dev);
        let (next_model, norms) = opt.step(
            opt.prepare(1),
            model,
            grads,
            &mut loads,
            &[],
            &[],
            &[],
            Tensor::ones([1], &dev),
            &dev,
        );
        model = next_model;
        assert!(
            norms
                .iter()
                .all(|n| n.clone().into_scalar::<f32>().is_finite())
        );
        assert_eq!(opt.muon2d.len(), 1);
        assert_eq!(opt.muon3d.len(), 1);
        assert!(opt.polar_eyes.is_empty());
        for vals in [
            model.layers[0]
                .attn
                .q
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            model.layers[2]
                .experts
                .as_ref()
                .unwrap()
                .up
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
        ] {
            assert!(vals.iter().all(|v| v.is_finite()));
        }

        // Round-trip meta:polar_express through save_state_full / load_state_full.
        let path =
            std::env::temp_dir().join(format!("kora_polar_express_{}.kbin", std::process::id()));
        let scaler = DynamicGradScaler::new(32.0);
        opt.save_state_full(&path, &[17], Some(&scaler)).unwrap();

        let mut restored = Optim510M::new(&model, &cfg, schedule.clone(), &dev);
        assert!(!restored.polar_express);
        let mut amp = DynamicGradScaler::new(1.0);
        let cursor = restored
            .load_state_full(&path, &dev, Some(&mut amp))
            .unwrap();
        assert_eq!(cursor, [17]);
        assert!(restored.polar_express);
        assert_eq!(restored.completed, 1);
        assert_eq!(restored.muon2d.len(), 1);
        assert_eq!(restored.muon3d.len(), 1);
        assert_eq!(amp.scale, 32.0);

        // Missing meta:polar_express in older v3.0 checkpoints defaults to false.
        let mut legacy = KbinArchive::load(&path).unwrap().tensors;
        assert!(legacy.remove("meta:polar_express").is_some());
        let mut compat =
            Optim510M::new(&model, &cfg, schedule.clone(), &dev).with_polar_express(true);
        compat
            .load_state_from_archive(KbinArchive { tensors: legacy }, &dev, None)
            .unwrap();
        assert!(!compat.polar_express);

        // Invalid meta:polar_express value is rejected transactionally.
        let mut invalid = KbinArchive::load(&path).unwrap().tensors;
        invalid.get_mut("meta:polar_express").unwrap().payload = KbinPayload::I32(vec![2]);
        let mut untouched = Optim510M::new(&model, &cfg, schedule, &dev).with_polar_express(true);
        assert!(
            untouched
                .load_state_from_archive(KbinArchive { tensors: invalid }, &dev, None)
                .is_err()
        );
        assert!(untouched.polar_express);
        assert_eq!(untouched.completed, 0);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn polar_express4_prescale_is_invariant_and_f16_safe() {
        // Exact IEEE-754 binary16 round-to-nearest-even quantizer for CPU F16-resident validation.
        fn round_f16(v: f32) -> f32 {
            let bits = v.to_bits();
            let sign = bits & 0x8000_0000;
            let exp = ((bits >> 23) & 0xff) as i32;
            let frac = bits & 0x007f_ffff;
            if exp == 0xff {
                return v;
            }
            let e = exp - 127;
            if e > 15 {
                return f32::from_bits(sign | 0x7f80_0000);
            }
            if e < -24 {
                return f32::from_bits(sign);
            }
            let (h_exp, h_frac) = if e < -14 {
                let shift = (-14 - e) as u32;
                let mant = (1u32 << 23) | frac;
                let rshift = 13 + shift;
                let half = 1u32 << (rshift - 1);
                let rem = mant & ((1u32 << rshift) - 1);
                let mut q = mant >> rshift;
                if rem > half || (rem == half && (q & 1) == 1) {
                    q += 1;
                }
                if q >= 0x400 { (1u32, 0u32) } else { (0u32, q) }
            } else {
                let rem = frac & 0x1fff;
                let mut q = frac >> 13;
                if rem > 0x1000 || (rem == 0x1000 && (q & 1) == 1) {
                    q += 1;
                }
                if q >= 0x400 {
                    let ne = (e + 16) as u32;
                    if ne >= 31 {
                        return f32::from_bits(sign | 0x7f80_0000);
                    }
                    (ne, 0u32)
                } else {
                    ((e + 15) as u32, q)
                }
            };
            if h_exp == 0 {
                if h_frac == 0 {
                    return f32::from_bits(sign);
                }
                let lz = h_frac.leading_zeros() - 22;
                let f_exp = (127 - 14 - lz) << 23;
                let f_frac = ((h_frac << (lz + 1)) & 0x3ff) << 13;
                f32::from_bits(sign | f_exp | f_frac)
            } else {
                let f_exp = (h_exp + 112) << 23;
                let f_frac = h_frac << 13;
                f32::from_bits(sign | f_exp | f_frac)
            }
        }
        fn quant_f16(t: Tensor<3>) -> Tensor<3> {
            let dev = t.device();
            let shape = t.dims();
            let vals: Vec<f32> = t
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(round_f16)
                .collect();
            Tensor::from_data(TensorData::new(vals, shape), &dev)
        }
        fn sim_prescaled_pe4(g: Tensor<3>, emulate_f16: bool) -> Tensor<3> {
            let cfg = PolarExpressConfig::balanced_4step();
            let [_n, rows, cols] = g.dims();
            let tall = rows > cols;
            let short = rows.min(cols);
            let scale_init = (short as f32).sqrt().min(14.0);
            let norm = g
                .clone()
                .powf_scalar(2.0)
                .sum_dim(2)
                .sum_dim(1)
                .sqrt()
                .clamp_min(cfg.eps);
            let mut x = g * (norm.recip() * scale_init);
            if tall {
                x = x.swap_dims(1, 2);
            }
            let q = |t: Tensor<3>| if emulate_f16 { quant_f16(t) } else { t };
            x = q(x);
            for (i, &PolarExpressStep { a, b, c }) in cfg.steps.iter().enumerate() {
                let gram = q(x.clone().matmul(x.clone().swap_dims(1, 2)));
                let square = q(gram.clone().matmul(gram.clone()));
                if i == 0 {
                    let sq_norm = square
                        .clone()
                        .powf_scalar(2.0)
                        .sum_dim(2)
                        .sum_dim(1)
                        .sqrt()
                        .clamp_min(1e-12);
                    let mut scale = sq_norm.powf_scalar(-0.25) * cfg.safety_factor;
                    if emulate_f16 {
                        scale = scale.clamp_max(7.5);
                    }
                    let s2 = scale.clone().powf_scalar(2.0);
                    let s4 = s2.clone().powf_scalar(2.0);
                    let corr = q(q(gram * q(s2 * b)) + q(square * q(s4 * c)));
                    let mm = q(corr.matmul(x.clone()));
                    x = q(q(x * q(scale.clone() * a)) + q(mm * q(scale)));
                } else {
                    let qs = |v: f32| if emulate_f16 { round_f16(v) } else { v };
                    let corr = q(q(gram * qs(b)) + q(square * qs(c)));
                    let mm = q(corr.matmul(x.clone()));
                    x = q(q(x * qs(a)) + mm);
                }
            }
            if tall { x.swap_dims(1, 2) } else { x }
        }

        let dev = Device::flex();
        let make = |n: usize, seed: u64| {
            let mut s = seed;
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (((s >> 32) as u32 as f32) / (u32::MAX as f32)) - 0.5
                })
                .collect::<Vec<_>>()
        };

        // 1. Wide, tall, and 256x288-like shapes: exact FP32 invariance + tight F16 accuracy.
        for ([b, r, c], seed) in [
            ([2, 64, 96], 11_u64),
            ([2, 96, 64], 22_u64),
            ([1, 256, 288], 33_u64),
        ] {
            let g = Tensor::<3>::from_data(TensorData::new(make(b * r * c, seed), [b, r, c]), &dev);
            let ref_f32 = polar_express4_cached(g.clone(), AmpPrecision::F32);
            let pre_f32 = sim_prescaled_pe4(g.clone(), false);
            let pre_f16 = sim_prescaled_pe4(g, true);
            let diff_f32: f32 = (ref_f32.clone() - pre_f32).abs().max().into_scalar();
            assert!(
                diff_f32 < 2e-5,
                "prescaled FP32 invariance drift on [{b},{r},{c}]: {diff_f32:.3e}"
            );
            let rms_f16: f32 = (ref_f32 - pre_f16)
                .powf_scalar(2.0)
                .mean()
                .sqrt()
                .into_scalar();
            assert!(
                rms_f16.is_finite() && rms_f16 < 2e-3,
                "F16-resident RMS drift on [{b},{r},{c}]: {rms_f16:.3e}"
            );
        }

        // 2. Worst-case 1-active-row rank-1, all-zero, and near-zero tiles stay strictly finite.
        let mut one_row = vec![0.0f32; 256 * 288];
        for (i, v) in make(288, 44).into_iter().enumerate() {
            one_row[i] = v;
        }
        let near_zero: Vec<f32> = make(64 * 96, 55).into_iter().map(|v| v * 1e-10).collect();
        for (tag, dims, data) in [
            ("1row_256x288", [1, 256, 288], one_row),
            ("zeros_64x96", [1, 64, 96], vec![0.0f32; 64 * 96]),
            ("near_zero_64x96", [1, 64, 96], near_zero),
        ] {
            let g = Tensor::<3>::from_data(TensorData::new(data, dims), &dev);
            let out = sim_prescaled_pe4(g, true);
            let vals = out.into_data().try_to_vec::<f32>().unwrap();
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "non-finite output on {tag}"
            );
            if tag.starts_with("zeros") {
                assert!(vals.iter().all(|&v| v == 0.0));
            }
        }
    }

    #[test]
    fn fused_zclip_and_zero_transpose_step_matches_clip_path() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&cfg, &dev);
        let schedule = KoraSchedule::new(100, 64, true);

        let mut fused = Optim510M::new(&model, &cfg, schedule.clone(), &dev);
        let mut manual = Optim510M::new(&model, &cfg, schedule, &dev);
        // Prime bucket counters past warmup so ZClip-4 actively clips (scale < 1.0) on step 1.
        fused.zclip_bucket_steps = [25; 4];
        manual.zclip_bucket_steps = [25; 4];
        for i in 0..4 {
            let small = Tensor::<1>::from_data([0.1f32], &dev);
            fused.zclip.mu[i] = small.clone();
            manual.zclip.mu[i] = small;
            let tiny_m2 = Tensor::<1>::from_data([1e-4f32], &dev);
            fused.zclip.m2[i] = tiny_m2.clone();
            manual.zclip.m2[i] = tiny_m2;
        }

        let grads_a = sample_grads(&model, &dev);
        let mut grads_b = sample_grads(&model, &dev);
        let mut loads_a = KoraLoadStates::new(&cfg, &dev);
        let mut loads_b = loads_a.clone();
        let valid = Tensor::ones([1], &dev);

        // Path A: fused compute_scales + inline AdamW/Sinkhorn scaling inside step_with_norms.
        let (model_a, norms_a) = fused.step(
            fused.prepare(1),
            model.clone(),
            grads_a,
            &mut loads_a,
            &[],
            &[],
            &[],
            valid.clone(),
            &dev,
        );

        // Path B: explicit in-place zclip.clip followed by unclipped optimizer step.
        let norms_b = manual.zclip.clip(
            &model,
            &mut grads_b,
            &manual.meta,
            Some(&mut manual.zclip_bucket_steps),
            None,
            &dev,
        );
        manual.enable_zclip4 = false;
        let (model_b, _) = manual.step(
            manual.prepare(1),
            model,
            grads_b,
            &mut loads_b,
            &[],
            &[],
            &[],
            valid,
            &dev,
        );

        // Confirm ZClip actually fired on all 4 buckets and matched bit-for-bit.
        for i in 0..4 {
            assert!(
                fused.zclip.fires[i].clone().into_scalar::<f32>() > 0.0,
                "expected ZClip fire on bucket {i}"
            );
            assert_eq!(
                norms_a[i].clone().into_scalar::<f32>().to_bits(),
                norms_b[i].clone().into_scalar::<f32>().to_bits()
            );
            assert_eq!(
                fused.zclip.mu[i].clone().into_scalar::<f32>().to_bits(),
                manual.zclip.mu[i].clone().into_scalar::<f32>().to_bits()
            );
        }
        let snap_a = snapshot_pytorch_weights(&model_a, &loads_a);
        let snap_b = snapshot_pytorch_weights(&model_b, &loads_b);
        for (name, ta) in snap_a.tensors {
            let tb = snap_b.get(&name);
            assert!(
                ta.as_f32()
                    .iter()
                    .zip(tb.as_f32())
                    .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
                "fused vs explicit ZClip weight mismatch: {name}"
            );
        }
    }
}
