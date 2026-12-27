//! Exact Kora v3.0 training dynamics — 100% on-device with zero GPU->CPU host syncs:
//! - E2 AdaSemReg (9-knot Epps-Pulley SIGReg with softplus hinge & on-device reader-gate EMA)
//! - Loss-free on-device `commit_load` (with v3.0 `gentle_floor` for Semantic Bank)
//! - On-device ZClip-4 4-bucket spike-only adaptive gradient norm clipper (excluding Muon 2D trunk)

use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;

use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::optim::GradientsParams;
use burn::tensor::activation::softplus;
use burn::tensor::{Device, Distribution, Tensor, TensorData};

use crate::config::{ArchMode, KoraConfig};
use crate::memory::SemLoadState;
use crate::moe::MoeLoadState;

pub const E2_LAM_MAX: f32 = 0.006;
pub const E2_FLOOR: f32 = 0.020;
pub const E2_BETA_HINGE: f32 = 0.005;
pub const E2_START_FRAC: f32 = 0.05;
pub const E2_RAMP_END: f32 = 0.15;
pub const E2_TAIL_START: f32 = 0.85;
pub const E2_SLICES: usize = 16;
pub const E2_KNOTS: usize = 9;

/// Exact E2 AdaSemReg lambda schedule (5% delay -> 5–15% sin^2 ramp -> plateau -> 85–100% cosine tail).
pub fn e2_lambda(step: usize, total_steps: usize) -> f32 {
    if total_steps == 0 || step == 0 {
        return 0.0;
    }
    let progress = (step as f32 / total_steps as f32).clamp(0.0, 1.0);
    if progress < E2_START_FRAC {
        0.0
    } else if progress < E2_RAMP_END {
        let u = (progress - E2_START_FRAC) / (E2_RAMP_END - E2_START_FRAC);
        E2_LAM_MAX * (FRAC_PI_2 * u).sin().powi(2)
    } else if progress <= E2_TAIL_START {
        E2_LAM_MAX
    } else {
        let u = ((progress - E2_TAIL_START) / (1.0 - E2_TAIL_START)).clamp(0.0, 1.0);
        let tail = 0.5 * (1.0 + (std::f32::consts::PI * u).cos());
        E2_LAM_MAX * tail
    }
}

/// Stateless 9-knot Epps-Pulley SIGReg regularizer with pre-uploaded device knot buffers.
pub struct AdaSemReg {
    pub t_view: Tensor<4>, // [1, K, 1, 1]
    pub target: Tensor<3>, // [1, K, 1]
    pub wt: Tensor<3>,     // [1, K, 1]
    pub k_knots: usize,
}

impl AdaSemReg {
    pub fn new(knots: usize, t_max: f32, device: &Device) -> Self {
        let dt = t_max / (knots - 1) as f32;
        let k_pos = knots - 1;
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
        Self {
            t_view: Tensor::<4>::from_data(TensorData::new(t_knots, [1, k_pos, 1, 1]), device),
            target: Tensor::<3>::from_data(TensorData::new(target, [1, k_pos, 1]), device),
            wt: Tensor::<3>::from_data(TensorData::new(wt, [1, k_pos, 1]), device),
            k_knots: k_pos,
        }
    }

    /// Differentiable chunked Epps-Pulley SIGReg with softplus hinge and on-device group weights.
    pub fn forward(
        &self,
        x: Tensor<3>,
        valid_mask: Tensor<1>,
        group_weights: Tensor<1>,
        slices: usize,
        chunk: usize,
    ) -> Tensor<1> {
        let [g, n, d] = x.dims();
        let dev = x.device();
        let k = self.k_knots;

        let denom = valid_mask.clone().sum().clamp_min(1.0);
        let has_valid = valid_mask.clone().sum().greater_elem(0.0).float();

        let raw_a = Tensor::<3>::random([g, d, slices], Distribution::Normal(0.0, 1.0), &dev);
        let norm_a = (raw_a.clone().powf_scalar(2.0).sum_dim(1) + 1e-12).sqrt();
        let basis = raw_a / norm_a;

        if crate::kernels::is_cube_device(&dev) && k <= crate::kernels_e2::MAX_E2_KNOTS {
            let p = x.matmul(basis); // [G, N, M]
            let per_g = crate::kernels_e2::e2_epps_pulley_cube(
                p,
                valid_mask,
                self.t_view.clone().reshape([k]),
                self.target.clone().reshape([k]),
                self.wt.clone().reshape([k]),
            );
            return (e2_hinge(per_g) * group_weights).sum() * has_valid;
        }

        let mut ecf_r = Tensor::<3>::zeros([g, k, slices], &dev);
        let mut ecf_i = Tensor::<3>::zeros([g, k, slices], &dev);

        let ch = chunk.max(1).min(n);
        let mut s = 0usize;
        while s < n {
            let e = (s + ch).min(n);
            let xc = x.clone().slice([0..g, s..e, 0..d]);
            let p = xc.matmul(basis.clone()); // [G, C, M]
            let mc = valid_mask.clone().slice(s..e).reshape([1, 1, e - s, 1]);
            let th = p.unsqueeze_dim::<4>(1) * self.t_view.clone(); // [G, K, C, M]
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

        let dr = ecf_r - self.target.clone();
        let per_g = ((dr.powf_scalar(2.0) + ecf_i.powf_scalar(2.0)) * self.wt.clone())
            .sum_dim(1)
            .squeeze_dim::<2>(1)
            .mean_dim(1)
            .squeeze_dim::<1>(1); // [G]

        (e2_hinge(per_g) * group_weights).sum() * has_valid
    }
}

fn e2_hinge(per_group: Tensor<1>) -> Tensor<1> {
    let u = (per_group - E2_FLOOR) / E2_BETA_HINGE;
    softplus(u, 1.0) * E2_BETA_HINGE
}

#[cfg(test)]
#[test]
fn softplus_hinge_has_half_slope_at_zero() {
    let dev = Device::flex().autodiff();
    let per_group = Tensor::<1>::full([1], E2_FLOOR, &dev).require_grad();
    let grads = e2_hinge(per_group.clone()).backward();
    assert_eq!(per_group.grad(&grads).unwrap().into_scalar::<f32>(), 0.5);
}

#[cfg(test)]
#[test]
fn commit_load_sem_2d_penalizes_hot_cells_and_ignores_empty_batches() {
    let dev = Device::flex();
    let (h, n) = (2usize, 4usize);
    let mut b2d = Tensor::<3>::zeros([h, n, n], &dev);
    let mut ema2d = Tensor::<3>::zeros([h, n, n], &dev);

    // Empty batch must be an exact no-op.
    let zeros = Tensor::<3>::zeros([h, n, n], &dev);
    commit_load_sem_2d(&zeros, &mut b2d, &mut ema2d, 0.1);
    assert_eq!(b2d.clone().abs().max().into_scalar::<f32>(), 0.0);
    assert_eq!(ema2d.clone().abs().max().into_scalar::<f32>(), 0.0);

    // Single hot cell (0, 0) receives all visits in head 0; head 1 is uniform.
    let mut c_vals = vec![0.0f32; h * n * n];
    c_vals[0] = 64.0;
    for k in 0..(n * n) {
        c_vals[n * n + k] = 4.0;
    }
    let counts = Tensor::<3>::from_data(TensorData::new(c_vals, [h, n, n]), &dev);
    for _ in 0..40 {
        commit_load_sem_2d(&counts, &mut b2d, &mut ema2d, 0.25);
    }
    let bv = b2d.into_data().try_into_vec_as::<f32>().unwrap();
    // Head 0: hot cell (0, 0) strongly negative, cold cells positive, clamped to [-4, 4].
    assert!(bv[0] < -1.0, "hot cell bias should be negative: {}", bv[0]);
    assert!(bv[1] > 0.0, "cold cell bias should be positive: {}", bv[1]);
    for &v in &bv {
        assert!((-4.0..=4.0).contains(&v), "bias out of [-4, 4]: {v}");
    }
    // Head 1 (uniform) stays 0.0.
    for &v in &bv[n * n..] {
        assert!(v.abs() < 1e-6, "uniform head bias should stay 0: {v}");
    }
}

/// On-device loss-free `commit_load` for 1D `[E]` MoE routing counts (zero host syncs).
fn commit_load_1d(counts: &Tensor<1>, bias: &mut Tensor<1>, ema: &mut Tensor<1>, rate: f32) {
    let n = bias.dims()[0] as f32;
    let total = counts.clone().sum(); // [1]
    let has_tok = total.clone().greater_elem(0.0).float(); // [1]
    let rel = (counts.clone() * n / total.clamp_min(1.0) - 1.0).clamp(-1.0, 4.0);
    let new_ema = (ema.clone() + (rel - ema.clone()) * (has_tok.clone() * 0.15)).detach();
    *ema = new_ema;
    if rate <= 0.0 {
        return;
    }
    let updated = bias.clone() - (ema.clone() * 2.0).tanh() * rate;
    let centered = (updated.clone() - updated.mean()).clamp(-6.0, 6.0);
    *bias = (centered * has_tok.clone() + bias.clone() * (has_tok.neg() + 1.0)).detach();
}

/// On-device loss-free `commit_load` for 2D `[H, N]` Semantic Bank counts (zero host syncs).
fn commit_load_2d(
    counts: &Tensor<2>,
    bias: &mut Tensor<2>,
    ema: &mut Tensor<2>,
    rate: f32,
    gentle_floor: bool,
) {
    let n = bias.dims()[1] as f32;
    let total = counts.clone().sum_dim(1); // [H, 1]
    let has_tok = total.clone().greater_elem(0.0).float(); // [H, 1]
    let rel = (counts.clone() * n / total.clamp_min(1.0) - 1.0).clamp(-1.0, 4.0);
    let new_ema = (ema.clone() + (rel - ema.clone()) * (has_tok.clone() * 0.15)).detach();
    *ema = new_ema;
    if rate <= 0.0 {
        return;
    }

    let updated = if gentle_floor {
        let b_mean = bias.clone().mean_dim(1);
        let b_std = (bias.clone() - b_mean)
            .powf_scalar(2.0)
            .mean_dim(1)
            .clamp_min(0.0)
            .sqrt(); // [H, 1]
        let is_low = b_std.lower_elem(0.8).float();
        let eff_rate = is_low.clone() * (rate * (0.012 / 0.025)) + (is_low.neg() + 1.0) * rate;
        bias.clone() - (ema.clone() * 2.0).tanh() * eff_rate
    } else {
        bias.clone() - (ema.clone() * 2.0).tanh() * rate
    };

    let centered = (updated.clone() - updated.mean_dim(1)).clamp(-6.0, 6.0);
    *bias = (centered * has_tok.clone() + bias.clone() * (has_tok.neg() + 1.0)).detach();
}

/// On-device loss-free `commit_load` for 3D `[H, N, N]` Semantic Bank joint-address counts
/// (Paper 02 2D Anti-Collapse, zero host syncs).
pub fn commit_load_sem_2d(
    counts: &Tensor<3>,
    bias: &mut Tensor<3>,
    ema: &mut Tensor<3>,
    rate: f32,
) {
    let [h, n, n_col] = bias.dims();
    debug_assert_eq!(n, n_col);
    let cells = (n * n) as f32;
    let c_flat = counts.clone().reshape([h, n * n]);
    let b_flat = bias.clone().reshape([h, n * n]);
    let e_flat = ema.clone().reshape([h, n * n]);

    let total = c_flat.clone().sum_dim(1); // [H, 1]
    let has_tok = total.clone().greater_elem(0.0).float(); // [H, 1]
    let rel = (c_flat * cells / total.clamp_min(1.0) - 1.0).clamp(-1.0, 4.0);
    let new_ema = (e_flat.clone() + (rel - e_flat) * (has_tok.clone() * 0.15)).detach();
    *ema = new_ema.clone().reshape([h, n, n]);
    if rate <= 0.0 {
        return;
    }

    let updated = b_flat.clone() - (new_ema * 2.0).tanh() * rate;
    let centered = (updated.clone() - updated.mean_dim(1)).clamp(-4.0, 4.0);
    let next_bias = (centered * has_tok.clone() + b_flat * (has_tok.neg() + 1.0)).detach();
    *bias = next_bias.reshape([h, n, n]);
}

fn commit_sem_2d_slice(sem: &mut [SemLoadState], counts_2d: &[Tensor<3>], rate: f32) {
    if sem.is_empty() || counts_2d.is_empty() {
        return;
    }
    let inv_n = 1.0 / (counts_2d.len() as f32);
    let mut pooled = counts_2d[0].clone() * inv_n;
    for c in &counts_2d[1..] {
        pooled = pooled + c.clone() * inv_n;
    }
    for (state, c2d) in sem.iter_mut().zip(counts_2d.iter()) {
        if let (Some(b2d), Some(ema2d)) = (&mut state.b2d, &mut state.ema2d) {
            let mix = c2d.clone() * 0.75 + pooled.clone() * 0.25;
            commit_load_sem_2d(&mix, b2d, ema2d, rate);
        }
    }
}

/// On-device non-parameter state for MoE balancing, SemBank balancing, and E2 reader EMAs.
#[derive(Clone, Debug)]
pub struct KoraLoadStates {
    pub moe: Vec<MoeLoadState>,
    pub sem: Vec<SemLoadState>,
    pub reader_gate_ema: Option<Tensor<1>>, // [n_readers] on-device
    pub sem_heads: usize,
    pub gentle_sem_floor: bool,
}

impl KoraLoadStates {
    pub fn new(cfg: &KoraConfig, device: &Device) -> Self {
        let n_routed = cfg.routed_sites().len();
        let n_readers = if cfg.arch == ArchMode::Full {
            cfg.readers.len()
        } else {
            0
        };
        let reader_gate_ema = (n_readers > 0).then(|| {
            Tensor::<1>::from_data(
                TensorData::new(vec![0.015f32; n_readers], [n_readers]),
                device,
            )
        });
        Self {
            moe: (0..n_routed)
                .map(|_| MoeLoadState::new(cfg.experts, device))
                .collect(),
            sem: (0..n_readers)
                .map(|_| SemLoadState::new(cfg.sem_heads, cfg.sem_side, device))
                .collect(),
            reader_gate_ema,
            sem_heads: cfg.sem_heads,
            gentle_sem_floor: cfg.gentle_sem_floor,
        }
    }

    /// Enable opt-in Paper 02 2D joint-address anti-collapse balancing on every semantic reader.
    pub fn enable_sem_2d_balance(&mut self, device: &Device) {
        for state in &mut self.sem {
            state.enable_2d_balance(device);
        }
    }

    /// Stop-grad active-gate reader weights on-device `[2 * sem_heads * n_readers]`, summing to 1.0.
    pub fn e2_group_weights(&self) -> Tensor<1> {
        let ema = self
            .reader_gate_ema
            .as_ref()
            .expect("reader_gate_ema missing");
        let n_r = ema.dims()[0];
        let clamped = (ema.clone().detach() / 0.015).clamp(0.20, 1.50);
        let norm = clamped.clone() / clamped.sum().clamp_min(1e-8);
        let per_reader = 2 * self.sem_heads;
        (norm / (per_reader as f32))
            .unsqueeze_dim::<2>(1)
            .repeat_dim(1, per_reader)
            .reshape([n_r * per_reader])
    }

    /// On-device EMA update of per-reader active gates (zero host syncs).
    pub fn update_reader_gate_ema(
        &mut self,
        gate_valid_sums: &[Tensor<1>],
        valid_total: Tensor<1>,
    ) {
        let Some(ref mut ema) = self.reader_gate_ema else {
            return;
        };
        if gate_valid_sums.is_empty() {
            return;
        }
        let has_tok = valid_total.clone().greater_elem(0.0).float(); // [1]
        let means = Tensor::cat(gate_valid_sums.to_vec(), 0) / valid_total.clamp_min(1.0);
        let next = ema.clone() * 0.95 + means * 0.05;
        *ema = (next * has_tok.clone() + ema.clone() * (has_tok.neg() + 1.0)).detach();
    }

    /// On-device global-step loss-free load balancing commit (zero host syncs).
    pub fn commit_usage(
        &mut self,
        moe_counts: &[Tensor<1>],
        sem_counts: &[(Tensor<2>, Tensor<2>)],
        rate: f32,
    ) {
        for (state, counts) in self.moe.iter_mut().zip(moe_counts.iter()) {
            commit_load_1d(counts, &mut state.bias, &mut state.ema, rate);
        }
        if self.sem.is_empty() || sem_counts.is_empty() {
            return;
        }
        let inv_n = 1.0 / (sem_counts.len() as f32);
        let mut pooled_i = sem_counts[0].0.clone() * inv_n;
        let mut pooled_j = sem_counts[0].1.clone() * inv_n;
        for (ci, cj) in &sem_counts[1..] {
            pooled_i = pooled_i + ci.clone() * inv_n;
            pooled_j = pooled_j + cj.clone() * inv_n;
        }
        for (state, (ci, cj)) in self.sem.iter_mut().zip(sem_counts.iter()) {
            let mix_i = ci.clone() * 0.75 + pooled_i.clone() * 0.25;
            let mix_j = cj.clone() * 0.75 + pooled_j.clone() * 0.25;
            commit_load_2d(
                &mix_i,
                &mut state.b1,
                &mut state.ema1,
                rate,
                self.gentle_sem_floor,
            );
            commit_load_2d(
                &mix_j,
                &mut state.b2,
                &mut state.ema2,
                rate,
                self.gentle_sem_floor,
            );
        }

        // Paper 02 opt-in 2D joint-address load balancing commit (zero-op when disabled).
        let pending_2d: Vec<Option<Tensor<3>>> = self
            .sem
            .iter_mut()
            .map(SemLoadState::take_pending_2d_counts)
            .collect();
        if !pending_2d.is_empty() && pending_2d.iter().all(Option::is_some) {
            let all_2d: Vec<Tensor<3>> = pending_2d.into_iter().map(Option::unwrap).collect();
            commit_sem_2d_slice(&mut self.sem, &all_2d, rate);
        } else {
            for (state, c2d_opt) in self.sem.iter_mut().zip(pending_2d) {
                if let (Some(c2d), Some(b2d), Some(ema2d)) =
                    (c2d_opt, &mut state.b2d, &mut state.ema2d)
                {
                    commit_load_sem_2d(&c2d, b2d, ema2d, rate);
                }
            }
        }
    }

    /// Explicit on-device commit of per-reader `[H, N, N]` 2D joint-address counts.
    pub fn commit_usage_2d(&mut self, sem_counts_2d: &[Tensor<3>], rate: f32) {
        for state in &mut self.sem {
            let _ = state.take_pending_2d_counts();
        }
        commit_sem_2d_slice(&mut self.sem, sem_counts_2d, rate);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GradBucket {
    Vocab = 0,
    TrunkAdam = 1,
    Pointer = 2,
    Memory = 3,
}

/// 100% on-device ZClip-4 spike-only adaptive gradient norm clipper across 4 non-Muon buckets.
/// Zero `.into_scalar()` / GPU->CPU host syncs!
pub struct ZClip4 {
    ema_mean: [Tensor<1>; 4],
    ema_var: [Tensor<1>; 4],
    steps: usize,
    z_thresh: f32,
    hard_max: f32,
    param_bucket: HashMap<ParamId, GradBucket>,
}

impl ZClip4 {
    pub fn new(param_bucket: HashMap<ParamId, GradBucket>, device: &Device) -> Self {
        let z = || Tensor::<1>::zeros([1], device);
        Self {
            ema_mean: [z(), z(), z(), z()],
            ema_var: [z(), z(), z(), z()],
            steps: 0,
            z_thresh: 2.5,
            hard_max: 5.0,
            param_bucket,
        }
    }

    /// Clip gradients per bucket purely on-device; Muon parameters are absent and untouched.
    pub fn clip<M: Module>(&mut self, module: &M, grads: &mut GradientsParams, device: &Device) {
        struct NormCollector<'a> {
            grads: &'a GradientsParams,
            map: &'a HashMap<ParamId, GradBucket>,
            sq: [Tensor<1>; 4],
        }
        impl<'a> ModuleVisitor for NormCollector<'a> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if let Some(&b) = self.map.get(&param.id)
                    && let Some(g) = self.grads.get::<D>(param.id)
                {
                    let s = g.powf_scalar(2.0).sum();
                    let idx = b as usize;
                    self.sq[idx] = self.sq[idx].clone() + s;
                }
            }
        }
        let z = || Tensor::<1>::zeros([1], device);
        let mut nc = NormCollector {
            grads,
            map: &self.param_bucket,
            sq: [z(), z(), z(), z()],
        };
        module.visit(&mut nc);

        let hard = Tensor::<1>::from_data(TensorData::new(vec![self.hard_max], [1]), device);
        let mut scales = [z(), z(), z(), z()];

        for (i, bucket_scale) in scales.iter_mut().enumerate() {
            let norm = nc.sq[i].clone().clamp_min(0.0).sqrt();
            let ceiling = if self.steps >= 10 {
                let std = self.ema_var[i].clone().clamp_min(1e-12).sqrt();
                (self.ema_mean[i].clone() + std * self.z_thresh).min_pair(hard.clone())
            } else {
                hard.clone()
            };
            let scale = (ceiling / norm.clone().clamp_min(1e-12)).clamp(0.01, 1.0);
            let effective = norm * scale.clone();
            if self.steps == 0 {
                self.ema_mean[i] = effective.detach();
                self.ema_var[i] = Tensor::<1>::zeros([1], device);
            } else {
                let alpha = 0.03f32;
                let diff = effective - self.ema_mean[i].clone();
                self.ema_mean[i] = (self.ema_mean[i].clone() + diff.clone() * alpha).detach();
                self.ema_var[i] = ((self.ema_var[i].clone() + diff.powf_scalar(2.0) * alpha)
                    * (1.0 - alpha))
                    .detach();
            }
            *bucket_scale = scale.detach();
        }
        self.steps += 1;

        struct Scaler<'a> {
            grads: &'a mut GradientsParams,
            map: &'a HashMap<ParamId, GradBucket>,
            scales: [Tensor<1>; 4],
        }
        impl<'a> ModuleVisitor for Scaler<'a> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if let Some(&b) = self.map.get(&param.id)
                    && let Some(g) = self.grads.remove::<D>(param.id)
                {
                    let sc = self.scales[b as usize].clone().reshape([1; D]);
                    self.grads.register(param.id, g * sc);
                }
            }
        }
        let mut sc = Scaler {
            grads,
            map: &self.param_bucket,
            scales,
        };
        module.visit(&mut sc);
    }
}
