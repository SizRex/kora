//! Ouro conditional exits for the shared loop core (Papers 14 and 18).
//! Dense training scores every depth. Packed inference takes the first CDF
//! crossing and carries the deepest executed writes through skipped visits.

use burn::module::Module;
use burn::nn::{RmsNorm, RmsNormConfig};
use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, FloatDType, Tensor};

use crate::config::{AmpPrecision, EPS};
use crate::layers::{AmpLinear, rms_norm_3d};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopExitMode {
    Fixed,
    Packed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopWritePolicy {
    Carry,
}

#[derive(Clone, Debug)]
pub struct AdaptiveLoopConfig {
    pub mode: LoopExitMode,
    pub write_policy: LoopWritePolicy,
    /// Resolved loop_passes from KoraConfig, including the first visit.
    pub max_passes: usize,
    pub prior_beta: f32,
    pub prior_tau: f32,
    pub exit_threshold: f32,
    pub gain_margin: f32,
}

impl Default for AdaptiveLoopConfig {
    fn default() -> Self {
        Self {
            mode: LoopExitMode::Fixed,
            write_policy: LoopWritePolicy::Carry,
            max_passes: 1,
            prior_beta: 0.05,
            prior_tau: 1.0,
            exit_threshold: 0.5,
            gain_margin: 0.005,
        }
    }
}

impl AdaptiveLoopConfig {
    /// The v5.0 packed policy accepts Loop2/3. The dense reference also
    /// supports Loop4 for the gradient checks in Paper 14.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_passes == 0 {
            return Err("max_passes must be positive".into());
        }
        if self.mode == LoopExitMode::Packed && !matches!(self.max_passes, 2 | 3) {
            return Err("Packed requires max_passes of 2 or 3".into());
        }
        if !self.prior_beta.is_finite() || self.prior_beta < 0.0 {
            return Err("prior_beta must be finite and nonnegative".into());
        }
        if !(self.prior_tau > 0.0 && self.prior_tau <= 1.0) {
            return Err("prior_tau must be in (0, 1]".into());
        }
        if !(self.exit_threshold > 0.0 && self.exit_threshold <= 1.0) {
            return Err("exit_threshold must be in (0, 1]".into());
        }
        if !self.gain_margin.is_finite() || self.gain_margin < 0.0 {
            return Err("gain_margin must be finite and nonnegative".into());
        }
        Ok(())
    }
}

/// One shared FP32 head for all nonterminal core boundaries.
#[derive(Module, Debug)]
pub struct OuroHaltHead {
    pub norm: RmsNorm,
    pub gate: AmpLinear,
}

impl OuroHaltHead {
    pub fn new(d: usize, device: &Device) -> Self {
        assert!(d > 0, "OuroHaltHead requires a positive width");
        Self {
            norm: RmsNormConfig::new(d).with_epsilon(EPS).init(device),
            gate: AmpLinear::zeros(d, 1, true, device),
        }
    }

    pub fn param_count(&self) -> usize {
        2 * self.norm.gamma.dims()[0] + 1
    }

    /// Conditional halt probabilities [B, T]. Keep both streams for the tail.
    pub fn halt_prob(&self, s0: &Tensor<3>, s1: &Tensor<3>) -> Tensor<2> {
        assert_eq!(s0.dims(), s1.dims(), "mismatched residual streams");
        let x = s0.clone().cast(FloatDType::F32) * 0.6 + s1.clone().cast(FloatDType::F32) * 0.4;
        let x = rms_norm_3d(&self.norm, x);
        // FP32 sigmoid can round to either endpoint for finite logits.
        sigmoid(self.gate.forward_3d(x, AmpPrecision::F32))
            .squeeze_dim::<2>(2)
            .clamp(f32::MIN_POSITIVE, 1.0_f32.next_down())
    }
}

/// Pass-major [B, T] exit masses and conditional hazards, including the
/// terminal pass. Only the scalar summaries exclude invalid targets.
pub struct ExitDistribution {
    pub probs: Vec<Tensor<2>>,
    pub halts: Vec<Tensor<2>>,
    pub expected_depth: Tensor<1>,
    pub mean_entropy: Tensor<1>,
    pub kl_to_prior: Tensor<1>,
}

/// Build the differentiable exit distribution from P - 1 conditional hazards.
/// The prior has weights 1, tau, ..., tau^(P - 1). Entropy and KL are in nats.
pub fn compute_exit_distribution(
    nonterminal_halts: &[Tensor<2>],
    valid_mask: &Tensor<2>,
    prior_tau: f32,
) -> ExitDistribution {
    assert!(prior_tau > 0.0 && prior_tau <= 1.0, "invalid prior_tau");
    let valid = valid_mask.clone().cast(FloatDType::F32);
    let ignored = valid.clone().equal_elem(0.0);
    let passes = nonterminal_halts.len() + 1;
    let mut probs = Vec::with_capacity(passes);
    let mut halts = Vec::with_capacity(passes);
    let mut survival = valid.ones_like();
    let mut extra_visits = valid.zeros_like();
    let mut prior_tail = 0.0_f32;
    for h in nonterminal_halts {
        assert_eq!(h.dims(), valid.dims(), "halt and mask shapes differ");
        let h = h.clone().cast(FloatDType::F32);
        // Preserve the distribution even on ignored rows with finite hazards.
        // Padding can contain nonfinite placeholders, which must never enter a product.
        let padding = ignored.clone().bool_and(h.clone().is_finite().bool_not());
        let h = h.mask_fill(padding, 0.0);
        probs.push(survival.clone() * h.clone());
        survival = survival * (h.clone().neg() + 1.0);
        extra_visits = extra_visits + survival.clone();
        halts.push(h);
        prior_tail = prior_tau * (1.0 + prior_tail);
    }
    // Assign the entire remaining mass without dividing by small survival.
    probs.push(survival);
    halts.push(valid.ones_like());

    let mut entropy = valid.zeros_like();
    for q in &probs {
        // Clamp only the logarithm so zero mass contributes exactly zero.
        entropy = entropy - q.clone() * q.clone().clamp_min(f32::MIN_POSITIVE).log();
    }
    let count = valid.clone().sum();
    let denom = count.clone().clamp_min(1.0);
    let mean_extra = (extra_visits * valid.clone()).sum() / denom.clone();
    let mean_entropy = (entropy * valid).sum() / denom.clone();
    let first_visit = count / denom;
    // E[r] = sum_r S_r. KL = log Z - H - E[r - 1] log(tau).
    // Weight the constant terms too so an all-ignored batch gives exact zeros.
    let expected_depth = first_visit.clone() + mean_extra.clone();
    let kl_to_prior =
        (first_visit * prior_tail.ln_1p() - mean_entropy.clone() - mean_extra * prior_tau.ln())
            .clamp_min(0.0);
    ExitDistribution {
        probs,
        halts,
        expected_depth,
        mean_entropy,
        kl_to_prior,
    }
}

/// Expected per-row task loss plus one depth KL. Use the same binary mask
/// as for the distribution. The caller adds any shared E2 penalty once.
pub fn expected_loop_loss(
    pass_row_losses: &[Tensor<2>],
    dist: &ExitDistribution,
    valid_mask: &Tensor<2>,
    prior_beta: f32,
) -> Tensor<1> {
    assert!(
        prior_beta.is_finite() && prior_beta >= 0.0,
        "invalid prior_beta"
    );
    assert_eq!(pass_row_losses.len(), dist.probs.len(), "one loss per pass");
    let valid = valid_mask.clone().cast(FloatDType::F32);
    let ignored = valid.clone().equal_elem(0.0);
    let mut rows = valid.zeros_like();
    for (loss, q) in pass_row_losses.iter().zip(&dist.probs) {
        assert_eq!(loss.dims(), valid.dims(), "loss and mask shapes differ");
        assert_eq!(q.dims(), valid.dims(), "probability and mask shapes differ");
        // Select before multiplication to keep even NaN padding out of dq.
        let loss = loss
            .clone()
            .cast(FloatDType::F32)
            .mask_fill(ignored.clone(), 0.0);
        rows = rows + q.clone() * loss;
    }
    rows.sum() / valid.sum().clamp_min(1.0) + dist.kl_to_prior.clone() * prior_beta
}

#[derive(Clone, Debug, Default)]
pub struct AdaptiveLoopStats {
    pub total_tokens: usize,
    /// Entry i counts tokens exiting after i + 1 core visits.
    pub histogram: Vec<usize>,
    pub mean_depth: f64,
    /// Mean entropy of the complete soft distributions, in nats.
    pub mean_entropy: f64,
    /// Selected core visits divided by the full-depth visit budget.
    pub executed_core_ratio: f64,
}

/// Advance one token's (survival, CDF) from an initial state of (1, 0).
/// A terminal visit always stops, even under the force-full override.
pub fn decide_hard_exit_step(
    halt_prob: f32,
    survival_before: f32,
    cum_mass_before: f32,
    threshold: f32,
    is_terminal_pass: bool,
) -> (bool, f32, f32) {
    assert!(
        threshold.is_finite() && threshold > 0.0,
        "invalid threshold"
    );
    if is_terminal_pass {
        return (true, 0.0, 1.0);
    }
    assert!((0.0..=1.0).contains(&halt_prob), "invalid halt probability");
    let next_survival = survival_before * (1.0 - halt_prob);
    let next_cum_mass = (cum_mass_before + survival_before * halt_prob).min(1.0);
    let should_exit = threshold < 1.0 && next_cum_mass >= threshold;
    (should_exit, next_survival, next_cum_mass)
}

/// Select one-based depths from pass-major hazards [P - 1][tokens].
/// After the first crossing, later hazards contribute only to soft entropy.
pub fn select_hard_exit_depths(
    nonterminal_halts: &[Vec<f32>],
    max_passes: usize,
    threshold: f32,
) -> (Vec<usize>, AdaptiveLoopStats) {
    assert_eq!(
        nonterminal_halts.len() + 1,
        max_passes,
        "expected P - 1 passes"
    );
    assert!(
        threshold.is_finite() && threshold > 0.0,
        "invalid threshold"
    );
    let total_tokens = nonterminal_halts.first().map_or(0, Vec::len);
    assert!(
        nonterminal_halts.iter().all(|h| h.len() == total_tokens),
        "inconsistent token counts"
    );
    let mut stats = AdaptiveLoopStats {
        total_tokens,
        histogram: vec![0; max_passes],
        ..Default::default()
    };
    let mut depths = Vec::with_capacity(total_tokens);
    let mut visits = 0;
    let mut entropy = 0.0;
    for token in 0..total_tokens {
        let mut depth = max_passes;
        let (mut survival, mut cdf) = (1.0, 0.0);
        for (i, pass) in nonterminal_halts.iter().enumerate() {
            let h = pass[token];
            let (stop, next_survival, next_cdf) =
                decide_hard_exit_step(h, survival, cdf, threshold, false);
            if stop && depth == max_passes {
                depth = i + 1;
            }
            entropy += entropy_term(survival * h);
            (survival, cdf) = (next_survival, next_cdf);
        }
        entropy += entropy_term(survival);
        depths.push(depth);
        stats.histogram[depth - 1] += 1;
        visits += depth;
    }
    if total_tokens > 0 {
        stats.mean_depth = visits as f64 / total_tokens as f64;
        stats.mean_entropy = entropy / total_tokens as f64;
        stats.executed_core_ratio = visits as f64 / (total_tokens * max_passes) as f64;
    }
    (depths, stats)
}

fn entropy_term(mass: f32) -> f64 {
    let q = f64::from(mass);
    if q > 0.0 { -q * q.ln() } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ArchMode, KoraConfig};
    use burn::module::Param;

    fn values<const D: usize>(x: &Tensor<D>) -> Vec<f32> {
        x.clone().into_data().try_into_vec().unwrap()
    }

    fn scalar(x: &Tensor<1>) -> f32 {
        x.clone().into_scalar()
    }

    fn check_partition(dist: &ExitDistribution) {
        assert_eq!(dist.halts.len(), dist.probs.len());
        let mut sums = values(dist.halts.last().unwrap());
        assert!(sums.iter().all(|&h| h == 1.0));
        sums.fill(0.0);
        for q in &dist.probs {
            for (sum, p) in sums.iter_mut().zip(values(q)) {
                assert!((0.0..=1.0).contains(&p));
                *sum += p;
            }
        }
        assert!(sums.iter().all(|s| (s - 1.0).abs() <= 1e-6), "{sums:?}");
    }

    #[test]
    fn fixed_defaults_and_packed_validation() {
        let base = AdaptiveLoopConfig::default();
        assert_eq!(base.mode, LoopExitMode::Fixed);
        assert_eq!(base.write_policy, LoopWritePolicy::Carry);
        assert_eq!(
            base.max_passes,
            KoraConfig::mini(ArchMode::Full).loop_passes
        );
        assert_eq!((base.prior_beta, base.prior_tau), (0.05, 1.0));
        assert_eq!((base.exit_threshold, base.gain_margin), (0.5, 0.005));
        base.validate().unwrap();
        let mut cfg = AdaptiveLoopConfig {
            max_passes: 0,
            ..base
        };
        assert!(cfg.validate().is_err());
        cfg.mode = LoopExitMode::Packed;
        for p in 1..=4 {
            cfg.max_passes = p;
            assert_eq!(cfg.validate().is_ok(), matches!(p, 2 | 3));
        }
        cfg.max_passes = 2;
        for bad in [f32::NAN, f32::INFINITY, -0.01, 0.0, 1.001] {
            cfg.prior_tau = bad;
            assert!(cfg.validate().is_err());
            cfg.prior_tau = 0.5;
            cfg.exit_threshold = bad;
            assert!(cfg.validate().is_err());
            cfg.exit_threshold = 1.0;
        }
        for bad in [f32::NAN, f32::INFINITY, -0.01] {
            cfg.prior_beta = bad;
            assert!(cfg.validate().is_err());
            cfg.prior_beta = 0.0;
            cfg.gain_margin = bad;
            assert!(cfg.validate().is_err());
            cfg.gain_margin = 0.0;
        }
        cfg.validate().unwrap();
    }

    #[test]
    fn shared_head_census_and_zero_init_symmetry() {
        let dev = Device::flex();
        for (cfg, params) in [
            (KoraConfig::arena_25m_v4(ArchMode::Full, 16), 513),
            (KoraConfig::flagship_510m_v4(ArchMode::Full, 16), 1_537),
        ] {
            let head = OuroHaltHead::new(cfg.d, &dev);
            assert_eq!(head.param_count(), params);
            assert_eq!(head.num_params(), params);
            assert_eq!(values(&head.norm.gamma.val()), vec![1.0; cfg.d]);
            assert_eq!(values(&head.gate.weight.val()), vec![0.0; cfg.d]);
            assert_eq!(values(&head.gate.bias.as_ref().unwrap().val()), [0.0]);
            let s0 = Tensor::ones([2, 3, cfg.d], &dev);
            let s1 = Tensor::zeros([2, 3, cfg.d], &dev);
            let h = head.halt_prob(&s0, &s1);
            assert_eq!(h.dims(), [2, 3]);
            assert_eq!(values(&h), [0.5; 6]);
            let valid = h.ones_like();
            let two = compute_exit_distribution(std::slice::from_ref(&h), &valid, 1.0);
            check_partition(&two);
            assert_eq!(values(&two.probs[0]), [0.5; 6]);
            assert_eq!(values(&two.probs[1]), [0.5; 6]);
            assert!((scalar(&two.mean_entropy) - std::f32::consts::LN_2).abs() < 1e-6);
            assert!(scalar(&two.kl_to_prior).abs() < 1e-6);
            let three = compute_exit_distribution(&[h.clone(), h], &valid, 1.0);
            check_partition(&three);
            assert_eq!(values(&three.probs[0]), [0.5; 6]);
            assert_eq!(values(&three.probs[1]), [0.25; 6]);
            assert_eq!(values(&three.probs[2]), [0.25; 6]);
            assert_eq!(scalar(&three.expected_depth), 1.75);
        }
    }

    #[test]
    fn nonzero_gate_reads_the_normalized_causal_blend() {
        let dev = Device::flex();
        let mut head = OuroHaltHead::new(2, &dev);
        head.gate.weight = Param::from_tensor(Tensor::from_data([[1.0_f32], [-0.5]], &dev));
        head.gate.bias = Some(Param::from_tensor(Tensor::from_data([0.25_f32], &dev)));
        let s0 = Tensor::from_data([[[0.01_f32, 0.0]]], &dev);
        let s1 = Tensor::from_data([[[0.0_f32, 0.01]]], &dev);
        let z = (0.006 - 0.5 * 0.004) / ((0.006 * 0.006 + 0.004 * 0.004) / 2.0 + EPS).sqrt() + 0.25;
        let expected = 1.0 / (1.0 + (-z).exp());
        assert!((f64::from(values(&head.halt_prob(&s0, &s1))[0]) - expected).abs() < 1e-6);
    }

    #[test]
    fn finite_extreme_logits_stay_inside_the_open_probability_interval() {
        let dev = Device::flex();
        let mut head = OuroHaltHead::new(1, &dev);
        head.gate.weight = Param::from_tensor(Tensor::from_data([[120.0_f32]], &dev));
        let x = Tensor::from_data([[[-1.0_f32], [1.0]]], &dev);
        let h = values(&head.halt_prob(&x, &x));
        assert!(h[0] > 0.0 && h[0] < 1e-6);
        assert!(h[1] > 1.0 - 1e-6 && h[1] < 1.0);
    }

    #[test]
    fn one_pass_needs_no_head_and_preserves_the_masked_loss() {
        let dev = Device::flex();
        let valid = Tensor::from_data([[1.0_f32, 0.0, 1.0]], &dev);
        let dist = compute_exit_distribution(&[], &valid, 0.5);
        check_partition(&dist);
        assert_eq!(scalar(&dist.expected_depth), 1.0);
        assert_eq!(scalar(&dist.mean_entropy), 0.0);
        assert_eq!(scalar(&dist.kl_to_prior), 0.0);
        let loss = Tensor::from_data([[1.0_f32, 100.0, 4.0]], &dev);
        assert_eq!(
            scalar(&expected_loop_loss(&[loss], &dist, &valid, 0.05)),
            2.5
        );
    }

    #[test]
    fn masked_distribution_matches_the_three_pass_example() {
        let dev = Device::flex();
        let valid = Tensor::from_data([[1.0_f32, 0.0]], &dev);
        let halts = [
            Tensor::from_data([[0.6_f32, 0.2]], &dev),
            Tensor::from_data([[0.25_f32, 0.5]], &dev),
        ];
        let dist = compute_exit_distribution(&halts, &valid, 0.5);
        check_partition(&dist);
        let mut entropy = 0.0;
        let mut kl = 0.0;
        for (i, q) in [0.6_f64, 0.1, 0.3].into_iter().enumerate() {
            assert!((f64::from(values(&dist.probs[i])[0]) - q).abs() < 1e-6);
            entropy -= q * q.ln();
            kl += q * (q / ([4.0, 2.0, 1.0][i] / 7.0)).ln();
        }
        assert_eq!(values(&dist.probs[2])[1], 0.4);
        assert!((scalar(&dist.expected_depth) - 1.7).abs() < 1e-6);
        assert!((f64::from(scalar(&dist.mean_entropy)) - entropy).abs() < 1e-6);
        assert!((f64::from(scalar(&dist.kl_to_prior)) - kl).abs() < 1e-6);
    }

    #[test]
    fn saturated_hazards_and_tiny_prior_have_finite_gradients() {
        let dev = Device::flex().autodiff();
        let h = Tensor::from_data([[0.0_f32, 1.0, 1e-35, 0.99999994]], &dev).require_grad();
        let valid = h.ones_like();
        let dist = compute_exit_distribution(&[h.clone(), h.clone(), h.clone()], &valid, 1e-30);
        check_partition(&dist);
        assert_eq!(values(&dist.probs[3])[..2], [1.0, 0.0]);
        assert!(scalar(&dist.mean_entropy).is_finite());
        assert!(scalar(&dist.kl_to_prior).is_finite());
        let grads = dist.kl_to_prior.backward();
        assert!(
            values(&h.grad(&grads).unwrap())
                .iter()
                .all(|v| v.is_finite())
        );
    }

    #[test]
    fn nonfinite_padding_is_excluded_before_multiplication_and_backward() {
        let dev = Device::flex().autodiff();
        for flag in [0.0_f32, 1.0] {
            let valid = Tensor::from_data([[flag, 0.0]], &dev);
            let h = Tensor::from_data([[0.5_f32, f32::NAN]], &dev).require_grad();
            let a = Tensor::from_data([[1.0_f32, f32::INFINITY]], &dev).require_grad();
            let b = Tensor::from_data([[3.0_f32, f32::NAN]], &dev).require_grad();
            let dist = compute_exit_distribution(std::slice::from_ref(&h), &valid, 0.5);
            check_partition(&dist);
            let loss = expected_loop_loss(&[a.clone(), b.clone()], &dist, &valid, 0.2);
            assert_eq!(scalar(&dist.expected_depth), 1.5 * flag);
            if flag == 0.0 {
                assert_eq!(scalar(&dist.kl_to_prior), 0.0);
                assert_eq!(scalar(&dist.mean_entropy), 0.0);
                assert_eq!(scalar(&loss), 0.0);
            } else {
                assert!((scalar(&loss) - (2.0 + 0.1 * (9.0_f32 / 8.0).ln())).abs() < 1e-6);
            }
            let grads = loss.backward();
            for input in [&h, &a, &b] {
                let grad = values(&input.grad(&grads).unwrap());
                assert_eq!(grad[1], 0.0);
                if flag == 0.0 {
                    assert_eq!(grad[0], 0.0);
                }
            }
        }
    }

    const MASK: [f64; 4] = [1.0, 0.0, 1.0, 1.0];
    const LOGITS: [[f64; 4]; 3] = [
        [-1.4, 0.3, 0.0, 0.75],
        [0.2, -2.0, 1.7, -0.5],
        [-0.8, 0.9, 0.1, 1.3],
    ];
    const LOSSES: [[f64; 4]; 4] = [
        [2.4, 91.0, 1.1, 3.7],
        [1.5, 33.0, 3.0, 3.2],
        [1.7, 17.0, 0.9, 1.6],
        [0.8, 65.0, 2.1, 2.4],
    ];
    const BETA: f64 = 0.23;

    // Independent scalar oracle. Evaluate KL directly from normalized prior
    // masses so the finite differences also check the entropy decomposition.
    fn reference_loss(logits: &[[f64; 4]], tau: f64) -> f64 {
        let passes = logits.len() + 1;
        let z: f64 = (0..passes).map(|p| tau.powi(p as i32)).sum();
        let mut total = 0.0;
        for (t, valid) in MASK.into_iter().enumerate() {
            if valid == 0.0 {
                continue;
            }
            let mut remaining = 1.0;
            for (p, loss) in LOSSES[..passes].iter().enumerate() {
                let h = logits
                    .get(p)
                    .map_or(1.0, |row| 1.0 / (1.0 + (-row[t]).exp()));
                let q = remaining * h;
                let prior = tau.powi(p as i32) / z;
                total += q * (loss[t] + BETA * (q / prior).ln());
                remaining -= q;
            }
        }
        total / MASK.iter().sum::<f64>()
    }

    #[test]
    fn finite_differences_check_every_logit_and_masked_branch_gradient() {
        let dev = Device::flex().autodiff();
        let tensor = |row: &[f64; 4]| {
            let [a, b, c, d] = row.map(|x| x as f32);
            Tensor::from_data([[a, b], [c, d]], &dev)
        };
        let valid = tensor(&MASK);
        for p in 2..=4 {
            for tau in [1.0_f64, 0.5] {
                let logits: Vec<_> = LOGITS[..p - 1]
                    .iter()
                    .map(|r| tensor(r).require_grad())
                    .collect();
                let halts: Vec<_> = logits.iter().cloned().map(sigmoid).collect();
                let losses: Vec<_> = LOSSES[..p]
                    .iter()
                    .map(|r| tensor(r).require_grad())
                    .collect();
                let dist = compute_exit_distribution(&halts, &valid, tau as f32);
                check_partition(&dist);
                let loss = expected_loop_loss(&losses, &dist, &valid, BETA as f32);
                let reference = reference_loss(&LOGITS[..p - 1], tau);
                assert!((f64::from(scalar(&loss)) - reference).abs() < 1e-6);
                let grads = loss.backward();
                for (j, z) in logits.iter().enumerate() {
                    for (t, actual) in values(&z.grad(&grads).unwrap()).into_iter().enumerate() {
                        let step = 1e-5;
                        let at = |delta| {
                            let mut perturbed = LOGITS;
                            perturbed[j][t] += delta;
                            reference_loss(&perturbed[..p - 1], tau)
                        };
                        let expected = (at(step) - at(-step)) / (2.0 * step);
                        assert!(
                            (f64::from(actual) - expected).abs() < 1e-6,
                            "P={p} tau={tau} logit[{j}][{t}] actual={actual} expected={expected}"
                        );
                        if MASK[t] == 0.0 {
                            assert_eq!(actual, 0.0);
                        }
                    }
                }
                for (branch, q) in losses.iter().zip(&dist.probs) {
                    let grad = values(&branch.grad(&grads).unwrap());
                    for (t, mass) in values(q).into_iter().enumerate() {
                        if MASK[t] == 0.0 {
                            assert_eq!(grad[t], 0.0);
                        } else {
                            assert!((grad[t] - mass / 3.0).abs() < 1e-7);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hard_step_uses_cumulative_mass_including_exact_ties() {
        let step = decide_hard_exit_step;
        let (stop, s, cdf) = step(0.25, 1.0, 0.0, 0.5, false);
        assert_eq!((stop, s, cdf), (false, 0.75, 0.25));
        assert_eq!(
            step(1.0 / 3.0, s, cdf, 0.5, false),
            (true, 0.75 * (1.0 - 1.0 / 3.0), 0.5)
        );
        assert!(!step(0.5, 1.0, 0.0, 0.5_f32.next_up(), false).0);
        assert!(step(0.5, 1.0, 0.0, 0.5, false).0);
        for threshold in [1.0, 1.1] {
            assert_eq!(step(1.0, 1.0, 0.0, threshold, false), (false, 0.0, 1.0));
            assert_eq!(step(0.0, 0.0, 1.0, threshold, true), (true, 0.0, 1.0));
        }
        assert_eq!(step(0.0, s, cdf, 0.9, true), (true, 0.0, 1.0));
    }

    #[test]
    fn selected_depths_report_actual_visits_and_full_distribution_entropy() {
        let halts = [
            vec![0.5, 0.25, 0.0, 1.0, 0.1],
            vec![0.5, 1.0 / 3.0, 0.0, 0.5, 0.4],
        ];
        let (depths, stats) = select_hard_exit_depths(&halts, 3, 0.5);
        assert_eq!(depths, [1, 2, 3, 1, 3]);
        assert_eq!(stats.total_tokens, 5);
        assert_eq!(stats.histogram, [2, 1, 2]);
        assert_eq!(stats.mean_depth, 2.0);
        assert_eq!(stats.executed_core_ratio, 10.0 / 15.0);
        let h: f64 = [0.1_f64, 0.36, 0.54].iter().map(|q| -q * q.ln()).sum();
        let expected = (3.0 * std::f64::consts::LN_2 + h) / 5.0;
        assert!((stats.mean_entropy - expected).abs() < 1e-7);
        let (depths, full) = select_hard_exit_depths(&halts, 3, 1.0);
        assert_eq!(depths, [3; 5]);
        assert_eq!(full.histogram, [0, 0, 5]);
        assert_eq!(full.mean_depth, 3.0);
        assert_eq!(full.executed_core_ratio, 1.0);
        assert_eq!(full.mean_entropy, stats.mean_entropy);
        let (depths, empty) = select_hard_exit_depths(&[vec![]], 2, 0.5);
        assert!(depths.is_empty());
        assert_eq!(empty.histogram, [0, 0]);
        assert_eq!(empty.executed_core_ratio, 0.0);
    }

    #[test]
    #[should_panic(expected = "invalid halt probability")]
    fn hard_exit_rejects_nonfinite_hazards() {
        decide_hard_exit_step(f32::NAN, 1.0, 0.0, 0.5, false);
    }

    #[test]
    #[should_panic(expected = "inconsistent token counts")]
    fn hard_exit_rejects_misaligned_passes() {
        select_hard_exit_depths(&[vec![0.5, 0.5], vec![0.1]], 3, 0.5);
    }
}
