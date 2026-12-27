//! Exact Kora v3.0 DualCopyDoc + Witness + ConfidenceGuard + Chunked Linear Copy-CE.

use burn::module::{Initializer, Module, Param};
use burn::tensor::activation::{log_sigmoid, sigmoid, softmax};
use burn::tensor::{
    Bool, Device, Distribution, FloatDType, IndexingUpdateOp, Int, Tensor, TensorData,
};

use crate::config::{self, AmpPrecision, KoraConfig};
use crate::layers::{AmpLinear, DocumentLayout};

#[derive(Module, Debug)]
pub struct Witness {
    pub credit: Param<Tensor<1>>, // [1]
    pub trust: Param<Tensor<1>>,  // [1]
}

impl Witness {
    pub fn new(credit: f64, trust: f64, device: &Device) -> Self {
        Self {
            credit: Initializer::Constant { value: credit }.init([1], device),
            trust: Initializer::Constant { value: trust }.init([1], device),
        }
    }
}

/// Optional V5_BilinearCopyVerify parameters (zero-FLOP per-head query-context verification + agreement).
#[derive(Module, Debug)]
pub struct V5CopyParams {
    pub w_ver: Param<Tensor<2>>,      // [2, 32]
    pub w_agr: Param<Tensor<1>>,      // [32]
    pub v_gate: Param<Tensor<1>>,     // [2]
    pub v_mix: Param<Tensor<1>>,      // [2]
    pub v_agr_gate: Param<Tensor<1>>, // [1]
}

/// Exact N4 `DualCopyDoc` weight contract (2 heads × 32 channels + Witness + ConfidenceGuard + optional V5).
#[derive(Module, Debug)]
pub struct DualCopyDoc {
    pub q: AmpLinear,                  // [d -> 64]
    pub k: AmpLinear,                  // [d -> 64]
    pub v: AmpLinear,                  // [d -> 64]
    pub qn_w: Param<Tensor<2>>,        // [2, 32]
    pub kn_w: Param<Tensor<2>>,        // [2, 32]
    pub log_scale: Param<Tensor<1>>,   // [2]
    pub beta1: Param<Tensor<1>>,       // [2]
    pub beta2: Param<Tensor<1>>,       // [2]
    pub witness0: Witness,             // credit=0.6, trust=0.35
    pub witness1: Witness,             // credit=0.2, trust=0.15
    pub gate: AmpLinear,               // [d + 65 -> 1] with bias=-2.0
    pub confidence: Param<Tensor<1>>,  // [1] init=-0.35
    pub head_ctrl: AmpLinear,          // [d -> 4] zeros with bias=0
    pub w_sharp: Param<Tensor<1>>,     // [2]
    pub u_cmp: Param<Tensor<1>>,       // [3]
    pub self_bias_1: Param<Tensor<1>>, // [1]
    pub v5: Option<V5CopyParams>,
    pub bos_id: u32,
    pub missing_id: u32,
    pub pointer_dropout: f32,
    /// Only populated on the validation snapshot for the boolean held-out API.
    #[module(skip)]
    pub(crate) heldout_precision: Option<AmpPrecision>,
}

pub struct CopyDocOutput {
    pub pre_gate: Tensor<2>,     // [B, T]
    pub target_mass: Tensor<2>,  // [B, T] probability mass assigned to true target `y`
    pub enabled: Tensor<2>,      // [B, T] 1.0 where >=1 legal source exists
    pub guard_weight: Tensor<1>, // [1] `self.confidence`
}

fn rms_head_4d(x: Tensor<4>, weight: Tensor<2>) -> Tensor<4> {
    // x: [B, T, 2, 32], weight: [2, 32]
    let mean_sq = x.clone().powf_scalar(2.0).mean_dim(3);
    let normed = x / (mean_sq + config::EPS_F32).sqrt();
    normed * weight.reshape([1, 1, 2, 32])
}

fn shifted_exp_pair(a: Tensor<1>, b: Tensor<1>) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    // The shift cancels analytically. Differentiating only the shifted sum
    // also gives each branch exactly half the gradient when a == b.
    let m = a.clone().detach().max_pair(b.clone().detach());
    ((a - m.clone()).exp(), (b - m.clone()).exp(), m)
}

/// Stable `log(exp(a) + exp(b))` for 1D tensors.
fn logaddexp_1d(a: Tensor<1>, b: Tensor<1>) -> Tensor<1> {
    let (ea, eb, m) = shifted_exp_pair(a, b);
    (ea + eb).log() + m
}

/// Max over already masked scores or probabilities, with PyTorch's uniform
/// gradient over legal ties. Center before summing to preserve the exact max
/// even when the tie count is not a power of two.
fn legal_max(values: Tensor<3>, legal: &Tensor<3, Bool>) -> Tensor<2> {
    if !values.is_tracked() {
        return values.max_dim(2).squeeze_dim(2);
    }
    let frozen = values.clone().detach().set_require_grad(false);
    let peak = frozen.clone().max_dim(2);
    let ties = frozen.clone().equal(peak.clone()).bool_and(legal.clone());
    let count = ties.clone().float().sum_dim(2).clamp_min(1.0);
    // Mask out non-winners before reduction, including any -Inf padding.
    let centered = (frozen - values).mask_fill(ties.bool_not(), 0.0);
    (peak - centered.sum_dim(2) / count).squeeze_dim(2)
}

impl DualCopyDoc {
    pub fn new(cfg: &KoraConfig, device: &Device) -> Self {
        let d = cfg.d;
        let b1_raw = Tensor::<1>::from_data(TensorData::new(vec![1.5f32, 0.25], [2]), device);
        let b2_raw = Tensor::<1>::from_data(TensorData::new(vec![2.0f32, 0.25], [2]), device);
        let beta1_t = if device.is_autodiff() {
            b1_raw.require_grad()
        } else {
            b1_raw
        };
        let beta2_t = if device.is_autodiff() {
            b2_raw.require_grad()
        } else {
            b2_raw
        };
        Self {
            q: AmpLinear::new_uniform(d, 64, false, device),
            k: AmpLinear::new_uniform(d, 64, false, device),
            v: AmpLinear::new_uniform(d, 64, false, device),
            qn_w: Initializer::Ones.init([2, 32], device),
            kn_w: Initializer::Ones.init([2, 32], device),
            log_scale: Initializer::Zeros.init([2], device),
            beta1: Param::from_tensor(beta1_t),
            beta2: Param::from_tensor(beta2_t),
            witness0: Witness::new(0.6, 0.35, device),
            witness1: Witness::new(0.2, 0.15, device),
            gate: AmpLinear::new_with_bias_val(d + 65, 1, 0.01, -2.0, device),
            confidence: Initializer::Constant { value: -0.35 }.init([1], device),
            head_ctrl: AmpLinear::zeros(d, 4, true, device),
            w_sharp: Initializer::Zeros.init([2], device),
            u_cmp: Initializer::Zeros.init([3], device),
            self_bias_1: Initializer::Zeros.init([1], device),
            v5: cfg.vstack.then(|| V5CopyParams {
                w_ver: Initializer::Ones.init([2, 32], device),
                w_agr: Initializer::Ones.init([32], device),
                v_gate: Initializer::Constant { value: 1e-3 }.init([2], device),
                v_mix: Initializer::Constant { value: 1e-3 }.init([2], device),
                v_agr_gate: Initializer::Constant { value: 1e-3 }.init([1], device),
            }),
            bos_id: cfg.bos_id,
            missing_id: cfg.vocab as u32,
            pointer_dropout: cfg.pointer_dropout,
            heldout_precision: None,
        }
    }

    /// Exact DualCopyDoc + Witness forward pass over `[B, T, d]`.
    pub fn forward(
        &self,
        h: Tensor<3>,
        targets_cpu: &[u32],
        layout: &DocumentLayout,
        training: bool,
        amp: impl Into<AmpPrecision>,
    ) -> CopyDocOutput {
        let amp = self.heldout_precision.unwrap_or_else(|| amp.into());
        let [b, t, _d] = h.dims();
        let dev = h.device();

        let q = rms_head_4d(
            self.q.forward_3d(h.clone(), amp).reshape([b, t, 2, 32]),
            self.qn_w.val(),
        );
        let key = rms_head_4d(
            self.k.forward_3d(h.clone(), amp).reshape([b, t, 2, 32]),
            self.kn_w.val(),
        );
        let v = self.v.forward_3d(h.clone(), amp).reshape([b, t, 2, 32]);

        // Exact key lag 1: k_flat[:, s] = key[:, s-1], k_flat[:, 0] = 0
        let key_flat = key.reshape([b, t, 64]);
        let k_flat = if t > 1 {
            Tensor::cat(
                vec![
                    Tensor::<3>::zeros([b, 1, 64], &dev),
                    key_flat.slice([0..b, 0..(t - 1), 0..64]),
                ],
                1,
            )
        } else {
            Tensor::<3>::zeros([b, 1, 64], &dev)
        };
        let k_h = k_flat.reshape([b, t, 2, 32]);

        let mut present = vec![0.0f32; b * t];
        let mut prev_count = vec![0.0f32; b * t];
        for bi in 0..b {
            let mut count = 0usize;
            for q_idx in 0..t {
                let i = bi * t + q_idx;
                // The shifted Witness looks at the previous physical row, even across a reset.
                prev_count[i] = count as f32;
                if layout.rel_cpu[i] == 0 {
                    count = 0;
                }
                let x = layout.ids_cpu[i];
                if x != self.bos_id && x != self.missing_id && layout.prev_cpu[i] != self.missing_id
                {
                    count += 1;
                }
                if x != self.bos_id && count != 0 {
                    present[i] = 1.0;
                }
            }
        }
        let present_t = Tensor::<2>::from_data(TensorData::new(present.clone(), [b, t]), &dev);

        let ctrl = self.head_ctrl.forward_3d(h.clone(), AmpPrecision::F32); // [B, T, 4]
        let mix_base = ctrl.clone().slice([0..b, 0..t, 0..1]).squeeze_dim::<2>(2);
        let rec0 = ctrl.clone().slice([0..b, 0..t, 1..2]).tanh() * 2.0; // [B, T, 1]
        let rec1 = ctrl.clone().slice([0..b, 0..t, 2..3]).tanh() * 2.0;
        let self0 = ctrl.slice([0..b, 0..t, 3..4]).tanh() * 2.0;
        let self1 = self.self_bias_1.val().tanh().reshape([1, 1, 1]) * 2.0;

        let scale = self.log_scale.val().clamp(0.125f32.ln(), 4.0f32.ln()).exp() / 32.0f32.sqrt();
        let b1 = self.beta1.val();
        let b2 = self.beta2.val();

        let (ctxs, peaks, sharps, lifts, masses) = if crate::kernels::is_cube_device(&dev) {
            let doc_start = crate::kernels_copy::build_doc_start_cpu(&layout.rel_cpu, b, t);
            let rec = Tensor::cat(vec![rec0, rec1], 2);
            let self_bias = Tensor::cat(vec![self0, self1.expand([b, t, 1])], 2);
            let credit = Tensor::cat(
                vec![self.witness0.credit.val(), self.witness1.credit.val()],
                0,
            );
            let packed = crate::kernels_copy::copy_doc_core_cube(
                q.clone(),
                k_h,
                v,
                rec,
                self_bias,
                scale,
                b1,
                b2,
                credit,
                &layout.ids_cpu,
                &layout.prev_cpu,
                &layout.prev2_cpu,
                targets_cpu,
                &doc_start,
                &prev_count,
                &present,
                self.bos_id as i32,
                self.missing_id as i32,
            );
            let ctxs = vec![
                packed
                    .clone()
                    .slice([0..b, 0..t, 0..1, 0..32])
                    .squeeze_dim::<3>(2),
                packed
                    .clone()
                    .slice([0..b, 0..t, 1..2, 0..32])
                    .squeeze_dim::<3>(2),
            ];
            let peaks = vec![
                packed
                    .clone()
                    .slice([0..b, 0..t, 0..1, 32..33])
                    .reshape([b, t]),
                packed
                    .clone()
                    .slice([0..b, 0..t, 1..2, 32..33])
                    .reshape([b, t]),
            ];
            let sharps = vec![
                packed
                    .clone()
                    .slice([0..b, 0..t, 0..1, 33..34])
                    .reshape([b, t]),
                packed
                    .clone()
                    .slice([0..b, 0..t, 1..2, 33..34])
                    .reshape([b, t]),
            ];
            let lifts = vec![
                packed
                    .clone()
                    .slice([0..b, 0..t, 0..1, 34..35])
                    .reshape([b, t]),
                packed
                    .clone()
                    .slice([0..b, 0..t, 1..2, 34..35])
                    .reshape([b, t]),
            ];
            let masses = vec![
                packed
                    .clone()
                    .slice([0..b, 0..t, 0..1, 35..36])
                    .reshape([b, t]),
                packed.slice([0..b, 0..t, 1..2, 35..36]).reshape([b, t]),
            ];
            (ctxs, peaks, sharps, lifts, masses)
        } else {
            // Upload only linear-size metadata. Broadcast comparisons build the masks on device.
            let to_col = |xs: &[u32]| {
                let v: Vec<i32> = xs.iter().map(|&x| x as i32).collect();
                Tensor::<3, Int>::from_data(TensorData::new(v, [b, 1, t]), &dev)
            };
            let xk = to_col(&layout.ids_cpu);
            let p1 = to_col(&layout.prev_cpu);
            let p2 = to_col(&layout.prev2_cpu);
            let xq = xk.clone().swap_dims(1, 2);
            let pq = p1.clone().swap_dims(1, 2);
            let yq = to_col(targets_cpu).swap_dims(1, 2);
            let bos = self.bos_id as i32;
            let missing = self.missing_id as i32;

            let col = Tensor::<1, Int>::arange(0..t as i64, &dev).reshape([1, 1, t]);
            let dist = col.clone().swap_dims(1, 2) - col;
            let causal = dist.clone().greater_equal_scalar(0i32);
            let is_self_t = dist.clone().equal_scalar(0i32).float();
            let lut: Vec<f32> = (0..t).map(|i| (i as f32).ln_1p()).collect();
            let log_dist_t = Tensor::<1>::from_data(TensorData::new(lut, [t]), &dev)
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
                Tensor::<3>::zeros([b, t, t], &dev).mask_fill(legal.clone().bool_not(), -1.0e9f32);
            let legal_f_t = legal.clone().float();
            let target_match_t = xk
                .equal(yq.clone())
                .bool_and(yq.not_equal_scalar(bos))
                .bool_and(legal.clone())
                .float();

            // Only Witness confirmation needs the document filter. The score features are causal.
            let same = xq
                .equal(p1.clone())
                .bool_and(p1.clone().not_equal_scalar(bos))
                .bool_and(p1.not_equal_scalar(missing))
                .bool_and(causal);
            let confirmed = same.clone().bool_and(p2.clone().not_equal_scalar(missing));
            let same_t = same.float();
            let two_t = confirmed.clone().bool_and(pq.equal(p2)).float();
            let confirmed_t = confirmed.float();

            let prev_n_legal_t =
                Tensor::<3>::from_data(TensorData::new(prev_count, [b, t, 1]), &dev);
            let conf_legal = confirmed_t * legal_f_t.clone();
            let hits_sum = conf_legal.clone().sum_dim(2).squeeze_dim::<2>(2);
            let log_hits = hits_sum.log1p();

            let mut ctxs = Vec::with_capacity(2);
            let mut peaks = Vec::with_capacity(2);
            let mut sharps = Vec::with_capacity(2);
            let mut lifts = Vec::with_capacity(2);
            let mut masses = Vec::with_capacity(2);

            let rec_arr = [rec0, rec1];
            let self_arr = [self0, self1];
            let witnesses = [&self.witness0, &self.witness1];

            for m_head in 0..2usize {
                let q_m = q
                    .clone()
                    .slice([0..b, 0..t, m_head..(m_head + 1), 0..32])
                    .squeeze_dim::<3>(2); // [B, T, 32]
                let k_m = k_h
                    .clone()
                    .slice([0..b, 0..t, m_head..(m_head + 1), 0..32])
                    .squeeze_dim::<3>(2);
                let v_m = v
                    .clone()
                    .slice([0..b, 0..t, m_head..(m_head + 1), 0..32])
                    .squeeze_dim::<3>(2);

                let sc_scale = scale.clone().slice(m_head..m_head + 1).reshape([1, 1, 1]);
                let sc_b1 = b1.clone().slice(m_head..m_head + 1).reshape([1, 1, 1]);
                let sc_b2 = b2.clone().slice(m_head..m_head + 1).reshape([1, 1, 1]);

                let mut sc = q_m.matmul(k_m.swap_dims(1, 2)) * sc_scale
                    + same_t.clone() * sc_b1
                    + two_t.clone() * sc_b2
                    + rec_arr[m_head].clone() * log_dist_t.clone()
                    + self_arr[m_head].clone() * is_self_t.clone();

                // Both credit and lift backpropagate through the previous row's alignment.
                // The tiled implementation reconstructs each probability as exp(score - L0).
                let s0 = sc.clone() + legal_bias_t.clone();
                let shift = s0.clone().detach().max_dim(2);
                let l0 = (s0.clone() - shift.clone()).exp().sum_dim(2).log() + shift;
                let p0 = (s0 - l0).exp() * legal_f_t.clone();
                let blank = Tensor::<3>::zeros([b, t, t], &dev);
                let p_prev = if t > 1 {
                    blank.slice_assign([0..b, 1..t, 1..t], p0.slice([0..b, 0..(t - 1), 0..(t - 1)]))
                } else {
                    blank
                };
                let ratio = (p_prev * prev_n_legal_t.clone()) * conf_legal.clone();
                let local = (ratio.clone().log1p() - std::f32::consts::LN_2).clamp_max(3.0)
                    * conf_legal.clone();
                let credit = witnesses[m_head].credit.val().reshape([1, 1, 1]);
                sc = sc + local * credit;

                let mass_sum = ratio.sum_dim(2).squeeze_dim::<2>(2);
                let lift_m = (mass_sum.log1p() - log_hits.clone()).clamp(-3.0, 3.0);

                // Final head attention & stats
                let sc_masked = sc + legal_bias_t.clone();
                // Peak = max legal score (0 when no legal source)
                let peak_m =
                    legal_max(sc_masked.clone(), &legal).clamp(-1e4, 1e4) * present_t.clone();
                let att_m = softmax(sc_masked, 2) * legal_f_t.clone();
                let sharp_m =
                    legal_max(att_m.clone(), &legal).clamp_min(1e-6).log() * present_t.clone();
                let ctx_m = att_m.clone().matmul(v_m); // [B, T, 32]
                let mass_m = (att_m * target_match_t.clone())
                    .sum_dim(2)
                    .squeeze_dim::<2>(2); // [B, T]

                ctxs.push(ctx_m);
                peaks.push(peak_m);
                sharps.push(sharp_m);
                lifts.push(lift_m);
                masses.push(mass_m);
            }
            (ctxs, peaks, sharps, lifts, masses)
        };

        let u0 = self.u_cmp.val().slice(0..1).reshape([1, 1]);
        let u1 = self.u_cmp.val().slice(1..2).reshape([1, 1]);
        let u2 = self.u_cmp.val().slice(2..3).reshape([1, 1]);
        let mut mix_logit = mix_base
            + (peaks[0].clone() - peaks[1].clone()) * u0
            + (sharps[0].clone() - sharps[1].clone()) * u1
            + (lifts[0].clone() - lifts[1].clone()) * u2;

        // V5_BilinearCopyVerify: per-head bilinear query-context match + cross-head agreement
        let v5_terms = self.v5.as_ref().map(|v5| {
            let inv_sqrt_d = 1.0f32 / 32.0f32.sqrt();
            let c0_hat = crate::layers::rms_norm_unit_3d(ctxs[0].clone());
            let c1_hat = crate::layers::rms_norm_unit_3d(ctxs[1].clone());
            let q0 = q
                .clone()
                .slice([0..b, 0..t, 0..1, 0..32])
                .squeeze_dim::<3>(2);
            let q1 = q
                .clone()
                .slice([0..b, 0..t, 1..2, 0..32])
                .squeeze_dim::<3>(2);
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

        let mass_mix = pi0.clone() * masses[0].clone() + pi1.clone() * masses[1].clone();
        let peak_mix =
            (pi0.clone() * peaks[0].clone() + pi1.clone() * peaks[1].clone()).unsqueeze_dim::<3>(2);
        let ctx_cat = Tensor::cat(vec![ctxs[0].clone(), ctxs[1].clone()], 2); // [B, T, 64]

        let tr0 = self.witness0.trust.val().reshape([1, 1]);
        let tr1 = self.witness1.trust.val().reshape([1, 1]);
        let ws0 = self.w_sharp.val().slice(0..1).reshape([1, 1]);
        let ws1 = self.w_sharp.val().slice(1..2).reshape([1, 1]);

        let mut pre_gate = self
            .gate
            .forward_3d(
                Tensor::cat(vec![h, ctx_cat, peak_mix], 2),
                AmpPrecision::F32,
            )
            .squeeze_dim::<2>(2)
            + pi0.clone() * (lifts[0].clone() * tr0)
            + pi1.clone() * (lifts[1].clone() * tr1)
            + sharps[0].clone() * ws0
            + sharps[1].clone() * ws1;

        if let Some((phi0, phi1, psi, v5)) = v5_terms {
            let vg0 = v5.v_gate.val().slice(0..1).reshape([1, 1]);
            let vg1 = v5.v_gate.val().slice(1..2).reshape([1, 1]);
            let vag = v5.v_agr_gate.val().reshape([1, 1]);
            pre_gate = pre_gate + pi0 * (phi0 * vg0) + pi1 * (phi1 * vg1) + psi * vag;
        }

        let enabled = if training && self.pointer_dropout > 0.0 {
            let keep = Tensor::<2>::random([b, t], Distribution::Uniform(0.0, 1.0), &dev)
                .greater_equal_elem(self.pointer_dropout)
                .float();
            present_t * keep
        } else {
            present_t
        };

        CopyDocOutput {
            pre_gate,
            target_mass: mass_mix,
            enabled,
            guard_weight: self.confidence.val(),
        }
    }
}

pub struct CopyCeMetrics {
    pub total_loss: Tensor<1>,
    pub mix_nll: Tensor<1>,
    pub base_nll: Tensor<1>,
}

/// Chunked tied LM-head + exact ConfidenceGuard + DualCopyDoc mixture NLL + z_loss + base anchor.
#[allow(clippy::too_many_arguments)]
pub fn chunked_copy_ce(
    h: Tensor<3>,
    emb_weight: Tensor<2>,
    targets: Tensor<2, Int>,
    ptr: Option<CopyDocOutput>,
    layout: &DocumentLayout,
    ce_chunk: usize,
    z_loss: f32,
    anchor_weight: f32,
    amp: impl Into<AmpPrecision>,
) -> CopyCeMetrics {
    let [b, t, d] = h.dims();
    let m = b * t;
    let dev = h.device();

    let [vocab, _] = emb_weight.dims();
    assert!(
        vocab > 0,
        "the LM head requires a nonempty output vocabulary"
    );
    // A half-precision output can overflow before the stable log-sum-exp shift.
    let (h, emb_weight) = if amp.into() != AmpPrecision::F32 {
        (h.cast(FloatDType::F32), emb_weight.cast(FloatDType::F32))
    } else {
        (h, emb_weight)
    };
    let h_flat = h.reshape([m, d]);
    let y_flat = targets.reshape([m]);
    let valid_flat = layout.valid_f.clone().reshape([m]);
    let emb_t = emb_weight.transpose(); // [d, output_vocab]

    let ptr_flat = ptr.map(|p| {
        (
            p.pre_gate.reshape([m]),
            p.target_mass.reshape([m]),
            p.enabled.reshape([m]),
            p.guard_weight,
        )
    });

    let mut mix_acc = Tensor::<1>::zeros([1], &dev);
    let mut base_acc = Tensor::<1>::zeros([1], &dev);
    let mut z_acc = Tensor::<1>::zeros([1], &dev);
    let mut valid_acc = Tensor::<1>::zeros([1], &dev);

    let chunk = ce_chunk.max(1).min(m);
    let mut start = 0usize;
    while start < m {
        let end = (start + chunk).min(m);
        let hc = h_flat.clone().slice([start..end, 0..d]);
        let yc = y_flat.clone().slice(start..end);
        // The output head can omit BOS. Never gather an ignored label or train on its clamp.
        let y_safe = yc.clone().clamp(0, (vocab - 1) as i32);
        let vc = valid_flat.clone().slice(start..end) * yc.equal(y_safe.clone()).float();
        let logits = hc.matmul(emb_t.clone());

        // Share the stable log normalizer between CE, ConfidenceGuard and z-loss.
        // Only the target logit is needed, avoiding a second [chunk, vocab] log-softmax.
        let max_l = logits.clone().detach().max_dim(1);
        let lse = max_l.clone().squeeze_dim::<1>(1)
            + (logits.clone() - max_l.clone())
                .exp()
                .sum_dim(1)
                .squeeze_dim::<1>(1)
                .log();
        let log_py = logits
            .gather(1, y_safe.unsqueeze_dim::<2>(1))
            .squeeze_dim::<1>(1)
            - lse.clone();
        let base_nll = log_py.clone().neg();

        let mix_nll = if let Some((ref pg, ref tm, ref en, ref gw)) = ptr_flat {
            let pg_c = pg.clone().slice(start..end);
            let tm_c = tm.clone().slice(start..end);
            let en_c = en.clone().slice(start..end);

            // Exact ConfidenceGuard: detached peak log-prob clamped [-12, 0] -> (val + 3) / 3
            let peak_logp = (max_l.squeeze_dim::<1>(1) - lse.clone())
                .detach()
                .clamp(-12.0, 0.0);
            let conf_feat = (peak_logp + 3.0) / 3.0;
            let g = pg_c + conf_feat * gw.clone();

            let ls_neg = log_sigmoid(g.clone().neg());
            let ls_pos = log_sigmoid(g);

            // -log((1 - lam)*p_base + lam*mass) = -logaddexp(log(1-lam)+log_p, log(lam)+log(mass))
            let log_base_term = ls_neg + log_py;
            let has_mass = tm_c.clone().greater_elem(0.0).float();
            let log_copy_term = ls_pos + tm_c.clamp_min(1e-30).log();
            let combined = logaddexp_1d(log_base_term.clone(), log_copy_term);
            let mix_enabled =
                (combined * has_mass.clone() + log_base_term * (has_mass.neg() + 1.0)).neg();
            mix_enabled * en_c.clone() + base_nll.clone() * (en_c.neg() + 1.0)
        } else {
            base_nll.clone()
        };

        mix_acc = mix_acc + (mix_nll * vc.clone()).sum();
        base_acc = base_acc + (base_nll * vc.clone()).sum();
        if z_loss > 0.0 {
            z_acc = z_acc + (lse.powf_scalar(2.0) * z_loss * vc.clone()).sum();
        }
        valid_acc = valid_acc + vc.sum();
        start = end;
    }

    let denom = valid_acc.clamp_min(1.0);
    let mix_mean = mix_acc / denom.clone();
    let base_mean = base_acc / denom.clone();
    let z_mean = z_acc / denom;

    let total_loss = if anchor_weight > 0.0 && ptr_flat.is_some() {
        mix_mean.clone() + base_mean.clone() * anchor_weight + z_mean
    } else {
        mix_mean.clone() + z_mean
    };

    CopyCeMetrics {
        total_loss,
        mix_nll: mix_mean.detach(),
        base_nll: base_mean.detach(),
    }
}

/// Result of analytical O(ce_chunk)-memory forward + backward Copy-CE.
/// All returned gradient tensors are detached FP32 tensors (require_grad=false)
/// scaled by `loss_scale`, ready to drive a trunk proxy loss.
pub struct ChunkedCeGrads {
    pub metrics: CopyCeMetrics,
    pub dh: Tensor<3>,                     // [B, T, d]
    pub demb_lm: Tensor<2>,                // [output_vocab, d]
    pub d_pre_gate: Option<Tensor<2>>,     // [B, T] with a pointer
    pub d_target_mass: Option<Tensor<2>>,  // [B, T] with a pointer
    pub d_guard_weight: Option<Tensor<1>>, // [1] with a pointer
}

fn ce_fp32<const D: usize>(x: &Tensor<D>) -> Tensor<D> {
    x.clone().without_autodiff().cast(FloatDType::F32)
}

/// Compute the unscaled metrics of [`chunked_copy_ce`] and its scaled partial
/// derivatives. Only the current chunk has vocabulary-wide activations.
/// Burn treats the returned inner tensors as constants in an autodiff proxy.
#[allow(clippy::too_many_arguments)]
pub fn copy_ce_loss_and_grads_chunked(
    h: &Tensor<3>,
    emb_weight: &Tensor<2>,
    targets: &Tensor<2, Int>,
    ptr: Option<&CopyDocOutput>,
    layout: &DocumentLayout,
    ce_chunk: usize,
    z_loss: f32,
    anchor_weight: f32,
    loss_scale: f32,
    amp: impl Into<AmpPrecision>,
) -> ChunkedCeGrads {
    let [b, t, d] = h.dims();
    let m = b * t;
    let [vocab, _] = emb_weight.dims();
    assert!(
        vocab > 0,
        "the LM head requires a nonempty output vocabulary"
    );

    // Keep LSE, mixture probabilities, and loss reductions strictly FP32 while
    // dispatching the three large [chunk, d] x [d, vocab] GEMMs in half precision
    // when AMP is active. Unit-scale d_logits stays in [-1.2, +1.2], preventing
    // F16 underflow before applying `loss_scale / denom` in FP32.
    let amp = amp.into();
    let use_half = amp != AmpPrecision::F32;
    let h = ce_fp32(h).reshape([m, d]);
    let emb = ce_fp32(emb_weight);
    let emb_t = emb.clone().transpose();
    let emb_half = use_half.then(|| emb.clone().cast(amp.operand()));
    let emb_t_half = use_half.then(|| emb_t.clone().cast(amp.operand()));
    let y = targets.clone().without_autodiff().reshape([m]);
    let y_safe = y.clone().clamp(0, (vocab - 1) as i32);
    let valid = ce_fp32(&layout.valid_f).reshape([m]) * y.equal(y_safe.clone()).float();
    let denom = valid.clone().sum().clamp_min(1.0);
    let scale = denom.clone().recip() * loss_scale;
    let has_anchor = ptr.is_some() && anchor_weight > 0.0;
    let ptr = ptr.map(|p| {
        (
            ce_fp32(&p.pre_gate).reshape([m]),
            ce_fp32(&p.target_mass).reshape([m]),
            ce_fp32(&p.enabled).reshape([m]),
            ce_fp32(&p.guard_weight),
        )
    });

    let mut mix_acc = denom.zeros_like();
    let mut base_acc = denom.zeros_like();
    let mut z_acc = denom.zeros_like();
    let mut demb_lm = None;
    let mut d_guard = denom.zeros_like();
    let chunk = ce_chunk.max(1);
    let mut dh = Vec::with_capacity(m.div_ceil(chunk));
    let mut d_gate = Vec::new();
    let mut d_mass = Vec::new();
    let use_cube_ce = crate::kernels::is_cube_device(&h.device());
    let ce_out_scale = if use_half {
        Tensor::<1>::ones([1], &h.device())
    } else {
        scale.clone()
    };
    let ce_dl_dtype = if use_half {
        amp.operand()
    } else {
        FloatDType::F32
    };

    for start in (0..m).step_by(chunk) {
        let end = (start + chunk).min(m);
        let idx = y_safe.clone().slice(start..end).unsqueeze_dim::<2>(1);
        let vc = valid.clone().slice(start..end);
        // Exclude ignored rows before matmul and squaring the normalizer.
        // A zero upstream gradient alone cannot suppress Inf * 0.
        let ignored = vc.clone().equal_elem(0.0);
        let hc = h
            .clone()
            .slice([start..end, 0..d])
            .mask_fill(ignored.clone().unsqueeze_dim::<2>(1), 0.0);
        let hc_half = use_half.then(|| (hc.clone() * 0.0625).cast(amp.operand()));
        if use_cube_ce {
            // Keep half-precision chunk logits in F16/BF16 (64 MiB fits inside RX 7900 XTX
            // 96 MiB L3) and apply the 16x unscale in FP32 registers inside the fused CE kernel.
            let (logits_ce, logit_scale) = if let (Some(h16), Some(et16)) = (&hc_half, &emb_t_half)
            {
                (h16.clone().matmul(et16.clone()), 16.0f32)
            } else {
                (hc.clone().matmul(emb_t.clone()), 1.0f32)
            };
            let (pg_c, tm_c, en_c, gw_c) = if let Some((pg, tm, en, gw)) = &ptr {
                (
                    Some(pg.clone().slice(start..end)),
                    Some(tm.clone().slice(start..end)),
                    Some(en.clone().slice(start..end)),
                    Some(gw.clone()),
                )
            } else {
                (None, None, None, None)
            };
            let out = crate::kernels_ce::fused_copy_ce_chunk_scaled_cube(
                logits_ce,
                y_safe.clone().slice(start..end),
                vc,
                pg_c,
                tm_c,
                en_c,
                gw_c,
                z_loss,
                anchor_weight,
                ce_dl_dtype,
                ce_out_scale.clone(),
                logit_scale,
            );
            base_acc = base_acc + out.base_row.sum();
            if ptr.is_some() {
                mix_acc = mix_acc + out.mix_row.sum();
                d_guard = d_guard + out.d_guard_row.sum();
                d_gate.push(out.d_gate);
                d_mass.push(out.d_mass);
            }
            if z_loss > 0.0 {
                z_acc = z_acc + out.z_row.sum();
            }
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
        let target = logits.clone().gather(1, idx.clone()).squeeze_dim::<1>(1);
        let peak = logits.clone().max_dim(1);
        let exp_shifted = (logits - peak.clone()).exp();
        let sum_exp = exp_shifted.clone().sum_dim(1).squeeze_dim::<1>(1);
        let peak = peak.squeeze_dim::<1>(1);
        let lse = peak.clone() + sum_exp.clone().log();
        let log_py = target - lse.clone();
        let base_nll = log_py.clone().neg();
        base_acc = base_acc + (base_nll.clone() * vc.clone()).sum();

        // w is the unit-scale negative derivative with respect to log p(y),
        // scaled by `loss_scale / denom` once after the half-precision GEMMs.
        let mut w = if let Some((pg, tm, en, gw)) = &ptr {
            let guard = ((peak - lse.clone()).clamp(-12.0, 0.0) + 3.0) / 3.0;
            let en = en.clone().slice(start..end).mask_fill(ignored, 0.0);
            let disabled = en.clone().equal_elem(0.0);
            let g = (pg.clone().slice(start..end) + guard.clone() * gw.clone())
                .mask_fill(disabled.clone(), 0.0);
            let tm = tm.clone().slice(start..end).mask_fill(disabled, 0.0);
            let off = en.clone().neg() + 1.0;
            let has_mass = tm.clone().greater_elem(0.0).float();
            let no_mass = has_mass.clone().neg() + 1.0;
            let safe_mass = tm.clone().clamp_min(1e-30);
            let log_base = log_sigmoid(g.clone().neg()) + log_py;
            let log_copy = log_sigmoid(g.clone()) + safe_mass.clone().log();
            let (eb, ec, shift) = shifted_exp_pair(log_base.clone(), log_copy);
            let sum = eb.clone() + ec.clone();
            let combined = sum.clone().log() + shift;
            let enabled_nll = (combined * has_mass.clone() + log_base * no_mass.clone()).neg();
            let mix_nll = enabled_nll * en.clone() + base_nll * off.clone();
            mix_acc = mix_acc + (mix_nll * vc.clone()).sum();

            // Differentiate the shifted sum directly. At a tie both weights
            // are exactly half. With no mass, an enabled gate still pays
            // -log(1-lambda), while a disabled row trains only the base LM.
            let enabled_scale = vc.clone() * en;
            let common = enabled_scale.clone() * has_mass * sum.recip();
            let wb = common.clone() * eb + enabled_scale * no_mass;
            let wc = common * ec;
            let dg = wb.clone() * sigmoid(g.clone()) - wc.clone() * sigmoid(g.neg());
            let inv_mass = safe_mass.recip().mask_fill(tm.lower_elem(1e-30), 0.0);
            d_mass.push(wc.neg() * inv_mass);
            d_guard = d_guard + (dg.clone() * guard).sum();
            d_gate.push(dg);
            wb + vc.clone() * off
        } else {
            vc.clone()
        };
        if has_anchor {
            w = w + vc.clone() * anchor_weight;
        }
        let d_lse = if z_loss > 0.0 {
            z_acc = z_acc + (lse.clone().powf_scalar(2.0) * z_loss * vc.clone()).sum();
            w.clone() + vc * z_loss * (lse * 2.0)
        } else {
            w.clone()
        };

        // exp(logit - lse) = exp_shifted / sum_exp. Reuse the forward
        // exponential and scatter the target correction into the same buffer.
        let d_logits = (exp_shifted * (d_lse * sum_exp.recip()).unsqueeze_dim::<2>(1)).scatter(
            1,
            idx,
            w.neg().unsqueeze_dim::<2>(1),
            IndexingUpdateOp::Add,
        );
        let (dh_chunk, update) = if let (Some(h16), Some(e16)) = (hc_half, &emb_half) {
            let dl16 = d_logits.cast(amp.operand());
            (
                dl16.clone().matmul(e16.clone()).cast(FloatDType::F32),
                dl16.transpose().matmul(h16).cast(FloatDType::F32) * 16.0,
            )
        } else {
            let d_logits_scaled = d_logits * scale.clone().reshape([1, 1]);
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

    let base_nll = base_acc / denom.clone();
    let mix_nll = if ptr.is_some() {
        mix_acc / denom.clone()
    } else {
        base_nll.clone()
    };
    let z_mean = z_acc / denom;
    let total_loss = if has_anchor {
        mix_nll.clone() + base_nll.clone() * anchor_weight + z_mean
    } else {
        mix_nll.clone() + z_mean
    };
    let (dh, demb_lm) = if use_half {
        (
            Tensor::cat(dh, 0).reshape([b, t, d]) * scale.clone().reshape([1, 1, 1]),
            demb_lm.unwrap_or_else(|| emb.zeros_like()) * scale.clone().reshape([1, 1]),
        )
    } else {
        (
            Tensor::cat(dh, 0).reshape([b, t, d]),
            demb_lm.unwrap_or_else(|| emb.zeros_like()),
        )
    };
    ChunkedCeGrads {
        metrics: CopyCeMetrics {
            total_loss,
            mix_nll,
            base_nll,
        },
        dh,
        demb_lm,
        d_pre_gate: ptr
            .as_ref()
            .map(|_| Tensor::cat(d_gate, 0).reshape([b, t]) * scale.clone().reshape([1, 1])),
        d_target_mass: ptr
            .as_ref()
            .map(|_| Tensor::cat(d_mass, 0).reshape([b, t]) * scale.clone().reshape([1, 1])),
        d_guard_weight: ptr.map(|_| d_guard * scale),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchMode;
    use crate::layers::RopeTable;

    fn patterned<const D: usize>(dims: [usize; D], dev: &Device) -> Tensor<D> {
        let data = (0..dims.iter().product())
            .map(|i: usize| ((i * 37 % 101) as f32 - 50.0) / 256.0)
            .collect();
        Tensor::from_data(TensorData::new(data, dims), dev)
    }

    fn check_grad<const D: usize>(
        name: &str,
        got: &Tensor<D>,
        expected: Tensor<D>,
        all_ignored: bool,
    ) {
        assert_eq!(got.dims(), expected.dims(), "{name}");
        assert!(
            !got.is_autodiff() && !got.is_tracked() && !got.is_require_grad(),
            "{name}"
        );
        let actual = got.clone().into_data().try_into_vec::<f32>().unwrap();
        let reference = expected.into_data().try_into_vec::<f32>().unwrap();
        let mut max_diff = 0.0f32;
        for (i, (a, r)) in actual.into_iter().zip(reference).enumerate() {
            assert!(a.is_finite() && r.is_finite(), "{name}[{i}] {a} vs {r}");
            if all_ignored {
                assert_eq!((a, r), (0.0, 0.0), "{name}[{i}]");
            }
            max_diff = max_diff.max((a - r).abs());
        }
        eprintln!("{name} max_abs_diff={max_diff:e}");
        assert!(max_diff < 1e-5, "{name} max_abs_diff={max_diff:e}");
    }

    fn check_analytical_ce(
        h: &Tensor<3>,
        emb: &Tensor<2>,
        labels: &[u32],
        ptr: Option<&CopyDocOutput>,
        layout: &DocumentLayout,
        chunk: usize,
    ) -> ChunkedCeGrads {
        const SCALE: f32 = 256.0;
        const ANCHOR: f32 = 0.12;
        const Z: f32 = 1e-4;
        let [b, t, _] = h.dims();
        let dev = h.device();
        let y = Tensor::<2, Int>::from_data(
            TensorData::new(labels.iter().map(|&x| x as i32).collect(), [b, t]),
            &dev,
        );
        let all_ignored = layout
            .valid_f
            .clone()
            .without_autodiff()
            .sum()
            .into_scalar::<f32>()
            == 0.0;
        let h = h.clone().detach().require_grad();
        let emb = emb.clone().detach().require_grad();
        let got = copy_ce_loss_and_grads_chunked(
            &h, &emb, &y, ptr, layout, chunk, Z, ANCHOR, SCALE, false,
        );
        // Independent leaves isolate the head's partials from the pointer's
        // own path through h, which the trunk proxy differentiates later.
        let ptr = ptr.map(|p| CopyDocOutput {
            pre_gate: p.pre_gate.clone().detach().require_grad(),
            target_mass: p.target_mass.clone().detach().require_grad(),
            enabled: p.enabled.clone(),
            guard_weight: p.guard_weight.clone().detach().require_grad(),
        });
        let reference = chunked_copy_ce(
            h.clone(),
            emb.clone(),
            y,
            ptr.as_ref().map(|p| CopyDocOutput {
                pre_gate: p.pre_gate.clone(),
                target_mass: p.target_mass.clone(),
                enabled: p.enabled.clone(),
                guard_weight: p.guard_weight.clone(),
            }),
            layout,
            chunk,
            Z,
            ANCHOR,
            false,
        );
        let metrics = |ce: &CopyCeMetrics| {
            let total = ce.total_loss.clone().into_scalar::<f32>();
            let mix = ce.mix_nll.clone().into_scalar::<f32>();
            let base = ce.base_nll.clone().into_scalar::<f32>();
            // CopyCeMetrics exposes the z penalty through total_loss only.
            let z = total - (mix + if ptr.is_some() { ANCHOR * base } else { 0.0 });
            [total, mix, base, z]
        };
        eprintln!("V={} chunk={chunk} ptr={}", emb.dims()[0], ptr.is_some());
        for ((name, a), r) in ["total_loss", "mix_nll", "base_nll", "z_loss"]
            .into_iter()
            .zip(metrics(&got.metrics))
            .zip(metrics(&reference))
        {
            eprintln!("{name} abs_diff={:e}", (a - r).abs());
            assert!((a - r).abs() < 1e-5, "{name} {a} vs {r}");
            if all_ignored {
                assert_eq!((a, r), (0.0, 0.0), "{name}");
            }
        }
        let grads = (reference.total_loss * SCALE).backward();
        check_grad("dh", &got.dh, h.grad(&grads).unwrap(), all_ignored);
        check_grad(
            "demb_lm",
            &got.demb_lm,
            emb.grad(&grads).unwrap(),
            all_ignored,
        );
        if let Some(p) = ptr {
            check_grad(
                "d_pre_gate",
                got.d_pre_gate.as_ref().unwrap(),
                p.pre_gate.grad(&grads).unwrap(),
                all_ignored,
            );
            check_grad(
                "d_target_mass",
                got.d_target_mass.as_ref().unwrap(),
                p.target_mass.grad(&grads).unwrap(),
                all_ignored,
            );
            check_grad(
                "d_guard_weight",
                got.d_guard_weight.as_ref().unwrap(),
                p.guard_weight.grad(&grads).unwrap(),
                all_ignored,
            );
        } else {
            assert!(got.d_pre_gate.is_none());
            assert!(got.d_target_mass.is_none());
            assert!(got.d_guard_weight.is_none());
        }
        got
    }

    #[test]
    fn analytical_ce_matches_full_pointer_across_chunks() {
        let dev = Device::flex().autodiff();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let ids = [0, 5, 7, 5, 7, 5, 0, 9, 0, 4, 4, 3, 7, 8, 7, 3];
        let labels = [5, 7, 5, 7, 5, 0, 9, 9, 4, 4, 3, 7, 8, 7, 3, 4];
        let layout = DocumentLayout::build(
            &ids,
            &labels,
            2,
            8,
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        let h = patterned([2, 8, cfg.d], &dev);
        let emb = patterned([cfg.output_vocab, cfg.d], &dev);
        let mut pointer = DualCopyDoc::new(&cfg, &dev);
        // Fixed scores make the witness, copy mass and gate reproducible.
        pointer.q = AmpLinear::zeros(cfg.d, 64, false, &dev);
        pointer.k = AmpLinear::zeros(cfg.d, 64, false, &dev);
        pointer.gate = AmpLinear::zeros(cfg.d + 65, 1, true, &dev);
        let ptr = pointer.forward(h.clone(), &labels, &layout, false, false);
        for chunk in [3, 7, 64] {
            check_analytical_ce(&h, &emb, &labels, Some(&ptr), &layout, chunk);
        }
    }

    #[test]
    fn analytical_ce_masks_arena_input_only_bos_and_ignored_targets() {
        let dev = Device::flex().autodiff();
        let cfg = KoraConfig::arena_25m(ArchMode::Full, 8);
        assert_eq!((cfg.output_vocab, cfg.vocab), (16_384, 16_385));
        let labels = [0, cfg.bos_id, u32::MAX, 16_383, 7, 4, 8, 1];
        let layout = DocumentLayout::build(
            &[cfg.bos_id, 0, 0, 3, 7, 4, 8, 1],
            &labels,
            1,
            8,
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        let ptr = CopyDocOutput {
            pre_gate: patterned([1, 8], &dev),
            target_mass: Tensor::from_data([[0.5f32, 0.2, 0.1, 0.0, 0.3, 0.8, 0.7, 0.6]], &dev),
            enabled: Tensor::from_data([[0.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0]], &dev),
            guard_weight: Tensor::from_data([-0.35f32], &dev),
        };
        check_analytical_ce(
            &patterned([1, 8, 8], &dev),
            &patterned([cfg.output_vocab, 8], &dev),
            &labels,
            Some(&ptr),
            &layout,
            3,
        );
    }

    #[test]
    fn analytical_ce_splits_ties_and_handles_zero_disabled_and_clamped_mass() {
        let dev = Device::flex().autodiff();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let labels = [1; 4];
        let layout = DocumentLayout::build(
            &[0, 1, 1, 1],
            &labels,
            1,
            4,
            0,
            2,
            &RopeTable::new(&cfg),
            &dev,
        );
        let ptr = CopyDocOutput {
            pre_gate: Tensor::from_data([[0.0f32, 0.0, 0.0, 80.0]], &dev),
            target_mass: Tensor::from_data([[0.5f32, 0.0, 0.5, 1e-31]], &dev),
            enabled: Tensor::from_data([[1.0f32, 1.0, 0.0, 1.0]], &dev),
            guard_weight: Tensor::zeros([1], &dev),
        };
        let h = Tensor::ones([1, 4, 2], &dev);
        let emb = Tensor::from_data([[1.0f32, -1.0], [-1.0, 1.0]], &dev);
        let got = check_analytical_ce(&h, &emb, &labels, Some(&ptr), &layout, 3);
        let dg = got
            .d_pre_gate
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let dm = got
            .d_target_mass
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        assert_eq!(dg[..3], [0.0, 32.0, 0.0]);
        assert_eq!(dm, [-64.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn analytical_ce_proxy_backpropagates_through_tied_embeddings_and_pointer() {
        let dev = Device::flex().autodiff();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let ids = [4, 1, 2, 3];
        let labels = [1, 2, 3, 4];
        let layout = DocumentLayout::build(&ids, &labels, 1, 4, 4, 5, &RopeTable::new(&cfg), &dev);
        let targets = Tensor::<2, Int>::from_data([labels.map(|y| y as i32)], &dev);
        let embeddings = patterned([5, 2], &dev).require_grad();
        let guard = Tensor::from_data([-0.35f32], &dev).require_grad();
        let forward = || {
            let indices = Tensor::<1, Int>::from_data(ids.map(|i| i as i32), &dev);
            let h = embeddings.clone().select(0, indices).reshape([1, 4, 2]);
            let ptr = CopyDocOutput {
                pre_gate: h.clone().slice([0..1, 0..4, 0..1]).squeeze_dim(2),
                target_mass: sigmoid(h.clone().slice([0..1, 0..4, 1..2]).squeeze_dim(2)),
                enabled: Tensor::ones([1, 4], &dev),
                guard_weight: guard.clone(),
            };
            (h, embeddings.clone().slice([0..4, 0..2]), ptr)
        };
        let (h, lm, ptr) = forward();
        let reference = chunked_copy_ce(
            h,
            lm,
            targets.clone(),
            Some(ptr),
            &layout,
            3,
            0.0,
            0.0,
            true,
        );
        let expected = (reference.total_loss * 0.375).backward();
        let (h, lm, ptr) = forward();
        let got = copy_ce_loss_and_grads_chunked(
            &h,
            &lm,
            &targets,
            Some(&ptr),
            &layout,
            3,
            0.0,
            0.0,
            0.375,
            true,
        );
        let proxy = (h * got.dh).sum()
            + (lm * got.demb_lm).sum()
            + (ptr.pre_gate * got.d_pre_gate.unwrap()).sum()
            + (ptr.target_mass * got.d_target_mass.unwrap()).sum()
            + ptr.guard_weight * got.d_guard_weight.unwrap();
        let actual = proxy.backward();
        check_grad(
            "tied embeddings",
            &embeddings.grad(&actual).unwrap(),
            embeddings.grad(&expected).unwrap(),
            false,
        );
        check_grad(
            "guard",
            &guard.grad(&actual).unwrap(),
            guard.grad(&expected).unwrap(),
            false,
        );
    }

    #[test]
    fn analytical_ce_without_pointer_skips_anchor() {
        let dev = Device::flex().autodiff();
        for (arch, chunk) in [(ArchMode::Trunk, 0), (ArchMode::Dense, 7)] {
            let cfg = KoraConfig::mini(arch);
            let labels = [1, 2, 3, 4, 0, 3, 2, 2];
            let layout = DocumentLayout::build(
                &[0, 1, 2, 3, 4, 0, 3, 2],
                &labels,
                1,
                8,
                cfg.bos_id,
                cfg.vocab as u32,
                &RopeTable::new(&cfg),
                &dev,
            );
            check_analytical_ce(
                &patterned([1, 8, cfg.d], &dev),
                &patterned([cfg.output_vocab, cfg.d], &dev),
                &labels,
                None,
                &layout,
                chunk,
            );
        }
    }

    #[test]
    fn analytical_ce_all_ignored_is_exactly_zero() {
        let dev = Device::flex().autodiff();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let labels = [0, u32::MAX, 0, u32::MAX];
        let layout = DocumentLayout::build(
            &[0, 5, 0, 7],
            &labels,
            1,
            4,
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        let ptr = CopyDocOutput {
            pre_gate: patterned([1, 4], &dev),
            target_mass: Tensor::from_data([[0.0f32, 0.5, 0.25, 0.0]], &dev),
            enabled: Tensor::ones([1, 4], &dev),
            guard_weight: Tensor::from_data([-0.35f32], &dev),
        };
        for p in [Some(&ptr), None] {
            check_analytical_ce(
                &patterned([1, 4, cfg.d], &dev),
                &patterned([cfg.output_vocab, cfg.d], &dev),
                &labels,
                p,
                &layout,
                3,
            );
        }
    }

    #[test]
    fn peak_splits_only_legal_ties_and_empty_rows_have_zero_gradient() {
        let dev = Device::flex().autodiff();
        let scores = Tensor::<3>::from_data(
            [[
                [3.0f32, 3.0, 3.0, 1.0],
                [f32::NEG_INFINITY; 4],
                [0.7, 0.7, 0.7, 0.0],
            ]],
            &dev,
        )
        .require_grad();
        let legal = Tensor::from_data(
            [[
                [true, true, false, true],
                [false; 4],
                [true, true, true, false],
            ]],
            &dev,
        );
        let peak = legal_max(scores.clone(), &legal);
        assert_eq!(
            peak.clone().into_data().try_into_vec::<f32>().unwrap(),
            [3.0, f32::NEG_INFINITY, 0.7]
        );
        let dx = scores
            .grad(&peak.sum().backward())
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        assert_eq!(dx[..4], [0.5, 0.5, 0.0, 0.0]);
        assert_eq!(dx[4..8], [0.0; 4]);
        assert_eq!(dx[8..11], [1.0 / 3.0; 3]);
        assert_eq!(dx[11], 0.0);
    }

    #[test]
    fn copy_sources_reset_at_consecutive_bos_and_window_start() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let ptr = DualCopyDoc::new(&cfg, &dev);
        let ids = [7, 5, 0, 0, 5];
        let targets = [7, 5, 0, 5, 5];
        for t in [1, ids.len()] {
            let layout = DocumentLayout::build(
                &ids[..t],
                &targets[..t],
                1,
                t,
                cfg.bos_id,
                cfg.vocab as u32,
                &RopeTable::new(&cfg),
                &dev,
            );
            let h = Tensor::<3>::zeros([1, t, cfg.d], &dev);
            let out = ptr.forward(h, &targets[..t], &layout, false, false);
            for value in [out.enabled, out.target_mass] {
                let values = value.into_data().try_into_vec::<f32>().unwrap();
                assert_eq!(values, [0.0, 1.0, 0.0, 0.0, 1.0][..t]);
            }
            let e2 = layout.valid_e2_f.into_data().try_into_vec::<f32>().unwrap();
            assert_eq!(e2, [1.0, 1.0, 0.0, 0.0, 1.0][..t]);
        }
    }

    #[test]
    fn input_only_bos_and_ignored_labels_have_zero_ce_gradient() {
        let dev = Device::flex().autodiff();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let labels = [1i32, 2, -100, 9];
        let layout = DocumentLayout::build(
            &[2, 1, 0, 1],
            &labels.map(|y| y as u32),
            1,
            4,
            2,
            3,
            &RopeTable::new(&cfg),
            &dev,
        );
        let targets = Tensor::<2, Int>::from_data([labels], &dev);
        let h = Tensor::<3>::full([1, 4, 1], 256.0, &dev).require_grad();
        let emb = Tensor::<2>::from_data([[256.0f32], [0.0]], &dev);
        // The only valid row has logits [65536, 0], beyond the finite F16 range.
        for amp in [AmpPrecision::F16, AmpPrecision::Bf16] {
            let got = copy_ce_loss_and_grads_chunked(
                &h.clone().cast(amp.operand()),
                &emb.clone().cast(amp.operand()),
                &targets,
                None,
                &layout,
                3,
                0.0,
                0.0,
                1.0,
                amp,
            );
            assert_eq!(got.metrics.total_loss.into_scalar::<f32>(), 65536.0);
            assert_eq!(
                got.dh.into_data().try_into_vec::<f32>().unwrap(),
                [256.0, 0.0, 0.0, 0.0]
            );
            assert_eq!(
                got.demb_lm.into_data().try_into_vec::<f32>().unwrap(),
                [256.0, -256.0]
            );
        }
        let ce = chunked_copy_ce(h.clone(), emb, targets, None, &layout, 3, 0.0, 0.0, true);
        assert_eq!(ce.base_nll.into_scalar::<f32>(), 65536.0);
        let grad = h
            .grad(&ce.total_loss.backward())
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        assert_eq!(grad, [256.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn witness_lift_backpropagates_through_previous_alignment() {
        let dev = Device::flex().autodiff();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let mut ptr = DualCopyDoc::new(&cfg, &dev);
        // Isolate Witness lift from the ordinary peak and context paths.
        ptr.gate = AmpLinear::zeros(cfg.d + 65, 1, true, &dev);
        let targets = [5, 7, 5, 7];
        let layout = DocumentLayout::build(
            &[0, 5, 7, 5],
            &targets,
            1,
            4,
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        let h = Tensor::<3>::zeros([1, 4, cfg.d], &dev);
        let out = ptr.forward(h, &targets, &layout, false, false);
        let grads = out.pre_gate.slice([0..1, 3..4]).sum().backward();
        let bias = ptr.head_ctrl.bias.as_ref().unwrap().val();
        let db: Vec<f32> = bias.grad(&grads).unwrap().into_data().try_to_vec().unwrap();

        // The last query has one hit. Its previous row has two equiprobable
        // sources with recency features ln(2) and 0. For either head:
        // p = sigmoid(2*tanh(bias)*ln(2)), lift = log1p(2*p) - ln(2).
        // At bias=0, d(lift)/d(bias) = ln(2)/2, with mixture weight 1/2.
        for (i, trust) in [0.35, 0.15].into_iter().enumerate() {
            let expected = 0.25 * trust * std::f32::consts::LN_2;
            assert!((db[i + 1] - expected).abs() < 1e-6, "head {i}: {db:?}");
        }
    }

    #[test]
    fn copy_mixture_gradients_at_equal_logits() {
        let dev = Device::flex().autodiff();
        let gate = Tensor::<1>::zeros([1], &dev).require_grad();
        let base = Tensor::<1>::zeros([1], &dev).require_grad();
        let copy = Tensor::<1>::zeros([1], &dev).require_grad();
        let a = log_sigmoid(gate.clone().neg()) + base.clone();
        let b = log_sigmoid(gate.clone()) + copy.clone();
        let grads = logaddexp_1d(a, b).backward();
        for (param, expected) in [(gate, 0.0f32), (base, 0.5), (copy, 0.5)] {
            let grad: f32 = param.grad(&grads).unwrap().into_scalar();
            assert!(
                (grad - expected).abs() < 1e-6,
                "got {grad}, expected {expected}"
            );
        }
    }
}
