//! Full Kora v3.0 Burn model matching `model_510m.py` block order and parameter census.

use std::borrow::Cow;
use std::collections::HashMap;

use burn::module::{Initializer, Module, ModuleVisitor, Param, ParamId};
use burn::nn::RmsNorm;
use burn::tensor::activation::{relu, sigmoid, silu, softmax};
use burn::tensor::{Device, Int, Slice, Tensor, TensorData};

use crate::config::{AmpPrecision, ArchMode, EPS_F32, KDA_RANK, KoraConfig, ParamCensus};
use crate::copy::{CopyCeMetrics, DualCopyDoc, chunked_copy_ce};
use crate::dynamics::{AdaSemReg, E2_SLICES, GradBucket, KoraLoadStates};
use crate::layers::{
    AmpLinear, CanonConv, DepthRoute, DocumentLayout, Mhc2, apply_split_half_prope,
    apply_split_half_prope_bshd, gather_embed_2d, init_rms_norm, rms_norm_3d_zc, rms_norm_4d_zc,
    rms_norm_unit_3d,
};
use crate::loop_adaptive::{OuroHaltHead, compute_exit_distribution};
use crate::memory::{NormalizedSemBank, SemanticReader, SharedSemBank, SkipHashEngram};
use crate::moe::RoutedExperts;

#[derive(Module, Debug)]
pub struct KoraAttention {
    pub q: AmpLinear,                               // [d -> d]
    pub kv: AmpLinear,                              // [d -> 2*kv*head]
    pub out: AmpLinear,                             // [d -> d]
    pub output_gate: Option<AmpLinear>,             // [d -> heads] per-query-head sigmoid gate
    pub delta_alpha: Option<AmpLinear>, // [d -> kv] Paper 05 scalar Gated DeltaNet decay gate
    pub delta_beta: Option<AmpLinear>,  // [d -> kv] Paper 05/13 Gated DeltaNet write strength
    pub delta_alpha_bias: Option<Param<Tensor<1>>>, // [kv] Paper 05 scalar retention half-life prior
    pub delta_kda_down: Option<AmpLinear>, // [d -> KDA_RANK] Paper 13 channel-wise KDA bottleneck
    pub delta_kda_up: Option<AmpLinear>,   // [KDA_RANK -> kv*head] Paper 13 KDA expansion
    pub delta_kda_bias: Option<Param<Tensor<1>>>, // [kv*head] Paper 13 per-channel retention half-life prior
    pub qn: RmsNorm,                              // [head]
    pub kn: RmsNorm,                              // [head]
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub zero_centered_rms: bool,
}

impl KoraAttention {
    pub fn new(cfg: &KoraConfig, device: &Device) -> Self {
        Self::new_layer(cfg, 0, device)
    }

    pub fn is_deltanet(&self) -> bool {
        self.delta_alpha.is_some() || self.delta_kda_down.is_some()
    }

    pub fn is_kda(&self) -> bool {
        self.delta_kda_down.is_some()
    }

    pub fn new_layer(cfg: &KoraConfig, layer_idx: usize, device: &Device) -> Self {
        let d = cfg.d;
        let hd = cfg.head();
        let out_std = 0.02 / ((2 * cfg.layers) as f64).sqrt();
        let output_gate = (cfg.arch != ArchMode::Dense)
            .then(|| AmpLinear::new_uniform(d, cfg.heads, false, device));
        let is_delta = cfg.is_deltanet_layer(layer_idx);
        let is_kda = is_delta && cfg.deltanet_kda;
        let is_scalar = is_delta && !cfg.deltanet_kda;
        let delta_alpha = is_scalar.then(|| AmpLinear::zeros(d, cfg.kv, false, device));
        let delta_beta = is_delta.then(|| AmpLinear::zeros(d, cfg.kv, false, device));
        let delta_alpha_bias = is_scalar.then(|| {
            let vals: Vec<f32> = (0..cfg.kv)
                .map(|g| {
                    let tau = if cfg.kv <= 1 {
                        512.0f64
                    } else {
                        64.0 * 64.0f64.powf(g as f64 / (cfg.kv - 1) as f64)
                    };
                    let p = 2.0f64.powf(-1.0 / tau);
                    (p / (1.0 - p)).ln() as f32
                })
                .collect();
            let t = Tensor::<1>::from_data(TensorData::new(vals, [cfg.kv]), device);
            let t = if device.is_autodiff() {
                t.require_grad()
            } else {
                t
            };
            Param::from_tensor(t)
        });
        let delta_kda_down = is_kda.then(|| AmpLinear::new_uniform(d, KDA_RANK, false, device));
        let delta_kda_up = is_kda.then(|| AmpLinear::zeros(KDA_RANK, cfg.kv * hd, false, device));
        let delta_kda_bias = is_kda.then(|| {
            // Paper 13/18 multi-timescale retention half-lives per channel: tau_j = 2 * 512^(j/(hd-1)).
            let mut vals = Vec::with_capacity(cfg.kv * hd);
            for _ in 0..cfg.kv {
                for j in 0..hd {
                    let frac = if hd <= 1 {
                        0.0
                    } else {
                        j as f64 / (hd - 1) as f64
                    };
                    let tau = 2.0 * 512.0f64.powf(frac);
                    let p = 2.0f64.powf(-1.0 / tau);
                    vals.push((p / (1.0 - p)).ln() as f32);
                }
            }
            let t = Tensor::<1>::from_data(TensorData::new(vals, [cfg.kv * hd]), device);
            let t = if device.is_autodiff() {
                t.require_grad()
            } else {
                t
            };
            Param::from_tensor(t)
        });
        Self {
            q: AmpLinear::new_uniform(d, d, false, device),
            kv: AmpLinear::new_uniform(d, 2 * cfg.kv * hd, false, device),
            out: AmpLinear::new(d, d, out_std, false, device),
            output_gate,
            delta_alpha,
            delta_beta,
            delta_alpha_bias,
            delta_kda_down,
            delta_kda_up,
            delta_kda_bias,
            qn: init_rms_norm(hd, cfg.zero_centered_rms, device),
            kn: init_rms_norm(hd, cfg.zero_centered_rms, device),
            n_heads: cfg.heads,
            n_kv: cfg.kv,
            head_dim: hd,
            zero_centered_rms: cfg.zero_centered_rms,
        }
    }

    pub fn forward(
        &self,
        z: Tensor<3>,
        layout: &DocumentLayout,
        value_anchors: &[Tensor<4>],
        depth_route: Option<&DepthRoute>,
        amp: impl Into<AmpPrecision>,
    ) -> (Tensor<3>, Tensor<4>) {
        let (out, v, _) =
            self.forward_with_shared(z, layout, value_anchors, depth_route, amp.into(), None);
        (out, v)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_shared(
        &self,
        z: Tensor<3>,
        layout: &DocumentLayout,
        value_anchors: &[Tensor<4>],
        depth_route: Option<&DepthRoute>,
        amp: AmpPrecision,
        shared_kv: Option<&(Tensor<4>, Tensor<4>)>,
    ) -> (Tensor<3>, Tensor<4>, Option<(Tensor<4>, Tensor<4>)>) {
        let q_chunk = if z.dims()[1] >= 1024 { 512 } else { 256 };
        self.forward_with_chunk(
            z,
            layout,
            value_anchors,
            depth_route,
            amp,
            q_chunk,
            shared_kv,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_chunk(
        &self,
        z: Tensor<3>,
        layout: &DocumentLayout,
        value_anchors: &[Tensor<4>],
        depth_route: Option<&DepthRoute>,
        amp: AmpPrecision,
        q_chunk: usize,
        shared_kv: Option<&(Tensor<4>, Tensor<4>)>,
    ) -> (Tensor<3>, Tensor<4>, Option<(Tensor<4>, Tensor<4>)>) {
        if self.is_deltanet() {
            let (out, v) = self.forward_deltanet(z, layout, value_anchors, depth_route, amp, false);
            return (out, v, None);
        }
        let [b, t, d] = z.dims();
        let h = self.n_heads;
        let kv = self.n_kv;
        let hd = self.head_dim;

        let q = self.q.forward_3d(z.clone(), amp).reshape([b, t, h, hd]);
        let q = apply_split_half_prope(
            rms_norm_4d_zc(&self.qn, q, self.zero_centered_rms).swap_dims(1, 2),
            layout,
        ); // [B, H, T, hd]

        let (k, v, produced_kv) = if let Some((dk, dv)) = shared_kv {
            (dk.clone(), dv.clone(), None)
        } else {
            let kv_all = self.kv.forward_3d(z.clone(), amp);
            let kv_w = kv * hd;
            let k = kv_all
                .clone()
                .slice([0..b, 0..t, 0..kv_w])
                .reshape([b, t, kv, hd]);
            let v = kv_all
                .slice([0..b, 0..t, kv_w..(2 * kv_w)])
                .reshape([b, t, kv, hd]);
            let k = apply_split_half_prope(
                rms_norm_4d_zc(&self.kn, k, self.zero_centered_rms).swap_dims(1, 2),
                layout,
            ); // [B, KV, T, hd]
            let mut v = v.swap_dims(1, 2); // [B, KV, T, hd]
            if !value_anchors.is_empty()
                && let Some(route) = depth_route
            {
                v = route.mix_values_multi(v, value_anchors);
            }
            let produced = (k.clone(), v.clone());
            (k, v, Some(produced))
        };
        let v_for_anchor = v.clone();

        let groups = h / kv;
        let scale = (hd as f32).powf(-0.5);
        // Q and K are already RMS-normalized; scaling Q before casting keeps QK
        // safely inside F16 while softmax remains strictly FP32. Keep very short
        // sequences (<= 64, e.g. tiny decode/parity fixtures) in FP32.
        let use_half = amp != AmpPrecision::F32 && t > 64;
        let ctx = if crate::kernels::is_cube_device(&q.device()) && hd == 64 {
            let flash_amp = if use_half { amp } else { AmpPrecision::F32 };
            crate::kernels_flash::flash_gqa_cube(q, k, v, &layout.doc_i32, flash_amp)
        } else if t <= q_chunk {
            // Preserve the short-sequence GQA broadcast over the group axis.
            let q = q.reshape([b, kv, groups, t, hd]);
            let k = k.unsqueeze_dim::<5>(2);
            let v = v.unsqueeze_dim::<5>(2);
            let bias = layout.attn_bias.clone().unsqueeze_dim::<5>(2);
            let scores = if use_half {
                let op = amp.operand();
                (q * scale)
                    .cast(op)
                    .matmul(k.swap_dims(3, 4).cast(op))
                    .cast(burn::tensor::FloatDType::F32)
            } else {
                q.matmul(k.swap_dims(3, 4)) * scale
            };
            let probs = softmax(scores + bias, 4);
            let out = if use_half {
                let op = amp.operand();
                probs
                    .cast(op)
                    .matmul(v.cast(op))
                    .cast(burn::tensor::FloatDType::F32)
            } else {
                probs.matmul(v)
            };
            out.reshape([b, h, t, hd])
        } else {
            // Fold consecutive query heads into rows of each KV head. The bias
            // still masks future keys within this block and earlier documents.
            let mut blocks = Vec::with_capacity(t.div_ceil(q_chunk));
            for start in (0..t).step_by(q_chunk) {
                let end = (start + q_chunk).min(t);
                let len = end - start;
                let q_blk = q.clone().slice([0..b, 0..h, start..end, 0..hd]).reshape([
                    b,
                    kv,
                    groups * len,
                    hd,
                ]);
                let k_blk = k.clone().slice([0..b, 0..kv, 0..end, 0..hd]);
                let v_blk = v.clone().slice([0..b, 0..kv, 0..end, 0..hd]);
                let bias = layout
                    .attn_bias
                    .clone()
                    .slice([0..b, 0..1, start..end, 0..end]);
                let scores = if use_half {
                    let op = amp.operand();
                    (q_blk * scale)
                        .cast(op)
                        .matmul(k_blk.swap_dims(2, 3).cast(op))
                        .cast(burn::tensor::FloatDType::F32)
                        .reshape([b, h, len, end])
                } else {
                    (q_blk.matmul(k_blk.swap_dims(2, 3)) * scale).reshape([b, h, len, end])
                };
                let probs = softmax(scores + bias, 3).reshape([b, kv, groups * len, end]);
                let blk_out = if use_half {
                    let op = amp.operand();
                    probs
                        .cast(op)
                        .matmul(v_blk.cast(op))
                        .cast(burn::tensor::FloatDType::F32)
                } else {
                    probs.matmul(v_blk)
                };
                blocks.push(blk_out.reshape([b, h, len, hd]));
            }
            Tensor::cat(blocks, 2)
        };
        let mut ctx_h = ctx.swap_dims(1, 2); // [B, T, H, hd]
        if let Some(og) = &self.output_gate {
            let g = sigmoid(og.forward_3d(z, amp)).unsqueeze_dim::<4>(3); // [B, T, H, 1]
            ctx_h = ctx_h * g;
        }
        let att_out = self.out.forward_3d(ctx_h.reshape([b, t, d]), amp);
        (att_out, v_for_anchor, produced_kv)
    }

    /// Zero-transpose native BSHD (`[B, T, H, 64]`) attention path for CubeCL GPU (`head_dim == 64`).
    /// Keeps `q`, `k`, `v`, `value_anchors`, and `ctx_h` contiguous in `[B, T, *, 64]` end-to-end,
    /// eliminating all 8 `swap_dims` + `into_contiguous` copies per layer across forward and backward.
    pub(crate) fn forward_bshd(
        &self,
        z: Tensor<3>,
        layout: &DocumentLayout,
        value_anchors: &[Tensor<4>],
        depth_route: Option<&DepthRoute>,
        amp: AmpPrecision,
    ) -> (Tensor<3>, Tensor<4>) {
        let (out, v, _) =
            self.forward_bshd_with_shared(z, layout, value_anchors, depth_route, amp, None);
        (out, v)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_bshd_with_shared(
        &self,
        z: Tensor<3>,
        layout: &DocumentLayout,
        value_anchors: &[Tensor<4>],
        depth_route: Option<&DepthRoute>,
        amp: AmpPrecision,
        shared_kv: Option<&(Tensor<4>, Tensor<4>)>,
    ) -> (Tensor<3>, Tensor<4>, Option<(Tensor<4>, Tensor<4>)>) {
        if self.is_deltanet() {
            let (out, v) = self.forward_deltanet(z, layout, value_anchors, depth_route, amp, true);
            return (out, v, None);
        }
        let [b, t, d] = z.dims();
        let h = self.n_heads;
        let kv = self.n_kv;
        let hd = self.head_dim;
        debug_assert_eq!(hd, 64);

        let q = self.q.forward_3d(z.clone(), amp).reshape([b, t, h, hd]);
        let q = apply_split_half_prope_bshd(
            rms_norm_4d_zc(&self.qn, q, self.zero_centered_rms),
            layout,
        ); // [B, T, H, 64]

        let (k, v, produced_kv) = if let Some((dk, dv)) = shared_kv {
            (dk.clone(), dv.clone(), None)
        } else {
            let kv_all = self.kv.forward_3d(z.clone(), amp);
            let kv_w = kv * hd;
            let k = kv_all
                .clone()
                .slice([0..b, 0..t, 0..kv_w])
                .reshape([b, t, kv, hd]);
            let mut v = kv_all
                .slice([0..b, 0..t, kv_w..(2 * kv_w)])
                .reshape([b, t, kv, hd]);
            let k = apply_split_half_prope_bshd(
                rms_norm_4d_zc(&self.kn, k, self.zero_centered_rms),
                layout,
            ); // [B, T, KV, 64]
            if !value_anchors.is_empty()
                && let Some(route) = depth_route
            {
                v = route.mix_values_multi_bshd(v, value_anchors);
            }
            let produced = (k.clone(), v.clone());
            (k, v, Some(produced))
        };
        let v_for_anchor = v.clone();

        let use_half = amp != AmpPrecision::F32 && t > 64;
        let flash_amp = if use_half { amp } else { AmpPrecision::F32 };
        let mut ctx_h =
            crate::kernels_flash::flash_gqa_bshd_cube(q, k, v, &layout.doc_i32, flash_amp); // [B, T, H, 64]
        if let Some(og) = &self.output_gate {
            let g = sigmoid(og.forward_3d(z, amp)).unsqueeze_dim::<4>(3); // [B, T, H, 1]
            ctx_h = ctx_h * g;
        }
        let att_out = self.out.forward_3d(ctx_h.reshape([b, t, d]), amp);
        (att_out, v_for_anchor, produced_kv)
    }

    /// Paper 05/13 Grouped Gated DeltaNet / Channel-Wise KDA sequence mixer (native BSHD, exact
    /// multi-BOS reset, L2-normalized Q/K, V4 multi-anchor value publishing before state update).
    fn forward_deltanet(
        &self,
        z: Tensor<3>,
        layout: &DocumentLayout,
        value_anchors: &[Tensor<4>],
        depth_route: Option<&DepthRoute>,
        amp: AmpPrecision,
        bshd_anchors: bool,
    ) -> (Tensor<3>, Tensor<4>) {
        let [b, t, d] = z.dims();
        let h = self.n_heads;
        let kv = self.n_kv;
        let hd = self.head_dim;

        let q = silu(rms_norm_4d_zc(
            &self.qn,
            self.q.forward_3d(z.clone(), amp).reshape([b, t, h, hd]),
            self.zero_centered_rms,
        ));
        let q_norm = q.clone().powf_scalar(2.0).sum_dim(3).sqrt().clamp_min(1e-6);
        let q = q / q_norm;

        let kv_all = self.kv.forward_3d(z.clone(), amp);
        let kv_w = kv * hd;
        let k = silu(rms_norm_4d_zc(
            &self.kn,
            kv_all
                .clone()
                .slice([0..b, 0..t, 0..kv_w])
                .reshape([b, t, kv, hd]),
            self.zero_centered_rms,
        ));
        let k_norm = k.clone().powf_scalar(2.0).sum_dim(3).sqrt().clamp_min(1e-6);
        let k = k / k_norm;

        let mut v = kv_all
            .slice([0..b, 0..t, kv_w..(2 * kv_w)])
            .reshape([b, t, kv, hd]);
        if !value_anchors.is_empty()
            && let Some(route) = depth_route
        {
            if bshd_anchors {
                v = route.mix_values_multi_bshd(v, value_anchors);
            } else {
                v = route
                    .mix_values_multi(v.swap_dims(1, 2), value_anchors)
                    .swap_dims(1, 2);
            }
        }
        let v_for_anchor = if bshd_anchors {
            v.clone()
        } else {
            v.clone().swap_dims(1, 2)
        };

        let w_beta = self.delta_beta.as_ref().expect("delta_beta");
        // ICLR 2025 Gated DeltaNet Theorem 1: beta in (0, 2) allows negative eigenvalues
        // (1 - beta in (-1, 1), Householder reflections) while keeping spectral norm <= alpha < 1.
        // Subtracting ln(3) initializes beta = 2 * sigmoid(-ln(3)) = 0.50 identically to sigmoid(0).
        let beta = sigmoid(w_beta.forward_3d(z.clone(), AmpPrecision::F32) - 3.0f32.ln()) * 2.0;

        let mut ctx_h = if let Some(kda_down) = &self.delta_kda_down {
            let kda_up = self.delta_kda_up.as_ref().expect("delta_kda_up");
            let kda_bias = self
                .delta_kda_bias
                .as_ref()
                .expect("delta_kda_bias")
                .val()
                .reshape([1, 1, kv * hd]);
            let mid = kda_down.forward_3d(z.clone(), AmpPrecision::F32);
            let alpha_flat = sigmoid(kda_up.forward_3d(mid, AmpPrecision::F32) + kda_bias);
            let alpha = alpha_flat.reshape([b, t, kv, hd]);
            crate::kernels_kda::kda_deltanet_bshd_cube(q, k, v, alpha, beta, &layout.doc_i32, amp)
        } else {
            let w_alpha = self.delta_alpha.as_ref().expect("delta_alpha");
            let a_bias = self
                .delta_alpha_bias
                .as_ref()
                .expect("delta_alpha_bias")
                .val()
                .reshape([1, 1, kv]);
            let alpha = sigmoid(w_alpha.forward_3d(z.clone(), AmpPrecision::F32) + a_bias);
            crate::kernels_deltanet::gated_deltanet_bshd_cube(
                q,
                k,
                v,
                alpha,
                beta,
                &layout.doc_i32,
                amp,
            )
        };
        if let Some(og) = &self.output_gate {
            let g = sigmoid(og.forward_3d(z, amp)).unsqueeze_dim::<4>(3);
            ctx_h = ctx_h * g;
        }
        let att_out = self.out.forward_3d(ctx_h.reshape([b, t, d]), amp);
        (att_out, v_for_anchor)
    }
}

#[derive(Module, Debug)]
pub struct Relu2Ffn {
    pub up: AmpLinear,
    pub down: AmpLinear,
    pub bounded_relu2: bool,
}

impl Relu2Ffn {
    pub fn new(d: usize, width: usize, n_layers: usize, device: &Device) -> Self {
        Self::with_down_std(
            d,
            width,
            0.02 / ((2 * n_layers) as f64).sqrt(),
            false,
            device,
        )
    }

    pub fn with_bounded_relu2(mut self, bounded_relu2: bool) -> Self {
        self.bounded_relu2 = bounded_relu2;
        self
    }

    fn with_down_std(
        d: usize,
        width: usize,
        down_std: f64,
        bounded_relu2: bool,
        device: &Device,
    ) -> Self {
        Self {
            up: AmpLinear::new_uniform(d, width, false, device),
            down: AmpLinear::new(width, d, down_std, false, device),
            bounded_relu2,
        }
    }

    pub fn forward(&self, z: Tensor<3>, amp: impl Into<AmpPrecision>) -> Tensor<3> {
        let amp = amp.into();
        if crate::kernels::is_cube_device(&z.device()) && amp != AmpPrecision::F32 {
            let [b, t, c] = z.dims();
            let [_, out_dim] = self.down.weight.dims();
            let h_amp = self.up.forward_2d_reduced(z.reshape([b * t, c]), amp);
            let (scale, clamp_max, out_scale) = if self.bounded_relu2 {
                (1.0f32, 16.0f32, 1.0f32)
            } else if amp == AmpPrecision::F16 {
                (0.25f32, 0.0f32, 16.0f32)
            } else {
                (1.0f32, 0.0f32, 1.0f32)
            };
            let act_amp = crate::kernels::relu2_amp_cube(h_amp, scale, clamp_max);
            let y = self
                .down
                .forward_2d_from_reduced(act_amp, amp)
                .reshape([b, t, out_dim]);
            return if out_scale != 1.0f32 {
                y * out_scale
            } else {
                y
            };
        }
        let h = self.up.forward_3d(z, amp);
        if self.bounded_relu2 {
            // Bounded ReLU^2: min(relu(h), 16)^2 in [0, 256] fits directly in F16/BF16
            // without prescaling and eliminates outlier activations for Q4_0.
            let u = relu(h).clamp_max(16.0);
            let u2 = u.clone() * u;
            return self.down.forward_3d(u2, amp);
        }
        let u = relu(h);
        if amp != AmpPrecision::F32 {
            // Prescale by 1/4 before squaring (total 1/16) so ReLU^2 fits safely
            // in F16 up to u = 1023 while unlocking half-precision WMMA on down.
            let u_s = u * 0.25;
            let u2_s = u_s.clone() * u_s;
            self.down.forward_3d(u2_s, amp) * 16.0
        } else {
            let u2 = u.clone() * u;
            self.down.forward_3d(u2, AmpPrecision::F32)
        }
    }
}

#[derive(Module, Debug)]
pub struct KoraBlock {
    pub pre: RmsNorm,
    pub post: RmsNorm,
    pub hc0: Option<Mhc2>,
    pub hc1: Option<Mhc2>,
    pub canon0: Option<CanonConv>,
    pub canon1: Option<CanonConv>,
    pub attn: KoraAttention,
    pub ffn: Relu2Ffn,
    pub experts: Option<RoutedExperts>,
    pub zero_centered_rms: bool,
}

impl KoraBlock {
    fn down_std(cfg: &KoraConfig, width: usize, routed: bool) -> f64 {
        let base = 0.02 / ((2 * cfg.layers) as f64).sqrt();
        if !(cfg.vstack && cfg.is_arena_v3()) {
            return base;
        }
        // Arena V1 keeps the original active width as the variance reference.
        // Both selected experts contribute 288 units each on routed layers.
        let ratio = if routed {
            (288.0 + 576.0) / (width as f64 + 576.0)
        } else {
            576.0 / width as f64
        };
        base * ratio.sqrt()
    }

    pub fn new(cfg: &KoraConfig, layer_idx: usize, device: &Device) -> Self {
        let routed = cfg.is_routed(layer_idx);
        let width = cfg.block_ff_width(layer_idx);
        let use_kora = cfg.arch != ArchMode::Dense;
        let std = Self::down_std(cfg, width, routed);
        let ffn = Relu2Ffn::with_down_std(cfg.d, width, std, cfg.bounded_relu2, device);
        let experts = routed.then(|| RoutedExperts::with_down_std(cfg, std, device));
        Self {
            pre: init_rms_norm(cfg.d, cfg.zero_centered_rms, device),
            post: init_rms_norm(cfg.post_width(layer_idx), cfg.zero_centered_rms, device),
            hc0: use_kora.then(|| Mhc2::new_with_ortho(cfg.d, cfg.mhc_ortho, device)),
            hc1: use_kora.then(|| Mhc2::new_with_ortho(cfg.d, cfg.mhc_ortho, device)),
            canon0: use_kora.then(|| CanonConv::new(cfg.d, device)),
            canon1: use_kora.then(|| CanonConv::new(cfg.d, device)),
            attn: KoraAttention::new_layer(cfg, layer_idx, device),
            ffn,
            experts,
            zero_centered_rms: cfg.zero_centered_rms,
        }
    }

    pub(crate) fn post_norm(&self, x: Tensor<3>) -> Tensor<3> {
        let d = x.dims()[2];
        let trained = self.post.gamma.dims()[0];
        if trained == d {
            return rms_norm_3d_zc(&self.post, x, self.zero_centered_rms);
        }
        let tail = Tensor::<1>::ones([d - trained], &x.device());
        let front = if self.zero_centered_rms {
            self.post.gamma.val() + 1.0
        } else {
            self.post.gamma.val()
        };
        let gamma = Tensor::cat(vec![front, tail], 0);
        rms_norm_unit_3d(x) * gamma.reshape([1, 1, d])
    }

    pub fn forward_dense(
        &self,
        mut x: Tensor<3>,
        layout: &DocumentLayout,
        amp: impl Into<AmpPrecision>,
    ) -> Tensor<3> {
        let amp = amp.into();
        let z_a = rms_norm_3d_zc(&self.pre, x.clone(), self.zero_centered_rms);
        let (a_out, _) =
            if crate::kernels::is_cube_device(&z_a.device()) && self.attn.head_dim == 64 {
                self.attn.forward_bshd(z_a, layout, &[], None, amp)
            } else {
                self.attn.forward(z_a, layout, &[], None, amp)
            };
        x = x + a_out;
        let z_f = self.post_norm(x.clone());
        x + self.ffn.forward(z_f, amp)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_kora(
        &self,
        s0: Tensor<3>,
        s1: Tensor<3>,
        layout: &DocumentLayout,
        value_anchors: &[Tensor<4>],
        depth_route: Option<&DepthRoute>,
        moe_load: Option<&crate::moe::MoeLoadState>,
        amp: impl Into<AmpPrecision>,
    ) -> (Tensor<3>, Tensor<3>, Tensor<4>, Option<Tensor<1>>) {
        let (s0, s1, v, c, _) = self.forward_kora_with_shared(
            s0,
            s1,
            layout,
            value_anchors,
            depth_route,
            moe_load,
            amp.into(),
            None,
        );
        (s0, s1, v, c)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn forward_kora_with_shared(
        &self,
        s0: Tensor<3>,
        s1: Tensor<3>,
        layout: &DocumentLayout,
        value_anchors: &[Tensor<4>],
        depth_route: Option<&DepthRoute>,
        moe_load: Option<&crate::moe::MoeLoadState>,
        amp: AmpPrecision,
        shared_kv: Option<&(Tensor<4>, Tensor<4>)>,
    ) -> (
        Tensor<3>,
        Tensor<3>,
        Tensor<4>,
        Option<Tensor<1>>,
        Option<(Tensor<4>, Tensor<4>)>,
    ) {
        let hc0 = self.hc0.as_ref().expect("hc0");
        let (h_a, ctrl0) = hc0.read_fused(&s0, &s1);
        let pre_h = rms_norm_3d_zc(&self.pre, h_a, self.zero_centered_rms);
        let z_a = self.canon0.as_ref().expect("canon0").forward(pre_h, layout);
        let (att_out, v_out, produced_kv) =
            self.attn
                .forward_with_shared(z_a, layout, value_anchors, depth_route, amp, shared_kv);
        let (s0, s1) = hc0.write_fused(s0, s1, ctrl0, att_out);

        let hc1 = self.hc1.as_ref().expect("hc1");
        let (h_f, ctrl1) = hc1.read_fused(&s0, &s1);
        let post_h = self.post_norm(h_f);
        let z_f = self
            .canon1
            .as_ref()
            .expect("canon1")
            .forward(post_h, layout);

        let mut delta = self.ffn.forward(z_f.clone(), amp);
        let counts = if let (Some(exp), Some(load)) = (&self.experts, moe_load) {
            let (routed, c) = exp.forward(z_f, load, layout, amp);
            delta = delta + routed;
            Some(c)
        } else {
            None
        };
        let (s0, s1) = hc1.write_fused(s0, s1, ctrl1, delta);
        (s0, s1, v_out, counts, produced_kv)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn forward_kora_packed_with_shared(
        &self,
        streams: Tensor<4>,
        layout: &DocumentLayout,
        value_anchors: &[Tensor<4>],
        depth_route: Option<&DepthRoute>,
        moe_load: Option<&crate::moe::MoeLoadState>,
        amp: AmpPrecision,
        shared_kv: Option<&(Tensor<4>, Tensor<4>)>,
    ) -> (
        Tensor<4>,
        Tensor<4>,
        Option<Tensor<1>>,
        Option<(Tensor<4>, Tensor<4>)>,
    ) {
        let hc0 = self.hc0.as_ref().expect("hc0");
        let (h_a, ctrl0) = hc0.read_packed_cube(streams.clone());
        let pre_h = rms_norm_3d_zc(&self.pre, h_a, self.zero_centered_rms);
        let z_a = self.canon0.as_ref().expect("canon0").forward(pre_h, layout);
        let (att_out, v_out, produced_kv) = if crate::kernels::is_cube_device(&z_a.device())
            && self.attn.head_dim == 64
        {
            self.attn.forward_bshd_with_shared(
                z_a,
                layout,
                value_anchors,
                depth_route,
                amp,
                shared_kv,
            )
        } else {
            self.attn
                .forward_with_shared(z_a, layout, value_anchors, depth_route, amp, shared_kv)
        };
        let streams = hc0.write_packed_cube(streams, ctrl0, att_out);

        let hc1 = self.hc1.as_ref().expect("hc1");
        let (h_f, ctrl1) = hc1.read_packed_cube(streams.clone());
        let post_h = self.post_norm(h_f);
        let z_f = self
            .canon1
            .as_ref()
            .expect("canon1")
            .forward(post_h, layout);

        let mut delta = self.ffn.forward(z_f.clone(), amp);
        let counts = if let (Some(exp), Some(load)) = (&self.experts, moe_load) {
            let (routed, c) = exp.forward(z_f, load, layout, amp);
            delta = delta + routed;
            Some(c)
        } else {
            None
        };
        let streams = hc1.write_packed_cube(streams, ctrl1, delta);
        (streams, v_out, counts, produced_kv)
    }
}

#[derive(Default)]
pub(crate) struct ExitStats {
    pub depth: Option<Tensor<1>>,
    pub kl: Option<Tensor<1>>,
}

impl ExitStats {
    pub fn add_penalty(&self, loss: Tensor<1>, beta: f32) -> Tensor<1> {
        match &self.kl {
            Some(kl) => loss + kl.clone() * beta,
            None => loss,
        }
    }
}

pub struct ForwardInfo {
    pub adaptive_expected_depth: Option<Tensor<1>>,
    /// Unweighted KL in nats, averaged over valid targets.
    pub adaptive_kl_loss: Option<Tensor<1>>,
    pub mix_nll: Tensor<1>,
    pub base_nll: Tensor<1>,
    pub sigreg_loss: Tensor<1>,
    pub moe_counts: Vec<Tensor<1>>,
    pub sem_counts: Vec<(Tensor<2>, Tensor<2>)>,
    pub sem_gate_valid_sums: Vec<Tensor<1>>,
}

fn e2_inputs(
    queries: Tensor<3>,
    layout: &DocumentLayout,
    input_only_bos: bool,
) -> (Tensor<3>, Tensor<1>) {
    let rows = layout.batch * layout.seq_len;
    let mask = layout.valid_e2_f.clone();
    if !input_only_bos {
        // The 510M policy requires both a valid target and a non-BOS input,
        // including for custom full vocabularies with a trailing BOS.
        return (queries, (mask * layout.valid_f.clone()).reshape([rows]));
    }

    // scale_fast.py _SIGRegStager.evaluate uses offset zero without step_seed.
    // The feature API has no microbatch seed for the rotating training offset.
    const STRIDE: usize = 6;
    let mask = mask.reshape([rows]);
    if rows < STRIDE * 64 {
        return (queries, mask);
    }
    let step = Slice::new(0, Some(rows as isize), STRIDE as isize);
    let q_sub = queries.slice([Slice::full(), step, Slice::full()]);
    (q_sub, mask.slice([step]))
}

pub(crate) fn unpack_streams(streams: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
    let [b, t, _, d] = streams.dims();
    let s0 = streams
        .clone()
        .slice([0..b, 0..t, 0..1, 0..d])
        .reshape([b, t, d]);
    let s1 = streams.slice([0..b, 0..t, 1..2, 0..d]).reshape([b, t, d]);
    (s0, s1)
}

/// Complete Kora v3.0 model in Burn 0.22.1.
#[derive(Module, Debug)]
pub struct KoraModel {
    pub emb: Param<Tensor<2>>, // Tied [V, d]
    pub layers: Vec<KoraBlock>,
    pub depth: Vec<DepthRoute>, // indices 1..layers (for Full & Trunk)
    pub memory: Option<SkipHashEngram>, // Full only
    pub bank: Option<SharedSemBank>, // Full only
    pub semantic: Vec<SemanticReader>, // Full only (aligned to `cfg.readers`)
    pub backout_lam: Option<Param<Tensor<1>>>, // [3]
    pub backout_beta: Option<Param<Tensor<1>>>, // [1]
    pub ouro_halt: Option<OuroHaltHead>,
    pub adaptive_prior_beta: f32,
    pub adaptive_prior_tau: f32,
    pub adaptive_exit_threshold: f32,
    pub loop_embed: Option<Param<Tensor<1>>>, // [d] Paper 09 iso-stored Kora-Loop pass-2 cue
    pub final_norm: RmsNorm,
    pub pointer: Option<DualCopyDoc>, // Full only
    // Non-parameter static structural metadata:
    pub arch_code: usize, // 0=Full, 1=Trunk, 2=Dense
    pub d_model: usize,
    pub vocab: usize,
    pub output_vocab: usize,
    pub depth_stride: usize,
    pub static_layers: Vec<usize>,
    pub readers: Vec<usize>,
    pub sem_key: usize,
    pub base_anchor: f32,
    pub z_loss: f32,
    pub dense_layers: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_width: usize,
    pub vstack: bool,
    pub loop_passes: usize,
    pub shared_global_kv: bool,
    pub zero_centered_rms: bool,
    #[module(skip)]
    heldout_precision: Option<AmpPrecision>,
}

impl KoraModel {
    pub fn new(cfg: &KoraConfig, device: &Device) -> Self {
        cfg.validate();
        let emb = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        }
        .init([cfg.vocab, cfg.d], device);
        let layers = (0..cfg.layers)
            .map(|i| KoraBlock::new(cfg, i, device))
            .collect();
        let v4_anchors: Vec<usize> = (0..cfg.layers).step_by(cfg.depth_stride).take(3).collect();
        let depth = if cfg.arch != ArchMode::Dense {
            (1..cfg.layers)
                .map(|layer_idx| {
                    let n_a = v4_anchors.iter().filter(|&&a| a < layer_idx).count().max(1);
                    DepthRoute::new_with_v4(cfg.d, cfg.kv, n_a, cfg.vstack, device)
                })
                .collect()
        } else {
            Vec::new()
        };
        let is_full = cfg.arch == ArchMode::Full;
        let memory = is_full.then(|| SkipHashEngram::new(cfg, device));
        let use_sembank = is_full && !cfg.no_sembank;
        let bank = use_sembank.then(|| SharedSemBank::new(cfg, device));
        let semantic = if use_sembank {
            cfg.readers
                .iter()
                .map(|_| SemanticReader::new(cfg, device))
                .collect()
        } else {
            Vec::new()
        };
        let backout_lam = (cfg.arch != ArchMode::Dense && cfg.anchors().len() >= 4)
            .then(|| Initializer::Zeros.init([3], device));
        let backout_beta = (cfg.arch != ArchMode::Dense)
            .then(|| Initializer::Constant { value: 0.6 }.init([1], device));
        let loop_embed = (cfg.arch != ArchMode::Dense && cfg.loop_core)
            .then(|| Initializer::Zeros.init([cfg.d], device));
        let final_norm = init_rms_norm(cfg.d, cfg.zero_centered_rms, device);
        let pointer = is_full.then(|| DualCopyDoc::new(cfg, device));

        let arch_code = match cfg.arch {
            ArchMode::Full => 0,
            ArchMode::Trunk => 1,
            ArchMode::Dense => 2,
        };

        Self {
            emb,
            layers,
            depth,
            memory,
            bank,
            semantic,
            backout_lam,
            backout_beta,
            ouro_halt: cfg.adaptive_loop.then(|| OuroHaltHead::new(cfg.d, device)),
            adaptive_prior_beta: cfg.adaptive_prior_beta,
            adaptive_prior_tau: cfg.adaptive_prior_tau,
            adaptive_exit_threshold: cfg.adaptive_exit_threshold,
            loop_embed,
            final_norm,
            pointer,
            arch_code,
            d_model: cfg.d,
            vocab: cfg.vocab,
            output_vocab: cfg.output_vocab,
            depth_stride: cfg.depth_stride,
            static_layers: cfg.static_layers.clone(),
            readers: cfg.readers.clone(),
            sem_key: cfg.sem_key,
            base_anchor: cfg.base_anchor,
            z_loss: cfg.z_loss,
            dense_layers: cfg.dense_layers,
            experts: cfg.experts,
            top_k: cfg.top_k,
            expert_width: cfg.expert_width,
            vstack: cfg.vstack,
            loop_passes: if cfg.loop_core {
                cfg.loop_passes.max(2)
            } else {
                1
            },
            shared_global_kv: cfg.shared_global_kv,
            zero_centered_rms: cfg.zero_centered_rms,
            heldout_precision: None,
        }
    }

    /// Paper 15 Option A2 shared global KV donor index for physical layer `layer_idx`.
    pub fn global_kv_owner(&self, layer_idx: usize) -> Option<usize> {
        if !self.shared_global_kv || self.layers[layer_idx].attn.is_deltanet() {
            return None;
        }
        let mut globals = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, b)| (!b.attn.is_deltanet()).then_some(i));
        let first = globals.next()?;
        let second = globals.next().unwrap_or(first);
        if layer_idx <= second {
            Some(layer_idx)
        } else {
            Some(second)
        }
    }

    pub fn arch_mode(&self) -> ArchMode {
        match self.arch_code {
            0 => ArchMode::Full,
            1 => ArchMode::Trunk,
            _ => ArchMode::Dense,
        }
    }

    /// The legacy held-out API passes a boolean to the trunk and pointer
    /// separately. Bind BF16 to just this snapshot and leave the tied-head
    /// scorer in FP32. The ordinary F32 and F16 paths need no extra clone.
    pub(crate) fn for_heldout(&self, amp: AmpPrecision) -> (Cow<'_, Self>, bool) {
        if amp != AmpPrecision::Bf16 {
            return (Cow::Borrowed(self), amp == AmpPrecision::F16);
        }
        let mut snapshot = self.valid();
        snapshot.heldout_precision = Some(amp);
        if let Some(ptr) = &mut snapshot.pointer {
            ptr.heldout_precision = Some(amp);
        }
        (Cow::Owned(snapshot), false)
    }

    /// Mix core exits before the shared tail and the single language-model head.
    pub(crate) fn mix_exits(
        &self,
        candidates: Vec<Tensor<4>>,
        layout: &DocumentLayout,
    ) -> (Tensor<4>, ExitStats) {
        let halts = self.exit_hazards(&candidates);
        self.mix_with_hazards(candidates, &halts, layout)
    }

    pub(crate) fn exit_hazards(&self, candidates: &[Tensor<4>]) -> Vec<Tensor<2>> {
        let head = self.ouro_halt.as_ref().expect("adaptive head");
        assert_eq!(candidates.len(), self.loop_passes);
        candidates[..candidates.len() - 1]
            .iter()
            .map(|x| {
                let (s0, s1) = unpack_streams(x.clone());
                head.halt_prob(&s0, &s1)
            })
            .collect()
    }

    pub(crate) fn mix_with_hazards(
        &self,
        candidates: Vec<Tensor<4>>,
        halts: &[Tensor<2>],
        layout: &DocumentLayout,
    ) -> (Tensor<4>, ExitStats) {
        assert_eq!(candidates.len(), halts.len() + 1);
        let dist = compute_exit_distribution(halts, &layout.valid_f, self.adaptive_prior_tau);
        let mixed = candidates
            .into_iter()
            .zip(dist.probs)
            .map(|(x, q)| x * q.reshape([layout.batch, layout.seq_len, 1, 1]))
            .reduce(|a, b| a + b)
            .expect("loop exits");
        (
            mixed,
            ExitStats {
                depth: Some(dist.expected_depth),
                kl: Some(dist.kl_to_prior),
            },
        )
    }

    /// Shared by the full graph, the untracked sweep and per-layer replay.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn prepare_packed(
        &self,
        i: usize,
        mut streams: Tensor<4>,
        layout: &DocumentLayout,
        loads: &KoraLoadStates,
        anchors: &mut Vec<Tensor<3>>,
        cached_anchor_stack: &mut Option<Tensor<4>>,
        static_mem: Option<&Tensor<3>>,
        rho_tab: Option<&Tensor<1>>,
        norm_bank: Option<&NormalizedSemBank>,
        collect_sem: bool,
        amp: AmpPrecision,
    ) -> (
        Tensor<4>,
        Option<Tensor<3>>,
        Option<((Tensor<2>, Tensor<2>), Tensor<1>, Option<Tensor<3>>)>,
    ) {
        let depth_route = (i > 0).then(|| &self.depth[i - 1]);
        let mut reader = None;
        let static_site = self
            .memory
            .as_ref()
            .and_then(|_| self.static_layers.iter().position(|&l| l == i));
        let sem_site = self
            .bank
            .as_ref()
            .and_then(|_| self.readers.iter().position(|&l| l == i));
        let needs_base_h = (!self.vstack)
            && ((static_site.is_some() && rho_tab.is_none())
                || sem_site.is_some_and(|r| self.semantic[r].v2.is_none()));

        let mut before_opt: Option<Tensor<3>> = None;
        let mut h_opt: Option<Tensor<3>> = None;
        let mut touched = false;

        let new_anchor = if i.is_multiple_of(self.depth_stride) {
            let before = crate::kernels::streams_blend_cube(streams.clone(), 0.6, 0.4);
            let anc = rms_norm_unit_3d(before.clone());
            before_opt = Some(before);
            Some(anc)
        } else {
            None
        };

        let anchor = new_anchor.clone();
        if !self.vstack
            && let Some(anc) = &new_anchor
        {
            anchors.push(anc.clone());
            *cached_anchor_stack = None;
        }

        if let Some(route) = depth_route {
            let stacked =
                cached_anchor_stack.get_or_insert_with(|| Tensor::stack(anchors.clone(), 2));
            if !needs_base_h && anchors.len() <= 8 {
                streams = route.route_streams_packed_cube(streams, stacked);
            } else {
                let before = before_opt.get_or_insert_with(|| {
                    crate::kernels::streams_blend_cube(streams.clone(), 0.6, 0.4)
                });
                let routed = route.route_hidden_stacked(before.clone(), stacked);
                if self.vstack {
                    streams =
                        crate::kernels::streams_add_both_cube(streams, routed - before.clone());
                } else {
                    h_opt = Some(routed);
                    touched = true;
                }
            }
        }

        // V4 non-self DepthRoute: append new anchor AFTER routing at layer i > 0.
        if self.vstack
            && let Some(anc) = new_anchor
        {
            anchors.push(anc);
            *cached_anchor_stack = None;
        }

        if let (Some(mem_mod), Some(mem_feat), Some(site)) = (&self.memory, static_mem, static_site)
        {
            if let Some(rho_tab) = rho_tab {
                let h = crate::kernels::streams_blend_cube(streams.clone(), 0.6, 0.4);
                let (us0, us1) = unpack_streams(streams);
                let (ns0, ns1) = mem_mod.inject_streams_v3_cached_amp(
                    us0,
                    us1,
                    &h,
                    mem_feat,
                    site,
                    rho_tab.clone(),
                    amp,
                );
                streams = Tensor::stack(vec![ns0, ns1], 2);
            } else {
                let before = before_opt.get_or_insert_with(|| {
                    crate::kernels::streams_blend_cube(streams.clone(), 0.6, 0.4)
                });
                let h_in = h_opt.take().unwrap_or_else(|| before.clone());
                h_opt = Some(mem_mod.inject(h_in, mem_feat, site, amp));
                touched = true;
            }
        }

        if let (Some(bank), Some(keys), Some(r_idx)) = (&self.bank, norm_bank, sem_site) {
            let sr = &self.semantic[r_idx];
            let h_in = if sr.v2.is_some() {
                crate::kernels::streams_blend_cube(streams.clone(), 0.6, 0.4)
            } else {
                let before = before_opt.get_or_insert_with(|| {
                    crate::kernels::streams_blend_cube(streams.clone(), 0.6, 0.4)
                });
                h_opt.take().unwrap_or_else(|| before.clone())
            };
            let out = sr.forward_with_normalized_keys(
                h_in,
                bank,
                keys,
                &loads.sem[r_idx],
                layout,
                collect_sem,
                amp,
            );
            reader = Some((
                (out.counts_i, out.counts_j),
                out.gate_valid_sum,
                out.sig_query,
            ));
            if let Some(v2) = &sr.v2 {
                let (us0, us1) = unpack_streams(streams);
                let (ns0, ns1) = v2.write_streams(us0, us1, out.scaled_y.expect("V2 write"));
                streams = Tensor::stack(vec![ns0, ns1], 2);
            } else {
                h_opt = Some(out.h);
                touched = true;
            }
        }

        if touched {
            let h = h_opt.expect("touched implies h_opt");
            let before = before_opt.expect("touched implies before_opt");
            streams = crate::kernels::streams_add_both_cube(streams, h - before);
        }

        (streams, anchor, reader)
    }

    /// Exact forward trunk returning final normalized hidden states `[B, T, d]` plus routing/SIGReg outputs.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_features(
        &self,
        ids: Tensor<2, Int>,
        layout: &DocumentLayout,
        loads: &KoraLoadStates,
        sigreg: Option<&AdaSemReg>,
        e2_lam: f32,
        training: bool,
        amp: impl Into<AmpPrecision>,
    ) -> (
        Tensor<3>,
        Vec<Tensor<1>>,
        Vec<(Tensor<2>, Tensor<2>)>,
        Vec<Tensor<1>>,
        Tensor<1>,
    ) {
        let amp = self.heldout_precision.unwrap_or_else(|| amp.into());
        let (h, moe, sem, gates, reg, _, exits) =
            self.forward_inner(ids, layout, loads, sigreg, e2_lam, training, amp);
        (
            h,
            moe,
            sem,
            gates,
            if training {
                exits.add_penalty(reg, self.adaptive_prior_beta)
            } else {
                reg
            },
        )
    }

    // Both training and KoraFlash taps must use exactly the same stream updates.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn forward_inner(
        &self,
        ids: Tensor<2, Int>,
        layout: &DocumentLayout,
        loads: &KoraLoadStates,
        sigreg: Option<&AdaSemReg>,
        e2_lam: f32,
        training: bool,
        amp: AmpPrecision,
    ) -> (
        Tensor<3>,
        Vec<Tensor<1>>,
        Vec<(Tensor<2>, Tensor<2>)>,
        Vec<Tensor<1>>,
        Tensor<1>,
        Vec<Tensor<3>>,
        ExitStats,
    ) {
        let mut exits = ExitStats::default();
        let [b, t] = ids.dims();
        let d = self.d_model;
        let dev = ids.device();

        let emb_h = gather_embed_2d(self.emb.val(), ids); // [B, T, d]
        if self.arch_mode() == ArchMode::Dense {
            let mut x = emb_h;
            for blk in &self.layers {
                x = blk.forward_dense(x, layout, amp);
            }
            return (
                rms_norm_3d_zc(&self.final_norm, x, self.zero_centered_rms),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Tensor::<1>::zeros([1], &dev),
                Vec::new(),
                exits,
            );
        }

        // Exact Kora mHC2 stream seeding: roll(d/2) * 0.05 -> (emb + delta, emb - delta)
        let half_d = d / 2;
        let rolled = Tensor::cat(
            vec![
                emb_h.clone().slice([0..b, 0..t, half_d..d]),
                emb_h.clone().slice([0..b, 0..t, 0..half_d]),
            ],
            2,
        );
        let delta0 = rolled * 0.05;
        let s0_init = emb_h.clone() + delta0.clone();
        let s1_init = emb_h - delta0;

        let static_mem = self
            .memory
            .as_ref()
            .map(|m| m.lookup(layout, training, &dev));
        let rho_tab = self.memory.as_ref().and_then(SkipHashEngram::v3_table_rms);
        let collect_sem = training && sigreg.is_some() && e2_lam > 0.0 && !self.semantic.is_empty();
        let norm_bank = self.bank.as_ref().map(SharedSemBank::normalize_keys);

        let mut anchors: Vec<Tensor<3>> = Vec::new();
        let mut cached_anchor_stack: Option<Tensor<4>> = None;
        let mut value_anchors: Vec<Tensor<4>> = Vec::new();
        let v4_anchor_layers: Vec<usize> = (0..self.layers.len())
            .step_by(self.depth_stride)
            .take(3)
            .collect();
        let mut moe_counts = Vec::new();
        let mut sem_counts = Vec::new();
        let mut sem_gate_sums = Vec::new();
        let mut sig_queries: Vec<Tensor<3>> = Vec::new();

        let loop_start = self.layers.len() / 4;
        let loop_end = self.layers.len().saturating_sub(loop_start);
        let mut moe_layer_slot: Vec<Option<usize>> = vec![None; self.layers.len()];
        let mut va_len_at_layer: Vec<usize> = vec![0; self.layers.len()];
        let mut shared_kv_banks: HashMap<usize, (Tensor<4>, Tensor<4>)> = HashMap::new();
        let mut moe_idx = 0usize;
        let (s0, s1) = if crate::kernels::is_cube_device(&dev) {
            let mut streams = Tensor::stack(vec![s0_init, s1_init], 2);
            for (i, blk) in self.layers.iter().enumerate() {
                let depth_route = (i > 0).then(|| &self.depth[i - 1]);
                let (prepared, _, reader) = self.prepare_packed(
                    i,
                    streams,
                    layout,
                    loads,
                    &mut anchors,
                    &mut cached_anchor_stack,
                    static_mem.as_ref(),
                    rho_tab.as_ref(),
                    norm_bank.as_ref(),
                    collect_sem,
                    amp,
                );
                streams = prepared;
                if let Some((counts, gate, query)) = reader {
                    sem_counts.push(counts);
                    sem_gate_sums.push(gate);
                    if let Some(sq) = query {
                        sig_queries.push(sq);
                    }
                }

                let m_load = if blk.experts.is_some() {
                    let ml = &loads.moe[moe_idx];
                    moe_layer_slot[i] = Some(moe_idx);
                    moe_idx += 1;
                    Some(ml)
                } else {
                    None
                };

                va_len_at_layer[i] = value_anchors.len();
                let kv_owner = self.global_kv_owner(i);
                let donor_kv = kv_owner
                    .filter(|&owner| owner != i)
                    .and_then(|owner| shared_kv_banks.get(&owner));
                let (n_streams, v_out, mc, produced_kv) = blk.forward_kora_packed_with_shared(
                    streams,
                    layout,
                    &value_anchors,
                    depth_route,
                    m_load,
                    amp,
                    donor_kv,
                );
                if let (Some(owner), Some(kv_pair)) = (kv_owner, produced_kv)
                    && owner == i
                {
                    shared_kv_banks.insert(owner, kv_pair);
                }
                streams = n_streams;
                if i == 0 || (self.vstack && v4_anchor_layers.contains(&i)) {
                    value_anchors.push(v_out);
                }
                if let Some(c) = mc {
                    moe_counts.push(c);
                }
                if let Some(le) = &self.loop_embed
                    && loop_end > loop_start
                    && i + 1 == loop_end
                {
                    let extra_passes = self.loop_passes.saturating_sub(1).max(1);
                    let mut candidates = Vec::new();
                    for pass in 1..=extra_passes {
                        if self.ouro_halt.is_some() {
                            candidates.push(streams.clone());
                        }
                        let cue = (le.val() * (pass as f32))
                            .reshape([1, 1, d])
                            .expand([b, t, d]);
                        streams = crate::kernels::streams_add_both_cube(streams, cue);
                        for (j, &slot_opt) in moe_layer_slot
                            .iter()
                            .enumerate()
                            .take(loop_end)
                            .skip(loop_start)
                        {
                            let m_load2 = slot_opt.map(|slot| &loads.moe[slot]);
                            let va_slice = &value_anchors[..va_len_at_layer[j]];
                            let dr2 = (j > 0).then(|| &self.depth[j - 1]);
                            let loop_donor = self
                                .global_kv_owner(j)
                                .and_then(|owner| shared_kv_banks.get(&owner));
                            let (ns2, _, mc2, _) = self.layers[j].forward_kora_packed_with_shared(
                                streams, layout, va_slice, dr2, m_load2, amp, loop_donor,
                            );
                            streams = ns2;
                            if let (Some(c2), Some(slot)) = (mc2, slot_opt) {
                                moe_counts[slot] = moe_counts[slot].clone() + c2;
                            }
                        }
                    }
                    if self.ouro_halt.is_some() {
                        candidates.push(streams);
                        let (mixed, stats) = self.mix_exits(candidates, layout);
                        exits = stats;
                        streams = mixed;
                    }
                }
            }
            unpack_streams(streams)
        } else {
            let mut s0 = s0_init;
            let mut s1 = s1_init;
            for (i, blk) in self.layers.iter().enumerate() {
                // Exact Kora pre-route read: 0.6*x0 + 0.4*x1
                let before = s0.clone() * 0.6 + s1.clone() * 0.4;
                let mut h = before.clone();
                let mut touched = false;

                let new_anchor = (i % self.depth_stride == 0).then(|| rms_norm_unit_3d(h.clone()));
                if !self.vstack
                    && let Some(anc) = &new_anchor
                {
                    anchors.push(anc.clone());
                    cached_anchor_stack = None;
                }

                let depth_route = if i > 0 {
                    Some(&self.depth[i - 1])
                } else {
                    None
                };
                if let Some(route) = depth_route {
                    let stacked = cached_anchor_stack
                        .get_or_insert_with(|| Tensor::stack(anchors.clone(), 2));
                    h = route.route_hidden_stacked(h, stacked);
                    touched = true;
                }
                // V4 non-self DepthRoute: append new anchor AFTER routing at layer i > 0
                if self.vstack
                    && let Some(anc) = new_anchor
                {
                    anchors.push(anc);
                    cached_anchor_stack = None;
                }

                if self.vstack && touched {
                    let diff = h.clone() - before.clone();
                    s0 = s0 + diff.clone();
                    s1 = s1 + diff;
                    touched = false;
                }

                if let (Some(mem_mod), Some(mem_feat)) = (&self.memory, &static_mem)
                    && let Some(site) = self.static_layers.iter().position(|&l| l == i)
                {
                    if let Some(rho_tab) = &rho_tab {
                        h = s0.clone() * 0.6 + s1.clone() * 0.4;
                        (s0, s1) = mem_mod.inject_streams_v3_cached_amp(
                            s0,
                            s1,
                            &h,
                            mem_feat,
                            site,
                            rho_tab.clone(),
                            amp,
                        );
                    } else {
                        h = mem_mod.inject(h, mem_feat, site, amp);
                        touched = true;
                    }
                }

                if let (Some(bank), Some(keys)) = (&self.bank, &norm_bank)
                    && let Some(r_idx) = self.readers.iter().position(|&l| l == i)
                {
                    let sr = &self.semantic[r_idx];
                    if sr.v2.is_some() {
                        h = s0.clone() * 0.6 + s1.clone() * 0.4;
                    }
                    let out = sr.forward_with_normalized_keys(
                        h,
                        bank,
                        keys,
                        &loads.sem[r_idx],
                        layout,
                        collect_sem,
                        amp,
                    );
                    h = out.h;
                    sem_counts.push((out.counts_i, out.counts_j));
                    sem_gate_sums.push(out.gate_valid_sum);
                    if let Some(sq) = out.sig_query {
                        sig_queries.push(sq);
                    }
                    if let Some(v2) = &sr.v2 {
                        (s0, s1) = v2.write_streams(s0, s1, out.scaled_y.expect("V2 write"));
                    } else {
                        touched = true;
                    }
                }

                if touched {
                    let diff = h - before;
                    s0 = s0 + diff.clone();
                    s1 = s1 + diff;
                }

                let m_load = if blk.experts.is_some() {
                    let ml = &loads.moe[moe_idx];
                    moe_layer_slot[i] = Some(moe_idx);
                    moe_idx += 1;
                    Some(ml)
                } else {
                    None
                };

                va_len_at_layer[i] = value_anchors.len();
                let kv_owner = self.global_kv_owner(i);
                let donor_kv = kv_owner
                    .filter(|&owner| owner != i)
                    .and_then(|owner| shared_kv_banks.get(&owner));
                let (ns0, ns1, v_out, mc, produced_kv) = blk.forward_kora_with_shared(
                    s0,
                    s1,
                    layout,
                    &value_anchors,
                    depth_route,
                    m_load,
                    amp,
                    donor_kv,
                );
                if let (Some(owner), Some(kv_pair)) = (kv_owner, produced_kv)
                    && owner == i
                {
                    shared_kv_banks.insert(owner, kv_pair);
                }
                s0 = ns0;
                s1 = ns1;
                if i == 0 || (self.vstack && v4_anchor_layers.contains(&i)) {
                    value_anchors.push(v_out);
                }
                if let Some(c) = mc {
                    moe_counts.push(c);
                }
                if let Some(le) = &self.loop_embed
                    && loop_end > loop_start
                    && i + 1 == loop_end
                {
                    let extra_passes = self.loop_passes.saturating_sub(1).max(1);
                    let mut candidates = Vec::new();
                    for pass in 1..=extra_passes {
                        if self.ouro_halt.is_some() {
                            candidates.push(Tensor::stack(vec![s0.clone(), s1.clone()], 2));
                        }
                        let cue = (le.val() * (pass as f32)).reshape([1, 1, d]);
                        s0 = s0 + cue.clone();
                        s1 = s1 + cue;
                        for (j, &slot_opt) in moe_layer_slot
                            .iter()
                            .enumerate()
                            .take(loop_end)
                            .skip(loop_start)
                        {
                            let m_load2 = slot_opt.map(|slot| &loads.moe[slot]);
                            let va_slice = &value_anchors[..va_len_at_layer[j]];
                            let dr2 = (j > 0).then(|| &self.depth[j - 1]);
                            let loop_donor = self
                                .global_kv_owner(j)
                                .and_then(|owner| shared_kv_banks.get(&owner));
                            let (ns0_2, ns1_2, _, mc2, _) = self.layers[j]
                                .forward_kora_with_shared(
                                    s0, s1, layout, va_slice, dr2, m_load2, amp, loop_donor,
                                );
                            s0 = ns0_2;
                            s1 = ns1_2;
                            if let (Some(c2), Some(slot)) = (mc2, slot_opt) {
                                moe_counts[slot] = moe_counts[slot].clone() + c2;
                            }
                        }
                    }
                    if self.ouro_halt.is_some() {
                        candidates.push(Tensor::stack(vec![s0, s1], 2));
                        let (mixed, stats) = self.mix_exits(candidates, layout);
                        exits = stats;
                        (s0, s1) = unpack_streams(mixed);
                    }
                }
            }
            (s0, s1)
        };

        // Exact Kora DepthBackout: h = beta*x0 + (1-beta)*x1 - rho * sum_{k=1..4}(lam[k-1] * anchor[k])
        let beta = self
            .backout_beta
            .as_ref()
            .expect("backout_beta")
            .val()
            .reshape([1, 1, 1]);
        let mut h = s0 * beta.clone() + s1 * (beta.neg() + 1.0);
        if let Some(lam_p) = &self.backout_lam
            && anchors.len() >= 4
        {
            let lam = lam_p.val();
            let l0 = lam.clone().slice(0..1).reshape([1, 1, 1]);
            let l1 = lam.clone().slice(1..2).reshape([1, 1, 1]);
            let l2 = lam.slice(2..3).reshape([1, 1, 1]);
            let rho = (h.clone().powf_scalar(2.0).mean_dim(2) + EPS_F32).sqrt();
            let back = anchors[1].clone() * l0 + anchors[2].clone() * l1 + anchors[3].clone() * l2;
            h = h - rho * back;
        }
        let h_final = rms_norm_3d_zc(&self.final_norm, h, self.zero_centered_rms);

        // E2 AdaSemReg auxiliary loss (updates ONLY semantic reader query matrices)
        let reg_loss = if collect_sem && !sig_queries.is_empty() {
            let reg_mod = sigreg.unwrap();
            let (queries, mask_flat) = e2_inputs(
                Tensor::cat(sig_queries, 0),
                layout,
                self.output_vocab < self.vocab,
            );
            let q_cat = queries * (self.sem_key as f32).sqrt();
            let gw = loads.e2_group_weights();
            reg_mod.forward(q_cat, mask_flat, gw, E2_SLICES, 1024) * e2_lam
        } else {
            Tensor::<1>::zeros([1], &dev)
        };

        (
            h_final,
            moe_counts,
            sem_counts,
            sem_gate_sums,
            reg_loss,
            anchors,
            exits,
        )
    }

    /// Return the same normalized trunk states with pre-route taps for KoraFlash.
    pub fn forward_taps(
        &self,
        ids: Tensor<2, Int>,
        layout: &DocumentLayout,
        loads: &KoraLoadStates,
        amp: impl Into<AmpPrecision>,
    ) -> (Tensor<3>, Vec<Tensor<3>>) {
        let (h, _, _, _, _, taps, _) =
            self.forward_inner(ids, layout, loads, None, 0.0, false, amp.into());
        (h, taps.into_iter().map(|a| a.detach()).collect())
    }

    /// Full training/eval forward returning `(total_loss, ForwardInfo)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_loss(
        &self,
        ids: Tensor<2, Int>,
        targets: Tensor<2, Int>,
        targets_cpu: &[u32],
        layout: &DocumentLayout,
        loads: &KoraLoadStates,
        sigreg: Option<&AdaSemReg>,
        e2_lam: f32,
        ce_chunk: usize,
        training: bool,
        amp: impl Into<AmpPrecision>,
    ) -> (Tensor<1>, ForwardInfo) {
        let amp = amp.into();
        let (h, moe_counts, sem_counts, sem_gate_sums, reg_loss, _, exits) = self.forward_inner(
            ids,
            layout,
            loads,
            sigreg,
            e2_lam,
            training,
            self.heldout_precision.unwrap_or(amp),
        );

        let ptr_out = self
            .pointer
            .as_ref()
            .map(|p| p.forward(h.clone(), targets_cpu, layout, training, amp));

        let emb_lm = if self.output_vocab < self.vocab {
            self.emb
                .val()
                .slice([0..self.output_vocab, 0..self.d_model])
        } else {
            self.emb.val()
        };
        // chunked_copy_ce masks input-only BOS and bounds ignored gather indices.
        let z_w = if training { self.z_loss } else { 0.0 };
        let CopyCeMetrics {
            total_loss: ce_loss,
            mix_nll,
            base_nll,
        } = chunked_copy_ce(
            h,
            emb_lm,
            targets,
            ptr_out,
            layout,
            ce_chunk,
            z_w,
            self.base_anchor, // Copy-CE applies the anchor in both train and eval.
            amp,
        );

        let sigreg_detached = reg_loss.clone().detach();
        let mut total = ce_loss + reg_loss;
        if training {
            total = exits.add_penalty(total, self.adaptive_prior_beta);
        }
        (
            total,
            ForwardInfo {
                adaptive_expected_depth: exits.depth.map(Tensor::detach),
                adaptive_kl_loss: exits.kl.map(Tensor::detach),
                mix_nll,
                base_nll,
                sigreg_loss: sigreg_detached,
                moe_counts,
                sem_counts,
                sem_gate_valid_sums: sem_gate_sums,
            },
        )
    }

    /// Exact parameter census matching `Kora510M.census()` (stored, active, inactive).
    pub fn census(&self) -> ParamCensus {
        struct Counter(usize);
        impl ModuleVisitor for Counter {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.0 += param.dims().iter().product::<usize>();
            }
        }
        let mut c = Counter(0);
        self.visit(&mut c);
        let stored = c.0;
        let mut inactive = 0usize;
        for blk in &self.layers {
            if let Some(exp) = &blk.experts {
                let inactive_experts = exp.n_experts - exp.top_k;
                let per_exp = (exp.up.dims()[1] * exp.up.dims()[2])
                    + (exp.down.dims()[1] * exp.down.dims()[2]);
                inactive += inactive_experts * per_exp;
            }
        }
        ParamCensus {
            stored,
            active: stored - inactive,
            inactive,
        }
    }

    /// Classify non-Muon parameters into the 4 ZClip-4 buckets (Vocab, TrunkAdam, Pointer, Memory).
    pub fn zclip4_bucket_map(&self, muon_active: bool) -> HashMap<ParamId, GradBucket> {
        let mut map = HashMap::new();
        map.insert(self.emb.id, GradBucket::Vocab);

        // Helper via ModuleVisitor
        fn add_module<M: Module>(
            m: &M,
            bucket: GradBucket,
            map: &mut HashMap<ParamId, GradBucket>,
        ) {
            struct Add<'a> {
                b: GradBucket,
                m: &'a mut HashMap<ParamId, GradBucket>,
            }
            impl<'a> ModuleVisitor for Add<'a> {
                fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                    self.m.insert(param.id, self.b);
                }
            }
            let mut a = Add { b: bucket, m: map };
            m.visit(&mut a);
        }

        // Memory bucket: SkipHashEngram + SharedSemBank + SemanticReaders
        if let Some(mem) = &self.memory {
            add_module(mem, GradBucket::Memory, &mut map);
        }
        if let Some(bank) = &self.bank {
            add_module(bank, GradBucket::Memory, &mut map);
        }
        for sr in &self.semantic {
            add_module(sr, GradBucket::Memory, &mut map);
        }
        // Pointer bucket: DualCopyDoc
        if let Some(ptr) = &self.pointer {
            add_module(ptr, GradBucket::Pointer, &mut map);
        }
        // TrunkAdam bucket: DepthRoute, Backout, FinalNorm, Norms, MHC2, Canon, Routers
        // (and 2D trunk weights only if Muon is NOT active).
        for dr in &self.depth {
            add_module(dr, GradBucket::TrunkAdam, &mut map);
        }
        if let Some(bl) = &self.backout_lam {
            map.insert(bl.id, GradBucket::TrunkAdam);
        }
        if let Some(bb) = &self.backout_beta {
            map.insert(bb.id, GradBucket::TrunkAdam);
        }
        if let Some(le) = &self.loop_embed {
            map.insert(le.id, GradBucket::TrunkAdam);
        }
        if let Some(head) = &self.ouro_halt {
            add_module(head, GradBucket::TrunkAdam, &mut map);
        }
        add_module(&self.final_norm, GradBucket::TrunkAdam, &mut map);
        for blk in &self.layers {
            add_module(&blk.pre, GradBucket::TrunkAdam, &mut map);
            add_module(&blk.post, GradBucket::TrunkAdam, &mut map);
            if let Some(h0) = &blk.hc0 {
                add_module(h0, GradBucket::TrunkAdam, &mut map);
            }
            if let Some(h1) = &blk.hc1 {
                add_module(h1, GradBucket::TrunkAdam, &mut map);
            }
            if let Some(c0) = &blk.canon0 {
                add_module(c0, GradBucket::TrunkAdam, &mut map);
            }
            if let Some(c1) = &blk.canon1 {
                add_module(c1, GradBucket::TrunkAdam, &mut map);
            }
            add_module(&blk.attn.qn, GradBucket::TrunkAdam, &mut map);
            add_module(&blk.attn.kn, GradBucket::TrunkAdam, &mut map);
            if let Some(da) = &blk.attn.delta_alpha {
                add_module(da, GradBucket::TrunkAdam, &mut map);
            }
            if let Some(db) = &blk.attn.delta_beta {
                add_module(db, GradBucket::TrunkAdam, &mut map);
            }
            if let Some(dab) = &blk.attn.delta_alpha_bias {
                map.insert(dab.id, GradBucket::TrunkAdam);
            }
            if let Some(exp) = &blk.experts {
                add_module(&exp.router, GradBucket::TrunkAdam, &mut map);
                if !muon_active {
                    map.insert(exp.up.id, GradBucket::TrunkAdam);
                    map.insert(exp.down.id, GradBucket::TrunkAdam);
                }
            }
            if !muon_active {
                add_module(&blk.attn.q, GradBucket::TrunkAdam, &mut map);
                add_module(&blk.attn.kv, GradBucket::TrunkAdam, &mut map);
                add_module(&blk.attn.out, GradBucket::TrunkAdam, &mut map);
                if let Some(og) = &blk.attn.output_gate {
                    add_module(og, GradBucket::TrunkAdam, &mut map);
                }
                add_module(&blk.ffn, GradBucket::TrunkAdam, &mut map);
            }
        }
        map
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::RopeTable;
    use burn::tensor::TensorData;

    #[test]
    fn arena_e2_samples_queries_and_masks_together_from_384_rows() {
        let dev = Device::flex().autodiff();
        let mut cfg = KoraConfig::arena_25m(ArchMode::Full, 385);
        for (rows, arena, stride) in [
            (383, true, 1),
            (384, true, 6),
            (385, true, 6),
            (385, false, 1),
        ] {
            cfg.output_vocab = cfg.vocab - usize::from(arena);
            let mut ids = vec![1; rows];
            ids[0] = cfg.bos_id;
            let mut targets = vec![1; rows];
            targets[6] = cfg.bos_id;
            targets[12] = u32::MAX;
            let layout = DocumentLayout::build(
                &ids,
                &targets,
                1,
                rows,
                cfg.bos_id,
                cfg.vocab as u32,
                &RopeTable::new(&cfg),
                &dev,
            );
            let q = Tensor::<1, Int>::arange(0..rows as i64, &dev)
                .float()
                .reshape([1, rows, 1])
                .require_grad();
            let (selected, mask) = e2_inputs(q.clone(), &layout, cfg.output_vocab < cfg.vocab);
            let expected: Vec<_> = (0..rows).step_by(stride).map(|i| i as f32).collect();
            assert_eq!(
                selected.clone().into_data().try_into_vec::<f32>().unwrap(),
                expected
            );
            let grad = q
                .grad(
                    &(selected * mask.reshape([1, expected.len(), 1]))
                        .sum()
                        .backward(),
                )
                .unwrap();
            for (i, dx) in grad
                .into_data()
                .try_into_vec::<f32>()
                .unwrap()
                .into_iter()
                .enumerate()
            {
                let keep = i % stride == 0 && i != 0 && (i != 6 || arena) && i != 12;
                assert_eq!(dx, f32::from(keep), "row {i} of {rows}");
            }
        }
    }

    #[test]
    fn causal_blocks_match_full_gqa_and_gradients_across_documents() {
        let device = Device::flex().autodiff().gradient_checkpointing();
        device.seed(4829);
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        cfg.context = 512;
        cfg.heads = 4;
        cfg.kv = 2;
        cfg.d = 16;
        let rope = RopeTable::new(&cfg);
        for t in [300, 512] {
            let attn = KoraAttention::new(&cfg, &device);
            let mut ids = vec![1; 2 * t];
            // One document spans the block edge, another starts exactly there.
            for pos in [0, 91, 273, t, t + 127, t + 256] {
                ids[pos] = cfg.bos_id;
            }
            let layout = DocumentLayout::build(
                &ids,
                &ids,
                2,
                t,
                cfg.bos_id,
                cfg.vocab as u32,
                &rope,
                &device,
            );
            let data = (0..2 * t * cfg.d)
                .map(|i| (i as f32 * 0.173).sin())
                .collect();
            let x = Tensor::<3>::from_data(TensorData::new(data, [2, t, cfg.d]), &device)
                .require_grad();
            let backward =
                |y: &Tensor<3>| ((y.clone() * x.clone().detach()).sum() / t as f32).backward();
            let (actual, _) = attn.forward(x.clone(), &layout, &[], None, AmpPrecision::F32);
            let grads = backward(&actual);
            let (expected, _, _) =
                attn.forward_with_chunk(x.clone(), &layout, &[], None, AmpPrecision::F32, t, None);
            let reference = backward(&expected);
            let check = |name: &str, diff: Tensor<1>| {
                let err = diff.abs().max().into_scalar::<f32>();
                assert!(err < 1e-6, "T={t} {name} max error {err}");
            };
            check("output", (actual - expected).flatten(0, 2));
            check(
                "input",
                (x.grad(&grads).unwrap() - x.grad(&reference).unwrap()).flatten(0, 2),
            );
            for (name, w) in [
                ("q", &attn.q.weight),
                ("kv", &attn.kv.weight),
                ("out", &attn.out.weight),
                ("gate", &attn.output_gate.as_ref().unwrap().weight),
            ] {
                let w = w.val();
                check(
                    name,
                    (w.grad(&grads).unwrap() - w.grad(&reference).unwrap()).flatten(0, 1),
                );
            }
            for (name, w) in [("qn", &attn.qn.gamma), ("kn", &attn.kn.gamma)] {
                let w = w.val();
                check(name, w.grad(&grads).unwrap() - w.grad(&reference).unwrap());
            }
        }
    }

    #[test]
    fn heldout_bf16_reaches_trunk_and_pointer_without_changing_training_model() {
        let device = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&cfg, &device);
        let loads = KoraLoadStates::new(&cfg, &device);
        let x = [0, 3, 5, 3, 5, 3];
        let y = [3, 5, 3, 5, 3, 5];
        let ids = Tensor::<2, Int>::from_data([x.map(|v| v as i32)], &device);
        let layout = DocumentLayout::build(
            &x,
            &y,
            1,
            x.len(),
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &device,
        );
        let features = |m: &KoraModel, amp: AmpPrecision| {
            m.forward_features(ids.clone(), &layout, &loads, None, 0.0, false, amp)
                .0
        };
        let (snapshot, legacy_flag) = model.for_heldout(AmpPrecision::Bf16);
        let snapshot = snapshot.valid();
        let expected = features(&model, AmpPrecision::Bf16);
        let actual = features(&snapshot, legacy_flag.into());
        assert_eq!(
            (actual.clone() - expected.clone())
                .abs()
                .max()
                .into_scalar::<f32>(),
            0.0
        );
        assert!(
            (actual.clone() - features(&model, AmpPrecision::F32))
                .abs()
                .max()
                .into_scalar::<f32>()
                > 0.0
        );
        let p = model.pointer.as_ref().unwrap().forward(
            expected,
            &y,
            &layout,
            false,
            AmpPrecision::Bf16,
        );
        let q = snapshot
            .pointer
            .as_ref()
            .unwrap()
            .forward(actual, &y, &layout, false, legacy_flag);
        assert_eq!(
            (p.target_mass - q.target_mass)
                .abs()
                .max()
                .into_scalar::<f32>(),
            0.0
        );
        assert!(model.pointer.as_ref().unwrap().heldout_precision.is_none());
    }

    #[test]
    fn arena_v1_scales_only_the_pyramid() {
        let arena = KoraConfig::arena_25m(ArchMode::Full, 16).with_vstack(true);
        let base = 0.02 / 24f64.sqrt();
        for i in 0..arena.layers {
            let width = arena.block_ff_width(i);
            let scale = if (2..=9).contains(&i) {
                (864.0 / (width + 576) as f64).sqrt()
            } else {
                (576.0 / width as f64).sqrt()
            };
            assert_eq!(
                KoraBlock::down_std(&arena, width, arena.is_routed(i)),
                base * scale
            );
        }
        for cfg in [
            arena.with_vstack(false),
            KoraConfig::mini(ArchMode::Full).with_vstack(true),
            KoraConfig::flagship_510m(ArchMode::Full, 16).with_vstack(true),
        ] {
            for routed in [true, false] {
                assert_eq!(
                    KoraBlock::down_std(&cfg, 224, routed),
                    0.02 / ((2 * cfg.layers) as f64).sqrt(),
                );
            }
        }
    }

    #[test]
    fn gqa_broadcast_preserves_head_order_and_sums_gradients() {
        let device = Device::flex().autodiff();
        for (heads, kv) in [(2, 2), (4, 2), (12, 4)] {
            let mut cfg = KoraConfig::mini(ArchMode::Dense);
            cfg.heads = heads;
            cfg.kv = kv;
            cfg.d = heads * 4;
            let d = cfg.d;
            let mut attn = KoraAttention::new(&cfg, &device);
            // With a single position and identity output, attention returns
            // each KV value exactly once for each head in its group.
            let eye = (0..d * d).map(|i| f32::from(i / d == i % d)).collect();
            attn.out.weight = Param::from_tensor(
                Tensor::from_data(TensorData::new(eye, [d, d]), &device).require_grad(),
            );
            let layout = DocumentLayout::build(
                &[1, 2],
                &[2, 3],
                2,
                1,
                cfg.bos_id,
                cfg.vocab as u32,
                &RopeTable::new(&cfg),
                &device,
            );
            let x = Tensor::ones([2, 1, d], &device);
            let (out, v) = attn.forward(x, &layout, &[], None, AmpPrecision::F32);
            let actual = out.clone().into_data().try_into_vec::<f32>().unwrap();
            let values = v.into_data().try_into_vec::<f32>().unwrap();
            let groups = heads / kv;
            for (head, row) in actual.as_chunks::<4>().0.iter().enumerate() {
                let offset = head / groups * 4;
                assert_eq!(row, &values[offset..offset + 4]);
            }
            let grads = out.sum().backward();
            let dw = attn
                .kv
                .weight
                .val()
                .grad(&grads)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            for row in dw.chunks_exact(8 * kv) {
                assert!(row[..4 * kv].iter().all(|&g| g == 0.0));
                assert!(row[4 * kv..].iter().all(|&g| g == (2 * groups) as f32));
            }
        }
    }

    #[test]
    fn bounded_relu2_clamps_ffn_preactivations_and_v4_arena_census_matches() {
        let dev = Device::flex().autodiff();
        let mut ffn = Relu2Ffn::new(2, 2, 2, &dev).with_bounded_relu2(true);
        ffn.up.weight = Param::from_tensor(
            Tensor::<2>::from_data(TensorData::new(vec![1.0f32, 0.0, 0.0, 1.0], [2, 2]), &dev)
                .require_grad(),
        );
        ffn.down.weight = Param::from_tensor(
            Tensor::<2>::from_data(TensorData::new(vec![1.0f32, 0.0, 0.0, 1.0], [2, 2]), &dev)
                .require_grad(),
        );
        for amp in [AmpPrecision::F32, AmpPrecision::F16] {
            let x = Tensor::<3>::from_data(
                TensorData::new(vec![-3.0f32, 4.0, 100.0, 16.0], [1, 2, 2]),
                &dev,
            )
            .require_grad();
            let y = ffn.forward(x.clone(), amp);
            let vals = y.clone().into_data().try_into_vec::<f32>().unwrap();
            assert_eq!(vals, vec![0.0, 16.0, 256.0, 256.0]);
            let dx = x
                .grad(&y.sum().backward())
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            assert_eq!(dx[0], 0.0);
            assert!((dx[1] - 8.0).abs() < 1e-4);
            assert_eq!(dx[2], 0.0);
        }

        let cfg = KoraConfig::arena_25m_v4(ArchMode::Full, 16);
        let model = KoraModel::new(&cfg, &Device::flex());
        assert_eq!(model.census(), cfg.expected_full_counts());
        for blk in &model.layers {
            assert!(blk.hc0.as_ref().unwrap().ortho);
            assert!(blk.hc1.as_ref().unwrap().ortho);
            assert!(blk.ffn.bounded_relu2);
            if let Some(exp) = &blk.experts {
                assert!(exp.bounded_relu2);
            }
        }
        assert_eq!(
            KoraBlock::down_std(&cfg, cfg.block_ff_width(0), false),
            0.02 / ((2 * cfg.layers) as f64).sqrt()
        );
    }

    #[test]
    fn e2_strided_subsample_exact_rows_and_backward_on_384_512_8192() {
        let dev = Device::flex().autodiff();
        for (batch, seq_len, expected_len) in [
            (1usize, 384usize, 64usize),
            (1usize, 512usize, 86usize),
            (16usize, 512usize, 1366usize),
        ] {
            let rows = batch * seq_len;
            let mut cfg = KoraConfig::arena_25m(ArchMode::Full, seq_len);
            cfg.output_vocab = cfg.vocab - 1;
            let mut ids = vec![1u32; rows];
            ids[0] = cfg.bos_id;
            ids[6] = cfg.bos_id;
            let mut targets = vec![1u32; rows];
            targets[12] = u32::MAX;
            let layout = DocumentLayout::build(
                &ids,
                &targets,
                batch,
                seq_len,
                cfg.bos_id,
                cfg.vocab as u32,
                &RopeTable::new(&cfg),
                &dev,
            );
            let (rh, sk) = (2usize, 4usize);
            let mut q_vals = Vec::with_capacity(rh * rows * sk);
            for h in 0..rh {
                for r in 0..rows {
                    for k in 0..sk {
                        q_vals.push((h * 100_000 + r * 10 + k) as f32);
                    }
                }
            }
            let q = Tensor::<3>::from_data(TensorData::new(q_vals, [rh, rows, sk]), &dev)
                .require_grad();
            let (q_sub, mask_sub) = e2_inputs(q.clone(), &layout, true);
            assert_eq!(q_sub.dims(), [rh, expected_len, sk]);
            assert_eq!(mask_sub.dims(), [expected_len]);

            let selected_rows: Vec<usize> = (0..rows).step_by(6).collect();
            assert_eq!(selected_rows.len(), expected_len);
            assert_eq!(*selected_rows.last().unwrap(), ((rows - 1) / 6) * 6);

            let q_sub_vec = q_sub.clone().into_data().try_into_vec::<f32>().unwrap();
            let mask_sub_vec = mask_sub.clone().into_data().try_into_vec::<f32>().unwrap();
            for (idx, &r) in selected_rows.iter().enumerate() {
                let expect_valid = f32::from(r != 0 && r != 6 && r != 12);
                assert_eq!(mask_sub_vec[idx], expect_valid, "mask row {r}/{rows}");
                for h in 0..rh {
                    for k in 0..sk {
                        let actual = q_sub_vec[(h * expected_len + idx) * sk + k];
                        let expect = (h * 100_000 + r * 10 + k) as f32;
                        assert_eq!(actual, expect, "q[{h},{r},{k}] rows={rows}");
                    }
                }
            }

            let grad = q
                .grad(
                    &(q_sub * mask_sub.reshape([1, expected_len, 1]))
                        .sum()
                        .backward(),
                )
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            for h in 0..rh {
                for r in 0..rows {
                    let keep = r % 6 == 0 && r != 0 && r != 6 && r != 12;
                    let expect = f32::from(keep);
                    for k in 0..sk {
                        assert_eq!(
                            grad[(h * rows + r) * sk + k],
                            expect,
                            "dq[{h},{r},{k}] rows={rows}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn attention_forward_bshd_matches_bhsd_and_gradients_with_value_anchors() {
        let dev = Device::flex().autodiff();
        dev.seed(777);
        let mut cfg = KoraConfig::arena_25m(ArchMode::Full, 32);
        cfg.context = 32;
        let (b, t, kv, hd) = (2usize, 19usize, cfg.kv, cfg.head());
        assert_eq!(hd, 64);
        let rope = RopeTable::new(&cfg);
        let mut ids = vec![7u32; b * t];
        ids[0] = cfg.bos_id;
        ids[9] = cfg.bos_id;
        ids[t] = cfg.bos_id;
        ids[t + 11] = cfg.bos_id;
        let layout =
            DocumentLayout::build(&ids, &ids, b, t, cfg.bos_id, cfg.vocab as u32, &rope, &dev);

        let make = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 23 + seed * 67) % 139) as f32 - 69.0) * 0.015)
                .collect()
        };

        let attn = KoraAttention::new(&cfg, &dev);
        let route = DepthRoute::new_with_v4(cfg.d, kv, 3, true, &dev);

        let z_raw =
            Tensor::<3>::from_data(TensorData::new(make(b * t * cfg.d, 1), [b, t, cfg.d]), &dev);
        let z_bshd = z_raw.clone().require_grad();
        let z_bhsd = z_raw.without_autodiff().autodiff().require_grad();
        let va_raw: Vec<Tensor<4>> = (0..3)
            .map(|k| {
                Tensor::<4>::from_data(
                    TensorData::new(make(b * t * kv * hd, 10 + k), [b, t, kv, hd]),
                    &dev,
                )
            })
            .collect();
        let va_bshd: Vec<Tensor<4>> = va_raw.iter().map(|a| a.clone().require_grad()).collect();
        let va_bhsd: Vec<Tensor<4>> = va_raw
            .into_iter()
            .map(|a| {
                a.without_autodiff()
                    .swap_dims(1, 2)
                    .autodiff()
                    .require_grad()
            })
            .collect();
        let dy = Tensor::<3>::from_data(
            TensorData::new(make(b * t * cfg.d, 20), [b, t, cfg.d]),
            &dev,
        );
        let dv_bshd = Tensor::<4>::from_data(
            TensorData::new(make(b * t * kv * hd, 21), [b, t, kv, hd]),
            &dev,
        );

        let (out_bshd, v_bshd) = attn.forward_bshd(
            z_bshd.clone(),
            &layout,
            &va_bshd,
            Some(&route),
            AmpPrecision::F32,
        );
        let g_bshd = ((out_bshd.clone() * dy.clone()).sum()
            + (v_bshd.clone() * dv_bshd.clone()).sum())
        .backward();

        let (out_bhsd, v_bhsd) = attn.forward(
            z_bhsd.clone(),
            &layout,
            &va_bhsd,
            Some(&route),
            AmpPrecision::F32,
        );
        let g_bhsd = ((out_bhsd.clone() * dy).sum()
            + (v_bhsd.clone() * dv_bshd.swap_dims(1, 2)).sum())
        .backward();

        let check = |name: &str, diff: Tensor<1>| {
            let err = diff.abs().max().into_scalar::<f32>();
            assert!(err < 1e-5, "{name}: max err {err}");
        };
        check("att_out", (out_bshd - out_bhsd).flatten(0, 2));
        check("v_out", (v_bshd - v_bhsd.swap_dims(1, 2)).flatten(0, 3));
        check(
            "dz",
            (z_bshd.grad(&g_bshd).unwrap() - z_bhsd.grad(&g_bhsd).unwrap()).flatten(0, 2),
        );
        for (idx, (a_bshd, a_bhsd)) in va_bshd.iter().zip(&va_bhsd).enumerate() {
            check(
                &format!("d_va[{idx}]"),
                (a_bshd.grad(&g_bshd).unwrap() - a_bhsd.grad(&g_bhsd).unwrap().swap_dims(1, 2))
                    .flatten(0, 3),
            );
        }
        for (name, w) in [
            ("q", &attn.q.weight),
            ("kv", &attn.kv.weight),
            ("out", &attn.out.weight),
            ("gate", &attn.output_gate.as_ref().unwrap().weight),
            ("val_anc", route.value_anchor_logits.as_ref().unwrap()),
        ] {
            let w = w.val();
            check(
                name,
                (w.grad(&g_bshd).unwrap() - w.grad(&g_bhsd).unwrap()).flatten(0, 1),
            );
        }
        for (name, w) in [
            ("qn", &attn.qn.gamma),
            ("kn", &attn.kn.gamma),
            ("val_logits", &route.value_logits),
        ] {
            let w = w.val();
            check(name, w.grad(&g_bshd).unwrap() - w.grad(&g_bhsd).unwrap());
        }
    }
}
