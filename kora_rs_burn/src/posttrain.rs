//! Kora v3.0 Post-Training Stages in Burn 0.22.1 (zero external crates beyond `burn` + `std`):
//! - Stage 2: `KoraFlash` (`koraflash_masked_block_v1` multi-tap masked block adapter) + `MtpHead` (causal joint MTP)
//! - Stage 3: assistant-only ChatML SFT with DualCopyDoc, base anchor and optional z-loss
//! - Stage 4: group-filtered Dr.GRPO with FP32 replay, asymmetric clipping and policy KL
//! - CPU Verification: `run_posttrain_cpu_audit()` on `Device::flex().autodiff()` (0% GPU)

use std::path::Path;

use burn::module::{Initializer, Module, ModuleVisitor, Param};
use burn::nn::{RmsNorm, RmsNormConfig};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::tensor::activation::{log_sigmoid, log_softmax, relu, softmax};
use burn::tensor::module::embedding;
use burn::tensor::{
    Bool, Device, Distribution, FloatDType, IndexingUpdateOp, Int, Tensor, TensorData,
};

use crate::config::{ArchMode, KoraConfig};
use crate::config::{EPS, EPS_F32};
use crate::copy::{CopyDocOutput, DualCopyDoc};
use crate::dynamics::KoraLoadStates;
use crate::kbin::KbinArchive;
use crate::layers::{self, AmpLinear, DocumentLayout, RopeTable};
use crate::model::KoraModel;
use crate::optim_kora::Optim510M;

// ============================================================================
// Kora Special Control Token IDs (exact contract from `config_510m.py`)
// ============================================================================

pub const SPECIAL_BOS: u32 = 0;
pub const SPECIAL_EOS: u32 = 1;
pub const SPECIAL_SYSTEM: u32 = 2;
pub const SPECIAL_USER: u32 = 3;
pub const SPECIAL_ASSISTANT: u32 = 4;
pub const SPECIAL_END: u32 = 5;
pub const SPECIAL_THINK_OPEN: u32 = 6;
pub const SPECIAL_THINK_CLOSE: u32 = 7;

pub(crate) const FORBIDDEN_RESPONSE_IDS: [u32; 4] =
    [SPECIAL_BOS, SPECIAL_SYSTEM, SPECIAL_USER, SPECIAL_ASSISTANT];

pub const KORAFLASH_FAMILY: &str = "koraflash_masked_block_v1";
pub const KORAFLASH_HISTORY: usize = 256;

// ============================================================================
// Internal Math & Initialization Helpers
// ============================================================================

fn amp_linear_xavier(in_dim: usize, out_dim: usize, with_bias: bool, device: &Device) -> AmpLinear {
    let limit = (6.0 / (in_dim + out_dim) as f64).sqrt();
    let weight = Initializer::Uniform {
        min: -limit,
        max: limit,
    }
    .init([in_dim, out_dim], device);
    let bias = with_bias.then(|| Initializer::Zeros.init([out_dim], device));
    AmpLinear { weight, bias }
}

fn amp_linear_zeros_bias_val(
    in_dim: usize,
    out_dim: usize,
    bias_init: f64,
    device: &Device,
) -> AmpLinear {
    AmpLinear {
        weight: Initializer::Zeros.init([in_dim, out_dim], device),
        bias: Some(Initializer::Constant { value: bias_init }.init([out_dim], device)),
    }
}

/// Pure FP32 parameter-free RMS normalization along the last dimension of a 1D tensor `[d]`.
fn rms_norm_unit_1d(x: Tensor<1>) -> Tensor<1> {
    let mean_sq = x.clone().powf_scalar(2.0).mean();
    x / (mean_sq + EPS_F32).sqrt()
}

/// Pure FP32 parameter-free RMS normalization along the last dimension of a 2D tensor `[N, d]`.
fn rms_norm_unit_2d(x: Tensor<2>) -> Tensor<2> {
    let mean_sq = x.clone().powf_scalar(2.0).mean_dim(1);
    x / (mean_sq + EPS_F32).sqrt()
}

/// Split-half 50% pRoPE on `[N, H, T, head_dim]` given explicit `[N, 1, T, head_dim/4]` tables.
fn apply_split_half_prope_tables(x: Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>) -> Tensor<4> {
    let [b, h, t, hd] = x.dims();
    let half = hd / 2;
    let n = hd / 4;

    let a_rot = x.clone().slice([0..b, 0..h, 0..t, 0..n]);
    let a_pass = x.clone().slice([0..b, 0..h, 0..t, n..half]);
    let b_rot = x.clone().slice([0..b, 0..h, 0..t, half..(half + n)]);
    let b_pass = x.slice([0..b, 0..h, 0..t, (half + n)..hd]);

    let u = a_rot.clone() * cos.clone() - b_rot.clone() * sin.clone();
    let v = b_rot * cos.clone() + a_rot * sin.clone();
    Tensor::cat(vec![u, a_pass, v, b_pass], 3)
}

fn count_module_params<M: Module>(module: &M) -> usize {
    struct Counter(usize);
    impl ModuleVisitor for Counter {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.0 += param.dims().iter().product::<usize>();
        }
    }
    let mut counter = Counter(0);
    module.visit(&mut counter);
    counter.0
}

// ============================================================================
// Stage 2: Shared 1-Layer GQA Transformer Block + KoraFlash + Causal Joint MTP
// ============================================================================

/// Shared 1-layer GQA + QK-RMSNorm + ReLU^2 FFN transformer block used by both
/// `KoraFlash` (`ff_width = 2 * d`) and `MtpHead` (`ff_width = cfg.ff`).
#[derive(Module, Debug)]
pub struct FlashTransformerBlock {
    pub pre: RmsNorm,
    pub post: RmsNorm,
    pub qn: RmsNorm,
    pub kn: RmsNorm,
    pub q: AmpLinear,    // [d -> d]
    pub kv: AmpLinear,   // [d -> 2 * kv * head]
    pub out: AmpLinear,  // [d -> d]
    pub up: AmpLinear,   // [d -> ff_width]
    pub down: AmpLinear, // [ff_width -> d]
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
}

impl FlashTransformerBlock {
    /// Xavier-uniform linear initialization matching `KoraFlash.__init__` in `koraflash.py`.
    pub fn new_xavier(cfg: &KoraConfig, ff_width: usize, device: &Device) -> Self {
        let d = cfg.d;
        let hd = cfg.head();
        Self {
            pre: RmsNormConfig::new(d).with_epsilon(EPS).init(device),
            post: RmsNormConfig::new(d).with_epsilon(EPS).init(device),
            qn: RmsNormConfig::new(hd).with_epsilon(EPS).init(device),
            kn: RmsNormConfig::new(hd).with_epsilon(EPS).init(device),
            q: amp_linear_xavier(d, d, false, device),
            kv: amp_linear_xavier(d, 2 * cfg.kv * hd, false, device),
            out: amp_linear_xavier(d, d, false, device),
            up: amp_linear_xavier(d, ff_width, false, device),
            down: amp_linear_xavier(ff_width, d, false, device),
            n_heads: cfg.heads,
            n_kv: cfg.kv,
            head_dim: hd,
        }
    }

    /// Standard Kora trunk initialization matching `Transformer(c, width)` in `model_510m.py`.
    pub fn new_trunk_init(cfg: &KoraConfig, ff_width: usize, device: &Device) -> Self {
        let d = cfg.d;
        let hd = cfg.head();
        let out_std = 0.02 / ((2 * cfg.layers) as f64).sqrt();
        Self {
            pre: RmsNormConfig::new(d).with_epsilon(EPS).init(device),
            post: RmsNormConfig::new(d).with_epsilon(EPS).init(device),
            qn: RmsNormConfig::new(hd).with_epsilon(EPS).init(device),
            kn: RmsNormConfig::new(hd).with_epsilon(EPS).init(device),
            q: AmpLinear::new_uniform(d, d, false, device),
            kv: AmpLinear::new_uniform(d, 2 * cfg.kv * hd, false, device),
            out: AmpLinear::new(d, d, out_std, false, device),
            up: AmpLinear::new_uniform(d, ff_width, false, device),
            down: AmpLinear::new(ff_width, d, out_std, false, device),
            n_heads: cfg.heads,
            n_kv: cfg.kv,
            head_dim: hd,
        }
    }

    /// ReLU-squared feed-forward network (`down(relu(up(z))^2)`).
    pub fn mlp(&self, z: Tensor<3>, amp_f16: bool) -> Tensor<3> {
        let u = relu(self.up.forward_3d(z, amp_f16));
        let u2 = u.clone() * u;
        // Squared activations can exceed the FP16 limit of 65504.
        self.down.forward_3d(u2, false)
    }

    /// Causal same-document GQA + ReLU^2 residual forward over `[B, T, d]`.
    pub fn forward_causal(
        &self,
        mut x: Tensor<3>,
        layout: &DocumentLayout,
        amp_f16: bool,
    ) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let h = self.n_heads;
        let kv = self.n_kv;
        let hd = self.head_dim;
        let kv_w = kv * hd;

        let z = self.pre.forward(x.clone());
        let q_raw = self.q.forward_3d(z.clone(), amp_f16).reshape([b, t, h, hd]);
        let kv_all = self.kv.forward_3d(z, amp_f16);
        let k_raw = kv_all
            .clone()
            .slice([0..b, 0..t, 0..kv_w])
            .reshape([b, t, kv, hd]);
        let v = kv_all
            .slice([0..b, 0..t, kv_w..(2 * kv_w)])
            .reshape([b, t, kv, hd])
            .swap_dims(1, 2); // [B, KV, T, hd]

        let q = layers::apply_split_half_prope(self.qn.forward(q_raw).swap_dims(1, 2), layout);
        let k = layers::apply_split_half_prope(self.kn.forward(k_raw).swap_dims(1, 2), layout);

        let groups = h / kv;
        let (k_exp, v_exp) = if groups == 1 {
            (k, v)
        } else {
            let ke = k
                .unsqueeze_dim::<5>(2)
                .repeat_dim(2, groups)
                .reshape([b, h, t, hd]);
            let ve = v
                .unsqueeze_dim::<5>(2)
                .repeat_dim(2, groups)
                .reshape([b, h, t, hd]);
            (ke, ve)
        };

        let scale = (hd as f32).powf(-0.5);
        // AmpLinear returns FP32. Keep QK, the softmax and PV in FP32 even under AMP.
        let scores = q.matmul(k_exp.swap_dims(2, 3));
        let probs = softmax(scores * scale + layout.attn_bias.clone(), 3);
        let ctx = probs.matmul(v_exp);
        let att_out = self
            .out
            .forward_3d(ctx.swap_dims(1, 2).reshape([b, t, d]), amp_f16);
        x = x + att_out;

        let z_mlp = self.post.forward(x.clone());
        x + self.mlp(z_mlp, amp_f16)
    }
}

/// Exact Stage 2 `KoraFlash` (`koraflash_masked_block_v1`) one-proposal, no-hint masked block adapter.
///
/// Matches `kora_510m_posttrain/koraflash.py` down to exact layout and parameter census
/// (`6,892,188` params on flagship `510M-A160M`). `hint_gate` and `survival` preserve the spec
/// checkpoint layout and remain untouched (zero gradients) during Stage 2 draft training.
#[derive(Module, Debug)]
pub struct KoraFlash {
    pub fuse: AmpLinear,              // [n_taps*d -> d], no bias
    pub slot: Param<Tensor<2>>,       // [9, d]
    pub mask: Param<Tensor<1>>,       // [d]
    pub block: FlashTransformerBlock, // 1-layer GQA Transformer(2*d)
    pub final_norm: RmsNorm,          // [d]
    pub hint_gate: AmpLinear,         // [10 -> 1], weight=0, bias=-2 (spec layout, unused in q)
    pub survival: AmpLinear,          // [d+16 -> 1], bias=0 (spec layout, unused in q)
    pub d_model: usize,
    pub n_taps: usize,
    pub history: usize,
    pub theta: f32,
}

impl KoraFlash {
    pub fn new(cfg: &KoraConfig, device: &Device) -> Self {
        cfg.validate();
        let n_taps = cfg.anchors().len();
        assert!(n_taps > 0, "KoraFlash requires pre-route RMS anchors");
        let d = cfg.d;
        Self {
            n_taps,
            fuse: amp_linear_xavier(n_taps * d, d, false, device),
            slot: Initializer::Normal {
                mean: 0.0,
                std: 0.02,
            }
            .init([9, d], device),
            mask: Initializer::Normal {
                mean: 0.0,
                std: 0.02,
            }
            .init([d], device),
            block: FlashTransformerBlock::new_xavier(cfg, 2 * d, device),
            final_norm: RmsNormConfig::new(d).with_epsilon(EPS).init(device),
            hint_gate: amp_linear_zeros_bias_val(10, 1, -2.0, device),
            survival: amp_linear_xavier(d + 16, 1, true, device),
            d_model: d,
            history: KORAFLASH_HISTORY,
            theta: cfg.theta,
        }
    }

    /// Live stored parameter count of this `KoraFlash` adapter.
    pub fn param_count(&self) -> usize {
        count_module_params(self)
    }

    /// Closed-form exact parameter count matching `KoraFlash.metadata()["parameters"]`.
    pub fn expected_param_count(cfg: &KoraConfig) -> usize {
        let d = cfg.d;
        let hd = cfg.head();
        let g = cfg.kv * hd;
        let fuse = cfg.anchors().len() * d * d;
        let slot_mask = 9 * d + d;
        let block = 2 * d + 2 * hd + 2 * d * d + 2 * d * g + 2 * d * (2 * d);
        let final_n = d;
        let hint_gate = 10 + 1;
        let survival = (d + 16) + 1;
        fuse + slot_mask + block + final_n + hint_gate + survival
    }

    /// Project detached pre-route RMS anchors into rotary KV history `[B, T, kv, hd]`.
    /// No gradients flow into `taps`, while `fuse`, `block.kv`, and `block.kn` stay trainable.
    pub fn project_history(
        &self,
        taps: &[Tensor<3>],
        layout: &DocumentLayout,
        amp_f16: bool,
    ) -> (Tensor<4>, Tensor<4>) {
        assert_eq!(
            taps.len(),
            self.n_taps,
            "KoraFlash pre-route RMS tap count mismatch"
        );
        let [b, t, d] = taps[0].dims();
        assert_eq!(d, self.d_model, "KoraFlash tap hidden dimension mismatch");
        assert!(
            taps.iter().all(|tap| tap.dims() == [b, t, d]),
            "KoraFlash tap shape mismatch"
        );
        let kv = self.block.n_kv;
        let hd = self.block.head_dim;
        let kv_w = kv * hd;

        let detached: Vec<Tensor<3>> = taps.iter().map(|tap| tap.clone().detach()).collect();
        let fused_in = Tensor::cat(detached, 2); // [B, T, n_taps*d]
        let z = layers::rms_norm_unit_3d(self.fuse.forward_3d(fused_in, amp_f16)); // [B, T, d]
        let kv_all = self.block.kv.forward_3d(z, amp_f16); // [B, T, 2*kv*hd]

        let k_raw = kv_all
            .clone()
            .slice([0..b, 0..t, 0..kv_w])
            .reshape([b, t, kv, hd]);
        let v = kv_all
            .slice([0..b, 0..t, kv_w..(2 * kv_w)])
            .reshape([b, t, kv, hd]);

        let k_norm = self.block.kn.forward(k_raw).swap_dims(1, 2); // [B, kv, T, hd]
        let k_rot = layers::apply_split_half_prope(k_norm, layout).swap_dims(1, 2); // [B, T, kv, hd]
        (k_rot, v)
    }

    /// Bidirectional 2-row draft island per anchor attending over committed KV history.
    ///
    /// - `emb_tokens`: `[N, d]` embeddings of the pending anchor tokens (detached inside)
    /// - `rel_pos`: length-`N` document-relative positions `rel` for each anchor
    /// - `hist_k`, `hist_v`: `[N, H_len, kv, hd]` strictly preceding same-document KV history
    /// - `hist_valid`: `[N, H_len]` float mask (`1.0` valid history, `0.0` padded)
    /// - `emb_weight`: `[vocab, d]` tied output embedding table (detached inside)
    /// - Returns FP32 draft logits `[N, vocab]`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_batch(
        &self,
        emb_tokens: Tensor<2>,
        rel_pos: &[usize],
        hist_k: Tensor<4>,
        hist_v: Tensor<4>,
        hist_valid: Tensor<2>,
        emb_weight: Tensor<2>,
        rope: &RopeTable,
        amp_f16: bool,
    ) -> Tensor<2> {
        let [n, d] = emb_tokens.dims();
        let [hk_n, h_len, hk_kv, hk_hd] = hist_k.dims();
        let h = self.block.n_heads;
        let kv = self.block.n_kv;
        let hd = self.block.head_dim;
        let kv_w = kv * hd;
        let dev = emb_tokens.device();

        assert_eq!(d, self.d_model, "emb_tokens hidden dim mismatch");
        assert_eq!(rel_pos.len(), n, "rel_pos length mismatch");
        assert_eq!([hk_n, hk_kv, hk_hd], [n, kv, hd], "hist_k shape mismatch");
        assert_eq!(hist_v.dims(), [n, h_len, kv, hd], "hist_v shape mismatch");
        assert_eq!(hist_valid.dims(), [n, h_len], "hist_valid shape mismatch");
        assert_eq!(emb_weight.dims()[1], d, "emb_weight hidden dim mismatch");

        // Build 2-row island: [rms0(emb_tokens.detach()) + slot[0], rms0(mask) + slot[1]]
        let slot = self.slot.val();
        let slot0 = slot.clone().slice([0..1, 0..d]);
        let slot1 = slot.slice([1..2, 0..d]);
        let row0 = rms_norm_unit_2d(emb_tokens.detach()) + slot0; // [N, d]
        let row1 =
            (rms_norm_unit_1d(self.mask.val()).unsqueeze_dim::<2>(0) + slot1).repeat_dim(0, n);
        let mut x = Tensor::stack::<3>(vec![row0, row1], 1); // [N, 2, d]

        // Build island RoPE tables [N, 1, 2, half_rope] for positions (rel, rel + 1).
        let hr = rope.half_rope;
        let mut cos_vec = Vec::with_capacity(n * 2 * hr);
        let mut sin_vec = Vec::with_capacity(n * 2 * hr);
        for &r in rel_pos {
            for pos in [r, r + 1] {
                if pos < rope.context {
                    let off = pos * hr;
                    cos_vec.extend_from_slice(&rope.cos_cpu[off..(off + hr)]);
                    sin_vec.extend_from_slice(&rope.sin_cpu[off..(off + hr)]);
                } else {
                    for j in 0..hr {
                        let inv_freq = self.theta.powf(-2.0 * (j as f32) / (hd as f32));
                        let phase = (pos as f32) * inv_freq;
                        cos_vec.push(phase.cos());
                        sin_vec.push(phase.sin());
                    }
                }
            }
        }
        let rope_cos = Tensor::<4>::from_data(TensorData::new(cos_vec, [n, 1, 2, hr]), &dev);
        let rope_sin = Tensor::<4>::from_data(TensorData::new(sin_vec, [n, 1, 2, hr]), &dev);

        let z = self.block.pre.forward(x.clone()); // [N, 2, d]
        let q_raw = self
            .block
            .q
            .forward_3d(z.clone(), amp_f16)
            .reshape([n, 2, h, hd]);
        let kv_all = self.block.kv.forward_3d(z, amp_f16);
        let bk_raw = kv_all
            .clone()
            .slice([0..n, 0..2, 0..kv_w])
            .reshape([n, 2, kv, hd]);
        let bv = kv_all
            .slice([0..n, 0..2, kv_w..(2 * kv_w)])
            .reshape([n, 2, kv, hd])
            .swap_dims(1, 2); // [N, KV, 2, hd]

        let q = apply_split_half_prope_tables(
            self.block.qn.forward(q_raw).swap_dims(1, 2),
            &rope_cos,
            &rope_sin,
        ); // [N, H, 2, hd]
        let bk = apply_split_half_prope_tables(
            self.block.kn.forward(bk_raw).swap_dims(1, 2),
            &rope_cos,
            &rope_sin,
        ); // [N, KV, 2, hd]

        let total_kv = h_len + 2;
        let ones2 = Tensor::<2>::zeros([n, 2], &dev) + 1.0;
        let (keys, values, valid_ext) = if h_len > 0 {
            (
                Tensor::cat(vec![hist_k.swap_dims(1, 2), bk], 2),
                Tensor::cat(vec![hist_v.swap_dims(1, 2), bv], 2),
                Tensor::cat(vec![hist_valid, ones2], 1),
            )
        } else {
            (bk, bv, ones2)
        };

        let groups = h / kv;
        let (k_exp, v_exp) = if groups == 1 {
            (keys, values)
        } else {
            let ke = keys
                .unsqueeze_dim::<5>(2)
                .repeat_dim(2, groups)
                .reshape([n, h, total_kv, hd]);
            let ve = values
                .unsqueeze_dim::<5>(2)
                .repeat_dim(2, groups)
                .reshape([n, h, total_kv, hd]);
            (ke, ve)
        };

        // Bidirectional island mask: attend to all valid history plus both island rows.
        let attn_bias = (valid_ext.neg() + 1.0)
            .mul_scalar(-1.0e9)
            .reshape([n, 1, 1, total_kv]);
        let scale = (hd as f32).powf(-0.5);
        let scores = q.matmul(k_exp.swap_dims(2, 3));
        let probs = softmax(scores * scale + attn_bias, 3);
        let ctx = probs.matmul(v_exp);

        let att_out = self
            .block
            .out
            .forward_3d(ctx.swap_dims(1, 2).reshape([n, 2, d]), amp_f16);
        x = x + att_out;
        let z_mlp = self.block.post.forward(x.clone());
        x = x + self.block.mlp(z_mlp, amp_f16);

        // Extract masked draft slot (row 1), apply final RMSNorm, project with detached tied weights.
        let h_draft = self
            .final_norm
            .forward(x.slice([0..n, 1..2, 0..d]))
            .squeeze_dim::<2>(1); // [N, d]
        h_draft.matmul(emb_weight.detach().transpose())
    }

    /// Gather strictly preceding same-document KV history and score requested `(row, col)` anchors.
    pub fn forward_anchors(
        &self,
        taps: &[Tensor<3>],
        anchors: &[(usize, usize)],
        layout: &DocumentLayout,
        emb_weight: Tensor<2>,
        rope: &RopeTable,
        amp_f16: bool,
    ) -> Tensor<2> {
        assert!(
            !anchors.is_empty(),
            "KoraFlash requires at least one anchor"
        );
        let b = layout.batch;
        let t = layout.seq_len;
        let n = anchors.len();
        let kv = self.block.n_kv;
        let hd = self.block.head_dim;
        let dev = emb_weight.device();

        let (proj_k, proj_v) = self.project_history(taps, layout, amp_f16);
        let h_len = self.history.min(t).max(1);

        let mut flat_idx = Vec::with_capacity(n * h_len);
        let mut valid_vec = Vec::with_capacity(n * h_len);
        let mut tok_ids = Vec::with_capacity(n);
        let mut rel_pos = Vec::with_capacity(n);

        for &(row, col) in anchors {
            assert!(row < b && col < t, "anchor ({row}, {col}) out of bounds");
            let pos_flat = row * t + col;
            let rel = layout.rel_cpu[pos_flat];
            tok_ids.push(layout.ids_cpu[pos_flat] as i32);
            rel_pos.push(rel);
            for l in 0..h_len {
                let lag = h_len - l; // lags: h_len, ..., 1 (oldest to newest)
                let at = col.saturating_sub(lag);
                flat_idx.push((row * t + at) as i32);
                valid_vec.push(if lag <= rel { 1.0 } else { 0.0 });
            }
        }

        let idx_t = Tensor::<1, Int>::from_data(TensorData::new(flat_idx, [n * h_len]), &dev);
        let hist_k = proj_k
            .reshape([b * t, kv * hd])
            .select(0, idx_t.clone())
            .reshape([n, h_len, kv, hd]);
        let hist_v = proj_v
            .reshape([b * t, kv * hd])
            .select(0, idx_t)
            .reshape([n, h_len, kv, hd]);
        let hist_valid = Tensor::<2>::from_data(TensorData::new(valid_vec, [n, h_len]), &dev);

        let tok_t = Tensor::<2, Int>::from_data(TensorData::new(tok_ids, [n, 1]), &dev);
        let emb_tokens = embedding(emb_weight.clone().detach(), tok_t).reshape([n, self.d_model]);

        self.propose_batch(
            emb_tokens, &rel_pos, hist_k, hist_v, hist_valid, emb_weight, rope, amp_f16,
        )
    }
}

/// Exact Stage 2 anchor eligibility filter matching `stage2_koraflash_mtp.eligible`:
/// neither inserted role delimiters (`<= SPECIAL_END`) nor document starts (`rel == 0`).
pub fn eligible_koraflash_anchors(
    ids_cpu: &[u32],
    targets_cpu: &[u32],
    layout: &DocumentLayout,
) -> Vec<(usize, usize)> {
    let b = layout.batch;
    let t = layout.seq_len;
    assert_eq!(ids_cpu.len(), b * t);
    assert_eq!(targets_cpu.len(), b * t);

    // At the first position DocumentLayout always records the missing ID (= vocab).
    let vocab = layout.prev_cpu.first().copied().unwrap_or(0);
    let mut anchors = Vec::new();
    for row in 0..b {
        for col in 0..t {
            let idx = row * t + col;
            if ids_cpu[idx] > SPECIAL_END
                && ids_cpu[idx] < vocab
                && targets_cpu[idx] > SPECIAL_END
                && targets_cpu[idx] < vocab
                && layout.rel_cpu[idx] > 0
            {
                anchors.push((row, col));
            }
        }
    }
    anchors
}

/// Never send IGNORE, wrapped u32 sentinels or IDs beyond the table to gather.
fn safe_targets(y: Tensor<2, Int>, vocab: usize) -> (Tensor<2, Int>, Tensor<2, Bool>) {
    assert!(vocab > 0 && vocab <= i32::MAX as usize);
    let invalid = y
        .clone()
        .lower_elem(0)
        .bool_or(y.clone().greater_equal_elem(vocab as i32));
    (y.mask_fill(invalid.clone(), 0), invalid)
}

/// KL(p || q) for log probability rows. Entries outside p's support contribute zero.
fn kl_rows(log_p: Tensor<2>, log_q: Tensor<2>) -> Tensor<2> {
    assert_eq!(log_p.dims(), log_q.dims());
    let no_mass = log_p.clone().equal_elem(f32::NEG_INFINITY);
    let delta = log_p.clone().mask_fill(no_mass.clone(), 0.0) - log_q.mask_fill(no_mass, 0.0);
    (log_p.exp() * delta).sum_dim(1)
}

/// Stage 2 joint objective. Pass None for KL when the target is frozen.
pub fn stage2_composite_loss(
    base_loss: Tensor<1>,
    draft_loss: Tensor<1>,
    kl_loss: Option<Tensor<1>>,
) -> Tensor<1> {
    let total = base_loss + draft_loss * 0.30;
    match kl_loss {
        Some(kl) => total + kl * 0.02,
        None => total,
    }
}

/// Differentiable Stage 2 CE with optional KL(teacher || draft).
/// A positive distillation weight requires frozen teacher scores for every anchor.
#[allow(clippy::too_many_arguments)]
pub fn koraflash_distill_loss(
    flash: &KoraFlash,
    taps: &[Tensor<3>],
    targets_cpu: &[u32],
    anchors: &[(usize, usize)],
    layout: &DocumentLayout,
    emb_weight: Tensor<2>,
    rope: &RopeTable,
    teacher_logp: Option<Tensor<2>>,
    distill: f32,
    amp_f16: bool,
) -> Tensor<1> {
    let n = anchors.len();
    let t = layout.seq_len;
    assert!(n > 0, "koraflash_distill_loss requires non-empty anchors");
    assert!(
        (0.0..=1.0).contains(&distill),
        "distill weight must be in [0.0, 1.0]"
    );

    assert!(
        distill == 0.0 || teacher_logp.is_some(),
        "positive distill requires teacher_logp"
    );
    assert_eq!(targets_cpu.len(), layout.batch * t);
    let dev = emb_weight.device();
    let vocab = emb_weight.dims()[0];
    let logits = flash.forward_anchors(taps, anchors, layout, emb_weight, rope, amp_f16);
    let log_q = log_softmax(logits, 1); // [N, V]

    let tgt_vec: Vec<i32> = anchors
        .iter()
        .map(|&(row, col)| targets_cpu[row * t + col] as i32)
        .collect();
    let y = Tensor::<2, Int>::from_data(TensorData::new(tgt_vec, [n, 1]), &dev);
    let (y_safe, invalid) = safe_targets(y, vocab);
    let nll = log_q.clone().gather(1, y_safe).neg();
    let loss = if distill > 0.0 {
        let teacher = teacher_logp.expect("positive distill requires teacher_logp");
        assert_eq!(teacher.dims(), [n, vocab], "teacher_logp shape mismatch");
        let tp = teacher
            .detach()
            .mask_fill(invalid.clone().expand([n, vocab]), 0.0);
        nll * (1.0 - distill) + kl_rows(tp, log_q) * distill
    } else {
        nll
    };
    let count = invalid.clone().bool_not().float().sum().clamp_min(1.0);
    loss.mask_fill(invalid, 0.0).sum() / count
}

/// Differentiable Stage 2 cross-entropy loss for `KoraFlash` against frozen target taps/embeddings.
#[allow(clippy::too_many_arguments)]
pub fn koraflash_ce_loss(
    flash: &KoraFlash,
    taps: &[Tensor<3>],
    targets_cpu: &[u32],
    anchors: &[(usize, usize)],
    layout: &DocumentLayout,
    emb_weight: Tensor<2>,
    rope: &RopeTable,
    amp_f16: bool,
) -> Tensor<1> {
    koraflash_distill_loss(
        flash,
        taps,
        targets_cpu,
        anchors,
        layout,
        emb_weight,
        rope,
        None,
        0.0,
        amp_f16,
    )
}

/// Causal joint 1-step Multi-Token Prediction head matching `MTP` in `model_510m.py`.
/// Combines document-safe shifted hidden state `h[s-1]` with known embedding `emb[s]` to predict `y[s]`.
#[derive(Module, Debug)]
pub struct MtpHead {
    pub hn: RmsNorm,
    pub en: RmsNorm,
    pub fuse: AmpLinear,              // [2*d -> d]
    pub block: FlashTransformerBlock, // 1-layer GQA Transformer(cfg.ff)
    pub final_norm: RmsNorm,
}

impl MtpHead {
    pub fn new(cfg: &KoraConfig, device: &Device) -> Self {
        cfg.validate();
        let d = cfg.d;
        Self {
            hn: RmsNormConfig::new(d).with_epsilon(EPS).init(device),
            en: RmsNormConfig::new(d).with_epsilon(EPS).init(device),
            fuse: AmpLinear::new_uniform(2 * d, d, false, device),
            block: FlashTransformerBlock::new_trunk_init(cfg, cfg.ff, device),
            final_norm: RmsNormConfig::new(d).with_epsilon(EPS).init(device),
        }
    }

    pub fn param_count(&self) -> usize {
        count_module_params(self)
    }

    /// Forward pass returning `[B, T, d]` normalized draft hidden states.
    /// Zeroes shifted previous hidden state whenever `rel == 0` (zero cross-document leakage).
    pub fn forward(
        &self,
        hidden: Tensor<3>,
        emb_h: Tensor<3>,
        layout: &DocumentLayout,
        amp_f16: bool,
    ) -> Tensor<3> {
        let [b, t, d] = hidden.dims();
        let dev = hidden.device();

        let shifted = if t > 1 {
            Tensor::cat(
                vec![
                    Tensor::<3>::zeros([b, 1, d], &dev),
                    hidden.slice([0..b, 0..(t - 1), 0..d]),
                ],
                1,
            )
        } else {
            Tensor::<3>::zeros([b, 1, d], &dev)
        };
        // `layout.canon_masks[0]` is [B, T, 1] with 1.0 where rel >= 1 and 0.0 where rel == 0.
        let previous = shifted.mask_fill(layout.canon_masks[0].clone().equal_elem(0.0), 0.0);
        let fused_in = Tensor::cat(vec![self.hn.forward(previous), self.en.forward(emb_h)], 2);
        let x = self.fuse.forward_3d(fused_in, amp_f16);
        let h_blk = self.block.forward_causal(x, layout, amp_f16);
        self.final_norm.forward(h_blk)
    }
}

/// Chunked cross-entropy loss for causal joint `MtpHead`, masking out `rel == 0` and invalid targets.
pub fn mtp_ce_loss(
    draft_hidden: Tensor<3>,
    emb_weight: Tensor<2>,
    targets: Tensor<2, Int>,
    layout: &DocumentLayout,
    ce_chunk: usize,
    z_loss: f32,
    amp_f16: bool,
) -> Tensor<1> {
    let rel_ge_1 = layout.canon_masks[0].clone().squeeze_dim::<2>(2);
    let mtp_mask = layout.valid_f.clone() * rel_ge_1;
    sft_masked_ce_loss(
        draft_hidden,
        emb_weight,
        targets,
        mtp_mask,
        ce_chunk,
        z_loss,
        amp_f16,
    )
}

// ============================================================================
// Stage 3: SFT (Chat Formatting, Assistant-Only Masking & Masked CE Loss)
// ============================================================================

/// Build an unshifted per-token supervision mask over a Kora ChatML sequence.
///
/// Marks ONLY tokens strictly inside `<|assistant|> ... <|end|>` spans (including `<|end|>` and
/// any `<think>` / `</think>` tokens inside an assistant turn) with `1.0`.
/// Masks all `<|bos|>`, `<|eos|>`, `<|system|>`, `<|user|>`, prompt content, prompt `<|end|>`,
/// and `<|assistant|>` header tokens with `0.0`.
pub fn build_sft_mask(ids: &[u32]) -> Vec<f32> {
    let mut mask = Vec::with_capacity(ids.len());
    let mut in_assistant = false;

    for &tok in ids {
        match tok {
            SPECIAL_BOS | SPECIAL_EOS | SPECIAL_SYSTEM | SPECIAL_USER => {
                in_assistant = false;
                mask.push(0.0);
            }
            SPECIAL_ASSISTANT => {
                in_assistant = true;
                mask.push(0.0);
            }
            SPECIAL_END => {
                if in_assistant {
                    mask.push(1.0);
                    in_assistant = false;
                } else {
                    mask.push(0.0);
                }
            }
            _ => {
                mask.push(if in_assistant { 1.0 } else { 0.0 });
            }
        }
    }
    mask
}

/// Shifted next-token SFT sample `(input_ids, target_ids, assistant_mask)`.
#[derive(Clone, Debug, PartialEq)]
pub struct SftSample {
    pub input_ids: Vec<u32>,
    pub target_ids: Vec<u32>,
    pub assistant_mask: Vec<f32>,
}

impl SftSample {
    /// Build a shifted SFT sample from a complete conversation token sequence.
    pub fn from_tokens(ids: &[u32]) -> Self {
        assert!(
            ids.len() >= 2,
            "SFT conversation must have at least 2 tokens"
        );
        let full_mask = build_sft_mask(ids);
        let n = ids.len() - 1;
        Self {
            input_ids: ids[..n].to_vec(),
            target_ids: ids[1..].to_vec(),
            assistant_mask: full_mask[1..].to_vec(),
        }
    }

    /// Format optional `<|system|>` plus alternating `(<|user|>, <|assistant|>)` turns into a
    /// BOS-prefixed shifted `SftSample` matching `dataset_manifest.conversation`.
    pub fn from_turns(system: Option<&[u32]>, turns: &[(&[u32], &[u32])]) -> Self {
        Self::try_from_turns(system, turns).expect("invalid SFT conversation")
    }

    /// Validate content before inserting any ChatML delimiters. Think tags are legal.
    pub fn try_from_turns(
        system: Option<&[u32]>,
        turns: &[(&[u32], &[u32])],
    ) -> Result<Self, String> {
        if turns.is_empty() {
            return Err("SFT conversation requires at least one turn".into());
        }
        let mut ids = vec![SPECIAL_BOS];
        let mut append = |role: u32, body: &[u32]| -> Result<(), String> {
            if body.is_empty() {
                return Err(format!("empty message for role {role}"));
            }
            if let Some(id) = body.iter().find(|&&id| id <= SPECIAL_END) {
                return Err(format!(
                    "reserved control ID {id} in content for role {role}"
                ));
            }
            ids.push(role);
            ids.extend_from_slice(body);
            ids.push(SPECIAL_END);
            Ok(())
        };
        if let Some(sys) = system {
            append(SPECIAL_SYSTEM, sys)?;
        }
        for &(user_toks, asst_toks) in turns {
            append(SPECIAL_USER, user_toks)?;
            append(SPECIAL_ASSISTANT, asst_toks)?;
        }
        Ok(Self::from_tokens(&ids))
    }

    /// Pack already-shifted conversations into a fixed `context` window (BOS-padded, masked 0.0).
    /// Each document shifts independently so a later `<|bos|>` is never a supervised target.
    pub fn pack(samples: &[SftSample], context: usize) -> Self {
        assert!(context >= 2, "packed context must be at least 2");
        let mut input_ids = Vec::with_capacity(context);
        let mut target_ids = Vec::with_capacity(context);
        let mut assistant_mask = Vec::with_capacity(context);

        for s in samples {
            assert_eq!(s.input_ids.len(), s.target_ids.len());
            assert_eq!(s.input_ids.len(), s.assistant_mask.len());
            assert!(
                input_ids.len() + s.input_ids.len() <= context,
                "packed samples exceed context ({} + {} > {})",
                input_ids.len(),
                s.input_ids.len(),
                context
            );
            input_ids.extend_from_slice(&s.input_ids);
            target_ids.extend_from_slice(&s.target_ids);
            assistant_mask.extend_from_slice(&s.assistant_mask);
        }

        let pad = context - input_ids.len();
        input_ids.resize(input_ids.len() + pad, SPECIAL_BOS);
        target_ids.resize(target_ids.len() + pad, SPECIAL_BOS);
        assistant_mask.resize(assistant_mask.len() + pad, 0.0);

        Self {
            input_ids,
            target_ids,
            assistant_mask,
        }
    }
}

/// Prepare full copy rows for temperature scaling and constrained replay.
/// alpha is the final two-head blend [B,T,S] over source positions, after
/// Witness and legality masking. Repeated source IDs must add their masses.
/// Use response chunks here to bound the [B*T,V] allocation.
pub fn with_vocab_copy_mass(
    mut ptr: CopyDocOutput,
    source_ids: Tensor<2, Int>,
    alpha: Tensor<3>,
    vocab: usize,
) -> CopyDocOutput {
    let [b, t, s] = alpha.dims();
    assert_eq!(ptr.pre_gate.dims(), [b, t]);
    assert_eq!(source_ids.dims(), [b, s]);
    let (indices, invalid) = safe_targets(source_ids, vocab);
    let indices = indices.unsqueeze_dim::<3>(1).expand([b, t, s]);
    let alpha = alpha.mask_fill(invalid.unsqueeze_dim::<3>(1), 0.0);
    ptr.target_mass = Tensor::<3>::zeros([b, t, vocab], &alpha.device())
        .scatter(2, indices, alpha, IndexingUpdateOp::Add)
        .reshape([b * t, vocab]);
    ptr
}

/// Project the source sequence once. Unlike the selected-target CE pointer,
/// replay needs the blended alignment for every source, including duplicates.
/// Each contiguous chunk needs just one extra row for the raw Witness lag.
pub(crate) struct ReplayPointer<'a> {
    ptr: &'a DualCopyDoc,
    layout: &'a DocumentLayout,
    row: usize,
    ids: Tensor<2, Int>,
    key_t: Tensor<3>,
    value: Tensor<3>,
    query: Tensor<3>,
    ctrl: Tensor<2>,
}

/// Model-independent features shared by current and frozen pointer rows.
/// All matrices span at most (chunk + 1) queries by context sources.
pub(crate) struct ReplayMasks {
    start: usize,
    legal: Tensor<3>,
    same: Tensor<3>,
    two: Tensor<3>,
    dist: Tensor<3>,
    diagonal: Tensor<3>,
    confirmed: Tensor<3>,
    prev_count: Tensor<3>,
    present: Tensor<2>,
}

impl<'a> ReplayPointer<'a> {
    pub(crate) fn new(
        ptr: &'a DualCopyDoc,
        h: Tensor<2>,
        layout: &'a DocumentLayout,
        row: usize,
    ) -> Self {
        let t = layout.seq_len;
        let dev = h.device();
        let heads = |x: Tensor<2>| x.reshape([t, 2, 32]).swap_dims(0, 1);
        let query = layers::rms_norm_unit_3d(heads(ptr.q.forward_2d(h.clone(), false)))
            * ptr.qn_w.val().reshape([2, 1, 32]);
        let keys = layers::rms_norm_unit_3d(heads(ptr.k.forward_2d(h.clone(), false)))
            * ptr.kn_w.val().reshape([2, 1, 32]);
        let key_t = Tensor::cat(
            vec![Tensor::zeros([2, 1, 32], &dev), keys.narrow(1, 0, t - 1)],
            1,
        )
        .swap_dims(1, 2);
        let ids = crate::generate::token_tensor(&layout.ids_cpu[row * t..(row + 1) * t], 1, &dev);
        Self {
            ptr,
            layout,
            row,
            ids,
            key_t,
            query,
            value: heads(ptr.v.forward_2d(h.clone(), false)),
            ctrl: ptr.head_ctrl.forward_2d(h, false),
        }
    }

    pub(crate) fn masks(&self, start: usize, n: usize) -> ReplayMasks {
        let ptr = self.ptr;
        let dev = self.ids.device();
        let t = self.layout.seq_len;
        let m = n + 1;
        let log_dist: Vec<_> = (0..t).map(|d| (d as f32).ln_1p()).collect();
        let mut legal = vec![0.0f32; m * t];
        let mut same = vec![0.0f32; m * t];
        let mut two = vec![0.0f32; m * t];
        let mut dist = vec![0.0f32; m * t];
        let mut diagonal = vec![0.0f32; m * t];
        let mut confirmed = vec![0.0f32; n * t];
        let mut counts = vec![0.0f32; m];
        let row = self.row * t..(self.row + 1) * t;
        let x = &self.layout.ids_cpu[row.clone()];
        let prev = &self.layout.prev_cpu[row.clone()];
        let prev2 = &self.layout.prev2_cpu[row.clone()];
        let docs = &self.layout.docs_cpu[row];
        for (r, col) in (start - 1..start + n).enumerate() {
            for s in 0..=col {
                if x[col] == ptr.bos_id
                    || x[s] == ptr.bos_id
                    || x[s] == ptr.missing_id
                    || prev[s] == ptr.missing_id
                    || docs[col] != docs[s]
                {
                    continue;
                }
                let at = r * t + s;
                legal[at] = 1.0;
                counts[r] += 1.0;
                dist[at] = log_dist[col - s];
                diagonal[at] = (col == s) as u8 as f32;
                if x[col] == prev[s] && prev[s] != ptr.bos_id {
                    same[at] = 1.0;
                    if prev2[s] != ptr.missing_id {
                        two[at] = (prev[col] == prev2[s]) as u8 as f32;
                        if r > 0 {
                            confirmed[at - t] = 1.0;
                        }
                    }
                }
            }
        }
        let mask = |values| Tensor::<3>::from_data(TensorData::new(values, [1, m, t]), &dev);
        let legal = mask(legal);
        let present = Tensor::<2>::from_data(
            TensorData::new(counts[1..].iter().map(|&x| x.min(1.0)).collect(), [n, 1]),
            &dev,
        );
        let prev_count =
            Tensor::<3>::from_data(TensorData::new(counts[..n].to_vec(), [1, n, 1]), &dev);
        let confirmed = Tensor::<3>::from_data(TensorData::new(confirmed, [1, n, t]), &dev);
        ReplayMasks {
            start,
            legal,
            same: mask(same),
            two: mask(two),
            dist: mask(dist),
            diagonal: mask(diagonal),
            confirmed,
            prev_count,
            present,
        }
    }

    pub(crate) fn chunk(
        &self,
        hidden: Tensor<2>,
        mask: &ReplayMasks,
        vocab: usize,
    ) -> CopyDocOutput {
        let ptr = self.ptr;
        let dev = hidden.device();
        let t = self.layout.seq_len;
        let n = hidden.dims()[0];
        let m = n + 1;
        let q = self.query.clone().narrow(1, mask.start - 1, m);
        let ctrl = self.ctrl.clone().narrow(0, mask.start - 1, m);
        let legal = mask.legal.clone();
        let confirmed = mask.confirmed.clone();
        let present = mask.present.clone();
        let rec = ctrl
            .clone()
            .slice([0..m, 1..3])
            .transpose()
            .reshape([2, m, 1])
            .tanh()
            * 2.0;
        let self_bias = Tensor::cat(
            vec![
                ctrl.clone().slice([0..m, 3..4]).reshape([1, m, 1]),
                ptr.self_bias_1.val().reshape([1, 1, 1]).repeat_dim(1, m),
            ],
            0,
        )
        .tanh()
            * 2.0;
        let scale = ptr
            .log_scale
            .val()
            .clamp(0.125f32.ln(), 4.0f32.ln())
            .exp()
            .reshape([2, 1, 1])
            / 32.0f32.sqrt();
        let scores = q.clone().matmul(self.key_t.clone()) * scale
            + mask.same.clone() * ptr.beta1.val().reshape([2, 1, 1])
            + mask.two.clone() * ptr.beta2.val().reshape([2, 1, 1])
            + rec * mask.dist.clone()
            + self_bias * mask.diagonal.clone()
            + (legal.clone().neg() + 1.0) * -1.0e9;

        // Witness consumes the uncorrected row at (q-1, s-1), never its own output.
        let prior = scores.clone().slice([0..2, 0..n, 0..t]);
        let shift = prior.clone().detach().max_dim(2);
        let normalizer = (prior.clone() - shift.clone()).exp().sum_dim(2).log() + shift;
        let raw = (prior - normalizer).exp() * legal.clone().slice([0..1, 0..n, 0..t]);
        let shifted = Tensor::cat(
            vec![
                Tensor::zeros([2, n, 1], &dev),
                raw.slice([0..2, 0..n, 0..t - 1]),
            ],
            2,
        );
        let ratio = shifted * mask.prev_count.clone() * confirmed.clone();
        let local =
            (ratio.clone().log1p() - std::f32::consts::LN_2).clamp_max(3.0) * confirmed.clone();
        let lifts = (ratio.sum_dim(2).log1p() - confirmed.sum_dim(2).log1p()).clamp(-3.0, 3.0);
        let credit = Tensor::cat(
            vec![ptr.witness0.credit.val(), ptr.witness1.credit.val()],
            0,
        )
        .reshape([2, 1, 1]);
        let corrected = scores.slice([0..2, 1..m, 0..t]) + local * credit;
        let peaks =
            corrected.clone().max_dim(2).clamp(-1e4, 1e4) * present.clone().reshape([1, n, 1]);
        let alpha = softmax(corrected, 2) * legal.slice([0..1, 1..m, 0..t]);
        let sharp =
            alpha.clone().max_dim(2).clamp_min(1e-6).log() * present.clone().reshape([1, n, 1]);
        let ctx = alpha.clone().matmul(self.value.clone());
        let head = |z: &Tensor<3>, j: usize| {
            let width = z.dims()[2];
            z.clone()
                .slice([j..j + 1, 0..n, 0..width])
                .reshape([n, width])
        };
        let scalar = |z: Tensor<1>, j: usize| z.narrow(0, j, 1).reshape([1, 1]);
        let mut mix = ctrl.slice([1..m, 0..1]);
        for (i, stat) in [&peaks, &sharp, &lifts].into_iter().enumerate() {
            mix = mix + (head(stat, 0) - head(stat, 1)) * scalar(ptr.u_cmp.val(), i);
        }
        let verification = ptr.v5.as_ref().map(|p| {
            let c = layers::rms_norm_unit_3d(ctx.clone());
            let phi =
                (q.slice([0..2, 1..m, 0..32]) * c.clone() * p.w_ver.val().reshape([2, 1, 32]))
                    .sum_dim(2)
                    * present.clone().reshape([1, n, 1])
                    / 32.0f32.sqrt();
            let psi = (head(&c, 0) * head(&c, 1) * p.w_agr.val().reshape([1, 32])).sum_dim(1)
                * present.clone()
                / 32.0f32.sqrt();
            mix = mix.clone() + head(&phi, 0) * scalar(p.v_mix.val(), 0)
                - head(&phi, 1) * scalar(p.v_mix.val(), 1);
            (p, phi, psi)
        });
        let pi = burn::tensor::activation::sigmoid(mix);
        let other = pi.clone().neg() + 1.0;
        let blend = |z: &Tensor<3>| pi.clone() * head(z, 0) + other.clone() * head(z, 1);
        let gate_input = Tensor::cat(vec![hidden, head(&ctx, 0), head(&ctx, 1), blend(&peaks)], 1);
        let mut gate = ptr.gate.forward_2d(gate_input, false)
            + pi.clone() * (head(&lifts, 0) * ptr.witness0.trust.val().reshape([1, 1]))
            + other.clone() * (head(&lifts, 1) * ptr.witness1.trust.val().reshape([1, 1]))
            + head(&sharp, 0) * scalar(ptr.w_sharp.val(), 0)
            + head(&sharp, 1) * scalar(ptr.w_sharp.val(), 1);
        if let Some((p, phi, psi)) = verification {
            gate = gate
                + pi.clone() * (head(&phi, 0) * scalar(p.v_gate.val(), 0))
                + other.clone() * (head(&phi, 1) * scalar(p.v_gate.val(), 1))
                + psi * p.v_agr_gate.val().reshape([1, 1]);
        }

        let enabled = present.reshape([1, n]);
        with_vocab_copy_mass(
            CopyDocOutput {
                pre_gate: gate.reshape([1, n]),
                target_mass: enabled.clone(),
                enabled,
                guard_weight: ptr.confidence.val(),
            },
            self.ids.clone(),
            blend(&alpha).reshape([1, n, t]),
            vocab,
        )
    }
}

/// Stable logaddexp for the gated language and copy terms. Neither an empty
/// support entry nor a disabled pointer may take log(0) on the backward path.
fn mix_logp(
    base: Tensor<2>,
    mass: Tensor<2>,
    pre_gate: Tensor<2>,
    disabled: Tensor<2, Bool>,
    guard_weight: Tensor<1>,
    peak_logp: Tensor<2>,
) -> Tensor<2> {
    let guard = (peak_logp.detach().clamp(-12.0, 0.0) + 3.0) / 3.0;
    let gate = (pre_gate + guard * guard_weight.reshape([1, 1])).mask_fill(disabled.clone(), 0.0);
    let a = base + log_sigmoid(gate.clone().neg()).mask_fill(disabled.clone(), 0.0);
    let mass = mass.mask_fill(disabled, 0.0);
    let empty = mass.clone().equal_elem(0.0);
    let b = (mass.mask_fill(empty.clone(), 1.0).log() + log_sigmoid(gate))
        .mask_fill(empty, f32::NEG_INFINITY);
    let shift = a.clone().detach().max_pair(b.clone().detach());
    ((a - shift.clone()).exp() + (b - shift.clone()).exp()).log() + shift
}

struct PolicyScores {
    mix: Tensor<2>,
    base: Tensor<2>,
    weights: Tensor<2>,
    z_sum: Tensor<1>,
}

struct PolicyFilter<'a> {
    excluded: Tensor<2, Bool>,
    // Collect only the current response chunk when the caller needs exact KL.
    rows: Option<&'a mut Vec<Tensor<2>>>,
}

/// Shared chunked projection for SFT and replay. Use the same FP32 log
/// normalizer for the chosen logit, detached confidence feature and z-loss.
#[allow(clippy::too_many_arguments)]
fn score_policy(
    h: Tensor<3>,
    emb_weight: Tensor<2>,
    targets: Tensor<2, Int>,
    ptr: Option<CopyDocOutput>,
    valid_mask: Tensor<2>,
    ce_chunk: usize,
    temperature: f32,
    amp_f16: bool,
    z_loss: f32,
    mut filter: Option<PolicyFilter<'_>>,
) -> PolicyScores {
    let [b, t, d] = h.dims();
    let m = b * t;
    let [vocab, width] = emb_weight.dims();
    assert!(m > 0 && width == d, "invalid projection dimensions");
    assert_eq!(targets.dims(), [b, t]);
    assert_eq!(valid_mask.dims(), [b, t]);
    assert!(
        temperature > 0.0 && temperature <= 10.0,
        "temperature must be in (0, 10]"
    );
    let renormalize = temperature != 1.0 || filter.is_some();
    let (y_safe, invalid) = safe_targets(targets, vocab);
    let weights = valid_mask.mask_fill(invalid, 0.0);
    let inactive = weights.clone().equal_elem(0.0);
    // Match chunked_copy_ce. A half-precision output can overflow before
    // logsumexp gets a chance to shift the logits.
    let (h, emb_weight) = if amp_f16 {
        (h.cast(FloatDType::F32), emb_weight.cast(FloatDType::F32))
    } else {
        (h, emb_weight)
    };
    let hidden = h
        .mask_fill(inactive.clone().unsqueeze_dim::<3>(2), 0.0)
        .reshape([m, d]);
    let y = y_safe.reshape([m, 1]);
    let w = emb_weight.transpose();
    let ptr = ptr.map(|p| {
        assert_eq!(p.pre_gate.dims(), [b, t]);
        assert_eq!(p.enabled.dims(), [b, t]);
        let disabled = p.enabled.equal_elem(0.0).bool_or(inactive.clone());
        let mass = if p.target_mass.dims() == [b, t] {
            assert!(
                !renormalize,
                "temperature scaling or constrained replay requires copy mass for every ID [B*T,V]"
            );
            p.target_mass.reshape([m, 1])
        } else {
            assert_eq!(
                p.target_mass.dims(),
                [m, vocab],
                "invalid vocabulary copy mass"
            );
            p.target_mass
        };
        (
            p.pre_gate.reshape([m, 1]),
            mass,
            disabled.reshape([m, 1]),
            p.guard_weight,
        )
    });

    let flat_weights = weights.clone().reshape([m, 1]);
    let mut z_sum = Tensor::<1>::zeros([1], &hidden.device());
    let chunk = ce_chunk.max(1).min(m);
    let mut mix_parts = Vec::with_capacity(m.div_ceil(chunk));
    let mut base_parts = Vec::with_capacity(m.div_ceil(chunk));
    for start in (0..m).step_by(chunk) {
        let end = (start + chunk).min(m);
        let hc = hidden.clone().slice([start..end, 0..d]);
        let yc = y.clone().slice([start..end, 0..1]);
        let logits = hc.matmul(w.clone());
        let peak = logits.clone().detach().max_dim(1);
        let shifted = logits - peak.clone();
        let log_sum = shifted.clone().exp().sum_dim(1).log();
        if z_loss > 0.0 {
            let wc = flat_weights.clone().slice([start..end, 0..1]);
            z_sum = z_sum + ((peak + log_sum.clone()).powf_scalar(2.0) * wc * z_loss).sum();
        }
        // At T=1 only one logit and one copy mass are needed per row.
        let base = if renormalize {
            shifted - log_sum.clone()
        } else {
            shifted.gather(1, yc.clone()) - log_sum.clone()
        };
        let mix = if let Some((gate, mass, disabled, guard)) = &ptr {
            let cols = mass.dims()[1];
            let mc = mass.clone().slice([start..end, 0..cols]);
            let mc = if !renormalize && cols > 1 {
                mc.gather(1, yc.clone())
            } else {
                mc
            };
            mix_logp(
                base.clone(),
                mc,
                gate.clone().slice([start..end, 0..1]),
                disabled.clone().slice([start..end, 0..1]),
                guard.clone(),
                log_sum.neg(),
            )
        } else {
            base.clone()
        };
        // The filtered replay API needs only the mixture. Gather the action
        // and calculate KL from the very same normalized rows.
        if let Some(filter) = &mut filter {
            let scaled = (mix / temperature).mask_fill(filter.excluded.clone(), f32::NEG_INFINITY);
            let law = log_softmax(scaled, 1);
            mix_parts.push(law.clone().gather(1, yc));
            if let Some(rows) = &mut filter.rows {
                rows.push(law);
            }
            continue;
        }
        let select = |lp: Tensor<2>| {
            if !renormalize {
                return lp;
            }
            log_softmax(lp / temperature, 1).gather(1, yc.clone())
        };
        let base = select(base);
        if ptr.is_some() {
            mix_parts.push(select(mix));
        }
        base_parts.push(base);
    }
    let finish = |parts| {
        Tensor::cat(parts, 0)
            .reshape([b, t])
            .mask_fill(inactive.clone(), 0.0)
    };
    let (mix, base) = if filter.is_some() {
        let mix = finish(mix_parts);
        (mix.clone(), mix)
    } else {
        let base = finish(base_parts);
        let mix = if ptr.is_some() {
            finish(mix_parts)
        } else {
            base.clone()
        };
        (mix, base)
    };
    PolicyScores {
        mix,
        base,
        weights,
        z_sum,
    }
}

/// Differentiable, unfiltered (mixture, base) log probabilities [B,T], zero
/// outside the valid targets. DualCopyDoc::forward supplies the exact selected
/// mass at T=1. For T != 1 use with_vocab_copy_mass to provide the summed
/// mass of all source IDs [B*T,V]. A single selected mass cannot determine the
/// temperature normalizer. The other pointer fields retain their usual shapes.
#[allow(clippy::too_many_arguments)]
pub fn policy_mixture_logprobs(
    h: Tensor<3>,
    emb_weight: Tensor<2>,
    targets: Tensor<2, Int>,
    ptr: Option<CopyDocOutput>,
    valid_mask: Tensor<2>,
    ce_chunk: usize,
    temperature: f32,
    amp_f16: bool,
) -> (Tensor<2>, Tensor<2>) {
    let scores = score_policy(
        h,
        emb_weight,
        targets,
        ptr,
        valid_mask,
        ce_chunk,
        temperature,
        amp_f16,
        0.0,
        None,
    );
    (scores.mix, scores.base)
}

/// Stage 3 assistant-only CE. Use base_anchor=0.12 and z_loss=0 for the
/// production recipe. Build the pointer with the same labels and dropout off.
/// Returns a differentiable total and detached mean mixture/base NLLs.
#[allow(clippy::too_many_arguments)]
pub fn sft_mixture_ce_loss(
    h: Tensor<3>,
    emb_weight: Tensor<2>,
    targets: Tensor<2, Int>,
    ptr: Option<CopyDocOutput>,
    assistant_mask: Tensor<2>,
    ce_chunk: usize,
    base_anchor: f32,
    z_loss: f32,
    amp_f16: bool,
) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let has_ptr = ptr.is_some();
    let scores = score_policy(
        h,
        emb_weight,
        targets,
        ptr,
        assistant_mask,
        ce_chunk,
        1.0,
        amp_f16,
        z_loss,
        None,
    );
    let denom = scores.weights.clone().sum().clamp_min(1.0);
    let nll = |lp: Tensor<2>| (lp.neg() * scores.weights.clone()).sum() / denom.clone();
    let mix = nll(scores.mix);
    let base = if has_ptr {
        nll(scores.base)
    } else {
        mix.clone()
    };
    let mut total = mix.clone();
    if has_ptr && base_anchor != 0.0 {
        total = total + base.clone() * base_anchor;
    }
    if z_loss > 0.0 {
        total = total + scores.z_sum / denom;
    }
    (total, mix.detach(), base.detach())
}

/// Base-only masked CE, also used by the independent causal MTP head.
pub fn sft_masked_ce_loss(
    h: Tensor<3>,
    emb_weight: Tensor<2>,
    targets: Tensor<2, Int>,
    assistant_mask: Tensor<2>,
    ce_chunk: usize,
    z_loss: f32,
    amp_f16: bool,
) -> Tensor<1> {
    sft_mixture_ce_loss(
        h,
        emb_weight,
        targets,
        None,
        assistant_mask,
        ce_chunk,
        0.0,
        z_loss,
        amp_f16,
    )
    .0
}

// ============================================================================
// Stage 4: Dr.GRPO RLVR Policy Objective & Exact FP32 Replay Log-Probs
// ============================================================================

/// Hyperparameters for Stage 4 Dr.GRPO RLVR objective.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrGrpoConfig {
    pub clip_low: f32,
    pub clip_high: f32,
    pub kl_beta: f32,
    pub max_completion_tokens: usize,
}

impl Default for DrGrpoConfig {
    fn default() -> Self {
        Self {
            clip_low: 0.2,
            clip_high: 0.28,
            kl_beta: 0.02,
            max_completion_tokens: 256,
        }
    }
}

/// Outputs of `drgrpo_policy_loss`: differentiable total loss plus detached diagnostics.
#[derive(Clone, Debug)]
pub struct DrGrpoMetrics {
    /// Differentiable loss normalized by global active samples times the fixed horizon.
    pub loss: Tensor<1>,
    /// Detached clipped surrogate policy loss `[1]`.
    pub surrogate_loss: Tensor<1>,
    /// Detached mean exact KL or sampled k3 over valid response tokens.
    pub kl_div: Tensor<1>,
    /// Detached fraction of valid response tokens hitting asymmetric clip bounds `[1]`.
    pub clip_frac: Tensor<1>,
    /// Detached mean importance ratio over valid response tokens `[1]`.
    pub mean_ratio: Tensor<1>,
}

/// Exact unbiased Dr.GRPO group-relative advantages: `r_i - mean_group(r)` with NO std division.
/// Zero-variance groups yield exact `0.0` advantages.
pub fn drgrpo_group_advantages(rewards: &[f32], group_size: usize) -> Vec<f32> {
    drgrpo_filter_active_groups(rewards, group_size).0
}

/// Returns one centered advantage per sample, one live flag per prompt group,
/// and the total sample count across live groups. Filter WHOLE groups before
/// replay and KL, even when beta > 0. Skip the update when the count is zero.
pub fn drgrpo_filter_active_groups(
    rewards: &[f32],
    group_size: usize,
) -> (Vec<f32>, Vec<bool>, usize) {
    assert!(group_size >= 2, "Dr.GRPO requires group_size >= 2");
    assert!(
        !rewards.is_empty() && rewards.len().is_multiple_of(group_size),
        "rewards length ({}) must be a positive multiple of group_size ({})",
        rewards.len(),
        group_size
    );
    assert!(
        rewards.iter().all(|r| r.is_finite()),
        "Dr.GRPO rewards must be finite"
    );

    let mut out = Vec::with_capacity(rewards.len());
    let mut active = Vec::with_capacity(rewards.len() / group_size);
    let mut samples = 0;
    for group in rewards.chunks_exact(group_size) {
        let mut r_min = f32::INFINITY;
        let mut r_max = f32::NEG_INFINITY;
        let mut sum = 0.0f64;
        for &r in group {
            if r < r_min {
                r_min = r;
            }
            if r > r_max {
                r_max = r;
            }
            sum += r as f64;
        }
        active.push(r_max != r_min);
        if r_max == r_min {
            out.resize(out.len() + group_size, 0.0f32);
        } else {
            samples += group_size;
            let mean = sum / (group_size as f64);
            for &r in group {
                out.push(((r as f64) - mean) as f32);
            }
        }
    }
    (out, active, samples)
}

/// expm1(delta) - delta, with a series near zero to avoid FP32 cancellation.
fn sampled_k3(delta: Tensor<2>) -> Tensor<2> {
    let small = delta.clone().abs().lower_elem(0.01);
    let x = delta.clone().mask_fill(small.clone().bool_not(), 0.0);
    let series = x.clone() * x.clone() * (x.clone() * (x / 24.0 + 1.0 / 6.0) + 0.5);
    (delta.clone().exp() - 1.0 - delta).mask_where(small, series)
}

/// Single-batch compatibility wrapper. A sampled reference retains the legacy
/// k3 penalty. For exact reference KL use drgrpo_policy_loss_global.
pub fn drgrpo_policy_loss(
    new_logp: Tensor<2>,
    old_logp: Tensor<2>,
    ref_logp: Option<Tensor<2>>,
    advantages: Tensor<1>,
    response_mask: Tensor<2>,
    cfg: &DrGrpoConfig,
) -> DrGrpoMetrics {
    let b = new_logp.dims()[0];
    drgrpo_policy_loss_global(
        new_logp,
        old_logp,
        ref_logp,
        advantages,
        response_mask,
        b,
        None,
        cfg,
    )
}

/// Accumulate one microbatch from already filtered groups. Pass the same
/// global_active_samples to every microbatch in an optimizer step. Full KL
/// is differentiable KL(current || frozen reference) and takes precedence over
/// sampled reference scores. Without a reference k3 is diagnostic only.
#[allow(clippy::too_many_arguments)]
pub fn drgrpo_policy_loss_global(
    new_logp: Tensor<2>,
    old_logp: Tensor<2>,
    ref_logp: Option<Tensor<2>>,
    advantages: Tensor<1>,
    response_mask: Tensor<2>,
    global_active_samples: usize,
    full_kl_per_tok: Option<Tensor<2>>,
    cfg: &DrGrpoConfig,
) -> DrGrpoMetrics {
    let [b, t] = new_logp.dims();
    assert!(
        global_active_samples >= b,
        "active sample count below microbatch size"
    );
    assert!(b > 0 && t > 0, "empty sequence batch in drgrpo_policy_loss");
    assert_eq!(old_logp.dims(), [b, t], "old_logp shape mismatch");
    assert_eq!(advantages.dims(), [b], "advantages shape mismatch");
    assert_eq!(response_mask.dims(), [b, t], "response_mask shape mismatch");
    assert!(
        cfg.clip_low > 0.0 && cfg.clip_low < 1.0 && cfg.clip_high > 0.0 && cfg.clip_high < 1.0,
        "invalid clip bounds: ({}, {})",
        cfg.clip_low,
        cfg.clip_high
    );
    assert!(
        cfg.kl_beta >= 0.0 && cfg.kl_beta.is_finite(),
        "kl_beta must be finite and non-negative"
    );
    assert!(
        cfg.max_completion_tokens >= t,
        "max_completion_tokens ({}) must be >= response width ({})",
        cfg.max_completion_tokens,
        t
    );

    // Select before subtraction and exp. A product with a zero mask would
    // retain NaNs from padded -inf - -inf, including in the backward pass.
    let masked = response_mask.equal_elem(0.0);
    let valid = masked.clone().bool_not().float();
    let current = new_logp.mask_fill(masked.clone(), 0.0);
    let old = old_logp.detach().mask_fill(masked.clone(), 0.0);
    let delta = current.clone() - old;
    let ratio = delta.clone().exp();
    let clipped = ratio.clone().clamp(1.0 - cfg.clip_low, 1.0 + cfg.clip_high);
    let adv = advantages
        .detach()
        .reshape([b, 1])
        .expand([b, t])
        .mask_fill(masked.clone(), 0.0);
    let gain = (ratio.clone() * adv.clone()).min_pair(clipped.clone() * adv);
    let surr = gain.neg().mask_fill(masked.clone(), 0.0);

    let penalize = full_kl_per_tok.is_some() || ref_logp.is_some();
    let kl = if let Some(full) = full_kl_per_tok {
        assert_eq!(full.dims(), [b, t], "full KL shape mismatch");
        full.mask_fill(masked.clone(), 0.0)
    } else if let Some(reference) = ref_logp {
        assert_eq!(reference.dims(), [b, t], "ref_logp shape mismatch");
        sampled_k3(reference.detach().mask_fill(masked.clone(), 0.0) - current)
    } else {
        // Sampled KL(old || current), on samples drawn under the old law.
        sampled_k3(delta.detach())
    };

    let fixed_denom = global_active_samples as f32 * cfg.max_completion_tokens as f32;
    let total = if penalize && cfg.kl_beta > 0.0 {
        surr.clone() + kl.clone() * cfg.kl_beta
    } else {
        surr.clone()
    };
    let loss = total.sum() / fixed_denom;
    let surrogate_loss = surr.detach().sum() / fixed_denom;
    let valid_toks = valid.sum().clamp_min(1.0);
    let kl_div = kl.detach().sum() / valid_toks.clone();
    let ratio = ratio.detach();
    let clip_frac = ratio
        .clone()
        .not_equal(clipped.detach())
        .float()
        .mask_fill(masked.clone(), 0.0)
        .sum()
        / valid_toks.clone();
    let mean_ratio = ratio.mask_fill(masked, 0.0).sum() / valid_toks;

    DrGrpoMetrics {
        loss,
        surrogate_loss,
        kl_div,
        clip_frac,
        mean_ratio,
    }
}

/// FP32 chosen-token scores for the original, unfiltered base model.
pub fn sequence_logprobs(
    h: Tensor<3>,
    emb_weight: Tensor<2>,
    targets: Tensor<2, Int>,
    ce_chunk: usize,
) -> Tensor<2> {
    let mask = Tensor::<2>::ones(targets.dims(), &h.device());
    sequence_policy_logprobs(h, emb_weight, targets, None, mask, ce_chunk, 1.0)
}

/// FP32 replay of the untruncated policy used by Rust generation. As for
/// policy_mixture_logprobs, T != 1 needs full vocabulary copy rows.
pub fn sequence_policy_logprobs(
    h: Tensor<3>,
    emb_weight: Tensor<2>,
    targets: Tensor<2, Int>,
    ptr: Option<CopyDocOutput>,
    valid_mask: Tensor<2>,
    ce_chunk: usize,
    temperature: f32,
) -> Tensor<2> {
    policy_mixture_logprobs(
        h,
        emb_weight,
        targets,
        ptr,
        valid_mask,
        ce_chunk,
        temperature,
        false,
    )
    .0
}

/// Python Stage 4 policy_law replay. Supply copy mass [B*T,V] including
/// repeated source IDs summed into the same column. Default support removes
/// BOS and role delimiters while keeping EOS and END as legal stop tokens.
#[allow(clippy::too_many_arguments)]
pub fn sequence_filtered_policy_logprobs(
    h: Tensor<3>,
    emb_weight: Tensor<2>,
    targets: Tensor<2, Int>,
    ptr: Option<CopyDocOutput>,
    valid_mask: Tensor<2>,
    ce_chunk: usize,
    temperature: f32,
    allowed: Option<&[u32]>,
) -> Tensor<2> {
    filtered_scores(
        h,
        emb_weight,
        targets,
        ptr,
        valid_mask,
        ce_chunk,
        temperature,
        allowed,
        None,
    )
}

/// One bounded chunk of the same filtered policy, retaining its full law
/// for KL without repeating the vocabulary projection or pointer forward.
pub(crate) fn filtered_policy_chunk(
    h: Tensor<3>,
    emb_weight: Tensor<2>,
    targets: Tensor<2, Int>,
    ptr: Option<CopyDocOutput>,
    valid_mask: Tensor<2>,
) -> (Tensor<2>, Tensor<3>) {
    let [b, t, _] = h.dims();
    let vocab = emb_weight.dims()[0];
    let mut rows = Vec::with_capacity(1);
    let chosen = filtered_scores(
        h,
        emb_weight,
        targets,
        ptr,
        valid_mask,
        b * t,
        1.0,
        None,
        Some(&mut rows),
    );
    (chosen, rows.pop().unwrap().reshape([b, t, vocab]))
}

#[allow(clippy::too_many_arguments)]
fn filtered_scores(
    h: Tensor<3>,
    emb_weight: Tensor<2>,
    targets: Tensor<2, Int>,
    ptr: Option<CopyDocOutput>,
    valid_mask: Tensor<2>,
    ce_chunk: usize,
    temperature: f32,
    allowed: Option<&[u32]>,
    rows: Option<&mut Vec<Tensor<2>>>,
) -> Tensor<2> {
    let vocab = emb_weight.dims()[0];
    let mut excluded = vec![allowed.is_some(); vocab];
    if let Some(ids) = allowed {
        assert!(!ids.is_empty(), "empty rollout support");
        for &id in ids {
            assert!(
                id != SPECIAL_BOS && (id as usize) < vocab,
                "invalid rollout ID"
            );
            excluded[id as usize] = false;
        }
    } else {
        for id in FORBIDDEN_RESPONSE_IDS {
            if (id as usize) < vocab {
                excluded[id as usize] = true;
            }
        }
        assert!(excluded.contains(&false), "empty rollout support");
    }
    let mask = Tensor::<2, Bool>::from_data(TensorData::new(excluded, [1, vocab]), &h.device());
    score_policy(
        h,
        emb_weight,
        targets,
        ptr,
        valid_mask,
        ce_chunk,
        temperature,
        false,
        0.0,
        Some(PolicyFilter {
            excluded: mask,
            rows,
        }),
    )
    .mix
}

/// Compute KL(current || reference) from full normalized FP32 log laws.
/// Mask before KL arithmetic so padding and excluded IDs never yield 0 * NaN.
pub fn full_policy_kl(
    current: Tensor<3>,
    reference: Tensor<3>,
    valid_mask: Tensor<2>,
) -> Tensor<2> {
    let [b, t, vocab] = current.dims();
    assert_eq!(reference.dims(), [b, t, vocab]);
    assert_eq!(valid_mask.dims(), [b, t]);
    let invalid = valid_mask.equal_elem(0.0).unsqueeze_dim::<3>(2);
    let rows = |x: Tensor<3>| x.mask_fill(invalid.clone(), 0.0).reshape([b * t, vocab]);
    kl_rows(rows(current), rows(reference.detach())).reshape([b, t])
}

/// Check the log-probability part of behavior replay before the first PPO step.
/// Routing IDs, when available, must be checked separately by the rollout owner.
pub fn verify_replay_consistency(
    old_logp: &[f32],
    replayed_logp: &[f32],
    mask: &[f32],
    tol: f32,
) -> Result<f32, String> {
    if old_logp.len() != replayed_logp.len() || old_logp.len() != mask.len() {
        return Err("behavior replay length mismatch".into());
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err("behavior replay tolerance must be positive and finite".into());
    }
    let mut max_error = 0.0f32;
    let mut seen = false;
    for (i, &weight) in mask.iter().enumerate() {
        if weight == 0.0 {
            continue;
        }
        if weight != 1.0 {
            return Err(format!("invalid response mask at {i}"));
        }
        let diff = (replayed_logp[i] - old_logp[i]).abs();
        if !diff.is_finite() {
            return Err(format!("non-finite behavior replay error at token {i}"));
        }
        max_error = max_error.max(diff);
        seen = true;
    }
    if !seen {
        return Err("behavior replay has no valid tokens".into());
    }
    if max_error >= tol {
        return Err(format!(
            "behavior replay mismatch: max logp error {max_error} >= {tol}"
        ));
    }
    Ok(max_error)
}

/// Publish one self-contained KBIN. The standard weight keys remain readable
/// by inference. A single rename commits the original frozen policy, live
/// weights, optimizer and cursor together even on an interrupted overwrite.
pub(crate) fn save_rlvr_checkpoint(
    model: &KoraModel,
    reference: &KoraModel,
    loads: &KoraLoadStates,
    optim: &Optim510M,
    cursor: &[i32],
    path: &Path,
) -> Result<(), String> {
    use crate::kbin::{KbinPayload, collect_pytorch_weights};
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let mut name = path.as_os_str().to_owned();
    name.push(format!(
        ".rlvr.{}.{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let staging = Path::new(&name);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    fs::create_dir(staging).map_err(|e| format!("stage {}: {e}", staging.display()))?;
    let state = staging.join("optimizer.kbin");
    let result = optim.save_state(&state, cursor).and_then(|_| {
        KbinArchive::save_stream(path, |out| {
            // Routing loads are frozen throughout Stage 4. Serialize one
            // policy at a time and release it before reading optimizer slots.
            for (prefix, policy) in [("", model), ("reference:", reference)] {
                for (key, shape, payload) in collect_pytorch_weights(policy, loads) {
                    let name = format!("{prefix}{key}");
                    match payload {
                        KbinPayload::F32(v) => out.f32(&name, &shape, &v)?,
                        KbinPayload::I32(v) => out.i32(&name, &shape, &v)?,
                    }
                }
            }
            let archive = KbinArchive::load(&state).map_err(std::io::Error::other)?;
            for (key, tensor) in archive.tensors {
                match tensor.payload {
                    KbinPayload::F32(v) => out.f32(&key, &tensor.shape, &v)?,
                    KbinPayload::I32(v) => out.i32(&key, &tensor.shape, &v)?,
                }
            }
            Ok(())
        })
    });
    let _ = fs::remove_file(state);
    let _ = fs::remove_dir(staging);
    result.map(|_| ())
}

// ============================================================================
// CPU Verification Entry Point (Device::flex().autodiff(), 0% GPU)
// ============================================================================

#[derive(Module, Debug)]
struct HiddenProbe {
    h: Param<Tensor<3>>,
}

#[derive(Module, Debug)]
struct SftMiniNet {
    emb: Param<Tensor<2>>,
    block: FlashTransformerBlock,
    final_norm: RmsNorm,
    pointer: DualCopyDoc,
}

#[derive(Module, Debug)]
struct LogpProbe {
    logp: Param<Tensor<2>>,
}

/// Read the mini fixture directly. It includes both heads and teacher inputs,
/// and does not require the teacher model or its checkpoint.
struct MiniReference {
    archive: KbinArchive,
    dev: Device,
}

impl MiniReference {
    fn tensor<const D: usize>(&self, name: &str, dims: [usize; D]) -> Tensor<D> {
        let entry = self.archive.get(name);
        assert_eq!(entry.shape, dims, "shape of {name}");
        Tensor::from_data(TensorData::new(entry.as_f32().to_vec(), dims), &self.dev)
    }

    fn vector(&self, dst: &mut Param<Tensor<1>>, name: &str) {
        *dst = Param::initialized(dst.id, self.tensor(&format!("weight:{name}"), dst.dims()));
    }

    fn linear(&self, dst: &mut AmpLinear, name: &str) {
        let [input, output] = dst.weight.dims();
        let weight = self.tensor(&format!("weight:{name}.weight"), [output, input]);
        dst.weight = Param::initialized(dst.weight.id, weight.transpose());
        if let Some(bias) = dst.bias.as_mut() {
            self.vector(bias, &format!("{name}.bias"));
        }
    }

    fn block(&self, dst: &mut FlashTransformerBlock, prefix: &str) {
        for (name, norm) in [
            ("pre", &mut dst.pre),
            ("post", &mut dst.post),
            ("qn", &mut dst.qn),
            ("kn", &mut dst.kn),
        ] {
            self.vector(&mut norm.gamma, &format!("{prefix}.block.{name}.weight"));
        }
        for (name, layer) in [
            ("q", &mut dst.q),
            ("kv", &mut dst.kv),
            ("out", &mut dst.out),
            ("up", &mut dst.up),
            ("down", &mut dst.down),
        ] {
            self.linear(layer, &format!("{prefix}.block.{name}"));
        }
    }

    fn check<const D: usize>(&self, name: &str, value: Tensor<D>) -> f32 {
        let entry = self.archive.get(name);
        assert!(
            entry.shape == value.dims()
                || (entry.shape.is_empty() && value.dims().as_slice() == [1]),
            "shape mismatch for {name}"
        );
        let got: Vec<f32> = value.into_data().try_to_vec().unwrap();
        let expected = entry.as_f32();
        assert_eq!(got.len(), expected.len());
        let mut max_err = 0.0f32;
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            let err = (a - b).abs();
            assert!(err < 1e-4, "{name}[{i}] got {a}, expected {b}, error {err}");
            max_err = max_err.max(err);
        }
        max_err
    }
}

#[test]
fn flash_mlp_keeps_large_squared_activations_in_fp32() {
    let dev = Device::flex();
    let cfg = KoraConfig::mini(ArchMode::Full);
    let mut block = FlashTransformerBlock::new_xavier(&cfg, 1, &dev);
    block.up.weight = Initializer::Ones.init([cfg.d, 1], &dev);
    block.down.weight = Initializer::Constant { value: 0.5 }.init([1, cfg.d], &dev);
    // The up projection yields 256. Its square overflows FP16 before scaling by 0.5.
    let x = Tensor::full([1, 1, cfg.d], 256.0 / cfg.d as f32, &dev);
    let y = block.mlp(x, true).into_data().try_to_vec::<f32>().unwrap();
    assert_eq!(y, vec![32768.0; cfg.d]);
}

/// Check the PyTorch mini KoraFlash and causal MTP fixture on CPU in FP32.
/// This profile has two KV heads, unlike the teacher that produced the taps.
pub fn verify_koraflash_mtp_parity(ref_path: &Path) {
    let fixture = MiniReference {
        archive: KbinArchive::load(ref_path)
            .unwrap_or_else(|e| panic!("{}: {e}", ref_path.display())),
        dev: Device::flex(),
    };
    let dev = &fixture.dev;
    let archive = &fixture.archive;
    let mut cfg = KoraConfig::mini(ArchMode::Full);
    cfg.kv = 2;
    cfg.mem = 32;
    cfg.context = 64;
    cfg.enable_e2_sigreg = false;
    let d = cfg.d;
    let mut flash = KoraFlash::new(&cfg, dev);
    let mut mtp = MtpHead::new(&cfg, dev);
    assert_eq!(flash.param_count(), 54_236);
    assert_eq!(mtp.param_count(), 49_536);

    fixture.linear(&mut flash.fuse, "flash.fuse");
    flash.slot = Param::initialized(flash.slot.id, fixture.tensor("weight:flash.slot", [9, d]));
    fixture.vector(&mut flash.mask, "flash.mask");
    fixture.block(&mut flash.block, "flash");
    fixture.vector(&mut flash.final_norm.gamma, "flash.final.weight");
    fixture.linear(&mut flash.hint_gate, "flash.hint_gate");
    fixture.linear(&mut flash.survival, "flash.survival");
    fixture.vector(&mut mtp.hn.gamma, "mtp.hn.weight");
    fixture.vector(&mut mtp.en.gamma, "mtp.en.weight");
    fixture.linear(&mut mtp.fuse, "mtp.fuse");
    fixture.block(&mut mtp.block, "mtp");
    fixture.vector(&mut mtp.final_norm.gamma, "mtp.final.weight");

    let [b, t] = [2, 32];
    let ids = |name| -> Vec<u32> {
        let entry = archive.get(name);
        assert_eq!(entry.shape, [b, t]);
        entry.as_i32().iter().map(|&id| id as u32).collect()
    };
    let x = ids("input:x");
    let y = ids("input:y");
    let weight = fixture.tensor("weight:emb.weight", [cfg.vocab, d]);
    let rope = RopeTable::new(&cfg);
    // Python stores an extra position for the second island row.
    let extra = RopeTable::new(&KoraConfig {
        context: cfg.context + 1,
        ..cfg.clone()
    });
    let table = Tensor::<3>::from_data(
        TensorData::new(
            [extra.cos_cpu, extra.sin_cpu].concat(),
            [2, extra.context, extra.half_rope],
        ),
        dev,
    );
    fixture.check("buffer:flash.rope", table);
    let x_tensor = Tensor::<2, Int>::from_data(
        TensorData::new(archive.get("input:x").as_i32().to_vec(), [b, t]),
        dev,
    );
    fixture.check("ref:emb_out", embedding(weight.clone(), x_tensor));
    let layout = DocumentLayout::build(&x, &y, b, t, cfg.bos_id, cfg.vocab as u32, &rope, dev);
    assert_eq!(layout.docs_cpu, archive.get("ref:docs").as_i32());
    let rel: Vec<i32> = layout.rel_cpu.iter().map(|&v| v as i32).collect();
    assert_eq!(rel, archive.get("ref:rel").as_i32());
    let anchors = eligible_koraflash_anchors(&x, &y, &layout);
    let indices: Vec<_> = anchors
        .iter()
        .flat_map(|&(r, c)| [r as i32, c as i32])
        .collect();
    assert_eq!(anchors.len(), 56);
    assert_eq!(indices, archive.get("input:anchors").as_i32());
    let taps = fixture.tensor("ref:taps", [b, t, flash.n_taps, d]);
    let taps: Vec<_> = (0..flash.n_taps)
        .map(|i| {
            taps.clone()
                .slice([0..b, 0..t, i..i + 1, 0..d])
                .squeeze_dim::<3>(2)
        })
        .collect();
    let (keys, values) = flash.project_history(&taps, &layout, false);
    let k_err = fixture.check("ref:hist_k", keys);
    let v_err = fixture.check("ref:hist_v", values);
    let logits = flash.forward_anchors(&taps, &anchors, &layout, weight.clone(), &rope, false);
    let logits_err = fixture.check("ref:draft_logits", logits);
    let flash_loss = koraflash_ce_loss(
        &flash,
        &taps,
        &y,
        &anchors,
        &layout,
        weight.clone(),
        &rope,
        false,
    );
    let flash_ce_err = fixture.check("ref:flash_ce_loss", flash_loss);

    let hidden = fixture.tensor("ref:h_final", [b, t, d]);
    let emb = fixture.tensor("ref:emb_out", [b, t, d]);
    let draft = mtp.forward(hidden, emb, &layout, false);
    let mtp_err = fixture.check("ref:mtp_hidden", draft.clone());
    let valid = layout.valid_f.clone() * layout.canon_masks[0].clone().squeeze_dim::<2>(2);
    let valid: Vec<f32> = valid.into_data().try_to_vec().unwrap();
    let valid: Vec<_> = valid.into_iter().map(|v| v as i32).collect();
    assert_eq!(valid, archive.get("ref:mtp_valid").as_i32());
    // Exercise IGNORE before gather using the same valid set as PyTorch.
    let labels: Vec<_> = y
        .iter()
        .zip(&valid)
        .map(|(&id, &keep)| if keep == 1 { id as i32 } else { -100 })
        .collect();
    let labels = Tensor::<2, Int>::from_data(TensorData::new(labels, [b, t]), dev);
    let mtp_loss = mtp_ce_loss(draft, weight, labels, &layout, 17, 0.0, false);
    let mtp_ce_err = fixture.check("ref:mtp_ce_loss", mtp_loss);
    println!(
        "[PASS] PyTorch max abs errors: history K/V {k_err:.2e}/{v_err:.2e}, KoraFlash logits/CE {logits_err:.2e}/{flash_ce_err:.2e}, MTP hidden/CE {mtp_err:.2e}/{mtp_ce_err:.2e}"
    );
}

/// Hand-computable eight-token vocabulary. Exercise a copy hit, a miss,
/// a disabled pointer, three kinds of bad ID and a masked valid ID.
fn audit_policy_scores(dev: &Device) {
    let labels = Tensor::<2, Int>::from_data([[6, 5, 7, -100, -1, 8, 6]], dev);
    let valid = Tensor::<2>::from_data([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]], dev);
    let h = Tensor::<3>::zeros([1, 7, 1], dev).require_grad();
    let w = Tensor::<2>::from_data(
        [[0.0], [1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0]],
        dev,
    );
    let gate =
        Tensor::<2>::from_data([[0.2, 0.2, f32::NAN, 0.2, 0.2, 0.2, 0.2]], dev).require_grad();
    let mass =
        Tensor::<2>::from_data([[0.75, 0.0, f32::NAN, 0.1, 0.1, 0.1, 0.1]], dev).require_grad();
    let guard = Tensor::<1>::from_data([0.6f32], dev).require_grad();
    let pointer = || CopyDocOutput {
        pre_gate: gate.clone(),
        target_mass: mass.clone(),
        enabled: Tensor::<2>::from_data([[1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]], dev),
        guard_weight: guard.clone(),
    };
    let (total, mix, base) = sft_mixture_ce_loss(
        h.clone(),
        w.clone(),
        labels.clone(),
        Some(pointer()),
        valid.clone(),
        2,
        0.12,
        0.0,
        false,
    );
    let ln_v = 8.0f32.ln();
    let lambda = 1.0 / (1.0 + (-(0.2 + 0.6 * (3.0 - ln_v) / 3.0)).exp());
    let miss = (1.0 - lambda) / 8.0;
    let hit = miss + lambda * 0.75;
    let expected_mix = (ln_v - hit.ln() - miss.ln()) / 3.0;
    assert!((mix.into_scalar::<f32>() - expected_mix).abs() < 1e-5);
    assert!((base.into_scalar::<f32>() - ln_v).abs() < 1e-5);
    assert!((total.clone().into_scalar::<f32>() - expected_mix - 0.12 * ln_v).abs() < 1e-5);
    let grads = total.backward();
    let values = |x: Tensor<2>| x.into_data().try_to_vec::<f32>().unwrap();
    let dm = values(mass.grad(&grads).expect("missing copy mass gradient"));
    let dg = values(gate.grad(&grads).expect("missing gate gradient"));
    let dh = values(h.grad(&grads).expect("missing CE gradient").reshape([1, 7]));
    let dw: f32 = guard
        .grad(&grads)
        .expect("missing guard gradient")
        .into_scalar();
    assert!((dm[0] + lambda / (3.0 * hit)).abs() < 1e-5);
    assert!(dm[1..].iter().all(|&x| x == 0.0));
    assert!((dg[1] - lambda / 3.0).abs() < 1e-5);
    assert!(dg[2..].iter().all(|&x| x == 0.0));
    assert!(dw.is_finite() && dw != 0.0);
    // Detached ConfidenceGuard cannot add a derivative through tied maxima.
    assert!((dh[0] - (3.5 - 6.0) * (miss / hit + 0.12) / 3.0).abs() < 1e-5);
    assert!(dh[3..].iter().all(|&x| x == 0.0));

    let h = h.detach();
    let base_only = sft_masked_ce_loss(
        h.clone(),
        w.clone(),
        labels.clone(),
        valid.clone(),
        3,
        0.01,
        false,
    );
    assert!((base_only.into_scalar::<f32>() - ln_v - 0.01 * ln_v * ln_v).abs() < 1e-5);
    let plain = values(sequence_logprobs(h.clone(), w.clone(), labels.clone(), 2));
    assert_eq!(plain[3..6], [0.0; 3]);
    let replay = values(sequence_policy_logprobs(
        h,
        w,
        labels,
        Some(pointer()),
        valid,
        5,
        1.0,
    ));
    let expected = [
        hit.ln(),
        miss.ln(),
        -ln_v,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        f32::NAN,
    ];
    let mask = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(replay[3..], [0.0; 4]);
    verify_replay_consistency(&expected, &replay, &mask, 1e-5).unwrap();
    assert!(verify_replay_consistency(&[0.0], &[1e-4], &[1.0], 1e-4).is_err());
    assert!(verify_replay_consistency(&[f32::NAN], &[0.0], &[1.0], 1e-4).is_err());

    // T=0.5 squares the mixed probabilities before normalization. Default
    // ChatML support consists of 1, 5, 6 and 7 for this vocabulary.
    let filtered = |allowed: Option<&[u32]>| {
        let p = CopyDocOutput {
            pre_gate: Tensor::<2>::from_data([[0.2f32]], dev),
            target_mass: Tensor::<2>::zeros([1, 1], dev),
            enabled: Tensor::<2>::ones([1, 1], dev),
            guard_weight: guard.clone().detach(),
        };
        let p = with_vocab_copy_mass(
            p,
            Tensor::from_data([[6, 7, 6]], dev),
            Tensor::from_data([[[0.25f32, 0.25, 0.5]]], dev),
            8,
        );
        sequence_filtered_policy_logprobs(
            Tensor::zeros([1, 1, 1], dev),
            Tensor::zeros([8, 1], dev),
            Tensor::from_data([[6]], dev),
            Some(p),
            Tensor::ones([1, 1], dev),
            1,
            0.5,
            allowed,
        )
        .into_scalar::<f32>()
    };
    let other = miss + 0.25 * lambda;
    assert!(
        (filtered(None) - (hit * hit / (hit * hit + other * other + 2.0 * miss * miss)).ln()).abs()
            < 1e-5
    );
    assert!((filtered(Some(&[5, 6])) - (hit * hit / (hit * hit + miss * miss)).ln()).abs() < 1e-5);
    println!("[PASS] DualCopyDoc SFT, guard/mass gradients, safe targets, filtered FP32 replay");
}

fn audit_global_objective(dev: &Device, samples: usize) {
    let cfg = DrGrpoConfig {
        max_completion_tokens: 4,
        ..Default::default()
    };
    let denom = (samples * cfg.max_completion_tokens) as f32;
    let mask = Tensor::<2>::from_data([[1.0f32, 0.0]], dev);
    let current = Tensor::<2>::from_data([[-1.0, f32::NAN]], dev).require_grad();
    let old = Tensor::<2>::from_data([[-1.0, f32::NEG_INFINITY]], dev);
    let advantage = Tensor::<1>::from_data([-1.0f32], dev);
    let p = Tensor::<3>::from_data(
        [[
            [0.75f32.ln(), 0.25f32.ln(), f32::NEG_INFINITY],
            [f32::NAN; 3],
        ]],
        dev,
    )
    .require_grad();
    let q = Tensor::<3>::from_data(
        [[[0.5f32.ln(), 0.5f32.ln(), f32::NEG_INFINITY], [f32::NAN; 3]]],
        dev,
    );
    let full_kl = full_policy_kl(p.clone(), q, mask.clone());
    let kl = 0.75 * 1.5f32.ln() + 0.25 * 0.5f32.ln();
    let result = drgrpo_policy_loss_global(
        current.clone(),
        old,
        None,
        advantage.clone(),
        mask.clone(),
        samples,
        Some(full_kl),
        &cfg,
    );
    assert!((result.kl_div.into_scalar::<f32>() - kl).abs() < 1e-6);
    assert!(
        (result.loss.clone().into_scalar::<f32>() - (1.0 + cfg.kl_beta * kl) / denom).abs() < 1e-6
    );
    let grads = result.loss.backward();
    let dlp: Vec<f32> = current
        .grad(&grads)
        .unwrap()
        .into_data()
        .try_to_vec()
        .unwrap();
    let dp: Vec<f32> = p.grad(&grads).unwrap().into_data().try_to_vec().unwrap();
    assert!((dlp[0] - 1.0 / denom).abs() < 1e-6 && dlp[1] == 0.0);
    assert!((dp[0] - cfg.kl_beta * 0.75 * (1.0 + 1.5f32.ln()) / denom).abs() < 1e-6);
    assert!(dp[2..].iter().all(|&x| x == 0.0));

    // The negative-advantage branch must remain live past the old +20 cutoff.
    let lp = Tensor::<2>::from_data([[-1.0, f32::NAN]], dev).require_grad();
    let extreme = drgrpo_policy_loss_global(
        lp.clone(),
        Tensor::from_data([[-26.0, f32::NAN]], dev),
        None,
        advantage,
        mask,
        samples,
        None,
        &cfg,
    );
    let grad: Vec<f32> = lp
        .grad(&extreme.loss.backward())
        .unwrap()
        .into_data()
        .try_to_vec()
        .unwrap();
    assert!((grad[0] * denom / 25.0f32.exp() - 1.0).abs() < 1e-5 && grad[1] == 0.0);
    println!(
        "[PASS] Dr.GRPO global denominator, exact forward KL, masked NaN and extreme ratio gradients"
    );
}

/// Complete 0%-GPU CPU verification audit for Kora Post-Training Stages 2, 3, 4, and `MtpHead`.
pub fn run_posttrain_cpu_audit() {
    println!("=== Kora v3.0 Burn Post-Training CPU Audit (Device::flex, 0% GPU) ===");
    let dev = Device::flex().autodiff();
    dev.seed(4829);

    let cfg = KoraConfig::mini(ArchMode::Full);
    let rope = RopeTable::new(&cfg);

    // ------------------------------------------------------------------------
    // [CHECK 1/4] Stage 2 KoraFlash: census, grad flow, untouched hint_gate/survival, 4-step loss drop
    // ------------------------------------------------------------------------
    {
        let cfg_510m = KoraConfig::flagship_510m(ArchMode::Full, 4096);
        assert_eq!(
            KoraFlash::expected_param_count(&cfg_510m),
            6_892_188,
            "flagship 510M KoraFlash parameter count mismatch"
        );

        let mut flash = KoraFlash::new(&cfg, &dev);
        assert_eq!(
            flash.param_count(),
            KoraFlash::expected_param_count(&cfg),
            "mini KoraFlash live parameter count mismatch"
        );

        let hg_w_init: Vec<f32> = flash
            .hint_gate
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let hg_b_init: Vec<f32> = flash
            .hint_gate
            .bias
            .as_ref()
            .unwrap()
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let sv_w_init: Vec<f32> = flash
            .survival
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let sv_b_init: Vec<f32> = flash
            .survival
            .bias
            .as_ref()
            .unwrap()
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let b = 2usize;
        let t = 16usize;
        let mut ids_cpu = Vec::with_capacity(b * t);
        let mut targets_cpu = Vec::with_capacity(b * t);
        for row in 0..b {
            for col in 0..t {
                let tok = if col == 0 {
                    SPECIAL_BOS
                } else {
                    10 + (((row * 17 + col * 7) % 40) as u32)
                };
                ids_cpu.push(tok);
            }
        }
        for row in 0..b {
            for col in 0..t {
                let nxt = if col + 1 < t {
                    ids_cpu[row * t + col + 1]
                } else {
                    15 + (row as u32)
                };
                targets_cpu.push(nxt);
            }
        }

        let layout = DocumentLayout::build(
            &ids_cpu,
            &targets_cpu,
            b,
            t,
            cfg.bos_id,
            cfg.vocab as u32,
            &rope,
            &dev,
        );
        let anchors = eligible_koraflash_anchors(&ids_cpu, &targets_cpu, &layout);
        assert!(
            anchors.len() >= 20,
            "expected >= 20 eligible anchors, got {}",
            anchors.len()
        );

        let emb_weight =
            Tensor::<2>::random([cfg.vocab, cfg.d], Distribution::Normal(0.0, 0.25), &dev);
        let taps: Vec<Tensor<3>> = (0..flash.n_taps)
            .map(|_| {
                layers::rms_norm_unit_3d(Tensor::<3>::random(
                    [b, t, cfg.d],
                    Distribution::Normal(0.0, 1.0),
                    &dev,
                ))
            })
            .collect();

        // Single-step gradient audit
        let loss0 = koraflash_ce_loss(
            &flash,
            &taps,
            &targets_cpu,
            &anchors,
            &layout,
            emb_weight.clone(),
            &rope,
            false,
        );
        let loss0_val: f32 = loss0.clone().into_scalar();
        assert!(loss0_val.is_finite(), "non-finite KoraFlash loss0");

        // Even explicitly supplied stale anchors must not gather ignored IDs
        // or count them in either term of the teacher objective.
        let mut ignored = targets_cpu.clone();
        for (&(row, col), id) in anchors
            .iter()
            .zip([u32::MAX, (-100i32) as u32, cfg.vocab as u32])
        {
            ignored[row * t + col] = id;
        }
        assert_eq!(
            eligible_koraflash_anchors(&ids_cpu, &ignored, &layout),
            anchors[3..]
        );
        let draft = |labels: &[u32], subset: &[(usize, usize)]| {
            koraflash_ce_loss(
                &flash,
                &taps,
                labels,
                subset,
                &layout,
                emb_weight.clone(),
                &rope,
                false,
            )
            .into_scalar::<f32>()
        };
        let hard = draft(&targets_cpu, &anchors[3..4]);
        assert!((draft(&ignored, &anchors[..4]) - hard).abs() < 1e-5);
        // A one-hot teacher makes KL exactly the NLL of its chosen ID.
        // The ignored rows should be inert even with non-finite teacher scores.
        let mut alternate = targets_cpu.clone();
        let (row, col) = anchors[3];
        let id = (alternate[row * t + col] as usize + 1) % cfg.vocab;
        alternate[row * t + col] = id as u32;
        let mut teacher = vec![f32::NAN; 4 * cfg.vocab];
        teacher[3 * cfg.vocab..].fill(f32::NEG_INFINITY);
        teacher[3 * cfg.vocab + id] = 0.0;
        let teacher = Tensor::<2>::from_data(TensorData::new(teacher, [4, cfg.vocab]), &dev);
        let distilled = koraflash_distill_loss(
            &flash,
            &taps,
            &ignored,
            &anchors[..4],
            &layout,
            emb_weight.clone(),
            &rope,
            Some(teacher),
            0.25,
            false,
        );
        let expected = 0.75 * hard + 0.25 * draft(&alternate, &anchors[3..4]);
        assert!((distilled.into_scalar::<f32>() - expected).abs() < 1e-5);
        let scalar = |v: f32| Tensor::<1>::from_data([v], &dev);
        let joint = stage2_composite_loss(scalar(2.0), scalar(3.0), Some(scalar(5.0)));
        assert!((joint.into_scalar::<f32>() - 3.0).abs() < 1e-6);
        assert!(
            (stage2_composite_loss(scalar(2.0), scalar(3.0), None).into_scalar::<f32>() - 2.9)
                .abs()
                < 1e-6
        );

        let grads0 = GradientsParams::from_grads(loss0.backward(), &flash);
        // Verify hint_gate & survival receive zero (absent) gradients
        for layer in [&flash.hint_gate, &flash.survival] {
            let bias_id = layer.bias.as_ref().unwrap().id;
            assert!(grads0.get::<2>(layer.weight.id).is_none());
            assert!(grads0.get::<1>(bias_id).is_none());
        }

        // Verify all 13 active draft parameter tensors get finite nonzero gradients
        let check_grad_2d = |name: &str, p: &Param<Tensor<2>>| {
            let g = grads0
                .get::<2>(p.id)
                .unwrap_or_else(|| panic!("missing grad for KoraFlash.{name}"));
            let mx: f32 = g.abs().max().into_scalar();
            assert!(
                mx.is_finite() && mx > 0.0,
                "invalid grad for KoraFlash.{name}: max={mx}"
            );
        };
        let check_grad_1d = |name: &str, p: &Param<Tensor<1>>| {
            let g = grads0
                .get::<1>(p.id)
                .unwrap_or_else(|| panic!("missing grad for KoraFlash.{name}"));
            let mx: f32 = g.abs().max().into_scalar();
            assert!(
                mx.is_finite() && mx > 0.0,
                "invalid grad for KoraFlash.{name}: max={mx}"
            );
        };
        check_grad_2d("fuse.weight", &flash.fuse.weight);
        check_grad_2d("slot", &flash.slot);
        check_grad_1d("mask", &flash.mask);
        check_grad_1d("block.pre.gamma", &flash.block.pre.gamma);
        check_grad_1d("block.post.gamma", &flash.block.post.gamma);
        check_grad_1d("block.qn.gamma", &flash.block.qn.gamma);
        check_grad_1d("block.kn.gamma", &flash.block.kn.gamma);
        check_grad_2d("block.q.weight", &flash.block.q.weight);
        check_grad_2d("block.kv.weight", &flash.block.kv.weight);
        check_grad_2d("block.out.weight", &flash.block.out.weight);
        check_grad_2d("block.up.weight", &flash.block.up.weight);
        check_grad_2d("block.down.weight", &flash.block.down.weight);
        check_grad_1d("final_norm.gamma", &flash.final_norm.gamma);

        // Verify slot[0..2] nonzero while unused slot[2..9] stay strictly zero
        let slot_g: Vec<f32> = grads0
            .get::<2>(flash.slot.id)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let used_slot_max = slot_g[..(2 * cfg.d)]
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        let unused_slot_max = slot_g[(2 * cfg.d)..]
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        assert!(used_slot_max > 0.0 && used_slot_max.is_finite());
        assert_eq!(unused_slot_max, 0.0, "unused slot rows received gradient");

        // 4-step optimizer smoke test
        let mut optim = AdamWConfig::new()
            .with_beta_1(0.9)
            .with_beta_2(0.95)
            .with_weight_decay(0.01)
            .init();
        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 1..=4usize {
            let loss = koraflash_ce_loss(
                &flash,
                &taps,
                &targets_cpu,
                &anchors,
                &layout,
                emb_weight.clone(),
                &rope,
                false,
            );
            let lv: f32 = loss.clone().into_scalar();
            if step == 1 {
                first_loss = lv;
            }
            last_loss = lv;
            let grads = GradientsParams::from_grads(loss.backward(), &flash);
            flash = optim.step(8e-3, flash, grads);
        }
        assert!(
            last_loss < first_loss - 0.1,
            "KoraFlash loss failed to drop over 4 steps: {first_loss:.4} -> {last_loss:.4}"
        );

        // Verify hint_gate & survival are bit-identical after 4 optimizer steps
        assert_eq!(
            flash
                .hint_gate
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            hg_w_init,
            "hint_gate.weight mutated during Stage 2 training"
        );
        assert_eq!(
            flash
                .hint_gate
                .bias
                .as_ref()
                .unwrap()
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            hg_b_init,
            "hint_gate.bias mutated during Stage 2 training"
        );
        assert_eq!(
            flash
                .survival
                .weight
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            sv_w_init,
            "survival.weight mutated during Stage 2 training"
        );
        assert_eq!(
            flash
                .survival
                .bias
                .as_ref()
                .unwrap()
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            sv_b_init,
            "survival.bias mutated during Stage 2 training"
        );
        println!(
            "[PASS 1/4] Stage 2 KoraFlash: 13/13 active params nonzero finite grads, hint_gate/survival untouched, loss {first_loss:.4} -> {last_loss:.4} (delta={:.4})",
            last_loss - first_loss
        );
    }

    // ------------------------------------------------------------------------
    // [CHECK 2/4] Stage 3 SFT: chat mask isolation (prompt=0 grad, assistant=1) + 4-step loss drop
    // ------------------------------------------------------------------------
    {
        audit_policy_scores(&dev);
        for bad in SPECIAL_BOS..=SPECIAL_END {
            assert!(SftSample::try_from_turns(Some(&[bad]), &[(&[9], &[10])]).is_err());
            assert!(SftSample::try_from_turns(None, &[(&[9, bad], &[10])]).is_err());
            assert!(SftSample::try_from_turns(None, &[(&[9], &[bad, 10])]).is_err());
        }
        let sample = SftSample::from_turns(
            Some(&[20, 21]),
            &[
                (&[30, 31, 32], &[40, 41, 42]),
                (
                    &[33, 34],
                    &[SPECIAL_THINK_OPEN, 50, SPECIAL_THINK_CLOSE, 43],
                ),
            ],
        );
        let packed = SftSample::pack(&[sample], 32);
        let t_sft = packed.input_ids.len();

        // Also verify 2-document packed boundary masks out second doc BOS & user turn
        let doc_a = SftSample::from_turns(None, &[(&[12], &[13])]);
        let doc_b = SftSample::from_turns(None, &[(&[14], &[15])]);
        let packed2 = SftSample::pack(&[doc_a, doc_b], 20);
        assert_eq!(
            packed2.assistant_mask.iter().filter(|&&m| m > 0.5).count(),
            4,
            "expected 2 assistant tokens (body + END) per packed doc"
        );

        // Exact expected target-side mask positions
        // Raw tokens:
        //  0:BOS, 1:SYS, 2:20, 3:21, 4:END,
        //  5:USR, 6:30, 7:31, 8:32, 9:END,
        //  10:ASST, 11:40*, 12:41*, 13:42*, 14:END*,
        //  15:USR, 16:33, 17:34, 18:END,
        //  19:ASST, 20:THINK*, 21:50*, 22:/THINK*, 23:43*, 24:END*
        // After 1-step shift (target_ids[i] = raw[i+1]), supervised target indices are:
        // 10,11,12,13 (4 tokens) and 19,20,21,22,23 (5 tokens) => total 9 supervised tokens.
        let sup_count: usize = packed.assistant_mask.iter().filter(|&&m| m > 0.5).count();
        assert_eq!(sup_count, 9, "unexpected assistant target count");
        for (idx, (&tgt, &m)) in packed
            .target_ids
            .iter()
            .zip(packed.assistant_mask.iter())
            .enumerate()
        {
            let expected = matches!(idx, 10..=13 | 19..=23);
            assert_eq!(
                m == 1.0,
                expected,
                "mask mismatch at shifted pos {idx} (target={tgt}): got {m}"
            );
            if !expected {
                assert_eq!(m, 0.0);
            }
        }

        // Verify strict zero gradient weight on prompt/padding hidden rows & nonzero on assistant rows
        let raw_h = Tensor::<3>::random([1, t_sft, cfg.d], Distribution::Normal(0.0, 1.0), &dev);
        let h_param = if dev.is_autodiff() {
            raw_h.require_grad()
        } else {
            raw_h
        };
        let probe = HiddenProbe {
            h: Param::from_tensor(h_param),
        };
        let emb_w = Tensor::<2>::random([cfg.vocab, cfg.d], Distribution::Normal(0.0, 0.2), &dev);
        let tgt_t = Tensor::<2, Int>::from_data(
            TensorData::new(
                packed.target_ids.iter().map(|&v| v as i32).collect(),
                [1, t_sft],
            ),
            &dev,
        );
        let mask_t = Tensor::<2>::from_data(
            TensorData::new(packed.assistant_mask.clone(), [1, t_sft]),
            &dev,
        );

        let probe_loss = sft_masked_ce_loss(
            probe.h.val(),
            emb_w,
            tgt_t.clone(),
            mask_t.clone(),
            7,
            1e-4,
            false,
        );
        let p_grads = GradientsParams::from_grads(probe_loss.backward(), &probe);
        let dh: Vec<f32> = p_grads
            .get::<3>(probe.h.id)
            .expect("missing dh grad")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for pos in 0..t_sft {
            let row_max = dh[(pos * cfg.d)..((pos + 1) * cfg.d)]
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            if packed.assistant_mask[pos] == 0.0 {
                assert_eq!(
                    row_max, 0.0,
                    "prompt/pad position {pos} received non-zero gradient {row_max}"
                );
            } else {
                assert!(
                    row_max > 0.0 && row_max.is_finite(),
                    "assistant position {pos} received invalid gradient {row_max}"
                );
            }
        }

        // 4-step SFT loss drop on a 1-block tied-embedding model
        let mut net = SftMiniNet {
            emb: Initializer::Normal {
                mean: 0.0,
                std: 0.05,
            }
            .init([cfg.vocab, cfg.d], &dev),
            block: FlashTransformerBlock::new_trunk_init(&cfg, cfg.ff, &dev),
            final_norm: RmsNormConfig::new(cfg.d).with_epsilon(EPS).init(&dev),
            pointer: DualCopyDoc::new(&cfg, &dev),
        };
        let x_t = Tensor::<2, Int>::from_data(
            TensorData::new(
                packed.input_ids.iter().map(|&v| v as i32).collect(),
                [1, t_sft],
            ),
            &dev,
        );
        let labels: Vec<_> = packed
            .target_ids
            .iter()
            .zip(&packed.assistant_mask)
            .map(|(&id, &keep)| if keep == 0.0 { (-100i32) as u32 } else { id })
            .collect();
        let supervised = tgt_t.mask_fill(mask_t.clone().equal_elem(0.0), -100);
        let lay_sft = DocumentLayout::build(
            &packed.input_ids,
            &packed.target_ids,
            1,
            t_sft,
            cfg.bos_id,
            cfg.vocab as u32,
            &rope,
            &dev,
        );
        let mut optim = AdamWConfig::new()
            .with_beta_1(0.9)
            .with_beta_2(0.95)
            .with_weight_decay(0.01)
            .init();
        let mut sft_first = 0.0f32;
        let mut sft_last = 0.0f32;
        for step in 1..=4usize {
            let h0 = embedding(net.emb.val(), x_t.clone());
            let h1 = net
                .final_norm
                .forward(net.block.forward_causal(h0, &lay_sft, false));
            let ptr = net
                .pointer
                .forward(h1.clone(), &labels, &lay_sft, false, false);
            let (loss, _, _) = sft_mixture_ce_loss(
                h1,
                net.emb.val(),
                supervised.clone(),
                Some(ptr),
                mask_t.clone(),
                11,
                0.12,
                0.0,
                false,
            );
            let lv: f32 = loss.clone().into_scalar();
            if step == 1 {
                sft_first = lv;
            }
            sft_last = lv;
            let grads = GradientsParams::from_grads(loss.backward(), &net);
            if step == 1 {
                let gate_grad: f32 = grads
                    .get::<2>(net.pointer.gate.weight.id)
                    .expect("missing SFT DualCopyDoc gate gradient")
                    .abs()
                    .max()
                    .into_scalar();
                assert!(gate_grad.is_finite() && gate_grad > 0.0);
            }
            net = optim.step(1e-2, net, grads);
        }
        assert!(
            sft_last < sft_first - 0.1,
            "SFT loss failed to drop over 4 steps: {sft_first:.4} -> {sft_last:.4}"
        );
        println!(
            "[PASS 2/4] Stage 3 SFT: mask verified (prompt=0.0 grad, assistant=9/9 nonzero), loss {sft_first:.4} -> {sft_last:.4} (delta={:.4})",
            sft_last - sft_first
        );
    }

    // ------------------------------------------------------------------------
    // [CHECK 3/4] Stage 4 Dr.GRPO: unbiased advantages + exact clipped surrogate & k3 KL grads + sequence_logprobs
    // ------------------------------------------------------------------------
    {
        // Advantage math: zero-mean per group, NO std division, zero-variance -> exact 0.0
        let rewards = vec![
            1.0f32, 0.0, 1.0,
            0.0, // group 0: mean=0.5 -> [+0.5, -0.5, +0.5, -0.5] (NOT +/-1.0)
            1.0, 1.0, 1.0, 1.0, // group 1: zero-var -> [0, 0, 0, 0]
            0.2, 0.8, 0.2, 0.0, // group 2: mean=0.3 -> [-0.1, +0.5, -0.1, -0.3]
        ];
        let adv = drgrpo_group_advantages(&rewards, 4);
        let (centered, live, active_samples) = drgrpo_filter_active_groups(&rewards, 4);
        assert_eq!(centered, adv);
        assert_eq!(live, [true, false, true]);
        assert_eq!(active_samples, 8);
        assert_eq!(drgrpo_filter_active_groups(&[1.0, 1.0], 2).2, 0);
        assert_eq!(drgrpo_filter_active_groups(&[0.0, 0.5, 1.0], 3).2, 3);
        audit_global_objective(&dev, active_samples);
        let expected_adv = [
            0.5f32, -0.5, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0, -0.1, 0.5, -0.1, -0.3,
        ];
        for (i, (&got, &exp)) in adv.iter().zip(expected_adv.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-6,
                "Dr.GRPO advantage[{i}] mismatch: got={got}, expected={exp}"
            );
        }
        for g in 0..3 {
            let g_sum: f32 = adv[(g * 4)..((g + 1) * 4)].iter().sum();
            assert!(g_sum.abs() < 1e-6, "group {g} mean not zero: {g_sum}");
        }

        // Exact clipped surrogate + Schulman k3 KL gradient verification
        let b_rl = 4usize;
        let t_rl = 4usize;
        let rl_cfg = DrGrpoConfig {
            clip_low: 0.2,
            clip_high: 0.28,
            kl_beta: 0.05,
            max_completion_tokens: 8,
        };
        let denom = (b_rl * rl_cfg.max_completion_tokens) as f32;

        // 4 rows exercising all 4 PPO branches:
        // Row 0: A=+1.0, new-old=0.0  (ratio=1.0, unclipped -> active)
        // Row 1: A=+1.0, new-old=+0.5 (ratio=1.6487 > 1.28 -> clipped, surrogate grad=0)
        // Row 2: A=-1.0, new-old=-0.5 (ratio=0.6065 < 0.80 -> clipped, surrogate grad=0)
        // Row 3: A=-1.0, new-old=+0.5 (ratio=1.6487 > 1.28, A<0 -> UNCLIPPED negative branch!)
        let mut new_vals = vec![
            0.0f32, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5,
        ];
        let mut old_vals = vec![0.0f32; b_rl * t_rl];
        let mut ref_vals = vec![
            -0.2f32, 0.1, 0.0, 0.3, 0.1, -0.1, 0.2, 0.0, -0.1, -0.2, 0.0, 0.4, 0.2, 0.0, -0.3, 0.1,
        ];
        let adv_vals = vec![1.0f32, 1.0, -1.0, -1.0];
        let mask_vals = vec![
            1.0f32, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0,
        ];

        for (i, &valid) in mask_vals.iter().enumerate() {
            if valid == 0.0 {
                new_vals[i] = f32::NEG_INFINITY;
                old_vals[i] = f32::NEG_INFINITY;
                ref_vals[i] = f32::NAN;
            }
        }
        let raw_lp = Tensor::<2>::from_data(TensorData::new(new_vals.clone(), [b_rl, t_rl]), &dev);
        let lp_param = if dev.is_autodiff() {
            raw_lp.require_grad()
        } else {
            raw_lp
        };
        let lp_probe = LogpProbe {
            logp: Param::from_tensor(lp_param),
        };
        let old_t = Tensor::<2>::from_data(TensorData::new(old_vals.clone(), [b_rl, t_rl]), &dev);
        let ref_t = Tensor::<2>::from_data(TensorData::new(ref_vals.clone(), [b_rl, t_rl]), &dev);
        let adv_t = Tensor::<1>::from_data(TensorData::new(adv_vals.clone(), [b_rl]), &dev);
        let mask_t = Tensor::<2>::from_data(TensorData::new(mask_vals.clone(), [b_rl, t_rl]), &dev);

        let metrics = drgrpo_policy_loss(
            lp_probe.logp.val(),
            old_t.clone(),
            Some(ref_t),
            adv_t.clone(),
            mask_t.clone(),
            &rl_cfg,
        );
        // Without reference scores, beta never turns the diagnostic into a penalty.
        let default_cfg = DrGrpoConfig::default();
        assert_eq!(default_cfg.clip_low, 0.2);
        assert_eq!(default_cfg.clip_high, 0.28);
        assert_eq!(default_cfg.kl_beta, 0.02);
        assert_eq!(default_cfg.max_completion_tokens, 256);
        let ref_free = drgrpo_policy_loss(
            lp_probe.logp.val().detach(),
            old_t,
            None,
            adv_t,
            mask_t,
            &default_cfg,
        );
        let rf_loss: f32 = ref_free.loss.into_scalar();
        let rf_kl: f32 = ref_free.kl_div.into_scalar();
        assert!(rf_loss.is_finite() && rf_kl.is_finite() && rf_kl >= 0.0);
        let expected_k3 = (6.0 * (0.5f32.exp_m1() - 0.5) + 2.0 * ((-0.5f32).exp_m1() + 0.5)) / 10.0;
        assert!((rf_kl - expected_k3).abs() < 1e-6);
        assert_eq!(rf_loss, ref_free.surrogate_loss.into_scalar::<f32>());
        let loss_v: f32 = metrics.loss.clone().into_scalar();
        let kl_v: f32 = metrics.kl_div.into_scalar();
        let clip_v: f32 = metrics.clip_frac.into_scalar();
        let ratio_v: f32 = metrics.mean_ratio.into_scalar();
        assert!(
            loss_v.is_finite()
                && kl_v.is_finite()
                && kl_v >= 0.0
                && clip_v.is_finite()
                && ratio_v.is_finite(),
            "non-finite or negative KL in Dr.GRPO metrics: loss={loss_v}, kl={kl_v}, clip={clip_v}, ratio={ratio_v}"
        );

        let rl_grads = GradientsParams::from_grads(metrics.loss.backward(), &lp_probe);
        let g_lp: Vec<f32> = rl_grads
            .get::<2>(lp_probe.logp.id)
            .expect("missing Dr.GRPO logp grad")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let mut max_grad_err = 0.0f32;
        for (r, &a) in adv_vals[..b_rl].iter().enumerate() {
            for c in 0..t_rl {
                let idx = r * t_rl + c;
                let got = g_lp[idx];
                assert!(got.is_finite(), "NaN/Inf in Dr.GRPO grad at ({r},{c})");
                let expected = if mask_vals[idx] == 0.0 {
                    0.0
                } else {
                    let ratio = (new_vals[idx] - old_vals[idx]).exp();
                    let surr_active = (a > 0.0 && ratio < 1.0 + rl_cfg.clip_high)
                        || (a < 0.0 && ratio > 1.0 - rl_cfg.clip_low);
                    let d_surr = if surr_active { -ratio * a / denom } else { 0.0 };
                    let d_kl =
                        rl_cfg.kl_beta * (1.0 - (ref_vals[idx] - new_vals[idx]).exp()) / denom;
                    d_surr + d_kl
                };
                let err = (got - expected).abs();
                if err > max_grad_err {
                    max_grad_err = err;
                }
                assert!(
                    err < 1e-5,
                    "Dr.GRPO grad mismatch at ({r},{c}): got={got}, expected={expected}"
                );
            }
        }

        // Verify `sequence_logprobs` FP32 chunked == unchunked parity & zero-NaN end-to-end backward
        let h_rl = Tensor::<3>::random([2, 8, cfg.d], Distribution::Normal(0.0, 0.5), &dev);
        let emb_rl = Tensor::<2>::random([cfg.vocab, cfg.d], Distribution::Normal(0.0, 0.2), &dev);
        let tgt_rl = Tensor::<2, Int>::from_data(
            TensorData::new((0..16i32).map(|i| 10 + (i % 25)).collect(), [2, 8]),
            &dev,
        );
        let lp_chunked = sequence_logprobs(h_rl.clone(), emb_rl.clone(), tgt_rl.clone(), 5);
        let lp_full = sequence_logprobs(h_rl, emb_rl, tgt_rl, 64);
        let chunk_diff: f32 = (lp_chunked.clone() - lp_full).abs().max().into_scalar();
        let max_lp: f32 = lp_chunked.max().into_scalar();
        assert!(
            chunk_diff < 1e-5,
            "sequence_logprobs chunk mismatch: {chunk_diff}"
        );
        assert!(
            max_lp <= 1e-6 && max_lp.is_finite(),
            "invalid logprobs: max={max_lp}"
        );

        println!(
            "[PASS 3/4] Stage 4 Dr.GRPO: advantages exact, 4-branch clip+k3 grad max_err={max_grad_err:.2e}, chunk_diff={chunk_diff:.2e}, 0 NaN"
        );
    }

    // ------------------------------------------------------------------------
    // [CHECK 4/4] Causal Joint MtpHead: cross-BOS shift isolation + full grad flow + 4-step loss drop
    // ------------------------------------------------------------------------
    {
        let mut mtp = MtpHead::new(&cfg, &dev);
        let b = 2usize;
        let t = 16usize;
        let mut ids_cpu = Vec::with_capacity(b * t);
        let mut tgt_cpu = Vec::with_capacity(b * t);
        for row in 0..b {
            for col in 0..t {
                // Mid-sequence BOS at col=8 tests cross-document shift reset (rel == 0)
                let tok = if col == 0 || col == 8 {
                    SPECIAL_BOS
                } else {
                    12 + (((row * 13 + col * 5) % 40) as u32)
                };
                ids_cpu.push(tok);
            }
        }
        for row in 0..b {
            for col in 0..t {
                let nxt = if col + 1 < t {
                    ids_cpu[row * t + col + 1]
                } else {
                    20 + (row as u32)
                };
                tgt_cpu.push(nxt);
            }
        }
        let layout = DocumentLayout::build(
            &ids_cpu,
            &tgt_cpu,
            b,
            t,
            cfg.bos_id,
            cfg.vocab as u32,
            &rope,
            &dev,
        );
        let emb_w = Tensor::<2>::random([cfg.vocab, cfg.d], Distribution::Normal(0.0, 0.2), &dev);
        let ids_t = Tensor::<2, Int>::from_data(
            TensorData::new(ids_cpu.iter().map(|&v| v as i32).collect(), [b, t]),
            &dev,
        );
        let tgt_t = Tensor::<2, Int>::from_data(
            TensorData::new(tgt_cpu.iter().map(|&v| v as i32).collect(), [b, t]),
            &dev,
        );
        let emb_h = embedding(emb_w.clone(), ids_t);
        let h_doc = Tensor::<3>::random([b, t, cfg.d], Distribution::Normal(0.0, 1.0), &dev);

        // Cross-BOS reset verification: mutate doc 1 [0..8], doc 2 [8..16] must stay identical
        let mut h_mut_vec: Vec<f32> = h_doc.clone().into_data().try_to_vec::<f32>().unwrap();
        for row in 0..b {
            for col in 0..8 {
                let base = (row * t + col) * cfg.d;
                for c in 0..cfg.d {
                    h_mut_vec[base + c] += 3.5;
                }
            }
        }
        let h_mut = Tensor::<3>::from_data(TensorData::new(h_mut_vec, [b, t, cfg.d]), &dev);
        let out_a = mtp.forward(h_doc.clone(), emb_h.clone(), &layout, false);
        let out_b = mtp.forward(h_mut, emb_h.clone(), &layout, false);
        let doc_leak: f32 = (out_a.clone().slice([0..b, 8..t, 0..cfg.d])
            - out_b.slice([0..b, 8..t, 0..cfg.d]))
        .abs()
        .max()
        .into_scalar();
        assert!(
            doc_leak < 1e-6,
            "MtpHead leaked across BOS boundary: {doc_leak}"
        );

        // Check IGNORE on the same MTP loss even without the optional fixture.
        let ignored = tgt_t
            .clone()
            .mask_fill(layout.valid_f.clone().equal_elem(0.0), -100);
        let mtp_loss0 = mtp_ce_loss(
            out_a.clone(),
            emb_w.clone(),
            ignored,
            &layout,
            9,
            1e-4,
            false,
        );
        let original = mtp_ce_loss(out_a, emb_w.clone(), tgt_t.clone(), &layout, 9, 1e-4, false);
        assert!(
            (mtp_loss0.clone().into_scalar::<f32>() - original.into_scalar::<f32>()).abs() < 1e-6
        );
        // Full gradient flow check across every MtpHead parameter
        let mtp_grads = GradientsParams::from_grads(mtp_loss0.backward(), &mtp);
        struct FullGradChecker<'a> {
            grads: &'a GradientsParams,
            total: usize,
            nonzero: usize,
        }
        impl<'a> ModuleVisitor for FullGradChecker<'a> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.total += 1;
                let g = self
                    .grads
                    .get::<D>(param.id)
                    .expect("MtpHead parameter missing gradient");
                let mx: f32 = g.abs().max().into_scalar();
                assert!(mx.is_finite(), "non-finite MtpHead gradient");
                if mx > 0.0 {
                    self.nonzero += 1;
                }
            }
        }
        let mut checker = FullGradChecker {
            grads: &mtp_grads,
            total: 0,
            nonzero: 0,
        };
        mtp.visit(&mut checker);
        assert_eq!(
            checker.nonzero, checker.total,
            "some MtpHead parameters got zero grad: {}/{}",
            checker.nonzero, checker.total
        );

        // 4-step loss drop
        let mut optim = AdamWConfig::new()
            .with_beta_1(0.9)
            .with_beta_2(0.95)
            .with_weight_decay(0.01)
            .init();
        let mut mtp_first = 0.0f32;
        let mut mtp_last = 0.0f32;
        for step in 1..=4usize {
            let dh = mtp.forward(h_doc.clone(), emb_h.clone(), &layout, false);
            let loss = mtp_ce_loss(dh, emb_w.clone(), tgt_t.clone(), &layout, 9, 1e-4, false);
            let lv: f32 = loss.clone().into_scalar();
            if step == 1 {
                mtp_first = lv;
            }
            mtp_last = lv;
            let grads = GradientsParams::from_grads(loss.backward(), &mtp);
            mtp = optim.step(8e-3, mtp, grads);
        }
        assert!(
            mtp_last < mtp_first - 0.1,
            "MtpHead loss failed to drop over 4 steps: {mtp_first:.4} -> {mtp_last:.4}"
        );
        println!(
            "[PASS 4/4] Causal Joint MtpHead ({} params): cross-BOS leak={doc_leak:.2e}, {}/{} nonzero finite grads, loss {mtp_first:.4} -> {mtp_last:.4} (delta={:.4})",
            mtp.param_count(),
            checker.nonzero,
            checker.total,
            mtp_last - mtp_first
        );
    }

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/mini_koraflash_ref.kbin");
    if fixture.is_file() {
        verify_koraflash_mtp_parity(&fixture);
    } else {
        println!(
            "[SKIP] PyTorch KoraFlash/MTP fixture absent: {}",
            fixture.display()
        );
    }
    println!("\nALL 4/4 KORA POST-TRAINING BURN CPU AUDIT CHECKS PASSED!");
}
