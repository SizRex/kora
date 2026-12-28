//! Core Kora v3.0 trunk primitives: AmpLinear, DocumentLayout, pRoPE, MHC2, CanonConv, DepthRoute.

use burn::module::{Initializer, Module, Param};
use burn::nn::RmsNorm;
use burn::tensor::activation::{sigmoid, softmax};
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};

use crate::config::{self, AmpPrecision, KoraConfig};

/// Parallel row lookup using `gather(0, ...)` instead of `select(0, ...)`.
///
/// In Burn 0.22.1 / CubeCL 0.11.4, `select` and `embedding` backward call
/// `select_assign`, which launches only `D` threads (e.g. 8 for Engram or 32
/// for SemBank) looping serially over all `N` indices. `gather` backward calls
/// `scatter(..., Add)`, which dispatches `scatter_add_atomic_kernel` across all
/// `N * D` elements in parallel on Vulkan GPUs supporting `SHADER_FLOAT32_ATOMIC`.
/// On CPU (`Device::flex`), `scatter` remains deterministic.
pub(crate) fn gather_rows_2d(table: Tensor<2>, idx: Tensor<1, Int>) -> Tensor<2> {
    let [_, d] = table.dims();
    let [n] = idx.dims();
    table.gather(0, idx.unsqueeze_dim::<2>(1).expand([n, d]))
}

/// Drop-in parallel replacement for `burn::tensor::module::embedding`.
pub(crate) fn gather_embed_2d(table: Tensor<2>, ids: Tensor<2, Int>) -> Tensor<3> {
    let [b, t] = ids.dims();
    let [_, d] = table.dims();
    gather_rows_2d(table, ids.reshape([b * t])).reshape([b, t, d])
}

/// Mixed-precision linear layer with FP32 master weights, output and optional bias.
#[derive(Module, Debug)]
pub struct AmpLinear {
    pub weight: Param<Tensor<2>>, // [in_dim, out_dim]
    pub bias: Option<Param<Tensor<1>>>,
}

impl AmpLinear {
    pub fn new(in_dim: usize, out_dim: usize, std: f64, with_bias: bool, device: &Device) -> Self {
        let weight = Initializer::Normal { mean: 0.0, std }.init([in_dim, out_dim], device);
        let bias = with_bias.then(|| Initializer::Zeros.init([out_dim], device));
        Self { weight, bias }
    }

    /// Default PyTorch nn.Linear initialization for both weights and optional bias.
    pub fn new_uniform(in_dim: usize, out_dim: usize, bias: bool, device: &Device) -> Self {
        let bound = 1.0 / (in_dim as f64).sqrt();
        let init = Initializer::Uniform {
            min: -bound,
            max: bound,
        };
        let weight = init.init([in_dim, out_dim], device);
        let bias = bias.then(|| init.init([out_dim], device));
        Self { weight, bias }
    }

    pub fn new_with_bias_val(
        in_dim: usize,
        out_dim: usize,
        std: f64,
        bias_init: f64,
        device: &Device,
    ) -> Self {
        let weight = Initializer::Normal { mean: 0.0, std }.init([in_dim, out_dim], device);
        let bias = Some(Initializer::Constant { value: bias_init }.init([out_dim], device));
        Self { weight, bias }
    }

    pub fn zeros(in_dim: usize, out_dim: usize, with_bias: bool, device: &Device) -> Self {
        let weight = Initializer::Zeros.init([in_dim, out_dim], device);
        let bias = with_bias.then(|| Initializer::Zeros.init([out_dim], device));
        Self { weight, bias }
    }

    pub fn forward_2d(&self, x: Tensor<2>, amp: impl Into<AmpPrecision>) -> Tensor<2> {
        let amp = amp.into();
        let w = self.weight.val();
        let y = if amp != AmpPrecision::F32 {
            x.cast(amp.operand())
                .matmul(w.cast(amp.operand()))
                .cast(FloatDType::F32)
        } else {
            x.matmul(w)
        };
        match &self.bias {
            Some(b) => y + b.val().unsqueeze_dim::<2>(0),
            None => y,
        }
    }

    pub fn forward_3d(&self, x: Tensor<3>, amp: impl Into<AmpPrecision>) -> Tensor<3> {
        let [b, t, c] = x.dims();
        let [_, out_dim] = self.weight.dims();
        let y = self.forward_2d(x.reshape([b * t, c]), amp);
        y.reshape([b, t, out_dim])
    }

    /// 2D reduced-precision linear projection returning `amp.operand()` directly without
    /// casting the matmul output back to FP32 when `amp != AmpPrecision::F32` and bias is absent.
    pub(crate) fn forward_2d_reduced(&self, x: Tensor<2>, amp: AmpPrecision) -> Tensor<2> {
        if amp != AmpPrecision::F32 && self.bias.is_none() {
            let op = amp.operand();
            return x.cast(op).matmul(self.weight.val().cast(op));
        }
        let y = self.forward_2d(x, amp);
        if amp != AmpPrecision::F32 {
            y.cast(amp.operand())
        } else {
            y
        }
    }

    /// 2D linear projection taking an activation already in `amp.operand()`, casting the
    /// matmul output back to FP32 (plus optional FP32 bias).
    pub(crate) fn forward_2d_from_reduced(&self, x_amp: Tensor<2>, amp: AmpPrecision) -> Tensor<2> {
        let w = self.weight.val();
        let y = if amp != AmpPrecision::F32 {
            x_amp.matmul(w.cast(amp.operand())).cast(FloatDType::F32)
        } else {
            x_amp.matmul(w)
        };
        match &self.bias {
            Some(b) => y + b.val().unsqueeze_dim::<2>(0),
            None => y,
        }
    }
}

/// Pure FP32 parameter-free RMS normalization along the last dimension of a 3D tensor.
pub fn rms_norm_unit_3d(x: Tensor<3>) -> Tensor<3> {
    let mean_sq = x.clone().powf_scalar(2.0).mean_dim(2);
    x / (mean_sq + config::EPS_F32).sqrt()
}

/// Initialize an `RmsNorm` with either unit gains (`1.0`) or zero-centered offsets (`0.0`).
pub(crate) fn init_rms_norm(d: usize, zero_centered: bool, device: &Device) -> RmsNorm {
    let mut norm = burn::nn::RmsNormConfig::new(d)
        .with_epsilon(config::EPS)
        .init(device);
    if zero_centered {
        norm.gamma = Initializer::Zeros.init([d], device);
    }
    norm
}

/// Fused CubeCL 1-pass `RmsNorm` on GPU backends, falling back to `norm.forward` on Flex CPU.
pub(crate) fn rms_norm_3d(norm: &RmsNorm, x: Tensor<3>) -> Tensor<3> {
    rms_norm_3d_zc(norm, x, false)
}

/// Fused 1-pass `RmsNorm` supporting optional zero-centered `(1 + delta) * x / rms(x)` gains.
pub(crate) fn rms_norm_3d_zc(norm: &RmsNorm, x: Tensor<3>, zero_centered: bool) -> Tensor<3> {
    if crate::kernels::is_cube_device(&x.device()) {
        let [b, t, d] = x.dims();
        let y = if zero_centered {
            crate::kernels::rms_norm_2d_zc_cube(x.reshape([b * t, d]), norm.gamma.val())
        } else {
            crate::kernels::rms_norm_2d_cube(x.reshape([b * t, d]), norm.gamma.val())
        };
        return y.reshape([b, t, d]);
    }
    if zero_centered {
        let d = x.dims()[2];
        rms_norm_unit_3d(x) * (norm.gamma.val() + 1.0).reshape([1, 1, d])
    } else {
        norm.forward(x)
    }
}

/// Fused CubeCL 1-pass `RmsNorm` for 4D `[B, T, H, head_dim]` tensors (`qn`, `kn`).
pub(crate) fn rms_norm_4d(norm: &RmsNorm, x: Tensor<4>) -> Tensor<4> {
    rms_norm_4d_zc(norm, x, false)
}

/// Fused 1-pass 4D `RmsNorm` supporting optional zero-centered `(1 + delta) * x / rms(x)` gains.
pub(crate) fn rms_norm_4d_zc(norm: &RmsNorm, x: Tensor<4>, zero_centered: bool) -> Tensor<4> {
    if crate::kernels::is_cube_device(&x.device()) {
        let [b, t, h, d] = x.dims();
        let y = if zero_centered {
            crate::kernels::rms_norm_2d_zc_cube(x.reshape([b * t * h, d]), norm.gamma.val())
        } else {
            crate::kernels::rms_norm_2d_cube(x.reshape([b * t * h, d]), norm.gamma.val())
        };
        return y.reshape([b, t, h, d]);
    }
    if zero_centered {
        let d = x.dims()[3];
        let mean_sq = x.clone().powf_scalar(2.0).mean_dim(3);
        (x / (mean_sq + config::EPS_F32).sqrt()) * (norm.gamma.val() + 1.0).reshape([1, 1, 1, d])
    } else {
        norm.forward(x)
    }
}

/// Precomputed document-relative split-half pRoPE table `[context, head/4]`.
pub struct RopeTable {
    pub cos_cpu: Vec<f32>,
    pub sin_cpu: Vec<f32>,
    pub half_rope: usize,
    pub context: usize,
}

impl RopeTable {
    pub fn new(cfg: &KoraConfig) -> Self {
        let head = cfg.head();
        let half_rope = head / 4; // split-half 50% pRoPE pairs (j, j + head/2) for j in 0..head/4
        let mut cos_cpu = Vec::with_capacity(cfg.context * half_rope);
        let mut sin_cpu = Vec::with_capacity(cfg.context * half_rope);
        for t in 0..cfg.context {
            for j in 0..half_rope {
                // Exact formula from model_510m.py: theta^(-2j / head)
                let inv_freq = cfg.theta.powf(-2.0 * (j as f32) / (head as f32));
                let phase = (t as f32) * inv_freq;
                cos_cpu.push(phase.cos());
                sin_cpu.push(phase.sin());
            }
        }
        Self {
            cos_cpu,
            sin_cpu,
            half_rope,
            context: cfg.context,
        }
    }
}

/// Precomputed per-batch document boundaries, relative positions, RoPE slices, and masks.
/// The host computes linear-size metadata. The device expands the attention bias.
pub struct DocumentLayout {
    pub batch: usize,
    pub seq_len: usize,
    pub ids_cpu: Vec<u32>,
    pub docs_cpu: Vec<i32>,
    pub rel_cpu: Vec<usize>,
    pub prev_cpu: Vec<u32>,
    pub prev2_cpu: Vec<u32>,
    /// Precomputed `[B, 1, T, half_rope]` cos/sin indexed by document-relative position `rel`.
    pub rope_cos: Tensor<4>,
    pub rope_sin: Tensor<4>,
    /// Expanded `[B, 1, T, head_dim]` cos/sin masks for zero-slice/zero-cat pRoPE (`[co, 1, co, 1]` and `[-si, 0, si, 0]`).
    pub rope_cos_full: Tensor<4>,
    pub rope_sin_full: Tensor<4>,
    /// Causal same-document additive attention bias `[B, 1, T, T]` (`0.0` legal, `-1e9` masked).
    pub attn_bias: Tensor<4>,
    /// Document-relative lag masks for 4-tap CanonConv: `[B, T, 1]` float (1.0 if `rel >= lag`).
    pub canon_masks: [Tensor<3>; 3],
    /// Flat `[B * T]` document-relative positions (`i32`) for fused CubeCL `canon4` kernels.
    pub rel_i32: Tensor<1, Int>,
    /// Flat `[B * T]` monotonically non-decreasing document IDs (`i32`) for fused CubeCL FlashAttention.
    pub doc_i32: Tensor<1, Int>,
    /// Valid target float mask `[B, T]` for in-vocabulary, non-BOS labels.
    pub valid_f: Tensor<2>,
    /// E2 excludes BOS inputs and out-of-range labels. Arena retains the
    /// last token of a document when its next label is the input-only BOS.
    pub valid_e2_f: Tensor<2>,
}

impl DocumentLayout {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        ids_cpu: &[u32],
        targets_cpu: &[u32],
        batch: usize,
        seq_len: usize,
        bos_id: u32,
        missing_id: u32,
        rope: &RopeTable,
        device: &Device,
    ) -> Self {
        assert!(
            seq_len >= 1 && seq_len <= rope.context,
            "sequence length {seq_len} outside RoPE context 1..={}",
            rope.context
        );
        let n = batch * seq_len;
        assert_eq!(ids_cpu.len(), n);
        assert_eq!(targets_cpu.len(), n);

        let is_cube = crate::kernels::is_cube_device(device);
        // On CubeCL GPU:
        // - `rope_cos_full` and `rope_sin_full` are unused (`prope_cube` reads `rope_cos`/`rope_sin`).
        // - `canon_masks` are unused on CubeCL paths (`canon4_cube` reads `rel_i32`).
        // - `attn_bias` (`[B, 1, T, T]`) is unused during CubeCL autodiff training when `head_dim == 64`
        //   (`rope.half_rope == 16`), since `KoraAttention` uses `flash_gqa_cube` and `DualCopyDoc`
        //   uses `copy_doc_core_cube`. Non-autodiff CubeCL calls keep `attn_bias` because
        //   `kv_cache::LayerKvState::attention` reads it during multi-token GPU prefill.
        let skip_attn_bias = is_cube && rope.half_rope == 16 && device.is_autodiff();

        let mut docs_cpu = vec![0i32; n];
        let mut rel_cpu = vec![0usize; n];
        let mut prev_cpu = vec![missing_id; n];
        let mut prev2_cpu = vec![missing_id; n];
        let mut starts = if skip_attn_bias {
            Vec::new()
        } else {
            Vec::with_capacity(n)
        };
        let mut valid_f_vec = vec![0.0f32; n];
        let mut valid_e2_f_vec = vec![0.0f32; n];
        // missing_id is the first index past the input vocabulary. Only a
        // trailing BOS can be omitted from the output head (KoraConfig::validate).
        let trailing_bos = bos_id.checked_add(1) == Some(missing_id);

        let mut m1 = if is_cube { Vec::new() } else { vec![0.0f32; n] };
        let mut m2 = if is_cube { Vec::new() } else { vec![0.0f32; n] };
        let mut m3 = if is_cube { Vec::new() } else { vec![0.0f32; n] };

        let hr = rope.half_rope;
        let mut cos_vec = Vec::with_capacity(n * hr);
        let mut sin_vec = Vec::with_capacity(n * hr);

        for b in 0..batch {
            let base = b * seq_len;
            let mut doc_id = 0i32;
            let mut doc_start = 0usize;
            for t in 0..seq_len {
                let idx = base + t;
                let tok = ids_cpu[idx];
                if tok == bos_id {
                    doc_id += 1;
                    doc_start = t;
                }
                let rel = t - doc_start;
                if !skip_attn_bias {
                    starts.push(doc_start as i32);
                }
                docs_cpu[idx] = doc_id;
                rel_cpu[idx] = rel;
                if rel >= 1 {
                    prev_cpu[idx] = ids_cpu[idx - 1];
                    if !is_cube {
                        m1[idx] = 1.0;
                    }
                }
                if rel >= 2 {
                    prev2_cpu[idx] = ids_cpu[idx - 2];
                    if !is_cube {
                        m2[idx] = 1.0;
                    }
                }
                if rel >= 3 && !is_cube {
                    m3[idx] = 1.0;
                }
                let y = targets_cpu[idx];
                let in_range = y < missing_id;
                valid_f_vec[idx] = f32::from(in_range && y != bos_id);
                valid_e2_f_vec[idx] =
                    f32::from(in_range && tok != bos_id && (trailing_bos || y != bos_id));

                let ro = rel * hr;
                cos_vec.extend_from_slice(&rope.cos_cpu[ro..ro + hr]);
                sin_vec.extend_from_slice(&rope.sin_cpu[ro..ro + hr]);
            }
        }

        let rope_cos =
            Tensor::<4>::from_data(TensorData::new(cos_vec, [batch, 1, seq_len, hr]), device);
        let rope_sin =
            Tensor::<4>::from_data(TensorData::new(sin_vec, [batch, 1, seq_len, hr]), device);
        let tiny_zero = is_cube.then(|| Tensor::<1>::zeros([1], device));
        let (rope_cos_full, rope_sin_full) = if let Some(z) = &tiny_zero {
            let placeholder = z.clone().reshape([1, 1, 1, 1]);
            (placeholder.clone(), placeholder)
        } else {
            let ones = Tensor::<4>::ones([batch, 1, seq_len, hr], device);
            let zeros = Tensor::<4>::zeros([batch, 1, seq_len, hr], device);
            let rope_cos_full = Tensor::cat(
                vec![rope_cos.clone(), ones.clone(), rope_cos.clone(), ones],
                3,
            );
            let rope_sin_full = Tensor::cat(
                vec![
                    rope_sin.clone().neg(),
                    zeros.clone(),
                    rope_sin.clone(),
                    zeros,
                ],
                3,
            );
            (rope_cos_full, rope_sin_full)
        };
        let attn_bias = if skip_attn_bias {
            tiny_zero
                .as_ref()
                .expect("tiny_zero exists on CubeCL")
                .clone()
                .reshape([1, 1, 1, 1])
        } else {
            // A query can attend to the closed interval [document start, query].
            let first =
                Tensor::<3, Int>::from_data(TensorData::new(starts, [batch, seq_len, 1]), device);
            let col = Tensor::<1, Int>::arange(0..seq_len as i64, device).reshape([1, 1, seq_len]);
            let row = col.clone().swap_dims(1, 2);
            let legal = col
                .clone()
                .greater_equal(first)
                .bool_and(col.lower_equal(row));
            Tensor::<3>::zeros([batch, seq_len, seq_len], device)
                .mask_fill(legal.bool_not(), -1.0e9f32)
                .unsqueeze_dim::<4>(1)
        };
        let canon_masks = if let Some(z) = &tiny_zero {
            let placeholder = z.clone().reshape([1, 1, 1]);
            [placeholder.clone(), placeholder.clone(), placeholder]
        } else {
            [
                Tensor::<3>::from_data(TensorData::new(m1, [batch, seq_len, 1]), device),
                Tensor::<3>::from_data(TensorData::new(m2, [batch, seq_len, 1]), device),
                Tensor::<3>::from_data(TensorData::new(m3, [batch, seq_len, 1]), device),
            ]
        };
        let rel_i32_vec: Vec<i32> = rel_cpu.iter().map(|&r| r as i32).collect();
        let rel_i32 = Tensor::<1, Int>::from_data(TensorData::new(rel_i32_vec, [n]), device);
        let doc_i32 = Tensor::<1, Int>::from_data(TensorData::new(docs_cpu.clone(), [n]), device);
        let valid_f =
            Tensor::<2>::from_data(TensorData::new(valid_f_vec, [batch, seq_len]), device);
        let valid_e2_f =
            Tensor::<2>::from_data(TensorData::new(valid_e2_f_vec, [batch, seq_len]), device);

        Self {
            batch,
            seq_len,
            ids_cpu: ids_cpu.to_vec(),
            docs_cpu,
            rel_cpu,
            prev_cpu,
            prev2_cpu,
            rope_cos,
            rope_sin,
            rope_cos_full,
            rope_sin_full,
            attn_bias,
            canon_masks,
            rel_i32,
            doc_i32,
            valid_f,
            valid_e2_f,
        }
    }
}

/// Exact Kora split-half 50% pRoPE on `[B, H, T, head_dim]`:
/// splits into halves `(a, b)` of width `head/2`, rotates first `head/4` of each half.
/// Uses a single half-swap `.flip([3])` and pre-expanded full-width cos/sin tables to
/// eliminate 4 slice backwards (`slice_assign`) + `Tensor::cat` per Q/K projection.
pub fn apply_split_half_prope(x: Tensor<4>, layout: &DocumentLayout) -> Tensor<4> {
    if crate::kernels::is_cube_device(&x.device()) {
        return crate::kernels::prope_cube(x, &layout.rope_cos, &layout.rope_sin);
    }
    let [b, h, t, hd] = x.dims();
    let half = hd / 2;
    let x_swap = x
        .clone()
        .reshape([b, h, t, 2, half])
        .flip([3])
        .reshape([b, h, t, hd]);
    x * layout.rope_cos_full.clone() + x_swap * layout.rope_sin_full.clone()
}

/// Exact Kora split-half 50% pRoPE on native BSHD `[B, T, H, head_dim]` tensors
/// (zero `swap_dims` transposes on CubeCL GPU).
pub(crate) fn apply_split_half_prope_bshd(x: Tensor<4>, layout: &DocumentLayout) -> Tensor<4> {
    if crate::kernels::is_cube_device(&x.device()) {
        return crate::kernels::prope_bshd_cube(x, &layout.rope_cos, &layout.rope_sin);
    }
    let [b, t, h, hd] = x.dims();
    let half = hd / 2;
    let x_swap = x
        .clone()
        .reshape([b, t, h, 2, half])
        .flip([3])
        .reshape([b, t, h, hd]);
    let cos = layout.rope_cos_full.clone().swap_dims(1, 2);
    let sin = layout.rope_sin_full.clone().swap_dims(1, 2);
    x * cos + x_swap * sin
}

/// Exact Kora `MHC2` dynamic 2-stream hyper-connection (`proj: 2d -> 4`, priors `[3, 0, 0.2, -0.2]`).
/// When `ortho == true`, replaces doubly-stochastic mixing with an exact `SO(2)` rotation
/// `theta = (pi/2) * tanh(0.5 * m_raw)` (zero extra parameters, spectral norm 1.0).
#[derive(Module, Debug)]
pub struct Mhc2 {
    pub proj: AmpLinear, // [2*d, 4], bias=false
    pub ortho: bool,
}

pub struct Mhc2Controls {
    pub p: Tensor<3>,                    // [B, T, 1]
    pub w0: Tensor<3>,                   // [B, T, 1]
    pub w1: Tensor<3>,                   // [B, T, 1]
    pub(crate) m_raw: Option<Tensor<3>>, // [B, T, 1] raw mixing logit (m - 3.0) for SO(2) ortho mode
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum Mhc2FastControls {
    Fused(Tensor<3>),
    Split(Box<Mhc2Controls>),
}

impl Mhc2 {
    pub fn new(d: usize, device: &Device) -> Self {
        Self::new_with_ortho(d, false, device)
    }

    pub fn new_with_ortho(d: usize, ortho: bool, device: &Device) -> Self {
        Self {
            proj: AmpLinear::new(2 * d, 4, 0.003, false, device),
            ortho,
        }
    }

    pub fn with_ortho(mut self, ortho: bool) -> Self {
        self.ortho = ortho;
        self
    }

    pub fn read(&self, s0: &Tensor<3>, s1: &Tensor<3>) -> (Tensor<3>, Mhc2Controls) {
        let [b, t, _d] = s0.dims();
        let z = rms_norm_unit_3d(Tensor::cat(vec![s0.clone(), s1.clone()], 2));
        let logits = self.proj.forward_3d(z, AmpPrecision::F32); // FP32 controls
        let mixing = logits.clone().slice([0..b, 0..t, 0..1]);
        let read = logits.clone().slice([0..b, 0..t, 1..2]);
        let w0_l = logits.clone().slice([0..b, 0..t, 2..3]);
        let w1_l = logits.slice([0..b, 0..t, 3..4]);

        let m_raw = self.ortho.then(|| mixing.clone());
        let p = sigmoid(mixing + 3.0);
        let a = sigmoid(read);
        let w0 = sigmoid(w0_l + 0.2) * 2.0;
        let w1 = sigmoid(w1_l - 0.2) * 2.0;

        let h = s0.clone() * a.clone() + s1.clone() * (a.neg() + 1.0);
        (h, Mhc2Controls { p, w0, w1, m_raw })
    }

    pub fn write(
        &self,
        s0: Tensor<3>,
        s1: Tensor<3>,
        controls: Mhc2Controls,
        delta: Tensor<3>,
    ) -> (Tensor<3>, Tensor<3>) {
        if self.ortho {
            let m_raw = controls
                .m_raw
                .expect("Mhc2::write in ortho mode requires controls from ortho Mhc2::read");
            let theta = (m_raw * 0.5).tanh() * std::f32::consts::FRAC_PI_2;
            let c = theta.clone().cos();
            let s = theta.sin();
            let ns0 = s0.clone() * c.clone() - s1.clone() * s.clone() + delta.clone() * controls.w0;
            let ns1 = s0 * s + s1 * c + delta * controls.w1;
            return (ns0, ns1);
        }
        let p = controls.p;
        let q = p.clone().neg() + 1.0;
        let ns0 = s0.clone() * p.clone() + s1.clone() * q.clone() + delta.clone() * controls.w0;
        let ns1 = s0 * q + s1 * p + delta * controls.w1;
        (ns0, ns1)
    }

    pub(crate) fn read_fused(
        &self,
        s0: &Tensor<3>,
        s1: &Tensor<3>,
    ) -> (Tensor<3>, Mhc2FastControls) {
        if crate::kernels::is_cube_device(&s0.device()) {
            let (h, ctrl) = if self.ortho {
                crate::kernels::mhc2_read_ortho_cube(s0, s1, self.proj.weight.val())
            } else {
                crate::kernels::mhc2_read_cube(s0, s1, self.proj.weight.val())
            };
            (h, Mhc2FastControls::Fused(ctrl))
        } else {
            let (h, ctrl) = self.read(s0, s1);
            (h, Mhc2FastControls::Split(Box::new(ctrl)))
        }
    }

    pub(crate) fn write_fused(
        &self,
        s0: Tensor<3>,
        s1: Tensor<3>,
        controls: Mhc2FastControls,
        delta: Tensor<3>,
    ) -> (Tensor<3>, Tensor<3>) {
        match controls {
            Mhc2FastControls::Fused(ctrl) => {
                if self.ortho {
                    crate::kernels::mhc2_write_ortho_cube(s0, s1, ctrl, delta)
                } else {
                    crate::kernels::mhc2_write_cube(s0, s1, ctrl, delta)
                }
            }
            Mhc2FastControls::Split(ctrl) => self.write(s0, s1, *ctrl, delta),
        }
    }

    pub(crate) fn read_packed_cube(&self, streams: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
        crate::kernels::mhc2_read_packed_cube(streams, self.proj.weight.val(), self.ortho)
    }

    pub(crate) fn write_packed_cube(
        &self,
        streams: Tensor<4>,
        ctrl: Tensor<3>,
        delta: Tensor<3>,
    ) -> Tensor<4> {
        crate::kernels::mhc2_write_packed_cube(streams, ctrl, delta, self.ortho)
    }
}

/// Exact Kora 4-tap `CanonConv` with strict document-relative lag zeroing (0 cross-BOS leak).
#[derive(Module, Debug)]
pub struct CanonConv {
    pub weight: Param<Tensor<2>>, // [4, d]
}

impl CanonConv {
    pub fn new(d: usize, device: &Device) -> Self {
        let mut vals = vec![0.0f32; 4 * d];
        for v in vals.iter_mut().take(d) {
            *v = 1.0;
        }
        let raw = Tensor::<2>::from_data(TensorData::new(vals, [4, d]), device);
        let t = if device.is_autodiff() {
            raw.require_grad()
        } else {
            raw
        };
        Self {
            weight: Param::from_tensor(t),
        }
    }

    pub fn forward(&self, x: Tensor<3>, layout: &DocumentLayout) -> Tensor<3> {
        let dev = x.device();
        if crate::kernels::is_cube_device(&dev) {
            return crate::kernels::canon4_cube(x, self.weight.val(), &layout.rel_i32);
        }
        let [b, t, d] = x.dims();
        let w = self.weight.val();
        let w0 = w.clone().slice([0..1, 0..d]).unsqueeze_dim::<3>(0);
        let out = x.clone() * w0;

        if t > 1 {
            let pad = 3usize.min(t - 1);
            let history = Tensor::cat(vec![Tensor::<3>::zeros([b, pad, d], &dev), x], 1);
            // Pairwise reduction keeps the two pairs of taps independent.
            let tap = |lag: usize| {
                let wl = w.clone().slice([lag..lag + 1, 0..d]).unsqueeze_dim::<3>(0);
                let start = pad - lag;
                let prev = history.clone().slice([0..b, start..start + t, 0..d]);
                (prev * layout.canon_masks[lag - 1].clone()) * wl
            };
            let first = out + tap(1);
            return match pad {
                1 => first,
                2 => first + tap(2),
                _ => first + (tap(2) + tap(3)),
            };
        }
        out
    }
}

/// Exact Kora `DepthRoute`: anchor-attention residual + per-KV-head V0 / V4 multi-anchor value lerp.
#[derive(Module, Debug)]
pub struct DepthRoute {
    pub query: Param<Tensor<1>>,          // [d]
    pub identity_logit: Param<Tensor<1>>, // [1]
    pub value_logits: Param<Tensor<1>>,   // [kv]
    /// V4_MultiAnchorValRoute: optional convex logits `[kv, n_anchors]` when `n_anchors >= 2`.
    pub value_anchor_logits: Option<Param<Tensor<2>>>,
}

impl DepthRoute {
    pub fn new(d: usize, kv: usize, device: &Device) -> Self {
        Self::new_with_v4(d, kv, 1, false, device)
    }

    pub fn new_with_v4(
        d: usize,
        kv: usize,
        n_anchors: usize,
        use_v4: bool,
        device: &Device,
    ) -> Self {
        let query = Initializer::Normal {
            mean: 0.0,
            std: 0.1 / (d as f64).sqrt(),
        }
        .init([d], device);
        let identity_logit = Initializer::Constant { value: 2.2 }.init([1], device);
        let value_logits = Initializer::Constant { value: -1.5 }.init([kv], device);
        let value_anchor_logits = (use_v4 && n_anchors >= 2).then(|| {
            let mut vals = vec![-1.0f32; kv * n_anchors];
            for h in 0..kv {
                vals[h * n_anchors] = 2.0; // bias toward V0 anchor at init
            }
            let raw = Tensor::<2>::from_data(TensorData::new(vals, [kv, n_anchors]), device);
            let t = if device.is_autodiff() {
                raw.require_grad()
            } else {
                raw
            };
            Param::from_tensor(t)
        });
        Self {
            query,
            identity_logit,
            value_logits,
            value_anchor_logits,
        }
    }

    /// Attend over pre-route RMS-normalized depth anchors `anchors[0..K]`, each `[B, T, d]`.
    pub fn route_hidden(&self, h: Tensor<3>, anchors: &[Tensor<3>]) -> Tensor<3> {
        self.route_hidden_stacked(h, &Tensor::stack(anchors.to_vec(), 2))
    }

    /// Reuse a differentiable [B, T, K, d] stack until the next anchor is appended.
    pub fn route_hidden_stacked(&self, h: Tensor<3>, stacked: &Tensor<4>) -> Tensor<3> {
        let [b, t, d] = h.dims();
        let k = stacked.dims()[2];
        assert!(k >= 1);
        if crate::kernels::is_cube_device(&h.device()) && k <= 8 {
            return crate::kernels::depth_route_cube(
                h,
                stacked,
                self.query.val(),
                self.identity_logit.val(),
            );
        }

        let q = self.query.val().reshape([1, 1, 1, d]);
        let score = (stacked.clone() * q).sum_dim(3).squeeze_dim::<3>(3); // [B, T, K]

        let null_val = self.identity_logit.val() + (k as f32).ln();
        let null = null_val.reshape([1, 1, 1]).expand([b, t, 1]); // [B, T, 1]
        let weights = softmax(Tensor::cat(vec![null, score], 2), 2); // [B, T, K+1]

        let w_id = weights.clone().slice([0..b, 0..t, 0..1]); // [B, T, 1]
        let w_anc = weights
            .slice([0..b, 0..t, 1..(k + 1)])
            .unsqueeze_dim::<4>(3); // [B, T, K, 1]
        let read = (stacked.clone() * w_anc).sum_dim(2).squeeze_dim::<3>(2); // [B, T, d]
        let scale = (h.clone().powf_scalar(2.0).mean_dim(2) + config::EPS_F32).sqrt();
        h * w_id + scale * read
    }

    /// Fused single-pass DepthRoute directly onto packed `[B, T, 2, D]` streams on CubeCL GPU.
    pub(crate) fn route_streams_packed_cube(
        &self,
        streams: Tensor<4>,
        stacked: &Tensor<4>,
    ) -> Tensor<4> {
        crate::kernels::depth_route_streams_cube(
            streams,
            stacked,
            self.query.val(),
            self.identity_logit.val(),
        )
    }

    /// Convex value residual `lerp(v, v_ref, sigmoid(value_logits))` on `[B, KV, T, head_dim]`.
    /// Supports both single-anchor V0 and V4 multi-anchor convex value routing.
    pub fn mix_values_multi(&self, v: Tensor<4>, value_anchors: &[Tensor<4>]) -> Tensor<4> {
        let kv = self.value_logits.dims()[0];
        let v_ref = if value_anchors.len() != 1
            && let Some(logits) = &self.value_anchor_logits
        {
            let w = softmax(logits.val(), 1); // [kv, A]
            let mut acc =
                value_anchors[0].clone() * w.clone().slice([0..kv, 0..1]).reshape([1, kv, 1, 1]);
            for (a, anchor) in value_anchors.iter().enumerate().skip(1) {
                let wa = w.clone().slice([0..kv, a..(a + 1)]).reshape([1, kv, 1, 1]);
                acc = acc + anchor.clone() * wa;
            }
            acc
        } else {
            value_anchors[0].clone()
        };
        let mix = sigmoid(self.value_logits.val()).reshape([1, kv, 1, 1]);
        v.clone() + (v_ref - v) * mix
    }

    /// Convex value residual `lerp(v, v_ref, sigmoid(value_logits))` on native BSHD
    /// `[B, T, KV, head_dim]` tensors with zero transposes.
    pub(crate) fn mix_values_multi_bshd(
        &self,
        v: Tensor<4>,
        value_anchors: &[Tensor<4>],
    ) -> Tensor<4> {
        let kv = self.value_logits.dims()[0];
        let v_ref = if value_anchors.len() != 1
            && let Some(logits) = &self.value_anchor_logits
        {
            let w = softmax(logits.val(), 1); // [kv, A]
            let mut acc =
                value_anchors[0].clone() * w.clone().slice([0..kv, 0..1]).reshape([1, 1, kv, 1]);
            for (a, anchor) in value_anchors.iter().enumerate().skip(1) {
                let wa = w.clone().slice([0..kv, a..(a + 1)]).reshape([1, 1, kv, 1]);
                acc = acc + anchor.clone() * wa;
            }
            acc
        } else {
            value_anchors[0].clone()
        };
        let mix = sigmoid(self.value_logits.val()).reshape([1, 1, kv, 1]);
        v.clone() + (v_ref - v) * mix
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchMode;

    #[test]
    fn ignored_targets_are_excluded_from_routing_and_e2() {
        let dev = Device::flex();
        for cfg in [
            KoraConfig::mini(ArchMode::Full),
            KoraConfig::flagship_510m(ArchMode::Full, 16),
            KoraConfig::arena_25m(ArchMode::Full, 16),
        ] {
            let bos = cfg.bos_id;
            let vocab = cfg.vocab as u32;
            let x = [1, bos, 1, 1, 1, 1];
            let y = [2, 1, bos, vocab, u32::MAX, (-100i32) as u32];
            let layout =
                DocumentLayout::build(&x, &y, 1, x.len(), bos, vocab, &RopeTable::new(&cfg), &dev);
            let valid = layout.valid_f.into_data().try_into_vec::<f32>().unwrap();
            let e2 = layout.valid_e2_f.into_data().try_into_vec::<f32>().unwrap();
            assert_eq!(valid, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
            let arena = f32::from(cfg.output_vocab < cfg.vocab);
            assert_eq!(e2, [1.0, 0.0, arena, 0.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn document_masks_and_canon_history_stop_at_bos() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let rope = RopeTable::new(&cfg);
        let conv = CanonConv {
            weight: Initializer::Ones.init([4, 1], &dev),
        };
        let ids = [9, 8, 7, 6, 5, 0, 0, 4, 3];
        let targets = [8, 7, 6, 5, 0, 0, 4, 3, 2];
        for t in 1..=ids.len() {
            let layout = DocumentLayout::build(
                &ids[..t],
                &targets[..t],
                1,
                t,
                cfg.bos_id,
                cfg.vocab as u32,
                &rope,
                &dev,
            );
            let out = conv.forward(Tensor::<3>::ones([1, t, 1], &dev), &layout);
            let out = out.into_data().try_into_vec::<f32>().unwrap();
            assert_eq!(out, [1.0, 2.0, 3.0, 4.0, 4.0, 1.0, 1.0, 2.0, 3.0][..t]);
            let bias = layout.attn_bias.into_data().try_into_vec::<f32>().unwrap();
            for q in 0..t {
                for k in 0..t {
                    let legal = k <= q && layout.docs_cpu[q] == layout.docs_cpu[k];
                    assert_eq!(bias[q * t + k], if legal { 0.0 } else { -1e9 });
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "outside RoPE context")]
    fn rejects_sequences_longer_than_rope() {
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        cfg.context = 1;
        DocumentLayout::build(
            &[0, 1],
            &[1, 2],
            1,
            2,
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &Device::flex(),
        );
    }

    #[test]
    fn mhc2_ortho_is_identity_at_zero_and_preserves_stream_energy() {
        let dev = Device::flex().autodiff();
        let (b, t, d) = (2usize, 4usize, 8usize);
        let s0_data: Vec<f32> = (0..b * t * d).map(|i| ((i as f32) * 0.31).sin()).collect();
        let s1_data: Vec<f32> = (0..b * t * d).map(|i| ((i as f32) * 0.47).cos()).collect();
        let del_data: Vec<f32> = (0..b * t * d).map(|i| ((i as f32) * 0.19).sin()).collect();

        // Zero projection weights give theta == 0 -> exact identity mixing.
        let mut hc_zero = Mhc2::new_with_ortho(d, true, &dev);
        hc_zero.proj = AmpLinear::zeros(2 * d, 4, false, &dev);
        let s0 = Tensor::<3>::from_data(TensorData::new(s0_data.clone(), [b, t, d]), &dev);
        let s1 = Tensor::<3>::from_data(TensorData::new(s1_data.clone(), [b, t, d]), &dev);
        let del = Tensor::<3>::from_data(TensorData::new(del_data.clone(), [b, t, d]), &dev);
        let (_h, ctrl) = hc_zero.read(&s0, &s1);
        let w0_prior = 2.0f32 / (1.0f32 + (-0.2f32).exp());
        let w1_prior = 2.0f32 / (1.0f32 + 0.2f32.exp());
        let (ns0, ns1) = hc_zero.write(s0.clone(), s1.clone(), ctrl, del.clone());
        let exp0 = s0.clone() + del.clone() * w0_prior;
        let exp1 = s1.clone() + del * w1_prior;
        assert!((ns0 - exp0).abs().max().into_scalar::<f32>() < 1e-6);
        assert!((ns1 - exp1).abs().max().into_scalar::<f32>() < 1e-6);

        // Nonzero projection weights with delta == 0 preserve exact SO(2) stream energy.
        let mut hc_rot = Mhc2::new(d, &dev).with_ortho(true);
        let w_vals: Vec<f32> = (0..2 * d * 4)
            .map(|i| (((i * 17) % 29) as f32 - 14.0) * 0.08)
            .collect();
        hc_rot.proj.weight = Param::from_tensor(
            Tensor::<2>::from_data(TensorData::new(w_vals, [2 * d, 4]), &dev).require_grad(),
        );
        let s0_g = s0.clone().require_grad();
        let s1_g = s1.clone().require_grad();
        let zero_del = Tensor::<3>::zeros([b, t, d], &dev).require_grad();
        let (_h, ctrl) = hc_rot.read(&s0_g, &s1_g);
        let (r0, r1) = hc_rot.write(s0_g.clone(), s1_g.clone(), ctrl, zero_del);
        let energy_in = s0.powf_scalar(2.0).sum_dim(2) + s1.powf_scalar(2.0).sum_dim(2);
        let energy_out =
            r0.clone().powf_scalar(2.0).sum_dim(2) + r1.clone().powf_scalar(2.0).sum_dim(2);
        assert!((energy_out - energy_in).abs().max().into_scalar::<f32>() < 1e-5);
        // Gradients through SO(2) rotation remain finite and nonzero.
        let grads = (r0 * 1.3 - r1 * 0.7).sum().backward();
        let dw = hc_rot
            .proj
            .weight
            .val()
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        assert!(dw.iter().all(|v| v.is_finite()));
        assert!(dw.iter().step_by(4).any(|&v| v.abs() > 1e-4));
    }

    #[test]
    fn bshd_prope_and_mix_values_multi_match_bhsd_forward_and_backward() {
        let dev = Device::flex().autodiff();
        let (b, t, h, kv, hd) = (2usize, 13usize, 4usize, 2usize, 64usize);
        let cfg = KoraConfig::arena_25m(ArchMode::Full, t);
        let rope = RopeTable::new(&cfg);
        let mut ids = vec![5u32; b * t];
        ids[0] = cfg.bos_id;
        ids[6] = cfg.bos_id;
        ids[t] = cfg.bos_id;
        let layout =
            DocumentLayout::build(&ids, &ids, b, t, cfg.bos_id, cfg.vocab as u32, &rope, &dev);

        let make = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 31 + seed * 71) % 151) as f32 - 75.0) * 0.02)
                .collect()
        };

        // Split-half pRoPE BSHD vs BHSD
        let x_raw = Tensor::<4>::from_data(
            TensorData::new(make(b * t * h * hd, 1), [b, t, h, hd]),
            &dev,
        );
        let x_bshd = x_raw.clone().require_grad();
        let dy_bshd = Tensor::<4>::from_data(
            TensorData::new(make(b * t * h * hd, 2), [b, t, h, hd]),
            &dev,
        );
        let x_bhsd = x_raw
            .without_autodiff()
            .swap_dims(1, 2)
            .autodiff()
            .require_grad();
        let y_bshd = apply_split_half_prope_bshd(x_bshd.clone(), &layout);
        let y_bhsd = apply_split_half_prope(x_bhsd.clone(), &layout);
        let g_bshd = (y_bshd.clone() * dy_bshd.clone()).sum().backward();
        let g_bhsd = (y_bhsd.clone() * dy_bshd.swap_dims(1, 2)).sum().backward();
        assert!(
            (y_bshd - y_bhsd.swap_dims(1, 2))
                .abs()
                .max()
                .into_scalar::<f32>()
                < 1e-6
        );
        assert!(
            (x_bshd.grad(&g_bshd).unwrap() - x_bhsd.grad(&g_bhsd).unwrap().swap_dims(1, 2))
                .abs()
                .max()
                .into_scalar::<f32>()
                < 1e-6
        );

        // DepthRoute::mix_values_multi_bshd vs mix_values_multi (V0 single + V4 multi-anchor)
        for (n_anchors, use_v4) in [(1usize, false), (3usize, true)] {
            let route_a = DepthRoute::new_with_v4(cfg.d, kv, n_anchors, use_v4, &dev);
            let route_b = DepthRoute::new_with_v4(cfg.d, kv, n_anchors, use_v4, &dev);
            let v_raw = Tensor::<4>::from_data(
                TensorData::new(make(b * t * kv * hd, 10 + n_anchors), [b, t, kv, hd]),
                &dev,
            );
            let v_bshd = v_raw.clone().require_grad();
            let anchors_raw: Vec<Tensor<4>> = (0..n_anchors)
                .map(|k| {
                    Tensor::<4>::from_data(
                        TensorData::new(make(b * t * kv * hd, 20 + k), [b, t, kv, hd]),
                        &dev,
                    )
                })
                .collect();
            let anchors_bshd: Vec<Tensor<4>> = anchors_raw
                .iter()
                .map(|a| a.clone().require_grad())
                .collect();
            let v_bhsd = v_raw
                .without_autodiff()
                .swap_dims(1, 2)
                .autodiff()
                .require_grad();
            let anchors_bhsd: Vec<Tensor<4>> = anchors_raw
                .into_iter()
                .map(|a| {
                    a.without_autodiff()
                        .swap_dims(1, 2)
                        .autodiff()
                        .require_grad()
                })
                .collect();
            let dv_bshd = Tensor::<4>::from_data(
                TensorData::new(make(b * t * kv * hd, 30 + n_anchors), [b, t, kv, hd]),
                &dev,
            );

            let out_bshd = route_a.mix_values_multi_bshd(v_bshd.clone(), &anchors_bshd);
            let out_bhsd = route_b.mix_values_multi(v_bhsd.clone(), &anchors_bhsd);
            let ga = (out_bshd.clone() * dv_bshd.clone()).sum().backward();
            let gb = (out_bhsd.clone() * dv_bshd.swap_dims(1, 2))
                .sum()
                .backward();

            assert!(
                (out_bshd - out_bhsd.swap_dims(1, 2))
                    .abs()
                    .max()
                    .into_scalar::<f32>()
                    < 1e-6
            );
            assert!(
                (v_bshd.grad(&ga).unwrap() - v_bhsd.grad(&gb).unwrap().swap_dims(1, 2))
                    .abs()
                    .max()
                    .into_scalar::<f32>()
                    < 1e-6
            );
            for (aa, ab) in anchors_bshd.iter().zip(&anchors_bhsd) {
                assert!(
                    (aa.grad(&ga).unwrap() - ab.grad(&gb).unwrap().swap_dims(1, 2))
                        .abs()
                        .max()
                        .into_scalar::<f32>()
                        < 1e-6
                );
            }
            assert!(
                (route_a.value_logits.val().grad(&ga).unwrap()
                    - route_b.value_logits.val().grad(&gb).unwrap())
                .abs()
                .max()
                .into_scalar::<f32>()
                    < 1e-5
            );
            if let (Some(la), Some(lb)) =
                (&route_a.value_anchor_logits, &route_b.value_anchor_logits)
            {
                assert!(
                    (la.val().grad(&ga).unwrap() - lb.val().grad(&gb).unwrap())
                        .abs()
                        .max()
                        .into_scalar::<f32>()
                        < 1e-5
                );
            }
        }
    }
}
