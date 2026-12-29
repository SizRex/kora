//! Single-sequence Kora inference. Fixed-depth prefill batches the live document. Each
//! subsequent query attends only to its own document's projected keys and values.
//! Keep the model, load biases, precision and device fixed until the next prefill.

use burn::tensor::activation::{log_softmax, relu, sigmoid, silu, softmax};
use burn::tensor::module::embedding;
use burn::tensor::{Device, FloatDType, IndexingUpdateOp, Int, Tensor, TensorData};

use crate::config::{self, AmpPrecision, ArchMode, KoraConfig};
use crate::copy::DualCopyDoc;
use crate::dynamics::KoraLoadStates;
use crate::generate::{self, GenerateConfig, GenerateOutput};
use crate::layers::{self, AmpLinear, CanonConv, DepthRoute, DocumentLayout, RopeTable};
use crate::memory::NormalizedSemBank;
use crate::model::{KoraAttention, KoraBlock, KoraModel, Relu2Ffn};

/// One device ramp and one padding mask shared by all visits to the same KV bucket.
struct DecodeBias {
    positions: Tensor<4, Int>,
    cached: Option<(usize, usize, Tensor<4>)>,
}

impl DecodeBias {
    fn new(context: usize, device: &Device) -> Self {
        Self {
            positions: Tensor::<1, Int>::arange(0..context as i64, device)
                .reshape([1, 1, 1, context]),
            cached: None,
        }
    }

    fn get(&mut self, cap: usize, valid: usize) -> Option<Tensor<4>> {
        if valid == cap {
            return None;
        }
        if let Some((width, len, bias)) = &self.cached
            && (*width, *len) == (cap, valid)
        {
            return Some(bias.clone());
        }
        let padding = self
            .positions
            .clone()
            .narrow(3, 0, cap)
            .greater_equal_elem(valid as i64);
        let bias =
            Tensor::zeros([1, 1, 1, cap], &self.positions.device()).mask_fill(padding, -1.0e9);
        self.cached = Some((cap, valid, bias.clone()));
        Some(bias)
    }
}

/// Frozen inference operands, indexed by physical layer (including loop revisits).
struct HalfWeightCache {
    amp: AmpPrecision,
    layers: Vec<HalfLayerWeights>,
}

struct HalfLayerWeights {
    attn_q: Tensor<2>,
    attn_kv: Tensor<2>,
    attn_out: Tensor<2>,
    attn_output_gate: Option<Tensor<2>>,
    ffn_up: Tensor<2>,
    ffn_down: Tensor<2>,
}

impl HalfWeightCache {
    fn new(model: &KoraModel, amp: AmpPrecision) -> Self {
        let cast = |linear: &AmpLinear| linear.weight.val().cast(amp.operand());
        let layers = model
            .layers
            .iter()
            .map(|block| HalfLayerWeights {
                attn_q: cast(&block.attn.q),
                attn_kv: cast(&block.attn.kv),
                attn_out: cast(&block.attn.out),
                attn_output_gate: block.attn.output_gate.as_ref().map(cast),
                ffn_up: cast(&block.ffn.up),
                ffn_down: cast(&block.ffn.down),
            })
            .collect();
        Self { amp, layers }
    }
}

#[derive(Clone, Copy)]
struct Projections<'a> {
    amp: AmpPrecision,
    weights: Option<&'a HalfLayerWeights>,
}

impl Projections<'_> {
    fn forward_3d_cached(
        &self,
        linear: &AmpLinear,
        x: Tensor<3>,
        weight: Option<&Tensor<2>>,
    ) -> Tensor<3> {
        let Some(w) = weight.filter(|_| linear.bias.is_none()) else {
            return linear.forward_3d(x, self.amp);
        };
        let [b, t, c] = x.dims();
        x.reshape([b * t, c])
            .cast(self.amp.operand())
            .matmul(w.clone())
            .cast(FloatDType::F32)
            .reshape([b, t, w.dims()[1]])
    }

    fn q(&self, attn: &KoraAttention, z: Tensor<3>) -> Tensor<3> {
        self.forward_3d_cached(&attn.q, z, self.weights.map(|w| &w.attn_q))
    }

    fn kv(&self, attn: &KoraAttention, z: Tensor<3>) -> Tensor<3> {
        self.forward_3d_cached(&attn.kv, z, self.weights.map(|w| &w.attn_kv))
    }

    fn output(&self, attn: &KoraAttention, z: Tensor<3>, mut ctx: Tensor<4>) -> Tensor<3> {
        let shape = z.dims();
        if let Some(gate) = &attn.output_gate {
            let weight = self.weights.and_then(|w| w.attn_output_gate.as_ref());
            ctx = ctx * sigmoid(self.forward_3d_cached(gate, z, weight)).unsqueeze_dim::<4>(3);
        }
        self.forward_3d_cached(
            &attn.out,
            ctx.reshape(shape),
            self.weights.map(|w| &w.attn_out),
        )
    }

    fn ffn_forward_cached(&self, ffn: &Relu2Ffn, z: Tensor<3>) -> Tensor<3> {
        let Some(w) = self
            .weights
            .filter(|_| ffn.up.bias.is_none() && ffn.down.bias.is_none())
        else {
            return ffn.forward(z, self.amp);
        };
        let [b, t, c] = z.dims();
        let cube = crate::kernels::is_cube_device(&z.device());
        let op = self.amp.operand();
        let h = z.reshape([b * t, c]).cast(op).matmul(w.ffn_up.clone());
        // Match Relu2Ffn::forward: Flex squares in FP32 and prescales both
        // half formats, whereas the CubeCL activation prescales only F16.
        let prescale = !ffn.bounded_relu2 && (!cube || self.amp == AmpPrecision::F16);
        let act = if cube {
            let scale = if prescale { 0.25 } else { 1.0 };
            let clamp = if ffn.bounded_relu2 { 16.0 } else { 0.0 };
            crate::kernels::relu2_amp_cube(h, scale, clamp)
        } else {
            let u = relu(h.cast(FloatDType::F32));
            let u = if ffn.bounded_relu2 {
                u.clamp_max(16.0)
            } else {
                u * 0.25
            };
            (u.clone() * u).cast(op)
        };
        let y = act
            .matmul(w.ffn_down.clone())
            .cast(FloatDType::F32)
            .reshape([b, t, w.ffn_down.dims()[1]]);
        if prescale { y * 16.0 } else { y }
    }
}

/// Compact heads with spare capacity on the time axis. Only the prefix
/// 0..len belongs to the current document.
#[derive(Default)]
struct KvAppendBuf {
    buf: Option<Tensor<4>>, // [batch, heads, capacity, head dim]
    len: usize,
    max_cap: usize,
    #[cfg(test)]
    allocations: usize,
}

impl KvAppendBuf {
    fn new(max_cap: usize) -> Self {
        Self {
            max_cap,
            ..Self::default()
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn clear(&mut self) {
        self.len = 0;
    }

    fn view(&self) -> Tensor<4> {
        self.buf
            .as_ref()
            .expect("shared donor KV buffer not populated")
            .clone()
            .narrow(2, 0, self.len)
    }

    fn full_with_len(&self) -> (Tensor<4>, usize) {
        (
            self.buf
                .as_ref()
                .expect("shared donor KV buffer not populated")
                .clone(),
            self.len,
        )
    }

    /// Consume the returned view before the next append so Burn can update
    /// the uniquely owned backing tensor in place.
    fn append(&mut self, rows: Tensor<4>) -> Tensor<4> {
        let (full, needed) = self.append_full(rows);
        full.narrow(2, 0, needed)
    }

    /// Append rows and return the full power-of-2 capacity backing buffer along
    /// with the active valid length. Used on GPU single-token decode to keep
    /// every attention and pointer shape static across power-of-2 buckets.
    fn append_full(&mut self, rows: Tensor<4>) -> (Tensor<4>, usize) {
        let [b, h, chunk, dim] = rows.dims();
        let needed = self.len + chunk;
        let buf = match self.buf.take() {
            Some(buf) if buf.dims()[2] >= needed => buf,
            old => {
                let cap = needed
                    .next_power_of_two()
                    .max(64)
                    .min(self.max_cap)
                    .max(needed);
                let mut buf = Tensor::zeros([b, h, cap, dim], &rows.device());
                #[cfg(test)]
                {
                    self.allocations += 1;
                }
                if let Some(old) = old
                    && self.len > 0
                {
                    buf = buf.slice_assign(
                        [0..b, 0..h, 0..self.len, 0..dim],
                        old.narrow(2, 0, self.len),
                    );
                }
                buf
            }
        };
        let buf = buf.slice_assign([0..b, 0..h, self.len..needed, 0..dim], rows.detach());
        self.len = needed;
        (self.buf.insert(buf).clone(), needed)
    }
}

/// Three slots of raw normalized input, indexed by document position modulo 3.
#[derive(Default)]
struct CanonHistory([Option<Tensor<3>>; 3]);

impl CanonHistory {
    fn apply(&mut self, conv: &CanonConv, x: Tensor<3>, layout: &DocumentLayout) -> Tensor<3> {
        let [_, t, d] = x.dims();
        if t > 1 {
            // Prefill starts at position zero and uses the original batched kernel.
            for pos in t.saturating_sub(3)..t {
                self.0[pos % 3] = Some(x.clone().narrow(1, pos, 1).detach());
            }
            return conv.forward(x, layout);
        }
        let pos = layout.rel_cpu[0];
        let w = conv.weight.val();
        let weight = |lag| w.clone().narrow(0, lag, 1).reshape([1, 1, d]);
        let tap = |lag: usize| {
            let prev = self.0[(pos - lag) % 3].as_ref().expect("missing Canon tap");
            prev.clone() * weight(lag)
        };
        // Match CanonConv::forward's FP32 reduction tree before overwriting lag 3.
        let current = x.clone() * weight(0);
        let out = match pos {
            0 => current,
            1 => current + tap(1),
            2 => (current + tap(1)) + tap(2),
            _ => (current + tap(1)) + (tap(2) + tap(3)),
        };
        self.0[pos % 3] = Some(x.detach());
        out
    }
}

/// One executed token's write operands. Each skipped visit uses its own
/// incoming state, even when the previous token ran to a different depth.
struct DeltaWrite {
    k: Tensor<3>,
    v: Tensor<3>,
    decay: Tensor<4>,
    beta: Tensor<2>,
}

impl DeltaWrite {
    fn apply(&self, state: Option<Tensor<4>>) -> Tensor<4> {
        let [b, g, d] = self.k.dims();
        let state = state.unwrap_or_else(|| Tensor::zeros([b, g, d, d], &self.k.device()));
        let p = state * self.decay.clone();
        let prediction = p
            .clone()
            .matmul(self.k.clone().unsqueeze_dim::<4>(3))
            .squeeze_dim::<3>(3);
        let update = (self.v.clone() - prediction) * self.beta.clone().unsqueeze_dim::<3>(2);
        (p + update
            .unsqueeze_dim::<4>(3)
            .matmul(self.k.clone().unsqueeze_dim::<4>(2)))
        .detach()
    }
}

#[derive(Default)]
struct LayerKvState {
    record_write: bool,
    delta_write: Option<DeltaWrite>,
    k_rot: KvAppendBuf,
    v_mixed: KvAppendBuf,
    delta_state: Option<Tensor<4>>, // [1, kv, hd, hd] FP32 O(1) recurrent Gated DeltaNet state
    canon0_hist: CanonHistory,
    canon1_hist: CanonHistory,
}

impl LayerKvState {
    fn new(context: usize) -> Self {
        Self {
            k_rot: KvAppendBuf::new(context),
            v_mixed: KvAppendBuf::new(context),
            ..Self::default()
        }
    }

    fn clear(&mut self) {
        self.k_rot.clear();
        self.v_mixed.clear();
        self.delta_state = None;
        self.delta_write = None;
        self.canon0_hist = CanonHistory::default();
        self.canon1_hist = CanonHistory::default();
    }

    /// A-carry copies only this row's writes, never the source history.
    fn carry(&mut self, source: &Self, pos: usize, shared: bool) {
        let slot = pos % 3;
        self.canon0_hist.0[slot] = source.canon0_hist.0[slot].clone();
        self.canon1_hist.0[slot] = source.canon1_hist.0[slot].clone();
        if let Some(write) = &source.delta_write {
            self.delta_state = Some(write.apply(self.delta_state.take()));
        } else if !shared {
            let row = |buf: &KvAppendBuf| buf.view().narrow(2, pos, 1);
            let _ = self.k_rot.append_full(row(&source.k_rot));
            let _ = self.v_mixed.append_full(row(&source.v_mixed));
        }
    }

    // Fold consecutive query heads into the row axis of each KV head. Both
    // contractions can then use the compact KV tensors without repeating them.
    fn attend(
        q: Tensor<4>,
        keys: Tensor<4>,
        values: Tensor<4>,
        bias: Option<Tensor<4>>,
        amp: AmpPrecision,
    ) -> Tensor<4> {
        let [_, h, t, hd] = q.dims();
        let [_, kv, len, _] = keys.dims();
        let rows = (h / kv) * t;
        let q = q.reshape([1, kv, rows, hd]);
        let scale = (hd as f32).powf(-0.5);
        let use_half = amp != AmpPrecision::F32 && t > 64;
        let mut scores = if use_half {
            let op = amp.operand();
            (q * scale)
                .cast(op)
                .matmul(keys.swap_dims(2, 3).cast(op))
                .cast(burn::tensor::FloatDType::F32)
                .reshape([1, h, t, len])
        } else {
            (q.matmul(keys.swap_dims(2, 3)) * scale).reshape([1, h, t, len])
        };
        if let Some(bias) = bias {
            scores = scores + bias;
        }
        let probs = softmax(scores, 3).reshape([1, kv, rows, len]);
        let out = if use_half {
            let op = amp.operand();
            probs
                .cast(op)
                .matmul(values.cast(op))
                .cast(burn::tensor::FloatDType::F32)
        } else {
            probs.matmul(values)
        };
        out.reshape([1, h, t, hd])
    }

    fn causal_context(
        q: Tensor<4>,
        keys: Tensor<4>,
        values: Tensor<4>,
        attn_bias: &Tensor<4>,
        amp: AmpPrecision,
    ) -> Tensor<4> {
        let [_, h, t, hd] = q.dims();
        let [_, kv, len, _] = keys.dims();
        debug_assert!(t == 1 || t == len);
        if t <= 256 || t != len {
            let bias = (t > 1).then(|| attn_bias.clone());
            return Self::attend(q, keys, values, bias, amp);
        }

        // Later keys are illegal for every query in this block. The
        // sliced bias still masks the upper triangle inside the block.
        let q_chunk = if t > 1024 { 512 } else { 256 };
        let mut blocks = Vec::with_capacity(t.div_ceil(q_chunk));
        for start in (0..t).step_by(q_chunk) {
            let end = (start + q_chunk).min(t);
            let q_blk = q.clone().slice([0..1, 0..h, start..end, 0..hd]);
            let k_blk = keys.clone().slice([0..1, 0..kv, 0..end, 0..hd]);
            let v_blk = values.clone().slice([0..1, 0..kv, 0..end, 0..hd]);
            let bias = attn_bias.clone().slice([0..1, 0..1, start..end, 0..end]);
            blocks.push(Self::attend(q_blk, k_blk, v_blk, Some(bias), amp));
        }
        Tensor::cat(blocks, 2)
    }

    fn attention_deltanet(
        &mut self,
        attn: &KoraAttention,
        z: Tensor<3>,
        layout: &DocumentLayout,
        anchors: &[Tensor<4>],
        route: Option<&DepthRoute>,
        projections: Projections<'_>,
    ) -> (Tensor<3>, Tensor<4>) {
        let dev = z.device();
        let [_, t, _] = z.dims();
        let (h, kv, hd) = (attn.n_heads, attn.n_kv, attn.head_dim);
        let kv_w = kv * hd;

        let q = silu(layers::rms_norm_4d_zc(
            &attn.qn,
            projections.q(attn, z.clone()).reshape([1, t, h, hd]),
            attn.zero_centered_rms,
        ));
        let q_norm = q.clone().powf_scalar(2.0).sum_dim(3).sqrt().clamp_min(1e-6);
        let q = q / q_norm;

        let kv_all = projections.kv(attn, z.clone());
        let k = silu(layers::rms_norm_4d_zc(
            &attn.kn,
            kv_all.clone().narrow(2, 0, kv_w).reshape([1, t, kv, hd]),
            attn.zero_centered_rms,
        ));
        let k_norm = k.clone().powf_scalar(2.0).sum_dim(3).sqrt().clamp_min(1e-6);
        let k = k / k_norm;

        let v_raw = kv_all.narrow(2, kv_w, kv_w).reshape([1, t, kv, hd]);
        // Mix values in BHSD layout before the DeltaNet state update to match kv_cache anchors.
        let (v, v_for_anchor) = if !anchors.is_empty()
            && let Some(route) = route
        {
            let v_bhsd = route.mix_values_multi(v_raw.swap_dims(1, 2), anchors);
            (v_bhsd.clone().swap_dims(1, 2), v_bhsd)
        } else {
            let v_bhsd = v_raw.clone().swap_dims(1, 2);
            (v_raw, v_bhsd)
        };

        let w_beta = attn.delta_beta.as_ref().expect("delta_beta");
        // Exact ICLR 2025 Householder write strength in (0, 2) matching KoraAttention::forward_deltanet.
        let beta = sigmoid(w_beta.forward_3d(z.clone(), AmpPrecision::F32) - 3.0f32.ln()) * 2.0;

        let ctx = if let Some(kda_down) = &attn.delta_kda_down {
            let kda_up = attn.delta_kda_up.as_ref().expect("delta_kda_up");
            let kda_bias = attn
                .delta_kda_bias
                .as_ref()
                .expect("delta_kda_bias")
                .val()
                .reshape([1, 1, kv * hd]);
            let mid = kda_down.forward_3d(z.clone(), AmpPrecision::F32);
            let alpha = sigmoid(kda_up.forward_3d(mid, AmpPrecision::F32) + kda_bias)
                .reshape([1, t, kv, hd]);
            if t == 1 {
                let is_reset = layout.rel_cpu[0] == 0;
                let (state_in, a_t) = if is_reset {
                    self.delta_state = None;
                    (
                        Tensor::zeros([1, kv, hd, hd], &dev),
                        Tensor::zeros([1, kv, hd], &dev),
                    )
                } else {
                    (
                        self.delta_state
                            .take()
                            .unwrap_or_else(|| Tensor::zeros([1, kv, hd, hd], &dev)),
                        alpha.squeeze_dim::<3>(1),
                    )
                };
                if self.record_write {
                    self.delta_write = Some(DeltaWrite {
                        k: k.clone().squeeze_dim::<3>(1),
                        v: v.clone().squeeze_dim::<3>(1),
                        decay: a_t.clone().unsqueeze_dim::<4>(2),
                        beta: beta.clone().squeeze_dim::<2>(1),
                    });
                }
                let (out_3d, next_state) = crate::kernels_kda::kda_deltanet_recurrent_step(
                    state_in,
                    q.squeeze_dim::<3>(1),
                    k.squeeze_dim::<3>(1),
                    v.squeeze_dim::<3>(1),
                    a_t,
                    beta.squeeze_dim::<2>(1),
                );
                self.delta_state = Some(next_state.detach());
                out_3d.reshape([1, 1, h, hd])
            } else {
                let mut state = self
                    .delta_state
                    .take()
                    .unwrap_or_else(|| Tensor::zeros([1, kv, hd, hd], &dev));
                let mut outs = Vec::with_capacity(t);
                for pos in 0..t {
                    let is_reset = layout.rel_cpu[pos] == 0
                        || (pos > 0 && layout.docs_cpu[pos] != layout.docs_cpu[pos - 1]);
                    let q_t = q.clone().narrow(1, pos, 1).squeeze_dim::<3>(1);
                    let k_t = k.clone().narrow(1, pos, 1).squeeze_dim::<3>(1);
                    let v_t = v.clone().narrow(1, pos, 1).squeeze_dim::<3>(1);
                    let (state_in, a_t) = if is_reset {
                        (
                            Tensor::zeros([1, kv, hd, hd], &dev),
                            Tensor::zeros([1, kv, hd], &dev),
                        )
                    } else {
                        (state, alpha.clone().narrow(1, pos, 1).squeeze_dim::<3>(1))
                    };
                    let b_t = beta.clone().narrow(1, pos, 1).squeeze_dim::<2>(1);
                    let (out_t, next_state) = crate::kernels_kda::kda_deltanet_recurrent_step(
                        state_in, q_t, k_t, v_t, a_t, b_t,
                    );
                    state = next_state;
                    outs.push(out_t.unsqueeze_dim::<4>(1));
                }
                self.delta_state = Some(state.detach());
                Tensor::cat(outs, 1)
            }
        } else {
            let w_alpha = attn.delta_alpha.as_ref().expect("delta_alpha");
            let a_bias = attn
                .delta_alpha_bias
                .as_ref()
                .expect("delta_alpha_bias")
                .val()
                .reshape([1, 1, kv]);
            let alpha = sigmoid(w_alpha.forward_3d(z.clone(), AmpPrecision::F32) + a_bias);
            if t == 1 {
                let is_reset = layout.rel_cpu[0] == 0;
                let (state_in, a_t) = if is_reset {
                    self.delta_state = None;
                    (
                        Tensor::zeros([1, kv, hd, hd], &dev),
                        Tensor::zeros([1, kv], &dev),
                    )
                } else {
                    (
                        self.delta_state
                            .take()
                            .unwrap_or_else(|| Tensor::zeros([1, kv, hd, hd], &dev)),
                        alpha.squeeze_dim::<2>(1),
                    )
                };
                if self.record_write {
                    self.delta_write = Some(DeltaWrite {
                        k: k.clone().squeeze_dim::<3>(1),
                        v: v.clone().squeeze_dim::<3>(1),
                        decay: a_t.clone().reshape([1, kv, 1, 1]),
                        beta: beta.clone().squeeze_dim::<2>(1),
                    });
                }
                let (out_3d, next_state) = crate::kernels_deltanet::gated_deltanet_recurrent_step(
                    state_in,
                    q.squeeze_dim::<3>(1),
                    k.squeeze_dim::<3>(1),
                    v.squeeze_dim::<3>(1),
                    a_t,
                    beta.squeeze_dim::<2>(1),
                );
                self.delta_state = Some(next_state.detach());
                out_3d.reshape([1, 1, h, hd])
            } else {
                let mut state = self
                    .delta_state
                    .take()
                    .unwrap_or_else(|| Tensor::zeros([1, kv, hd, hd], &dev));
                let mut outs = Vec::with_capacity(t);
                for pos in 0..t {
                    let is_reset = layout.rel_cpu[pos] == 0
                        || (pos > 0 && layout.docs_cpu[pos] != layout.docs_cpu[pos - 1]);
                    let q_t = q.clone().narrow(1, pos, 1).squeeze_dim::<3>(1);
                    let k_t = k.clone().narrow(1, pos, 1).squeeze_dim::<3>(1);
                    let v_t = v.clone().narrow(1, pos, 1).squeeze_dim::<3>(1);
                    let (state_in, a_t) = if is_reset {
                        (
                            Tensor::zeros([1, kv, hd, hd], &dev),
                            Tensor::zeros([1, kv], &dev),
                        )
                    } else {
                        (state, alpha.clone().narrow(1, pos, 1).squeeze_dim::<2>(1))
                    };
                    let b_t = beta.clone().narrow(1, pos, 1).squeeze_dim::<2>(1);
                    let (out_t, next_state) =
                        crate::kernels_deltanet::gated_deltanet_recurrent_step(
                            state_in, q_t, k_t, v_t, a_t, b_t,
                        );
                    state = next_state;
                    outs.push(out_t.unsqueeze_dim::<4>(1));
                }
                self.delta_state = Some(state.detach());
                Tensor::cat(outs, 1)
            }
        };
        (projections.output(attn, z, ctx), v_for_anchor)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        attn: &KoraAttention,
        z: Tensor<3>,
        layout: &DocumentLayout,
        anchors: &[Tensor<4>],
        route: Option<&DepthRoute>,
        projections: Projections<'_>,
        decode_bias: Option<&mut DecodeBias>,
        shared_donor: Option<(&KvAppendBuf, &KvAppendBuf)>,
    ) -> (Tensor<3>, Tensor<4>) {
        if attn.is_deltanet() {
            return self.attention_deltanet(attn, z, layout, anchors, route, projections);
        }
        let amp = projections.amp;
        let [_, t, _] = z.dims();
        let (h, kv, hd) = (attn.n_heads, attn.n_kv, attn.head_dim);
        let q = projections.q(attn, z.clone()).reshape([1, t, h, hd]);
        let q = layers::apply_split_half_prope(
            layers::rms_norm_4d_zc(&attn.qn, q, attn.zero_centered_rms).swap_dims(1, 2),
            layout,
        );
        let (ctx, v_chunk) = if let Some((donor_k, donor_v)) = shared_donor {
            if let Some(masks) = decode_bias {
                let (keys, valid_len) = donor_k.full_with_len();
                let (values, _) = donor_v.full_with_len();
                let bias = masks.get(keys.dims()[2], valid_len);
                let v_tail = values.clone().narrow(2, valid_len - t, t);
                (
                    Self::attend(q, keys, values, bias, amp).swap_dims(1, 2),
                    v_tail,
                )
            } else {
                let keys = donor_k.view();
                let values = donor_v.view();
                let len = values.dims()[2];
                let v_tail = values.clone().narrow(2, len - t, t);
                (
                    Self::causal_context(q, keys, values, &layout.attn_bias, amp).swap_dims(1, 2),
                    v_tail,
                )
            }
        } else {
            let kv_all = projections.kv(attn, z.clone());
            let k = kv_all.clone().narrow(2, 0, kv * hd).reshape([1, t, kv, hd]);
            let v = kv_all.narrow(2, kv * hd, kv * hd).reshape([1, t, kv, hd]);
            let k = layers::apply_split_half_prope(
                layers::rms_norm_4d_zc(&attn.kn, k, attn.zero_centered_rms).swap_dims(1, 2),
                layout,
            );
            let mut v = v.swap_dims(1, 2);
            if !anchors.is_empty()
                && let Some(route) = route
            {
                v = route.mix_values_multi(v, anchors);
            }
            // V0/V4 pass just this chunk's mixed values to later layers.
            let ctx = if let Some(masks) = decode_bias {
                let (keys, valid_len) = self.k_rot.append_full(k);
                let (values, _) = self.v_mixed.append_full(v.clone());
                let bias = masks.get(keys.dims()[2], valid_len);
                Self::attend(q, keys, values, bias, amp).swap_dims(1, 2)
            } else {
                let keys = self.k_rot.append(k);
                let values = self.v_mixed.append(v.clone());
                Self::causal_context(q, keys, values, &layout.attn_bias, amp).swap_dims(1, 2)
            };
            (ctx, v)
        };
        (projections.output(attn, z, ctx), v_chunk)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_kora_block(
        &mut self,
        block: &KoraBlock,
        s0: Tensor<3>,
        s1: Tensor<3>,
        layout: &DocumentLayout,
        value_anchors: &[Tensor<4>],
        route: Option<&DepthRoute>,
        moe_load: Option<&crate::moe::MoeLoadState>,
        projections: Projections<'_>,
        decode_bias: Option<&mut DecodeBias>,
        shared_donor: Option<(&KvAppendBuf, &KvAppendBuf)>,
        route_trace: Option<&mut Vec<Tensor<2, Int>>>,
    ) -> (Tensor<3>, Tensor<3>, Tensor<4>) {
        let hc0 = block.hc0.as_ref().expect("hc0");
        let (read, ctrl) = hc0.read_fused(&s0, &s1);
        let z = self.canon0_hist.apply(
            block.canon0.as_ref().expect("canon0"),
            layers::rms_norm_3d_zc(&block.pre, read, block.zero_centered_rms),
            layout,
        );
        let (att, v) = self.attention(
            &block.attn,
            z,
            layout,
            value_anchors,
            route,
            projections,
            decode_bias,
            shared_donor,
        );
        let (s0, s1) = hc0.write_fused(s0, s1, ctrl, att);
        let hc1 = block.hc1.as_ref().expect("hc1");
        let (read, ctrl) = hc1.read_fused(&s0, &s1);
        let z = self.canon1_hist.apply(
            block.canon1.as_ref().expect("canon1"),
            block.post_norm(read),
            layout,
        );
        let mut delta = projections.ffn_forward_cached(&block.ffn, z.clone());
        if let (Some(experts), Some(load)) = (&block.experts, moe_load) {
            let amp = projections.amp;
            if let Some(trace) = route_trace {
                let (routed, _, top_ids) = experts.forward_with_routes(z, load, layout, amp);
                trace.push(top_ids);
                delta = delta + routed;
            } else {
                delta = delta + experts.forward(z, load, layout, amp).0;
            }
        }
        let (s0, s1) = hc1.write_fused(s0, s1, ctrl, delta);
        (s0, s1, v)
    }
}

fn trunk(
    cache: &mut KoraKvCache,
    model: &KoraModel,
    loads: &KoraLoadStates,
    layout: &DocumentLayout,
    amp: AmpPrecision,
    device: &Device,
) -> Tensor<3> {
    let half_weights = cache.half_weights.as_ref();
    let projections = |i: usize| Projections {
        amp,
        weights: half_weights.map(|w| &w.layers[i]),
    };
    let mut decode_bias = if layout.seq_len == 1 && crate::kernels::is_cube_device(device) {
        let context = cache.log_dist.len();
        Some(
            cache
                .decode_bias
                .get_or_insert_with(|| DecodeBias::new(context, device)),
        )
    } else {
        None
    };
    let layers = &mut cache.layers;
    let loop_layers = &mut cache.loop_layers;
    let sem_keys = cache.sem_keys.as_ref();
    let v3_rho_tab = cache.v3_rho_tab.as_ref();
    let trace_routes = cache.route_trace_enabled;
    let mut step_routes = Vec::<Tensor<2, Int>>::new();
    let emb = embedding(
        model.emb.val(),
        generate::token_tensor(&layout.ids_cpu, 1, device),
    );
    if model.arch_mode() == ArchMode::Dense {
        let mut x = emb;
        for (i, (block, cache)) in model.layers.iter().zip(layers).enumerate() {
            let z = layers::rms_norm_3d_zc(&block.pre, x.clone(), block.zero_centered_rms);
            let (delta, _) = cache.attention(
                &block.attn,
                z,
                layout,
                &[],
                None,
                projections(i),
                decode_bias.as_deref_mut(),
                None,
            );
            x = x + delta;
            let z = block.post_norm(x.clone());
            x = x + projections(i).ffn_forward_cached(&block.ffn, z);
        }
        return layers::rms_norm_3d_zc(&model.final_norm, x, model.zero_centered_rms);
    }

    let d = model.d_model;
    let delta = Tensor::cat(
        vec![
            emb.clone().narrow(2, d / 2, d / 2),
            emb.clone().narrow(2, 0, d / 2),
        ],
        2,
    ) * 0.05;
    let mut s0 = emb.clone() + delta.clone();
    let mut s1 = emb - delta;
    let memory = model
        .memory
        .as_ref()
        .map(|m| m.lookup(layout, false, device));
    let mut anchors = Vec::new();
    let mut stacked = None;
    let mut value_anchors = Vec::with_capacity(3);
    let n_layers = model.layers.len();
    let has_loop = model.loop_embed.is_some();
    let loop_start = n_layers / 4;
    let loop_end = n_layers.saturating_sub(loop_start);
    let mut moe_layer_slot: Vec<Option<usize>> = if has_loop {
        vec![None; n_layers]
    } else {
        Vec::new()
    };
    let mut va_len_at_layer: Vec<usize> = if has_loop {
        vec![0; n_layers]
    } else {
        Vec::new()
    };
    let mut moe_idx = 0usize;
    for (i, block) in model.layers.iter().enumerate() {
        let before = s0.clone() * 0.6 + s1.clone() * 0.4;
        let mut h = before.clone();
        let anchor_layer = i % model.depth_stride == 0;
        let anchor = anchor_layer.then(|| layers::rms_norm_unit_3d(before.clone()));
        // Baseline allows the current anchor. V4 routes over earlier layers only.
        if let (false, Some(a)) = (model.vstack, &anchor) {
            anchors.push(a.clone());
            stacked = None;
        }
        let route = i.checked_sub(1).map(|j| &model.depth[j]);
        let mut touched = false;
        if let Some(route) = route {
            let bank = stacked.get_or_insert_with(|| Tensor::stack(anchors.clone(), 2));
            h = route.route_hidden_stacked(h, bank);
            if model.vstack {
                let diff = h.clone() - before.clone();
                s0 = s0 + diff.clone();
                s1 = s1 + diff;
            } else {
                touched = true;
            }
        }
        if let (true, Some(a)) = (model.vstack, anchor) {
            anchors.push(a);
            stacked = None;
        }

        let static_site = model.static_layers.iter().position(|&l| l == i);
        if let (Some(mem), Some(features), Some(site)) = (&model.memory, &memory, static_site) {
            if let Some(rho_tab) = v3_rho_tab {
                h = s0.clone() * 0.6 + s1.clone() * 0.4;
                (s0, s1) =
                    mem.inject_streams_v3_cached(s0, s1, &h, features, site, rho_tab.clone());
            } else {
                h = mem.inject(h, features, site, amp);
                touched = true;
            }
        }
        let reader_site = model.readers.iter().position(|&l| l == i);
        if let (Some(bank), Some(keys), Some(site)) = (&model.bank, sem_keys, reader_site) {
            let reader = &model.semantic[site];
            if reader.v2.is_some() {
                h = s0.clone() * 0.6 + s1.clone() * 0.4;
            }
            let out = reader.forward_with_normalized_keys(
                h,
                bank,
                keys,
                &loads.sem[site],
                layout,
                false,
                amp,
            );
            h = out.h;
            if let Some(v2) = &reader.v2 {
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

        let m_load = if block.experts.is_some() {
            let ml = loads.moe.get(moe_idx).expect("missing MoE load state");
            if has_loop {
                moe_layer_slot[i] = Some(moe_idx);
            }
            moe_idx += 1;
            Some(ml)
        } else {
            None
        };
        if has_loop {
            va_len_at_layer[i] = value_anchors.len();
        }
        let adaptive = model.ouro_halt.is_some() && layout.seq_len == 1;
        layers[i].record_write = adaptive && (loop_start..loop_end).contains(&i);
        let (ns0, ns1, v) = if let Some(owner) = model.global_kv_owner(i).filter(|&o| o < i) {
            let (left, right) = layers.split_at_mut(i);
            let donor = &left[owner];
            right[0].step_kora_block(
                block,
                s0,
                s1,
                layout,
                &value_anchors,
                route,
                m_load,
                projections(i),
                decode_bias.as_deref_mut(),
                Some((&donor.k_rot, &donor.v_mixed)),
                trace_routes.then_some(&mut step_routes),
            )
        } else {
            layers[i].step_kora_block(
                block,
                s0,
                s1,
                layout,
                &value_anchors,
                route,
                m_load,
                projections(i),
                decode_bias.as_deref_mut(),
                None,
                trace_routes.then_some(&mut step_routes),
            )
        };
        s0 = ns0;
        s1 = ns1;
        if i == 0 || (model.vstack && anchor_layer && value_anchors.len() < 3) {
            value_anchors.push(v);
        }
        if let Some(le) = &model.loop_embed
            && loop_end > loop_start
            && i + 1 == loop_end
        {
            let extra_passes = model.loop_passes.saturating_sub(1).max(1);
            let (mut survival, mut mass) = (1.0, 0.0);
            for pass_idx in 0..extra_passes {
                let (done, pending) = loop_layers.split_at_mut(pass_idx);
                if adaptive && let Some(head) = &model.ouro_halt {
                    let hazard: f32 = head.halt_prob(&s0, &s1).into_scalar();
                    let exit;
                    (exit, survival, mass) = crate::loop_adaptive::decide_hard_exit_step(
                        hazard,
                        survival,
                        mass,
                        model.adaptive_exit_threshold,
                        false,
                    );
                    if exit {
                        let source = done
                            .last()
                            .map(Vec::as_slice)
                            .unwrap_or(&layers[loop_start..loop_end]);
                        for skipped in pending {
                            for (offset, (dst, src)) in skipped.iter_mut().zip(source).enumerate() {
                                dst.carry(
                                    src,
                                    layout.rel_cpu[0],
                                    model.global_kv_owner(loop_start + offset).is_some(),
                                );
                                if trace_routes
                                    && let Some(experts) =
                                        &model.layers[loop_start + offset].experts
                                {
                                    step_routes.push(Tensor::<2, Int>::full(
                                        [layout.seq_len, experts.top_k],
                                        -1,
                                        device,
                                    ));
                                }
                            }
                        }
                        break;
                    }
                }
                let pass_layers = &mut pending[0];
                let pass = pass_idx + 1;
                let cue = (le.val() * (pass as f32)).reshape([1, 1, d]);
                s0 = s0 + cue.clone();
                s1 = s1 + cue;
                for (offset, pass_cache) in pass_layers.iter_mut().enumerate() {
                    pass_cache.record_write = adaptive && pass_idx + 1 < extra_passes;
                    let j = loop_start + offset;
                    let m_load2 = moe_layer_slot[j].map(|slot| &loads.moe[slot]);
                    let va_slice = &value_anchors[..va_len_at_layer[j]];
                    let dr2 = (j > 0).then(|| &model.depth[j - 1]);
                    let shared_donor = model
                        .global_kv_owner(j)
                        .map(|owner| (&layers[owner].k_rot, &layers[owner].v_mixed));
                    let (ns0, ns1, _) = pass_cache.step_kora_block(
                        &model.layers[j],
                        s0,
                        s1,
                        layout,
                        va_slice,
                        dr2,
                        m_load2,
                        projections(j),
                        decode_bias.as_deref_mut(),
                        shared_donor,
                        trace_routes.then_some(&mut step_routes),
                    );
                    s0 = ns0;
                    s1 = ns1;
                }
            }
            if adaptive {
                for state in layers[loop_start..loop_end]
                    .iter_mut()
                    .chain(loop_layers.iter_mut().flatten())
                {
                    state.delta_write = None;
                }
            }
        }
    }

    if trace_routes && !step_routes.is_empty() {
        let chunk = if step_routes.len() == 1 {
            step_routes.pop().unwrap()
        } else {
            Tensor::cat(step_routes, 1)
        };
        cache.route_trace_chunks.push(chunk);
    }

    let beta = model
        .backout_beta
        .as_ref()
        .expect("backout beta")
        .val()
        .reshape([1, 1, 1]);
    let mut h = s0 * beta.clone() + s1 * (beta.neg() + 1.0);
    if let (Some(lam), [_, a1, a2, a3, ..]) = (&model.backout_lam, anchors.as_slice()) {
        let weight = |i| lam.val().narrow(0, i, 1).reshape([1, 1, 1]);
        let rho = (h.clone().powf_scalar(2.0).mean_dim(2) + config::EPS_F32).sqrt();
        let back = a1.clone() * weight(0) + a2.clone() * weight(1) + a3.clone() * weight(2);
        h = h - rho * back;
    }
    layers::rms_norm_3d_zc(&model.final_norm, h, model.zero_centered_rms)
}

#[derive(Default)]
struct PointerKvState {
    keys: KvAppendBuf,           // [1, 2, length, 32], shifted by one source
    values: KvAppendBuf,         // [1, 2, length, 32], unshifted
    prev_key: Option<Tensor<3>>, // [2, 1, 32], will key the next source
    prev_p0: Option<Tensor<3>>,  // [1, 2, length], before Witness correction
    prev_n_legal: f32,
}

impl PointerKvState {
    fn new(context: usize) -> Self {
        Self {
            keys: KvAppendBuf::new(context),
            values: KvAppendBuf::new(context),
            ..Self::default()
        }
    }

    /// Append K/V for every new row. Only the last row and its raw Witness
    /// predecessor need scores, even when extending a nonempty prefix.
    fn mixture(
        &mut self,
        ptr: &DualCopyDoc,
        hidden: Tensor<2>,
        base: Tensor<2>,
        ids: &[u32],
        log_dist: &[f32],
        amp: AmpPrecision,
    ) -> (Tensor<2>, Tensor<1>) {
        let dev = hidden.device();
        let t = ids.len();
        let chunk = hidden.dims()[0];
        let m = chunk.min(2);
        debug_assert_eq!(self.keys.len() + chunk, t);
        debug_assert_eq!(self.values.len() + chunk, t);
        let heads = |x: Tensor<2>| {
            let rows = x.dims()[0];
            x.reshape([rows, 2, 32]).swap_dims(0, 1)
        };
        let keys = layers::rms_norm_unit_3d(heads(ptr.k.forward_2d(hidden.clone(), amp)))
            * ptr.kn_w.val().reshape([2, 1, 32]);
        let values = heads(ptr.v.forward_2d(hidden.clone(), amp));
        // Document column 0 is never a source. Column 1 must use key[0],
        // including when the document begins with an input-only BOS.
        let first = self
            .prev_key
            .take()
            .unwrap_or_else(|| Tensor::zeros([2, 1, 32], &dev));
        self.prev_key = Some(keys.clone().narrow(1, chunk - 1, 1).detach());
        let lagged = if chunk == 1 {
            first
        } else {
            Tensor::cat(vec![first, keys.narrow(1, 0, chunk - 1)], 1)
        };
        // Keep the batch axis through both matmuls. On CubeCL GPU single-token
        // decode, pad to power-of-2 capacity so pointer matmuls/softmax/scatter
        // reuse compiled kernels without per-token autotuning.
        let pad_gpu = chunk == 1 && t > 1 && crate::kernels::is_cube_device(&dev);
        let (k, v, width) = if pad_gpu {
            let (k, _) = self.keys.append_full(lagged.unsqueeze_dim(0));
            let (v, _) = self.values.append_full(values.unsqueeze_dim(0));
            let cap = k.dims()[2];
            (k, v, cap)
        } else {
            let k = self.keys.append(lagged.unsqueeze_dim(0));
            let v = self.values.append(values.unsqueeze_dim(0));
            (k, v, t)
        };
        if t == 1 {
            self.prev_p0 = Some(Tensor::zeros([1, 2, 1], &dev));
            self.prev_n_legal = 0.0;
            return (base.exp(), Tensor::zeros([1], &dev));
        }

        let queries = hidden.narrow(0, chunk - m, m);
        let q = layers::rms_norm_unit_3d(heads(ptr.q.forward_2d(queries.clone(), amp)))
            * ptr.qn_w.val().reshape([2, 1, 32]);
        let ctrl = ptr.head_ctrl.forward_2d(queries.clone(), false);
        // The live document contains no internal BOS or missing IDs. Thus
        // sources 1..=col are exactly the legal ones. The previous two tokens
        // are direct offsets into ids, even for a window starting without BOS.
        let plane = m * width;
        // Append the final Witness row to the five feature planes in the same upload.
        let mut features = vec![0.0f32; 5 * plane + width];
        for r in 0..m {
            let col = t - m + r;
            for s in 1..=col {
                let at = r * width + s;
                features[at] = 1.0;
                features[3 * plane + at] = log_dist[col - s];
                features[4 * plane + at] = f32::from(s == col);
                if ids[col] == ids[s - 1] && ids[s - 1] != ptr.bos_id {
                    features[plane + at] = 1.0;
                    if s >= 2 {
                        features[2 * plane + at] = f32::from(ids[col - 1] == ids[s - 2]);
                        if r == m - 1 {
                            features[5 * plane + s] = 1.0;
                        }
                    }
                }
            }
        }
        let features =
            Tensor::<3>::from_data(TensorData::new(features, [5 * m + 1, 1, width]), &dev);
        let confirmed = features.clone().narrow(0, 5 * m, 1);
        let features = features.narrow(0, 0, 5 * m).reshape([5, m, width]);
        let mask = |i| features.clone().narrow(0, i, 1);
        let legal = mask(0);
        let rec = ctrl
            .clone()
            .narrow(1, 1, 2)
            .transpose()
            .reshape([2, m, 1])
            .tanh()
            * 2.0;
        let self_bias = Tensor::cat(
            vec![
                ctrl.clone().narrow(1, 3, 1).reshape([1, m, 1]),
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
        let scores = q
            .clone()
            .unsqueeze_dim(0)
            .matmul(k.swap_dims(2, 3))
            .squeeze_dim::<3>(0)
            * scale
            + mask(1) * ptr.beta1.val().reshape([2, 1, 1])
            + mask(2) * ptr.beta2.val().reshape([2, 1, 1])
            + rec * mask(3)
            + self_bias * mask(4)
            + (legal.clone().neg() + 1.0) * -1.0e9;

        // Match mixture_rows' exp(score - logsumexp) rounding for raw p0.
        // Neither the corrected alpha nor any earlier alignment is retained.
        let shift = scores.clone().detach().max_dim(2);
        let lse = (scores.clone() - shift.clone()).exp().sum_dim(2).log() + shift;
        let p0 = (scores.clone() - lse).exp() * legal.clone();
        let (shifted, count) = if m == 2 {
            // The penultimate row has sources 1..=t-2. No earlier p0 is needed.
            let prev = p0.clone().narrow(1, 0, 1).narrow(2, 0, width - 1);
            (
                Tensor::cat(vec![Tensor::zeros([2, 1, 1], &dev), prev], 2),
                (t - 2) as f32,
            )
        } else {
            let prev_raw = self.prev_p0.take().expect("missing Witness row");
            let prev_w = prev_raw.dims()[2];
            let prev = prev_raw.reshape([2, 1, prev_w]);
            let shifted = if prev_w >= width {
                Tensor::cat(
                    vec![Tensor::zeros([2, 1, 1], &dev), prev.narrow(2, 0, width - 1)],
                    2,
                )
            } else if prev_w == width - 1 {
                Tensor::cat(vec![Tensor::zeros([2, 1, 1], &dev), prev], 2)
            } else {
                Tensor::cat(
                    vec![
                        Tensor::zeros([2, 1, 1], &dev),
                        prev,
                        Tensor::zeros([2, 1, width - 1 - prev_w], &dev),
                    ],
                    2,
                )
            };
            (shifted, self.prev_n_legal)
        };
        self.prev_p0 = Some(p0.narrow(1, m - 1, 1).reshape([1, 2, width]).detach());
        self.prev_n_legal = (t - 1) as f32;
        let ratio = shifted * count * confirmed.clone();
        let local =
            (ratio.clone().log1p() - std::f32::consts::LN_2).clamp_max(3.0) * confirmed.clone();
        let lifts = (ratio.sum_dim(2).log1p() - confirmed.sum_dim(2).log1p()).clamp(-3.0, 3.0);
        let credit = Tensor::cat(
            vec![ptr.witness0.credit.val(), ptr.witness1.credit.val()],
            0,
        )
        .reshape([2, 1, 1]);
        let corrected = scores.narrow(1, m - 1, 1) + local * credit;
        let peaks = corrected.clone().max_dim(2).clamp(-1e4, 1e4);
        let alpha = softmax(corrected, 2) * legal.narrow(1, m - 1, 1);
        let sharp = alpha.clone().max_dim(2).clamp_min(1e-6).log();
        let ctx = alpha.clone().unsqueeze_dim(0).matmul(v).squeeze_dim::<3>(0);

        let head = |z: &Tensor<3>, j: usize| z.clone().narrow(0, j, 1).reshape([1, z.dims()[2]]);
        let scalar = |z: Tensor<1>, j: usize| z.narrow(0, j, 1).reshape([1, 1]);
        let mut mix = ctrl.slice([m - 1..m, 0..1]);
        for (i, stat) in [&peaks, &sharp, &lifts].into_iter().enumerate() {
            mix = mix + (head(stat, 0) - head(stat, 1)) * scalar(ptr.u_cmp.val(), i);
        }
        let verification = ptr.v5.as_ref().map(|p| {
            let c = layers::rms_norm_unit_3d(ctx.clone());
            let phi = (q.narrow(1, m - 1, 1) * c.clone() * p.w_ver.val().reshape([2, 1, 32]))
                .sum_dim(2)
                / 32.0f32.sqrt();
            let psi = (head(&c, 0) * head(&c, 1) * p.w_agr.val().reshape([1, 32])).sum_dim(1)
                / 32.0f32.sqrt();
            mix = mix.clone() + head(&phi, 0) * scalar(p.v_mix.val(), 0)
                - head(&phi, 1) * scalar(p.v_mix.val(), 1);
            (p, phi, psi)
        });
        let pi = sigmoid(mix);
        let other = pi.clone().neg() + 1.0;
        let blend = |z: &Tensor<3>| pi.clone() * head(z, 0) + other.clone() * head(z, 1);
        let gate_input = Tensor::cat(
            vec![
                queries.narrow(0, m - 1, 1),
                head(&ctx, 0),
                head(&ctx, 1),
                blend(&peaks),
            ],
            1,
        );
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
        let guard = (base.clone().max_dim(1).detach().clamp(-12.0, 0.0) + 3.0) / 3.0;
        let lam = sigmoid(gate + guard * ptr.confidence.val().reshape([1, 1]));
        // Dropping the always-illegal first column also keeps input-only BOS
        // out of the scatter indices. Repeated token IDs accumulate their mass.
        let scatter_ids = if width > t {
            let mut padded = vec![0u32; width - 1];
            padded[..(t - 1)].copy_from_slice(&ids[1..t]);
            generate::token_tensor(&padded, 1, &dev)
        } else {
            generate::token_tensor(&ids[1..], 1, &dev)
        };
        let copy = Tensor::<2>::zeros(base.dims(), &dev).scatter(
            1,
            scatter_ids,
            blend(&alpha).narrow(1, 1, width - 1),
            IndexingUpdateOp::Add,
        );
        let probs = base.exp() * (lam.clone().neg() + 1.0) + copy * lam.clone();
        (probs, lam.reshape([1]))
    }
}

/// One decoding stream. `len()` counts the retained input window, including
/// earlier documents. Tensor histories cover only the suffix since the last BOS.
pub struct KoraKvCache {
    window: Vec<u32>,
    last_out: Option<(Vec<f32>, f32)>,
    #[cfg(test)]
    prefills: usize,
    #[cfg(test)]
    readouts: usize,
    doc_start: usize,
    doc_id: i32,
    layers: Vec<LayerKvState>,
    loop_layers: Vec<Vec<LayerKvState>>,
    pointer: PointerKvState,
    sem_keys: Option<NormalizedSemBank>,
    v3_rho_tab: Option<Tensor<1>>,
    last_precision: Option<AmpPrecision>,
    log_dist: Vec<f32>,
    half_weights: Option<HalfWeightCache>,
    decode_bias: Option<DecodeBias>,
    rope_cos_gpu: Option<Tensor<4>>,
    rope_sin_gpu: Option<Tensor<4>>,
    zero_i32: Tensor<1, Int>,
    zero: Tensor<3>,
    one: Tensor<3>,
    route_trace_enabled: bool,
    route_trace_chunks: Vec<Tensor<2, Int>>,
}

impl KoraKvCache {
    pub fn new(cfg: &KoraConfig, device: &Device) -> Self {
        assert!(cfg.context > 0, "empty context");
        let loop_start = cfg.layers / 4;
        let loop_end = cfg.layers.saturating_sub(loop_start);
        let loop_len = loop_end.saturating_sub(loop_start);
        let extra_passes = if cfg.arch != ArchMode::Dense && cfg.loop_core && loop_len > 0 {
            cfg.loop_passes.saturating_sub(1).max(1)
        } else {
            0
        };
        Self {
            window: Vec::with_capacity(cfg.context),
            last_out: None,
            #[cfg(test)]
            prefills: 0,
            #[cfg(test)]
            readouts: 0,
            doc_start: 0,
            doc_id: 0,
            layers: (0..cfg.layers)
                .map(|_| LayerKvState::new(cfg.context))
                .collect(),
            loop_layers: (0..extra_passes)
                .map(|_| {
                    (0..loop_len)
                        .map(|_| LayerKvState::new(cfg.context))
                        .collect()
                })
                .collect(),
            pointer: PointerKvState::new(cfg.context),
            sem_keys: None,
            v3_rho_tab: None,
            last_precision: None,
            log_dist: (0..cfg.context).map(|i| (i as f32).ln_1p()).collect(),
            half_weights: None,
            decode_bias: None,
            rope_cos_gpu: None,
            rope_sin_gpu: None,
            zero_i32: Tensor::zeros([1], device),
            zero: Tensor::zeros([1, 1, 1], device),
            one: Tensor::ones([1, 1, 1], device),
            route_trace_enabled: false,
            route_trace_chunks: Vec::new(),
        }
    }

    /// Record ordered discrete MoE top-k expert IDs per layer visit across
    /// `prefill` and subsequent `decode_step` calls until `take_route_trace()`.
    pub fn enable_route_trace(&mut self) {
        self.route_trace_enabled = true;
        self.route_trace_chunks.clear();
    }

    /// Disable route tracing and return accumulated discrete MoE routes of shape
    /// `[rows_decoded_in_current_doc, moe_layer_visits * top_k]`, or `None` if empty.
    pub fn take_route_trace(&mut self) -> Option<Tensor<2, Int>> {
        self.route_trace_enabled = false;
        let mut chunks = std::mem::take(&mut self.route_trace_chunks);
        if chunks.is_empty() {
            None
        } else if chunks.len() == 1 {
            chunks.pop()
        } else {
            Some(Tensor::cat(chunks, 0))
        }
    }

    fn clear_document(&mut self) {
        self.last_out = None;
        for layer in &mut self.layers {
            layer.clear();
        }
        for pass_layers in &mut self.loop_layers {
            for layer in pass_layers {
                layer.clear();
            }
        }
        self.pointer.keys.clear();
        self.pointer.values.clear();
        self.pointer.prev_key = None;
        self.pointer.prev_p0 = None;
        self.pointer.prev_n_legal = 0.0;
        self.route_trace_chunks.clear();
    }

    /// Forget the current stream and any cached model-dependent data.
    pub fn reset(&mut self) {
        self.last_out = None;
        let context = self.log_dist.len();
        self.layers.fill_with(|| LayerKvState::new(context));
        for pass_layers in &mut self.loop_layers {
            pass_layers.fill_with(|| LayerKvState::new(context));
        }
        self.pointer = PointerKvState::new(context);
        self.window.clear();
        self.doc_start = 0;
        self.doc_id = 0;
        self.sem_keys = None;
        self.v3_rho_tab = None;
        self.half_weights = None;
        // A new model can change theta without changing the table shape.
        self.rope_cos_gpu = None;
        self.rope_sin_gpu = None;
        self.last_precision = None;
        self.route_trace_chunks.clear();
    }

    pub fn len(&self) -> usize {
        self.window.len()
    }

    pub fn is_empty(&self) -> bool {
        self.window.is_empty()
    }

    /// Tokens already scored, including retained documents before the last BOS.
    pub fn window(&self) -> &[u32] {
        &self.window
    }

    /// Return next-token probabilities, copy weight and the number of prompt
    /// tokens reused. Reset before changing model weights, loads or precision.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_or_continue(
        &mut self,
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        prompt_ids: &[u32],
        amp: impl Into<AmpPrecision>,
        device: &Device,
    ) -> (Vec<f32>, f32, usize) {
        let amp = amp.into();
        let target = generate::prompt_window(cfg, prompt_ids);
        let reused = self.len();
        if reused > 0
            && self.last_precision == Some(amp)
            && let Some(suffix) = target.strip_prefix(self.window())
        {
            if !suffix.is_empty() {
                let (probs, lam) =
                    self.append_and_score(model, loads, cfg, rope, suffix, amp, device);
                return (probs, lam, reused);
            }
            if let Some((probs, lam)) = &self.last_out {
                return (probs.clone(), *lam, reused);
            }
        }
        let (probs, lam) = self.prefill(model, loads, cfg, rope, target, amp, device);
        (probs, lam, 0)
    }

    /// Replace the cache with the newest context window. Empty prompts use BOS.
    /// The final distribution is independent of every document before the last.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &mut self,
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        prompt_ids: &[u32],
        amp: impl Into<AmpPrecision>,
        device: &Device,
    ) -> (Vec<f32>, f32) {
        let amp = amp.into();
        self.reset();
        self.last_precision = Some(amp);
        #[cfg(test)]
        {
            self.prefills += 1;
        }
        let target = generate::prompt_window(cfg, prompt_ids);
        self.append_and_score(model, loads, cfg, rope, target, amp, device)
    }

    /// Append one token and return (next-token probabilities, copy weight).
    /// The ordinary step is linear in document length. Evicting a token from
    /// the live document changes every surviving hidden state, so that case
    /// requires a fresh batched prefill for exact sliding-window semantics.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step(
        &mut self,
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        next_id: u32,
        amp: impl Into<AmpPrecision>,
        device: &Device,
    ) -> (Vec<f32>, f32) {
        self.append_and_score(
            model,
            loads,
            cfg,
            rope,
            std::slice::from_ref(&next_id),
            amp.into(),
            device,
        )
    }

    /// Retain the whole window for prefix matching, but rebuild only the last
    /// document after a BOS. Return the number of its rows already in the KV cache.
    fn append_window(&mut self, cfg: &KoraConfig, suffix: &[u32]) -> usize {
        debug_assert!(!suffix.is_empty());
        debug_assert!(suffix.len() == 1 || self.len() + suffix.len() <= cfg.context);
        let cached = self.len() - self.doc_start;
        let mut rebuild = false;
        for &id in suffix {
            assert!((id as usize) < cfg.vocab, "invalid token ID {id}");
            if self.len() == cfg.context {
                // Only a single decode step can overflow a normalized window.
                rebuild = self.doc_start == 0;
                let evicted = self.window.remove(0);
                self.doc_id -= i32::from(evicted == cfg.bos_id);
                self.doc_start = self.doc_start.saturating_sub(1);
            }
            if id == cfg.bos_id {
                self.doc_id += 1;
                self.doc_start = self.len();
                rebuild = true;
            }
            self.window.push(id);
        }
        if rebuild && cached > 0 {
            self.clear_document();
            return 0;
        }
        cached
    }

    fn prepare_rope(&mut self, rope: &RopeTable, device: &Device) {
        let shape = [1, 1, rope.context, rope.half_rope];
        if self.rope_cos_gpu.as_ref().is_none_or(|t| t.dims() != shape) {
            self.rope_cos_gpu = Some(Tensor::from_data(
                TensorData::new(rope.cos_cpu.clone(), shape),
                device,
            ));
            self.rope_sin_gpu = Some(Tensor::from_data(
                TensorData::new(rope.sin_cpu.clone(), shape),
                device,
            ));
        }
    }

    fn token_layout(
        &self,
        cfg: &KoraConfig,
        rope: &RopeTable,
        rel: usize,
        device: &Device,
    ) -> DocumentLayout {
        let ids = &self.window[self.doc_start..];
        assert!(rel < rope.context, "position outside RoPE context");
        let tok = ids[rel];
        let prev = |lag| rel.checked_sub(lag).map_or(cfg.vocab as u32, |i| ids[i]);
        let mask = |active| {
            if active {
                self.one.clone()
            } else {
                self.zero.clone()
            }
        };
        let valid = mask(tok != cfg.bos_id).reshape([1, 1]);
        let hr = rope.half_rope;
        let (rope_cos, rope_sin, rope_cos_full, rope_sin_full, rel_i32, doc_i32) =
            if crate::kernels::is_cube_device(device) {
                // Cube pRoPE reads only compact tables. Canon and DeltaNet read
                // rel_cpu for one row, and device Engram hashing needs >= 16 rows.
                let tiny = self.zero.clone().reshape([1, 1, 1, 1]);
                (
                    self.rope_cos_gpu
                        .as_ref()
                        .expect("prepared RoPE")
                        .clone()
                        .narrow(2, rel, 1),
                    self.rope_sin_gpu
                        .as_ref()
                        .expect("prepared RoPE")
                        .clone()
                        .narrow(2, rel, 1),
                    tiny.clone(),
                    tiny,
                    self.zero_i32.clone(),
                    self.zero_i32.clone(),
                )
            } else {
                let co_slice = &rope.cos_cpu[rel * hr..(rel + 1) * hr];
                let si_slice = &rope.sin_cpu[rel * hr..(rel + 1) * hr];
                let mut co_full = Vec::with_capacity(4 * hr);
                co_full.extend_from_slice(co_slice);
                co_full.resize(2 * hr, 1.0);
                co_full.extend_from_slice(co_slice);
                co_full.resize(4 * hr, 1.0);
                let mut si_full = Vec::with_capacity(4 * hr);
                si_full.extend(si_slice.iter().map(|&v| -v));
                si_full.resize(2 * hr, 0.0);
                si_full.extend_from_slice(si_slice);
                si_full.resize(4 * hr, 0.0);
                (
                    Tensor::from_data(TensorData::new(co_slice.to_vec(), [1, 1, 1, hr]), device),
                    Tensor::from_data(TensorData::new(si_slice.to_vec(), [1, 1, 1, hr]), device),
                    Tensor::from_data(TensorData::new(co_full, [1, 1, 1, 4 * hr]), device),
                    Tensor::from_data(TensorData::new(si_full, [1, 1, 1, 4 * hr]), device),
                    Tensor::from_data(TensorData::new(vec![rel as i32], [1]), device),
                    Tensor::from_data(TensorData::new(vec![self.doc_id], [1]), device),
                )
            };
        DocumentLayout {
            batch: 1,
            seq_len: 1,
            ids_cpu: vec![tok],
            docs_cpu: vec![self.doc_id],
            rel_cpu: vec![rel],
            prev_cpu: vec![prev(1)],
            prev2_cpu: vec![prev(2)],
            rope_cos,
            rope_sin,
            rope_cos_full,
            rope_sin_full,
            attn_bias: self.zero.clone().reshape([1, 1, 1, 1]),
            canon_masks: [mask(rel >= 1), mask(rel >= 2), mask(rel >= 3)],
            rel_i32,
            doc_i32,
            valid_f: valid.clone(),
            valid_e2_f: valid,
        }
    }

    fn advance_no_logits(
        &mut self,
        model: &KoraModel,
        loads: &KoraLoadStates,
        layout: &DocumentLayout,
        amp: AmpPrecision,
        device: &Device,
    ) -> Tensor<2> {
        trunk(self, model, loads, layout, amp, device).reshape([layout.seq_len, model.d_model])
    }

    #[allow(clippy::too_many_arguments)]
    fn append_and_score(
        &mut self,
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        suffix: &[u32],
        amp: AmpPrecision,
        device: &Device,
    ) -> (Vec<f32>, f32) {
        assert_eq!(self.layers.len(), model.layers.len());
        let loop_start = model.layers.len() / 4;
        let loop_end = model.layers.len().saturating_sub(loop_start);
        let loop_len = loop_end.saturating_sub(loop_start);
        let expected_extra = if model.loop_embed.is_some() && loop_len > 0 {
            model.loop_passes.saturating_sub(1).max(1)
        } else {
            0
        };
        assert_eq!(self.loop_layers.len(), expected_extra);
        assert!(self.loop_layers.iter().all(|p| p.len() == loop_len));
        let cached = self.append_window(cfg, suffix);
        let t = self.len() - self.doc_start;
        if let Some(bank) = &model.bank {
            self.sem_keys.get_or_insert_with(|| bank.normalize_keys());
        }
        if self.v3_rho_tab.is_none() {
            self.v3_rho_tab = model.memory.as_ref().and_then(|m| m.v3_table_rms());
        }

        // The trunk depends on earlier KV and Canon rows, but never on the
        // pointer. Batch all new pointer projections and cache appends below.
        let mut pointer_rows = Vec::new();
        // Adaptive prefill advances the same per-token state machine as decode.
        // Pointer projections remain batched, including across context rebuilds.
        let tokenwise = model.ouro_halt.is_some() || cached > 0;
        if amp == AmpPrecision::F32 || device.is_autodiff() {
            self.half_weights = None;
        } else if self
            .half_weights
            .as_ref()
            .is_none_or(|w| w.amp != amp || w.layers.len() != model.layers.len())
        {
            self.half_weights = Some(HalfWeightCache::new(model, amp));
        }
        if (tokenwise || t == 1) && crate::kernels::is_cube_device(device) {
            self.prepare_rope(rope, device);
        }
        if tokenwise && t > cached + 1 {
            if model.pointer.is_some() {
                pointer_rows.reserve_exact(suffix.len());
            }
            for rel in cached..t - 1 {
                let layout = self.token_layout(cfg, rope, rel, device);
                let h = self.advance_no_logits(model, loads, &layout, amp, device);
                if model.pointer.is_some() {
                    pointer_rows.push(h);
                }
            }
        }
        let layout = if !tokenwise && t > 1 {
            let ids = &self.window[self.doc_start..];
            let mut layout = DocumentLayout::build(
                ids,
                ids,
                1,
                ids.len(),
                cfg.bos_id,
                cfg.vocab as u32,
                rope,
                device,
            );
            layout.docs_cpu.fill(self.doc_id);
            layout
        } else {
            self.token_layout(cfg, rope, t - 1, device)
        };
        let mut h = self.advance_no_logits(model, loads, &layout, amp, device);
        #[cfg(test)]
        {
            self.readouts += 1;
        }
        let rows = layout.seq_len;
        let d = model.d_model;
        let last = h.clone().narrow(0, rows - 1, 1);
        let weight = if model.output_vocab < model.vocab {
            model.emb.val().slice([0..model.output_vocab, 0..d])
        } else {
            model.emb.val()
        };
        let logits = generate::linear_logits(last, weight, amp);
        let base = log_softmax(logits, 1);
        let (probs, lam) = if let Some(ptr) = &model.pointer {
            if !pointer_rows.is_empty() {
                pointer_rows.push(h);
                h = Tensor::cat(pointer_rows, 0);
            }
            let ids = &self.window[self.doc_start..];
            self.pointer.mixture(ptr, h, base, ids, &self.log_dist, amp)
        } else {
            (base.exp(), self.zero.clone().reshape([1]))
        };
        // Synchronize once, after both the vocabulary and the gate are ready.
        let mut out = Tensor::cat(vec![probs.reshape([model.output_vocab]), lam], 0)
            .into_data()
            .try_to_vec::<f32>()
            .expect("FP32 next-token distribution");
        let weight = out.pop().expect("copy weight");
        // Reuse the host buffer across ordinary decode steps.
        let (saved, lam) = self.last_out.get_or_insert_default();
        saved.clone_from(&out);
        *lam = weight;
        (out, weight)
    }
}

/// Cached counterpart of `KoraGenerator`, sharing its sampler and stop policy.
pub struct KvCachedGenerator;

impl KvCachedGenerator {
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        prompt_ids: &[u32],
        gen_cfg: &GenerateConfig,
        amp: impl Into<AmpPrecision>,
        device: &Device,
    ) -> GenerateOutput {
        Self::generate_stream(
            model,
            loads,
            cfg,
            rope,
            prompt_ids,
            gen_cfg,
            amp,
            device,
            |_, _| true,
        )
    }

    /// Deliver every sampled token (including a stop ID) with its copy weight.
    /// Returning false keeps that token and stops before the next model call.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream<F: FnMut(u32, f32) -> bool>(
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        prompt_ids: &[u32],
        gen_cfg: &GenerateConfig,
        amp: impl Into<AmpPrecision>,
        device: &Device,
        on_token: F,
    ) -> GenerateOutput {
        let mut cache = KoraKvCache::new(cfg, device);
        Self::generate_with_cache(
            &mut cache, model, loads, cfg, rope, prompt_ids, gen_cfg, amp, device, on_token,
        )
    }

    /// Stream with a caller-owned cache. Pass the entire prompt on each turn.
    /// The last sampled token is scored only if the next prompt includes it.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_cache<F: FnMut(u32, f32) -> bool>(
        cache: &mut KoraKvCache,
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        prompt_ids: &[u32],
        gen_cfg: &GenerateConfig,
        amp: impl Into<AmpPrecision>,
        device: &Device,
        on_token: F,
    ) -> GenerateOutput {
        let amp = amp.into();
        generate::sample_tokens(
            cfg,
            prompt_ids,
            gen_cfg,
            |ids, step| {
                if step == 0 {
                    let (probs, lam, _) =
                        cache.prefill_or_continue(model, loads, cfg, rope, ids, amp, device);
                    (probs, lam)
                } else {
                    cache.decode_step(model, loads, cfg, rope, ids[ids.len() - 1], amp, device)
                }
            },
            on_token,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::KoraGenerator;
    use burn::module::Param;

    // The usual initialization makes Canon an identity and zeros several
    // pointer controls. Exercise those branches even without a checkpoint.
    fn fixture(cfg: &KoraConfig, dev: &Device) -> KoraModel {
        dev.seed(4829);
        let mut model = KoraModel::new(cfg, dev);
        for block in &mut model.layers {
            for conv in [&mut block.canon0, &mut block.canon1].into_iter().flatten() {
                let taps = Tensor::<1>::from_data([1.0f32, 0.19, -0.07, 0.035], dev);
                conv.weight = Param::from_tensor(taps.reshape([4, 1]).repeat_dim(1, cfg.d));
            }
        }
        if let Some(lam) = &mut model.backout_lam {
            *lam = Param::from_tensor(Tensor::from_data([0.03f32, -0.06, 0.02], dev));
        }
        if let Some(ptr) = &mut model.pointer {
            ptr.head_ctrl.bias = Some(Param::from_tensor(Tensor::from_data(
                [0.14f32, -0.23, 0.11, 0.32],
                dev,
            )));
            ptr.self_bias_1 = Param::from_tensor(Tensor::from_data([-0.13f32], dev));
            ptr.u_cmp = Param::from_tensor(Tensor::from_data([0.07f32, -0.12, 0.28], dev));
            ptr.w_sharp = Param::from_tensor(Tensor::from_data([-0.04f32, 0.09], dev));
            if let Some(v5) = &mut ptr.v5 {
                v5.v_mix = Param::from_tensor(Tensor::from_data([0.32f32, -0.15], dev));
                v5.v_gate = Param::from_tensor(Tensor::from_data([-0.1f32, 0.25], dev));
                v5.v_agr_gate = Param::from_tensor(Tensor::from_data([0.17f32], dev));
            }
        }
        // Populate zero-initialized v4.0 DeltaNet and Kora-Loop parameters when enabled so
        // tests exercise data-dependent alpha/beta gates (including beta > 1) and pass cues.
        for (layer_idx, block) in model.layers.iter_mut().enumerate() {
            if let Some(da) = &mut block.attn.delta_alpha {
                let [in_d, out_d] = da.weight.dims();
                let vals: Vec<f32> = (0..in_d * out_d)
                    .map(|i| (((i * 19 + layer_idx * 37) % 97) as f32 - 48.0) * 0.015)
                    .collect();
                da.weight = Param::from_tensor(Tensor::from_data(
                    TensorData::new(vals, [in_d, out_d]),
                    dev,
                ));
            }
            if let Some(db) = &mut block.attn.delta_beta {
                let [in_d, out_d] = db.weight.dims();
                let vals: Vec<f32> = (0..in_d * out_d)
                    .map(|i| (((i * 23 + layer_idx * 41) % 89) as f32 - 44.0) * 0.025)
                    .collect();
                db.weight = Param::from_tensor(Tensor::from_data(
                    TensorData::new(vals, [in_d, out_d]),
                    dev,
                ));
            }
        }
        if let Some(le) = &mut model.loop_embed {
            let vals: Vec<f32> = (0..cfg.d)
                .map(|i| ((i as f32) * 0.37).sin() * 0.15)
                .collect();
            *le = Param::from_tensor(Tensor::from_data(TensorData::new(vals, [cfg.d]), dev));
        }
        model
    }

    fn assert_close(got: (Vec<f32>, f32), expected: (Vec<f32>, f32), ids: &[u32]) {
        assert_eq!(got.0.len(), expected.0.len());
        assert!(got.0.iter().all(|p| p.is_finite() && *p >= 0.0));
        assert!((got.0.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let max_abs_diff = got
            .0
            .iter()
            .zip(&expected.0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_diff < 1e-5,
            "ids={ids:?} max error={max_abs_diff:e}"
        );
        assert!(
            (got.1 - expected.1).abs() < 1e-5,
            "ids={ids:?} lambda={} expected={}",
            got.1,
            expected.1
        );
    }

    fn check_prefixes(cfg: KoraConfig, prompt: &[u32], steps: &[u32]) {
        let dev = Device::flex();
        let model = fixture(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let reference = |ids: &[u32]| {
            KoraGenerator::next_token_probs(&model, &loads, &cfg, &rope, ids, false, &dev)
        };
        let mut cache = KoraKvCache::new(&cfg, &dev);
        assert!(cache.is_empty());
        let mut ids = prompt.to_vec();
        let mut got = cache.prefill(&model, &loads, &cfg, &rope, &ids, false, &dev);
        assert_eq!(
            cache.v3_rho_tab.is_some(),
            model.memory.as_ref().is_some_and(|m| m.v3.is_some())
        );
        if ids.is_empty() {
            ids.push(cfg.bos_id);
        }
        for step in 0..=steps.len() {
            if step > 0 {
                let id = steps[step - 1];
                ids.push(id);
                got = cache.decode_step(&model, &loads, &cfg, &rope, id, false, &dev);
            }
            assert_eq!(cache.len(), ids.len().min(cfg.context));
            let doc_len = cache.len() - cache.doc_start;
            for layer in &cache.layers {
                assert_eq!(layer.k_rot.len(), doc_len);
                assert_eq!(layer.v_mixed.len(), doc_len);
            }
            if model.pointer.is_some() {
                assert_eq!(cache.pointer.keys.len(), doc_len);
                assert_eq!(cache.pointer.values.len(), doc_len);
            }
            if cfg.arch == ArchMode::Full && doc_len > 1 {
                assert!(got.1 > 0.0 && got.1 < 1.0);
                assert_eq!(cache.pointer.prev_n_legal, (doc_len - 1) as f32);
                assert_eq!(
                    cache.pointer.prev_p0.as_ref().unwrap().dims(),
                    [1, 2, doc_len]
                );
            } else {
                assert_eq!(got.1, 0.0);
            }
            assert_eq!(got.0.len(), cfg.output_vocab);
            assert_close(got.clone(), reference(&ids), &ids);
        }
        cache.reset();
        assert!(cache.is_empty());
        assert!(cache.v3_rho_tab.is_none() && cache.sem_keys.is_none());
        let got = cache.decode_step(&model, &loads, &cfg, &rope, 21, false, &dev);
        assert_close(got, reference(&[21]), &[21]);
    }

    fn check_multi_bos(arch: ArchMode, vstack: bool) {
        let cfg = KoraConfig::mini(arch).with_vstack(vstack);
        let prompt = [0, 68, 11, 0, 15, 17, 19, 23, 15, 17, 19, 23, 15];
        let steps = [17, 19, 23, 0, 15, 17, 15, 17, 15, 17];
        check_prefixes(cfg, &prompt, &steps);
    }

    #[test]
    fn decode_bias_matches_host_mask_across_growth_and_reset() {
        let dev = Device::flex();
        let mut masks = DecodeBias::new(97, &dev);
        for (cap, valid) in [(64, 1), (64, 1), (64, 63), (64, 64), (97, 65), (97, 1)] {
            let bias = masks.get(cap, valid);
            if cap == valid {
                assert!(bias.is_none());
                continue;
            }
            let bias = bias.unwrap();
            assert_eq!(bias.dims(), [1, 1, 1, cap]);
            let data = bias.into_data().try_into_vec::<f32>().unwrap();
            assert!(data[..valid].iter().all(|v| v.to_bits() == 0));
            assert!(data[valid..].iter().all(|&v| v == -1.0e9));
        }
    }

    #[test]
    fn half_weights_match_uncached_tokenwise_trunk() {
        let dev = Device::flex();
        for cfg in [
            KoraConfig::mini(ArchMode::Dense),
            KoraConfig::mini(ArchMode::Full)
                .with_vstack(true)
                .with_hybrid_deltanet(true)
                .with_deltanet_kda(true)
                .with_shared_global_kv(true)
                .with_loop_passes(2)
                .with_adaptive_loop(true)
                .with_bounded_relu2(true),
        ] {
            let mut model = fixture(&cfg, &dev);
            model.adaptive_exit_threshold = 1.0;
            let loads = KoraLoadStates::new(&cfg, &dev);
            let rope = RopeTable::new(&cfg);
            for amp in [AmpPrecision::F16, AmpPrecision::Bf16] {
                let mut cache = KoraKvCache::new(&cfg, &dev);
                let mut reference = KoraKvCache::new(&cfg, &dev);
                cache.prefill(&model, &loads, &cfg, &rope, &[0], amp, &dev);
                reference.prefill(&model, &loads, &cfg, &rope, &[0], amp, &dev);
                assert_eq!(cache.half_weights.as_ref().unwrap().amp, amp);
                reference.half_weights = None;
                for (pos, id) in [(1, 5), (2, 7)] {
                    cache.append_window(&cfg, &[id]);
                    reference.append_window(&cfg, &[id]);
                    let layout = cache.token_layout(&cfg, &rope, pos, &dev);
                    let got = cache.advance_no_logits(&model, &loads, &layout, amp, &dev);
                    let expected = reference.advance_no_logits(&model, &loads, &layout, amp, &dev);
                    assert_eq!(got.into_data().as_bytes(), expected.into_data().as_bytes());
                }
            }
        }
    }

    #[test]
    fn half_weights_refresh_on_prefill_and_bypass_autodiff() {
        let cfg = KoraConfig::mini(ArchMode::Dense);
        let rope = RopeTable::new(&cfg);
        for dev in [Device::flex(), Device::flex().autodiff()] {
            let mut model = fixture(&cfg, &dev);
            let loads = KoraLoadStates::new(&cfg, &dev);
            let mut cache = KoraKvCache::new(&cfg, &dev);
            let amp = AmpPrecision::F16;
            cache.prefill(&model, &loads, &cfg, &rope, &[1, 2], amp, &dev);
            if dev.is_autodiff() {
                assert!(cache.half_weights.is_none());
                continue;
            }
            assert!(cache.half_weights.is_some());
            model.layers[0].attn.q.weight = Param::from_tensor(Tensor::zeros([cfg.d, cfg.d], &dev));
            cache.prefill(&model, &loads, &cfg, &rope, &[1, 2], amp, &dev);
            let q = cache.half_weights.as_ref().unwrap().layers[0]
                .attn_q
                .clone();
            assert_eq!(
                q.cast(FloatDType::F32).abs().max().into_scalar::<f32>(),
                0.0
            );
            cache.reset();
            assert!(cache.half_weights.is_none());
            cache.decode_step(&model, &loads, &cfg, &rope, 1, AmpPrecision::F32, &dev);
            assert!(cache.half_weights.is_none());
        }
    }

    #[test]
    fn adaptive_loop_carries_each_visit_and_matches_tokenwise_prefill() {
        let dev = Device::flex();
        for (hybrid, kda, shared) in [
            (false, false, false),
            (true, false, false),
            (true, true, true),
        ] {
            let cfg = KoraConfig::mini(ArchMode::Full)
                .with_vstack(true)
                .with_hybrid_deltanet(hybrid)
                .with_deltanet_kda(kda)
                .with_shared_global_kv(shared)
                .with_loop_passes(3)
                .with_adaptive_loop(true);
            let mut model = fixture(&cfg, &dev);
            let loads = KoraLoadStates::new(&cfg, &dev);
            let rope = RopeTable::new(&cfg);
            let mut cache = KoraKvCache::new(&cfg, &dev);
            let ids = [0, 5, 7, 5, 9];
            let out = cache.prefill(&model, &loads, &cfg, &rope, &ids, false, &dev);
            // Compare each forced depth with the ordinary fixed-depth decoder
            // sharing the exact same initialized weights and nonzero loop cue.
            for (depth, threshold) in [(1, 0.5), (2, 0.75), (3, 1.0)] {
                let mut hard = model.clone();
                hard.adaptive_exit_threshold = threshold;
                let fixed_cfg = cfg
                    .clone()
                    .with_adaptive_loop(false)
                    .with_loop_passes(depth);
                let mut fixed = model.clone();
                fixed.ouro_halt = None;
                fixed.loop_passes = depth;
                if depth == 1 {
                    fixed.loop_embed = None;
                }
                let mut h = KoraKvCache::new(&cfg, &dev);
                let mut f = KoraKvCache::new(&fixed_cfg, &dev);
                for (i, &id) in ids.iter().enumerate() {
                    let actual = h.decode_step(&hard, &loads, &cfg, &rope, id, false, &dev);
                    let expected =
                        f.decode_step(&fixed, &loads, &fixed_cfg, &rope, id, false, &dev);
                    assert_close(actual, expected, &ids[..=i]);
                }
            }
            let mut single = KoraKvCache::new(&cfg, &dev);
            for (i, &id) in ids.iter().enumerate() {
                let got = single.decode_step(&model, &loads, &cfg, &rope, id, false, &dev);
                if i + 1 == ids.len() {
                    assert_close(got, out.clone(), &ids);
                }
            }
            // The initially symmetric gate crosses the threshold on pass one.
            let equal = |a: Tensor<4>, b: Tensor<4>| {
                assert_eq!(a.into_data(), b.into_data());
            };
            for pass in &cache.loop_layers {
                for (offset, state) in pass.iter().enumerate() {
                    let j = cfg.layers / 4 + offset;
                    let source = &cache.layers[j];
                    if cfg.is_deltanet_layer(j) {
                        equal(
                            state.delta_state.clone().unwrap(),
                            source.delta_state.clone().unwrap(),
                        );
                    } else if cfg.global_kv_owner(j).is_none() {
                        assert_eq!(state.k_rot.len(), ids.len());
                        equal(state.k_rot.view(), source.k_rot.view());
                        equal(state.v_mixed.view(), source.v_mixed.view());
                    } else {
                        assert_eq!(state.k_rot.len(), 0);
                    }
                    for (dst, src) in [
                        (&state.canon0_hist, &source.canon0_hist),
                        (&state.canon1_hist, &source.canon1_hist),
                    ] {
                        for i in 0..3 {
                            assert_eq!(
                                dst.0[i].clone().unwrap().into_data(),
                                src.0[i].clone().unwrap().into_data()
                            );
                        }
                    }
                }
            }
            for (id, threshold) in [(3, 1.0), (7, 0.7), (1, 0.5), (2, 1.0), (0, 0.5), (4, 1.0)] {
                model.adaptive_exit_threshold = threshold;
                let a = cache.decode_step(&model, &loads, &cfg, &rope, id, false, &dev);
                let b = single.decode_step(&model, &loads, &cfg, &rope, id, false, &dev);
                assert_close(a, b, cache.window());
                for pass in &cache.loop_layers {
                    for (offset, state) in pass.iter().enumerate() {
                        let j = cfg.layers / 4 + offset;
                        if !cfg.is_deltanet_layer(j) && cfg.global_kv_owner(j).is_none() {
                            assert_eq!(state.k_rot.len(), cache.len() - cache.doc_start);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn append_buffer_reuses_storage_and_grows_only_at_capacity() {
        let dev = Device::flex();
        let mut cache = KvAppendBuf::new(300);
        let data = (0..1200).map(|i| i as f32).collect::<Vec<_>>();
        let rows = Tensor::<4>::from_data(TensorData::new(data, [1, 2, 300, 2]), &dev);
        for (i, cap) in [64, 128, 256, 300].into_iter().enumerate() {
            for len in cache.len() + 1..=cap {
                let live = cache.append(rows.clone().narrow(2, len - 1, 1));
                let buf = cache.buf.as_ref().unwrap();
                assert_eq!(cache.allocations, i + 1);
                assert_eq!(buf.dims(), [1, 2, cap, 2]);
                assert_eq!(live.dims(), [1, 2, len, 2]);
                // Flex shares the prefix and regains unique ownership after use.
                assert!(!buf.can_mut());
                assert_eq!(
                    live.into_data().try_to_vec::<f32>().unwrap(),
                    rows.clone()
                        .narrow(2, 0, len)
                        .into_data()
                        .try_to_vec::<f32>()
                        .unwrap()
                );
                assert!(buf.can_mut());
            }
        }
    }

    #[test]
    fn preallocated_kv_matches_generator_across_growth_eviction_and_bos() {
        let dev = Device::flex();
        let mut cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        cfg.heads = 4;
        cfg.kv = 2;
        cfg.context = 128;
        let model = fixture(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let mut cache = KoraKvCache::new(&cfg, &dev);
        let reference = |ids: &[u32]| {
            KoraGenerator::next_token_probs(&model, &loads, &cfg, &rope, ids, false, &dev)
        };
        fn buffers(cache: &KoraKvCache) -> impl Iterator<Item = &KvAppendBuf> {
            cache
                .layers
                .iter()
                .flat_map(|layer| [&layer.k_rot, &layer.v_mixed])
                .chain([&cache.pointer.keys, &cache.pointer.values])
        }
        let mut ids: Vec<_> = (0..128).map(|i| 1 + (i * 13) % 97).collect();
        // The pointer appends a multi-row suffix across the first growth boundary.
        for end in [63, 67, 128] {
            let prefix = &ids[..end];
            let before = cache.len();
            let (probs, lam, reused) =
                cache.prefill_or_continue(&model, &loads, &cfg, &rope, prefix, false, &dev);
            assert_eq!(reused, before);
            assert_close((probs, lam), reference(prefix), prefix);
            for buf in buffers(&cache) {
                assert_eq!(buf.len(), end);
                assert_eq!(buf.allocations, if end <= 64 { 1 } else { 2 });
                assert!(buf.buf.as_ref().unwrap().can_mut());
            }
        }
        // Rebuild a full sliding window, then overwrite the prefix at each BOS.
        for tok in [23, 0, 0, 12, 14, 12] {
            ids.push(tok);
            let got = cache.decode_step(&model, &loads, &cfg, &rope, tok, false, &dev);
            assert_close(got, reference(&ids), &ids);
            for buf in buffers(&cache) {
                assert_eq!(buf.len(), cache.len() - cache.doc_start);
                assert_eq!(buf.allocations, 2);
                assert_eq!(buf.buf.as_ref().unwrap().dims()[2], cfg.context);
            }
        }
        cache.reset();
        assert!(buffers(&cache).all(|buf| buf.len() == 0 && buf.buf.is_none()));
    }

    #[test]
    fn canon_history_matches_pairwise_forward_exactly() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Trunk);
        let rope = RopeTable::new(&cfg);
        let conv = CanonConv {
            weight: Param::from_tensor(Tensor::ones([4, 1], &dev)),
        };
        // At position 3 the right pair rounds 2^24 + 1 down to 2^24.
        // Adding the taps from left to right would give 1 instead of 0.
        let samples = [1.0f32, 16_777_216.0, -16_777_216.0, 0.0, 3.0, -0.75, 2.0];
        let x = Tensor::<1>::from_data(samples, &dev).reshape([1, samples.len(), 1]);
        let mut history = CanonHistory::default();
        let mut cache = KoraKvCache::new(&cfg, &dev);
        for pos in 0..samples.len() {
            cache.append_window(&cfg, &[pos as u32]);
            let ids = cache.window();
            let layout = DocumentLayout::build(
                ids,
                ids,
                1,
                ids.len(),
                cfg.bos_id,
                cfg.vocab as u32,
                &rope,
                &dev,
            );
            let batch = conv.forward(x.clone().narrow(1, 0, ids.len()), &layout);
            let expected = batch.narrow(1, pos, 1);
            let step = cache.token_layout(&cfg, &rope, pos, &dev);
            let got = history.apply(&conv, x.clone().narrow(1, pos, 1), &step);
            assert_eq!(
                got.into_data().try_to_vec::<f32>().unwrap(),
                expected.into_data().try_to_vec::<f32>().unwrap(),
                "pos={pos}"
            );
        }
    }

    #[test]
    fn triangular_prefill_matches_full_attention_for_both_block_sizes() {
        let dev = Device::flex();
        let mut cfg = KoraConfig::mini(ArchMode::Dense);
        cfg.context = 1025;
        let rope = RopeTable::new(&cfg);
        for t in [300, 1025] {
            let ids = vec![1; t];
            let bias =
                DocumentLayout::build(&ids, &ids, 1, t, cfg.bos_id, cfg.vocab as u32, &rope, &dev)
                    .attn_bias;
            let data = |heads: usize, scale: f32| {
                let values = (0..heads * t * 4)
                    .map(|i| (i as f32 * scale).sin())
                    .collect::<Vec<f32>>();
                Tensor::from_data(TensorData::new(values, [1, heads, t, 4]), &dev)
            };
            let (q, k, v) = (data(2, 0.13), data(1, 0.07), data(1, 0.19));
            let actual = LayerKvState::causal_context(
                q.clone(),
                k.clone(),
                v.clone(),
                &bias,
                AmpPrecision::F32,
            );
            let expected = LayerKvState::attend(q, k, v, Some(bias), AmpPrecision::F32);
            let err = (actual - expected).abs().max().into_scalar::<f32>();
            assert!(err < 1e-6, "T={t} max attention error {err:e}");
        }
    }

    #[test]
    fn triangular_prefill_matches_uncached_generator_at_300_tokens() {
        let mut cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        cfg.heads = 4;
        cfg.kv = 2;
        cfg.context = 301;
        // Keep a single document so the final block has 44 queries and 300 keys.
        let ids: Vec<_> = (0..300).map(|i| 1 + (i * 13) % 97).collect();
        check_prefixes(cfg, &ids, &[23]);
    }

    #[test]
    fn kv_cache_matches_full_prefix_baseline_multi_bos() {
        check_multi_bos(ArchMode::Full, false);
    }

    #[test]
    fn kv_cache_matches_full_prefix_vstack() {
        check_multi_bos(ArchMode::Full, true);
    }

    #[test]
    fn kv_cache_matches_full_prefix_dense_and_trunk() {
        for arch in [ArchMode::Dense, ArchMode::Trunk] {
            for vstack in [false, true] {
                check_multi_bos(arch, vstack);
            }
        }
    }

    #[test]
    fn kv_cache_input_only_bos_and_sliding_window() {
        let mut cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        cfg.vocab = 129;
        cfg.bos_id = 128;
        cfg.heads = 4;
        cfg.kv = 2;
        cfg.context = 6;
        // Evict old documents first, then the active BOS, then ordinary IDs.
        check_prefixes(cfg, &[4, 3, 5, 128, 128, 0, 7], &[0, 7, 0, 7, 0, 128, 0, 7]);
        let mut single = KoraConfig::mini(ArchMode::Full);
        single.context = 1;
        check_prefixes(single, &[], &[9, 0, 3]);
    }

    #[test]
    fn kv_cache_bos_isolates_every_cached_state() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        let model = fixture(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let mut a = KoraKvCache::new(&cfg, &dev);
        let mut b = KoraKvCache::new(&cfg, &dev);
        a.prefill(&model, &loads, &cfg, &rope, &[1, 8, 3, 1, 8], false, &dev);
        b.prefill(&model, &loads, &cfg, &rope, &[0, 5, 0, 9], false, &dev);
        for tok in [0, 0, 8, 3, 8, 3, 8] {
            let x = a.decode_step(&model, &loads, &cfg, &rope, tok, false, &dev);
            let y = b.decode_step(&model, &loads, &cfg, &rope, tok, false, &dev);
            assert_eq!(x, y);
        }
    }

    #[test]
    fn suffix_extension_scores_once_and_preserves_witness_across_turns() {
        for arch in [ArchMode::Dense, ArchMode::Trunk, ArchMode::Full] {
            for vstack in [false, true] {
                for input_only_bos in [false, true] {
                    let mut cfg = KoraConfig::mini(arch).with_vstack(vstack);
                    if input_only_bos {
                        cfg.bos_id = cfg.output_vocab as u32;
                        cfg.vocab = cfg.output_vocab + 1;
                        cfg.heads = 4;
                        cfg.kv = 2;
                    }
                    check_suffixes(cfg);
                }
            }
        }
    }

    fn check_suffixes(cfg: KoraConfig) {
        let dev = Device::flex();
        let model = fixture(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let mut cache = KoraKvCache::new(&cfg, &dev);
        let mut fresh = KoraKvCache::new(&cfg, &dev);
        let mut reference =
            |ids: &[u32]| fresh.prefill(&model, &loads, &cfg, &rope, ids, false, &dev);
        let prefix = [7, cfg.bos_id, 15, 17, 15, 17];
        let suffix = [15, 17, 19, 15, 17, 23, 19, 15, 17, 23, 15, 17];
        for k in [1, 2, 5, 12] {
            for reset in [false, true] {
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&suffix[..k]);
                if reset {
                    ids[prefix.len() + (k - 1) / 2] = cfg.bos_id;
                    if k == 12 {
                        ids[prefix.len() + 1] = cfg.bos_id;
                    }
                }
                cache.prefill(&model, &loads, &cfg, &rope, &prefix, false, &dev);
                let before = cache.readouts;
                let (probs, lam, reused) =
                    cache.prefill_or_continue(&model, &loads, &cfg, &rope, &ids, false, &dev);
                assert_eq!(reused, prefix.len());
                assert_eq!(cache.window(), ids);
                assert_eq!(cache.readouts, before + 1);
                assert_close((probs.clone(), lam), reference(&ids), &ids);

                let repeat =
                    cache.prefill_or_continue(&model, &loads, &cfg, &rope, &ids, false, &dev);
                assert_eq!(repeat, (probs, lam, ids.len()));
                assert_eq!(cache.readouts, before + 1);

                // A single-token step now needs the final cached p0 and shifted key.
                ids.push(15);
                let got = cache.decode_step(&model, &loads, &cfg, &rope, 15, false, &dev);
                assert_close(got, reference(&ids), &ids);
            }
        }
    }

    #[test]
    fn prefill_or_continue_matches_fresh_windows_and_counts_reuse() {
        let dev = Device::flex();
        let mut cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        cfg.context = 8;
        let model = fixture(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let mut cache = KoraKvCache::new(&cfg, &dev);
        let mut fresh = KoraKvCache::new(&cfg, &dev);
        let turns: &[(&[u32], usize)] = &[
            (&[], 0),
            (&[], 1),
            (&[0, 15, 17], 1),
            (&[0, 15, 17, 15, 17], 3),
            (&[0, 15, 17, 15, 17], 5),
            (&[0, 15, 19], 0),
            (&[0, 15, 19, 0, 0, 23, 24], 3),
            (&[0, 15, 19, 0, 0, 23, 24, 23], 7),
            (&[0, 15, 19, 0, 0, 23, 24, 23, 24], 0),
            (&[99, 15, 19, 0, 0, 23, 24, 23, 24], 8),
            (&[15, 19], 0),
            (&[70, 15, 19, 1, 2, 3, 4, 5, 6], 2),
        ];
        for &(ids, expected_reuse) in turns {
            let before = cache.prefills;
            let (probs, lam, reused) =
                cache.prefill_or_continue(&model, &loads, &cfg, &rope, ids, false, &dev);
            assert_eq!(reused, expected_reuse, "ids={ids:?}");
            assert_eq!(cache.prefills - before, usize::from(reused == 0));
            let expected = fresh.prefill(&model, &loads, &cfg, &rope, ids, false, &dev);
            assert_eq!(cache.window(), fresh.window());
            assert_close((probs, lam), expected, ids);
        }
        cache.reset();
        assert!(cache.window().is_empty() && cache.last_out.is_none());
    }

    #[test]
    fn streaming_matches_seeded_generation_and_stops_after_the_callback() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let model = fixture(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let prompt = [0, 15, 17, 15, 17];
        let mut options = GenerateConfig {
            max_new_tokens: 4,
            top_k: 23,
            top_p: 0.9,
            ..Default::default()
        };
        let expected = KvCachedGenerator::generate(
            &model, &loads, &cfg, &rope, &prompt, &options, false, &dev,
        );
        let stream = |options: &GenerateConfig, limit: usize| {
            let mut ids = Vec::new();
            let mut sum = 0.0;
            let output = KvCachedGenerator::generate_stream(
                &model,
                &loads,
                &cfg,
                &rope,
                &prompt,
                options,
                false,
                &dev,
                |id, lam| {
                    ids.push(id);
                    sum += lam;
                    ids.len() < limit
                },
            );
            assert_eq!(output.generated_ids, ids);
            assert_eq!(output.mean_copy_weight, sum / ids.len().max(1) as f32);
            output
        };
        let full = stream(&options, 4);
        assert_eq!(full.ids, expected.ids);
        assert_eq!(full.mean_copy_weight, expected.mean_copy_weight);
        assert_eq!(
            stream(&options, 2).generated_ids,
            expected.generated_ids[..2]
        );
        options.stop_ids.push(expected.generated_ids[0]);
        assert_eq!(
            stream(&options, 4).generated_ids,
            expected.generated_ids[..1]
        );
        options.max_new_tokens = 0;
        assert_eq!(stream(&options, 4).ids, prompt);
    }

    #[test]
    fn generate_with_cache_reuses_the_scored_prefix_across_turns() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        let model = fixture(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let mut cache = KoraKvCache::new(&cfg, &dev);
        let options = GenerateConfig {
            max_new_tokens: 3,
            temperature: 0.0,
            ..Default::default()
        };
        let mut prompt = vec![0, 3, 17, 5, 4];
        for turn in 0..3 {
            let mut seen = Vec::new();
            let got = KvCachedGenerator::generate_with_cache(
                &mut cache,
                &model,
                &loads,
                &cfg,
                &rope,
                &prompt,
                &options,
                false,
                &dev,
                |id, _| {
                    seen.push(id);
                    true
                },
            );
            assert_eq!(cache.prefills, 1);
            assert_eq!(cache.window(), &got.ids[..got.ids.len() - 1]);
            assert_eq!(seen, got.generated_ids);
            let fresh = KvCachedGenerator::generate(
                &model, &loads, &cfg, &rope, &prompt, &options, false, &dev,
            );
            assert_eq!(got.ids, fresh.ids);
            assert!((got.mean_copy_weight - fresh.mean_copy_weight).abs() < 1e-5);
            prompt = got.ids;
            prompt.extend([5, 3, 18 + turn, 5, 4]);
        }
    }

    #[test]
    fn kv_cache_generate_matches_kora_generator_bit_for_bit() {
        let dev = Device::flex();
        let mut cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        cfg.context = 9;
        let model = fixture(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let compare = |prompt: &[u32], options: &GenerateConfig| {
            let expected =
                KoraGenerator::generate(&model, &loads, &cfg, &rope, prompt, options, false, &dev);
            let got = KvCachedGenerator::generate(
                &model, &loads, &cfg, &rope, prompt, options, false, &dev,
            );
            assert_eq!(got.ids, expected.ids);
            assert_eq!(got.generated_ids, expected.generated_ids);
            assert!((got.mean_copy_weight - expected.mean_copy_weight).abs() < 1e-5);
            assert!(got.tokens_per_sec.is_finite());
            got.generated_ids
        };
        let greedy = GenerateConfig {
            max_new_tokens: 8,
            temperature: 0.0,
            ..Default::default()
        };
        let prompt = [0, 15, 17, 15, 17];
        let ids = compare(&prompt, &greedy);
        let stop = GenerateConfig {
            stop_ids: vec![ids[0]],
            ..greedy.clone()
        };
        assert_eq!(compare(&prompt, &stop), [ids[0]]);
        let sampled = GenerateConfig {
            seed: 9059,
            temperature: 0.91,
            top_k: 23,
            top_p: 0.87,
            ..greedy
        };
        compare(&prompt, &sampled);
        compare(&[], &sampled);
        let empty = GenerateConfig {
            max_new_tokens: 0,
            ..sampled
        };
        assert!(compare(&[], &empty).is_empty());
    }

    fn full_forward_last_hidden(
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        ids: &[u32],
        dev: &Device,
    ) -> Tensor<2> {
        let win = generate::prompt_window(cfg, ids);
        let t = win.len();
        let layout = DocumentLayout::build(win, win, 1, t, cfg.bos_id, cfg.vocab as u32, rope, dev);
        let (h, ..) = model.forward_features(
            generate::token_tensor(win, 1, dev),
            &layout,
            loads,
            None,
            0.0,
            false,
            AmpPrecision::F32,
        );
        h.narrow(1, t - 1, 1).reshape([1, model.d_model])
    }

    fn verify_cached_hidden_and_probs(
        cfg: &KoraConfig,
        model: &KoraModel,
        loads: &KoraLoadStates,
        rope: &RopeTable,
        prompt: &[u32],
        steps: &[u32],
        dev: &Device,
    ) -> (f32, f32, f32) {
        let mut cache = KoraKvCache::new(cfg, dev);
        let mut h_cache = KoraKvCache::new(cfg, dev);
        if let Some(bank) = &model.bank {
            h_cache.sem_keys = Some(bank.normalize_keys());
        }
        h_cache.v3_rho_tab = model.memory.as_ref().and_then(|m| m.v3_table_rms());

        let mut ids = prompt.to_vec();
        let mut got = cache.prefill(model, loads, cfg, rope, &ids, false, dev);
        if ids.is_empty() {
            ids.push(cfg.bos_id);
        }

        // Mirror prefill on the hidden-state cache so we check KoraModel::forward_features directly.
        let win0 = generate::prompt_window(cfg, &ids);
        let _ = h_cache.append_window(cfg, win0);
        let doc0 = &h_cache.window[h_cache.doc_start..];
        let mut layout0 = DocumentLayout::build(
            doc0,
            doc0,
            1,
            doc0.len(),
            cfg.bos_id,
            cfg.vocab as u32,
            rope,
            dev,
        );
        layout0.docs_cpu.fill(h_cache.doc_id);
        let h0 = h_cache.advance_no_logits(model, loads, &layout0, AmpPrecision::F32, dev);
        let mut h_got = h0.narrow(0, layout0.seq_len - 1, 1);

        let mut max_h_diff = 0.0f32;
        let mut max_p_diff = 0.0f32;
        let mut max_l_diff = 0.0f32;

        let loop_start = cfg.layers / 4;
        for step in 0..=steps.len() {
            if step > 0 {
                let id = steps[step - 1];
                ids.push(id);
                got = cache.decode_step(model, loads, cfg, rope, id, false, dev);
                let cached = h_cache.append_window(cfg, &[id]);
                let doc_len = h_cache.len() - h_cache.doc_start;
                let step_layout = if cached == 0 && doc_len > 1 {
                    let doc = &h_cache.window[h_cache.doc_start..];
                    let mut lay = DocumentLayout::build(
                        doc,
                        doc,
                        1,
                        doc.len(),
                        cfg.bos_id,
                        cfg.vocab as u32,
                        rope,
                        dev,
                    );
                    lay.docs_cpu.fill(h_cache.doc_id);
                    lay
                } else {
                    h_cache.token_layout(cfg, rope, doc_len - 1, dev)
                };
                let h_step =
                    h_cache.advance_no_logits(model, loads, &step_layout, AmpPrecision::F32, dev);
                h_got = h_step.narrow(0, step_layout.seq_len - 1, 1);
            }

            let doc_len = cache.len() - cache.doc_start;
            for (layer_idx, layer) in cache.layers.iter().enumerate() {
                if cfg.is_deltanet_layer(layer_idx) {
                    assert_eq!(layer.k_rot.allocations, 0);
                    assert_eq!(layer.v_mixed.allocations, 0);
                    assert!(layer.k_rot.buf.is_none() && layer.v_mixed.buf.is_none());
                    assert_eq!(layer.k_rot.len(), 0);
                    assert_eq!(layer.v_mixed.len(), 0);
                    assert_eq!(
                        layer.delta_state.as_ref().expect("delta_state").dims(),
                        [1, cfg.kv, cfg.head(), cfg.head()]
                    );
                } else {
                    assert!(layer.delta_state.is_none());
                    assert_eq!(layer.k_rot.len(), doc_len);
                    assert_eq!(layer.v_mixed.len(), doc_len);
                }
            }
            for pass_layers in &cache.loop_layers {
                for (offset, layer) in pass_layers.iter().enumerate() {
                    let layer_idx = loop_start + offset;
                    if cfg.is_deltanet_layer(layer_idx) {
                        assert_eq!(layer.k_rot.allocations, 0);
                        assert_eq!(layer.v_mixed.allocations, 0);
                        assert!(layer.k_rot.buf.is_none() && layer.v_mixed.buf.is_none());
                        assert_eq!(
                            layer.delta_state.as_ref().expect("loop delta_state").dims(),
                            [1, cfg.kv, cfg.head(), cfg.head()]
                        );
                    } else {
                        assert!(layer.delta_state.is_none());
                        assert_eq!(layer.k_rot.len(), doc_len);
                        assert_eq!(layer.v_mixed.len(), doc_len);
                    }
                }
            }

            let h_ref = full_forward_last_hidden(model, loads, cfg, rope, &ids, dev);
            let h_diff = (h_got.clone() - h_ref).abs().max().into_scalar::<f32>();
            assert!(h_diff < 1e-5, "ids={ids:?} hidden diff={h_diff:e}");
            max_h_diff = max_h_diff.max(h_diff);

            let exp = KoraGenerator::next_token_probs(model, loads, cfg, rope, &ids, false, dev);
            let p_diff = got
                .0
                .iter()
                .zip(&exp.0)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let l_diff = (got.1 - exp.1).abs();
            assert_close(got.clone(), exp, &ids);
            max_p_diff = max_p_diff.max(p_diff);
            max_l_diff = max_l_diff.max(l_diff);
        }

        cache.reset();
        assert!(cache.is_empty());
        assert!(cache.layers.iter().all(|l| l.delta_state.is_none()));
        assert!(
            cache
                .loop_layers
                .iter()
                .all(|p| p.iter().all(|l| l.delta_state.is_none()))
        );
        (max_h_diff, max_p_diff, max_l_diff)
    }

    #[test]
    fn kv_cache_hybrid_deltanet_matches_full_forward_and_resets_on_bos() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full)
            .with_vstack(true)
            .with_hybrid_deltanet(true);
        let model = fixture(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let prompt = [0, 68, 11, 0, 15, 17, 19, 23, 15, 17, 19, 23, 15];
        let steps = [17, 19, 23, 0, 15, 17, 0, 0, 15, 17, 15, 17];
        let (h_diff, p_diff, l_diff) =
            verify_cached_hidden_and_probs(&cfg, &model, &loads, &rope, &prompt, &steps, &dev);

        // Also check forward_loss mix_nll parity against cached next-token probability.
        let mut full_ids = prompt.to_vec();
        full_ids.extend_from_slice(&steps);
        let target_tok = 19u32;
        let mut targets_cpu = vec![u32::MAX; full_ids.len()];
        *targets_cpu.last_mut().unwrap() = target_tok;
        let layout = DocumentLayout::build(
            &full_ids,
            &targets_cpu,
            1,
            full_ids.len(),
            cfg.bos_id,
            cfg.vocab as u32,
            &rope,
            &dev,
        );
        let ids_t = generate::token_tensor(&full_ids, 1, &dev);
        let tgt_t = generate::token_tensor(&targets_cpu, 1, &dev);
        let (_, info) = model.forward_loss(
            ids_t,
            tgt_t,
            &targets_cpu,
            &layout,
            &loads,
            None,
            0.0,
            64,
            false,
            AmpPrecision::F32,
        );
        let loss_nll = info.mix_nll.into_scalar::<f32>();
        let mut cache = KoraKvCache::new(&cfg, &dev);
        let mut probs = cache
            .prefill(&model, &loads, &cfg, &rope, &prompt, false, &dev)
            .0;
        for &tok in &steps {
            probs = cache
                .decode_step(&model, &loads, &cfg, &rope, tok, false, &dev)
                .0;
        }
        let cached_nll = -probs[target_tok as usize].ln();
        let nll_diff = (cached_nll - loss_nll).abs();
        assert!(
            nll_diff < 1e-5,
            "hybrid deltanet forward_loss mix_nll diff={nll_diff:e}"
        );

        // Verify mid-prefill BOS isolation inside attention_deltanet (t > 1) vs KoraAttention::forward.
        let mid_bos_ids = [15u32, 17, 0, 19, 23, 0, 11, 13];
        let mid_layout = DocumentLayout::build(
            &mid_bos_ids,
            &mid_bos_ids,
            1,
            mid_bos_ids.len(),
            cfg.bos_id,
            cfg.vocab as u32,
            &rope,
            &dev,
        );
        let z_vals: Vec<f32> = (0..mid_bos_ids.len() * cfg.d)
            .map(|i| ((i as f32) * 0.21).sin() * 0.5)
            .collect();
        let z =
            Tensor::<3>::from_data(TensorData::new(z_vals, [1, mid_bos_ids.len(), cfg.d]), &dev);
        let mut layer_state = LayerKvState::new(cfg.context);
        let (got_att, got_v) = layer_state.attention(
            &model.layers[0].attn,
            z.clone(),
            &mid_layout,
            &[],
            None,
            Projections {
                amp: AmpPrecision::F32,
                weights: None,
            },
            None,
            None,
        );
        let (ref_att, ref_v) =
            model.layers[0]
                .attn
                .forward(z, &mid_layout, &[], None, AmpPrecision::F32);
        let mid_att_diff = (got_att - ref_att).abs().max().into_scalar::<f32>();
        let mid_v_diff = (got_v - ref_v).abs().max().into_scalar::<f32>();
        assert!(mid_att_diff < 1e-5 && mid_v_diff < 1e-5);
        assert_eq!(layer_state.k_rot.allocations, 0);
        assert_eq!(layer_state.v_mixed.allocations, 0);
        layer_state.clear();
        assert!(layer_state.delta_state.is_none());

        // Verify exact BOS isolation between two streams with completely different pre-BOS histories.
        let mut a = KoraKvCache::new(&cfg, &dev);
        let mut b = KoraKvCache::new(&cfg, &dev);
        a.prefill(&model, &loads, &cfg, &rope, &[1, 8, 3, 1, 8], false, &dev);
        b.prefill(&model, &loads, &cfg, &rope, &[0, 5, 0, 9], false, &dev);
        for tok in [0, 0, 8, 3, 8, 3, 8] {
            let x = a.decode_step(&model, &loads, &cfg, &rope, tok, false, &dev);
            let y = b.decode_step(&model, &loads, &cfg, &rope, tok, false, &dev);
            assert_eq!(x, y);
        }

        // Also test multi-group KV (H=4, KV=2) exercising log-spaced delta_alpha_bias across groups.
        let mut cfg_g2 = cfg;
        cfg_g2.heads = 4;
        cfg_g2.kv = 2;
        let model_g2 = fixture(&cfg_g2, &dev);
        let loads_g2 = KoraLoadStates::new(&cfg_g2, &dev);
        let rope_g2 = RopeTable::new(&cfg_g2);
        let (h_g2, p_g2, l_g2) = verify_cached_hidden_and_probs(
            &cfg_g2, &model_g2, &loads_g2, &rope_g2, &prompt, &steps, &dev,
        );
        eprintln!(
            "[TEST hybrid_deltanet] h_diff={h_diff:.2e} p_diff={p_diff:.2e} lam_diff={l_diff:.2e} nll_diff={nll_diff:.2e} mid_bos={mid_att_diff:.2e} g2_h={h_g2:.2e} g2_p={p_g2:.2e} g2_lam={l_g2:.2e}"
        );
    }

    #[test]
    fn kv_cache_loop_core_2x_and_3x_match_full_forward() {
        let dev = Device::flex();
        let prompt = [0, 68, 11, 0, 15, 17, 19, 23, 15, 17, 19, 23, 15];
        let steps = [17, 19, 23, 0, 15, 17, 15, 17, 0, 9, 11];
        for passes in [2usize, 3usize] {
            let cfg = KoraConfig::mini(ArchMode::Full)
                .with_vstack(true)
                .with_loop_passes(passes);
            let model = fixture(&cfg, &dev);
            let loads = KoraLoadStates::new(&cfg, &dev);
            let rope = RopeTable::new(&cfg);
            let (h_diff, p_diff, l_diff) =
                verify_cached_hidden_and_probs(&cfg, &model, &loads, &rope, &prompt, &steps, &dev);

            // Confirm BOS clears all extra pass caches identically across diverging streams.
            let mut a = KoraKvCache::new(&cfg, &dev);
            let mut b = KoraKvCache::new(&cfg, &dev);
            assert_eq!(a.loop_layers.len(), passes - 1);
            a.prefill(&model, &loads, &cfg, &rope, &[4, 9, 12, 4, 9], false, &dev);
            b.prefill(&model, &loads, &cfg, &rope, &[0, 31, 7], false, &dev);
            for tok in [0, 15, 17, 15, 17] {
                assert_eq!(
                    a.decode_step(&model, &loads, &cfg, &rope, tok, false, &dev),
                    b.decode_step(&model, &loads, &cfg, &rope, tok, false, &dev)
                );
            }
            eprintln!(
                "[TEST loop_core_{passes}x] h_diff={h_diff:.2e} p_diff={p_diff:.2e} lam_diff={l_diff:.2e}"
            );
        }
    }

    #[test]
    fn kv_cache_v4_hybrid_loop_combined_matches_full_forward() {
        let dev = Device::flex();
        let mut cfg = KoraConfig::mini(ArchMode::Full)
            .with_vstack(true)
            .with_hybrid_deltanet(true)
            .with_loop_passes(2);
        cfg.context = 16;
        let model = fixture(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);

        // 1. Prefill + multi-step decode (including BOS + sliding-window eviction).
        let prompt = [0, 15, 17, 0, 21, 23, 21, 23];
        let steps = [
            25, 21, 23, 0, 21, 23, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39,
        ];
        let (h_diff, p_diff, l_diff) =
            verify_cached_hidden_and_probs(&cfg, &model, &loads, &rope, &prompt, &steps, &dev);

        // 2. Multi-turn prefill_or_continue prefix reuse, suffix extension, and BOS resets.
        let mut cache = KoraKvCache::new(&cfg, &dev);
        let turns: &[(&[u32], usize)] = &[
            (&[0, 15, 17, 15, 17], 0),
            (&[0, 15, 17, 15, 17], 5),
            (&[0, 15, 17, 15, 17, 19, 15, 17], 5),
            (&[0, 15, 17, 15, 17, 19, 15, 17, 0, 21, 23, 21], 8),
            (&[0, 15, 17, 15, 17, 19, 15, 17, 0, 21, 23, 21, 23], 12),
            (&[0, 15, 19, 21], 0),
        ];
        let mut max_turn_p_diff = 0.0f32;
        let mut max_turn_l_diff = 0.0f32;
        let loop_start = cfg.layers / 4;
        for &(ids, expected_reuse) in turns {
            let before_prefills = cache.prefills;
            let (probs, lam, reused) =
                cache.prefill_or_continue(&model, &loads, &cfg, &rope, ids, false, &dev);
            assert_eq!(reused, expected_reuse, "ids={ids:?}");
            assert_eq!(cache.prefills - before_prefills, usize::from(reused == 0));

            let exp =
                KoraGenerator::next_token_probs(&model, &loads, &cfg, &rope, ids, false, &dev);
            let pd = probs
                .iter()
                .zip(&exp.0)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let ld = (lam - exp.1).abs();
            max_turn_p_diff = max_turn_p_diff.max(pd);
            max_turn_l_diff = max_turn_l_diff.max(ld);
            assert_close((probs, lam), exp, ids);

            // Verify O(1) DeltaNet memory invariant across both Pass 1 and Pass 2.
            for (idx, layer) in cache.layers.iter().enumerate() {
                if cfg.is_deltanet_layer(idx) {
                    assert_eq!(layer.k_rot.allocations, 0);
                    assert_eq!(layer.v_mixed.allocations, 0);
                    assert!(layer.delta_state.is_some());
                } else {
                    assert!(layer.delta_state.is_none());
                }
            }
            for pass_layers in &cache.loop_layers {
                for (offset, layer) in pass_layers.iter().enumerate() {
                    let idx = loop_start + offset;
                    if cfg.is_deltanet_layer(idx) {
                        assert_eq!(layer.k_rot.allocations, 0);
                        assert_eq!(layer.v_mixed.allocations, 0);
                        assert!(layer.delta_state.is_some());
                    } else {
                        assert!(layer.delta_state.is_none());
                    }
                }
            }
        }

        // 3. BOS isolation + reset cleanup.
        let mut a = KoraKvCache::new(&cfg, &dev);
        let mut b = KoraKvCache::new(&cfg, &dev);
        a.prefill(&model, &loads, &cfg, &rope, &[7, 11, 13, 7], false, &dev);
        b.prefill(&model, &loads, &cfg, &rope, &[0, 29, 31], false, &dev);
        for tok in [0, 15, 17, 15, 17] {
            assert_eq!(
                a.decode_step(&model, &loads, &cfg, &rope, tok, false, &dev),
                b.decode_step(&model, &loads, &cfg, &rope, tok, false, &dev)
            );
        }
        cache.reset();
        assert!(cache.is_empty());
        assert!(cache.layers.iter().all(|l| l.delta_state.is_none()));
        assert!(
            cache
                .loop_layers
                .iter()
                .all(|p| p.iter().all(|l| l.delta_state.is_none()))
        );
        eprintln!(
            "[TEST v4_hybrid_loop] h_diff={h_diff:.2e} p_diff={p_diff:.2e} lam_diff={l_diff:.2e} turn_p_diff={max_turn_p_diff:.2e} turn_lam_diff={max_turn_l_diff:.2e}"
        );
    }

    #[test]
    fn kv_cache_v45_kda_shared_kv_zero_centered_loop2_matches_full_forward() {
        let dev = Device::flex();
        dev.seed(4829);
        // 9-layer Mini-width model: globals at {3, 7, 8} so L8 is a strict upper shared-KV
        // reader of L7, while Loop2 (layers 2..7) repeats L3 reading L3's first-visit bank.
        let mut cfg = KoraConfig::mini(ArchMode::Full)
            .with_vstack(true)
            .with_deltanet_kda(true)
            .with_shared_global_kv(true)
            .with_zero_centered_rms(true)
            .with_loop_passes(2);
        cfg.layers = 9;
        cfg.routed_sites_list = vec![2, 3, 4, 5, 6, 7, 8];
        cfg.static_layers = vec![1, 7];
        cfg.readers = vec![2, 5, 8];
        cfg.depth_stride = 2;
        cfg.validate();

        let model = KoraModel::new(&cfg, &dev);
        assert_eq!(model.census(), cfg.expected_full_counts());
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let prompt = [0, 15, 17, 19, 15, 17, 19, 0, 21, 23, 25, 21, 23];

        let opts = GenerateConfig {
            max_new_tokens: 6,
            temperature: 0.0,
            ..Default::default()
        };
        let cached =
            KvCachedGenerator::generate(&model, &loads, &cfg, &rope, &prompt, &opts, false, &dev);
        let full =
            KoraGenerator::generate(&model, &loads, &cfg, &rope, &prompt, &opts, false, &dev);
        assert_eq!(cached.ids, full.ids);
        assert!((cached.mean_copy_weight - full.mean_copy_weight).abs() < 1e-5);

        let mut cache = KoraKvCache::new(&cfg, &dev);
        let (p_prefill, lam_prefill) =
            cache.prefill(&model, &loads, &cfg, &rope, &prompt, false, &dev);
        let (p_ref, lam_ref) =
            KoraGenerator::next_token_probs(&model, &loads, &cfg, &rope, &prompt, false, &dev);
        assert_close((p_prefill, lam_prefill), (p_ref, lam_ref), &prompt);

        let mut seq = prompt.to_vec();
        for tok in [25u32, 0, 15, 17, 19] {
            let step = cache.decode_step(&model, &loads, &cfg, &rope, tok, false, &dev);
            seq.push(tok);
            let exp =
                KoraGenerator::next_token_probs(&model, &loads, &cfg, &rope, &seq, false, &dev);
            assert_close(step, exp, &seq);
        }

        // Verify ZERO KV allocations on DeltaNet layers, upper shared-KV reader L8, AND all Loop2 layers!
        assert_eq!(cache.layers[8].k_rot.allocations, 0);
        assert_eq!(cache.layers[8].v_mixed.allocations, 0);
        assert!(cache.layers[3].k_rot.allocations >= 1);
        assert!(cache.layers[7].k_rot.allocations >= 1);
        for pass_layers in &cache.loop_layers {
            for layer in pass_layers {
                assert_eq!(layer.k_rot.allocations, 0);
                assert_eq!(layer.v_mixed.allocations, 0);
            }
        }
    }
}
