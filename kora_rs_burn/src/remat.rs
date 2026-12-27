//! Layer-wise activation checkpointing for Kora training.
//!
//! The first sweep uses untracked weights. Only inner tensors survive it:
//! stream boundaries, shared reads and small auxiliary outputs. Each backward
//! consumes a fresh graph, including edges to earlier depth and value anchors.

use burn::module::Module;
use burn::optim::GradientsParams;
use burn::tensor::{Device, Distribution, Gradients, Int, Tensor};

use crate::config::{AmpPrecision, ArchMode, EPS_F32};
use crate::copy::{ChunkedCeGrads, CopyCeMetrics, CopyDocOutput, chunked_copy_ce};
use crate::dynamics::{AdaSemReg, E2_SLICES, KoraLoadStates};
use crate::layers::{DocumentLayout, gather_embed_2d, rms_norm_3d, rms_norm_unit_3d};
use crate::memory::{NormalizedSemBank, SharedSemBank, SkipHashEngram};
use crate::model::{ForwardInfo, KoraModel};
use crate::moe::MoeLoadState;
use crate::optim_kora::accumulate_grads;

pub struct RematBackwardOutput {
    /// Detached, unscaled FP32 loss, including E2.
    pub loss: Tensor<1>,
    /// Unscaled metrics and device-resident usage statistics.
    pub info: ForwardInfo,
    /// Gradients of the total loss multiplied by the requested loss scale.
    pub grads: GradientsParams,
}

// Burn's detach preserves the autodiff wrapper and can retain a leaf's
// require_grad flag. Checkpoints are inner tensors. Rewrap them with the
// model's strategy (including Balanced) before registering a fresh root.
fn leaf<const D: usize>(x: &Tensor<D>, device: &Device) -> Tensor<D> {
    debug_assert!(!x.is_autodiff());
    x.clone()
        .autodiff()
        .with_gradient_checkpointing_strategy(
            device
                .gradient_checkpointing_strategy()
                .expect("training requires autodiff"),
        )
        .require_grad()
}

fn dot<const D: usize>(x: Tensor<D>, grad: Tensor<D>) -> Tensor<1> {
    (x * grad.without_autodiff()).sum()
}

fn add_grad<const D: usize>(acc: &mut Option<Tensor<D>>, input: &Tensor<D>, grads: &mut Gradients) {
    if let Some(g) = input.grad_remove(grads) {
        *acc = Some(match acc.take() {
            Some(prev) => prev + g,
            None => g,
        });
    }
}

#[derive(Clone)]
struct Streams(Tensor<3>, Option<Tensor<3>>);

impl Streams {
    fn embed(model: &KoraModel, ids: Tensor<2, Int>) -> Self {
        let h = gather_embed_2d(model.emb.val(), ids);
        if model.arch_mode() == ArchMode::Dense {
            return Self(h, None);
        }
        let [b, t, d] = h.dims();
        let delta = Tensor::cat(
            vec![
                h.clone().slice([0..b, 0..t, d / 2..d]),
                h.clone().slice([0..b, 0..t, 0..d / 2]),
            ],
            2,
        ) * 0.05;
        Self(h.clone() + delta.clone(), Some(h - delta))
    }

    fn map(&self, mut f: impl FnMut(&Tensor<3>) -> Tensor<3>) -> Self {
        Self(f(&self.0), self.1.as_ref().map(f))
    }

    fn inner(self) -> Self {
        debug_assert!(!self.0.is_tracked() && !self.1.as_ref().is_some_and(Tensor::is_tracked));
        Self(
            self.0.without_autodiff(),
            self.1.map(Tensor::without_autodiff),
        )
    }

    fn gradients(&self, grads: &mut Gradients) -> Self {
        self.map(|x| {
            x.grad_remove(grads)
                .unwrap_or_else(|| Tensor::zeros(x.dims(), &x.device().without_autodiff()))
        })
    }

    fn proxy(self, upstream: Self) -> Tensor<1> {
        let proxy = dot(self.0, upstream.0);
        match (self.1, upstream.1) {
            (None, None) => proxy,
            (Some(b), Some(db)) => proxy + dot(b, db),
            _ => unreachable!("stream architecture changed during replay"),
        }
    }

    fn finish(self, model: &KoraModel, anchors: &[Tensor<3>]) -> Tensor<3> {
        let Self(s0, second) = self;
        let Some(s1) = second else {
            return rms_norm_3d(&model.final_norm, s0);
        };
        let beta = model
            .backout_beta
            .as_ref()
            .expect("backout beta")
            .val()
            .reshape([1, 1, 1]);
        let mut h = s0 * beta.clone() + s1 * (beta.neg() + 1.0);
        if let (Some(lam), [_, a1, a2, a3, ..]) = (&model.backout_lam, anchors) {
            let weight = |i| lam.val().slice(i..i + 1).reshape([1, 1, 1]);
            let rho = (h.clone().powf_scalar(2.0).mean_dim(2) + EPS_F32).sqrt();
            let back = a1.clone() * weight(0) + a2.clone() * weight(1) + a3.clone() * weight(2);
            h = h - rho * back;
        }
        rms_norm_3d(&model.final_norm, h)
    }
}

// Strip the autodiff context from the non-Module inputs too. All tensor
// handles, including the quadratic attention bias, share the original buffers.
fn plain_layout(layout: &DocumentLayout) -> DocumentLayout {
    DocumentLayout {
        batch: layout.batch,
        seq_len: layout.seq_len,
        ids_cpu: layout.ids_cpu.clone(),
        docs_cpu: layout.docs_cpu.clone(),
        rel_cpu: layout.rel_cpu.clone(),
        prev_cpu: layout.prev_cpu.clone(),
        prev2_cpu: layout.prev2_cpu.clone(),
        rope_cos: layout.rope_cos.clone().without_autodiff(),
        rope_sin: layout.rope_sin.clone().without_autodiff(),
        rope_cos_full: layout.rope_cos_full.clone().without_autodiff(),
        rope_sin_full: layout.rope_sin_full.clone().without_autodiff(),
        attn_bias: layout.attn_bias.clone().without_autodiff(),
        canon_masks: layout.canon_masks.clone().map(Tensor::without_autodiff),
        rel_i32: layout.rel_i32.clone(),
        doc_i32: layout.doc_i32.clone(),
        valid_f: layout.valid_f.clone().without_autodiff(),
        valid_e2_f: layout.valid_e2_f.clone().without_autodiff(),
    }
}

fn plain_loads(loads: &KoraLoadStates) -> KoraLoadStates {
    let mut plain = loads.clone();
    for m in &mut plain.moe {
        m.bias = m.bias.clone().without_autodiff();
        m.ema = m.ema.clone().without_autodiff();
    }
    for s in &mut plain.sem {
        s.b1 = s.b1.clone().without_autodiff();
        s.b2 = s.b2.clone().without_autodiff();
        s.ema1 = s.ema1.clone().without_autodiff();
        s.ema2 = s.ema2.clone().without_autodiff();
        s.head_val_off = s.head_val_off.clone().without_autodiff();
        s.head_bin_off = s.head_bin_off.clone().without_autodiff();
    }
    plain.reader_gate_ema = plain.reader_gate_ema.map(Tensor::without_autodiff);
    plain
}

struct Reads {
    anchors: Vec<Tensor<3>>,
    values: Vec<Tensor<4>>,
    features: Option<Tensor<3>>,
    rho: Option<Tensor<1>>,
}

struct ReaderStats {
    counts: (Tensor<2>, Tensor<2>),
    gate: Tensor<1>,
    query: Option<Tensor<3>>,
}

struct LayerOutput {
    streams: Streams,
    anchor: Option<Tensor<3>>,
    value: Option<Tensor<4>>,
    counts: Option<Tensor<1>>,
    reader: Option<ReaderStats>,
}

struct Sweep<'a> {
    model: &'a KoraModel,
    layout: &'a DocumentLayout,
    loads: &'a KoraLoadStates,
    amp: AmpPrecision,
    collect_sig: bool,
    step_seed: u64,
}

impl Sweep<'_> {
    // Both sweeps use this exact block. Only the plain sweep caches normalized
    // keys and the anchor stack. During replay those operations must be local.
    fn layer(
        &self,
        i: usize,
        streams: Streams,
        reads: &Reads,
        moe_load: Option<&MoeLoadState>,
        keys: Option<&NormalizedSemBank>,
        stack: &mut Option<Tensor<4>>,
    ) -> LayerOutput {
        let model = self.model;
        let block = &model.layers[i];
        let layout = self.layout;
        let amp = self.amp;
        // Transformer blocks contain no RNG ops; avoid calling Device::seed per
        // layer because burn-fusion drains the command stream on every reseed.
        let Streams(mut s0, second) = streams;
        let Some(mut s1) = second else {
            return LayerOutput {
                streams: Streams(block.forward_dense(s0, layout, amp), None),
                anchor: None,
                value: None,
                counts: None,
                reader: None,
            };
        };

        let before = s0.clone() * 0.6 + s1.clone() * 0.4;
        let mut h = before.clone();
        let mut touched = false;
        let anchor = i
            .is_multiple_of(model.depth_stride)
            .then(|| rms_norm_unit_3d(before.clone()));
        let route = i.checked_sub(1).map(|j| &model.depth[j]);
        if let Some(route) = route {
            // Base routing includes the current differentiable anchor. V4
            // appends it only after the current read.
            if !model.vstack && anchor.is_some() {
                *stack = None;
            }
            let stacked = stack.get_or_insert_with(|| {
                let mut inputs = reads.anchors.clone();
                if !model.vstack
                    && let Some(a) = &anchor
                {
                    inputs.push(a.clone());
                }
                Tensor::stack(inputs, 2)
            });
            h = route.route_hidden_stacked(h, stacked);
            if model.vstack {
                let diff = h.clone() - before.clone();
                s0 = s0 + diff.clone();
                s1 = s1 + diff;
            } else {
                touched = true;
            }
        }
        if model.vstack && anchor.is_some() {
            *stack = None;
        }

        if let (Some(mem), Some(feat)) = (&model.memory, &reads.features)
            && let Some(site) = model.static_layers.iter().position(|&l| l == i)
        {
            if let Some(rho) = &reads.rho {
                h = s0.clone() * 0.6 + s1.clone() * 0.4;
                (s0, s1) = mem.inject_streams_v3_cached(s0, s1, &h, feat, site, rho.clone());
            } else {
                h = mem.inject(h, feat, site, amp);
                touched = true;
            }
        }
        let mut reader = None;
        if let Some(bank) = &model.bank
            && let Some(site) = model.readers.iter().position(|&l| l == i)
        {
            let sr = &model.semantic[site];
            if sr.v2.is_some() {
                h = s0.clone() * 0.6 + s1.clone() * 0.4;
            }
            let load = &self.loads.sem[site];
            let out = match keys {
                Some(keys) => sr.forward_with_normalized_keys(
                    h,
                    bank,
                    keys,
                    load,
                    layout,
                    self.collect_sig,
                    amp,
                ),
                None => sr.forward(h, bank, load, layout, self.collect_sig, amp),
            };
            h = out.h;
            reader = Some(ReaderStats {
                counts: (out.counts_i, out.counts_j),
                gate: out.gate_valid_sum,
                query: out.sig_query,
            });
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
        let (s0, s1, v, counts) =
            block.forward_kora(s0, s1, layout, &reads.values, route, moe_load, amp);
        let save_v = i == 0 || (model.vstack && anchor.is_some() && reads.values.len() < 3);
        LayerOutput {
            streams: Streams(s0, Some(s1)),
            anchor,
            value: save_v.then_some(v),
            counts,
            reader,
        }
    }
}

struct Tape {
    inputs: Vec<(Streams, Option<usize>)>,
    reads: Reads,
}

struct Forward {
    tape: Tape,
    last: Streams,
    queries: Vec<Tensor<3>>,
    moe_counts: Vec<Tensor<1>>,
    sem_counts: Vec<(Tensor<2>, Tensor<2>)>,
    gates: Vec<Tensor<1>>,
}

impl Sweep<'_> {
    fn checkpoints(&self, x: Tensor<2, Int>) -> Forward {
        // valid() materializes lazy weights and unwraps Dispatch primitives
        // without moving their storage. On Flex alone the inner softmax is a
        // different fused kernel. Keep its training dispatch with every
        // parameter untracked, then strip even the untracked wrappers at the
        // boundary. Accelerators bypass the autodiff backend altogether.
        let mut model = self.model.valid();
        if x.device() == Device::flex() {
            model = self.model.clone().no_grad();
        }
        let layout = plain_layout(self.layout);
        let loads = plain_loads(self.loads);
        let plain = Sweep {
            model: &model,
            layout: &layout,
            loads: &loads,
            ..*self
        };
        let x = x.without_autodiff();
        let device = x.device();
        device.seed(self.step_seed);
        let mut streams = Streams::embed(&model, x).inner();
        let mut reads = Reads {
            anchors: Vec::new(),
            values: Vec::new(),
            features: model
                .memory
                .as_ref()
                .map(|m| m.lookup(&layout, true, &device).without_autodiff()),
            rho: model
                .memory
                .as_ref()
                .and_then(SkipHashEngram::v3_table_rms)
                .map(Tensor::without_autodiff),
        };
        let keys = model.bank.as_ref().map(SharedSemBank::normalize_keys);
        let mut inputs = Vec::with_capacity(model.layers.len());
        let mut queries = Vec::new();
        let mut moe_counts = Vec::new();
        let mut sem_counts = Vec::new();
        let mut gates = Vec::new();
        let mut stack = None;
        for (i, block) in model.layers.iter().enumerate() {
            let site = block.experts.as_ref().map(|_| moe_counts.len());
            let out = plain.layer(
                i,
                streams.clone(),
                &reads,
                site.map(|j| &loads.moe[j]),
                keys.as_ref(),
                &mut stack,
            );
            inputs.push((streams, site));
            streams = out.streams.inner();
            if let Some(a) = out.anchor {
                reads.anchors.push(a.without_autodiff());
            }
            if let Some(v) = out.value {
                reads.values.push(v.without_autodiff());
            }
            if let Some(counts) = out.counts {
                moe_counts.push(counts.without_autodiff());
            }
            if let Some(reader) = out.reader {
                sem_counts.push((
                    reader.counts.0.without_autodiff(),
                    reader.counts.1.without_autodiff(),
                ));
                gates.push(reader.gate.without_autodiff());
                if let Some(q) = reader.query {
                    queries.push(q.without_autodiff());
                }
            }
        }
        Forward {
            tape: Tape { inputs, reads },
            last: streams,
            queries,
            moe_counts,
            sem_counts,
            gates,
        }
    }

    // forward_inner draws one joint random basis for all readers. Differentiate
    // that small graph once, then contract each query's scaled gradient with
    // its replayed value. The detached query input in SemanticReader ensures
    // this term updates only query weights, exactly as in the full graph.
    fn regularizer(
        &self,
        queries: Vec<Tensor<3>>,
        sigreg: Option<&AdaSemReg>,
        e2_lam: f32,
        loss_scale: f32,
        device: &Device,
    ) -> (Tensor<1>, Vec<Tensor<3>>) {
        if queries.is_empty() {
            return (
                Tensor::zeros([1], &device.clone().without_autodiff()),
                Vec::new(),
            );
        }
        let leaves: Vec<_> = queries.iter().map(|q| leaf(q, device)).collect();
        let mut q = Tensor::cat(leaves.clone(), 0);
        let layout = self.layout;
        let rows = layout.batch * layout.seq_len;
        let mut mask = layout.valid_e2_f.clone();
        let arena = self.model.output_vocab < self.model.vocab;
        if !arena {
            mask = mask * layout.valid_f.clone();
        }
        let mut mask = mask.reshape([rows]);
        const STRIDE: usize = 6;
        if arena && rows >= STRIDE * 64 {
            let step = burn::tensor::Slice::new(0, Some(rows as isize), STRIDE as isize);
            q = q.slice([
                burn::tensor::Slice::full(),
                step,
                burn::tensor::Slice::full(),
            ]);
            mask = mask.slice([step]);
        }
        let reg = sigreg.expect("E2 enabled").forward(
            q * (self.model.sem_key as f32).sqrt(),
            mask,
            self.loads.e2_group_weights(),
            E2_SLICES,
            1024,
        ) * e2_lam;
        let loss = reg.clone().without_autodiff();
        let mut grads = (reg * loss_scale).backward();
        let upstream = leaves
            .iter()
            .map(|q| q.grad_remove(&mut grads).expect("E2 query gradient"))
            .collect();
        (loss, upstream)
    }
}

// On accelerators, fold every contribution into one running sum per anchor.
// On Flex, preserve Burn's FP32 sibling order for high loss scales. Its
// backward visits the right operand first at equal depth. DepthBackout starts
// with anchor 3, recursively visits its earlier blocks, then reads 2 and 1
// before traversing the remaining blocks. The stack unsqueezes and backout
// multiplies all have the same depth relative to their anchor.
struct AnchorGrad {
    sum: Option<Tensor<3>>,
    pending: Vec<Tensor<3>>,
}

impl AnchorGrad {
    fn record(&mut self, input: &Tensor<3>, grads: &mut Gradients, ordered: bool, pivot: bool) {
        // Bound storage even with a depth anchor at every layer.
        const MAX_PENDING: usize = 8;
        if !ordered || self.pending.len() >= MAX_PENDING {
            add_grad(&mut self.sum, input, grads);
            return;
        }
        if let Some(g) = input.grad_remove(grads) {
            self.pending.push(g);
        }
        if pivot && let Some(backout) = self.sum.take() {
            self.pending.push(backout);
        }
    }

    fn apply(self, anchor: Tensor<3>, mut proxy: Tensor<1>) -> Tensor<1> {
        for da in self.pending.into_iter().rev() {
            proxy = dot(anchor.clone(), da) + proxy;
        }
        if let Some(da) = self.sum {
            proxy = proxy + dot(anchor, da);
        }
        proxy
    }
}

/// Accumulated gradients of shared reads. A site can be unused, including a
/// final V4 anchor with no later reader. Such edges need no proxy term.
struct ReadGrads {
    anchors: Vec<AnchorGrad>,
    values: Vec<Option<Tensor<4>>>,
    features: Option<Tensor<3>>,
    queries: Vec<Tensor<3>>,
}

impl Sweep<'_> {
    fn replay(
        &self,
        tape: Tape,
        mut upstream: Streams,
        mut edges: ReadGrads,
        head: GradientsParams,
        x: Tensor<2, Int>,
        device: &Device,
    ) -> GradientsParams {
        let model = self.model;
        let ordered = *device == Device::flex();
        let mut acc = Some(head);
        let mut reads = tape.reads;
        for (i, (input, moe_site)) in tape.inputs.into_iter().enumerate().rev() {
            // Remove this layer's outputs first. Only earlier reads are leaves.
            // A base self-route differentiates through its freshly made anchor.
            let creates_anchor =
                model.arch_mode() != ArchMode::Dense && i.is_multiple_of(model.depth_stride);
            let creates_value =
                creates_anchor && (i == 0 || (model.vstack && i / model.depth_stride < 3));
            if creates_anchor {
                reads.anchors.pop();
            }
            if creates_value {
                reads.values.pop();
            }
            let local = Reads {
                anchors: reads.anchors.iter().map(|a| leaf(a, device)).collect(),
                values: reads.values.iter().map(|v| leaf(v, device)).collect(),
                features: reads
                    .features
                    .as_ref()
                    .filter(|_| model.static_layers.contains(&i))
                    .map(|f| leaf(f, device)),
                rho: reads.rho.clone(),
            };
            let leaves = input.map(|v| leaf(v, device));
            let out = self.layer(
                i,
                leaves.clone(),
                &local,
                moe_site.map(|j| &self.loads.moe[j]),
                None,
                &mut None,
            );
            let mut proxy = out.streams.proxy(upstream);
            if let Some(a) = out.anchor {
                proxy = edges
                    .anchors
                    .pop()
                    .expect("anchor gradient slot")
                    .apply(a, proxy);
            }
            if let Some(v) = out.value
                && let Some(dv) = edges.values.pop().expect("value gradient slot")
            {
                proxy = proxy + dot(v, dv);
            }
            if let Some(q) = out.reader.and_then(|r| r.query) {
                proxy = proxy + dot(q, edges.queries.pop().expect("reader gradient"));
            }

            let mut grads = proxy.backward();
            upstream = leaves.gradients(&mut grads);
            let pivot = creates_anchor && i / model.depth_stride == 3;
            for (dst, a) in edges.anchors.iter_mut().zip(&local.anchors) {
                dst.record(a, &mut grads, ordered, pivot);
            }
            for (dst, v) in edges.values.iter_mut().zip(&local.values) {
                add_grad(dst, v, &mut grads);
            }
            if let Some(f) = &local.features {
                add_grad(&mut edges.features, f, &mut grads);
            }
            accumulate_grads(
                model,
                &mut acc,
                GradientsParams::from_grads(grads, model),
                1.0,
            );
        }

        // Recreate the embedding split and exactly one shared table lookup.
        // Tied output-head and input gradients meet at the same parameter id.
        drop(reads);
        let mut proxy = Streams::embed(model, x).proxy(upstream);
        if let (Some(mem), Some(df)) = (&model.memory, edges.features) {
            device.seed(self.step_seed);
            proxy = proxy + dot(mem.lookup(self.layout, true, device), df);
        }
        let grads = GradientsParams::from_grads(proxy.backward(), model);
        accumulate_grads(model, &mut acc, grads, 1.0);
        acc.expect("head gradients")
    }
}

/// Exact layer-wise activation-checkpointed forward and backward for KoraModel.
/// Replays one transformer block at a time during backward. Only the boundary
/// states grow with depth. The returned loss and metrics are unscaled, while
/// gradients include `loss_scale` (e.g. AMP scale times microbatch weight).
#[allow(clippy::too_many_arguments)]
pub fn forward_backward_remat(
    model: &KoraModel,
    x: Tensor<2, Int>,
    targets: Tensor<2, Int>,
    targets_cpu: &[u32],
    layout: &DocumentLayout,
    loads: &KoraLoadStates,
    sigreg: Option<&AdaSemReg>,
    e2_lam: f32,
    ce_chunk: usize,
    loss_scale: f32,
    step_seed: u64,
    amp: impl Into<AmpPrecision>,
) -> RematBackwardOutput {
    let amp = amp.into();
    run(
        model,
        x,
        targets_cpu,
        layout,
        loads,
        sigreg,
        e2_lam,
        loss_scale,
        step_seed,
        amp,
        |h, emb, ptr| {
            let metrics = chunked_copy_ce(
                h,
                emb,
                targets,
                ptr,
                layout,
                ce_chunk,
                model.z_loss,
                model.base_anchor,
                amp,
            );
            let proxy = metrics.total_loss.clone() * loss_scale;
            (metrics, proxy)
        },
    )
}

/// Variant with a custom CE backward. Capture targets and chunk size in `ce`.
/// The closure receives the normalized states, sliced LM weight and optional
/// pointer output. Return unscaled metrics and partials already multiplied by
/// `loss_scale`, as in [`crate::copy::copy_ce_loss_and_grads_chunked`].
#[allow(clippy::too_many_arguments)]
pub fn forward_backward_remat_with_ce(
    model: &KoraModel,
    x: Tensor<2, Int>,
    targets_cpu: &[u32],
    layout: &DocumentLayout,
    loads: &KoraLoadStates,
    sigreg: Option<&AdaSemReg>,
    e2_lam: f32,
    loss_scale: f32,
    step_seed: u64,
    amp: impl Into<AmpPrecision>,
    ce: impl FnOnce(&Tensor<3>, &Tensor<2>, Option<&CopyDocOutput>) -> ChunkedCeGrads,
) -> RematBackwardOutput {
    run(
        model,
        x,
        targets_cpu,
        layout,
        loads,
        sigreg,
        e2_lam,
        loss_scale,
        step_seed,
        amp.into(),
        |h, emb, ptr| {
            let g = ce(&h, &emb, ptr.as_ref());
            let mut proxy = dot(h, g.dh) + dot(emb, g.demb_lm);
            if let Some(p) = ptr {
                proxy = proxy
                    + dot(p.pre_gate, g.d_pre_gate.expect("pre_gate gradient"))
                    + dot(
                        p.target_mass,
                        g.d_target_mass.expect("target_mass gradient"),
                    )
                    + dot(
                        p.guard_weight,
                        g.d_guard_weight.expect("guard_weight gradient"),
                    );
            }
            (g.metrics, proxy)
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn run(
    model: &KoraModel,
    x: Tensor<2, Int>,
    targets_cpu: &[u32],
    layout: &DocumentLayout,
    loads: &KoraLoadStates,
    sigreg: Option<&AdaSemReg>,
    e2_lam: f32,
    loss_scale: f32,
    step_seed: u64,
    amp: AmpPrecision,
    head: impl FnOnce(Tensor<3>, Tensor<2>, Option<CopyDocOutput>) -> (CopyCeMetrics, Tensor<1>),
) -> RematBackwardOutput {
    let sweep = Sweep {
        model,
        layout,
        loads,
        amp,
        step_seed,
        collect_sig: sigreg.is_some() && e2_lam > 0.0 && !model.semantic.is_empty(),
    };
    let Forward {
        tape,
        last,
        queries,
        moe_counts,
        sem_counts,
        gates,
    } = sweep.checkpoints(x.clone());
    let device = model.emb.val().device();

    // Block seeds are independent. Restore the ordinary training RNG sequence
    // for the shared operations: Engram mask, joint E2 basis, pointer mask.
    // The full model has no other random draws between lookup and the head.
    device.seed(step_seed);
    if model.memory.as_ref().is_some_and(|m| m.dropout > 0.0)
        && (!queries.is_empty()
            || model
                .pointer
                .as_ref()
                .is_some_and(|p| p.pointer_dropout > 0.0))
    {
        let _ = Tensor::<3>::random(
            [layout.batch, 1, 1],
            Distribution::Uniform(0.0, 1.0),
            &device,
        );
    }
    let (sigreg_loss, queries) = sweep.regularizer(queries, sigreg, e2_lam, loss_scale, &device);

    let (loss, info, upstream, edges, params) = {
        let streams = last.map(|x| leaf(x, &device));
        let anchors: Vec<_> = tape
            .reads
            .anchors
            .iter()
            .map(|a| leaf(a, &device))
            .collect();
        let h = streams.clone().finish(model, &anchors);
        let ptr = model
            .pointer
            .as_ref()
            .map(|p| p.forward(h.clone(), targets_cpu, layout, true, amp));
        let emb = if model.output_vocab < model.vocab {
            model
                .emb
                .val()
                .slice([0..model.output_vocab, 0..model.d_model])
        } else {
            model.emb.val()
        };
        let (metrics, proxy) = head(h, emb, ptr);
        let loss = metrics.total_loss.without_autodiff() + sigreg_loss.clone();
        let info = ForwardInfo {
            mix_nll: metrics.mix_nll.without_autodiff(),
            base_nll: metrics.base_nll.without_autodiff(),
            sigreg_loss,
            moe_counts,
            sem_counts,
            sem_gate_valid_sums: gates,
        };
        let mut grads = proxy.backward();
        let upstream = streams.gradients(&mut grads);
        let edges = ReadGrads {
            anchors: anchors
                .iter()
                .map(|a| AnchorGrad {
                    sum: a.grad_remove(&mut grads),
                    pending: Vec::new(),
                })
                .collect(),
            values: vec![None; tape.reads.values.len()],
            features: None,
            queries,
        };
        (
            loss,
            info,
            upstream,
            edges,
            GradientsParams::from_grads(grads, model),
        )
    };
    drop(last);
    let grads = sweep.replay(tape, upstream, edges, params, x, &device);
    RematBackwardOutput { loss, info, grads }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::KoraConfig;
    use crate::copy::copy_ce_loss_and_grads_chunked;
    use crate::dynamics::E2_KNOTS;
    use crate::layers::RopeTable;
    use burn::module::{ModuleVisitor, Param};
    use burn::tensor::TensorData;
    use std::sync::Mutex;

    // Other modules also seed Flex's process-wide RNG. In a parallel libtest
    // run, isolate each seeded comparison so even unrelated tests cannot
    // replace its dropout mask or E2 basis between the two forwards.
    fn seeded_test(test: impl FnOnce()) {
        let current = std::thread::current();
        let Some(name) = current.name().filter(|s| s.contains("::")) else {
            return test();
        };
        if std::env::args_os().any(|arg| arg == "--test-threads=1") {
            return test();
        }
        static WORKER: Mutex<()> = Mutex::new(());
        let _guard = WORKER.lock().unwrap_or_else(|e| e.into_inner());
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--test-threads=1", "--nocapture"])
            .output()
            .expect("start isolated Flex test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}"
        );
    }

    struct Compare<'a> {
        reference: &'a GradientsParams,
        actual: &'a GradientsParams,
        total: usize,
        present: usize,
        worst: f32,
    }

    impl ModuleVisitor for Compare<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.total += 1;
            let a = self
                .reference
                .get::<D>(param.id)
                .expect("missing reference gradient");
            let b = self
                .actual
                .get::<D>(param.id)
                .expect("missing replay gradient");
            assert_eq!(b.dims(), param.dims());
            assert!(!b.is_autodiff());
            let err = (a - b).abs().max().into_scalar::<f32>();
            assert!(
                err < 1e-5,
                "parameter {} {:?}: max_abs_diff={err:e}",
                self.total,
                param.dims()
            );
            self.present += 1;
            self.worst = self.worst.max(err);
        }
    }

    fn same<const D: usize>(a: &Tensor<D>, b: &Tensor<D>) {
        assert!(!b.is_autodiff());
        assert_eq!(a.dims(), b.dims());
        let delta = (a.clone().without_autodiff() - b.clone())
            .abs()
            .max()
            .into_scalar::<f32>();
        assert!(delta < 1e-6, "metric error {delta:e}");
    }

    fn check(name: &str, cfg: KoraConfig, loss_scale: f32, balanced: bool, analytic: bool) {
        let dev = Device::flex().autodiff();
        let dev = if balanced {
            dev.gradient_checkpointing()
        } else {
            dev
        };
        dev.seed(4829);
        let mut model = KoraModel::new(&cfg, &dev);
        if let Some(lam) = &mut model.backout_lam {
            // Nonzero coefficients expose missing gradients to earlier anchors.
            *lam =
                Param::from_tensor(Tensor::from_data([0.04f32, -0.02, 0.01], &dev).require_grad());
        }
        // Force lazy initialization before the microbatch seed.
        drop(model.valid());
        let loads = KoraLoadStates::new(&cfg, &dev);
        let sigreg = AdaSemReg::new(E2_KNOTS, 3.0, &dev);
        let bos = cfg.bos_id;
        let ids = [
            bos, 3, 5, 3, 5, 3, 7, 5, bos, 2, 4, 2, 4, 2, 4, 9, bos, 6, 8, 6, 8, 6, 1, 3, 1, 3,
            bos, bos, 7, 8, 7, 8,
        ];
        // Exercise the first strided E2 batch (384 rows) for input-only BOS.
        let repeats = if cfg.output_vocab < cfg.vocab && !analytic {
            12
        } else {
            1
        };
        let ids = ids.repeat(repeats);
        let batch = 2 * repeats;
        let mut labels = ids.clone();
        labels.rotate_left(1);
        labels[14] = u32::MAX;
        labels[31] = 7;
        let tokens = |v: &[u32]| {
            Tensor::<2, Int>::from_data(
                TensorData::new(v.iter().map(|&x| x as i32).collect(), [batch, 16]),
                &dev,
            )
        };
        let x = tokens(&ids);
        let y = tokens(&labels);
        let layout = DocumentLayout::build(
            &ids,
            &labels,
            batch,
            16,
            bos,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        let reg = cfg.enable_e2_sigreg.then_some(&sigreg);
        // Flex seed 2 drops one Engram row and retains the other at p = 0.1.
        let seed = if cfg.dropout > 0.0 { 2 } else { 9059 };
        const LAM: f32 = 0.006;
        const CHUNK: usize = 7;
        dev.seed(seed);
        let (loss, info) = model.forward_loss(
            x.clone(),
            y.clone(),
            &labels,
            &layout,
            &loads,
            reg,
            LAM,
            CHUNK,
            true,
            false,
        );
        let expected = GradientsParams::from_grads((loss.clone() * loss_scale).backward(), &model);
        let got = if analytic {
            forward_backward_remat_with_ce(
                &model,
                x,
                &labels,
                &layout,
                &loads,
                reg,
                LAM,
                loss_scale,
                seed,
                false,
                |h, emb, ptr| {
                    copy_ce_loss_and_grads_chunked(
                        h,
                        emb,
                        &y,
                        ptr,
                        &layout,
                        CHUNK,
                        model.z_loss,
                        model.base_anchor,
                        loss_scale,
                        false,
                    )
                },
            )
        } else {
            forward_backward_remat(
                &model, x, y, &labels, &layout, &loads, reg, LAM, CHUNK, loss_scale, seed, false,
            )
        };
        same(&loss, &got.loss);
        same(&info.mix_nll, &got.info.mix_nll);
        same(&info.base_nll, &got.info.base_nll);
        same(&info.sigreg_loss, &got.info.sigreg_loss);
        assert_eq!(info.moe_counts.len(), got.info.moe_counts.len());
        assert_eq!(info.sem_counts.len(), got.info.sem_counts.len());
        assert_eq!(
            info.sem_gate_valid_sums.len(),
            got.info.sem_gate_valid_sums.len()
        );
        for (a, b) in info.moe_counts.iter().zip(&got.info.moe_counts) {
            same(a, b);
        }
        for ((ai, aj), (bi, bj)) in info.sem_counts.iter().zip(&got.info.sem_counts) {
            same(ai, bi);
            same(aj, bj);
        }
        for (a, b) in info
            .sem_gate_valid_sums
            .iter()
            .zip(&got.info.sem_gate_valid_sums)
        {
            same(a, b);
        }
        let mut diff = Compare {
            reference: &expected,
            actual: &got.grads,
            total: 0,
            present: 0,
            worst: 0.0,
        };
        model.visit(&mut diff);
        eprintln!(
            "{name}: {}/{} gradients, max_abs_diff={:e}",
            diff.present, diff.total, diff.worst
        );
        assert_eq!(diff.present, diff.total);
        assert_eq!(expected.len(), diff.total);
        assert_eq!(got.grads.len(), diff.total);
        if cfg.arch == ArchMode::Full && !cfg.vstack {
            assert_eq!(diff.total, 148);
        }
        assert!(diff.worst < 1e-5, "{name}: {}", diff.worst);
    }

    #[test]
    fn mini_full_scaled() {
        seeded_test(|| {
            check(
                "Full",
                KoraConfig::mini(ArchMode::Full),
                256.0,
                false,
                false,
            )
        });
    }

    #[test]
    fn mini_full_vstack() {
        let mut cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        cfg.layer_ff_widths = Some(vec![192, 144, 48, 64, 96]);
        seeded_test(|| check("V_Stack", cfg, 1.0, true, false));
    }

    #[test]
    fn mini_trunk_and_dense() {
        seeded_test(|| {
            check(
                "Trunk",
                KoraConfig::mini(ArchMode::Trunk),
                1.0,
                false,
                false,
            );
            check("Dense", KoraConfig::mini(ArchMode::Dense), 1.0, true, false);
        });
    }

    #[test]
    fn sparse_anchors_without_backout_lam() {
        let mut cfg = KoraConfig::mini(ArchMode::Trunk).with_vstack(true);
        cfg.depth_stride = 2;
        seeded_test(|| check("Sparse V4", cfg, 1.0, false, false));
    }

    #[test]
    fn mini_input_only_bos() {
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        cfg.vocab = 129;
        cfg.bos_id = 128;
        cfg.output_vocab = 128;
        seeded_test(|| check("Arena BOS", cfg, 1.0, false, false));
    }

    #[test]
    fn mini_dropout() {
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        cfg.dropout = 0.1;
        cfg.pointer_dropout = 0.1;
        seeded_test(|| check("Dropout", cfg, 1.0, true, false));
    }

    #[test]
    fn analytical_ce_hook() {
        let mut cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        cfg.vocab = 129;
        cfg.bos_id = 128;
        seeded_test(|| check("Analytical CE", cfg, 0.75, false, true));
    }
}
