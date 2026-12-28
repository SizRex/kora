//! Layer-wise activation checkpointing for Kora training.
//!
//! The first sweep uses untracked weights. Only inner tensors survive it:
//! stream boundaries, shared reads and small auxiliary outputs. Each backward
//! consumes a fresh graph, including edges to earlier depth and value anchors.

use std::collections::HashMap;

use burn::module::Module;
use burn::optim::GradientsParams;
use burn::tensor::{Device, Distribution, Gradients, Int, Tensor};

use crate::config::{AmpPrecision, ArchMode, EPS_F32};
use crate::copy::{ChunkedCeGrads, CopyCeMetrics, CopyDocOutput, chunked_copy_ce};
use crate::dynamics::{AdaSemReg, E2_SLICES, KoraLoadStates};
use crate::layers::{DocumentLayout, gather_embed_2d, rms_norm_3d_zc, rms_norm_unit_3d};
use crate::memory::{NormalizedSemBank, SharedSemBank, SkipHashEngram};
use crate::model::{ExitStats, ForwardInfo, KoraModel, unpack_streams};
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
#[allow(clippy::large_enum_variant)]
enum Streams {
    Split(Tensor<3>, Option<Tensor<3>>),
    Packed(Tensor<4>),
}

impl Streams {
    fn embed(model: &KoraModel, ids: Tensor<2, Int>) -> Self {
        let h = gather_embed_2d(model.emb.val(), ids);
        if model.arch_mode() == ArchMode::Dense {
            return Self::Split(h, None);
        }
        let [b, t, d] = h.dims();
        let delta = Tensor::cat(
            vec![
                h.clone().slice([0..b, 0..t, d / 2..d]),
                h.clone().slice([0..b, 0..t, 0..d / 2]),
            ],
            2,
        ) * 0.05;
        let packed =
            crate::kernels::is_cube_device(&h.device()) && model.layers[0].attn.head_dim == 64;
        let s0 = h.clone() + delta.clone();
        let s1 = h - delta;
        if packed {
            Self::Packed(Tensor::stack(vec![s0, s1], 2))
        } else {
            Self::Split(s0, Some(s1))
        }
    }

    fn packed(&self) -> Tensor<4> {
        match self {
            Self::Packed(x) => x.clone(),
            Self::Split(a, Some(b)) => Tensor::stack(vec![a.clone(), b.clone()], 2),
            _ => unreachable!("dual streams required"),
        }
    }

    fn from_exit(x: Tensor<4>, packed: bool) -> Self {
        if packed {
            Self::Packed(x)
        } else {
            let (a, b) = unpack_streams(x);
            Self::Split(a, Some(b))
        }
    }

    fn leaves(&self, device: &Device) -> Self {
        match self {
            Self::Packed(x) => Self::Packed(leaf(x, device)),
            Self::Split(a, b) => Self::Split(leaf(a, device), b.as_ref().map(|x| leaf(x, device))),
        }
    }

    fn inner(self) -> Self {
        match self {
            Self::Packed(x) => Self::Packed(x.without_autodiff()),
            Self::Split(a, b) => Self::Split(a.without_autodiff(), b.map(Tensor::without_autodiff)),
        }
    }

    fn gradients(&self, grads: &mut Gradients) -> Self {
        fn take<const D: usize>(x: &Tensor<D>, grads: &mut Gradients) -> Tensor<D> {
            x.grad_remove(grads)
                .unwrap_or_else(|| Tensor::zeros(x.dims(), &x.device().without_autodiff()))
        }
        match self {
            Self::Packed(x) => Self::Packed(take(x, grads)),
            Self::Split(a, b) => Self::Split(take(a, grads), b.as_ref().map(|x| take(x, grads))),
        }
    }

    fn proxy(self, upstream: Self) -> Tensor<1> {
        match (self, upstream) {
            (Self::Packed(x), Self::Packed(dx)) => dot(x, dx),
            (Self::Split(a, None), Self::Split(da, None)) => dot(a, da),
            (Self::Split(a, Some(b)), Self::Split(da, Some(db))) => dot(a, da) + dot(b, db),
            _ => unreachable!("stream architecture changed during replay"),
        }
    }

    fn finish(self, model: &KoraModel, anchors: &[Tensor<3>]) -> Tensor<3> {
        let (s0, second) = match self {
            Self::Packed(x) => {
                let (a, b) = unpack_streams(x);
                (a, Some(b))
            }
            Self::Split(a, b) => (a, b),
        };
        let Some(s1) = second else {
            return rms_norm_3d_zc(&model.final_norm, s0, model.zero_centered_rms);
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
        rms_norm_3d_zc(&model.final_norm, h, model.zero_centered_rms)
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
    shared_kv: HashMap<usize, (Tensor<4>, Tensor<4>)>,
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
    produced_kv: Option<(Tensor<4>, Tensor<4>)>,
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
        let Streams::Split(mut s0, second) = streams else {
            let Streams::Packed(streams) = streams else {
                unreachable!()
            };
            // Replay rebuilds the normalized keys locally so the bank receives gradients.
            let local_keys = if keys.is_none() && model.readers.contains(&i) {
                model.bank.as_ref().map(SharedSemBank::normalize_keys)
            } else {
                None
            };
            let (streams, anchor, stats) = model.prepare_packed(
                i,
                streams,
                layout,
                self.loads,
                &mut reads.anchors.clone(),
                stack,
                reads.features.as_ref(),
                reads.rho.as_ref(),
                keys.or(local_keys.as_ref()),
                self.collect_sig,
                amp,
            );
            let owner = model.global_kv_owner(i);
            let donor = owner
                .filter(|&o| o != i)
                .and_then(|o| reads.shared_kv.get(&o));
            let route = i.checked_sub(1).map(|j| &model.depth[j]);
            // Same BSHD attention, value anchors and donor banks as the full graph.
            let (next, v, counts, kv) = block.forward_kora_packed_with_shared(
                streams,
                layout,
                &reads.values,
                route,
                moe_load,
                amp,
                donor,
            );
            let save_v = i == 0 || (model.vstack && anchor.is_some() && reads.values.len() < 3);
            return LayerOutput {
                streams: Streams::Packed(next),
                anchor,
                value: save_v.then_some(v),
                counts,
                reader: stats.map(|(counts, gate, query)| ReaderStats {
                    counts,
                    gate,
                    query,
                }),
                produced_kv: owner.filter(|&o| o == i).and(kv),
            };
        };
        let Some(mut s1) = second else {
            return LayerOutput {
                streams: Streams::Split(block.forward_dense(s0, layout, amp), None),
                anchor: None,
                value: None,
                counts: None,
                reader: None,
                produced_kv: None,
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
                (s0, s1) =
                    mem.inject_streams_v3_cached_amp(s0, s1, &h, feat, site, rho.clone(), amp);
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
        let kv_owner = model.global_kv_owner(i);
        let donor_kv = kv_owner
            .filter(|&owner| owner != i)
            .and_then(|owner| reads.shared_kv.get(&owner));
        let (s0, s1, v, counts, produced_kv) = block.forward_kora_with_shared(
            s0,
            s1,
            layout,
            &reads.values,
            route,
            moe_load,
            amp,
            donor_kv,
        );
        let save_v = i == 0 || (model.vstack && anchor.is_some() && reads.values.len() < 3);
        let produced_kv = kv_owner.filter(|&owner| owner == i).and(produced_kv);
        LayerOutput {
            streams: Streams::Split(s0, Some(s1)),
            anchor,
            value: save_v.then_some(v),
            counts,
            reader,
            produced_kv,
        }
    }

    fn loop_layer(
        &self,
        j: usize,
        streams: Streams,
        values: &[Tensor<4>],
        moe_load: Option<&MoeLoadState>,
        cue_pass: Option<usize>,
        donor_kv: Option<&(Tensor<4>, Tensor<4>)>,
    ) -> (Streams, Option<Tensor<1>>) {
        let model = self.model;
        let Streams::Split(mut s0, second) = streams else {
            let Streams::Packed(mut streams) = streams else {
                unreachable!()
            };
            if let Some(pass) = cue_pass {
                let [b, t, _, d] = streams.dims();
                let cue = (model.loop_embed.as_ref().expect("loop_embed").val() * pass as f32)
                    .reshape([1, 1, d])
                    .expand([b, t, d]);
                streams = crate::kernels::streams_add_both_cube(streams, cue);
            }
            let route = j.checked_sub(1).map(|k| &model.depth[k]);
            let (next, _, counts, _) = model.layers[j].forward_kora_packed_with_shared(
                streams,
                self.layout,
                values,
                route,
                moe_load,
                self.amp,
                donor_kv,
            );
            return (Streams::Packed(next), counts);
        };
        let mut s1 = second.expect("loop core requires dual-stream Kora model");
        if let Some(pass) = cue_pass {
            let le = model.loop_embed.as_ref().expect("loop_embed");
            let cue = (le.val() * (pass as f32)).reshape([1, 1, model.d_model]);
            s0 = s0 + cue.clone();
            s1 = s1 + cue;
        }
        let route = j.checked_sub(1).map(|k| &model.depth[k]);
        let (ns0, ns1, _, counts, _) = model.layers[j].forward_kora_with_shared(
            s0,
            s1,
            self.layout,
            values,
            route,
            moe_load,
            self.amp,
            donor_kv,
        );
        (Streams::Split(ns0, Some(ns1)), counts)
    }
}

enum StepKind {
    Mix {
        earlier: Vec<Tensor<4>>,
        halts: Vec<Tensor<2>>,
    },
    Primary {
        layer: usize,
        moe_site: Option<usize>,
    },
    Loop {
        layer: usize,
        moe_site: Option<usize>,
        va_len: usize,
        cue_pass: Option<usize>,
    },
}

struct Tape {
    steps: Vec<(StepKind, Streams)>,
    reads: Reads,
}

struct Forward {
    exits: ExitStats,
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
            shared_kv: HashMap::new(),
        };
        let keys = model.bank.as_ref().map(SharedSemBank::normalize_keys);
        let loop_start = model.layers.len() / 4;
        let loop_end = model.layers.len().saturating_sub(loop_start);
        let extra_passes = if model.loop_embed.is_some()
            && model.arch_mode() != ArchMode::Dense
            && loop_end > loop_start
        {
            model.loop_passes.saturating_sub(1).max(1)
        } else {
            0
        };
        let mut exits = ExitStats::default();
        let mut steps = Vec::with_capacity(
            model.layers.len() + extra_passes * loop_end.saturating_sub(loop_start),
        );
        let mut moe_layer_slot: Vec<Option<usize>> = vec![None; model.layers.len()];
        let mut va_len_at_layer: Vec<usize> = vec![0; model.layers.len()];
        let mut queries = Vec::new();
        let mut moe_counts = Vec::new();
        let mut sem_counts = Vec::new();
        let mut gates = Vec::new();
        let mut stack = None;
        for (i, block) in model.layers.iter().enumerate() {
            let site = block.experts.as_ref().map(|_| moe_counts.len());
            moe_layer_slot[i] = site;
            va_len_at_layer[i] = reads.values.len();
            let out = plain.layer(
                i,
                streams.clone(),
                &reads,
                site.map(|j| &loads.moe[j]),
                keys.as_ref(),
                &mut stack,
            );
            steps.push((
                StepKind::Primary {
                    layer: i,
                    moe_site: site,
                },
                streams,
            ));
            streams = out.streams.inner();
            if let Some(a) = out.anchor {
                reads.anchors.push(a.without_autodiff());
            }
            if let Some(v) = out.value {
                reads.values.push(v.without_autodiff());
            }
            if let Some((pk, pv)) = out.produced_kv {
                reads
                    .shared_kv
                    .insert(i, (pk.without_autodiff(), pv.without_autodiff()));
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
            if extra_passes > 0 && i + 1 == loop_end {
                let mut earlier = Vec::new();
                for pass in 1..=extra_passes {
                    if model.ouro_halt.is_some() {
                        earlier.push(streams.packed());
                    }
                    for (j, &slot_opt) in moe_layer_slot
                        .iter()
                        .enumerate()
                        .take(loop_end)
                        .skip(loop_start)
                    {
                        let va_len = va_len_at_layer[j];
                        let cue_pass = (j == loop_start).then_some(pass);
                        let loop_donor = model
                            .global_kv_owner(j)
                            .and_then(|owner| reads.shared_kv.get(&owner));
                        let (next_streams, mc2) = plain.loop_layer(
                            j,
                            streams.clone(),
                            &reads.values[..va_len],
                            slot_opt.map(|slot| &loads.moe[slot]),
                            cue_pass,
                            loop_donor,
                        );
                        steps.push((
                            StepKind::Loop {
                                layer: j,
                                moe_site: slot_opt,
                                va_len,
                                cue_pass,
                            },
                            streams,
                        ));
                        streams = next_streams.inner();
                        if let (Some(c2), Some(slot)) = (mc2, slot_opt) {
                            moe_counts[slot] = moe_counts[slot].clone() + c2.without_autodiff();
                        }
                    }
                }
                if model.ouro_halt.is_some() {
                    let mut candidates = earlier.clone();
                    candidates.push(streams.packed());
                    let halts = model.exit_hazards(&candidates);
                    let (mixed, stats) = model.mix_with_hazards(candidates, &halts, &layout);
                    let halts = halts.into_iter().map(Tensor::without_autodiff).collect();
                    exits = ExitStats {
                        depth: stats.depth.map(Tensor::without_autodiff),
                        kl: stats.kl.map(Tensor::without_autodiff),
                    };
                    let packed = matches!(streams, Streams::Packed(_));
                    steps.push((StepKind::Mix { earlier, halts }, streams));
                    streams = Streams::from_exit(mixed, packed).inner();
                }
            }
        }
        Forward {
            exits,
            tape: Tape { steps, reads },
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
    shared_kv: HashMap<usize, (Option<Tensor<4>>, Option<Tensor<4>>)>,
}

impl Sweep<'_> {
    #[allow(clippy::too_many_arguments)]
    fn replay(
        &self,
        tape: Tape,
        mut upstream: Streams,
        loss_scale: f32,
        mut edges: ReadGrads,
        head: GradientsParams,
        x: Tensor<2, Int>,
        device: &Device,
    ) -> GradientsParams {
        let model = self.model;
        let ordered = *device == Device::flex();
        let mut acc = Some(head);
        let mut reads = tape.reads;
        let mut exit_grads = Vec::new();
        let mut halt_grads = Vec::new();
        for (kind, input) in tape.steps.into_iter().rev() {
            match kind {
                StepKind::Mix { mut earlier, halts } => {
                    // Differentiate the distribution once, using the exact saved hazards.
                    // Replay the small head locally at each pre-cue boundary below.
                    let packed = matches!(input, Streams::Packed(_));
                    earlier.push(input.packed());
                    let leaves: Vec<_> = earlier.iter().map(|x| leaf(x, device)).collect();
                    let halts: Vec<_> = halts.iter().map(|h| leaf(h, device)).collect();
                    let (mixed, stats) =
                        model.mix_with_hazards(leaves.clone(), &halts, self.layout);
                    let proxy = dot(mixed, upstream.packed())
                        + stats.kl.expect("adaptive KL") * model.adaptive_prior_beta * loss_scale;
                    let mut grads = proxy.backward();
                    exit_grads = leaves
                        .iter()
                        .map(|x| x.grad_remove(&mut grads).expect("exit edge"))
                        .collect();
                    upstream = Streams::from_exit(exit_grads.pop().unwrap(), packed);
                    halt_grads = halts
                        .iter()
                        .map(|h| h.grad_remove(&mut grads).expect("halt edge"))
                        .collect();
                }
                StepKind::Primary { layer: i, moe_site } => {
                    // Remove this layer's outputs first. Only earlier reads are leaves.
                    // A base self-route differentiates through its freshly made anchor.
                    let creates_anchor = model.arch_mode() != ArchMode::Dense
                        && i.is_multiple_of(model.depth_stride);
                    let creates_value =
                        creates_anchor && (i == 0 || (model.vstack && i / model.depth_stride < 3));
                    if creates_anchor {
                        reads.anchors.pop();
                    }
                    if creates_value {
                        reads.values.pop();
                    }
                    let kv_owner = model.global_kv_owner(i);
                    if kv_owner == Some(i) {
                        reads.shared_kv.remove(&i);
                    }
                    let donor_owner = kv_owner.filter(|&owner| owner != i);
                    let mut local_shared = HashMap::new();
                    if let Some(owner) = donor_owner
                        && let Some((sk, sv)) = reads.shared_kv.get(&owner)
                    {
                        local_shared.insert(owner, (leaf(sk, device), leaf(sv, device)));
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
                        shared_kv: local_shared,
                    };
                    let leaves = input.leaves(device);
                    let out = self.layer(
                        i,
                        leaves.clone(),
                        &local,
                        moe_site.map(|j| &self.loads.moe[j]),
                        None,
                        &mut None,
                    );
                    let mut proxy = out.streams.proxy(upstream);
                    if let Some((pk, pv)) = out.produced_kv
                        && let Some((dk, dv)) = edges.shared_kv.remove(&i)
                    {
                        if let Some(dk) = dk {
                            proxy = proxy + dot(pk, dk);
                        }
                        if let Some(dv) = dv {
                            proxy = proxy + dot(pv, dv);
                        }
                    }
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
                    if let Some(owner) = donor_owner
                        && let Some((lk, lv)) = local.shared_kv.get(&owner)
                    {
                        let entry = edges.shared_kv.entry(owner).or_insert((None, None));
                        add_grad(&mut entry.0, lk, &mut grads);
                        add_grad(&mut entry.1, lv, &mut grads);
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
                StepKind::Loop {
                    layer: j,
                    moe_site,
                    va_len,
                    cue_pass,
                } => {
                    let local_values: Vec<_> = reads.values[..va_len]
                        .iter()
                        .map(|v| leaf(v, device))
                        .collect();
                    let loop_owner = model.global_kv_owner(j);
                    let loop_donor = loop_owner.and_then(|owner| {
                        reads
                            .shared_kv
                            .get(&owner)
                            .map(|(sk, sv)| (leaf(sk, device), leaf(sv, device)))
                    });
                    let leaves = input.leaves(device);
                    let (out_streams, _) = self.loop_layer(
                        j,
                        leaves.clone(),
                        &local_values,
                        moe_site.map(|slot| &self.loads.moe[slot]),
                        cue_pass,
                        loop_donor.as_ref(),
                    );
                    let mut proxy = out_streams.proxy(upstream);
                    if cue_pass.is_some()
                        && let Some(head) = &model.ouro_halt
                    {
                        let (s0, s1) = unpack_streams(leaves.packed());
                        proxy = proxy
                            + dot(
                                head.halt_prob(&s0, &s1),
                                halt_grads.pop().expect("prior halt edge"),
                            );
                    }
                    let mut grads = proxy.backward();
                    upstream = leaves.gradients(&mut grads);
                    // The cue input is the previous exit, shared with the direct mix edge.
                    if cue_pass.is_some() && model.ouro_halt.is_some() {
                        let packed = matches!(upstream, Streams::Packed(_));
                        upstream = Streams::from_exit(
                            upstream.packed() + exit_grads.pop().expect("prior exit edge"),
                            packed,
                        );
                    }
                    for (dst, v) in edges.values[..va_len].iter_mut().zip(&local_values) {
                        add_grad(dst, v, &mut grads);
                    }
                    if let (Some(owner), Some((lk, lv))) = (loop_owner, loop_donor.as_ref()) {
                        let entry = edges.shared_kv.entry(owner).or_insert((None, None));
                        add_grad(&mut entry.0, lk, &mut grads);
                        add_grad(&mut entry.1, lv, &mut grads);
                    }
                    accumulate_grads(
                        model,
                        &mut acc,
                        GradientsParams::from_grads(grads, model),
                        1.0,
                    );
                }
            }
        }

        debug_assert!(exit_grads.is_empty() && halt_grads.is_empty());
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
        exits,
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
        let streams = last.leaves(&device);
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
        let loss = exits.add_penalty(loss, model.adaptive_prior_beta);
        let info = ForwardInfo {
            adaptive_expected_depth: exits.depth,
            adaptive_kl_loss: exits.kl,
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
            shared_kv: HashMap::new(),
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
    let grads = sweep.replay(tape, upstream, loss_scale, edges, params, x, &device);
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
        check_on(Device::flex(), name, cfg, loss_scale, balanced, analytic);
    }

    fn check_on(
        device: Device,
        name: &str,
        cfg: KoraConfig,
        loss_scale: f32,
        balanced: bool,
        analytic: bool,
    ) {
        let dev = device.autodiff();
        let dev = if balanced {
            dev.gradient_checkpointing()
        } else {
            dev
        };
        dev.seed(4829);
        let mut model = KoraModel::new(&cfg, &dev);
        if let Some(head) = &mut model.ouro_halt {
            let weights: Vec<f32> = (0..cfg.d).map(|i| (i as f32).sin() * 0.02).collect();
            head.gate.weight = Param::from_tensor(
                Tensor::from_data(TensorData::new(weights, [cfg.d, 1]), &dev).require_grad(),
            );
        }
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
        if cfg.adaptive_loop {
            same(
                info.adaptive_expected_depth.as_ref().unwrap(),
                got.info.adaptive_expected_depth.as_ref().unwrap(),
            );
            same(
                info.adaptive_kl_loss.as_ref().unwrap(),
                got.info.adaptive_kl_loss.as_ref().unwrap(),
            );
        }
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
        if cfg.arch == ArchMode::Full && !cfg.vstack && !cfg.hybrid_deltanet && !cfg.loop_core {
            assert_eq!(diff.total, 148);
        }
        assert!(diff.worst < 1e-5, "{name}: {}", diff.worst);
    }

    #[test]
    fn v5_adaptive_remat_matches_full_autograd() {
        seeded_test(|| {
            let mut cfg = KoraConfig::mini(ArchMode::Full)
                .with_loop_passes(2)
                .with_adaptive_loop(true);
            cfg.adaptive_prior_tau = 0.61;
            cfg.adaptive_prior_beta = 0.19;
            check("Ouro + E2", cfg.clone(), 2.0, false, false);
            let lean = cfg
                .with_vstack(true)
                .with_lean_isoparam(true)
                .with_loop_passes(3)
                .with_deltanet_kda(true)
                .with_shared_global_kv(true)
                .with_zero_centered_rms(true);
            check("Ouro + Lean-A + KDA", lean, 4.0, true, true);
        });
    }

    #[test]
    #[ignore = "requires an explicitly scheduled Vulkan device"]
    fn v5_packed_bshd_remat_matches_full_autograd() {
        let device = Device::vulkan(burn::tensor::DeviceKind::DiscreteGpu(0));
        let mut base = KoraConfig::mini(ArchMode::Full);
        base.heads = 1;
        assert_eq!(base.head(), 64);
        let stack = base.clone().with_vstack(true);
        let hybrid = stack
            .clone()
            .with_loop_passes(2)
            .with_deltanet_kda(true)
            .with_shared_global_kv(true)
            .with_zero_centered_rms(true);
        let lean = hybrid.clone().with_no_sembank(true);
        let iso = hybrid.clone().with_lean_isoparam(true);
        let adaptive = iso.clone().with_loop_passes(3).with_adaptive_loop(true);
        for cfg in [base, stack, hybrid, lean, iso, adaptive] {
            check_on(device.clone(), "packed BSHD", cfg, 1.0, false, true);
        }
    }

    #[test]
    fn mini_hybrid_loop2_and_loop3_remat_match_full_autograd() {
        let mut loop2 = KoraConfig::mini(ArchMode::Full)
            .with_vstack(true)
            .with_hybrid_deltanet(true)
            .with_loop_passes(2);
        loop2.layer_ff_widths = Some(vec![192, 144, 48, 64, 96]);
        let loop3 = KoraConfig::mini(ArchMode::Full)
            .with_hybrid_deltanet(true)
            .with_loop_passes(3);
        let v45_kda = KoraConfig::mini(ArchMode::Full)
            .with_vstack(true)
            .with_deltanet_kda(true)
            .with_shared_global_kv(true)
            .with_zero_centered_rms(true)
            .with_loop_passes(2);
        let v50_lean = v45_kda.clone().with_no_sembank(true);
        seeded_test(|| {
            check("Hybrid-Loop2 V_Stack", loop2.clone(), 4.0, false, false);
            check("Hybrid-Loop2 Analytical CE", loop2, 1.0, true, true);
            check("Hybrid-Loop3", loop3, 1.0, false, false);
            check("v4.5 KDA+SharedKV+ZC+Loop2", v45_kda, 2.0, false, true);
            check("v5.0 Lean KDA+SharedKV+Loop2", v50_lean, 1.0, true, true);
        });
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
