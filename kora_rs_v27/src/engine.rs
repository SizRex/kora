//! Streaming state is per session. Prefill visits layers over tiles of the
//! current document. Decode uses the same projections on a single new row.
use crate::TILE;
use crate::copy::CopyState;
use crate::flash::FlashState;
use crate::format::Topology;
use crate::math::{Executor, argmax, axpy, dot, norm, rms, softmax};
use crate::memory::{self, SemanticScratch};
use crate::transformer::{Attention, FeedForward, Highway, LayerCache, Layout};
use crate::weights::{Depth, Model};
use anyhow::{Result, ensure};
use std::time::{Duration, Instant};

#[derive(Default, Clone, Copy)]
pub struct Timings {
    pub attention: Duration,
    pub moe: Duration,
    pub dense: Duration,
    pub engram: Duration,
    pub semantic: Duration,
    pub copy: Duration,
    pub lm: Duration,
    pub depth: Duration,
    pub draft: Duration,
    pub expert_rows: usize,
}

#[derive(Clone, Copy)]
pub struct Prediction<'a> {
    pub logits: &'a [f32],
    pub probabilities: &'a [f32],
    pub draft_logits: Option<&'a [f32]>,
    pub copy_weight: f32,
}

impl Prediction<'_> {
    /// A one-token KoraFlash verification never advances the target cache
    /// using an unverified proposal. A mismatch emits the target's correction.
    pub fn verify_greedy(&self) -> (usize, Option<bool>) {
        let target = argmax(self.probabilities);
        let accepted = self.draft_logits.map(|draft| argmax(draft) == target);
        (target, accepted)
    }
}

struct Backplane {
    streams: Vec<f32>,
    embedded: Vec<f32>,
    h: Vec<f32>,
    before: Vec<f32>,
    z: Vec<f32>,
    delta: Vec<f32>,
    anchors: Vec<f32>,
    memory: Vec<f32>,
    depth_scores: Vec<f32>,
}
impl Backplane {
    fn new(c: &Topology) -> Self {
        let d = c.d_model;
        let rows = || vec![0.; TILE * d];
        Self {
            streams: vec![0.; TILE * 2 * d],
            embedded: rows(),
            h: rows(),
            before: rows(),
            z: rows(),
            delta: rows(),
            anchors: vec![0.; TILE * d * c.depth_ckpts.len()],
            memory: vec![0.; TILE * c.memory()],
            depth_scores: vec![0.; 1 + c.depth_ckpts.len()],
        }
    }

    fn seed(&mut self, model: &Model<'_>, ids: &[usize], layout: Layout<'_>, n: usize) {
        let d = model.c.d_model;
        let width = model.c.memory();
        for t in 0..n {
            let (base, p) = layout.location(t);
            let id = ids[base + p];
            let x = &mut self.embedded[t * d..(t + 1) * d];
            model.emb.read(id, x);
            let pair = &mut self.streams[t * 2 * d..(t + 1) * 2 * d];
            let (a, b) = pair.split_at_mut(d);
            for j in 0..d {
                let delta = 0.05 * x[(j + d / 2) % d];
                a[j] = x[j] + delta;
                b[j] = x[j] - delta;
            }
            memory::lookup(
                model,
                &ids[base..=base + p],
                &mut self.memory[t * width..(t + 1) * width],
            );
        }
    }

    fn route(
        &mut self,
        c: &Topology,
        depth: Option<&Depth<'_>>,
        count: usize,
        save: bool,
        n: usize,
    ) {
        let d = c.d_model;
        let stride = c.depth_ckpts.len() * d;
        let scores = &mut self.depth_scores[..count + 1];
        for t in 0..n {
            let (a, b) = self.streams[t * 2 * d..(t + 1) * 2 * d].split_at(d);
            let h = &mut self.h[t * d..(t + 1) * d];
            let before = &mut self.before[t * d..(t + 1) * d];
            for j in 0..d {
                before[j] = 0.6 * a[j] + 0.4 * b[j];
            }
            let anchors = &mut self.anchors[t * stride..t * stride + count * d];
            if save {
                let row = &mut anchors[(count - 1) * d..];
                row.copy_from_slice(before);
                norm(row, &[]);
            }
            if let Some(depth) = depth {
                scores[0] = depth.identity + (count as f32).ln();
                for (i, key) in anchors.chunks_exact(d).enumerate() {
                    scores[i + 1] = dot(key, depth.query);
                }
                softmax(scores);
                let scale = rms(before);
                h.fill(0.);
                for (i, key) in anchors.chunks_exact(d).enumerate() {
                    axpy(h, key, scores[i + 1]);
                }
                for j in 0..d {
                    h[j] = before[j] * scores[0] + scale * h[j];
                }
            } else {
                h.copy_from_slice(before);
            }
        }
    }

    fn backout(&mut self, model: &Model<'_>, n: usize) {
        let d = model.c.d_model;
        let stride = model.c.depth_ckpts.len() * d;
        let beta = model.beta;
        let lam = model.backout;
        for t in 0..n {
            let (a, b) = self.streams[t * 2 * d..(t + 1) * 2 * d].split_at(d);
            let h = &mut self.h[t * d..(t + 1) * d];
            for j in 0..d {
                h[j] = beta * a[j] + (1. - beta) * b[j];
            }
            let rho = rms(h);
            let v = &self.anchors[t * stride + d..t * stride + 4 * d];
            for j in 0..d {
                h[j] -= rho * (lam[0] * v[j] + lam[1] * v[d + j] + lam[2] * v[2 * d + j]);
            }
            norm(h, model.final_gain);
        }
    }
}

struct DraftState {
    previous: Vec<f32>,
    kv: Vec<f32>,
    joined: Vec<f32>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
}
impl DraftState {
    fn new(c: &Topology) -> Self {
        Self {
            previous: vec![0.; c.d_model],
            kv: vec![0.; 2 * c.kv() * c.context],
            joined: vec![0.; 2 * TILE * c.d_model],
            hidden: vec![0.; TILE * c.d_model],
            logits: vec![0.; TILE * c.vocab_size],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Verification {
    pub token: usize,
    pub proposal: Option<usize>,
    pub bonus: Option<usize>,
}

/// A session preallocates all KV, convolution, pointer and projection storage.
/// No allocation is needed in step(), including at a document boundary.
pub struct Session<'a> {
    model: &'a Model<'a>,
    exec: Executor,
    pos: usize,
    ids: Vec<usize>,
    cache: Vec<LayerCache>,
    copy: Vec<CopyState>,
    lanes: usize,
    capacity: usize,
    positions: [usize; TILE],
    draft: Option<DraftState>,
    flash: Option<FlashState>,
    flash_logits: Vec<f32>,
    work: Backplane,
    semantic: SemanticScratch,
    highway: Highway,
    attention: Attention,
    ffn: FeedForward,
    logits: Vec<f32>,
    probabilities: Vec<f32>,
    last_lambda: f32,
    pub timings: Timings,
}

impl<'a> Session<'a> {
    pub fn new(model: &'a Model<'a>, threads: usize, kernel: &str, with_mtp: bool) -> Result<Self> {
        Self::allocate(model, threads, kernel, with_mtp, 1, model.c.context)
    }

    fn allocate(
        model: &'a Model<'a>,
        threads: usize,
        kernel: &str,
        with_mtp: bool,
        lanes: usize,
        capacity: usize,
    ) -> Result<Self> {
        let c = model.c;
        ensure!(
            lanes > 0 && lanes <= TILE && capacity > 0 && capacity <= c.context,
            "invalid batch or KV capacity"
        );
        ensure!(threads > 0 && threads <= 64, "invalid worker count");
        ensure!(
            !with_mtp || c.has_mtp,
            "this image has no MTP draft weights"
        );
        let mut exec = Executor::new(threads, kernel)?;
        let flash = model
            .flash
            .as_ref()
            .filter(|_| with_mtp)
            .map(|f| FlashState::new(c, f, &mut exec));
        Ok(Self {
            model,
            exec,
            pos: 0,
            ids: vec![0; lanes * capacity],
            lanes,
            capacity,
            positions: [0; TILE],
            cache: (0..c.n_layers)
                .map(|_| LayerCache::new(c, lanes, capacity, with_mtp))
                .collect(),
            copy: (0..lanes).map(|_| CopyState::new(capacity)).collect(),
            draft: (with_mtp && !c.has_flash).then(|| DraftState::new(c)),
            flash,
            flash_logits: vec![
                0.;
                if with_mtp && c.has_flash {
                    TILE * c.vocab_size
                } else {
                    0
                }
            ],
            work: Backplane::new(c),
            semantic: SemanticScratch::new(c, threads),
            highway: Highway::new(c),
            attention: Attention::new(c, threads),
            ffn: FeedForward::new(c),
            logits: vec![0.; TILE * c.vocab_size],
            probabilities: vec![0.; lanes * c.vocab_size],
            last_lambda: 0.,
            timings: Timings::default(),
        })
    }

    /// All persistent reads are bounded by pos, so no old state is visible
    /// after a rewind. The draft's previous hidden state is masked at pos=0.
    pub fn reset(&mut self) {
        self.pos = 0;
    }
    pub fn position(&self) -> usize {
        self.pos
    }

    fn trunk(&mut self, n: usize) {
        let m = self.model;
        let c = m.c;
        let d = c.d_model;
        let len = d * n;
        let w = &mut self.work;
        let start = Instant::now();
        let layout = if self.lanes == 1 {
            Layout::Sequence(self.pos)
        } else {
            Layout::Batch {
                positions: &self.positions[..self.lanes],
                capacity: self.capacity,
            }
        };
        w.seed(m, &self.ids, layout, n);
        self.timings.engram += start.elapsed();
        let mut count = 0;
        for (layer, cache) in m.layers.iter().zip(&mut self.cache) {
            let start = Instant::now();
            count += usize::from(layer.checkpoint);
            w.route(c, layer.depth.as_ref(), count, layer.checkpoint, n);
            self.timings.depth += start.elapsed();
            let h = &mut w.h[..len];
            let delta = &mut w.delta[..len];
            let z = &mut w.z[..len];
            let streams = &mut w.streams[..2 * len];
            if let Some(inject) = &layer.injection {
                let start = Instant::now();
                inject.apply(&mut self.exec, h, &w.memory[..c.memory() * n], delta);
                self.timings.engram += start.elapsed();
            }
            if let Some(reader) = &layer.reader {
                let start = Instant::now();
                self.semantic.apply(&mut self.exec, m, reader, h, delta);
                self.timings.semantic += start.elapsed();
            }
            let start = Instant::now();
            for t in 0..n {
                let (a, b) = streams[t * 2 * d..(t + 1) * 2 * d].split_at_mut(d);
                let row = &h[t * d..(t + 1) * d];
                let prior = &w.before[t * d..(t + 1) * d];
                for j in 0..d {
                    let change = row[j] - prior[j];
                    a[j] += change;
                    b[j] += change;
                }
            }
            self.timings.depth += start.elapsed();
            let start = Instant::now();
            self.highway
                .read(&mut self.exec, &layer.branches[0], streams, h);
            layout.convolve(
                &layer.branches[0],
                &mut cache.canon[0],
                layer.core.pre,
                h,
                z,
            );
            self.attention.project(
                &mut self.exec,
                m,
                Some(layer),
                &layer.core,
                &mut cache.kv,
                layout,
                z,
                delta,
            );
            self.highway.write(streams, delta, d);
            self.timings.attention += start.elapsed();
            let start = Instant::now();
            self.highway
                .read(&mut self.exec, &layer.branches[1], streams, h);
            layout.convolve(
                &layer.branches[1],
                &mut cache.canon[1],
                layer.core.post,
                h,
                z,
            );
            if let Some(experts) = &layer.experts
                && n == 1
            {
                self.timings.dense += start.elapsed();
                let start = Instant::now();
                self.ffn
                    .single(&mut self.exec, &layer.core, experts, z, delta);
                self.timings.expert_rows += 2;
                self.timings.moe += start.elapsed();
            } else {
                self.ffn.dense(&mut self.exec, &layer.core, z, delta);
                self.timings.dense += start.elapsed();
                if let Some(experts) = &layer.experts {
                    let start = Instant::now();
                    self.ffn.sparse(&mut self.exec, experts, z, delta);
                    self.timings.expert_rows += 2 * n;
                    self.timings.moe += start.elapsed();
                }
            }
            let start = Instant::now();
            self.highway.write(streams, delta, d);
            self.timings.dense += start.elapsed();
        }
        let start = Instant::now();
        w.backout(m, n);
        self.timings.depth += start.elapsed();
    }

    fn draft(&mut self, n: usize, skip: usize) {
        if let Some(state) = self.flash.as_mut() {
            let start = Instant::now();
            let m = self.model;
            let (d, v) = (m.c.d_model, m.c.vocab_size);
            state.project(&mut self.exec, m, self.pos, &self.work.anchors[..n * 5 * d]);
            for i in 0..n {
                if i >= skip {
                    let off = (i - skip) * v;
                    state.propose(
                        &mut self.exec,
                        m,
                        self.pos + i,
                        &self.work.embedded[i * d..(i + 1) * d],
                        &mut self.flash_logits[off..off + v],
                    );
                }
                state.commit(m.c, self.pos + i, i);
            }
            self.timings.draft += start.elapsed();
            return;
        }
        let Some(state) = self.draft.as_mut() else {
            return;
        };
        let start = Instant::now();
        let m = self.model;
        let draft = m.draft.as_ref().unwrap();
        let d = m.c.d_model;
        let len = d * n;
        let w = &mut self.work;
        let joined = &mut state.joined[..2 * len];
        for (t, pair) in joined.chunks_exact_mut(2 * d).enumerate() {
            let (prev, emb) = pair.split_at_mut(d);
            if t > 0 {
                prev.copy_from_slice(&w.h[(t - 1) * d..t * d]);
            } else if self.pos > 0 {
                prev.copy_from_slice(&state.previous);
            } else {
                prev.fill(0.);
            }
            emb.copy_from_slice(&w.embedded[t * d..(t + 1) * d]);
            norm(prev, draft.hn);
            norm(emb, draft.en);
        }
        state.previous.copy_from_slice(&w.h[len - d..len]);
        let x = &mut state.hidden[..len];
        let z = &mut w.z[..len];
        let delta = &mut w.delta[..len];
        draft.fuse.mul(&mut self.exec, joined, x);
        z.copy_from_slice(x);
        for row in z.chunks_exact_mut(d) {
            norm(row, draft.core.pre);
        }
        self.attention.project(
            &mut self.exec,
            m,
            None,
            &draft.core,
            &mut state.kv,
            Layout::Sequence(self.pos),
            z,
            delta,
        );
        axpy(x, delta, 1.);
        z.copy_from_slice(x);
        for row in z.chunks_exact_mut(d) {
            norm(row, draft.core.post);
        }
        self.ffn.dense(&mut self.exec, &draft.core, z, delta);
        axpy(x, delta, 1.);
        for row in x.chunks_exact_mut(d).skip(skip) {
            norm(row, draft.final_gain);
        }
        if skip < n {
            m.head.mul(
                &mut self.exec,
                &x[skip * d..],
                &mut state.logits[..(n - skip) * m.c.vocab_size],
            );
        }
        self.timings.draft += start.elapsed();
    }

    fn prediction(&self, row: usize) -> Prediction<'_> {
        let v = self.model.c.vocab_size;
        let range = row * v..(row + 1) * v;
        Prediction {
            logits: &self.logits[range.clone()],
            probabilities: &self.probabilities,
            draft_logits: if self.flash.is_some() {
                Some(&self.flash_logits[range])
            } else {
                self.draft.as_ref().map(|state| &state.logits[range])
            },
            copy_weight: self.last_lambda,
        }
    }

    fn tile(&mut self, ids: &[usize], skip: usize, visit: &mut impl FnMut(Prediction<'_>)) {
        let n = ids.len();
        let m = self.model;
        let (v, d) = (m.c.vocab_size, m.c.d_model);
        self.ids[self.pos..self.pos + n].copy_from_slice(ids);
        self.trunk(n);
        self.draft(n, skip);
        if skip < n {
            let start = Instant::now();
            m.head.mul(
                &mut self.exec,
                &self.work.h[skip * d..n * d],
                &mut self.logits[..(n - skip) * v],
            );
            self.timings.lm += start.elapsed();
        }
        for t in 0..n {
            self.pos += 1;
            let probs = if t >= skip {
                let start = Instant::now();
                let j = (t - skip) * v;
                self.probabilities.copy_from_slice(&self.logits[j..j + v]);
                crate::reductions::normalize(self.exec.kernel, &mut self.probabilities);
                self.timings.lm += start.elapsed();
                Some(self.probabilities.as_mut_slice())
            } else {
                None
            };
            let start = Instant::now();
            self.last_lambda = self.copy[0].step(
                &mut self.exec,
                &m.pointer,
                &self.work.h[t * d..(t + 1) * d],
                &self.ids[..self.pos],
                probs,
            );
            self.timings.copy += start.elapsed();
            if t >= skip {
                visit(self.prediction(t - skip));
            }
        }
    }

    fn consume(
        &mut self,
        ids: &[usize],
        all: bool,
        mut visit: impl FnMut(Prediction<'_>),
    ) -> Result<()> {
        ensure!(!ids.is_empty(), "expected at least one token");
        let c = self.model.c;
        let mut next = self.pos;
        for &id in ids {
            ensure!(
                id < c.embedding_rows,
                "token {id} is outside the embedding table"
            );
            if id == c.bos_id {
                next = 0;
            }
            next += 1;
            ensure!(next <= c.context, "document exceeds context {}", c.context);
        }
        let mut i = 0;
        while i < ids.len() {
            if ids[i] == c.bos_id {
                self.reset();
            }
            let stop = (i + TILE).min(ids.len());
            let n = ids[i + 1..stop]
                .iter()
                .position(|&id| id == c.bos_id)
                .map_or(stop - i, |p| p + 1);
            let skip = if all {
                0
            } else {
                n - usize::from(i + n == ids.len())
            };
            self.tile(&ids[i..i + n], skip, &mut visit);
            i += n;
        }
        Ok(())
    }
    /// Verify a proposal for a known pending token by evaluating two target
    /// rows together. On rejection only the pending row becomes visible.
    /// The caller can feed the corrected token as its next pending token.
    pub fn speculate(&mut self, pending: usize) -> Result<Verification> {
        self.speculate_with(pending, |_, p| argmax(p))
    }

    /// The draw is taken from the target at the absolute output counter.
    /// A greedy proposal can accelerate sampled generation without changing
    /// any seeded target draw or requiring a rejection-sampling approximation.
    pub fn speculate_with(
        &mut self,
        pending: usize,
        mut draw: impl FnMut(usize, &[f32]) -> usize,
    ) -> Result<Verification> {
        let m = self.model;
        let c = m.c;
        let (v, d) = (c.vocab_size, c.d_model);
        ensure!(
            self.flash.is_some(),
            "--spec requires a Stage 2 KoraFlash checkpoint"
        );
        ensure!(pending < c.embedding_rows, "invalid pending token");
        if pending == c.bos_id || self.pos + 1 >= c.context {
            let token = draw(0, self.step(pending)?.probabilities);
            return Ok(Verification {
                token,
                proposal: None,
                bonus: None,
            });
        }
        let start = Instant::now();
        m.emb.read(pending, &mut self.work.embedded[..d]);
        self.flash.as_mut().unwrap().propose(
            &mut self.exec,
            m,
            self.pos,
            &self.work.embedded[..d],
            &mut self.flash_logits[..v],
        );
        let proposal = argmax(&self.flash_logits[..v]);
        self.timings.draft += start.elapsed();
        if proposal == c.bos_id {
            // A proposed BOS must not rewind the target before verification.
            let token = draw(0, self.step(pending)?.probabilities);
            return Ok(Verification {
                token,
                proposal: Some(proposal),
                bonus: None,
            });
        }
        let initial = self.pos;
        self.ids[initial] = pending;
        self.ids[initial + 1] = proposal;
        self.trunk(2);
        let start = Instant::now();
        m.head.mul(
            &mut self.exec,
            &self.work.h[..2 * d],
            &mut self.logits[..2 * v],
        );
        self.timings.lm += start.elapsed();
        let mut verified = Verification {
            token: 0,
            proposal: Some(proposal),
            bonus: None,
        };
        for row in 0..2 {
            let start = Instant::now();
            self.probabilities
                .copy_from_slice(&self.logits[row * v..(row + 1) * v]);
            crate::reductions::normalize(self.exec.kernel, &mut self.probabilities);
            self.timings.lm += start.elapsed();
            let start = Instant::now();
            self.pos += 1;
            self.last_lambda = self.copy[0].step(
                &mut self.exec,
                &m.pointer,
                &self.work.h[row * d..(row + 1) * d],
                &self.ids[..self.pos],
                Some(&mut self.probabilities),
            );
            self.timings.copy += start.elapsed();
            let best = draw(row, &self.probabilities);
            if row == 0 {
                verified.token = best;
                if best != proposal {
                    break;
                }
            } else {
                verified.bonus = Some(best);
            }
        }
        // The extra Canon slot protects the three old lags. KV is append-only,
        // and neither Witness nor the flash ring observes a rejected row.
        let committed = self.pos - initial;
        let start = Instant::now();
        let flash = self.flash.as_mut().unwrap();
        flash.project(
            &mut self.exec,
            m,
            initial,
            &self.work.anchors[..committed * 5 * d],
        );
        for i in 0..committed {
            flash.commit(c, initial + i, i);
        }
        self.timings.draft += start.elapsed();
        Ok(verified)
    }

    /// Score every token and immediately visit each borrowed distribution.
    pub fn score(&mut self, ids: &[usize], visit: impl FnMut(Prediction<'_>)) -> Result<()> {
        self.consume(ids, true, visit)
    }
    /// Build the complete cache. Only the final prompt position needs an LM projection.
    pub fn prefill(&mut self, ids: &[usize]) -> Result<Prediction<'_>> {
        self.consume(ids, false, |_| {})?;
        Ok(self.prediction(0))
    }
    pub fn step(&mut self, id: usize) -> Result<Prediction<'_>> {
        self.prefill(std::slice::from_ref(&id))
    }
}

/// Independent sequences sharing a single set of matrix projections. The
/// caller reserves just the live context it needs, including all prompt rows.
pub struct BatchSession<'a> {
    inner: Session<'a>,
}
impl<'a> BatchSession<'a> {
    pub fn new(
        model: &'a Model<'a>,
        threads: usize,
        kernel: &str,
        batch: usize,
        capacity: usize,
    ) -> Result<Self> {
        ensure!(
            (2..=TILE).contains(&batch),
            "batched decode requires 2..={TILE} lanes"
        );
        Ok(Self {
            inner: Session::allocate(model, threads, kernel, false, batch, capacity)?,
        })
    }
    pub fn reset(&mut self) {
        self.inner.positions.fill(0);
        self.clear_timings();
    }
    pub fn positions(&self) -> &[usize] {
        &self.inner.positions[..self.inner.lanes]
    }
    pub fn timings(&self) -> Timings {
        self.inner.timings
    }
    pub fn clear_timings(&mut self) {
        self.inner.timings = Timings::default();
    }
    pub fn logits(&self) -> &[f32] {
        &self.inner.logits[..self.inner.probabilities.len()]
    }

    /// The output has shape [lanes, vocab]. In prompt-only steps the
    /// history is updated without materializing unused vocabulary scores.
    pub fn advance(&mut self, ids: &[usize], score: bool) -> Result<&[f32]> {
        let s = &mut self.inner;
        let m = s.model;
        let c = m.c;
        let (n, d, v) = (s.lanes, c.d_model, c.vocab_size);
        ensure!(ids.len() == n, "expected one ID per lane");
        for (lane, &id) in ids.iter().enumerate() {
            ensure!(id < c.embedding_rows, "invalid input ID at lane {lane}");
            ensure!(
                id == c.bos_id || s.positions[lane] < s.capacity,
                "context overflow at lane {lane}"
            );
        }
        for (i, &id) in ids.iter().enumerate() {
            if id == c.bos_id {
                s.positions[i] = 0;
            }
            s.ids[i * s.capacity + s.positions[i]] = id;
        }
        s.trunk(n);
        if score {
            let start = Instant::now();
            let logits = &mut s.logits[..n * v];
            m.head.mul(&mut s.exec, &s.work.h[..n * d], logits);
            s.probabilities.copy_from_slice(logits);
            s.exec
                .pool
                .chunks(&mut s.probabilities, v, &mut [], true, |_, p, _| {
                    crate::reductions::normalize(s.exec.kernel, p);
                });
            s.timings.lm += start.elapsed();
        }
        let start = Instant::now();
        for (i, p) in s.probabilities.chunks_exact_mut(v).enumerate() {
            let base = i * s.capacity;
            s.positions[i] += 1;
            s.copy[i].step(
                &mut s.exec,
                &m.pointer,
                &s.work.h[i * d..(i + 1) * d],
                &s.ids[base..base + s.positions[i]],
                score.then_some(p),
            );
        }
        s.timings.copy += start.elapsed();
        Ok(if score { &s.probabilities } else { &[] })
    }
}
