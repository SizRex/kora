//! Stage 2 KoraFlash masked proposal. History contains only committed
//! pre-route anchors. No target state for the pending token is read here.
use crate::TILE;
use crate::format::Topology;
use crate::math::{Executor, axpy, dot, norm, softmax};
use crate::transformer::rotate;
use crate::weights::{Flash, Model};

const HISTORY: usize = 256;

pub(crate) struct FlashState {
    history: Vec<f32>,
    projected: Vec<f32>,
    cache_rows: Vec<f32>,
    mask: Vec<f32>,
    mask_query: Vec<f32>,
    mask_kv: Vec<f32>,
    input: Vec<f32>,
    q: Vec<f32>,
    both: Vec<f32>,
    context: Vec<f32>,
    mid: Vec<f32>,
    out: Vec<f32>,
    scores: [f32; HISTORY + 2],
}

impl FlashState {
    pub fn new(c: &Topology, flash: &Flash<'_>, exec: &mut Executor) -> Self {
        let d = c.d_model;
        let mut mask = flash.mask.to_vec();
        norm(&mut mask, &[]);
        axpy(&mut mask, &flash.slots[d..2 * d], 1.);
        // Mask projections never see the pending token. Cache them before
        // applying the query-position-dependent rotary transform.
        let mut z = mask.clone();
        norm(&mut z, flash.core.pre);
        let mut mask_query = vec![0.; d];
        let mut mask_kv = vec![0.; 2 * c.kv()];
        flash.core.q.mul(exec, &z, &mut mask_query);
        for q in mask_query.chunks_exact_mut(c.head()) {
            norm(q, flash.core.qn);
        }
        flash.core.kv.mul(exec, &z, &mut mask_kv);
        Self {
            history: vec![0.; HISTORY * 2 * c.kv()],
            projected: vec![0.; TILE * d],
            cache_rows: vec![0.; TILE * 2 * c.kv()],
            mask,
            mask_query,
            mask_kv,
            input: vec![0.; d],
            q: vec![0.; d],
            both: vec![0.; 4 * c.kv()],
            context: vec![0.; d],
            mid: vec![0.; 2 * d],
            out: vec![0.; d],
            scores: [0.; HISTORY + 2],
        }
    }

    /// The two island keys are both visible to the masked query. The output
    /// of the other query cannot affect it in a one-layer transformer.
    pub fn propose(
        &mut self,
        exec: &mut Executor,
        m: &Model<'_>,
        position: usize,
        embedding: &[f32],
        logits: &mut [f32],
    ) {
        let f = m.flash.as_ref().unwrap();
        let c = m.c;
        let (d, k, h) = (c.d_model, c.kv(), c.head());
        let b = &f.core;
        let known = &mut self.input;
        known.copy_from_slice(embedding);
        norm(known, &[]);
        axpy(known, &f.slots[..d], 1.);
        norm(known, b.pre);
        self.q.copy_from_slice(&self.mask_query);
        b.kv.mul(exec, &self.input, &mut self.both[..2 * k]);
        self.both[2 * k..].copy_from_slice(&self.mask_kv);
        for (i, row) in self.both.chunks_exact_mut(2 * k).enumerate() {
            let at = (position + i) * (h / 4);
            let rope = &m.rope[at..at + h / 4];
            for key in row[..k].chunks_exact_mut(h) {
                norm(key, b.kn);
                rotate(key, rope);
            }
        }
        let start = position.saturating_sub(HISTORY);
        let len = position - start;
        let at = (position + 1) * (h / 4);
        let rope = &m.rope[at..at + h / 4];
        let scale = (h as f32).sqrt().recip();
        let history = &self.history;
        let both = &self.both;
        let row = |j: usize| {
            let (src, i) = if j < len {
                (history, (start + j) % HISTORY)
            } else {
                (both, j - len)
            };
            &src[i * 2 * k..(i + 1) * 2 * k]
        };
        let scores = &mut self.scores[..len + 2];
        for (head, (q, y)) in self
            .q
            .chunks_exact_mut(h)
            .zip(self.context.chunks_exact_mut(h))
            .enumerate()
        {
            rotate(q, rope);
            let off = head / (c.n_heads / c.n_kv_heads) * h;
            for (j, u) in scores.iter_mut().enumerate() {
                *u = dot(q, &row(j)[off..off + h]) * scale;
            }
            softmax(scores);
            y.fill(0.);
            for (j, &prob) in scores.iter().enumerate() {
                axpy(y, &row(j)[k + off..k + off + h], prob);
            }
        }
        b.out.mul(exec, &self.context, &mut self.out);
        axpy(&mut self.out, &self.mask, 1.);
        self.q.copy_from_slice(&self.out);
        norm(&mut self.q, b.post);
        b.up.mul(exec, &self.q, &mut self.mid);
        for z in &mut self.mid {
            *z = z.max(0.).powi(2);
        }
        b.down.mul(exec, &self.mid, &mut self.q);
        axpy(&mut self.out, &self.q, 1.);
        norm(&mut self.out, f.final_gain);
        m.head.mul(exec, &self.out, logits);
    }

    /// Project the five detached anchors for each newly committed target row.
    pub fn project(&mut self, exec: &mut Executor, m: &Model<'_>, pos: usize, anchors: &[f32]) {
        let c = m.c;
        let (d, k, h) = (c.d_model, c.kv(), c.head());
        let f = m.flash.as_ref().unwrap();
        let n = anchors.len() / (5 * d);
        let z = &mut self.projected[..n * d];
        f.fuse.mul(exec, anchors, z);
        for r in z.chunks_exact_mut(d) {
            norm(r, &[]);
        }
        let kv = &mut self.cache_rows[..n * 2 * k];
        f.core.kv.mul(exec, z, kv);
        for (t, row) in kv.chunks_exact_mut(2 * k).enumerate() {
            let at = (pos + t) * (h / 4);
            for key in row[..k].chunks_exact_mut(h) {
                norm(key, f.core.kn);
                rotate(key, &m.rope[at..at + h / 4]);
            }
        }
    }

    pub fn commit(&mut self, c: &Topology, pos: usize, row: usize) {
        let width = 2 * c.kv();
        let offset = (pos % HISTORY) * width;
        self.history[offset..offset + width]
            .copy_from_slice(&self.cache_rows[row * width..(row + 1) * width]);
    }
}
