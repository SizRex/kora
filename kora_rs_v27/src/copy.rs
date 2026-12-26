//! Two specialists use the key at s-1 and the token and value at s. The only
//! recurrent Witness state is the previous *unmodified* alignment of each head.
use crate::format::{Loader, Topology};
use crate::math::{Executor, Matrix, axpy, dot, norm, sigmoid, softmax};
use crate::weights::Gate;
use anyhow::Result;

pub(crate) struct Pointer<'a> {
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    qn: &'a [f32],
    kn: &'a [f32],
    scale: [f32; 2],
    beta1: &'a [f32],
    beta2: &'a [f32],
    credit: [f32; 2],
    trust: [f32; 2],
    gate: Gate<'a>,
    control: Matrix<'a>,
    bias: &'a [f32],
    compare: &'a [f32],
    sharp: &'a [f32],
    self_bias: f32,
    guard: f32,
}

impl<'a> Pointer<'a> {
    pub fn load(l: &mut Loader<'a>, c: &Topology) -> Result<Self> {
        let d = c.d_model;
        let s = l.floats("pointer.log_scale", &[2])?;
        Ok(Self {
            q: l.matrix("pointer.q.weight", &[64, d])?,
            k: l.matrix("pointer.k.weight", &[64, d])?,
            v: l.matrix("pointer.v.weight", &[64, d])?,
            qn: l.floats("pointer.qn_w", &[2, 32])?,
            kn: l.floats("pointer.kn_w", &[2, 32])?,
            scale: std::array::from_fn(|i| {
                s[i].clamp(0.125f32.ln(), 4f32.ln()).exp() / 32f32.sqrt()
            }),
            beta1: l.floats("pointer.beta1", &[2])?,
            beta2: l.floats("pointer.beta2", &[2])?,
            credit: [
                l.scalar("pointer.witness.0.credit")?,
                l.scalar("pointer.witness.1.credit")?,
            ],
            trust: [
                l.scalar("pointer.witness.0.trust")?,
                l.scalar("pointer.witness.1.trust")?,
            ],
            gate: Gate::load(l, "pointer.gate", d + 65)?,
            control: l.matrix("pointer.head_ctrl.weight", &[4, d])?,
            bias: l.floats("pointer.head_ctrl.bias", &[4])?,
            compare: l.floats("pointer.u_cmp", &[3])?,
            sharp: l.floats("pointer.w_sharp", &[2])?,
            self_bias: 2. * l.scalar("pointer.self_bias_1")?.tanh(),
            guard: l.scalar("pointer.confidence")?,
        })
    }
}

pub(crate) struct CopyState {
    k: Vec<f32>,
    v: Vec<f32>,
    alignment: [Vec<f32>; 2],
    alpha: [Vec<f32>; 2],
    scratch: Vec<f32>,
    log_dist: Vec<f32>,
}

impl CopyState {
    pub fn new(capacity: usize) -> Self {
        let make = || vec![0.; capacity];
        Self {
            k: vec![0.; capacity * 64],
            v: vec![0.; capacity * 64],
            alignment: [make(), make()],
            alpha: [make(), make()],
            scratch: make(),
            log_dist: (0..capacity).map(|p| (p as f32).ln_1p()).collect(),
        }
    }

    /// The caller passes only the live document prefix. A BOS rewinds ids to
    /// position zero, so even a key or value beyond the live range is unreachable.
    pub fn step(
        &mut self,
        exec: &mut Executor,
        w: &Pointer<'_>,
        h: &[f32],
        ids: &[usize],
        probs: Option<&mut [f32]>,
    ) -> f32 {
        let p = ids.len() - 1;
        let key = &mut self.k[p * 64..(p + 1) * 64];
        w.k.mul(exec, h, key);
        w.v.mul(exec, h, &mut self.v[p * 64..(p + 1) * 64]);
        for head in 0..2 {
            norm(
                &mut key[head * 32..(head + 1) * 32],
                &w.kn[head * 32..(head + 1) * 32],
            );
        }
        if p == 0 {
            self.alignment[0][0] = 0.;
            self.alignment[1][0] = 0.;
            return 0.;
        }
        let mut q = [0.; 64];
        let mut ctrl = [0.; 4];
        w.q.mul(exec, h, &mut q);
        w.control.mul(exec, h, &mut ctrl);
        axpy(&mut ctrl, w.bias, 1.);
        let rec = [2. * ctrl[1].tanh(), 2. * ctrl[2].tanh()];
        let at_self = [2. * ctrl[3].tanh(), w.self_bias];
        let mut context = [0.; 64];
        let mut peaks = [0.; 2];
        let mut sharp = [0.; 2];
        let mut lift = [0.; 2];
        for a in 0..2 {
            let start = a * 32;
            let query = &mut q[start..start + 32];
            norm(query, &w.qn[start..start + 32]);
            let weights = &mut self.alpha[a][..p];
            let raw = &mut self.scratch[..p];
            // Source index zero has no legal predecessor, even in a window
            // that starts mid-document. Every other source up to p is legal.
            for j in 1..=p {
                let key_start = (j - 1) * 64 + start;
                let mut sc = dot(query, &self.k[key_start..key_start + 32]) * w.scale[a];
                if ids[p] == ids[j - 1] {
                    sc += w.beta1[a];
                    if j >= 2 && ids[p - 1] == ids[j - 2] {
                        sc += w.beta2[a];
                    }
                }
                sc += rec[a] * self.log_dist[p - j];
                if j == p {
                    sc += at_self[a];
                }
                weights[j - 1] = sc;
            }
            raw.copy_from_slice(weights);
            softmax(raw);
            let previous = &mut self.alignment[a];
            if probs.is_none() {
                previous[1..=p].copy_from_slice(raw);
                continue;
            }
            let mut hits = 0.0f32;
            let mut mass = 0.0f32;
            for j in 2..=p {
                if ids[p] == ids[j - 1] {
                    let ratio = (p - 1) as f32 * previous[j - 1];
                    let local = (ratio.ln_1p() - std::f32::consts::LN_2).min(3.);
                    weights[j - 1] += w.credit[a] * local;
                    mass += ratio;
                    hits += 1.;
                }
            }
            previous[1..=p].copy_from_slice(raw);
            lift[a] = (mass.ln_1p() - hits.ln_1p()).clamp(-3., 3.);
            peaks[a] = softmax(weights);
            sharp[a] = weights.iter().copied().fold(1e-6, f32::max).ln();
            for (j, &prob) in weights.iter().enumerate() {
                let v_start = (j + 1) * 64 + start;
                axpy(
                    &mut context[start..start + 32],
                    &self.v[v_start..v_start + 32],
                    prob,
                );
            }
        }
        let Some(probs) = probs else {
            return 0.;
        };
        let pi = sigmoid(
            ctrl[0]
                + w.compare[0] * (peaks[0] - peaks[1])
                + w.compare[1] * (sharp[0] - sharp[1])
                + w.compare[2] * (lift[0] - lift[1]),
        );
        let peak_mix = pi * peaks[0] + (1. - pi) * peaks[1];
        let (wh, wc) = w.gate.w.split_at(h.len());
        let gate = dot(h, wh)
            + dot(&context, &wc[..64])
            + wc[64] * peak_mix
            + w.gate.bias
            + pi * (w.trust[0] * lift[0])
            + (1. - pi) * (w.trust[1] * lift[1])
            + w.sharp[0] * sharp[0]
            + w.sharp[1] * sharp[1];
        let log_max = crate::reductions::maximum(probs)
            .max(1e-30)
            .ln()
            .clamp(-12., 0.);
        let lambda = sigmoid(gate + w.guard * ((log_max + 3.) / 3.));
        for v in &mut *probs {
            *v *= 1. - lambda;
        }
        for (i, &id) in ids[1..].iter().enumerate() {
            probs[id] += lambda * (pi * self.alpha[0][i] + (1. - pi) * self.alpha[1][i]);
        }
        lambda
    }
}
