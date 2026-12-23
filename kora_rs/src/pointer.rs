use crate::block::Tile;
use crate::cache::{Cache, Row};
use crate::format::Image;
use crate::guard::Bayes;
use crate::math::{Matrix, add_scaled, argmax, dot, norm, sigmoid, softmax};

struct Head<'a> {
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    scale: f32,
}
struct Projected {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}
pub struct CopyDoc<'a> {
    heads: Vec<Head<'a>>,
    beta1: f32,
    beta2: f32,
    witness: Option<(f32, f32)>,
    confidence: Option<f32>,
    gate: Matrix<'a>,
    bias: f32,
    dual: Option<(f32, Matrix<'a>, Vec<f32>)>,
}
#[derive(Default, Debug)]
pub struct Pointer {
    pub alpha: Vec<f32>,
    pub gate: f32,
    pub enabled: bool,
    pub confidence: Option<f32>,
    pub lift: f32,
}

impl<'a> CopyDoc<'a> {
    pub fn new(image: &'a Image) -> Self {
        let c = image.config();
        let heads = (0..c.pointer_heads())
            .map(|i| {
                let b = if i == 0 { "" } else { "_b" };
                let w = |name: &str| image.matrix(&format!("pointer.{name}{b}.weight"));
                let vec = |name: &str| image.vec(&format!("pointer.{name}{b}.weight"));
                Head {
                    q: w("q"),
                    k: w("k"),
                    v: w("v"),
                    qn: vec("qn"),
                    kn: vec("kn"),
                    scale: image
                        .scalar(&format!("pointer.log_scale{b}"))
                        .clamp(0.125f32.ln(), 4f32.ln())
                        .exp()
                        / 8.,
                }
            })
            .collect();
        Self {
            heads,
            beta1: image.scalar("pointer.beta1"),
            beta2: image.scalar("pointer.beta2"),
            gate: image.matrix("pointer.gate.weight"),
            bias: image.scalar("pointer.gate.bias"),
            witness: c.witness.then(|| {
                (
                    image.scalar("pointer.witness.credit"),
                    image.scalar("pointer.witness.trust"),
                )
            }),
            confidence: c
                .confidence_guard
                .then(|| image.scalar("pointer.confidence")),
            dual: (c.copydoc == "dual").then(|| {
                let r = image.scalar("pointer.recency");
                (
                    r.max(0.) + (-r.abs()).exp().ln_1p(),
                    image.matrix("pointer.mixer.weight"),
                    image.vec("pointer.mixer.bias"),
                )
            }),
        }
    }

    pub fn forward(&self, h: &[f32], tile: &mut Tile<'_>) -> Vec<Pointer> {
        let projected: Vec<_> = self
            .heads
            .iter()
            .map(|w| Projected {
                q: norm(&w.q.project(h), &w.qn),
                k: norm(&w.k.project(h), &w.kn),
                v: w.v.project(h),
            })
            .collect();
        let mut result = Vec::with_capacity(tile.rows.len());
        for (i, (row, x)) in tile.rows.iter().zip(h.chunks_exact(tile.cfg.d)).enumerate() {
            let cache = &mut tile.caches[row.lane];
            debug_assert_eq!(cache.pointer.len(), row.pos * 128 * self.heads.len());
            for p in &projected {
                cache.pointer.extend_from_slice(&p.k[i * 64..i * 64 + 64]);
                cache.pointer.extend_from_slice(&p.v[i * 64..i * 64 + 64]);
            }
            result.push(self.attend(cache, *row, x, &projected, i));
        }
        result
    }

    fn attend(
        &self,
        cache: &mut Cache,
        row: Row,
        h: &[f32],
        proj: &[Projected],
        r: usize,
    ) -> Pointer {
        let n = row.pos + 1;
        let mut alpha = vec![f32::NEG_INFINITY; n];
        let mut other = self.dual.as_ref().map(|_| vec![f32::NEG_INFINITY; n]);
        let stride = self.heads.len() * 128;
        let mut confirmed = Vec::new();
        let mut legal = 0usize;
        let ids = &cache.ids[..n];
        let q = &proj[0].q[r * 64..r * 64 + 64];
        for s in row.start.max(1)..n {
            if ids[s] == 0 || row.id == 0 {
                continue;
            }
            legal += 1;
            let same = ids[s - 1] != 0 && ids[s - 1] == row.id;
            let two = same && s >= 2 && ids[row.pos - 1] == ids[s - 2];
            if same && s >= 2 {
                confirmed.push(s);
            }
            let k = (s - 1) * stride;
            alpha[s] = dot(q, &cache.pointer[k..k + 64]) * self.heads[0].scale
                + if same { self.beta1 } else { 0. }
                + if two { self.beta2 } else { 0. };
            if let (Some(b), Some((decay, _, _))) = (&mut other, &self.dual) {
                b[s] = dot(
                    &proj[1].q[r * 64..r * 64 + 64],
                    &cache.pointer[k + 128..k + 192],
                ) * self.heads[1].scale
                    - decay * ((row.pos - s) as f32).ln_1p();
            }
        }
        let mut lift = 0.;
        let mut extra = 0.;
        if let Some((credit, trust)) = self.witness {
            let mut raw = alpha.clone();
            softmax(&mut raw);
            let count = legal.saturating_sub(1) as f32;
            let mut matches = 0.;
            for &s in &confirmed {
                let ratio = count * cache.alignment[s - 1];
                alpha[s] += credit * (ratio.ln_1p() - std::f32::consts::LN_2).min(3.);
                matches += ratio;
            }
            lift = (matches.ln_1p() - (confirmed.len() as f32).ln_1p()).clamp(-3., 3.);
            extra = trust * lift;
            let prev = std::mem::replace(&mut cache.alignment, raw);
            if row.trial {
                cache.saved_alignment = Some(prev);
            }
        }
        let read = |score: &mut [f32], head: usize| {
            let peak = if legal == 0 {
                0.
            } else {
                score.iter().copied().fold(f32::NEG_INFINITY, f32::max)
            };
            softmax(score);
            let mut ctx = [0.; 64];
            for (s, &a) in score.iter().enumerate().skip(row.start) {
                let v = s * stride + head * 128 + 64;
                add_scaled(&mut ctx, &cache.pointer[v..v + 64], a);
            }
            (ctx, peak)
        };
        let (mut ctx, mut peak) = read(&mut alpha, 0);
        let mut cat = Vec::with_capacity(h.len() + 130);
        cat.extend_from_slice(h);
        if let (Some(b), Some((_, mixer, bias))) = (&mut other, &self.dual) {
            let (cb, pb) = read(b, 1);
            cat.extend_from_slice(&ctx);
            cat.extend_from_slice(&cb);
            cat.extend([peak, pb]);
            let mut mix = mixer.project(&cat);
            add_scaled(&mut mix, bias, 1.);
            softmax(&mut mix);
            for (a, &b) in alpha.iter_mut().zip(b.iter()) {
                *a = mix[0] * *a + mix[1] * b;
            }
            for (a, b) in ctx.iter_mut().zip(cb) {
                *a = mix[0] * *a + mix[1] * b;
            }
            peak = mix[0] * peak + mix[1] * pb;
            extra *= mix[0];
            cat.truncate(h.len());
        }
        cat.extend_from_slice(&ctx);
        cat.push(peak);
        let gate = self.gate.row_dot(0, &cat) + self.bias + extra;
        Pointer {
            alpha,
            gate,
            enabled: legal > 0,
            confidence: self.confidence,
            lift,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Prediction {
    pub next: u32,
    pub original_gate: f32,
    pub lambda: f32,
    pub log_base: f32,
    pub log_kora: f32,
}

impl Prediction {
    pub fn observe(&self, guard: &mut Bayes) {
        guard.observe(self.original_gate, self.log_base, self.log_kora);
    }
}

/// Convert LM logits in place to the distribution used for greedy decoding.
/// Evidence is for the original unadapted model and a single observed ID.
/// The teacher label is optional; generation observes its own choice next step.
pub fn predict(
    logits: &mut [f32],
    pointer: Option<&Pointer>,
    src: &[u32],
    guard: Option<&Bayes>,
    echo: f32,
    teacher: Option<u32>,
    log_output: bool,
) -> Prediction {
    let Some(p) = pointer else {
        return Prediction {
            next: argmax(logits) as u32,
            ..Default::default()
        };
    };
    softmax(logits);
    let mut gate = p.gate;
    if let Some(confidence) = p.confidence {
        let log_max = logits
            .iter()
            .copied()
            .fold(0., f32::max)
            .max(1e-30)
            .ln()
            .clamp(-12., 0.);
        gate += confidence * ((log_max + 3.) / 3.);
    }
    let g = if p.enabled { sigmoid(gate) } else { 0. };
    let lambda = guard.map_or(g, |b| b.predict(g)) * echo;
    let base = guard.map(|_| logits.to_vec());
    for x in &mut *logits {
        *x *= 1. - lambda;
    }
    for (&id, &a) in src.iter().zip(&p.alpha) {
        logits[id as usize] += lambda * a;
    }
    let next = argmax(logits) as u32;
    let mut pred = Prediction {
        next,
        original_gate: g,
        lambda,
        ..Default::default()
    };
    if let Some(base) = base {
        let target = teacher.unwrap_or(next);
        let raw = base[target as usize];
        let mut mix = raw * (1. - g);
        for (&id, &a) in src.iter().zip(&p.alpha) {
            if id == target {
                mix += g * a;
            }
        }
        pred.log_base = raw.max(f32::MIN_POSITIVE).ln();
        pred.log_kora = mix.max(f32::MIN_POSITIVE).ln();
    }
    if log_output {
        for x in logits {
            *x = x.max(f32::MIN_POSITIVE).ln();
        }
    }
    pred
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_sources_and_empty_pointer() {
        let mut p = Pointer {
            alpha: vec![0.1, 0.2, 0.7],
            gate: 0.,
            enabled: true,
            ..Default::default()
        };
        let mut logits = [0.; 4];
        let pred = predict(&mut logits, Some(&p), &[1, 2, 2], None, 1., None, false);
        assert_eq!(pred.next, 2);
        assert!((logits[2] - 0.575).abs() < 1e-6);
        p.enabled = false;
        let mut logits = [0.; 4];
        assert_eq!(
            predict(&mut logits, Some(&p), &[1, 2, 2], None, 1., None, false).lambda,
            0.
        );
        assert_eq!(logits, [0.25; 4]);
    }
}
