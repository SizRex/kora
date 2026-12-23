use crate::cache::{Cache, Row};
use crate::format::{Config, Image};
use crate::math::{Matrix, add_scaled, dot, norm, norm_into, rms, sigmoid, softmax};

use rayon::prelude::*;

pub struct Rope {
    table: Vec<f32>,
    dim: usize,
}

impl Rope {
    pub fn new(c: &Config) -> Self {
        let dim = c.head();
        let mut table = vec![0.; dim * c.context];
        for i in 0..dim / 2 {
            let f = c.theta.powf(-((i * 2) as f32) / dim as f32);
            for (p, row) in table.chunks_exact_mut(dim).enumerate() {
                let (s, co) = (p as f32 * f).sin_cos();
                row[i] = co;
                row[i + dim / 2] = s;
            }
        }
        Self { table, dim }
    }

    fn rotate(&self, row: &mut [f32], w: &[f32], pos: usize) {
        let rope = &self.table[pos * self.dim..(pos + 1) * self.dim];
        let n = self.dim / 2;
        for head in row.chunks_exact_mut(self.dim) {
            let inv = rms(head).recip();
            for j in 0..n {
                let a = (head[j] * inv) * w[j];
                let b = (head[j + n] * inv) * w[j + n];
                head[j] = a * rope[j] - b * rope[j + n];
                head[j + n] = b * rope[j] + a * rope[j + n];
            }
        }
    }
}

pub struct Depth {
    query: Vec<f32>,
    identity: f32,
    mix: Vec<f32>,
}
impl Depth {
    pub fn new(image: &Image, i: usize) -> Self {
        Self {
            query: image.vec(&format!("depth.{i}.query")),
            identity: image.scalar(&format!("depth.{i}.identity_logit")),
            mix: image
                .vec(&format!("depth.{i}.value_logits"))
                .into_iter()
                .map(sigmoid)
                .collect(),
        }
    }
    pub fn route(&self, h: &mut [f32], checkpoints: &[Vec<f32>]) {
        let d = self.query.len();
        let mut weights = vec![0.; 1 + checkpoints.len()];
        let mut read = vec![0.; d];
        for (r, x) in h.chunks_exact_mut(d).enumerate() {
            weights[0] = self.identity + (checkpoints.len() as f32).ln();
            for (score, anchor) in weights[1..].iter_mut().zip(checkpoints) {
                *score = dot(&anchor[r * d..(r + 1) * d], &self.query);
            }
            softmax(&mut weights);
            let scale = rms(x);
            read.fill(0.);
            for (&w, anchor) in weights[1..].iter().zip(checkpoints) {
                add_scaled(&mut read, &anchor[r * d..(r + 1) * d], w);
            }
            for (v, &old) in x.iter_mut().zip(&read) {
                *v = *v * weights[0] + old * scale;
            }
        }
    }
}

pub struct Block<'a> {
    pre: Vec<f32>,
    post: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    q: Matrix<'a>,
    kv: Matrix<'a>,
    out: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
    pub route: Option<Depth>,
    index: Option<usize>,
}

pub struct Tile<'a> {
    pub cfg: &'a Config,
    pub rope: &'a Rope,
    pub rows: &'a [Row],
    pub caches: &'a mut [Cache],
}

impl<'a> Block<'a> {
    pub fn new(image: &'a Image, index: Option<usize>) -> Self {
        let p = index.map_or_else(|| "mtp.block".to_string(), |i| format!("layers.{i}"));
        let v = |name: &str| image.vec(&format!("{p}.{name}.weight"));
        let m = |name: &str| image.matrix(&format!("{p}.{name}.weight"));
        let route = index
            .filter(|&i| i > 0 && image.config().depth_route)
            .map(|i| Depth::new(image, i));
        Self {
            pre: v("pre"),
            post: v("post"),
            qn: v("qn"),
            kn: v("kn"),
            q: m("q"),
            kv: m("kv"),
            out: m("out"),
            up: m("up"),
            down: m("down"),
            route,
            index,
        }
    }

    pub fn forward(&self, h: &mut [f32], tile: &mut Tile<'_>, v0: &mut Vec<f32>, kv_only: bool) {
        let c = tile.cfg;
        let (d, head, width) = (c.d, c.head(), c.width());
        let z = norm(h, &self.pre);
        let mut kv = self.kv.project(&z);
        let mut q = if kv_only { vec![] } else { self.q.project(&z) };
        let mut att = vec![0.; q.len()];
        for (i, (row, pair)) in tile
            .rows
            .iter()
            .zip(kv.chunks_exact_mut(2 * width))
            .enumerate()
        {
            let (k, v) = pair.split_at_mut(width);
            tile.rope.rotate(k, &self.kn, row.rel());
            if self.index == Some(0) && c.depth_route {
                v0.extend_from_slice(v);
            } else if let Some(r) = &self.route {
                for (j, a) in v.iter_mut().enumerate() {
                    let mix = r.mix[j / head];
                    let b = v0[i * width + j];
                    // torch.lerp switches endpoint for |mix| >= 0.5.
                    *a = if mix < 0.5 {
                        (b - *a).mul_add(mix, *a)
                    } else {
                        (b - *a).mul_add(mix - 1., b)
                    };
                }
            }
            let cache = &mut tile.caches[row.lane];
            let past = match self.index {
                Some(idx) => &mut cache.layers[idx],
                None => &mut cache.draft,
            };
            debug_assert_eq!(past.len(), row.pos * 2 * width);
            past.extend_from_slice(pair);
            if kv_only {
                continue;
            }
            let query = &mut q[i * d..(i + 1) * d];
            tile.rope.rotate(query, &self.qn, row.rel());
        }
        if kv_only {
            return;
        }

        // All K/V rows are present now, so attention can run in parallel.
        // Slice at the query's *own* position to hide future rows in the tile.
        let scale = (head as f32).sqrt().recip();
        let attend = |scores: &mut Vec<f32>, (i, out): (usize, &mut [f32])| {
            let row = tile.rows[i / c.heads];
            let kv = match self.index {
                Some(idx) => &tile.caches[row.lane].layers[idx],
                None => &tile.caches[row.lane].draft,
            };
            let keys = &kv[row.start * 2 * width..(row.pos + 1) * 2 * width];
            let qh = &q[i * head..(i + 1) * head];
            let off = ((i % c.heads) / (c.heads / c.kv)) * head;
            scores.resize(row.rel() + 1, 0.);
            for (score, src) in scores.iter_mut().zip(keys.chunks_exact(2 * width)) {
                *score = dot(qh, &src[off..off + head]) * scale;
            }
            softmax(scores);
            for (&weight, src) in scores.iter().zip(keys.chunks_exact(2 * width)) {
                add_scaled(out, &src[width + off..width + off + head], weight);
            }
        };
        if tile.rows.iter().map(|r| r.rel() + 1).sum::<usize>() * c.d >= 100_000
            && rayon::current_num_threads() > 1
        {
            att.par_chunks_exact_mut(head)
                .enumerate()
                .for_each_init(Vec::new, attend);
        } else {
            let mut scores = Vec::new();
            for entry in att.chunks_exact_mut(head).enumerate() {
                attend(&mut scores, entry);
            }
        }
        add_scaled(h, &self.out.project(&att), 1.);
        let z = norm(h, &self.post);
        let mut gate = vec![0.; c.ff * tile.rows.len()];
        let up = self.up.project(&z);
        let swiglu = |(out, src): (&mut [f32], &[f32])| {
            for j in 0..c.ff {
                out[j] = (src[j] * sigmoid(src[j])) * src[j + c.ff];
            }
        };
        if gate.len() >= 16000 && rayon::current_num_threads() > 1 {
            gate.par_chunks_exact_mut(c.ff)
                .zip(up.par_chunks_exact(2 * c.ff))
                .for_each(swiglu);
        } else {
            gate.chunks_exact_mut(c.ff)
                .zip(up.chunks_exact(2 * c.ff))
                .for_each(swiglu);
        }
        add_scaled(h, &self.down.project(&gate), 1.);
    }
}

pub struct Mtp<'a> {
    hn: Vec<f32>,
    en: Vec<f32>,
    final_norm: Vec<f32>,
    fuse: Matrix<'a>,
    block: Block<'a>,
}
impl<'a> Mtp<'a> {
    pub fn new(image: &'a Image) -> Self {
        Self {
            hn: image.vec("mtp.hn.weight"),
            en: image.vec("mtp.en.weight"),
            final_norm: image.vec("mtp.final.weight"),
            fuse: image.matrix("mtp.fuse.weight"),
            block: Block::new(image, None),
        }
    }
    pub fn advance(
        &self,
        tile: &mut Tile<'_>,
        emb: Matrix<'_>,
        previous: &[f32],
        predict: bool,
    ) -> Vec<f32> {
        let d = tile.cfg.d;
        let mut fused = vec![0.; tile.rows.len() * 2 * d];
        let mut e = vec![0.; d];
        for ((row, prior), dst) in tile
            .rows
            .iter()
            .zip(previous.chunks_exact(d))
            .zip(fused.chunks_exact_mut(2 * d))
        {
            if row.id != 0 {
                norm_into(prior, &self.hn, &mut dst[..d]);
            }
            emb.read(row.id as usize, &mut e);
            norm_into(&e, &self.en, &mut dst[d..]);
        }
        let mut h = self.fuse.project(&fused);
        self.block.forward(&mut h, tile, &mut vec![], !predict);
        if predict {
            emb.project(&norm(&h, &self.final_norm))
        } else {
            vec![]
        }
    }
}
