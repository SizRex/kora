//! Causal GQA, two-stream residual branches and sparse feed-forward dispatch.
use crate::TILE;
use crate::format::Topology;
use crate::math::{Executor, Matrix, axpy, dot, norm, sigmoid, softmax};
use crate::weights::{Branch, Core, Experts, Layer, Model};

pub(crate) struct LayerCache {
    pub kv: Vec<f32>,
    pub canon: [Vec<f32>; 2],
}
impl LayerCache {
    pub fn new(c: &Topology, lanes: usize, capacity: usize, speculative: bool) -> Self {
        let slots = 3 + usize::from(speculative);
        Self {
            kv: vec![0.; 2 * c.kv() * capacity * lanes],
            canon: std::array::from_fn(|_| vec![0.; slots * c.d_model * lanes]),
        }
    }
}

/// Consecutive rows from one document, or one row from each independent lane.
#[derive(Clone, Copy)]
pub(crate) enum Layout<'a> {
    Sequence(usize),
    Batch {
        positions: &'a [usize],
        capacity: usize,
    },
}

impl Layout<'_> {
    #[inline]
    pub fn location(self, i: usize) -> (usize, usize) {
        match self {
            Self::Sequence(p) => (0, p + i),
            Self::Batch {
                positions,
                capacity,
            } => (i * capacity, positions[i]),
        }
    }

    pub fn convolve(
        self,
        branch: &Branch<'_>,
        rings: &mut [f32],
        gain: &[f32],
        x: &mut [f32],
        out: &mut [f32],
    ) {
        match self {
            Self::Sequence(p) => canon(branch, rings, p, gain, x, out),
            Self::Batch { positions, .. } => {
                let d = branch.hc.cols() / 2;
                for (i, &p) in positions.iter().enumerate() {
                    let range = i * d..(i + 1) * d;
                    canon(
                        branch,
                        &mut rings[i * 3 * d..(i + 1) * 3 * d],
                        p,
                        gain,
                        &mut x[range.clone()],
                        &mut out[range],
                    );
                }
            }
        }
    }
}

pub(crate) struct Highway {
    normalized: Vec<f32>,
    controls: Vec<f32>,
}
impl Highway {
    pub fn new(c: &Topology) -> Self {
        Self {
            normalized: vec![0.; TILE * 2 * c.d_model],
            controls: vec![0.; TILE * 4],
        }
    }

    pub fn read(
        &mut self,
        exec: &mut Executor,
        branch: &Branch<'_>,
        streams: &[f32],
        out: &mut [f32],
    ) {
        let d = branch.hc.cols() / 2;
        let normalized = &mut self.normalized[..streams.len()];
        normalized.copy_from_slice(streams);
        for row in normalized.chunks_exact_mut(2 * d) {
            norm(row, &[]);
        }
        branch
            .hc
            .mul(exec, normalized, &mut self.controls[..4 * (out.len() / d)]);
        for ((pair, y), g) in streams
            .chunks_exact(2 * d)
            .zip(out.chunks_exact_mut(d))
            .zip(self.controls.as_chunks_mut::<4>().0.iter_mut())
        {
            let (x0, x1) = pair.split_at(d);
            let a = sigmoid(g[1]);
            g[0] = sigmoid(g[0] + 3.);
            g[2] = 2. * sigmoid(g[2] + 0.2);
            g[3] = 2. * sigmoid(g[3] - 0.2);
            for j in 0..d {
                y[j] = a * x0[j] + (1. - a) * x1[j];
            }
        }
    }

    pub fn write(&self, streams: &mut [f32], delta: &[f32], d: usize) {
        for ((pair, y), g) in streams
            .chunks_exact_mut(2 * d)
            .zip(delta.chunks_exact(d))
            .zip(self.controls.as_chunks::<4>().0.iter())
        {
            let (x0, x1) = pair.split_at_mut(d);
            let (p, q) = (g[0], 1. - g[0]);
            for i in 0..d {
                let (a, b) = (x0[i], x1[i]);
                x0[i] = p * a + q * b + g[2] * y[i];
                x1[i] = q * a + p * b + g[3] * y[i];
            }
        }
    }
}

/// Save the pre-convolution RMS-normalized rows. Position zero invalidates
/// all three old lags. Each row is consumed before overwriting lag three.
pub(crate) fn canon(
    branch: &Branch<'_>,
    ring: &mut [f32],
    pos: usize,
    gain: &[f32],
    x: &mut [f32],
    out: &mut [f32],
) {
    let d = branch.hc.cols() / 2;
    let slots = ring.len() / d;
    debug_assert!((3..=4).contains(&slots));
    let taps = branch.taps;
    for (t, (u, y)) in x
        .chunks_exact_mut(d)
        .zip(out.chunks_exact_mut(d))
        .enumerate()
    {
        let p = pos + t;
        norm(u, gain);
        for j in 0..d {
            y[j] = u[j] * taps[j];
        }
        for lag in 1..=p.min(3) {
            let start = ((p - lag) % slots) * d;
            let prev = &ring[start..start + d];
            let w = &taps[lag * d..(lag + 1) * d];
            for j in 0..d {
                y[j] += prev[j] * w[j];
            }
        }
        let start = p % slots * d;
        ring[start..start + d].copy_from_slice(u);
    }
}

pub(crate) fn rotate(x: &mut [f32], rope: &[(f32, f32)]) {
    let (a, b) = x.split_at_mut(x.len() / 2);
    for (j, &(co, si)) in rope.iter().enumerate() {
        let (u, v) = (a[j], b[j]);
        a[j] = u * co - v * si;
        b[j] = v * co + u * si;
    }
}

pub(crate) struct Attention {
    q: Vec<f32>,
    new_kv: Vec<f32>,
    value0: Vec<f32>,
    gate: Vec<f32>,
    context: Vec<f32>,
    scores: Vec<f32>,
}
impl Attention {
    pub fn new(c: &Topology, threads: usize) -> Self {
        Self {
            q: vec![0.; TILE * c.d_model],
            new_kv: vec![0.; (TILE * 2 * c.kv()).max(c.d_model + 2 * c.kv())],
            value0: vec![0.; TILE * c.kv()],
            gate: vec![0.; TILE * c.n_heads],
            context: vec![0.; TILE * c.d_model],
            scores: vec![0.; c.context * threads],
        }
    }

    /// The plain draft has no value residual, convolution, or output gate.
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &mut self,
        exec: &mut Executor,
        m: &Model<'_>,
        layer: Option<&Layer<'_>>,
        core: &Core<'_>,
        cache: &mut [f32],
        layout: Layout<'_>,
        z: &[f32],
        out: &mut [f32],
    ) {
        let c = m.c;
        let (d, k, h) = (c.d_model, c.kv(), c.head());
        let group = c.n_heads / c.n_kv_heads;
        let n = z.len() / d;
        let q = &mut self.q[..z.len()];
        let ctx = &mut self.context[..z.len()];
        if let Layout::Sequence(pos) = layout
            && n == 1
        {
            let both = &mut self.new_kv[..d + 2 * k];
            Matrix::stacked(exec, [core.q, core.kv], z, both);
            q.copy_from_slice(&both[..d]);
            cache[pos * 2 * k..(pos + 1) * 2 * k].copy_from_slice(&both[d..]);
        } else {
            core.q.mul(exec, z, q);
            match layout {
                Layout::Sequence(pos) => {
                    core.kv
                        .mul(exec, z, &mut cache[pos * 2 * k..(pos + n) * 2 * k])
                }
                Layout::Batch { .. } => {
                    let projected = &mut self.new_kv[..n * 2 * k];
                    core.kv.mul(exec, z, projected);
                    for (t, row) in projected.chunks_exact(2 * k).enumerate() {
                        let (base, pos) = layout.location(t);
                        let off = (base + pos) * 2 * k;
                        cache[off..off + 2 * k].copy_from_slice(row);
                    }
                }
            }
        }
        if let Some(l) = layer {
            l.gate.mul(exec, z, &mut self.gate[..n * c.n_heads]);
        }
        let scale = (h as f32).sqrt().recip();
        for t in 0..n {
            let (base, p) = layout.location(t);
            let rope = &m.rope[p * (h / 4)..(p + 1) * (h / 4)];
            let row = &mut cache[(base + p) * 2 * k..(base + p + 1) * 2 * k];
            let (keys, vals) = row.split_at_mut(k);
            for key in keys.chunks_exact_mut(h) {
                norm(key, core.kn);
                rotate(key, rope);
            }
            if let Some(l) = layer {
                let v0 = &mut self.value0[t * k..(t + 1) * k];
                if let Some(route) = &l.depth {
                    for ((v, first), &mix) in vals
                        .chunks_exact_mut(h)
                        .zip(v0.chunks_exact(h))
                        .zip(&route.mix)
                    {
                        for i in 0..h {
                            // Match torch.lerp's stable endpoint choice.
                            v[i] = if mix < 0.5 {
                                v[i] + mix * (first[i] - v[i])
                            } else {
                                first[i] - (1. - mix) * (first[i] - v[i])
                            };
                        }
                    }
                } else {
                    v0.copy_from_slice(vals);
                }
            }
            for query in q[t * d..(t + 1) * d].chunks_exact_mut(h) {
                norm(query, core.qn);
                rotate(query, rope);
            }
        }
        // All keys for this tile are ready. Each head sees only its causal
        // prefix, regardless of the order in which the workers visit rows.
        let parallel = n * c.n_heads * (layout.location(n - 1).1 + 1) >= 192 || n >= 4;
        exec.pool
            .chunks(ctx, h, &mut self.scores, parallel, |i, y, tmp| {
                let (base, p) = layout.location(i / c.n_heads);
                let cache = &cache[base * 2 * k..(base + p + 1) * 2 * k];
                let idx = (i % c.n_heads) / group * h;
                let query = &q[i * h..(i + 1) * h];
                let scores = &mut tmp[..=p];
                if !crate::reductions::attention64(exec.kernel, query, cache, k, idx, scores, y) {
                    for (s, src) in scores.iter_mut().zip(cache.chunks_exact(2 * k)) {
                        *s = dot(query, &src[idx..idx + h]) * scale;
                    }
                    crate::reductions::normalize(exec.kernel, scores);
                    y.fill(0.);
                    for (&a, src) in scores.iter().zip(cache.chunks_exact(2 * k)) {
                        axpy(y, &src[k + idx..k + idx + h], a);
                    }
                }
                if layer.is_some() {
                    let gate = sigmoid(self.gate[i]);
                    for v in y {
                        *v *= gate;
                    }
                }
            });
        core.out.mul(exec, ctx, out);
    }
}

fn square_relu(x: &mut [f32]) {
    for v in x {
        let r = v.max(0.);
        *v = r * r;
    }
}
fn winners(logits: &[f32], bias: &[f32]) -> [usize; 2] {
    let mut ids = [0; 2];
    let mut scores = [f32::NEG_INFINITY; 2];
    for (i, (&z, &b)) in logits.iter().zip(bias).enumerate() {
        let s = z + b;
        if s > scores[0] {
            scores = [s, scores[0]];
            ids = [i, ids[0]];
        } else if s > scores[1] {
            scores[1] = s;
            ids[1] = i;
        }
    }
    ids
}

pub(crate) struct FeedForward {
    hidden: Vec<f32>,
    logits: Vec<f32>,
    routes: Vec<usize>,
    gates: Vec<f32>,
    offsets: Vec<usize>,
    order: Vec<usize>,
    selected: Vec<f32>,
    values: Vec<f32>,
}
impl FeedForward {
    pub fn new(c: &Topology) -> Self {
        Self {
            hidden: vec![0.; TILE * c.max_ff().max(2 * c.expert_width)],
            logits: vec![0.; TILE * c.n_experts],
            routes: vec![0; 2 * TILE],
            gates: vec![0.; 2 * TILE],
            offsets: vec![0; c.n_experts + 1],
            order: vec![0; 2 * TILE],
            selected: vec![0.; 2 * TILE * c.d_model],
            values: vec![0.; 2 * TILE * c.d_model],
        }
    }
    pub fn dense(&mut self, exec: &mut Executor, core: &Core<'_>, z: &[f32], out: &mut [f32]) {
        let middle = &mut self.hidden[..z.len() / core.up.cols() * core.up.rows()];
        core.up.mul(exec, z, middle);
        square_relu(middle);
        core.down.mul(exec, middle, out);
    }

    /// B1 takes two parallel projections instead of six barriers.
    pub fn single(
        &mut self,
        exec: &mut Executor,
        core: &Core<'_>,
        w: &Experts<'_>,
        z: &[f32],
        out: &mut [f32],
    ) {
        let (d, e, width) = (z.len(), w.router.rows(), w.down.cols());
        let logits = &mut self.logits[..e];
        w.router.mul(exec, z, logits);
        let [a, b] = winners(logits, w.bias);
        let mut gates = [logits[a], logits[b]];
        softmax(&mut gates);
        let mid = &mut self.hidden[..core.up.rows() + 2 * width];
        Matrix::stacked(
            exec,
            [
                core.up,
                w.up.subset(a * width, width),
                w.up.subset(b * width, width),
            ],
            z,
            mid,
        );
        square_relu(mid);
        let values = &mut self.values[..3 * d];
        Matrix::down_three(
            exec,
            [core.down, w.down.subset(a * d, d), w.down.subset(b * d, d)],
            mid,
            values,
        );
        let (shared, results) = values.split_at(d);
        let (left, right) = results.split_at(d);
        for i in 0..d {
            out[i] = shared[i] + 2. * (gates[0] * left[i] + gates[1] * right[i]);
        }
    }

    /// A counting sort groups the two assignments per token. No inactive
    /// expert is projected, even for a tile with a completely collapsed router.
    pub fn sparse(&mut self, exec: &mut Executor, w: &Experts<'_>, z: &[f32], delta: &mut [f32]) {
        let (d, e, width) = (w.router.cols(), w.router.rows(), w.down.cols());
        let n = z.len() / d;
        let logits = &mut self.logits[..n * e];
        w.router.mul(exec, z, logits);
        self.offsets.fill(0);
        for (i, row) in logits.chunks_exact(e).enumerate() {
            let ids = winners(row, w.bias);
            let mut gates = ids.map(|idx| row[idx]);
            softmax(&mut gates);
            for j in 0..2 {
                self.routes[2 * i + j] = ids[j];
                self.gates[2 * i + j] = gates[j];
                self.offsets[ids[j] + 1] += 1;
            }
        }
        for j in 1..=e {
            self.offsets[j] += self.offsets[j - 1];
        }
        // Reuse the cumulative end offsets as backwards write cursors.
        for i in (0..2 * n).rev() {
            let idx = self.routes[i] + 1;
            self.offsets[idx] -= 1;
            self.order[self.offsets[idx]] = i;
        }
        self.offsets.copy_within(1..=e, 0);
        self.offsets[e] = 2 * n;
        let selected = &mut self.selected[..2 * n * d];
        for (dst, &id) in selected.chunks_exact_mut(d).zip(&self.order) {
            let from = (id / 2) * d;
            dst.copy_from_slice(&z[from..from + d]);
        }
        let mid = &mut self.hidden[..2 * n * width];
        w.up.grouped(exec, selected, mid, &self.offsets);
        square_relu(mid);
        w.down
            .grouped(exec, mid, &mut self.values[..2 * n * d], &self.offsets);
        for i in 0..2 * n {
            self.routes[self.order[i]] = i;
        }
        for (i, dest) in delta.chunks_exact_mut(d).enumerate() {
            let (a, b) = (self.routes[2 * i] * d, self.routes[2 * i + 1] * d);
            let (ga, gb) = (self.gates[2 * i], self.gates[2 * i + 1]);
            let (left, right) = (&self.values[a..a + d], &self.values[b..b + d]);
            for j in 0..d {
                dest[j] += 2. * (ga * left[j] + gb * right[j]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn router_first_ties_bias_only_for_choice() {
        assert_eq!(winners(&[1., 2., 2., 2.], &[0.; 4]), [1, 2]);
        assert_eq!(winners(&[1., 2., 2., 2.], &[2., 0., 0., 1.]), [0, 3]);
        assert_eq!(winners(&[0.; 24], &[0.; 24]), [0, 1]);
    }
    #[test]
    fn grouped_top_two_skips_poisoned_experts_and_excludes_bias_from_weights() {
        use crate::math::{Matrix, Weights};
        let nan = f32::NAN;
        let bank = [nan, nan, nan, nan, 1., 0., 0., 1.];
        let experts = Experts {
            up: Matrix::new(4, 2, Weights::F32(&bank)),
            down: Matrix::new(8, 1, Weights::F32(&bank)),
            router: Matrix::new(4, 2, Weights::F32(&[0., 0., 0., 0., 1., 0., 0., 1.])),
            bias: &[-10., -5., 10., 0.],
        };
        let mut ffn = FeedForward {
            hidden: vec![0.; 4],
            logits: vec![0.; 8],
            routes: vec![0; 4],
            gates: vec![0.; 4],
            offsets: vec![0; 5],
            order: vec![0; 4],
            selected: vec![0.; 8],
            values: vec![0.; 8],
        };
        let mut exec = Executor::new(2, "auto").unwrap();
        let x = [1., 2., 2., 0.5];
        let mut delta = [1., 2., 1., 2.];
        ffn.sparse(&mut exec, &experts, &x, &mut delta);
        for (pair, result) in x.as_chunks::<2>().0.iter().zip(delta.as_chunks::<2>().0) {
            let g = sigmoid(pair[0] - pair[1]);
            assert!((result[0] - (1. + 2. * g * pair[0] * pair[0])).abs() < 1e-6);
            assert!((result[1] - (2. + 2. * (1. - g) * pair[1] * pair[1])).abs() < 1e-6);
        }
    }

    #[test]
    fn canon_wraps_lag_three_and_rewinds() {
        use crate::math::{Matrix, Weights};
        let b = Branch {
            hc: Matrix::new(4, 2, Weights::F32(&[0.; 8])),
            taps: &[1., 2., 4., 8.],
        };
        let mut history = [f32::NAN; 3];
        let mut rows = [1., -2., 3., 1., -1., 2.];
        let mut y = [0.; 6];
        canon(&b, &mut history, 0, &[1.], &mut rows[..4], &mut y[..4]);
        canon(&b, &mut history, 4, &[1.], &mut rows[4..], &mut y[4..]);
        for i in 0..rows.len() {
            let expected: f32 = (0..=i.min(3)).map(|lag| rows[i - lag] * b.taps[lag]).sum();
            assert_eq!(y[i], expected);
        }
        let mut first = [0.75];
        canon(&b, &mut history, 0, &[1.], &mut first, &mut y[..1]);
        assert_eq!(y[0], first[0]);
    }

    #[test]
    fn split_half_rotation_leaves_nope_alone() {
        let mut x = [1., 2., 3., 4., 5., 6., 7., 8.];
        rotate(&mut x, &[(0., 1.), (1., 0.)]);
        assert_eq!(x, [-5., 2., 3., 4., 1., 6., 7., 8.]);
    }
}
