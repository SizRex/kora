use crate::block::Tile;
use crate::format::Image;
use crate::math::{Matrix, add_scaled, dot, l2, norm, norm_into, sigmoid, softmax};

pub fn hash_ngram(ids: &[u32], modulus: usize, salt: u64) -> usize {
    let mut h = (ids[0] as u64) ^ salt;
    for (j, &id) in ids.iter().enumerate().skip(1) {
        h = (h * 1_000_003 + id as u64 + 9176 * j as u64) % 2_147_483_647;
    }
    h = ((h ^ (h >> 16)) * 2_246_822_519) % 2_147_483_647;
    ((h ^ (h >> 13)) % modulus as u64) as usize
}

pub struct Static<'a> {
    tables: [Matrix<'a>; 2],
    injectors: Vec<(Matrix<'a>, f32, Matrix<'a>)>,
}
impl<'a> Static<'a> {
    pub fn new(image: &'a Image) -> Self {
        let tables = std::array::from_fn(|i| image.matrix(&format!("memory.tables.{i}.weight")));
        let injectors = (0..image.config().static_layers.len())
            .map(|i| {
                (
                    image.matrix(&format!("memory.gates.{i}.weight")),
                    image.scalar(&format!("memory.gates.{i}.bias")),
                    image.matrix(&format!("memory.out.{i}.weight")),
                )
            })
            .collect();
        Self { tables, injectors }
    }
    pub fn lookup(&self, tile: &Tile<'_>) -> Vec<f32> {
        let c = tile.cfg;
        let mut mem = vec![0.; 2 * c.mem * tile.rows.len()];
        for (row, dst) in tile.rows.iter().zip(mem.chunks_exact_mut(2 * c.mem)) {
            let (a, b) = row.history(&tile.caches[row.lane].ids);
            let p = hash_ngram(&[b, row.id], c.bi, 7639);
            let q = hash_ngram(&[a, b, row.id], c.tri, 9157);
            self.tables[0].read(p, &mut dst[..c.mem]);
            self.tables[1].read(q, &mut dst[c.mem..]);
        }
        mem
    }
    pub fn inject(&self, index: usize, h: &mut [f32], mem: &[f32]) {
        let (gate, bias, proj) = self.injectors[index];
        let out = proj.project(mem);
        let mut cat = Vec::with_capacity(gate.cols);
        for ((x, m), v) in h
            .chunks_exact_mut(proj.rows)
            .zip(mem.chunks_exact(proj.cols))
            .zip(out.chunks_exact(proj.rows))
        {
            cat.clear();
            cat.extend_from_slice(x);
            cat.extend_from_slice(m);
            add_scaled(x, v, sigmoid(gate.row_dot(0, &cat) + bias));
        }
    }
}

pub struct Semantic<'a> {
    pre: Vec<f32>,
    query: Matrix<'a>,
    keys: [Vec<f32>; 2],
    bias: [Vec<f32>; 2],
    tau: Vec<f32>,
    values: Matrix<'a>,
    read: Vec<f32>,
    project: Matrix<'a>,
    gate: Matrix<'a>,
    gate_bias: f32,
    n: usize,
    k: usize,
}

#[derive(Clone, Copy)]
struct Entry {
    idx: usize,
    score: f32,
}

fn best(scores: &[f32], bias: &[f32]) -> [Entry; 5] {
    let mut best = [Entry {
        idx: 0,
        score: f32::NEG_INFINITY,
    }; 5];
    for (idx, (&s, &b)) in scores.iter().zip(bias).enumerate() {
        let score = s + b;
        if score <= best[4].score {
            continue;
        }
        let mut j = 4;
        while j > 0 && score > best[j - 1].score {
            best[j] = best[j - 1];
            j -= 1;
        }
        best[j] = Entry { idx, score };
    }
    best
}
fn cartesian(a: &[Entry], b: &[Entry], n: usize) -> [Entry; 5] {
    let mut joint = [Entry {
        idx: 0,
        score: f32::NEG_INFINITY,
    }; 5];
    for x in a {
        for y in b {
            let score = x.score + y.score;
            if score <= joint[4].score {
                continue;
            }
            let mut j = 4;
            while j > 0 && score > joint[j - 1].score {
                joint[j] = joint[j - 1];
                j -= 1;
            }
            joint[j] = Entry {
                idx: x.idx * n + y.idx,
                score,
            };
        }
    }
    joint
}

#[derive(Default, Debug)]
pub struct Addresses {
    pub slots: Vec<u32>,
    pub close: usize,
}

impl<'a> Semantic<'a> {
    pub fn new(image: &'a Image, i: usize) -> Self {
        let c = image.config();
        let p = format!("semantic.{i}");
        let bank = if c.semantic == "shared" { "bank" } else { &p };
        let keys = std::array::from_fn(|side| {
            let mut key = image.vec(&format!("{bank}.k{}", side + 1));
            for row in key.chunks_exact_mut(c.sem_key) {
                l2(row, 1e-12);
            }
            key
        });
        Self {
            pre: image.vec(&format!("{p}.pre.weight")),
            query: image.matrix(&format!("{p}.query.weight")),
            keys,
            bias: std::array::from_fn(|s| image.vec(&format!("{p}.b{}", s + 1))),
            tau: image
                .vec(&format!("{p}.log_tau"))
                .into_iter()
                .map(|t| t.clamp(2f32.ln(), 32f32.ln()).exp())
                .collect(),
            values: image.matrix(&format!("{bank}.values.weight")),
            read: image.vec(&format!("{p}.read.weight")),
            project: image.matrix(&format!("{p}.out.weight")),
            gate: image.matrix(&format!("{p}.gate.weight")),
            gate_bias: image.scalar(&format!("{p}.gate.bias")),
            n: c.sem_side,
            k: c.sem_key,
        }
    }
    pub fn inject(&self, h: &mut [f32], trace: &mut Addresses) {
        let (d, n, k, v) = (self.pre.len(), self.n, self.k, self.values.cols);
        let z = norm(h, &self.pre);
        let mut q = self.query.project(&z);
        let mut read = vec![0.; h.len() / d * self.read.len()];
        let mut scores = vec![0.; 2 * n];
        let mut val = vec![0.; v];
        let mut joint_read = vec![0.; self.read.len()];
        let mut gates = Vec::with_capacity(h.len() / d);
        let mut cat = Vec::with_capacity(self.gate.cols);
        for ((x, qs), dst) in z
            .chunks_exact(d)
            .zip(q.chunks_exact_mut(self.query.rows))
            .zip(read.chunks_exact_mut(self.read.len()))
        {
            joint_read.fill(0.);
            for (head, queries) in qs.chunks_exact_mut(2 * k).enumerate() {
                let mut top = [[Entry { idx: 0, score: 0. }; 5]; 2];
                for (s, query) in queries.chunks_exact_mut(k).enumerate() {
                    l2(query, 1e-8);
                    let keys = &self.keys[s][head * n * k..(head + 1) * n * k];
                    let raw = &mut scores[s * n..(s + 1) * n];
                    for (dst, key) in raw.iter_mut().zip(keys.chunks_exact(k)) {
                        *dst = dot(query, key) * self.tau[head];
                    }
                    top[s] = best(raw, &self.bias[s][head * n..(head + 1) * n]);
                }
                let marginal = n.min(5);
                let mut selected = cartesian(&top[0][..marginal], &top[1][..marginal], n);
                if selected[3].score - selected[4].score <= 1. / 32768. {
                    // With row-invariant FP32 reductions the canonical prefix has
                    // these exact same scores. Re-run the canonical 4x4 selection.
                    selected = cartesian(&top[0][..4], &top[1][..4], n);
                    trace.close += 1;
                }
                let mut prob: [f32; 4] = std::array::from_fn(|j| {
                    let idx = selected[j].idx;
                    scores[idx / n] + scores[n + idx % n]
                });
                softmax(&mut prob);
                for (slot, &p) in selected.iter().zip(&prob) {
                    trace.slots.push(slot.idx as u32);
                    self.values.read(head * n * n + slot.idx, &mut val);
                    add_scaled(&mut joint_read[head * v..(head + 1) * v], &val, p);
                }
            }
            norm_into(&joint_read, &self.read, dst);
            cat.clear();
            cat.extend_from_slice(x);
            cat.extend_from_slice(dst);
            gates.push(sigmoid(self.gate.row_dot(0, &cat) + self.gate_bias));
        }
        for ((x, m), gate) in h
            .chunks_exact_mut(d)
            .zip(self.project.project(&read).chunks_exact(d))
            .zip(gates)
        {
            add_scaled(x, m, gate);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_hash_vectors() {
        assert_eq!(hash_ngram(&[32768, 0], 262144, 7639), 237899);
        assert_eq!(hash_ngram(&[32768, 32768, 0], 131072, 9157), 51980);
        assert_eq!(hash_ngram(&[0, 5, 241], 97, 9157), 62);
        assert_eq!(hash_ngram(&[32677, 30069], 257, 7639), 204);
    }
    #[test]
    fn biased_selection_unbiased_read() {
        let a = best(&[3., 2., 1., 0.], &[0., 0., 0., 5.]);
        let b = best(&[0., 1., 2., 3.], &[0.; 4]);
        let joint = cartesian(&a[..4], &b[..4], 4);
        assert_eq!(joint[0].idx, 15);
        assert_eq!(joint[0].score, 8.);
        assert_eq!(joint[1].idx, 14);
    }
}
