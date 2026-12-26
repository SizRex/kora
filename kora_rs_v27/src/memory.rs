//! Document-safe N2 hashing and the shared product-key reader.
use crate::TILE;
use crate::format::{Loader, Topology};
use crate::math::{Executor, Matrix, axpy, dot, l2, norm, softmax};
use crate::weights::{Gate, Model};
use anyhow::Result;

fn hash(ids: &[usize], modulus: usize, [salt, mult, mix]: [u64; 3]) -> usize {
    const P: u64 = 2_147_483_647;
    let mut h = ids[0] as u64 ^ salt;
    for (j, &id) in ids.iter().enumerate().skip(1) {
        h = (h * mult + id as u64 + 9176 * j as u64) % P;
    }
    h = ((h ^ (h >> 16)) * mix) % P;
    ((h ^ (h >> 13)) % modulus as u64) as usize
}

pub(crate) fn lookup(m: &Model<'_>, ids: &[usize], out: &mut [f32]) {
    let c = m.c;
    let p = ids.len() - 1;
    let x = ids[p];
    let b = if p > 0 { ids[p - 1] } else { c.missing_history };
    let a = if p > 1 { ids[p - 2] } else { c.missing_history };
    let bi = [b, x];
    let tri = [a, b, x];
    let skip = [a, x];
    for (n, dest) in out.chunks_exact_mut(c.engram_slice).enumerate() {
        let (table, slot) = (n / 4, n % 4);
        let seq: &[usize] = if slot == 3 {
            &skip
        } else if table == 0 {
            &bi
        } else {
            &tri
        };
        let modulus = c.engram_moduli[table];
        let row = slot * modulus + hash(seq, modulus, m.hashes[table][slot]);
        m.tables[table].read(row, dest);
    }
}

pub(crate) struct Injection<'a> {
    gate: Gate<'a>,
    out: Matrix<'a>,
}
impl<'a> Injection<'a> {
    pub fn load(l: &mut Loader<'a>, c: &Topology, j: usize) -> Result<Self> {
        Ok(Self {
            gate: Gate::load(l, &format!("memory.gates.{j}"), c.d_model + c.memory())?,
            out: l.matrix(&format!("memory.out.{j}.weight"), &[c.d_model, c.memory()])?,
        })
    }
    pub fn apply(&self, exec: &mut Executor, h: &mut [f32], mem: &[f32], temp: &mut [f32]) {
        self.out.mul(exec, mem, temp);
        let d = self.out.rows();
        for ((x, y), z) in h
            .chunks_exact_mut(d)
            .zip(temp.chunks_exact(d))
            .zip(mem.chunks_exact(self.out.cols()))
        {
            axpy(x, y, self.gate.gated(x, z));
        }
    }
}

pub(crate) struct Bank<'a> {
    left: Vec<f32>,
    right: Vec<f32>,
    xor: Vec<f32>,
    values: Matrix<'a>,
}
impl<'a> Bank<'a> {
    pub fn load(l: &mut Loader<'a>, c: &Topology) -> Result<Self> {
        let (a, n, k) = (c.sem_heads, c.sem_side, c.sem_key);
        let mut keys = |name: &str, width| -> Result<_> {
            let mut rows = l.floats(name, &[a, n, width])?.to_vec();
            for row in rows.chunks_exact_mut(width) {
                l2(row, 1e-12);
            }
            Ok(rows)
        };
        Ok(Self {
            left: keys("bank.k1", k)?,
            right: keys("bank.k2", k)?,
            xor: keys("bank.u", 16)?,
            values: l.matrix("bank.values.weight", &[a * n * n, c.sem_value])?,
        })
    }
}

pub(crate) struct Reader<'a> {
    pre: &'a [f32],
    query: Matrix<'a>,
    tau: Vec<f32>,
    b1: &'a [f32],
    b2: &'a [f32],
    read: &'a [f32],
    out: Matrix<'a>,
    gate: Gate<'a>,
}
impl<'a> Reader<'a> {
    pub fn load(l: &mut Loader<'a>, c: &Topology, i: usize) -> Result<Self> {
        let key = |n: &str| format!("semantic.{i}.{n}");
        let (a, n, d) = (c.sem_heads, c.sem_side, c.d_model);
        let v = c.sem_read();
        let tau = l
            .floats(&key("log_tau"), &[a])?
            .iter()
            .map(|&x| x.clamp(2f32.ln(), 32f32.ln()).exp())
            .collect();
        Ok(Self {
            pre: l.floats(&key("pre.weight"), &[d])?,
            query: l.matrix(&key("query.weight"), &[2 * a * c.sem_key, d])?,
            tau,
            b1: l.floats(&key("b1"), &[a, n])?,
            b2: l.floats(&key("b2"), &[a, n])?,
            read: l.floats(&key("read.weight"), &[v])?,
            out: l.matrix(&key("out.weight"), &[d, v])?,
            gate: Gate::load(l, &key("gate"), d + v)?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    score: f32,
    id: usize,
}
const EMPTY: Candidate = Candidate {
    score: f32::NEG_INFINITY,
    id: usize::MAX,
};

fn insert(list: &mut [Candidate], item: Candidate) {
    let mut i = list.len() - 1;
    if item.score <= list[i].score {
        return;
    }
    while i != 0 && list[i - 1].score < item.score {
        list[i] = list[i - 1];
        i -= 1;
    }
    list[i] = item;
}

// Pilot CPU inference resolves near-ties by ascending address, after retaining
// one extra candidate. The read itself still uses the original unbiased scores.
fn tie_order(list: &mut [Candidate], eps: f32) {
    if eps == 0.0 {
        return;
    }
    let mut begin = 0;
    for end in 1..=list.len() {
        if end == list.len() || list[end - 1].score - list[end].score > eps {
            list[begin..end].sort_unstable_by_key(|x| x.id);
            begin = end;
        }
    }
}

struct Scores<'a> {
    left: &'a mut [f32],
    right: &'a mut [f32],
    bonus: &'a mut [f32],
}
impl Scores<'_> {
    fn select(&self, c: &Topology, b1: &[f32], b2: &[f32]) -> ([usize; 4], [f32; 4]) {
        let n = c.sem_side;
        let extra = usize::from(c.sem_tie > 0.0);
        let limit = 8 + extra;
        let k = n.min(limit);
        let (mut a, mut b, mut pairs, mut final_list) =
            ([EMPTY; 9], [EMPTY; 9], [EMPTY; 9], [EMPTY; 5]);
        for i in 0..n {
            insert(
                &mut a[..k],
                Candidate {
                    score: self.left[i] + b1[i],
                    id: i,
                },
            );
            insert(
                &mut b[..k],
                Candidate {
                    score: self.right[i] + b2[i],
                    id: i,
                },
            );
        }
        for u in &a[..k] {
            for v in &b[..k] {
                insert(
                    &mut pairs[..limit],
                    Candidate {
                        score: u.score + v.score,
                        id: u.id * n + v.id,
                    },
                );
            }
        }
        tie_order(&mut pairs[..limit], c.sem_tie);
        let bonus = |id: usize| c.sem_lambda * self.bonus[(id / n) ^ (id % n)];
        for p in &pairs[..8] {
            insert(
                &mut final_list[..4 + extra],
                Candidate {
                    score: p.score + bonus(p.id),
                    id: p.id,
                },
            );
        }
        tie_order(&mut final_list[..4 + extra], c.sem_tie);
        let slots = std::array::from_fn(|i| final_list[i].id);
        let mut probs = slots.map(|id| self.left[id / n] + self.right[id % n] + bonus(id));
        softmax(&mut probs);
        (slots, probs)
    }
}

pub(crate) struct SemanticScratch {
    z: Vec<f32>,
    q: Vec<f32>,
    read: Vec<f32>,
    scratch: Vec<f32>,
}
impl SemanticScratch {
    pub fn new(c: &Topology, threads: usize) -> Self {
        Self {
            z: vec![0.; TILE * c.d_model],
            q: vec![0.; TILE * 2 * c.sem_heads * c.sem_key],
            read: vec![0.; TILE * c.sem_read()],
            scratch: vec![0.; threads * (2 * c.sem_key + 3 * c.sem_side + c.sem_value)],
        }
    }
    pub fn apply(
        &mut self,
        exec: &mut Executor,
        m: &Model<'_>,
        r: &Reader<'_>,
        h: &mut [f32],
        delta: &mut [f32],
    ) {
        let c = m.c;
        let (n, k, v, d) = (c.sem_side, c.sem_key, c.sem_value, c.d_model);
        let count = h.len() / d;
        let z = &mut self.z[..h.len()];
        z.copy_from_slice(h);
        for row in z.chunks_exact_mut(d) {
            norm(row, r.pre);
        }
        let q = &mut self.q[..count * r.query.rows()];
        r.query.mul(exec, z, q);
        let read = &mut self.read[..count * c.sem_read()];
        // Each reader head owns independent scores and four value lookups.
        exec.pool.chunks(
            read,
            v,
            &mut self.scratch,
            count * c.sem_heads * c.sem_side >= 192,
            |i, dest, scratch| {
                let (query, tmp) = scratch.split_at_mut(2 * k);
                query.copy_from_slice(&q[i * 2 * k..(i + 1) * 2 * k]);
                let (left, tmp) = tmp.split_at_mut(n);
                let (right, tmp) = tmp.split_at_mut(n);
                let (bonus, values) = tmp.split_at_mut(n);
                let values = &mut values[..v];
                let s = Scores { left, right, bonus };
                let head = i % c.sem_heads;
                let (a, b) = query.split_at_mut(k);
                l2(a, 1e-8);
                l2(b, 1e-8);
                let mut code = [0.; 16];
                code[..8].copy_from_slice(&a[..8]);
                code[8..].copy_from_slice(&b[..8]);
                l2(&mut code, 1e-12);
                let start = head * n;
                let mut avg = 0.;
                for j in 0..n {
                    let key = (start + j) * k;
                    let xor = (start + j) * 16;
                    s.left[j] = dot(a, &m.bank.left[key..key + k]) * r.tau[head];
                    s.right[j] = dot(b, &m.bank.right[key..key + k]) * r.tau[head];
                    s.bonus[j] = dot(&code, &m.bank.xor[xor..xor + 16]);
                    avg += s.bonus[j];
                }
                avg /= n as f32;
                for x in s.bonus.iter_mut() {
                    *x -= avg;
                }
                let (ids, p) = s.select(c, &r.b1[start..start + n], &r.b2[start..start + n]);
                dest.fill(0.);
                for j in 0..4 {
                    m.bank.values.read(head * n * n + ids[j], values);
                    axpy(dest, values, p[j]);
                }
            },
        );
        for row in read.chunks_exact_mut(c.sem_read()) {
            norm(row, r.read);
        }
        r.out.mul(exec, read, delta);
        for i in 0..count {
            let range = i * d..(i + 1) * d;
            let y = &read[i * c.sem_read()..(i + 1) * c.sem_read()];
            let g = r.gate.gated(&z[range.clone()], y);
            axpy(&mut h[range.clone()], &delta[range], g);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_hash_vectors_across_both_bos_conventions() {
        assert_eq!(
            hash(&[16385, 16384], 65536, [7639, 1000003, 2000000011]),
            11543
        );
        assert_eq!(
            hash(&[16385, 16385, 16384], 65536, [9157, 1000003, 2000000089]),
            17813
        );
        assert_eq!(
            hash(&[32768, 0], 262144, [95203, 1000081, 2000000141]),
            232860
        );
        assert_eq!(
            hash(&[31679, 1973, 28015], 262144, [67801, 1000037, 2000000137]),
            75194
        );
    }

    #[test]
    fn tie_breaks_are_transitive_and_preserve_scores() {
        let mut q = [
            Candidate { score: 3.0, id: 9 },
            Candidate { score: 2.99, id: 3 },
            Candidate { score: 2.98, id: 1 },
            Candidate { score: 1.0, id: 0 },
        ];
        tie_order(&mut q, 0.015);
        assert_eq!(q.map(|x| x.id), [1, 3, 9, 0]);
        assert_eq!(q[0].score, 2.98);
    }
}
