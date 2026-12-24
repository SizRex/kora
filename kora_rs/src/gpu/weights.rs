//! Assemble one read-only allocation. Matrix payloads stay in their KORA1
//! representation. Concatenating projections also concatenates scale planes.
use crate::format::Image;
use crate::math::{l2, sigmoid};
use crate::tokenizer::Tokenizer;
use anyhow::{Result, ensure};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub(super) struct Matrix {
    pub data: u32,
    pub scales: u32,
    pub rows: u32,
    pub cols: u32,
}

#[derive(Default)]
pub(super) struct Weights {
    matrices: BTreeMap<String, Matrix>,
    vectors: BTreeMap<String, u32>,
    pub bytes: Vec<u8>,
}

impl Weights {
    pub fn matrix(&self, name: &str) -> Matrix {
        self.matrices[name]
    }

    pub fn vector(&self, name: &str) -> u32 {
        self.vectors[name]
    }

    pub fn optional(&self, name: &str) -> u32 {
        self.vectors.get(name).copied().unwrap_or(0)
    }

    fn align(&mut self) -> u32 {
        self.bytes.resize(self.bytes.len().next_multiple_of(64), 0);
        (self.bytes.len() / 4) as u32
    }

    fn insert(&mut self, name: &str, data: &[u8]) {
        let start = self.align();
        self.vectors.insert(name.into(), start);
        self.bytes.extend_from_slice(data);
    }

    fn project(&mut self, image: &Image, key: &str, names: &[String]) {
        let data = self.align();
        let cols = image.header.tensors[&names[0]].shape[1];
        let mut rows = 0;
        let mut scales = Vec::new();
        for name in names {
            let rec = &image.header.tensors[name];
            let n = rec.shape[0];
            debug_assert_eq!(rec.shape[1], cols);
            rows += n;
            let bytes = image.bytes(rec);
            let len = match rec.dtype.as_str() {
                "q4_0" => n * cols.div_ceil(32) * 16,
                "q8" => n * cols,
                _ => bytes.len(),
            };
            self.bytes.extend_from_slice(&bytes[..len]);
            if len < bytes.len() {
                scales.push(&bytes[len.next_multiple_of(64)..]);
            }
        }
        let base = self.align();
        for part in scales {
            self.bytes.extend_from_slice(part);
        }
        self.matrices.insert(
            key.into(),
            Matrix {
                data,
                scales: base,
                rows: rows as u32,
                cols: cols as u32,
            },
        );
    }

    pub fn pack(image: &Image, tok: &Tokenizer) -> Result<Self> {
        let c = image.config();
        let payload = image.header.tensors.values().map(|r| r.size).sum::<usize>();
        ensure!(payload <= i32::MAX as usize, "GPU model exceeds 2 GiB");
        let mut packed = Self::default();
        packed
            .bytes
            .try_reserve(payload + c.head() * c.context * 4 + 1024 * 1024)?;
        // Word zero doubles as a zero-valued scalar for disabled gates.
        packed.bytes.resize(64, 0);
        for (name, rec) in &image.header.tensors {
            if name == "frequency" {
                continue;
            }
            if rec.shape.len() == 2
                && !matches!(name.rsplit('.').next(), Some("b1" | "b2" | "ema1" | "ema2"))
            {
                if let Some(prefix) = name.strip_suffix(".q.weight") {
                    let mut group = vec![name.clone()];
                    if prefix == "pointer" {
                        group.push("pointer.k.weight".into());
                        group.push("pointer.v.weight".into());
                    } else {
                        group.push(format!("{prefix}.kv.weight"));
                    }
                    packed.project(image, &format!("{prefix}.qkv"), &group);
                } else if !name.ends_with(".kv.weight")
                    && name != "pointer.k.weight"
                    && name != "pointer.v.weight"
                {
                    packed.project(image, name, std::slice::from_ref(name));
                    // A fused QKV group reads the small injection gate as
                    // aligned FP32 vectors. Keep the packed row for fallback.
                    if c.d == 768
                        && rec.shape[0] == 1
                        && (name.starts_with("memory.gates.")
                            || (name.starts_with("semantic.") && name.ends_with(".gate.weight")))
                    {
                        let mut gate = vec![0.0; rec.shape[1]];
                        image.matrix(name).read(0, &mut gate);
                        packed.insert(name, bytemuck::cast_slice(&gate));
                    }
                }
                continue;
            }
            let mut values = image.vec(name);
            if name.ends_with(".k1") || name.ends_with(".k2") {
                for row in values.chunks_exact_mut(c.sem_key) {
                    l2(row, 1e-12);
                }
            } else if name.ends_with(".value_logits") {
                for value in &mut values {
                    *value = sigmoid(*value);
                }
            } else if name.ends_with(".log_tau") {
                for value in &mut values {
                    *value = value.clamp(2f32.ln(), 32f32.ln()).exp();
                }
            } else if name == "pointer.log_scale" {
                values[0] = values[0].clamp(0.125f32.ln(), 4f32.ln()).exp() / 8.;
            }
            packed.insert(name, bytemuck::cast_slice(&values));
        }
        let dim = c.head();
        let mut table = vec![0f32; dim * c.context];
        for i in 0..dim / 2 {
            let freq = c.theta.powf(-((i * 2) as f32) / dim as f32);
            for (p, row) in table.chunks_exact_mut(dim).enumerate() {
                let (s, co) = (p as f32 * freq).sin_cos();
                row[i] = co;
                row[i + dim / 2] = s;
            }
        }
        packed.insert("rope", bytemuck::cast_slice(&table));
        let fences: Vec<u32> = (0..c.vocab)
            .map(|id| {
                let bytes = tok.token_bytes(id as u32);
                (0..5).fold(0, |bits, s| bits | (transition(s, bytes) << (s * 4)))
            })
            .collect();
        packed.insert("fences", bytemuck::cast_slice(&fences));
        packed.align();
        ensure!(
            packed.bytes.len() <= i32::MAX as usize,
            "GPU weight arena exceeds 2 GiB"
        );
        Ok(packed)
    }
}

// Five possible partial fences and the parity of complete delimiters.
// Token byte boundaries need not coincide with a delimiter or UTF-8 scalar.
fn transition(mut suffix: u32, text: &[u8]) -> u32 {
    let mut parity = 0;
    for &b in text {
        suffix = match (b, suffix) {
            (96, 1) => 2,
            (126, 3) => 4,
            (96, 2) | (126, 4) => {
                parity ^= 8;
                0
            }
            (96, _) => 1,
            (126, _) => 3,
            _ => 0,
        }
    }
    suffix | parity
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fence_parity_crosses_token_boundaries() {
        let mut state = 0;
        for piece in ["a\x60", "\x60", "\x60\x60", "~", "~~x"] {
            state = (state & 8) ^ transition(state & 7, piece.as_bytes());
        }
        assert_eq!(state, 0);
    }
}
