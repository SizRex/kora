//! KORA1. Keep the mapping alive and immutable for the lifetime of all tensor views.
use crate::math::{Matrix, Weights};
use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

#[cfg(not(target_endian = "little"))]
compile_error!("KORA1 requires a little-endian target");

#[derive(Deserialize, Debug, Clone)]
pub struct Config {
    pub vocab: usize,
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv: usize,
    pub ff: usize,
    pub context: usize,
    pub theta: f32,
    pub static_engram: bool,
    pub bi: usize,
    pub tri: usize,
    pub mem: usize,
    pub static_layers: Vec<usize>,
    pub semantic: String,
    pub independent_layers: Vec<usize>,
    pub shared_layers: Vec<usize>,
    pub sem_heads: usize,
    pub sem_side: usize,
    pub sem_key: usize,
    pub sem_value: usize,
    pub copydoc: String,
    pub witness: bool,
    pub confidence_guard: bool,
    pub depth_route: bool,
    pub depth_stride: usize,
    pub mtp: bool,
}

impl Config {
    pub fn head(&self) -> usize {
        self.d / self.heads
    }
    pub fn width(&self) -> usize {
        self.kv * self.head()
    }
    pub fn readers(&self) -> &[usize] {
        match self.semantic.as_str() {
            "independent" => &self.independent_layers,
            "shared" => &self.shared_layers,
            _ => &[],
        }
    }
    pub fn value(&self) -> usize {
        self.sem_value * if self.semantic == "shared" { 2 } else { 1 }
    }
    pub fn pointer_heads(&self) -> usize {
        match self.copydoc.as_str() {
            "dual" => 2,
            "single" => 1,
            _ => 0,
        }
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            (9..=32768).contains(&self.vocab)
                && (2..=131072).contains(&self.context)
                && (1..=512).contains(&self.layers),
            "invalid vocabulary, context or layer count"
        );
        ensure!(
            self.theta.is_finite() && self.theta >= 1.0 && self.depth_stride > 0,
            "invalid position/stride"
        );
        for n in [
            self.d,
            self.ff,
            self.mem,
            self.sem_heads,
            self.sem_side,
            self.sem_key,
            self.sem_value,
            self.heads,
            self.kv,
        ] {
            ensure!((1..=131072).contains(&n), "invalid dimension {n}");
        }
        ensure!(
            self.bi > 0
                && self.tri > 0
                && self.bi <= 1 << 31
                && self.tri <= 1 << 31
                && self.sem_side >= 4
                && self.d.is_multiple_of(self.heads)
                && self.heads.is_multiple_of(self.kv)
                && self.head().is_multiple_of(2),
            "invalid GQA or memory dimensions"
        );
        ensure!(
            matches!(self.semantic.as_str(), "shared" | "independent" | "none"),
            "unknown semantic reader"
        );
        ensure!(
            matches!(self.copydoc.as_str(), "single" | "dual" | "none"),
            "unknown pointer type"
        );
        for indexes in [
            if self.static_engram {
                self.static_layers.as_slice()
            } else {
                &[]
            },
            self.readers(),
        ] {
            ensure!(
                indexes.windows(2).all(|p| p[0] < p[1]) && indexes.iter().all(|i| *i < self.layers),
                "invalid memory layer indexes"
            );
        }
        Ok(())
    }

    /// Build the complete expected state_dict before the first CPU or CUDA read.
    fn schema(&self) -> BTreeMap<String, Vec<usize>> {
        let mut shapes = BTreeMap::new();
        let mut add = |name: String, shape: &[usize]| {
            shapes.insert(name, shape.to_vec());
        };
        let d = self.d;
        add("emb.weight".into(), &[self.vocab, d]);
        add("final.weight".into(), &[d]);
        for i in 0..self.layers + usize::from(self.mtp) {
            let b = if i == self.layers {
                "mtp.block".to_string()
            } else {
                format!("layers.{i}")
            };
            for (name, shape) in [
                ("pre", vec![d]),
                ("post", vec![d]),
                ("qn", vec![self.head()]),
                ("kn", vec![self.head()]),
                ("q", vec![d, d]),
                ("kv", vec![2 * self.width(), d]),
                ("out", vec![d, d]),
                ("up", vec![2 * self.ff, d]),
                ("down", vec![d, self.ff]),
            ] {
                add(format!("{b}.{name}.weight"), &shape);
            }
        }
        if self.mtp {
            for name in ["hn", "en", "final"] {
                add(format!("mtp.{name}.weight"), &[d]);
            }
            add("mtp.fuse.weight".into(), &[d, 2 * d]);
        }
        if self.depth_route {
            for i in 1..self.layers {
                add(format!("depth.{i}.query"), &[d]);
                add(format!("depth.{i}.value_logits"), &[self.kv]);
                add(format!("depth.{i}.identity_logit"), &[]);
            }
        }
        if self.static_engram {
            for (i, n) in [self.bi, self.tri].iter().enumerate() {
                add(format!("memory.tables.{i}.weight"), &[*n, self.mem]);
            }
            for i in 0..self.static_layers.len() {
                add(format!("memory.gates.{i}.weight"), &[1, d + 2 * self.mem]);
                add(format!("memory.gates.{i}.bias"), &[1]);
                add(format!("memory.out.{i}.weight"), &[d, 2 * self.mem]);
            }
        }
        let (h, n, k, v) = (self.sem_heads, self.sem_side, self.sem_key, self.value());
        for &i in self.readers() {
            let p = format!("semantic.{i}");
            let source = if self.semantic == "shared" {
                "bank"
            } else {
                &p
            };
            add(format!("{source}.k1"), &[h, n, k]);
            add(format!("{source}.k2"), &[h, n, k]);
            add(format!("{source}.values.weight"), &[h * n * n, v]);
            add(format!("{p}.pre.weight"), &[d]);
            add(format!("{p}.query.weight"), &[2 * h * k, d]);
            add(format!("{p}.read.weight"), &[h * v]);
            add(format!("{p}.out.weight"), &[d, h * v]);
            add(format!("{p}.gate.weight"), &[1, d + h * v]);
            add(format!("{p}.gate.bias"), &[1]);
            add(format!("{p}.log_tau"), &[h]);
            for name in ["b1", "b2", "ema1", "ema2"] {
                add(format!("{p}.{name}"), &[h, n]);
            }
        }
        if self.pointer_heads() != 0 {
            for j in 0..self.pointer_heads() {
                let b = if j == 0 { "" } else { "_b" };
                for name in ["q", "k", "v"] {
                    add(format!("pointer.{name}{b}.weight"), &[64, d]);
                }
                for name in ["qn", "kn"] {
                    add(format!("pointer.{name}{b}.weight"), &[64]);
                }
                add(format!("pointer.log_scale{b}"), &[]);
            }
            for name in ["beta1", "beta2"] {
                add(format!("pointer.{name}"), &[]);
            }
            add("pointer.gate.weight".into(), &[1, d + 65]);
            add("pointer.gate.bias".into(), &[1]);
            if self.witness {
                for name in ["credit", "trust"] {
                    add(format!("pointer.witness.{name}"), &[]);
                }
            }
            if self.confidence_guard {
                add("pointer.confidence".into(), &[]);
            }
            if self.pointer_heads() == 2 {
                add("pointer.recency".into(), &[]);
                add("pointer.mixer.weight".into(), &[2, d + 130]);
                add("pointer.mixer.bias".into(), &[2]);
            }
        }
        shapes
    }
}

#[derive(Deserialize, Debug)]
pub struct Record {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub size: usize,
}

#[derive(Deserialize)]
pub struct Header {
    pub format: String,
    pub mode: String,
    pub config: Config,
    pub tokenizer_sha256: String,
    pub meta: serde_json::Value,
    pub tensors: BTreeMap<String, Record>,
}

pub struct Image {
    map: Mmap,
    pub header: Header,
    tok: std::ops::Range<usize>,
    base: usize,
}

fn aligned(x: usize) -> Result<usize> {
    Ok(x.checked_add(63).context("offset overflow")? & !63)
}
// Q4_0 pads the last group of each row independently. The FP16 scale plane
// follows all packed groups, with its own 64-byte alignment like Q8.
fn q4_layout(rows: usize, cols: usize) -> Result<(usize, usize)> {
    let groups = rows
        .checked_mul(cols.div_ceil(32))
        .context("Q4_0 group overflow")?;
    let offset = aligned(groups.checked_mul(16).context("Q4_0 data overflow")?)?;
    let size = groups
        .checked_mul(2)
        .and_then(|n| offset.checked_add(n))
        .context("Q4_0 size overflow")?;
    Ok((offset, size))
}

fn count(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |x, &y| x.checked_mul(y))
        .context("shape overflow")
}
fn range(start: usize, size: usize, limit: usize) -> Result<std::ops::Range<usize>> {
    let end = start.checked_add(size).context("range overflow")?;
    ensure!(end <= limit, "range outside image");
    Ok(start..end)
}

impl Image {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let f = File::open(path.as_ref())
            .with_context(|| format!("open {}", path.as_ref().display()))?;
        // SAFETY: this is a read-only mapping of an immutable inference artifact.
        // The exporter always replaces the destination atomically, never in place.
        let map = unsafe { Mmap::map(&f)? };
        ensure!(
            map.len() >= 64 && &map[..8] == b"KORA1\0\0\0",
            "invalid KORA1 magic"
        );
        let u32at = |n| u32::from_le_bytes(map[n..n + 4].try_into().unwrap()) as usize;
        let u64at = |n| u64::from_le_bytes(map[n..n + 8].try_into().unwrap());
        ensure!(
            u32at(8) == 1 && u64at(16) == map.len() as u64,
            "unsupported version or truncated KORA1"
        );
        ensure!(
            Sha256::digest(&map[64..])[..] == map[32..64],
            "KORA1 payload SHA-256 mismatch"
        );
        let json = range(64, u32at(12), map.len())?;
        let tok = range(aligned(json.end)?, usize::try_from(u64at(24))?, map.len())?;
        let base = aligned(tok.end)?;
        let header: Header = serde_json::from_slice(&map[json])?;
        ensure!(
            header.format == "kora-150m-v1"
                && matches!(header.mode.as_str(), "bf16" | "fp32" | "q8" | "q4_0"),
            "unknown Kora model or precision"
        );
        let hash = format!("{:x}", Sha256::digest(&map[tok.clone()]));
        ensure!(
            hash == header.tokenizer_sha256 && header.meta["tokenizer_sha256"] == hash,
            "tokenizer SHA-256 mismatch"
        );
        header.config.validate()?;
        let mut schema = header.config.schema();
        if header.tensors.contains_key("frequency") {
            schema.insert("frequency".into(), vec![header.config.vocab]);
        }
        ensure!(
            schema.len() == header.tensors.len(),
            "incorrect tensor inventory"
        );
        let mut pos = base;
        for (name, shape) in schema {
            let r = header
                .tensors
                .get(&name)
                .with_context(|| format!("missing {name}"))?;
            ensure!(
                r.shape == shape,
                "shape mismatch {name}: {:?} vs {shape:?}",
                r.shape
            );
            let elements = count(&shape)?;
            let routing = name.starts_with("semantic.")
                && matches!(name.rsplit('.').next(), Some("b1" | "b2" | "ema1" | "ema2"));
            let want = if name == "frequency" {
                "i64"
            } else if routing || header.mode == "fp32" {
                "f32"
            } else if matches!(header.mode.as_str(), "q8" | "q4_0") && shape.len() == 2 {
                header.mode.as_str()
            } else {
                "bf16"
            };
            ensure!(r.dtype == want, "{name}: expected {want}");
            let bytes = match want {
                "i64" => elements.checked_mul(8),
                "f32" => elements.checked_mul(4),
                "bf16" => elements.checked_mul(2),
                "q8" => {
                    aligned(elements)?.checked_add(shape[0].checked_mul(4).context("Q8 overflow")?)
                }
                "q4_0" => Some(q4_layout(shape[0], shape[1])?.1),
                _ => bail!("unsupported dtype"),
            }
            .context("size overflow")?;
            ensure!(
                r.offset == pos - base && bytes == r.size,
                "invalid aligned layout for {name}"
            );
            let region = range(pos, r.size, map.len())?;
            if want == "q4_0" {
                let (offset, _) = q4_layout(shape[0], shape[1])?;
                ensure!(
                    map[pos + offset..region.end]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .all(|s| s[1] & 0x7c != 0x7c),
                    "nonfinite Q4_0 scale for {name}"
                );
            }
            pos = aligned(region.end)?;
        }
        ensure!(pos == map.len(), "unexpected trailing data");
        Ok(Self {
            map,
            header,
            tok,
            base,
        })
    }

    pub fn tokenizer(&self) -> &[u8] {
        &self.map[self.tok.clone()]
    }
    pub fn bytes(&self, rec: &Record) -> &[u8] {
        let start = self.base + rec.offset;
        &self.map[start..start + rec.size]
    }
    pub fn config(&self) -> &Config {
        &self.header.config
    }
    pub fn matrix(&self, name: &str) -> Matrix<'_> {
        let r = &self.header.tensors[name];
        let bytes = self.bytes(r);
        let len = r.shape.iter().product::<usize>();
        let cols = r.shape.last().copied().unwrap_or(1);
        let rows = len / cols;
        // SAFETY: open() checked the complete schema, all sizes, alignment and bounds.
        // The map's lifetime bounds the returned views, and these types have no invalid bit patterns.
        let data = unsafe {
            match r.dtype.as_str() {
                "bf16" => Weights::Bf16(std::slice::from_raw_parts(bytes.as_ptr().cast(), len)),
                "f32" => Weights::F32(std::slice::from_raw_parts(bytes.as_ptr().cast(), len)),
                "q8" => Weights::Q8(
                    std::slice::from_raw_parts(bytes.as_ptr().cast(), len),
                    std::slice::from_raw_parts(
                        bytes[aligned(len).unwrap()..].as_ptr().cast(),
                        rows,
                    ),
                ),
                "q4_0" => {
                    let groups = rows * cols.div_ceil(32);
                    let offset = aligned(groups * 16).unwrap();
                    Weights::Q4(
                        bytes[..groups * 16].as_chunks::<16>().0,
                        std::slice::from_raw_parts(bytes[offset..].as_ptr().cast(), groups),
                    )
                }
                _ => unreachable!("frequency is not an inference tensor"),
            }
        };
        Matrix { rows, cols, data }
    }
    pub fn vec(&self, name: &str) -> Vec<f32> {
        let w = self.matrix(name);
        let mut v = vec![0.0; w.rows * w.cols];
        for (i, row) in v.chunks_exact_mut(w.cols).enumerate() {
            w.read(i, row);
        }
        v
    }
    pub fn scalar(&self, name: &str) -> f32 {
        self.vec(name)[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_layout() {
        assert_eq!(aligned(0).unwrap(), 0);
        assert_eq!(aligned(65).unwrap(), 128);
        assert!(aligned(usize::MAX).is_err());
        assert_eq!(q4_layout(3, 33).unwrap(), (128, 140));
        assert_eq!(q4_layout(2, 1).unwrap(), (64, 68));
        assert!(q4_layout(usize::MAX, 33).is_err());
        assert!(q4_layout(1, usize::MAX).is_ok());
        assert!(q4_layout(2, usize::MAX).is_err());
        assert!(range(usize::MAX - 3, 5, usize::MAX).is_err());
        assert!(count(&[usize::MAX, 2]).is_err());
    }
}
