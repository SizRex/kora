//! KORA2 v2. The mapping is immutable for the lifetime of all tensor views.
use crate::math::{Kernel, Matrix, Weights};
use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::OpenOptions;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"KORA2\0\0\0";
const PREFIX: usize = 64;
const MAX_HEADER: usize = 4 << 20;
const MAX_IMAGE: u64 = 8 << 30;

#[derive(Clone, Debug, Deserialize)]
pub struct Topology {
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    pub embedding_rows: usize,
    pub bos_id: usize,
    pub missing_history: usize,
    pub context: usize,
    pub theta: f32,
    pub rms_eps: f32,
    pub dense_widths: Vec<usize>,
    pub moe_layers: Vec<usize>,
    pub n_experts: usize,
    pub expert_width: usize,
    pub top_k: usize,
    pub engram_sites: Vec<usize>,
    pub engram_heads: usize,
    pub engram_moduli: [usize; 2],
    pub engram_slice: usize,
    pub sem_sites: Vec<usize>,
    pub sem_heads: usize,
    pub sem_side: usize,
    pub sem_key: usize,
    pub sem_value: usize,
    pub sem_lambda: f32,
    pub sem_tie: f32,
    pub depth_ckpts: Vec<usize>,
    pub g3_backout: [usize; 3],
    pub post_dims: Vec<usize>,
    pub dual_copy_heads: usize,
    pub has_mtp: bool,
    #[serde(default)]
    pub has_flash: bool,
    pub mtp_width: usize,
}

impl Topology {
    pub fn head(&self) -> usize {
        self.d_model / self.n_heads
    }
    pub fn kv(&self) -> usize {
        self.head() * self.n_kv_heads
    }
    pub fn memory(&self) -> usize {
        self.engram_slice * self.engram_heads
    }
    pub fn sem_read(&self) -> usize {
        self.sem_heads * self.sem_value
    }
    pub fn max_ff(&self) -> usize {
        self.dense_widths
            .iter()
            .copied()
            .max()
            .unwrap()
            .max(self.expert_width)
            .max(self.mtp_width)
    }
    fn validate(&self) -> Result<()> {
        let d = self.d_model;
        let l = self.n_layers;
        ensure!(
            (4..=64).contains(&l) && (4..=4096).contains(&d),
            "unsupported model size"
        );
        ensure!(
            (1..=128).contains(&self.n_heads)
                && self.n_kv_heads > 0
                && self.n_heads.is_multiple_of(self.n_kv_heads)
                && d.is_multiple_of(4 * self.n_heads)
                && self.theta.is_finite()
                && self.theta >= 1.0
                && self.rms_eps == 1e-5,
            "invalid GQA, RoPE or RMS configuration"
        );
        ensure!(
            (9..=65536).contains(&self.vocab_size)
                && (self.bos_id == self.vocab_size || self.bos_id == 0)
                && self.embedding_rows == self.vocab_size + usize::from(self.bos_id != 0)
                && self.missing_history == self.embedding_rows,
            "invalid token layout"
        );
        ensure!(
            (1..=16384).contains(&self.context)
                && self.context * (l + usize::from(self.has_mtp)) * self.kv() <= (1 << 27),
            "unsupported KV capacity"
        );
        ensure!(
            self.dense_widths.len() == l
                && self.post_dims.len() == l
                && self.dense_widths.iter().all(|n| (1..=32768).contains(n))
                && self.post_dims.iter().all(|n| (1..=d).contains(n))
                && self.top_k == 2
                && (2..=256).contains(&self.n_experts)
                && (1..=8192).contains(&self.expert_width)
                && self.mtp_width <= 32768
                && (self.mtp_width > 0 || self.has_flash) == self.has_mtp
                && (!self.has_flash || (self.depth_ckpts.len() == 5 && self.bos_id == 0)),
            "invalid feed-forward widths or routing"
        );
        for sites in [
            &self.moe_layers,
            &self.engram_sites,
            &self.sem_sites,
            &self.depth_ckpts,
        ] {
            ensure!(
                !sites.is_empty()
                    && sites.windows(2).all(|p| p[0] < p[1])
                    && sites.last().copied().unwrap() < l,
                "invalid or unordered layer sites"
            );
        }
        ensure!(
            self.depth_ckpts.len() >= 4
                && self.depth_ckpts[0] == 0
                && self.g3_backout == self.depth_ckpts[1..4],
            "invalid G3 taps"
        );
        ensure!(
            self.dual_copy_heads == 2
                && self.engram_heads == 8
                && self
                    .engram_moduli
                    .iter()
                    .all(|n| (1..=(1 << 24)).contains(n))
                && (1..=512).contains(&self.engram_slice)
                && (1..=32).contains(&self.sem_heads)
                && (4..=1024).contains(&self.sem_side)
                && self.sem_side.is_power_of_two()
                && (8..=256).contains(&self.sem_key)
                && (1..=1024).contains(&self.sem_value)
                && self.sem_lambda.is_finite()
                && (0.0..=1.0).contains(&self.sem_tie),
            "invalid memory shape"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Deserialize)]
pub enum Dtype {
    #[serde(rename = "FP32")]
    F32,
    #[serde(rename = "BF16")]
    Bf16,
    #[serde(rename = "Q8_0")]
    Q8,
    #[serde(rename = "Q4_0")]
    Q4,
}

#[derive(Deserialize)]
struct Descriptor {
    dtype: Dtype,
    offset: usize,
    nbytes: usize,
    shape: Vec<usize>,
    crc32: String,
    #[serde(skip)]
    tiled: bool,
}

#[derive(Deserialize)]
struct Engram {
    hashes: [[[u64; 3]; 4]; 2],
}

#[derive(Deserialize)]
struct FlashHeader {
    family: String,
    proposals: usize,
    history: usize,
    tap_ids: Vec<usize>,
    tap_stage: String,
    ffn: usize,
    hints: bool,
    tied_output: String,
    heads: usize,
    kv: usize,
    head_dim: usize,
    tokenizer_sha256: Option<String>,
}

#[derive(Deserialize)]
struct Header {
    format: String,
    version: u32,
    architecture: String,
    mode: Dtype,
    tied_output: String,
    tokenizer_sha256: Option<String>,
    koraflash: Option<FlashHeader>,
    topology: Topology,
    engram: Engram,
    tensors: BTreeMap<String, Descriptor>,
}

pub struct Image {
    map: Mmap,
    header: Header,
    base: usize,
}

fn aligned(n: usize) -> usize {
    (n + 63) & !63
}

fn check_header(bytes: &[u8]) -> Result<(Header, usize)> {
    ensure!(
        cfg!(target_endian = "little") && usize::BITS == 64,
        "requires a 64-bit little-endian host"
    );
    ensure!(
        bytes.len() >= PREFIX && &bytes[..8] == MAGIC,
        "bad KORA2 magic"
    );
    let word = |i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    let long = |i| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
    ensure!(word(8) == 2, "unsupported KORA2 version");
    let hlen = word(12) as usize;
    let base = long(16) as usize;
    ensure!(
        hlen <= MAX_HEADER
            && long(24) == bytes.len() as u64
            && base == aligned(PREFIX + hlen)
            && base < bytes.len()
            && bytes.len().is_multiple_of(64),
        "invalid KORA2 length or alignment"
    );
    ensure!(
        Sha256::digest(&bytes[PREFIX..])[..] == bytes[32..64],
        "KORA2 SHA-256 mismatch"
    );
    let header: Header =
        serde_json::from_slice(&bytes[PREFIX..PREFIX + hlen]).context("KORA2 JSON")?;
    ensure!(
        header.format == "KORA2"
            && header.version == 2
            && header.tied_output == "emb.weight"
            && matches!(
                header.architecture.as_str(),
                "kora-v2.7-relu2" | "kora-v2.7plus-relu2"
            ),
        "unsupported architecture"
    );
    header.topology.validate()?;
    let c = &header.topology;
    ensure!(
        header.koraflash.is_some() == c.has_flash,
        "missing or unexpected KoraFlash sidecar"
    );
    if let Some(f) = &header.koraflash {
        ensure!(
            f.family == "koraflash_masked_block_v1"
                && f.proposals == 1
                && f.history == 256
                && f.tap_ids == c.depth_ckpts
                && f.tap_stage == "pre_route_rms0"
                && f.ffn == 2 * c.d_model
                && f.heads == c.n_heads
                && f.kv == c.n_kv_heads
                && f.head_dim == c.head()
                && !f.hints
                && f.tied_output == "emb.weight"
                && f.tokenizer_sha256 == header.tokenizer_sha256,
            "incompatible KoraFlash contract"
        );
    }
    ensure!(
        header
            .engram
            .hashes
            .iter()
            .flatten()
            .flatten()
            .all(|v| *v <= i32::MAX as u64),
        "hash constant outside the signed 31-bit domain"
    );
    let mut records: Vec<_> = header.tensors.iter().collect();
    records.sort_unstable_by_key(|(_, r)| r.offset);
    let mut next = 0;
    for (name, r) in records {
        ensure!(
            r.offset == next && r.nbytes > 0 && r.nbytes <= bytes.len() - base - next,
            "invalid range or overlapping tensor {name}"
        );
        let data = &bytes[base + next..base + next + r.nbytes];
        ensure!(
            r.crc32.len() == 8 && u32::from_str_radix(&r.crc32, 16)? == crc32fast::hash(data),
            "CRC32 mismatch for {name}"
        );
        next += aligned(r.nbytes);
    }
    ensure!(base + next == bytes.len(), "unreferenced data in image");
    Ok((header, base))
}

/// Convert sixteen adjoining output channels to columns of sixteen bytes.
/// An input-only BOS row stays in its original format after the full panels.
pub(crate) fn pack16(data: &mut [u8], scales: &mut [u16], blocks: usize) {
    let mut tile = vec![0u8; 256 * blocks];
    let mut group = vec![0u16; 16 * blocks];
    for (bytes, s) in data
        .chunks_exact_mut(256 * blocks)
        .zip(scales.chunks_exact_mut(16 * blocks))
    {
        tile.copy_from_slice(bytes);
        group.copy_from_slice(s);
        for b in 0..blocks {
            for j in 0..16 {
                for lane in 0..16 {
                    bytes[b * 256 + j * 16 + lane] = tile[(lane * blocks + b) * 16 + j];
                }
                s[b * 16 + j] = group[j * blocks + b];
            }
        }
    }
}

impl Image {
    /// Keep the file immutable while mapped. The exporter publishes by atomic rename.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_for(path, Kernel::select("auto")?)
    }

    pub fn open_for(path: &Path, kernel: Kernel) -> Result<Self> {
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(1); // FILE_SHARE_READ
        }
        let file = options.open(path).context("open model")?;
        ensure!(
            (PREFIX as u64..=MAX_IMAGE).contains(&file.metadata()?.len()),
            "invalid file size"
        );
        // SAFETY: this is a read-only file mapping. Writers must replace the file
        // atomically, never mutate a mapped inode in place.
        let map = unsafe { Mmap::map(&file)? };
        let (mut header, base) = check_header(&map)?;
        if kernel != Kernel::Avx512 || header.mode != Dtype::Q4 {
            return Ok(Self { map, header, base });
        }
        // All integrity checks cover the original bytes. Repack only private,
        // copy-on-write pages and make the result read-only before exposure.
        drop(map);
        // SAFETY: same immutable file handle. MAP_PRIVATE/PAGE_WRITECOPY
        // prevents any update from propagating to the stored KORA2 image.
        let mut private = unsafe { memmap2::MmapOptions::new().map_copy(&file)? };
        for (name, desc) in &mut header.tensors {
            if desc.dtype != Dtype::Q4 || desc.shape.len() < 2 {
                continue;
            }
            let last = desc.shape.len() - 1;
            let cols = desc.shape[last];
            if !(32..=8192).contains(&cols)
                || !cols.is_multiple_of(32)
                || (!desc.shape[last - 1].is_multiple_of(16) && name != "emb.weight")
            {
                continue;
            }
            let rows = desc.shape[..last]
                .iter()
                .try_fold(1usize, |x, &v| x.checked_mul(v))
                .context("Q4 row count overflow")?;
            ensure!(rows <= desc.nbytes / 16, "invalid Q4 row count");
            let blocks = rows * (cols / 32);
            ensure!(
                aligned(blocks * 16) + blocks * 2 == desc.nbytes,
                "incorrect Q4 size"
            );
            let off = base + desc.offset;
            let (data, scales) = private[off..off + desc.nbytes].split_at_mut(aligned(blocks * 16));
            pack16(
                &mut data[..blocks * 16],
                bytemuck::cast_slice_mut(scales),
                cols / 32,
            );
            desc.tiled = true;
        }
        let map = private.make_read_only()?;
        Ok(Self { map, header, base })
    }
    pub fn config(&self) -> &Topology {
        &self.header.topology
    }
    pub fn hashes(&self) -> &[[[u64; 3]; 4]; 2] {
        &self.header.engram.hashes
    }
    pub fn tokenizer_sha256(&self) -> Option<&str> {
        self.header.tokenizer_sha256.as_deref()
    }
    pub fn mode(&self) -> &'static str {
        match self.header.mode {
            Dtype::F32 => "FP32",
            Dtype::Bf16 => "BF16",
            Dtype::Q8 => "Q8_0",
            Dtype::Q4 => "Q4_0",
        }
    }
    pub fn bytes(&self) -> usize {
        self.map.len()
    }
    pub(crate) fn loader(&self) -> Loader<'_> {
        Loader {
            image: self,
            loaded: HashSet::new(),
        }
    }
}

/// Shape expectations come from the checked topology, never from untrusted products.
pub(crate) struct Loader<'a> {
    image: &'a Image,
    loaded: HashSet<&'a str>,
}

impl<'a> Loader<'a> {
    fn get(&mut self, key: &str, shape: &[usize]) -> Result<(Dtype, &'a [u8])> {
        let (name, desc) = self
            .image
            .header
            .tensors
            .get_key_value(key)
            .with_context(|| format!("missing tensor {key}"))?;
        ensure!(
            desc.shape == shape,
            "shape of {key} is {:?}, expected {shape:?}",
            desc.shape
        );
        self.loaded.insert(name);
        let start = self.image.base + desc.offset;
        Ok((desc.dtype, &self.image.map[start..start + desc.nbytes]))
    }
    pub fn floats(&mut self, key: &str, shape: &[usize]) -> Result<&'a [f32]> {
        let (kind, data) = self.get(key, shape)?;
        ensure!(
            kind == Dtype::F32 && data.len() == 4 * shape.iter().product::<usize>(),
            "expected FP32 {key}"
        );
        let values: &[f32] = bytemuck::cast_slice(data);
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "nonfinite control {key}"
        );
        Ok(values)
    }
    pub fn scalar(&mut self, key: &str) -> Result<f32> {
        Ok(self.floats(key, &[])?[0])
    }
    pub fn matrix(&mut self, key: &str, shape: &[usize]) -> Result<Matrix<'a>> {
        let (kind, data) = self.get(key, shape)?;
        let cols = *shape.last().unwrap();
        let rows = shape[..shape.len() - 1].iter().product::<usize>();
        let len = rows * cols;
        let size = match kind {
            Dtype::F32 => len * 4,
            Dtype::Bf16 => len * 2,
            Dtype::Q8 => aligned(len) + rows * 4,
            Dtype::Q4 => {
                let b = rows * cols.div_ceil(32);
                aligned(b * 16) + b * 2
            }
        };
        ensure!(size == data.len(), "incorrect encoded size for {key}");
        let weights = match kind {
            Dtype::F32 => Weights::F32(bytemuck::cast_slice(data)),
            Dtype::Bf16 => Weights::Bf16(bytemuck::cast_slice(data)),
            Dtype::Q8 => Weights::Q8(
                bytemuck::cast_slice(&data[..len]),
                bytemuck::cast_slice(&data[aligned(len)..]),
            ),
            Dtype::Q4 => {
                let packed = rows * cols.div_ceil(32) * 16;
                Weights::Q4(
                    &data[..packed],
                    bytemuck::cast_slice(&data[aligned(packed)..]),
                )
            }
        };
        let finite = match weights {
            Weights::F32(values) => values.iter().all(|v| v.is_finite()),
            Weights::Bf16(values) => values.iter().all(|&v| v & 0x7f80 != 0x7f80),
            Weights::Q8(_, scales) => scales.iter().all(|&s| s.is_finite() && s > 0.),
            Weights::Q4(_, scales) => scales.iter().all(|&s| s & 0x7c00 != 0x7c00),
        };
        ensure!(finite, "invalid weight or scale in {key}");
        let mat = Matrix::new(rows, cols, weights);
        Ok(if self.image.header.tensors[key].tiled {
            mat.tiled()
        } else {
            mat
        })
    }
    pub fn finish(self) -> Result<()> {
        if let Some(key) = self
            .image
            .header
            .tensors
            .keys()
            .find(|k| !self.loaded.contains(k.as_str()))
        {
            bail!("unrecognized tensor {key}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_bad_prefix_before_parsing() {
        assert!(check_header(&[]).is_err());
        let mut b = [0; 128];
        b[..8].copy_from_slice(MAGIC);
        b[8] = 2;
        b[16..24].fill(255);
        assert!(check_header(&b).is_err());
    }
}
