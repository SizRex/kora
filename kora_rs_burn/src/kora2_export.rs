//! Native zero-dependency KORA2 v2 exporter (`FP32`, `BF16`, `Q8_0`, `Q4_0`) for
//! `KoraModel` (`ArchMode::Full`) + `KoraLoadStates`.
//!
//! Produces 64-byte aligned, per-tensor IEEE CRC32 and full-payload FIPS 180-4 SHA-256 checksummed
//! `KORA2\0\0\0` v2 images matching `kora_rs_v27/export_kora_v27.py` byte-for-byte that pass every
//! validation check in `kora_rs_v27::format::Image::open` and load directly in `kora-rs-v27`
//! (`parity`, `generate`, `bench`, `serve`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use burn::module::Param;
use burn::nn::RmsNorm;
use burn::tensor::Tensor;

use crate::config::{ArchMode, EPS_F32, KoraConfig};
use crate::dynamics::KoraLoadStates;
use crate::layers::AmpLinear;
use crate::model::KoraModel;

const KORA2_MAGIC: &[u8; 8] = b"KORA2\0\0\0";
const KORA2_VERSION: u32 = 2;
const PREFIX_LEN: usize = 64;
const MAX_HEADER_LEN: usize = 4 << 20;
const MAX_IMAGE_BYTES: u64 = 8 << 30;
const ZERO_PAD_64: [u8; 64] = [0u8; 64];

/// Exact salted N2 Engram hash constants matching `memory.rs` and `kora_rs_v27/export_kora_v27.py`.
const ENGRAM_HASHES: [[[u64; 3]; 4]; 2] = [
    [
        [7639, 1_000_003, 2_000_000_011],
        [29717, 1_000_033, 2_000_000_033],
        [53411, 1_000_037, 2_000_000_063],
        [79193, 1_000_039, 2_000_000_087],
    ],
    [
        [9157, 1_000_003, 2_000_000_089],
        [41611, 1_000_033, 2_000_000_099],
        [67801, 1_000_037, 2_000_000_137],
        [95203, 1_000_081, 2_000_000_141],
    ],
];

const SPECIAL_TOKENS: [&str; 8] = [
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<think>",
    "</think>",
];

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Supported KORA2 v2 weight storage / quantization modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Kora2Mode {
    Fp32,
    Bf16,
    Q8_0,
    Q4_0,
}

impl Kora2Mode {
    #[allow(dead_code)]
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp32" | "f32" | "float32" => Ok(Self::Fp32),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "q8_0" | "q8" | "int8" => Ok(Self::Q8_0),
            "q4_0" | "q4" | "int4" => Ok(Self::Q4_0),
            _ => Err(format!(
                "unsupported KORA2 mode '{s}' (expected fp32, bf16, q8_0, or q4_0)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "FP32",
            Self::Bf16 => "BF16",
            Self::Q8_0 => "Q8_0",
            Self::Q4_0 => "Q4_0",
        }
    }
}

#[inline]
fn aligned64(n: usize) -> Result<usize, String> {
    n.checked_add(63)
        .map(|v| v & !63)
        .ok_or_else(|| "KORA2 alignment overflow".to_string())
}

// ---------------------------------------------------------------------------
// Pure-std IEEE-754 RNE BF16 / FP16 bit converters & KORA2 storage encoders
// ---------------------------------------------------------------------------

/// Exact IEEE-754 round-to-nearest-even conversion from `f32` to `bf16` raw bits.
///
/// Handles ±0, subnormals, normal numbers, tie-to-even rounding, overflow to ±Inf,
/// ±Inf preservation, and quiet-NaN canonicalization.
#[inline]
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits > 0x7F80_0000 {
        // NaN: force quiet bit so signaling NaNs with low payload bits never become Inf.
        return ((bits >> 16) as u16) | 0x0040;
    }
    if abs_bits == 0x7F80_0000 {
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF_u32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Exact IEEE-754 round-to-nearest-even conversion from `f32` to `f16` (binary16) raw bits.
///
/// Handles ±0, subnormals (including carry into `0x0400` at `1023.5 * 2^-24`),
/// normal numbers, tie-to-even rounding, overflow to ±Inf at `|x| >= 65520.0`, ±Inf, and qNaN.
#[inline]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    if exp > 142 {
        return sign | 0x7C00;
    }

    if exp >= 113 {
        let h_exp = (exp - 112) as u32;
        let h_mant = mant >> 13;
        let rem = mant & 0x1FFF;
        let round_up = u32::from(rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0));
        return sign | (((h_exp << 10) | h_mant) + round_up) as u16;
    }

    if exp >= 102 {
        let sig = 0x0080_0000_u32 | mant;
        let shift = (126 - exp) as u32; // 14..=24
        let q = sig >> shift;
        let half = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        let round_up = u32::from(rem > half || (rem == half && (q & 1) != 0));
        return sign | ((q + round_up) as u16);
    }

    sign
}

/// Exact IEEE-754 widening from `f16` (binary16) raw bits to `f32` (matches `kora_rs_v27::math::half`).
#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let magnitude = u32::from(bits & 0x7FFF);
    let sign = u32::from(bits & 0x8000) << 16;
    match magnitude {
        0..=1023 => f32::from_bits(sign | ((magnitude as f32 * (1.0 / 16_777_216.0)).to_bits())),
        0x7C00.. => f32::from_bits(sign | 0x7F80_0000 | ((magnitude & 1023) << 13)),
        _ => f32::from_bits(sign | ((magnitude + (112 << 10)) << 13)),
    }
}

#[inline]
fn is_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// Per-tensor storage dtype policy matching `kora_rs_v27/export_kora_v27.py::storage(name, mode)`
/// with default `engram=None`.
fn storage_dtype(name: &str, mode: Kora2Mode) -> Kora2Mode {
    if mode == Kora2Mode::Fp32 {
        return Kora2Mode::Fp32;
    }
    if name.starts_with("memory.tables.") {
        return if mode == Kora2Mode::Bf16 {
            Kora2Mode::Bf16
        } else {
            Kora2Mode::Q8_0
        };
    }
    if matches!(
        name,
        "emb.weight" | "bank.values.weight" | "mtp.fuse.weight" | "flash.fuse.weight"
    ) || name.starts_with("memory.out.")
        || name.ends_with(".experts.up")
        || name.ends_with(".experts.down")
    {
        return mode;
    }
    if let Some(stem) = name.strip_suffix(".weight")
        && let Some((prefix, proj)) = stem.rsplit_once('.')
    {
        let is_block_prefix = prefix == "mtp.block"
            || prefix == "flash.block"
            || prefix.strip_prefix("layers.").is_some_and(is_ascii_digits);
        if is_block_prefix && matches!(proj, "q" | "kv" | "out" | "up" | "down") {
            return mode;
        }
        if prefix
            .strip_prefix("semantic.")
            .is_some_and(is_ascii_digits)
            && matches!(proj, "query" | "out")
        {
            return mode;
        }
    }
    // The per-head output gate, semantic keys, router, pointer, norms, and other controls stay FP32.
    Kora2Mode::Fp32
}

/// Exact payload byte length for a tensor of `shape` encoded as `dtype`
/// (matches `export_kora_v27.py::byte_count` and `kora_rs_v27/src/format.rs`).
fn encoded_byte_count(shape: &[usize], dtype: Kora2Mode) -> Result<usize, String> {
    let numel = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| "KORA2 element count overflow".to_string())?;
    if numel == 0 {
        return Err("zero-element tensor is invalid in KORA2".to_string());
    }
    match dtype {
        Kora2Mode::Fp32 => numel
            .checked_mul(4)
            .ok_or_else(|| "KORA2 FP32 byte length overflow".to_string()),
        Kora2Mode::Bf16 => numel
            .checked_mul(2)
            .ok_or_else(|| "KORA2 BF16 byte length overflow".to_string()),
        Kora2Mode::Q8_0 => {
            let cols = *shape.last().unwrap_or(&1);
            let rows = numel / cols;
            let data_span = aligned64(numel)?;
            let scale_bytes = rows
                .checked_mul(4)
                .ok_or_else(|| "KORA2 Q8_0 scale byte overflow".to_string())?;
            data_span
                .checked_add(scale_bytes)
                .ok_or_else(|| "KORA2 Q8_0 total byte overflow".to_string())
        }
        Kora2Mode::Q4_0 => {
            let cols = *shape.last().unwrap_or(&1);
            let rows = numel / cols;
            let blocks_per_row = cols.div_ceil(32);
            let blocks = rows
                .checked_mul(blocks_per_row)
                .ok_or_else(|| "KORA2 Q4_0 block count overflow".to_string())?;
            let packed_bytes = blocks
                .checked_mul(16)
                .ok_or_else(|| "KORA2 Q4_0 packed byte overflow".to_string())?;
            let data_span = aligned64(packed_bytes)?;
            let scale_bytes = blocks
                .checked_mul(2)
                .ok_or_else(|| "KORA2 Q4_0 scale byte overflow".to_string())?;
            data_span
                .checked_add(scale_bytes)
                .ok_or_else(|| "KORA2 Q4_0 total byte overflow".to_string())
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-std IEEE 802.3 CRC32 (matches `zlib.crc32` and `crc32fast::hash`)
// ---------------------------------------------------------------------------

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

struct Crc32 {
    state: u32,
}

impl Crc32 {
    fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    fn update(&mut self, bytes: &[u8]) {
        let mut crc = self.state;
        for &b in bytes {
            let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
            crc = (crc >> 8) ^ CRC32_TABLE[idx];
        }
        self.state = crc;
    }

    fn finalize(self) -> u32 {
        !self.state
    }
}

// ---------------------------------------------------------------------------
// Pure-std FIPS 180-4 SHA-256 (matches `sha2::Sha256` and `hashlib.sha256`)
// ---------------------------------------------------------------------------

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (word, &bytes) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(bytes);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (dst, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *dst = word.to_be_bytes();
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Minimal deterministic RFC 8259 JSON serializer (sorted keys, no NaN/Inf)
// ---------------------------------------------------------------------------

enum JsonVal {
    Null,
    Bool(bool),
    Uint(u64),
    Float(f32),
    Str(String),
    Array(Vec<JsonVal>),
    Object(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn str(s: impl Into<String>) -> Self {
        Self::Str(s.into())
    }

    fn usize(v: usize) -> Self {
        Self::Uint(v as u64)
    }

    fn usize_arr(vals: &[usize]) -> Self {
        Self::Array(vals.iter().map(|&v| Self::usize(v)).collect())
    }

    fn f32_arr(vals: &[f32]) -> Self {
        Self::Array(vals.iter().map(|&v| Self::Float(v)).collect())
    }

    fn str_arr(vals: &[&str]) -> Self {
        Self::Array(vals.iter().map(|&s| Self::str(s)).collect())
    }

    fn obj(entries: impl IntoIterator<Item = (&'static str, JsonVal)>) -> Self {
        let mut map = BTreeMap::new();
        for (k, v) in entries {
            map.insert(k.to_string(), v);
        }
        Self::Object(map)
    }

    fn to_compact_string(&self) -> Result<String, String> {
        let mut out = String::new();
        self.write_to(&mut out)?;
        Ok(out)
    }

    fn write_to(&self, out: &mut String) -> Result<(), String> {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Uint(u) => {
                let _ = write!(out, "{u}");
            }
            Self::Float(f) => {
                if !f.is_finite() {
                    return Err(format!("nonfinite float in KORA2 JSON header: {f}"));
                }
                let v = if *f == 0.0 { 0.0 } else { *f };
                let _ = write!(out, "{v:?}");
            }
            Self::Str(s) => write_json_str(out, s),
            Self::Array(items) => {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_to(out)?;
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_json_str(out, k);
                    out.push(':');
                    v.write_to(out)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }
}

fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// ---------------------------------------------------------------------------
// KORA2 v2 Topology validation (mirrors `kora_rs_v27/src/format.rs` 1-to-1)
// ---------------------------------------------------------------------------

struct KoraTopology {
    d_model: usize,
    n_layers: usize,
    n_heads: usize,
    n_kv_heads: usize,
    vocab_size: usize,
    embedding_rows: usize,
    bos_id: usize,
    missing_history: usize,
    context: usize,
    theta: f32,
    rms_eps: f32,
    dense_widths: Vec<usize>,
    moe_layers: Vec<usize>,
    n_experts: usize,
    expert_width: usize,
    top_k: usize,
    engram_sites: Vec<usize>,
    engram_heads: usize,
    engram_moduli: [usize; 2],
    engram_slice: usize,
    sem_sites: Vec<usize>,
    sem_heads: usize,
    sem_side: usize,
    sem_key: usize,
    sem_value: usize,
    sem_lambda: f32,
    sem_tie: f32,
    depth_ckpts: Vec<usize>,
    g3_backout: [usize; 3],
    post_dims: Vec<usize>,
    dual_copy_heads: usize,
    has_mtp: bool,
    has_flash: bool,
    mtp_width: usize,
}

impl KoraTopology {
    fn from_config(cfg: &KoraConfig) -> Result<Self, String> {
        if cfg.arch != ArchMode::Full {
            return Err(format!(
                "KORA2 v2 export requires ArchMode::Full, got {:?}",
                cfg.arch
            ));
        }
        if cfg.depth_stride == 0 {
            return Err("depth_stride must be > 0".to_string());
        }
        if !cfg.mem.is_multiple_of(4) {
            return Err(format!("cfg.mem ({}) must be divisible by 4", cfg.mem));
        }

        let bos_id = cfg.bos_id as usize;
        let (vocab_size, embedding_rows) = if bos_id == 0 {
            (cfg.vocab, cfg.vocab)
        } else if bos_id.checked_add(1) == Some(cfg.vocab) {
            // Input-only BOS convention (e.g., arena_25m: vocab=16385, bos_id=16384 -> V=16384, emb_rows=16385)
            (bos_id, cfg.vocab)
        } else {
            return Err(format!(
                "unsupported token layout for KORA2 v2: vocab={}, bos_id={} (expected bos_id == 0 or bos_id + 1 == vocab)",
                cfg.vocab, bos_id
            ));
        };
        let missing_history = embedding_rows;

        let depth_ckpts = cfg.anchors();
        if depth_ckpts.len() < 4 || depth_ckpts[0] != 0 {
            return Err(format!(
                "invalid G3 depth checkpoints {:?} (requires len >= 4 starting at 0)",
                depth_ckpts
            ));
        }
        let g3_backout = [depth_ckpts[1], depth_ckpts[2], depth_ckpts[3]];
        let moe_layers = cfg.routed_sites();
        let dense_widths: Vec<usize> = (0..cfg.layers)
            .map(|i| if cfg.is_routed(i) { cfg.shared } else { cfg.ff })
            .collect();

        let topo = Self {
            d_model: cfg.d,
            n_layers: cfg.layers,
            n_heads: cfg.heads,
            n_kv_heads: cfg.kv,
            vocab_size,
            embedding_rows,
            bos_id,
            missing_history,
            context: cfg.context,
            theta: cfg.theta,
            rms_eps: EPS_F32,
            dense_widths,
            moe_layers,
            n_experts: cfg.experts,
            expert_width: cfg.expert_width,
            top_k: cfg.top_k,
            engram_sites: cfg.static_layers.clone(),
            engram_heads: 8,
            engram_moduli: [cfg.bi, cfg.tri],
            engram_slice: cfg.mem / 4,
            sem_sites: cfg.readers.clone(),
            sem_heads: cfg.sem_heads,
            sem_side: cfg.sem_side,
            sem_key: cfg.sem_key,
            sem_value: cfg.sem_value,
            sem_lambda: cfg.sem_lambda,
            sem_tie: 0.0,
            depth_ckpts,
            g3_backout,
            post_dims: vec![cfg.d; cfg.layers],
            dual_copy_heads: 2,
            has_mtp: false,
            has_flash: false,
            mtp_width: 0,
        };
        topo.validate()?;
        Ok(topo)
    }

    fn head(&self) -> usize {
        self.d_model / self.n_heads
    }

    fn kv_dim(&self) -> usize {
        self.head() * self.n_kv_heads
    }

    fn memory_dim(&self) -> usize {
        self.engram_slice * self.engram_heads
    }

    fn sem_read_dim(&self) -> usize {
        self.sem_heads * self.sem_value
    }

    fn validate(&self) -> Result<(), String> {
        let d = self.d_model;
        let l = self.n_layers;
        if !(4..=64).contains(&l) || !(4..=4096).contains(&d) {
            return Err(format!("unsupported KORA2 model size: L={l}, d={d}"));
        }
        if !(1..=128).contains(&self.n_heads)
            || self.n_kv_heads == 0
            || !self.n_heads.is_multiple_of(self.n_kv_heads)
            || !d.is_multiple_of(4 * self.n_heads)
            || !self.theta.is_finite()
            || self.theta < 1.0
            || self.rms_eps != 1e-5
        {
            return Err("invalid GQA, RoPE, or RMS configuration for KORA2 v2".to_string());
        }
        if !(9..=65536).contains(&self.vocab_size)
            || !(self.bos_id == self.vocab_size || self.bos_id == 0)
            || self.embedding_rows != self.vocab_size + usize::from(self.bos_id != 0)
            || self.missing_history != self.embedding_rows
        {
            return Err("invalid token layout for KORA2 v2".to_string());
        }
        if !(1..=16384).contains(&self.context)
            || self.context * (l + usize::from(self.has_mtp)) * self.kv_dim() > (1 << 27)
        {
            return Err("unsupported KV capacity for KORA2 v2".to_string());
        }
        if self.dense_widths.len() != l
            || self.post_dims.len() != l
            || !self.dense_widths.iter().all(|n| (1..=32768).contains(n))
            || !self.post_dims.iter().all(|n| (1..=d).contains(n))
            || self.top_k != 2
            || !(2..=256).contains(&self.n_experts)
            || !(1..=8192).contains(&self.expert_width)
            || self.mtp_width > 32768
            || (self.mtp_width > 0 || self.has_flash) != self.has_mtp
        {
            return Err("invalid feed-forward widths or MoE routing for KORA2 v2".to_string());
        }
        for (label, sites) in [
            ("moe_layers", &self.moe_layers),
            ("engram_sites", &self.engram_sites),
            ("sem_sites", &self.sem_sites),
            ("depth_ckpts", &self.depth_ckpts),
        ] {
            if sites.is_empty()
                || !sites.windows(2).all(|p| p[0] < p[1])
                || sites.last().copied().unwrap_or(l) >= l
            {
                return Err(format!("invalid or unordered {label} sites: {sites:?}"));
            }
        }
        if self.depth_ckpts.len() < 4
            || self.depth_ckpts[0] != 0
            || self.g3_backout != self.depth_ckpts[1..4]
        {
            return Err("invalid G3 backout taps".to_string());
        }
        if self.dual_copy_heads != 2
            || self.engram_heads != 8
            || !self
                .engram_moduli
                .iter()
                .all(|n| (1..=(1 << 24)).contains(n))
            || !(1..=512).contains(&self.engram_slice)
            || !(1..=32).contains(&self.sem_heads)
            || !(4..=1024).contains(&self.sem_side)
            || !self.sem_side.is_power_of_two()
            || !(8..=256).contains(&self.sem_key)
            || !(1..=1024).contains(&self.sem_value)
            || !self.sem_lambda.is_finite()
            || !(0.0..=1.0).contains(&self.sem_tie)
        {
            return Err("invalid memory topology for KORA2 v2".to_string());
        }
        Ok(())
    }

    fn to_json(&self) -> JsonVal {
        JsonVal::obj([
            ("d_model", JsonVal::usize(self.d_model)),
            ("n_layers", JsonVal::usize(self.n_layers)),
            ("n_heads", JsonVal::usize(self.n_heads)),
            ("n_kv_heads", JsonVal::usize(self.n_kv_heads)),
            ("vocab_size", JsonVal::usize(self.vocab_size)),
            ("embedding_rows", JsonVal::usize(self.embedding_rows)),
            ("bos_id", JsonVal::usize(self.bos_id)),
            ("missing_history", JsonVal::usize(self.missing_history)),
            ("context", JsonVal::usize(self.context)),
            ("theta", JsonVal::Float(self.theta)),
            ("rms_eps", JsonVal::Float(self.rms_eps)),
            ("dense_widths", JsonVal::usize_arr(&self.dense_widths)),
            ("moe_layers", JsonVal::usize_arr(&self.moe_layers)),
            ("n_experts", JsonVal::usize(self.n_experts)),
            ("expert_width", JsonVal::usize(self.expert_width)),
            ("top_k", JsonVal::usize(self.top_k)),
            ("engram_sites", JsonVal::usize_arr(&self.engram_sites)),
            ("engram_heads", JsonVal::usize(self.engram_heads)),
            ("engram_moduli", JsonVal::usize_arr(&self.engram_moduli)),
            ("engram_slice", JsonVal::usize(self.engram_slice)),
            ("sem_sites", JsonVal::usize_arr(&self.sem_sites)),
            ("sem_heads", JsonVal::usize(self.sem_heads)),
            ("sem_side", JsonVal::usize(self.sem_side)),
            ("sem_key", JsonVal::usize(self.sem_key)),
            ("sem_value", JsonVal::usize(self.sem_value)),
            ("sem_lambda", JsonVal::Float(self.sem_lambda)),
            ("sem_tie", JsonVal::Float(self.sem_tie)),
            ("depth_ckpts", JsonVal::usize_arr(&self.depth_ckpts)),
            ("g3_backout", JsonVal::usize_arr(&self.g3_backout)),
            ("post_dims", JsonVal::usize_arr(&self.post_dims)),
            ("dual_copy_heads", JsonVal::usize(self.dual_copy_heads)),
            ("has_mtp", JsonVal::Bool(self.has_mtp)),
            ("has_flash", JsonVal::Bool(self.has_flash)),
            ("mtp_width", JsonVal::usize(self.mtp_width)),
        ])
    }
}

struct CrcWriter<'a, W: Write> {
    inner: &'a mut W,
    crc: Crc32,
    written: usize,
}

impl<'a, W: Write> CrcWriter<'a, W> {
    fn new(inner: &'a mut W) -> Self {
        Self {
            inner,
            crc: Crc32::new(),
            written: 0,
        }
    }

    fn write_all(&mut self, bytes: &[u8], name: &str) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        self.crc.update(bytes);
        self.inner
            .write_all(bytes)
            .map_err(|e| format!("failed writing tensor {name}: {e}"))?;
        self.written += bytes.len();
        Ok(())
    }

    fn write_zeros(&mut self, mut count: usize, name: &str) -> Result<(), String> {
        while count > 0 {
            let step = count.min(ZERO_PAD_64.len());
            self.write_all(&ZERO_PAD_64[..step], name)?;
            count -= step;
        }
        Ok(())
    }

    fn finish(self) -> (u32, usize) {
        (self.crc.finalize(), self.written)
    }
}

/// Stream-encode a row-major FP32 tensor in `dtype` (`FP32`, `BF16`, `Q8_0`, `Q4_0`),
/// returning `(crc32, nbytes)` over the exact encoded payload.
fn write_encoded_tensor<W: Write>(
    name: &str,
    values: &[f32],
    shape: &[usize],
    dtype: Kora2Mode,
    writer: &mut W,
    chunk_buf: &mut [u8],
) -> Result<(u32, usize), String> {
    if chunk_buf.len() < 16 {
        return Err("KORA2 encode scratch buffer must be at least 16 bytes".to_string());
    }
    let expected_numel = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format!("element count overflow for tensor {name}"))?;
    if values.len() != expected_numel {
        return Err(format!(
            "element count mismatch for {name}: got {}, expected {expected_numel}",
            values.len()
        ));
    }
    if !values.iter().all(|v| v.is_finite()) {
        return Err(format!("nonfinite float value in tensor {name}"));
    }

    let mut cw = CrcWriter::new(writer);

    match dtype {
        Kora2Mode::Fp32 => {
            let max_elems = (chunk_buf.len() / 4).max(1);
            for f_chunk in values.chunks(max_elems) {
                let nbytes = f_chunk.len() * 4;
                let (chunks, _) = chunk_buf[..nbytes].as_chunks_mut::<4>();
                for (dst, &val) in chunks.iter_mut().zip(f_chunk) {
                    *dst = val.to_le_bytes();
                }
                cw.write_all(&chunk_buf[..nbytes], name)?;
            }
        }
        Kora2Mode::Bf16 => {
            let max_elems = (chunk_buf.len() / 2).max(1);
            for f_chunk in values.chunks(max_elems) {
                let nbytes = f_chunk.len() * 2;
                let (chunks, _) = chunk_buf[..nbytes].as_chunks_mut::<2>();
                for (dst, &val) in chunks.iter_mut().zip(f_chunk) {
                    let bits = f32_to_bf16_bits(val);
                    if (bits & 0x7F80) == 0x7F80 {
                        return Err(format!("BF16 overflow in tensor {name}: {val}"));
                    }
                    *dst = bits.to_le_bytes();
                }
                cw.write_all(&chunk_buf[..nbytes], name)?;
            }
        }
        Kora2Mode::Q8_0 => {
            let cols = *shape.last().unwrap_or(&1);
            if cols == 0 || !values.len().is_multiple_of(cols) {
                return Err(format!("invalid Q8_0 shape {shape:?} for tensor {name}"));
            }
            let rows = values.len() / cols;
            let mut scales = Vec::with_capacity(rows);
            let mut buf_pos = 0usize;

            for row in values.chunks_exact(cols) {
                let max_abs = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let mut scale = max_abs / 127.0f32;
                if scale == 0.0 {
                    scale = 1.0;
                }
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(format!("invalid Q8_0 scale {scale} in tensor {name}"));
                }
                scales.push(scale);

                for &v in row {
                    let q = (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
                    chunk_buf[buf_pos] = q as u8;
                    buf_pos += 1;
                    if buf_pos == chunk_buf.len() {
                        cw.write_all(&chunk_buf[..buf_pos], name)?;
                        buf_pos = 0;
                    }
                }
            }
            if buf_pos > 0 {
                cw.write_all(&chunk_buf[..buf_pos], name)?;
            }

            let packed_bytes = values.len();
            let pad = aligned64(packed_bytes)? - packed_bytes;
            cw.write_zeros(pad, name)?;

            let max_scales = (chunk_buf.len() / 4).max(1);
            for s_chunk in scales.chunks(max_scales) {
                let nbytes = s_chunk.len() * 4;
                let (chunks, _) = chunk_buf[..nbytes].as_chunks_mut::<4>();
                for (dst, &s) in chunks.iter_mut().zip(s_chunk) {
                    *dst = s.to_le_bytes();
                }
                cw.write_all(&chunk_buf[..nbytes], name)?;
            }
        }
        Kora2Mode::Q4_0 => {
            let cols = *shape.last().unwrap_or(&1);
            if cols == 0 || !values.len().is_multiple_of(cols) {
                return Err(format!("invalid Q4_0 shape {shape:?} for tensor {name}"));
            }
            let rows = values.len() / cols;
            let blocks_per_row = cols.div_ceil(32);
            let total_blocks = rows
                .checked_mul(blocks_per_row)
                .ok_or_else(|| format!("Q4_0 block count overflow for tensor {name}"))?;
            let mut scales = Vec::with_capacity(total_blocks);
            let mut buf_pos = 0usize;

            for row in values.chunks_exact(cols) {
                for raw_block in row.chunks(32) {
                    let mut block = [0.0f32; 32];
                    block[..raw_block.len()].copy_from_slice(raw_block);

                    let mut lo = block[0];
                    let mut hi = block[0];
                    for &v in &block[1..] {
                        if v < lo {
                            lo = v;
                        }
                        if v > hi {
                            hi = v;
                        }
                    }
                    // Map the signed extremum to -8; quantize using the actual stored FP16 scale.
                    let extremum = if -lo >= hi { lo } else { hi };
                    let scale_bits = f32_to_f16_bits(extremum * -0.125_f32);
                    if (scale_bits & 0x7C00) == 0x7C00 {
                        return Err(format!("Q4_0 scale overflow in tensor {name}: {extremum}"));
                    }
                    scales.push(scale_bits);

                    let mut denom = f16_bits_to_f32(scale_bits);
                    if denom == 0.0 {
                        denom = 1.0;
                    }

                    let mut q = [0u8; 32];
                    for i in 0..32 {
                        let qi = (block[i] / denom).round_ties_even().clamp(-8.0, 7.0) as i32;
                        q[i] = (qi + 8) as u8;
                    }

                    if buf_pos + 16 > chunk_buf.len() {
                        cw.write_all(&chunk_buf[..buf_pos], name)?;
                        buf_pos = 0;
                    }
                    for j in 0..16 {
                        chunk_buf[buf_pos + j] = q[j] | (q[j + 16] << 4);
                    }
                    buf_pos += 16;
                }
            }
            if buf_pos > 0 {
                cw.write_all(&chunk_buf[..buf_pos], name)?;
            }

            let packed_bytes = total_blocks
                .checked_mul(16)
                .ok_or_else(|| format!("Q4_0 packed byte overflow for tensor {name}"))?;
            let pad = aligned64(packed_bytes)? - packed_bytes;
            cw.write_zeros(pad, name)?;

            let max_scales = (chunk_buf.len() / 2).max(1);
            for s_chunk in scales.chunks(max_scales) {
                let nbytes = s_chunk.len() * 2;
                let (chunks, _) = chunk_buf[..nbytes].as_chunks_mut::<2>();
                for (dst, &s) in chunks.iter_mut().zip(s_chunk) {
                    *dst = s.to_le_bytes();
                }
                cw.write_all(&chunk_buf[..nbytes], name)?;
            }
        }
    }

    Ok(cw.finish())
}

// ---------------------------------------------------------------------------
// Tensor planning, extraction, and layout transposes
// ---------------------------------------------------------------------------

enum TensorSource<'a> {
    Param1D(&'a Param<Tensor<1>>),
    Scalar(&'a Param<Tensor<1>>),
    Param2D(&'a Param<Tensor<2>>),
    Linear2D(&'a Param<Tensor<2>>),
    Param3D(&'a Param<Tensor<3>>),
    Expert3D(&'a Param<Tensor<3>>),
    Tensor1D(&'a Tensor<1>),
    Tensor2D(&'a Tensor<2>),
}

struct PlannedTensor<'a> {
    shape: Vec<usize>,
    numel: usize,
    dtype: Kora2Mode,
    offset: usize,
    nbytes: usize,
    crc32: String,
    source: TensorSource<'a>,
}

fn transpose_2d(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row_off = r * cols;
        for c in 0..cols {
            out[c * rows + r] = data[row_off + c];
        }
    }
    out
}

fn transpose_3d_last2(data: &[f32], d0: usize, d1: usize, d2: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; d0 * d1 * d2];
    let plane = d1 * d2;
    for e in 0..d0 {
        let base = e * plane;
        for r in 0..d1 {
            let row_off = base + r * d2;
            for c in 0..d2 {
                out[base + c * d1 + r] = data[row_off + c];
            }
        }
    }
    out
}

fn tensor_to_f32_vec<const D: usize>(tensor: Tensor<D>, name: &str) -> Result<Vec<f32>, String> {
    let data = tensor
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("failed to extract FP32 tensor {name}: {e:?}"))?;
    if !data.iter().all(|v| v.is_finite()) {
        return Err(format!("nonfinite float value in tensor {name}"));
    }
    Ok(data)
}

fn extract_kora2_f32(name: &str, source: &TensorSource<'_>) -> Result<Vec<f32>, String> {
    match source {
        TensorSource::Param1D(p) => tensor_to_f32_vec(p.val(), name),
        TensorSource::Scalar(p) => {
            let v = tensor_to_f32_vec(p.val(), name)?;
            if v.len() != 1 {
                return Err(format!(
                    "expected 1-element scalar for {name}, got {}",
                    v.len()
                ));
            }
            Ok(v)
        }
        TensorSource::Param2D(p) => tensor_to_f32_vec(p.val(), name),
        TensorSource::Linear2D(p) => {
            let [in_dim, out_dim] = p.dims();
            let raw = tensor_to_f32_vec(p.val(), name)?;
            Ok(transpose_2d(&raw, in_dim, out_dim))
        }
        TensorSource::Param3D(p) => tensor_to_f32_vec(p.val(), name),
        TensorSource::Expert3D(p) => {
            let [d0, d1, d2] = p.dims();
            let raw = tensor_to_f32_vec(p.val(), name)?;
            Ok(transpose_3d_last2(&raw, d0, d1, d2))
        }
        TensorSource::Tensor1D(t) => tensor_to_f32_vec((*t).clone(), name),
        TensorSource::Tensor2D(t) => tensor_to_f32_vec((*t).clone(), name),
    }
}

fn add_entry<'a>(
    planned: &mut BTreeMap<String, PlannedTensor<'a>>,
    name: impl Into<String>,
    shape: Vec<usize>,
    source: TensorSource<'a>,
) -> Result<(), String> {
    let name = name.into();
    let numel = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format!("element count overflow for tensor {name}"))?;
    if numel == 0 {
        return Err(format!("zero-element tensor {name} is invalid in KORA2"));
    }
    let prev = planned.insert(
        name.clone(),
        PlannedTensor {
            shape,
            numel,
            dtype: Kora2Mode::Fp32,
            offset: 0,
            nbytes: 0,
            crc32: "00000000".to_string(),
            source,
        },
    );
    if prev.is_some() {
        return Err(format!("duplicate KORA2 tensor name {name}"));
    }
    Ok(())
}

fn plan_param_1d<'a>(
    planned: &mut BTreeMap<String, PlannedTensor<'a>>,
    name: impl Into<String>,
    p: &'a Param<Tensor<1>>,
    expected: usize,
) -> Result<(), String> {
    let name = name.into();
    if p.dims() != [expected] {
        return Err(format!(
            "shape mismatch for {name}: burn={:?}, expected=[{expected}]",
            p.dims()
        ));
    }
    add_entry(planned, name, vec![expected], TensorSource::Param1D(p))
}

fn plan_scalar<'a>(
    planned: &mut BTreeMap<String, PlannedTensor<'a>>,
    name: impl Into<String>,
    p: &'a Param<Tensor<1>>,
) -> Result<(), String> {
    let name = name.into();
    if p.dims() != [1] {
        return Err(format!(
            "scalar shape mismatch for {name}: burn={:?}, expected=[1]",
            p.dims()
        ));
    }
    add_entry(planned, name, Vec::new(), TensorSource::Scalar(p))
}

fn plan_param_2d<'a>(
    planned: &mut BTreeMap<String, PlannedTensor<'a>>,
    name: impl Into<String>,
    p: &'a Param<Tensor<2>>,
    expected: [usize; 2],
) -> Result<(), String> {
    let name = name.into();
    if p.dims() != expected {
        return Err(format!(
            "shape mismatch for {name}: burn={:?}, expected={expected:?}",
            p.dims()
        ));
    }
    add_entry(planned, name, expected.to_vec(), TensorSource::Param2D(p))
}

fn plan_param_3d<'a>(
    planned: &mut BTreeMap<String, PlannedTensor<'a>>,
    name: impl Into<String>,
    p: &'a Param<Tensor<3>>,
    expected: [usize; 3],
) -> Result<(), String> {
    let name = name.into();
    if p.dims() != expected {
        return Err(format!(
            "shape mismatch for {name}: burn={:?}, expected={expected:?}",
            p.dims()
        ));
    }
    add_entry(planned, name, expected.to_vec(), TensorSource::Param3D(p))
}

fn plan_rms<'a>(
    planned: &mut BTreeMap<String, PlannedTensor<'a>>,
    prefix: &str,
    norm: &'a RmsNorm,
    expected_d: usize,
) -> Result<(), String> {
    plan_param_1d(planned, format!("{prefix}.weight"), &norm.gamma, expected_d)
}

fn plan_linear<'a>(
    planned: &mut BTreeMap<String, PlannedTensor<'a>>,
    prefix: &str,
    lin: &'a AmpLinear,
    expected_in: usize,
    expected_out: usize,
    expect_bias: bool,
) -> Result<(), String> {
    let w_name = format!("{prefix}.weight");
    if lin.weight.dims() != [expected_in, expected_out] {
        return Err(format!(
            "linear shape mismatch for {w_name}: burn={:?}, expected=[{expected_in}, {expected_out}]",
            lin.weight.dims()
        ));
    }
    add_entry(
        planned,
        w_name,
        vec![expected_out, expected_in],
        TensorSource::Linear2D(&lin.weight),
    )?;
    match (&lin.bias, expect_bias) {
        (Some(b), true) => plan_param_1d(planned, format!("{prefix}.bias"), b, expected_out),
        (None, false) => Ok(()),
        (None, true) => Err(format!("missing expected bias for {prefix}")),
        (Some(_), false) => Err(format!("unexpected bias present on {prefix}")),
    }
}

fn collect_tensors<'a>(
    model: &'a KoraModel,
    loads: &'a KoraLoadStates,
    topo: &KoraTopology,
) -> Result<BTreeMap<String, PlannedTensor<'a>>, String> {
    if model.arch_mode() != ArchMode::Full {
        return Err(format!(
            "KORA2 v2 export requires KoraModel in ArchMode::Full, got {:?}",
            model.arch_mode()
        ));
    }
    if model.layers.len() != topo.n_layers {
        return Err(format!(
            "layer count mismatch: model has {}, config has {}",
            model.layers.len(),
            topo.n_layers
        ));
    }
    if model.depth.len() != topo.n_layers - 1 {
        return Err(format!(
            "depth route count mismatch: model has {}, expected {}",
            model.depth.len(),
            topo.n_layers - 1
        ));
    }
    if model.static_layers != topo.engram_sites {
        return Err(format!(
            "engram site mismatch: model={:?}, config={:?}",
            model.static_layers, topo.engram_sites
        ));
    }
    if model.readers != topo.sem_sites || model.semantic.len() != topo.sem_sites.len() {
        return Err(format!(
            "semantic reader mismatch: model.readers={:?}, model.semantic.len={}, config={:?}",
            model.readers,
            model.semantic.len(),
            topo.sem_sites
        ));
    }
    if loads.moe.len() != topo.moe_layers.len() {
        return Err(format!(
            "MoE load state count mismatch: loads={}, expected={}",
            loads.moe.len(),
            topo.moe_layers.len()
        ));
    }
    if loads.sem.len() != topo.sem_sites.len() {
        return Err(format!(
            "Semantic load state count mismatch: loads={}, expected={}",
            loads.sem.len(),
            topo.sem_sites.len()
        ));
    }

    let d = topo.d_model;
    let head = topo.head();
    let kv_dim = topo.kv_dim();
    let mem_dim = topo.memory_dim();
    let sem_read = topo.sem_read_dim();
    let (a, n, k, v) = (topo.sem_heads, topo.sem_side, topo.sem_key, topo.sem_value);
    let (e, w) = (topo.n_experts, topo.expert_width);

    let mut planned = BTreeMap::new();

    // 1. Global tensors
    plan_param_2d(
        &mut planned,
        "emb.weight",
        &model.emb,
        [topo.embedding_rows, d],
    )?;
    plan_rms(&mut planned, "final", &model.final_norm, d)?;
    let backout_lam = model
        .backout_lam
        .as_ref()
        .ok_or_else(|| "missing backout_lam on Full KoraModel".to_string())?;
    let backout_beta = model
        .backout_beta
        .as_ref()
        .ok_or_else(|| "missing backout_beta on Full KoraModel".to_string())?;
    plan_param_1d(&mut planned, "backout_lam", backout_lam, 3)?;
    plan_scalar(&mut planned, "backout_beta", backout_beta)?;

    // 2. Shared semantic bank
    let bank = model
        .bank
        .as_ref()
        .ok_or_else(|| "missing SharedSemBank on Full KoraModel".to_string())?;
    plan_param_3d(&mut planned, "bank.k1", &bank.k1, [a, n, k])?;
    plan_param_3d(&mut planned, "bank.k2", &bank.k2, [a, n, k])?;
    plan_param_3d(&mut planned, "bank.u", &bank.u, [a, n, 16])?;
    plan_param_2d(
        &mut planned,
        "bank.values.weight",
        &bank.values,
        [a * n * n, v],
    )?;

    // 3. Per-layer trunk, DepthRoute, and Top-2 MoE
    let mut moe_idx = 0usize;
    for (i, blk) in model.layers.iter().enumerate() {
        let p = format!("layers.{i}");
        let ff_w = topo.dense_widths[i];

        plan_rms(&mut planned, &format!("{p}.pre"), &blk.pre, d)?;
        plan_rms(
            &mut planned,
            &format!("{p}.post"),
            &blk.post,
            topo.post_dims[i],
        )?;
        plan_rms(&mut planned, &format!("{p}.qn"), &blk.attn.qn, head)?;
        plan_rms(&mut planned, &format!("{p}.kn"), &blk.attn.kn, head)?;

        plan_linear(&mut planned, &format!("{p}.q"), &blk.attn.q, d, d, false)?;
        plan_linear(
            &mut planned,
            &format!("{p}.kv"),
            &blk.attn.kv,
            d,
            2 * kv_dim,
            false,
        )?;
        plan_linear(
            &mut planned,
            &format!("{p}.out"),
            &blk.attn.out,
            d,
            d,
            false,
        )?;
        let og = blk
            .attn
            .output_gate
            .as_ref()
            .ok_or_else(|| format!("missing output_gate at layer {i}"))?;
        plan_linear(
            &mut planned,
            &format!("{p}.output_gate"),
            og,
            d,
            topo.n_heads,
            false,
        )?;

        plan_linear(
            &mut planned,
            &format!("{p}.up"),
            &blk.ffn.up,
            d,
            ff_w,
            false,
        )?;
        plan_linear(
            &mut planned,
            &format!("{p}.down"),
            &blk.ffn.down,
            ff_w,
            d,
            false,
        )?;

        let c0 = blk
            .canon0
            .as_ref()
            .ok_or_else(|| format!("missing canon0 at layer {i}"))?;
        let c1 = blk
            .canon1
            .as_ref()
            .ok_or_else(|| format!("missing canon1 at layer {i}"))?;
        plan_param_2d(
            &mut planned,
            format!("{p}.canon.0.weight"),
            &c0.weight,
            [4, d],
        )?;
        plan_param_2d(
            &mut planned,
            format!("{p}.canon.1.weight"),
            &c1.weight,
            [4, d],
        )?;

        let h0 = blk
            .hc0
            .as_ref()
            .ok_or_else(|| format!("missing hc0 at layer {i}"))?;
        let h1 = blk
            .hc1
            .as_ref()
            .ok_or_else(|| format!("missing hc1 at layer {i}"))?;
        plan_linear(
            &mut planned,
            &format!("{p}.hc.0.proj"),
            &h0.proj,
            2 * d,
            4,
            false,
        )?;
        plan_linear(
            &mut planned,
            &format!("{p}.hc.1.proj"),
            &h1.proj,
            2 * d,
            4,
            false,
        )?;

        if i > 0 {
            let dr = &model.depth[i - 1];
            plan_param_1d(&mut planned, format!("depth.{i}.query"), &dr.query, d)?;
            plan_param_1d(
                &mut planned,
                format!("depth.{i}.value_logits"),
                &dr.value_logits,
                topo.n_kv_heads,
            )?;
            plan_scalar(
                &mut planned,
                format!("depth.{i}.identity_logit"),
                &dr.identity_logit,
            )?;
        }

        let is_moe = topo.moe_layers.contains(&i);
        match (&blk.experts, is_moe) {
            (Some(exp), true) => {
                if exp.up.dims() != [e, d, w] {
                    return Err(format!(
                        "expert up shape mismatch at layer {i}: burn={:?}, expected=[{e}, {d}, {w}]",
                        exp.up.dims()
                    ));
                }
                if exp.down.dims() != [e, w, d] {
                    return Err(format!(
                        "expert down shape mismatch at layer {i}: burn={:?}, expected=[{e}, {w}, {d}]",
                        exp.down.dims()
                    ));
                }
                add_entry(
                    &mut planned,
                    format!("{p}.experts.up"),
                    vec![e, w, d],
                    TensorSource::Expert3D(&exp.up),
                )?;
                add_entry(
                    &mut planned,
                    format!("{p}.experts.down"),
                    vec![e, d, w],
                    TensorSource::Expert3D(&exp.down),
                )?;
                plan_linear(
                    &mut planned,
                    &format!("{p}.experts.router"),
                    &exp.router,
                    d,
                    e,
                    false,
                )?;
                let bias = &loads.moe[moe_idx].bias;
                if bias.dims() != [e] {
                    return Err(format!(
                        "MoE bias shape mismatch at layer {i}: burn={:?}, expected=[{e}]",
                        bias.dims()
                    ));
                }
                add_entry(
                    &mut planned,
                    format!("{p}.experts.bias"),
                    vec![e],
                    TensorSource::Tensor1D(bias),
                )?;
                moe_idx += 1;
            }
            (None, false) => {}
            (None, true) => return Err(format!("missing RoutedExperts at MoE layer {i}")),
            (Some(_), false) => return Err(format!("unexpected RoutedExperts at dense layer {i}")),
        }
    }

    // 4. Static SkipHashEngram memory tables and injection sites
    let mem = model
        .memory
        .as_ref()
        .ok_or_else(|| "missing SkipHashEngram on Full KoraModel".to_string())?;
    plan_param_2d(
        &mut planned,
        "memory.tables.0.weight",
        &mem.table0,
        [4 * topo.engram_moduli[0], topo.engram_slice],
    )?;
    plan_param_2d(
        &mut planned,
        "memory.tables.1.weight",
        &mem.table1,
        [4 * topo.engram_moduli[1], topo.engram_slice],
    )?;
    if mem.gates.len() != topo.engram_sites.len() || mem.outs.len() != topo.engram_sites.len() {
        return Err(format!(
            "engram injection count mismatch: gates={}, outs={}, expected={}",
            mem.gates.len(),
            mem.outs.len(),
            topo.engram_sites.len()
        ));
    }
    for j in 0..topo.engram_sites.len() {
        plan_linear(
            &mut planned,
            &format!("memory.gates.{j}"),
            &mem.gates[j],
            d + mem_dim,
            1,
            true,
        )?;
        plan_linear(
            &mut planned,
            &format!("memory.out.{j}"),
            &mem.outs[j],
            mem_dim,
            d,
            false,
        )?;
    }

    // 5. Semantic readers (keyed by layer index `site = topo.sem_sites[idx]`)
    for (idx, &site) in topo.sem_sites.iter().enumerate() {
        let sr = &model.semantic[idx];
        let sl = &loads.sem[idx];
        let p = format!("semantic.{site}");
        plan_rms(&mut planned, &format!("{p}.pre"), &sr.pre, d)?;
        plan_linear(
            &mut planned,
            &format!("{p}.query"),
            &sr.query,
            d,
            2 * a * k,
            false,
        )?;
        plan_param_1d(&mut planned, format!("{p}.log_tau"), &sr.log_tau, a)?;
        if sl.b1.dims() != [a, n] || sl.b2.dims() != [a, n] {
            return Err(format!(
                "semantic bias shape mismatch at site {site}: b1={:?}, b2={:?}, expected=[{a}, {n}]",
                sl.b1.dims(),
                sl.b2.dims()
            ));
        }
        add_entry(
            &mut planned,
            format!("{p}.b1"),
            vec![a, n],
            TensorSource::Tensor2D(&sl.b1),
        )?;
        add_entry(
            &mut planned,
            format!("{p}.b2"),
            vec![a, n],
            TensorSource::Tensor2D(&sl.b2),
        )?;
        plan_rms(&mut planned, &format!("{p}.read"), &sr.read, sem_read)?;
        plan_linear(
            &mut planned,
            &format!("{p}.out"),
            &sr.out,
            sem_read,
            d,
            false,
        )?;
        plan_linear(
            &mut planned,
            &format!("{p}.gate"),
            &sr.gate,
            d + sem_read,
            1,
            true,
        )?;
    }

    // 6. DualCopyDoc pointer + Witness + ConfidenceGuard
    let ptr = model
        .pointer
        .as_ref()
        .ok_or_else(|| "missing DualCopyDoc pointer on Full KoraModel".to_string())?;
    plan_linear(&mut planned, "pointer.q", &ptr.q, d, 64, false)?;
    plan_linear(&mut planned, "pointer.k", &ptr.k, d, 64, false)?;
    plan_linear(&mut planned, "pointer.v", &ptr.v, d, 64, false)?;
    plan_param_2d(&mut planned, "pointer.qn_w", &ptr.qn_w, [2, 32])?;
    plan_param_2d(&mut planned, "pointer.kn_w", &ptr.kn_w, [2, 32])?;
    plan_param_1d(&mut planned, "pointer.log_scale", &ptr.log_scale, 2)?;
    plan_param_1d(&mut planned, "pointer.beta1", &ptr.beta1, 2)?;
    plan_param_1d(&mut planned, "pointer.beta2", &ptr.beta2, 2)?;
    plan_param_1d(&mut planned, "pointer.w_sharp", &ptr.w_sharp, 2)?;
    plan_param_1d(&mut planned, "pointer.u_cmp", &ptr.u_cmp, 3)?;
    plan_scalar(&mut planned, "pointer.self_bias_1", &ptr.self_bias_1)?;
    plan_linear(
        &mut planned,
        "pointer.head_ctrl",
        &ptr.head_ctrl,
        d,
        4,
        true,
    )?;
    plan_linear(&mut planned, "pointer.gate", &ptr.gate, d + 65, 1, true)?;
    plan_scalar(&mut planned, "pointer.confidence", &ptr.confidence)?;
    plan_scalar(
        &mut planned,
        "pointer.witness.0.credit",
        &ptr.witness0.credit,
    )?;
    plan_scalar(&mut planned, "pointer.witness.0.trust", &ptr.witness0.trust)?;
    plan_scalar(
        &mut planned,
        "pointer.witness.1.credit",
        &ptr.witness1.credit,
    )?;
    plan_scalar(&mut planned, "pointer.witness.1.trust", &ptr.witness1.trust)?;

    Ok(planned)
}

fn build_header_json(
    topo: &KoraTopology,
    mode: Kora2Mode,
    planned: &BTreeMap<String, PlannedTensor<'_>>,
) -> Result<String, String> {
    let pilot = topo.bos_id != 0;
    let d = topo.d_model;
    let head = topo.head();

    let stored: usize = planned
        .iter()
        .filter(|(name, _)| {
            !name.ends_with(".experts.bias") && !name.ends_with(".b1") && !name.ends_with(".b2")
        })
        .map(|(_, entry)| entry.numel)
        .sum();
    let inactive =
        topo.moe_layers.len() * (topo.n_experts - topo.top_k) * 2 * d * topo.expert_width;
    let active = stored.saturating_sub(inactive);

    let mut special_ids = BTreeMap::new();
    if pilot {
        special_ids.insert("<|bos|>".to_string(), JsonVal::usize(topo.bos_id));
    } else {
        for (idx, &tok) in SPECIAL_TOKENS.iter().enumerate() {
            special_ids.insert(tok.to_string(), JsonVal::usize(idx));
        }
    }

    let hashes_json = JsonVal::Array(
        ENGRAM_HASHES
            .iter()
            .map(|table| {
                JsonVal::Array(
                    table
                        .iter()
                        .map(|slot| {
                            JsonVal::Array(slot.iter().map(|&v| JsonVal::Uint(v)).collect())
                        })
                        .collect(),
                )
            })
            .collect(),
    );

    let layers_json = JsonVal::Array(
        (0..topo.n_layers)
            .map(|i| {
                JsonVal::obj([
                    ("index", JsonVal::usize(i)),
                    ("attention", JsonVal::str("global")),
                    ("ffn", JsonVal::str("relu2")),
                    ("routed", JsonVal::Bool(topo.moe_layers.contains(&i))),
                    ("width", JsonVal::usize(topo.dense_widths[i])),
                ])
            })
            .collect(),
    );

    let mut tensors_map = BTreeMap::new();
    for (name, entry) in planned {
        tensors_map.insert(
            name.clone(),
            JsonVal::obj([
                ("dtype", JsonVal::str(entry.dtype.as_str())),
                ("offset", JsonVal::usize(entry.offset)),
                ("nbytes", JsonVal::usize(entry.nbytes)),
                ("shape", JsonVal::usize_arr(&entry.shape)),
                ("crc32", JsonVal::str(entry.crc32.clone())),
            ]),
        );
    }

    let header = JsonVal::obj([
        ("format", JsonVal::str("KORA2")),
        ("version", JsonVal::Uint(KORA2_VERSION as u64)),
        (
            "architecture",
            JsonVal::str(if pilot {
                "kora-v2.7-relu2"
            } else {
                "kora-v2.7plus-relu2"
            }),
        ),
        ("mode", JsonVal::str(mode.as_str())),
        ("source", JsonVal::str("kora-rs-burn")),
        ("synthetic_seed", JsonVal::Null),
        ("tokenizer_sha256", JsonVal::Null),
        ("koraflash", JsonVal::Null),
        ("tied_output", JsonVal::str("emb.weight")),
        (
            "counts",
            JsonVal::obj([
                ("stored", JsonVal::usize(stored)),
                ("active", JsonVal::usize(active)),
                ("inactive", JsonVal::usize(inactive)),
            ]),
        ),
        ("special_ids", JsonVal::Object(special_ids)),
        (
            "block_order",
            JsonVal::str_arr(&[
                "depth_route",
                "static",
                "semantic",
                "attention",
                "feed_forward",
            ]),
        ),
        (
            "rope",
            JsonVal::obj([
                ("pairing", JsonVal::str("split_half")),
                ("pairs", JsonVal::usize(head / 4)),
                ("grid_width", JsonVal::usize(head)),
                ("theta", JsonVal::Float(topo.theta)),
                ("positions", JsonVal::str("document_relative")),
            ]),
        ),
        (
            "mhc2",
            JsonVal::obj([
                ("seed_roll", JsonVal::usize(d / 2)),
                ("seed_gain", JsonVal::Float(0.05)),
                ("read", JsonVal::f32_arr(&[0.6, 0.4])),
                ("priors", JsonVal::f32_arr(&[3.0, 0.0, 0.2, -0.2])),
                ("write_gain", JsonVal::Float(2.0)),
            ]),
        ),
        ("canon_lags", JsonVal::usize_arr(&[0, 1, 2, 3])),
        ("tap_stage", JsonVal::str("pre_route_rms0")),
        (
            "experts",
            JsonVal::obj([
                ("shape", JsonVal::str("expert,out,in")),
                ("tie", JsonVal::str("first_max")),
                ("routing", JsonVal::str("logits_plus_bias")),
                ("weights", JsonVal::str("raw_softmax")),
                ("gain", JsonVal::Uint(2)),
            ]),
        ),
        (
            "engram",
            JsonVal::obj([
                ("hashes", hashes_json),
                (
                    "types",
                    JsonVal::str_arr(&["bi", "bi", "bi", "skip2", "tri", "tri", "tri", "skip2"]),
                ),
            ]),
        ),
        (
            "semantic",
            JsonVal::obj([
                ("shortlist", JsonVal::Uint(8)),
                ("top", JsonVal::Uint(4)),
                ("xor_width", JsonVal::Uint(16)),
                ("tau_bounds", JsonVal::usize_arr(&[2, 32])),
                ("selector", JsonVal::str("additive_then_xor")),
            ]),
        ),
        (
            "pointer",
            JsonVal::obj([
                ("heads", JsonVal::Uint(2)),
                ("width", JsonVal::Uint(32)),
                ("guard", JsonVal::str("log_pmax_clamp_-12_0")),
                ("key_lag", JsonVal::Uint(1)),
                ("witness", JsonVal::Bool(true)),
            ]),
        ),
        (
            "mtp",
            JsonVal::obj([
                ("proposals", JsonVal::Uint(0)),
                ("family", JsonVal::str("causal_joint")),
                ("previous_hidden_lag", JsonVal::Uint(1)),
            ]),
        ),
        (
            "layout",
            JsonVal::obj([
                ("order", JsonVal::str("little_endian")),
                ("alignment", JsonVal::Uint(64)),
                ("offsets", JsonVal::str("relative_to_payload")),
                ("linear", JsonVal::str("out,in")),
                ("embedding", JsonVal::str("token,channel")),
                ("kv", JsonVal::str("K_then_V")),
                (
                    "Q8_0",
                    JsonVal::str("signed_i8_rows_then_aligned_fp32_row_scales"),
                ),
                (
                    "Q4_0",
                    JsonVal::str("32_values_low16_high16_offset8_then_aligned_fp16_block_scales"),
                ),
            ]),
        ),
        ("layers", layers_json),
        ("topology", topo.to_json()),
        ("tensors", JsonVal::Object(tensors_map)),
    ]);

    header.to_compact_string()
}

struct TempFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Export a `KoraModel` (`ArchMode::Full`) + `KoraLoadStates` directly to a validated,
/// 64-byte-aligned, checksummed `KORA2` v2 binary image (`out_path`) in the requested
/// quantization mode (`FP32`, `BF16`, `Q8_0`, or `Q4_0`).
///
/// Writes atomically via a sibling temporary file and returns the total file size in bytes.
pub fn export_kora2(
    model: &KoraModel,
    loads: &KoraLoadStates,
    cfg: &KoraConfig,
    mode: Kora2Mode,
    out_path: &Path,
) -> Result<usize, String> {
    if cfg.vstack || model.vstack {
        return Err(
            "KORA2 v2 binary export targets standard Kora510M models (vstack=false)".to_string(),
        );
    }
    let topo = KoraTopology::from_config(cfg)?;
    let mut planned = collect_tensors(model, loads, &topo)?;

    // Resolve per-tensor storage dtypes and 64-byte-aligned payload offsets in sorted order.
    let mut payload_bytes = 0usize;
    for (name, entry) in planned.iter_mut() {
        entry.dtype = storage_dtype(name, mode);
        entry.nbytes = encoded_byte_count(&entry.shape, entry.dtype)?;
        entry.offset = payload_bytes;
        let span = aligned64(entry.nbytes)?;
        payload_bytes = payload_bytes
            .checked_add(span)
            .ok_or_else(|| "KORA2 payload byte length overflow".to_string())?;
    }

    // Measure exact JSON header length using fixed-width 8-hex placeholder CRC32 strings.
    let placeholder_json = build_header_json(&topo, mode, &planned)?;
    let hlen = placeholder_json.len();
    if hlen > MAX_HEADER_LEN {
        return Err(format!(
            "KORA2 JSON header length {hlen} exceeds maximum {MAX_HEADER_LEN}"
        ));
    }
    let header_end = PREFIX_LEN
        .checked_add(hlen)
        .ok_or_else(|| "KORA2 header offset overflow".to_string())?;
    let base = aligned64(header_end)?;
    let total = base
        .checked_add(payload_bytes)
        .ok_or_else(|| "KORA2 total file size overflow".to_string())?;
    if total <= base || total % 64 != 0 || (total as u64) > MAX_IMAGE_BYTES {
        return Err(format!("invalid KORA2 total size {total} (base={base})"));
    }

    // Create sibling temp file for atomic publication.
    let parent = match out_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)
        .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
    let stem = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let pid = std::process::id();
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{stem}.{pid}.{seq}.kora2.partial"));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .map_err(|e| format!("failed to create temp file {}: {e}", tmp_path.display()))?;
    let mut guard = TempFileGuard::new(tmp_path);

    let mut writer = BufWriter::with_capacity(256 * 1024, file);

    // Reserve [0..base] with zero bytes (prefix + JSON header + zero padding to 64-byte boundary).
    let mut remaining_zero = base;
    while remaining_zero > 0 {
        let step = remaining_zero.min(ZERO_PAD_64.len());
        writer
            .write_all(&ZERO_PAD_64[..step])
            .map_err(|e| format!("failed reserving KORA2 header region: {e}"))?;
        remaining_zero -= step;
    }

    // Stream each tensor in sorted order, computing IEEE CRC32 over exact `nbytes` payload.
    let mut cursor = base;
    let mut chunk_buf = vec![0u8; 64 * 1024];
    for (name, entry) in planned.iter_mut() {
        if cursor != base + entry.offset {
            return Err(format!(
                "misaligned cursor for tensor {name}: cursor={cursor}, expected={}",
                base + entry.offset
            ));
        }
        let values = extract_kora2_f32(name, &entry.source)?;
        let (crc, written) = write_encoded_tensor(
            name,
            &values,
            &entry.shape,
            entry.dtype,
            &mut writer,
            &mut chunk_buf,
        )?;
        if written != entry.nbytes {
            return Err(format!(
                "encoded byte length mismatch for {name}: wrote {written}, expected {}",
                entry.nbytes
            ));
        }
        entry.crc32 = format!("{crc:08x}");
        cursor += entry.nbytes;

        let pad = aligned64(entry.nbytes)? - entry.nbytes;
        if pad > 0 {
            writer
                .write_all(&ZERO_PAD_64[..pad])
                .map_err(|e| format!("failed writing alignment padding for {name}: {e}"))?;
            cursor += pad;
        }
    }

    if cursor != total {
        return Err(format!(
            "payload length mismatch: wrote {cursor} bytes, expected {total}"
        ));
    }

    let mut file = writer
        .into_inner()
        .map_err(|e| format!("failed flushing KORA2 payload: {}", e.error()))?;

    // Finalize JSON header with real per-tensor CRC32 values and write at offset 64.
    let final_json = build_header_json(&topo, mode, &planned)?;
    if final_json.len() != hlen {
        return Err(format!(
            "KORA2 JSON header length changed after CRC32 fill: {} != {hlen}",
            final_json.len()
        ));
    }
    file.seek(SeekFrom::Start(PREFIX_LEN as u64))
        .map_err(|e| format!("seek to JSON header failed: {e}"))?;
    file.write_all(final_json.as_bytes())
        .map_err(|e| format!("write JSON header failed: {e}"))?;
    file.flush()
        .map_err(|e| format!("flush JSON header failed: {e}"))?;

    // Compute FIPS 180-4 SHA-256 over every byte after the 64-byte prefix ([64..total]).
    file.seek(SeekFrom::Start(PREFIX_LEN as u64))
        .map_err(|e| format!("seek for SHA-256 readback failed: {e}"))?;
    let mut hasher = Sha256::new();
    let mut hashed_bytes = 0u64;
    loop {
        let n = file
            .read(&mut chunk_buf)
            .map_err(|e| format!("readback for SHA-256 failed: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&chunk_buf[..n]);
        hashed_bytes += n as u64;
    }
    let expected_hashed = (total - PREFIX_LEN) as u64;
    if hashed_bytes != expected_hashed {
        return Err(format!(
            "KORA2 SHA-256 readback length mismatch: read {hashed_bytes}, expected {expected_hashed}"
        ));
    }
    let digest = hasher.finalize();

    // Write 64-byte binary prefix `<8sIIQQ32s` at offset 0.
    let mut prefix = [0u8; PREFIX_LEN];
    prefix[0..8].copy_from_slice(KORA2_MAGIC);
    prefix[8..12].copy_from_slice(&KORA2_VERSION.to_le_bytes());
    prefix[12..16].copy_from_slice(&(hlen as u32).to_le_bytes());
    prefix[16..24].copy_from_slice(&(base as u64).to_le_bytes());
    prefix[24..32].copy_from_slice(&(total as u64).to_le_bytes());
    prefix[32..64].copy_from_slice(&digest);

    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("seek to prefix failed: {e}"))?;
    file.write_all(&prefix)
        .map_err(|e| format!("write KORA2 prefix failed: {e}"))?;
    file.flush()
        .map_err(|e| format!("flush KORA2 prefix failed: {e}"))?;
    file.sync_all()
        .map_err(|e| format!("sync KORA2 file failed: {e}"))?;

    // Explicitly close file handle before atomic rename (required on Windows).
    drop(file);

    fs::rename(&guard.path, out_path).map_err(|e| {
        format!(
            "failed to publish KORA2 image {} -> {}: {e}",
            guard.path.display(),
            out_path.display()
        )
    })?;
    guard.disarm();

    Ok(total)
}

/// Export a `KoraModel` (`ArchMode::Full`) + `KoraLoadStates` directly to a validated,
/// 64-byte-aligned, checksummed `KORA2` v2 FP32 binary image (`out_path`).
///
/// Equivalent to `export_kora2(model, loads, cfg, Kora2Mode::Fp32, out_path)`.
pub fn export_kora2_fp32(
    model: &KoraModel,
    loads: &KoraLoadStates,
    cfg: &KoraConfig,
    out_path: &Path,
) -> Result<usize, String> {
    export_kora2(model, loads, cfg, Kora2Mode::Fp32, out_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32_oneshot(bytes: &[u8]) -> u32 {
        let mut h = Crc32::new();
        h.update(bytes);
        h.finalize()
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(bytes);
        let d = h.finalize();
        let mut out = String::with_capacity(64);
        for b in d {
            let _ = write!(out, "{b:02x}");
        }
        out
    }

    #[test]
    fn crc32_ieee_standard_vectors() {
        assert_eq!(crc32_oneshot(b""), 0x0000_0000);
        assert_eq!(crc32_oneshot(b"123456789"), 0xCBF4_3926);

        let mut streaming = Crc32::new();
        streaming.update(b"1234");
        streaming.update(b"56789");
        assert_eq!(streaming.finalize(), 0xCBF4_3926);
    }

    #[test]
    fn sha256_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // 56-byte (448-bit) two-block boundary vector from FIPS 180-4
        let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        let expected = "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1";
        assert_eq!(sha256_hex(msg), expected);

        // Verify streaming with irregular chunk sizes across block boundaries
        let mut h = Sha256::new();
        for chunk in msg.chunks(7) {
            h.update(chunk);
        }
        let d = h.finalize();
        let mut streamed = String::with_capacity(64);
        for b in d {
            let _ = write!(streamed, "{b:02x}");
        }
        assert_eq!(streamed, expected);
    }

    #[test]
    fn transposes_match_kora2_layout() {
        // 2x3 Burn [in=2, out=3] -> 3x2 KORA2 [out=3, in=2]
        let burn_w = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let kora_w = transpose_2d(&burn_w, 2, 3);
        assert_eq!(kora_w, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

        // 2x2x3 Burn [E=2, d=2, w=3] -> 2x3x2 KORA2 [E=2, w=3, d=2]
        let burn_e = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, // expert 0
            7.0, 8.0, 9.0, 10.0, 11.0, 12.0, // expert 1
        ];
        let kora_e = transpose_3d_last2(&burn_e, 2, 2, 3);
        assert_eq!(
            kora_e,
            vec![
                1.0, 4.0, 2.0, 5.0, 3.0, 6.0, // expert 0
                7.0, 10.0, 8.0, 11.0, 9.0, 12.0, // expert 1
            ]
        );
    }

    #[test]
    fn json_serialization_is_rfc8259_clean() {
        let v = JsonVal::obj([
            ("z", JsonVal::Float(-0.0)),
            ("a", JsonVal::str("hi\"\\line\n")),
            ("eps", JsonVal::Float(1e-5)),
            ("flag", JsonVal::Bool(true)),
            ("none", JsonVal::Null),
        ]);
        let s = v.to_compact_string().unwrap();
        assert_eq!(
            s,
            r#"{"a":"hi\"\\line\n","eps":1e-5,"flag":true,"none":null,"z":0.0}"#
        );
        assert!(JsonVal::Float(f32::NAN).to_compact_string().is_err());
        assert!(JsonVal::Float(f32::INFINITY).to_compact_string().is_err());
    }

    #[test]
    fn topology_validation_covers_all_full_presets() {
        let mini = KoraTopology::from_config(&KoraConfig::mini(ArchMode::Full)).unwrap();
        assert_eq!(mini.vocab_size, 128);
        assert_eq!(mini.embedding_rows, 128);
        assert_eq!(mini.bos_id, 0);
        assert_eq!(mini.missing_history, 128);
        assert_eq!(mini.g3_backout, [1, 2, 3]);

        let arena =
            KoraTopology::from_config(&KoraConfig::arena_25m(ArchMode::Full, 1024)).unwrap();
        assert_eq!(arena.vocab_size, 16_384);
        assert_eq!(arena.embedding_rows, 16_385);
        assert_eq!(arena.bos_id, 16_384);
        assert_eq!(arena.missing_history, 16_385);
        assert_eq!(arena.g3_backout, [3, 6, 9]);
        assert_eq!(arena.moe_layers, [2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(&arena.dense_widths[10..], &[576, 576]);

        let flagship =
            KoraTopology::from_config(&KoraConfig::flagship_510m(ArchMode::Full, 4096)).unwrap();
        assert_eq!(flagship.vocab_size, 32_768);
        assert_eq!(flagship.embedding_rows, 32_768);
        assert_eq!(flagship.bos_id, 0);
        assert_eq!(flagship.missing_history, 32_768);
        assert_eq!(flagship.g3_backout, [3, 6, 9]);

        assert!(KoraTopology::from_config(&KoraConfig::mini(ArchMode::Trunk)).is_err());
        assert!(KoraTopology::from_config(&KoraConfig::mini(ArchMode::Dense)).is_err());
    }

    #[test]
    fn kora2_mode_parse_and_as_str() {
        assert_eq!(Kora2Mode::parse("fp32").unwrap(), Kora2Mode::Fp32);
        assert_eq!(Kora2Mode::parse("FP32").unwrap(), Kora2Mode::Fp32);
        assert_eq!(Kora2Mode::parse("f32").unwrap(), Kora2Mode::Fp32);
        assert_eq!(Kora2Mode::parse("bf16").unwrap(), Kora2Mode::Bf16);
        assert_eq!(Kora2Mode::parse(" BF16 ").unwrap(), Kora2Mode::Bf16);
        assert_eq!(Kora2Mode::parse("q8_0").unwrap(), Kora2Mode::Q8_0);
        assert_eq!(Kora2Mode::parse("Q8").unwrap(), Kora2Mode::Q8_0);
        assert_eq!(Kora2Mode::parse("q4_0").unwrap(), Kora2Mode::Q4_0);
        assert_eq!(Kora2Mode::parse("Q4").unwrap(), Kora2Mode::Q4_0);
        assert!(Kora2Mode::parse("fp16").is_err());
        assert!(Kora2Mode::parse("").is_err());

        assert_eq!(Kora2Mode::Fp32.as_str(), "FP32");
        assert_eq!(Kora2Mode::Bf16.as_str(), "BF16");
        assert_eq!(Kora2Mode::Q8_0.as_str(), "Q8_0");
        assert_eq!(Kora2Mode::Q4_0.as_str(), "Q4_0");
    }

    #[test]
    fn f32_to_bf16_bits_ieee754_rne() {
        // Zeros, infinities, NaNs
        assert_eq!(f32_to_bf16_bits(0.0), 0x0000);
        assert_eq!(f32_to_bf16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xFF80);
        assert_ne!(f32_to_bf16_bits(f32::NAN) & 0x007F, 0);
        assert_eq!(f32_to_bf16_bits(f32::NAN) & 0x7F80, 0x7F80);
        // Signaling NaN with only low payload bit set must remain NaN (not Inf)
        let snan = f32::from_bits(0x7F80_0001);
        let snan_bf16 = f32_to_bf16_bits(snan);
        assert_eq!(snan_bf16 & 0x7F80, 0x7F80);
        assert_ne!(snan_bf16 & 0x007F, 0);

        // Exact normal values
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_bf16_bits(3.5), 0x4060);

        // Ties to even (normal)
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_8000)), 0x3F80); // even -> down
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_8001)), 0x3F81); // > half -> up
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F81_7FFF)), 0x3F81); // < half -> down
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F81_8000)), 0x3F82); // odd -> up
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3FFF_8000)), 0x4000); // exp carry

        // Subnormals and subnormal-to-normal carry
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x0000_8000)), 0x0000); // tie to even 0
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x0000_8001)), 0x0001); // > half -> min subnormal
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x0001_8000)), 0x0002); // tie to even 2
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x007F_7FFF)), 0x007F); // max subnormal
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x007F_8000)), 0x0080); // tie -> min normal

        // Max finite and overflow to ±Inf
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x7F7F_7FFF)), 0x7F7F);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x7F7F_8000)), 0x7F80);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0xFF7F_7FFF)), 0xFF7F);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0xFF7F_8000)), 0xFF80);
    }

    #[test]
    fn f32_to_f16_bits_ieee754_rne() {
        // Zeros, infinities, NaNs
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        let snan = f32::from_bits(0x7F80_0001);
        let snan_f16 = f32_to_f16_bits(snan);
        assert_eq!(snan_f16 & 0x7C00, 0x7C00);
        assert_ne!(snan_f16 & 0x03FF, 0);

        // Exact normals
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits(-65504.0), 0xFBFF);

        // Normal ties to even
        assert_eq!(f32_to_f16_bits(f32::from_bits(0x3F80_1000)), 0x3C00); // even -> down
        assert_eq!(f32_to_f16_bits(f32::from_bits(0x3F80_1001)), 0x3C01); // > half -> up
        assert_eq!(f32_to_f16_bits(f32::from_bits(0x3F80_3000)), 0x3C02); // odd -> up
        assert_eq!(f32_to_f16_bits(f32::from_bits(0x3FFF_F000)), 0x4000); // exp carry

        // Overflow boundary (65520.0 is midpoint between 65504.0 [odd] and 65536.0 [even])
        assert_eq!(f32_to_f16_bits(f32::from_bits(0x477F_EFFF)), 0x7BFF); // < 65520 -> 65504
        assert_eq!(f32_to_f16_bits(65520.0), 0x7C00); // == 65520 -> +Inf
        assert_eq!(f32_to_f16_bits(-65520.0), 0xFC00); // == -65520 -> -Inf
        assert_eq!(f32_to_f16_bits(1e10), 0x7C00);

        // Subnormals, underflow, and subnormal-to-normal carry
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-14)), 0x0400); // min normal
        assert_eq!(f32_to_f16_bits(1023.0 * 2.0f32.powi(-24)), 0x03FF); // max subnormal
        assert_eq!(f32_to_f16_bits(1023.5 * 2.0f32.powi(-24)), 0x0400); // tie -> min normal
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-24)), 0x0001); // min subnormal
        assert_eq!(f32_to_f16_bits(1.5 * 2.0f32.powi(-24)), 0x0002); // tie to even 2
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-25)), 0x0000); // tie to even +0
        assert_eq!(f32_to_f16_bits(-2.0f32.powi(-25)), 0x8000); // tie to even -0
        // Slightly above 2^-25 (exp=102, mant=1) rounds up to min subnormal
        assert_eq!(f32_to_f16_bits(f32::from_bits((102 << 23) | 1)), 0x0001);
        assert_eq!(
            f32_to_f16_bits(f32::from_bits(0x8000_0000 | (102 << 23) | 1)),
            0x8001
        );
        assert_eq!(f32_to_f16_bits(1e-30), 0x0000);
        assert_eq!(f32_to_f16_bits(-1e-30), 0x8000);

        // Exhaustive exact round-trip of all 65,536 finite + Inf FP16 bit patterns
        for raw in 0u16..=u16::MAX {
            if (raw & 0x7FFF) > 0x7C00 {
                continue; // skip NaNs (payload canonicalizes)
            }
            let widened = f16_bits_to_f32(raw);
            assert_eq!(
                f32_to_f16_bits(widened),
                raw,
                "FP16 round-trip failed for raw=0x{raw:04x} (f32={widened})"
            );
        }
    }

    #[test]
    fn storage_dtype_policy_matches_export_kora_v27() {
        let quantized = [
            "emb.weight",
            "bank.values.weight",
            "memory.out.0.weight",
            "memory.out.1.weight",
            "layers.0.q.weight",
            "layers.13.kv.weight",
            "layers.2.out.weight",
            "layers.5.up.weight",
            "layers.5.down.weight",
            "layers.3.experts.up",
            "layers.3.experts.down",
            "semantic.3.query.weight",
            "semantic.10.out.weight",
            "mtp.fuse.weight",
            "mtp.block.q.weight",
            "flash.fuse.weight",
            "flash.block.down.weight",
        ];
        let fp32_only = [
            "final.weight",
            "backout_lam",
            "backout_beta",
            "bank.k1",
            "bank.k2",
            "bank.u",
            "layers.0.pre.weight",
            "layers.0.post.weight",
            "layers.0.qn.weight",
            "layers.0.kn.weight",
            "layers.0.output_gate.weight",
            "layers.0.canon.0.weight",
            "layers.0.hc.0.proj.weight",
            "depth.1.query",
            "depth.1.value_logits",
            "depth.1.identity_logit",
            "layers.2.experts.router.weight",
            "layers.2.experts.bias",
            "memory.gates.0.weight",
            "memory.gates.0.bias",
            "semantic.3.pre.weight",
            "semantic.3.log_tau",
            "semantic.3.b1",
            "semantic.3.b2",
            "semantic.3.read.weight",
            "semantic.3.gate.weight",
            "semantic.3.gate.bias",
            "pointer.q.weight",
            "pointer.k.weight",
            "pointer.v.weight",
            "pointer.qn_w",
            "pointer.kn_w",
            "pointer.log_scale",
            "pointer.beta1",
            "pointer.beta2",
            "pointer.w_sharp",
            "pointer.u_cmp",
            "pointer.self_bias_1",
            "pointer.head_ctrl.weight",
            "pointer.head_ctrl.bias",
            "pointer.gate.weight",
            "pointer.gate.bias",
            "pointer.confidence",
            "pointer.witness.0.credit",
            "pointer.witness.0.trust",
        ];

        for mode in [
            Kora2Mode::Fp32,
            Kora2Mode::Bf16,
            Kora2Mode::Q8_0,
            Kora2Mode::Q4_0,
        ] {
            for name in quantized {
                assert_eq!(storage_dtype(name, mode), mode, "{name} in {mode:?}");
            }
            for name in fp32_only {
                assert_eq!(
                    storage_dtype(name, mode),
                    Kora2Mode::Fp32,
                    "{name} must remain FP32 in {mode:?}"
                );
            }
            let expected_engram = match mode {
                Kora2Mode::Fp32 => Kora2Mode::Fp32,
                Kora2Mode::Bf16 => Kora2Mode::Bf16,
                Kora2Mode::Q8_0 | Kora2Mode::Q4_0 => Kora2Mode::Q8_0,
            };
            assert_eq!(
                storage_dtype("memory.tables.0.weight", mode),
                expected_engram
            );
            assert_eq!(
                storage_dtype("memory.tables.1.weight", mode),
                expected_engram
            );
        }
    }

    #[test]
    fn bf16_encoding_roundtrip_and_overflow_rejection() {
        let vals = [0.0f32, -0.0, 1.0, -3.5, 0.125, 1234.5, -1e-6];
        let shape = [vals.len()];
        let mut out = Vec::new();
        let mut scratch = vec![0u8; 64];
        let (crc, nbytes) = write_encoded_tensor(
            "bf16.test",
            &vals,
            &shape,
            Kora2Mode::Bf16,
            &mut out,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(nbytes, vals.len() * 2);
        assert_eq!(out.len(), nbytes);
        assert_eq!(crc, crc32_oneshot(&out));

        for (i, &orig) in vals.iter().enumerate() {
            let bits = u16::from_le_bytes([out[2 * i], out[2 * i + 1]]);
            assert_eq!(bits, f32_to_bf16_bits(orig));
            let dec = f32::from_bits((bits as u32) << 16);
            let tol = orig.abs() * 0.004 + 1e-37;
            assert!(
                (dec - orig).abs() <= tol,
                "BF16 mismatch at {i}: {dec} vs {orig}"
            );
        }

        // Values that round to BF16 Inf must be rejected
        let overflow = [f32::from_bits(0x7F7F_8000)];
        let mut bad = Vec::new();
        assert!(
            write_encoded_tensor(
                "bf16.ovf",
                &overflow,
                &[1],
                Kora2Mode::Bf16,
                &mut bad,
                &mut scratch
            )
            .is_err()
        );
    }

    #[test]
    fn q8_0_roundtrip_layout_and_accuracy() {
        // 3D expert shape [E=2, out=2, in=19] -> 4 independent rows, len=76 (non-64-aligned)
        let shape = [2usize, 2, 19];
        let rows = 4usize;
        let cols = 19usize;
        let mut vals = vec![0.0f32; rows * cols];
        // Row 0: moderate values
        for (c, val) in vals[..cols].iter_mut().enumerate() {
            *val = (c as f32 - 9.0) * 0.13;
        }
        // Row 1: all zeros (must yield scale=1.0 and q=0)
        // Row 2: large scale (independent from expert 0)
        for c in 0..cols {
            vals[2 * cols + c] = (c as f32 - 9.0) * 4.5;
        }
        // Row 3: tiny values
        for c in 0..cols {
            vals[3 * cols + c] = ((c as f32) - 9.0) * 1e-4;
        }

        let mut out = Vec::new();
        let mut scratch = vec![0u8; 32]; // deliberately smaller than payload to exercise chunking
        let (crc, nbytes) = write_encoded_tensor(
            "experts.up",
            &vals,
            &shape,
            Kora2Mode::Q8_0,
            &mut out,
            &mut scratch,
        )
        .unwrap();

        let expected_nbytes = encoded_byte_count(&shape, Kora2Mode::Q8_0).unwrap();
        let pad_end = aligned64(rows * cols).unwrap();
        assert_eq!(expected_nbytes, pad_end + rows * 4);
        assert_eq!(nbytes, expected_nbytes);
        assert_eq!(out.len(), expected_nbytes);
        assert_eq!(crc, crc32_oneshot(&out));

        // Padding between packed i8 plane and FP32 scales must be zero
        assert!(out[rows * cols..pad_end].iter().all(|&b| b == 0));

        // Verify scales and dequantization accuracy row by row
        for r in 0..rows {
            let s_off = pad_end + r * 4;
            let scale = f32::from_le_bytes(out[s_off..s_off + 4].try_into().unwrap());
            assert!(scale.is_finite() && scale > 0.0);
            if r == 1 {
                assert_eq!(scale, 1.0);
            }
            let row_max = vals[r * cols..(r + 1) * cols]
                .iter()
                .fold(0.0f32, |a, &v| a.max(v.abs()));
            let tol = row_max / 254.0 + 1e-6;
            for c in 0..cols {
                let q = out[r * cols + c] as i8;
                assert!((-127..=127).contains(&q));
                let deq = (q as f32) * scale;
                let orig = vals[r * cols + c];
                assert!(
                    (deq - orig).abs() <= tol,
                    "Q8_0 row {r} col {c}: deq={deq}, orig={orig}, tol={tol}"
                );
            }
        }
    }

    #[test]
    fn q4_0_nibble_packing_and_dequant_accuracy() {
        // Test 1: 3D shape [E=2, out=2, in=40] -> 4 rows, 2 blocks/row (40 -> padded to 64), 8 blocks total
        let shape = [2usize, 2, 40];
        let rows = 4usize;
        let cols = 40usize;
        let blocks_per_row = cols.div_ceil(32);
        assert_eq!(blocks_per_row, 2);

        let mut vals = vec![0.0f32; rows * cols];
        // Row 0: positive-dominant first block (negative FP16 scale!), negative-dominant partial second block
        for (c, val) in vals[..32].iter_mut().enumerate() {
            *val = (c as f32 - 10.0) * 0.25; // min=-2.5, max=+5.25 -> extremum=+5.25 -> scale < 0
        }
        for (c, val) in vals[..cols].iter_mut().enumerate().skip(32) {
            *val = -((c - 31) as f32) * 0.5; // min=-4.0, max=0.0 -> extremum=-4.0 -> scale > 0
        }
        // Row 1: exact all-zero row
        // Row 2: exact representable multiples of scale = 0.5 (low nibbles 0..15, high nibbles 16..31)
        for c in 0..16 {
            vals[2 * cols + c] = (c as f32 - 8.0) * 0.5; // -4.0 .. +3.5 (exact nibbles 0..15!)
        }
        for c in 16..32 {
            vals[2 * cols + c] = ((31 - c) as f32 - 8.0) * 0.5; // +3.5 .. -4.0 (exact nibbles 15..0!)
        }
        // Row 3: negative-dominant single-block tail
        for c in 0..cols {
            vals[3 * cols + c] = (c as f32 - 28.0) * 0.1;
        }

        let mut out = Vec::new();
        let mut scratch = vec![0u8; 48]; // small scratch to exercise multi-flush streaming
        let (crc, nbytes) = write_encoded_tensor(
            "experts.down",
            &vals,
            &shape,
            Kora2Mode::Q4_0,
            &mut out,
            &mut scratch,
        )
        .unwrap();

        let total_blocks = rows * blocks_per_row;
        let packed_bytes = total_blocks * 16;
        let scale_off = aligned64(packed_bytes).unwrap();
        let expected_nbytes = encoded_byte_count(&shape, Kora2Mode::Q4_0).unwrap();
        assert_eq!(expected_nbytes, scale_off + total_blocks * 2);
        assert_eq!(nbytes, expected_nbytes);
        assert_eq!(out.len(), expected_nbytes);
        assert_eq!(crc, crc32_oneshot(&out));
        assert!(out[packed_bytes..scale_off].iter().all(|&b| b == 0));

        // Verify exact nibble packing on Row 2, Block 0 (cols 0..32, exact scale = +0.5 -> 0x3800)
        let r2_b0 = 2 * blocks_per_row;
        let r2_scale_bits =
            u16::from_le_bytes([out[scale_off + 2 * r2_b0], out[scale_off + 2 * r2_b0 + 1]]);
        assert_eq!(r2_scale_bits, f32_to_f16_bits(0.5));
        for j in 0..16 {
            let byte = out[r2_b0 * 16 + j];
            let lo_nib = byte & 0x0F;
            let hi_nib = (byte >> 4) & 0x0F;
            assert_eq!(lo_nib, j as u8, "low nibble mismatch at lane {j}");
            assert_eq!(hi_nib, (15 - j) as u8, "high nibble mismatch at lane {j}");
        }

        // Verify Row 0 Block 0 uses negative scale so positive extremum (+5.25) hits nibble 0 (-8)
        let r0_s0 = u16::from_le_bytes([out[scale_off], out[scale_off + 1]]);
        assert!(f16_bits_to_f32(r0_s0) < 0.0);

        // Verify every element dequantizes accurately using the exact `kora_rs_v27::math::q4` formula
        for r in 0..rows {
            for b_in_row in 0..blocks_per_row {
                let b = r * blocks_per_row + b_in_row;
                let s_bits =
                    u16::from_le_bytes([out[scale_off + 2 * b], out[scale_off + 2 * b + 1]]);
                assert_ne!(s_bits & 0x7C00, 0x7C00, "nonfinite Q4_0 scale");
                let scale = f16_bits_to_f32(s_bits);

                let c_start = b_in_row * 32;
                let c_end = (c_start + 32).min(cols);
                let blk_max = vals[r * cols + c_start..r * cols + c_end]
                    .iter()
                    .fold(0.0f32, |a, &v| a.max(v.abs()));
                // Max quantization step is ~0.5 * |scale| plus small FP16 scale rounding
                let tol = 0.55 * scale.abs() + blk_max * 0.002 + 1e-6;
                for local_c in 0..32 {
                    let pair = out[16 * b + (local_c & 15)];
                    let nibble = (pair >> ((local_c & 16) >> 2)) & 15;
                    let deq = (f32::from(nibble) - 8.0) * scale;
                    let orig = if c_start + local_c < cols {
                        vals[r * cols + c_start + local_c]
                    } else {
                        0.0
                    };
                    assert!(
                        (deq - orig).abs() <= tol,
                        "Q4_0 row {r} block {b_in_row} col {local_c}: deq={deq}, orig={orig}, scale={scale}"
                    );
                }
            }
        }
    }
}
