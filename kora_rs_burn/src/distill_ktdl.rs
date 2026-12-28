//! Offline teacher shards and a detached, additive KL term for chunked Copy-CE.
//!
//! Both Q8 profiles use Paper 17's little-endian 256-byte envelope, rank-ordered
//! u16 IDs, f32 log partition ratio and 4 + 3*K byte stride. Wire codec 1 is the
//! original fixed-step Paper 17 format at temperature one. Codec 0 is explicitly
//! distinct: it tempers both partitions, stores tau at 48..52 and uses the
//! redundant first (zero) gap byte for a per-row power-of-two step. The logit
//! offset is the row maximum. Neither profile needs absolute logit offsets.
//!
//! Only valid targets have records. Pin the whole-file digest in the manifest
//! and keep the shard immutable while reading. A checksum cannot establish
//! teacher identity or alignment with the student's tokenizer and packed rows.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use burn::tensor::{FloatDType, IndexingUpdateOp, Int, Tensor};

pub const KTDL_MAGIC: &[u8; 8] = b"KTDL0001";
const HEADER_BYTES: usize = 256;
const MAX_VOCAB: usize = 1 << 16;
const TAIL_FLOOR: f32 = 1e-12;

#[derive(Clone, Debug, PartialEq)]
pub struct KtdlHeader {
    pub version: u32,
    pub vocab_size: u32,
    pub top_k: u16,
    /// Host quantization mode 0 denotes unsigned 8-bit logit gaps.
    pub quant_mode: u16,
    pub temperature: f32,
    pub total_tokens: u64,
    pub corpus_sha256: [u8; 32],
}

/// Additional provenance for the fixed-step wire codec in Paper 17, section 5.2.
/// The dataset manifest digest is `KtdlHeader::corpus_sha256`.
#[derive(Clone, Debug, PartialEq)]
pub struct KtdlPaper17 {
    pub input_rows: u32,
    pub bos_id: u32,
    pub causal_window: u32,
    pub first_ordinal: u64,
    pub gap_step: f32,
    pub tokenizer_sha256: [u8; 32],
    pub teacher_sha256: [u8; 32],
    pub layout_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq)]
pub struct KtdlTokenRecord {
    pub ids: Vec<u16>,
    pub probs: Vec<f32>,
    pub tail_mass: f32,
}

/// Contiguous row-major `[count, K]` IDs and probabilities, plus `[count]` tails.
/// Selected probabilities retain their share of the full distribution.
#[derive(Debug, Default, PartialEq)]
pub struct KtdlBatchSlice {
    pub ids: Vec<i32>,
    pub probs: Vec<f32>,
    pub tail_mass: Vec<f32>,
}

fn validate_shape(vocab: usize, k: usize, tau: f32) -> Result<(), String> {
    if vocab > MAX_VOCAB || k == 0 || k > vocab || k > u16::MAX as usize {
        return Err("invalid KTDL vocabulary or top_k".into());
    }
    if !tau.is_finite() || tau <= 0.0 {
        return Err("KTDL temperature must be positive and finite".into());
    }
    Ok(())
}

impl KtdlHeader {
    pub fn record_bytes(&self) -> usize {
        4 + 3 * self.top_k as usize
    }

    pub fn file_bytes(&self) -> Result<u64, String> {
        if self.version != 1 || self.quant_mode != 0 {
            return Err("unsupported KTDL version or quantization mode".into());
        }
        validate_shape(
            self.vocab_size as usize,
            self.top_k as usize,
            self.temperature,
        )?;
        self.total_tokens
            .checked_mul(self.record_bytes() as u64)
            .and_then(|n| n.checked_add(HEADER_BYTES as u64))
            .ok_or_else(|| "KTDL file size overflow".into())
    }

    fn encode(
        &self,
        paper: Option<&KtdlPaper17>,
        payload_sha256: [u8; 32],
    ) -> Result<[u8; HEADER_BYTES], String> {
        let payload = self.file_bytes()? - HEADER_BYTES as u64;
        let mut bytes = [0; HEADER_BYTES];
        bytes[..8].copy_from_slice(KTDL_MAGIC);
        bytes[8..10].copy_from_slice(&(HEADER_BYTES as u16).to_le_bytes());
        bytes[10..12].copy_from_slice(&self.top_k.to_le_bytes());
        bytes[12] = u8::from(paper.is_some());
        // Codec 0 uses byte 13 for the high stride bits when K exceeds 21843.
        bytes[13] = (self.record_bytes() >> 16) as u8;
        bytes[14..16].copy_from_slice(&(self.record_bytes() as u16).to_le_bytes());
        bytes[20..24].copy_from_slice(&self.vocab_size.to_le_bytes());
        bytes[40..48].copy_from_slice(&self.total_tokens.to_le_bytes());
        bytes[48..52].copy_from_slice(&self.temperature.to_le_bytes());
        bytes[52..56].copy_from_slice(&1u32.to_le_bytes());
        bytes[56..64].copy_from_slice(&payload.to_le_bytes());
        bytes[160..192].copy_from_slice(&self.corpus_sha256);
        if let Some(p) = paper {
            if !matches!(self.top_k, 32 | 64)
                || u32::from(self.top_k) >= self.vocab_size
                || self.temperature != 1.0
                || !p.gap_step.is_finite()
                || p.gap_step <= 0.0
                || p.input_rows < self.vocab_size
                || p.bos_id >= p.input_rows
                || p.causal_window == 0
                || p.first_ordinal.checked_add(self.total_tokens).is_none()
            {
                return Err("invalid Paper 17 Q8 metadata".into());
            }
            bytes[16..20].copy_from_slice(&p.input_rows.to_le_bytes());
            bytes[24..28].copy_from_slice(&p.bos_id.to_le_bytes());
            bytes[28..32].copy_from_slice(&p.causal_window.to_le_bytes());
            bytes[32..40].copy_from_slice(&p.first_ordinal.to_le_bytes());
            bytes[48..52].copy_from_slice(&p.gap_step.to_le_bytes());
            bytes[64..96].copy_from_slice(&p.tokenizer_sha256);
            bytes[96..128].copy_from_slice(&p.teacher_sha256);
            bytes[128..160].copy_from_slice(&p.layout_sha256);
        }
        bytes[192..224].copy_from_slice(&payload_sha256);
        let digest = hash(&bytes[..224]);
        bytes[224..].copy_from_slice(&digest);
        Ok(bytes)
    }

    fn decode(bytes: &[u8; HEADER_BYTES]) -> Result<(Self, Option<KtdlPaper17>), String> {
        if &bytes[..8] != KTDL_MAGIC {
            return Err("bad KTDL magic".into());
        }
        let word = |i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        let long = |i| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        let field = f32::from_bits(word(48));
        let paper = match bytes[12] {
            0 => None,
            1 => Some(KtdlPaper17 {
                input_rows: word(16),
                bos_id: word(24),
                causal_window: word(28),
                first_ordinal: long(32),
                gap_step: field,
                tokenizer_sha256: bytes[64..96].try_into().unwrap(),
                teacher_sha256: bytes[96..128].try_into().unwrap(),
                layout_sha256: bytes[128..160].try_into().unwrap(),
            }),
            _ => return Err("unsupported KTDL codec".into()),
        };
        let header = Self {
            version: 1,
            vocab_size: word(20),
            top_k: u16::from_le_bytes(bytes[10..12].try_into().unwrap()),
            quant_mode: 0,
            temperature: if paper.is_some() { 1.0 } else { field },
            total_tokens: long(40),
            corpus_sha256: bytes[160..192].try_into().unwrap(),
        };
        // One canonical encoding checks all fixed fields, lengths, reserved
        // bytes and the header checksum before any payload allocation.
        let payload_hash = bytes[192..224].try_into().unwrap();
        if header.encode(paper.as_ref(), payload_hash)? != *bytes {
            return Err("noncanonical or corrupt KTDL header".into());
        }
        Ok((header, paper))
    }
}

/// Reused scratch for a single offline teacher row.
#[derive(Default)]
struct Encoder {
    order: Vec<u16>,
    row: Vec<u8>,
}

impl Encoder {
    fn encode(
        &mut self,
        logits: &[f32],
        k: usize,
        temperature: f32,
        fixed_step: Option<f32>,
    ) -> Result<&[u8], String> {
        validate_shape(logits.len(), k, temperature)?;
        self.order.clear();
        for (i, &x) in logits.iter().enumerate() {
            if x.is_finite() {
                self.order.push(i as u16);
            } else if x != f32::NEG_INFINITY {
                return Err("invalid teacher logit".into());
            }
        }
        if self.order.len() < k {
            return Err("fewer than K finite teacher logits".into());
        }

        // Linear selection over V and a sort of just K. Numeric equality
        // includes +0 and -0, with smaller token IDs winning all ties.
        let score = |&i: &u16| f64::from(logits[i as usize]);
        let rank = |a: &u16, b: &u16| score(b).partial_cmp(&score(a)).unwrap().then(a.cmp(b));
        self.order.select_nth_unstable_by(k - 1, rank);
        let (head, tail) = self.order.split_at_mut(k);
        head.sort_unstable_by(rank);
        let tau = f64::from(temperature);
        let peak = score(&head[0]);
        let partition = |ids: &[u16], max: f64| {
            ids.iter()
                .map(|id| ((score(id) - max) / tau).exp())
                .sum::<f64>()
                .ln()
        };
        // Shift each partition separately to preserve a tiny nonempty tail.
        let residual = if tail.is_empty() {
            f32::NEG_INFINITY
        } else {
            let tail_peak = tail.iter().map(score).fold(f64::NEG_INFINITY, f64::max);
            let r = ((tail_peak - peak) / tau + partition(tail, tail_peak) - partition(head, peak))
                as f32;
            if !r.is_finite() {
                return Err("KTDL residual overflow".into());
            }
            r
        };

        self.row.clear();
        self.row.extend_from_slice(&residual.to_le_bytes());
        for id in head.iter() {
            self.row.extend_from_slice(&id.to_le_bytes());
        }
        let step = if let Some(step) = fixed_step {
            self.row.push(0);
            f64::from(step)
        } else {
            // Store only the biased exponent of an exactly representable f32.
            let span = peak - score(&head[k - 1]);
            let power = (span / 255.0).log2().ceil().max(-126.0) as i32;
            self.row.push((power + 127) as u8);
            2f64.powi(power)
        };
        for id in &head[1..] {
            let gap = peak - score(id);
            let code = (gap / step).round_ties_even();
            if gap > 255.0 * step || code * step > f64::from(f32::MAX) {
                return Err("KTDL Q8 gap overflow".into());
            }
            self.row.push(code as u8);
        }
        Ok(&self.row)
    }
}

fn ids(row: &[u8], k: usize) -> impl Iterator<Item = u16> + '_ {
    row[4..4 + 2 * k]
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
}

fn residual(row: &[u8]) -> f32 {
    f32::from_le_bytes(row[..4].try_into().unwrap())
}

fn gap_step(gaps: &[u8], fixed: Option<f32>) -> f32 {
    fixed.unwrap_or_else(|| f32::from_bits(u32::from(gaps[0]) << 23))
}

fn validate_row(
    row: &[u8],
    max_residual: f32,
    fixed: Option<f32>,
    seen: &mut [bool],
) -> Result<(), String> {
    let k = (row.len() - 4) / 3;
    let r = residual(row);
    if r.is_nan() || r > max_residual {
        return Err("invalid KTDL log partition ratio".into());
    }
    for id in ids(row, k) {
        let slot = seen
            .get_mut(id as usize)
            .ok_or("KTDL token ID outside vocabulary")?;
        if std::mem::replace(slot, true) {
            return Err("duplicate KTDL token ID".into());
        }
    }
    for id in ids(row, k) {
        seen[id as usize] = false;
    }
    let gaps = &row[4 + 2 * k..];
    let step = gap_step(gaps, fixed);
    if (fixed.is_some() && gaps[0] != 0)
        || !gaps[1..].is_sorted()
        || step <= 0.0
        || !step.is_finite()
        || (k > 1 && !(step * f32::from(gaps[k - 1])).is_finite())
    {
        return Err("invalid KTDL scale or gaps".into());
    }
    Ok(())
}

fn decode_probs(
    row: &[u8],
    k: usize,
    temperature: f32,
    fixed: Option<f32>,
    probs: &mut Vec<f32>,
) -> f32 {
    let gaps = &row[4 + 2 * k..];
    let step = f64::from(gap_step(gaps, fixed)) / f64::from(temperature);
    let r = f64::from(residual(row));
    let head_mass = 1.0 / (1.0 + r.exp());
    let tail_mass = 1.0 / (1.0 + (-r).exp());
    let start = probs.len();
    probs.push(1.0);
    let mut sum = 1.0;
    for &gap in &gaps[1..] {
        let w = (-f64::from(gap) * step).exp();
        sum += w;
        probs.push(w as f32);
    }
    for p in &mut probs[start..] {
        *p = (f64::from(*p) * (head_mass / sum)) as f32;
    }
    tail_mass as f32
}

/// Extract exactly K IDs, then return the same dequantized packet as the reader.
/// Negative infinity denotes an excluded event. NaN and positive infinity fail.
pub fn quantize_teacher_topk_q8(
    logits: &[f32],
    top_k: usize,
    temperature: f32,
) -> Result<KtdlTokenRecord, String> {
    let mut encoder = Encoder::default();
    let row = encoder.encode(logits, top_k, temperature, None)?;
    let mut probs = Vec::with_capacity(top_k);
    let tail_mass = decode_probs(row, top_k, temperature, None, &mut probs);
    Ok(KtdlTokenRecord {
        ids: ids(row, top_k).collect(),
        probs,
        tail_mass,
    })
}

fn io_error(e: std::io::Error) -> String {
    format!("KTDL I/O: {e}")
}

// The guard is dropped after the file handle, including on early returns.
struct PendingFile {
    path: PathBuf,
    published: bool,
}

impl Drop for PendingFile {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Write one teacher row at a time. Only finalize publishes the destination.
pub struct KtdlWriter {
    file: BufWriter<File>,
    temp: PendingFile,
    destination: PathBuf,
    header: KtdlHeader,
    paper: Option<KtdlPaper17>,
    written: u64,
    payload: Sha256,
    encoder: Encoder,
}

impl KtdlWriter {
    pub fn create(path: impl AsRef<Path>, header: KtdlHeader) -> Result<Self, String> {
        Self::start(path.as_ref(), header, None)
    }

    /// Emit the strict Paper 17 Q8 wire layout. This profile requires tau=1.
    pub fn create_paper17(
        path: impl AsRef<Path>,
        header: KtdlHeader,
        paper: KtdlPaper17,
    ) -> Result<Self, String> {
        Self::start(path.as_ref(), header, Some(paper))
    }

    fn start(path: &Path, header: KtdlHeader, paper: Option<KtdlPaper17>) -> Result<Self, String> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let bytes = header.encode(paper.as_ref(), [0; 32])?;
        let destination = std::path::absolute(path).map_err(io_error)?;
        let nonce = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = destination.with_extension(format!("ktdl-{}-{nonce}.tmp", std::process::id()));
        if path == destination {
            return Err("invalid KTDL temporary file name".into());
        }
        let file = File::create_new(&path).map_err(io_error)?;
        let mut writer = Self {
            file: BufWriter::with_capacity(256 * 1024, file),
            temp: PendingFile {
                path,
                published: false,
            },
            destination,
            header,
            paper,
            written: 0,
            payload: Sha256::new(),
            encoder: Encoder::default(),
        };
        writer.file.write_all(&bytes).map_err(io_error)?;
        Ok(writer)
    }

    /// Supply full teacher logits for exactly one valid position. Quantization
    /// occurs once, before any probabilities could round to zero.
    pub fn write_logits(&mut self, logits: &[f32]) -> Result<(), String> {
        if self.written == self.header.total_tokens
            || logits.len() != self.header.vocab_size as usize
        {
            return Err("KTDL record count or vocabulary mismatch".into());
        }
        let row = self.encoder.encode(
            logits,
            self.header.top_k as usize,
            self.header.temperature,
            self.paper.as_ref().map(|p| p.gap_step),
        )?;
        self.file.write_all(row).map_err(io_error)?;
        self.payload.update(row);
        self.written += 1;
        Ok(())
    }

    /// Flush, patch both digests, verify the exact byte count and atomically
    /// rename the synchronized sibling file over the destination.
    pub fn finalize(mut self) -> Result<(), String> {
        if self.written != self.header.total_tokens {
            return Err("incomplete KTDL payload".into());
        }
        let bytes = self
            .header
            .encode(self.paper.as_ref(), self.payload.finalize())?;
        self.file.rewind().map_err(io_error)?;
        self.file.write_all(&bytes).map_err(io_error)?;
        self.file.flush().map_err(io_error)?;
        let file = self.file.get_ref();
        if file.metadata().map_err(io_error)?.len() != self.header.file_bytes()? {
            return Err("wrong KTDL byte count".into());
        }
        file.sync_all().map_err(io_error)?;
        drop(self.file);
        fs::rename(&self.temp.path, &self.destination).map_err(io_error)?;
        self.temp.published = true;
        Ok(())
    }
}

/// Opening validates the whole immutable file in one bounded sequential pass.
/// Subsequent reads seek directly to records without loading the shard.
pub struct KtdlReader {
    file: BufReader<File>,
    header: KtdlHeader,
    paper: Option<KtdlPaper17>,
    sha256: [u8; 32],
    max_residual: f32,
    next: Option<u64>,
    seen: Vec<bool>,
    row: Vec<u8>,
}

impl KtdlReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let file = File::open(path).map_err(io_error)?;
        let len = file.metadata().map_err(io_error)?.len();
        let mut file = BufReader::with_capacity(256 * 1024, file);
        let mut bytes = [0; HEADER_BYTES];
        file.read_exact(&mut bytes).map_err(io_error)?;
        let (header, paper) = KtdlHeader::decode(&bytes)?;
        if len != header.file_bytes()? {
            return Err("truncated KTDL payload or trailing bytes".into());
        }

        let mut full = Sha256::new();
        full.update(&bytes);
        let mut payload = Sha256::new();
        let mut seen = vec![false; header.vocab_size as usize];
        // No omitted event can exceed any selected event. Equality holds
        // for tied logits. A full-vocabulary packet must have r = -infinity.
        let k = header.top_k as usize;
        let max_residual = if k == seen.len() {
            f32::NEG_INFINITY
        } else {
            (((seen.len() - k) as f64 / k as f64).ln() as f32).next_up()
        };
        let fixed = paper.as_ref().map(|p| p.gap_step);
        let stride = header.record_bytes();
        let mut block = vec![0; (256 * 1024 / stride) * stride];
        let mut left = len - HEADER_BYTES as u64;
        while left > 0 {
            let n = left.min(block.len() as u64) as usize;
            file.read_exact(&mut block[..n]).map_err(io_error)?;
            for row in block[..n].chunks_exact(stride) {
                validate_row(row, max_residual, fixed, &mut seen)?;
            }
            payload.update(&block[..n]);
            full.update(&block[..n]);
            left -= n as u64;
        }
        if payload.finalize() != bytes[192..224] {
            return Err("KTDL payload digest mismatch".into());
        }
        Ok(Self {
            file,
            header,
            paper,
            sha256: full.finalize(),
            max_residual,
            next: None,
            seen,
            row: vec![0; stride],
        })
    }

    pub fn header(&self) -> &KtdlHeader {
        &self.header
    }

    pub fn paper17(&self) -> Option<&KtdlPaper17> {
        self.paper.as_ref()
    }

    pub fn sha256(&self) -> [u8; 32] {
        self.sha256
    }

    /// Lowercase hex SHA-256 over [0, EOF) for checkpoint manifest binding.
    pub fn distill_ktdl_sha256(&self) -> String {
        use std::fmt::Write;
        let mut hex = String::with_capacity(64);
        for b in self.sha256 {
            write!(hex, "{b:02x}").unwrap();
        }
        hex
    }

    /// Read by global valid-target ordinal. Adaptive shards begin at zero.
    pub fn read_range(&mut self, start_token: u64, count: usize) -> Result<KtdlBatchSlice, String> {
        let first = self.paper.as_ref().map_or(0, |p| p.first_ordinal);
        let start = start_token.checked_sub(first).ok_or("before KTDL shard")?;
        if start > self.header.total_tokens || count as u64 > self.header.total_tokens - start {
            return Err("range exceeds KTDL shard".into());
        }
        let k = self.header.top_k as usize;
        let n = count.checked_mul(k).ok_or("KTDL range too large")?;
        let mut out = KtdlBatchSlice::default();
        let err = |e: std::collections::TryReserveError| e.to_string();
        out.ids.try_reserve_exact(n).map_err(err)?;
        out.probs.try_reserve_exact(n).map_err(err)?;
        out.tail_mass.try_reserve_exact(count).map_err(err)?;

        // The entire file size has already passed checked arithmetic.
        let offset = HEADER_BYTES as u64 + start * self.row.len() as u64;
        // Preserve read-ahead for sequential chunks. On an I/O failure the
        // next call must issue an absolute seek even if it retries this range.
        if self.next.take() != Some(start) {
            self.file.seek(SeekFrom::Start(offset)).map_err(io_error)?;
        }
        let fixed = self.paper.as_ref().map(|p| p.gap_step);
        for _ in 0..count {
            self.file.read_exact(&mut self.row).map_err(io_error)?;
            validate_row(&self.row, self.max_residual, fixed, &mut self.seen)?;
            out.ids.extend(ids(&self.row, k).map(i32::from));
            out.tail_mass.push(decode_probs(
                &self.row,
                k,
                self.header.temperature,
                fixed,
                &mut out.probs,
            ));
        }
        self.next = Some(start + count as u64);
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DistillConfig {
    pub alpha_kl: f32,
    pub temperature: f32,
    /// False compares the two conditional distributions on the selected IDs.
    pub include_tail: bool,
}

pub struct DistillChunkOut {
    /// Sum of valid row KLs, including alpha and tau squared, before out_scale.
    pub kl_loss: f32,
    /// Detached FP32 gradient of kl_loss times out_scale.
    pub d_logits_kl: Tensor<2>,
}

fn fp32<const D: usize>(x: &Tensor<D>) -> Tensor<D> {
    x.clone().without_autodiff().cast(FloatDType::F32)
}

fn kl_terms(p: Tensor<2>, log_q: Tensor<2>) -> Tensor<2> {
    // Exactly zero contributes zero, even when the student underflows.
    let zero = p.clone().equal_elem(0.0);
    let log_p = p.clone().mask_fill(zero.clone(), 1.0).log();
    p * (log_p - log_q.mask_fill(zero, 0.0))
}

/// Add this gradient to the Copy-CE derivative of the *base* tied logits.
/// Pass the same out_scale as CE (one before AMP GEMMs, otherwise the global
/// loss scale divided by the full valid count). Sum metrics over chunks before
/// applying that same valid-count denominator. No pointer derivatives change.
///
/// The teacher packet must use the same temperature as the student, with
/// distinct in-range IDs per valid row. Ignored rows can contain sentinel IDs
/// and nonfinite data. Inputs are `[C,V], [C,K], [C,K], [C], [C]`. No teacher
/// tensor is expanded to V. With a tail, both partitions use tau, matching
/// the binary plus conditional decomposition of Paper 17 at tau=1.
pub fn distill_topk_kl_chunk_analytical(
    student_logits: &Tensor<2>,
    teacher_ids: &Tensor<2, Int>,
    teacher_probs: &Tensor<2>,
    teacher_tail: &Tensor<1>,
    valid: &Tensor<1>,
    cfg: DistillConfig,
    out_scale: f32,
) -> DistillChunkOut {
    let [rows, vocab] = student_logits.dims();
    let [m, k] = teacher_ids.dims();
    let tau = cfg.temperature;
    assert!(m == rows && k > 0 && k <= vocab && vocab <= MAX_VOCAB);
    assert_eq!(teacher_probs.dims(), [rows, k]);
    assert_eq!(teacher_tail.dims(), [rows]);
    assert_eq!(valid.dims(), [rows]);
    assert!(tau.is_finite() && tau > 0.0 && out_scale.is_finite());
    assert!(cfg.alpha_kl.is_finite() && cfg.alpha_kl >= 0.0);

    let z = fp32(student_logits);
    if cfg.alpha_kl == 0.0 || rows == 0 {
        return DistillChunkOut {
            kl_loss: 0.0,
            d_logits_kl: z.zeros_like(),
        };
    }

    let ignored = fp32(valid).reshape([rows, 1]).equal_elem(0.0);
    let ids = teacher_ids
        .clone()
        .without_autodiff()
        .mask_fill(ignored.clone(), 0);
    let p = fp32(teacher_probs).mask_fill(ignored.clone(), 0.0);
    let z = z.mask_fill(ignored.clone(), 0.0);
    // Include the validity check in the one host reduction below. In
    // particular, a nonfinite logit outside S must not pass conditional KL.
    let bad_row = z.clone().is_finite().all_dim(1).bool_not();
    let (row_kl, gradient) = if cfg.include_tail {
        let tail = fp32(teacher_tail)
            .reshape([rows, 1])
            .mask_fill(ignored, 0.0);
        let shifted = (z.clone() - z.max_dim(1)) / tau;
        let selected = shifted.clone().gather(1, ids.clone());
        let exp = shifted.exp();
        let sum = exp.clone().sum_dim(1);
        let log_q = selected - sum.clone().log();

        // Reuse student exponentials for the complement, avoiding cancellation
        // in 1 - sum(q_selected), including when S covers the entire vocabulary.
        let outside = exp.scatter(1, ids.clone(), p.zeros_like(), IndexingUpdateOp::Assign);
        let raw_tail = outside.clone().sum_dim(1) / sum.clone();
        let q_tail = raw_tail.clone().clamp_min(TAIL_FLOOR);
        let loss = kl_terms(p.clone(), log_q.clone()).sum_dim(1)
            + kl_terms(tail.clone(), q_tail.clone().log());

        // d log(q_tail)/d(z_v/tau) = q_v * (I[v outside]/q_tail - 1).
        // Above the floor, M = sum(p) + p_tail = 1. Below it the tail
        // log is constant, so its derivative vanishes on BOTH sets.
        let active = tail.mask_fill(raw_tail.lower_elem(TAIL_FLOOR), 0.0);
        let mass = p.clone().sum_dim(1) + active.clone();
        let selected_grad = log_q.exp() * mass.clone() - p;
        let outside_grad = outside * ((mass - active / q_tail) / sum);
        let grad = outside_grad.scatter(1, ids, selected_grad, IndexingUpdateOp::Assign);
        (loss, grad)
    } else {
        // Conditional KL has no student complement derivative. A teacher
        // with zero selected mass gives no conditional supervision.
        let selected = z.clone().gather(1, ids.clone());
        let shifted = (selected.clone() - selected.max_dim(1)) / tau;
        let log_q = shifted.clone() - shifted.exp().sum_dim(1).log();
        let mass = p.clone().sum_dim(1);
        let empty = mass.clone().equal_elem(0.0);
        let p = p / mass.mask_fill(empty.clone(), 1.0);
        let loss = kl_terms(p.clone(), log_q.clone()).sum_dim(1);
        let selected_grad = log_q.exp().mask_fill(empty, 0.0) - p;
        let grad = z
            .zeros_like()
            .scatter(1, ids, selected_grad, IndexingUpdateOp::Assign);
        (loss, grad)
    };

    let kl_loss = row_kl
        .mask_fill(bad_row, f32::NAN)
        .sum()
        .into_scalar::<f32>()
        * cfg.alpha_kl
        * tau
        * tau;
    assert!(kl_loss.is_finite(), "nonfinite KTDL loss on a valid row");
    DistillChunkOut {
        kl_loss,
        d_logits_kl: gradient * (cfg.alpha_kl * tau * out_scale),
    }
}

fn hash(data: &[u8]) -> [u8; 32] {
    let mut sha = Sha256::new();
    sha.update(data);
    sha.finalize()
}

// The streaming FIPS 180-4 implementation in tools.rs is module-private.
// Keep the same dependency-free implementation for standalone shard tooling.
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

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, activation::log_softmax};

    struct TestFile(PathBuf);

    impl TestFile {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!("ktdl-{}-{tag}.bin", std::process::id()));
            File::create_new(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn header(vocab_size: u32, top_k: u16, total_tokens: u64) -> KtdlHeader {
        KtdlHeader {
            version: 1,
            vocab_size,
            top_k,
            quant_mode: 0,
            temperature: 1.0,
            total_tokens,
            corpus_sha256: [0x42; 32],
        }
    }

    // Re-sign deliberately malformed files so format checks must reject them
    // independently of the integrity checks.
    fn reseal(bytes: &mut [u8]) {
        let payload = hash(&bytes[HEADER_BYTES..]);
        bytes[192..224].copy_from_slice(&payload);
        let digest = hash(&bytes[..224]);
        bytes[224..256].copy_from_slice(&digest);
    }

    #[test]
    fn ktdl_write_read_roundtrip_and_negative_rejection() {
        let file = TestFile::new("roundtrip");
        let path = &file.0;
        let logits = [
            [1.71, 0.0, -0.5, 2.4, -4.1, 1.1, 0.5, 2.4, 1.0],
            [4.23, 3.01, 2.3, -1.0, -7.0, 0.7, 1.0, 0.38, -0.5],
            [1.0; 9],
            [5.0, 4.0, 3.0, 2.0, -85.0, -86.0, -87.0, -88.0, -89.0],
            [-1.0, 2.31, 0.0, 0.2, 0.5, 2.0, -0.91, 1.3, -2.0],
        ];
        let mut h = header(9, 4, logits.len() as u64);
        let mut max_prob = 0.0f64;
        let mut max_tail = 0.0f64;
        let mut max_roundtrip = 0.0f32;
        for tau in [1.0, 2.0] {
            h.temperature = tau;
            let mut writer = KtdlWriter::create(path, h.clone()).unwrap();
            assert!(writer.write_logits(&[0.0; 8]).is_err());
            for row in &logits {
                writer.write_logits(row).unwrap();
            }
            assert!(writer.write_logits(&logits[0]).is_err());
            writer.finalize().unwrap();
            let bytes = fs::read(path).unwrap();
            assert_eq!(bytes.len(), 256 + logits.len() * 16);
            let mut reader = KtdlReader::open(path).unwrap();
            assert_eq!(reader.header(), &h);
            assert!(reader.paper17().is_none());
            assert_eq!(reader.sha256(), hash(&bytes));
            let digest = reader.distill_ktdl_sha256();
            assert_eq!(digest.len(), 64);
            assert_eq!(
                KtdlReader::open(path).unwrap().distill_ktdl_sha256(),
                digest
            );
            assert_eq!(reader.read_range(5, 0).unwrap(), KtdlBatchSlice::default());
            for (start, count) in [(5, 1), (6, 0), (u64::MAX, 1), (1, usize::MAX)] {
                assert!(reader.read_range(start, count).is_err());
            }

            for (start, count) in [(3, 2), (0, 1), (1, 3), (0, logits.len())] {
                let batch = reader.read_range(start as u64, count).unwrap();
                assert_eq!(batch.ids.len(), 4 * count);
                for i in 0..count {
                    let row = &logits[start + i];
                    let rec = quantize_teacher_topk_q8(row, 4, tau).unwrap();
                    let range = 4 * i..4 * i + 4;
                    assert_eq!(batch.tail_mass[i], rec.tail_mass);
                    assert_eq!(&batch.probs[range.clone()], &rec.probs);
                    assert_eq!(rec.probs.len(), 4);
                    let mut order: Vec<_> = (0..row.len()).collect();
                    order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
                    let peak = f64::from(row[order[0]]);
                    let weights = row.map(|x| ((f64::from(x) - peak) / f64::from(tau)).exp());
                    let sum: f64 = weights.iter().sum();
                    for (j, &id) in order[..4].iter().enumerate() {
                        assert_eq!(rec.ids[j], id as u16);
                        assert_eq!(batch.ids[4 * i + j], id as i32);
                        max_prob =
                            max_prob.max((f64::from(rec.probs[j]) - weights[id] / sum).abs());
                        max_roundtrip =
                            max_roundtrip.max((batch.probs[4 * i + j] - rec.probs[j]).abs());
                    }
                    let exact_tail = order[4..].iter().map(|&id| weights[id]).sum::<f64>() / sum;
                    max_tail = max_tail.max((f64::from(rec.tail_mass) - exact_tail).abs());
                    assert!((rec.probs.iter().sum::<f32>() + rec.tail_mass - 1.0).abs() < 2e-7);
                    assert!(rec.tail_mass > 0.0);
                }
            }
        }
        eprintln!("Q8 max_abs_prob={max_prob:e} tail={max_tail:e} roundtrip={max_roundtrip:e}");
        assert!(max_prob < 0.003 && max_tail < 1e-7 && max_roundtrip == 0.0);

        let good = fs::read(path).unwrap();
        let mut incomplete = KtdlWriter::create(path, h.clone()).unwrap();
        incomplete.write_logits(&logits[0]).unwrap();
        let tmp = incomplete.temp.path.clone();
        assert!(incomplete.finalize().is_err());
        assert!(!tmp.exists());
        assert_eq!(fs::read(path).unwrap(), good);
        for bad in [
            KtdlHeader {
                version: 2,
                ..h.clone()
            },
            KtdlHeader {
                quant_mode: 1,
                ..h.clone()
            },
            KtdlHeader {
                total_tokens: u64::MAX,
                ..h.clone()
            },
            KtdlHeader {
                vocab_size: 65537,
                ..h.clone()
            },
        ] {
            assert!(KtdlWriter::create(path, bad).is_err());
        }
        let reject = |bytes: &[u8]| {
            fs::write(path, bytes).unwrap();
            assert!(KtdlReader::open(path).is_err());
        };
        reject(&good[..255]);
        reject(&good[..good.len() - 1]);
        reject(&[good.as_slice(), &[0]].concat());
        for pos in [0, 170, 224, 256] {
            let mut bad = good.clone();
            bad[pos] ^= 1;
            reject(&bad);
        }
        let corrupt = |pos: usize, patch: &[u8]| {
            let mut bad = good.clone();
            bad[pos..pos + patch.len()].copy_from_slice(patch);
            reseal(&mut bad);
            reject(&bad);
        };
        corrupt(10, &[0, 0]);
        corrupt(10, &[10, 0]);
        corrupt(12, &[7]);
        corrupt(14, &[15, 0]);
        corrupt(52, &[2]);
        corrupt(56, &[1]);
        corrupt(256, &5.0f32.to_le_bytes());
        corrupt(260, &[9, 0]);
        corrupt(262, &good[260..262]);
        corrupt(268, &[0]);
        corrupt(268, &[255]);
        corrupt(269, &[3, 2, 1]);
        for x in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            corrupt(48, &x.to_le_bytes());
            assert!(quantize_teacher_topk_q8(&logits[0], 4, x).is_err());
        }
        for x in [f32::NAN, f32::INFINITY] {
            corrupt(256, &x.to_le_bytes());
            assert!(quantize_teacher_topk_q8(&[x, 1.0], 1, 1.0).is_err());
        }
        for k in [0, 10] {
            assert!(quantize_teacher_topk_q8(&logits[0], k, 1.0).is_err());
        }
        assert!(quantize_teacher_topk_q8(&[0.0, f32::NEG_INFINITY], 2, 1.0).is_err());
        let full = quantize_teacher_topk_q8(&[-0.0, 0.0, 0.0], 3, 1.0).unwrap();
        assert_eq!(full.ids, [0, 1, 2]);
        assert_eq!(full.tail_mass, 0.0);
    }

    #[test]
    fn ktdl_sequential_ranges_cross_buffer_boundaries() {
        let file = TestFile::new("stream");
        let mut writer = KtdlWriter::create(&file.0, header(32, 32, 2700)).unwrap();
        for i in 0..2700 {
            let mut row = [0.0; 32];
            row[i % 32] = 1.0;
            writer.write_logits(&row).unwrap();
        }
        writer.finalize().unwrap();
        let mut reader = KtdlReader::open(&file.0).unwrap();
        assert_eq!(reader.sha256(), hash(&fs::read(&file.0).unwrap()));
        for (start, count) in [(0, 2600), (2600, 30), (2630, 70), (25, 1)] {
            let out = reader.read_range(start, count).unwrap();
            for i in 0..count {
                assert_eq!(out.ids[32 * i], ((start as usize + i) % 32) as i32);
                assert_eq!(out.tail_mass[i], 0.0);
            }
        }
        drop(reader);
        let mut logits = vec![f32::NEG_INFINITY; MAX_VOCAB];
        logits[MAX_VOCAB - 1] = 0.0;
        let mut writer = KtdlWriter::create(&file.0, header(65536, 1, 1)).unwrap();
        writer.write_logits(&logits).unwrap();
        writer.finalize().unwrap();
        let row = KtdlReader::open(&file.0).unwrap().read_range(0, 1).unwrap();
        assert_eq!(row.ids, [65535]);
        assert_eq!(row.probs, [1.0]);
        assert_eq!(row.tail_mass, [0.0]);
    }

    #[test]
    fn ktdl_storage_footprint_matches_paper17_budget() {
        let h = header(16384, 32, 263_395_946);
        assert_eq!(h.record_bytes(), 100);
        assert_eq!(h.file_bytes().unwrap(), 26_339_594_856);
        assert_eq!(header(32768, 64, 1).record_bytes(), 196);

        let file = TestFile::new("paper17");
        let path = &file.0;
        let h = header(40, 32, 1);
        let meta = KtdlPaper17 {
            input_rows: 41,
            bos_id: 40,
            causal_window: 1024,
            first_ordinal: 17,
            gap_step: 0.125,
            tokenizer_sha256: [1; 32],
            teacher_sha256: [2; 32],
            layout_sha256: [3; 32],
        };
        let mut writer = KtdlWriter::create_paper17(path, h.clone(), meta.clone()).unwrap();
        let mut row = std::array::from_fn::<_, 40, _>(|i| -(i as f32) / 16.0);
        row[0] = 50.0;
        assert!(writer.write_logits(&row).is_err());
        row[0] = 0.0;
        writer.write_logits(&row).unwrap();
        writer.finalize().unwrap();

        let mut bytes = fs::read(path).unwrap();
        assert_eq!(bytes.len(), 356);
        assert_eq!(&bytes[..8], b"KTDL0001");
        assert_eq!(&bytes[8..16], &[0, 1, 32, 0, 1, 0, 100, 0]);
        assert_eq!(&bytes[324..330], &[0, 0, 1, 2, 2, 2]); // Round ties to even.
        let mut reader = KtdlReader::open(path).unwrap();
        assert_eq!(reader.header(), &h);
        assert_eq!(reader.paper17(), Some(&meta));
        assert!(reader.read_range(16, 1).is_err());
        assert_eq!(
            reader.read_range(17, 1).unwrap().ids,
            (0..32).collect::<Vec<_>>()
        );
        assert!(reader.read_range(18, 1).is_err());
        drop(reader);
        bytes[324] = 1;
        reseal(&mut bytes);
        fs::write(path, &bytes).unwrap();
        assert!(KtdlReader::open(path).is_err());
        bytes[324] = 0;
        bytes[48..52].copy_from_slice(&f32::NAN.to_le_bytes());
        reseal(&mut bytes);
        fs::write(path, &bytes).unwrap();
        assert!(KtdlReader::open(path).is_err());

        let mut writer = KtdlWriter::create(path, h).unwrap();
        writer.write_logits(&row).unwrap();
        writer.finalize().unwrap();
        assert_eq!(fs::metadata(path).unwrap().len(), 356);
        assert_eq!(
            KtdlReader::open(path)
                .unwrap()
                .read_range(0, 1)
                .unwrap()
                .ids
                .len(),
            32
        );
    }

    #[test]
    fn sha256_streaming_matches_fips_vector() {
        let mut sha = Sha256::new();
        for part in b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".chunks(7) {
            sha.update(part);
        }
        assert_eq!(
            sha.finalize(),
            [
                0x24, 0x8d, 0x6a, 0x61, 0xd2, 0x06, 0x38, 0xb8, 0xe5, 0xc0, 0x26, 0x93, 0x0c, 0x3e,
                0x60, 0x39, 0xa3, 0x3c, 0xe4, 0x59, 0x64, 0xff, 0x21, 0x67, 0xf6, 0xec, 0xed, 0xd4,
                0x19, 0xdb, 0x06, 0xc1,
            ]
        );
    }

    #[test]
    fn analytical_decoupled_topk_kl_matches_burn_autograd_exact() {
        let dev = Device::flex().autodiff();
        let logits = Tensor::<2>::from_data(
            [
                [0.2f32, 1.5, 0.1, -0.75, 0.0, 0.6],
                [-0.5, 0.3, 0.1, 0.4, -0.1, 1.0],
                [0.0; 6],
                [0.2, 0.8, 1.7, -2.0, 0.5, 1.0],
                [f32::NAN; 6],
            ],
            &dev,
        )
        .require_grad();
        let ids = Tensor::<2, Int>::from_data(
            [[3, 0, 2], [0, 5, 4], [1, 4, 3], [2, 3, 5], [-1, 9, 9]],
            &dev,
        );
        let complement =
            Tensor::<2, Int>::from_data([[1, 4, 5], [1, 2, 3], [0, 2, 5], [0, 1, 4]], &dev);
        let probs = Tensor::<2>::from_data(
            [
                [0.35f32, 0.2, 0.2],
                [1.0, 0.0, 0.0],
                [0.25, 0.25, 0.0],
                [0.0; 3],
                [f32::NAN; 3],
            ],
            &dev,
        );
        let tail = Tensor::<1>::from_data([0.25f32, 0.0, 0.5, 1.0, f32::NAN], &dev);
        let valid = Tensor::<1>::from_data([1.0f32, 1.0, 1.0, 1.0, 0.0], &dev);
        let scale = 1.375;
        let disabled = distill_topk_kl_chunk_analytical(
            &logits,
            &ids,
            &probs,
            &tail,
            &valid.ones_like(),
            DistillConfig {
                alpha_kl: 0.0,
                temperature: 1.0,
                include_tail: true,
            },
            scale,
        );
        assert_eq!(disabled.kl_loss, 0.0);
        assert_eq!(disabled.d_logits_kl.abs().sum().into_scalar::<f32>(), 0.0);
        for include_tail in [true, false] {
            for tau in [1.0, 2.0] {
                let cfg = DistillConfig {
                    alpha_kl: 0.375,
                    temperature: tau,
                    include_tail,
                };
                let out = distill_topk_kl_chunk_analytical(
                    &logits, &ids, &probs, &tail, &valid, cfg, scale,
                );
                assert!(!out.d_logits_kl.is_autodiff());
                assert!(!out.d_logits_kl.is_tracked());
                assert!(!out.d_logits_kl.is_require_grad());

                // Independent differentiable oracle. Exclude padding by slicing
                // and explicitly enumerate the complement, without scattering.
                let z = logits.clone().slice([0..4, 0..6]) / tau;
                let top = ids.clone().slice([0..4, 0..3]);
                let p = probs.clone().slice([0..4, 0..3]);
                let (p, log_q) = if include_tail {
                    let log_q = log_softmax(z, 1);
                    let log_tail = log_q
                        .clone()
                        .gather(1, complement.clone())
                        .exp()
                        .sum_dim(1)
                        .clamp_min(TAIL_FLOOR)
                        .log();
                    let t = tail.clone().slice(0..4).reshape([4, 1]);
                    (
                        Tensor::cat(vec![p, t], 1),
                        Tensor::cat(vec![log_q.gather(1, top), log_tail], 1),
                    )
                } else {
                    (
                        p.clone() / p.sum_dim(1).clamp_min(1e-12),
                        log_softmax(z.gather(1, top), 1),
                    )
                };
                let oracle = (p.clone() * (p.clamp_min(1e-30).log() - log_q)).sum()
                    * (cfg.alpha_kl * tau * tau);
                let loss_diff = (out.kl_loss - oracle.clone().into_scalar::<f32>()).abs();
                let grads = (oracle * scale).backward();
                let reference = logits
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .try_into_vec::<f32>()
                    .unwrap();
                let got = out.d_logits_kl.into_data().try_into_vec::<f32>().unwrap();
                assert_eq!(got.len(), reference.len());
                let mut max_diff = 0.0f32;
                for (&a, &b) in got.iter().zip(&reference) {
                    assert!(a.is_finite() && b.is_finite());
                    max_diff = max_diff.max((a - b).abs());
                }
                eprintln!(
                    "tail={include_tail} tau={tau} loss_diff={loss_diff:e} max_abs_diff={max_diff:e}"
                );
                assert!(loss_diff < 1e-6 && max_diff < 1e-6);
                for row in got.as_chunks::<6>().0 {
                    assert!(row.iter().sum::<f32>().abs() < 1e-6);
                }
                assert_eq!(&got[24..], &[0.0; 6]);
                let ignored = distill_topk_kl_chunk_analytical(
                    &logits,
                    &ids,
                    &probs,
                    &tail,
                    &valid.zeros_like(),
                    cfg,
                    scale,
                );
                assert_eq!(ignored.kl_loss, 0.0);
                assert_eq!(ignored.d_logits_kl.abs().sum().into_scalar::<f32>(), 0.0);
            }
        }
    }

    #[test]
    fn tiny_student_tail_matches_autograd_on_both_sides_of_floor() {
        let dev = Device::flex().autodiff();
        let ids = Tensor::<2, Int>::from_data([[0, 1]], &dev);
        let p = Tensor::<2>::from_data([[0.5f32, 0.25]], &dev);
        let tail = Tensor::<1>::from_data([0.25f32], &dev);
        let valid = Tensor::<1>::from_data([1.0f32], &dev);
        let cfg = DistillConfig {
            alpha_kl: 1.0,
            temperature: 1.0,
            include_tail: true,
        };
        for gap in [20.0f32, 40.0] {
            let z = Tensor::<2>::from_data([[0.0f32, -0.125, -gap]], &dev).require_grad();
            let out = distill_topk_kl_chunk_analytical(&z, &ids, &p, &tail, &valid, cfg, 1.0);
            let log_q = log_softmax(z.clone(), 1);
            let log_t = log_q
                .clone()
                .slice([0..1, 2..3])
                .exp()
                .clamp_min(TAIL_FLOOR)
                .log();
            let ce = (log_q.slice([0..1, 0..2]) * p.clone()).sum().neg() - log_t.sum() * 0.25;
            let reference = z.grad(&ce.backward()).unwrap();
            let diff = (reference - out.d_logits_kl)
                .abs()
                .max()
                .into_scalar::<f32>();
            eprintln!("gap={gap} clamped_tail_grad_diff={diff:e}");
            assert!(diff < 1e-6);
        }
    }
}
