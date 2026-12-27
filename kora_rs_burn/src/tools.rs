//! CPU-only, standard-library diagnostics for KORA2 v2, KBIN0001 and the unique corpus.
//! Binary payloads are streamed. No model, device or training runtime is needed.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const BUFFER_BYTES: usize = 128 * 1024;

fn open_file(path: &Path) -> Result<(BufReader<File>, u64), String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let size = file
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len();
    Ok((BufReader::new(file), size))
}

fn read_array<const N: usize>(reader: &mut impl Read) -> Result<[u8; N], String> {
    let mut bytes = [0; N];
    reader.read_exact(&mut bytes).map_err(|e| e.to_string())?;
    Ok(bytes)
}

fn list(f: &mut fmt::Formatter<'_>, label: &str, values: &[String]) -> fmt::Result {
    for name in values {
        writeln!(f, "  {label}  {name}")?;
    }
    Ok(())
}

#[derive(Debug)]
pub struct Kora2Inspection {
    pub file_bytes: u64,
    pub mode: String,
    pub tensor_count: usize,
    /// (storage dtype, number of tensors, encoded bytes excluding trailing alignment)
    pub dtype_counts: Vec<(String, usize, u64)>,
    pub payload_sha256_ok: bool,
    pub crc_ok_count: usize,
    pub crc_fail_names: Vec<String>,
    pub header_json: String,
}

impl fmt::Display for Kora2Inspection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "KORA2 v2  {}  {} bytes  {} tensors",
            self.mode, self.file_bytes, self.tensor_count
        )?;
        writeln!(
            f,
            "SHA-256 {}  CRC32 {}/{} OK",
            if self.payload_sha256_ok { "OK" } else { "FAIL" },
            self.crc_ok_count,
            self.tensor_count
        )?;
        writeln!(f, "{:<8} {:>8} {:>14}", "dtype", "tensors", "bytes")?;
        for (dtype, count, bytes) in &self.dtype_counts {
            writeln!(f, "{dtype:<8} {count:>8} {bytes:>14}")?;
        }
        list(f, "CRC32 FAIL", &self.crc_fail_names)
    }
}

const MAX_IMAGE: u64 = 8 << 30;

fn aligned(n: u64) -> u64 {
    // The file size limit also bounds all derived tensor sizes before rounding.
    (n + 63) & !63
}

struct Descriptor<'a> {
    name: &'a str,
    dtype: &'a str,
    offset: u64,
    nbytes: u64,
    crc32: u32,
}

fn descriptor<'a>(name: &'a str, value: &'a Json) -> Result<Descriptor<'a>, String> {
    let dtype = value.get("dtype")?.text()?;
    let offset = value.get("offset")?.uint()?;
    let nbytes = value.get("nbytes")?.uint()?;
    let crc = value.get("crc32")?.text()?;
    if crc.len() != 8 || !crc.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid CRC32 field".into());
    }
    let crc32 = u32::from_str_radix(crc, 16).map_err(|e| e.to_string())?;
    let mut elements = 1u64;
    let mut cols = 1;
    for dim in value.get("shape")?.array()? {
        cols = dim.uint()?;
        elements = elements
            .checked_mul(cols)
            .filter(|&n| n > 0 && n <= MAX_IMAGE * 2)
            .ok_or("invalid tensor size")?;
    }
    let rows = elements / cols;
    let expected = match dtype {
        "FP32" => elements * 4,
        "BF16" => elements * 2,
        "Q8_0" => aligned(elements) + rows * 4,
        "Q4_0" => {
            let blocks = rows * cols.div_ceil(32);
            aligned(blocks * 16) + blocks * 2
        }
        _ => return Err(format!("unknown dtype {dtype}")),
    };
    if nbytes != expected {
        return Err(format!("expected {expected} encoded bytes, got {nbytes}"));
    }
    Ok(Descriptor {
        name,
        dtype,
        offset,
        nbytes,
        crc32,
    })
}

/// Check structural integrity and every digest in one forward pass.
/// Invalid framing is an error. Checksum mismatches stay in the report so a
/// failed global hash never hides the identities of damaged tensors.
pub fn inspect_kora2(path: &Path) -> Result<Kora2Inspection, String> {
    let (mut reader, file_bytes) = open_file(path)?;
    if !(64..=MAX_IMAGE).contains(&file_bytes) || !file_bytes.is_multiple_of(64) {
        return Err("invalid KORA2 file length or alignment".into());
    }
    let prefix = read_array::<64>(&mut reader)?;
    if &prefix[..8] != b"KORA2\0\0\0" || prefix[8..12] != 2u32.to_le_bytes() {
        return Err("expected KORA2 v2 magic and version".into());
    }
    let hlen = u32::from_le_bytes(prefix[12..16].try_into().unwrap()) as u64;
    let base = u64::from_le_bytes(prefix[16..24].try_into().unwrap());
    let total = u64::from_le_bytes(prefix[24..32].try_into().unwrap());
    if hlen > 4 << 20 || base != aligned(64 + hlen) || base >= file_bytes || total != file_bytes {
        return Err("invalid KORA2 header length, payload base or file size".into());
    }

    // SHA-256 covers [64, EOF), including the exact JSON bytes and all padding.
    let mut sha = Sha256::new();
    let mut header = vec![0; (base - 64) as usize];
    reader
        .read_exact(&mut header)
        .map_err(|e| format!("KORA2 header: {e}"))?;
    sha.update(&header);
    header.truncate(hlen as usize);
    let header_json = String::from_utf8(header).map_err(|e| format!("KORA2 header: {e}"))?;
    let root = Json::parse(&header_json)?;
    if root.get("format")?.text()? != "KORA2" || root.get("version")?.uint()? != 2 {
        return Err("invalid KORA2 JSON format or version".into());
    }
    let mode = root.get("mode")?.text()?.to_owned();
    if !matches!(mode.as_str(), "FP32" | "BF16" | "Q8_0" | "Q4_0") {
        return Err(format!("unsupported KORA2 mode {mode}"));
    }
    let mut tensors = Vec::new();
    for (name, value) in root.get("tensors")?.object()? {
        tensors.push(descriptor(name, value).map_err(|e| format!("tensor {name}: {e}"))?);
    }
    tensors.sort_unstable_by_key(|t| t.offset);
    let mut next = 0;
    for t in &tensors {
        if t.offset != next || t.nbytes > file_bytes - base - next {
            return Err(format!("invalid offset, alignment or range for {}", t.name));
        }
        next += aligned(t.nbytes);
    }
    if base + next != file_bytes {
        return Err("unreferenced KORA2 payload bytes".into());
    }

    let mut counts = BTreeMap::<&str, (usize, u64)>::new();
    let mut crc_fail_names = Vec::new();
    let mut buf = vec![0; BUFFER_BYTES];
    for t in &tensors {
        let (count, bytes) = counts.entry(t.dtype).or_default();
        *count += 1;
        *bytes += t.nbytes;
        let mut crc = Crc32::new();
        let mut remaining = aligned(t.nbytes);
        let padding = remaining - t.nbytes;
        while remaining != 0 {
            let chunk = &mut buf[..remaining.min(BUFFER_BYTES as u64) as usize];
            reader
                .read_exact(chunk)
                .map_err(|e| format!("read {}: {e}", t.name))?;
            sha.update(chunk);
            remaining -= chunk.len() as u64;
            // Each chunk ends at a 64-byte boundary. Only the last has padding.
            let skip = if remaining == 0 { padding as usize } else { 0 };
            crc.update(&chunk[..chunk.len() - skip]);
        }
        if crc.finalize() != t.crc32 {
            crc_fail_names.push(t.name.to_owned());
        }
    }
    Ok(Kora2Inspection {
        file_bytes,
        mode,
        tensor_count: tensors.len(),
        dtype_counts: counts
            .into_iter()
            .map(|(k, (n, b))| (k.to_owned(), n, b))
            .collect(),
        payload_sha256_ok: sha.finalize() == prefix[32..64],
        crc_ok_count: tensors.len() - crc_fail_names.len(),
        crc_fail_names,
        header_json,
    })
}

#[derive(Debug)]
pub struct TensorDiff {
    pub name: String,
    pub shape: Vec<usize>,
    pub max_abs: f32,
    pub rmse: f64,
    pub cosine_sim: f64,
}

#[derive(Debug, Default)]
pub struct KbinDiffReport {
    pub matched: usize,
    pub only_in_a: Vec<String>,
    pub only_in_b: Vec<String>,
    pub shape_mismatches: Vec<String>,
    pub worst_max_abs: f32,
    pub top_diffs: Vec<TensorDiff>,
}

impl fmt::Display for KbinDiffReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "KBIN0001  {} matched  {} only A  {} only B  {} shape mismatches  max abs {:.6e}",
            self.matched,
            self.only_in_a.len(),
            self.only_in_b.len(),
            self.shape_mismatches.len(),
            self.worst_max_abs
        )?;
        list(f, "only A", &self.only_in_a)?;
        list(f, "only B", &self.only_in_b)?;
        list(f, "shape mismatch", &self.shape_mismatches)?;
        if !self.top_diffs.is_empty() {
            writeln!(
                f,
                "{:>13} {:>13} {:>11}  tensor  shape",
                "max abs", "RMSE", "cosine"
            )?;
            for d in &self.top_diffs {
                writeln!(
                    f,
                    "{:>13.6e} {:>13.6e} {:>11.8}  {}  {:?}",
                    d.max_abs, d.rmse, d.cosine_sim, d.name, d.shape
                )?;
            }
        }
        Ok(())
    }
}

struct KbinEntry {
    shape: Vec<usize>,
    integer: bool,
    offset: u64,
    bytes: u64,
}

impl KbinEntry {
    fn decode(&self, word: [u8; 4]) -> f64 {
        if self.integer {
            f64::from(i32::from_le_bytes(word))
        } else {
            f64::from(f32::from_le_bytes(word))
        }
    }
}

fn read_u32(reader: &mut impl Read) -> Result<u32, String> {
    Ok(u32::from_le_bytes(read_array(reader)?))
}

// Keep only the directory in memory, even when the archives are in different orders.
fn kbin_index(
    reader: &mut BufReader<File>,
    size: u64,
) -> Result<BTreeMap<String, KbinEntry>, String> {
    if &read_array::<8>(reader)? != b"KBIN0001" {
        return Err("invalid KBIN0001 magic".into());
    }
    let mut entries = BTreeMap::new();
    for _ in 0..read_u32(reader)? {
        let len = read_u32(reader)? as usize;
        if len > 1 << 20 {
            return Err("KBIN tensor name exceeds 1 MiB".into());
        }
        let mut name = vec![0; len];
        reader
            .read_exact(&mut name)
            .map_err(|e| format!("KBIN name: {e}"))?;
        let name = String::from_utf8(name).map_err(|e| format!("KBIN name: {e}"))?;
        let integer = match read_u32(reader)? {
            0 => false,
            1 => true,
            dtype => return Err(format!("unsupported dtype {dtype} for {name}")),
        };
        let rank = read_u32(reader)?;
        if rank > 1024 {
            return Err(format!("excessive KBIN rank {rank} for {name}"));
        }
        let mut shape = Vec::with_capacity(rank as usize);
        let mut bytes = 4u64;
        for _ in 0..rank {
            let d = read_u32(reader)?;
            bytes = bytes
                .checked_mul(u64::from(d))
                .ok_or_else(|| format!("size overflow for {name}"))?;
            shape.push(d as usize);
        }
        let offset = reader.stream_position().map_err(|e| e.to_string())?;
        if bytes > size.saturating_sub(offset) {
            return Err(format!("truncated KBIN payload for {name}"));
        }
        reader
            .seek(SeekFrom::Start(offset + bytes))
            .map_err(|e| e.to_string())?;
        let entry = KbinEntry {
            shape,
            integer,
            offset,
            bytes,
        };
        if entries.insert(name.clone(), entry).is_some() {
            return Err(format!("duplicate KBIN tensor {name}"));
        }
    }
    if reader.stream_position().map_err(|e| e.to_string())? != size {
        return Err("trailing KBIN data".into());
    }
    Ok(entries)
}

/// Compare equal shapes numerically, decoding each side as f32 or i32.
/// Two zero vectors have similarity 1, just one zero vector gives 0.
/// Non-finite inputs are errors. Ties in descending max absolute error use name order.
pub fn diff_kbin(path_a: &Path, path_b: &Path, top_k: usize) -> Result<KbinDiffReport, String> {
    let (mut a, size_a) = open_file(path_a)?;
    let (mut b, size_b) = open_file(path_b)?;
    let left = kbin_index(&mut a, size_a).map_err(|e| format!("{}: {e}", path_a.display()))?;
    let right = kbin_index(&mut b, size_b).map_err(|e| format!("{}: {e}", path_b.display()))?;
    let mut report = KbinDiffReport {
        only_in_b: right
            .keys()
            .filter(|k| !left.contains_key(*k))
            .cloned()
            .collect(),
        ..KbinDiffReport::default()
    };
    let mut buf_a = vec![0; BUFFER_BYTES];
    let mut buf_b = vec![0; BUFFER_BYTES];
    for (name, x) in left {
        let Some(y) = right.get(&name) else {
            report.only_in_a.push(name);
            continue;
        };
        if x.shape != y.shape {
            report.shape_mismatches.push(name);
            continue;
        }
        a.seek(SeekFrom::Start(x.offset))
            .map_err(|e| e.to_string())?;
        b.seek(SeekFrom::Start(y.offset))
            .map_err(|e| e.to_string())?;
        let mut remaining = x.bytes;
        let (mut max_abs, mut squared) = (0.0f64, 0.0);
        let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
        while remaining != 0 {
            let n = remaining.min(BUFFER_BYTES as u64) as usize;
            a.read_exact(&mut buf_a[..n])
                .map_err(|e| format!("A {name}: {e}"))?;
            b.read_exact(&mut buf_b[..n])
                .map_err(|e| format!("B {name}: {e}"))?;
            let (words_a, _) = buf_a[..n].as_chunks::<4>();
            let (words_b, _) = buf_b[..n].as_chunks::<4>();
            for (&wa, &wb) in words_a.iter().zip(words_b) {
                let (u, v) = (x.decode(wa), y.decode(wb));
                let delta = u - v;
                max_abs = max_abs.max(delta.abs());
                squared += delta * delta;
                xx += u * u;
                yy += v * v;
                xy += u * v;
            }
            remaining -= n as u64;
        }
        if !squared.is_finite() {
            return Err(format!("non-finite KBIN value in {name}"));
        }
        let cosine_sim = if squared == 0.0 {
            1.0
        } else if xx == 0.0 || yy == 0.0 {
            0.0
        } else {
            (xy / (xx * yy).sqrt()).clamp(-1.0, 1.0)
        };
        let rmse = (squared / (x.bytes / 4).max(1) as f64).sqrt();
        let max_abs = max_abs as f32;
        report.matched += 1;
        report.worst_max_abs = report.worst_max_abs.max(max_abs);
        if top_k != 0 {
            report.top_diffs.push(TensorDiff {
                name,
                shape: x.shape,
                max_abs,
                rmse,
                cosine_sim,
            });
        }
    }
    report.top_diffs.sort_unstable_by(|a, b| {
        b.max_abs
            .total_cmp(&a.max_abs)
            .then_with(|| a.name.cmp(&b.name))
    });
    report.top_diffs.truncate(top_k);
    Ok(report)
}

const DOMAINS: [&str; 3] = ["en", "cosmo", "code"];

/// Counts describe the requested manifest inventory, including any damaged
/// shards. Domain arrays are always ordered as en, cosmo, code.
#[derive(Debug)]
pub struct CorpusAuditReport {
    pub base_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub target_mib: usize,
    pub total_shards: usize,
    pub missing_files: Vec<String>,
    /// Includes incorrect token file lengths and malformed index files.
    pub bad_offset_files: Vec<String>,
    pub domain_shards: [usize; 3],
    pub domain_tokens: [u64; 3],
    pub domain_docs: [u64; 3],
}

impl fmt::Display for CorpusAuditReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Unique corpus  {} MiB  {} shards  {} missing  {} invalid",
            self.target_mib,
            self.total_shards,
            self.missing_files.len(),
            self.bad_offset_files.len()
        )?;
        writeln!(
            f,
            "{:<8} {:>8} {:>14} {:>12}",
            "domain", "shards", "tokens", "documents"
        )?;
        for (i, domain) in DOMAINS.iter().enumerate() {
            writeln!(
                f,
                "{domain:<8} {:>8} {:>14} {:>12}",
                self.domain_shards[i], self.domain_tokens[i], self.domain_docs[i]
            )?;
        }
        list(f, "missing", &self.missing_files)?;
        list(f, "invalid", &self.bad_offset_files)
    }
}

impl CorpusAuditReport {
    fn check_length(&mut self, path: &Path, expected: u64) -> Result<bool, String> {
        match fs::metadata(path) {
            Ok(m) if m.is_file() && m.len() == expected => return Ok(true),
            Ok(_) => self.bad_offset_files.push(path.display().to_string()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                self.missing_files.push(path.display().to_string())
            }
            Err(e) => return Err(format!("stat {}: {e}", path.display())),
        }
        Ok(false)
    }

    fn check_index(
        &mut self,
        path: &Path,
        count: u64,
        first: u64,
        last: u64,
    ) -> Result<(), String> {
        let bytes = count.checked_mul(8).ok_or("index byte length overflow")?;
        if !self.check_length(path, bytes)? {
            return Ok(());
        }
        let (mut reader, _) = open_file(path)?;
        let mut prev = 0;
        for i in 0..count {
            let word =
                read_array(&mut reader).map_err(|e| format!("read {}: {e}", path.display()))?;
            let value = u64::from_le_bytes(word);
            if (i == 0 && value != first)
                || (i > 0 && value <= prev)
                || (i == count - 1 && value != last)
            {
                self.bad_offset_files.push(path.display().to_string());
                break;
            }
            prev = value;
        }
        Ok(())
    }

    fn check_shard(
        &mut self,
        dir: &Path,
        name: &str,
        domain: usize,
        entry: &Json,
    ) -> Result<(), String> {
        let tokens = entry.get("tokens")?.uint()?;
        let docs = entry.get("documents")?.uint()?;
        if docs == 0 || tokens < docs {
            return Err(format!("invalid manifest token/document counts for {name}"));
        }
        let token_bytes = tokens.checked_mul(2).ok_or("token byte length overflow")?;
        self.check_length(&dir.join(format!("{name}.u16")), token_bytes)?;
        self.check_index(&dir.join(format!("{name}.u64")), docs + 1, 0, tokens)?;
        // Source row IDs are a separate increasing index, with no trailing sentinel.
        if let Some(hashes) = entry.object()?.get("sha256")
            && hashes.object()?.contains_key("rows.u64")
        {
            self.check_index(
                &dir.join(format!("{name}.rows.u64")),
                docs,
                entry.get("first_row")?.uint()?,
                entry.get("last_row")?.uint()?,
            )?;
        }
        self.total_shards += 1;
        self.domain_shards[domain] += 1;
        self.domain_tokens[domain] = self.domain_tokens[domain]
            .checked_add(tokens)
            .ok_or("domain token count overflow")?;
        self.domain_docs[domain] = self.domain_docs[domain]
            .checked_add(docs)
            .ok_or("domain document count overflow")?;
        Ok(())
    }
}

/// Audit the standard (unnormalized) 256, 512 or 1024 MiB view.
/// Accepts a versioned cache directory or its parent. Extensions live next
/// to the manifest. This checks file sizes and indices, not token content.
pub fn audit_1gib_corpus(
    base_dir: &Path,
    manifest_path: &Path,
    target_mib: usize,
) -> Result<CorpusAuditReport, String> {
    if !matches!(target_mib, 256 | 512 | 1024) {
        return Err(format!(
            "target_mib must be 256, 512 or 1024, got {target_mib}"
        ));
    }
    let source = fs::read_to_string(manifest_path)
        .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
    let manifest = Json::parse(&source)?;
    if manifest.get("schema")?.text()? != "kora-unique-extension-1" {
        return Err("unsupported unique corpus manifest schema".into());
    }
    if target_mib > 256 && manifest.get("available_mib")?.uint()? < target_mib as u64 {
        return Err(format!("manifest does not provide a {target_mib} MiB view"));
    }
    let base = manifest.get("base")?;
    let mut cache = base_dir.to_owned();
    if let Some(hash) = base.object()?.get("sha256") {
        let hash = hash.text()?;
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid manifest base SHA-256".into());
        }
        let version = base_dir.join(format!("v1_{hash}"));
        if version.is_dir() {
            cache = version;
        }
    }
    let mut report = CorpusAuditReport {
        base_dir: base_dir.to_owned(),
        manifest_path: manifest_path.to_owned(),
        target_mib,
        total_shards: 0,
        missing_files: Vec::new(),
        bad_offset_files: Vec::new(),
        domain_shards: [0; 3],
        domain_tokens: [0; 3],
        domain_docs: [0; 3],
    };
    let domains = base.get("domains")?;
    for (i, key) in DOMAINS.iter().enumerate() {
        report.check_shard(&cache, &format!("train_{key}"), i, domains.get(key)?)?;
    }
    if target_mib == 256 {
        return Ok(report);
    }

    let ext = manifest_path
        .parent()
        .ok_or("manifest has no parent directory")?;
    let mut names = BTreeSet::new();
    for shard in manifest.get("shards")?.array()? {
        let level = shard.get("level")?.uint()?;
        // Level zero replaces removed documents only in the normalized view.
        if level == 0 || level > target_mib as u64 {
            continue;
        }
        let name = shard.get("name")?.text()?;
        if name.is_empty()
            || name.contains(['/', '\\', ':', '\0'])
            || matches!(name, "." | "..")
            || !names.insert(name)
        {
            return Err(format!("invalid or duplicate shard name {name:?}"));
        }
        let key = shard.get("domain")?.text()?;
        let i = DOMAINS
            .iter()
            .position(|&domain| domain == key)
            .ok_or_else(|| format!("unknown domain {key}"))?;
        report.check_shard(ext, name, i, shard)?;
    }
    if let Some(views) = manifest.object()?.get("views") {
        let domains = views.get(&target_mib.to_string())?.get("domains")?;
        for (i, key) in DOMAINS.iter().enumerate() {
            let expected = domains.get(key)?;
            if expected.get("tokens")?.uint()? != report.domain_tokens[i]
                || expected.get("documents")?.uint()? != report.domain_docs[i]
            {
                return Err(format!(
                    "{target_mib} MiB manifest totals disagree for {key}"
                ));
            }
        }
    }
    Ok(report)
}

// Shared parser for the two JSON metadata formats. Only unsigned integers,
// strings and containers are queried. Validate other JSON values and discard them.
enum Json {
    Object(BTreeMap<String, Json>),
    Array(Vec<Json>),
    Text(String),
    Uint(u64),
    Other,
}

impl Json {
    fn parse(source: &str) -> Result<Self, String> {
        let mut input = JsonInput(source);
        let value = input
            .value(0)
            .map_err(|e| format!("JSON byte {}: {e}", source.len() - input.0.len()))?;
        input.ws();
        if !input.0.is_empty() {
            return Err("trailing data after JSON value".into());
        }
        Ok(value)
    }

    fn object(&self) -> Result<&BTreeMap<String, Self>, String> {
        match self {
            Self::Object(map) => Ok(map),
            _ => Err("expected JSON object".into()),
        }
    }

    fn get(&self, key: &str) -> Result<&Self, String> {
        self.object()?
            .get(key)
            .ok_or_else(|| format!("missing JSON field {key:?}"))
    }

    fn array(&self) -> Result<&[Self], String> {
        match self {
            Self::Array(items) => Ok(items),
            _ => Err("expected JSON array".into()),
        }
    }

    fn text(&self) -> Result<&str, String> {
        match self {
            Self::Text(s) => Ok(s),
            _ => Err("expected JSON string".into()),
        }
    }

    fn uint(&self) -> Result<u64, String> {
        match self {
            Self::Uint(n) => Ok(*n),
            _ => Err("expected unsigned JSON integer".into()),
        }
    }
}

struct JsonInput<'a>(&'a str);

impl JsonInput<'_> {
    fn ws(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\n', '\r', '\t']);
    }

    fn eat(&mut self, prefix: &str) -> bool {
        if let Some(rest) = self.0.strip_prefix(prefix) {
            self.0 = rest;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, token: &str) -> Result<(), String> {
        if !self.eat(token) {
            return Err(format!("expected {token:?}"));
        }
        Ok(())
    }

    fn next_char(&mut self) -> Result<char, String> {
        let c = self.0.chars().next().ok_or("unexpected end of string")?;
        self.0 = &self.0[c.len_utf8()..];
        Ok(c)
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let mut n = 0;
        for _ in 0..4 {
            n = n * 16
                + self
                    .next_char()?
                    .to_digit(16)
                    .ok_or("invalid Unicode escape")?;
        }
        Ok(n)
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect("\"")?;
        let mut result = String::new();
        loop {
            let c = match self.next_char()? {
                '"' => return Ok(result),
                '\\' => match self.next_char()? {
                    c @ ('\\' | '"' | '/') => c,
                    'n' => '\n',
                    't' => '\t',
                    'r' => '\r',
                    'b' => '\u{8}',
                    'f' => '\u{c}',
                    'u' => {
                        let mut n = self.hex4()?;
                        if (0xd800..=0xdbff).contains(&n) {
                            self.expect("\\u")?;
                            let low = self.hex4()?;
                            if !(0xdc00..=0xdfff).contains(&low) {
                                return Err("invalid low surrogate".into());
                            }
                            n = 0x10000 + (n - 0xd800) * 1024 + (low - 0xdc00);
                        }
                        char::from_u32(n).ok_or("invalid Unicode scalar")?
                    }
                    _ => return Err("invalid string escape".into()),
                },
                c if c < ' ' => return Err("control character in string".into()),
                c => c,
            };
            result.push(c);
        }
    }

    fn digits(&mut self) -> Result<(), String> {
        let rest = self.0.trim_start_matches(|c: char| c.is_ascii_digit());
        if rest.len() == self.0.len() {
            return Err("expected a digit".into());
        }
        self.0 = rest;
        Ok(())
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.0;
        let mut unsigned = !self.eat("-");
        if !self.eat("0") {
            self.digits()?;
        }
        if self.eat(".") {
            unsigned = false;
            self.digits()?;
        }
        if self.eat("e") || self.eat("E") {
            unsigned = false;
            if !self.eat("+") {
                self.eat("-");
            }
            self.digits()?;
        }
        if unsigned {
            let digits = &start[..start.len() - self.0.len()];
            return digits
                .parse()
                .map(Json::Uint)
                .map_err(|_| "integer overflow".into());
        }
        Ok(Json::Other)
    }

    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > 64 {
            return Err("excessive nesting".into());
        }
        self.ws();
        if self.eat("{") {
            let mut map = BTreeMap::new();
            self.ws();
            if !self.eat("}") {
                loop {
                    self.ws();
                    let key = self.string()?;
                    self.ws();
                    self.expect(":")?;
                    if map.insert(key, self.value(depth + 1)?).is_some() {
                        return Err("duplicate object key".into());
                    }
                    self.ws();
                    if self.eat("}") {
                        break;
                    }
                    self.expect(",")?;
                }
            }
            Ok(Json::Object(map))
        } else if self.eat("[") {
            let mut array = Vec::new();
            self.ws();
            if !self.eat("]") {
                loop {
                    array.push(self.value(depth + 1)?);
                    self.ws();
                    if self.eat("]") {
                        break;
                    }
                    self.expect(",")?;
                }
            }
            Ok(Json::Array(array))
        } else if self.0.starts_with('"') {
            self.string().map(Json::Text)
        } else if self.eat("true") || self.eat("false") || self.eat("null") {
            Ok(Json::Other)
        } else {
            self.number()
        }
    }
}

// Standalone copies of the exporter's IEEE CRC32 and FIPS 180-4 SHA-256.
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "kora-tools-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }

        fn write(&self, name: &str, data: impl AsRef<[u8]>) -> PathBuf {
            let path = self.0.join(name);
            fs::write(&path, data).unwrap();
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            for entry in fs::read_dir(&self.0).unwrap() {
                fs::remove_file(entry.unwrap().path()).unwrap();
            }
            fs::remove_dir(&self.0).unwrap();
        }
    }

    fn project() -> PathBuf {
        if let Some(dir) = option_env!("CARGO_MANIFEST_DIR") {
            return PathBuf::from(dir);
        }
        let source = std::path::absolute(file!()).unwrap();
        source.parent().unwrap().parent().unwrap().to_owned()
    }

    #[test]
    fn real_kora2_modes_if_present() {
        for mode in ["fp32", "bf16", "q8_0", "q4_0"] {
            let path = project().join(format!("artifacts/mini_510m_burn_{mode}.kora2"));
            if !path.is_file() {
                eprintln!("Skipping unavailable {}", path.display());
                continue;
            }
            let r = inspect_kora2(&path).unwrap();
            assert_eq!(r.mode, mode.to_ascii_uppercase());
            assert_eq!(r.file_bytes, fs::metadata(path).unwrap().len());
            assert!(r.payload_sha256_ok, "{r}");
            assert!(r.crc_fail_names.is_empty(), "{r}");
            assert_eq!(r.crc_ok_count, r.tensor_count);
            assert!(r.tensor_count > 0);
            assert_eq!(
                r.dtype_counts.iter().map(|x| x.1).sum::<usize>(),
                r.tensor_count
            );
            println!("{r}");
        }
    }

    #[test]
    fn checksum_vectors() {
        let mut sha = Sha256::new();
        sha.update(b"a");
        sha.update(b"bc");
        let digest: String = sha.finalize().iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            digest,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut crc = Crc32::new();
        crc.update(b"123456789");
        assert_eq!(crc.finalize(), 0xcbf43926);
    }

    #[test]
    fn kora2_distinguishes_padding_corruption_from_tensor_corruption() {
        let tmp = TempDir::new();
        // Two zero f32 values, stored in the reverse of lexical order.
        let header = r#"{"format":"KORA2","version":2,"mode":"FP32","tensors":{
            "a":{"dtype":"FP32","shape":[1],"offset":64,"nbytes":4,"crc32":"2144df1c"},
            "z":{"dtype":"FP32","shape":[],"offset":0,"nbytes":4,"crc32":"2144df1c"}}}"#;
        let base = aligned(64 + header.len() as u64);
        let total = base + 128;
        let mut image = vec![0; total as usize];
        image[..8].copy_from_slice(b"KORA2\0\0\0");
        image[8..12].copy_from_slice(&2u32.to_le_bytes());
        image[12..16].copy_from_slice(&(header.len() as u32).to_le_bytes());
        image[16..24].copy_from_slice(&base.to_le_bytes());
        image[24..32].copy_from_slice(&total.to_le_bytes());
        image[64..64 + header.len()].copy_from_slice(header.as_bytes());
        let mut sha = Sha256::new();
        sha.update(&image[64..]);
        image[32..64].copy_from_slice(&sha.finalize());
        let check = |bytes: &[u8]| inspect_kora2(&tmp.write("image.kora2", bytes));
        let r = check(&image).unwrap();
        assert!(r.payload_sha256_ok);
        assert_eq!(r.header_json, header);
        assert_eq!(r.dtype_counts, [("FP32".to_owned(), 2, 8)]);

        image[base as usize + 4] = 1;
        let r = check(&image).unwrap();
        assert!(!r.payload_sha256_ok);
        assert_eq!(r.crc_ok_count, 2);
        image[base as usize] = 1;
        let r = check(&image).unwrap();
        assert_eq!(r.crc_fail_names, ["z"]);
        assert_eq!(r.crc_ok_count, 1);
        image[base as usize + 64] = 1;
        assert_eq!(check(&image).unwrap().crc_fail_names, ["z", "a"]);
        let bad = header.replace(":64,", ":63,");
        image[64..64 + header.len()].copy_from_slice(bad.as_bytes());
        assert!(check(&image).unwrap_err().contains("offset"));
        assert!(check(&image[..image.len() - 1]).is_err());
    }

    // Test values are raw little-endian words, allowing exact i32 and f32 fixtures.
    fn kbin(entries: &[(&str, u32, &[u32], &[u32])]) -> Vec<u8> {
        let mut bytes = b"KBIN0001".to_vec();
        bytes.extend((entries.len() as u32).to_le_bytes());
        for &(name, dtype, shape, words) in entries {
            bytes.extend((name.len() as u32).to_le_bytes());
            bytes.extend(name.as_bytes());
            bytes.extend(dtype.to_le_bytes());
            bytes.extend((shape.len() as u32).to_le_bytes());
            for n in shape.iter().chain(words) {
                bytes.extend(n.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn real_kbin_self_diff_if_present() {
        let path = project().join("artifacts/mini_510m_ref.kbin");
        if !path.is_file() {
            eprintln!("Skipping unavailable {}", path.display());
            return;
        }
        let r = diff_kbin(&path, &path, 3).unwrap();
        assert!(r.matched > 0);
        assert_eq!(r.worst_max_abs, 0.0);
        assert!(r.only_in_a.is_empty() && r.only_in_b.is_empty() && r.shape_mismatches.is_empty());
        println!("{r}");
    }

    #[test]
    fn kbin_difference_in_final_partial_buffer() {
        let tmp = TempDir::new();
        let n = BUFFER_BYTES / 4 + 1;
        let mut words = vec![0; n];
        let shape = [n as u32];
        let a = tmp.write("a", kbin(&[("tail", 0, &shape, &words)]));
        words[n - 1] = (-3.0f32).to_bits();
        let b = tmp.write("b", kbin(&[("tail", 0, &shape, &words)]));
        let report = diff_kbin(&a, &b, 1).unwrap();
        let d = &report.top_diffs[0];
        assert_eq!(d.max_abs, 3.0);
        assert_eq!(d.rmse, (9.0 / n as f64).sqrt());
        assert_eq!(d.cosine_sim, 0.0);
    }

    #[test]
    fn kbin_identical_reordered_and_zero_vectors() {
        let tmp = TempDir::new();
        let data = [1.0f32.to_bits(), (-2.0f32).to_bits()];
        let mut entries: [(&str, u32, &[u32], &[u32]); 3] = [
            ("weights", 0, &[2], &data),
            ("zero", 1, &[], &[0]),
            ("empty", 0, &[0], &[]),
        ];
        let a = tmp.write("a", kbin(&entries));
        entries.reverse();
        let b = tmp.write("b", kbin(&entries));
        let r = diff_kbin(&a, &b, 9).unwrap();
        assert_eq!(r.matched, 3);
        assert_eq!(r.worst_max_abs, 0.0);
        assert_eq!(r.top_diffs.len(), 3);
        assert!(
            r.top_diffs
                .iter()
                .all(|d| d.max_abs == 0.0 && d.rmse == 0.0 && d.cosine_sim == 1.0)
        );
    }

    #[test]
    fn kbin_perturbed_missing_keys_and_shape_mismatches() {
        let tmp = TempDir::new();
        let a = tmp.write(
            "a",
            kbin(&[
                ("weights", 0, &[2], &[3f32.to_bits(), 4f32.to_bits()]),
                ("index", 1, &[], &[16_777_217]),
                ("x", 0, &[1, 1], &[0]),
                ("old", 0, &[], &[0]),
            ]),
        );
        let b = tmp.write(
            "b",
            kbin(&[
                ("new", 1, &[], &[1]),
                ("x", 0, &[1], &[0]),
                ("index", 1, &[], &[16_777_216]),
                ("weights", 0, &[2], &[3f32.to_bits(), 0]),
            ]),
        );
        let r = diff_kbin(&a, &b, 2).unwrap();
        assert_eq!(r.matched, 2);
        assert_eq!(r.only_in_a, ["old"]);
        assert_eq!(r.only_in_b, ["new"]);
        assert_eq!(r.shape_mismatches, ["x"]);
        assert_eq!(r.worst_max_abs, 4.0);
        let d = &r.top_diffs[0];
        assert_eq!(d.name, "weights");
        assert_eq!(d.shape, [2]);
        assert_eq!(d.max_abs, 4.0);
        assert_eq!(d.rmse, 8f64.sqrt());
        assert!((d.cosine_sim - 0.6).abs() < 1e-12);
        assert_eq!(r.top_diffs[1].max_abs, 1.0);
        assert!(r.to_string().contains("weights"));
        assert_eq!(diff_kbin(&a, &b, 1).unwrap().top_diffs.len(), 1);
        let none = diff_kbin(&a, &b, 0).unwrap();
        assert!(none.top_diffs.is_empty());
        assert_eq!(none.worst_max_abs, 4.0);
    }

    #[test]
    fn kbin_rejects_malformed_or_nonfinite_inputs() {
        let tmp = TempDir::new();
        let good = tmp.write("good", kbin(&[("a", 0, &[], &[0])]));
        for bad in [
            kbin(&[("a", 0, &[], &[f32::NAN.to_bits()])]),
            kbin(&[("a", 0, &[2], &[1])]),
            kbin(&[("a", 0, &[], &[1]), ("a", 0, &[], &[1])]),
            kbin(&[("a", 2, &[], &[0])]),
            kbin(&[("a", 0, &[u32::MAX, u32::MAX], &[])]),
        ] {
            assert!(diff_kbin(&good, &tmp.write("bad", bad), 0).is_err());
        }
    }

    #[test]
    fn real_corpus_views_if_present() {
        let project = project();
        let root = project.parent().unwrap();
        let pipeline = root.join("kora_data_pipeline");
        let manifest = pipeline.join("cache_1gib_unique/manifest_1gib_unique.json");
        let Some(base) = [pipeline.join("local_cache_v7"), root.join("local_cache_v7")]
            .into_iter()
            .find(|p| p.is_dir())
        else {
            eprintln!("Skipping unavailable local_cache_v7");
            return;
        };
        if !manifest.is_file() {
            eprintln!("Skipping unavailable {}", manifest.display());
            return;
        }
        for (mib, shards, tokens, docs) in [
            (
                256,
                [1, 1, 1],
                [29_530_813, 16_966_273, 19_333_504],
                [24_547, 21_546, 8_433],
            ),
            (
                512,
                [16, 11, 9],
                [59_109_235, 33_954_214, 38_715_737],
                [49_616, 43_050, 16_773],
            ),
            (
                1024,
                [45, 31, 25],
                [118_104_057, 67_931_274, 77_360_727],
                [100_698, 85_946, 33_271],
            ),
        ] {
            let r = audit_1gib_corpus(&base, &manifest, mib).unwrap();
            assert!(r.missing_files.is_empty(), "{r}");
            assert!(r.bad_offset_files.is_empty(), "{r}");
            assert_eq!(r.domain_shards, shards);
            assert_eq!(r.total_shards, shards.iter().sum::<usize>());
            assert_eq!(r.domain_tokens, tokens);
            assert_eq!(r.domain_docs, docs);
            if mib == 1024 {
                assert_eq!(r.total_shards, 101);
            }
            println!("{r}");
        }
    }

    fn offsets(values: &[u64]) -> Vec<u8> {
        values.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn corpus_reports_missing_files_wrong_lengths_and_invalid_indices() {
        let tmp = TempDir::new();
        let manifest = tmp.write(
            "manifest.json",
            r#"{
            "schema":"kora-unique-extension-1","available_mib":1024,
            "base":{"domains":{
                "en":{"documents":2,"tokens":4},
                "cosmo":{"documents":2,"tokens":4},
                "code":{"documents":2,"tokens":4}}},
            "shards":[{"name":"ext","domain":"en","level":1024,"documents":2,"tokens":4,
                "first_row":7,"last_row":9,"sha256":{"rows.u64":"unused"}}]
        }"#,
        );
        for name in ["train_en", "train_cosmo", "train_code", "ext"] {
            tmp.write(&format!("{name}.u16"), [0; 8]);
            tmp.write(&format!("{name}.u64"), offsets(&[0, 2, 4]));
        }
        let audit = || audit_1gib_corpus(&tmp.0, &manifest, 1024).unwrap();
        assert_eq!(
            audit().missing_files,
            [tmp.0.join("ext.rows.u64").display().to_string()]
        );
        tmp.write("ext.rows.u64", offsets(&[7, 9]));
        assert!(audit().bad_offset_files.is_empty());
        for bad in [
            &[1, 2, 4][..],
            &[0, 0, 4],
            &[0, 3, 3],
            &[0, 5, 4],
            &[0, 2, 5],
            &[0, 4],
        ] {
            let path = tmp.write("ext.u64", offsets(bad));
            assert_eq!(audit().bad_offset_files, [path.display().to_string()]);
        }
        tmp.write("train_cosmo.u16", [0; 7]);
        tmp.write("train_code.u64", [0; 23]);
        tmp.write("ext.rows.u64", offsets(&[7, 7]));
        fs::remove_file(tmp.0.join("train_en.u16")).unwrap();
        fs::remove_file(tmp.0.join("train_en.u64")).unwrap();
        let r = audit();
        assert_eq!(r.total_shards, 4);
        assert_eq!(r.bad_offset_files.len(), 4);
        assert_eq!(r.missing_files.len(), 2);
        assert!(audit_1gib_corpus(&tmp.0, &manifest, 300).is_err());
    }

    #[test]
    fn json_accepts_escapes_and_rejects_ambiguous_metadata() {
        let j = Json::parse(r#"{"\u006dode":"\ud83d\ude00","other":[-2.1e+4,true,false,null]}"#)
            .unwrap();
        assert_eq!(j.get("mode").unwrap().text().unwrap(), "\u{1f600}");
        for bad in [
            r#"{"a":1,"\u0061":2}"#,
            "[01]",
            "[]x",
            r#""\ud800""#,
            "[1,]",
            "1e-",
        ] {
            assert!(Json::parse(bad).is_err(), "{bad}");
        }
    }
}
