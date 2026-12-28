//! Host-side CorpusV2 streams, document layouts, and 32K held-out evaluation.
//! Each domain retains only its current shard. A failed read leaves the cursor unchanged.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::str::FromStr;

// Shared by the tokenizer and the line-oriented post-training readers. Keep
// numeric lexemes intact so large integer IDs and math answers never pass via f64.
#[derive(Debug, PartialEq)]
enum Json {
    Object(HashMap<String, Json>),
    Array(Vec<Json>),
    Str(String),
    Number(String),
    Bool(bool),
    Null,
}

impl Json {
    fn parse(text: &str) -> Result<Self, String> {
        let mut reader = JsonReader { text, pos: 0 };
        let value = reader.value(0)?;
        if reader.peek().is_some() {
            return Err(format!("trailing JSON at byte {}", reader.pos));
        }
        Ok(value)
    }

    fn get(&self, key: &str) -> Option<&Self> {
        if let Self::Object(map) = self {
            map.get(key)
        } else {
            None
        }
    }

    fn field(&self, key: &str) -> Result<&Self, String> {
        self.get(key)
            .ok_or_else(|| format!("missing JSON field {key:?}"))
    }

    fn string(&self) -> Result<&str, String> {
        if let Self::Str(s) = self {
            Ok(s)
        } else {
            Err("expected JSON string".into())
        }
    }

    fn array(&self) -> Result<&[Self], String> {
        if let Self::Array(a) = self {
            Ok(a)
        } else {
            Err("expected JSON array".into())
        }
    }
}

struct JsonReader<'a> {
    text: &'a str,
    pos: usize,
}

impl JsonReader<'_> {
    fn byte(&self) -> Option<u8> {
        self.text.as_bytes().get(self.pos).copied()
    }

    fn peek(&mut self) -> Option<u8> {
        while matches!(self.byte(), Some(b' ' | b'\r' | b'\n' | b'\t')) {
            self.pos += 1;
        }
        self.byte()
    }

    fn take(&mut self, b: u8) -> bool {
        if self.peek() == Some(b) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn hex4(&mut self) -> Result<u16, String> {
        let digits = self
            .text
            .get(self.pos..self.pos + 4)
            .ok_or("truncated Unicode escape")?;
        if !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid Unicode escape".into());
        }
        self.pos += 4;
        u16::from_str_radix(digits, 16).map_err(|e| e.to_string())
    }

    fn string(&mut self) -> Result<String, String> {
        if !self.take(b'"') {
            return Err(format!("expected string at byte {}", self.pos));
        }
        let mut out = String::new();
        let mut start = self.pos;
        while let Some(b) = self.byte() {
            self.pos += 1;
            match b {
                b'"' => {
                    out.push_str(&self.text[start..self.pos - 1]);
                    return Ok(out);
                }
                b'\\' => {
                    out.push_str(&self.text[start..self.pos - 1]);
                    let escape = self.byte().ok_or("missing escape")?;
                    self.pos += 1;
                    out.push(match escape {
                        b'"' | b'/' | b'\\' => escape as char,
                        b'b' => '\x08',
                        b'f' => '\x0c',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let hi = self.hex4()?;
                            let cp = if (0xd800..=0xdbff).contains(&hi) {
                                if !self.text[self.pos..].starts_with("\\u") {
                                    return Err("missing low surrogate".into());
                                }
                                self.pos += 2;
                                let lo = self.hex4()?;
                                if !(0xdc00..=0xdfff).contains(&lo) {
                                    return Err("invalid low surrogate".into());
                                }
                                0x10000 + ((hi as u32 - 0xd800) << 10) + (lo as u32 - 0xdc00)
                            } else {
                                hi as u32
                            };
                            char::from_u32(cp).ok_or("invalid Unicode scalar")?
                        }
                        _ => return Err("invalid JSON escape".into()),
                    });
                    start = self.pos;
                }
                0..=31 => return Err("unescaped control in JSON string".into()),
                _ => {}
            }
        }
        Err("unterminated JSON string".into())
    }

    fn digits(&mut self) -> Result<(), String> {
        let start = self.pos;
        while matches!(self.byte(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == start {
            Err(format!("expected digit at byte {start}"))
        } else {
            Ok(())
        }
    }

    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > 64 {
            return Err("JSON nesting exceeds 64".into());
        }
        match self.peek() {
            Some(b'{') => {
                self.pos += 1;
                let mut map = HashMap::new();
                if !self.take(b'}') {
                    loop {
                        let key = self.string()?;
                        if !self.take(b':') {
                            return Err(format!("missing colon after {key:?}"));
                        }
                        if map.insert(key, self.value(depth + 1)?).is_some() {
                            return Err(format!("duplicate JSON key at byte {}", self.pos));
                        }
                        if self.take(b'}') {
                            break;
                        }
                        if !self.take(b',') {
                            return Err(format!("expected comma at byte {}", self.pos));
                        }
                    }
                }
                Ok(Json::Object(map))
            }
            Some(b'[') => {
                self.pos += 1;
                let mut values = Vec::new();
                if !self.take(b']') {
                    loop {
                        values.push(self.value(depth + 1)?);
                        if self.take(b']') {
                            break;
                        }
                        if !self.take(b',') {
                            return Err(format!("expected comma at byte {}", self.pos));
                        }
                    }
                }
                Ok(Json::Array(values))
            }
            Some(b'"') => self.string().map(Json::Str),
            Some(b'-' | b'0'..=b'9') => {
                let start = self.pos;
                if self.byte() == Some(b'-') {
                    self.pos += 1;
                }
                if self.byte() == Some(b'0') {
                    self.pos += 1;
                } else {
                    self.digits()?;
                }
                if self.byte() == Some(b'.') {
                    self.pos += 1;
                    self.digits()?;
                }
                if matches!(self.byte(), Some(b'e' | b'E')) {
                    self.pos += 1;
                    if matches!(self.byte(), Some(b'+' | b'-')) {
                        self.pos += 1;
                    }
                    self.digits()?;
                }
                Ok(Json::Number(self.text[start..self.pos].into()))
            }
            _ => {
                for (word, value) in [
                    ("null", Json::Null),
                    ("false", Json::Bool(false)),
                    ("true", Json::Bool(true)),
                ] {
                    if self.text[self.pos..].starts_with(word) {
                        self.pos += word.len();
                        return Ok(value);
                    }
                }
                Err(format!("expected JSON value at byte {}", self.pos))
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BatchData {
    pub x: Vec<u32>,
    pub y: Vec<u32>,
    pub doc_id: Vec<i32>,
    pub rel_pos: Vec<i32>,
    pub valid: Vec<f32>,
    pub batch: usize,
    pub seq: usize,
}

impl BatchData {
    /// Burn DocumentLayout numbers a leading continuation zero, then increments at each BOS.
    fn from_cpu(
        x: Vec<u32>,
        y: Vec<u32>,
        batch: usize,
        seq: usize,
        vocab: usize,
        bos: u32,
    ) -> Self {
        debug_assert_eq!(x.len(), batch * seq);
        debug_assert_eq!(x.len(), y.len());
        let mut doc_id = Vec::with_capacity(x.len());
        let mut rel_pos = Vec::with_capacity(x.len());
        for row in x.chunks_exact(seq) {
            let (mut id, mut start) = (0, 0);
            for (t, &token) in row.iter().enumerate() {
                if token == bos {
                    id += 1;
                    start = t;
                }
                doc_id.push(id);
                rel_pos.push((t - start) as i32);
            }
        }
        let valid = y
            .iter()
            .map(|&id| f32::from((id as usize) < vocab && id != bos))
            .collect();
        Self {
            x,
            y,
            doc_id,
            rel_pos,
            valid,
            batch,
            seq,
        }
    }
}

/// Seeded content with repeating motifs and variable-length documents.
/// Every target is content. BOS replaces the predecessor at a document boundary.
pub fn synthetic_batch(batch: usize, seq: usize, vocab: usize, bos: u32, seed: u64) -> BatchData {
    assert!(seq > 0 && seq <= i32::MAX as usize && batch > 0);
    assert!((2..=u32::MAX as usize).contains(&vocab) && (bos as usize) < vocab);
    let size = batch.checked_mul(seq).expect("batch size overflow");
    let (mut x, mut y) = (Vec::with_capacity(size), Vec::with_capacity(size));
    let mut state = seed;
    let mut random = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    let motif = [3, 7, 11, 15, 7, 11];
    let low = if bos == 0 && vocab == 32768 { 8 } else { 0 };
    let choices = vocab as u32 - low - u32::from(bos >= low);
    for _ in 0..batch {
        let mut remaining = seq;
        while remaining > 0 {
            let typical = (seq / 3).clamp(1, 64);
            let len = (typical / 2 + 1 + random() as usize % typical).min(remaining);
            let mut prev = bos;
            let shift = random();
            for t in 0..len {
                let r = if t % 16 < motif.len() {
                    shift.wrapping_add(motif[t % 16])
                } else {
                    random()
                };
                let token = low + r % choices;
                x.push(prev);
                prev = token + u32::from(bos >= low && token >= bos);
                y.push(prev);
            }
            remaining -= len;
        }
    }
    BatchData::from_cpu(x, y, batch, seq, vocab, bos)
}

/// Append a slice of a single raw document. A window continuation sees its
/// immediate predecessor, whereas a document start always sees BOS.
fn append_document(
    doc: &[u16],
    start: usize,
    count: usize,
    bos: u32,
    x: &mut Vec<u32>,
    y: &mut Vec<u32>,
) {
    debug_assert!(count > 0);
    let end = start + count;
    x.push(if start == 0 {
        bos
    } else {
        u32::from(doc[start - 1])
    });
    x.extend(doc[start..end - 1].iter().copied().map(u32::from));
    y.extend(doc[start..end].iter().copied().map(u32::from));
}

fn read_u16_file(path: &Path) -> Result<Vec<u16>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    let (pairs, remainder) = bytes.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(format!("odd byte count in {}", path.display()));
    }
    Ok(pairs.iter().copied().map(u16::from_le_bytes).collect())
}

/// Read little-endian document boundaries, including the final exclusive endpoint.
fn read_offsets(path: &Path, len: usize) -> Result<Vec<usize>, String> {
    let raw = fs::read(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    let (words, remainder) = raw.as_chunks::<8>();
    if !remainder.is_empty() {
        return Err(format!("misaligned u64 offsets in {}", path.display()));
    }
    let offsets = words
        .iter()
        .map(|&word| {
            usize::try_from(u64::from_le_bytes(word))
                .map_err(|_| format!("offset overflow in {}", path.display()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if offsets.first() != Some(&0)
        || offsets.last() != Some(&len)
        || offsets.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(format!(
            "invalid document offsets for {len} tokens in {}",
            path.display()
        ));
    }
    Ok(offsets)
}

const MAX_DOMAINS: usize = 16;

#[derive(Clone, Debug, PartialEq)]
pub struct CorpusV2Manifest {
    pub schema: String,
    pub profile: String,
    pub vocab_size: usize,
    pub bos_id: u16,
    pub eos_id: Option<u16>,
    pub tokenizer_sha256: String,
    pub decay_start_frac: f64,
    pub domains: Vec<DomainManifest>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DomainManifest {
    pub name: String,
    pub base_weight: f64,
    pub anneal_weight: f64,
    pub shards: Vec<ShardManifest>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShardManifest {
    pub stem: String,
    pub documents: usize,
    pub tokens: u64,
    pub bytes: u64,
    pub sha256_u16: String,
    pub sha256_u64: String,
}

impl ShardManifest {
    // Include both file digests and accounting metadata so reusing a stem
    // cannot silently change the meaning of an existing cursor.
    fn cursor_id(&self) -> String {
        let id = format!(
            "{}:{}:{}:{}:{}:{}:{}",
            self.stem,
            self.documents,
            self.tokens,
            self.bytes,
            self.sha256_u16.len(),
            self.sha256_u16,
            self.sha256_u64
        );
        crate::kbin::sha256_hex(id.as_bytes())
    }
}

fn read_text(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn number<T: FromStr>(value: &Json, key: &str) -> Result<T, String> {
    let Json::Number(n) = value else {
        return Err(format!("expected numeric {key}"));
    };
    n.parse().map_err(|_| format!("invalid {key}: {n}"))
}

fn field<T: FromStr>(obj: &Json, key: &str) -> Result<T, String> {
    number(obj.field(key)?, key)
}

fn finite(obj: &Json, key: &str) -> Result<f64, String> {
    let n: f64 = field(obj, key)?;
    n.is_finite()
        .then_some(n)
        .ok_or_else(|| format!("non-finite {key}"))
}

fn string(obj: &Json, key: &str) -> Result<String, String> {
    Ok(obj.field(key)?.string()?.to_owned())
}

pub fn parse_corpus_v2_manifest(path: &Path) -> Result<CorpusV2Manifest, String> {
    parse_corpus_v2_manifest_str(&read_text(path)?)
}

pub fn parse_corpus_v2_manifest_str(json: &str) -> Result<CorpusV2Manifest, String> {
    let root = Json::parse(json)?;
    let schema = string(&root, "schema")?;
    if schema != "kora-corpus-v2" {
        return Err(format!("unsupported corpus schema: {schema}"));
    }
    let vocab_size = field(&root, "vocab_size")?;
    let bos_id: u16 = field(&root, "bos_id")?;
    let eos_id: Option<u16> = match root.get("eos_id") {
        None | Some(Json::Null) => None,
        Some(v) => Some(number(v, "eos_id")?),
    };
    if !(16..=65536).contains(&vocab_size)
        || usize::from(bos_id) >= vocab_size
        || eos_id.is_some_and(|e| usize::from(e) >= vocab_size || e == bos_id)
    {
        return Err("invalid vocab_size, bos_id or eos_id".into());
    }
    let decay_start_frac = finite(&root, "decay_start_frac")?;
    if decay_start_frac <= 0.0 || decay_start_frac > 1.0 {
        return Err("decay_start_frac must be in (0, 1]".into());
    }
    let entries = root.field("domains")?.array()?;
    if !(1..=MAX_DOMAINS).contains(&entries.len()) {
        return Err("expected 1 to 16 domains".into());
    }
    let mut names = HashSet::new();
    let mut stems = HashSet::new();
    let mut domains = Vec::new();
    let (mut base, mut anneal) = (0.0, 0.0);
    let (mut tokens, mut bytes) = (0u64, 0u64);
    for domain in entries {
        let name = string(domain, "name")?;
        if name.trim().is_empty() || !names.insert(name.clone()) {
            return Err(format!("empty or repeated domain name: {name:?}"));
        }
        let base_weight = finite(domain, "base_weight")?;
        let anneal_weight = finite(domain, "anneal_weight")?;
        if base_weight < 0.0 || anneal_weight < 0.0 {
            return Err(format!("{name}: negative weight"));
        }
        let mut shards = Vec::new();
        for entry in domain.field("shards")?.array()? {
            let stem = string(entry, "stem")?;
            if stem.trim().is_empty()
                || stem.contains(['/', '\\', ':', '\0'])
                || stem.contains("..")
                || Path::new(&stem).file_name() != Some(OsStr::new(&stem))
                || !stems.insert(stem.to_lowercase())
            {
                return Err(format!("{name}: unsafe or duplicate shard stem {stem:?}"));
            }
            let shard = ShardManifest {
                stem,
                documents: field(entry, "documents")?,
                tokens: field(entry, "tokens")?,
                bytes: field(entry, "bytes")?,
                sha256_u16: string(entry, "sha256_u16")?,
                sha256_u64: string(entry, "sha256_u64")?,
            };
            if shard.documents == 0
                || shard.documents as u64 > shard.tokens
                || shard.bytes == 0
                || shard.tokens > isize::MAX as u64 / 2
                || shard.documents >= isize::MAX as usize / 8
            {
                return Err(format!("{}: invalid shard size", shard.stem));
            }
            tokens = tokens
                .checked_add(shard.tokens)
                .ok_or("corpus token overflow")?;
            bytes = bytes
                .checked_add(shard.bytes)
                .ok_or("corpus byte overflow")?;
            shards.push(shard);
        }
        if shards.is_empty() {
            if base_weight == 0.0 && anneal_weight == 0.0 {
                continue;
            }
            return Err(format!("{name}: missing shards"));
        }
        base += base_weight;
        anneal += anneal_weight;
        domains.push(DomainManifest {
            name,
            base_weight,
            anneal_weight,
            shards,
        });
    }
    if [base, anneal]
        .iter()
        .any(|&v| !(0.999..=1.001).contains(&v))
    {
        return Err(format!(
            "weights must sum to one: base={base}, anneal={anneal}"
        ));
    }
    for domain in &mut domains {
        domain.base_weight /= base;
        domain.anneal_weight /= anneal;
    }
    Ok(CorpusV2Manifest {
        schema,
        profile: string(&root, "profile")?,
        vocab_size,
        bos_id,
        eos_id,
        tokenizer_sha256: match root.get("tokenizer_sha256") {
            None | Some(Json::Null) => String::new(),
            Some(value) => value.string()?.to_owned(),
        },
        decay_start_frac,
        domains,
    })
}

impl CorpusV2Manifest {
    pub fn wsd_domain_weights(&self, progress: f64) -> Vec<f64> {
        let p = progress.clamp(0.0, 1.0);
        let start = self.decay_start_frac;
        let s = if p > start && start < 1.0 {
            let u = (p - start) / (1.0 - start);
            (3.0 * u * u - 2.0 * u * u * u).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.domains
            .iter()
            .map(|d| (1.0 - s) * d.base_weight + s * d.anneal_weight)
            .collect()
    }
}

struct Shard {
    idx: usize,
    tokens: Vec<u16>,
    offsets: Vec<usize>,
}

impl Shard {
    fn load(
        dir: &Path,
        manifest: &CorpusV2Manifest,
        domain: usize,
        idx: usize,
    ) -> Result<Self, String> {
        let meta = &manifest.domains[domain].shards[idx];
        let stem = &meta.stem;
        let data = dir.join(format!("{stem}.u16"));
        let index = dir.join(format!("{stem}.u64"));
        let mut file = File::open(&data).map_err(|e| format!("{}: {e}", data.display()))?;
        if file.metadata().map_err(|e| e.to_string())?.len() != meta.tokens * 2
            || fs::metadata(&index)
                .map_err(|e| format!("{}: {e}", index.display()))?
                .len()
                != (meta.documents as u64 + 1) * 8
        {
            return Err(format!("{stem}: token or document count mismatch"));
        }
        let len = meta.tokens as usize;
        let offsets = read_offsets(&index, len)?;
        if offsets.len() != meta.documents + 1 {
            return Err(format!("{stem}: document count mismatch"));
        }
        // Decode in small blocks to avoid a second full-size raw byte buffer.
        let mut tokens = Vec::new();
        tokens
            .try_reserve_exact(len)
            .map_err(|e| format!("{stem}: {e}"))?;
        let mut buf = [0u8; 65536];
        while tokens.len() < len {
            let n = ((len - tokens.len()) * 2).min(buf.len());
            file.read_exact(&mut buf[..n])
                .map_err(|e| format!("{stem}: {e}"))?;
            for &word in buf[..n].as_chunks::<2>().0 {
                let id = u16::from_le_bytes(word);
                if usize::from(id) >= manifest.vocab_size
                    || id == manifest.bos_id
                    || Some(id) == manifest.eos_id
                {
                    return Err(format!(
                        "{stem}: invalid content ID {id} at token {}",
                        tokens.len()
                    ));
                }
                tokens.push(id);
            }
        }
        if file.read(&mut buf[..1]).map_err(|e| e.to_string())? != 0 {
            return Err(format!("{stem}: trailing data"));
        }
        Ok(Self {
            idx,
            tokens,
            offsets,
        })
    }
}

/// A nonzero offset identifies the only document allowed to continue.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DomainCursor {
    pub shard_idx: usize,
    pub doc_idx: usize,
    pub token_offset: usize,
    pub epochs: u64,
    /// Sum of actual epoch sizes at wrap time, before any subsequent appends.
    pub completed_epoch_bytes: u64,
    pub tokens_emitted: u64,
    pub bytes_emitted: f64,
    pub deficit: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CorpusV2Cursor {
    pub domains: Vec<DomainCursor>,
    pub total_tokens_emitted: u64,
    pub total_bytes_emitted: f64,
    pub tokenizer_sha256: Option<String>,
    pub domain_names: Vec<String>,
    pub shard_prefix_ids: Vec<Vec<String>>,
}

fn json_string(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\0'..='\x1f' => write!(out, "\\u{:04x}", ch as u32).unwrap(),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn json_strings(values: &[String]) -> String {
    let items = values.iter().map(|s| json_string(s)).collect::<Vec<_>>();
    format!("[{}]", items.join(","))
}

fn read_strings(value: &Json) -> Result<Vec<String>, String> {
    value
        .array()?
        .iter()
        .map(|v| v.string().map(str::to_owned))
        .collect()
}

impl CorpusV2Cursor {
    pub fn total_tokens_emitted(&self) -> u64 {
        self.total_tokens_emitted
    }

    /// Lossless JSON encoding preserving exact `u64` counters and IEEE-754 `f64` bit patterns.
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\n");
        if let Some(hash) = &self.tokenizer_sha256 {
            writeln!(out, "  \"tokenizer_sha256\": {},", json_string(hash)).unwrap();
        }
        if !self.domain_names.is_empty() {
            writeln!(
                out,
                "  \"domain_names\": {},",
                json_strings(&self.domain_names)
            )
            .unwrap();
        }
        if !self.shard_prefix_ids.is_empty() {
            let rows = self
                .shard_prefix_ids
                .iter()
                .map(|ids| json_strings(ids))
                .collect::<Vec<_>>();
            writeln!(out, "  \"shard_prefix_ids\": [{}],", rows.join(",")).unwrap();
        }
        out.push_str(&format!(
            "  \"total_tokens_emitted\": {},\n  \"total_bytes_bits\": {},\n  \"domains\": [\n",
            self.total_tokens_emitted,
            self.total_bytes_emitted.to_bits()
        ));
        for (i, d) in self.domains.iter().enumerate() {
            let comma = if i + 1 < self.domains.len() { "," } else { "" };
            // A legacy cursor may be reserialized before a manifest is available.
            out.push_str("    {");
            if d.epochs == 0 || d.completed_epoch_bytes != 0 {
                write!(
                    out,
                    "\"completed_epoch_bytes\": {}, ",
                    d.completed_epoch_bytes
                )
                .unwrap();
            }
            out.push_str(&format!(
                "\"shard_idx\": {}, \"doc_idx\": {}, \"token_offset\": {}, \"epochs\": {}, \"tokens_emitted\": {}, \"bytes_bits\": {}, \"deficit_bits\": {}}}{comma}\n",
                d.shard_idx,
                d.doc_idx,
                d.token_offset,
                d.epochs,
                d.tokens_emitted,
                d.bytes_emitted.to_bits(),
                d.deficit.to_bits()
            ));
        }
        out.push_str("  ]\n}");
        out
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let root = Json::parse(text)?;
        let total_tokens_emitted: u64 =
            number(root.field("total_tokens_emitted")?, "total_tokens_emitted")?;
        let total_bytes_bits: u64 = number(root.field("total_bytes_bits")?, "total_bytes_bits")?;
        let arr = root.field("domains")?.array()?;
        let tokenizer_sha256 = match root.get("tokenizer_sha256") {
            None | Some(Json::Null) => None,
            Some(v) => Some(v.string()?.to_owned()),
        };
        let domain_names = root.get("domain_names").map(read_strings).transpose()?;
        let shard_prefix_ids = root
            .get("shard_prefix_ids")
            .map(|v| {
                v.array()?
                    .iter()
                    .map(read_strings)
                    .collect::<Result<Vec<_>, String>>()
            })
            .transpose()?;
        if domain_names
            .as_ref()
            .is_some_and(|names| names.len() != arr.len())
            || shard_prefix_ids
                .as_ref()
                .is_some_and(|rows| rows.len() != arr.len() || rows.iter().any(Vec::is_empty))
        {
            return Err("invalid cursor domain metadata".into());
        }
        let mut domains = Vec::with_capacity(arr.len());
        for row in arr {
            let bytes_bits: u64 = number(row.field("bytes_bits")?, "bytes_bits")?;
            let deficit_bits: u64 = number(row.field("deficit_bits")?, "deficit_bits")?;
            let bytes_emitted = f64::from_bits(bytes_bits);
            let deficit = f64::from_bits(deficit_bits);
            if !bytes_emitted.is_finite() || !deficit.is_finite() {
                return Err("non-finite cursor float field".into());
            }
            let epochs = field(row, "epochs")?;
            // Every shard has positive bytes. Zero with nonzero epochs can
            // therefore mark an absent legacy counter until restore_cursor.
            let completed_epoch_bytes = match row.get("completed_epoch_bytes") {
                None => 0,
                Some(v) => {
                    let bytes = number(v, "completed_epoch_bytes")?;
                    if (epochs == 0) != (bytes == 0) {
                        return Err("inconsistent completed_epoch_bytes".into());
                    }
                    bytes
                }
            };
            domains.push(DomainCursor {
                shard_idx: number(row.field("shard_idx")?, "shard_idx")?,
                doc_idx: number(row.field("doc_idx")?, "doc_idx")?,
                token_offset: number(row.field("token_offset")?, "token_offset")?,
                epochs,
                completed_epoch_bytes,
                tokens_emitted: number(row.field("tokens_emitted")?, "tokens_emitted")?,
                bytes_emitted,
                deficit,
            });
        }
        let total_bytes_emitted = f64::from_bits(total_bytes_bits);
        if !total_bytes_emitted.is_finite() {
            return Err("non-finite total_bytes_emitted".into());
        }
        Ok(Self {
            domains,
            total_tokens_emitted,
            total_bytes_emitted,
            tokenizer_sha256,
            domain_names: domain_names.unwrap_or_default(),
            shard_prefix_ids: shard_prefix_ids.unwrap_or_default(),
        })
    }
}
/// Prefix totals let us reconstruct counts without revisiting earlier files.
/// Recompute fractional bytes from the absolute position to avoid rounding
/// drift at document, window and checkpoint boundaries.
struct DomainStorage {
    prefix: Vec<(u64, u64)>,
    loaded: Option<Shard>,
}

impl DomainStorage {
    fn new(domain: &DomainManifest) -> Self {
        let mut prefix = vec![(0, 0)];
        for shard in &domain.shards {
            let &(tokens, bytes) = prefix.last().unwrap();
            prefix.push((tokens + shard.tokens, bytes + shard.bytes));
        }
        Self {
            prefix,
            loaded: None,
        }
    }

    fn bytes_emitted(&self, d: &DomainCursor, pos: usize) -> f64 {
        let (tokens, bytes) = self.prefix[d.shard_idx];
        let (next_tokens, next_bytes) = self.prefix[d.shard_idx + 1];
        let full = u128::from(d.completed_epoch_bytes) + u128::from(bytes);
        full as f64 + pos as f64 * (next_bytes - bytes) as f64 / (next_tokens - tokens) as f64
    }
}

pub struct ShardedCorpusV2 {
    dir: PathBuf,
    manifest: CorpusV2Manifest,
    storage: Vec<DomainStorage>,
    tie_order: Vec<usize>,
    state: CorpusV2Cursor,
    corpus_tokens: u64,
    corpus_bytes: u64,
}

impl ShardedCorpusV2 {
    pub fn open(
        manifest_path: &Path,
        expected_vocab: usize,
        expected_bos: impl TryInto<u16>,
    ) -> Result<Self, String> {
        let expected_bos = expected_bos
            .try_into()
            .map_err(|_| "BOS does not fit u16")?;
        let text = read_text(manifest_path)?;
        let manifest = parse_corpus_v2_manifest_str(&text)?;
        if manifest.vocab_size != expected_vocab || manifest.bos_id != expected_bos {
            return Err(format!(
                "corpus vocab/BOS {}/{} does not match model {expected_vocab}/{expected_bos}",
                manifest.vocab_size, manifest.bos_id
            ));
        }
        let storage: Vec<_> = manifest.domains.iter().map(DomainStorage::new).collect();
        let mut corpus = Self {
            dir: manifest_path
                .parent()
                .ok_or("missing manifest directory")?
                .to_owned(),
            state: CorpusV2Cursor {
                domains: vec![DomainCursor::default(); storage.len()],
                total_tokens_emitted: 0,
                total_bytes_emitted: 0.0,
                tokenizer_sha256: (!manifest.tokenizer_sha256.is_empty())
                    .then(|| manifest.tokenizer_sha256.clone()),
                domain_names: manifest.domains.iter().map(|d| d.name.clone()).collect(),
                shard_prefix_ids: manifest
                    .domains
                    .iter()
                    .map(|d| d.shards.iter().map(ShardManifest::cursor_id).collect())
                    .collect(),
            },
            manifest,
            corpus_tokens: storage.iter().map(|d| d.prefix.last().unwrap().0).sum(),
            corpus_bytes: storage.iter().map(|d| d.prefix.last().unwrap().1).sum(),
            tie_order: (0..storage.len()).collect(),
            storage,
        };
        for i in 0..corpus.storage.len() {
            corpus.ensure_shard(i, 0)?;
        }
        Ok(corpus)
    }

    /// Optional seeded tie-breaking. Plain open preserves Burn's manifest order.
    /// Only equally owed domains can change places. Documents stay sequential.
    pub fn with_seed(mut self, mut seed: u64) -> Self {
        self.tie_order = (0..self.storage.len()).collect();
        for i in (1..self.tie_order.len()).rev() {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.tie_order.swap(i, (seed >> 32) as usize % (i + 1));
        }
        self
    }

    fn ensure_shard(&mut self, i: usize, idx: usize) -> Result<&Shard, String> {
        let slot = &mut self.storage[i].loaded;
        if slot.as_ref().is_none_or(|s| s.idx != idx) {
            *slot = None;
            *slot = Some(Shard::load(&self.dir, &self.manifest, i, idx)?);
        }
        Ok(slot.as_ref().unwrap())
    }

    pub fn manifest(&self) -> &CorpusV2Manifest {
        &self.manifest
    }
    pub fn name(&self) -> &str {
        &self.manifest.profile
    }
    pub fn total_corpus_tokens(&self) -> u64 {
        self.corpus_tokens
    }

    pub fn total_tokens_emitted(&self) -> u64 {
        self.state.total_tokens_emitted()
    }

    /// Opt in to a full disk scan, including shards outside the active cache.
    pub fn verify_shards_sha256(&self) -> Result<(), String> {
        for shard in self.manifest.domains.iter().flat_map(|d| &d.shards) {
            for (ext, expected) in [("u16", &shard.sha256_u16), ("u64", &shard.sha256_u64)] {
                let path = self.dir.join(format!("{}.{ext}", shard.stem));
                let actual = crate::kbin::sha256_file(&path)?;
                if !actual.eq_ignore_ascii_case(expected) {
                    return Err(format!(
                        "{}: SHA-256 mismatch (expected {expected}, got {actual})",
                        path.display()
                    ));
                }
            }
        }
        Ok(())
    }
    pub fn loaded_shards_count(&self) -> usize {
        self.storage.iter().filter(|s| s.loaded.is_some()).count()
    }
    pub fn bytes_per_token(&self) -> f64 {
        if self.state.total_tokens_emitted == 0 {
            self.corpus_bytes as f64 / self.corpus_tokens as f64
        } else {
            self.state.total_bytes_emitted / self.state.total_tokens_emitted as f64
        }
    }

    pub fn wsd_weights(&self, progress: f64) -> Vec<f64> {
        self.manifest.wsd_domain_weights(progress)
    }

    pub fn cursor(&self) -> CorpusV2Cursor {
        self.state.clone()
    }

    /// Validate and restore a saved cursor, loading each domain's active shard.
    /// Safely supports manifests that have grown by appending new shards.
    pub fn restore_cursor(&mut self, mut cursor: CorpusV2Cursor) -> Result<(), String> {
        if cursor.domains.len() != self.storage.len() {
            return Err(format!(
                "cursor domain count {} does not match manifest {}",
                cursor.domains.len(),
                self.storage.len()
            ));
        }
        if let (Some(saved), Some(current)) =
            (&cursor.tokenizer_sha256, &self.state.tokenizer_sha256)
            && !saved.eq_ignore_ascii_case(current)
        {
            return Err("cursor tokenizer_sha256 mismatch".into());
        }
        if !cursor.domain_names.is_empty() && cursor.domain_names != self.state.domain_names {
            return Err("cursor domain names or order changed".into());
        }
        if !cursor.shard_prefix_ids.is_empty() {
            if cursor.shard_prefix_ids.len() != cursor.domains.len() {
                return Err("cursor shard prefix domain count mismatch".into());
            }
            for (i, saved) in cursor.shard_prefix_ids.iter().enumerate() {
                if cursor.domains[i].shard_idx >= saved.len()
                    || !self.state.shard_prefix_ids[i].starts_with(saved)
                {
                    return Err(format!(
                        "{}: cursor shard prefix changed",
                        self.state.domain_names[i]
                    ));
                }
            }
        }
        let total_tokens = cursor
            .domains
            .iter()
            .try_fold(0u64, |sum, d| sum.checked_add(d.tokens_emitted));
        if total_tokens != Some(cursor.total_tokens_emitted) {
            return Err("cursor token total mismatch".into());
        }
        if cursor.domains.iter().map(|d| d.bytes_emitted).sum::<f64>() != cursor.total_bytes_emitted
        {
            return Err("cursor byte total mismatch".into());
        }
        let active_count = cursor
            .domains
            .iter()
            .filter(|d| d.token_offset != 0)
            .count();
        if active_count > 1 {
            return Err(format!(
                "invalid cursor: {active_count} domains have non-zero token_offset"
            ));
        }
        for (i, d) in cursor.domains.iter_mut().enumerate() {
            let n_shards = self.manifest.domains[i].shards.len();
            if d.shard_idx >= n_shards {
                return Err(format!(
                    "domain {} shard_idx {} out of bounds (shards={n_shards})",
                    self.manifest.domains[i].name, d.shard_idx
                ));
            }
            let shard = self.ensure_shard(i, d.shard_idx)?;
            let n_docs = shard.offsets.len().saturating_sub(1);
            if d.doc_idx >= n_docs {
                return Err(format!(
                    "domain {} doc_idx {} out of bounds (docs={n_docs})",
                    self.manifest.domains[i].name, d.doc_idx
                ));
            }
            let doc_len = shard.offsets[d.doc_idx + 1] - shard.offsets[d.doc_idx];
            if d.token_offset >= doc_len {
                return Err(format!(
                    "domain {} token_offset {} out of bounds (doc_len={doc_len})",
                    self.manifest.domains[i].name, d.token_offset
                ));
            }
            let pos = shard.offsets[d.doc_idx] + d.token_offset;
            let storage = &self.storage[i];
            if d.epochs != 0 && d.completed_epoch_bytes == 0 {
                // Legacy files did not record historical epoch sizes.
                d.completed_epoch_bytes = d
                    .epochs
                    .checked_mul(storage.prefix.last().unwrap().1)
                    .ok_or("legacy epoch byte counter overflow")?;
                d.bytes_emitted = storage.bytes_emitted(d, pos);
            } else if d.bytes_emitted != storage.bytes_emitted(d, pos) {
                return Err(format!(
                    "{}: cursor byte count mismatch",
                    self.state.domain_names[i]
                ));
            }
        }
        // Keep this manifest's complete identity, including newly appended shards.
        self.state.domains = cursor.domains;
        self.state.total_tokens_emitted = cursor.total_tokens_emitted;
        self.state.total_bytes_emitted = self.state.domains.iter().map(|d| d.bytes_emitted).sum();
        Ok(())
    }

    pub fn next_batch(
        &mut self,
        batch: usize,
        seq_len: usize,
        progress: f64,
    ) -> Result<BatchData, String> {
        let size = batch
            .checked_mul(seq_len)
            .filter(|&n| n > 0 && seq_len <= i32::MAX as usize)
            .ok_or("invalid batch shape")?;
        if progress.is_nan() {
            return Err("NaN training progress".into());
        }
        // Commit only after every read succeeds. A failed transition may
        // evict a cached file but cannot silently skip targets on retry.
        // Only copy mutable positions, never the full shard identity lists.
        let mut domains = self.state.domains.clone();
        let total_tokens_emitted = self
            .state
            .total_tokens_emitted
            .checked_add(size as u64)
            .ok_or("token counter overflow")?;
        let mut x = Vec::new();
        let mut y = Vec::new();
        x.try_reserve_exact(size).map_err(|e| e.to_string())?;
        y.try_reserve_exact(size).map_err(|e| e.to_string())?;
        let bos = u32::from(self.manifest.bos_id);
        let weights = self.wsd_weights(progress);
        let mut active = domains.iter().position(|d| d.token_offset != 0);
        for lane in 1..=batch {
            let end = lane * seq_len;
            while y.len() < end {
                let i = active.unwrap_or_else(|| {
                    // Strict comparison preserves priority on ties.
                    let mut best = f64::NEG_INFINITY;
                    let mut chosen = 0;
                    for &j in &self.tie_order {
                        let d = &domains[j];
                        if weights[j] > 0.0 && d.deficit > best {
                            best = d.deficit;
                            chosen = j;
                        }
                    }
                    chosen
                });
                let d = &mut domains[i];
                let shard = self.ensure_shard(i, d.shard_idx)?;
                let start = shard.offsets[d.doc_idx];
                let doc = &shard.tokens[start..shard.offsets[d.doc_idx + 1]];
                let n = (end - y.len()).min(doc.len() - d.token_offset);
                append_document(doc, d.token_offset, n, bos, &mut x, &mut y);
                d.tokens_emitted += n as u64;
                d.token_offset += n;
                let mut pos = start + d.token_offset;
                if d.token_offset == doc.len() {
                    active = None;
                    d.token_offset = 0;
                    d.doc_idx += 1;
                    if d.doc_idx == shard.offsets.len() - 1 {
                        pos = 0;
                        d.doc_idx = 0;
                        d.shard_idx += 1;
                        if d.shard_idx == self.manifest.domains[i].shards.len() {
                            d.shard_idx = 0;
                            d.epochs = d.epochs.checked_add(1).ok_or("epoch counter overflow")?;
                            d.completed_epoch_bytes = d
                                .completed_epoch_bytes
                                .checked_add(self.storage[i].prefix.last().unwrap().1)
                                .ok_or("epoch byte counter overflow")?;
                        }
                        self.ensure_shard(i, d.shard_idx)?;
                    }
                } else {
                    active = Some(i);
                }
                d.bytes_emitted = self.storage[i].bytes_emitted(d, pos);
                // Integrate over emitted tokens, even when progress changes
                // mid-document. Never switch domains until that doc ends.
                for (other, &w) in domains.iter_mut().zip(&weights) {
                    other.deficit += w * n as f64;
                }
                domains[i].deficit -= n as f64;
            }
        }
        self.state.total_bytes_emitted = domains.iter().map(|d| d.bytes_emitted).sum();
        self.state.total_tokens_emitted = total_tokens_emitted;
        self.state.domains = domains;
        Ok(BatchData::from_cpu(
            x,
            y,
            batch,
            seq_len,
            self.manifest.vocab_size,
            bos,
        ))
    }
}

pub const HELDOUT_DOMAINS: [&str; 4] = ["en", "cosmo", "code", "wiki"];
pub const MIX_WEIGHTS: [f64; 3] = [0.45, 0.30, 0.25];
const DEFAULT_WINDOWS: usize = 8;

/// Content IDs without outer framing. With only a domain-level byte report,
/// multiple documents may share one entry, separated by unscored BOS markers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Val510mDoc {
    pub domain: String,
    pub tokens: Vec<u32>,
    pub byte_len: u64,
}

struct HeldoutDomain {
    name: String,
    tokens: Vec<u16>,
    offsets: Vec<usize>,
}

/// Strip framing before packing. Neither BOS nor EOS is a scored content
/// token. The production tokenizer reserves all eight low IDs for controls.
fn read_framed(dir: &Path, name: &str, bos: u32) -> Result<HeldoutDomain, String> {
    let mut tokens = read_u16_file(&dir.join(format!("{name}.bin")))?;
    let mut offsets = vec![0];
    let (mut read, mut write) = (0, 0);
    while read < tokens.len() {
        if u32::from(tokens[read]) != bos {
            return Err(format!("{name}: expected BOS at {read}"));
        }
        read += 1;
        let start = read;
        while read < tokens.len() && tokens[read] != 1 {
            if !(8..32768).contains(&tokens[read]) {
                return Err(format!("{name}: invalid content ID at {read}"));
            }
            tokens[write] = tokens[read];
            read += 1;
            write += 1;
        }
        if read == tokens.len() || start == read {
            return Err(format!("{name}: empty or unterminated frame at {start}"));
        }
        offsets.push(write);
        read += 1;
    }
    tokens.truncate(write);
    if tokens.is_empty() {
        return Err(format!("{name}: no documents"));
    }
    Ok(HeldoutDomain {
        name: name.into(),
        tokens,
        offsets,
    })
}

fn report_bytes(meta: &Json, dom: &HeldoutDomain) -> Result<u64, String> {
    let row = meta.get("validation").unwrap_or(meta).field(&dom.name)?;
    for (key, actual) in [
        ("documents", dom.offsets.len() - 1),
        ("content_tokens", dom.tokens.len()),
    ] {
        if let Some(value) = row.get(key)
            && number::<usize>(value, key)? != actual
        {
            return Err(format!("{}: {key} mismatch", dom.name));
        }
    }
    let bytes = number::<u64>(row.get("bytes").unwrap_or(row), "bytes")?;
    if bytes < dom.tokens.len() as u64 {
        return Err(format!("{}: invalid UTF-8 byte count", dom.name));
    }
    Ok(bytes)
}

// ByteLevel BPE encodes each original byte as one Unicode scalar in the vocabulary.
fn byte_lengths(path: &Path) -> Result<Vec<u64>, String> {
    let tokenizer = Json::parse(&read_text(path)?)?;
    let model = tokenizer.field("model")?;
    if model.field("type")?.string()? != "BPE"
        || tokenizer.field("decoder")?.field("type")?.string()? != "ByteLevel"
    {
        return Err("expected a ByteLevel BPE tokenizer".into());
    }
    let Json::Object(vocab) = model.field("vocab")? else {
        return Err("invalid model.vocab".into());
    };
    if vocab.len() != 32768 {
        return Err("expected 32768 vocabulary entries".into());
    }
    let mut table = vec![None; 32768];
    for (symbol, id) in vocab {
        let id: usize = number(id, "token ID")?;
        if id >= table.len() || table[id].is_some() || (id >= 8 && symbol.is_empty()) {
            return Err(format!("invalid or duplicate symbol for ID {id}"));
        }
        table[id] = Some(if id < 8 {
            0
        } else {
            symbol.chars().count() as u64
        });
    }
    Ok(table.into_iter().map(Option::unwrap).collect())
}

/// Select up to eight contiguous windows per domain, as in HeldoutEval32K.
/// A partial final document is scored only for the selected content bytes.
pub fn load_val_510m(dir: &Path, bos: u32, max_seq: usize) -> Result<Vec<Val510mDoc>, String> {
    if bos >= 8 || bos == 1 {
        return Err("expected a reserved BOS distinct from EOS".into());
    }
    let limit = max_seq
        .checked_mul(DEFAULT_WINDOWS)
        .filter(|&n| n > 0)
        .ok_or("invalid held-out window size")?;
    let meta = [
        dir.join("val_meta.json"),
        dir.join("../tokenizer_510m_report.json"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .map(|p| Json::parse(&read_text(&p)?))
    .transpose()?;
    let lengths = [
        dir.join("tokenizer_510m.json"),
        dir.join("../tokenizer_510m.json"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .map(|p| byte_lengths(&p))
    .transpose()?;
    let mut result = Vec::new();
    for name in HELDOUT_DOMAINS {
        let dom = read_framed(dir, name, bos)?;
        let count = dom.tokens.len().min(limit);
        let declared = meta.as_ref().map(|m| report_bytes(m, &dom)).transpose()?;
        let bytes = |tokens: &[u16]| -> u64 {
            match &lengths {
                Some(table) => tokens.iter().map(|&id| table[id as usize]).sum(),
                None => tokens.len() as u64,
            }
        };
        if lengths.is_some() {
            if declared.is_some_and(|n| n != bytes(&dom.tokens)) {
                return Err(format!("{name}: tokenizer/report byte mismatch"));
            }
        } else {
            let total = declared.ok_or("missing validation metadata or tokenizer")?;
            if total != dom.tokens.len() as u64 {
                if count < dom.tokens.len() {
                    return Err(format!(
                        "{name}: partial evaluation needs tokenizer_510m.json"
                    ));
                }
                // Only the entire domain has a known byte count. Preserve all boundaries.
                let mut tokens = Vec::new();
                for pair in dom.offsets.windows(2) {
                    if !tokens.is_empty() {
                        tokens.push(bos);
                    }
                    tokens.extend(dom.tokens[pair[0]..pair[1]].iter().copied().map(u32::from));
                }
                result.push(Val510mDoc {
                    domain: name.into(),
                    tokens,
                    byte_len: total,
                });
                continue;
            }
        }
        for pair in dom.offsets.windows(2).take_while(|p| p[0] < count) {
            let slice = &dom.tokens[pair[0]..pair[1].min(count)];
            result.push(Val510mDoc {
                domain: name.into(),
                tokens: slice.iter().copied().map(u32::from).collect(),
                byte_len: bytes(slice),
            });
        }
    }
    Ok(result)
}

#[derive(Clone, Debug)]
pub struct Val510mReport {
    /// Domain order is en, cosmo, code, wiki.
    pub total_bytes: [u64; 4],
    pub total_nll: [f64; 4],
    pub bpb: [f64; 4],
    pub mix_bpb: f64,
    pub production_byte_weighted_bpb: f64,
    pub ood_wiki_bpb: f64,
}

/// Pack one domain's equal-length single-row windows in order. The first
/// input of a domain is its BOS. Only extra rows in the last batch are masked.
///
/// # Panics
/// Requires a positive batch size and well-formed windows of the same shape.
pub fn pack_domain_windows(windows: &[BatchData], batch: usize) -> Vec<BatchData> {
    let Some(first) = windows.first() else {
        return Vec::new();
    };
    let seq = first.seq;
    let bos = first.x[0];
    let size = batch.checked_mul(seq).expect("validation batch overflow");
    windows
        .chunks(batch)
        .map(|rows| {
            let mut packed = BatchData {
                x: Vec::with_capacity(size),
                y: Vec::with_capacity(size),
                doc_id: Vec::with_capacity(size),
                rel_pos: Vec::with_capacity(size),
                valid: Vec::with_capacity(size),
                batch,
                seq,
            };
            for row in rows {
                assert_eq!((row.batch, row.seq), (1, seq));
                packed.x.extend_from_slice(&row.x);
                packed.y.extend_from_slice(&row.y);
                packed.doc_id.extend_from_slice(&row.doc_id);
                packed.rel_pos.extend_from_slice(&row.rel_pos);
                packed.valid.extend_from_slice(&row.valid);
            }
            packed.x.resize(size, bos);
            packed.y.resize(size, bos);
            packed.doc_id.resize(size, 0);
            packed.rel_pos.resize(size, 0);
            packed.valid.resize(size, 0.0);
            packed
        })
        .collect()
}

/// The callback returns the sum of natural-log losses over valid targets in one window.
pub fn evaluate_val_510m(
    docs: &[Val510mDoc],
    bos: u32,
    seq: usize,
    nll: impl FnMut(&BatchData) -> Result<f64, String>,
) -> Result<Val510mReport, String> {
    evaluate_val_510m_packed(docs, bos, seq, 1, nll)
}

/// The callback sums losses over all valid targets in a runtime-sized batch.
pub fn evaluate_val_510m_packed(
    docs: &[Val510mDoc],
    bos: u32,
    seq: usize,
    batch: usize,
    mut nll: impl FnMut(&BatchData) -> Result<f64, String>,
) -> Result<Val510mReport, String> {
    if seq == 0
        || seq > i32::MAX as usize
        || batch == 0
        || batch
            .checked_mul(seq)
            .is_none_or(|n| n > isize::MAX as usize / 4)
        || bos >= 8
        || bos == 1
    {
        return Err("invalid evaluation layout".into());
    }
    let mut total_bytes = [0u64; 4];
    let mut total_nll = [0.0; 4];
    let mut bpb = [0.0; 4];
    for (i, name) in HELDOUT_DOMAINS.iter().enumerate() {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for doc in docs.iter().filter(|d| d.domain == *name) {
            total_bytes[i] = total_bytes[i]
                .checked_add(doc.byte_len)
                .ok_or("byte count overflow")?;
            for content in doc.tokens.split(|&token| token == bos) {
                if content.is_empty() || content.iter().any(|id| !(8..32768).contains(id)) {
                    return Err(format!("{name}: invalid validation content"));
                }
                x.push(bos);
                x.extend_from_slice(&content[..content.len() - 1]);
                y.extend_from_slice(content);
            }
        }
        if total_bytes[i] == 0 {
            return Err(format!("{name}: no valid bytes"));
        }
        // Build directly from contiguous content. from_cpu restarts the
        // document layout on each row, including a leading continuation.
        let size = batch * seq;
        for (inputs, targets) in x.chunks(size).zip(y.chunks(size)) {
            let mut batch_x = Vec::with_capacity(size);
            let mut batch_y = Vec::with_capacity(size);
            batch_x.extend_from_slice(inputs);
            batch_y.extend_from_slice(targets);
            batch_x.resize(size, bos);
            batch_y.resize(size, bos);
            let mut packed = BatchData::from_cpu(batch_x, batch_y, batch, seq, 32768, bos);
            let rows_end = inputs.len().next_multiple_of(seq);
            packed.doc_id[rows_end..].fill(0);
            total_nll[i] += nll(&packed)?;
        }
        if !total_nll[i].is_finite() {
            return Err(format!("{name}: non-finite loss"));
        }
        bpb[i] = total_nll[i] / (std::f64::consts::LN_2 * total_bytes[i] as f64);
    }
    let mix_bpb = MIX_WEIGHTS.iter().zip(bpb).map(|(w, b)| w * b).sum();
    let production_byte_weighted_bpb = total_nll[..3].iter().sum::<f64>()
        / (std::f64::consts::LN_2 * total_bytes[..3].iter().map(|&n| n as f64).sum::<f64>());
    Ok(Val510mReport {
        total_bytes,
        total_nll,
        bpb,
        mix_bpb,
        production_byte_weighted_bpb,
        ood_wiki_bpb: bpb[3],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    const VOCAB_SIZE: usize = 16385;
    const BOS_ID: u16 = 16384;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "kora-hip-v2-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }

        fn write_ids(&self, file: &str, ids: &[u16]) {
            fs::write(
                self.0.join(file),
                ids.iter()
                    .flat_map(|id| id.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        }

        fn write_offsets(&self, stem: &str, offsets: &[u64]) {
            fs::write(
                self.0.join(format!("{stem}.u64")),
                offsets
                    .iter()
                    .flat_map(|id| id.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        }

        fn manifest(&self, arena: bool) -> PathBuf {
            let path = self.0.join("corpus_v2_manifest.json");
            for (i, stem) in ["a0", "a1", "b0", "b1"].iter().enumerate() {
                let base = 10 + 10 * i as u16;
                self.write_ids(
                    &format!("{stem}.u16"),
                    &[base, base + 1, base + 2, base + 3, base + 4],
                );
                self.write_offsets(stem, &[0, if i % 2 == 0 { 2 } else { 1 }, 5]);
            }
            fs::write(&path, fixture(arena)).unwrap();
            path
        }

        fn frames(&self) {
            for name in HELDOUT_DOMAINS {
                self.write_ids(
                    &format!("{name}.bin"),
                    &[0, 8, 9, 10, 1, 0, 11, 12, 13, 14, 1],
                );
            }
            fs::write(
                self.0.join("val_meta.json"),
                r#"{"en":17,"cosmo":{"bytes":18},"code":19,"wiki":20}"#,
            )
            .unwrap();
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    fn fixture(arena: bool) -> String {
        let (vocab, bos, eos, profile) = if arena {
            (VOCAB_SIZE, BOS_ID, "null", "arena16k")
        } else {
            (32768, 0, "1", "corpus32k")
        };
        let shard = |stem: &str, bytes: u64| {
            format!(
                r#"{{"stem":"{stem}","documents":2,"tokens":5,"bytes":{bytes},"sha256_u16":"u","sha256_u64":"v"}}"#
            )
        };
        format!(
            r#"{{
            "schema":"kora-corpus-v2","profile":"{profile}","vocab_size":{vocab},"bos_id":{bos},"eos_id":{eos},
            "tokenizer_sha256":"abc","decay_start_frac":0.85,"domains":[
            {{"name":"web","base_weight":0.75,"anneal_weight":0.1,"shards":[{},{}]}},
            {{"name":"math","base_weight":0.25,"anneal_weight":0.9,"shards":[{},{}]}}
            ]}}"#,
            shard("a0", 11),
            shard("a1", 14),
            shard("b0", 21),
            shard("b1", 24)
        )
    }

    #[test]
    fn manifest_contract() {
        let raw = fixture(false);
        let parse = parse_corpus_v2_manifest_str;
        assert_eq!(parse(&raw).unwrap().eos_id, Some(1));
        assert_eq!(parse(&fixture(true)).unwrap().eos_id, None);
        assert_eq!(
            parse(&fixture(true).replace(r#""eos_id":null,"#, ""))
                .unwrap()
                .bos_id,
            BOS_ID
        );
        for (old, new) in [
            ("kora-corpus-v2", "wrong"),
            ("32768", "65537"),
            ("32768", "15"),
            (r#""bos_id":0"#, r#""bos_id":32768"#),
            (r#""eos_id":1"#, r#""eos_id":0"#),
            (r#""eos_id":1"#, r#""eos_id":32768"#),
            ("0.85", "0"),
            ("0.85", "1.1"),
            ("0.75", "0.1"),
            ("0.9", "-0.1"),
            ("0.25", "1e999"),
            ("web", "math"),
            ("web", " "),
            ("a0", "../evil"),
            ("a0", r#"a\\b"#),
            ("a0", "a/b"),
            ("a0", ".."),
            ("a0", "b1"),
            (r#""documents":2"#, r#""documents":0"#),
            (r#""tokens":5"#, r#""tokens":0"#),
            (r#""bytes":11"#, r#""bytes":0"#),
        ] {
            assert!(parse(&raw.replace(old, new)).is_err(), "{old} -> {new}");
        }
        let empty = raw.replacen(r#""shards":["#, r#""shards":[],"old":["#, 1);
        assert!(parse(&empty).is_err());
        let near = parse(&raw.replace("0.75", "0.7505")).unwrap();
        assert!((near.domains.iter().map(|d| d.base_weight).sum::<f64>() - 1.0).abs() < 1e-14);
    }

    #[test]
    fn malformed_shards_and_retry() {
        let tmp = Scratch::new();
        let path = tmp.manifest(false);
        let open = || ShardedCorpusV2::open(&path, 32768, 0);
        assert!(ShardedCorpusV2::open(&path, VOCAB_SIZE, BOS_ID).is_err());
        for offsets in [&[0, 0, 5][..], &[0, 5, 4], &[1, 2, 5], &[0, 5], &[0, 2, 4]] {
            tmp.write_offsets("a0", offsets);
            assert!(open().is_err());
        }
        tmp.write_offsets("a0", &[0, 2, 5]);
        for id in [0, 1, 32768] {
            tmp.write_ids("a0.u16", &[8, 9, id, 10, 11]);
            assert!(open().is_err());
        }
        tmp.write_ids("a0.u16", &[8, 9]);
        assert!(open().is_err());
        tmp.manifest(false);
        tmp.write_ids("a1.u16", &[0, 9, 10, 11, 12]);
        let mut corpus = open().unwrap();
        let initial = corpus.cursor();
        assert!(corpus.next_batch(1, 10, 0.0).is_err());
        assert_eq!(corpus.cursor(), initial);
        tmp.write_ids("a1.u16", &[20, 21, 22, 23, 24]);
        let b = corpus.next_batch(1, 10, 0.0).unwrap();
        assert_eq!(&b.y[..7], &[10, 11, 30, 31, 12, 13, 14]);
    }

    #[test]
    fn bounded_streaming_both_layouts() {
        let tmp = Scratch::new();
        for (arena, vocab, bos) in [(true, VOCAB_SIZE, BOS_ID), (false, 32768, 0)] {
            let mut ds = ShardedCorpusV2::open(&tmp.manifest(arena), vocab, bos).unwrap();
            assert_eq!(ds.total_corpus_tokens(), 20);
            assert_eq!(ds.bytes_per_token(), 3.5);
            let mut prev = None;
            let mut bytes = 0.0;
            for step in 1..=16 {
                let b = ds.next_batch(3, 5, 0.2).unwrap();
                for (&x, &y) in b.x.iter().zip(&b.y) {
                    let is_start = matches!(y, 10 | 12 | 20 | 21 | 30 | 32 | 40 | 41);
                    assert_eq!(
                        x,
                        if is_start {
                            u32::from(bos)
                        } else {
                            prev.unwrap()
                        }
                    );
                    bytes += [11., 14., 21., 24.][y as usize / 10 - 1] / 5.;
                    prev = Some(y);
                }
                let state = ds.cursor();
                assert_eq!(state.total_tokens_emitted, step * 15);
                assert!((state.total_bytes_emitted - bytes).abs() < 1e-8);
                assert!(ds.loaded_shards_count() <= ds.manifest().domains.len());
                for d in state.domains {
                    assert_eq!(d.epochs, d.tokens_emitted / 10);
                    assert_eq!(d.shard_idx, (d.tokens_emitted as usize / 5) % 2);
                }
            }
            assert!(ds.cursor().domains.iter().all(|d| d.epochs > 1));
        }
    }

    #[test]
    fn wsd_tracks_integrated_token_shares() {
        let tmp = Scratch::new();
        let path = tmp.manifest(false);
        let mut ds = ShardedCorpusV2::open(&path, 32768, 0).unwrap();
        for (p, math) in [
            (-0.2, 0.25),
            (0.85, 0.25),
            (0.8875, 0.3515625),
            (0.925, 0.575),
            (1.2, 0.9),
        ] {
            let w = ds.wsd_weights(p);
            assert!((w[1] - math).abs() < 1e-14);
            let before = ds.cursor().domains[1].tokens_emitted;
            ds.next_batch(10, 100, p).unwrap();
            let delta = ds.cursor().domains[1].tokens_emitted - before;
            assert!((delta as f64 - math * 1000.0).abs() <= 6.0);
        }
        let steady = parse_corpus_v2_manifest_str(&fixture(false).replace("0.85", "1.0")).unwrap();
        assert_eq!(steady.wsd_domain_weights(1.0), vec![0.75, 0.25]);
    }

    #[test]
    fn json_primitives_and_errors() {
        let j = Json::parse(
            r#"{"x":[null,true,false,-1.25e+3,"\uD83D\uDE80\n\\\""],"id":18446744073709551615}"#,
        )
        .unwrap();
        let a = j.field("x").unwrap().array().unwrap();
        assert_eq!(
            a,
            [
                Json::Null,
                Json::Bool(true),
                Json::Bool(false),
                Json::Number("-1.25e+3".into()),
                Json::Str("\u{1f680}\n\\\"".into())
            ]
        );
        assert_eq!(field::<u64>(&j, "id").unwrap(), u64::MAX);
        for bad in [
            r#"{"a":1,"a":2}"#,
            "[1,]",
            "01",
            "1e+",
            "true false",
            r#""\uD800""#,
            r#""\uDC00""#,
            r#""\x""#,
        ] {
            assert!(Json::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn synthetic_layout_and_seed() {
        for (vocab, bos) in [(128, 0), (16385, 16384), (32768, 0)] {
            let b = synthetic_batch(3, 128, vocab, bos, 4829);
            assert_eq!(b, synthetic_batch(3, 128, vocab, bos, 4829));
            assert_ne!(b.y, synthetic_batch(3, 128, vocab, bos, 9059).y);
            for row in 0..b.batch {
                let mut id = 0;
                let mut start = 0;
                for t in 0..b.seq {
                    let i = row * b.seq + t;
                    if b.x[i] == bos {
                        id += 1;
                        start = t;
                    } else {
                        assert!(t > 0);
                        assert_eq!(b.x[i], b.y[i - 1]);
                    }
                    assert_eq!(b.doc_id[i], id);
                    assert_eq!(b.rel_pos[i], (t - start) as i32);
                    assert_eq!(b.valid[i], 1.0);
                    assert!(b.y[i] != bos && b.y[i] < vocab as u32);
                }
                assert!(id >= 2);
            }
        }
        let b = BatchData::from_cpu(vec![0, 12, 0, 9], vec![8, 0, 32, 31], 1, 4, 32, 0);
        assert_eq!(b.valid, [1., 0., 0., 1.]);
    }

    #[test]
    fn seeded_ties_are_reproducible() {
        let tmp = Scratch::new();
        let path = tmp.manifest(false);
        let sample = |seed| {
            ShardedCorpusV2::open(&path, 32768, 0)
                .unwrap()
                .with_seed(seed)
                .next_batch(2, 32, 0.1)
                .unwrap()
        };
        assert_eq!(sample(4829), sample(4829));
        // Two domains admit only two priority orders, so some seeds must collide.
        let first = sample(0);
        assert!((1..16).any(|seed| sample(seed).y != first.y));
    }

    #[test]
    fn shard_layout_and_continuation() {
        let tmp = Scratch::new();
        let mut corpus = ShardedCorpusV2::open(&tmp.manifest(false), 32768, 0).unwrap();
        let b = corpus.next_batch(2, 3, 0.0).unwrap();
        assert_eq!(b.x, [0, 10, 0, 30, 0, 12]);
        assert_eq!(b.y, [10, 11, 30, 31, 12, 13]);
        assert_eq!(b.doc_id, [1, 1, 2, 0, 1, 1]);
        assert_eq!(b.rel_pos, [0, 1, 0, 0, 0, 1]);
        assert_eq!(b.valid, [1.; 6]);
        let next = corpus.next_batch(1, 1, 1.0).unwrap();
        assert_eq!(next.x, [13]);
        assert_eq!(next.y, [14]);
        assert_eq!(next.doc_id, [0]);
    }

    #[test]
    fn cursor_json_roundtrip_resumes_bit_exact() {
        let tmp = Scratch::new();
        let manifest = tmp.manifest(false);
        let mut continuous = ShardedCorpusV2::open(&manifest, 32768, 0)
            .unwrap()
            .with_seed(4829);
        let _ = continuous.next_batch(2, 3, 0.25).unwrap();
        let saved = continuous.cursor();
        let json = saved.to_json();
        let parsed = CorpusV2Cursor::from_json(&json).unwrap();
        assert_eq!(parsed, saved);

        let mut resumed = ShardedCorpusV2::open(&manifest, 32768, 0)
            .unwrap()
            .with_seed(4829);
        resumed.restore_cursor(parsed).unwrap();
        for p in [0.4, 0.88, 0.96] {
            assert_eq!(
                continuous.next_batch(2, 3, p).unwrap(),
                resumed.next_batch(2, 3, p).unwrap()
            );
        }
    }

    #[test]
    fn append_shards_at_epochs_0_1_3_preserves_history() {
        let tmp = Scratch::new();
        let path = tmp.manifest(false);
        tmp.write_ids("a2.u16", &[50, 51, 52, 53, 54]);
        tmp.write_offsets("a2", &[0, 5]);
        // At progress zero all tokens come from web. Its size grows from 25 to 42 bytes.
        let original = fixture(false)
            .replace("0.75", "1.00")
            .replace("0.25", "0.00");
        let grown = original.replacen("]},",
            r#",{"stem":"a2","documents":1,"tokens":5,"bytes":17,"sha256_u16":"u","sha256_u64":"v"}]},"#, 1);
        let open = || ShardedCorpusV2::open(&path, 32768, 0).unwrap();
        for epochs in [0u64, 1, 3] {
            fs::write(&path, &original).unwrap();
            let mut initial = open();
            let tokens = epochs * 10 + 7;
            initial.next_batch(1, tokens as usize, 0.).unwrap();
            let saved = initial.cursor();
            assert_eq!(saved.domains[0].epochs, epochs);
            assert_eq!(saved.domains[0].completed_epoch_bytes, epochs * 25);
            assert_eq!(saved.total_tokens_emitted(), tokens);
            let json = saved.to_json();
            fs::write(&path, &grown).unwrap();
            let mut resumed = open();
            resumed
                .restore_cursor(CorpusV2Cursor::from_json(&json).unwrap())
                .unwrap();
            assert_eq!(resumed.cursor().domains, saved.domains);
            assert_eq!(resumed.cursor().shard_prefix_ids[0].len(), 3);
            assert_eq!(resumed.next_batch(1, 3, 0.).unwrap().y, [22, 23, 24]);
            assert_eq!(
                resumed.cursor().total_bytes_emitted,
                (epochs * 25 + 25) as f64
            );
            assert_eq!(
                resumed.next_batch(1, 5, 0.).unwrap().y,
                [50, 51, 52, 53, 54]
            );
            let wrapped = resumed.cursor();
            assert_eq!(wrapped.domains[0].epochs, epochs + 1);
            assert_eq!(wrapped.domains[0].completed_epoch_bytes, epochs * 25 + 42);
            assert_eq!(wrapped.total_bytes_emitted, (epochs * 25 + 42) as f64);
            assert_eq!(resumed.total_tokens_emitted(), tokens + 8);
            let mut again = open();
            again
                .restore_cursor(CorpusV2Cursor::from_json(&wrapped.to_json()).unwrap())
                .unwrap();
            assert_eq!(again.next_batch(1, 2, 0.).unwrap().y, [10, 11]);
            assert_eq!(
                again.cursor().total_bytes_emitted,
                (epochs * 25 + 42) as f64 + 4.4
            );
            fs::write(&path, &original).unwrap();
            assert!(open().restore_cursor(wrapped).is_err());
        }
    }

    #[test]
    fn legacy_cursor_and_manifest_identity() {
        let tmp = Scratch::new();
        let path = tmp.manifest(false);
        let mut corpus = ShardedCorpusV2::open(&path, 32768, 0).unwrap();
        corpus.next_batch(3, 17, 0.).unwrap();
        let saved = corpus.cursor();
        assert!(saved.domains.iter().all(|d| d.epochs > 0));
        let mut legacy = saved.clone();
        legacy.tokenizer_sha256 = None;
        legacy.domain_names.clear();
        legacy.shard_prefix_ids.clear();
        for d in &mut legacy.domains {
            d.completed_epoch_bytes = 0;
        }
        let text = legacy.to_json();
        assert!(!text.contains("completed_epoch_bytes"));
        let parsed = CorpusV2Cursor::from_json(&text).unwrap();
        assert_eq!(legacy, parsed);
        corpus.restore_cursor(parsed).unwrap();
        assert_eq!(corpus.cursor(), saved);
        for change in 0..6 {
            let mut bad = saved.clone();
            match change {
                0 => bad.domain_names.swap(0, 1),
                1 => bad.shard_prefix_ids[0].swap(0, 1),
                2 => bad.shard_prefix_ids[1][1].push('x'),
                3 => bad.tokenizer_sha256 = Some("different".into()),
                4 => bad.total_tokens_emitted += 1,
                _ => bad.domains[0].completed_epoch_bytes += 1,
            }
            assert!(corpus.restore_cursor(bad).is_err());
            assert_eq!(corpus.cursor(), saved);
        }
        let mut escaped = saved.clone();
        escaped.domain_names[0] = "quote\"\\\n\t\u{1f680}".into();
        assert_eq!(
            CorpusV2Cursor::from_json(&escaped.to_json()).unwrap(),
            escaped
        );
        fs::write(
            &path,
            fixture(false).replace("\"sha256_u64\":\"v\"", "\"sha256_u64\":\"z\""),
        )
        .unwrap();
        let mut changed = ShardedCorpusV2::open(&path, 32768, 0).unwrap();
        assert!(changed.restore_cursor(saved).is_err());
    }

    #[test]
    fn verify_shards_checks_tokens_and_offsets_outside_cache() {
        let tmp = Scratch::new();
        let path = tmp.manifest(false);
        let mut text = fixture(false);
        for stem in ["a0", "a1", "b0", "b1"] {
            for (ext, marker) in [("u16", "\"u\""), ("u64", "\"v\"")] {
                let bytes = fs::read(tmp.0.join(format!("{stem}.{ext}"))).unwrap();
                text = text.replacen(marker, &json_string(&crate::kbin::sha256_hex(&bytes)), 1);
            }
        }
        fs::write(&path, text).unwrap();
        let corpus = ShardedCorpusV2::open(&path, 32768, 0).unwrap();
        corpus.verify_shards_sha256().unwrap();
        for file in ["b1.u16", "a1.u64"] {
            let path = tmp.0.join(file);
            let original = fs::read(&path).unwrap();
            let mut corrupt = original.clone();
            corrupt[0] ^= 1;
            fs::write(&path, corrupt).unwrap();
            assert!(corpus.verify_shards_sha256().unwrap_err().contains(file));
            fs::write(&path, original).unwrap();
        }
    }

    #[test]
    fn heldout_windows_and_exact_bpb() {
        let tmp = Scratch::new();
        tmp.frames();
        let docs = load_val_510m(&tmp.0, 0, 4).unwrap();
        let mut seen = 0;
        let r = evaluate_val_510m(&docs, 0, 4, |b| {
            if seen % 2 == 0 {
                assert_eq!(b.x, [0, 8, 9, 0]);
                assert_eq!(b.y, [8, 9, 10, 11]);
            } else {
                assert_eq!(b.x, [11, 12, 13, 0]);
                assert_eq!(b.y, [12, 13, 14, 0]);
                assert_eq!(b.valid, [1., 1., 1., 0.]);
            }
            seen += 1;
            Ok(b.valid.iter().sum::<f32>() as f64)
        })
        .unwrap();
        assert_eq!(seen, 8);
        assert_eq!(r.total_bytes, [17, 18, 19, 20]);
        assert_eq!(r.total_nll, [7.; 4]);
        assert_eq!(r.bpb[0], 7. / (17. * std::f64::consts::LN_2));
        assert_eq!(
            r.mix_bpb,
            0.45 * r.bpb[0] + 0.30 * r.bpb[1] + 0.25 * r.bpb[2]
        );
        assert_eq!(r.ood_wiki_bpb, r.bpb[3]);
        for ids in [&[0, 1][..], &[0, 8], &[0, 2, 1], &[0, 32768, 1], &[]] {
            tmp.write_ids("wiki.bin", ids);
            assert!(load_val_510m(&tmp.0, 0, 4).is_err());
        }
    }

    #[test]
    fn packed_val_b4_b8_matches_single_windows() {
        const SEQ: usize = 4;
        let docs: Vec<_> = HELDOUT_DOMAINS
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let mut tokens: Vec<_> = (8..(43 + i as u32)).collect();
                tokens.insert(3, 0);
                tokens.insert(13, 0);
                Val510mDoc {
                    domain: name.to_string(),
                    tokens,
                    byte_len: 111 + i as u64,
                }
            })
            .collect();
        let score = |b: &BatchData| {
            b.y.iter()
                .zip(&b.valid)
                .map(|(&y, &valid)| f64::from(valid) * f64::from(y))
                .sum::<f64>()
        };
        let mut single = Vec::new();
        let reference = evaluate_val_510m(&docs, 0, SEQ, |row| {
            single.push(row.clone());
            Ok(score(row))
        })
        .unwrap();
        assert_eq!(reference.total_bytes, [111, 112, 113, 114]);
        for batch in [4, 8] {
            let mut rows = single.as_slice();
            let mut repacked = Vec::new();
            for doc in &docs {
                let count = doc.tokens.iter().filter(|&&id| id != 0).count();
                let (domain, rest) = rows.split_at(count.div_ceil(SEQ));
                repacked.extend(pack_domain_windows(domain, batch));
                rows = rest;
            }
            assert!(rows.is_empty());
            let mut expected = single.iter();
            let mut calls = 0;
            let mut valid = 0.0;
            let report = evaluate_val_510m_packed(&docs, 0, SEQ, batch, |b| {
                assert_eq!(b, &repacked[calls]);
                assert_eq!((b.batch, b.seq), (batch, SEQ));
                assert_eq!(b.valid.len(), batch * SEQ);
                valid += b.valid.iter().sum::<f32>();
                calls += 1;
                for start in (0..batch * SEQ).step_by(SEQ) {
                    let r = start..start + SEQ;
                    if b.valid[r.clone()].iter().all(|&v| v == 0.) {
                        assert!(b.valid[start..].iter().all(|&v| v == 0.));
                        break;
                    }
                    let row = expected.next().unwrap();
                    assert_eq!(b.x[r.clone()], row.x);
                    assert_eq!(b.y[r.clone()], row.y);
                    assert_eq!(b.doc_id[r.clone()], row.doc_id);
                    assert_eq!(b.rel_pos[r.clone()], row.rel_pos);
                    assert_eq!(b.valid[r], row.valid);
                }
                Ok(score(b))
            })
            .unwrap();
            assert!(expected.next().is_none());
            assert_eq!(valid, single.iter().flat_map(|b| &b.valid).sum::<f32>());
            assert_eq!(calls, repacked.len());
            assert_eq!(report.total_bytes, reference.total_bytes);
            assert_eq!(report.total_nll, reference.total_nll);
            assert_eq!(report.bpb, reference.bpb);
            assert_eq!(report.mix_bpb, reference.mix_bpb);
        }
    }

    #[test]
    fn production_heldout_when_present() {
        let dir = Path::new(file!())
            .parent()
            .unwrap()
            .join("../../kora_data_pipeline/val_510m");
        if !dir.is_dir() {
            return;
        }
        let docs = load_val_510m(&dir, 0, 40960).unwrap();
        assert_eq!(
            HELDOUT_DOMAINS.map(|name| docs.iter().filter(|d| d.domain == name).count()),
            [140, 143, 54, 62]
        );
        let r =
            evaluate_val_510m(&docs, 0, 4096, |b| Ok(b.valid.iter().sum::<f32>() as f64)).unwrap();
        assert_eq!(r.total_bytes, [526875, 528534, 529102, 1292014]);
        assert_eq!(r.total_nll, [119441., 103563., 141553., 317637.]);
        let prefix = load_val_510m(&dir, 0, 1024).unwrap();
        let p = evaluate_val_510m(&prefix, 0, 1024, |b| Ok(b.valid.iter().sum::<f32>() as f64))
            .unwrap();
        assert_eq!(p.total_nll, [8192.; 4]);
        for batch in [4, 8] {
            let mut calls = 0;
            let packed = evaluate_val_510m_packed(&prefix, 0, 1024, batch, |b| {
                calls += 1;
                Ok(b.valid.iter().sum::<f32>() as f64)
            })
            .unwrap();
            assert_eq!(calls, 32 / batch);
            assert_eq!(packed.total_bytes, p.total_bytes);
            assert_eq!(packed.bpb, p.bpb);
        }
        eprintln!(
            "Production validation: {} docs, bytes {:?}, prefix bytes {:?}",
            docs.len(),
            r.total_bytes,
            p.total_bytes
        );
    }
}
