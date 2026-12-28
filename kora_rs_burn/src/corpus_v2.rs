//! Sequential, document-aligned WSD training and framed 32K validation.
//! Shard files live beside the manifest. Only the current shard of each
//! domain is resident. The caller supplies training progress on every batch.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};

use burn::tensor::Device;

use crate::config::{AmpPrecision, ArchMode, KoraConfig};
use crate::data::{BatchData, append_document, read_offsets, read_u16_file};
use crate::dynamics::KoraLoadStates;
use crate::eval::{
    EvalReport, HELDOUT_DOMAINS, HeldoutDomain, HeldoutEval4Domain, MIX_WEIGHTS,
    parse_tokenizer_byte_lengths,
};
use crate::generate::{BpeTokenizer, Json};
use crate::layers::RopeTable;
use crate::model::KoraModel;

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
        tokenizer_sha256: string(&root, "tokenizer_sha256")?,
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
        let offsets = read_offsets(&index, len, true)?.ok_or("missing shard index")?;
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
    pub tokens_emitted: u64,
    pub bytes_emitted: f64,
    pub deficit: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CorpusV2Cursor {
    pub manifest_id: u64,
    pub domains: Vec<DomainCursor>,
    pub total_tokens_emitted: u64,
    pub total_bytes_emitted: f64,
}

// Stable FNV-1a binding to the exact manifest, including domain/shard order,
// tokenizer identity and declared file hashes. This is a resume guard only.
fn fingerprint(json: &str) -> u64 {
    json.bytes().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}

impl CorpusV2Cursor {
    fn check(&self) -> Result<(), String> {
        let mut total = 0u64;
        let mut bytes = 0.0;
        let mut pending = 0;
        let mut sum = 0.0;
        for d in &self.domains {
            total = total
                .checked_add(d.tokens_emitted)
                .ok_or("cursor token overflow")?;
            bytes += d.bytes_emitted;
            pending += usize::from(d.token_offset != 0);
            sum += d.deficit;
            if !d.deficit.is_finite()
                || d.deficit.abs() > self.total_tokens_emitted as f64
                || !d.bytes_emitted.is_finite()
                || d.bytes_emitted < 0.0
                || (d.tokens_emitted == 0) != (d.bytes_emitted == 0.0)
                || d.token_offset as u64 > d.tokens_emitted
                || d.shard_idx as u64 > d.tokens_emitted
                || d.doc_idx as u64 > d.tokens_emitted
                || d.epochs > d.tokens_emitted
            {
                return Err("invalid domain cursor".into());
            }
        }
        if !(1..=MAX_DOMAINS).contains(&self.domains.len())
            || pending > 1
            || total != self.total_tokens_emitted
            || !bytes.is_finite()
            || bytes != self.total_bytes_emitted
            || sum.abs() > 1e-8 * total.max(1) as f64
        {
            return Err("inconsistent corpus cursor".into());
        }
        Ok(())
    }

    fn payload(&self) -> String {
        let mut out = format!(
            r#"{{"schema":"kora-corpus-v2-cursor","manifest_id":{},"total_tokens_emitted":{},"total_bytes_emitted":{:?},"domains":["#,
            self.manifest_id, self.total_tokens_emitted, self.total_bytes_emitted
        );
        for (i, d) in self.domains.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            write!(out, r#"{{"domain_idx":{i},"shard_idx":{},"doc_idx":{},"token_offset":{},"epochs":{},"tokens_emitted":{},"bytes_emitted":{:?},"deficit":{:?}}}"#,
                d.shard_idx, d.doc_idx, d.token_offset, d.epochs, d.tokens_emitted, d.bytes_emitted, d.deficit).unwrap();
        }
        out.push(']');
        out
    }

    // Detect accidental edits to individual positions and deficits even
    // when reading the checkpoint before opening the corpus.
    fn json(&self) -> String {
        let payload = self.payload();
        format!("{payload},\"checksum\":{}}}\n", fingerprint(&payload))
    }

    fn parse(text: &str) -> Result<Self, String> {
        let root = Json::parse(text)?;
        if root.field("schema")?.string()? != "kora-corpus-v2-cursor"
            || !matches!(&root, Json::Object(map) if map.len() == 6)
        {
            return Err("invalid cursor schema".into());
        }
        let mut domains = Vec::new();
        for (i, d) in root.field("domains")?.array()?.iter().enumerate() {
            if i >= MAX_DOMAINS
                || field::<usize>(d, "domain_idx")? != i
                || !matches!(d, Json::Object(map) if map.len() == 8)
            {
                return Err("invalid cursor domain order or fields".into());
            }
            domains.push(DomainCursor {
                shard_idx: field(d, "shard_idx")?,
                doc_idx: field(d, "doc_idx")?,
                token_offset: field(d, "token_offset")?,
                epochs: field(d, "epochs")?,
                tokens_emitted: field(d, "tokens_emitted")?,
                bytes_emitted: finite(d, "bytes_emitted")?,
                deficit: finite(d, "deficit")?,
            });
        }
        let state = Self {
            domains,
            manifest_id: field(&root, "manifest_id")?,
            total_tokens_emitted: field(&root, "total_tokens_emitted")?,
            total_bytes_emitted: finite(&root, "total_bytes_emitted")?,
        };
        state.check()?;
        if field::<u64>(&root, "checksum")? != fingerprint(&state.payload()) {
            return Err("cursor checksum mismatch".into());
        }
        Ok(state)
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

    fn counts(&self, d: &DomainCursor, pos: usize) -> (u128, f64) {
        let &(epoch_tokens, epoch_bytes) = self.prefix.last().unwrap();
        let (tokens, bytes) = self.prefix[d.shard_idx];
        let (next_tokens, next_bytes) = self.prefix[d.shard_idx + 1];
        let full = u128::from(d.epochs) * u128::from(epoch_bytes) + u128::from(bytes);
        (
            u128::from(d.epochs) * u128::from(epoch_tokens) + u128::from(tokens) + pos as u128,
            full as f64 + pos as f64 * (next_bytes - bytes) as f64 / (next_tokens - tokens) as f64,
        )
    }
}

pub struct ShardedCorpusV2 {
    dir: PathBuf,
    manifest: CorpusV2Manifest,
    storage: Vec<DomainStorage>,
    state: CorpusV2Cursor,
    corpus_tokens: u64,
    corpus_bytes: u64,
}

impl ShardedCorpusV2 {
    pub fn open(
        manifest_path: &Path,
        expected_vocab: usize,
        expected_bos: u16,
    ) -> Result<Self, String> {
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
            manifest,
            state: CorpusV2Cursor {
                manifest_id: fingerprint(&text),
                domains: vec![DomainCursor::default(); storage.len()],
                total_tokens_emitted: 0,
                total_bytes_emitted: 0.0,
            },
            corpus_tokens: storage.iter().map(|d| d.prefix.last().unwrap().0).sum(),
            corpus_bytes: storage.iter().map(|d| d.prefix.last().unwrap().1).sum(),
            storage,
        };
        for i in 0..corpus.storage.len() {
            corpus.ensure_shard(i, 0)?;
        }
        Ok(corpus)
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

    pub fn restore_cursor(&mut self, cursor: &CorpusV2Cursor) -> Result<(), String> {
        cursor.check()?;
        if cursor.manifest_id != self.state.manifest_id
            || cursor.domains.len() != self.storage.len()
        {
            return Err("cursor manifest or domain mismatch".into());
        }
        for (i, d) in cursor.domains.iter().enumerate() {
            let domain = &self.manifest.domains[i];
            let meta = domain
                .shards
                .get(d.shard_idx)
                .ok_or("cursor shard out of range")?;
            if d.doc_idx >= meta.documents {
                return Err(format!("{}: cursor document out of range", domain.name));
            }
            let shard = self.ensure_shard(i, d.shard_idx)?;
            let start = shard.offsets[d.doc_idx];
            if d.token_offset >= shard.offsets[d.doc_idx + 1] - start {
                return Err("cursor offset out of range".into());
            }
            let (tokens, bytes) = self.storage[i].counts(d, start + d.token_offset);
            if tokens != u128::from(d.tokens_emitted) || bytes != d.bytes_emitted {
                return Err("cursor counts do not match shard position".into());
            }
        }
        self.state.clone_from(cursor);
        Ok(())
    }

    pub fn save_cursor(&self, path: &Path) -> Result<(), String> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("{}.{}.tmp", std::process::id(), seq));
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let mut file = File::create_new(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
        let result = file
            .write_all(self.state.json().as_bytes())
            .and_then(|_| file.sync_all());
        drop(file);
        result.and_then(|_| fs::rename(&tmp, path)).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("{}: {e}", path.display())
        })
    }

    /// Check the wire format and aggregate invariants here. Restore also
    /// verifies the manifest binding and each position against its index.
    pub fn load_cursor(path: &Path) -> Result<CorpusV2Cursor, String> {
        CorpusV2Cursor::parse(&read_text(path)?)
    }

    pub fn next_batch(
        &mut self,
        batch: usize,
        seq_len: usize,
        progress: f64,
        device: &Device,
    ) -> Result<BatchData, String> {
        let size = batch
            .checked_mul(seq_len)
            .filter(|&n| n > 0)
            .ok_or("invalid batch shape")?;
        if progress.is_nan() {
            return Err("NaN training progress".into());
        }
        // Commit only after every read succeeds. A failed transition may
        // evict a cached file but cannot silently skip targets on retry.
        let mut state = self.cursor();
        state.total_tokens_emitted = state
            .total_tokens_emitted
            .checked_add(size as u64)
            .ok_or("token counter overflow")?;
        let mut x = Vec::new();
        let mut y = Vec::new();
        x.try_reserve_exact(size).map_err(|e| e.to_string())?;
        y.try_reserve_exact(size).map_err(|e| e.to_string())?;
        let bos = u32::from(self.manifest.bos_id);
        let weights = self.wsd_weights(progress);
        let mut active = state.domains.iter().position(|d| d.token_offset != 0);
        for lane in 1..=batch {
            let end = lane * seq_len;
            while y.len() < end {
                let i = active.unwrap_or_else(|| {
                    // A strict comparison preserves the first index on ties.
                    let mut best = f64::NEG_INFINITY;
                    let mut chosen = 0;
                    for (j, d) in state.domains.iter().enumerate() {
                        if weights[j] > 0.0 && d.deficit > best {
                            best = d.deficit;
                            chosen = j;
                        }
                    }
                    chosen
                });
                let d = &mut state.domains[i];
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
                            d.epochs += 1;
                        }
                        self.ensure_shard(i, d.shard_idx)?;
                    }
                } else {
                    active = Some(i);
                }
                d.bytes_emitted = self.storage[i].counts(d, pos).1;
                // Integrate over emitted tokens, even when progress changes
                // mid-document. Never switch domains until that doc ends.
                for (other, &w) in state.domains.iter_mut().zip(&weights) {
                    other.deficit += w * n as f64;
                }
                state.domains[i].deficit -= n as f64;
            }
        }
        state.total_bytes_emitted = state.domains.iter().map(|d| d.bytes_emitted).sum();
        self.state = state;
        Ok(BatchData::from_cpu(x, y, batch, seq_len, device))
    }
}

pub type Heldout32KReport = EvalReport;

pub struct HeldoutEval32K {
    inner: HeldoutEval4Domain,
    seq_len: usize,
    windows: usize,
    selected_bytes: [u64; 4],
    max_id: usize,
}

/// Strip framing before packing. Neither BOS nor EOS is a scored content
/// token. The production tokenizer reserves all eight low IDs for controls.
fn read_framed(dir: &Path, name: &str) -> Result<HeldoutDomain, String> {
    let mut tokens = read_u16_file(&dir.join(format!("{name}.bin")))?;
    let mut offsets = vec![0];
    let (mut read, mut write) = (0, 0);
    while read < tokens.len() {
        if tokens[read] != 0 {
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
        already_bos_framed: false,
    })
}

fn report_bytes(meta: &Json, dom: &HeldoutDomain) -> Result<u64, String> {
    let row = meta.get("validation").unwrap_or(meta).field(&dom.name)?;
    for (key, actual) in [
        ("documents", dom.num_documents()),
        ("content_tokens", dom.num_tokens()),
    ] {
        if let Some(value) = row.get(key)
            && number::<usize>(value, key)? != actual
        {
            return Err(format!("{}: {key} mismatch", dom.name));
        }
    }
    let bytes = number::<u64>(row.get("bytes").unwrap_or(row), "bytes")?;
    if bytes < dom.num_tokens() as u64 {
        return Err(format!("{}: invalid UTF-8 byte count", dom.name));
    }
    Ok(bytes)
}

/// ByteLevel tokens may end inside a UTF-8 scalar. A lossy decode of just
/// the prefix would count a three-byte replacement for a partial scalar.
/// Each leading continuation byte of the remaining suffix decodes to one
/// replacement, so subtract the suffix's original length from the full text.
fn prefix_bytes(codec: &BpeTokenizer, dom: &HeldoutDomain, n: usize) -> Result<u64, String> {
    let ids: Vec<_> = dom.tokens.iter().copied().map(u32::from).collect();
    if ids.iter().any(|&v| v as usize >= codec.vocab_size()) {
        return Err(format!("{}: token outside tokenizer vocabulary", dom.name));
    }
    let full = codec.decode(&ids);
    if n == ids.len() {
        return Ok(full.len() as u64);
    }
    let suffix = codec.decode(&ids[n..]);
    let leading = suffix.chars().take_while(|&c| c == '\u{fffd}').count();
    if leading > 0 && (leading > 3 || full.contains('\u{fffd}')) {
        return Err("ambiguous UTF-8 boundary; supply tokenizer_510m.json".into());
    }
    full.len()
        .checked_sub(suffix.len() - 2 * leading)
        .map(|v| v as u64)
        .ok_or_else(|| "invalid decoded prefix".into())
}

impl HeldoutEval32K {
    pub const DEFAULT_WINDOWS: usize = 8;

    /// Read val_meta.json (a domain map or a validation report) or the
    /// adjacent tokenizer_510m_report.json. Zero selects eight windows.
    pub fn load(val_dir: &Path, seq_len: usize, windows_per_domain: usize) -> Result<Self, String> {
        let local = val_dir.join("val_meta.json");
        let parent = val_dir.join("../tokenizer_510m_report.json");
        let report = if local.is_file() {
            Some(local)
        } else if parent.is_file() {
            Some(parent)
        } else {
            None
        };
        Self::build(
            val_dir,
            seq_len,
            windows_per_domain,
            report.as_deref(),
            None,
        )
    }

    pub fn load_with_report(
        val_dir: &Path,
        report: &Path,
        seq_len: usize,
        windows_per_domain: usize,
    ) -> Result<Self, String> {
        Self::build(val_dir, seq_len, windows_per_domain, Some(report), None)
    }

    pub fn load_with_tokenizer(
        val_dir: &Path,
        tokenizer: &BpeTokenizer,
        seq_len: usize,
        windows_per_domain: usize,
    ) -> Result<Self, String> {
        Self::build(val_dir, seq_len, windows_per_domain, None, Some(tokenizer))
    }

    fn build(
        dir: &Path,
        seq_len: usize,
        windows: usize,
        report: Option<&Path>,
        codec: Option<&BpeTokenizer>,
    ) -> Result<Self, String> {
        let windows = if windows == 0 {
            Self::DEFAULT_WINDOWS
        } else {
            windows
        };
        let limit = seq_len
            .checked_mul(windows)
            .filter(|&n| n > 0)
            .ok_or("invalid held-out window size")?;
        let meta = report
            .map(read_text)
            .transpose()?
            .as_deref()
            .map(Json::parse)
            .transpose()?;
        let table_path = [
            dir.join("tokenizer_510m.json"),
            report.unwrap_or(dir).with_file_name("tokenizer_510m.json"),
            dir.join("../tokenizer_510m.json"),
        ]
        .into_iter()
        .find(|p| p.is_file());
        let lengths = if codec.is_none()
            && let Some(path) = table_path
        {
            Some(parse_tokenizer_byte_lengths(&path, 32768, 8)?)
        } else {
            None
        };
        let [en, cosmo, code, wiki] = HELDOUT_DOMAINS.map(|name| read_framed(dir, name));
        let domains = [en?, cosmo?, code?, wiki?];
        let mut selected_bytes = [0; 4];
        let mut max_id = 0;
        for (dom, selected) in domains.iter().zip(&mut selected_bytes) {
            let count = dom.num_tokens().min(limit);
            max_id = max_id.max(*dom.tokens[..count].iter().max().unwrap() as usize);
            let declared = meta.as_ref().map(|m| report_bytes(m, dom)).transpose()?;
            *selected = if let Some(table) = &lengths {
                let sum = |tokens: &[u16]| {
                    tokens
                        .iter()
                        .map(|&id| u64::from(table[id as usize]))
                        .sum::<u64>()
                };
                if declared.is_some_and(|bytes| bytes != sum(&dom.tokens)) {
                    return Err(format!("{}: tokenizer/report byte mismatch", dom.name));
                }
                sum(&dom.tokens[..count])
            } else if let Some(codec) = codec {
                prefix_bytes(codec, dom, count)?
            } else {
                // A whole-domain total cannot determine a variable-length
                // prefix. Never estimate a BPB denominator from a mean rate.
                let bytes = declared.ok_or("missing validation metadata or tokenizer")?;
                if count == dom.num_tokens() {
                    bytes
                } else if bytes == dom.num_tokens() as u64 {
                    count as u64
                } else {
                    return Err(format!(
                        "{}: partial evaluation needs tokenizer_510m.json or a BpeTokenizer",
                        dom.name
                    ));
                }
            };
            if *selected == 0 {
                return Err(format!("{}: no valid bytes", dom.name));
            }
        }
        // Without the table, unit lengths select every content ID for NLL.
        // The exact selected totals above supply the final denominators.
        let table = lengths.unwrap_or_else(|| vec![1; 32768]);
        let [en, cosmo, code, wiki] = domains;
        let inner = HeldoutEval4Domain::from_parts(en, cosmo, code, wiki, table, 0)?;
        Ok(Self {
            inner,
            seq_len,
            windows,
            selected_bytes,
            max_id,
        })
    }

    pub fn document_counts(&self) -> [usize; 4] {
        std::array::from_fn(|i| self.inner.domain(i).num_documents())
    }

    pub fn evaluate(
        &self,
        model: &KoraModel,
        loads: &KoraLoadStates,
        rope: &RopeTable,
        amp: AmpPrecision,
        device: &Device,
    ) -> Heldout32KReport {
        assert!(
            self.max_id < model.output_vocab && self.max_id < model.vocab,
            "held-out ID exceeds model vocabulary"
        );
        // The shared layout builder reads only vocab and BOS from cfg.
        let mut cfg = KoraConfig::flagship_510m(ArchMode::Full, self.seq_len);
        cfg.vocab = model.vocab;
        cfg.output_vocab = model.output_vocab;
        let (snapshot, f16) = model.for_heldout(amp);
        let mut report = self.inner.evaluate(
            &snapshot,
            loads,
            &cfg,
            rope,
            self.seq_len,
            self.windows,
            256,
            f16,
            device,
        );
        let rows = [
            &mut report.en,
            &mut report.cosmo,
            &mut report.code,
            &mut report.wiki,
        ];
        if rows.iter().map(|d| d.total_bytes).eq(self.selected_bytes) {
            return report;
        }
        for (d, bytes) in rows.into_iter().zip(self.selected_bytes) {
            d.total_bytes = bytes;
            let denom = std::f64::consts::LN_2 * bytes as f64;
            d.bpb = d.total_nll / denom;
            d.base_bpb = d.total_base_nll / denom;
        }
        let [a, b, c] = MIX_WEIGHTS;
        let (en, cosmo, code) = (&report.en, &report.cosmo, &report.code);
        report.mix_bpb = a * en.bpb + b * cosmo.bpb + c * code.bpb;
        report.mix_base_bpb = a * en.base_bpb + b * cosmo.base_bpb + c * code.base_bpb;
        report.production_byte_weighted_bpb = (en.total_nll + cosmo.total_nll + code.total_nll)
            / (std::f64::consts::LN_2
                * (en.total_bytes as f64 + cosmo.total_bytes as f64 + code.total_bytes as f64));
        report.ood_wiki_bpb = report.wiki.bpb;
        report.ood_wiki_base_bpb = report.wiki.base_bpb;
        report.copy_gain_mix_bpb = report.mix_base_bpb - report.mix_bpb;
        report.copy_gain_wiki_bpb = report.ood_wiki_base_bpb - report.ood_wiki_bpb;
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{BOS_ID, VOCAB_SIZE};

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "kora-v2-{}-{}",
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
        let dev = Device::flex();
        assert!(corpus.next_batch(1, 10, 0.0, &dev).is_err());
        assert_eq!(corpus.cursor(), initial);
        tmp.write_ids("a1.u16", &[20, 21, 22, 23, 24]);
        let b = corpus.next_batch(1, 10, 0.0, &dev).unwrap();
        assert_eq!(&b.y_cpu[..7], &[10, 11, 30, 31, 12, 13, 14]);
    }

    #[test]
    fn bounded_streaming_both_layouts() {
        let tmp = Scratch::new();
        let dev = Device::flex();
        for (arena, vocab, bos) in [(true, VOCAB_SIZE, BOS_ID), (false, 32768, 0)] {
            let mut ds = ShardedCorpusV2::open(&tmp.manifest(arena), vocab, bos).unwrap();
            assert_eq!(ds.total_corpus_tokens(), 20);
            assert_eq!(ds.bytes_per_token(), 3.5);
            let mut prev = None;
            let mut bytes = 0.0;
            for step in 1..=16 {
                let b = ds.next_batch(3, 5, 0.2, &dev).unwrap();
                for (&x, &y) in b.x_cpu.iter().zip(&b.y_cpu) {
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
        let dev = Device::flex();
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
            ds.next_batch(10, 100, p, &dev).unwrap();
            let delta = ds.cursor().domains[1].tokens_emitted - before;
            assert!((delta as f64 - math * 1000.0).abs() <= 6.0);
        }
        let steady = parse_corpus_v2_manifest_str(&fixture(false).replace("0.85", "1.0")).unwrap();
        assert_eq!(steady.wsd_domain_weights(1.0), vec![0.75, 0.25]);
    }

    #[test]
    fn cursor_split_horizon_and_corruption() {
        let tmp = Scratch::new();
        let dev = Device::flex();
        let path = tmp.manifest(false);
        let file = tmp.0.join("state/cursor.json");
        let open = || ShardedCorpusV2::open(&path, 32768, 0).unwrap();
        let mut reference = open();
        let mut split = open();
        for step in 0..8 {
            let progress = 0.8 + step as f64 * 0.03;
            let a = reference.next_batch(3, 5, progress, &dev).unwrap();
            let b = split.next_batch(3, 5, progress, &dev).unwrap();
            assert_eq!(a.x_cpu, b.x_cpu);
            assert_eq!(a.y_cpu, b.y_cpu);
            assert_eq!(reference.cursor(), split.cursor());
            if step == 3 {
                split.save_cursor(&file).unwrap();
                split.save_cursor(&file).unwrap();
                let saved = ShardedCorpusV2::load_cursor(&file).unwrap();
                assert!(saved.domains.iter().any(|d| d.token_offset != 0));
                assert_eq!(saved, split.cursor());
                split = open();
                split.restore_cursor(&saved).unwrap();
                for edit in 0..6 {
                    let mut bad = saved.clone();
                    match edit {
                        0 => bad.manifest_id ^= 1,
                        1 => bad.domains[0].shard_idx = 2,
                        2 => bad.domains[0].doc_idx = 2,
                        3 => bad.domains[0].token_offset = 5,
                        4 => bad.domains[0].epochs += 1,
                        _ => bad.domains[0].deficit = f64::NAN,
                    }
                    assert!(split.restore_cursor(&bad).is_err());
                    assert_eq!(saved, split.cursor());
                }
                let text = saved.json();
                for bad in [
                    format!("{text}x"),
                    text.replace(r#""domain_idx":0"#, r#""domain_idx":1"#),
                    text.replace(r#""shard_idx":0"#, r#""shard_idx":4"#),
                    text.replace(r#""token_offset":0"#, r#""token_offset":1"#),
                    text.replace(r#""epochs":"#, r#""epochs":1,"epochs":"#),
                    text.replace(r#""deficit":"#, r#""deficit":1e999,"old":"#),
                ] {
                    fs::write(&file, bad).unwrap();
                    assert!(ShardedCorpusV2::load_cursor(&file).is_err());
                }
            }
        }
    }

    #[test]
    fn framed_heldout_and_finite_bpb() {
        let tmp = Scratch::new();
        tmp.frames();
        let eval = HeldoutEval32K::load(&tmp.0, 4, 0).unwrap();
        assert_eq!(eval.document_counts(), [2; 4]);
        let windows = eval.inner.build_domain_windows(0, 4, 8);
        assert_eq!(windows[0].x_cpu, [0, 8, 9, 0]);
        assert_eq!(windows[0].y_cpu, [8, 9, 10, 11]);
        assert_eq!(windows[1].x_cpu, [11, 12, 13, 0]);
        assert_eq!(windows[1].y_cpu, [12, 13, 14, 0]);
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let r = eval.evaluate(&model, &loads, &rope, AmpPrecision::F32, &dev);
        assert_eq!(r.en.valid_tokens, 7);
        assert_eq!(r.en.total_bytes, 17);
        assert_eq!(r.en.bpb, r.en.total_nll / (17.0 * std::f64::consts::LN_2));
        assert!(r.mix_bpb.is_finite() && r.mix_bpb > 0.0);
        assert_eq!(
            r.mix_bpb,
            0.45 * r.en.bpb + 0.30 * r.cosmo.bpb + 0.25 * r.code.bpb
        );
        assert_eq!(r.ood_wiki_bpb, r.wiki.bpb);
        assert!(r.ood_wiki_bpb.is_finite() && r.ood_wiki_bpb > 0.0);
        assert!(HeldoutEval32K::load(&tmp.0, 4, 1).is_err());
        let partial =
            HeldoutEval32K::load_with_tokenizer(&tmp.0, &BpeTokenizer::mini_ascii(), 4, 1).unwrap();
        assert_eq!(partial.selected_bytes, [4; 4]);
    }

    #[test]
    fn invalid_frames_are_rejected() {
        let tmp = Scratch::new();
        tmp.frames();
        for ids in [
            &[0, 1][..],
            &[11, 1],
            &[0, 8],
            &[0, 8, 0, 9, 1],
            &[0, 8, 1, 1],
            &[0, 32768, 1],
            &[0, 2, 1],
            &[],
        ] {
            tmp.write_ids("wiki.bin", ids);
            assert!(HeldoutEval32K::load(&tmp.0, 8, 0).is_err());
        }
    }

    #[test]
    fn production_heldout_if_installed() {
        let dir = crate::data::project_path("kora_data_pipeline/val_510m");
        if !dir.is_dir() {
            return;
        }
        let eval = HeldoutEval32K::load(&dir, 1024, 0).unwrap();
        assert_eq!(eval.document_counts(), [140, 143, 54, 62]);
        for i in 0..4 {
            let windows = eval.inner.build_domain_windows(i, 1024, 8);
            assert_eq!(windows.len(), 8);
            assert_eq!(
                windows.iter().map(|w| w.byte_count).sum::<u64>(),
                eval.selected_bytes[i]
            );
        }
        let path = dir.join("../tokenizer_510m.json");
        let codec = BpeTokenizer::from_file(path).unwrap();
        let decoded = HeldoutEval32K::load_with_tokenizer(&dir, &codec, 1024, 8).unwrap();
        assert_eq!(decoded.selected_bytes, eval.selected_bytes);
        let all = HeldoutEval32K::load(&dir, 4096, 100).unwrap();
        assert_eq!(all.selected_bytes, [526875, 528534, 529102, 1292014]);
    }
}
