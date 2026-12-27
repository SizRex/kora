//! Exact ByteLevel BPE byte-length parser, 1K->2K->4K context curriculum,
//! resumable 1 GiB unique multi-shard dataset (`45/30/25` mix), and exact
//! 4-domain held-out BPB evaluator (`en`, `cosmo`, `code`, `wiki`).
//!
//! Zero external dependencies beyond `std` and existing `burn 0.22.1`.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use burn::module::Module;
use burn::tensor::{Device, Tensor};

use crate::config::KoraConfig;
use crate::data::{
    BOS_ID, BatchData, VOCAB_SIZE, append_document, default_cache_dir, project_path, read_offsets,
    read_u16_file,
};
use crate::dynamics::KoraLoadStates;
use crate::layers::{DocumentLayout, RopeTable};
use crate::model::KoraModel;
use crate::posttrain::policy_mixture_logprobs;

/// Default global batch tokens matching `config_510m.py:GLOBAL_TOKENS`.
pub const DEFAULT_GLOBAL_BATCH_TOKENS: usize = 131_072;
/// Default three-phase curriculum contexts (`1K -> 2K -> 4K`).
pub const DEFAULT_CURRICULUM_CONTEXTS: [usize; 3] = [1024, 2048, 4096];
/// Default three-phase curriculum step shares (`50% / 30% / 20%`).
pub const DEFAULT_CURRICULUM_SHARES: [f64; 3] = [0.50, 0.30, 0.20];

/// Legacy repeating TokenDataset schedule matching Kora 45/30/25 mix (9 en, 6 cosmo, 5 code).
pub const MIX_SCHEDULE_45_30_25: [usize; 20] =
    [0, 1, 2, 0, 1, 0, 2, 0, 1, 0, 2, 1, 0, 0, 2, 1, 0, 1, 2, 0];

/// Held-out evaluation domain names in canonical order.
pub const HELDOUT_DOMAINS: [&str; 4] = ["en", "cosmo", "code", "wiki"];

/// In-domain mix weights (`en`, `cosmo`, `code`) for weighted Mix BPB.
pub const MIX_WEIGHTS: [f64; 3] = [0.45, 0.30, 0.25];

/// Default location of the 1 GiB unique corpus extension manifest.
pub fn default_unique_manifest_path() -> PathBuf {
    std::env::var_os("KORA_UNIQUE_MANIFEST")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            project_path("kora_data_pipeline/cache_1gib_unique/manifest_1gib_unique.json")
        })
}

// ============================================================================
// 1. Minimal RFC 8259 Pure-Std JSON Cursor + Exact ByteLevel BPE Tokenizer Parser
// ============================================================================

pub(crate) struct JsonCursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    pub(crate) fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    pub(crate) fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        self.skip_ws();
        match self.bytes.get(self.pos) {
            Some(&b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(&other) => Err(format!(
                "JSON parse error at byte {}: expected '{}', found '{}'",
                self.pos, expected as char, other as char
            )),
            None => Err(format!(
                "JSON parse error at EOF: expected '{}'",
                expected as char
            )),
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err(format!("truncated \\uXXXX escape at byte {}", self.pos));
        }
        let mut val: u16 = 0;
        for i in 0..4 {
            let b = self.bytes[self.pos + i];
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => {
                    return Err(format!(
                        "invalid hex digit '{}' in \\uXXXX escape at byte {}",
                        b as char,
                        self.pos + i
                    ));
                }
            };
            val = (val << 4) | digit;
        }
        self.pos += 4;
        Ok(val)
    }

    pub(crate) fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        let mut chunk_start = self.pos;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape sequence in JSON string".into());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.pos + 2 > self.bytes.len()
                                || self.bytes[self.pos] != b'\\'
                                || self.bytes[self.pos + 1] != b'u'
                            {
                                return Err(format!(
                                    "unpaired high surrogate \\u{:04X} at byte {}",
                                    code, self.pos
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(format!(
                                    "invalid low surrogate \\u{:04X} after \\u{:04X}",
                                    low, code
                                ));
                            }
                            let cp = 0x10000
                                + ((((code as u32) - 0xD800) << 10) | ((low as u32) - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| format!("invalid Unicode scalar U+{cp:X}"))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(format!(
                                "unpaired low surrogate \\u{:04X} at byte {}",
                                code, self.pos
                            ));
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| format!("invalid Unicode scalar U+{code:04X}"))?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!(
                            "invalid JSON escape '\\{}' at byte {}",
                            other as char,
                            self.pos - 1
                        ));
                    }
                }
                chunk_start = self.pos;
            } else if b < 0x20 {
                return Err(format!(
                    "unescaped control character 0x{:02X} in JSON string at byte {}",
                    b, self.pos
                ));
            } else {
                self.pos += 1;
            }
        }
        Err("unterminated JSON string".into())
    }

    pub(crate) fn parse_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.pos;
        if self.pos >= self.bytes.len() {
            return Err("unexpected EOF while parsing integer".into());
        }
        if self.bytes[self.pos] == b'-' {
            return Err(format!(
                "expected non-negative integer at byte {}",
                self.pos
            ));
        }
        let mut val: u64 = 0;
        let mut digits = 0usize;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            let d = (self.bytes[self.pos] - b'0') as u64;
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add(d))
                .ok_or_else(|| format!("u64 overflow at byte {start}"))?;
            self.pos += 1;
            digits += 1;
        }
        if digits == 0 || (digits > 1 && self.bytes[start] == b'0') {
            return Err(format!("expected integer at byte {start}"));
        }
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'.' | b'e' | b'E') {
            return Err(format!("expected integer, found float at byte {start}"));
        }
        Ok(val)
    }

    pub(crate) fn parse_bool(&mut self) -> Result<bool, String> {
        self.skip_ws();
        if self.src[self.pos..].starts_with("true") {
            self.pos += 4;
            Ok(true)
        } else if self.src[self.pos..].starts_with("false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(format!("expected boolean at byte {}", self.pos))
        }
    }

    fn skip_string(&mut self) -> Result<(), String> {
        self.expect_byte(b'"')?;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(());
            }
            if b == b'\\' {
                self.pos += 2;
                if self.pos > self.bytes.len() {
                    return Err("unterminated escape in JSON string".into());
                }
            } else {
                self.pos += 1;
            }
        }
        Err("unterminated JSON string".into())
    }

    pub(crate) fn parse_f64(&mut self) -> Result<f64, String> {
        self.skip_ws();
        let start = self.pos;
        self.skip_number()?;
        let number = &self.src[start..self.pos];
        let digits = number.trim_start_matches('-').as_bytes();
        if matches!(digits, [b'0', b'0'..=b'9', ..]) {
            return Err("leading zero in JSON number".into());
        }
        number
            .parse::<f64>()
            .ok()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("invalid finite number at byte {start}"))
    }

    fn skip_number(&mut self) -> Result<(), String> {
        self.skip_ws();
        let start = self.pos;
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        let d_start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == d_start {
            return Err(format!("invalid JSON number at byte {start}"));
        }
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            self.pos += 1;
            let f_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == f_start {
                return Err(format!("invalid fractional JSON number at byte {start}"));
            }
        }
        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'e' | b'E') {
            self.pos += 1;
            if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            let e_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == e_start {
                return Err(format!("invalid exponent in JSON number at byte {start}"));
            }
        }
        Ok(())
    }

    fn skip_value(&mut self) -> Result<(), String> {
        self.skip_value_depth(0)
    }

    fn skip_value_depth(&mut self, depth: usize) -> Result<(), String> {
        if depth > 128 {
            return Err("JSON nesting depth exceeded 128".into());
        }
        match self.peek() {
            Some(b'"') => self.skip_string(),
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_string()?;
                    self.expect_byte(b':')?;
                    self.skip_value_depth(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => {
                            return Err(format!(
                                "expected ',' or '}}' while skipping object at byte {}",
                                self.pos
                            ));
                        }
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value_depth(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => {
                            return Err(format!(
                                "expected ',' or ']' while skipping array at byte {}",
                                self.pos
                            ));
                        }
                    }
                }
            }
            Some(b't') => {
                if self.src[self.pos..].starts_with("true") {
                    self.pos += 4;
                    Ok(())
                } else {
                    Err(format!("invalid literal at byte {}", self.pos))
                }
            }
            Some(b'f') => {
                if self.src[self.pos..].starts_with("false") {
                    self.pos += 5;
                    Ok(())
                } else {
                    Err(format!("invalid literal at byte {}", self.pos))
                }
            }
            Some(b'n') => {
                if self.src[self.pos..].starts_with("null") {
                    self.pos += 4;
                    Ok(())
                } else {
                    Err(format!("invalid literal at byte {}", self.pos))
                }
            }
            Some(b'-') | Some(b'0'..=b'9') => self.skip_number(),
            Some(other) => Err(format!(
                "unexpected byte '{}' at byte {}",
                other as char, self.pos
            )),
            None => Err("unexpected EOF in JSON value".into()),
        }
    }

    pub(crate) fn parse_object<F>(&mut self, mut on_field: F) -> Result<(), String>
    where
        F: FnMut(&str, &mut Self) -> Result<(), String>,
    {
        self.expect_byte(b'{')?;
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            on_field(&key, self)?;
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' after object entry at byte {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_array<F>(&mut self, mut on_elem: F) -> Result<(), String>
    where
        F: FnMut(&mut Self) -> Result<(), String>,
    {
        self.expect_byte(b'[')?;
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            on_elem(self)?;
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => {
                    return Err(format!(
                        "expected ',' or ']' after array element at byte {}",
                        self.pos
                    ));
                }
            }
        }
    }
}

/// Unescape the raw inner content of a JSON string literal (without outer quotes).
/// Handles `\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`, and `\uXXXX` (including UTF-16 surrogates).
pub fn unescape_json_string(raw_inner: &str) -> Result<String, String> {
    let mut wrapped = String::with_capacity(raw_inner.len() + 2);
    wrapped.push('"');
    wrapped.push_str(raw_inner);
    wrapped.push('"');
    let mut cursor = JsonCursor::new(&wrapped);
    let parsed = cursor.parse_string()?;
    if cursor.pos != wrapped.len() {
        return Err(format!(
            "unescaped quote or trailing bytes at offset {}",
            cursor.pos.saturating_sub(1)
        ));
    }
    Ok(parsed)
}

/// Parse a HuggingFace ByteLevel BPE `tokenizer.json` string and return the exact original
/// UTF-8 byte length for each token ID in `0..vocab` (matching `eval_510m.py:tokenizer_bytes`).
///
/// Kora's ByteLevel BPE maps every raw UTF-8 byte (`0..=255`) to one Unicode scalar value,
/// so the exact byte count of a non-special token symbol is `symbol.chars().count()`.
///
/// Handles both Kora conventions cleanly:
/// - `local_cache_v7` (`special_count = 0`, `vocab = 16384` or `16385` with input-only `BOS_ID = 16384` receiving byte length `0`).
/// - `510M` (`special_count = 8`, `vocab = 32768`, IDs `0..8` are special tokens with byte length `0`).
pub fn parse_tokenizer_byte_lengths_str(
    json: &str,
    vocab: usize,
    special_count: usize,
) -> Result<Vec<u32>, String> {
    if vocab == 0 {
        return Err("vocab must be positive".into());
    }
    if special_count > vocab {
        return Err(format!(
            "special_count ({special_count}) exceeds vocab ({vocab})"
        ));
    }

    let mut decoder_type: Option<String> = None;
    let mut model_type: Option<String> = None;
    let mut found_vocab = false;
    let mut table = vec![0u32; vocab];
    let mut seen = vec![false; vocab];

    let mut cursor = JsonCursor::new(json);
    cursor.parse_object(|key, cur| match key {
        "decoder" => {
            if cur.peek() == Some(b'{') {
                cur.parse_object(|dk, c2| {
                    if dk == "type" {
                        decoder_type = Some(c2.parse_string()?);
                    } else {
                        c2.skip_value()?;
                    }
                    Ok(())
                })
            } else {
                cur.skip_value()
            }
        }
        "model" => cur.parse_object(|mk, c2| match mk {
            "type" => {
                model_type = Some(c2.parse_string()?);
                Ok(())
            }
            "vocab" => {
                found_vocab = true;
                c2.parse_object(|symbol, c3| {
                    let id_u64 = c3.parse_u64()?;
                    let id = usize::try_from(id_u64)
                        .map_err(|_| format!("token ID {id_u64} overflows usize"))?;
                    if id >= vocab {
                        return Err(format!("token ID {id} out of range for vocab={vocab}"));
                    }
                    if seen[id] {
                        return Err(format!("duplicate token ID {id} in model.vocab"));
                    }
                    seen[id] = true;
                    if id >= special_count {
                        let n_bytes = symbol.chars().count();
                        if n_bytes == 0 {
                            return Err(format!("empty ByteLevel symbol for token ID {id}"));
                        }
                        table[id] = n_bytes as u32;
                    } else {
                        table[id] = 0;
                    }
                    Ok(())
                })
            }
            _ => c2.skip_value(),
        }),
        _ => cur.skip_value(),
    })?;

    if model_type.as_deref() != Some("BPE") {
        return Err(format!(
            "require ByteLevel BPE model.type == \"BPE\", found {:?}",
            model_type
        ));
    }
    if decoder_type.as_deref() != Some("ByteLevel") {
        return Err(format!(
            "require decoder.type == \"ByteLevel\", found {:?}",
            decoder_type
        ));
    }
    if !found_vocab {
        return Err("tokenizer.json missing model.vocab object".into());
    }

    let present = seen.iter().filter(|&&s| s).count();
    let exact_match = present == vocab;
    // local_cache_v7 uses vocab=16384 in tokenizer.json plus input-only BOS_ID=16384 (vocab=16385).
    let trailing_bos_match =
        special_count == 0 && vocab >= 2 && present == vocab - 1 && !seen[vocab - 1];

    if !exact_match && !trailing_bos_match {
        return Err(format!(
            "vocab coverage mismatch: found {present} unique IDs for requested vocab={vocab} (special_count={special_count})"
        ));
    }

    Ok(table)
}

/// Read `tokenizer.json` from disk and compute exact UTF-8 byte lengths per token ID (`0..vocab`).
pub fn parse_tokenizer_byte_lengths(
    path: &Path,
    vocab: usize,
    special_count: usize,
) -> Result<Vec<u32>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed reading tokenizer {}: {e}", path.display()))?;
    parse_tokenizer_byte_lengths_str(&text, vocab, special_count)
}

// ============================================================================
// 2. Curriculum1K2K4K (50% @ 1024 -> 30% @ 2048 -> 20% @ 4096)
// ============================================================================

/// Summary of one context-length phase in `Curriculum1K2K4K`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CurriculumPhase {
    pub phase_idx: usize,
    pub context: usize,
    pub batch: usize,
    pub steps: usize,
    pub tokens: u64,
    pub first_step: usize,
    pub last_step: usize,
}

/// Exact Rust port of `config_510m.py:Curriculum` (`50% @ 1024 -> 30% @ 2048 -> 20% @ 4096`).
///
/// Optimizer steps are 1-based (`1..=steps`), matching Kora training and checkpointing contracts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Curriculum1K2K4K {
    pub steps: usize,
    pub batch_tokens: usize,
    pub contexts: [usize; 3],
    pub shares: [f64; 3],
}

impl Curriculum1K2K4K {
    /// Standard 1K -> 2K -> 4K (`50% / 30% / 20%`) curriculum with a custom `batch_tokens`.
    pub fn new(steps: usize, batch_tokens: usize) -> Result<Self, String> {
        Self::with_schedule(
            steps,
            batch_tokens,
            DEFAULT_CURRICULUM_CONTEXTS,
            DEFAULT_CURRICULUM_SHARES,
        )
    }

    /// Flagship 510M curriculum (`batch_tokens = 131_072`, `50% @ 1024 -> 30% @ 2048 -> 20% @ 4096`).
    pub fn default_510m(steps: usize) -> Result<Self, String> {
        Self::new(steps, DEFAULT_GLOBAL_BATCH_TOKENS)
    }

    /// Construct a validated three-phase curriculum with explicit contexts and fractional shares.
    pub fn with_schedule(
        steps: usize,
        batch_tokens: usize,
        contexts: [usize; 3],
        shares: [f64; 3],
    ) -> Result<Self, String> {
        if steps == 0 {
            return Err("curriculum requires steps >= 1".into());
        }
        if batch_tokens == 0 {
            return Err("curriculum requires batch_tokens >= 1".into());
        }
        for &t in &contexts {
            if t < 2 || !batch_tokens.is_multiple_of(t) {
                return Err(format!(
                    "context {t} must be >= 2 and evenly divide batch_tokens ({batch_tokens})"
                ));
            }
        }
        let mut sum = 0.0f64;
        for &p in &shares {
            if !p.is_finite() || p < 0.0 {
                return Err(format!("invalid negative or non-finite phase share {p}"));
            }
            sum += p;
        }
        if (sum - 1.0).abs() > 1e-9 {
            return Err(format!("phase shares must sum to 1.0, got {sum}"));
        }
        Ok(Self {
            steps,
            batch_tokens,
            contexts,
            shares,
        })
    }

    /// Exact inclusive upper step boundaries `(first, second, steps)` using banker's rounding
    /// (`round_ties_even`), matching Python's `round()` in `config_510m.py:Curriculum.boundaries`.
    pub fn boundaries(&self) -> (usize, usize, usize) {
        let s = self.steps as f64;
        let first = (s * self.shares[0]).round_ties_even().clamp(0.0, s) as usize;
        let second = (s * (self.shares[0] + self.shares[1]))
            .round_ties_even()
            .clamp(first as f64, s) as usize;
        (first, second, self.steps)
    }

    /// 0-based phase index (`0`, `1`, or `2`) for a 1-based optimizer `step`.
    pub fn phase_index(&self, step: usize) -> Result<usize, String> {
        if step < 1 || step > self.steps {
            return Err(format!(
                "step {step} outside curriculum range 1..={}",
                self.steps
            ));
        }
        let (first, second, _) = self.boundaries();
        Ok(usize::from(step > first) + usize::from(step > second))
    }

    /// Sequence length (`1024`, `2048`, or `4096`) for a 1-based optimizer `step`.
    pub fn context(&self, step: usize) -> Result<usize, String> {
        Ok(self.contexts[self.phase_index(step)?])
    }

    /// Global batch size (`batch_tokens / context`) for a 1-based optimizer `step`.
    pub fn batch_size(&self, step: usize) -> Result<usize, String> {
        let ctx = self.context(step)?;
        Ok(self.batch_tokens / ctx)
    }

    /// Active phase descriptor for a 1-based optimizer `step`.
    pub fn phase_for_step(&self, step: usize) -> Result<CurriculumPhase, String> {
        let idx = self.phase_index(step)?;
        Ok(self.phases()[idx])
    }

    /// All three phase descriptors matching `config_510m.py:Curriculum.phases()`.
    pub fn phases(&self) -> [CurriculumPhase; 3] {
        let (b0, b1, b2) = self.boundaries();
        let ends = [b0, b1, b2];
        let mut start = 0usize;
        let mut out = [CurriculumPhase {
            phase_idx: 0,
            context: 0,
            batch: 0,
            steps: 0,
            tokens: 0,
            first_step: 1,
            last_step: 0,
        }; 3];
        for i in 0..3 {
            let end = ends[i];
            let phase_steps = end.saturating_sub(start);
            let ctx = self.contexts[i];
            out[i] = CurriculumPhase {
                phase_idx: i,
                context: ctx,
                batch: self.batch_tokens / ctx,
                steps: phase_steps,
                tokens: (phase_steps as u64) * (self.batch_tokens as u64),
                first_step: start + 1,
                last_step: end,
            };
            start = end;
        }
        out
    }

    /// Total training tokens across all three phases.
    pub fn total_tokens(&self) -> u64 {
        (self.steps as u64) * (self.batch_tokens as u64)
    }
}

// ============================================================================
// 3. Unique1GiBDataset + Deterministic Resumable DatasetCursorState
// ============================================================================

/// Deterministic cursor checkpoint for packed or repeating token datasets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetCursorState {
    /// Packed round (lane base, offset in round, width), or legacy stream offsets.
    pub cursors: [usize; 3],
    /// Packed (lanes, context, layout tag), or legacy stream lengths.
    pub shard_idx: [usize; 3],
    /// Total rows emitted, including any padded rows.
    pub sched_pos: u64,
    /// Total valid target tokens yielded so far across all domains.
    pub tokens_seen: u64,
}

/// Alias matching concise checkpoint naming.
pub type CursorState = DatasetCursorState;

impl DatasetCursorState {
    pub const fn zero() -> Self {
        Self {
            cursors: [0, 0, 0],
            shard_idx: [0, 0, 0],
            sched_pos: 0,
            tokens_seen: 0,
        }
    }

    /// Canonical dependency-free JSON serialization.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"cursors\":[{},{},{}],\"shard_idx\":[{},{},{}],\"sched_pos\":{},\"tokens_seen\":{}}}",
            self.cursors[0],
            self.cursors[1],
            self.cursors[2],
            self.shard_idx[0],
            self.shard_idx[1],
            self.shard_idx[2],
            self.sched_pos,
            self.tokens_seen
        )
    }

    /// Parse a `DatasetCursorState` from JSON produced by `to_json()`.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let mut cursors: Option<[usize; 3]> = None;
        let mut shard_idx: Option<[usize; 3]> = None;
        let mut sched_pos: Option<u64> = None;
        let mut tokens_seen: Option<u64> = None;

        let parse_u_triple =
            |cur: &mut JsonCursor<'_>, field: &str| -> Result<[usize; 3], String> {
                let mut vals = Vec::with_capacity(3);
                cur.parse_array(|c| {
                    let v = c.parse_u64()?;
                    let u = usize::try_from(v)
                        .map_err(|_| format!("{field} element {v} overflows usize"))?;
                    vals.push(u);
                    Ok(())
                })?;
                if vals.len() != 3 {
                    return Err(format!("{field} expected 3 elements, got {}", vals.len()));
                }
                Ok([vals[0], vals[1], vals[2]])
            };

        let mut cursor = JsonCursor::new(json);
        cursor.parse_object(|key, cur| match key {
            "cursors" => {
                cursors = Some(parse_u_triple(cur, "cursors")?);
                Ok(())
            }
            "shard_idx" => {
                shard_idx = Some(parse_u_triple(cur, "shard_idx")?);
                Ok(())
            }
            "sched_pos" => {
                sched_pos = Some(cur.parse_u64()?);
                Ok(())
            }
            "tokens_seen" => {
                tokens_seen = Some(cur.parse_u64()?);
                Ok(())
            }
            _ => cur.skip_value(),
        })?;

        if cursor.peek().is_some() {
            return Err("trailing data after dataset cursor".into());
        }
        Ok(Self {
            cursors: cursors.ok_or("missing 'cursors' in DatasetCursorState JSON")?,
            shard_idx: shard_idx.ok_or("missing 'shard_idx' in DatasetCursorState JSON")?,
            sched_pos: sched_pos.ok_or("missing 'sched_pos' in DatasetCursorState JSON")?,
            tokens_seen: tokens_seen.ok_or("missing 'tokens_seen' in DatasetCursorState JSON")?,
        })
    }

    /// Compact 64-byte little-endian binary encoding (8 × `u64`).
    pub fn to_bytes(&self) -> [u8; 64] {
        let words: [u64; 8] = [
            self.cursors[0] as u64,
            self.cursors[1] as u64,
            self.cursors[2] as u64,
            self.shard_idx[0] as u64,
            self.shard_idx[1] as u64,
            self.shard_idx[2] as u64,
            self.sched_pos,
            self.tokens_seen,
        ];
        let mut out = [0u8; 64];
        for (i, &w) in words.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Decode a 64-byte little-endian binary representation produced by `to_bytes()`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != 64 {
            return Err(format!(
                "DatasetCursorState binary payload must be 64 bytes, got {}",
                bytes.len()
            ));
        }
        let read_u64 = |idx: usize| -> u64 {
            let o = idx * 8;
            u64::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
                bytes[o + 4],
                bytes[o + 5],
                bytes[o + 6],
                bytes[o + 7],
            ])
        };
        let to_usize = |v: u64| -> Result<usize, String> {
            usize::try_from(v).map_err(|_| format!("cursor value {v} overflows usize"))
        };
        Ok(Self {
            cursors: [
                to_usize(read_u64(0))?,
                to_usize(read_u64(1))?,
                to_usize(read_u64(2))?,
            ],
            shard_idx: [
                to_usize(read_u64(3))?,
                to_usize(read_u64(4))?,
                to_usize(read_u64(5))?,
            ],
            sched_pos: read_u64(6),
            tokens_seen: read_u64(7),
        })
    }

    /// Save cursor state JSON to disk (creating parent directories if needed).
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
        }
        fs::write(path, self.to_json())
            .map_err(|e| format!("failed writing cursor state {}: {e}", path.display()))
    }

    /// Load cursor state JSON from disk.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed reading cursor state {}: {e}", path.display()))?;
        Self::from_json(&text)
    }
}

/// Metadata for a single extension shard entry inside `manifest_1gib_unique.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestShardEntry {
    pub name: String,
    pub domain: String,
    pub level: usize,
    pub documents: u64,
    pub tokens: u64,
    pub bytes: u64,
}

/// Base 256 MiB domain statistics from `manifest_1gib_unique.json`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DomainStats {
    pub documents: u64,
    pub tokens: u64,
    pub bytes: u64,
}

/// Parsed `manifest_1gib_unique.json` header and shard inventory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UniqueManifestInfo {
    pub schema: String,
    pub vocab: usize,
    pub available_mib: usize,
    pub complete: bool,
    pub base_domains: [DomainStats; 3],
    pub remove_code_indices: Vec<usize>,
    pub replacement_bytes: u64,
    pub shards: Vec<ManifestShardEntry>,
}

fn domain_name_to_idx(name: &str) -> Result<usize, String> {
    match name {
        "en" => Ok(0),
        "cosmo" => Ok(1),
        "code" => Ok(2),
        other => Err(format!("unknown training domain '{other}'")),
    }
}

fn parse_domain_stats(cur: &mut JsonCursor<'_>) -> Result<DomainStats, String> {
    let mut stats = DomainStats::default();
    cur.parse_object(|k, c| match k {
        "documents" => {
            stats.documents = c.parse_u64()?;
            Ok(())
        }
        "tokens" => {
            stats.tokens = c.parse_u64()?;
            Ok(())
        }
        "bytes" => {
            stats.bytes = c.parse_u64()?;
            Ok(())
        }
        _ => c.skip_value(),
    })?;
    Ok(stats)
}

/// Parse `manifest_1gib_unique.json` without external JSON dependencies.
pub fn parse_unique_manifest(path: &Path) -> Result<UniqueManifestInfo, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed reading manifest {}: {e}", path.display()))?;
    parse_unique_manifest_str(&text)
}

/// Parse `manifest_1gib_unique.json` from an in-memory string.
pub fn parse_unique_manifest_str(json: &str) -> Result<UniqueManifestInfo, String> {
    let mut schema = String::new();
    let mut vocab = 0usize;
    let mut available_mib = 0usize;
    let mut complete = false;
    let mut base_domains = [DomainStats::default(); 3];
    let mut remove_code_indices = Vec::new();
    let mut replacement_bytes = 0u64;
    let mut shards = Vec::new();

    let mut cursor = JsonCursor::new(json);
    cursor.parse_object(|key, cur| match key {
        "schema" => {
            schema = cur.parse_string()?;
            Ok(())
        }
        "vocab" => {
            vocab = cur.parse_u64()? as usize;
            Ok(())
        }
        "available_mib" => {
            available_mib = cur.parse_u64()? as usize;
            Ok(())
        }
        "complete" => {
            complete = cur.parse_bool()?;
            Ok(())
        }
        "base" => cur.parse_object(|bk, c2| {
            if bk == "domains" {
                c2.parse_object(|dk, c3| {
                    let idx = domain_name_to_idx(dk)?;
                    base_domains[idx] = parse_domain_stats(c3)?;
                    Ok(())
                })
            } else {
                c2.skip_value()
            }
        }),
        "normalized_variant" => cur.parse_object(|nk, c2| match nk {
            "remove_code_indices" => c2.parse_array(|c3| {
                remove_code_indices.push(c3.parse_u64()? as usize);
                Ok(())
            }),
            "replacement_bytes" => {
                replacement_bytes = c2.parse_u64()?;
                Ok(())
            }
            _ => c2.skip_value(),
        }),
        "shards" => cur.parse_array(|c2| {
            let mut name = String::new();
            let mut domain = String::new();
            let mut level = 0usize;
            let mut documents = 0u64;
            let mut tokens = 0u64;
            let mut bytes = 0u64;
            c2.parse_object(|sk, c3| match sk {
                "name" => {
                    name = c3.parse_string()?;
                    Ok(())
                }
                "domain" => {
                    domain = c3.parse_string()?;
                    Ok(())
                }
                "level" => {
                    level = c3.parse_u64()? as usize;
                    Ok(())
                }
                "documents" => {
                    documents = c3.parse_u64()?;
                    Ok(())
                }
                "tokens" => {
                    tokens = c3.parse_u64()?;
                    Ok(())
                }
                "bytes" => {
                    bytes = c3.parse_u64()?;
                    Ok(())
                }
                _ => c3.skip_value(),
            })?;
            if name.is_empty() || domain.is_empty() {
                return Err("shard entry missing 'name' or 'domain'".into());
            }
            shards.push(ManifestShardEntry {
                name,
                domain,
                level,
                documents,
                tokens,
                bytes,
            });
            Ok(())
        }),
        _ => cur.skip_value(),
    })?;

    if schema != "kora-unique-extension-1" {
        return Err(format!(
            "unexpected unique manifest schema '{schema}', expected 'kora-unique-extension-1'"
        ));
    }

    Ok(UniqueManifestInfo {
        schema,
        vocab,
        available_mib,
        complete,
        base_domains,
        remove_code_indices,
        replacement_bytes,
        shards,
    })
}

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

/// CPython's integer-seeded MT19937 and getrandbits-based shuffle. A generic
/// uniform range sampler would consume a different number of generator draws.
struct ArenaRandom {
    state: [u32; 624],
    index: usize,
}

impl ArenaRandom {
    fn new(seed: u64) -> Self {
        let key = [seed as u32, (seed >> 32) as u32];
        let key_len = if key[1] == 0 { 1 } else { 2 };
        let mut state = [0u32; 624];
        state[0] = 19650218;
        for i in 1..624 {
            let prev = state[i - 1];
            state[i] = (prev ^ (prev >> 30))
                .wrapping_mul(1812433253)
                .wrapping_add(i as u32);
        }
        let mut i = 1;
        for j in 0..624 {
            let prev = state[i - 1];
            let k = j % key_len;
            state[i] = (state[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1664525))
                .wrapping_add(key[k])
                .wrapping_add(k as u32);
            i += 1;
            if i == 624 {
                state[0] = state[623];
                i = 1;
            }
        }
        for _ in 0..623 {
            let prev = state[i - 1];
            state[i] =
                (state[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i == 624 {
                state[0] = state[623];
                i = 1;
            }
        }
        state[0] = 1 << 31;
        Self { state, index: 624 }
    }

    fn next_word(&mut self) -> u32 {
        if self.index == 624 {
            for i in 0..624 {
                let y = (self.state[i] & 0x80000000) | (self.state[(i + 1) % 624] & 0x7fffffff);
                self.state[i] = self.state[(i + 397) % 624]
                    ^ (y >> 1)
                    ^ if y & 1 != 0 { 0x9908b0df } else { 0 };
            }
            self.index = 0;
        }
        let mut v = self.state[self.index];
        self.index += 1;
        v ^= v >> 11;
        v ^= (v << 7) & 0x9d2c5680;
        v ^= (v << 15) & 0xefc60000;
        v ^ (v >> 18)
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        assert!(values.len() <= u32::MAX as usize);
        for n in (2..=values.len()).rev() {
            let shift = (n as u32).leading_zeros();
            loop {
                let j = (self.next_word() >> shift) as usize;
                if j < n {
                    values.swap(n - 1, j);
                    break;
                }
            }
        }
    }
}

struct Shard {
    name: String,
    domain: usize,
    bytes: u64,
    tokens: Vec<u16>,
    offsets: Vec<usize>,
}

impl Shard {
    fn load(dir: &Path, name: &str, domain: usize, stats: DomainStats) -> Result<Self, String> {
        let tokens = read_u16_file(&dir.join(format!("{name}.u16")))?;
        if tokens.is_empty()
            || tokens.len() as u64 != stats.tokens
            || tokens.iter().any(|&v| v >= BOS_ID)
        {
            return Err(format!(
                "{name}: invalid target ID or token count (expected {})",
                stats.tokens
            ));
        }
        let offsets = read_offsets(&dir.join(format!("{name}.u64")), tokens.len(), true)?
            .expect("required offsets");
        if (offsets.len() - 1) as u64 != stats.documents {
            return Err(format!("{name}: document count differs from manifest"));
        }
        Ok(Self {
            name: name.into(),
            domain,
            bytes: stats.bytes,
            tokens,
            offsets,
        })
    }

    fn remove_documents(&mut self, indices: &[usize], bytes: u64) -> Result<(), String> {
        let mut indices = indices.to_vec();
        indices.sort_unstable();
        if indices.windows(2).any(|p| p[0] == p[1])
            || indices.last().is_some_and(|&i| i >= self.offsets.len() - 1)
        {
            return Err("invalid normalized code removal indices".into());
        }
        for i in indices.into_iter().rev() {
            let start = self.offsets[i];
            let end = self.offsets.remove(i + 1);
            self.tokens.drain(start..end);
            for offset in &mut self.offsets[i + 1..] {
                *offset -= end - start;
            }
        }
        self.bytes = self
            .bytes
            .checked_sub(bytes)
            .ok_or("invalid replacement_bytes")?;
        Ok(())
    }

    fn document(&self, i: usize) -> &[u16] {
        &self.tokens[self.offsets[i]..self.offsets[i + 1]]
    }
}

#[derive(Default)]
struct Lane {
    // (target offset in this lane, shard index, document index)
    docs: Vec<(usize, usize, usize)>,
    len: usize,
}

impl Lane {
    fn append(
        &self,
        shards: &[Shard],
        mut pos: usize,
        count: usize,
        bos: u16,
        x: &mut Vec<u32>,
        y: &mut Vec<u32>,
    ) {
        debug_assert!(count <= self.len.saturating_sub(pos));
        let end = pos + count;
        if count > 0 {
            let mut i = self.docs.partition_point(|&(start, _, _)| start <= pos) - 1;
            while pos < end {
                let (start, shard, doc) = self.docs[i];
                let tokens = shards[shard].document(doc);
                let offset = pos - start;
                let take = (tokens.len() - offset).min(end - pos);
                append_document(tokens, offset, take, bos.into(), x, y);
                pos += take;
                i += 1;
            }
        }
    }
}

/// A compact index into the single resident copy of the u16 source. No full x/y
/// arrays are materialized. Lexicographic heap order breaks ties by lane number.
struct PackedSchedule {
    lanes: Vec<Lane>,
    context: usize,
    seed: u64,
    max_len: usize,
    tag: usize,
    fingerprint: std::sync::OnceLock<String>,
}

impl PackedSchedule {
    fn new(shards: &[Shard], batch: usize, context: usize, seed: u64, bos: u16) -> Self {
        use std::{cmp::Reverse, collections::BinaryHeap};
        let mut docs = Vec::new();
        // Python iterates streams in en, cosmo, code order, then manifest order.
        for domain in 0..3 {
            for (s, shard) in shards
                .iter()
                .enumerate()
                .filter(|(_, s)| s.domain == domain)
            {
                docs.extend((0..shard.offsets.len() - 1).map(|d| (s, d)));
            }
        }
        ArenaRandom::new(seed).shuffle(&mut docs);
        let mut lanes: Vec<Lane> = (0..batch).map(|_| Lane::default()).collect();
        let mut queue: BinaryHeap<_> = (0..batch).map(|i| Reverse((0, i))).collect();
        // A cheap structural checkpoint tag. The full payload SHA is opt-in.
        let mut tag = 0xcbf29ce484222325u64 ^ seed ^ u64::from(bos);
        for (s, d) in docs {
            let Reverse((start, lane)) = queue.pop().unwrap();
            let len = shards[s].document(d).len();
            lanes[lane].docs.push((start, s, d));
            lanes[lane].len = start + len;
            queue.push(Reverse((start + len, lane)));
            for v in [s, d, len] {
                tag = (tag ^ v as u64).wrapping_mul(0x100000001b3);
            }
        }
        let max_len = lanes.iter().map(|l| l.len).max().unwrap();
        Self {
            lanes,
            context,
            seed,
            max_len,
            tag: tag as usize,
            fingerprint: Default::default(),
        }
    }

    fn steps(&self) -> usize {
        self.max_len.div_ceil(self.context)
    }

    // Keep offsets in physical lane coordinates. Only skip whole spent groups
    // using the optimizer's row count, independently of microbatch boundaries.
    fn skip_spent_groups(
        &self,
        base: usize,
        mut offset: usize,
        width: usize,
        rows: usize,
    ) -> usize {
        if !offset.is_multiple_of(width) {
            return offset;
        }
        for group in self.lanes[offset / width..].chunks(rows) {
            if group.iter().any(|lane| lane.len > base) {
                break;
            }
            offset += group.len() * width;
        }
        offset
    }

    // Shared by epoch planning and the reader. A context transition can land
    // inside a round. Finish it at the old width without joining unrelated lanes.
    fn next_row(
        &self,
        cursor: &mut DatasetCursorState,
        seq_len: usize,
        global_batch_tokens: usize,
        total_tokens: u64,
    ) -> Option<(&Lane, usize, usize)> {
        let [base, offset, width] = &mut cursor.cursors;
        let rows = global_batch_tokens / seq_len;
        while *base < self.max_len {
            if *offset == 0 {
                *width = seq_len;
            }
            // Group boundaries follow emitted rows. A 12-row global batch,
            // for example, can cross the end of the 32 physical lanes.
            if *width <= seq_len
                && global_batch_tokens.is_multiple_of(seq_len)
                && cursor.sched_pos.is_multiple_of(rows as u64)
            {
                *offset = self.skip_spent_groups(*base, *offset, *width, rows);
            }
            if *offset == self.lanes.len() * *width {
                *base += *width;
                *offset = 0;
                continue;
            }
            let lane = &self.lanes[*offset / *width];
            let col = *offset % *width;
            let pos = *base + col;
            let take = seq_len.min(*width - col);
            let valid = take.min(lane.len.saturating_sub(pos));
            cursor.tokens_seen += valid as u64;
            cursor.sched_pos += 1;
            *offset += take;
            if *offset == self.lanes.len() * *width
                || (cursor.tokens_seen == total_tokens
                    && (*width > self.context
                        || global_batch_tokens != self.lanes.len() * self.context))
            {
                *base += *width;
                *offset = 0;
            }
            return Some((lane, pos, valid));
        }
        None
    }

    // Hash exactly the little-endian, lane-major untransposed x and y arrays
    // of v11_data.PackedSchedule, including their BOS-filled tails.
    fn fingerprint(&self, shards: &[Shard], bos: u16) -> String {
        self.fingerprint
            .get_or_init(|| {
                let mut sha = Sha256::new();
                let shape = format!(
                    "({}, {}, {}, {})",
                    self.lanes.len(),
                    self.context,
                    self.seed,
                    self.steps()
                );
                sha.update(shape.as_bytes());
                let mut buf = Vec::with_capacity(65536);
                for input in [true, false] {
                    for lane in &self.lanes {
                        for &(_, s, d) in &lane.docs {
                            let doc = shards[s].document(d);
                            let ids = if input {
                                buf.extend_from_slice(&bos.to_le_bytes());
                                &doc[..doc.len() - 1]
                            } else {
                                doc
                            };
                            buf.extend(ids.iter().flat_map(|id| id.to_le_bytes()));
                            if buf.len() >= 65536 {
                                sha.update(&buf);
                                buf.clear();
                            }
                        }
                        for _ in lane.len..self.steps() * self.context {
                            buf.extend_from_slice(&bos.to_le_bytes());
                            if buf.len() >= 65536 {
                                sha.update(&buf);
                                buf.clear();
                            }
                        }
                    }
                }
                sha.update(&buf);
                sha.finalize().iter().map(|b| format!("{b:02x}")).collect()
            })
            .clone()
    }
}

const ARENA_SEED: u64 = 4829;
const ARENA_BATCH: usize = 32;
const ARENA_CONTEXT: usize = 1024;

/// A single shuffled pass through the selected view. The corpus already has
/// the desired byte mix. No per-domain sampling or wraparound is needed.
pub struct Unique1GiBDataset {
    shards: Vec<Shard>,
    schedule: std::sync::OnceLock<PackedSchedule>,
    global_batch_tokens: Option<usize>,
    cursor: DatasetCursorState,
    bos_id: u16,
    domain_tokens: [u64; 3],
    domain_bytes: [u64; 3],
    bytes_per_token: f64,
    name: String,
}

impl Unique1GiBDataset {
    fn new(shards: Vec<Shard>, bos_id: u16, label: &str) -> Self {
        let mut domain_tokens = [0; 3];
        let mut domain_bytes = [0; 3];
        for s in &shards {
            domain_tokens[s.domain] += s.tokens.len() as u64;
            domain_bytes[s.domain] += s.bytes;
        }
        let total_tokens: u64 = domain_tokens.iter().sum();
        let name = format!(
            "{label} ({} shards, {:.2}M tokens)",
            shards.len(),
            total_tokens as f64 / 1e6
        );
        Self {
            shards,
            schedule: Default::default(),
            global_batch_tokens: None,
            cursor: DatasetCursorState::zero(),
            bos_id,
            domain_tokens,
            domain_bytes,
            name,
            bytes_per_token: domain_bytes.iter().sum::<u64>() as f64 / total_tokens as f64,
        }
    }

    /// The Arena global batch is 32 lanes. Smaller microbatches consume the
    /// same rows, e.g. two calls with batch=16 reproduce one Arena step.
    pub fn open(
        base_cache_dir: &Path,
        manifest_path: &Path,
        target_mib: usize,
        normalized: bool,
    ) -> Result<Self, String> {
        Self::open_seeded(
            base_cache_dir,
            manifest_path,
            target_mib,
            normalized,
            ARENA_SEED,
        )
    }

    pub(crate) fn open_seeded(
        base_cache_dir: &Path,
        manifest_path: &Path,
        target_mib: usize,
        normalized: bool,
        seed: u64,
    ) -> Result<Self, String> {
        if !matches!(target_mib, 256 | 512 | 1024) {
            return Err(format!(
                "target_mib must be 256, 512, or 1024; got {target_mib}"
            ));
        }
        let manifest = parse_unique_manifest(manifest_path)?;
        if manifest.vocab != BOS_ID as usize
            || (target_mib > 256 && target_mib > manifest.available_mib)
        {
            return Err(format!(
                "incompatible vocabulary or unavailable {target_mib} MiB view"
            ));
        }
        // The 256 MiB view is always the original generation, with no level-0 repair.
        let normalize = normalized && target_mib > 256;
        let mut shards = Vec::new();
        for (dom, stem) in ["train_en", "train_cosmo", "train_code"]
            .into_iter()
            .enumerate()
        {
            let mut shard = Shard::load(base_cache_dir, stem, dom, manifest.base_domains[dom])?;
            if normalize && dom == 2 && !manifest.remove_code_indices.is_empty() {
                shard
                    .remove_documents(&manifest.remove_code_indices, manifest.replacement_bytes)?;
            }
            shards.push(shard);
        }
        if target_mib > 256 {
            let ext = manifest_path.parent().ok_or("missing manifest directory")?;
            for s in &manifest.shards {
                if s.level > target_mib || (!normalize && s.level == 0) {
                    continue;
                }
                if Path::new(&s.name).file_name() != Some(s.name.as_ref())
                    || shards.iter().any(|prev| prev.name == s.name)
                {
                    return Err(format!("invalid or duplicate shard name: {}", s.name));
                }
                let stats = DomainStats {
                    documents: s.documents,
                    tokens: s.tokens,
                    bytes: s.bytes,
                };
                shards.push(Shard::load(
                    ext,
                    &s.name,
                    domain_name_to_idx(&s.domain)?,
                    stats,
                )?);
            }
        }
        let ds = Self::new(shards, BOS_ID, &format!("unique_{target_mib}mib"));
        let size = (target_mib as u64) << 20;
        // Largest-remainder byte goals for the three supported generations.
        let goals = [size * 45, size * 30, size * 25].map(|v| (v + 50) / 100);
        if ds.domain_bytes != goals {
            return Err(format!(
                "incomplete or unbalanced {target_mib} MiB view: {:?}",
                ds.domain_bytes
            ));
        }
        ds.with_schedule(ARENA_BATCH, ARENA_CONTEXT, seed)
    }

    /// Open the normalized one-pass Arena view with seed 4829.
    pub fn open_default_1gib() -> Result<Self, String> {
        Self::open(
            &default_cache_dir(),
            &default_unique_manifest_path(),
            1024,
            true,
        )
    }

    /// Each in-memory shard is one document. By default the first batch sets
    /// the geometry. Use with_schedule to specify a global batch explicitly.
    pub fn from_in_memory_shards(
        domain_shards: [Vec<Vec<u16>>; 3],
        bos_id: u16,
        bytes_per_token: f64,
    ) -> Result<Self, String> {
        let mut shards = Vec::new();
        for (domain, parts) in domain_shards.into_iter().enumerate() {
            if parts.is_empty() {
                return Err(format!("domain {domain} has zero shards"));
            }
            for (idx, tokens) in parts.into_iter().enumerate() {
                if tokens.is_empty() || tokens.contains(&bos_id) {
                    return Err(format!(
                        "domain {domain} shard {idx}: empty document or embedded BOS"
                    ));
                }
                shards.push(Shard {
                    name: format!("mem_d{domain}_s{idx}"),
                    domain,
                    bytes: (tokens.len() as f64 * bytes_per_token).round() as u64,
                    offsets: vec![0, tokens.len()],
                    tokens,
                });
            }
        }
        let mut ds = Self::new(shards, bos_id, "in_memory_3dom");
        ds.bytes_per_token = bytes_per_token;
        Ok(ds)
    }

    /// Start a fresh epoch with Python-compatible shuffle and packing parameters.
    pub fn with_schedule(
        mut self,
        batch: usize,
        context: usize,
        seed: u64,
    ) -> Result<Self, String> {
        if batch == 0 || context == 0 || batch.checked_mul(context).is_none() {
            return Err("invalid schedule batch or context".into());
        }
        self.schedule = PackedSchedule::new(&self.shards, batch, context, seed, self.bos_id).into();
        self.global_batch_tokens = None;
        self.reset();
        Ok(self)
    }

    fn schedule(&self) -> &PackedSchedule {
        self.schedule.get_or_init(|| {
            PackedSchedule::new(
                &self.shards,
                ARENA_BATCH.min(self.shards.len()),
                ARENA_CONTEXT,
                ARENA_SEED,
                self.bos_id,
            )
        })
    }

    /// SHA-256 of the Python PackedSchedule (one epoch, before ExposureSchedule wrapping).
    /// Querying geometry before the first in-memory batch selects the Arena defaults,
    /// capped at one lane per document. The digest is computed once on demand.
    pub fn schedule_fingerprint(&self) -> String {
        self.schedule().fingerprint(&self.shards, self.bos_id)
    }

    /// Number of global steps at the configured batch and context.
    pub fn epoch_steps(&self) -> usize {
        self.schedule().steps()
    }

    /// Configure the optimizer budget separately from the packed lane geometry.
    /// Without an override, split microbatches reproduce the original Arena round.
    pub fn set_global_batch_tokens(&mut self, tokens: usize) {
        assert!(tokens > 0, "global batch must contain tokens");
        self.global_batch_tokens = Some(tokens);
    }

    /// Count nonempty updates from a fresh cursor without reading any tokens.
    /// The hint fixes both phase boundaries. Continue the final 4K phase to
    /// exhaustion even when the fixed-1K epoch length would cut it short.
    /// Set the same budget with set_global_batch_tokens before reading split
    /// microbatches if it differs from the original packed batch size.
    pub fn curriculum_epoch_steps(
        &self,
        curriculum_steps_hint: usize,
        global_batch_tokens: usize,
    ) -> usize {
        let curriculum = Curriculum1K2K4K::new(curriculum_steps_hint, global_batch_tokens)
            .expect("invalid curriculum");
        let (first, second, _) = curriculum.boundaries();
        let plan = self.schedule();
        let total = self.total_tokens();
        let mut cursor = DatasetCursorState::zero();
        let mut steps = 0;
        while cursor.tokens_seen < total {
            let phase = usize::from(steps >= first) + usize::from(steps >= second);
            let seq = curriculum.contexts[phase];
            let before = cursor.tokens_seen;
            for _ in 0..global_batch_tokens / seq {
                if plan
                    .next_row(&mut cursor, seq, global_batch_tokens, total)
                    .is_none()
                {
                    break;
                }
            }
            steps += usize::from(cursor.tokens_seen > before);
        }
        steps
    }

    /// Fixed-context completion is a full round boundary. In the normalized
    /// epoch only lane 13 has targets in the final round, so a second
    /// microbatch of 16 rows must still return its masks before EOF.
    pub fn epoch_complete(&self) -> bool {
        self.schedule
            .get()
            .is_some_and(|p| self.cursor.cursors[0] >= p.max_len)
    }

    pub fn state(&self) -> DatasetCursorState {
        self.cursor.clone()
    }

    /// Restore a packed cursor, rejecting incompatible geometry, seed or token
    /// counts. The old cycling sampler has no exact mapping to a shuffled epoch.
    pub fn restore(&mut self, state: &DatasetCursorState) -> Result<(), String> {
        if *state == DatasetCursorState::zero() {
            self.reset();
            return Ok(());
        }
        let [batch, context, tag] = state.shard_idx;
        let [base, offset, width] = state.cursors;
        let span = batch.checked_mul(width).ok_or("invalid cursor span")?;
        if batch == 0
            || context == 0
            || span == 0
            || offset >= span
            || batch.checked_mul(context).is_none()
            || base.checked_add(width).is_none()
            || state.sched_pos == 0
            || state.tokens_seen > self.total_tokens()
        {
            return Err("invalid or legacy unique cursor".into());
        }
        let mut restored = None;
        let plan = if let Some(plan) = self.schedule.get() {
            plan
        } else {
            // The first batch normally infers the lane count. Querying the
            // schedule before that batch can instead select the default geometry.
            let default_geometry =
                batch == ARENA_BATCH.min(self.shards.len()) && context == ARENA_CONTEXT;
            if !default_geometry && batch as u64 > state.sched_pos {
                return Err("invalid inferred lane count".into());
            }
            restored.insert(PackedSchedule::new(
                &self.shards,
                batch,
                context,
                ARENA_SEED,
                self.bos_id,
            ))
        };
        if batch != plan.lanes.len() || context != plan.context || tag != plan.tag {
            return Err("cursor does not match packed schedule".into());
        }
        let seen: u64 = plan
            .lanes
            .iter()
            .enumerate()
            .map(|(i, lane)| {
                let consumed = base + offset.saturating_sub(i * width).min(width);
                consumed.min(lane.len) as u64
            })
            .sum();
        if seen != state.tokens_seen
            || (base >= plan.max_len && (offset != 0 || base - plan.max_len >= width))
        {
            return Err("inconsistent packed cursor token count".into());
        }
        if let Some(restored) = restored {
            self.schedule = restored.into();
        }
        self.cursor = state.clone();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.cursor = DatasetCursorState::zero();
    }

    /// Returns None at epoch end. A partial batch is right-padded with BOS
    /// in both arrays, which DocumentLayout excludes from the training loss.
    pub fn try_next_batch(
        &mut self,
        batch: usize,
        seq_len: usize,
        device: &Device,
    ) -> Option<BatchData> {
        let (x, y) = self.next_cpu_rows(batch, seq_len)?;
        Some(BatchData::from_cpu(x, y, batch, seq_len, device))
    }

    fn next_cpu_rows(&mut self, batch: usize, seq_len: usize) -> Option<(Vec<u32>, Vec<u32>)> {
        assert!(batch > 0 && seq_len > 0);
        if self.epoch_complete() {
            return None;
        }
        let total_tokens = self.total_tokens();
        let n = batch.checked_mul(seq_len).expect("batch size overflow");
        let plan = self.schedule.get_or_init(|| {
            PackedSchedule::new(&self.shards, batch, seq_len, ARENA_SEED, self.bos_id)
        });
        let lanes = plan.lanes.len();
        let global = self.global_batch_tokens.unwrap_or(lanes * plan.context);
        let next_sched_pos = self.cursor.sched_pos + batch as u64;
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for row in 0..batch {
            let Some((lane, pos, valid)) =
                plan.next_row(&mut self.cursor, seq_len, global, total_tokens)
            else {
                break;
            };
            lane.append(&self.shards, pos, valid, self.bos_id, &mut x, &mut y);
            x.resize((row + 1) * seq_len, self.bos_id.into());
            y.resize((row + 1) * seq_len, self.bos_id.into());
        }
        self.cursor.shard_idx = [lanes, plan.context, plan.tag];
        if y.is_empty() {
            return None;
        }
        self.cursor.sched_pos = next_sched_pos;
        x.resize(n, self.bos_id.into());
        y.resize(n, self.bos_id.into());
        Some((x, y))
    }

    /// Fixed-budget training entry point. Use try_next_batch for an open-ended
    /// loop, or explicitly reset before starting a new pass.
    pub fn next_batch(&mut self, batch: usize, seq_len: usize, device: &Device) -> BatchData {
        self.try_next_batch(batch, seq_len, device)
            .expect("unique epoch exhausted; call reset() or choose a new schedule")
    }

    pub fn shard_counts(&self) -> [usize; 3] {
        std::array::from_fn(|d| self.shards.iter().filter(|s| s.domain == d).count())
    }

    pub fn domain_tokens(&self) -> [u64; 3] {
        self.domain_tokens
    }
    pub fn domain_bytes(&self) -> [u64; 3] {
        self.domain_bytes
    }
    pub fn total_tokens(&self) -> u64 {
        self.domain_tokens.iter().sum()
    }
    pub fn total_bytes(&self) -> u64 {
        self.domain_bytes.iter().sum()
    }
    pub fn bytes_per_token(&self) -> f64 {
        self.bytes_per_token
    }
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn expected_shard_inventory(&self) -> [Vec<(String, u64, u64)>; 3] {
        std::array::from_fn(|d| {
            self.shards
                .iter()
                .filter(|s| s.domain == d)
                .map(|s| (s.name.clone(), s.tokens.len() as u64, s.bytes))
                .collect()
        })
    }
}

// ============================================================================
// 4. HeldoutEval4Domain — Exact Per-Token Byte-Normalized 4-Domain Evaluator
// ============================================================================

/// Preloaded held-out token stream and document boundaries for a single domain.
#[derive(Clone, Debug)]
pub struct HeldoutDomain {
    pub name: String,
    pub tokens: Vec<u16>,
    /// Document end offsets of length `n_docs + 1` (`[0, end_0, ..., tokens.len()]`).
    pub offsets: Vec<usize>,
    /// True if each document already starts with `bos_id` (e.g., 510M `[BOS, ..., EOS]` shards).
    pub already_bos_framed: bool,
}

impl HeldoutDomain {
    /// Load `<stem>.u16` (and companion `<stem>.u64` if present) from `dir`.
    pub fn load_u16(
        dir: &Path,
        stem: &str,
        domain_name: &str,
        bos_id: u32,
    ) -> Result<Self, String> {
        let u16_path = dir.join(format!("{stem}.u16"));
        let tokens = read_u16_file(&u16_path)?;
        let bounds = read_offsets(&dir.join(format!("{stem}.u64")), tokens.len(), false)?;
        let offsets = bounds.unwrap_or_else(|| {
            let mut offsets = vec![0];
            offsets.extend(
                tokens
                    .iter()
                    .enumerate()
                    .skip(1)
                    .filter_map(|(i, &v)| (u32::from(v & 0x7fff) == bos_id).then_some(i)),
            );
            if !tokens.is_empty() {
                offsets.push(tokens.len());
            }
            offsets
        });
        let already_bos_framed = !tokens.is_empty()
            && offsets
                .windows(2)
                .all(|p| u32::from(tokens[p[0]] & 0x7fff) == bos_id);
        Ok(Self {
            name: domain_name.to_string(),
            tokens,
            offsets,
            already_bos_framed,
        })
    }

    /// Build an in-memory `HeldoutDomain` from raw (unframed) documents.
    pub fn from_documents(domain_name: &str, docs: &[Vec<u16>]) -> Result<Self, String> {
        let mut tokens = Vec::new();
        let mut offsets = vec![0usize];
        for d in docs {
            if d.is_empty() {
                return Err(format!("empty document in held-out domain {domain_name}"));
            }
            tokens.extend_from_slice(d);
            offsets.push(tokens.len());
        }
        Ok(Self {
            name: domain_name.to_string(),
            tokens,
            offsets,
            already_bos_framed: false,
        })
    }

    pub fn num_documents(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn num_tokens(&self) -> usize {
        self.tokens.len()
    }
}

/// Sampling contracts for held-out evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvalPackingMode {
    /// Production stream windows, with padding only at the end.
    #[default]
    ContiguousWindows,
    /// Length-sorted, isolated document segments from v11_eval.score_documents.
    ArenaNatural,
    /// Evenly spaced document prefixes from v11_eval.ValidationProbe.
    ArenaProbe,
}

fn sum_nll(log_probs: &[f32]) -> f64 {
    log_probs.iter().map(|&lp| -f64::from(lp)).sum()
}

/// One packed evaluation row with exact target counts and UTF-8 bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalWindow {
    pub x_cpu: Vec<u32>,
    pub y_cpu: Vec<u32>,
    pub valid_count: usize,
    pub byte_count: u64,
}

/// Exact per-domain held-out evaluation metrics.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainEvalMetrics {
    pub domain: String,
    pub windows: usize,
    pub valid_tokens: u64,
    pub total_bytes: u64,
    pub total_nll: f64,
    pub total_base_nll: f64,
    pub mean_nll: f64,
    pub mean_base_nll: f64,
    pub bpb: f64,
    pub base_bpb: f64,
}

/// Full 4-domain held-out evaluation report (`en`, `cosmo`, `code`, `wiki`).
#[derive(Clone, Debug, PartialEq)]
pub struct EvalReport {
    pub seq_len: usize,
    pub en: DomainEvalMetrics,
    pub cosmo: DomainEvalMetrics,
    pub code: DomainEvalMetrics,
    pub wiki: DomainEvalMetrics,
    /// Weighted in-domain Mix BPB: `0.45 * en.bpb + 0.30 * cosmo.bpb + 0.25 * code.bpb`.
    pub mix_bpb: f64,
    /// In-domain total NLL divided by ln(2) and the actual bytes of en + cosmo + code.
    pub production_byte_weighted_bpb: f64,
    /// Weighted in-domain base-only BPB (without CopyDoc pointer mixture).
    pub mix_base_bpb: f64,
    /// Weighted in-domain mean NLL: `0.45 * en.mean_nll + 0.30 * cosmo.mean_nll + 0.25 * code.mean_nll`.
    pub mix_nll: f64,
    /// Out-of-distribution Wiki BPB (`wiki.bpb`).
    pub ood_wiki_bpb: f64,
    /// Out-of-distribution Wiki base-only BPB (`wiki.base_bpb`).
    pub ood_wiki_base_bpb: f64,
    /// CopyDoc BPB improvement on weighted mix (`mix_base_bpb - mix_bpb`; positive means lower BPB).
    pub copy_gain_mix_bpb: f64,
    /// CopyDoc BPB improvement on OOD Wiki (`ood_wiki_base_bpb - ood_wiki_bpb`).
    pub copy_gain_wiki_bpb: f64,
}

impl EvalReport {
    /// Concise single-line English metric summary suitable for training logs.
    pub fn format_summary(&self) -> String {
        format!(
            "eval[T={}] mix_bpb={:.4} (en={:.4} cosmo={:.4} code={:.4}) | production_byte_weighted_bpb={:.4} | ood_wiki_bpb={:.4} | mix_nll={:.4} | copy_gain_mix={:+.4} copy_gain_wiki={:+.4}",
            self.seq_len,
            self.mix_bpb,
            self.en.bpb,
            self.cosmo.bpb,
            self.code.bpb,
            self.production_byte_weighted_bpb,
            self.ood_wiki_bpb,
            self.mix_nll,
            self.copy_gain_mix_bpb,
            self.copy_gain_wiki_bpb,
        )
    }
}

impl fmt::Display for EvalReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_summary())
    }
}

/// Exact 4-domain held-out evaluator (`val_en`, `val_cosmo`, `val_code`, `val_wiki`)
/// using per-token UTF-8 byte lengths parsed from `tokenizer.json`.
pub struct HeldoutEval4Domain {
    domains: [HeldoutDomain; 4],
    byte_lengths: Vec<u32>,
    bos_id: u32,
}

impl HeldoutEval4Domain {
    /// Load the frozen 4-domain held-out set and `tokenizer.json` from `local_cache_v7`
    /// (`VOCAB_SIZE = 16385`, `special_count = 0`, `BOS_ID = 16384`).
    pub fn load_local_cache_v7(cache_dir: &Path) -> Result<Self, String> {
        Self::load(
            cache_dir,
            &cache_dir.join("tokenizer.json"),
            VOCAB_SIZE,
            0,
            BOS_ID as u32,
        )
    }

    /// Load all 4 held-out domains (`val_en.u16`, `val_cosmo.u16`, `val_code.u16`, `val_wiki.u16`)
    /// and exact per-token byte lengths from `tokenizer_path`.
    pub fn load(
        cache_dir: &Path,
        tokenizer_path: &Path,
        vocab: usize,
        special_count: usize,
        bos_id: u32,
    ) -> Result<Self, String> {
        let byte_lengths = parse_tokenizer_byte_lengths(tokenizer_path, vocab, special_count)?;
        let en = HeldoutDomain::load_u16(cache_dir, "val_en", "en", bos_id)?;
        let cosmo = HeldoutDomain::load_u16(cache_dir, "val_cosmo", "cosmo", bos_id)?;
        let code = HeldoutDomain::load_u16(cache_dir, "val_code", "code", bos_id)?;
        let wiki = HeldoutDomain::load_u16(cache_dir, "val_wiki", "wiki", bos_id)?;
        Self::from_parts(en, cosmo, code, wiki, byte_lengths, bos_id)
    }

    /// Build a `HeldoutEval4Domain` directly from preloaded domains and byte-length table.
    pub fn from_parts(
        en: HeldoutDomain,
        cosmo: HeldoutDomain,
        code: HeldoutDomain,
        wiki: HeldoutDomain,
        byte_lengths: Vec<u32>,
        bos_id: u32,
    ) -> Result<Self, String> {
        if byte_lengths.is_empty() {
            return Err("byte_lengths table must be non-empty".into());
        }
        let domains = [en, cosmo, code, wiki];
        for domain in &domains {
            if domain.tokens.is_empty() {
                return Err(format!("empty held-out domain {}", domain.name));
            }
            if domain.offsets.first() != Some(&0)
                || domain.offsets.last() != Some(&domain.tokens.len())
                || domain.offsets.windows(2).any(|p| p[0] >= p[1])
            {
                return Err(format!(
                    "invalid held-out document offsets for {}",
                    domain.name
                ));
            }
        }
        Ok(Self {
            domains,
            byte_lengths,
            bos_id,
        })
    }

    pub fn byte_lengths(&self) -> &[u32] {
        &self.byte_lengths
    }

    pub fn bos_id(&self) -> u32 {
        self.bos_id
    }

    pub fn domain(&self, idx: usize) -> &HeldoutDomain {
        &self.domains[idx]
    }

    /// Production packing. Zero selects every window, including the final tail.
    pub fn build_domain_windows(
        &self,
        domain_idx: usize,
        seq_len: usize,
        windows_limit: usize,
    ) -> Vec<EvalWindow> {
        self.build_domain_windows_with_mode(
            domain_idx,
            seq_len,
            windows_limit,
            EvalPackingMode::ContiguousWindows,
        )
    }

    /// Inspect individual samples without a model. Natural segments use batch
    /// size one here. Evaluation groups them by length at the requested batch.
    pub fn build_domain_windows_with_mode(
        &self,
        domain_idx: usize,
        seq_len: usize,
        windows_limit: usize,
        mode: EvalPackingMode,
    ) -> Vec<EvalWindow> {
        self.domain_batches(domain_idx, seq_len, windows_limit, 1, mode)
            .into_iter()
            .flatten()
            .collect()
    }

    fn window(&self, mut x: Vec<u32>, mut y: Vec<u32>, width: usize, pad_x: u32) -> EvalWindow {
        let mut valid_count = 0;
        let mut byte_count = 0;
        // A 510M label can carry a high-bit ignore flag. Its token remains a
        // legal next input, whereas special and masked targets carry no bytes.
        for (xi, yi) in x.iter_mut().zip(&mut y) {
            *xi &= 0x7fff;
            let bytes = self.byte_lengths.get(*yi as usize).copied().unwrap_or(0);
            if *yi == self.bos_id || *yi >= 0x8000 || bytes == 0 {
                *yi = self.bos_id;
            } else {
                valid_count += 1;
                byte_count += u64::from(bytes);
            }
        }
        x.resize(width, pad_x);
        y.resize(width, self.bos_id);
        EvalWindow {
            x_cpu: x,
            y_cpu: y,
            valid_count,
            byte_count,
        }
    }

    fn domain_batches(
        &self,
        domain_idx: usize,
        context: usize,
        limit: usize,
        bs: usize,
        mode: EvalPackingMode,
    ) -> Vec<Vec<EvalWindow>> {
        assert!(
            context > 0 && bs > 0,
            "eval context and batch must be positive"
        );
        let dom = &self.domains[domain_idx];
        let mut docs: Vec<_> = dom
            .offsets
            .windows(2)
            .map(|p| {
                let doc = &dom.tokens[p[0]..p[1]];
                if dom.already_bos_framed {
                    &doc[1..]
                } else {
                    doc
                }
            })
            .filter(|doc| !doc.is_empty())
            .collect();
        let segment = |doc: &[u16], off: usize, width: usize| {
            let mut x = Vec::with_capacity(width);
            let mut y = Vec::with_capacity(width);
            append_document(
                doc,
                off,
                width.min(doc.len() - off),
                self.bos_id,
                &mut x,
                &mut y,
            );
            self.window(x, y, width, self.bos_id)
        };
        let mut batches = Vec::new();
        let cap = if limit == 0 { usize::MAX } else { limit };
        match mode {
            EvalPackingMode::ContiguousWindows => {
                let mut x = Vec::with_capacity(context);
                let mut y = Vec::with_capacity(context);
                let mut batch = Vec::new();
                let mut count = 0;
                for doc in docs {
                    let mut pos = 0;
                    while pos < doc.len() {
                        let take = (context - y.len()).min(doc.len() - pos);
                        append_document(doc, pos, take, self.bos_id, &mut x, &mut y);
                        pos += take;
                        if y.len() == context {
                            batch.push(self.window(x, y, context, 0));
                            count += 1;
                            if batch.len() == bs || count == cap {
                                batches.push(std::mem::take(&mut batch));
                            }
                            if count == cap {
                                return batches;
                            }
                            x = Vec::with_capacity(context);
                            y = Vec::with_capacity(context);
                        }
                    }
                }
                if !y.is_empty() {
                    batch.push(self.window(x, y, context, 0));
                }
                if !batch.is_empty() {
                    batches.push(batch);
                }
            }
            EvalPackingMode::ArenaNatural => {
                // Stable length sort, then process a group's offsets together.
                // Shorter documents drop out after their last segment.
                docs.sort_by_key(|doc| std::cmp::Reverse(doc.len()));
                let mut remaining = cap;
                for group in docs.chunks(bs) {
                    for off in (0..group[0].len()).step_by(context) {
                        let width = context.min(group[0].len() - off);
                        let rows: Vec<_> = group
                            .iter()
                            .take_while(|d| d.len() > off)
                            .take(remaining)
                            .map(|d| segment(d, off, width))
                            .collect();
                        remaining -= rows.len();
                        batches.push(rows);
                        if remaining == 0 {
                            return batches;
                        }
                    }
                }
            }
            EvalPackingMode::ArenaProbe => {
                let n = docs.len().min(if limit == 0 { 8 } else { limit });
                let selected: Vec<_> = (0..n).map(|i| docs[i * docs.len() / n]).collect();
                let width = selected
                    .iter()
                    .map(|d| d.len())
                    .max()
                    .unwrap_or(0)
                    .min(context);
                for group in selected.chunks(bs) {
                    batches.push(group.iter().map(|d| segment(d, 0, width)).collect());
                }
            }
        }
        batches
    }

    /// Evaluate all 4 held-out domains (`en`, `cosmo`, `code`, `wiki`) with exact per-token
    /// summed NLL and exact UTF-8 byte counts, returning per-domain NLL & BPB, weighted
    /// **Mix BPB** (`0.45*en + 0.30*cosmo + 0.25*code`), and **OOD Wiki BPB**.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &self,
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        seq_len: usize,
        windows_per_domain: usize,
        ce_chunk: usize,
        amp_f16: bool,
        device: &Device,
    ) -> EvalReport {
        self.evaluate_batched(
            model,
            loads,
            cfg,
            rope,
            seq_len,
            windows_per_domain,
            1,
            ce_chunk,
            amp_f16,
            device,
        )
    }

    /// Score production windows in batches. The shared evaluation path also
    /// accepts an autodiff device and evaluates a validation snapshot.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_batched(
        &self,
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        seq_len: usize,
        windows_per_domain: usize,
        eval_batch: usize,
        ce_chunk: usize,
        amp_f16: bool,
        device: &Device,
    ) -> EvalReport {
        self.evaluate_with_mode(
            model,
            loads,
            cfg,
            rope,
            seq_len,
            windows_per_domain,
            EvalPackingMode::ContiguousWindows,
            eval_batch,
            ce_chunk,
            amp_f16,
            device,
        )
    }

    /// The window limit is a segment cap for natural evaluation (zero = all)
    /// and the number of evenly spaced documents for probes (zero = eight).
    /// The validation snapshot is idempotent for callers already using valid().
    /// No model gradients, training RNG draws or routing updates are retained.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_with_mode(
        &self,
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        seq_len: usize,
        windows_per_domain: usize,
        mode: EvalPackingMode,
        eval_batch: usize,
        ce_chunk: usize,
        amp_f16: bool,
        device: &Device,
    ) -> EvalReport {
        assert!(
            (1..=rope.context).contains(&seq_len),
            "invalid eval context"
        );
        assert_eq!(cfg.bos_id, self.bos_id, "held-out BOS mismatch");
        let bs = eval_batch.max(1);
        let model = model.valid();
        let device = &device.clone().without_autodiff();
        // Routing state lives outside Module. Use plain tensors for the same
        // read-only biases and index tables consulted by forward_features.
        let mut loads = loads.clone();
        for moe in &mut loads.moe {
            moe.bias = moe.bias.clone().without_autodiff();
        }
        for sem in &mut loads.sem {
            sem.b1 = sem.b1.clone().without_autodiff();
            sem.b2 = sem.b2.clone().without_autodiff();
            sem.head_val_off = sem.head_val_off.clone().without_autodiff();
            sem.head_bin_off = sem.head_bin_off.clone().without_autodiff();
        }
        let head = model
            .emb
            .val()
            .slice([0..model.output_vocab, 0..model.d_model]);
        let [en, cosmo, code, wiki] = std::array::from_fn(|dom_idx| {
            let batches = self.domain_batches(dom_idx, seq_len, windows_per_domain, bs, mode);
            let mut total_nll = 0.0;
            let mut total_base_nll = 0.0;
            let mut valid_tokens = 0u64;
            let mut total_bytes = 0u64;
            let mut windows = 0;
            for rows in batches {
                let b = rows.len();
                let t = rows[0].y_cpu.len();
                let valid = rows.iter().map(|w| w.valid_count).sum::<usize>();
                if valid == 0 {
                    continue;
                }
                let mut x = Vec::with_capacity(b * t);
                let mut y = Vec::with_capacity(b * t);
                for row in rows {
                    x.extend(row.x_cpu);
                    y.extend(row.y_cpu);
                    total_bytes += row.byte_count;
                }
                valid_tokens += valid as u64;
                windows += b;
                let layout =
                    DocumentLayout::build(&x, &y, b, t, cfg.bos_id, cfg.vocab as u32, rope, device);
                let batch = BatchData::from_cpu(x, y, b, t, device);
                let (h, ..) =
                    model.forward_features(batch.x, &layout, &loads, None, 0.0, false, amp_f16);
                let ptr = model
                    .pointer
                    .as_ref()
                    .map(|p| p.forward(h.clone(), &batch.y_cpu, &layout, false, amp_f16));
                // forward_loss already reduces in f32. Reuse the unreduced
                // tied-head + CopyDoc scorer at temperature 1, with the same
                // FP32 projection and ignored-target mask as chunked_copy_ce.
                let (mix, base) = policy_mixture_logprobs(
                    h,
                    head.clone(),
                    batch.y,
                    ptr,
                    layout.valid_f,
                    ce_chunk,
                    1.0,
                    amp_f16,
                );
                let scores = Tensor::stack::<3>(vec![mix, base], 0)
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("FP32 held-out log probabilities");
                let (mix, base) = scores.split_at(b * t);
                total_nll += sum_nll(mix);
                total_base_nll += sum_nll(base);
            }
            assert!(
                valid_tokens > 0 && total_bytes > 0,
                "held-out domain {} has no valid targets in the selected windows",
                self.domains[dom_idx].name
            );
            let denom = valid_tokens as f64;
            let bits_denom = std::f64::consts::LN_2 * total_bytes as f64;
            DomainEvalMetrics {
                domain: self.domains[dom_idx].name.clone(),
                windows,
                valid_tokens,
                total_bytes,
                total_nll,
                total_base_nll,
                mean_nll: total_nll / denom,
                mean_base_nll: total_base_nll / denom,
                bpb: total_nll / bits_denom,
                base_bpb: total_base_nll / bits_denom,
            }
        });
        let mix_bytes = en.total_bytes + cosmo.total_bytes + code.total_bytes;
        let production_byte_weighted_bpb = (en.total_nll + cosmo.total_nll + code.total_nll)
            / (std::f64::consts::LN_2 * mix_bytes as f64);
        let mix_bpb =
            MIX_WEIGHTS[0] * en.bpb + MIX_WEIGHTS[1] * cosmo.bpb + MIX_WEIGHTS[2] * code.bpb;
        let mix_base_bpb = MIX_WEIGHTS[0] * en.base_bpb
            + MIX_WEIGHTS[1] * cosmo.base_bpb
            + MIX_WEIGHTS[2] * code.base_bpb;
        let mix_nll = MIX_WEIGHTS[0] * en.mean_nll
            + MIX_WEIGHTS[1] * cosmo.mean_nll
            + MIX_WEIGHTS[2] * code.mean_nll;
        let ood_wiki_bpb = wiki.bpb;
        let ood_wiki_base_bpb = wiki.base_bpb;

        EvalReport {
            seq_len,
            en,
            cosmo,
            code,
            wiki,
            mix_bpb,
            production_byte_weighted_bpb,
            mix_base_bpb,
            mix_nll,
            ood_wiki_bpb,
            ood_wiki_base_bpb,
            copy_gain_mix_bpb: mix_base_bpb - mix_bpb,
            copy_gain_wiki_bpb: ood_wiki_base_bpb - ood_wiki_bpb,
        }
    }
}

// ============================================================================
// Unit Tests (100% CPU, zero GPU usage)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchMode;

    #[test]
    fn curriculum_1k_2k_4k_boundaries_and_phases() {
        let cur = Curriculum1K2K4K::default_510m(100).expect("valid curriculum");
        assert_eq!(cur.boundaries(), (50, 80, 100));
        assert_eq!(cur.context(1).unwrap(), 1024);
        assert_eq!(cur.context(50).unwrap(), 1024);
        assert_eq!(cur.context(51).unwrap(), 2048);
        assert_eq!(cur.context(80).unwrap(), 2048);
        assert_eq!(cur.context(81).unwrap(), 4096);
        assert_eq!(cur.context(100).unwrap(), 4096);

        assert_eq!(cur.batch_size(1).unwrap(), 128);
        assert_eq!(cur.batch_size(51).unwrap(), 64);
        assert_eq!(cur.batch_size(81).unwrap(), 32);

        assert!(cur.context(0).is_err());
        assert!(cur.context(101).is_err());

        let phases = cur.phases();
        assert_eq!(phases[0].steps, 50);
        assert_eq!(phases[0].first_step, 1);
        assert_eq!(phases[0].last_step, 50);
        assert_eq!(phases[1].steps, 30);
        assert_eq!(phases[1].first_step, 51);
        assert_eq!(phases[1].last_step, 80);
        assert_eq!(phases[2].steps, 20);
        assert_eq!(phases[2].first_step, 81);
        assert_eq!(phases[2].last_step, 100);
        assert_eq!(
            phases[0].tokens + phases[1].tokens + phases[2].tokens,
            cur.total_tokens()
        );

        // Odd step counts match Python's round() (ties to even).
        let c5 = Curriculum1K2K4K::new(5, 4096).unwrap();
        assert_eq!(c5.boundaries(), (2, 4, 5)); // round(2.5)=2, round(4.0)=4
        assert_eq!(c5.context(2).unwrap(), 1024);
        assert_eq!(c5.context(3).unwrap(), 2048);
        assert_eq!(c5.context(5).unwrap(), 4096);

        let c1 = Curriculum1K2K4K::new(1, 4096).unwrap();
        assert_eq!(c1.boundaries(), (0, 1, 1)); // round(0.5)=0, round(0.8)=1
        assert_eq!(c1.context(1).unwrap(), 2048);

        // Validation errors.
        assert!(Curriculum1K2K4K::new(0, 4096).is_err());
        assert!(Curriculum1K2K4K::new(10, 3000).is_err()); // 4096 does not divide 3000
    }

    #[test]
    fn json_string_unescaping_exact() {
        assert_eq!(unescape_json_string(r"\u0020").unwrap(), " ");
        assert_eq!(unescape_json_string(r#"\""#).unwrap(), "\"");
        assert_eq!(unescape_json_string(r"\\").unwrap(), "\\");
        assert_eq!(unescape_json_string(r"\/").unwrap(), "/");
        assert_eq!(unescape_json_string(r"a\nb\tc\rd").unwrap(), "a\nb\tc\rd");
        assert_eq!(unescape_json_string(r"\u0120the").unwrap(), "Ġthe");
        assert_eq!(
            unescape_json_string(r"\u0120the").unwrap().chars().count(),
            4
        );
        assert_eq!(unescape_json_string(r#"Ġ\"\"\""#).unwrap(), "Ġ\"\"\"");
        assert_eq!(
            unescape_json_string(r#"Ġ\"\"\""#).unwrap().chars().count(),
            4
        );
        // UTF-16 surrogate pair for U+1F680 (ROCKET)
        assert_eq!(unescape_json_string(r"\uD83D\uDE80").unwrap(), "🚀");
        // Reject unpaired surrogates & bad escapes
        assert!(unescape_json_string(r"\uD83D").is_err());
        assert!(unescape_json_string(r"\uDC00").is_err());
        assert!(unescape_json_string(r"\x20").is_err());
    }

    #[test]
    fn parse_tokenizer_byte_lengths_synthetic_both_conventions() {
        let json_510m = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": {
                    "<|bos|>": 0,
                    "<|eos|>": 1,
                    "\"": 2,
                    "\\": 3,
                    "\u0120the": 4,
                    "âĢĻ": 5
                },
                "merges": ["a b", "c d"]
            }
        }"#;
        let lens = parse_tokenizer_byte_lengths_str(json_510m, 6, 2).unwrap();
        assert_eq!(lens, vec![0, 0, 1, 1, 4, 3]);

        // local_cache_v7 style: special_count=0, vocab=4 in file, requested vocab=5 (BOS=4)
        let json_v7 = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": {
                    "!": 0,
                    "\"": 1,
                    "\\": 2,
                    "ĊĠĠĠĠ": 3
                }
            }
        }"#;
        assert_eq!(
            parse_tokenizer_byte_lengths_str(json_v7, 4, 0).unwrap(),
            vec![1, 1, 1, 5]
        );
        assert_eq!(
            parse_tokenizer_byte_lengths_str(json_v7, 5, 0).unwrap(),
            vec![1, 1, 1, 5, 0]
        );
        // Reject wrong decoder
        let bad = r#"{"decoder":{"type":"WordPiece"},"model":{"type":"BPE","vocab":{"a":0}}}"#;
        assert!(parse_tokenizer_byte_lengths_str(bad, 1, 0).is_err());
    }

    #[test]
    fn parse_tokenizer_byte_lengths_real_local_cache_v7() {
        let cache = default_cache_dir();
        let tok_path = cache.join("tokenizer.json");
        if !tok_path.is_file() {
            return;
        }
        let lens_16384 = parse_tokenizer_byte_lengths(&tok_path, 16_384, 0)
            .expect("parse real local_cache_v7 tokenizer.json (16384)");
        assert_eq!(lens_16384.len(), 16_384);
        assert_eq!(lens_16384[0], 1); // "!"
        assert_eq!(lens_16384[1], 1); // "\""
        assert_eq!(lens_16384[59], 1); // "\\"
        assert_eq!(lens_16384[220], 1); // "Ġ"
        assert_eq!(lens_16384[268], 4); // "Ġthe"
        assert_eq!(lens_16384[509], 3); // "âĢĻ"
        let sum: u64 = lens_16384.iter().map(|&v| v as u64).sum();
        assert_eq!(sum, 99_670);

        let lens_16385 = parse_tokenizer_byte_lengths(&tok_path, VOCAB_SIZE, 0)
            .expect("parse real local_cache_v7 tokenizer.json (16385)");
        assert_eq!(lens_16385.len(), VOCAB_SIZE);
        assert_eq!(lens_16385[BOS_ID as usize], 0);

        // Verify exact held-out UTF-8 byte counts match local_cache_v7/index.json to the byte.
        let heldout = HeldoutEval4Domain::load_local_cache_v7(&cache)
            .expect("load real local_cache_v7 4-domain heldout");
        let mut probe_digest = Sha256::new();
        let expected_bytes = [526_875u64, 528_534u64, 529_102u64, 1_292_014u64];
        for (dom_idx, &exp_b) in expected_bytes.iter().enumerate() {
            let wins = heldout.build_domain_windows(dom_idx, 1024, 0);
            let got_b: u64 = wins.iter().map(|w| w.byte_count).sum();
            assert_eq!(got_b, exp_b, "exact byte mismatch for domain {dom_idx}");
            let natural = heldout.build_domain_windows_with_mode(
                dom_idx,
                1024,
                0,
                EvalPackingMode::ArenaNatural,
            );
            assert_eq!(natural.iter().map(|w| w.byte_count).sum::<u64>(), exp_b);
            let probe = heldout.build_domain_windows_with_mode(
                dom_idx,
                1024,
                8,
                EvalPackingMode::ArenaProbe,
            );
            assert_eq!(
                probe.iter().map(|w| w.valid_count).sum::<usize>(),
                [5612, 5956, 7064, 8192][dom_idx]
            );
            let bytes = probe.iter().map(|w| w.byte_count).sum::<u64>();
            assert_eq!(bytes, [22607, 28642, 24059, 30439][dom_idx]);
            // Recreate ValidationProbe.identity, including its -100 padding.
            let name = HELDOUT_DOMAINS[dom_idx];
            let width = probe[0].y_cpu.len();
            probe_digest.update(format!("{name}:{}:{width}:{bytes}", probe.len()).as_bytes());
            for row in probe {
                for id in row.y_cpu {
                    let label = if id == heldout.bos_id() {
                        -100
                    } else {
                        id as i32
                    };
                    probe_digest.update(&label.to_le_bytes());
                }
            }
        }
        let hash: String = probe_digest
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hash,
            "7409bb713aaa83d4c4983de99a2cc717f8a034395c5e1f66bd66ec8e9046a95b"
        );
    }

    #[test]
    fn unique_dataset_cursor_save_restore_determinism() {
        let dev = Device::flex();
        let make_ds = || {
            let en = vec![(10..95).collect::<Vec<u16>>(), (100..190).collect()];
            let cosmo = vec![(200..282).collect(), (300..388).collect()];
            let code = vec![(400..479).collect(), (500..585).collect()];
            Unique1GiBDataset::from_in_memory_shards([en, cosmo, code], BOS_ID, 4.0).unwrap()
        };

        let mut ds_a = make_ds();
        // Inspecting a schedule before a smaller initial microbatch must
        // still allow a fresh dataset to infer its checkpoint geometry.
        let mut inspected = make_ds();
        let fingerprint = inspected.schedule_fingerprint();
        inspected.next_batch(1, 4, &dev);
        let mut resumed = make_ds();
        resumed.restore(&inspected.state()).unwrap();
        assert_eq!(resumed.schedule_fingerprint(), fingerprint);
        assert_eq!(
            inspected.next_batch(3, 4, &dev).y_cpu,
            resumed.next_batch(3, 4, &dev).y_cpu
        );

        // Step across mixed curriculum lengths & shard boundaries
        let _ = ds_a.next_batch(5, 8, &dev);
        let _ = ds_a.next_batch(7, 12, &dev);
        let saved = ds_a.state();
        assert_eq!(saved.sched_pos, 12);
        assert_eq!(saved.tokens_seen, 5 * 8 + 7 * 12);

        // Round-trip CursorState through JSON and 64-byte binary
        let from_json = DatasetCursorState::from_json(&saved.to_json()).unwrap();
        assert_eq!(from_json, saved);
        let from_bin = DatasetCursorState::from_bytes(&saved.to_bytes()).unwrap();
        assert_eq!(from_bin, saved);

        // Restore into a fresh dataset and compare future batches bit-for-bit
        let mut ds_b = make_ds();
        ds_b.restore(&from_json).unwrap();
        assert_eq!(ds_b.state(), saved);

        for &(b, t) in &[(4usize, 16usize), (6, 20), (3, 11)] {
            let ba = ds_a.next_batch(b, t, &dev);
            let bb = ds_b.next_batch(b, t, &dev);
            assert_eq!(ba.x_cpu, bb.x_cpu);
            assert_eq!(ba.y_cpu, bb.y_cpu);
            assert_eq!(ds_a.state(), ds_b.state());
        }
    }

    #[test]
    fn curriculum_preserves_sparse_lane_tails_and_microbatch_resume() {
        let dev = Device::flex();
        let curriculum = Curriculum1K2K4K::new(25, 32 * 1024).unwrap();
        // One document per lane. Only lane 13 reaches the final 4K round.
        let mut order: Vec<_> = (0..32).collect();
        ArenaRandom::new(ARENA_SEED).shuffle(&mut order);
        let mut lengths = [20 * 1024 - 17; 32];
        for lane in [0, 9, 14, 20, 26] {
            lengths[order[lane]] += 100 + lane;
        }
        lengths[order[13]] = 24 * 1024 + 514;
        let make = || {
            let mut docs = std::array::from_fn(|_| Vec::new());
            for (id, &len) in lengths.iter().enumerate() {
                docs[id / 11].push(vec![id as u16; len]);
            }
            Unique1GiBDataset::from_in_memory_shards(docs, BOS_ID, 4.0)
                .unwrap()
                .with_schedule(32, 1024, ARENA_SEED)
                .unwrap()
        };
        let mut ds = make();
        let mut split = make();
        let mut counts = [0; 32];
        for step in 1..=curriculum.steps {
            let seq = curriculum.context(step).unwrap();
            let batch = curriculum.batch_size(step).unwrap();
            let rows = ds.try_next_batch(batch, seq, &dev).unwrap();
            let mut valid = 0;
            for &id in &rows.y_cpu {
                if id != u32::from(BOS_ID) {
                    counts[id as usize] += 1;
                    valid += 1;
                }
            }
            assert!(valid > 0, "empty step {step}");
            if step == curriculum.steps {
                assert_eq!(valid, 514);
            }
            for (i, chunk) in rows.y_cpu.chunks(4 * seq).enumerate() {
                if step == 22 && i == 1 {
                    let state = DatasetCursorState::from_bytes(&split.state().to_bytes()).unwrap();
                    split = make();
                    split.restore(&state).unwrap();
                }
                let part = split.try_next_batch(4, seq, &dev);
                if let Some(part) = part {
                    assert_eq!(part.y_cpu, chunk);
                } else {
                    assert!(chunk.iter().all(|&id| id == u32::from(BOS_ID)));
                }
            }
            assert_eq!(split.state().tokens_seen, ds.state().tokens_seen);
        }
        assert_eq!(counts, lengths);
        assert_eq!(ds.state().tokens_seen, ds.total_tokens());
        assert!(ds.epoch_complete() && split.epoch_complete());
        assert!(ds.try_next_batch(8, 4096, &dev).is_none());
        make().restore(&ds.state()).unwrap();
    }

    #[test]
    fn wide_round_skips_empty_groups_on_both_sides_of_the_boundary() {
        let mut order: Vec<_> = (0..8).collect();
        ArenaRandom::new(ARENA_SEED).shuffle(&mut order);
        let mut docs = std::array::from_fn(|_| Vec::new());
        for id in 0..8 {
            let len = if id == order[3] { 10 } else { 1 };
            docs[id / 3].push(vec![id as u16; len]);
        }
        let mut ds = Unique1GiBDataset::from_in_memory_shards(docs, BOS_ID, 4.0)
            .unwrap()
            .with_schedule(8, 1, ARENA_SEED)
            .unwrap();
        ds.next_cpu_rows(8, 1).unwrap();
        for valid in [4, 4, 1] {
            let (_, y) = ds.next_cpu_rows(2, 4).unwrap();
            assert_eq!(
                y.iter().filter(|&&id| id != u32::from(BOS_ID)).count(),
                valid
            );
            let saved = ds.state();
            ds.restore(&saved).unwrap();
        }
        assert_eq!(ds.state().tokens_seen, 17);
        assert!(ds.next_cpu_rows(2, 4).is_none());
    }

    #[test]
    fn normalized_1gib_curriculum_consumes_every_target() {
        let base = default_cache_dir();
        let manifest = default_unique_manifest_path();
        if !base.join("train_en.u16").is_file() || !manifest.is_file() {
            return;
        }
        for (seed, expected) in [(8, 8044), (ARENA_SEED, 8045)] {
            let mut ds =
                Unique1GiBDataset::open_seeded(&base, &manifest, 1024, true, seed).unwrap();
            let global = 32 * 1024;
            let steps = ds.curriculum_epoch_steps(ds.epoch_steps(), global);
            assert_eq!(steps, expected);
            assert_eq!(ds.state(), DatasetCursorState::zero());
            let curriculum = Curriculum1K2K4K::new(steps, global).unwrap();
            let mut seen = 0;
            for step in 1..=steps {
                let seq = curriculum.context(step).unwrap();
                let batch = curriculum.batch_size(step).unwrap();
                let (_, y) = ds.next_cpu_rows(batch, seq).unwrap();
                let valid = y.iter().filter(|&&id| id < u32::from(BOS_ID)).count();
                assert!(valid > 0, "empty step {step}");
                if seed == ARENA_SEED && step == steps {
                    assert_eq!(valid, 514);
                }
                seen += valid as u64;
                assert_eq!(ds.state().tokens_seen, seen);
            }
            assert_eq!(seen, 263_395_946);
            assert_eq!(seen, ds.total_tokens());
            assert!(ds.epoch_complete());
            assert!(ds.next_cpu_rows(8, 4096).is_none());
        }
    }

    #[test]
    fn curriculum_planning_matches_other_global_budgets_and_microbatches() {
        for seed in [8, ARENA_SEED] {
            for global in [4096, 12 * 1024, 16 * 1024, 32 * 1024, 64 * 1024] {
                let mut docs = std::array::from_fn(|_| Vec::new());
                let lengths: Vec<_> = (0..32).map(|id| 14000 + (id * 1853) % 19500).collect();
                for (id, &len) in lengths.iter().enumerate() {
                    docs[id / 11].push(vec![id as u16; len]);
                }
                let mut ds = Unique1GiBDataset::from_in_memory_shards(docs, BOS_ID, 4.0)
                    .unwrap()
                    .with_schedule(32, 1024, seed)
                    .unwrap();
                ds.set_global_batch_tokens(global);
                let hint = (ds.total_tokens() as usize).div_ceil(global);
                let steps = ds.curriculum_epoch_steps(hint, global);
                let curriculum = Curriculum1K2K4K::new(hint, global).unwrap();
                let mut counts = vec![0; lengths.len()];
                for step in 1..=steps {
                    let seq = curriculum.context(step.min(hint)).unwrap();
                    let before = ds.state().tokens_seen;
                    for _ in 0..global / seq {
                        let Some((_, y)) = ds.next_cpu_rows(1, seq) else {
                            break;
                        };
                        for id in y.into_iter().filter(|&id| id != u32::from(BOS_ID)) {
                            counts[id as usize] += 1;
                        }
                    }
                    assert!(ds.state().tokens_seen > before);
                }
                assert_eq!(counts, lengths);
                assert!(ds.epoch_complete());
            }
        }
    }

    #[test]
    fn unique_dataset_real_1gib_manifest_and_cursor_determinism() {
        let base = default_cache_dir();
        let manifest = default_unique_manifest_path();
        if !base.join("train_en.u16").is_file() || !manifest.is_file() {
            return;
        }
        let dev = Device::flex();
        let mut ds1 = Unique1GiBDataset::open(&base, &manifest, 1024, false)
            .expect("open 1 GiB unique dataset");
        assert_eq!(ds1.shard_counts(), [45, 31, 25]);
        assert_eq!(ds1.total_tokens(), 263_396_058);
        assert_eq!(ds1.total_bytes(), 1_073_741_824);

        let _ = ds1.next_batch(4, 64, &dev);
        let st = ds1.state();
        assert_eq!(st.sched_pos, 4);
        assert_eq!(st.tokens_seen, 256);
        let b1 = ds1.next_batch(4, 64, &dev);
        let after = ds1.state();
        drop(ds1);

        let mut ds_norm = Unique1GiBDataset::open(&base, &manifest, 1024, true)
            .expect("open normalized 1 GiB unique dataset");
        assert_eq!(ds_norm.shard_counts(), [45, 31, 26]);
        assert_eq!(ds_norm.total_tokens(), 263_395_946);
        assert_eq!(ds_norm.total_bytes(), 1_073_741_824);
        assert_eq!(
            ds_norm.domain_tokens(),
            [118_104_057, 67_931_274, 77_360_615]
        );
        assert_eq!(ds_norm.epoch_steps(), 8045);
        assert!(ds_norm.restore(&st).is_err());
        drop(ds_norm);

        let ds_512 = Unique1GiBDataset::open(&base, &manifest, 512, false)
            .expect("open 512 MiB unique dataset");
        assert_eq!(ds_512.shard_counts(), [16, 11, 9]);
        assert_eq!(ds_512.total_tokens(), 131_779_186);
        assert_eq!(ds_512.total_bytes(), 536_870_912);

        drop(ds_512);

        let mut ds2 = Unique1GiBDataset::open(&base, &manifest, 1024, false).unwrap();
        ds2.restore(&st).unwrap();
        let b2 = ds2.next_batch(4, 64, &dev);
        assert_eq!(b1.x_cpu, b2.x_cpu);
        assert_eq!(b1.y_cpu, b2.y_cpu);
        assert_eq!(after, ds2.state());
    }

    #[test]
    fn empty_heldout_domain_is_rejected() {
        let good = HeldoutDomain::from_documents("en", &[vec![1]]).unwrap();
        let empty = HeldoutDomain::from_documents("wiki", &[]).unwrap();
        let result =
            HeldoutEval4Domain::from_parts(good.clone(), good.clone(), good, empty, vec![0, 1], 0);
        assert!(matches!(result, Err(e) if e.contains("empty held-out domain wiki")));
    }

    #[test]
    #[should_panic(expected = "held-out domain en has no valid targets")]
    fn heldout_all_masked_windows_are_rejected() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Dense);
        let domain = HeldoutDomain::from_documents("en", &[vec![0, 0, 1]]).unwrap();
        let ev = HeldoutEval4Domain::from_parts(
            domain.clone(),
            domain.clone(),
            domain.clone(),
            domain,
            vec![0, 1],
            0,
        )
        .unwrap();
        ev.evaluate(
            &KoraModel::new(&cfg, &dev),
            &KoraLoadStates::new(&cfg, &dev),
            &cfg,
            &RopeTable::new(&cfg),
            2,
            1,
            2,
            false,
            &dev,
        );
    }

    #[test]
    fn heldout_eval_4domain_cpu_smoke() {
        let dev = Device::flex();
        dev.seed(4829);
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        // Exercise the nontrivial top-8 shortlist used by larger models.
        cfg.sem_side = 16;
        let model = KoraModel::new(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);

        let mut byte_lengths = vec![4u32; cfg.vocab];
        byte_lengths[cfg.bos_id as usize] = 0;
        let make_dom = |name: &str, base: u16| {
            let d1: Vec<u16> = (0..40).map(|i| 1 + ((base + i) % 120)).collect();
            let d2: Vec<u16> = (0..36).map(|i| 1 + ((base + 7 + i) % 120)).collect();
            HeldoutDomain::from_documents(name, &[d1, d2]).unwrap()
        };
        let eval = HeldoutEval4Domain::from_parts(
            make_dom("en", 1),
            make_dom("cosmo", 19),
            make_dom("code", 37),
            make_dom("wiki", 55),
            byte_lengths,
            cfg.bos_id,
        )
        .unwrap();

        let rep = eval.evaluate(&model, &loads, &cfg, &rope, 32, 2, 17, false, &dev);
        assert_eq!(rep.en.windows, 2);
        assert_eq!(rep.en.valid_tokens, 64);
        assert_eq!(rep.en.total_bytes, 64 * 4);
        assert!(rep.mix_bpb.is_finite() && rep.mix_bpb > 0.0);
        assert!(rep.ood_wiki_bpb.is_finite() && rep.ood_wiki_bpb > 0.0);
        let expected_mix = 0.45 * rep.en.bpb + 0.30 * rep.cosmo.bpb + 0.25 * rep.code.bpb;
        assert!((rep.mix_bpb - expected_mix).abs() < 1e-12);
        assert!(rep.format_summary().contains("mix_bpb="));
        // Compare the unreduced evaluation path against the training head on
        // the very same windows. Only the reduction's rounding should differ.
        let mut mix = 0.0;
        let mut base = 0.0;
        for row in eval.build_domain_windows(0, 32, 2) {
            let layout = DocumentLayout::build(
                &row.x_cpu,
                &row.y_cpu,
                1,
                32,
                cfg.bos_id,
                cfg.vocab as u32,
                &rope,
                &dev,
            );
            let batch = BatchData::from_cpu(row.x_cpu, row.y_cpu, 1, 32, &dev);
            let (_, info) = model.forward_loss(
                batch.x,
                batch.y,
                &batch.y_cpu,
                &layout,
                &loads,
                None,
                0.0,
                17,
                false,
                false,
            );
            mix += f64::from(info.mix_nll.into_scalar::<f32>()) / 2.0;
            base += f64::from(info.base_nll.into_scalar::<f32>()) / 2.0;
        }
        assert!((rep.en.mean_nll - mix).abs() < 1e-5);
        assert!((rep.en.mean_base_nll - base).abs() < 1e-5);
    }

    #[test]
    fn packed_schedule_matches_python_including_tail_and_microbatches() {
        let dev = Device::flex();
        let make = |seed| {
            Unique1GiBDataset::from_in_memory_shards(
                [
                    vec![vec![1, 2, 3, 4, 5], vec![6]],
                    vec![vec![11, 12], vec![13, 14, 15, 16]],
                    vec![vec![21, 22, 23], vec![24]],
                ],
                BOS_ID,
                4.0,
            )
            .unwrap()
            .with_schedule(2, 3, seed)
            .unwrap()
        };
        let mut ds = make(4829);
        let bos = u32::from(BOS_ID);
        assert_eq!(ds.epoch_steps(), 4);
        assert_eq!(
            ds.schedule_fingerprint(),
            "31aaf7ac10343cd68e8fa16bfc1333f804793fc6d94a7a3aa32ab40909df8355"
        );
        let mut other = make((1u64 << 40) + 7);
        assert_eq!(
            other.schedule_fingerprint(),
            "b92cfa501791971f74f798e74630500ad2cbcb54a4bd1719a47942fcadb81ecc"
        );
        let mut micro = make(4829);
        let expected = [
            ([bos, 11, bos, bos, 21, 22], [11, 12, 13, 21, 22, 23]),
            ([13, 14, 15, bos, bos, bos], [14, 15, 16, 24, 6, 1]),
            ([bos, bos, bos, 1, 2, 3], [bos, bos, bos, 2, 3, 4]),
            ([bos, bos, bos, 4, bos, bos], [bos, bos, bos, 5, bos, bos]),
        ];
        for (x, y) in expected {
            let b = ds.try_next_batch(2, 3, &dev).unwrap();
            assert_eq!(b.x_cpu, x);
            assert_eq!(b.y_cpu, y);
            for row in 0..2 {
                let b = micro.next_batch(1, 3, &dev);
                assert_eq!(b.y_cpu, &y[3 * row..3 * row + 3]);
                assert_eq!(b.x_cpu, &x[3 * row..3 * row + 3]);
            }
            assert_eq!(ds.state(), micro.state());
        }
        assert_eq!(ds.state().tokens_seen, 16);
        assert!(ds.epoch_complete());
        assert!(ds.try_next_batch(2, 3, &dev).is_none());
        assert!(other.restore(&ds.state()).is_err());
        assert_eq!(other.state(), DatasetCursorState::zero());
        let mut invalid = ds.state();
        invalid.tokens_seen -= 1;
        assert!(ds.restore(&invalid).is_err());
        ds.reset();
        assert_eq!(ds.next_batch(2, 3, &dev).y_cpu, expected[0].1);
    }

    #[test]
    fn padded_last_microbatch_is_part_of_the_epoch() {
        let dev = Device::flex();
        let mut ds = Unique1GiBDataset::from_in_memory_shards(
            [vec![vec![1]], vec![vec![2]], vec![vec![3]]],
            BOS_ID,
            1.0,
        )
        .unwrap()
        .with_schedule(4, 1, 0)
        .unwrap();
        ds.next_batch(3, 1, &dev);
        assert_eq!(ds.state().tokens_seen, 3);
        assert!(!ds.epoch_complete());
        assert_eq!(ds.next_batch(1, 1, &dev).y_cpu, [u32::from(BOS_ID)]);
        assert!(ds.epoch_complete());
    }

    #[test]
    fn natural_segments_and_probe_prefixes_match_arena() {
        let en = HeldoutDomain::from_documents(
            "en",
            &[
                vec![1, 2],
                vec![3],
                vec![4, 5, 6, 7, 8],
                vec![9, 10, 11, 12],
                vec![13],
            ],
        )
        .unwrap();
        let bos_only = HeldoutDomain {
            name: "bos-only".into(),
            tokens: vec![0],
            offsets: vec![0, 1],
            already_bos_framed: true,
        };
        let framed = HeldoutDomain {
            name: "framed".into(),
            tokens: vec![0, 1, 0x8002, 3, 0, 4],
            offsets: vec![0, 4, 6],
            already_bos_framed: true,
        };
        let eval = HeldoutEval4Domain::from_parts(
            en,
            framed,
            bos_only.clone(),
            bos_only,
            (0..14).collect(),
            0,
        )
        .unwrap();
        let natural = eval.domain_batches(0, 3, 0, 2, EvalPackingMode::ArenaNatural);
        assert_eq!(
            natural.iter().map(Vec::len).collect::<Vec<_>>(),
            [2, 2, 2, 1]
        );
        assert_eq!(natural[0][0].x_cpu, [0, 4, 5]);
        assert_eq!(natural[0][1].y_cpu, [9, 10, 11]);
        assert_eq!(natural[1][0].x_cpu, [6, 7]);
        assert_eq!(natural[1][0].y_cpu, [7, 8]);
        assert_eq!(natural[1][1].x_cpu, [11, 0]);
        assert_eq!(natural[1][1].y_cpu, [12, 0]);
        assert_eq!(
            natural
                .iter()
                .flatten()
                .map(|w| w.valid_count)
                .sum::<usize>(),
            13
        );
        assert_eq!(
            natural.iter().flatten().map(|w| w.byte_count).sum::<u64>(),
            91
        );
        let probe = eval.build_domain_windows_with_mode(0, 3, 2, EvalPackingMode::ArenaProbe);
        assert_eq!(probe[0].y_cpu, [1, 2, 0]);
        assert_eq!(probe[1].y_cpu, [4, 5, 6]);
        assert_eq!(probe[1].x_cpu, [0, 4, 5]);
        let prod = eval.build_domain_windows(1, 5, 0);
        assert_eq!(prod[0].x_cpu, [0, 1, 2, 0, 0]);
        assert_eq!(prod[0].y_cpu, [1, 0, 3, 4, 0]);
        assert_eq!(prod[0].byte_count, 8);
        for mode in [
            EvalPackingMode::ContiguousWindows,
            EvalPackingMode::ArenaNatural,
            EvalPackingMode::ArenaProbe,
        ] {
            assert!(
                eval.build_domain_windows_with_mode(2, 4, 0, mode)
                    .is_empty()
            );
        }
        assert_eq!(sum_nll(&[-16777216.0, -1.0, -1.0]), 16777218.0);
    }

    #[test]
    fn autodiff_eval_preserves_training_and_weights_only_in_domain_bytes() {
        let dev = Device::flex().autodiff();
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        cfg.sem_side = 16;
        cfg.bos_id = 127;
        cfg.output_vocab = 127;
        let model = KoraModel::new(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let mut table = vec![1; cfg.vocab];
        table[5] = 8;
        table[127] = 0;
        let eval = HeldoutEval4Domain::from_parts(
            HeldoutDomain::from_documents("en", &[vec![1, 2, 3, 4, 2], vec![1, 3]]).unwrap(),
            HeldoutDomain::from_documents("cosmo", &[vec![5, 5]]).unwrap(),
            HeldoutDomain::from_documents("code", &[vec![2, 3]]).unwrap(),
            HeldoutDomain::from_documents("wiki", &[vec![1, 5, 1, 5]]).unwrap(),
            table,
            cfg.bos_id,
        )
        .unwrap();
        assert!(model.emb.val().is_require_grad());
        for mode in [
            EvalPackingMode::ContiguousWindows,
            EvalPackingMode::ArenaNatural,
            EvalPackingMode::ArenaProbe,
        ] {
            let rep =
                eval.evaluate_with_mode(&model, &loads, &cfg, &rope, 4, 0, mode, 2, 3, false, &dev);
            assert_eq!(rep.code.total_bytes, 2);
            assert!(rep.code.bpb > 0.0 && rep.code.mean_nll > 0.0);
            assert_eq!(
                rep.en.valid_tokens,
                if mode == EvalPackingMode::ArenaProbe {
                    6
                } else {
                    7
                }
            );
            assert_eq!(rep.cosmo.total_bytes, 16);
            assert_eq!(rep.wiki.total_bytes, 18);
            let expected = (rep.en.total_nll + rep.cosmo.total_nll + rep.code.total_nll)
                / ((rep.en.total_bytes + 18) as f64 * std::f64::consts::LN_2);
            assert!((rep.production_byte_weighted_bpb - expected).abs() < 1e-12);
            assert!(rep.mix_bpb.is_finite() && rep.ood_wiki_bpb.is_finite());
        }
        assert!(model.emb.val().is_require_grad());
    }
}
