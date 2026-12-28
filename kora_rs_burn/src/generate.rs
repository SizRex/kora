//! ByteLevel BPE and autoregressive decoding with the live Kora pointer.
//! No external tokenizer runtime, random number generator or JSON dependency.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;
use std::time::Instant;

use burn::tensor::activation::{log_softmax, sigmoid, softmax};
use burn::tensor::{Device, FloatDType, IndexingUpdateOp, Int, Tensor, TensorData};

use crate::config::{AmpPrecision, KoraConfig};
use crate::dynamics::KoraLoadStates;
use crate::kv_cache::KvCachedGenerator;
use crate::layers::{DocumentLayout, RopeTable, rms_norm_unit_3d};
use crate::model::KoraModel;

// Shared by the tokenizer and the line-oriented post-training readers. Keep
// numeric lexemes intact so large integer IDs and math answers never pass via f64.
#[derive(Debug)]
pub(crate) enum Json {
    Object(HashMap<String, Json>),
    Array(Vec<Json>),
    Str(String),
    Number(String),
    Bool(bool),
    Null,
}

impl Json {
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        let mut reader = JsonReader { text, pos: 0 };
        let value = reader.value(0)?;
        if reader.peek().is_some() {
            return Err(format!("trailing JSON at byte {}", reader.pos));
        }
        Ok(value)
    }

    pub(crate) fn get(&self, key: &str) -> Option<&Self> {
        if let Self::Object(map) = self {
            map.get(key)
        } else {
            None
        }
    }

    pub(crate) fn field(&self, key: &str) -> Result<&Self, String> {
        self.get(key)
            .ok_or_else(|| format!("missing JSON field {key:?}"))
    }

    pub(crate) fn string(&self) -> Result<&str, String> {
        if let Self::Str(s) = self {
            Ok(s)
        } else {
            Err("expected JSON string".into())
        }
    }

    pub(crate) fn array(&self) -> Result<&[Self], String> {
        if let Self::Array(a) = self {
            Ok(a)
        } else {
            Err("expected JSON array".into())
        }
    }

    fn id(&self) -> Result<u32, String> {
        if let Self::Number(n) = self {
            return n.parse().map_err(|_| format!("invalid token ID: {n}"));
        }
        Err("expected a token ID".into())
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

    fn string(&mut self) -> Result<String, String> {
        if !self.take(b'"') {
            return Err(format!("expected string at byte {}", self.pos));
        }
        let start = self.pos;
        let mut escaped = false;
        while let Some(b) = self.byte() {
            self.pos += 1;
            match b {
                b'"' => {
                    let s = &self.text[start..self.pos - 1];
                    return if escaped {
                        crate::eval::unescape_json_string(s)
                    } else {
                        Ok(s.into())
                    };
                }
                b'\\' => {
                    escaped = true;
                    self.pos += 1;
                }
                0..=31 => return Err(format!("unescaped control at byte {}", self.pos - 1)),
                _ => {}
            }
        }
        Err(format!("unterminated string at byte {start}"))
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

pub(crate) const CONTROLS: [&str; 8] = [
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<think>",
    "</think>",
];

/// The direct GPT-2 ranges exclude SPACE, DEL, NBSP and SOFT HYPHEN.
/// All remaining bytes occupy consecutive scalars starting at U+0100.
fn byte_alphabet() -> [char; 256] {
    let mut extra = 256;
    std::array::from_fn(|b| match b {
        33..=126 | 161..=172 | 174..=255 => b as u8 as char,
        _ => {
            extra += 1;
            char::from_u32(extra - 1).unwrap()
        }
    })
}

pub struct BpeTokenizer {
    symbols: Vec<Vec<u8>>,
    byte_ids: [u32; 256],
    merges: HashMap<(u32, u32), (usize, u32)>,
    added: Vec<(String, u32)>,
    special: HashMap<u32, String>,
    split_numbers: bool,
    use_regex: bool,
    add_prefix_space: bool,
}

impl BpeTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let data = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json(&data).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        Self::from_file(path)
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let json = Json::parse(text)?;
        if matches!(json.get("format"), Some(Json::Str(s)) if s == "mini-ascii-v1") {
            let ids = json.field("special")?.array()?;
            if !ids
                .iter()
                .map(Json::string)
                .eq(CONTROLS.iter().copied().map(Ok))
            {
                return Err("invalid mini control IDs".into());
            }
            let mut codec = Self::mini_ascii();
            if let Some(extra) = json.get("extra") {
                for (i, item) in extra.array()?.iter().enumerate() {
                    let symbol = item.string()?;
                    let row = codec
                        .symbols
                        .get_mut(105 + i)
                        .ok_or("too many extra mini tokens")?;
                    *row = symbol.as_bytes().to_vec();
                }
            }
            return Ok(codec);
        }
        let model = json.field("model")?;
        if model.field("type")?.string()? != "BPE"
            || json.field("decoder")?.field("type")?.string()? != "ByteLevel"
        {
            return Err("expected a ByteLevel BPE tokenizer".into());
        }
        let Json::Object(vocab) = model.field("vocab")? else {
            return Err("expected model.vocab object".into());
        };
        let mut tokens = HashMap::with_capacity(vocab.len());
        let mut by_id = HashMap::with_capacity(vocab.len());
        for (symbol, id) in vocab {
            let id = id.id()?;
            if symbol.is_empty() || by_id.insert(id, symbol.as_str()).is_some() {
                return Err(format!("empty or duplicate symbol for ID {id}"));
            }
            tokens.insert(symbol.as_str(), id);
        }
        let mut added = Vec::new();
        let mut special = HashMap::new();
        if let Some(items) = json.get("added_tokens") {
            for item in items.array()? {
                let id = item.field("id")?.id()?;
                let name = item.field("content")?.string()?;
                if name.is_empty()
                    || by_id.insert(id, name).is_some_and(|s| s != name)
                    || tokens.insert(name, id).is_some_and(|other| other != id)
                {
                    return Err(format!("conflicting added token {name:?} (ID {id})"));
                }
                added.push((name.to_owned(), id));
                if !matches!(item.get("special"), Some(Json::Bool(false))) {
                    special.insert(id, name.to_owned());
                }
            }
        }
        for (id, name) in CONTROLS.iter().enumerate() {
            if tokens.get(name).copied() == Some(id as u32) && !special.contains_key(&(id as u32)) {
                special.insert(id as u32, name.to_string());
                added.push((name.to_string(), id as u32));
            }
        }
        // Cache v7 has a real byte at ID 0 and a separate, input-only BOS.
        if by_id.len() == crate::data::BOS_ID as usize && special.is_empty() {
            let id = crate::data::BOS_ID as u32;
            special.insert(id, CONTROLS[0].to_owned());
        }
        added.sort_by_key(|(name, _)| Reverse(name.len()));

        let alphabet = byte_alphabet();
        let inverse: HashMap<char, u8> = alphabet
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i as u8))
            .collect();
        let mut byte_ids = [u32::MAX; 256];
        let mut symbols = vec![Vec::new(); by_id.len()];
        for (id, token) in by_id {
            let row = symbols
                .get_mut(id as usize)
                .ok_or("non-contiguous tokenizer IDs")?;
            if special.contains_key(&id) {
                continue;
            }
            for c in token.chars() {
                row.push(
                    *inverse
                        .get(&c)
                        .ok_or_else(|| format!("invalid ByteLevel symbol {c:?}"))?,
                );
            }
            if row.len() == 1 {
                byte_ids[row[0] as usize] = id;
            }
        }
        if byte_ids.contains(&u32::MAX) {
            return Err("incomplete ByteLevel alphabet".into());
        }

        let pairs = model.field("merges")?.array()?;
        let mut merges = HashMap::with_capacity(pairs.len());
        let lookup = |s: &str| {
            tokens
                .get(s)
                .copied()
                .ok_or_else(|| format!("unknown merge symbol {s:?}"))
        };
        for (rank, pair) in pairs.iter().enumerate() {
            let (a, b) = match pair {
                Json::Str(line) => line
                    .split_once(' ')
                    .ok_or("expected space-separated BPE pair")?,
                Json::Array(v) if v.len() == 2 => (v[0].string()?, v[1].string()?),
                _ => return Err(format!("invalid merge at rank {rank}")),
            };
            let ids = (lookup(a)?, lookup(b)?);
            let merged = lookup(&format!("{a}{b}"))?;
            if merges.insert(ids, (rank, merged)).is_some() {
                return Err(format!("duplicate BPE merge at rank {rank}"));
            }
        }
        let mut codec = Self {
            symbols,
            byte_ids,
            merges,
            added,
            special,
            split_numbers: false,
            use_regex: true,
            add_prefix_space: false,
        };
        if let Some(pre) = json.get("pre_tokenizer") {
            let stages = if let Some(seq) = pre.get("pretokenizers") {
                seq.array()?
            } else {
                std::slice::from_ref(pre)
            };
            for stage in stages {
                match stage.field("type")?.string()? {
                    "Split" if stage.field("pattern")?.field("Regex")?.string()? == r"\p{N}" => {
                        codec.split_numbers = true
                    }
                    "ByteLevel" => {
                        codec.use_regex =
                            !matches!(stage.get("use_regex"), Some(Json::Bool(false)));
                        codec.add_prefix_space =
                            matches!(stage.get("add_prefix_space"), Some(Json::Bool(true)));
                    }
                    kind => return Err(format!("unsupported pre-tokenizer {kind}")),
                }
            }
        }
        Ok(codec)
    }

    /// The 128-row CPU fixture layout from dataset_manifest.Codec.
    pub fn mini_ascii() -> Self {
        let added: Vec<_> = CONTROLS
            .iter()
            .enumerate()
            .map(|(i, s)| (s.to_string(), i as u32))
            .collect();
        let special = added.iter().map(|(s, id)| (*id, s.clone())).collect();
        let mut symbols = vec![Vec::new(); 128];
        let mut byte_ids = [u32::MAX; 256];
        for (i, b) in (32u8..=126).chain(*b"\n\t").enumerate() {
            byte_ids[b as usize] = (i + 8) as u32;
            symbols[i + 8].push(b);
        }
        Self {
            symbols,
            byte_ids,
            merges: HashMap::new(),
            added,
            special,
            split_numbers: false,
            use_regex: false,
            add_prefix_space: false,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.symbols.len()
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.special
            .iter()
            .find_map(|(&id, s)| (s == name).then_some(id))
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.decode_with_specials(ids, false)
    }

    pub fn decode_with_specials(&self, ids: &[u32], render_special: bool) -> String {
        self.decode_filtered(ids, |_| render_special)
    }

    /// Keep reasoning boundaries for the chat filter and raw output, while
    /// suppressing role, document and stop tokens. Special IDs vary by codec.
    pub fn decode_preserving_think(&self, ids: &[u32]) -> String {
        self.decode_filtered(ids, |marker| matches!(marker, "<think>" | "</think>"))
    }

    fn decode_filtered(&self, ids: &[u32], keep: impl Fn(&str) -> bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len());
        for &id in ids {
            if let Some(marker) = self.special.get(&id) {
                if keep(marker) {
                    bytes.extend_from_slice(marker.as_bytes());
                }
            } else if let Some(symbol) = self.symbols.get(id as usize).filter(|s| !s.is_empty()) {
                bytes.extend_from_slice(symbol);
            } else {
                bytes.extend_from_slice("\u{fffd}".as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.try_encode(text)
            .expect("input is outside the tokenizer alphabet")
    }

    pub fn try_encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut ids = Vec::new();
        let mut start = 0;
        for (i, c) in text.char_indices() {
            if i < start {
                continue;
            }
            if let Some((marker, id)) = self
                .added
                .iter()
                .find(|(s, _)| s.starts_with(c) && text[i..].starts_with(s))
            {
                self.encode_plain(&text[start..i], &mut ids)?;
                ids.push(*id);
                start = i + marker.len();
            }
        }
        self.encode_plain(&text[start..], &mut ids)?;
        Ok(ids)
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), String> {
        let mut start = 0;
        // The isolated-number split precedes ByteLevel, including its whitespace lookahead.
        if self.split_numbers {
            for (i, c) in text.char_indices().filter(|(_, c)| c.is_numeric()) {
                self.byte_level(&text[start..i], ids)?;
                start = i + c.len_utf8();
                self.byte_level(&text[i..start], ids)?;
            }
        }
        self.byte_level(&text[start..], ids)
    }

    fn byte_level(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }
        let prefixed;
        let mut rest = if self.add_prefix_space && !text.starts_with(' ') {
            prefixed = format!(" {text}");
            prefixed.as_str()
        } else {
            text
        };
        while !rest.is_empty() {
            let n = if self.use_regex {
                byte_level_piece(rest)
            } else {
                rest.len()
            };
            let (piece, tail) = rest.split_at(n);
            self.merge_piece(piece.as_bytes(), ids)?;
            rest = tail;
        }
        Ok(())
    }

    // Merge the lowest-ranked adjacent pair, breaking ties by the left endpoint.
    // Lazy invalidation avoids rescanning or shifting very long whitespace runs.
    fn merge_piece(&self, bytes: &[u8], out: &mut Vec<u32>) -> Result<(), String> {
        let start = out.len();
        for &b in bytes {
            let id = self.byte_ids[b as usize];
            if id == u32::MAX {
                return Err(format!("unsupported byte 0x{b:02x} in mini ASCII fixture"));
            }
            out.push(id);
        }
        let n = bytes.len();
        if n < 2 || self.merges.is_empty() {
            return Ok(());
        }
        let word = &mut out[start..];
        if n == 2 {
            if let Some(&(_, id)) = self.merges.get(&(word[0], word[1])) {
                word[0] = id;
                out.pop();
            }
            return Ok(());
        }
        let mut prev: Vec<_> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<_> = (1..=n).collect();
        let mut heap = BinaryHeap::new();
        let push = |i: usize, j: usize, word: &[u32], heap: &mut BinaryHeap<_>| {
            if i < n
                && j < n
                && let Some(&(rank, merged)) = self.merges.get(&(word[i], word[j]))
            {
                heap.push(Reverse((rank, i, j, merged)));
            }
        };
        for i in 0..n - 1 {
            push(i, i + 1, word, &mut heap);
        }
        while let Some(Reverse((rank, i, j, id))) = heap.pop() {
            if next[i] != j || self.merges.get(&(word[i], word[j])) != Some(&(rank, id)) {
                continue;
            }
            word[i] = id;
            word[j] = u32::MAX;
            next[i] = next[j];
            if next[i] < n {
                prev[next[i]] = i;
            }
            push(prev[i], i, word, &mut heap);
            push(i, next[i], word, &mut heap);
        }
        let mut count = 0;
        for i in 0..n {
            if word[i] != u32::MAX {
                word[count] = word[i];
                count += 1;
            }
        }
        out.truncate(start + count);
        Ok(())
    }
}

// GPT-2 contractions, optional ASCII space before letter/number/punctuation
// spans, and the trailing-whitespace negative lookahead.
fn byte_level_piece(text: &str) -> usize {
    if text.starts_with('\'') {
        for suffix in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
            if text.starts_with(suffix) {
                return suffix.len();
            }
        }
    }
    let class = |c: char| {
        if c.is_whitespace() {
            0
        } else if c.is_numeric() {
            1
        } else if c.is_alphabetic() {
            2
        } else {
            3
        }
    };
    let mut chars = text.char_indices().peekable();
    let (_, mut first) = chars.next().unwrap();
    if first == ' ' && chars.peek().is_some_and(|(_, c)| !c.is_whitespace()) {
        first = chars.next().unwrap().1;
    }
    let cat = class(first);
    let mut last = 0;
    for (i, c) in chars {
        if class(c) != cat {
            return if cat == 0 && last > 0 { last } else { i };
        }
        last = i;
    }
    text.len()
}

#[derive(Clone, Debug)]
pub struct GenerateConfig {
    pub max_new_tokens: usize,
    /// Zero selects greedy decoding.
    pub temperature: f32,
    /// Zero disables the top-k filter.
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    /// Stop IDs are retained in the returned token sequences.
    pub stop_ids: Vec<u32>,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 64,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed: 4829,
            // IDs 1 and 5 are printable characters in cache v7.
            stop_ids: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct GenerateOutput {
    pub ids: Vec<u32>,
    pub generated_ids: Vec<u32>,
    pub mean_copy_weight: f32,
    pub tokens_per_sec: f64,
}

pub(crate) struct Sampler(u64);

impl Sampler {
    pub(crate) fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed })
    }

    pub(crate) fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545f4914f6cdd1d)
    }

    pub(crate) fn sample(&mut self, probabilities: &[f32], cfg: &GenerateConfig) -> u32 {
        assert!(cfg.temperature.is_finite() && cfg.temperature >= 0.0);
        assert!((0.0..=1.0).contains(&cfg.top_p));
        let mut best = 0;
        let mut mass = 0.0f64;
        for (i, &p) in probabilities.iter().enumerate() {
            assert!(p.is_finite() && p >= 0.0, "invalid probability for ID {i}");
            mass += f64::from(p);
            if p > probabilities[best] {
                best = i;
            }
        }
        assert!(
            !probabilities.is_empty() && probabilities[best] > 0.0,
            "empty distribution"
        );
        if cfg.temperature == 0.0 || cfg.top_k == 1 || cfg.top_p == 0.0 {
            return best as u32;
        }

        let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        if cfg.temperature == 1.0 && cfg.top_k == 0 && cfg.top_p == 1.0 {
            let mut draw = u * mass;
            for (i, &p) in probabilities.iter().enumerate() {
                draw -= f64::from(p);
                if draw < 0.0 {
                    return i as u32;
                }
            }
            return best as u32;
        }
        let mut ids: Vec<_> = (0..probabilities.len())
            .filter(|&i| probabilities[i] > 0.0)
            .collect();
        let cmp = |&a: &usize, &b: &usize| {
            probabilities[b]
                .total_cmp(&probabilities[a])
                .then(a.cmp(&b))
        };
        if cfg.top_k > 0 && cfg.top_k < ids.len() {
            ids.select_nth_unstable_by(cfg.top_k, cmp);
            ids.truncate(cfg.top_k);
        }
        if cfg.top_p < 1.0 || cfg.top_k > 0 {
            ids.sort_unstable_by(cmp);
        }
        let max = probabilities[best] as f64;
        let weights: Vec<f64> = ids
            .iter()
            .map(|&i| {
                let p = probabilities[i] as f64;
                if cfg.temperature == 1.0 {
                    p
                } else {
                    (p / max).powf(1.0 / cfg.temperature as f64)
                }
            })
            .collect();
        let mut total: f64 = weights.iter().sum();
        if cfg.top_p < 1.0 {
            let limit = total * cfg.top_p as f64;
            total = 0.0;
            for (i, &p) in weights.iter().enumerate() {
                total += p;
                if total >= limit {
                    ids.truncate(i + 1);
                    break;
                }
            }
        }
        let mut draw = u * total;
        for (&id, weight) in ids.iter().zip(weights) {
            if draw < weight {
                return id as u32;
            }
            draw -= weight;
        }
        *ids.last().unwrap() as u32
    }
}

pub(crate) fn token_tensor(ids: &[u32], batch: usize, device: &Device) -> Tensor<2, Int> {
    Tensor::from_data(
        TensorData::new(
            ids.iter().map(|&i| i as i32).collect(),
            [batch, ids.len() / batch],
        ),
        device,
    )
}

pub(crate) fn linear_logits(x: Tensor<2>, weight: Tensor<2>, amp: AmpPrecision) -> Tensor<2> {
    // Keep LM-head logits in FP32 (matching copy::copy_ce_loss_chunked) to avoid
    // half-precision overflow before log_softmax.
    let (x, weight) = if amp != AmpPrecision::F32 {
        (x.cast(FloatDType::F32), weight.cast(FloatDType::F32))
    } else {
        (x, weight)
    };
    x.matmul(weight.transpose())
}

/// Normalized policy rows for one sequence, shared by decoding and the frozen
/// draft teacher. Only the requested rows and their raw Witness predecessors
/// are scored. A source at s uses the key at s-1 and the token and value at s.
pub(crate) fn mixture_rows(
    model: &KoraModel,
    h: Tensor<3>,
    layout: &DocumentLayout,
    cols: &[usize],
    amp: impl Into<AmpPrecision>,
) -> (Tensor<2>, Tensor<1>) {
    let amp = amp.into();
    let [b, t, d] = h.dims();
    let n = cols.len();
    assert!(b == 1 && n > 0 && cols.iter().all(|&q| q < t));
    let dev = h.device();
    let h = h.reshape([t, d]);
    let index = |positions: &[usize]| {
        Tensor::<1, Int>::from_data(
            TensorData::new(
                positions.iter().map(|&c| c as i32).collect(),
                [positions.len()],
            ),
            &dev,
        )
    };
    let hidden = h.clone().select(0, index(cols));
    let emb_lm = if model.output_vocab < model.vocab {
        model.emb.val().slice([0..model.output_vocab, 0..d])
    } else {
        model.emb.val()
    };
    let base = log_softmax(linear_logits(hidden.clone(), emb_lm, amp), 1);
    let Some(ptr) = &model.pointer else {
        return (base.exp(), Tensor::zeros([n], &dev));
    };
    if t == 1 || cols.iter().all(|&q| layout.rel_cpu[q] == 0) {
        return (base.exp(), Tensor::zeros([n], &dev));
    }

    let both: Vec<_> = cols
        .iter()
        .map(|q| q.saturating_sub(1))
        .chain(cols.iter().copied())
        .collect();
    let m = both.len();
    let query_h = h.clone().select(0, index(&both));
    let heads = |x: Tensor<2>| {
        let rows = x.dims()[0];
        x.reshape([rows, 2, 32]).swap_dims(0, 1)
    };
    let q = rms_norm_unit_3d(heads(ptr.q.forward_2d(query_h.clone(), amp)))
        * ptr.qn_w.val().reshape([2, 1, 32]);
    let keys = rms_norm_unit_3d(heads(ptr.k.forward_2d(h.clone(), amp)))
        * ptr.kn_w.val().reshape([2, 1, 32]);
    let k = Tensor::cat(
        vec![
            Tensor::zeros([2, 1, 32], &dev),
            keys.slice([0..2, 0..t - 1, 0..32]),
        ],
        1,
    );
    let v = heads(ptr.v.forward_2d(h, amp));
    let ctrl = ptr.head_ctrl.forward_2d(query_h, false);

    let mut legal = vec![0.0f32; m * t];
    let mut same = vec![0.0f32; m * t];
    let mut two = vec![0.0f32; m * t];
    let mut dist = vec![0.0f32; m * t];
    let mut diagonal = vec![0.0f32; m * t];
    let mut confirmed = vec![0.0f32; n * t];
    let mut counts = vec![0.0f32; m];
    let x = &layout.ids_cpu;
    let prev = &layout.prev_cpu;
    let prev2 = &layout.prev2_cpu;
    for (r, &col) in both.iter().enumerate() {
        for s in 0..=col {
            if x[col] == ptr.bos_id
                || x[s] == ptr.bos_id
                || x[s] == ptr.missing_id
                || prev[s] == ptr.missing_id
                || layout.docs_cpu[col] != layout.docs_cpu[s]
            {
                continue;
            }
            let at = r * t + s;
            legal[at] = 1.0;
            counts[r] += 1.0;
            dist[at] = ((col - s) as f32).ln_1p();
            diagonal[at] = (col == s) as u8 as f32;
            if x[col] == prev[s] && prev[s] != ptr.bos_id {
                same[at] = 1.0;
                if prev2[s] != ptr.missing_id {
                    two[at] = (prev[col] == prev2[s]) as u8 as f32;
                    if r >= n {
                        confirmed[at - n * t] = 1.0;
                    }
                }
            }
        }
    }
    let mask = |values| Tensor::<3>::from_data(TensorData::new(values, [1, m, t]), &dev);
    let legal = mask(legal);
    let present = Tensor::<2>::from_data(
        TensorData::new(counts[n..].iter().map(|&x| x.min(1.0)).collect(), [n, 1]),
        &dev,
    );
    let prev_count = Tensor::<3>::from_data(TensorData::new(counts[..n].to_vec(), [1, n, 1]), &dev);
    let confirmed = Tensor::<3>::from_data(TensorData::new(confirmed, [1, n, t]), &dev);
    let rec = ctrl
        .clone()
        .slice([0..m, 1..3])
        .transpose()
        .reshape([2, m, 1])
        .tanh()
        * 2.0;
    let self_bias = Tensor::cat(
        vec![
            ctrl.clone().slice([0..m, 3..4]).reshape([1, m, 1]),
            ptr.self_bias_1.val().reshape([1, 1, 1]).repeat_dim(1, m),
        ],
        0,
    )
    .tanh()
        * 2.0;
    let scale = ptr
        .log_scale
        .val()
        .clamp(0.125f32.ln(), 4.0f32.ln())
        .exp()
        .reshape([2, 1, 1])
        / 32.0f32.sqrt();
    let scores = q.clone().matmul(k.swap_dims(1, 2)) * scale
        + mask(same) * ptr.beta1.val().reshape([2, 1, 1])
        + mask(two) * ptr.beta2.val().reshape([2, 1, 1])
        + rec * mask(dist)
        + self_bias * mask(diagonal)
        + (legal.clone().neg() + 1.0) * -1.0e9;

    // Witness consumes the uncorrected row at (q-1, s-1), never its own output.
    let prior = scores.clone().slice([0..2, 0..n, 0..t]);
    let shift = prior.clone().detach().max_dim(2);
    let normalizer = (prior.clone() - shift.clone()).exp().sum_dim(2).log() + shift;
    let raw = (prior - normalizer).exp() * legal.clone().slice([0..1, 0..n, 0..t]);
    let shifted = Tensor::cat(
        vec![
            Tensor::zeros([2, n, 1], &dev),
            raw.slice([0..2, 0..n, 0..t - 1]),
        ],
        2,
    );
    let ratio = shifted * prev_count * confirmed.clone();
    let local = (ratio.clone().log1p() - std::f32::consts::LN_2).clamp_max(3.0) * confirmed.clone();
    let lifts = (ratio.sum_dim(2).log1p() - confirmed.sum_dim(2).log1p()).clamp(-3.0, 3.0);
    let credit = Tensor::cat(
        vec![ptr.witness0.credit.val(), ptr.witness1.credit.val()],
        0,
    )
    .reshape([2, 1, 1]);
    let corrected = scores.slice([0..2, n..m, 0..t]) + local * credit;
    let peaks = corrected.clone().max_dim(2).clamp(-1e4, 1e4) * present.clone().reshape([1, n, 1]);
    let alpha = softmax(corrected, 2) * legal.slice([0..1, n..m, 0..t]);
    let sharp = alpha.clone().max_dim(2).clamp_min(1e-6).log() * present.clone().reshape([1, n, 1]);
    let ctx = alpha.clone().matmul(v);
    let head = |z: &Tensor<3>, j: usize| {
        let width = z.dims()[2];
        z.clone()
            .slice([j..j + 1, 0..n, 0..width])
            .reshape([n, width])
    };
    let scalar = |z: Tensor<1>, j: usize| z.narrow(0, j, 1).reshape([1, 1]);
    let mut mix = ctrl.slice([n..m, 0..1]);
    for (i, stat) in [&peaks, &sharp, &lifts].into_iter().enumerate() {
        mix = mix + (head(stat, 0) - head(stat, 1)) * scalar(ptr.u_cmp.val(), i);
    }
    let verification = ptr.v5.as_ref().map(|p| {
        let c = rms_norm_unit_3d(ctx.clone());
        let phi = (q.slice([0..2, n..m, 0..32]) * c.clone() * p.w_ver.val().reshape([2, 1, 32]))
            .sum_dim(2)
            * present.clone().reshape([1, n, 1])
            / 32.0f32.sqrt();
        let psi = (head(&c, 0) * head(&c, 1) * p.w_agr.val().reshape([1, 32])).sum_dim(1)
            * present.clone()
            / 32.0f32.sqrt();
        mix = mix.clone() + head(&phi, 0) * scalar(p.v_mix.val(), 0)
            - head(&phi, 1) * scalar(p.v_mix.val(), 1);
        (p, phi, psi)
    });
    let pi = sigmoid(mix);
    let other = pi.clone().neg() + 1.0;
    let blend = |z: &Tensor<3>| pi.clone() * head(z, 0) + other.clone() * head(z, 1);
    let gate_input = Tensor::cat(vec![hidden, head(&ctx, 0), head(&ctx, 1), blend(&peaks)], 1);
    let mut gate = ptr.gate.forward_2d(gate_input, false)
        + pi.clone() * (head(&lifts, 0) * ptr.witness0.trust.val().reshape([1, 1]))
        + other.clone() * (head(&lifts, 1) * ptr.witness1.trust.val().reshape([1, 1]))
        + head(&sharp, 0) * scalar(ptr.w_sharp.val(), 0)
        + head(&sharp, 1) * scalar(ptr.w_sharp.val(), 1);
    if let Some((p, phi, psi)) = verification {
        gate = gate
            + pi.clone() * (head(&phi, 0) * scalar(p.v_gate.val(), 0))
            + other.clone() * (head(&phi, 1) * scalar(p.v_gate.val(), 1))
            + psi * p.v_agr_gate.val().reshape([1, 1]);
    }
    let guard = (base.clone().max_dim(1).detach().clamp(-12.0, 0.0) + 3.0) / 3.0;
    let lam = sigmoid(gate + guard * ptr.confidence.val().reshape([1, 1])) * present;
    let out_v = model.output_vocab as u32;
    let x_safe: Vec<u32> = x
        .iter()
        .map(|&tok| if tok < out_v { tok } else { 0 })
        .collect();
    let indices = token_tensor(&x_safe, 1, &dev).repeat_dim(0, n);
    let copy = Tensor::<2>::zeros(base.dims(), &dev).scatter(
        1,
        indices,
        blend(&alpha),
        IndexingUpdateOp::Add,
    );
    let probs = base.exp() * (lam.clone().neg() + 1.0) + copy * lam.clone();
    (probs, lam.reshape([n]))
}

pub(crate) fn prompt_window<'a>(cfg: &'a KoraConfig, ids: &'a [u32]) -> &'a [u32] {
    if ids.is_empty() {
        std::slice::from_ref(&cfg.bos_id)
    } else {
        &ids[ids.len().saturating_sub(cfg.context)..]
    }
}

/// Keep RNG draws, stop handling and statistics identical for both decoders.
pub(crate) fn sample_tokens(
    cfg: &KoraConfig,
    prompt: &[u32],
    options: &GenerateConfig,
    mut next: impl FnMut(&[u32], usize) -> (Vec<f32>, f32),
    mut on_token: impl FnMut(u32, f32) -> bool,
) -> GenerateOutput {
    let mut ids = prompt.to_vec();
    if ids.is_empty() {
        ids.push(cfg.bos_id);
    }
    let start = ids.len();
    let clock = Instant::now();
    let mut sampler = Sampler::new(options.seed);
    let mut sum = 0.0;
    for step in 0..options.max_new_tokens {
        let (probs, lam) = next(&ids, step);
        let id = sampler.sample(&probs, options);
        ids.push(id);
        sum += lam;
        if !on_token(id, lam) || options.stop_ids.contains(&id) {
            break;
        }
    }
    let count = ids.len() - start;
    GenerateOutput {
        generated_ids: ids[start..].to_vec(),
        ids,
        mean_copy_weight: sum / count.max(1) as f32,
        tokens_per_sec: count as f64 / clock.elapsed().as_secs_f64().max(1e-9),
    }
}

pub struct KoraGenerator;

impl KoraGenerator {
    /// Score the final position, retaining only the newest context window.
    pub fn next_token_probs(
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        ids: &[u32],
        amp_f16: bool,
        device: &Device,
    ) -> (Vec<f32>, f32) {
        Self::score(model, loads, cfg, rope, ids, amp_f16.into(), device)
    }

    fn score(
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        ids: &[u32],
        amp: AmpPrecision,
        device: &Device,
    ) -> (Vec<f32>, f32) {
        let ids = prompt_window(cfg, ids);
        let t = ids.len();
        assert!(t > 0 && ids.iter().all(|&i| (i as usize) < cfg.vocab));
        let layout =
            DocumentLayout::build(ids, ids, 1, t, cfg.bos_id, cfg.vocab as u32, rope, device);
        let (h, ..) = model.forward_features(
            token_tensor(ids, 1, device),
            &layout,
            loads,
            None,
            0.0,
            false,
            amp,
        );
        let (probs, lam) = mixture_rows(model, h, &layout, &[t - 1], amp);
        // Read both results in a single synchronization.
        let mut out = Tensor::cat(vec![probs.reshape([model.output_vocab]), lam], 0)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let weight = out.pop().unwrap();
        (out, weight)
    }

    #[allow(clippy::too_many_arguments)] // Same inputs as next_token_probs plus sampling options.
    pub fn generate(
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        prompt_ids: &[u32],
        gen_cfg: &GenerateConfig,
        amp_f16: bool,
        device: &Device,
    ) -> GenerateOutput {
        Self::generate_with_precision(
            model,
            loads,
            cfg,
            rope,
            prompt_ids,
            gen_cfg,
            amp_f16.into(),
            device,
        )
    }

    /// Full-prefix decoding with explicit matmul precision, including BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_precision(
        model: &KoraModel,
        loads: &KoraLoadStates,
        cfg: &KoraConfig,
        rope: &RopeTable,
        prompt_ids: &[u32],
        gen_cfg: &GenerateConfig,
        amp: AmpPrecision,
        device: &Device,
    ) -> GenerateOutput {
        sample_tokens(
            cfg,
            prompt_ids,
            gen_cfg,
            |ids, _| Self::score(model, loads, cfg, rope, ids, amp, device),
            |_, _| true,
        )
    }
}

/// Direct CLI entry point. The caller selects the device and passes flags
/// after "generate". Chat mode inserts the Kora user and assistant headers.
/// KV caching is on unless disabled with `--no-kv-cache`. Precision defaults
/// to FP32 and can be set with `--precision auto|f32|f16|bf16`.
pub fn run_generate_cli(device: Device, flags: &[String]) -> Result<GenerateOutput, String> {
    use crate::config::ArchMode;
    use crate::kbin::{KbinArchive, load_pytorch_weights_strict};

    let mut cfg = KoraConfig::mini(ArchMode::Full);
    let mut sampling = GenerateConfig::default();
    let mut context = None;
    let mut checkpoint = None;
    let mut tokenizer = None;
    let mut prompt = "";
    let mut chat = false;
    let mut show_specials = false;
    let mut vstack = false;
    let mut mhc_ortho = false;
    let mut bounded_relu2 = false;
    let mut fine_moe_top4 = false;
    let mut hybrid_deltanet = false;
    let mut loop_core = false;
    let mut loop_passes = 1usize;
    let mut deltanet_kda = false;
    let mut shared_global_kv = false;
    let mut zero_centered_rms = false;
    let mut no_e2 = false;
    let mut no_sembank = false;
    let mut amp = AmpPrecision::F32;
    let mut use_kv_cache = true;
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        let mut next = || {
            it.next()
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        macro_rules! value {
            () => {
                next()?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?
            };
        }
        match flag.as_str() {
            "--preset" => {
                cfg =
                    match next()? {
                        "mini" => KoraConfig::mini(ArchMode::Full),
                        "25m" | "arena25m" => KoraConfig::arena_25m(ArchMode::Full, 1024),
                        "25m-v4" | "arena25m-v4" => KoraConfig::arena_25m_v4(ArchMode::Full, 1024),
                        "510m" | "flagship510m" => KoraConfig::flagship_510m(ArchMode::Full, 4096),
                        "510m-v4" | "flagship510m-v4" => {
                            KoraConfig::flagship_510m_v4(ArchMode::Full, 4096)
                        }
                        _ => return Err(
                            "expected mini, arena25m, arena25m-v4, flagship510m or flagship510m-v4"
                                .into(),
                        ),
                    }
            }
            "--checkpoint" | "--ckpt" | "--resume-ckpt" => checkpoint = Some(Path::new(next()?)),
            "--tokenizer" => tokenizer = Some(Path::new(next()?)),
            "--prompt" => prompt = next()?,
            "--context" | "--seq" => context = Some(value!()),
            "--max-new-tokens" | "--max-tokens" => sampling.max_new_tokens = value!(),
            "--temperature" => sampling.temperature = value!(),
            "--top-k" => sampling.top_k = value!(),
            "--top-p" => sampling.top_p = value!(),
            "--seed" => sampling.seed = value!(),
            "--stop-id" => sampling.stop_ids.push(value!()),
            "--greedy" => sampling.temperature = 0.0,
            "--vstack" => vstack = true,
            "--mhc-ortho" => mhc_ortho = true,
            "--bounded-relu2" => bounded_relu2 = true,
            "--fine-moe-top4" => fine_moe_top4 = true,
            "--hybrid-deltanet" => hybrid_deltanet = true,
            "--loop-core" => {
                loop_core = true;
                loop_passes = loop_passes.max(2);
            }
            "--loop-passes" => {
                loop_passes = value!();
                loop_core = loop_passes > 1;
            }
            "--deltanet-kda" => {
                deltanet_kda = true;
                hybrid_deltanet = true;
            }
            "--shared-global-kv" => {
                shared_global_kv = true;
                hybrid_deltanet = true;
            }
            "--zero-centered-rms" => zero_centered_rms = true,
            "--no-e2" => no_e2 = true,
            "--no-sembank" | "--lean-v5" => {
                no_sembank = true;
                no_e2 = true;
            }
            "--chat" => chat = true,
            "--show-specials" => show_specials = true,
            "--kv-cache" => use_kv_cache = true,
            "--no-kv-cache" => use_kv_cache = false,
            "--amp" => amp = AmpPrecision::F16,
            "--f32" => amp = AmpPrecision::F32,
            "--precision" => {
                let value = next()?;
                amp = if value.trim().eq_ignore_ascii_case("auto") {
                    AmpPrecision::resolve_auto(&device)
                } else {
                    AmpPrecision::parse(value)?
                };
            }
            _ => return Err(format!("unknown generate option {flag}")),
        }
    }
    let path = checkpoint.ok_or("generate requires --checkpoint FILE.kbin")?;
    if !device.supports_dtype(amp.operand()) {
        return Err(format!(
            "device does not support requested {} precision",
            amp.as_str()
        ));
    }
    if vstack {
        cfg = cfg.with_vstack(true);
    }
    if mhc_ortho {
        cfg = cfg.with_mhc_ortho(true);
    }
    if bounded_relu2 {
        cfg = cfg.with_bounded_relu2(true);
    }
    if fine_moe_top4 {
        cfg = cfg.with_fine_moe_top4();
    }
    if hybrid_deltanet {
        cfg = cfg.with_hybrid_deltanet(true);
    }
    if loop_passes == 0 {
        return Err("--loop-passes must be >= 1".into());
    }
    if loop_passes > 1 {
        cfg = cfg.with_loop_passes(loop_passes);
    } else if loop_core {
        cfg = cfg.with_loop_core(true);
    }
    if deltanet_kda {
        cfg = cfg.with_deltanet_kda(true);
    }
    if shared_global_kv {
        cfg = cfg.with_shared_global_kv(true);
    }
    if zero_centered_rms {
        cfg = cfg.with_zero_centered_rms(true);
    }
    if no_sembank {
        cfg = cfg.with_no_sembank(true);
    } else if no_e2 {
        cfg = cfg.with_no_e2();
    }
    cfg.context = context.unwrap_or(cfg.context);
    cfg.validate();
    if cfg.context == 0
        || !sampling.temperature.is_finite()
        || sampling.temperature < 0.0
        || !(0.0..=1.0).contains(&sampling.top_p)
        || sampling.stop_ids.iter().any(|&i| i as usize >= cfg.vocab)
    {
        return Err("invalid generation context, temperature, top-p or stop ID".into());
    }
    let tok = match tokenizer {
        Some(file) => BpeTokenizer::from_file(file)?,
        None if cfg.vocab == 128 => BpeTokenizer::mini_ascii(),
        None if cfg.vocab == crate::data::VOCAB_SIZE => {
            BpeTokenizer::from_file(crate::data::default_cache_dir().join("tokenizer.json"))?
        }
        None => return Err("supply the checkpoint's --tokenizer FILE.json".into()),
    };
    let chat_vocab = CONTROLS
        .iter()
        .enumerate()
        .all(|(i, s)| tok.special_id(s) == Some(i as u32));
    let external_bos = cfg.bos_id as usize == tok.vocab_size();
    if tok.vocab_size() + usize::from(external_bos) != cfg.vocab
        || tok.special_id(CONTROLS[0]) != Some(cfg.bos_id)
        || (chat && !chat_vocab)
    {
        return Err("tokenizer and model vocabulary or chat controls do not match".into());
    }
    let body = tok.try_encode(prompt)?;
    let mut ids = Vec::new();
    if chat {
        if body.is_empty() || body.iter().any(|&i| i <= crate::posttrain::SPECIAL_END) {
            return Err(
                "chat requires nonempty user content without role or boundary tokens".into(),
            );
        }
        ids.extend([cfg.bos_id, crate::posttrain::SPECIAL_USER]);
        ids.extend(body);
        ids.extend([
            crate::posttrain::SPECIAL_END,
            crate::posttrain::SPECIAL_ASSISTANT,
        ]);
    } else {
        if body.first() != Some(&cfg.bos_id) {
            ids.push(cfg.bos_id);
        }
        ids.extend(body);
    }
    if sampling.stop_ids.is_empty() {
        if chat_vocab {
            sampling
                .stop_ids
                .extend([crate::posttrain::SPECIAL_EOS, crate::posttrain::SPECIAL_END]);
        } else if external_bos {
            sampling.stop_ids.push(cfg.bos_id);
        }
    }
    let archive = KbinArchive::load(path)?;
    if archive
        .tensors
        .get("weight:emb.weight")
        .is_none_or(|t| t.shape != [cfg.vocab, cfg.d])
    {
        return Err("checkpoint embedding does not match the selected preset".into());
    }
    let mut model = KoraModel::new(&cfg, &device);
    let mut loads = KoraLoadStates::new(&cfg, &device);
    load_pytorch_weights_strict(&archive, &mut model, &mut loads, &device)?;
    drop(archive);
    let rope = RopeTable::new(&cfg);
    let output = if use_kv_cache {
        KvCachedGenerator::generate(&model, &loads, &cfg, &rope, &ids, &sampling, amp, &device)
    } else {
        KoraGenerator::generate_with_precision(
            &model, &loads, &cfg, &rope, &ids, &sampling, amp, &device,
        )
    };
    println!(
        "{}",
        tok.decode_with_specials(&output.generated_ids, show_specials)
    );
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchMode;

    #[test]
    fn generate_cli_accepts_cache_and_precision_flags() {
        let dev = Device::flex();
        for precision in ["auto", "f32", "f16", "bf16"] {
            let flags = [
                "--amp",
                "--f32",
                "--no-kv-cache",
                "--kv-cache",
                "--precision",
                precision,
            ]
            .map(str::to_owned);
            assert_eq!(
                run_generate_cli(dev.clone(), &flags).unwrap_err(),
                "generate requires --checkpoint FILE.kbin"
            );
        }
        let invalid = ["--precision", "int8"].map(str::to_owned);
        assert!(
            run_generate_cli(dev, &invalid)
                .unwrap_err()
                .contains("invalid precision")
        );
    }

    #[test]
    fn generate_cli_cached_and_uncached_match_on_mini_checkpoint() {
        let checkpoint = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/mini_510m_ref.kbin");
        if !checkpoint.is_file() {
            return;
        }
        let run = |extra: &[&str]| {
            let mut flags = vec![
                "--checkpoint".into(),
                checkpoint.to_string_lossy().into_owned(),
                "--prompt".into(),
                "Hello".into(),
                "--greedy".into(),
                "--max-tokens".into(),
                "3".into(),
            ];
            flags.extend(extra.iter().map(|s| s.to_string()));
            run_generate_cli(Device::flex(), &flags).unwrap()
        };
        for (precision, plain_flags) in [
            ("auto", &["--no-kv-cache", "--f32"][..]),
            ("f16", &["--no-kv-cache", "--amp"][..]),
            ("bf16", &["--no-kv-cache", "--precision", "bf16"][..]),
        ] {
            let cached = run(&["--precision", precision]);
            let plain = run(plain_flags);
            assert_eq!(cached.ids, plain.ids, "precision={precision}");
            assert!((cached.mean_copy_weight - plain.mean_copy_weight).abs() < 1e-5);
        }
    }

    #[test]
    fn generate_cli_hybrid_loop2_loads_and_matches_cache_and_rejects_missing_flags() {
        let dev = Device::flex();
        dev.seed(4829);
        let cfg = KoraConfig::mini(ArchMode::Full)
            .with_hybrid_deltanet(true)
            .with_loop_passes(2);
        let model = KoraModel::new(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let path =
            std::env::temp_dir().join(format!("kora_gen_hybrid_loop2_{}.kbin", std::process::id()));
        crate::kbin::save_pytorch_weights(&model, &loads, &path).unwrap();
        let path_str = path.to_string_lossy().into_owned();

        let missing = run_generate_cli(
            dev.clone(),
            &[
                "--ckpt".into(),
                path_str.clone(),
                "--prompt".into(),
                "Hello".into(),
                "--greedy".into(),
                "--max-tokens".into(),
                "4".into(),
            ],
        );
        let missing_loop = run_generate_cli(
            dev.clone(),
            &[
                "--ckpt".into(),
                path_str.clone(),
                "--hybrid-deltanet".into(),
                "--prompt".into(),
                "Hello".into(),
                "--greedy".into(),
                "--max-tokens".into(),
                "4".into(),
            ],
        );
        let cached = run_generate_cli(
            dev.clone(),
            &[
                "--ckpt".into(),
                path_str.clone(),
                "--hybrid-deltanet".into(),
                "--loop-passes".into(),
                "2".into(),
                "--prompt".into(),
                "Hello".into(),
                "--greedy".into(),
                "--max-tokens".into(),
                "4".into(),
            ],
        );
        let plain = run_generate_cli(
            dev,
            &[
                "--ckpt".into(),
                path_str,
                "--hybrid-deltanet".into(),
                "--loop-passes".into(),
                "2".into(),
                "--no-kv-cache".into(),
                "--prompt".into(),
                "Hello".into(),
                "--greedy".into(),
                "--max-tokens".into(),
                "4".into(),
            ],
        );
        let _ = std::fs::remove_file(&path);

        assert!(
            missing.is_err(),
            "loading Hybrid-Loop2 without flags must fail"
        );
        assert!(
            missing_loop.is_err(),
            "loading Hybrid-Loop2 without --loop-passes must fail"
        );
        let cached = cached.unwrap();
        let plain = plain.unwrap();
        assert_eq!(cached.ids, plain.ids);
        assert!((cached.mean_copy_weight - plain.mean_copy_weight).abs() < 1e-5);
    }

    #[test]
    fn decode_preserving_think_keeps_only_reasoning_controls() {
        let tok = BpeTokenizer::mini_ascii();
        let expected = "<think>abc</think>def";
        for text in [
            expected,
            "<|bos|><think>abc</think>def<|end|>",
            "<|assistant|><think>abc</think>def<|eos|>",
        ] {
            let ids = tok.try_encode(text).unwrap();
            assert_eq!(tok.decode_preserving_think(&ids), expected);
            assert_eq!(tok.decode(&ids), "abcdef");
            assert_eq!(tok.decode_with_specials(&ids, true), text);
        }
        assert!(tok.try_encode("\u{20ac}").is_err());
    }

    #[test]
    fn byte_table_and_both_merge_formats_without_cache() {
        let alphabet = byte_alphabet();
        let vocab = alphabet
            .iter()
            .enumerate()
            .map(|(i, &c)| format!(r#""\u{:04x}":{i}"#, c as u32))
            .collect::<Vec<_>>()
            .join(",");
        let text = format!(
            r#"{{
            "decoder":{{"type":"ByteLevel"}},
            "model":{{"type":"BPE","vocab":{{{vocab},"ab":256,"bc":257,"abc":258}},
                "merges":[["a","b"],"b c","ab c"]}},
            "added_tokens":[{{"id":259,"content":"<tag>","special":true}}]
        }}"#
        );
        let tok = BpeTokenizer::from_json(&text).unwrap();
        assert_eq!(tok.encode("abcab<tag>bc"), [258, 256, 259, 257]);
        assert_eq!(tok.decode(&[258, 256, 259, 257]), "abcabbc");
        assert_eq!(tok.decode(&[0xe2, 0x82, 0xac]), "\u{20ac}");
        assert_eq!(tok.decode(&[0xf0]), "\u{fffd}");
        assert_eq!(tok.encode(" \n\t"), [32, 10, 9]);
        assert!(BpeTokenizer::from_json(&text.replace("ab c", "ab X")).is_err());
    }

    #[test]
    fn cache_v7_bytelevel_ids_and_roundtrip() {
        let path = crate::data::default_cache_dir().join("tokenizer.json");
        if !path.is_file() {
            return;
        }
        let tok = BpeTokenizer::from_file(path).unwrap();
        assert_eq!(tok.vocab_size(), 16384);
        assert_eq!(tok.encode("Hello, world!"), [12986, 11, 963, 0]);
        assert_eq!(
            tok.encode(" A12  34?!\n"),
            [338, 16, 17, 256, 18, 19, 13496, 198]
        );
        assert_eq!(tok.encode("  \n\t   test "), [256, 975, 256, 788, 220]);
        assert_eq!(
            tok.encode("I'm we're DON'T foo_2() = 0.3"),
            [
                40, 8374, 419, 2097, 448, 1240, 6, 51, 12042, 62, 17, 563, 340, 220, 15, 13, 18
            ]
        );
        assert_eq!(tok.decode(&[16384, 0, 1, 2]), "!\"#");
        for text in [
            "",
            "Hello, world!",
            "<|bos|> is plain text in cache v7",
            "a\t b\r\n  !\0",
            "\u{ea} \u{6771}\u{4eac} \u{1f41d}",
            "  let a = 123;\n",
        ] {
            assert_eq!(tok.decode(&tok.encode(text)), text);
        }
    }

    #[test]
    fn flagship_specials_and_bytelevel() {
        let path = Path::new(file!())
            .parent()
            .unwrap()
            .join("../../kora_data_pipeline/tokenizer_510m.json");
        if !path.is_file() {
            return;
        }
        let tok = BpeTokenizer::from_file(path).unwrap();
        assert_eq!(tok.vocab_size(), 32768);
        assert_eq!(tok.encode(&CONTROLS.concat()), [0, 1, 2, 3, 4, 5, 6, 7]);
        let text = "<|bos|><|user|>Hello, 12!<|end|><|assistant|><think>x</think><|end|>";
        let ids = tok.encode(text);
        assert_eq!(ids, [0, 3, 14389, 19, 228, 24, 25, 8, 5, 4, 6, 95, 7, 5]);
        assert_eq!(tok.decode_with_specials(&ids, true), text);
        assert_eq!(tok.decode(&ids), "Hello, 12!x");
        assert_eq!(
            tok.encode("\u{ea} \u{6771}\u{4eac} \u{1f41d}"),
            [27827, 31789, 259, 117, 22133, 113, 13119, 246, 259]
        );
    }

    #[test]
    fn greedy_top_k_and_nucleus_are_seeded() {
        let p = [0.05, 0.25, 0.1, 0.6];
        let draws = |temperature, top_k, top_p, seed| {
            let config = GenerateConfig {
                temperature,
                top_k,
                top_p,
                seed,
                ..Default::default()
            };
            let mut rng = Sampler::new(seed);
            (0..100)
                .map(|_| rng.sample(&p, &config))
                .collect::<Vec<_>>()
        };
        assert_eq!(draws(0.0, 0, 1.0, 0), vec![3; 100]);
        assert_eq!(draws(1.0, 0, 0.55, 1), vec![3; 100]);
        let k = draws(1.0, 2, 1.0, 4829);
        assert_eq!(k, draws(1.0, 0, 0.8, 4829));
        assert!(k.contains(&1) && k.contains(&3) && k.iter().all(|i| matches!(i, 1 | 3)));
        assert_eq!(draws(0.8, 3, 0.95, 0), draws(0.8, 3, 0.95, 0));
        assert_ne!(k, draws(1.0, 2, 1.0, 4830));
    }

    #[test]
    fn live_mixture_matches_target_mass_and_guard() {
        let dev = Device::flex();
        dev.seed(4829);
        let ids = [0, 68, 11, 0, 15, 17, 19, 15, 17, 19, 15, 17];
        let t = ids.len();
        for vstack in [false, true] {
            let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(vstack);
            let model = KoraModel::new(&cfg, &dev);
            let loads = KoraLoadStates::new(&cfg, &dev);
            let rope = RopeTable::new(&cfg);
            let (probs, lam) =
                KoraGenerator::next_token_probs(&model, &loads, &cfg, &rope, &ids, false, &dev);
            assert!(lam > 0.0 && lam < 1.0);
            assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            let greedy = GenerateConfig {
                temperature: 0.0,
                max_new_tokens: 3,
                ..Default::default()
            };
            let first = Sampler::new(0).sample(&probs, &greedy);
            let gen_cfg = GenerateConfig {
                stop_ids: vec![first],
                ..greedy
            };
            let out =
                KoraGenerator::generate(&model, &loads, &cfg, &rope, &ids, &gen_cfg, false, &dev);
            assert_eq!(out.generated_ids, [first]);
            assert_eq!(&out.ids[..t], &ids);
            assert!((out.mean_copy_weight - lam).abs() < 1e-5);
            assert!(out.tokens_per_sec.is_finite() && out.tokens_per_sec > 0.0);
            let layout = DocumentLayout::build(&ids, &ids, 1, t, 0, cfg.vocab as u32, &rope, &dev);
            let (h, ..) = model.forward_features(
                token_tensor(&ids, 1, &dev),
                &layout,
                &loads,
                None,
                0.0,
                false,
                false,
            );
            let base = log_softmax(
                h.clone()
                    .reshape([t, cfg.d])
                    .matmul(model.emb.val().transpose()),
                1,
            )
            .slice([t - 1..t, 0..cfg.vocab])
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
            let guard = (base
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
                .clamp(-12.0, 0.0)
                + 3.0)
                / 3.0;
            let mut expected: Vec<f32> = base.iter().map(|p| p.exp() * (1.0 - lam)).collect();
            for id in [15, 17, 19, 68] {
                let ptr = model.pointer.as_ref().unwrap().forward(
                    h.clone(),
                    &vec![id; t],
                    &layout,
                    false,
                    false,
                );
                let gate = ptr.pre_gate.slice([0..1, t - 1..t]).into_scalar::<f32>()
                    + guard * ptr.guard_weight.into_scalar::<f32>();
                assert!((lam - 1.0 / (1.0 + (-gate).exp())).abs() < 1e-5);
                let mass = ptr.target_mass.slice([0..1, t - 1..t]).into_scalar::<f32>();
                if id == 68 {
                    assert_eq!(mass, 0.0);
                }
                expected[id as usize] += lam * mass;
            }
            assert!(
                expected
                    .iter()
                    .zip(&probs)
                    .all(|(a, b)| (a - b).abs() < 1e-5)
            );
            let (bos, weight) =
                KoraGenerator::next_token_probs(&model, &loads, &cfg, &rope, &[0], false, &dev);
            assert_eq!(weight, 0.0);
            assert!((bos.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
    }
}
