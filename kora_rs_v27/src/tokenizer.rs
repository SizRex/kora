//! Native ByteLevel BPE for the Wave 11 vocabulary and Kora dialogue vocabulary.
use anyhow::{Context, Result, bail, ensure};
use kora_rs_v27::format::Image;
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;
use unicode_general_category::{GeneralCategory as G, get_general_category};

pub const SPECIAL: [&str; 8] = [
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<think>",
    "</think>",
];
#[derive(Clone, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Deserialize)]
struct Bpe {
    vocab: HashMap<String, usize>,
    merges: Vec<Merge>,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Merge {
    Pair([String; 2]),
    Legacy(String),
}

pub struct Tokenizer {
    bytes: [usize; 256],
    decode: Vec<Vec<u8>>,
    ranks: HashMap<(usize, usize), (usize, usize)>,
    isolated: bool,
    prefix: bool,
    regex: bool,
    bos: usize,
    miniature: bool,
}

fn alphabet() -> [char; 256] {
    let mut next = 256;
    std::array::from_fn(|b| match b {
        33..=126 | 161..=172 | 174..=255 => char::from(b as u8),
        _ => {
            next += 1;
            char::from_u32(next - 1).unwrap()
        }
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Letter,
    Number,
    Space,
    Punct,
}
fn kind(c: char) -> Kind {
    match get_general_category(c) {
        G::LowercaseLetter
        | G::UppercaseLetter
        | G::OtherLetter
        | G::TitlecaseLetter
        | G::ModifierLetter => Kind::Letter,
        G::DecimalNumber | G::OtherNumber | G::LetterNumber => Kind::Number,
        _ if c.is_whitespace() => Kind::Space,
        _ => Kind::Punct,
    }
}

/// ByteLevel contractions, optional leading ASCII space and trailing whitespace.
/// Isolated numeric spans are split before the regular expression is applied.
fn pieces(text: &str, isolated: bool, mut emit: impl FnMut(&str)) {
    let mut chars: Vec<_> = text.char_indices().map(|(i, c)| (i, c, kind(c))).collect();
    let len = chars.len();
    chars.push((text.len(), '\0', Kind::Space));
    let mut i = 0;
    while i < len {
        let start = i;
        let (off, c, k) = chars[i];
        if isolated && k == Kind::Number {
            i += 1;
        } else if let Some(s) = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
            .iter()
            .find(|s| c == '\'' && text[off..].starts_with(**s))
        {
            i += s.len();
        } else if k == Kind::Space
            && !(c == ' '
                && chars[i + 1].2 != Kind::Space
                && (!isolated || chars[i + 1].2 != Kind::Number))
        {
            while i < len && chars[i].2 == Kind::Space {
                i += 1;
            }
            if i - start > 1 && i < len && (!isolated || chars[i].2 != Kind::Number) {
                i -= 1;
            }
        } else {
            if c == ' ' {
                i += 1;
            }
            let kk = chars[i].2;
            while i < len && chars[i].2 == kk {
                i += 1;
            }
        }
        emit(&text[off..chars[i].0]);
    }
}

impl Tokenizer {
    pub fn load(path: &Path, image: &Image) -> Result<Self> {
        let raw = std::fs::read(path).context("read tokenizer")?;
        if let Some(expected) = image.tokenizer_sha256() {
            ensure!(
                format!("{:x}", Sha256::digest(&raw)) == expected,
                "tokenizer SHA-256 mismatch"
            );
        }
        let c = image.config();
        Self::parse(&raw, c.vocab_size, c.bos_id)
    }

    fn parse(raw: &[u8], vocab: usize, bos: usize) -> Result<Self> {
        let mut f: Value = serde_json::from_slice(raw)?;
        let mut bytes = [usize::MAX; 256];
        let mut decode = vec![Vec::new(); vocab];
        if f["format"] == "mini-ascii-v1" {
            ensure!(
                vocab == 128 && bos == 0 && f["special"] == serde_json::json!(SPECIAL),
                "invalid mini fixture"
            );
            for (i, s) in SPECIAL.iter().enumerate() {
                decode[i] = s.as_bytes().to_vec();
            }
            for (i, b) in (32u8..=126).chain(*b"\n\t").enumerate() {
                bytes[b as usize] = 8 + i;
                decode[8 + i] = vec![b];
            }
            if let Some(extra) = f["extra"].as_array() {
                ensure!(extra.len() <= vocab - 105, "invalid mini extra tokens");
                for (i, s) in extra.iter().enumerate() {
                    decode[105 + i] = s
                        .as_str()
                        .context("invalid extra token")?
                        .as_bytes()
                        .to_vec();
                }
            }
            for b in &mut decode {
                if b.is_empty() {
                    b.push(b'?');
                }
            }
            return Ok(Self {
                bytes,
                decode,
                ranks: HashMap::new(),
                isolated: false,
                prefix: false,
                regex: false,
                bos,
                miniature: true,
            });
        }
        let pre = &f["pre_tokenizer"];
        let isolated = pre["type"] == "Sequence";
        let level = if isolated {
            let parts = pre["pretokenizers"]
                .as_array()
                .context("missing pretokenizers")?;
            ensure!(
                parts.len() == 2
                    && parts[0]["type"] == "Split"
                    && parts[0]["pattern"]["Regex"] == r"\p{N}"
                    && parts[0]["behavior"] == "Isolated"
                    && parts[0]["invert"] != true,
                "unsupported pre-tokenizer sequence"
            );
            &parts[1]
        } else {
            pre
        };
        let prefix = level["add_prefix_space"] == true;
        let regex = level["use_regex"] != false;
        ensure!(
            level["type"] == "ByteLevel"
                && f["normalizer"].is_null()
                && f["decoder"]["type"] == "ByteLevel"
                && (!isolated || (regex && !prefix)),
            "expected Kora ByteLevel tokenizer"
        );
        let m = &f["model"];
        ensure!(
            m["type"] == "BPE"
                && m["dropout"].as_f64().unwrap_or(0.) == 0.
                && m["ignore_merges"] != true
                && m["byte_fallback"] != true
                && m["continuing_subword_prefix"]
                    .as_str()
                    .unwrap_or("")
                    .is_empty()
                && m["end_of_word_suffix"].as_str().unwrap_or("").is_empty(),
            "unsupported BPE settings"
        );
        if let Some(extra) = f["added_tokens"].as_array() {
            for row in extra {
                let id = row["id"].as_u64().context("bad added token")? as usize;
                ensure!(
                    bos == 0
                        && id < 8
                        && row["content"] == SPECIAL[id]
                        && row["lstrip"] != true
                        && row["rstrip"] != true
                        && row["single_word"] != true,
                    "unsupported added token"
                );
            }
        }
        let Bpe { vocab: map, merges } = serde_json::from_value(f["model"].take())?;
        ensure!(map.len() == vocab, "tokenizer vocabulary size mismatch");
        if bos == 0 {
            for (id, s) in SPECIAL.iter().enumerate() {
                ensure!(map.get(*s) == Some(&id), "invalid control ID");
            }
        }
        let mut reverse = HashMap::new();
        for (i, ch) in alphabet().into_iter().enumerate() {
            bytes[i] = *map
                .get(&ch.to_string())
                .context("incomplete byte alphabet")?;
            reverse.insert(ch, i as u8);
        }
        for (s, &id) in &map {
            ensure!(
                !s.is_empty() && id < vocab && decode[id].is_empty(),
                "duplicate or invalid BPE ID"
            );
            decode[id] = if bos == 0 && id < 8 {
                s.as_bytes().to_vec()
            } else {
                s.chars()
                    .map(|c| reverse.get(&c).copied().context("invalid byte code"))
                    .collect::<Result<_>>()?
            };
        }
        let mut ranks = HashMap::with_capacity(merges.len());
        let id = |s: &str| map.get(s).copied().context("unknown BPE merge token");
        for (rank, rule) in merges.into_iter().enumerate() {
            let (a, b) = match &rule {
                Merge::Pair([a, b]) => (a.as_str(), b.as_str()),
                Merge::Legacy(s) => s.split_once(' ').context("invalid legacy merge")?,
            };
            let pair = (id(a)?, id(b)?);
            let dest = id(&format!("{a}{b}"))?;
            ensure!(
                ranks.insert(pair, (rank, dest)).is_none(),
                "duplicate BPE merge"
            );
        }
        Ok(Self {
            bytes,
            decode,
            ranks,
            isolated,
            prefix,
            regex,
            bos,
            miniature: false,
        })
    }

    /// The heap contains candidate adjacent merges. Removed links invalidate
    /// stale entries, and the original offset resolves identical ranks.
    fn piece(&self, s: &str, output: &mut Vec<usize>) {
        let n = s.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            output.push(self.bytes[s.as_bytes()[0] as usize]);
            return;
        }
        let mut ids: Vec<_> = s.bytes().map(|b| self.bytes[b as usize]).collect();
        let mut next: Vec<_> = (1..=n).collect();
        let mut prev: Vec<_> = (0..n).map(|p| p.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let push = |i: usize, ids: &[usize], next: &[usize], heap: &mut BinaryHeap<_>| {
            if i < n
                && next[i] < n
                && let Some(&(rank, to)) = self.ranks.get(&(ids[i], ids[next[i]]))
            {
                heap.push(Reverse((rank, i, to)));
            }
        };
        for i in 0..n {
            push(i, &ids, &next, &mut heap);
        }
        while let Some(Reverse((rank, i, to))) = heap.pop() {
            let j = next[i];
            if j == n || self.ranks.get(&(ids[i], ids[j])) != Some(&(rank, to)) {
                continue;
            }
            ids[i] = to;
            next[i] = next[j];
            if next[i] < n {
                prev[next[i]] = i;
            }
            next[j] = n;
            push(prev[i], &ids, &next, &mut heap);
            push(i, &ids, &next, &mut heap);
        }
        let mut i = 0;
        while i < n {
            output.push(ids[i]);
            i = next[i];
        }
    }

    pub fn encode(&self, text: &str) -> Result<Vec<usize>> {
        ensure!(text.len() <= 1_048_576, "prompt exceeds one MiB");
        if self.bos == 0 {
            ensure!(
                !SPECIAL[..6].iter().any(|marker| text.contains(marker)),
                "reserved role or boundary in input"
            );
        }
        if self.miniature {
            return text
                .bytes()
                .map(|b| {
                    let v = self.bytes[b as usize];
                    ensure!(v != usize::MAX, "unrecognized mini input");
                    Ok(v)
                })
                .collect();
        }
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let next = if self.bos == 0 {
                SPECIAL
                    .iter()
                    .enumerate()
                    .filter_map(|(id, s)| rest.find(s).map(|p| (p, id)))
                    .min()
            } else {
                None
            };
            let end = next.map_or(rest.len(), |r| r.0);
            let mut segment = &rest[..end];
            let prefixed;
            if self.prefix && !segment.is_empty() && !segment.starts_with(' ') {
                prefixed = format!(" {segment}");
                segment = &prefixed;
            }
            if self.regex {
                pieces(segment, self.isolated, |s| self.piece(s, &mut out));
            } else {
                self.piece(segment, &mut out);
            }
            if let Some((at, id)) = next {
                ensure!(id >= 6, "reserved role or boundary in input");
                out.push(id);
                rest = &rest[at + SPECIAL[id].len()..];
            } else {
                break;
            }
        }
        Ok(out)
    }

    pub fn prompt(&self, text: &str) -> Result<Vec<usize>> {
        let mut ids = vec![self.bos];
        ids.extend(self.encode(text)?);
        Ok(ids)
    }

    pub fn chat(&self, messages: &[Message]) -> Result<Vec<usize>> {
        let mut ids = vec![self.bos];
        let mut transcript = String::new();
        let mut user_turn = true;
        for (i, m) in messages.iter().enumerate() {
            let (tag, label) = match m.role.as_str() {
                "system" if i == 0 => (2, "System"),
                "user" if user_turn => {
                    user_turn = false;
                    (3, "User")
                }
                "assistant" if !user_turn => {
                    user_turn = true;
                    (4, "Assistant")
                }
                _ => bail!(
                    "expected an optional system message and alternating user and assistant roles"
                ),
            };
            ensure!(!m.content.is_empty(), "empty message");
            if self.bos == 0 {
                ids.push(tag);
                ids.extend(self.encode(&m.content)?);
                ids.push(5);
            } else {
                transcript.push_str(label);
                transcript.push_str(": ");
                transcript.push_str(&m.content);
                transcript.push('\n');
            }
        }
        ensure!(!user_turn, "chat generation requires a final user message");
        if self.bos == 0 {
            ids.push(4);
        } else {
            transcript.push_str("Assistant:");
            ids.extend(self.encode(&transcript)?);
        }
        Ok(ids)
    }
    pub fn token(&self, id: usize) -> &[u8] {
        &self.decode[id]
    }
    pub fn is_stop(&self, id: usize) -> bool {
        self.bos == 0 && id <= 5
    }
    pub fn text(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if self.is_stop(id) {
                break;
            }
            bytes.extend_from_slice(self.token(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pretoken_boundaries() {
        let mut parts = Vec::new();
        pieces("It's  a 24 ½\n\n  café?!", true, |s| {
            parts.push(s.to_string())
        });
        assert_eq!(
            parts,
            [
                "It", "'s", " ", " a", " ", "2", "4", " ", "½", "\n\n ", " café", "?!"
            ]
        );
        parts.clear();
        pieces(" 123 abc", false, |s| parts.push(s.to_string()));
        assert_eq!(parts, [" 123", " abc"]);
    }
}
