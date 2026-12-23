//! Byte-level BPE used by kora_data.fit. Split Unicode numbers before the
//! GPT-2 pre-tokenizer. Ordinary text cannot inject dialogue control tokens.
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use unicode_general_category::{GeneralCategory as G, get_general_category};

pub const BOS: u32 = 0;
pub const SYSTEM: u32 = 2;
pub const USER: u32 = 3;
pub const ASSISTANT: u32 = 4;
pub const END: u32 = 5;
pub const STOPS: [u32; 6] = [0, 1, 2, 3, 4, 5];
const SPECIAL: [&str; 8] = [
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<think>",
    "</think>",
];

#[derive(Deserialize)]
struct File {
    model: Bpe,
    pre_tokenizer: serde_json::Value,
    normalizer: Option<serde_json::Value>,
    decoder: serde_json::Value,
}
#[derive(Deserialize)]
struct Bpe {
    r#type: String,
    vocab: HashMap<String, u32>,
    merges: Vec<Merge>,
    dropout: Option<f64>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    #[serde(default)]
    ignore_merges: bool,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Merge {
    Pair([String; 2]),
    Legacy(String),
}

pub struct Tokenizer {
    bytes: [u32; 256],
    decode: Vec<Vec<u8>>,
    ranks: HashMap<(u32, u32), (u32, u32)>,
}

fn alphabet() -> [char; 256] {
    let mut extra = 256;
    std::array::from_fn(|b| match b {
        33..=126 | 161..=172 | 174..=255 => char::from(b as u8),
        _ => {
            extra += 1;
            char::from_u32(extra - 1).unwrap()
        }
    })
}

#[derive(PartialEq, Eq, Clone, Copy)]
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

// Recognize the ByteLevel regex without look-ahead dependencies. Each number
// is an independent span, so whitespace before a number is trailing whitespace.
fn pieces(text: &str, mut emit: impl FnMut(&str)) {
    let mut chars: Vec<_> = text.char_indices().map(|(i, c)| (i, c, kind(c))).collect();
    let len = chars.len();
    chars.push((text.len(), '\0', Kind::Number));
    let mut i = 0;
    while i < len {
        let start = i;
        let (off, c, k) = chars[i];
        if k == Kind::Number {
            i += 1;
        } else if let Some(s) = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
            .iter()
            .find(|s| c == '\'' && text[off..].starts_with(**s))
        {
            i += s.len();
        } else if k == Kind::Space
            && !(c == ' ' && matches!(chars[i + 1].2, Kind::Letter | Kind::Punct))
        {
            while i < len && chars[i].2 == Kind::Space {
                i += 1;
            }
            if i - start > 1 && i < len && chars[i].2 != Kind::Number {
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
    pub fn from_bytes(raw: &[u8], vocab: usize) -> Result<Self> {
        let file: File = serde_json::from_slice(raw)?;
        let p = &file.pre_tokenizer["pretokenizers"];
        ensure!(
            file.normalizer.is_none()
                && file.decoder["type"] == "ByteLevel"
                && file.pre_tokenizer["type"] == "Sequence"
                && p.as_array().is_some_and(|a| a.len() == 2)
                && p[0]["type"] == "Split"
                && p[0]["pattern"]["Regex"] == r"\p{N}"
                && p[0]["behavior"] == "Isolated"
                && p[0]["invert"] != true
                && p[1]["type"] == "ByteLevel"
                && p[1]["use_regex"] != false
                && p[1]["add_prefix_space"] == false,
            "unsupported tokenizer: expected isolated numbers + ByteLevel"
        );
        let model = file.model;
        let v = model.vocab;
        ensure!(
            model.r#type == "BPE"
                && model.dropout.unwrap_or_default() == 0.0
                && !model.ignore_merges
                && model
                    .continuing_subword_prefix
                    .unwrap_or_default()
                    .is_empty()
                && model.end_of_word_suffix.unwrap_or_default().is_empty()
                && v.len() == vocab,
            "unsupported BPE settings"
        );
        for (i, s) in SPECIAL.iter().enumerate() {
            ensure!(v.get(*s) == Some(&(i as u32)), "invalid special id {s}");
        }
        let mut bytes = [0; 256];
        let mut reverse = HashMap::new();
        for (i, c) in alphabet().into_iter().enumerate() {
            bytes[i] = *v.get(&c.to_string()).context("incomplete byte alphabet")?;
            reverse.insert(c, i as u8);
        }
        let mut decode = vec![Vec::new(); vocab];
        for (s, &id) in &v {
            ensure!(
                !s.is_empty() && (id as usize) < vocab && decode[id as usize].is_empty(),
                "invalid BPE id {id}"
            );
            decode[id as usize] = if id < 8 {
                s.as_bytes().to_vec()
            } else {
                s.chars()
                    .map(|c| reverse.get(&c).copied().context("unknown byte character"))
                    .collect::<Result<_>>()?
            };
        }
        let mut ranks = HashMap::new();
        for (i, m) in model.merges.iter().enumerate() {
            let (a, b) = match m {
                Merge::Pair([a, b]) => (a.as_str(), b.as_str()),
                Merge::Legacy(s) => s.split_once(' ').context("invalid merge pair")?,
            };
            let id = |s: &str| v.get(s).copied().context("missing BPE merge token");
            ranks.insert((id(a)?, id(b)?), (i as u32, id(&format!("{a}{b}"))?));
        }
        Ok(Self {
            bytes,
            decode,
            ranks,
        })
    }

    fn bpe(&self, s: &str, out: &mut Vec<u32>) {
        let n = s.len();
        if n == 1 {
            out.push(self.bytes[s.as_bytes()[0] as usize]);
            return;
        }
        let mut ids: Vec<u32> = s.bytes().map(|b| self.bytes[b as usize]).collect();
        let mut right: Vec<usize> = (1..=n).collect();
        let mut left: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let push = |i: usize, ids: &[u32], right: &[usize], heap: &mut BinaryHeap<_>| {
            if i < n
                && right[i] < n
                && let Some(&(rank, to)) = self.ranks.get(&(ids[i], ids[right[i]]))
            {
                heap.push(Reverse((rank, i, to)));
            }
        };
        for i in 0..n {
            push(i, &ids, &right, &mut heap);
        }
        while let Some(Reverse((rank, i, to))) = heap.pop() {
            let j = right[i];
            if j >= n || self.ranks.get(&(ids[i], ids[j])) != Some(&(rank, to)) {
                continue;
            }
            ids[i] = to;
            right[i] = right[j];
            if right[i] < n {
                left[right[i]] = i;
            }
            right[j] = n;
            push(left[i], &ids, &right, &mut heap);
            push(i, &ids, &right, &mut heap);
        }
        let mut i = 0;
        while i < n {
            out.push(ids[i]);
            i = right[i];
        }
    }

    pub fn plain(&self, text: &str, allow_think: bool) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let next = SPECIAL
                .iter()
                .enumerate()
                .filter_map(|(id, s)| rest.find(s).map(|i| (i, id)))
                .min();
            let offset = next.map_or(rest.len(), |t| t.0);
            pieces(&rest[..offset], |s| self.bpe(s, &mut out));
            if let Some((i, id)) = next {
                if id < 6 || !allow_think {
                    bail!("reserved dialogue token in ordinary text");
                }
                out.push(id as u32);
                rest = &rest[i + SPECIAL[id].len()..];
            } else {
                break;
            }
        }
        Ok(out)
    }

    /// One BPE token can end inside a UTF-8 code point.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        &self.decode[id as usize]
    }

    pub fn text(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
    pub fn answer(&self, ids: &[u32]) -> String {
        self.text(
            &ids[..ids
                .iter()
                .position(|v| STOPS.contains(v))
                .unwrap_or(ids.len())],
        )
    }
    pub fn chat(&self, history: &[(u32, String)]) -> Result<Vec<u32>> {
        self.chat_tokens(history, true)
    }

    /// HTTP clients control all roles, including prior assistant turns.
    pub fn untrusted_chat(&self, history: &[(u32, String)]) -> Result<Vec<u32>> {
        self.chat_tokens(history, false)
    }

    fn chat_tokens(
        &self,
        history: &[(u32, String)],
        allow_assistant_think: bool,
    ) -> Result<Vec<u32>> {
        let mut out = vec![BOS];
        for (role, text) in history {
            ensure!(matches!(*role, SYSTEM | USER | ASSISTANT), "invalid role");
            out.push(*role);
            out.extend(self.plain(text, allow_assistant_think && *role == ASSISTANT)?);
            out.push(END);
        }
        out.push(ASSISTANT);
        Ok(out)
    }
}

pub fn format_answer(text: &str, hide: bool) -> String {
    let Some((before, tail)) = text.split_once("<think>") else {
        return text.rsplit("</think>").next().unwrap().trim().into();
    };
    let (thought, answer) = tail
        .split_once("</think>")
        .unwrap_or((tail, "[generation ended before the final answer]"));
    let mut body = before.trim().to_owned();
    if !hide {
        body = format!("{}\n<think>\n{}\n</think>", body, thought.trim())
            .trim()
            .into();
    }
    format!("{}\n{}", body, answer.trim()).trim().into()
}
pub fn safe_terminal(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        if !matches!(c, '\n' | '\t')
            && (c.is_control()
                || matches!(
                    get_general_category(c),
                    G::Format | G::LineSeparator | G::ParagraphSeparator
                ))
        {
            out.extend(c.escape_default());
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pretokenizer_boundaries() {
        let mut p = Vec::new();
        pieces("It's  a 24 ½\n\n  café?!", |s| p.push(s.to_string()));
        assert_eq!(
            p,
            [
                "It", "'s", " ", " a", " ", "2", "4", " ", "½", "\n\n ", " café", "?!"
            ]
        );
    }
    #[test]
    fn response_format() {
        assert_eq!(format_answer(" <think>a</think>\nb ", true), "b");
        assert_eq!(format_answer("lost</think> result", true), "result");
        assert!(!safe_terminal("\u{1b}[0m").contains('\u{1b}'));
    }
}
