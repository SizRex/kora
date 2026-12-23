//! Token boundaries need not be UTF-8, tag, or stop-string boundaries.
//! Both HTTP modes pass committed bytes through this same incremental filter.

/// Prefix links keep overlapping, cross-token stops linear in the output length.
struct Stop {
    bytes: Vec<u8>,
    prefix: Vec<usize>,
    matched: usize,
}

impl Stop {
    fn new(text: String) -> Self {
        let bytes = text.into_bytes();
        let mut prefix = vec![0; bytes.len()];
        for i in 1..bytes.len() {
            let mut j = prefix[i - 1];
            while j > 0 && bytes[j] != bytes[i] {
                j = prefix[j - 1];
            }
            prefix[i] = j + usize::from(bytes[j] == bytes[i]);
        }
        Self {
            bytes,
            prefix,
            matched: 0,
        }
    }

    fn advance(&mut self, byte: u8) -> bool {
        while self.matched > 0 && self.bytes[self.matched] != byte {
            self.matched = self.prefix[self.matched - 1];
        }
        self.matched += usize::from(self.bytes[self.matched] == byte);
        self.matched == self.bytes.len()
    }
}

pub(super) struct Filter {
    stops: Vec<Stop>,
    hide: bool,
    depth: usize,
    tag: String,
    utf8: Vec<u8>,
    pending: String,
    pub stopped: bool,
}

impl Filter {
    pub fn new(stops: Vec<String>, hide: bool) -> Self {
        Self {
            stops: stops.into_iter().map(Stop::new).collect(),
            hide,
            depth: 0,
            tag: String::new(),
            utf8: Vec::new(),
            pending: String::new(),
            stopped: false,
        }
    }

    fn visible(&mut self, c: char) {
        self.pending.push(c);
        for &byte in c.encode_utf8(&mut [0; 4]).as_bytes() {
            let mut cut = 0;
            for stop in &mut self.stops {
                if stop.advance(byte) {
                    cut = cut.max(stop.matched);
                }
            }
            if cut != 0 {
                // Both the pending text and the stop are valid UTF-8. A full
                // match can only end at a character boundary.
                self.pending.truncate(self.pending.len() - cut);
                self.stopped = true;
                return;
            }
        }
    }

    fn consume(&mut self, text: &str) {
        for c in text.chars() {
            if self.stopped {
                break;
            }
            if !self.hide {
                self.visible(c);
                continue;
            }
            self.tag.push(c);
            loop {
                match self.tag.as_str() {
                    "<think>" => self.depth += 1,
                    "</think>" => self.depth = self.depth.saturating_sub(1),
                    s if "<think>".starts_with(s) || "</think>".starts_with(s) => break,
                    _ => {
                        let literal = self.tag.remove(0);
                        if self.depth == 0 {
                            self.visible(literal);
                        }
                        if self.stopped {
                            return;
                        }
                        continue;
                    }
                }
                self.tag.clear();
                break;
            }
        }
    }

    pub fn push(&mut self, bytes: &[u8]) -> String {
        if self.stopped {
            return String::new();
        }
        let mut input = std::mem::take(&mut self.utf8);
        input.extend_from_slice(bytes);
        let mut rest = input.as_slice();
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    self.consume(text);
                    break;
                }
                Err(err) => {
                    let (valid, tail) = rest.split_at(err.valid_up_to());
                    self.consume(std::str::from_utf8(valid).unwrap());
                    if let Some(len) = err.error_len() {
                        self.consume("\u{fffd}");
                        rest = &tail[len..];
                    } else {
                        self.utf8.extend_from_slice(tail);
                        break;
                    }
                }
            }
        }
        if self.stopped {
            return std::mem::take(&mut self.pending);
        }
        let keep = self.stops.iter().map(|s| s.matched).max().unwrap_or(0);
        if keep == 0 {
            return std::mem::take(&mut self.pending);
        }
        self.pending.drain(..self.pending.len() - keep).collect()
    }

    pub fn finish(&mut self) -> String {
        if !self.utf8.is_empty() {
            self.consume("\u{fffd}");
        }
        if self.depth == 0 {
            for c in std::mem::take(&mut self.tag).chars() {
                if self.stopped {
                    break;
                }
                self.visible(c);
            }
        }
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_splits_never_expose_partial_utf8_or_stops() {
        let text = "hello \u{1f680} aaababa!";
        for i in 0..=text.len() {
            for j in i..=text.len() {
                let mut f = Filter::new(vec!["aabab".into(), "abab".into()], false);
                let mut output = String::new();
                for b in [
                    &text.as_bytes()[..i],
                    &text.as_bytes()[i..j],
                    &text.as_bytes()[j..],
                ] {
                    output += &f.push(b);
                    assert!("hello \u{1f680} a".starts_with(&output));
                }
                output += &f.finish();
                assert!(f.stopped);
                assert_eq!(output, "hello \u{1f680} a");
            }
        }
    }

    #[test]
    fn incomplete_bytes_hidden_spans_and_literal_tags() {
        let mut f = Filter::new(vec!["abc".into()], true);
        let mut output = String::new();
        for b in b"<x> <think>one<think>two</think>three</think>ok ab" {
            output += &f.push(&[*b]);
        }
        assert_eq!(output, "<x> ok ");
        assert_eq!(f.finish(), "ab");
        let mut f = Filter::new(vec![], true);
        assert_eq!(f.push(b"open<think>hidden"), "open");
        assert_eq!(f.finish(), "");
        let bytes = b"abc\xff\xc3\xa9\xe2\x82";
        let mut f = Filter::new(vec![], false);
        let mut decoded = String::new();
        for b in bytes {
            decoded += &f.push(&[*b]);
        }
        decoded += &f.finish();
        assert_eq!(decoded, String::from_utf8_lossy(bytes));
    }
}
