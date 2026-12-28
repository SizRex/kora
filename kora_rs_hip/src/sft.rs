//! Native Stage 3 assistant-only training on KSFT0001 dialogues.

use crate::corpus::BatchData;
use crate::kbin::sha256_hex;
use crate::model::KoraHipModel;
use crate::train::{TrainArgs, flat_json, run_training};
use std::path::PathBuf;

#[derive(Clone, Debug, Default)]
pub struct SftArgs {
    pub train: TrainArgs,
    pub ksft: Vec<PathBuf>,
    pub val_ksft: Option<PathBuf>,
}

pub fn run_sft(args: &SftArgs) -> Result<(), String> {
    let a = &args.train;
    if a.corpus_manifest.is_some() || a.val_510m_dir.is_some() || a.verify_shards_sha256 {
        return Err("train-sft uses --ksft and --val-ksft only".into());
    }
    run_training(a, Some(args))
}

#[derive(Debug)]
pub struct KsftDataset {
    pub tokenizer_sha256: [u8; 32],
    pub bos_id: u16,
    pub eos_id: u16,
    offsets: Vec<usize>,
    tokens: Vec<u16>,
    mask: Vec<u8>,
    fingerprint: String,
}

impl KsftDataset {
    pub fn open(
        paths: &[PathBuf],
        expected_vocab: usize,
        expected_bos: u16,
    ) -> Result<Self, String> {
        if paths.is_empty() {
            return Err("at least one --ksft file is required".into());
        }
        let mut data = Self {
            tokenizer_sha256: [0; 32],
            bos_id: expected_bos,
            eos_id: 0,
            offsets: vec![0],
            tokens: Vec::new(),
            mask: Vec::new(),
            fingerprint: String::new(),
        };
        let mut hashes = String::new();
        for (i, path) in paths.iter().enumerate() {
            let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            data.append(&bytes, expected_vocab, i == 0)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            hashes.push_str(&sha256_hex(&bytes));
        }
        data.fingerprint = sha256_hex(hashes.as_bytes());
        Ok(data)
    }

    fn append(&mut self, bytes: &[u8], vocab: usize, first: bool) -> Result<(), String> {
        if bytes.len() < 72 || &bytes[..8] != b"KSFT0001" {
            return Err("invalid KSFT0001 header".into());
        }
        let u16_at = |p: usize| u16::from_le_bytes(bytes[p..p + 2].try_into().unwrap());
        let u32_at = |p: usize| u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap());
        let size_at = |p: usize| {
            usize::try_from(u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap()))
                .map_err(|_| "KSFT size overflow")
        };
        if u32_at(8) != 1
            || u32_at(20) != 0
            || u32_at(12) as usize != vocab
            || u16_at(16) != self.bos_id
            || self.bos_id as usize >= vocab
            || u16_at(18) as usize >= vocab
        {
            return Err("invalid KSFT version, reserved field, vocabulary, BOS or EOS".into());
        }
        if first {
            self.tokenizer_sha256.copy_from_slice(&bytes[24..56]);
            self.eos_id = u16_at(18);
        } else if self.tokenizer_sha256 != bytes[24..56] || self.eos_id != u16_at(18) {
            return Err("KSFT tokenizer SHA-256 or EOS mismatch".into());
        }
        let n = size_at(56)?;
        let m = size_at(64)?;
        let start = n
            .checked_mul(8)
            .and_then(|v| v.checked_add(80))
            .ok_or("offset table overflow")?;
        if m.checked_mul(3).and_then(|v| v.checked_add(start)) != Some(bytes.len()) {
            return Err("KSFT payload length mismatch".into());
        }
        let base = self.tokens.len();
        let mut last = 0;
        for i in 0..=n {
            let off = size_at(72 + 8 * i)?;
            if off < last || off > m || (i == 0 && off != 0) || (i == n && off != m) {
                return Err("invalid sample_offsets".into());
            }
            if i > 0 {
                self.offsets
                    .push(base.checked_add(off).ok_or("token offset overflow")?);
            }
            last = off;
        }
        for pair in bytes[start..start + 2 * m].as_chunks::<2>().0 {
            let token = u16::from_le_bytes([pair[0], pair[1]]);
            if token as usize >= vocab {
                return Err("KSFT token out of range".into());
            }
            self.tokens.push(token);
        }
        let mask = &bytes[start + 2 * m..];
        if mask.iter().any(|&v| v > 1) {
            return Err("invalid token_mask".into());
        }
        self.mask.extend_from_slice(mask);
        Ok(())
    }

    pub fn cursor(&self, seed: u64, seq: usize) -> Result<KsftCursor, String> {
        if !(2..=i32::MAX as usize).contains(&seq) {
            return Err("SFT requires --seq >= 2 within i32 range".into());
        }
        let mut eligible = Vec::new();
        for (index, pair) in self.offsets.windows(2).enumerate() {
            let start = pair[0];
            let end = pair[1].min(start.saturating_add(seq));
            if end > start + 1 && self.mask[start + 1..end].contains(&1) {
                eligible.push(index);
            }
        }
        if eligible.is_empty() {
            return Err("no assistant targets survive truncation".into());
        }
        let mut cur = KsftCursor {
            seed,
            seq,
            epoch: 0,
            index: 0,
            tokens: 0,
            order: eligible.clone(),
            eligible,
            fingerprint: self.fingerprint.clone(),
        };
        cur.shuffle();
        Ok(cur)
    }
}

/// Persist only the permutation key and position, independent of dataset size.
#[derive(Debug)]
pub struct KsftCursor {
    seed: u64,
    seq: usize,
    epoch: u64,
    index: usize,
    tokens: u64,
    eligible: Vec<usize>,
    order: Vec<usize>,
    fingerprint: String,
}

impl KsftCursor {
    fn shuffle(&mut self) {
        // Canonical order makes epoch N directly seekable without replaying epochs 0..N.
        self.order.copy_from_slice(&self.eligible);
        let mut state = self.seed ^ self.epoch.wrapping_mul(0xd1342543de82ef95);
        for i in (1..self.order.len()).rev() {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            let j = ((z ^ (z >> 31)) % (i as u64 + 1)) as usize;
            self.order.swap(i, j);
        }
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\"dataset\":\"{}\",\"seed\":{},\"seq\":{},\"epoch\":{},\"index\":{},\"tokens\":{}}}\n",
            self.fingerprint, self.seed, self.seq, self.epoch, self.index, self.tokens
        )
    }

    pub fn restore(&mut self, json: &str, expected_tokens: u64) -> Result<(), String> {
        let map = flat_json(json)?;
        let number = |key: &str| {
            map.get(key)
                .and_then(|v| v.parse::<u64>().ok())
                .ok_or_else(|| format!("invalid SFT cursor field {key}"))
        };
        let epoch = number("epoch")?;
        let index = usize::try_from(number("index")?).map_err(|_| "invalid index")?;
        if map.get("dataset").copied() != Some(format!("\"{}\"", self.fingerprint).as_str())
            || number("seed")? != self.seed
            || number("seq")? != self.seq as u64
            || number("tokens")? != expected_tokens
            || index > self.order.len()
        {
            return Err("SFT dataset, seed, shape or cursor mismatch".into());
        }
        self.tokens = expected_tokens;
        self.epoch = epoch;
        self.index = index;
        self.shuffle();
        Ok(())
    }

    pub fn next_batch(&mut self, data: &KsftDataset, batch: usize) -> Result<BatchData, String> {
        self.pack(data, batch, true)?
            .ok_or_else(|| "empty SFT batch".into())
    }

    fn pack(
        &mut self,
        data: &KsftDataset,
        batch: usize,
        repeat: bool,
    ) -> Result<Option<BatchData>, String> {
        if self.fingerprint != data.fingerprint {
            return Err("cursor belongs to another dataset".into());
        }
        if !repeat && self.index == self.order.len() {
            return Ok(None);
        }
        let seq = self.seq;
        let size = batch
            .checked_mul(seq)
            .filter(|&n| n > 0 && n <= i32::MAX as usize)
            .ok_or("invalid SFT batch size")?;
        let mut b = BatchData {
            batch,
            seq,
            x: vec![data.bos_id as u32; size],
            y: vec![0; size],
            doc_id: vec![0; size],
            rel_pos: vec![0; size],
            valid: vec![0.; size],
        };
        let mut doc = 0;
        for row in 0..batch {
            let mut pos = row * seq;
            let limit = pos + seq;
            while pos < limit {
                if self.index == self.order.len() {
                    if !repeat {
                        break;
                    }
                    self.epoch = self.epoch.checked_add(1).ok_or("epoch overflow")?;
                    self.shuffle();
                    self.index = 0;
                }
                let sample = self.order[self.index];
                let start = data.offsets[sample];
                let end = data.offsets[sample + 1].min(start.saturating_add(seq));
                let len = end - start;
                if len > limit - pos {
                    break;
                }
                doc += 1;
                for t in 0..len {
                    let i = pos + t;
                    b.x[i] = data.tokens[start + t] as u32;
                    b.doc_id[i] = doc;
                    b.rel_pos[i] = t as i32;
                    if t + 1 < len {
                        b.y[i] = data.tokens[start + t + 1] as u32;
                        b.valid[i] = data.mask[start + t + 1] as f32;
                    }
                }
                self.index += 1;
                pos += len;
            }
            b.doc_id[pos..limit].fill(doc + 1);
        }
        self.tokens = self
            .tokens
            .checked_add(size as u64)
            .ok_or("SFT token count overflow")?;
        Ok(Some(b))
    }
}

pub(crate) struct SftData {
    pub data: KsftDataset,
    pub cursor: KsftCursor,
    pub validation: Option<KsftDataset>,
}

impl SftData {
    pub fn open(args: &SftArgs, vocab: usize, bos: u32) -> Result<Self, String> {
        let bos = u16::try_from(bos).map_err(|_| "BOS exceeds u16")?;
        let data = KsftDataset::open(&args.ksft, vocab, bos)?;
        let cursor = data.cursor(args.train.seed, args.train.seq)?;
        let validation = args
            .val_ksft
            .as_ref()
            .map(|p| KsftDataset::open(std::slice::from_ref(p), vocab, bos))
            .transpose()?;
        if let Some(val) = &validation {
            if val.tokenizer_sha256 != data.tokenizer_sha256 || val.eos_id != data.eos_id {
                return Err("validation tokenizer SHA-256 or EOS mismatch".into());
            }
            val.cursor(0, args.train.seq)?;
        }
        Ok(Self {
            data,
            cursor,
            validation,
        })
    }
}

pub(crate) fn evaluate(model: &mut KoraHipModel, data: &KsftDataset) -> Result<f64, String> {
    let rt = *model.runtime_config();
    let mut cursor = data.cursor(0, rt.seq)?;
    let mut loss = 0.;
    let mut count = 0;
    while let Some(b) = cursor.pack(data, rt.batch, false)? {
        let (sum, n) = model.eval_packed_batch_nll(&b)?;
        loss += sum;
        count += n;
    }
    if !loss.is_finite() || count == 0 {
        return Err("invalid held-out assistant loss".into());
    }
    Ok(loss / count as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn fixture(samples: &[(&[u16], &[u8])], hash: u8) -> Vec<u8> {
        let mut bytes = b"KSFT0001".to_vec();
        for n in [1u32, 128, 1 << 16, 0] {
            bytes.extend(n.to_le_bytes());
        }
        bytes.extend([hash; 32]);
        let total = samples.iter().map(|(s, _)| s.len() as u64).sum::<u64>();
        bytes.extend((samples.len() as u64).to_le_bytes());
        bytes.extend(total.to_le_bytes());
        let mut offset = 0u64;
        bytes.extend(offset.to_le_bytes());
        for &(tokens, mask) in samples {
            assert_eq!(tokens.len(), mask.len());
            offset += tokens.len() as u64;
            bytes.extend(offset.to_le_bytes());
        }
        for &(tokens, _) in samples {
            for &t in tokens {
                bytes.extend(t.to_le_bytes());
            }
        }
        for &(_, mask) in samples {
            bytes.extend(mask);
        }
        bytes
    }

    struct Fixture(PathBuf);
    impl Fixture {
        fn new(tag: &str, bytes: &[u8]) -> Self {
            let path = PathBuf::from(format!("ksft-test-{}-{tag}.ksft", std::process::id()));
            let mut f = fs::File::create_new(&path).unwrap();
            std::io::Write::write_all(&mut f, bytes).unwrap();
            Self(path)
        }
        fn open(&self) -> Result<KsftDataset, String> {
            KsftDataset::open(std::slice::from_ref(&self.0), 128, 0)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    #[test]
    fn binary_roundtrip_and_assistant_mask() {
        let f = Fixture::new(
            "mask",
            &fixture(
                &[(&[0, 2, 3, 4, 1], &[0, 0, 0, 1, 1]), (&[0, 2], &[0, 0])],
                7,
            ),
        );
        let data = f.open().unwrap();
        assert_eq!(data.tokenizer_sha256, [7; 32]);
        assert_eq!(data.offsets, [0, 5, 7]);
        let b = data.cursor(7, 7).unwrap().next_batch(&data, 1).unwrap();
        assert_eq!(b.x, [0, 2, 3, 4, 1, 0, 0]);
        assert_eq!(b.y, [2, 3, 4, 1, 0, 0, 0]);
        assert_eq!(b.valid, [0., 0., 1., 1., 0., 0., 0.]);
        assert!(data.cursor(1, 3).is_err());
        let b = data.cursor(7, 4).unwrap().next_batch(&data, 1).unwrap();
        assert_eq!(b.valid, [0., 0., 1., 0.]);
        assert_eq!(b.y, [2, 3, 4, 0]);
    }

    #[test]
    fn multiple_files_isolation_and_tokenizer_identity() {
        let a = Fixture::new("a", &fixture(&[(&[0, 2, 1], &[0, 0, 1])], 7));
        let b = Fixture::new("b", &fixture(&[(&[0, 3, 1], &[0, 1, 1])], 7));
        let c = Fixture::new("c", &fixture(&[(&[0, 3, 1], &[0, 1, 1])], 8));
        assert!(KsftDataset::open(&[a.0.clone(), c.0.clone()], 128, 0).is_err());
        let data = KsftDataset::open(&[a.0.clone(), b.0.clone()], 128, 0).unwrap();
        let mut cursor = data.cursor(8, 6).unwrap();
        let batch = cursor.pack(&data, 2, false).unwrap().unwrap();
        assert_ne!(batch.x[1], batch.x[4]);
        assert_eq!(&batch.doc_id[..6], [1, 1, 1, 2, 2, 2]);
        assert_eq!(&batch.rel_pos[..6], [0, 1, 2, 0, 1, 2]);
        assert_eq!((batch.valid[2], batch.y[2]), (0., 0));
        assert_eq!(batch.valid.iter().sum::<f32>(), 3.);
        assert!(cursor.pack(&data, 2, false).unwrap().is_none());
    }

    #[test]
    fn resume_reconstructs_epoch_order() {
        let f = Fixture::new(
            "resume",
            &fixture(
                &[
                    (&[0, 2], &[0, 1]),
                    (&[0, 3, 4], &[0, 1, 1]),
                    (&[0, 5, 6, 7], &[0, 0, 1, 1]),
                ],
                1,
            ),
        );
        let data = f.open().unwrap();
        let mut a = data.cursor(70, 7).unwrap();
        for _ in 0..5 {
            a.next_batch(&data, 2).unwrap();
        }
        let json = a.to_json();
        let mut b = data.cursor(70, 7).unwrap();
        assert!(b.restore(&json, 69).is_err());
        b.restore(&json, 70).unwrap();
        for _ in 0..10 {
            let x = a.next_batch(&data, 2).unwrap();
            let y = b.next_batch(&data, 2).unwrap();
            assert_eq!((x.x, x.y, x.doc_id, x.valid), (y.x, y.y, y.doc_id, y.valid));
            assert_eq!(a.to_json(), b.to_json());
        }
    }

    #[test]
    fn reject_corrupt_layouts() {
        let bytes = fixture(&[(&[0, 2, 1], &[0, 0, 1])], 1);
        for (i, bad) in [
            (0, 0),
            (8, 2),
            (12, 0),
            (16, 1),
            (20, 1),
            (56, 255),
            (64, 255),
            (72, 1),
            (80, 1),
            (88, 128),
            (94, 2),
        ] {
            let mut invalid = bytes.clone();
            invalid[i] = bad;
            assert!(
                Fixture::new(&format!("bad{i}"), &invalid).open().is_err(),
                "byte {i}"
            );
        }
        assert!(
            Fixture::new("short", &bytes[..bytes.len() - 1])
                .open()
                .is_err()
        );
    }
}
