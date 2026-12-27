//! Pure-Rust local binary token stream loader (`local_cache_v7` `.u16` streams + synthetic fallback).

use std::fs;
use std::path::{Path, PathBuf};

use crate::eval::{DatasetCursorState, MIX_SCHEDULE_45_30_25};
use burn::tensor::{Device, Int, Tensor, TensorData};

pub const BOS_ID: u16 = 16_384;
pub const VOCAB_SIZE: usize = 16_385; // 0..16383 BPE + 16384 BOS

/// Exact bytes-per-token ratios from `local_cache_v7/index.json`.
pub const MIX_BYTES_PER_TOKEN: f64 = 268_435_456.0 / 65_830_590.0; // 4.077667
pub const VAL_EN_BYTES_PER_TOKEN: f64 = 526_875.0 / 129_321.0; // 4.074164

const BASE_GENERATION: &str = "v1_66b98126c881d579a0c65f21091cff7f440967038c64c8603a2264b7ca6b3178";

/// Resolve from the working directory or a sibling of the crate (also outside Cargo).
pub(crate) fn project_path(relative: &str) -> PathBuf {
    let path = PathBuf::from(relative);
    let sibling = Path::new("..").join(relative);
    if path.exists() {
        path
    } else if sibling.exists() {
        sibling
    } else if let Some(dir) = option_env!("CARGO_MANIFEST_DIR") {
        Path::new(dir).join("..").join(relative)
    } else {
        path
    }
}

/// KORA_CACHE_DIR accepts either the generation itself or its local_cache_v7 parent.
pub fn default_cache_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("KORA_CACHE_DIR").filter(|p| !p.is_empty()) {
        let dir = PathBuf::from(dir);
        let generation = dir.join(BASE_GENERATION);
        return if generation.is_dir() { generation } else { dir };
    }
    project_path("local_cache_v7").join(BASE_GENERATION)
}

pub(crate) fn read_u16_file(path: &Path) -> Result<Vec<u16>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    let (pairs, remainder) = bytes.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(format!("odd byte count in {}", path.display()));
    }
    Ok(pairs.iter().copied().map(u16::from_le_bytes).collect())
}

/// Read little-endian document boundaries, including the final exclusive endpoint.
/// Missing optional offsets are distinct from an unreadable or corrupt offset file.
pub(crate) fn read_offsets(
    path: &Path,
    len: usize,
    required: bool,
) -> Result<Option<Vec<usize>>, String> {
    let raw = match fs::read(path) {
        Ok(raw) => raw,
        Err(e) if !required && e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("failed reading {}: {e}", path.display())),
    };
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
    Ok(Some(offsets))
}

pub struct BatchData {
    pub x: Tensor<2, Int>,
    pub y: Tensor<2, Int>,
    pub x_cpu: Vec<u32>,
    pub y_cpu: Vec<u32>,
}

impl BatchData {
    pub(crate) fn from_cpu(
        x_cpu: Vec<u32>,
        y_cpu: Vec<u32>,
        batch: usize,
        seq_len: usize,
        device: &Device,
    ) -> Self {
        let tensor = |ids: &[u32]| {
            let ids: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
            Tensor::<2, Int>::from_data(TensorData::new(ids, [batch, seq_len]), device)
        };
        Self {
            x: tensor(&x_cpu),
            y: tensor(&y_cpu),
            x_cpu,
            y_cpu,
        }
    }
}

/// Append a slice of a single raw document. A window continuation sees its
/// immediate predecessor, whereas a document start always sees BOS.
pub(crate) fn append_document(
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

struct TokenStream {
    tokens: Vec<u16>,
    offsets: Vec<usize>,
}

impl TokenStream {
    fn load(dir: &Path, stem: &str) -> Result<Self, String> {
        let tokens = read_u16_file(&dir.join(format!("{stem}.u16")))?;
        if tokens.is_empty() || tokens.iter().any(|&v| v > BOS_ID) {
            return Err(format!("{stem}: empty stream or invalid token ID"));
        }
        let Some(offsets) = read_offsets(&dir.join(format!("{stem}.u64")), tokens.len(), false)?
        else {
            return Self::from_inline(tokens, BOS_ID);
        };
        if !tokens.contains(&BOS_ID) {
            return Ok(Self { tokens, offsets });
        }
        // Support a preframed corpus with a companion index as well.
        let mut raw = Vec::with_capacity(tokens.len());
        let mut bounds = vec![0];
        for pair in offsets.windows(2) {
            let doc = &tokens[pair[0]..pair[1]];
            let doc = doc.strip_prefix(&[BOS_ID]).unwrap_or(doc);
            if doc.is_empty() || doc.contains(&BOS_ID) {
                return Err(format!("{stem}: invalid BOS framing"));
            }
            raw.extend_from_slice(doc);
            bounds.push(raw.len());
        }
        Ok(Self {
            tokens: raw,
            offsets: bounds,
        })
    }

    fn from_inline(tokens: Vec<u16>, bos: u16) -> Result<Self, String> {
        if !tokens.contains(&bos) && !tokens.is_empty() {
            return Ok(Self {
                offsets: vec![0, tokens.len()],
                tokens,
            });
        }
        let mut raw = Vec::with_capacity(tokens.len());
        let mut offsets = vec![0];
        for doc in tokens.split(|&v| v == bos).filter(|s| !s.is_empty()) {
            raw.extend_from_slice(doc);
            offsets.push(raw.len());
        }
        if raw.is_empty() {
            return Err("token stream has no non-BOS targets".into());
        }
        Ok(Self {
            tokens: raw,
            offsets,
        })
    }
}

pub struct TokenDataset {
    streams: Vec<TokenStream>,
    cursors: [usize; 3],
    bos_id: u16,
    sched_pos: u64,
    tokens_seen: u64,
    pub bytes_per_token: f64,
    pub name: String,
}

impl TokenDataset {
    fn new(streams: Vec<TokenStream>, bos_id: u16, bytes_per_token: f64, name: String) -> Self {
        Self {
            streams,
            bos_id,
            cursors: [0; 3],
            sched_pos: 0,
            tokens_seen: 0,
            bytes_per_token,
            name,
        }
    }

    pub fn load_train_mix(cache_dir: &Path) -> Result<Self, String> {
        let streams = ["train_en", "train_cosmo", "train_code"]
            .into_iter()
            .map(|stem| TokenStream::load(cache_dir, stem))
            .collect::<Result<Vec<_>, _>>()?;
        let total: usize = streams.iter().map(|s| s.tokens.len()).sum();
        Ok(Self::new(
            streams,
            BOS_ID,
            MIX_BYTES_PER_TOKEN,
            format!("local_cache_v7 mix ({:.2}M tokens)", total as f64 / 1e6),
        ))
    }

    pub fn load_val_en(cache_dir: &Path) -> Result<Self, String> {
        let en = TokenStream::load(cache_dir, "val_en")?;
        let n = en.tokens.len();
        Ok(Self::new(
            vec![en],
            BOS_ID,
            VAL_EN_BYTES_PER_TOKEN,
            format!("val_en ({n} tokens)"),
        ))
    }

    /// Deterministic patterned synthetic token stream with repeated n-grams (exercises CopyDoc + Engram).
    pub fn synthetic(len: usize, vocab: usize, bos_id: u32) -> Self {
        let mut s = Vec::with_capacity(len);
        let mut x: u64 = 4829;
        let max_tok = (vocab - 1).max(2) as u16;
        let bos = bos_id as u16;
        let motif: [u16; 6] = [3, 7, 11, 15, 7, 11];
        for i in 0..len {
            if i % 32 == 0 {
                s.push(bos);
            } else if (i % 16) < motif.len() {
                let tok = 1 + (motif[i % 16] % (max_tok - 1).max(1));
                s.push(if tok == bos { (tok + 1) % max_tok } else { tok });
            } else {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let mut tok = ((x >> 33) as u16) % max_tok;
                if tok == bos {
                    tok = (tok + 1) % max_tok;
                }
                s.push(tok);
            }
        }
        let stream =
            TokenStream::from_inline(s, bos).expect("synthetic data needs at least one target");
        Self::new(
            vec![stream],
            bos,
            4.0,
            format!("synthetic ({len} tokens, V={vocab})"),
        )
    }

    pub fn reset(&mut self) {
        self.cursors = [0; 3];
        self.sched_pos = 0;
        self.tokens_seen = 0;
    }

    pub fn state(&self) -> DatasetCursorState {
        DatasetCursorState {
            cursors: self.cursors,
            shard_idx: std::array::from_fn(|i| self.streams.get(i).map_or(0, |s| s.tokens.len())),
            sched_pos: self.sched_pos,
            tokens_seen: self.tokens_seen,
        }
    }

    pub fn restore(&mut self, state: &DatasetCursorState) -> Result<(), String> {
        if state.shard_idx != self.state().shard_idx
            || state
                .cursors
                .iter()
                .zip(state.shard_idx)
                .any(|(&pos, len)| pos >= len.max(1))
            || state.tokens_seen < state.sched_pos
        {
            return Err("incompatible or invalid TokenDataset cursor".into());
        }
        self.cursors = state.cursors;
        self.sched_pos = state.sched_pos;
        self.tokens_seen = state.tokens_seen;
        Ok(())
    }

    /// Save a JSON cursor to a file, using the same codec as the unique dataset.
    pub fn save_cursor(&self, path: &Path) -> Result<(), String> {
        self.state().save(path)
    }

    pub fn restore_cursor(&mut self, path: &Path) -> Result<(), String> {
        self.restore(&DatasetCursorState::load(path)?)
    }

    /// Legacy streams repeat, but only after yielding their entire tail. Each
    /// position is a real target, including the first token of every document.
    pub fn next_batch(&mut self, batch: usize, seq_len: usize, device: &Device) -> BatchData {
        assert!(batch > 0 && seq_len > 0);
        let n = batch.checked_mul(seq_len).expect("batch size overflow");
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for _ in 0..batch {
            let dom = if self.streams.len() == 1 {
                0
            } else {
                MIX_SCHEDULE_45_30_25
                    [(self.sched_pos % MIX_SCHEDULE_45_30_25.len() as u64) as usize]
            };
            self.sched_pos += 1;
            let stream = &self.streams[dom];
            let mut pos = self.cursors[dom];
            let mut doc = stream.offsets.partition_point(|&p| p <= pos) - 1;
            let mut left = seq_len;
            while left > 0 {
                let (lo, hi) = (stream.offsets[doc], stream.offsets[doc + 1]);
                let count = left.min(hi - pos);
                append_document(
                    &stream.tokens[lo..hi],
                    pos - lo,
                    count,
                    self.bos_id.into(),
                    &mut x,
                    &mut y,
                );
                pos += count;
                left -= count;
                doc += 1;
                if pos == stream.tokens.len() {
                    pos = 0;
                    doc = 0;
                }
            }
            self.cursors[dom] = pos;
        }
        self.tokens_seen += n as u64;
        BatchData::from_cpu(x, y, batch, seq_len, device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_document_pairs_and_file_cursor_roundtrip() {
        let dev = Device::flex();
        let dir = std::env::temp_dir().join(format!(
            "kora-stream-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let words = |v: &[u16]| v.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>();
        let offsets = |v: &[u64]| v.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>();
        for (i, stem) in ["train_en", "train_cosmo", "train_code", "val_en"]
            .iter()
            .enumerate()
        {
            let start = 10 * (i as u16 + 1);
            fs::write(
                dir.join(format!("{stem}.u16")),
                words(&[start, start + 1, start + 2, start + 3, start + 4]),
            )
            .unwrap();
            fs::write(dir.join(format!("{stem}.u64")), offsets(&[0, 2, 3, 5])).unwrap();
        }
        let bos = u32::from(BOS_ID);
        let mut train = TokenDataset::load_train_mix(&dir).unwrap();
        let b = train.next_batch(3, 4, &dev);
        assert_eq!(
            b.x_cpu,
            [bos, 10, bos, bos, bos, 20, bos, bos, bos, 30, bos, bos]
        );
        assert_eq!(b.y_cpu, [10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33]);
        let cursor = dir.join("cursor.json");
        train.save_cursor(&cursor).unwrap();
        let after = train.next_batch(4, 7, &dev);
        assert_eq!(&after.y_cpu[..7], &[14, 10, 11, 12, 13, 14, 10]);
        assert_eq!(&after.x_cpu[..7], &[13, bos, 10, bos, bos, 13, bos]);
        let mut resumed = TokenDataset::load_train_mix(&dir).unwrap();
        resumed.restore_cursor(&cursor).unwrap();
        let replay = resumed.next_batch(4, 7, &dev);
        assert_eq!((after.x_cpu, after.y_cpu), (replay.x_cpu, replay.y_cpu));
        assert_eq!(train.state(), resumed.state());
        let mut val = TokenDataset::load_val_en(&dir).unwrap();
        assert!(val.restore_cursor(&cursor).is_err());
        let batch = val.next_batch(2, 3, &dev);
        assert_eq!(batch.x_cpu, [bos, 40, bos, bos, 43, bos]);
        assert_eq!(batch.y_cpu, [40, 41, 42, 43, 44, 40]);
        val.reset();
        assert_eq!(val.next_batch(1, 1, &dev).y_cpu, [40]);
        for invalid in [
            offsets(&[1, 5]),
            offsets(&[0, 2, 2, 5]),
            offsets(&[0, 3, 6]),
            vec![0; 9],
        ] {
            fs::write(dir.join("val_en.u64"), invalid).unwrap();
            assert!(TokenDataset::load_val_en(&dir).is_err());
        }
        fs::remove_file(dir.join("val_en.u64")).unwrap();
        fs::write(dir.join("val_en.u16"), words(&[BOS_ID, 1, 2, BOS_ID, 3])).unwrap();
        let mut inline = TokenDataset::load_val_en(&dir).unwrap();
        let batch = inline.next_batch(1, 4, &dev);
        assert_eq!(batch.x_cpu, [bos, 1, bos, bos]);
        assert_eq!(batch.y_cpu, [1, 2, 3, 1]);
        fs::remove_dir_all(&dir).unwrap();
    }
}
