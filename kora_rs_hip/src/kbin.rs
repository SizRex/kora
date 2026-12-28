//! Burn/PyTorch KBIN0001. Records follow the count immediately, without padding.
//! The wire format defines two little-endian 32-bit types: F32 (0) and I32 (1).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
const MAGIC: &[u8; 8] = b"KBIN0001";

#[derive(Clone, Debug, PartialEq)]
pub struct KbinTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct KbinFile {
    pub tensors: Vec<KbinTensor>,
    pub index: HashMap<String, usize>,
    // Keep integer records lossless even when the float view rounds a large ID.
    original_i32: HashMap<String, Vec<i32>>,
}

// Limits apply to individual KBIN records. A multi-GiB optimizer archive
// can contain many such tensors, including empty vectors and rank-0 scalars.
const MAX_TENSORS: usize = 1 << 20;
const MAX_NAME: usize = 1 << 16;
const MAX_RANK: usize = 32;
const MAX_ELEMENTS: usize = 1 << 30;
const CHUNK_BYTES: usize = 64 * 1024;

/// Incremental SHA-256 (FIPS 180-4, sections 5.1.1, 5.3.3 and 6.2).
struct Sha256 {
    state: [u32; 8],
    bytes: u64,
    tail: [u8; 64],
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            bytes: 0,
            tail: [0; 64],
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut w = [0u32; 64];
        for (dst, &word) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *dst = u32::from_be_bytes(word);
        }
        for i in 16..64 {
            let x = w[i - 15];
            let y = w[i - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(sum1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = sum0.wrapping_add(maj);
            [a, b, c, d, e, f, g, h] = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
        }
        for (dst, word) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *dst = dst.wrapping_add(word);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        let used = self.bytes as usize % 64;
        self.bytes += data.len() as u64;
        if used != 0 {
            let n = data.len().min(64 - used);
            self.tail[used..used + n].copy_from_slice(&data[..n]);
            if used + n < 64 {
                return;
            }
            Self::compress(&mut self.state, &self.tail);
            data = &data[n..];
        }
        let (blocks, rest) = data.as_chunks::<64>();
        for block in blocks {
            Self::compress(&mut self.state, block);
        }
        self.tail[..rest.len()].copy_from_slice(rest);
    }

    fn finish(mut self) -> [u8; 32] {
        let used = self.bytes as usize % 64;
        self.tail[used] = 0x80;
        self.tail[used + 1..].fill(0);
        if used >= 56 {
            Self::compress(&mut self.state, &self.tail);
            self.tail.fill(0);
        }
        self.tail[56..].copy_from_slice(&(self.bytes * 8).to_be_bytes());
        Self::compress(&mut self.state, &self.tail);
        let mut digest = [0; 32];
        for (dst, word) in digest.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *dst = word.to_be_bytes();
        }
        digest
    }
}

fn digest_hex(digest: [u8; 32]) -> String {
    use std::fmt::Write;
    let mut hex = String::with_capacity(64);
    for byte in digest {
        write!(&mut hex, "{byte:02x}").unwrap();
    }
    hex
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(data);
    hash.finish()
}

pub fn sha256_hex(data: &[u8]) -> String {
    digest_hex(sha256_bytes(data))
}

/// Hash a file with a fixed 64 KiB read buffer regardless of checkpoint size.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let error = |e| format!("hash {}: {e}", path.display());
    let mut file = File::open(path).map_err(error)?;
    let mut buf = vec![0; CHUNK_BYTES];
    let mut hash = Sha256::new();
    loop {
        match file.read(&mut buf) {
            Ok(0) => return Ok(digest_hex(hash.finish())),
            Ok(n) => hash.update(&buf[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(error(e)),
        }
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn payload_bytes(shape: &[usize]) -> io::Result<usize> {
    let count = shape.iter().try_fold(1usize, |n, &d| {
        if d > MAX_ELEMENTS {
            return Err(invalid("oversized KBIN dimension"));
        }
        n.checked_mul(d)
            .filter(|&n| n <= MAX_ELEMENTS)
            .ok_or_else(|| invalid("oversized KBIN shape"))
    })?;
    count
        .checked_mul(4)
        .ok_or_else(|| invalid("KBIN byte length overflow"))
}

fn read_u32(reader: &mut impl Read) -> io::Result<usize> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes) as usize)
}

fn read_values<T>(
    reader: &mut impl Read,
    scratch: &mut [u8],
    bytes: usize,
    decode: impl Fn([u8; 4]) -> T,
) -> io::Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes / 4)
        .map_err(io::Error::other)?;
    let mut remaining = bytes;
    while remaining > 0 {
        let n = remaining.min(scratch.len());
        reader.read_exact(&mut scratch[..n])?;
        values.extend(scratch[..n].as_chunks::<4>().0.iter().copied().map(&decode));
        remaining -= n;
    }
    Ok(values)
}

struct CheckpointFile<'a> {
    file: File,
    hash: Option<&'a mut Sha256>,
}

impl Write for CheckpointFile<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.file.write(buf)?;
        if let Some(hash) = &mut self.hash {
            hash.update(&buf[..n]);
        }
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

struct KbinWriter<'a> {
    out: BufWriter<CheckpointFile<'a>>,
    names: HashSet<String>,
    scratch: Vec<u8>,
}

impl KbinWriter<'_> {
    fn write_values<T: Copy>(
        &mut self,
        name: &str,
        shape: &[usize],
        dtype: u32,
        values: &[T],
        encode: impl Fn(T) -> [u8; 4],
    ) -> io::Result<()> {
        if self.names.len() >= MAX_TENSORS
            || name.is_empty()
            || name.len() > MAX_NAME
            || shape.len() > MAX_RANK
            || payload_bytes(shape)? / 4 != values.len()
        {
            return Err(invalid(format!("invalid KBIN record for {name}")));
        }
        if !self.names.insert(name.to_owned()) {
            return Err(invalid(format!("duplicate KBIN tensor {name}")));
        }
        self.out.write_all(&(name.len() as u32).to_le_bytes())?;
        self.out.write_all(name.as_bytes())?;
        self.out.write_all(&dtype.to_le_bytes())?;
        self.out.write_all(&(shape.len() as u32).to_le_bytes())?;
        for &d in shape {
            self.out.write_all(&(d as u32).to_le_bytes())?;
        }
        for chunk in values.chunks(CHUNK_BYTES / 4) {
            let bytes = &mut self.scratch[..chunk.len() * 4];
            for (dst, &x) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                *dst = encode(x);
            }
            self.out.write_all(bytes)?;
        }
        Ok(())
    }

    fn f32(&mut self, name: &str, shape: &[usize], values: &[f32]) -> io::Result<()> {
        self.write_values(name, shape, 0, values, f32::to_le_bytes)
    }

    fn i32(&mut self, name: &str, shape: &[usize], values: &[i32]) -> io::Result<()> {
        self.write_values(name, shape, 1, values, i32::to_le_bytes)
    }
}

impl KbinFile {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, name: &str) -> Option<&KbinTensor> {
        self.tensors.get(*self.index.get(name)?)
    }

    pub fn get_i32(&self, name: &str) -> Option<&[i32]> {
        self.original_i32.get(name).map(Vec::as_slice)
    }

    /// Return the float view, including converted I32 records.
    pub fn get_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        self.get(name)
            .map(|tensor| tensor.data.clone())
            .ok_or_else(|| format!("missing KBIN tensor {name}"))
    }

    pub fn get_f32_strict(&self, name: &str) -> Result<Vec<f32>, String> {
        if self.original_i32.contains_key(name) {
            return Err(format!("KBIN tensor {name}: expected F32, found I32"));
        }
        self.get_f32(name)
    }

    /// Insert or replace an F32 tensor without changing the order of other records.
    pub fn insert(&mut self, name: impl Into<String>, shape: Vec<usize>, data: Vec<f32>) {
        let name = name.into();
        self.original_i32.remove(&name);
        if let Some(&i) = self.index.get(&name) {
            self.tensors[i] = KbinTensor { name, shape, data };
        } else {
            self.index.insert(name.clone(), self.tensors.len());
            self.tensors.push(KbinTensor { name, shape, data });
        }
    }

    /// Insert or replace a lossless I32 tensor without changing record order.
    pub fn insert_i32(&mut self, name: impl Into<String>, shape: Vec<usize>, data: Vec<i32>) {
        let name = name.into();
        let floats: Vec<f32> = data.iter().map(|&v| v as f32).collect();
        self.original_i32.insert(name.clone(), data);
        if let Some(&i) = self.index.get(&name) {
            self.tensors[i] = KbinTensor {
                name,
                shape,
                data: floats,
            };
        } else {
            self.index.insert(name.clone(), self.tensors.len());
            self.tensors.push(KbinTensor {
                name,
                shape,
                data: floats,
            });
        }
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let read = || -> io::Result<Self> {
            let file = File::open(path)?;
            let len = file.metadata()?.len();
            Self::read_from(&mut BufReader::with_capacity(CHUNK_BYTES, file), len)
        };
        read().map_err(|e| format!("read {}: {e}", path.display()))
    }

    fn read_from(reader: &mut impl Read, len: u64) -> io::Result<Self> {
        let mut magic = [0; 8];
        reader.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(invalid("invalid KBIN0001 magic"));
        }
        let count = read_u32(reader)?;
        let mut pos = 12u64;
        if count > MAX_TENSORS || count as u64 > len.saturating_sub(pos) / 12 {
            return Err(invalid("invalid KBIN tensor count"));
        }
        let mut archive = Self::new();
        let mut scratch = vec![0; CHUNK_BYTES];
        for _ in 0..count {
            let name_len = read_u32(reader)?;
            if !(1..=MAX_NAME).contains(&name_len) {
                return Err(invalid("invalid KBIN tensor name length"));
            }
            let mut name = vec![0; name_len];
            reader.read_exact(&mut name)?;
            let name = String::from_utf8(name).map_err(|e| invalid(e.to_string()))?;
            if archive.index.contains_key(&name) {
                return Err(invalid(format!("duplicate KBIN tensor {name}")));
            }
            let dtype = read_u32(reader)?;
            let rank = read_u32(reader)?;
            if rank > MAX_RANK {
                return Err(invalid(format!("oversized rank for {name}")));
            }
            let shape = (0..rank)
                .map(|_| read_u32(reader))
                .collect::<io::Result<Vec<_>>>()?;
            let bytes = payload_bytes(&shape)?;
            // Bound every allocation by the actual file length, including on 32-bit hosts.
            pos = pos
                .checked_add((12 + name_len + 4 * rank) as u64)
                .and_then(|offset| offset.checked_add(bytes as u64))
                .filter(|&end| end <= len)
                .ok_or_else(|| invalid(format!("truncated KBIN payload for {name}")))?;

            let data = match dtype {
                0 => read_values(reader, &mut scratch, bytes, f32::from_le_bytes)?,
                1 => {
                    let ints = read_values(reader, &mut scratch, bytes, i32::from_le_bytes)?;
                    let floats = ints.iter().map(|&v| v as f32).collect();
                    archive.original_i32.insert(name.clone(), ints);
                    floats
                }
                other => {
                    return Err(invalid(format!(
                        "unsupported dtype code {other} for {name}"
                    )));
                }
            };
            archive.index.insert(name.clone(), archive.tensors.len());
            archive.tensors.push(KbinTensor { name, shape, data });
        }
        if pos != len || reader.read(&mut [0])? != 0 {
            return Err(invalid("trailing bytes in KBIN archive"));
        }
        Ok(archive)
    }

    /// Preserve unchanged I32 records. Inserted or edited tensors use the F32 view.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        self.save_stream(path, None)
    }

    /// Hash the exact bytes published by the atomic rename in a single pass.
    pub fn write_atomic_and_sha256(&self, path: &Path) -> Result<String, String> {
        let mut hash = Sha256::new();
        self.save_stream(path, Some(&mut hash))?;
        Ok(digest_hex(hash.finish()))
    }

    fn save_stream(&self, path: &Path, hash: Option<&mut Sha256>) -> Result<(), String> {
        if self.tensors.len() > MAX_TENSORS {
            return Err("invalid KBIN tensor count".into());
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let mut temp = path.as_os_str().to_owned();
        temp.push(format!(
            ".{}.{}.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let temp = Path::new(&temp);
        let file = File::create_new(temp).map_err(|e| format!("create {}: {e}", temp.display()))?;
        let publish = || -> io::Result<()> {
            let mut writer = KbinWriter {
                out: BufWriter::with_capacity(CHUNK_BYTES, CheckpointFile { file, hash }),
                names: HashSet::new(),
                scratch: vec![0; CHUNK_BYTES],
            };
            writer.out.write_all(MAGIC)?;
            writer
                .out
                .write_all(&(self.tensors.len() as u32).to_le_bytes())?;
            for KbinTensor { name, shape, data } in &self.tensors {
                if let Some(ids) = self.original_i32.get(name)
                    && ids
                        .iter()
                        .map(|&v| (v as f32).to_bits())
                        .eq(data.iter().map(|v| v.to_bits()))
                {
                    writer.i32(name, shape, ids)?;
                } else {
                    writer.f32(name, shape, data)?;
                }
            }
            writer.out.flush()?;
            writer.out.get_ref().file.sync_all()?;
            drop(writer);
            fs::rename(temp, path)?;
            #[cfg(unix)]
            File::open(
                path.parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new(".")),
            )?
            .sync_all()?;
            Ok(())
        };
        publish().map_err(|e| {
            let _ = fs::remove_file(temp);
            format!("save {}: {e}", path.display())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Temp(std::path::PathBuf);
    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            Self(std::env::temp_dir().join(format!(
                "hip-kbin-{}-{}.kbin",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            )))
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    #[test]
    fn nist_sha256_vectors() {
        // NIST CAVP SHA256ShortMsg and SHA-256 one- and two-block examples.
        for (msg, expected) in [
            (
                "",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                "abc",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
        ] {
            assert_eq!(sha256_hex(msg.as_bytes()), expected);
        }
        let tmp = Temp::new();
        let million = vec![b'a'; 1_000_000];
        let expected = "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";
        fs::write(&tmp.0, &million).unwrap();
        assert_eq!(sha256_file(&tmp.0).unwrap(), expected);
        let mut hash = Sha256::new();
        for chunk in million.chunks(37) {
            hash.update(chunk);
        }
        assert_eq!(digest_hex(hash.finish()), expected);
    }

    #[test]
    fn atomic_digest_matches_wire_bytes_and_strict_dtype() {
        let tmp = Temp::new();
        let mut f = KbinFile::new();
        f.save(&tmp.0).unwrap();
        f.insert_i32("ids", vec![2], vec![-1, 16_777_217]);
        f.insert("weights", vec![32769], vec![0.25; 32769]);
        let digest = f.write_atomic_and_sha256(&tmp.0).unwrap();
        assert_eq!(digest, sha256_file(&tmp.0).unwrap());
        assert_eq!(digest, sha256_hex(&fs::read(&tmp.0).unwrap()));
        let mut copy = KbinFile::load(&tmp.0).unwrap();
        assert_eq!(copy.get_i32("ids").unwrap(), [-1, 16_777_217]);
        assert_eq!(copy.get_f32("ids").unwrap(), [-1., 16_777_216.]);
        assert!(copy.get_f32_strict("ids").unwrap_err().contains("I32"));
        assert!(copy.get_f32_strict("missing").is_err());
        assert_eq!(copy.get_f32_strict("weights").unwrap(), vec![0.25; 32769]);
        copy.insert("ids", vec![1], vec![2.]);
        assert_eq!(copy.get_f32_strict("ids").unwrap(), [2.]);
        copy.insert("bad", vec![1], vec![]);
        assert!(copy.write_atomic_and_sha256(&tmp.0).is_err());
        assert_eq!(digest, sha256_file(&tmp.0).unwrap());
    }

    #[test]
    fn synthetic_roundtrip_and_failed_replace() {
        let tmp = Temp::new();
        let mut f = KbinFile::new();
        f.insert("weights", vec![2, 2], vec![0.0, 1.0, 2.0, -0.5]);
        f.insert("empty", vec![0, 4], vec![]);
        f.insert("scale", vec![], vec![3.0]);
        f.insert("scale", vec![], vec![4.0]);
        f.save(&tmp.0).unwrap();
        let copy = KbinFile::load(&tmp.0).unwrap();
        assert_eq!(copy.tensors, f.tensors);
        assert_eq!(copy.get("scale").unwrap().data, [4.0]);
        assert_eq!(copy.index.len(), 3);
        assert!(copy.get("missing").is_none());
        f.insert("invalid", vec![3], vec![1.0]);
        assert!(f.save(&tmp.0).is_err());
        assert_eq!(KbinFile::load(&tmp.0).unwrap().tensors, copy.tensors);
    }

    #[test]
    fn exact_unaligned_i32_and_bad_records() {
        let tmp = Temp::new();
        let mut raw = b"KBIN0001".to_vec();
        raw.extend(1u32.to_le_bytes());
        raw.extend(1u32.to_le_bytes());
        raw.push(b'x');
        for word in [1i32, 1, 2, -123, 16_777_217] {
            raw.extend(word.to_le_bytes());
        }
        let parse = |bytes: &[u8]| KbinFile::read_from(&mut &bytes[..], bytes.len() as u64);
        let f = parse(&raw).unwrap();
        assert_eq!(f.get("x").unwrap().data, [-123.0, 16_777_216.0]);
        f.save(&tmp.0).unwrap();
        assert_eq!(fs::read(&tmp.0).unwrap(), raw);
        for n in 0..raw.len() {
            assert!(parse(&raw[..n]).is_err());
        }
        raw.push(0);
        assert!(parse(&raw).is_err());
        raw.pop();
        raw[17] = 99;
        assert!(parse(&raw).is_err());
    }

    #[test]
    fn burn_artifacts_when_present() {
        let dir = Path::new(file!())
            .parent()
            .unwrap()
            .join("../../kora_rs_burn/artifacts");
        if !dir.is_dir() {
            return;
        }
        for item in fs::read_dir(dir).unwrap() {
            let path = item.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("kbin") {
                continue;
            }
            let archive = KbinFile::load(&path).unwrap();
            assert!(!archive.tensors.is_empty());
            let tmp = Temp::new();
            archive.save(&tmp.0).unwrap();
            assert!(fs::read(&tmp.0).unwrap() == fs::read(&path).unwrap());
            eprintln!(
                "{}: {} records, byte-identical",
                path.display(),
                archive.tensors.len()
            );
        }
    }
}
