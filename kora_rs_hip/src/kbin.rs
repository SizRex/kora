//! Burn/PyTorch KBIN0001. Records follow the count immediately, without padding.
//! The wire format defines two little-endian 32-bit types: F32 (0) and I32 (1).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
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

struct KbinWriter {
    out: BufWriter<File>,
    names: HashSet<String>,
    scratch: Vec<u8>,
}

impl KbinWriter {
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
        Self::save_stream(path, |writer| {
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
            Ok(())
        })
    }

    /// Stream borrowed records into a private sibling, then publish the synced archive.
    fn save_stream(
        path: &Path,
        write: impl FnOnce(&mut KbinWriter) -> io::Result<()>,
    ) -> Result<(), String> {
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
                out: BufWriter::with_capacity(CHUNK_BYTES, file),
                names: HashSet::new(),
                scratch: vec![0; CHUNK_BYTES],
            };
            writer.out.write_all(MAGIC)?;
            writer.out.write_all(&0u32.to_le_bytes())?;
            write(&mut writer)?;
            let count = writer.names.len();
            writer.out.seek(SeekFrom::Start(MAGIC.len() as u64))?;
            writer.out.write_all(&(count as u32).to_le_bytes())?;
            writer.out.flush()?;
            writer.out.get_ref().sync_all()?;
            drop(writer);
            fs::rename(temp, path)?;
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
