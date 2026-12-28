//! Zero-dependency binary tensor container (`KBIN0001`) for PyTorch<->Burn weight interop,
//! checkpoint persistence, and exact CPU numerical parity verification against `model_510m.py`.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use burn::module::{Module, ModuleMapper, Param};
use burn::optim::GradientsParams;
use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::config::{ArchMode, KoraConfig};
use crate::dynamics::KoraLoadStates;
use crate::layers::{AmpLinear, DocumentLayout, RopeTable};
use crate::model::KoraModel;
use crate::optim_kora::{KoraSchedule, Optim510M, check_finite_and_collect_norms};

const MAGIC: &[u8; 8] = b"KBIN0001";

#[derive(Clone, Debug)]
pub enum KbinPayload {
    F32(Vec<f32>),
    I32(Vec<i32>),
}

#[derive(Clone, Debug)]
pub struct KbinTensor {
    pub shape: Vec<usize>,
    pub payload: KbinPayload,
}

impl KbinTensor {
    pub fn as_f32(&self) -> &[f32] {
        match &self.payload {
            KbinPayload::F32(v) => v,
            KbinPayload::I32(_) => panic!("expected f32 tensor, got i32"),
        }
    }

    pub fn as_i32(&self) -> &[i32] {
        match &self.payload {
            KbinPayload::I32(v) => v,
            KbinPayload::F32(_) => panic!("expected i32 tensor, got f32"),
        }
    }
}

pub struct KbinArchive {
    pub tensors: HashMap<String, KbinTensor>,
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

pub(crate) struct KbinWriter {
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

    pub(crate) fn f32(&mut self, name: &str, shape: &[usize], values: &[f32]) -> io::Result<()> {
        self.write_values(name, shape, 0, values, f32::to_le_bytes)
    }

    pub(crate) fn i32(&mut self, name: &str, shape: &[usize], values: &[i32]) -> io::Result<()> {
        self.write_values(name, shape, 1, values, i32::to_le_bytes)
    }
}

impl KbinArchive {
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
        let mut tensors = HashMap::new();
        let mut scratch = vec![0; CHUNK_BYTES];
        for _ in 0..count {
            let name_len = read_u32(reader)?;
            if !(1..=MAX_NAME).contains(&name_len) {
                return Err(invalid("invalid KBIN tensor name length"));
            }
            let mut name = vec![0; name_len];
            reader.read_exact(&mut name)?;
            let name = String::from_utf8(name).map_err(|e| invalid(e.to_string()))?;
            if tensors.contains_key(&name) {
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
            let payload = match dtype {
                0 => KbinPayload::F32(read_values(
                    reader,
                    &mut scratch,
                    bytes,
                    f32::from_le_bytes,
                )?),
                1 => KbinPayload::I32(read_values(
                    reader,
                    &mut scratch,
                    bytes,
                    i32::from_le_bytes,
                )?),
                other => {
                    return Err(invalid(format!(
                        "unsupported dtype code {other} for {name}"
                    )));
                }
            };
            tensors.insert(name, KbinTensor { shape, payload });
        }
        if pos != len || reader.read(&mut [0])? != 0 {
            return Err(invalid("trailing bytes in KBIN archive"));
        }
        Ok(Self { tensors })
    }

    pub fn save(path: &Path, items: &[(String, Vec<usize>, KbinPayload)]) -> Result<(), String> {
        Self::save_stream(path, |writer| {
            for (name, shape, payload) in items {
                match payload {
                    KbinPayload::F32(values) => writer.f32(name, shape, values)?,
                    KbinPayload::I32(values) => writer.i32(name, shape, values)?,
                }
            }
            Ok(())
        })
        .map(|_| ())
    }

    /// Stream borrowed records into a private sibling, then publish the synced archive.
    pub(crate) fn save_stream(
        path: &Path,
        write: impl FnOnce(&mut KbinWriter) -> io::Result<()>,
    ) -> Result<usize, String> {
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
        let publish = || -> io::Result<usize> {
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
            Ok(count)
        };
        publish().map_err(|e| {
            let _ = fs::remove_file(temp);
            format!("save {}: {e}", path.display())
        })
    }

    pub fn get(&self, key: &str) -> &KbinTensor {
        self.tensors
            .get(key)
            .unwrap_or_else(|| panic!("missing tensor key '{key}' in KBIN archive"))
    }
}

fn transpose_2d(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

fn transpose_3d_last2(data: &[f32], d0: usize, d1: usize, d2: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; d0 * d1 * d2];
    for e in 0..d0 {
        let base = e * d1 * d2;
        for r in 0..d1 {
            for c in 0..d2 {
                out[base + c * d1 + r] = data[base + r * d2 + c];
            }
        }
    }
    out
}

fn replace_param<const D: usize>(dst: &mut Param<Tensor<D>>, t: Tensor<D>) {
    let id = dst.id;
    let t = if t.device().is_autodiff() {
        t.require_grad()
    } else {
        t
    };
    *dst = Param::initialized(id, t);
}

fn load_param_1d(arch: &KbinArchive, dst: &mut Param<Tensor<1>>, name: &str, dev: &Device) {
    let len = dst.dims()[0];
    let t = arch.get(&format!("weight:{name}"));
    let data = t.as_f32();
    assert_eq!(data.len(), len, "shape mismatch on {name}");
    replace_param(
        dst,
        Tensor::<1>::from_data(TensorData::new(data.to_vec(), [len]), dev),
    );
}

fn load_param_2d(arch: &KbinArchive, dst: &mut Param<Tensor<2>>, name: &str, dev: &Device) {
    let shape = dst.dims();
    let t = arch.get(&format!("weight:{name}"));
    assert_eq!(t.shape, shape, "shape mismatch on {name}");
    replace_param(
        dst,
        Tensor::<2>::from_data(TensorData::new(t.as_f32().to_vec(), shape), dev),
    );
}

fn load_param_3d(arch: &KbinArchive, dst: &mut Param<Tensor<3>>, name: &str, dev: &Device) {
    let shape = dst.dims();
    let t = arch.get(&format!("weight:{name}"));
    assert_eq!(t.shape, shape, "shape mismatch on {name}");
    replace_param(
        dst,
        Tensor::<3>::from_data(TensorData::new(t.as_f32().to_vec(), shape), dev),
    );
}

/// Load a PyTorch `[out, in]` linear weight (and optional bias) into Burn `[in, out]` `AmpLinear`.
fn load_linear(arch: &KbinArchive, lin: &mut AmpLinear, prefix: &str, dev: &Device) {
    let w_key = format!("weight:{prefix}.weight");
    let wt = arch.get(&w_key);
    assert_eq!(wt.shape.len(), 2, "expected 2D weight for {prefix}");
    let [in_dim, out_dim] = lin.weight.dims();
    assert_eq!(
        wt.shape,
        vec![out_dim, in_dim],
        "linear shape mismatch for {prefix}: pt={:?}, burn=[{in_dim}, {out_dim}]",
        wt.shape
    );
    let transposed = transpose_2d(wt.as_f32(), out_dim, in_dim);
    replace_param(
        &mut lin.weight,
        Tensor::<2>::from_data(TensorData::new(transposed, [in_dim, out_dim]), dev),
    );
    if let Some(b_param) = &mut lin.bias {
        load_param_1d(arch, b_param, &format!("{prefix}.bias"), dev);
    }
}

fn load_rms(arch: &KbinArchive, norm: &mut burn::nn::RmsNorm, prefix: &str, dev: &Device) {
    load_param_1d(arch, &mut norm.gamma, &format!("{prefix}.weight"), dev);
}

/// Load all PyTorch `Kora510M` (and optional `V_Stack`) weights + load buffers from a `KBIN0001`
/// archive into `KoraModel`, preserving all existing `ParamId`s.
pub fn load_pytorch_weights(
    arch: &KbinArchive,
    model: &mut KoraModel,
    loads: &mut KoraLoadStates,
    dev: &Device,
) {
    load_pytorch_weights_strict(arch, model, loads, dev)
        .unwrap_or_else(|e| panic!("invalid PyTorch weights: {e}"));
}

/// Check the entire live model schema before replacing any parameter or load buffer.
/// PyTorch does not persist the optional SIGReg reader EMA.
pub fn load_pytorch_weights_strict(
    arch: &KbinArchive,
    model: &mut KoraModel,
    loads: &mut KoraLoadStates,
    dev: &Device,
) -> Result<(), String> {
    let routed = model.layers.iter().filter(|b| b.experts.is_some()).count();
    if loads.moe.len() != routed || loads.sem.len() != model.semantic.len() {
        return Err("load states do not match model routing sites".into());
    }
    if let Some(bank) = &model.bank {
        let [heads, side, _] = bank.k1.dims();
        if loads.sem.iter().any(|s| (s.heads, s.side) != (heads, side)) {
            return Err("semantic load state geometry mismatch".into());
        }
    }
    let mut shapes = pytorch_weight_shapes(model);
    if model.loop_embed.is_none() && arch.tensors.contains_key("weight:loop_embed") {
        return Err(
            "checkpoint contains weight:loop_embed (Kora-Loop) but loop_passes <= 1; pass --loop-passes N"
                .into(),
        );
    }
    let has_delta_in_ckpt = arch.tensors.keys().any(|k| {
        k.starts_with("weight:layers.")
            && (k.ends_with(".delta_alpha.weight") || k.ends_with(".delta_kda_down.weight"))
    });
    let has_delta_in_model = model.layers.iter().any(|b| b.attn.is_deltanet());
    if has_delta_in_ckpt && !has_delta_in_model {
        return Err(
            "checkpoint contains DeltaNet weights but hybrid_deltanet is false; pass --hybrid-deltanet (or --deltanet-kda)"
                .into(),
        );
    }
    let has_kda_in_ckpt = arch
        .tensors
        .keys()
        .any(|k| k.starts_with("weight:layers.") && k.ends_with(".delta_kda_down.weight"));
    let has_kda_in_model = model.layers.iter().any(|b| b.attn.is_kda());
    if has_kda_in_ckpt && !has_kda_in_model {
        return Err(
            "checkpoint contains channel-wise KDA weights (delta_kda_down) but deltanet_kda is false; pass --deltanet-kda"
                .into(),
        );
    }
    if model.bank.is_none() && arch.tensors.contains_key("weight:bank.k1") {
        return Err(
            "checkpoint contains SharedSemBank weights (weight:bank.k1) but no_sembank is true"
                .into(),
        );
    }
    let adaptive = model.ouro_halt.is_some();
    let marker = arch.tensors.get("meta:adaptive_loop");
    if marker.is_some() != adaptive
        || marker.is_some_and(|t| {
            t.shape != [1] || !matches!(&t.payload, KbinPayload::F32(v) if v.as_slice() == [1.0])
        })
        || (!adaptive
            && arch
                .tensors
                .keys()
                .any(|k| k.starts_with("weight:ouro_halt.")))
    {
        return Err(
            "invalid or incompatible meta:adaptive_loop / Ouro head; check --adaptive-loop".into(),
        );
    }
    let has_zc_meta = arch.tensors.contains_key("meta:zero_centered_rms");
    if has_zc_meta != model.zero_centered_rms {
        return Err(if has_zc_meta {
            "checkpoint uses zero-centered RMSNorm offsets (meta:zero_centered_rms) but zero_centered_rms is false; pass --zero-centered-rms".into()
        } else {
            "checkpoint uses standard RMSNorm gains (missing meta:zero_centered_rms) but zero_centered_rms is true; remove --zero-centered-rms".into()
        });
    }
    let has_shared_kv_meta = arch.tensors.contains_key("meta:shared_global_kv");
    if has_shared_kv_meta != model.shared_global_kv {
        return Err(if has_shared_kv_meta {
            "checkpoint uses shared global KV (meta:shared_global_kv) but shared_global_kv is false; pass --shared-global-kv".into()
        } else {
            "checkpoint does not use shared global KV (missing meta:shared_global_kv) but shared_global_kv is true; remove --shared-global-kv".into()
        });
    }
    let ema_key = "weight:sigreg.reader_gate_ema";
    if loads.reader_gate_ema.is_some() && arch.tensors.contains_key(ema_key) {
        shapes.insert(ema_key.into(), vec![model.semantic.len()]);
    }
    for (key, shape) in shapes {
        let tensor = arch
            .tensors
            .get(&key)
            .ok_or_else(|| format!("missing tensor {key}"))?;
        let KbinPayload::F32(values) = &tensor.payload else {
            return Err(format!("expected f32 tensor for {key}"));
        };
        if tensor.shape != shape || values.len() != shape.iter().product::<usize>() {
            return Err(format!(
                "invalid shape for {key}: expected {shape:?}, got {:?}",
                tensor.shape
            ));
        }
    }

    load_param_2d(arch, &mut model.emb, "emb.weight", dev);
    load_rms(arch, &mut model.final_norm, "final", dev);

    if let Some(bl) = &mut model.backout_lam {
        load_param_1d(arch, bl, "backout_lam", dev);
    }
    if let Some(bb) = &mut model.backout_beta {
        load_param_1d(arch, bb, "backout_beta", dev);
    }
    if let Some(head) = &mut model.ouro_halt {
        load_param_1d(arch, &mut head.norm.gamma, "ouro_halt.norm.gamma", dev);
        load_linear(arch, &mut head.gate, "ouro_halt.gate", dev);
    }
    if let Some(le) = &mut model.loop_embed {
        load_param_1d(arch, le, "loop_embed", dev);
    }

    let mut moe_idx = 0usize;
    for (i, blk) in model.layers.iter_mut().enumerate() {
        let p = format!("layers.{i}");
        load_rms(arch, &mut blk.pre, &format!("{p}.pre"), dev);
        load_rms(arch, &mut blk.post, &format!("{p}.post"), dev);
        load_rms(arch, &mut blk.attn.qn, &format!("{p}.qn"), dev);
        load_rms(arch, &mut blk.attn.kn, &format!("{p}.kn"), dev);

        load_linear(arch, &mut blk.attn.q, &format!("{p}.q"), dev);
        load_linear(arch, &mut blk.attn.kv, &format!("{p}.kv"), dev);
        load_linear(arch, &mut blk.attn.out, &format!("{p}.out"), dev);
        if let Some(og) = &mut blk.attn.output_gate {
            load_linear(arch, og, &format!("{p}.output_gate"), dev);
        }
        if let Some(da) = &mut blk.attn.delta_alpha {
            load_linear(arch, da, &format!("{p}.delta_alpha"), dev);
        }
        if let Some(db) = &mut blk.attn.delta_beta {
            load_linear(arch, db, &format!("{p}.delta_beta"), dev);
        }
        if let Some(dab) = &mut blk.attn.delta_alpha_bias {
            load_param_1d(arch, dab, &format!("{p}.delta_alpha_bias"), dev);
        }
        if let Some(kd) = &mut blk.attn.delta_kda_down {
            load_linear(arch, kd, &format!("{p}.delta_kda_down"), dev);
        }
        if let Some(ku) = &mut blk.attn.delta_kda_up {
            load_linear(arch, ku, &format!("{p}.delta_kda_up"), dev);
        }
        if let Some(kb) = &mut blk.attn.delta_kda_bias {
            load_param_1d(arch, kb, &format!("{p}.delta_kda_bias"), dev);
        }

        load_linear(arch, &mut blk.ffn.up, &format!("{p}.up"), dev);
        load_linear(arch, &mut blk.ffn.down, &format!("{p}.down"), dev);

        if let Some(h0) = &mut blk.hc0 {
            load_linear(arch, &mut h0.proj, &format!("{p}.hc.0.proj"), dev);
        }
        if let Some(h1) = &mut blk.hc1 {
            load_linear(arch, &mut h1.proj, &format!("{p}.hc.1.proj"), dev);
        }
        if let Some(c0) = &mut blk.canon0 {
            load_param_2d(arch, &mut c0.weight, &format!("{p}.canon.0.weight"), dev);
        }
        if let Some(c1) = &mut blk.canon1 {
            load_param_2d(arch, &mut c1.weight, &format!("{p}.canon.1.weight"), dev);
        }

        if let Some(exp) = &mut blk.experts {
            load_linear(arch, &mut exp.router, &format!("{p}.experts.router"), dev);
            // PyTorch: up [E, W, d], down [E, d, W] -> Burn: up [E, d, W], down [E, W, d]
            let [e, d, w] = exp.up.dims();
            let pt_up = arch.get(&format!("weight:{p}.experts.up"));
            assert_eq!(pt_up.shape, vec![e, w, d]);
            let up_t = transpose_3d_last2(pt_up.as_f32(), e, w, d);
            replace_param(
                &mut exp.up,
                Tensor::<3>::from_data(TensorData::new(up_t, [e, d, w]), dev),
            );

            let pt_dn = arch.get(&format!("weight:{p}.experts.down"));
            assert_eq!(pt_dn.shape, vec![e, d, w]);
            let dn_t = transpose_3d_last2(pt_dn.as_f32(), e, d, w);
            replace_param(
                &mut exp.down,
                Tensor::<3>::from_data(TensorData::new(dn_t, [e, w, d]), dev),
            );

            if moe_idx < loads.moe.len() {
                let b_v = arch
                    .get(&format!("weight:{p}.experts.bias"))
                    .as_f32()
                    .to_vec();
                let e_v = arch
                    .get(&format!("weight:{p}.experts.ema"))
                    .as_f32()
                    .to_vec();
                let e_len = b_v.len();
                loads.moe[moe_idx].bias =
                    Tensor::<1>::from_data(TensorData::new(b_v, [e_len]), dev);
                loads.moe[moe_idx].ema = Tensor::<1>::from_data(TensorData::new(e_v, [e_len]), dev);
            }
            moe_idx += 1;
        }
    }

    for (idx, dr) in model.depth.iter_mut().enumerate() {
        let layer_id = idx + 1;
        load_param_1d(arch, &mut dr.query, &format!("depth.{layer_id}.query"), dev);
        load_param_1d(
            arch,
            &mut dr.identity_logit,
            &format!("depth.{layer_id}.identity_logit"),
            dev,
        );
        load_param_1d(
            arch,
            &mut dr.value_logits,
            &format!("depth.{layer_id}.value_logits"),
            dev,
        );
        if let Some(val) = &mut dr.value_anchor_logits {
            let k = format!("depth.{layer_id}.value_anchor_logits");
            load_param_2d(arch, val, &k, dev);
        }
    }

    if let Some(mem) = &mut model.memory {
        load_param_2d(arch, &mut mem.table0, "memory.tables.0.weight", dev);
        load_param_2d(arch, &mut mem.table1, "memory.tables.1.weight", dev);
        for s in 0..mem.gates.len() {
            load_linear(arch, &mut mem.gates[s], &format!("memory.gates.{s}"), dev);
        }
        for (s, out) in mem.outs.iter_mut().enumerate() {
            load_linear(arch, out, &format!("memory.out.{s}"), dev);
        }
        if let Some(v3) = &mut mem.v3 {
            for (s, bg) in v3.band_gates.iter_mut().enumerate() {
                load_linear(arch, bg, &format!("memory.v3.band_gates.{s}"), dev);
            }
            load_param_2d(arch, &mut v3.gate_m, "memory.v3.gate_m", dev);
            load_param_2d(arch, &mut v3.stream_scale, "memory.v3.stream_scale", dev);
        }
    }

    if let Some(bank) = &mut model.bank {
        load_param_3d(arch, &mut bank.k1, "bank.k1", dev);
        load_param_3d(arch, &mut bank.k2, "bank.k2", dev);
        load_param_3d(arch, &mut bank.u, "bank.u", dev);
        load_param_2d(arch, &mut bank.values, "bank.values.weight", dev);
    }

    for (idx, sr) in model.semantic.iter_mut().enumerate() {
        let site = model.readers[idx];
        let p = format!("semantic.{site}");
        load_rms(arch, &mut sr.pre, &format!("{p}.pre"), dev);
        load_linear(arch, &mut sr.query, &format!("{p}.query"), dev);
        load_param_1d(arch, &mut sr.log_tau, &format!("{p}.log_tau"), dev);
        if let Some(base) = &mut sr.base {
            load_rms(arch, &mut base.read, &format!("{p}.read"), dev);
            load_linear(arch, &mut base.gate, &format!("{p}.gate"), dev);
        }
        load_linear(arch, &mut sr.out, &format!("{p}.out"), dev);
        if let Some(v2) = &mut sr.v2 {
            load_param_2d(arch, &mut v2.read_w, &format!("{p}.v2.read_w"), dev);
            load_linear(arch, &mut v2.gate_ctx, &format!("{p}.v2.gate_ctx"), dev);
            load_param_2d(arch, &mut v2.gate_r, &format!("{p}.v2.gate_r"), dev);
            load_param_1d(arch, &mut v2.w_sharp, &format!("{p}.v2.w_sharp"), dev);
            load_param_1d(arch, &mut v2.gate_b, &format!("{p}.v2.gate_b"), dev);
            load_param_1d(
                arch,
                &mut v2.stream_scale,
                &format!("{p}.v2.stream_scale"),
                dev,
            );
        }
        if idx < loads.sem.len() {
            let sh = loads.sem[idx].heads;
            let sn = loads.sem[idx].side;
            let b1 = arch.get(&format!("weight:{p}.b1")).as_f32().to_vec();
            let b2 = arch.get(&format!("weight:{p}.b2")).as_f32().to_vec();
            let e1 = arch.get(&format!("weight:{p}.ema1")).as_f32().to_vec();
            let e2 = arch.get(&format!("weight:{p}.ema2")).as_f32().to_vec();
            loads.sem[idx].b1 = Tensor::<2>::from_data(TensorData::new(b1, [sh, sn]), dev);
            loads.sem[idx].b2 = Tensor::<2>::from_data(TensorData::new(b2, [sh, sn]), dev);
            loads.sem[idx].ema1 = Tensor::<2>::from_data(TensorData::new(e1, [sh, sn]), dev);
            loads.sem[idx].ema2 = Tensor::<2>::from_data(TensorData::new(e2, [sh, sn]), dev);
        }
    }

    if let Some(ptr) = &mut model.pointer {
        load_linear(arch, &mut ptr.q, "pointer.q", dev);
        load_linear(arch, &mut ptr.k, "pointer.k", dev);
        load_linear(arch, &mut ptr.v, "pointer.v", dev);
        load_param_2d(arch, &mut ptr.qn_w, "pointer.qn_w", dev);
        load_param_2d(arch, &mut ptr.kn_w, "pointer.kn_w", dev);
        load_param_1d(arch, &mut ptr.log_scale, "pointer.log_scale", dev);
        load_param_1d(arch, &mut ptr.beta1, "pointer.beta1", dev);
        load_param_1d(arch, &mut ptr.beta2, "pointer.beta2", dev);
        load_param_1d(
            arch,
            &mut ptr.witness0.credit,
            "pointer.witness.0.credit",
            dev,
        );
        load_param_1d(
            arch,
            &mut ptr.witness0.trust,
            "pointer.witness.0.trust",
            dev,
        );
        load_param_1d(
            arch,
            &mut ptr.witness1.credit,
            "pointer.witness.1.credit",
            dev,
        );
        load_param_1d(
            arch,
            &mut ptr.witness1.trust,
            "pointer.witness.1.trust",
            dev,
        );
        load_linear(arch, &mut ptr.gate, "pointer.gate", dev);
        load_param_1d(arch, &mut ptr.confidence, "pointer.confidence", dev);
        load_linear(arch, &mut ptr.head_ctrl, "pointer.head_ctrl", dev);
        load_param_1d(arch, &mut ptr.w_sharp, "pointer.w_sharp", dev);
        load_param_1d(arch, &mut ptr.u_cmp, "pointer.u_cmp", dev);
        load_param_1d(arch, &mut ptr.self_bias_1, "pointer.self_bias_1", dev);
        if let Some(v5) = &mut ptr.v5 {
            load_param_2d(arch, &mut v5.w_ver, "pointer.v5.w_ver", dev);
            load_param_1d(arch, &mut v5.w_agr, "pointer.v5.w_agr", dev);
            load_param_1d(arch, &mut v5.v_gate, "pointer.v5.v_gate", dev);
            load_param_1d(arch, &mut v5.v_mix, "pointer.v5.v_mix", dev);
            load_param_1d(arch, &mut v5.v_agr_gate, "pointer.v5.v_agr_gate", dev);
        }
    }

    if let Some(ref mut ema) = loads.reader_gate_ema
        && let Some(t) = arch.tensors.get("weight:sigreg.reader_gate_ema")
    {
        let v = t.as_f32().to_vec();
        let n = v.len();
        *ema = Tensor::<1>::from_data(TensorData::new(v, [n]), dev);
    }
    Ok(())
}

// The same traversal supplies the checkpoint schema and the actual payloads.
// Inspecting shapes never downloads weights or transposes tensor data.
type WeightSink<'a> = dyn FnMut(&str, Vec<usize>, &dyn Fn() -> Vec<f32>) + 'a;

fn push_f32<const D: usize>(items: &mut WeightSink<'_>, name: &str, tensor: Tensor<D>) {
    items(name, tensor.dims().to_vec(), &|| {
        tensor.clone().into_data().try_to_vec().unwrap()
    });
}

fn push_scalar(items: &mut WeightSink<'_>, name: &str, tensor: Tensor<1>) {
    assert_eq!(tensor.dims(), [1]);
    items(name, Vec::new(), &|| {
        tensor.clone().into_data().try_to_vec().unwrap()
    });
}

fn push_linear(items: &mut WeightSink<'_>, lin: &AmpLinear, prefix: &str) {
    let [in_dim, out_dim] = lin.weight.dims();
    items(&format!("{prefix}.weight"), vec![out_dim, in_dim], &|| {
        let data: Vec<f32> = lin.weight.val().into_data().try_to_vec().unwrap();
        transpose_2d(&data, in_dim, out_dim)
    });
    if let Some(b) = &lin.bias {
        push_f32(items, &format!("{prefix}.bias"), b.val());
    }
}

fn visit_pytorch_weights(
    model: &KoraModel,
    loads: Option<&KoraLoadStates>,
    items: &mut WeightSink<'_>,
) {
    push_f32(items, "emb.weight", model.emb.val());
    push_f32(items, "final.weight", model.final_norm.gamma.val());
    if let Some(bl) = &model.backout_lam {
        push_f32(items, "backout_lam", bl.val());
    }
    if let Some(bb) = &model.backout_beta {
        push_scalar(items, "backout_beta", bb.val());
    }
    if let Some(head) = &model.ouro_halt {
        push_f32(items, "ouro_halt.norm.gamma", head.norm.gamma.val());
        push_linear(items, &head.gate, "ouro_halt.gate");
    }
    if let Some(le) = &model.loop_embed {
        push_f32(items, "loop_embed", le.val());
    }

    let mut moe_idx = 0usize;
    for (i, blk) in model.layers.iter().enumerate() {
        let p = format!("layers.{i}");
        push_f32(items, &format!("{p}.pre.weight"), blk.pre.gamma.val());
        push_f32(items, &format!("{p}.post.weight"), blk.post.gamma.val());
        push_f32(items, &format!("{p}.qn.weight"), blk.attn.qn.gamma.val());
        push_f32(items, &format!("{p}.kn.weight"), blk.attn.kn.gamma.val());
        push_linear(items, &blk.attn.q, &format!("{p}.q"));
        push_linear(items, &blk.attn.kv, &format!("{p}.kv"));
        push_linear(items, &blk.attn.out, &format!("{p}.out"));
        if let Some(og) = &blk.attn.output_gate {
            push_linear(items, og, &format!("{p}.output_gate"));
        }
        if let Some(da) = &blk.attn.delta_alpha {
            push_linear(items, da, &format!("{p}.delta_alpha"));
        }
        if let Some(db) = &blk.attn.delta_beta {
            push_linear(items, db, &format!("{p}.delta_beta"));
        }
        if let Some(dab) = &blk.attn.delta_alpha_bias {
            push_f32(items, &format!("{p}.delta_alpha_bias"), dab.val());
        }
        if let Some(kd) = &blk.attn.delta_kda_down {
            push_linear(items, kd, &format!("{p}.delta_kda_down"));
        }
        if let Some(ku) = &blk.attn.delta_kda_up {
            push_linear(items, ku, &format!("{p}.delta_kda_up"));
        }
        if let Some(kb) = &blk.attn.delta_kda_bias {
            push_f32(items, &format!("{p}.delta_kda_bias"), kb.val());
        }
        push_linear(items, &blk.ffn.up, &format!("{p}.up"));
        push_linear(items, &blk.ffn.down, &format!("{p}.down"));
        if let Some(h0) = &blk.hc0 {
            push_linear(items, &h0.proj, &format!("{p}.hc.0.proj"));
        }
        if let Some(h1) = &blk.hc1 {
            push_linear(items, &h1.proj, &format!("{p}.hc.1.proj"));
        }
        if let Some(c0) = &blk.canon0 {
            push_f32(items, &format!("{p}.canon.0.weight"), c0.weight.val());
        }
        if let Some(c1) = &blk.canon1 {
            push_f32(items, &format!("{p}.canon.1.weight"), c1.weight.val());
        }
        if let Some(exp) = &blk.experts {
            push_linear(items, &exp.router, &format!("{p}.experts.router"));
            let [e, d, w] = exp.up.dims();
            items(&format!("{p}.experts.up"), vec![e, w, d], &|| {
                let raw: Vec<f32> = exp.up.val().into_data().try_to_vec().unwrap();
                transpose_3d_last2(&raw, e, d, w)
            });
            items(&format!("{p}.experts.down"), vec![e, d, w], &|| {
                let raw: Vec<f32> = exp.down.val().into_data().try_to_vec().unwrap();
                transpose_3d_last2(&raw, e, w, d)
            });
            if let Some(state) = loads.and_then(|l| l.moe.get(moe_idx)) {
                push_f32(items, &format!("{p}.experts.bias"), state.bias.clone());
                push_f32(items, &format!("{p}.experts.ema"), state.ema.clone());
            }
            moe_idx += 1;
        }
    }

    for (idx, dr) in model.depth.iter().enumerate() {
        let lid = idx + 1;
        push_f32(items, &format!("depth.{lid}.query"), dr.query.val());
        push_scalar(
            items,
            &format!("depth.{lid}.identity_logit"),
            dr.identity_logit.val(),
        );
        push_f32(
            items,
            &format!("depth.{lid}.value_logits"),
            dr.value_logits.val(),
        );
        if let Some(val) = &dr.value_anchor_logits {
            push_f32(
                items,
                &format!("depth.{lid}.value_anchor_logits"),
                val.val(),
            );
        }
    }

    if let Some(mem) = &model.memory {
        push_f32(items, "memory.tables.0.weight", mem.table0.val());
        push_f32(items, "memory.tables.1.weight", mem.table1.val());
        for s in 0..mem.gates.len() {
            push_linear(items, &mem.gates[s], &format!("memory.gates.{s}"));
        }
        for (s, out) in mem.outs.iter().enumerate() {
            push_linear(items, out, &format!("memory.out.{s}"));
        }
        if let Some(v3) = &mem.v3 {
            for (s, bg) in v3.band_gates.iter().enumerate() {
                push_linear(items, bg, &format!("memory.v3.band_gates.{s}"));
            }
            push_f32(items, "memory.v3.gate_m", v3.gate_m.val());
            push_f32(items, "memory.v3.stream_scale", v3.stream_scale.val());
        }
    }

    if let Some(bank) = &model.bank {
        push_f32(items, "bank.k1", bank.k1.val());
        push_f32(items, "bank.k2", bank.k2.val());
        push_f32(items, "bank.u", bank.u.val());
        push_f32(items, "bank.values.weight", bank.values.val());
    }

    for (idx, sr) in model.semantic.iter().enumerate() {
        let site = model.readers[idx];
        let p = format!("semantic.{site}");
        push_f32(items, &format!("{p}.pre.weight"), sr.pre.gamma.val());
        push_linear(items, &sr.query, &format!("{p}.query"));
        push_f32(items, &format!("{p}.log_tau"), sr.log_tau.val());
        if let Some(base) = &sr.base {
            push_f32(items, &format!("{p}.read.weight"), base.read.gamma.val());
            push_linear(items, &base.gate, &format!("{p}.gate"));
        }
        push_linear(items, &sr.out, &format!("{p}.out"));
        if let Some(v2) = &sr.v2 {
            push_f32(items, &format!("{p}.v2.read_w"), v2.read_w.val());
            push_linear(items, &v2.gate_ctx, &format!("{p}.v2.gate_ctx"));
            push_f32(items, &format!("{p}.v2.gate_r"), v2.gate_r.val());
            push_f32(items, &format!("{p}.v2.w_sharp"), v2.w_sharp.val());
            push_f32(items, &format!("{p}.v2.gate_b"), v2.gate_b.val());
            push_f32(
                items,
                &format!("{p}.v2.stream_scale"),
                v2.stream_scale.val(),
            );
        }
        if let Some(state) = loads.and_then(|l| l.sem.get(idx)) {
            push_f32(items, &format!("{p}.b1"), state.b1.clone());
            push_f32(items, &format!("{p}.b2"), state.b2.clone());
            push_f32(items, &format!("{p}.ema1"), state.ema1.clone());
            push_f32(items, &format!("{p}.ema2"), state.ema2.clone());
        }
    }

    if let Some(ptr) = &model.pointer {
        push_linear(items, &ptr.q, "pointer.q");
        push_linear(items, &ptr.k, "pointer.k");
        push_linear(items, &ptr.v, "pointer.v");
        push_f32(items, "pointer.qn_w", ptr.qn_w.val());
        push_f32(items, "pointer.kn_w", ptr.kn_w.val());
        push_f32(items, "pointer.log_scale", ptr.log_scale.val());
        push_f32(items, "pointer.beta1", ptr.beta1.val());
        push_f32(items, "pointer.beta2", ptr.beta2.val());
        push_scalar(items, "pointer.witness.0.credit", ptr.witness0.credit.val());
        push_scalar(items, "pointer.witness.0.trust", ptr.witness0.trust.val());
        push_scalar(items, "pointer.witness.1.credit", ptr.witness1.credit.val());
        push_scalar(items, "pointer.witness.1.trust", ptr.witness1.trust.val());
        push_linear(items, &ptr.gate, "pointer.gate");
        push_scalar(items, "pointer.confidence", ptr.confidence.val());
        push_linear(items, &ptr.head_ctrl, "pointer.head_ctrl");
        push_f32(items, "pointer.w_sharp", ptr.w_sharp.val());
        push_f32(items, "pointer.u_cmp", ptr.u_cmp.val());
        push_scalar(items, "pointer.self_bias_1", ptr.self_bias_1.val());
        if let Some(v5) = &ptr.v5 {
            push_f32(items, "pointer.v5.w_ver", v5.w_ver.val());
            push_f32(items, "pointer.v5.w_agr", v5.w_agr.val());
            push_f32(items, "pointer.v5.v_gate", v5.v_gate.val());
            push_f32(items, "pointer.v5.v_mix", v5.v_mix.val());
            push_f32(items, "pointer.v5.v_agr_gate", v5.v_agr_gate.val());
        }
    }
    if let Some(ema) = loads.and_then(|l| l.reader_gate_ema.as_ref()) {
        push_f32(items, "sigreg.reader_gate_ema", ema.clone());
    }
}

/// PyTorch layout of the trainable parameters and persistent routing buffers.
pub(crate) fn pytorch_weight_shapes(model: &KoraModel) -> HashMap<String, Vec<usize>> {
    let mut shapes = HashMap::new();
    visit_pytorch_weights(model, None, &mut |name, shape, _| {
        shapes.insert(format!("weight:{name}"), shape);
    });
    for (i, layer) in model.layers.iter().enumerate() {
        if let Some(experts) = &layer.experts {
            for suffix in ["bias", "ema"] {
                shapes.insert(
                    format!("weight:layers.{i}.experts.{suffix}"),
                    vec![experts.n_experts],
                );
            }
        }
    }
    if let Some(bank) = &model.bank {
        let [heads, side, _] = bank.k1.dims();
        for &site in &model.readers {
            for suffix in ["b1", "b2", "ema1", "ema2"] {
                shapes.insert(
                    format!("weight:semantic.{site}.{suffix}"),
                    vec![heads, side],
                );
            }
        }
    }
    shapes
}

/// Collect all KoraModel weights & KoraLoadStates into an ordered tensor list (zero disk I/O).
pub fn collect_pytorch_weights(
    model: &KoraModel,
    loads: &KoraLoadStates,
) -> Vec<(String, Vec<usize>, KbinPayload)> {
    let mut items = Vec::new();
    visit_pytorch_weights(model, Some(loads), &mut |name, shape, read| {
        items.push((format!("weight:{name}"), shape, KbinPayload::F32(read())));
    });
    if model.ouro_halt.is_some() {
        items.push((
            "meta:adaptive_loop".into(),
            vec![1],
            KbinPayload::F32(vec![1.0]),
        ));
    }
    if model.zero_centered_rms {
        items.push((
            "meta:zero_centered_rms".to_string(),
            vec![1],
            KbinPayload::F32(vec![1.0]),
        ));
    }
    if model.shared_global_kv {
        items.push((
            "meta:shared_global_kv".to_string(),
            vec![1],
            KbinPayload::F32(vec![1.0]),
        ));
    }
    items
}

/// Pure in-memory `KbinArchive` snapshot of per-parameter gradients in exact PyTorch layout.
fn snapshot_pytorch_grads(model: &KoraModel, grads: &GradientsParams) -> KbinArchive {
    struct GradToWeight<'a> {
        grads: &'a GradientsParams,
    }
    impl<'a> ModuleMapper for GradToWeight<'a> {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let id = param.id;
            let g = self
                .grads
                .get::<D>(id)
                .unwrap_or_else(|| panic!("missing raw gradient for {id:?}"));
            Param::initialized(id, g.detach())
        }
    }
    let mut mapper = GradToWeight { grads };
    let grad_model = model.clone().map(&mut mapper);
    let empty_loads = KoraLoadStates {
        moe: Vec::new(),
        sem: Vec::new(),
        reader_gate_ema: None,
        sem_heads: 0,
        gentle_sem_floor: false,
    };
    snapshot_pytorch_weights(&grad_model, &empty_loads)
}

/// Pure in-memory `KbinArchive` snapshot of `KoraModel` + `KoraLoadStates` (used by TriSWA).
pub fn snapshot_pytorch_weights(model: &KoraModel, loads: &KoraLoadStates) -> KbinArchive {
    let items = collect_pytorch_weights(model, loads);
    let mut tensors = HashMap::with_capacity(items.len());
    for (name, shape, payload) in items {
        tensors.insert(name, KbinTensor { shape, payload });
    }
    KbinArchive { tensors }
}

/// Save all KoraModel weights & KoraLoadStates into a PyTorch-compatible `KBIN0001` checkpoint.
pub fn save_pytorch_weights(
    model: &KoraModel,
    loads: &KoraLoadStates,
    path: &Path,
) -> Result<usize, String> {
    KbinArchive::save_stream(path, |writer| {
        let mut result = Ok(());
        visit_pytorch_weights(model, Some(loads), &mut |name, shape, read| {
            if result.is_ok() {
                result = writer.f32(&format!("weight:{name}"), &shape, &read());
            }
        });
        if result.is_ok() && model.ouro_halt.is_some() {
            result = writer.f32("meta:adaptive_loop", &[1], &[1.0]);
        }
        if result.is_ok() && model.zero_centered_rms {
            result = writer.f32("meta:zero_centered_rms", &[1], &[1.0]);
        }
        if result.is_ok() && model.shared_global_kv {
            result = writer.f32("meta:shared_global_kv", &[1], &[1.0]);
        }
        result
    })
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "slice length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b.iter())
        // f32::max would otherwise silently discard NaN differences.
        .map(|(&x, &y)| {
            let diff = (x - y).abs();
            if diff.is_finite() {
                diff
            } else {
                f32::INFINITY
            }
        })
        .fold(0.0f32, f32::max)
}

/// Run exact component-by-component CPU parity test against PyTorch `Kora510M(mini_510m)`.
pub fn run_pytorch_parity(ref_path: &Path) {
    run_forward_parity(ref_path, KoraConfig::mini(ArchMode::Full), 1e-5)
}

/// PyTorch V_Stack fixture uses two KV heads and 32 memory channels.
pub fn run_vstack_parity(ref_path: &Path) {
    let mut cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
    cfg.context = 64;
    cfg.kv = 2;
    cfg.mem = 32;
    cfg.enable_e2_sigreg = false;
    run_forward_parity(ref_path, cfg, 1e-4);
}

fn run_forward_parity(ref_path: &Path, cfg: KoraConfig, tol: f32) {
    println!(
        "=== Kora v3.0 Burn vs PyTorch CPU Parity (V_Stack={}, Device::flex) ===",
        cfg.vstack
    );
    println!("Reference archive: {}", ref_path.display());

    let arch = KbinArchive::load(ref_path).expect("failed to load KBIN0001 archive");
    let dev = Device::flex();
    let mut model = KoraModel::new(&cfg, &dev);
    assert_eq!(model.census(), cfg.expected_full_counts());
    assert_eq!(
        model.census().stored,
        if cfg.vstack { 332_988 } else { 305_838 }
    );
    let mut loads = KoraLoadStates::new(&cfg, &dev);
    load_pytorch_weights(&arch, &mut model, &mut loads, &dev);

    let x_ref = arch.get("input:x");
    let y_ref = arch.get("input:y");
    assert_eq!(x_ref.shape, [2, 32]);
    assert_eq!(y_ref.shape, x_ref.shape);
    let b = x_ref.shape[0];
    let t = x_ref.shape[1];
    let x_i32 = x_ref.as_i32().to_vec();
    let y_i32 = y_ref.as_i32().to_vec();
    let x_u32: Vec<u32> = x_i32.iter().map(|&v| v as u32).collect();
    let y_u32: Vec<u32> = y_i32.iter().map(|&v| v as u32).collect();

    let rope = RopeTable::new(&cfg);
    let layout = DocumentLayout::build(
        &x_u32,
        &y_u32,
        b,
        t,
        cfg.bos_id,
        cfg.vocab as u32,
        &rope,
        &dev,
    );

    let scalar = |name: &str| {
        let t = arch.get(name);
        assert!(t.shape.is_empty(), "expected scalar for {name}");
        let [v] = *t.as_f32() else {
            panic!("expected exactly one value for {name}")
        };
        v
    };
    for key in [
        "docs",
        "rel",
        "prev",
        "prev2",
        "valid",
        "ptr_pre_gate",
        "ptr_target_mass",
        "ptr_enabled",
    ] {
        assert_eq!(arch.get(&format!("ref:{key}")).shape, [b, t], "{key} shape");
    }
    assert_eq!(arch.get("ref:engram_mem").shape, [b, t, 2 * cfg.mem]);
    assert_eq!(arch.get("ref:h_final").shape, [b, t, cfg.d]);
    assert_eq!(
        arch.get("ref:moe_counts").shape,
        [cfg.routed_sites().len(), cfg.experts]
    );
    assert_eq!(
        arch.get("ref:sem_counts").shape,
        [cfg.readers.len(), 2, cfg.sem_heads, cfg.sem_side]
    );
    let valid = layout
        .valid_f
        .clone()
        .int()
        .into_data()
        .try_into_vec_as::<i32>()
        .unwrap();
    assert_eq!(
        valid,
        arch.get("ref:valid").as_i32(),
        "valid target mask mismatch"
    );

    // 1. Check DocumentLayout exact parity
    assert_eq!(
        layout.docs_cpu,
        arch.get("ref:docs").as_i32(),
        "docs layout mismatch"
    );
    let rel_i32: Vec<i32> = layout.rel_cpu.iter().map(|&v| v as i32).collect();
    assert_eq!(rel_i32, arch.get("ref:rel").as_i32(), "rel layout mismatch");
    let prev_i32: Vec<i32> = layout.prev_cpu.iter().map(|&v| v as i32).collect();
    let prev2_i32: Vec<i32> = layout.prev2_cpu.iter().map(|&v| v as i32).collect();
    assert_eq!(
        prev_i32,
        arch.get("ref:prev").as_i32(),
        "prev layout mismatch"
    );
    assert_eq!(
        prev2_i32,
        arch.get("ref:prev2").as_i32(),
        "prev2 layout mismatch"
    );
    println!("[PASS] DocumentLayout (docs, rel, prev, prev2): exact bit-for-bit match");

    // 2. Check SkipHashEngram exact parity
    let engram_mem = model.memory.as_ref().unwrap().lookup(&layout, false, &dev);
    let engram_v: Vec<f32> = engram_mem.into_data().try_to_vec().unwrap();
    let engram_err = max_abs_diff(&engram_v, arch.get("ref:engram_mem").as_f32());
    println!("[INFO] SkipHashEngram mem max_abs_diff = {engram_err:.3e}");
    assert!(engram_err < 1e-6, "SkipHashEngram mismatch: {engram_err}");

    // 3. Check full trunk `h_final`, `moe_counts`, `sem_counts`
    let x_t = Tensor::<2, Int>::from_data(TensorData::new(x_i32, [b, t]), &dev);
    let y_t = Tensor::<2, Int>::from_data(TensorData::new(y_i32, [b, t]), &dev);
    let (h_final, moe_counts, sem_counts, gate_sums, _) =
        model.forward_features(x_t.clone(), &layout, &loads, None, 0.0, false, false);

    let h_v: Vec<f32> = h_final.clone().into_data().try_to_vec().unwrap();
    let h_err = max_abs_diff(&h_v, arch.get("ref:h_final").as_f32());
    println!("[INFO] Trunk h_final       max_abs_diff = {h_err:.3e}");

    if cfg.vstack {
        // This fixture detects the former shared-delta V2 ablation (h error > 1e-3).
        let (tap_h, taps) = model.forward_taps(x_t.clone(), &layout, &loads, false);
        assert_eq!(
            arch.get("ref:taps").shape,
            [b, t, cfg.anchors().len(), cfg.d]
        );
        let taps = Tensor::stack::<4>(taps, 2)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let err = max_abs_diff(&taps, arch.get("ref:taps").as_f32());
        assert!(err < tol, "V4 taps mismatch: {err}");
        let tap_h = tap_h.into_data().try_to_vec::<f32>().unwrap();
        assert!(
            max_abs_diff(&tap_h, &h_v) < tol,
            "forward_taps and forward_features disagree"
        );
        let gates = Tensor::cat(gate_sums, 0)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(arch.get("ref:sem_gate_sums").shape, [cfg.readers.len()]);
        let gate_err = max_abs_diff(&gates, arch.get("ref:sem_gate_sums").as_f32());
        assert!(gate_err < tol, "V2 gate sums mismatch: {gate_err}");
        println!("[INFO] V4 taps max_abs_diff = {err:.3e}, V2 gate sums = {gate_err:.3e}");
    }

    let mut moe_flat = Vec::new();
    for mc in &moe_counts {
        let v: Vec<f32> = mc.clone().into_data().try_to_vec().unwrap();
        moe_flat.extend_from_slice(&v);
    }
    let moe_err = max_abs_diff(&moe_flat, arch.get("ref:moe_counts").as_f32());
    println!("[INFO] MoE route counts    max_abs_diff = {moe_err:.3e}");

    let mut sem_flat = Vec::new();
    for (ci, cj) in &sem_counts {
        let vi: Vec<f32> = ci.clone().into_data().try_to_vec().unwrap();
        let vj: Vec<f32> = cj.clone().into_data().try_to_vec().unwrap();
        sem_flat.extend_from_slice(&vi);
        sem_flat.extend_from_slice(&vj);
    }
    let sem_err = max_abs_diff(&sem_flat, arch.get("ref:sem_counts").as_f32());
    println!("[INFO] SemBank counts      max_abs_diff = {sem_err:.3e}");

    // 4. Check DualCopyDoc + Witness
    let ptr_out =
        model
            .pointer
            .as_ref()
            .unwrap()
            .forward(h_final.clone(), &y_u32, &layout, false, false);
    let pg_v: Vec<f32> = ptr_out.pre_gate.clone().into_data().try_to_vec().unwrap();
    let tm_v: Vec<f32> = ptr_out
        .target_mass
        .clone()
        .into_data()
        .try_to_vec()
        .unwrap();
    let en_v: Vec<f32> = ptr_out.enabled.clone().into_data().try_to_vec().unwrap();

    let pg_err = max_abs_diff(&pg_v, arch.get("ref:ptr_pre_gate").as_f32());
    let tm_err = max_abs_diff(&tm_v, arch.get("ref:ptr_target_mass").as_f32());
    let en_err = max_abs_diff(&en_v, arch.get("ref:ptr_enabled").as_f32());
    println!("[INFO] DualCopyDoc pre_gate    max_abs_diff = {pg_err:.3e}");
    println!("[INFO] DualCopyDoc target_mass max_abs_diff = {tm_err:.3e}");
    println!("[INFO] DualCopyDoc enabled     max_abs_diff = {en_err:.3e}");

    // Eval retains the base anchor but turns off the z-loss.
    let (eval_loss_t, eval_info) = model.forward_loss(
        x_t.clone(),
        y_t.clone(),
        &y_u32,
        &layout,
        &loads,
        None,
        0.0,
        17,
        false,
        false,
    );
    let eval_loss: f32 = eval_loss_t.into_scalar();
    let eval_mix = eval_info.mix_nll.into_scalar::<f32>();
    let eval_base = eval_info.base_nll.into_scalar::<f32>();
    assert!(
        (eval_mix - scalar("ref:mix_nll")).abs() < tol,
        "eval mix_nll"
    );
    assert!(
        (eval_base - scalar("ref:base_nll")).abs() < tol,
        "eval base_nll"
    );
    let ref_eval_loss = scalar("ref:eval_loss");
    let eval_err = (eval_loss - ref_eval_loss).abs();
    println!(
        "[INFO] eval_loss  : burn={eval_loss:.8} vs pt={ref_eval_loss:.8} (diff={eval_err:.3e})"
    );
    assert!(eval_err < tol, "eval_loss mismatch: {eval_err}");

    // 5. Check ChunkedCopyCE + ConfidenceGuard + train_loss
    let (train_loss_t, info) = model.forward_loss(
        x_t, y_t, &y_u32, &layout, &loads, None, 0.0, 17, true, false,
    );
    let train_loss: f32 = train_loss_t.into_scalar();
    let ref_mix = scalar("ref:train_mix_nll");
    let ref_base = scalar("ref:train_base_nll");
    let ref_loss = scalar("ref:train_loss");

    let mix_nll: f32 = info.mix_nll.into_scalar();
    let base_nll: f32 = info.base_nll.into_scalar();
    let mix_err = (mix_nll - ref_mix).abs();
    let base_err = (base_nll - ref_base).abs();
    let loss_err = (train_loss - ref_loss).abs();
    println!(
        "[INFO] mix_nll    : burn={:.8} vs pt={:.8} (diff={mix_err:.3e})",
        mix_nll, ref_mix
    );
    println!(
        "[INFO] base_nll   : burn={:.8} vs pt={:.8} (diff={base_err:.3e})",
        base_nll, ref_base
    );
    println!(
        "[INFO] train_loss : burn={:.8} vs pt={:.8} (diff={loss_err:.3e})",
        train_loss, ref_loss
    );

    if cfg.vstack {
        let z_loss = train_loss - mix_nll - cfg.base_anchor * base_nll;
        assert!(
            (z_loss - scalar("ref:train_z_loss")).abs() < tol,
            "V_Stack z-loss"
        );
        let train_moe = Tensor::stack::<2>(info.moe_counts, 0);
        let train_sem = Tensor::stack::<4>(
            info.sem_counts
                .into_iter()
                .map(|(i, j)| Tensor::stack::<3>(vec![i, j], 0))
                .collect(),
            0,
        );
        for (name, shape, values) in [
            (
                "ref:train_moe_counts",
                train_moe.dims().to_vec(),
                train_moe.into_data(),
            ),
            (
                "ref:train_sem_counts",
                train_sem.dims().to_vec(),
                train_sem.into_data(),
            ),
        ] {
            assert_eq!(shape, arch.get(name).shape, "{name} shape");
            assert_eq!(
                values.try_to_vec::<f32>().unwrap(),
                arch.get(name).as_f32(),
                "{name}"
            );
        }
    }
    assert!(h_err < tol, "h_final parity failed: {h_err}");
    assert!(moe_err == 0.0, "moe_counts mismatch: {moe_err}");
    assert!(sem_err == 0.0, "sem_counts mismatch: {sem_err}");
    assert!(en_err == 0.0, "ptr_enabled mismatch: {en_err}");
    assert!(pg_err < tol, "ptr_pre_gate mismatch: {pg_err}");
    assert!(tm_err < tol, "ptr_target_mass mismatch: {tm_err}");
    assert!(mix_err < tol, "mix_nll mismatch: {mix_err}");
    assert!(base_err < tol, "base_nll mismatch: {base_err}");
    assert!(loss_err < tol, "train_loss mismatch: {loss_err}");
    println!(
        "\nEXACT PYTORCH <-> BURN NUMERICAL PARITY VERIFIED (< {tol:.0e} ACROSS EVERY SUBSYSTEM)!"
    );
}

const PARITY_TOL: f32 = 2e-6;

/// All reference names and shapes are mandatory. In particular a missing
/// gradient must never be treated as an all-zero gradient.
fn rmse_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y) as f64;
        if !d.is_finite() {
            return f64::INFINITY;
        }
        sum_sq += d * d;
    }
    (sum_sq / a.len() as f64).sqrt()
}

fn check_snapshot(
    reference: &KbinArchive,
    prefix: &str,
    actual: KbinArchive,
    expected_count: usize,
) {
    let mut errors = Vec::new();
    for (key, pt) in &reference.tensors {
        let Some(name) = key.strip_prefix(prefix) else {
            continue;
        };
        let burn = actual.get(&format!("weight:{name}"));
        assert_eq!(burn.shape, pt.shape, "shape mismatch for {key}");
        let max_err = max_abs_diff(burn.as_f32(), pt.as_f32());
        let rmse = rmse_diff(burn.as_f32(), pt.as_f32());
        errors.push((max_err, rmse, name));
    }
    assert_eq!(
        errors.len(),
        expected_count,
        "incomplete {prefix} reference"
    );
    // reader_gate_ema is non-persistent in PyTorch and only stored by Rust checkpoints.
    let extra_ema = usize::from(actual.tensors.contains_key("weight:sigreg.reader_gate_ema"));
    assert_eq!(
        actual.tensors.len(),
        expected_count + extra_ema,
        "wrong {prefix} snapshot size"
    );
    errors.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(b.2)));
    println!("  {prefix} compared {expected_count} tensors, top 10 max_abs_diff (rmse):");
    for (err, rmse, name) in errors.iter().take(10) {
        println!("    {err:.3e} (rmse={rmse:.3e})  {name}");
    }
    // After 2 steps, shape-grouped batched GEMMs can flip a single zero-crossing `w*u == ±1e-9`
    // Cautious Weight Decay indicator (~lr*wd*|w| ~= 1e-4) while tensor RMSE stays < 2e-6.
    let max_tol = if prefix == "after2:" {
        2e-4
    } else {
        PARITY_TOL
    };
    for (err, rmse, name) in errors {
        assert!(
            err < max_tol && rmse < f64::from(PARITY_TOL),
            "{prefix}{name} max_abs_diff={err:.3e} rmse={rmse:.3e}"
        );
    }
}

fn check_losses(reference: &KbinArchive, stage: &str, loss: f32, mix: f32) {
    for (metric, value) in [("loss", loss), ("mix", mix)] {
        let key = format!("ref:{stage}_{metric}");
        let [pt] = *reference.get(&key).as_f32() else {
            panic!("expected exactly one reference value for {key}");
        };
        let diff = (value - pt).abs();
        println!("  {stage} {metric}: burn={value:.8} vs pt={pt:.8} (diff={diff:.3e})");
        assert!(diff < PARITY_TOL, "{key} parity failed: diff={diff:.3e}");
    }
}

/// Run exact 2-step CPU `Optim510M` training parity against PyTorch `optim_510m.py`
/// (checks forward + backward + NorMuon + polar5 + E5 split + 3D MoE + CWD + Sinkhorn D1/E4 + 8-group AdamW + commit_usage).
pub fn run_optim_parity(ref_path: &Path, optim_ref_path: &Path) {
    println!("=== Kora v3.0 Burn vs PyTorch 2-Step Optim510M Parity (Device::flex, 0% GPU) ===");
    let arch = KbinArchive::load(ref_path).expect("failed loading base ref .kbin");
    let opt_ref = KbinArchive::load(optim_ref_path).expect("failed loading optim2 ref .kbin");

    let step1_path = optim_ref_path.with_file_name("mini_510m_step1_debug.kbin");
    let step1_ref =
        KbinArchive::load(&step1_path).expect("failed loading step-1 gradients and weights");
    let dev = Device::flex().autodiff();
    let mut cfg = KoraConfig::mini(ArchMode::Full);
    cfg.dropout = 0.0;
    cfg.pointer_dropout = 0.0;
    cfg.enable_e2_sigreg = false;
    let mut model = KoraModel::new(&cfg, &dev);
    let mut loads = KoraLoadStates::new(&cfg, &dev);
    load_pytorch_weights(&arch, &mut model, &mut loads, &dev);

    let x_ref = arch.get("input:x");
    let y_ref = arch.get("input:y");
    let b = x_ref.shape[0];
    let t = x_ref.shape[1];
    let x_i32 = x_ref.as_i32().to_vec();
    let y_i32 = y_ref.as_i32().to_vec();
    let x_u32: Vec<u32> = x_i32.iter().map(|&v| v as u32).collect();
    let y_u32: Vec<u32> = y_i32.iter().map(|&v| v as u32).collect();

    let rope = RopeTable::new(&cfg);
    let layout = DocumentLayout::build(
        &x_u32,
        &y_u32,
        b,
        t,
        cfg.bos_id,
        cfg.vocab as u32,
        &rope,
        &dev,
    );
    let x_t = Tensor::<2, Int>::from_data(TensorData::new(x_i32, [b, t]), &dev);
    let y_t = Tensor::<2, Int>::from_data(TensorData::new(y_i32, [b, t]), &dev);

    let sched = KoraSchedule::new(20, 64, true);
    let mut optim = Optim510M::new(&model, &cfg, sched, &dev);

    for step in 1..=2usize {
        let rates = optim.prepare(step);
        rates.apply_regularizers(&mut model, &cfg);
        let (loss_t, info) = model.forward_loss(
            x_t.clone(),
            y_t.clone(),
            &y_u32,
            &layout,
            &loads,
            None,
            0.0,
            17,
            true,
            false,
        );
        let loss_v: f32 = loss_t.clone().into_scalar();
        let mix_v: f32 = info.mix_nll.into_scalar();
        check_losses(&opt_ref, &format!("step{step}"), loss_v, mix_v);
        let grads = GradientsParams::from_grads(loss_t.backward(), &model);
        if step == 1 {
            check_snapshot(
                &step1_ref,
                "grad1:",
                snapshot_pytorch_grads(&model, &grads),
                148,
            );
        }
        let squared = check_finite_and_collect_norms(&model, &grads, &loss_t, &dev)
            .expect("non-finite loss or gradients in optimizer parity");
        let (next_m, norms) = optim.step_with_norms(
            rates,
            model,
            grads,
            &mut loads,
            &info.moe_counts,
            &info.sem_counts,
            &info.sem_gate_valid_sums,
            layout.valid_f.clone().sum(),
            Some(&squared),
            &dev,
        );
        model = next_m;
        if step == 1 {
            let nvals: Vec<f32> = norms.iter().map(|n| n.clone().into_scalar()).collect();
            println!(
                "  Step-1 ZClip4 pre-clip norms: vocab={:.6} trunk_adam={:.6} ptr_vec={:.6} hc_route={:.6}",
                nvals[0], nvals[1], nvals[2], nvals[3]
            );
            check_snapshot(
                &step1_ref,
                "after1:",
                snapshot_pytorch_weights(&model, &loads),
                166,
            );
        }
    }

    let (after_loss_t, after_info) = model.forward_loss(
        x_t, y_t, &y_u32, &layout, &loads, None, 0.0, 17, false, false,
    );
    let after_loss: f32 = after_loss_t.into_scalar();
    let after_mix: f32 = after_info.mix_nll.into_scalar();
    check_losses(&opt_ref, "after2", after_loss, after_mix);
    check_snapshot(
        &opt_ref,
        "after2:",
        snapshot_pytorch_weights(&model, &loads),
        166,
    );
    println!("Optim510M parity passed (all tensor RMSE < {PARITY_TOL:.0e}).");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_corrupt_kbin_records() {
        let read = |mut bytes: &[u8]| {
            let len = bytes.len() as u64;
            KbinArchive::read_from(&mut bytes, len)
        };
        let mut valid = MAGIC.to_vec();
        valid.extend(1u32.to_le_bytes());
        valid.extend(1u32.to_le_bytes());
        valid.push(b'x');
        for word in [0u32, 1, 1, 0] {
            valid.extend(word.to_le_bytes());
        }
        assert_eq!(read(&valid).unwrap().get("x").as_f32(), &[0.0]);
        for len in 0..valid.len() {
            assert!(read(&valid[..len]).is_err());
        }
        for (offset, value) in [
            (8, u32::MAX),
            (12, u32::MAX),
            (17, 2),
            (21, u32::MAX),
            (25, u32::MAX),
        ] {
            let mut bad = valid.clone();
            bad[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            assert!(read(&bad).is_err());
        }
        let mut duplicate = valid.clone();
        duplicate[8..12].copy_from_slice(&2u32.to_le_bytes());
        duplicate.extend_from_slice(&valid[12..]);
        assert!(read(&duplicate).is_err());
        valid.push(0);
        assert!(read(&valid).is_err());
        assert!(payload_bytes(&[1 << 20, 1 << 20, 1 << 24]).is_err());
    }

    #[test]
    fn streaming_kbin_roundtrip_and_failed_overwrite() {
        let path = std::env::temp_dir().join(format!("kora_stream_{}.kbin", std::process::id()));
        let data = (0..CHUNK_BYTES / 4 + 7)
            .map(|i| -(i as i32))
            .collect::<Vec<_>>();
        let scalar = ("scalar".to_string(), vec![], KbinPayload::F32(vec![-0.0]));
        KbinArchive::save(
            &path,
            &[
                scalar.clone(),
                (
                    "cursor".into(),
                    vec![data.len()],
                    KbinPayload::I32(data.clone()),
                ),
                ("empty".into(), vec![0], KbinPayload::F32(Vec::new())),
            ],
        )
        .unwrap();
        assert!(KbinArchive::save(&path, &[scalar.clone(), scalar]).is_err());
        assert!(
            KbinArchive::save(&path, &[("bad".into(), vec![2], KbinPayload::I32(vec![1]))])
                .is_err()
        );
        let archive = KbinArchive::load(&path).unwrap();
        fs::remove_file(path).unwrap();
        assert_eq!(
            archive.get("scalar").as_f32()[0].to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(archive.get("cursor").as_i32(), data);
        assert!(archive.get("empty").as_f32().is_empty());
    }

    #[test]
    fn vstack_requires_every_extension_before_loading_weights() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        let mut model = KoraModel::new(&cfg, &dev);
        let mut loads = KoraLoadStates::new(&cfg, &dev);
        let mut archive = snapshot_pytorch_weights(&model, &loads);
        let before = model.emb.val().into_data();
        let id = model.emb.id;
        let KbinPayload::F32(data) = &mut archive
            .tensors
            .get_mut("weight:emb.weight")
            .unwrap()
            .payload
        else {
            unreachable!()
        };
        data[0] = 123.0;
        for key in [
            "weight:semantic.1.v2.read_w",
            "weight:memory.v3.gate_m",
            "weight:depth.2.value_anchor_logits",
            "weight:pointer.v5.w_ver",
            "weight:pointer.v5.v_agr_gate",
            "weight:layers.4.experts.ema",
        ] {
            let tensor = archive.tensors.remove(key).unwrap();
            let err =
                load_pytorch_weights_strict(&archive, &mut model, &mut loads, &dev).unwrap_err();
            assert!(err.contains(key), "{err}");
            archive.tensors.insert(key.into(), tensor);
        }
        let key = "weight:pointer.v5.v_agr_gate";
        archive.tensors.get_mut(key).unwrap().shape.clear();
        assert!(load_pytorch_weights_strict(&archive, &mut model, &mut loads, &dev).is_err());
        assert_eq!(model.emb.val().into_data(), before);
        archive.tensors.get_mut(key).unwrap().shape = vec![1];
        load_pytorch_weights_strict(&archive, &mut model, &mut loads, &dev).unwrap();
        assert_eq!(model.emb.id, id);
        assert_eq!(
            model.emb.val().into_data().as_slice::<f32>().unwrap()[0],
            123.0
        );
    }

    #[test]
    #[should_panic(expected = "after2:bad")]
    fn after2_rejects_high_rmse_below_largest_absolute_error() {
        let tensor = |data: Vec<f32>| KbinTensor {
            shape: vec![data.len()],
            payload: KbinPayload::F32(data),
        };
        let reference = KbinArchive {
            tensors: HashMap::from([
                ("after2:outlier".into(), tensor(vec![0.0; 100])),
                ("after2:bad".into(), tensor(vec![0.0])),
            ]),
        };
        let mut outlier = vec![0.0; 100];
        outlier[0] = 1e-5;
        let actual = KbinArchive {
            tensors: HashMap::from([
                ("weight:outlier".into(), tensor(outlier)),
                ("weight:bad".into(), tensor(vec![3e-6])),
            ]),
        };
        check_snapshot(&reference, "after2:", actual, 2);
    }

    #[test]
    fn v5_adaptive_marker_is_strict_before_loading_weights() {
        let dev = Device::flex();
        let base = KoraConfig::mini(ArchMode::Full).with_loop_passes(2);
        let adaptive = base.clone().with_adaptive_loop(true);
        let mut fixed = KoraModel::new(&base, &dev);
        let mut model = KoraModel::new(&adaptive, &dev);
        let mut loads = KoraLoadStates::new(&base, &dev);
        let plain = snapshot_pytorch_weights(&fixed, &loads);
        assert!(!plain.tensors.contains_key("meta:adaptive_loop"));
        let mut arch = snapshot_pytorch_weights(&model, &loads);
        assert!(
            load_pytorch_weights_strict(&plain, &mut model, &mut loads, &dev)
                .unwrap_err()
                .contains("adaptive_loop")
        );
        assert!(
            load_pytorch_weights_strict(&arch, &mut fixed, &mut loads, &dev)
                .unwrap_err()
                .contains("adaptive_loop")
        );
        arch.tensors.get_mut("meta:adaptive_loop").unwrap().payload = KbinPayload::F32(vec![0.0]);
        assert!(load_pytorch_weights_strict(&arch, &mut model, &mut loads, &dev).is_err());
        arch.tensors.remove("meta:adaptive_loop");
        assert!(load_pytorch_weights_strict(&arch, &mut fixed, &mut loads, &dev).is_err());
        assert!(load_pytorch_weights_strict(&arch, &mut model, &mut loads, &dev).is_err());
    }

    #[test]
    fn v45_kbin_strict_guards_zero_centered_and_shared_kv_and_kda() {
        let dev = Device::flex();
        let cfg_v45 = KoraConfig::mini(ArchMode::Full)
            .with_vstack(true)
            .with_deltanet_kda(true)
            .with_shared_global_kv(true)
            .with_zero_centered_rms(true)
            .with_loop_passes(2);
        let cfg_plain = KoraConfig::mini(ArchMode::Full)
            .with_vstack(true)
            .with_deltanet_kda(true)
            .with_loop_passes(2);
        let cfg_zc_only = cfg_plain.clone().with_zero_centered_rms(true);
        let cfg_skv_only = cfg_plain.clone().with_shared_global_kv(true);
        let cfg_scalar_delta = KoraConfig::mini(ArchMode::Full)
            .with_vstack(true)
            .with_hybrid_deltanet(true)
            .with_loop_passes(2);

        let m_v45 = KoraModel::new(&cfg_v45, &dev);
        let l_v45 = KoraLoadStates::new(&cfg_v45, &dev);
        let arch_v45 = snapshot_pytorch_weights(&m_v45, &l_v45);
        assert!(arch_v45.tensors.contains_key("meta:zero_centered_rms"));
        assert!(arch_v45.tensors.contains_key("meta:shared_global_kv"));

        let m_plain = KoraModel::new(&cfg_plain, &dev);
        let l_plain = KoraLoadStates::new(&cfg_plain, &dev);
        let arch_plain = snapshot_pytorch_weights(&m_plain, &l_plain);
        assert!(!arch_plain.tensors.contains_key("meta:zero_centered_rms"));
        assert!(!arch_plain.tensors.contains_key("meta:shared_global_kv"));

        // Matching round-trip succeeds.
        let mut m_ok = KoraModel::new(&cfg_v45, &dev);
        let mut l_ok = KoraLoadStates::new(&cfg_v45, &dev);
        load_pytorch_weights_strict(&arch_v45, &mut m_ok, &mut l_ok, &dev).unwrap();

        // Cross-loading zero_centered or shared_global_kv fails in BOTH directions.
        let mut m_zc = KoraModel::new(&cfg_zc_only, &dev);
        let mut l_zc = KoraLoadStates::new(&cfg_zc_only, &dev);
        let err_missing_zc =
            load_pytorch_weights_strict(&arch_plain, &mut m_zc, &mut l_zc, &dev).unwrap_err();
        assert!(
            err_missing_zc.contains("zero_centered_rms"),
            "{err_missing_zc}"
        );
        let err_extra_skv =
            load_pytorch_weights_strict(&arch_v45, &mut m_zc, &mut l_zc, &dev).unwrap_err();
        assert!(
            err_extra_skv.contains("shared_global_kv"),
            "{err_extra_skv}"
        );

        let mut m_skv = KoraModel::new(&cfg_skv_only, &dev);
        let mut l_skv = KoraLoadStates::new(&cfg_skv_only, &dev);
        let err_missing_skv =
            load_pytorch_weights_strict(&arch_plain, &mut m_skv, &mut l_skv, &dev).unwrap_err();
        assert!(
            err_missing_skv.contains("shared_global_kv"),
            "{err_missing_skv}"
        );
        let err_extra_zc =
            load_pytorch_weights_strict(&arch_v45, &mut m_skv, &mut l_skv, &dev).unwrap_err();
        assert!(err_extra_zc.contains("zero_centered_rms"), "{err_extra_zc}");

        // Loading KDA weights into scalar DeltaNet fails explicitly.
        let mut m_scalar = KoraModel::new(&cfg_scalar_delta, &dev);
        let mut l_scalar = KoraLoadStates::new(&cfg_scalar_delta, &dev);
        let err_kda = load_pytorch_weights_strict(&arch_plain, &mut m_scalar, &mut l_scalar, &dev)
            .unwrap_err();
        assert!(err_kda.contains("deltanet_kda"), "{err_kda}");
    }
}

#[cfg(test)]
#[test]
fn vstack_fixture_parity() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/mini_vstack_ref.kbin");
    if !path.is_file() {
        eprintln!(
            "skipping vstack_fixture_parity: missing optional fixture {}",
            path.display()
        );
        return;
    }
    run_vstack_parity(&path);
}
