//! Stage 2 adapter checkpoints and KORA2 v2 images for the v27 CPU reader.
//!
//! The training checkpoint stores FP32 tensors as `weight:<qualified name>`.
//! Image offsets are payload-relative. The two optional adapters share the
//! target embedding and never own a second output matrix.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use burn::module::Param;
use burn::tensor::{Device, Tensor, TensorData};

use crate::config::{ArchMode, KoraConfig};
use crate::dynamics::KoraLoadStates;
use crate::kbin::{KbinArchive, KbinPayload};
use crate::kora2_export::{Kora2Mode, export_kora2, f32_to_bf16_bits, f32_to_f16_bits};
use crate::layers::AmpLinear;
use crate::model::KoraModel;
use crate::posttrain::{
    FlashTransformerBlock, KORAFLASH_FAMILY, KORAFLASH_HISTORY, KoraFlash, MtpHead,
};

/// The only masked-block contract supported by v27. Width is the number of
/// proposals per step. The feed-forward projection separately has width 2*d.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kora2PosttrainMeta {
    pub spec_family: String,
    pub spec_width: usize,
    pub spec_history: usize,
    pub spec_taps: usize,
}

impl Default for Kora2PosttrainMeta {
    fn default() -> Self {
        Self::for_config(&KoraConfig::mini(ArchMode::Full))
    }
}

impl Kora2PosttrainMeta {
    pub fn for_config(cfg: &KoraConfig) -> Self {
        Self {
            spec_family: KORAFLASH_FAMILY.into(),
            spec_width: 1,
            spec_history: KORAFLASH_HISTORY,
            spec_taps: cfg.anchors().len(),
        }
    }
}

// Delay host extraction until the tensor is written. A 510M model should not
// need a second complete FP32 model on the host just to export a Q4 image.
struct Pending {
    shape: Vec<usize>,
    read: Box<dyn FnOnce() -> Result<Vec<f32>, String>>,
}

#[derive(Default)]
struct Plan(BTreeMap<String, Pending>);

// Return the source matrix dimensions, reversing just the final two axes in
// the destination shape (expert banks also have a leading expert dimension).
fn transpose_axes(name: &str, dims: &mut [usize]) -> Result<[usize; 2], String> {
    let pair = dims
        .last_chunk_mut::<2>()
        .ok_or_else(|| format!("{name}: expected matrix"))?;
    let axes = *pair;
    pair.reverse();
    Ok(axes)
}

fn transpose(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; values.len()];
    let plane = rows * cols;
    for (src, dst) in values.chunks_exact(plane).zip(out.chunks_exact_mut(plane)) {
        for (i, row) in src.chunks_exact(cols).enumerate() {
            for (j, x) in row.iter().enumerate() {
                dst[j * rows + i] = *x;
            }
        }
    }
    out
}

impl Plan {
    fn add<const D: usize>(
        &mut self,
        name: &str,
        tensor: Tensor<D>,
        shape: &[usize],
        swap: bool,
    ) -> Result<(), String> {
        let mut expected = tensor.dims().to_vec();
        let mut axes = None;
        if swap {
            axes = Some(transpose_axes(name, &mut expected)?);
        } else if shape.is_empty() && expected == [1] {
            expected.clear(); // Scalar parameters in Burn have a singleton axis.
        }
        if expected != shape || shape.contains(&0) {
            return Err(format!("{name}: expected {shape:?}, got {expected:?}"));
        }
        let label = name.to_owned();
        let read = Box::new(move || {
            let values = tensor
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| format!("reading {label} as FP32: {e:?}"))?;
            Ok(if let Some([rows, cols]) = axes {
                transpose(&values, rows, cols)
            } else {
                values
            })
        });
        let entry = Pending {
            shape: shape.to_vec(),
            read,
        };
        if self.0.insert(name.into(), entry).is_some() {
            return Err(format!("duplicate tensor {name}"));
        }
        Ok(())
    }

    fn vector(&mut self, name: &str, p: &Param<Tensor<1>>, len: usize) -> Result<(), String> {
        self.add(name, p.val(), &[len], false)
    }

    fn linear(
        &mut self,
        name: &str,
        layer: &AmpLinear,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<(), String> {
        self.add(
            &format!("{name}.weight"),
            layer.weight.val(),
            &[output, input],
            true,
        )?;
        match (&layer.bias, bias) {
            (Some(b), true) => self.vector(&format!("{name}.bias"), b, output),
            (None, false) => Ok(()),
            _ => Err(format!("{name}: unexpected bias configuration")),
        }
    }
}

// A single field walk defines the two archive directions and image export.
// Loading into a cloned module keeps the original intact on a late error.
enum AdapterIo<'a> {
    Collect(&'a mut Plan),
    Restore(&'a KbinArchive, &'a Device),
}

impl AdapterIo<'_> {
    fn param<const D: usize>(
        &mut self,
        name: &str,
        dst: &mut Param<Tensor<D>>,
        shape: [usize; D],
        swap: bool,
    ) -> Result<(), String> {
        let (arch, dev) = match self {
            Self::Collect(plan) => return plan.add(name, dst.val(), &shape, swap),
            Self::Restore(arch, dev) => (*arch, *dev),
        };
        let key = format!("weight:{name}");
        let entry = arch
            .tensors
            .get(&key)
            .ok_or_else(|| format!("missing {key}"))?;
        let KbinPayload::F32(data) = &entry.payload else {
            return Err(format!("{key}: expected FP32"));
        };
        let mut dims = shape;
        let axes = if swap {
            Some(transpose_axes(&key, &mut dims)?)
        } else {
            None
        };
        if entry.shape != shape
            || dst.dims() != dims
            || data.len() != shape.iter().product::<usize>()
        {
            return Err(format!(
                "{key}: expected {shape:?}, got {:?} ({} elements)",
                entry.shape,
                data.len()
            ));
        }
        let values = if let Some([rows, cols]) = axes {
            transpose(data, rows, cols)
        } else {
            data.clone()
        };
        let tensor = Tensor::<D>::from_data(TensorData::new(values, dims), dev);
        let tensor = if dev.is_autodiff() {
            tensor.require_grad()
        } else {
            tensor
        };
        *dst = Param::initialized(dst.id, tensor);
        Ok(())
    }

    fn linear(
        &mut self,
        name: &str,
        layer: &mut AmpLinear,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<(), String> {
        self.param(
            &format!("{name}.weight"),
            &mut layer.weight,
            [output, input],
            true,
        )?;
        match (&mut layer.bias, bias) {
            (Some(b), true) => self.param(&format!("{name}.bias"), b, [output], false),
            (None, false) => Ok(()),
            _ => Err(format!("{name}: unexpected bias configuration")),
        }
    }

    fn block(
        &mut self,
        prefix: &str,
        b: &mut FlashTransformerBlock,
        d: usize,
        ff: usize,
    ) -> Result<(), String> {
        let h = b.head_dim;
        if h == 0 || b.n_heads * h != d || b.n_kv == 0 || !b.n_heads.is_multiple_of(b.n_kv) {
            return Err(format!("{prefix}: invalid attention geometry"));
        }
        for (name, norm, len) in [
            ("pre", &mut b.pre, d),
            ("post", &mut b.post, d),
            ("qn", &mut b.qn, h),
            ("kn", &mut b.kn, h),
        ] {
            self.param(
                &format!("{prefix}.block.{name}.weight"),
                &mut norm.gamma,
                [len],
                false,
            )?;
        }
        for (name, layer, input, output) in [
            ("q", &mut b.q, d, d),
            ("kv", &mut b.kv, d, 2 * b.n_kv * h),
            ("out", &mut b.out, d, d),
            ("up", &mut b.up, d, ff),
            ("down", &mut b.down, ff, d),
        ] {
            self.linear(
                &format!("{prefix}.block.{name}"),
                layer,
                input,
                output,
                false,
            )?;
        }
        Ok(())
    }
}

trait Adapter: Clone {
    fn visit_weights(&mut self, io: &mut AdapterIo<'_>) -> Result<(), String>;

    fn collect(&self, plan: &mut Plan) -> Result<(), String> {
        self.clone().visit_weights(&mut AdapterIo::Collect(plan))
    }

    fn save(&self, path: &Path, n_taps: Option<usize>) -> Result<usize, String> {
        let mut plan = Plan::default();
        self.collect(&mut plan)?;
        let mut items = Vec::with_capacity(plan.0.len());
        for (name, pending) in plan.0 {
            items.push((
                format!("weight:{name}"),
                pending.shape,
                KbinPayload::F32((pending.read)()?),
            ));
        }
        let weights = items.len();
        if let Some(n) = n_taps {
            items.push((
                "meta:n_taps".into(),
                vec![1],
                KbinPayload::I32(vec![n as i32]),
            ));
        }
        KbinArchive::save(path, &items)?;
        Ok(weights)
    }

    fn load(&mut self, arch: &KbinArchive, dev: &Device) -> Result<(), String> {
        let mut next = self.clone();
        next.visit_weights(&mut AdapterIo::Restore(arch, dev))?;
        *self = next;
        Ok(())
    }
}

impl Adapter for MtpHead {
    fn visit_weights(&mut self, io: &mut AdapterIo<'_>) -> Result<(), String> {
        let d = self.hn.gamma.dims()[0];
        let ff = self.block.up.weight.dims()[1];
        io.param("mtp.hn.weight", &mut self.hn.gamma, [d], false)?;
        io.param("mtp.en.weight", &mut self.en.gamma, [d], false)?;
        io.linear("mtp.fuse", &mut self.fuse, 2 * d, d, false)?;
        io.block("mtp", &mut self.block, d, ff)?;
        io.param("mtp.final.weight", &mut self.final_norm.gamma, [d], false)
    }
}

impl Adapter for KoraFlash {
    fn visit_weights(&mut self, io: &mut AdapterIo<'_>) -> Result<(), String> {
        let d = self.d_model;
        io.linear("flash.fuse", &mut self.fuse, self.n_taps * d, d, false)?;
        io.param("flash.slot", &mut self.slot, [9, d], false)?;
        io.param("flash.mask", &mut self.mask, [d], false)?;
        io.block("flash", &mut self.block, d, 2 * d)?;
        io.param("flash.final.weight", &mut self.final_norm.gamma, [d], false)?;
        io.linear("flash.hint_gate", &mut self.hint_gate, 10, 1, true)?;
        io.linear("flash.survival", &mut self.survival, d + 16, 1, true)
    }
}

/// Save the 17 KoraFlash tensors and return their count.
pub fn save_koraflash_kbin(flash: &KoraFlash, path: &Path) -> Result<usize, String> {
    flash.save(path, Some(flash.n_taps))
}

/// Restore KoraFlash by name, retaining the optimizer's parameter IDs.
pub fn load_koraflash_kbin(
    arch: &KbinArchive,
    flash: &mut KoraFlash,
    dev: &Device,
) -> Result<(), String> {
    // Older draft archives carry the tap count only in the fuse matrix shape.
    if let Some(meta) = arch.tensors.get("meta:n_taps")
        && (meta.shape != [1]
            || !matches!(&meta.payload, KbinPayload::I32(v) if v.as_slice() == [flash.n_taps as i32]))
    {
        return Err(format!(
            "invalid KoraFlash meta:n_taps (expected {})",
            flash.n_taps
        ));
    }
    flash.load(arch, dev)
}

/// Save the 13 causal joint MTP tensors and return their count.
pub fn save_mtp_kbin(mtp: &MtpHead, path: &Path) -> Result<usize, String> {
    mtp.save(path, None)
}

/// Restore causal joint MTP by name, retaining the optimizer's parameter IDs.
pub fn load_mtp_kbin(arch: &KbinArchive, mtp: &mut MtpHead, dev: &Device) -> Result<(), String> {
    mtp.load(arch, dev)
}

// Resolve only the tensors consumed by weights.rs. In particular load balancing
// biases are inference weights, while training EMAs have no v27 representation.
fn target_plan(model: &KoraModel, loads: &KoraLoadStates, c: &KoraConfig) -> Result<Plan, String> {
    let (d, h, g) = (c.d, c.head(), c.kv * c.head());
    let (a, n, k, v) = (c.sem_heads, c.sem_side, c.sem_key, c.sem_value);
    let (e, w) = (c.experts, c.expert_width);
    if model.arch_mode() != ArchMode::Full
        || model.vstack
        || model.d_model != d
        || model.layers.len() != c.layers
        || model.depth.len() != c.layers - 1
        || model.depth_stride != c.depth_stride
        || model.static_layers != c.static_layers
        || model.readers != c.readers
        || model.semantic.len() != c.readers.len()
        || loads.moe.len() != c.routed_sites().len()
        || loads.sem.len() != c.readers.len()
    {
        return Err("target model or load states do not match the v27 topology".into());
    }
    let mut p = Plan::default();
    p.add("emb.weight", model.emb.val(), &[c.vocab, d], false)?;
    p.vector("final.weight", &model.final_norm.gamma, d)?;
    p.vector(
        "backout_lam",
        model.backout_lam.as_ref().ok_or("missing backout_lam")?,
        3,
    )?;
    p.add(
        "backout_beta",
        model
            .backout_beta
            .as_ref()
            .ok_or("missing backout_beta")?
            .val(),
        &[],
        false,
    )?;
    let bank = model.bank.as_ref().ok_or("missing semantic bank")?;
    p.add("bank.k1", bank.k1.val(), &[a, n, k], false)?;
    p.add("bank.k2", bank.k2.val(), &[a, n, k], false)?;
    p.add("bank.u", bank.u.val(), &[a, n, 16], false)?;
    p.add(
        "bank.values.weight",
        bank.values.val(),
        &[a * n * n, v],
        false,
    )?;

    let mut moe_idx = 0;
    for (i, b) in model.layers.iter().enumerate() {
        let prefix = format!("layers.{i}");
        let att = &b.attn;
        if (att.n_heads, att.n_kv, att.head_dim) != (c.heads, c.kv, h) {
            return Err(format!("{prefix}: attention geometry mismatch"));
        }
        let ff = c.block_ff_width(i);
        for (name, norm, len) in [
            ("pre", &b.pre, d),
            ("post", &b.post, d),
            ("qn", &att.qn, h),
            ("kn", &att.kn, h),
        ] {
            p.vector(&format!("{prefix}.{name}.weight"), &norm.gamma, len)?;
        }
        for (name, lin, input, output) in [
            ("q", &att.q, d, d),
            ("kv", &att.kv, d, 2 * g),
            ("out", &att.out, d, d),
            (
                "output_gate",
                att.output_gate.as_ref().ok_or("missing output gate")?,
                d,
                c.heads,
            ),
            ("up", &b.ffn.up, d, ff),
            ("down", &b.ffn.down, ff, d),
        ] {
            p.linear(&format!("{prefix}.{name}"), lin, input, output, false)?;
        }
        for (j, (canon, hc)) in [(&b.canon0, &b.hc0), (&b.canon1, &b.hc1)]
            .into_iter()
            .enumerate()
        {
            let canon = canon.as_ref().ok_or("missing Canon")?;
            let hc = hc.as_ref().ok_or("missing mHC")?;
            p.add(
                &format!("{prefix}.canon.{j}.weight"),
                canon.weight.val(),
                &[4, d],
                false,
            )?;
            p.linear(&format!("{prefix}.hc.{j}.proj"), &hc.proj, 2 * d, 4, false)?;
        }
        if i > 0 {
            let depth = &model.depth[i - 1];
            p.vector(&format!("depth.{i}.query"), &depth.query, d)?;
            p.vector(
                &format!("depth.{i}.value_logits"),
                &depth.value_logits,
                c.kv,
            )?;
            p.add(
                &format!("depth.{i}.identity_logit"),
                depth.identity_logit.val(),
                &[],
                false,
            )?;
        }
        if b.experts.is_some() != c.is_routed(i) {
            return Err(format!("{prefix}: routed layer mismatch"));
        }
        if let Some(exp) = &b.experts {
            let x = format!("{prefix}.experts");
            p.add(&format!("{x}.up"), exp.up.val(), &[e, w, d], true)?;
            p.add(&format!("{x}.down"), exp.down.val(), &[e, d, w], true)?;
            p.linear(&format!("{x}.router"), &exp.router, d, e, false)?;
            p.add(
                &format!("{x}.bias"),
                loads.moe[moe_idx].bias.clone(),
                &[e],
                false,
            )?;
            moe_idx += 1;
        }
    }

    let mem = model.memory.as_ref().ok_or("missing Engram")?;
    if mem.gates.len() != c.static_layers.len() || mem.outs.len() != c.static_layers.len() {
        return Err("Engram site count mismatch".into());
    }
    p.add(
        "memory.tables.0.weight",
        mem.table0.val(),
        &[4 * c.bi, c.mem / 4],
        false,
    )?;
    p.add(
        "memory.tables.1.weight",
        mem.table1.val(),
        &[4 * c.tri, c.mem / 4],
        false,
    )?;
    for (j, (gate, out)) in mem.gates.iter().zip(&mem.outs).enumerate() {
        p.linear(&format!("memory.gates.{j}"), gate, d + 2 * c.mem, 1, true)?;
        p.linear(&format!("memory.out.{j}"), out, 2 * c.mem, d, false)?;
    }
    for (j, &site) in c.readers.iter().enumerate() {
        let r = &model.semantic[j];
        let s = &loads.sem[j];
        let x = format!("semantic.{site}");
        p.vector(&format!("{x}.pre.weight"), &r.pre.gamma, d)?;
        p.linear(&format!("{x}.query"), &r.query, d, 2 * a * k, false)?;
        p.vector(&format!("{x}.log_tau"), &r.log_tau, a)?;
        p.add(&format!("{x}.b1"), s.b1.clone(), &[a, n], false)?;
        p.add(&format!("{x}.b2"), s.b2.clone(), &[a, n], false)?;
        p.vector(&format!("{x}.read.weight"), &r.read.gamma, a * v)?;
        p.linear(&format!("{x}.out"), &r.out, a * v, d, false)?;
        p.linear(&format!("{x}.gate"), &r.gate, d + a * v, 1, true)?;
    }

    let ptr = model.pointer.as_ref().ok_or("missing DualCopyDoc")?;
    for (name, lin) in [("q", &ptr.q), ("k", &ptr.k), ("v", &ptr.v)] {
        p.linear(&format!("pointer.{name}"), lin, d, 64, false)?;
    }
    p.add("pointer.qn_w", ptr.qn_w.val(), &[2, 32], false)?;
    p.add("pointer.kn_w", ptr.kn_w.val(), &[2, 32], false)?;
    for (name, param) in [
        ("log_scale", &ptr.log_scale),
        ("beta1", &ptr.beta1),
        ("beta2", &ptr.beta2),
        ("w_sharp", &ptr.w_sharp),
    ] {
        p.vector(&format!("pointer.{name}"), param, 2)?;
    }
    p.vector("pointer.u_cmp", &ptr.u_cmp, 3)?;
    p.linear("pointer.head_ctrl", &ptr.head_ctrl, d, 4, true)?;
    p.linear("pointer.gate", &ptr.gate, d + 65, 1, true)?;
    for (name, param) in [
        ("self_bias_1", &ptr.self_bias_1),
        ("confidence", &ptr.confidence),
        ("witness.0.credit", &ptr.witness0.credit),
        ("witness.0.trust", &ptr.witness0.trust),
        ("witness.1.credit", &ptr.witness1.credit),
        ("witness.1.trust", &ptr.witness1.trust),
    ] {
        p.add(&format!("pointer.{name}"), param.val(), &[], false)?;
    }
    Ok(p)
}

/// KORA2 v2 describes global attention, single-pass blocks and conventional
/// RMS weights. Reject unrepresentable flags before loading or writing tensors.
pub fn validate_kora2_architecture(c: &KoraConfig) -> Result<(), String> {
    if c.arch != ArchMode::Full
        || c.vstack
        || c.hybrid_deltanet
        || c.loop_core
        || c.zero_centered_rms
        || c.no_sembank
        || c.mhc_ortho
        || c.bounded_relu2
        || c.top_k != 2
    {
        return Err("KORA2 v2 requires standard Full Top-2 blocks without V_Stack, Hybrid, Loop, Lean, zero-centered RMS, orthogonal mHC or bounded ReLU2. Keep the .kbin checkpoint for these architectures.".into());
    }
    Ok(())
}

fn validate(
    c: &KoraConfig,
    mtp: Option<&MtpHead>,
    flash: Option<&KoraFlash>,
) -> Result<(), String> {
    let sites_ok = |sites: &[usize]| {
        !sites.is_empty()
            && sites.windows(2).all(|s| s[0] < s[1])
            && sites[sites.len() - 1] < c.layers
    };
    let bos = c.bos_id as usize;
    if !(4..=64).contains(&c.layers)
        || !(4..=4096).contains(&c.d)
        || !(1..=128).contains(&c.heads)
        || c.kv == 0
        || !c.heads.is_multiple_of(c.kv)
        || !c.d.is_multiple_of(4 * c.heads)
        || !c.theta.is_finite()
        || c.theta < 1.0
        || (bos != 0 && bos.checked_add(1) != Some(c.vocab))
        || !(9..=65536).contains(&c.vocab.saturating_sub(usize::from(bos != 0)))
        || !(1..=16384).contains(&c.context)
        || c.context * (c.layers + 1) * c.kv * c.head() > 1 << 27
        || c.depth_stride == 0
        || c.anchors().len() < 4
        || !(1..c.layers).contains(&c.dense_layers)
        || !(2..=256).contains(&c.experts)
        || !(1..=8192).contains(&c.expert_width)
        || c.layer_ff_widths
            .as_ref()
            .is_some_and(|widths| widths.len() != c.layers)
        || !(0..c.layers).all(|i| (1..=32768).contains(&c.block_ff_width(i)))
        || !sites_ok(&c.routed_sites_list)
        || c.routed_sites_list[0] < c.dense_layers
        || !sites_ok(&c.static_layers)
        || !sites_ok(&c.readers)
        || ![c.bi, c.tri].iter().all(|n| (1..=1 << 24).contains(n))
        || !c.mem.is_multiple_of(4)
        || !(1..=512).contains(&(c.mem / 4))
        || !(1..=32).contains(&c.sem_heads)
        || !(4..=1024).contains(&c.sem_side)
        || !c.sem_side.is_power_of_two()
        || !(8..=256).contains(&c.sem_key)
        || !(1..=1024).contains(&c.sem_value)
        || !c.sem_lambda.is_finite()
    {
        return Err("unsupported v27 target topology for Stage 2".into());
    }
    let matches_target =
        |b: &FlashTransformerBlock| (b.n_heads, b.n_kv, b.head_dim) == (c.heads, c.kv, c.head());
    if let Some(m) = mtp
        && (!matches_target(&m.block)
            || !(1..=32768).contains(&c.ff)
            || m.block.up.weight.dims() != [c.d, c.ff])
    {
        return Err("MTP attention geometry or FFN width differs from target".into());
    }
    if let Some(f) = flash {
        let meta = Kora2PosttrainMeta::for_config(c);
        if bos != 0
            || f.n_taps != meta.spec_taps
            || !matches_target(&f.block)
            || f.d_model != c.d
            || f.theta != c.theta
            || f.history != meta.spec_history
        {
            return Err("KoraFlash requires BOS 0, matching depth taps, history 256 and matching target attention".into());
        }
    }
    Ok(())
}

// The base exporter exposes its conversion primitives, but its CRC/SHA
// accumulators are module-private. Keep the same streaming definitions here.
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

struct Crc32 {
    state: u32,
}

impl Crc32 {
    fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    fn update(&mut self, bytes: &[u8]) {
        let mut crc = self.state;
        for &b in bytes {
            let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
            crc = (crc >> 8) ^ CRC32_TABLE[idx];
        }
        self.state = crc;
    }

    fn finalize(self) -> u32 {
        !self.state
    }
}

// ---------------------------------------------------------------------------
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

pub(crate) struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    pub(crate) fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (word, &src) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(src);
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

    pub(crate) fn update(&mut self, mut data: &[u8]) {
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

    pub(crate) fn finalize(mut self) -> [u8; 32] {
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
        for (dst, &word) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state.iter()) {
            *dst = word.to_be_bytes();
        }
        out
    }
}

fn digest_hex(state: Sha256) -> String {
    let mut out = String::with_capacity(64);
    for b in state.finalize() {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

// Match Python weights_digest, including json.dumps' default spaces. The
// sidecar is hashed before adding "flash.", and the target includes joint MTP.
fn hash_weight(state: &mut Sha256, name: &str, shape: &[usize], data: &[f32]) {
    state.update(format!(r#"["{name}", {shape:?}, "torch.float32"]"#).as_bytes());
    let mut buf = [0u8; 16384];
    for values in data.chunks(buf.len() / 4) {
        for (dst, x) in buf.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            *dst = x.to_le_bytes();
        }
        state.update(&buf[..4 * values.len()]);
    }
}

fn storage(name: &str, mode: Kora2Mode) -> Kora2Mode {
    use Kora2Mode::*;
    if name.starts_with("memory.tables.") {
        return if mode == Q4_0 { Q8_0 } else { mode };
    }
    if matches!(
        name,
        "emb.weight" | "bank.values.weight" | "mtp.fuse.weight" | "flash.fuse.weight"
    ) || name.starts_with("memory.out.")
        || name.ends_with(".experts.up")
        || name.ends_with(".experts.down")
    {
        return mode;
    }
    if let Some((prefix, proj)) = name
        .strip_suffix(".weight")
        .and_then(|s| s.rsplit_once('.'))
    {
        let block = prefix.starts_with("layers.") || matches!(prefix, "mtp.block" | "flash.block");
        if (block && matches!(proj, "q" | "kv" | "out" | "up" | "down"))
            || (prefix.starts_with("semantic.") && matches!(proj, "query" | "out"))
        {
            return mode;
        }
    }
    Fp32
}

fn align(n: usize) -> usize {
    n.next_multiple_of(64)
}

// All axes have already passed the v27 topology limits.
fn byte_count(shape: &[usize], dtype: Kora2Mode) -> usize {
    let cols = shape.last().copied().unwrap_or(1);
    let len = shape.iter().product::<usize>();
    let rows = len / cols;
    match dtype {
        Kora2Mode::Fp32 => 4 * len,
        Kora2Mode::Bf16 => 2 * len,
        Kora2Mode::Q8_0 => align(len) + 4 * rows,
        Kora2Mode::Q4_0 => {
            let blocks = rows * cols.div_ceil(32);
            align(16 * blocks) + 2 * blocks
        }
    }
}

fn encode(name: &str, data: &[f32], shape: &[usize], dtype: Kora2Mode) -> Result<Vec<u8>, String> {
    if data.len() != shape.iter().product::<usize>() || !data.iter().all(|x| x.is_finite()) {
        return Err(format!("{name}: invalid FP32 payload"));
    }
    let cols = shape.last().copied().unwrap_or(1);
    let mut bytes = vec![0; byte_count(shape, dtype)];
    match dtype {
        Kora2Mode::Fp32 => {
            for (dst, x) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(data) {
                *dst = x.to_le_bytes();
            }
        }
        Kora2Mode::Bf16 => {
            for (dst, &x) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(data) {
                let bits = f32_to_bf16_bits(x);
                if bits & 0x7f80 == 0x7f80 {
                    return Err(format!("{name}: BF16 overflow"));
                }
                *dst = bits.to_le_bytes();
            }
        }
        Kora2Mode::Q8_0 => {
            let (packed, scales) = bytes.split_at_mut(align(data.len()));
            for ((row, dst), scale) in data
                .chunks_exact(cols)
                .zip(packed.chunks_exact_mut(cols))
                .zip(scales.as_chunks_mut::<4>().0)
            {
                let mut s = row.iter().fold(0.0f32, |max, x| max.max(x.abs())) / 127.0;
                if s == 0.0 {
                    s = 1.0;
                }
                scale.copy_from_slice(&s.to_le_bytes());
                for (q, x) in dst.iter_mut().zip(row) {
                    *q = (x / s).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        }
        Kora2Mode::Q4_0 => {
            let blocks = data.len() / cols * cols.div_ceil(32);
            let (packed, scales) = bytes.split_at_mut(align(16 * blocks));
            let chunks = data.chunks_exact(cols).flat_map(|row| row.chunks(32));
            for ((chunk, dst), scale) in chunks
                .zip(packed.as_chunks_mut::<16>().0)
                .zip(scales.as_chunks_mut::<2>().0)
            {
                let mut block = [0.0f32; 32];
                block[..chunk.len()].copy_from_slice(chunk);
                let (mut lo, mut hi) = (block[0], block[0]);
                for &x in &block[1..] {
                    if x < lo {
                        lo = x;
                    }
                    if x > hi {
                        hi = x;
                    }
                }
                let bits = f32_to_f16_bits(-0.125 * if -lo >= hi { lo } else { hi });
                if bits & 0x7c00 == 0x7c00 {
                    return Err(format!("{name}: Q4_0 scale overflow"));
                }
                scale.copy_from_slice(&bits.to_le_bytes());
                // Quantize with the rounded FP16 scale, including subnormals.
                let mag = u32::from(bits & 0x7fff);
                let abs = if mag < 1024 {
                    mag as f32 / 16_777_216.0
                } else {
                    f32::from_bits((mag + (112 << 10)) << 13)
                };
                let s = if mag == 0 {
                    1.0
                } else if bits & 0x8000 != 0 {
                    -abs
                } else {
                    abs
                };
                let q = |x: f32| ((x / s).round_ties_even().clamp(-8.0, 7.0) + 8.0) as u8;
                for (i, byte) in dst.iter_mut().enumerate() {
                    *byte = q(block[i]) | (q(block[i + 16]) << 4);
                }
            }
        }
    }
    Ok(bytes)
}

// Format only fixed protocol strings, validated numbers and internal weight
// names. No path, token text or other caller-provided string goes into JSON.
struct ImageHeader<'a> {
    cfg: &'a KoraConfig,
    mode: Kora2Mode,
    joint: bool,
    sidecar: usize,
    target_sha: String,
    flash_sha: String,
    tensors: BTreeMap<String, Descriptor>,
}

struct Descriptor {
    dtype: Kora2Mode,
    offset: usize,
    nbytes: usize,
    shape: Vec<usize>,
    crc: u32,
}

impl ImageHeader<'_> {
    fn json(&self) -> String {
        let c = self.cfg;
        let (d, head) = (c.d, c.head());
        let pilot = c.bos_id != 0;
        let architecture = if pilot {
            "kora-v2.7-relu2"
        } else {
            "kora-v2.7plus-relu2"
        };
        let vocab = c.vocab - usize::from(pilot);
        let special = if pilot {
            format!(r#"{{"<|bos|>":{vocab}}}"#)
        } else {
            r#"{"<think>":6,"</think>":7,"<|assistant|>":4,"<|bos|>":0,"<|end|>":5,"<|eos|>":1,"<|system|>":2,"<|user|>":3}"#.into()
        };
        let flash = self.sidecar != 0;
        let joint = self.joint;
        let mtp_width = if joint { c.ff } else { 0 };
        let has_mtp = joint || flash;
        let widths = (0..c.layers)
            .map(|i| c.block_ff_width(i))
            .collect::<Vec<_>>();
        let layers = widths
            .iter()
            .enumerate()
            .map(|(i, w)| {
                format!(
                    r#"{{"attention":"global","ffn":"relu2","index":{i},"routed":{},"width":{w}}}"#,
                    c.is_routed(i)
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let taps = c.anchors();
        let routed = c.routed_sites();
        let topology = format!(
            r#"{{
            "bos_id":{}, "context":{}, "d_model":{d}, "dense_widths":{widths:?},
            "depth_ckpts":{taps:?}, "dual_copy_heads":2, "embedding_rows":{},
            "engram_heads":8, "engram_moduli":[{},{}], "engram_sites":{:?}, "engram_slice":{},
            "expert_width":{}, "g3_backout":{:?}, "has_flash":{flash}, "has_mtp":{has_mtp},
            "missing_history":{}, "moe_layers":{:?}, "mtp_width":{mtp_width},
            "n_experts":{}, "n_heads":{}, "n_kv_heads":{}, "n_layers":{}, "post_dims":{:?},
            "rms_eps":1e-5, "sem_heads":{}, "sem_key":{}, "sem_lambda":{:?},
            "sem_side":{}, "sem_sites":{:?}, "sem_tie":0.0, "sem_value":{},
            "theta":{:?}, "top_k":2, "vocab_size":{vocab}
        }}"#,
            c.bos_id,
            c.context,
            c.vocab,
            c.bi,
            c.tri,
            c.static_layers,
            c.mem / 4,
            c.expert_width,
            &taps[1..4],
            c.vocab,
            routed,
            c.experts,
            c.heads,
            c.kv,
            c.layers,
            vec![d; c.layers],
            c.sem_heads,
            c.sem_key,
            c.sem_lambda,
            c.sem_side,
            c.readers,
            c.sem_value,
            c.theta
        );

        let stored = self
            .tensors
            .iter()
            .filter(|(name, _)| {
                !name.starts_with("flash.")
                    && !name.ends_with(".experts.bias")
                    && !name.ends_with(".b1")
                    && !name.ends_with(".b2")
            })
            .map(|(_, x)| x.shape.iter().product::<usize>())
            .sum::<usize>();
        let inactive = routed.len() * (c.experts - c.top_k) * 2 * d * c.expert_width;
        let active = stored - inactive;
        let side_count = if flash {
            format!(r#","sidecar":{}"#, self.sidecar)
        } else {
            String::new()
        };
        let causal = format!(
            r#"{{"family":"causal_joint","previous_hidden_lag":1,"proposals":{}}}"#,
            usize::from(joint)
        );

        // v27 selects the masked block when both heads exist. mtp_width still
        // controls loading the causal block, even when it is not selected.
        let (extra, mtp, source) = if flash {
            let meta = Kora2PosttrainMeta::for_config(c);
            let family = meta.spec_family;
            let history = meta.spec_history;
            let proposals = meta.spec_width;
            let n_taps = meta.spec_taps;
            let extra = format!(
                r#""joint_mtp":{causal},"koraflash":{{
                "calibration":"unfitted", "capacity":1, "family":"{family}", "ffn":{},
                "head_dim":{head}, "heads":{}, "hints":false, "history":{history}, "kv":{},
                "layers":1, "n_taps":{n_taps}, "parameters":{}, "proposals":{proposals}, "rms_eps":1e-5,
                "sha256":"{}", "tap_dtype":"float32", "tap_ids":{taps:?},
                "tap_stage":"pre_route_rms0", "target_sha256":"{}",
                "tied_output":"emb.weight", "tokenizer_sha256":null
            }},"#,
                2 * d,
                c.heads,
                c.kv,
                self.sidecar,
                self.flash_sha,
                self.target_sha
            );
            let mtp = format!(
                r#"{{"family":"{family}","history":{history},"proposals":{proposals},"tied_output":"emb.weight"}}"#
            );
            (extra, mtp, "posttrain")
        } else {
            (r#""koraflash":null,"#.into(), causal, "kora-rs-burn")
        };

        let mut table = String::new();
        for (name, t) in &self.tensors {
            if !table.is_empty() {
                table.push(',');
            }
            write!(table, r#""{name}":{{"crc32":"{:08x}","dtype":"{}","nbytes":{},"offset":{},"shape":{:?}}}"#,
                t.crc, t.dtype.as_str(), t.nbytes, t.offset, t.shape).unwrap();
        }
        let json = format!(
            r#"{{
            "architecture":"{architecture}",
            "block_order":["depth_route","static","semantic","attention","feed_forward"],
            "canon_lags":[0,1,2,3],
            "counts":{{"active":{active},"inactive":{inactive}{side_count},"stored":{stored}}},
            "engram":{{"hashes":[
                [[7639,1000003,2000000011],[29717,1000033,2000000033],[53411,1000037,2000000063],[79193,1000039,2000000087]],
                [[9157,1000003,2000000089],[41611,1000033,2000000099],[67801,1000037,2000000137],[95203,1000081,2000000141]]],
                "types":["bi","bi","bi","skip2","tri","tri","tri","skip2"]}},
            "experts":{{"gain":2,"routing":"logits_plus_bias","shape":"expert,out,in","tie":"first_max","weights":"raw_softmax"}},
            "format":"KORA2", {extra} "layers":[{layers}],
            "layout":{{"Q4_0":"32_values_low16_high16_offset8_then_aligned_fp16_block_scales",
                "Q8_0":"signed_i8_rows_then_aligned_fp32_row_scales","alignment":64,
                "embedding":"token,channel","kv":"K_then_V","linear":"out,in",
                "offsets":"relative_to_payload","order":"little_endian"}},
            "mhc2":{{"priors":[3.0,0.0,0.2,-0.2],"read":[0.6,0.4],"seed_gain":0.05,"seed_roll":{},"write_gain":2.0}},
            "mode":"{}", "mtp":{mtp},
            "pointer":{{"guard":"log_pmax_clamp_-12_0","heads":2,"key_lag":1,"width":32,"witness":true}},
            "rope":{{"grid_width":{head},"pairing":"split_half","pairs":{},"positions":"document_relative","theta":{:?}}},
            "semantic":{{"selector":"additive_then_xor","shortlist":8,"tau_bounds":[2,32],"top":4,"xor_width":16}},
            "source":"{source}", "spec":{flash}, "special_ids":{special}, "synthetic_seed":null,
            "tap_stage":"pre_route_rms0", "tensors":{{{table}}}, "tied_output":"emb.weight",
            "tokenizer_sha256":null, "topology":{topology}, "version":2
        }}"#,
            d / 2,
            self.mode.as_str(),
            head / 4,
            c.theta
        );
        json.split_ascii_whitespace().collect()
    }
}

static SEQ: AtomicU64 = AtomicU64::new(0);

struct Partial(PathBuf);

impl Drop for Partial {
    fn drop(&mut self) {
        if !self.0.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.0);
        }
    }
}

/// Write one v27 image, publishing by sibling rename after all checksums are
/// complete. Returns the image length in bytes. Neither adapter is mandatory.
pub fn export_kora2_with_posttrain(
    model: &KoraModel,
    loads: &KoraLoadStates,
    cfg: &KoraConfig,
    mtp: Option<&MtpHead>,
    flash: Option<&KoraFlash>,
    mode: Kora2Mode,
    out_path: &Path,
) -> Result<usize, String> {
    validate_kora2_architecture(cfg)?;
    if mtp.is_none() && flash.is_none() {
        return export_kora2(model, loads, cfg, mode, out_path);
    }
    validate(cfg, mtp, flash)?;
    let mut plan = target_plan(model, loads, cfg)?;
    if let Some(head) = mtp {
        head.collect(&mut plan)?;
    }
    if let Some(head) = flash {
        head.collect(&mut plan)?;
    }
    let mut header = ImageHeader {
        cfg,
        mode,
        joint: mtp.is_some(),
        sidecar: flash.map_or(0, KoraFlash::param_count),
        target_sha: "0".repeat(64),
        flash_sha: "0".repeat(64),
        tensors: BTreeMap::new(),
    };
    let mut offset = 0usize;
    for (name, entry) in &plan.0 {
        let dtype = storage(name, mode);
        let nbytes = byte_count(&entry.shape, dtype);
        header.tensors.insert(
            name.clone(),
            Descriptor {
                dtype,
                offset,
                nbytes,
                shape: entry.shape.clone(),
                crc: 0,
            },
        );
        offset += align(nbytes);
    }
    let hlen = header.json().len();
    let base = align(64 + hlen);
    let total = base + offset;
    if hlen > 4 << 20 || total as u64 > 8u64 << 30 {
        return Err("image exceeds v27 header or mapping limit".into());
    }
    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let io_err = |e: std::io::Error| format!("writing {}: {e}", out_path.display());
    fs::create_dir_all(parent).map_err(io_err)?;
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = parent.join(format!(
        ".kora2-stage2-{}-{seq}.partial",
        std::process::id()
    ));
    let file = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&path)
        .map_err(io_err)?;
    let mut tmp = Partial(path);
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    writer.write_all(&vec![0; base]).map_err(io_err)?;
    let mut target_hash = Sha256::new();
    let mut flash_hash = Sha256::new();
    for (name, pending) in plan.0 {
        let t = header.tensors.get_mut(&name).unwrap();
        let values = (pending.read)()?;
        if flash.is_some() {
            if let Some(short) = name.strip_prefix("flash.") {
                hash_weight(&mut flash_hash, short, &t.shape, &values);
            } else {
                hash_weight(&mut target_hash, &name, &t.shape, &values);
            }
        }
        let encoded = encode(&name, &values, &t.shape, t.dtype)?;
        let mut crc = Crc32::new();
        crc.update(&encoded);
        t.crc = crc.finalize();
        writer.write_all(&encoded).map_err(io_err)?;
        writer
            .write_all(&[0; 64][..align(t.nbytes) - t.nbytes])
            .map_err(io_err)?;
    }
    let mut file = writer.into_inner().map_err(|e| io_err(e.into_error()))?;
    header.target_sha = digest_hex(target_hash);
    header.flash_sha = digest_hex(flash_hash);
    let json = header.json();
    if json.len() != hlen || file.metadata().map_err(io_err)?.len() != total as u64 {
        return Err("inconsistent KORA2 image size".into());
    }
    file.seek(SeekFrom::Start(64)).map_err(io_err)?;
    file.write_all(json.as_bytes()).map_err(io_err)?;
    file.seek(SeekFrom::Start(64)).map_err(io_err)?;
    let mut sha = Sha256::new();
    let mut buf = vec![0; 256 * 1024];
    let mut remaining = total - 64;
    while remaining > 0 {
        let n = remaining.min(buf.len());
        file.read_exact(&mut buf[..n]).map_err(io_err)?;
        sha.update(&buf[..n]);
        remaining -= n;
    }
    let mut prefix = [0u8; 64];
    prefix[..8].copy_from_slice(b"KORA2\0\0\0");
    prefix[8..12].copy_from_slice(&2u32.to_le_bytes());
    prefix[12..16].copy_from_slice(&(hlen as u32).to_le_bytes());
    prefix[16..24].copy_from_slice(&(base as u64).to_le_bytes());
    prefix[24..32].copy_from_slice(&(total as u64).to_le_bytes());
    prefix[32..].copy_from_slice(&sha.finalize());
    file.rewind().map_err(io_err)?;
    file.write_all(&prefix).map_err(io_err)?;
    file.sync_all().map_err(io_err)?;
    drop(file);
    fs::rename(&tmp.0, out_path).map_err(io_err)?;
    tmp.0.clear();
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::config::Config;
    use burn::module::{Module, ModuleVisitor, ParamId};
    use burn::serde::{Deserialize, Serialize};

    fn temp(ext: &str) -> Partial {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        Partial(std::env::temp_dir().join(format!("stage2-{}-{seq}.{ext}", std::process::id())))
    }

    fn snapshot(module: &impl Module) -> Vec<(ParamId, Vec<u32>)> {
        struct Visitor(Vec<(ParamId, Vec<u32>)>);
        impl ModuleVisitor for Visitor {
            fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
                let v = p.val().into_data().try_to_vec::<f32>().unwrap();
                self.0
                    .push((p.id, v.into_iter().map(f32::to_bits).collect()));
            }
        }
        let mut v = Visitor(Vec::new());
        module.visit(&mut v);
        v.0
    }

    fn check_roundtrip(src: &impl Module, before: &[(ParamId, Vec<u32>)], dst: &impl Module) {
        let expected = snapshot(src);
        let got = snapshot(dst);
        assert_eq!(expected.len(), got.len());
        assert_eq!(before.len(), got.len());
        for (i, (id, bits)) in got.iter().enumerate() {
            assert_eq!(id, &before[i].0);
            assert_eq!(bits, &expected[i].1);
        }
    }

    fn check_fuse(arch: &KbinArchive, name: &str, layer: &AmpLinear) {
        let t = arch.get(name);
        let [input, output] = layer.weight.dims();
        assert_eq!(t.shape, [output, input]);
        let raw = layer.weight.val().into_data().try_to_vec::<f32>().unwrap();
        for (i, x) in raw.iter().enumerate() {
            assert_eq!(
                x.to_bits(),
                t.as_f32()[(i % output) * input + i / output].to_bits()
            );
        }
    }

    #[test]
    fn flash_tap_geometry_and_checkpoint_compatibility() {
        let dev = Device::flex();
        for (preset, expected) in [
            (
                KoraConfig::kora_150m(ArchMode::Full, 4096),
                vec![0, 3, 6, 9],
            ),
            (
                KoraConfig::flagship_510m(ArchMode::Full, 4096),
                vec![0, 3, 6, 9, 12],
            ),
        ] {
            assert_eq!(preset.anchors(), expected);
            // Exercise the real depth layouts at Mini width.
            let mut cfg = KoraConfig::mini(ArchMode::Full);
            cfg.layers = preset.layers;
            cfg.depth_stride = preset.depth_stride;
            let src = KoraFlash::new(&cfg, &dev);
            assert_eq!(src.n_taps, expected.len());
            assert_eq!(src.fuse.weight.dims(), [expected.len() * cfg.d, cfg.d]);
            assert_eq!(src.param_count(), KoraFlash::expected_param_count(&cfg));
            let rope = crate::layers::RopeTable::new(&cfg);
            let layout = crate::layers::DocumentLayout::build(
                &[0, 9],
                &[9, 10],
                1,
                2,
                cfg.bos_id,
                cfg.vocab as u32,
                &rope,
                &dev,
            );
            let taps = vec![Tensor::ones([1, 2, cfg.d], &dev); src.n_taps];
            let (k, v) = src.project_history(&taps, &layout, false);
            assert_eq!(k.dims(), [1, 2, cfg.kv, cfg.head()]);
            assert_eq!(v.dims(), k.dims());
            let file = temp("kbin");
            save_koraflash_kbin(&src, &file.0).unwrap();
            let mut arch = KbinArchive::load(&file.0).unwrap();
            assert_eq!(arch.get("meta:n_taps").as_i32(), [expected.len() as i32]);
            let mut dst = KoraFlash::new(&cfg, &dev);
            load_koraflash_kbin(&arch, &mut dst, &dev).unwrap();
            arch.tensors.get_mut("meta:n_taps").unwrap().payload = KbinPayload::I32(vec![0]);
            assert!(load_koraflash_kbin(&arch, &mut dst, &dev).is_err());
            arch.tensors.remove("meta:n_taps");
            load_koraflash_kbin(&arch, &mut dst, &dev).unwrap();
        }
    }

    #[test]
    fn flash_kbin_bit_exact_including_frozen_controls() {
        let dev = Device::flex();
        let c = KoraConfig::mini(ArchMode::Full);
        let src = KoraFlash::new(&c, &dev);
        let mut dst = KoraFlash::new(&c, &dev);
        let before = snapshot(&dst);
        let file = temp("kbin");
        assert_eq!(save_koraflash_kbin(&src, &file.0).unwrap(), 17);
        let arch = KbinArchive::load(&file.0).unwrap();
        check_fuse(&arch, "weight:flash.fuse.weight", &src.fuse);
        assert_eq!(arch.get("weight:flash.slot").shape, [9, c.d]);
        assert_eq!(arch.get("weight:flash.hint_gate.bias").as_f32(), &[-2.0]);
        load_koraflash_kbin(&arch, &mut dst, &dev).unwrap();
        check_roundtrip(&src, &before, &dst);
    }

    #[test]
    fn mtp_kbin_bit_exact_with_and_without_autodiff() {
        let dev = Device::flex();
        let c = KoraConfig::mini(ArchMode::Full);
        let src = MtpHead::new(&c, &dev);
        let file = temp("kbin");
        assert_eq!(save_mtp_kbin(&src, &file.0).unwrap(), 13);
        let arch = KbinArchive::load(&file.0).unwrap();
        check_fuse(&arch, "weight:mtp.fuse.weight", &src.fuse);
        for dst_dev in [dev, Device::flex().autodiff()] {
            let mut dst = MtpHead::new(&c, &dst_dev);
            let before = snapshot(&dst);
            load_mtp_kbin(&arch, &mut dst, &dst_dev).unwrap();
            check_roundtrip(&src, &before, &dst);
            assert_eq!(
                dst.fuse.weight.val().is_require_grad(),
                dst_dev.is_autodiff()
            );
        }
    }

    #[test]
    fn bad_kbin_is_rejected_without_partial_assignment() {
        let dev = Device::flex();
        let c = KoraConfig::mini(ArchMode::Full);
        let mut head = KoraFlash::new(&c, &dev);
        let before = snapshot(&head);
        let file = temp("kbin");
        save_koraflash_kbin(&KoraFlash::new(&c, &dev), &file.0).unwrap();
        let mut a = KbinArchive::load(&file.0).unwrap();
        let key = "weight:flash.survival.bias";
        a.tensors.get_mut(key).unwrap().payload = KbinPayload::I32(vec![0]);
        assert!(load_koraflash_kbin(&a, &mut head, &dev).is_err());
        a.tensors.remove(key);
        assert!(load_koraflash_kbin(&a, &mut head, &dev).is_err());
        assert_eq!(before, snapshot(&head));
    }

    // Use Burn's existing JSON reader for independent typed deserialization.
    #[derive(Debug, Serialize, Deserialize)]
    #[serde(crate = "burn::serde")]
    struct Record {
        shape: Vec<usize>,
        dtype: String,
        crc32: String,
        nbytes: usize,
        offset: usize,
    }

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(crate = "burn::serde")]
    struct Topology {
        has_mtp: bool,
        has_flash: bool,
        mtp_width: usize,
        depth_ckpts: Vec<usize>,
        moe_layers: Vec<usize>,
        bos_id: usize,
        d_model: usize,
        n_heads: usize,
        n_kv_heads: usize,
    }

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(crate = "burn::serde")]
    struct FlashHeader {
        family: String,
        proposals: usize,
        history: usize,
        n_taps: usize,
        tap_ids: Vec<usize>,
        tap_stage: String,
        ffn: usize,
        heads: usize,
        kv: usize,
        head_dim: usize,
        hints: bool,
        tied_output: String,
        tokenizer_sha256: Option<String>,
        parameters: usize,
        sha256: String,
        target_sha256: String,
    }

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(crate = "burn::serde")]
    struct Draft {
        family: String,
        proposals: usize,
    }

    #[derive(Debug, Serialize, Deserialize)]
    #[serde(crate = "burn::serde")]
    struct Header {
        format: String,
        version: usize,
        architecture: String,
        mode: String,
        tied_output: String,
        tokenizer_sha256: Option<String>,
        topology: Topology,
        koraflash: Option<FlashHeader>,
        joint_mtp: Option<Draft>,
        mtp: Draft,
        counts: BTreeMap<String, usize>,
        tensors: BTreeMap<String, Record>,
    }
    impl Config for Header {}

    // Independent bit-at-a-time IEEE CRC, including internal scale padding.
    fn crc(bytes: &[u8]) -> u32 {
        let mut c = u32::MAX;
        for &b in bytes {
            c ^= u32::from(b);
            for _ in 0..8 {
                c = (c >> 1) ^ if c & 1 != 0 { 0xedb88320 } else { 0 };
            }
        }
        !c
    }

    fn verify_image(path: &Path, len: usize, mode: Kora2Mode) -> Header {
        let bytes = fs::read(path).unwrap();
        let word = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
        let long = |i: usize| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap()) as usize;
        assert_eq!(&bytes[..8], b"KORA2\0\0\0");
        assert_eq!(word(8), 2);
        let end = 64 + word(12);
        let base = long(16);
        assert_eq!(base, (end + 63) & !63);
        assert_eq!(long(24), len);
        assert_eq!(bytes.len(), len);
        assert!(bytes[end..base].iter().all(|&b| b == 0));
        let mut sha = Sha256::new();
        sha.update(&bytes[64..]);
        assert_eq!(&bytes[32..64], &sha.finalize());
        let h = Header::load_binary(&bytes[64..end]).unwrap();
        assert_eq!(h.format, "KORA2");
        assert_eq!(h.version, 2);
        assert_eq!(h.mode, mode.as_str());
        assert_eq!(h.architecture, "kora-v2.7plus-relu2");
        assert_eq!(h.tied_output, "emb.weight");
        let mut cursor = base;
        for (name, r) in &h.tensors {
            assert_eq!(cursor, base + r.offset, "{name}");
            let n = r.shape.iter().product::<usize>();
            let cols = r.shape.last().copied().unwrap_or(1);
            let rows = n / cols;
            let blocks = rows * cols.div_ceil(32);
            let expected = match r.dtype.as_str() {
                "FP32" => n * 4,
                "BF16" => n * 2,
                "Q8_0" => ((n + 63) & !63) + rows * 4,
                "Q4_0" => ((blocks * 16 + 63) & !63) + blocks * 2,
                other => panic!("bad dtype {other}"),
            };
            assert_eq!(r.nbytes, expected, "{name}");
            let data = &bytes[cursor..cursor + r.nbytes];
            assert_eq!(r.crc32, format!("{:08x}", crc(data)), "{name}");
            cursor += r.nbytes;
            let next = (cursor + 63) & !63;
            assert!(bytes[cursor..next].iter().all(|&b| b == 0));
            cursor = next;
        }
        assert_eq!(cursor, bytes.len());
        h
    }

    fn check_adapter(h: &Header, prefix: &str, c: &KoraConfig) {
        let d = c.d;
        let flash = prefix == "flash";
        let ff = if flash { 2 * d } else { c.ff };
        let check = |key: &str, shape: &[usize], matrix: bool| {
            let name = format!("{prefix}.{key}");
            let record = &h.tensors[&name];
            assert_eq!(record.shape, shape, "{name}");
            assert_eq!(
                record.dtype,
                if matrix { &h.mode[..] } else { "FP32" },
                "{name}"
            );
        };
        check(
            "fuse.weight",
            &[d, if flash { c.anchors().len() * d } else { 2 * d }],
            true,
        );
        check("final.weight", &[d], false);
        for (name, len) in [("pre", d), ("post", d), ("qn", c.head()), ("kn", c.head())] {
            check(&format!("block.{name}.weight"), &[len], false);
        }
        for (name, shape) in [
            ("q", [d, d]),
            ("kv", [2 * c.kv * c.head(), d]),
            ("out", [d, d]),
            ("up", [ff, d]),
            ("down", [d, ff]),
        ] {
            check(&format!("block.{name}.weight"), &shape, true);
        }
        if flash {
            check("slot", &[9, d], false);
            check("mask", &[d], false);
            check("hint_gate.weight", &[1, 10], false);
            check("hint_gate.bias", &[1], false);
            check("survival.weight", &[1, d + 16], false);
            check("survival.bias", &[1], false);
        } else {
            check("hn.weight", &[d], false);
            check("en.weight", &[d], false);
        }
    }

    fn check_contract(h: &Header, c: &KoraConfig, joint: bool, flash: bool) {
        let t = &h.topology;
        assert_eq!(t.has_mtp, joint || flash);
        assert_eq!(t.has_flash, flash);
        assert_eq!(t.mtp_width, if joint { c.ff } else { 0 });
        assert_eq!(t.depth_ckpts, c.anchors());
        assert_eq!(t.bos_id, 0);
        assert_eq!((t.d_model, t.n_heads, t.n_kv_heads), (c.d, c.heads, c.kv));
        assert_eq!(h.koraflash.is_some(), flash);
        assert_eq!(h.joint_mtp.is_some(), flash);
        assert_eq!(
            h.tensors.len(),
            157 + 13 * usize::from(joint) + 17 * usize::from(flash)
        );
        let causal = h.joint_mtp.as_ref().unwrap_or(&h.mtp);
        assert_eq!(causal.family, "causal_joint");
        assert_eq!(causal.proposals, usize::from(joint));
        if joint {
            check_adapter(h, "mtp", c);
        }
        if let Some(f) = &h.koraflash {
            check_adapter(h, "flash", c);
            assert_eq!(f.family, "koraflash_masked_block_v1");
            assert_eq!(h.mtp.family, f.family);
            assert_eq!(h.mtp.proposals, 1);
            assert_eq!((f.history, f.proposals), (256, 1));
            assert_eq!(f.n_taps, c.anchors().len());
            assert_eq!(f.tap_ids, t.depth_ckpts);
            assert_eq!(f.tap_stage, "pre_route_rms0");
            assert_eq!(
                (f.ffn, f.heads, f.kv, f.head_dim),
                (2 * c.d, c.heads, c.kv, c.head())
            );
            assert!(!f.hints);
            assert_eq!(f.tied_output, h.tied_output);
            assert_eq!(f.tokenizer_sha256, h.tokenizer_sha256);
            assert_eq!(f.parameters, KoraFlash::expected_param_count(c));
            assert_eq!(h.counts["sidecar"], f.parameters);
            assert_eq!((f.sha256.len(), f.target_sha256.len()), (64, 64));
        }
    }

    // Opt in to a real v27 Model::load and CPU generation with KORA_V27_EXE.
    fn verify_v27_if_configured(path: &Path, flash: bool) {
        if let Some(bin) = std::env::var_os("KORA_V27_EXE") {
            let output = std::process::Command::new(bin)
                .args(["generate", "--model"])
                .arg(path)
                .args([
                    "--threads",
                    "1",
                    "--simd",
                    "scalar",
                    "--ids",
                    "0,11,25",
                    "--tokens",
                    "3",
                ])
                .arg(if flash { "--spec" } else { "--mtp" })
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    fn payload<'a>(image: &'a [u8], record: &Record) -> &'a [u8] {
        let base = u64::from_le_bytes(image[16..24].try_into().unwrap()) as usize;
        let start = base + record.offset;
        &image[start..start + record.nbytes]
    }

    #[test]
    fn four_tap_flash_image_uses_target_depth_layout() {
        let dev = Device::flex();
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        cfg.layers = 4;
        cfg.routed_sites_list.retain(|&i| i < 4);
        let model = KoraModel::new(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let flash = KoraFlash::new(&cfg, &dev);
        let file = temp("kora2");
        let mode = Kora2Mode::Fp32;
        let size =
            export_kora2_with_posttrain(&model, &loads, &cfg, None, Some(&flash), mode, &file.0)
                .unwrap();
        let header = verify_image(&file.0, size, mode);
        check_adapter(&header, "flash", &cfg);
        let info = header.koraflash.unwrap();
        assert_eq!(info.n_taps, 4);
        assert_eq!(info.tap_ids, cfg.anchors());
    }

    #[test]
    fn both_adapters_all_storage_modes_and_bindings() {
        let dev = Device::flex();
        let c = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&c, &dev);
        let loads = KoraLoadStates::new(&c, &dev);
        let m = MtpHead::new(&c, &dev);
        let f = KoraFlash::new(&c, &dev);
        let mut digests = None;
        for mode in [
            Kora2Mode::Fp32,
            Kora2Mode::Bf16,
            Kora2Mode::Q8_0,
            Kora2Mode::Q4_0,
        ] {
            let file = temp("kora2");
            let len =
                export_kora2_with_posttrain(&model, &loads, &c, Some(&m), Some(&f), mode, &file.0)
                    .unwrap();
            let header = verify_image(&file.0, len, mode);
            check_contract(&header, &c, true, true);
            let plain = temp("kora2");
            let size = export_kora2(&model, &loads, &c, mode, &plain.0).unwrap();
            let reference = verify_image(&plain.0, size, mode);
            let original = fs::read(&plain.0).unwrap();
            let augmented = fs::read(&file.0).unwrap();
            for (name, expected) in &reference.tensors {
                let got = &header.tensors[name];
                assert_eq!(got.dtype, expected.dtype, "{name}");
                assert_eq!(got.shape, expected.shape, "{name}");
                assert!(
                    payload(&augmented, got) == payload(&original, expected),
                    "{name}"
                );
            }
            assert_eq!(
                header.counts["stored"],
                model.census().stored + m.param_count()
            );
            let sidecar = header.koraflash.unwrap();
            let pair = (sidecar.sha256, sidecar.target_sha256);
            assert_eq!(digests.get_or_insert_with(|| pair.clone()), &pair);
            verify_v27_if_configured(&file.0, true);
        }
    }

    #[test]
    fn mtp_export_uses_sparse_routing_order_and_counts() {
        let dev = Device::flex();
        let mut c = KoraConfig::mini(ArchMode::Full);
        c.routed_sites_list = vec![2, 4];
        let model = KoraModel::new(&c, &dev);
        let mut loads = KoraLoadStates::new(&c, &dev);
        for (i, state) in loads.moe.iter_mut().enumerate() {
            state.bias = Tensor::full([c.experts], (i + 1) as f32, &dev);
        }
        let mtp = MtpHead::new(&c, &dev);
        let file = temp("kora2");
        let mode = Kora2Mode::Fp32;
        let len = export_kora2_with_posttrain(&model, &loads, &c, Some(&mtp), None, mode, &file.0)
            .unwrap();
        let h = verify_image(&file.0, len, mode);
        assert!(h.topology.has_mtp && !h.topology.has_flash);
        assert_eq!(h.topology.mtp_width, c.ff);
        assert_eq!(h.topology.moe_layers, [2, 4]);
        check_adapter(&h, "mtp", &c);
        let census = model.census();
        assert_eq!(h.counts["stored"], census.stored + mtp.param_count());
        assert_eq!(h.counts["active"], census.active + mtp.param_count());
        assert_eq!(h.counts["inactive"], census.inactive);
        let image = fs::read(&file.0).unwrap();
        assert!(!h.tensors.contains_key("layers.3.experts.bias"));
        for (i, layer) in [2, 4].iter().enumerate() {
            let record = &h.tensors[&format!("layers.{layer}.experts.bias")];
            assert_eq!(
                payload(&image, record),
                ((i + 1) as f32).to_le_bytes().repeat(c.experts)
            );
        }
    }

    #[test]
    fn optional_adapters_and_unmodified_target_export() {
        let dev = Device::flex();
        let c = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&c, &dev);
        let loads = KoraLoadStates::new(&c, &dev);
        let m = MtpHead::new(&c, &dev);
        let f = KoraFlash::new(&c, &dev);
        let mode = Kora2Mode::Q4_0;
        for (mtp, flash) in [(Some(&m), None), (None, Some(&f)), (None, None)] {
            let file = temp("kora2");
            let len =
                export_kora2_with_posttrain(&model, &loads, &c, mtp, flash, mode, &file.0).unwrap();
            let header = verify_image(&file.0, len, mode);
            check_contract(&header, &c, mtp.is_some(), flash.is_some());
            if mtp.is_some() || flash.is_some() {
                verify_v27_if_configured(&file.0, flash.is_some());
            } else {
                let plain = temp("kora2");
                export_kora2(&model, &loads, &c, mode, &plain.0).unwrap();
                assert_eq!(fs::read(&file.0).unwrap(), fs::read(&plain.0).unwrap());
            }
        }
    }

    #[test]
    fn reject_invalid_contract_before_publishing() {
        let dev = Device::flex();
        let c = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&c, &dev);
        let loads = KoraLoadStates::new(&c, &dev);
        let mut flash = KoraFlash::new(&c, &dev);
        let file = temp("kora2");
        fs::write(&file.0, b"existing").unwrap();
        flash.history = 255;
        assert!(
            export_kora2_with_posttrain(
                &model,
                &loads,
                &c,
                None,
                Some(&flash),
                Kora2Mode::Q8_0,
                &file.0
            )
            .is_err()
        );
        assert_eq!(fs::read(&file.0).unwrap(), b"existing");
    }

    #[test]
    fn reference_digests_and_padded_quantization() {
        let mut sha = Sha256::new();
        hash_weight(&mut sha, "fuse.weight", &[1, 3], &[1.25, -0.0, -0.25]);
        assert_eq!(
            digest_hex(sha),
            "9b1ba7af531442ca73769e2d0d2a15f6b9d1f8ad3f35457db59931331d7c6c38"
        );
        assert_eq!(crc(b"123456789"), 0xcbf43926);
        let values = [-8.0, 7.0, 0.5, 0.0, 0.0, 0.0];
        let q = encode("q4", &values, &[2, 3], Kora2Mode::Q4_0).unwrap();
        assert_eq!(&q[..3], &[0x80, 0x8f, 0x88]);
        assert_eq!(&q[16..32], &[0x88; 16]);
        assert_eq!(&q[32..64], &[0; 32]);
        assert_eq!(&q[64..], &[0, 0x3c, 0, 0x80]);
        let q = encode("q8", &values, &[2, 3], Kora2Mode::Q8_0).unwrap();
        assert_eq!(&q[..6], &[129, 111, 8, 0, 0, 0]);
        assert_eq!(&q[68..], &1.0f32.to_le_bytes());
        assert!(encode("overflow", &[f32::MAX], &[1, 1], Kora2Mode::Bf16).is_err());
        assert!(encode("overflow", &[f32::MAX], &[1, 1], Kora2Mode::Q4_0).is_err());
        assert!(encode("nan", &[f32::NAN], &[1, 1], Kora2Mode::Fp32).is_err());
    }
}
