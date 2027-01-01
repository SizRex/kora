//! Fixed-address Lean-A training. The host builds the forward and adjoint
//! schedules once. Graph capture, eager execution and rematerialization use
//! the same launches, including all reductions into shared parameters.
#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use crate::{
    arena::GpuArena,
    config::{KDA_RANK, KoraArch, KoraConfig},
    corpus::{BatchData, synthetic_batch},
    hip::{
        HipBuffer, HipFunction, HipGraphExec, HipMemcpyKind, HipModule, HipRuntime, HipStream,
        HipStreamCaptureMode,
    },
    hiprtc::HiprtcCompiler,
    kbin::KbinFile,
    kernels_attn::{
        AttnKernels, AttnShape, FlashDtype, FlashGrads, FlashInputs, KdaGrads, KdaInputs,
        kda_workspace_bytes,
    },
    kernels_core::{CORE_HIP, CoreKernels},
    kernels_moe_ce_optim::{
        COPY_SCRATCH_F32_PER_TOKEN, CopyCe, CopyDoc, CopyGrad, CopyWeights, MoeCeOptimKernels,
        MoeRoutes, moe_tile_geometry,
    },
    param_spec::{MoeRouterBiasEntry, ParamEntry, ParamRole, StepMetrics, ZClipBucket},
    rocblas::{RocblasDatatype as Type, RocblasHandle, RocblasPointerMode},
};
use std::{
    cell::RefCell,
    collections::{BTreeSet, HashMap},
    ffi::c_void,
    path::Path,
    ptr::null_mut,
    rc::Rc,
    sync::Arc,
};

type ResultOf<T = ()> = Result<T, String>;
type P = *mut c_void;
const NIL: P = null_mut();
fn at(x: P, i: usize) -> P {
    x.wrapping_byte_add(4 * i)
}
fn blocks(n: usize) -> usize {
    n.div_ceil(256)
}
// One 16-byte row fragment per thread, including the scalar fallback.
fn row_blocks(n: usize, bf: bool) -> usize {
    n.div_ceil(if bf { 2048 } else { 1024 })
}

fn warp_rows(d: usize) -> bool {
    d <= 1024 && d.is_multiple_of(4)
}

fn head_blocks(rows: usize, width: usize) -> usize {
    rows.div_ceil(if width == 64 { 32 } else { 8 })
}

fn head_partials(rows: usize, width: usize) -> usize {
    head_blocks(rows, width).min(if width == 64 { 2048 } else { 512 })
}

fn reduction_splits(rows: usize, cols: usize) -> usize {
    let tiles = cols.div_ceil(32);
    if rows >= 512 && tiles <= 128 {
        256usize.div_ceil(tiles).min(rows / 64).min(256)
    } else {
        1
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ModelRuntimeConfig {
    pub batch: usize,
    pub seq: usize,
    pub ce_chunk: usize,
    pub use_bf16: bool,
    pub use_hip_graph: bool,
    pub grad_ckpt: bool,
}

#[derive(Clone, Copy)]
enum Init {
    Fill(f32),
    Normal(f64),
    Uniform,
    Canon,
    Decay(bool),
    Anchors,
    Pair(f32, f32),
    Streams,
}
struct Random(u64);
impl Random {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((x ^ (x >> 31)) >> 11) as f64 + 0.5) / 9007199254740992.
    }
    fn values(&mut self, p: &ParamEntry, init: Init, c: &KoraConfig) -> Vec<f32> {
        let n = p.numel;
        let width = p.shape.last().copied().unwrap_or(1);
        match init {
            Init::Fill(f) => vec![f; n],
            Init::Normal(std) => {
                let mut v = vec![0.; n];
                for pair in v.chunks_mut(2) {
                    let radius = (-2. * self.unit().ln()).sqrt() * std;
                    let (a, b) = (std::f64::consts::TAU * self.unit()).sin_cos();
                    pair[0] = (radius * a) as f32;
                    if pair.len() == 2 {
                        pair[1] = (radius * b) as f32;
                    }
                }
                v
            }
            Init::Uniform => {
                let bound = 1. / (width as f64).sqrt();
                (0..n)
                    .map(|_| ((self.unit() * 2. - 1.) * bound) as f32)
                    .collect()
            }
            Init::Decay(kda) => (0..n)
                .map(|j| {
                    let tau = if kda {
                        2. * 512f64.powf((j % c.head()) as f64 / (c.head() - 1) as f64)
                    } else if n == 1 {
                        512.
                    } else {
                        64. * 64f64.powf(j as f64 / (n - 1) as f64)
                    };
                    let a = 2f64.powf(-1. / tau);
                    (a / (1. - a)).ln() as f32
                })
                .collect(),
            Init::Canon => (0..n).map(|j| f32::from(j < width)).collect(),
            Init::Anchors => (0..n)
                .map(|j| if j % width == 0 { 2. } else { -1. })
                .collect(),
            Init::Pair(a, b) => vec![a, b],
            Init::Streams => (0..n)
                .map(|j| [-0.70, -1.39, -1.61, -2.20][if j < 2 { j } else { 2 + j % 2 }])
                .collect(),
        }
    }
}

fn adam(group: &'static str, mult: f64, wd: f32) -> ParamRole {
    ParamRole::AdamW { group, mult, wd }
}
fn muon_mult(o: usize, i: usize) -> f64 {
    50. * (o as f64 / i as f64).max(1.).sqrt()
}
fn linear_role(o: usize, i: usize, n: usize) -> ParamRole {
    let r = o / n;
    if r.min(i) >= 32 && r.min(i).is_multiple_of(32) {
        ParamRole::NorMuon2D {
            out_dim: o,
            in_dim: i,
            split: vec![(n, r, i)],
            mult: muon_mult(o, i),
            wd: 0.03,
        }
    } else {
        adam("matrix", 1., 0.03)
    }
}
fn bucket(name: &str, role: &ParamRole, arena: bool) -> Option<ZClipBucket> {
    use ZClipBucket::*;
    Some(match role {
        ParamRole::NorMuon2D { .. } | ParamRole::NorMuon3D { .. } => return None,
        ParamRole::Sinkhorn { is_vocab: true, .. } => Vocab,
        ParamRole::Sinkhorn { .. } => TrunkAdam,
        ParamRole::AdamW { group, .. } => match *group {
            "w14_nodecay" => TrunkAdam,
            "scalar" | "control_scalar" if arena => TrunkAdam,
            "canon" | "control_vec" => PtrVec,
            _ if name.starts_with("pointer.") => PtrVec,
            "scalar" => TrunkAdam,
            _ => HcRoute,
        },
    })
}

// This is the Burn visit_pytorch_weights schema. Rank-zero controls are
// distinct from the one-element vectors used for linear biases.
fn schema(c: &KoraConfig) -> Vec<(ParamEntry, Init)> {
    use Init::*;
    let (d, g, h, e, u) = (c.d, c.kv * c.head(), c.head(), c.experts, c.expert_width);
    let arena = c.output_vocab < c.vocab;
    let mut entries = vec![];
    let mut push = |name: String, shape: Vec<usize>, role: ParamRole, init: Init| {
        let vocab = name == "emb.weight";
        let table = name.starts_with("memory.tables.");
        entries.push((
            ParamEntry {
                zclip_bucket: bucket(&name, &role, arena),
                name,
                numel: shape.iter().product(),
                shape,
                role,
                fp32_ptr: NIL,
                bf16_ptr: NIL,
                grad_ptr: NIL,
                bos_row: vocab.then_some(c.bos_id as usize),
                engram_slices: if table { 4 } else { 0 },
                engram_hits_ptr: NIL,
            },
            init,
        ));
    };
    let scalar = || adam("scalar", 1., 0.);
    let ctrl = || adam("control", 8., 0.);
    let cs = || adam("control_scalar", 1., 0.);
    let cv = || adam("control_vec", 4., 0.015);
    let mat = || adam("matrix", 1., 0.03);
    let w14 = || adam("w14_wd01", 1., 0.015);
    let nodecay = || adam("w14_nodecay", 1., 0.);
    let norm = Fill(f32::from(!c.zero_centered_rms));
    push(
        "emb.weight".into(),
        vec![c.vocab, d],
        ParamRole::Sinkhorn {
            is_vocab: true,
            e4_wd: 0.,
            mult: 1.,
        },
        Normal(0.02),
    );
    push("final.weight".into(), vec![d], scalar(), norm);
    push("backout_lam".into(), vec![3], cs(), Fill(0.));
    push("backout_beta".into(), vec![], cs(), Fill(0.6));
    if c.adaptive_loop {
        for (k, s, x) in [
            ("norm.gamma", vec![d], 1.),
            ("gate.weight", vec![1, d], 0.),
            ("gate.bias", vec![1], 0.),
        ] {
            push(
                format!("ouro_halt.{k}"),
                s,
                adam("control", 1., 0.),
                Fill(x),
            );
        }
    }
    if c.loop_core {
        push(
            "loop_embed".into(),
            vec![d],
            adam("control", 4., 0.),
            Fill(0.),
        );
    }
    let base = 0.02 / ((2 * c.layers) as f64).sqrt();
    for i in 0..c.layers {
        let mut layer = |key: &str, s, r, a| push(format!("layers.{i}.{key}"), s, r, a);
        for (key, n) in [("pre", d), ("post", c.post_width(i)), ("qn", h), ("kn", h)] {
            layer(&format!("{key}.weight"), vec![n], scalar(), norm);
        }
        layer("q.weight", vec![d, d], linear_role(d, d, c.heads), Uniform);
        layer(
            "kv.weight",
            vec![2 * g, d],
            linear_role(2 * g, d, if arena { 2 * c.kv } else { 2 }),
            Uniform,
        );
        layer("out.weight", vec![d, d], linear_role(d, d, 1), Normal(base));
        layer("output_gate.weight", vec![c.heads, d], mat(), Uniform);
        if c.is_deltanet_layer(i) {
            if !c.deltanet_kda {
                layer("delta_alpha.weight", vec![c.kv, d], mat(), Fill(0.));
            }
            layer("delta_beta.weight", vec![c.kv, d], mat(), Fill(0.));
            if c.deltanet_kda {
                layer("delta_kda_down.weight", vec![KDA_RANK, d], mat(), Uniform);
                layer("delta_kda_up.weight", vec![g, KDA_RANK], mat(), Fill(0.));
                layer(
                    "delta_kda_bias",
                    vec![g],
                    adam("control", 4., 0.),
                    Decay(true),
                );
            } else {
                layer(
                    "delta_alpha_bias",
                    vec![c.kv],
                    adam("control", 4., 0.),
                    Decay(false),
                );
            }
        }
        let w = c.block_ff_width(i);
        let ratio = if c.vstack && c.is_arena_v3() {
            if c.is_routed(i) {
                864. / (w + 576) as f64
            } else {
                576. / w as f64
            }
        } else {
            1.
        };
        let down = Normal(base * ratio.sqrt());
        layer("up.weight", vec![w, d], linear_role(w, d, 1), Uniform);
        layer("down.weight", vec![d, w], linear_role(d, w, 1), down);
        for j in 0..2 {
            layer(
                &format!("hc.{j}.proj.weight"),
                vec![4, 2 * d],
                mat(),
                Normal(0.003),
            );
        }
        for j in 0..2 {
            layer(
                &format!("canon.{j}.weight"),
                vec![4, d],
                adam("canon", 10., 0.),
                Canon,
            );
        }
        if c.is_routed(i) {
            layer("experts.router.weight", vec![e, d], mat(), Normal(0.001));
            for (k, o, a, init) in [("up", u, d, Uniform), ("down", d, u, down)] {
                layer(
                    &format!("experts.{k}"),
                    vec![e, o, a],
                    ParamRole::NorMuon3D {
                        experts: e,
                        out_dim: o,
                        in_dim: a,
                        mult: muon_mult(o, a),
                        wd: 0.03,
                    },
                    init,
                );
            }
        }
    }
    for i in 1..c.layers {
        let n = i.div_ceil(c.depth_stride).min(3);
        push(
            format!("depth.{i}.query"),
            vec![d],
            cv(),
            Normal(0.1 / (d as f64).sqrt()),
        );
        push(
            format!("depth.{i}.identity_logit"),
            vec![],
            ctrl(),
            Fill(2.2),
        );
        push(
            format!("depth.{i}.value_logits"),
            vec![c.kv],
            ctrl(),
            Fill(-1.5),
        );
        if c.vstack && n >= 2 {
            push(
                format!("depth.{i}.value_anchor_logits"),
                vec![c.kv, n],
                nodecay(),
                Anchors,
            );
        }
    }
    for (j, rows, wd) in [(0, c.bi, 0.004), (1, c.tri, 0.015)] {
        push(
            format!("memory.tables.{j}.weight"),
            vec![4 * rows, c.mem / 4],
            ParamRole::Sinkhorn {
                is_vocab: false,
                e4_wd: wd,
                mult: 5.,
            },
            Normal(0.02),
        );
    }
    let ns = c.static_layers.len();
    for j in 0..ns {
        push(
            format!("memory.out.{j}.weight"),
            vec![d, 2 * c.mem],
            linear_role(d, 2 * c.mem, 1),
            Uniform,
        );
    }
    if c.vstack {
        for j in 0..ns {
            push(
                format!("memory.v3.band_gates.{j}.weight"),
                vec![2, d],
                w14(),
                Uniform,
            );
            push(
                format!("memory.v3.band_gates.{j}.bias"),
                vec![2],
                nodecay(),
                Pair(-1.5, -2.5),
            );
        }
        push(
            "memory.v3.gate_m".into(),
            vec![ns, 2 * c.mem],
            w14(),
            Normal(0.01),
        );
        push(
            "memory.v3.stream_scale".into(),
            vec![ns, 2],
            nodecay(),
            Streams,
        );
    } else {
        for j in 0..ns {
            push(
                format!("memory.gates.{j}.weight"),
                vec![1, d + 2 * c.mem],
                mat(),
                Uniform,
            );
            push(format!("memory.gates.{j}.bias"), vec![1], cs(), Fill(-2.));
        }
    }
    for k in ["q", "k", "v"] {
        push(
            format!("pointer.{k}.weight"),
            vec![64, d],
            linear_role(64, d, 1),
            Uniform,
        );
    }
    for k in ["qn_w", "kn_w"] {
        push(format!("pointer.{k}"), vec![2, 32], scalar(), Fill(1.));
    }
    for (k, s, r, x) in [
        ("log_scale", vec![2], ctrl(), Fill(0.)),
        ("beta1", vec![2], ctrl(), Pair(1.5, 0.25)),
        ("beta2", vec![2], ctrl(), Pair(2., 0.25)),
        ("witness.0.credit", vec![], ctrl(), Fill(0.6)),
        ("witness.0.trust", vec![], ctrl(), Fill(0.35)),
        ("witness.1.credit", vec![], ctrl(), Fill(0.2)),
        ("witness.1.trust", vec![], ctrl(), Fill(0.15)),
        ("gate.weight", vec![1, d + 65], cv(), Normal(0.01)),
        ("gate.bias", vec![1], ctrl(), Fill(-2.)),
        ("confidence", vec![], ctrl(), Fill(-0.35)),
        ("head_ctrl.weight", vec![4, d], mat(), Fill(0.)),
        ("head_ctrl.bias", vec![4], cs(), Fill(0.)),
        ("w_sharp", vec![2], cs(), Fill(0.)),
        ("u_cmp", vec![3], cs(), Fill(0.)),
        ("self_bias_1", vec![], cs(), Fill(0.)),
        ("v5.w_ver", vec![2, 32], w14(), Fill(1.)),
        ("v5.w_agr", vec![32], w14(), Fill(1.)),
        ("v5.v_gate", vec![2], nodecay(), Fill(0.001)),
        ("v5.v_mix", vec![2], nodecay(), Fill(0.001)),
        ("v5.v_agr_gate", vec![1], nodecay(), Fill(0.001)),
    ] {
        if c.vstack || !k.starts_with("v5.") {
            push(format!("pointer.{k}"), s, r, x);
        }
    }
    entries
}

// The first pass computes byte offsets without a device. In the bound pass
// every address is a subrange of exactly one of the three owned slabs.
#[derive(Clone, Copy, Default)]
struct Pool {
    base: P,
    used: usize,
    peak: usize,
}
impl Pool {
    fn bytes(&mut self, n: usize) -> P {
        let start = self.used;
        self.used += n.max(1).next_multiple_of(256);
        self.peak = self.peak.max(self.used);
        self.base.wrapping_byte_add(start)
    }
    fn f(&mut self, n: usize) -> P {
        self.bytes(4 * n)
    }
    fn data(&mut self, n: usize, bf: bool) -> P {
        self.bytes(if bf { 2 * n } else { 4 * n })
    }
}
#[derive(Clone, Copy)]
struct Weight {
    w: P,
    g: P,
    b: P,
}
impl Weight {
    fn shift(self, i: usize) -> Self {
        Self {
            w: at(self.w, i),
            g: at(self.g, i),
            b: self.b.wrapping_byte_add(2 * i),
        }
    }
}
struct Registry {
    entries: Vec<ParamEntry>,
    init: Vec<Init>,
    map: HashMap<String, Weight>,
    bias: Vec<MoeRouterBiasEntry>,
    ema: Vec<P>,
}
impl Registry {
    fn make(c: &KoraConfig, bf: bool, p: &mut Pool) -> Self {
        let mut r = Self {
            entries: vec![],
            init: vec![],
            map: HashMap::new(),
            bias: vec![],
            ema: vec![],
        };
        for (mut x, init) in schema(c) {
            x.fp32_ptr = p.f(x.numel);
            x.grad_ptr = p.f(x.numel);
            if bf
                && (matches!(
                    x.role,
                    ParamRole::Sinkhorn { .. } | ParamRole::NorMuon3D { .. }
                ) || x.shape.len() == 2
                    && x.name.ends_with(".weight")
                    && !x.name.contains(".canon."))
            {
                x.bf16_ptr = p.data(x.numel, true);
            }
            if x.engram_slices != 0 {
                x.engram_hits_ptr = p.f(x.shape[0]);
            }
            r.map.insert(
                x.name.clone(),
                Weight {
                    w: x.fp32_ptr,
                    g: x.grad_ptr,
                    b: x.bf16_ptr,
                },
            );
            r.entries.push(x);
            r.init.push(init);
        }
        for i in c.routed_sites() {
            let ema_ptr = p.f(c.experts);
            r.bias.push(MoeRouterBiasEntry {
                layer_idx: i,
                experts: c.experts,
                bias_ptr: p.f(c.experts),
                ema_ptr,
                counts_ptr: p.f(c.experts),
            });
            r.ema.push(ema_ptr);
        }
        r
    }
    fn get(&self, key: &str) -> Weight {
        self.map[key]
    }
    fn records(
        &self,
        grad: bool,
        mut visit: impl FnMut(String, &[usize], P) -> ResultOf,
    ) -> ResultOf {
        for e in &self.entries {
            visit(
                format!("weight:{}", e.name),
                &e.shape,
                if grad { e.grad_ptr } else { e.fp32_ptr },
            )?;
        }
        if !grad {
            for (r, &ema) in self.bias.iter().zip(&self.ema) {
                for (k, p) in [("bias", r.bias_ptr), ("ema", ema)] {
                    visit(
                        format!("weight:layers.{}.experts.{k}", r.layer_idx),
                        &[r.experts],
                        p,
                    )?;
                }
            }
        }
        Ok(())
    }
}

struct Device {
    hip: Arc<HipRuntime>,
    blas: Arc<RocblasHandle>,
    core: Arc<CoreKernels>,
    attn: Arc<AttnKernels>,
    moe: Arc<MoeCeOptimKernels>,
    funcs: HashMap<&'static str, HipFunction>,
    _module: HipModule,
}
type Command = Rc<dyn Fn(&Device, &HipStream) -> ResultOf>;
#[derive(Clone)]
struct Op {
    #[cfg(test)]
    launch: Option<(u32, u32)>,
    tag: &'static str,
    run: Command,
    train: bool,
    eval: bool,
    remat: bool,
}
#[derive(Default)]
struct Tape {
    f: Vec<Op>,
    b: Vec<Op>,
}
impl Tape {
    fn run(&self, dev: &Device, s: &HipStream, back: bool, training: bool) -> ResultOf {
        let ops = if back { &self.b } else { &self.f };
        for op in ops {
            if if training { op.train } else { op.eval } {
                (op.run)(dev, s)?;
            }
        }
        Ok(())
    }
}

// HIP copies arguments at launch. Boxed ABI records are made only while
// building the schedule. A replay uses a stack array of argument addresses.
trait Abi {
    fn addr(&self) -> P;
}
impl<T: Copy> Abi for T {
    fn addr(&self) -> P {
        std::ptr::from_ref(self).cast_mut().cast()
    }
}
fn arg<T: Copy + 'static>(x: T) -> Box<dyn Abi> {
    // Host dimensions are usize, kernel dimensions are always signed int.
    if let Some(&v) = (&x as &dyn std::any::Any).downcast_ref::<usize>() {
        Box::new(v as i32)
    } else {
        Box::new(x)
    }
}
#[cfg(test)]
fn check_signature(name: &str, args: &[Box<dyn Abi>]) {
    let key = format!("void {name}(");
    let signature = [CORE_HIP, MODEL_HIP]
        .into_iter()
        .find_map(|s| s.split_once(&key))
        .unwrap()
        .1
        .split_once(')')
        .unwrap()
        .0;
    let sizes: Vec<_> = signature
        .split(',')
        .map(|s| {
            let p = s.trim();
            if p.contains('*') {
                size_of::<P>()
            } else if p.starts_with("Params ") {
                size_of::<[P; 16]>()
            } else if p.starts_with("CD ") {
                size_of::<CopyDoc>()
            } else if p.starts_with("CG ") {
                size_of::<CopyGrad>()
            } else {
                4
            }
        })
        .collect();
    assert_eq!(
        sizes,
        args.iter()
            .map(|x| std::mem::size_of_val(x.as_ref()))
            .collect::<Vec<_>>(),
        "{name}"
    );
}
macro_rules! launch_threads{
 ($s:expr,$name:expr,$grid:expr,$threads:expr,$($arg:expr),+ $(,)?)=>{
    {
        let kernel_name = $name;
        launch_threads!(@tag $s, kernel_name, kernel_name, $grid, $threads, $($arg),+)
    }
 };
 (@tag $s:expr,$tag:expr,$name:expr,$grid:expr,$threads:expr,$($arg:expr),+ $(,)?)=>{{
 let name:&'static str=$name;
 let grid=$grid as u32;
 let threads: u32=$threads;
 let args=[$(arg($arg)),+];
 #[cfg(test)] check_signature(name,&args);
 $s.names.push(name);
 $s.emit_tagged($tag, move|dev,stream|{
 let mut ptrs=args.each_ref().map(|v|v.as_ref().addr());
 unsafe{dev.funcs[name].launch([grid,1,1],[threads,1,1],0,stream,&mut ptrs)}
 });
 #[cfg(test)]
 { $s.ops.last_mut().unwrap().launch = Some((grid,threads)); }
 }}
}
macro_rules! launch {
    ($s:expr,$name:expr,$grid:expr,$($arg:expr),+ $(,)?) => {
        launch_threads!($s, $name, $grid, 256, $($arg),+)
    };
}
#[derive(Clone, Copy)]
struct IO {
    x: P,
    y: P,
    doc: P,
    pos: P,
    valid: P,
    scale: P,
    metrics: P,
    reg_ctrl: P,
    rng: P,
    keep: P,
    keep_ptr: P,
    mem: P,
    dm: P,
    rho: P,
    anchors: P,
    da: P,
    va: P,
    dva: P,
    ds: P,
}
#[derive(Clone, Copy)]
struct Bank {
    k: P,
    v: P,
    dk: P,
    dv: P,
}
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct GemmShape {
    batches: Option<usize>,
    m: usize,
    n: usize,
    k: usize,
    ta: bool,
    tb: bool,
}
impl GemmShape {
    // Pack the three disjoint BF16 operands into the two unused slabs.
    // Try scratch first. Never reach into the parameter or gradient arena.
    fn buffers(self, bases: [P; 2], sizes: [usize; 2]) -> Option<([P; 3], [usize; 2])> {
        let count = self.batches.unwrap_or(1);
        let lengths = [self.m * self.k, self.n * self.k, self.m * self.n];
        (0usize..8).find_map(|mask| {
            let mut pools = bases.map(|base| Pool {
                base,
                ..Default::default()
            });
            let ptrs =
                std::array::from_fn(|i| pools[(mask >> i) & 1].data(count * lengths[i], true));
            let used = pools.map(|p| p.used);
            (used[0] <= sizes[0] && used[1] <= sizes[1]).then_some((ptrs, used))
        })
    }
}
// Defer only the forward store. Its adjoint stays on the producing
// branch's tape, including at a boundary between repeated layers.
struct ResidualWrite {
    x: P,
    delta: P,
    aux: P,
    packed: bool,
}
struct Builder<'a> {
    c: &'a KoraConfig,
    rt: ModelRuntimeConfig,
    direct_bf16_to_f32: bool,
    r: &'a Registry,
    io: IO,
    m: usize,
    act: Pool,
    tmp: Pool,
    save: Pool,
    shape: AttnShape,
    banks: Vec<Option<Bank>>,
    names: Vec<&'static str>,
    ops: Vec<Op>,
    // At most one inter-layer write/read at the start of a checkpoint.
    forward_override: Option<(usize, Op)>,
    rev: Vec<Op>,
    tapes: [Tape; 2],
    half: usize,
    gemms: BTreeSet<GemmShape>,
}
impl Builder<'_> {
    fn emit_tagged(
        &mut self,
        tag: &'static str,
        run: impl Fn(&Device, &HipStream) -> ResultOf + 'static,
    ) {
        self.ops.push(Op {
            #[cfg(test)]
            launch: None,
            tag,
            run: Rc::new(run),
            train: true,
            eval: true,
            remat: true,
        });
    }
    fn train(&mut self) {
        let op = self.ops.last_mut().unwrap();
        op.eval = false;
        op.remat = false;
    }
    fn eval(&mut self) {
        let op = self.ops.last_mut().unwrap();
        op.train = false;
        op.remat = false;
    }
    // An adjoint group runs in program order. Groups run in reverse order.
    fn adj(&mut self, f: impl FnOnce(&mut Self)) {
        let start = self.ops.len();
        self.tmp.used = 0;
        f(self);
        self.rev.extend(self.ops.drain(start..).rev());
        self.tmp.used = 0;
    }
    fn flush(&mut self, remat: bool) {
        let t = &mut self.tapes[self.half];
        t.b.append(&mut self.rev);
        if remat {
            t.b.extend(self.ops.iter().rev().filter(|op| op.remat).cloned());
        }
        if let Some((index, forward)) = self.forward_override.take() {
            debug_assert!(remat);
            self.ops[index] = forward;
        }
        t.f.append(&mut self.ops);
        self.tmp.used = 0;
    }
    fn weight(&self, key: &str) -> Weight {
        self.r.get(key)
    }
    fn layer(&self, i: usize, key: &str) -> Weight {
        self.weight(&format!("layers.{i}.{key}"))
    }
    fn zero(&mut self, p: P, n: usize) {
        launch!(self, "zero_f32", n.div_ceil(1024), p, n);
    }
    fn add(&mut self, x: P, y: P, n: usize) {
        launch!(self, "add_f32", n.div_ceil(1024), x, y, n, 1f32);
    }
    fn copy(&mut self, x: P, y: P, n: usize) {
        self.emit_tagged("d2d_copy", move |dev, s| unsafe {
            dev.hip
                .memcpy_async_raw(y, x, 4 * n, HipMemcpyKind::DeviceToDevice, s.raw())
        });
    }
    fn reduce(&mut self, x: P, y: P, rows: usize, cols: usize) {
        self.reduce_into(x, y, rows, cols, 1);
    }
    fn reduce_into(&mut self, x: P, y: P, rows: usize, cols: usize, accum: i32) {
        let tiles = cols.div_ceil(32);
        let splits = reduction_splits(rows, cols);
        let (src, count) = if splits > 1 {
            let mid = self.tmp.f(splits * cols);
            launch!(
                self,
                "reduce_f32_split",
                tiles * splits,
                x,
                mid,
                rows,
                cols,
                splits
            );
            (mid, splits)
        } else {
            (x, rows)
        };
        launch!(
            self,
            "reduce_f32_partials",
            tiles,
            src,
            y,
            count,
            cols,
            accum
        );
    }
    fn cast(&mut self, x: P, n: usize, bf: bool) -> P {
        if !bf {
            return x;
        }
        let y = self.tmp.data(n, true);
        launch!(self, "f32_to_bf16", n.div_ceil(2048), x, y, n);
        y
    }
    // The adjoint and checkpoint replay use the same address. Scratch is
    // reset between adjoint groups and cannot hold a shared projection input.
    fn save_input(&mut self, x: P, n: usize) -> P {
        if !self.rt.use_bf16 {
            return x;
        }
        let y = self.save.data(n, true);
        launch!(self, "f32_to_bf16", n.div_ceil(2048), x, y, n);
        y
    }
    fn gemm(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        ta: bool,
        tb: bool,
        x: P,
        w: P,
        y: P,
        bf: bool,
        out_bf: bool,
        add: bool,
    ) {
        let ty = if bf { Type::Bf16 } else { Type::F32 };
        // cuBLAS accumulates directly into FP32. Keep the faster BF16
        // scratch + conversion path on rocBLAS, including its rounding.
        let mark = self.tmp.used;
        let direct = bf && !out_bf && self.direct_bf16_to_f32;
        let convert = bf && !out_bf && !direct;
        let out_ty = if direct { Type::F32 } else { ty };
        let dst = if convert {
            self.tmp.data(m * n, true)
        } else {
            y
        };
        if bf && !direct {
            self.gemms.insert(GemmShape {
                batches: None,
                m,
                n,
                k,
                ta,
                tb,
            });
        }
        let beta = f32::from(add && !convert);
        self.emit_tagged("rocblas_gemm", move |dev, _| unsafe {
            dev.blas.gemm_row_major_ex(
                m as i32, n as i32, k as i32, ta, tb, 1., x, ty, w, ty, beta, dst, out_ty, dst,
                out_ty,
            )
        });
        if convert {
            launch!(
                self,
                "bf16_to_f32_scaled_add",
                (m * n).div_ceil(1024),
                dst,
                y,
                m * n,
                add as i32
            );
            self.tmp.used = mark;
        }
    }
    fn linear(&mut self, m: usize, k: usize, n: usize, x: P, w: Weight, y: P, bf: bool) {
        let mark = self.tmp.used;
        let z = self.cast(x, m * k, bf);
        self.linear_packed(m, k, n, z, w, y, bf, false);
        self.tmp.used = mark;
    }
    // Packed inputs already have the GEMM dtype. Keep outputs packed when
    // their consumer can unpack in registers.
    fn linear_packed(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        z: P,
        w: Weight,
        y: P,
        bf: bool,
        out_bf: bool,
    ) {
        self.gemm(
            m,
            n,
            k,
            false,
            true,
            z,
            if bf { w.b } else { w.w },
            y,
            bf,
            out_bf,
            false,
        );
    }
    fn linear_bwd(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        x: P,
        w: Weight,
        g: P,
        dx: P,
        bf: bool,
        add: bool,
    ) {
        let mark = self.tmp.used;
        let z = self.cast(x, m * k, bf);
        let dy = self.cast(g, m * n, bf);
        self.linear_packed_bwd(m, k, n, z, w, dy, dx, bf, false, add);
        self.tmp.used = mark;
    }
    fn linear_packed_bwd(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        z: P,
        w: Weight,
        dy: P,
        dx: P,
        bf: bool,
        dx_bf: bool,
        add: bool,
    ) {
        debug_assert!(!dx_bf || !add);
        self.gemm(
            m,
            k,
            n,
            false,
            false,
            dy,
            if bf { w.b } else { w.w },
            dx,
            bf,
            dx_bf,
            add,
        );
        self.gemm(n, k, m, true, false, dy, z, w.g, bf, false, true);
    }
    fn vector_gain(&self, trained: usize) -> bool {
        self.rt.use_bf16 && trained == self.c.d && matches!(trained, 256 | 512 | 768)
    }
    fn norm(&mut self, x: P, w: Weight, y: P, trained: usize) {
        let (m, d, zc) = (self.m, self.c.d, self.c.zero_centered_rms as i32);
        if self.vector_gain(trained) {
            launch!(
                self,
                "gain_vec",
                m.div_ceil(32),
                x,
                w.w,
                y,
                NIL,
                NIL,
                NIL,
                d,
                m,
                zc
            );
        } else {
            launch!(self, "gain", m, x, w.w, y, NIL, NIL, NIL, d, trained, zc);
        }
    }
    fn norm_bwd(&mut self, x: P, w: Weight, dy: P, dx: P, trained: usize) {
        let (m, d, zc) = (self.m, self.c.d, self.c.zero_centered_rms as i32);
        let vector = self.vector_gain(trained);
        let rows = if vector { m.div_ceil(4) } else { m };
        let dg = self.tmp.f(rows * trained);
        if vector {
            launch!(
                self,
                "gain_vec",
                m.div_ceil(32),
                x,
                w.w,
                NIL,
                dy,
                dx,
                dg,
                d,
                m,
                zc
            );
        } else {
            launch!(self, "gain", m, x, w.w, NIL, dy, dx, dg, d, trained, zc);
        }
        self.reduce(dg, w.g, rows, trained);
    }
    fn embed(&mut self) -> P {
        let c = self.c;
        let io = self.io;
        let (m, d, t) = (self.m, c.d, self.rt.seq);
        let emb = self.weight("emb.weight");
        let a = self.weight("memory.tables.0.weight");
        let b = self.weight("memory.tables.1.weight");
        let x = self.act.f(2 * m * d);
        let keys = self.act.f(9 * m);
        let bf = self.rt.use_bf16;
        let (bi, tri, sw, v) = (c.bi, c.tri, c.mem / 4, c.vocab);
        let batch = self.rt.batch;
        launch!(
            self,
            "masks",
            blocks(m + batch),
            io.rng,
            io.keep,
            io.keep_ptr,
            batch,
            m,
            at(io.reg_ctrl, 1),
            at(io.reg_ctrl, 2)
        );
        self.train();
        launch!(self, "advance", 1, io.rng);
        self.train();
        launch!(
            self,
            "masks",
            blocks(m + batch),
            io.rng,
            io.keep,
            io.keep_ptr,
            batch,
            m,
            NIL,
            NIL
        );
        self.eval();
        let data = |w: Weight| if bf { w.b } else { w.w };
        if !c.vstack {
            launch!(
                self,
                "embed_legacy",
                m,
                io.x,
                io.pos,
                data(emb),
                data(a),
                data(b),
                io.keep,
                x,
                io.mem,
                keys,
                t,
                d,
                v,
                bi,
                tri,
                sw,
                bf as i32
            );
        } else if bf {
            launch!(
                self,
                "embed_engram_fwd",
                m,
                io.x,
                io.pos,
                emb.b,
                a.b,
                b.b,
                io.keep,
                x,
                io.mem,
                keys,
                m,
                t,
                d,
                v,
                bi,
                tri,
                sw,
                1
            );
        } else {
            launch!(
                self,
                "embed_float",
                m,
                io.x,
                io.pos,
                emb.w,
                data(a),
                data(b),
                io.keep,
                x,
                io.mem,
                keys,
                m,
                t,
                d,
                v,
                bi,
                tri,
                sw,
                0
            );
        }
        let hits = |name: &str| {
            self.r
                .entries
                .iter()
                .find(|e| e.name == name)
                .unwrap()
                .engram_hits_ptr
        };
        let hits_a = hits("memory.tables.0.weight");
        let hits_b = hits("memory.tables.1.weight");
        if c.vstack {
            let partial = self.tmp.f(2048);
            for (j, w, n) in [(0, a, c.bi * c.mem), (1, b, c.tri * c.mem)] {
                launch!(self, "squares", 1024, w.w, at(partial, j * 1024), n);
            }
            launch!(
                self,
                "table_scale",
                1,
                partial,
                io.rho,
                c.bi * c.mem,
                c.tri * c.mem
            );
        }
        self.zero(io.dm, m * 2 * c.mem);
        self.zero(io.dva, 3 * m * c.kv * 64);
        self.adj(|s| {
            let n = v + 4 * (bi + tri);
            let first = s.tmp.f(n);
            let next = s.tmp.f(9 * m);
            launch!(s, "segment_init", blocks(n), first, n);
            launch!(
                s,
                "segment_build",
                9 * m.div_ceil(1024).min(32),
                keys,
                first,
                next,
                m,
                v,
                bi,
                tri
            );
            launch!(
                s,
                "hit_count",
                blocks(m * 8),
                keys,
                first,
                next,
                hits_a,
                hits_b,
                m,
                v,
                bi
            );
            s.train();
            launch!(
                s,
                "embed_engram_segments",
                9 * m,
                keys,
                first,
                next,
                io.ds,
                io.dm,
                io.keep,
                emb.g,
                a.g,
                b.g,
                m,
                t,
                d,
                v,
                bi,
                tri,
                sw
            );
        });
        x
    }
    fn prepare(&mut self, i: usize, x: P) -> P {
        let c = self.c;
        let io = self.io;
        let (m, d) = (self.m, c.d);
        let n = m * d;
        let total = c.layers.div_ceil(c.depth_stride);
        let slot = i.div_ceil(c.depth_stride);
        let k = slot + usize::from(!c.vstack && i.is_multiple_of(c.depth_stride));
        if i.is_multiple_of(c.depth_stride) {
            launch!(self, "anchor", m, x, io.anchors, NIL, NIL, d, total, slot);
            self.adj(|s| {
                launch!(s, "anchor", m, x, io.anchors, io.da, io.ds, d, total, slot);
            });
        }
        let mut input = x;
        if i > 0 {
            let q = self.weight(&format!("depth.{i}.query"));
            let id = self.weight(&format!("depth.{i}.identity_logit"));
            let saved = self.save.f(m * (k + 2));
            input = self.save.f(2 * n);
            launch!(
                self,
                if warp_rows(d) {
                    "depth_route_strided_fwd"
                } else {
                    "depth_route_strided_fwd_block"
                },
                if warp_rows(d) { m.div_ceil(8) } else { m },
                x,
                io.anchors,
                q.w,
                id.w,
                input,
                saved,
                m,
                d,
                k,
                total
            );
            self.adj(|s| {
                let parts = if warp_rows(d) { m.min(2048) } else { m };
                let dq = s.tmp.f(parts * d);
                let di = s.tmp.f(parts);
                launch_threads!(
                    @tag s,
                    "depth_route_strided_bwd",
                    if !warp_rows(d) {
                        "depth_route_strided_bwd_block"
                    } else if d <= 512 {
                        "depth_route_strided_bwd_small"
                    } else {
                        "depth_route_strided_bwd"
                    },
                    if warp_rows(d) { parts.div_ceil(4) } else { m },
                    if warp_rows(d) { 128 } else { 256 },
                    x,
                    io.anchors,
                    q.w,
                    saved,
                    io.ds,
                    io.da,
                    dq,
                    di,
                    m,
                    d,
                    k,
                    total
                );
                s.reduce(dq, q.g, parts, d);
                s.reduce(di, id.g, parts, 1);
            });
        }
        if let Some(j) = c.static_layers.iter().position(|&l| l == i) {
            if !c.vstack {
                return self.legacy_injection(j, input);
            }
            let p = 2 * c.mem;
            let sw = p / 8;
            let w = self.weight(&format!("memory.v3.band_gates.{j}.weight"));
            let b = self.weight(&format!("memory.v3.band_gates.{j}.bias"));
            let gm = self.weight("memory.v3.gate_m").shift(j * p);
            let sc = self.weight("memory.v3.stream_scale").shift(j * 2);
            let out = self.weight(&format!("memory.out.{j}.weight"));
            let bf = self.rt.use_bf16;
            let rho = self.save.f(1);
            let aux = self.save.f(3 * m);
            let rms = self.save.f(2 * m);
            let gated = self.save.f(m * p);
            let proj = self.save.f(n);
            let y = self.save.f(2 * n);
            let wt = self.tmp.f(2 * d);
            let part = self.tmp.f(1024);
            launch!(self, "squares", 1024, out.w, part, p * d);
            launch!(self, "output_scale", 1, part, rho, d);
            launch!(self, "transpose_small", blocks(2 * d), w.w, wt, d, 2, 0);
            launch!(
                self,
                "engram_gate_fwd",
                m,
                input,
                io.mem,
                wt,
                b.w,
                gm.w,
                io.rho,
                gated,
                aux,
                m,
                d,
                sw
            );
            self.linear(m, p, d, gated, out, proj, bf);
            launch!(
                self,
                "engram_write_fwd",
                m,
                input,
                proj,
                sc.w,
                rho,
                y,
                rms,
                m,
                d
            );
            self.adj(|s| {
                let dx = s.tmp.f(2 * n);
                let dp = s.tmp.f(n);
                let ds = s.tmp.f(2 * m);
                let dy = s.tmp.f(m * p);
                launch!(
                    s,
                    "engram_write_bwd",
                    m,
                    proj,
                    sc.w,
                    rho,
                    rms,
                    io.ds,
                    dx,
                    dp,
                    ds,
                    m,
                    d
                );
                s.reduce(ds, sc.g, m, 2);
                s.linear_bwd(m, p, d, gated, out, dp, dy, bf, false);
                let wt = s.tmp.f(2 * d);
                let dm = s.tmp.f(m * p);
                let dw = s.tmp.f(2 * n);
                let db = s.tmp.f(2 * m);
                let dgm = s.tmp.f(m * p);
                launch!(s, "transpose_small", blocks(2 * d), w.w, wt, d, 2, 0);
                launch!(
                    s,
                    "engram_gate_bwd",
                    m,
                    input,
                    io.mem,
                    wt,
                    gm.w,
                    io.rho,
                    aux,
                    dy,
                    dx,
                    dm,
                    dw,
                    db,
                    dgm,
                    m,
                    d,
                    sw
                );
                s.add(dx, io.ds, 2 * n);
                s.add(dm, io.dm, m * p);
                s.reduce(db, b.g, m, 2);
                s.reduce(dgm, gm.g, m, p);
                s.reduce_into(dw, wt, m, 2 * d, 0);
                launch!(s, "transpose_small", blocks(2 * d), wt, w.g, d, 2, 1);
            });
            input = y;
        }
        input
    }

    fn legacy_injection(&mut self, j: usize, x: P) -> P {
        let (m, d, p) = (self.m, self.c.d, 2 * self.c.mem);
        let io = self.io;
        let bf = self.rt.use_bf16;
        let w = self.weight(&format!("memory.gates.{j}.weight"));
        let b = self.weight(&format!("memory.gates.{j}.bias"));
        let out = self.weight(&format!("memory.out.{j}.weight"));
        let gate = self.save.f(m);
        let proj = self.save.f(m * d);
        let y = self.save.f(m * 2 * d);
        self.linear(m, p, d, io.mem, out, proj, bf);
        launch!(
            self,
            "legacy_gate",
            m,
            x,
            io.mem,
            w.w,
            b.w,
            proj,
            gate,
            y,
            NIL,
            NIL,
            NIL,
            NIL,
            NIL,
            d,
            p
        );
        self.adj(|s| {
            let dp = s.tmp.f(m * d);
            let dw = s.tmp.f(m * (d + p));
            let db = s.tmp.f(m);
            let dm = s.tmp.f(m * p);
            launch!(
                s,
                "legacy_gate",
                m,
                x,
                io.mem,
                w.w,
                b.w,
                proj,
                gate,
                NIL,
                io.ds,
                dp,
                dw,
                db,
                dm,
                d,
                p
            );
            s.linear_bwd(m, p, d, io.mem, out, dp, dm, bf, true);
            s.add(dm, io.dm, m * p);
            s.reduce(dw, w.g, m, d + p);
            s.reduce(db, b.g, m, 1);
        });
        y
    }
    fn write_residual(&mut self, prev: ResidualWrite, y: P) {
        launch!(
            self,
            "mhc2_write_fwd",
            self.m.div_ceil(8),
            prev.x,
            prev.delta,
            prev.aux,
            y,
            self.m,
            self.c.d,
            self.c.mhc_ortho as i32,
            prev.packed as i32
        );
    }
    // The two residual branches use the same gradient work arrays. Each
    // write VJP precedes the branch VJP and the corresponding read VJP.
    fn branch(
        &mut self,
        i: usize,
        j: usize,
        x: P,
        prev: Option<ResidualWrite>,
        repeated: bool,
        dd: P,
        dc: P,
        dz: P,
    ) -> ResidualWrite {
        let c = self.c;
        let io = self.io;
        let (m, d, t) = (self.m, c.d, self.rt.seq);
        let n = m * d;
        let ortho = c.mhc_ortho as i32;
        let hc = self.layer(i, &format!("hc.{j}.proj.weight"));
        let conv = self.layer(i, &format!("canon.{j}.weight"));
        let norm = self.layer(i, if j == 0 { "pre.weight" } else { "post.weight" });
        let trained = if j == 0 { d } else { c.post_width(i) };
        let aux = self.save.f(m * 5);
        let fused = trained == d && warp_rows(d);
        let grouped = self.vector_gain(trained);
        let zc = c.zero_centered_rms as i32;
        // The fused read saves only inv_rms. FoldedNorm keeps the raw read.
        let h = self.save.f(if fused { m } else { n });
        let pre = self.save.f(n);
        // Only recurrent gates and the router need full-precision z for dW.
        let need_fp32 = if j == 0 {
            c.is_deltanet_layer(i)
        } else {
            c.is_routed(i)
        };
        let z = if self.rt.use_bf16 && !need_fp32 {
            self.tmp.f(n)
        } else {
            self.save.f(n)
        };
        // Preserve cuBLAS FP32 output and the full-precision MoE sum.
        let packed_grad = self.rt.use_bf16 && (j == 0 || !c.is_routed(i));
        let packed_delta = packed_grad && !self.direct_bf16_to_f32;
        let delta = self.save.data(n, packed_delta);
        let wt = self.tmp.f(8 * d);
        launch!(
            self,
            "transpose_small",
            blocks(8 * d),
            hc.w,
            wt,
            2 * d,
            4,
            0
        );
        // Preserve the block reduction order for non-vector gains, and
        // leave FoldedNorm's unnormalized input available for its adjoint.
        let combined = prev.is_some() && grouped;
        let checkpoint_entry = combined && j == 0 && self.rt.grad_ckpt;
        if let Some(prev) = prev {
            if combined {
                launch!(
                    self,
                    "mhc2_write_read_zc_rmsnorm_fwd",
                    m.div_ceil(8),
                    prev.x,
                    prev.delta,
                    prev.aux,
                    x,
                    wt,
                    norm.w,
                    pre,
                    aux,
                    h,
                    m,
                    d,
                    ortho,
                    zc,
                    prev.packed as i32,
                    0
                );
                if checkpoint_entry {
                    // The preceding FFN's input is mid at the start of the
                    // reused slab. Its controls and delta follow the previous
                    // attention's pre. This read only overwrites that attention's
                    // aux/inv/pre region, between mid and the FFN inputs.
                    debug_assert_eq!(prev.x, self.save.base);
                    debug_assert!(aux as usize >= at(prev.x, 2 * n) as usize);
                    debug_assert!(at(pre, n) as usize <= prev.aux as usize);
                    debug_assert!(at(pre, n) as usize <= prev.delta as usize);
                    // On replay the previous layer has not been recomputed.
                    // Read the persistent residual directly. Install the fused
                    // op only in the forward tape, after copying replay ops.
                    let forward = self.ops.pop().unwrap();
                    self.forward_override = Some((self.ops.len(), forward));
                }
            } else {
                self.write_residual(prev, x);
            }
        }
        if fused && (!combined || checkpoint_entry) {
            // Canon4 and its weight gradient both consume FP32.
            launch_threads!(
                @tag self,
                "mhc2_read_zc_rmsnorm_fwd",
                if grouped { "mhc2_read_zc_rmsnorm_fwd" } else { "mhc2_read_zc_rmsnorm_fwd_block" },
                if grouped { m.div_ceil(8) } else { m },
                256,
                x,
                wt,
                norm.w,
                pre,
                aux,
                h,
                m,
                d,
                ortho,
                zc,
                grouped as i32,
                0
            );
        } else if !fused {
            launch!(self, "mhc2_read_fwd", m, x, wt, h, aux, m, d, ortho, 0);
            self.norm(h, norm, pre, trained);
        }
        launch!(
            self,
            "canon4_fwd",
            n.div_ceil(if d.is_multiple_of(4) { 1024 } else { 256 }),
            pre,
            conv.w,
            io.doc,
            z,
            m,
            t,
            d,
            0
        );
        let input = self.save_input(z, n);
        self.adj(|s| {
            let parts = m.min(1024);
            let dp = s.tmp.f(n);
            let dw = s.tmp.f(parts * 4 * d);
            launch!(
                s,
                "canon4_bwd",
                (parts * d).div_ceil(if d.is_multiple_of(4) { 1024 } else { 256 }),
                pre,
                dz,
                conv.w,
                io.doc,
                dp,
                dw,
                m,
                t,
                d,
                parts,
                0
            );
            s.reduce(dw, conv.g, parts, 4 * d);
            let wt = s.tmp.f(8 * d);
            let dl = s.tmp.f(4 * m);
            launch!(s, "transpose_small", blocks(8 * d), hc.w, wt, 2 * d, 4, 0);
            if fused {
                let rows = if grouped { m.min(4096) } else { m };
                let kernel = match (grouped, d) {
                    (false, _) => "mhc2_read_zc_rmsnorm_bwd_block",
                    (_, 512) => "mhc2_read_zc_rmsnorm_bwd",
                    (_, 768) => "mhc2_read_zc_rmsnorm_bwd_768",
                    _ => "mhc2_read_zc_rmsnorm_bwd_generic",
                };
                let dg = s.tmp.f(rows * d);
                launch_threads!(
                    @tag s,
                    "mhc2_read_zc_rmsnorm_bwd",
                    kernel,
                    if grouped { rows.div_ceil(4) } else { rows },
                    if grouped { 128 } else { 256 },
                    x,
                    wt,
                    aux,
                    dp,
                    dc,
                    norm.w,
                    h,
                    io.ds,
                    dl,
                    dg,
                    m,
                    d,
                    ortho,
                    1,
                    zc,
                    if grouped { 2 } else { 0 },
                    0
                );
                s.reduce(dg, norm.g, rows, d);
            } else {
                let dh = s.tmp.f(n);
                s.norm_bwd(h, norm, dp, dh, trained);
                launch!(
                    s,
                    "mhc2_read_bwd",
                    m,
                    x,
                    wt,
                    aux,
                    dh,
                    dc,
                    io.ds,
                    dl,
                    m,
                    d,
                    ortho,
                    1
                );
            }
            // Each vector produces four consecutive rows of four coefficients.
            let parts = m.min(1024);
            let dw = s.tmp.f(parts * 8 * d);
            launch!(
                s,
                "mhc2_proj_bwd",
                (parts * 2 * d).div_ceil(if d.is_multiple_of(4) { 1024 } else { 256 }),
                x,
                aux,
                dl,
                dw,
                m,
                d,
                parts
            );
            s.reduce_into(dw, wt, parts, 8 * d, 0);
            launch!(s, "transpose_small", blocks(8 * d), wt, hc.g, 2 * d, 4, 1);
        });
        if j == 0 {
            self.attention(i, repeated, z, input, delta, dd, dz);
        } else {
            self.ffn(i, z, input, delta, dd, dz);
        }
        self.adj(|s| {
            // Each channel consumes both incoming lanes before replacing either.
            launch!(
                s,
                if packed_grad {
                    "mhc2_write_bwd_bf16"
                } else {
                    "mhc2_write_bwd"
                },
                m.div_ceil(8),
                x,
                delta,
                aux,
                io.ds,
                io.ds,
                dd,
                dc,
                m,
                d,
                ortho,
                0,
                packed_delta as i32
            );
        });
        ResidualWrite {
            x,
            delta,
            aux,
            packed: packed_delta,
        }
    }
    fn attention(&mut self, i: usize, repeated: bool, z: P, input: P, delta: P, dd: P, dz: P) {
        let c = self.c;
        let io = self.io;
        let (m, d, h, g, l) = (self.m, c.d, c.heads, c.kv, c.head());
        let n = m * d;
        let k = g * l;
        let nk = m * g * 64;
        let nq = m * h * 64;
        let bf = self.rt.use_bf16;
        let recur = c.is_deltanet_layer(i);
        let half = bf && !recur;
        let mode = recur as i32;
        let zc = c.zero_centered_rms as i32;
        let q = self.layer(i, "q.weight");
        let qn = self.layer(i, "qn.weight");
        let kv = self.layer(i, "kv.weight");
        let kn = self.layer(i, "kn.weight");
        let gate = self.layer(i, "output_gate.weight");
        let out = self.layer(i, "out.weight");
        let rawq = self.save.data(n, bf);
        let query = self.save.data(nq, half);
        self.linear_packed(m, d, d, input, q, rawq, bf, bf);
        launch!(
            self,
            "head_transform",
            head_blocks(m * h, l),
            rawq,
            qn.w,
            io.pos,
            query,
            NIL,
            NIL,
            NIL,
            m,
            h,
            l,
            0,
            mode,
            zc,
            half as i32,
            c.theta
        );
        let owner = c.global_kv_owner(i);
        let read = owner.is_some_and(|o| o != i || repeated);
        let bank = if read {
            self.banks[owner.unwrap()].unwrap()
        } else if owner.is_some() {
            let b = Bank {
                k: self.act.data(nk, half),
                v: self.act.data(nk, half),
                dk: self.act.f(nk),
                dv: self.act.f(nk),
            };
            self.banks[i] = Some(b);
            self.zero(b.dk, nk);
            self.ops.last_mut().unwrap().remat = false;
            self.zero(b.dv, nk);
            self.ops.last_mut().unwrap().remat = false;
            b
        } else {
            // Private KV adjoints only live within this attention VJP.
            Bank {
                k: self.save.data(nk, half),
                v: self.save.data(nk, half),
                dk: NIL,
                dv: NIL,
            }
        };
        let mut rawkv = NIL;
        let mut rawv = NIL;
        let a = i.div_ceil(c.depth_stride).min(if c.vstack { 3 } else { 1 });
        let anchor = !repeated && i.is_multiple_of(c.depth_stride) && a < 3 && (i == 0 || c.vstack);
        let logits = if a > 1 {
            self.weight(&format!("depth.{i}.value_anchor_logits"))
        } else {
            Weight {
                w: NIL,
                g: NIL,
                b: NIL,
            }
        };
        let mix = if i > 0 {
            self.weight(&format!("depth.{i}.value_logits"))
        } else {
            logits
        };
        if !read {
            rawkv = self.save.data(2 * m * k, bf);
            rawv = self.save.f(nk);
            self.linear_packed(m, d, 2 * k, input, kv, rawkv, bf, bf);
            launch!(
                self,
                "head_transform",
                head_blocks(m * g, l),
                rawkv,
                kn.w,
                io.pos,
                bank.k,
                NIL,
                NIL,
                NIL,
                m,
                g,
                l,
                1,
                mode,
                zc,
                half as i32,
                c.theta
            );
            launch!(
                self,
                "values",
                row_blocks(nk, false),
                rawkv,
                rawv,
                nk,
                k,
                l,
                0
            );
            let mixed = if half { self.tmp.f(nk) } else { bank.v };
            if a == 0 {
                self.copy(rawv, mixed, nk);
            } else {
                launch!(
                    self,
                    "v4_anchor_mix_fwd",
                    (m * g).div_ceil(8),
                    rawv,
                    io.va,
                    mix.w,
                    if a == 1 { mix.w } else { logits.w },
                    mixed,
                    m,
                    g,
                    a,
                    0
                );
            }
            if anchor {
                self.copy(mixed, at(io.va, a * nk), nk);
            }
            if half {
                launch!(self, "f32_to_bf16", nk.div_ceil(2048), mixed, bank.v, nk);
            }
        } else if anchor {
            let dest = at(io.va, a * nk);
            if half {
                launch!(self, "bf16_to_f32", nk.div_ceil(2048), bank.v, dest, nk);
            } else {
                self.copy(bank.v, dest, nk);
            }
        }
        self.tmp.used = 0;
        let ctx = self.save.data(nq, half);
        let og = self.save.data(m * h, bf);
        let gated = self.save.data(n, bf);
        let shape = self.shape;
        let dtype = if half {
            FlashDtype::Bf16
        } else {
            FlashDtype::F32
        };
        let flash = FlashInputs {
            q: query,
            k: bank.k,
            v: bank.v,
            doc_id: io.doc.cast(),
            out: ctx,
            lse: if recur {
                null_mut()
            } else {
                self.save.f(m * h).cast()
            },
        };
        let cache = Rc::new(RefCell::new(None));
        let mut alpha = NIL;
        let mut beta = NIL;
        let mut mid = NIL;
        let aw = if c.deltanet_kda { k } else { g };
        if recur {
            alpha = self.save.f(nk);
            beta = self.save.f(m * g);
            let ra = self.tmp.f(m * aw);
            let rb = self.tmp.f(m * g);
            self.linear(m, d, g, z, self.layer(i, "delta_beta.weight"), rb, false);
            let bias = if c.deltanet_kda {
                mid = self.save.f(m * KDA_RANK);
                self.linear(
                    m,
                    d,
                    KDA_RANK,
                    z,
                    self.layer(i, "delta_kda_down.weight"),
                    mid,
                    false,
                );
                self.linear(
                    m,
                    KDA_RANK,
                    k,
                    mid,
                    self.layer(i, "delta_kda_up.weight"),
                    ra,
                    false,
                );
                self.layer(i, "delta_kda_bias")
            } else {
                self.linear(m, d, g, z, self.layer(i, "delta_alpha.weight"), ra, false);
                self.layer(i, "delta_alpha_bias")
            };
            launch!(
                self,
                "forget",
                blocks(nk),
                ra,
                bias.w,
                rb,
                alpha,
                beta,
                NIL,
                NIL,
                nk,
                g,
                l,
                aw,
                0
            );
            let args = KdaInputs {
                q: query.cast(),
                k: bank.k.cast(),
                v: bank.v.cast(),
                alpha: alpha.cast(),
                beta: beta.cast(),
                doc_id: io.doc.cast(),
                out: ctx.cast(),
            };
            let bytes = kda_workspace_bytes(self.rt.batch, self.rt.seq, h, g);
            let buf = self.save.bytes(bytes);
            let handle = cache.clone();
            self.emit_tagged("kda_fwd", move |dev, s| {
                let rec = unsafe {
                    if bf {
                        dev.attn.kda_fwd_tc(s, shape, args, buf, bytes)?
                    } else {
                        dev.attn.kda_fwd(s, shape, args, buf, bytes)?
                    }
                };
                *handle.borrow_mut() = Some(rec);
                Ok(())
            });
        } else {
            self.emit_tagged("flash_fwd", move |dev, s| unsafe {
                dev.attn.flash_gqa_bshd_fwd(s, shape, dtype, flash)
            });
        }
        self.linear_packed(m, d, h, input, gate, og, bf, bf);
        launch!(
            self,
            "context_gate",
            (m * h).div_ceil(if l == 64 { 32 } else { 8 }),
            ctx,
            og,
            gated,
            NIL,
            NIL,
            NIL,
            m * h,
            l,
            half as i32
        );
        self.linear_packed(
            m,
            d,
            d,
            gated,
            out,
            delta,
            bf,
            bf && !self.direct_bf16_to_f32,
        );
        self.adj(|s| {
            let dg = s.tmp.data(n, bf);
            let go = s.tmp.data(m * h, bf);
            let dctx = s.tmp.data(nq, half);
            s.linear_packed_bwd(m, d, d, gated, out, dd, dg, bf, bf, false);
            launch!(
                s,
                "context_gate",
                (m * h).div_ceil(if l == 64 { 32 } else { 8 }),
                ctx,
                og,
                NIL,
                dg,
                dctx,
                go,
                m * h,
                l,
                half as i32
            );
            // dg is dead. Reuse it for one packed dZ contribution. KDA must
            // initialize FP32 dz before adding the recurrent gate gradients.
            let gate_dx = if half { dg } else { dz };
            s.linear_packed_bwd(m, d, h, input, gate, go, gate_dx, bf, half, false);
            let dq = s.tmp.f(nq);
            let dk = if owner.is_some() {
                bank.dk
            } else {
                s.tmp.f(nk)
            };
            let dv = if owner.is_some() {
                bank.dv
            } else {
                s.tmp.f(nk)
            };
            if recur {
                let da = s.tmp.f(nk);
                let db = s.tmp.f(m * g);
                let grads = KdaGrads {
                    dout: dctx.cast(),
                    dq: dq.cast(),
                    dk: dk.cast(),
                    dv: dv.cast(),
                    d_alpha: da.cast(),
                    d_beta: db.cast(),
                };
                s.emit_tagged("kda_bwd", move |dev, stream| {
                    let mut saved = cache.borrow_mut();
                    let rec = saved.as_mut().ok_or("missing KDA forward record")?;
                    unsafe {
                        if bf {
                            dev.attn.kda_bwd_tc(stream, rec, grads)
                        } else {
                            dev.attn.kda_bwd(stream, rec, grads)
                        }
                    }
                });
                let dra = s.tmp.f(m * aw);
                let drb = s.tmp.f(m * g);
                launch!(
                    s,
                    "forget",
                    blocks(nk),
                    dra,
                    NIL,
                    drb,
                    alpha,
                    beta,
                    da,
                    db,
                    nk,
                    g,
                    l,
                    aw,
                    1
                );
                s.linear_bwd(
                    m,
                    d,
                    g,
                    z,
                    s.layer(i, "delta_beta.weight"),
                    drb,
                    dz,
                    false,
                    true,
                );
                if c.deltanet_kda {
                    s.reduce(dra, s.layer(i, "delta_kda_bias").g, m, k);
                    let dmid = s.tmp.f(m * KDA_RANK);
                    s.linear_bwd(
                        m,
                        KDA_RANK,
                        k,
                        mid,
                        s.layer(i, "delta_kda_up.weight"),
                        dra,
                        dmid,
                        false,
                        false,
                    );
                    s.linear_bwd(
                        m,
                        d,
                        KDA_RANK,
                        z,
                        s.layer(i, "delta_kda_down.weight"),
                        dmid,
                        dz,
                        false,
                        true,
                    );
                } else {
                    s.reduce(dra, s.layer(i, "delta_alpha_bias").g, m, g);
                    s.linear_bwd(
                        m,
                        d,
                        g,
                        z,
                        s.layer(i, "delta_alpha.weight"),
                        dra,
                        dz,
                        false,
                        true,
                    );
                }
            } else {
                let grads = FlashGrads {
                    dout: dctx,
                    delta: s.tmp.f(m * h).cast(),
                    dq: dq.cast(),
                    dk: dk.cast(),
                    dv: dv.cast(),
                };
                s.emit_tagged("flash_bwd", move |dev, stream| unsafe {
                    dev.attn.flash_gqa_bshd_bwd(
                        stream,
                        shape,
                        dtype,
                        flash,
                        grads,
                        owner.is_some() as i32,
                    )
                });
            }
            let drq = s.tmp.data(n, bf);
            let q_parts = head_partials(m * h, l);
            let k_parts = head_partials(m * g, l);
            let dw = s.tmp.f(q_parts.max(k_parts) * l);
            launch!(
                s,
                "head_transform",
                q_parts,
                rawq,
                qn.w,
                io.pos,
                NIL,
                dq,
                drq,
                dw,
                m,
                h,
                l,
                0,
                mode,
                zc,
                half as i32,
                c.theta
            );
            s.reduce(dw, qn.g, q_parts, l);
            let q_dx = if half {
                s.tmp.data(n, true)
            } else if bf {
                dg
            } else {
                dz
            };
            let kv_dx = if bf && !read { s.tmp.data(n, true) } else { dz };
            s.linear_packed_bwd(m, d, d, input, q, drq, q_dx, bf, bf, !bf);
            if anchor {
                s.add(at(io.dva, a * nk), dv, nk);
            }
            if !read {
                let dr = s.tmp.data(2 * m * k, bf);
                launch!(
                    s,
                    "head_transform",
                    k_parts,
                    rawkv,
                    kn.w,
                    io.pos,
                    NIL,
                    dk,
                    dr,
                    dw,
                    m,
                    g,
                    l,
                    1,
                    mode,
                    zc,
                    half as i32,
                    c.theta
                );
                s.reduce(dw, kn.g, k_parts, l);
                let mut vgrad = dv;
                if a > 0 {
                    vgrad = s.tmp.f(nk);
                    let da = s.tmp.f(a * nk);
                    let dg = s.tmp.f(m * g);
                    let dl = s.tmp.f(m * g * a);
                    launch!(
                        s,
                        "v4_anchor_mix_bwd",
                        (m * g).div_ceil(8),
                        rawv,
                        io.va,
                        mix.w,
                        if a == 1 { mix.w } else { logits.w },
                        dv,
                        vgrad,
                        da,
                        dg,
                        dl,
                        m,
                        g,
                        a,
                        0
                    );
                    s.add(da, io.dva, a * nk);
                    s.reduce(dg, mix.g, m, g);
                    if a > 1 {
                        s.reduce(dl, logits.g, m, g * a);
                    }
                }
                launch!(s, "values", row_blocks(nk, false), dr, vgrad, nk, k, l, 1);
                s.linear_packed_bwd(m, d, 2 * k, input, kv, dr, kv_dx, bf, bf, !bf);
            }
            if bf {
                launch!(
                    s,
                    "projection_dz",
                    n.div_ceil(1024),
                    if half { gate_dx } else { NIL },
                    q_dx,
                    if read { NIL } else { kv_dx },
                    dz,
                    n
                );
            }
        });
    }

    fn relu(&mut self, x: P, g: P, y: P, n: usize, bf: bool) {
        let cap = if self.c.bounded_relu2 { 16f32 } else { 0. };
        if !bf {
            launch!(self, "relu_float", blocks(n), x, g, y, n, cap);
        } else if g.is_null() {
            launch!(self, "relu2_bf16_fwd", n.div_ceil(2048), x, y, n, cap);
        } else {
            launch!(self, "relu2_bf16_bwd", n.div_ceil(2048), x, g, y, n, cap);
        }
    }
    fn ffn(&mut self, i: usize, z: P, x: P, y: P, dy: P, dz: P) {
        let (m, d, w, bf) = (self.m, self.c.d, self.c.block_ff_width(i), self.rt.use_bf16);
        let up = self.layer(i, "up.weight");
        let down = self.layer(i, "down.weight");
        let routed = self.c.is_routed(i);
        let h = self.save.data(m * w, bf);
        let a = self.tmp.data(m * w, bf);
        self.gemm(
            m,
            w,
            d,
            false,
            true,
            x,
            if bf { up.b } else { up.w },
            h,
            bf,
            bf,
            false,
        );
        self.relu(h, NIL, a, m * w, bf);
        // dy is free until the write VJP, including on checkpoint replay.
        // On rocBLAS let combine widen the BF16 shared contribution itself.
        let packed = bf && !self.direct_bf16_to_f32;
        let shared = if routed && packed { dy } else { y };
        self.gemm(
            m,
            d,
            w,
            false,
            true,
            a,
            if bf { down.b } else { down.w },
            shared,
            bf,
            packed,
            false,
        );
        self.adj(|s| {
            let a = s.tmp.data(m * w, bf);
            let dh = s.tmp.data(m * w, bf);
            // The MoE VJP runs first and packs dy into the dead FP32 delta.
            let g = if routed && bf { y } else { dy };
            s.relu(h, NIL, a, m * w, bf);
            s.gemm(d, w, m, true, false, g, a, down.g, bf, false, true);
            s.gemm(
                m,
                w,
                d,
                false,
                false,
                g,
                if bf { down.b } else { down.w },
                dh,
                bf,
                bf,
                false,
            );
            s.relu(h, dh, a, m * w, bf);
            s.gemm(w, d, m, true, false, a, x, up.g, bf, false, true);
            s.gemm(
                m,
                d,
                w,
                false,
                false,
                a,
                if bf { up.b } else { up.w },
                dz,
                bf,
                false,
                routed,
            );
        });
        if routed {
            self.moe(i, z, x, shared, y, dy, dz);
        }
    }
    fn batched(
        &mut self,
        t: usize,
        m: usize,
        n: usize,
        k: usize,
        ta: bool,
        tb: bool,
        x: P,
        w: P,
        y: P,
    ) {
        let ty = if self.rt.use_bf16 {
            Type::Bf16
        } else {
            Type::F32
        };
        if self.rt.use_bf16 {
            self.gemms.insert(GemmShape {
                batches: Some(t),
                m,
                n,
                k,
                ta,
                tb,
            });
        }
        self.emit_tagged("rocblas_batched_gemm", move |dev, _| unsafe {
            dev.blas.gemm_strided_batched_row_major_ex(
                t as i32,
                m as i32,
                n as i32,
                k as i32,
                ta,
                tb,
                1.,
                x,
                ty,
                (m * k) as i64,
                w,
                ty,
                (k * n) as i64,
                0.,
                y,
                ty,
                (m * n) as i64,
                y,
                ty,
                (m * n) as i64,
            )
        });
    }
    fn reduce_moe_dw(&mut self, r: MoeRoutes, dw: P, bank: P, t: usize, e: usize, rc: usize) {
        if self.rt.use_bf16 {
            launch!(
                self,
                "moe_reduce_dw_bf16_f32",
                e * row_blocks(rc, true),
                r.owner,
                dw,
                bank,
                t,
                e,
                rc,
                1
            );
        } else {
            self.emit_tagged("moe_reduce_dw", move |dev, stream| unsafe {
                dev.moe.moe_reduce_dw_segmented_f32(
                    stream,
                    r.owner,
                    dw.cast(),
                    bank.cast(),
                    t as i32,
                    rc as i32,
                    e as i32,
                    1,
                )
            });
        }
    }
    fn select(&mut self, r: MoeRoutes, w: Weight, p: P, t: usize, rc: usize) {
        if self.rt.use_bf16 {
            self.emit_tagged("moe_select_w", move |dev, s| unsafe {
                dev.moe.moe_select_weight_bf16(
                    s,
                    r.owner,
                    w.b.cast(),
                    p.cast(),
                    t as i32,
                    rc as i32,
                )
            });
        } else {
            launch!(
                self,
                "select_float",
                row_blocks(t * rc, false),
                r.owner,
                w.w,
                p,
                t * rc,
                rc
            );
        }
    }
    fn moe(&mut self, i: usize, z: P, input: P, shared: P, y: P, dy: P, dz: P) {
        let c = self.c;
        let (m, d, e, w, bf) = (self.m, c.d, c.experts, c.expert_width, self.rt.use_bf16);
        let (t, width) = moe_tile_geometry(m, e);
        let slots = t * width;
        let rc = d * w;
        let router = self.layer(i, "experts.router.weight");
        let up = self.layer(i, "experts.up");
        let down = self.layer(i, "experts.down");
        let load = *self.r.bias.iter().find(|r| r.layer_idx == i).unwrap();
        let valid = self.io.valid;
        let r = MoeRoutes {
            ids: self.save.f(2 * m).cast(),
            inv: self.save.f(2 * m).cast(),
            packed: self.save.f(slots).cast(),
            owner: self.save.f(t).cast(),
            prob: self.save.f(2 * m).cast(),
            counts: self.tmp.f(e).cast(),
        };
        let logits = self.tmp.f(m * e);
        self.linear(m, d, e, z, router, logits, false);
        self.emit_tagged("moe_route_pack", move |dev, s| unsafe {
            dev.moe.moe_route_and_pack(
                s,
                m as i32,
                e as i32,
                logits.cast(),
                load.bias_ptr.cast(),
                valid.cast(),
                r,
            )
        });
        self.add(r.counts.cast(), load.counts_ptr, e);
        self.train();
        let x = self.tmp.data(slots * d, bf);
        let h = self.tmp.data(slots * w, bf);
        let a = self.tmp.data(slots * w, bf);
        let u = self.tmp.data(slots * d, bf);
        let tiles = self.tmp.data(t * rc, bf);
        let saved_h = self.save.data(2 * m * w, bf);
        let saved_u = self.save.data(2 * m * d, bf);
        launch!(
            self,
            "gather_rows",
            row_blocks(slots * d, bf),
            r.packed,
            input,
            x,
            slots * d,
            m,
            d,
            bf as i32
        );
        self.select(r, up, tiles, t, rc);
        self.batched(t, width, w, d, false, true, x, tiles, h);
        self.relu(h, NIL, a, slots * w, bf);
        self.select(r, down, tiles, t, rc);
        self.batched(t, width, d, w, false, true, a, tiles, u);
        // Retain only the 2*M occupied rows, irrespective of routing imbalance.
        launch!(
            self,
            "compact",
            row_blocks(2 * m * w, bf),
            r.inv,
            h,
            saved_h,
            2 * m * w,
            w,
            bf as i32,
            0
        );
        launch!(
            self,
            "compact",
            row_blocks(2 * m * d, bf),
            r.inv,
            u,
            saved_u,
            2 * m * d,
            d,
            bf as i32,
            0
        );
        launch!(
            self,
            "combine",
            (m * d).div_ceil(if d.is_multiple_of(4) { 1024 } else { 256 }),
            r.prob,
            saved_u,
            shared,
            y,
            m * d,
            d,
            bf as i32,
            (bf && !self.direct_bf16_to_f32) as i32
        );
        self.adj(|s| {
            let x = s.tmp.data(slots * d, bf);
            let h = s.tmp.data(slots * w, bf);
            let a = s.tmp.data(slots * w, bf);
            let du = s.tmp.data(slots * d, bf);
            let dh = s.tmp.data(slots * w, bf);
            let tiles = s.tmp.data(t * rc, bf);
            // The selected weights are dead during dW and refreshed before dX.
            let dw = tiles;
            let dl = s.tmp.f(m * e);
            launch!(
                s,
                "gather_rows",
                row_blocks(slots * d, bf),
                r.packed,
                input,
                x,
                slots * d,
                m,
                d,
                bf as i32
            );
            if bf {
                launch!(s, "zero_bf16", (slots * w).div_ceil(2048), h, slots * w);
                launch!(s, "zero_bf16", (slots * d).div_ceil(2048), du, slots * d);
            } else {
                s.zero(h, slots * w);
                s.zero(du, slots * d);
            }
            launch!(
                s,
                "compact",
                row_blocks(2 * m * w, bf),
                r.inv,
                h,
                saved_h,
                2 * m * w,
                w,
                bf as i32,
                1
            );
            launch!(
                s,
                if warp_rows(d) {
                    "combine_grad"
                } else {
                    "combine_grad_block"
                },
                if warp_rows(d) { m.div_ceil(8) } else { m },
                r.ids,
                r.inv,
                r.prob,
                saved_u,
                dy,
                y,
                du,
                dl,
                m,
                d,
                e,
                bf as i32
            );
            s.linear_bwd(m, d, e, z, router, dl, dz, false, false);
            s.relu(h, NIL, a, slots * w, bf);
            s.batched(t, d, w, width, true, false, du, a, dw);
            s.reduce_moe_dw(r, dw, down.g, t, e, rc);
            s.select(r, down, tiles, t, rc);
            s.batched(t, width, w, d, false, false, du, tiles, dh);
            s.relu(h, dh, a, slots * w, bf);
            s.batched(t, w, d, width, true, false, a, x, dw);
            s.reduce_moe_dw(r, dw, up.g, t, e, rc);
            s.select(r, up, tiles, t, rc);
            s.batched(t, width, d, w, false, false, a, tiles, du);
            launch!(
                s,
                "gather_grad",
                row_blocks(m * d, false),
                r.inv,
                du,
                dz,
                m * d,
                d,
                bf as i32
            );
        });
    }
    fn cue(&mut self, x: P) -> P {
        let (m, d) = (self.m, self.c.d);
        let n = 2 * m * d;
        let w = self.weight("loop_embed");
        let y = self.act.f(n);
        let ds = self.io.ds;
        launch!(
            self,
            "loop_cue_add_fwd",
            blocks(n),
            x,
            w.w,
            y,
            m,
            d,
            1,
            1f32
        );
        self.adj(|s| s.reduce(ds, w.g, 2 * m, d));
        self.flush(false);
        y
    }
    fn mix_exits(&mut self, x: P, y: P) -> (P, P) {
        let io = self.io;
        let (m, d) = (self.m, self.c.d);
        let w = self.weight("ouro_halt.gate.weight");
        let b = self.weight("ouro_halt.gate.bias");
        let norm = self.weight("ouro_halt.norm.gamma");
        let out = self.act.f(2 * m * d);
        let skip = self.act.f(2 * m * d);
        let h = self.act.f(m);
        let beta = self.c.adaptive_prior_beta;
        let tau = self.c.adaptive_prior_tau;
        launch!(self, "halt", m, x, y, norm.w, w.w, b.w, h, out, d);
        self.adj(|s| {
            let dw = s.tmp.f(m * d);
            let db = s.tmp.f(m);
            let dn = s.tmp.f(m * d);
            launch!(
                s,
                "halt_grad",
                m,
                x,
                y,
                norm.w,
                w.w,
                h,
                io.ds,
                skip,
                dw,
                db,
                dn,
                io.valid,
                io.scale,
                d,
                beta,
                tau
            );
            s.reduce(dw, w.g, m, d);
            s.reduce(db, b.g, m, 1);
            s.reduce(dn, norm.g, m, d);
        });
        self.flush(false);
        // Join the direct first-exit VJP after the second pass and its cue.
        self.add(skip, io.ds, 2 * m * d);
        self.tapes[0].b.append(&mut self.ops);
        (out, h)
    }
    fn finish(&mut self, x: P, halt: P) {
        let c = self.c;
        let io = self.io;
        let (m, d) = (self.m, c.d);
        let count = c.layers.div_ceil(c.depth_stride);
        let b = self.weight("backout_beta");
        let lam = self.weight("backout_lam");
        let norm = self.weight("final.weight");
        let u = self.act.f(m * d);
        let h = self.act.f(m * d);
        let dh = self.act.f(m * d);
        launch!(
            self,
            "depth_backout_fwd",
            m,
            x,
            io.anchors,
            b.w,
            lam.w,
            u,
            m,
            d,
            count
        );
        self.norm(u, norm, h, d);
        self.adj(|s| {
            let du = s.tmp.f(m * d);
            let db = s.tmp.f(m);
            let dl = s.tmp.f(3 * m);
            s.norm_bwd(u, norm, dh, du, d);
            launch!(
                s,
                "depth_backout_bwd",
                m,
                x,
                io.anchors,
                b.w,
                lam.w,
                du,
                io.ds,
                io.da,
                db,
                dl,
                m,
                d,
                count
            );
            s.reduce(db, b.g, m, 1);
            s.reduce(dl, lam.g, m, 3);
        });
        self.copy_ce(h, dh, halt);
        self.flush(false);
    }

    fn copy_ce(&mut self, h: P, dh: P, halt: P) {
        let c = self.c;
        let io = self.io;
        let (m, d, v, bf) = (self.m, c.d, c.output_vocab, self.rt.use_bf16);
        let emb = self.weight("emb.weight");
        let chunk = self.rt.ce_chunk.min(m);
        let ptr = |key: &str| self.r.get(&format!("pointer.{key}"));
        let q = ptr("q.weight");
        let k = ptr("k.weight");
        let val = ptr("v.weight");
        let qn = ptr("qn_w");
        let kn = ptr("kn_w");
        let gate = ptr("gate.weight");
        let ctrl = ptr("head_ctrl.weight");
        let cb = ptr("head_ctrl.bias");
        let gb = ptr("gate.bias");
        let guard = ptr("confidence");
        let weights = [
            "log_scale",
            "beta1",
            "beta2",
            "witness.0.credit",
            "witness.1.credit",
            "witness.0.trust",
            "witness.1.trust",
            "w_sharp",
            "u_cmp",
            "gate.weight",
            "v5.w_ver",
            "v5.w_agr",
            "v5.v_gate",
            "v5.v_mix",
            "v5.v_agr_gate",
            "self_bias_1",
        ]
        .map(|key| {
            if !c.vstack && key.starts_with("v5.") {
                Weight {
                    w: NIL,
                    g: NIL,
                    b: NIL,
                }
            } else {
                ptr(key)
            }
        });
        let mut src = weights.map(|w| w.w);
        let mut dst = weights.map(|w| w.g);
        src[9] = at(src[9], d);
        dst[9] = at(dst[9], d);
        let size = size_of::<CopyWeights>() / 4;
        let packed = self.act.f(size);
        let qr = self.act.f(m * 64);
        let kr = self.act.f(m * 64);
        let qq = self.act.f(m * 64);
        let kk = self.act.f(m * 64);
        let vv = self.act.f(m * 64);
        let control = self.act.f(6 * m);
        let mix = self.act.f(m);
        let base = self.act.f(m);
        let z = self.act.f(m);
        let dg = self.act.f(m);
        let dm = self.act.f(m);
        let dw = self.act.f(m);
        let doc = CopyDoc {
            q0: qq.cast(),
            k0: kk.cast(),
            q1: at(qq, m * 32).cast(),
            k1: at(kk, m * 32).cast(),
            v: vv.cast(),
            ctrl: control.cast(),
            valid: io.valid.cast(),
            keep: io.keep_ptr.cast(),
            x: io.x.cast(),
            y: io.y.cast(),
            doc: io.doc.cast(),
            w: packed.cast(),
            scratch: self.act.f(m * COPY_SCRATCH_F32_PER_TOKEN).cast(),
            gate: self.act.f(m).cast(),
            mass: self.act.f(m).cast(),
            enabled: self.act.f(m).cast(),
            t: self.rt.seq as i32,
            bos: c.bos_id as i32,
            missing: c.vocab as i32,
        };
        // The CE chunks and all three pointer projections share this input.
        // finish() has already sealed the per-layer save arena.
        let input = if bf {
            let packed = self.act.data(m * d, true);
            launch!(
                self,
                "f32_to_bf16",
                (m * d).div_ceil(2048),
                h,
                packed,
                m * d
            );
            packed
        } else {
            h
        };
        for (w, y) in [(q, qr), (k, kr), (val, vv)] {
            self.linear_packed(m, d, 64, input, w, y, bf, false);
        }
        for (x, w, y) in [(qr, qn, qq), (kr, kn, kk)] {
            launch!(
                self,
                "copy_norm",
                (2 * m).div_ceil(8),
                x,
                w.w,
                y,
                NIL,
                NIL,
                NIL,
                m
            );
        }
        launch!(self, "pointer_pack", 1, src, packed, [NIL; 16], NIL);
        let raw = self.tmp.f(4 * m);
        let pre = self.tmp.f(m);
        self.linear(m, d, 4, h, ctrl, raw, false);
        self.linear(m, d, 1, h, gate, pre, false);
        launch!(
            self,
            "control",
            blocks(m),
            pre,
            raw,
            gb.w,
            cb.w,
            src[15],
            control,
            m
        );
        self.emit_tagged("dual_copy_doc_fwd", move |dev, s| unsafe {
            dev.moe.dual_copy_doc_fwd(s, m as i32, doc)
        });
        self.tmp.used = 0;
        let logits = self.tmp.data(chunk * v, bf);
        let dl = self.tmp.data(chunk * v, bf);
        let eh = if bf { emb.b } else { emb.w };
        for start in (0..m).step_by(chunk) {
            let rows = chunk.min(m - start);
            let x = input.wrapping_byte_add(start * d * if bf { 2 } else { 4 });
            self.gemm(rows, v, d, false, true, x, eh, logits, bf, bf, false);
            let ce = CopyCe {
                logits,
                y: at(io.y, start).cast(),
                valid: at(io.valid, start).cast(),
                gate: doc.gate.wrapping_add(start),
                mass: doc.mass.wrapping_add(start),
                enabled: doc.enabled.wrapping_add(start),
                guard: guard.w.cast(),
                scale: io.scale.cast(),
                dl,
                mix: at(mix, start).cast(),
                base: at(base, start).cast(),
                z: at(z, start).cast(),
                dg: at(dg, start).cast(),
                dm: at(dm, start).cast(),
                dw: at(dw, start).cast(),
                vocab: v as i32,
                in32: (!bf) as i32,
                out32: (!bf) as i32,
                zloss: c.z_loss,
                anchor: c.base_anchor,
                logit_scale: 1.,
            };
            self.emit_tagged("copy_ce", move |dev, s| unsafe {
                dev.moe
                    .copy_ce_fwd_bwd_dynamic(s, rows as i32, ce, io.reg_ctrl.cast())
            });
            self.train();
            let eval = CopyCe { zloss: 0., ..ce };
            self.emit_tagged("copy_ce_eval", move |dev, s| unsafe {
                dev.moe
                    .copy_ce_fwd_bwd_dynamic(s, rows as i32, eval, io.reg_ctrl.cast())
            });
            self.eval();
            let backward = self.ops.len();
            self.gemm(
                rows,
                d,
                v,
                false,
                false,
                dl,
                eh,
                at(dh, start * d),
                bf,
                false,
                false,
            );
            self.gemm(v, d, rows, true, false, dl, x, emb.g, bf, false, true);
            for op in &mut self.ops[backward..] {
                op.eval = false;
                op.remat = false;
            }
        }
        // In evaluation, reduce each packed window in exactly the same order
        // as a single-row batch. The host then adds window totals in FP64.
        for (training, batch, tokens) in [(true, 1, m), (false, self.rt.batch, self.rt.seq)] {
            launch!(
                self,
                "metrics",
                batch,
                mix,
                base,
                z,
                halt,
                io.valid,
                io.metrics,
                tokens,
                c.loop_passes,
                c.adaptive_prior_tau,
                c.adaptive_prior_beta
            );
            if training {
                self.train();
            } else {
                self.eval();
            }
        }
        self.adj(|s| {
            // The CE kernel scales dlogits only. Scale its three pointer VJPs once.
            launch!(s, "scale_pointer", blocks(m), dg, dm, dw, io.scale, m);
            s.reduce(dw, guard.g, m, 1);
            let dq = s.tmp.f(m * 64);
            let dk = s.tmp.f(m * 64);
            let dv = s.tmp.f(m * 64);
            let grad = CopyGrad {
                dg: dg.cast(),
                dm: dm.cast(),
                dq0: dq.cast(),
                dq1: at(dq, m * 32).cast(),
                dk0: dk.cast(),
                dk1: at(dk, m * 32).cast(),
                dv: dv.cast(),
            };
            s.emit_tagged("dual_copy_doc_bwd", move |dev, stream| unsafe {
                dev.moe.dual_copy_doc_bwd(stream, m as i32, doc, grad)
            });
            let partial = s.tmp.f(m * size);
            let sum = s.tmp.f(size);
            let dc = s.tmp.f(m * 4);
            let ds = s.tmp.f(m);
            launch!(
                s,
                "pointer_extra",
                2 * s.rt.batch * s.rt.seq.div_ceil(8),
                doc,
                grad,
                partial,
                dc,
                ds,
                m
            );
            s.reduce_into(partial, sum, m, size, 0);
            launch!(s, "pointer_pack", 1, src, sum, dst, ds);
            s.reduce(ds, dst[15], m, 1);
            s.reduce(dc, cb.g, m, 4);
            s.reduce(dg, gb.g, m, 1);
            s.linear_bwd(m, d, 1, h, gate, dg, dh, false, true);
            s.linear_bwd(m, d, 4, h, ctrl, dc, dh, false, true);
            let grad = s.cast(dv, m * 64, bf);
            s.linear_packed_bwd(m, d, 64, input, val, grad, dh, bf, false, true);
            let dr = s.tmp.f(m * 64);
            let dn = s.tmp.f(m * 64);
            for (x, w, norm, g) in [(qr, q, qn, dq), (kr, k, kn, dk)] {
                launch!(
                    s,
                    "copy_norm",
                    (2 * m).div_ceil(8),
                    x,
                    norm.w,
                    NIL,
                    g,
                    dr,
                    dn,
                    m
                );
                s.reduce(dn, norm.g, m, 64);
                let grad = s.cast(dr, m * 64, bf);
                s.linear_packed_bwd(m, d, 64, input, w, grad, dh, bf, false, true);
            }
        });
    }
}

struct Plan {
    gemms: BTreeSet<GemmShape>,
    reg: Registry,
    io: IO,
    sizes: [usize; 3],
    names: Vec<&'static str>,
    tapes: [Tape; 2],
}
impl Plan {
    #[cfg(test)]
    fn build(c: &KoraConfig, rt: ModelRuntimeConfig, bases: [P; 3]) -> ResultOf<Self> {
        Self::build_for_backend(c, rt, bases, false)
    }

    fn build_for_backend(
        c: &KoraConfig,
        rt: ModelRuntimeConfig,
        bases: [P; 3],
        direct_bf16_to_f32: bool,
    ) -> ResultOf<Self> {
        c.validate()?;
        if c.arch != KoraArch::Full
            || !c.no_sembank
            || c.top_k != 2
            || c.experts > 64
            || !matches!(c.head(), 32 | 64)
            || c.anchors().len() > 8
            || c.static_layers.is_empty()
            || c.bi == 0
            || c.tri == 0
            || c.mem == 0
            || !(1..=2).contains(&c.loop_passes)
            || c.loop_core != (c.loop_passes == 2)
        {
            return Err("expected Full Lean, top-2, HD32/64, one or two passes".into());
        }
        let shape = AttnShape::new(rt.batch, rt.seq, c.heads, c.kv)?;
        let max_index = (i32::MAX as usize - 262144) as u128;
        if [
            c.bi,
            c.tri,
            c.d,
            c.vocab,
            c.mem,
            c.expert_width,
            c.ff,
            c.shared,
        ]
        .iter()
        .any(|&v| v as u128 > max_index)
            || c.layer_ff_widths
                .as_ref()
                .is_some_and(|ws| ws.iter().any(|&w| w as u128 > max_index))
        {
            return Err("dimension exceeds HIP index range".into());
        }
        if rt.seq > c.context || rt.ce_chunk == 0 || !c.theta.is_finite() || c.theta <= 0. {
            return Err("invalid sequence, chunk size or RoPE base".into());
        }
        let m = rt.batch * rt.seq;
        let d = c.d;
        let n = m * d;
        let count = c.anchors().len();
        let (tiles, width) = moe_tile_geometry(m, c.experts);
        let max_width = (0..c.layers).map(|i| c.block_ff_width(i)).max().unwrap();
        for dims in [
            vec![m, 16, d],
            vec![m, max_width],
            vec![rt.ce_chunk.min(m), c.output_vocab],
            vec![tiles, d, c.expert_width],
            vec![tiles, width, d.max(c.expert_width)],
            vec![c.bi.max(c.tri), c.mem],
            vec![c.vocab, d],
            vec![max_width, d],
            vec![2, c.mem, d],
            vec![m, d + 2 * c.mem],
            vec![2, d, d],
            vec![c.vocab + 4 * (c.bi + c.tri)],
            vec![m, 256],
        ] {
            if dims
                .iter()
                .try_fold(1usize, |x, &y| x.checked_mul(y))
                .is_none_or(|v| v > i32::MAX as usize - 4096)
            {
                return Err("model exceeds 32-bit HIP kernel indexing".into());
            }
        }
        let mut p = Pool {
            base: bases[0],
            ..Default::default()
        };
        let reg = Registry::make(c, rt.use_bf16, &mut p);
        let mut act = Pool {
            base: bases[1],
            ..Default::default()
        };
        let io = IO {
            x: act.f(m),
            y: act.f(m),
            doc: act.f(m),
            pos: act.f(m),
            valid: act.f(m),
            scale: act.f(1),
            metrics: act.f(METRIC_WORDS * rt.batch),
            reg_ctrl: act.f(4),
            rng: act.f(2),
            keep: act.f(rt.batch),
            keep_ptr: act.f(m),
            mem: act.f(m * 2 * c.mem),
            dm: act.f(m * 2 * c.mem),
            rho: act.f(1),
            anchors: act.f(n * count),
            da: act.f(n * count),
            va: act.f(3 * m * c.kv * 64),
            dva: act.f(3 * m * c.kv * 64),
            ds: act.f(2 * n),
        };
        let dd = act.f(n);
        let dc = act.f(m * 3);
        let dz = act.f(n);
        // Saved interiors occupy a separate suffix of the activation slab.
        // The dry pass discovers the persistent prefix before binding that suffix.
        let mut b = Builder {
            c,
            rt,
            direct_bf16_to_f32,
            r: &reg,
            io,
            m,
            act,
            tmp: Pool {
                base: bases[2],
                ..Default::default()
            },
            save: Pool {
                base: NIL,
                ..Default::default()
            },
            shape,
            banks: vec![None; c.layers],
            names: vec![],
            ops: vec![],
            forward_override: None,
            rev: vec![],
            tapes: Default::default(),
            half: 0,
            gemms: BTreeSet::new(),
        };

        let banks = (0..c.layers)
            .filter(|&i| c.global_kv_owner(i) == Some(i))
            .count();
        // Account for streams, embedding keys, hazard probabilities and
        // first-visit banks. No rematerialized tensor may overlap this prefix.
        let mut prefix = act;
        for _ in 0..(1
            + c.effective_layers()
            + usize::from(c.loop_core)
            + 2 * usize::from(c.adaptive_loop))
        {
            prefix.f(2 * n);
        }
        prefix.f(m * 9);
        if c.adaptive_loop {
            prefix.f(m);
        }
        for _ in 0..banks {
            for _ in 0..2 {
                prefix.data(m * c.kv * 64, rt.use_bf16);
                prefix.f(m * c.kv * 64);
            }
        }
        b.save.base = act.base.wrapping_byte_add(prefix.used);
        let mut x = b.embed();
        b.flush(false);
        let (start, end) = c.loop_layer_range().unwrap_or((0, c.layers / 2));
        let mut first = NIL;
        let mut halt = NIL;
        let mut pending = None;
        for step in 0..c.effective_layers() {
            let repeated = c.loop_core && step >= end && step < end + (end - start);
            let i = if c.loop_core && step >= end {
                step - (end - start)
            } else {
                step
            };
            if step == end {
                b.half = 1;
                if c.loop_core {
                    first = x;
                    x = b.cue(x);
                }
            }
            if rt.grad_ckpt {
                b.save.used = 0;
            }
            let input = if repeated { x } else { b.prepare(i, x) };
            let mid = b.save.f(2 * n);
            let y = b.act.f(2 * n);
            let attn = b.branch(i, 0, input, pending.take(), repeated, dd, dc, dz);
            let ffn = b.branch(i, 1, mid, Some(attn), repeated, dd, dc, dz);
            // Only interior LoopCore transitions bypass prepare/cue/exits.
            // The layer output is persistent, so replay can omit this
            // terminal write and read the checkpoint in the next layer.
            if repeated && i + 1 < end && b.vector_gain(d) {
                pending = Some(ffn);
            } else {
                b.write_residual(ffn, y);
            }
            b.flush(rt.grad_ckpt);
            x = y;
            if repeated && i + 1 == end && c.adaptive_loop {
                let (mixed, h) = b.mix_exits(first, x);
                x = mixed;
                halt = h;
            }
        }

        if b.act.used != prefix.used {
            return Err("activation prefix size mismatch".into());
        }
        b.act.bytes(b.save.peak);
        b.finish(x, halt);
        for tape in &mut b.tapes {
            tape.b.reverse();
        }
        b.names.sort_unstable();
        b.names.dedup();
        let sizes = [p.peak, b.act.peak, b.tmp.peak];
        let gemms = b.gemms;
        let names = b.names;
        let tapes = b.tapes;
        Ok(Self {
            reg,
            io,
            sizes,
            gemms,
            names,
            tapes,
        })
    }
}

// Arena slices cannot be turned into owning HipBuffers. Use the public
// CORE_HIP source verbatim for the raw-address ABI and add the operations
// spanning multiple kernel families here.
pub(crate) const MODEL_HIP: &str = r#"
using U16 = unsigned short;
#ifdef __CUDACC__
using ModelF4 = F4;
#else
using ModelF4 = float __attribute__((ext_vector_type(4)));
#endif
DEV ModelF4 model_load4(const float*p){return *(const ModelF4*)p;}
DEV void model_store4(float*p,ModelF4 v,int add){
    if(add)v+=model_load4(p);
    *(ModelF4*)p=v;
}
DEV ModelF4 model_unpack_pair(unsigned a,unsigned b){
    return ModelF4{up(U16(a)),up(U16(a>>16)),up(U16(b)),up(U16(b>>16))};
}
DEV ModelF4 model_unpack4(const U16*p){
    uint2 v=*(const uint2*)p;
    return model_unpack_pair(v.x,v.y);
}
KERNEL void bf16_to_f32_scaled_add(const U16*src,float*dst,int n,int add){
    int i=IDX*4;
    if(i>=n)return;
    if(i+3<n && !((unsigned long long)src&7) && !((unsigned long long)dst&15)){
        model_store4(dst+i,model_unpack4(src+i),add);
    }else{
        for(int j=i;j<n&&j<i+4;j++)save(dst,j,up(src[j]),add);
    }
}
// Preserve the FP32 addition order while writing the shared dZ only once.
KERNEL void projection_dz(const B*gate,const B*q,const B*kv,float*dz,int n){
    int i=IDX*4;
    if(i+3<n){
        ModelF4 v=gate?model_unpack4(gate+i):model_load4(dz+i);
        v+=model_unpack4(q+i);
        if(kv)v+=model_unpack4(kv+i);
        model_store4(dz+i,v,0);
    }else for(;i<n;++i){
        float v=(gate?up(gate[i]):dz[i])+up(q[i]);
        dz[i]=kv?v+up(kv[i]):v;
    }
}
DEV int owner_start(const int*owners,int tiles,int expert){
    int lo=0;
    while(lo<tiles){
        int mid=(lo+tiles)/2;
        if(owners[mid]<expert)lo=mid+1;else tiles=mid;
    }
    return lo;
}
// The router sorts owners. Each block owns a disjoint span of one expert.
KERNEL void moe_reduce_dw_bf16_f32(const int*owners,const U16*dw_tiles,float*dw_bank,int tiles,int experts,int elems,int add){
    int span=(elems+2047)/2048,e=ROW/span,i=((ROW%span)*256+TX)*8;
    if(e>=experts||i>=elems)return;
    int first=owner_start(owners,tiles,e),last=owner_start(owners,tiles,e+1);
    if(add&&first==last)return;
    float*dst=dw_bank+e*elems;
    if(!(elems&7)&&aligned4(dw_tiles)&&aligned4(dst)){
        ModelF4 lo={},hi={};
        // Issue two independent loads, retaining the FP32 tile order.
        #pragma unroll 2
        for(int t=first;t<last;t++){
            uint4 v=*(const uint4*)(dw_tiles+t*elems+i);
            lo+=model_unpack_pair(v.x,v.y);
            hi+=model_unpack_pair(v.z,v.w);
        }
        model_store4(dst+i,lo,add);
        model_store4(dst+i+4,hi,add);
    }else{
        for(int j=i;j<elems&&j<i+8;j++){
            float v=0;
            for(int t=first;t<last;t++)v+=up(dw_tiles[t*elems+j]);
            save(dst,j,v,add);
        }
    }
}
// Each wave processes four rows. Fold the gain gradients in registers
// before emitting a single FP32 partial per channel and group.
template<int D,bool Back>
DEV void gain_rows(const float*x,const float*w,float*y,const float*g,float*dx,float*dw,int rows,int zc){
    int group=IDX/32,l=(TX&31)*4;
    if(group*4>=rows)return;
    constexpr int N=D/128;
    ModelF4 weight[N],grad[N]={};
    #pragma unroll
    for(int j=0;j<N;j++)weight[j]=model_load4(w+l+128*j)+float(zc);
    for(int r=group*4;r<rows&&r<group*4+4;r++){
        int i=r*D+l;
        ModelF4 v[N],b[N],sq={},dot={};
        #pragma unroll
        for(int j=0;j<N;j++){
            v[j]=model_load4(x+i+128*j);
            sq+=v[j]*v[j];
            if(Back){b[j]=model_load4(g+i+128*j);dot+=v[j]*b[j]*weight[j];}
        }
        float inv=rsqrtf(wave((sq.x+sq.y)+(sq.z+sq.w))/D+1e-5f);
        float q=Back?wave((dot.x+dot.y)+(dot.z+dot.w))*inv*inv/D:0.f;
        #pragma unroll
        for(int j=0;j<N;j++){
            if(Back){
                model_store4(dx+i+128*j,inv*(weight[j]*b[j]-q*v[j]),0);
                grad[j]+=b[j]*inv*v[j];
            }else model_store4(y+i+128*j,v[j]*inv*weight[j],0);
        }
    }
    if(Back){
        #pragma unroll
        for(int j=0;j<N;j++)model_store4(dw+group*D+l+128*j,grad[j],0);
    }
}
KERNEL void gain_vec(const float*x,const float*w,float*y,const float*g,float*dx,float*dw,int d,int rows,int zc){
    #define GAIN_ROWS(D) if(d==D){ \
        if(g)gain_rows<D,true>(x,w,y,g,dx,dw,rows,zc); \
        else gain_rows<D,false>(x,w,y,g,dx,dw,rows,zc); }
    GAIN_ROWS(256)
    GAIN_ROWS(512)
    GAIN_ROWS(768)
    #undef GAIN_ROWS
}
KERNEL void gain(const float*x,const float*w,float*y,const float*g,float*dx,float*dw,int d,int n,int zc){
    int a=ROW*d;float sq=0,dot=0;
    COL(c,d){float v=x[a+c];sq+=v*v;if(g)dot+=v*g[a+c]*(c<n?w[c]+zc:1.f);}
    float r=rsqrtf(sum(sq)/d+1e-5f),q=g?sum(dot)*r*r/d:0.f;
    COL(c,d){
        float v=x[a+c],s=c<n?w[c]+zc:1.f;
        if(!g)y[a+c]=v*r*s;
        else{dx[a+c]=r*(s*g[a+c]-q*v);if(c<n)dw[ROW*n+c]=g[a+c]*r*v;}
    }
}
KERNEL void transpose_small(const float*x,float*y,int n,int k,int back){
    int i=IDX;if(i>=n*k)return;int j=(i%k)*n+i/k;
    if(back)y[j]+=x[i];else y[i]=x[j];
}
KERNEL void anchor(const float*x,float*a,const float*da,float*dx,int d,int total,int k){
    int b=(ROW*total+k)*d; x+=ROW*2*d;
    float inv=1.f/radius(x,d),dot=0;
    if(!da){COL(c,d)a[b+c]=blend(x,c,d)*inv;return;}
    COL(c,d)dot+=a[b+c]*da[b+c];
    float q=sum(dot)/d;
    COL(c,d){float g=inv*(da[b+c]-q*a[b+c]);dx[ROW*2*d+c]+=.6f*g;dx[ROW*2*d+d+c]+=.4f*g;}
}
// Model widths are full 32- or 64-channel heads. Keep the token stride
// of the original anchor bank instead of copying each growing prefix.
KERNEL void depth_route_strided_fwd(const float*x,const float*anchors,const float*q,const float*id,float*y,float*saved,int m,int d,int k,int total){
    if(IDX/32>=m)return;
    if(d==512)route_forward<F4,true,4>(x,anchors,q,id,y,saved,512,k,total);
    else route_forward<F4,true>(x,anchors,q,id,y,saved,d,k,total);
}
// Four stripes per warp suffice through D=512, halving query-gradient LDS.
KERNEL void depth_route_strided_bwd_small(const float*x,const float*anchors,const float*q,const float*saved,float*ds,float*da,float*dq,float*did,int m,int d,int k,int total){
    route_backward<F4,4>(x,anchors,q,saved,ds,ds,da,dq,did,d,k,total,1,m);
}
KERNEL void depth_route_strided_bwd(const float*x,const float*anchors,const float*q,const float*saved,float*ds,float*da,float*dq,float*did,int m,int d,int k,int total){
    route_backward<F4,8>(x,anchors,q,saved,ds,ds,da,dq,did,d,k,total,1,m);
}
KERNEL void depth_route_strided_fwd_block(const float*x,const float*anchors,const float*q,const float*id,float*y,float*saved,int m,int d,int k,int total){
    route_forward<F4>(x,anchors,q,id,y,saved,d,k,total);
}
KERNEL void depth_route_strided_bwd_block(const float*x,const float*anchors,const float*q,const float*saved,float*ds,float*da,float*dq,float*did,int m,int d,int k,int total){
    route_backward<F4>(x,anchors,q,saved,ds,ds,da,dq,did,d,k,total,1);
}
DEV float random01(unsigned a){
    a^=a>>16;a*=0x7feb352du;a^=a>>15;a*=0x846ca68bu;a^=a>>16;
    return float(a>>8)*5.960464477539063e-8f;
}
KERNEL void masks(const unsigned*seed,float*keep,float*ptr,int b,int m,const float*engram,const float*pointer){
    int i=IDX;if(i>=m+b)return;
    const float*drop_rate_ptr=i<b?engram:pointer;
    float rate=drop_rate_ptr?*drop_rate_ptr:0.f;
    // Both consumers expect unscaled binary masks. Null rates select evaluation.
    float scale=1.f;
    if(rate>0.f)scale=random01(seed[0]^(seed[1]+unsigned(i)*0x9e3779b9u))>=rate;
    if(i<b)keep[i]=scale;else ptr[i-b]=scale;
}
KERNEL void advance(unsigned*seed){if(!TX)seed[0]+=0x61c88647u;}
KERNEL void embed_float(const int*ids,const int*rel,const float*emb,const float*a,const float*b,const float*keep,float*x,float*mem,int*keys,int m,int t,int d,int v,int bi,int tri,int sw,int bf){
    int r=ROW,id=ids[r];__shared__ int rows[8];
    if(TX<8){
        int p=rel[r]>=1&&r%t>=1?ids[r-1]:v;
        int u=rel[r]>=2&&r%t>=2?ids[r-2]:v;
        rows[TX]=hash_id(TX,u,p,id,bi,tri);
        keys[r*9+1+TX]=v+(TX>=4?4*bi:0)+rows[TX];
    }
    if(!TX)keys[r*9]=id;
    __syncthreads();
    COL(c,d){
        float z=emb[id*d+c],u=.05f*emb[id*d+(c+d/2)%d];
        x[r*2*d+c]=z+u;x[r*2*d+d+c]=z-u;
    }
    COL(c,8*sw){int j=c/sw;mem[r*8*sw+c]=keep[r/t]*(j<4?a:b)[rows[j]*sw+c%sw];}
}
// Original SkipHashEngram uses three bigrams and one skip bigram
// in table zero, then three trigrams and one skip bigram in table one.
KERNEL void embed_legacy(const int*ids,const int*rel,const void*emb,const void*a,const void*b,const float*keep,float*x,float*mem,int*keys,int t,int d,int v,int bi,int tri,int sw,int bf){
    int r=ROW,id=ids[r];__shared__ int rows[8];
    if(TX<8){
        unsigned p=rel[r]>=1?ids[r-1]:v,u=rel[r]>=2?ids[r-2]:v;
        int idx=hash_id(TX,u,TX==3?u:p,id,bi,tri);
        if(TX==4){
            unsigned z=modp(u^9157u);
            z=modp(mulp(z,1000003u)+modp(p+9176u));
            z=modp(mulp(z,1000003u)+modp(unsigned(id)+18352u));
            z=mulp(modp(z^(z>>16)),2000000089u);
            idx=int((z^(z>>13))%unsigned(tri));
        }
        rows[TX]=idx;keys[r*9+1+TX]=v+(TX>=4?4*bi:0)+idx;
    }
    if(!TX)keys[r*9]=id;
    __syncthreads();
    COL(c,d){
        float z=get(emb,id*d+c,bf),u=.05f*get(emb,id*d+(c+d/2)%d,bf);
        x[r*2*d+c]=z+u;x[r*2*d+d+c]=z-u;
    }
    COL(c,8*sw){int j=c/sw;mem[r*8*sw+c]=keep[r/t]*get(j<4?a:b,rows[j]*sw+c%sw,bf);}
}
KERNEL void legacy_gate(const float*x,const float*mem,const float*w,const float*b,const float*proj,float*gate,float*y,
    float*ds,float*dp,float*dw,float*db,float*dm,int d,int p){
    x+=ROW*2*d;mem+=ROW*p;proj+=ROW*d;float dot=0;
    if(!ds){
        COL(c,d)dot+=blend(x,c,d)*w[c];
        COL(c,p)dot+=mem[c]*w[d+c];
        float a=sig(sum(dot)+*b);if(!TX)gate[ROW]=a;
        COL(c,2*d)y[ROW*2*d+c]=x[c]+a*proj[c%d];
    }else{
        ds+=ROW*2*d;dw+=ROW*(d+p);float a=gate[ROW];
        COL(c,d){float g=ds[c]+ds[c+d];dot+=g*proj[c];dp[ROW*d+c]=a*g;}
        float g=sum(dot)*a*(1.f-a);if(!TX)db[ROW]=g;
        COL(c,d){dw[c]=g*blend(x,c,d);ds[c]+=.6f*g*w[c];ds[c+d]+=.4f*g*w[c];}
        COL(c,p){dw[d+c]=g*mem[c];dm[ROW*p+c]=g*w[d+c];}
    }
}
// Reuse the embedding VJP's disjoint lists. Only the head writes each bin.
KERNEL void hit_count(const int*keys,const int*first,const int*next,float*a,float*b,int m,int v,int bi){
    int i=IDX;if(i>=m*8)return;
    int r=i/8,j=1+i%8,id=keys[9*r+j];
    if(first[id]!=r)return;
    float*bin=id<v+4*bi?a+(id-v):b+(id-v-4*bi);
    float hits=*bin;
    for(;r>=0;r=next[9*r+j])hits+=1.f;
    *bin=hits;
}
KERNEL void squares(const float*x,float*y,int n){
    float z=0;for(unsigned long long i=IDX;i<unsigned(n);i+=262144ull)z+=x[i]*x[i];
    z=sum(z);if(!TX)y[ROW]=z;
}
KERNEL void table_scale(const float*x,float*y,int n,int m){
    float a=0,b=0;COL(i,1024){a+=x[i];b+=x[1024+i];}
    a=sum(a);b=sum(b);if(!TX)y[0]=.5f*(sqrtf(a/n+1e-8f)+sqrtf(b/m+1e-8f));
}
KERNEL void output_scale(const float*x,float*y,int d){
    float a=0;COL(i,1024)a+=x[i];a=sum(a);if(!TX)y[0]=sqrtf(a/d+1e-6f);
}
// A head occupies eight consecutive lanes. XOR never crosses that group.
DEV float head_sum(F4 x){
    float s=(x.x+x.y)+(x.z+x.w);
    #pragma unroll
    for(int k=4;k;k>>=1)s+=__shfl_xor(s,k,8);
    return s;
}
DEV F4 head_sigmoid(F4 x){return F4{sig(x.x),sig(x.y),sig(x.z),sig(x.w)};}
DEV F4 silu_grad(F4 dp,F4 p,F4 s,F4 b,float correction,float ir){
    return (dp-b*correction)*ir*s*(p*(F4{1.f,1.f,1.f,1.f}-s)+1.f);
}
// Transform a compact Q or the K half of [M,2*G*L]. Mini uses L=32.
// Zero padding follows normalization. Only global queries need rescaling.
// Projection storage follows the model dtype even for FP32 KDA state.
KERNEL void head_transform(const void*x,const float*w,const int*pos,void*y,const float*dy,void*dx,float*dw,
    int m,int h,int l,int kv,int recurrent,int zc,int bf,float theta){
    alignas(16) __shared__ float gain[64],partial[32][64];
    __shared__ float freq[16];
    if(TX<l)gain[TX]=w[TX]+zc;
    if(!recurrent&&TX<l/4)freq[TX]=powf(theta,-2.f*TX/l);
    __syncthreads();
    if(l==64){
        int lane=TX&7,group=TX>>3,j=4*lane;
        F4 gu=load4(gain+j),gv=load4(gain+j+32),du={},dv={};
        int first=dy?split_row(ROW,m*h,gridDim.x):ROW*32;
        int end=dy?split_row(ROW+1,m*h,gridDim.x):min(first+32,m*h);
        // Keep the entire warp active for shuffles in a short last tile.
        for(int tile=first+4*(TX>>5);tile<end;tile+=32){
            int r=tile+(group&3),token=r/h;
            bool live=r<end;
            int a=(r+kv*token*h)*64+j,base=r*64+j;
            F4 u=live?readv<F4>(x,a,MODEL_BF16):F4{};
            F4 v=live?readv<F4>(x,a+32,MODEL_BF16):F4{};
            float inv=rsqrtf(head_sum(u*u+v*v)/64+1e-5f);
            F4 p=u*inv*gu,q=v*inv*gv;
            F4 dp=dy&&live?load4(dy+base):F4{},dq=dy&&live?load4(dy+base+32):F4{};
            if(recurrent){
                F4 sp=head_sigmoid(p),sq=head_sigmoid(q),b=p*sp,c=q*sq;
                float len=sqrtf(head_sum(b*b+c*c)),ir=1.f/fmaxf(1e-6f,len);
                if(dy){
                    float dot=head_sum(dp*b+dq*c);
                    float correction=len>=1e-6f?dot*ir*ir:0.f;
                    dp=silu_grad(dp,p,sp,b,correction,ir);
                    dq=silu_grad(dq,q,sq,c,correction,ir);
                }else{p=b*ir;q=c*ir;}
            }else if(j<16&&live){
                float position=pos[token];
                #pragma unroll
                for(int i=0;i<4;i++){
                    float phi=position*freq[j+i],cs=cosf(phi),sn=sinf(phi);
                    if(dy){
                        float tmp=dp[i]*cs+dq[i]*sn;
                        dq[i]=dq[i]*cs-dp[i]*sn;dp[i]=tmp;
                    }else{
                        float tmp=p[i]*cs-q[i]*sn;
                        q[i]=q[i]*cs+p[i]*sn;p[i]=tmp;
                    }
                }
            }
            if(dy){
                float dot=head_sum(dp*gu*u+dq*gv*v)*inv*inv/64;
                if(live){
                    du+=dp*u*inv;dv+=dq*v*inv;
                    writev(dx,a,(dp*gu-u*dot)*inv,MODEL_BF16);
                    writev(dx,a+32,(dq*gv-v*dot)*inv,MODEL_BF16);
                }
            }else if(live){
                writev(y,base,p,bf);writev(y,base+32,q,bf);
            }
        }
        if(dy){
            store4(partial[group]+j,du);store4(partial[group]+j+32,dv);
            __syncthreads();
            if(TX<64){
                float g=0;
                #pragma unroll 4
                for(int i=0;i<32;i++)g+=partial[i][TX];
                dw[ROW*64+TX]=g;
            }
        }
        return;
    }
    // Mini uses scalar lanes and zero-pads the 32-channel head to 64.
    int lane=TX&31,warp=TX>>5;
    int j=lane%(l/2);bool live=lane<l/2;
    float gu=gain[j],gv=gain[j+l/2],du=0,dv=0;
    int first=dy?split_row(ROW,m*h,gridDim.x):ROW*8;
    int end=dy?split_row(ROW+1,m*h,gridDim.x):min(first+8,m*h);
    for(int r=first+warp;r<end;r+=8){
        int a=(r+kv*(r/h)*h)*l,base=r*64;
        float u=live?get(x,a+j,MODEL_BF16):0.f,v=live?get(x,a+j+l/2,MODEL_BF16):0.f;
        float inv=rsqrtf(wave(u*u+v*v)/l+1e-5f);
        float p=u*inv*gu,q=v*inv*gv;
        float dp=dy&&live?dy[base+j]:0.f,dq=dy&&live?dy[base+j+l/2]:0.f;
        if(recurrent){
            float sp=sig(p),sq=sig(q),b=p*sp,c=q*sq;
            float len=sqrtf(wave(b*b+c*c)),ir=1.f/fmaxf(1e-6f,len);
            if(dy){
                float dot=wave(dp*b+dq*c);
                float correction=len>=1e-6f?dot*ir*ir:0.f;
                dp=(dp-b*correction)*ir*sp*(1.f+p*(1.f-sp));
                dq=(dq-c*correction)*ir*sq*(1.f+q*(1.f-sq));
            }else{p=b*ir;q=c*ir;}
        }else{
            float phi=j<l/4?pos[r/h]*freq[j]:0.f;
            float scale=(!kv&&l==32)?1.4142135623730951f:1.f;
            float cs=cosf(phi)*scale,sn=sinf(phi)*scale;
            if(dy){float tmp=dp*cs+dq*sn;dq=dq*cs-dp*sn;dp=tmp;}
            else{float tmp=p*cs-q*sn;q=q*cs+p*sn;p=tmp;}
        }
        if(!dy){
            int off=base+(live?0:l);
            put(y,off+j,p,bf);put(y,off+j+l/2,q,bf);
        }else{
            float dot=wave(dp*gu*u+dq*gv*v)*inv*inv/l;
            if(live){
                du+=dp*u*inv;dv+=dq*v*inv;
                put(dx,a+j,(dp*gu-u*dot)*inv,MODEL_BF16);
                put(dx,a+j+l/2,(dq*gv-v*dot)*inv,MODEL_BF16);
            }
        }
    }
    if(dy){
        // Empty waves contribute zeros on a short final block.
        if(live){partial[warp][j]=du;partial[warp][j+l/2]=dv;}
        __syncthreads();
        if(TX<l){
            float g=0;
            #pragma unroll
            for(int i=0;i<8;i++)g+=partial[i][TX];
            dw[ROW*l+TX]=g;
        }
    }
}
KERNEL void values(void*x,float*v,int n,int k,int l,int back){
    // Both supported head sizes (32 and 64) are full four-channel groups.
    int i=IDX*4;if(i>=n)return;
    if(i%64>=l){if(!back)store4(v+i,F4{});return;}
    int j=i/64*l+i%64,a=(j/k)*2*k+k+j%k;
    if(!back)store4(v+i,MODEL_BF16?unpack4((B*)x+a):load4((float*)x+a));
    else if(MODEL_BF16)pack4((B*)x+a,load4(v+i));
    else store4((float*)x+a,load4(v+i));
}
KERNEL void forget(float*ra,const float*bias,float*rb,float*a,float*b,const float*da,const float*db,int n,int g,int l,int w,int back){
    int i=IDX;if(i>=n)return;
    int r=i/64,j=i%64,k=w==g?r:r*l+j;
    if(!back){
        a[i]=j<l?sig(ra[k]+bias[k%w]):0.f;
        if(!j)b[r]=2.f*sig(rb[r]-1.09861228866811f);
    }else{
        if(!j)rb[r]=db[r]*b[r]*(1.f-.5f*b[r]);
        if(w==g){
            if(!j){float z=0;for(int c=0;c<l;c++)z+=da[i+c];ra[r]=z*a[i]*(1.f-a[i]);}
        }else if(j<l)ra[k]=da[i]*a[i]*(1.f-a[i]);
    }
}
KERNEL void context_gate(const void*x,const void*gate,void*y,const void*dy,void*dx,void*dg,int rows,int l,int bf){
    if(l==64){gate64(x,gate,y,dy,dx,dg,rows,bf,MODEL_BF16,MODEL_BF16);return;}
    int r=IDX/32;if(r>=rows)return;
    float a=sig(get(gate,r,MODEL_BF16)),dot=0;
    for(int j=TX%32;j<64;j+=32){
        int i=r*64+j,k=r*l+j;
        if(!dy){if(j<l)put(y,k,a*get(x,i,bf),MODEL_BF16);}
        else{float v=j<l?get(dy,k,MODEL_BF16):0.f;put(dx,i,a*v,bf);dot+=v*get(x,i,bf);}
    }
    if(dy){dot=wave(dot);if(!(TX%32))put(dg,r,dot*a*(1.f-a),MODEL_BF16);}
}
KERNEL void relu_float(const float*x,const float*g,float*y,int n,float cap){
    int i=IDX;if(i>=n)return;float v=x[i],u=fmaxf(v,0.f);if(cap>0)u=fminf(u,cap);
    y[i]=g?(v>0&&(cap<=0||v<=cap)?2.f*v*g[i]:0.f):u*u;
}
// The packed route may contain padding. Its inverse maps only occupied
// rows, so the reverse copy has exactly one writer per destination.
template<bool Compact>
DEV void indexed_rows(const int*rows,const void*src,void*dst,int n,int m,int d,int bf,int back){
    int width=bf?8:4,i=IDX*width;
    if(i>=n)return;
    if(!(d&(width-1))&&aligned4(src)&&aligned4(dst)){
        int row=i/d,r=rows[row],j=IDX+(r-row)*(d>>(bf?3:2));
        int from=back?IDX:j,to=back?j:IDX;
        Pack p={};
        if(m<0||r<m)p=load16((const uint4*)src+from);
        if constexpr(Compact){
            // Preserve put(get(...)) canonicalization for BF16 NaNs.
            if(bf){
                #pragma unroll
                for(int c=0;c<8;c++)if((p.b[c]&0x7fff)>0x7f80)p.b[c]=0x7fc0;
            }
        }
        store16((uint4*)dst+to,p);
    }else for(int a=i;a<n&&a<i+width;a++){
        int row=a/d,r=rows[row],j=a+(r-row)*d;
        int from=back?a:j,to=back?j:a;
        if(Compact)put(dst,to,get(src,from,bf),bf);
        else if(bf)((B*)dst)[to]=m<0||r<m?((const B*)src)[from]:0;
        else ((float*)dst)[to]=m<0||r<m?((const float*)src)[from]:0.f;
    }
}
KERNEL void select_float(const int*owner,const float*w,float*y,int n,int rc){
    indexed_rows<false>(owner,w,y,n,-1,rc,0,0);
}
KERNEL void gather_rows(const int*rows,const void*x,void*y,int n,int m,int d,int bf){
    indexed_rows<false>(rows,x,y,n,m,d,bf,0);
}
KERNEL void compact(const int*inv,void*x,void*y,int n,int d,int bf,int back){
    indexed_rows<true>(inv,back?y:x,back?x:y,n,-1,d,bf,back);
}
KERNEL void combine(const float*p,const void*u,const void*shared,float*y,int n,int d,int bf,int packed){
    if(!(d&3)&&aligned4(u,bf)&&aligned4(shared,packed)&&aligned4(y)){
        int i=IDX*4;if(i>=n)return;
        int r=i/d*2,j=r*d+i%d;
        F4 z=p[r]*readv<F4>(u,j,bf)+p[r+1]*readv<F4>(u,j+d,bf);
        store4(y+i,readv<F4>(shared,i,packed)+2.f*z);
    }else{
        for(int i=IDX;i<n;i+=gridDim.x*256){
            int r=i/d*2,j=r*d+i%d;
            y[i]=get(shared,i,packed)+2.f*(p[r]*get(u,j,bf)+p[r+1]*get(u,j+d,bf));
        }
    }
}
template<class V> DEV void combine_row(const int*id,const int*inv,const float*p,const void*u,const float*dy,B*packed,void*du,float*dl,int d,int e,int bf,int row){
    int r=row*2,l=TX&31;
    constexpr int n=sizeof(V)/4;
    float a=0,b=0;
    for(int c=l*n;c<d;c+=32*n){
        V v=readv<V>(dy,row*d+c);
        if(bf)writev(packed,row*d+c,v,1);
        V g=v*2.f;
        a=madd(a,g,readv<V>(u,r*d+c,bf));
        b=madd(b,g,readv<V>(u,(r+1)*d+c,bf));
        writev(du,inv[r]*d+c,p[r]*g,bf);
        writev(du,inv[r+1]*d+c,p[r+1]*g,bf);
    }
    a=wave(a);b=wave(b);
    float dot=p[r]*a+p[r+1]*b;
    for(int j=l;j<e;j+=32)
        dl[row*e+j]=j==id[r]?p[r]*(a-dot):j==id[r+1]?p[r+1]*(b-dot):0.f;
}
KERNEL void combine_grad(const int*id,const int*inv,const float*p,const void*u,const float*dy,B*packed,void*du,float*dl,int m,int d,int e,int bf){
    int row=IDX/32;if(row>=m)return;
    if(!(d&3)&&aligned4(u,bf)&&aligned4(dy)&&(!bf||aligned4(packed,1))&&aligned4(du,bf))
        combine_row<F4>(id,inv,p,u,dy,packed,du,dl,d,e,bf,row);
    else combine_row<float>(id,inv,p,u,dy,packed,du,dl,d,e,bf,row);
}
KERNEL void combine_grad_block(const int*id,const int*inv,const float*p,const void*u,const float*dy,B*packed,void*du,float*dl,int m,int d,int e,int bf){
    int r=ROW*2;float a=0,b=0;
    COL(c,d){
        // The router needs FP32. The shared FFN GEMMs need BF16.
        float v=dy[ROW*d+c];
        if(bf)packed[ROW*d+c]=down(v);
        float g=v*2.f;
        a+=g*get(u,r*d+c,bf);b+=g*get(u,(r+1)*d+c,bf);
        put(du,inv[r]*d+c,p[r]*g,bf);put(du,inv[r+1]*d+c,p[r+1]*g,bf);
    }
    a=sum(a);b=sum(b);
    float dot=p[r]*a+p[r+1]*b;
    if(TX<e)dl[ROW*e+TX]=TX==id[r]?p[r]*(a-dot):TX==id[r+1]?p[r+1]*(b-dot):0.f;
}
KERNEL void gather_grad(const int*inv,const void*du,float*dx,int n,int d,int bf){
    int i=IDX*4;if(i>=n)return;
    int r=i/d*2,a=inv[r]*d+i%d,b=inv[r+1]*d+i%d;
    F4 x=bf?unpack4((const B*)du+a):load4((const float*)du+a);
    F4 y=bf?unpack4((const B*)du+b):load4((const float*)du+b);
    store4(dx+i,load4(dx+i)+(x+y));
}
KERNEL void halt(const float*x,const float*y,const float*w,const float*gate,const float*b,float*h,float*out,int d){
    int i=ROW*2*d;x+=i;float inv=1.f/radius(x,d),v=0;
    COL(c,d)v+=blend(x,c,d)*inv*w[c]*gate[c];
    float a=sig(sum(v)+b[0]);if(!TX)h[ROW]=a;
    a=fminf(.9999999403953552f,fmaxf(1.17549435e-38f,a));
    COL(c,2*d)out[i+c]=a*x[c]+(1.f-a)*y[i+c];
}
KERNEL void halt_grad(const float*x,const float*y,const float*w,const float*gate,const float*h,float*ds,float*skip,
    float*dw,float*db,float*dn,const float*valid,const float*scale,int d,float beta,float tau){
    int i=ROW*2*d;x+=i;y+=i;ds+=i;skip+=i;
    float r=1.f/radius(x,d),dot=0,a=fminf(.9999999403953552f,fmaxf(1.17549435e-38f,h[ROW]));
    COL(c,2*d)dot+=ds[c]*(x[c]-y[c]);
    float g=(sum(dot)+beta*valid[ROW]*scale[0]*(logf(a)-log1pf(-a)+logf(tau)))*a*(1.f-a);
    if(a!=h[ROW])g=0;
    if(!TX)db[ROW]=g;
    dot=0;COL(c,d)dot+=gate[c]*w[c]*blend(x,c,d);
    dot=sum(dot)*r*r/d;
    COL(c,d){
        float z=blend(x,c,d),b=g*r*(gate[c]*w[c]-z*dot);
        dw[ROW*d+c]=g*z*r*w[c];dn[ROW*d+c]=g*z*r*gate[c];
        skip[c]=a*ds[c]+.6f*b;skip[c+d]=a*ds[c+d]+.4f*b;
        ds[c]*=1.f-a;ds[c+d]*=1.f-a;
    }
}
KERNEL void metrics(const float*mix,const float*base,const float*z,const float*h,const float*valid,float*out,int m,int passes,float tau,float beta){
    float a=0,b=0,c=0,d=0,kl=0;
    out+=5*ROW;
    COL(j,m){
        int i=ROW*m+j;
        a+=mix[i];b+=base[i];c+=z[i];
        if(h){
            float p=fminf(.9999999403953552f,fmaxf(1.17549435e-38f,h[i])),q=1.f-p;
            kl+=valid[i]*(p*logf(p)+q*logf(q)+(log1pf(tau)-q*logf(tau)));
            d+=valid[i]*(2.f-p);
        }else d+=valid[i]*passes;
    }
    a=sum(a);b=sum(b);c=sum(c);d=sum(d);kl=sum(kl);
    if(!TX){out[0]=a;out[1]=b;out[2]=c;out[3]=d;out[4]=beta*fmaxf(0.f,kl);}
}
KERNEL void scale_pointer(float*a,float*b,float*c,const float*scale,int m){
    int i=IDX;if(i<m){a[i]*=*scale;b[i]*=*scale;c[i]*=*scale;}
}


KERNEL void copy_norm(const float*x,const float*w,float*y,const float*g,float*dx,float*dw,int m){
    int r=IDX/32,l=TX%32;if(r>=2*m)return;
    int a=IDX,b=r%2*32+l,j=(r%2*m+r/2)*32+l;
    float v=x[a],inv=rsqrtf(wave(v*v)/32.f+1e-5f);
    if(!g)y[j]=v*inv*w[b];
    else{
        float q=g[j]*w[b];
        dx[a]=inv*(q-v*wave(v*q)*inv*inv/32.f);dw[a]=v*inv*g[j];
    }
}
KERNEL void control(const float*pre,const float*raw,const float*gb,const float*cb,const float*self,float*ctrl,int m){
    int i=IDX;if(i>=m)return;
    ctrl+=6*i;ctrl[0]=pre[i]+gb[0];ctrl[1]=raw[4*i]+cb[0];
    for(int j=1;j<=3;j++)ctrl[j+1]=2.f*tanhf(raw[4*i+j]+cb[j]);
    ctrl[5]=2.f*tanhf(self[0]);
}
// Match CopyWeights, CopyDoc, CopyGrad and the two 82-float records
// written by dual_copy_doc_bwd. Keep per-token parameter partials separate
// from the Q/K/V derivatives owned by that kernel.
struct CW{
    float scale[2],beta1[2],beta2[2],credit[2],trust[2],sharp[2],cmp[3];
    float gate[64],peak,ver[64],agr[32],vg[2],vm[2],va;
};
struct CS{
    float ctx[32],dc[32],l0,count,peak,den,hits,rs,mass,inv,phi,pi;
    float dpeak,dsharp,dlift,dm,dphi,dot,ties,corr;
};
struct CD{
    const float *q0,*k0,*q1,*k1,*v,*ctrl,*valid,*keep;
    const int *x,*y,*doc;const CW*w;const CS*st;float*gate,*mass,*enabled;
    int t,bos,missing;
};
struct CG{const float*dg,*dm;float*dq0,*dk0,*dq1,*dk1,*dv;};
struct Params{float*p[16];};
static_assert(sizeof(CS)==82*4&&sizeof(CW)==181*4,"copy ABI");
DEV float clipv(float u,float a,float b){return fminf(b,fmaxf(a,u));}
KERNEL void pointer_pack(Params src,CW*w,Params dst,const float*back){
    int j=TX;if(j>=181)return;
    const int offsets[]={0,2,4,6,7,8,9,10,12,15,80,144,176,178,180};
    int k=14;while(j<offsets[k])--k;
    int c=j-offsets[k];float*flat=(float*)w;
    if(!src.p[k]){if(!back)flat[j]=0.f;return;}
    float v=src.p[k][c];
    if(!back)flat[j]=k?v:expf(clipv(v,logf(.125f),logf(4.f)))*.1767766952966369f;
    else if(k||(v>=logf(.125f)&&v<=logf(4.f)))dst.p[k][c]+=flat[j];
}
// Match the witness forward kernel in both precision modes.
DEV float copy_exp(float x){return __builtin_amdgcn_exp2f(x*1.4426950408889634f);}
DEV float distance_log(int d){return __logf(1.f+float(d));}
DEV float score_grad(const CS&a,float dot,bool hit,float z){
    float prob=copy_exp(z-a.peak)/a.den;
    float v=dot+(hit?a.dm:0.f);
    float tie=fabsf(z-a.peak)<=2e-7f*(1.f+fabsf(a.peak))?1.f/a.ties:0.f;
    float u=prob*(v-a.dot);
    if(fabsf(a.peak)<=1e4f)u+=a.dpeak*tie;
    if(1.f/a.den>=1e-6f)u+=a.dsharp*(tie-prob);
    return u;
}
DEV float sharpness(const CS&a){return a.count?logf(fmaxf(1.f/a.den,1e-6f)):0.f;}
DEV float height(const CS&a){return clipv(a.peak,-1e4f,1e4f);}
DEV float trust_lift(const CS&a){return clipv(log1pf(a.rs)-log1pf(a.hits),-3.f,3.f);}
DEV float gate_term(const CW&w,const CS&a,int h){return w.peak*height(a)+w.trust[h]*trust_lift(a)+w.vg[h]*a.phi;}

// Match the copy kernel's XOR(16,8,4,2,1) FP32 tree locally in each
// lane. Contracting a product into a sum can change the peak tie mask.
template<int Step>
DEV ModelF4 pointer_part(const float*a,const float*b,int c=0){
#ifndef __CUDACC__
    #pragma clang fp contract(off)
#endif
    if constexpr(Step==32){
#ifdef __CUDACC__
        // The padded rows have only scalar alignment. Round before adding
        // so copy and pointer gradients agree on exact peak ties.
        return {__fmul_rn(a[c],b[c]),__fmul_rn(a[c+1],b[c+1]),
                __fmul_rn(a[c+2],b[c+2]),__fmul_rn(a[c+3],b[c+3])};
#else
        ModelF4 x,y;
        __builtin_memcpy(&x,a+c,sizeof(x));
        __builtin_memcpy(&y,b+c,sizeof(y));
        return x*y;
#endif
    }else return pointer_part<Step*2>(a,b,c)+pointer_part<Step*2>(a,b,c+Step);
}
DEV float pointer_dot(const float*a,const float*b){
    // Keep only half a dot live at once. These compiler barriers prevent
    // hoisting the next LDS reads and emit no hardware instructions.
    ModelF4 even=pointer_part<8>(a,b,0);
#ifndef __CUDACC__
    asm volatile("" : "+v"(even) : : "memory");
#endif
    ModelF4 v=even+pointer_part<8>(a,b,4);
#ifndef __CUDACC__
    asm volatile("" : "+v"(v) : : "memory");
#endif
    return (v.x+v.z)+(v.y+v.w);
}
// Share neighboring queries instead of staging a second copy per wave.
// Each lane owns source s, with K[s-1], V[s] and both diagonal neighbors.
struct alignas(16) PointerTile {
    float q[10][33],dc[9][33],k[34][33],v[33][33];
    int x[36],doc[36];
    DEV void stage(const CD&p,const float*keys,int h,int lo,int start,int end){
        // [lo-3,lo+32] includes the older bigram and successor token.
        if(TX<36){
            int s=lo+TX-3;
            bool valid=s>=start&&s<end;
            x[TX]=valid?p.x[s]:p.missing;
            doc[TX]=valid?p.doc[s]:0;
        }
        int col=(TX%8)*4,r=TX/8;
        // Only global rows are 16-byte aligned. LDS rows have stride 33.
        int s=min(max(lo+r,start+1),end-1);
        load(k[r+1],keys+32*(s-1),col);
        load(v[r],p.v+64*s+32*h,col);
        if(TX<16){
            int edge=r?33:0;
            s=min(max(lo+edge-1,start+1),end-1);
            load(k[edge],keys+32*(s-1),col);
            if(r)load(v[32],p.v+64*s+32*h,col);
        }
    }
    DEV void load(float*dst,const float*src,int col){
        float4 vec=*(const float4*)(src+col);
#ifdef __CUDACC__
        dst[col]=vec.x; dst[col+1]=vec.y; dst[col+2]=vec.z; dst[col+3]=vec.w;
#else
        __builtin_memcpy(dst+col,&vec,sizeof(vec));
#endif
    }
};
static_assert(sizeof(PointerTile)<=12*1024,"pointer LDS budget");
KERNEL void pointer_extra(CD p,CG g,CW*partials,float*dc,float*ds,int m){
    __shared__ PointerTile tile;
    const int group=ROW/2,h=ROW%2,l=TX%32,c=h*32+l,groups=(p.t+7)/8;
    const int start=(group/groups)*p.t,end=min(start+p.t,m);
    const int first=start+8*(group%groups),last=min(first+7,end-1);
    const int wave_id=__builtin_amdgcn_readfirstlane(TX/32),row=first+wave_id,i=min(row,last);
    const int min_q_doc=p.doc[first],doc_i=p.doc[i],x_i=p.x[i],target=p.y[i];
    const int prev=max(i-1,start),next=min(i+1,end-1);
    const int prev_x=p.x[prev],next_x=p.x[next];
    const bool has_next=next!=i&&p.doc[next]==doc_i&&next_x!=p.bos;
    const float*keys=h?p.k1:p.k0;
    const float*queries=h?p.q1:p.q0;
    const CS&a=p.st[2*i+h];
    const CW&w=*p.w;
    const float q=queries[i*32+l],bias=p.ctrl[6*i+2+h],diag=p.ctrl[6*i+4+h];
    tile.q[wave_id+1][l]=q;
    tile.dc[wave_id][l]=a.dc[l];
    if(!wave_id)tile.q[0][l]=queries[32*prev+l];
    if(wave_id==7){
        tile.q[9][l]=queries[32*next+l];
        tile.dc[8][l]=p.st[2*next+h].dc[l];
    }
    const bool active=row<=last&&x_i!=p.bos&&i>start&&a.count!=0.f;
    float sc=0,b1=0,b2=0,credit=0,rec=0,self=0;
    // One writer per wave avoids an LDS atomic for the block vote.
    __shared__ int live[8];
    if(!l)live[wave_id]=active;
    __syncthreads();
    int any_live=0;
    #pragma unroll
    for(int j=0;j<8;j++)any_live|=live[j];
    for(int hi=any_live?last:start;hi>start;hi-=32){
        int lo=hi-31;
        tile.stage(p,keys,h,lo,start,end);
        __syncthreads();
        // As in scan_keys, lo-2 is the last lagged key of the next tile.
        const bool done=tile.doc[1]<min_q_doc;
        int s=lo+l,j=l+3;
        int tile_wave=wave_id;
#ifndef __CUDACC__
        // Keep LDS dot-product addresses local to this iteration. Hoisting
        // them across the loop spills scalar registers on gfx1100.
        asm volatile("" : "+s"(tile_wave));
#endif
        int token=tile.x[j],prior=tile.x[j-1];
        if(active&&s>start&&s<=i&&tile.doc[j]==doc_i&&tile.doc[j-1]==doc_i&&
           token!=p.bos&&token!=p.missing&&prior!=p.missing){
            bool one=x_i==prior&&prior!=p.bos;
            bool match=one&&tile.doc[j-2]==doc_i&&tile.x[j-2]!=p.missing;
            bool two=match&&prev_x==tile.x[j-2];
            float dot=pointer_dot(tile.q[tile_wave+1],tile.k[l+1])*w.scale[h],raw=dot;
            if(one)raw+=w.beta1[h];
            if(two)raw+=w.beta2[h];
            float distance=distance_log(i-s);
            raw=raw+bias*distance+(i==s?diag:0.f);
            float prob=copy_exp(raw-a.l0),cr=0;
            if(match){
                float ratio=0;
                if(prev_x!=p.bos){
                    const CS&before=p.st[2*prev+h];
                    float z=pointer_dot(tile.q[tile_wave],tile.k[l])*w.scale[h];
                    if(two){
                        z+=w.beta1[h];
                        if(s>=start+3&&tile.doc[j-3]==doc_i&&tile.x[j-3]!=p.missing&&p.x[i-2]==tile.x[j-3])
                            z+=w.beta2[h];
                    }
                    z=z+p.ctrl[6*prev+2+h]*distance+(i==s?p.ctrl[6*prev+4+h]:0.f);
                    ratio=copy_exp(z-before.l0)*before.count;
                }
                cr=fminf(3.f,log1pf(ratio)-.6931471805599453f);
            }
            float final=score_grad(a,pointer_dot(tile.dc[tile_wave],tile.v[l]),token==target,raw+w.credit[h]*cr);
            float extra=0;
            if(has_next&&next_x==token&&tile.doc[j+1]==doc_i&&tile.x[j+1]!=p.bos&&tile.x[j+1]!=p.missing){
                const CS&after=p.st[2*next+h];
                float ratio=a.count*prob,crn=log1pf(ratio)-.6931471805599453f;
                float dr=fabsf(log1pf(after.rs)-log1pf(after.hits))<=3.f?after.dlift/(1.f+after.rs):0.f;
                if(crn<=3.f){
                    float z=pointer_dot(tile.q[tile_wave+2],tile.k[l+2])*w.scale[h]+w.beta1[h];
                    if(x_i==prior)z+=w.beta2[h];
                    z=z+p.ctrl[6*next+2+h]*distance+(i==s?p.ctrl[6*next+4+h]:0.f);
                    float dv=pointer_dot(tile.dc[tile_wave+1],tile.v[l+1]);
                    dr+=score_grad(after,dv,tile.x[j+1]==p.y[next],z+w.credit[h]*crn)*w.credit[h]/(1.f+ratio);
                }
                extra=a.count*dr;
            }
            float adj=final+prob*(extra-a.corr);
            sc+=adj*dot;credit+=final*cr;rec+=adj*distance;
            if(one)b1+=adj;
            if(two)b2+=adj;
            if(i==s)self+=adj;
        }
        __syncthreads();
        if(done)break;
    }
    if(row>last)return;
    sc=wave(sc);b1=wave(b1);b2=wave(b2);
    credit=wave(credit);rec=wave(rec);self=wave(self);
    const CS&b=p.st[2*i+1-h];CW&u=partials[i];
    float dg=g.dg[i],dm=g.dm[i];
    float cmp=a.pi*b.pi*(dm*(a.mass-b.mass)+dg*(gate_term(w,a,h)-gate_term(w,b,1-h)));
    float hat=a.ctx[l]*a.inv;
    u.gate[c]=dg*a.ctx[l];u.ver[c]=a.dphi*q*hat;
    float agreement=hat*b.ctx[l]*b.inv*.1767766952966369f;
    if(!h)u.agr[l]=dg*w.va*agreement;
    float psi=wave(agreement*w.agr[l]);
    if(!l){
        u.scale[h]=sc;u.beta1[h]=b1;u.beta2[h]=b2;u.credit[h]=credit;
        u.trust[h]=dg*a.pi*trust_lift(a);u.sharp[h]=dg*sharpness(a);
        u.vg[h]=dg*a.pi*a.phi;u.vm[h]=cmp*a.phi;
        float r=p.ctrl[6*i+2+h],t=p.ctrl[6*i+4+h];
        dc[i*4+1+h]=rec*(2.f-.5f*r*r);
        if(h)ds[i]=self*(2.f-.5f*t*t);
        else{
            dc[i*4+3]=self*(2.f-.5f*t*t);dc[i*4]=cmp;
            u.cmp[0]=cmp*(height(a)-height(b));u.cmp[1]=cmp*(sharpness(a)-sharpness(b));
            u.cmp[2]=cmp*(trust_lift(a)-trust_lift(b));u.va=dg*psi;
            u.peak=dg*(a.pi*height(a)+b.pi*height(b));
        }
    }
}
"#;

// Counts accumulate across microbatches. The optimizer clears them after
// updating its EMA of (load / mean - 1), so invert that transform on fallback.
fn router_layer_stats(loads: &mut [f32], relative_ema: bool) -> ResultOf<(f64, usize)> {
    for value in loads.iter_mut() {
        if relative_ema {
            *value += 1.;
        }
        if !value.is_finite() || *value < 0. {
            return Err("invalid MoE router load".into());
        }
    }
    let total: f64 = loads.iter().map(|&x| x as f64).sum();
    if total == 0. {
        return Ok((0., loads.len()));
    }
    loads.sort_unstable_by(f32::total_cmp);
    let e = loads.len() as f64;
    let starved = loads
        .iter()
        .filter(|&&x| (x as f64) * e < 0.25 * total)
        .count();
    let weighted: f64 = loads
        .iter()
        .enumerate()
        .map(|(i, &x)| (2. * i as f64 + 1. - e) * x as f64)
        .sum();
    Ok((weighted / (e * total), starved))
}

fn regularization(anchor: f32, engram: f32, pointer: f32) -> ResultOf<[f32; 4]> {
    if !anchor.is_finite()
        || anchor < 0.
        || !(0.0..1.0).contains(&engram)
        || !(0.0..1.0).contains(&pointer)
    {
        return Err("expected a finite nonnegative base anchor and dropout rates in [0, 1)".into());
    }
    Ok([anchor, engram, pointer, 0.])
}

const METRIC_WORDS: usize = 5;
type Telemetry = [f32; METRIC_WORDS];

pub struct KoraHipModel {
    reg_ctrl_host: [f32; 4],
    eval_stream: HipStream,
    graphs: Option<[HipGraphExec; 4]>,
    window: Option<HipBuffer<u32>>,
    plan: Plan,
    dev: Device,
    cfg: KoraConfig,
    rt: ModelRuntimeConfig,
    param_arena: GpuArena,
    act_arena: GpuArena,
    scratch_arena: GpuArena,
}

impl KoraHipModel {
    pub fn new(
        cfg: KoraConfig,
        rt: ModelRuntimeConfig,
        hip: Arc<HipRuntime>,
        hiprtc: &HiprtcCompiler,
        blas: Arc<RocblasHandle>,
        stream: &HipStream,
        arch: &str,
        seed: u64,
    ) -> ResultOf<Self> {
        let direct = blas.supports_direct_bf16_to_f32_gemm();
        let sizes = Plan::build_for_backend(&cfg, rt, [NIL; 3], direct)?.sizes;
        let mut param_arena = GpuArena::new(&hip, sizes[0])?;
        let mut act_arena = GpuArena::new(&hip, sizes[1])?;
        let mut scratch_arena = GpuArena::new(&hip, sizes[2])?;
        let bases = [
            param_arena.alloc_bytes(sizes[0])?.ptr,
            act_arena.alloc_bytes(sizes[1])?.ptr,
            scratch_arena.alloc_bytes(sizes[2])?.ptr,
        ];
        let plan = Plan::build_for_backend(&cfg, rt, bases, direct)?;
        if sizes != plan.sizes {
            return Err("device plan changed while binding addresses".into());
        }
        let core = Arc::new(CoreKernels::compile(&hip, hiprtc, arch)?);
        let attn = Arc::new(AttnKernels::compile(&hip, hiprtc, arch)?);
        let moe = Arc::new(MoeCeOptimKernels::new(&hip, hiprtc, arch)?);
        let target = format!("--offload-arch={arch}");
        let code = hiprtc.compile_cached(
            Path::new(".hip_cache"),
            "lean_model.hip",
            &[
                CORE_HIP,
                if rt.use_bf16 {
                    "\n#define MODEL_BF16 1\n"
                } else {
                    "\n#define MODEL_BF16 0\n"
                },
                MODEL_HIP,
            ]
            .concat(),
            &[&target, "-O3", "-std=c++17"],
        )?;
        let module = hip.load_module_data(&code)?;
        let mut funcs = HashMap::new();
        for &name in plan.names.iter().chain(["f32_to_bf16"].iter()) {
            funcs.insert(name, module.function(name)?);
        }
        let eval_stream = hip.create_stream()?;
        let dev = Device {
            hip,
            blas,
            core,
            attn,
            moe,
            funcs,
            _module: module,
        };
        let mut model = Self {
            reg_ctrl_host: [0.08, cfg.dropout, cfg.pointer_dropout, 0.],
            eval_stream,
            graphs: None,
            window: None,
            dev,
            cfg,
            rt,
            plan,
            param_arena,
            act_arena,
            scratch_arena,
        };
        model.bind(stream)?;
        stream.synchronize()?;
        model.tune_unique_gemms(stream, [bases[2], bases[1]])?;
        let mut rng = Random(seed);
        for (p, &init) in model.plan.reg.entries.iter().zip(&model.plan.reg.init) {
            let data = rng.values(p, init, &model.cfg);
            model.upload(p.fp32_ptr, &data)?;
        }
        let zeros = vec![0f32; model.cfg.experts];
        for (r, &ema) in model.plan.reg.bias.iter().zip(&model.plan.reg.ema) {
            model.upload(r.bias_ptr, &zeros)?;
            model.upload(ema, &zeros)?;
        }
        model.upload(model.plan.io.reg_ctrl, &model.reg_ctrl_host)?;
        model.upload(model.plan.io.rng, &[seed])?;
        model.sync_all_bf16_weights(stream)?;
        model.zero_grads(stream)?;
        stream.synchronize()?;
        Ok(model)
    }
    fn tune_unique_gemms(&self, stream: &HipStream, bases: [P; 2]) -> ResultOf {
        let sizes = [self.plan.sizes[2], self.plan.sizes[1]];
        let blas = &self.dev.blas;
        let hip = &self.dev.hip;
        let ty = Type::Bf16;
        let mut cleared = [0; 2];
        for &shape in &self.plan.gemms {
            let GemmShape {
                batches,
                m,
                n,
                k,
                ta,
                tb,
            } = shape;
            let (m, n, k) = (m as i32, n as i32, k as i32);
            let batches = batches.map(|t| t as i32);
            if !blas.needs_bf16_tuning(batches, m, n, k, ta, tb) {
                continue;
            }
            let Some(([a, b, y], used)) = shape.buffers(bases, sizes) else {
                // A custom configuration can still use the standard solution.
                continue;
            };
            // Cold start only. Zero inputs and beta=0 keep all three slices
            // zero across shapes. IO and parameter uploads follow this pass.
            unsafe {
                for j in 0..2 {
                    if used[j] > cleared[j] {
                        hip.memset_async_raw(
                            bases[j].wrapping_byte_add(cleared[j]),
                            0,
                            used[j] - cleared[j],
                            stream.raw(),
                        )?;
                        cleared[j] = used[j];
                    }
                }
                if let Some(t) = batches {
                    let (sa, sb, sy) = ((m * k) as i64, (k * n) as i64, (m * n) as i64);
                    blas.tune_gemm_strided_batched_row_major_ex(
                        hip, stream, t, m, n, k, ta, tb, 1., a, ty, sa, b, ty, sb, 0., y, ty, sy,
                        y, ty, sy,
                    )?;
                } else {
                    blas.tune_gemm_row_major_ex(
                        hip, stream, m, n, k, ta, tb, 1., a, ty, b, ty, 0., y, ty, y, ty,
                    )?;
                }
            }
        }
        Ok(())
    }
    fn bind(&self, s: &HipStream) -> ResultOf {
        self.dev.blas.set_stream(s)?;
        self.dev.blas.set_pointer_mode(RocblasPointerMode::Host)
    }
    fn upload<T: Copy>(&self, p: P, data: &[T]) -> ResultOf {
        unsafe {
            self.dev.hip.memcpy_raw(
                p,
                data.as_ptr().cast(),
                std::mem::size_of_val(data),
                HipMemcpyKind::HostToDevice,
            )
        }
    }
    /// Stage the next step's controls. The caller supplies the execution
    /// stream at batch submission, so enqueue the upload there, outside capture.
    /// Repeated setters before submission only transfer the last settings.
    pub fn set_step_regularization(
        &mut self,
        base_anchor: f32,
        engram_drop: f32,
        ptr_drop: f32,
    ) -> ResultOf {
        self.reg_ctrl_host = regularization(base_anchor, engram_drop, ptr_drop)?;
        Ok(())
    }

    fn upload_regularization(&self, stream: &HipStream) -> ResultOf {
        // Each submission drains this stream before releasing the model borrow.
        unsafe {
            self.dev.hip.memcpy_async_raw(
                self.plan.io.reg_ctrl,
                self.reg_ctrl_host.as_ptr().cast(),
                size_of::<[f32; 4]>(),
                HipMemcpyKind::HostToDevice,
                stream.raw(),
            )
        }
    }

    pub fn config(&self) -> &KoraConfig {
        &self.cfg
    }
    pub fn runtime_config(&self) -> &ModelRuntimeConfig {
        &self.rt
    }
    pub fn core_kernels(&self) -> &Arc<CoreKernels> {
        &self.dev.core
    }
    pub fn attn_kernels(&self) -> &Arc<AttnKernels> {
        &self.dev.attn
    }
    pub fn moe_ce_optim_kernels(&self) -> &Arc<MoeCeOptimKernels> {
        &self.dev.moe
    }
    pub fn param_entries(&self) -> &[ParamEntry] {
        &self.plan.reg.entries
    }
    pub fn moe_bias_entries(&self) -> &[MoeRouterBiasEntry] {
        &self.plan.reg.bias
    }
    /// Read live counts before the optimizer step, or relative-load EMAs
    /// after it. Synchronize external optimizer writes before sampling.
    pub fn read_moe_router_stats(&self) -> ResultOf<(f32, usize, usize)> {
        let routers = self.moe_bias_entries();
        let mut loads = vec![0f32; self.cfg.experts];
        let mut gini = 0.;
        let mut starved = 0;
        let mut experts = 0;
        for r in routers {
            let read = |ptr: P, dst: &mut [f32]| unsafe {
                self.dev.hip.memcpy_raw(
                    dst.as_mut_ptr().cast(),
                    ptr,
                    std::mem::size_of_val(dst),
                    HipMemcpyKind::DeviceToHost,
                )
            };
            let layer = &mut loads[..r.experts];
            read(r.counts_ptr, layer)?;
            let fallback = layer.iter().all(|&x| x == 0.);
            if fallback {
                read(r.ema_ptr, layer)?;
            }
            let (g, n) = router_layer_stats(layer, fallback)?;
            gini += g;
            starved += n;
            experts += r.experts;
        }
        Ok((
            (gini / routers.len().max(1) as f64) as f32,
            starved,
            experts,
        ))
    }

    pub fn total_vram_bytes(&self) -> usize {
        self.param_arena.capacity()
            + self.act_arena.capacity()
            + self.scratch_arena.capacity()
            + self.window.as_ref().map_or(0, HipBuffer::nbytes)
    }
    pub fn sync_all_bf16_weights(&self, stream: &HipStream) -> ResultOf {
        for e in self.param_entries() {
            if !e.bf16_ptr.is_null() {
                let n = e.numel as i32;
                let mut ptrs = [
                    std::ptr::from_ref(&e.fp32_ptr).cast_mut().cast(),
                    std::ptr::from_ref(&e.bf16_ptr).cast_mut().cast(),
                    std::ptr::from_ref(&n).cast_mut().cast(),
                ];
                unsafe {
                    self.dev.funcs["f32_to_bf16"].launch(
                        [e.numel.div_ceil(2048) as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        stream,
                        &mut ptrs,
                    )
                }?;
            }
        }
        Ok(())
    }
    pub fn zero_grads(&mut self, stream: &HipStream) -> ResultOf {
        let zero = |p, n| unsafe { self.dev.hip.memset_async_raw(p, 0, n * 4, stream.raw()) };
        for e in self.param_entries() {
            zero(e.grad_ptr, e.numel)?;
            if !e.engram_hits_ptr.is_null() {
                zero(e.engram_hits_ptr.cast_mut(), e.shape[0])?;
            }
        }
        for r in self.moe_bias_entries() {
            zero(r.counts_ptr, r.experts)?;
        }
        Ok(())
    }
    fn markers(&self) -> [(&'static str, bool); 3] {
        [
            ("meta:adaptive_loop", self.cfg.adaptive_loop),
            ("meta:zero_centered_rms", self.cfg.zero_centered_rms),
            ("meta:shared_global_kv", self.cfg.shared_global_kv),
        ]
    }
    pub fn load_kbin(&mut self, kbin: &KbinFile, stream: &HipStream) -> ResultOf {
        for (key, enabled) in self.markers() {
            let marker = kbin.get(key);
            if marker.is_some() != enabled
                || marker.is_some_and(|x| x.shape != [1] || x.data != [1.])
            {
                return Err(format!("incompatible {key}"));
            }
        }
        if kbin.tensors.iter().any(|t| {
            t.name.starts_with("weight:bank.")
                || (!self.cfg.vstack && t.name.starts_with("weight:pointer.v5."))
                || (!self.cfg.adaptive_loop && t.name.starts_with("weight:ouro_halt."))
                || (!self.cfg.deltanet_kda && t.name.ends_with(".delta_kda_down.weight"))
                || (!self.cfg.hybrid_deltanet && t.name.ends_with(".delta_alpha.weight"))
                || (!self.cfg.loop_core && t.name == "weight:loop_embed")
        }) {
            return Err("checkpoint architecture mismatch".into());
        }
        // Validate all records before overwriting even the first master weight.
        self.plan.reg.records(false, |name, shape, _| {
            let t = kbin.get(&name).ok_or_else(|| format!("missing {name}"))?;
            if kbin.get_i32(&name).is_some() {
                return Err(format!("KBIN tensor {name}: expected F32, found I32"));
            }
            if t.shape != shape || t.data.len() != shape.iter().product::<usize>() {
                return Err(format!("bad shape for {name}"));
            }
            Ok(())
        })?;
        stream.synchronize()?;
        self.plan.reg.records(false, |name, _, p| {
            self.upload(p, &kbin.get_f32_strict(&name)?)
        })?;
        self.sync_all_bf16_weights(stream)?;
        stream.synchronize()
    }
    fn snapshot(&self, s: &HipStream, grad: bool) -> ResultOf<KbinFile> {
        s.synchronize()?;
        let mut k = KbinFile::new();
        self.plan.reg.records(grad, |name, shape, p| {
            let mut data = vec![0f32; shape.iter().product()];
            unsafe {
                self.dev.hip.memcpy_raw(
                    data.as_mut_ptr().cast(),
                    p,
                    4 * data.len(),
                    HipMemcpyKind::DeviceToHost,
                )
            }?;
            k.insert(name, shape.to_vec(), data);
            Ok(())
        })?;
        for (name, enabled) in self.markers() {
            if enabled {
                k.insert(name, vec![1], vec![1.]);
            }
        }
        Ok(k)
    }
    pub fn save_kbin(&self, stream: &HipStream) -> ResultOf<KbinFile> {
        self.snapshot(stream, false)
    }
    /// Finish any external optimizer work before calling this streamless helper.
    pub fn save_kbin_atomic_sha256(&self, path: &Path) -> ResultOf<String> {
        self.save_kbin(&self.eval_stream)?
            .write_atomic_and_sha256(path)
    }
    pub fn export_grads_kbin(&self, stream: &HipStream) -> ResultOf<KbinFile> {
        self.snapshot(stream, true)
    }
    pub fn rng_state(&self, stream: &HipStream) -> ResultOf<u64> {
        stream.synchronize()?;
        let mut out = 0u64;
        unsafe {
            self.dev.hip.memcpy_raw(
                std::ptr::from_mut(&mut out).cast(),
                self.plan.io.rng.cast(),
                size_of::<u64>(),
                HipMemcpyKind::DeviceToHost,
            )
        }?;
        Ok(out)
    }
    pub fn set_rng_state(&self, state: u64, stream: &HipStream) -> ResultOf {
        stream.synchronize()?;
        self.upload(self.plan.io.rng, &[state])
    }
    fn segment(&self, j: usize, s: &HipStream, training: bool) -> ResultOf {
        let index = [0, 1, 1, 0][j];
        self.plan.tapes[index].run(&self.dev, s, j >= 2, training)
    }
    fn capture(&self, s: &HipStream) -> ResultOf<[HipGraphExec; 4]> {
        let part = |j| -> ResultOf<HipGraphExec> {
            s.begin_capture(HipStreamCaptureMode::Global)?;
            let result = self.segment(j, s, true);
            let graph = s.end_capture();
            result?;
            graph?.instantiate()
        };
        Ok([part(0)?, part(1)?, part(2)?, part(3)?])
    }
    fn validate_batch(&self, b: &BatchData, scale: f32) -> ResultOf<u64> {
        Self::validate_layout(&self.cfg, self.rt, b, scale)
    }

    fn validate_layout(
        cfg: &KoraConfig,
        rt: ModelRuntimeConfig,
        b: &BatchData,
        scale: f32,
    ) -> ResultOf<u64> {
        // Loss masking is independent of attention. Masked prompt positions
        // still supply tokens, document IDs and positions to the causal model.
        let m = rt.batch * rt.seq;
        if b.batch != rt.batch
            || b.seq != rt.seq
            || [
                b.x.len(),
                b.y.len(),
                b.doc_id.len(),
                b.rel_pos.len(),
                b.valid.len(),
            ] != [m; 5]
            || !scale.is_finite()
            || scale < 0.
        {
            return Err("invalid batch layout or gradient scale".into());
        }
        let mut count = 0u64;
        for i in 0..m {
            if b.x[i] as usize >= cfg.vocab
                || !matches!(b.valid[i], 0. | 1.)
                || (b.valid[i] != 0. && b.y[i] as usize >= cfg.output_vocab)
                || b.rel_pos[i] < 0
                || b.rel_pos[i] as usize > i % b.seq
                || (i % b.seq != 0 && b.doc_id[i] < b.doc_id[i - 1])
            {
                return Err(format!("invalid input or document metadata at token {i}"));
            }
            count += b.valid[i] as u64;
        }
        Ok(count)
    }

    fn forward_backward_microbatch_async(&self, s: &HipStream) -> ResultOf {
        if let Some(graphs) = &self.graphs {
            for g in graphs {
                g.launch(s)?;
            }
        } else {
            for j in 0..4 {
                self.segment(j, s, true)?;
            }
        }
        Ok(())
    }

    fn run_batch(
        &self,
        b: &BatchData,
        scale: f32,
        s: &HipStream,
        training: bool,
        output: &mut [Telemetry],
    ) -> ResultOf<u64> {
        let count = self.validate_batch(b, scale)?;
        debug_assert_eq!(output.len(), if training { 1 } else { self.rt.batch });
        let io = self.plan.io;
        self.bind(s)?;
        let work = (|| -> ResultOf {
            self.stage_batch(b, &scale, s)?;
            if training {
                self.forward_backward_microbatch_async(s)?;
            } else {
                self.segment(0, s, false)?;
                self.segment(1, s, false)?;
            }
            unsafe {
                self.dev.hip.memcpy_async_raw(
                    output.as_mut_ptr().cast(),
                    io.metrics,
                    std::mem::size_of_val(output),
                    HipMemcpyKind::DeviceToHost,
                    s.raw(),
                )
            }
        })();
        // Keep borrowed host inputs alive on partial enqueue failures as well.
        let done = s.synchronize();
        work?;
        done?;
        Ok(count)
    }

    fn batch_metrics(output: &[Telemetry], count: u64) -> StepMetrics {
        let denom = count.max(1) as f64;
        let mean = |i: usize| output.iter().map(|row| row[i] as f64).sum::<f64>() / denom;
        StepMetrics {
            mix_nll: mean(0),
            base_nll: mean(1),
            z_loss: mean(2),
            expected_depth: mean(3),
            ouro_kl: mean(4) as f32,
            valid_tokens: count,
        }
    }
    /// Metrics are local valid-token means. The caller supplies the gradient
    /// denominator across the whole accumulation window.
    pub fn forward_backward_microbatch(
        &mut self,
        batch: &BatchData,
        inv_total_valid: f32,
        stream: &HipStream,
    ) -> ResultOf<StepMetrics> {
        let mut output = [[0.; METRIC_WORDS]];
        let count = self.run_batch(batch, inv_total_valid, stream, true, &mut output)?;
        if self.rt.use_hip_graph && self.graphs.is_none() {
            // Capture only after the first real batch has warmed the BLAS kernels.
            self.graphs = Some(self.capture(stream)?);
        }
        Ok(Self::batch_metrics(&output, count))
    }

    /// Accumulate an entire window with one stream wait and one metrics readback.
    /// Staging precedes compute so even pageable host transfers cannot interrupt
    /// consecutive graph launches. Results follow the input order.
    pub fn forward_backward_microbatches(
        &mut self,
        batches: &[BatchData],
        inv_total_valid: f32,
        stream: &HipStream,
    ) -> ResultOf<Vec<StepMetrics>> {
        match batches {
            [] => return Err("microbatches must be non-empty".into()),
            [b] => {
                return Ok(vec![self.forward_backward_microbatch(
                    b,
                    inv_total_valid,
                    stream,
                )?]);
            }
            _ => {}
        }
        let counts = batches
            .iter()
            .map(|b| self.validate_batch(b, inv_total_valid))
            .collect::<ResultOf<Vec<_>>>()?;
        let m = self.rt.batch * self.rt.seq;
        let n = batches.len();
        let words = n
            .checked_mul(5 * m + METRIC_WORDS)
            .filter(|&v| v <= isize::MAX as usize / 4)
            .ok_or("accumulation window too large")?;
        if self.window.as_ref().is_none_or(|buf| buf.len() < words) {
            self.window = Some(self.dev.hip.alloc(words)?);
        }
        let base = self.window.as_mut().unwrap().as_mut_void_ptr();
        let metrics = at(base, 5 * m * n);
        let io = self.plan.io;
        let mut output = vec![[0f32; METRIC_WORDS]; n];
        self.bind(stream)?;
        let work = (|| -> ResultOf {
            self.upload_regularization(stream)?;
            let copy = |dst, src, len, kind| unsafe {
                self.dev
                    .hip
                    .memcpy_async_raw(dst, src, 4 * len, kind, stream.raw())
            };
            copy(
                io.scale,
                std::ptr::from_ref(&inv_total_valid).cast(),
                1,
                HipMemcpyKind::HostToDevice,
            )?;
            for (i, b) in batches.iter().enumerate() {
                for (j, src) in [
                    b.x.as_ptr().cast(),
                    b.y.as_ptr().cast(),
                    b.doc_id.as_ptr().cast(),
                    b.rel_pos.as_ptr().cast(),
                    b.valid.as_ptr().cast(),
                ]
                .into_iter()
                .enumerate()
                {
                    copy(
                        at(base, (5 * i + j) * m),
                        src,
                        m,
                        HipMemcpyKind::HostToDevice,
                    )?;
                }
            }
            let dst = [io.x, io.y, io.doc, io.pos, io.valid];
            let contiguous = dst.iter().enumerate().all(|(j, &p)| p == at(io.x, j * m));
            for i in 0..n {
                let src = at(base, 5 * i * m);
                if contiguous {
                    copy(io.x, src, 5 * m, HipMemcpyKind::DeviceToDevice)?;
                } else {
                    for (j, p) in dst.into_iter().enumerate() {
                        copy(p, at(src, j * m), m, HipMemcpyKind::DeviceToDevice)?;
                    }
                }
                self.forward_backward_microbatch_async(stream)?;
                copy(
                    at(metrics, METRIC_WORDS * i),
                    io.metrics,
                    METRIC_WORDS,
                    HipMemcpyKind::DeviceToDevice,
                )?;
            }
            copy(
                output.as_mut_ptr().cast(),
                metrics,
                METRIC_WORDS * n,
                HipMemcpyKind::DeviceToHost,
            )
        })();
        // Drain even a partially submitted window before releasing host memory.
        let done = stream.synchronize();
        work?;
        done?;
        if self.rt.use_hip_graph && self.graphs.is_none() {
            self.graphs = Some(self.capture(stream)?);
        }
        Ok(output
            .iter()
            .zip(counts)
            .map(|(values, count)| Self::batch_metrics(std::slice::from_ref(values), count))
            .collect())
    }

    pub fn eval_forward_batch(
        &mut self,
        batch: &BatchData,
        stream: &HipStream,
    ) -> ResultOf<StepMetrics> {
        let mut output = vec![[0.; METRIC_WORDS]; self.rt.batch];
        let count = self.run_batch(batch, 0., stream, false, &mut output)?;
        Ok(Self::batch_metrics(&output, count))
    }

    /// Sum masked NLL over a runtime-sized batch including any padded rows.
    /// Finish external writes to weights before using the model's eval stream.
    pub fn eval_packed_batch_nll(&mut self, batch: &BatchData) -> ResultOf<(f64, usize)> {
        let mut output = vec![[0.; METRIC_WORDS]; self.rt.batch];
        let count = self.run_batch(batch, 0., &self.eval_stream, false, &mut output)?;
        Ok((output.iter().map(|row| row[0] as f64).sum(), count as usize))
    }

    // The caller must drain the stream even if a later copy or launch fails.
    fn stage_batch(&self, b: &BatchData, scale: &f32, s: &HipStream) -> ResultOf {
        let m = self.rt.batch * self.rt.seq;
        let io = self.plan.io;
        self.upload_regularization(s)?;
        for (dst, src, len) in [
            (io.x, b.x.as_ptr().cast(), m),
            (io.y, b.y.as_ptr().cast(), m),
            (io.doc, b.doc_id.as_ptr().cast(), m),
            (io.pos, b.rel_pos.as_ptr().cast(), m),
            (io.valid, b.valid.as_ptr().cast(), m),
            (io.scale, std::ptr::from_ref(scale).cast(), 1),
        ] {
            unsafe {
                self.dev.hip.memcpy_async_raw(
                    dst,
                    src,
                    4 * len,
                    HipMemcpyKind::HostToDevice,
                    s.raw(),
                )
            }?;
        }
        Ok(())
    }

    /// Profile every single op inside one full forward+backward micro-batch using hipEvent.
    pub fn profile_microbatch(&mut self, b: &BatchData, s: &HipStream) -> ResultOf<String> {
        let scale = 1.0f32 / (self.rt.batch * self.rt.seq) as f32;
        self.validate_batch(b, scale)?;
        self.bind(s)?;
        let warmup = (|| -> ResultOf {
            self.zero_grads(s)?;
            self.stage_batch(b, &scale, s)?;
            for j in 0..4 {
                self.segment(j, s, true)?;
            }
            Ok(())
        })();
        let done = s.synchronize();
        warmup?;
        done?;
        self.zero_grads(s)?;

        let e0 = self.dev.hip.create_event()?;
        let e1 = self.dev.hip.create_event()?;
        let mut by_tag: HashMap<&'static str, (usize, f64)> = HashMap::new();
        let mut seg_ms = [0.0f64; 4];
        for j in 0..4 {
            let index = [0, 1, 1, 0][j];
            let back = j >= 2;
            let ops = if back {
                &self.plan.tapes[index].b
            } else {
                &self.plan.tapes[index].f
            };
            for op in ops {
                if !op.train {
                    continue;
                }
                e0.record(s)?;
                (op.run)(&self.dev, s)?;
                e1.record(s)?;
                e1.synchronize()?;
                let ms = e1.elapsed_ms_since(&e0)? as f64;
                seg_ms[j] += ms;
                let entry = by_tag.entry(op.tag).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += ms;
            }
        }
        let total: f64 = seg_ms.iter().sum();
        let mut rows: Vec<(&'static str, usize, f64)> =
            by_tag.into_iter().map(|(k, (n, ms))| (k, n, ms)).collect();
        rows.sort_by(|a, b| b.2.total_cmp(&a.2));
        let mut out = format!(
            "Total micro-batch GPU time: {total:.2} ms (seg0={:.1}ms seg1={:.1}ms seg2={:.1}ms seg3={:.1}ms)\n",
            seg_ms[0], seg_ms[1], seg_ms[2], seg_ms[3]
        );
        for (tag, count, ms) in rows.iter().take(60) {
            out.push_str(&format!(
                "  {tag:<24} | calls={count:4} | {:7.2} ms | {:5.1}%\n",
                ms,
                100.0 * ms / total.max(1e-9)
            ));
        }
        Ok(out)
    }
}

fn lean(c: KoraConfig) -> KoraConfig {
    c.with_vstack(true)
        .with_deltanet_kda(true)
        .with_shared_global_kv(true)
        .with_zero_centered_rms(true)
        .with_lean_v5_isoparam(true)
        .with_loop_passes(2)
}
fn bit_equal(a: &KbinFile, b: &KbinFile) -> bool {
    a.tensors.len() == b.tensors.len()
        && a.tensors.iter().all(|t| {
            b.get(&t.name).is_some_and(|v| {
                t.shape == v.shape
                    && t.data.len() == v.data.len()
                    && t.data
                        .iter()
                        .zip(&v.data)
                        .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
            })
        })
}
/// Opt-in device verification. Never run from a CPU test or a constructor.
pub fn verify_model_gpu_smoke(
    hip: &Arc<HipRuntime>,
    hiprtc: &HiprtcCompiler,
    blas: &Arc<RocblasHandle>,
    stream: &HipStream,
    arch: &str,
) -> ResultOf<String> {
    let cfg = lean(KoraConfig::mini(KoraArch::Full));
    let rt = ModelRuntimeConfig {
        batch: 1,
        seq: 48,
        ce_chunk: 17,
        use_bf16: false,
        use_hip_graph: false,
        grad_ckpt: false,
    };
    let batch = synthetic_batch(rt.batch, rt.seq, cfg.vocab, cfg.bos_id, 101);
    let inv = 1. / batch.valid.iter().sum::<f32>();
    let build =
        |c, r| KoraHipModel::new(c, r, hip.clone(), hiprtc, blas.clone(), stream, arch, 4829);
    let mut model = build(cfg.clone(), rt)?;
    // Hold discrete routes fixed and remove detached scale paths from the
    // difference fixture. A nonzero up projection makes d(KDA down) observable.
    let mut fixture = model.save_kbin(stream)?;
    for t in &mut fixture.tensors {
        if t.name == "weight:pointer.confidence" {
            t.data.fill(0.);
        }
        if t.name == "weight:memory.v3.stream_scale" {
            t.data.fill(-80.);
        }
        if t.name.ends_with(".experts.bias") {
            for (j, v) in t.data.iter_mut().enumerate() {
                *v = -(j as f32);
            }
        }
        if t.name.ends_with(".delta_kda_up.weight") {
            for (j, v) in t.data.iter_mut().enumerate() {
                *v = 0.1 * (j as f32 * 1.7).sin();
            }
        }
    }
    model.load_kbin(&fixture, stream)?;
    let loss = |m: StepMetrics| m.mix_nll + m.base_nll * cfg.base_anchor as f64 + m.z_loss;
    let reference = loss(model.forward_backward_microbatch(&batch, inv, stream)?);
    if !reference.is_finite() {
        return Err("non-finite Mini loss".into());
    }
    let grads = model.export_grads_kbin(stream)?;
    let mut worst = 0f64;
    for (name, eps) in [
        ("emb.weight", 0.0005),
        ("layers.3.q.weight", 0.003),
        ("layers.0.delta_kda_down.weight", 0.01),
        ("layers.2.experts.up", 0.002),
        ("pointer.gate.weight", 0.002),
    ] {
        let key = format!("weight:{name}");
        let g = &grads.get(&key).unwrap().data;
        let norm = g.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
        if !(norm > 0. && norm.is_finite()) {
            return Err(format!("invalid Mini gradient for {name}"));
        }
        let orig = &fixture.get(&key).unwrap().data;
        let p = model.plan.reg.get(name).w;
        let mut probe = |sign: f64| -> ResultOf<f64> {
            let data: Vec<_> = orig
                .iter()
                .zip(g)
                .map(|(&w, &v)| (w as f64 + sign * eps * v as f64 / norm) as f32)
                .collect();
            model.upload(p, &data)?;
            Ok(loss(model.forward_backward_microbatch(&batch, 0., stream)?))
        };
        let fd = (probe(1.)? - probe(-1.)?) / (2. * eps);
        model.upload(p, orig)?;
        let diff = (fd - norm).abs();
        if !diff.is_finite() || diff > 0.04 * norm + 1.5e-6 / eps {
            return Err(format!("Mini finite difference {name}: {fd} vs {norm}"));
        }
        worst = worst.max(diff);
    }
    drop(model);
    let mut bf = build(
        cfg,
        ModelRuntimeConfig {
            use_bf16: true,
            use_hip_graph: true,
            grad_ckpt: true,
            ..rt
        },
    )?;
    let snapshot = bf.save_kbin(stream)?;
    bf.load_kbin(&fixture, stream)?;
    bf.load_kbin(&snapshot, stream)?;
    if !bit_equal(&snapshot, &bf.save_kbin(stream)?) {
        return Err("Mini KBIN roundtrip mismatch".into());
    }
    let eager = bf.forward_backward_microbatch(&batch, inv, stream)?;
    let grad = bf.export_grads_kbin(stream)?;
    bf.zero_grads(stream)?;
    let replay = bf.forward_backward_microbatch(&batch, inv, stream)?;
    let bits = |m: StepMetrics| {
        [
            m.mix_nll,
            m.base_nll,
            m.z_loss,
            m.expected_depth,
            m.ouro_kl as f64,
        ]
        .map(f64::to_bits)
    };
    if bf.graphs.is_none()
        || !eager.mix_nll.is_finite()
        || bits(eager) != bits(replay)
        || !bit_equal(&grad, &bf.export_grads_kbin(stream)?)
    {
        return Err("Mini BF16 eager/graph mismatch".into());
    }
    // Changing only the anchor must change the replayed gradient without
    // changing the reported loss. Then exercise both masks on the same graphs.
    bf.set_step_regularization(0., 0., 0.)?;
    bf.zero_grads(stream)?;
    let unanchored = bf.forward_backward_microbatch(&batch, inv, stream)?;
    if bits(unanchored) != bits(eager) || bit_equal(&grad, &bf.export_grads_kbin(stream)?) {
        return Err("Mini dynamic anchor replay mismatch".into());
    }
    bf.set_step_regularization(0.04, 0.15, 0.1)?;
    // The mini layout has padding between input arrays. Compare its staged
    // two-batch replay against individual launches with the same dropout RNG.
    let other = synthetic_batch(rt.batch, rt.seq, bf.cfg.vocab, bf.cfg.bos_id, 102);
    let window = [batch, other];
    let scale = 1. / window.iter().flat_map(|b| &b.valid).sum::<f32>();
    bf.upload(bf.plan.io.rng, &[4829u64])?;
    bf.zero_grads(stream)?;
    let serial = [
        bf.forward_backward_microbatch(&window[0], scale, stream)?,
        bf.forward_backward_microbatch(&window[1], scale, stream)?,
    ];
    let serial_grad = bf.export_grads_kbin(stream)?;
    bf.upload(bf.plan.io.rng, &[4829u64])?;
    bf.zero_grads(stream)?;
    let staged = bf.forward_backward_microbatches(&window, scale, stream)?;
    if staged.len() != serial.len()
        || serial
            .iter()
            .zip(&staged)
            .any(|(&a, &b)| a.valid_tokens != b.valid_tokens || bits(a) != bits(b))
        || !bit_equal(&serial_grad, &bf.export_grads_kbin(stream)?)
    {
        return Err("Mini BF16 accumulation window mismatch".into());
    }
    Ok(format!(
        "Mini FP32 loss {reference:.6}, 5 directional VJPs (max abs {worst:.3e}), BF16 four-graph replay and KBIN roundtrip exact"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cases() -> [KoraConfig; 4] {
        let full = KoraArch::Full;
        [
            KoraConfig::mini(full),
            KoraConfig::arena_25m(full, 4096),
            KoraConfig::kora_150m(full, 4096),
            KoraConfig::flagship_510m(full, 4096),
        ]
        .map(lean)
    }
    fn runtime(batch: usize, seq: usize, grad_ckpt: bool) -> ModelRuntimeConfig {
        ModelRuntimeConfig {
            batch,
            seq,
            ce_chunk: 512,
            use_bf16: true,
            use_hip_graph: true,
            grad_ckpt,
        }
    }
    #[test]
    fn warp_launches_cover_short_rows_and_cap_partials() {
        assert_eq!(head_blocks(33, 32), 5);
        assert_eq!(head_partials(65536, 32), 512);
        let c = &cases()[2];
        for (batch, seq) in [(1, 33), (1, 1025), (16, 4096)] {
            let m = batch * seq;
            let plan =
                Plan::build_for_backend(c, runtime(batch, seq, false), [NIL; 3], true).unwrap();
            let check = |tag: &str, grid: usize, threads: u32| {
                let mut seen = 0;
                for op in plan.tapes.iter().flat_map(|t| t.f.iter().chain(&t.b)) {
                    if op.tag == tag {
                        assert_eq!(op.launch, Some((grid as u32, threads)), "{tag}, m={m}");
                        seen += 1;
                    }
                }
                assert!(seen > 0, "{tag}");
            };
            for tag in [
                "mhc2_read_zc_rmsnorm_fwd",
                "mhc2_write_read_zc_rmsnorm_fwd",
                "mhc2_write_fwd",
                "mhc2_write_bwd",
                "mhc2_write_bwd_bf16",
                "depth_route_strided_fwd",
                "combine_grad",
            ] {
                check(tag, m.div_ceil(8), 256);
            }
            check("mhc2_read_zc_rmsnorm_bwd", m.min(4096).div_ceil(4), 128);
            check("depth_route_strided_bwd", m.min(2048).div_ceil(4), 128);
            check("mhc2_proj_bwd", m.min(1024), 256);
            check("canon4_bwd", m.min(1024).div_ceil(2), 256);
            check("combine", (m * 512).div_ceil(1024), 256);
            for op in plan.tapes.iter().flat_map(|t| &t.f) {
                if op.tag == "head_transform" {
                    assert!(
                        [c.heads, c.kv]
                            .into_iter()
                            .any(|h| { op.launch == Some(((m * h).div_ceil(32) as u32, 256)) })
                    );
                }
            }
            let mut seen = false;
            for op in plan.tapes.iter().flat_map(|t| &t.b) {
                if op.tag == "head_transform" {
                    let (grid, threads) = op.launch.unwrap();
                    assert_eq!(threads, 256);
                    assert!(
                        [c.heads, c.kv]
                            .into_iter()
                            .any(|h| grid as usize == (m * h).div_ceil(32).min(2048))
                    );
                    seen = true;
                }
            }
            assert!(seen);
        }
    }

    #[test]
    fn split_reduction_thresholds_and_route_schedule() {
        for (rows, cols, splits) in [
            (511, 1, 1),
            (512, 3, 8),
            (65_536, 1, 256),
            (524_288, 64, 128),
            (16_384, 512, 16),
            (512, 2048, 4),
            (65_536, 4064, 3),
            (1024, 4096, 2),
            (65_536, 4097, 1),
        ] {
            assert_eq!(reduction_splits(rows, cols), splits);
        }
        let c = &cases()[2];
        let plan = Plan::build_for_backend(c, runtime(16, 4096, false), [NIL; 3], true).unwrap();
        assert!(plan.names.contains(&"reduce_f32_split"));
        assert!(!plan.names.contains(&"stack_anchors"));
        assert!(plan.names.contains(&"depth_route_strided_bwd_small"));
        let wide = Plan::build(&cases()[3], runtime(1, 33, false), [NIL; 3]).unwrap();
        assert!(wide.names.contains(&"depth_route_strided_bwd"));
        for tape in &plan.tapes {
            for pair in tape.b.windows(2) {
                if pair[0].tag == "reduce_f32_split" {
                    assert_eq!(pair[1].tag, "reduce_f32_partials");
                }
            }
        }
    }

    #[test]
    fn direct_fp32_plan_omits_conversion_and_keeps_gemms() {
        let c = &cases()[0];
        let mut rt = runtime(1, 48, true);
        rt.ce_chunk = 17;
        let hip = Plan::build(c, rt, [NIL; 3]).unwrap();
        let cuda = Plan::build_for_backend(c, rt, [NIL; 3], true).unwrap();
        let gemms = |plan: &Plan| {
            plan.tapes
                .iter()
                .flat_map(|t| t.f.iter().chain(&t.b))
                .filter(|op| op.tag == "rocblas_gemm")
                .count()
        };
        assert_eq!(gemms(&cuda), gemms(&hip));
        assert!(hip.names.contains(&"bf16_to_f32_scaled_add"));
        assert!(!cuda.names.contains(&"bf16_to_f32_scaled_add"));
        assert!(cuda.sizes[2] <= hip.sizes[2]);
    }

    #[test]
    fn router_gini_uses_relative_ema_and_strict_threshold() {
        assert_eq!(router_layer_stats(&mut [0.; 4], true).unwrap(), (0., 0));
        assert_eq!(
            router_layer_stats(&mut [0., 4., 0., 0.], false).unwrap(),
            (0.75, 3)
        );
        assert_eq!(
            router_layer_stats(&mut [-1., 3., -1., -1.], true).unwrap(),
            (0.75, 3)
        );
        assert_eq!(
            router_layer_stats(&mut [1., 0., 8., 7.], false).unwrap().1,
            1
        );
        assert!(router_layer_stats(&mut [f32::NAN], false).is_err());
    }

    #[test]
    fn regularization_layout_and_limits() {
        assert_eq!(
            regularization(0.08, 0.15, 0.1).unwrap(),
            [0.08, 0.15, 0.1, 0.]
        );
        assert_eq!(regularization(0., 0., 0.).unwrap(), [0.; 4]);
        assert!(regularization(f32::NAN, 0., 0.).is_err());
        assert!(regularization(0., 1., 0.).is_err());
        assert!(regularization(0., 0., -0.1).is_err());
    }

    #[test]
    fn sft_prompt_and_packed_padding_keep_document_layout() {
        let cfg = &cases()[0];
        let mut batch = BatchData {
            batch: 1,
            seq: 4,
            x: vec![1, 2, 3, 4],
            y: vec![2, 0, 4, 5],
            valid: vec![0., 0., 1., 1.],
            doc_id: vec![1; 4],
            rel_pos: vec![0, 1, 2, 3],
        };
        let check = |b: &BatchData| {
            KoraHipModel::validate_layout(cfg, runtime(b.batch, b.seq, false), b, 0.5)
        };
        assert_eq!(check(&batch), Ok(2));
        let packed = crate::corpus::pack_domain_windows(&[batch.clone()], 3);
        assert_eq!(check(&packed[0]), Ok(2));
        assert_eq!(packed[0].doc_id[..4], batch.doc_id);
        assert_eq!(packed[0].rel_pos[..4], batch.rel_pos);
        batch.y[2] = cfg.output_vocab as u32;
        assert!(check(&batch).is_err());
        batch.valid[2] = 0.;
        assert_eq!(check(&batch), Ok(1));
        batch.valid[0] = 0.5;
        assert!(check(&batch).is_err());
        batch.valid.clear();
        assert!(check(&batch).is_err());
    }

    #[test]
    fn telemetry_preserves_window_sums_and_ouro_kl() {
        let rows = [
            [16_777_216., 4., 0., 3., 0.5],
            [1., 2., 0., 2., 0.25],
            [0.; METRIC_WORDS],
        ];
        let metrics = KoraHipModel::batch_metrics(&rows, 3);
        assert_eq!(metrics.mix_nll, 16_777_217. / 3.);
        assert_eq!(metrics.valid_tokens, 3);
        assert_eq!(metrics.ouro_kl, 0.25);
        assert_eq!(KoraHipModel::batch_metrics(&rows[2..], 0).ouro_kl, 0.);
    }

    #[test]
    fn census() {
        for c in cases() {
            let schema = schema(&c);
            let mut names = std::collections::BTreeSet::new();
            let mut bins = [0; 7];
            let mut sum = 0;
            let mut zclip = [0; 4];
            for (p, _) in &schema {
                assert!(names.insert(&p.name));
                sum += p.numel;
                let b = match &p.role {
                    ParamRole::NorMuon2D {
                        out_dim,
                        in_dim,
                        split,
                        ..
                    } => {
                        assert_eq!(p.shape, [*out_dim, *in_dim]);
                        assert_eq!(
                            split.iter().map(|&(n, r, _)| n * r).sum::<usize>(),
                            *out_dim
                        );
                        if p.name.ends_with(".kv.weight") {
                            let copies = if c.output_vocab < c.vocab {
                                2 * c.kv
                            } else {
                                2
                            };
                            assert_eq!(*split, [(copies, 2 * c.kv * c.head() / copies, c.d)]);
                        }
                        4
                    }
                    ParamRole::NorMuon3D {
                        experts,
                        out_dim,
                        in_dim,
                        ..
                    } => {
                        assert_eq!(p.shape, [*experts, *out_dim, *in_dim]);
                        5
                    }
                    ParamRole::Sinkhorn { .. } => 6,
                    ParamRole::AdamW { group, mult, wd } => {
                        if p.name.contains(".canon.") {
                            assert_eq!((*group, *mult, *wd), ("canon", 10., 0.));
                        }
                        p.zclip_bucket.unwrap() as usize
                    }
                };
                bins[b] += 1;
                if let Some(bucket) = p.zclip_bucket {
                    zclip[bucket as usize] += 1;
                }
            }
            let digest = names
                .iter()
                .flat_map(|x| x.bytes().chain([0]))
                .fold(0xcbf29ce484222325u64, |h, v| {
                    (h ^ v as u64).wrapping_mul(0x100000001b3)
                });
            // Golden key census (sorted, NUL-delimited), role counts and ZClip
            // partition from the Burn traversal, excluding routing state.
            let (count, keys, roles, clips) = match c.d {
                64 => (
                    146,
                    0x1e1c3368a522dcbeu64,
                    [0, 30, 33, 44, 30, 6, 3],
                    [1, 32, 33, 44],
                ),
                256 => (
                    309,
                    0xb99b548e134689be,
                    [0, 71, 48, 106, 65, 16, 3],
                    [1, 73, 48, 106],
                ),
                512 => (
                    315,
                    0xf4432379a92e25cb,
                    [0, 63, 54, 110, 65, 20, 3],
                    [1, 65, 54, 110],
                ),
                768 => (
                    361,
                    0x53afd9b3db29ab6d,
                    [0, 73, 60, 126, 75, 24, 3],
                    [1, 75, 60, 126],
                ),
                _ => unreachable!(),
            };
            assert_eq!(
                (names.len(), digest, bins, zclip),
                (count, keys, roles, clips)
            );
            assert_eq!(sum, c.param_census().0);
        }
    }
    #[test]
    fn tuning_uses_disjoint_non_parameter_slices() {
        let bases = [1usize << 36, 2usize << 36].map(std::ptr::without_provenance_mut);
        for (c, batch) in cases().into_iter().zip([1, 2, 2, 4]) {
            let rt = runtime(batch, c.context, batch == 4);
            let plan = Plan::build(&c, rt, [NIL; 3]).unwrap();
            let sizes = [plan.sizes[2], plan.sizes[1]];
            assert!(plan.gemms.iter().any(|g| g.batches.is_some() && g.ta));
            for &shape in &plan.gemms {
                let (ptrs, used) = shape.buffers(bases, sizes).unwrap();
                let GemmShape {
                    m, n, k, batches, ..
                } = shape;
                let mut ranges: [(usize, usize); 3] = std::array::from_fn(|i| {
                    let start = ptrs[i] as usize;
                    let end = start + 2 * batches.unwrap_or(1) * [m * k, k * n, m * n][i];
                    assert_eq!(start % 256, 0);
                    assert!((0..2).any(|j| {
                        let base = bases[j] as usize;
                        base <= start && end <= base + used[j] && used[j] <= sizes[j]
                    }));
                    (start, end)
                });
                ranges.sort_unstable();
                assert!(ranges.windows(2).all(|pair| pair[0].1 <= pair[1].0));
                assert!(shape.buffers(bases, [0; 2]).is_none());
            }
        }
    }

    #[test]
    fn ce_tail_and_backward_conversions_are_scheduled_once() {
        let c = &cases()[0];
        let mut rt = runtime(1, 48, true);
        rt.ce_chunk = 17;
        let plan = Plan::build(c, rt, [NIL; 3]).unwrap();
        for rows in [17, 14] {
            for (m, n, k, ta, tb) in [
                (rows, c.output_vocab, c.d, false, true),
                (rows, c.d, c.output_vocab, false, false),
                (c.output_vocab, c.d, rows, true, false),
            ] {
                assert!(plan.gemms.contains(&GemmShape {
                    batches: None,
                    m,
                    n,
                    k,
                    ta,
                    tb
                }));
            }
        }
        let forward = &plan.tapes[1].f;
        let mut chunks = 0;
        for (i, op) in forward.iter().enumerate() {
            if op.tag != "copy_ce_eval" {
                continue;
            }
            chunks += 1;
            assert_eq!(forward[i - 2].tag, "rocblas_gemm");
            let back = &forward[i + 1..i + 5];
            assert!(back.iter().all(|op| op.train && !op.eval && !op.remat));
            for pair in back.as_chunks::<2>().0 {
                assert_eq!(pair[0].tag, "rocblas_gemm");
                assert_eq!(pair[1].tag, "bf16_to_f32_scaled_add");
            }
        }
        assert_eq!(chunks, 3);
        assert!(plan.names.contains(&"moe_reduce_dw_bf16_f32"));
        rt.use_bf16 = false;
        let fp = Plan::build(c, rt, [NIL; 3]).unwrap();
        assert!(fp.gemms.is_empty());
        assert!(!fp.names.contains(&"bf16_to_f32_scaled_add"));
        assert!(!fp.names.contains(&"moe_reduce_dw_bf16_f32"));
    }

    #[test]
    fn fused_branch_schedule() {
        for (c, b) in [(&cases()[2], 2), (&cases()[3], 8)] {
            for direct in [false, true] {
                for ck in [false, true] {
                    let plan =
                        Plan::build_for_backend(c, runtime(b, 4096, ck), [NIL; 3], direct).unwrap();
                    let tags: Vec<_> = plan
                        .tapes
                        .iter()
                        .flat_map(|t| t.f.iter().chain(&t.b))
                        .filter(|op| op.train)
                        .map(|op| op.tag)
                        .collect();
                    let count = |name: &str| tags.iter().filter(|&&k| k == name).count();
                    let branches = 2 * c.effective_layers();
                    let visits = 1 + usize::from(ck);
                    let (lo, hi) = c.loop_layer_range().unwrap();
                    let cross = hi - lo - 1;
                    let pairs = c.effective_layers() * visits + cross;
                    let fused_on = |ops: &[Op]| {
                        ops.iter()
                            .filter(|op| op.tag == "mhc2_write_read_zc_rmsnorm_fwd")
                            .count()
                    };
                    assert_eq!(
                        plan.tapes.iter().map(|t| fused_on(&t.f)).sum::<usize>(),
                        c.effective_layers() + cross
                    );
                    assert_eq!(
                        plan.tapes.iter().map(|t| fused_on(&t.b)).sum::<usize>(),
                        c.effective_layers() * usize::from(ck)
                    );
                    assert_eq!(count("mhc2_write_read_zc_rmsnorm_fwd"), pairs);
                    assert_eq!(count("mhc2_read_zc_rmsnorm_fwd") + pairs, branches * visits);
                    assert_eq!(
                        count("mhc2_write_fwd") + pairs + cross * usize::from(ck),
                        branches * visits
                    );
                    assert_eq!(count("mhc2_read_zc_rmsnorm_bwd"), branches);
                    assert_eq!(count("mhc2_read_fwd") + count("mhc2_read_bwd"), 0);
                    assert_eq!(
                        count("mhc2_write_bwd_bf16"),
                        c.effective_layers() + c.dense_layers
                    );
                    assert_eq!(count("mhc2_write_bwd"), count("combine_grad"));
                    assert_eq!(count("combine"), visits * count("combine_grad"));
                    assert_eq!(count("gain_vec"), 2);
                    println!(
                        "D={} direct={direct} ck={ck} launches={} act={} tmp={} casts={} expands={}",
                        c.d,
                        tags.len(),
                        plan.sizes[1],
                        plan.sizes[2],
                        count("f32_to_bf16"),
                        count("bf16_to_f32_scaled_add")
                    );
                }
            }
        }
    }

    #[test]
    fn folded_post_gain_stays_separate() {
        let c = &cases()[1];
        let (lo, hi) = c.loop_layer_range().unwrap();
        let folded = (0..c.layers)
            .chain(lo..hi)
            .filter(|&i| c.post_width(i) != c.d)
            .count();
        assert!(folded > 0);
        let plan = Plan::build(c, runtime(2, 33, false), [NIL; 3]).unwrap();
        for tag in ["mhc2_read_fwd", "mhc2_read_bwd"] {
            assert_eq!(
                plan.tapes
                    .iter()
                    .flat_map(|t| t.f.iter().chain(&t.b))
                    .filter(|op| op.tag == tag)
                    .count(),
                folded
            );
        }
    }

    #[test]
    fn kora_150m_projection_cast_budget() {
        let c = &cases()[2];
        let mut rt = runtime(2, 4096, false);
        rt.ce_chunk = 1024;
        let plan = Plan::build(c, rt, [NIL; 3]).unwrap();
        let count = |tag| {
            plan.tapes
                .iter()
                .flat_map(|t| t.f.iter().chain(&t.b))
                .filter(|op| op.train && op.tag == tag)
                .count()
        };
        let casts = count("f32_to_bf16");
        let adds = count("bf16_to_f32_scaled_add");
        println!(
            "Kora-150M casts={casts}, conversions={adds}, GEMMs={}, batched={}",
            count("rocblas_gemm"),
            count("rocblas_batched_gemm")
        );
        assert!(casts <= 48 && adds <= 167);
        assert_eq!(count("projection_dz"), c.effective_layers());
        assert_eq!(count("pointer_extra"), 1);
        assert_eq!(count("relu_float"), 0);
        assert!(count("relu2_bf16_bwd") >= c.effective_layers());
        assert_eq!(count("relu2_bf16_fwd"), 2 * count("relu2_bf16_bwd"));
    }

    #[test]
    fn hash_hits_reuse_live_segments_once_per_backward() {
        let c = &cases()[0];
        for checkpoint in [false, true] {
            let plan = Plan::build(c, runtime(2, 33, checkpoint), [NIL; 3]).unwrap();
            let backward: Vec<_> = plan
                .tapes
                .iter()
                .rev()
                .flat_map(|t| t.b.iter())
                .filter(|op| op.train)
                .map(|op| op.tag)
                .collect();
            assert_eq!(backward.iter().filter(|&&k| k == "hit_count").count(), 1);
            assert!(
                backward
                    .windows(3)
                    .any(|w| { w == ["segment_build", "hit_count", "embed_engram_segments"] })
            );
            assert!(
                plan.tapes
                    .iter()
                    .all(|t| t.f.iter().all(|op| op.tag != "hit_count"))
            );
        }
    }

    #[test]
    fn static_layout() {
        for (c, b) in cases().into_iter().zip([1, 2, 2, 4]) {
            let rt = runtime(b, c.context, b == 4);
            let plan = Plan::build(&c, rt, [NIL; 3]).unwrap();
            let total = plan.sizes.iter().sum::<usize>();
            println!(
                "D={} B={} T={} {:?} {:.3} GiB",
                c.d,
                b,
                rt.seq,
                plan.sizes,
                total as f64 / 1073741824.
            );
            assert!(total < 24usize << 30);
            for t in &plan.tapes {
                assert!(!t.f.is_empty() && !t.b.is_empty());
            }
            assert_eq!(plan.reg.bias.len(), c.routed_sites_list.len());
            for k in plan.names {
                assert!(
                    CORE_HIP.contains(&format!("void {k}("))
                        || MODEL_HIP.contains(&format!("void {k}(")),
                    "{k}"
                );
            }
        }
    }
    #[test]
    fn single_pass_and_adaptive() {
        let base = KoraConfig::mini(KoraArch::Full)
            .with_vstack(true)
            .with_lean_v5(true);
        for c in [
            base.clone().with_vstack(false),
            base.clone().with_vstack(false).with_hybrid_deltanet(true),
            base.clone(),
            base.with_hybrid_deltanet(true),
            cases()[0].clone().with_adaptive_loop(true),
        ] {
            for ck in [false, true] {
                let mut rt = runtime(2, 33, ck);
                rt.use_bf16 = false;
                let plan = Plan::build(&c, rt, [NIL; 3]).unwrap();
                assert_eq!(
                    plan.reg.entries.iter().map(|p| p.numel).sum::<usize>(),
                    c.param_census().0
                );
                assert_eq!(
                    plan.reg.map.contains_key("ouro_halt.gate.bias"),
                    c.adaptive_loop
                );
                assert!(plan.reg.entries.iter().all(|e| e.bf16_ptr.is_null()));
            }
        }
    }

    #[test]
    fn archived_burn_shapes_when_available() {
        // The two older Mini artifacts include semantic weights. All other
        // records, including rank-zero controls and routing state, are shared.
        let root = Path::new(file!())
            .parent()
            .unwrap()
            .join("../../kora_rs_burn/artifacts");
        for (name, stack) in [
            ("mini_510m_ref.kbin", false),
            ("mini_vstack_ref.kbin", true),
        ] {
            let path = root.join(name);
            if !path.is_file() {
                continue;
            }
            let k = KbinFile::load(&path).unwrap();
            let mut c = KoraConfig::mini(KoraArch::Full)
                .with_vstack(stack)
                .with_lean_v5(true);
            if stack {
                c.kv = 2;
                c.mem = 32;
            }
            let r = Registry::make(&c, false, &mut Pool::default());
            r.records(false, |key, shape, _| {
                let t = k
                    .get(&key)
                    .unwrap_or_else(|| panic!("{name}: missing {key}"));
                assert_eq!(shape, t.shape, "{name}: {key}");
                Ok(())
            })
            .unwrap();
        }
    }
    #[test]
    fn checkpoint_replays_only_block_work() {
        let c = cases()[0].clone().with_adaptive_loop(true);
        let bases = [0x10000000usize, 0x20000000, 0x30000000].map(std::ptr::without_provenance_mut);
        let saved = Plan::build(&c, runtime(2, 33, false), bases).unwrap();
        let ck = Plan::build(&c, runtime(2, 33, true), bases).unwrap();
        assert!(ck.sizes[1] < saved.sizes[1]);
        for (orig, t) in saved.tapes.iter().zip(&ck.tapes) {
            assert_eq!(orig.f.len(), t.f.len());
            let replay: Vec<_> =
                t.b.iter()
                    .enumerate()
                    .filter_map(|(j, op)| {
                        t.f.iter()
                            .position(|f| Rc::ptr_eq(&f.run, &op.run))
                            .map(|idx| (j, idx))
                    })
                    .collect();
            assert_eq!(t.b.len(), orig.b.len() + replay.len());
            assert!(!replay.is_empty());
            for &(_, i) in &replay {
                assert!(t.f[i].remat && t.f[i].train && t.f[i].eval);
            }
            // Within each rematerialized block the forward order is preserved.
            // Between blocks the physical visits unwind in reverse.
            for pair in replay.windows(2) {
                let [(a, i), (b, j)] = pair else {
                    unreachable!()
                };
                assert_eq!(a + 1 == *b, i < j);
            }
        }
    }
    #[test]
    fn invalid_inputs_fail_during_planning() {
        let c = cases()[0].clone();
        for rt in [
            runtime(0, 32, false),
            runtime(1, 0, false),
            runtime(1, 129, true),
            ModelRuntimeConfig {
                ce_chunk: 0,
                ..runtime(1, 16, true)
            },
        ] {
            assert!(Plan::build(&c, rt, [NIL; 3]).is_err());
        }
        assert!(Plan::build(&c.with_loop_passes(3), runtime(1, 32, true), [NIL; 3]).is_err());
    }
}
