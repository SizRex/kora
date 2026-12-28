//! Standalone optimizer experiments from architecture proposal 07.
//! The polar functions return directions before NorMuon row scaling or decay.
//! Power-EMA observes committed physical weights and routing biases on the host.
//! The transfer plan describes coefficients. It never mutates the forward pass.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::path::Path;

use burn::tensor::{Device, FloatDType, Tensor};

use crate::config::{AmpPrecision, ArchMode, KoraConfig};
use crate::dynamics::KoraLoadStates;
use crate::kbin::{
    KbinArchive, KbinPayload, KbinTensor, load_pytorch_weights_strict, pytorch_weight_shapes,
    snapshot_pytorch_weights,
};
use crate::model::KoraModel;
use crate::optim_kora::FAST_QUINTIC;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolarExpressStep {
    pub a: f32,
    pub b: f32,
    pub c: f32,
}

#[derive(Clone, Debug)]
pub struct PolarExpressConfig {
    pub steps: Vec<PolarExpressStep>,
    pub safety_factor: f32,
    pub eps: f32,
}

impl PolarExpressConfig {
    // Keep the published decimals visible and round once to the execution dtype.
    fn schedule(coefficients: &[(f64, f64, f64)]) -> Self {
        Self {
            steps: coefficients
                .iter()
                .map(|&(a, b, c)| PolarExpressStep {
                    a: a as f32,
                    b: b as f32,
                    c: c as f32,
                })
                .collect(),
            safety_factor: 0.97,
            eps: 1e-7,
        }
    }

    /// Minimax on [0.020, 1] after normalization. Worst real-arithmetic error 0.09312.
    pub fn fast_3step() -> Self {
        Self::schedule(&[
            (7.7109692459, -22.1137547905, 16.2487430177),
            (3.2152759873, -2.4111720103, 0.5013000136),
            (2.2183077524, -1.5939896229, 0.4107478875),
        ])
    }

    /// Minimax on [0.005, 1] after normalization. Worst real-arithmetic error 0.08285.
    pub fn balanced_4step() -> Self {
        Self::schedule(&[
            (8.2987034914, -24.4304981482, 18.0903041931),
            (3.9152209605, -2.9211302322, 0.5592232598),
            (3.1746036571, -2.3804328339, 0.4978263935),
            (2.1894628398, -1.5672206835, 0.4078871580),
        ])
    }

    /// Continue polar4 with Eq. (7) on 1 +/- 0.08284693546186, giving e5 = 0.000356197.
    pub fn standard_5step() -> Self {
        let mut cfg = Self::balanced_4step();
        cfg.steps.push(PolarExpressStep {
            a: 1.882279208094115_f64 as f32,
            b: -1.258064443314274_f64 as f32,
            c: 0.375807355230768_f64 as f32,
        });
        cfg
    }

    /// Fixed quintic control. Optim510M's adaptive last two rounds are separate.
    pub fn legacy_ns5() -> Self {
        let (a, b, c) = FAST_QUINTIC;
        Self {
            steps: vec![PolarExpressStep { a, b, c }; 5],
            safety_factor: 0.97,
            eps: 1e-7,
        }
    }
}

/// Apply the same transform as one expert in a bank, preserving the input orientation.
pub fn polar_express_2d(g: Tensor<2>, cfg: &PolarExpressConfig, amp: AmpPrecision) -> Tensor<2> {
    let [rows, cols] = g.dims();
    polar_express_3d_batched(g.reshape([1, rows, cols]), cfg, amp).reshape([rows, cols])
}

/// Transform independent [experts, rows, cols] tiles with three batched GEMMs per round.
/// Gram powers and all reductions stay FP32 per Section 4.2. Only the rectangular
/// product opts into reduced operands. Its error needs separate device calibration.
pub fn polar_express_3d_batched(
    g: Tensor<3>,
    cfg: &PolarExpressConfig,
    amp: AmpPrecision,
) -> Tensor<3> {
    assert!(!cfg.steps.is_empty() && cfg.eps.is_finite() && cfg.eps > 0.0);
    assert!(cfg.safety_factor > 0.0 && cfg.safety_factor <= 1.0);
    let [_, rows, cols] = g.dims();
    let device = g.device();
    let reduced = amp != AmpPrecision::F32
        && device != Device::flex()
        && device.supports_dtype(amp.operand());
    let frob = |v: Tensor<3>| v.powf_scalar(2.0).sum_dim(2).sum_dim(1).sqrt();
    let g = g.cast(FloatDType::F32);
    let mut x = g.clone() / frob(g).clamp_min(cfg.eps);
    let tall = rows > cols;
    if tall {
        x = x.swap_dims(1, 2);
    }
    for (i, &PolarExpressStep { a, b, c }) in cfg.steps.iter().enumerate() {
        let gram = x.clone().matmul(x.clone().swap_dims(1, 2));
        let square = gram.clone().matmul(gram.clone());
        let correction = if i == 0 {
            // Reuse both products for Schatten-8 normalization, including zero tiles.
            let scale =
                frob(square.clone()).clamp_min(1e-12).powf_scalar(-0.25) * cfg.safety_factor;
            let s2 = scale.clone().powf_scalar(2.0);
            let s4 = s2.clone().powf_scalar(2.0);
            x = x * scale;
            gram * (s2 * b) + square * (s4 * c)
        } else {
            gram * b + square * c
        };
        let linear = x.clone() * a;
        let product = if reduced {
            correction
                .cast(amp.operand())
                .matmul(x.cast(amp.operand()))
                .cast(FloatDType::F32)
        } else {
            correction.matmul(x)
        };
        x = linear + product;
    }
    if tall { x.swap_dims(1, 2) } else { x }
}

/// The power in Eq. (14) is p = gamma + 1.
#[derive(Clone, Debug, PartialEq)]
pub struct PowerEmaProfile {
    pub name: String,
    pub gamma: f64,
}

type Weights = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

#[derive(Debug)]
pub struct PowerEma {
    profiles: Vec<(PowerEmaProfile, Weights)>,
    tokens_seen: u64,
    updates: usize,
}

fn averaged(name: &str) -> bool {
    name.starts_with("weight:")
        && ![".ema", ".ema1", ".ema2", "_ema"]
            .iter()
            .any(|suffix| name.ends_with(suffix))
}

fn check_profiles(profiles: &[(PowerEmaProfile, Weights)]) -> Result<(), String> {
    if profiles.is_empty() {
        return Err("Power-EMA needs at least one profile".into());
    }
    let mut names = HashSet::new();
    for (p, _) in profiles {
        if p.name.trim().is_empty()
            || p.name.chars().any(char::is_control)
            || !names.insert(&p.name)
            || !p.gamma.is_finite()
            || p.gamma <= -1.0
        {
            return Err(format!("invalid or duplicate Power-EMA profile {p:?}"));
        }
    }
    Ok(())
}

fn check_weights(weights: &Weights, reference: Option<&Weights>) -> Result<(), String> {
    if weights.is_empty() || reference.is_some_and(|r| r.len() != weights.len()) {
        return Err("incomplete Power-EMA weight set".into());
    }
    for (name, (shape, values)) in weights {
        if name.strip_prefix("weight:").is_none_or(str::is_empty)
            || !averaged(name)
            || shape.contains(&0)
            || shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) != Some(values.len())
            || reference.is_some_and(|r| r.get(name).map(|w| &w.0) != Some(shape))
            || !values.iter().all(|v| v.is_finite())
        {
            return Err(format!("invalid Power-EMA weight {name}"));
        }
    }
    Ok(())
}

impl PowerEma {
    /// Names must be unique and nonempty. Every gamma must be finite and greater than -1.
    pub fn new(gammas: &[(&str, f64)]) -> Self {
        let profiles = gammas
            .iter()
            .map(|&(name, gamma)| {
                (
                    PowerEmaProfile {
                        name: name.into(),
                        gamma,
                    },
                    Weights::new(),
                )
            })
            .collect::<Vec<_>>();
        check_profiles(&profiles).expect("invalid Power-EMA configuration");
        Self {
            profiles,
            tokens_seen: 0,
            updates: 0,
        }
    }

    /// Shorter histories have larger powers. Section 5.3 specifies p = 200, 100, 50.
    pub fn default_kora_profiles() -> Self {
        Self::new(&[("short", 199.0), ("medium", 99.0), ("long", 49.0)])
    }

    pub fn profile_names(&self) -> Vec<&str> {
        self.profiles.iter().map(|(p, _)| p.name.as_str()).collect()
    }

    pub fn tokens_seen(&self) -> u64 {
        self.tokens_seen
    }

    pub fn updates(&self) -> usize {
        self.updates
    }

    /// Record one accepted update. Zero valid tokens leave the clock and weights alone.
    /// Panics on invalid inputs. Use try_update to recover from a rejected snapshot.
    pub fn update(&mut self, model: &KoraModel, loads: &KoraLoadStates, step_tokens: u64) {
        self.try_update(model, loads, step_tokens)
            .expect("Power-EMA update failed");
    }

    /// Capture one CPU snapshot for all profiles. Validate it before modifying any average.
    pub fn try_update(
        &mut self,
        model: &KoraModel,
        loads: &KoraLoadStates,
        step_tokens: u64,
    ) -> Result<(), String> {
        if step_tokens == 0 {
            return Ok(());
        }
        if model.layers.iter().filter(|b| b.experts.is_some()).count() != loads.moe.len()
            || model.semantic.len() != loads.sem.len()
        {
            return Err("Power-EMA routing site mismatch".into());
        }
        let snapshot = snapshot_pytorch_weights(model, loads);
        if self.updates == 0 {
            for (name, shape) in pytorch_weight_shapes(model) {
                if snapshot.tensors.get(&name).is_none_or(|t| t.shape != shape) {
                    return Err(format!("invalid initial Power-EMA shape for {name}"));
                }
            }
        }
        let mut weights = Weights::new();
        for (name, tensor) in snapshot.tensors {
            if averaged(&name) {
                let KbinPayload::F32(values) = tensor.payload else {
                    return Err(format!("non-FP32 weight {name}"));
                };
                weights.insert(name, (tensor.shape, values));
            }
        }
        self.observe(weights, step_tokens)
    }

    fn observe(&mut self, weights: Weights, step: u64) -> Result<(), String> {
        if step == 0 {
            return Ok(());
        }
        let total = self
            .tokens_seen
            .checked_add(step)
            .ok_or("Power-EMA token overflow")?;
        let updates = self
            .updates
            .checked_add(1)
            .ok_or("Power-EMA update overflow")?;
        check_weights(&weights, (self.updates > 0).then_some(&self.profiles[0].1))?;
        if self.updates == 0 {
            let ((_, last), rest) = self.profiles.split_last_mut().unwrap();
            for (_, avg) in rest {
                *avg = weights.clone();
            }
            *last = weights;
        } else {
            // Form the smaller fraction directly, even when total exceeds 2^53.
            let log_ratio = if step <= self.tokens_seen {
                (-(step as f64) / total as f64).ln_1p()
            } else {
                (self.tokens_seen as f64 / total as f64).ln()
            };
            for (p, avg) in &mut self.profiles {
                let log_beta = (p.gamma + 1.0) * log_ratio;
                let alpha = -log_beta.exp_m1();
                let beta = log_beta.exp();
                for ((_, values), (_, current)) in avg.values_mut().zip(weights.values()) {
                    for (dst, &src) in values.iter_mut().zip(current) {
                        // FP64 intermediates avoid overflow on opposite finite FP32 extremes.
                        *dst = (beta * f64::from(*dst) + alpha * f64::from(src)) as f32;
                    }
                }
            }
        }
        self.tokens_seen = total;
        self.updates = updates;
        Ok(())
    }

    /// Install into a candidate model. Preserve live load EMAs exactly as TriSwa does.
    pub fn install_profile(
        &self,
        name: &str,
        model: &mut KoraModel,
        loads: &mut KoraLoadStates,
        device: &Device,
    ) -> Result<(), String> {
        let (_, weights) = self
            .profiles
            .iter()
            .find(|(p, _)| p.name == name)
            .ok_or_else(|| format!("unknown Power-EMA profile {name}"))?;
        if weights.is_empty() {
            return Err("Power-EMA has no accepted updates".into());
        }
        let mut base = snapshot_pytorch_weights(model, loads);
        if base.tensors.keys().filter(|k| averaged(k)).count() != weights.len() {
            return Err("Power-EMA model schema mismatch".into());
        }
        for (key, (shape, values)) in weights {
            let tensor = base
                .tensors
                .get_mut(key)
                .filter(|t| t.shape == *shape)
                .ok_or_else(|| format!("Power-EMA schema mismatch at {key}"))?;
            tensor.payload = KbinPayload::F32(values.clone());
        }
        load_pytorch_weights_strict(&base, model, loads, device)
    }
}

// KBIN0001 carries only i32 and f32. Preserve counters and IEEE-754 gamma bits
// in low/high word order, including clocks beyond the exact FP64 integer range.
fn words(n: u64) -> [i32; 2] {
    [n as i32, (n >> 32) as i32]
}

fn join_words(lo: i32, hi: i32) -> u64 {
    u64::from(lo as u32) | (u64::from(hi as u32) << 32)
}

fn take_words(archive: &mut KbinArchive, key: &str) -> Result<Vec<i32>, String> {
    match archive.tensors.remove(key) {
        Some(KbinTensor {
            shape,
            payload: KbinPayload::I32(v),
        }) if shape == [v.len()] => Ok(v),
        _ => Err(format!("invalid Power-EMA metadata {key}")),
    }
}

impl PowerEma {
    // A deterministic word-wise checksum detects accidental edits even when
    // all modified floats remain finite. BTreeMap fixes the tensor order.
    fn checksum(&self) -> u64 {
        let mut sum = 0xcbf29ce484222325_u64;
        let mut feed = |x: u64| sum = (sum ^ x).wrapping_mul(0x100000001b3);
        feed(self.tokens_seen);
        feed(self.updates as u64);
        for (profile, weights) in &self.profiles {
            feed(profile.name.len() as u64);
            for b in profile.name.bytes() {
                feed(u64::from(b));
            }
            feed(profile.gamma.to_bits());
            feed(weights.len() as u64);
            for (key, (shape, values)) in weights {
                feed(key.len() as u64);
                for b in key.bytes() {
                    feed(u64::from(b));
                }
                feed(shape.len() as u64);
                for &d in shape {
                    feed(d as u64);
                }
                for &v in values {
                    feed(u64::from(v.to_bits()));
                }
            }
        }
        sum
    }

    /// Stream borrowed host buffers into a synced temporary sibling, then rename it.
    pub fn save_kbin(&self, path: &Path) -> Result<(), String> {
        let [tl, th] = words(self.tokens_seen);
        let [ul, uh] = words(self.updates as u64);
        let [cl, ch] = words(self.checksum());
        let header = [
            self.profiles.len() as i32,
            self.profiles[0].1.len() as i32,
            tl,
            th,
            ul,
            uh,
            cl,
            ch,
        ];
        KbinArchive::save_stream(path, |out| {
            out.i32("power_ema.v1", &[header.len()], &header)?;
            for (i, (p, weights)) in self.profiles.iter().enumerate() {
                let mut meta = words(p.gamma.to_bits()).to_vec();
                meta.extend(p.name.bytes().map(i32::from));
                out.i32(&format!("profile.{i}"), &[meta.len()], &meta)?;
                for (key, (shape, values)) in weights {
                    out.f32(&format!("{i}:{key}"), shape, values)?;
                }
            }
            Ok(())
        })
        .map(|_| ())
    }

    /// Reject incomplete, inconsistent or nonfinite archives before returning any state.
    pub fn load_kbin(path: &Path) -> Result<Self, String> {
        let mut archive = KbinArchive::load(path)?;
        let [count, tensors, tl, th, ul, uh, cl, ch] = take_words(&mut archive, "power_ema.v1")?
            .try_into()
            .map_err(|_| "invalid Power-EMA header")?;
        let count = usize::try_from(count).map_err(|_| "invalid profile count")?;
        let tensors = usize::try_from(tensors).map_err(|_| "invalid tensor count")?;
        let tokens_seen = join_words(tl, th);
        let updates = usize::try_from(join_words(ul, uh)).map_err(|_| "update count overflow")?;
        if count == 0
            || count.checked_mul(1 + tensors) != Some(archive.tensors.len())
            || (updates == 0) != (tokens_seen == 0)
            || (updates == 0) != (tensors == 0)
            || updates as u64 > tokens_seen
        {
            return Err("inconsistent Power-EMA counts".into());
        }
        let mut profiles = Vec::new();
        for i in 0..count {
            let meta = take_words(&mut archive, &format!("profile.{i}"))?;
            let [lo, hi, bytes @ ..] = meta.as_slice() else {
                return Err("missing Power-EMA gamma".into());
            };
            let gamma = f64::from_bits(join_words(*lo, *hi));
            let bytes = bytes
                .iter()
                .copied()
                .map(u8::try_from)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| "invalid profile name byte")?;
            let name = String::from_utf8(bytes).map_err(|_| "invalid profile name encoding")?;
            profiles.push((PowerEmaProfile { name, gamma }, Weights::new()));
        }
        check_profiles(&profiles)?;
        for (record, tensor) in archive.tensors {
            let (index, key) = record.split_once(':').ok_or("invalid Power-EMA record")?;
            let i = index
                .parse::<usize>()
                .map_err(|_| "invalid profile index")?;
            if i >= count || index != i.to_string() {
                return Err(format!("unknown profile index {index}"));
            }
            let KbinPayload::F32(values) = tensor.payload else {
                return Err(format!("expected FP32 for {record}"));
            };
            profiles[i].1.insert(key.into(), (tensor.shape, values));
        }
        for (_, weights) in &profiles {
            if weights.len() != tensors {
                return Err("incomplete Power-EMA profile".into());
            }
            if tensors > 0 {
                check_weights(weights, Some(&profiles[0].1))?;
            }
        }
        let state = Self {
            profiles,
            tokens_seen,
            updates,
        };
        if state.checksum() != join_words(cl, ch) {
            return Err("Power-EMA checksum mismatch".into());
        }
        Ok(state)
    }
}

#[derive(Clone, Debug)]
pub struct GroupTransferScale {
    pub group: &'static str,
    pub lr_mult: f64,
    pub wd_mult: f64,
    pub init_std_mult: f64,
    pub rationale: String,
}

#[derive(Clone, Debug)]
pub struct SpectralMupPlan {
    pub source_name: String,
    pub target_name: String,
    pub scales: Vec<GroupTransferScale>,
    /// Fraction of original Optim510M polar GEMM work, using native E5 splits.
    pub polar_expert_flop_share_target: f64,
}

impl fmt::Display for SpectralMupPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Spectral muP / CompleteP   {} -> {}",
            self.source_name, self.target_name
        )?;
        writeln!(
            f,
            "{:<24} {:>10} {:>10} {:>10}  Basis",
            "Group", "LR x", "WD x", "Init std x"
        )?;
        writeln!(f, "{:-<24} {:-<10} {:-<10} {:-<10}  -----", "", "", "", "")?;
        for s in &self.scales {
            writeln!(
                f,
                "{:<24} {:>10.6} {:>10.6} {:>10.6}  {}",
                s.group, s.lr_mult, s.wd_mult, s.init_std_mult, s.rationale
            )?;
        }
        write!(
            f,
            "Target expert share of native polar GEMMs: {:.2}%",
            self.polar_expert_flop_share_target * 100.0
        )
    }
}

/// Forward-only gains from Sections 3.2 and 3.4. Applying them to an optimizer
/// rate would double scale a residual branch or change tied input embeddings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompletePGains {
    pub tied_logits: f64,
    pub mhc_write: f64,
    pub depth_route: f64,
    pub static_write: f64,
    pub semantic_write: f64,
}

fn ratio(old: usize, new: usize) -> f64 {
    assert!(old > 0 && new > 0, "positive transfer dimensions required");
    old as f64 / new as f64
}

impl CompletePGains {
    pub fn between(source: &KoraConfig, target: &KoraConfig) -> Self {
        let gain = |old: usize, new: usize| ratio(old.max(1), new.max(1)).min(1.0);
        Self {
            tied_logits: ratio(source.d, target.d),
            mhc_write: gain(source.layers, target.layers),
            depth_route: gain(source.layers - 1, target.layers - 1),
            static_write: gain(source.static_layers.len(), target.static_layers.len()),
            semantic_write: gain(source.readers.len(), target.readers.len()),
        }
    }
}

/// Exact Section 2.4 fractional shrink per target step for known group LR curves.
/// Pass the actual scheduled rates including D2 and the target LR multiplier.
/// Conditional masks can only realize part of this unconditional budget.
pub fn matched_decay_fractions(source_lr: &[f64], source_wd: f64, target_lr: &[f64]) -> Vec<f64> {
    assert!(source_wd.is_finite() && source_wd >= 0.0);
    let log_product: f64 = source_lr
        .iter()
        .map(|&lr| {
            assert!(lr >= 0.0 && lr * source_wd < 1.0);
            (-lr * source_wd).ln_1p()
        })
        .sum();
    let area: f64 = target_lr.iter().sum();
    assert!(area.is_finite() && target_lr.iter().all(|&lr| lr >= 0.0));
    if area == 0.0 || log_product == 0.0 {
        return vec![0.0; target_lr.len()];
    }
    target_lr
        .iter()
        .map(|lr| -(log_product * (lr / area)).exp_m1())
        .collect()
}

fn aligned(rows: usize, cols: usize) -> bool {
    let short = rows.min(cols);
    short >= 32 && short.is_multiple_of(32)
}

// Section 4.3 counts actual tiles, including both matrices of every stored
// expert. Only the 2D registration path has an Adam alignment fallback.
fn polar_cost(cfg: &KoraConfig) -> (f64, f64) {
    let cost = |r: usize, c: usize| {
        let s = r.min(c) as f64;
        let l = r.max(c) as f64;
        s * s * (4.0 * l + 2.0 * s)
    };
    let tile = |r, c| if aligned(r, c) { cost(r, c) } else { 0.0 };
    let (d, h) = (cfg.d, cfg.head());
    let kv = if cfg.output_vocab < cfg.vocab {
        2.0 * cfg.kv as f64 * tile(h, d)
    } else {
        2.0 * tile(cfg.kv * h, d)
    };
    let mut total = cfg.layers as f64 * (cfg.heads as f64 * tile(h, d) + kv + tile(d, d));
    let mut experts = 0.0;
    for i in 0..cfg.layers {
        total += 2.0 * tile(cfg.block_ff_width(i), d);
        if cfg.is_routed(i) {
            experts += 2.0 * cfg.experts as f64 * cost(cfg.expert_width, d);
        }
    }
    if cfg.arch == ArchMode::Full {
        total += cfg.static_layers.len() as f64 * tile(d, 2 * cfg.mem)
            + cfg.readers.len() as f64
                * (2.0 * cfg.sem_heads as f64 * tile(cfg.sem_key, d)
                    + tile(d, cfg.sem_heads * cfg.sem_value))
            + 3.0 * tile(64, d);
    }
    (experts, total + experts)
}

struct Ledger {
    batch_ratio: f64,
    scales: Vec<GroupTransferScale>,
}

impl Ledger {
    fn add(
        &mut self,
        group: &'static str,
        lr: f64,
        init: f64,
        decayed: bool,
        why: impl Into<String>,
    ) {
        self.scales.push(GroupTransferScale {
            group,
            lr_mult: lr,
            wd_mult: if decayed { self.batch_ratio / lr } else { 1.0 },
            init_std_mult: init,
            rationale: why.into(),
        });
    }

    fn fixed(&mut self, group: &'static str, why: impl Into<String>) {
        self.add(group, 1.0, 1.0, false, why);
    }

    fn dot(&mut self, group: &'static str, fan: f64, why: &str) {
        self.add(group, fan, fan.sqrt(), true, why);
    }

    fn tile(
        &mut self,
        group: &'static str,
        old: (usize, usize),
        new: (usize, usize),
        init: f64,
        why: &str,
    ) {
        let (r, c) = new;
        let (r0, c0) = old;
        let (lr, basis) = if group.starts_with("moe.expert.") || aligned(r, c) {
            ((ratio(r, r0) * ratio(c0, c)).sqrt(), "polar")
        } else {
            (ratio(c0, c), "Adam fallback")
        };
        self.add(
            group,
            lr,
            init,
            true,
            format!("{basis} {r0}x{c0} -> {r}x{c}, {why}"),
        );
    }

    fn ffn(&mut self, source: &KoraConfig, target: &KoraConfig) {
        let per_layer = source.layer_ff_widths.is_some() || target.layer_ff_widths.is_some();
        let mut seen = [false; 2];
        for i in 0..target.layers {
            let routed = target.is_routed(i);
            let slot = usize::from(routed);
            if !per_layer && seen[slot] {
                continue;
            }
            seen[slot] = true;
            // Match relative depth within the same branch type. Integer cross
            // products preserve exact ties, and min_by_key picks the lower index.
            let j = (0..source.layers)
                .filter(|&j| source.is_routed(j) == routed)
                .min_by_key(|&j| (j * (target.layers - 1)).abs_diff(i * (source.layers - 1)));
            let base = if routed { source.shared } else { source.ff };
            let old = j.map_or(base, |j| source.block_ff_width(j));
            let new = target.block_ff_width(i);
            let (d0, d) = (source.d, target.d);
            let (up, down, active0, active) = if routed {
                (
                    "ffn.shared.up",
                    "ffn.shared.down",
                    old + 2 * source.expert_width,
                    new + 2 * target.expert_width,
                )
            } else {
                ("ffn.dense.up", "ffn.dense.down", old, new)
            };
            let tag = if per_layer {
                format!("L{i} ")
            } else {
                String::new()
            };
            let init = ratio(active0, active).sqrt();
            let why = format!("{tag}active width {active0} -> {active}");
            self.tile(
                up,
                (old, d0),
                (new, d),
                ratio(d0, d).sqrt(),
                &format!("{tag}fan-in"),
            );
            self.tile(down, (d0, old), (d, new), init, &why);
            if routed {
                let (w0, w) = (source.expert_width, target.expert_width);
                self.tile(
                    "moe.expert.up",
                    (w0, d0),
                    (w, d),
                    ratio(d0, d).sqrt(),
                    &format!("{tag}one tile per expert"),
                );
                self.tile("moe.expert.down", (d0, w0), (d, w), init, &why);
            }
        }
    }
}

/// Relative to the source role's peak, using the target schedule. Eq. (2) fixes
/// K and V to per-head tiles on both sides. The cost census uses native splits.
/// Supplied V1 widths are authoritative. Nonuniform FFNs emit rows in layer order.
///
/// WD x is the LR-area ratio for equal token horizons and identical mean
/// schedule factors (Section 2.4, first order). For different schedules or
/// exact discrete decay use matched_decay_fractions with the two actual curves.
/// D1 and zero-decay controls are unchanged. Batch size affects exposure and
/// integrated shrink, never the spectral learning-rate coefficient.
pub fn compute_spectral_mup_plan(
    source_name: &str,
    source: &KoraConfig,
    target_name: &str,
    target: &KoraConfig,
    source_batch_tokens: usize,
    target_batch_tokens: usize,
) -> SpectralMupPlan {
    source.validate();
    target.validate();
    let batch_ratio = ratio(target_batch_tokens, source_batch_tokens);
    let mut ledger = Ledger {
        batch_ratio,
        scales: Vec::new(),
    };
    let gains = CompletePGains::between(source, target);
    let (d0, d) = (source.d, target.d);
    let width = ratio(d0, d);
    let fan = width.sqrt();
    ledger.fixed(
        "embedding/lm_head",
        format!("tied D1 rows, forward logits x{:.6}", gains.tied_logits),
    );
    ledger.fixed("norm.gains", "RMS, Q/K, FoldedNorm and final gains");
    for group in ["attention.q", "attention.kv"] {
        ledger.tile(
            group,
            (source.head(), d0),
            (target.head(), d),
            fan,
            "per head",
        );
    }
    ledger.tile("attention.out", (d0, d0), (d, d), fan, "square output");
    ledger.ffn(source, target);
    if target.arch != ArchMode::Dense {
        ledger.dot("attention.output_gate", width, "hidden dot product");
        ledger.dot("mhc.proj", width, "2d input, fixed four logits");
        ledger.fixed(
            "mhc.controls",
            format!("fixed offsets, transport and write x{:.6}", gains.mhc_write),
        );
        ledger.fixed("canon", "four taps per channel");
        ledger.dot("depth.query", width, "scale both D2 endpoints");
        ledger.fixed(
            "depth.controls",
            format!(
                "identity and value logits, route displacement x{:.6}",
                gains.depth_route
            ),
        );
        ledger.fixed("depth.backout", "fixed stream mix and anchor coefficients");
        if target.vstack {
            ledger.fixed("depth.v4", "convex value anchor logits");
        }
    }
    if target.arch == ArchMode::Full {
        if !target.routed_sites_list.is_empty() {
            ledger.dot("moe.router", width, "top-2 router logit");
        }
        let (m0, m) = (source.mem, target.mem);
        for (group, old, new) in [
            ("memory.tables.0", source.bi, target.bi),
            ("memory.tables.1", source.tri, target.tri),
        ] {
            ledger.add(
                group,
                1.0,
                1.0,
                true,
                format!(
                    "E4 per hit, expected lookups x{:.6}",
                    batch_ratio * ratio(old, new)
                ),
            );
        }
        if target.vstack {
            ledger.dot("memory.v3.band_gates", width, "context dot product");
            ledger.dot("memory.v3.gate_m", ratio(m0, m), "five/three slice bands");
            ledger.fixed("memory.v3.controls", "band biases and stream logits");
        } else {
            ledger.dot(
                "memory.gate",
                ratio(d0 + 2 * m0, d + 2 * m),
                "hidden and two table features",
            );
            ledger.fixed("memory.gate.bias", "fixed gate offset");
        }
        ledger.tile(
            "memory.out",
            (d0, 2 * m0),
            (d, 2 * m),
            ratio(m0, m).sqrt(),
            &format!("static write x{:.6}", gains.static_write),
        );

        let (k0, k) = (source.sem_key, target.sem_key);
        let key = ratio(k0, k).sqrt();
        let (v0, v) = (
            source.sem_heads * source.sem_value,
            target.sem_heads * target.sem_value,
        );
        ledger.add(
            "bank.k1/k2",
            key,
            key,
            false,
            "angular update on normalized side keys",
        );
        ledger.fixed("bank.u", "16-dimensional XOR key");
        let value_hits = batch_ratio
            * ratio(source.sem_side, target.sem_side).powi(2)
            * ratio(target.readers.len().max(1), source.readers.len().max(1));
        ledger.fixed(
            "bank.values",
            format!("per-coordinate Adam, expected lookups x{value_hits:.6}"),
        );
        ledger.tile(
            "semantic.query",
            (k0, d0),
            (k, d),
            fan,
            "two sides per head",
        );
        ledger.tile(
            "semantic.out",
            (d0, v0),
            (d, v),
            ratio(v0, v).sqrt(),
            &format!("semantic write x{:.6}", gains.semantic_write),
        );
        ledger.fixed("semantic.controls", "temperature, read gains and bias");
        if target.vstack {
            ledger.dot("semantic.v2.gate_ctx", width, "context per head");
            ledger.dot(
                "semantic.v2.gate_r",
                ratio(source.sem_value, target.sem_value),
                "read per head",
            );
            ledger.fixed("semantic.v2.controls", "sharpness and stream logits");
        } else {
            ledger.dot(
                "semantic.gate",
                ratio(d0 + v0, d + v),
                "hidden and concatenated reads",
            );
        }
        for group in ["pointer.q", "pointer.k", "pointer.v"] {
            ledger.tile(group, (64, d0), (64, d), fan, "monolithic DualCopyDoc");
        }
        ledger.add(
            "pointer.head_ctrl",
            width,
            1.0,
            true,
            "zero initialization retained",
        );
        ledger.dot(
            "pointer.gate",
            ratio(d0 + 65, d + 65),
            "hidden plus 65 features",
        );
        ledger.fixed(
            "pointer.controls",
            "gains, scales, biases, betas, confidence and witnesses",
        );
        if target.vstack {
            ledger.add(
                "pointer.v5.verify",
                1.0,
                1.0,
                true,
                "32-channel verification and agreement",
            );
            ledger.fixed(
                "pointer.v5.controls",
                "small gates and mixture coefficients",
            );
        }
    }
    let (experts, total) = polar_cost(target);
    SpectralMupPlan {
        source_name: source_name.into(),
        target_name: target_name.into(),
        scales: ledger.scales,
        polar_expert_flop_share_target: if total > 0.0 { experts / total } else { 0.0 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim_kora::KoraSchedule;
    use burn::tensor::TensorData;
    use std::fs;

    #[test]
    fn minimax_extrema_alternate_at_the_published_errors() {
        let certify = |cfg: PolarExpressConfig, mut lo: f64, errors: &[f64]| {
            let mut hi = 1.0;
            assert_eq!(cfg.steps.len(), errors.len());
            for (s, &e) in cfg.steps.iter().zip(errors) {
                let (a, b, c) = (f64::from(s.a), f64::from(s.b), f64::from(s.c));
                let det = (9.0 * b * b - 20.0 * a * c).sqrt();
                let root = |x: f64| ((-3.0 * b + x) / (10.0 * c)).sqrt();
                let points = [lo, root(-det), root(det), hi];
                assert!(points.windows(2).all(|p| p[0] < p[1]));
                for (i, x) in points.into_iter().enumerate() {
                    let y = x * (a + x * x * (b + c * x * x));
                    let expected = if i % 2 == 0 { 1.0 - e } else { 1.0 + e };
                    assert!((y - expected).abs() < 4e-6);
                }
                lo = 1.0 - e;
                hi = 1.0 + e;
            }
        };
        certify(
            PolarExpressConfig::fast_3step(),
            0.020,
            &[0.8459574731, 0.5134808154, 0.0931175112],
        );
        certify(
            PolarExpressConfig::standard_5step(),
            0.005,
            &[
                0.9585095363,
                0.8377642372,
                0.4950745298,
                0.0828469355,
                0.0003561969,
            ],
        );
    }

    #[test]
    fn dense_spectral_sweep_distinguishes_covered_and_uncovered_modes() {
        let sweep = |cfg: PolarExpressConfig, first: u32| {
            (first..=10000)
                .map(|i| {
                    let y = cfg.steps.iter().fold(f64::from(i) / 10000.0, |x, s| {
                        x * (f64::from(s.a) + x * x * (f64::from(s.b) + x * x * f64::from(s.c)))
                    });
                    assert!(y > 0.0 && y.is_finite());
                    (1.0 - y).abs()
                })
                .fold(0.0, f64::max)
        };
        let fast = sweep(PolarExpressConfig::fast_3step(), 100);
        let covered = sweep(PolarExpressConfig::fast_3step(), 200);
        let balanced = sweep(PolarExpressConfig::balanced_4step(), 100);
        let standard = sweep(PolarExpressConfig::standard_5step(), 100);
        assert!(fast < 0.477 && covered < 0.0932);
        assert!(balanced < 0.083 && standard < 0.00036);
        assert!(balanced < sweep(PolarExpressConfig::legacy_ns5(), 100));
        eprintln!(
            "Normalized sweep: fast={fast:.6}, fast>=0.02={covered:.6}, balanced={balanced:.6}, standard={standard:.6}"
        );
    }

    // U diag(a,b) V^T with orthonormal columns on both sides.
    fn rotated(a: f32, b: f32) -> [f32; 6] {
        [0.48 * a, 0.64 * a, -0.6 * b, 0.36 * a, 0.48 * a, 0.8 * b]
    }

    fn gram_errors(tile: &[f32]) -> (f64, f64) {
        let dot = |x: &[f32], y: &[f32]| {
            x.iter()
                .zip(y)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
        };
        let (x, y) = tile.split_at(3);
        let (a, b, c) = (dot(x, x), dot(x, y), dot(y, y));
        let gap = (a - c).hypot(2.0 * b);
        let sv_err = [gap, -gap].map(|g| (((a + c + g) / 2.0).sqrt() - 1.0).abs());
        let frob = ((a - 1.0).powi(2) + (c - 1.0).powi(2) + 2.0 * b * b).sqrt();
        (sv_err[0].max(sv_err[1]), frob)
    }

    #[test]
    fn polar_tall_wide_and_expert_banks_match_their_known_svd() {
        let dev = Device::flex();
        let modes = [0.01_f32, 0.021, 0.034, 0.1, 0.25, 0.6, 0.75, 1.0];
        let input: Vec<_> = modes
            .iter()
            .enumerate()
            .flat_map(|(i, &x)| {
                let scale = if i % 2 == 0 { 0.002 } else { 37.0 };
                rotated(scale, x * scale)
            })
            .collect();
        let bank = Tensor::<3>::from_data(TensorData::new(input, [modes.len(), 2, 3]), &dev);
        let fast = PolarExpressConfig::fast_3step();
        let balanced = PolarExpressConfig::balanced_4step();
        let standard = PolarExpressConfig::standard_5step();
        let legacy = PolarExpressConfig::legacy_ns5();
        assert_eq!(
            [&fast, &balanced, &standard, &legacy].map(|p| 3 * p.steps.len()),
            [9, 12, 15, 15]
        );
        for tall in [false, true] {
            let evaluate = |cfg: &PolarExpressConfig| {
                let g = if tall {
                    bank.clone().swap_dims(1, 2)
                } else {
                    bank.clone()
                };
                let dims = g.dims();
                let y = polar_express_3d_batched(g, cfg, AmpPrecision::Bf16);
                assert_eq!(y.dims(), dims);
                let wide = if tall { y.swap_dims(1, 2) } else { y };
                let values = wide.into_data().try_to_vec::<f32>().unwrap();
                let mut worst = (0.0_f64, 0.0_f64);
                for (&x, tile) in modes.iter().zip(values.as_chunks::<6>().0) {
                    let single = Tensor::<2>::from_data(
                        TensorData::new(rotated(1.0, x).to_vec(), [2, 3]),
                        &dev,
                    );
                    let single = if tall { single.transpose() } else { single };
                    let out = polar_express_2d(single, cfg, AmpPrecision::F16);
                    assert_eq!(out.dims(), [dims[1], dims[2]]);
                    let out = if tall { out.transpose() } else { out };
                    let out = out.into_data().try_to_vec::<f32>().unwrap();
                    let norm = (1.0 + f64::from(x).powi(8)).powf(0.125);
                    let apply = |s: f64| {
                        cfg.steps.iter().fold(0.97 * s / norm, |z, p| {
                            f64::from(p.a) * z
                                + f64::from(p.b) * z.powi(3)
                                + f64::from(p.c) * z.powi(5)
                        }) as f32
                    };
                    let exact = rotated(apply(1.0), apply(f64::from(x)));
                    for ((&a, b), c) in tile.iter().zip(out).zip(exact) {
                        assert!(
                            (a - c).abs() < 0.001 && (b - c).abs() < 0.001,
                            "{x}: {a} {b} {c}"
                        );
                    }
                    let (err, gram) = gram_errors(tile);
                    if cfg.steps.len() == 3 && x >= 0.021 {
                        assert!(err < 0.094 && gram < 0.28);
                    }
                    worst = (worst.0.max(err), worst.1.max(gram));
                }
                worst
            };
            let [f, b, s, l] = [&fast, &balanced, &standard, &legacy].map(evaluate);
            eprintln!(
                "tall={tall} (max singular error, Gram Frobenius) fast={f:?} balanced={b:?} standard={s:?} legacy={l:?}"
            );
            // The input 0.01 maps to 0.0097, outside polar3's certified band.
            assert!(f.0 < 0.492 && f.1 < 0.77);
            assert!(b.0 < 0.084 && b.1 < 0.246);
            assert!(s.0 < 0.0005 && s.1 < 0.0013);
            assert!(b.0 <= l.0 && b.1 <= l.1);
        }
    }

    #[test]
    fn zero_and_rank_one_keep_their_null_space() {
        let dev = Device::flex();
        let mut data = vec![0.0_f32; 12];
        data[6] = -1.0;
        let bank = Tensor::<3>::from_data(TensorData::new(data, [2, 2, 3]), &dev);
        for cfg in [
            PolarExpressConfig::fast_3step(),
            PolarExpressConfig::balanced_4step(),
            PolarExpressConfig::standard_5step(),
            PolarExpressConfig::legacy_ns5(),
        ] {
            let y = polar_express_3d_batched(bank.clone(), &cfg, AmpPrecision::F32);
            let mut y = y.into_data().try_to_vec::<f32>().unwrap();
            assert!(y.remove(6) < -0.6);
            assert!(y.iter().all(|&x| x == 0.0));
        }
    }

    fn sample(x: f32) -> Weights {
        Weights::from([("weight:x".into(), (vec![], vec![x]))])
    }

    #[test]
    fn power_ema_exact_token_masses_and_subdivision() {
        let mut ema = PowerEma::default_kora_profiles();
        assert_eq!(ema.profile_names(), ["short", "medium", "long"]);
        let powers = [200, 100, 50];
        for i in 1..=512 {
            ema.observe(sample(i as f32), 2048).unwrap();
        }
        for ((p, weights), power) in ema.profiles.iter().zip(powers) {
            assert_eq!(p.gamma + 1.0, f64::from(power));
            let exact = (1..=512)
                .map(|i| {
                    let x = f64::from(i);
                    x * ((x / 512.0).powi(power) - ((x - 1.0) / 512.0).powi(power))
                })
                .sum::<f64>();
            // Independent direct powers, rounding once per FP32 snapshot.
            // Each local rounding error survives with mass (i / 512)^p.
            let mut rounded = 0.0_f32;
            let mut bound = 0.0;
            for i in 1..=512 {
                let x = f64::from(i);
                let beta = ((x - 1.0) / x).powi(power);
                let next = x + beta * (f64::from(rounded) - x);
                rounded = next as f32;
                bound += (f64::from(rounded) - next).abs() * (x / 512.0).powi(power);
            }
            assert_eq!(weights["weight:x"].1[0], rounded);
            assert!((f64::from(rounded) - exact).abs() <= bound + 1e-10);
        }
        let mut single =
            PowerEma::new(&[("uniform", 0.0), ("quadratic", 1.0), ("fractional", 0.5)]);
        let mut split = PowerEma::new(&[("uniform", 0.0), ("quadratic", 1.0), ("fractional", 0.5)]);
        for (x, n) in [(1.0, 7), (0.0, 31), (0.0, 2)] {
            single.observe(sample(x), n).unwrap();
            split.observe(sample(x), 1).unwrap();
            split.observe(sample(x), n - 1).unwrap();
        }
        for state in [single, split] {
            assert_eq!(state.tokens_seen(), 40);
            for (p, w) in state.profiles {
                assert!(
                    (f64::from(w["weight:x"].1[0]) - (7.0_f64 / 40.0).powf(p.gamma + 1.0)).abs()
                        < 1e-7
                );
            }
        }
    }

    #[test]
    fn power_ema_rejects_bad_samples_before_commit_and_handles_large_clocks() {
        let mut ema = PowerEma::new(&[("uniform", 0.0)]);
        ema.observe(sample(f32::NAN), 0).unwrap();
        assert_eq!(ema.updates(), 0);
        ema.observe(sample(0.0), u64::MAX - 1).unwrap();
        for bad in [
            sample(f32::NAN),
            sample(f32::INFINITY),
            Weights::new(),
            Weights::from([("weight:x".into(), (vec![1], vec![1.0]))]),
        ] {
            assert!(ema.observe(bad, 1).is_err());
        }
        assert_eq!(ema.updates(), 1);
        ema.observe(sample(1.0), 1).unwrap();
        assert_eq!(ema.profiles[0].1["weight:x"].1[0], 1.0 / u64::MAX as f32);
        assert!(ema.observe(sample(1.0), 1).is_err());
        assert_eq!((ema.tokens_seen(), ema.updates()), (u64::MAX, 2));
    }

    #[test]
    fn mini_install_restores_weights_and_bias_but_preserves_live_emas() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        let mut model = KoraModel::new(&cfg, &dev);
        let mut loads = KoraLoadStates::new(&cfg, &dev);
        let mut ema = PowerEma::default_kora_profiles();
        ema.update(&model, &loads, 0);
        assert!(
            ema.install_profile("long", &mut model, &mut loads, &dev)
                .is_err()
        );
        let original = snapshot_pytorch_weights(&model, &loads);
        let id = model.emb.id;
        let mut incomplete = loads.clone();
        incomplete.moe.pop();
        assert!(ema.try_update(&model, &incomplete, 97).is_err());
        assert_eq!(ema.tokens_seen(), 0);
        ema.update(&model, &loads, 97);
        let mut changed = snapshot_pytorch_weights(&model, &loads);
        for tensor in changed.tensors.values_mut() {
            let KbinPayload::F32(data) = &mut tensor.payload else {
                unreachable!()
            };
            data.fill(0.25);
        }
        load_pytorch_weights_strict(&changed, &mut model, &mut loads, &dev).unwrap();
        ema.update(&model, &loads, 3);
        assert!(
            ema.install_profile("unknown", &mut model, &mut loads, &dev)
                .is_err()
        );
        let path = std::env::temp_dir().join(format!("kora_mini_ema_{}.kbin", std::process::id()));
        ema.save_kbin(&path).unwrap();
        let mut restored = PowerEma::load_kbin(&path).unwrap();
        fs::remove_file(path).unwrap();
        assert_eq!(restored.profiles, ema.profiles);
        assert_eq!((restored.tokens_seen(), restored.updates()), (100, 2));
        restored
            .install_profile("long", &mut model, &mut loads, &dev)
            .unwrap();
        assert_eq!(model.emb.id, id);
        let installed = snapshot_pytorch_weights(&model, &loads);
        let beta = 0.97_f64.powi(50);
        for (name, tensor) in original.tensors {
            let actual = installed.get(&name);
            assert_eq!(actual.shape, tensor.shape);
            let keep = name.ends_with(".ema")
                || name.ends_with(".ema1")
                || name.ends_with(".ema2")
                || name.ends_with("_ema");
            for (&a, &b) in tensor.as_f32().iter().zip(actual.as_f32()) {
                let expected = if keep {
                    0.25
                } else {
                    beta * f64::from(a) + (1.0 - beta) * 0.25
                };
                assert!((expected - f64::from(b)).abs() < 1e-6, "{name}");
            }
        }
        restored.update(&model, &loads, 11);
        ema.update(&model, &loads, 11);
        assert_eq!(restored.profiles, ema.profiles);
        let other = KoraConfig::mini(ArchMode::Full);
        let mut other_model = KoraModel::new(&other, &dev);
        let before = other_model.emb.val().into_data();
        assert!(
            ema.install_profile("long", &mut other_model, &mut loads, &dev)
                .is_err()
        );
        assert_eq!(other_model.emb.val().into_data(), before);
    }

    #[test]
    fn atomic_kbin_rejects_bad_metadata_payload_and_partial_overwrite() {
        let path =
            std::env::temp_dir().join(format!("kora_ema_corruption_{}.kbin", std::process::id()));
        let mut state = PowerEma::new(&[("a", 0.125), ("b", 1.0)]);
        state.save_kbin(&path).unwrap();
        assert_eq!(PowerEma::load_kbin(&path).unwrap().updates(), 0);
        state.observe(sample(3.0), (1_u64 << 54) + 17).unwrap();
        state.save_kbin(&path).unwrap();
        let saved = fs::read(&path).unwrap();
        state.profiles[1].1.get_mut("weight:x").unwrap().0 = vec![2];
        assert!(state.save_kbin(&path).is_err());
        assert_eq!(saved, fs::read(&path).unwrap());
        assert_eq!(
            PowerEma::load_kbin(&path).unwrap().tokens_seen(),
            state.tokens_seen()
        );
        for i in [0, saved.len() - 4, saved.len() - 1] {
            let mut bad = saved.clone();
            bad[i] ^= 1;
            fs::write(&path, bad).unwrap();
            assert!(PowerEma::load_kbin(&path).is_err());
        }
        fs::write(&path, &saved[..saved.len() - 1]).unwrap();
        assert!(PowerEma::load_kbin(&path).is_err());
        fs::write(&path, saved).unwrap();
        let good = KbinArchive::load(&path).unwrap();
        for fault in 0..6 {
            let mut bad = good.tensors.clone();
            let key = "1:weight:x";
            match fault {
                0 => {
                    bad.remove(key);
                }
                1 => {
                    bad.insert("profile.1".into(), bad["profile.0"].clone());
                }
                2 => bad.get_mut(key).unwrap().shape = vec![1],
                3 => bad.get_mut(key).unwrap().payload = KbinPayload::F32(vec![f32::NAN]),
                4 => bad.get_mut(key).unwrap().payload = KbinPayload::I32(vec![42]),
                _ => {
                    let mut meta = bad["profile.1"].as_i32().to_vec();
                    meta[..2].copy_from_slice(&words(f64::INFINITY.to_bits()));
                    bad.get_mut("profile.1").unwrap().payload = KbinPayload::I32(meta);
                }
            }
            let items = bad
                .into_iter()
                .map(|(k, t)| (k, t.shape, t.payload))
                .collect::<Vec<_>>();
            KbinArchive::save(&path, &items).unwrap();
            assert!(PowerEma::load_kbin(&path).is_err(), "fault {fault}");
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn transfer_is_identity_for_all_presets_including_vstack() {
        for arch in [ArchMode::Full, ArchMode::Trunk, ArchMode::Dense] {
            for cfg in [
                KoraConfig::mini(arch),
                KoraConfig::arena_25m(arch, 128),
                KoraConfig::flagship_510m(arch, 128),
            ] {
                for vstack in [false, true] {
                    let cfg = cfg.clone().with_vstack(vstack);
                    let plan = compute_spectral_mup_plan("ref", &cfg, "ref", &cfg, 4096, 4096);
                    assert!(!plan.scales.is_empty());
                    for s in plan.scales {
                        assert_eq!(
                            [s.lr_mult, s.wd_mult, s.init_std_mult],
                            [1.0; 3],
                            "{}",
                            s.group
                        );
                    }
                    if arch != ArchMode::Full {
                        assert_eq!(plan.polar_expert_flop_share_target, 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn arena_to_flagship_reproduces_the_transfer_card_and_native_flops() {
        let a = KoraConfig::arena_25m(ArchMode::Full, 1024);
        let f = KoraConfig::flagship_510m(ArchMode::Full, 1024);
        let plan = compute_spectral_mup_plan("Arena25M", &a, "Flagship510M", &f, 65536, 65536);
        let row = |name| plan.scales.iter().find(|r| r.group == name).unwrap();
        for (group, lr, init) in [
            ("embedding/lm_head", 1.0, 1.0),
            ("mhc.proj", 1.0 / 3.0, (1.0_f64 / 3.0).sqrt()),
            ("moe.router", 1.0 / 3.0, (1.0_f64 / 3.0).sqrt()),
            ("depth.query", 1.0 / 3.0, (1.0_f64 / 3.0).sqrt()),
            (
                "attention.q",
                (1.0_f64 / 3.0).sqrt(),
                (1.0_f64 / 3.0).sqrt(),
            ),
            (
                "attention.kv",
                (1.0_f64 / 3.0).sqrt(),
                (1.0_f64 / 3.0).sqrt(),
            ),
            ("attention.out", 1.0, (1.0_f64 / 3.0).sqrt()),
            (
                "ffn.dense.up",
                (11.0_f64 / 6.0).sqrt(),
                (1.0_f64 / 3.0).sqrt(),
            ),
            (
                "ffn.dense.down",
                (6.0_f64 / 11.0).sqrt(),
                (576.0_f64 / 3168.0).sqrt(),
            ),
            (
                "ffn.shared.up",
                (5.0_f64 / 3.0).sqrt(),
                (1.0_f64 / 3.0).sqrt(),
            ),
            (
                "ffn.shared.down",
                (3.0_f64 / 5.0).sqrt(),
                (864.0_f64 / 3168.0).sqrt(),
            ),
            ("moe.expert.up", 1.0, (1.0_f64 / 3.0).sqrt()),
            ("moe.expert.down", 1.0, (864.0_f64 / 3168.0).sqrt()),
            ("memory.tables.0", 1.0, 1.0),
            ("memory.gate", 320.0 / 896.0, (320.0_f64 / 896.0).sqrt()),
            ("memory.out", 1.5_f64.sqrt(), 0.5_f64.sqrt()),
            (
                "semantic.query",
                (1.0_f64 / 3.0).sqrt(),
                (1.0_f64 / 3.0).sqrt(),
            ),
            ("semantic.out", 0.75_f64.sqrt(), 0.5),
            ("semantic.gate", 0.3, 0.3_f64.sqrt()),
            ("bank.k1/k2", 1.0, 1.0),
            ("bank.values", 1.0, 1.0),
            ("pointer.v", (1.0_f64 / 3.0).sqrt(), (1.0_f64 / 3.0).sqrt()),
            ("pointer.gate", 321.0 / 833.0, (321.0_f64 / 833.0).sqrt()),
        ] {
            let s = row(group);
            assert!((s.lr_mult - lr).abs() < 1e-14, "{group}");
            assert!((s.init_std_mult - init).abs() < 1e-14, "{group}");
            assert!((s.wd_mult * lr - 1.0).abs() < 1e-14, "{group}");
        }
        let gains = CompletePGains::between(&a, &f);
        assert_eq!(gains.tied_logits, 1.0 / 3.0);
        assert_eq!(gains.mhc_write, 12.0 / 14.0);
        assert_eq!(gains.depth_route, 11.0 / 13.0);
        assert!(plan.to_string().is_ascii());
        assert!((plan.polar_expert_flop_share_target - 0.9007).abs() < 0.00005);
        let (expert, total) = polar_cost(&a);
        assert!((expert / total - 0.8074).abs() < 0.00005);
        assert!((5.0 * total / 1e9 - 129.67).abs() < 0.005);
        assert!((5.0 * polar_cost(&f).1 / 1e9 - 9415.26).abs() < 0.005);
        assert!((5.0 * polar_cost(&a.with_vstack(true)).1 / 1e9 - 128.92).abs() < 0.005);
        eprintln!("{plan}");
    }

    #[test]
    fn vstack_transfer_uses_layer_widths_and_separates_batch_from_gain() {
        let a = KoraConfig::arena_25m(ArchMode::Full, 1024).with_vstack(true);
        let mut f = KoraConfig::flagship_510m(ArchMode::Full, 1024).with_vstack(true);
        let mut widths: Vec<_> = (0..f.layers).map(|i| f.block_ff_width(i)).collect();
        widths[2] = 223;
        f.layer_ff_widths = Some(widths);
        let plan = compute_spectral_mup_plan("A", &a, "F", &f, 32768, 65536);
        let same = compute_spectral_mup_plan("A", &a, "F", &f, 65536, 65536);
        for (x, y) in plan.scales.iter().zip(&same.scales) {
            assert_eq!(x.lr_mult, y.lr_mult);
            assert_eq!(x.init_std_mult, y.init_std_mult);
        }
        let row = |name| plan.scales.iter().find(|r| r.group == name).unwrap();
        assert_eq!(row("semantic.v2.gate_r").lr_mult, 0.25);
        assert_eq!(row("semantic.v2.gate_r").wd_mult, 8.0);
        assert_eq!(row("memory.v3.gate_m").lr_mult, 0.5);
        assert_eq!(row("depth.v4").wd_mult, 1.0);
        assert_eq!(row("pointer.v5.verify").wd_mult, 2.0);
        assert!(row("ffn.shared.up").rationale.contains("Adam fallback"));
        assert_eq!(row("ffn.shared.up").lr_mult, 1.0 / 3.0);
        assert_eq!(
            row("moe.expert.down").init_std_mult,
            (800.0_f64 / (223.0 + 1728.0)).sqrt()
        );
        assert_eq!(row("moe.expert.up").lr_mult, 1.0);
        assert!(!plan.scales.iter().any(|r| r.group == "memory.gate"));
    }

    #[test]
    fn schedule_decay_preserves_the_discrete_product_across_d2_curves() {
        let curve = |schedule: KoraSchedule, scale: f64| {
            (1..=schedule.steps)
                .map(|t| scale * schedule.at(t).lr("control_vec", 4.0))
                .collect::<Vec<_>>()
        };
        let source = curve(KoraSchedule::new_arena_cosine(120, 32768, true), 1.0);
        let target = curve(KoraSchedule::new(60, 65536, true), 1.0 / 3.0);
        let delta = matched_decay_fractions(&source, 0.015, &target);
        let before = source.iter().map(|lr| 1.0 - 0.015 * lr).product::<f64>();
        let after = delta.iter().map(|x| 1.0 - x).product::<f64>();
        assert!((before - after).abs() < 2e-15);
        assert_eq!(matched_decay_fractions(&source, 0.03, &[0.0]), [0.0]);
        assert_eq!(matched_decay_fractions(&source, 0.0, &[1.0]), [0.0]);
    }
}
