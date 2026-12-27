//! CPU-only training estimates and comparisons of completed telemetry runs.
//!
//! Models both full autograd and layer-wise activation checkpointing (`remat.rs`,
//! 1 live block graph at a time) together with analytical `O(ce_chunk)` Copy-CE.
//! Workspace and allocator overhead are estimates. A passing plan still
//! needs a measured device high-water mark.

use std::collections::{BTreeMap, HashSet};
use std::fmt::{self, Write as _};
use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::config::{AmpPrecision, ArchMode, KoraConfig};
use crate::eval::DEFAULT_CURRICULUM_CONTEXTS;
use crate::telemetry::{self, Eval4DomainMetric, RunSeries, RunSummary, StepMetric, SvgTheme};
use crate::train::{OptimMode, step_batches};

const MIB: f64 = 1_048_576.0;
const GIB: f64 = 1_073_741_824.0;

#[derive(Clone, Debug)]
pub struct PlanSpec {
    pub cfg: KoraConfig,
    pub optim: OptimMode,
    pub precision: AmpPrecision,
    pub micro_batch: usize,
    pub accum: usize,
    pub seq_len: usize,
    pub ce_chunk: usize,
    pub grad_ckpt: bool,
    pub target_vram_gib: f64,
}

#[derive(Clone, Debug, Default)]
pub struct VramBreakdown {
    pub weights_bytes: u64,
    pub compute_weights_bytes: u64,
    pub grads_bytes: u64,
    pub optim_state_bytes: u64,
    pub activations_bytes: u64,
    pub ce_chunk_logits_bytes: u64,
    pub copy_doc_bytes: u64,
    pub allocator_overhead_bytes: u64,
    pub total_bytes: u64,
    pub total_gib: f64,
    pub headroom_gib: f64,
    pub fits: bool,
    pub tokens_per_step: usize,
    pub approx_tflops_per_step: f64,
    pub recommendation: String,
}

impl VramBreakdown {
    pub fn mib(&self) -> f64 {
        self.total_bytes as f64 / MIB
    }

    pub fn gib(&self) -> f64 {
        self.total_gib
    }

    fn overflowed(&self) -> bool {
        self.tokens_per_step == usize::MAX || self.total_bytes == u64::MAX
    }
}

impl fmt::Display for VramBreakdown {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "{:<28} {:>12} {:>9}",
            "Training VRAM estimate", "MiB", "GiB"
        )?;
        for (label, bytes) in [
            ("FP32 master weights", self.weights_bytes),
            ("Compute weights", self.compute_weights_bytes),
            ("FP32 gradients", self.grads_bytes),
            ("Optimizer state", self.optim_state_bytes),
            ("Activations and workspace", self.activations_bytes),
            ("Analytical CE workspace", self.ce_chunk_logits_bytes),
            ("CopyDoc scores", self.copy_doc_bytes),
            ("Allocator reserve (15%)", self.allocator_overhead_bytes),
            ("Total", self.total_bytes),
        ] {
            writeln!(
                f,
                "{label:<28} {:>12.2} {:>9.3}",
                bytes as f64 / MIB,
                bytes as f64 / GIB
            )?;
        }
        let status = if self.fits {
            "PASS"
        } else if self.total_bytes == 0 || self.overflowed() {
            "INVALID PLAN"
        } else {
            "OVER BUDGET"
        };
        writeln!(
            f,
            "{status} | headroom {:+.3} GiB | {} tokens/step | ~{:.3} TFLOP/step",
            self.headroom_gib, self.tokens_per_step, self.approx_tflops_per_step
        )?;
        write!(f, "{}", self.recommendation)
    }
}

// Bound the usize arithmetic in expected_full_counts before using it. The largest
// terms are the expert banks, semantic values, and the two independent lookups.
fn valid_shape(c: &KoraConfig) -> bool {
    if c.layers == 0
        || c.depth_stride == 0
        || c.d == 0
        || c.kv == 0
        || c.heads == 0
        || !c.d.is_multiple_of(c.heads)
        || !c.head().is_multiple_of(4)
        || !c.heads.is_multiple_of(c.kv)
        || c.output_vocab == 0
        || c.output_vocab > c.vocab
        || c.ff == 0
        || c.layer_ff_widths
            .as_ref()
            .is_some_and(|w| w.len() != c.layers || w.contains(&0))
        || (c.arch == ArchMode::Full
            && (c.static_layers.len() > c.layers
                || c.readers.len() > c.layers
                || c.routed_sites_list.len() > c.layers
                || c.routed_sites_list.windows(2).any(|p| p[0] >= p[1])
                || c.routed_sites_list.last().is_some_and(|&i| i >= c.layers)
                || c.expert_width == 0
                || c.top_k != 2
                || c.top_k > c.experts))
    {
        return false;
    }
    let largest_ff = c
        .layer_ff_widths
        .iter()
        .flatten()
        .copied()
        .max()
        .unwrap_or(0);
    let width =
        c.d.max(c.mem)
            .max(c.ff)
            .max(c.shared)
            .max(largest_ff)
            .max(c.expert_width)
            .max(c.sem_key)
            .max(c.sem_value)
            .max(c.sem_side)
            .max(64);
    // Conservative upper bounds also reject infeasible iteration counts before
    // traversing layers. Table row counts can be much larger than hidden sizes.
    let limit = usize::MAX / 8;
    let within = |dims: &[usize]| dims.iter().copied().fold(1usize, usize::saturating_mul) <= limit;
    c.layers <= u16::MAX as usize
        && within(&[c.layers, width, width, 64])
        && within(&[c.layers, c.experts, c.d, c.expert_width.max(1), 4])
        && within(&[c.sem_heads, width, width, c.layers.max(c.sem_side), 8])
        && within(&[c.vocab, c.d])
        && within(&[c.bi.saturating_add(c.tri), c.mem.max(1)])
}

struct Ledger {
    stored: usize,
    active: usize,
    state: usize,
}

fn parameter_ledger(c: &KoraConfig, optim: OptimMode) -> Ledger {
    let (d, h, l) = (c.d, c.head(), c.layers);
    let g = c.kv * h;
    let full = c.arch == ArchMode::Full;
    let gated = c.arch != ArchMode::Dense;
    let mut trunk = l * (2 * d * (d + g) + usize::from(gated) * d * c.heads);
    let mut norms = l * (d + 2 * h) + d;
    let mut momentum = 0;
    let mut rows = 0;
    // Match Optim510M's 2D split alignment and logical output rows. In
    // particular, some of the pyramidal FFN widths fall back to AdamW.
    let mut matrix = |copies: usize, out: usize, input: usize| {
        let short = out.min(input);
        if short >= 32 && short.is_multiple_of(32) {
            momentum += copies * out * input;
            rows += copies * out;
        }
    };
    matrix(l * c.heads, h, d);
    matrix(l * 2, g, d);
    matrix(l, d, d);
    for i in 0..l {
        let w = c.block_ff_width(i);
        trunk += 2 * d * w;
        norms += c.post_width(i);
        matrix(1, w, d);
        matrix(1, d, w);
    }
    let mut balanced = c.vocab * d;
    let (stored, active) = if full {
        let counts = c.expected_full_counts();
        balanced += (c.bi + c.tri) * c.mem;
        matrix(c.static_layers.len(), d, 2 * c.mem);
        matrix(c.readers.len() * 2 * c.sem_heads, c.sem_key, d);
        matrix(c.readers.len(), d, c.sem_heads * c.sem_value);
        matrix(3, 64, d);
        // Expert banks are registered directly as 3D NorMuon parameters.
        let banks = c.routed_sites_list.len() * c.experts;
        momentum += banks * 2 * d * c.expert_width;
        rows += banks * (d + c.expert_width);
        (counts.stored, counts.active)
    } else {
        let mut stored = balanced + trunk + norms;
        if gated {
            // Two mHC projections, Canon taps, depth routing, and backout.
            stored += l * 24 * d + (l - 1) * (d + 1 + c.kv) + 1;
            if l.div_ceil(c.depth_stride) >= 4 {
                stored += 3;
            }
            if c.vstack {
                for i in 1..l {
                    let anchors = i.div_ceil(c.depth_stride).min(3);
                    if anchors >= 2 {
                        stored += anchors * c.kv;
                    }
                }
            }
        }
        (stored, stored)
    };
    let state = match optim {
        OptimMode::Kora => stored + (stored - momentum - balanced) + rows,
        // Burn's Muon group includes the attention output gate, but excludes
        // routed 3D weights, memory projections and the pointer.
        OptimMode::Muon => 2 * stored - trunk,
        OptimMode::AdamW => 2 * stored,
    };
    Ledger {
        stored,
        active,
        state,
    }
}

// Match RoutedExperts::forward and pack_rows. Padded physical rows still
// participate in both projections, and select copies both banks once per tile.
fn expert_bytes(c: &KoraConfig, operand: usize, tokens: u64) -> u64 {
    let experts = c.experts as u64;
    let (rows, tiles) = if experts <= 8 || tokens <= 256 {
        (tokens.saturating_mul(experts), 0)
    } else {
        let routes = tokens.saturating_mul(c.top_k as u64);
        let width = routes.div_ceil(experts).div_ceil(32).saturating_mul(32);
        let tiles = routes.div_ceil(width).saturating_add(experts - 1);
        (tiles.saturating_mul(width), tiles)
    };
    let per_row = operand * c.d + 4 * (2 * c.expert_width + c.d);
    // Up uses the compute dtype. The squared ReLU and down bank stay FP32.
    let per_tile = c.d * c.expert_width * (operand + 4);
    rows.saturating_mul(per_row as u64)
        .saturating_add(tiles.saturating_mul(per_tile as u64))
}

// Exclude pairwise tensors. Use the actual K/V width for broadcast GQA.
// With `--grad-ckpt`, `remat.rs` stores only per-layer stream boundaries and
// shared reads across all L layers, and replays one transformer block at a time.
fn linear_activations(c: &KoraConfig, operand: usize, tokens: u64, grad_ckpt: bool) -> u64 {
    let (d, g) = (c.d, c.kv * c.head());
    let streams = if c.arch == ArchMode::Dense { 1 } else { 2 };
    let anchors = if streams == 2 {
        c.layers.div_ceil(c.depth_stride)
    } else {
        0
    };
    let value_slots = if streams == 2 {
        if c.vstack { anchors.min(3) } else { 1 }
    } else {
        0
    };
    let reader_elems = |cfg: &KoraConfig| {
        3 * cfg.d
            + 1
            + cfg.sem_heads
                * (6 * cfg.sem_key + 2 * cfg.sem_value + 3 * cfg.sem_side + 4 * (3 + cfg.sem_value))
    };

    if grad_ckpt {
        // Surviving checkpoint tape + accumulated shared-read gradient edges.
        let mut tape = 8 + c.head() / 2 + (streams + 2) * d + c.layers * streams * d;
        if streams == 2 {
            tape += 2 * (anchors * d + value_slots * g);
        }
        if c.arch == ArchMode::Full {
            tape += 8 + 1 + 512 + 4 * c.mem + 2 * c.readers.len() * c.sem_heads * c.sem_key;
        }
        let tape_bytes = tokens.saturating_mul((4 * tape) as u64);

        // Peak live autodiff graph across any single replayed block.
        let mut peak_layer = 0u64;
        for i in 0..c.layers {
            let width = c.block_ff_width(i);
            let mut layer = 4 * ((4 * streams + 4) * d + 3 * g + 12 + 2 * c.heads + 2 * width)
                + operand * 3 * d;
            let mut extra = 0u64;
            if c.arch == ArchMode::Full && c.static_layers.contains(&i) {
                layer += 4 * (2 * d + 1);
            }
            if c.arch == ArchMode::Full && c.readers.contains(&i) {
                layer += 4 * reader_elems(c);
            }
            if c.is_routed(i) {
                layer += 4 * (c.experts + 3 * c.top_k);
                extra = expert_bytes(c, operand, tokens);
            }
            let total = tokens.saturating_mul(layer as u64).saturating_add(extra);
            peak_layer = peak_layer.max(total);
        }
        return tape_bytes.saturating_add(peak_layer);
    }

    let mut shared = 8 + c.head() / 2 + (streams + 2) * d;
    if streams == 2 {
        shared += anchors * d + value_slots * g;
    }
    if c.arch == ArchMode::Full {
        // Salted indices, table reads, injection sites, pointer and CE records.
        shared += 8 + 2 * c.mem + 1 + c.static_layers.len() * (2 * d + 1) + 512;
        // Raw/normalized queries and reads, three score grids, four selected
        // values with their indices and probabilities, and the reader gate.
        shared += c.readers.len() * reader_elems(c);
    }
    let mut bytes = tokens.saturating_mul((4 * shared) as u64);
    for i in 0..c.layers {
        let width = c.block_ff_width(i);
        // Residual streams, normalization, controls, Q/K, mixed V, context
        // and FFN. The three projection inputs use the selected operand size.
        let mut layer =
            4 * ((4 * streams + 4) * d + 3 * g + 12 + 2 * c.heads + 2 * width) + operand * 3 * d;
        if c.is_routed(i) {
            layer += 4 * (c.experts + 3 * c.top_k);
            bytes = bytes.saturating_add(expert_bytes(c, operand, tokens));
        }
        bytes = bytes.saturating_add(tokens.saturating_mul(layer as u64));
    }
    bytes
}

// Sum query_len * prefix_end for all full blocks and the final short block.
// The closed form also bounds planning time for oversized input dimensions.
fn causal_pairs(seq_len: usize) -> u64 {
    let t = seq_len as u128;
    let q = match seq_len {
        0..=256 => return (t * t) as u64,
        257..=1024 => 256,
        _ => 512,
    };
    let end = t / q * q;
    let pairs = end * (end + q) / 2 + (t - end) * t;
    pairs.min(u128::from(u64::MAX)) as u64
}

fn retained_attention_bytes(s: &PlanSpec) -> u64 {
    // Full autograd keeps exp input, numerator and probabilities across all L
    // layers. Layer-wise remat (`remat.rs`) keeps only 1 live layer at a time.
    let active_layers = if s.grad_ckpt { 1 } else { s.cfg.layers as u64 };
    causal_pairs(s.seq_len)
        .saturating_mul(s.micro_batch as u64)
        .saturating_mul(s.cfg.heads as u64)
        .saturating_mul(active_layers)
        .saturating_mul(4 * 3)
}

fn budget(s: &PlanSpec, ledger: &Ledger) -> VramBreakdown {
    let c = &s.cfg;
    let operand = if s.precision == AmpPrecision::F32 {
        4
    } else {
        2
    };
    let tokens = s.micro_batch.saturating_mul(s.seq_len);
    let tokens_per_step = tokens.saturating_mul(s.accum);
    let pairs = (tokens as u64).saturating_mul(s.seq_len as u64);
    let weights_bytes = (ledger.stored as u64).saturating_mul(4);
    let compute_weights_bytes = if operand == 2 {
        (ledger.stored as u64).saturating_mul(2)
    } else {
        0
    };
    let optim_state_bytes = (ledger.state as u64).saturating_mul(4);
    // Analytical O(ce_chunk) Copy-CE (`copy_ce_loss_and_grads_chunked`) runs
    // on `without_autodiff()` in FP32: 2 transient `[ce_chunk, V_out]` buffers,
    // concurrent `demb_lm` accumulator + chunk `update` (`2 * V_out * d`), and
    // the concatenated `dh` gradient (`2 * tokens * d` during `Tensor::cat`).
    let ce_chunk_logits_bytes = (s.ce_chunk as u64)
        .saturating_mul(c.output_vocab as u64)
        .saturating_mul(8)
        .saturating_add(
            (c.output_vocab as u64)
                .saturating_mul(c.d as u64)
                .saturating_mul(8),
        )
        .saturating_add((tokens as u64).saturating_mul(c.d as u64).saturating_mul(8));
    let mut activations_bytes = linear_activations(c, operand, tokens as u64, s.grad_ckpt);
    // Reserve E2 AdaSemReg projection angles when enabled (`readers * sem_heads * rows * 1024 * 4`).
    if c.arch == ArchMode::Full && c.enable_e2_sigreg && !c.readers.is_empty() {
        let e2_rows = if c.output_vocab < c.vocab && tokens >= 6 * 64 {
            (tokens as u64).div_ceil(6)
        } else {
            tokens as u64
        };
        let e2_angles = (c.readers.len() as u64)
            .saturating_mul(c.sem_heads as u64)
            .saturating_mul(e2_rows)
            .saturating_mul(1024)
            .saturating_mul(4);
        activations_bytes = activations_bytes.saturating_add(e2_angles);
    }
    // Keep a full-size reserve for two reusable FP32 backward planes and
    // the shared document bias. Only the retained maps are triangular.
    activations_bytes = activations_bytes
        .saturating_add(retained_attention_bytes(s))
        .saturating_add(pairs.saturating_mul(4 * (2 * c.heads as u64 + 1)));
    let mut copy_doc_bytes = 0;
    if c.arch == ArchMode::Full {
        // Two score planes are reported separately. Six masks, two shared
        // positional planes, and seven saved Witness/softmax intermediates
        // per head (base, shift, ratio, credit, exp, numerator, attention).
        copy_doc_bytes = pairs.saturating_mul(8);
        activations_bytes = activations_bytes
            .saturating_add(pairs.saturating_mul(4 * (6 + 2 * 7)))
            .saturating_add((s.seq_len as u64).saturating_pow(2).saturating_mul(8));
    }
    // During accumulation the incoming backward graph can still own one
    // gradient set in addition to the persistent accumulator.
    if s.accum > 1 {
        activations_bytes = activations_bytes.saturating_add(weights_bytes);
    }
    let subtotal = [
        weights_bytes,
        compute_weights_bytes,
        weights_bytes,
        optim_state_bytes,
        activations_bytes,
        ce_chunk_logits_bytes,
        copy_doc_bytes,
    ]
    .into_iter()
    .fold(0u64, u64::saturating_add);
    let allocator_overhead_bytes = (u128::from(subtotal) * 15).div_ceil(100) as u64;
    let total_bytes = subtotal.saturating_add(allocator_overhead_bytes);
    let total_gib = total_bytes as f64 / GIB;
    let headroom_gib = s.target_vram_gib - total_gib;
    // Causal QK and PV each take two FLOPs per channel and pair. Backward
    // adds two more matrix products per contraction; layer-wise remat replays
    // trunk forward blocks once (~+1/3 non-embedding forward FLOPs).
    let attention_mult = if s.grad_ckpt { 16.0 } else { 12.0 };
    let trunk_mult = if s.grad_ckpt { 8.0 } else { 6.0 };
    let attention = attention_mult * c.layers as f64 * c.d as f64 * causal_pairs(s.seq_len) as f64
        / s.seq_len as f64;
    let approx_tflops_per_step =
        (trunk_mult * ledger.active as f64 + attention) * tokens_per_step as f64 / 1e12;
    VramBreakdown {
        weights_bytes,
        compute_weights_bytes,
        grads_bytes: weights_bytes,
        optim_state_bytes,
        activations_bytes,
        ce_chunk_logits_bytes,
        copy_doc_bytes,
        allocator_overhead_bytes,
        total_bytes,
        total_gib,
        headroom_gib,
        fits: total_bytes != u64::MAX && tokens_per_step != usize::MAX && headroom_gib >= 0.0,
        tokens_per_step,
        approx_tflops_per_step,
        recommendation: String::new(),
    }
}

fn curriculum_specs(spec: &PlanSpec, tokens: usize) -> [PlanSpec; 3] {
    DEFAULT_CURRICULUM_CONTEXTS.map(|seq_len| {
        let (accum, micro_batch) = step_batches(tokens / seq_len, spec.micro_batch);
        PlanSpec {
            seq_len,
            micro_batch,
            accum,
            ..spec.clone()
        }
    })
}

fn suggest(s: &PlanSpec, ledger: &Ledger, curriculum: bool) -> String {
    let mut trial = s.clone();
    trial.grad_ckpt = true;
    let tokens = s.micro_batch * s.seq_len * s.accum;
    // Try the original chunk first, then halve it. Every candidate preserves
    // the sequence length and the exact number of tokens per optimizer step.
    loop {
        trial.ce_chunk = s.ce_chunk.min(trial.micro_batch * s.seq_len);
        loop {
            // CLI flags describe the user's base geometry. Recheck every
            // context so a phase-specific accumulation cannot change the budget.
            let estimate = if curriculum {
                curriculum_specs(&trial, tokens)
                    .iter()
                    .map(|phase| budget(phase, ledger))
                    .max_by_key(|peak| peak.total_bytes)
                    .unwrap()
            } else {
                budget(&trial, ledger)
            };
            if estimate.fits {
                return format!(
                    "Try --batch {} --accum {} --ce-chunk {} --grad-ckpt ({:.2} GiB, {} tokens/step). Verify replay and peak memory.",
                    trial.micro_batch,
                    trial.accum,
                    trial.ce_chunk,
                    estimate.total_gib,
                    estimate.tokens_per_step
                );
            }
            if trial.ce_chunk == 1 {
                break;
            }
            trial.ce_chunk /= 2;
        }
        if trial.micro_batch == 1 {
            break;
        }
        trial.micro_batch = if trial.micro_batch.is_multiple_of(2) {
            trial.micro_batch / 2
        } else {
            1
        };
        trial.accum = s.micro_batch * s.accum / trial.micro_batch;
    }
    let action = if curriculum {
        "Reduce the maximum context or increase available VRAM."
    } else {
        "Shorten --seq or increase available VRAM."
    };
    format!(
        "Even --batch 1 --accum {} --ce-chunk 1 --grad-ckpt exceeds the budget. {action}",
        trial.accum
    )
}

/// Estimate peak training storage for one device. The CE charge reserves the
/// requested chunk even when the last microbatch would use fewer rows.
/// Invalid or overflowing plans never pass admission.
pub fn estimate_vram_budget(spec: &PlanSpec) -> VramBreakdown {
    estimate_phase(spec, None)
}

fn estimate_phase(spec: &PlanSpec, curriculum: Option<&PlanSpec>) -> VramBreakdown {
    if !valid_shape(&spec.cfg)
        || spec.micro_batch == 0
        || spec.accum == 0
        || spec.seq_len == 0
        || spec.seq_len > spec.cfg.context
        || spec.ce_chunk == 0
        || !spec.target_vram_gib.is_finite()
        || spec.target_vram_gib <= 0.0
    {
        return VramBreakdown {
            recommendation: "Invalid plan. Check the model dimensions and use positive batch, accumulation, sequence, CE chunk and finite VRAM target.".into(),
            ..Default::default()
        };
    }
    let ledger = parameter_ledger(&spec.cfg, spec.optim);
    let mut estimate = budget(spec, &ledger);
    estimate.recommendation = if estimate.overflowed() {
        "Plan exceeds integer limits. Reduce batch, accumulation, sequence length or CE chunk."
            .into()
    } else {
        let action = if estimate.fits {
            "Verify peak memory before scaling.".into()
        } else {
            suggest(curriculum.unwrap_or(spec), &ledger, curriculum.is_some())
        };
        if spec.grad_ckpt {
            format!(
                "Layer-wise remat replays 1 of {} layers ({:.3} GiB peak attention) with analytical O(ce_chunk) CE ({:.3} GiB). {action}",
                spec.cfg.layers,
                retained_attention_bytes(spec) as f64 / GIB,
                estimate.ce_chunk_logits_bytes as f64 / GIB,
            )
        } else {
            format!(
                "Full autograd retains 3x attention maps across {} layers ({:.3} GiB) with analytical O(ce_chunk) CE ({:.3} GiB). {action}",
                spec.cfg.layers,
                retained_attention_bytes(spec) as f64 / GIB,
                estimate.ce_chunk_logits_bytes as f64 / GIB,
            )
        }
    };
    estimate
}

/// Estimate all three contexts under the trainer's exact global token budget
/// and microbatch cap. Invalid geometry returns no phases and fails admission.
pub fn estimate_curriculum_vram_budget(
    spec: &PlanSpec,
) -> (VramBreakdown, Vec<(usize, VramBreakdown)>) {
    let original = estimate_vram_budget(spec);
    if original.total_bytes == 0 || original.overflowed() {
        return (original, Vec::new());
    }
    let tokens = original.tokens_per_step;
    if DEFAULT_CURRICULUM_CONTEXTS
        .iter()
        .any(|&seq| !tokens.is_multiple_of(seq))
    {
        return (
            VramBreakdown {
                recommendation:
                    "Invalid curriculum. Global batch tokens must be divisible by 4096.".into(),
                ..Default::default()
            },
            Vec::new(),
        );
    }
    let phases: Vec<_> = curriculum_specs(spec, tokens)
        .iter()
        .map(|phase| (phase.seq_len, estimate_phase(phase, Some(spec))))
        .collect();
    let (seq, worst) = phases.iter().max_by_key(|(_, b)| b.total_bytes).unwrap();
    let mut peak = worst.clone();
    peak.recommendation = format!("Peak curriculum context {seq}. {}", peak.recommendation);
    (peak, phases)
}

#[derive(Clone, Debug)]
pub struct RunComparisonEntry {
    pub name: String,
    pub dir: PathBuf,
    pub steps: usize,
    pub tokens_seen: u64,
    pub avg_tok_per_sec: f64,
    pub final_bpb: Option<f64>,
    pub best_eval: Option<Eval4DomainMetric>,
    pub step_metrics: Vec<StepMetric>,
}

#[derive(Clone, Debug)]
pub struct ComparisonReport {
    pub entries: Vec<RunComparisonEntry>,
    pub markdown: String,
    pub bpb_dark_svg: PathBuf,
    pub bpb_light_svg: PathBuf,
    pub throughput_dark_svg: PathBuf,
    pub throughput_light_svg: PathBuf,
    pub eval4_dark_svg: Option<PathBuf>,
    pub eval4_light_svg: Option<PathBuf>,
    pub markdown_path: PathBuf,
}

// Telemetry exposes JSONL readers but only a writer for RunSummary. Read that
// specific schema (scalar fields and one flat best_eval object). Never search
// for keys inside a quoted run name or cast an integer counter through f64.
fn quoted_len(text: &str) -> Result<usize, String> {
    let mut chars = text
        .strip_prefix('"')
        .ok_or("expected quoted field")?
        .chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Ok(text.len() - chars.as_str().len()),
            '\0'..='\u{1f}' => return Err("unescaped control in string".into()),
            '\\' => match chars.next() {
                Some('u')
                    if (0..4).all(|_| chars.next().is_some_and(|c| c.is_ascii_hexdigit())) => {}
                Some('"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't') => {}
                _ => return Err("invalid string escape".into()),
            },
            _ => {}
        }
    }
    Err("unterminated string".into())
}

fn summary_fields(text: &str) -> Result<BTreeMap<&str, &str>, String> {
    let mut rest = text
        .trim()
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or("expected a summary object")?
        .trim();
    let mut fields = BTreeMap::new();
    loop {
        let end = quoted_len(rest)?;
        let key = &rest[1..end - 1];
        rest = rest[end..]
            .trim_start()
            .strip_prefix(':')
            .ok_or("expected field separator")?
            .trim_start();
        let len = match rest.as_bytes().first() {
            Some(b'"') => quoted_len(rest)?,
            Some(b'{') if key == "best_eval" => rest.find('}').ok_or("unterminated best_eval")? + 1,
            _ => rest.find(',').unwrap_or(rest.len()),
        };
        let value = rest[..len].trim_end();
        if value.is_empty() || fields.insert(key, value).is_some() {
            return Err(format!("invalid or duplicate field {key:?}"));
        }
        rest = rest[len..].trim_start();
        if rest.is_empty() {
            return Ok(fields);
        }
        rest = rest
            .strip_prefix(',')
            .ok_or("expected comma between fields")?
            .trim_start();
    }
}

fn number<T: std::str::FromStr>(fields: &BTreeMap<&str, &str>, key: &str) -> Result<T, String> {
    let raw = *fields.get(key).ok_or_else(|| format!("missing {key}"))?;
    let unsigned = raw.strip_prefix('-').unwrap_or(raw);
    if unsigned.starts_with(|c: char| c.is_ascii_digit())
        && !unsigned
            .strip_prefix('0')
            .is_some_and(|s| s.starts_with(|c: char| c.is_ascii_digit()))
        && !unsigned.ends_with('.')
        && !unsigned.contains(".e")
        && !unsigned.contains(".E")
        && raw.parse::<f64>().is_ok_and(f64::is_finite)
        && let Ok(value) = raw.parse()
    {
        return Ok(value);
    }
    Err(format!("invalid number for {key}"))
}

fn summary_eval(text: &str) -> Result<Eval4DomainMetric, String> {
    let fields = summary_fields(text)?;
    let candidate = match fields.get("candidate").copied() {
        Some(
            raw @ ("\"raw\"" | "\"tri_linear\"" | "\"tri_quad\"" | "\"pema_short\""
            | "\"pema_medium\"" | "\"pema_long\""),
        ) => raw.trim_matches('"'),
        _ => return Err("invalid evaluation candidate".into()),
    };
    Ok(Eval4DomainMetric {
        step: number(&fields, "step")?,
        tokens_seen: number(&fields, "tokens_seen")?,
        seq_len: number(&fields, "seq_len")?,
        en_bpb: number(&fields, "en_bpb")?,
        cosmo_bpb: number(&fields, "cosmo_bpb")?,
        code_bpb: number(&fields, "code_bpb")?,
        wiki_bpb: number(&fields, "wiki_bpb")?,
        mix_bpb: number(&fields, "mix_bpb")?,
        copy_gain_mix_bpb: number(&fields, "copy_gain_mix_bpb")?,
        copy_gain_wiki_bpb: number(&fields, "copy_gain_wiki_bpb")?,
        candidate: candidate.to_owned(),
    })
}

fn read_summary(text: &str, last: &StepMetric) -> Result<RunSummary, String> {
    let fields = summary_fields(text)?;
    let mut summary = RunSummary {
        steps: last.step,
        tokens_seen: last.tokens_seen,
        avg_tok_per_sec: number(&fields, "avg_tok_per_sec")?,
        ..Default::default()
    };
    for (&key, &value) in &fields {
        match key {
            "steps" if value != "0" => summary.steps = number(&fields, key)?,
            "tokens_seen" if value != "0" => summary.tokens_seen = number(&fields, key)?,
            "elapsed_secs" => summary.elapsed_secs = number(&fields, key)?,
            "final_bpb" if value != "null" => summary.final_bpb = Some(number(&fields, key)?),
            "best_eval" if value != "null" => summary.best_eval = Some(summary_eval(value)?),
            "run_name" if !value.starts_with('"') => return Err("invalid run name".into()),
            _ => {}
        }
    }
    if summary.avg_tok_per_sec < 0.0
        || summary.elapsed_secs < 0.0
        || summary.final_bpb.is_some_and(|v| v < 0.0)
    {
        return Err("negative time, rate or BPB".into());
    }
    Ok(summary)
}

fn present(path: &Path) -> Result<bool, String> {
    path.try_exists()
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn load_run(name: &str, dir: &Path) -> Result<RunComparisonEntry, String> {
    let path = dir.join("metrics.jsonl");
    let step_metrics = telemetry::load_step_metrics(&path)?;
    let last = step_metrics
        .last()
        .ok_or_else(|| format!("{}: empty log", path.display()))?;
    if step_metrics
        .iter()
        .any(|m| m.step_ms < 0.0 || m.tok_per_sec < 0.0 || m.bpb < 0.0)
        || step_metrics
            .windows(2)
            .any(|p| p[0].step > p[1].step || p[0].tokens_seen > p[1].tokens_seen)
    {
        return Err(format!(
            "{}: negative or out-of-order metrics",
            path.display()
        ));
    }
    let path = dir.join("summary.json");
    let summary = if present(&path)? {
        let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let summary = read_summary(&text, last).map_err(|e| format!("{}: {e}", path.display()))?;
        // A resumed job may have appended metrics since the last summary.
        (summary.steps >= last.step && summary.tokens_seen >= last.tokens_seen).then_some(summary)
    } else {
        None
    };
    let path = dir.join("eval.jsonl");
    let evals = if present(&path)? {
        telemetry::load_eval_metrics(&path)?
    } else {
        Vec::new()
    };
    let mut summary = summary.unwrap_or_else(|| RunSummary {
        steps: last.step,
        tokens_seen: last.tokens_seen,
        // Sparse samples cannot reconstruct the trainer's post-warmup wall time.
        avg_tok_per_sec: step_metrics.iter().enumerate().fold(0.0, |mean, (i, m)| {
            mean + (m.tok_per_sec - mean) / (i + 1) as f64
        }),
        ..Default::default()
    });
    let mut best_eval = None;
    for eval in evals.into_iter().chain(summary.best_eval.take()) {
        if [
            eval.mix_bpb,
            eval.en_bpb,
            eval.cosmo_bpb,
            eval.code_bpb,
            eval.wiki_bpb,
        ]
        .iter()
        .any(|&v| v < 0.0)
        {
            return Err(format!("{name}: negative evaluation BPB"));
        }
        if best_eval
            .as_ref()
            .is_none_or(|b: &Eval4DomainMetric| eval.mix_bpb < b.mix_bpb)
        {
            best_eval = Some(eval);
        }
    }
    Ok(RunComparisonEntry {
        name: name.to_owned(),
        dir: dir.to_owned(),
        steps: summary.steps,
        tokens_seen: summary.tokens_seen,
        avg_tok_per_sec: summary.avg_tok_per_sec,
        final_bpb: summary.final_bpb.or(Some(last.bpb)),
        best_eval,
        step_metrics,
    })
}

fn markdown_name(name: &str) -> String {
    let mut out = String::new();
    for ch in name.chars() {
        if matches!(
            ch,
            '&' | '<' | '>' | '|' | '[' | ']' | '*' | '_' | '~' | '\x60' | '\\'
        ) {
            write!(out, "&#{};", ch as u32).unwrap();
        } else {
            out.push(ch);
        }
    }
    out
}

fn comparison_markdown(
    entries: &[RunComparisonEntry],
    evals: &[(String, Eval4DomainMetric)],
) -> String {
    let baseline = &entries[0];
    let mix = |e: &RunComparisonEntry| e.best_eval.as_ref().map(|m| m.mix_bpb);
    let value = |x: Option<f64>| x.map_or_else(|| "n/a".into(), |v| format!("{v:.6}"));
    let delta = |x: Option<f64>, base: Option<f64>| {
        x.zip(base)
            .map_or_else(|| "n/a".into(), |(v, b)| format!("{:+.6}", v - b))
    };
    let mut md = String::from(concat!(
        "# Training run comparison\n\n",
        "Speedup and BPB changes use the first run as baseline. Negative BPB changes indicate improvement.\n\n",
        "| Run | Steps | Tokens | tok/s | Speedup | Final BPB | Final BPB delta | Best Mix BPB | Mix BPB delta |\n",
        "|:----|------:|-------:|------:|--------:|----------:|-------:|-------------:|-------:|\n"
    ));
    for e in entries {
        let ratio = e.avg_tok_per_sec / baseline.avg_tok_per_sec;
        let speedup = if ratio.is_finite() {
            format!("{ratio:.4}x")
        } else {
            "n/a".into()
        };
        writeln!(
            md,
            "| {} | {} | {} | {:.2} | {} | {} | {} | {} | {} |",
            markdown_name(&e.name),
            e.steps,
            e.tokens_seen,
            e.avg_tok_per_sec,
            speedup,
            value(e.final_bpb),
            delta(e.final_bpb, baseline.final_bpb),
            value(mix(e)),
            delta(mix(e), mix(baseline))
        )
        .unwrap();
    }
    md.push_str("\nWithout a current summary, throughput is the mean of logged rates. Missing final BPB falls back to the last training sample.\n");
    if !evals.is_empty() {
        md.push_str("\n## Four-domain evaluation\n\nEach row uses the candidate with the lowest Mix BPB for that run.\n\n");
        md.push_str(&telemetry::build_comparison_table(&[]));
        for (name, eval) in evals {
            let candidate = match eval.candidate.as_str() {
                "raw" => "Raw",
                "tri_linear" => "Tri-SWA linear",
                "tri_quad" => "Tri-SWA quadratic",
                "pema_short" => "Power-EMA short",
                "pema_medium" => "Power-EMA medium",
                "pema_long" => "Power-EMA long",
                _ => "Unknown",
            };
            writeln!(
                md,
                "| {} | {candidate} | {} | {} | {} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} | {:.5} |",
                markdown_name(name), eval.step, eval.tokens_seen, eval.seq_len,
                eval.mix_bpb, eval.en_bpb, eval.cosmo_bpb, eval.code_bpb, eval.wiki_bpb,
                eval.copy_gain_mix_bpb, eval.copy_gain_wiki_bpb,
            ).unwrap();
        }
    }
    for (stem, alt) in [
        ("bpb", "Training bits per byte"),
        ("throughput", "Training throughput"),
        ("eval4", "Four-domain bits per byte"),
    ] {
        if stem == "eval4" && evals.is_empty() {
            continue;
        }
        writeln!(md, "\n<picture>\n  <source media=\"(prefers-color-scheme: dark)\" srcset=\"{stem}_comparison_dark.svg\">\n  <img alt=\"{alt}\" src=\"{stem}_comparison_light.svg\">\n</picture>").unwrap();
    }
    md
}

// Stage siblings exclusively and publish each with a same-directory rename.
// Prepare every file before replacing any existing output. Publish Markdown last.
struct StagedFile {
    temp: PathBuf,
    dest: PathBuf,
}

impl Drop for StagedFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.temp);
    }
}

fn stage(files: &mut Vec<StagedFile>, dest: PathBuf, data: &str) -> Result<PathBuf, String> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if dest.is_dir() {
        return Err(format!("{}: expected a file", dest.display()));
    }
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let temp = dest.with_extension(format!("{}-{id}.tmp", std::process::id()));
    let mut file = File::create_new(&temp).map_err(|e| format!("{}: {e}", temp.display()))?;
    files.push(StagedFile {
        temp,
        dest: dest.clone(),
    });
    file.write_all(data.as_bytes())
        .and_then(|_| file.sync_all())
        .map_err(|e| format!("{}: {e}", dest.display()))?;
    Ok(dest)
}

/// Compare runs in input order. The first entry is the baseline even when
/// only later entries have evaluations. Run directory paths stay private.
pub fn compare_run_dirs(
    runs: &[(String, PathBuf)],
    out_dir: &Path,
) -> Result<ComparisonReport, String> {
    if runs.is_empty() || out_dir.as_os_str().is_empty() {
        return Err("expected at least one named run and an output directory".into());
    }
    let mut entries = Vec::with_capacity(runs.len());
    let mut names = HashSet::new();
    for (name, dir) in runs {
        let name = name.trim();
        if name.is_empty()
            || name.contains(['\\', ':'])
            || !name.bytes().all(|c| c.is_ascii_graphic() || c == b' ')
            || !names.insert(name)
            || dir.as_os_str().is_empty()
        {
            return Err("expected distinct printable English run labels without paths and nonempty directories".into());
        }
        entries.push(load_run(name, dir)?);
    }
    let bars: Vec<_> = entries
        .iter()
        .map(|e| (e.name.clone(), e.avg_tok_per_sec))
        .collect();
    let evals: Vec<_> = entries
        .iter()
        .filter_map(|e| e.best_eval.clone().map(|eval| (e.name.clone(), eval)))
        .collect();
    let markdown = comparison_markdown(&entries, &evals);
    // Let the chart renderer borrow all samples without cloning a long history.
    let series: Vec<_> = entries
        .iter_mut()
        .map(|e| RunSeries::new(&e.name, std::mem::take(&mut e.step_metrics)))
        .collect();
    fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let mut files = Vec::new();
    let mut pair = |stem: &str, render: &dyn Fn(SvgTheme) -> String| -> Result<_, String> {
        let mut write = |suffix: &str, theme| {
            stage(
                &mut files,
                out_dir.join(format!("{stem}_comparison_{suffix}.svg")),
                &render(theme),
            )
        };
        Ok((
            write("dark", SvgTheme::Dark)?,
            write("light", SvgTheme::Light)?,
        ))
    };
    let (bpb_dark_svg, bpb_light_svg) = pair("bpb", &|theme| {
        telemetry::render_bpb_curve_svg(
            &series,
            "Training bits per byte",
            "Mixture loss on training batches",
            theme,
        )
    })?;
    let (throughput_dark_svg, throughput_light_svg) = pair("throughput", &|theme| {
        telemetry::render_throughput_svg(&bars, "Training throughput", "tok/s", theme)
    })?;
    let (eval4_dark_svg, eval4_light_svg) = if evals.is_empty() {
        (None, None)
    } else {
        let (dark, light) = pair("eval4", &|theme| {
            telemetry::render_4domain_comparison_svg(&evals, "Best four-domain evaluation", theme)
        })?;
        (Some(dark), Some(light))
    };
    for (entry, run) in entries.iter_mut().zip(series) {
        entry.step_metrics = run.metrics;
    }
    let markdown_path = stage(&mut files, out_dir.join("comparison.md"), &markdown)?;
    for file in &files {
        fs::rename(&file.temp, &file.dest).map_err(|e| format!("{}: {e}", file.dest.display()))?;
    }
    if evals.is_empty() {
        for suffix in ["dark", "light"] {
            let path = out_dir.join(format!("eval4_comparison_{suffix}.svg"));
            match fs::remove_file(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("remove {}: {e}", path.display())),
            }
        }
    }
    Ok(ComparisonReport {
        entries,
        markdown,
        bpb_dark_svg,
        bpb_light_svg,
        throughput_dark_svg,
        throughput_light_svg,
        eval4_dark_svg,
        eval4_light_svg,
        markdown_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::RunLogger;

    fn plan(cfg: KoraConfig, micro_batch: usize, grad_ckpt: bool) -> PlanSpec {
        PlanSpec {
            seq_len: cfg.context,
            cfg,
            optim: OptimMode::Kora,
            precision: AmpPrecision::F16,
            micro_batch,
            accum: 1,
            ce_chunk: 1024,
            grad_ckpt,
            target_vram_gib: 24.0,
        }
    }

    #[test]
    fn flagship_state_and_checkpoint_budget() {
        let mut s = plan(KoraConfig::flagship_510m(ArchMode::Full, 4096), 1, true);
        let b = estimate_vram_budget(&s);
        assert_eq!(b.weights_bytes, 2_041_678_004);
        assert_eq!(b.compute_weights_bytes, 1_020_839_002);
        assert_eq!(b.grads_bytes, b.weights_bytes);
        assert_eq!(b.optim_state_bytes, 2_080_171_368);
        assert_eq!(b.ce_chunk_logits_bytes, (256 + 192 + 24) << 20);
        assert_eq!(b.copy_doc_bytes, 128 << 20);
        assert_eq!(retained_attention_bytes(&s), 3 * 6_341_787_648 / 14);
        assert!(b.fits && b.total_gib < 20.0 && b.headroom_gib > 4.0);
        assert!(b.recommendation.contains("Layer-wise remat"));
        assert!(b.recommendation.contains("analytical O(ce_chunk) CE"));
        assert!(b.recommendation.contains("1.266 GiB"));
        assert_eq!(b.tokens_per_step, 4096);
        assert!((b.approx_tflops_per_step - 6.868).abs() < 0.002);
        assert_eq!(b.gib() * 1024.0, b.mib());
        let subtotal = b.weights_bytes
            + b.compute_weights_bytes
            + b.grads_bytes
            + b.optim_state_bytes
            + b.activations_bytes
            + b.ce_chunk_logits_bytes
            + b.copy_doc_bytes;
        assert_eq!(b.allocator_overhead_bytes, (subtotal * 15).div_ceil(100));
        assert_eq!(b.total_bytes, subtotal + b.allocator_overhead_bytes);
        for label in [
            "PASS",
            "MiB",
            "GiB",
            "tokens/step",
            "TFLOP/step",
            "headroom",
        ] {
            assert!(b.to_string().contains(label));
        }
        s.accum = 8;
        let accumulated = estimate_vram_budget(&s);
        assert!(accumulated.fits && accumulated.headroom_gib > 2.0);
        assert_eq!(accumulated.tokens_per_step, 32768);
        assert_eq!(
            accumulated.activations_bytes,
            b.activations_bytes + b.grads_bytes
        );
        assert_eq!(
            accumulated.approx_tflops_per_step,
            8.0 * b.approx_tflops_per_step
        );
        s.grad_ckpt = false;
        s.accum = 1;
        let over = estimate_vram_budget(&s);
        assert_eq!(retained_attention_bytes(&s), 3 * 6_341_787_648);
        assert!(over.total_bytes > b.total_bytes);
        assert!(!over.fits && over.total_gib > 35.0 && over.headroom_gib < 0.0);
        assert!(over.to_string().contains("OVER BUDGET"));
        assert!(
            over.recommendation
                .contains("--batch 1 --accum 1 --ce-chunk 1024 --grad-ckpt")
        );
        s.micro_batch = 4;
        let smaller = estimate_vram_budget(&s);
        assert!(smaller.recommendation.contains("--batch 2 --accum 2"));
        assert_eq!(smaller.tokens_per_step, 16384);
        s.target_vram_gib = 18.0;
        let tighter = estimate_vram_budget(&s);
        assert!(tighter.recommendation.contains("--batch 1 --accum 4"));
        assert_eq!(tighter.tokens_per_step, 16384);
    }

    #[test]
    fn arena_shapes_and_optimizer_groups() {
        for (stack, state) in [(false, 104_676_200), (true, 104_686_420)] {
            let mut s = plan(
                KoraConfig::arena_25m(ArchMode::Full, 1024).with_vstack(stack),
                8,
                false,
            );
            s.accum = 4;
            let b = estimate_vram_budget(&s);
            assert!(b.fits && b.headroom_gib > 0.0);
            assert!(b.to_string().contains("PASS"));
            assert_eq!(retained_attention_bytes(&s), 3_019_898_880);
            assert_eq!(b.weights_bytes, 25_427_085 * 4);
            assert_eq!(b.optim_state_bytes, state);
            assert_eq!(b.ce_chunk_logits_bytes, (128 + 32 + 16) << 20);
            assert_eq!(b.tokens_per_step, 32_768);
            s.precision = AmpPrecision::Bf16;
            assert_eq!(estimate_vram_budget(&s).total_bytes, b.total_bytes);
            s.precision = AmpPrecision::F32;
            let fp32 = estimate_vram_budget(&s);
            assert_eq!(fp32.compute_weights_bytes, 0);
            assert!(fp32.activations_bytes > b.activations_bytes);
            s.optim = OptimMode::AdamW;
            assert_eq!(
                estimate_vram_budget(&s).optim_state_bytes,
                2 * b.weights_bytes
            );
            s.optim = OptimMode::Muon;
            let widths = if stack { 4_603 } else { 4_608 };
            let trunk = 12 * (2 * 256 * (256 + 128) + 256 * 4) + 2 * 256 * widths;
            assert_eq!(
                estimate_vram_budget(&s).optim_state_bytes,
                2 * b.weights_bytes - 4 * trunk
            );
        }
    }

    #[test]
    fn causal_attention_fractions_and_checkpoint_retention() {
        let mut s = plan(KoraConfig::arena_25m(ArchMode::Full, 4096), 1, true);
        for (seq, numerator, denominator) in
            [(256, 1, 1), (1024, 5, 8), (2048, 5, 8), (4096, 9, 16)]
        {
            s.seq_len = seq;
            let one_layer_scores = (seq as u64).pow(2) * 4 * 4 * numerator / denominator;
            s.grad_ckpt = true;
            assert_eq!(retained_attention_bytes(&s), 3 * one_layer_scores);
            s.grad_ckpt = false;
            assert_eq!(retained_attention_bytes(&s), 3 * 12 * one_layer_scores);
        }
    }

    #[test]
    fn short_final_query_block_and_padded_expert_tiles() {
        assert_eq!(causal_pairs(257), 256 * 256 + 257);
        assert_eq!(causal_pairs(1025), 512 * (512 + 1024) + 1025);
        let cfg = KoraConfig::arena_25m(ArchMode::Full, 1024);
        // 2 * 8192 routes, 12 experts, width 1376, 23 tiles.
        let row = 2 * 256 + 4 * (2 * 288 + 256);
        let weights = (2 + 4) * 256 * 288;
        assert_eq!(expert_bytes(&cfg, 2, 8192), 23 * (1376 * row + weights));
        assert_eq!(expert_bytes(&cfg, 2, 256), 256 * 12 * row);
    }

    #[test]
    fn analytical_ce_workspace_is_bounded_by_ce_chunk() {
        let mut s = plan(KoraConfig::arena_25m(ArchMode::Dense, 64), 6144, true);
        let tokens = 6144u64 * 64;
        s.ce_chunk = 1;
        let b = estimate_vram_budget(&s);
        assert_eq!(
            b.ce_chunk_logits_bytes,
            16_384 * 8 + 16_384 * 256 * 8 + tokens * 256 * 8
        );
        s.ce_chunk = 1024;
        let bigger = estimate_vram_budget(&s);
        assert_eq!(
            bigger.ce_chunk_logits_bytes,
            1024 * 16_384 * 8 + 16_384 * 256 * 8 + tokens * 256 * 8
        );
    }

    #[test]
    fn curriculum_peak_uses_each_phases_actual_microbatch() {
        let mut s = plan(KoraConfig::arena_25m(ArchMode::Full, 4096), 8, true);
        s.seq_len = 1024;
        s.accum = 3;
        let (peak, phases) = estimate_curriculum_vram_budget(&s);
        assert_eq!(phases.len(), 3);
        for ((seq, estimate), (context, micro, accum)) in
            phases
                .iter()
                .zip([(1024, 8, 3), (2048, 6, 2), (4096, 6, 1)])
        {
            assert_eq!(*seq, context);
            let expected = estimate_vram_budget(&PlanSpec {
                seq_len: context,
                micro_batch: micro,
                accum,
                ..s.clone()
            });
            assert_eq!(estimate.total_bytes, expected.total_bytes);
            assert_eq!(estimate.tokens_per_step, 24 * 1024);
        }
        assert_eq!(
            peak.total_bytes,
            phases.iter().map(|(_, b)| b.total_bytes).max().unwrap()
        );
        assert!(phases[0].1.fits && peak.fits);
        // Tighter VRAM budget verifies curriculum suggestion reduces microbatch.
        s.target_vram_gib = 12.0;
        let (tight_peak, _) = estimate_curriculum_vram_budget(&s);
        assert!(!tight_peak.fits);
        assert!(tight_peak.recommendation.contains("--grad-ckpt"));
        s.micro_batch = 1;
        let (invalid, phases) = estimate_curriculum_vram_budget(&s);
        assert!(!invalid.fits && phases.is_empty());
    }

    #[test]
    fn dense_and_trunk_exclude_the_full_model_extensions() {
        let dense = estimate_vram_budget(&plan(
            KoraConfig::arena_25m(ArchMode::Dense, 1024),
            1,
            false,
        ));
        let trunk = estimate_vram_budget(&plan(
            KoraConfig::arena_25m(ArchMode::Trunk, 1024),
            1,
            false,
        ));
        assert_eq!(
            dense.weights_bytes,
            4 * (12_853_248 - 12 * 2 * 256 * (1024 - 576))
        );
        assert_eq!(trunk.weights_bytes, dense.weights_bytes + 4 * 88_869);
        for b in [dense, trunk] {
            assert_eq!(b.copy_doc_bytes, 0);
            assert!(b.fits);
        }
    }

    #[test]
    fn invalid_or_overflowing_inputs_fail_closed() {
        let mut s = plan(KoraConfig::mini(ArchMode::Full), 1, false);
        s.micro_batch = usize::MAX;
        s.accum = usize::MAX;
        s.ce_chunk = usize::MAX;
        let b = estimate_vram_budget(&s);
        assert!(!b.fits);
        assert_eq!(b.total_bytes, u64::MAX);
        assert_eq!(b.tokens_per_step, usize::MAX);
        assert!(b.approx_tflops_per_step.is_finite());
        s.micro_batch = 1;
        s.accum = 1;
        s.ce_chunk = 1;
        s.seq_len = s.cfg.context + 1;
        assert!(!estimate_vram_budget(&s).fits);
        s.seq_len = 0;
        assert!(!estimate_vram_budget(&s).fits);
        s.seq_len = 1;
        s.cfg.d = usize::MAX;
        assert!(!estimate_vram_budget(&s).fits);
        s.cfg.heads = 0;
        assert!(!estimate_vram_budget(&s).fits);
        let mut s = plan(KoraConfig::mini(ArchMode::Full), 1, true);
        s.target_vram_gib = f64::NAN;
        assert!(!estimate_vram_budget(&s).fits);
        s.target_vram_gib = 1e-8;
        assert!(
            estimate_vram_budget(&s)
                .recommendation
                .contains("Shorten --seq")
        );
    }

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "kora-planner-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    fn run(dir: &Path) -> RunLogger {
        let mut log = RunLogger::create(dir, "run \"quoted\", {name}", "{}").unwrap();
        for (step, rate, bpb) in [(1, 120.0, 1.4), (5, 180.0, 1.125)] {
            log.log_step(&StepMetric {
                step,
                tokens_seen: step as u64 * 1024,
                tok_per_sec: rate,
                bpb,
                ..Default::default()
            })
            .unwrap();
        }
        log
    }

    fn eval(mix_bpb: f64) -> Eval4DomainMetric {
        Eval4DomainMetric {
            step: 5,
            tokens_seen: 5120,
            seq_len: 1024,
            en_bpb: 1.1,
            cosmo_bpb: 1.2,
            code_bpb: 0.8,
            wiki_bpb: 1.3,
            mix_bpb,
            copy_gain_mix_bpb: 0.02,
            copy_gain_wiki_bpb: -0.01,
            candidate: "raw".into(),
        }
    }

    #[test]
    fn compare_summary_with_sparse_log_and_publish_both_themes() {
        let tmp = Scratch::new();
        let a = tmp.0.join("first");
        let b = tmp.0.join("second");
        let out = tmp.0.join("report");
        run(&a)
            .write_summary(&RunSummary {
                steps: 8,
                tokens_seen: (1 << 53) + 1,
                elapsed_secs: 5.0,
                avg_tok_per_sec: 100.0,
                final_bpb: Some(1.25),
                best_eval: Some(eval(1.0)),
            })
            .unwrap();
        fs::remove_file(a.join("eval.jsonl")).unwrap();
        let mut log = run(&b);
        log.log_eval(&eval(0.95)).unwrap();
        log.log_eval(&eval(0.98)).unwrap();
        let runs = [("Baseline".into(), a), ("Fast | B [*] &".into(), b)];
        let report = compare_run_dirs(&runs, &out).unwrap();
        let [first, second] = report.entries.as_slice() else {
            panic!("expected two runs")
        };
        assert_eq!(first.steps, 8);
        assert_eq!(first.tokens_seen, (1 << 53) + 1);
        assert_eq!(first.avg_tok_per_sec, 100.0);
        assert_eq!(first.final_bpb, Some(1.25));
        assert_eq!(first.best_eval, Some(eval(1.0)));
        assert_eq!(second.step_metrics.len(), 2);
        assert_eq!(second.avg_tok_per_sec, 150.0);
        assert_eq!(second.final_bpb, Some(1.125));
        assert_eq!(second.best_eval, Some(eval(0.95)));
        assert_eq!(
            fs::read_to_string(&report.markdown_path).unwrap(),
            report.markdown
        );
        for text in [
            "1.5000x",
            "-0.125000",
            "-0.050000",
            "OOD Wiki",
            "Fast &#124; B",
        ] {
            assert!(report.markdown.contains(text));
        }
        assert_eq!(
            report
                .markdown
                .matches("Fast &#124; B &#91;&#42;&#93; &#38;")
                .count(),
            2
        );
        for (dark, light) in [
            (&report.bpb_dark_svg, &report.bpb_light_svg),
            (&report.throughput_dark_svg, &report.throughput_light_svg),
            (
                report.eval4_dark_svg.as_ref().unwrap(),
                report.eval4_light_svg.as_ref().unwrap(),
            ),
        ] {
            for (file, bg) in [(dark, "#0D1117"), (light, "#FFFFFF")] {
                let svg = fs::read_to_string(file).unwrap();
                assert!(svg.contains(bg) && svg.contains("</svg>") && svg.contains("Baseline"));
                assert!(
                    report
                        .markdown
                        .contains(file.file_name().unwrap().to_str().unwrap())
                );
            }
        }
        assert_eq!(
            compare_run_dirs(&runs, &out).unwrap().markdown,
            report.markdown
        );
        assert_eq!(fs::read_dir(out).unwrap().count(), 7);
    }

    #[test]
    fn resumed_run_and_missing_baseline_evaluation() {
        let tmp = Scratch::new();
        let a = tmp.0.join("baseline");
        let b = tmp.0.join("candidate");
        run(&a)
            .write_summary(&RunSummary {
                steps: 1,
                tokens_seen: 1024,
                avg_tok_per_sec: 1.0,
                final_bpb: Some(1.4),
                ..Default::default()
            })
            .unwrap();
        run(&b).log_eval(&eval(1.05)).unwrap();
        fs::write(
            b.join("summary.json"),
            r#"{"avg_tok_per_sec":3e2,"final_bpb":null}"#,
        )
        .unwrap();
        let runs = [("Baseline".into(), a), ("Candidate".into(), b)];
        let report = compare_run_dirs(&runs, &tmp.0.join("report")).unwrap();
        assert_eq!(report.entries[0].avg_tok_per_sec, 150.0);
        assert_eq!(report.entries[0].final_bpb, Some(1.125));
        assert!(report.markdown.contains("2.0000x"));
        assert!(report.markdown.contains("| 1.050000 | n/a |"));
        assert!(report.eval4_light_svg.unwrap().is_file());
    }

    #[test]
    fn reject_invalid_summaries_and_ambiguous_names() {
        let last = StepMetric::default();
        for invalid in [
            r#"{"avg_tok_per_sec":1,"avg_tok_per_sec":2}"#,
            r#"{"avg_tok_per_sec":-1}"#,
            r#"{"avg_tok_per_sec":01}"#,
            r#"{"avg_tok_per_sec":1,"final_bpb":NaN}"#,
            r#"{"avg_tok_per_sec":1,"best_eval":{}}"#,
            r#"{"avg_tok_per_sec":1,"run_name":"\x00"}"#,
            r#"{"run_name":"\"avg_tok_per_sec\":5"}"#,
        ] {
            assert!(read_summary(invalid, &last).is_err(), "{invalid}");
        }
        let tmp = Scratch::new();
        let dir = tmp.0.join("input");
        drop(run(&dir));
        let out = tmp.0.join("output");
        let row = ("Example".to_owned(), dir.clone());
        assert!(compare_run_dirs(&[row.clone(), row], &out).is_err());
        assert!(compare_run_dirs(&[("bad\nname".into(), dir)], &out).is_err());
        assert!(!out.exists());
    }

    #[test]
    fn optional_files_and_failure_cleanup() {
        let tmp = Scratch::new();
        let dir = tmp.0.join("training");
        let out = tmp.0.join("report");
        let runs = [("Baseline".into(), dir.clone())];
        assert!(compare_run_dirs(&[], &out).is_err());
        assert!(compare_run_dirs(&runs, &out).is_err());
        run(&dir).log_eval(&eval(1.0)).unwrap();
        let initial = compare_run_dirs(&runs, &out).unwrap();
        assert!(initial.eval4_dark_svg.unwrap().is_file());
        assert!(initial.eval4_light_svg.unwrap().is_file());
        fs::remove_file(dir.join("eval.jsonl")).unwrap();
        let report = compare_run_dirs(&runs, &out).unwrap();
        assert!(report.eval4_dark_svg.is_none() && report.eval4_light_svg.is_none());
        assert!(!report.markdown.contains("eval4_comparison"));
        assert_eq!(fs::read_dir(&out).unwrap().count(), 5);
        fs::write(dir.join("summary.json"), r#"{"avg_tok_per_sec":1e999}"#).unwrap();
        assert!(compare_run_dirs(&runs, &out).is_err());
        fs::remove_file(dir.join("summary.json")).unwrap();
        fs::write(&report.bpb_dark_svg, "previous").unwrap();
        fs::remove_file(&report.throughput_light_svg).unwrap();
        fs::create_dir(&report.throughput_light_svg).unwrap();
        assert!(compare_run_dirs(&runs, &out).is_err());
        assert_eq!(
            fs::read_to_string(&report.bpb_dark_svg).unwrap(),
            "previous"
        );
        assert_eq!(fs::read_dir(&out).unwrap().count(), 5);
    }
}
