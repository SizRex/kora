//! CPU-only shape and numerical checks for architecture proposal 10.
//! Matrix dimensions use KORA2 order [output, input]. Alignment describes
//! static shapes, not token occupancy, throughput, or measured model quality.

use std::fmt::Write as _;

use crate::config::{ArchMode, KoraConfig};
use crate::kora2_export::f32_to_f16_bits;

const HEAD: usize = 64;
const MEM: usize = 4 * HEAD;
const POINTER: usize = 2 * HEAD;
const MAX_CAP: f32 = 16.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V4Preset {
    Arena25M,
    Flagship510M,
    Scale1500M,
}

/// One routed site, indexed from zero. The shared FFN is always active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertSite {
    pub layer: usize,
    pub experts: usize,
    pub expert_width: usize,
}

/// Full V2-V5 topology. The input-only Arena BOS is a separate vector.
#[derive(Clone, Debug)]
pub struct V4Spec {
    pub preset: V4Preset,
    pub d: usize,
    pub kv: usize,
    pub context: usize,
    pub theta: f32,
    pub output_vocab: usize,
    pub separate_bos: bool,
    pub layer_ff_widths: Vec<usize>,
    pub routed_sites: Vec<ExpertSite>,
    pub top_k: usize,
    pub engram_bins: usize,
    pub static_layers: [usize; 2],
    pub readers: [usize; 3],
    pub sem_heads: usize,
    pub sem_side: usize,
    pub sem_value: usize,
    pub global_layers: Vec<usize>,
    pub streams: usize,
    pub pre_cap: f32,
}

fn sites(groups: &[(usize, usize, usize, usize)]) -> Vec<ExpertSite> {
    groups
        .iter()
        .flat_map(|&(first, last, experts, expert_width)| {
            (first..=last).map(move |layer| ExpertSite {
                layer,
                experts,
                expert_width,
            })
        })
        .collect()
}

impl V4Spec {
    pub fn arena_25m() -> Self {
        Self {
            preset: V4Preset::Arena25M,
            d: 256,
            kv: 2,
            context: 1024,
            theta: 50_000.0,
            output_vocab: 16_384,
            separate_bos: true,
            layer_ff_widths: vec![576, 448, 512, 320, 320, 384, 512, 576, 640, 640, 768, 768],
            routed_sites: sites(&[(3, 8, 64, 64)]),
            top_k: 2,
            engram_bins: 3072,
            static_layers: [1, 10],
            readers: [3, 6, 9],
            sem_heads: 2,
            sem_side: 64,
            sem_value: 64,
            global_layers: (0..12).collect(),
            streams: 2,
            pre_cap: MAX_CAP,
        }
    }

    pub fn flagship_510m() -> Self {
        Self {
            preset: V4Preset::Flagship510M,
            d: 768,
            kv: 4,
            context: 4096,
            theta: 500_000.0,
            output_vocab: 32_768,
            separate_bos: false,
            layer_ff_widths: [
                vec![3200, 3072],
                vec![2048; 4],
                vec![2560; 4],
                vec![3264; 4],
            ]
            .concat(),
            routed_sites: sites(&[(2, 10, 64, 192), (11, 13, 128, 320)]),
            top_k: 2,
            engram_bins: 65_536,
            static_layers: [1, 10],
            readers: [3, 7, 10],
            sem_heads: 4,
            sem_side: 128,
            sem_value: 128,
            global_layers: (0..14).collect(),
            streams: 2,
            pre_cap: MAX_CAP,
        }
    }

    pub fn scale_1500m() -> Self {
        Self {
            preset: V4Preset::Scale1500M,
            d: 1024,
            layer_ff_widths: [
                vec![4608, 4224],
                vec![2944; 6],
                vec![3520; 6],
                vec![4160; 6],
            ]
            .concat(),
            routed_sites: sites(&[(2, 4, 64, 448), (5, 15, 64, 512), (16, 19, 128, 256)]),
            engram_bins: 131_072,
            static_layers: [1, 15],
            readers: [4, 10, 16],
            global_layers: (0..20).collect(),
            ..Self::flagship_510m()
        }
    }

    pub fn layers(&self) -> usize {
        self.layer_ff_widths.len()
    }

    pub fn heads(&self) -> usize {
        self.d / HEAD
    }

    /// Proposal 05 A. All other layers retain Q/KV/O and gain two sets of
    /// per-group gate vectors. Keep the aligned FFN widths (no compensation).
    pub fn with_hybrid_deltanet(mut self, mut global_layers: Vec<usize>) -> Self {
        global_layers.sort_unstable();
        assert!(global_layers.iter().all(|&i| i < self.layers()));
        assert!(global_layers.windows(2).all(|p| p[0] != p[1]));
        self.global_layers = global_layers;
        self
    }

    /// Proposal 01 A-O3 uses the same fixed 8d controller budget per read.
    pub fn with_three_stream_cayley(mut self) -> Self {
        self.streams = 3;
        self
    }

    /// Proposal 06 fixed-K experiment. Preserve the shared widths and site map.
    /// Non-aligned shapes are allowed so the audit can expose their cost.
    pub fn with_fine_grained_moe(
        mut self,
        experts: usize,
        expert_width: usize,
        top_k: usize,
    ) -> Self {
        assert!(expert_width > 0 && (1..=experts).contains(&top_k));
        for site in &mut self.routed_sites {
            site.experts = experts;
            site.expert_width = expert_width;
        }
        self.top_k = top_k;
        self
    }

    pub fn with_bounded_relu2(mut self, cap: f32) -> Self {
        check_cap(cap);
        self.pre_cap = cap;
        self
    }

    pub fn audit_hardware_alignment(&self) -> AlignmentAudit {
        let d = self.d;
        let mut matrices = Matrices::default();
        matrices.add("embedding", 1, self.output_vocab, d, true);
        for (i, &width) in self.layer_ff_widths.iter().enumerate() {
            matrices.block(i, d, HEAD * self.kv, width);
        }
        for site in &self.routed_sites {
            matrices.experts(d, *site);
        }
        for table in ["engram.bi", "engram.tri"] {
            matrices.add(table, 1, 4 * self.engram_bins, MEM / 4, false);
        }
        for i in self.static_layers {
            matrices.add(format!("L{i}.engram.out"), 1, d, 2 * MEM, true);
        }
        matrices.bank(self.sem_heads, self.sem_side, HEAD, HEAD, self.sem_value);
        for i in self.readers {
            matrices.reader(i, d, self.sem_heads, HEAD, self.sem_value);
        }
        matrices.pointer(d, POINTER);
        matrices.finish()
    }

    /// Proposal 10 section 2.3. Count all matrix terms from the very same
    /// shapes being audited, then add the vector reductions, gains and biases.
    pub fn census(&self) -> V4Census {
        let audit = self.audit_hardware_alignment();
        let (d, l, a, v) = (self.d, self.layers(), self.sem_heads, self.sem_value);
        let recurrent = l - self.global_layers.len();
        let y: usize = (1..l)
            .map(|i| i.div_ceil(3).min(3))
            .filter(|&t| t >= 2)
            .sum();
        let bos = usize::from(self.separate_bos) * d;
        let norms_and_gates =
            l * (2 * d + 2 * HEAD + d * self.heads()) + recurrent * 2 * d * self.kv;
        let controllers_and_canon = l * (16 * d + 8 * d);
        let injection_gates = self.static_layers.len() * (2 * d + 2 * MEM + 4);
        let reader_controls = self.readers.len() * (d + a + 2 * a * v + d * a + 2 * a + 2);
        let depth = (l - 1) * (d + 1 + self.kv) + self.kv * y;
        let final_norm_and_backout = d + 4;
        let pointer_controls = 5 * d + 604; // Q/K/V already contribute 3 * 128 * d.
        let stored = audit.matrix_weights
            + bos
            + norms_and_gates
            + controllers_and_canon
            + injection_gates
            + reader_controls
            + depth
            + final_norm_and_backout
            + pointer_controls;
        let inactive = self
            .routed_sites
            .iter()
            .map(|site| 2 * d * (site.experts - self.top_k) * site.expert_width)
            .sum();
        V4Census {
            stored,
            active: stored - inactive,
            inactive,
            kv_bytes_per_token_fp16: 4 * self.global_layers.len() * self.kv * HEAD,
            recurrent_state_bytes_fp32: 4 * recurrent * self.kv * HEAD * HEAD,
            wmma_16x16_tile_efficiency_pct: audit.wmma_16x16_tile_efficiency_pct,
            q4_0_block32_waste_pct: audit.q4_0_block32_waste_pct,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct V4Census {
    pub stored: usize,
    pub active: usize,
    pub inactive: usize,
    pub kv_bytes_per_token_fp16: usize,
    pub recurrent_state_bytes_fp32: usize,
    pub wmma_16x16_tile_efficiency_pct: f64,
    pub q4_0_block32_waste_pct: f64,
}

impl V4Census {
    /// Trunk K/V for one sequence, excluding pointer, Canon and recurrent state.
    pub fn kv_bytes_at_context(&self, seq_len: usize) -> usize {
        self.kv_bytes_per_token_fp16
            .checked_mul(seq_len)
            .expect("KV byte count overflow")
    }
}

/// A matrix or bank of matrices. Leading head/expert indices select copies
/// and are never contracted. Q4 pads each exported row independently.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Projection {
    pub name: String,
    pub copies: usize,
    pub rows: usize,
    pub cols: usize,
    pub q4_0_eligible: bool,
}

impl Projection {
    pub fn is_aligned(&self, multiple: usize) -> bool {
        self.rows.is_multiple_of(multiple) && self.cols.is_multiple_of(multiple)
    }

    fn slots(&self, row_multiple: usize, col_multiple: usize) -> usize {
        self.copies
            * self.rows.next_multiple_of(row_multiple)
            * self.cols.next_multiple_of(col_multiple)
    }

    pub fn wmma_16x16_tile_efficiency_pct(&self) -> f64 {
        100.0 * self.slots(1, 1) as f64 / self.slots(16, 16) as f64
    }

    /// Only the input axis can leave unused codes in a Q4_0 row.
    pub fn q4_0_block32_waste_pct(&self) -> Option<f64> {
        self.q4_0_eligible.then(|| {
            let padded = self.cols.next_multiple_of(32);
            100.0 * (padded - self.cols) as f64 / padded as f64
        })
    }
}

/// Ratios are weighted by physical slots across all stored matrices. Q4 waste
/// uses only eligible tensors and excludes scale bytes and file alignment.
#[derive(Clone, Debug)]
pub struct AlignmentAudit {
    pub projections: Vec<Projection>,
    pub matrix_weights: usize,
    pub all_mod64: bool,
    pub all_mod32: bool,
    pub all_mod16: bool,
    pub wmma_16x16_tile_efficiency_pct: f64,
    pub q4_0_block32_waste_pct: f64,
}

impl AlignmentAudit {
    pub fn misaligned(&self, multiple: usize) -> impl Iterator<Item = &Projection> {
        self.projections
            .iter()
            .filter(move |p| !p.is_aligned(multiple))
    }
}

#[derive(Default)]
struct Matrices(Vec<Projection>);

impl Matrices {
    fn add(
        &mut self,
        name: impl Into<String>,
        copies: usize,
        rows: usize,
        cols: usize,
        q4_0_eligible: bool,
    ) {
        self.0.push(Projection {
            name: name.into(),
            copies,
            rows,
            cols,
            q4_0_eligible,
        });
    }

    fn block(&mut self, i: usize, d: usize, g: usize, width: usize) {
        for (name, rows, cols) in [
            ("q", d, d),
            ("kv", 2 * g, d),
            ("out", d, d),
            ("ffn.up", width, d),
            ("ffn.down", d, width),
        ] {
            self.add(format!("L{i}.{name}"), 1, rows, cols, true);
        }
    }

    fn experts(&mut self, d: usize, site: ExpertSite) {
        let ExpertSite {
            layer: i,
            experts: e,
            expert_width: w,
        } = site;
        self.add(format!("L{i}.router"), 1, e, d, false);
        self.add(format!("L{i}.experts.up"), e, w, d, true);
        self.add(format!("L{i}.experts.down"), e, d, w, true);
    }

    fn bank(&mut self, a: usize, n: usize, k: usize, interaction: usize, v: usize) {
        self.add("bank.k1", a, n, k, false);
        self.add("bank.k2", a, n, k, false);
        self.add("bank.u", a, n, interaction, false);
        self.add("bank.values", a, n * n, v, true);
    }

    fn reader(&mut self, i: usize, d: usize, a: usize, k: usize, v: usize) {
        self.add(format!("L{i}.semantic.query"), 1, 2 * a * k, d, true);
        self.add(format!("L{i}.semantic.out"), 1, d, a * v, true);
    }

    fn pointer(&mut self, d: usize, width: usize) {
        for name in ["pointer.q", "pointer.k", "pointer.v"] {
            self.add(name, 1, width, d, false);
        }
    }

    fn finish(self) -> AlignmentAudit {
        let mut matrix_weights = 0;
        let mut tiled = 0;
        let mut q4_weights = 0;
        let mut q4_slots = 0;
        for p in &self.0 {
            matrix_weights += p.slots(1, 1);
            tiled += p.slots(16, 16);
            if p.q4_0_eligible {
                q4_weights += p.slots(1, 1);
                q4_slots += p.slots(1, 32);
            }
        }
        AlignmentAudit {
            matrix_weights,
            all_mod64: self.0.iter().all(|p| p.is_aligned(64)),
            all_mod32: self.0.iter().all(|p| p.is_aligned(32)),
            all_mod16: self.0.iter().all(|p| p.is_aligned(16)),
            projections: self.0,
            wmma_16x16_tile_efficiency_pct: 100.0 * matrix_weights as f64 / tiled as f64,
            q4_0_block32_waste_pct: 100.0 * (q4_slots - q4_weights) as f64 / q4_slots as f64,
        }
    }
}

/// Inspect the actual v3 linear maps, including small gate projections and
/// lookup tables. Elementwise gains, logits and scalar parameters are excluded.
pub fn audit_v3_config_alignment(cfg: &KoraConfig) -> AlignmentAudit {
    let mut m = Matrices::default();
    let d = cfg.d;
    m.add("embedding", 1, cfg.vocab, d, true);
    for i in 0..cfg.layers {
        m.block(i, d, cfg.kv * cfg.head(), cfg.block_ff_width(i));
        if cfg.arch != ArchMode::Dense {
            m.add(format!("L{i}.output_gate"), 1, cfg.heads, d, false);
            m.add(format!("L{i}.mhc"), 2, 4, 2 * d, false);
            m.add(format!("L{i}.canon"), 2, 4, d, false);
        }
        if cfg.is_routed(i) {
            m.experts(
                d,
                ExpertSite {
                    layer: i,
                    experts: cfg.experts,
                    expert_width: cfg.expert_width,
                },
            );
        }
    }
    if cfg.arch == ArchMode::Full {
        let (a, v) = (cfg.sem_heads, cfg.sem_value);
        m.add("engram.bi", 1, 4 * cfg.bi, cfg.mem / 4, false);
        m.add("engram.tri", 1, 4 * cfg.tri, cfg.mem / 4, false);
        for &i in &cfg.static_layers {
            m.add(format!("L{i}.engram.out"), 1, d, 2 * cfg.mem, true);
            let (rows, cols) = if cfg.vstack {
                (2, d)
            } else {
                (1, d + 2 * cfg.mem)
            };
            m.add(format!("L{i}.engram.gate"), 1, rows, cols, false);
        }
        m.bank(a, cfg.sem_side, cfg.sem_key, 16, v);
        for &i in &cfg.readers {
            m.reader(i, d, a, cfg.sem_key, v);
            let (rows, cols) = if cfg.vstack { (a, d) } else { (1, d + a * v) };
            m.add(format!("L{i}.semantic.gate"), 1, rows, cols, false);
        }
        m.pointer(d, 64);
        m.add("pointer.gate", 1, 1, d + 65, false);
        m.add("pointer.head_ctrl", 1, 4, d, false);
    }
    m.finish()
}

/// Full models, with the L1 FFN tile fraction beside the aggregate metrics.
pub fn format_v3_vs_v4_comparison() -> String {
    let mut table = format!(
        "{:<17} {:>11} {:>10} {:>11} {:>5} {:>10} {:>6} {:>9} {:>10} {:>11}\n",
        "Model",
        "Stored",
        "Active",
        "Inactive",
        "Ctx",
        "KV bytes",
        "L1 FFN",
        "L1 WMMA %",
        "All WMMA %",
        "Q4 waste %"
    );
    let mut row = |name: &str, context: usize, l1: usize, c: V4Census| {
        // Every model in this table has a tile-aligned residual width.
        let l1_pct = 100.0 * l1 as f64 / l1.next_multiple_of(16) as f64;
        writeln!(
            table,
            "{name:<17} {:>11} {:>10} {:>11} {context:>5} {:>10} {l1:>6} {l1_pct:>9.3} {:>10.3} {:>11.5}",
            c.stored,
            c.active,
            c.inactive,
            c.kv_bytes_at_context(context),
            c.wmma_16x16_tile_efficiency_pct,
            c.q4_0_block32_waste_pct,
        )
        .unwrap();
    };
    for (name, cfg, next, spec) in [
        (
            "v3 Arena V_Stack",
            KoraConfig::arena_25m(ArchMode::Full, 1024).with_vstack(true),
            "v4 Arena",
            V4Spec::arena_25m(),
        ),
        (
            "v3 Flagship Base",
            KoraConfig::flagship_510m(ArchMode::Full, 4096),
            "v4 Flagship",
            V4Spec::flagship_510m(),
        ),
    ] {
        let counts = cfg.expected_full_counts();
        let audit = audit_v3_config_alignment(&cfg);
        row(
            name,
            cfg.context,
            cfg.block_ff_width(1),
            V4Census {
                stored: counts.stored,
                active: counts.active,
                inactive: counts.inactive,
                kv_bytes_per_token_fp16: 4 * cfg.layers * cfg.kv * cfg.head(),
                recurrent_state_bytes_fp32: 0,
                wmma_16x16_tile_efficiency_pct: audit.wmma_16x16_tile_efficiency_pct,
                q4_0_block32_waste_pct: audit.q4_0_block32_waste_pct,
            },
        );
        row(next, spec.context, spec.layer_ff_widths[1], spec.census());
    }
    let scale = V4Spec::scale_1500m();
    row(
        "v4 Scale",
        scale.context,
        scale.layer_ff_widths[1],
        scale.census(),
    );
    table
}

fn check_cap(cap: f32) {
    assert!((0.0..=MAX_CAP).contains(&cap), "pre-cap must be in [0, 16]");
}

/// Clamp the FP32 accumulator before narrowing or squaring. NaNs propagate.
/// Panics for caps outside [0, 16].
pub fn bounded_relu2_f32(x: f32, pre_cap: f32) -> f32 {
    check_cap(pre_cap);
    let clipped = x.clamp(0.0, pre_cap);
    clipped * clipped
}

/// Use the original FP32 input to choose a zero derivative at both endpoints.
pub fn bounded_relu2_backward_f32(x: f32, dy: f32, pre_cap: f32) -> f32 {
    check_cap(pre_cap);
    if x.is_nan() {
        x
    } else if x > 0.0 && x < pre_cap {
        2.0 * x * dy
    } else {
        0.0
    }
}

/// Orthonormal Sylvester-order Walsh-Hadamard transform, its own inverse.
pub fn fwht_normalized_inplace(buf: &mut [f32]) -> Result<(), String> {
    block_hadamard_inplace(buf, buf.len())
}

/// Apply H / sqrt(block_size) independently to consecutive complete blocks.
/// Shape errors leave the input untouched. No scratch allocation is needed.
pub fn block_hadamard_inplace(buf: &mut [f32], block_size: usize) -> Result<(), String> {
    if buf.is_empty() || !block_size.is_power_of_two() || !buf.len().is_multiple_of(block_size) {
        return Err(format!(
            "expected nonempty input of length {} to split into power-of-two blocks of size {block_size}",
            buf.len()
        ));
    }
    let scale = (block_size as f32).sqrt().recip();
    for block in buf.chunks_exact_mut(block_size) {
        let mut stride = 1;
        while stride < block_size {
            for pair in block.chunks_exact_mut(2 * stride) {
                let (left, right) = pair.split_at_mut(stride);
                for (a, b) in left.iter_mut().zip(right) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
            stride *= 2;
        }
        for x in block {
            *x *= scale;
        }
    }
    Ok(())
}

/// Output metrics over all calibration vectors and output channels. The ratio
/// is vanilla MSE divided by rotated MSE (one when both are exact).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q4QuantComparison {
    pub vanilla_mse: f64,
    pub hadamard_mse: f64,
    pub vanilla_sqnr_db: f64,
    pub hadamard_sqnr_db: f64,
    pub mse_reduction_ratio: f64,
    pub max_abs_err_vanilla: f32,
    pub max_abs_err_hadamard: f32,
}

/// The exporter exposes narrowing but keeps its widening helper private.
/// Decode finite binary16 scales, including signed zero and subnormals.
fn finite_half(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let magnitude = u32::from(bits & 0x7fff);
    let value = if magnitude < 1024 {
        (magnitude as f32 / 16_777_216.0).to_bits()
    } else {
        (magnitude + (112 << 10)) << 13
    };
    f32::from_bits(sign | value)
}

/// Logical KORA2 v2 block. The file places all packed bytes before an aligned
/// array of little-endian scales. No file-level padding enters the matmul.
struct Q4Block {
    packed: [u8; 16],
    scale_bits: u16,
}

impl Q4Block {
    fn encode(chunk: &[f32]) -> Result<Self, String> {
        let mut block = [0.0; 32];
        block[..chunk.len()].copy_from_slice(chunk);
        let mut lo = block[0];
        let mut hi = block[0];
        for &x in &block {
            if !x.is_finite() {
                return Err("nonfinite Q4_0 weight".into());
            }
            if x < lo {
                lo = x;
            }
            if x > hi {
                hi = x;
            }
        }
        // Match write_encoded_tensor: negative wins ties, and rounding the
        // scale precedes code assignment even when it underflows to zero.
        let extremum = if -lo >= hi { lo } else { hi };
        let scale_bits = f32_to_f16_bits(-0.125 * extremum);
        if scale_bits & 0x7c00 == 0x7c00 {
            return Err("Q4_0 scale overflow".into());
        }
        let scale = finite_half(scale_bits);
        let denom = if scale == 0.0 { 1.0 } else { scale };
        let code = |x: f32| ((x / denom).round_ties_even().clamp(-8.0, 7.0) + 8.0) as u8;
        let packed = std::array::from_fn(|i| code(block[i]) | (code(block[i + 16]) << 4));
        Ok(Self { packed, scale_bits })
    }

    fn decode(&self, chunk: &mut [f32]) {
        let scale = finite_half(self.scale_bits);
        for (i, x) in chunk.iter_mut().enumerate() {
            let nibble = (self.packed[i % 16] >> (4 * (i / 16))) & 15;
            *x = (f32::from(nibble) - 8.0) * scale;
        }
    }
}

fn round_trip_q4_0(row: &mut [f32]) -> Result<(), String> {
    for chunk in row.chunks_mut(32) {
        Q4Block::encode(chunk)?.decode(chunk);
    }
    Ok(())
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn sqnr_db(signal: f64, noise: f64) -> f64 {
    if noise == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (signal / noise).log10()
    }
}

/// Compare W x to Q(W) x and Q(W H) (H^T x) for a fixed unsigned block H.
/// Weights are [rows, cols], activations are one or more row-major vectors
/// [samples, cols]. Each row is quantized once per basis. Dot products are
/// FP32 and error energies accumulate in FP64. Zero noise gives infinite SQNR.
pub fn simulate_hadamard_q4_0_matmul(
    weights: &[f32],
    activations: &[f32],
    rows: usize,
    cols: usize,
    block_size: usize,
) -> Result<Q4QuantComparison, String> {
    if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(weights.len()) {
        return Err("expected nonempty weights of shape [rows, cols]".into());
    }
    if activations.is_empty() || !activations.len().is_multiple_of(cols) {
        return Err("expected one or more complete activation vectors".into());
    }
    if !block_size.is_power_of_two() || !cols.is_multiple_of(block_size) {
        return Err("Hadamard block size must be a power of two dividing cols".into());
    }
    if !activations.iter().all(|x| x.is_finite()) {
        return Err("nonfinite activation".into());
    }
    let mut rotated_x = activations.to_vec();
    block_hadamard_inplace(&mut rotated_x, block_size)?;
    let mut plain = vec![0.0; cols];
    let mut rotated = vec![0.0; cols];
    let (mut signal, mut vanilla_noise, mut rotated_noise) = (0.0, 0.0, 0.0);
    let (mut max_vanilla, mut max_rotated) = (0.0_f32, 0.0_f32);
    for w in weights.chunks_exact(cols) {
        plain.copy_from_slice(w);
        round_trip_q4_0(&mut plain)?;
        rotated.copy_from_slice(w);
        block_hadamard_inplace(&mut rotated, block_size)?;
        round_trip_q4_0(&mut rotated)?;
        for (x, hx) in activations
            .chunks_exact(cols)
            .zip(rotated_x.chunks_exact(cols))
        {
            let reference = dot(w, x);
            let e0 = f64::from(dot(&plain, x)) - f64::from(reference);
            let e1 = f64::from(dot(&rotated, hx)) - f64::from(reference);
            if !e0.is_finite() || !e1.is_finite() {
                return Err("nonfinite FP32 matmul output".into());
            }
            signal += f64::from(reference).powi(2);
            vanilla_noise += e0 * e0;
            rotated_noise += e1 * e1;
            max_vanilla = max_vanilla.max(e0.abs() as f32);
            max_rotated = max_rotated.max(e1.abs() as f32);
        }
    }
    let count = rows as f64 * (activations.len() / cols) as f64;
    Ok(Q4QuantComparison {
        vanilla_mse: vanilla_noise / count,
        hadamard_mse: rotated_noise / count,
        vanilla_sqnr_db: sqnr_db(signal, vanilla_noise),
        hadamard_sqnr_db: sqnr_db(signal, rotated_noise),
        mse_reduction_ratio: if vanilla_noise == rotated_noise {
            1.0
        } else {
            vanilla_noise / rotated_noise
        },
        max_abs_err_vanilla: max_vanilla,
        max_abs_err_hadamard: max_rotated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v4_family_satisfies_100pct_mod64_alignment_and_matches_paper10_counts() {
        for (spec, stored, active, inactive, kv, width_sum) in [
            (
                V4Spec::arena_25m(),
                25_425_611,
                13_235_915,
                12_189_696,
                6_291_456,
                6464,
            ),
            (
                V4Spec::flagship_510m(),
                510_462_015,
                160_106_559,
                350_355_456,
                58_720_256,
                37_760,
            ),
            (
                V4Spec::scale_1500m(),
                1_499_950_501,
                349_924_773,
                1_150_025_728,
                83_886_080,
                72_576,
            ),
        ] {
            assert_eq!(spec.layer_ff_widths.iter().sum::<usize>(), width_sum);
            let audit = spec.audit_hardware_alignment();
            assert!(audit.all_mod64 && audit.all_mod32 && audit.all_mod16);
            let c = spec.census();
            assert_eq!((c.stored, c.active, c.inactive), (stored, active, inactive));
            assert_eq!(c.kv_bytes_at_context(spec.context), kv);
            assert_eq!(c.recurrent_state_bytes_fp32, 0);
            assert_eq!(c.wmma_16x16_tile_efficiency_pct, 100.0);
            assert_eq!(c.q4_0_block32_waste_pct, 0.0);
        }

        let cfg = KoraConfig::arena_25m(ArchMode::Full, 1024).with_vstack(true);
        let audit = audit_v3_config_alignment(&cfg);
        assert!(!audit.all_mod64 && !audit.all_mod32 && !audit.all_mod16);
        let down = audit
            .misaligned(16)
            .find(|p| p.name == "L1.ffn.down")
            .unwrap();
        assert_eq!((down.rows, down.cols), (256, 443));
        assert_eq!(down.q4_0_block32_waste_pct(), Some(100.0 * 5.0 / 448.0));
        assert_eq!(down.wmma_16x16_tile_efficiency_pct(), 100.0 * 443.0 / 448.0);
        assert!(
            audit
                .misaligned(32)
                .any(|p| p.name == "L1.ffn.up" && p.rows == 443)
        );
        assert!(audit.q4_0_block32_waste_pct > 0.0);
        assert!(audit.wmma_16x16_tile_efficiency_pct < 100.0);
        let table = format_v3_vs_v4_comparison();
        assert!(table.contains("98.884"));
        assert!(
            table.contains("25427085")
                && table.contains("510419501")
                && table.contains("1499950501")
        );
    }

    #[test]
    fn variants_account_for_gates_recurrent_state_and_selected_experts() {
        let arena = V4Spec::arena_25m();
        let base = arena.census();
        let hybrid = arena
            .clone()
            .with_hybrid_deltanet(vec![3, 7, 11])
            .with_three_stream_cayley()
            .with_bounded_relu2(8.0);
        assert_eq!(hybrid.streams, 3);
        assert_eq!(hybrid.pre_cap, 8.0);
        let c = hybrid.census();
        assert_eq!(c.stored, base.stored + 9216);
        assert_eq!(c.active, base.active + 9216);
        assert_eq!(c.kv_bytes_per_token_fp16 * 4, base.kv_bytes_per_token_fp16);
        assert_eq!(c.recurrent_state_bytes_fp32, 294_912);
        let flagship = V4Spec::flagship_510m()
            .with_hybrid_deltanet(vec![3, 7, 11, 13])
            .census();
        assert_eq!(flagship.recurrent_state_bytes_fp32, 655_360);
        assert_eq!(flagship.kv_bytes_at_context(4096), 16_777_216);

        let split = arena.with_fine_grained_moe(128, 32, 4);
        let audit = split.audit_hardware_alignment();
        assert!(!audit.all_mod64 && audit.all_mod32 && audit.all_mod16);
        assert!(
            audit
                .misaligned(64)
                .any(|p| p.copies == 128 && p.cols == 32)
        );
        let c = split.census();
        assert_eq!(c.inactive, base.inactive);
        assert_eq!(c.active, base.active + 6 * 256 * 64);
        assert_eq!(c.stored, base.stored + 6 * 256 * 64);
    }

    #[test]
    fn bounded_relu2_matches_finite_differences_and_never_overflows_f16() {
        let h = 1.0 / 64.0;
        let dy = -0.75;
        for cap in [8.0, 16.0] {
            for x in [-1e6, -1.0, 0.125, 1.5, 6.25, 7.875, 15.875, 17.0, 1e6] {
                let f = |z| bounded_relu2_f32(z, cap);
                let slope = dy * (f(x + h) - f(x - h)) / (2.0 * h);
                assert!((bounded_relu2_backward_f32(x, dy, cap) - slope).abs() < 1e-5);
                assert!((0.0..=256.0).contains(&f(x)));
                assert_ne!(f32_to_f16_bits(f(x)) & 0x7c00, 0x7c00);
            }
            for edge in [0.0, cap] {
                assert_eq!(bounded_relu2_backward_f32(edge, dy, cap), 0.0);
            }
        }
        assert_eq!(bounded_relu2_f32(1e6, 16.0), 256.0);
        assert!(bounded_relu2_f32(f32::NAN, 16.0).is_nan());
    }

    #[test]
    fn fwht_is_orthonormal_involution() {
        let norm = |x: &[f32]| x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
        for (size, block) in [
            (1, 1),
            (32, 32),
            (64, 64),
            (256, 256),
            (768, 64),
            (768, 256),
        ] {
            let input: Vec<_> = (0..size)
                .map(|i| ((i * i * 7 + 13 * i) % 97) as f32 / 48.0 - 1.0)
                .collect();
            let mut work = input.clone();
            let transform = |x: &mut [f32]| {
                if size == block {
                    fwht_normalized_inplace(x)
                } else {
                    block_hadamard_inplace(x, block)
                }
            };
            transform(&mut work).unwrap();
            assert!((norm(&work) - norm(&input)).abs() < 1e-6);
            transform(&mut work).unwrap();
            assert!(work.iter().zip(input).all(|(x, y)| (x - y).abs() < 1e-6));
        }
        let mut impulse = [0.0, 1.0, 0.0, 0.0];
        fwht_normalized_inplace(&mut impulse).unwrap();
        assert_eq!(impulse, [0.5, -0.5, 0.5, -0.5]);
    }

    #[test]
    fn q4_0_matches_exporter_nibbles_scales_and_rounding() {
        let values: [f32; 32] = std::array::from_fn(|i| (i.min(31 - i) as f32 - 8.0) * 0.5);
        let encoded = Q4Block::encode(&values).unwrap();
        assert_eq!(encoded.scale_bits, 0x3800);
        for (i, &pair) in encoded.packed.iter().enumerate() {
            assert_eq!(pair, (i | ((15 - i) << 4)) as u8);
        }
        let mut decoded = [0.0; 32];
        encoded.decode(&mut decoded);
        assert_eq!(values, decoded);
        let mut ties = [-4.0, 4.0, 0.25, 0.75, -0.75];
        round_trip_q4_0(&mut ties).unwrap();
        assert_eq!(ties, [-4.0, 3.5, 0.0, 1.0, -1.0]);
        let mut positive = [5.25; 33];
        assert!(finite_half(Q4Block::encode(&positive[..32]).unwrap().scale_bits) < 0.0);
        round_trip_q4_0(&mut positive).unwrap();
        assert_eq!(positive, [5.25; 33]);
        let mut tiny = [-8.0 * 2.0_f32.powi(-24), 1.0e-12];
        round_trip_q4_0(&mut tiny).unwrap();
        assert_eq!(tiny, [-8.0 * 2.0_f32.powi(-24), 0.0]);
        // The stored scale rounds to 1.0 before assignment (2.5 is a tie).
        let mut rounded = [-7.999, 2.5];
        round_trip_q4_0(&mut rounded).unwrap();
        assert_eq!(rounded, [-8.0, 2.0]);
    }

    #[test]
    fn malformed_shapes_and_invalid_weights_are_rejected() {
        assert!(fwht_normalized_inplace(&mut []).is_err());
        let mut row = [1.0; 12];
        for block in [0, 3, 8, 16] {
            assert!(block_hadamard_inplace(&mut row, block).is_err());
            assert_eq!(row, [1.0; 12]);
        }
        let run = simulate_hadamard_q4_0_matmul;
        assert!(run(&row, &row, 2, 6, 4).is_err());
        assert!(run(&row, &row, usize::MAX, 2, 2).is_err());
        assert!(run(&row, &row[..11], 1, 12, 4).is_err());
        assert!(run(&[f32::INFINITY], &[1.0], 1, 1, 1).is_err());
        assert!(run(&[1.0], &[f32::NAN], 1, 1, 1).is_err());
        assert!(run(&[1e6], &[1.0], 1, 1, 1).is_err());
        let zero = run(&[0.0; 32], &[1.0; 32], 1, 32, 32).unwrap();
        assert_eq!(zero.mse_reduction_ratio, 1.0);
        assert_eq!(zero.hadamard_sqnr_db, f64::INFINITY);
    }

    const ROWS: usize = 64;
    const COLS: usize = 768;

    fn calibration() -> (Vec<f32>, Vec<f32>) {
        // Fixed seed and shared channel gains across all rows/tokens.
        // Gaussian-like bulk with rare, high-variance projection columns.
        let mut state = 4829_u32;
        let mut uniform = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / 16_777_216.0
        };
        let weight_gain: Vec<_> = (0..COLS)
            .map(|_| if uniform() < 0.02 { 24.0 } else { 1.0 })
            .collect();
        let input_gain: Vec<_> = (0..COLS)
            .map(|_| if uniform() < 0.04 { 2.0 } else { 1.0 })
            .collect();
        let mut normal = || (0..12).map(|_| uniform()).sum::<f32>() - 6.0;
        let w = (0..ROWS * COLS)
            .map(|i| 0.008 * weight_gain[i % COLS] * normal())
            .collect();
        let x = (0..16 * COLS)
            .map(|i| bounded_relu2_f32(0.65 * input_gain[i % COLS] * normal(), 16.0))
            .collect();
        (w, x)
    }

    #[test]
    fn hadamard_q4_0_reduces_outlier_matmul_error_dramatically() {
        let (w, x) = calibration();
        let mut wh = w.clone();
        let mut hx = x.clone();
        block_hadamard_inplace(&mut wh, 64).unwrap();
        block_hadamard_inplace(&mut hx, 64).unwrap();
        let mut worst = 0.0_f32;
        for (row, rotated) in w.as_chunks::<COLS>().0.iter().zip(wh.as_chunks::<COLS>().0) {
            for (input, transformed) in x.as_chunks::<COLS>().0.iter().zip(hx.as_chunks::<COLS>().0)
            {
                worst = worst.max((dot(row, input) - dot(rotated, transformed)).abs());
            }
        }
        assert!(worst < 1e-5, "FP32 basis change error: {worst}");
        let q = simulate_hadamard_q4_0_matmul(&w, &x, ROWS, COLS, 64).unwrap();
        let gain = q.hadamard_sqnr_db - q.vanilla_sqnr_db;
        println!("H64 synthetic calibration: {q:?}, gain={gain} dB, FP32 peak error={worst}");
        assert!(q.hadamard_mse < q.vanilla_mse);
        assert!(gain > 3.0);
        assert!((gain - 10.0 * q.mse_reduction_ratio.log10()).abs() < 1e-10);
    }
}
