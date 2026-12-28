//! Read-only structural diagnostics for architecture proposals 01-04 and 06.
//!
//! A probe is one next-token window, including its final label. All statistics
//! use the same non-BOS target mask as training. Thresholds below are screening
//! heuristics for one window. Persistent starvation and usefulness require
//! repeated evaluations on representative documents.

use std::collections::HashMap;
use std::fmt::{self, Write};
use std::path::Path;

use burn::module::Module;
use burn::tensor::activation::{sigmoid, softmax};
use burn::tensor::module::embedding;
use burn::tensor::{Device, Int, Tensor};

use crate::config::{AmpPrecision, ArchMode, EPS_F32, KoraConfig};
use crate::copy::DualCopyDoc;
use crate::dynamics::KoraLoadStates;
use crate::generate::{linear_logits, token_tensor};
use crate::kbin::{KbinArchive, load_pytorch_weights_strict};
use crate::layers::{DocumentLayout, RopeTable, rms_norm_3d_zc, rms_norm_unit_3d};
use crate::memory::{NormalizedSemBank, SemLoadState, SemanticReader, V3EngramParams};
use crate::model::KoraModel;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HealthStatus {
    Ok,
    Warn,
    Alert,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MhcSublayerStats {
    pub layer: usize,
    /// 0 for attention, 1 for the feed-forward branch.
    pub sublayer: usize,
    /// The mean matrix is [[p, 1-p], [1-p, p]].
    pub mean_p: f64,
    pub min_p: f64,
    pub max_p: f64,
    pub max_spectral_norm: f64,
    pub mean_abs_contrast: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MhcContrastReport {
    pub sublayers: Vec<MhcSublayerStats>,
    pub max_spectral_norm: f64,
    /// Proposal 01 zero-logit prior, tanh(1.5)^(2L). Dense has an empty product.
    pub direct_contrast_retention: f64,
    /// Average of per-token products of |2p-1|, excluding branch injections.
    pub probe_contrast_retention: f64,
    /// Median centered energy fraction after FFN writes in the final third
    /// of the blocks. Unlike direct retention this includes all injections.
    pub median_late_contrast_energy: Option<f64>,
    pub status: HealthStatus,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointAddressStats {
    pub left_utilization: f64,
    pub right_utilization: f64,
    pub left_entropy_bits: f64,
    pub right_entropy_bits: f64,
    pub joint_entropy_bits: f64,
    pub max_joint_entropy_bits: f64,
    pub active_joint_cell_fraction: f64,
    pub top_n_mass_share: f64,
    /// Top-N share divided by 1/N. A permuted diagonal also scores N.
    pub diagonal_concentration_ratio: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SemHeadHealth {
    pub head: usize,
    /// Proposal 02 expects both the read probabilities and controller visits.
    pub weighted: JointAddressStats,
    pub hard: JointAddressStats,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SemReaderHealth {
    pub layer: usize,
    pub mean_gate: f64,
    pub heads: Vec<SemHeadHealth>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SemBankHealthReport {
    pub side: usize,
    pub readers: Vec<SemReaderHealth>,
    pub status: HealthStatus,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoeLayerHealth {
    pub layer: usize,
    pub load_shares: Vec<f64>,
    pub load_gini: f64,
    pub starved_experts: usize,
    pub max_weight_cosine: f64,
    pub mean_weight_cosine: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoeDiversityReport {
    pub layers: Vec<MoeLayerHealth>,
    pub max_weight_cosine: f64,
    pub mean_weight_cosine: f64,
    /// Strongest pair (layer, expert A, expert B, cosine) across routed layers.
    pub top_clone_pair: Option<(usize, usize, usize, f64)>,
    pub status: HealthStatus,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RowRmsStats {
    pub min: f64,
    pub median: f64,
    pub p95: f64,
    pub max: f64,
    pub dead_row_fraction: f64,
    pub nonfinite_rows: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BandGateBalance {
    pub layer: usize,
    pub mean_bigram_gate: f64,
    pub mean_trigram_skip_gate: f64,
    pub bigram_share: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngramHealthReport {
    /// Physical tables 0 and 1, including their skip slices. In V3 the fifth
    /// bigram slice lives in table 1 and belongs to the first gate band.
    pub bigram: RowRmsStats,
    pub trigram: RowRmsStats,
    pub v3_band_gates: Option<Vec<BandGateBalance>>,
    pub status: HealthStatus,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CopyHeadHealth {
    pub temperature: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub witness_credit: f64,
    pub witness_trust: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CopyDocHealthReport {
    pub heads: [CopyHeadHealth; 2],
    pub guard_weight: f64,
    pub enabled_fraction: f64,
    /// Final guarded mixture weight, zero where no legal source exists.
    pub mean_copy_probability: f64,
    pub mean_target_mass: f64,
    /// Fraction of valid labels with strictly positive copy mass.
    pub target_mass_coverage: f64,
    pub status: HealthStatus,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HealthReport {
    pub lean_isoparam: bool,
    pub adaptive_loop: bool,
    pub adaptive_prior_beta: f64,
    pub adaptive_prior_tau: f64,
    pub adaptive_exit_threshold: f64,
    pub adaptive_expected_depth: Option<f64>,
    pub adaptive_kl_loss: Option<f64>,
    pub status: HealthStatus,
    pub valid_targets: usize,
    pub mhc: MhcContrastReport,
    pub sembank: Option<SemBankHealthReport>,
    pub moe: Option<MoeDiversityReport>,
    pub engram: Option<EngramHealthReport>,
    pub copydoc: Option<CopyDocHealthReport>,
    pub warnings: Vec<String>,
}

fn floats<const D: usize>(x: Tensor<D>) -> Vec<f32> {
    x.into_data().try_into_vec::<f32>().expect("FP32 tensor")
}

fn entropy(mass: &[f64], total: f64) -> f64 {
    if !total.is_finite() {
        return f64::NAN;
    }
    mass.iter()
        .filter(|&&m| m > 0.0)
        .map(|&m| {
            let p = m / total;
            -p * p.log2()
        })
        .sum()
}

/// Analyze a row-major N by N histogram of nonnegative counts or masses.
/// An empty sample has zero empirical entropy and utilization.
pub fn analyze_joint_addresses(side: usize, mass: &[f64]) -> JointAddressStats {
    assert!(side > 0 && side.checked_mul(side) == Some(mass.len()));
    let mut left = vec![0.0; side];
    let mut right = vec![0.0; side];
    for (cell, &w) in mass.iter().enumerate() {
        left[cell / side] += w;
        right[cell % side] += w;
    }
    let total = left.iter().sum::<f64>();
    let mut top = mass.to_vec();
    top.select_nth_unstable_by(side - 1, |a, b| b.total_cmp(a));
    let top_n_mass_share = if total == 0.0 {
        0.0
    } else {
        top[..side].iter().sum::<f64>() / total
    };
    let active = |v: &[f64]| v.iter().filter(|&&w| w > 0.0).count() as f64 / v.len() as f64;
    JointAddressStats {
        left_utilization: active(&left),
        right_utilization: active(&right),
        left_entropy_bits: entropy(&left, total),
        right_entropy_bits: entropy(&right, total),
        joint_entropy_bits: entropy(mass, total),
        max_joint_entropy_bits: (mass.len() as f64).log2(),
        active_joint_cell_fraction: active(mass),
        top_n_mass_share,
        diagonal_concentration_ratio: top_n_mass_share * side as f64,
    }
}

/// Population Gini for nonnegative loads. An empty or all-zero sample scores zero.
pub fn gini_coefficient(loads: &[f64]) -> f64 {
    let total = loads.iter().sum::<f64>();
    if total == 0.0 {
        return 0.0;
    }
    let mut sorted = loads.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let n = sorted.len() as f64;
    let sum = sorted
        .iter()
        .enumerate()
        .map(|(i, x)| (2.0 * i as f64 + 1.0 - n) * x)
        .sum::<f64>();
    (sum / (n * total)).clamp(0.0, 1.0)
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

/// Compare concatenated expert-major [up, down] rows without copying or
/// separately normalizing the two matrices. Undefined cosines are NaN.
/// Weight similarity is a proxy for functional redundancy.
pub fn pairwise_expert_cosines(
    up: &[f32],
    down: &[f32],
    experts: usize,
) -> Vec<(usize, usize, f64)> {
    if experts == 0 {
        return Vec::new();
    }
    assert!(up.len().is_multiple_of(experts) && down.len().is_multiple_of(experts));
    let row = |x: &[f32], i: usize, j: usize| {
        let w = x.len() / experts;
        dot(&x[i * w..(i + 1) * w], &x[j * w..(j + 1) * w])
    };
    let inner = |i, j| row(up, i, j) + row(down, i, j);
    let norms: Vec<_> = (0..experts).map(|i| inner(i, i).sqrt()).collect();
    let mut pairs = Vec::with_capacity(experts * (experts - 1) / 2);
    for i in 0..experts {
        for j in i + 1..experts {
            let cos = inner(i, j) / (norms[i] * norms[j]);
            pairs.push((i, j, cos.clamp(-1.0, 1.0)));
        }
    }
    pairs
}

fn moe_health(
    model: &KoraModel,
    counts: Vec<Tensor<1>>,
    warnings: &mut Vec<String>,
) -> Option<MoeDiversityReport> {
    let routed = model
        .layers
        .iter()
        .enumerate()
        .filter_map(|(i, b)| Some((i, b.experts.as_ref()?)));
    let mut layers = Vec::new();
    let mut status = HealthStatus::Ok;
    let mut top_clone_pair = None;
    let mut sum = 0.0;
    let mut n = 0;
    for ((layer, exp), counts) in routed.zip(counts) {
        let counts = floats(counts);
        let total = counts.iter().sum::<f32>() as f64;
        let e = exp.n_experts;
        let load_shares: Vec<_> = counts.iter().map(|&x| x as f64 / total).collect();
        let load_gini = gini_coefficient(&load_shares);
        let starved_experts = load_shares.iter().filter(|&&q| q < 0.25 / e as f64).count();
        if total >= 4.0 * e as f64 && (starved_experts > 0 || load_gini > 0.4) {
            status = status.max(HealthStatus::Warn);
            warnings.push(format!("MoE layer {layer} has {starved_experts}/{e} starved experts and load Gini {load_gini:.3} on this probe."));
        }
        let pairs = pairwise_expert_cosines(&floats(exp.up.val()), &floats(exp.down.val()), e);
        let mut best = f64::NEG_INFINITY;
        let mut layer_sum = 0.0;
        for &(a, b, cos) in &pairs {
            if !cos.is_finite() {
                status = HealthStatus::Alert;
                warnings.push(format!(
                    "MoE layer {layer} has a zero or nonfinite expert norm in pair ({a}, {b})."
                ));
                continue;
            }
            if top_clone_pair.is_none_or(|(_, _, _, c)| cos > c) {
                top_clone_pair = Some((layer, a, b, cos));
            }
            if cos >= 0.95 {
                status = status.max(if cos >= 0.999 {
                    HealthStatus::Alert
                } else {
                    HealthStatus::Warn
                });
                warnings.push(format!("MoE clone candidate (layer, expert A, expert B) = ({layer}, {a}, {b}), weight cosine {cos:.6}."));
            }
            best = best.max(cos);
            layer_sum += cos;
        }
        let valid = pairs.iter().filter(|p| p.2.is_finite()).count();
        sum += layer_sum;
        n += valid;
        layers.push(MoeLayerHealth {
            layer,
            load_shares,
            load_gini,
            starved_experts,
            max_weight_cosine: if valid == 0 { f64::NAN } else { best },
            mean_weight_cosine: layer_sum / valid as f64,
        });
    }
    (!layers.is_empty()).then(|| MoeDiversityReport {
        layers,
        max_weight_cosine: top_clone_pair.map_or(f64::NAN, |p| p.3),
        mean_weight_cosine: sum / n as f64,
        top_clone_pair,
        status,
    })
}

fn row_stats(table: Tensor<2>) -> RowRmsStats {
    let [rows, width] = table.dims();
    let mut values: Vec<_> = floats(table)
        .chunks_exact(width)
        .map(|r| (dot(r, r) / width as f64).sqrt())
        .filter(|r| r.is_finite())
        .collect();
    values.sort_unstable_by(f64::total_cmp);
    let quantile = |q: f64| {
        if values.is_empty() {
            return f64::NAN;
        }
        let x = q * (values.len() - 1) as f64;
        let lo = values[x.floor() as usize];
        lo + x.fract() * (values[x.ceil() as usize] - lo)
    };
    RowRmsStats {
        min: quantile(0.0),
        median: quantile(0.5),
        p95: quantile(0.95),
        max: quantile(1.0),
        dead_row_fraction: values.partition_point(|&x| x < 1e-6) as f64 / rows as f64,
        nonfinite_rows: rows - values.len(),
    }
}

// Use the live context and normalized memory term from inject_streams_v3_cached.
// The gate biases by themselves describe only a zero-input prior.
fn band_gates(
    v3: &V3EngramParams,
    layer: usize,
    site: usize,
    h: Tensor<3>,
    memory: &Tensor<3>,
    scale: Tensor<1>,
    valid: &Tensor<2>,
) -> BandGateBalance {
    let [b, t, w] = memory.dims();
    let split = 5 * (w / 8);
    let weighted = (memory.clone() / scale.reshape([1, 1, 1]))
        * v3.gate_m
            .val()
            .slice([site..site + 1, 0..w])
            .reshape([1, 1, w]);
    let band = |r| weighted.clone().slice([0..b, 0..t, r]).sum_dim(2);
    let logits = v3.band_gates[site].forward_3d(rms_norm_unit_3d(h), AmpPrecision::F32)
        + Tensor::cat(vec![band(0..split), band(split..w)], 2);
    let means = floats(
        (sigmoid(logits) * valid.clone().unsqueeze_dim::<3>(2))
            .reshape([b * t, 2])
            .sum_dim(0)
            / valid.clone().sum().reshape([1, 1]),
    );
    let a = means[0] as f64;
    let b = means[1] as f64;
    BandGateBalance {
        layer,
        mean_bigram_gate: a,
        mean_trigram_skip_gate: b,
        bigram_share: a / (a + b),
    }
}

fn engram_health(
    model: &KoraModel,
    gates: Vec<BandGateBalance>,
    warnings: &mut Vec<String>,
) -> Option<EngramHealthReport> {
    let mem = model.memory.as_ref()?;
    let bigram = row_stats(mem.table0.val());
    let trigram = row_stats(mem.table1.val());
    let mut status = HealthStatus::Ok;
    for (name, stats) in [("bigram", &bigram), ("trigram", &trigram)] {
        let dead = stats.dead_row_fraction;
        if stats.nonfinite_rows > 0 || dead > 0.01 {
            status = status.max(if stats.nonfinite_rows > 0 || dead >= 0.25 {
                HealthStatus::Alert
            } else {
                HealthStatus::Warn
            });
            warnings.push(format!(
                "Engram {name} table has {:.2}% dead rows and {} nonfinite rows.",
                100.0 * dead,
                stats.nonfinite_rows
            ));
        }
    }
    for g in &gates {
        if !g.bigram_share.is_finite()
            || !(0.02..=0.98).contains(&g.bigram_share)
            || g.mean_bigram_gate + g.mean_trigram_skip_gate < 0.01
        {
            status = status.max(if g.bigram_share.is_finite() {
                HealthStatus::Warn
            } else {
                HealthStatus::Alert
            });
            warnings.push(format!(
                "Engram layer {} has weak or unbalanced V3 gates ({:.4}, {:.4}).",
                g.layer, g.mean_bigram_gate, g.mean_trigram_skip_gate
            ));
        }
    }
    Some(EngramHealthReport {
        bigram,
        trigram,
        v3_band_gates: mem.v3.as_ref().map(|_| gates),
        status,
    })
}

// SemanticReader returns the two marginal histograms and optionally the
// normalized query spheres. Replay just its discrete lookup from those spheres.
// In particular, load bias affects membership but never the read probability.
fn selected_cells(
    reader: &SemanticReader,
    keys: &NormalizedSemBank,
    load: &SemLoadState,
    queries: Tensor<3>,
) -> (Tensor<3, Int>, Tensor<3>) {
    let h = reader.sem_heads;
    let n = reader.sem_side;
    let [_, m, k] = queries.dims();
    let a = queries.clone().slice([0..h, 0..m, 0..k]);
    let b = queries.slice([h..2 * h, 0..m, 0..k]);
    let tau = reader
        .log_tau
        .val()
        .clamp(2.0f32.ln(), 32.0f32.ln())
        .exp()
        .reshape([h, 1, 1]);
    let code = Tensor::cat(
        vec![
            a.clone().slice([0..h, 0..m, 0..8]),
            b.clone().slice([0..h, 0..m, 0..8]),
        ],
        2,
    );
    let norm = code.clone().square().sum_dim(2).clamp_min(1e-24).sqrt();
    let term = (code / norm).matmul(keys.u_n.clone().swap_dims(1, 2));
    let term = (term.clone() - term.mean_dim(2)) * reader.sem_lambda;
    let left = a.matmul(keys.k1_n.clone().swap_dims(1, 2)) * tau.clone();
    let right = b.matmul(keys.k2_n.clone().swap_dims(1, 2)) * tau;
    let count = n.min(8);
    let shortlist = |scores: Tensor<3>| {
        let ids = if count == n {
            Tensor::<1, Int>::arange(0..n as i64, &scores.device())
                .reshape([1, 1, n])
                .repeat_dim(0, h)
                .repeat_dim(1, m)
        } else {
            scores.clone().argtopk(count, 2)
        };
        (scores.gather(2, ids.clone()), ids)
    };
    let (a, ai) = shortlist(left.clone() + load.b1.clone().unsqueeze_dim::<3>(1));
    let (b, bi) = shortlist(right.clone() + load.b2.clone().unsqueeze_dim::<3>(1));
    let pairs = (a.unsqueeze_dim::<4>(3) + b.unsqueeze_dim::<4>(2)).reshape([h, m, count * count]);
    let ids = pairs.clone().argtopk(8, 2);
    let scores = pairs.gather(2, ids.clone());
    let i = ids.clone().div_scalar(count as i64);
    let j = ids - i.clone().mul_scalar(count as i64);
    let i = ai.gather(2, i);
    let j = bi.gather(2, j);
    let bonus = term.gather(2, i.clone().bitwise_xor(j.clone()));
    let order = (scores + bonus.clone()).argtopk(4, 2);
    let i = i.gather(2, order.clone());
    let j = j.gather(2, order.clone());
    let raw = left.gather(2, i.clone()) + right.gather(2, j.clone()) + bonus.gather(2, order);
    (i.mul_scalar(n as i64) + j, softmax(raw, 2))
}

fn reader_heads(
    cells: Tensor<3, Int>,
    probabilities: Tensor<3>,
    side: usize,
    mask: &[f32],
) -> Vec<SemHeadHealth> {
    let [heads, t, k] = cells.dims();
    let indices = cells.into_data().try_into_vec_as::<i32>().unwrap();
    let probabilities = floats(probabilities);
    (0..heads)
        .map(|head| {
            let mut hard = vec![0.0; side * side];
            let mut weighted = vec![0.0; side * side];
            for (row, &valid) in mask.iter().enumerate() {
                if valid == 0.0 {
                    continue;
                }
                let start = (head * t + row) * k;
                for r in start..start + k {
                    let cell = indices[r] as usize;
                    hard[cell] += 1.0;
                    weighted[cell] += probabilities[r] as f64;
                }
            }
            SemHeadHealth {
                head,
                hard: analyze_joint_addresses(side, &hard),
                weighted: analyze_joint_addresses(side, &weighted),
            }
        })
        .collect()
}

fn sembank_health(
    side: usize,
    readers: Vec<SemReaderHealth>,
    valid_targets: usize,
    warnings: &mut Vec<String>,
) -> SemBankHealthReport {
    let mut status = HealthStatus::Ok;
    for reader in &readers {
        let layer = reader.layer;
        if !reader.mean_gate.is_finite() || reader.mean_gate < 0.01 {
            status = status.max(if reader.mean_gate.is_finite() {
                HealthStatus::Warn
            } else {
                HealthStatus::Alert
            });
            warnings.push(format!(
                "SemBank reader at layer {layer} has mean gate {:.4}.",
                reader.mean_gate
            ));
        }
        for h in &reader.heads {
            let head = h.head;
            let diagonal = |s: &JointAddressStats| {
                let side_bits = s.max_joint_entropy_bits * 0.5;
                s.left_entropy_bits.min(s.right_entropy_bits) >= 0.85 * side_bits
                    && s.top_n_mass_share >= 0.9
                    && s.joint_entropy_bits <= 1.25 * side_bits
            };
            // A short probe cannot cover N^2 cells. Demand broad marginals
            // and strong top-N concentration, or an exact permutation.
            let exact = h.hard.left_utilization == 1.0
                && h.hard.right_utilization == 1.0
                && h.hard.active_joint_cell_fraction <= 1.0 / side as f64;
            if !h.weighted.joint_entropy_bits.is_finite() {
                status = HealthStatus::Alert;
                warnings.push(format!(
                    "SemBank layer {layer} head {head} has nonfinite read probabilities."
                ));
            } else if exact
                || (valid_targets >= side && (diagonal(&h.hard) || diagonal(&h.weighted)))
            {
                status = HealthStatus::Alert;
                warnings.push(format!("SemBank layer {layer} head {head} shows diagonal collapse despite broad side usage (joint entropy {:.3}/{:.3} bits).", h.weighted.joint_entropy_bits,h.weighted.max_joint_entropy_bits));
            } else if valid_targets >= side
                && (h.hard.left_utilization.min(h.hard.right_utilization) < 0.5
                    || h.hard.top_n_mass_share > 0.9)
            {
                status = status.max(HealthStatus::Warn);
                warnings.push(format!(
                    "SemBank layer {layer} head {head} has concentrated address visits."
                ));
            }
        }
    }
    SemBankHealthReport {
        side,
        readers,
        status,
    }
}

fn copy_health(
    model: &KoraModel,
    ptr: &DualCopyDoc,
    hidden: Tensor<3>,
    targets: &[u32],
    layout: &DocumentLayout,
    valid: usize,
    warnings: &mut Vec<String>,
) -> CopyDocHealthReport {
    let output = ptr.forward(hidden.clone(), targets, layout, false, AmpPrecision::F32);
    let guard_weight = output.guard_weight.into_scalar::<f32>() as f64;
    let scale = floats(ptr.log_scale.val());
    let beta1 = floats(ptr.beta1.val());
    let beta2 = floats(ptr.beta2.val());
    let heads = std::array::from_fn(|i| {
        let w = [&ptr.witness0, &ptr.witness1][i];
        CopyHeadHealth {
            temperature: scale[i].clamp(0.125f32.ln(), 4.0f32.ln()).exp() as f64,
            beta1: beta1[i] as f64,
            beta2: beta2[i] as f64,
            witness_credit: w.credit.val().into_scalar::<f32>() as f64,
            witness_trust: w.trust.val().into_scalar::<f32>() as f64,
        }
    });
    let t = targets.len();
    let d = model.d_model;
    let hidden = hidden.reshape([t, d]);
    let emb = model.emb.val().slice([0..model.output_vocab, 0..d]);
    // Match chunked_copy_ce, including the detached peak log probability.
    // The raw sigmoid alone omits both ConfidenceGuard and source legality.
    let mut features = Vec::new();
    for start in (0..t).step_by(128) {
        let end = (start + 128).min(t);
        let x = hidden.clone().slice([start..end, 0..d]);
        let logits = linear_logits(x, emb.clone(), AmpPrecision::F32);
        let peak = logits.clone().max_dim(1);
        let lse = peak.clone() + (logits - peak.clone()).exp().sum_dim(1).log();
        features.push(((peak - lse).clamp(-12.0, 0.0) + 3.0) / 3.0);
    }
    let conf = Tensor::cat(features, 0).reshape([1, t]);
    let gate = sigmoid(output.pre_gate + conf * guard_weight as f32) * output.enabled.clone();
    let mean = |x: Tensor<2>| {
        (x * layout.valid_f.clone()).sum().into_scalar::<f32>() as f64 / valid as f64
    };
    let enabled_fraction = mean(output.enabled);
    let mean_copy_probability = mean(gate);
    let mean_target_mass = mean(output.target_mass.clone());
    let target_mass_coverage = mean(output.target_mass.greater_elem(0.0).float());
    let mut status = HealthStatus::Ok;
    if ![mean_copy_probability, mean_target_mass, guard_weight]
        .iter()
        .all(|x| x.is_finite())
        || heads.iter().any(|h| {
            ![
                h.temperature,
                h.beta1,
                h.beta2,
                h.witness_trust,
                h.witness_credit,
            ]
            .iter()
            .all(|x| x.is_finite())
        })
    {
        status = HealthStatus::Alert;
        warnings.push("CopyDoc has nonfinite calibration or probe statistics.".into());
    } else {
        let [a, b] = heads.each_ref().map(|h| h.witness_trust.abs());
        if a.max(b) > 10.0 * a.min(b) || a.max(b) < 1e-6 {
            status = HealthStatus::Warn;
            warnings.push(format!(
                "CopyDoc Witness trust is weak or unbalanced ({:.4}, {:.4}).",
                heads[0].witness_trust, heads[1].witness_trust
            ));
        }
        if enabled_fraction > 0.0
            && !(0.001..=0.999).contains(&(mean_copy_probability / enabled_fraction))
        {
            status = HealthStatus::Warn;
            warnings.push("CopyDoc has a saturated guarded copy gate on eligible rows.".into());
        }
    }
    CopyDocHealthReport {
        heads,
        guard_weight,
        enabled_fraction,
        mean_copy_probability,
        mean_target_mass,
        target_mass_coverage,
        status,
    }
}

struct ProbeTrace {
    exits: crate::model::ExitStats,
    hidden: Tensor<3>,
    mhc: MhcContrastReport,
    readers: Vec<SemReaderHealth>,
    counts: Vec<Tensor<1>>,
    gates: Vec<BandGateBalance>,
}

fn empty_mhc() -> MhcContrastReport {
    MhcContrastReport {
        sublayers: Vec::new(),
        max_spectral_norm: 0.0,
        direct_contrast_retention: 1.0,
        probe_contrast_retention: 1.0,
        median_late_contrast_energy: None,
        status: HealthStatus::Ok,
    }
}

impl MhcContrastReport {
    fn record(
        &mut self,
        ctrl: &crate::layers::Mhc2Controls,
        ortho: bool,
        products: &mut [f64],
        mask: &[f32],
    ) {
        let mut min_p = f64::INFINITY;
        let mut max_p = f64::NEG_INFINITY;
        let mut sum = 0.0;
        let mut contrast = 0.0;
        let mut count = 0;
        if ortho {
            let m_raw = ctrl
                .m_raw
                .clone()
                .expect("ortho Mhc2 controls missing m_raw");
            for ((m, _product), &valid) in floats(m_raw).into_iter().zip(products).zip(mask) {
                if valid == 0.0 {
                    continue;
                }
                let theta = ((m as f64) * 0.5).tanh() * std::f64::consts::FRAC_PI_2;
                let c = theta.cos();
                min_p = min_p.min(c);
                max_p = max_p.max(c);
                sum += c;
                contrast += 1.0;
                count += 1;
            }
            let norm = 1.0f64;
            self.max_spectral_norm = self.max_spectral_norm.max(norm);
            let index = self.sublayers.len();
            self.sublayers.push(MhcSublayerStats {
                layer: index / 2,
                sublayer: index % 2,
                mean_p: sum / count as f64,
                min_p,
                max_p,
                max_spectral_norm: norm,
                mean_abs_contrast: contrast / count as f64,
            });
            return;
        }
        for ((p, product), &valid) in floats(ctrl.p.clone()).into_iter().zip(products).zip(mask) {
            if valid == 0.0 {
                continue;
            }
            let p = p as f64;
            min_p = min_p.min(p);
            max_p = max_p.max(p);
            sum += p;
            let c = (2.0 * p - 1.0).abs();
            *product *= c;
            contrast += c;
            count += 1;
        }
        let norm = 1.0f64
            .max((2.0 * min_p - 1.0).abs())
            .max((2.0 * max_p - 1.0).abs());
        self.max_spectral_norm = self.max_spectral_norm.max(norm);
        let index = self.sublayers.len();
        self.sublayers.push(MhcSublayerStats {
            layer: index / 2,
            sublayer: index % 2,
            mean_p: sum / count as f64,
            min_p,
            max_p,
            max_spectral_norm: norm,
            mean_abs_contrast: contrast / count as f64,
        });
    }

    fn finish(
        &mut self,
        ortho: bool,
        products: &[f64],
        valid: usize,
        energies: &mut [f32],
        warnings: &mut Vec<String>,
    ) {
        self.direct_contrast_retention = if ortho {
            1.0
        } else {
            1.5f64.tanh().powi(self.sublayers.len() as i32)
        };
        self.probe_contrast_retention = products.iter().sum::<f64>() / valid as f64;
        energies.sort_unstable_by(f32::total_cmp);
        let mid = energies.len() / 2;
        let energy = (energies[(energies.len() - 1) / 2] as f64 + energies[mid] as f64) * 0.5;
        self.median_late_contrast_energy = Some(energy);
        if !self.probe_contrast_retention.is_finite()
            || self.max_spectral_norm > 1.0 + 1e-5
            || energies.iter().any(|e| !e.is_finite())
        {
            self.status = HealthStatus::Alert;
            warnings.push("mHC2 has nonfinite streams or expansive transport.".into());
        } else if energy < 1e-4 {
            self.status = HealthStatus::Warn;
            warnings.push(format!("mHC2 late contrast energy is {energy:.3e}. Check persistence on subsequent windows."));
        } else if self.probe_contrast_retention < 0.01 {
            self.status = HealthStatus::Warn;
            warnings.push(format!("mHC2 retains {:.3}% of direct contrast on the probe. Check branch injections before inferring stream collapse.", self.probe_contrast_retention * 100.0));
        }
    }
}

// One FP32 evaluation sweep. The public feature API hides the two mHC2
// controls, V3 logits, and paired reader indices. Keep the order of writes
// identical to KoraModel::forward_inner and reuse the actual block modules.
fn trace_probe(
    model: &KoraModel,
    loads: &KoraLoadStates,
    layout: &DocumentLayout,
    valid: usize,
    warnings: &mut Vec<String>,
) -> ProbeTrace {
    let device = layout.valid_f.device();
    let t = layout.seq_len;
    let d = model.d_model;
    let mask = floats(layout.valid_f.clone());
    let mut products: Vec<_> = mask.iter().map(|&x| x as f64).collect();
    let mut energies = Vec::new();
    let mut mhc = empty_mhc();
    let mut readers = Vec::new();
    let mut counts = Vec::new();
    let mut gates = Vec::new();
    let mut anchors = Vec::new();
    let mut values = Vec::new();
    let v4_anchor_layers: Vec<usize> = (0..model.layers.len())
        .step_by(model.depth_stride)
        .take(3)
        .collect();
    let loop_start = model.layers.len() / 4;
    let loop_end = model.layers.len().saturating_sub(loop_start);
    let mut exits = crate::model::ExitStats::default();
    let mut moe_layer_slot: Vec<Option<usize>> = vec![None; model.layers.len()];
    let mut va_len_at_layer: Vec<usize> = vec![0; model.layers.len()];
    let mut shared_kv_banks: HashMap<usize, (Tensor<4>, Tensor<4>)> = HashMap::new();
    let mut moe_idx = 0usize;
    let x = embedding(model.emb.val(), token_tensor(&layout.ids_cpu, 1, &device));
    let delta = Tensor::cat(
        vec![
            x.clone().slice([0..1, 0..t, d / 2..d]),
            x.clone().slice([0..1, 0..t, 0..d / 2]),
        ],
        2,
    ) * 0.05;
    let (mut s0, mut s1) = (x.clone() + delta.clone(), x - delta);
    let combine = |a: &Tensor<3>, b: &Tensor<3>| a.clone() * 0.6 + b.clone() * 0.4;
    let memory = model
        .memory
        .as_ref()
        .map(|m| (m, m.lookup(layout, false, &device), m.v3_table_rms()));
    let bank = model.bank.as_ref().map(|b| (b, b.normalize_keys()));
    let amp = AmpPrecision::F32;

    #[allow(clippy::too_many_arguments)]
    let run_block = |block: &crate::model::KoraBlock,
                     s0: Tensor<3>,
                     s1: Tensor<3>,
                     va_slice: &[Tensor<4>],
                     route: Option<&crate::layers::DepthRoute>,
                     moe_slot: Option<usize>,
                     donor_kv: Option<&(Tensor<4>, Tensor<4>)>,
                     mhc: &mut MhcContrastReport,
                     products: &mut Vec<f64>|
     -> (
        Tensor<3>,
        Tensor<3>,
        Tensor<4>,
        Option<Tensor<1>>,
        Option<(Tensor<4>, Tensor<4>)>,
    ) {
        let hc = block.hc0.as_ref().unwrap();
        let (h, ctrl) = hc.read(&s0, &s1);
        mhc.record(&ctrl, hc.ortho, products, &mask);
        let z = block.canon0.as_ref().unwrap().forward(
            rms_norm_3d_zc(&block.pre, h, block.zero_centered_rms),
            layout,
        );
        let (a, v, produced_kv) = block
            .attn
            .forward_with_shared(z, layout, va_slice, route, amp, donor_kv);
        let (s0, s1) = hc.write(s0, s1, ctrl, a);

        let hc = block.hc1.as_ref().unwrap();
        let (h, ctrl) = hc.read(&s0, &s1);
        mhc.record(&ctrl, hc.ortho, products, &mask);
        // KoraBlock::post_norm folds the untrained Arena tail to unit gain.
        let trained = block.post.gamma.dims()[0];
        let post = if trained == d {
            rms_norm_3d_zc(&block.post, h, block.zero_centered_rms)
        } else {
            let front = if block.zero_centered_rms {
                block.post.gamma.val() + 1.0
            } else {
                block.post.gamma.val()
            };
            let gamma = Tensor::cat(vec![front, Tensor::ones([d - trained], &device)], 0);
            rms_norm_unit_3d(h) * gamma.reshape([1, 1, d])
        };
        let z = block.canon1.as_ref().unwrap().forward(post, layout);
        let mut delta = block.ffn.forward(z.clone(), amp);
        let mc = if let (Some(exp), Some(slot)) = (&block.experts, moe_slot) {
            let (routed, c) = exp.forward(z, &loads.moe[slot], layout, amp);
            delta = delta + routed;
            Some(c)
        } else {
            None
        };
        let (s0, s1) = hc.write(s0, s1, ctrl, delta);
        (s0, s1, v, mc, produced_kv)
    };

    for (i, block) in model.layers.iter().enumerate() {
        let before = combine(&s0, &s1);
        let mut h = before.clone();
        let anchor = i
            .is_multiple_of(model.depth_stride)
            .then(|| rms_norm_unit_3d(h.clone()));
        let route = i.checked_sub(1).map(|j| &model.depth[j]);
        if !model.vstack {
            anchors.extend(anchor.clone());
        }
        if let Some(route) = route {
            h = route.route_hidden(h, &anchors);
            if model.vstack {
                let diff = h.clone() - before.clone();
                s0 = s0 + diff.clone();
                s1 = s1 + diff;
            }
        }
        if model.vstack {
            anchors.extend(anchor);
        }
        if let Some((mem, features, rho)) = &memory
            && let Some(site) = model.static_layers.iter().position(|&l| l == i)
        {
            if let (Some(v3), Some(rho)) = (&mem.v3, rho) {
                h = combine(&s0, &s1);
                gates.push(band_gates(
                    v3,
                    i,
                    site,
                    h.clone(),
                    features,
                    rho.clone(),
                    &layout.valid_f,
                ));
                (s0, s1) = mem.inject_streams_v3_cached(s0, s1, &h, features, site, rho.clone());
            } else {
                h = mem.inject(h, features, site, amp);
            }
        }
        if let Some((bank, keys)) = &bank
            && let Some(site) = model.readers.iter().position(|&l| l == i)
        {
            let sr = &model.semantic[site];
            if sr.v2.is_some() {
                h = combine(&s0, &s1);
            }
            let load = &loads.sem[site];
            let out = sr.forward_with_normalized_keys(h, bank, keys, load, layout, true, amp);
            h = out.h;
            let (cells, prob) = selected_cells(
                sr,
                keys,
                load,
                out.sig_query.expect("requested query spheres"),
            );
            let heads = reader_heads(cells, prob, sr.sem_side, &mask);
            readers.push(SemReaderHealth {
                layer: i,
                mean_gate: out.gate_valid_sum.into_scalar::<f32>() as f64 / valid as f64,
                heads,
            });
            if let Some(v2) = &sr.v2 {
                (s0, s1) = v2.write_streams(s0, s1, out.scaled_y.expect("V2 write"));
            }
        }
        if !model.vstack
            && (i > 0 || model.static_layers.contains(&i) || model.readers.contains(&i))
        {
            let diff = h - before;
            s0 = s0 + diff.clone();
            s1 = s1 + diff;
        }

        let slot = if block.experts.is_some() {
            let s = moe_idx;
            moe_layer_slot[i] = Some(s);
            moe_idx += 1;
            Some(s)
        } else {
            None
        };
        va_len_at_layer[i] = values.len();
        let kv_owner = model.global_kv_owner(i);
        let donor_kv = kv_owner
            .filter(|&owner| owner != i)
            .and_then(|owner| shared_kv_banks.get(&owner));
        let (ns0, ns1, v, mc, produced_kv) = run_block(
            block,
            s0,
            s1,
            &values,
            route,
            slot,
            donor_kv,
            &mut mhc,
            &mut products,
        );
        if let (Some(owner), Some(kv_pair)) = (kv_owner, produced_kv)
            && owner == i
        {
            shared_kv_banks.insert(owner, kv_pair);
        }
        s0 = ns0;
        s1 = ns1;
        if i == 0 || (model.vstack && v4_anchor_layers.contains(&i)) {
            values.push(v);
        }
        if let Some(c) = mc {
            counts.push(c);
        }
        if let Some(le) = &model.loop_embed
            && loop_end > loop_start
            && i + 1 == loop_end
        {
            let extra_passes = model.loop_passes.saturating_sub(1).max(1);
            let mut candidates = Vec::new();
            for pass in 1..=extra_passes {
                if model.ouro_halt.is_some() {
                    candidates.push(Tensor::stack(vec![s0.clone(), s1.clone()], 2));
                }
                let cue = (le.val() * (pass as f32)).reshape([1, 1, d]);
                s0 = s0 + cue.clone();
                s1 = s1 + cue;
                for (j, &slot_opt) in moe_layer_slot
                    .iter()
                    .enumerate()
                    .take(loop_end)
                    .skip(loop_start)
                {
                    let va_slice = &values[..va_len_at_layer[j]];
                    let dr2 = (j > 0).then(|| &model.depth[j - 1]);
                    let loop_donor = model
                        .global_kv_owner(j)
                        .and_then(|owner| shared_kv_banks.get(&owner));
                    let (ns0_2, ns1_2, _, mc2, _) = run_block(
                        &model.layers[j],
                        s0,
                        s1,
                        va_slice,
                        dr2,
                        slot_opt,
                        loop_donor,
                        &mut mhc,
                        &mut products,
                    );
                    s0 = ns0_2;
                    s1 = ns1_2;
                    if let (Some(c2), Some(slot2)) = (mc2, slot_opt) {
                        counts[slot2] = counts[slot2].clone() + c2;
                    }
                }
            }
            if model.ouro_halt.is_some() {
                candidates.push(Tensor::stack(vec![s0, s1], 2));
                let (mixed, stats) = model.mix_exits(candidates, layout);
                (s0, s1) = crate::model::unpack_streams(mixed);
                exits = stats;
            }
        }
        if i >= 2 * model.layers.len() / 3 {
            // For two streams, ||QX||^2 = ||s0 - s1||^2 / 2.
            let diff = (s0.clone() - s1.clone()).square().sum_dim(2);
            let total = (s0.clone().square() + s1.clone().square()).sum_dim(2);
            let energy = floats(diff * 0.5 / (total + 1e-12));
            energies.extend(
                energy
                    .into_iter()
                    .zip(&mask)
                    .filter_map(|(e, &ok)| (ok > 0.0).then_some(e)),
            );
        }
    }
    let is_ortho = model
        .layers
        .first()
        .and_then(|b| b.hc0.as_ref())
        .is_some_and(|hc| hc.ortho);
    mhc.finish(is_ortho, &products, valid, &mut energies, warnings);
    let beta = model
        .backout_beta
        .as_ref()
        .unwrap()
        .val()
        .reshape([1, 1, 1]);
    let mut h = s0 * beta.clone() + s1 * (beta.neg() + 1.0);
    if let (Some(lam), [_, a, b, c, ..]) = (&model.backout_lam, anchors.as_slice()) {
        let w = |i| lam.val().slice(i..i + 1).reshape([1, 1, 1]);
        let rho = (h.clone().powf_scalar(2.0).mean_dim(2) + EPS_F32).sqrt();
        h = h - rho * (a.clone() * w(0) + b.clone() * w(1) + c.clone() * w(2));
    }
    ProbeTrace {
        exits,
        hidden: rms_norm_3d_zc(&model.final_norm, h, model.zero_centered_rms),
        mhc,
        readers,
        counts,
        gates,
    }
}

fn synthetic_probe(cfg: &KoraConfig) -> Vec<u32> {
    // Include both first mentions and repeats with a predictable successor.
    let mut ids = vec![cfg.bos_id];
    let mut state = 4829u32;
    for i in 0..cfg.context.min(128) {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let token = if i % 16 >= 12 {
            ids[i + 1 - 8]
        } else {
            let id = (state as usize % (cfg.vocab - 1).max(1)) as u32;
            id + u32::from(id >= cfg.bos_id)
        };
        ids.push(token);
    }
    ids
}

fn valid_targets(tokens: &[u32], cfg: &KoraConfig) -> Result<usize, String> {
    if tokens.len() < 2 || tokens.len() - 1 > cfg.context {
        return Err(format!(
            "Expected one probe window with 2 to {} tokens including the final target.",
            cfg.context + 1
        ));
    }
    if let Some(bad) = tokens.iter().find(|&&id| id as usize >= cfg.vocab) {
        return Err(format!(
            "Probe token {bad} is outside the input vocabulary."
        ));
    }
    let valid = tokens[1..].iter().filter(|&&id| id != cfg.bos_id).count();
    if valid == 0 {
        return Err("Probe has no valid non-BOS targets.".into());
    }
    Ok(valid)
}

/// Evaluate one window in FP32 without committing routing statistics, applying
/// dropout, or changing the caller's parameters. Model, loads, configuration
/// and RoPE table must correspond to the same architecture and device.
/// Invalid input returns an Alert with no probe measurements.
pub fn audit_model_health(
    model: &KoraModel,
    loads: &KoraLoadStates,
    cfg: &KoraConfig,
    rope: &RopeTable,
    probe_tokens: &[u32],
    device: &Device,
) -> HealthReport {
    let mut report = HealthReport {
        lean_isoparam: cfg.lean_isoparam,
        adaptive_loop: cfg.adaptive_loop,
        adaptive_prior_beta: cfg.adaptive_prior_beta.into(),
        adaptive_prior_tau: cfg.adaptive_prior_tau.into(),
        adaptive_exit_threshold: cfg.adaptive_exit_threshold.into(),
        adaptive_expected_depth: None,
        adaptive_kl_loss: None,
        status: HealthStatus::Ok,
        valid_targets: 0,
        mhc: empty_mhc(),
        sembank: None,
        moe: None,
        engram: None,
        copydoc: None,
        warnings: Vec::new(),
    };
    let valid = match valid_targets(probe_tokens, cfg) {
        Ok(n) => n,
        Err(message) => {
            report.status = HealthStatus::Alert;
            report.warnings.push(message);
            return report;
        }
    };
    report.valid_targets = valid;
    if model.arch_mode() == ArchMode::Dense {
        return report;
    }
    let snapshot;
    let model = if device.is_autodiff() {
        snapshot = model.clone().no_grad();
        &snapshot
    } else {
        model
    };
    let t = probe_tokens.len() - 1;
    let targets = &probe_tokens[1..];
    let layout = DocumentLayout::build(
        &probe_tokens[..t],
        targets,
        1,
        t,
        cfg.bos_id,
        cfg.vocab as u32,
        rope,
        device,
    );
    let warnings = &mut report.warnings;
    let trace = trace_probe(model, loads, &layout, valid, warnings);
    report.adaptive_expected_depth = trace.exits.depth.map(|t| floats(t)[0] as f64);
    report.adaptive_kl_loss = trace.exits.kl.map(|t| floats(t)[0] as f64);
    report.mhc = trace.mhc;
    report.sembank = model
        .bank
        .as_ref()
        .map(|b| sembank_health(b.sem_side, trace.readers, valid, warnings));
    report.moe = moe_health(model, trace.counts, warnings);
    report.engram = engram_health(model, trace.gates, warnings);
    report.copydoc = model
        .pointer
        .as_ref()
        .map(|ptr| copy_health(model, ptr, trace.hidden, targets, &layout, valid, warnings));
    report.status = [
        report.sembank.as_ref().map(|r| r.status),
        report.moe.as_ref().map(|r| r.status),
        report.engram.as_ref().map(|r| r.status),
        report.copydoc.as_ref().map(|r| r.status),
    ]
    .into_iter()
    .flatten()
    .fold(report.mhc.status, HealthStatus::max);
    report
}

/// Load weights and all saved routing buffers. With no supplied tokens, use
/// at most 128 predictions from a deterministic probe independent of Burn RNG.
pub fn audit_kbin_health(
    ckpt_path: &Path,
    cfg: &KoraConfig,
    probe_tokens: Option<&[u32]>,
    device: &Device,
) -> Result<HealthReport, String> {
    let synthetic;
    let tokens = match probe_tokens {
        Some(ids) => ids,
        None => {
            synthetic = synthetic_probe(cfg);
            &synthetic
        }
    };
    valid_targets(tokens, cfg)?;
    let archive = KbinArchive::load(ckpt_path)?;
    let mut model = KoraModel::new(cfg, device);
    let mut loads = KoraLoadStates::new(cfg, device);
    // Fallible implementation behind load_pytorch_weights.
    load_pytorch_weights_strict(&archive, &mut model, &mut loads, device)?;
    drop(archive);
    Ok(audit_model_health(
        &model,
        &loads,
        cfg,
        &RopeTable::new(cfg),
        tokens,
        device,
    ))
}

impl fmt::Display for HealthReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Kora health {:?} ({} valid targets)",
            self.status, self.valid_targets
        )?;
        if self.lean_isoparam {
            writeln!(f, "Lean-A with widened dense and shared FFNs")?;
        }
        if let (Some(depth), Some(kl)) = (self.adaptive_expected_depth, self.adaptive_kl_loss) {
            writeln!(
                f,
                "Ouro mean depth {depth:.4}, KL {kl:.6} nats, threshold {:.4}",
                self.adaptive_exit_threshold
            )?;
        }
        let m = &self.mhc;
        if !m.sublayers.is_empty() {
            writeln!(
                f,
                "mHC2 {:?} | {} writes, max norm {:.6}, direct retention {:.6} prior / {:.6} probe",
                m.status,
                m.sublayers.len(),
                m.max_spectral_norm,
                m.direct_contrast_retention,
                m.probe_contrast_retention
            )?;
            if let Some(energy) = m.median_late_contrast_energy {
                writeln!(f, "  Median late contrast energy {energy:.4e}")?;
            }
        }
        if let Some(bank) = &self.sembank {
            writeln!(
                f,
                "SemBank {:?} | {} x {} cells per head",
                bank.status, bank.side, bank.side
            )?;
            for reader in &bank.readers {
                for head in &reader.heads {
                    let s = &head.weighted;
                    writeln!(
                        f,
                        "  L{} H{} | gate {:.3}, side use {:.1}% / {:.1}%, H(left,right) {:.2}/{:.2} bits, active {:.2}%, top-N {:.2}x uniform",
                        reader.layer,
                        head.head,
                        reader.mean_gate,
                        100.0 * s.left_utilization,
                        100.0 * s.right_utilization,
                        s.joint_entropy_bits,
                        s.max_joint_entropy_bits,
                        100.0 * s.active_joint_cell_fraction,
                        s.diagonal_concentration_ratio
                    )?;
                }
            }
        }
        if let Some(moe) = &self.moe {
            writeln!(f, "MoE {:?}", moe.status)?;
            if let Some((layer, a, b, cos)) = moe.top_clone_pair {
                writeln!(
                    f,
                    "  Strongest pair L{layer} experts {a} and {b} (cosine {cos:.6})"
                )?;
            }
            for l in &moe.layers {
                writeln!(
                    f,
                    "  L{} | load Gini {:.3}, starved {}, max / mean cosine {:.4} / {:.4}",
                    l.layer,
                    l.load_gini,
                    l.starved_experts,
                    l.max_weight_cosine,
                    l.mean_weight_cosine
                )?;
            }
        }
        if let Some(e) = &self.engram {
            writeln!(f, "Engram {:?}", e.status)?;
            for (name, table) in [("bigram", &e.bigram), ("trigram", &e.trigram)] {
                writeln!(
                    f,
                    "  {name} | row RMS min/median/p95/max {:.6}/{:.6}/{:.6}/{:.6}, dead {:.2}%",
                    table.min,
                    table.median,
                    table.p95,
                    table.max,
                    100.0 * table.dead_row_fraction
                )?;
            }
            if let Some(gates) = &e.v3_band_gates {
                for g in gates {
                    writeln!(
                        f,
                        "  L{} | V3 band gates {:.4} / {:.4}",
                        g.layer, g.mean_bigram_gate, g.mean_trigram_skip_gate
                    )?;
                }
            }
        }
        if let Some(p) = &self.copydoc {
            writeln!(
                f,
                "CopyDoc {:?} | guard {:.4}, mean copy {:.4}, mean target mass {:.4}, coverage {:.2}%",
                p.status,
                p.guard_weight,
                p.mean_copy_probability,
                p.mean_target_mass,
                100.0 * p.target_mass_coverage
            )?;
            for (i, h) in p.heads.iter().enumerate() {
                writeln!(
                    f,
                    "  H{i} | temperature {:.4}, beta1/2 {:.4}/{:.4}, Witness trust {:.4}",
                    h.temperature, h.beta1, h.beta2, h.witness_trust
                )?;
            }
        }
        for w in &self.warnings {
            writeln!(f, "  ! {w}")?;
        }
        Ok(())
    }
}

// Centralize escaping and nonfinite handling for every nested report.
trait JsonValue {
    fn json(&self) -> String;
}
impl JsonValue for String {
    fn json(&self) -> String {
        let mut s = String::from("\"");
        for ch in self.chars() {
            match ch {
                '"' => s.push_str("\\\""),
                '\\' => s.push_str("\\\\"),
                '\0'..='\u{1f}' => write!(s, "\\u{:04x}", ch as u32).unwrap(),
                _ => s.push(ch),
            }
        }
        s.push('"');
        s
    }
}
impl JsonValue for HealthStatus {
    fn json(&self) -> String {
        format!("\"{self:?}\"")
    }
}
impl JsonValue for f64 {
    fn json(&self) -> String {
        if self.is_finite() {
            self.to_string()
        } else {
            "null".into()
        }
    }
}
impl JsonValue for bool {
    fn json(&self) -> String {
        self.to_string()
    }
}
impl JsonValue for usize {
    fn json(&self) -> String {
        self.to_string()
    }
}
impl<T: JsonValue> JsonValue for Option<T> {
    fn json(&self) -> String {
        self.as_ref().map_or_else(|| "null".into(), JsonValue::json)
    }
}
impl<T: JsonValue> JsonValue for [T] {
    fn json(&self) -> String {
        format!(
            "[{}]",
            self.iter()
                .map(JsonValue::json)
                .collect::<Vec<_>>()
                .join(",")
        )
    }
}
impl<T: JsonValue> JsonValue for Vec<T> {
    fn json(&self) -> String {
        self.as_slice().json()
    }
}
impl JsonValue for (usize, usize, usize, f64) {
    fn json(&self) -> String {
        format!("[{},{},{},{}]", self.0, self.1, self.2, self.3.json())
    }
}

macro_rules! json_fields {
    ($ty:ident, $($field:ident),+ $(,)?) => {
        impl JsonValue for $ty {
            fn json(&self) -> String {
                // Exhaustive destructuring makes omissions a compile error.
                let Self { $($field),+ } = self;
                let pairs = [$(format!(concat!("\"",stringify!($field),"\":{}"), $field.json())),+];
                format!("{{{}}}",pairs.join(","))
            }
        }
    };
}
json_fields!(
    HealthReport,
    lean_isoparam,
    adaptive_loop,
    adaptive_prior_beta,
    adaptive_prior_tau,
    adaptive_exit_threshold,
    adaptive_expected_depth,
    adaptive_kl_loss,
    status,
    valid_targets,
    mhc,
    sembank,
    moe,
    engram,
    copydoc,
    warnings
);
json_fields!(
    MhcContrastReport,
    sublayers,
    max_spectral_norm,
    direct_contrast_retention,
    probe_contrast_retention,
    median_late_contrast_energy,
    status
);
json_fields!(
    MhcSublayerStats,
    layer,
    sublayer,
    mean_p,
    min_p,
    max_p,
    max_spectral_norm,
    mean_abs_contrast
);
json_fields!(SemBankHealthReport, side, readers, status);
json_fields!(SemReaderHealth, layer, mean_gate, heads);
json_fields!(SemHeadHealth, head, weighted, hard);
json_fields!(
    JointAddressStats,
    left_utilization,
    right_utilization,
    left_entropy_bits,
    right_entropy_bits,
    joint_entropy_bits,
    max_joint_entropy_bits,
    active_joint_cell_fraction,
    top_n_mass_share,
    diagonal_concentration_ratio
);
json_fields!(
    MoeDiversityReport,
    layers,
    max_weight_cosine,
    mean_weight_cosine,
    top_clone_pair,
    status
);
json_fields!(
    MoeLayerHealth,
    layer,
    load_shares,
    load_gini,
    starved_experts,
    max_weight_cosine,
    mean_weight_cosine
);
json_fields!(EngramHealthReport, bigram, trigram, v3_band_gates, status);
json_fields!(
    RowRmsStats,
    min,
    median,
    p95,
    max,
    dead_row_fraction,
    nonfinite_rows
);
json_fields!(
    BandGateBalance,
    layer,
    mean_bigram_gate,
    mean_trigram_skip_gate,
    bigram_share
);
json_fields!(
    CopyDocHealthReport,
    heads,
    guard_weight,
    enabled_fraction,
    mean_copy_probability,
    mean_target_mass,
    target_mass_coverage,
    status
);
json_fields!(
    CopyHeadHealth,
    temperature,
    beta1,
    beta2,
    witness_credit,
    witness_trust
);

impl HealthReport {
    /// RFC 8259 JSON. Missing subsystems and nonfinite numbers encode as null.
    pub fn to_json(&self) -> String {
        self.json()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::{Json, mixture_rows};
    use crate::kbin::save_pytorch_weights;
    use burn::module::Param;
    use std::fs;

    const TOKENS: &[u32] = &[0, 1, 2, 1, 2, 0, 1, 1, 3];

    fn audit(cfg: &KoraConfig, model: &KoraModel, device: &Device) -> HealthReport {
        audit_model_health(
            model,
            &KoraLoadStates::new(cfg, device),
            cfg,
            &RopeTable::new(cfg),
            TOKENS,
            device,
        )
    }

    #[test]
    fn fresh_mini_full_and_vstack_health_audit() {
        let device = Device::flex();
        for vstack in [false, true] {
            let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(vstack);
            let model = KoraModel::new(&cfg, &device);
            let report = audit(&cfg, &model, &device);
            assert_eq!(report.valid_targets, 7);
            assert_eq!(report.mhc.sublayers.len(), 2 * cfg.layers);
            assert_eq!(report.mhc.max_spectral_norm, 1.0);
            let p = 1.0 / (1.0 + (-3.0f64).exp());
            assert!(
                (report.mhc.direct_contrast_retention
                    - (2.0 * p - 1.0).powi((2 * cfg.layers) as i32))
                .abs()
                    < 1e-14
            );
            assert!((0.0..1.0).contains(&report.mhc.probe_contrast_retention));
            let bank = report.sembank.as_ref().unwrap();
            assert_eq!(bank.readers.len(), cfg.readers.len());
            for reader in &bank.readers {
                assert_eq!(reader.heads.len(), cfg.sem_heads);
                assert!((0.0..1.0).contains(&reader.mean_gate));
                for head in &reader.heads {
                    let s = &head.weighted;
                    assert!(
                        s.joint_entropy_bits > 0.0
                            && s.joint_entropy_bits <= s.max_joint_entropy_bits
                    );
                }
            }
            assert_eq!(
                report.moe.as_ref().unwrap().layers.len(),
                cfg.routed_sites().len()
            );
            let e = report.engram.as_ref().unwrap();
            assert!(e.bigram.max >= e.bigram.p95 && e.trigram.median >= e.trigram.min);
            assert_eq!(
                e.v3_band_gates.as_ref().map(Vec::len),
                vstack.then_some(cfg.static_layers.len())
            );
            let copy = report.copydoc.as_ref().unwrap();
            assert_eq!(copy.heads[0].temperature, 1.0);
            assert_eq!(copy.heads[0].beta1, 1.5);
            assert_eq!(copy.heads[1].beta2, 0.25);
            assert_eq!(copy.heads[1].witness_trust, 0.15f32 as f64);
            assert_eq!(copy.guard_weight, -0.35f32 as f64);
            assert_eq!(copy.enabled_fraction, 5.0 / 7.0);
            assert_eq!(copy.target_mass_coverage, 3.0 / 7.0);
            assert!(
                copy.mean_copy_probability > 0.0
                    && copy.mean_copy_probability < copy.enabled_fraction
            );
            let json = report.to_json();
            let parsed = Json::parse(&json).unwrap();
            assert_eq!(
                parsed
                    .field("mhc")
                    .unwrap()
                    .field("sublayers")
                    .unwrap()
                    .array()
                    .unwrap()
                    .len(),
                2 * cfg.layers
            );
            assert!(!json.contains("NaN") && !json.contains("inf"));
            assert!(report.to_string().contains("CopyDoc"));
        }
    }

    #[test]
    fn detects_synthetic_sembank_diagonal_collapse() {
        let n = 64;
        for shift in [0, 5] {
            let mut cells = vec![0.0; n * n];
            for i in 0..n {
                cells[i * n + (i + shift) % n] = 4.0;
            }
            let stats = analyze_joint_addresses(n, &cells);
            assert_eq!(
                (stats.left_utilization, stats.right_utilization),
                (1.0, 1.0)
            );
            assert_eq!(
                (stats.left_entropy_bits, stats.right_entropy_bits),
                (6.0, 6.0)
            );
            assert_eq!(stats.joint_entropy_bits, 6.0);
            assert_eq!(stats.max_joint_entropy_bits, 12.0);
            assert_eq!(stats.active_joint_cell_fraction, 1.0 / 64.0);
            assert_eq!(stats.diagonal_concentration_ratio, 64.0);
            let reader = SemReaderHealth {
                layer: 3,
                mean_gate: 0.4,
                heads: vec![SemHeadHealth {
                    head: 0,
                    weighted: stats.clone(),
                    hard: stats,
                }],
            };
            let mut warnings = Vec::new();
            let report = sembank_health(n, vec![reader], n, &mut warnings);
            assert_eq!(report.status, HealthStatus::Alert);
            assert!(warnings[0].contains("diagonal"));
        }
        let uniform = analyze_joint_addresses(n, &vec![1.0; n * n]);
        assert_eq!(uniform.joint_entropy_bits, 12.0);
        assert_eq!(uniform.diagonal_concentration_ratio, 1.0);
    }

    #[test]
    fn detects_synthetic_moe_expert_clones() {
        let device = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let mut model = KoraModel::new(&cfg, &device);
        let layer = cfg.routed_sites()[1];
        let exp = model.layers[layer].experts.as_mut().unwrap();
        for weights in [&mut exp.up, &mut exp.down] {
            let [_, x, y] = weights.dims();
            let first = weights.val().slice([0..1, 0..x, 0..y]);
            *weights = Param::from_tensor(weights.val().slice_assign([1..2, 0..x, 0..y], first));
        }
        let report = audit(&cfg, &model, &device);
        let moe = report.moe.unwrap();
        assert_eq!(report.status, HealthStatus::Alert);
        assert_eq!(moe.status, HealthStatus::Alert);
        assert!(moe.max_weight_cosine > 0.999);
        let (l, a, b, cos) = moe.top_clone_pair.unwrap();
        assert_eq!((l, a, b), (layer, 0, 1));
        assert_eq!(cos, moe.max_weight_cosine);
        assert!(
            report
                .warnings
                .iter()
                .any(|w| w.contains(&format!("({layer}, 0, 1)")))
        );
    }

    #[test]
    fn dense_and_trunk_omit_optional_subsystems_cleanly() {
        let device = Device::flex();
        for arch in [ArchMode::Dense, ArchMode::Trunk] {
            let cfg = KoraConfig::mini(arch);
            let report = audit(&cfg, &KoraModel::new(&cfg, &device), &device);
            assert_eq!(report.mhc.sublayers.is_empty(), arch == ArchMode::Dense);
            assert!(
                report.sembank.is_none()
                    && report.moe.is_none()
                    && report.engram.is_none()
                    && report.copydoc.is_none()
            );
            let json = Json::parse(&report.to_json()).unwrap();
            for key in ["sembank", "moe", "engram", "copydoc"] {
                assert!(matches!(json.field(key), Ok(Json::Null)));
            }
        }
    }

    #[test]
    fn audit_kbin_health_roundtrip_on_mini_checkpoint() {
        struct Temp(std::path::PathBuf);
        impl Drop for Temp {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp = Temp(
            std::env::temp_dir().join(format!("kora-health-{}-{stamp}.kbin", std::process::id())),
        );
        let device = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        let model = KoraModel::new(&cfg, &device);
        let mut loads = KoraLoadStates::new(&cfg, &device);
        loads.moe[0].bias = Tensor::from_data([0.3f32, 0.1, -0.3, -0.1], &device);
        loads.sem[1].b1 =
            Tensor::from_data([[4.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.0]; 2], &device);
        save_pytorch_weights(&model, &loads, &tmp.0).unwrap();
        let synthetic = synthetic_probe(&cfg);
        for tokens in [Some(TOKENS), None] {
            let expected = audit_model_health(
                &model,
                &loads,
                &cfg,
                &RopeTable::new(&cfg),
                tokens.unwrap_or(&synthetic),
                &device,
            );
            let actual = audit_kbin_health(&tmp.0, &cfg, tokens, &device).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(actual.to_json(), expected.to_json());
        }
        KbinArchive::save(&tmp.0, &[]).unwrap();
        assert!(
            audit_kbin_health(&tmp.0, &cfg, None, &device)
                .unwrap_err()
                .contains("missing tensor")
        );
    }

    #[test]
    fn probe_matches_production_trunk_routing_and_guard() {
        let device = Device::flex();
        for (vstack, side) in [(false, 8), (true, 16)] {
            let mut cfg = KoraConfig::mini(ArchMode::Full).with_vstack(vstack);
            cfg.sem_side = side;
            let model = KoraModel::new(&cfg, &device);
            let mut loads = KoraLoadStates::new(&cfg, &device);
            loads.sem[0].b2 = Tensor::<1, Int>::arange(0..(2 * side) as i64, &device)
                .float()
                .reshape([2, side])
                * 0.5;
            let targets = &TOKENS[1..];
            let t = targets.len();
            let layout = DocumentLayout::build(
                &TOKENS[..t],
                targets,
                1,
                t,
                cfg.bos_id,
                cfg.vocab as u32,
                &RopeTable::new(&cfg),
                &device,
            );
            let ids = token_tensor(&layout.ids_cpu, 1, &device);
            let (h, counts, sem, gates, _) =
                model.forward_features(ids, &layout, &loads, None, 0.0, false, AmpPrecision::F32);
            let trace = trace_probe(&model, &loads, &layout, 7, &mut Vec::new());
            assert_eq!(floats(h.clone()), floats(trace.hidden.clone()));
            for (a, b) in trace.counts.into_iter().zip(counts) {
                assert_eq!(floats(a), floats(b));
            }
            for ((reader, (a, b)), gate) in trace.readers.iter().zip(sem).zip(gates) {
                assert_eq!(reader.mean_gate, gate.into_scalar::<f32>() as f64 / 7.0);
                for (hist, left) in [(a, true), (b, false)] {
                    for (counts, head) in floats(hist).chunks_exact(side).zip(&reader.heads) {
                        let weights: Vec<f64> = counts.iter().map(|&x| x as f64).collect();
                        let actual = if left {
                            head.hard.left_entropy_bits
                        } else {
                            head.hard.right_entropy_bits
                        };
                        assert_eq!(actual, entropy(&weights, 28.0));
                    }
                }
            }
            let cols: Vec<_> = (0..t).filter(|&i| targets[i] != cfg.bos_id).collect();
            let (_, lambda) = mixture_rows(&model, h, &layout, &cols, AmpPrecision::F32);
            let copy = copy_health(
                &model,
                model.pointer.as_ref().unwrap(),
                trace.hidden,
                targets,
                &layout,
                7,
                &mut Vec::new(),
            );
            assert!(
                (lambda.mean().into_scalar::<f32>() as f64 - copy.mean_copy_probability).abs()
                    < 1e-6
            );
        }
    }

    #[test]
    fn probe_matches_production_trunk_on_v45_and_lean_loop2() {
        let device = Device::flex();
        let targets = &TOKENS[1..];
        let t = targets.len();
        for (no_sembank, adaptive) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut cfg = KoraConfig::mini(ArchMode::Full)
                .with_vstack(true)
                .with_deltanet_kda(true)
                .with_shared_global_kv(true)
                .with_zero_centered_rms(true)
                .with_loop_passes(2);
            if no_sembank {
                cfg = cfg.with_no_sembank(true).with_lean_isoparam(adaptive);
            }
            cfg = cfg.with_adaptive_loop(adaptive);
            let model = KoraModel::new(&cfg, &device);
            let loads = KoraLoadStates::new(&cfg, &device);
            let layout = DocumentLayout::build(
                &TOKENS[..t],
                targets,
                1,
                t,
                cfg.bos_id,
                cfg.vocab as u32,
                &RopeTable::new(&cfg),
                &device,
            );
            let ids = token_tensor(&layout.ids_cpu, 1, &device);
            let (h, counts, _, _, _) =
                model.forward_features(ids, &layout, &loads, None, 0.0, false, AmpPrecision::F32);
            let trace = trace_probe(&model, &loads, &layout, 7, &mut Vec::new());
            if adaptive {
                let report = audit(&cfg, &model, &device);
                assert_eq!(report.adaptive_expected_depth, Some(1.5));
                assert!(report.adaptive_kl_loss.unwrap().abs() < 1e-6);
                assert_eq!(report.lean_isoparam, no_sembank);
            }
            assert_eq!(
                floats(h),
                floats(trace.hidden),
                "v4.5 trace_probe hidden mismatch (no_sembank={no_sembank})"
            );
            assert_eq!(trace.counts.len(), counts.len());
            for (a, b) in trace.counts.into_iter().zip(counts) {
                assert_eq!(
                    floats(a),
                    floats(b),
                    "v4.5 trace_probe MoE counts mismatch (no_sembank={no_sembank})"
                );
            }
            // Mini L=5 Loop2 executes 5 primary + 3 loop = 8 blocks = 16 mHC2 sublayer writes.
            assert_eq!(trace.mhc.sublayers.len(), 16);
        }
    }

    #[test]
    fn zero_streams_have_prior_transport_but_no_contrast() {
        let device = Device::flex().autodiff();
        let cfg = KoraConfig::mini(ArchMode::Trunk);
        let mut model = KoraModel::new(&cfg, &device);
        model.emb = Param::from_tensor(Tensor::zeros([cfg.vocab, cfg.d], &device).require_grad());
        let report = audit(&cfg, &model, &device);
        assert!(model.emb.val().is_tracked());
        assert_eq!(report.mhc.status, HealthStatus::Warn);
        assert_eq!(report.mhc.median_late_contrast_energy, Some(0.0));
        assert!(
            (report.mhc.probe_contrast_retention - report.mhc.direct_contrast_retention).abs()
                < 1e-6
        );
    }

    #[test]
    fn forced_router_and_closed_band_are_visible_in_probe_means() {
        let device = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        let mut model = KoraModel::new(&cfg, &device);
        let mut loads = KoraLoadStates::new(&cfg, &device);
        loads.moe[0].bias = Tensor::from_data([6.0f32, 6.0, -6.0, -6.0], &device);
        let v3 = model.memory.as_mut().unwrap().v3.as_mut().unwrap();
        v3.band_gates[0].bias = Some(Param::from_tensor(Tensor::from_data(
            [30.0f32, -30.0],
            &device,
        )));
        let report = audit_model_health(
            &model,
            &loads,
            &cfg,
            &RopeTable::new(&cfg),
            &synthetic_probe(&cfg),
            &device,
        );
        let layer = &report.moe.unwrap().layers[0];
        assert_eq!(layer.load_shares, [0.5, 0.5, 0.0, 0.0]);
        assert_eq!(layer.load_gini, 0.5);
        assert_eq!(layer.starved_experts, 2);
        let engram = report.engram.unwrap();
        assert_eq!(engram.status, HealthStatus::Warn);
        assert!(engram.v3_band_gates.unwrap()[0].bigram_share > 0.999);
    }

    #[test]
    fn helpers_measure_concatenated_weights_gini_and_dead_rows() {
        assert_eq!(gini_coefficient(&[1.0; 4]), 0.0);
        assert_eq!(gini_coefficient(&[0.0, 4.0, 0.0, 0.0]), 0.75);
        let cosines = pairwise_expert_cosines(&[3.0, 3.0], &[4.0, -4.0], 2);
        assert_eq!(cosines, [(0, 1, -7.0 / 25.0)]);
        let table = Tensor::from_data(
            [[0.0f32, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
            &Device::flex(),
        );
        let stats = row_stats(table);
        assert_eq!(stats.dead_row_fraction, 0.25);
        assert_eq!(stats.median, 1.5);
        assert!((stats.p95 - 2.85).abs() < 1e-12);
    }

    #[test]
    fn invalid_probe_is_explicit_and_json_handles_nonfinite_values_and_controls() {
        let device = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&cfg, &device);
        let loads = KoraLoadStates::new(&cfg, &device);
        for tokens in [&[][..], &[0, 0], &[1, u32::MAX]] {
            let mut report =
                audit_model_health(&model, &loads, &cfg, &RopeTable::new(&cfg), tokens, &device);
            assert_eq!(report.status, HealthStatus::Alert);
            report.mhc.max_spectral_norm = f64::INFINITY;
            report.mhc.probe_contrast_retention = f64::NAN;
            let message = "quote\" slash\\ \n\r\t\0\u{1f}";
            report.warnings.push(message.into());
            let parsed = Json::parse(&report.to_json()).unwrap();
            let mhc = parsed.field("mhc").unwrap();
            assert!(matches!(mhc.field("max_spectral_norm"), Ok(Json::Null)));
            assert!(matches!(
                mhc.field("probe_contrast_retention"),
                Ok(Json::Null)
            ));
            assert_eq!(
                parsed
                    .field("warnings")
                    .unwrap()
                    .array()
                    .unwrap()
                    .last()
                    .unwrap()
                    .string()
                    .unwrap(),
                message
            );
        }
    }
}
