//! Exact Kora v3.0 memory subsystems: SkipHashEngram (N2) and zero-host-sync SharedSemBank (LatinXOR).

use burn::module::{Initializer, Module, Param};
use burn::nn::RmsNorm;
use burn::tensor::activation::{sigmoid, softmax};
use burn::tensor::{Device, Distribution, IndexingUpdateOp, Int, Tensor, TensorData};

use crate::config::{AmpPrecision, KoraConfig};
use crate::layers::{AmpLinear, DocumentLayout, gather_embed_2d, init_rms_norm, rms_norm_3d_zc};

/// Exact salted n-gram hash constants from `model_510m.py`.
const HASHES: [[(i64, i64, i64); 4]; 2] = [
    [
        (7639, 1_000_003, 2_000_000_011),
        (29717, 1_000_033, 2_000_000_033),
        (53411, 1_000_037, 2_000_000_063),
        (79193, 1_000_039, 2_000_000_087),
    ],
    [
        (9157, 1_000_003, 2_000_000_089),
        (41611, 1_000_033, 2_000_000_099),
        (67801, 1_000_037, 2_000_000_137),
        (95203, 1_000_081, 2_000_000_141),
    ],
];

const MOD_PRIME: i64 = 2_147_483_647;

// Burn preserves the gradient requirement of a leaf on detach. Disable it
// before any reduction to keep the scale branch out of the backward graph.
fn scale_square<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    x.detach().set_require_grad(false).powf_scalar(2.0)
}

fn stream_rms(stream: &Tensor<3>) -> Tensor<3> {
    (scale_square(stream.clone()).mean_dim(2) + 1e-5).sqrt()
}

fn output_rms(weight: &Param<Tensor<2>>) -> Tensor<1> {
    (scale_square(weight.val()).sum() / weight.dims()[1] as f32 + 1e-6).sqrt()
}

#[inline]
fn hash_ngram(tokens: &[i64], modulus: i64, salt: i64, mult: i64, mix: i64) -> i32 {
    let mut h = tokens[0] ^ salt;
    for (idx, &tok) in tokens[1..].iter().enumerate() {
        let j = (idx + 1) as i64;
        h = (h * mult + tok + 9176 * j).rem_euclid(MOD_PRIME);
    }
    h = ((h ^ (h >> 16)) * mix).rem_euclid(MOD_PRIME);
    ((h ^ (h >> 13)).rem_euclid(modulus)) as i32
}

/// Optional V3_DualBandEngram parameters (band-decoupled stream-RMS gate).
#[derive(Module, Debug)]
pub struct V3EngramParams {
    pub band_gates: Vec<AmpLinear>, // each [d -> 2] with bias=[-1.5, -2.5]
    pub gate_m: Param<Tensor<2>>,   // [n_sites, 2*mem]
    pub stream_scale: Param<Tensor<2>>, // [n_sites, 2]
}

/// Exact Kora `SkipHashEngram` (N2): 2 physical tables × 4 salted slices.
/// When `v3` is enabled: `5×bi + 2×tri + 1×skip2` + band-decoupled stream-RMS write (`V3_DualBandEngram`).
#[derive(Module, Debug)]
pub struct SkipHashEngram {
    pub table0: Param<Tensor<2>>, // [4 * bi, mem / 4]
    pub table1: Param<Tensor<2>>, // [4 * tri, mem / 4]
    pub gates: Vec<AmpLinear>,    // each [d + 2*mem -> 1] with bias
    pub outs: Vec<AmpLinear>,     // each [2*mem -> d] without bias
    pub v3: Option<V3EngramParams>,
    pub bi: usize,
    pub tri: usize,
    pub mem: usize,
    pub dropout: f32,
}

impl SkipHashEngram {
    pub fn new(cfg: &KoraConfig, device: &Device) -> Self {
        let slice_w = cfg.mem / 4;
        let table0 = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        }
        .init([4 * cfg.bi, slice_w], device);
        let table1 = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        }
        .init([4 * cfg.tri, slice_w], device);

        let n_sites = cfg.static_layers.len();
        let gates = (0..if cfg.vstack { 0 } else { n_sites })
            .map(|_| {
                let mut gate = AmpLinear::new_uniform(cfg.d + 2 * cfg.mem, 1, false, device);
                gate.bias = Some(Initializer::Constant { value: -2.0 }.init([1], device));
                gate
            })
            .collect();
        let outs = (0..n_sites)
            .map(|_| AmpLinear::new_uniform(2 * cfg.mem, cfg.d, false, device))
            .collect();

        let v3 = cfg.vstack.then(|| {
            let mut band_gates = Vec::with_capacity(n_sites);
            for _ in 0..n_sites {
                let mut g = AmpLinear::new_uniform(cfg.d, 2, false, device);
                let b_raw =
                    Tensor::<1>::from_data(TensorData::new(vec![-1.5f32, -2.5], [2]), device);
                let b_t = if device.is_autodiff() {
                    b_raw.require_grad()
                } else {
                    b_raw
                };
                g.bias = Some(Param::from_tensor(b_t));
                band_gates.push(g);
            }
            let gate_m = Initializer::Normal {
                mean: 0.0,
                std: 0.01,
            }
            .init([n_sites, 2 * cfg.mem], device);
            let mut ss_vals = Vec::with_capacity(n_sites * 2);
            for s in 0..n_sites {
                if s == 0 {
                    ss_vals.extend_from_slice(&[-0.70f32, -1.39]);
                } else {
                    ss_vals.extend_from_slice(&[-1.61f32, -2.20]);
                }
            }
            let ss_raw = Tensor::<2>::from_data(TensorData::new(ss_vals, [n_sites, 2]), device);
            let ss_t = if device.is_autodiff() {
                ss_raw.require_grad()
            } else {
                ss_raw
            };
            V3EngramParams {
                band_gates,
                gate_m,
                stream_scale: Param::from_tensor(ss_t),
            }
        });

        Self {
            table0,
            table1,
            gates,
            outs,
            v3,
            bi: cfg.bi,
            tri: cfg.tri,
            mem: cfg.mem,
            dropout: cfg.dropout,
        }
    }

    /// Lookup hashed n-gram memory features `[B, T, 2*mem]`.
    pub fn lookup(&self, layout: &DocumentLayout, training: bool, device: &Device) -> Tensor<3> {
        let b = layout.batch;
        let t = layout.seq_len;
        let n = b * t;
        let slice_w = self.mem / 4;

        let (t_id0, t_id1) = if crate::kernels::is_cube_device(device)
            && n >= 16
            && layout.rel_cpu.first() == Some(&0)
            && layout.ids_cpu.len() == n
            && layout
                .prev_cpu
                .first()
                .is_some_and(|&m| m <= i32::MAX as u32)
        {
            let ids_i32: Vec<i32> = layout.ids_cpu.iter().map(|&x| x as i32).collect();
            let t_ids = Tensor::<1, Int>::from_data(TensorData::new(ids_i32, [n]), device);
            crate::kernels_sem::engram_hash_cube(
                t_ids,
                layout.rel_i32.clone(),
                layout.prev_cpu[0],
                self.bi,
                self.tri,
                self.v3.is_some(),
            )
        } else {
            let mut id0 = Vec::with_capacity(n * 4);
            let mut id1 = Vec::with_capacity(n * 4);
            let bi = self.bi as i64;
            let tri = self.tri as i64;

            for pos in 0..n {
                let a = layout.prev2_cpu[pos] as i64;
                let prev = layout.prev_cpu[pos] as i64;
                let x = layout.ids_cpu[pos] as i64;

                for (j, &(salt, mult, mix)) in HASHES[0].iter().enumerate() {
                    let h = if self.v3.is_some() {
                        // V3: all 4 heads in table0 are bigrams
                        hash_ngram(&[prev, x], bi, salt, mult, mix)
                    } else if j == 3 {
                        hash_ngram(&[a, x], bi, salt, mult, mix)
                    } else {
                        hash_ngram(&[prev, x], bi, salt, mult, mix)
                    };
                    id0.push(h + (j as i32) * (self.bi as i32));
                }
                for (j, &(salt, mult, mix)) in HASHES[1].iter().enumerate() {
                    let h = if self.v3.is_some() && j == 0 {
                        // V3: 5th bigram lives in table1 slot 0; slots 1-2 trigram, slot 3 skip2
                        hash_ngram(&[prev, x], tri, salt, mult, mix)
                    } else if j == 3 {
                        hash_ngram(&[a, x], tri, salt, mult, mix)
                    } else {
                        hash_ngram(&[a, prev, x], tri, salt, mult, mix)
                    };
                    id1.push(h + (j as i32) * (self.tri as i32));
                }
            }

            (
                Tensor::<2, Int>::from_data(TensorData::new(id0, [n, 4]), device),
                Tensor::<2, Int>::from_data(TensorData::new(id1, [n, 4]), device),
            )
        };

        let f0 = gather_embed_2d(self.table0.val(), t_id0).reshape([b, t, 4 * slice_w]);
        let f1 = gather_embed_2d(self.table1.val(), t_id1).reshape([b, t, 4 * slice_w]);
        let mut out = Tensor::cat(vec![f0, f1], 2);
        if training && self.dropout > 0.0 {
            let keep = Tensor::<3>::random([b, 1, 1], Distribution::Uniform(0.0, 1.0), device)
                .greater_equal_elem(self.dropout)
                .float();
            out = out * keep;
        }
        out
    }

    pub fn inject(
        &self,
        h: Tensor<3>,
        memory: &Tensor<3>,
        site: usize,
        amp: impl Into<AmpPrecision>,
    ) -> Tensor<3> {
        let gate_in = Tensor::cat(vec![h.clone(), memory.clone()], 2);
        let gate = sigmoid(self.gates[site].forward_3d(gate_in, AmpPrecision::F32));
        let delta = self.outs[site].forward_3d(memory.clone(), amp);
        h + gate * delta
    }

    /// Detached V3 table scale shared by all injection sites in one forward pass.
    pub fn v3_table_rms(&self) -> Option<Tensor<1>> {
        self.v3.as_ref()?;
        let r0 = (scale_square(self.table0.val()).mean() + 1e-8).sqrt();
        let r1 = (scale_square(self.table1.val()).mean() + 1e-8).sqrt();
        Some((r0 + r1) * 0.5)
    }

    /// V3_DualBandEngram stream-RMS write directly onto `(s0, s1)`.
    pub fn inject_streams_v3(
        &self,
        s0: Tensor<3>,
        s1: Tensor<3>,
        h: &Tensor<3>,
        memory: &Tensor<3>,
        site: usize,
        amp: impl Into<AmpPrecision>,
    ) -> (Tensor<3>, Tensor<3>) {
        let rho_tab = self.v3_table_rms().expect("v3 params");
        self.inject_streams_v3_cached_amp(s0, s1, h, memory, site, rho_tab, amp)
    }

    pub(crate) fn inject_streams_v3_cached(
        &self,
        s0: Tensor<3>,
        s1: Tensor<3>,
        h: &Tensor<3>,
        memory: &Tensor<3>,
        site: usize,
        rho_tab: Tensor<1>,
    ) -> (Tensor<3>, Tensor<3>) {
        self.inject_streams_v3_cached_amp(s0, s1, h, memory, site, rho_tab, AmpPrecision::F32)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn inject_streams_v3_cached_amp(
        &self,
        s0: Tensor<3>,
        s1: Tensor<3>,
        h: &Tensor<3>,
        memory: &Tensor<3>,
        site: usize,
        rho_tab: Tensor<1>,
        amp: impl Into<AmpPrecision>,
    ) -> (Tensor<3>, Tensor<3>) {
        let v3 = self.v3.as_ref().expect("v3 params");
        let [b, t, m2] = memory.dims();
        let z_h = crate::layers::rms_norm_unit_3d(h.clone());

        let m_tilde = memory.clone() / rho_tab.clone().reshape([1, 1, 1]);
        let split = 5 * (self.mem / 4);
        let mt_a = m_tilde.clone().slice([0..b, 0..t, 0..split]);
        let mt_b = m_tilde.slice([0..b, 0..t, split..m2]);

        let gm_row = v3.gate_m.val().slice([site..(site + 1), 0..m2]);
        let gm_a = gm_row
            .clone()
            .slice([0..1, 0..split])
            .reshape([1, 1, split]);
        let gm_b = gm_row.slice([0..1, split..m2]).reshape([1, 1, m2 - split]);

        let term_a = (mt_a.clone() * gm_a).sum_dim(2); // [B, T, 1]
        let term_b = (mt_b.clone() * gm_b).sum_dim(2); // [B, T, 1]
        let logits = v3.band_gates[site].forward_3d(z_h, AmpPrecision::F32)
            + Tensor::cat(vec![term_a, term_b], 2);
        let gates = sigmoid(logits); // [B, T, 2]
        let g_bi = gates.clone().slice([0..b, 0..t, 0..1]);
        let g_tri = gates.slice([0..b, 0..t, 1..2]);

        let amp = amp.into();
        let rho_out = output_rms(&self.outs[site].weight);
        // `outs[site]` has no bias, so projecting `m_tilde * gate` and dividing by `rho_out` is
        // algebraically identical to projecting `memory * gate` and dividing by `rho_out * rho_tab`
        // while keeping operands O(1) for F16/BF16 Tensor Core matmul safety.
        let scaled_y = if amp != AmpPrecision::F32 {
            let mt_gated = Tensor::cat(vec![mt_a * g_bi, mt_b * g_tri], 2);
            let y = self.outs[site].forward_3d(mt_gated, amp);
            y / rho_out.reshape([1, 1, 1])
        } else {
            let m_a = memory.clone().slice([0..b, 0..t, 0..split]);
            let m_b = memory.clone().slice([0..b, 0..t, split..m2]);
            let m_gated = Tensor::cat(vec![m_a * g_bi, m_b * g_tri], 2);
            let y = self.outs[site].forward_3d(m_gated, AmpPrecision::F32);
            y / (rho_out * rho_tab).reshape([1, 1, 1])
        };

        let sig0 = stream_rms(&s0);
        let sig1 = stream_rms(&s1);
        let alpha = sigmoid(v3.stream_scale.val().slice([site..(site + 1), 0..2])) * 0.60; // [1, 2]
        let a0 = alpha.clone().slice([0..1, 0..1]).reshape([1, 1, 1]);
        let a1 = alpha.slice([0..1, 1..2]).reshape([1, 1, 1]);
        (s0 + a0 * sig0 * scaled_y.clone(), s1 + a1 * sig1 * scaled_y)
    }
}

/// Shared LatinXOR product-key semantic memory bank (`k1`, `k2`, `u`, `values`).
#[derive(Module, Debug)]
pub struct SharedSemBank {
    pub k1: Param<Tensor<3>>,     // [H, N, K]
    pub k2: Param<Tensor<3>>,     // [H, N, K]
    pub u: Param<Tensor<3>>,      // [H, N, 16]
    pub values: Param<Tensor<2>>, // [H * N * N, V]
    pub sem_heads: usize,
    pub sem_side: usize,
    pub sem_key: usize,
    pub sem_value: usize,
}

/// Differentiable key tensors scoped to one forward pass.
pub struct NormalizedSemBank {
    pub k1_n: Tensor<3>,
    pub k2_n: Tensor<3>,
    pub u_n: Tensor<3>,
}

impl SharedSemBank {
    pub fn normalize_keys(&self) -> NormalizedSemBank {
        NormalizedSemBank {
            k1_n: l2_normalize_last_3d(self.k1.val(), 1e-12),
            k2_n: l2_normalize_last_3d(self.k2.val(), 1e-12),
            u_n: l2_normalize_last_3d(self.u.val(), 1e-12),
        }
    }

    pub fn new(cfg: &KoraConfig, device: &Device) -> Self {
        let h = cfg.sem_heads;
        let n = cfg.sem_side;
        let k = cfg.sem_key;
        let v = cfg.sem_value;
        Self {
            k1: Initializer::Normal {
                mean: 0.0,
                std: 1.0 / (k as f64).sqrt(),
            }
            .init([h, n, k], device),
            k2: Initializer::Normal {
                mean: 0.0,
                std: 1.0 / (k as f64).sqrt(),
            }
            .init([h, n, k], device),
            u: Initializer::Normal {
                mean: 0.0,
                std: 0.25,
            }
            .init([h, n, 16], device),
            values: Initializer::Normal {
                mean: 0.0,
                std: 0.02,
            }
            .init([h * n * n, v], device),
            sem_heads: h,
            sem_side: n,
            sem_key: k,
            sem_value: v,
        }
    }
}

/// On-device non-trainable load-balancing bias, EMA and per-head offsets.
/// Keeps the entire LatinXOR selection & `commit_load` 100% on GPU with zero host syncs.
#[derive(Debug)]
pub struct SemLoadState {
    pub b1: Tensor<2>,            // [H, N]
    pub b2: Tensor<2>,            // [H, N]
    pub ema1: Tensor<2>,          // [H, N]
    pub ema2: Tensor<2>,          // [H, N]
    pub b2d: Option<Tensor<3>>,   // [H, N, N] opt-in Paper 02 2D joint-address bias
    pub ema2d: Option<Tensor<3>>, // [H, N, N] opt-in Paper 02 2D joint-address visit EMA
    pending_c2d: Option<std::sync::Mutex<Option<Tensor<3>>>>,
    pub head_val_off: Tensor<3, Int>, // [H, 1, 1] = h * N * N
    pub head_bin_off: Tensor<3, Int>, // [H, 1, 1] = h * N
    pub heads: usize,
    pub side: usize,
}

impl Clone for SemLoadState {
    fn clone(&self) -> Self {
        Self {
            b1: self.b1.clone(),
            b2: self.b2.clone(),
            ema1: self.ema1.clone(),
            ema2: self.ema2.clone(),
            b2d: self.b2d.clone(),
            ema2d: self.ema2d.clone(),
            // Clones (validation, eval, remat plain forward, TriSWA) start with an empty
            // accumulator so they never leak counts back into training load state.
            pending_c2d: self.b2d.is_some().then(|| std::sync::Mutex::new(None)),
            head_val_off: self.head_val_off.clone(),
            head_bin_off: self.head_bin_off.clone(),
            heads: self.heads,
            side: self.side,
        }
    }
}

impl SemLoadState {
    pub fn new(heads: usize, side: usize, device: &Device) -> Self {
        let val_off: Vec<i32> = (0..heads).map(|h| (h * side * side) as i32).collect();
        let bin_off: Vec<i32> = (0..heads).map(|h| (h * side) as i32).collect();

        Self {
            b1: Tensor::<2>::zeros([heads, side], device),
            b2: Tensor::<2>::zeros([heads, side], device),
            ema1: Tensor::<2>::zeros([heads, side], device),
            ema2: Tensor::<2>::zeros([heads, side], device),
            b2d: None,
            ema2d: None,
            pending_c2d: None,
            head_val_off: Tensor::<3, Int>::from_data(
                TensorData::new(val_off, [heads, 1, 1]),
                device,
            ),
            head_bin_off: Tensor::<3, Int>::from_data(
                TensorData::new(bin_off, [heads, 1, 1]),
                device,
            ),
            heads,
            side,
        }
    }

    /// Enable opt-in Paper 02 2D joint-address anti-collapse balancing (`[H, N, N]` bias + EMA).
    pub fn enable_2d_balance(&mut self, device: &Device) {
        if self.b2d.is_none() {
            self.b2d = Some(Tensor::<3>::zeros(
                [self.heads, self.side, self.side],
                device,
            ));
            self.ema2d = Some(Tensor::<3>::zeros(
                [self.heads, self.side, self.side],
                device,
            ));
            self.pending_c2d = Some(std::sync::Mutex::new(None));
        }
    }

    /// Accumulate detached `[H, N, N]` 2D joint-cell visit counts for the next `commit_usage`.
    pub(crate) fn record_2d_counts(&self, counts_2d: Tensor<3>) {
        let Some(ref slot) = self.pending_c2d else {
            return;
        };
        let Some(ref ema2d) = self.ema2d else {
            return;
        };
        if counts_2d.device().is_autodiff() != ema2d.device().is_autodiff() {
            return;
        }
        let c = counts_2d.detach();
        if let Ok(mut guard) = slot.lock() {
            *guard = Some(match guard.take() {
                Some(acc) => (acc + c).detach(),
                None => c,
            });
        }
    }

    /// Drain any pending `[H, N, N]` 2D joint-cell counts accumulated since the last commit.
    pub(crate) fn take_pending_2d_counts(&mut self) -> Option<Tensor<3>> {
        let slot = self.pending_c2d.as_mut()?;
        slot.get_mut().ok().and_then(Option::take)
    }
}

pub struct SemReadOutput {
    /// Updated hidden state for the base reader, unchanged input for V2.
    pub h: Tensor<3>,
    /// V2 projects once, then scales this write independently for each stream.
    pub scaled_y: Option<Tensor<3>>,
    pub counts_i: Tensor<2>,          // [H, N] on-device
    pub counts_j: Tensor<2>,          // [H, N] on-device
    pub counts_2d: Option<Tensor<3>>, // [H, N, N] on-device when Paper 02 2D balance is enabled
    pub gate_valid_sum: Tensor<1>,    // [1] on-device
    pub sig_query: Option<Tensor<3>>, // [2*H, M, K] detached-input query for E2 AdaSemReg
}

/// Optional V2_StreamMatchedSem parameters (per-head RMSNorm(v), sharpness gate, stream-RMS write).
#[derive(Module, Debug)]
pub struct V2SemParams {
    pub read_w: Param<Tensor<2>>,       // [H, V]
    pub gate_ctx: AmpLinear,            // [d -> H]
    pub gate_r: Param<Tensor<2>>,       // [H, V]
    pub w_sharp: Param<Tensor<1>>,      // [H]
    pub gate_b: Param<Tensor<1>>,       // [H]
    pub stream_scale: Param<Tensor<1>>, // [2]
}

impl V2SemParams {
    pub fn write_streams(
        &self,
        s0: Tensor<3>,
        s1: Tensor<3>,
        scaled_y: Tensor<3>,
    ) -> (Tensor<3>, Tensor<3>) {
        let alpha = sigmoid(self.stream_scale.val()) * 0.35;
        let write = |stream: Tensor<3>, i: usize| {
            let sigma = stream_rms(&stream);
            let a = alpha.clone().slice(i..i + 1).reshape([1, 1, 1]);
            stream + a * sigma * scaled_y.clone()
        };
        (write(s0, 0), write(s1, 1))
    }
}

/// V2 replaces these parameters entirely. Older KBINs can contain extra loader-only entries.
#[derive(Module, Debug)]
pub struct BaseSemantic {
    pub read: RmsNorm,
    pub gate: AmpLinear,
}

fn shortlist(x: Tensor<3>, k: usize) -> (Tensor<3>, Tensor<3, Int>) {
    let [sh, m, width] = x.dims();
    if k >= width {
        let dev = x.device();
        let ids = Tensor::<1, Int>::arange(0..width as i64, &dev)
            .reshape([1, 1, width])
            .repeat_dim(0, sh)
            .repeat_dim(1, m);
        return (x, ids);
    }
    let ids = x.clone().argtopk(k, 2);
    (x.gather(2, ids.clone()), ids)
}

/// Exact Kora `Semantic` LatinXOR product-key reader (100% on-device, zero host syncs).
#[derive(Module, Debug)]
pub struct SemanticReader {
    pub pre: RmsNorm,
    pub query: AmpLinear,          // [d -> 2*H*K]
    pub log_tau: Param<Tensor<1>>, // [H]
    pub base: Option<BaseSemantic>,
    pub out: AmpLinear, // [H*V -> d]
    pub v2: Option<V2SemParams>,
    pub sem_heads: usize,
    pub sem_side: usize,
    pub sem_key: usize,
    pub sem_value: usize,
    pub sem_lambda: f32,
    pub zero_centered_rms: bool,
}

// Keep the standard KORA2 exporter's read-only field access for non-V2 models.
impl std::ops::Deref for SemanticReader {
    type Target = BaseSemantic;

    fn deref(&self) -> &Self::Target {
        self.base
            .as_ref()
            .expect("V2 replaces the base semantic read and gate")
    }
}

fn l2_normalize_last_3d(x: Tensor<3>, eps: f32) -> Tensor<3> {
    // F.normalize divides by max(norm, eps). Clamp before sqrt to keep
    // the backward pass finite for zero vectors.
    let norm = x.clone().square().sum_dim(2).clamp_min(eps * eps).sqrt();
    x / norm
}

impl SemanticReader {
    // Normalize the query pair together, as in Semantic.spheres. The two
    // slices share the reduction and keep their original head-major order.
    fn spheres(&self, z: Tensor<2>) -> (Tensor<3>, Tensor<3>) {
        let m = z.dims()[0];
        let sh = self.sem_heads;
        let sk = self.sem_key;
        let raw = self
            .query
            .forward_2d(z, AmpPrecision::F32)
            .reshape([m, sh * 2, sk]);
        let normalized = l2_normalize_last_3d(raw, 1e-8)
            .reshape([m, sh, 2, sk])
            .swap_dims(0, 1);
        let sphere = |i| {
            normalized
                .clone()
                .slice([0..sh, 0..m, i..i + 1, 0..sk])
                .squeeze_dim::<3>(2)
        };
        (sphere(0), sphere(1))
    }

    pub fn new(cfg: &KoraConfig, device: &Device) -> Self {
        let h = cfg.sem_heads;
        let k = cfg.sem_key;
        let v = cfg.sem_value;
        let std_out = 0.02 / ((2 * cfg.layers) as f64).sqrt();
        let v2 = cfg.vstack.then(|| {
            let ss_raw =
                Tensor::<1>::from_data(TensorData::new(vec![-1.73f32, -2.20], [2]), device);
            let ss_t = if device.is_autodiff() {
                ss_raw.require_grad()
            } else {
                ss_raw
            };
            V2SemParams {
                read_w: Initializer::Ones.init([h, v], device),
                gate_ctx: AmpLinear::new(cfg.d, h, 0.01, false, device),
                gate_r: Initializer::Normal {
                    mean: 0.0,
                    std: 0.01,
                }
                .init([h, v], device),
                w_sharp: Initializer::Constant { value: 0.25 }.init([h], device),
                gate_b: Initializer::Constant { value: -1.0 }.init([h], device),
                stream_scale: Param::from_tensor(ss_t),
            }
        });
        Self {
            pre: init_rms_norm(cfg.d, cfg.zero_centered_rms, device),
            query: AmpLinear::new_uniform(cfg.d, 2 * h * k, false, device),
            log_tau: Initializer::Constant { value: 8.0f64.ln() }.init([h], device),
            base: (!cfg.vstack).then(|| BaseSemantic {
                read: init_rms_norm(h * v, cfg.zero_centered_rms, device),
                gate: AmpLinear::new_with_bias_val(cfg.d + h * v, 1, 0.01, -0.3, device),
            }),
            out: AmpLinear::new(h * v, cfg.d, std_out, false, device),
            v2,
            sem_heads: h,
            sem_side: cfg.sem_side,
            sem_key: k,
            sem_value: v,
            sem_lambda: cfg.sem_lambda,
            zero_centered_rms: cfg.zero_centered_rms,
        }
    }

    /// Exact 4-key LatinXOR lookup executed 100% on-device with zero GPU->CPU synchronizations.
    pub fn forward(
        &self,
        h_in: Tensor<3>,
        bank: &SharedSemBank,
        load: &SemLoadState,
        layout: &DocumentLayout,
        collect_sig: bool,
        amp: impl Into<AmpPrecision>,
    ) -> SemReadOutput {
        self.forward_with_normalized_keys(
            h_in,
            bank,
            &bank.normalize_keys(),
            load,
            layout,
            collect_sig,
            amp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_normalized_keys(
        &self,
        h_in: Tensor<3>,
        bank: &SharedSemBank,
        keys: &NormalizedSemBank,
        load: &SemLoadState,
        layout: &DocumentLayout,
        collect_sig: bool,
        amp: impl Into<AmpPrecision>,
    ) -> SemReadOutput {
        let [b, t, d] = h_in.dims();
        let m = b * t;
        let sh = self.sem_heads;
        let n = self.sem_side;
        let sv = self.sem_value;
        let dev = h_in.device();
        let amp = amp.into();
        let b2d_opt = load.b2d.as_ref().map(|b2d| {
            if !dev.is_autodiff() && b2d.device().is_autodiff() {
                b2d.clone().without_autodiff()
            } else {
                b2d.clone()
            }
        });

        let z = rms_norm_3d_zc(&self.pre, h_in.clone(), self.zero_centered_rms); // [B, T, d]
        let z_flat = z.clone().reshape([m, d]);

        // Query spheres (a, b): [H, M, K]
        let (a, b_sph) = self.spheres(z_flat.clone());

        let tau = self
            .log_tau
            .val()
            .clamp(2.0f32.ln(), 32.0f32.ln())
            .exp()
            .reshape([sh, 1, 1]);

        let code = Tensor::cat(
            vec![
                a.clone().slice([0..sh, 0..m, 0..8]),
                b_sph.clone().slice([0..sh, 0..m, 0..8]),
            ],
            2,
        );
        let code = l2_normalize_last_3d(code, 1e-12); // [H, M, 16]

        // Full scores [H, M, N]
        let left = a.clone().matmul(keys.k1_n.clone().swap_dims(1, 2)) * tau.clone();
        let right = b_sph.clone().matmul(keys.k2_n.clone().swap_dims(1, 2)) * tau;
        // Match the FP32 reduction order in Semantic.forward: center the scores.
        let term = code.matmul(keys.u_n.clone().swap_dims(1, 2)); // [H, M, N]
        let term = term.clone() - term.mean_dim(2);

        // Keep rankings off the gradient path. Re-gather the four live scores below.
        let use_cube = crate::kernels::is_cube_device(&dev);
        let (ti, tj, tx, cube_counts, cube_counts_2d) =
            if use_cube {
                let (ti, tj, tx, ci, cj, c2d) =
                    crate::kernels_sem::latin_xor_select_and_hist_2d_cube(
                        left.clone().detach().set_require_grad(false),
                        right.clone().detach().set_require_grad(false),
                        term.clone().detach().set_require_grad(false),
                        load.b1.clone(),
                        load.b2.clone(),
                        b2d_opt.clone(),
                        layout.valid_f.clone(),
                        self.sem_lambda,
                    );
                (ti, tj, tx, Some((ci, cj)), c2d)
            } else {
                let count = n.min(8);
                let (av, ai) = shortlist(
                    left.clone().detach().set_require_grad(false)
                        + load.b1.clone().unsqueeze_dim::<3>(1),
                    count,
                );
                let (bv, bi) = shortlist(
                    right.clone().detach().set_require_grad(false)
                        + load.b2.clone().unsqueeze_dim::<3>(1),
                    count,
                );

                let mut pair_scores = (av.unsqueeze_dim::<4>(3) + bv.unsqueeze_dim::<4>(2))
                    .reshape([sh, m, count * count]);
                if let Some(ref b2d) = b2d_opt {
                    // Paper 02 2D joint-address bias affects shortlist selection only (loss-free).
                    let pair_cells = (ai.clone().mul_scalar(n as i64).unsqueeze_dim::<4>(3)
                        + bi.clone().unsqueeze_dim::<4>(2))
                    .reshape([sh, m * count * count]);
                    let b2d_vals = b2d
                        .clone()
                        .reshape([sh, n * n])
                        .gather(1, pair_cells)
                        .reshape([sh, m, count * count]);
                    pair_scores = pair_scores + b2d_vals;
                }
                let (score8, pair8) = shortlist(pair_scores, 8); // [H, M, 8]
                let i_pos = pair8.clone().div_scalar(count as i64);
                let j_pos = pair8 - i_pos.clone().mul_scalar(count as i64);
                let i8 = ai.gather(2, i_pos); // [H, M, 8]
                let j8 = bi.gather(2, j_pos); // [H, M, 8]

                let xor8 = i8.clone().bitwise_xor(j8.clone());
                let rerank = score8
                    + term
                        .clone()
                        .detach()
                        .set_require_grad(false)
                        .gather(2, xor8.clone())
                        * self.sem_lambda;
                let order4 = rerank.argtopk(4, 2);
                let ti = i8.gather(2, order4.clone()); // [H, M, 4]
                let tj = j8.gather(2, order4.clone()); // [H, M, 4]
                let tx = xor8.gather(2, order4); // [H, M, 4]
                (ti, tj, tx, None, None)
            };

        // Differentiable gather on the 4 selected keys (load biases never enter read weights)
        let raw = left.gather(2, ti.clone())
            + right.gather(2, tj.clone())
            + term.gather(2, tx) * self.sem_lambda;
        let prob = softmax(raw, 2); // [H, M, 4]

        // Differentiable value read: fused CubeCL kernel never materializes [H, M, 4, V].
        let r_raw_hmv = if use_cube {
            let cell_idx = ti.clone().mul_scalar(n as i64) + tj.clone(); // [H, M, 4] in 0..N*N
            let bank_vals = bank.values.val().reshape([sh, n * n, sv]);
            crate::kernels_sem::sem_weighted_gather_cube(bank_vals, cell_idx, prob.clone())
                .swap_dims(0, 1) // [M, H, V]
        } else {
            let tv = (ti.clone().mul_scalar(n as i64) + tj.clone() + load.head_val_off.clone())
                .reshape([sh * m, 4]);
            let vals = gather_embed_2d(bank.values.val(), tv).reshape([sh, m, 4, sv]);
            (vals * prob.clone().unsqueeze_dim::<4>(3))
                .sum_dim(2)
                .squeeze_dim::<3>(2) // [H, M, V]
                .swap_dims(0, 1) // [M, H, V]
        };

        let (h_out, scaled_y, gate_valid_sum) = if let Some(ref v2) = self.v2 {
            // V2_StreamMatchedSem: per-head RMSNorm(v) + sharpness gate + rho_out scaled write
            let r_raw = r_raw_hmv.reshape([b, t, sh, sv]);
            let rms_v = (r_raw.clone().powf_scalar(2.0).mean_dim(3) + 1e-5).sqrt();
            let r_h = (r_raw / rms_v) * v2.read_w.val().reshape([1, 1, sh, sv]);

            let p_d = prob.detach(); // [H, M, 4]
            let ent = (p_d.clone() * p_d.clamp_min(1e-7).log())
                .sum_dim(2)
                .squeeze_dim::<2>(2)
                .swap_dims(0, 1)
                .reshape([b, t, sh]); // [B, T, H]
            let sharp_h = (ent / 4.0f32.ln() + 1.0).clamp(0.0, 1.0);

            let logits_h = v2.gate_ctx.forward_3d(z, AmpPrecision::F32)
                + (r_h.clone() * v2.gate_r.val().reshape([1, 1, sh, sv]))
                    .sum_dim(3)
                    .squeeze_dim::<3>(3)
                + sharp_h * v2.w_sharp.val().reshape([1, 1, sh])
                + v2.gate_b.val().reshape([1, 1, sh]);
            let g_h = sigmoid(logits_h); // [B, T, H]
            let g_sum = (g_h.clone().detach().mean_dim(2).squeeze_dim::<2>(2)
                * layout.valid_f.clone())
            .sum();
            let gated_flat = (r_h * g_h.unsqueeze_dim::<4>(3)).reshape([b, t, sh * sv]);
            let y = self.out.forward_3d(gated_flat, amp);
            let rho_out = output_rms(&self.out.weight);
            let scaled_y = y / rho_out.reshape([1, 1, 1]);
            (h_in, Some(scaled_y), g_sum)
        } else {
            let read = rms_norm_3d_zc(
                &self.read,
                r_raw_hmv.reshape([b, t, sh * sv]),
                self.zero_centered_rms,
            );
            let gate = sigmoid(
                self.gate
                    .forward_3d(Tensor::cat(vec![z, read.clone()], 2), AmpPrecision::F32),
            ); // [B, T, 1]
            let g_sum = (gate.clone().detach().squeeze_dim::<2>(2) * layout.valid_f.clone()).sum();
            let delta = self.out.forward_3d(read, amp);
            (h_in + gate * delta, None, g_sum)
        };

        // On-device load counts [H, N] (and optional [H, N, N]) for loss-free `commit_load`
        let (counts_i, counts_j, counts_2d) = if let Some((ci, cj)) = cube_counts {
            (ci, cj, cube_counts_2d)
        } else {
            let valid_rep = layout
                .valid_f
                .clone()
                .reshape([1, m, 1])
                .repeat_dim(0, sh)
                .repeat_dim(2, 4)
                .reshape([sh * m * 4]);
            let bin_i = (ti.clone() + load.head_bin_off.clone()).reshape([sh * m * 4]);
            let bin_j = (tj.clone() + load.head_bin_off.clone()).reshape([sh * m * 4]);
            let valid_i = valid_rep.clone().int();
            let histogram = |bins: Tensor<1, Int>| {
                Tensor::<1, Int>::zeros([sh * n], &dev)
                    .scatter(0, bins, valid_i.clone(), IndexingUpdateOp::Add)
                    .reshape([sh, n])
                    .float()
            };
            let ci = histogram(bin_i);
            let cj = histogram(bin_j);
            let c2d = b2d_opt.as_ref().map(|_| {
                let cell_bins = (ti.mul_scalar(n as i64) + tj + load.head_val_off.clone())
                    .reshape([sh * m * 4]);
                Tensor::<1>::zeros([sh * n * n], &dev)
                    .scatter(0, cell_bins, valid_rep, IndexingUpdateOp::Add)
                    .reshape([sh, n, n])
            });
            (ci, cj, c2d)
        };

        if let Some(ref c2d) = counts_2d {
            load.record_2d_counts(c2d.clone());
        }

        // Auxiliary E2 SIGReg updates ONLY `self.query` at this site (`z.detach()`).
        let sig_query = if collect_sig {
            let (ad, bd) = self.spheres(z_flat.detach());
            Some(Tensor::cat(vec![ad, bd], 0))
        } else {
            None
        };

        SemReadOutput {
            h: h_out,
            scaled_y,
            counts_i,
            counts_j,
            counts_2d,
            gate_valid_sum,
            sig_query,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchMode;
    use crate::layers::RopeTable;

    #[test]
    fn v3_scale_is_constant_but_both_table_lookups_accumulate_gradients() {
        let dev = Device::flex().autodiff();
        let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        let memory = SkipHashEngram::new(&cfg, &dev);
        let ids = [1, 1, 1, 1];
        let layout = DocumentLayout::build(
            &ids,
            &ids,
            1,
            ids.len(),
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        let scale = memory.v3_table_rms().unwrap();
        let lookup = memory.lookup(&layout, false, &dev);
        assert!(!scale.is_tracked());
        assert!(!output_rms(&memory.outs[0].weight).is_tracked());
        assert!(!stream_rms(&Tensor::ones([1, 1, cfg.d], &dev).require_grad()).is_tracked());
        assert!(lookup.is_tracked());
        let grads = (lookup.sum() + scale).backward();
        for table in [memory.table0, memory.table1] {
            let grad = table.val().grad(&grads).unwrap();
            assert_eq!(
                grad.clone().sum().into_scalar::<f32>(),
                (ids.len() * cfg.mem) as f32
            );
            assert!(grad.max().into_scalar::<f32>() >= 2.0);
        }
    }

    fn cell_entropy_bits(counts: &[f32]) -> (f32, usize) {
        let total: f32 = counts.iter().copied().sum();
        if total <= 0.0 {
            return (0.0, 0);
        }
        let mut h = 0.0f32;
        let mut active = 0usize;
        for &c in counts {
            if c > 0.0 {
                active += 1;
                let p = c / total;
                h -= p * p.log2();
            }
        }
        (h, active)
    }

    #[test]
    fn sem_2d_balance_increases_2d_entropy_and_preserves_loss_free_probs() {
        let dev = Device::flex();
        dev.seed(42);
        let cfg = KoraConfig::mini(ArchMode::Full);
        let bank = SharedSemBank::new(&cfg, &dev);
        let reader = SemanticReader::new(&cfg, &dev);
        let keys = bank.normalize_keys();
        let sh = cfg.sem_heads;
        let n = cfg.sem_side;
        let b = 2usize;
        let t = 16usize;
        let ids: Vec<u32> = (0..(b * t)).map(|i| ((i % 7) + 1) as u32).collect();
        let layout = DocumentLayout::build(
            &ids,
            &ids,
            b,
            t,
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );

        // Highly correlated hidden states so tokens initially collapse onto a few 2D cells.
        let base_vec = Tensor::<3>::random([1, 1, cfg.d], Distribution::Normal(0.0, 1.0), &dev);
        let noise = Tensor::<3>::random([b, t, cfg.d], Distribution::Normal(0.0, 0.03), &dev);
        let h_in = base_vec.repeat_dim(0, b).repeat_dim(1, t) + noise;

        let mut loads = crate::dynamics::KoraLoadStates::new(&cfg, &dev);
        loads.enable_sem_2d_balance(&dev);
        let n_readers = loads.sem.len();

        // Step 0: baseline collapsed 2D distribution (before any b2d updates).
        let out0 = reader.forward_with_normalized_keys(
            h_in.clone(),
            &bank,
            &keys,
            &loads.sem[0],
            &layout,
            false,
            AmpPrecision::F32,
        );
        let c0 = out0
            .counts_2d
            .as_ref()
            .expect("counts_2d enabled")
            .clone()
            .into_data()
            .try_into_vec_as::<f32>()
            .unwrap();
        let (h0, active0) = cell_entropy_bits(&c0);

        // Run repeated correlated steps with loss-free 2D load balancing via `commit_usage`.
        let mut accum_2d = vec![0.0f32; sh * n * n];
        let mut last_c2d = c0;
        for step in 0..40 {
            let out = reader.forward_with_normalized_keys(
                h_in.clone(),
                &bank,
                &keys,
                &loads.sem[0],
                &layout,
                false,
                AmpPrecision::F32,
            );
            let cur = out
                .counts_2d
                .as_ref()
                .expect("counts_2d enabled")
                .clone()
                .into_data()
                .try_into_vec_as::<f32>()
                .unwrap();
            if step >= 10 {
                for (dst, &src) in accum_2d.iter_mut().zip(cur.iter()) {
                    *dst += src;
                }
            }
            last_c2d = cur;
            let sem_counts: Vec<_> = (0..n_readers)
                .map(|_| (out.counts_i.clone(), out.counts_j.clone()))
                .collect();
            loads.commit_usage(&[], &sem_counts, 0.25);
        }

        let (h_after, active_after) = cell_entropy_bits(&accum_2d);
        let (_h_last, active_last) = cell_entropy_bits(&last_c2d);
        assert!(
            h_after > h0 + 0.5,
            "expected 2D balance to raise H(left, right): before={h0:.3} bits, after={h_after:.3} bits"
        );
        assert!(
            active_after > active0 && active_last >= active0,
            "expected 2D balance to expand active 2D cells: before={active0}, after={active_after}, last={active_last}"
        );

        // Loss-free invariant proof: on a single query token, assign large distinct `b2d` values
        // (+12, +9, +6, +3) ONLY to the 4 already-selected cells (keeping identical membership
        // while strongly altering relative `b2d` across those 4 cells). Output `h` must be
        // bit-identical because `b2d` must never enter read probability softmax.
        let one_ids = [2u32];
        let one_layout = DocumentLayout::build(
            &one_ids,
            &one_ids,
            1,
            1,
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        let h_one = h_in.slice([0..1, 0..1, 0..cfg.d]);
        let mut load_zero = SemLoadState::new(sh, n, &dev);
        load_zero.enable_2d_balance(&dev);
        let out_zero = reader.forward_with_normalized_keys(
            h_one.clone(),
            &bank,
            &keys,
            &load_zero,
            &one_layout,
            false,
            AmpPrecision::F32,
        );
        let c_one = out_zero
            .counts_2d
            .as_ref()
            .unwrap()
            .clone()
            .into_data()
            .try_into_vec_as::<f32>()
            .unwrap();
        let mut b2d_biased = vec![-10.0f32; sh * n * n];
        for head in 0..sh {
            let mut bonus = 12.0f32;
            for cell in 0..(n * n) {
                if c_one[head * n * n + cell] > 0.0 {
                    b2d_biased[head * n * n + cell] = bonus;
                    bonus -= 3.0;
                }
            }
        }
        let mut load_biased = load_zero.clone();
        load_biased.b2d = Some(Tensor::<3>::from_data(
            TensorData::new(b2d_biased, [sh, n, n]),
            &dev,
        ));
        let out_biased = reader.forward_with_normalized_keys(
            h_one,
            &bank,
            &keys,
            &load_biased,
            &one_layout,
            false,
            AmpPrecision::F32,
        );
        let c_biased = out_biased
            .counts_2d
            .as_ref()
            .unwrap()
            .clone()
            .into_data()
            .try_into_vec_as::<f32>()
            .unwrap();
        assert_eq!(c_biased, c_one, "selected cell membership must match");
        let h_a = out_zero.h.into_data().try_into_vec_as::<f32>().unwrap();
        let h_b = out_biased.h.into_data().try_into_vec_as::<f32>().unwrap();
        let max_diff = h_a
            .iter()
            .zip(h_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "b2d leaked into read probabilities (loss-free invariant violated): max_diff={max_diff:e}"
        );
    }

    #[test]
    fn v3_engram_amp_f16_matches_f32_algebra() {
        let dev = Device::flex();
        dev.seed(7);
        let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        let mem = SkipHashEngram::new(&cfg, &dev);
        let ids = [1u32, 2, 3, 4];
        let layout = DocumentLayout::build(
            &ids,
            &ids,
            1,
            ids.len(),
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        let feats = mem.lookup(&layout, false, &dev);
        let s0 = Tensor::<3>::random([1, ids.len(), cfg.d], Distribution::Normal(0.0, 1.0), &dev);
        let s1 = Tensor::<3>::random([1, ids.len(), cfg.d], Distribution::Normal(0.0, 1.0), &dev);
        let h = s0.clone() * 0.6 + s1.clone() * 0.4;
        let rho = mem.v3_table_rms().unwrap();

        let (a0, a1) = mem.inject_streams_v3_cached(s0.clone(), s1.clone(), &h, &feats, 0, rho);
        let (b0, b1) = mem.inject_streams_v3(s0, s1, &h, &feats, 0, AmpPrecision::F16);

        let diff0 = (a0 - b0).abs().max().into_scalar::<f32>();
        let diff1 = (a1 - b1).abs().max().into_scalar::<f32>();
        assert!(diff0 < 5e-3, "V3 Engram F16 s0 drift too large: {diff0:e}");
        assert!(diff1 < 5e-3, "V3 Engram F16 s1 drift too large: {diff1:e}");
    }
}
