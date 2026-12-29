//! Exact top-k MoE with device-side routing and stable, zero-drop expert dispatch.

use burn::module::{Initializer, Module, Param};
use burn::tensor::activation::{relu, softmax};
use burn::tensor::{Device, FloatDType, IndexingUpdateOp, Int, IntDType, Tensor};

use crate::config::{AmpPrecision, KoraConfig};
use crate::layers::{AmpLinear, DocumentLayout, gather_rows_2d};

/// Spread unused MoE padding slots across distinct zero rows so parallel atomic
/// `scatter_add` during backward never contends on a single dummy row.
const MOE_PAD_ROWS: usize = 256;

/// On-device non-trainable per-layer router load-balancing state (`bias`, `ema`).
#[derive(Clone, Debug)]
pub struct MoeLoadState {
    pub bias: Tensor<1>, // [E]
    pub ema: Tensor<1>,  // [E]
}

impl MoeLoadState {
    pub fn new(experts: usize, device: &Device) -> Self {
        Self {
            bias: Tensor::<1>::zeros([experts], device),
            ema: Tensor::<1>::zeros([experts], device),
        }
    }
}

/// Stable counting sort into single-expert tiles. All sizes depend only on the
/// input shape. Burn 0.22's CubeCL argsort would read the route IDs on the host.
fn pack_rows(
    ids: Tensor<2, Int>,
    mask: Tensor<3>,
) -> (Tensor<2, Int>, Tensor<1, Int>, Tensor<1, Int>) {
    let [m, k, e] = mask.dims();
    let dev = ids.device();
    let n = k * m;
    // Target ~4 tiles per average expert, rounded to 64-row WMMA tiles, cutting
    // empty padding waste from ~94-102% down to ~23-36% while keeping 1-shot
    // batched expert matmuls under the 64 MiB intermediate budget.
    // Sum of ceil(load / width) <= ceil(n / width) + E - 1, even if all
    // tokens choose the same experts. Unused tiles never appear in the inverse.
    let (tiles, width) = crate::kernels_moe::moe_tile_geometry_topk(m, e, k);

    // CubeCL's cumsum and fused arange scan each prefix serially. Use balanced
    // 128-row blocks and a second scan over the block totals.
    const BLOCK: usize = 128;
    let blocks = n.div_ceil(BLOCK);
    let mut hits = mask.int().reshape([n, e]);
    if blocks * BLOCK > n {
        let pad = Tensor::<2, Int>::zeros([blocks * BLOCK - n, e], &dev);
        hits = Tensor::cat(vec![hits, pad], 0);
    }
    let hits = hits.reshape([blocks, BLOCK, e]);
    let totals = hits.clone().sum_dim(1);
    let ends = totals.clone().cumsum(0);
    // Include all assignments even for ignored targets. Only the public
    // load-balancing histogram is filtered by the valid-target mask.
    let loads = ends
        .clone()
        .slice([blocks - 1..blocks, 0..1, 0..e])
        .reshape([1, e]);
    let sizes = (loads + (width - 1) as i64).div_scalar(width as i64);
    let tile_ends = sizes.clone().cumsum(1);
    let starts = (tile_ends.clone() - sizes).mul_scalar(width as i64);
    let ranks = (hits.cumsum(1) + (ends - totals))
        .reshape([blocks * BLOCK, e])
        .slice([0..n, 0..e]);
    let inverse = (ranks + starts).gather(1, ids.reshape([n, 1])).reshape([n]) - 1;

    let range = |len: usize| Tensor::<1, Int>::arange(0..len as i64, &dev);
    let tokens = (range(blocks).reshape([blocks, 1]).mul_scalar(BLOCK as i64)
        + range(BLOCK).reshape([1, BLOCK]))
    .reshape([blocks * BLOCK])
    .slice(0..n)
    .div_scalar(k as i64);
    let total_slots = tiles * width;
    let pad_idx = range(total_slots)
        .remainder_scalar(MOE_PAD_ROWS as i64)
        .add_scalar(m as i64);
    let base_at_inv = pad_idx.clone().gather(0, inverse.clone());
    // The inverse is injective. Using Add dispatches CubeCL's parallel atomic
    // scatter across all 2*M slots instead of a 1-thread serial Assign loop,
    // while spreading unused slots across MOE_PAD_ROWS zero rows avoids atomic
    // contention during backward.
    let packed = pad_idx
        .scatter(
            0,
            inverse.clone(),
            tokens - base_at_inv,
            IndexingUpdateOp::Add,
        )
        .reshape([tiles, width]);
    // Each tile belongs to the first expert whose exclusive end exceeds its
    // index. Clamp the unused tail to a legal weight index.
    let owners = range(tiles)
        .reshape([tiles, 1])
        .greater_equal(tile_ends)
        .int()
        .sum_dim(1)
        .reshape([tiles])
        .clamp_max((e - 1) as i64);
    (packed, owners, inverse)
}

/// Exact Kora routed experts with dense tiles for small problems.
#[derive(Module, Debug)]
pub struct RoutedExperts {
    pub up: Param<Tensor<3>>,   // [E, d, w]
    pub down: Param<Tensor<3>>, // [E, w, d]
    pub router: AmpLinear,      // [d -> E]
    pub n_experts: usize,
    pub top_k: usize,
    pub bounded_relu2: bool,
}

impl RoutedExperts {
    pub fn new(cfg: &KoraConfig, device: &Device) -> Self {
        Self::with_down_std(cfg, 0.02 / ((2 * cfg.layers) as f64).sqrt(), device)
    }

    pub fn with_bounded_relu2(mut self, bounded_relu2: bool) -> Self {
        self.bounded_relu2 = bounded_relu2;
        self
    }

    pub(crate) fn with_down_std(cfg: &KoraConfig, down_std: f64, device: &Device) -> Self {
        let d = cfg.d;
        let e = cfg.experts;
        let w = cfg.expert_width;
        let bound = 1.0 / (d as f64).sqrt();
        Self {
            up: Initializer::Uniform {
                min: -bound,
                max: bound,
            }
            .init([e, d, w], device),
            down: Initializer::Normal {
                mean: 0.0,
                std: down_std,
            }
            .init([e, w, d], device),
            router: AmpLinear::new(d, e, 0.001, false, device),
            n_experts: e,
            top_k: cfg.top_k,
            bounded_relu2: cfg.bounded_relu2,
        }
    }

    /// Returns `(routed_output [B, T, d], valid_route_counts [E] on-device)`.
    pub fn forward(
        &self,
        z: Tensor<3>,
        load: &MoeLoadState,
        layout: &DocumentLayout,
        amp: impl Into<AmpPrecision>,
    ) -> (Tensor<3>, Tensor<1>) {
        let (out, counts, _) = self.forward_with_routes(z, load, layout, amp);
        (out, counts)
    }

    /// Returns `(routed_output [B, T, d], valid_route_counts [E], discrete top_ids [B*T, top_k])`.
    pub fn forward_with_routes(
        &self,
        z: Tensor<3>,
        load: &MoeLoadState,
        layout: &DocumentLayout,
        amp: impl Into<AmpPrecision>,
    ) -> (Tensor<3>, Tensor<1>, Tensor<2, Int>) {
        let amp = amp.into();
        let [b, t, d] = z.dims();
        let m = b * t;
        let e = self.n_experts;
        let k = self.top_k;
        let route_scale = k as f32;
        let dev = z.device();
        debug_assert!(k >= 1 && k <= e);

        // Bias only affects the discrete ranks. Iterative argmax passes break ties by lowest ID.
        let rows = z.reshape([m, d]);
        let logits = self.router.forward_2d(rows.clone(), AmpPrecision::F32);
        let up = self.up.val();
        let down = self.down.val();

        const TILE: usize = 256;
        let is_cube = crate::kernels::is_cube_device(&dev);
        let use_cube_packed = is_cube
            && (1..=crate::kernels_moe::MAX_MOE_TOP_K).contains(&k)
            && (k..=crate::kernels_moe::MAX_MOE_EXPERTS).contains(&e)
            && m >= 16;
        // Both packed tiles and single-token gathers arrive in operand precision.
        // Undo the unbounded F16 prescale only after returning to FP32.
        let (scale, clamp_max, out_scale) = if self.bounded_relu2 {
            (1.0f32, 16.0f32, 1.0f32)
        } else if amp == AmpPrecision::F16 {
            (0.25f32, 0.0f32, 16.0f32)
        } else {
            (1.0f32, 0.0f32, 1.0f32)
        };
        let cube_values = |x: Tensor<3>, up: Tensor<3>, down: Tensor<3>| {
            let h = x.matmul(up);
            let act = if amp != AmpPrecision::F32 {
                crate::kernels::relu2_amp_cube(h, scale, clamp_max)
            } else if self.bounded_relu2 {
                let u = relu(h).clamp_max(16.0);
                u.clone() * u
            } else {
                relu(h).powf_scalar(2.0)
            };
            act.matmul(down)
        };
        if use_cube_packed {
            let routes = crate::kernels_moe::moe_route_and_pack_topk_cube(
                logits.clone().detach(),
                load.bias.clone(),
                layout.valid_f.clone(),
                MOE_PAD_ROWS,
                k,
            );
            let top_ids = routes.top_ids;
            let probs = softmax(logits.gather(1, top_ids.clone()), 1);
            let counts = routes.counts;
            let [tiles, width] = routes.packed.dims();
            let expert_w = self.down.dims()[1];
            let batch = if tiles.saturating_mul(width).saturating_mul(expert_w) <= 16_777_216 {
                tiles
            } else {
                (m / width).max(1)
            };
            let op = amp.operand();
            // Gather and cast all tiles once into `op` with zero-atomic FP32 backward.
            // Padding slots are zeroed on forward and never read on backward.
            let x_all = crate::kernels_moe_dispatch::moe_gather_cast_cube(
                rows,
                routes.packed,
                routes.inverse.clone(),
                op,
            );
            // The unbounded F16 path squares a quarter-scale activation.
            // Keep the batched down projection and concatenation in operand
            // precision and undo the prescale only in the FP32 combine.
            let mut chunks = Vec::with_capacity(tiles.div_ceil(batch));
            for start in (0..tiles).step_by(batch) {
                let end = (start + batch).min(tiles);
                let len = (end - start) * width;
                let x = if start == 0 && end == tiles {
                    x_all.clone()
                } else {
                    x_all.clone().narrow(0, start, end - start)
                };
                let experts = if start == 0 && end == tiles {
                    routes.owners.clone()
                } else {
                    routes.owners.clone().slice(start..end)
                };
                let up_sel =
                    crate::kernels_moe::moe_select_weight_cube(up.clone(), experts.clone(), op);
                let down_sel =
                    crate::kernels_moe::moe_select_weight_cube(down.clone(), experts, op);
                let values = cube_values(x, up_sel, down_sel);
                chunks.push(values.reshape([len, d]));
            }
            let packed_vals = if chunks.len() == 1 {
                chunks.pop().unwrap()
            } else {
                Tensor::cat(chunks, 0)
            };
            let routed = crate::kernels_moe_dispatch::moe_combine_scaled_topk_cube(
                packed_vals,
                routes.inverse,
                probs,
                route_scale,
                out_scale,
            );
            return (routed.reshape([b, t, d]), counts, top_ids);
        }

        let mut ranked = logits.clone().detach() + load.bias.clone().reshape([1, e]);
        let e_ids = Tensor::<1, Int>::arange(0..e as i64, &dev).reshape([1, e]);
        let mut picked = Vec::with_capacity(k);
        for r in 0..k {
            let best = ranked.clone().argmax(1);
            if r + 1 < k {
                let mask = e_ids.clone().equal(best.clone());
                ranked = ranked.mask_fill(mask, f32::NEG_INFINITY);
            }
            picked.push(best);
        }
        let top_ids = if k == 1 {
            picked.pop().unwrap()
        } else {
            Tensor::cat(picked, 1)
        };
        let top_logits = logits.gather(1, top_ids.clone());
        let probs = softmax(top_logits, 1);

        let match_mask = top_ids
            .clone()
            .unsqueeze_dim::<3>(2)
            .equal(e_ids.clone().reshape([1, 1, e]))
            .float();
        let counts = (match_mask.clone() * layout.valid_f.clone().reshape([m, 1, 1]))
            .sum_dim(1)
            .sum_dim(0)
            .reshape([e]);

        let use_cube_relu2 = is_cube && amp != AmpPrecision::F32;
        let bounded_relu2 = self.bounded_relu2;
        let expert_values = |x: Tensor<3>, up: Tensor<3>, down: Tensor<3>| {
            // Cast each selected tile here so repeated owners and dense chunks
            // accumulate into the FP32 master weight during backward.
            if use_cube_relu2 {
                let op = amp.operand();
                let y = cube_values(x.cast(op), up.cast(op), down.cast(op)).cast(FloatDType::F32);
                if out_scale != 1.0f32 {
                    y * out_scale
                } else {
                    y
                }
            } else if bounded_relu2 {
                if amp != AmpPrecision::F32 {
                    let op = amp.operand();
                    let h = x.cast(op).matmul(up.cast(op)).cast(FloatDType::F32);
                    let u = relu(h).clamp_max(16.0);
                    let u2 = u.clone() * u;
                    u2.cast(op).matmul(down.cast(op)).cast(FloatDType::F32)
                } else {
                    let h = x.matmul(up);
                    let u = relu(h).clamp_max(16.0);
                    (u.clone() * u).matmul(down)
                }
            } else if amp != AmpPrecision::F32 {
                // Prescale by 1/4 before squaring (total 1/16) so ReLU^2 fits safely
                // in F16 up to u = 1023 (u^2 = 1,046,529) while unlocking half-
                // precision WMMA on the down projection as well as the up projection.
                let op = amp.operand();
                let h = x.cast(op).matmul(up.cast(op)).cast(FloatDType::F32);
                let u_s = relu(h) * 0.25;
                let u2_s = u_s.clone() * u_s;
                u2_s.cast(op).matmul(down.cast(op)).cast(FloatDType::F32) * 16.0
            } else {
                let h = x.matmul(up);
                relu(h).powf_scalar(2.0).matmul(down)
            }
        };

        let routed = if m == 1 && k < e {
            // Broadcast one input row over the selected experts. Keep IDs on
            // device and avoid reading or casting any inactive weight matrix.
            let flat_ids = top_ids.clone().reshape([k]);
            let (up, down) = if is_cube {
                let op = amp.operand();
                let flat_ids = flat_ids.cast(IntDType::I32);
                let up = crate::kernels_moe::moe_select_weight_cube(up, flat_ids.clone(), op);
                let down = crate::kernels_moe::moe_select_weight_cube(down, flat_ids, op);
                (up, down)
            } else {
                (up.select(0, flat_ids.clone()), down.select(0, flat_ids))
            };
            // Burn elides same-dtype casts for the fused CubeCL gathers.
            let values = expert_values(rows.unsqueeze_dim::<3>(0), up, down);
            (values * probs.reshape([k, 1, 1]))
                .sum_dim(0)
                .squeeze_dim::<2>(0)
        } else if e <= 8 || m <= TILE {
            let up = up.select(0, e_ids.reshape([e]));
            let weights = (match_mask * probs.unsqueeze_dim::<3>(2))
                .sum_dim(1)
                .squeeze_dim::<2>(1);
            let dense_tile = |x: Tensor<2>, weights: Tensor<2>| {
                // Batched matmul broadcasts the same input tile across experts.
                let values = expert_values(x.unsqueeze_dim::<3>(0), up.clone(), down.clone());
                let w = weights.transpose().unsqueeze_dim::<3>(2);
                (values * w).sum_dim(0).squeeze_dim::<2>(0)
            };
            if m <= TILE {
                dense_tile(rows, weights)
            } else {
                let chunks = rows
                    .split(TILE, 0)
                    .into_iter()
                    .zip(weights.split(TILE, 0))
                    .map(|(x, w)| dense_tile(x, w))
                    .collect();
                Tensor::cat(chunks, 0)
            }
        } else {
            let (packed, owners, inverse) = pack_rows(top_ids.clone(), match_mask);
            let [tiles, width] = packed.dims();
            // Even a nonfinite gradient in a padding slot cannot reach token zero.
            let rows = Tensor::cat(vec![rows, Tensor::zeros([MOE_PAD_ROWS, d], &dev)], 0);
            // Process all tiles in one batched matmul when intermediate hidden
            // footprint fits under ~64 MiB (e.g. Arena25M), otherwise chunk.
            let expert_w = self.down.dims()[1];
            let batch = if tiles.saturating_mul(width).saturating_mul(expert_w) <= 16_777_216 {
                tiles
            } else {
                (m / width).max(1)
            };
            let mut chunks = Vec::with_capacity(tiles.div_ceil(batch));
            for start in (0..tiles).step_by(batch) {
                let end = (start + batch).min(tiles);
                let len = (end - start) * width;
                let tokens = packed.clone().slice([start..end, 0..width]).reshape([len]);
                let experts = owners.clone().slice(start..end);
                let x = gather_rows_2d(rows.clone(), tokens).reshape([end - start, width, d]);
                let values = expert_values(
                    x,
                    up.clone().select(0, experts.clone()),
                    down.clone().select(0, experts),
                );
                chunks.push(values.reshape([len, d]));
            }
            // Restore token and rank order before combining. Padding has no output or gradient.
            let values = gather_rows_2d(Tensor::cat(chunks, 0), inverse).reshape([m, k, d]);
            (values * probs.unsqueeze_dim::<3>(2))
                .sum_dim(1)
                .squeeze_dim::<2>(1)
        };
        ((routed * route_scale).reshape([b, t, d]), counts, top_ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchMode;
    use crate::layers::RopeTable;
    use burn::tensor::{Distribution, TensorData};

    #[test]
    fn skewed_routes_keep_stable_unique_slots_at_training_sizes() {
        let dev = Device::flex();
        for (m, e) in [(16_384, 16), (4_096, 24)] {
            // Expert 1 receives every token, even IDs are empty, and rank varies.
            let routes: Vec<_> = (0..m)
                .flat_map(|i| {
                    let other = (3 + 2 * (i % (e / 2 - 1))) as i32;
                    if i % 2 == 0 { [1, other] } else { [other, 1] }
                })
                .collect();
            let ids = Tensor::<2, Int>::from_data(TensorData::new(routes.clone(), [m, 2]), &dev);
            let experts = Tensor::<1, Int>::arange(0..e as i64, &dev).reshape([1, 1, e]);
            let mask = ids.clone().unsqueeze_dim::<3>(2).equal(experts).float();
            let (tokens, owners, inverse) = pack_rows(ids, mask);
            let [tiles, width] = tokens.dims();
            assert!(tiles * width < 5 * m);
            let tokens = tokens.into_data().try_into_vec_as::<i32>().unwrap();
            assert_eq!(
                tokens
                    .iter()
                    .filter(|&&id| id >= m as i32 && id < (m + MOE_PAD_ROWS) as i32)
                    .count(),
                tiles * width - 2 * m
            );
            let owners = owners.into_data().try_into_vec_as::<i32>().unwrap();
            let inverse = inverse.into_data().try_into_vec_as::<i32>().unwrap();
            let mut last = vec![-1; e];
            for (route, (id, slot)) in routes.into_iter().zip(inverse).enumerate() {
                assert!(slot > last[id as usize]);
                last[id as usize] = slot;
                assert_eq!(tokens[slot as usize], (route / 2) as i32);
                assert_eq!(owners[slot as usize / width], id);
            }
        }
    }

    #[test]
    fn packed_padding_isolates_token_zero_and_extreme_logits_select_distinct_experts() {
        let dev = Device::flex().autodiff();
        let m = 257;
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        cfg.context = m;
        cfg.d = 4;
        cfg.heads = 1;
        cfg.experts = 12;
        cfg.expert_width = 1;
        let layout = DocumentLayout::build(
            &vec![1; m],
            &vec![1; m],
            1,
            m,
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        let mut moe = RoutedExperts::new(&cfg, &dev);
        let mut up = vec![0.25f32; cfg.experts * cfg.d];
        // Only the unused tail tiles have this owner. Their input gradients
        // can contain 0 * Inf even though the inverse skips every such slot.
        up[(cfg.experts - 1) * cfg.d] = f32::INFINITY;
        moe.up = Param::from_tensor(
            Tensor::from_data(TensorData::new(up, [cfg.experts, cfg.d, 1]), &dev).require_grad(),
        );
        moe.down = Initializer::Ones.init([cfg.experts, 1, cfg.d], &dev);
        moe.router = AmpLinear::zeros(cfg.d, cfg.experts, false, &dev);
        let mut load = MoeLoadState::new(cfg.experts, &dev);
        load.bias = Tensor::full([cfg.experts], -1e35f32, &dev);
        let x = Tensor::ones([1, m, cfg.d], &dev).require_grad();
        let (out, counts) = moe.forward(x.clone(), &load, &layout, false);
        let counts = counts.into_data().try_into_vec::<f32>().unwrap();
        assert_eq!(counts[..2], [m as f32; 2]);
        let dx = x.grad(&out.sum().backward()).unwrap();
        assert_eq!(
            dx.into_data().try_into_vec::<f32>().unwrap(),
            vec![4.0; m * cfg.d]
        );
    }

    #[test]
    fn repeated_tiles_accumulate_up_gradients_in_fp32() {
        let dev = Device::flex().autodiff();
        let m = 513;
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        cfg.context = m;
        cfg.d = 4;
        cfg.heads = 1;
        cfg.expert_width = 1;
        let layout = DocumentLayout::build(
            &vec![1; m],
            &vec![1; m],
            1,
            m,
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        for e in [4, 12] {
            cfg.experts = e;
            let mut moe = RoutedExperts::new(&cfg, &dev);
            moe.router = AmpLinear::zeros(cfg.d, e, false, &dev);
            moe.up = Initializer::Constant { value: 0.25 }.init([e, cfg.d, 1], &dev);
            moe.down = Initializer::Constant { value: 20.0 }.init([e, 1, cfg.d], &dev);
            let load = MoeLoadState::new(e, &dev);
            for amp in [AmpPrecision::F16, AmpPrecision::Bf16] {
                let x = Tensor::ones([1, m, cfg.d], &dev);
                let (out, _) = moe.forward(x, &load, &layout, amp);
                let du = moe.up.val().grad(&out.sum().backward()).unwrap();
                // 160 per token is exact in either dtype. 513 * 160 overflows
                // F16 and rounds in BF16, while each tile sum fits exactly.
                let du = du.into_data().try_into_vec::<f32>().unwrap();
                assert_eq!(du[..8], [160.0 * m as f32; 8], "{e} experts, {amp:?}");
                assert!(du[8..].iter().all(|&g| g == 0.0));
            }
        }
    }

    // Independent CPU ranking and one masked MLP per expert. The load bias
    // selects the top-k IDs but must not affect their differentiable softmax.
    fn dense_reference(
        moe: &RoutedExperts,
        x: Tensor<3>,
        load: &MoeLoadState,
        targets: &[u32],
        bos: u32,
        amp: AmpPrecision,
    ) -> (Tensor<3>, Vec<f32>) {
        let [b, t, d] = x.dims();
        let m = b * t;
        let [e, _, w] = moe.up.dims();
        let k = moe.top_k;
        let dev = x.device();
        let rows = x.reshape([m, d]);
        let logits = rows.clone().matmul(moe.router.weight.val());
        let ranked = (logits.clone().detach() + load.bias.clone().reshape([1, e]))
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let mut ids = Vec::with_capacity(k * m);
        let mut counts = vec![0.0; e];
        for (scores, &target) in ranked.chunks_exact(e).zip(targets) {
            let mut order: Vec<_> = (0..e).collect();
            order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
            for &id in &order[..k] {
                ids.push(id as i32);
                counts[id] += f32::from(target != bos);
            }
        }
        let ids = Tensor::<2, Int>::from_data(TensorData::new(ids, [m, k]), &dev);
        let probs = softmax(logits.gather(1, ids.clone()), 1);
        let mut out = Tensor::<2>::zeros([m, d], &dev);
        let operand = |x: Tensor<2>| {
            if amp == AmpPrecision::F32 {
                x
            } else {
                x.cast(amp.operand())
            }
        };
        let fp32 = |x: Tensor<2>| {
            if amp == AmpPrecision::F32 {
                x
            } else {
                x.cast(FloatDType::F32)
            }
        };
        let rows = operand(rows);
        let prescale = !moe.bounded_relu2 && amp != AmpPrecision::F32;
        for i in 0..e {
            let gate = (ids.clone().equal_elem(i as i64).float() * probs.clone()).sum_dim(1);
            let up = moe.up.val().slice([i..i + 1, 0..d, 0..w]).reshape([d, w]);
            let down = moe.down.val().slice([i..i + 1, 0..w, 0..d]).reshape([w, d]);
            let h = relu(fp32(rows.clone().matmul(operand(up))));
            let h = if moe.bounded_relu2 {
                h.clamp_max(16.0)
            } else if prescale {
                h * 0.25
            } else {
                h
            };
            let y = fp32(operand(h.clone() * h).matmul(operand(down)));
            let y = if prescale { y * 16.0 } else { y };
            out = out + y * gate;
        }
        ((out * (k as f32)).reshape([b, t, d]), counts)
    }

    #[test]
    fn single_token_matches_dense_outputs_routes_and_gradients() {
        let dev = Device::flex().autodiff();
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        cfg.d = 4;
        cfg.heads = 1;
        cfg.expert_width = 3;
        let layout = DocumentLayout::build(
            &[1],
            &[1],
            1,
            1,
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        for e in [12, 16] {
            cfg.experts = e;
            let mut moe = RoutedExperts::new(&cfg, &dev);
            // Reverse ID order, unequal gates and both sides of the clamp.
            let mut bias = vec![0.0f32; e];
            bias[e - 1] = 2.0;
            bias[2] = 1.0;
            let mut load = MoeLoadState::new(e, &dev);
            load.bias = Tensor::from_data(TensorData::new(bias, [e]), &dev);
            let mut router = vec![0.0f32; 4 * e];
            router[2] = 0.25;
            moe.router.weight = Param::from_tensor(
                Tensor::from_data(TensorData::new(router, [4, e]), &dev).require_grad(),
            );
            let up = [0.25f32, -0.5, 5.0].repeat(4 * e);
            let mut down = vec![1.0f32 / 128.0; e * 12];
            down[24..36].fill(1.0 / 64.0);
            moe.up = Param::from_tensor(
                Tensor::from_data(TensorData::new(up, [e, 4, 3]), &dev).require_grad(),
            );
            moe.down = Param::from_tensor(
                Tensor::from_data(TensorData::new(down, [e, 3, 4]), &dev).require_grad(),
            );
            for k in [1, 2] {
                moe.top_k = k;
                for bounded in [false, true] {
                    moe.bounded_relu2 = bounded;
                    for amp in [AmpPrecision::F32, AmpPrecision::F16, AmpPrecision::Bf16] {
                        let x = Tensor::ones([1, 1, 4], &dev).require_grad();
                        let (out, counts, ids) =
                            moe.forward_with_routes(x.clone(), &load, &layout, amp);
                        let grads = out.clone().sum().backward();
                        let (expected, hist) =
                            dense_reference(&moe, x.clone(), &load, &[1], cfg.bos_id, amp);
                        let reference = expected.clone().sum().backward();
                        assert_eq!(
                            ids.into_data().try_into_vec_as::<i32>().unwrap(),
                            &[(e - 1) as i32, 2][..k]
                        );
                        assert_eq!(counts.into_data().try_into_vec::<f32>().unwrap(), hist);
                        let check = |name: &str, diff: Tensor<3>| {
                            let err = diff.abs().max().into_scalar::<f32>();
                            assert!(
                                err < 1e-6,
                                "E={e} k={k} {amp:?} bounded={bounded} {name}: {err}"
                            );
                        };
                        check("output", out - expected);
                        check(
                            "input",
                            x.grad(&grads).unwrap() - x.grad(&reference).unwrap(),
                        );
                        for (name, tensor) in [("up", moe.up.val()), ("down", moe.down.val())] {
                            let grad = tensor.grad(&grads).unwrap();
                            check(name, grad.clone() - tensor.grad(&reference).unwrap());
                            let data = grad.into_data().try_into_vec::<f32>().unwrap();
                            for (row, &count) in data.as_chunks::<12>().0.iter().zip(&hist) {
                                assert_eq!(row.iter().any(|&v| v != 0.0), count != 0.0);
                            }
                        }
                        let router = moe.router.weight.val();
                        let grad = router.grad(&grads).unwrap();
                        check(
                            "router",
                            (grad.clone() - router.grad(&reference).unwrap()).unsqueeze_dim(0),
                        );
                        for row in grad
                            .into_data()
                            .try_into_vec::<f32>()
                            .unwrap()
                            .chunks_exact(e)
                        {
                            for (&v, &count) in row.iter().zip(&hist) {
                                assert_eq!(v != 0.0, k == 2 && count != 0.0);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_routes_match_dense_outputs_counts_and_gradients() {
        let dev = Device::flex().autodiff().gradient_checkpointing();
        dev.seed(4829);
        for (e, m) in [(12, 320), (16, 512)] {
            let mut cfg = KoraConfig::mini(ArchMode::Full);
            cfg.context = m / 2;
            cfg.d = 8;
            cfg.expert_width = 12;
            cfg.experts = e;
            let moe = RoutedExperts::new(&cfg, &dev);
            let mut load = MoeLoadState::new(e, &dev);
            load.bias = Tensor::random([e], Distribution::Uniform(-0.001, 0.001), &dev);
            let mut targets = vec![1; m];
            for pos in (0..m).step_by(17) {
                targets[pos] = cfg.bos_id;
            }
            let layout = DocumentLayout::build(
                &targets,
                &targets,
                2,
                m / 2,
                cfg.bos_id,
                cfg.vocab as u32,
                &RopeTable::new(&cfg),
                &dev,
            );
            let x = Tensor::<3>::random([2, m / 2, cfg.d], Distribution::Uniform(-1.0, 1.0), &dev)
                .require_grad();
            let backward = |y: &Tensor<3>| {
                ((y.clone() * x.clone().detach()).sum() / (m as f32).sqrt()).backward()
            };
            let (out, counts) = moe.forward(x.clone(), &load, &layout, AmpPrecision::F32);
            let grads = backward(&out);
            let (expected, hist) = dense_reference(
                &moe,
                x.clone(),
                &load,
                &targets,
                cfg.bos_id,
                AmpPrecision::F32,
            );
            let reference = backward(&expected);
            assert_eq!(counts.into_data().try_into_vec::<f32>().unwrap(), hist);
            let check = |name: &str, diff: Tensor<3>| {
                let err = diff.abs().max().into_scalar::<f32>();
                assert!(err < 1e-6, "E={e} M={m} {name} max error {err}");
            };
            check("output", out - expected);
            for (name, tensor) in [("input", x), ("up", moe.up.val()), ("down", moe.down.val())] {
                check(
                    name,
                    tensor.grad(&grads).unwrap() - tensor.grad(&reference).unwrap(),
                );
            }
            let router = moe.router.weight.val();
            check(
                "router",
                (router.grad(&grads).unwrap() - router.grad(&reference).unwrap()).unsqueeze_dim(0),
            );
        }
    }

    #[test]
    fn tied_routes_keep_every_token_and_both_gradients() {
        let dev = Device::flex().autodiff();
        let t = 129;
        let m = 2 * t;
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        cfg.context = t;
        cfg.d = 4;
        cfg.heads = 1;
        cfg.expert_width = 1;
        let mut targets = vec![1; m];
        targets[0] = cfg.bos_id;
        let layout = DocumentLayout::build(
            &vec![1; m],
            &targets,
            2,
            t,
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        for e in [4, 12] {
            // Dense tiles and packed dispatch with nonempty padding.
            cfg.experts = e;
            let mut moe = RoutedExperts::new(&cfg, &dev);
            moe.up = Initializer::Constant { value: 0.25 }.init([e, 4, 1], &dev);
            let mut down = vec![0.0f32; e * 4];
            down[0] = 1.0;
            down[4] = 3.0;
            moe.down = Param::from_tensor(
                Tensor::<3>::from_data(TensorData::new(down, [e, 1, 4]), &dev).require_grad(),
            );
            // All logits tie at x = [1, 1, 1, 1]. Changing x[0] routes to experts 2 and 3.
            let mut router = vec![0.0f32; 4 * e];
            for id in [2, 3] {
                router[id] = 1.0;
                router[e + id] = -1.0;
            }
            moe.router.weight = Param::from_tensor(
                Tensor::<2>::from_data(TensorData::new(router, [4, e]), &dev).require_grad(),
            );
            let load = MoeLoadState::new(e, &dev);
            let x = Tensor::<3>::ones([2, t, 4], &dev).require_grad();
            let (out, counts) = moe.forward(x.clone(), &load, &layout, false);
            let counts = counts.into_data().try_into_vec::<f32>().unwrap();
            assert_eq!(counts[..2], [(m - 1) as f32; 2]);
            assert!(counts[2..].iter().all(|&n| n == 0.0));
            let y = out.clone().into_data().try_into_vec::<f32>().unwrap();
            assert!(
                y.as_chunks::<4>()
                    .0
                    .iter()
                    .all(|&row| row == [4.0, 0.0, 0.0, 0.0])
            );

            let grads = out.sum().backward();
            let dx = x
                .grad(&grads)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            assert!(dx.iter().all(|&v| v == 2.0));
            let dw = moe
                .router
                .weight
                .val()
                .grad(&grads)
                .unwrap()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap();
            for row in dw.chunks_exact(e) {
                assert_eq!(row[..2], [-(m as f32), m as f32]);
                assert!(row[2..].iter().all(|&v| v == 0.0));
            }

            // Change the tile ownership using only the second batch row.
            let changed = Tensor::<3>::ones([2, t, 4], &dev)
                .slice_assign([1..2, 0..t, 0..1], Tensor::<3>::full([1, t, 1], 2.0, &dev));
            let (out, _) = moe.forward(changed, &load, &layout, false);
            let changed = out.into_data().try_into_vec::<f32>().unwrap();
            assert_eq!(changed[..t * 4], y[..t * 4]);
            assert!(changed[t * 4..].iter().all(|&v| v == 0.0));

            let large = Tensor::<3>::full([2, t, 4], 256.0, &dev);
            let (out, _) = moe.forward(large, &load, &layout, true);
            let y = out.into_data().try_into_vec::<f32>().unwrap();
            let expected = [262144.0, 0.0, 0.0, 0.0];
            assert!(y.as_chunks::<4>().0.iter().all(|&row| row == expected));
        }
    }

    #[test]
    fn bounded_relu2_clamps_routed_experts_in_f32_and_f16() {
        let dev = Device::flex().autodiff();
        let t = 129;
        let m = 2 * t;
        let mut cfg = KoraConfig::mini(ArchMode::Full).with_bounded_relu2(true);
        cfg.context = t;
        cfg.d = 4;
        cfg.heads = 1;
        cfg.expert_width = 1;
        let layout = DocumentLayout::build(
            &vec![1; m],
            &vec![1; m],
            2,
            t,
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        for e in [4, 12] {
            cfg.experts = e;
            let mut moe = RoutedExperts::new(&cfg, &dev);
            assert!(moe.bounded_relu2);
            moe.up = Initializer::Constant { value: 1.0 }.init([e, 4, 1], &dev);
            moe.down = Initializer::Constant { value: 1.0 }.init([e, 1, 4], &dev);
            moe.router = AmpLinear::zeros(4, e, false, &dev);
            let load = MoeLoadState::new(e, &dev);
            for amp in [AmpPrecision::F32, AmpPrecision::F16] {
                // Input sum is 4 * 25 = 100 > 16 -> clamped to 16 -> u^2 = 256 -> * 2.0 = 512.
                let x = Tensor::<3>::full([2, t, 4], 25.0, &dev).require_grad();
                let (out, _) = moe.forward(x.clone(), &load, &layout, amp);
                let y = out.clone().into_data().try_into_vec::<f32>().unwrap();
                assert!(y.iter().all(|&v| v == 512.0));
                let dx = x
                    .grad(&out.sum().backward())
                    .unwrap()
                    .into_data()
                    .try_into_vec::<f32>()
                    .unwrap();
                assert!(dx.iter().all(|&v| v == 0.0));
            }
        }
    }

    #[test]
    fn fine_moe_24x144_top4_forward_backward_finite_and_causal() {
        let dev = Device::flex().autodiff();
        dev.seed(7041);

        // Part 1: Full Arena 25M Paper 06 shape (d=256, 24x144 Top-4) forward, backward, causality.
        let b = 2usize;
        let t = 16usize;
        let m = b * t;
        let cfg = KoraConfig::arena_25m(ArchMode::Full, t)
            .with_vstack(true)
            .with_fine_moe_top4();
        cfg.validate();
        assert_eq!(
            (cfg.d, cfg.experts, cfg.expert_width, cfg.top_k),
            (256, 24, 144, 4)
        );
        let moe = RoutedExperts::new(&cfg, &dev);
        let mut load = MoeLoadState::new(cfg.experts, &dev);
        load.bias = Tensor::random([cfg.experts], Distribution::Uniform(-0.01, 0.01), &dev);
        let mut targets = vec![1u32; m];
        targets[0] = cfg.bos_id;
        targets[t] = cfg.bos_id;
        let layout = DocumentLayout::build(
            &targets,
            &targets,
            b,
            t,
            cfg.bos_id,
            cfg.vocab as u32,
            &RopeTable::new(&cfg),
            &dev,
        );
        let x = Tensor::<3>::random([b, t, cfg.d], Distribution::Uniform(-0.5, 0.5), &dev)
            .require_grad();
        let (out, counts) = moe.forward(x.clone(), &load, &layout, AmpPrecision::F32);
        let out_v = out.clone().into_data().try_into_vec::<f32>().unwrap();
        assert!(out_v.iter().all(|v| v.is_finite()));
        assert!(out_v.iter().any(|&v| v.abs() > 1e-6));
        let counts_v = counts.into_data().try_into_vec::<f32>().unwrap();
        let valid_tokens = (m - 2) as f32;
        assert_eq!(counts_v.iter().sum::<f32>(), 4.0 * valid_tokens);

        let grads = (out.clone() * x.clone().detach()).sum().backward();
        for (name, grad_vals) in [
            (
                "dx",
                x.grad(&grads)
                    .unwrap()
                    .into_data()
                    .try_into_vec::<f32>()
                    .unwrap(),
            ),
            (
                "d_up",
                moe.up
                    .val()
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .try_into_vec::<f32>()
                    .unwrap(),
            ),
            (
                "d_down",
                moe.down
                    .val()
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .try_into_vec::<f32>()
                    .unwrap(),
            ),
            (
                "d_router",
                moe.router
                    .weight
                    .val()
                    .grad(&grads)
                    .unwrap()
                    .into_data()
                    .try_into_vec::<f32>()
                    .unwrap(),
            ),
        ] {
            assert!(
                grad_vals.iter().all(|v| v.is_finite()),
                "{name} contains non-finite values"
            );
            assert!(
                grad_vals.iter().any(|&v| v.abs() > 1e-7),
                "{name} is unexpectedly all-zero"
            );
        }

        // Strict token-wise causality: perturbing the final position must not affect 0..t-1.
        let mut x_pert = x.clone().detach();
        let bump = Tensor::<3>::full([b, 1, cfg.d], 1.5f32, &dev);
        x_pert = x_pert.slice_assign([0..b, t - 1..t, 0..cfg.d], bump);
        let (out_pert, _) = moe.forward(x_pert, &load, &layout, AmpPrecision::F32);
        let prefix_diff = (out.slice([0..b, 0..t - 1, 0..cfg.d])
            - out_pert.slice([0..b, 0..t - 1, 0..cfg.d]))
        .abs()
        .max()
        .into_scalar::<f32>();
        assert_eq!(prefix_diff, 0.0, "future perturbation leaked into prefix");

        // Part 2: Packed `pack_rows` path (m > 256) with E=24, top_k=4 matches `dense_reference`.
        let m_pack = 260usize;
        let mut pcfg = KoraConfig::mini(ArchMode::Full);
        pcfg.context = m_pack / 2;
        pcfg.d = 8;
        pcfg.experts = 24;
        pcfg.expert_width = 12;
        pcfg.top_k = 4;
        let pmoe = RoutedExperts::new(&pcfg, &dev);
        let mut pload = MoeLoadState::new(pcfg.experts, &dev);
        pload.bias = Tensor::random([pcfg.experts], Distribution::Uniform(-0.005, 0.005), &dev);
        let mut ptargets = vec![1u32; m_pack];
        for pos in (0..m_pack).step_by(19) {
            ptargets[pos] = pcfg.bos_id;
        }
        let playout = DocumentLayout::build(
            &ptargets,
            &ptargets,
            2,
            m_pack / 2,
            pcfg.bos_id,
            pcfg.vocab as u32,
            &RopeTable::new(&pcfg),
            &dev,
        );
        let px = Tensor::<3>::random(
            [2, m_pack / 2, pcfg.d],
            Distribution::Uniform(-1.0, 1.0),
            &dev,
        )
        .require_grad();
        let backward = |y: &Tensor<3>| {
            ((y.clone() * px.clone().detach()).sum() / (m_pack as f32).sqrt()).backward()
        };
        let (pout, pcounts) = pmoe.forward(px.clone(), &pload, &playout, AmpPrecision::F32);
        let pgrads = backward(&pout);
        let (pref_out, pref_counts) = dense_reference(
            &pmoe,
            px.clone(),
            &pload,
            &ptargets,
            pcfg.bos_id,
            AmpPrecision::F32,
        );
        let pref_grads = backward(&pref_out);
        assert_eq!(
            pcounts.into_data().try_into_vec::<f32>().unwrap(),
            pref_counts
        );
        let check = |name: &str, diff: Tensor<3>| {
            let err = diff.abs().max().into_scalar::<f32>();
            assert!(err < 1e-5, "packed top4 {name} max error {err}");
        };
        check("output", pout - pref_out);
        for (name, tensor) in [
            ("input", px),
            ("up", pmoe.up.val()),
            ("down", pmoe.down.val()),
        ] {
            check(
                name,
                tensor.grad(&pgrads).unwrap() - tensor.grad(&pref_grads).unwrap(),
            );
        }
        let router = pmoe.router.weight.val();
        check(
            "router",
            (router.grad(&pgrads).unwrap() - router.grad(&pref_grads).unwrap()).unsqueeze_dim(0),
        );
    }
}
