//! Kora shape contract and closed-form stored/active parameter counts.

pub const EPS: f64 = 1e-5;
pub const EPS_F32: f32 = 1e-5;
pub const MOE_PAD_ROWS: usize = 256;
pub const MAX_MOE_TOP_K: usize = 8;
pub const KDA_RANK: usize = 32;
pub const BOS_ID: u16 = 16_384;
pub const VOCAB_SIZE: usize = 16_385;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KoraArch {
    /// Complete Kora v3.0: mHC2 + Canon4 + Gated GQA + DepthRoute + DepthBackout
    /// + SkipHashEngram + SharedSemBank (LatinXOR) + Top-2 MoE + DualCopyDoc/Witness + E2 AdaSemReg.
    Full,
    /// Kora trunk only: mHC2 + Canon4 + Gated GQA + DepthRoute + ReLU^2 FFN (no Engram/SemBank/CopyDoc).
    Trunk,
    /// Minimal 1-stream GQA + Partial RoPE + QK-RMSNorm + ReLU^2 FFN baseline.
    Dense,
}

#[derive(Clone, Debug)]
pub struct KoraConfig {
    pub arch: KoraArch,
    pub vocab: usize,
    pub output_vocab: usize,
    pub bos_id: u32,
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv: usize,
    pub context: usize,
    pub theta: f32,
    pub dense_layers: usize,
    pub routed_sites_list: Vec<usize>,
    pub ff: usize,
    pub shared: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_width: usize,
    // SkipHashEngram N2 (4 salted slices per table)
    pub bi: usize,
    pub tri: usize,
    pub mem: usize,
    pub static_layers: Vec<usize>,
    // SharedSemBank LatinXOR
    pub readers: Vec<usize>,
    pub sem_heads: usize,
    pub sem_side: usize,
    pub sem_key: usize,
    pub sem_value: usize,
    pub sem_lambda: f32,
    // DepthRoute & Backout
    pub depth_stride: usize,
    // Regularization & loss weights
    pub dropout: f32,
    pub pointer_dropout: f32,
    pub base_anchor: f32,
    pub z_loss: f32,
    pub enable_e2_sigreg: bool,
    pub gentle_sem_floor: bool,
    /// Enable Wave 14/15 champion architectural stack (`V1_DeepPyramidFFN` + `V2_StreamMatchedSem`
    /// + `V3_DualBandEngram` + `V4_MultiAnchorValRoute` + `V5_BilinearCopyVerify`).
    pub vstack: bool,
    /// Optional per-layer FFN width overrides (used by `V1_DeepPyramidFFN` and v4.0 mod-64 presets).
    pub layer_ff_widths: Option<Vec<usize>>,
    /// Enable SO(2) orthogonal 2-stream residual mixing (`mHC-Ortho`, zero extra parameters).
    pub mhc_ortho: bool,
    /// Enable bounded `ReLU^2` (`min(relu(h), 16.0)^2`) in dense FFN and routed experts.
    pub bounded_relu2: bool,
    /// Enable Paper 05 Kora-Hybrid (3:1 Grouped Gated DeltaNet + global GQA attention).
    pub hybrid_deltanet: bool,
    /// Enable Paper 09 iso-stored recurrent core (`Kora-Loop`: runs middle core blocks 2x at
    /// identical stored weights, increasing effective depth by 50%).
    pub loop_core: bool,
    /// Number of middle-core passes when `loop_core` is enabled (`2` = 18L, `3` = 24L on Arena).
    pub loop_passes: usize,
    /// Paper 13 (v4.5): Channel-wise Kimi Delta Attention (KDA) rank-32 forget gate in DeltaNet layers.
    pub deltanet_kda: bool,
    /// Paper 15 Option A2 (v4.5): Two shared global KV banks (`L3/L7` + `Loop2/3` reuse) on Hybrid global GQA layers.
    pub shared_global_kv: bool,
    /// Qwen3.5 / Gemma 4 (v4.5): Zero-centered RMSNorm `(1 + delta) * x / rms(x)` with zero-initialized gains.
    pub zero_centered_rms: bool,
    /// Paper 16 (v5.0 Lean): Omit `SharedSemBank` + semantic readers (and E2) while preserving Full trunk, Engram, MoE and DualCopyDoc.
    pub no_sembank: bool,
    /// Reinvest the semantic budget in dense and shared FFNs.
    pub lean_isoparam: bool,
    pub adaptive_loop: bool,
    pub adaptive_prior_beta: f32,
    pub adaptive_prior_tau: f32,
    pub adaptive_exit_threshold: f32,
}

impl KoraConfig {
    /// Small production-path proxy (exact match to `config_510m.mini_510m()`):
    /// exercises 5 depth anchors, 3 semantic readers, 2 static engram sites, MoE, and DualCopyDoc.
    pub fn mini(arch: KoraArch) -> Self {
        Self {
            arch,
            vocab: 128,
            output_vocab: 128,
            routed_sites_list: vec![2, 3, 4],
            bos_id: 0,
            d: 64,
            layers: 5,
            heads: 2,
            kv: 1,
            context: 128,
            theta: 500_000.0,
            dense_layers: 2,
            ff: 192,
            shared: 64,
            experts: 4,
            top_k: 2,
            expert_width: 64,
            bi: 64,
            tri: 64,
            mem: 16,
            static_layers: vec![1, 3],
            readers: vec![1, 2, 3],
            sem_heads: 2,
            sem_side: 8,
            sem_key: 32,
            sem_value: 16,
            sem_lambda: 0.5,
            depth_stride: 1,
            dropout: 0.0,
            pointer_dropout: 0.0,
            base_anchor: 0.08,
            z_loss: 1e-4,
            enable_e2_sigreg: arch == KoraArch::Full,
            gentle_sem_floor: true,
            vstack: false,
            layer_ff_widths: None,
            mhc_ortho: false,
            bounded_relu2: false,
            hybrid_deltanet: false,
            loop_core: false,
            loop_passes: 1,
            deltanet_kda: false,
            shared_global_kv: false,
            zero_centered_rms: false,
            no_sembank: false,
            lean_isoparam: false,
            adaptive_loop: false,
            adaptive_prior_beta: 0.05,
            adaptive_prior_tau: 1.0,
            adaptive_exit_threshold: 0.5,
        }
    }

    /// 25M-class scale arena topology (`d=256, L=12, H=4, KV=2, V=16385, BOS=16384`).
    pub fn arena_25m(arch: KoraArch, context: usize) -> Self {
        Self {
            arch,
            vocab: VOCAB_SIZE,
            output_vocab: 16_384,
            routed_sites_list: vec![2, 3, 4, 5, 6, 7, 8, 9],
            bos_id: BOS_ID as u32,
            d: 256,
            layers: 12,
            heads: 4,
            kv: 2,
            context,
            theta: 50_000.0,
            dense_layers: 2,
            ff: 576,
            shared: 288,
            experts: 12,
            top_k: 2,
            expert_width: 288,
            bi: 20_480,
            tri: 20_480,
            mem: 32,
            static_layers: vec![1, 10],
            readers: vec![3, 6, 9],
            sem_heads: 4,
            sem_side: 64,
            sem_key: 32,
            sem_value: 32,
            sem_lambda: 0.5,
            depth_stride: 3,
            dropout: 0.15,
            pointer_dropout: 0.10,
            base_anchor: 0.08,
            z_loss: 1e-4,
            enable_e2_sigreg: arch == KoraArch::Full,
            gentle_sem_floor: true,
            vstack: false,
            layer_ff_widths: None,
            mhc_ortho: false,
            bounded_relu2: false,
            hybrid_deltanet: false,
            loop_core: false,
            loop_passes: 1,
            deltanet_kda: false,
            shared_global_kv: false,
            zero_centered_rms: false,
            no_sembank: false,
            lean_isoparam: false,
            adaptive_loop: false,
            adaptive_prior_beta: 0.05,
            adaptive_prior_tau: 1.0,
            adaptive_exit_threshold: 0.5,
        }
    }

    /// Native 32K vocabulary, 64-wide heads and aligned FFN/expert projections.
    pub fn kora_150m(arch: KoraArch, context: usize) -> Self {
        Self {
            vocab: 32_768,
            output_vocab: 32_768,
            bos_id: 0,
            theta: 500_000.0,
            d: 512,
            heads: 8,
            routed_sites_list: (2..12).collect(),
            ff: 1280,
            shared: 512,
            experts: 16,
            expert_width: 640,
            bi: 65_536,
            tri: 65_536,
            dropout: 0.0,
            pointer_dropout: 0.0,
            ..Self::arena_25m(arch, context)
        }
    }
    /// Exact flagship `510M-A160M` topology (`510,419,501` stored / `160,064,045` active).
    pub fn flagship_510m(arch: KoraArch, context: usize) -> Self {
        Self {
            arch,
            vocab: 32_768,
            output_vocab: 32_768,
            routed_sites_list: (2..14).collect(),
            bos_id: 0,
            d: 768,
            layers: 14,
            heads: 12,
            kv: 4,
            context,
            theta: 500_000.0,
            dense_layers: 2,
            ff: 3_168,
            shared: 1_440,
            experts: 24,
            top_k: 2,
            expert_width: 864,
            bi: 262_144,
            tri: 262_144,
            mem: 64,
            static_layers: vec![1, 10],
            readers: vec![3, 7, 10],
            sem_heads: 4,
            sem_side: 128,
            sem_key: 32,
            sem_value: 128,
            sem_lambda: 0.5,
            depth_stride: 3,
            dropout: 0.15,
            pointer_dropout: 0.10,
            base_anchor: 0.08,
            z_loss: 1e-4,
            enable_e2_sigreg: arch == KoraArch::Full,
            gentle_sem_floor: true,
            vstack: false,
            layer_ff_widths: None,
            mhc_ortho: false,
            bounded_relu2: false,
            hybrid_deltanet: false,
            loop_core: false,
            loop_passes: 1,
            deltanet_kda: false,
            shared_global_kv: false,
            zero_centered_rms: false,
            no_sembank: false,
            lean_isoparam: false,
            adaptive_loop: false,
            adaptive_prior_beta: 0.05,
            adaptive_prior_tau: 1.0,
            adaptive_exit_threshold: 0.5,
        }
    }

    /// True for the v3.0 Arena 25M topology (`12x288` Top-2 or iso-active `24x144` Top-4 routed
    /// experts), which uses the parameter-neutral V1 odd pyramid (`443` at L1) and folded post-norm
    /// tail under `vstack`.
    pub fn is_arena_v3(&self) -> bool {
        self.d == 256 && self.layers == 12 && self.experts * self.expert_width == 12 * 288
    }

    /// Arena V1 reserves four L1 units for V2 and one more for V3.
    pub fn with_vstack(mut self, enabled: bool) -> Self {
        self.vstack = enabled;
        if self.is_arena_v3() {
            self.layer_ff_widths =
                enabled.then(|| vec![576, 443, 224, 224, 224, 224, 256, 384, 416, 416, 608, 608]);
        }
        self
    }

    /// Iso-active fine-grained MoE transformation (Paper 06): splits each routed expert in half
    /// and doubles both `experts` and `top_k` (`12x288 Top-2 -> 24x144 Top-4`,
    /// `24x864 Top-2 -> 48x432 Top-4`). Preserves stored expert weights (`E * W`) and active
    /// routed width (`top_k * W`), adding only `E * D` router weights per routed layer.
    pub fn with_fine_moe_top4(mut self) -> Self {
        assert!(
            self.top_k == 2 && self.expert_width.is_multiple_of(2) && self.expert_width >= 2,
            "with_fine_moe_top4 requires top_k == 2 and even expert_width >= 2, got top_k={} expert_width={}",
            self.top_k,
            self.expert_width
        );
        self.experts *= 2;
        self.expert_width /= 2;
        self.top_k *= 2;
        self
    }

    pub fn with_mhc_ortho(mut self, enabled: bool) -> Self {
        self.mhc_ortho = enabled;
        self
    }

    pub fn with_bounded_relu2(mut self, enabled: bool) -> Self {
        self.bounded_relu2 = enabled;
        self
    }

    pub fn with_hybrid_deltanet(mut self, enabled: bool) -> Self {
        self.hybrid_deltanet = enabled;
        self
    }

    pub fn with_loop_core(mut self, enabled: bool) -> Self {
        self.loop_core = enabled;
        self.loop_passes = if enabled { self.loop_passes.max(2) } else { 1 };
        self
    }

    pub fn with_loop_passes(mut self, passes: usize) -> Self {
        assert!(passes >= 1, "loop_passes must be >= 1");
        self.loop_passes = passes;
        self.loop_core = passes > 1;
        self
    }

    /// Paper 13 (v4.5): Enable channel-wise Kimi Delta Attention (rank-32 forget projection).
    pub fn with_deltanet_kda(mut self, enabled: bool) -> Self {
        self.deltanet_kda = enabled;
        if enabled {
            self.hybrid_deltanet = true;
        }
        self
    }

    /// Paper 15 Option A2 (v4.5): Enable two shared global KV banks (`L3/L7` + Loop reuse).
    pub fn with_shared_global_kv(mut self, enabled: bool) -> Self {
        self.shared_global_kv = enabled;
        if enabled {
            self.hybrid_deltanet = true;
        }
        self
    }

    /// Qwen3.5 / Gemma 4 (v4.5): Enable zero-centered RMSNorm `(1 + delta) * x / rms(x)`.
    pub fn with_zero_centered_rms(mut self, enabled: bool) -> Self {
        self.zero_centered_rms = enabled;
        self
    }

    /// Paper 16 (v5.0 Lean): Disable E2 AdaSemReg loss while preserving optimizer v3.0 dynamics.
    pub fn with_no_e2(mut self) -> Self {
        self.enable_e2_sigreg = false;
        self
    }

    /// Paper 16 (v5.0 Lean): Remove SharedSemBank + semantic readers (+ E2) from Full model.
    pub fn with_no_sembank(mut self, enabled: bool) -> Self {
        self.no_sembank = enabled;
        if enabled {
            self.readers.clear();
            self.enable_e2_sigreg = false;
        }
        self
    }

    pub fn with_lean_isoparam(mut self, enabled: bool) -> Self {
        self.lean_isoparam = enabled;
        if enabled {
            self = self.with_no_sembank(true);
        }
        self
    }

    // Keep the original pyramid intact regardless of builder order.
    fn lean_width_delta(&self) -> usize {
        if !self.lean_isoparam {
            return 0;
        }
        match (self.d, self.layers) {
            (64, 5) => 32,
            (768, 14) => 448,
            _ => 128,
        }
    }

    pub fn with_adaptive_loop(mut self, enabled: bool) -> Self {
        self.adaptive_loop = enabled;
        self
    }

    /// True for recurrent Grouped Gated DeltaNet layers in Paper 05 Kora-Hybrid (3:1 ratio).
    /// Arena (`L=12`): globals at `{3, 7, 11}`, DeltaNet at the other 9 layers.
    /// Flagship (`L=14`): globals at `{3, 7, 11, 13}`, DeltaNet at the other 10 layers.
    pub fn is_deltanet_layer(&self, layer_idx: usize) -> bool {
        self.hybrid_deltanet && !(layer_idx + 1).is_multiple_of(4) && layer_idx + 1 < self.layers
    }

    /// Paper 15 Option A2 global KV bank owner for a physical global GQA layer.
    /// Returns `None` when `shared_global_kv` is disabled or on DeltaNet layers.
    /// When enabled on Hybrid models: the first two global GQA layers (`L3` and `L7` on Arena/Flagship)
    /// own their banks (`Some(layer_idx)`), and any higher global layer (`L11`, `L13`, ...) reads the
    /// second bank (`Some(globals[1])`). Repeated `Kora-Loop` visits read the first-visit owner.
    pub fn global_kv_owner(&self, layer_idx: usize) -> Option<usize> {
        if !self.shared_global_kv || !self.hybrid_deltanet || self.is_deltanet_layer(layer_idx) {
            return None;
        }
        let mut globals = (0..self.layers).filter(|&i| !self.is_deltanet_layer(i));
        let first = globals.next()?;
        let second = globals.next().unwrap_or(first);
        if layer_idx <= second {
            Some(layer_idx)
        } else {
            Some(second)
        }
    }

    /// True when a physical global GQA layer never writes its own KV (reads an earlier donor bank).
    pub fn is_shared_kv_reader(&self, layer_idx: usize) -> bool {
        self.global_kv_owner(layer_idx)
            .is_some_and(|owner| owner != layer_idx)
    }

    /// The remaining gains are fixed to one by the Arena FoldedNorm.
    pub fn post_width(&self, layer: usize) -> usize {
        if self.vstack && self.is_arena_v3() {
            self.d - [0, 0, 0, 42, 142, 141, 6, 0, 0, 0, 0, 101][layer]
        } else {
            self.d
        }
    }

    pub fn block_ff_width(&self, layer_idx: usize) -> usize {
        self.ff_width(layer_idx, self.is_routed(layer_idx))
    }

    fn ff_width(&self, layer_idx: usize, routed: bool) -> usize {
        self.lean_width_delta()
            + if let Some(ref widths) = self.layer_ff_widths {
                widths[layer_idx]
            } else if routed {
                self.shared
            } else {
                self.ff
            }
    }

    pub fn with_lean_v5(self, enabled: bool) -> Self {
        self.with_no_sembank(enabled)
    }

    pub fn with_lean_v5_isoparam(self, enabled: bool) -> Self {
        self.with_lean_isoparam(enabled)
    }

    /// Width of the non-expert FFN executed at this layer (shared on routed sites).
    pub fn layer_ffn_width(&self, layer: usize) -> usize {
        self.block_ff_width(layer)
    }

    pub fn layer_shared_width(&self, layer: usize) -> usize {
        self.ff_width(layer, true)
    }

    pub fn is_moe_layer(&self, layer: usize) -> bool {
        self.is_routed(layer)
    }

    pub fn is_engram_layer(&self, layer: usize) -> bool {
        self.arch == KoraArch::Full && self.static_layers.contains(&layer)
    }

    pub fn is_sem_layer(&self, layer: usize) -> bool {
        self.arch == KoraArch::Full && !self.no_sembank && self.readers.contains(&layer)
    }

    pub fn is_global_attn_layer(&self, layer: usize) -> bool {
        layer < self.layers && !self.is_deltanet_layer(layer)
    }

    /// Half-open range of the repeated dual-stream core.
    pub fn loop_layer_range(&self) -> Option<(usize, usize)> {
        let start = self.layers / 4;
        let end = self.layers - start;
        (self.arch != KoraArch::Dense && self.loop_core && self.loop_passes > 1 && start < end)
            .then_some((start, end))
    }

    pub fn effective_layers(&self) -> usize {
        self.layers
            + self
                .loop_layer_range()
                .map_or(0, |(start, end)| (end - start) * (self.loop_passes - 1))
    }

    pub fn validate(&self) -> Result<(), String> {
        macro_rules! require {
            ($condition:expr, $($message:tt)+) => {
                if !($condition) {return Err(format!($($message)+));}
            }
        }
        require!(
            self.d > 0 && self.layers > 0,
            "d and layers must be positive"
        );
        require!(self.context > 0, "context must be positive");
        require!(self.depth_stride > 0, "depth_stride must be positive");
        require!(
            self.ff > 0 && self.shared > 0,
            "ff and shared must be positive"
        );
        require!(
            self.vocab > 0 && (1..=self.vocab).contains(&self.output_vocab),
            "expected 0 < output_vocab <= vocab"
        );
        require!(
            (self.bos_id as usize) < self.vocab,
            "BOS outside vocabulary"
        );
        require!(
            self.output_vocab == self.vocab
                || (self.output_vocab == self.vocab - 1
                    && self.bos_id as usize == self.output_vocab),
            "only trailing BOS may be excluded from output"
        );
        for (name, sites) in [
            ("readers", &self.readers),
            ("static_layers", &self.static_layers),
            ("routed_sites_list", &self.routed_sites_list),
        ] {
            require!(
                sites.windows(2).all(|p| p[0] < p[1]) && sites.iter().all(|&i| i < self.layers),
                "{name} must contain strictly increasing layer indices below layers"
            );
        }
        require!(
            (0.0..1.0).contains(&self.dropout),
            "dropout must be in [0, 1)"
        );
        require!(
            (0.0..1.0).contains(&self.pointer_dropout),
            "pointer_dropout must be in [0, 1)"
        );
        if let Some(widths) = &self.layer_ff_widths {
            require!(widths.len() == self.layers, "wrong FFN width count");
            require!(widths.iter().all(|&w| w > 0), "FFN widths must be positive");
        }
        require!(
            self.heads != 0 && self.d.is_multiple_of(self.heads),
            "d must divide by heads"
        );
        require!(
            self.head().is_multiple_of(4),
            "head_dim must divide by 4 for split-half pRoPE"
        );
        require!(
            self.kv != 0 && self.heads.is_multiple_of(self.kv),
            "heads must divide by kv"
        );
        require!(
            self.dense_layers > 0 && self.dense_layers < self.layers,
            "need 0 < dense_layers < layers"
        );
        if self.deltanet_kda {
            require!(
                self.hybrid_deltanet,
                "deltanet_kda requires hybrid_deltanet"
            );
        }
        if self.shared_global_kv {
            require!(
                self.hybrid_deltanet && self.arch != KoraArch::Dense,
                "shared_global_kv requires hybrid_deltanet on Full/Trunk"
            );
        }
        require!(
            !self.lean_isoparam || self.no_sembank,
            "Lean-A requires no_sembank"
        );
        if self.adaptive_loop {
            require!(
                self.loop_core && self.loop_passes >= 2 && self.arch != KoraArch::Dense,
                "adaptive_loop requires a dual-stream loop core with at least two passes"
            );
        }
        require!(
            self.adaptive_prior_beta.is_finite() && self.adaptive_prior_beta >= 0.0,
            "adaptive_prior_beta must be finite and nonnegative"
        );
        require!(
            self.adaptive_prior_tau > 0.0 && self.adaptive_prior_tau <= 1.0,
            "adaptive_prior_tau must be in (0, 1]"
        );
        require!(
            self.adaptive_exit_threshold > 0.0 && self.adaptive_exit_threshold <= 1.0,
            "adaptive_exit_threshold must be in (0, 1]"
        );
        if self.no_sembank {
            require!(
                self.readers.is_empty() && !self.enable_e2_sigreg,
                "no_sembank requires empty readers and disabled E2"
            );
        }
        if self.arch == KoraArch::Full {
            require!(
                (1..=MAX_MOE_TOP_K).contains(&self.top_k) && self.experts >= self.top_k,
                "expected 1 <= top_k <= {} and experts >= top_k, got top_k={} experts={}",
                MAX_MOE_TOP_K,
                self.top_k,
                self.experts
            );
            require!(
                self.sem_side >= 4 && self.sem_side.is_power_of_two(),
                "LatinXOR requires power-of-two sem_side >= 4"
            );
            require!(self.sem_key >= 8, "sem_key must be >= 8");
            require!(self.mem.is_multiple_of(4), "mem must divide by 4");
            require!(
                self.anchors().len() >= 4,
                "DepthBackout requires at least 4 anchors"
            );
            require!(
                self.routed_sites_list
                    .iter()
                    .all(|&i| i >= self.dense_layers),
                "routed site inside dense prefix"
            );
            // Arena and the 150M tier use independent dense and routed active widths.
            if self.routed_sites_list.len() == self.layers - self.dense_layers
                && (self.d, self.layers) != (512, 12)
            {
                require!(
                    self.expert_width
                        .checked_mul(self.top_k)
                        .and_then(|n| n.checked_add(self.shared))
                        == Some(self.ff),
                    "routed width mismatch"
                );
            }
        }
        Ok(())
    }

    pub fn head(&self) -> usize {
        self.d / self.heads
    }

    pub fn is_routed(&self, layer_idx: usize) -> bool {
        self.arch == KoraArch::Full && self.routed_sites_list.contains(&layer_idx)
    }

    pub fn routed_sites(&self) -> Vec<usize> {
        if self.arch == KoraArch::Full {
            self.routed_sites_list.clone()
        } else {
            Vec::new()
        }
    }

    pub fn anchors(&self) -> Vec<usize> {
        (0..self.layers).step_by(self.depth_stride).collect()
    }

    /// Exact count for the selected architecture. Non-Full models have no
    /// sparse experts, semantic memory, static memory or pointer head.
    pub fn param_census(&self) -> (usize, usize) {
        if self.arch == KoraArch::Full {
            return self.expected_full_counts();
        }
        let (d, h) = (self.d, self.head());
        let g = self.kv * h;
        let dual = self.arch == KoraArch::Trunk;
        let mut stored = self.vocab * d + d;
        for i in 0..self.layers {
            stored += 2 * d * (d + g + self.block_ff_width(i)) + d + self.post_width(i) + 2 * h;
            if self.is_deltanet_layer(i) {
                stored += self.delta_gate_params();
            }
            if dual {
                stored += d * (24 + self.heads);
                if i > 0 {
                    stored += d + 1 + self.kv;
                    let anchors = i.div_ceil(self.depth_stride).min(3);
                    if self.vstack && anchors >= 2 {
                        stored += anchors * self.kv;
                    }
                }
            }
        }
        if dual {
            stored += 1 + 3 * usize::from(self.anchors().len() >= 4);
            stored +=
                d * usize::from(self.loop_core) + (2 * d + 1) * usize::from(self.adaptive_loop);
        }
        (stored, stored)
    }

    fn delta_gate_params(&self) -> usize {
        let g = self.kv * self.head();
        if self.deltanet_kda {
            self.d * KDA_RANK + KDA_RANK * g + g + self.d * self.kv
        } else {
            2 * self.d * self.kv + self.kv
        }
    }

    /// Closed-form exact parameter count matching `Config510M.expected_counts()` to the integer.
    pub fn expected_full_counts(&self) -> (usize, usize) {
        let d = self.d;
        let h = self.head();
        let g = self.kv * h;
        let n = self.sem_side;
        let a = self.sem_heads;
        let k = self.sem_key;
        let v = self.sem_value;
        let l = self.layers;
        let j = self.routed_sites_list.len();

        let att = 2 * d * d + 2 * d * g;
        let tied_vocab = self.vocab * d;
        let gqa_norm_gate = l * (att + 2 * d + 2 * h + d * self.heads);
        let mhc2 = l * 16 * d;
        let canon = l * 8 * d;
        let ffn = 2
            * d
            * (0..l)
                .map(|i| self.ff_width(i, self.routed_sites_list.contains(&i)))
                .sum::<usize>();
        let folded = (0..l).map(|i| d - self.post_width(i)).sum::<usize>();
        let routers = j * d * self.experts;
        let experts = j * self.experts * 2 * d * self.expert_width;
        let static_engram = (self.bi + self.tri) * self.mem;
        let static_gate = if self.vstack {
            2 * d + 2 + 2 * self.mem + 2
        } else {
            d + 2 * self.mem + 1
        };
        let static_injection = self.static_layers.len() * (static_gate + 2 * self.mem * d);
        let bank = if self.no_sembank {
            0
        } else {
            a * (n * n * v + 2 * n * k + 16 * n)
        };
        let read_and_gate = if self.vstack {
            2 * a * v + d * a + 2 * a + 2
        } else {
            a * v + d + a * v + 1
        };
        let readers = if self.no_sembank {
            0
        } else {
            self.readers.len() * (d + 2 * a * k * d + a + a * v * d + read_and_gate)
        };
        let anchor_logits = if self.vstack {
            (1..l)
                .map(|i| i.div_ceil(self.depth_stride).min(3))
                .filter(|&n| n >= 2)
                .sum::<usize>()
                * self.kv
        } else {
            0
        };
        let depth = (l - 1) * (d + 1 + self.kv) + anchor_logits;
        let final_backout = d + 4;
        let pointer = 3 * 64 * d + 2 * 64 + 6 + 4 + d + 65 + 1 + 1 + 4 * d + 4 + 2 + 3 + 1;

        let deltanet_layers = (0..l).filter(|&i| self.is_deltanet_layer(i)).count();
        let deltanet_gates = deltanet_layers * self.delta_gate_params();
        let loop_embed = if self.loop_core { d } else { 0 };

        let stored = tied_vocab + gqa_norm_gate + mhc2 + canon + ffn - folded
            + routers
            + experts
            + static_engram
            + static_injection
            + bank
            + readers
            + depth
            + final_backout
            + pointer
            + deltanet_gates
            + loop_embed
            + if self.adaptive_loop { 2 * d + 1 } else { 0 }
            + if self.vstack { 64 + 32 + 2 + 2 + 1 } else { 0 };
        let inactive = j * (self.experts - self.top_k) * 2 * d * self.expert_width;
        (stored, stored - inactive)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use KoraArch::*;

    fn hybrid(c: KoraConfig) -> KoraConfig {
        c.with_vstack(true)
            .with_deltanet_kda(true)
            .with_shared_global_kv(true)
            .with_zero_centered_rms(true)
            .with_loop_passes(2)
    }

    #[test]
    fn exact_full_counts() {
        for (base, original, v45, lean) in [
            (
                KoraConfig::mini(Full),
                (305_838, 256_686),
                (315_856, 266_704),
                (301_496, 252_344),
            ),
            (
                KoraConfig::arena_25m(Full, 1024),
                (25_427_085, 13_630_605),
                (25_543_693, 13_747_213),
                (25_485_795, 13_689_315),
            ),
            (
                KoraConfig::kora_150m(Full, 4096),
                (143_162_509, 51_412_109),
                (143_363_517, 51_613_117),
                (143_793_299, 52_042_899),
            ),
            (
                KoraConfig::flagship_510m(Full, 4096),
                (510_419_501, 160_064_045),
                (510_789_919, 160_434_463),
                (510_210_037, 159_854_581),
            ),
        ] {
            base.validate().unwrap();
            assert_eq!(base.param_census(), original);
            let cfg = hybrid(base);
            cfg.validate().unwrap();
            assert_eq!(cfg.param_census(), v45);
            let cfg = cfg.with_lean_v5_isoparam(true);
            cfg.validate().unwrap();
            assert_eq!(cfg.param_census(), lean);
            assert!(!cfg.enable_e2_sigreg && cfg.readers.is_empty());
            let extra = 2 * cfg.d + 1;
            assert_eq!(
                cfg.with_adaptive_loop(true).param_census(),
                (lean.0 + extra, lean.1 + extra)
            );
        }
    }

    #[test]
    fn mini_non_full() {
        for (arch, n) in [(Trunk, 202_124), (Dense, 193_536)] {
            let c = KoraConfig::mini(arch);
            c.validate().unwrap();
            assert_eq!(c.param_census(), (n, n));
            assert!(!c.is_moe_layer(2) && !c.is_engram_layer(1) && !c.is_sem_layer(1));
        }
    }

    #[test]
    fn shared_banks_and_loop() {
        for c in [
            KoraConfig::arena_25m(Full, 1024),
            KoraConfig::kora_150m(Full, 4096),
            KoraConfig::flagship_510m(Full, 4096),
        ] {
            assert_eq!(c.global_kv_owner(3), None);
            let c = hybrid(c);
            assert_eq!(c.loop_layer_range(), Some((3, c.layers - 3)));
            assert_eq!(c.effective_layers(), 2 * c.layers - 6);
            for i in 0..c.layers {
                let owner = match i {
                    3 => Some(3),
                    7 | 11 | 13 => Some(7),
                    _ => None,
                };
                assert_eq!(c.global_kv_owner(i), owner);
                assert_eq!(c.is_global_attn_layer(i), owner.is_some());
            }
        }
    }

    #[test]
    fn widths_and_validation() {
        let c = hybrid(KoraConfig::arena_25m(Full, 1024)).with_lean_v5_isoparam(true);
        assert_eq!(c.layer_ffn_width(1), 443 + 128);
        assert_eq!(c.layer_shared_width(3), 224 + 128);
        assert_eq!(c.post_width(3), 214);
        assert!(c.with_hybrid_deltanet(false).validate().is_err());
        assert!(
            KoraConfig::mini(Dense)
                .with_shared_global_kv(true)
                .validate()
                .is_err()
        );
        assert!(
            KoraConfig::mini(Full)
                .with_adaptive_loop(true)
                .validate()
                .is_err()
        );
        let mut c = KoraConfig::mini(Full);
        c.heads = 0;
        assert!(c.validate().is_err());
    }
}
