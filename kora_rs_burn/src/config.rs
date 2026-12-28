//! Shape contract, model presets, and exact closed-form parameter census for Kora v3.0.

use burn::tensor::{Device, FloatDType};

use crate::data::{BOS_ID, VOCAB_SIZE};

pub const EPS: f64 = 1e-5;
pub const EPS_F32: f32 = 1e-5;
/// Paper 13 low-rank channel-wise KDA forget projection bottleneck width.
pub const KDA_RANK: usize = 32;

/// Matmul operand precision. Master parameters and sensitive reductions stay FP32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmpPrecision {
    F32,
    F16,
    Bf16,
}

impl From<bool> for AmpPrecision {
    fn from(amp: bool) -> Self {
        if amp { Self::F16 } else { Self::F32 }
    }
}

impl AmpPrecision {
    pub fn operand(self) -> FloatDType {
        match self {
            Self::F32 => FloatDType::F32,
            Self::F16 => FloatDType::F16,
            Self::Bf16 => FloatDType::BF16,
        }
    }

    pub fn needs_scaler(self) -> bool {
        self == Self::F16
    }

    /// Parse an explicit mode. Resolve "auto" separately on the selected device.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            _ => Err(format!(
                "invalid precision {value:?}, expected f32, f16 or bf16"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
        }
    }

    pub fn resolve_auto(device: &Device) -> Self {
        // Device equality ignores autodiff and checkpointing wrappers.
        if device == &Device::flex() {
            Self::F32
        } else if device.supports_dtype(FloatDType::BF16) {
            Self::Bf16
        } else if device.supports_dtype(FloatDType::F16) {
            Self::F16
        } else {
            Self::F32
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchMode {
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
    pub arch: ArchMode,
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamCensus {
    pub stored: usize,
    pub active: usize,
    pub inactive: usize,
}

impl KoraConfig {
    /// Small production-path proxy (exact match to `config_510m.mini_510m()`):
    /// exercises 5 depth anchors, 3 semantic readers, 2 static engram sites, MoE, and DualCopyDoc.
    pub fn mini(arch: ArchMode) -> Self {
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
            enable_e2_sigreg: arch == ArchMode::Full,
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
    pub fn arena_25m(arch: ArchMode, context: usize) -> Self {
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
            enable_e2_sigreg: arch == ArchMode::Full,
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
    pub fn kora_150m(arch: ArchMode, context: usize) -> Self {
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

    /// Mod-64 hardware-aligned Kora v4.0 Arena 25M preset (`V4Preset::Arena25M`).
    /// Keeps `vocab=16385, output_vocab=16384, bos_id=16384` for 100% compatibility
    /// with the real `1 GiB unique` tokenizer and 4-domain held-out evaluation.
    pub fn arena_25m_v4(arch: ArchMode, context: usize) -> Self {
        Self {
            arch,
            vocab: VOCAB_SIZE,
            output_vocab: 16_384,
            routed_sites_list: vec![3, 4, 5, 6, 7, 8],
            bos_id: BOS_ID as u32,
            d: 256,
            layers: 12,
            heads: 4,
            kv: 2,
            context,
            theta: 50_000.0,
            dense_layers: 3,
            ff: 576,
            shared: 320,
            experts: 64,
            top_k: 2,
            expert_width: 64,
            bi: 3_072,
            tri: 3_072,
            mem: 256,
            static_layers: vec![1, 10],
            readers: vec![3, 6, 9],
            sem_heads: 2,
            sem_side: 64,
            sem_key: 64,
            sem_value: 64,
            sem_lambda: 0.5,
            depth_stride: 3,
            dropout: 0.15,
            pointer_dropout: 0.10,
            base_anchor: 0.08,
            z_loss: 1e-4,
            enable_e2_sigreg: arch == ArchMode::Full,
            gentle_sem_floor: true,
            vstack: true,
            layer_ff_widths: Some(vec![
                576, 448, 512, 320, 320, 384, 512, 576, 640, 640, 768, 768,
            ]),
            mhc_ortho: true,
            bounded_relu2: true,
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

    /// Exact flagship `510M-A160M` topology (`510,419,501` stored / `160,064,045` active).
    pub fn flagship_510m(arch: ArchMode, context: usize) -> Self {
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
            enable_e2_sigreg: arch == ArchMode::Full,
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

    /// Mod-64 hardware-aligned Kora v4.0 Flagship preset (`V4Preset::Flagship510M` widths
    /// with uniform `64 x 320` routed experts for fused CubeCL MoE dispatch).
    pub fn flagship_510m_v4(arch: ArchMode, context: usize) -> Self {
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
            ff: 3_200,
            shared: 2_560,
            experts: 64,
            top_k: 2,
            expert_width: 320,
            bi: 65_536,
            tri: 65_536,
            mem: 256,
            static_layers: vec![1, 10],
            readers: vec![3, 7, 10],
            sem_heads: 4,
            sem_side: 128,
            sem_key: 64,
            sem_value: 128,
            sem_lambda: 0.5,
            depth_stride: 3,
            dropout: 0.15,
            pointer_dropout: 0.10,
            base_anchor: 0.08,
            z_loss: 1e-4,
            enable_e2_sigreg: arch == ArchMode::Full,
            gentle_sem_floor: true,
            vstack: true,
            layer_ff_widths: Some(vec![
                3_200, 3_072, 2_048, 2_048, 2_048, 2_048, 2_560, 2_560, 2_560, 2_560, 3_264, 3_264,
                3_264, 3_264,
            ]),
            mhc_ortho: true,
            bounded_relu2: true,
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
    /// tail under `vstack`. (`arena_25m_v4` has `64 * 64 = 4096 != 3456` and stays false.)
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

    pub fn validate(&self) {
        assert!(
            self.d > 0 && self.layers > 0,
            "d and layers must be positive"
        );
        assert!(self.context > 0, "context must be positive");
        assert!(self.depth_stride > 0, "depth_stride must be positive");
        assert!(
            self.ff > 0 && self.shared > 0,
            "ff and shared must be positive"
        );
        assert!(
            self.vocab > 0 && (1..=self.vocab).contains(&self.output_vocab),
            "expected 0 < output_vocab <= vocab"
        );
        assert!((self.bos_id as usize) < self.vocab);
        assert!(
            self.output_vocab == self.vocab
                || (self.output_vocab == self.vocab - 1
                    && self.bos_id as usize == self.output_vocab)
        );
        for (name, sites) in [
            ("readers", &self.readers),
            ("static_layers", &self.static_layers),
            ("routed_sites_list", &self.routed_sites_list),
        ] {
            assert!(
                sites.windows(2).all(|p| p[0] < p[1]) && sites.iter().all(|&i| i < self.layers),
                "{name} must contain strictly increasing layer indices below layers"
            );
        }
        assert!(
            (0.0..1.0).contains(&self.dropout),
            "dropout must be in [0, 1)"
        );
        assert!(
            (0.0..1.0).contains(&self.pointer_dropout),
            "pointer_dropout must be in [0, 1)"
        );
        if let Some(widths) = &self.layer_ff_widths {
            assert_eq!(widths.len(), self.layers);
            assert!(widths.iter().all(|&w| w > 0));
        }
        assert!(
            self.heads != 0 && self.d.is_multiple_of(self.heads),
            "d must divide by heads"
        );
        assert!(
            self.head().is_multiple_of(4),
            "head_dim must divide by 4 for split-half pRoPE"
        );
        assert!(
            self.kv != 0 && self.heads.is_multiple_of(self.kv),
            "heads must divide by kv"
        );
        assert!(
            self.dense_layers > 0 && self.dense_layers < self.layers,
            "need 0 < dense_layers < layers"
        );
        if self.deltanet_kda {
            assert!(
                self.hybrid_deltanet,
                "deltanet_kda requires hybrid_deltanet"
            );
        }
        if self.shared_global_kv {
            assert!(
                self.hybrid_deltanet && self.arch != ArchMode::Dense,
                "shared_global_kv requires hybrid_deltanet on Full/Trunk"
            );
        }
        assert!(
            !self.lean_isoparam || self.no_sembank,
            "Lean-A requires no_sembank"
        );
        if self.adaptive_loop {
            assert!(
                self.loop_core && self.loop_passes >= 2 && self.arch != ArchMode::Dense,
                "adaptive_loop requires a dual-stream loop core with at least two passes"
            );
        }
        use crate::loop_adaptive::{AdaptiveLoopConfig, LoopExitMode};
        AdaptiveLoopConfig {
            mode: if self.adaptive_loop && self.loop_passes <= 3 {
                LoopExitMode::Packed
            } else {
                LoopExitMode::Fixed
            },
            max_passes: if self.adaptive_loop {
                self.loop_passes
            } else {
                1
            },
            prior_beta: self.adaptive_prior_beta,
            prior_tau: self.adaptive_prior_tau,
            exit_threshold: self.adaptive_exit_threshold,
            ..Default::default()
        }
        .validate()
        .expect("invalid adaptive loop settings");
        if self.no_sembank {
            assert!(
                self.readers.is_empty() && !self.enable_e2_sigreg,
                "no_sembank requires empty readers and disabled E2"
            );
        }
        if self.arch == ArchMode::Full {
            assert!(
                (1..=crate::kernels_moe::MAX_MOE_TOP_K).contains(&self.top_k)
                    && self.experts >= self.top_k,
                "expected 1 <= top_k <= {} and experts >= top_k, got top_k={} experts={}",
                crate::kernels_moe::MAX_MOE_TOP_K,
                self.top_k,
                self.experts
            );
            assert!(
                self.sem_side >= 4 && self.sem_side.is_power_of_two(),
                "LatinXOR requires power-of-two sem_side >= 4"
            );
            assert!(self.sem_key >= 8, "sem_key must be >= 8");
            assert!(self.mem.is_multiple_of(4), "mem must divide by 4");
            assert!(
                self.anchors().len() >= 4,
                "DepthBackout requires at least 4 anchors"
            );
            assert!(
                self.routed_sites_list
                    .iter()
                    .all(|&i| i >= self.dense_layers)
            );
            // Arena and the 150M tier use independent dense and routed active widths.
            if self.routed_sites_list.len() == self.layers - self.dense_layers
                && (self.d, self.layers) != (512, 12)
            {
                assert_eq!(self.shared + self.top_k * self.expert_width, self.ff);
            }
        }
    }

    pub fn head(&self) -> usize {
        self.d / self.heads
    }

    pub fn is_routed(&self, layer_idx: usize) -> bool {
        self.arch == ArchMode::Full && self.routed_sites_list.contains(&layer_idx)
    }

    pub fn routed_sites(&self) -> Vec<usize> {
        if self.arch == ArchMode::Full {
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
    pub fn param_census(&self) -> ParamCensus {
        if self.arch == ArchMode::Full {
            return self.expected_full_counts();
        }
        let (d, h) = (self.d, self.head());
        let g = self.kv * h;
        let dual = self.arch == ArchMode::Trunk;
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
        ParamCensus {
            stored,
            active: stored,
            inactive: 0,
        }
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
    pub fn expected_full_counts(&self) -> ParamCensus {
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
        ParamCensus {
            stored,
            active: stored - inactive,
            inactive,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v5_census_matches_live_modules() {
        for arch in [ArchMode::Full, ArchMode::Trunk, ArchMode::Dense] {
            let mut cfg = KoraConfig::mini(arch)
                .with_vstack(true)
                .with_lean_isoparam(true)
                .with_deltanet_kda(true);
            if arch != ArchMode::Dense {
                cfg = cfg.with_loop_passes(3).with_adaptive_loop(true);
            }
            let model = crate::model::KoraModel::new(&cfg, &Device::flex());
            assert_eq!(cfg.param_census(), model.census());
        }
    }

    #[test]
    fn v5_150m_and_lean_census() {
        let c = KoraConfig::kora_150m(ArchMode::Full, 4096);
        c.validate();
        assert_eq!(
            (c.vocab, c.output_vocab, c.bos_id, c.head()),
            (32768, 32768, 0, 64)
        );
        assert_eq!(c.routed_sites(), (2..12).collect::<Vec<_>>());
        for width in [
            c.d,
            c.kv * c.head(),
            c.ff,
            c.shared,
            c.expert_width,
            c.output_vocab,
        ] {
            assert_eq!(width % 64, 0);
        }
        assert_eq!(
            c.param_census(),
            ParamCensus {
                stored: 143_162_509,
                active: 51_412_109,
                inactive: 91_750_400
            }
        );
        for (base, extra, freed, added) in [
            (KoraConfig::mini(ArchMode::Full), 32, 34_840, 20_480),
            (
                KoraConfig::arena_25m(ArchMode::Full, 1024),
                128,
                844_330,
                786_432,
            ),
            (c, 128, 1_143_082, 1_572_864),
            (
                KoraConfig::flagship_510m(ArchMode::Full, 4096),
                448,
                10_213_674,
                9_633_792,
            ),
        ] {
            let full = base.clone().with_vstack(true);
            let lean = full.clone().with_lean_isoparam(true);
            lean.validate();
            assert!(lean.no_sembank && !lean.enable_e2_sigreg && lean.readers.is_empty());
            let reverse = base.with_lean_isoparam(true).with_vstack(true);
            for i in 0..full.layers {
                assert_eq!(lean.block_ff_width(i), full.block_ff_width(i) + extra);
                assert_eq!(lean.block_ff_width(i), reverse.block_ff_width(i));
                assert_eq!(lean.post_width(i), full.post_width(i));
            }
            let a = full.param_census();
            let b = lean.param_census();
            assert_eq!(b.active, a.active - freed + added);
            assert_eq!(b.stored, a.stored - freed + added);
            let adaptive = lean.with_loop_passes(3).with_adaptive_loop(true);
            adaptive.validate();
            assert_eq!(adaptive.param_census().active, b.active + 3 * full.d + 1);
        }
    }

    #[test]
    fn all_presets_validate() {
        for arch in [ArchMode::Full, ArchMode::Trunk, ArchMode::Dense] {
            let mini = KoraConfig::mini(arch);
            assert!(!mini.mhc_ortho && !mini.bounded_relu2);
            mini.validate();
            let a3 = KoraConfig::arena_25m(arch, 1024);
            assert!(!a3.mhc_ortho && !a3.bounded_relu2);
            a3.validate();
            KoraConfig::arena_25m(arch, 1024)
                .with_vstack(true)
                .validate();
            let f3 = KoraConfig::flagship_510m(arch, 4096);
            assert!(!f3.mhc_ortho && !f3.bounded_relu2);
            f3.validate();
            let a4 = KoraConfig::arena_25m_v4(arch, 1024);
            assert!(a4.mhc_ortho && a4.bounded_relu2 && a4.vstack);
            a4.validate();
            let f4 = KoraConfig::flagship_510m_v4(arch, 4096);
            assert!(f4.mhc_ortho && f4.bounded_relu2 && f4.vstack);
            f4.validate();
        }
    }

    #[test]
    fn v4_presets_are_mod64_aligned_and_keep_unfolded_norms() {
        let a4 = KoraConfig::arena_25m_v4(ArchMode::Full, 1024).with_vstack(true);
        assert_eq!(
            (a4.vocab, a4.output_vocab, a4.bos_id),
            (16_385, 16_384, 16_384)
        );
        assert_eq!(a4.output_vocab % 64, 0);
        assert_eq!(a4.d % 64, 0);
        assert_eq!(a4.experts % 64, 0);
        assert_eq!(a4.expert_width % 64, 0);
        assert_eq!((a4.mem / 4) % 64, 0);
        assert_eq!(a4.sem_key % 64, 0);
        assert_eq!(a4.sem_value % 64, 0);
        assert_eq!(a4.sem_side % 64, 0);
        for i in 0..a4.layers {
            assert_eq!(a4.block_ff_width(i) % 64, 0, "arena_25m_v4 L{i}");
            assert_eq!(a4.post_width(i), a4.d, "arena_25m_v4 post_width L{i}");
        }
        let ca = a4.expected_full_counts();
        assert_eq!(
            (ca.stored, ca.active, ca.inactive),
            (25_370_027, 13_180_331, 12_189_696)
        );

        let f4 = KoraConfig::flagship_510m_v4(ArchMode::Full, 4096);
        assert_eq!((f4.vocab, f4.output_vocab, f4.bos_id), (32_768, 32_768, 0));
        assert_eq!(f4.output_vocab % 64, 0);
        assert_eq!(f4.d % 64, 0);
        assert_eq!(f4.experts % 64, 0);
        assert_eq!(f4.expert_width % 64, 0);
        assert_eq!((f4.mem / 4) % 64, 0);
        assert_eq!(f4.sem_key % 64, 0);
        assert_eq!(f4.sem_value % 64, 0);
        assert_eq!(f4.sem_side % 64, 0);
        for i in 0..f4.layers {
            assert_eq!(f4.block_ff_width(i) % 64, 0, "flagship_510m_v4 L{i}");
            assert_eq!(f4.post_width(i), f4.d, "flagship_510m_v4 post_width L{i}");
        }
        let cf = f4.expected_full_counts();
        assert_eq!(
            (cf.stored, cf.active, cf.inactive),
            (529_016_607, 163_325_727, 365_690_880)
        );
    }

    #[test]
    fn rejects_invalid_shape_sites_and_dropout() {
        for invalidate in [
            |c: &mut KoraConfig| c.adaptive_loop = true,
            |c: &mut KoraConfig| c.adaptive_prior_tau = 0.0,
            |c: &mut KoraConfig| c.adaptive_prior_beta = f32::NAN,
            |c: &mut KoraConfig| c.adaptive_exit_threshold = 1.01,
            |c: &mut KoraConfig| c.d = 0,
            |c: &mut KoraConfig| c.layers = 0,
            |c: &mut KoraConfig| c.heads = 0,
            |c: &mut KoraConfig| c.kv = 0,
            |c: &mut KoraConfig| c.context = 0,
            |c: &mut KoraConfig| c.depth_stride = 0,
            |c: &mut KoraConfig| c.ff = 0,
            |c: &mut KoraConfig| c.shared = 0,
            |c: &mut KoraConfig| c.vocab = 0,
            |c: &mut KoraConfig| c.output_vocab = c.vocab + 1,
            |c: &mut KoraConfig| c.readers = vec![1, 1],
            |c: &mut KoraConfig| c.static_layers = vec![2, 1],
            |c: &mut KoraConfig| c.routed_sites_list = vec![c.layers],
            |c: &mut KoraConfig| c.dropout = -0.1,
            |c: &mut KoraConfig| c.pointer_dropout = 1.0,
            |c: &mut KoraConfig| c.dropout = f32::NAN,
        ] {
            let mut cfg = KoraConfig::mini(ArchMode::Full);
            invalidate(&mut cfg);
            assert!(
                std::panic::catch_unwind(|| cfg.validate()).is_err(),
                "{cfg:?}"
            );
        }
    }

    #[test]
    fn precision_round_trip_and_flex_policy() {
        assert_eq!(AmpPrecision::from(true), AmpPrecision::F16);
        assert_eq!(AmpPrecision::from(false), AmpPrecision::F32);
        for (amp, dtype, scaled) in [
            (AmpPrecision::F32, FloatDType::F32, false),
            (AmpPrecision::F16, FloatDType::F16, true),
            (AmpPrecision::Bf16, FloatDType::BF16, false),
        ] {
            assert_eq!(AmpPrecision::parse(amp.as_str()), Ok(amp));
            assert_eq!(amp.operand(), dtype);
            assert_eq!(amp.needs_scaler(), scaled);
        }
        assert!(AmpPrecision::parse("int8").is_err());
        assert_eq!(
            AmpPrecision::resolve_auto(&Device::flex()),
            AmpPrecision::F32
        );
        assert_eq!(
            AmpPrecision::resolve_auto(&Device::flex().autodiff()),
            AmpPrecision::F32
        );
    }

    #[test]
    fn fine_moe_top4_presets_validate_and_match_iso_active_counts() {
        let base_arena = KoraConfig::arena_25m(ArchMode::Full, 1024).with_vstack(true);
        let top4_after_vstack = base_arena.clone().with_fine_moe_top4();
        let top4_before_vstack = KoraConfig::arena_25m(ArchMode::Full, 1024)
            .with_fine_moe_top4()
            .with_vstack(true);
        for cfg in [&top4_after_vstack, &top4_before_vstack] {
            cfg.validate();
            assert!(cfg.is_arena_v3());
            assert_eq!((cfg.experts, cfg.expert_width, cfg.top_k), (24, 144, 4));
            assert_eq!(cfg.layer_ff_widths, base_arena.layer_ff_widths);
            for layer in 0..cfg.layers {
                assert_eq!(cfg.post_width(layer), base_arena.post_width(layer));
                assert_eq!(cfg.block_ff_width(layer), base_arena.block_ff_width(layer));
            }
            let c = cfg.expected_full_counts();
            assert_eq!(
                (c.stored, c.active, c.inactive),
                (25_451_661, 13_655_181, 11_796_480)
            );
            let cb = base_arena.expected_full_counts();
            assert_eq!(c.inactive, cb.inactive);
            assert_eq!(c.stored - cb.stored, 24_576);
            assert_eq!(c.active - cb.active, 24_576);
        }

        // Arena v4 (`64x64 = 4096 != 3456`) must never match `is_arena_v3()`.
        let v4 = KoraConfig::arena_25m_v4(ArchMode::Full, 1024);
        assert!(!v4.is_arena_v3());
        assert!(!v4.with_fine_moe_top4().is_arena_v3());

        // Flagship 510M iso-active Top-4 (`24x864 Top-2 -> 48x432 Top-4`).
        let base_flag = KoraConfig::flagship_510m(ArchMode::Full, 4096);
        let top4_flag = base_flag.clone().with_fine_moe_top4();
        top4_flag.validate();
        assert!(!top4_flag.is_arena_v3());
        assert_eq!(
            (top4_flag.experts, top4_flag.expert_width, top4_flag.top_k),
            (48, 432, 4)
        );
        let cf = top4_flag.expected_full_counts();
        assert_eq!(
            (cf.stored, cf.active, cf.inactive),
            (510_640_685, 160_285_229, 350_355_456)
        );
        let cfb = base_flag.expected_full_counts();
        assert_eq!(cf.inactive, cfb.inactive);
        assert_eq!(cf.stored - cfb.stored, 221_184);
        assert_eq!(cf.active - cfb.active, 221_184);
    }

    #[test]
    fn v45_kda_shared_kv_zero_centered_and_lean_census_match_paper13_and_paper15() {
        let arena_hybrid = KoraConfig::arena_25m(ArchMode::Full, 1024)
            .with_vstack(true)
            .with_hybrid_deltanet(true);
        let arena_kda = arena_hybrid
            .clone()
            .with_deltanet_kda(true)
            .with_shared_global_kv(true)
            .with_zero_centered_rms(true)
            .with_loop_passes(2);
        arena_kda.validate();
        let ch = arena_hybrid.expected_full_counts();
        let ck = arena_kda.expected_full_counts();
        // Paper 13 exact Rank-32 KDA delta (+107,118) plus loop_embed (+256).
        assert_eq!(ck.stored - ch.stored, 107_118 + 256);
        assert_eq!(ck.active - ch.active, 107_118 + 256);
        assert_eq!(arena_kda.global_kv_owner(3), Some(3));
        assert_eq!(arena_kda.global_kv_owner(7), Some(7));
        assert_eq!(arena_kda.global_kv_owner(11), Some(7));
        assert!(arena_kda.is_shared_kv_reader(11));
        assert!(!arena_kda.is_shared_kv_reader(7));
        assert_eq!(arena_kda.global_kv_owner(0), None);

        let flag_hybrid =
            KoraConfig::flagship_510m(ArchMode::Full, 4096).with_hybrid_deltanet(true);
        let flag_kda = flag_hybrid
            .clone()
            .with_deltanet_kda(true)
            .with_shared_global_kv(true);
        flag_kda.validate();
        let fh = flag_hybrid.expected_full_counts();
        let fk = flag_kda.expected_full_counts();
        // Paper 13 exact Rank-32 KDA delta (+299,480).
        assert_eq!(fk.stored - fh.stored, 299_480);
        assert_eq!(fk.active - fh.active, 299_480);
        assert_eq!(flag_kda.global_kv_owner(3), Some(3));
        assert_eq!(flag_kda.global_kv_owner(7), Some(7));
        assert_eq!(flag_kda.global_kv_owner(11), Some(7));
        assert_eq!(flag_kda.global_kv_owner(13), Some(7));

        let lean = arena_kda.clone().with_no_sembank(true);
        lean.validate();
        assert!(lean.readers.is_empty());
        assert!(!lean.enable_e2_sigreg);
        assert!(lean.expected_full_counts().stored < ck.stored);
    }
}
