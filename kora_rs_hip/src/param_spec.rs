//! Shared parameter registry and step-metric contract between `model` and `optim`.

use std::ffi::c_void;

/// Optimization role matching `kora_rs_burn/src/optim_kora.rs` (`ParamRole`).
/// All 2D and 3D weights in `kora_rs_hip` are stored directly in PyTorch `[out, in]`
/// / `[E, out, in]` row-major layout (zero transposes for rocBLAS, `.kbin`, or NorMuon).
#[derive(Clone, Debug, PartialEq)]
pub enum ParamRole {
    /// NorMuon 2D matrix `[out_dim, in_dim]`, with optional E5 head-split slices
    /// `(copies, rows, cols)` summing to `out_dim`.
    NorMuon2D {
        out_dim: usize,
        in_dim: usize,
        split: Vec<(usize, usize, usize)>,
        mult: f64,
        wd: f32,
    },
    /// NorMuon 3D MoE expert bank `[experts, out_dim, in_dim]`.
    NorMuon3D {
        experts: usize,
        out_dim: usize,
        in_dim: usize,
        mult: f64,
        wd: f32,
    },
    /// BalancedNesterov (11-step factored Sinkhorn) on tied `emb.weight` (`is_vocab = true`)
    /// or `memory.tables.{0,1}` (`is_vocab = false`, E4 HashGuard).
    Sinkhorn {
        is_vocab: bool,
        e4_wd: f32,
        mult: f64,
    },
    /// AdamW with Kora group name, LR multiplier, and weight decay.
    AdamW {
        group: &'static str,
        mult: f64,
        wd: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZClipBucket {
    Vocab = 0,
    TrunkAdam = 1,
    PtrVec = 2,
    HcRoute = 3,
}

/// Device-resident parameter entry exposed by `KoraHipModel` to `Optim510MHip`.
/// All device pointers are owned by the model and stay fixed for the entire run.
#[derive(Clone, Debug)]
pub struct ParamEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub numel: usize,
    pub role: ParamRole,
    pub zclip_bucket: Option<ZClipBucket>,
    /// FP32 master parameter pointer (`numel * 4` bytes).
    pub fp32_ptr: *mut c_void,
    /// Optional BF16 shadow parameter pointer (`numel * 2` bytes, null if FP32-only).
    pub bf16_ptr: *mut c_void,
    /// FP32 gradient accumulator pointer (`numel * 4` bytes).
    pub grad_ptr: *mut c_void,
    /// Optional BOS row index to exclude during Sinkhorn recentering (`emb.weight` only).
    pub bos_row: Option<usize>,
    /// Optional number of salted sub-tables for E4 HashGuard (`memory.tables.{0,1}`).
    pub engram_slices: usize,
    /// Optional device pointer to per-row Engram hit counts (`[rows]` F32, null if unused).
    pub engram_hits_ptr: *const c_void,
}

/// Per-layer MoE routing load pointers for auxiliary-loss-free bias update after each step.
#[derive(Clone, Copy, Debug)]
pub struct MoeRouterBiasEntry {
    pub layer_idx: usize,
    pub experts: usize,
    /// FP32 router bias `[experts]` on device.
    pub bias_ptr: *mut c_void,
    /// FP32 router relative-load EMA `[experts]` on device.
    pub ema_ptr: *mut c_void,
    /// FP32 accumulated valid expert token counts `[experts]` on device (across micro-batches / passes).
    pub counts_ptr: *mut c_void,
}

/// Step-level scalar metrics returned after a forward+backward or evaluation step.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepMetrics {
    pub mix_nll: f64,
    pub base_nll: f64,
    pub z_loss: f64,
    pub valid_tokens: u64,
    pub expected_depth: f64,
    pub ouro_kl: f32,
}
