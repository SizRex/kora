//! Kora v3.0 Burn trainer (`Optim510M` / Burn `Muon` / `AdamW`), gradient accumulation,
//! `DynamicGradScaler`, `Unique1GiBDataset` + `Curriculum1K2K4K`, 4-domain `HeldoutEval4Domain`,
//! `TriSWA` candidate selection, resumable state checkpoints, and comprehensive 10-check CPU audit.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use burn::module::{Module, ModuleVisitor, Param, ParamGroup, ParamId};
use burn::optim::decay::WeightDecayConfig;
use burn::optim::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, AdjustLrFn, GradientsParams, ModuleOptimizer, MuonConfig};
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};

use crate::bench::PoolStats;
use crate::config::{AmpPrecision, ArchMode, KoraConfig};
use crate::copy;
use crate::corpus_v2::{CorpusV2Cursor, HeldoutEval32K, ShardedCorpusV2};
use crate::data::{BatchData, TokenDataset, default_cache_dir, project_path};
use crate::dynamics::{AdaSemReg, E2_KNOTS, GradBucket, KoraLoadStates, ZClip4, e2_lambda};
use crate::eval::{
    Curriculum1K2K4K, DatasetCursorState, EvalPackingMode, EvalReport, HeldoutEval4Domain,
    JsonCursor, Unique1GiBDataset, default_unique_manifest_path,
};
use crate::kbin::{
    KbinArchive, load_pytorch_weights, save_pytorch_weights, snapshot_pytorch_weights,
};
use crate::kora2_export::{Kora2Mode, export_kora2};
use crate::layers::{DocumentLayout, RopeTable};
use crate::model::{ForwardInfo, KoraModel};
use crate::mtp_pretrain::{Mtp1Optimizer, PretrainMtp1};
use crate::optim_kora::{
    ADAM_PEAK, DynamicGradScaler, KoraSchedule, Optim510M, ScheduleKind, accumulate_grads,
};
use crate::optim_v31::PowerEma;
use crate::posttrain;
use crate::remat;
use crate::telemetry::{
    Eval4DomainMetric, RunLogger, RunSeries, RunSummary, StepMetric, SvgTheme, load_eval_metrics,
    load_step_metrics, render_bpb_curve_svg, write_dual_theme_svgs,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimMode {
    Kora,
    Muon,
    AdamW,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Mini,
    Arena25M,
    Arena25MV4,
    Kora150M,
    Flagship510M,
    Flagship510MV4,
}

impl Preset {
    pub fn is_arena(self) -> bool {
        matches!(self, Self::Arena25M | Self::Arena25MV4)
    }

    pub fn is_flagship(self) -> bool {
        matches!(self, Self::Flagship510M | Self::Flagship510MV4)
    }

    pub fn is_32k(self) -> bool {
        self.is_flagship() || self == Self::Kora150M
    }

    pub fn is_v4(self) -> bool {
        matches!(self, Self::Arena25MV4 | Self::Flagship510MV4)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataSource {
    Cache256M,
    Unique512M,
    Unique1GiB,
    CorpusV2,
    Synthetic,
}

#[derive(Clone, Debug)]
pub struct TrainArgs {
    pub preset: Preset,
    pub arch: ArchMode,
    pub vstack: bool,
    pub optim: OptimMode,
    pub schedule: ScheduleKind,
    pub data: DataSource,
    pub data_manifest: Option<PathBuf>,
    pub val_dir: Option<PathBuf>,
    pub normalized_1gib: bool,
    pub curriculum: bool,
    pub amp_f16: bool,
    /// An explicit operand mode takes precedence over the legacy AMP switch.
    pub precision: Option<AmpPrecision>,
    pub grad_ckpt: bool,
    pub profile: bool,
    pub zclip4: bool,
    pub batch: usize,
    pub accum: usize,
    pub seq_len: usize,
    /// Absolute last optimizer step for this invocation.
    pub steps: usize,
    /// Shared LR, regularization, SWA and curriculum horizon across invocations.
    pub schedule_steps: Option<usize>,
    pub save_every: usize,
    pub seed: u64,
    pub warmup_steps: usize,
    pub ce_chunk: usize,
    pub lr: Option<f64>,
    pub loss_scale: f32,
    pub val_batches: usize,
    pub eval_4domain: bool,
    pub eval_windows: usize,
    pub eval_batch: usize,
    pub eval_mode: EvalPackingMode,
    pub log_dir: Option<PathBuf>,
    pub run_name: Option<String>,
    pub tri_swa: bool,
    pub polar_express: bool,
    pub power_ema: bool,
    pub mhc_ortho: bool,
    pub bounded_relu2: bool,
    pub fine_moe_top4: bool,
    pub hybrid_deltanet: bool,
    pub loop_core: bool,
    pub loop_passes: usize,
    pub mtp_weight: f32,
    pub sem_2d_balance: bool,
    pub deltanet_kda: bool,
    pub shared_global_kv: bool,
    pub zero_centered_rms: bool,
    pub no_e2: bool,
    pub no_sembank: bool,
    pub lean_isoparam: bool,
    pub adaptive_loop: bool,
    pub adaptive_prior_beta: f32,
    pub adaptive_prior_tau: f32,
    pub adaptive_exit_threshold: f32,
    pub save_ckpt: Option<PathBuf>,
    pub resume_ckpt: Option<PathBuf>,
    pub save_state: Option<PathBuf>,
    pub resume_state: Option<PathBuf>,
    pub export_kora2: Option<PathBuf>,
    pub export_kora2_mode: Kora2Mode,
}

/// Shared default analytical Copy-CE chunk size across trainer and VRAM planner.
pub const DEFAULT_CE_CHUNK: usize = 1024;

impl Default for TrainArgs {
    fn default() -> Self {
        Self {
            preset: Preset::Arena25M,
            arch: ArchMode::Full,
            vstack: false,
            optim: OptimMode::Kora,
            schedule: ScheduleKind::Wsd510M,
            data: DataSource::Cache256M,
            data_manifest: None,
            val_dir: None,
            normalized_1gib: false,
            curriculum: false,
            amp_f16: true,
            precision: None,
            grad_ckpt: false,
            profile: false,
            zclip4: true,
            batch: 8,
            accum: 1,
            seq_len: 1024,
            steps: 20,
            schedule_steps: None,
            save_every: 0,
            seed: 4829,
            warmup_steps: 3,
            ce_chunk: DEFAULT_CE_CHUNK,
            lr: None,
            loss_scale: 256.0,
            val_batches: 2,
            eval_4domain: false,
            eval_windows: 4,
            eval_batch: 2,
            eval_mode: EvalPackingMode::ContiguousWindows,
            log_dir: None,
            run_name: None,
            tri_swa: false,
            polar_express: false,
            power_ema: false,
            mhc_ortho: false,
            bounded_relu2: false,
            fine_moe_top4: false,
            hybrid_deltanet: false,
            loop_core: false,
            loop_passes: 1,
            mtp_weight: 0.0,
            sem_2d_balance: false,
            deltanet_kda: false,
            shared_global_kv: false,
            zero_centered_rms: false,
            no_e2: false,
            no_sembank: false,
            lean_isoparam: false,
            adaptive_loop: false,
            adaptive_prior_beta: 0.05,
            adaptive_prior_tau: 1.0,
            adaptive_exit_threshold: 0.5,
            save_ckpt: None,
            resume_ckpt: None,
            save_state: None,
            resume_state: None,
            export_kora2: None,
            export_kora2_mode: Kora2Mode::Fp32,
        }
    }
}

impl TrainArgs {
    fn horizon(&self) -> usize {
        self.schedule_steps.unwrap_or(self.steps)
    }

    fn cursor_file(&self) -> &'static str {
        match self.data {
            DataSource::Unique512M | DataSource::Unique1GiB => "cursor.json",
            DataSource::CorpusV2 => "corpus_v2_cursor.json",
            DataSource::Cache256M | DataSource::Synthetic => "legacy_cursor.json",
        }
    }

    pub fn amp_precision(&self) -> AmpPrecision {
        self.precision.unwrap_or_else(|| self.amp_f16.into())
    }

    fn effective_loop_passes(&self) -> usize {
        if self.loop_passes > 1 {
            self.loop_passes
        } else if self.loop_core {
            2
        } else {
            1
        }
    }

    fn effective_loop_core(&self) -> bool {
        self.effective_loop_passes() > 1
    }

    fn effective_hybrid_deltanet(&self) -> bool {
        self.hybrid_deltanet || self.deltanet_kda || self.shared_global_kv
    }

    fn effective_no_sembank(&self) -> bool {
        self.no_sembank || self.lean_isoparam
    }

    fn has_v5_settings(&self) -> bool {
        self.lean_isoparam
            || self.adaptive_loop
            || self.adaptive_prior_beta != 0.05
            || self.adaptive_prior_tau != 1.0
            || self.adaptive_exit_threshold != 0.5
    }

    fn effective_no_e2(&self) -> bool {
        self.no_e2 || self.effective_no_sembank()
    }

    fn effective_lr(&self) -> f64 {
        self.lr.unwrap_or(match self.optim {
            OptimMode::Kora => ADAM_PEAK,
            OptimMode::Muon | OptimMode::AdamW => 1.5e-3,
        })
    }

    fn run_label(&self) -> &str {
        self.run_name.as_deref().unwrap_or(match self.preset {
            Preset::Mini => "Kora Mini",
            Preset::Arena25M => "Kora Arena 25M",
            Preset::Arena25MV4 => "Kora Arena 25M v4",
            Preset::Kora150M => "Kora 150M",
            Preset::Flagship510M => "Kora 510M",
            Preset::Flagship510MV4 => "Kora 510M v4",
        })
    }

    fn create_logger(&self, lr: f64) -> Result<Option<RunLogger>, String> {
        let Some(dir) = &self.log_dir else {
            return Ok(None);
        };
        // Only enum names and scalar values go into this object. RunLogger
        // escapes the user-supplied run name separately.
        let config = format!(
            concat!(
                r#"{{"preset":"{:?}","arch":"{:?}","vstack":{},"optim":"{:?}","schedule":"{:?}","data":"{:?}","#,
                r#""precision":"{}","batch":{},"accum":{},"seq_len":{},"steps":{},"warmup_steps":{},"#,
                r#""ce_chunk":{},"lr":{},"loss_scale":{},"zclip4":{},"tri_swa":{},"polar_express":{},"#,
                r#""power_ema":{},"mhc_ortho":{},"bounded_relu2":{},"fine_moe_top4":{},"hybrid_deltanet":{},"loop_core":{},"loop_passes":{},"mtp_weight":{},"sem_2d_balance":{},"deltanet_kda":{},"shared_global_kv":{},"zero_centered_rms":{},"no_e2":{},"no_sembank":{},"grad_ckpt":{},"#,
                r#""lean_isoparam":{},"adaptive_loop":{},"adaptive_prior_beta":{},"adaptive_prior_tau":{},"adaptive_exit_threshold":{},"#,
                r#""curriculum":{},"normalized_1gib":{},"profile":{},"val_batches":{},"eval_4domain":{},"#,
                r#""eval_mode":"{:?}","eval_windows":{},"eval_batch":{},"seed":{},"schedule_steps":{},"save_every":{}}}"#,
            ),
            self.preset,
            self.arch,
            self.vstack || self.preset.is_v4(),
            self.optim,
            self.schedule,
            self.data,
            self.amp_precision().as_str(),
            self.batch,
            self.accum,
            self.seq_len,
            self.steps,
            self.warmup_steps,
            self.ce_chunk,
            lr,
            self.loss_scale,
            self.zclip4,
            self.tri_swa,
            self.polar_express,
            self.power_ema,
            self.mhc_ortho || self.preset.is_v4(),
            self.bounded_relu2 || self.preset.is_v4(),
            self.fine_moe_top4,
            self.effective_hybrid_deltanet(),
            self.effective_loop_core(),
            self.effective_loop_passes(),
            self.mtp_weight,
            self.sem_2d_balance,
            self.deltanet_kda,
            self.shared_global_kv,
            self.zero_centered_rms,
            self.effective_no_e2(),
            self.effective_no_sembank(),
            self.grad_ckpt,
            self.lean_isoparam,
            self.adaptive_loop,
            self.adaptive_prior_beta,
            self.adaptive_prior_tau,
            self.adaptive_exit_threshold,
            self.curriculum,
            self.normalized_1gib,
            self.profile,
            self.val_batches,
            self.eval_4domain,
            self.eval_mode,
            self.eval_windows,
            self.eval_batch,
            self.seed,
            self.horizon(),
            self.save_every,
        );
        RunLogger::create(dir, self.run_label(), &config).map(Some)
    }

    // Validate before RunLogger::create replaces the config or opens append handles.
    fn resume_log(&self, completed: usize) -> Result<HashSet<String>, String> {
        let mut candidates = HashSet::new();
        if let (Some(_), Some(dir)) = (&self.resume_state, &self.log_dir) {
            let metrics = dir.join("metrics.jsonl");
            if metrics.try_exists().map_err(|e| e.to_string())?
                && let Some(metric) = load_step_metrics(&metrics)?
                    .iter()
                    .find(|m| m.step > completed)
            {
                return Err(format!(
                    "metrics.jsonl step {} exceeds resumed step {completed}",
                    metric.step
                ));
            }
            let evals = dir.join("eval.jsonl");
            if evals.try_exists().map_err(|e| e.to_string())? {
                for eval in load_eval_metrics(&evals)? {
                    if eval.step > completed {
                        return Err(format!(
                            "eval.jsonl step {} exceeds resumed step {completed}",
                            eval.step
                        ));
                    }
                    if eval.step == completed {
                        candidates.insert(eval.candidate);
                    }
                }
            }
        }
        Ok(candidates)
    }

    fn finish_log(
        &self,
        logger: &RunLogger,
        mut summary: RunSummary,
        measured_steps: usize,
    ) -> Result<(), String> {
        let dir = self.log_dir.as_deref().expect("active run directory");
        // Include earlier samples if this run was resumed in the same directory.
        let metrics = load_step_metrics(&dir.join("metrics.jsonl"))?;
        summary.best_eval = load_eval_metrics(&dir.join("eval.jsonl"))?
            .into_iter()
            .min_by(|a, b| a.mix_bpb.total_cmp(&b.mix_bpb));
        if summary.final_bpb.is_none() {
            summary.final_bpb = metrics.last().map(|m| m.bpb);
        }
        if measured_steps != 0
            || self.resume_state.is_none()
            || !dir
                .join("summary.json")
                .try_exists()
                .map_err(|e| e.to_string())?
        {
            logger.write_summary(&summary)?;
        }
        let series = [RunSeries::new(self.run_label(), metrics)];
        let render = |theme| {
            render_bpb_curve_svg(
                &series,
                "Training bits per byte",
                "Mixture loss on training batches",
                theme,
            )
        };
        write_dual_theme_svgs(
            dir,
            "bpb_curve",
            &render(SvgTheme::Dark),
            &render(SvgTheme::Light),
        )?;
        Ok(())
    }
}

fn eval_metric(
    report: &EvalReport,
    step: usize,
    tokens_seen: u64,
    candidate: &str,
) -> Eval4DomainMetric {
    Eval4DomainMetric {
        step,
        tokens_seen,
        seq_len: report.seq_len,
        en_bpb: report.en.bpb,
        cosmo_bpb: report.cosmo.bpb,
        code_bpb: report.code.bpb,
        wiki_bpb: report.ood_wiki_bpb,
        mix_bpb: report.mix_bpb,
        copy_gain_mix_bpb: report.copy_gain_mix_bpb,
        copy_gain_wiki_bpb: report.copy_gain_wiki_bpb,
        candidate: candidate.to_owned(),
    }
}

#[derive(Clone, Debug, PartialEq)]
enum SavedCursor {
    Legacy(DatasetCursorState),
    CorpusV2(CorpusV2Cursor),
}

impl SavedCursor {
    fn tokens_seen(&self) -> u64 {
        match self {
            Self::Legacy(c) => c.tokens_seen,
            Self::CorpusV2(c) => c.total_tokens_emitted,
        }
    }
}

enum TrainDataset {
    Legacy(TokenDataset),
    Unique(Unique1GiBDataset),
    CorpusV2(Box<ShardedCorpusV2>),
}

impl TrainDataset {
    fn try_next_batch(
        &mut self,
        batch: usize,
        seq_len: usize,
        progress: f64,
        device: &Device,
    ) -> Option<BatchData> {
        match self {
            Self::Legacy(ds) => Some(ds.next_batch(batch, seq_len, device)),
            Self::Unique(ds) => ds.try_next_batch(batch, seq_len, device),
            Self::CorpusV2(ds) => Some(
                ds.next_batch(batch, seq_len, progress, device)
                    .unwrap_or_else(|e| panic!("corpus_v2 next_batch failed: {e}")),
            ),
        }
    }

    fn step_batches(
        &mut self,
        micro: usize,
        accum: usize,
        seq_len: usize,
        progress: f64,
        cfg: &KoraConfig,
        device: &Device,
    ) -> Vec<(BatchData, usize)> {
        loop {
            let batches: Vec<_> = (0..accum)
                .map_while(|_| self.try_next_batch(micro, seq_len, progress, device))
                .filter_map(|batch| {
                    let valid = valid_targets(&batch.y_cpu, cfg);
                    (valid > 0).then_some((batch, valid))
                })
                .collect();
            if !batches.is_empty() {
                return batches;
            }
            // A fixed-width Python round can still contain entire padded
            // microbatches. Advance through those without an optimizer step.
            match self {
                Self::Unique(ds) if ds.epoch_complete() => return batches,
                Self::Unique(_) => continue,
                Self::Legacy(_) | Self::CorpusV2(_) => {
                    panic!("repeating dataset contains no valid targets")
                }
            }
        }
    }

    fn bytes_per_token(&self) -> f64 {
        match self {
            Self::Legacy(ds) => ds.bytes_per_token,
            Self::Unique(ds) => ds.bytes_per_token(),
            Self::CorpusV2(ds) => ds.bytes_per_token(),
        }
    }

    fn name(&self) -> &str {
        match self {
            Self::Legacy(ds) => &ds.name,
            Self::Unique(ds) => ds.name(),
            Self::CorpusV2(ds) => ds.name(),
        }
    }

    fn state(&self) -> SavedCursor {
        match self {
            Self::Unique(ds) => SavedCursor::Legacy(ds.state()),
            Self::Legacy(ds) => SavedCursor::Legacy(ds.state()),
            Self::CorpusV2(ds) => SavedCursor::CorpusV2(ds.cursor()),
        }
    }

    fn save_cursor(&self, path: &Path) -> Result<(), String> {
        match self {
            Self::Unique(ds) => ds.state().save(path),
            Self::Legacy(ds) => ds.state().save(path),
            Self::CorpusV2(ds) => ds.save_cursor(path),
        }
    }

    fn restore_cursor(&mut self, cursor: &SavedCursor) -> Result<(), String> {
        match (self, cursor) {
            (Self::Unique(ds), SavedCursor::Legacy(c)) => ds.restore(c),
            (Self::Legacy(ds), SavedCursor::Legacy(c)) => ds.restore(c),
            (Self::CorpusV2(ds), SavedCursor::CorpusV2(c)) => ds.restore_cursor(c),
            _ => Err("dataset cursor format does not match --data mode".into()),
        }
    }
}

enum HeldoutEvaluator {
    Arena16K(HeldoutEval4Domain),
    Flagship32K(HeldoutEval32K),
}

fn default_val_510m_dir() -> PathBuf {
    project_path("kora_data_pipeline/val_510m")
}

fn derive_micro_seed(seed: u64, step: usize, micro: usize) -> u64 {
    fn splitmix64(x: u64) -> u64 {
        let mut x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
    splitmix64(splitmix64(splitmix64(seed) ^ step as u64) ^ micro as u64)
}

const STATE_MANIFEST: &str = "state_manifest.json";
const PENDING_MANIFEST: &str = "state_manifest.json.tmp";
const STATE_STAGE: &str = ".state-staging";
const CURRENT_STATE: &str = "current_state.json";
const STATE_FILES: [&str; 10] = [
    CURRENT_STATE,
    "current_state.json.tmp",
    "weights.kbin",
    "optim.kbin",
    "cursor.json",
    "corpus_v2_cursor.json",
    "legacy_cursor.json",
    STATE_MANIFEST,
    PENDING_MANIFEST,
    STATE_STAGE,
];
const LOG_FILES: [&str; 8] = [
    "config.json",
    "config.json.tmp",
    "metrics.jsonl",
    "eval.jsonl",
    "summary.json",
    "summary.json.tmp",
    "bpb_curve_dark.svg",
    "bpb_curve_light.svg",
];

// Resolve existing ancestors (including directory links) before comparing
// missing output names. Do not create the directories to canonicalize them.
fn normalized_path(path: &Path) -> Result<PathBuf, String> {
    let absolute = std::path::absolute(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut resolved = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => continue,
            Component::ParentDir => {
                resolved.pop();
                continue;
            }
            Component::Prefix(_) => {
                resolved.push(component);
                continue;
            }
            Component::RootDir | Component::Normal(_) => resolved.push(component),
        }
        match resolved.canonicalize() {
            Ok(existing) => resolved = existing,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !resolved.is_symlink() => {}
            Err(e) => return Err(format!("cannot resolve {}: {e}", resolved.display())),
        }
    }
    #[cfg(windows)]
    let resolved = PathBuf::from(resolved.to_string_lossy().to_lowercase());
    Ok(resolved)
}

/// Compare paths before creating outputs, including aliases and file/parent conflicts.
pub fn paths_collide(a: &Path, b: &Path) -> Result<bool, String> {
    Ok(normalized_collision(
        &normalized_path(a)?,
        &normalized_path(b)?,
    ))
}

fn normalized_collision(a: &Path, b: &Path) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

fn validate_paths(args: &TrainArgs) -> Result<(), String> {
    let roots = [&args.resume_state, &args.save_state]
        .into_iter()
        .flatten()
        .map(|dir| normalized_path(dir))
        .collect::<Result<Vec<_>, _>>()?;
    let mut paths = Vec::<(PathBuf, bool)>::new();
    let mut add = |path: &Path, output: bool| -> Result<(), String> {
        let key = normalized_path(path)?;
        // Even a future generation must never become a log or export directory.
        if output
            && roots.iter().any(|root| {
                key.strip_prefix(root)
                    .ok()
                    .and_then(|p| p.iter().next())
                    .is_some_and(|p| p.to_string_lossy().starts_with("gen_"))
            })
        {
            return Err(format!(
                "path collision with checkpoint generation: {}",
                path.display()
            ));
        }
        for (prev, prev_output) in &paths {
            if (output || *prev_output) && normalized_collision(&key, prev) {
                return Err(format!(
                    "path collision: {} and {}",
                    prev.display(),
                    path.display()
                ));
            }
        }
        paths.push((key, output));
        Ok(())
    };
    if let Some(path) = &args.resume_ckpt {
        add(path, false)?;
    }
    for (dir, files, output) in [
        (&args.resume_state, &STATE_FILES[..], false),
        (&args.save_state, &STATE_FILES[..], true),
        (&args.log_dir, &LOG_FILES[..], true),
    ] {
        if let Some(dir) = dir {
            for file in files {
                add(&dir.join(file), output)?;
            }
        }
    }
    for path in [&args.save_ckpt, &args.export_kora2].into_iter().flatten() {
        add(path, true)?;
    }
    Ok(())
}

struct ResumeState {
    dir: PathBuf,
    completed: Option<usize>,
    cursor: SavedCursor,
}

impl ResumeState {
    fn next_step(
        &self,
        completed: usize,
        saved_cursor: &[i32],
        stop: usize,
    ) -> Result<usize, String> {
        if self.completed.is_some_and(|step| step != completed) {
            return Err(format!(
                "optim.kbin step {completed} disagrees with {STATE_MANIFEST}"
            ));
        }
        if completed > stop {
            return Err(format!(
                "optim.kbin step {completed} exceeds --steps {stop}"
            ));
        }
        // Older training archives left meta:cursor empty. New checkpoints
        // also bind the separately readable JSON cursor to these moments.
        if (!saved_cursor.is_empty() && saved_cursor != saved_cursor_words(&self.cursor))
            || (completed > 0 && self.cursor.tokens_seen() == 0)
        {
            return Err("dataset cursor is inconsistent with optim.kbin".into());
        }
        completed
            .checked_add(1)
            .ok_or_else(|| "optimizer step overflow".into())
    }
}

fn cursor_words(cursor: &DatasetCursorState) -> Vec<i32> {
    cursor
        .to_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(i32::from_le_bytes)
        .collect()
}

fn saved_cursor_words(cursor: &SavedCursor) -> Vec<i32> {
    fn push_u64(words: &mut Vec<i32>, v: u64) {
        let b = v.to_le_bytes();
        words.push(i32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        words.push(i32::from_le_bytes([b[4], b[5], b[6], b[7]]));
    }
    match cursor {
        SavedCursor::Legacy(c) => cursor_words(c),
        SavedCursor::CorpusV2(c) => {
            let mut words = Vec::with_capacity(5 + c.domains.len() * 6);
            push_u64(&mut words, c.manifest_id);
            push_u64(&mut words, c.total_tokens_emitted);
            words.push(c.domains.len() as i32);
            for d in &c.domains {
                push_u64(&mut words, d.shard_idx as u64);
                push_u64(&mut words, d.doc_idx as u64);
                push_u64(&mut words, d.token_offset as u64);
            }
            words
        }
    }
}

// The pointer is the sole commit record. A missing pointer allows legacy flat
// checkpoints, but a malformed pointer must never silently select stale data.
fn current_generation(root: &Path) -> Result<Option<(PathBuf, usize)>, String> {
    let json = match fs::read_to_string(root.join(CURRENT_STATE)) {
        Ok(json) => json,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{CURRENT_STATE}: {e}")),
    };
    let mut generation = None;
    let mut completed = None;
    let mut parser = JsonCursor::new(&json);
    parser.parse_object(|key, cur| {
        match key {
            "generation" if generation.is_none() => generation = Some(cur.parse_string()?),
            "completed_step" if completed.is_none() => {
                completed = Some(usize::try_from(cur.parse_u64()?).map_err(|e| e.to_string())?);
            }
            _ => return Err(format!("{CURRENT_STATE}: unexpected or duplicate {key}")),
        }
        Ok(())
    })?;
    let step = completed.ok_or("missing current_state.json completed_step")?;
    let name = generation.ok_or("missing current_state.json generation")?;
    if parser.peek().is_some()
        || !name
            .strip_prefix(&format!("gen_{step:08}_"))
            .is_some_and(|seq| !seq.is_empty() && seq.bytes().all(|c| c.is_ascii_digit()))
    {
        return Err("invalid current_state.json generation or trailing data".into());
    }
    let dir = root.join(name);
    if !dir.is_dir() || dir.is_symlink() {
        return Err(format!("invalid checkpoint generation {}", dir.display()));
    }
    Ok(Some((dir, step)))
}

fn write_synced(path: &Path, contents: &str) -> Result<(), String> {
    use std::io::Write;
    let mut file = fs::File::create_new(path).map_err(|e| format!("{}: {e}", path.display()))?;
    file.write_all(contents.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(unix)]
fn sync_directory(path: &Path) -> Result<(), String> {
    fs::File::open(path)
        .and_then(|dir| dir.sync_all())
        .map_err(|e| format!("sync {}: {e}", path.display()))
}

impl TrainArgs {
    fn manifest(&self, completed: usize) -> String {
        let base = format!(
            concat!(
                r#"{{"completed_step":{},"schedule_steps":{},"optim_mode":"{:?}","#,
                r#""has_optim":{},"cursor_file":"{}","seed":{},"preset":"{:?}","arch":"{:?}","#,
                r#""vstack":{},"curriculum":{},"batch":{},"accum":{},"seq_len":{},"precision":"{}","#,
                r#""lr":{},"zclip4":{},"tri_swa":{},"schedule":"{:?}","data":"{:?}","normalized_1gib":{},"#,
                r#""polar_express":{},"power_ema":{},"mhc_ortho":{},"bounded_relu2":{},"fine_moe_top4":{},"#,
                r#""hybrid_deltanet":{},"loop_core":{},"loop_passes":{},"mtp_weight":{},"sem_2d_balance":{}"#,
            ),
            completed,
            self.horizon(),
            self.optim,
            self.optim == OptimMode::Kora,
            self.cursor_file(),
            self.seed,
            self.preset,
            self.arch,
            self.vstack,
            self.curriculum,
            self.batch,
            self.accum,
            self.seq_len,
            self.amp_precision().as_str(),
            self.effective_lr(),
            self.zclip4,
            self.tri_swa,
            self.schedule,
            self.data,
            self.normalized_1gib,
            self.polar_express,
            self.power_ema,
            self.mhc_ortho,
            self.bounded_relu2,
            self.fine_moe_top4,
            self.effective_hybrid_deltanet(),
            self.effective_loop_core(),
            self.effective_loop_passes(),
            self.mtp_weight,
            self.sem_2d_balance,
        );
        let base = if self.has_v5_settings() {
            format!(
                r#"{base},"lean_isoparam":{},"adaptive_loop":{},"adaptive_prior_beta":{},"adaptive_prior_tau":{},"adaptive_exit_threshold":{}"#,
                self.lean_isoparam,
                self.adaptive_loop,
                self.adaptive_prior_beta,
                self.adaptive_prior_tau,
                self.adaptive_exit_threshold
            )
        } else {
            base
        };
        let has_v45 = self.deltanet_kda
            || self.shared_global_kv
            || self.zero_centered_rms
            || self.effective_no_e2()
            || self.effective_no_sembank();
        if has_v45 {
            format!(
                r#"{base},"deltanet_kda":{},"shared_global_kv":{},"zero_centered_rms":{},"no_sembank":{},"no_e2":{}}}"#,
                self.deltanet_kda,
                self.shared_global_kv,
                self.zero_centered_rms,
                self.effective_no_sembank(),
                self.effective_no_e2(),
            )
        } else {
            format!("{base}}}")
        }
    }

    fn validate_manifest(&self, json: &str, flat: bool) -> Result<usize, String> {
        let mut parser = JsonCursor::new(json);
        let mut seen = HashSet::new();
        let mut completed = None;
        parser.parse_object(|key, cur| {
            if !seen.insert(key.to_owned()) {
                return Err(format!("duplicate {key}"));
            }
            let matches = match key {
                "completed_step" => {
                    let step = usize::try_from(cur.parse_u64()?).map_err(|e| e.to_string())?;
                    completed = Some(step);
                    step <= self.steps
                }
                "schedule_steps" => cur.parse_u64()? == self.horizon() as u64,
                "optim_mode" => cur
                    .parse_string()?
                    .eq_ignore_ascii_case(&format!("{:?}", self.optim)),
                "has_optim" => cur.parse_bool()? == (self.optim == OptimMode::Kora),
                "cursor_file" => cur.parse_string()? == self.cursor_file(),
                "seed" => cur.parse_u64()? == self.seed,
                "preset" => cur.parse_string()? == format!("{:?}", self.preset),
                "arch" => cur.parse_string()? == format!("{:?}", self.arch),
                "vstack" => cur.parse_bool()? == self.vstack,
                "curriculum" => cur.parse_bool()? == self.curriculum,
                "batch" => cur.parse_u64()? == self.batch as u64,
                "accum" => cur.parse_u64()? == self.accum as u64,
                "seq_len" => cur.parse_u64()? == self.seq_len as u64,
                "precision" => cur.parse_string()? == self.amp_precision().as_str(),
                "lr" => cur.parse_f64()? == self.effective_lr(),
                "zclip4" => cur.parse_bool()? == self.zclip4,
                "tri_swa" => cur.parse_bool()? == self.tri_swa,
                "schedule" => cur.parse_string()? == format!("{:?}", self.schedule),
                "data" => cur.parse_string()? == format!("{:?}", self.data),
                "normalized_1gib" => cur.parse_bool()? == self.normalized_1gib,
                "polar_express" => cur.parse_bool()? == self.polar_express,
                "power_ema" => cur.parse_bool()? == self.power_ema,
                "mhc_ortho" => cur.parse_bool()? == self.mhc_ortho,
                "bounded_relu2" => cur.parse_bool()? == self.bounded_relu2,
                "fine_moe_top4" => cur.parse_bool()? == self.fine_moe_top4,
                "hybrid_deltanet" => cur.parse_bool()? == self.effective_hybrid_deltanet(),
                "loop_core" => cur.parse_bool()? == self.effective_loop_core(),
                "loop_passes" => cur.parse_u64()? == self.effective_loop_passes() as u64,
                "mtp_weight" => cur.parse_f64()? == f64::from(self.mtp_weight),
                "sem_2d_balance" => cur.parse_bool()? == self.sem_2d_balance,
                "deltanet_kda" => cur.parse_bool()? == self.deltanet_kda,
                "shared_global_kv" => cur.parse_bool()? == self.shared_global_kv,
                "zero_centered_rms" => cur.parse_bool()? == self.zero_centered_rms,
                "no_e2" => cur.parse_bool()? == self.effective_no_e2(),
                "lean_isoparam" => cur.parse_bool()? == self.lean_isoparam,
                "adaptive_loop" => cur.parse_bool()? == self.adaptive_loop,
                "adaptive_prior_beta" => cur.parse_f64()? as f32 == self.adaptive_prior_beta,
                "adaptive_prior_tau" => cur.parse_f64()? as f32 == self.adaptive_prior_tau,
                "adaptive_exit_threshold" => {
                    cur.parse_f64()? as f32 == self.adaptive_exit_threshold
                }
                "no_sembank" => cur.parse_bool()? == self.effective_no_sembank(),
                _ => return Err(format!("unknown field {key}")),
            };
            if !matches {
                return Err(format!("incompatible {key}"));
            }
            Ok(())
        })?;
        // Validate the optional extension as a unit before the legacy shape checks.
        let v5 = [
            "lean_isoparam",
            "adaptive_loop",
            "adaptive_prior_beta",
            "adaptive_prior_tau",
            "adaptive_exit_threshold",
        ];
        if self.has_v5_settings() || v5.iter().any(|k| seen.contains(*k)) {
            for key in v5 {
                if !seen.remove(key) {
                    return Err(format!("missing {key}"));
                }
            }
        }
        let legacy = [
            "completed_step",
            "schedule_steps",
            "optim_mode",
            "has_optim",
            "cursor_file",
            "seed",
        ];
        let v31_fields = [
            "polar_express",
            "power_ema",
            "mhc_ortho",
            "bounded_relu2",
            "fine_moe_top4",
        ];
        let v40_fields = [
            "hybrid_deltanet",
            "loop_core",
            "loop_passes",
            "mtp_weight",
            "sem_2d_balance",
        ];
        let v45_fields = [
            "deltanet_kda",
            "shared_global_kv",
            "zero_centered_rms",
            "no_e2",
            "no_sembank",
        ];
        let v45_defaults = !self.deltanet_kda
            && !self.shared_global_kv
            && !self.zero_centered_rms
            && !self.effective_no_e2()
            && !self.effective_no_sembank();
        let v40_defaults = !self.effective_hybrid_deltanet()
            && !self.effective_loop_core()
            && self.effective_loop_passes() == 1
            && self.mtp_weight == 0.0
            && !self.sem_2d_balance
            && v45_defaults;
        let legacy_flat =
            flat && seen.len() == legacy.len() && legacy.iter().all(|k| seen.contains(*k));
        let legacy_v30 = seen.len() == 20
            && !v31_fields.iter().any(|k| seen.contains(*k))
            && !v40_fields.iter().any(|k| seen.contains(*k))
            && !v45_fields.iter().any(|k| seen.contains(*k))
            && !self.polar_express
            && !self.power_ema
            && !self.mhc_ortho
            && !self.bounded_relu2
            && !self.fine_moe_top4
            && v40_defaults;
        let legacy_v31_24 = seen.len() == 24
            && !seen.contains("fine_moe_top4")
            && !v40_fields.iter().any(|k| seen.contains(*k))
            && !v45_fields.iter().any(|k| seen.contains(*k))
            && !self.fine_moe_top4
            && v40_defaults;
        let legacy_v31_25 = seen.len() == 25
            && !v40_fields.iter().any(|k| seen.contains(*k))
            && !v45_fields.iter().any(|k| seen.contains(*k))
            && v40_defaults;
        let legacy_v40_30 =
            seen.len() == 30 && !v45_fields.iter().any(|k| seen.contains(*k)) && v45_defaults;
        if parser.peek().is_some()
            || (seen.len() != 35
                && !legacy_v40_30
                && !legacy_v31_25
                && !legacy_v31_24
                && !legacy_v30
                && !legacy_flat)
        {
            return Err("incomplete manifest or trailing data".into());
        }
        if legacy_flat {
            eprintln!(
                "Legacy flat checkpoint: training geometry and curriculum cannot be verified."
            );
        }
        completed.ok_or_else(|| "missing completed_step".into())
    }

    fn preflight(&self) -> Result<Option<ResumeState>, String> {
        validate_paths(self)?;
        if self.data == DataSource::CorpusV2 && self.data_manifest.is_none() {
            return Err("--data corpus-v2 requires --data-manifest PATH".into());
        }
        if self.save_every > 0 && self.save_state.is_none() {
            return Err("--save-every requires --save-state DIR".into());
        }
        if self.horizon() < self.steps || self.horizon() == 0 {
            return Err("--schedule-steps must be positive and at least --steps".into());
        }
        if !self.effective_lr().is_finite() {
            return Err("learning rate must be finite".into());
        }
        let Some(root) = &self.resume_state else {
            return Ok(None);
        };
        if self.optim != OptimMode::Kora {
            return Err(format!(
                "--resume-state cannot restore {:?} optimizer moments. Use --resume-ckpt for weights only.",
                self.optim
            ));
        }
        let (dir, published) = match current_generation(root)? {
            Some((dir, step)) => (dir, Some(step)),
            None => (root.clone(), None),
        };
        if published.is_none()
            && dir
                .join(PENDING_MANIFEST)
                .try_exists()
                .map_err(|e| e.to_string())?
        {
            return Err(format!(
                "incomplete checkpoint publication in {}",
                dir.display()
            ));
        }
        for name in ["weights.kbin", "optim.kbin", self.cursor_file()] {
            if !dir.join(name).is_file() {
                return Err(format!(
                    "--resume-state requires {}",
                    dir.join(name).display()
                ));
            }
        }
        let completed = match fs::read_to_string(dir.join(STATE_MANIFEST)) {
            Ok(json) => Some(
                self.validate_manifest(&json, published.is_none())
                    .map_err(|e| format!("{STATE_MANIFEST}: {e}"))?,
            ),
            Err(e) if published.is_none() && e.kind() == std::io::ErrorKind::NotFound => {
                if self.has_v5_settings() {
                    return Err("v5 settings require a matching state manifest".into());
                }
                eprintln!(
                    "Legacy flat checkpoint without a manifest: training configuration cannot be verified."
                );
                None
            }
            Err(e) => return Err(format!("{STATE_MANIFEST}: {e}")),
        };
        if published.is_some() && published != completed {
            return Err(format!("{CURRENT_STATE} disagrees with {STATE_MANIFEST}"));
        }
        let cursor = match self.data {
            DataSource::CorpusV2 => {
                SavedCursor::CorpusV2(ShardedCorpusV2::load_cursor(&dir.join(self.cursor_file()))?)
            }
            _ => SavedCursor::Legacy(DatasetCursorState::load(&dir.join(self.cursor_file()))?),
        };
        Ok(Some(ResumeState {
            dir,
            completed,
            cursor,
        }))
    }

    fn publish_state(
        &self,
        dir: &Path,
        completed: usize,
        stage_payloads: impl FnOnce(&Path) -> Result<(), String>,
    ) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        // Reserve by exclusive mkdir. A crash or a retry at the same step
        // leaves its own directory, never a reason to reuse any payload.
        let mut seq = 0u64;
        let (name, stage) = loop {
            let name = format!("gen_{completed:08}_{seq}");
            let stage = dir.join(&name);
            match fs::create_dir(&stage) {
                Ok(()) => break (name, stage),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => seq += 1,
                Err(e) => return Err(format!("create {}: {e}", stage.display())),
            }
        };
        stage_payloads(&stage)?;
        let optim = (self.optim == OptimMode::Kora).then_some("optim.kbin");
        for name in ["weights.kbin", self.cursor_file()]
            .into_iter()
            .chain(optim)
        {
            // FlushFileBuffers on Windows requires a writable handle.
            fs::File::options()
                .write(true)
                .open(stage.join(name))
                .and_then(|file| file.sync_all())
                .map_err(|e| format!("sync {name}: {e}"))?;
        }
        write_synced(&stage.join(STATE_MANIFEST), &self.manifest(completed))?;
        let pending = stage.join("current_state.json.tmp");
        write_synced(
            &pending,
            &format!(r#"{{"generation":"{name}","completed_step":{completed}}}"#),
        )?;
        #[cfg(unix)]
        {
            sync_directory(&stage)?;
            sync_directory(dir)?;
        }
        fs::rename(&pending, dir.join(CURRENT_STATE))
            .map_err(|e| format!("publish {CURRENT_STATE}: {e}"))?;
        #[cfg(unix)]
        sync_directory(dir)?;
        Ok(())
    }

    fn save_training_state(
        &self,
        completed: usize,
        model: &KoraModel,
        loads: &KoraLoadStates,
        optimizer: Option<&Optim510M>,
        scaler: Option<&DynamicGradScaler>,
        dataset: &TrainDataset,
    ) -> Result<(), String> {
        let Some(dir) = &self.save_state else {
            return Ok(());
        };
        if optimizer.is_some() != (self.optim == OptimMode::Kora)
            || optimizer.is_some_and(|opt| opt.completed != completed)
        {
            return Err("optimizer state does not match the completed step".into());
        }
        let cursor = dataset.state();
        self.publish_state(dir, completed, |stage| {
            save_pytorch_weights(model, loads, &stage.join("weights.kbin"))?;
            if let Some(opt) = optimizer {
                opt.save_state_full(
                    &stage.join("optim.kbin"),
                    &saved_cursor_words(&cursor),
                    scaler,
                )?;
            }
            dataset.save_cursor(&stage.join(self.cursor_file()))
        })?;
        println!("saved state at step {completed} -> {}", dir.display());
        Ok(())
    }
}

pub fn build_burn_optimizer(optim: OptimMode, use_zclip4: bool) -> ModuleOptimizer {
    let mut adamw_cfg = AdamWConfig::new()
        .with_beta_1(0.9)
        .with_beta_2(0.95)
        .with_epsilon(1e-8)
        .with_weight_decay(0.05);
    if !use_zclip4 {
        adamw_cfg = adamw_cfg.with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)));
    }

    match optim {
        OptimMode::AdamW => adamw_cfg.init(),
        OptimMode::Muon | OptimMode::Kora => {
            let trunk_2d = ParamGroup::from_any_predicates(vec![
                "attn.q.weight",
                "attn.kv.weight",
                "attn.out.weight",
                "attn.output_gate.weight",
                "ffn.up.weight",
                "ffn.down.weight",
            ]);
            let muon = MuonConfig::new()
                .with_adjust_lr_fn(AdjustLrFn::MatchRmsAdamW)
                .with_weight_decay(Some(WeightDecayConfig::new(0.03)))
                .build();
            adamw_cfg.init().with_group(trunk_2d, muon, None)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_config(
    preset: Preset,
    arch: ArchMode,
    max_seq: usize,
    vstack: bool,
    mhc_ortho: bool,
    bounded_relu2: bool,
    fine_moe_top4: bool,
    hybrid_deltanet: bool,
    loop_core: bool,
    loop_passes: usize,
) -> KoraConfig {
    let mut cfg = match preset {
        Preset::Mini => KoraConfig::mini(arch),
        Preset::Arena25M => KoraConfig::arena_25m(arch, max_seq),
        Preset::Arena25MV4 => KoraConfig::arena_25m_v4(arch, max_seq),
        Preset::Kora150M => KoraConfig::kora_150m(arch, max_seq),
        Preset::Flagship510M => KoraConfig::flagship_510m(arch, max_seq),
        Preset::Flagship510MV4 => KoraConfig::flagship_510m_v4(arch, max_seq),
    };
    if vstack {
        cfg = cfg.with_vstack(true);
    }
    if mhc_ortho {
        cfg = cfg.with_mhc_ortho(true);
    }
    if bounded_relu2 {
        cfg = cfg.with_bounded_relu2(true);
    }
    if fine_moe_top4 {
        cfg = cfg.with_fine_moe_top4();
    }
    if hybrid_deltanet {
        cfg = cfg.with_hybrid_deltanet(true);
    }
    if loop_passes > 1 {
        cfg = cfg.with_loop_passes(loop_passes);
    } else if loop_core {
        cfg = cfg.with_loop_core(true);
    }
    cfg
}

/// Load-balancing tensors live outside Module::valid and must follow the same device context.
fn validation_loads(loads: &KoraLoadStates) -> KoraLoadStates {
    let mut plain = loads.clone();
    for m in &mut plain.moe {
        m.bias = m.bias.clone().without_autodiff();
        m.ema = m.ema.clone().without_autodiff();
    }
    for s in &mut plain.sem {
        s.b1 = s.b1.clone().without_autodiff();
        s.b2 = s.b2.clone().without_autodiff();
        s.ema1 = s.ema1.clone().without_autodiff();
        s.ema2 = s.ema2.clone().without_autodiff();
        s.b2d = s.b2d.take().map(Tensor::without_autodiff);
        s.ema2d = s.ema2d.take().map(Tensor::without_autodiff);
        s.head_val_off = s.head_val_off.clone().without_autodiff();
        s.head_bin_off = s.head_bin_off.clone().without_autodiff();
    }
    plain.reader_gate_ema = plain.reader_gate_ema.map(|x| x.without_autodiff());
    plain
}

fn valid_targets(y: &[u32], cfg: &KoraConfig) -> usize {
    y.iter()
        .filter(|&&id| id != cfg.bos_id && (id as usize) < cfg.output_vocab)
        .count()
}

pub(crate) fn step_batches(global: usize, max_micro: usize) -> (usize, usize) {
    assert!(global > 0 && max_micro > 0);
    let micro = (1..=global.min(max_micro))
        .rev()
        .find(|&n| global.is_multiple_of(n))
        .unwrap();
    (global / micro, micro)
}

/// Include Muon and unbucketed gradients. Read the loss and accumulated
/// squared norm in one transfer, leaving each reduction on device for ZClip.
fn check_finite_grads_and_loss(
    model: &KoraModel,
    grads: &GradientsParams,
    loss: &Tensor<1>,
    device: &Device,
) -> Option<HashMap<ParamId, Tensor<1>>> {
    struct Collector<'a> {
        grads: &'a GradientsParams,
        squared: HashMap<ParamId, Tensor<1>>,
        sum: Tensor<1>,
    }
    impl ModuleVisitor for Collector<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(g) = self.grads.get::<D>(param.id) {
                let sq = g.cast(FloatDType::F32).powf_scalar(2.0).sum();
                self.sum = self.sum.clone() + sq.clone();
                self.squared.insert(param.id, sq);
            }
        }
    }
    let mut collector = Collector {
        grads,
        squared: HashMap::new(),
        sum: Tensor::zeros([1], device),
    };
    model.visit(&mut collector);
    Tensor::cat(vec![loss.clone().cast(FloatDType::F32), collector.sum], 0)
        .into_data()
        .try_to_vec::<f32>()
        .expect("FP32 loss and gradient norm")
        .iter()
        .all(|v| v.is_finite())
        .then_some(collector.squared)
}

/// Legacy ZClip does not return the bucket norms. Collect them only on
/// logged steps of the Burn optimizers, before the clip mutates gradients.
fn legacy_norms(
    model: &KoraModel,
    grads: &GradientsParams,
    buckets: &HashMap<ParamId, GradBucket>,
    cached: Option<&HashMap<ParamId, Tensor<1>>>,
    device: &Device,
) -> [Tensor<1>; 4] {
    struct Collector<'a> {
        grads: &'a GradientsParams,
        buckets: &'a HashMap<ParamId, GradBucket>,
        cached: Option<&'a HashMap<ParamId, Tensor<1>>>,
        squares: [Tensor<1>; 4],
    }
    impl ModuleVisitor for Collector<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(&bucket) = self.buckets.get(&param.id)
                && let Some(sq) = self
                    .cached
                    .and_then(|norms| norms.get(&param.id))
                    .cloned()
                    .or_else(|| {
                        self.grads
                            .get::<D>(param.id)
                            .map(|g| g.powf_scalar(2.0).sum())
                    })
            {
                let sum = &mut self.squares[bucket as usize];
                *sum = sum.clone() + sq;
            }
        }
    }
    let mut collector = Collector {
        grads,
        buckets,
        cached,
        squares: std::array::from_fn(|_| Tensor::zeros([1], device)),
    };
    model.visit(&mut collector);
    collector.squares.map(|s| s.clamp_min(0.0).sqrt())
}

fn eval_val_bpb(
    model: &KoraModel,
    val_ds: &mut TokenDataset,
    rope: &RopeTable,
    loads: &KoraLoadStates,
    cfg: &KoraConfig,
    args: &TrainArgs,
    device: &Device,
) -> (f64, f64, f64) {
    let model = model.valid();
    let loads = validation_loads(loads);
    let device = &device.clone().without_autodiff();
    val_ds.reset();
    let mut total_valid = 0usize;
    let eval_seq = args.seq_len.min(cfg.context);
    let mut sum_mix = 0.0f64;
    let mut sum_base = 0.0f64;
    for _ in 0..args.val_batches {
        let batch = val_ds.next_batch(args.batch, eval_seq, device);
        let valid = valid_targets(&batch.y_cpu, cfg);
        if valid == 0 {
            continue;
        }
        total_valid += valid;
        let layout = DocumentLayout::build(
            &batch.x_cpu,
            &batch.y_cpu,
            args.batch,
            eval_seq,
            cfg.bos_id,
            cfg.vocab as u32,
            rope,
            device,
        );
        let (_, info) = model.forward_loss(
            batch.x,
            batch.y,
            &batch.y_cpu,
            &layout,
            &loads,
            None,
            0.0,
            args.ce_chunk,
            false,
            args.amp_precision(),
        );
        let metrics = Tensor::cat(vec![info.mix_nll, info.base_nll], 0)
            .into_data()
            .try_to_vec::<f32>()
            .expect("validation metrics");
        sum_mix += metrics[0] as f64 * valid as f64;
        sum_base += metrics[1] as f64 * valid as f64;
    }
    assert!(total_valid > 0, "validation contains no valid targets");
    let n = total_valid as f64;
    let mean_mix = sum_mix / n;
    let mean_base = sum_base / n;
    let bpb = mean_mix / (std::f64::consts::LN_2 * val_ds.bytes_per_token);
    (mean_mix, mean_base, bpb)
}

/// Standalone 4-domain held-out BPB evaluation (`val_en/cosmo/code/wiki` -> `Mix BPB` + `OOD Wiki BPB`).
#[allow(clippy::too_many_arguments)]
pub fn run_eval_4domain(
    device: Device,
    preset: Preset,
    arch: ArchMode,
    vstack: bool,
    seq_len: usize,
    windows_per_domain: usize,
    eval_batch: usize,
    ce_chunk: usize,
    amp: impl Into<AmpPrecision>,
    ckpt_path: Option<PathBuf>,
) {
    run_eval_4domain_with_mode(
        device,
        preset,
        arch,
        vstack,
        seq_len,
        windows_per_domain,
        EvalPackingMode::ContiguousWindows,
        eval_batch,
        ce_chunk,
        amp,
        ckpt_path,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn run_eval_4domain_with_mode(
    device: Device,
    preset: Preset,
    arch: ArchMode,
    vstack: bool,
    seq_len: usize,
    windows_per_domain: usize,
    mode: EvalPackingMode,
    eval_batch: usize,
    ce_chunk: usize,
    amp: impl Into<AmpPrecision>,
    ckpt_path: Option<PathBuf>,
) {
    run_eval_4domain_with_flags(
        device,
        preset,
        arch,
        vstack,
        false,
        false,
        seq_len,
        windows_per_domain,
        mode,
        eval_batch,
        ce_chunk,
        amp,
        ckpt_path,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn run_eval_4domain_with_flags(
    device: Device,
    preset: Preset,
    arch: ArchMode,
    vstack: bool,
    mhc_ortho: bool,
    bounded_relu2: bool,
    seq_len: usize,
    windows_per_domain: usize,
    mode: EvalPackingMode,
    eval_batch: usize,
    ce_chunk: usize,
    amp: impl Into<AmpPrecision>,
    ckpt_path: Option<PathBuf>,
) {
    assert!(
        preset.is_arena() || preset.is_32k(),
        "heldout requires an arena or native 32K preset"
    );
    let cfg = build_config(
        preset,
        arch,
        seq_len,
        vstack,
        mhc_ortho,
        bounded_relu2,
        false,
        false,
        false,
        1,
    );
    run_eval_4domain_with_config(
        device,
        cfg,
        windows_per_domain,
        mode,
        eval_batch,
        ce_chunk,
        amp,
        ckpt_path,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn run_eval_4domain_with_config(
    device: Device,
    cfg: KoraConfig,
    windows_per_domain: usize,
    mode: EvalPackingMode,
    eval_batch: usize,
    ce_chunk: usize,
    amp: impl Into<AmpPrecision>,
    ckpt_path: Option<PathBuf>,
) {
    run_eval_4domain_with_val_dir(
        device,
        cfg,
        windows_per_domain,
        mode,
        eval_batch,
        ce_chunk,
        amp,
        ckpt_path,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn run_eval_4domain_with_val_dir(
    device: Device,
    cfg: KoraConfig,
    windows_per_domain: usize,
    mode: EvalPackingMode,
    eval_batch: usize,
    ce_chunk: usize,
    amp: impl Into<AmpPrecision>,
    ckpt_path: Option<PathBuf>,
    val_dir: Option<PathBuf>,
) {
    let use_32k = val_dir.is_some() || cfg.vocab == 32_768;
    if !use_32k {
        assert_eq!(
            cfg.vocab,
            crate::data::VOCAB_SIZE,
            "local_cache_v7 heldout requires an Arena25M vocabulary (or pass --val-dir for 32K val_510m)"
        );
    }
    let device = device.without_autodiff();
    let amp = amp.into();
    assert!(
        device.supports_dtype(amp.operand()),
        "device does not support requested {} precision",
        amp.as_str()
    );
    let mut model = KoraModel::new(&cfg, &device);
    let mut loads = KoraLoadStates::new(&cfg, &device);
    let rope = RopeTable::new(&cfg);
    if let Some(ref p) = ckpt_path {
        let arch_bin = KbinArchive::load(p).expect("failed loading eval checkpoint");
        load_pytorch_weights(&arch_bin, &mut model, &mut loads, &device);
        println!("loaded checkpoint -> {}", p.display());
    }
    let t0 = Instant::now();
    let (snapshot, eval_f16) = model.for_heldout(amp);
    let report = if use_32k {
        let dir = val_dir.unwrap_or_else(default_val_510m_dir);
        let evaluator =
            HeldoutEval32K::load(&dir, cfg.context, windows_per_domain).unwrap_or_else(|e| {
                panic!("failed loading 32K heldout set from {}: {e}", dir.display())
            });
        evaluator.evaluate(&snapshot, &loads, &rope, amp, &device)
    } else {
        let cache_dir = default_cache_dir();
        let evaluator = HeldoutEval4Domain::load_local_cache_v7(&cache_dir)
            .expect("failed loading 4-domain heldout set from local_cache_v7");
        evaluator.evaluate_with_mode(
            &snapshot,
            &loads,
            &cfg,
            &rope,
            cfg.context,
            windows_per_domain,
            mode,
            eval_batch,
            ce_chunk,
            eval_f16,
            &device,
        )
    };
    let dt = t0.elapsed().as_secs_f64();
    println!("=== Kora v3.0 Burn 4-Domain Heldout Eval ({dt:.2}s) ===");
    println!("{report}");
}

pub fn run_train(base_device: Device, args: TrainArgs) {
    let resume = args
        .preflight()
        .unwrap_or_else(|e| panic!("training preflight failed: {e}"));
    let horizon = args.horizon();
    assert!(
        args.preset.is_arena() || matches!(args.data, DataSource::Synthetic | DataSource::CorpusV2),
        "local_cache_v7 data requires --preset arena25m or arena25m-v4. For {:?} pass --data corpus-v2 --data-manifest PATH or --data synthetic",
        args.preset
    );
    assert!(
        !args.eval_4domain
            || args.preset.is_arena()
            || args.preset.is_32k()
            || args.val_dir.is_some(),
        "4-domain heldout requires an arena or native 32K preset or --val-dir PATH"
    );
    assert!(
        args.batch > 0 && args.accum > 0 && args.seq_len > 0,
        "batch, accum and seq must be positive"
    );
    assert!(
        !args.tri_swa || args.optim == OptimMode::Kora,
        "--tri-swa requires the Kora optimizer"
    );
    assert!(
        (!args.tri_swa && !args.power_ema) || args.eval_4domain || args.val_batches > 0,
        "--tri-swa and --power-ema require validation data"
    );
    assert!(
        args.mtp_weight.is_finite() && args.mtp_weight >= 0.0,
        "--mtp-weight must be finite and non-negative"
    );
    assert!(
        !(args.mtp_weight > 0.0 && args.grad_ckpt),
        "--mtp-weight is not currently supported with --grad-ckpt"
    );
    let precision = args.amp_precision();
    assert!(
        base_device.supports_dtype(precision.operand()),
        "device does not support requested {} precision",
        precision.as_str()
    );
    let eval_device = base_device.clone().without_autodiff();
    // Always strip any pre-existing autodiff/checkpointing wrapper before
    // enabling standard autodiff; `--grad-ckpt` uses `remat.rs` directly.
    let device = base_device.without_autodiff().autodiff();
    device.seed(args.seed);

    let accum = args.accum;
    let global_batch_tokens = args
        .batch
        .checked_mul(accum)
        .and_then(|b| b.checked_mul(args.seq_len))
        .expect("global batch token count overflow");
    let curriculum = args
        .curriculum
        .then(|| Curriculum1K2K4K::new(horizon, global_batch_tokens).expect("invalid curriculum"));
    let max_seq = if args.curriculum {
        args.seq_len.max(4096)
    } else {
        args.seq_len
    };

    let mut cfg = build_config(
        args.preset,
        args.arch,
        max_seq,
        args.vstack,
        args.mhc_ortho,
        args.bounded_relu2,
        args.fine_moe_top4,
        args.effective_hybrid_deltanet(),
        args.loop_core,
        args.loop_passes,
    );
    if args.deltanet_kda {
        cfg = cfg.with_deltanet_kda(true);
    }
    if args.shared_global_kv {
        cfg = cfg.with_shared_global_kv(true);
    }
    if args.zero_centered_rms {
        cfg = cfg.with_zero_centered_rms(true);
    }
    cfg = cfg
        .with_lean_isoparam(args.lean_isoparam)
        .with_adaptive_loop(args.adaptive_loop);
    cfg.adaptive_prior_beta = args.adaptive_prior_beta;
    cfg.adaptive_prior_tau = args.adaptive_prior_tau;
    cfg.adaptive_exit_threshold = args.adaptive_exit_threshold;
    if args.effective_no_sembank() {
        assert!(
            !args.sem_2d_balance,
            "--sem-2d-balance cannot be used with --no-sembank / --lean-v5"
        );
        cfg = cfg.with_no_sembank(true);
    } else if args.no_e2 {
        cfg = cfg.with_no_e2();
    }
    assert!(
        max_seq <= cfg.context,
        "requested sequence length {max_seq} exceeds preset context {}",
        cfg.context
    );
    let mut model = KoraModel::new(&cfg, &device);
    let census = model.census();
    if cfg.arch == ArchMode::Full {
        let expected = cfg.expected_full_counts();
        assert_eq!(
            census, expected,
            "Parameter census mismatch: actual={census:?} vs expected={expected:?}"
        );
    }

    let rope = RopeTable::new(&cfg);
    let mut loads = KoraLoadStates::new(&cfg, &device);
    if args.sem_2d_balance {
        loads.enable_sem_2d_balance(&device);
    }
    let sigreg = cfg
        .enable_e2_sigreg
        .then(|| AdaSemReg::new(E2_KNOTS, 3.0, &device));

    // Data sources
    let cache_dir = default_cache_dir();
    let mut train_ds = match args.data {
        DataSource::Synthetic => TrainDataset::Legacy(TokenDataset::synthetic(
            args.batch * accum * max_seq * 8,
            cfg.vocab,
            cfg.bos_id,
        )),
        DataSource::Cache256M => TrainDataset::Legacy(
            TokenDataset::load_train_mix(&cache_dir)
                .unwrap_or_else(|e| panic!("failed to load train mix: {e}")),
        ),
        DataSource::Unique512M => TrainDataset::Unique(
            Unique1GiBDataset::open_seeded(
                &cache_dir,
                &default_unique_manifest_path(),
                512,
                args.normalized_1gib,
                args.seed,
            )
            .unwrap_or_else(|e| panic!("failed to open 512 MiB unique dataset: {e}")),
        ),
        DataSource::Unique1GiB => TrainDataset::Unique(
            Unique1GiBDataset::open_seeded(
                &cache_dir,
                &default_unique_manifest_path(),
                1024,
                args.normalized_1gib,
                args.seed,
            )
            .unwrap_or_else(|e| panic!("failed to open 1 GiB unique dataset: {e}")),
        ),
        DataSource::CorpusV2 => {
            let manifest_path = args
                .data_manifest
                .as_deref()
                .expect("--data corpus-v2 requires --data-manifest PATH");
            let bos = u16::try_from(cfg.bos_id).expect("bos_id fits u16");
            TrainDataset::CorpusV2(Box::new(
                ShardedCorpusV2::open(manifest_path, cfg.vocab, bos).unwrap_or_else(|e| {
                    panic!(
                        "failed to open CorpusV2 manifest {}: {e}",
                        manifest_path.display()
                    )
                }),
            ))
        }
    };

    if args.curriculum
        && let TrainDataset::Unique(ds) = &mut train_ds
    {
        ds.set_global_batch_tokens(global_batch_tokens);
        let epoch_steps = ds.curriculum_epoch_steps(horizon, global_batch_tokens);
        println!("curriculum epoch: {epoch_steps} optimizer steps (schedule horizon {horizon})");
        if epoch_steps > horizon {
            eprintln!("The requested schedule ends before the unique epoch is exhausted.");
        }
    }

    let mut val_ds = if args.data == DataSource::Synthetic
        || (args.data == DataSource::CorpusV2 && !args.preset.is_arena())
    {
        TokenDataset::synthetic(args.batch * max_seq * 4, cfg.vocab, cfg.bos_id)
    } else {
        TokenDataset::load_val_en(&cache_dir)
            .unwrap_or_else(|e| panic!("failed to load val_en: {e}"))
    };

    let eval_4d = if args.eval_4domain {
        if args.val_dir.is_some() || cfg.vocab == 32_768 {
            let dir = args.val_dir.clone().unwrap_or_else(default_val_510m_dir);
            Some(HeldoutEvaluator::Flagship32K(
                HeldoutEval32K::load(&dir, args.seq_len, args.eval_windows).unwrap_or_else(|e| {
                    panic!(
                        "failed loading 32K 4-domain heldout evaluator from {}: {e}",
                        dir.display()
                    )
                }),
            ))
        } else {
            Some(HeldoutEvaluator::Arena16K(
                HeldoutEval4Domain::load_local_cache_v7(&cache_dir)
                    .expect("failed loading 4-domain heldout evaluator"),
            ))
        }
    } else {
        None
    };

    // Resume weights before creating optimizer (also ParamId-preserving!)
    if let Some(ref ckpt_path) = args.resume_ckpt {
        let arch = KbinArchive::load(ckpt_path).expect("failed loading resume checkpoint");
        load_pytorch_weights(&arch, &mut model, &mut loads, &device);
        println!("resumed weights + load states from {}", ckpt_path.display());
    }

    // Build selected optimizer. Decouple E2 loss toggle from v3.0 optimizer dynamics
    // (E4/E5/ZClip-4/Tri-SWA) so --no-e2 and --no-sembank remain isolated ablations.
    let mut kora_opt = if args.optim == OptimMode::Kora {
        let v30_dynamics = cfg.arch == ArchMode::Full;
        let mut sched = match args.schedule {
            ScheduleKind::Wsd510M => KoraSchedule::new(horizon, global_batch_tokens, v30_dynamics),
            ScheduleKind::CosineArena => {
                KoraSchedule::new_arena_cosine(horizon, global_batch_tokens, v30_dynamics)
            }
        };
        if let Some(custom_lr) = args.lr {
            sched.adam_peak = custom_lr;
        }
        let mut opt = Optim510M::new(&model, &cfg, sched, &device);
        opt.enable_swa = args.tri_swa;
        opt.enable_zclip4 = args.zclip4;
        opt.polar_precision = precision;
        opt.polar_express = args.polar_express;
        Some(opt)
    } else {
        None
    };
    let mut burn_opt =
        (args.optim != OptimMode::Kora).then(|| build_burn_optimizer(args.optim, args.zclip4));
    let legacy_buckets = (args.optim != OptimMode::Kora && args.zclip4)
        .then(|| model.zclip4_bucket_map(args.optim == OptimMode::Muon));
    let mut legacy_zclip = legacy_buckets
        .as_ref()
        .map(|b| ZClip4::new(b.clone(), &device));

    let mut grad_scaler = precision
        .needs_scaler()
        .then(|| DynamicGradScaler::new(args.loss_scale));

    let mut start_step = 1usize;
    if let Some(resume) = resume {
        let state_dir = &resume.dir;
        train_ds
            .restore_cursor(&resume.cursor)
            .expect("failed restoring dataset cursor");
        let w_path = state_dir.join("weights.kbin");
        let arch = KbinArchive::load(&w_path).expect("failed loading state weights.kbin");
        load_pytorch_weights(&arch, &mut model, &mut loads, &device);
        drop(arch);
        let kopt = kora_opt
            .as_mut()
            .expect("resume requires the Kora optimizer");
        let saved_cursor = kopt
            .load_state_full(&state_dir.join("optim.kbin"), &device, grad_scaler.as_mut())
            .expect("failed loading optim.kbin");
        start_step = resume
            .next_step(kopt.completed, &saved_cursor, args.steps)
            .expect("inconsistent training state");
        println!(
            "resumed full training state from {} (next_step={start_step}, schedule_steps={horizon})",
            state_dir.display()
        );
    }

    let eff_lr = args.effective_lr();

    println!("=== Kora Burn Trainer (Burn 0.22.1) ===");
    println!(
        "preset={:?} arch={:?} vstack={} mhc_ortho={} bounded_relu2={} moe={}x{}k{} deltanet={} kda={} shared_kv={} zc_rms={} e2={} sembank={} loop={}x mtp_w={:.2} sem2d={} optim={:?} polar_express={} power_ema={} precision={} grad_ckpt={} accum={} zclip4={} d={} L={} H={}/{} V={}",
        args.preset,
        args.arch,
        cfg.vstack,
        cfg.mhc_ortho,
        cfg.bounded_relu2,
        cfg.experts,
        cfg.expert_width,
        cfg.top_k,
        cfg.hybrid_deltanet,
        cfg.deltanet_kda,
        cfg.shared_global_kv,
        cfg.zero_centered_rms,
        cfg.enable_e2_sigreg,
        !cfg.no_sembank,
        cfg.loop_passes,
        args.mtp_weight,
        args.sem_2d_balance,
        args.optim,
        args.polar_express,
        args.power_ema,
        precision.as_str(),
        args.grad_ckpt,
        accum,
        args.zclip4,
        cfg.d,
        cfg.layers,
        cfg.heads,
        cfg.kv,
        cfg.vocab
    );
    println!(
        "census: stored={} ({:.2}M) | active={} ({:.2}M) | inactive={}",
        census.stored,
        census.stored as f64 / 1e6,
        census.active,
        census.active as f64 / 1e6,
        census.inactive
    );
    println!(
        "micro_batch={} accum={} seq={} tok/step={} ce_chunk={} lr={:.2e} | data={}",
        args.batch,
        accum,
        args.seq_len,
        global_batch_tokens,
        args.ce_chunk,
        eff_lr,
        train_ds.name()
    );

    let resumed_step = start_step - 1;
    let mut logged_candidates = args
        .resume_log(resumed_step)
        .expect("validate resumed training log");
    let skip_init = logged_candidates.contains("raw");
    let mut logger = args.create_logger(eff_lr).expect("create training log");
    let mut pool = PoolStats::default();
    if args.profile {
        device.sync().expect("sync initialization");
        pool.sample(&device);
        pool.report("Memory pool after initialization");
    }
    let mut tokens_seen = train_ds.state().tokens_seen();
    let mut evaluate_heldout = |ev: &HeldoutEvaluator,
                                m: &KoraModel,
                                l: &KoraLoadStates,
                                logger: &mut Option<RunLogger>,
                                step: usize,
                                tokens_seen: u64,
                                candidate: &str| {
        let (snapshot, eval_f16) = m.for_heldout(precision);
        let report = match ev {
            HeldoutEvaluator::Arena16K(ev16) => ev16.evaluate_with_mode(
                &snapshot,
                l,
                &cfg,
                &rope,
                args.seq_len,
                args.eval_windows,
                args.eval_mode,
                args.eval_batch,
                args.ce_chunk,
                eval_f16,
                &eval_device,
            ),
            HeldoutEvaluator::Flagship32K(ev32) => {
                ev32.evaluate(&snapshot, l, &rope, precision, &eval_device)
            }
        };
        if let Some(log) = logger
            && (step != resumed_step || logged_candidates.insert(candidate.to_owned()))
        {
            log.log_eval(&eval_metric(&report, step, tokens_seen, candidate))
                .expect("append 4-domain metrics");
        }
        report
    };
    let mut completed = resumed_step;
    if let Some(ref ev4) = eval_4d
        && !skip_init
    {
        let rep0 = evaluate_heldout(
            ev4,
            &model,
            &loads,
            &mut logger,
            completed,
            tokens_seen,
            "raw",
        );
        println!("val4_init | {}", rep0.format_summary());
    } else if eval_4d.is_none() && args.val_batches > 0 {
        let (mix0, base0, bpb0) =
            eval_val_bpb(&model, &mut val_ds, &rope, &loads, &cfg, &args, &device);
        println!("val_init  | mix_nll={mix0:.4} | base_nll={base0:.4} | bpb={bpb0:.4}");
    }

    let mut steady_t0 = None;
    let mut measured_steps = 0usize;
    let mut attempted_tokens = 0u64;
    let mut effective_tokens = 0u64;
    let mut last_log_step = completed;
    let mut window_valid_tokens = 0u64;
    let mut last_saved = None;
    let mut window_t0 = Instant::now();
    let mut prof = [0.0f64; 4]; // [data+layout, fwd+ce, bwd+clip, opt+commit]
    let mut power_ema = args.power_ema.then(PowerEma::default_kora_profiles);
    let mut pema_pending_tokens = 0u64;
    let pema_stride = if args.steps <= 40 { 1 } else { 20 };
    let mut mtp_head = (args.mtp_weight > 0.0).then(|| PretrainMtp1::new(&cfg, &device));
    let mut mtp_opt = (args.mtp_weight > 0.0).then(Mtp1Optimizer::new);
    if let Some(ref head) = mtp_head {
        println!(
            "pretrain_mtp1: weight={:.3} params={} (discarded at inference)",
            args.mtp_weight,
            head.param_count()
        );
    }

    for step in start_step..=args.steps {
        let steady = step > args.warmup_steps;
        if steady && steady_t0.is_none() {
            // Includes zero warmup and a resume beyond the warmup boundary.
            device.sync().expect("sync warmup");
            let now = Instant::now();
            steady_t0 = Some(now);
            window_t0 = now;
        }
        let t0 = Instant::now();
        let log_every = if args.steps <= 20 { 1 } else { 5 };
        let should_log = args.profile || !steady || step % log_every == 0 || step == args.steps;
        let (step_seq, step_accum, step_micro) = if let Some(ref curr) = curriculum {
            let s_len = curr.context(step).expect("curriculum context");
            let g_batch = curr.batch_size(step).expect("curriculum batch");
            let (a, m_batch) = step_batches(g_batch, args.batch);
            (s_len, a, m_batch)
        } else {
            (args.seq_len, accum, args.batch)
        };
        let step_tokens = step_micro * step_accum * step_seq;
        assert_eq!(
            step_tokens, global_batch_tokens,
            "curriculum dropped tokens"
        );
        // Fetch each token once. Retain the small ID tensors for AMP retries,
        // never the quadratic layouts or activation graphs.
        let progress = (step.saturating_sub(1) as f64) / (horizon.max(1) as f64);
        let batches =
            train_ds.step_batches(step_micro, step_accum, step_seq, progress, &cfg, &device);
        let should_log =
            should_log || matches!(&train_ds, TrainDataset::Unique(ds) if ds.epoch_complete());
        let valid_global: usize = batches.iter().map(|(_, n)| *n).sum();
        if valid_global == 0 {
            println!(
                "unique epoch exhausted after step {completed} ({tokens_seen} valid targets), finalizing"
            );
            break;
        }
        let fetch_ms = t0.elapsed().as_secs_f64() * 1e3;

        let kora_rates = kora_opt.as_ref().map(|o| o.prepare(step));
        if let Some(r) = kora_rates {
            r.apply_regularizers(&mut model, &cfg);
        }
        let e2_lam = if !cfg.enable_e2_sigreg {
            0.0
        } else if let Some(r) = kora_rates {
            r.e2_lambda
        } else {
            e2_lambda(step, horizon.max(20))
        };

        let mut dt_data = fetch_ms;
        let mut dt_fwd = 0.0f64;
        let mut dt_bwd = 0.0f64;
        let mut dt_opt = 0.0f64;
        loop {
            if steady {
                attempted_tokens += step_tokens as u64;
            }
            let amp_scale = grad_scaler.as_ref().map_or(1.0, |s| s.scale);
            let mut acc_grads: Option<GradientsParams> = None;
            let mut acc_mtp_grads: Option<GradientsParams> = None;
            let mut sum_moe: Vec<Tensor<1>> = Vec::new();
            let mut sum_sem: Vec<(Tensor<2>, Tensor<2>)> = Vec::new();
            let mut sum_sem_gates: Vec<Tensor<1>> = Vec::new();
            let sum_valid = Tensor::<1>::full([1], valid_global as f32, &device);
            let mut loss_acc = Tensor::<1>::zeros([1], &device);
            let mut mix_acc = Tensor::<1>::zeros([1], &device);
            let mut base_acc = Tensor::<1>::zeros([1], &device);
            let mut reg_acc = Tensor::<1>::zeros([1], &device);
            let mut exit_metrics =
                (cfg.adaptive_loop && should_log).then(|| Tensor::<1>::zeros([2], &device));

            for (micro, (batch, valid)) in batches.iter().enumerate() {
                let tm0 = Instant::now();
                let weight = *valid as f32 / valid_global as f32;
                let layout = DocumentLayout::build(
                    &batch.x_cpu,
                    &batch.y_cpu,
                    step_micro,
                    step_seq,
                    cfg.bos_id,
                    cfg.vocab as u32,
                    &rope,
                    &device,
                );
                if args.profile {
                    device.sync().expect("sync data");
                    pool.sample(&device);
                }
                let tm1 = Instant::now();

                // Retries and resumed steps must replay dropout and E2 projections.
                let micro_seed = derive_micro_seed(args.seed, step, micro);
                let scale = amp_scale * weight;
                let mut tm2 = tm1;
                let (loss, info, micro_grads, micro_mtp_grads) = if args.grad_ckpt {
                    let out = remat::forward_backward_remat_with_ce(
                        &model,
                        batch.x.clone(),
                        &batch.y_cpu,
                        &layout,
                        &loads,
                        sigreg.as_ref(),
                        e2_lam,
                        scale,
                        micro_seed,
                        precision,
                        |h, emb, ptr| {
                            let ce = copy::copy_ce_loss_and_grads_chunked(
                                h,
                                emb,
                                &batch.y,
                                ptr,
                                &layout,
                                args.ce_chunk,
                                model.z_loss,
                                model.base_anchor,
                                scale,
                                precision,
                            );
                            if args.profile {
                                device.sync().expect("sync fwd");
                                pool.sample(&device);
                            }
                            tm2 = Instant::now();
                            ce
                        },
                    );
                    let info = ForwardInfo {
                        mix_nll: out.info.mix_nll.autodiff(),
                        base_nll: out.info.base_nll.autodiff(),
                        sigreg_loss: out.info.sigreg_loss.autodiff(),
                        adaptive_expected_depth: out
                            .info
                            .adaptive_expected_depth
                            .map(Tensor::autodiff),
                        adaptive_kl_loss: out.info.adaptive_kl_loss.map(Tensor::autodiff),
                        moe_counts: out
                            .info
                            .moe_counts
                            .into_iter()
                            .map(Tensor::autodiff)
                            .collect(),
                        sem_counts: out
                            .info
                            .sem_counts
                            .into_iter()
                            .map(|(a, b)| (a.autodiff(), b.autodiff()))
                            .collect(),
                        sem_gate_valid_sums: out
                            .info
                            .sem_gate_valid_sums
                            .into_iter()
                            .map(Tensor::autodiff)
                            .collect(),
                    };
                    (out.loss.autodiff(), info, out.grads, None)
                } else {
                    device.seed(micro_seed);
                    let (h, moe_counts, sem_counts, sem_gate_sums, reg_loss, _, exits) = model
                        .forward_inner(
                            batch.x.clone(),
                            &layout,
                            &loads,
                            sigreg.as_ref(),
                            e2_lam,
                            true,
                            precision,
                        );
                    let ptr = model
                        .pointer
                        .as_ref()
                        .map(|p| p.forward(h.clone(), &batch.y_cpu, &layout, true, precision));
                    let emb_full = model.emb.val();
                    let emb_lm = if model.output_vocab < model.vocab {
                        emb_full
                            .clone()
                            .slice([0..model.output_vocab, 0..model.d_model])
                    } else {
                        emb_full.clone()
                    };
                    let ce = copy::copy_ce_loss_and_grads_chunked(
                        &h,
                        &emb_lm,
                        &batch.y,
                        ptr.as_ref(),
                        &layout,
                        args.ce_chunk,
                        model.z_loss,
                        model.base_anchor,
                        scale,
                        precision,
                    );
                    let mtp_res = mtp_head.as_ref().and_then(|head| {
                        head.forward_and_ce_grads(
                            &h,
                            &emb_full,
                            &emb_lm,
                            &batch.y_cpu,
                            &layout.docs_cpu,
                            cfg.bos_id,
                            args.ce_chunk,
                            scale * args.mtp_weight,
                            precision,
                        )
                    });
                    if args.profile {
                        device.sync().expect("sync fwd");
                        pool.sample(&device);
                    }
                    tm2 = Instant::now();

                    let total_demb_lm = if let Some((_, ref mtp_out)) = mtp_res {
                        ce.demb_lm + mtp_out.demb_lm.clone()
                    } else {
                        ce.demb_lm
                    };
                    let mut proxy = (h * ce.dh).sum()
                        + (emb_lm * total_demb_lm).sum()
                        + exits.add_penalty(reg_loss.clone(), model.adaptive_prior_beta) * scale;
                    if let Some((h_mtp, mtp_out)) = mtp_res {
                        proxy = proxy + (h_mtp * mtp_out.dh_mtp).sum();
                    }
                    if let Some(p) = ptr {
                        proxy = proxy
                            + (p.pre_gate * ce.d_pre_gate.expect("pre_gate gradient")).sum()
                            + (p.target_mass * ce.d_target_mass.expect("target_mass gradient"))
                                .sum()
                            + (p.guard_weight * ce.d_guard_weight.expect("guard_weight gradient"))
                                .sum();
                    }
                    let sigreg_detached = reg_loss.detach().set_require_grad(false);
                    let loss = exits
                        .add_penalty(
                            ce.metrics.total_loss.autodiff() + sigreg_detached.clone(),
                            model.adaptive_prior_beta,
                        )
                        .detach();
                    let info = ForwardInfo {
                        mix_nll: ce.metrics.mix_nll.autodiff(),
                        base_nll: ce.metrics.base_nll.autodiff(),
                        sigreg_loss: sigreg_detached,
                        adaptive_expected_depth: exits.depth.map(Tensor::detach),
                        adaptive_kl_loss: exits.kl.map(Tensor::detach),
                        moe_counts,
                        sem_counts,
                        sem_gate_valid_sums: sem_gate_sums,
                    };
                    let mut raw_grads = proxy.backward();
                    let micro_mtp = mtp_head
                        .as_ref()
                        .map(|head| head.extract_grads(&mut raw_grads));
                    let micro_grads = GradientsParams::from_grads(raw_grads, &model);
                    (loss, info, micro_grads, micro_mtp)
                };

                loss_acc = loss_acc + loss.detach().set_require_grad(false) * weight;
                if batches.len() == 1 {
                    acc_grads = Some(micro_grads);
                    acc_mtp_grads = micro_mtp_grads;
                } else {
                    accumulate_grads(&model, &mut acc_grads, micro_grads, 1.0);
                    if let (Some(head), Some(mg)) = (mtp_head.as_ref(), micro_mtp_grads) {
                        accumulate_grads(head, &mut acc_mtp_grads, mg, 1.0);
                    }
                }

                if micro == 0 {
                    sum_moe = info.moe_counts;
                    sum_sem = info.sem_counts;
                    sum_sem_gates = info.sem_gate_valid_sums;
                } else {
                    for (a, b) in sum_moe.iter_mut().zip(info.moe_counts) {
                        *a = a.clone() + b;
                    }
                    for ((ai, aj), (bi, bj)) in sum_sem.iter_mut().zip(info.sem_counts) {
                        *ai = ai.clone() + bi;
                        *aj = aj.clone() + bj;
                    }
                    for (a, b) in sum_sem_gates.iter_mut().zip(info.sem_gate_valid_sums) {
                        *a = a.clone() + b;
                    }
                }
                mix_acc = mix_acc + info.mix_nll.mul_scalar(weight);
                base_acc = base_acc + info.base_nll.mul_scalar(weight);
                reg_acc = reg_acc + info.sigreg_loss.mul_scalar(weight);
                if let Some(acc) = exit_metrics.take() {
                    let depth = info.adaptive_expected_depth.expect("Ouro depth");
                    let kl = info.adaptive_kl_loss.expect("Ouro KL");
                    exit_metrics = Some(acc + Tensor::cat(vec![depth, kl], 0) * weight);
                }

                if args.profile {
                    device.sync().expect("sync bwd");
                    pool.sample(&device);
                }
                let tm3 = Instant::now();
                dt_data += (tm1 - tm0).as_secs_f64() * 1e3;
                dt_fwd += (tm2 - tm1).as_secs_f64() * 1e3;
                dt_bwd += (tm3 - tm2).as_secs_f64() * 1e3;
            }

            let mut grads = acc_grads.expect("at least one microbatch");
            let t_opt0 = Instant::now();

            let sq_norms = if let Some(ref mut scaler) = grad_scaler {
                let previous_scale = scaler.scale;
                if !scaler.unscale_with_loss(
                    &model,
                    &mut grads,
                    loss_acc,
                    kora_opt.as_mut(),
                    &device,
                ) {
                    assert!(
                        scaler.scale < previous_scale,
                        "non-finite loss or gradients at minimum AMP scale on step {step}"
                    );
                    eprintln!(
                        "AMP overflow at step {step}, retrying the same batch with scale {}",
                        scaler.scale
                    );
                    dt_opt += t_opt0.elapsed().as_secs_f64() * 1e3;
                    continue;
                }
                None
            } else {
                let norms = check_finite_grads_and_loss(&model, &grads, &loss_acc, &device)
                    .unwrap_or_else(|| {
                        panic!("non-finite loss or gradients at step {step} ({precision:?}), optimizer update aborted")
                    });
                Some(norms)
            };

            let log_norms = should_log && logger.is_some() && args.zclip4;
            let (lr, norms) = if let Some(ref mut kopt) = kora_opt {
                let rates = kora_rates.unwrap();
                let (next_model, norms) = kopt.step_with_norms(
                    rates,
                    model,
                    grads,
                    &mut loads,
                    &sum_moe,
                    &sum_sem,
                    &sum_sem_gates,
                    sum_valid,
                    sq_norms.as_ref(),
                    &device,
                );
                model = next_model;
                (rates.lr("trunk_adam", 1.0), log_norms.then_some(norms))
            } else {
                let norms = legacy_buckets
                    .as_ref()
                    .filter(|_| log_norms)
                    .map(|b| legacy_norms(&model, &grads, b, sq_norms.as_ref(), &device));
                if let Some(zc) = &mut legacy_zclip {
                    zc.clip(&model, &mut grads, &device);
                }
                let warm = (horizon / 4).clamp(1, 10);
                let lr = if step <= warm {
                    eff_lr * (step as f64) / (warm as f64)
                } else {
                    eff_lr
                };
                model = burn_opt.as_mut().unwrap().step(lr, model, grads);
                loads.commit_usage(&sum_moe, &sum_sem, 0.025);
                loads.update_reader_gate_ema(&sum_sem_gates, sum_valid);
                (lr, norms)
            };
            if let (Some(head), Some(opt), Some(mg)) =
                (mtp_head.take(), mtp_opt.as_mut(), acc_mtp_grads.take())
            {
                mtp_head = Some(opt.step_with_grad_scale(lr, 1.0 / amp_scale, head, mg));
            }
            if should_log {
                device.sync().expect("sync step");
                if args.profile {
                    pool.sample(&device);
                }
            } else {
                device.flush().expect("flush step");
            }
            let t4 = Instant::now();
            dt_opt += (t4 - t_opt0).as_secs_f64() * 1e3;

            completed = step;
            window_valid_tokens += valid_global as u64;
            tokens_seen = train_ds.state().tokens_seen();
            if let Some(ref mut ema) = power_ema {
                pema_pending_tokens = pema_pending_tokens.saturating_add(valid_global as u64);
                if step == args.steps || step.is_multiple_of(pema_stride) {
                    ema.update(&model, &loads, pema_pending_tokens);
                    pema_pending_tokens = 0;
                }
            }
            if steady {
                measured_steps += 1;
                effective_tokens += valid_global as u64;
                if args.profile {
                    prof[0] += dt_data;
                    prof[1] += dt_fwd;
                    prof[2] += dt_bwd;
                    prof[3] += dt_opt;
                }
            }

            if should_log {
                let mut values = vec![mix_acc, base_acc, reg_acc];
                if let Some(norms) = norms {
                    values.extend(norms);
                }
                values.extend(exit_metrics);
                let metrics: Vec<f32> = Tensor::cat(values, 0)
                    .into_data()
                    .try_to_vec()
                    .expect("FP32 training metrics");
                let [mix_v, base_v, reg_v]: [f32; 3] = metrics[..3].try_into().unwrap();
                // Sync-to-sync average includes work submitted on unlogged steps.
                let now = Instant::now();
                let window_dt_secs = (now - window_t0).as_secs_f64();
                let dt_ms = window_dt_secs * 1e3 / (step - last_log_step) as f64;
                window_t0 = now;
                last_log_step = step;
                let step_tps = window_valid_tokens as f64 / window_dt_secs.max(f64::EPSILON);
                window_valid_tokens = 0;
                let bpb = (mix_v as f64) / (std::f64::consts::LN_2 * train_ds.bytes_per_token());
                let tag = if step <= args.warmup_steps {
                    "warm"
                } else {
                    "step"
                };
                let phase = kora_rates.map(|r| r.phase).unwrap_or("run");
                println!(
                    "{tag} {:>3}/{} [{phase:>6}] | mix={:.4} base={:.4} reg={:.5} | bpb={bpb:.4} | {:>7.1} ms | {:>7.0} tok/s",
                    step, args.steps, mix_v, base_v, reg_v, dt_ms, step_tps
                );
                if cfg.adaptive_loop {
                    let [depth, kl] = metrics[metrics.len() - 2..] else {
                        unreachable!()
                    };
                    println!(
                        "Ouro mean depth={depth:.4} KL={kl:.6} penalty={:.6}",
                        kl * cfg.adaptive_prior_beta
                    );
                }
                if let Some(log) = &mut logger {
                    log.log_step(&StepMetric {
                        step,
                        phase: phase.to_owned(),
                        tokens_seen,
                        mix_nll: mix_v.into(),
                        base_nll: base_v.into(),
                        bpb,
                        sigreg: reg_v.into(),
                        step_ms: dt_ms,
                        tok_per_sec: step_tps,
                        lr,
                        amp_scale,
                        zclip_norms: if log_norms {
                            metrics[3..7].try_into().expect("four ZClip norms")
                        } else {
                            [0.0; 4]
                        },
                    })
                    .expect("append training metrics");
                }
            }
            break;
        }
        if args.save_state.is_some() && args.save_every > 0 && step.is_multiple_of(args.save_every)
        {
            args.save_training_state(
                completed,
                &model,
                &loads,
                kora_opt.as_ref(),
                grad_scaler.as_ref(),
                &train_ds,
            )
            .expect("save periodic training state");
            last_saved = Some(train_ds.state());
        }
    }
    if let Some(ref mut ema) = power_ema
        && pema_pending_tokens > 0
    {
        ema.update(&model, &loads, pema_pending_tokens);
    }
    device.sync().expect("sync end");
    let steady_secs = steady_t0.map_or(0.0, |start| start.elapsed().as_secs_f64());
    let avg_tps = effective_tokens as f64 / steady_secs.max(f64::EPSILON);
    if args.profile {
        pool.sample(&device);
        pool.report("Memory pool sampled peaks");
    }

    if measured_steps > 0 {
        let avg_ms = (steady_secs * 1e3) / measured_steps as f64;
        let attempted_tps = attempted_tokens as f64 / steady_secs.max(f64::EPSILON);
        println!(
            "\n=== Steady Throughput ({measured_steps} steps after {} warmup) ===",
            args.warmup_steps
        );
        println!("  wall_s={steady_secs:.6} | avg_step={avg_ms:.2} ms");
        println!("  attempted_tokens={attempted_tokens} | attempted tok/s={attempted_tps:.0}");
        println!("  effective_tokens={effective_tokens} | effective tok/s={avg_tps:.0}");
        if let Some(ref sc) = grad_scaler {
            println!(
                "  amp_scale: {:.1} | overflow_retries: {}",
                sc.scale, sc.skipped_steps
            );
        }
        if args.profile {
            let n = measured_steps as f64;
            let tot = prof.iter().sum::<f64>().max(1e-6);
            println!(
                "  Data+Layout : {:>7.2} ms ({:>5.1}%)",
                prof[0] / n,
                100.0 * prof[0] / tot
            );
            println!(
                "  Fwd+CopyCE  : {:>7.2} ms ({:>5.1}%)",
                prof[1] / n,
                100.0 * prof[1] / tot
            );
            println!(
                "  Bwd+Accum   : {:>7.2} ms ({:>5.1}%)",
                prof[2] / n,
                100.0 * prof[2] / tot
            );
            println!(
                "  Optim+Commit: {:>7.2} ms ({:>5.1}%)",
                prof[3] / n,
                100.0 * prof[3] / tot
            );
        }
    }

    // A resume checkpoint must pair raw weights and loads with their matching moments.
    if last_saved.as_ref() != Some(&train_ds.state()) {
        args.save_training_state(
            completed,
            &model,
            &loads,
            kora_opt.as_ref(),
            grad_scaler.as_ref(),
            &train_ds,
        )
        .expect("save final training state");
    }

    // Optional Tri-SWA / Power-EMA candidate selection (`raw` vs `tri_*` vs `pema_*`)
    let mut selected_report = None;
    let has_swa = args.tri_swa && kora_opt.as_ref().is_some_and(|k| k.swa.count >= 2);
    let has_pema = power_ema.as_ref().is_some_and(|e| e.updates() >= 2);
    if has_swa || has_pema {
        let raw_snap = snapshot_pytorch_weights(&model, &loads);
        let mut score_model = |m: &KoraModel, l: &KoraLoadStates, candidate: &str| {
            if let Some(ref ev4) = eval_4d {
                let report =
                    evaluate_heldout(ev4, m, l, &mut logger, completed, tokens_seen, candidate);
                (report.mix_bpb, Some(report))
            } else {
                (
                    eval_val_bpb(m, &mut val_ds, &rope, l, &cfg, &args, &device).2,
                    None,
                )
            }
        };
        let (raw_bpb, raw_report) = score_model(&model, &loads, "raw");
        selected_report = raw_report;
        let mut best_name = String::from("raw");
        let mut best_bpb = raw_bpb;
        let mut summary_parts = vec![format!("raw={raw_bpb:.4}")];

        if has_swa && let Some(ref kopt) = kora_opt {
            for cand in ["tri_linear", "tri_quad"] {
                kopt.swa
                    .install_candidate(cand, &mut model, &mut loads, &device)
                    .unwrap_or_else(|e| panic!("install {cand}: {e}"));
                let (bpb, report) = score_model(&model, &loads, cand);
                summary_parts.push(format!("{cand}={bpb:.4}"));
                if bpb < best_bpb {
                    best_bpb = bpb;
                    best_name = cand.to_owned();
                    selected_report = report;
                }
            }
        }

        if has_pema && let Some(ref ema) = power_ema {
            let names: Vec<String> = ema
                .profile_names()
                .into_iter()
                .map(ToOwned::to_owned)
                .collect();
            for pname in names {
                let cand = format!("pema_{pname}");
                ema.install_profile(&pname, &mut model, &mut loads, &device)
                    .unwrap_or_else(|e| panic!("install {cand}: {e}"));
                let (bpb, report) = score_model(&model, &loads, &cand);
                summary_parts.push(format!("{cand}={bpb:.4}"));
                if bpb < best_bpb {
                    best_bpb = bpb;
                    best_name = cand;
                    selected_report = report;
                }
            }
        }

        match best_name.as_str() {
            "raw" => load_pytorch_weights(&raw_snap, &mut model, &mut loads, &device),
            "tri_linear" | "tri_quad" => kora_opt
                .as_ref()
                .unwrap()
                .swa
                .install_candidate(&best_name, &mut model, &mut loads, &device)
                .unwrap(),
            other => {
                let pname = other.strip_prefix("pema_").expect("expected pema_* winner");
                power_ema
                    .as_ref()
                    .unwrap()
                    .install_profile(pname, &mut model, &mut loads, &device)
                    .unwrap();
            }
        }
        println!(
            "cand_sel  | {} -> selected {best_name} ({best_bpb:.4})",
            summary_parts.join(" ")
        );
    }

    let final_bpb = if let Some(ref ev4) = eval_4d {
        // The selected candidate was already scored and logged during Tri-SWA.
        let rep1 = selected_report.unwrap_or_else(|| {
            evaluate_heldout(
                ev4,
                &model,
                &loads,
                &mut logger,
                completed,
                tokens_seen,
                "raw",
            )
        });
        println!("val4_final| {}", rep1.format_summary());
        Some(rep1.mix_bpb)
    } else if args.val_batches > 0 {
        let (mix1, base1, bpb1) =
            eval_val_bpb(&model, &mut val_ds, &rope, &loads, &cfg, &args, &device);
        println!("val_final | mix_nll={mix1:.4} | base_nll={base1:.4} | bpb={bpb1:.4}");
        Some(bpb1)
    } else {
        None
    };
    if let Some(log) = &logger {
        args.finish_log(
            log,
            RunSummary {
                steps: completed,
                tokens_seen,
                elapsed_secs: steady_secs,
                avg_tok_per_sec: avg_tps,
                final_bpb,
                best_eval: None,
            },
            measured_steps,
        )
        .expect("write training summary and BPB charts");
    }

    if let Some(ref out_path) = args.save_ckpt {
        let n = save_pytorch_weights(&model, &loads, out_path).expect("failed saving checkpoint");
        println!("saved checkpoint ({n} tensors) -> {}", out_path.display());
    }

    if let Some(ref kora2_path) = args.export_kora2 {
        assert!(
            !cfg.vstack,
            "KORA2 v2 binary export targets standard Kora510M (--vstack=false)"
        );
        let nbytes = export_kora2(&model, &loads, &cfg, args.export_kora2_mode, kora2_path)
            .expect("failed exporting KORA2 v2 image");
        println!(
            "exported KORA2 v2 {} ({nbytes} bytes) -> {}",
            args.export_kora2_mode.as_str(),
            kora2_path.display()
        );
    }
}

/// Force 320 tokens onto two experts. Global top-capacity selection would let a
/// later token, another document, or another batch row evict an earlier route.
fn audit_overloaded_moe() {
    const B: usize = 2;
    const T: usize = 160;
    const BOS: usize = 80;
    let dev = Device::flex();
    dev.seed(9059);
    let mut cfg = KoraConfig::mini(ArchMode::Full);
    cfg.context = T;
    cfg.experts = 12; // Exercise the packed path beyond its small-matrix threshold.
    let model = KoraModel::new(&cfg, &dev);
    let mut loads = KoraLoadStates::new(&cfg, &dev);
    for moe in &mut loads.moe {
        let mut bias = vec![-5.0f32; cfg.experts];
        bias[..2].fill(5.0);
        moe.bias = Tensor::from_data(TensorData::new(bias, [cfg.experts]), &dev);
    }
    let rope = RopeTable::new(&cfg);
    let targets = vec![1; B * T];
    let run = |ids: &[u32]| {
        let layout = DocumentLayout::build(
            ids,
            &targets,
            B,
            T,
            cfg.bos_id,
            cfg.vocab as u32,
            &rope,
            &dev,
        );
        let x = Tensor::<2, Int>::from_data(
            TensorData::new(ids.iter().map(|&x| x as i32).collect(), [B, T]),
            &dev,
        );
        let (h, counts, _, _, _) =
            model.forward_features(x, &layout, &loads, None, 0.0, false, false);
        assert_eq!(counts.len(), cfg.routed_sites_list.len());
        for c in counts {
            let v = c.into_data().try_to_vec::<f32>().unwrap();
            assert_eq!(
                &v[..2],
                &[(B * T) as f32; 2],
                "expected forced router overload"
            );
        }
        h
    };
    let ids: Vec<_> = (0..B * T)
        .map(|p| {
            if p % BOS == 0 {
                0
            } else {
                1 + (p * 37 % 127) as u32
            }
        })
        .collect();
    let expected = run(&ids);
    let mut future = ids.clone();
    let mut prior = ids.clone();
    for p in 0..B * T {
        let changed = 1 + (p * 19 + 27) as u32 % 127;
        if p % T >= 40 && p % T != BOS {
            future[p] = changed;
        }
        if p % T > 0 && p % T < BOS {
            prior[p] = changed;
        }
    }
    let compare = |other: Tensor<3>, start: usize, end: usize| {
        let a = expected.clone().slice([0..B, start..end, 0..cfg.d]);
        let b = other.slice([0..B, start..end, 0..cfg.d]);
        let errors = (a - b).abs().into_data().try_to_vec::<f32>().unwrap();
        assert!(errors.iter().all(|e| e.is_finite()));
        errors.into_iter().fold(0.0f32, f32::max)
    };
    let future_diff = compare(run(&future), 0, 40);
    let bos_diff = compare(run(&prior), BOS, T);
    assert!(future_diff < 1e-6, "M=320 future leak: {future_diff}");
    assert!(bos_diff < 1e-6, "M=320 cross-BOS leak: {bos_diff}");
    println!(
        "[PASS] 2x160 overloaded MoE isolation: future={future_diff:.2e} cross-BOS={bos_diff:.2e}"
    );
}

/// Complete 10-check 0%-GPU CPU verification audit covering:
/// 1-7: Core Kora510M algebra, census, causality, cross-BOS isolation, 100% grad flow, Burn Muon train, .kbin round-trip
/// 8  : Exact `Optim510M` + `GradAccum=2` + `TriSWA` + bit-exact resumable `save_state`/`load_state`
/// 9  : Wave 14/15 `V_Stack` (`V1-V5`) causality, cross-BOS isolation, 100% grad flow, `Optim510M` loss drop & `.kbin` round-trip
/// 10 : Post-training Stage 2 (`KoraFlash` + `MtpHead`), Stage 3 (`SFT`), Stage 4 (`Dr.GRPO`).
pub fn run_cpu_audit() {
    println!("=== Kora v3.0 Burn Full 10-Check CPU Audit (Device::flex, 0% GPU) ===");

    // 1. Exact closed-form flagship 510M-A160M parameter algebra verification
    let cfg_510m = KoraConfig::flagship_510m(ArchMode::Full, 4096);
    cfg_510m.validate();
    let exp_510m = cfg_510m.expected_full_counts();
    assert_eq!(exp_510m.stored, 510_419_501, "510M stored count mismatch");
    assert_eq!(exp_510m.active, 160_064_045, "510M active count mismatch");
    println!(
        "[PASS  1/10] Flagship 510M-A160M algebra: stored={} active={} (exact match)",
        exp_510m.stored, exp_510m.active
    );

    for vstack in [false, true] {
        let arena = KoraConfig::arena_25m(ArchMode::Full, 1024).with_vstack(vstack);
        arena.validate();
        let counts = arena.expected_full_counts();
        assert_eq!(
            (counts.stored, counts.active, counts.inactive),
            (25_427_085, 13_630_605, 11_796_480)
        );
        assert_eq!(arena.routed_sites(), (2..10).collect::<Vec<_>>());
        assert_eq!(arena.output_vocab, 16_384);
        assert_eq!(KoraModel::new(&arena, &Device::flex()).census(), counts);
        println!("[PASS] Arena25M V_Stack={vstack} census {counts:?}");
    }
    audit_overloaded_moe();

    // 2. Live mini_510m instantiation & exact tensor census match
    let base_dev = Device::flex();
    let dev = base_dev.autodiff();
    dev.seed(4829);
    let cfg = KoraConfig::mini(ArchMode::Full);
    let model = KoraModel::new(&cfg, &dev);
    let census = model.census();
    let expected = cfg.expected_full_counts();
    assert_eq!(census, expected, "mini_510m census mismatch");
    assert_eq!((census.stored, census.active), (305_838, 256_686));
    println!(
        "[PASS  2/10] mini_510m live census: stored={} active={} inactive={} (exact match)",
        census.stored, census.active, census.inactive
    );

    let rope = RopeTable::new(&cfg);
    let loads = KoraLoadStates::new(&cfg, &dev);
    let t_len = 24usize;

    // 3. Strict zero future leak test
    let x1_cpu: Vec<u32> = vec![
        0, 5, 9, 14, 5, 9, 22, 31, 4, 8, 12, 19, 0, 7, 11, 15, 7, 11, 29, 33, 41, 18, 6, 3,
    ];
    let mut x2_cpu = x1_cpu.clone();
    for (pos, token) in x2_cpu[..t_len].iter_mut().enumerate().skip(12) {
        *token = if pos == 12 { 0 } else { 50 + (pos as u32) };
    }
    let dummy_y = vec![1u32; t_len];
    let lay1 = DocumentLayout::build(
        &x1_cpu,
        &dummy_y,
        1,
        t_len,
        cfg.bos_id,
        cfg.vocab as u32,
        &rope,
        &dev,
    );
    let lay2 = DocumentLayout::build(
        &x2_cpu,
        &dummy_y,
        1,
        t_len,
        cfg.bos_id,
        cfg.vocab as u32,
        &rope,
        &dev,
    );
    let t1 = Tensor::<2, Int>::from_data(
        TensorData::new(x1_cpu.iter().map(|&v| v as i32).collect(), [1, t_len]),
        &dev,
    );
    let t2 = Tensor::<2, Int>::from_data(
        TensorData::new(x2_cpu.iter().map(|&v| v as i32).collect(), [1, t_len]),
        &dev,
    );

    let (h1, _, _, _, _) =
        model.forward_features(t1.clone(), &lay1, &loads, None, 0.0, false, false);
    let (h2, _, _, _, _) = model.forward_features(t2, &lay2, &loads, None, 0.0, false, false);
    let future_diff: f32 = (h1.clone().slice([0..1, 0..12, 0..cfg.d])
        - h2.slice([0..1, 0..12, 0..cfg.d]))
    .abs()
    .max()
    .into_scalar();
    assert!(future_diff < 1e-6, "future leak detected: {future_diff}");
    println!("[PASS  3/10] Strict causality (future leak): max_abs_diff={future_diff:.2e}");

    // 4. Strict zero cross-BOS document leak
    let mut x3_cpu = x1_cpu.clone();
    for (pos, token) in x3_cpu[..12].iter_mut().enumerate().skip(1) {
        *token = 60 + (pos as u32);
    }
    let lay3 = DocumentLayout::build(
        &x3_cpu,
        &dummy_y,
        1,
        t_len,
        cfg.bos_id,
        cfg.vocab as u32,
        &rope,
        &dev,
    );
    let t3 = Tensor::<2, Int>::from_data(
        TensorData::new(x3_cpu.iter().map(|&v| v as i32).collect(), [1, t_len]),
        &dev,
    );
    let (h3, _, _, _, _) = model.forward_features(t3, &lay3, &loads, None, 0.0, false, false);
    let bos_diff: f32 = (h1.slice([0..1, 12..t_len, 0..cfg.d])
        - h3.slice([0..1, 12..t_len, 0..cfg.d]))
    .abs()
    .max()
    .into_scalar();
    assert!(
        bos_diff < 1e-6,
        "cross-BOS document leak detected: {bos_diff}"
    );
    println!("[PASS  4/10] Strict cross-BOS isolation: max_abs_diff={bos_diff:.2e}");

    // 5. Full backward gradient flow across EVERY Kora v3.0 subsystem
    let mut ds = TokenDataset::synthetic(512, cfg.vocab, cfg.bos_id);
    let batch = ds.next_batch(2, 32, &dev);
    let layout = DocumentLayout::build(
        &batch.x_cpu,
        &batch.y_cpu,
        2,
        32,
        cfg.bos_id,
        cfg.vocab as u32,
        &rope,
        &dev,
    );
    let sigreg = AdaSemReg::new(E2_KNOTS, 3.0, &dev);
    let (loss0, info0) = model.forward_loss(
        batch.x,
        batch.y,
        &batch.y_cpu,
        &layout,
        &loads,
        Some(&sigreg),
        0.006,
        17,
        true,
        false,
    );
    let raw_grads = loss0.backward();
    let grads = GradientsParams::from_grads(raw_grads, &model);
    struct GradChecker<'a> {
        grads: &'a GradientsParams,
        total: usize,
        present: usize,
        nonzero: usize,
    }
    impl<'a> ModuleVisitor for GradChecker<'a> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.total += 1;
            if let Some(g) = self.grads.get::<D>(param.id) {
                self.present += 1;
                let mx: f32 = g.abs().max().into_scalar();
                assert!(mx.is_finite(), "non-finite gradient detected!");
                if mx > 0.0 {
                    self.nonzero += 1;
                }
            }
        }
    }
    let mut gc = GradChecker {
        grads: &grads,
        total: 0,
        present: 0,
        nonzero: 0,
    };
    model.visit(&mut gc);
    assert_eq!(
        gc.present, gc.total,
        "some parameters received no gradient!"
    );
    assert!(
        gc.nonzero * 100 / gc.total >= 95,
        "too many zero gradients: {}/{}",
        gc.nonzero,
        gc.total
    );
    let sigreg_val: f32 = info0.sigreg_loss.into_scalar();
    println!(
        "[PASS  5/10] Full gradient flow: {}/{} params finite ({} nonzero) | sigreg={:.5}",
        gc.present, gc.total, gc.nonzero, sigreg_val
    );

    // 6. 6-step CPU training smoke with Burn Muon + AdamW + ZClip-4 + E2 AdaSemReg
    let mut model = model;
    let mut loads = loads;
    let mut optim = build_burn_optimizer(OptimMode::Muon, true);
    let mut zclip = ZClip4::new(model.zclip4_bucket_map(true), &dev);
    ds.reset();
    let fixed = ds.next_batch(2, 32, &dev);
    let fixed_layout = DocumentLayout::build(
        &fixed.x_cpu,
        &fixed.y_cpu,
        2,
        32,
        cfg.bos_id,
        cfg.vocab as u32,
        &rope,
        &dev,
    );
    let mut first_mix = 0.0f32;
    let mut last_mix = 0.0f32;
    for step in 1..=6usize {
        let (loss, info) = model.forward_loss(
            fixed.x.clone(),
            fixed.y.clone(),
            &fixed.y_cpu,
            &fixed_layout,
            &loads,
            Some(&sigreg),
            0.006,
            17,
            true,
            false,
        );
        let mv: f32 = info.mix_nll.into_scalar();
        if step == 1 {
            first_mix = mv;
        }
        last_mix = mv;
        let mut g = GradientsParams::from_grads(loss.backward(), &model);
        zclip.clip(&model, &mut g, &dev);
        model = optim.step(3e-3, model, g);
        loads.commit_usage(&info.moe_counts, &info.sem_counts, 0.025);
        loads.update_reader_gate_ema(
            &info.sem_gate_valid_sums,
            fixed_layout.valid_f.clone().sum(),
        );
    }
    assert!(
        last_mix < first_mix - 0.5,
        "expected strong loss drop on fixed batch: {first_mix:.4} -> {last_mix:.4}"
    );
    println!(
        "[PASS  6/10] 6-step Burn Muon+AdamW+ZClip4 train: mix_nll {first_mix:.4} -> {last_mix:.4} (delta={:.4})",
        last_mix - first_mix
    );

    // 7. Bit-exact checkpoint save -> fresh model reload round-trip
    let tmp_ckpt = std::env::temp_dir().join("kora_burn_audit_roundtrip.kbin");
    let n_saved = save_pytorch_weights(&model, &loads, &tmp_ckpt).expect("save ckpt");
    let (h_before, _, _, _, _) = model.forward_features(
        fixed.x.clone(),
        &fixed_layout,
        &loads,
        None,
        0.0,
        false,
        false,
    );
    let mut model2 = KoraModel::new(&cfg, &dev);
    let mut loads2 = KoraLoadStates::new(&cfg, &dev);
    let reloaded = KbinArchive::load(&tmp_ckpt).expect("load ckpt");
    load_pytorch_weights(&reloaded, &mut model2, &mut loads2, &dev);
    let _ = std::fs::remove_file(&tmp_ckpt);
    let (h_after, _, _, _, _) = model2.forward_features(
        fixed.x.clone(),
        &fixed_layout,
        &loads2,
        None,
        0.0,
        false,
        false,
    );
    let rt_diff: f32 = (h_before - h_after).abs().max().into_scalar();
    assert!(rt_diff == 0.0, "checkpoint round-trip diff={rt_diff}");
    println!(
        "[PASS  7/10] Checkpoint round-trip ({n_saved} tensors): max_abs_diff={rt_diff:.2e} (bit-exact)"
    );

    // 8. Exact Optim510M + GradAccum=2 + TriSWA + bit-exact save_state/load_state resume
    dev.seed(4829);
    let mut k_model = KoraModel::new(&cfg, &dev);
    let mut k_loads = KoraLoadStates::new(&cfg, &dev);
    let mut sched = KoraSchedule::new(6, 128, true);
    sched.adam_peak = 2e-3;
    let mut k_opt = Optim510M::new(&k_model, &cfg, sched.clone(), &dev);

    let run_accum2_step = |step: usize,
                           m: KoraModel,
                           l: &mut KoraLoadStates,
                           opt: &mut Optim510M|
     -> (KoraModel, f32) {
        let rates = opt.prepare(step);
        let mut acc_g: Option<GradientsParams> = None;
        let mut s_moe: Vec<Tensor<1>> = Vec::new();
        let mut s_sem: Vec<(Tensor<2>, Tensor<2>)> = Vec::new();
        let mut s_gates: Vec<Tensor<1>> = Vec::new();
        let mut s_valid = Tensor::<1>::zeros([1], &dev);
        let mut m_nll = 0.0f32;
        for mb in 0..2 {
            let (loss, info) = m.forward_loss(
                fixed.x.clone(),
                fixed.y.clone(),
                &fixed.y_cpu,
                &fixed_layout,
                l,
                Some(&sigreg),
                rates.e2_lambda,
                17,
                true,
                false,
            );
            m_nll += info.mix_nll.into_scalar::<f32>() * 0.5;
            let mg = GradientsParams::from_grads(loss.mul_scalar(0.5).backward(), &m);
            accumulate_grads(&m, &mut acc_g, mg, 1.0);
            if mb == 0 {
                s_moe = info.moe_counts;
                s_sem = info.sem_counts;
                s_gates = info.sem_gate_valid_sums;
                s_valid = fixed_layout.valid_f.clone().sum();
            } else {
                for (a, b) in s_moe.iter_mut().zip(info.moe_counts) {
                    *a = a.clone() + b;
                }
                for ((ai, aj), (bi, bj)) in s_sem.iter_mut().zip(info.sem_counts) {
                    *ai = ai.clone() + bi;
                    *aj = aj.clone() + bj;
                }
                for (a, b) in s_gates.iter_mut().zip(info.sem_gate_valid_sums) {
                    *a = a.clone() + b;
                }
                s_valid = s_valid + fixed_layout.valid_f.clone().sum();
            }
        }
        let (nm, _norms) = opt.step(
            rates,
            m,
            acc_g.unwrap(),
            l,
            &s_moe,
            &s_sem,
            &s_gates,
            s_valid,
            &dev,
        );
        (nm, m_nll)
    };

    let mut k_mix0 = 0.0f32;
    for step in 1..=4usize {
        let (nm, mv) = run_accum2_step(step, k_model, &mut k_loads, &mut k_opt);
        k_model = nm;
        if step == 1 {
            k_mix0 = mv;
        }
    }
    let tmp_w = std::env::temp_dir().join("kora_audit_resume_w.kbin");
    let tmp_o = std::env::temp_dir().join("kora_audit_resume_o.kbin");
    save_pytorch_weights(&k_model, &k_loads, &tmp_w).expect("save resume w");
    let opt_tensors = k_opt
        .save_state(&tmp_o, &[11, 22, 33])
        .expect("save resume o");

    // Clone via reload into fresh model + optimizer
    let mut r_model = KoraModel::new(&cfg, &dev);
    let mut r_loads = KoraLoadStates::new(&cfg, &dev);
    let w_arch = KbinArchive::load(&tmp_w).expect("load resume w");
    load_pytorch_weights(&w_arch, &mut r_model, &mut r_loads, &dev);
    let mut r_opt = Optim510M::new(&r_model, &cfg, sched, &dev);
    let saved_cursor = r_opt.load_state(&tmp_o, &dev).expect("load resume o");
    assert_eq!(saved_cursor, vec![11, 22, 33]);
    let _ = std::fs::remove_file(&tmp_w);
    let _ = std::fs::remove_file(&tmp_o);

    let mut k_mix_end = 0.0f32;
    let mut r_mix_end = 0.0f32;
    for step in 5..=6usize {
        dev.seed(9000 + step as u64);
        let (nm1, mv1) = run_accum2_step(step, k_model, &mut k_loads, &mut k_opt);
        k_model = nm1;
        k_mix_end = mv1;
        dev.seed(9000 + step as u64);
        let (nm2, mv2) = run_accum2_step(step, r_model, &mut r_loads, &mut r_opt);
        r_model = nm2;
        r_mix_end = mv2;
    }
    let (hk_end, _, _, _, _) = k_model.forward_features(
        fixed.x.clone(),
        &fixed_layout,
        &k_loads,
        None,
        0.0,
        false,
        false,
    );
    let (hr_end, _, _, _, _) = r_model.forward_features(
        fixed.x.clone(),
        &fixed_layout,
        &r_loads,
        None,
        0.0,
        false,
        false,
    );
    let resume_diff: f32 = (hk_end - hr_end).abs().max().into_scalar();
    assert!(
        resume_diff < 1e-6,
        "Optim510M resume mismatch: diff={resume_diff:.3e} ({k_mix_end} vs {r_mix_end})"
    );
    assert!(
        k_mix_end < k_mix0 - 0.5,
        "Optim510M expected strong loss drop: {k_mix0:.4} -> {k_mix_end:.4}"
    );
    assert!(k_opt.swa.count >= 2, "TriSWA did not record snapshots");
    k_opt
        .swa
        .install_candidate("tri_linear", &mut k_model, &mut k_loads, &dev)
        .expect("TriSWA tri_linear install");
    k_opt
        .swa
        .install_candidate("tri_quad", &mut k_model, &mut k_loads, &dev)
        .expect("TriSWA tri_quad install");
    println!(
        "[PASS  8/10] Optim510M + GradAccum=2 + TriSWA ({} snaps) + resume ({opt_tensors} opt tensors): mix_nll {k_mix0:.4}->{k_mix_end:.4}, resume_diff={resume_diff:.2e}",
        k_opt.swa.count
    );

    // 9. Wave 14/15 V_Stack (V1-V5) causality, cross-BOS isolation, 100% grad flow, Optim510M train & .kbin round-trip
    dev.seed(7777);
    let vcfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
    let mut vmodel = KoraModel::new(&vcfg, &dev);
    let mut vloads = KoraLoadStates::new(&vcfg, &dev);
    let v_census = vmodel.census();
    assert_eq!(v_census, vcfg.expected_full_counts());
    assert!(
        v_census.stored > census.stored,
        "V_Stack should add V2/V3/V4/V5 parameters"
    );
    let (vh1, _, _, _, _) = vmodel.forward_features(t1, &lay1, &vloads, None, 0.0, false, false);
    let (vh2, _, _, _, _) = vmodel.forward_features(
        Tensor::<2, Int>::from_data(
            TensorData::new(x2_cpu.iter().map(|&v| v as i32).collect(), [1, t_len]),
            &dev,
        ),
        &lay2,
        &vloads,
        None,
        0.0,
        false,
        false,
    );
    let v_fut: f32 = (vh1.clone().slice([0..1, 0..12, 0..vcfg.d])
        - vh2.slice([0..1, 0..12, 0..vcfg.d]))
    .abs()
    .max()
    .into_scalar();
    assert!(v_fut < 1e-6, "V_Stack future leak: {v_fut}");
    let (vh3, _, _, _, _) = vmodel.forward_features(
        Tensor::<2, Int>::from_data(
            TensorData::new(x3_cpu.iter().map(|&v| v as i32).collect(), [1, t_len]),
            &dev,
        ),
        &lay3,
        &vloads,
        None,
        0.0,
        false,
        false,
    );
    let v_bos: f32 = (vh1.slice([0..1, 12..t_len, 0..vcfg.d])
        - vh3.slice([0..1, 12..t_len, 0..vcfg.d]))
    .abs()
    .max()
    .into_scalar();
    assert!(v_bos < 1e-6, "V_Stack cross-BOS leak: {v_bos}");

    let mut vsched = KoraSchedule::new(4, 64, true);
    vsched.adam_peak = 2e-3;
    let mut vopt = Optim510M::new(&vmodel, &vcfg, vsched, &dev);
    let mut v_mix0 = 0.0f32;
    let mut v_mix_end = 0.0f32;
    for step in 1..=4usize {
        let rates = vopt.prepare(step);
        let (vloss, vinfo) = vmodel.forward_loss(
            fixed.x.clone(),
            fixed.y.clone(),
            &fixed.y_cpu,
            &fixed_layout,
            &vloads,
            Some(&sigreg),
            rates.e2_lambda,
            17,
            true,
            false,
        );
        let mv: f32 = vinfo.mix_nll.into_scalar();
        if step == 1 {
            v_mix0 = mv;
        }
        v_mix_end = mv;
        let vg = GradientsParams::from_grads(vloss.backward(), &vmodel);
        if step == 1 {
            let mut vgc = GradChecker {
                grads: &vg,
                total: 0,
                present: 0,
                nonzero: 0,
            };
            vmodel.visit(&mut vgc);
            // V2/V3 replace the old parameters, so every registered parameter is live.
            let expected_active = vgc.total;
            assert_eq!(
                vgc.present, expected_active,
                "V_Stack active grad count mismatch: present={} vs expected={expected_active} (total={})",
                vgc.present, vgc.total
            );
            assert_eq!(
                vgc.nonzero, expected_active,
                "V_Stack zero grads among active params: nonzero={} vs expected={expected_active}",
                vgc.nonzero
            );
        }
        let (nm, _) = vopt.step(
            rates,
            vmodel,
            vg,
            &mut vloads,
            &vinfo.moe_counts,
            &vinfo.sem_counts,
            &vinfo.sem_gate_valid_sums,
            fixed_layout.valid_f.clone().sum(),
            &dev,
        );
        vmodel = nm;
    }
    assert!(
        v_mix_end < v_mix0 - 0.3,
        "V_Stack expected loss drop: {v_mix0:.4} -> {v_mix_end:.4}"
    );
    let vsnap = snapshot_pytorch_weights(&vmodel, &vloads);
    let (vh_before, _, _, _, _) = vmodel.forward_features(
        fixed.x.clone(),
        &fixed_layout,
        &vloads,
        None,
        0.0,
        false,
        false,
    );
    let mut vmodel2 = KoraModel::new(&vcfg, &dev);
    let mut vloads2 = KoraLoadStates::new(&vcfg, &dev);
    load_pytorch_weights(&vsnap, &mut vmodel2, &mut vloads2, &dev);
    let (vh_after, _, _, _, _) =
        vmodel2.forward_features(fixed.x, &fixed_layout, &vloads2, None, 0.0, false, false);
    let v_rt: f32 = (vh_before - vh_after).abs().max().into_scalar();
    assert!(v_rt == 0.0, "V_Stack snapshot round-trip diff={v_rt}");
    println!(
        "[PASS  9/10] Wave 14/15 V_Stack (V1-V5, stored={}): fut={v_fut:.2e} bos={v_bos:.2e} mix {v_mix0:.4}->{v_mix_end:.4} rt={v_rt:.2e}",
        v_census.stored
    );

    // 10. Post-training stack: Stage 2 KoraFlash + MtpHead, Stage 3 ChatML SFT, Stage 4 Dr.GRPO
    posttrain::run_posttrain_cpu_audit();
    println!(
        "[PASS 10/10] Post-training stack (KoraFlash + MtpHead + ChatML SFT + Dr.GRPO) verified"
    );

    println!("\nALL 10/10 KORA v3.0 PURE-RUST BURN CPU AUDIT CHECKS PASSED!");
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "kora-train-test-{}-{}",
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

    #[test]
    fn micro_seeds_replay_across_retries_and_resume() {
        let args = TrainArgs::default();
        assert_eq!(
            (args.seed, args.save_every, args.schedule_steps),
            (4829, 0, None)
        );
        assert_eq!(args.horizon(), args.steps);
        let seeds = |step| (0..8).map(move |micro| derive_micro_seed(args.seed, step, micro));
        let continuous: Vec<_> = (1..=4).flat_map(seeds).collect();
        let retry: Vec<_> = seeds(3).collect();
        assert_eq!(retry, continuous[16..24]);
        assert_eq!(
            (3..=4).flat_map(seeds).collect::<Vec<_>>(),
            continuous[16..]
        );
        assert_eq!(
            continuous.iter().collect::<HashSet<_>>().len(),
            continuous.len()
        );
        assert_ne!(derive_micro_seed(u64::MAX, 1, 0), continuous[0]);
    }

    #[test]
    fn preflight_rejects_input_output_and_reserved_name_collisions() {
        let tmp = Scratch::new();
        let dir = tmp.0.join("future");
        let alias = tmp.0.join("unused/../future");
        let mut args = TrainArgs {
            save_state: Some(dir.clone()),
            ..TrainArgs::default()
        };
        for file in STATE_FILES {
            args.save_ckpt = Some(alias.join(file));
            assert!(validate_paths(&args).is_err(), "{file}");
            args.save_ckpt = None;
            args.export_kora2 = Some(alias.join(file));
            assert!(validate_paths(&args).is_err(), "{file}");
            args.export_kora2 = None;
        }
        args.save_ckpt = Some(alias.join("gen_00000042_0/weights.kbin"));
        assert!(validate_paths(&args).is_err());
        args.save_ckpt = None;
        assert!(paths_collide(&dir, &alias).unwrap());
        assert!(!paths_collide(&dir, &tmp.0.join("future2")).unwrap());
        args.resume_state = Some(alias.clone());
        assert!(args.preflight().is_err());
        args.save_state = None;
        args.save_ckpt = Some(dir.join("weights.kbin"));
        assert!(validate_paths(&args).is_err());
        args.resume_state = None;
        args.resume_ckpt = Some(alias.join("weights.kbin"));
        assert!(validate_paths(&args).is_err());
        args.save_ckpt = None;
        args.log_dir = Some(dir.clone());
        for file in LOG_FILES {
            args.resume_ckpt = Some(alias.join(file));
            assert!(validate_paths(&args).is_err(), "{file}");
        }
        args.resume_ckpt = None;
        args.save_ckpt = Some(alias.join("model.kbin"));
        args.export_kora2 = Some(dir.join("model.kbin"));
        assert!(validate_paths(&args).is_err());
        args.export_kora2 = Some(dir.join("inference.kora2"));
        args.preflight().unwrap();
        assert!(!dir.exists());
        #[cfg(windows)]
        {
            args.resume_ckpt = Some(dir.join("MODEL.KBIN"));
            assert!(validate_paths(&args).is_err());
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&tmp.0, tmp.0.join("link")).unwrap();
            args.resume_ckpt = Some(tmp.0.join("link/future/model.kbin"));
            assert!(validate_paths(&args).is_err());
        }
    }

    #[test]
    fn atomic_manifest_rejects_incomplete_or_incompatible_state() {
        let tmp = Scratch::new();
        let dir = &tmp.0;
        let mut args = TrainArgs {
            steps: 4000,
            schedule_steps: Some(8045),
            seed: u64::MAX,
            data: DataSource::Unique1GiB,
            resume_state: Some(dir.clone()),
            ..TrainArgs::default()
        };
        let cursor = DatasetCursorState {
            tokens_seen: 100,
            ..DatasetCursorState::zero()
        };
        let write_payloads = |stage: &Path| {
            fs::write(stage.join("weights.kbin"), b"weights").unwrap();
            fs::write(stage.join("optim.kbin"), b"moments").unwrap();
            cursor.save(&stage.join("cursor.json"))
        };
        args.publish_state(dir, 1000, write_payloads).unwrap();
        let first = args.preflight().unwrap().unwrap().dir;
        assert_eq!(first, dir.join("gen_00001000_0"));
        let initial = fs::read_to_string(first.join(STATE_MANIFEST)).unwrap();
        assert_eq!(args.validate_manifest(&initial, false).unwrap(), 1000);
        let pointer = fs::read(dir.join(CURRENT_STATE)).unwrap();
        let failed = args.publish_state(dir, 2000, |stage| {
            fs::write(stage.join("weights.kbin"), b"partial").unwrap();
            Err("simulated write error".into())
        });
        assert!(failed.is_err());
        fs::write(dir.join("current_state.json.tmp"), b"{").unwrap();
        fs::create_dir(dir.join(STATE_STAGE)).unwrap();
        assert_eq!(args.preflight().unwrap().unwrap().dir, first);
        assert_eq!(fs::read(dir.join(CURRENT_STATE)).unwrap(), pointer);
        args.publish_state(dir, 2000, write_payloads).unwrap();
        let resume = args.preflight().unwrap().unwrap();
        assert_eq!(resume.dir, dir.join("gen_00002000_1"));
        assert_eq!(fs::read(first.join("weights.kbin")).unwrap(), b"weights");
        assert_eq!(
            fs::read_to_string(first.join(STATE_MANIFEST)).unwrap(),
            initial
        );
        assert_eq!(
            fs::read(dir.join("gen_00002000_0/weights.kbin")).unwrap(),
            b"partial"
        );
        assert_eq!(resume.completed, Some(2000));
        assert_eq!(resume.cursor, SavedCursor::Legacy(cursor.clone()));
        assert_eq!(
            resume.next_step(2000, &cursor_words(&cursor), 4000),
            Ok(2001)
        );
        assert!(
            resume
                .next_step(1999, &cursor_words(&cursor), 4000)
                .is_err()
        );
        assert!(resume.next_step(2000, &[1, 2, 3], 4000).is_err());
        let json = fs::read_to_string(resume.dir.join(STATE_MANIFEST)).unwrap();
        for bad in [
            json.replace("2000", "4001"),
            json.replace("2000", "1500"),
            json.replace("8045", "8046"),
            json.replace("Kora", "Muon"),
            json.replace("true", "false"),
            json.replace("cursor.json", "legacy_cursor.json"),
            json.replace(&u64::MAX.to_string(), "0"),
            json.replace('{', r#"{"seed":0,"#),
            format!("{json} trailing"),
            "{}".into(),
        ] {
            fs::write(resume.dir.join(STATE_MANIFEST), bad).unwrap();
            assert!(args.preflight().is_err());
        }
        let old = format!(
            r#"{{"completed_step":2000,"schedule_steps":8045,"optim_mode":"Kora","has_optim":true,"cursor_file":"cursor.json","seed":{}}}"#,
            args.seed
        );
        fs::write(resume.dir.join(STATE_MANIFEST), &old).unwrap();
        assert!(args.preflight().is_err());
        fs::remove_file(resume.dir.join(STATE_MANIFEST)).unwrap();
        assert!(args.preflight().is_err());
        write_payloads(dir).unwrap();
        fs::write(dir.join(STATE_MANIFEST), old).unwrap();
        fs::write(
            dir.join(CURRENT_STATE),
            r#"{"generation":"../","completed_step":2000}"#,
        )
        .unwrap();
        assert!(args.preflight().is_err());
        fs::remove_file(dir.join(CURRENT_STATE)).unwrap();
        assert_eq!(args.preflight().unwrap().unwrap().completed, Some(2000));
        fs::remove_file(dir.join(STATE_MANIFEST)).unwrap();
        let legacy = args.preflight().unwrap().unwrap();
        assert_eq!(legacy.completed, None);
        assert_eq!(legacy.next_step(2000, &[], 4000), Ok(2001));
        fs::write(dir.join(PENDING_MANIFEST), json).unwrap();
        assert!(args.preflight().is_err());
        fs::remove_file(dir.join(PENDING_MANIFEST)).unwrap();
        for file in ["weights.kbin", "optim.kbin", "cursor.json"] {
            fs::remove_file(dir.join(file)).unwrap();
            assert!(args.preflight().is_err());
            write_payloads(dir).unwrap();
        }
        for optim in [OptimMode::AdamW, OptimMode::Muon] {
            args.optim = optim;
            assert!(args.preflight().is_err());
        }
    }

    #[test]
    fn manifest_binds_training_geometry_and_dynamics() {
        let args = TrainArgs {
            curriculum: true,
            data: DataSource::Unique1GiB,
            normalized_1gib: true,
            ..TrainArgs::default()
        };
        let manifest = args.manifest(7);
        assert_eq!(args.validate_manifest(&manifest, false), Ok(7));
        macro_rules! mismatch {
            ($field:ident, $other:expr) => {{
                let mut changed = args.clone();
                changed.$field = $other;
                assert!(
                    changed.validate_manifest(&manifest, false).is_err(),
                    stringify!($field)
                );
            }};
        }
        mismatch!(preset, Preset::Mini);
        mismatch!(arch, ArchMode::Dense);
        mismatch!(vstack, true);
        mismatch!(curriculum, false);
        mismatch!(batch, 4);
        mismatch!(accum, 2);
        mismatch!(seq_len, 2048);
        mismatch!(precision, Some(AmpPrecision::Bf16));
        mismatch!(lr, Some(1.0e-5));
        mismatch!(zclip4, false);
        mismatch!(tri_swa, true);
        mismatch!(schedule, ScheduleKind::CosineArena);
        mismatch!(schedule_steps, Some(21));
        mismatch!(seed, 8);
        mismatch!(data, DataSource::Unique512M);
        mismatch!(normalized_1gib, false);
        mismatch!(hybrid_deltanet, true);
        mismatch!(loop_core, true);
        mismatch!(loop_passes, 3);
        mismatch!(mtp_weight, 0.20);
        mismatch!(sem_2d_balance, true);
        let missing = manifest.replace(r#""curriculum":true,"#, "");
        assert!(args.validate_manifest(&missing, true).is_err());

        // Loop2 saved manifest must reject Loop3 and non-looped resume.
        let loop2 = TrainArgs {
            preset: Preset::Mini,
            hybrid_deltanet: true,
            loop_core: true,
            loop_passes: 2,
            ..TrainArgs::default()
        };
        let loop2_manifest = loop2.manifest(1);
        assert_eq!(loop2.validate_manifest(&loop2_manifest, false), Ok(1));
        let loop3 = TrainArgs {
            loop_passes: 3,
            ..loop2.clone()
        };
        assert!(loop3.validate_manifest(&loop2_manifest, false).is_err());
        let no_hybrid = TrainArgs {
            hybrid_deltanet: false,
            ..loop2.clone()
        };
        assert!(no_hybrid.validate_manifest(&loop2_manifest, false).is_err());
    }

    #[test]
    fn resume_state_rejects_loop_passes_change_and_matches_same_loop_passes() {
        let dir = Scratch::new();
        let state_dir = dir.0.join("state");
        let cont_ckpt = dir.0.join("cont.kbin");
        let resumed_ckpt = dir.0.join("resumed.kbin");
        let base = TrainArgs {
            preset: Preset::Mini,
            arch: ArchMode::Full,
            optim: OptimMode::Kora,
            data: DataSource::Synthetic,
            precision: Some(AmpPrecision::F32),
            batch: 1,
            accum: 1,
            seq_len: 16,
            steps: 2,
            schedule_steps: Some(3),
            warmup_steps: 1,
            val_batches: 0,
            seed: 4829,
            hybrid_deltanet: true,
            loop_core: true,
            loop_passes: 2,
            ..TrainArgs::default()
        };

        // 1. Continuous 2-step Loop2 reference.
        let mut cont = base.clone();
        cont.save_ckpt = Some(cont_ckpt.clone());
        run_train(Device::flex(), cont);

        // 2. Step 1 Loop2 with state save.
        let mut step1 = base.clone();
        step1.steps = 1;
        step1.save_state = Some(state_dir.clone());
        run_train(Device::flex(), step1);

        // 3. Attempting to resume Loop2 state with Loop3 must be rejected before training.
        let mut bad_loop3 = base.clone();
        bad_loop3.loop_passes = 3;
        bad_loop3.resume_state = Some(state_dir.clone());
        let err = bad_loop3
            .preflight()
            .err()
            .expect("Loop2 state must reject Loop3 resume");
        assert!(err.contains("loop_passes"), "unexpected error: {err}");

        // 4. Resuming with identical Loop2 must match continuous 2-step weights bit-for-bit.
        let mut resume = base;
        resume.resume_state = Some(state_dir);
        resume.save_ckpt = Some(resumed_ckpt.clone());
        run_train(Device::flex(), resume);

        assert_eq!(
            fs::read(&cont_ckpt).unwrap(),
            fs::read(&resumed_ckpt).unwrap(),
            "Loop2 resumed weights must match continuous run byte-for-byte"
        );
    }

    #[test]
    fn v5_150m_manifest_and_adaptive_lean_resume() {
        let mut args = TrainArgs {
            preset: Preset::Kora150M,
            arch: ArchMode::Full,
            optim: OptimMode::Kora,
            data: DataSource::Synthetic,
            precision: Some(AmpPrecision::F32),
            batch: 1,
            accum: 1,
            seq_len: 4096,
            steps: 2,
            schedule_steps: Some(3),
            warmup_steps: 1,
            val_batches: 0,
            seed: 4829,
            vstack: true,
            loop_passes: 3,
            adaptive_loop: true,
            lean_isoparam: true,
            adaptive_prior_tau: 0.7,
            adaptive_exit_threshold: 0.8,
            adaptive_prior_beta: 0.125,
            ..Default::default()
        };
        let manifest = args.manifest(1);
        assert!(args.preset.is_32k() && manifest.contains("Kora150M"));
        assert_eq!(args.validate_manifest(&manifest, false).unwrap(), 1);
        for change in [
            |a: &mut TrainArgs| a.adaptive_loop = false,
            |a: &mut TrainArgs| a.lean_isoparam = false,
            |a: &mut TrainArgs| a.adaptive_prior_tau = 1.0,
            |a: &mut TrainArgs| a.adaptive_prior_beta = 0.0,
            |a: &mut TrainArgs| a.adaptive_exit_threshold = 1.0,
            |a: &mut TrainArgs| a.preset = Preset::Flagship510M,
        ] {
            let mut other = args.clone();
            change(&mut other);
            assert!(other.validate_manifest(&manifest, false).is_err());
        }
        // Exercise the same optimizer, head and serialized tensors at CPU fixture scale.
        args.preset = Preset::Mini;
        args.seq_len = 8;
        let dir = Scratch::new();
        let state = dir.0.join("state");
        let continuous = dir.0.join("continuous.kbin");
        let resumed = dir.0.join("resumed.kbin");
        run_train(
            Device::flex(),
            TrainArgs {
                save_ckpt: Some(continuous.clone()),
                ..args.clone()
            },
        );
        run_train(
            Device::flex(),
            TrainArgs {
                steps: 1,
                save_state: Some(state.clone()),
                ..args.clone()
            },
        );
        run_train(
            Device::flex(),
            TrainArgs {
                resume_state: Some(state),
                save_ckpt: Some(resumed.clone()),
                ..args
            },
        );
        assert_eq!(fs::read(&continuous).unwrap(), fs::read(&resumed).unwrap());
        let arch = KbinArchive::load(&resumed).unwrap();
        for key in [
            "meta:adaptive_loop",
            "weight:ouro_halt.norm.gamma",
            "weight:ouro_halt.gate.weight",
            "weight:ouro_halt.gate.bias",
        ] {
            assert!(arch.tensors.contains_key(key), "{key}");
        }
    }

    #[test]
    fn v45_kda_shared_kv_zero_centered_and_lean_resume_bit_exact_and_guard_drift() {
        let dir = Scratch::new();
        let state_dir = dir.0.join("v45_state");
        let cont_ckpt = dir.0.join("v45_cont.kbin");
        let res_ckpt = dir.0.join("v45_res.kbin");
        let base = TrainArgs {
            preset: Preset::Mini,
            arch: ArchMode::Full,
            optim: OptimMode::Kora,
            data: DataSource::Synthetic,
            precision: Some(AmpPrecision::F32),
            batch: 1,
            accum: 1,
            seq_len: 16,
            steps: 2,
            schedule_steps: Some(3),
            warmup_steps: 1,
            val_batches: 0,
            seed: 4829,
            vstack: true,
            hybrid_deltanet: true,
            deltanet_kda: true,
            shared_global_kv: true,
            zero_centered_rms: true,
            loop_core: true,
            loop_passes: 2,
            ..TrainArgs::default()
        };

        let mut cont = base.clone();
        cont.save_ckpt = Some(cont_ckpt.clone());
        run_train(Device::flex(), cont);

        let mut step1 = base.clone();
        step1.steps = 1;
        step1.save_state = Some(state_dir.clone());
        run_train(Device::flex(), step1);

        for (label, mutate) in [
            (
                "deltanet_kda",
                Box::new(|a: &mut TrainArgs| a.deltanet_kda = false) as Box<dyn Fn(&mut TrainArgs)>,
            ),
            (
                "shared_global_kv",
                Box::new(|a: &mut TrainArgs| a.shared_global_kv = false),
            ),
            (
                "zero_centered_rms",
                Box::new(|a: &mut TrainArgs| a.zero_centered_rms = false),
            ),
            (
                "no_sembank",
                Box::new(|a: &mut TrainArgs| a.no_sembank = true),
            ),
            ("no_e2", Box::new(|a: &mut TrainArgs| a.no_e2 = true)),
        ] {
            let mut bad = base.clone();
            mutate(&mut bad);
            bad.resume_state = Some(state_dir.clone());
            let err = bad
                .preflight()
                .err()
                .unwrap_or_else(|| panic!("v4.5 manifest must reject {label} drift"));
            assert!(err.contains(label), "expected {label} error, got: {err}");
        }

        let mut resume = base.clone();
        resume.resume_state = Some(state_dir);
        resume.save_ckpt = Some(res_ckpt.clone());
        run_train(Device::flex(), resume);
        assert_eq!(
            fs::read(&cont_ckpt).unwrap(),
            fs::read(&res_ckpt).unwrap(),
            "v4.5 KDA+SharedKV+ZC+Loop2 resumed weights must match continuous run byte-for-byte"
        );

        // Verify Lean (--no-sembank) trains cleanly with v30_dynamics intact.
        let lean_ckpt = dir.0.join("lean.kbin");
        let lean = TrainArgs {
            no_sembank: true,
            no_e2: true,
            save_ckpt: Some(lean_ckpt.clone()),
            ..base
        };
        run_train(Device::flex(), lean);
        let archive = KbinArchive::load(&lean_ckpt).unwrap();
        assert!(!archive.tensors.contains_key("weight:bank.k1"));
        assert!(
            archive
                .tensors
                .contains_key("weight:layers.0.delta_kda_down.weight")
        );
    }

    #[test]
    fn unscaled_loss_and_all_gradient_ranks_are_checked_before_update() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&cfg, &dev);
        let opt = Optim510M::new(&model, &cfg, KoraSchedule::new(10, 32, true), &dev);
        let muon = &model.layers[2].experts.as_ref().unwrap().up;
        let loss = Tensor::<1>::ones([1], &dev);
        for precision in [AmpPrecision::F32, AmpPrecision::Bf16] {
            assert!(!precision.needs_scaler());
            let mut grads = GradientsParams::new();
            grads.register(model.final_norm.gamma.id, Tensor::<1>::ones([cfg.d], &dev));
            grads.register(model.emb.id, Tensor::<2>::ones(model.emb.dims(), &dev));
            grads.register(
                muon.id,
                Tensor::<3>::ones(muon.dims(), &dev).cast(precision.operand()),
            );
            let norms = check_finite_grads_and_loss(&model, &grads, &loss, &dev).unwrap();
            assert_eq!(norms.len(), 3);
            assert_eq!(
                norms[&muon.id].clone().into_scalar::<f32>(),
                muon.dims().iter().product::<usize>() as f32
            );
            let nan = Tensor::<1>::full([1], f32::NAN, &dev);
            assert!(check_finite_grads_and_loss(&model, &grads, &nan, &dev).is_none());
            for bad in [f32::INFINITY, f32::NAN] {
                grads.register(
                    muon.id,
                    Tensor::<3>::full(muon.dims(), bad, &dev).cast(precision.operand()),
                );
                assert!(check_finite_grads_and_loss(&model, &grads, &loss, &dev).is_none());
                assert_eq!(opt.completed, 0);
            }
        }
    }

    #[test]
    fn split_horizon_resume_matches_continuous_training() {
        let tmp = Scratch::new();
        let first = tmp.0.join("first");
        let second = tmp.0.join("second");
        let full = tmp.0.join("full");
        let dev = Device::flex();
        // Start both runs from one snapshot. Flex's process-wide RNG is also
        // used by other tests. Mini has no dropout and E2 starts after step 5.
        let cfg = KoraConfig::mini(ArchMode::Full);
        let initial = tmp.0.join("initial.kbin");
        save_pytorch_weights(
            &KoraModel::new(&cfg, &dev),
            &KoraLoadStates::new(&cfg, &dev),
            &initial,
        )
        .unwrap();
        let mut args = TrainArgs {
            preset: Preset::Mini,
            data: DataSource::Synthetic,
            precision: Some(AmpPrecision::F32),
            steps: 2,
            schedule_steps: Some(100),
            batch: 1,
            accum: 2,
            seq_len: 8,
            val_batches: 0,
            save_every: 1,
            resume_ckpt: Some(initial),
            save_state: Some(full.clone()),
            ..TrainArgs::default()
        };
        run_train(dev.clone(), args.clone());
        args.steps = 1;
        args.save_state = Some(first.clone());
        run_train(dev.clone(), args.clone());
        args.resume_ckpt = None;
        args.resume_state = Some(first);
        args.log_dir = Some(tmp.0.join("log"));
        args.save_state = Some(second.clone());
        args.steps = 2;
        args.schedule_steps = None;
        assert!(args.preflight().is_err());
        args.schedule_steps = Some(1);
        assert!(args.preflight().is_err());
        args.schedule_steps = Some(100);
        assert_eq!(args.preflight().unwrap().unwrap().completed, Some(1));
        run_train(dev.clone(), args.clone());
        let full = current_generation(&full).unwrap().unwrap().0;
        let second = current_generation(&second).unwrap().unwrap().0;
        for file in ["weights.kbin", "legacy_cursor.json", STATE_MANIFEST] {
            assert!(
                fs::read(full.join(file)).unwrap() == fs::read(second.join(file)).unwrap(),
                "{file}"
            );
        }
        let opt = KbinArchive::load(&second.join("optim.kbin")).unwrap();
        assert_eq!(opt.get("meta:completed").as_i32(), [2]);
        assert_eq!(opt.get("meta:schedule_steps").as_i32(), [100]);
        let cursor = DatasetCursorState::load(&second.join("legacy_cursor.json")).unwrap();
        assert_eq!(cursor.tokens_seen, 32);
        assert_eq!(opt.get("meta:cursor").as_i32(), cursor_words(&cursor));

        args.resume_state = args.save_state.take();
        assert!(args.preflight().is_err());
        args.save_every = 0;
        let log_dir = args.log_dir.as_ref().unwrap();
        let summary_path = log_dir.join("summary.json");
        let prior = fs::read_to_string(&summary_path)
            .unwrap()
            .replace(r#""avg_tok_per_sec":0.0"#, r#""avg_tok_per_sec":1234.5"#);
        fs::write(&summary_path, &prior).unwrap();
        let metrics = fs::read(log_dir.join("metrics.jsonl")).unwrap();
        run_train(dev, args.clone());
        assert_eq!(fs::read_to_string(summary_path).unwrap(), prior);
        assert_eq!(fs::read(log_dir.join("metrics.jsonl")).unwrap(), metrics);
        assert!(args.resume_log(1).is_err());
        let mut logger = args.create_logger(ADAM_PEAK).unwrap().unwrap();
        logger
            .log_eval(&Eval4DomainMetric {
                step: 2,
                tokens_seen: 32,
                seq_len: 8,
                en_bpb: 1.0,
                cosmo_bpb: 1.0,
                code_bpb: 1.0,
                wiki_bpb: 1.0,
                mix_bpb: 1.0,
                copy_gain_mix_bpb: 0.0,
                copy_gain_wiki_bpb: 0.0,
                candidate: "raw".into(),
            })
            .unwrap();
        assert!(args.resume_log(2).unwrap().contains("raw"));
    }

    #[test]
    fn unique_epoch_drains_partial_accumulation_once() {
        let dev = Device::flex();
        let cfg = KoraConfig::arena_25m(ArchMode::Full, 1024);
        let ds = Unique1GiBDataset::from_in_memory_shards(
            [vec![vec![3]], vec![vec![4]], vec![vec![5]]],
            cfg.bos_id as u16,
            1.0,
        )
        .unwrap()
        .with_schedule(4, 1, 4829)
        .unwrap();
        let mut train = TrainDataset::Unique(ds);
        let batches = train.step_batches(1, 8, 1, 0.0, &cfg, &dev);
        assert_eq!(batches.len(), 3);
        assert_eq!(train.state().tokens_seen(), 3);
        assert!(train.step_batches(1, 8, 1, 0.0, &cfg, &dev).is_empty());
        assert_eq!(train.state().tokens_seen(), 3);
    }

    #[test]
    fn explicit_precision_overrides_legacy_flag() {
        let mut args = TrainArgs::default();
        assert_eq!(args.amp_precision(), AmpPrecision::F16);
        assert_eq!(args.eval_mode, EvalPackingMode::ContiguousWindows);
        assert!(args.create_logger(ADAM_PEAK).unwrap().is_none());
        args.amp_f16 = false;
        assert_eq!(args.amp_precision(), AmpPrecision::F32);
        args.precision = Some(AmpPrecision::Bf16);
        assert_eq!(args.amp_precision(), AmpPrecision::Bf16);
    }

    #[test]
    fn curriculum_preserves_prime_and_composite_batches() {
        for (global, max_micro, expected) in [
            (3, 2, (3, 1)),
            (6, 4, (2, 3)),
            (5, 8, (1, 5)),
            (16, 8, (2, 8)),
        ] {
            let (accum, micro) = step_batches(global, max_micro);
            assert_eq!((accum, micro), expected);
            assert_eq!(accum * micro, global);
        }
    }

    #[test]
    fn large_moe_is_causal_and_document_local() {
        audit_overloaded_moe();
    }

    #[test]
    fn train_grad_ckpt_matches_full_graph_on_mini_full_and_vstack() {
        // Burn Flex shares a process-wide RNG across libtest threads; isolate
        // this seeded E2 comparison when running in parallel.
        if !std::env::args_os().any(|arg| arg == "--test-threads=1")
            && let Some(name) = std::thread::current().name().filter(|s| s.contains("::"))
        {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--test-threads=1"])
                .output()
                .expect("start isolated Flex parity test");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        for vstack in [false, true] {
            let tmp = Scratch::new();
            let dev = Device::flex();
            let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(vstack);
            let init_dev = dev.clone().autodiff();
            init_dev.seed(77);
            let model = KoraModel::new(&cfg, &init_dev);
            let loads = KoraLoadStates::new(&cfg, &init_dev);
            let init_ckpt = tmp.0.join("init.kbin");
            save_pytorch_weights(&model, &loads, &init_ckpt).unwrap();

            let ckpt_plain = tmp.0.join("plain.kbin");
            let ckpt_remat = tmp.0.join("remat.kbin");
            let base_args = TrainArgs {
                preset: Preset::Mini,
                arch: ArchMode::Full,
                vstack,
                data: DataSource::Synthetic,
                precision: Some(AmpPrecision::F32),
                steps: 2,
                schedule_steps: Some(20),
                batch: 1,
                accum: 2,
                seq_len: 8,
                ce_chunk: 4,
                val_batches: 0,
                seed: 123,
                resume_ckpt: Some(init_ckpt),
                ..TrainArgs::default()
            };
            run_train(
                dev.clone(),
                TrainArgs {
                    grad_ckpt: false,
                    save_ckpt: Some(ckpt_plain.clone()),
                    ..base_args.clone()
                },
            );
            run_train(
                dev,
                TrainArgs {
                    grad_ckpt: true,
                    save_ckpt: Some(ckpt_remat.clone()),
                    ..base_args
                },
            );

            let a = KbinArchive::load(&ckpt_plain).unwrap();
            let b = KbinArchive::load(&ckpt_remat).unwrap();
            assert_eq!(a.tensors.len(), b.tensors.len());
            let mut max_diff = 0.0f32;
            for (name, ta) in &a.tensors {
                let tb = b.get(name);
                assert_eq!(ta.shape, tb.shape, "shape mismatch on {name}");
                for (va, vb) in ta.as_f32().iter().zip(tb.as_f32()) {
                    assert!(
                        va.is_finite() && vb.is_finite(),
                        "non-finite weight on {name} (vstack={vstack})"
                    );
                    max_diff = max_diff.max((va - vb).abs());
                }
            }
            assert!(
                max_diff < 5e-5,
                "vstack={vstack}: grad_ckpt vs plain diverged by {max_diff:.3e}"
            );
        }
    }

    #[test]
    fn train_corpus_v2_wsd_and_bit_exact_resume() {
        let dir = Scratch::new();
        let write_shard = |stem: &str, docs: &[Vec<u16>]| -> (u64, u64) {
            let mut u16_bytes = Vec::new();
            let mut u64_bytes = Vec::new();
            let mut off = 0u64;
            u64_bytes.extend_from_slice(&off.to_le_bytes());
            for doc in docs {
                for &id in doc {
                    u16_bytes.extend_from_slice(&id.to_le_bytes());
                }
                off += doc.len() as u64;
                u64_bytes.extend_from_slice(&off.to_le_bytes());
            }
            fs::write(dir.0.join(format!("{stem}.u16")), &u16_bytes).unwrap();
            fs::write(dir.0.join(format!("{stem}.u64")), &u64_bytes).unwrap();
            (off, off * 4)
        };
        let web_docs: Vec<Vec<u16>> = (0..12)
            .map(|i| (0..18).map(|j| 8 + ((i * 7 + j) % 90) as u16).collect())
            .collect();
        let math_docs: Vec<Vec<u16>> = (0..12)
            .map(|i| (0..18).map(|j| 20 + ((i * 5 + j) % 90) as u16).collect())
            .collect();
        let (wt, wb) = write_shard("web_0000", &web_docs);
        let (mt, mb) = write_shard("math_0000", &math_docs);
        let manifest_path = dir.0.join("corpus_v2_manifest.json");
        fs::write(
            &manifest_path,
            format!(
                r#"{{
  "schema": "kora-corpus-v2",
  "profile": "mini_test",
  "vocab_size": 128,
  "bos_id": 0,
  "eos_id": 1,
  "tokenizer_sha256": "deadbeef",
  "decay_start_frac": 0.5,
  "domains": [
    {{
      "name": "web",
      "base_weight": 0.7,
      "anneal_weight": 0.2,
      "shards": [{{"stem": "web_0000", "documents": 12, "tokens": {wt}, "bytes": {wb}, "sha256_u16": "a", "sha256_u64": "b"}}]
    }},
    {{
      "name": "math",
      "base_weight": 0.3,
      "anneal_weight": 0.8,
      "shards": [{{"stem": "math_0000", "documents": 12, "tokens": {mt}, "bytes": {mb}, "sha256_u16": "c", "sha256_u64": "d"}}]
    }}
  ]
}}"#
            ),
        )
        .unwrap();

        let cont_ckpt = dir.0.join("cont.kbin");
        let res_ckpt = dir.0.join("res.kbin");
        let state_dir = dir.0.join("state");
        let base = TrainArgs {
            preset: Preset::Mini,
            arch: ArchMode::Full,
            vstack: true,
            deltanet_kda: true,
            loop_passes: 2,
            optim: OptimMode::Kora,
            data: DataSource::CorpusV2,
            data_manifest: Some(manifest_path),
            amp_f16: false,
            batch: 1,
            accum: 1,
            seq_len: 16,
            steps: 2,
            schedule_steps: Some(4),
            warmup_steps: 1,
            val_batches: 0,
            seed: 4829,
            ..Default::default()
        };
        let mut cont = base.clone();
        cont.save_ckpt = Some(cont_ckpt.clone());
        run_train(Device::flex(), cont);

        let mut s1 = base.clone();
        s1.steps = 1;
        s1.save_state = Some(state_dir.clone());
        run_train(Device::flex(), s1);

        let mut res = base;
        res.resume_state = Some(state_dir);
        res.save_ckpt = Some(res_ckpt.clone());
        run_train(Device::flex(), res);

        assert_eq!(
            fs::read(&cont_ckpt).unwrap(),
            fs::read(&res_ckpt).unwrap(),
            "CorpusV2 resumed run must match continuous run byte-for-byte"
        );
    }
}
