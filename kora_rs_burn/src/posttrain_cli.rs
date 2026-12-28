//! File-backed post-training runners for Kora. Input is UTF-8 JSONL.
//!
//! Stage 2 accepts {"text":"..."}, {"prompt":"...","response":"..."}
//! or ChatML messages. Stage 3 accepts prompt/answer pairs and ChatML conversations.
//! Stage 4 accepts {"prompt":"...","answer":"..."} with optional
//! "responses" sampled from the starting checkpoint. Without responses the
//! current policy generates a fresh group. --steps counts optimizer updates,
//! with a bounded number of extra attempts for constant-reward groups.
//! Use --schedule-steps for the full horizon when splitting SFT or RLVR.
//! Stage 4 stores the frozen reference and optimizer in the output KBIN.
//! Resume with --checkpoint OUT.kbin --resume --steps ADDITIONAL_UPDATES.
//! Online rollouts default to KV decoding for fixed-depth models. Adaptive
//! training retains soft exits. --no-kv-cache-rollout forces full prefixes.
//! --reward auto accepts math, tool calls and sandboxed Python tests.
//! Stage 2 accepts --sampler greedy|sample. Greedy windows skip distillation.
//! Stage 3 updates router biases at 0.005 unless --freeze-router is set.
//! All stages accept --log-dir. Stage 2 can initialize draft weights from
//! --flash-checkpoint and publish --export-kora2 with --export-kora2-mode
//! fp32 (default), bf16, q8_0 or q4_0 alongside the FP32 draft checkpoint.
//! The standard metrics.jsonl holds token NLLs and timing. objectives.jsonl
//! records the actual losses and stage diagnostics at the same step numbers.
//! RLVR does not project the base head a second time for logging, so its
//! base_nll is unset (zero). Skipped groups have no loss in objectives.jsonl.
//!
//! The caller supplies the base device. Training enables autodiff locally.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use burn::module::{Module, ModuleVisitor, Param, ParamGroup};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};

use crate::arch_flags::{ArchFlags, default_seq, parse_preset};
use crate::config::{ArchMode, KoraConfig};
use crate::dynamics::KoraLoadStates;
use crate::generate::{BpeTokenizer, GenerateConfig, Json, Sampler};
use crate::kbin::KbinArchive;
use crate::kora2_export::Kora2Mode;
use crate::kv_cache::KoraKvCache;
use crate::layers::{DocumentLayout, RopeTable, rms_norm_unit_3d};
use crate::model::KoraModel;
use crate::optim_kora::{KoraSchedule, Optim510M, accumulate_grads};
use crate::posttrain::{DrGrpoConfig, KoraFlash, SftSample};
use crate::telemetry::{RunLogger, RunSummary, StepMetric};
use crate::train::{Preset, paths_collide};

use crate::generate::CONTROLS;
use crate::posttrain::{
    SPECIAL_ASSISTANT, SPECIAL_BOS, SPECIAL_END, SPECIAL_EOS, SPECIAL_SYSTEM, SPECIAL_USER,
};

use crate::generate::{mixture_rows, token_tensor};
use crate::kbin::{load_pytorch_weights_strict, save_pytorch_weights};
use crate::kora2_posttrain_export::{
    export_kora2_with_posttrain, load_koraflash_kbin, save_koraflash_kbin,
    validate_kora2_architecture,
};
use crate::posttrain::{
    FORBIDDEN_RESPONSE_IDS, ReplayPointer, drgrpo_filter_active_groups, drgrpo_policy_loss_global,
    eligible_koraflash_anchors, filtered_policy_chunk, full_policy_kl, koraflash_distill_loss,
    sequence_filtered_policy_logprobs, sft_masked_ce_loss, sft_mixture_ce_loss,
    stage2_composite_loss, verify_replay_consistency,
};
use crate::telemetry::load_step_metrics;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RlvrRewardKind {
    Math,
    ToolCall,
    Python,
    Auto,
}

#[derive(Clone, Debug)]
pub struct PosttrainArgs {
    pub cfg: KoraConfig,
    pub checkpoint: PathBuf,
    pub data: Vec<PathBuf>,
    pub output: PathBuf,
    pub log_dir: Option<PathBuf>,
    /// Stage 2 weights only. The frozen target still comes from checkpoint.
    pub flash_checkpoint: Option<PathBuf>,
    pub export_kora2: Option<PathBuf>,
    pub export_kora2_mode: Kora2Mode,
    /// Optional only for mini, which has an embedded ASCII fixture.
    pub tokenizer: Option<PathBuf>,
    /// Additional optimizer updates, including after a resume.
    pub steps: usize,
    /// Optional total LR schedule horizon across resumed runs.
    pub schedule_steps: Option<usize>,
    /// Publish weights and optimizer every N completed steps.
    pub save_every: Option<usize>,
    pub lr: Option<f64>,
    pub seed: u64,
    pub ce_chunk: usize,
    pub distill: f32,
    /// Disable draft KL for every window, regardless of the JSONL sampler.
    pub greedy: bool,
    /// Zero keeps every eligible anchor.
    pub max_anchors: usize,
    /// Restore the optimizer and JSONL byte offsets alongside the weights.
    pub resume: bool,
    /// Keep SFT router biases fixed.
    pub freeze_router: bool,
    /// Paper 16 RLVR protection: scale LR multiplier on DeltaNet/KDA decay/write gates (`(0, 1]`).
    pub rlvr_deltanet_lr_scale: f64,
    /// Stage 4 RLVR verifier selection.
    pub reward_kind: RlvrRewardKind,
    pub sandbox_script: Option<PathBuf>,
    pub sandbox_timeout_secs: f64,
    pub kv_cache_rollout: bool,
    pub group_size: usize,
    pub grpo: DrGrpoConfig,
}

impl PosttrainArgs {
    pub fn new(
        cfg: KoraConfig,
        checkpoint: impl Into<PathBuf>,
        data: impl Into<PathBuf>,
        output: impl Into<PathBuf>,
    ) -> Self {
        let max_completion_tokens = 256.min(cfg.context / 2);
        Self {
            cfg,
            checkpoint: checkpoint.into(),
            data: vec![data.into()],
            output: output.into(),
            log_dir: None,
            flash_checkpoint: None,
            export_kora2: None,
            export_kora2_mode: Kora2Mode::Fp32,
            tokenizer: None,
            steps: 1,
            schedule_steps: None,
            save_every: None,
            lr: None,
            seed: 4829,
            ce_chunk: 64,
            distill: 0.25,
            greedy: false,
            max_anchors: 128,
            resume: false,
            freeze_router: false,
            rlvr_deltanet_lr_scale: 1.0,
            reward_kind: RlvrRewardKind::Math,
            sandbox_script: None,
            sandbox_timeout_secs: 5.0,
            kv_cache_rollout: true,
            group_size: 4,
            grpo: DrGrpoConfig {
                max_completion_tokens,
                ..Default::default()
            },
        }
    }

    fn conflicts_with_data(&self, path: &Path) -> Result<bool, String> {
        for input in &self.data {
            if paths_collide(path, input)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn codec(&self) -> Result<BpeTokenizer, String> {
        if self.steps == 0
            || self.ce_chunk == 0
            || self.cfg.context < 2
            || self.lr.is_some_and(|lr| !lr.is_finite() || lr <= 0.0)
        {
            return Err(
                "steps, chunk size and learning rate must be positive, context >= 2".into(),
            );
        }
        if self.conflicts_with_data(&self.output)?
            || self
                .tokenizer
                .as_ref()
                .is_some_and(|t| paths_collide(&self.output, t).unwrap_or(true))
        {
            return Err("output would overwrite the training data or tokenizer".into());
        }
        if let Some(log_dir) = &self.log_dir {
            for p in [&self.checkpoint, &self.output]
                .into_iter()
                .chain(&self.data)
            {
                if paths_collide(log_dir, p)? {
                    return Err("log directory collides with input or output file".into());
                }
            }
        }
        let codec = match &self.tokenizer {
            Some(path) => BpeTokenizer::from_file(path)?,
            None if self.cfg.vocab == 128 => BpeTokenizer::mini_ascii(),
            None => return Err("supply the tokenizer for the checkpoint".into()),
        };
        if self.cfg.bos_id != SPECIAL_BOS
            || codec.vocab_size() != self.cfg.vocab
            || CONTROLS
                .iter()
                .enumerate()
                .any(|(i, s)| codec.special_id(s) != Some(i as u32))
        {
            return Err(
                "post-training needs a matching vocabulary and Kora control IDs 0..7".into(),
            );
        }
        Ok(codec)
    }

    fn load(&self, dev: &Device) -> Result<(KoraModel, KoraLoadStates), String> {
        self.load_archive(&KbinArchive::load(&self.checkpoint)?, dev)
    }

    fn load_archive(
        &self,
        archive: &KbinArchive,
        dev: &Device,
    ) -> Result<(KoraModel, KoraLoadStates), String> {
        dev.seed(self.seed);
        let emb = archive
            .tensors
            .get("weight:emb.weight")
            .ok_or("missing Kora embedding")?;
        if emb.shape != [self.cfg.vocab, self.cfg.d] {
            return Err(format!(
                "checkpoint embedding shape {:?} does not match the preset",
                emb.shape
            ));
        }
        let mut model = KoraModel::new(&self.cfg, dev);
        let mut loads = KoraLoadStates::new(&self.cfg, dev);
        // Validate every enabled V_Stack tensor (V2 through V5) before
        // replacing any parameter, including per-reader and per-layer keys.
        load_pytorch_weights_strict(archive, &mut model, &mut loads, dev)?;
        Ok((model, loads))
    }
}

#[derive(Debug, Default)]
pub struct PosttrainReport {
    pub updates: usize,
    pub last_loss: f32,
    pub mean_reward: Option<f32>,
}

fn train_device(base: Device) -> Device {
    if base.is_autodiff() {
        base
    } else {
        base.autodiff()
    }
}

enum GradClip {
    Global,
}

/// Check the complete accumulated update before changing optimizer state.
fn check_finite_and_clip_grads(
    model: &impl Module,
    grads: &mut GradientsParams,
    loss: Tensor<1>,
    clip: GradClip,
) -> Result<f32, String> {
    struct Norm<'a> {
        grads: &'a GradientsParams,
        squared: Vec<Tensor<1>>,
    }
    impl ModuleVisitor for Norm<'_> {
        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
            if let Some(g) = self.grads.get::<D>(p.id) {
                let sq = g.cast(FloatDType::F32).powf_scalar(2.0).sum();
                self.squared.push(sq);
            }
        }
    }
    let mut norm = Norm {
        grads,
        squared: Vec::with_capacity(grads.len()),
    };
    model.visit(&mut norm);
    if norm.squared.is_empty() {
        return Err("missing gradients, update cancelled".into());
    }
    let [loss, squared] = scalar_metrics([loss.detach(), Tensor::cat(norm.squared, 0).sum()])?;
    if !(loss + squared).is_finite() {
        return Err("non-finite loss or gradients, update cancelled".into());
    }
    if squared <= 0.0 {
        return Err("empty zero-norm gradient update cancelled".into());
    }
    let scale = 1.0 / (squared.sqrt() + 1e-6);
    if matches!(clip, GradClip::Global) && scale < 1.0 {
        let mut clipped = None;
        accumulate_grads(model, &mut clipped, std::mem::take(grads), scale);
        *grads = clipped.unwrap();
    }
    Ok(loss)
}

fn check_moe_load_guard(moe_counts: &[Tensor<1>], limit: f32) -> Result<(), String> {
    for counts in moe_counts {
        let vals = counts
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("reading MoE counts: {e:?}"))?;
        let n_experts = vals.len();
        if n_experts == 0 {
            continue;
        }
        let total: f32 = vals.iter().copied().sum();
        if !total.is_finite() {
            return Err("non-finite MoE load counts".into());
        }
        if total < (n_experts * 16) as f32 {
            continue;
        }
        let denom = total.max(1.0);
        for c in vals {
            let ratio = c * n_experts as f32 / denom;
            if !ratio.is_finite() || ratio > limit {
                return Err(format!(
                    "MoE load imbalance {ratio:.2} exceeds guard {limit:.2}"
                ));
            }
        }
    }
    Ok(())
}

/// Read all detached diagnostics for a step in one synchronization.
fn scalar_metrics<const N: usize>(values: [Tensor<1>; N]) -> Result<[f32; N], String> {
    Tensor::cat(Vec::from(values), 0)
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("reading post-training metrics: {e:?}"))?
        .try_into()
        .map_err(|_| "expected scalar post-training metrics".into())
}

/// Step numbers count consumed batches, including RLVR groups without an update.
/// NLL and BPB refer to the scored targets, never to a signed policy loss.
struct PosttrainLog {
    writer: RunLogger,
    objectives: File,
    summary: RunSummary,
    phase: &'static str,
    tick: Instant,
}

fn validate_objectives(path: &Path, metrics: &[StepMetric]) -> Result<(), String> {
    let mut reader =
        BufReader::new(File::open(path).map_err(|e| format!("objectives.jsonl: {e}"))?);
    let mut line = String::new();
    for (i, metric) in metrics.iter().enumerate() {
        line.clear();
        reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if !line.ends_with('\n') {
            return Err("objectives.jsonl is incomplete or missing its trailing LF".into());
        }
        let row = if i == 0 {
            line.strip_prefix('\u{feff}').unwrap_or(&line)
        } else {
            &line
        };
        let objective = Json::parse(row.trim()).map_err(|e| format!("objectives.jsonl: {e}"))?;
        if !matches!(objective.get("step"), Some(Json::Number(n)) if n.parse::<usize>() == Ok(metric.step))
        {
            return Err(format!("objectives.jsonl step mismatch at row {}", i + 1));
        }
    }
    if !reader.fill_buf().map_err(|e| e.to_string())?.is_empty() {
        return Err("objectives.jsonl has more rows than metrics.jsonl".into());
    }
    Ok(())
}

impl PosttrainLog {
    fn start(
        args: &PosttrainArgs,
        phase: &'static str,
        lr: f64,
        completed: usize,
    ) -> Result<Option<Self>, String> {
        let Some(dir) = &args.log_dir else {
            return Ok(None);
        };
        for path in [
            Some(&args.checkpoint),
            Some(&args.output),
            args.tokenizer.as_ref(),
            args.flash_checkpoint.as_ref(),
            args.export_kora2.as_ref(),
        ]
        .into_iter()
        .flatten()
        .chain(&args.data)
        {
            if [
                "config.json",
                "summary.json",
                "metrics.jsonl",
                "eval.jsonl",
                "objectives.jsonl",
                "config.json.tmp",
                "summary.json.tmp",
            ]
            .iter()
            .any(|name| dir.join(name) == *path)
            {
                return Err(format!("--log-dir conflicts with {}", path.display()));
            }
        }
        let mut summary = RunSummary {
            steps: completed,
            ..Default::default()
        };
        let metrics = dir.join("metrics.jsonl");
        let objectives = dir.join("objectives.jsonl");
        if args.resume && (metrics.exists() || objectives.exists()) {
            let previous = load_step_metrics(&metrics)?;
            validate_objectives(&objectives, &previous)?;
            if let Some(last) = previous.last() {
                if last.step != completed
                    || previous.iter().any(|m| {
                        m.phase != phase
                            && !(phase == "stage4-rlvr" && m.phase == "stage4-rlvr-skipped")
                    })
                    || previous
                        .windows(2)
                        .any(|w| w[0].step.checked_add(1) != Some(w[1].step))
                {
                    return Err(
                        "Training log does not match checkpoint step. Use a fresh --log-dir."
                            .into(),
                    );
                }
                summary.tokens_seen = last.tokens_seen;
                summary.elapsed_secs = previous.iter().map(|m| m.step_ms / 1000.0).sum();
            }
        }
        let config = format!(
            r#"{{"steps":{},"completed":{completed},"context":{},"seed":{},"lr":{lr},"ce_chunk":{},"distill":{},"greedy":{},"freeze_router":{},"kl_beta":{},"max_completion_tokens":{}}}"#,
            args.steps,
            args.cfg.context,
            args.seed,
            args.ce_chunk,
            args.distill,
            args.greedy,
            args.freeze_router,
            args.grpo.kl_beta,
            args.grpo.max_completion_tokens,
        );
        Ok(Some(Self {
            writer: RunLogger::create(dir, phase, &config)?,
            objectives: File::options()
                .create(true)
                .append(true)
                .open(objectives)
                .map_err(|e| format!("objectives.jsonl: {e}"))?,
            summary,
            phase,
            tick: Instant::now(),
        }))
    }

    fn record(
        &mut self,
        tokens: usize,
        mut metric: StepMetric,
        fields: &[(&'static str, f64)],
    ) -> Result<(), String> {
        let seconds = self.tick.elapsed().as_secs_f64().max(1e-9);
        self.summary.steps += 1;
        self.summary.tokens_seen += tokens as u64;
        self.summary.elapsed_secs += seconds;
        metric.step = self.summary.steps;
        metric.tokens_seen = self.summary.tokens_seen;
        metric.step_ms = seconds * 1000.0;
        metric.tok_per_sec = tokens as f64 / seconds;
        metric.amp_scale = 1.0;
        if metric.phase.is_empty() {
            metric.phase = self.phase.into();
            self.summary.final_bpb = Some(metric.bpb);
        }
        // RunLogger has a fixed schema. Keep objective-specific values separate
        // so tools can still interpret the standard NLL and regularizer columns.
        let mut line = format!(r#"{{"step":{}"#, metric.step);
        for &(name, value) in fields {
            if !value.is_finite() {
                return Err(format!("non-finite {name} at step {}", metric.step));
            }
            line.push_str(&format!(r#","{name}":{value}"#));
        }
        line.push_str("}\n");
        self.writer.log_step(&metric)?;
        self.objectives
            .write_all(line.as_bytes())
            .map_err(|e| format!("objectives.jsonl: {e}"))?;
        self.tick = Instant::now();
        Ok(())
    }

    fn finish(mut self) -> Result<(), String> {
        self.summary.avg_tok_per_sec = self.summary.tokens_seen as f64 / self.summary.elapsed_secs;
        self.writer.write_summary(&self.summary)
    }
}

/// Count rendered UTF-8 bytes, including supervised ChatML markers.
fn nll_metric(tok: &BpeTokenizer, ids: &[u32], mix: f32, base: f32, lr: f64) -> StepMetric {
    let bytes = tok.decode_with_specials(ids, true).len().max(1);
    StepMetric {
        lr,
        mix_nll: mix.into(),
        base_nll: base.into(),
        bpb: f64::from(mix) * ids.len() as f64 / (std::f64::consts::LN_2 * bytes as f64),
        ..Default::default()
    }
}

struct JsonLines {
    reader: BufReader<File>,
    offset: u64,
    length: u64,
}

impl JsonLines {
    fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let length = file.metadata().map_err(|e| e.to_string())?.len();
        Ok(Self {
            reader: BufReader::new(file),
            offset: 0,
            length,
        })
    }

    fn seek(&mut self, offset: u64) -> Result<(), String> {
        if offset > self.length {
            return Err("dataset cursor exceeds file size".into());
        }
        self.reader
            .seek(SeekFrom::Start(offset))
            .map_err(|e| e.to_string())?;
        self.offset = offset;
        Ok(())
    }

    fn next(&mut self) -> Result<Option<Json>, String> {
        let mut line = String::new();
        loop {
            line.clear();
            let start = self.offset;
            let n = self
                .reader
                .read_line(&mut line)
                .map_err(|e| e.to_string())?;
            if n == 0 {
                return Ok(None);
            }
            self.offset += n as u64;
            // Account for the original bytes in the resume cursor. A BOM
            // anywhere except offset zero is invalid JSON.
            let row = if start == 0 {
                line.strip_prefix('\u{feff}').unwrap_or(&line)
            } else {
                &line
            }
            .trim();
            if !row.is_empty() {
                return Json::parse(row)
                    .map(Some)
                    .map_err(|e| format!("JSONL byte {start}: {e}"));
            }
        }
    }
}

/// Interleave files one row at a time without oversampling shorter inputs.
/// Rewind the whole dataset only between packs or RLVR attempts.
struct Dataset {
    files: Vec<JsonLines>,
    index: usize,
}

impl Dataset {
    fn open(paths: &[PathBuf]) -> Result<Self, String> {
        if paths.is_empty() {
            return Err("supply at least one --data path".into());
        }
        let files = paths
            .iter()
            .map(|p| JsonLines::open(p))
            .collect::<Result<_, _>>()?;
        Ok(Self { files, index: 0 })
    }

    fn next(&mut self, rollover: bool) -> Result<Option<(usize, u64, Json)>, String> {
        for pass in 0..=usize::from(rollover) {
            if pass != 0 {
                for file in &mut self.files {
                    file.seek(0)?;
                }
                self.index = 0;
            }
            for _ in 0..self.files.len() {
                let i = self.index;
                self.index = (i + 1) % self.files.len();
                let file = &mut self.files[i];
                if file.offset == file.length {
                    continue;
                }
                let start = file.offset;
                if let Some(row) = file.next()? {
                    return Ok(Some((i, start, row)));
                }
            }
        }
        if rollover {
            Err("empty JSONL dataset".into())
        } else {
            Ok(None)
        }
    }

    fn row(&mut self) -> Result<Json, String> {
        self.next(true)?
            .map(|(_, _, row)| row)
            .ok_or_else(|| "empty JSONL dataset".into())
    }

    // Hash each input once at startup. Length prefixes bind file boundaries
    // and order even if two different lists concatenate to the same bytes.
    fn fingerprint(&mut self) -> Result<[i32; 8], String> {
        let mut hash = crate::kora2_posttrain_export::Sha256::new();
        for file in &mut self.files {
            hash.update(&file.length.to_le_bytes());
            file.seek(0)?;
            loop {
                let buf = file.reader.fill_buf().map_err(|e| e.to_string())?;
                if buf.is_empty() {
                    break;
                }
                hash.update(buf);
                let len = buf.len();
                file.reader.consume(len);
            }
            file.seek(0)?;
        }
        let digest = hash.finalize();
        Ok(std::array::from_fn(|i| {
            i32::from_le_bytes(digest[4 * i..4 * i + 4].try_into().unwrap())
        }))
    }

    fn cursor(&self, context: usize, digest: &[i32; 8]) -> Vec<i32> {
        let mut cursor = Vec::with_capacity(2 * self.files.len() + 10);
        for file in &self.files {
            cursor.extend([file.offset as i32, (file.offset >> 32) as i32]);
        }
        cursor.extend([self.index as i32, context as i32]);
        cursor.extend_from_slice(digest);
        cursor
    }

    fn restore(&mut self, cursor: &[i32], context: usize, digest: &[i32; 8]) -> Result<(), String> {
        if cursor.len() == 5 {
            return Err("legacy SFT cursor has no dataset SHA-256. Omit --resume to start a new optimizer from these weights.".into());
        }
        let n = 2 * self.files.len();
        if cursor.len() != n + 10 || cursor[n + 2..] != *digest {
            return Err("Training dataset SHA-256 mismatch. Restore the original --data files in the same order.".into());
        }
        if cursor[n] as usize >= self.files.len() || cursor[n + 1] as usize != context {
            return Err("invalid input index or changed training context".into());
        }
        self.index = cursor[n] as usize;
        for (file, pair) in self.files.iter_mut().zip(cursor[..n].as_chunks::<2>().0) {
            file.seek((pair[0] as u32 as u64) | ((pair[1] as u32 as u64) << 32))?;
        }
        Ok(())
    }

    fn pack(&mut self, tok: &BpeTokenizer, context: usize) -> Result<SftSample, String> {
        let mut samples = Vec::new();
        let mut used = 0;
        while used < context {
            let Some((index, start, row)) = self.next(samples.is_empty())? else {
                break;
            };
            let sample = conversation(&row, tok).map_err(|e| format!("JSONL byte {start}: {e}"))?;
            let n = sample.input_ids.len();
            if n > context {
                return Err(format!(
                    "conversation at byte {start} needs {n} tokens (context {context})"
                ));
            }
            if used + n > context {
                self.files[index].seek(start)?;
                self.index = index;
                break;
            }
            used += n;
            samples.push(sample);
        }
        // Avoid computing a quadratic attention mask for unused trailing padding.
        Ok(SftSample::pack(&samples, used))
    }
}

fn content(tok: &BpeTokenizer, text: &str) -> Result<Vec<u32>, String> {
    let ids = tok.try_encode(text)?;
    if ids.is_empty() || ids.iter().any(|&i| i <= SPECIAL_END) {
        return Err("empty content or embedded ChatML role/boundary marker".into());
    }
    Ok(ids)
}

fn conversation(row: &Json, tok: &BpeTokenizer) -> Result<SftSample, String> {
    if row.get("messages").is_none() {
        let response = ["response", "solution", "answer", "code"]
            .into_iter()
            .find_map(|key| {
                row.get(key).filter(|v| {
                    !matches!(v, Json::Null) && !matches!(v, Json::Str(s) if s.is_empty())
                })
            })
            .ok_or("SFT needs messages or a prompt and response")?;
        let mut ids = prompt(row, tok)?;
        ids.extend(content(tok, response.string()?)?);
        ids.push(SPECIAL_END);
        return Ok(SftSample::from_tokens(&ids));
    }
    let mut system = None;
    let mut bodies = Vec::new();
    for (i, message) in row.field("messages")?.array()?.iter().enumerate() {
        let role = message.field("role")?.string()?;
        // Keep the raw IDs until try_from_turns validates them by role.
        let ids = tok.try_encode(message.field("content")?.string()?)?;
        if i == 0 && role == "system" {
            system = Some(ids);
        } else {
            let expected = if bodies.len() % 2 == 0 {
                "user"
            } else {
                "assistant"
            };
            if role != expected {
                return Err(format!("expected {expected} at message {i}"));
            }
            bodies.push(ids);
        }
    }
    if bodies.is_empty() || bodies.len() % 2 != 0 {
        return Err("conversation must end with an assistant response".into());
    }
    let turns: Vec<_> = bodies
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[user, assistant]| (user.as_slice(), assistant.as_slice()))
        .collect();
    SftSample::try_from_turns(system.as_deref(), &turns)
        .map_err(|e| format!("{e}. Use nonempty messages without ChatML control IDs 0..=5."))
}

pub fn parse_sft_jsonl_line(line: &str, tokenizer: &BpeTokenizer) -> Result<SftSample, String> {
    conversation(
        &Json::parse(line.strip_prefix('\u{feff}').unwrap_or(line))?,
        tokenizer,
    )
}

fn prompt(row: &Json, tok: &BpeTokenizer) -> Result<Vec<u32>, String> {
    let mut ids = vec![SPECIAL_BOS];
    if let Some(system) = row.get("system")
        && !matches!(system, Json::Null)
        && !system.string()?.is_empty()
    {
        ids.push(SPECIAL_SYSTEM);
        ids.extend(content(tok, system.string()?)?);
        ids.push(SPECIAL_END);
    }
    ids.push(SPECIAL_USER);
    let text = ["prompt", "question", "problem", "text"]
        .into_iter()
        .find_map(|key| row.get(key)?.string().ok().filter(|s| !s.trim().is_empty()))
        .ok_or("missing prompt or question")?;
    ids.extend(content(tok, text)?);
    ids.extend([SPECIAL_END, SPECIAL_ASSISTANT]);
    Ok(ids)
}

fn draft_sample(row: &Json, tok: &BpeTokenizer) -> Result<SftSample, String> {
    if row.get("messages").is_some() || row.get("response").is_some() {
        return conversation(row, tok);
    }
    if matches!(row.get("kind"), Some(Json::Str(kind)) if kind == "math" || kind == "python")
        || row.get("tests").is_some()
        || row.get("test_list").is_some()
    {
        return Err("Stage 2 requires a response for RLVR prompts".into());
    }
    let mut ids = vec![SPECIAL_BOS];
    ids.extend(content(tok, row.field("text")?.string()?)?);
    ids.push(SPECIAL_EOS);
    let mut sample = SftSample::from_tokens(&ids);
    sample.assistant_mask.fill(1.0);
    Ok(sample)
}

/// Keep all input tokens for causal attention and Witness history. Mask
/// shifted labels consistently for the pointer, CE and draft anchors.
fn supervised_layout(
    sample: &mut SftSample,
    cfg: &KoraConfig,
    rope: &RopeTable,
    dev: &Device,
) -> Result<DocumentLayout, String> {
    let t = sample.input_ids.len();
    for (id, &weight) in sample.target_ids.iter_mut().zip(&sample.assistant_mask) {
        if weight == 0.0 {
            *id = u32::MAX;
        } else if *id == SPECIAL_BOS || *id as usize >= cfg.vocab {
            return Err("invalid supervised target".into());
        }
    }
    let mut layout = DocumentLayout::build(
        &sample.input_ids,
        &sample.target_ids,
        1,
        t,
        cfg.bos_id,
        cfg.vocab as u32,
        rope,
        dev,
    );
    layout.valid_f = Tensor::from_data(TensorData::new(sample.assistant_mask.clone(), [1, t]), dev);
    layout.valid_e2_f = layout.valid_e2_f * layout.valid_f.clone();
    Ok(layout)
}

/// Compatibility entry point for callers that only need the draft checkpoint.
pub fn save_koraflash_weights(flash: &KoraFlash, path: &Path) -> Result<(), String> {
    save_koraflash_kbin(flash, path).map(|_| ())
}

/// Stage 2 scores every valid target with no base anchor. Stage 3 supplies
/// assistant-only labels and adds the base anchor when a pointer is present.
fn supervised_loss(
    model: &KoraModel,
    h: Tensor<3>,
    labels: &[u32],
    layout: &DocumentLayout,
    chunk: usize,
    base_anchor: f32,
) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let targets = token_tensor(labels, layout.batch, &h.device());
    let mask = layout.valid_f.clone();
    if let Some(pointer) = &model.pointer {
        let copy = pointer.forward(h.clone(), labels, layout, false, false);
        sft_mixture_ce_loss(
            h,
            model.emb.val(),
            targets,
            Some(copy),
            mask,
            chunk,
            base_anchor,
            0.0,
            false,
        )
    } else {
        let loss = sft_masked_ce_loss(h, model.emb.val(), targets, mask, chunk, 0.0, false);
        let nll = loss.clone().detach();
        (loss, nll.clone(), nll)
    }
}

/// One-based posttrain_common.cosine_factor. Even a two-step run reaches
/// the floor, while a single update stays entirely inside warmup.
fn cosine_factor(step: usize, steps: usize, warmup: f64, floor: f64, hold: f64) -> f64 {
    debug_assert!((1..=steps).contains(&step));
    let warm = ((steps as f64 * warmup).round_ties_even() as usize).max(1);
    if step <= warm {
        return step as f64 / warm as f64;
    }
    let start = ((steps as f64 * hold).round_ties_even() as usize).clamp(warm, steps - 1);
    let u = step.saturating_sub(start) as f64 / (steps - start) as f64;
    floor + (1.0 - floor) * (1.0 + (std::f64::consts::PI * u).cos()) / 2.0
}

fn draft_optimizer(flash: &KoraFlash) -> ModuleOptimizer {
    // Enumerate the linear weights by ID. The 2D slot table is not a linear weight.
    let block = &flash.block;
    let decay = ParamGroup::from_ids(vec![
        flash.fuse.weight.id,
        block.q.weight.id,
        block.kv.weight.id,
        block.out.weight.id,
        block.up.weight.id,
        block.down.weight.id,
        flash.hint_gate.weight.id,
        flash.survival.weight.id,
    ]);
    let adam = AdamWConfig::new()
        .with_epsilon(1e-8)
        .with_beta_2(0.95)
        .with_weight_decay(0.0);
    adam.init()
        .with_group(decay, adam.with_weight_decay(0.01).build(), None)
}

pub fn run_train_koraflash(base: Device, args: PosttrainArgs) -> Result<PosttrainReport, String> {
    if args.cfg.arch == ArchMode::Dense
        || args.resume
        || paths_collide(&args.output, &args.checkpoint)?
        || !(0.0..=1.0).contains(&args.distill)
    {
        return Err(
            "KoraFlash needs a non-dense trunk, distill in [0,1] and a separate draft output. Use --flash-checkpoint to initialize draft weights instead of --resume.".into(),
        );
    }
    if let Some(path) = &args.export_kora2 {
        validate_kora2_architecture(&args.cfg)?;
        if path.as_os_str().is_empty()
            || paths_collide(path, &args.checkpoint)?
            || paths_collide(path, &args.output)?
            || args.conflicts_with_data(path)?
            || args
                .tokenizer
                .as_ref()
                .is_some_and(|t| paths_collide(path, t).unwrap_or(true))
            || args
                .flash_checkpoint
                .as_ref()
                .is_some_and(|f| paths_collide(path, f).unwrap_or(true))
        {
            return Err("--export-kora2 requires a separate image path".into());
        }
    }
    let tok = args.codec()?;
    let mut data = Dataset::open(&args.data)?;
    let dev = train_device(base);
    let cfg = &args.cfg;
    let (model, loads) = args.load(&dev)?;
    let model = model.freeze();
    let rope = RopeTable::new(cfg);
    let mut flash = KoraFlash::new(cfg, &dev);
    if let Some(path) = &args.flash_checkpoint {
        load_koraflash_kbin(&KbinArchive::load(path)?, &mut flash, &dev)?;
    }
    let mut optim = draft_optimizer(&flash);
    let mut rng = Sampler::new(args.seed);
    let mut report = PosttrainReport::default();
    let peak = args.lr.unwrap_or(3e-4);
    let mut log = PosttrainLog::start(&args, "stage2-koraflash", peak, 0)?;
    for step in 1..=args.steps {
        let row = data.row()?;
        let greedy =
            args.greedy || matches!(row.get("sampler"), Some(Json::Str(s)) if s == "greedy");
        let distill = if greedy { 0.0 } else { args.distill };
        let mut sample = draft_sample(&row, &tok)?;
        if sample.input_ids.len() > cfg.context {
            return Err("draft window exceeds context".into());
        }
        let layout = supervised_layout(&mut sample, cfg, &rope, &dev)?;
        let x = &sample.input_ids;
        let y = &sample.target_ids;
        let mut anchors = eligible_koraflash_anchors(x, y, &layout);
        if anchors.is_empty() {
            return Err("no eligible KoraFlash anchors in window".into());
        }
        if args.max_anchors > 0 && anchors.len() > args.max_anchors {
            for i in 0..args.max_anchors {
                let j = i + rng.next() as usize % (anchors.len() - i);
                anchors.swap(i, j);
            }
            anchors.truncate(args.max_anchors);
        }
        let (h, taps) = model.forward_taps(token_tensor(x, 1, &dev), &layout, &loads, false);
        let (base_loss, mix, base_nll) =
            supervised_loss(&model, h.clone(), y, &layout, args.ce_chunk, 0.0);
        let teacher = (distill > 0.0).then(|| {
            let cols: Vec<_> = anchors.iter().map(|&(_, i)| i).collect();
            let (probs, _) = mixture_rows(&model, h.detach(), &layout, &cols, false);
            probs.clamp_min(1e-30).log().detach()
        });
        let draft_loss = koraflash_distill_loss(
            &flash,
            &taps,
            y,
            &anchors,
            &layout,
            model.emb.val().detach(),
            &rope,
            teacher,
            distill,
            false,
        );
        // The target stays frozen. Only the draft distillation term uses KL.
        let loss = stage2_composite_loss(base_loss, draft_loss.clone(), None);
        let mut grads = GradientsParams::from_grads(loss.clone().backward(), &flash);
        report.last_loss = check_finite_and_clip_grads(&flash, &mut grads, loss, GradClip::Global)?;
        let lr = peak * cosine_factor(step, args.steps, 0.05, 0.10, 0.80);
        flash = optim.step(lr, flash, grads);
        report.updates += 1;
        if let Some(log) = &mut log {
            let [mix, base, draft] = scalar_metrics([mix, base_nll, draft_loss.detach()])?;
            sample.target_ids.retain(|&id| id != u32::MAX);
            log.record(
                x.len(),
                nll_metric(&tok, &sample.target_ids, mix, base, lr),
                &[
                    ("loss", report.last_loss.into()),
                    ("draft_loss", draft.into()),
                    ("distill", distill.into()),
                    ("anchors", anchors.len() as f64),
                ],
            )?;
        }
    }
    save_koraflash_weights(&flash, &args.output)?;
    if let Some(path) = &args.export_kora2 {
        export_kora2_with_posttrain(
            &model,
            &loads,
            cfg,
            None,
            Some(&flash),
            args.export_kora2_mode,
            path,
        )?;
    }
    if let Some(log) = log {
        log.finish()?;
    }
    Ok(report)
}

fn state_path(weights: &Path) -> PathBuf {
    let mut name = weights.as_os_str().to_owned();
    name.push(".optim.kbin");
    name.into()
}

pub fn run_train_sft(base: Device, args: PosttrainArgs) -> Result<PosttrainReport, String> {
    let tok = args.codec()?;
    let state = state_path(&args.output);
    let ckpt_state = state_path(&args.checkpoint);
    if state.is_dir()
        || args.conflicts_with_data(&state)?
        || paths_collide(&state, &args.checkpoint)?
        || args
            .tokenizer
            .as_ref()
            .is_some_and(|t| paths_collide(&state, t).unwrap_or(true))
        || paths_collide(&args.output, &ckpt_state)?
        || args.output.is_dir()
    {
        return Err("invalid or conflicting SFT checkpoint paths".into());
    }
    let mut data = Dataset::open(&args.data)?;
    let digest = data.fingerprint()?;
    let cfg = &args.cfg;
    let dev = train_device(base);
    let (mut model, mut loads) = args.load(&dev)?;
    let rope = RopeTable::new(cfg);
    let initial_horizon = args.schedule_steps.unwrap_or(args.steps);
    if initial_horizon < args.steps {
        return Err("--schedule-steps must be at least --steps".into());
    }
    let mut schedule = KoraSchedule::new(initial_horizon, cfg.context, false);
    let lr = args.lr.unwrap_or(5e-5);
    schedule.adam_peak = lr;
    let mut optim = Optim510M::new_posttrain(&model, cfg, schedule, 0.01, &dev);
    if args.resume {
        let state_archive = KbinArchive::load(&ckpt_state)?;
        let mut saved_horizon = None;
        if let Some(t) = state_archive.tensors.get("meta:schedule_steps")
            && let crate::kbin::KbinPayload::I32(vals) = &t.payload
            && let &[saved_steps] = vals.as_slice()
            && saved_steps > 0
        {
            optim.schedule.steps = saved_steps as usize;
            saved_horizon = Some(saved_steps as usize);
        }
        let cursor = optim.load_state_from_archive(state_archive, &dev, None)?;
        data.restore(&cursor, cfg.context, &digest)?;
        let min_horizon = optim
            .completed
            .checked_add(args.steps)
            .ok_or("SFT step overflow")?;
        optim.schedule.steps = match args.schedule_steps {
            Some(h) if h >= min_horizon => h,
            Some(_) => return Err("--schedule-steps must cover completed + --steps".into()),
            None => saved_horizon.unwrap_or(min_horizon).max(min_horizon),
        };
    }
    let mut report = PosttrainReport::default();
    let mut log = PosttrainLog::start(&args, "stage3-sft", lr, optim.completed)?;
    for _ in 0..args.steps {
        let mut sample = data.pack(&tok, cfg.context)?;
        let t = sample.input_ids.len();
        let layout = supervised_layout(&mut sample, cfg, &rope, &dev)?;
        let (h, moe, sem, gates, _) = model.forward_features(
            token_tensor(&sample.input_ids, 1, &dev),
            &layout,
            &loads,
            None,
            0.0,
            false,
            false,
        );
        check_moe_load_guard(&moe, 8.0)?;
        let (loss, mix, base_nll) =
            supervised_loss(&model, h, &sample.target_ids, &layout, args.ce_chunk, 0.12);
        let mut grads = GradientsParams::from_grads(loss.clone().backward(), &model);
        report.last_loss = check_finite_and_clip_grads(&model, &mut grads, loss, GradClip::Global)?;
        let mut rates = optim.prepare(optim.completed + 1);
        rates.factor = cosine_factor(rates.step, optim.schedule.steps, 0.03, 0.05, 0.0);
        rates.taper = 1.0;
        rates.bias_rate = if args.freeze_router { 0.0 } else { 0.005 };
        let (updated, norms) = optim.step_with_norms(
            rates,
            model,
            grads,
            &mut loads,
            if args.freeze_router { &[] } else { &moe },
            if args.freeze_router { &[] } else { &sem },
            if args.freeze_router { &[] } else { &gates },
            layout.valid_f.sum(),
            None,
            &dev,
        );
        model = updated;
        report.updates += 1;
        if let Some(log) = &mut log {
            sample.target_ids.retain(|&id| id != u32::MAX);
            let [a, b, c, d] = norms;
            let [mix, base, a, b, c, d] = scalar_metrics([mix, base_nll, a, b, c, d])?;
            let mut metric = nll_metric(&tok, &sample.target_ids, mix, base, lr * rates.factor);
            metric.zclip_norms = [a, b, c, d];
            log.record(
                t,
                metric,
                &[
                    ("loss", report.last_loss.into()),
                    ("bias_rate", rates.bias_rate.into()),
                ],
            )?;
        }
        if report.updates == args.steps
            || args
                .save_every
                .is_some_and(|n| n > 0 && optim.completed.is_multiple_of(n))
        {
            let cursor = data.cursor(cfg.context, &digest);
            save_sft_checkpoint(&model, &loads, &optim, &cursor, &args.output)?;
        }
    }
    if let Some(log) = log {
        log.finish()?;
    }
    Ok(report)
}

fn save_sft_checkpoint(
    model: &KoraModel,
    loads: &KoraLoadStates,
    optim: &Optim510M,
    cursor: &[i32],
    output: &Path,
) -> Result<(), String> {
    let state = state_path(output);
    // Stage both weights and optimizer state before publishing either, with
    // backup/rollback if the second rename fails.
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let tag = format!(
        ".{}.{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    );
    let mut staged_w = output.as_os_str().to_owned();
    staged_w.push(&tag);
    let staged_w = PathBuf::from(staged_w);
    let mut staged_o = state.as_os_str().to_owned();
    staged_o.push(&tag);
    let staged_o = PathBuf::from(staged_o);
    let mut backup_o = state.as_os_str().to_owned();
    backup_o.push(format!("{tag}.prev"));
    let backup_o = PathBuf::from(backup_o);

    let write_res = save_pytorch_weights(model, loads, &staged_w)
        .and_then(|_| optim.save_state(&staged_o, cursor).map(|_| ()));
    if let Err(err) = write_res {
        let _ = fs::remove_file(&staged_w);
        let _ = fs::remove_file(&staged_o);
        return Err(err);
    }
    let had_prev_o = state.exists();
    if had_prev_o && let Err(e) = fs::rename(&state, &backup_o) {
        let _ = fs::remove_file(&staged_w);
        let _ = fs::remove_file(&staged_o);
        return Err(format!("backup {}: {e}", state.display()));
    }
    let published = fs::rename(&staged_o, &state)
        .map_err(|e| format!("publish {}: {e}", state.display()))
        .and_then(|_| {
            fs::rename(&staged_w, output).map_err(|e| {
                let _ = fs::remove_file(&state);
                format!("publish {}: {e}", output.display())
            })
        });
    if published.is_err() {
        let _ = fs::remove_file(&staged_w);
        let _ = fs::remove_file(&staged_o);
        if had_prev_o {
            let _ = fs::rename(&backup_o, &state);
        }
    } else if had_prev_o {
        let _ = fs::remove_file(&backup_o);
    }
    published
}

/// A row may carry executable tests instead of a scalar gold answer.
pub struct RewardTask<'a>(&'a Json);

impl<'a> RewardTask<'a> {
    fn gold(&self) -> Result<&'a str, String> {
        match self.0.get("answer").or_else(|| self.0.get("gold")) {
            Some(Json::Str(s) | Json::Number(s)) => Ok(s),
            _ => Err("RLVR requires a gold answer".into()),
        }
    }
}

pub type RewardScorer<'a> = Box<dyn Fn(&str) -> Result<f32, String> + 'a>;

/// Prepare once per prompt, then score each completion fallibly.
pub trait RewardFn {
    fn prepare<'a>(&'a self, task: RewardTask<'a>) -> Result<RewardScorer<'a>, String> {
        if python_task(task.0) {
            self.validate_python_task()?;
        }
        let gold = task.gold()?;
        self.validate_gold(gold)?;
        Ok(Box::new(move |response| Ok(self.reward(response, gold))))
    }

    /// Custom verifiers may support Python tasks. The built-in math verifiers do not.
    fn validate_python_task(&self) -> Result<(), String> {
        Ok(())
    }

    fn validate_gold(&self, _gold: &str) -> Result<(), String> {
        Ok(())
    }

    fn reward(&self, response: &str, gold: &str) -> f32;
}

impl<F: Fn(&str, &str) -> f32> RewardFn for F {
    fn reward(&self, response: &str, gold: &str) -> f32 {
        self(response, gold)
    }
}

// Exact reduced rationals. Factor out 2 and 5 independently so equivalent
// decimals, fractions and percentages have one representation even when
// their decimal exponent cannot be expanded into a machine integer.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Fraction {
    negative: bool,
    num: u128,
    den: u128,
    twos: i32,
    fives: i32,
}

impl Fraction {
    const ZERO: Self = Self {
        negative: false,
        num: 0,
        den: 1,
        twos: 0,
        fives: 0,
    };

    fn gcd(mut a: u128, mut b: u128) -> u128 {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }

    fn divide(self, rhs: Self) -> Option<Self> {
        if rhs.num == 0 {
            return None;
        }
        if self.num == 0 {
            return Some(Self::ZERO);
        }
        let a = Self::gcd(self.num, rhs.num);
        let b = Self::gcd(self.den, rhs.den);
        Some(Self {
            negative: self.negative != rhs.negative,
            num: (self.num / a).checked_mul(rhs.den / b)?,
            den: (self.den / b).checked_mul(rhs.num / a)?,
            twos: self.twos - rhs.twos,
            fives: self.fives - rhs.fives,
        })
    }

    fn sqrt(self) -> Option<Self> {
        if self.negative || self.twos % 2 != 0 || self.fives % 2 != 0 {
            return None;
        }
        let (num, den) = (self.num.isqrt(), self.den.isqrt());
        (num * num == self.num && den * den == self.den).then_some(Self {
            negative: false,
            num,
            den,
            twos: self.twos / 2,
            fives: self.fives / 2,
        })
    }

    fn decimal(text: &str) -> Option<Self> {
        if text.len() > 100 {
            return None;
        }
        let (base, exp) = match text.split_once(['e', 'E']) {
            Some((base, exp)) => {
                let digits = exp.strip_prefix(['+', '-']).unwrap_or(exp);
                if digits.len() > 3 || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                (base, exp.parse::<i32>().ok()?)
            }
            None => (text, 0),
        };
        let (whole, decimals) = base.split_once('.').unwrap_or((base, ""));
        let digits = |s: &str| s.bytes().all(|c| c.is_ascii_digit());
        if !digits(decimals)
            || (whole.is_empty() && decimals.is_empty())
            || exp.unsigned_abs() > 100
        {
            return None;
        }
        let mut groups = whole.split(',');
        let first = groups.next()?;
        if !digits(first)
            || (whole.contains(',') && !(1..=3).contains(&first.len()))
            || groups.any(|s| s.len() != 3 || !digits(s))
        {
            return None;
        }
        let full = format!("{}{decimals}", whole.replace(',', ""));
        let trimmed = full.trim_end_matches('0');
        if trimmed.is_empty() {
            return Some(Self::ZERO);
        }
        let mut num = trimmed.parse::<u128>().ok()?;
        let power = exp - decimals.len() as i32 + (full.len() - trimmed.len()) as i32;
        let twos = num.trailing_zeros();
        num >>= twos;
        let mut fives = power;
        while num.is_multiple_of(5) {
            num /= 5;
            fives += 1;
        }
        Some(Self {
            negative: false,
            num,
            den: 1,
            twos: power + twos as i32,
            fives,
        })
    }
}

fn braced(text: &str) -> Option<(&str, &str)> {
    if !text.starts_with('{') {
        return None;
    }
    let mut level = 0;
    for (i, c) in text.char_indices() {
        match c {
            '{' => level += 1,
            '}' => level -= 1,
            _ => {}
        }
        if level > 12 {
            return None;
        }
        if level == 0 {
            return Some((&text[1..i], &text[i + 1..]));
        }
    }
    None
}

fn numeric(text: &str, depth: u8) -> Option<Fraction> {
    if depth > 8 || text.len() > 256 {
        return None;
    }
    let mut s = text.trim();
    for (left, right) in [(r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$")] {
        if let Some(inner) = s.strip_prefix(left).and_then(|x| x.strip_suffix(right)) {
            s = inner.trim();
        }
    }
    let sub = |field: &str| numeric(field, depth + 1);
    if let Some(percent) = s.strip_suffix('%') {
        let mut value = sub(percent.strip_suffix('\\').unwrap_or(percent))?;
        if value.num != 0 {
            value.twos -= 2;
            value.fives -= 2;
        }
        return Some(value);
    }
    let negative = s.starts_with('-');
    s = s.strip_prefix(['-', '+']).unwrap_or(s).trim_start();
    if s.starts_with(['-', '+']) {
        return None;
    }
    let mut value = if let Some(frac) = s.strip_prefix(r"\frac") {
        let (num, rest) = braced(frac)?;
        let (den, end) = braced(rest)?;
        if !end.is_empty() {
            return None;
        }
        sub(num)?.divide(sub(den)?)?
    } else if let Some((num, den)) = s.split_once('/') {
        if den.contains('/') {
            return None;
        }
        sub(num)?.divide(sub(den)?)?
    } else if let Some(sqrt) = s.strip_prefix(r"\sqrt") {
        let (body, end) = braced(sqrt)?;
        if !end.is_empty() {
            return None;
        }
        sub(body)?.sqrt()?
    } else {
        Fraction::decimal(s)?
    };
    value.negative ^= negative && value.num != 0;
    Some(value)
}

fn after_label(suffix: &str) -> Option<&str> {
    let suffix = suffix.trim_start();
    suffix.strip_prefix([':', '=']).or_else(|| {
        suffix
            .strip_prefix("is")
            .filter(|s| !s.starts_with(|c: char| c.is_alphanumeric() || c == '_'))
    })
}

/// Match a label only at the beginning of the last visible line.
fn labeled_field(mut line: &str, relaxed: bool) -> Option<&str> {
    if let Some(value) = line.strip_prefix("####") {
        return Some(value);
    }
    if relaxed {
        for word in ["so", "therefore", "thus", "hence"] {
            if let Some(rest) = line.strip_prefix(word)
                && rest.starts_with([',', ' '])
            {
                line = rest.trim_start_matches([',', ' ']).trim_start();
                break;
            }
        }
        if let Some(rest) = line.strip_prefix("the")
            && rest.starts_with(char::is_whitespace)
        {
            line = rest.trim_start();
        }
    }
    if let Some(rest) = line.strip_prefix("final")
        && rest.starts_with(char::is_whitespace)
    {
        line = rest.trim_start();
    } else if !relaxed {
        return None;
    }
    let rest = line.strip_prefix("answer").or_else(|| {
        if relaxed {
            line.strip_prefix("result")
        } else {
            None
        }
    })?;
    after_label(rest)
}

fn strip_gold_unit(mut field: &str) -> &str {
    if let Some((number, unit)) = field.rsplit_once(char::is_whitespace) {
        let unit = unit.to_ascii_lowercase();
        if matches!(unit.as_str(), "usd" | "people" | "kg" | "cm" | "km")
            || matches!(
                unit.strip_suffix('s').unwrap_or(&unit),
                "dollar"
                    | "cent"
                    | "hour"
                    | "minute"
                    | "second"
                    | "day"
                    | "year"
                    | "mile"
                    | "meter"
                    | "kilometer"
                    | "item"
                    | "point"
                    | "book"
                    | "apple"
                    | "lb"
            )
        {
            field = number.trim();
        }
    }
    if let Some(rest) = field.strip_prefix('$')
        && !field.ends_with('$')
    {
        field = rest.trim();
    }
    field
}

fn answer_field(text: &str, relaxed: bool) -> Option<&str> {
    let mut text = text.trim();
    if text.is_empty() || text.len() > 65536 {
        return None;
    }
    if text.contains("<think>") || text.contains("</think>") {
        if text.matches("<think>").count() != 1 || text.matches("</think>").count() != 1 {
            return None;
        }
        text = text
            .strip_prefix("<think>")?
            .split_once("</think>")?
            .1
            .trim();
    }
    let lower = text.to_ascii_lowercase();
    let mut label = None;
    for (i, _) in lower.match_indices("answer") {
        if let Some(rest) = after_label(&lower[i + 6..]) {
            if label.is_some() {
                return None;
            }
            label = Some(text.len() - rest.len());
        }
    }
    for (i, _) in text.match_indices("####") {
        if label.is_some() {
            return None;
        }
        label = Some(i + 4);
    }
    if let Some((before, boxed)) = text.split_once(r"\boxed") {
        if boxed.contains(r"\boxed") {
            return None;
        }
        if let Some(end) = label {
            let prefix = before.get(end..)?.trim().trim_matches('$').trim();
            if !matches!(prefix, "" | r"\[" | r"\(") {
                return None;
            }
        }
        let (body, tail) = braced(boxed.trim_start())?;
        let tail = tail.trim().trim_end_matches(['.', '!']).trim();
        if !matches!(tail, "" | "$" | "$$" | r"\]" | r"\)") {
            return None;
        }
        return Some(body.trim());
    }
    let line = lower.rsplit(['\n', '\r']).next()?.trim();
    let field = if let Some(suffix) = labeled_field(line, relaxed) {
        text[text.len() - suffix.len()..].trim()
    } else if label.is_none() && !text.contains('\n') {
        text
    } else {
        return None;
    };
    let field = field.strip_suffix('!').unwrap_or(field);
    let field = field.strip_suffix('.').unwrap_or(field).trim();
    Some(if relaxed {
        strip_gold_unit(field)
    } else {
        field
    })
}

fn math_value(text: &str, gold: bool) -> Option<Fraction> {
    let text = if gold && text.matches("####").count() == 1 {
        let field = text.split_once("####")?.1.trim();
        if field.contains('\n') {
            return None;
        }
        field
    } else {
        text
    };
    let field = answer_field(text, gold)?;
    if field.len() > 256 {
        return None;
    }
    let field = field
        .replace('\u{2212}', "-")
        .replace(r"\,", "")
        .replace("{,}", ",")
        .replace(r"\tfrac", r"\frac")
        .replace(r"\dfrac", r"\frac");
    numeric(&field, 0)
}

/// Binary strict reward for a terminal GSM8K field, boxed MATH answer, or a
/// standalone number. Invalid gold, ambiguous answers and overflow score zero.
pub fn verify_math_answer(response: &str, gold: &str) -> f32 {
    match (math_value(response, false), math_value(gold, true)) {
        (Some(answer), Some(reference)) if answer == reference => 1.0,
        _ => 0.0,
    }
}

const PYTHON_TASK_ERROR: &str = "Python tasks need --reward python or --reward auto with --sandbox-script PATH. For math only use --reward math with stage4_rlvr_v2_math_rust.jsonl, or --reward tool-call with stage4_rlvr_tools_v2.jsonl for tools.";

fn python_task(row: &Json) -> bool {
    let labeled = |obj: &Json| {
        ["domain", "source", "task_type", "task", "type", "kind", "language", "verify_mode"]
            .iter()
            .any(|key| matches!(obj.get(key), Some(Json::Str(value)) if value.to_ascii_lowercase().contains("python")))
    };
    labeled(row)
        || ["test", "tests", "test_list", "entry_point"]
            .iter()
            .any(|key| row.get(key).is_some_and(|v| !matches!(v, Json::Null)))
        || ["metadata", "meta", "task"]
            .iter()
            .any(|key| row.get(key).is_some_and(labeled))
        || ["answer", "gold", "solution", "code"]
            .iter()
            .any(|key| matches!(row.get(key), Some(Json::Str(value)) if python_answer(value)))
}

fn python_answer(answer: &str) -> bool {
    let text = answer.trim_start();
    !text.starts_with(['[', '{'])
        && (text.starts_with("```python")
            || text.lines().any(|line| {
                line.trim_start().starts_with("def ") || line.trim_start().starts_with("async def ")
            }))
}

struct MathReward;

impl RewardFn for MathReward {
    fn validate_python_task(&self) -> Result<(), String> {
        Err(PYTHON_TASK_ERROR.into())
    }

    fn validate_gold(&self, gold: &str) -> Result<(), String> {
        if python_answer(gold) {
            return self.validate_python_task();
        }
        math_value(gold, true)
            .map(|_| ())
            .ok_or_else(|| "unverifiable numeric gold answer".into())
    }

    fn reward(&self, response: &str, gold: &str) -> f32 {
        verify_math_answer(response, gold)
    }
}

/// The decoder returns a normalized, unfiltered DualCopyDoc mixture. Apply
/// the same support as filtered replay, including the behavior log score.
fn filter_response_probs(probs: &mut [f32]) -> Result<(), String> {
    for id in FORBIDDEN_RESPONSE_IDS {
        probs[id as usize] = 0.0;
    }
    let mass: f64 = probs.iter().copied().map(f64::from).sum();
    if !mass.is_finite() || mass <= 0.0 || probs.iter().any(|&p| p < 0.0) {
        return Err("invalid filtered RLVR distribution".into());
    }
    for p in probs {
        *p = (f64::from(*p) / mass) as f32;
    }
    Ok(())
}

/// Keep the same FP32 block order and capture the ordered expert IDs
/// actually used by each dispatch, including repeated loop visits.
fn online_features(
    model: &KoraModel,
    ids: Tensor<2, Int>,
    layout: &DocumentLayout,
    loads: &KoraLoadStates,
) -> (Tensor<3>, Option<Tensor<2, Int>>) {
    if loads.moe.is_empty() {
        return (
            model
                .forward_features(ids, layout, loads, None, 0.0, false, false)
                .0,
            None,
        );
    }
    let dev = ids.device();
    let d = model.d_model;
    let emb = burn::tensor::module::embedding(model.emb.val(), ids);
    let delta = Tensor::cat(
        vec![
            emb.clone().narrow(2, d / 2, d / 2),
            emb.clone().narrow(2, 0, d / 2),
        ],
        2,
    ) * 0.05;
    let mut s0 = emb.clone() + delta.clone();
    let mut s1 = emb - delta;
    let memory = model
        .memory
        .as_ref()
        .map(|m| (m, m.lookup(layout, false, &dev), m.v3_table_rms()));
    let bank = model.bank.as_ref().map(|b| (b, b.normalize_keys()));
    let mut anchors = Vec::new();
    let mut stacked = None;
    let mut values = Vec::new();
    let mut routes = Vec::new();
    let loop_start = model.layers.len() / 4;
    let loop_end = model.layers.len().saturating_sub(loop_start);
    let mut moe_layer_slot: Vec<Option<usize>> = vec![None; model.layers.len()];
    let mut va_len_at_layer: Vec<usize> = vec![0; model.layers.len()];
    let mut shared_kv_banks: std::collections::HashMap<usize, (Tensor<4>, Tensor<4>)> =
        std::collections::HashMap::new();
    let mut moe_idx = 0usize;

    let run_block_with_route = |block: &crate::model::KoraBlock,
                                s0: Tensor<3>,
                                s1: Tensor<3>,
                                va_slice: &[Tensor<4>],
                                route: Option<&crate::layers::DepthRoute>,
                                moe_slot: Option<usize>,
                                shared_kv: Option<&(Tensor<4>, Tensor<4>)>,
                                routes: &mut Vec<Tensor<2, Int>>|
     -> (
        Tensor<3>,
        Tensor<3>,
        Tensor<4>,
        Option<(Tensor<4>, Tensor<4>)>,
    ) {
        let hc = block.hc0.as_ref().unwrap();
        let (read, ctrl) = hc.read(&s0, &s1);
        let pre_h = crate::layers::rms_norm_3d_zc(&block.pre, read, block.zero_centered_rms);
        let z = block.canon0.as_ref().unwrap().forward(pre_h, layout);
        let (att, value, produced_kv) = block.attn.forward_with_shared(
            z,
            layout,
            va_slice,
            route,
            crate::config::AmpPrecision::F32,
            shared_kv,
        );
        let (s0, s1) = hc.write(s0, s1, ctrl, att);
        let hc = block.hc1.as_ref().unwrap();
        let (read, ctrl) = hc.read(&s0, &s1);
        let post = block.post_norm(read);
        let z = block.canon1.as_ref().unwrap().forward(post, layout);
        let mut delta = block.ffn.forward(z.clone(), false);
        if let (Some(experts), Some(slot)) = (&block.experts, moe_slot) {
            let (routed, _, top_ids) =
                experts.forward_with_routes(z, &loads.moe[slot], layout, false);
            routes.push(top_ids);
            delta = delta + routed;
        }
        let (s0, s1) = hc.write(s0, s1, ctrl, delta);
        (s0, s1, value, produced_kv)
    };

    for (i, block) in model.layers.iter().enumerate() {
        let before = s0.clone() * 0.6 + s1.clone() * 0.4;
        let mut h = before.clone();
        let anchor = i % model.depth_stride == 0;
        if anchor && !model.vstack {
            anchors.push(rms_norm_unit_3d(before.clone()));
            stacked = None;
        }
        let route = i.checked_sub(1).map(|j| &model.depth[j]);
        let mut touched = false;
        if let Some(depth) = route {
            let stack = stacked.get_or_insert_with(|| Tensor::stack(anchors.clone(), 2));
            h = depth.route_hidden_stacked(h, stack);
            if model.vstack {
                let diff = h.clone() - before.clone();
                s0 = s0 + diff.clone();
                s1 = s1 + diff;
            } else {
                touched = true;
            }
        }
        if anchor && model.vstack {
            anchors.push(rms_norm_unit_3d(before.clone()));
            stacked = None;
        }
        if let Some((mem, features, rho)) = &memory
            && let Some(site) = model.static_layers.iter().position(|&l| l == i)
        {
            if let Some(rho) = rho {
                h = s0.clone() * 0.6 + s1.clone() * 0.4;
                (s0, s1) = mem.inject_streams_v3_cached(s0, s1, &h, features, site, rho.clone());
            } else {
                h = mem.inject(h, features, site, false);
                touched = true;
            }
        }
        if let Some((bank, keys)) = &bank
            && let Some(site) = model.readers.iter().position(|&l| l == i)
        {
            let reader = &model.semantic[site];
            if reader.v2.is_some() {
                h = s0.clone() * 0.6 + s1.clone() * 0.4;
            }
            let out = reader.forward_with_normalized_keys(
                h,
                bank,
                keys,
                &loads.sem[site],
                layout,
                false,
                false,
            );
            h = out.h;
            if let Some(v2) = &reader.v2 {
                (s0, s1) = v2.write_streams(s0, s1, out.scaled_y.expect("V2 write"));
            } else {
                touched = true;
            }
        }
        if touched {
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
        let (ns0, ns1, value, produced_kv) =
            run_block_with_route(block, s0, s1, &values, route, slot, donor_kv, &mut routes);
        if let (Some(owner), Some(kv_pair)) = (kv_owner, produced_kv)
            && owner == i
        {
            shared_kv_banks.insert(owner, kv_pair);
        }
        s0 = ns0;
        s1 = ns1;
        if i == 0 || (model.vstack && anchor && values.len() < 3) {
            values.push(value);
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
                    let dr2 = j.checked_sub(1).map(|k| &model.depth[k]);
                    let loop_donor = model
                        .global_kv_owner(j)
                        .and_then(|owner| shared_kv_banks.get(&owner));
                    let (ns0, ns1, _, _) = run_block_with_route(
                        &model.layers[j],
                        s0,
                        s1,
                        va_slice,
                        dr2,
                        slot_opt,
                        loop_donor,
                        &mut routes,
                    );
                    s0 = ns0;
                    s1 = ns1;
                }
            }
            if model.ouro_halt.is_some() {
                candidates.push(Tensor::stack(vec![s0, s1], 2));
                let (mixed, _) = model.mix_exits(candidates, layout);
                (s0, s1) = crate::model::unpack_streams(mixed);
            }
        }
    }
    let beta = model
        .backout_beta
        .as_ref()
        .unwrap()
        .val()
        .reshape([1, 1, 1]);
    let mut h = s0 * beta.clone() + s1 * (beta.neg() + 1.0);
    if let (Some(lam), [_, a, b, c, ..]) = (&model.backout_lam, anchors.as_slice()) {
        let weight = |i| lam.val().narrow(0, i, 1).reshape([1, 1, 1]);
        let rho = (h.clone().powf_scalar(2.0).mean_dim(2) + crate::config::EPS_F32).sqrt();
        let back = a.clone() * weight(0) + b.clone() * weight(1) + c.clone() * weight(2);
        h = h - rho * back;
    }
    (
        crate::layers::rms_norm_3d_zc(&model.final_norm, h, model.zero_centered_rms),
        Some(Tensor::cat(routes, 1)),
    )
}

/// Read scores and the number of changed expert IDs in a single synchronization.
fn checked_route_scores(scores: Tensor<2>, changes: Vec<Tensor<1>>) -> Result<Vec<f32>, String> {
    let scores = scores.flatten::<1>(0, 1);
    let check = !changes.is_empty();
    let values = if check {
        Tensor::cat(vec![scores, Tensor::cat(changes, 0).sum()], 0)
    } else {
        scores
    };
    let mut values = values
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("reading RLVR scores: {e:?}"))?;
    if check {
        let flips = values.pop().unwrap();
        if flips != 0.0 {
            return Err(format!(
                "RLVR replay mismatch: {flips} MoE expert IDs changed"
            ));
        }
    }
    Ok(values)
}

struct Rollout {
    ids: Vec<u32>,
    reward: f32,
    behavior: Vec<f32>,
    /// Ordered top-2 IDs for the prompt and each additional input token.
    routes: Option<Tensor<2, Int>>,
}

struct RolloutSource<'a> {
    tok: &'a BpeTokenizer,
    args: &'a PosttrainArgs,
    loads: &'a KoraLoadStates,
    rope: &'a RopeTable,
    dev: &'a Device,
    reward: &'a dyn RewardFn,
}

impl RolloutSource<'_> {
    fn collect(
        &self,
        row: &Json,
        prompt: &[u32],
        model: &KoraModel,
        rng: &mut Sampler,
    ) -> Result<Vec<Rollout>, String> {
        let Self {
            tok,
            args,
            loads,
            rope,
            dev,
            reward,
        } = *self;
        let max_tokens = args.grpo.max_completion_tokens;
        if max_tokens > args.cfg.context.saturating_sub(prompt.len()) {
            return Err("RLVR prompt plus max_completion_tokens exceeds context".into());
        }
        let scorer = reward.prepare(RewardTask(row))?;
        let score = |text: &str| {
            let r = scorer(text)?;
            if r.is_finite() {
                Ok(r)
            } else {
                Err("non-finite reward".to_owned())
            }
        };
        if let Some(supplied) = row.get("responses") {
            let values = supplied.array()?;
            if values.len() < 2 {
                return Err("supply at least two rollouts per group".into());
            }
            return values
                .iter()
                .map(|value| {
                    let text = value.string()?;
                    let mut ids = content(tok, text)?;
                    ids.push(SPECIAL_END);
                    if ids.len() > max_tokens {
                        return Err("supplied completion exceeds context or token budget".into());
                    }
                    Ok(Rollout {
                        ids,
                        reward: score(text)?,
                        behavior: Vec::new(),
                        routes: None,
                    })
                })
                .collect();
        }
        let frozen = model.clone().freeze();
        let mut group = Vec::with_capacity(args.group_size);
        // Temperature 1, no top-k or top-p truncation.
        let config = GenerateConfig::default();
        // Adaptive training mixes soft exits. The inference cache uses hard
        // exits with carry, which would sample from a different policy.
        let mut cache = (args.kv_cache_rollout && frozen.ouro_halt.is_none())
            .then(|| KoraKvCache::new(&args.cfg, dev));
        for _ in 0..args.group_size {
            let mut history = prompt.to_vec();
            let mut behavior = Vec::with_capacity(max_tokens);
            let mut routes = None;
            for step in 0..max_tokens {
                let mut probs = if let Some(cache) = &mut cache {
                    if step == 0 {
                        cache.enable_route_trace();
                        cache
                            .prefill(&frozen, loads, &args.cfg, rope, prompt, false, dev)
                            .0
                    } else {
                        cache
                            .decode_step(
                                &frozen,
                                loads,
                                &args.cfg,
                                rope,
                                *history.last().unwrap(),
                                false,
                                dev,
                            )
                            .0
                    }
                } else {
                    let t = history.len();
                    let layout = DocumentLayout::build(
                        &history,
                        &history,
                        1,
                        t,
                        args.cfg.bos_id,
                        args.cfg.vocab as u32,
                        rope,
                        dev,
                    );
                    let (h, trace) =
                        online_features(&frozen, token_tensor(&history, 1, dev), &layout, loads);
                    let mut changes = Vec::new();
                    if let (Some(previous), Some(next)) = (routes, &trace) {
                        let prefix = next.clone().narrow(0, 0, t - 1);
                        changes.push(prefix.not_equal(previous).float().sum());
                    }
                    routes = trace;
                    let (probs, _) = mixture_rows(&frozen, h, &layout, &[t - 1], false);
                    checked_route_scores(probs, changes)?
                };
                filter_response_probs(&mut probs)?;
                let id = rng.sample(&probs, &config);
                history.push(id);
                behavior.push(probs[id as usize].ln());
                if id == SPECIAL_END || id == SPECIAL_EOS {
                    break;
                }
            }
            if let Some(cache) = &mut cache {
                routes = cache.take_route_trace();
            }
            let ids = history.split_off(prompt.len());
            let visible = if matches!(ids.last(), Some(&SPECIAL_END | &SPECIAL_EOS)) {
                &ids[..ids.len() - 1]
            } else {
                &ids[..]
            };
            let text = tok.decode_with_specials(visible, true);
            group.push(Rollout {
                ids,
                behavior,
                reward: score(&text)?,
                routes,
            });
        }
        Ok(group)
    }
}

struct ReplayScores {
    current: Tensor<2>,
    routes: Option<Tensor<2, Int>>,
    reference: Option<Tensor<2>>,
    full_kl: Option<Tensor<2>>,
}

struct Replay {
    x: Vec<u32>,
    y: Vec<u32>,
    mask: Tensor<2>,
    mask_cpu: Vec<f32>,
    layout: DocumentLayout,
    start: usize,
    width: usize,
    online: bool,
}

impl Replay {
    fn new(
        prompt: &[u32],
        group: &[Rollout],
        cfg: &KoraConfig,
        rope: &RopeTable,
        dev: &Device,
    ) -> Self {
        let b = group.len();
        let width = group.iter().map(|r| r.ids.len()).max().unwrap();
        let start = prompt.len() - 1;
        let t = start + width;
        let mut x = Vec::with_capacity(b * t);
        let mut y = Vec::with_capacity(b * t);
        let mut mask = vec![0.0f32; b * width];
        for (i, r) in group.iter().enumerate() {
            x.extend_from_slice(prompt);
            x.extend_from_slice(&r.ids[..r.ids.len() - 1]);
            y.extend_from_slice(&prompt[1..]);
            y.extend_from_slice(&r.ids);
            x.resize((i + 1) * t, cfg.bos_id);
            y.resize((i + 1) * t, cfg.bos_id);
            mask[i * width..i * width + r.ids.len()].fill(1.0);
        }
        let layout = DocumentLayout::build(&x, &y, b, t, cfg.bos_id, cfg.vocab as u32, rope, dev);
        Self {
            x,
            y,
            mask: Tensor::from_data(TensorData::new(mask.clone(), [b, width]), dev),
            mask_cpu: mask,
            layout,
            start,
            width,
            online: group.iter().any(|r| !r.behavior.is_empty()),
        }
    }

    /// Keep the prompt as causal history, projecting only response chunks.
    /// Reference scores for stored actions and KL share one frozen forward.
    fn score(
        &self,
        model: &KoraModel,
        reference: Option<&KoraModel>,
        loads: &KoraLoadStates,
        chunk: usize,
        exact_kl: bool,
    ) -> ReplayScores {
        let b = self.layout.batch;
        let t = self.layout.seq_len;
        let dev = self.mask.device();
        let inputs = token_tensor(&self.x, b, &dev);
        let targets = token_tensor(&self.y, b, &dev);
        let forward = |m: &KoraModel| {
            m.forward_features(inputs.clone(), &self.layout, loads, None, 0.0, false, false)
                .0
        };
        let frozen = reference.map(|m| (m, forward(m).detach()));
        let (h, routes) = if self.online {
            online_features(model, inputs, &self.layout, loads)
        } else {
            (forward(model), None)
        };
        let mut current = Vec::new();
        let mut old = Vec::new();
        let mut kl = Vec::new();
        let chunk = chunk.min(self.width);
        for row in 0..b {
            let features = |z: &Tensor<3>| z.clone().narrow(0, row, 1).reshape([t, model.d_model]);
            let hidden = features(&h);
            let pointer = model
                .pointer
                .as_ref()
                .map(|p| ReplayPointer::new(p, hidden.clone(), &self.layout, row));
            let frozen = frozen.as_ref().map(|(m, z)| {
                let hidden = features(z);
                let pointer = m
                    .pointer
                    .as_ref()
                    .map(|p| ReplayPointer::new(p, hidden.clone(), &self.layout, row));
                (m, hidden, pointer)
            });
            for off in (0..self.width).step_by(chunk) {
                let n = chunk.min(self.width - off);
                let start = self.start + off;
                let y = targets.clone().slice([row..row + 1, start..start + n]);
                let valid = self.mask.clone().slice([row..row + 1, off..off + n]);
                let masks = pointer.as_ref().map(|p| p.masks(start, n));
                let score = |m: &KoraModel, z: &Tensor<2>, pointer: &Option<ReplayPointer<'_>>| {
                    let hidden = z.clone().narrow(0, start, n);
                    let ptr = pointer
                        .as_ref()
                        .zip(masks.as_ref())
                        .map(|(p, masks)| p.chunk(hidden.clone(), masks, m.vocab));
                    let h = hidden.unsqueeze_dim::<3>(0);
                    if exact_kl {
                        let (chosen, law) =
                            filtered_policy_chunk(h, m.emb.val(), y.clone(), ptr, valid.clone());
                        (chosen, Some(law))
                    } else {
                        let chosen = sequence_filtered_policy_logprobs(
                            h,
                            m.emb.val(),
                            y.clone(),
                            ptr,
                            valid.clone(),
                            chunk,
                            1.0,
                            None,
                        );
                        (chosen, None)
                    }
                };
                let (chosen, law) = score(model, &hidden, &pointer);
                current.push(chosen);
                if let Some((m, z, p)) = &frozen {
                    let (chosen, ref_law) = score(m, z, p);
                    old.push(chosen.detach());
                    if let (Some(law), Some(ref_law)) = (law, ref_law) {
                        kl.push(full_policy_kl(law, ref_law, valid));
                    }
                }
            }
        }
        let join = |parts| Tensor::cat(parts, 1).reshape([b, self.width]);
        ReplayScores {
            current: join(current),
            routes,
            reference: reference.map(|_| join(old)),
            full_kl: exact_kl.then(|| join(kl)),
        }
    }

    /// Online rollouts record one independent decode score per generated token.
    fn checked_behavior(
        &self,
        group: &[Rollout],
        replay: &ReplayScores,
    ) -> Result<(Tensor<2>, f32), String> {
        if !self.online || group.len() != self.layout.batch {
            return Err("RLVR replay mismatch: expected an online rollout per row".into());
        }
        let mut scores = vec![0.0; self.mask_cpu.len()];
        let mut changes = Vec::new();
        for (i, (row, rollout)) in scores.chunks_exact_mut(self.width).zip(group).enumerate() {
            if rollout.behavior.len() != rollout.ids.len() {
                return Err("missing behavior log probability for generated token".into());
            }
            row[..rollout.ids.len()].copy_from_slice(&rollout.behavior);
            match (&rollout.routes, &replay.routes) {
                (Some(expected), Some(actual)) => {
                    let n = self.start + rollout.ids.len();
                    if expected.dims() != [n, actual.dims()[1]] {
                        return Err("RLVR replay mismatch: invalid MoE route trace shape".into());
                    }
                    let valid = actual.clone().narrow(0, i * self.layout.seq_len, n);
                    changes.push(valid.not_equal(expected.clone()).float().sum());
                }
                (None, None) => {}
                _ => return Err("RLVR replay mismatch: missing MoE route trace".into()),
            }
        }
        let current = &replay.current;
        let replayed = checked_route_scores(current.clone().detach(), changes)?;
        let error = verify_replay_consistency(&scores, &replayed, &self.mask_cpu, 1e-4)?;
        let old = Tensor::from_data(
            TensorData::new(scores, [self.layout.batch, self.width]),
            &current.device(),
        );
        Ok((old, error))
    }
}

fn sandbox_timeout(secs: f64) -> Result<Duration, String> {
    Duration::try_from_secs_f64(secs)
        .ok()
        .filter(|t| !t.is_zero() && Instant::now().checked_add(*t).is_some())
        .ok_or_else(|| "--sandbox-timeout-secs must be positive and finite".into())
}

fn json_quote(text: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0'..='\u{1f}' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

// The bundled verifier is a library. Only its sandbox worker runs candidate
// code. A standalone verifier implements the same JSON protocol directly.
const SANDBOX_ADAPTER: &str = r#"
import json, runpy, sys
path, budget = sys.argv[1:]
sys.argv = [path]
api = runpy.run_path(path, run_name="__main__")
if "verify_python" in api and "code_answer" in api:
    row = json.load(sys.stdin)
    result = api["verify_python"](api["code_answer"](row["code"]), row["tests"],
        entry=row["entry_point"], total=min(300., float(budget) * .9))
    print(json.dumps(dict(passed=result.passed, reward=float(result.passed))))
"#;

struct PythonSandboxReward {
    script: Option<PathBuf>,
    timeout: Duration,
}

impl PythonSandboxReward {
    fn new(args: &PosttrainArgs) -> Result<Self, String> {
        let script = args.sandbox_script.clone().or_else(|| {
            let name = "verifier_sandbox.py";
            let sibling = Path::new("../kora_510m_posttrain").join(name);
            let exe = std::env::current_exe().ok();
            let dir = exe.as_deref().and_then(Path::parent);
            [
                dir.map(|p| p.join(name)),
                dir.map(|p| p.join(&sibling)),
                Some(sibling),
                Some(
                    Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("../kora_510m_posttrain")
                        .join(name),
                ),
            ]
            .into_iter()
            .flatten()
            .find(|p| p.is_file())
        });
        if let Some(path) = &script
            && paths_collide(path, &args.output)?
        {
            return Err("RLVR output would overwrite the Python sandbox script".into());
        }
        Ok(Self {
            script,
            timeout: sandbox_timeout(args.sandbox_timeout_secs)?,
        })
    }

    fn path(&self) -> Result<&Path, String> {
        match self.script.as_deref() {
            Some(path) if path.is_file() => Ok(path),
            Some(path) => Err(format!(
                "Missing sandbox script {}. {PYTHON_TASK_ERROR}",
                path.display()
            )),
            None => Err(format!(
                "Cannot find verifier_sandbox.py. {PYTHON_TASK_ERROR}"
            )),
        }
    }

    fn tests(row: &Json) -> Result<String, String> {
        let field = |key| row.get(key).filter(|v| !matches!(v, Json::Null));
        let entry = field("entry_point").map(Json::string).transpose()?;
        let setup = field("test_setup_code")
            .map(Json::string)
            .transpose()?
            .unwrap_or("");
        let tests = field("tests")
            .or_else(|| field("test_list"))
            .or_else(|| field("test"))
            .ok_or("Python RLVR needs executable test, tests or test_list")?;
        let programs = match tests {
            Json::Str(_) => std::slice::from_ref(tests),
            _ => tests.array()?,
        };
        if programs.is_empty() {
            return Err("Python RLVR needs nonempty tests".into());
        }
        let mut encoded = Vec::with_capacity(programs.len());
        for program in programs {
            let test = program.string()?;
            if test.trim().is_empty() {
                return Err("empty Python test".into());
            }
            let mut source = if setup.is_empty() {
                test.to_owned()
            } else {
                format!("{setup}\n{test}")
            };
            // HumanEval supplies a check(candidate) definition without invoking it.
            if test.lines().any(|line| line.starts_with("def check("))
                && !test.lines().any(|line| line.starts_with("check("))
            {
                let name = entry.ok_or("Python check(candidate) needs entry_point")?;
                if !name.starts_with(char::is_alphabetic)
                    || !name.chars().all(|c| c == '_' || c.is_alphanumeric())
                {
                    return Err("invalid Python entry_point".into());
                }
                source.push_str(&format!("\ncheck({name})"));
            }
            encoded.push(json_quote(&source));
        }
        let entry = entry.map_or_else(|| "null".into(), json_quote);
        Ok(format!(
            r#""tests":[{}],"entry_point":{entry}"#,
            encoded.join(",")
        ))
    }

    fn parse_reply(bytes: &[u8]) -> Result<f32, String> {
        let raw = std::str::from_utf8(bytes).map_err(|e| format!("sandbox stdout: {e}"))?;
        let reply = Json::parse(raw).map_err(|e| format!("invalid sandbox JSON: {e}"))?;
        let (Some(Json::Bool(_)), Some(Json::Number(value))) =
            (reply.get("passed"), reply.get("reward"))
        else {
            return Err("sandbox must return boolean passed and numeric reward".into());
        };
        value
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| "invalid sandbox reward".into())
    }

    fn score(&self, code: &str, tests: &str) -> Result<f32, String> {
        let script = self.path()?;
        let payload = format!("{{\"code\":{},{tests}}}\n", json_quote(code));
        let start = Instant::now();
        let interpreters = if cfg!(windows) {
            ["python", "python3"]
        } else {
            ["python3", "python"]
        };
        let mut child = None;
        for python in interpreters {
            let mut cmd = Command::new(python);
            cmd.args(["-I", "-B", "-X", "utf8"]);
            if script.ends_with("verifier_sandbox.py") {
                cmd.args(["-c", SANDBOX_ADAPTER])
                    .arg(script)
                    .arg(self.timeout.as_secs_f64().to_string());
            } else {
                cmd.arg("--").arg(script);
            }
            match cmd
                .env("HIP_VISIBLE_DEVICES", "")
                .env("ROCR_VISIBLE_DEVICES", "")
                .env("CUDA_VISIBLE_DEVICES", "")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
            {
                Ok(proc) => {
                    child = Some(proc);
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(format!("cannot launch {python} sandbox: {e}")),
            }
        }
        let mut child = child.ok_or(
            "Python interpreter missing: install python3 or python on PATH for --reward python",
        )?;
        // Never block the deadline monitor on a full pipe in either direction.
        let mut input = child.stdin.take().unwrap();
        let output = child.stdout.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = input.write_all(payload.as_bytes());
            drop(input);
            let mut bytes = Vec::new();
            let result = result.and_then(|_| output.take(65537).read_to_end(&mut bytes));
            let _ = tx.send(result.map(|_| bytes));
        });
        let result = (|| {
            let timeout = || {
                format!(
                    "Python sandbox timeout after {} seconds",
                    self.timeout.as_secs_f64()
                )
            };
            loop {
                let left = self
                    .timeout
                    .checked_sub(start.elapsed())
                    .ok_or_else(timeout)?;
                if let Some(status) = child.try_wait().map_err(|e| format!("sandbox wait: {e}"))? {
                    if !status.success() {
                        return Err(format!(
                            "Python sandbox {} failed ({status})",
                            script.display()
                        ));
                    }
                    let bytes = rx
                        .recv_timeout(left)
                        .map_err(|_| timeout())?
                        .map_err(|e| format!("sandbox I/O: {e}"))?;
                    if bytes.len() > 65536 {
                        return Err("sandbox stdout exceeds 64 KiB".into());
                    }
                    return Self::parse_reply(&bytes);
                }
                std::thread::sleep(left.min(Duration::from_millis(5)));
            }
        })();
        if result.is_err() {
            let _ = child.kill();
        }
        let _ = child.wait();
        result
    }
}

impl RewardFn for PythonSandboxReward {
    fn prepare<'a>(&'a self, task: RewardTask<'a>) -> Result<RewardScorer<'a>, String> {
        self.path()?;
        let tests = Self::tests(task.0)?;
        Ok(Box::new(move |code| self.score(code, &tests)))
    }

    // The legacy scalar interface takes one executable test as its gold.
    // Training always calls prepare(), preserving all protocol and I/O errors.
    fn reward(&self, response: &str, gold: &str) -> f32 {
        self.score(
            response,
            &format!(r#""tests":[{}],"entry_point":null"#, json_quote(gold)),
        )
        .unwrap_or(f32::NAN)
    }
}

struct AutoReward(PythonSandboxReward);

impl AutoReward {
    fn scalar_verifier(gold: &str) -> &'static dyn RewardFn {
        let trimmed = gold.trim();
        if trimmed == "NO_TOOL" || trimmed.starts_with(['[', '{']) {
            &crate::tool_calling::ToolCallReward
        } else {
            &MathReward
        }
    }
}

impl RewardFn for AutoReward {
    fn prepare<'a>(&'a self, task: RewardTask<'a>) -> Result<RewardScorer<'a>, String> {
        if python_task(task.0) {
            self.0.prepare(task)
        } else {
            Self::scalar_verifier(task.gold()?).prepare(task)
        }
    }

    fn validate_gold(&self, gold: &str) -> Result<(), String> {
        if python_answer(gold) {
            return self.0.path().map(|_| ());
        }
        Self::scalar_verifier(gold).validate_gold(gold)
    }

    fn reward(&self, completion: &str, gold: &str) -> f32 {
        Self::scalar_verifier(gold).reward(completion, gold)
    }
}

pub fn run_train_rlvr(base: Device, args: PosttrainArgs) -> Result<PosttrainReport, String> {
    match args.reward_kind {
        RlvrRewardKind::Math => run_train_rlvr_with_reward(base, args, &MathReward),
        RlvrRewardKind::ToolCall => {
            run_train_rlvr_with_reward(base, args, &crate::tool_calling::ToolCallReward)
        }
        RlvrRewardKind::Python => {
            let reward = PythonSandboxReward::new(&args)?;
            reward.path()?;
            run_train_rlvr_with_reward(base, args, &reward)
        }
        RlvrRewardKind::Auto => {
            let reward = AutoReward(PythonSandboxReward::new(&args)?);
            run_train_rlvr_with_reward(base, args, &reward)
        }
    }
}

/// Log steps count attempts, including skipped groups. The sampler consumes
/// exactly one draw per generated token, including EOS, and none for stored
/// responses. Replaying only the integer RNG avoids resampling any prompts.
#[derive(Default)]
struct RlvrProgress {
    attempts: usize,
    draws: u64,
}

impl RlvrProgress {
    fn cursor(&self, args: &PosttrainArgs, data: &Dataset, digest: &[i32; 8]) -> Vec<i32> {
        let mut words = data.cursor(args.cfg.context, digest);
        words.push(i32::from_le_bytes(*b"RLV1"));
        for value in [
            self.attempts as u64,
            self.draws,
            args.seed,
            args.group_size as u64,
            args.grpo.max_completion_tokens as u64,
            args.lr.unwrap_or(3e-6).to_bits(),
            args.rlvr_deltanet_lr_scale.to_bits(),
        ] {
            words.extend([value as i32, (value >> 32) as i32]);
        }
        words.extend([
            args.grpo.clip_low.to_bits() as i32,
            args.grpo.clip_high.to_bits() as i32,
            args.grpo.kl_beta.to_bits() as i32,
        ]);
        words
    }

    fn restore(
        &mut self,
        args: &PosttrainArgs,
        data: &mut Dataset,
        digest: &[i32; 8],
        cursor: &[i32],
        completed: usize,
        rng: &mut Sampler,
    ) -> Result<(), String> {
        let len = data.files.len() * 2 + 10;
        let (offsets, progress) = cursor
            .split_at_checked(len)
            .ok_or("truncated RLVR cursor")?;
        data.restore(offsets, args.cfg.context, digest)?;
        let [_, lo, hi, draw_lo, draw_hi, ..] = progress else {
            return Err("missing RLVR progress".into());
        };
        let join = |a: i32, b: i32| u64::from(a as u32) | (u64::from(b as u32) << 32);
        self.attempts = usize::try_from(join(*lo, *hi)).map_err(|_| "RLVR attempt overflow")?;
        self.draws = join(*draw_lo, *draw_hi);
        if self.attempts < completed
            || self.draws
                > (self.attempts as u64)
                    .saturating_mul(args.group_size as u64)
                    .saturating_mul(args.grpo.max_completion_tokens as u64)
            || self.cursor(args, data, digest) != cursor
        {
            return Err("invalid RLVR cursor or changed seed, group size, token budget, LR or Dr.GRPO options".into());
        }
        for _ in 0..self.draws {
            rng.next();
        }
        Ok(())
    }
}

pub fn run_train_rlvr_with_reward(
    base: Device,
    args: PosttrainArgs,
    reward: &dyn RewardFn,
) -> Result<PosttrainReport, String> {
    let grpo = &args.grpo;
    if args.save_every == Some(0)
        || args.group_size < 2
        || grpo.max_completion_tokens == 0
        || !(0.0 < grpo.clip_low && grpo.clip_low < 1.0)
        || !(0.0 < grpo.clip_high && grpo.clip_high < 1.0)
        || grpo.kl_beta < 0.0
        || !grpo.kl_beta.is_finite()
        || !args.rlvr_deltanet_lr_scale.is_finite()
        || !(0.0..=1.0).contains(&args.rlvr_deltanet_lr_scale)
    {
        return Err("invalid Dr.GRPO options or save interval".into());
    }
    let tok = args.codec()?;
    let mut data = Dataset::open(&args.data)?;
    let digest = data.fingerprint()?;
    let dev = train_device(base);
    let mut archive = KbinArchive::load(&args.checkpoint)?;
    let (mut model, mut loads) = args.load_archive(&archive, &dev)?;
    let rope = RopeTable::new(&args.cfg);
    let peak = args.lr.unwrap_or(3e-6);
    let horizon = if args.resume {
        match archive
            .tensors
            .get("meta:schedule_steps")
            .map(|t| &t.payload)
        {
            Some(crate::kbin::KbinPayload::I32(v)) if v.len() == 1 && v[0] > 0 => v[0] as usize,
            _ => return Err("--resume requires a complete Stage 4 RLVR checkpoint".into()),
        }
    } else {
        args.schedule_steps.unwrap_or(args.steps)
    };
    if !args.resume && horizon < args.steps {
        return Err("--schedule-steps must be at least --steps".into());
    }
    let mut schedule = KoraSchedule::new(horizon, args.cfg.context, false);
    schedule.adam_peak = peak;
    let mut optim = Optim510M::new_posttrain(&model, &args.cfg, schedule, 0.01, &dev);
    if args.rlvr_deltanet_lr_scale < 1.0 {
        let scaled = optim.scale_deltanet_gate_lr(args.rlvr_deltanet_lr_scale);
        if scaled == 0 {
            return Err("--rlvr-deltanet-lr-scale requires a Hybrid/KDA DeltaNet model".into());
        }
    }
    let mut rng = Sampler::new(args.seed);
    let mut progress = RlvrProgress::default();
    let reference = if args.resume {
        // The reference for KL and supplied actions must stay at the original
        // starting checkpoint, even when resuming in place.
        let mut frozen = KbinArchive {
            tensors: std::collections::HashMap::new(),
        };
        archive
            .tensors
            .retain(|name, _| !name.starts_with("weight:"));
        for (name, tensor) in archive
            .tensors
            .extract_if(|key, _| key.starts_with("reference:"))
        {
            frozen
                .tensors
                .insert(name["reference:".len()..].to_owned(), tensor);
        }
        if frozen.tensors.is_empty() {
            return Err("RLVR checkpoint is missing the frozen reference policy".into());
        }
        let reference = args.load_archive(&frozen, &dev)?.0.freeze();
        drop(frozen);
        let cursor = optim.load_state_from_archive(archive, &dev, None)?;
        progress.restore(
            &args,
            &mut data,
            &digest,
            &cursor,
            optim.completed,
            &mut rng,
        )?;
        let end = optim
            .completed
            .checked_add(args.steps)
            .ok_or("RLVR step overflow")?;
        optim.schedule.steps = match args.schedule_steps {
            Some(n) if n < end => {
                return Err("--schedule-steps must cover completed + --steps".into());
            }
            Some(n) => n,
            None => horizon.max(end),
        };
        reference
    } else {
        drop(archive);
        model.clone().freeze()
    };
    let mut report = PosttrainReport::default();
    let mut reward_sum = 0.0;
    let mut count = 0;
    let mut log = PosttrainLog::start(&args, "stage4-rlvr", peak, progress.attempts)?;
    let max_attempts = args
        .steps
        .saturating_mul(8)
        .max(args.steps.saturating_add(16));
    for _ in 0..max_attempts {
        if report.updates == args.steps {
            break;
        }
        let row = data.row()?;
        let prompt = prompt(&row, &tok)?;
        let group = {
            let source = RolloutSource {
                tok: &tok,
                args: &args,
                loads: &loads,
                rope: &rope,
                dev: &dev,
                reward,
            };
            source.collect(&row, &prompt, &model, &mut rng)?
        };
        let b = group.len();
        let rewards: Vec<_> = group.iter().map(|r| r.reward).collect();
        let group_reward = rewards.iter().copied().map(f64::from).sum::<f64>();
        let mean_reward = group_reward / b as f64;
        reward_sum += group_reward;
        count += b;
        // One prompt per attempt. Stored groups may differ from --group-size.
        let (advantages, _, global_active_samples) = drgrpo_filter_active_groups(&rewards, b);
        let tokens = group.iter().map(|r| r.ids.len()).sum::<usize>();
        progress.attempts = progress
            .attempts
            .checked_add(1)
            .ok_or("RLVR attempt overflow")?;
        if !group[0].behavior.is_empty() {
            progress.draws = progress
                .draws
                .checked_add(tokens as u64)
                .ok_or("RLVR draw overflow")?;
        }
        if global_active_samples == 0 {
            // Skip the entire group, including KL and any stale Adam momentum.
            if let Some(log) = &mut log {
                log.record(
                    tokens,
                    StepMetric {
                        phase: "stage4-rlvr-skipped".into(),
                        ..Default::default()
                    },
                    &[
                        ("active_samples", 0.0),
                        ("mean_reward", mean_reward),
                        ("updates", optim.completed as f64),
                    ],
                )?;
            }
            continue;
        }
        let mut accumulated = None;
        let mut loss = Tensor::<1>::zeros([1], &dev);
        let mut diagnostics = Vec::new();
        let mut replay_error: Option<f32> = None;
        // The group denominator already scales each objective. Backpropagate
        // immediately so only one rollout's attention graph is live at a time.
        for (rollout, advantage) in group.iter().zip(advantages) {
            let one = std::slice::from_ref(rollout);
            let replay = Replay::new(&prompt, one, &args.cfg, &rope, &dev);
            let supplied = rollout.behavior.is_empty();
            let exact = grpo.kl_beta > 0.0;
            let scores = replay.score(
                &model,
                (supplied || exact).then_some(&reference),
                &loads,
                args.ce_chunk,
                exact,
            );
            let old = if supplied {
                // Stored actions were sampled at the initial checkpoint.
                scores.reference.unwrap()
            } else {
                let (old, error) = replay.checked_behavior(one, &scores)?;
                replay_error = Some(replay_error.unwrap_or_default().max(error));
                old
            };
            let nll = log
                .as_ref()
                .map(|_| scores.current.clone().detach().sum().neg());
            let metrics = drgrpo_policy_loss_global(
                scores.current,
                old,
                None,
                Tensor::from_data([advantage], &dev),
                replay.mask,
                global_active_samples,
                scores.full_kl,
                grpo,
            );
            loss = loss + metrics.loss.clone().detach();
            let grads = GradientsParams::from_grads(metrics.loss.backward(), &model);
            accumulate_grads(&model, &mut accumulated, grads, 1.0);
            if let Some(nll) = nll {
                let count = rollout.ids.len() as f32;
                diagnostics.push(Tensor::cat(
                    vec![nll, metrics.kl_div * count, metrics.clip_frac * count],
                    0,
                ));
            }
        }
        let mut grads = accumulated.unwrap();
        report.last_loss = check_finite_and_clip_grads(&model, &mut grads, loss, GradClip::Global)?;
        let mut rates = optim.prepare(optim.completed + 1);
        rates.factor = cosine_factor(rates.step, optim.schedule.steps, 0.03, 0.05, 0.0);
        rates.taper = 1.0;
        rates.bias_rate = 0.0;
        let lr = peak * rates.factor;
        let (updated, _) = optim.step_with_norms(
            rates,
            model,
            grads,
            &mut loads,
            &[],
            &[],
            &[],
            Tensor::zeros([1], &dev),
            None,
            &dev,
        );
        model = updated;
        report.updates += 1;
        if let Some(log) = &mut log {
            // Diagnostics are token means even when completion lengths differ.
            let means = Tensor::stack::<2>(diagnostics, 0).sum_dim(0).reshape([3]) / tokens as f32;
            let [nll, kl, clipped] = means
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| format!("reading RLVR metrics: {e:?}"))?
                .try_into()
                .map_err(|_| "expected three RLVR metrics")?;
            let ids: Vec<_> = group.iter().flat_map(|r| r.ids.iter().copied()).collect();
            let mut fields = vec![
                ("loss", report.last_loss.into()),
                ("active_samples", global_active_samples as f64),
                ("updates", optim.completed as f64),
                ("mean_reward", mean_reward),
                ("kl_div", kl.into()),
                ("clip_frac", clipped.into()),
            ];
            if let Some(error) = replay_error {
                fields.push(("max_logp_err", error.into()));
                fields.push(("route_flips", 0.0));
            }
            // The chosen-token replay API emits mixture scores only.
            log.record(tokens, nll_metric(&tok, &ids, nll, 0.0, lr), &fields)?;
        }
        if report.updates == args.steps
            || args
                .save_every
                .is_some_and(|n| optim.completed.is_multiple_of(n))
        {
            let cursor = progress.cursor(&args, &data, &digest);
            crate::posttrain::save_rlvr_checkpoint(
                &model,
                &reference,
                &loads,
                &optim,
                &cursor,
                &args.output,
            )?;
        }
    }
    if report.updates < args.steps {
        if let Some(log) = log {
            log.finish()?;
        }
        return Err("insufficient active groups to complete requested updates".into());
    }
    report.mean_reward = Some((reward_sum / count as f64) as f32);
    if let Some(log) = log {
        log.finish()?;
    }
    Ok(report)
}

/// Dispatcher for the parent binary. Pass flags after the subcommand, with
/// device selection already handled by the caller.
pub fn run_posttrain_cli(
    command: &str,
    base: Device,
    flags: &[String],
) -> Result<PosttrainReport, String> {
    let command = if command == "train-flash" {
        "train-koraflash"
    } else {
        command
    };
    let args = parse_posttrain_args(command, flags)?;
    match command {
        "train-koraflash" => run_train_koraflash(base, args),
        "train-sft" => run_train_sft(base, args),
        "train-rlvr" => run_train_rlvr(base, args),
        _ => Err(format!("unknown post-training command {command}")),
    }
}

fn parse_posttrain_args(command: &str, flags: &[String]) -> Result<PosttrainArgs, String> {
    let mut args = PosttrainArgs::new(KoraConfig::mini(ArchMode::Full), "", "", "");
    args.data.clear();
    let mut context = None;
    let mut max_tokens = None;
    let mut export_mode = None;
    let mut preset = Preset::Mini;
    let mut arch = ArchFlags::default();
    let mut i = 0;
    while i < flags.len() {
        let flag = &flags[i];
        if arch.try_parse(flag, flags, &mut i)? {
            i += 1;
            continue;
        }
        let mut next = || {
            i += 1;
            flags
                .get(i)
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        macro_rules! value {
            () => {
                next()?
                    .parse()
                    .map_err(|_| format!("invalid value for {flag}"))?
            };
        }
        match flag.as_str() {
            "--preset" => preset = parse_preset(next()?)?,
            "--rlvr-deltanet-lr-scale" if command == "train-rlvr" => {
                args.rlvr_deltanet_lr_scale = value!()
            }
            "--no-kv-cache-rollout" if command == "train-rlvr" => args.kv_cache_rollout = false,
            "--sandbox-script" if command == "train-rlvr" => {
                args.sandbox_script = Some(next()?.into())
            }
            "--sandbox-timeout-secs" if command == "train-rlvr" => {
                args.sandbox_timeout_secs = value!();
                sandbox_timeout(args.sandbox_timeout_secs)?;
            }
            "--reward" if command == "train-rlvr" => {
                args.reward_kind = match next()?.as_str() {
                    "math" => RlvrRewardKind::Math,
                    "python" => RlvrRewardKind::Python,
                    "tool" | "tool-call" | "tool_call" => RlvrRewardKind::ToolCall,
                    "auto" => RlvrRewardKind::Auto,
                    other => {
                        return Err(format!(
                            "unknown --reward {other} (use math | tool-call | python | auto)"
                        ));
                    }
                };
            }
            "--context" | "--seq" => context = Some(value!()),
            "--checkpoint" | "--ckpt" | "--resume-ckpt" => args.checkpoint = next()?.into(),
            "--data" | "--jsonl" => args.data.push(next()?.into()),
            "--tokenizer" => args.tokenizer = Some(next()?.into()),
            "--output" | "--save-ckpt" => args.output = next()?.into(),
            "--log-dir" => args.log_dir = Some(next()?.into()),
            "--flash-checkpoint" if command == "train-koraflash" => {
                args.flash_checkpoint = Some(next()?.into())
            }
            "--export-kora2" if command == "train-koraflash" => {
                args.export_kora2 = Some(next()?.into())
            }
            "--export-kora2-mode" if command == "train-koraflash" => {
                export_mode = Some(Kora2Mode::parse(next()?)?)
            }
            "--steps" => args.steps = value!(),
            "--save-every" if matches!(command, "train-sft" | "train-rlvr") => {
                let n = value!();
                if n == 0 {
                    return Err("--save-every must be positive".into());
                }
                args.save_every = Some(n);
            }
            "--schedule-steps" if matches!(command, "train-sft" | "train-rlvr") => {
                args.schedule_steps = Some(value!())
            }
            "--lr" => args.lr = Some(value!()),
            "--seed" => args.seed = value!(),
            "--ce-chunk" => args.ce_chunk = value!(),
            "--distill" => args.distill = value!(),
            "--sampler" if command == "train-koraflash" => {
                args.greedy = match next()?.as_str() {
                    "greedy" => true,
                    "sample" => false,
                    _ => return Err("--sampler must be greedy or sample".into()),
                };
            }
            "--max-anchors" => args.max_anchors = value!(),
            "--resume" => args.resume = true,
            "--freeze-router" | "--freeze-router-bias" if command == "train-sft" => {
                args.freeze_router = true
            }
            "--group-size" => args.group_size = value!(),
            "--max-tokens" | "--max-completion-tokens" => max_tokens = Some(value!()),
            "--clip-low" => args.grpo.clip_low = value!(),
            "--clip-high" => args.grpo.clip_high = value!(),
            "--kl-beta" => args.grpo.kl_beta = value!(),
            _ => return Err(format!("unknown {command} option {flag}")),
        }
        i += 1;
    }
    if args.data.is_empty()
        || [&args.checkpoint, &args.output]
            .into_iter()
            .chain(&args.data)
            .any(|p| p.as_os_str().is_empty())
    {
        let options = match command {
            "train-koraflash" => {
                " [--sampler greedy|sample] [--flash-checkpoint DRAFT.kbin] [--export-kora2 IMAGE [--export-kora2-mode fp32|bf16|q8_0|q4_0]]"
            }
            "train-sft" => " [--resume] [--save-every N] [--freeze-router]",
            "train-rlvr" => {
                " [--reward math|tool-call|python|auto] [--sandbox-script PATH] [--sandbox-timeout-secs 5] [--no-kv-cache-rollout] [--group-size N] [--max-tokens N] [--kl-beta BETA] [--resume] [--save-every N] [--schedule-steps N]"
            }
            _ => "",
        };
        return Err(format!(
            "usage: {command} --checkpoint IN.kbin --data DATA.jsonl [--data MORE.jsonl ...] --output OUT.kbin [--preset mini|arena25m|kora150m|510m] [--tokenizer PATH] [--steps N] [--lr LR] [--log-dir DIR]{options}"
        ));
    }
    if let Some(mode) = export_mode {
        if args.export_kora2.is_none() {
            return Err("--export-kora2-mode requires --export-kora2 PATH".into());
        }
        args.export_kora2_mode = mode;
    }
    let seq = context.unwrap_or_else(|| default_seq(preset, 1024));
    args.cfg = arch.build(preset, ArchMode::Full, seq);
    if let Some(context) = context {
        args.cfg.context = context;
    }
    args.grpo.max_completion_tokens = max_tokens.unwrap_or(256.min(args.cfg.context / 2));
    Ok(args)
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scratch_dir() -> Scratch {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "kora-posttrain-{}-{stamp}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    Scratch(dir)
}

/// Self-contained CPU check. An isolated temporary directory is removed even
/// on a failed assertion. No external weights, tokenizer or corpus are needed.
pub fn run_posttrain_cli_cpu_smoke() {
    let scratch = scratch_dir();
    let dir = &scratch.0;
    let dev = Device::flex();
    dev.seed(4829);
    let mut cfg = KoraConfig::mini(ArchMode::Full);
    cfg.context = 24;
    let base = dir.join("base.kbin");
    let model = KoraModel::new(&cfg, &dev);
    save_pytorch_weights(&model, &KoraLoadStates::new(&cfg, &dev), &base).unwrap();
    let data = dir.join("train.jsonl");
    let run = |cmd: &str, checkpoint: &Path, output: &Path, extra: &[&str]| {
        let log_dir = dir.join(cmd);
        let flags: Vec<String> = [
            "--preset",
            "mini",
            "--context",
            "24",
            "--lr",
            "0.0002",
            "--ce-chunk",
            "3",
            "--checkpoint",
            checkpoint.to_str().unwrap(),
            "--data",
            data.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--log-dir",
            log_dir.to_str().unwrap(),
        ]
        .into_iter()
        .chain(extra.iter().copied())
        .map(String::from)
        .collect();
        run_posttrain_cli(cmd, dev.clone(), &flags)
    };
    let read_log = |cmd: &str, steps: usize| {
        let log_dir = dir.join(cmd);
        let rows = load_step_metrics(&log_dir.join("metrics.jsonl")).unwrap();
        let objectives = fs::read_to_string(log_dir.join("objectives.jsonl")).unwrap();
        assert_eq!(rows.len(), steps);
        assert_eq!(objectives.lines().count(), steps);
        for (i, (row, line)) in rows.iter().zip(objectives.lines()).enumerate() {
            assert_eq!(row.step, i + 1);
            assert!(row.step_ms > 0.0 && row.tok_per_sec > 0.0);
            assert!(row.tokens_seen > 0 && (i == 0 || row.tokens_seen > rows[i - 1].tokens_seen));
            let objective = Json::parse(line).unwrap();
            let number = |name| match objective.field(name).unwrap() {
                Json::Number(v) => v.parse::<f64>().unwrap(),
                _ => panic!("expected numeric {name}"),
            };
            assert_eq!(number("step"), row.step as f64);
            match row.phase.as_str() {
                "stage2-koraflash" => {
                    assert_eq!(number("anchors"), 4.0);
                    assert!(
                        (number("loss") - row.mix_nll - 0.30 * number("draft_loss")).abs() < 1e-5
                    );
                }
                "stage3-sft" => {
                    assert!((number("loss") - row.mix_nll - 0.12 * row.base_nll).abs() < 1e-5);
                }
                "stage4-rlvr" => {
                    assert_eq!(number("active_samples"), 2.0);
                    assert_eq!(number("mean_reward"), 0.5);
                    assert!(number("kl_div").is_finite() && number("loss").is_finite());
                    if cmd == "online" {
                        assert!(number("max_logp_err") < 1e-4);
                        assert_eq!(number("route_flips"), 0.0);
                    } else {
                        assert!(objective.get("max_logp_err").is_none());
                    }
                }
                "stage4-rlvr-skipped" => {
                    assert_eq!(number("active_samples"), 0.0);
                    assert!(objective.get("loss").is_none() && objective.get("kl_div").is_none());
                }
                phase => panic!("unexpected phase {phase}"),
            }
        }
        let summary =
            Json::parse(&fs::read_to_string(log_dir.join("summary.json")).unwrap()).unwrap();
        assert!(matches!(summary.get("steps"), Some(Json::Number(n)) if n == &steps.to_string()));
        assert!(
            matches!(summary.get("tokens_seen"), Some(Json::Number(n)) if n == &rows.last().unwrap().tokens_seen.to_string())
        );
        rows
    };
    let draft = dir.join("flash.kbin");
    let image = dir.join("flash.kora2");
    let initial = dir.join("initial.kbin");
    save_koraflash_kbin(&KoraFlash::new(&cfg, &dev), &initial).unwrap();
    fs::write(&data, "{\"text\":\"abc abc abc\"}\n").unwrap();
    let report = run(
        "train-koraflash",
        &base,
        &draft,
        &[
            "--max-anchors",
            "4",
            "--flash-checkpoint",
            initial.to_str().unwrap(),
            "--export-kora2",
            image.to_str().unwrap(),
            "--export-kora2-mode",
            "q4_0",
        ],
    )
    .unwrap();
    assert_eq!(report.updates, 1);
    let rows = read_log("train-koraflash", 1);
    assert!(report.last_loss > rows[0].mix_nll as f32);
    let adapter = KbinArchive::load(&draft).unwrap();
    assert_eq!(
        adapter
            .tensors
            .iter()
            .filter(|(name, _)| name.starts_with("weight:"))
            .map(|(_, t)| t.as_f32().len())
            .sum::<usize>(),
        KoraFlash::expected_param_count(&cfg)
    );
    assert_eq!(adapter.tensors.len(), 18);
    assert_eq!(
        adapter.get("meta:n_taps").as_i32(),
        [cfg.anchors().len() as i32]
    );
    assert_eq!(
        adapter.get("weight:flash.fuse.weight").shape,
        [cfg.d, cfg.anchors().len() * cfg.d]
    );
    assert!(!adapter.tensors.contains_key("weight:emb.weight"));
    assert_ne!(
        adapter.get("weight:flash.fuse.weight").as_f32(),
        KbinArchive::load(&initial)
            .unwrap()
            .get("weight:flash.fuse.weight")
            .as_f32()
    );
    let inspection = crate::tools::inspect_kora2(&image).unwrap();
    assert_eq!(inspection.mode, "Q4_0");
    assert!(inspection.payload_sha256_ok && inspection.crc_fail_names.is_empty());
    assert_eq!(inspection.crc_ok_count, inspection.tensor_count);
    let header = Json::parse(&inspection.header_json).unwrap();
    assert!(matches!(header.get("spec"), Some(Json::Bool(true))));
    let tensors = header.field("tensors").unwrap();
    assert_eq!(
        tensors
            .field("flash.fuse.weight")
            .unwrap()
            .field("dtype")
            .unwrap()
            .string()
            .unwrap(),
        "Q4_0"
    );
    println!(
        "[PASS] Stage 2 KoraFlash composite loss {:.6}, verified Q4_0 KORA2 v2",
        report.last_loss
    );

    let sft = dir.join("sft.kbin");
    let resumed = dir.join("resumed.kbin");
    fs::write(&data, r#"{"messages":[{"role":"user","content":"a<|assistant|>b"},{"role":"assistant","content":"c"}]}"#).unwrap();
    let err = run("train-sft", &base, &sft, &[]).unwrap_err();
    assert!(err.contains("JSONL byte 0") && err.contains("reserved control ID 4"));
    assert!(!sft.exists());
    fs::write(&data, concat!(
        r#"{"messages":[{"role":"user","content":"1+1"},{"role":"assistant","content":"2"}]}"#, "\n",
        r#"{"messages":[{"role":"user","content":"2+2"},{"role":"assistant","content":"4"}]}"#, "\n",
        r#"{"messages":[{"role":"system","content":"math"},{"role":"user","content":"3+3"},{"role":"assistant","content":"6"}]}"#, "\n",
    )).unwrap();
    let report = run("train-sft", &base, &sft, &[]).unwrap();
    assert_eq!(report.updates, 1);
    let rows = read_log("train-sft", 1);
    let m = &rows[0];
    assert_ne!(m.mix_nll, m.base_nll);
    assert!((f64::from(report.last_loss) - m.mix_nll - 0.12 * m.base_nll).abs() < 1e-5);
    let gate_bias = |path: &Path| {
        KbinArchive::load(path)
            .unwrap()
            .get("weight:pointer.gate.bias")
            .as_f32()[0]
    };
    assert_ne!(gate_bias(&sft), gate_bias(&base));
    let first = KbinArchive::load(&state_path(&sft)).unwrap();
    assert_eq!(first.get("meta:completed").as_i32(), [1]);
    let cursor = first.get("meta:cursor").as_i32()[0];
    assert!(cursor > 0 && (cursor as u64) < fs::metadata(&data).unwrap().len());
    let objectives = dir.join("train-sft/objectives.jsonl");
    let original = fs::read_to_string(&objectives).unwrap();
    for broken in [original.trim_end(), "{\"step\":2}\n"] {
        fs::write(&objectives, broken).unwrap();
        let err = run("train-sft", &sft, &resumed, &["--resume"]).unwrap_err();
        assert!(err.contains("objectives.jsonl"), "{err}");
        assert!(!resumed.exists() && !state_path(&resumed).exists());
    }
    fs::write(&objectives, original).unwrap();
    let report = run("train-sft", &sft, &resumed, &["--resume"]).unwrap();
    assert_eq!(report.updates, 1);
    let rows = read_log("train-sft", 2);
    assert_eq!(rows[1].phase, "stage3-sft");
    let second = KbinArchive::load(&state_path(&resumed)).unwrap();
    assert_eq!(second.get("meta:completed").as_i32(), [2]);
    assert!(second.get("meta:cursor").as_i32()[0] > cursor);
    let embedding = |path: &Path| {
        KbinArchive::load(path)
            .unwrap()
            .get("weight:emb.weight")
            .as_f32()
            .to_vec()
    };
    let learned = embedding(&resumed);
    assert_ne!(learned, embedding(&base));
    assert!(learned.iter().all(|v| v.is_finite()));
    println!(
        "[PASS] Stage 3 DualCopyDoc SFT, control rejection and resume, loss {:.6}",
        report.last_loss
    );

    let rl = dir.join("rl.kbin");
    fs::write(
        &data,
        concat!(
            r#####"{"prompt":"2+2","answer":"#### 4","responses":["\\boxed{4}","#### 5"]}"#####,
            "\n",
            r#"{"prompt":"2+2","answer":4,"responses":["3","5"]}"#,
            "\n",
            r#"{"prompt":"2+2","answer":4,"responses":["4","6"]}"#,
            "\n",
        ),
    )
    .unwrap();
    let oversized = run("train-rlvr", &resumed, &rl, &["--max-tokens", "18"]).unwrap_err();
    assert!(oversized.contains("exceeds context") && !rl.exists());
    // The middle group is constant even though KL is enabled and Adam has momentum.
    let report = run("train-rlvr", &resumed, &rl, &["--steps", "2"]).unwrap();
    assert_eq!(report.updates, 2);
    assert_eq!(report.mean_reward, Some(2.0 / 6.0));
    let rows = read_log("train-rlvr", 3);
    assert_eq!(rows[1].phase, "stage4-rlvr-skipped");
    assert_eq!(rows[1].lr, 0.0);
    assert_eq!(rows[0].lr, 0.0002);
    assert_eq!(rows[2].lr, 0.0002 * 0.05);
    assert!(rows[0].mix_nll > 0.0 && rows[2].mix_nll > 0.0);
    let config = fs::read_to_string(dir.join("train-rlvr/config.json")).unwrap();
    assert!(config.contains(r#""kl_beta":0.02"#));
    let after = embedding(&rl);
    assert!(after.iter().all(|x| x.is_finite()));
    assert_ne!(learned, after, "Dr.GRPO did not update the policy");

    // Force a live group independently of which tokens the tiny policy samples.
    // These scores come from single-prefix decoding and must match replay.
    fs::write(&data, r#"{"prompt":"abab","answer":"a"}"#).unwrap();
    let mut args = PosttrainArgs::new(cfg, &rl, &data, dir.join("online.kbin"));
    assert_eq!(args.grpo.kl_beta, 0.02);
    args.group_size = 2;
    args.grpo.max_completion_tokens = 2;
    args.log_dir = Some(dir.join("online"));
    let first = std::cell::Cell::new(true);
    let reward = |_: &str, _: &str| if first.replace(false) { 1.0 } else { 0.0 };
    let online = run_train_rlvr_with_reward(dev.clone(), args, &reward).unwrap();
    assert_eq!(online.updates, 1);
    assert_eq!(online.mean_reward, Some(0.5));
    let online_rows = read_log("online", 1);
    assert!(online_rows[0].mix_nll > 0.0);
    assert_eq!(online_rows[0].lr, 3e-6);
    println!(
        "[PASS] Stage 4 Dr.GRPO filtering, FP32 replay, KL beta 0.02 and JSONL, loss {:.6}",
        report.last_loss
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::KoraGenerator;

    fn mini_run(dir: &Path) -> PosttrainArgs {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let mut loads = KoraLoadStates::new(&cfg, &dev);
        // A nonuniform EMA makes the first bias update observable for any seed.
        loads.moe[0].ema = Tensor::from_data([1.0f32, -1.0, 0.0, 0.0], &dev);
        let base = dir.join("base.kbin");
        save_pytorch_weights(&KoraModel::new(&cfg, &dev), &loads, &base).unwrap();
        let mut args =
            PosttrainArgs::new(cfg, base, dir.join("rows.jsonl"), dir.join("trained.kbin"));
        args.log_dir = Some(dir.join("log"));
        args
    }

    fn mini_cli(args: &PosttrainArgs, stage: &str, extra: &[&str]) -> PosttrainReport {
        let flags: Vec<_> = [
            "--checkpoint",
            args.checkpoint.to_str().unwrap(),
            "--data",
            args.data[0].to_str().unwrap(),
            "--output",
            args.output.to_str().unwrap(),
            "--log-dir",
            args.log_dir.as_ref().unwrap().to_str().unwrap(),
        ]
        .into_iter()
        .chain(extra.iter().copied())
        .map(String::from)
        .collect();
        run_posttrain_cli(stage, Device::flex(), &flags).unwrap()
    }

    #[test]
    fn draft_decay_only_applies_to_linear_weights() {
        let dev = Device::flex().autodiff();
        let flash = KoraFlash::new(&KoraConfig::mini(ArchMode::Full), &dev);
        // Zero gradients isolate the decoupled term, including on the normally
        // unused hint gate bias. The 2D slot is another no-decay parameter.
        struct ZeroGrads(GradientsParams);
        impl ModuleVisitor for ZeroGrads {
            fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
                self.0
                    .register(p.id, Tensor::<D>::zeros(p.dims(), &p.val().device()));
            }
        }
        let mut zero = ZeroGrads(GradientsParams::new());
        flash.visit(&mut zero);
        let after = draft_optimizer(&flash).step(0.5, flash.clone(), zero.0);
        let check = |old: &Param<Tensor<2>>, new: &Param<Tensor<2>>| {
            let error = (new.val() - old.val() * 0.995)
                .abs()
                .max()
                .into_scalar::<f32>();
            assert!(error < 1e-7);
        };
        check(&flash.fuse.weight, &after.fuse.weight);
        check(&flash.block.down.weight, &after.block.down.weight);
        check(&flash.survival.weight, &after.survival.weight);
        assert_eq!(flash.slot.val().into_data(), after.slot.val().into_data());
        for (old, new) in [
            (&flash.mask, &after.mask),
            (&flash.block.pre.gamma, &after.block.pre.gamma),
            (&flash.final_norm.gamma, &after.final_norm.gamma),
            (
                flash.hint_gate.bias.as_ref().unwrap(),
                after.hint_gate.bias.as_ref().unwrap(),
            ),
        ] {
            assert_eq!(old.val().into_data(), new.val().into_data());
        }
    }

    #[test]
    fn draft_schedule_and_greedy_distillation() {
        let factor = |step, steps| cosine_factor(step, steps, 0.05, 0.10, 0.80);
        assert_eq!(factor(1, 1), 1.0);
        assert_eq!(factor(2, 2), 0.10);
        assert_eq!(factor(1, 50), 0.5); // Python round(2.5) == 2.
        assert_eq!(factor(1, 100), 0.2);
        assert_eq!(factor(5, 100), 1.0);
        assert_eq!(factor(80, 100), 1.0);
        assert!((factor(90, 100) - 0.55).abs() < 1e-12);
        assert_eq!(factor(100, 100), 0.10);

        let scratch = scratch_dir();
        let mut args = mini_run(&scratch.0);
        fs::write(&args.data[0], r#"{"text":"abc"}"#).unwrap();
        let init = scratch.0.join("draft.kbin");
        save_koraflash_kbin(&KoraFlash::new(&args.cfg, &Device::flex()), &init).unwrap();
        let init = init.to_str().unwrap();
        let greedy = mini_cli(
            &args,
            "train-koraflash",
            &[
                "--flash-checkpoint",
                init,
                "--sampler",
                "greedy",
                "--distill",
                "1",
            ],
        );
        args.log_dir = Some(scratch.0.join("sample"));
        let plain = mini_cli(
            &args,
            "train-koraflash",
            &[
                "--flash-checkpoint",
                init,
                "--sampler",
                "sample",
                "--distill",
                "0",
            ],
        );
        assert_eq!(greedy.last_loss, plain.last_loss);
        args.log_dir = Some(scratch.0.join("distill"));
        let sampled = mini_cli(
            &args,
            "train-koraflash",
            &[
                "--flash-checkpoint",
                init,
                "--sampler",
                "sample",
                "--distill",
                "1",
                "--steps",
                "2",
            ],
        );
        assert_eq!(sampled.updates, 2);
        let metrics = load_step_metrics(&scratch.0.join("distill/metrics.jsonl")).unwrap();
        assert_eq!(metrics[0].lr, 3e-4);
        assert_eq!(metrics[1].lr, 3e-4 * 0.1);
        let objectives = fs::read_to_string(scratch.0.join("distill/objectives.jsonl")).unwrap();
        let row = Json::parse(objectives.lines().next().unwrap()).unwrap();
        assert!(matches!(row.get("distill"), Some(Json::Number(v)) if v == "1"));
    }

    #[test]
    fn periodic_sft_checkpoint_survives_a_later_bad_record() {
        let scratch = scratch_dir();
        let mut args = mini_run(&scratch.0);
        let row = r#"{"prompt":"1+1","response":"2"}"#;
        args.cfg.context = parse_sft_jsonl_line(row, &BpeTokenizer::mini_ascii())
            .unwrap()
            .input_ids
            .len();
        fs::write(&args.data[0], format!("{row}\ninvalid\n")).unwrap();
        args.steps = 2;
        args.save_every = Some(1);
        let output = args.output.clone();
        let err = run_train_sft(Device::flex(), args).unwrap_err();
        assert!(err.contains("JSONL byte"), "{err}");
        assert!(output.is_file());
        let state = KbinArchive::load(&state_path(&output)).unwrap();
        assert_eq!(state.get("meta:completed").as_i32(), [1]);
        assert_eq!(state.get("meta:cursor").as_i32()[0] as usize, row.len() + 1);
    }

    #[test]
    fn sft_commits_router_bias_unless_frozen() {
        let scratch = scratch_dir();
        let mut args = mini_run(&scratch.0);
        fs::write(&args.data[0], r#"{"prompt":"1+1","response":"2"}"#).unwrap();
        let bias = "weight:layers.2.experts.bias";
        let ema = "weight:layers.2.experts.ema";
        let base = KbinArchive::load(&args.checkpoint).unwrap();
        mini_cli(&args, "train-sft", &[]);
        let trained = KbinArchive::load(&args.output).unwrap();
        let after = trained.get(bias).as_f32();
        assert_ne!(after, base.get(bias).as_f32());
        let shifts: Vec<_> = trained
            .get(ema)
            .as_f32()
            .iter()
            .map(|&load| -0.005 * (2.0 * load).tanh())
            .collect();
        let center = shifts.iter().sum::<f32>() / shifts.len() as f32;
        for (&actual, shift) in after.iter().zip(shifts) {
            assert!((actual - (shift - center)).abs() < 1e-7);
        }
        let gate = "weight:pointer.gate.bias";
        let change = (trained.get(gate).as_f32()[0] - base.get(gate).as_f32()[0]).abs();
        assert!((change - 0.5 * 5e-5).abs() < 5e-7, "gate update {change}");
        args.log_dir = Some(scratch.0.join("frozen"));
        args.output = scratch.0.join("frozen.kbin");
        mini_cli(&args, "train-sft", &["--freeze-router"]);
        let frozen = KbinArchive::load(&args.output).unwrap();
        for key in [bias, ema] {
            assert_eq!(frozen.get(key).as_f32(), base.get(key).as_f32());
        }
    }

    #[test]
    fn rlvr_counts_active_updates_and_bounds_attempts() {
        let scratch = scratch_dir();
        let mut args = mini_run(&scratch.0);
        let skipped = r#"{"prompt":"1+1","answer":2,"responses":["1","3"]}"#;
        let active = r#"{"prompt":"1+1","answer":2,"responses":["1","2"]}"#;
        fs::write(&args.data[0], format!("{skipped}\n{active}\n")).unwrap();
        args.steps = 2;
        let report = run_train_rlvr(Device::flex(), args.clone()).unwrap();
        assert_eq!(report.updates, 2);
        assert_eq!(report.mean_reward, Some(0.25));
        let metrics = load_step_metrics(&scratch.0.join("log/metrics.jsonl")).unwrap();
        assert_eq!(metrics.len(), 4);
        assert_eq!(
            metrics.iter().map(|m| m.lr).collect::<Vec<_>>(),
            [0., 3e-6, 0., 3e-6 * 0.05]
        );

        fs::write(&args.data[0], skipped).unwrap();
        args.steps = 1;
        args.log_dir = Some(scratch.0.join("skipped"));
        args.output = scratch.0.join("skipped.kbin");
        let err = run_train_rlvr(Device::flex(), args.clone()).unwrap_err();
        assert_eq!(
            err,
            "insufficient active groups to complete requested updates"
        );
        assert!(!args.output.exists());
        let metrics = load_step_metrics(&scratch.0.join("skipped/metrics.jsonl")).unwrap();
        assert_eq!(metrics.len(), 17);
        assert!(
            metrics
                .iter()
                .all(|m| m.phase == "stage4-rlvr-skipped" && m.lr == 0.0)
        );

        // Even a partially completed run must leave the destination untouched.
        fs::write(
            &args.data[0],
            format!("{active}\n{}", format!("{skipped}\n").repeat(17)),
        )
        .unwrap();
        args.log_dir = None;
        args.steps = 2;
        fs::write(&args.output, b"previous").unwrap();
        let err = run_train_rlvr(Device::flex(), args.clone()).unwrap_err();
        assert_eq!(
            err,
            "insufficient active groups to complete requested updates"
        );
        assert_eq!(fs::read(&args.output).unwrap(), b"previous");
    }

    #[test]
    fn chatml_roles_escaping_and_masks() {
        let tok = BpeTokenizer::mini_ascii();
        let row = r#"{"messages":[{"role":"system","content":"a"},{"content":"Q\n\"","role":"user"},{"role":"assistant","content":"<think>b</think>\u0034"}]}"#;
        let sample = parse_sft_jsonl_line(row, &tok).unwrap();
        let supervised: Vec<_> = sample
            .target_ids
            .iter()
            .zip(sample.assistant_mask)
            .filter_map(|(&i, m)| (m > 0.0).then_some(i))
            .collect();
        assert_eq!(
            tok.decode_with_specials(&supervised, true),
            "<think>b</think>4<|end|>"
        );
        for (id, marker) in CONTROLS[..=SPECIAL_END as usize].iter().enumerate() {
            for body in ["Q", "<think>b</think>"] {
                let err = parse_sft_jsonl_line(&row.replace(body, marker), &tok).unwrap_err();
                assert!(err.contains(&format!("reserved control ID {id}")), "{err}");
            }
        }
        assert!(parse_sft_jsonl_line(&row.replace("user", "system"), &tok).is_err());
        assert!(parse_sft_jsonl_line(&format!("{row}[]"), &tok).is_err());
    }

    #[test]
    fn posttrain_arch_flags_and_repeated_data() {
        for command in ["train-koraflash", "train-sft", "train-rlvr"] {
            for preset in ["kora150m", "150m", "510m", "flagship510m"] {
                let mut flags = vec![
                    "--checkpoint",
                    "base.kbin",
                    "--output",
                    "out.kbin",
                    "--data",
                    "first.jsonl",
                    "--preset",
                    preset,
                    "--lean-v5-isoparam",
                    "--vstack",
                    "--deltanet-kda",
                    "--shared-global-kv",
                    "--zero-centered-rms",
                    "--loop-passes",
                    "2",
                    "--adaptive-loop",
                    "--adaptive-prior-beta",
                    "0.12",
                    "--adaptive-prior-tau",
                    "0.7",
                    "--adaptive-exit-threshold",
                    "0.8",
                    "--data",
                    "second.jsonl",
                ];
                if command == "train-sft" {
                    flags.extend(["--save-every", "10"]);
                }
                let flags: Vec<_> = flags.into_iter().map(String::from).collect();
                let args = parse_posttrain_args(command, &flags).unwrap();
                assert_eq!(
                    args.data,
                    [PathBuf::from("first.jsonl"), PathBuf::from("second.jsonl")]
                );
                assert_eq!(args.save_every, (command == "train-sft").then_some(10));
                let c = args.cfg;
                assert_eq!(c.context, 4096);
                assert_eq!(c.d, if preset.contains("150") { 512 } else { 768 });
                assert!(c.lean_isoparam && c.no_sembank && c.vstack && c.hybrid_deltanet);
                assert!(c.deltanet_kda && c.shared_global_kv && c.zero_centered_rms);
                assert!(c.loop_core && c.adaptive_loop);
                assert_eq!(c.loop_passes, 2);
                assert_eq!(c.adaptive_prior_beta, 0.12);
                assert_eq!(c.adaptive_prior_tau, 0.7);
                assert_eq!(c.adaptive_exit_threshold, 0.8);
            }
        }
    }

    #[test]
    fn mixed_data_resume_tracks_each_file_and_checks_content() {
        let scratch = scratch_dir();
        let paths = [scratch.0.join("one"), scratch.0.join("two")];
        fs::write(&paths[0], "1\n3").unwrap();
        fs::write(&paths[1], "\u{feff}2\n").unwrap();
        let mut data = Dataset::open(&paths).unwrap();
        let hash = data.fingerprint().unwrap();
        assert!(matches!(data.row().unwrap(), Json::Number(v) if v == "1"));
        let cursor = data.cursor(128, &hash);
        drop(data);
        let mut resumed = Dataset::open(&paths).unwrap();
        let hash = resumed.fingerprint().unwrap();
        resumed.restore(&cursor, 128, &hash).unwrap();
        for expected in ["2", "3", "1"] {
            assert!(matches!(resumed.row().unwrap(), Json::Number(v) if v == expected));
        }
        drop(resumed);
        fs::write(&paths[1], "\u{feff}9\n").unwrap();
        let mut altered = Dataset::open(&paths).unwrap();
        let hash = altered.fingerprint().unwrap();
        assert!(
            altered
                .restore(&cursor, 128, &hash)
                .unwrap_err()
                .contains("SHA-256")
        );
    }

    #[test]
    fn python_tasks_have_actionable_diagnostics() {
        for raw in [
            r#"{"answer":"def f(x): return x"}"#,
            r#"{"verify_mode":"python","answer":"1"}"#,
            r#"{"source":"python_code"}"#,
            r#"{"metadata":{"domain":"Python"}}"#,
        ] {
            assert!(python_task(&Json::parse(raw).unwrap()));
        }
        let unavailable = AutoReward(PythonSandboxReward {
            script: None,
            timeout: Duration::from_secs(5),
        });
        for verifier in [&MathReward as &dyn RewardFn, &unavailable] {
            let error = verifier.validate_gold("def f(): pass").unwrap_err();
            assert!(error.contains("stage4_rlvr_v2_math_rust.jsonl"));
            assert!(error.contains("stage4_rlvr_tools_v2.jsonl"));
            assert!(error.contains("--reward auto"));
        }
        assert!(!python_task(&Json::parse(r#"{"answer":"123"}"#).unwrap()));
    }

    #[test]
    fn rlvr_cli_accepts_resume_and_sandbox_options() {
        let flags = [
            "--checkpoint",
            "in.kbin",
            "--data",
            "data.jsonl",
            "--output",
            "out.kbin",
            "--resume",
            "--schedule-steps",
            "12",
            "--save-every",
            "3",
            "--reward",
            "python",
            "--sandbox-script",
            "grader.py",
            "--sandbox-timeout-secs",
            "2.5",
            "--no-kv-cache-rollout",
        ]
        .map(String::from);
        let args = parse_posttrain_args("train-rlvr", &flags).unwrap();
        assert!(args.resume && !args.kv_cache_rollout);
        assert_eq!(args.schedule_steps, Some(12));
        assert_eq!(args.save_every, Some(3));
        assert_eq!(args.reward_kind, RlvrRewardKind::Python);
        assert_eq!(args.sandbox_script.as_deref(), Some(Path::new("grader.py")));
        assert_eq!(args.sandbox_timeout_secs, 2.5);
    }

    #[test]
    fn python_protocol_and_auto_dispatch() {
        let scratch = scratch_dir();
        let script = scratch.0.join("mock.py");
        fs::write(
            &script,
            r#"import json, sys
row = json.load(sys.stdin)
assert row == dict(code='def f():\n    return "a"', tests=['assert f() == "a"'], entry_point="f")
print(json.dumps(dict(passed=True, reward=0.75)))
"#,
        )
        .unwrap();
        let auto = AutoReward(PythonSandboxReward {
            script: Some(script),
            timeout: Duration::from_secs(5),
        });
        let score = |text, response: &str| {
            let row = Json::parse(text).unwrap();
            let scorer = auto.prepare(RewardTask(&row)).unwrap();
            scorer(response)
        };
        assert_eq!(score(r#"{"answer":42}"#, "42").unwrap(), 1.0);
        assert_eq!(score(r#"{"answer":"NO_TOOL"}"#, "hi").unwrap(), 1.0);
        let task = r#"{"tests":["assert f() == \"a\""],"entry_point":"f"}"#;
        assert_eq!(score(task, "def f():\n    return \"a\"").unwrap(), 0.75);
        let human_eval =
            Json::parse(r#"{"test":"def check(candidate): pass","entry_point":"f"}"#).unwrap();
        assert!(
            PythonSandboxReward::tests(&human_eval)
                .unwrap()
                .contains("\\ncheck(f)")
        );
        for invalid in [
            r#"{"passed":1,"reward":1}"#,
            r#"{"passed":true,"reward":1e99}"#,
            "{}",
        ] {
            assert!(PythonSandboxReward::parse_reply(invalid.as_bytes()).is_err());
        }
    }

    #[test]
    fn invalid_cli_options_fail_before_io() {
        let run = |cmd: &str, extra: &[&str]| {
            let flags: Vec<_> = [
                "--checkpoint",
                "in.kbin",
                "--data",
                "in.jsonl",
                "--output",
                "out.kbin",
            ]
            .into_iter()
            .chain(extra.iter().copied())
            .map(String::from)
            .collect();
            run_posttrain_cli(cmd, Device::flex(), &flags).unwrap_err()
        };
        assert!(run("train-sft", &["--save-every", "0"]).contains("positive"));
        assert!(run("train-rlvr", &["--save-every", "0"]).contains("positive"));
        assert!(run("train-rlvr", &["--sandbox-timeout-secs", "NaN"]).contains("positive"));
        assert!(
            run(
                "train-rlvr",
                &[
                    "--reward",
                    "python",
                    "--sandbox-script",
                    "missing-sandbox.py"
                ]
            )
            .contains("--sandbox-script")
        );
        let invalid = run("train-koraflash", &["--export-kora2-mode", "q3"]);
        assert!(invalid.contains("unsupported KORA2 mode"));
        assert!(run("train-koraflash", &["--sampler", "invalid"]).contains("greedy or sample"));
        assert!(run("train-rlvr", &["--sampler", "sample"]).contains("unknown"));
        assert!(run("train-koraflash", &["--freeze-router"]).contains("unknown"));
        let missing = run("train-koraflash", &["--export-kora2-mode", "bf16"]);
        assert!(missing.contains("requires --export-kora2"));
        assert!(run("train-koraflash", &["--export-kora2", "out.kbin"]).contains("separate image"));
        assert!(run("train-sft", &["--export-kora2", "draft.kora2"]).contains("unknown"));
        assert!(run("train-rlvr", &["--kl-beta", "-1"]).contains("invalid Dr.GRPO"));
        assert!(run("train-rlvr", &["--clip-high", "1"]).contains("invalid Dr.GRPO"));
    }

    #[test]
    fn sft_dense_and_trunk_use_only_masked_base_ce() {
        let dev = Device::flex();
        for arch in [ArchMode::Dense, ArchMode::Trunk] {
            let cfg = KoraConfig::mini(arch);
            let model = KoraModel::new(&cfg, &dev);
            assert!(model.pointer.is_none());
            let mut layout = DocumentLayout::build(
                &[SPECIAL_BOS, 12],
                &[12, SPECIAL_END],
                1,
                2,
                cfg.bos_id,
                cfg.vocab as u32,
                &RopeTable::new(&cfg),
                &dev,
            );
            layout.valid_f = Tensor::from_data([[0.0f32, 1.0]], &dev);
            let h = Tensor::zeros([1, 2, cfg.d], &dev);
            let (loss, mix, base) =
                supervised_loss(&model, h, &[u32::MAX, SPECIAL_END], &layout, 1, 0.12);
            let expected = (cfg.vocab as f32).ln();
            for value in [loss, mix, base] {
                assert!((value.into_scalar::<f32>() - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn strict_math_rewards() {
        for (answer, gold) in [
            ("working\n#### 1,200", "1200.00"),
            (r"Final answer: $\boxed{\frac{3}{4}}$.", "75%"),
            ("<think>#### 9</think>\n#### -1.25", "work\n#### -5/4"),
            (r"\boxed{\sqrt{49}}", "7e0"),
            ("0.10", "1/10"),
            (r"- \frac{1}{2}", "-0.5"),
            ("- 0.5", "-1/2"),
            ("4", "The answer is 4 apples."),
            ("4", "Thus, the final result is $4 dollars."),
            ("1e39", "1e39"),
            ("1e39", "2e40/20"),
            ("1e-100", "1e-98%"),
            (r"\sqrt{4e100}", "2e50"),
        ] {
            assert_eq!(verify_math_answer(answer, gold), 1.0, "{answer}");
        }
        for answer in [
            "junk#### 4",
            "####\n4",
            "4...",
            "The answer is 4 apples.",
            "#### 4\n#### 4",
            r"\boxed{4} and 5",
            "4/0",
            "4.000000000000000001",
            "4 or 5",
            "4e999",
            "4e",
            "0,04",
            "<think>4",
            "NaN",
            r"\boxed{4}\boxed{4}",
        ] {
            assert_eq!(verify_math_answer(answer, "4"), 0.0, "{answer}");
        }
        assert_eq!(verify_math_answer("- -1/2", "0.5"), 0.0);
        assert_eq!(verify_math_answer("1e999", "1e999"), 0.0);
        assert_eq!(verify_math_answer("1e39", "1.0000000000000000001e39"), 0.0);
    }

    #[test]
    fn stage2_and_sft_share_shifted_assistant_targets() {
        let tok = BpeTokenizer::mini_ascii();
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full);
        let rope = RopeTable::new(&cfg);
        let pair = r#"{"system":"s","prompt":"abcd","response":"xy"}"#;
        let chat = r#"{"messages":[{"role":"system","content":"s"},{"role":"user","content":"abcd"},{"role":"assistant","content":"xy"}]}"#;
        let expected = parse_sft_jsonl_line(chat, &tok).unwrap();
        assert_eq!(parse_sft_jsonl_line(pair, &tok).unwrap(), expected);
        for line in [pair, chat] {
            let mut sample = draft_sample(&Json::parse(line).unwrap(), &tok).unwrap();
            assert_eq!(sample, expected);
            let layout = supervised_layout(&mut sample, &cfg, &rope, &dev).unwrap();
            assert_eq!(layout.ids_cpu, expected.input_ids);
            let valid = layout
                .valid_f
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert_eq!(valid, expected.assistant_mask);
            let start = valid.len() - 3;
            assert!(sample.target_ids[..start].iter().all(|&id| id == u32::MAX));
            assert_eq!(
                tok.decode_with_specials(&sample.target_ids[start..], true),
                "xy<|end|>"
            );
            assert_eq!(
                eligible_koraflash_anchors(&sample.input_ids, &sample.target_ids, &layout),
                [(0, start + 1)]
            );
        }
    }

    #[test]
    fn jsonl_bom_preserves_cursor_and_resume_checks_objectives() {
        let path = std::env::temp_dir().join(format!("kora-bom-{}.jsonl", std::process::id()));
        struct Scratch(PathBuf);
        impl Drop for Scratch {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }
        let _scratch = Scratch(path.clone());
        let line = "\u{feff}{\"prompt\":\"a\",\"response\":\"b\"}\n";
        fs::write(&path, format!("{line}{line}")).unwrap();
        let tok = BpeTokenizer::mini_ascii();
        let mut data = Dataset::open(std::slice::from_ref(&path)).unwrap();
        assert_eq!(
            conversation(&data.row().unwrap(), &tok).unwrap(),
            parse_sft_jsonl_line(line, &tok).unwrap()
        );
        assert_eq!(data.files[0].offset, line.len() as u64);
        assert!(data.row().is_err());
        data.files[0].seek(0).unwrap();
        assert!(data.row().is_ok());
        drop(data);
        let metrics = [StepMetric {
            step: 1,
            ..Default::default()
        }];
        for invalid in [
            "",
            "{\"step\":1}",
            "{\"step\":2}\n",
            "{\"step\":1}\n{\"step\":2}\n",
        ] {
            fs::write(&path, invalid).unwrap();
            assert!(validate_objectives(&path, &metrics).is_err());
        }
        fs::write(&path, "{\"step\":1}\n").unwrap();
        validate_objectives(&path, &metrics).unwrap();
    }

    #[test]
    fn partial_vstack_weights_are_rejected() {
        let dev = Device::flex();
        let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        let mut model = KoraModel::new(&cfg, &dev);
        let mut loads = KoraLoadStates::new(&cfg, &dev);
        let mut archive = crate::kbin::snapshot_pytorch_weights(&model, &loads);
        for key in [
            "weight:memory.v3.gate_m",
            "weight:pointer.v5.w_ver",
            "weight:semantic.1.v2.read_w",
            "weight:depth.4.value_anchor_logits",
        ] {
            let missing = archive.tensors.remove(key).unwrap();
            let error =
                load_pytorch_weights_strict(&archive, &mut model, &mut loads, &dev).unwrap_err();
            assert!(error.contains(key), "{error}");
            archive.tensors.insert(key.into(), missing);
        }
    }

    #[test]
    fn sft_state_preserves_entire_filename() {
        assert_eq!(
            state_path(Path::new("run.v1")),
            Path::new("run.v1.optim.kbin")
        );
        assert_ne!(
            state_path(Path::new("run.v1")),
            state_path(Path::new("run.v2"))
        );
    }

    #[test]
    fn nonfinite_gradients_abort_before_global_clipping() {
        let dev = Device::flex();
        let model = KoraModel::new(&KoraConfig::mini(ArchMode::Full), &dev);
        let p = model.pointer.as_ref().unwrap();
        let mut grads = GradientsParams::new();
        let loss = Tensor::from_data([1.0f32], &dev);
        grads.register(p.confidence.id, Tensor::<1>::from_data([0.0f32], &dev));
        grads.register(p.self_bias_1.id, Tensor::<1>::from_data([0.0f32], &dev));
        assert!(
            check_finite_and_clip_grads(&model, &mut grads, loss.clone(), GradClip::Global)
                .is_err()
        );
        grads.register(p.confidence.id, Tensor::<1>::from_data([3.0f32], &dev));
        grads.register(p.self_bias_1.id, Tensor::<1>::from_data([f32::NAN], &dev));
        assert!(
            check_finite_and_clip_grads(&model, &mut grads, loss.clone(), GradClip::Global)
                .is_err()
        );
        grads.register(p.self_bias_1.id, Tensor::<1>::from_data([4.0f32], &dev));
        assert!(
            check_finite_and_clip_grads(
                &model,
                &mut grads,
                Tensor::from_data([f32::INFINITY], &dev),
                GradClip::Global
            )
            .is_err()
        );
        check_finite_and_clip_grads(&model, &mut grads, loss, GradClip::Global).unwrap();
        for (id, want) in [(p.confidence.id, 0.6), (p.self_bias_1.id, 0.8)] {
            let value = grads.get::<1>(id).unwrap().into_scalar::<f32>();
            assert!((value - want).abs() < 1e-6);
        }
    }

    #[test]
    fn filtered_policy_support_and_differentiable_full_kl() {
        let dev = Device::flex().autodiff();
        let mut online = [1.0 / 18.0; 9];
        online[3] += 0.05;
        online[5] += 0.15;
        online[6] += 0.30;
        filter_response_probs(&mut online).unwrap();
        for (i, &p) in online.iter().enumerate() {
            assert_eq!(p > 0.0, matches!(i, 1 | 5..=8));
        }
        let gate = Tensor::<2>::zeros([1, 1], &dev).require_grad();
        let ptr = crate::posttrain::with_vocab_copy_mass(
            crate::copy::CopyDocOutput {
                pre_gate: gate.clone(),
                target_mass: Tensor::zeros([1, 1], &dev),
                enabled: Tensor::ones([1, 1], &dev),
                guard_weight: Tensor::zeros([1], &dev),
            },
            Tensor::from_data([[3, 6, 5, 6]], &dev),
            Tensor::from_data([[[0.1f32, 0.2, 0.3, 0.4]]], &dev),
            9,
        );
        let valid = Tensor::ones([1, 1], &dev);
        let law = |ptr| {
            filtered_policy_chunk(
                Tensor::zeros([1, 1, 1], &dev),
                Tensor::zeros([9, 1], &dev),
                Tensor::from_data([[8]], &dev),
                ptr,
                valid.clone(),
            )
        };
        let (chosen, current) = law(Some(ptr));
        let (_, reference) = law(None);
        assert!((chosen.into_scalar::<f32>() - online[8].ln()).abs() < 1e-6);
        let replay = current
            .clone()
            .exp()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (&p, q) in replay.iter().zip(online) {
            assert!((p - q).abs() < 1e-6);
        }
        let kl = full_policy_kl(current, reference, valid).sum();
        let expected = online
            .into_iter()
            .filter(|&p| p > 0.0)
            .map(|p| p * (5.0 * p).ln())
            .sum::<f32>();
        assert!((kl.clone().into_scalar::<f32>() - expected).abs() < 1e-6);
        let grad = gate.grad(&kl.backward()).unwrap().into_scalar::<f32>();
        assert!(grad.is_finite() && grad > 0.0);
    }

    #[test]
    fn singleton_replay_matches_full_group_gradients() {
        let dev = Device::flex().autodiff();
        dev.seed(4829);
        let cfg = KoraConfig::mini(ArchMode::Full);
        let model = KoraModel::new(&cfg, &dev);
        let mut reference = model.clone().freeze();
        reference.pointer.as_mut().unwrap().gate.bias =
            Some(Param::from_tensor(Tensor::from_data([-1.4f32], &dev)).freeze());
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let prompt = [
            SPECIAL_BOS,
            SPECIAL_USER,
            12,
            14,
            12,
            SPECIAL_END,
            SPECIAL_ASSISTANT,
        ];
        let group = [
            Rollout {
                ids: vec![14, 12, SPECIAL_END],
                reward: 1.0,
                behavior: vec![],
                routes: None,
            },
            Rollout {
                ids: vec![15, SPECIAL_END],
                reward: 0.0,
                behavior: vec![],
                routes: None,
            },
            Rollout {
                ids: vec![SPECIAL_EOS],
                reward: 0.0,
                behavior: vec![],
                routes: None,
            },
        ];
        let grpo = DrGrpoConfig {
            max_completion_tokens: 8,
            kl_beta: 0.12,
            ..Default::default()
        };
        let rewards = group.each_ref().map(|r| r.reward);
        let (advantages, _, active) = drgrpo_filter_active_groups(&rewards, group.len());
        let backward = |rollouts: &[Rollout], adv: &[f32]| {
            let replay = Replay::new(&prompt, rollouts, &cfg, &rope, &dev);
            let scores = replay.score(&model, Some(&reference), &loads, 2, true);
            let metrics = drgrpo_policy_loss_global(
                scores.current,
                scores.reference.unwrap(),
                None,
                Tensor::from_data(TensorData::new(adv.to_vec(), [adv.len()]), &dev),
                replay.mask,
                active,
                scores.full_kl,
                &grpo,
            );
            assert!(metrics.kl_div.into_scalar::<f32>() > 0.0);
            let loss = metrics.loss.clone().into_scalar::<f32>();
            (
                loss,
                GradientsParams::from_grads(metrics.loss.backward(), &model),
            )
        };
        let (full_loss, batched) = backward(&group, &advantages);
        let mut micro = None;
        let mut loss = 0.0;
        for (rollout, adv) in group.iter().zip(advantages) {
            let (part, grads) = backward(std::slice::from_ref(rollout), &[adv]);
            loss += part;
            accumulate_grads(&model, &mut micro, grads, 1.0);
        }
        assert!((full_loss - loss).abs() < 1e-6);
        struct Compare {
            batched: GradientsParams,
            micro: GradientsParams,
            max_error: f32,
        }
        impl ModuleVisitor for Compare {
            fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
                let full = self.batched.get::<D>(p.id);
                let part = self.micro.get::<D>(p.id);
                assert_eq!(full.is_some(), part.is_some());
                if let (Some(a), Some(b)) = (full, part) {
                    for diff in (a - b).into_data().try_to_vec::<f32>().unwrap() {
                        assert!(diff.is_finite());
                        self.max_error = self.max_error.max(diff.abs());
                    }
                }
            }
        }
        assert!(batched.len() > 10);
        let mut compare = Compare {
            batched,
            micro: micro.unwrap(),
            max_error: 0.0,
        };
        model.visit(&mut compare);
        println!(
            "Maximum absolute replay gradient difference: {:.3e}",
            compare.max_error
        );
        assert!(compare.max_error < 1e-6);
    }

    #[test]
    fn online_route_trace_matches_trunk_and_rejects_rank_swaps() {
        let dev = Device::flex();
        let prompt = [
            SPECIAL_BOS,
            SPECIAL_USER,
            12,
            SPECIAL_END,
            SPECIAL_ASSISTANT,
        ];
        for vstack in [false, true] {
            let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(vstack);
            let model = KoraModel::new(&cfg, &dev);
            let mut loads = KoraLoadStates::new(&cfg, &dev);
            loads.moe[0].bias = Tensor::from_data([0.0f32, 10.0, 20.0, 0.0], &dev);
            let rope = RopeTable::new(&cfg);
            let mut group = [Rollout {
                ids: vec![14, 12],
                behavior: vec![0.0, 0.0],
                routes: None,
                reward: 1.0,
            }];
            let replay = Replay::new(&prompt, &group, &cfg, &rope, &dev);
            let inputs = token_tensor(&replay.x, 1, &dev);
            let reference = model
                .forward_features(
                    inputs.clone(),
                    &replay.layout,
                    &loads,
                    None,
                    0.0,
                    false,
                    false,
                )
                .0;
            let (h, routes) = online_features(&model, inputs, &replay.layout, &loads);
            assert_eq!(h.into_data(), reference.into_data());
            let routes = routes.unwrap();
            assert_eq!(routes.dims(), [prompt.len() + 1, 2 * loads.moe.len()]);
            let first = routes.clone().slice([0..1, 0..2]);
            assert_eq!(first.into_data().try_to_vec::<i32>().unwrap(), [2, 1]);
            let scores = replay.score(&model, None, &loads, 2, false);
            group[0].behavior = scores
                .current
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            group[0].routes = Some(routes.clone());
            replay.checked_behavior(&group, &scores).unwrap();
            // Same log probabilities and histogram, swapped ranks at prompt BOS.
            group[0].routes =
                Some(routes.slice_assign([0..1, 0..2], Tensor::from_data([[1, 2]], &dev)));
            let err = replay.checked_behavior(&group, &scores).unwrap_err();
            assert!(err.contains("2 MoE expert IDs changed"), "{err}");
        }
    }

    #[test]
    fn fp32_replay_matches_live_copy_mixture() {
        let dev = Device::flex();
        dev.seed(4829);
        let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
        let model = KoraModel::new(&cfg, &dev);
        let reference = KoraModel::new(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let prompt = [
            SPECIAL_BOS,
            SPECIAL_USER,
            12,
            14,
            12,
            14,
            12,
            SPECIAL_END,
            SPECIAL_ASSISTANT,
        ];
        let mut group = [
            Rollout {
                ids: vec![14, 12],
                behavior: vec![0.0; 2],
                routes: None,
                reward: 1.0,
            },
            Rollout {
                ids: vec![22],
                behavior: vec![0.0],
                routes: None,
                reward: 0.0,
            },
        ];
        let replay = Replay::new(&prompt, &group, &cfg, &rope, &dev);
        let current = replay.score(&model, None, &loads, 2, false);
        let exact = replay.score(&model, Some(&reference), &loads, 1, true);
        let divergence = exact
            .full_kl
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(divergence[3], 0.0);
        let chosen = exact.current.into_data().try_to_vec::<f32>().unwrap();
        let scores = current
            .current
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(
            replay.mask.clone().into_data().try_to_vec::<f32>().unwrap(),
            [1.0, 1.0, 1.0, 0.0]
        );
        assert_eq!(scores[3], 0.0);
        for (i, response) in group.iter_mut().enumerate() {
            let mut ids = prompt.to_vec();
            for (j, &token) in response.ids.iter().enumerate() {
                let (mut p, _) =
                    KoraGenerator::next_token_probs(&model, &loads, &cfg, &rope, &ids, false, &dev);
                filter_response_probs(&mut p).unwrap();
                let (mut q, _) = KoraGenerator::next_token_probs(
                    &reference, &loads, &cfg, &rope, &ids, false, &dev,
                );
                filter_response_probs(&mut q).unwrap();
                let kl = p
                    .iter()
                    .zip(q)
                    .filter(|(p, _)| **p > 0.0)
                    .map(|(&p, q)| p * (p / q).ln())
                    .sum::<f32>();
                assert!((divergence[2 * i + j] - kl).abs() < 1e-5);
                let logp = p[token as usize].ln();
                assert!((chosen[2 * i + j] - logp).abs() < 1e-4);
                response.behavior[j] = logp;
                assert!((scores[2 * i + j] - logp).abs() < 1e-4);
                ids.push(token);
            }
            ids.pop();
            let layout = DocumentLayout::build(
                &ids,
                &ids,
                1,
                ids.len(),
                cfg.bos_id,
                cfg.vocab as u32,
                &rope,
                &dev,
            );
            response.routes =
                online_features(&model, token_tensor(&ids, 1, &dev), &layout, &loads).1;
        }
        let (old, error) = replay.checked_behavior(&group, &current).unwrap();
        assert!(error < 1e-4);
        assert_eq!(old.dims(), [2, 2]);
        group[0].behavior[1] += 0.01;
        let err = replay.checked_behavior(&group, &current).unwrap_err();
        assert!(err.contains("replay mismatch"));
    }

    #[test]
    fn online_features_and_replay_match_hybrid_loop2_and_loop3() {
        let dev = Device::flex();
        for (passes, adaptive) in [(2usize, false), (3, false), (2, true), (3, true)] {
            dev.seed(4829);
            let cfg = KoraConfig::mini(ArchMode::Full)
                .with_vstack(true)
                .with_hybrid_deltanet(true)
                .with_loop_passes(passes)
                .with_adaptive_loop(adaptive);
            let model = KoraModel::new(&cfg, &dev);
            let loads = KoraLoadStates::new(&cfg, &dev);
            let rope = RopeTable::new(&cfg);
            let prompt = [
                SPECIAL_BOS,
                SPECIAL_USER,
                12,
                14,
                12,
                14,
                SPECIAL_END,
                SPECIAL_ASSISTANT,
            ];
            let mut group = [Rollout {
                ids: vec![14, 12],
                behavior: vec![0.0, 0.0],
                routes: None,
                reward: 1.0,
            }];
            let replay = Replay::new(&prompt, &group, &cfg, &rope, &dev);
            let inputs = token_tensor(&replay.x, 1, &dev);
            let reference = model
                .forward_features(
                    inputs.clone(),
                    &replay.layout,
                    &loads,
                    None,
                    0.0,
                    false,
                    false,
                )
                .0;
            let (h, routes) = online_features(&model, inputs, &replay.layout, &loads);
            assert_eq!(
                h.into_data(),
                reference.into_data(),
                "online_features must match forward_features bit-for-bit at loop_passes={passes}"
            );
            let routes = routes.unwrap();
            // Mini layers=5 -> loop_start=1, loop_end=4 -> layers 2,3 are MoE in loop core.
            let loop_moe = (cfg.layers / 4..(cfg.layers - cfg.layers / 4))
                .filter(|&i| model.layers[i].experts.is_some())
                .count();
            let expected_cols = cfg.top_k * (loads.moe.len() + (passes - 1) * loop_moe);
            assert_eq!(routes.dims(), [prompt.len() + 1, expected_cols]);

            let scores = replay.score(&model, None, &loads, 2, false);
            group[0].behavior = scores
                .current
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            group[0].routes = Some(routes.clone());
            replay.checked_behavior(&group, &scores).unwrap();

            // Mutate a route strictly inside the repeated pass columns and verify rejection.
            let last_col = expected_cols - 1;
            let orig = routes
                .clone()
                .slice([0..1, last_col..expected_cols])
                .into_scalar::<i32>();
            let flipped = (orig + 1) % (cfg.experts as i32);
            group[0].routes = Some(routes.slice_assign(
                [0..1, last_col..expected_cols],
                Tensor::from_data([[flipped]], &dev),
            ));
            let err = replay.checked_behavior(&group, &scores).unwrap_err();
            assert!(
                err.contains("1 MoE expert IDs changed"),
                "must detect pass-{passes} route flip, got: {err}"
            );
        }

        // Verify v4.5 KDA + SharedGlobalKV + ZeroCenteredRMS + Loop2 online_features parity
        // and Optim510M::scale_deltanet_gate_lr parameter coverage.
        dev.seed(4829);
        let v45_cfg = KoraConfig::mini(ArchMode::Full)
            .with_vstack(true)
            .with_deltanet_kda(true)
            .with_shared_global_kv(true)
            .with_zero_centered_rms(true)
            .with_loop_passes(2);
        let v45_model = KoraModel::new(&v45_cfg, &dev);
        let v45_loads = KoraLoadStates::new(&v45_cfg, &dev);
        let rope = RopeTable::new(&v45_cfg);
        let prompt = [
            SPECIAL_BOS,
            SPECIAL_USER,
            12,
            14,
            12,
            14,
            SPECIAL_END,
            SPECIAL_ASSISTANT,
        ];
        let group = [Rollout {
            ids: vec![14, 12],
            behavior: vec![0.0, 0.0],
            routes: None,
            reward: 1.0,
        }];
        let replay = Replay::new(&prompt, &group, &v45_cfg, &rope, &dev);
        let inputs = token_tensor(&replay.x, 1, &dev);
        let reference = v45_model
            .forward_features(
                inputs.clone(),
                &replay.layout,
                &v45_loads,
                None,
                0.0,
                false,
                false,
            )
            .0;
        let (h, routes) = online_features(&v45_model, inputs, &replay.layout, &v45_loads);
        assert_eq!(h.into_data(), reference.into_data());
        assert!(routes.is_some());

        let mut sched = KoraSchedule::new(4, v45_cfg.context, false);
        sched.adam_peak = 3e-6;
        let mut opt = Optim510M::new_posttrain(&v45_model, &v45_cfg, sched, 0.01, &dev);
        // Mini L=5 has 3 DeltaNet layers (0, 1, 2); each KDA layer has 4 gate params (down, up, bias, beta) = 12.
        assert_eq!(opt.scale_deltanet_gate_lr(0.25), 12);
    }

    #[test]
    fn lean_a_cached_rollouts_match_full_replay_and_expert_order() {
        let dev = Device::flex();
        dev.seed(4829);
        let cfg = KoraConfig::mini(ArchMode::Full)
            .with_vstack(true)
            .with_deltanet_kda(true)
            .with_shared_global_kv(true)
            .with_zero_centered_rms(true)
            .with_loop_passes(2)
            .with_lean_isoparam(true);
        cfg.validate();
        let model = KoraModel::new(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let rope = RopeTable::new(&cfg);
        let tok = BpeTokenizer::mini_ascii();
        let row = Json::parse(r#"{"prompt":"abab","answer":"1"}"#).unwrap();
        let ids = prompt(&row, &tok).unwrap();
        let mut args = PosttrainArgs::new(cfg, "", "", "");
        args.group_size = 2;
        args.grpo.max_completion_tokens = 4;
        let sample = |args: &PosttrainArgs| {
            RolloutSource {
                tok: &tok,
                args,
                loads: &loads,
                rope: &rope,
                dev: &dev,
                reward: &MathReward,
            }
            .collect(&row, &ids, &model, &mut Sampler::new(args.seed))
            .unwrap()
        };
        assert!(args.kv_cache_rollout);
        let cached = sample(&args);
        assert!(cached.iter().any(|r| r.ids.len() > 1));
        args.kv_cache_rollout = false;
        let full = sample(&args);
        for (rollout, expected) in cached.iter().zip(full) {
            assert_eq!(rollout.ids, expected.ids);
            assert_eq!(
                rollout.routes.clone().unwrap().into_data(),
                expected.routes.unwrap().into_data()
            );
            let one = std::slice::from_ref(rollout);
            let replay = Replay::new(&ids, one, &args.cfg, &rope, &dev);
            let scores = replay.score(&model, None, &loads, 2, false);
            let (_, error) = replay.checked_behavior(one, &scores).unwrap();
            assert!(error < 1e-4);
        }
    }

    #[test]
    fn rlvr_periodic_checkpoint_resumes_identically_after_skips() {
        let scratch = scratch_dir();
        let mut args = mini_run(&scratch.0);
        args.steps = 2;
        args.group_size = 2;
        args.grpo.max_completion_tokens = 3;
        args.lr = Some(0.0002);
        let rows = concat!(
            r#"{"prompt":"x","answer":"skip","responses":["a","b"]}"#,
            "\n",
            r#"{"prompt":"y","answer":"live"}"#,
            "\n",
            r#"{"prompt":"z","answer":"last"}"#,
            "\n",
        );
        fs::write(&args.data[0], rows).unwrap();
        let run = |args, interrupt| {
            let flip = std::cell::Cell::new(false);
            run_train_rlvr_with_reward(Device::flex(), args, &|_: &str, gold: &str| {
                if gold == "skip" {
                    0.0
                } else if interrupt && gold == "last" {
                    f32::NAN
                } else if flip.replace(!flip.get()) {
                    1.0
                } else {
                    0.0
                }
            })
        };
        let mut uninterrupted = args.clone();
        uninterrupted.output = scratch.0.join("full.kbin");
        uninterrupted.log_dir = None;
        let expected = run(uninterrupted.clone(), false).unwrap();
        args.save_every = Some(1);
        assert!(
            run(args.clone(), true)
                .unwrap_err()
                .contains("non-finite reward")
        );
        let saved = KbinArchive::load(&args.output).unwrap();
        assert_eq!(saved.get("meta:completed").as_i32(), [1]);
        assert!(saved.tensors.contains_key("reference:weight:emb.weight"));
        assert!(saved.tensors.keys().any(|key| key.starts_with("opt:")));
        args.checkpoint = args.output.clone();
        args.resume = true;
        args.steps = 1;
        fs::write(&args.data[0], rows.replace('x', "q")).unwrap();
        assert!(run(args.clone(), false).unwrap_err().contains("SHA-256"));
        fs::write(&args.data[0], rows).unwrap();
        let resumed = run(args.clone(), false).unwrap();
        assert_eq!(resumed.last_loss, expected.last_loss);
        let actual = KbinArchive::load(&args.output).unwrap();
        let expected = KbinArchive::load(&uninterrupted.output).unwrap();
        assert_eq!(actual.tensors.len(), expected.tensors.len());
        for (key, tensor) in expected.tensors {
            let got = actual.get(&key);
            assert_eq!(got.shape, tensor.shape, "{key}");
            match tensor.payload {
                crate::kbin::KbinPayload::F32(v) => assert_eq!(got.as_f32(), v, "{key}"),
                crate::kbin::KbinPayload::I32(v) => assert_eq!(got.as_i32(), v, "{key}"),
            }
        }
        let metrics = load_step_metrics(&scratch.0.join("log/metrics.jsonl")).unwrap();
        assert_eq!(metrics.len(), 3);
        assert_eq!(metrics[0].phase, "stage4-rlvr-skipped");
        assert_eq!(metrics[2].step, 3);
    }

    #[test]
    fn rlvr_tool_call_and_auto_reward_run_drgrpo_step() {
        let dev = Device::flex();
        let dir = scratch_dir();
        let mut cfg = KoraConfig::mini(ArchMode::Full);
        cfg.context = 192;
        let model = KoraModel::new(&cfg, &dev);
        let loads = KoraLoadStates::new(&cfg, &dev);
        let base = dir.0.join("base.kbin");
        let out = dir.0.join("rlvr_tools.kbin");
        let data = dir.0.join("tools_rlvr.jsonl");
        save_pytorch_weights(&model, &loads, &base).unwrap();
        fs::write(
            &data,
            concat!(
                r#"{"kind":"tool_call","prompt":"sum 2 3","answer":"[{\"name\":\"add\",\"arguments\":{\"a\":2,\"b\":3}}]","responses":["<tool_call>[{\"name\":\"add\",\"arguments\":{\"a\":2,\"b\":3}}]</tool_call>","wrong"]}"#,
                "\n",
                r#"{"kind":"tool_call","prompt":"hi","answer":"NO_TOOL","responses":["hello there","<tool_call>[{\"name\":\"add\",\"arguments\":{}}]</tool_call>"]}"#,
                "\n",
            ),
        )
        .unwrap();
        let mut args = PosttrainArgs::new(cfg, &base, &data, &out);
        args.steps = 2;
        args.group_size = 2;
        args.grpo.max_completion_tokens = 96;
        args.reward_kind = RlvrRewardKind::Auto;
        let rep = run_train_rlvr(dev, args).unwrap();
        assert_eq!(rep.updates, 2);
        let mean_r = rep.mean_reward.expect("expected mean_reward");
        assert!(mean_r > 0.0 && mean_r <= 1.0);
        assert!(out.is_file());
    }

    #[test]
    fn posttrain_cli_cpu_smoke() {
        run_posttrain_cli_cpu_smoke();
    }
}
