//! Pure-Rust native ROCm/HIP training and evaluation loop for Kora v5.0 Lean-A.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::config::{KoraArch, KoraConfig};
use crate::corpus::{
    BatchData, CorpusV2Cursor, ShardedCorpusV2, Val510mDoc, evaluate_val_510m, load_val_510m,
    synthetic_batch,
};
use crate::dynlib::{BackendPreference, GpuBackend, discover_gpu_paths};
use crate::hip::{HipRuntime, HipStream};
use crate::hiprtc::HiprtcCompiler;
use crate::kbin::KbinFile;
use crate::model::{KoraHipModel, ModelRuntimeConfig};
use crate::optim::{KoraSchedule, Optim510MConfig, Optim510MHip, ScheduleKind};
use crate::rocblas::RocblasRuntime;

#[derive(Clone, Debug)]
pub struct TrainArgs {
    pub backend: BackendPreference,
    pub preset: String,
    pub batch: usize,
    pub seq: usize,
    pub accum: usize,
    pub steps: usize,
    pub stop_at_step: Option<usize>,
    pub warmup: usize,
    pub ce_chunk: usize,
    pub peak_lr: Option<f64>,
    pub seed: u64,
    pub loop_passes: usize,
    pub adaptive_loop: bool,
    pub use_bf16: bool,
    pub use_hip_graph: bool,
    pub grad_ckpt: bool,
    pub polar_express: bool,
    pub corpus_manifest: Option<PathBuf>,
    pub val_510m_dir: Option<PathBuf>,
    pub load_ckpt: Option<PathBuf>,
    pub save_ckpt: Option<PathBuf>,
    pub resume: bool,
    pub log_every: usize,
    pub eval_every: usize,
    pub save_every: usize,
}

impl Default for TrainArgs {
    fn default() -> Self {
        Self {
            backend: BackendPreference::from_env(),
            preset: "kora150m".to_string(),
            batch: 2,
            seq: 4096,
            accum: 4,
            steps: 20,
            stop_at_step: None,
            warmup: 5,
            ce_chunk: 512,
            peak_lr: None,
            seed: 4829,
            loop_passes: 2,
            adaptive_loop: false,
            use_bf16: true,
            use_hip_graph: true,
            grad_ckpt: false,
            polar_express: true,
            corpus_manifest: None,
            val_510m_dir: None,
            load_ckpt: None,
            save_ckpt: None,
            resume: false,
            log_every: 1,
            eval_every: 0,
            save_every: 0,
        }
    }
}

pub fn build_v50_config(args: &TrainArgs) -> Result<KoraConfig, String> {
    let base = match args.preset.as_str() {
        "mini" => KoraConfig::mini(KoraArch::Full),
        "arena25m" => KoraConfig::arena_25m(KoraArch::Full, args.seq),
        "kora150m" => KoraConfig::kora_150m(KoraArch::Full, args.seq),
        "flagship510m" | "510m" => KoraConfig::flagship_510m(KoraArch::Full, args.seq),
        other => {
            return Err(format!(
                "unknown preset '{other}' (expected: mini | arena25m | kora150m | flagship510m)"
            ));
        }
    };
    let mut cfg = base
        .with_vstack(true)
        .with_deltanet_kda(true)
        .with_shared_global_kv(true)
        .with_zero_centered_rms(true)
        .with_lean_v5_isoparam(true)
        .with_loop_passes(args.loop_passes);
    if args.adaptive_loop {
        cfg = cfg.with_adaptive_loop(true);
    }
    cfg.validate()?;
    Ok(cfg)
}

fn pad_batch_to_runtime(row: &BatchData, target_batch: usize, bos: u32) -> BatchData {
    if row.batch == target_batch {
        return row.clone();
    }
    let seq = row.seq;
    let total = target_batch * seq;
    let mut x = vec![bos; total];
    let mut y = vec![bos; total];
    let mut doc_id = vec![0i32; total];
    let mut rel_pos = vec![0i32; total];
    let mut valid = vec![0.0f32; total];
    let n = row.batch * seq;
    x[..n].copy_from_slice(&row.x);
    y[..n].copy_from_slice(&row.y);
    doc_id[..n].copy_from_slice(&row.doc_id);
    rel_pos[..n].copy_from_slice(&row.rel_pos);
    valid[..n].copy_from_slice(&row.valid);
    BatchData {
        x,
        y,
        doc_id,
        rel_pos,
        valid,
        batch: target_batch,
        seq,
    }
}

fn eval_val_510m_on_model(
    model: &mut KoraHipModel,
    docs: &[Val510mDoc],
    stream: &HipStream,
) -> Result<(f64, f64, [f64; 4]), String> {
    let bos = model.config().bos_id;
    let rt_batch = model.runtime_config().batch;
    let seq = model.runtime_config().seq;
    let report = evaluate_val_510m(docs, bos, seq, |row| {
        let padded = pad_batch_to_runtime(row, rt_batch, bos);
        let m = model.eval_forward_batch(&padded, stream)?;
        Ok(m.mix_nll * (m.valid_tokens as f64))
    })?;
    Ok((report.mix_bpb, report.ood_wiki_bpb, report.bpb))
}

fn save_checkpoint(model: &KoraHipModel, path: &Path, stream: &HipStream) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    let kbin = model.save_kbin(stream)?;
    kbin.save(path)?;
    Ok(())
}

fn best_checkpoint_path(path: &Path) -> PathBuf {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    path.with_file_name(format!("{stem}_best.kbin"))
}

fn optim_checkpoint_path(path: &Path) -> PathBuf {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    path.with_file_name(format!("{stem}_optim.kbin"))
}

fn resume_meta_path(path: &Path) -> PathBuf {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    path.with_file_name(format!("{stem}_resume.json"))
}

fn atomic_write_text(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    let mut tmp_os = path.as_os_str().to_owned();
    tmp_os.push(format!(".{}.tmp", std::process::id()));
    let tmp = PathBuf::from(tmp_os);
    {
        let mut f =
            std::fs::File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        f.write_all(content.as_bytes())
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync {}: {e}", tmp.display()))?;
    }
    std::fs::rename(&tmp, path)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), path.display()))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn save_resumable_checkpoint(
    model: &KoraHipModel,
    optim: &Optim510MHip,
    corpus: Option<&ShardedCorpusV2>,
    step: usize,
    best_val_mix: f64,
    args: &TrainArgs,
    model_path: &Path,
    stream: &HipStream,
) -> Result<(), String> {
    // Strict crash-safe order: weights -> optimizer state -> resume manifest commit marker.
    save_checkpoint(model, model_path, stream)?;
    let opt_path = optim_checkpoint_path(model_path);
    let opt_kbin = optim.save_state_kbin(stream)?;
    opt_kbin.save(&opt_path)?;
    let cursor_json = match corpus {
        Some(c) => c.cursor().to_json(),
        None => "null".to_string(),
    };
    let rng_state = model.rng_state(stream)?;
    let meta = format!(
        "{{\n  \"schema\": \"kora-hip-resume-v1\",\n  \"completed_step\": {step},\n  \"best_val_mix_bits\": {},\n  \"rng_state\": {rng_state},\n  \"preset\": \"{}\",\n  \"batch\": {},\n  \"seq\": {},\n  \"accum\": {},\n  \"seed\": {},\n  \"loop_passes\": {},\n  \"adaptive_loop\": {}\n}}\n",
        best_val_mix.to_bits(),
        args.preset,
        args.batch,
        args.seq,
        args.accum,
        args.seed,
        args.loop_passes,
        args.adaptive_loop,
    );
    let cursor_path = resume_meta_path(model_path).with_extension("cursor.json");
    if corpus.is_some() {
        atomic_write_text(&cursor_path, &cursor_json)?;
    }
    atomic_write_text(&resume_meta_path(model_path), &meta)?;
    Ok(())
}

struct ResumeMeta {
    completed_step: usize,
    best_val_mix: f64,
    rng_state: u64,
    preset: String,
    batch: usize,
    seq: usize,
    accum: usize,
    loop_passes: usize,
    adaptive_loop: bool,
}

fn parse_resume_meta(path: &Path) -> Result<ResumeMeta, String> {
    let text =
        std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let get_raw = |key: &str| -> Result<String, String> {
        let needle = format!("\"{key}\":");
        let start = text
            .find(&needle)
            .ok_or_else(|| format!("missing key '{key}' in {}", path.display()))?
            + needle.len();
        let rest = text[start..].trim_start();
        if let Some(quoted) = rest.strip_prefix('"') {
            let end = quoted
                .find('"')
                .ok_or_else(|| format!("unterminated string for '{key}'"))?;
            Ok(quoted[..end].to_string())
        } else {
            let end = rest.find([',', '}', '\n', '\r']).unwrap_or(rest.len());
            Ok(rest[..end].trim().to_string())
        }
    };
    let schema = get_raw("schema")?;
    if schema != "kora-hip-resume-v1" {
        return Err(format!("unsupported resume schema '{schema}'"));
    }
    let best_bits: u64 = get_raw("best_val_mix_bits")?
        .parse()
        .map_err(|e| format!("best_val_mix_bits: {e}"))?;
    Ok(ResumeMeta {
        completed_step: get_raw("completed_step")?
            .parse()
            .map_err(|e| format!("completed_step: {e}"))?,
        best_val_mix: f64::from_bits(best_bits),
        rng_state: get_raw("rng_state")?
            .parse()
            .map_err(|e| format!("rng_state: {e}"))?,
        preset: get_raw("preset")?,
        batch: get_raw("batch")?
            .parse()
            .map_err(|e| format!("batch: {e}"))?,
        seq: get_raw("seq")?.parse().map_err(|e| format!("seq: {e}"))?,
        accum: get_raw("accum")?
            .parse()
            .map_err(|e| format!("accum: {e}"))?,
        loop_passes: get_raw("loop_passes")?
            .parse()
            .map_err(|e| format!("loop_passes: {e}"))?,
        adaptive_loop: get_raw("adaptive_loop")?
            .parse()
            .map_err(|e| format!("adaptive_loop: {e}"))?,
    })
}

pub fn run_train(args: &TrainArgs) -> Result<(), String> {
    let cfg = build_v50_config(args)?;
    let (stored, active) = cfg.param_census();
    let paths = discover_gpu_paths(args.backend)?;
    let hip = HipRuntime::load_for_backend(&paths.hip_lib, paths.backend)?;
    let info = hip.query_device(0)?;
    let arch = info.arch_string();
    let backend_tag = match paths.backend {
        GpuBackend::Hip => "HIP/ROCm",
        GpuBackend::Cuda => "CUDA/cuBLAS",
    };
    let stream = hip.create_stream()?;
    let hiprtc = HiprtcCompiler::load_for_backend(&paths.hiprtc_lib, paths.backend)?;
    let rocblas = RocblasRuntime::load_for_backend(&paths.rocblas_lib, paths.backend)?;
    let blas = Arc::new(rocblas.create_handle()?);
    blas.set_stream(&stream)?;

    let rt = ModelRuntimeConfig {
        batch: args.batch,
        seq: args.seq,
        ce_chunk: args.ce_chunk,
        use_bf16: args.use_bf16,
        use_hip_graph: args.use_hip_graph,
        grad_ckpt: args.grad_ckpt,
    };

    println!(
        "=== kora-rs-hip Train ({backend_tag}) | preset={} | stored={} active={} | B={}xT={}xA={} ({} tok/step) ===",
        args.preset,
        stored,
        active,
        args.batch,
        args.seq,
        args.accum,
        args.batch * args.seq * args.accum
    );
    println!(
        "    device={} ({}) | dtype={} | graph={} | grad_ckpt={} | ce_chunk={} | loop_passes={} | adaptive={}",
        info.name,
        arch,
        if args.use_bf16 { "BF16" } else { "FP32" },
        args.use_hip_graph,
        args.grad_ckpt,
        args.ce_chunk,
        cfg.loop_passes,
        cfg.adaptive_loop,
    );

    let t_init = Instant::now();
    let mut model = KoraHipModel::new(
        cfg.clone(),
        rt,
        Arc::clone(&hip),
        &hiprtc,
        Arc::clone(&blas),
        &stream,
        &arch,
        args.seed,
    )?;

    if let Some(ckpt_path) = &args.load_ckpt {
        let kbin = KbinFile::load(ckpt_path)?;
        model.load_kbin(&kbin, &stream)?;
        println!("    loaded checkpoint: {}", ckpt_path.display());
    }

    let mut opt_cfg = Optim510MConfig::default_for_config(&cfg);
    if let Some(lr) = args.peak_lr {
        opt_cfg.peak_lr = lr;
    }
    opt_cfg.polar_express = args.polar_express;
    let schedule = KoraSchedule::new(
        ScheduleKind::Wsd,
        args.steps,
        args.warmup.min(args.steps),
        opt_cfg.peak_lr,
        0.045,
    )
    .with_batch_tokens(args.batch * args.seq * args.accum);

    let mut optim = Optim510MHip::new(
        &cfg,
        opt_cfg.clone(),
        model.param_entries(),
        model.moe_bias_entries(),
        Arc::clone(&hip),
        &hiprtc,
        Arc::clone(model.core_kernels()),
        Arc::clone(model.moe_ce_optim_kernels()),
        Arc::clone(&blas),
        &stream,
        &arch,
    )?;

    let (free_b, total_b) = hip.mem_info()?;
    let used_gib = (total_b.saturating_sub(free_b)) as f64 / (1024.0 * 1024.0 * 1024.0);
    let total_gib = total_b as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "    initialized in {:.2}s | model_arenas={:.2} GiB | optim_arena={:.2} GiB | GPU_used={:.2}/{:.2} GiB",
        t_init.elapsed().as_secs_f64(),
        model.total_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        optim.state_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        used_gib,
        total_gib,
    );

    let mut corpus = match &args.corpus_manifest {
        Some(path) => {
            let c = ShardedCorpusV2::open(path, cfg.vocab, cfg.bos_id)?.with_seed(args.seed);
            println!(
                "    CorpusV2 opened: {} ({:.2}M tokens, {:.3} B/tok)",
                c.name(),
                c.total_corpus_tokens() as f64 / 1e6,
                c.bytes_per_token()
            );
            Some(c)
        }
        None => None,
    };

    let val_docs = match &args.val_510m_dir {
        Some(dir) => {
            let docs = load_val_510m(dir, cfg.bos_id, args.seq)?;
            println!(
                "    val_510m loaded: {} docs from {}",
                docs.len(),
                dir.display()
            );
            Some(docs)
        }
        None => None,
    };

    let mut start_step = 1usize;
    let mut best_val_mix = f64::INFINITY;

    if args.resume
        && let Some(save_path) = &args.save_ckpt
    {
        let meta_path = resume_meta_path(save_path);
        if meta_path.is_file() {
            let meta = parse_resume_meta(&meta_path)?;
            if meta.preset != args.preset
                || meta.batch != args.batch
                || meta.seq != args.seq
                || meta.accum != args.accum
                || meta.loop_passes != args.loop_passes
                || meta.adaptive_loop != args.adaptive_loop
            {
                return Err(format!(
                    "resume config mismatch in {}: saved preset={} B={} T={} A={} loop={} adaptive={}",
                    meta_path.display(),
                    meta.preset,
                    meta.batch,
                    meta.seq,
                    meta.accum,
                    meta.loop_passes,
                    meta.adaptive_loop
                ));
            }
            let model_kbin = KbinFile::load(save_path)?;
            model.load_kbin(&model_kbin, &stream)?;
            model.set_rng_state(meta.rng_state, &stream)?;
            let opt_path = optim_checkpoint_path(save_path);
            let opt_kbin = KbinFile::load(&opt_path)?;
            let opt_step = optim.load_state_kbin(&opt_kbin, &stream)?;
            if opt_step != meta.completed_step {
                return Err(format!(
                    "resume step mismatch: meta={} vs optim={opt_step}",
                    meta.completed_step
                ));
            }
            if let Some(c) = corpus.as_mut() {
                let cursor_path = meta_path.with_extension("cursor.json");
                let cursor_text = std::fs::read_to_string(&cursor_path)
                    .map_err(|e| format!("read {}: {e}", cursor_path.display()))?;
                let cursor = CorpusV2Cursor::from_json(&cursor_text)?;
                c.restore_cursor(cursor)?;
            }
            best_val_mix = meta.best_val_mix;
            start_step = meta.completed_step + 1;
            println!(
                "    [RESUME] restored step {} (best_val_mix={:.4}) from {}",
                meta.completed_step,
                best_val_mix,
                save_path.display()
            );
            let _ = std::io::stdout().flush();
        }
    }

    if start_step == 1
        && let Some(docs) = &val_docs
    {
        let t_eval = Instant::now();
        let (mix, wiki, bpb) = eval_val_510m_on_model(&mut model, docs, &stream)?;
        best_val_mix = mix;
        println!(
            "    [EVAL step 0] val_510m mix_bpb={mix:.4} wiki={wiki:.4} (en={:.4} cosmo={:.4} code={:.4}) in {:.2}s",
            bpb[0],
            bpb[1],
            bpb[2],
            t_eval.elapsed().as_secs_f64()
        );
        let _ = std::io::stdout().flush();
    }

    let mut steady_tokens: u64 = 0;
    let mut steady_secs: f64 = 0.0;
    let mut steady_data_ms: f64 = 0.0;
    let mut steady_fwdbwd_ms: f64 = 0.0;
    let mut steady_optim_ms: f64 = 0.0;
    let mut peak_tps: f64 = 0.0;
    let end_step = args.stop_at_step.map_or(args.steps, |s| s.min(args.steps));
    let warmup_bench_steps = start_step
        + if end_step.saturating_sub(start_step) >= 4 {
            1
        } else {
            0
        };

    let mut micro_batches: Vec<BatchData> = Vec::with_capacity(args.accum);

    for step in start_step..=end_step {
        let t_step = Instant::now();
        let progress = (step.saturating_sub(1) as f64) / (args.steps.max(1) as f64);

        // 1. Prepare accumulation window batches on CPU
        let t_data = Instant::now();
        micro_batches.clear();
        let mut total_valid: u64 = 0;
        for a in 0..args.accum {
            let b = match &mut corpus {
                Some(c) => c.next_batch(args.batch, args.seq, progress)?,
                None => synthetic_batch(
                    args.batch,
                    args.seq,
                    cfg.vocab,
                    cfg.bos_id,
                    args.seed
                        .wrapping_add((step as u64).wrapping_mul(997))
                        .wrapping_add(a as u64),
                ),
            };
            total_valid += b.valid.iter().map(|&v| v as u64).sum::<u64>();
            micro_batches.push(b);
        }
        let data_ms = t_data.elapsed().as_secs_f64() * 1000.0;
        let inv_total_valid = 1.0f32 / (total_valid.max(1) as f32);

        // 2. Zero grads + Forward/Backward accumulation (4-segment hipGraph, single sync per window!)
        let t_fb = Instant::now();
        model.zero_grads(&stream)?;
        let mut sum_mix = 0.0f64;
        let mut sum_base = 0.0f64;
        let mut sum_depth = 0.0f64;
        let mut seen_valid: u64 = 0;
        let metrics_list =
            model.forward_backward_microbatches(&micro_batches, inv_total_valid, &stream)?;
        for m in metrics_list {
            let w = m.valid_tokens as f64;
            sum_mix += m.mix_nll * w;
            sum_base += m.base_nll * w;
            sum_depth += m.expected_depth * w;
            seen_valid += m.valid_tokens;
        }
        let fwdbwd_ms = t_fb.elapsed().as_secs_f64() * 1000.0;

        // 3. GPU-resident Optim510M step (0 host syncs inside step)
        let t_opt = Instant::now();
        let lr = schedule.lr_at(step);
        let wd_mult = schedule.wd_mult_at(step);
        let taper = schedule.control_taper_at(step);
        let bias_rate = schedule.bias_rate_at(step);
        optim.step_with_bias_rate(step, lr, wd_mult, taper, bias_rate, &stream)?;
        stream.synchronize()?;
        let optim_ms = t_opt.elapsed().as_secs_f64() * 1000.0;

        let step_secs = t_step.elapsed().as_secs_f64();
        let step_tokens = (args.batch * args.seq * args.accum) as u64;
        let tps = (step_tokens as f64) / step_secs.max(1e-9);
        if step > warmup_bench_steps {
            steady_tokens += step_tokens;
            steady_secs += step_secs;
            steady_data_ms += data_ms;
            steady_fwdbwd_ms += fwdbwd_ms;
            steady_optim_ms += optim_ms;
            if tps > peak_tps {
                peak_tps = tps;
            }
        }

        let denom = seen_valid.max(1) as f64;
        let mix_nll = sum_mix / denom;
        let base_nll = sum_base / denom;
        let depth = sum_depth / denom;
        if !mix_nll.is_finite() {
            return Err(format!("non-finite loss at step {step}: mix_nll={mix_nll}"));
        }

        if args.log_every > 0 && (step % args.log_every == 0 || step == 1 || step == end_step) {
            println!(
                "step {:4}/{} | mix_nll={:.4} base_nll={:.4} depth={:.2} | lr={:.2e} | {:7.0} tok/s | data={:4.1}ms fb={:5.1}ms opt={:4.1}ms",
                step, args.steps, mix_nll, base_nll, depth, lr, tps, data_ms, fwdbwd_ms, optim_ms,
            );
            let _ = std::io::stdout().flush();
        }

        if args.eval_every > 0
            && step % args.eval_every == 0
            && let Some(docs) = &val_docs
        {
            let t_eval = Instant::now();
            let (mix, wiki, bpb) = eval_val_510m_on_model(&mut model, docs, &stream)?;
            println!(
                "    [EVAL step {step}] val_510m mix_bpb={mix:.4} wiki={wiki:.4} (en={:.4} cosmo={:.4} code={:.4}) in {:.2}s",
                bpb[0],
                bpb[1],
                bpb[2],
                t_eval.elapsed().as_secs_f64()
            );
            if mix < best_val_mix {
                best_val_mix = mix;
                if let Some(path) = &args.save_ckpt {
                    let best_path = best_checkpoint_path(path);
                    save_checkpoint(&model, &best_path, &stream)?;
                    println!(
                        "    [BEST step {step}] mix_bpb={mix:.4} -> {}",
                        best_path.display()
                    );
                }
            }
            let _ = std::io::stdout().flush();
        }

        if args.save_every > 0
            && step % args.save_every == 0
            && let Some(path) = &args.save_ckpt
        {
            save_resumable_checkpoint(
                &model,
                &optim,
                corpus.as_ref(),
                step,
                best_val_mix,
                args,
                path,
                &stream,
            )?;
            println!(
                "    [CKPT step {step}] saved {} (+ optim + resume)",
                path.display()
            );
            let _ = std::io::stdout().flush();
        }
    }

    if let Some(docs) = &val_docs
        && start_step <= end_step
        && (args.eval_every == 0 || !end_step.is_multiple_of(args.eval_every))
    {
        let t_eval = Instant::now();
        let (mix, wiki, bpb) = eval_val_510m_on_model(&mut model, docs, &stream)?;
        println!(
            "    [EVAL final] val_510m mix_bpb={mix:.4} wiki={wiki:.4} (en={:.4} cosmo={:.4} code={:.4}) in {:.2}s",
            bpb[0],
            bpb[1],
            bpb[2],
            t_eval.elapsed().as_secs_f64()
        );
        if mix < best_val_mix
            && let Some(path) = &args.save_ckpt
        {
            best_val_mix = mix;
            let best_path = best_checkpoint_path(path);
            save_checkpoint(&model, &best_path, &stream)?;
            println!(
                "    [BEST final] mix_bpb={mix:.4} -> {}",
                best_path.display()
            );
        }
        let _ = std::io::stdout().flush();
    }

    if start_step <= end_step
        && let Some(path) = &args.save_ckpt
    {
        save_resumable_checkpoint(
            &model,
            &optim,
            corpus.as_ref(),
            end_step,
            best_val_mix,
            args,
            path,
            &stream,
        )?;
        println!(
            "    [CKPT final] saved {} (+ optim + resume)",
            path.display()
        );
        let _ = std::io::stdout().flush();
    }

    let (free_end, total_end) = hip.mem_info()?;
    let used_end_gib = (total_end.saturating_sub(free_end)) as f64 / (1024.0 * 1024.0 * 1024.0);
    if steady_secs > 0.0 {
        let steady_tps = (steady_tokens as f64) / steady_secs;
        let tot_ms = (steady_data_ms + steady_fwdbwd_ms + steady_optim_ms).max(1e-9);
        println!(
            "=== SUMMARY | steady={steady_tps:.0} tok/s | peak={peak_tps:.0} tok/s | data={:.1}% fb={:.1}% optim={:.1}% | GPU_used={used_end_gib:.2} GiB ===",
            100.0 * steady_data_ms / tot_ms,
            100.0 * steady_fwdbwd_ms / tot_ms,
            100.0 * steady_optim_ms / tot_ms,
        );
    }
    Ok(())
}

pub fn run_profile(args: &TrainArgs) -> Result<(), String> {
    let cfg = build_v50_config(args)?;
    let paths = discover_gpu_paths(args.backend)?;
    let hip = HipRuntime::load_for_backend(&paths.hip_lib, paths.backend)?;
    let info = hip.query_device(0)?;
    let arch = info.arch_string();
    let stream = hip.create_stream()?;
    let hiprtc = HiprtcCompiler::load_for_backend(&paths.hiprtc_lib, paths.backend)?;
    let rocblas = RocblasRuntime::load_for_backend(&paths.rocblas_lib, paths.backend)?;
    let blas = Arc::new(rocblas.create_handle()?);
    blas.set_stream(&stream)?;

    let rt = ModelRuntimeConfig {
        batch: args.batch,
        seq: args.seq,
        ce_chunk: args.ce_chunk,
        use_bf16: args.use_bf16,
        use_hip_graph: false,
        grad_ckpt: args.grad_ckpt,
    };
    let mut model = KoraHipModel::new(
        cfg.clone(),
        rt,
        Arc::clone(&hip),
        &hiprtc,
        Arc::clone(&blas),
        &stream,
        &arch,
        args.seed,
    )?;
    let batch = match &args.corpus_manifest {
        Some(path) => {
            let mut c = ShardedCorpusV2::open(path, cfg.vocab, cfg.bos_id)?.with_seed(args.seed);
            c.next_batch(args.batch, args.seq, 0.0)?
        }
        None => synthetic_batch(args.batch, args.seq, cfg.vocab, cfg.bos_id, args.seed),
    };
    let report = model.profile_microbatch(&batch, &stream)?;
    println!(
        "=== kora-rs-hip Op Profile ({} B={}xT={}) ===\n{report}",
        args.preset, args.batch, args.seq
    );
    Ok(())
}
