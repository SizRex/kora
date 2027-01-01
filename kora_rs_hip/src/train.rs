//! Pure-Rust native CUDA/HIP training and evaluation loop for Kora v5.0 Lean-A.

use crate::param_spec::StepMetrics;
use crate::sft::{self, SftArgs, SftData};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::config::{KoraArch, KoraConfig};
use crate::corpus::{
    BatchData, CorpusV2Cursor, ShardedCorpusV2, Val510mDoc, evaluate_val_510m_packed,
    load_val_510m, synthetic_batch,
};
use crate::dynlib::{BackendPreference, GpuBackend, discover_gpu_paths};
use crate::hip::HipRuntime;
use crate::hiprtc::HiprtcCompiler;
use crate::kbin::{KbinFile, sha256_file};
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
    pub warmup: Option<usize>,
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
    pub resume_if_exists: bool,
    pub save_every_mins: f64,
    pub metrics_jsonl: Option<PathBuf>,
    pub verify_shards_sha256: bool,
    pub adaptive_prior_beta: f32,
    pub adaptive_prior_tau: f32,
    pub adaptive_exit_threshold: f32,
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
            warmup: None,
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
            resume_if_exists: false,
            save_every_mins: 0.,
            metrics_jsonl: None,
            verify_shards_sha256: false,
            adaptive_prior_beta: 0.05,
            adaptive_prior_tau: 1.,
            adaptive_exit_threshold: 0.5,
            log_every: 1,
            eval_every: 0,
            save_every: 0,
        }
    }
}

pub fn build_v50_config(args: &TrainArgs) -> Result<KoraConfig, String> {
    args.validate()?;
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
    if args.seq > base.context {
        return Err(format!(
            "--seq exceeds {} context ({})",
            args.preset, base.context
        ));
    }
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
    cfg.adaptive_prior_beta = args.adaptive_prior_beta;
    cfg.adaptive_prior_tau = args.adaptive_prior_tau;
    cfg.adaptive_exit_threshold = args.adaptive_exit_threshold;
    cfg.validate()?;
    Ok(cfg)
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

impl TrainArgs {
    pub fn validate(&self) -> Result<(), String> {
        for (flag, value) in [
            ("steps", self.steps),
            ("batch", self.batch),
            ("seq", self.seq),
            ("accum", self.accum),
            ("ce-chunk", self.ce_chunk),
            ("loop-passes", self.loop_passes),
        ] {
            if value == 0 {
                return Err(format!("--{flag} must be positive"));
            }
        }
        if self.steps > i32::MAX as usize
            || self
                .batch
                .checked_mul(self.seq)
                .filter(|&n| n <= i32::MAX as usize)
                .and_then(|n| n.checked_mul(self.accum))
                .and_then(|n| n.checked_mul(self.steps))
                .is_none()
        {
            return Err("training step or token count overflow".into());
        }
        if self.resume && self.resume_if_exists {
            return Err("select only one resume mode".into());
        }
        if (self.resume || self.resume_if_exists) && self.save_ckpt.is_none() {
            return Err("resume requires --save-ckpt".into());
        }
        if self.peak_lr.is_some_and(|lr| !lr.is_finite() || lr < 0.)
            || !self.save_every_mins.is_finite()
            || self.save_every_mins < 0.
        {
            return Err("invalid --lr or --save-every-mins".into());
        }
        if self.verify_shards_sha256 && self.corpus_manifest.is_none() {
            return Err("--verify-shards-sha256 requires --corpus-v2".into());
        }
        if let Some(base) = &self.save_ckpt
            && (base.file_name().is_none()
                || base.is_dir()
                || self.metrics_path().as_ref() == Some(base))
        {
            return Err("invalid or conflicting --save-ckpt path".into());
        }
        Ok(())
    }

    fn metrics_path(&self) -> Option<PathBuf> {
        self.metrics_jsonl.clone().or_else(|| {
            self.save_ckpt
                .as_ref()
                .map(|p| p.with_file_name("metrics.jsonl"))
        })
    }
    fn tokens(&self, step: usize) -> u64 {
        (self.batch * self.seq * self.accum * step) as u64
    }
}

fn io_err(e: io::Error) -> String {
    e.to_string()
}

fn sync_dir(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    File::open(if path.as_os_str().is_empty() {
        Path::new(".")
    } else {
        path
    })
    .and_then(|d| d.sync_all())
    .map_err(io_err)?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

fn atomic_write(
    path: &Path,
    write: impl FnOnce(&mut File) -> io::Result<()>,
) -> Result<(), String> {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".{}.tmp", std::process::id()));
    let tmp = PathBuf::from(name);
    let mut f = File::create_new(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    let result = write(&mut f).and_then(|_| f.sync_all());
    drop(f);
    if let Err(e) = result.and_then(|_| fs::rename(&tmp, path)) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("publish {}: {e}", path.display()));
    }
    sync_dir(path.parent().unwrap_or(Path::new(".")))
}

fn quote(s: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => {
                out.push('\\');
                out.push(c);
            }
            '\0'..='\x1f' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

// Checkpoint metadata uses a flat object with ASCII keys. Keep the original
// scalar lexemes so 64-bit RNG states and bit patterns never pass through f64.
pub(crate) fn flat_json(text: &str) -> Result<BTreeMap<&str, &str>, String> {
    let mut rest = text
        .trim()
        .strip_prefix('{')
        .and_then(|v| v.strip_suffix('}'))
        .ok_or("invalid metadata object")?
        .trim();
    let mut map = BTreeMap::new();
    loop {
        let (key, tail) = rest
            .strip_prefix('"')
            .and_then(|v| v.split_once('"'))
            .ok_or("invalid metadata key")?;
        rest = tail
            .trim_start()
            .strip_prefix(':')
            .ok_or("missing colon")?
            .trim_start();
        let end = if let Some(value) = rest.strip_prefix('"') {
            let mut escaped = false;
            value
                .bytes()
                .position(|b| {
                    if escaped {
                        escaped = false;
                        false
                    } else {
                        escaped = b == b'\\';
                        b == b'"'
                    }
                })
                .ok_or("unterminated string")?
                + 2
        } else {
            rest.find(',').unwrap_or(rest.len())
        };
        let raw = rest[..end].trim();
        if raw.is_empty() || map.insert(key, raw).is_some() {
            return Err(format!("invalid or duplicate key {key}"));
        }
        rest = rest[end..].trim_start();
        if rest.is_empty() {
            return Ok(map);
        }
        rest = rest.strip_prefix(',').ok_or("missing comma")?.trim_start();
    }
}

type Fields = BTreeMap<&'static str, String>;

fn invariants(a: &TrainArgs, sft: bool, warmup: usize, lr: f64) -> Fields {
    let arch = format!(
        "v5-lean-a;passes={};adaptive={};beta={};tau={};exit={}",
        a.loop_passes,
        a.adaptive_loop,
        a.adaptive_prior_beta,
        a.adaptive_prior_tau,
        a.adaptive_exit_threshold
    );
    Fields::from([
        ("preset", quote(&a.preset)),
        ("arch_flags", quote(&arch)),
        (
            "is_synthetic",
            (a.corpus_manifest.is_none() && !sft).to_string(),
        ),
        ("is_sft", sft.to_string()),
        (
            "corpus_v2_path",
            a.corpus_manifest
                .as_ref()
                .map_or_else(|| "null".to_owned(), |p| quote(&p.to_string_lossy())),
        ),
        ("seed", a.seed.to_string()),
        ("steps", a.steps.to_string()),
        ("warmup", warmup.to_string()),
        ("peak_lr", lr.to_string()),
        ("batch", a.batch.to_string()),
        ("seq", a.seq.to_string()),
        ("accum", a.accum.to_string()),
        ("ce_chunk", a.ce_chunk.to_string()),
        ("bf16", a.use_bf16.to_string()),
        ("grad_ckpt", a.grad_ckpt.to_string()),
        ("polar_express", a.polar_express.to_string()),
        ("loop_passes", a.loop_passes.to_string()),
        ("adaptive_loop", a.adaptive_loop.to_string()),
    ])
}

struct Resume {
    step: usize,
    best: f64,
    rng: u64,
    skips: u64,
    model: PathBuf,
    optim: PathBuf,
    cursor: Option<String>,
    manifest: String,
}

fn read_text(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_checkpoint(path: &Path, legacy: bool) -> Result<Resume, String> {
    let (meta, model, optim, cursor) = if legacy {
        let meta = resume_meta_path(path);
        let cursor = meta.with_extension("cursor.json");
        (meta, path.to_owned(), optim_checkpoint_path(path), cursor)
    } else {
        (
            path.join("manifest.json"),
            path.join("model.kbin"),
            path.join("optim.kbin"),
            path.join("cursor.json"),
        )
    };
    let manifest = read_text(&meta)?;
    let fields = flat_json(&manifest)?;
    let get = |key: &str| {
        fields
            .get(key)
            .copied()
            .ok_or_else(|| format!("missing field {key}"))
    };
    let number = |key: &str| get(key)?.parse::<u64>().map_err(|e| format!("{key}: {e}"));
    let step = usize::try_from(number("completed_step")?).map_err(|_| "invalid step")?;
    if step == 0 {
        return Err("zero checkpoint step".into());
    }
    let has_cursor = cursor.try_exists().map_err(io_err)?;
    if legacy {
        if get("schema")? != "\"kora-hip-resume-v1\"" || !model.is_file() || !optim.is_file() {
            return Err("incomplete legacy checkpoint".into());
        }
    } else {
        if number("version")? != 2
            || path.file_name() != Some(std::ffi::OsStr::new(&format!("step_{step:09}")))
        {
            return Err("checkpoint version or step mismatch".into());
        }
        let synthetic = get("is_synthetic")?
            .parse::<bool>()
            .map_err(|_| "invalid is_synthetic")?;
        if synthetic == has_cursor || (!has_cursor && get("cursor_sha256")? != "null") {
            return Err("cursor presence mismatch".into());
        }
        for (file, key) in [
            (&model, "model_sha256"),
            (&optim, "optim_sha256"),
            (&cursor, "cursor_sha256"),
        ] {
            if file == &cursor && !has_cursor {
                continue;
            }
            if get(key)? != quote(&sha256_file(file)?) {
                return Err(format!("SHA-256 mismatch for {}", file.display()));
            }
        }
    }
    let best = f64::from_bits(number(if legacy {
        "best_val_mix_bits"
    } else {
        "best_mix_bpb_bits"
    })?);
    let rng = number(if legacy { "rng_state" } else { "gpu_rng" })?;
    let skips = if fields.contains_key("nonfinite_skips") {
        number("nonfinite_skips")?
    } else {
        0
    };
    Ok(Resume {
        step,
        best,
        rng,
        skips,
        model,
        optim,
        cursor: has_cursor.then(|| read_text(&cursor)).transpose()?,
        manifest,
    })
}

fn generation_number(name: &str) -> Option<usize> {
    let n = name.strip_prefix("step_")?.parse().ok()?;
    (name == format!("step_{n:09}")).then_some(n)
}

fn generations(root: &Path) -> Result<Vec<usize>, String> {
    let mut steps = Vec::new();
    for entry in fs::read_dir(root).map_err(io_err)? {
        let entry = entry.map_err(io_err)?;
        if entry.file_type().map_err(io_err)?.is_dir()
            && let Some(n) = generation_number(&entry.file_name().to_string_lossy())
        {
            steps.push(n);
        }
    }
    steps.sort_unstable_by(|a, b| b.cmp(a));
    Ok(steps)
}

fn find_resume(a: &TrainArgs, expected: &Fields) -> Result<Option<Resume>, String> {
    if !a.resume && !a.resume_if_exists {
        return Ok(None);
    }
    let base = a.save_ckpt.as_ref().ok_or("resume requires --save-ckpt")?;
    let root = base.with_file_name("checkpoints");
    let legacy = !root.try_exists().map_err(io_err)?;
    let mut found = None;
    if legacy {
        if resume_meta_path(base).try_exists().map_err(io_err)? {
            match read_checkpoint(base, true) {
                Ok(r) => {
                    eprintln!(
                        "[RESUME] legacy v1 lacks hashes, horizon and precision/policy metadata; checking available fields"
                    );
                    found = Some(r);
                }
                Err(e) => eprintln!("[RESUME] legacy checkpoint unavailable: {e}"),
            }
        }
    } else {
        let latest = read_text(&root.join("LATEST"))
            .ok()
            .and_then(|s| generation_number(s.trim()));
        let mut steps = generations(&root)?;
        if let Some(n) = latest
            && steps.contains(&n)
        {
            steps.retain(|&s| s != n);
            steps.insert(0, n);
        }
        for n in steps {
            match read_checkpoint(&root.join(format!("step_{n:09}")), false) {
                Ok(r) => {
                    if Some(n) != latest {
                        eprintln!(
                            "[RECOVERY] LATEST missing or corrupt; recovered SHA-256 verified generation step_{n:09}"
                        );
                    }
                    found = Some(r);
                    break;
                }
                Err(e) => eprintln!("[RESUME] rejecting step_{n:09}: {e}"),
            }
        }
    }
    let Some(r) = found else {
        if a.resume {
            return Err(format!(
                "--resume: no valid checkpoint for {}",
                base.display()
            ));
        }
        eprintln!("[RESUME] no valid checkpoint; starting at step 1");
        return Ok(None);
    };
    let saved = flat_json(&r.manifest)?;
    if r.step > a.steps
        || (legacy && expected["is_sft"] == "true")
        || r.cursor.is_some() != (expected["is_synthetic"] == "false")
    {
        return Err("resume horizon or data mode mismatch".into());
    }
    for (&key, value) in expected {
        if matches!(key, "corpus_v2_path" | "ce_chunk" | "grad_ckpt") {
            continue;
        }
        if matches!(key, "batch" | "accum") {
            continue;
        }
        if legacy
            && !matches!(
                key,
                "preset" | "batch" | "seq" | "accum" | "seed" | "loop_passes" | "adaptive_loop"
            )
            && !saved.contains_key(key)
        {
            continue;
        }
        if saved.get(key).copied() != Some(value.as_str()) {
            return Err(format!("resume config mismatch: {key}"));
        }
    }
    let parse_usize = |map: &BTreeMap<&str, &str>, k: &str| {
        map.get(k)
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
    };
    let expected_eff = expected["batch"]
        .parse::<usize>()
        .ok()
        .zip(expected["accum"].parse::<usize>().ok())
        .and_then(|(b, ac)| b.checked_mul(ac))
        .ok_or_else(|| "resume config mismatch: effective_batch".to_string())?;
    let saved_eff = parse_usize(&saved, "batch")
        .zip(parse_usize(&saved, "accum"))
        .and_then(|(b, ac)| b.checked_mul(ac));
    if saved_eff != Some(expected_eff) {
        return Err("resume config mismatch: effective_batch".into());
    }
    Ok(Some(r))
}

fn remove_generation(dir: &Path) -> Result<(), String> {
    // Only delete checkpoint files, never unrelated user files or subdirectories.
    for name in ["manifest.json", "cursor.json", "optim.kbin", "model.kbin"] {
        if let Err(e) = fs::remove_file(dir.join(name))
            && e.kind() != io::ErrorKind::NotFound
        {
            return Err(e.to_string());
        }
    }
    fs::remove_dir(dir).map_err(io_err)
}

fn prune(root: &Path, current: usize) -> Result<(), String> {
    let steps = generations(root)?;
    if steps.len() <= 2 {
        return Ok(());
    }
    let mut previous = false;
    for n in steps {
        if n >= current {
            continue;
        }
        let dir = root.join(format!("step_{n:09}"));
        if !previous {
            if read_checkpoint(&dir, false).is_ok() {
                previous = true;
            }
        } else if dir.join("manifest.json").is_file() {
            remove_generation(&dir)?;
        }
    }
    Ok(())
}

fn publish(
    base: &Path,
    step: usize,
    mut fields: Fields,
    cursor: Option<&str>,
    write_model: impl FnOnce(&Path) -> Result<String, String>,
    write_optim: impl FnOnce(&Path) -> Result<String, String>,
) -> Result<(), String> {
    let root = base.with_file_name("checkpoints");
    fs::create_dir_all(&root).map_err(io_err)?;
    sync_dir(root.parent().unwrap_or(Path::new(".")))?;
    let name = format!("step_{step:09}");
    let dir = root.join(&name);
    let stage = root.join(format!(".{name}.{}.tmp", std::process::id()));
    fs::create_dir(&stage).map_err(io_err)?;
    let displaced = root.join(format!(".{name}.{}.old", std::process::id()));
    let mut replaced = false;
    let result = (|| -> Result<(), String> {
        fields.insert("version", "2".into());
        fields.insert("completed_step", step.to_string());
        fields.insert(
            "model_sha256",
            quote(&write_model(&stage.join("model.kbin"))?),
        );
        fields.insert(
            "optim_sha256",
            quote(&write_optim(&stage.join("optim.kbin"))?),
        );
        let hash = if let Some(text) = cursor {
            let path = stage.join("cursor.json");
            atomic_write(&path, |f| f.write_all(text.as_bytes()))?;
            quote(&sha256_file(&path)?)
        } else {
            "null".into()
        };
        fields.insert("cursor_sha256", hash);
        let body = fields
            .into_iter()
            .map(|(k, v)| format!("  \"{k}\": {v}"))
            .collect::<Vec<_>>()
            .join(",\n");
        atomic_write(&stage.join("manifest.json"), |f| {
            writeln!(f, "{{\n{body}\n}}")
        })?;
        sync_dir(&stage)?;
        if dir.try_exists().map_err(io_err)? {
            // A crash can leave a complete but uncommitted directory ahead of LATEST.
            let ahead = read_text(&root.join("LATEST"))
                .ok()
                .and_then(|s| generation_number(s.trim()))
                .is_some_and(|latest| latest < step);
            if !fs::symlink_metadata(&dir)
                .map_err(io_err)?
                .file_type()
                .is_dir()
                || (!ahead && read_checkpoint(&dir, false).is_ok())
            {
                return Err(format!(
                    "refusing to overwrite existing generation {}",
                    dir.display()
                ));
            }
            // A recovered run can reach the same number as a damaged generation.
            fs::rename(&dir, &displaced).map_err(io_err)?;
            replaced = true;
        }
        fs::rename(&stage, &dir).map_err(io_err)?;
        sync_dir(&root)?;
        atomic_write(&root.join("LATEST"), |f| writeln!(f, "{name}"))?;
        atomic_write(base, |f| {
            io::copy(&mut File::open(dir.join("model.kbin"))?, f).map(|_| ())
        })?;
        if replaced && let Err(e) = remove_generation(&displaced) {
            eprintln!("[CKPT] displaced generation cleanup warning: {e}");
        }
        if let Err(e) = prune(&root, step) {
            eprintln!("[CKPT] retention warning: {e}");
        }
        Ok(())
    })();
    if result.is_err() && stage.is_dir() {
        let _ = remove_generation(&stage);
    }
    result
}

fn number(x: f64) -> String {
    if x.is_finite() {
        x.to_string()
    } else {
        "null".into()
    }
}

#[derive(Default)]
struct LogEvent {
    step: usize,
    metrics: StepMetrics,
    lr: f64,
    anchor: f32,
    tok_s: f64,
    eta: f64,
    skips: u64,
}

impl LogEvent {
    fn emit(
        &self,
        kind: &str,
        file: &mut Option<File>,
        a: &TrainArgs,
        model: &KoraHipModel,
        optim: &Optim510MHip,
        val: &str,
    ) -> Result<(), String> {
        let Some(f) = file else {
            return Ok(());
        };
        let (gini, starved, _) = model.read_moe_router_stats()?;
        let fires = optim.read_zclip_fires()?;
        let m = self.metrics;
        let loss = |x| {
            if m.valid_tokens == 0 {
                "null".to_owned()
            } else {
                number(x)
            }
        };
        let line = format!(
            concat!(
                "{{\"event\":\"{}\",\"step\":{},\"tokens\":{},\"valid_tokens\":{},\"mix_nll\":{},\"base_nll\":{},",
                "\"z_loss\":{},\"ouro_kl\":{},\"lr\":{},\"base_anchor\":{},\"tok_s\":{},\"eta_s\":{},",
                "\"zclip_fires\":{:?},\"moe_gini\":{},\"moe_starved\":{},\"nonfinite_skips\":{},{}}}\n"
            ),
            kind,
            self.step,
            a.tokens(self.step),
            m.valid_tokens,
            loss(m.mix_nll),
            loss(m.base_nll),
            loss(m.z_loss),
            loss(m.ouro_kl as f64),
            number(self.lr),
            number(self.anchor as f64),
            number(self.tok_s),
            number(self.eta),
            fires,
            number(gini as f64),
            starved,
            self.skips,
            val
        );
        f.write_all(line.as_bytes())
            .and_then(|_| f.flush())
            .map_err(io_err)
    }
}

fn evaluate(
    model: &mut KoraHipModel,
    docs: Option<&[Val510mDoc]>,
    heldout: Option<&sft::KsftDataset>,
    step: usize,
) -> Result<(f64, String), String> {
    let t = Instant::now();
    if let Some(data) = heldout {
        let nll = sft::evaluate(model, data)?;
        println!(
            "[EVAL step {step}] assistant_nll={nll:.5} in {:.2}s",
            t.elapsed().as_secs_f64()
        );
        return Ok((
            nll,
            format!("\"val_510m\":null,\"val_assistant_nll\":{nll}"),
        ));
    }
    let rt = *model.runtime_config();
    // The packed evaluator constructs domain batches directly, including masked tail rows.
    let r = evaluate_val_510m_packed(
        docs.ok_or("no validation data")?,
        model.config().bos_id,
        rt.seq,
        rt.batch,
        |b| model.eval_packed_batch_nll(b).map(|(sum, _)| sum),
    )?;
    let [en, cosmo, code, wiki] = r.bpb;
    let mix = r.mix_bpb;
    println!(
        "[EVAL step {step}] val_510m mix_bpb={mix:.4} wiki={wiki:.4} en={en:.4} cosmo={cosmo:.4} code={code:.4} in {:.2}s",
        t.elapsed().as_secs_f64()
    );
    Ok((
        mix,
        format!(
            "\"val_510m\":{{\"mix_bpb\":{mix},\"en\":{en},\"cosmo\":{cosmo},\"code\":{code},\"wiki\":{wiki}}}"
        ),
    ))
}

fn weighted_metrics(items: &[StepMetrics]) -> StepMetrics {
    let valid_tokens = items.iter().map(|m| m.valid_tokens).sum::<u64>();
    let mean = |field: fn(&StepMetrics) -> f64| {
        items
            .iter()
            .map(|m| field(m) * m.valid_tokens as f64)
            .sum::<f64>()
            / valid_tokens.max(1) as f64
    };
    StepMetrics {
        mix_nll: mean(|m| m.mix_nll),
        base_nll: mean(|m| m.base_nll),
        z_loss: mean(|m| m.z_loss),
        expected_depth: mean(|m| m.expected_depth),
        ouro_kl: mean(|m| m.ouro_kl as f64) as f32,
        valid_tokens,
    }
}

pub fn run_train(args: &TrainArgs) -> Result<(), String> {
    run_training(args, None)
}

pub(crate) fn run_training(args: &TrainArgs, sft_args: Option<&SftArgs>) -> Result<(), String> {
    let is_sft = sft_args.is_some();
    let mut cfg = build_v50_config(args)?;
    if is_sft {
        cfg.base_anchor = 0.01;
        cfg.dropout = 0.;
        cfg.pointer_dropout = 0.;
    }
    let mut opt_cfg = Optim510MConfig::default_for_config(&cfg);
    opt_cfg.set_use_graph(args.use_hip_graph);
    opt_cfg.peak_lr = args
        .peak_lr
        .unwrap_or(if is_sft { 2e-5 } else { opt_cfg.peak_lr });
    opt_cfg.polar_express = args.polar_express;
    let warmup = args
        .warmup
        .unwrap_or_else(|| {
            if is_sft {
                ((args.steps as f64 * 0.05).round() as usize).max(1)
            } else {
                KoraSchedule::default_warmup(args.steps)
            }
        })
        .min(args.steps);
    let schedule = KoraSchedule::new(
        if is_sft {
            ScheduleKind::Cosine
        } else {
            ScheduleKind::Wsd
        },
        args.steps,
        warmup,
        opt_cfg.peak_lr,
        if is_sft { 0.10 } else { 0.020 },
    )
    .with_batch_tokens(args.tokens(1) as usize);
    let fields = invariants(args, is_sft, warmup, opt_cfg.peak_lr);
    let resume = find_resume(args, &fields)?;
    let mut corpus = args
        .corpus_manifest
        .as_ref()
        .map(|path| {
            ShardedCorpusV2::open(path, cfg.vocab, cfg.bos_id).map(|c| c.with_seed(args.seed))
        })
        .transpose()?;
    if let Some(c) = &corpus {
        if args.verify_shards_sha256 {
            c.verify_shards_sha256()?;
        }
        println!(
            "CorpusV2 {} ({:.2}M tokens, {:.3} B/tok)",
            c.name(),
            c.total_corpus_tokens() as f64 / 1e6,
            c.bytes_per_token()
        );
    }
    let mut sft = sft_args
        .map(|a| SftData::open(a, cfg.vocab, cfg.bos_id))
        .transpose()?;
    if let Some(r) = &resume
        && let Some(text) = &r.cursor
    {
        let tokens = args.tokens(r.step);
        if let Some(c) = corpus.as_mut() {
            let cursor = CorpusV2Cursor::from_json(text)?;
            if cursor.total_tokens_emitted() != tokens {
                return Err(format!(
                    "cursor token mismatch: expected {tokens}, got {}",
                    cursor.total_tokens_emitted()
                ));
            }
            c.restore_cursor(cursor)?;
        } else if let Some(s) = &mut sft {
            s.cursor.restore(text, tokens)?;
        }
    }
    let val_docs = args
        .val_510m_dir
        .as_ref()
        .map(|dir| load_val_510m(dir, cfg.bos_id, args.seq))
        .transpose()?;
    let has_val = val_docs.is_some() || sft.as_ref().is_some_and(|s| s.validation.is_some());
    let mut log = args
        .metrics_path()
        .map(|p| {
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent)?;
            }
            OpenOptions::new().create(true).append(true).open(p)
        })
        .transpose()
        .map_err(io_err)?;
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

    let mut start_step = 1;
    let mut best_val_mix = f64::INFINITY;
    let mut nonfinite_skips = 0;
    if let Some(r) = resume {
        model.load_kbin(&KbinFile::load(&r.model)?, &stream)?;
        model.set_rng_state(r.rng, &stream)?;
        let step = optim.load_state_kbin(&KbinFile::load(&r.optim)?, &stream)?;
        if step != r.step {
            return Err(format!(
                "resume step mismatch: meta={} vs optim={step}",
                r.step
            ));
        }
        start_step = step + 1;
        best_val_mix = r.best;
        nonfinite_skips = r.skips;
        println!("[RESUME] restored step {step} from {}", r.model.display());
    } else if let Some(path) = &args.load_ckpt {
        model.load_kbin(&KbinFile::load(path)?, &stream)?;
        println!("Loaded weights from {}", path.display());
    }
    stream.synchronize()?;
    if is_sft {
        model.set_step_regularization(0.01, 0., 0.)?;
    }
    if start_step == 1 && has_val {
        let (score, val) = evaluate(
            &mut model,
            val_docs.as_deref(),
            sft.as_ref().and_then(|s| s.validation.as_ref()),
            0,
        )?;
        best_val_mix = score;
        LogEvent {
            anchor: cfg.base_anchor,
            ..Default::default()
        }
        .emit("eval", &mut log, args, &model, &optim, &val)?;
    }
    let started = Instant::now();
    let mut last_save = started;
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
            let b = if let Some(s) = &mut sft {
                s.cursor.next_batch(&s.data, args.batch)?
            } else {
                match &mut corpus {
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
                }
            };
            total_valid += b.valid.iter().map(|&v| v as u64).sum::<u64>();
            micro_batches.push(b);
        }
        let data_ms = t_data.elapsed().as_secs_f64() * 1000.0;
        let inv_total_valid = 1.0f32 / (total_valid.max(1) as f32);

        let rem = schedule.remaining_at(step) as f32;
        let anchor = if is_sft {
            0.01
        } else {
            schedule.base_anchor_at(step)
        };
        model.set_step_regularization(anchor, cfg.dropout * rem, cfg.pointer_dropout * rem)?;
        let lr = schedule.lr_at(step);
        let mut retries = 0;
        // A rejected update does not advance Optim510M. Retain the same data
        // window and step index; zero_grads also resets router counts.
        let (metrics, fwdbwd_ms, optim_ms) = loop {
            let t_fb = Instant::now();
            model.zero_grads(&stream)?;
            let metrics = weighted_metrics(&model.forward_backward_microbatches(
                &micro_batches,
                inv_total_valid,
                &stream,
            )?);
            let fb = t_fb.elapsed().as_secs_f64() * 1000.;
            let t_opt = Instant::now();
            if metrics.mix_nll.is_finite()
                && optim.step_with_bias_rate_checked(
                    step,
                    lr,
                    schedule.wd_mult_at(step),
                    schedule.control_taper_at(step),
                    schedule.bias_rate_at(step),
                    &stream,
                )?
            {
                break (metrics, fb, t_opt.elapsed().as_secs_f64() * 1000.);
            }
            retries += 1;
            nonfinite_skips += 1;
            eprintln!(
                "[WARNING] step {step} skipped: nonfinite loss or gradient (mix_nll={}, consecutive={retries}, total={nonfinite_skips})",
                metrics.mix_nll
            );
            LogEvent {
                step,
                metrics,
                lr,
                anchor,
                skips: nonfinite_skips,
                ..Default::default()
            }
            .emit("skip", &mut log, args, &model, &optim, "\"val_510m\":null")?;
            if retries >= 5 {
                return Err(format!("five consecutive nonfinite updates at step {step}"));
            }
        };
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

        let eta = started.elapsed().as_secs_f64() * (end_step - step) as f64
            / (step - start_step + 1) as f64;
        let event = LogEvent {
            step,
            metrics,
            lr,
            anchor,
            tok_s: tps,
            eta,
            skips: nonfinite_skips,
        };
        if args.log_every > 0
            && (step.is_multiple_of(args.log_every) || step == 1 || step == end_step)
        {
            println!(
                "step {step:4}/{} | mix_nll={:.4} base_nll={:.4} depth={:.2} | lr={lr:.2e} | {tps:7.0} tok/s | eta={eta:.0}s | data={data_ms:4.1}ms fb={fwdbwd_ms:5.1}ms opt={optim_ms:4.1}ms",
                args.steps, metrics.mix_nll, metrics.base_nll, metrics.expected_depth
            );
            event.emit("log", &mut log, args, &model, &optim, "\"val_510m\":null")?;
            let _ = io::stdout().flush();
        }
        if has_val
            && (step == end_step || (args.eval_every > 0 && step.is_multiple_of(args.eval_every)))
        {
            let (score, val) = evaluate(
                &mut model,
                val_docs.as_deref(),
                sft.as_ref().and_then(|s| s.validation.as_ref()),
                step,
            )?;
            event.emit("eval", &mut log, args, &model, &optim, &val)?;
            if score < best_val_mix {
                best_val_mix = score;
                if let Some(path) = &args.save_ckpt {
                    model.save_kbin_atomic_sha256(&best_checkpoint_path(path))?;
                }
            }
        }
        if let Some(path) = &args.save_ckpt
            && (step == end_step
                || (args.save_every > 0 && step.is_multiple_of(args.save_every))
                || (args.save_every_mins > 0.
                    && last_save.elapsed().as_secs_f64() >= args.save_every_mins * 60.))
        {
            let cursor = corpus
                .as_ref()
                .map(|c| c.cursor().to_json())
                .or_else(|| sft.as_ref().map(|s| s.cursor.to_json()));
            let mut meta = fields.clone();
            meta.insert("gpu_rng", model.rng_state(&stream)?.to_string());
            meta.insert("best_mix_bpb_bits", best_val_mix.to_bits().to_string());
            meta.insert("backend", quote(backend_tag));
            meta.insert("nonfinite_skips", nonfinite_skips.to_string());
            publish(
                path,
                step,
                meta,
                cursor.as_deref(),
                |p| model.save_kbin_atomic_sha256(p),
                |p| optim.save_state_atomic_sha256(p),
            )?;
            last_save = Instant::now();
            println!("[CKPT step {step}] committed {}", path.display());
        }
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
            if args.verify_shards_sha256 {
                c.verify_shards_sha256()?;
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    struct TestDir(PathBuf);
    impl TestDir {
        fn new(tag: &str) -> Self {
            let path = PathBuf::from(format!("wave3-{}-{tag}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
        fn args(&self) -> TrainArgs {
            TrainArgs {
                save_ckpt: Some(self.0.join("weights.kbin")),
                resume: true,
                ..Default::default()
            }
        }
    }
    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn fixture(a: &TrainArgs, step: usize, fail: bool) -> Result<(), String> {
        let mut fields = invariants(a, false, 1, 0.0004);
        fields.insert("gpu_rng", "123".into());
        fields.insert("best_mix_bpb_bits", 1.25f64.to_bits().to_string());
        fields.insert("backend", quote("test"));
        let write = |p: &Path| {
            atomic_write(p, |f| write!(f, "payload {step}"))?;
            sha256_file(p)
        };
        publish(
            a.save_ckpt.as_ref().unwrap(),
            step,
            fields,
            a.corpus_manifest.as_ref().map(|_| "{}"),
            write,
            |p| {
                if fail {
                    Err("injected failure".into())
                } else {
                    write(p)
                }
            },
        )
    }

    #[test]
    fn generation_commit_and_corruption_recovery() {
        for file in ["model.kbin", "optim.kbin", "cursor.json"] {
            let temp = TestDir::new(file);
            let mut a = temp.args();
            a.corpus_manifest = Some("corpus.json".into());
            let fields = invariants(&a, false, 1, 0.0004);
            let root = temp.0.join("checkpoints");
            fixture(&a, 1, false).unwrap();
            assert!(fixture(&a, 2, true).is_err());
            assert_eq!(read_text(&root.join("LATEST")).unwrap(), "step_000000001\n");
            assert_eq!(
                read_text(a.save_ckpt.as_ref().unwrap()).unwrap(),
                "payload 1"
            );
            fixture(&a, 2, false).unwrap();
            fixture(&a, 3, false).unwrap();
            assert_eq!(generations(&root).unwrap(), [3, 2]);
            assert_eq!(
                read_text(a.save_ckpt.as_ref().unwrap()).unwrap(),
                "payload 3"
            );
            fs::write(root.join("step_000000003").join(file), b"bad").unwrap();
            let recovered = find_resume(&a, &fields).unwrap().unwrap();
            assert_eq!(
                (recovered.step, recovered.rng, recovered.best),
                (2, 123, 1.25)
            );
            fixture(&a, 3, false).unwrap();
            assert_eq!(find_resume(&a, &fields).unwrap().unwrap().step, 3);
        }
    }

    #[test]
    fn resume_modes_and_config_mismatch() {
        let temp = TestDir::new("strict");
        let mut a = temp.args();
        let fields = invariants(&a, false, 1, 0.0004);
        assert!(find_resume(&a, &fields).is_err());
        a.resume = false;
        a.resume_if_exists = true;
        assert!(find_resume(&a, &fields).unwrap().is_none());
        fixture(&a, 1, false).unwrap();
        for key in [
            "is_synthetic",
            "steps",
            "seed",
            "batch",
            "seq",
            "accum",
            "bf16",
            "polar_express",
            "preset",
            "arch_flags",
        ] {
            let mut changed = fields.clone();
            changed.insert(key, "mismatch".into());
            assert!(find_resume(&a, &changed).is_err(), "{key}");
        }
        fs::write(temp.0.join("checkpoints/step_000000001/model.kbin"), b"bad").unwrap();
        assert!(find_resume(&a, &fields).unwrap().is_none());
        a.resume_if_exists = false;
        a.resume = true;
        assert!(find_resume(&a, &fields).is_err());
    }

    #[test]
    fn cross_gpu_resume_allows_equivalent_effective_batch_and_mount_path() {
        let temp = TestDir::new("crossgpu");
        let mut b200 = temp.args();
        b200.batch = 48;
        b200.seq = 4096;
        b200.accum = 1;
        b200.ce_chunk = 4096;
        b200.grad_ckpt = false;
        b200.steps = 50_862;
        b200.corpus_manifest = Some("/vol/data/corpus_v2_32k/corpus_v2_manifest.json".into());
        fixture(&b200, 100, false).unwrap();

        // Colab G4 (96GB): B=24 x A=2, different mount path, smaller ce_chunk -> MUST PASS
        let mut g4 = b200.clone();
        g4.batch = 24;
        g4.accum = 2;
        g4.ce_chunk = 2048;
        g4.grad_ckpt = true;
        g4.corpus_manifest = Some("/content/corpus_v2_32k/corpus_v2_manifest.json".into());
        let g4_fields = invariants(&g4, false, 1, 0.0004);
        assert_eq!(find_resume(&g4, &g4_fields).unwrap().unwrap().step, 100);

        // Wrong effective batch (B=32 x A=1 != 48) -> MUST FAIL
        let mut bad = g4.clone();
        bad.batch = 32;
        bad.accum = 1;
        let bad_fields = invariants(&bad, false, 1, 0.0004);
        assert!(find_resume(&bad, &bad_fields).is_err());
    }

    #[test]
    fn legacy_manifest_checks_seed_and_data_mode() {
        let temp = TestDir::new("legacy");
        let mut a = temp.args();
        a.steps = 500;
        a.accum = 8;
        let base = a.save_ckpt.as_ref().unwrap();
        fs::write(base, b"model").unwrap();
        fs::write(optim_checkpoint_path(base), b"optim").unwrap();
        let meta = resume_meta_path(base);
        fs::write(&meta,r#"{"schema":"kora-hip-resume-v1","completed_step":250,"best_val_mix_bits":4608522218964175857,"rng_state":4003011981,"preset":"kora150m","batch":2,"seq":4096,"accum":8,"seed":4829,"loop_passes":2,"adaptive_loop":false}"#).unwrap();
        fs::write(meta.with_extension("cursor.json"), "{}").unwrap();
        let check = |a: &TrainArgs| find_resume(a, &invariants(a, false, 15, 0.0004));
        assert!(check(&a).is_err());
        a.corpus_manifest = Some("corpus.json".into());
        let r = check(&a).unwrap().unwrap();
        assert_eq!(
            (r.step, r.rng, a.tokens(r.step)),
            (250, 4003011981, 16384000)
        );
        a.seed += 1;
        assert!(check(&a).is_err());
    }

    #[test]
    fn committed_pointer_wins_over_an_unpublished_directory() {
        let temp = TestDir::new("orphan");
        let a = temp.args();
        fixture(&a, 1, false).unwrap();
        fixture(&a, 2, false).unwrap();
        fs::write(temp.0.join("checkpoints/LATEST"), "step_000000001\n").unwrap();
        let fields = invariants(&a, false, 1, 0.0004);
        assert_eq!(find_resume(&a, &fields).unwrap().unwrap().step, 1);
        fixture(&a, 2, false).unwrap();
        assert_eq!(find_resume(&a, &fields).unwrap().unwrap().step, 2);
    }

    #[test]
    fn reject_empty_work_before_discovery() {
        for a in [
            TrainArgs {
                accum: 0,
                ..Default::default()
            },
            TrainArgs {
                steps: 0,
                ..Default::default()
            },
            TrainArgs {
                batch: 0,
                ..Default::default()
            },
            TrainArgs {
                seq: 0,
                ..Default::default()
            },
            TrainArgs {
                ce_chunk: 0,
                ..Default::default()
            },
            TrainArgs {
                resume: true,
                ..Default::default()
            },
            TrainArgs {
                resume_if_exists: true,
                ..Default::default()
            },
        ] {
            assert!(a.validate().is_err());
        }
    }
}
