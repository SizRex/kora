use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::tensor::{Device, DeviceKind, wgpu::WgpuBackend};
use kora_rs_burn::bench;
use kora_rs_burn::config::{AmpPrecision, ArchMode, KoraConfig};
use kora_rs_burn::data::default_cache_dir;
use kora_rs_burn::diagnostics;
use kora_rs_burn::dynamics::KoraLoadStates;
use kora_rs_burn::eval::{EvalPackingMode, default_unique_manifest_path};
use kora_rs_burn::generate::{self, BpeTokenizer, GenerateConfig, KoraGenerator};
use kora_rs_burn::kbin::{self, KbinArchive, load_pytorch_weights};
use kora_rs_burn::kora2_export::{Kora2Mode, export_kora2};
use kora_rs_burn::kora2_posttrain_export::{
    export_kora2_with_posttrain, load_koraflash_kbin, load_mtp_kbin,
};
use kora_rs_burn::kv_cache::{KoraKvCache, KvCachedGenerator};
use kora_rs_burn::layers::RopeTable;
use kora_rs_burn::model::KoraModel;
use kora_rs_burn::optim_kora::ScheduleKind;
use kora_rs_burn::optim_v31;
use kora_rs_burn::planner::{
    PlanSpec, compare_run_dirs, estimate_curriculum_vram_budget, estimate_vram_budget,
};
use kora_rs_burn::posttrain::{self, KoraFlash, MtpHead};
use kora_rs_burn::posttrain_cli;
use kora_rs_burn::server::{
    ChatMessage, CompletionResult, InferenceEngine, SamplingParams, format_chatml_prompt,
    run_chat_repl_with_raw, run_http_server,
};
use kora_rs_burn::telemetry::{
    RunSeries, SvgTheme, load_step_metrics, render_bpb_curve_svg, write_dual_theme_svgs,
};
use kora_rs_burn::tools::{audit_1gib_corpus, diff_kbin, inspect_kora2};
use kora_rs_burn::train::{self, DEFAULT_CE_CHUNK, DataSource, OptimMode, Preset, TrainArgs};
use kora_rs_burn::v4_blueprint;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceChoice {
    Flex,
    Vulkan,
}

fn init_device(choice: DeviceChoice, tasks_max: Option<usize>) -> Device {
    match choice {
        DeviceChoice::Flex => Device::flex(),
        DeviceChoice::Vulkan => {
            let mut opts = Device::wgpu_options()
                .device_kind(DeviceKind::DiscreteGpu(0))
                .graphics_api(WgpuBackend::Vulkan);
            if let Some(tm) = tasks_max {
                opts = opts.tasks_max(tm);
            }
            opts.init()
                .expect("failed to initialize Vulkan DiscreteGpu(0)")
        }
    }
}

fn parse_preset(s: &str) -> Preset {
    match s {
        "mini" => Preset::Mini,
        "arena25m" | "25m" => Preset::Arena25M,
        "arena25m-v4" | "25m-v4" => Preset::Arena25MV4,
        "flagship510m" | "510m" => Preset::Flagship510M,
        "flagship510m-v4" | "510m-v4" => Preset::Flagship510MV4,
        other => panic!(
            "unknown --preset {other} (use mini | arena25m | arena25m-v4 | flagship510m | flagship510m-v4)"
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn preset_config(
    preset: Preset,
    arch: ArchMode,
    seq_len: usize,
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
        Preset::Arena25M => KoraConfig::arena_25m(arch, seq_len),
        Preset::Arena25MV4 => KoraConfig::arena_25m_v4(arch, seq_len),
        Preset::Flagship510M => KoraConfig::flagship_510m(arch, seq_len),
        Preset::Flagship510MV4 => KoraConfig::flagship_510m_v4(arch, seq_len),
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

fn parse_arch(s: &str) -> ArchMode {
    match s {
        "full" => ArchMode::Full,
        "trunk" | "kora" => ArchMode::Trunk,
        "dense" => ArchMode::Dense,
        other => panic!("unknown --arch {other} (use full | trunk | dense)"),
    }
}

fn parse_device(s: &str) -> DeviceChoice {
    match s {
        "cpu" | "flex" => DeviceChoice::Flex,
        "gpu" | "vulkan" => DeviceChoice::Vulkan,
        other => panic!("unknown --device {other} (use flex | vulkan)"),
    }
}

fn parse_eval_mode(s: &str) -> EvalPackingMode {
    match s.trim().to_ascii_lowercase().as_str() {
        "contiguous" | "windows" => EvalPackingMode::ContiguousWindows,
        "natural" | "arena-natural" => EvalPackingMode::ArenaNatural,
        "probe" | "arena-probe" => EvalPackingMode::ArenaProbe,
        other => panic!("unknown --eval-mode {other} (use contiguous | natural | probe)"),
    }
}

fn parse_schedule(s: &str) -> ScheduleKind {
    match s.trim().to_ascii_lowercase().as_str() {
        "wsd" | "wsd510m" | "510m" => ScheduleKind::Wsd510M,
        "cosine" | "arena" | "cosine-arena" => ScheduleKind::CosineArena,
        other => panic!("unknown --schedule {other} (use wsd | cosine)"),
    }
}

fn parse_precision_flag(s: &str) -> (Option<AmpPrecision>, bool) {
    if s.trim().eq_ignore_ascii_case("auto") {
        (None, true)
    } else {
        let p = AmpPrecision::parse(s).unwrap_or_else(|e| panic!("--precision: {e}"));
        (Some(p), false)
    }
}

fn artifact_default(name: &str) -> PathBuf {
    let local = Path::new("artifacts").join(name);
    if local.is_file() {
        local
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("artifacts")
            .join(name)
    }
}

/// Bridge connecting `KvCachedGenerator` (or `KoraGenerator`) + `BpeTokenizer` to `server::InferenceEngine`.
struct KoraBurnEngine {
    name: String,
    cfg: KoraConfig,
    model: KoraModel,
    loads: KoraLoadStates,
    rope: RopeTable,
    tokenizer: BpeTokenizer,
    chat_capable: bool,
    device: Device,
    precision: AmpPrecision,
    use_kv_cache: bool,
    kv_cache: KoraKvCache,
}

const CHATML_CONTROLS: [&str; 8] = [
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<think>",
    "</think>",
];

fn earliest_stop_index(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}

impl KoraBurnEngine {
    fn stop_ids(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        for tok in ["<|end|>", "<|eos|>", "<|bos|>"] {
            if let Some(id) = self.tokenizer.special_id(tok)
                && (id as usize) < self.cfg.output_vocab
                && !ids.contains(&id)
            {
                ids.push(id);
            }
        }
        ids
    }

    fn run_prompt(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
        mut on_chunk: Option<&mut dyn FnMut(&str) -> bool>,
    ) -> Result<CompletionResult, String> {
        let mut prompt_ids = self.tokenizer.try_encode(prompt)?;
        if prompt_ids.is_empty() || prompt_ids[0] != self.cfg.bos_id {
            prompt_ids.insert(0, self.cfg.bos_id);
        }
        if prompt_ids.iter().any(|&id| id as usize >= self.cfg.vocab) {
            return Err("prompt contains a token ID outside the model vocabulary".into());
        }
        let stop_ids = self.stop_ids();
        let gen_cfg = GenerateConfig {
            max_new_tokens: params.max_tokens,
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            seed: params.seed,
            stop_ids: stop_ids.clone(),
        };
        let t0 = Instant::now();
        let mut streamed_ids = Vec::new();
        let mut emitted_bytes = 0usize;
        let mut hit_stop_seq = false;
        let out = if self.use_kv_cache {
            let tok = &self.tokenizer;
            KvCachedGenerator::generate_with_cache(
                &mut self.kv_cache,
                &self.model,
                &self.loads,
                &self.cfg,
                &self.rope,
                &prompt_ids,
                &gen_cfg,
                self.precision,
                &self.device,
                |id, _| {
                    if stop_ids.contains(&id) {
                        return false;
                    }
                    streamed_ids.push(id);
                    let decoded = tok.decode_preserving_think(&streamed_ids);
                    if let Some(cb) = on_chunk.as_deref_mut() {
                        // In streaming mode, delegate stop-sequence buffering to `server.rs`
                        // so a stop marker split across BPE tokens cannot leak its prefix.
                        let safe_end = decoded.trim_end_matches('\u{FFFD}').len();
                        if safe_end > emitted_bytes {
                            let delta = &decoded[emitted_bytes..safe_end];
                            emitted_bytes = safe_end;
                            if !cb(delta) {
                                return false;
                            }
                        }
                    } else if earliest_stop_index(&decoded, &params.stop_sequences).is_some() {
                        hit_stop_seq = true;
                        return false;
                    }
                    true
                },
            )
        } else {
            let out = KoraGenerator::generate_with_precision(
                &self.model,
                &self.loads,
                &self.cfg,
                &self.rope,
                &prompt_ids,
                &gen_cfg,
                self.precision,
                &self.device,
            );
            if let Some(cb) = on_chunk.as_deref_mut() {
                let mut visible = out.generated_ids.clone();
                if visible.last().is_some_and(|id| stop_ids.contains(id)) {
                    visible.pop();
                }
                let mut text = self.tokenizer.decode_preserving_think(&visible);
                if let Some(stop_pos) = earliest_stop_index(&text, &params.stop_sequences) {
                    text.truncate(stop_pos);
                }
                if !text.is_empty() {
                    let _ = cb(&text);
                }
            }
            out
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let hit_stop_id = out
            .generated_ids
            .last()
            .is_some_and(|id| stop_ids.contains(id));
        let mut visible_ids = out.generated_ids.clone();
        if hit_stop_id {
            visible_ids.pop();
        }
        let mut text = self.tokenizer.decode_preserving_think(&visible_ids);
        let mut finish_reason = if hit_stop_id || hit_stop_seq {
            "stop"
        } else {
            "length"
        }
        .to_string();
        if let Some(pos) = earliest_stop_index(&text, &params.stop_sequences) {
            text.truncate(pos);
            finish_reason = "stop".to_string();
        }
        if self.use_kv_cache
            && let Some(cb) = on_chunk
            && text.len() > emitted_bytes
        {
            cb(&text[emitted_bytes..]);
        }
        Ok(CompletionResult {
            text,
            prompt_tokens: prompt_ids.len(),
            completion_tokens: out.generated_ids.len(),
            mean_copy_weight: out.mean_copy_weight,
            elapsed_ms,
            finish_reason,
        })
    }
}

impl InferenceEngine for KoraBurnEngine {
    fn model_name(&self) -> &str {
        &self.name
    }

    fn validate_input(&self, text: &str) -> Result<(), String> {
        let ids = self.tokenizer.try_encode(text)?;
        if ids.iter().any(|&id| id as usize >= self.cfg.vocab) {
            return Err("prompt contains a token ID outside the model vocabulary".into());
        }
        Ok(())
    }

    fn complete_text(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
    ) -> Result<CompletionResult, String> {
        self.run_prompt(prompt, params, None)
    }

    fn complete_chat(
        &mut self,
        messages: &[ChatMessage],
        params: &SamplingParams,
    ) -> Result<CompletionResult, String> {
        if !self.chat_capable {
            return Err(
                "model tokenizer lacks ChatML controls; use /v1/completions instead".into(),
            );
        }
        let prompt = format_chatml_prompt(messages)?;
        self.run_prompt(&prompt, params, None)
    }

    fn stream_text(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
        on_chunk: &mut dyn FnMut(&str) -> bool,
    ) -> Result<CompletionResult, String> {
        self.run_prompt(prompt, params, Some(on_chunk))
    }

    fn stream_chat(
        &mut self,
        messages: &[ChatMessage],
        params: &SamplingParams,
        on_chunk: &mut dyn FnMut(&str) -> bool,
    ) -> Result<CompletionResult, String> {
        if !self.chat_capable {
            return Err(
                "model tokenizer lacks ChatML controls; use /v1/completions instead".into(),
            );
        }
        let prompt = format_chatml_prompt(messages)?;
        self.run_prompt(&prompt, params, Some(on_chunk))
    }
}

fn load_engine_from_flags(
    flags: &[String],
    for_chat: bool,
) -> (KoraBurnEngine, String, Option<String>, SamplingParams, bool) {
    let mut dev_choice = DeviceChoice::Flex;
    let mut preset = Preset::Arena25M;
    let mut arch = ArchMode::Full;
    let mut vstack = false;
    let mut mhc_ortho = false;
    let mut bounded_relu2 = false;
    let mut fine_moe_top4 = false;
    let mut hybrid_deltanet = false;
    let mut loop_core = false;
    let mut loop_passes = 1usize;
    let mut seq_len = 1024usize;
    let mut amp_f16 = false;
    let mut precision: Option<AmpPrecision> = None;
    let mut precision_auto = false;
    let mut use_kv_cache = true;
    let mut raw_thinking = false;
    let mut ckpt: Option<PathBuf> = None;
    let mut tok_path: Option<PathBuf> = None;
    let mut bind = "127.0.0.1:8080".to_string();
    let mut system_prompt: Option<String> = None;
    let mut params = SamplingParams::default();

    let mut i = 0usize;
    while i < flags.len() {
        let flag = flags[i].as_str();
        let next = |idx: &mut usize, name: &str| -> String {
            *idx += 1;
            flags
                .get(*idx)
                .cloned()
                .unwrap_or_else(|| panic!("missing value for {name}"))
        };
        match flag {
            "--device" => dev_choice = parse_device(&next(&mut i, "--device")),
            "--preset" => preset = parse_preset(&next(&mut i, "--preset")),
            "--arch" => arch = parse_arch(&next(&mut i, "--arch")),
            "--vstack" => vstack = true,
            "--mhc-ortho" => mhc_ortho = true,
            "--bounded-relu2" => bounded_relu2 = true,
            "--fine-moe-top4" => fine_moe_top4 = true,
            "--hybrid-deltanet" => hybrid_deltanet = true,
            "--loop-core" => {
                loop_core = true;
                loop_passes = loop_passes.max(2);
            }
            "--loop-passes" => {
                loop_passes = next(&mut i, "--loop-passes")
                    .parse()
                    .expect("--loop-passes usize");
                loop_core = loop_passes > 1;
            }
            "--seq" => seq_len = next(&mut i, "--seq").parse().expect("--seq usize"),
            "--amp" => {
                amp_f16 = true;
                precision = None;
                precision_auto = false;
            }
            "--f32" => {
                amp_f16 = false;
                precision = Some(AmpPrecision::F32);
                precision_auto = false;
            }
            "--precision" => {
                let (p, auto) = parse_precision_flag(&next(&mut i, "--precision"));
                precision = p;
                precision_auto = auto;
            }
            "--kv-cache" => use_kv_cache = true,
            "--no-kv-cache" => use_kv_cache = false,
            "--raw" if for_chat => raw_thinking = true,
            "--ckpt" => ckpt = Some(PathBuf::from(next(&mut i, "--ckpt"))),
            "--tokenizer" => tok_path = Some(PathBuf::from(next(&mut i, "--tokenizer"))),
            "--bind" if !for_chat => bind = next(&mut i, "--bind"),
            "--system" if for_chat => system_prompt = Some(next(&mut i, "--system")),
            "--max-tokens" if for_chat => {
                params.max_tokens = next(&mut i, "--max-tokens").parse().expect("--max-tokens")
            }
            "--temp" if for_chat => {
                params.temperature = next(&mut i, "--temp").parse().expect("--temp")
            }
            "--top-k" if for_chat => {
                params.top_k = next(&mut i, "--top-k").parse().expect("--top-k")
            }
            "--top-p" if for_chat => {
                params.top_p = next(&mut i, "--top-p").parse().expect("--top-p")
            }
            "--seed" if for_chat => params.seed = next(&mut i, "--seed").parse().expect("--seed"),
            other => panic!(
                "unknown {} flag: {other}",
                if for_chat { "chat" } else { "serve" }
            ),
        }
        i += 1;
    }
    let cfg = preset_config(
        preset,
        arch,
        seq_len,
        vstack,
        mhc_ortho,
        bounded_relu2,
        fine_moe_top4,
        hybrid_deltanet,
        loop_core,
        loop_passes,
    );
    let tokenizer = if let Some(ref tp) = tok_path {
        BpeTokenizer::from_file(tp).expect("failed loading tokenizer")
    } else if preset == Preset::Mini {
        BpeTokenizer::mini_ascii()
    } else if preset.is_arena() {
        BpeTokenizer::from_file(default_cache_dir().join("tokenizer.json"))
            .expect("failed loading default Arena tokenizer.json")
    } else {
        panic!("flagship510m requires an explicit --tokenizer FILE.json");
    };
    let chat_capable = CHATML_CONTROLS
        .iter()
        .enumerate()
        .all(|(idx, marker)| tokenizer.special_id(marker) == Some(idx as u32));
    let external_bos = cfg.bos_id as usize == tokenizer.vocab_size();
    assert!(
        tokenizer.vocab_size() + usize::from(external_bos) == cfg.vocab
            && tokenizer.special_id(CHATML_CONTROLS[0]) == Some(cfg.bos_id),
        "tokenizer vocabulary ({}) or BOS ID does not match model vocab ({}, bos={})",
        tokenizer.vocab_size(),
        cfg.vocab,
        cfg.bos_id
    );
    assert!(
        !for_chat || chat_capable,
        "chat requires a ChatML tokenizer with control IDs 0..7; use serve (/v1/completions) or generate for base Arena25M"
    );
    assert!(
        !for_chat
            || (params.temperature.is_finite()
                && params.temperature >= 0.0
                && params.top_p.is_finite()
                && params.top_p > 0.0
                && params.top_p <= 1.0),
        "chat requires finite --temp >= 0 and --top-p in (0, 1]"
    );
    let device = init_device(dev_choice, None);
    let resolved_precision = if precision_auto {
        AmpPrecision::resolve_auto(&device)
    } else if let Some(p) = precision {
        p
    } else if dev_choice == DeviceChoice::Flex {
        AmpPrecision::F32
    } else {
        AmpPrecision::from(amp_f16)
    };
    assert!(
        device.supports_dtype(resolved_precision.operand()),
        "device does not support requested {} precision",
        resolved_precision.as_str()
    );
    let mut model = KoraModel::new(&cfg, &device);
    let mut loads = KoraLoadStates::new(&cfg, &device);
    if let Some(ref p) = ckpt {
        let arch_bin = KbinArchive::load(p).expect("failed loading checkpoint");
        load_pytorch_weights(&arch_bin, &mut model, &mut loads, &device);
    }
    let rope = RopeTable::new(&cfg);
    let kv_cache = KoraKvCache::new(&cfg, &device);
    let name = format!("kora-{preset:?}-{arch:?}").to_lowercase();
    (
        KoraBurnEngine {
            name,
            cfg,
            model,
            loads,
            rope,
            tokenizer,
            chat_capable,
            device,
            precision: resolved_precision,
            use_kv_cache,
            kv_cache,
        },
        bind,
        system_prompt,
        params,
        raw_thinking,
    )
}

fn parse_train_args(args: &[String]) -> (TrainArgs, DeviceChoice, Option<usize>, bool) {
    let mut cfg = TrainArgs::default();
    let mut dev = DeviceChoice::Flex;
    let mut tasks_max: Option<usize> = None;
    let mut precision_auto = false;
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: &mut usize, name: &str| -> String {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .unwrap_or_else(|| panic!("missing value for {name}"))
        };
        match flag {
            "--device" => dev = parse_device(&next(&mut i, "--device")),
            "--preset" => cfg.preset = parse_preset(&next(&mut i, "--preset")),
            "--arch" => cfg.arch = parse_arch(&next(&mut i, "--arch")),
            "--vstack" => cfg.vstack = true,
            "--optim" => {
                cfg.optim = match next(&mut i, "--optim").as_str() {
                    "kora" | "optim510m" => OptimMode::Kora,
                    "muon" => OptimMode::Muon,
                    "adamw" => OptimMode::AdamW,
                    other => panic!("unknown --optim {other} (use kora | muon | adamw)"),
                };
            }
            "--schedule" => cfg.schedule = parse_schedule(&next(&mut i, "--schedule")),
            "--data" => {
                cfg.data = match next(&mut i, "--data").as_str() {
                    "256m" | "cache256m" => DataSource::Cache256M,
                    "512m" | "unique512m" => DataSource::Unique512M,
                    "1gib" | "1024m" | "unique1gib" => DataSource::Unique1GiB,
                    "synthetic" | "synth" => DataSource::Synthetic,
                    other => panic!("unknown --data {other} (use 256m | 512m | 1gib | synthetic)"),
                };
            }
            "--normalized-1gib" => cfg.normalized_1gib = true,
            "--curriculum" => cfg.curriculum = true,
            "--amp" => {
                cfg.amp_f16 = true;
                cfg.precision = None;
                precision_auto = false;
            }
            "--f32" => {
                cfg.amp_f16 = false;
                cfg.precision = Some(AmpPrecision::F32);
                precision_auto = false;
            }
            "--precision" => {
                let (p, auto) = parse_precision_flag(&next(&mut i, "--precision"));
                cfg.precision = p;
                precision_auto = auto;
            }
            "--grad-ckpt" => cfg.grad_ckpt = true,
            "--profile" => cfg.profile = true,
            "--synthetic" => cfg.data = DataSource::Synthetic,
            "--no-zclip4" => cfg.zclip4 = false,
            "--batch" => cfg.batch = next(&mut i, "--batch").parse().expect("--batch usize"),
            "--accum" => cfg.accum = next(&mut i, "--accum").parse().expect("--accum usize"),
            "--seq" => cfg.seq_len = next(&mut i, "--seq").parse().expect("--seq usize"),
            "--steps" => cfg.steps = next(&mut i, "--steps").parse().expect("--steps usize"),
            "--schedule-steps" => {
                cfg.schedule_steps = Some(
                    next(&mut i, "--schedule-steps")
                        .parse()
                        .expect("--schedule-steps usize"),
                )
            }
            "--save-every" => {
                cfg.save_every = next(&mut i, "--save-every")
                    .parse()
                    .expect("--save-every usize")
            }
            "--seed" => cfg.seed = next(&mut i, "--seed").parse().expect("--seed u64"),
            "--warmup" => {
                cfg.warmup_steps = next(&mut i, "--warmup").parse().expect("--warmup usize")
            }
            "--ce-chunk" => {
                cfg.ce_chunk = next(&mut i, "--ce-chunk")
                    .parse()
                    .expect("--ce-chunk usize")
            }
            "--lr" => cfg.lr = Some(next(&mut i, "--lr").parse().expect("--lr f64")),
            "--loss-scale" => {
                cfg.loss_scale = next(&mut i, "--loss-scale")
                    .parse()
                    .expect("--loss-scale f32")
            }
            "--val-batches" => {
                cfg.val_batches = next(&mut i, "--val-batches")
                    .parse()
                    .expect("--val-batches usize")
            }
            "--eval-4domain" => cfg.eval_4domain = true,
            "--eval-mode" => cfg.eval_mode = parse_eval_mode(&next(&mut i, "--eval-mode")),
            "--eval-windows" => {
                cfg.eval_windows = next(&mut i, "--eval-windows")
                    .parse()
                    .expect("--eval-windows usize")
            }
            "--eval-batch" => {
                cfg.eval_batch = next(&mut i, "--eval-batch")
                    .parse()
                    .expect("--eval-batch usize")
            }
            "--log-dir" => cfg.log_dir = Some(PathBuf::from(next(&mut i, "--log-dir"))),
            "--run-name" => cfg.run_name = Some(next(&mut i, "--run-name")),
            "--tri-swa" => cfg.tri_swa = true,
            "--polar-express" => cfg.polar_express = true,
            "--power-ema" => cfg.power_ema = true,
            "--mhc-ortho" => cfg.mhc_ortho = true,
            "--bounded-relu2" => cfg.bounded_relu2 = true,
            "--fine-moe-top4" => cfg.fine_moe_top4 = true,
            "--hybrid-deltanet" => cfg.hybrid_deltanet = true,
            "--loop-core" => {
                cfg.loop_core = true;
                cfg.loop_passes = cfg.loop_passes.max(2);
            }
            "--loop-passes" => {
                let p: usize = next(&mut i, "--loop-passes")
                    .parse()
                    .expect("--loop-passes usize");
                cfg.loop_passes = p;
                cfg.loop_core = p > 1;
            }
            "--mtp-weight" => {
                cfg.mtp_weight = next(&mut i, "--mtp-weight")
                    .parse()
                    .expect("--mtp-weight f32")
            }
            "--sem-2d-balance" => cfg.sem_2d_balance = true,
            "--save-ckpt" => cfg.save_ckpt = Some(PathBuf::from(next(&mut i, "--save-ckpt"))),
            "--resume-ckpt" => cfg.resume_ckpt = Some(PathBuf::from(next(&mut i, "--resume-ckpt"))),
            "--save-state" => cfg.save_state = Some(PathBuf::from(next(&mut i, "--save-state"))),
            "--resume-state" => {
                cfg.resume_state = Some(PathBuf::from(next(&mut i, "--resume-state")))
            }
            "--export-kora2" => {
                cfg.export_kora2 = Some(PathBuf::from(next(&mut i, "--export-kora2")))
            }
            "--export-kora2-mode" => {
                let raw = next(&mut i, "--export-kora2-mode");
                cfg.export_kora2_mode =
                    Kora2Mode::parse(&raw).unwrap_or_else(|e| panic!("--export-kora2-mode: {e}"));
            }
            "--tasks-max" => {
                tasks_max = Some(
                    next(&mut i, "--tasks-max")
                        .parse()
                        .expect("--tasks-max usize"),
                )
            }
            other => panic!("unknown flag: {other}"),
        }
        i += 1;
    }
    if dev == DeviceChoice::Flex && cfg.precision.is_none() && !precision_auto {
        cfg.amp_f16 = false;
    }
    (cfg, dev, tasks_max, precision_auto)
}

fn extract_device_flag(flags: &[String]) -> (DeviceChoice, Vec<String>) {
    let mut choice = DeviceChoice::Flex;
    let mut rest = Vec::with_capacity(flags.len());
    let mut i = 0usize;
    while i < flags.len() {
        if flags[i] == "--device" {
            let val = flags.get(i + 1).expect("missing value for --device");
            choice = parse_device(val);
            i += 2;
        } else {
            rest.push(flags[i].clone());
            i += 1;
        }
    }
    (choice, rest)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("audit");

    match cmd {
        "audit" => train::run_cpu_audit(),
        "audit-kernels" => {
            let gpu = Device::vulkan(burn::tensor::DeviceKind::DiscreteGpu(0));
            kora_rs_burn::kernels::verify_cube_kernels_parity(&gpu)
                .unwrap_or_else(|e| panic!("CubeCL trunk kernel parity failed: {e}"));
            let ce_msg = kora_rs_burn::kernels_ce::verify_copy_ce_cube_parity(&gpu)
                .unwrap_or_else(|e| panic!("CubeCL Copy-CE kernel parity failed: {e}"));
            println!("copy_ce: {ce_msg}");
            let moe_msg = kora_rs_burn::kernels_moe::verify_moe_cube_parity(&gpu)
                .unwrap_or_else(|e| panic!("CubeCL MoE kernel parity failed: {e}"));
            println!("moe: {moe_msg}");
            let moe_disp_msg =
                kora_rs_burn::kernels_moe_dispatch::verify_moe_dispatch_cube_parity(&gpu)
                    .unwrap_or_else(|e| panic!("CubeCL MoE dispatch kernel parity failed: {e}"));
            println!("moe_dispatch: {moe_disp_msg}");
            let sem_msg = kora_rs_burn::kernels_sem::verify_latin_xor_cube_parity(&gpu)
                .unwrap_or_else(|e| panic!("CubeCL SemBank LatinXOR kernel parity failed: {e}"));
            println!("sem: {sem_msg}");
            let opt_msg = kora_rs_burn::kernels_optim::verify_optim_cube_parity(&gpu)
                .unwrap_or_else(|e| panic!("CubeCL Optimizer kernel parity failed: {e}"));
            println!("optim: {opt_msg}");
            let e2_msg = kora_rs_burn::kernels_e2::verify_e2_cube_parity(&gpu)
                .unwrap_or_else(|e| panic!("CubeCL E2 SIGReg kernel parity failed: {e}"));
            println!("e2: {e2_msg}");
            let mut failed = false;
            match kora_rs_burn::kernels_flash::verify_flash_gqa_parity(&gpu) {
                Ok(()) => println!("flash_gqa: PASS"),
                Err(e) => {
                    eprintln!("flash_gqa: FAIL: {e}");
                    failed = true;
                }
            }
            match kora_rs_burn::kernels_copy::verify_copy_doc_cube_parity(&gpu) {
                Ok(()) => println!("copy_doc: PASS"),
                Err(e) => {
                    eprintln!("copy_doc: FAIL: {e}");
                    failed = true;
                }
            }
            match kora_rs_burn::kernels_deltanet::verify_deltanet_cube_parity(&gpu) {
                Ok(msg) => println!("deltanet: {msg}"),
                Err(e) => {
                    eprintln!("deltanet: FAIL: {e}");
                    failed = true;
                }
            }
            assert!(!failed, "one or more CubeCL kernel parity checks failed");
            println!("ALL 15 FUSED CUBECL KERNEL FAMILIES PASSED VULKAN <-> FLEX PARITY!");
        }
        "audit-posttrain" => posttrain::run_posttrain_cpu_audit(),
        "audit-posttrain-cli" => posttrain_cli::run_posttrain_cli_cpu_smoke(),
        "parity" => {
            let path = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| artifact_default("mini_510m_ref.kbin"));
            kbin::run_pytorch_parity(&path);
        }
        "optim-parity" => {
            let base = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| artifact_default("mini_510m_ref.kbin"));
            let opt_ref = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| artifact_default("mini_510m_optim2_ref.kbin"));
            kbin::run_optim_parity(&base, &opt_ref);
        }
        "vstack-parity" => {
            let path = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| artifact_default("mini_vstack_ref.kbin"));
            kbin::run_vstack_parity(&path);
        }
        "koraflash-parity" => {
            let path = args
                .get(1)
                .map(PathBuf::from)
                .unwrap_or_else(|| artifact_default("mini_koraflash_ref.kbin"));
            posttrain::verify_koraflash_mtp_parity(&path);
        }
        "export-kora2" => {
            let in_path = PathBuf::from(args.get(1).expect(
                "usage: export-kora2 <in.kbin> <out.kora2> [mini|arena25m|flagship510m] [fp32|bf16|q8_0|q4_0]",
            ));
            let out_path = PathBuf::from(args.get(2).expect(
                "usage: export-kora2 <in.kbin> <out.kora2> [mini|arena25m|flagship510m] [fp32|bf16|q8_0|q4_0]",
            ));
            assert!(
                !train::paths_collide(&in_path, &out_path)
                    .expect("failed normalizing export paths"),
                "export output path must differ from input checkpoint"
            );
            let preset = args.get(3).map(String::as_str).unwrap_or("mini");
            let mode_str = args.get(4).map(String::as_str).unwrap_or("fp32");
            let mode = Kora2Mode::parse(mode_str).unwrap_or_else(|e| panic!("invalid mode: {e}"));
            let cfg = match parse_preset(preset) {
                Preset::Mini => KoraConfig::mini(ArchMode::Full),
                Preset::Arena25M => KoraConfig::arena_25m(ArchMode::Full, 1024),
                Preset::Arena25MV4 => KoraConfig::arena_25m_v4(ArchMode::Full, 1024),
                Preset::Flagship510M => KoraConfig::flagship_510m(ArchMode::Full, 4096),
                Preset::Flagship510MV4 => KoraConfig::flagship_510m_v4(ArchMode::Full, 4096),
            };
            let dev = Device::flex();
            let mut model = KoraModel::new(&cfg, &dev);
            let mut loads = KoraLoadStates::new(&cfg, &dev);
            let arch = KbinArchive::load(&in_path).expect("failed loading input .kbin");
            load_pytorch_weights(&arch, &mut model, &mut loads, &dev);
            let bytes = export_kora2(&model, &loads, &cfg, mode, &out_path)
                .expect("failed exporting KORA2 v2 image");
            println!(
                "Exported KORA2 v2 {} ({bytes} bytes) from {} -> {}",
                mode.as_str(),
                in_path.display(),
                out_path.display()
            );
        }
        "export-kora2-posttrain" => {
            let mut ckpt: Option<PathBuf> = None;
            let mut flash_ckpt: Option<PathBuf> = None;
            let mut mtp_ckpt: Option<PathBuf> = None;
            let mut out_path: Option<PathBuf> = None;
            let mut preset = Preset::Flagship510M;
            let mut mode = Kora2Mode::Fp32;
            let mut i = 1usize;
            while i < args.len() {
                let flag = args[i].as_str();
                let next = |idx: &mut usize, name: &str| -> String {
                    *idx += 1;
                    args.get(*idx)
                        .cloned()
                        .unwrap_or_else(|| panic!("missing value for {name}"))
                };
                match flag {
                    "--ckpt" | "--checkpoint" => ckpt = Some(PathBuf::from(next(&mut i, "--ckpt"))),
                    "--flash-ckpt" | "--flash-checkpoint" => {
                        flash_ckpt = Some(PathBuf::from(next(&mut i, "--flash-ckpt")))
                    }
                    "--mtp-ckpt" | "--mtp-checkpoint" => {
                        mtp_ckpt = Some(PathBuf::from(next(&mut i, "--mtp-ckpt")))
                    }
                    "--out" | "--output" => out_path = Some(PathBuf::from(next(&mut i, "--out"))),
                    "--preset" => preset = parse_preset(&next(&mut i, "--preset")),
                    "--mode" => {
                        let raw = next(&mut i, "--mode");
                        mode = Kora2Mode::parse(&raw).unwrap_or_else(|e| panic!("--mode: {e}"));
                    }
                    other => panic!("unknown export-kora2-posttrain flag: {other}"),
                }
                i += 1;
            }
            let in_path = ckpt.expect(
                "usage: export-kora2-posttrain --ckpt BASE.kbin --out OUT.kora2 [--flash-ckpt FLASH.kbin] [--mtp-ckpt MTP.kbin] [--preset mini|arena25m|flagship510m] [--mode fp32|bf16|q8_0|q4_0]",
            );
            let out_path = out_path.expect("missing --out OUT.kora2");
            for input in [Some(&in_path), flash_ckpt.as_ref(), mtp_ckpt.as_ref()]
                .into_iter()
                .flatten()
            {
                assert!(
                    !train::paths_collide(input, &out_path)
                        .expect("failed normalizing export paths"),
                    "export output path must differ from all input checkpoints"
                );
            }
            assert!(
                !(preset.is_arena() && flash_ckpt.is_some()),
                "KoraFlash requires 5 depth taps (mini or flagship510m); arena25m has 4"
            );
            let cfg = match preset {
                Preset::Mini => KoraConfig::mini(ArchMode::Full),
                Preset::Arena25M => KoraConfig::arena_25m(ArchMode::Full, 1024),
                Preset::Arena25MV4 => KoraConfig::arena_25m_v4(ArchMode::Full, 1024),
                Preset::Flagship510M => KoraConfig::flagship_510m(ArchMode::Full, 4096),
                Preset::Flagship510MV4 => KoraConfig::flagship_510m_v4(ArchMode::Full, 4096),
            };
            let dev = Device::flex();
            let mut model = KoraModel::new(&cfg, &dev);
            let mut loads = KoraLoadStates::new(&cfg, &dev);
            let base_arch = KbinArchive::load(&in_path).expect("failed loading base .kbin");
            load_pytorch_weights(&base_arch, &mut model, &mut loads, &dev);
            let flash = flash_ckpt.as_ref().map(|p| {
                let mut f = KoraFlash::new(&cfg, &dev);
                let arch = KbinArchive::load(p).expect("failed loading flash .kbin");
                load_koraflash_kbin(&arch, &mut f, &dev).expect("invalid flash .kbin");
                f
            });
            let mtp = mtp_ckpt.as_ref().map(|p| {
                let mut m = MtpHead::new(&cfg, &dev);
                let arch = KbinArchive::load(p).expect("failed loading mtp .kbin");
                load_mtp_kbin(&arch, &mut m, &dev).expect("invalid mtp .kbin");
                m
            });
            let bytes = export_kora2_with_posttrain(
                &model,
                &loads,
                &cfg,
                mtp.as_ref(),
                flash.as_ref(),
                mode,
                &out_path,
            )
            .expect("failed exporting posttrain KORA2 v2 image");
            println!(
                "Exported KORA2 v2 posttrain {} ({bytes} bytes, mtp={}, flash={}) -> {}",
                mode.as_str(),
                mtp.is_some(),
                flash.is_some(),
                out_path.display()
            );
        }
        "eval-4domain" => {
            let mut dev_choice = DeviceChoice::Flex;
            let mut preset = Preset::Arena25M;
            let mut arch = ArchMode::Full;
            let mut vstack = false;
            let mut mhc_ortho = false;
            let mut bounded_relu2 = false;
            let mut fine_moe_top4 = false;
            let mut hybrid_deltanet = false;
            let mut loop_core = false;
            let mut loop_passes = 1usize;
            let mut seq_len = 1024usize;
            let mut windows = 4usize;
            let mut eval_mode = EvalPackingMode::ContiguousWindows;
            let mut eval_batch = 2usize;
            let mut ce_chunk = 2048usize;
            let mut amp_f16 = false;
            let mut precision: Option<AmpPrecision> = None;
            let mut precision_auto = false;
            let mut ckpt: Option<PathBuf> = None;
            let mut i = 1usize;
            while i < args.len() {
                let flag = args[i].as_str();
                let next = |idx: &mut usize, name: &str| -> String {
                    *idx += 1;
                    args.get(*idx)
                        .cloned()
                        .unwrap_or_else(|| panic!("missing value for {name}"))
                };
                match flag {
                    "--device" => dev_choice = parse_device(&next(&mut i, "--device")),
                    "--preset" => preset = parse_preset(&next(&mut i, "--preset")),
                    "--arch" => arch = parse_arch(&next(&mut i, "--arch")),
                    "--vstack" => vstack = true,
                    "--mhc-ortho" => mhc_ortho = true,
                    "--bounded-relu2" => bounded_relu2 = true,
                    "--fine-moe-top4" => fine_moe_top4 = true,
                    "--hybrid-deltanet" => hybrid_deltanet = true,
                    "--loop-core" => {
                        loop_core = true;
                        loop_passes = loop_passes.max(2);
                    }
                    "--loop-passes" => {
                        loop_passes = next(&mut i, "--loop-passes")
                            .parse()
                            .expect("--loop-passes usize");
                        loop_core = loop_passes > 1;
                    }
                    "--seq" => seq_len = next(&mut i, "--seq").parse().expect("--seq usize"),
                    "--windows" => {
                        windows = next(&mut i, "--windows").parse().expect("--windows usize")
                    }
                    "--eval-mode" => eval_mode = parse_eval_mode(&next(&mut i, "--eval-mode")),
                    "--batch" => {
                        eval_batch = next(&mut i, "--batch").parse().expect("--batch usize")
                    }
                    "--ce-chunk" => {
                        ce_chunk = next(&mut i, "--ce-chunk")
                            .parse()
                            .expect("--ce-chunk usize")
                    }
                    "--amp" => {
                        amp_f16 = true;
                        precision = None;
                        precision_auto = false;
                    }
                    "--f32" => {
                        amp_f16 = false;
                        precision = Some(AmpPrecision::F32);
                        precision_auto = false;
                    }
                    "--precision" => {
                        let (p, auto) = parse_precision_flag(&next(&mut i, "--precision"));
                        precision = p;
                        precision_auto = auto;
                    }
                    "--ckpt" => ckpt = Some(PathBuf::from(next(&mut i, "--ckpt"))),
                    other if !other.starts_with("--") && ckpt.is_none() => {
                        ckpt = Some(PathBuf::from(other));
                    }
                    other => panic!("unknown eval-4domain flag: {other}"),
                }
                i += 1;
            }
            assert!(
                preset.is_arena(),
                "local_cache_v7 heldout requires --preset arena25m or arena25m-v4"
            );
            let device = init_device(dev_choice, None);
            let resolved_precision = if precision_auto {
                AmpPrecision::resolve_auto(&device)
            } else if let Some(p) = precision {
                p
            } else if dev_choice == DeviceChoice::Flex {
                AmpPrecision::F32
            } else {
                AmpPrecision::from(amp_f16)
            };
            let cfg = preset_config(
                preset,
                arch,
                seq_len,
                vstack,
                mhc_ortho,
                bounded_relu2,
                fine_moe_top4,
                hybrid_deltanet,
                loop_core,
                loop_passes,
            );
            train::run_eval_4domain_with_config(
                device,
                cfg,
                windows,
                eval_mode,
                eval_batch,
                ce_chunk,
                resolved_precision,
                ckpt,
            );
        }
        "generate" => {
            let (dev_choice, rest) = extract_device_flag(&args[1..]);
            let device = init_device(dev_choice, None);
            generate::run_generate_cli(device, &rest).expect("generate failed");
        }
        "chat" => {
            let (mut engine, _bind, system, params, raw) = load_engine_from_flags(&args[1..], true);
            run_chat_repl_with_raw(&mut engine, system.as_deref(), params, raw)
                .expect("chat repl failed");
        }
        "serve" => {
            let (mut engine, bind, _system, _params, _raw) =
                load_engine_from_flags(&args[1..], false);
            println!("Serving Kora OpenAI HTTP/1.1 API on http://{bind}");
            run_http_server(&bind, &mut engine).expect("http server failed");
        }
        "train-koraflash" | "train-sft" | "train-rlvr" => {
            let (dev_choice, rest) = extract_device_flag(&args[1..]);
            let device = init_device(dev_choice, None);
            posttrain_cli::run_posttrain_cli(cmd, device, &rest)
                .expect("posttrain_cli command failed");
        }
        "inspect-kora2" => {
            let path = PathBuf::from(args.get(1).expect("usage: inspect-kora2 <model.kora2>"));
            let rep = inspect_kora2(&path).expect("inspect-kora2 failed");
            println!("{rep}");
            if !rep.payload_sha256_ok || !rep.crc_fail_names.is_empty() {
                std::process::exit(1);
            }
        }
        "diff-kbin" => {
            let a = PathBuf::from(
                args.get(1)
                    .expect("usage: diff-kbin <a.kbin> <b.kbin> [top_k]"),
            );
            let b = PathBuf::from(
                args.get(2)
                    .expect("usage: diff-kbin <a.kbin> <b.kbin> [top_k]"),
            );
            let top_k: usize = args
                .get(3)
                .map(|s| s.parse().expect("top_k usize"))
                .unwrap_or(20);
            let rep = diff_kbin(&a, &b, top_k).expect("diff-kbin failed");
            println!("{rep}");
        }
        "audit-corpus" => {
            let target_mib: usize = args
                .get(1)
                .map(|s| s.parse().expect("target_mib usize"))
                .unwrap_or(1024);
            let rep = audit_1gib_corpus(
                &default_cache_dir(),
                &default_unique_manifest_path(),
                target_mib,
            )
            .expect("audit-corpus failed");
            println!("{rep}");
        }
        "plot-run" => {
            let metrics_path = PathBuf::from(
                args.get(1)
                    .expect("usage: plot-run <metrics.jsonl> <out_dir> [title]"),
            );
            let out_dir = PathBuf::from(
                args.get(2)
                    .expect("usage: plot-run <metrics.jsonl> <out_dir> [title]"),
            );
            let title = args
                .get(3)
                .map(String::as_str)
                .unwrap_or("Kora Training Curve");
            let metrics = load_step_metrics(&metrics_path).expect("failed loading metrics.jsonl");
            let series = vec![RunSeries::new(title, metrics).with_ema(0.15)];
            let dark = render_bpb_curve_svg(&series, title, "Burn pure-Rust run", SvgTheme::Dark);
            let light = render_bpb_curve_svg(&series, title, "Burn pure-Rust run", SvgTheme::Light);
            let (dp, lp) = write_dual_theme_svgs(&out_dir, "bpb_curve", &dark, &light)
                .expect("failed writing SVGs");
            println!("Wrote {} and {}", dp.display(), lp.display());
        }
        "estimate-vram" => {
            let mut preset = Preset::Arena25M;
            let mut arch = ArchMode::Full;
            let mut vstack = false;
            let mut mhc_ortho = false;
            let mut bounded_relu2 = false;
            let mut fine_moe_top4 = false;
            let mut hybrid_deltanet = false;
            let mut loop_core = false;
            let mut loop_passes = 1usize;
            let mut optim = OptimMode::Kora;
            let mut precision = AmpPrecision::F16;
            let mut micro_batch = 8usize;
            let mut accum = 1usize;
            let mut seq_len = 1024usize;
            let mut ce_chunk = DEFAULT_CE_CHUNK;
            let mut grad_ckpt = false;
            let mut curriculum = false;
            let mut target_vram_gib = 24.0f64;
            let mut i = 1usize;
            while i < args.len() {
                let flag = args[i].as_str();
                let next = |idx: &mut usize, name: &str| -> String {
                    *idx += 1;
                    args.get(*idx)
                        .cloned()
                        .unwrap_or_else(|| panic!("missing value for {name}"))
                };
                match flag {
                    "--preset" => preset = parse_preset(&next(&mut i, "--preset")),
                    "--arch" => arch = parse_arch(&next(&mut i, "--arch")),
                    "--vstack" => vstack = true,
                    "--mhc-ortho" => mhc_ortho = true,
                    "--bounded-relu2" => bounded_relu2 = true,
                    "--fine-moe-top4" => fine_moe_top4 = true,
                    "--hybrid-deltanet" => hybrid_deltanet = true,
                    "--loop-core" => {
                        loop_core = true;
                        loop_passes = loop_passes.max(2);
                    }
                    "--loop-passes" => {
                        loop_passes = next(&mut i, "--loop-passes")
                            .parse()
                            .expect("--loop-passes");
                        loop_core = loop_passes > 1;
                    }
                    "--optim" => {
                        optim = match next(&mut i, "--optim").as_str() {
                            "kora" | "optim510m" => OptimMode::Kora,
                            "muon" => OptimMode::Muon,
                            "adamw" => OptimMode::AdamW,
                            other => panic!("unknown --optim {other} (use kora | muon | adamw)"),
                        }
                    }
                    "--precision" => {
                        precision = AmpPrecision::parse(&next(&mut i, "--precision"))
                            .unwrap_or_else(|e| panic!("--precision: {e}"));
                    }
                    "--batch" => micro_batch = next(&mut i, "--batch").parse().expect("--batch"),
                    "--accum" => accum = next(&mut i, "--accum").parse().expect("--accum"),
                    "--seq" => seq_len = next(&mut i, "--seq").parse().expect("--seq"),
                    "--ce-chunk" => {
                        ce_chunk = next(&mut i, "--ce-chunk").parse().expect("--ce-chunk")
                    }
                    "--grad-ckpt" => grad_ckpt = true,
                    "--curriculum" => curriculum = true,
                    "--vram-gib" => {
                        target_vram_gib = next(&mut i, "--vram-gib").parse().expect("--vram-gib")
                    }
                    other => panic!("unknown estimate-vram flag: {other}"),
                }
                i += 1;
            }
            let cfg = preset_config(
                preset,
                arch,
                seq_len.max(if curriculum { 4096 } else { 1 }),
                vstack,
                mhc_ortho,
                bounded_relu2,
                fine_moe_top4,
                hybrid_deltanet,
                loop_core,
                loop_passes,
            );
            let spec = PlanSpec {
                cfg,
                optim,
                precision,
                micro_batch,
                accum,
                seq_len,
                ce_chunk,
                grad_ckpt,
                target_vram_gib,
            };
            if curriculum {
                let (peak, phases) = estimate_curriculum_vram_budget(&spec);
                for (phase_seq, est) in &phases {
                    println!("=== Curriculum phase seq={phase_seq} ===");
                    println!("{est}\n");
                }
                println!("=== Curriculum worst-case peak ===");
                println!("{peak}");
            } else {
                let est = estimate_vram_budget(&spec);
                println!("{est}");
            }
        }
        "compare-runs" => {
            let mut out_dir: Option<PathBuf> = None;
            let mut runs: Vec<(String, PathBuf)> = Vec::new();
            let mut i = 1usize;
            while i < args.len() {
                let flag = args[i].as_str();
                let next = |idx: &mut usize, name: &str| -> String {
                    *idx += 1;
                    args.get(*idx)
                        .cloned()
                        .unwrap_or_else(|| panic!("missing value for {name}"))
                };
                match flag {
                    "--out" => out_dir = Some(PathBuf::from(next(&mut i, "--out"))),
                    "--run" => {
                        let spec = next(&mut i, "--run");
                        let (name, dir) = spec.split_once('=').expect("expected --run NAME=DIR");
                        runs.push((name.to_owned(), PathBuf::from(dir)));
                    }
                    other => panic!("unknown compare-runs flag: {other}"),
                }
                i += 1;
            }
            let out_dir = out_dir
                .expect("usage: compare-runs --out OUT_DIR --run NAME=DIR [--run NAME2=DIR2 ...]");
            let rep = compare_run_dirs(&runs, &out_dir).expect("compare-runs failed");
            println!("{}", rep.markdown);
            println!(
                "Wrote {} and SVG charts in {}",
                rep.markdown_path.display(),
                out_dir.display()
            );
        }
        "diagnose" => {
            let mut ckpt: Option<PathBuf> = None;
            let mut preset = Preset::Arena25M;
            let mut arch = ArchMode::Full;
            let mut vstack = false;
            let mut mhc_ortho = false;
            let mut bounded_relu2 = false;
            let mut fine_moe_top4 = false;
            let mut hybrid_deltanet = false;
            let mut loop_core = false;
            let mut loop_passes = 1usize;
            let mut seq_len = 128usize;
            let mut as_json = false;
            let mut i = 1usize;
            while i < args.len() {
                let flag = args[i].as_str();
                let next = |idx: &mut usize, name: &str| -> String {
                    *idx += 1;
                    args.get(*idx)
                        .cloned()
                        .unwrap_or_else(|| panic!("missing value for {name}"))
                };
                match flag {
                    "--ckpt" | "--checkpoint" => ckpt = Some(PathBuf::from(next(&mut i, flag))),
                    "--preset" => preset = parse_preset(&next(&mut i, "--preset")),
                    "--arch" => arch = parse_arch(&next(&mut i, "--arch")),
                    "--vstack" => vstack = true,
                    "--mhc-ortho" => mhc_ortho = true,
                    "--bounded-relu2" => bounded_relu2 = true,
                    "--fine-moe-top4" => fine_moe_top4 = true,
                    "--hybrid-deltanet" => hybrid_deltanet = true,
                    "--loop-core" => {
                        loop_core = true;
                        loop_passes = loop_passes.max(2);
                    }
                    "--loop-passes" => {
                        loop_passes = next(&mut i, "--loop-passes")
                            .parse()
                            .expect("--loop-passes usize");
                        loop_core = loop_passes > 1;
                    }
                    "--seq" => seq_len = next(&mut i, "--seq").parse().expect("--seq"),
                    "--json" => as_json = true,
                    other => panic!("unknown diagnose flag: {other}"),
                }
                i += 1;
            }
            let ckpt = ckpt.expect(
                "usage: diagnose --ckpt MODEL.kbin [--preset mini|arena25m|arena25m-v4|flagship510m|flagship510m-v4] [--vstack] [--mhc-ortho] [--bounded-relu2] [--fine-moe-top4] [--hybrid-deltanet] [--loop-core] [--loop-passes N] [--json]",
            );
            let cfg = preset_config(
                preset,
                arch,
                seq_len,
                vstack,
                mhc_ortho,
                bounded_relu2,
                fine_moe_top4,
                hybrid_deltanet,
                loop_core,
                loop_passes,
            );
            let dev = Device::flex();
            let rep =
                diagnostics::audit_kbin_health(&ckpt, &cfg, None, &dev).expect("diagnose failed");
            if as_json {
                println!("{}", rep.to_json());
            } else {
                println!("{rep}");
            }
        }
        "v4-blueprint" => {
            println!("{}", v4_blueprint::format_v3_vs_v4_comparison());
        }
        "mup-plan" => {
            let mut src = Preset::Arena25M;
            let mut dst = Preset::Flagship510M;
            let mut src_tok = 32_768usize;
            let mut dst_tok = 32_768usize;
            let mut i = 1usize;
            while i < args.len() {
                let flag = args[i].as_str();
                let next = |idx: &mut usize, name: &str| -> String {
                    *idx += 1;
                    args.get(*idx)
                        .cloned()
                        .unwrap_or_else(|| panic!("missing value for {name}"))
                };
                match flag {
                    "--source" => src = parse_preset(&next(&mut i, "--source")),
                    "--target" => dst = parse_preset(&next(&mut i, "--target")),
                    "--source-tokens" => src_tok = next(&mut i, flag).parse().expect(flag),
                    "--target-tokens" => dst_tok = next(&mut i, flag).parse().expect(flag),
                    other => panic!("unknown mup-plan flag: {other}"),
                }
                i += 1;
            }
            let make_cfg = |p| match p {
                Preset::Mini => ("Mini", KoraConfig::mini(ArchMode::Full)),
                Preset::Arena25M => ("Arena25M", KoraConfig::arena_25m(ArchMode::Full, 1024)),
                Preset::Arena25MV4 => (
                    "Arena25M-v4",
                    KoraConfig::arena_25m_v4(ArchMode::Full, 1024),
                ),
                Preset::Flagship510M => (
                    "Flagship510M",
                    KoraConfig::flagship_510m(ArchMode::Full, 4096),
                ),
                Preset::Flagship510MV4 => (
                    "Flagship510M-v4",
                    KoraConfig::flagship_510m_v4(ArchMode::Full, 4096),
                ),
            };
            let (sn, sc) = make_cfg(src);
            let (dn, dc) = make_cfg(dst);
            let plan = optim_v31::compute_spectral_mup_plan(sn, &sc, dn, &dc, src_tok, dst_tok);
            println!("{plan}");
        }
        "probe" => {
            let device = init_device(DeviceChoice::Vulkan, None);
            bench::probe_device(&device);
        }
        "bench" => {
            let device = init_device(DeviceChoice::Vulkan, None);
            bench::probe_device(&device);
            bench::run_gemm_ceiling(&device);
        }
        "train" => {
            let (mut targs, dev_choice, tasks_max, precision_auto) = parse_train_args(&args[1..]);
            let device = init_device(dev_choice, tasks_max);
            if precision_auto {
                targs.precision = Some(AmpPrecision::resolve_auto(&device));
            }
            train::run_train(device, targs);
        }
        other => {
            eprintln!(
                "Unknown command: {other}.\nUse: audit | audit-posttrain | audit-posttrain-cli | parity | optim-parity | vstack-parity | koraflash-parity | export-kora2 | export-kora2-posttrain | eval-4domain | generate | chat | serve | train-koraflash | train-sft | train-rlvr | inspect-kora2 | diff-kbin | audit-corpus | plot-run | estimate-vram | compare-runs | diagnose | v4-blueprint | mup-plan | probe | bench | train [flags]"
            );
            std::process::exit(2);
        }
    }
}
