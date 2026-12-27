//! Cross-module checks on Burn Flex. No network listener or dataset is required.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use burn::config::Config;
use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::{GradientsParams, SgdConfig};
use burn::serde::{Deserialize, Serialize};
use burn::tensor::{Device, Int, Tensor, TensorData};
use kora_rs_burn::config::{AmpPrecision, ArchMode, KoraConfig};
use kora_rs_burn::dynamics::KoraLoadStates;
use kora_rs_burn::eval::{EvalPackingMode, HeldoutDomain, HeldoutEval4Domain};
use kora_rs_burn::generate::{BpeTokenizer, GenerateConfig, KoraGenerator};
use kora_rs_burn::kbin;
use kora_rs_burn::kora2_export::Kora2Mode;
use kora_rs_burn::kora2_posttrain_export::export_kora2_with_posttrain;
use kora_rs_burn::kv_cache::{KoraKvCache, KvCachedGenerator};
use kora_rs_burn::layers::{DocumentLayout, RopeTable};
use kora_rs_burn::model::{ForwardInfo, KoraModel};
use kora_rs_burn::optim_kora::{DynamicGradScaler, KoraSchedule, Optim510M};
use kora_rs_burn::planner::{self, PlanSpec};
use kora_rs_burn::posttrain::{self, KoraFlash, MtpHead};
use kora_rs_burn::server::{self, ChatMessage, CompletionResult, InferenceEngine, SamplingParams};
use kora_rs_burn::telemetry::{
    self, Eval4DomainMetric, RunLogger, RunSeries, RunSummary, StepMetric, SvgTheme,
};
use kora_rs_burn::tools;
use kora_rs_burn::train::OptimMode;

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("kora-{label}-{}-{stamp}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let result = fs::remove_dir_all(&self.0);
        if !std::thread::panicking() {
            result.expect("remove test directory");
        }
    }
}

fn tokens(ids: &[u32], dev: &Device) -> Tensor<2, Int> {
    let data = ids.iter().map(|&id| id as i32).collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(data, [1, ids.len()]), dev)
}

struct Net {
    cfg: KoraConfig,
    dev: Device,
    rope: RopeTable,
    model: KoraModel,
    loads: KoraLoadStates,
}

impl Net {
    fn new(cfg: KoraConfig, dev: Device) -> Self {
        dev.seed(4829);
        Self {
            rope: RopeTable::new(&cfg),
            model: KoraModel::new(&cfg, &dev),
            loads: KoraLoadStates::new(&cfg, &dev),
            cfg,
            dev,
        }
    }

    fn layout(&self, x: &[u32], y: &[u32]) -> DocumentLayout {
        DocumentLayout::build(
            x,
            y,
            1,
            x.len(),
            self.cfg.bos_id,
            self.cfg.vocab as u32,
            &self.rope,
            &self.dev,
        )
    }

    fn checked_loss(&self, x: &[u32], y: &[u32]) -> (Tensor<1>, ForwardInfo, Tensor<1>) {
        let layout = self.layout(x, y);
        let (loss, info) = self.model.forward_loss(
            tokens(x, &self.dev),
            tokens(y, &self.dev),
            y,
            &layout,
            &self.loads,
            None,
            0.0,
            3,
            true,
            false,
        );
        let total: f32 = loss.clone().into_scalar();
        let mix: f32 = info.mix_nll.clone().into_scalar();
        let base: f32 = info.base_nll.clone().into_scalar();
        assert!(
            [total, mix, base].into_iter().all(f32::is_finite),
            "x={x:?}, y={y:?}"
        );
        if y.iter().all(|&id| id == self.cfg.bos_id) {
            assert_eq!([total, mix, base], [0.0; 3]);
        } else {
            assert!(total > 0.0);
        }
        // The first input has no predecessor. BOS cannot serve as a copy source.
        if x[1..].iter().all(|&id| id == self.cfg.bos_id) {
            assert_eq!(mix, base, "copy enabled without a source for {x:?}");
        }
        (loss, info, layout.valid_f.sum())
    }

    fn backward(&self, x: &[u32], y: &[u32]) -> (GradientsParams, ForwardInfo, Tensor<1>) {
        let (loss, info, valid) = self.checked_loss(x, y);
        let grads = GradientsParams::from_grads(loss.backward(), &self.model);
        (grads, info, valid)
    }

    fn train_step(
        mut self,
        step: usize,
        stream: &[u32],
        optim: &mut Optim510M,
        scaler: Option<&mut DynamicGradScaler>,
    ) -> Self {
        let rates = optim.prepare(step);
        rates.apply_regularizers(&mut self.model, &self.cfg);
        let x = &stream[..stream.len() - 1];
        let y = &stream[1..];
        let (grads, info, valid) = if let Some(scaler) = scaler {
            let (loss, info, valid) = self.checked_loss(x, y);
            let scaled = loss.clone().mul_scalar(scaler.scale);
            let mut grads = GradientsParams::from_grads(scaled.backward(), &self.model);
            assert!(scaler.unscale_with_loss(
                &self.model,
                &mut grads,
                loss,
                Some(optim),
                &self.dev
            ));
            (grads, info, valid)
        } else {
            self.backward(x, y)
        };
        let (updated, norms) = optim.step(
            rates,
            self.model,
            grads,
            &mut self.loads,
            &info.moe_counts,
            &info.sem_counts,
            &info.sem_gate_valid_sums,
            valid,
            &self.dev,
        );
        self.model = updated;
        for norm in norms {
            assert!(norm.into_scalar::<f32>().is_finite());
        }
        self
    }

    fn pretrain(mut self, steps: usize) -> Self {
        let stream = [0, 12, 19, 12, 19, 0, 22, 23, 24, 22, 23, 24, 25];
        let schedule = KoraSchedule::new(20, stream.len() - 1, true);
        let mut optim = Optim510M::new(&self.model, &self.cfg, schedule, &self.dev);
        for step in 1..=steps {
            self = self.train_step(step, &stream, &mut optim, None);
        }
        assert_eq!(optim.completed, steps);
        self
    }
}

#[test]
fn edge_sequence_lengths_and_bos_patterns() {
    // At T=1 there is no key lag. Check every gradient actually produced,
    // including individual NaNs that a maximum reduction could discard.
    struct Check<'a> {
        grads: &'a GradientsParams,
        seen: usize,
        nonzero: bool,
    }
    impl ModuleVisitor for Check<'_> {
        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
            if let Some(g) = self.grads.get::<D>(p.id) {
                self.seen += 1;
                let values = g.into_data().try_to_vec::<f32>().unwrap();
                assert!(values.iter().all(|v| v.is_finite()), "gradient {:?}", p.id);
                self.nonzero |= values.iter().any(|&v| v != 0.0);
            }
        }
    }

    for vstack in [false, true] {
        let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(vstack);
        let net = Net::new(cfg, Device::flex().autodiff());
        for t in [1, 2, 3, 4, 17] {
            let mut empty_sources = vec![0; t];
            empty_sources[0] = 9;
            let consecutive = [0, 0, 11, 12, 11].into_iter().cycle().take(t).collect();
            for (x, last) in [
                (vec![0; t], 0),
                (vec![11; t], 11),
                (consecutive, 12),
                (empty_sources, 10),
            ] {
                let mut y = x[1..].to_vec();
                y.push(last);
                let (grads, _, _) = net.backward(&x, &y);
                assert!(grads.get::<2>(net.model.emb.id).is_some());
                let mut check = Check {
                    grads: &grads,
                    seen: 0,
                    nonzero: false,
                };
                net.model.visit(&mut check);
                assert_eq!(check.seen, grads.len());
                assert_eq!(check.nonzero, last != 0, "vstack={vstack}, x={x:?}");
            }
        }
    }
}

#[test]
fn arena25m_base_and_vstack_exact_census_and_single_step() {
    for vstack in [false, true] {
        let cfg = KoraConfig::arena_25m(ArchMode::Full, 16).with_vstack(vstack);
        assert_eq!(
            (cfg.output_vocab, cfg.vocab, cfg.bos_id),
            (16_384, 16_385, 16_384)
        );
        let net = Net::new(cfg, Device::flex().autodiff());
        let counts = net.model.census();
        assert_eq!(counts, net.cfg.expected_full_counts());
        assert_eq!((counts.stored, counts.active), (25_427_085, 13_630_605));
        assert_eq!(net.model.emb.dims(), [16_385, 256]);
        assert_eq!(net.model.output_vocab, 16_384);

        // Exercise both the last legal target and an ignored, input-only BOS.
        let bos = net.cfg.bos_id;
        let x = [bos, 16_383, bos, 9];
        let (grads, _, valid) = net.backward(&x, &[16_383, bos, 9, 10]);
        assert_eq!(valid.into_scalar::<f32>(), 3.0);
        let row = |model: &KoraModel| {
            model
                .emb
                .val()
                .slice([16_383..16_384, 0..256])
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        };
        let before = row(&net.model);
        // A stateless full-model update keeps this census check small on CPU.
        let updated = SgdConfig::new().init().step(1e-3, net.model, grads);
        assert_ne!(before, row(&updated));
        let (probs, copy) = KoraGenerator::next_token_probs(
            &updated, &net.loads, &net.cfg, &net.rope, &x, false, &net.dev,
        );
        assert_eq!(probs.len(), bos as usize);
        assert!(probs.iter().all(|&p| p.is_finite() && p >= 0.0));
        assert!((probs.iter().map(|&p| f64::from(p)).sum::<f64>() - 1.0).abs() < 1e-4);
        assert!((0.0..=1.0).contains(&copy));
    }
}

#[test]
fn pretrain_to_stage2_to_kora2_q4_inspect_pipeline() {
    let dir = Scratch::new("stage2");
    let path = dir.0.join("joint.kora2");
    let net = Net::new(KoraConfig::mini(ArchMode::Full), Device::flex().autodiff()).pretrain(2);
    let mtp = MtpHead::new(&net.cfg, &net.dev);
    let flash = KoraFlash::new(&net.cfg, &net.dev);
    let x = [0, 12, 19, 12];
    let y = [12, 19, 12, 19];
    let layout = net.layout(&x, &y);
    let ids = tokens(&x, &net.dev);
    let (h, taps) = net
        .model
        .forward_taps(ids.clone(), &layout, &net.loads, false);
    let emb = burn::tensor::module::embedding(net.model.emb.val(), ids);
    let hidden = mtp.forward(h, emb, &layout, false);
    let anchors = posttrain::eligible_koraflash_anchors(&x, &y, &layout);
    let logits = flash.forward_anchors(
        &taps,
        &anchors,
        &layout,
        net.model.emb.val(),
        &net.rope,
        false,
    );
    assert_eq!(hidden.dims(), [1, x.len(), net.cfg.d]);
    assert_eq!(logits.dims(), [3, net.cfg.output_vocab]);
    for data in [hidden.into_data(), logits.into_data()] {
        let values = data.try_to_vec::<f32>().unwrap();
        assert!(values.into_iter().all(f32::is_finite));
    }
    let bytes = export_kora2_with_posttrain(
        &net.model,
        &net.loads,
        &net.cfg,
        Some(&mtp),
        Some(&flash),
        Kora2Mode::Q4_0,
        &path,
    )
    .unwrap();
    let report = tools::inspect_kora2(&path).unwrap();
    assert_eq!(report.file_bytes, bytes as u64);
    assert_eq!(report.mode, "Q4_0");
    let counts = &report.dtype_counts;
    assert!(counts.iter().any(|(t, n, _)| t == "Q4_0" && *n > 0));
    assert!(report.header_json.contains("\"mtp.fuse.weight\""));
    assert!(report.header_json.contains("\"flash.fuse.weight\""));
    assert!(report.payload_sha256_ok);
    assert!(report.crc_fail_names.is_empty());
    assert_eq!(report.crc_ok_count, report.tensor_count);
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
    drop(dir);
    assert!(!path.try_exists().unwrap());
}

struct LiveEngine {
    net: Net,
    tokenizer: BpeTokenizer,
    cache: Option<KoraKvCache>,
    reused: usize,
    last: Option<CompletionResult>,
}

impl InferenceEngine for LiveEngine {
    fn model_name(&self) -> &str {
        "kora-mini"
    }

    fn complete_text(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
    ) -> Result<CompletionResult, String> {
        self.stream_text(prompt, params, &mut |_| true)
    }

    fn stream_text(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
        on_chunk: &mut dyn FnMut(&str) -> bool,
    ) -> Result<CompletionResult, String> {
        let net = &self.net;
        let mut ids = self.tokenizer.try_encode(prompt)?;
        if ids.first() != Some(&net.cfg.bos_id) {
            ids.insert(0, net.cfg.bos_id);
        }
        let sampling = GenerateConfig {
            max_new_tokens: params.max_tokens,
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            seed: params.seed,
            ..GenerateConfig::default()
        };
        let start = Instant::now();
        let out = if let Some(cache) = &mut self.cache {
            // Measure reuse before generate_with_cache sees the fully scored prompt.
            (_, _, self.reused) = cache.prefill_or_continue(
                &net.model, &net.loads, &net.cfg, &net.rope, &ids, false, &net.dev,
            );
            KvCachedGenerator::generate_with_cache(
                cache,
                &net.model,
                &net.loads,
                &net.cfg,
                &net.rope,
                &ids,
                &sampling,
                false,
                &net.dev,
                |id, _| on_chunk(&self.tokenizer.decode(&[id])),
            )
        } else {
            KoraGenerator::generate(
                &net.model, &net.loads, &net.cfg, &net.rope, &ids, &sampling, false, &net.dev,
            )
        };
        assert!((0.0..=1.0).contains(&out.mean_copy_weight));
        let text = self.tokenizer.decode(&out.generated_ids);
        if self.cache.is_none() {
            on_chunk(&text);
        }
        let result = CompletionResult {
            text,
            prompt_tokens: ids.len(),
            completion_tokens: out.generated_ids.len(),
            mean_copy_weight: out.mean_copy_weight,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            finish_reason: "length".into(),
        };
        self.last = Some(result.clone());
        Ok(result)
    }

    fn complete_chat(
        &mut self,
        messages: &[ChatMessage],
        params: &SamplingParams,
    ) -> Result<CompletionResult, String> {
        self.complete_text(&server::format_chatml_prompt(messages)?, params)
    }

    fn stream_chat(
        &mut self,
        messages: &[ChatMessage],
        params: &SamplingParams,
        on_chunk: &mut dyn FnMut(&str) -> bool,
    ) -> Result<CompletionResult, String> {
        self.stream_text(&server::format_chatml_prompt(messages)?, params, on_chunk)
    }
}

// Use Burn's JSON decoder independently of the server's request/response codec.
#[derive(Debug, Serialize, Deserialize)]
#[serde(crate = "burn::serde")]
struct Choice {
    text: Option<String>,
    message: Option<BTreeMap<String, String>>,
    delta: Option<BTreeMap<String, String>>,
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(crate = "burn::serde", default)]
struct Response {
    status: String,
    model: String,
    object: String,
    data: Vec<BTreeMap<String, String>>,
    choices: Vec<Choice>,
    usage: BTreeMap<String, usize>,
    kora: BTreeMap<String, f64>,
}

impl Config for Response {}

fn http_reply(engine: &mut LiveEngine, route: &str, body: &str) -> String {
    let raw = format!(
        "{route} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let reply = String::from_utf8(server::handle_http_request(raw.as_bytes(), engine)).unwrap();
    assert_eq!(reply.lines().next(), Some("HTTP/1.1 200 OK"), "{reply}");
    reply
}

fn request(engine: &mut LiveEngine, route: &str, body: &str) -> Response {
    let reply = http_reply(engine, route, body);
    let (headers, json) = reply.split_once("\r\n\r\n").unwrap();
    assert!(headers.contains("Content-Type: application/json"));
    let length = format!("Content-Length: {}", json.len());
    assert!(headers.lines().any(|line| line == length));
    Response::load_binary(json.as_bytes()).expect("valid HTTP JSON response")
}

#[test]
fn live_engine_openai_http_chat_and_completions() {
    let mut engine = LiveEngine {
        net: Net::new(KoraConfig::mini(ArchMode::Full), Device::flex()),
        tokenizer: BpeTokenizer::mini_ascii(),
        cache: None,
        reused: 0,
        last: None,
    };
    let health = request(&mut engine, "GET /health", "");
    assert_eq!(health.status, "ok");
    assert_eq!(health.model, engine.model_name());
    let models = request(&mut engine, "GET /v1/models", "");
    assert_eq!(models.object, "list");
    assert_eq!(models.data.len(), 1);
    assert_eq!(models.data[0]["id"], engine.model_name());
    assert!(engine.last.is_none());

    for (route, body, kind) in [
        (
            "POST /v1/chat/completions",
            r#"{"model":"kora-mini","messages":[{"role":"user","content":"Hi"}],"max_tokens":3,"temperature":2,"seed":4829}"#,
            "chat.completion",
        ),
        (
            "POST /v1/completions",
            r#"{"model":"kora-mini","prompt":"Hi","max_tokens":3,"temperature":2,"seed":4829}"#,
            "text_completion",
        ),
    ] {
        let reply = request(&mut engine, route, body);
        let generated = engine.last.take().expect("generator was called");
        assert_eq!(reply.model, engine.model_name());
        assert_eq!(reply.object, kind);
        assert_eq!(reply.choices.len(), 1);
        let choice = &reply.choices[0];
        let text = if kind == "chat.completion" {
            let message = choice.message.as_ref().unwrap();
            assert_eq!(message["role"], "assistant");
            &message["content"]
        } else {
            choice.text.as_ref().unwrap()
        };
        assert!(!text.is_empty());
        assert_eq!(text, &generated.text);
        assert_eq!(choice.finish_reason.as_deref(), Some("length"));
        assert_eq!(reply.usage["prompt_tokens"], generated.prompt_tokens);
        assert_eq!(reply.usage["completion_tokens"], 3);
        assert_eq!(reply.usage["total_tokens"], generated.prompt_tokens + 3);
        let weight = reply.kora["mean_copy_weight"];
        assert!(weight.is_finite());
        assert_eq!(weight as f32, generated.mean_copy_weight);
    }
}

#[test]
fn kv_cache_multi_turn_prefix_reuse_and_sse_streaming() {
    #[derive(Debug, Serialize, Deserialize)]
    #[serde(crate = "burn::serde")]
    struct JsonString(String);
    impl Config for JsonString {}
    let quote = |s: &str| burn::config::config_to_json(&JsonString(s.into()));

    let net = Net::new(
        KoraConfig::mini(ArchMode::Full).with_vstack(true),
        Device::flex(),
    );
    let mut engine = LiveEngine {
        cache: Some(KoraKvCache::new(&net.cfg, &net.dev)),
        net,
        tokenizer: BpeTokenizer::mini_ascii(),
        reused: 0,
        last: None,
    };
    let sampling = GenerateConfig {
        max_new_tokens: 3,
        temperature: 2.0,
        seed: 4829,
        ..GenerateConfig::default()
    };
    for (route, kind) in [
        ("POST /v1/chat/completions", "chat.completion.chunk"),
        ("POST /v1/completions", "text_completion"),
    ] {
        let chat = kind == "chat.completion.chunk";
        engine.cache.as_mut().unwrap().reset();
        let mut prompt = String::from("<|bos|><|user|>Hi<|end|><|assistant|>");
        let mut messages = String::from(r#"{"role":"user","content":"Hi"}"#);
        for turn in 1..=2 {
            let input = if chat {
                format!(r#""messages":[{messages}]"#)
            } else {
                format!(r#""prompt":{}"#, quote(&prompt))
            };
            let body =
                format!(r#"{{{input},"stream":true,"max_tokens":3,"temperature":2,"seed":4829}}"#);
            let prefix = engine.cache.as_ref().unwrap().len();
            let reply = http_reply(&mut engine, route, &body);
            assert_eq!(engine.reused, prefix);
            if turn == 2 {
                assert!(engine.reused > 0, "{route}");
            }
            let (headers, events) = reply.split_once("\r\n\r\n").unwrap();
            assert!(headers.contains("Content-Type: text/event-stream"));
            let frames = events
                .strip_suffix("\n\ndata: [DONE]\n\n")
                .expect("SSE terminator");
            let parse = |frame: &str| {
                let json = frame.strip_prefix("data: ").expect("SSE data field");
                let chunk = Response::load_binary(json.as_bytes()).expect("valid SSE JSON");
                assert_eq!(chunk.model, engine.model_name());
                assert_eq!(chunk.object, kind);
                assert_eq!(chunk.choices.len(), 1);
                chunk
            };
            let (content, finish) = frames.rsplit_once("\n\n").expect("final SSE chunk");
            let end = parse(finish);
            let mut chunks = content.split("\n\n").map(parse);
            if chat {
                let role = chunks.next().unwrap();
                assert_eq!(role.choices[0].delta.as_ref().unwrap()["role"], "assistant");
                assert!(end.choices[0].delta.as_ref().unwrap().is_empty());
            } else {
                assert_eq!(end.choices[0].text.as_deref(), Some(""));
            }
            assert_eq!(end.choices[0].finish_reason.as_deref(), Some("length"));
            assert_eq!(end.usage["completion_tokens"], sampling.max_new_tokens);
            let mut text = String::new();
            let mut fragments = 0;
            for chunk in chunks {
                let choice = &chunk.choices[0];
                assert!(choice.finish_reason.is_none());
                let fragment = if chat {
                    &choice.delta.as_ref().unwrap()["content"]
                } else {
                    choice.text.as_ref().unwrap()
                };
                assert!(!fragment.is_empty());
                fragments += 1;
                text.push_str(fragment);
            }
            assert!(fragments > 1, "expected incremental output");
            let ids = engine.tokenizer.encode(&prompt);
            assert_eq!(end.usage["prompt_tokens"], ids.len());
            assert_eq!(
                end.usage["total_tokens"],
                ids.len() + sampling.max_new_tokens
            );
            let net = &engine.net;
            let reference = KoraGenerator::generate(
                &net.model, &net.loads, &net.cfg, &net.rope, &ids, &sampling, false, &net.dev,
            );
            assert_eq!(text, engine.last.take().unwrap().text);
            assert_eq!(text, engine.tokenizer.decode(&reference.generated_ids));
            // The final sample is only scored when the next user turn arrives.
            assert_eq!(
                engine.cache.as_ref().unwrap().window(),
                &reference.ids[..reference.ids.len() - 1]
            );
            if turn == 1 {
                prompt.push_str(&format!("{text}<|end|><|user|>Why?<|end|><|assistant|>"));
                messages.push_str(&format!(
                    r#",{{"role":"assistant","content":{}}},{{"role":"user","content":"Why?"}}"#,
                    quote(&text)
                ));
            }
        }
    }
}

// The renderer emits a restricted XML vocabulary with double-quoted attributes.
fn check_svg(svg: &str, background: &str) {
    assert!(svg.is_ascii() && !svg.contains("NaN"));
    assert!(svg.starts_with(r#"<svg xmlns="http://www.w3.org/2000/svg""#));
    assert!(svg.trim_end().ends_with("</svg>"));
    assert!(svg.contains(&format!("fill=\"{background}\"")));
    assert!(svg.contains("&amp;"));
    let entities = ["amp;", "lt;", "gt;", "quot;", "apos;"];
    for entity in svg.split('&').skip(1) {
        assert!(entities.iter().any(|e| entity.starts_with(e)));
    }
    let mut stack = Vec::new();
    for part in svg.split('<').skip(1) {
        let (tag, text) = part.split_once('>').expect("unterminated SVG element");
        assert!(!text.contains('>'));
        if let Some(close) = tag.strip_prefix('/') {
            assert_eq!(stack.pop(), Some(close));
            continue;
        }
        let open = tag.trim_end_matches('/');
        let (name, mut attrs) = open.split_once(' ').unwrap_or((open, ""));
        assert!(matches!(
            name,
            "svg" | "title" | "desc" | "text" | "rect" | "circle" | "path"
        ));
        assert_eq!(stack.is_empty(), name == "svg");
        let mut keys = std::collections::BTreeSet::new();
        while !attrs.is_empty() {
            let (key, value) = attrs.split_once("=\"").expect("quoted attribute");
            assert!(!key.is_empty() && key.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-'));
            assert!(keys.insert(key), "duplicate attribute {key}");
            let (_, rest) = value.split_once('"').expect("unterminated attribute");
            assert!(rest.is_empty() || rest.starts_with(' '));
            attrs = rest.trim_start();
        }
        if !tag.ends_with('/') {
            stack.push(name);
        }
    }
    assert!(stack.is_empty());
}

#[test]
fn telemetry_jsonl_to_dual_theme_svg_pipeline() {
    let dir = Scratch::new("telemetry");
    let mut logger = RunLogger::create(&dir.0, "Mini", r#"{"seed":4829}"#).unwrap();
    let samples: Vec<_> = (1..=6)
        .map(|step| StepMetric {
            step,
            phase: "stable".into(),
            tokens_seen: step as u64 * 1024,
            mix_nll: 3.0 - step as f64 * 0.1,
            base_nll: 3.1 - step as f64 * 0.1,
            bpb: 1.2 - step as f64 * 0.01,
            sigreg: 0.001,
            step_ms: 20.0 + step as f64,
            tok_per_sec: 1_024_000.0 / (20.0 + step as f64),
            lr: 0.0004,
            amp_scale: 1.0,
            zclip_norms: [0.2, 0.3, 0.4, 0.5],
        })
        .collect();
    let evals = [3, 6].map(|step| {
        let bpb = samples[step - 1].bpb;
        Eval4DomainMetric {
            step,
            tokens_seen: samples[step - 1].tokens_seen,
            seq_len: 128,
            en_bpb: bpb,
            cosmo_bpb: bpb + 0.1,
            code_bpb: bpb - 0.2,
            wiki_bpb: bpb + 0.4,
            mix_bpb: bpb - 0.02,
            copy_gain_mix_bpb: 0.02,
            copy_gain_wiki_bpb: 0.01,
            candidate: "raw".into(),
        }
    });
    for sample in &samples {
        logger.log_step(sample).unwrap();
    }
    for eval in &evals {
        logger.log_eval(eval).unwrap();
    }
    drop(logger);
    let steps = telemetry::load_step_metrics(&dir.0.join("metrics.jsonl")).unwrap();
    let heldout = telemetry::load_eval_metrics(&dir.0.join("eval.jsonl")).unwrap();
    assert_eq!(steps, samples);
    assert_eq!(heldout, evals);
    let bars = [("Mini".into(), steps.last().unwrap().tok_per_sec)];
    let series = [RunSeries::new("Mini", steps).with_ema(0.5)];
    let comparison: Vec<_> = heldout
        .into_iter()
        .map(|e| (format!("Step {}", e.step), e))
        .collect();
    let render = |theme| {
        [
            telemetry::render_bpb_curve_svg(&series, "Training & loss", "Mini", theme),
            telemetry::render_4domain_comparison_svg(&comparison, "Mix & Wiki", theme),
            telemetry::render_throughput_svg(&bars, "Speed & throughput", "tok/s", theme),
        ]
    };
    let dark = render(SvgTheme::Dark);
    let light = render(SvgTheme::Light);
    for (i, stem) in ["curve", "domains", "speed"].into_iter().enumerate() {
        let (d, l) = telemetry::write_dual_theme_svgs(&dir.0, stem, &dark[i], &light[i]).unwrap();
        for (file, expected, color) in [(d, &dark[i], "#0D1117"), (l, &light[i], "#FFFFFF")] {
            let svg = fs::read_to_string(file).unwrap();
            assert_eq!(&svg, expected);
            check_svg(&svg, color);
        }
    }
}

#[test]
fn vram_planner_and_multi_run_comparison_end_to_end() {
    let plan = PlanSpec {
        cfg: KoraConfig::arena_25m(ArchMode::Full, 1024).with_vstack(false),
        optim: OptimMode::Kora,
        precision: AmpPrecision::F16,
        micro_batch: 8,
        accum: 4,
        seq_len: 1024,
        ce_chunk: 1024,
        grad_ckpt: false,
        target_vram_gib: 24.0,
    };
    let arena = planner::estimate_vram_budget(&plan);
    assert!(arena.fits && arena.headroom_gib > 0.0);
    assert_eq!(arena.tokens_per_step, 32_768);
    assert_eq!(arena.compute_weights_bytes, 25_427_085 * 2);
    let flagship = planner::estimate_vram_budget(&PlanSpec {
        cfg: KoraConfig::flagship_510m(ArchMode::Full, 4096),
        micro_batch: 1,
        accum: 1,
        seq_len: 4096,
        ..plan
    });
    assert_eq!(flagship.tokens_per_step, 4096);
    assert!(!flagship.fits && flagship.headroom_gib < 0.0);
    assert!(flagship.recommendation.contains("--grad-ckpt"));

    let dir = Scratch::new("run-comparison");
    let tokens = arena.tokens_per_step as u64;
    let runs = [
        ("Baseline", 1.125, 32_768.0),
        ("Tuned & averaged", 1.0, 49_152.0),
    ]
    .map(|(name, bpb, rate)| {
        let path = dir.0.join(name);
        let mut logger = RunLogger::create(&path, name, r#"{"seq_len":1024}"#).unwrap();
        for step in 1..=2 {
            let speed = if step == 1 { rate / 2.0 } else { rate };
            logger
                .log_step(&StepMetric {
                    step,
                    phase: "cosine".into(),
                    tokens_seen: step as u64 * tokens,
                    bpb: bpb + (2 - step) as f64 * 0.125,
                    step_ms: 1000.0 * tokens as f64 / speed,
                    tok_per_sec: speed,
                    ..StepMetric::default()
                })
                .unwrap();
        }
        let eval = Eval4DomainMetric {
            step: 2,
            tokens_seen: 2 * tokens,
            seq_len: 1024,
            en_bpb: bpb,
            cosmo_bpb: bpb + 0.1,
            code_bpb: bpb - 0.2,
            wiki_bpb: bpb + 0.3,
            mix_bpb: bpb - 0.02,
            copy_gain_mix_bpb: 0.02,
            copy_gain_wiki_bpb: 0.01,
            candidate: "raw".into(),
        };
        logger.log_eval(&eval).unwrap();
        // The baseline relies on eval.jsonl. The second summary adds a better candidate.
        let best_eval = (name != "Baseline").then(|| Eval4DomainMetric {
            mix_bpb: eval.mix_bpb - 0.01,
            en_bpb: eval.en_bpb - 0.01,
            cosmo_bpb: eval.cosmo_bpb - 0.01,
            code_bpb: eval.code_bpb - 0.01,
            candidate: "tri_linear".into(),
            ..eval
        });
        logger
            .write_summary(&RunSummary {
                steps: 2,
                tokens_seen: 2 * tokens,
                elapsed_secs: 3.0 * tokens as f64 / rate,
                avg_tok_per_sec: rate,
                final_bpb: Some(bpb),
                best_eval,
            })
            .unwrap();
        (name.to_owned(), path)
    });
    let out = dir.0.join("report");
    let report = planner::compare_run_dirs(&runs, &out).unwrap();
    assert_eq!(report.entries.len(), 2);
    assert_eq!(report.entries[0].avg_tok_per_sec, 32_768.0);
    assert_eq!(report.entries[1].avg_tok_per_sec, 49_152.0);
    assert_eq!(report.markdown_path, out.join("comparison.md"));
    let md = fs::read_to_string(&report.markdown_path).unwrap();
    assert_eq!(md, report.markdown);
    assert!(md.is_ascii() && !md.contains("NaN"));
    for label in [
        "Baseline | Raw",
        "Tri-SWA linear",
        "1.5000x",
        "-0.125000",
        "-0.135000",
    ] {
        assert!(md.contains(label), "missing {label}");
    }
    for stem in ["bpb", "throughput", "eval4"] {
        for (theme, color) in [("dark", "#0D1117"), ("light", "#FFFFFF")] {
            let filename = format!("{stem}_comparison_{theme}.svg");
            assert!(md.contains(&filename));
            let svg = fs::read_to_string(out.join(filename)).unwrap();
            check_svg(&svg, color);
            assert!(svg.contains("Baseline") && svg.contains("Tuned &amp; averaged"));
        }
    }
}

#[test]
fn kbin_checkpoint_diff_zero_and_nonzero_after_step() {
    let dir = Scratch::new("checkpoints");
    let init = dir.0.join("init.kbin");
    let after = dir.0.join("after1.kbin");
    let net = Net::new(KoraConfig::mini(ArchMode::Full), Device::flex().autodiff());
    let count = kbin::save_pytorch_weights(&net.model, &net.loads, &init).unwrap();
    assert!(count > 0);
    let net = net.pretrain(1);
    assert_eq!(
        kbin::save_pytorch_weights(&net.model, &net.loads, &after).unwrap(),
        count
    );

    let same = tools::diff_kbin(&init, &init, 1).unwrap();
    let changed = tools::diff_kbin(&init, &after, count).unwrap();
    for diff in [&same, &changed] {
        assert_eq!(diff.matched, count);
        assert!(diff.only_in_a.is_empty());
        assert!(diff.only_in_b.is_empty());
        assert!(diff.shape_mismatches.is_empty());
    }
    assert_eq!(same.worst_max_abs, 0.0);
    assert!(changed.worst_max_abs.is_finite() && changed.worst_max_abs > 0.0);
    // Changes to the routing EMAs alone would not demonstrate a weight update.
    let embedding = changed
        .top_diffs
        .iter()
        .find(|d| d.name == "weight:emb.weight");
    assert!(embedding.expect("embedding diff").rmse > 0.0);
}

#[test]
fn optim510m_cosine_tri_swa_scaler_full_resume_bit_exact() {
    fn assert_bits(name: &str, expected: &[f32], actual: &[f32]) {
        assert_eq!(expected.len(), actual.len(), "{name}");
        for (i, (&a, &b)) in expected.iter().zip(actual).enumerate() {
            assert!(
                a.is_finite() && a.to_bits() == b.to_bits(),
                "{name}[{i}]: {a} vs {b}"
            );
        }
    }

    let dir = Scratch::new("cosine-resume");
    let weights = dir.0.join("weights.kbin");
    let state = dir.0.join("optim.kbin");
    let cfg = KoraConfig::mini(ArchMode::Full).with_vstack(true);
    let stream = [0, 12, 19, 12, 19, 22];
    let schedule = KoraSchedule::new_arena_cosine(4, stream.len() - 1, true);
    let run = |mut net: Net, opt: &mut Optim510M, scaler: &mut DynamicGradScaler, end: usize| {
        for step in opt.completed + 1..=end {
            net.dev.seed(9000 + step as u64);
            net = net.train_step(step, &stream, opt, Some(scaler));
        }
        assert_eq!((opt.completed, opt.swa.count), (end, end));
        net
    };
    let scaler_state = |s: &DynamicGradScaler| {
        (
            s.scale.to_bits(),
            s.good_steps,
            s.skipped_steps,
            s.growth_interval,
            s.growth_factor.to_bits(),
            s.backoff_factor.to_bits(),
            s.min_scale.to_bits(),
            s.max_scale.to_bits(),
        )
    };

    // Fork at step two so both paths share the exact same initial weights.
    let net = Net::new(cfg.clone(), Device::flex().autodiff());
    let mut opt = Optim510M::new(&net.model, &cfg, schedule.clone(), &net.dev);
    let mut scaler = DynamicGradScaler::new(64.0);
    scaler.growth_interval = 3; // The first step after resume must grow the scale.
    let net = run(net, &mut opt, &mut scaler, 2);
    let count = kbin::save_pytorch_weights(&net.model, &net.loads, &weights).unwrap();
    opt.save_state_full(&state, &[2, 10], Some(&scaler))
        .unwrap();

    let mut resumed = Net::new(cfg.clone(), Device::flex().autodiff());
    kbin::load_pytorch_weights(
        &kbin::KbinArchive::load(&weights).unwrap(),
        &mut resumed.model,
        &mut resumed.loads,
        &resumed.dev,
    );
    let mut restored = Optim510M::new(&resumed.model, &cfg, schedule, &resumed.dev);
    let mut amp = DynamicGradScaler::new(1.0);
    amp.growth_interval = scaler.growth_interval;
    let cursor = restored
        .load_state_full(&state, &resumed.dev, Some(&mut amp))
        .unwrap();
    assert_eq!(cursor, [2, 10]);
    assert_eq!((restored.completed, restored.swa.count), (2, 2));
    assert_eq!(scaler_state(&scaler), scaler_state(&amp));

    let net = run(net, &mut opt, &mut scaler, 4);
    let resumed = run(resumed, &mut restored, &mut amp, 4);
    assert_eq!(
        (scaler.scale, scaler.good_steps, scaler.skipped_steps),
        (128.0, 1, 0)
    );
    assert_eq!(scaler_state(&scaler), scaler_state(&amp));

    let expected = kbin::snapshot_pytorch_weights(&net.model, &net.loads);
    let actual = kbin::snapshot_pytorch_weights(&resumed.model, &resumed.loads);
    assert_eq!(
        (expected.tensors.len(), actual.tensors.len()),
        (count, count)
    );
    for (name, tensor) in &expected.tensors {
        let other = actual.get(name);
        assert_eq!(tensor.shape, other.shape, "{name}");
        assert_bits(name, tensor.as_f32(), other.as_f32());
    }
    let emb = "weight:emb.weight";
    assert!(opt.swa.tri_linear[emb] != opt.swa.tri_quad[emb]);
    for (kind, expected, actual) in [
        ("tri_linear", &opt.swa.tri_linear, &restored.swa.tri_linear),
        ("tri_quad", &opt.swa.tri_quad, &restored.swa.tri_quad),
    ] {
        assert_eq!(expected.len(), actual.len(), "{kind}");
        for (name, (shape, values)) in expected {
            let (other_shape, other_values) = &actual[name];
            assert_eq!(shape, other_shape, "{kind} {name}");
            assert_bits(&format!("{kind} {name}"), values, other_values);
        }
    }
}

#[test]
fn fixtures_four_way_pytorch_parity_smoke() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts");
    let fixture = |name: &str| {
        let path = dir.join(name);
        if path.is_file() {
            Some(path)
        } else {
            eprintln!("Skipping checks that require missing fixture {name}");
            None
        }
    };
    let base = fixture("mini_510m_ref.kbin");
    let optim = fixture("mini_510m_optim2_ref.kbin");
    let step1 = fixture("mini_510m_step1_debug.kbin");
    // Keep independent checks available with a partially populated fixture directory.
    if let Some(base) = base {
        kbin::run_pytorch_parity(&base);
        if let (Some(optim), Some(_)) = (optim, step1) {
            kbin::run_optim_parity(&base, &optim);
        }
    }
    if let Some(vstack) = fixture("mini_vstack_ref.kbin") {
        kbin::run_vstack_parity(&vstack);
    }
    if let Some(flash) = fixture("mini_koraflash_ref.kbin") {
        posttrain::verify_koraflash_mtp_parity(&flash);
    }
}

#[test]
fn eval_4domain_all_three_packing_modes_synthetic() {
    let net = Net::new(KoraConfig::mini(ArchMode::Full), Device::flex());
    // One sub-window document and one crossing the context boundary. Vary
    // bytes per token by domain so the two aggregate BPB definitions differ.
    let domain = |name, id: u16| {
        HeldoutDomain::from_documents(name, &[vec![id; 3], vec![id + 1; 10]]).unwrap()
    };
    let lengths = (0..net.cfg.vocab).map(|id| (id / 8) as u32).collect();
    let eval = HeldoutEval4Domain::from_parts(
        domain("en", 8),
        domain("cosmo", 16),
        domain("code", 24),
        domain("wiki", 32),
        lengths,
        net.cfg.bos_id,
    )
    .unwrap();
    for (mode, windows, valid) in [
        (EvalPackingMode::ContiguousWindows, 2, 13),
        (EvalPackingMode::ArenaNatural, 3, 13),
        (EvalPackingMode::ArenaProbe, 2, 11),
    ] {
        let report = eval.evaluate_with_mode(
            &net.model, &net.loads, &net.cfg, &net.rope, 8, 0, mode, 2, 3, false, &net.dev,
        );
        let domains = [&report.en, &report.cosmo, &report.code, &report.wiki];
        for (i, d) in domains.iter().enumerate() {
            assert_eq!(d.windows, windows, "{mode:?} {}", d.domain);
            assert_eq!(d.valid_tokens, valid);
            assert_eq!(d.total_bytes, valid * (i as u64 + 1));
            assert!(d.bpb.is_finite() && d.bpb > 0.0);
            assert!(d.base_bpb.is_finite() && d.base_bpb > 0.0);
        }
        assert_eq!(report.ood_wiki_bpb, report.wiki.bpb);
        let mix = 0.45 * report.en.bpb + 0.30 * report.cosmo.bpb + 0.25 * report.code.bpb;
        let nll = report.en.total_nll + report.cosmo.total_nll + report.code.total_nll;
        let byte_weighted = nll / (std::f64::consts::LN_2 * (valid * 6) as f64);
        assert!(report.mix_bpb.is_finite() && report.mix_bpb > 0.0);
        assert!((report.mix_bpb - mix).abs() < 1e-12);
        let production = report.production_byte_weighted_bpb;
        assert!(production.is_finite() && production > 0.0);
        assert!((production - byte_weighted).abs() < 1e-12);
    }
}
