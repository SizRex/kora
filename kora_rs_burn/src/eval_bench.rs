//! Native post-training evaluation and verified swarm distillation.
use crate::config::{AmpPrecision, KoraConfig};
use crate::dynamics::KoraLoadStates;
use crate::generate::{BpeTokenizer, CONTROLS, GenerateConfig, Json, KoraGenerator};
use crate::kbin::{KbinArchive, load_pytorch_weights_strict};
use crate::kv_cache::{KoraKvCache, KvCachedGenerator};
use crate::layers::RopeTable;
use crate::model::KoraModel;
use crate::posttrain_cli::{RewardFn, RlvrRewardKind, verify_math_answer};
use crate::server::{ChatMessage, format_chatml_prompt};
use crate::swarm::{
    KoraSwarm, KoraSwarmModelRunner, SwarmAgentRunner, SwarmConfig, SwarmTrace,
    export_verified_sft_jsonl, reward_verifier,
};
use crate::tool_calling::{ToolCallReward, parse_openai_tools, render_tools_system_prompt};
use crate::train::paths_collide;
use RlvrRewardKind::{Auto, Math, Python, ToolCall};
use burn::tensor::Device;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug)]
pub struct BenchTask {
    pub id: String,
    pub category: String,
    pub prompt: String,
    pub system: String,
    pub gold: String,
    pub kind: RlvrRewardKind,
    python_fields: Option<String>,
}

fn field<'a>(row: &'a Json, keys: &[&str]) -> Option<&'a Json> {
    keys.iter()
        .find_map(|k| row.get(k).filter(|v| !matches!(v, Json::Null)))
}
fn scalar_kind(gold: &str) -> RlvrRewardKind {
    if ToolCallReward.validate_gold(gold).is_ok() {
        ToolCall
    } else {
        Math
    }
}
impl BenchTask {
    fn parse(line: &str, index: usize) -> Result<Self, String> {
        let row = Json::parse(line)?;
        let string = |keys: &[&str]| field(&row, keys).map(Json::string).transpose();
        let mut systems = Vec::new();
        if let Some(s) = string(&["system"])? {
            systems.push(s);
        }
        let mut users = Vec::new();
        if let Some(messages) = field(&row, &["messages"]) {
            for m in messages.array()? {
                match m.field("role")?.string()? {
                    "system" => systems.push(m.field("content")?.string()?),
                    "user" => users.push(m.field("content")?.string()?),
                    "assistant" => {}
                    _ => return Err("unsupported message role".into()),
                }
            }
        }
        let prompt = string(&["prompt"])?
            .filter(|s| !s.trim().is_empty())
            .map_or_else(|| users.join("\n"), String::from);
        if prompt.trim().is_empty() {
            return Err("missing nonempty user prompt".into());
        }
        let tools = field(&row, &["tools"])
            .map(parse_openai_tools)
            .transpose()?;
        let system = render_tools_system_prompt(
            Some(&systems.join("\n")),
            tools.as_deref().unwrap_or_default(),
        );
        let label = string(&["task_type"])?.unwrap_or_default();
        let tests = field(&row, &["tests", "test_code", "test_list", "test"]);
        let reference = tests
            .or_else(|| field(&row, &["answer", "gold"]))
            .ok_or("missing answer, gold or tests")?;
        let gold = match reference {
            Json::Array(values) if tests.is_some() => values
                .iter()
                .map(Json::string)
                .collect::<Result<Vec<_>, _>>()?
                .join("\n"),
            _ => reference.string()?.to_owned(),
        };
        if gold.trim().is_empty() {
            return Err("empty reference".into());
        }
        let kind = if tests.is_some() || label.eq_ignore_ascii_case("python") {
            Python
        } else if tools.is_some() || label.eq_ignore_ascii_case("tool_call") {
            ToolCall
        } else {
            scalar_kind(&gold)
        };
        let category = string(&["category", "task_type", "source"])?
            .unwrap_or(match kind {
                Python => "python",
                ToolCall => "tool_call",
                _ => "math",
            })
            .into();
        let id = match field(&row, &["id", "task_id"]) {
            Some(Json::Str(s) | Json::Number(s)) => s.clone(),
            None => format!("task_{index:06}"),
            _ => return Err("invalid task id".into()),
        };
        let python_fields = if kind == Python {
            Some(BenchRewardEvaluator::tests(&row, reference)?)
        } else {
            None
        };
        Ok(Self {
            id,
            category,
            prompt,
            system,
            gold,
            kind,
            python_fields,
        })
    }
    fn chatml(&self) -> Result<String, String> {
        let mut messages = Vec::new();
        if !self.system.is_empty() {
            messages.push(ChatMessage {
                role: "system".into(),
                content: self.system.clone(),
            });
        }
        messages.push(ChatMessage {
            role: "user".into(),
            content: self.prompt.clone(),
        });
        format_chatml_prompt(&messages)
    }
}

pub fn load_bench_tasks(paths: &[PathBuf], limit: Option<usize>) -> Result<Vec<BenchTask>, String> {
    let mut tasks = Vec::new();
    if limit == Some(0) {
        return Err("--limit must be positive".into());
    }
    for path in paths {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for (i, line) in BufReader::new(file).lines().enumerate() {
            let line = line.map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
            if line.trim().is_empty() {
                continue;
            }
            tasks.push(
                BenchTask::parse(&line, tasks.len() + 1)
                    .map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?,
            );
            if limit == Some(tasks.len()) {
                return Ok(tasks);
            }
        }
    }
    if tasks.is_empty() {
        return Err("no benchmark tasks".into());
    }
    Ok(tasks)
}

// Mirror the private Stage 4 sandbox transport. Evaluation requires explicit opt-in.
pub struct BenchRewardEvaluator {
    kind: RlvrRewardKind,
    script: Option<PathBuf>,
    timeout: Duration,
}
impl BenchRewardEvaluator {
    pub fn new(
        kind: RlvrRewardKind,
        script: Option<PathBuf>,
        timeout: f64,
    ) -> Result<Self, String> {
        Ok(Self {
            kind,
            script,
            timeout: sandbox_timeout(timeout)?,
        })
    }
    fn resolve(&self, task: &BenchTask) -> RlvrRewardKind {
        if self.kind == Auto {
            task.kind
        } else {
            self.kind
        }
    }
    fn validate(&self, task: &BenchTask) -> Result<(), String> {
        match self.resolve(task) {
            Python => self.path().map(|_| ()),
            ToolCall => ToolCallReward.validate_gold(&task.gold),
            _ => Ok(()),
        }
    }
    fn path(&self) -> Result<&Path, String> {
        self.script
            .as_deref()
            .filter(|p| p.is_file())
            .ok_or_else(|| "Python verification requires --sandbox-script FILE".into())
    }
    pub fn evaluate(&self, task: &BenchTask, raw: &str) -> Result<(bool, f32, String), String> {
        match self.resolve(task) {
            Python => {
                let fields = task.python_fields.clone().unwrap_or_else(|| {
                    format!(r#""tests":[{}],"entry_point":null"#, json_quote(&task.gold))
                });
                // The bundled adapter already applies its own code_answer.
                if self.path()?.ends_with("verifier_sandbox.py") {
                    self.score(raw, &fields)
                } else {
                    self.score(&extract_code(raw), &fields)
                }
            }
            ToolCall => Ok(reward_verifier(&ToolCallReward, &task.gold)?(raw)),
            _ => Ok(reward_verifier(&verify_math_answer, &task.gold)?(raw)),
        }
    }
    fn tests(row: &Json, tests: &Json) -> Result<String, String> {
        let field = |key| row.get(key).filter(|v| !matches!(v, Json::Null));
        let entry = field("entry_point").map(Json::string).transpose()?;
        let setup = field("test_setup_code")
            .map(Json::string)
            .transpose()?
            .unwrap_or("");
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

    fn parse_reply(bytes: &[u8]) -> Result<(bool, f32, String), String> {
        let raw = std::str::from_utf8(bytes).map_err(|e| format!("sandbox stdout: {e}"))?;
        let reply = Json::parse(raw).map_err(|e| format!("invalid sandbox JSON: {e}"))?;
        let (Some(Json::Bool(passed)), Some(Json::Number(value))) =
            (reply.get("passed"), reply.get("reward"))
        else {
            return Err("sandbox must return boolean passed and numeric reward".into());
        };
        let score = value
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| "invalid sandbox reward".to_owned())?;
        let error = match reply.get("error") {
            Some(Json::Str(s)) => s.clone(),
            _ => String::new(),
        };
        Ok((*passed, score, error))
    }

    fn score(&self, code: &str, tests: &str) -> Result<(bool, f32, String), String> {
        let script = self.path()?;
        let payload = format!(
            "{{\"code\":{},{tests},\"timeout_secs\":{}}}\n",
            json_quote(code),
            self.timeout.as_secs_f64()
        );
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

fn extract_code(raw: &str) -> String {
    let mut text = raw.trim();
    if raw.chars().count() > 65536 {
        return String::new();
    }
    if text.contains("<think>") || text.contains("</think>") {
        if !text.starts_with("<think>")
            || text.matches("<think>").count() != 1
            || text.matches("</think>").count() != 1
        {
            return String::new();
        }
        text = text.split_once("</think>").unwrap().1.trim();
    }
    let mut parts = text.split("\x60\x60\x60");
    let before = parts.next().unwrap();
    let Some(body) = parts.next() else {
        return before.trim().into();
    };
    if !matches!(parts.next(),Some(after) if after.trim().is_empty()) || parts.next().is_some() {
        return String::new();
    }
    if let Some((lang, code)) = body.split_once('\n')
        && matches!(
            lang.trim().to_ascii_lowercase().as_str(),
            "" | "py" | "python" | "python3"
        )
    {
        return code.trim().into();
    }
    body.trim().into()
}

pub struct BenchOptions {
    pub checkpoint: PathBuf,
    pub tokenizer: Option<PathBuf>,
    pub tasks_jsonl: Vec<PathBuf>,
    pub limit: Option<usize>,
    pub reward: RlvrRewardKind,
    pub sandbox_script: Option<PathBuf>,
    pub sandbox_timeout_secs: f64,
    pub out_json: Option<PathBuf>,
}
impl Default for BenchOptions {
    fn default() -> Self {
        Self {
            checkpoint: PathBuf::new(),
            tokenizer: None,
            tasks_jsonl: Vec::new(),
            limit: None,
            reward: Auto,
            sandbox_script: None,
            sandbox_timeout_secs: 5.,
            out_json: None,
        }
    }
}
pub struct EvalBenchConfig {
    pub options: BenchOptions,
    pub sampling: GenerateConfig,
    pub use_kv_cache: bool,
}
impl Default for EvalBenchConfig {
    fn default() -> Self {
        Self {
            options: BenchOptions::default(),
            sampling: GenerateConfig {
                max_new_tokens: 512,
                temperature: 0.,
                stop_ids: (0..=5).collect(),
                ..Default::default()
            },
            use_kv_cache: true,
        }
    }
}
#[derive(Default)]
pub struct SwarmCliConfig {
    pub options: BenchOptions,
    pub swarm: SwarmConfig,
    pub prompt: Option<String>,
    pub gold: Option<String>,
    pub export_sft: Option<PathBuf>,
}

fn temporary(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".tmp");
    name.into()
}
fn atomic(path: &Path, write: impl FnOnce(&mut File) -> std::io::Result<()>) -> Result<(), String> {
    let tmp = temporary(path);
    let mut file = File::create_new(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    let result = write(&mut file).and_then(|_| file.sync_all());
    drop(file);
    result.and_then(|_| fs::rename(&tmp, path)).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}
impl BenchOptions {
    fn check_paths(&self, export: Option<&Path>) -> Result<(), String> {
        if self.checkpoint.as_os_str().is_empty() {
            return Err("missing --ckpt".into());
        }
        let mut reserved = vec![self.checkpoint.clone()];
        reserved.extend(
            self.tokenizer
                .iter()
                .chain(&self.tasks_jsonl)
                .chain(&self.sandbox_script)
                .cloned(),
        );
        for output in self.out_json.as_deref().into_iter().chain(export) {
            for path in [output.to_owned(), temporary(output)] {
                for other in &reserved {
                    if paths_collide(&path, other)? {
                        return Err(format!(
                            "output collision: {} and {}",
                            path.display(),
                            other.display()
                        ));
                    }
                }
                reserved.push(path);
            }
        }
        Ok(())
    }
    fn evaluator(&self, tasks: &[BenchTask]) -> Result<BenchRewardEvaluator, String> {
        let evaluator = BenchRewardEvaluator::new(
            self.reward,
            self.sandbox_script.clone(),
            self.sandbox_timeout_secs,
        )?;
        for task in tasks {
            evaluator
                .validate(task)
                .map_err(|e| format!("{}: {e}", task.id))?;
        }
        Ok(evaluator)
    }
    fn load(
        &self,
        cfg: &KoraConfig,
        device: &Device,
        amp: AmpPrecision,
    ) -> Result<(KoraModel, KoraLoadStates, BpeTokenizer), String> {
        if !device.supports_dtype(amp.operand()) {
            return Err("unsupported device precision".into());
        }
        let tok = match &self.tokenizer {
            Some(path) => BpeTokenizer::from_file(path)?,
            None if cfg.vocab == 128 => BpeTokenizer::mini_ascii(),
            None => return Err("missing --tokenizer".into()),
        };
        if cfg.context == 0
            || cfg.vocab != tok.vocab_size()
            || cfg.bos_id != 0
            || CONTROLS
                .iter()
                .enumerate()
                .any(|(i, s)| tok.special_id(s) != Some(i as u32))
        {
            return Err("expected matching ChatML tokenizer with control IDs 0..7".into());
        }
        let archive = KbinArchive::load(&self.checkpoint)?;
        let mut model = KoraModel::new(cfg, device);
        let mut loads = KoraLoadStates::new(cfg, device);
        load_pytorch_weights_strict(&archive, &mut model, &mut loads, device)?;
        Ok((model, loads, tok))
    }
}

#[derive(Default, Debug)]
pub struct CategoryReport {
    pub category: String,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub pass_rate: f64,
    pub mean_reward: f64,
    pub total_generated_tokens: usize,
}
#[derive(Default, Debug)]
pub struct EvalBenchReport {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub pass_rate: f64,
    pub mean_reward: f64,
    pub total_generated_tokens: usize,
    pub wall_secs: f64,
    pub tok_per_sec: f64,
    pub per_category: Vec<CategoryReport>,
}
fn finite(n: f64) -> f64 {
    if n.is_finite() { n } else { 0. }
}
impl EvalBenchReport {
    pub fn to_json_string(&self) -> String {
        let categories = self.per_category.iter().map(|c| {
            format!(
                r#"{{"category":{},"total":{},"passed":{},"failed":{},"pass_rate":{},"mean_reward":{},"total_generated_tokens":{}}}"#,
                json_quote(&c.category), c.total, c.passed, c.failed,
                finite(c.pass_rate), finite(c.mean_reward), c.total_generated_tokens
            )
        }).collect::<Vec<_>>().join(",");
        format!(
            r#"{{"total":{},"passed":{},"failed":{},"pass_rate":{},"mean_reward":{},"total_generated_tokens":{},"wall_secs":{},"tok_per_sec":{},"per_category":[{}]}}"#,
            self.total,
            self.passed,
            self.failed,
            finite(self.pass_rate),
            finite(self.mean_reward),
            self.total_generated_tokens,
            finite(self.wall_secs),
            finite(self.tok_per_sec),
            categories
        )
    }
}
pub fn run_eval_bench(
    cfg: &KoraConfig,
    device: &Device,
    amp: AmpPrecision,
    args: &EvalBenchConfig,
) -> Result<EvalBenchReport, String> {
    let opts = &args.options;
    opts.check_paths(None)?;
    let mut sampling = args.sampling.clone();
    if sampling.max_new_tokens == 0
        || !sampling.temperature.is_finite()
        || sampling.temperature < 0.
        || !(0.0 < sampling.top_p && sampling.top_p <= 1.)
    {
        return Err("invalid evaluation sampling settings".into());
    }
    let tasks = load_bench_tasks(&opts.tasks_jsonl, opts.limit)?;
    let evaluator = opts.evaluator(&tasks)?;
    let (model, loads, tok) = opts.load(cfg, device, amp)?;
    let rope = RopeTable::new(cfg);
    let mut cache = args.use_kv_cache.then(|| KoraKvCache::new(cfg, device));
    let mut categories = BTreeMap::<String, CategoryReport>::new();
    let mut report = EvalBenchReport {
        total: tasks.len(),
        ..Default::default()
    };
    let start = Instant::now();
    for task in tasks {
        let ids = tok.try_encode(&task.chatml()?)?;
        let room = cfg.context.saturating_sub(ids.len());
        if room == 0 {
            return Err(format!("{}: no context left for generation", task.id));
        }
        sampling.max_new_tokens = room.min(args.sampling.max_new_tokens);
        let output = if let Some(cache) = &mut cache {
            cache.reset();
            KvCachedGenerator::generate_with_cache(
                cache,
                &model,
                &loads,
                cfg,
                &rope,
                &ids,
                &sampling,
                amp,
                device,
                |_, _| true,
            )
        } else {
            KoraGenerator::generate_with_precision(
                &model, &loads, cfg, &rope, &ids, &sampling, amp, device,
            )
        };
        let count = output.generated_ids.len();
        let (passed, reward, _) =
            evaluator.evaluate(&task, &tok.decode_preserving_think(&output.generated_ids))?;
        println!(
            "{}: passed={passed} reward={reward:.4} tokens={count}",
            task.id
        );
        let cat = categories.entry(task.category).or_default();
        cat.total += 1;
        cat.passed += usize::from(passed);
        cat.mean_reward += f64::from(reward);
        cat.total_generated_tokens += count;
        report.passed += usize::from(passed);
        report.mean_reward += f64::from(reward);
        report.total_generated_tokens += count;
    }
    report.wall_secs = start.elapsed().as_secs_f64();
    report.tok_per_sec = report.total_generated_tokens as f64 / report.wall_secs.max(1e-9);
    report.failed = report.total - report.passed;
    report.pass_rate = report.passed as f64 / report.total as f64;
    report.mean_reward /= report.total as f64;
    for (name, mut cat) in categories {
        cat.category = name;
        cat.failed = cat.total - cat.passed;
        cat.pass_rate = cat.passed as f64 / cat.total as f64;
        cat.mean_reward /= cat.total as f64;
        report.per_category.push(cat);
    }
    if let Some(path) = &opts.out_json {
        atomic(path, |w| writeln!(w, "{}", report.to_json_string()))?;
    }
    println!(
        "Evaluation: {}/{} passed, mean reward {:.4}, {:.2} tok/s",
        report.passed, report.total, report.mean_reward, report.tok_per_sec
    );
    Ok(report)
}

#[derive(Default, Debug)]
pub struct SwarmCliReport {
    pub total: usize,
    pub consensus: usize,
    pub verified: usize,
    pub total_generated_tokens: usize,
    pub turns: usize,
    pub kv_cache_reused_tokens: usize,
    pub wall_secs: f64,
}
impl SwarmCliReport {
    pub fn to_json_string(&self) -> String {
        format!(
            r#"{{"total":{},"consensus":{},"verified":{},"total_generated_tokens":{},"turns":{},"kv_cache_reused_tokens":{},"wall_secs":{}}}"#,
            self.total,
            self.consensus,
            self.verified,
            self.total_generated_tokens,
            self.turns,
            self.kv_cache_reused_tokens,
            finite(self.wall_secs)
        )
    }
}
// Keep task instructions in the exported question, but place them alongside
// the agent's role in the system turn during inference.
struct TaskRunner<'a> {
    inner: KoraSwarmModelRunner<'a>,
    system: String,
}
impl SwarmAgentRunner for TaskRunner<'_> {
    fn start_task(&mut self, config: &SwarmConfig) {
        self.inner.start_task(config);
    }
    fn reused_tokens(&self) -> usize {
        self.inner.reused_tokens()
    }
    fn generate_turn(
        &mut self,
        agent: usize,
        prompt: &str,
        budget: usize,
        seed: u64,
    ) -> Result<(String, usize), String> {
        if self.system.is_empty() {
            return self.inner.generate_turn(agent, prompt, budget, seed);
        }
        let (role, question) = prompt
            .split_once("<|end|><|user|>")
            .ok_or("missing swarm user header")?;
        let user = question
            .strip_prefix(&self.system)
            .and_then(|s| s.strip_prefix("\n\n"))
            .ok_or("missing task instructions")?;
        let input = format!("{role}\n\n{}<|end|><|user|>{user}", self.system);
        self.inner.generate_turn(agent, &input, budget, seed)
    }
}

pub fn run_swarm_cli(
    cfg: &KoraConfig,
    device: &Device,
    amp: AmpPrecision,
    args: &SwarmCliConfig,
) -> Result<SwarmCliReport, String> {
    let opts = &args.options;
    opts.check_paths(args.export_sft.as_deref())?;
    let advisory = args.prompt.is_some() && args.gold.is_none();
    let tasks = match &args.prompt {
        Some(prompt)
            if opts.tasks_jsonl.is_empty() && opts.limit.is_none() && !prompt.trim().is_empty() =>
        {
            let gold = args.gold.clone().unwrap_or_default();
            if !advisory && gold.trim().is_empty() {
                return Err("empty --gold".into());
            }
            vec![BenchTask {
                id: "task_000001".into(),
                category: "single".into(),
                prompt: prompt.clone(),
                system: String::new(),
                kind: scalar_kind(&gold),
                gold,
                python_fields: None,
            }]
        }
        None if args.gold.is_none() && !opts.tasks_jsonl.is_empty() => {
            load_bench_tasks(&opts.tasks_jsonl, opts.limit)?
        }
        _ => {
            return Err("use --prompt TEXT [--gold TEXT] or --tasks-jsonl FILE [--limit N]".into());
        }
    };
    let evaluator = opts.evaluator(if advisory { &[] } else { &tasks })?;
    let swarm = KoraSwarm::new(args.swarm.clone())?;
    let (model, loads, tok) = opts.load(cfg, device, amp)?;
    let mut runner = TaskRunner {
        inner: KoraSwarmModelRunner::new(&model, &loads, cfg, &tok, device, amp)?,
        system: String::new(),
    };
    let mut traces = Vec::<SwarmTrace>::new();
    let mut report = SwarmCliReport {
        total: tasks.len(),
        ..Default::default()
    };
    let start = Instant::now();
    for task in tasks {
        let mut failure = None;
        let mut verify = |raw: &str| {
            if advisory {
                return (!raw.trim().is_empty(), 1., String::new());
            }
            match evaluator.evaluate(&task, raw) {
                Ok(verdict) => verdict,
                Err(e) => {
                    failure = Some(e);
                    (false, 0., String::new())
                }
            }
        };
        // The swarm owns its role header. Keep the task instructions in the
        // shared question so the exported conversation retains the tool schema.
        let prompt = if task.system.is_empty() {
            task.prompt.clone()
        } else {
            format!("{}\n\n{}", task.system, task.prompt)
        };
        runner.system.clone_from(&task.system);
        let session = swarm.solve(runner, &task.id, &prompt, &mut verify, None)?;
        if let Some(error) = failure {
            return Err(error);
        }
        report.total_generated_tokens += session.total_tokens_generated;
        report.turns += session.turns_taken;
        report.kv_cache_reused_tokens += session.kv_cache_reused_tokens;
        let consensus = session.trace.is_some();
        println!(
            "{}: consensus={consensus} verified={} turns={} tokens={}",
            task.id,
            consensus && !advisory,
            session.turns_taken,
            session.total_tokens_generated
        );
        if args.prompt.is_some() {
            for msg in session.board.messages() {
                println!("{}: {}", msg.agent_id, msg.content);
            }
        }
        if let Some(trace) = session.trace {
            report.consensus += 1;
            if !advisory {
                traces.push(trace);
            }
        }
        runner = session.runner;
    }
    report.wall_secs = start.elapsed().as_secs_f64();
    report.verified = traces.len();
    if let Some(path) = &args.export_sft {
        atomic(path, |w| export_verified_sft_jsonl(&traces, w))?;
    }
    if let Some(path) = &opts.out_json {
        atomic(path, |w| writeln!(w, "{}", report.to_json_string()))?;
    }
    println!(
        "Swarm: {} tasks, {} consensus, {} verified, {} tokens in {:.3}s",
        report.total,
        report.consensus,
        report.verified,
        report.total_generated_tokens,
        report.wall_secs
    );
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArchMode;
    use crate::kbin::{KbinPayload, collect_pytorch_weights};
    use crate::posttrain_cli::parse_sft_jsonl_line;

    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "kora-bench-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn load_messages_tools_and_limit_across_files() {
        let root = Temp::new();
        let a = root.0.join("a");
        let b = root.0.join("b");
        fs::write(&a,r#"{"messages":[{"role":"system","content":"rules"},{"role":"user","content":"question"},{"role":"assistant","content":"secret"}],"answer":"4"}"#).unwrap();
        fs::write(&b,concat!(r#"{"task_id":17,"source":"tools","system":"base","tools":[{"type":"function","function":{"name":"add"}}],"prompt":"Q","gold":"NO_TOOL"}"#,"\ninvalid")).unwrap();
        let tasks = load_bench_tasks(&[a, b], Some(2)).unwrap();
        assert_eq!(tasks[0].id, "task_000001");
        assert_eq!(
            tasks[0].chatml().unwrap(),
            "<|bos|><|system|>rules<|end|><|user|>question<|end|><|assistant|>"
        );
        assert_eq!(tasks[1].id, "17");
        assert_eq!(tasks[1].category, "tools");
        assert!(
            tasks[1]
                .chatml()
                .unwrap()
                .starts_with("<|bos|><|system|>base\n\n")
        );
        assert!(tasks[1].system.contains("add"));
        for bad in [
            r#"{"prompt":" ","answer":"1"}"#,
            r#"{"prompt":"Q"}"#,
            r#"{"prompt":"Q","answer":2}"#,
        ] {
            assert!(BenchTask::parse(bad, 1).is_err());
        }
    }

    #[test]
    fn dispatch_and_sandbox_contract() {
        let auto = BenchRewardEvaluator::new(Auto, None, 1.).unwrap();
        let math = BenchTask::parse(r#"{"prompt":"Q","gold":"4"}"#, 1).unwrap();
        assert_eq!(math.kind, Math);
        assert!(auto.evaluate(&math, "4").unwrap().0);
        assert!(!auto.evaluate(&math, "40").unwrap().0);
        let tool = BenchTask::parse(
            r#"{"prompt":"Q","answer":"{\"name\":\"add\",\"arguments\":{\"x\":2}}"}"#,
            2,
        )
        .unwrap();
        assert_eq!(tool.kind, ToolCall);
        assert!(
            auto.evaluate(
                &tool,
                r#"<tool_call>[{"name":"add","arguments":{"x":2}}]</tool_call>"#
            )
            .unwrap()
            .0
        );
        assert!(
            BenchRewardEvaluator::new(ToolCall, None, 1.)
                .unwrap()
                .validate(&math)
                .is_err()
        );
        let py=BenchTask::parse(r#"{"prompt":"Q","tests":["def check(candidate): pass"],"entry_point":"solve","answer":"unused"}"#,3).unwrap();
        assert_eq!(py.kind, Python);
        assert!(py.python_fields.as_ref().unwrap().contains("check(solve)"));
        assert!(auto.evaluate(&py, "pass").is_err());
        assert_eq!(
            extract_code("\x60\x60\x60python\npass\n\x60\x60\x60"),
            "pass"
        );
        assert_eq!(
            BenchRewardEvaluator::parse_reply(br#"{"passed":false,"reward":0.25,"error":"fail"}"#)
                .unwrap(),
            (false, 0.25, "fail".into())
        );
        assert!(BenchRewardEvaluator::parse_reply(br#"{"passed":true,"reward":1e999}"#).is_err());
        assert!(BenchRewardEvaluator::new(Python, None, f64::NAN).is_err());
    }

    #[test]
    fn reports_escape_controls_and_nonfinite_values() {
        let category = "quote\"\\\u{1}\n\t";
        let report = EvalBenchReport {
            mean_reward: f64::NAN,
            wall_secs: f64::INFINITY,
            per_category: vec![CategoryReport {
                category: category.into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let value = Json::parse(&report.to_json_string()).unwrap();
        assert_eq!(
            value.field("per_category").unwrap().array().unwrap()[0]
                .field("category")
                .unwrap()
                .string()
                .unwrap(),
            category
        );
        assert!(Json::parse(&SwarmCliReport::default().to_json_string()).is_ok());
    }

    #[test]
    fn reject_output_aliases_before_loading() {
        let root = Temp::new();
        let path = root.0.join("report");
        let options = BenchOptions {
            checkpoint: root.0.join("model"),
            out_json: Some(path.clone()),
            ..Default::default()
        };
        for conflict in [&path, &temporary(&path), &options.checkpoint] {
            assert!(options.check_paths(Some(conflict)).is_err());
        }
        assert!(options.check_paths(Some(&root.0.join("traces"))).is_ok());
    }

    // With a zero residual update, the assistant embedding selects "4" via
    // the tied output matrix regardless of the initial random parameters.
    fn mini(root: &Temp, device: &Device) -> (KoraConfig, BenchOptions) {
        let cfg = KoraConfig::mini(ArchMode::Dense);
        let checkpoint = root.0.join("mini.kbin");
        let mut items = collect_pytorch_weights(
            &KoraModel::new(&cfg, device),
            &KoraLoadStates::new(&cfg, device),
        );
        let four = BpeTokenizer::mini_ascii().encode("4")[0] as usize;
        for (key, _, payload) in &mut items {
            if let KbinPayload::F32(data) = payload {
                data.fill(0.);
                if key == "weight:final.weight" {
                    data.fill(1.);
                }
                if key == "weight:emb.weight" {
                    data[4 * cfg.d] = 1.;
                    data[four * cfg.d] = 10.;
                }
            }
        }
        KbinArchive::save(&checkpoint, &items).unwrap();
        (
            cfg,
            BenchOptions {
                checkpoint,
                out_json: Some(root.0.join("report.json")),
                ..Default::default()
            },
        )
    }
    #[test]
    fn mini_eval_cached_and_full() {
        let root = Temp::new();
        let device = Device::flex();
        let (cfg, mut options) = mini(&root, &device);
        let data = root.0.join("tasks");
        fs::write(
            &data,
            concat!(
                r#"{"category":"z","prompt":"Q","answer":"4"}"#,
                "\n",
                r#"{"category":"a","prompt":"B","answer":"3"}"#
            ),
        )
        .unwrap();
        options.tasks_jsonl.push(data);
        let mut args = EvalBenchConfig {
            options,
            ..Default::default()
        };
        args.sampling.max_new_tokens = 1;
        for cache in [true, false] {
            args.use_kv_cache = cache;
            let report = run_eval_bench(&cfg, &device, AmpPrecision::F32, &args).unwrap();
            assert_eq!(
                (
                    report.total,
                    report.passed,
                    report.failed,
                    report.total_generated_tokens
                ),
                (2, 1, 1, 2)
            );
            assert_eq!((report.mean_reward, report.pass_rate), (0.5, 0.5));
            assert_eq!(report.per_category[0].category, "a");
            let out = args.options.out_json.as_ref().unwrap();
            assert!(Json::parse(&fs::read_to_string(out).unwrap()).is_ok());
            assert!(!temporary(out).exists());
        }
    }
    #[test]
    fn mini_swarm_verified_sft_roundtrip() {
        let root = Temp::new();
        let device = Device::flex();
        let (cfg, options) = mini(&root, &device);
        let export = root.0.join("verified.jsonl");
        let mut args = SwarmCliConfig {
            options,
            prompt: Some("Q".into()),
            gold: Some("4".into()),
            export_sft: Some(export.clone()),
            swarm: SwarmConfig {
                max_turns: 1,
                max_tokens_per_turn: 1,
                min_consensus: 1,
                temperature: 0.,
                ..Default::default()
            },
        };
        let report = run_swarm_cli(&cfg, &device, AmpPrecision::F32, &args).unwrap();
        assert_eq!(report.verified, 1);
        let text = fs::read_to_string(&export).unwrap();
        assert_eq!(text.lines().count(), 1);
        parse_sft_jsonl_line(text.trim(), &BpeTokenizer::mini_ascii()).unwrap();
        args.gold = None;
        let advisory = run_swarm_cli(&cfg, &device, AmpPrecision::F32, &args).unwrap();
        assert_eq!((advisory.consensus, advisory.verified), (1, 0));
        assert_eq!(fs::metadata(export).unwrap().len(), 0);
    }
}
