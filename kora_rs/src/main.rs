mod serve;

use anyhow::{Context, Result, bail, ensure};
use kora_rs::format::Image;
use kora_rs::generate::{BatchResult, Engine, Options, Request, StreamingEngine};
use kora_rs::math::use_simd;
use kora_rs::model::Model;
use kora_rs::sampling::{Sampling, mix64};
use kora_rs::tokenizer::{
    ASSISTANT, BOS, STOPS, SYSTEM, Tokenizer, USER, format_answer, safe_terminal,
};
use kora_rs::verify::verify;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const HELP: &str = r#"kora-rs — KORA1 inference

  kora-rs chat --model kora.bin [--prompt TEXT] [--system TEXT] [--base] [--hide-think]
  kora-rs bench --model kora.bin [--batch 1] [--max-tokens 64] [--repeat 1] [--spec]
  kora-rs batch-gen --model kora.bin --in prompts.jsonl --out answers.jsonl --batch 32 --max-tokens 384
  kora-rs verify --model kora.bin --ref ref.json
  kora-rs serve --model kora.bin [--host 127.0.0.1] [--port 8080] [--model-name kora-150m]
                [--hide-think] [--max-user-copy-run 24] [--device cpu|cuda] [--cuda-graph]
                [--threads N] [--spec] [--bayes-guard]

Generation: --device cpu|cuda  --threads N  --spec  --bayes-guard  --cuda-graph
            --max-user-copy-run 24 (0 disables)  --max-tokens N
Sampling (batch-gen): --temperature 0 --top-p 1 --seed 0 --n-samples 1
                      Optional row fields: "temperature", "top_p", "seed".
Batch input: {"id":"...","prompt":"..."} or {"id":42,"ids":[0,10,11],"stops":[]}
             --prompts is an alias for --in. --chat formats text as a user message.
Chat: /reset clears history, /quit exits. --stats prints counters on stderr.
"#;

struct Args {
    command: String,
    values: BTreeMap<String, String>,
}
impl Args {
    fn parse() -> Result<Self> {
        let mut args = std::env::args().skip(1);
        let command = args.next().unwrap_or_default();
        let mut values = BTreeMap::new();
        while let Some(mut name) = args.next() {
            if name == "--prompts" {
                name = "--in".into();
            }
            if name == "--max-new" {
                name = "--max-tokens".into();
            }
            let value = match name.as_str() {
                "--spec" | "--bayes-guard" | "--cuda-graph" | "--hide-think" | "--base"
                | "--stats" | "--chat" | "--no-stops" | "--help" => String::new(),
                "--model"
                | "--host"
                | "--port"
                | "--model-name"
                | "--ref"
                | "--in"
                | "--out"
                | "--device"
                | "--threads"
                | "--batch"
                | "--max-tokens"
                | "--repeat"
                | "--prompt"
                | "--system"
                | "--temperature"
                | "--top-p"
                | "--seed"
                | "--n-samples"
                | "--max-user-copy-run" => args
                    .next()
                    .with_context(|| format!("missing value for {name}"))?,
                _ => bail!("unknown option: {name}"),
            };
            ensure!(
                values.insert(name.clone(), value).is_none(),
                "duplicate {name}"
            );
        }
        Ok(Self { command, values })
    }
    fn has(&self, k: &str) -> bool {
        self.values.contains_key(k)
    }
    fn get(&self, k: &str) -> Option<&str> {
        self.values.get(k).map(String::as_str)
    }
    fn req(&self, k: &str) -> Result<&str> {
        self.get(k).with_context(|| format!("{k} is required"))
    }
    fn num(&self, k: &str, default: usize) -> Result<usize> {
        self.get(k).map_or(Ok(default), |v| {
            v.parse().with_context(|| format!("invalid {k}"))
        })
    }
    fn batch(&self, default: usize) -> Result<usize> {
        let n = self.num("--batch", default)?;
        ensure!((1..=64).contains(&n), "batch must be in 1..64");
        Ok(n)
    }
    fn options(&self) -> Options {
        Options {
            spec: self.has("--spec"),
            bayes: self.has("--bayes-guard"),
            graph: self.has("--cuda-graph"),
        }
    }
    fn device(&self) -> &str {
        self.get("--device").unwrap_or("cpu")
    }
}

fn prompt(tok: &Tokenizer, text: &str, chat: bool, system: Option<&str>) -> Result<Vec<u32>> {
    if chat {
        let mut history = Vec::new();
        if let Some(s) = system.filter(|s| !s.is_empty()) {
            history.push((SYSTEM, s.to_string()));
        }
        history.push((USER, text.to_string()));
        tok.chat(&history)
    } else {
        let mut out = vec![BOS];
        out.extend(tok.plain(text, false)?);
        Ok(out)
    }
}

fn chat(args: &Args, engine: &mut dyn Engine, tok: &Tokenizer, ctx: usize) -> Result<()> {
    let count = args.num("--max-tokens", 160.min(ctx / 2))?;
    ensure!(
        (1..ctx).contains(&count),
        "max-tokens must be positive and below context"
    );
    let limit = args.num("--max-user-copy-run", 24)?;
    let system = args.get("--system").filter(|s| !s.is_empty());
    let initial: Vec<_> = system
        .map(|s| (SYSTEM, s.to_string()))
        .into_iter()
        .collect();
    let mut history = initial.clone();
    let once = args.get("--prompt");
    loop {
        let text = if let Some(s) = once {
            s.to_owned()
        } else {
            eprint!("You > ");
            std::io::stderr().flush()?;
            let mut line = String::new();
            if std::io::stdin().read_line(&mut line)? == 0 {
                break;
            }
            match line.trim() {
                "" => continue,
                "/reset" => {
                    history = initial.clone();
                    continue;
                }
                "/quit" => break,
                s => s.to_owned(),
            }
        };
        let turn = (|| -> Result<()> {
            let mut next = history.clone();
            let prefix = if args.has("--base") {
                prompt(tok, &text, false, None)?
            } else {
                next.push((USER, text));
                loop {
                    let p = tok.chat(&next)?;
                    if p.len() + count <= ctx {
                        break p;
                    }
                    let at = initial.len();
                    ensure!(
                        next.len() >= at + 3,
                        "prompt too long even without prior turns"
                    );
                    next.drain(at..at + 2);
                }
            };
            let req = Request {
                prompt: prefix,
                max_tokens: count,
                stops: STOPS.to_vec(),
                sampling: Sampling::default(),
                echo_limit: if args.has("--base") { 0 } else { limit },
            };
            let result = engine.generate(tok, &[req], args.options())?;
            let answer = &result.answers[0];
            let text = tok.answer(&answer.ids);
            let final_text = format_answer(&text, true);
            if !args.has("--base") {
                if final_text.is_empty() {
                    next.pop();
                } else {
                    next.push((ASSISTANT, final_text));
                }
                history = next;
            }
            println!(
                "{}{}",
                if once.is_some() { "" } else { "Kora > " },
                safe_terminal(&format_answer(&text, args.has("--hide-think")))
            );
            if args.has("--stats") {
                eprintln!("{}", metrics(&result));
            }
            Ok(())
        })();
        if once.is_some() {
            return turn;
        }
        if let Err(e) = turn {
            eprintln!("{e:#}");
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct Input {
    id: Option<Value>,
    task_id: Option<Value>,
    prompt: Option<String>,
    #[serde(alias = "prompt_ids")]
    ids: Option<Vec<u32>>,
    max_tokens: Option<usize>,
    stops: Option<Vec<u32>>,
    chat: Option<bool>,
    seed: Option<u64>,
    temperature: Option<f32>,
    top_p: Option<f32>,
}
fn batch_gen(args: &Args, engine: &mut dyn Engine, tok: &Tokenizer, ctx: usize) -> Result<()> {
    let input = Path::new(args.req("--in")?);
    let output = Path::new(args.req("--out")?);
    if output.exists() {
        let path = output.canonicalize()?;
        ensure!(
            path != input.canonicalize()?
                && path != Path::new(args.req("--model")?).canonicalize()?,
            "output would overwrite input"
        );
    }
    let count = args.num("--max-tokens", 384.min(ctx / 2))?;
    let batch = args.batch(32)?;
    let samples = args.num("--n-samples", 1)?;
    ensure!(
        (1..=1024).contains(&samples),
        "--n-samples must be in 1..1024"
    );
    let defaults = Sampling {
        temperature: args
            .get("--temperature")
            .unwrap_or("0")
            .parse()
            .context("invalid temperature")?,
        top_p: args
            .get("--top-p")
            .unwrap_or("1")
            .parse()
            .context("invalid top-p")?,
        seed: args
            .get("--seed")
            .unwrap_or("0")
            .parse()
            .context("invalid seed")?,
    };
    defaults.validate()?;
    let mut pending = std::collections::VecDeque::new();
    let mut lines = BufReader::new(File::open(input)?).lines().enumerate();
    let temp = PathBuf::from(format!(
        "{}.{}.partial",
        output.display(),
        std::process::id()
    ));
    let file = File::create_new(&temp)?;
    let result = (|| -> Result<()> {
        let start = Instant::now();
        let mut writer = BufWriter::new(file);
        let (mut n, mut tokens, mut prefill, mut decode, mut accepted, mut offered) =
            (0, 0, 0., 0., 0, 0);
        loop {
            let mut requests = Vec::new();
            let mut keys = Vec::new();
            while requests.len() < batch {
                if let Some((request, key)) = pending.pop_front() {
                    requests.push(request);
                    keys.push(key);
                    continue;
                }
                let Some((i, line)) = lines.next() else { break };
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let r: Input = serde_json::from_str(&line)
                    .with_context(|| format!("invalid JSON on line {}", i + 1))?;
                let chat = r.chat.unwrap_or(args.has("--chat"));
                let prefix = match (r.prompt, r.ids) {
                    (Some(text), None) => prompt(tok, &text, chat, args.get("--system"))?,
                    (None, Some(ids)) => ids,
                    _ => bail!("line {}: supply exactly one of prompt or ids", i + 1),
                };
                let limit = args.num("--max-user-copy-run", if chat { 24 } else { 0 })?;
                let id =
                    r.id.or_else(|| r.task_id.clone())
                        .unwrap_or_else(|| json!(i));
                let stops = r.stops.unwrap_or_else(|| {
                    if args.has("--no-stops") {
                        vec![]
                    } else {
                        STOPS.to_vec()
                    }
                });
                let base = r
                    .seed
                    .unwrap_or_else(|| defaults.seed.wrapping_add(mix64((i as u64) << 10)));
                for sample in 0..samples {
                    let sampling = Sampling {
                        seed: base.wrapping_add(mix64(sample as u64)),
                        temperature: r.temperature.unwrap_or(defaults.temperature),
                        top_p: r.top_p.unwrap_or(defaults.top_p),
                    };
                    let request = Request {
                        prompt: prefix.clone(),
                        max_tokens: r.max_tokens.unwrap_or(count),
                        stops: stops.clone(),
                        echo_limit: limit,
                        sampling,
                    };
                    pending.push_back((request, (id.clone(), r.task_id.clone(), sample)));
                }
            }
            if requests.is_empty() {
                break;
            }
            let generated = engine
                .generate(tok, &requests, args.options())
                .with_context(|| format!("batch starting at request {n}"))?;
            ensure!(
                generated.answers.len() == requests.len(),
                "backend dropped requests"
            );
            prefill += generated.prefill_s;
            decode += generated.decode_s;
            for (((id, task_id, sample), req), answer) in
                keys.into_iter().zip(&requests).zip(generated.answers)
            {
                let end = answer
                    .ids
                    .iter()
                    .position(|t| req.stops.contains(t))
                    .unwrap_or(answer.ids.len());
                let text = tok.text(&answer.ids[..end]);
                tokens += answer.ids.len();
                accepted += answer.stats.accepted;
                offered += answer.stats.offered;
                let mut out = json!({"id":id,"ids":answer.ids,"text":text,"completion":text,"stats":answer.stats});
                if samples > 1 {
                    out["sample"] = json!(sample);
                }
                if samples > 1 || req.sampling.temperature > 0. {
                    out["seed"] = json!(req.sampling.seed);
                }
                if let Some(task) = task_id {
                    out["task_id"] = task;
                }
                serde_json::to_writer(&mut writer, &out)?;
                writer.write_all(b"\n")?;
                n += 1;
            }
        }
        ensure!(n > 0, "empty prompt file");
        writer.flush()?;
        drop(writer);
        std::fs::rename(&temp, output)?;
        let seconds = start.elapsed().as_secs_f64();
        eprintln!(
            "{}",
            json!({"requests":n,"tokens":tokens,"elapsed_s":seconds,
            "prefill_s":prefill,"decode_s":decode,"tok_s":tokens as f64/seconds,
            "decode_tok_s":tokens as f64/decode,"accepted":accepted,"offered":offered,
            "acceptance":accepted as f64/usize::max(offered,1) as f64})
        );
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(temp);
    }
    result
}

fn metrics(r: &BatchResult) -> Value {
    let tokens: usize = r.answers.iter().map(|a| a.ids.len()).sum();
    let accepted: usize = r.answers.iter().map(|a| a.stats.accepted).sum();
    let offered: usize = r.answers.iter().map(|a| a.stats.offered).sum();
    json!({"tokens":tokens,"prefill_s":r.prefill_s,"decode_s":r.decode_s,
        "tok_s":tokens as f64/r.decode_s,"including_prefill_tok_s":tokens as f64/(r.prefill_s+r.decode_s),
        "accepted":accepted,"offered":offered,"acceptance":accepted as f64/offered.max(1) as f64})
}

fn bench(args: &Args, engine: &mut dyn Engine, tok: &Tokenizer, image: &Image) -> Result<()> {
    let ctx = image.config().context;
    let count = args.num("--max-tokens", 64.min(ctx / 2))?;
    let batch = args.batch(1)?;
    let repeats = args.num("--repeat", 1)?;
    ensure!((1..=1000).contains(&repeats), "repeat must be in 1..1000");
    let mut requests = Vec::new();
    for i in 0..batch {
        let prefix = if let Some(s) = args.get("--prompt") {
            prompt(tok, s, false, None)?
        } else {
            vec![BOS, 10 + i as u32, 11, 12, 10 + i as u32, 11, 12, 13]
        };
        requests.push(Request {
            prompt: prefix,
            max_tokens: count,
            stops: vec![],
            echo_limit: 0,
            sampling: Sampling::default(),
        });
    }
    let opt = args.options();
    let mut warm = requests.clone();
    for r in &mut warm {
        r.max_tokens = r.max_tokens.min(4);
    }
    let mut run = |spec: bool| -> Result<(Value, Vec<Vec<u32>>)> {
        let opt = Options { spec, ..opt };
        engine.generate(tok, &warm, opt)?;
        let mut total = BatchResult {
            answers: vec![],
            prefill_s: 0.,
            decode_s: 0.,
        };
        let mut ids = Vec::new();
        let mut runs = Vec::new();
        for _ in 0..repeats {
            let mut r = engine.generate(tok, &requests, opt)?;
            ensure!(
                r.answers.len() == batch && r.answers.iter().all(|a| a.ids.len() == count),
                "incomplete benchmark"
            );
            let actual: Vec<_> = r.answers.iter().map(|a| a.ids.clone()).collect();
            if !ids.is_empty() {
                ensure!(ids == actual, "non-deterministic repeat");
            }
            ids = actual;
            runs.push(metrics(&r));
            total.prefill_s += r.prefill_s;
            total.decode_s += r.decode_s;
            total.answers.append(&mut r.answers);
        }
        let mut m = metrics(&total);
        m["runs"] = json!(runs);
        Ok((m, ids))
    };
    let (greedy, ids) = run(false)?;
    let mut result = json!({"device":args.device(),"storage":image.header.mode,
        "batch":batch,"prompt_tokens":requests[0].prompt.len(),"max_tokens":count,"repeat":repeats,
        "threads":rayon::current_num_threads(),"avx2_fma":use_simd(),"avx512":kora_rs::math::use_wide(),"cuda_graph":opt.graph,"bayes":opt.bayes,
        "greedy":greedy,"tok_s":greedy["tok_s"],"bit_exact":null});
    if opt.spec {
        let (spec, drafted) = run(true)?;
        result["bit_exact"] = json!(drafted == ids);
        result["tok_s"] = spec["tok_s"].clone();
        result["spec"] = spec;
    }
    println!("{result}");
    ensure!(result["bit_exact"] != false, "speculative decode diverged");
    Ok(())
}

fn run() -> Result<()> {
    let args = Args::parse()?;
    if matches!(args.command.as_str(), "" | "--help" | "-h" | "help") || args.has("--help") {
        print!("{HELP}");
        return Ok(());
    }
    ensure!(
        matches!(
            args.command.as_str(),
            "chat" | "bench" | "batch-gen" | "verify" | "serve"
        ),
        "unknown subcommand"
    );
    ensure!(
        args.command == "serve"
            || !["--host", "--port", "--model-name"]
                .iter()
                .any(|key| args.has(key)),
        "server flags require serve"
    );
    ensure!(
        args.command == "batch-gen"
            || !["--temperature", "--top-p", "--seed", "--n-samples"]
                .iter()
                .any(|key| args.has(key)),
        "sampling flags require batch-gen"
    );
    let threads = args.num(
        "--threads",
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8),
    )?;
    ensure!((1..=256).contains(&threads), "--threads must be in 1..256");
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let image = Image::open(args.req("--model")?)?;
    let tok = Tokenizer::from_bytes(image.tokenizer(), image.config().vocab)?;
    let ctx = image.config().context;
    ensure!(
        args.device() == "cuda" || !args.has("--cuda-graph"),
        "--cuda-graph requires --device cuda"
    );
    if args.command == "verify" {
        #[cfg(feature = "cuda-sim")]
        if args.device() == "cuda-sim" {
            let mut sim = kora_rs::cuda::Cuda::new(&image, &tok)?;
            let result = kora_rs::verify::verify_simulator(
                &mut sim,
                &tok,
                &image.header.mode,
                Path::new(args.req("--ref")?),
            )?;
            println!("{result}");
            return Ok(());
        }
        ensure!(args.device() == "cpu", "verify uses the FP32 CPU oracle");
        let result = verify(
            &mut Model::new(&image),
            &tok,
            &image.header.mode,
            Path::new(args.req("--ref")?),
        )?;
        println!("{result}");
        return Ok(());
    }
    let mut engine: Box<dyn StreamingEngine + '_> = match args.device() {
        "cpu" => Box::new(Model::new(&image)),
        #[cfg(feature = "cuda")]
        "cuda" => Box::new(kora_rs::cuda::Cuda::new(&image, &tok)?),
        #[cfg(feature = "cuda-sim")]
        "cuda-sim" => Box::new(kora_rs::cuda::Cuda::new(&image, &tok)?),
        #[cfg(not(feature = "cuda"))]
        "cuda" => bail!("CUDA not compiled: build with --features cuda"),
        _ => bail!("--device must be cpu or cuda"),
    };
    match args.command.as_str() {
        "serve" => serve::run(&args, &mut *engine, &tok, &image),
        "chat" => chat(&args, &mut *engine, &tok, ctx),
        "bench" => bench(&args, &mut *engine, &tok, &image),
        "batch-gen" => batch_gen(&args, &mut *engine, &tok, ctx),
        _ => unreachable!(),
    }
}
fn main() {
    if let Err(e) = run() {
        eprintln!("kora-rs: {e:#}");
        std::process::exit(1);
    }
}
