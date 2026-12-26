mod batch;
mod generation;
use generation::Strategy;
mod metrics;
mod sampling;
mod server;
mod tokenizer;
use tokenizer::{Message, Tokenizer};

use anyhow::{Context, Result, bail, ensure};
use kora_rs_v27::format::{Image, Topology};
use kora_rs_v27::math::{Kernel, argmax};
use kora_rs_v27::{Model, Prediction, Session, Timings};
use metrics::{allocations, breakdown, peak_rss};
use sampling::Sampler;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::str::FromStr;
use std::time::Instant;

const HELP: &str = "\
kora-rs-v27 <parity|generate|tokenize|bench|serve> --model FILE [--threads N] [--simd auto|scalar|avx2|avx512]
  parity    --ids LIST [--targets LIST] [--mode prefill|decode|last] [--dump FILE | --summary | --digest] [--mtp]
  serve     --tokenizer FILE [--host 127.0.0.1] [--port 8080] [--model-id kora-v27] [--spec] [--shutdown-stdin]
  tokenize  --tokenizer FILE (--text TEXT | --messages JSON | --texts @FILE)
  generate  (--ids LIST | --tokenizer FILE [--text TEXT | --messages JSON]) [--tokens 64] [--temperature 0] [--top-p 1] [--seed 4829] [--mtp | --spec] [--runs 1]
  bench     [--ids LIST | --prompt 64] [--tokens 128 | --continuation LIST] [--warmup 8] [--runs 3] [--batch 1] [--verify-batch] [--mtp]

LIST is a comma/space-separated list of token IDs or @file containing a JSON array.
Parity emits JSON. With --dump, each binary row is FP32 logits then probabilities,
followed by draft logits when --mtp is enabled. Use --mode last for prompt-only prefill.
The vocabulary, BOS and context come from the image. All computation is on CPU.";

struct Args(BTreeMap<String, String>);
impl Args {
    fn parse(mut input: impl Iterator<Item = String>) -> Result<Self> {
        let mut map = BTreeMap::new();
        while let Some(k) = input.next() {
            ensure!(k.starts_with("--"), "unexpected argument {k}");
            let value = if matches!(
                k.as_str(),
                "--summary"
                    | "--mtp"
                    | "--digest"
                    | "--spec"
                    | "--verify-batch"
                    | "--shutdown-stdin"
            ) {
                "1".to_string()
            } else {
                input
                    .next()
                    .with_context(|| format!("missing value for {k}"))?
            };
            ensure!(map.insert(k.clone(), value).is_none(), "repeated {k}");
        }
        Ok(Self(map))
    }
    fn take(&mut self, name: &str) -> Option<String> {
        self.0.remove(name)
    }
    fn number<T: FromStr>(&mut self, name: &str, default: T) -> Result<T> {
        match self.take(name) {
            Some(s) => s.parse().map_err(|_| anyhow::anyhow!("invalid {name}")),
            None => Ok(default),
        }
    }
    fn ids(&mut self, name: &str) -> Result<Option<Vec<usize>>> {
        let Some(s) = self.take(name) else {
            return Ok(None);
        };
        let ids = if let Some(path) = s.strip_prefix('@') {
            serde_json::from_reader(File::open(path)?)?
        } else if s.starts_with('[') {
            serde_json::from_str(&s)?
        } else {
            s.split(|c: char| c == ',' || c.is_whitespace())
                .filter(|x| !x.is_empty())
                .map(str::parse)
                .collect::<std::result::Result<Vec<usize>, _>>()?
        };
        ensure!(!ids.is_empty(), "empty {name}");
        Ok(Some(ids))
    }
    fn json<T: serde::de::DeserializeOwned>(&mut self, key: &str) -> Result<Option<T>> {
        let Some(s) = self.take(key) else {
            return Ok(None);
        };
        Ok(Some(if let Some(p) = s.strip_prefix('@') {
            serde_json::from_reader(File::open(p)?)?
        } else {
            serde_json::from_str(&s)?
        }))
    }
    fn input(&mut self, tok: Option<&Tokenizer>) -> Result<Vec<usize>> {
        if let Some(ids) = self.ids("--ids")? {
            return Ok(ids);
        }
        let t = tok.context("provide --ids or a tokenizer and text")?;
        if let Some(messages) = self.json::<Vec<Message>>("--messages")? {
            return t.chat(&messages);
        }
        let text = self
            .take("--text")
            .or_else(|| self.take("--prompt"))
            .context("missing input text")?;
        t.prompt(&text)
    }
    fn finish(self) -> Result<()> {
        if let Some(k) = self.0.keys().next() {
            bail!("unexpected option {k}");
        }
        Ok(())
    }
}

fn parity(
    mut args: Args,
    c: &Topology,
    session: &mut Session<'_>,
    model_path: &Path,
) -> Result<Value> {
    let ids = args.ids("--ids")?.context("missing --ids")?;
    let targets = args.ids("--targets")?;
    if let Some(y) = &targets {
        ensure!(
            y.len() == ids.len() && y.iter().all(|&id| id < c.embedding_rows),
            "invalid targets"
        );
    }
    let mode = args.take("--mode").unwrap_or_else(|| "prefill".to_string());
    let dump = args.take("--dump");
    let summary = args.take("--summary").is_some();
    let digest_only = args.take("--digest").is_some();
    let mut digest = Sha256::new();
    let mut final_digest = Sha256::new();
    args.finish()?;
    ensure!(
        matches!(mode.as_str(), "prefill" | "decode" | "last"),
        "unknown parity mode"
    );
    ensure!(
        usize::from(summary) + usize::from(dump.is_some()) + usize::from(digest_only) <= 1,
        "choose one of --summary, --dump and --digest"
    );
    let mut sink = if let Some(path) = &dump {
        if Path::new(path).exists() {
            ensure!(
                Path::new(path).canonicalize()? != model_path.canonicalize()?,
                "dump would overwrite model"
            );
        }
        Some(BufWriter::new(File::create(path)?))
    } else {
        None
    };
    let mut rows = Vec::with_capacity(if digest_only { 0 } else { ids.len() });
    let mut nll = 0.0;
    let mut labels = 0usize;
    let mut index = if mode == "last" { ids.len() - 1 } else { 0 };
    let mut write_error = None;
    let mut visit = |p: Prediction<'_>| {
        if write_error.is_some() {
            return;
        }
        let target = targets
            .as_ref()
            .map(|y| y[index])
            .or_else(|| ids.get(index + 1).copied())
            .filter(|&y| y != c.bos_id);
        let loss = target.map(|y| -(p.probabilities[y] as f64).ln());
        if let Some(x) = loss {
            nll += x;
            labels += 1;
        }
        if digest_only {
            for part in [Some(p.logits), Some(p.probabilities), p.draft_logits]
                .into_iter()
                .flatten()
            {
                let bytes: &[u8] = bytemuck::cast_slice(part);
                digest.update(bytes);
                if index + 1 == ids.len() {
                    final_digest.update(bytes);
                }
            }
            index += 1;
            return;
        }
        let (token, accepted) = p.verify_greedy();
        let mut row = json!({"index":index, "greedy":token, "target":target, "nll":loss,
            "copy_weight":p.copy_weight, "greedy_probability":p.probabilities[token],
            "draft":p.draft_logits.map(argmax),"accepted":accepted});
        if let Some(out) = sink.as_mut() {
            for part in [Some(p.logits), Some(p.probabilities), p.draft_logits]
                .into_iter()
                .flatten()
            {
                if let Err(e) = out.write_all(bytemuck::cast_slice(part)) {
                    write_error = Some(e);
                    return;
                }
            }
        } else if !summary {
            row["logits"] = json!(p.logits);
            row["probabilities"] = json!(p.probabilities);
            if let Some(draft) = p.draft_logits {
                row["draft_logits"] = json!(draft);
            }
        }
        rows.push(row);
        index += 1;
    };
    match mode.as_str() {
        "prefill" => session.score(&ids, &mut visit)?,
        "decode" => {
            for &id in &ids {
                visit(session.step(id)?);
            }
        }
        "last" => visit(session.prefill(&ids)?),
        _ => unreachable!(),
    }
    if let Some(e) = write_error {
        return Err(e.into());
    }
    if let Some(mut out) = sink {
        out.flush()?;
    }
    ensure!(nll.is_finite(), "nonfinite target NLL");
    if digest_only {
        return Ok(json!({"mode":mode, "vocab":c.vocab_size, "targets":labels,
            "positions":if mode=="last" {1} else {ids.len()},
            "rows_sha256":format!("{:x}",digest.finalize()),
            "last_sha256":format!("{:x}",final_digest.finalize()),
            "mean_nll":(labels>0).then(||nll/labels as f64),
            "expert_rows":session.timings.expert_rows}));
    }
    Ok(
        json!({"rows":rows,"mode":mode,"vocab":c.vocab_size,"targets":labels,
        "mean_nll":(labels>0).then(||nll/labels as f64),
        "expert_rows":session.timings.expert_rows}),
    )
}

fn generate(
    mut args: Args,
    c: &Topology,
    session: &mut Session<'_>,
    strategy: Strategy,
    tokenizer: Option<&Tokenizer>,
) -> Result<Value> {
    let ids = args.input(tokenizer)?;
    let tokens = args.number("--tokens", 64usize)?;
    let temp = args.number("--temperature", 0f32)?;
    let top_p = args.number("--top-p", 1f32)?;
    let seed = args.number("--seed", 4829u64)?;
    let runs = args.number("--runs", 1usize)?;
    args.finish()?;
    ensure!((1..=100).contains(&runs), "invalid generation run count");
    ensure!(
        strategy != Strategy::Inspect || temp == 0.,
        "--mtp inspection requires greedy decoding"
    );
    generation::validate(c, &ids, tokens, strategy)?;
    let mut sampler = Sampler::new(c.vocab_size, temp, top_p, seed)?;
    let mut generated = Vec::with_capacity(tokens);
    let mut elapsed = Vec::with_capacity(runs);
    let mut stats = generation::Stats::default();
    if runs > 1 {
        generation::run(session, &mut sampler, &ids, tokens, strategy, |_| Ok(false))?;
    }
    for _ in 0..runs {
        generated.clear();
        let before = allocations();
        let start = Instant::now();
        stats = generation::run(session, &mut sampler, &ids, tokens, strategy, |id| {
            generated.push(id);
            Ok(tokenizer.is_some_and(|t| t.is_stop(id)))
        })?;
        let seconds = start.elapsed().as_secs_f64();
        ensure!(allocations() == before, "allocation during generation");
        elapsed.push(seconds);
    }
    let duration = median(&mut elapsed);
    Ok(
        json!({"tokens":generated,"accepted":stats.accepted,"proposals":stats.proposals,
              "target_calls":stats.target_calls,"acceptance":stats.acceptance(),"runs":runs,
              "generation_seconds":duration,"generation_tps":generated.len() as f64/duration,"seconds":elapsed,
              "text":tokenizer.map(|t|t.text(&generated)),"prompt_tokens":ids.len()}),
    )
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) * 0.5
}

fn bench(mut args: Args, c: &Topology, session: &mut Session<'_>) -> Result<Value> {
    let continuation = args.ids("--continuation")?;
    let tokens = if let Some(ref sequence) = continuation {
        ensure!(
            sequence.iter().all(|&id| id < c.embedding_rows),
            "invalid continuation"
        );
        sequence.len()
    } else {
        args.number("--tokens", 128usize)?
    };
    let runs = args.number("--runs", 3usize)?;
    let warmup = args.number("--warmup", 8usize)?;
    let ids = if let Some(ids) = args.ids("--ids")? {
        ids
    } else {
        let prompt = args.number("--prompt", 64usize)?;
        ensure!(prompt > 0 && prompt <= c.context, "invalid prompt length");
        (0..prompt)
            .map(|i| {
                if i == 0 {
                    c.bos_id
                } else {
                    8 + (i * 7919 + 71) % (c.vocab_size - 8)
                }
            })
            .collect()
    };
    args.finish()?;
    ensure!(
        tokens > 0
            && tokens <= c.context
            && (1..=100).contains(&runs)
            && warmup <= c.context
            && ids.len() <= c.context - tokens.max(warmup),
        "invalid benchmark length"
    );
    let mut prefill = Vec::with_capacity(runs);
    let mut decode = Vec::with_capacity(runs);
    let mut samples = Vec::with_capacity(runs);
    let mut id = argmax(session.prefill(&ids)?.probabilities);
    for i in 0..warmup {
        let input = continuation.as_ref().map_or(id, |a| a[i % tokens]);
        id = argmax(session.step(input)?.probabilities);
    }
    let mut seen = vec![false; c.embedding_rows];
    for _ in 0..runs {
        seen.fill(false);
        session.reset();
        session.timings = Timings::default();
        let start = Instant::now();
        let mut next = argmax(session.prefill(&ids)?.probabilities);
        let pre = start.elapsed().as_secs_f64();
        let prompt_times = session.timings;
        session.timings = Timings::default();
        let cpu = metrics::cpu_times();
        let before = allocations();
        let start = Instant::now();
        let mut trace = 0u64;
        for i in 0..tokens {
            let input = continuation.as_ref().map_or(next, |a| a[i]);
            seen[input] = true;
            let p = session.step(input)?;
            next = p.verify_greedy().0;
            trace = trace.wrapping_mul(65537).wrapping_add(next as u64);
        }
        let duration = start.elapsed().as_secs_f64();
        let allocated = allocations() - before;
        let background = metrics::background_load(cpu, metrics::cpu_times());
        let t = session.timings;
        ensure!(allocated == 0, "observed {allocated} decode allocations");
        ensure!(
            t.expert_rows == tokens * 2 * c.moe_layers.len(),
            "wrong active expert count"
        );
        let p_rate = ids.len() as f64 / pre;
        let d_rate = tokens as f64 / duration;
        prefill.push(p_rate);
        decode.push(d_rate);
        samples.push(json!({"prefill_tps":p_rate, "decode_tps":d_rate,
            "prefill_seconds":pre, "decode_seconds":duration, "trace":trace,
            "expert_rows":t.expert_rows, "peak_rss_bytes":peak_rss(),
            "unique_inputs":seen.iter().filter(|&&b|b).count(),"final_position":session.position(),
            "background_cpu_percent":background,
            "decode_allocations":cfg!(feature="allocation-check").then_some(allocated),
            "prefill_ms_per_token":breakdown(prompt_times,ids.len()),
            "decode_ms_per_token":breakdown(t,tokens)}));
    }
    let rss = peak_rss();
    Ok(
        json!({"batch":1,"runs":runs,"prompt_tokens":ids.len(),"decode_tokens":tokens,
        "input":if continuation.is_some() {"fixed"} else {"greedy"},
        "warmup_tokens":warmup,"samples":samples,"prefill_tps":median(&mut prefill),
        "decode_tps":median(&mut decode),"peak_rss_bytes":rss,
        "peak_rss_mib":rss.map(|x|x as f64/1048576.)}),
    )
}

fn run() -> Result<()> {
    let mut iter = std::env::args().skip(1);
    let Some(command) = iter.next() else {
        println!("{HELP}");
        return Ok(());
    };
    if matches!(command.as_str(), "-h" | "--help" | "help") {
        println!("{HELP}");
        return Ok(());
    }
    ensure!(
        matches!(
            command.as_str(),
            "parity" | "generate" | "bench" | "tokenize" | "serve"
        ),
        "unknown mode {command}"
    );
    let mut args = Args::parse(iter)?;
    let path = args.take("--model").context("missing --model")?;
    let default = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let threads = args.number("--threads", default)?;
    let kernel = args.take("--simd").unwrap_or_else(|| "auto".to_string());
    let selected = Kernel::select(&kernel)?;
    let mtp = args.take("--mtp").is_some();
    let spec = args.take("--spec").is_some();
    ensure!(
        !spec || !mtp && matches!(command.as_str(), "generate" | "serve"),
        "--spec is for generation with a Stage 2 checkpoint"
    );
    let strategy = if spec {
        Strategy::Speculate
    } else if mtp {
        Strategy::Inspect
    } else {
        Strategy::Target
    };
    let image = Image::open_for(Path::new(&path), selected)?;
    let tokenizer = args
        .take("--tokenizer")
        .map(|p| Tokenizer::load(Path::new(&p), &image))
        .transpose()?;
    if command == "tokenize" {
        let tok = tokenizer.as_ref().context("missing --tokenizer")?;
        let mut data = if let Some(texts) = args.json::<Vec<String>>("--texts")? {
            let ids = texts
                .iter()
                .map(|s| tok.encode(s))
                .collect::<Result<Vec<_>>>()?;
            json!({"ids":ids, "texts":ids.iter().map(|v|tok.text(v)).collect::<Vec<_>>()})
        } else {
            let ids = args.input(Some(tok))?;
            ensure!(
                ids.iter().all(|&id| id < image.config().embedding_rows),
                "invalid token ID"
            );
            json!({"ids":ids})
        };
        args.finish()?;
        data["engine"] =
            json!({"device":"cpu","mode":image.mode(),"vocab":image.config().vocab_size});
        println!("{data}");
        return Ok(());
    }
    let model = Model::load(&image)?;
    let c = model.config();
    let lanes = args.number("--batch", 1usize)?;
    let mut output = if lanes != 1 {
        ensure!(
            command == "bench" && !mtp && !spec,
            "--batch is for target-only benchmarks"
        );
        batch::bench(args, &model, threads, &kernel, lanes)?
    } else {
        let mut session = Session::new(&model, threads, &kernel, mtp || spec)?;
        match command.as_str() {
            "parity" => parity(args, c, &mut session, Path::new(&path))?,
            "generate" => generate(args, c, &mut session, strategy, tokenizer.as_ref())?,
            "bench" => bench(args, c, &mut session)?,
            "serve" => {
                return server::serve(
                    args,
                    &model,
                    session,
                    tokenizer.context("serve requires --tokenizer")?,
                    strategy,
                );
            }
            _ => unreachable!(),
        }
    };
    output["engine"] = json!({"device":"cpu","threads":threads,"kernel":format!("{selected:?}"),
        "image_bytes":image.bytes(),"mode":image.mode(),"bos":c.bos_id,"context":c.context,"mtp":mtp || spec,"spec":spec});
    serde_json::to_writer(std::io::stdout().lock(), &output)?;
    println!();
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("kora-rs-v27: {e:#}");
        std::process::exit(1);
    }
}
