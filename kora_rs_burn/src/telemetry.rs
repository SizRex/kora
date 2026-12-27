//! Standalone training telemetry and publication charts. No Burn runtime is needed.
//!
//! Use one writer per run directory. Reopening a run appends to both JSONL logs.
//! Keep raw run metadata private and supply descriptive English names for figures.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepMetric {
    pub step: usize,
    pub phase: String,
    pub tokens_seen: u64,
    pub mix_nll: f64,
    pub base_nll: f64,
    pub bpb: f64,
    pub sigreg: f64,
    pub step_ms: f64,
    pub tok_per_sec: f64,
    pub lr: f64,
    pub amp_scale: f32,
    pub zclip_norms: [f32; 4],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Eval4DomainMetric {
    pub step: usize,
    pub tokens_seen: u64,
    pub seq_len: usize,
    pub en_bpb: f64,
    pub cosmo_bpb: f64,
    pub code_bpb: f64,
    pub wiki_bpb: f64,
    pub mix_bpb: f64,
    pub copy_gain_mix_bpb: f64,
    pub copy_gain_wiki_bpb: f64,
    /// One of raw, tri_linear, tri_quad, pema_short, pema_medium, pema_long.
    pub candidate: String,
}

/// Supply measured throughput after warmup. Sparse log samples alone do not
/// determine elapsed time or the total number of measured tokens.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunSummary {
    pub steps: usize,
    pub tokens_seen: u64,
    pub elapsed_secs: f64,
    pub avg_tok_per_sec: f64,
    pub final_bpb: Option<f64>,
    pub best_eval: Option<Eval4DomainMetric>,
}

pub struct RunLogger {
    dir: PathBuf,
    name: String,
    steps: File,
    evals: File,
}

fn quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\0'..='\u{1f}' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

// Keep number lexemes until the destination type is known. In particular,
// converting a token counter through f64 would lose precision above 2^53.
type Object<'a> = BTreeMap<String, Json<'a>>;

enum Json<'a> {
    Object(Object<'a>),
    Array(Vec<Json<'a>>),
    String(String),
    Number(&'a str),
    Literal,
}

struct Parser<'a>(&'a str);

impl<'a> Parser<'a> {
    fn parse(src: &'a str) -> Result<Json<'a>, String> {
        let mut p = Self(src);
        let value = p.value(0)?;
        p.ws();
        if !p.0.is_empty() {
            return Err("trailing data after JSON value".into());
        }
        Ok(value)
    }

    fn ws(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\t', '\n', '\r']);
    }

    fn eat(&mut self, s: &str) -> bool {
        if let Some(tail) = self.0.strip_prefix(s) {
            self.0 = tail;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, s: &str) -> Result<(), String> {
        if self.eat(s) {
            Ok(())
        } else {
            Err(format!("expected {s:?}"))
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let digits = self
            .0
            .get(..4)
            .filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or("invalid Unicode escape")?;
        self.0 = &self.0[4..];
        Ok(u32::from_str_radix(digits, 16).unwrap())
    }

    fn next_char(&mut self) -> Result<char, String> {
        let c = self.0.chars().next().ok_or("unterminated JSON string")?;
        self.0 = &self.0[c.len_utf8()..];
        Ok(c)
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect("\"")?;
        let mut out = String::new();
        loop {
            let c = match self.next_char()? {
                '"' => return Ok(out),
                '\0'..='\u{1f}' => return Err("unescaped control in string".into()),
                '\\' => match self.next_char()? {
                    c @ ('"' | '/' | '\\') => c,
                    'b' => '\u{08}',
                    'f' => '\u{0c}',
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    'u' => {
                        let mut u = self.hex4()?;
                        if (0xd800..=0xdbff).contains(&u) {
                            self.expect("\\u")?;
                            let low = self.hex4()?;
                            if !(0xdc00..=0xdfff).contains(&low) {
                                return Err("invalid low surrogate".into());
                            }
                            u = 0x10000 + ((u - 0xd800) << 10) + low - 0xdc00;
                        }
                        char::from_u32(u).ok_or("invalid Unicode scalar")?
                    }
                    _ => return Err("invalid JSON escape".into()),
                },
                c => c,
            };
            out.push(c);
        }
    }

    fn digits(&mut self) -> Result<(), String> {
        let prev = self.0.len();
        self.0 = self.0.trim_start_matches(|c: char| c.is_ascii_digit());
        if self.0.len() == prev {
            return Err("expected decimal digit".into());
        }
        Ok(())
    }

    fn value(&mut self, depth: u8) -> Result<Json<'a>, String> {
        if depth > 64 {
            return Err("JSON nesting exceeds 64 levels".into());
        }
        self.ws();
        if self.eat("{") {
            let mut fields = Object::new();
            self.ws();
            if !self.eat("}") {
                loop {
                    self.ws();
                    let key = self.string()?;
                    self.ws();
                    self.expect(":")?;
                    if fields.insert(key, self.value(depth + 1)?).is_some() {
                        return Err("duplicate JSON field".into());
                    }
                    self.ws();
                    if self.eat("}") {
                        break;
                    }
                    self.expect(",")?;
                }
            }
            Ok(Json::Object(fields))
        } else if self.eat("[") {
            let mut items = Vec::new();
            self.ws();
            if !self.eat("]") {
                loop {
                    items.push(self.value(depth + 1)?);
                    self.ws();
                    if self.eat("]") {
                        break;
                    }
                    self.expect(",")?;
                }
            }
            Ok(Json::Array(items))
        } else if self.0.starts_with('"') {
            self.string().map(Json::String)
        } else if self.eat("true") || self.eat("false") || self.eat("null") {
            Ok(Json::Literal)
        } else {
            let start = self.0;
            self.eat("-");
            if !self.eat("0") {
                self.digits()?;
            }
            if self.eat(".") {
                self.digits()?;
            }
            if self.eat("e") || self.eat("E") {
                if !self.eat("+") {
                    self.eat("-");
                }
                self.digits()?;
            }
            Ok(Json::Number(&start[..start.len() - self.0.len()]))
        }
    }
}

fn number<T: std::str::FromStr>(field: &str, value: Option<&Json<'_>>) -> Result<T, String> {
    if let Some(Json::Number(s)) = value
        && let Ok(n) = s.parse()
    {
        return Ok(n);
    }
    Err(format!("missing or invalid number for {field}"))
}

fn string(fields: &Object<'_>, key: &str) -> Result<String, String> {
    match fields.get(key) {
        Some(Json::String(s)) => Ok(s.clone()),
        _ => Err(format!("missing or invalid string for {key}")),
    }
}

fn finite(values: &[f64]) -> Result<(), String> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err("non-finite telemetry value".into())
    }
}

impl StepMetric {
    fn validate(&self) -> Result<(), String> {
        finite(&[
            self.mix_nll,
            self.base_nll,
            self.bpb,
            self.sigreg,
            self.step_ms,
            self.tok_per_sec,
            self.lr,
            self.amp_scale.into(),
        ])?;
        finite(&self.zclip_norms.map(f64::from))
    }

    fn json(&self) -> Result<String, String> {
        self.validate()?;
        let [a, b, c, d] = self.zclip_norms;
        Ok(format!(
            concat!(
                "{{\"step\":{},\"phase\":{},\"tokens_seen\":{},",
                "\"mix_nll\":{:?},\"base_nll\":{:?},\"bpb\":{:?},\"sigreg\":{:?},",
                "\"step_ms\":{:?},\"tok_per_sec\":{:?},\"lr\":{:?},\"amp_scale\":{:?},",
                "\"zclip_norms\":[{:?},{:?},{:?},{:?}]}}"
            ),
            self.step,
            quote(&self.phase),
            self.tokens_seen,
            self.mix_nll,
            self.base_nll,
            self.bpb,
            self.sigreg,
            self.step_ms,
            self.tok_per_sec,
            self.lr,
            self.amp_scale,
            a,
            b,
            c,
            d
        ))
    }

    fn decode(fields: &Object<'_>) -> Result<Self, String> {
        let mut norms = [0.0; 4];
        match fields.get("zclip_norms") {
            Some(Json::Array(items)) if items.len() == 4 => {
                for (norm, item) in norms.iter_mut().zip(items) {
                    *norm = number("zclip_norms", Some(item))?;
                }
            }
            _ => return Err("expected four zclip_norms".into()),
        }
        let float = |key| number(key, fields.get(key));
        let m = Self {
            step: number("step", fields.get("step"))?,
            phase: string(fields, "phase")?,
            tokens_seen: number("tokens_seen", fields.get("tokens_seen"))?,
            mix_nll: float("mix_nll")?,
            base_nll: float("base_nll")?,
            bpb: float("bpb")?,
            sigreg: float("sigreg")?,
            step_ms: float("step_ms")?,
            tok_per_sec: float("tok_per_sec")?,
            lr: float("lr")?,
            amp_scale: number("amp_scale", fields.get("amp_scale"))?,
            zclip_norms: norms,
        };
        m.validate()?;
        Ok(m)
    }
}

impl Eval4DomainMetric {
    fn domains(&self) -> [f64; 5] {
        [
            self.mix_bpb,
            self.en_bpb,
            self.cosmo_bpb,
            self.code_bpb,
            self.wiki_bpb,
        ]
    }

    fn validate(&self) -> Result<(), String> {
        if !matches!(
            self.candidate.as_str(),
            "raw" | "tri_linear" | "tri_quad" | "pema_short" | "pema_medium" | "pema_long"
        ) {
            return Err(
                "candidate must be raw, tri_linear, tri_quad, pema_short, pema_medium or pema_long"
                    .into(),
            );
        }
        finite(&self.domains())?;
        finite(&[self.copy_gain_mix_bpb, self.copy_gain_wiki_bpb])
    }

    fn json(&self) -> Result<String, String> {
        self.validate()?;
        Ok(format!(
            concat!(
                "{{\"step\":{},\"tokens_seen\":{},\"seq_len\":{},",
                "\"en_bpb\":{:?},\"cosmo_bpb\":{:?},\"code_bpb\":{:?},",
                "\"wiki_bpb\":{:?},\"mix_bpb\":{:?},\"copy_gain_mix_bpb\":{:?},",
                "\"copy_gain_wiki_bpb\":{:?},\"candidate\":{}}}"
            ),
            self.step,
            self.tokens_seen,
            self.seq_len,
            self.en_bpb,
            self.cosmo_bpb,
            self.code_bpb,
            self.wiki_bpb,
            self.mix_bpb,
            self.copy_gain_mix_bpb,
            self.copy_gain_wiki_bpb,
            quote(&self.candidate)
        ))
    }

    fn decode(fields: &Object<'_>) -> Result<Self, String> {
        let float = |key| number(key, fields.get(key));
        let e = Self {
            step: number("step", fields.get("step"))?,
            tokens_seen: number("tokens_seen", fields.get("tokens_seen"))?,
            seq_len: number("seq_len", fields.get("seq_len"))?,
            en_bpb: float("en_bpb")?,
            cosmo_bpb: float("cosmo_bpb")?,
            code_bpb: float("code_bpb")?,
            wiki_bpb: float("wiki_bpb")?,
            mix_bpb: float("mix_bpb")?,
            copy_gain_mix_bpb: float("copy_gain_mix_bpb")?,
            copy_gain_wiki_bpb: float("copy_gain_wiki_bpb")?,
            candidate: string(fields, "candidate")?,
        };
        e.validate()?;
        Ok(e)
    }
}

fn load_jsonl<T>(
    path: &Path,
    decode: fn(&Object<'_>) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (index, line) in BufReader::new(file).lines().enumerate() {
        let context = |err: String| format!("{}:{}: {err}", path.display(), index + 1);
        let line = line.map_err(|e| context(e.to_string()))?;
        if line.trim().is_empty() {
            continue;
        }
        match Parser::parse(&line).map_err(context)? {
            Json::Object(fields) => out.push(decode(&fields).map_err(context)?),
            _ => return Err(context("expected a metric object".into())),
        }
    }
    Ok(out)
}

pub fn load_step_metrics(path: &Path) -> Result<Vec<StepMetric>, String> {
    load_jsonl(path, StepMetric::decode)
}

pub fn load_eval_metrics(path: &Path) -> Result<Vec<Eval4DomainMetric>, String> {
    load_jsonl(path, Eval4DomainMetric::decode)
}

fn open_log(path: &Path) -> Result<File, String> {
    let open = || -> std::io::Result<File> {
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(path)?;
        // A JSONL file imported from another tool may lack its last newline.
        if file.metadata()?.len() > 0 {
            let mut last = [0];
            file.seek(SeekFrom::End(-1))?;
            file.read_exact(&mut last)?;
            if last[0] != b'\n' {
                file.write_all(b"\n")?;
            }
        }
        Ok(file)
    };
    open().map_err(|e| format!("{}: {e}", path.display()))
}

fn append(file: &mut File, mut line: String) -> Result<(), String> {
    line.push('\n');
    file.write_all(line.as_bytes())
        .and_then(|_| file.flush())
        .map_err(|e| e.to_string())
}

fn atomic_json(path: &Path, payload: &str) -> Result<(), String> {
    let tmp = path.with_extension("json.tmp");
    let result = fs::write(&tmp, payload).and_then(|_| fs::rename(&tmp, path));
    if let Err(e) = result {
        let _ = fs::remove_file(&tmp);
        return Err(format!("{}: {e}", path.display()));
    }
    Ok(())
}

impl RunLogger {
    /// Record the run name and validated configuration in config.json.
    /// The caller owns the directory and should only reuse it to resume this run.
    pub fn create(run_dir: &Path, run_name: &str, config_json: &str) -> Result<Self, String> {
        Parser::parse(config_json).map_err(|e| format!("invalid run configuration: {e}"))?;
        fs::create_dir_all(run_dir).map_err(|e| format!("{}: {e}", run_dir.display()))?;
        let config = format!(
            "{{\"run_name\":{},\"config\":{}}}\n",
            quote(run_name),
            config_json
        );
        atomic_json(&run_dir.join("config.json"), &config)?;
        Ok(Self {
            dir: run_dir.to_owned(),
            name: run_name.to_owned(),
            steps: open_log(&run_dir.join("metrics.jsonl"))?,
            evals: open_log(&run_dir.join("eval.jsonl"))?,
        })
    }

    pub fn log_step(&mut self, m: &StepMetric) -> Result<(), String> {
        append(&mut self.steps, m.json()?).map_err(|e| format!("metrics.jsonl: {e}"))
    }

    pub fn log_eval(&mut self, e: &Eval4DomainMetric) -> Result<(), String> {
        append(&mut self.evals, e.json()?).map_err(|e| format!("eval.jsonl: {e}"))
    }

    /// Replace summary.json only after the entire new summary is serialized.
    pub fn write_summary(&self, summary: &RunSummary) -> Result<(), String> {
        finite(&[summary.elapsed_secs, summary.avg_tok_per_sec])?;
        let last = match summary.final_bpb {
            Some(v) => {
                finite(&[v])?;
                format!("{v:?}")
            }
            None => "null".into(),
        };
        let eval = summary
            .best_eval
            .as_ref()
            .map(Eval4DomainMetric::json)
            .transpose()?
            .unwrap_or_else(|| "null".into());
        let payload = format!(
            concat!(
                "{{\"run_name\":{},\"steps\":{},\"tokens_seen\":{},",
                "\"elapsed_secs\":{:?},\"avg_tok_per_sec\":{:?},",
                "\"final_bpb\":{},\"best_eval\":{}}}\n"
            ),
            quote(&self.name),
            summary.steps,
            summary.tokens_seen,
            summary.elapsed_secs,
            summary.avg_tok_per_sec,
            last,
            eval
        );
        atomic_json(&self.dir.join("summary.json"), &payload)
    }
}

// Strip unsafe paths before truncation, including paths containing spaces.
// Restrict public labels to printable ASCII and discard experiment switches.
fn label(value: &str, fallback: &str) -> String {
    let end = value
        .as_bytes()
        .windows(3)
        .position(|w| w[0].is_ascii_alphabetic() && w[1] == b':' && matches!(w[2], b'/' | b'\\'))
        .unwrap_or(value.len());
    let prefix = value[..end].split("\\\\").next().unwrap_or_default();
    let mut out = String::new();
    for word in prefix
        .split(|c: char| !c.is_ascii_graphic())
        .filter(|s| !s.is_empty())
    {
        let internal = word
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
            .any(|part| {
                matches!(
                    part.as_bytes(),
                    [b'e' | b'E' | b'd' | b'D' | b'v' | b'V', b'1'..=b'5'] | [b'J' | b'j', b'3']
                )
            });
        if internal || word.starts_with("--") || word.starts_with("V30_") || word.starts_with("L1_")
        {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    if out.is_empty() {
        fallback.to_owned()
    } else {
        out
    }
}

fn xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn run_label(name: &str, index: usize) -> String {
    label(name, &format!("Run {}", index + 1))
}

fn metric(v: f64, decimals: usize) -> String {
    if !v.is_finite() {
        return "n/a".into();
    }
    if v.abs() >= 1e8 || (v != 0.0 && v.abs() < 10f64.powi(-(decimals as i32))) {
        return format!("{v:.3e}");
    }
    format!("{v:.decimals$}")
}

/// GitHub Markdown in input order. Positive gains indicate lower BPB with copying.
pub fn build_comparison_table(evals: &[(String, Eval4DomainMetric)]) -> String {
    let mut out = String::from(concat!(
        "| Run | Candidate | Step | Tokens | Context | Mix BPB | EN | Cosmo | Code | OOD Wiki BPB | Mix gain | Wiki gain |\n",
        "|:----|:----------|-----:|-------:|--------:|--------:|---:|------:|-----:|-------------:|---------:|----------:|\n"
    ));
    for (i, (name, eval)) in evals.iter().enumerate() {
        let name = xml(&run_label(name, i))
            .replace('\\', "&#92;")
            .replace('|', "&#124;");
        let candidate = match eval.candidate.as_str() {
            "raw" => "Raw",
            "tri_linear" => "Tri-SWA linear",
            "tri_quad" => "Tri-SWA quadratic",
            "pema_short" => "Power-EMA short",
            "pema_medium" => "Power-EMA medium",
            "pema_long" => "Power-EMA long",
            _ => "Unknown",
        };
        write!(
            out,
            "| {name} | {candidate} | {} | {} | {} |",
            eval.step, eval.tokens_seen, eval.seq_len
        )
        .unwrap();
        for v in eval
            .domains()
            .into_iter()
            .chain([eval.copy_gain_mix_bpb, eval.copy_gain_wiki_bpb])
        {
            write!(out, " {} |", metric(v, 5)).unwrap();
        }
        out.push('\n');
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvgTheme {
    Dark,
    Light,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunSeries {
    pub name: String,
    /// Chronological samples. An all-zero token counter selects the step axis.
    pub metrics: Vec<StepMetric>,
    /// For 0 < alpha < 1, show the raw trace behind its exponential moving average.
    pub ema_alpha: Option<f64>,
}

impl RunSeries {
    pub fn new(name: impl Into<String>, metrics: Vec<StepMetric>) -> Self {
        Self {
            name: name.into(),
            metrics,
            ema_alpha: None,
        }
    }

    pub fn with_ema(mut self, alpha: f64) -> Self {
        self.ema_alpha = Some(alpha);
        self
    }

    fn alpha(&self) -> Option<f64> {
        self.ema_alpha.filter(|&a| a > 0.0 && a < 1.0)
    }

    // Omit skipped groups before choosing the axes or updating the EMA.
    // Nonfinite measurements still break the trace at their original step.
    fn bpb_steps(&self) -> impl Iterator<Item = &StepMetric> {
        self.metrics.iter().filter(|m| {
            m.phase != "stage4-rlvr-skipped"
                && !(m.bpb <= 0.0 && m.mix_nll == 0.0 && m.phase.ends_with("-skipped"))
        })
    }
}

/// Enclose both endpoints in a 1/2/5 scale. Bound the tick count even when
/// rounding to the next tick would no longer advance a floating-point value.
pub fn nice_ticks(min: f64, max: f64, target: usize) -> Vec<f64> {
    if !min.is_finite() || !max.is_finite() {
        return vec![0.0, 1.0];
    }
    let (mut lo, mut hi) = (min.min(max), min.max(max));
    if lo == hi {
        if lo == 0.0 {
            return vec![0.0, 1.0];
        }
        let pad = (lo.abs() * 0.05).max(f64::from_bits(1));
        lo = (lo - pad).max(f64::MIN);
        hi = (hi + pad).min(f64::MAX);
    }
    let interval = (hi - lo) / (target.clamp(2, 20) - 1) as f64;
    let base = 10.0_f64.powf(interval.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|n| n * base)
        .find(|&v| v >= interval)
        .unwrap_or(interval);
    if !step.is_finite() || step <= 0.0 {
        return vec![lo, hi];
    }
    let first = (lo / step).floor();
    let count = ((hi / step).ceil() - first).clamp(1.0, 22.0) as usize;
    let ticks: Vec<_> = (0..=count).map(|i| (first + i as f64) * step).collect();
    if ticks[0] > lo
        || ticks[count] < hi
        || !ticks.iter().all(|v| v.is_finite())
        || ticks.windows(2).any(|p| p[0] >= p[1])
    {
        return vec![lo, hi];
    }
    ticks
}

fn scale(ticks: &[f64], v: f64, start: f64, end: f64) -> f64 {
    let lo = ticks[0];
    let hi = ticks[ticks.len() - 1];
    let fraction = if (hi - lo).is_finite() {
        (v - lo) / (hi - lo)
    } else {
        (v / 2.0 - lo / 2.0) / (hi / 2.0 - lo / 2.0)
    };
    start + (end - start) * fraction.clamp(0.0, 1.0)
}

fn tick_text(v: f64, ticks: &[f64]) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let step = ticks[1] - ticks[0];
    let precision = (-step.log10() - 1e-7).ceil().clamp(0.0, 16.0) as usize;
    if v.abs() < 1e-5 || v.abs() >= 1e7 {
        let places = (v.abs().log10() - step.log10()).ceil().clamp(0.0, 15.0) as usize;
        format!("{v:.places$e}")
    } else {
        format!("{v:.precision$}")
    }
}

#[derive(Clone, Copy)]
struct Palette {
    bg: &'static str,
    card: &'static str,
    grid: &'static str,
    text: &'static str,
    muted: &'static str,
    accents: [&'static str; 6],
}

impl SvgTheme {
    fn palette(self) -> Palette {
        match self {
            Self::Dark => Palette {
                bg: "#0D1117",
                card: "#161B22",
                grid: "#30363D",
                text: "#E6EDF3",
                muted: "#8B949E",
                accents: [
                    "#58A6FF", "#E69F00", "#39C5A0", "#D895C3", "#F78166", "#B6A1FF",
                ],
            },
            Self::Light => Palette {
                bg: "#FFFFFF",
                card: "#F6F8FA",
                grid: "#D0D7DE",
                text: "#1F2328",
                muted: "#656D76",
                accents: [
                    "#006BA6", "#A45100", "#007354", "#984A80", "#B63F2F", "#6F52AB",
                ],
            },
        }
    }
}

impl Palette {
    fn accent(self, index: usize) -> &'static str {
        self.accents[index % self.accents.len()]
    }
}

const WIDTH: f64 = 1000.0;
const HEADER: f64 = 88.0;

struct Chart {
    svg: String,
    colors: Palette,
}

fn shortened(s: &str, limit: usize) -> String {
    if s.len() > limit {
        format!("{}...", &s[..limit - 3])
    } else {
        s.to_owned()
    }
}

impl Chart {
    fn new(theme: SvgTheme, title: &str, subtitle: &str, height: f64) -> Self {
        let c = theme.palette();
        let title = label(title, "Kora");
        let subtitle = label(subtitle, "");
        let svg = format!(
            concat!(
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{0}\" height=\"{1}\" ",
                "viewBox=\"0 0 {0} {1}\" role=\"img\" aria-labelledby=\"chart-title chart-desc\" font-family=\"-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif\">\n",
                "<title id=\"chart-title\">{2}</title>\n<desc id=\"chart-desc\">{3}</desc>\n",
                "<rect width=\"{0}\" height=\"{1}\" fill=\"{4}\"/>\n",
                "<rect x=\"20\" y=\"{5}\" width=\"960\" height=\"{6}\" rx=\"12\" fill=\"{7}\" stroke=\"{8}\"/>\n"
            ),
            WIDTH,
            height,
            xml(&title),
            xml(&subtitle),
            c.bg,
            HEADER,
            height - HEADER - 20.0,
            c.card,
            c.grid
        );
        let mut chart = Self { svg, colors: c };
        chart.text(32.0, 39.0, &shortened(&title, 66), "start", 23, true);
        chart.text(32.0, 65.0, &shortened(&subtitle, 115), "start", 14, false);
        chart
    }

    fn finish(mut self) -> String {
        self.svg.push_str("</svg>\n");
        self.svg
    }

    fn text(&mut self, x: f64, y: f64, s: &str, anchor: &str, size: usize, bold: bool) {
        let (weight, color) = if bold {
            (600, self.colors.text)
        } else {
            (400, self.colors.muted)
        };
        writeln!(self.svg, r#"<text x="{x:.2}" y="{y:.2}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{}</text>"#, xml(s)).unwrap();
    }

    fn number(&mut self, x: f64, y: f64, s: &str, anchor: &str, color: &str) {
        writeln!(self.svg, r#"<text x="{x:.2}" y="{y:.2}" text-anchor="{anchor}" font-family="ui-monospace, Consolas, monospace" font-size="13" fill="{color}">{}</text>"#, xml(s)).unwrap();
    }

    fn line(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, color: &str) {
        writeln!(
            self.svg,
            r#"<path d="M{x1:.2} {y1:.2} L{x2:.2} {y2:.2}" fill="none" stroke="{color}"/>"#
        )
        .unwrap();
    }

    fn legend(&mut self, names: &[String]) -> f64 {
        for (i, name) in names.iter().enumerate() {
            let x = 48.0 + 304.0 * (i % 3) as f64;
            let y = HEADER + 31.0 + 28.0 * (i / 3) as f64;
            let color = self.colors.accent(i);
            writeln!(
                self.svg,
                r#"<rect x="{x}" y="{}" width="18" height="4" rx="2" fill="{color}"/>"#,
                y - 6.0
            )
            .unwrap();
            self.text(x + 27.0, y, &shortened(name, 32), "start", 14, true);
        }
        let bottom = HEADER + legend_height(names.len());
        self.line(44.0, bottom, 956.0, bottom, self.colors.grid);
        bottom
    }

    fn grid_x(&mut self, ticks: &[f64], left: f64, right: f64, top: f64, bottom: f64) {
        for &v in ticks {
            let x = scale(ticks, v, left, right);
            self.line(x, top, x, bottom, self.colors.grid);
            self.number(
                x,
                bottom + 24.0,
                &tick_text(v, ticks),
                "middle",
                self.colors.muted,
            );
        }
    }

    fn empty(theme: SvgTheme, title: &str, subtitle: &str) -> String {
        let mut chart = Self::new(theme, title, subtitle, 230.0);
        chart.text(WIDTH / 2.0, 154.0, "No data available", "middle", 15, false);
        chart.finish()
    }
}

fn legend_height(count: usize) -> f64 {
    24.0 + 28.0 * count.div_ceil(3) as f64
}

/// Plot BPB against millions of tokens when every series has token counts.
/// Otherwise use steps for the entire chart so the units never mix.
pub fn render_bpb_curve_svg(
    runs: &[RunSeries],
    title: &str,
    subtitle: &str,
    theme: SvgTheme,
) -> String {
    let runs: Vec<_> = runs
        .iter()
        .filter(|r| r.bpb_steps().any(|m| m.bpb.is_finite()))
        .collect();
    if runs.is_empty() {
        return Chart::empty(theme, title, subtitle);
    }
    let tokens = runs.iter().all(|r| {
        r.bpb_steps()
            .any(|m| m.tokens_seen > 0 && m.bpb.is_finite())
    });
    let x_value = |m: &StepMetric| {
        if tokens {
            m.tokens_seen as f64 / 1e6
        } else {
            m.step as f64
        }
    };
    let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
    for m in runs
        .iter()
        .flat_map(|r| r.bpb_steps())
        .filter(|m| m.bpb.is_finite())
    {
        xmin = xmin.min(x_value(m));
        xmax = xmax.max(x_value(m));
        ymin = ymin.min(m.bpb);
        ymax = ymax.max(m.bpb);
    }
    if xmin == xmax {
        xmin = 0.0;
        if xmax == 0.0 {
            xmax = 1.0;
        }
    }
    let target = if tokens {
        7
    } else {
        (xmax - xmin).min(6.0) as usize + 1
    };
    let xticks = nice_ticks(xmin, xmax, target);
    let yticks = nice_ticks(ymin, ymax, 7);
    let names = runs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let name = run_label(&r.name, i);
            match r.alpha() {
                Some(a) => format!("{} (EMA {a})", shortened(&name, 20)),
                None => name,
            }
        })
        .collect::<Vec<_>>();
    let top = HEADER + legend_height(names.len()) + 44.0;
    let bottom = top + 312.0_f64.max(names.len() as f64 * 30.0);
    let (left, right) = (130.0, 828.0);
    let px = |m: &StepMetric| scale(&xticks, x_value(m), left, right);
    let py = |v| scale(&yticks, v, bottom, top);
    let mut chart = Chart::new(theme, title, subtitle, bottom + 90.0);
    let c = chart.colors;
    chart.legend(&names);
    chart.grid_x(&xticks, left, right, top, bottom);
    for &v in &yticks {
        let y = py(v);
        chart.line(left, y, right, y, c.grid);
        chart.number(left - 14.0, y + 4.5, &tick_text(v, &yticks), "end", c.muted);
    }
    chart.text(left - 14.0, top - 20.0, "BPB", "end", 13, true);
    chart.text(
        (left + right) / 2.0,
        bottom + 51.0,
        if tokens { "Tokens (M)" } else { "Step" },
        "middle",
        14,
        true,
    );

    let mut ends = Vec::new();
    for (i, run) in runs.iter().enumerate() {
        let color = c.accent(i);
        let alpha = run.alpha();
        let mut raw = String::new();
        let mut smooth = String::new();
        let mut previous: Option<f64> = None;
        let mut endpoint = None;
        for m in run.bpb_steps() {
            if !m.bpb.is_finite() {
                previous = None;
                continue;
            }
            let cmd = if previous.is_none() { 'M' } else { 'L' };
            let x = px(m);
            write!(raw, "{cmd}{x:.2} {:.2}", py(m.bpb)).unwrap();
            let mut value = m.bpb;
            if let Some(a) = alpha {
                if let Some(p) = previous {
                    value = a * m.bpb + (1.0 - a) * p;
                }
                write!(smooth, "{cmd}{x:.2} {:.2}", py(value)).unwrap();
            }
            previous = Some(value);
            endpoint = Some((py(value), x, value, i));
        }
        let trace = |chart: &mut Chart, path: &str, width: f64, opacity: f64| {
            writeln!(chart.svg, r#"<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" stroke-opacity="{opacity}" stroke-linecap="round" stroke-linejoin="round"/>"#).unwrap();
        };
        if alpha.is_some() {
            trace(&mut chart, &raw, 1.25, 0.32);
            trace(&mut chart, &smooth, 2.5, 1.0);
        } else {
            trace(&mut chart, &raw, 2.5, 1.0);
        }
        if let Some(end) = endpoint {
            ends.push(end);
        }
    }

    // Sort callouts by height, reserving room below each for all remaining rows.
    ends.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut next = top;
    for (k, &(y, x, value, i)) in ends.iter().enumerate() {
        let color = c.accent(i);
        let last = bottom - (ends.len() - k - 1) as f64 * 29.0;
        let badge_y = y.max(next).min(last);
        next = badge_y + 29.0;
        writeln!(chart.svg, r#"<path d="M{x:.2} {y:.2} H836 L854 {badge_y:.2}" stroke="{color}" stroke-opacity="0.7" fill="none" stroke-dasharray="3 3"/>"#).unwrap();
        writeln!(chart.svg, r#"<circle cx="{x:.2}" cy="{y:.2}" r="4" fill="{color}" stroke="{}" stroke-width="1.5"/>"#, c.card).unwrap();
        writeln!(chart.svg, r#"<rect x="854" y="{:.2}" width="106" height="24" rx="6" fill="{}" stroke="{color}"/>"#, badge_y - 12.0, c.bg).unwrap();
        chart.number(907.0, badge_y + 4.5, &metric(value, 5), "middle", c.text);
    }
    chart.finish()
}

fn render_bars(
    groups: &[(String, Vec<f64>)],
    legend: &[String],
    title: &str,
    subtitle: &str,
    theme: SvgTheme,
) -> String {
    let valid = |v: f64| v.is_finite() && v >= 0.0;
    let Some(max) = groups
        .iter()
        .flat_map(|(_, row)| row.iter().copied())
        .filter(|&v| valid(v))
        .reduce(f64::max)
    else {
        return Chart::empty(theme, title, subtitle);
    };
    let ticks = nice_ticks(0.0, max, 7);
    let grouped = !legend.is_empty();
    let top = HEADER
        + if grouped {
            legend_height(legend.len()) + 20.0
        } else {
            24.0
        };
    let stride = if grouped {
        26.0 * legend.len() as f64 + 20.0
    } else {
        48.0
    };
    let bottom = top + stride * groups.len() as f64;
    let (left, right) = (226.0, 842.0);
    let mut chart = Chart::new(theme, title, subtitle, bottom + 76.0);
    let c = chart.colors;
    if grouped {
        chart.legend(legend);
    }
    chart.grid_x(&ticks, left, right, top, bottom);
    for (i, (name, values)) in groups.iter().enumerate() {
        let center = top + (i as f64 + 0.5) * stride;
        chart.text(
            left - 18.0,
            center + 5.0,
            &shortened(name, 22),
            "end",
            14,
            true,
        );
        if grouped && i > 0 {
            let y = center - 0.5 * stride;
            chart.line(44.0, y, 956.0, y, c.grid);
        }
        for (j, &v) in values.iter().enumerate() {
            let y = center + (j as f64 - (values.len() - 1) as f64 / 2.0) * 26.0;
            if !valid(v) {
                chart.number(left + 10.0, y + 4.5, "n/a", "start", c.muted);
                continue;
            }
            let x = scale(&ticks, v, left, right);
            let height = if grouped { 16.0 } else { 21.0 };
            let color = c.accent(j);
            let decimals = if grouped {
                5
            } else if v.fract() == 0.0 {
                0
            } else {
                2
            };
            let value = metric(v, decimals);
            let series = legend.get(j).map_or("", String::as_str);
            writeln!(
                chart.svg,
                r#"<rect x="{left}" y="{:.2}" width="{:.2}" height="{height}" rx="3" fill="{color}"><title>{} {} {value}</title></rect>"#,
                y - height / 2.0, x - left, xml(name), xml(series)
            ).unwrap();
            chart.number(x + 10.0, y + 4.5, &value, "start", c.text);
        }
    }
    chart.finish()
}

/// Side-by-side runs on the same zero-based scale in all five groups.
pub fn render_4domain_comparison_svg(
    evals: &[(String, Eval4DomainMetric)],
    title: &str,
    theme: SvgTheme,
) -> String {
    let legend = evals
        .iter()
        .enumerate()
        .map(|(i, (name, _))| run_label(name, i))
        .collect::<Vec<_>>();
    let groups = ["Mix BPB", "EN", "Cosmo", "Code", "OOD Wiki BPB"]
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            (
                name.to_owned(),
                evals.iter().map(|(_, m)| m.domains()[i]).collect(),
            )
        })
        .collect::<Vec<_>>();
    render_bars(
        &groups,
        &legend,
        title,
        "Bits per byte across held-out domains  /  Lower is better",
        theme,
    )
}

/// Horizontal throughput bars retain input order and use a shared zero baseline.
pub fn render_throughput_svg(
    bars: &[(String, f64)],
    title: &str,
    unit: &str,
    theme: SvgTheme,
) -> String {
    let groups = bars
        .iter()
        .enumerate()
        .map(|(i, (name, v))| (run_label(name, i), vec![*v]))
        .collect::<Vec<_>>();
    let subtitle = format!("Throughput ({})  /  Higher is better", label(unit, "tok/s"));
    render_bars(&groups, &[], title, &subtitle, theme)
}

/// Match the repository naming convention: stem_dark.svg and stem_light.svg.
pub fn write_dual_theme_svgs(
    out_dir: &Path,
    stem: &str,
    dark_svg: &str,
    light_svg: &str,
) -> Result<(PathBuf, PathBuf), String> {
    if stem.trim().is_empty() || matches!(stem, "." | "..") || stem.contains(['/', '\\', ':', '\0'])
    {
        return Err("expected a file stem without directories".into());
    }
    fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let dark = out_dir.join(format!("{stem}_dark.svg"));
    let light = out_dir.join(format!("{stem}_light.svg"));
    for (path, data) in [(&dark, dark_svg), (&light, light_svg)] {
        fs::write(path, data).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok((dark, light))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "kora-telemetry-test-{}-{}",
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

    fn step() -> StepMetric {
        StepMetric {
            step: 7,
            phase: "warm \"up\" \\ \n\r\t\u{0c}\u{08}\0\u{1f}\u{2603}\u{1f680}".into(),
            tokens_seen: u64::MAX,
            mix_nll: 2.1,
            base_nll: 2.3,
            bpb: 1.15,
            sigreg: -0.0,
            step_ms: 0.000043,
            tok_per_sec: 1.237e10,
            lr: 1.2e-6,
            amp_scale: 65536.0,
            zclip_norms: [0.0, 0.025, f32::MAX, f32::MIN_POSITIVE],
        }
    }

    fn eval() -> Eval4DomainMetric {
        Eval4DomainMetric {
            step: 20,
            tokens_seen: (1 << 53) + 1,
            seq_len: 4096,
            en_bpb: 1.3,
            cosmo_bpb: 1.4,
            code_bpb: 1.1,
            wiki_bpb: 1.6,
            mix_bpb: 1.28,
            copy_gain_mix_bpb: 0.01,
            copy_gain_wiki_bpb: -0.005,
            candidate: "tri_linear".into(),
        }
    }

    #[test]
    fn jsonl_round_trip_while_open() {
        let dir = Scratch::new();
        let mut logger = RunLogger::create(&dir.0, "test \"run\"", r#"{"seed":4829}"#).unwrap();
        let m = step();
        logger.log_step(&m).unwrap();
        let path = dir.0.join("metrics.jsonl");
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(text.lines().count(), 1);
        assert!(text.ends_with('\n'));
        assert!(text.contains(r#"\"up\" \\ \n\r\t\f\b\u0000\u001f"#));
        let steps = load_step_metrics(&path).unwrap();
        assert!(steps[0].sigreg.is_sign_negative());
        assert_eq!(steps, [m]);
        let mut expected = Vec::new();
        for candidate in ["raw", "tri_linear", "tri_quad"] {
            let e = Eval4DomainMetric {
                candidate: candidate.into(),
                ..eval()
            };
            logger.log_eval(&e).unwrap();
            expected.push(e);
        }
        assert_eq!(
            load_eval_metrics(&dir.0.join("eval.jsonl")).unwrap(),
            expected
        );
    }

    #[test]
    fn resume_accepts_imported_records_and_unknown_fields() {
        let dir = Scratch::new();
        let path = dir.0.join("metrics.jsonl");
        let imported = StepMetric {
            phase: "a/\u{1f680}".into(),
            ..step()
        };
        let row = imported
            .json()
            .unwrap()
            .replace("a/\u{1f680}", r#"a\/\ud83d\ude80"#)
            .replace(
                "\"step\":7",
                r#""extra": [null, true, false, {"step": 42}], "\u0073tep": 7"#,
            )
            .replace("\"lr\":1.2e-6", "\"lr\":12E-7");
        fs::write(&path, format!("\r\n  {row} ")).unwrap();
        let mut logger = RunLogger::create(&dir.0, "resume", "{}").unwrap();
        logger.log_step(&step()).unwrap();
        assert_eq!(load_step_metrics(&path).unwrap(), [imported, step()]);
        drop(logger);
        let mut resumed = RunLogger::create(&dir.0, "resume", "{}").unwrap();
        resumed.log_step(&step()).unwrap();
        assert_eq!(load_step_metrics(&path).unwrap().len(), 3);
    }

    #[test]
    fn rejects_invalid_json_and_nonfinite_metrics() {
        for input in [
            "1.",
            "00",
            "1e",
            "1e+",
            "-.5",
            "+123",
            "NaN",
            "[0,]",
            "false false",
            r#"{"a":1,"a":2}"#,
            r#""\uD830""#,
            r#""\uDC00""#,
            r#""\q""#,
            "\"a\nb\"",
        ] {
            assert!(Parser::parse(input).is_err(), "{input}");
        }
        assert!(Parser::parse(&"[".repeat(200)).is_err());
        let dir = Scratch::new();
        assert!(RunLogger::create(&dir.0, "run", "{} trash").is_err());
        let mut logger = RunLogger::create(&dir.0, "run", "{}").unwrap();
        let mut m = step();
        m.zclip_norms[2] = f32::INFINITY;
        assert!(logger.log_step(&m).is_err());
        m = step();
        m.step_ms = f64::NAN;
        assert!(logger.log_step(&m).is_err());
        let mut e = eval();
        e.candidate = "other".into();
        assert!(logger.log_eval(&e).is_err());
        e = eval();
        e.copy_gain_mix_bpb = f64::NEG_INFINITY;
        assert!(logger.log_eval(&e).is_err());
        assert!(
            load_step_metrics(&dir.0.join("metrics.jsonl"))
                .unwrap()
                .is_empty()
        );
        assert!(
            load_eval_metrics(&dir.0.join("eval.jsonl"))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn reader_reports_path_and_line() {
        let dir = Scratch::new();
        let path = dir.0.join("bad.jsonl");
        let good = step().json().unwrap();
        for bad in [
            good.replace("\"step\":7", "\"step\":-1"),
            good.replace("65536.0", "1e100"),
            good.replace("1.15", "1e9999"),
            good.replace("\"zclip_norms\":[", "\"zclip_norms\":[0,"),
            "{\"step\":".into(),
        ] {
            fs::write(&path, format!("{good}\n\n{bad}")).unwrap();
            assert!(
                load_step_metrics(&path)
                    .unwrap_err()
                    .contains("bad.jsonl:3:")
            );
        }
        fs::write(&path, eval().json().unwrap().replace("tri_linear", "test")).unwrap();
        assert!(load_eval_metrics(&path).unwrap_err().contains("candidate"));
    }

    #[test]
    fn summary_replaces_existing_file_only_with_valid_json() {
        let dir = Scratch::new();
        let logger = RunLogger::create(&dir.0, "a\nb", r#"{"flags":[true,null]}"#).unwrap();
        let config = fs::read_to_string(dir.0.join("config.json")).unwrap();
        assert!(Parser::parse(&config).is_ok());
        assert!(config.contains(r#""run_name":"a\nb""#));
        let path = dir.0.join("summary.json");
        let mut summary = RunSummary::default();
        logger.write_summary(&summary).unwrap();
        assert!(
            fs::read_to_string(&path)
                .unwrap()
                .contains("\"best_eval\":null")
        );
        summary.steps = 20;
        summary.final_bpb = Some(1.19);
        summary.best_eval = Some(eval());
        logger.write_summary(&summary).unwrap();
        let saved = fs::read_to_string(&path).unwrap();
        let Ok(Json::Object(fields)) = Parser::parse(&saved) else {
            panic!("invalid summary")
        };
        let Some(Json::Object(best)) = fields.get("best_eval") else {
            panic!("missing best_eval")
        };
        assert_eq!(Eval4DomainMetric::decode(best).unwrap(), eval());
        summary.elapsed_secs = f64::INFINITY;
        assert!(logger.write_summary(&summary).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), saved);
        assert!(!dir.0.join("summary.json.tmp").exists());
    }

    #[test]
    fn nice_ticks_bound_flat_tiny_large_and_negative_ranges() {
        for (lo, hi) in [
            (0.0, 0.0),
            (1.3, 1.3),
            (-50.0, -50.0),
            (1e-10, 4e-10),
            (1.0, 1.00000001),
            (0.0, 8e12),
            (-3.25, 2.4),
            (-25.5, -12.0),
            (f64::MIN, f64::MAX),
            (0.0, f64::from_bits(1)),
        ] {
            let ticks = nice_ticks(lo, hi, 6);
            assert!((2..=10).contains(&ticks.len()));
            assert!(ticks.iter().all(|v| v.is_finite()));
            assert!(ticks.windows(2).all(|p| p[0] < p[1]));
            assert!(ticks[0] <= lo && ticks[ticks.len() - 1] >= hi);
            assert_eq!(ticks, nice_ticks(hi, lo, 6));
            assert!(scale(&ticks, lo, 0.0, 1.0).is_finite());
        }
        let tiny = nice_ticks(1.0, 1.00000001, 6);
        assert!(
            tiny.windows(2)
                .all(|p| tick_text(p[0], &tiny) != tick_text(p[1], &tiny))
        );
        assert_eq!(nice_ticks(0.0, 10.0, 6), [0., 2., 4., 6., 8., 10.]);
        assert_eq!(nice_ticks(f64::NAN, 1.0, 0), [0., 1.]);
    }

    // Check nesting and entities for the small SVG vocabulary emitted here.
    fn validate_svg(svg: &str, theme: SvgTheme) {
        assert!(svg.starts_with("<svg ") && svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("viewBox=\"0 0 1000 "));
        assert!(svg.is_ascii() && !svg.contains("NaN") && !svg.contains("inf\""));
        assert!(svg.contains("aria-labelledby=\"chart-title chart-desc\""));
        let palette = theme.palette();
        for color in [
            palette.bg,
            palette.card,
            palette.grid,
            palette.text,
            palette.muted,
        ] {
            assert!(svg.contains(color), "missing {color}");
        }
        for entity in svg.split('&').skip(1) {
            assert!(
                ["amp;", "lt;", "gt;", "quot;", "apos;"]
                    .iter()
                    .any(|e| entity.starts_with(e))
            );
        }
        let mut stack = Vec::new();
        for part in svg.split('<').skip(1) {
            let (tag, text) = part.split_once('>').expect("unterminated tag");
            assert!(!text.contains('>'));
            if let Some(close) = tag.strip_prefix('/') {
                assert_eq!(stack.pop(), Some(close));
            } else {
                let name = tag.split_ascii_whitespace().next().unwrap();
                assert!(matches!(
                    name,
                    "svg" | "title" | "desc" | "text" | "path" | "rect" | "circle"
                ));
                assert_eq!(tag.matches('"').count() % 2, 0);
                if !tag.ends_with('/') {
                    stack.push(name);
                }
            }
        }
        assert!(stack.is_empty());
    }

    fn series() -> RunSeries {
        let points = [1.5, 1.25, 1.0]
            .into_iter()
            .enumerate()
            .map(|(i, bpb)| StepMetric {
                step: i,
                tokens_seen: i as u64 * 1_000_000,
                bpb,
                ..StepMetric::default()
            })
            .collect();
        RunSeries::new("Compute & memory", points)
    }

    #[test]
    fn all_charts_escape_labels_in_both_themes() {
        let title = "A < B & \"C\" > 'D' \u{0416}\u{044f}\0";
        let name = format!(
            "Device E2_AdaSemReg (j3) D4 --internal {}:{}Private Folder",
            "Q", '\\'
        );
        for theme in [SvgTheme::Dark, SvgTheme::Light] {
            let curve =
                render_bpb_curve_svg(&[series().with_ema(0.5), series()], title, &name, theme);
            let domains = render_4domain_comparison_svg(
                &[(name.clone(), eval()), ("Other".into(), eval())],
                title,
                theme,
            );
            let throughput =
                render_throughput_svg(&[(name.clone(), 42_500.0)], title, "tok/s & peak", theme);
            for chart in [&curve, &domains, &throughput] {
                validate_svg(chart, theme);
                assert!(chart.contains("A &lt; B &amp; &quot;C&quot; &gt; &apos;D&apos;"));
                assert!(chart.contains("Device"));
                assert!(!chart.contains("Private") && !chart.contains("Q:"));
                assert!(!chart.contains("E2_") && !chart.contains("--internal"));
                assert!(!chart.contains("(j3)") && !chart.contains(" D4"));
            }
            assert!(curve.contains("Tokens (M)") && curve.contains("EMA 0.5"));
            assert!(curve.contains("1.18750") && curve.contains("1.00000"));
            assert_eq!(curve.matches("<circle ").count(), 2);
            for name in ["Mix BPB", "EN", "Cosmo", "Code", "OOD Wiki BPB"] {
                assert!(domains.contains(name));
            }
            assert!(throughput.contains("42500") && throughput.contains("tok/s &amp; peak"));
        }
    }

    #[test]
    fn skipped_rlvr_groups_leave_bpb_axes_traces_and_ema_unchanged() {
        let render = |runs: &[RunSeries]| render_bpb_curve_svg(runs, "Loss", "", SvgTheme::Dark);
        let mut run = series().with_ema(0.5);
        for m in &mut run.metrics {
            m.tokens_seen = 0;
        }
        let expected = render(std::slice::from_ref(&run));
        let skipped = StepMetric {
            phase: "stage4-rlvr-skipped".into(),
            step: 99,
            tokens_seen: 100_000_000,
            ..StepMetric::default()
        };
        let only_skips = RunSeries::new("Skipped", vec![skipped.clone()]);
        assert_eq!(render(std::slice::from_ref(&only_skips)), render(&[]));
        run.metrics.insert(1, skipped.clone());
        run.metrics.push(StepMetric {
            bpb: 9.0,
            mix_nll: 8.0,
            ..skipped.clone()
        });
        run.metrics.push(StepMetric {
            phase: "other-skipped".into(),
            ..skipped
        });
        assert_eq!(render(&[only_skips, run]), expected);
    }

    #[test]
    fn no_data_steps_and_overlapping_endpoints() {
        let theme = SvgTheme::Dark;
        for svg in [
            render_bpb_curve_svg(&[], "Curve", "", theme),
            render_4domain_comparison_svg(&[], "Comparison", theme),
            render_throughput_svg(&[("CPU".into(), f64::NAN)], "Throughput", "tok/s", theme),
        ] {
            validate_svg(&svg, theme);
            assert!(svg.contains("No data available"));
        }
        let mut run = series();
        for m in &mut run.metrics {
            m.tokens_seen = 0;
            m.bpb = 0.75;
        }
        let curve = render_bpb_curve_svg(&vec![run; 12], "Runs", "Flat", theme);
        validate_svg(&curve, theme);
        assert!(curve.contains(">Step<") && !curve.contains("Tokens (M)"));
        let badges: std::collections::BTreeSet<_> =
            curve.lines().filter(|s| s.contains(">0.75000<")).collect();
        assert_eq!(badges.len(), 12);
    }

    #[test]
    fn comparison_table_keeps_order_and_is_safe_for_markdown() {
        let table =
            build_comparison_table(&[("First | A\nB".into(), eval()), ("Second".into(), eval())]);
        assert_eq!(table.lines().count(), 4);
        assert!(table.contains("First &#124; A B"));
        assert!(table.find("First") < table.find("Second"));
        assert!(
            table.contains("1.28000 | 1.30000 | 1.40000 | 1.10000 | 1.60000 | 0.01000 | -0.00500")
        );
    }

    #[test]
    fn dual_theme_files_match_inputs() {
        let dir = Scratch::new();
        let out = dir.0.join("figures");
        let chart = |theme| render_bpb_curve_svg(&[series()], "Training", "Example", theme);
        let dark = chart(SvgTheme::Dark);
        let light = chart(SvgTheme::Light);
        let (a, b) = write_dual_theme_svgs(&out, "training", &dark, &light).unwrap();
        assert_eq!(a, out.join("training_dark.svg"));
        assert_eq!(b, out.join("training_light.svg"));
        assert_eq!(fs::read_to_string(a).unwrap(), dark);
        assert_eq!(fs::read_to_string(b).unwrap(), light);
        assert!(write_dual_theme_svgs(&out, "../outside", &dark, &light).is_err());
    }
}
