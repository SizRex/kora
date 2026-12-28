//! Local, single-engine ChatML REPL and OpenAI JSON and SSE endpoints.
//! Each connection serves one bounded request. Bind to loopback for local use.
//! HTTP accepts one completion, up to 65,536 new tokens and up to four custom
//! stops. The engine is responsible for enforcing its own context limit.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub stop_sequences: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 64,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed: 4829,
            stop_sequences: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompletionResult {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub mean_copy_weight: f32,
    pub elapsed_ms: f64,
    pub finish_reason: String, // "stop" or "length"
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub trait InferenceEngine {
    fn model_name(&self) -> &str;

    /// Validate a plain prompt or one chat message before HTTP commits an
    /// SSE response. Engines with a restricted alphabet can reject input
    /// here with HTTP 400. Existing engines accept all text by default.
    fn validate_input(&self, _text: &str) -> Result<(), String> {
        Ok(())
    }

    fn complete_text(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
    ) -> Result<CompletionResult, String>;
    fn complete_chat(
        &mut self,
        messages: &[ChatMessage],
        params: &SamplingParams,
    ) -> Result<CompletionResult, String>;

    /// Deliver UTF-8 fragments in order. Streaming engines should stop when
    /// the callback returns false and report the tokens actually generated.
    fn stream_text(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
        on_chunk: &mut dyn FnMut(&str) -> bool,
    ) -> Result<CompletionResult, String> {
        let reply = self.complete_text(prompt, params)?;
        on_chunk(&reply.text);
        Ok(reply)
    }

    /// Engines without incremental decoding deliver their reply in one call.
    fn stream_chat(
        &mut self,
        messages: &[ChatMessage],
        params: &SamplingParams,
        on_chunk: &mut dyn FnMut(&str) -> bool,
    ) -> Result<CompletionResult, String> {
        let reply = self.complete_chat(messages, params)?;
        on_chunk(&reply.text);
        Ok(reply)
    }
}

const END: &str = "<|end|>";
const EOS: &str = "<|eos|>";
const BOS: &str = "<|bos|>";
const SYSTEM: &str = "<|system|>";
const USER: &str = "<|user|>";
const ASSISTANT: &str = "<|assistant|>";
const THINK: &str = "<think>";
const END_THINK: &str = "</think>";

fn validate_content(content: &str) -> Result<(), &'static str> {
    if content.is_empty() {
        return Err("message content cannot be empty");
    }
    if [BOS, EOS, SYSTEM, USER, ASSISTANT, END]
        .iter()
        .any(|marker| content.contains(marker))
    {
        return Err("message content contains a reserved ChatML control");
    }
    Ok(())
}

fn validate_chat(messages: &[ChatMessage]) -> Result<(), &'static str> {
    let mut expected = "user";
    for (index, message) in messages.iter().enumerate() {
        match message.role.as_str() {
            "system" if index == 0 => {}
            role if role == expected => {
                expected = if role == "user" { "assistant" } else { "user" };
            }
            _ => {
                return Err(
                    "expected alternating user and assistant turns after an optional system",
                );
            }
        }
        validate_content(&message.content)?;
    }
    if expected != "assistant" {
        return Err("generation requires a final user message");
    }
    Ok(())
}

/// Match Stage 3/4 conversation(generate=True), including the open assistant header.
pub fn format_chatml_prompt(messages: &[ChatMessage]) -> Result<String, String> {
    validate_chat(messages)?;
    let mut prompt = String::from(BOS);
    for message in messages {
        prompt.push_str(match message.role.as_str() {
            "system" => SYSTEM,
            "user" => USER,
            _ => ASSISTANT,
        });
        prompt.push_str(&message.content);
        prompt.push_str(END);
    }
    prompt.push_str(ASSISTANT);
    Ok(prompt)
}

/// Only leading whitespace and incomplete tags can still change visibility.
#[derive(Default)]
struct ThinkFilter {
    depth: usize,
    started: bool,
    trim_start: bool,
    leading: String,
}

impl ThinkFilter {
    fn visible(&mut self, mut text: &str, last: bool) -> String {
        let mut out = String::new();
        while !text.is_empty() {
            if let Some(rest) = text.strip_prefix(THINK) {
                self.depth += 1;
                text = rest;
            } else if let Some(rest) = text.strip_prefix(END_THINK) {
                self.depth = self.depth.saturating_sub(1);
                if !self.started {
                    self.leading.clear();
                    self.trim_start = true;
                }
                text = rest;
            } else {
                let c = text.chars().next().unwrap();
                text = &text[c.len_utf8()..];
                if self.depth != 0 {
                    continue;
                }
                if !self.started && c.is_whitespace() {
                    if !self.trim_start {
                        self.leading.push(c);
                    }
                    continue;
                }
                if !self.started {
                    out.push_str(&self.leading);
                    self.leading.clear();
                    self.started = true;
                }
                out.push(c);
            }
        }
        if last && !self.started {
            return std::mem::take(&mut self.leading);
        }
        out
    }
}

/// Hide reasoning, including an unfinished block when the token budget runs out.
pub fn strip_think_block(text: &str) -> String {
    ThinkFilter::default().visible(text, true)
}

impl SamplingParams {
    fn stops(&self) -> impl Iterator<Item = &str> {
        [END, EOS]
            .into_iter()
            .chain(self.stop_sequences.iter().map(String::as_str))
            .filter(|s| !s.is_empty())
    }

    fn stop_index(&self, text: &str) -> Option<usize> {
        self.stops().filter_map(|s| text.find(s)).min()
    }
}

/// Number of bytes safe to release before a marker split across two chunks.
fn stable_prefix(text: &str, marker: &str) -> usize {
    let start = text.ceil_char_boundary(text.len().saturating_sub(marker.len() - 1));
    text[start..]
        .char_indices()
        .map(|(i, _)| start + i)
        .find(|&i| marker.starts_with(&text[i..]))
        .unwrap_or(text.len())
}

/// Keep write failures separate from engine errors. Only the latter can still
/// be sent to a connected client. A failed write cancels further decoding.
fn stream_filtered(
    params: &SamplingParams,
    hide_think: bool,
    run: impl FnOnce(&mut dyn FnMut(&str) -> bool) -> Result<CompletionResult, String>,
    mut send: impl FnMut(&str) -> io::Result<()>,
) -> io::Result<Result<CompletionResult, String>> {
    let mut pending = String::new();
    let mut think = hide_think.then(ThinkFilter::default);
    let mut stopped = false;
    let mut status = Ok(());
    let result = run(&mut |chunk| {
        if stopped || status.is_err() {
            return false;
        }
        pending.push_str(chunk);
        let mut end = pending.len();
        if let Some(index) = params.stop_index(&pending) {
            stopped = true;
            end = index;
        } else {
            for marker in params.stops() {
                end = end.min(stable_prefix(&pending, marker));
            }
            if hide_think {
                let safe = &pending[..end];
                end = stable_prefix(safe, THINK).min(stable_prefix(safe, END_THINK));
            }
        }
        let ready = &pending[..end];
        let visible;
        let text = if let Some(filter) = &mut think {
            visible = filter.visible(ready, stopped);
            &visible
        } else {
            ready
        };
        if !text.is_empty() {
            status = send(text);
        }
        pending.drain(..end);
        !stopped && status.is_ok()
    });
    status?;
    if result.is_ok() && !stopped {
        if let Some(filter) = &mut think {
            pending = filter.visible(&pending, true);
        }
        if !pending.is_empty() {
            send(&pending)?;
        }
    }
    Ok(result.map(|mut reply| {
        reply.finish(params, hide_think);
        if stopped {
            reply.finish_reason = "stop".into();
        }
        reply
    }))
}

impl CompletionResult {
    fn usage(&self) -> Json {
        let total = self.prompt_tokens.saturating_add(self.completion_tokens);
        object([
            (
                "prompt_tokens",
                Json::Number(self.prompt_tokens.to_string()),
            ),
            (
                "completion_tokens",
                Json::Number(self.completion_tokens.to_string()),
            ),
            ("total_tokens", Json::Number(total.to_string())),
        ])
    }

    fn finish(&mut self, params: &SamplingParams, chat: bool) {
        // Backstop engines that return the stop marker. Keep actual engine token counts.
        if let Some(index) = params.stop_index(&self.text) {
            self.text.truncate(index);
            self.finish_reason = "stop".into();
        }
        if chat && (self.text.contains(THINK) || self.text.contains(END_THINK)) {
            self.text = strip_think_block(&self.text);
        }
    }

    fn tokens_per_second(&self) -> f64 {
        let rate = self.completion_tokens as f64 * 1000.0 / self.elapsed_ms;
        if rate.is_finite() && rate > 0.0 {
            rate
        } else {
            0.0
        }
    }
}

pub fn run_chat_repl<E: InferenceEngine>(
    engine: &mut E,
    system_prompt: Option<&str>,
    base_params: SamplingParams,
) -> Result<(), String> {
    run_chat_repl_with_raw(engine, system_prompt, base_params, false)
}

/// Pass `raw = true` to display thinking tags and their contents in the REPL.
pub fn run_chat_repl_with_raw<E: InferenceEngine>(
    engine: &mut E,
    system_prompt: Option<&str>,
    base_params: SamplingParams,
    raw: bool,
) -> Result<(), String> {
    chat_session(
        engine,
        system_prompt,
        base_params,
        raw,
        io::stdin().lock(),
        io::stdout().lock(),
    )
    .map_err(|error| error.to_string())
}

fn chat_session(
    engine: &mut impl InferenceEngine,
    system_prompt: Option<&str>,
    mut params: SamplingParams,
    raw: bool,
    input: impl BufRead,
    mut output: impl Write,
) -> io::Result<()> {
    let mut history = Vec::new();
    if let Some(content) = system_prompt.filter(|s| !s.is_empty()) {
        validate_content(content).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        history.push(ChatMessage {
            role: "system".into(),
            content: content.into(),
        });
    }
    let mut last_stats = String::new();
    writeln!(
        output,
        "{} | /reset /system <text> /temp <f> /max <n> /stats /quit",
        engine.model_name()
    )?;
    let mut lines = input.lines();
    loop {
        write!(output, "you> ")?;
        output.flush()?;
        let Some(line) = lines.next().transpose()? else {
            writeln!(output)?;
            break;
        };
        let command = line.trim();
        if command.is_empty() {
            continue;
        }
        if command.starts_with('/') {
            let (name, arg) = command
                .split_once(char::is_whitespace)
                .unwrap_or((command, ""));
            let arg = arg.trim();
            match name {
                "/quit" => break,
                "/reset" => {
                    history.retain(|m| m.role == "system");
                    last_stats.clear();
                    writeln!(output, "Conversation reset.")?;
                }
                "/system" => {
                    if !arg.is_empty()
                        && let Err(error) = validate_content(arg)
                    {
                        writeln!(output, "Error: {error}")?;
                        continue;
                    }
                    history.clear();
                    last_stats.clear();
                    if !arg.is_empty() {
                        history.push(ChatMessage {
                            role: "system".into(),
                            content: arg.into(),
                        });
                    }
                    writeln!(output, "System prompt updated. Conversation reset.")?;
                }
                "/temp" => match arg.parse::<f32>() {
                    Ok(t) if t.is_finite() && t >= 0.0 => {
                        params.temperature = t;
                        writeln!(output, "temperature={t}")?;
                    }
                    _ => writeln!(output, "Expected a finite nonnegative temperature.")?,
                },
                "/max" => match arg.parse::<usize>() {
                    Ok(n) if n > 0 => {
                        params.max_tokens = n;
                        writeln!(output, "max_tokens={n}")?;
                    }
                    _ => writeln!(output, "Expected a positive token limit.")?,
                },
                "/stats" => writeln!(
                    output,
                    "turns={} temperature={} max_tokens={} {}",
                    history.len() / 2,
                    params.temperature,
                    params.max_tokens,
                    last_stats
                )?,
                _ => writeln!(output, "Unknown command: {name}")?,
            }
            continue;
        }
        if let Err(error) = validate_content(&line) {
            writeln!(output, "Error: {error}")?;
            continue;
        }
        history.push(ChatMessage {
            role: "user".into(),
            content: line,
        });
        write!(output, "assistant> ")?;
        output.flush()?;
        let result = stream_filtered(
            &params,
            !raw,
            |on_chunk| engine.stream_chat(&history, &params, on_chunk),
            |chunk| {
                output.write_all(chunk.as_bytes())?;
                output.flush()
            },
        )?;
        let reply = match result {
            Ok(reply) => reply,
            Err(error) => {
                history.pop();
                writeln!(output, "Error: {error}")?;
                continue;
            }
        };
        last_stats = format!(
            "[{} tokens, {:.2} tok/s, copy_weight={:.4}]",
            reply.completion_tokens,
            reply.tokens_per_second(),
            reply.mean_copy_weight
        );
        writeln!(output, "\n{last_stats}")?;
        if validate_content(&reply.text).is_ok() {
            history.push(ChatMessage {
                role: "assistant".into(),
                content: reply.text,
            });
        } else {
            // An empty or malformed answer cannot form a valid ChatML history pair.
            history.pop();
        }
    }
    Ok(())
}

// Keep number lexemes intact so a large seed never passes through f64.
type Object = BTreeMap<String, Json>;
type Parsed<T> = Result<T, &'static str>;

#[derive(Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Json>),
    Object(Object),
}

fn object<const N: usize>(fields: [(&str, Json); N]) -> Json {
    Json::Object(
        fields
            .into_iter()
            .map(|(key, value)| (key.into(), value))
            .collect(),
    )
}

fn string(s: impl Into<String>) -> Json {
    Json::String(s.into())
}

impl Json {
    fn parse(body: &[u8]) -> Parsed<Self> {
        let mut reader = JsonReader {
            rest: std::str::from_utf8(body).map_err(|_| "JSON must be UTF-8")?,
            remaining: 65_536,
        };
        let value = reader.value(0)?;
        reader.whitespace();
        if !reader.rest.is_empty() {
            return Err("trailing data after JSON value");
        }
        Ok(value)
    }

    fn as_object(&self) -> Parsed<&Object> {
        match self {
            Self::Object(fields) => Ok(fields),
            _ => Err("expected a JSON object"),
        }
    }

    fn as_str(&self) -> Parsed<&str> {
        match self {
            Self::String(value) => Ok(value),
            _ => Err("expected a JSON string"),
        }
    }
}

fn write_string(f: &mut fmt::Formatter<'_>, s: &str) -> fmt::Result {
    f.write_char('"')?;
    for c in s.chars() {
        match c {
            '"' => f.write_str("\\\"")?,
            '\\' => f.write_str("\\\\")?,
            '\n' => f.write_str("\\n")?,
            '\r' => f.write_str("\\r")?,
            '\t' => f.write_str("\\t")?,
            '\u{08}' => f.write_str("\\b")?,
            '\u{0c}' => f.write_str("\\f")?,
            '\0'..='\u{1f}' => write!(f, "\\u{:04x}", c as u32)?,
            _ => f.write_char(c)?,
        }
    }
    f.write_char('"')
}

impl fmt::Display for Json {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => f.write_str("null"),
            Self::Bool(value) => write!(f, "{value}"),
            Self::Number(value) => f.write_str(value),
            Self::String(value) => write_string(f, value),
            Self::Array(values) => {
                f.write_char('[')?;
                for (i, value) in values.iter().enumerate() {
                    if i != 0 {
                        f.write_char(',')?;
                    }
                    write!(f, "{value}")?;
                }
                f.write_char(']')
            }
            Self::Object(fields) => {
                f.write_char('{')?;
                for (i, (key, value)) in fields.iter().enumerate() {
                    if i != 0 {
                        f.write_char(',')?;
                    }
                    write_string(f, key)?;
                    write!(f, ":{value}")?;
                }
                f.write_char('}')
            }
        }
    }
}

struct JsonReader<'a> {
    rest: &'a str,
    remaining: usize,
}

impl JsonReader<'_> {
    fn whitespace(&mut self) {
        self.rest = self.rest.trim_start_matches([' ', '\n', '\r', '\t']);
    }

    fn eat(&mut self, prefix: &str) -> bool {
        if let Some(tail) = self.rest.strip_prefix(prefix) {
            self.rest = tail;
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Parsed<Json> {
        if depth > 64 || self.remaining == 0 {
            return Err("JSON nesting or value limit exceeded");
        }
        self.remaining -= 1;
        self.whitespace();
        match self.rest.as_bytes().first() {
            Some(b'{') => {
                self.rest = &self.rest[1..];
                let mut fields = Object::new();
                self.whitespace();
                if !self.eat("}") {
                    loop {
                        self.whitespace();
                        let key = self.string()?;
                        self.whitespace();
                        if !self.eat(":") {
                            return Err("expected ':' after object key");
                        }
                        if fields.insert(key, self.value(depth + 1)?).is_some() {
                            return Err("duplicate JSON object key");
                        }
                        self.whitespace();
                        if self.eat("}") {
                            break;
                        }
                        if !self.eat(",") {
                            return Err("expected ',' or '}'");
                        }
                    }
                }
                Ok(Json::Object(fields))
            }
            Some(b'[') => {
                self.rest = &self.rest[1..];
                let mut values = Vec::new();
                self.whitespace();
                if !self.eat("]") {
                    loop {
                        values.push(self.value(depth + 1)?);
                        self.whitespace();
                        if self.eat("]") {
                            break;
                        }
                        if !self.eat(",") {
                            return Err("expected ',' or ']'");
                        }
                    }
                }
                Ok(Json::Array(values))
            }
            Some(b'"') => self.string().map(Json::String),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ if self.eat("null") => Ok(Json::Null),
            _ if self.eat("true") => Ok(Json::Bool(true)),
            _ if self.eat("false") => Ok(Json::Bool(false)),
            _ => Err("invalid JSON value"),
        }
    }

    fn digits(&mut self) -> Parsed<()> {
        let rest = self.rest.trim_start_matches(|c: char| c.is_ascii_digit());
        if rest.len() == self.rest.len() {
            return Err("expected digit in JSON number");
        }
        self.rest = rest;
        Ok(())
    }

    fn number(&mut self) -> Parsed<Json> {
        let start = self.rest;
        self.eat("-");
        if !self.eat("0") {
            self.digits()?;
        }
        if self.eat(".") {
            self.digits()?;
        }
        if self.eat("e") || self.eat("E") {
            if !self.eat("-") {
                self.eat("+");
            }
            self.digits()?;
        }
        Ok(Json::Number(start[..start.len() - self.rest.len()].into()))
    }

    fn hex_quad(&mut self) -> Parsed<u32> {
        let s = self
            .rest
            .get(..4)
            .filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or("invalid Unicode escape")?;
        self.rest = &self.rest[4..];
        u32::from_str_radix(s, 16).map_err(|_| "invalid Unicode escape")
    }

    fn unicode(&mut self) -> Parsed<char> {
        let mut code = self.hex_quad()?;
        if (0xd800..=0xdbff).contains(&code) {
            if !self.eat("\\u") {
                return Err("missing low surrogate");
            }
            let low = self.hex_quad()?;
            if !(0xdc00..=0xdfff).contains(&low) {
                return Err("invalid low surrogate");
            }
            code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
        }
        char::from_u32(code).ok_or("invalid Unicode scalar")
    }

    fn string(&mut self) -> Parsed<String> {
        if !self.eat("\"") {
            return Err("expected a JSON string");
        }
        let mut value = String::new();
        loop {
            let end = self
                .rest
                .bytes()
                .position(|b| b <= 0x1f || b == b'"' || b == b'\\')
                .ok_or("unterminated JSON string")?;
            value.push_str(&self.rest[..end]);
            self.rest = &self.rest[end..];
            if self.eat("\"") {
                return Ok(value);
            }
            if !self.eat("\\") {
                return Err("unescaped control in JSON string");
            }
            let escape = self.rest.chars().next().ok_or("missing JSON escape")?;
            self.rest = &self.rest[escape.len_utf8()..];
            value.push(match escape {
                '"' | '\\' | '/' => escape,
                'b' => '\u{08}',
                'f' => '\u{0c}',
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'u' => self.unicode()?,
                _ => return Err("invalid JSON escape"),
            });
        }
    }
}

fn field<'a>(fields: &'a Object, key: &str) -> Option<&'a Json> {
    fields.get(key).filter(|v| !matches!(v, Json::Null))
}

fn numeric<T: std::str::FromStr>(fields: &Object, key: &str, default: T) -> Parsed<T> {
    match field(fields, key) {
        None => Ok(default),
        Some(Json::Number(n)) => n.parse().map_err(|_| "invalid numeric parameter"),
        _ => Err("expected a numeric parameter"),
    }
}

fn sampling_params(fields: &Object) -> Parsed<SamplingParams> {
    if numeric(fields, "n", 1usize)? != 1 {
        return Err("only n=1 is supported");
    }
    let defaults = SamplingParams::default();
    let max_tokens = match (
        field(fields, "max_tokens"),
        field(fields, "max_completion_tokens"),
    ) {
        (Some(_), Some(_)) => return Err("conflicting token limits"),
        (_, Some(_)) => numeric(fields, "max_completion_tokens", defaults.max_tokens)?,
        _ => numeric(fields, "max_tokens", defaults.max_tokens)?,
    };
    if !(1..=65_536).contains(&max_tokens) {
        return Err("max_tokens must be in [1, 65536]");
    }
    let temperature = numeric(fields, "temperature", defaults.temperature)?;
    if !temperature.is_finite() || temperature < 0.0 {
        return Err("temperature must be finite and nonnegative");
    }
    let top_p = numeric(fields, "top_p", defaults.top_p)?;
    if !(0.0..=1.0).contains(&top_p) {
        return Err("top_p must be in [0, 1]");
    }
    let stop_sequences = match field(fields, "stop") {
        None => Vec::new(),
        Some(Json::String(s)) => vec![s.clone()],
        Some(Json::Array(items)) if items.len() <= 4 => items
            .iter()
            .map(|s| s.as_str().map(str::to_owned))
            .collect::<Parsed<Vec<_>>>()?,
        _ => return Err("stop must be a string or up to four strings"),
    };
    if stop_sequences.iter().any(String::is_empty) {
        return Err("stop sequences cannot be empty");
    }
    Ok(SamplingParams {
        max_tokens,
        temperature,
        top_k: numeric(fields, "top_k", defaults.top_k)?,
        top_p,
        seed: numeric(fields, "seed", defaults.seed)?,
        stop_sequences,
    })
}

fn chat_messages(fields: &Object) -> Parsed<(Vec<ChatMessage>, bool)> {
    let Some(Json::Array(messages)) = field(fields, "messages") else {
        return Err("expected a messages array");
    };
    let tools = if let Some(raw_tools) = field(fields, "tools") {
        let parsed_json =
            crate::generate::Json::parse(&raw_tools.to_string()).map_err(|_| "invalid tools")?;
        crate::tool_calling::parse_openai_tools(&parsed_json).map_err(|_| "invalid tools")?
    } else {
        Vec::new()
    };
    let mut result = Vec::with_capacity(messages.len() + usize::from(!tools.is_empty()));
    for item in messages {
        let message = item.as_object()?;
        let role = field(message, "role")
            .ok_or("missing message role")?
            .as_str()?;
        if role == "tool" {
            let content = field(message, "content")
                .ok_or("missing message content")?
                .as_str()?;
            let name = field(message, "name").and_then(|v| v.as_str().ok());
            let call_id = field(message, "tool_call_id").and_then(|v| v.as_str().ok());
            let formatted =
                crate::tool_calling::format_tool_response_message(name, call_id, content);
            if let Some(prev) = result
                .last_mut()
                .filter(|m: &&mut ChatMessage| m.role == "user")
            {
                prev.content.push('\n');
                prev.content.push_str(&formatted);
            } else {
                result.push(ChatMessage {
                    role: "user".into(),
                    content: formatted,
                });
            }
            continue;
        }
        let content_opt = field(message, "content").map(|v| v.as_str()).transpose()?;
        let mut content = content_opt.unwrap_or_default().to_owned();
        if role == "assistant"
            && let Some(Json::Array(calls)) = field(message, "tool_calls")
            && !calls.is_empty()
        {
            let mut rendered = Vec::with_capacity(calls.len());
            for call in calls {
                let obj = call.as_object()?;
                let func = field(obj, "function")
                    .ok_or("missing tool_calls function")?
                    .as_object()?;
                let name = field(func, "name")
                    .ok_or("missing tool_calls function name")?
                    .as_str()?;
                let args = field(func, "arguments")
                    .ok_or("missing tool_calls function arguments")?
                    .as_str()?;
                let parsed_args =
                    Json::parse(args.as_bytes()).map_err(|_| "invalid tool_calls arguments")?;
                rendered.push(object([("name", string(name)), ("arguments", parsed_args)]));
            }
            if !content.is_empty() && !content.ends_with('\n') {
                content.push('\n');
            }
            write!(content, "<tool_call>{}</tool_call>", Json::Array(rendered)).unwrap();
        } else if content_opt.is_none() {
            return Err("missing message content");
        }
        result.push(ChatMessage {
            role: role.into(),
            content,
        });
    }
    if !tools.is_empty() {
        if result.first().is_some_and(|m| m.role == "system") {
            let merged =
                crate::tool_calling::render_tools_system_prompt(Some(&result[0].content), &tools);
            result[0].content = merged;
        } else {
            let sys = crate::tool_calling::render_tools_system_prompt(None, &tools);
            result.insert(
                0,
                ChatMessage {
                    role: "system".into(),
                    content: sys,
                },
            );
        }
    }
    validate_chat(&result)?;
    Ok((result, !tools.is_empty()))
}

fn completion_id(chat: bool) -> (String, u64, u64) {
    static SERIAL: AtomicU64 = AtomicU64::new(1);
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
    let prefix = if chat { "chatcmpl" } else { "cmpl" };
    (format!("{prefix}-{created:x}-{serial:x}"), created, serial)
}

fn completion_response(model: &str, reply: CompletionResult, chat: bool, has_tools: bool) -> Json {
    let (id, created, serial) = completion_id(chat);
    let kind = if chat {
        "chat.completion"
    } else {
        "text_completion"
    };
    let usage = reply.usage();
    let rate = reply.tokens_per_second();
    let weight = if reply.mean_copy_weight.is_finite() {
        reply.mean_copy_weight
    } else {
        0.0
    };
    let mut finish_reason = reply.finish_reason;
    let content = if chat {
        if has_tools {
            let parsed = crate::tool_calling::parse_tool_calls_for_turn(&reply.text, Some(serial));
            if !parsed.tool_calls.is_empty() {
                finish_reason = "tool_calls".into();
                let calls_json =
                    crate::tool_calling::render_openai_tool_calls_json(&parsed.tool_calls);
                let calls_val =
                    Json::parse(calls_json.as_bytes()).expect("valid OpenAI tool_calls JSON");
                let text_val = if parsed.visible_text.trim().is_empty() {
                    Json::Null
                } else {
                    string(parsed.visible_text)
                };
                (
                    "message",
                    object([
                        ("role", string("assistant")),
                        ("content", text_val),
                        ("tool_calls", calls_val),
                    ]),
                )
            } else {
                (
                    "message",
                    object([
                        ("role", string("assistant")),
                        ("content", string(reply.text)),
                    ]),
                )
            }
        } else {
            (
                "message",
                object([
                    ("role", string("assistant")),
                    ("content", string(reply.text)),
                ]),
            )
        }
    } else {
        ("text", string(reply.text))
    };
    let choice = object([
        ("index", Json::Number("0".into())),
        content,
        ("logprobs", Json::Null),
        ("finish_reason", string(finish_reason)),
    ]);
    object([
        ("id", string(id)),
        ("object", string(kind)),
        ("created", Json::Number(created.to_string())),
        ("model", string(model)),
        ("choices", Json::Array(vec![choice])),
        ("usage", usage),
        (
            "kora",
            object([
                ("mean_copy_weight", Json::Number(weight.to_string())),
                ("tok_per_sec", Json::Number(rate.to_string())),
            ]),
        ),
    ])
}

const MAX_HEADER: usize = 16 * 1024;
const MAX_BODY: usize = 4 * 1024 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(15);

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

enum RequestError {
    BadRequest(&'static str),
    ExpectationFailed,
    Write(io::Error),
}

impl From<&'static str> for RequestError {
    fn from(message: &'static str) -> Self {
        Self::BadRequest(message)
    }
}

fn is_token(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}

fn read_request(
    reader: &mut impl BufRead,
    output: &mut impl Write,
) -> Result<Request, RequestError> {
    let mut header = Vec::new();
    let mut limited = reader.by_ref().take(MAX_HEADER as u64);
    loop {
        let count = limited
            .read_until(b'\n', &mut header)
            .map_err(|_| "cannot read HTTP headers")?;
        if count == 0 || !header.ends_with(b"\r\n") {
            return Err("incomplete or oversized HTTP headers".into());
        }
        if count == 2 {
            break;
        }
    }
    let mut lines = std::str::from_utf8(&header)
        .map_err(|_| "invalid HTTP headers")?
        .split("\r\n");
    let mut first = lines.next().unwrap_or_default().split(' ');
    let (Some(method), Some(target), Some("HTTP/1.1"), None) =
        (first.next(), first.next(), first.next(), first.next())
    else {
        return Err("invalid HTTP/1.1 request line".into());
    };
    if !is_token(method)
        || !(target.starts_with('/') || (method == "OPTIONS" && target == "*"))
        || !target.bytes().all(|b| b.is_ascii_graphic())
    {
        return Err("invalid HTTP method or target".into());
    }
    let mut length = None;
    let mut expect_continue = false;
    for line in lines.take_while(|line| !line.is_empty()) {
        let (key, value) = line.split_once(':').ok_or("malformed HTTP header")?;
        if !is_token(key) || value.bytes().any(|b| b.is_ascii_control() && b != b'\t') {
            return Err("invalid HTTP header".into());
        }
        if key.eq_ignore_ascii_case("transfer-encoding") {
            return Err("Transfer-Encoding is unsupported".into());
        }
        if key.eq_ignore_ascii_case("expect") {
            if !value
                .trim_matches([' ', '\t'])
                .eq_ignore_ascii_case("100-continue")
            {
                return Err(RequestError::ExpectationFailed);
            }
            expect_continue = true;
        }
        if key.eq_ignore_ascii_case("content-length") {
            let value = value.trim_matches([' ', '\t']);
            if length.is_some() || !value.bytes().all(|b| b.is_ascii_digit()) {
                return Err("duplicate or invalid Content-Length".into());
            }
            length = Some(
                value
                    .parse::<usize>()
                    .map_err(|_| "invalid Content-Length")?,
            );
        }
    }
    let length = length.unwrap_or_default();
    if length > MAX_BODY {
        return Err("HTTP request body exceeds 4 MiB".into());
    }
    // A client may be waiting for this response before it sends any body
    // bytes. Validate all framing and size limits before inviting the upload.
    if expect_continue && length > 0 {
        output
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .and_then(|()| output.flush())
            .map_err(RequestError::Write)?;
    }
    let mut body = vec![0; length];
    reader
        .read_exact(&mut body)
        .map_err(|_| "incomplete HTTP body")?;
    Ok(Request {
        method: method.into(),
        path: target.split('?').next().unwrap_or_default().into(),
        body,
    })
}

const CORS: &str = "Access-Control-Allow-Origin: *\r\n\
    Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
    Access-Control-Allow-Headers: Content-Type, Authorization\r\n";

fn response(status: &str, body: Option<Json>, allow: Option<&str>) -> Vec<u8> {
    let mut result =
        format!("HTTP/1.1 {status}\r\nConnection: close\r\nCache-Control: no-store\r\n{CORS}");
    if let Some(methods) = allow {
        result.push_str(&format!("Allow: {methods}\r\n"));
    }
    if let Some(json) = body {
        let text = json.to_string();
        result.push_str(&format!(
            "Content-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n\r\n",
            text.len()
        ));
        result.push_str(&text);
    } else {
        result.push_str("\r\n");
    }
    result.into_bytes()
}

fn error_body(kind: &str, message: &str) -> Json {
    let detail = object([
        ("message", string(message)),
        ("type", string(kind)),
        ("param", Json::Null),
        ("code", Json::Null),
    ]);
    object([("error", detail)])
}

fn error(status: &str, message: &str, allow: Option<&str>) -> Vec<u8> {
    let kind = if status.starts_with('5') {
        "server_error"
    } else {
        "invalid_request_error"
    };
    response(status, Some(error_body(kind, message)), allow)
}

enum Prompt {
    Text(String),
    Chat(Vec<ChatMessage>),
}

enum Response {
    Ready(Vec<u8>),
    Completion {
        prompt: Prompt,
        params: SamplingParams,
        stream: bool,
        has_tools: bool,
    },
}

// Validate the full request before committing a 200 status to the wire.
fn dispatch(request: Request, model_name: &str) -> Parsed<Response> {
    if request.method == "OPTIONS" {
        return Ok(Response::Ready(response("204 No Content", None, None)));
    }
    let path = request.path.as_str();
    let allowed = match path {
        "/health" | "/v1/models" => "GET",
        "/v1/completions" | "/v1/chat/completions" => "POST",
        _ => {
            return Ok(Response::Ready(error(
                "404 Not Found",
                "unknown endpoint",
                None,
            )));
        }
    };
    if request.method != allowed {
        return Ok(Response::Ready(error(
            "405 Method Not Allowed",
            "method not allowed",
            Some(&format!("{allowed}, OPTIONS")),
        )));
    }
    let result = match path {
        "/health" => object([("status", string("ok")), ("model", string(model_name))]),
        "/v1/models" => {
            let model = object([
                ("id", string(model_name)),
                ("object", string("model")),
                ("owned_by", string("kora")),
            ]);
            object([
                ("object", string("list")),
                ("data", Json::Array(vec![model])),
            ])
        }
        _ => {
            let value = Json::parse(&request.body)?;
            let fields = value.as_object()?;
            if let Some(model) = field(fields, "model")
                && model.as_str()? != model_name
            {
                return Ok(Response::Ready(error(
                    "404 Not Found",
                    "unknown model",
                    None,
                )));
            }
            let stream = match fields.get("stream") {
                None => false,
                Some(Json::Bool(value)) => *value,
                _ => return Err("stream must be a boolean"),
            };
            let params = sampling_params(fields)?;
            let (prompt, has_tools) = if path == "/v1/chat/completions" {
                let (msgs, has_tools) = chat_messages(fields)?;
                (Prompt::Chat(msgs), has_tools)
            } else {
                let prompt = field(fields, "prompt").ok_or("missing prompt")?.as_str()?;
                (Prompt::Text(prompt.to_owned()), false)
            };
            return Ok(Response::Completion {
                prompt,
                params,
                stream,
                has_tools,
            });
        }
    };
    Ok(Response::Ready(response("200 OK", Some(result), None)))
}

fn write_sse(
    output: &mut impl Write,
    engine: &mut impl InferenceEngine,
    prompt: &Prompt,
    params: &SamplingParams,
    has_tools: bool,
) -> io::Result<()> {
    let chat = matches!(prompt, Prompt::Chat(_));
    let (id, created, serial) = completion_id(chat);
    let (kind, key) = if chat {
        ("chat.completion.chunk", "delta")
    } else {
        ("text_completion", "text")
    };
    let headers = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n\
         Cache-Control: no-cache\r\nConnection: close\r\n{CORS}\r\n"
    );
    output.write_all(headers.as_bytes())?;
    output.flush()?;

    // Encode the invariant envelope once and send each frame in one write.
    let prefix = format!(
        r#"data: {{"id":"{id}","object":"{kind}","created":{created},"model":{},"choices":["#,
        string(engine.model_name()),
    );
    let mut emit = |content: Json, finish: Option<&CompletionResult>| -> io::Result<()> {
        let choice = object([
            ("index", Json::Number("0".into())),
            (key, content),
            (
                "finish_reason",
                finish.map_or(Json::Null, |r| string(&r.finish_reason)),
            ),
        ]);
        let mut frame = format!("{prefix}{choice}]");
        if let Some(reply) = finish {
            write!(frame, ",\"usage\":{}", reply.usage()).unwrap();
        }
        frame.push_str("}\n\n");
        output.write_all(frame.as_bytes())?;
        output.flush()
    };
    if chat {
        emit(object([("role", string("assistant"))]), None)?;
    }
    let mut buffered = String::new();
    let result = stream_filtered(
        params,
        chat,
        |on_chunk| match prompt {
            Prompt::Chat(messages) => engine.stream_chat(messages, params, on_chunk),
            Prompt::Text(text) => engine.stream_text(text, params, on_chunk),
        },
        |chunk| {
            if chat && has_tools {
                buffered.push_str(chunk);
                Ok(())
            } else {
                let content = if chat {
                    object([("content", string(chunk))])
                } else {
                    string(chunk)
                };
                emit(content, None)
            }
        },
    )?;
    match result {
        Ok(mut reply) => {
            if chat && has_tools {
                let parsed =
                    crate::tool_calling::parse_tool_calls_for_turn(&buffered, Some(serial));
                if !parsed.visible_text.trim().is_empty() {
                    emit(object([("content", string(&parsed.visible_text))]), None)?;
                }
                if !parsed.tool_calls.is_empty() {
                    let delta_json =
                        crate::tool_calling::render_openai_tool_calls_sse_delta(&parsed.tool_calls);
                    let delta_val =
                        Json::parse(delta_json.as_bytes()).expect("valid OpenAI SSE tool_calls");
                    emit(object([("tool_calls", delta_val)]), None)?;
                    reply.finish_reason = "tool_calls".into();
                } else if parsed.visible_text.is_empty() && !buffered.is_empty() {
                    emit(object([("content", string(&buffered))]), None)?;
                }
            }
            emit(if chat { object([]) } else { string("") }, Some(&reply))?
        }
        Err(message) => {
            // Headers are already on the wire, so report errors inside SSE.
            let frame = format!("data: {}\n\n", error_body("server_error", &message));
            output.write_all(frame.as_bytes())?;
            output.flush()?;
        }
    }
    output.write_all(b"data: [DONE]\n\n")?;
    output.flush()
}

fn process(
    request: Result<Request, RequestError>,
    engine: &mut impl InferenceEngine,
    output: &mut impl Write,
) -> io::Result<()> {
    let plan = request.and_then(|req| dispatch(req, engine.model_name()).map_err(Into::into));
    let (prompt, params, has_tools) = match plan {
        Err(RequestError::BadRequest(message)) => {
            return output.write_all(&error("400 Bad Request", message, None));
        }
        Err(RequestError::ExpectationFailed) => {
            return output.write_all(&error(
                "417 Expectation Failed",
                "unsupported Expect header",
                None,
            ));
        }
        Err(RequestError::Write(e)) => return Err(e),
        Ok(Response::Ready(bytes)) => return output.write_all(&bytes),
        Ok(Response::Completion {
            prompt,
            params,
            stream,
            has_tools,
        }) => {
            let validation = match &prompt {
                Prompt::Text(text) => engine.validate_input(text),
                Prompt::Chat(messages) => messages
                    .iter()
                    .try_for_each(|m| engine.validate_input(&m.content)),
            };
            if let Err(message) = validation {
                return output.write_all(&error("400 Bad Request", &message, None));
            }
            if stream {
                return write_sse(output, engine, &prompt, &params, has_tools);
            }
            (prompt, params, has_tools)
        }
    };
    let result = match &prompt {
        Prompt::Chat(messages) => engine.complete_chat(messages, &params),
        Prompt::Text(text) => engine.complete_text(text, &params),
    };
    let mut reply = match result {
        Ok(reply) => reply,
        Err(message) => {
            return output.write_all(&error("500 Internal Server Error", &message, None));
        }
    };
    let chat = matches!(prompt, Prompt::Chat(_));
    reply.finish(&params, chat);
    let body = completion_response(engine.model_name(), reply, chat, has_tools);
    output.write_all(&response("200 OK", Some(body), None))
}

/// Dispatch exactly one complete HTTP/1.1 request without opening a socket.
pub fn handle_http_request<E: InferenceEngine>(mut raw_req: &[u8], engine: &mut E) -> Vec<u8> {
    // The complete body is already present. Return only the final response.
    let request = read_request(&mut raw_req, &mut io::sink()).and_then(|req| {
        if raw_req.is_empty() {
            Ok(req)
        } else {
            Err("unexpected bytes after HTTP body".into())
        }
    });
    let mut output = Vec::new();
    process(request, engine, &mut output).expect("writing to a Vec cannot fail");
    output
}

// Bound total receive time even if a peer sends one byte at a time.
struct Incoming<'a> {
    stream: &'a TcpStream,
    deadline: Instant,
}

impl Read for Incoming<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(remaining))?;
        self.stream.read(buf)
    }
}

fn serve_connection(stream: TcpStream, engine: &mut impl InferenceEngine) -> io::Result<()> {
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    stream.set_nodelay(true)?;
    let mut reader = BufReader::new(Incoming {
        stream: &stream,
        deadline: Instant::now() + IO_TIMEOUT,
    });
    let mut output = &stream;
    let request = read_request(&mut reader, &mut output);
    process(request, engine, &mut output)
}

/// Serve one request at a time. The engine can keep its state on the calling thread.
pub fn run_http_server<E: InferenceEngine>(bind_addr: &str, engine: &mut E) -> Result<(), String> {
    let listener = TcpListener::bind(bind_addr).map_err(|e| format!("bind {bind_addr}: {e}"))?;
    let address = listener.local_addr().map_err(|e| e.to_string())?;
    eprintln!("Serving {} on http://{address}", engine.model_name());
    for stream in listener.incoming() {
        let stream = stream.map_err(|e| format!("accept: {e}"))?;
        if let Err(e) = serve_connection(stream, engine) {
            eprintln!("HTTP connection error: {e}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Mock {
        prompts: Vec<String>,
        chats: Vec<Vec<ChatMessage>>,
        params: SamplingParams,
        ascii_only: bool,
    }

    impl Mock {
        fn reply(
            &mut self,
            prompt: &str,
            params: &SamplingParams,
        ) -> Result<CompletionResult, String> {
            self.params = params.clone();
            if prompt == "fail" {
                return Err("engine \"failure\"\nretry".into());
            }
            Ok(CompletionResult {
                text: format!("<think>private</think>\nanswer: {prompt}"),
                prompt_tokens: 10,
                completion_tokens: 5,
                mean_copy_weight: 0.25,
                elapsed_ms: 20.0,
                finish_reason: "length".into(),
            })
        }
    }

    impl InferenceEngine for Mock {
        fn model_name(&self) -> &str {
            "kora-test"
        }
        fn validate_input(&self, text: &str) -> Result<(), String> {
            if self.ascii_only && !text.is_ascii() {
                return Err("unsupported input".into());
            }
            Ok(())
        }
        fn complete_text(
            &mut self,
            prompt: &str,
            params: &SamplingParams,
        ) -> Result<CompletionResult, String> {
            self.prompts.push(prompt.into());
            self.reply(prompt, params)
        }
        fn complete_chat(
            &mut self,
            messages: &[ChatMessage],
            params: &SamplingParams,
        ) -> Result<CompletionResult, String> {
            self.chats.push(messages.to_vec());
            self.reply(&messages.last().unwrap().content, params)
        }
    }

    fn message(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: content.into(),
        }
    }

    fn post(path: &str, body: &str) -> Vec<u8> {
        format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\ncOnTeNt-LeNgTh:\t{}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    fn decode(raw: &[u8], status: u16) -> Json {
        let response = std::str::from_utf8(raw).unwrap();
        let (headers, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(
            headers.starts_with(&format!("HTTP/1.1 {status} ")),
            "{response}"
        );
        assert!(headers.contains("Access-Control-Allow-Origin: *"));
        assert!(headers.contains("Connection: close"));
        assert!(headers.contains("Content-Type: application/json"));
        assert!(
            headers
                .lines()
                .any(|s| s == format!("Content-Length: {}", body.len()))
        );
        let parsed = Json::parse(body.as_bytes()).unwrap();
        if status >= 400 {
            let detail = parsed.as_object().unwrap()["error"].as_object().unwrap();
            assert!(!detail["message"].as_str().unwrap().is_empty());
            assert_eq!(
                detail["type"],
                string(if status == 500 {
                    "server_error"
                } else {
                    "invalid_request_error"
                })
            );
        }
        parsed
    }

    fn first_choice(reply: &Json) -> &Object {
        let Json::Array(choices) = &reply.as_object().unwrap()["choices"] else {
            panic!("no choices")
        };
        assert_eq!(choices.len(), 1);
        choices[0].as_object().unwrap()
    }

    struct Streaming<'a> {
        chunks: &'a [&'a str],
        sent: usize,
        resume: Option<std::sync::mpsc::Receiver<()>>,
    }

    impl<'a> Streaming<'a> {
        fn new(chunks: &'a [&'a str]) -> Self {
            Self {
                chunks,
                sent: 0,
                resume: None,
            }
        }

        fn send(&mut self, on_chunk: &mut dyn FnMut(&str) -> bool) -> CompletionResult {
            let mut text = String::new();
            for chunk in self.chunks {
                text.push_str(chunk);
                self.sent += 1;
                if !on_chunk(chunk) {
                    break;
                }
                if let Some(resume) = self.resume.take() {
                    resume.recv_timeout(Duration::from_secs(5)).unwrap();
                }
            }
            CompletionResult {
                text,
                prompt_tokens: 3,
                completion_tokens: self.sent,
                mean_copy_weight: 0.25,
                elapsed_ms: 20.0,
                finish_reason: "length".into(),
            }
        }
    }

    impl InferenceEngine for Streaming<'_> {
        fn model_name(&self) -> &str {
            "kora-test"
        }

        fn complete_text(
            &mut self,
            _: &str,
            _: &SamplingParams,
        ) -> Result<CompletionResult, String> {
            panic!("expected stream_text")
        }

        fn complete_chat(
            &mut self,
            _: &[ChatMessage],
            _: &SamplingParams,
        ) -> Result<CompletionResult, String> {
            panic!("expected stream_chat")
        }

        fn stream_text(
            &mut self,
            prompt: &str,
            _: &SamplingParams,
            on_chunk: &mut dyn FnMut(&str) -> bool,
        ) -> Result<CompletionResult, String> {
            assert_eq!(prompt, "x");
            Ok(self.send(on_chunk))
        }

        fn stream_chat(
            &mut self,
            messages: &[ChatMessage],
            _: &SamplingParams,
            on_chunk: &mut dyn FnMut(&str) -> bool,
        ) -> Result<CompletionResult, String> {
            assert_eq!(messages, [message("user", "x")]);
            Ok(self.send(on_chunk))
        }
    }

    fn events(raw: &[u8]) -> Vec<Json> {
        let response = std::str::from_utf8(raw).unwrap();
        let (headers, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(headers.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(headers.contains("Content-Type: text/event-stream; charset=utf-8"));
        assert!(headers.contains("Connection: close"));
        assert!(headers.contains("Cache-Control: no-cache"));
        assert!(headers.contains("Access-Control-Allow-Origin: *"));
        assert!(!headers.contains("Content-Length:"));
        let body = body
            .strip_suffix("data: [DONE]\n\n")
            .expect("missing SSE terminator");
        body.strip_suffix("\n\n")
            .unwrap()
            .split("\n\n")
            .map(|frame| {
                let data = frame.strip_prefix("data: ").unwrap();
                assert!(!data.contains(['\r', '\n']));
                Json::parse(data.as_bytes()).unwrap()
            })
            .collect()
    }

    fn check_envelope(events: &[Json], kind: &str, prefix: &str) {
        let first = events[0].as_object().unwrap();
        assert!(first["id"].as_str().unwrap().starts_with(prefix));
        assert!(numeric(first, "created", 0u64).unwrap() > 0);
        for (i, event) in events.iter().enumerate() {
            let fields = event.as_object().unwrap();
            assert_eq!(fields["id"], first["id"]);
            assert_eq!(fields["created"], first["created"]);
            assert_eq!(fields["model"], string("kora-test"));
            assert_eq!(fields["object"], string(kind));
            let choice = first_choice(event);
            assert_eq!(choice["index"], Json::Number("0".into()));
            if i + 1 < events.len() {
                assert_eq!(choice["finish_reason"], Json::Null);
                assert!(!fields.contains_key("usage"));
            }
        }
    }

    const CHAT_STREAM: &str = r#"{"messages":[{"role":"user","content":"x"}],"stream":true}"#;
    const TEXT_STREAM: &str = r#"{"prompt":"x","stream":true}"#;

    #[test]
    fn sse_chat_role_content_and_usage_hide_split_thinking() {
        let mut engine = Streaming::new(&[
            "  <thi",
            "nk>secret<think>more</think></th",
            "ink>\n",
            "Hello",
            " \"there\"\n\u{1f680}",
        ]);
        let data = events(&handle_http_request(
            &post("/v1/chat/completions", CHAT_STREAM),
            &mut engine,
        ));
        check_envelope(&data, "chat.completion.chunk", "chatcmpl-");
        assert_eq!(data.len(), 4);
        let delta = |i: usize| &first_choice(&data[i])["delta"];
        assert_eq!(*delta(0), object([("role", string("assistant"))]));
        assert_eq!(*delta(1), object([("content", string("Hello"))]));
        assert_eq!(
            *delta(2),
            object([("content", string(" \"there\"\n\u{1f680}"))])
        );
        assert_eq!(*delta(3), object([]));
        assert_eq!(first_choice(&data[3])["finish_reason"], string("length"));
        assert_eq!(
            data[3].as_object().unwrap()["usage"],
            Json::parse(br#"{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8}"#).unwrap()
        );
    }

    #[test]
    fn sse_text_handles_split_stops_and_cancels_the_engine() {
        let mut engine =
            Streaming::new(&["<think>raw</think>", "ok\u{e9}ST", "OP hidden", "unused"]);
        let request = post(
            "/v1/completions",
            r#"{"prompt":"x","stream":true,"stop":"STOP"}"#,
        );
        let data = events(&handle_http_request(&request, &mut engine));
        check_envelope(&data, "text_completion", "cmpl-");
        assert_eq!(engine.sent, 3);
        assert_eq!(data.len(), 3);
        assert_eq!(first_choice(&data[0])["text"], string("<think>raw</think>"));
        assert_eq!(first_choice(&data[1])["text"], string("ok\u{e9}"));
        assert_eq!(first_choice(&data[2])["text"], string(""));
        assert_eq!(first_choice(&data[2])["finish_reason"], string("stop"));
        assert_eq!(
            data[2].as_object().unwrap()["usage"],
            Json::parse(br#"{"prompt_tokens":3,"completion_tokens":3,"total_tokens":6}"#).unwrap()
        );
    }

    #[test]
    fn sse_default_methods_support_legacy_engines_and_report_errors() {
        let mut engine = Mock::default();
        let chat = events(&handle_http_request(
            &post("/v1/chat/completions", CHAT_STREAM),
            &mut engine,
        ));
        assert_eq!(
            first_choice(&chat[1])["delta"],
            object([("content", string("answer: x"))])
        );
        let text = events(&handle_http_request(
            &post("/v1/completions", TEXT_STREAM),
            &mut engine,
        ));
        assert_eq!(
            first_choice(&text[0])["text"],
            string("<think>private</think>\nanswer: x")
        );
        let failure = post("/v1/completions", r#"{"prompt":"fail","stream":true}"#);
        let failed = events(&handle_http_request(&failure, &mut engine));
        assert_eq!(
            failed,
            [error_body("server_error", "engine \"failure\"\nretry")]
        );
    }

    #[test]
    fn unsupported_input_returns_400_before_json_or_sse_inference() {
        let mut engine = Mock {
            ascii_only: true,
            ..Mock::default()
        };
        for (path, body) in [
            ("/v1/completions", r#"{"prompt":"\u20ac","stream":true}"#),
            (
                "/v1/chat/completions",
                r#"{"messages":[{"role":"system","content":"\u20ac"},{"role":"user","content":"x"}],"stream":true}"#,
            ),
        ] {
            for stream in ["true", "false"] {
                let request = post(path, &body.replace("true", stream));
                let result = decode(&handle_http_request(&request, &mut engine), 400);
                assert_eq!(
                    result,
                    error_body("invalid_request_error", "unsupported input")
                );
            }
        }
        assert!(engine.prompts.is_empty() && engine.chats.is_empty());
    }

    #[test]
    fn malformed_stream_fields_return_json_before_inference() {
        let mut engine = Mock::default();
        for (path, body) in [
            ("/v1/chat/completions", CHAT_STREAM),
            ("/v1/completions", TEXT_STREAM),
        ] {
            for invalid in ["null", "0", "1", "\"true\"", "{}", "[]"] {
                let request = post(path, &body.replace("true", invalid));
                let reply = decode(&handle_http_request(&request, &mut engine), 400);
                let detail = reply.as_object().unwrap()["error"].as_object().unwrap();
                assert_eq!(detail["message"], string("stream must be a boolean"));
            }
        }
        assert!(engine.prompts.is_empty() && engine.chats.is_empty());
    }

    #[test]
    fn live_tcp_sse_delivers_first_token_before_engine_can_finish() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let mut client = TcpStream::connect_timeout(&address, Duration::from_secs(5)).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let (resume, wait) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let mut engine = Streaming::new(&["first", " second"]);
            engine.resume = Some(wait);
            serve_connection(socket, &mut engine).unwrap();
        });
        client
            .write_all(&post("/v1/completions", TEXT_STREAM))
            .unwrap();
        let mut reader = BufReader::new(client);
        let mut wire = String::new();
        while !wire.ends_with("\n\n") {
            assert_ne!(reader.read_line(&mut wire).unwrap(), 0);
        }
        assert!(wire.contains("\"text\":\"first\""));
        assert!(!wire.contains("[DONE]"));
        resume.send(()).unwrap();
        reader.read_to_string(&mut wire).unwrap();
        server.join().unwrap();
        let data = events(wire.as_bytes());
        assert_eq!(data.len(), 3);
        assert_eq!(first_choice(&data[1])["text"], string(" second"));
        assert_eq!(first_choice(&data[2])["finish_reason"], string("length"));
    }

    #[test]
    fn streaming_flushes_partial_markers_and_stops_on_write_errors() {
        let params = SamplingParams::default();
        let mut engine = Streaming::new(&["ok", "<|eo"]);
        let mut visible = String::new();
        let reply = stream_filtered(
            &params,
            true,
            |send| Ok(engine.send(send)),
            |chunk| {
                visible.push_str(chunk);
                Ok(())
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(visible, "ok<|eo");
        assert_eq!(reply.text, visible);
        let mut engine = Streaming::new(&["a", "b"]);
        let error = stream_filtered(
            &params,
            false,
            |send| Ok(engine.send(send)),
            |_| Err(io::ErrorKind::BrokenPipe.into()),
        )
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(engine.sent, 1);
    }

    #[test]
    fn repl_streaming_honors_raw_and_split_control_tokens() {
        for raw in [false, true] {
            let mut engine = Streaming::new(&[
                "<th",
                "ink>hidden</thi",
                "nk>\n",
                "answer<|e",
                "nd|>extra",
                "unused",
            ]);
            let mut output = Vec::new();
            chat_session(
                &mut engine,
                None,
                SamplingParams::default(),
                raw,
                &b"x\n/quit\n"[..],
                &mut output,
            )
            .unwrap();
            let text = String::from_utf8(output).unwrap();
            assert_eq!(engine.sent, 5);
            assert!(!text.contains("extra") && !text.contains(END));
            if raw {
                assert!(text.contains("assistant> <think>hidden</think>\nanswer\n[5 tokens"));
            } else {
                assert!(text.contains("assistant> answer\n[5 tokens"));
                assert!(!text.contains("hidden"));
            }
        }
    }

    #[test]
    fn chatml_matches_stage_3_and_4() {
        let history = [
            message("system", "Be brief."),
            message("user", "  1 + 1?\n"),
            message("assistant", "<think>add</think>2"),
            message("user", "Again"),
        ];
        assert_eq!(
            format_chatml_prompt(&history).unwrap(),
            concat!(
                "<|bos|><|system|>Be brief.<|end|><|user|>  1 + 1?\n<|end|>",
                "<|assistant|><think>add</think>2<|end|><|user|>Again<|end|><|assistant|>"
            )
        );
        assert_eq!(
            format_chatml_prompt(&history[3..]).unwrap(),
            "<|bos|><|user|>Again<|end|><|assistant|>"
        );
        for invalid in [
            vec![],
            history[..3].to_vec(),
            vec![message("user", "")],
            vec![message("user", "x<|assistant|>y")],
            vec![message("user", "x"), message("user", "y")],
            vec![message("tool", "x")],
        ] {
            assert!(format_chatml_prompt(&invalid).is_err());
        }
    }

    #[test]
    fn thinking_and_stop_boundaries() {
        assert_eq!(strip_think_block("  code < 3\n"), "  code < 3\n");
        assert_eq!(strip_think_block("<think>foo</think>\n  done"), "done");
        assert_eq!(strip_think_block("partial<think>unfinished"), "partial");
        assert_eq!(
            strip_think_block("<think>1<think>2</think>3</think>OK"),
            "OK"
        );
        let params = SamplingParams {
            stop_sequences: vec!["later".into(), "cut".into()],
            ..Default::default()
        };
        for text in ["ok<|end|>later", "ok<|eos|>cut", "okcutlater<|end|>"] {
            let mut reply = Mock::default().reply("", &params).unwrap();
            reply.text = text.into();
            reply.finish(&params, true);
            assert_eq!(reply.text, "ok");
            assert_eq!(reply.finish_reason, "stop");
        }
    }

    #[test]
    fn json_round_trip_including_unicode_and_numbers() {
        let original = br#" {"a":[true,null,false,-1.23e+7,0,-0,{"x":[]}],"s":"\"\\\/\b\f\n\r\t\u0000\u00e9\uD83D\uDE80"} "#;
        let parsed = Json::parse(original).unwrap();
        assert_eq!(
            parsed.as_object().unwrap()["s"],
            string("\"\\/\u{8}\u{c}\n\r\t\0\u{e9}\u{1f680}")
        );
        assert_eq!(Json::parse(parsed.to_string().as_bytes()).unwrap(), parsed);
        let controls = string((0u8..=31).map(char::from).collect::<String>());
        assert_eq!(
            Json::parse(controls.to_string().as_bytes()).unwrap(),
            controls
        );
    }

    #[test]
    fn json_rejects_bad_escapes_grammar_and_excess_depth() {
        for bad in [
            "",
            "true false",
            "null\u{b}",
            "nul",
            "[1,]",
            r#"{"x":1,}"#,
            r#"{"x":1,"x":2}"#,
            "01",
            "-01",
            "-",
            ".3",
            "1.",
            "1e",
            "1E+-1",
            "NaN",
            "Infinity",
            r#""\uD800""#,
            r#""\uDC00""#,
            r#""\uD800\u000A""#,
            r#""\u+001""#,
            r#""\x01""#,
            r#""\u123""#,
            "\"literal\nline\"",
            "\"unterminated",
        ] {
            assert!(Json::parse(bad.as_bytes()).is_err(), "{bad:?}");
        }
        assert!(Json::parse(&[b'"', 255, b'"']).is_err());
        let nested = format!("{}0{}", "[".repeat(65), "]".repeat(65));
        assert!(Json::parse(nested.as_bytes()).is_err());
    }

    #[test]
    fn health_and_models() {
        let mut engine = Mock::default();
        let health = handle_http_request(b"GET /health HTTP/1.1\r\n\r\n", &mut engine);
        assert_eq!(
            decode(&health, 200),
            Json::parse(br#"{"status":"ok","model":"kora-test"}"#).unwrap()
        );
        let models = handle_http_request(
            b"GET /v1/models?x=1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
            &mut engine,
        );
        assert_eq!(decode(&models, 200), Json::parse(br#"{"object":"list","data":[{"id":"kora-test","object":"model","owned_by":"kora"}]}"#).unwrap());
    }

    #[test]
    fn chat_completion_and_sampling_parameters() {
        let mut engine = Mock::default();
        let body = r#"{
            "model":"kora-test","messages":[
                {"role":"system","content":"Answer"},
                {"role":"user","content":"\uD83D\uDE80\n\"yes\"!end"}
            ],
            "temperature":7.5e-1,"top_k":8,"top_p":0.95,"max_tokens":20,
            "seed":18446744073709551615,"stop":["end","!"],"stream":false
        }"#;
        let reply = decode(
            &handle_http_request(&post("/v1/chat/completions", body), &mut engine),
            200,
        );
        assert_eq!(
            engine.chats[0],
            [
                message("system", "Answer"),
                message("user", "\u{1f680}\n\"yes\"!end")
            ]
        );
        assert_eq!(engine.params.temperature, 0.75);
        assert_eq!(engine.params.top_k, 8);
        assert_eq!(engine.params.top_p, 0.95);
        assert_eq!(engine.params.max_tokens, 20);
        assert_eq!(engine.params.seed, u64::MAX);
        assert_eq!(engine.params.stop_sequences, ["end", "!"]);
        let data = reply.as_object().unwrap();
        assert!(data["id"].as_str().unwrap().starts_with("chatcmpl-"));
        assert!(numeric(data, "created", 0u64).unwrap() > 0);
        assert_eq!(data["object"], string("chat.completion"));
        assert_eq!(data["model"], string("kora-test"));
        assert_eq!(
            data["usage"],
            Json::parse(br#"{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}"#)
                .unwrap()
        );
        assert_eq!(
            data["kora"],
            Json::parse(br#"{"mean_copy_weight":0.25,"tok_per_sec":250}"#).unwrap()
        );
        let choice = first_choice(&reply);
        assert_eq!(numeric(choice, "index", 1usize).unwrap(), 0);
        assert_eq!(choice["finish_reason"], string("stop"));
        let message = choice["message"].as_object().unwrap();
        assert_eq!(message["role"], string("assistant"));
        assert_eq!(message["content"], string("answer: \u{1f680}\n\"yes\""));
    }

    #[test]
    fn text_completion_preserves_raw_output_until_stop() {
        let mut engine = Mock::default();
        let request = post(
            "/v1/completions",
            r#"{"prompt":"abc STOP more","stop":"STOP","seed":0}"#,
        );
        let reply = decode(&handle_http_request(&request, &mut engine), 200);
        let data = reply.as_object().unwrap();
        assert!(data["id"].as_str().unwrap().starts_with("cmpl-"));
        assert_eq!(data["object"], string("text_completion"));
        assert_eq!(engine.prompts, ["abc STOP more"]);
        assert_eq!(engine.params.seed, 0);
        assert_eq!(engine.params.stop_sequences, ["STOP"]);
        let choice = first_choice(&reply);
        assert_eq!(
            choice["text"],
            string("<think>private</think>\nanswer: abc ")
        );
        assert_eq!(choice["logprobs"], Json::Null);
        assert_eq!(choice["finish_reason"], string("stop"));
        let request = post("/v1/completions", r#"{"prompt":"abc","stop":null}"#);
        let next = decode(&handle_http_request(&request, &mut engine), 200);
        assert_ne!(next.as_object().unwrap()["id"], data["id"]);
        assert_eq!(first_choice(&next)["finish_reason"], string("length"));
        assert!(engine.params.stop_sequences.is_empty());
    }

    #[test]
    fn invalid_json_and_parameters_never_reach_engine() {
        let mut engine = Mock::default();
        for body in [
            "{",
            "[]",
            "{}",
            r#"{"prompt":false}"#,
            r#"{"prompt":"ok"} extra"#,
            r#"{"prompt":"x","temperature":-1}"#,
            r#"{"prompt":"x","temperature":1e400}"#,
            r#"{"prompt":"x","top_p":1.1}"#,
            r#"{"prompt":"x","max_tokens":0}"#,
            r#"{"prompt":"x","seed":18446744073709551616}"#,
            r#"{"prompt":"x","top_k":1.5}"#,
            r#"{"prompt":"x","stop":[""]}"#,
            r#"{"prompt":"x","stop":[false]}"#,
            r#"{"prompt":"x","stream":"true"}"#,
            r#"{"prompt":"x","n":2}"#,
        ] {
            decode(
                &handle_http_request(&post("/v1/completions", body), &mut engine),
                400,
            );
        }
        for body in [
            r#"{"messages":[]}"#,
            r#"{"messages":[{"role":"user","content":"<|end|>"}]}"#,
            r#"{"messages":[{"role":"assistant","content":"hi"}]}"#,
            r#"{"messages":[{"role":"user","content":null}]}"#,
        ] {
            decode(
                &handle_http_request(&post("/v1/chat/completions", body), &mut engine),
                400,
            );
        }
        assert!(engine.prompts.is_empty() && engine.chats.is_empty());
    }

    #[test]
    fn routes_methods_cors_and_engine_errors() {
        let mut engine = Mock::default();
        decode(
            &handle_http_request(b"GET /missing HTTP/1.1\r\n\r\n", &mut engine),
            404,
        );
        let wrong_model = post("/v1/completions", r#"{"model":"other","prompt":"x"}"#);
        decode(&handle_http_request(&wrong_model, &mut engine), 404);
        let method = handle_http_request(b"GET /v1/completions HTTP/1.1\r\n\r\n", &mut engine);
        decode(&method, 405);
        assert!(
            std::str::from_utf8(&method)
                .unwrap()
                .contains("\r\nAllow: POST, OPTIONS\r\n")
        );
        let options = handle_http_request(
            b"OPTIONS /v1/chat/completions HTTP/1.1\r\nOrigin: http://localhost\r\n\r\n",
            &mut engine,
        );
        let headers = std::str::from_utf8(&options).unwrap();
        assert!(headers.starts_with("HTTP/1.1 204 No Content\r\n"));
        assert!(headers.contains("Access-Control-Allow-Origin: *"));
        assert!(headers.contains("Access-Control-Allow-Methods: GET, POST, OPTIONS"));
        assert!(headers.contains("Access-Control-Allow-Headers: Content-Type, Authorization"));
        assert!(headers.ends_with("\r\n\r\n"));
        let failure = post("/v1/completions", r#"{"prompt":"fail"}"#);
        let body = decode(&handle_http_request(&failure, &mut engine), 500);
        assert_eq!(
            body.as_object().unwrap()["error"].as_object().unwrap()["message"],
            string("engine \"failure\"\nretry")
        );
    }

    #[test]
    fn telemetry_is_finite_for_zero_elapsed_time_or_invalid_weight() {
        let mut reply = Mock::default()
            .reply("ok", &SamplingParams::default())
            .unwrap();
        reply.elapsed_ms = 0.0;
        reply.mean_copy_weight = f32::NAN;
        let response = completion_response("kora-test", reply, true, false).to_string();
        let value = Json::parse(response.as_bytes()).unwrap();
        assert_eq!(
            value.as_object().unwrap()["kora"],
            Json::parse(br#"{"tok_per_sec":0,"mean_copy_weight":0}"#).unwrap()
        );
    }

    #[test]
    fn body_limit_is_inclusive() {
        let mut engine = Mock::default();
        let mut body = String::from(r#"{"prompt":"boundary"}"#);
        body.push_str(&" ".repeat(MAX_BODY - body.len()));
        let request = post("/v1/completions", &body);
        decode(&handle_http_request(&request, &mut engine), 200);
        body.push(' ');
        let too_large = post("/v1/completions", &body);
        decode(&handle_http_request(&too_large, &mut engine), 400);
        assert_eq!(engine.prompts, ["boundary"]);
    }

    #[test]
    fn malformed_or_oversized_http_requests() {
        let mut engine = Mock::default();
        for bad in [
            "GET /health HTTP/1.1\n\n",
            "GET /health HTTP/1.1\r\n",
            "GET /health HTTP/1.1 extra\r\n\r\n",
            "GET /health HTTP/1.1\r\nBad Header: x\r\n\r\n",
            "GET /health HTTP/1.1\r\nContent-Length: 0\r\ncontent-length: 0\r\n\r\n",
            "GET /health HTTP/1.1\r\nContent-Length: +0\r\n\r\n",
            "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
            "POST /v1/completions HTTP/1.1\r\nContent-Length: 4194305\r\n\r\n",
            "POST /v1/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n{}",
            "POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}extra",
            "POST /v1/completions HTTP/1.1\r\n\r\n{}",
        ] {
            decode(&handle_http_request(bad.as_bytes(), &mut engine), 400);
        }
        let long = format!(
            "GET /health HTTP/1.1\r\nX: {}\r\n\r\n",
            "a".repeat(MAX_HEADER)
        );
        decode(&handle_http_request(long.as_bytes(), &mut engine), 400);
        assert!(engine.prompts.is_empty());
    }

    #[test]
    fn repl_history_resets_errors_stats_and_eof() {
        let mut engine = Mock::default();
        let script = b"/temp 0.5\n/max 9\n/temp NaN\n/max 0\nfail\nfirst\n/stats\nsecond\n/reset\nthird\n/system new\nfourth\n/quit\nignored\n";
        let mut output = Vec::new();
        chat_session(
            &mut engine,
            Some("init"),
            SamplingParams::default(),
            false,
            &script[..],
            &mut output,
        )
        .unwrap();
        let out = String::from_utf8(output).unwrap();
        assert!(
            out.contains("assistant> answer: first\n[5 tokens, 250.00 tok/s, copy_weight=0.2500]")
        );
        assert!(out.contains("turns=1 temperature=0.5 max_tokens=9"));
        assert!(!out.contains("private"));
        assert_eq!(engine.chats.len(), 5);
        assert_eq!(
            engine.chats[1],
            [message("system", "init"), message("user", "first")]
        );
        assert_eq!(engine.chats[2][2], message("assistant", "answer: first"));
        assert_eq!(
            engine.chats[3],
            [message("system", "init"), message("user", "third")]
        );
        assert_eq!(
            engine.chats[4],
            [message("system", "new"), message("user", "fourth")]
        );
        assert_eq!(engine.params.temperature, 0.5);
        assert_eq!(engine.params.max_tokens, 9);
        chat_session(
            &mut engine,
            None,
            SamplingParams::default(),
            false,
            &b"last"[..],
            io::sink(),
        )
        .unwrap();
        assert_eq!(engine.chats[5], [message("user", "last")]);
    }

    fn loopback_client() -> (TcpStream, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let client = TcpStream::connect_timeout(&address, Duration::from_secs(5)).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let server = std::thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            serve_connection(socket, &mut Mock::default()).unwrap();
        });
        (client, server)
    }

    #[test]
    fn live_tcp_expect_continue_precedes_the_request_body() {
        let (mut client, server) = loopback_client();
        let body = br#"{"prompt":"ready"}"#;
        write!(
            client,
            "POST /v1/completions HTTP/1.1\r\neXpEcT:\t100-Continue \r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .unwrap();
        let expected = b"HTTP/1.1 100 Continue\r\n\r\n";
        let mut interim = vec![0; expected.len()];
        client.read_exact(&mut interim).unwrap();
        assert_eq!(interim, expected);
        client.write_all(body).unwrap();
        let mut raw = Vec::new();
        client.read_to_end(&mut raw).unwrap();
        server.join().unwrap();
        let reply = decode(&raw, 200);
        assert_eq!(
            first_choice(&reply)["text"],
            string("<think>private</think>\nanswer: ready")
        );
    }

    #[test]
    fn live_tcp_rejects_bad_expect_or_framing_without_inviting_upload() {
        for (headers, status) in [
            ("Expect: other\r\nContent-Length: 4", 417),
            ("Expect: 100-continue\r\nContent-Length: 4194305", 400),
            ("Expect: 100-continue\r\nTransfer-Encoding: chunked", 400),
            (
                "Expect: 100-continue\r\nContent-Length: 4\r\nContent-Length: 4",
                400,
            ),
        ] {
            let (mut client, server) = loopback_client();
            write!(client, "POST /v1/completions HTTP/1.1\r\n{headers}\r\n\r\n").unwrap();
            let mut raw = Vec::new();
            client.read_to_end(&mut raw).unwrap();
            server.join().unwrap();
            decode(&raw, status);
        }
    }

    #[test]
    fn localhost_tcp_reads_content_length_without_waiting_for_eof() {
        let (mut client, server) = loopback_client();
        let request = post("/v1/completions", "{\"prompt\":\"caf\u{e9}\"}");
        for chunk in request.chunks(7) {
            client.write_all(chunk).unwrap();
        }
        let mut raw = Vec::new();
        client.read_to_end(&mut raw).unwrap();
        server.join().unwrap();
        let response = decode(&raw, 200);
        assert_eq!(
            first_choice(&response)["text"],
            string("<think>private</think>\nanswer: caf\u{e9}")
        );
    }

    #[test]
    fn assistant_history_keeps_text_and_calls_and_scopes_ids_to_turns() {
        let request = Json::parse(br#"{"messages":[
            {"role":"user","content":"Time?"},
            {"role":"assistant","content":"Checking.","tool_calls":[{"function":{"name":"now","arguments":"{}"}}]},
            {"role":"tool","content":"12:34"}
        ]}"#).unwrap();
        let (messages, _) = chat_messages(request.as_object().unwrap()).unwrap();
        let body = &messages[1].content;
        assert!(body.starts_with("Checking.\n<tool_call>["));
        assert!(body.ends_with("]</tool_call>"));
        let parse = || {
            let (_, _, turn) = completion_id(true);
            crate::tool_calling::parse_tool_calls_for_turn(body, Some(turn)).tool_calls
        };
        let calls = parse();
        assert_eq!(calls[0].name, "now");
        assert_ne!(calls[0].id, parse()[0].id);
    }

    #[test]
    fn openai_chat_tools_non_streaming_and_sse_roundtrip() {
        struct ToolEngine {
            last_system: String,
            reply: String,
        }
        impl InferenceEngine for ToolEngine {
            fn model_name(&self) -> &str {
                "kora-tools"
            }
            fn complete_text(
                &mut self,
                _: &str,
                _: &SamplingParams,
            ) -> Result<CompletionResult, String> {
                unreachable!()
            }
            fn complete_chat(
                &mut self,
                messages: &[ChatMessage],
                _: &SamplingParams,
            ) -> Result<CompletionResult, String> {
                self.last_system = messages[0].content.clone();
                Ok(CompletionResult {
                    text: self.reply.clone(),
                    prompt_tokens: 12,
                    completion_tokens: 8,
                    mean_copy_weight: 0.4,
                    elapsed_ms: 5.0,
                    finish_reason: "stop".into(),
                })
            }
            fn stream_chat(
                &mut self,
                messages: &[ChatMessage],
                params: &SamplingParams,
                on_chunk: &mut dyn FnMut(&str) -> bool,
            ) -> Result<CompletionResult, String> {
                let res = self.complete_chat(messages, params)?;
                on_chunk(&res.text);
                Ok(res)
            }
        }

        let mut engine = ToolEngine {
            last_system: String::new(),
            reply: r#"<think>need weather</think><tool_call>[{"name":"get_weather","arguments":{"city":"Tokyo"}}]</tool_call>"#.into(),
        };
        let body = r#"{
            "model":"kora-tools",
            "tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object"}}}],
            "messages":[{"role":"user","content":"Weather in Tokyo?"}]
        }"#;
        let mut out = Vec::new();
        let req = post("/v1/chat/completions", body);
        let mut cur = io::Cursor::new(req);
        let parsed_req = read_request(&mut cur, &mut Vec::new());
        process(parsed_req, &mut engine, &mut out).unwrap();
        assert!(engine.last_system.contains("<tools>"));
        assert!(engine.last_system.contains("get_weather"));
        let resp = decode(&out, 200);
        let ch = first_choice(&resp);
        assert_eq!(ch["finish_reason"], string("tool_calls"));
        let msg = ch["message"].as_object().unwrap();
        let Json::Array(calls) = &msg["tool_calls"] else {
            panic!("expected tool_calls array")
        };
        assert_eq!(calls.len(), 1);
        let func = calls[0].as_object().unwrap()["function"]
            .as_object()
            .unwrap();
        assert_eq!(func["name"], string("get_weather"));
        assert!(func["arguments"].as_str().unwrap().contains("Tokyo"));

        // Streaming SSE with tools + multi-turn role="tool" follow-up
        let mut sse_out = Vec::new();
        let sse_body = r#"{
            "model":"kora-tools",
            "stream":true,
            "tools":[{"type":"function","function":{"name":"get_weather"}}],
            "messages":[
                {"role":"user","content":"Weather in Tokyo?"},
                {"role":"assistant","content":null,"tool_calls":[{"id":"call_kora_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Tokyo\"}"}}]},
                {"role":"tool","tool_call_id":"call_kora_0","name":"get_weather","content":"{\"temp_c\":18}"}
            ]
        }"#;
        let mut cur2 = io::Cursor::new(post("/v1/chat/completions", sse_body));
        process(
            read_request(&mut cur2, &mut Vec::new()),
            &mut engine,
            &mut sse_out,
        )
        .unwrap();
        let sse_text = String::from_utf8(sse_out).unwrap();
        assert!(sse_text.contains("\"tool_calls\""));
        assert!(sse_text.contains("\"finish_reason\":\"tool_calls\""));
        assert!(sse_text.contains("data: [DONE]"));
    }
}
