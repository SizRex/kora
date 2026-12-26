//! Bounded HTTP/1.1 + SSE transport. The model and the CLI share exactly the
//! same sampling and verification loop. Only the transport allocates JSON.
use crate::Args;
use crate::generation::{self, Strategy};
use crate::sampling::Sampler;
use crate::tokenizer::{Message, Tokenizer};
use anyhow::{Context, Result, bail, ensure};
use kora_rs_v27::{Model, Session, format::Topology};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_HEADER: usize = 16 * 1024;
const MAX_BODY: usize = 1024 * 1024;
static SERIAL: AtomicU64 = AtomicU64::new(1);

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}
fn receive(stream: &TcpStream) -> Result<Request> {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut reader = BufReader::new(stream);
    let mut header = Vec::with_capacity(1024);
    while !header.ends_with(b"\r\n\r\n") {
        let left = MAX_HEADER - header.len();
        ensure!(
            left > 0 && Instant::now() < deadline,
            "request headers too large or slow"
        );
        let read = reader
            .by_ref()
            .take(left as u64)
            .read_until(b'\n', &mut header)?;
        ensure!(read > 0, "truncated request");
    }
    let mut lines = std::str::from_utf8(&header)?.split("\r\n");
    let mut request = lines
        .next()
        .context("missing request line")?
        .split_whitespace();
    let method = request.next().context("missing method")?.to_owned();
    let url = request.next().context("missing path")?;
    let path = url.split('?').next().unwrap().to_string();
    ensure!(
        matches!(request.next(), Some("HTTP/1.1" | "HTTP/1.0")) && request.next().is_none(),
        "unsupported HTTP version"
    );
    let mut length = None;
    for line in lines.take_while(|line| !line.is_empty()) {
        let (key, value) = line.split_once(':').context("invalid header")?;
        ensure!(
            !key.is_empty()
                && key
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'),
            "invalid header name"
        );
        ensure!(
            !key.eq_ignore_ascii_case("transfer-encoding"),
            "chunked requests are unsupported"
        );
        if key.eq_ignore_ascii_case("content-length") {
            ensure!(length.is_none(), "repeated content length");
            length = Some(
                value
                    .trim()
                    .parse::<usize>()
                    .context("invalid content length")?,
            );
        }
    }
    let len = length.unwrap_or_default();
    ensure!(
        method != "POST" || len > 0,
        "POST requires a nonempty Content-Length"
    );
    ensure!(len <= MAX_BODY, "request body exceeds 1 MiB");
    let mut body = vec![0; len];
    let mut at = 0;
    while at < len {
        ensure!(Instant::now() < deadline, "request body timeout");
        let count = reader.read(&mut body[at..])?;
        ensure!(count > 0, "truncated request body");
        at += count;
    }
    Ok(Request { method, path, body })
}

fn reply(stream: &mut TcpStream, status: &str, value: Value) -> Result<()> {
    let out = serde_json::to_vec(&value)?;
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n",
        out.len()
    )?;
    stream.write_all(&out)?;
    Ok(())
}
fn error(stream: &mut TcpStream, status: &str, reason: &str) -> Result<()> {
    reply(
        stream,
        status,
        json!({"error":{"message":reason,"type":"invalid_request_error","param":null,"code":null}}),
    )
}
fn event(stream: &mut TcpStream, data: Value) -> Result<()> {
    write!(stream, "data: {data}\n\n")?;
    stream.flush()?;
    Ok(())
}
fn epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Prompt {
    Text(String),
    Ids(Vec<usize>),
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}
#[derive(Deserialize, Default)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}
#[derive(Deserialize)]
struct Completion {
    model: Option<String>,
    prompt: Option<Prompt>,
    messages: Option<Vec<Message>>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    n: Option<usize>,
    stop: Option<Stop>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    return_token_ids: Option<bool>,
    #[serde(flatten)]
    extra: serde_json::Map<String, Value>,
}

struct Job {
    chat: bool,
    prompt: Vec<usize>,
    limit: usize,
    sampler: Sampler,
    stops: Vec<String>,
    stream: bool,
    usage: bool,
    ids: bool,
}

struct Service<'a> {
    name: String,
    c: &'a Topology,
    tokenizer: Tokenizer,
    strategy: Strategy,
    session: Mutex<Session<'a>>,
    created: u64,
}

impl Service<'_> {
    fn prepare(&self, r: Completion, chat: bool) -> Result<Job> {
        ensure!(r.n.unwrap_or(1) == 1, "only n=1 is supported");
        ensure!(
            r.max_tokens.is_none() || r.max_completion_tokens.is_none(),
            "conflicting token limits"
        );
        for (k, v) in r.extra {
            let harmless = matches!(k.as_str(), "user" | "metadata" | "store")
                || v.is_null()
                || matches!(k.as_str(), "frequency_penalty" | "presence_penalty")
                    && v.as_f64() == Some(0.)
                || matches!(k.as_str(), "echo" | "logprobs") && v == false;
            ensure!(harmless, "unsupported field {k}");
        }
        let prompt = match (chat, r.messages, r.prompt) {
            (true, Some(messages), None) => self.tokenizer.chat(&messages)?,
            (false, None, Some(Prompt::Text(s))) => self.tokenizer.prompt(&s)?,
            (false, None, Some(Prompt::Ids(ids))) => ids,
            _ => bail!("expected messages for chat or one prompt for completions"),
        };
        let limit = r.max_tokens.or(r.max_completion_tokens).unwrap_or(16);
        ensure!(
            prompt.len() <= self.c.context,
            "prompt exceeds model context"
        );
        generation::validate(self.c, &prompt, limit, self.strategy)?;
        let stops = match r.stop {
            Some(Stop::One(s)) => vec![s],
            Some(Stop::Many(v)) => v,
            None => Vec::new(),
        };
        ensure!(
            stops.len() <= 4 && stops.iter().all(|s| !s.is_empty() && s.len() <= 256),
            "invalid stop sequence"
        );
        Ok(Job {
            chat,
            prompt,
            limit,
            stops,
            sampler: Sampler::new(
                self.c.vocab_size,
                r.temperature.unwrap_or(0.),
                r.top_p.unwrap_or(1.),
                r.seed.unwrap_or(4829),
            )?,
            stream: r.stream.unwrap_or(false),
            usage: r.stream_options.unwrap_or_default().include_usage,
            ids: r.return_token_ids.unwrap_or(false),
        })
    }

    fn handle(&self, mut stream: TcpStream) -> Result<()> {
        stream.set_read_timeout(Some(Duration::from_secs(10)))?;
        stream.set_write_timeout(Some(Duration::from_secs(15)))?;
        stream.set_nodelay(true)?;
        let r = match receive(&stream) {
            Ok(r) => r,
            Err(e) => return error(&mut stream, "400 Bad Request", &e.to_string()),
        };
        let chat = r.path == "/v1/chat/completions";
        match (r.method.as_str(), r.path.as_str()) {
            ("GET", "/health") => reply(
                &mut stream,
                "200 OK",
                json!({
                "status":"ok","device":"cpu","model":self.name,"context":self.c.context,
                "spec":self.strategy==Strategy::Speculate}),
            ),
            ("GET", "/v1/models") => reply(
                &mut stream,
                "200 OK",
                json!({"object":"list","data":[{
                "id":self.name,"object":"model","created":self.created,"owned_by":"local"}]}),
            ),
            ("POST", "/v1/completions" | "/v1/chat/completions") => {
                let request = match serde_json::from_slice::<Completion>(&r.body) {
                    Ok(v) => v,
                    Err(e) => return error(&mut stream, "400 Bad Request", &e.to_string()),
                };
                if request.model.as_ref().is_some_and(|s| s != &self.name) {
                    return error(&mut stream, "404 Not Found", "unknown model");
                }
                let job = match self.prepare(request, chat) {
                    Ok(v) => v,
                    Err(e) => return error(&mut stream, "400 Bad Request", &e.to_string()),
                };
                self.complete(&mut stream, job)
            }
            (_, "/health" | "/v1/models" | "/v1/completions" | "/v1/chat/completions") => {
                error(&mut stream, "405 Method Not Allowed", "method not allowed")
            }
            _ => error(&mut stream, "404 Not Found", "unknown endpoint"),
        }
    }

    fn complete(&self, stream: &mut TcpStream, mut job: Job) -> Result<()> {
        let created = epoch();
        let kind = if job.chat { "chatcmpl" } else { "cmpl" };
        let id = format!(
            "{kind}-{created:x}-{:x}",
            SERIAL.fetch_add(1, Ordering::Relaxed)
        );
        let chunk = |choices: Value| {
            json!({"id":id,"created":created,"model":self.name,
            "object":if job.chat{"chat.completion.chunk"}else{"text_completion"},"choices":choices})
        };
        let text_choice = |text: &str| {
            if job.chat {
                json!({"index":0,"delta":{"content":text},"finish_reason":null})
            } else {
                json!({"index":0,"text":text,"logprobs":null,"finish_reason":null})
            }
        };
        let Ok(mut session) = self.session.lock() else {
            return error(stream, "503 Service Unavailable", "inference unavailable");
        };
        if job.stream {
            stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n")?;
            if job.chat {
                event(
                    stream,
                    chunk(
                        json!([{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]),
                    ),
                )?;
            }
        }
        let mut output = String::new();
        let mut decoder = TextStream::default();
        let mut ids = Vec::with_capacity(if job.ids { job.limit } else { 0 });
        let stats = generation::run(
            &mut session,
            &mut job.sampler,
            &job.prompt,
            job.limit,
            self.strategy,
            |token| {
                if job.ids {
                    ids.push(token);
                }
                if self.tokenizer.is_stop(token) {
                    return Ok(true);
                }
                let (piece, stop) = decoder.push(self.tokenizer.token(token), &job.stops, false);
                if !piece.is_empty() {
                    if job.stream {
                        event(stream, chunk(json!([text_choice(&piece)])))?;
                    } else {
                        output.push_str(&piece);
                    }
                }
                Ok(stop)
            },
        )?;
        drop(session);
        let (tail, _) = decoder.push(&[], &[], true);
        let usage = json!({"prompt_tokens":job.prompt.len(),"completion_tokens":stats.emitted,
            "total_tokens":job.prompt.len()+stats.emitted});
        let reason = if stats.stopped { "stop" } else { "length" };
        let extra = |data: &mut Value| {
            if job.ids {
                data["token_ids"] = json!(ids);
            }
            if self.strategy == Strategy::Speculate {
                data["kora"] = json!({"proposed":stats.proposals,"accepted":stats.accepted});
            }
        };
        if job.stream {
            if !tail.is_empty() {
                event(stream, chunk(json!([text_choice(&tail)])))?;
            }
            let last = if job.chat {
                json!({"index":0,"delta":{},"finish_reason":reason})
            } else {
                json!({"index":0,"text":"","logprobs":null,"finish_reason":reason})
            };
            let mut final_chunk = chunk(json!([last]));
            extra(&mut final_chunk);
            event(stream, final_chunk)?;
            if job.usage {
                let mut summary = chunk(json!([]));
                summary["usage"] = usage;
                event(stream, summary)?;
            }
            stream.write_all(b"data: [DONE]\n\n")?;
            stream.flush()?;
            Ok(())
        } else {
            output.push_str(&tail);
            let choice = if job.chat {
                json!({"index":0,"message":{"role":"assistant","content":output},"finish_reason":reason})
            } else {
                json!({"index":0,"text":output,"logprobs":null,"finish_reason":reason})
            };
            let mut data = json!({"id":id,"created":created,"model":self.name,
                "object":if job.chat{"chat.completion"}else{"text_completion"},
                "choices":[choice],"usage":usage});
            extra(&mut data);
            reply(stream, "200 OK", data)
        }
    }
}

/// Keep an incomplete UTF-8 suffix and potential stop prefixes out of the
/// event stream. A matched stop also discards the rest of the current token.
#[derive(Default)]
struct TextStream {
    bytes: Vec<u8>,
}
impl TextStream {
    fn push(&mut self, part: &[u8], stops: &[String], finish: bool) -> (String, bool) {
        self.bytes.extend_from_slice(part);
        let mut end = self.bytes.len();
        let mut stopped = false;
        for stop in stops {
            let needle = stop.as_bytes();
            if let Some(at) = self.bytes.windows(needle.len()).position(|s| s == needle) {
                end = end.min(at);
                stopped = true;
            }
        }
        if !stopped && !finish {
            for s in stops {
                let b = s.as_bytes();
                let n = self.bytes.len().min(b.len() - 1);
                if let Some(k) = (1..=n).rev().find(|&k| self.bytes.ends_with(&b[..k])) {
                    end = end.min(self.bytes.len() - k);
                }
            }
            let mut start = 0;
            while let Err(e) = std::str::from_utf8(&self.bytes[start..end]) {
                start += e.valid_up_to();
                if let Some(k) = e.error_len() {
                    start += k;
                } else {
                    end = start;
                    break;
                }
            }
        }
        let text = String::from_utf8_lossy(&self.bytes[..end]).into_owned();
        if stopped {
            self.bytes.clear();
        } else {
            self.bytes.drain(..end);
        }
        (text, stopped)
    }
}

/// Bound idle clients separately from CPU workers. A single reusable session
/// serializes inference, while other readers can still serve health checks.
pub fn serve(
    mut args: Args,
    model: &Model<'_>,
    session: Session<'_>,
    tokenizer: Tokenizer,
    strategy: Strategy,
) -> Result<()> {
    let host = args
        .take("--host")
        .unwrap_or_else(|| "127.0.0.1".into())
        .parse::<IpAddr>()?;
    let port = args.number("--port", 8080u16)?;
    let name = args.take("--model-id").unwrap_or_else(|| "kora-v27".into());
    let by_stdin = args.take("--shutdown-stdin").is_some();
    let maximum = args.number("--max-requests", usize::MAX)?;
    args.finish()?;
    ensure!(
        !name.trim().is_empty() && maximum > 0,
        "invalid model ID or request limit"
    );
    ensure!(
        strategy != Strategy::Inspect,
        "serve supports --spec for Stage 2 models"
    );
    ensure!(
        strategy != Strategy::Speculate || model.config().has_flash,
        "--spec requires a Stage 2 checkpoint"
    );
    let service = Service {
        name,
        c: model.config(),
        tokenizer,
        strategy,
        session: Mutex::new(session),
        created: epoch(),
    };
    let listener = TcpListener::bind((host, port))?;
    listener.set_nonblocking(true)?;
    let stop = Arc::new(AtomicBool::new(false));
    if by_stdin {
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines() {
                if line.is_err() || line.unwrap().trim() == "shutdown" {
                    break;
                }
            }
            stop.store(true, Ordering::Release);
        });
    }
    println!(
        "{}",
        json!({"event":"listening","address":listener.local_addr()?.to_string(),
        "port":listener.local_addr()?.port(),"model":service.name,"spec":strategy==Strategy::Speculate})
    );
    std::io::stdout().flush()?;
    std::thread::scope(|scope| -> Result<()> {
        let (tx, rx) = mpsc::sync_channel::<TcpStream>(8);
        let rx = Arc::new(Mutex::new(rx));
        for _ in 0..4 {
            let rx = Arc::clone(&rx);
            let handler = &service;
            scope.spawn(move || {
                while let Ok(conn) = {
                    let guard = rx.lock().unwrap();
                    guard.recv()
                } {
                    // A disconnected client ends this request only. The next one resets the session.
                    let _ = handler.handle(conn);
                }
            });
        }
        let mut requests = 0;
        while !stop.load(Ordering::Acquire) && requests < maximum {
            match listener.accept() {
                Ok((conn, _)) => {
                    // Windows inherits FIONBIO from the listening socket.
                    conn.set_nonblocking(false)?;
                    if let Err(mpsc::TrySendError::Full(mut stream)) = tx.try_send(conn) {
                        stream.set_write_timeout(Some(Duration::from_millis(100)))?;
                        let _ = error(&mut stream, "503 Service Unavailable", "queue full");
                    }
                    requests += 1;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(2))
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        drop(tx);
        Ok(())
    })?;
    println!("{}", json!({"event":"stopped"}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn utf8_and_stop_boundaries() {
        let mut output = TextStream::default();
        let stops = vec!["<end>".to_owned()];
        let bytes = "a\u{1f4a1}".as_bytes();
        assert_eq!(output.push(&bytes[..3], &stops, false), ("a".into(), false));
        assert_eq!(
            output.push(&bytes[3..], &stops, false),
            ("\u{1f4a1}".into(), false)
        );
        assert_eq!(
            output.push(b"word<e", &stops, false),
            ("word".into(), false)
        );
        assert_eq!(
            output.push(b"nd>after", &stops, false),
            (String::new(), true)
        );
        assert_eq!(output.push(b"", &[], true), (String::new(), false));
    }
    #[test]
    fn lossy_decode_matches_whole_byte_stream() {
        let bytes = b"\xff!\xe2\x82\xac\xed\xab\x99 F\xef\xaf";
        for width in 1..=bytes.len() {
            let mut output = TextStream::default();
            let mut merged = String::new();
            for part in bytes.chunks(width) {
                merged.push_str(&output.push(part, &[], false).0);
            }
            merged.push_str(&output.push(&[], &[], true).0);
            assert_eq!(merged, String::from_utf8_lossy(bytes));
        }
    }
}
