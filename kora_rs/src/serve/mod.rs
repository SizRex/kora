//! Local OpenAI-compatible endpoints. Socket readers share a bounded FIFO.
//! Exactly one inference owner keeps the model and its KV scratch on the
//! original thread, including when a CUDA stream or graph is resident.
mod http;
mod text;

use super::Args;
use anyhow::{Context, Result, ensure};
use http::{Error, Incoming};
use kora_rs::format::{Config, Image};
use kora_rs::generate::{BatchResult, Options, Request, StreamingEngine, validate};
use kora_rs::sampling::Sampling;
use kora_rs::tokenizer::{ASSISTANT, BOS, STOPS, SYSTEM, Tokenizer, USER};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::{self, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Condvar, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Deserialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stops {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
}

#[derive(Deserialize)]
struct Body {
    model: Option<String>,
    messages: Option<Vec<Message>>,
    prompt: Option<String>,
    #[serde(alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    n: Option<usize>,
    stop: Option<Stops>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    timings: Option<bool>,
}

struct Completion {
    request: Request,
    chat: bool,
    stream: bool,
    usage_chunk: bool,
    timings: bool,
    stops: Vec<String>,
}

struct Server<'a> {
    name: &'a str,
    device: &'a str,
    storage: &'a str,
    config: &'a Config,
    tok: &'a Tokenizer,
    options: Options,
    echo_limit: usize,
    hide: bool,
    created: u64,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

impl Server<'_> {
    fn parse(&self, chat: bool, bytes: &[u8]) -> Result<Completion, Error> {
        let body: Body = serde_json::from_slice(bytes)
            .map_err(|_| Error(400, "Invalid JSON or completion field type"))?;
        if body.model.as_deref().is_some_and(|s| s != self.name) {
            return Err(Error(404, "Requested model is not loaded"));
        }
        if body.n.unwrap_or(1) != 1 {
            return Err(Error(400, "Only n=1 is supported"));
        }
        let stops = match body.stop {
            None => Vec::new(),
            Some(Stops::Single(s)) => vec![s],
            Some(Stops::Multiple(v)) => v,
        };
        if stops.len() > 4 || stops.iter().any(String::is_empty) {
            return Err(Error(400, "Use up to four nonempty stop strings"));
        }
        let sampling = Sampling {
            temperature: body.temperature.unwrap_or(0.),
            top_p: body.top_p.unwrap_or(1.),
            seed: body.seed.unwrap_or(0),
        };
        sampling
            .validate()
            .map_err(|_| Error(400, "Expected temperature >= 0 and 0 < top_p <= 1"))?;
        if self.options.bayes && sampling.temperature > 0. {
            return Err(Error(400, "Sampling requires --bayes-guard off"));
        }
        let reserved = |_| Error(400, "Reserved control token in input");
        let ctx = self.config.context;
        let prompt = match (chat, body.messages, body.prompt) {
            (true, Some(messages), None) if !messages.is_empty() => {
                if messages.len() > ctx / 2 {
                    return Err(Error(400, "Too many messages for the context"));
                }
                let mut history = Vec::with_capacity(messages.len());
                for message in messages {
                    let role = match message.role.as_str() {
                        "system" => SYSTEM,
                        "user" => USER,
                        "assistant" => ASSISTANT,
                        _ => return Err(Error(400, "Expected system, user or assistant role")),
                    };
                    history.push((role, message.content));
                }
                self.tok.untrusted_chat(&history).map_err(reserved)?
            }
            (false, None, Some(text)) => {
                let mut ids = vec![BOS];
                ids.extend(self.tok.plain(&text, false).map_err(reserved)?);
                ids
            }
            (true, _, _) => {
                return Err(Error(
                    400,
                    "Expected a nonempty messages array and no prompt",
                ));
            }
            _ => return Err(Error(400, "Expected a string prompt and no messages")),
        };
        if prompt.len() >= ctx {
            return Err(Error(400, "Prompt leaves no room in the context"));
        }
        let max_tokens = body.max_tokens.unwrap_or(160).min(ctx - prompt.len());
        if max_tokens == 0 {
            return Err(Error(400, "max_tokens must be positive"));
        }
        Ok(Completion {
            request: Request {
                prompt,
                max_tokens,
                stops: STOPS.to_vec(),
                echo_limit: if chat { self.echo_limit } else { 0 },
                sampling,
            },
            chat,
            stream: body.stream.unwrap_or(false),
            usage_chunk: body
                .stream_options
                .and_then(|o| o.include_usage)
                .unwrap_or(false),
            timings: body.timings.unwrap_or(true),
            stops,
        })
    }

    fn route(&self, mut stream: TcpStream, queue: &Queue) -> io::Result<()> {
        let error = match http::read(&mut stream) {
            Ok(Incoming::Health) => {
                return http::respond(
                    &mut stream,
                    200,
                    &json!({
                        "status":"ok", "model":self.name, "device":self.device, "storage":self.storage
                    }),
                );
            }
            Ok(Incoming::Models) => {
                return http::respond(
                    &mut stream,
                    200,
                    &json!({
                        "object":"list", "data":[{"id":self.name, "object":"model",
                            "owned_by":"local", "created":self.created}]
                    }),
                );
            }
            Ok(Incoming::Preflight) => return http::respond(&mut stream, 204, &Value::Null),
            Ok(Incoming::Completion { chat, body }) => match self.parse(chat, &body) {
                Ok(job) => {
                    let mut pending = queue.pending.lock().unwrap();
                    if pending.len() < 8 {
                        pending.push_back((stream, job));
                        queue.ready.notify_one();
                        return Ok(());
                    }
                    Error(503, "Inference queue is full")
                }
                Err(e) => e,
            },
            Err(e) => e,
        };
        error.send(&mut stream)
    }

    fn complete(
        &self,
        engine: &mut dyn StreamingEngine,
        socket: TcpStream,
        job: Completion,
        index: u64,
    ) -> io::Result<()> {
        let created = now();
        let prefix = if job.chat { "chatcmpl" } else { "cmpl" };
        let mut reply = Reply {
            socket,
            opened: false,
            stream: job.stream,
            chat: job.chat,
            content: String::new(),
            id: format!("{prefix}-{created:x}-{index:x}"),
            created,
            model: self.name,
        };
        let mut filter = text::Filter::new(job.stops, self.hide);
        let mut native_stop = false;
        let result = engine.generate_stream(self.tok, &job.request, self.options, &mut |id| {
            reply.begin()?;
            if STOPS.contains(&id) {
                native_stop = true;
                return Ok(false);
            }
            reply.push(filter.push(self.tok.token_bytes(id)))?;
            Ok(!filter.stopped)
        });
        let result = match result {
            Ok(r) => r,
            Err(err) => {
                if let Some(io_err) = err.downcast_ref::<io::Error>() {
                    return Err(io::Error::from(io_err.kind()));
                }
                eprintln!("Inference failed: {err:#}");
                let failure = Error(500, "Inference failed");
                if reply.opened {
                    http::event(&mut reply.socket, &failure.json())?;
                    return http::done(&mut reply.socket);
                }
                return failure.send(&mut reply.socket);
            }
        };
        reply.push(filter.finish())?;
        let reason = if native_stop || filter.stopped {
            "stop"
        } else {
            "length"
        };
        reply.finish(
            reason,
            job.request.prompt.len(),
            result,
            job.timings,
            job.usage_chunk,
        )
    }
}

#[derive(Default)]
struct Queue {
    pending: Mutex<VecDeque<(TcpStream, Completion)>>,
    ready: Condvar,
}

impl Queue {
    fn next(&self) -> (TcpStream, Completion) {
        let pending = self.pending.lock().unwrap();
        self.ready
            .wait_while(pending, |p| p.is_empty())
            .unwrap()
            .pop_front()
            .unwrap()
    }
}

struct Reply<'a> {
    socket: TcpStream,
    opened: bool,
    stream: bool,
    chat: bool,
    content: String,
    id: String,
    created: u64,
    model: &'a str,
}

impl Reply<'_> {
    fn envelope(&self, choices: Value) -> Value {
        let object = match (self.chat, self.stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            (false, _) => "text_completion",
        };
        json!({"id":self.id,"object":object,"created":self.created,"model":self.model,
               "choices":choices})
    }

    fn chunk(&mut self, choice: Value) -> io::Result<()> {
        let body = self.envelope(json!([choice]));
        http::event(&mut self.socket, &body)
    }

    fn begin(&mut self) -> io::Result<()> {
        if self.stream && !self.opened {
            http::begin_stream(&mut self.socket)?;
            self.opened = true;
            if self.chat {
                self.chunk(json!({"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}))?;
            }
        }
        Ok(())
    }

    fn push(&mut self, text: String) -> io::Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        if !self.stream {
            self.content.push_str(&text);
            return Ok(());
        }
        if self.chat {
            self.chunk(json!({"index":0,"delta":{"content":text},"finish_reason":null}))
        } else {
            self.chunk(json!({"index":0,"text":text,"logprobs":null,"finish_reason":null}))
        }
    }

    fn finish(
        mut self,
        reason: &str,
        prompt: usize,
        result: BatchResult,
        timings: bool,
        usage_chunk: bool,
    ) -> io::Result<()> {
        let answer = &result.answers[0];
        let count = answer.ids.len();
        let choice = match (self.chat, self.stream) {
            (true, false) => {
                json!({"index":0,"message":{"role":"assistant","content":self.content},
                                    "finish_reason":reason})
            }
            (true, true) => json!({"index":0,"delta":{},"finish_reason":reason}),
            (false, _) => {
                json!({"index":0,"text":self.content,"logprobs":null,"finish_reason":reason})
            }
        };
        let mut body = self.envelope(json!([choice]));
        if self.stream && usage_chunk {
            http::event(&mut self.socket, &body)?;
            body = self.envelope(json!([]));
        }
        body["usage"] = json!({"prompt_tokens":prompt,"completion_tokens":count,
                               "total_tokens":prompt + count});
        if timings {
            body["timings"] = json!({
                "tok_s":count as f64 / result.decode_s.max(1e-9),
                "prefill_ms":result.prefill_s * 1000.,
                "decode_ms":result.decode_s * 1000.,
                "mtp_acceptance":answer.stats.acceptance(),
            });
        }
        if self.stream {
            http::event(&mut self.socket, &body)?;
            http::done(&mut self.socket)
        } else {
            http::respond(&mut self.socket, 200, &body)
        }
    }
}

pub(super) fn run(
    args: &Args,
    engine: &mut dyn StreamingEngine,
    tok: &Tokenizer,
    image: &Image,
) -> Result<()> {
    let host = args.get("--host").unwrap_or("127.0.0.1");
    let port = u16::try_from(args.num("--port", 8080)?).context("port must be in 0..65535")?;
    let name = args.get("--model-name").unwrap_or("kora-150m");
    ensure!(
        !name.trim().is_empty() && !name.contains(char::is_control),
        "invalid model name"
    );
    let server = Server {
        name,
        device: args.device(),
        storage: &image.header.mode,
        config: image.config(),
        tok,
        options: args.options(),
        echo_limit: args.num("--max-user-copy-run", 24)?,
        hide: args.has("--hide-think"),
        created: now(),
    };
    // Reject incompatible server-wide options before advertising readiness.
    validate(
        server.config,
        &[Request {
            prompt: vec![BOS],
            max_tokens: 1,
            stops: Vec::new(),
            echo_limit: 0,
            sampling: Sampling::default(),
        }],
        server.options,
    )?;
    let listener = TcpListener::bind((host, port)).context("could not bind HTTP listener")?;
    let queue = Queue::default();
    println!("Listening on http://{}", listener.local_addr()?);
    io::stdout().flush()?;
    std::thread::scope(|scope| {
        // Bound both the number of readers and the number of queued jobs.
        // Health checks and preflight requests never wait for the decoder.
        for _ in 0..4 {
            scope.spawn(|| {
                for connection in listener.incoming() {
                    match connection {
                        Ok(socket) => {
                            let _ = server.route(socket, &queue);
                        }
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                        Err(err) => {
                            eprintln!("HTTP accept failed: {err}");
                            std::thread::sleep(std::time::Duration::from_millis(100));
                        }
                    }
                }
            });
        }
        let mut index = 0u64;
        loop {
            let (socket, job) = queue.next();
            index = index.wrapping_add(1);
            // Dropped clients abort their own generation and release the lane.
            let _ = server.complete(engine, socket, job, index);
        }
    })
}
