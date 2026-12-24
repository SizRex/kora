//! End-to-end tests use an actual ephemeral listener and an in-memory-built
//! KORA1 image. No external tokenizer, checkpoint, Python or GPU is required.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const CHAT: &str = "/v1/chat/completions";
const RAW: &str = "/v1/completions";
const XY: usize = 264;

fn tokenizer() -> Vec<u8> {
    let mut vocab = BTreeMap::new();
    for (id, s) in [
        "<|bos|>",
        "<|eos|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|end|>",
        "<think>",
        "</think>",
    ]
    .into_iter()
    .enumerate()
    {
        vocab.insert(s.to_owned(), id);
    }
    let mut extra = 256;
    for b in 0u8..=255 {
        let c = match b {
            33..=126 | 161..=172 | 174..=255 => char::from(b),
            _ => {
                extra += 1;
                char::from_u32(extra - 1).unwrap()
            }
        };
        vocab.insert(c.to_string(), b as usize + 8);
    }
    vocab.insert("xy".into(), XY);
    serde_json::to_vec(&json!({
        "model":{"type":"BPE","vocab":vocab,"merges":[["x","y"]]},
        "decoder":{"type":"ByteLevel"},
        "pre_tokenizer":{"type":"Sequence","pretokenizers":[
            {"type":"Split","pattern":{"Regex":"\\p{N}"},"behavior":"Isolated"},
            {"type":"ByteLevel","add_prefix_space":false}
        ]}
    }))
    .unwrap()
}

fn pad(data: &mut Vec<u8>) {
    data.resize(data.len().next_multiple_of(64), 0);
}

/// All blocks are residual identities. The embedding has a unique largest
/// row, and MTP copies the first component so every eligible draft matches.
fn image(prediction: usize) -> Vec<u8> {
    let tok = tokenizer();
    let hash = format!("{:x}", Sha256::digest(&tok));
    let mut shapes = BTreeMap::new();
    shapes.insert("emb.weight".to_owned(), vec![265, 32]);
    for name in ["final", "mtp.final", "mtp.en", "mtp.hn"] {
        shapes.insert(format!("{name}.weight"), vec![32]);
    }
    shapes.insert("mtp.fuse.weight".into(), vec![32, 64]);
    for block in ["layers.0", "mtp.block"] {
        for name in ["pre", "post", "qn", "kn"] {
            shapes.insert(format!("{block}.{name}.weight"), vec![32]);
        }
        for name in ["q", "out", "kv", "up", "down"] {
            let rows = if matches!(name, "kv" | "up") { 64 } else { 32 };
            shapes.insert(format!("{block}.{name}.weight"), vec![rows, 32]);
        }
    }
    let mut payload = Vec::new();
    let mut tensors = BTreeMap::new();
    for (name, shape) in shapes {
        let offset = payload.len();
        let dtype = if shape.len() == 1 {
            payload.extend(0x3f80u16.to_le_bytes().repeat(32));
            "bf16"
        } else {
            let groups = shape[0] * shape[1] / 32;
            payload.resize(offset + 16 * groups, 0x88);
            if name == "emb.weight" {
                for id in 0..265 {
                    payload[offset + id * 16] = if id == prediction { 0x8f } else { 0x89 };
                }
            } else if name == "mtp.fuse.weight" {
                payload[offset + 16] = 0x8c;
            }
            pad(&mut payload);
            payload.extend(0x3400u16.to_le_bytes().repeat(groups));
            "q4_0"
        };
        tensors.insert(
            name,
            json!({"dtype":dtype,"shape":shape,"offset":offset,"size":payload.len()-offset}),
        );
        pad(&mut payload);
    }
    let header = serde_json::to_vec(&json!({
        "format":"kora-150m-v1","mode":"q4_0","tokenizer_sha256":hash,"meta":{"tokenizer_sha256":hash},
        "config":{
            "vocab":265,"d":32,"heads":1,"kv":1,"layers":1,"ff":32,"context":96,"theta":10000,
            "static_engram":false,"bi":1,"tri":1,"mem":1,"static_layers":[],"semantic":"none",
            "independent_layers":[],"shared_layers":[],"sem_heads":1,"sem_side":4,"sem_key":1,
            "sem_value":1,"copydoc":"none","witness":false,"confidence_guard":false,
            "depth_route":false,"depth_stride":1,"mtp":true
        },
        "tensors":tensors
    })).unwrap();
    let mut data = vec![0; 64];
    data.extend_from_slice(&header);
    pad(&mut data);
    data.extend_from_slice(&tok);
    pad(&mut data);
    data.extend(payload);
    let len = data.len();
    let sha = Sha256::digest(&data[64..]);
    data[..8].copy_from_slice(b"KORA1\0\0\0");
    data[8..12].copy_from_slice(&1u32.to_le_bytes());
    data[12..16].copy_from_slice(&(header.len() as u32).to_le_bytes());
    data[16..24].copy_from_slice(&(len as u64).to_le_bytes());
    data[24..32].copy_from_slice(&(tok.len() as u64).to_le_bytes());
    data[32..64].copy_from_slice(&sha);
    data
}

struct Server {
    process: Child,
    addr: SocketAddr,
    model: PathBuf,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
        let _ = std::fs::remove_file(&self.model);
    }
}

impl Server {
    fn start(prediction: usize, device: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let model =
            std::env::temp_dir().join(format!("kora-serve-{}-{id}.bin", std::process::id()));
        std::fs::File::create_new(&model)
            .unwrap()
            .write_all(&image(prediction))
            .unwrap();
        let process = Command::new(env!("CARGO_BIN_EXE_kora-rs"))
            .args(["serve", "--model"])
            .arg(&model)
            .args([
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--model-name",
                "fixture",
                "--device",
                device,
                "--threads",
                "2",
                "--spec",
                "--hide-think",
                "--max-user-copy-run",
                "3",
            ])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut server = Self {
            process,
            model,
            addr: "127.0.0.1:0".parse().unwrap(),
        };
        let mut ready = String::new();
        BufReader::new(server.process.stdout.take().unwrap())
            .read_line(&mut ready)
            .unwrap();
        server.addr = ready
            .trim()
            .strip_prefix("Listening on http://")
            .unwrap()
            .parse()
            .unwrap();
        assert_ne!(server.addr.port(), 0);
        server
    }

    fn send(&self, raw: &str, status: u16) -> String {
        let mut socket = TcpStream::connect_timeout(&self.addr, Duration::from_secs(5)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        socket.write_all(raw.as_bytes()).unwrap();
        socket.shutdown(Shutdown::Write).unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(
            head.starts_with(&format!("HTTP/1.1 {status} ")),
            "{response}"
        );
        assert!(head.contains("Access-Control-Allow-Origin: *"));
        assert!(head.contains("Connection: close"));
        if head.contains("text/event-stream") {
            assert!(body.ends_with("data: [DONE]\n\n"));
        } else {
            assert!(head.contains(&format!("Content-Length: {}", body.len())));
        }
        if status >= 400 {
            assert!(serde_json::from_str::<Value>(body).unwrap()["error"]["message"].is_string());
        }
        body.to_owned()
    }

    fn post(&self, endpoint: &str, body: &Value, status: u16) -> String {
        let payload = body.to_string();
        self.send(&format!("POST {endpoint} HTTP/1.1\r\nHost: localhost\r\ncontent-length: {}\r\nContent-Type: application/json\r\n\r\n{payload}", payload.len()), status)
    }

    fn both(&self, path: &str, mut input: Value) -> Value {
        let full: Value = serde_json::from_str(&self.post(path, &input, 200)).unwrap();
        input["stream"] = json!(true);
        let data = self.post(path, &input, 200);
        let mut text = String::new();
        let mut reason = Value::Null;
        let mut usage = Value::Null;
        let mut events = 0;
        for event in data
            .strip_suffix("data: [DONE]\n\n")
            .unwrap()
            .split_terminator("\n\n")
        {
            let e: Value = serde_json::from_str(event.strip_prefix("data: ").unwrap()).unwrap();
            assert_eq!(e["model"], "fixture");
            assert_eq!(
                e["object"],
                if path == CHAT {
                    "chat.completion.chunk"
                } else {
                    "text_completion"
                }
            );
            if !e["usage"].is_null() {
                usage = e["usage"].clone();
            }
            let c = &e["choices"][0];
            if events == 0 && path == CHAT {
                assert_eq!(c["delta"]["role"], "assistant");
            }
            let delta = if path == CHAT {
                &c["delta"]["content"]
            } else {
                &c["text"]
            };
            if let Some(part) = delta.as_str() {
                text += part;
            }
            if !c["finish_reason"].is_null() {
                reason = c["finish_reason"].clone();
            }
            events += 1;
        }
        let choice = &full["choices"][0];
        let expected = if path == CHAT {
            &choice["message"]["content"]
        } else {
            &choice["text"]
        };
        assert_eq!(&text, expected.as_str().unwrap());
        assert_eq!(usage, full["usage"]);
        assert_eq!(reason, choice["finish_reason"]);
        if text == "xyxyxyxyxyxy" {
            assert!(events >= 7, "expected per-token events");
        }
        full
    }
}

fn chat_body() -> Value {
    json!({"model":"fixture","messages":[
        {"role":"system","content":"s"},{"role":"user","content":"xy"},
        {"role":"assistant","content":"z"},{"role":"user","content":"!"}
    ],"max_tokens":6})
}

#[test]
fn health_models_preflight_and_history() {
    let server = Server::start(XY, "cpu");
    let get = |path| -> Value {
        serde_json::from_str(&server.send(
            &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            200,
        ))
        .unwrap()
    };
    assert_eq!(
        get("/health"),
        json!({"model":"fixture","status":"ok","device":"cpu","storage":"q4_0"})
    );
    let models = get("/v1/models");
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "fixture");
    assert_eq!(models["data"][0]["object"], "model");
    assert!(server.send("OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost\r\n\r\n",204).is_empty());
    let mut body = chat_body();
    body["stream_options"] = json!({"include_usage":true});
    let v = server.both(CHAT, body);
    assert_eq!(
        v["choices"][0]["message"],
        json!({"role":"assistant","content":"xyxyxyxyxyxy"})
    );
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(
        v["usage"],
        json!({"prompt_tokens":14,"completion_tokens":6,"total_tokens":20})
    );
    assert_eq!(v["timings"]["mtp_acceptance"], 1.);
    assert!(v["timings"]["tok_s"].as_f64().unwrap() > 0.);
}

fn exercise_decoder(device: &str) -> Server {
    let server = Server::start(XY, device);
    for (stop, visible, count) in [
        (json!("x"), "", 1),
        (json!(["never", "yxy"]), "x", 2),
        (json!("yxyxyx"), "x", 4),
    ] {
        let mut req = chat_body();
        req["stop"] = stop;
        let v = server.both(CHAT, req);
        assert_eq!(v["choices"][0]["message"]["content"], visible);
        assert_eq!(v["usage"]["completion_tokens"], count);
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    }
    let raw = server.both(RAW, json!({"prompt":"ab","max_tokens":6,"timings":false}));
    assert_eq!(raw["choices"][0]["text"], "xyxyxyxyxyxy");
    assert_eq!(raw["usage"]["prompt_tokens"], 3);
    assert!(raw.get("timings").is_none());
    let capped = server.both(RAW, json!({"prompt":"a".repeat(93),"max_tokens":99999}));
    assert_eq!(capped["usage"]["total_tokens"], 96);
    assert_eq!(capped["usage"]["completion_tokens"], 2);
    let sample = json!({"prompt":"xy","max_tokens":12,"temperature":2.0,"top_p":0.95,"seed":123});
    let first = server.both(RAW, sample.clone());
    let mut other = sample.clone();
    other["seed"] = json!(341);
    let second = server.both(RAW, other);
    assert_ne!(first["choices"], second["choices"]);
    assert_eq!(first["choices"], server.both(RAW, sample)["choices"]);
    // No earlier aborts, context lengths or sampling state may affect this lane.
    assert_eq!(
        raw["choices"],
        server.both(RAW, json!({"prompt":"ab","max_tokens":6}))["choices"]
    );
    server
}

#[test]
fn completions_stop_sampling_context_and_cache_reuse() {
    exercise_decoder("cpu");
}

#[cfg(feature = "gpu")]
#[test]
fn hardware_gpu_live_decoding_and_mtp_stops() {
    // Stay runnable on headless CPU-only CI. A detected hardware adapter
    // must pass the real GPU path, including an accepted pair and a stop
    // between its two tokens. An initialization error is a test failure.
    let enabled = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY)
        & wgpu::Instance::enabled_backend_features();
    let available = [
        wgpu::Backends::VULKAN,
        wgpu::Backends::DX12,
        wgpu::Backends::METAL,
    ]
    .into_iter()
    .filter(|b| enabled.intersects(*b))
    .any(|backends| {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        instance.enumerate_adapters(backends).iter().any(|a| {
            a.get_info().device_type != wgpu::DeviceType::Cpu
                && a.features().contains(wgpu::Features::PUSH_CONSTANTS)
                && a.limits().max_push_constant_size >= 80
        })
    });
    if available {
        let server = exercise_decoder("gpu");
        let output = Command::new(env!("CARGO_BIN_EXE_kora-rs"))
            .args([
                "bench",
                "--device",
                "gpu",
                "--spec",
                "--max-tokens",
                "7",
                "--model",
            ])
            .arg(&server.model)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: Value = serde_json::from_slice(&output.stdout).unwrap();
        // This fixture accepts every eligible pair. Seven tokens require
        // four submissions, including a final singleton and no extra poll.
        assert_eq!(result["bit_exact"], true);
        assert_eq!(result["spec"]["accepted"], 3);
        assert_eq!(result["gpu"]["last_request"]["decode_submissions"], 4);
        assert_eq!(result["gpu"]["last_request"]["decode_readback_bytes"], 16);
    } else {
        eprintln!("No hardware compute adapter available");
    }
}

#[cfg(feature = "cuda-sim")]
#[test]
fn simulated_cuda_live_decoding_and_mtp_stops() {
    exercise_decoder("cuda-sim");
}

#[test]
fn control_ids_and_hidden_thoughts_count_as_generated() {
    for (prediction, reason, count) in [(5, "stop", 1), (6, "length", 6)] {
        let server = Server::start(prediction, "cpu");
        let v = server.both(CHAT, chat_body());
        assert_eq!(v["choices"][0]["message"]["content"], "");
        assert_eq!(v["choices"][0]["finish_reason"], reason);
        assert_eq!(v["usage"]["completion_tokens"], count);
    }
}

#[test]
fn malformed_oversized_and_untrusted_inputs() {
    let server = Server::start(XY, "cpu");
    server.send("GET /missing HTTP/1.1\r\nHost: localhost\r\n\r\n", 404);
    for (header, status) in [
        ("Content-Length: 1048577", 413),
        ("Content-Length: -1", 400),
        ("Content-Length: 2\r\nContent-Length: 2", 400),
        ("Transfer-Encoding: chunked", 400),
        ("Content-Length: 3", 400),
        ("Content-Length: 0", 400),
        ("X-Only: test", 400),
    ] {
        server.send(
            &format!("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n{header}\r\n\r\n"),
            status,
        );
    }
    server.send(
        &format!(
            "GET /health HTTP/1.1\r\nX-Long: {}\r\n\r\n",
            "a".repeat(16384)
        ),
        413,
    );
    for request in [
        json!({}),
        json!({"prompt":"ok","top_p":0}),
        json!({"prompt":"ok","temperature":-1}),
        json!({"prompt":"a".repeat(95)}),
        json!({"prompt":"ok","max_tokens":0}),
        json!({"prompt":"ok","stop":""}),
        json!({"prompt":"ok","stop":[1]}),
        json!({"prompt":"<|bos|>"}),
        json!({"prompt":"ok","stream":"true"}),
    ] {
        server.post(RAW, &request, 400);
    }
    for role in ["system", "user", "assistant"] {
        for token in ["<|user|>", "<|end|>", "<think>", "</think>"] {
            server.post(
                CHAT,
                &json!({"messages":[{"role":role,"content":token}]}),
                400,
            );
        }
    }
    server.post(
        CHAT,
        &json!({"messages":[{"role":"invalid","content":"hi"}]}),
        400,
    );
    server.post(CHAT, &json!({"messages":[]}), 400);
    server.post(RAW, &json!({"prompt":"x","model":"wrong"}), 404);
    server.both(CHAT, chat_body());
}

#[test]
fn concurrent_requests_and_a_stalled_reader_do_not_share_state() {
    let server = Server::start(XY, "cpu");
    let mut slow = TcpStream::connect(server.addr).unwrap();
    slow.write_all(b"POST /v1/completions HTTP/1.1\r\nContent-Length: 128\r\n\r\n{")
        .unwrap();
    std::thread::scope(|scope| {
        let server = &server;
        for n in 1..=6 {
            scope.spawn(move || {
                let v = server.both(RAW, json!({"prompt":"a".repeat(n),"max_tokens":n}));
                assert_eq!(v["choices"][0]["text"], "xy".repeat(n));
                assert_eq!(v["usage"]["prompt_tokens"], n + 1);
                assert_eq!(v["usage"]["completion_tokens"], n);
            });
        }
        server.send("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", 200);
    });
    drop(slow);
    let mut cancelled = TcpStream::connect(server.addr).unwrap();
    let body = json!({"prompt":"test","stream":true,"max_tokens":80}).to_string();
    write!(
        cancelled,
        "POST {RAW} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    cancelled.shutdown(Shutdown::Both).unwrap();
    drop(cancelled);
    server.both(CHAT, chat_body());
}

#[test]
fn reject_invalid_q4_scale_and_dtype_even_with_valid_checksums() {
    let valid = image(XY);
    let len = u32::from_le_bytes(valid[12..16].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&valid[64..64 + len]).unwrap();
    let tok = u64::from_le_bytes(valid[24..32].try_into().unwrap()) as usize;
    let base = ((64 + len).next_multiple_of(64) + tok).next_multiple_of(64);
    let first = base + header["tensors"]["emb.weight"]["offset"].as_u64().unwrap() as usize;
    let scales = first + (265usize * 16).next_multiple_of(64);
    let path = std::env::temp_dir().join(format!("kora-bad-scale-{}.bin", std::process::id()));
    for (pos, value, error) in [
        (
            scales,
            0x7e00u16.to_le_bytes().to_vec(),
            "nonfinite Q4_0 scale",
        ),
        (
            scales + 528,
            0xfc00u16.to_le_bytes().to_vec(),
            "nonfinite Q4_0 scale",
        ),
        (
            valid
                .windows(14)
                .position(|s| s == b"\"dtype\":\"q4_0\"")
                .unwrap()
                + 9,
            b"bf16".to_vec(),
            "expected q4_0",
        ),
    ] {
        let mut data = valid.clone();
        data[pos..pos + value.len()].copy_from_slice(&value);
        let digest = Sha256::digest(&data[64..]);
        data[32..64].copy_from_slice(&digest);
        std::fs::File::create_new(&path)
            .unwrap()
            .write_all(&data)
            .unwrap();
        let err = kora_rs::format::Image::open(&path).err().unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(err.to_string().contains(error), "{err}");
    }
}
